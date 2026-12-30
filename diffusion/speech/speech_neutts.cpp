// NeuTTS 2E (Neuphonic's, audio.cpp's neutts family) from its GGUF: English speech in one of the model's built-in
// voices, with an optional emotion. Everything on the CPU: the language model is a token-by-token generator (the CPU's
// work: a step is far too small for the NPU) and the codec decoder is small.
//
//   prompt      audio.cpp's prompt.cpp: <|TEXT_PROMPT_START|>, the voice's reference text and the text ("ref text": one
//               BPE pass with a space between, or with an emotion: the reference text's tokens, <|EMOTION|>, the
//               text's), <|TEXT_PROMPT_END|>, <|SPEECH_GENERATION_START|>, the voice's speech codes as <|speech_N|>; the
//               text's curly quotes and ideographic spaces made plain
//   generator   Qwen3 (28 layers at 512, 12 / 4 heads of 128, RoPE 10000, the tied BF16 head) on the shared CPU decoder
//               (cpu_decoder.hpp; the GGUF's BF16 weights kept bf16), ar.cpp's sampling: <|SPEECH_GENERATION_END|>
//               masked for the first 50 tokens, the logits rounded to bf16, top-k 50 (ties kept), temperature 1, a
//               draw from std::discrete_distribution with the request's std::mt19937 (the CPU path of audio.cpp's
//               HfSampler, so a seed gives audio.cpp's tokens wherever the logits round alike), up to the context of
//               2048 less the prompt; <|speech_N|> tokens are the codec's codes
//   codec       NeuCodec's decoder (fsq_audio_codec_runtime.cpp): FSQ levels (8 of 4) to project_out, fc, a k7
//               convolution, two ResNet blocks (GroupNorm 32, SiLU, k3), 12 transformer layers at 1024 (RMSNorm, 16
//               heads of 64 with RoPE whose position is the head's index, as the reference applies it, no causal mask,
//               SiLU MLP), two ResNet blocks, LayerNorm, the head to log-magnitude and phase (961 bins), the ISTFT
//               (n_fft 1920, hop 480, periodic Hann, "same" padding) at 24 kHz
//   long text   its line breaks made spaces, then pieces of at most 600 characters cut after a sentence, the seed one more for each piece; live
//               (Request::on_audio) a sentence is a piece: the codec's decoder looks at a whole piece
//
// Voice cloning needs NeuCodec's encoder (its w2v-BERT 2.0 semantic model and acoustic encoder, in the GGUF) which
// audio.cpp does not run either: not supported.
#include "speech_neutts.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using cpu_text::avector;
using Clock = std::chrono::steady_clock;

constexpr const char* kVoices[] = {"dave", "emily", "greta", "jo", "juliette", "mateo", "paul", "sophie", "steven"};
constexpr size_t kTextPiece = 600;
constexpr int64_t kContext = 2048;
constexpr int64_t kMinTokens = 50;
constexpr int64_t kTopK = 50;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (size_t at = 0; (at = s.find(from, at)) != std::string::npos; at += to.size()) s.replace(at, from.size(), to);
    return s;
}

// prompt.cpp's normalize_neutts_text
std::string normalize(std::string t) {
    t = replace_all(std::move(t), "\xE2\x80\x98", "'");
    t = replace_all(std::move(t), "\xE2\x80\x99", "'");
    t = replace_all(std::move(t), "\xE2\x80\x9C", "\"");
    t = replace_all(std::move(t), "\xE2\x80\x9D", "\"");
    t = replace_all(std::move(t), "\xE3\x80\x80", " ");
    return t;
}

size_t codepoints(const std::string& s) {
    size_t n = 0;
    for (const char c : s) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return n;
}

// Pieces of at most kTextPiece code points, cut after a sentence's end (. ! ? and a space), else after a space
std::vector<std::string> pieces_of(const std::string& text) {
    std::vector<std::string> out;
    std::string rest = trim(text);
    while (codepoints(rest) > kTextPiece) {
        size_t limit = 0, n = 0;
        for (size_t i = 0; i < rest.size(); ++i) {
            if ((static_cast<unsigned char>(rest[i]) & 0xC0) != 0x80 && ++n > kTextPiece) break;
            limit = i + 1;
        }
        size_t cut = std::string::npos;
        for (size_t i = limit; i-- > 1;)
            if (rest[i] == ' ' && (rest[i - 1] == '.' || rest[i - 1] == '!' || rest[i - 1] == '?')) {
                cut = i;
                break;
            }
        if (cut == std::string::npos) cut = rest.rfind(' ', limit);
        if (cut == std::string::npos || cut == 0) cut = limit;
        out.push_back(trim(rest.substr(0, cut)));
        rest = trim(rest.substr(cut));
    }
    if (!rest.empty()) out.push_back(rest);
    return out;
}

// A Linear [out, in] for cpu_text's GEMM (out padded to 16), its bias in fp32
struct Lin {
    avector<uint16_t> w;
    std::vector<float> b;
    cpu_text::Linear L;
    void make(const std::vector<float>& f, size_t out, size_t in, const std::vector<float>& bias = {}) {
        const size_t padded = (out + 15) / 16 * 16;
        w.assign(padded * in, 0);
        for (size_t o0 = 0; o0 < padded; o0 += 64) {
            const size_t width = std::min<size_t>(64, padded - o0);
            uint16_t* grp = w.data() + o0 * in;
            for (size_t o = 0; o < width && o0 + o < out; ++o)
                for (size_t i = 0; i < in; ++i) grp[(i / 2) * width * 2 + o * 2 + i % 2] = cpu_text::to_bf16(f[(o0 + o) * in + i]);
        }
        b = bias;
        if (!b.empty()) b.resize(padded, 0.f);
        L.w = w.data();
        L.b = b.empty() ? nullptr : b.data();
        L.out = padded;
        L.in = in;
    }
};

class NeuModel final : public NeuTts {
public:
    NeuModel(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        // the generator
        const json c = json::parse(text_of(g, "config.json"));
        cpu_decoder::Dims d;
        d.layers = c.at("num_hidden_layers").get<size_t>();
        d.dim = c.at("hidden_size").get<size_t>();
        d.ffn = c.at("intermediate_size").get<size_t>();
        d.heads = c.at("num_attention_heads").get<size_t>();
        d.kv_heads = c.at("num_key_value_heads").get<size_t>();
        d.head_dim = c.value("head_dim", d.dim / d.heads);
        d.eps = c.value("rms_norm_eps", 1e-6f);
        d.theta = c.contains("rope_parameters") ? c.at("rope_parameters").value("rope_theta", 1e4) : c.value("rope_theta", 1e4);
        context_ = std::min<int64_t>(c.value("max_position_embeddings", kContext), kContext);
        for (const auto& e : c.at("neuphonic").at("supported_emotions")) emotions_.push_back(e.get<std::string>());
        lm_ = cpu_decoder::load_qwen3(pool_, g, d, "backbone/model.layers.", "backbone/model.norm.weight", "backbone/model.embed_tokens.weight",
                                      "backbone/lm_head.weight", false, false);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        const double lm_s = since(t0);
        // the tokenizer and its control tokens
        // the 65536 <|speech_N|> added tokens are left out of the tokenizer the text goes through (the tokenizers library
        // takes 26 s to build their matcher, and a text never holds them); their ids are tokenizer.json's
        json tj = json::parse(text_of(g, "tokenizer.json"));
        std::map<std::string, int32_t> added;
        json kept = json::array();
        for (auto& t : tj.at("added_tokens")) {
            const std::string content = t.at("content").get<std::string>();
            added[content] = t.at("id").get<int32_t>();
            if (content.rfind("<|speech_", 0) != 0) kept.push_back(std::move(t));
        }
        tj["added_tokens"] = std::move(kept);
        tok_ = make_tokenizer(tj.dump());
        const double tok_s = since(t0) - lm_s;
        const auto one = [&](const std::string& t) {
            const auto it = added.find(t);
            if (it == added.end()) throw std::runtime_error("neutts: the tokenizer has no " + t);
            return it->second;
        };
        text_start_ = one("<|TEXT_PROMPT_START|>");
        text_end_ = one("<|TEXT_PROMPT_END|>");
        speech_start_ = one("<|SPEECH_GENERATION_START|>");
        speech_end_ = one("<|SPEECH_GENERATION_END|>");
        speech0_ = one("<|speech_0|>");
        speech_last_ = one("<|speech_65535|>");
        for (const std::string& e : emotions_)
            if (e != "neutral") {
                std::string u = "<|" + e + "|>";
                for (char& ch : u) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                emotion_ids_[e] = one(u);
            }
        // the voices
        for (const char* v : kVoices) {
            const gguf::Tensor& t = g.tensor(std::string("speaker_prompts/") + v);
            if (t.type != 26) throw std::runtime_error(std::string("neutts: voice ") + v + " is not int32");   // GGML_TYPE_I32
            Voice voice;
            voice.codes.resize(t.count());
            std::memcpy(voice.codes.data(), g.data(t), voice.codes.size() * 4);
            for (const int32_t code : voice.codes)
                if (code < 0 || speech0_ + code > speech_last_) throw std::runtime_error(std::string("neutts: voice ") + v + " has a code out of range");
            voice.text = trim(text_of(g, std::string("samples/") + v + ".txt"));
            voices_.emplace(v, std::move(voice));
            info_.voices += (info_.voices.empty() ? "" : "\n") + std::string(v);
        }
        // the codec's decoder
        load_codec(g);
        info_.model = "neutts";
        info_.sample_rate = static_cast<int>(out_rate_);
        info_.flags = kPresets | kInstruction | kLanguage;
        info_.languages = "en";
        info_.default_voice = "emily";
        if (timing())
            std::fprintf(stderr, "  timing neutts: loaded in %.2f s (generator %zu layers at %zu, %.2f GB, %.2f s; tokenizer %.2f s; codec %zu layers at %zu)\n",
                         since(t0), d.layers, d.dim, lm_.bytes() / 1e9, lm_s, tok_s, layers_.size(), H_);
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        check(r);
        // every piece's generator room, at the codec's 50 frames a second
        const size_t n = pieces(r).size();
        return n * static_cast<size_t>(context_) * hop_ + (r.on_audio ? Output::pauses_bound(n, info_.sample_rate) : 0);
    }

    std::vector<float> generate(const Request& r, const Progress& report) override {
        const Voice& v = check(r);
        const std::string emotion = r.instruction.empty() ? "neutral" : trim(r.instruction);
        const std::vector<text_chunking::Piece> texts = pieces(r);
        Output out(r, info_.sample_rate, live_rate_);
        const Progress progress = out.following(report);
        if (out.live()) out.sentences(texts);
        for (size_t i = 0; i < texts.size(); ++i) {
            std::vector<float> a;
            // live: a sentence that does not end, or says nothing, is made again
            for (int attempt = 0; attempt < out.attempts(); ++attempt) {
                const auto t0 = Clock::now();
                out.begin(false);
                const bool last = attempt + 1 == out.attempts();
                bool ended = false;
                const std::vector<int32_t> codes = speak(texts[i].text, v, emotion, Output::seed_of(r.seed + i, attempt), progress, i, texts.size(),
                                                         static_cast<int64_t>(out.most(attempt) * 50.0), ended);
                if (codes.empty() && last) throw std::runtime_error("neutts: no speech codes were generated");
                // STRIXFLOW_NEUTTS_DUMP: each piece's codes (int32) into that folder
                if (const char* dump = std::getenv("STRIXFLOW_NEUTTS_DUMP"); dump && *dump)
                    if (FILE* f = std::fopen((std::string(dump) + "/neutts_codes_" + std::to_string(i) + ".i32").c_str(), "wb")) {
                        std::fwrite(codes.data(), 4, codes.size(), f);
                        std::fclose(f);
                    }
                const double gen_s = since(t0);
                if (progress && !progress("decode", static_cast<int>(i), static_cast<int>(texts.size()))) throw Cancelled();
                if (!last && (!ended || codes.empty())) {
                    if (timing()) std::fprintf(stderr, "  timing neutts: piece %zu does not end after %zu codes in %.2f s: made again\n", i, codes.size(), gen_s);
                    continue;
                }
                const auto t1 = Clock::now();
                a = decode(codes);
                if (timing())
                    std::fprintf(stderr, "  timing neutts: piece %zu, %zu codes (%.2f s of audio) generated in %.2f s, decoded in %.2f s\n", i, codes.size(),
                                 a.size() / static_cast<double>(out_rate_), gen_s, since(t1));
                if (last || out.spoken(a)) break;
            }
            out.add(a);
            out.end(kPauses.after(texts[i].after));
        }
        return out.take();
    }

private:
    static constexpr Pauses kPauses{0.55, 0.3, 0.6};

    // The pieces the text is spoken in: live, its sentences. Each on one line: the model often ends its speech at a line break and
    // leaves the lines after it out
    static std::vector<text_chunking::Piece> pieces(const Request& r) {
        if (!r.on_audio) return text_chunking::whole_pieces(pieces_of(normalize(text_chunking::one_line(r.text))));
        std::vector<text_chunking::Piece> p = text_chunking::live_pieces(r.text, static_cast<int64_t>(kTextPiece), text_chunking::Mode::Default);
        for (text_chunking::Piece& t : p) t.text = normalize(text_chunking::one_line(t.text));
        return p;
    }

    struct Voice {
        std::vector<int32_t> codes;
        std::string text;
    };
    struct Res {
        std::vector<float> n1w, n1b, n2w, n2b;
        Lin c1, c2;
    };
    struct Layer {
        std::vector<float> n1, n2;
        Lin qkv, o, fc1, fc2;
    };

    const Voice& check(const Request& r) const {
        if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::invalid_argument("the text is empty");
        if (!r.voice_audio.empty()) throw std::invalid_argument("NeuTTS speaks in its own voices only (no cloning)");
        if (!r.language.empty() && r.language != "en" && r.language != "en-us") throw std::invalid_argument("NeuTTS speaks English only");
        const std::string emotion = r.instruction.empty() ? "neutral" : trim(r.instruction);
        if (std::find(emotions_.begin(), emotions_.end(), emotion) == emotions_.end())
            throw std::invalid_argument("NeuTTS's emotions (the instruction) are angry, disgusted, sad, happy, fearful, neutral and surprised, not '" + emotion + "'");
        const auto it = voices_.find(r.voice.empty() ? "emily" : r.voice);
        if (it == voices_.end()) throw std::invalid_argument("NeuTTS has no voice '" + r.voice + "' (sf_speech_info lists them)");
        return it->second;
    }

    // ---- the generator: the speech codes of one piece of text
    // most, ended: the most codes, and whether it came to its end before.
    std::vector<int32_t> speak(const std::string& text, const Voice& v, const std::string& emotion, uint64_t seed, const Progress& progress,
                               size_t piece, size_t pieces, int64_t most, bool& ended) {
        std::vector<int32_t> ids = {text_start_};
        if (emotion != "neutral") {
            const std::vector<int32_t> a = tok_(normalize(v.text)), b = tok_(text);
            ids.insert(ids.end(), a.begin(), a.end());
            ids.push_back(emotion_ids_.at(emotion));
            ids.insert(ids.end(), b.begin(), b.end());
        } else {
            const std::vector<int32_t> a = tok_(normalize(v.text) + " " + text);
            ids.insert(ids.end(), a.begin(), a.end());
        }
        ids.push_back(text_end_);
        ids.push_back(speech_start_);
        for (const int32_t code : v.codes) ids.push_back(speech0_ + code);
        const int64_t P = static_cast<int64_t>(ids.size());
        if (P + kMinTokens >= context_) throw std::invalid_argument("neutts: the text is too long for the model's context");
        const int64_t max_new = context_ - P;
        const size_t D = lm_.d.dim, V = lm_.d.vocab;
        cpu_decoder::KvCache cache(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, static_cast<size_t>(P) + 512);
        std::vector<float> x(static_cast<size_t>(P) * D), logits(V);
        decoder_->embed(ids.data(), static_cast<size_t>(P), x.data());
        decoder_->forward(cache, x.data(), static_cast<size_t>(P), logits.data());
        std::mt19937 rng(static_cast<uint32_t>(seed));
        // STRIXFLOW_NEUTTS_TOPK: another top-k (1: greedy, for comparisons with audio.cpp's top_k option)
        size_t top_k = kTopK;
        if (const char* k = std::getenv("STRIXFLOW_NEUTTS_TOPK"); k && std::atoi(k) > 0) top_k = static_cast<size_t>(std::atoi(k));
        std::vector<int32_t> order(V), cand;
        std::vector<double> weights;
        std::vector<int32_t> codes;
        for (int64_t step = 0; step < std::min(max_new, most); ++step) {
            if (progress && step % 25 == 0 &&
                !progress("step", static_cast<int>(piece * static_cast<size_t>(max_new) + static_cast<size_t>(step)), static_cast<int>(pieces * static_cast<size_t>(max_new))))
                throw Cancelled();
            // ar.cpp: the end masked before the minimum, the logits rounded to bf16
            if (step < kMinTokens) logits[static_cast<size_t>(speech_end_)] = -std::numeric_limits<float>::infinity();
            for (float& l : logits)
                if (std::isfinite(l)) l = cpu_text::bf16_to_f32(round_bf16(l));
            // top-k (HfLogitsProcessor::apply_top_k: the k-th score, every lower one dropped)
            for (size_t i = 0; i < V; ++i) order[i] = static_cast<int32_t>(i);
            std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k - 1), order.end(),
                             [&](int32_t a, int32_t b) { return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]; });
            const float threshold = logits[static_cast<size_t>(order[top_k - 1])];
            // the candidates in index order, weights exp(s - max) (build_candidates), the draw
            cand.clear();
            weights.clear();
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < V; ++i)
                if (std::isfinite(logits[i]) && logits[i] >= threshold) {
                    cand.push_back(static_cast<int32_t>(i));
                    mx = std::max(mx, logits[i]);
                }
            for (const int32_t t : cand) weights.push_back(std::exp(static_cast<double>(logits[static_cast<size_t>(t)] - mx)));
            std::discrete_distribution<size_t> pick(weights.begin(), weights.end());
            const int32_t tok = cand[pick(rng)];
            ended = tok == speech_end_ && step >= kMinTokens;
            if (ended) break;
            if (tok >= speech0_ && tok <= speech_last_) codes.push_back(tok - speech0_);
            if (step + 1 == max_new) break;
            decoder_->embed(&tok, 1, x.data());
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        return codes;
    }

    // round to nearest even bf16 (ggml_fp32_to_bf16)
    static uint16_t round_bf16(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if ((u & 0x7fffffff) > 0x7f800000) return static_cast<uint16_t>((u >> 16) | 64);
        return static_cast<uint16_t>((u + (0x7fff + ((u >> 16) & 1))) >> 16);
    }

    // ---- the codec's decoder
    void load_codec(const gguf::File& g) {
        const json c = json::parse(text_of(g, "neucodec_config.json"));
        H_ = c.at("hidden_size").get<size_t>();
        F_ = c.at("intermediate_size").get<size_t>();
        heads_ = c.at("num_attention_heads").get<size_t>();
        hd_ = c.at("head_dim").get<size_t>();
        Q_ = c.at("quantization_dim").get<size_t>();
        eps_ = c.value("rms_norm_eps", 1e-6f);
        theta_ = c.contains("rope_parameters") ? c.at("rope_parameters").value("rope_theta", 1e4) : 1e4;
        out_rate_ = c.at("output_sampling_rate").get<size_t>();
        for (const auto& l : c.at("quantization_levels")) levels_.push_back(l.get<int64_t>());
        if (heads_ * hd_ != H_ || c.value("num_key_value_heads", heads_) != heads_ || H_ % 32 != 0)
            throw std::runtime_error("neutts: an unsupported codec configuration");
        hop_ = 480;
        const std::string p = "codec/";
        const auto f = [&](const std::string& n) { return g.floats(p + n); };
        po_w_ = f("quantizer.project_out.weight");
        po_b_ = f("quantizer.project_out.bias");
        if (po_w_.size() != Q_ * levels_.size()) throw std::runtime_error("neutts: the codec's project_out is not its shape");
        fc_.make(f("acoustic_decoder.fc.weight"), H_, Q_, f("acoustic_decoder.fc.bias"));
        embed_.make(conv_rows(f("acoustic_decoder.embed.weight"), H_, H_, 7), H_, H_ * 7, f("acoustic_decoder.embed.bias"));
        const auto res = [&](const std::string& n) {
            Res r;
            r.n1w = f(n + "norm1.weight");
            r.n1b = f(n + "norm1.bias");
            r.n2w = f(n + "norm2.weight");
            r.n2b = f(n + "norm2.bias");
            r.c1.make(conv_rows(f(n + "conv1.weight"), H_, H_, 3), H_, H_ * 3, f(n + "conv1.bias"));
            r.c2.make(conv_rows(f(n + "conv2.weight"), H_, H_, 3), H_, H_ * 3, f(n + "conv2.bias"));
            return r;
        };
        for (int i = 0; g.has_tensor(p + "acoustic_decoder.prior_net." + std::to_string(i) + ".conv1.weight"); ++i)
            prior_.push_back(res("acoustic_decoder.prior_net." + std::to_string(i) + "."));
        for (int i = 0; g.has_tensor(p + "acoustic_decoder.post_net." + std::to_string(i) + ".conv1.weight"); ++i)
            post_.push_back(res("acoustic_decoder.post_net." + std::to_string(i) + "."));
        for (int i = 0; g.has_tensor(p + "acoustic_decoder.layers." + std::to_string(i) + ".self_attn.q_proj.weight"); ++i) {
            const std::string n = "acoustic_decoder.layers." + std::to_string(i) + ".";
            Layer L;
            L.n1 = f(n + "input_layernorm.weight");
            L.n2 = f(n + "post_attention_layernorm.weight");
            std::vector<float> w = f(n + "self_attn.q_proj.weight");
            for (const char* k : {"self_attn.k_proj.weight", "self_attn.v_proj.weight"}) {
                const std::vector<float> x = f(n + k);
                w.insert(w.end(), x.begin(), x.end());
            }
            L.qkv.make(w, 3 * H_, H_);
            L.o.make(f(n + "self_attn.o_proj.weight"), H_, H_);
            L.fc1.make(f(n + "mlp.fc1.weight"), F_, H_);
            L.fc2.make(f(n + "mlp.fc2.weight"), H_, F_);
            layers_.push_back(std::move(L));
        }
        nw_ = f("acoustic_decoder.norm.weight");
        nb_ = f("acoustic_decoder.norm.bias");
        bins_ = hop_ * 2 + 1;
        head_.make(f("acoustic_decoder.head.linear.weight"), 2 * bins_, H_, f("acoustic_decoder.head.linear.bias"));
        // the ISTFT's tables: the periodic Hann window, cos / sin [bins][n_fft]
        const size_t N = hop_ * 4;
        window_.resize(N);
        for (size_t i = 0; i < N; ++i) window_[i] = 0.5f - 0.5f * std::cos(2.0f * 3.14159265358979323846f * static_cast<float>(i) / static_cast<float>(N));
        cos_.resize(bins_ * N);
        sin_.resize(bins_ * N);
        for (size_t k = 0; k < bins_; ++k)
            for (size_t n = 0; n < N; ++n) {
                const double a = 2.0 * 3.14159265358979323846 * static_cast<double>(k * n % N) / static_cast<double>(N);
                cos_[k * N + n] = static_cast<float>(std::cos(a));
                sin_[k * N + n] = static_cast<float>(std::sin(a));
            }
        // rope of the heads' index (the reference's positions are the head axis)
        const size_t half = hd_ / 2;
        rcos_.resize(heads_ * half);
        rsin_.resize(heads_ * half);
        for (size_t h = 0; h < heads_; ++h)
            for (size_t i = 0; i < half; ++i) {
                const float inv = static_cast<float>(1.0 / std::pow(theta_, static_cast<double>(2 * i) / static_cast<double>(hd_)));
                const double a = static_cast<double>(static_cast<float>(h) * inv);
                rcos_[h * half + i] = static_cast<float>(std::cos(a));
                rsin_[h * half + i] = static_cast<float>(std::sin(a));
            }
    }

    // A Conv1d weight [out][in][k] as GEMM rows [out][k in] (an im2col row is the k taps' channels in turn)
    static std::vector<float> conv_rows(const std::vector<float>& w, size_t out, size_t in, size_t k) {
        std::vector<float> r(w.size());
        for (size_t o = 0; o < out; ++o)
            for (size_t i = 0; i < in; ++i)
                for (size_t t = 0; t < k; ++t) r[o * in * k + t * in + i] = w[(o * in + i) * k + t];
        return r;
    }

    // y [T][C] = conv1d(x [T][C], k, pad k / 2) through the GEMM
    void conv(const float* x, size_t T, const Lin& L, size_t k, float* y, bool add) {
        const size_t C = H_, K = C * k, half = k / 2;
        avector<uint16_t> col(T * K);
        pool_.run(T, [&](size_t t) {
            uint16_t* dst = col.data() + t * K;
            for (size_t j = 0; j < k; ++j) {
                const ptrdiff_t s = static_cast<ptrdiff_t>(t + j) - static_cast<ptrdiff_t>(half);
                if (s < 0 || s >= static_cast<ptrdiff_t>(T)) std::memset(dst + j * C, 0, C * 2);
                else cpu_text::bf16_row(isa_, x + static_cast<size_t>(s) * C, nullptr, 1.f, dst + j * C, C);
            }
        });
        cpu_text::gemm(pool_, isa_, T, {{col.data(), K, &L.L, y, C, add}});
    }

    // GroupNorm (32 groups over the channels and every frame, eps 1e-6) and SiLU of x [T][C] into y
    void group_norm_silu(const float* x, size_t T, const std::vector<float>& w, const std::vector<float>& b, float* y) {
        const size_t C = H_, G = 32, cg = C / G;
        std::vector<double> mean(G), rstd(G);
        pool_.run(G, [&](size_t g) {
            double s = 0, q = 0;
            for (size_t t = 0; t < T; ++t)
                for (size_t c = g * cg; c < (g + 1) * cg; ++c) s += x[t * C + c];
            const double m = s / static_cast<double>(T * cg);
            for (size_t t = 0; t < T; ++t)
                for (size_t c = g * cg; c < (g + 1) * cg; ++c) q += (x[t * C + c] - m) * (x[t * C + c] - m);
            mean[g] = m;
            rstd[g] = 1.0 / std::sqrt(q / static_cast<double>(T * cg) + 1e-6);
        });
        pool_.run(T, [&](size_t t) {
            for (size_t c = 0; c < C; ++c) {
                const size_t g = c / cg;
                const float v = static_cast<float>((x[t * C + c] - mean[g]) * rstd[g]) * w[c] + b[c];
                y[t * C + c] = cpu_text::silu(v);
            }
        });
    }

    void resnet(std::vector<float>& x, size_t T, const Res& r) {
        std::vector<float> h(x.size()), h2(x.size());
        group_norm_silu(x.data(), T, r.n1w, r.n1b, h.data());
        conv(h.data(), T, r.c1, 3, h2.data(), false);
        group_norm_silu(h2.data(), T, r.n2w, r.n2b, h.data());
        conv(h.data(), T, r.c2, 3, x.data(), true);
    }

    std::vector<float> decode(const std::vector<int32_t>& codes) {
        const size_t T = codes.size(), C = H_, L = levels_.size();
        // FSQ levels, project_out (fp32), fc
        std::vector<float> q(T * Q_);
        pool_.run(T, [&](size_t t) {
            std::vector<float> lv(L);
            int64_t basis = 1;
            for (size_t d = 0; d < L; ++d) {
                lv[d] = static_cast<float>((codes[t] / basis) % levels_[d]) * (2.0f / static_cast<float>(levels_[d] - 1)) - 1.0f;
                basis *= levels_[d];
            }
            for (size_t o = 0; o < Q_; ++o) {
                float s = po_b_[o];
                for (size_t d = 0; d < L; ++d) s += po_w_[o * L + d] * lv[d];
                q[t * Q_ + o] = s;
            }
        });
        avector<uint16_t> xb(T * std::max({Q_, F_, C}));
        pool_.run(T, [&](size_t t) { cpu_text::bf16_row(isa_, q.data() + t * Q_, nullptr, 1.f, xb.data() + t * Q_, Q_); });
        std::vector<float> h(T * C), x(T * C);
        cpu_text::gemm(pool_, isa_, T, {{xb.data(), Q_, &fc_.L, h.data(), C, false}});
        conv(h.data(), T, embed_, 7, x.data(), false);
        for (const Res& r : prior_) resnet(x, T, r);
        // the transformer layers
        std::vector<float> nrm(T * C), qkv(T * 3 * C), core(T * C), ff(T * F_);
        const size_t half = hd_ / 2;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd_));
        for (const Layer& Ly : layers_) {
            pool_.run(T, [&](size_t t) {
                cpu_text::bf16_row(isa_, x.data() + t * C, Ly.n1.data(), cpu_text::rms_scale(x.data() + t * C, C, eps_), xb.data() + t * C, C);
            });
            cpu_text::gemm(pool_, isa_, T, {{xb.data(), C, &Ly.qkv.L, qkv.data(), 3 * C, false}});
            pool_.run(T, [&](size_t t) {
                for (size_t part = 0; part < 2; ++part)
                    for (size_t hh = 0; hh < heads_; ++hh)
                        cpu_text::rotate(qkv.data() + t * 3 * C + part * C + hh * hd_, half, 0, half, rcos_.data() + hh * half, rsin_.data() + hh * half);
            });
            cpu_text::attention(pool_, qkv.data(), 3 * C, qkv.data() + C, 3 * C, qkv.data() + 2 * C, 3 * C, core.data(), C, T, heads_, heads_, hd_,
                                scale, false);
            pool_.run(T, [&](size_t t) { cpu_text::bf16_row(isa_, core.data() + t * C, nullptr, 1.f, xb.data() + t * C, C); });
            cpu_text::gemm(pool_, isa_, T, {{xb.data(), C, &Ly.o.L, x.data(), C, true}});
            pool_.run(T, [&](size_t t) {
                cpu_text::bf16_row(isa_, x.data() + t * C, Ly.n2.data(), cpu_text::rms_scale(x.data() + t * C, C, eps_), xb.data() + t * C, C);
            });
            cpu_text::gemm(pool_, isa_, T, {{xb.data(), C, &Ly.fc1.L, ff.data(), F_, false}});
            pool_.run(T, [&](size_t t) {
                float* r = ff.data() + t * F_;
                for (size_t i = 0; i < F_; ++i) r[i] = cpu_text::silu(r[i]);
                cpu_text::bf16_row(isa_, r, nullptr, 1.f, xb.data() + t * F_, F_);
            });
            cpu_text::gemm(pool_, isa_, T, {{xb.data(), F_, &Ly.fc2.L, x.data(), C, true}});
        }
        for (const Res& r : post_) resnet(x, T, r);
        // LayerNorm, the head
        pool_.run(T, [&](size_t t) {
            const float* r = x.data() + t * C;
            double s = 0, sq = 0;
            for (size_t c = 0; c < C; ++c) s += r[c];
            const double m = s / static_cast<double>(C);
            for (size_t c = 0; c < C; ++c) sq += (r[c] - m) * (r[c] - m);
            const float rs = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(C) + eps_));
            for (size_t c = 0; c < C; ++c) nrm[t * C + c] = static_cast<float>(r[c] - m) * rs * nw_[c] + nb_[c];
            cpu_text::bf16_row(isa_, nrm.data() + t * C, nullptr, 1.f, xb.data() + t * C, C);
        });
        const size_t O = head_.L.out;
        std::vector<float> spec(T * O);
        cpu_text::gemm(pool_, isa_, T, {{xb.data(), C, &head_.L, spec.data(), O, false}});
        return istft(spec, T, O);
    }

    // istft_graph.cpp's host ISTFT: magnitude exp(x) at most 100 and phase, the inverse real FFT (1 / n_fft), the
    // window's overlap-add over its squared sum, (n_fft - hop) / 2 trimmed each side
    std::vector<float> istft(const std::vector<float>& spec, size_t T, size_t ld) {
        const size_t N = hop_ * 4, B = bins_;
        std::vector<float> frames(T * N);
        pool_.run(T, [&](size_t t) {
            const float* row = spec.data() + t * ld;
            std::vector<float> re(B), im(B);
            for (size_t k = 0; k < B; ++k) {
                const float mag = std::min(std::exp(row[k]), 100.0f), ph = row[B + k];
                re[k] = mag * std::cos(ph);
                im[k] = mag * std::sin(ph);
            }
            // x[n] = (re0 + re_{N/2} (-1)^n + 2 sum_{k=1}^{N/2-1} (re_k cos - im_k sin)) / N
            float* o = frames.data() + t * N;
            for (size_t n = 0; n < N; ++n) o[n] = re[0] + re[B - 1] * ((n & 1) ? -1.f : 1.f);
            for (size_t k = 1; k + 1 < B; ++k) {
                const float a = 2.f * re[k], b = -2.f * im[k];
                const float* c = cos_.data() + k * N;
                const float* s = sin_.data() + k * N;
                for (size_t n = 0; n < N; ++n) o[n] += a * c[n] + b * s[n];
            }
            for (size_t n = 0; n < N; ++n) o[n] = o[n] / static_cast<float>(N) * window_[n];
        });
        const size_t size = (T - 1) * hop_ + N, pad = (N - hop_) / 2;
        std::vector<float> folded(size, 0.f), env(size, 0.f);
        for (size_t t = 0; t < T; ++t)
            for (size_t n = 0; n < N; ++n) {
                folded[t * hop_ + n] += frames[t * N + n];
                env[t * hop_ + n] += window_[n] * window_[n];
            }
        std::vector<float> audio(size - 2 * pad);
        for (size_t i = 0; i < audio.size(); ++i) audio[i] = env[i + pad] > 1e-11f ? folded[i + pad] / env[i + pad] : 0.f;
        return audio;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Info info_;
    Tokenize tok_;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    int64_t context_ = kContext;
    int32_t text_start_ = 0, text_end_ = 0, speech_start_ = 0, speech_end_ = 0, speech0_ = 0, speech_last_ = 0;
    std::vector<std::string> emotions_;
    std::map<std::string, int32_t> emotion_ids_;
    std::map<std::string, Voice> voices_;
    LiveRate live_rate_{0.56, 1.0, 0.5};
    // the codec
    size_t H_ = 0, F_ = 0, heads_ = 0, hd_ = 0, Q_ = 0, hop_ = 480, bins_ = 0, out_rate_ = 24000;
    float eps_ = 1e-6f;
    double theta_ = 1e4;
    std::vector<int64_t> levels_;
    std::vector<float> po_w_, po_b_, nw_, nb_, window_, cos_, sin_, rcos_, rsin_;
    Lin fc_, embed_, head_;
    std::vector<Res> prior_, post_;
    std::vector<Layer> layers_;
};

}  // namespace

bool is_neutts(const gguf::File& g, std::string* why) {
    for (const char* f : {"config.json", "tokenizer.json", "neucodec_config.json"})
        if (!g.has_file(f)) {
            if (why) *why = std::string("it has no ") + f;
            return false;
        }
    for (const char* v : kVoices)
        if (!g.has_tensor(std::string("speaker_prompts/") + v)) {
            if (why) *why = std::string("it has no voice ") + v;
            return false;
        }
    if (!g.has_tensor("backbone/model.embed_tokens.weight") || !g.has_tensor("codec/acoustic_decoder.head.linear.weight")) {
        if (why) *why = "it has no NeuTTS generator or NeuCodec decoder";
        return false;
    }
    return true;
}

std::unique_ptr<NeuTts> make_neutts(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer) {
    return std::make_unique<NeuModel>(std::move(g), make_tokenizer);
}

}  // namespace open_diffusion::speech

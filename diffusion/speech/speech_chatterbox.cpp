// Chatterbox Turbo (Resemble AI's, audio.cpp's chatterbox_turbo family) from audio.cpp's GGUF: English speech in the
// model's built-in voice, with the model's paralinguistic tags ([laugh], [sigh], ... in the text). Everything on the CPU:
// the T3 language model is a token-by-token generator (too small a step for the NPU), and S3Gen's two-step flow and
// vocoder are small (the reasons the flow stays here are in the README's "Chatterbox Turbo" section).
//
//   text        tts_turbo.py's punc_norm (audio.cpp's chatterbox_turbo_punc_norm: the first letter capitalised, runs of
//               whitespace made one space, LLM punctuation replaced, a full stop added when the text ends without
//               . ! ? - ,), the GPT-2 BPE (the GGUF's vocab.json / merges.txt) with the 19 tags as added tokens; the text
//               cut in chunks of at most 128 code points as audio.cpp's split_text_chunks (Default mode: after the last
//               sentence stop that fits, else the last clause break, else the last word), each chunk spoken alone and
//               the audio joined; live (Request::on_audio) a chunk is a sentence or a part of one
//   T3          GPT-2 medium (24 layers at 1024, 16 heads of 64, LayerNorm, GELU tanh, learned positions over the whole
//               sequence) on the shared CPU decoder (cpu_decoder.hpp, load_gpt2; Q8_0 kept 8-bit): the conditioning
//               (the built-in speaker embedding through cond.spkr_enc, the 375 prompt speech tokens) prefilled once at
//               load, then the text tokens and <start_speech>; t3_turbo_component.cpp's sampling: the repetition
//               penalty 1.2 over every token so far (the start token included), temperature 0.8, top-k 1000, top-p
//               0.95, a draw by audio.cpp's Mersenne Twister (TurboMt19937, the seed; 0 is 0x2A2A2A2A) and 53-bit
//               uniform over the softmax; up to 1000 tokens or <stop_speech>
//   S3Gen       the speech tokens below 6561 and three silence tokens (4299) after the built-in voice's 250 prompt
//               tokens; CosyVoice2's flow (chatterbox s3gen): the token embedding, the upsampling Conformer encoder (6
//               layers, the 2x upsample, 4 layers; espnet relative positions), encoder_proj to 80, the x-vector through
//               spk_embed_affine_layer; the meanflow decoder (a causal 1-D UNet: one down block, 12 mid blocks, one up
//               block, each a ResNet block and 4 transformer blocks at 256, 8 heads of 64) run twice, t 0 -> 0.5 -> 1,
//               from Gaussian noise, the prompt's 500 mel frames as its condition; the prompt's frames dropped
//   HiFT        the F0 predictor, the harmonic source (9 harmonics, NSF), the vocoder (upsampling 8 5 3, ResBlocks with
//               Snake, the source's STFT fused per stage), the ISTFT (n_fft 16, hop 4) at 24 kHz, the first 20 ms
//               silenced and the next 20 ms faded in (s3gen.py's trim_fade)
//
// The noise of the flow and of the harmonic source is our own (std::mt19937_64 from the seed): audio.cpp's is an
// emulation of PyTorch's CUDA generator, so a waveform is not audio.cpp's even where the speech tokens are.
// Voice cloning needs the voice encoder, the S3 tokenizer and CAMPPlus, which audio.cpp's GGUF does not hold (its
// repack leaves them out): not supported, as in audio.cpp.
#include "speech_chatterbox.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using cpu_decoder::DLinear;
using cpu_text::avector;
using Clock = std::chrono::steady_clock;

constexpr int32_t kStartSpeech = 6561, kStopSpeech = 6562, kSilence = 4299, kSpeechCodes = 6561;
constexpr size_t kChunk = 128;
constexpr int64_t kMaxTokens = 1000;
constexpr float kTemperature = 0.8f, kTopP = 0.95f, kRepetition = 1.2f;
constexpr int64_t kTopK = 1000;
constexpr double kPi = 3.14159265358979323846;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

std::vector<int32_t> ints_of(const gguf::File& g, const std::string& name) {
    const gguf::Tensor& t = g.tensor(name);
    if (t.type != 26) throw std::runtime_error("chatterbox: " + name + " is not int32");   // GGML_TYPE_I32
    std::vector<int32_t> v(t.count());
    std::memcpy(v.data(), g.data(t), v.size() * 4);
    return v;
}

// ---------------------------------------------------------------------------------------------------- the text

// tts_turbo.py's punc_norm (audio.cpp's chatterbox_turbo_punc_norm)
std::string punc_norm(const std::string& text) {
    if (text.empty()) return "You need to add some text for me to talk.";
    std::string t = text;
    if (std::islower(static_cast<unsigned char>(t.front()))) t.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(t.front())));
    {
        std::string c;
        bool space = false;
        for (const char ch : t) {
            if (std::isspace(static_cast<unsigned char>(ch))) {
                space = true;
                continue;
            }
            if (space && !c.empty()) c += ' ';
            space = false;
            c += ch;
        }
        t = std::move(c);
    }
    static const std::pair<const char*, const char*> kReplace[] = {
        {"\xE2\x80\xA6", ", "}, {":", ","}, {"\xE2\x80\x94", "-"}, {"\xE2\x80\x93", "-"}, {" ,", ","},
        {"\xE2\x80\x9C", "\""}, {"\xE2\x80\x9D", "\""}, {"\xE2\x80\x98", "'"}, {"\xE2\x80\x99", "'"},
    };
    for (const auto& [from, to] : kReplace) {
        const std::string f = from, r = to;
        for (size_t at = 0; (at = t.find(f, at)) != std::string::npos; at += r.size()) t.replace(at, f.size(), r);
    }
    while (!t.empty() && t.back() == ' ') t.pop_back();
    if (t.empty() || std::string(".!?-,").find(t.back()) == std::string::npos) t += '.';
    return t;
}

std::string trim_ascii(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// audio.cpp's split_text_chunks, Default mode (text/chunking.cpp: split_word_ranges, pack_word_ranges; the CJK rules
// left out, the model speaks English)
std::vector<std::string> split_chunks(const std::string& text, size_t budget) {
    const std::string t = trim_ascii(text);
    if (t.empty()) return {};
    struct Span { size_t start, end; };
    std::vector<Span> spans;
    for (size_t p = 0; p < t.size();) {
        const unsigned char c = static_cast<unsigned char>(t[p]);
        const size_t w = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (w == 0 || p + w > t.size()) throw std::invalid_argument("the text is not valid UTF-8");
        spans.push_back({p, p + w});
        p += w;
    }
    if (spans.size() <= budget) return {t};
    const auto tok = [&](size_t i) { return t.substr(spans[i].start, spans[i].end - spans[i].start); };
    const auto space = [&](size_t i) { return spans[i].end - spans[i].start == 1 && std::isspace(static_cast<unsigned char>(t[spans[i].start])); };
    const auto sentence = [](const std::string& s) { return s == "." || s == "!" || s == "?" || s == "\xE3\x80\x82" || s == "\xEF\xBC\x81" || s == "\xEF\xBC\x9F"; };
    const auto clause = [](const std::string& s) { return s == "," || s == ";" || s == ":" || s == "\xEF\xBC\x8C" || s == "\xE3\x80\x81" || s == "\xEF\xBC\x9B" || s == "\xEF\xBC\x9A"; };
    struct Word { size_t s0, s1, b0, b1; bool sentence, clause; };
    std::vector<Word> words;
    for (size_t p = 0; p < spans.size();) {
        while (p < spans.size() && space(p)) ++p;
        if (p >= spans.size()) break;
        size_t e = p + 1;
        while (e < spans.size() && !space(e)) ++e;
        const std::string last = tok(e - 1);
        words.push_back({p, e, spans[p].start, spans[e - 1].end, sentence(last), clause(last)});
        p = e;
    }
    std::vector<std::string> out;
    for (size_t ws = 0; ws < words.size();) {
        size_t hard = ws;
        while (hard < words.size() && words[hard].s1 - words[ws].s0 <= budget) ++hard;
        if (hard == ws) hard = ws + 1;
        size_t end = hard;
        if (hard < words.size() && hard > ws + 1) {
            bool at_sentence = false;
            for (size_t i = hard; i > ws + 1; --i)
                if (words[i - 1].sentence) {
                    end = i;
                    at_sentence = true;
                    break;
                }
            if (!at_sentence)
                for (size_t i = hard; i > ws + 1; --i)
                    if (words[i - 1].clause) {
                        end = i;
                        break;
                    }
        }
        const std::string c = trim_ascii(t.substr(words[ws].b0, words[end - 1].b1 - words[ws].b0));
        if (!c.empty()) out.push_back(c);
        ws = end;
    }
    return out;
}

// A tokenizer.json for the tokenizers library from audio.cpp's GPT-2 sidecars (vocab.json, merges.txt and the
// added tags), with GPT-2's byte-level pre-tokenizer
std::string tokenizer_json(const gguf::File& g) {
    json t;
    t["version"] = "1.0";
    t["truncation"] = nullptr;
    t["padding"] = nullptr;
    json added = json::array();
    const json specials = json::parse(text_of(g, "chatterbox_turbo_special_tokens.json"));
    json vocab = json::parse(text_of(g, "chatterbox_turbo_vocab.json"));
    if (vocab.contains("<|endoftext|>"))
        added.push_back({{"id", vocab.at("<|endoftext|>")}, {"content", "<|endoftext|>"}, {"single_word", false}, {"lstrip", false},
                         {"rstrip", false}, {"normalized", false}, {"special", true}});
    for (const auto& s : specials)
        added.push_back({{"id", s.at("id")}, {"content", s.at("token")}, {"single_word", false}, {"lstrip", false}, {"rstrip", false},
                         {"normalized", false}, {"special", true}});
    t["added_tokens"] = added;
    t["normalizer"] = nullptr;
    t["pre_tokenizer"] = {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", true}};
    t["post_processor"] = nullptr;
    t["decoder"] = {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}};
    json merges = json::array();
    const std::string m = text_of(g, "chatterbox_turbo_merges.txt");
    for (size_t a = 0; a < m.size();) {
        size_t b = m.find('\n', a);
        if (b == std::string::npos) b = m.size();
        std::string line = m.substr(a, b - a);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line.rfind("#version", 0) != 0) merges.push_back(line);
        a = b + 1;
    }
    t["model"] = {{"type", "BPE"}, {"dropout", nullptr}, {"unk_token", nullptr}, {"continuing_subword_prefix", ""},
                  {"end_of_word_suffix", ""}, {"fuse_unk", false}, {"byte_fallback", false}, {"vocab", std::move(vocab)},
                  {"merges", std::move(merges)}};
    return t.dump();
}

// ---------------------------------------------------------------------------------------------------- T3's sampling

// audio.cpp's TurboMt19937 (PyTorch's CPU generator's Mersenne Twister) and its 53-bit uniform
class Mt {
public:
    explicit Mt(uint32_t seed) {
        s_[0] = seed;
        for (size_t i = 1; i < 624; ++i) s_[i] = 1812433253U * (s_[i - 1] ^ (s_[i - 1] >> 30U)) + static_cast<uint32_t>(i);
    }
    uint32_t next() {
        if (--left_ == 0) twist();
        uint32_t v = s_[at_++];
        v ^= v >> 11U;
        v ^= (v << 7U) & 0x9d2c5680U;
        v ^= (v << 15U) & 0xefc60000U;
        v ^= v >> 18U;
        return v;
    }
    double uniform() {
        const uint64_t hi = next(), lo = next();
        return static_cast<double>(((hi << 32U) | lo) & ((uint64_t(1) << 53) - 1)) * (1.0 / static_cast<double>(uint64_t(1) << 53));
    }

private:
    static uint32_t mix(uint32_t a, uint32_t b) { return (((a & 0x80000000U) | (b & 0x7fffffffU)) >> 1U) ^ ((b & 1U) ? 0x9908b0dfU : 0U); }
    void twist() {
        left_ = 624;
        at_ = 0;
        size_t o = 0;
        for (size_t c = 0; c < 624 - 397; ++c, ++o) s_[o] = s_[o + 397] ^ mix(s_[o], s_[o + 1]);
        for (size_t c = 0; c < 397 - 1; ++c, ++o) s_[o] = s_[o + 397 - 624] ^ mix(s_[o], s_[o + 1]);
        s_[o] = s_[o + 397 - 624] ^ mix(s_[o], s_[0]);
    }
    std::array<uint32_t, 624> s_{};
    int left_ = 1;
    size_t at_ = 0;
};

// softmax as t3_turbo_runtime.h's softmax_into (float exp, double sum, float quotient)
void softmax(const std::vector<float>& l, std::vector<float>& p) {
    float mx = -std::numeric_limits<float>::infinity();
    for (const float v : l) mx = std::max(mx, v);
    p.assign(l.size(), 0.f);
    double s = 0;
    for (size_t i = 0; i < l.size(); ++i) s += static_cast<double>(p[i] = std::exp(l[i] - mx));
    for (float& v : p) v = static_cast<float>(static_cast<double>(v) / s);
}

// One token from the logits (t3_turbo_component.cpp: repetition penalty, temperature, top-k, top-p, the draw)
int32_t sample_turbo(std::vector<float>& l, const std::vector<int32_t>& seen_ids, Mt& rng, std::vector<float>& p,
                     std::vector<size_t>& order, std::vector<uint8_t>& mark) {
    const size_t V = l.size();
    mark.assign(V, 0);
    for (const int32_t id : seen_ids) {
        if (id < 0 || static_cast<size_t>(id) >= V || mark[static_cast<size_t>(id)]) continue;
        mark[static_cast<size_t>(id)] = 1;
        float& v = l[static_cast<size_t>(id)];
        v = v < 0.f ? v * kRepetition : v / kRepetition;
    }
    for (float& v : l) v /= kTemperature;
    if (kTopK > 0 && kTopK < static_cast<int64_t>(V)) {
        std::vector<float> s = l;
        std::nth_element(s.begin(), s.begin() + (kTopK - 1), s.end(), std::greater<float>());
        const float th = s[static_cast<size_t>(kTopK - 1)];
        for (float& v : l)
            if (v < th) v = -std::numeric_limits<float>::infinity();
    }
    softmax(l, p);
    order.resize(V);
    for (size_t i = 0; i < V; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p[a] > p[b]; });
    mark.assign(V, 0);
    float cum = 0.f;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        cum += p[*it];
        if (cum <= 1.f - kTopP) mark[*it] = 1;
    }
    mark[order[0]] = 0;
    for (size_t i = 0; i < V; ++i)
        if (mark[i]) l[i] = -std::numeric_limits<float>::infinity();
    softmax(l, p);
    const double draw = rng.uniform();
    double c = 0;
    for (size_t i = 0; i < V; ++i) {
        c += static_cast<double>(p[i]);
        if (draw < c) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(V - 1);
}

// ---------------------------------------------------------------------------------------------------- S3Gen's parts

// Standard normal values from a 64-bit Mersenne Twister (Box-Muller, both values used)
struct Gauss {
    std::mt19937_64 rng;
    explicit Gauss(uint64_t seed) : rng(seed) {}
    void fill(float* x, size_t n) {
        for (size_t i = 0; i < n; i += 2) {
            const double u1 = (static_cast<double>(rng() >> 11) + 1.0) * (1.0 / 9007199254740993.0);
            const double u2 = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
            const double r = std::sqrt(-2.0 * std::log(u1));
            x[i] = static_cast<float>(r * std::cos(2 * kPi * u2));
            if (i + 1 < n) x[i + 1] = static_cast<float>(r * std::sin(2 * kPi * u2));
        }
    }
    double uniform() { return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0); }
};

// A 1-D convolution's weights [out][in][k] (fp32) and bias
struct Conv {
    std::vector<float> w, b;
    size_t out = 0, in = 0, k = 0;
};

struct Norm {
    std::vector<float> w, b;
};

float mish(float x) {
    const float sp = x > 20.f ? x : std::log1p(std::exp(x));
    return x * std::tanh(sp);
}

float gelu_erf(float x) { return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f)); }

class ChatterboxModel final : public NeuTts {
public:
    ChatterboxModel(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        // T3
        cpu_decoder::Dims d;
        d.layers = 0;
        while (g.has_tensor("t3/blk." + std::to_string(d.layers) + ".attn_qkv.weight")) ++d.layers;
        d.dim = static_cast<size_t>(g.tensor("t3/blk.0.attn_output.weight").shape[0]);
        d.ffn = static_cast<size_t>(g.tensor("t3/blk.0.ffn_fc.weight").shape[0]);
        d.head_dim = 64;
        d.heads = d.kv_heads = d.dim / d.head_dim;
        d.eps = 1e-5f;
        lm_ = cpu_decoder::load_gpt2(pool_, g, d, "t3/blk.", "t3/output_norm", "t3/speech_emb.weight", "t3/speech_head", true);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        speech_vocab_ = lm_.d.vocab;
        text_emb_ = cpu_decoder::Embedding(g, "t3/text_emb.weight", d.dim);
        wpe_ = cpu_decoder::Embedding(g, "t3/wpe.weight", d.dim);
        // the built-in voice's conditioning, prefilled once: the speaker projection (in double, as audio.cpp) and the
        // prompt speech tokens, with their positions
        {
            const std::vector<float> spk = g.floats("conds/t3.speaker_emb");
            const size_t S = spk.size();
            const std::vector<float> w = g.floats("t3/cond.spkr_enc.weight", d.dim * S), b = g.floats("t3/cond.spkr_enc.bias", d.dim);
            const std::vector<int32_t> prompt = ints_of(g, "conds/t3.speech_prompt_tokens");
            cond_len_ = 1 + prompt.size();
            std::vector<float> x(cond_len_ * d.dim), pos(d.dim);
            for (size_t o = 0; o < d.dim; ++o) {
                double v = b[o];
                for (size_t i = 0; i < S; ++i) v += static_cast<double>(w[o * S + i]) * static_cast<double>(spk[i]);
                x[o] = static_cast<float>(v);
            }
            decoder_->embed(prompt.data(), prompt.size(), x.data() + d.dim);
            for (size_t r = 0; r < cond_len_; ++r) {
                wpe_.row(static_cast<int32_t>(r), pos.data());
                for (size_t e = 0; e < d.dim; ++e) x[r * d.dim + e] += pos[e];
            }
            prefix_.init(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, cond_len_);
            decoder_->forward(prefix_, x.data(), cond_len_, nullptr);
        }
        const double lm_s = since(t0);
        tok_ = make_tokenizer(tokenizer_json(g));
        load_s3gen(g);
        info_.model = "chatterbox_turbo";
        info_.sample_rate = 24000;
        info_.flags = kLanguage;
        info_.languages = "en";
        info_.voices = "default";
        info_.default_voice = "default";
        if (timing())
            std::fprintf(stderr, "  timing chatterbox: loaded in %.2f s (T3 %zu layers at %zu, %.2f GB, prefix of %zu rows, %.2f s)\n",
                         since(t0), d.layers, d.dim, lm_.bytes() / 1e9, cond_len_, lm_s);
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        check(r);
        // every chunk's token limit (plus the three silence tokens) at 960 samples a token
        const size_t n = chunks_of(r).size();
        return n * static_cast<size_t>(kMaxTokens + 3) * 960 + (r.on_audio ? Output::pauses_bound(n, info_.sample_rate) : 0);
    }

    std::vector<float> generate(const Request& r, const Progress& report) override {
        check(r);
        const std::vector<text_chunking::Piece> chunks = chunks_of(r);
        Output out(r, info_.sample_rate, live_rate_);
        const Progress progress = out.following(report);
        if (out.live()) out.sentences(chunks);
        for (size_t i = 0; i < chunks.size(); ++i) {
            std::vector<float> a;
            // live: a sentence that does not end, or says nothing, is made again
            for (int attempt = 0; attempt < out.attempts(); ++attempt) {
                const auto t0 = Clock::now();
                out.begin(false);
                const bool last = attempt + 1 == out.attempts();
                bool ended = false;
                const uint64_t seed = Output::seed_of(r.seed, attempt);
                const std::vector<int32_t> tokens = speak(chunks[i].text, seed, progress, i, chunks.size(), static_cast<int64_t>(out.most(attempt) * 25.0), ended);
                const double t3_s = since(t0);
                if (progress && !progress("decode", static_cast<int>(i), static_cast<int>(chunks.size()))) throw Cancelled();
                if (!last && !ended) {
                    if (timing()) std::fprintf(stderr, "  timing chatterbox: chunk %zu does not end after %zu speech tokens in %.2f s: made again\n", i, tokens.size(), t3_s);
                    continue;
                }
                const auto t1 = Clock::now();
                a = synthesize(tokens, seed, progress, out);
                if (timing())
                    std::fprintf(stderr, "  timing chatterbox: chunk %zu, %zu speech tokens in %.2f s, %.2f s of audio made in %.2f s\n", i,
                                 tokens.size(), t3_s, a.size() / 24000.0, since(t1));
                if (last || out.spoken(a)) break;
            }
            out.add(a);
            out.end(kPauses.after(chunks[i].after));
        }
        return out.take();
    }

private:
    static constexpr Pauses kPauses{0.45, 0.15, 0.45};

    static std::vector<text_chunking::Piece> chunks_of(const Request& r) {
        return r.on_audio ? text_chunking::live_pieces(r.text, static_cast<int64_t>(kChunk), text_chunking::Mode::Default)
                          : text_chunking::whole_pieces(split_chunks(r.text, kChunk));
    }

    void check(const Request& r) const {
        if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::invalid_argument("the text is empty");
        if (!r.voice_audio.empty()) throw std::invalid_argument("Chatterbox Turbo speaks in its built-in voice only (no cloning)");
        if (!r.voice.empty() && r.voice != "default") throw std::invalid_argument("Chatterbox Turbo has one voice, 'default'");
        if (!r.language.empty() && r.language != "en" && r.language != "en-us") throw std::invalid_argument("Chatterbox Turbo speaks English only");
    }

    // ---- T3: the speech tokens of a chunk of text, at most `most`; ended: it came to its end before
    std::vector<int32_t> speak(const std::string& text, uint64_t seed, const Progress& progress, size_t chunk, size_t chunks, int64_t most, bool& ended) {
        const std::vector<int32_t> ids = tok_(punc_norm(text));
        const size_t D = lm_.d.dim, V = speech_vocab_;
        const size_t P = ids.size() + 1, room = static_cast<size_t>(wpe_.vocab);
        if (cond_len_ + P + static_cast<size_t>(kMaxTokens) > room) throw std::invalid_argument("chatterbox: the text is too long for the model's positions");
        cpu_decoder::KvCache cache = prefix_;
        cache.reserve(cond_len_ + P + static_cast<size_t>(kMaxTokens) + 1);
        std::vector<float> x(P * D), pos(D), logits(lm_.head.out);
        for (size_t i = 0; i < ids.size(); ++i) text_emb_.row(ids[i], x.data() + i * D);
        decoder_->embed(&kStartSpeech, 1, x.data() + ids.size() * D);
        for (size_t r = 0; r < P; ++r) {
            wpe_.row(static_cast<int32_t>(cond_len_ + r), pos.data());
            for (size_t e = 0; e < D; ++e) x[r * D + e] += pos[e];
        }
        decoder_->forward(cache, x.data(), P, logits.data());
        if (const char* dump = std::getenv("STRIXFLOW_CHATTERBOX_DUMP"); dump && *dump && chunk == 0) {
            if (FILE* f = std::fopen((std::string(dump) + "/chatterbox_logits0.f32").c_str(), "wb")) {
                std::fwrite(logits.data(), 4, V, f);
                std::fclose(f);
            }
            if (FILE* f = std::fopen((std::string(dump) + "/chatterbox_text.i32").c_str(), "wb")) {
                std::fwrite(ids.data(), 4, ids.size(), f);
                std::fclose(f);
            }
        }
        Mt rng(static_cast<uint32_t>(seed) == 0 ? 0x2A2A2A2AU : static_cast<uint32_t>(seed));
        std::vector<int32_t> generated = {kStartSpeech};
        std::vector<float> l(V), p;
        std::vector<size_t> order;
        std::vector<uint8_t> mark;
        for (int64_t step = 0; step < std::min(kMaxTokens, most); ++step) {
            if (progress && step % 25 == 0 &&
                !progress("step", static_cast<int>(chunk * kMaxTokens + static_cast<size_t>(step)), static_cast<int>(chunks * kMaxTokens)))
                throw Cancelled();
            std::copy_n(logits.data(), V, l.data());
            const int32_t tok = sample_turbo(l, generated, rng, p, order, mark);
            generated.push_back(tok);
            ended = tok == kStopSpeech;
            if (ended) break;
            decoder_->embed(&tok, 1, x.data());
            wpe_.row(static_cast<int32_t>(cond_len_ + P + static_cast<size_t>(step)), pos.data());
            for (size_t e = 0; e < D; ++e) x[e] += pos[e];
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        std::vector<int32_t> out;
        for (size_t i = 1; i < generated.size(); ++i)
            if (generated[i] < kSpeechCodes) out.push_back(generated[i]);
        if (const char* dump = std::getenv("STRIXFLOW_CHATTERBOX_DUMP"); dump && *dump)
            if (FILE* f = std::fopen((std::string(dump) + "/chatterbox_tokens.i32").c_str(), "wb")) {
                std::fwrite(out.data(), 4, out.size(), f);
                std::fclose(f);
            }
        out.push_back(kSilence);
        out.push_back(kSilence);
        out.push_back(kSilence);
        return out;
    }

    // ---- weights
    DLinear lin(const std::string& w, size_t out, size_t in, const std::string& b = "") {
        const gguf::Tensor& t = g_->tensor(w);
        return cpu_decoder::make_linear(pool_, *g_, {{w, out}}, in, t.type == gguf::kQ8_0, b);
    }
    Conv conv(const std::string& p, size_t out, size_t in, size_t k, bool bias = true) {
        Conv c;
        c.out = out;
        c.in = in;
        c.k = k;
        c.w = g_->floats(p + ".weight", out * in * k);
        if (bias) c.b = g_->floats(p + ".bias", out);
        else c.b.assign(out, 0.f);
        return c;
    }
    Norm norm(const std::string& p, size_t n) { return {g_->floats(p + ".weight", n), g_->floats(p + ".bias", n)}; }

    struct ConfLayer {
        Norm mha, ff;
        DLinear q, k, v, out, pos, w1, w2;
        std::vector<float> bu, bv;
    };
    struct Tfm {
        Norm n1, n3;
        DLinear q, k, v, o, ff1, ff2;
    };
    struct Res {
        Conv c1, c2, res;
        Norm n1, n2;
        DLinear mlp;
    };
    struct Stage {
        Res res;
        std::vector<Tfm> tfm;
        Conv tail;                                  // the down / up block's last causal conv
    };
    struct HResBlock {
        std::vector<Conv> c1, c2;
        std::vector<std::vector<float>> a1, a2;
        std::vector<size_t> dil;
    };

    void load_s3gen(const gguf::File& g) {
        const std::string f = "s3gen/flow.", e = f + "encoder.", es = f + "decoder.estimator.";
        tok_emb_ = cpu_decoder::Embedding(g, f + "input_embedding.weight", 512);
        spk_affine_ = g.floats(f + "spk_embed_affine_layer.weight", 80 * 192);
        spk_affine_b_ = g.floats(f + "spk_embed_affine_layer.bias", 80);
        embed_lin_ = lin(e + "embed.out.0.weight", 512, 512, e + "embed.out.0.bias");
        embed_norm_ = norm(e + "embed.out.1", 512);
        up_embed_lin_ = lin(e + "up_embed.out.0.weight", 512, 512, e + "up_embed.out.0.bias");
        up_embed_norm_ = norm(e + "up_embed.out.1", 512);
        look1_ = conv(e + "pre_lookahead_layer.conv1", 512, 512, 4);
        look2_ = conv(e + "pre_lookahead_layer.conv2", 512, 512, 3);
        up_conv_ = conv(e + "up_layer.conv", 512, 512, 5);
        after_norm_ = norm(e + "after_norm", 512);
        const auto conf = [&](const std::string& p) {
            ConfLayer L;
            L.mha = norm(p + "norm_mha", 512);
            L.ff = norm(p + "norm_ff", 512);
            L.q = lin(p + "self_attn.linear_q.weight", 512, 512, p + "self_attn.linear_q.bias");
            L.k = lin(p + "self_attn.linear_k.weight", 512, 512, p + "self_attn.linear_k.bias");
            L.v = lin(p + "self_attn.linear_v.weight", 512, 512, p + "self_attn.linear_v.bias");
            L.out = lin(p + "self_attn.linear_out.weight", 512, 512, p + "self_attn.linear_out.bias");
            L.pos = lin(p + "self_attn.linear_pos.weight", 512, 512);
            L.bu = g_->floats(p + "self_attn.pos_bias_u", 512);
            L.bv = g_->floats(p + "self_attn.pos_bias_v", 512);
            L.w1 = lin(p + "feed_forward.w_1.weight", 2048, 512, p + "feed_forward.w_1.bias");
            L.w2 = lin(p + "feed_forward.w_2.weight", 512, 2048, p + "feed_forward.w_2.bias");
            return L;
        };
        for (size_t i = 0; g.has_tensor(e + "encoders." + std::to_string(i) + ".norm_mha.weight"); ++i)
            enc_.push_back(conf(e + "encoders." + std::to_string(i) + "."));
        for (size_t i = 0; g.has_tensor(e + "up_encoders." + std::to_string(i) + ".norm_mha.weight"); ++i)
            up_enc_.push_back(conf(e + "up_encoders." + std::to_string(i) + "."));
        enc_proj_ = lin(f + "encoder_proj.weight", 80, 512, f + "encoder_proj.bias");
        // the estimator
        time1_ = lin(es + "time_mlp.linear_1.weight", 1024, 320, es + "time_mlp.linear_1.bias");
        time2_ = lin(es + "time_mlp.linear_2.weight", 1024, 1024, es + "time_mlp.linear_2.bias");
        mixer_ = lin(es + "time_embed_mixer.weight", 1024, 2048);
        const auto res = [&](const std::string& p, size_t in) {
            Res r;
            r.c1 = conv(p + "block1.block.0", 256, in, 3);
            r.n1 = norm(p + "block1.block.2", 256);
            r.c2 = conv(p + "block2.block.0", 256, 256, 3);
            r.n2 = norm(p + "block2.block.2", 256);
            r.res = conv(p + "res_conv", 256, in, 1);
            r.mlp = lin(p + "mlp.1.weight", 256, 1024, p + "mlp.1.bias");
            return r;
        };
        const auto tfm = [&](const std::string& p) {
            Tfm t;
            t.n1 = norm(p + "norm1", 256);
            t.n3 = norm(p + "norm3", 256);
            t.q = lin(p + "attn1.to_q.weight", 512, 256);
            t.k = lin(p + "attn1.to_k.weight", 512, 256);
            t.v = lin(p + "attn1.to_v.weight", 512, 256);
            t.o = lin(p + "attn1.to_out.0.weight", 256, 512, p + "attn1.to_out.0.bias");
            t.ff1 = lin(p + "ff.net.0.proj.weight", 1024, 256, p + "ff.net.0.proj.bias");
            t.ff2 = lin(p + "ff.net.2.weight", 256, 1024, p + "ff.net.2.bias");
            return t;
        };
        const auto stage = [&](const std::string& p, size_t in, bool tail) {
            Stage s;
            s.res = res(p + "0.", in);
            for (size_t i = 0; g.has_tensor(p + "1." + std::to_string(i) + ".norm1.weight"); ++i) s.tfm.push_back(tfm(p + "1." + std::to_string(i) + "."));
            if (tail) s.tail = conv(p + "2", 256, 256, 3);
            return s;
        };
        down_ = stage(es + "down_blocks.0.", 320, true);
        for (size_t i = 0; g.has_tensor(es + "mid_blocks." + std::to_string(i) + ".0.block1.block.0.weight"); ++i)
            mid_.push_back(stage(es + "mid_blocks." + std::to_string(i) + ".", 256, false));
        up_ = stage(es + "up_blocks.0.", 512, true);
        final_conv_ = conv(es + "final_block.block.0", 256, 256, 3);
        final_norm_ = norm(es + "final_block.block.2", 256);
        final_proj_ = conv(es + "final_proj", 80, 256, 1);
        // the built-in voice's flow conditioning
        prompt_tokens_ = ints_of(g, "conds/gen.prompt_token");
        {
            const gguf::Tensor& t = g.tensor("conds/gen.prompt_feat");
            prompt_frames_ = t.count() / 80;
            prompt_feat_ = g.floats("conds/gen.prompt_feat", prompt_frames_ * 80);   // [frames][80]
        }
        {
            std::vector<float> emb = g.floats("conds/gen.embedding", 192);
            double n = 0;
            for (const float v : emb) n += static_cast<double>(v) * v;
            const float inv = static_cast<float>(1.0 / std::max(std::sqrt(n), 1e-12));
            spk_.assign(80, 0.f);
            for (size_t o = 0; o < 80; ++o) {
                double v = spk_affine_b_[o];
                for (size_t i = 0; i < 192; ++i) v += static_cast<double>(spk_affine_[o * 192 + i]) * emb[i] * inv;
                spk_[o] = static_cast<float>(v);
            }
        }
        // HiFT
        const std::string v = "s3gen/v.";
        conv_pre_ = conv(v + "conv_pre", 512, 80, 7);
        const size_t up_k[3] = {16, 11, 7}, rates[3] = {8, 5, 3};
        for (size_t i = 0; i < 3; ++i) {
            Conv c;
            c.in = 512 >> i;
            c.out = 256 >> i;
            c.k = up_k[i];
            c.w = g.floats(v + "ups." + std::to_string(i) + ".weight", c.in * c.out * c.k);   // [in][out][k]
            c.b = g.floats(v + "ups." + std::to_string(i) + ".bias", c.out);
            ups_.push_back(std::move(c));
            ups_rate_.push_back(rates[i]);
        }
        const auto hres = [&](const std::string& p, size_t ch, size_t k) {
            HResBlock b;
            for (size_t j = 0; j < 3; ++j) {
                b.c1.push_back(conv(p + "convs1." + std::to_string(j), ch, ch, k));
                b.c2.push_back(conv(p + "convs2." + std::to_string(j), ch, ch, k));
                b.a1.push_back(g.floats(p + "activations1." + std::to_string(j) + ".alpha", ch));
                b.a2.push_back(g.floats(p + "activations2." + std::to_string(j) + ".alpha", ch));
                b.dil.push_back(j == 0 ? 1 : j == 1 ? 3 : 5);
            }
            return b;
        };
        const size_t rk[3] = {3, 7, 11}, sk[3] = {7, 7, 11}, sd_k[3] = {30, 6, 1}, sd_s[3] = {15, 3, 1};
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 3; ++j) resblocks_.push_back(hres(v + "resblocks." + std::to_string(i * 3 + j) + ".", 256 >> i, rk[j]));
        for (size_t i = 0; i < 3; ++i) {
            src_down_.push_back(conv(v + "source_downs." + std::to_string(i), 256 >> i, 18, sd_k[i]));
            src_down_s_.push_back(sd_s[i]);
            src_res_.push_back(hres(v + "source_resblocks." + std::to_string(i) + ".", 256 >> i, sk[i]));
        }
        conv_post_ = conv(v + "conv_post", 18, 64, 7);
        for (size_t i = 0; i < 5; ++i) f0_conv_.push_back(conv(v + "f0_predictor.condnet." + std::to_string(2 * i), 512, i == 0 ? 80 : 512, 3));
        f0_w_ = g.floats(v + "f0_predictor.classifier.weight", 512);
        f0_b_ = g.floats(v + "f0_predictor.classifier.bias", 1)[0];
        src_w_ = g.floats(v + "m_source.l_linear.weight", 9);
        src_b_ = g.floats(v + "m_source.l_linear.bias", 1)[0];
    }

    // ---- row operations
    // y [rows, L.out] (+)= x [rows, L.in] (row stride ldx) W^T + b, x rounded to bf16 for the GEMM
    void gemm(const DLinear& L, const float* x, size_t rows, size_t ldx, float* y, size_t ldy, bool add = false) {
        avector<uint16_t> xb(rows * L.in);
        pool_.run(rows, [&](size_t r) { cpu_text::bf16_row(isa_, x + r * ldx, nullptr, 1.f, xb.data() + r * L.in, L.in); });
        cpu_decoder::gemm(pool_, isa_, rows, {{xb.data(), L.in, &L, y, ldy, add}});
    }
    static void layer_norm(const float* x, float* y, size_t n, const Norm& nm, float eps = 1e-5f) {
        double s = 0, sq = 0;
        for (size_t i = 0; i < n; ++i) s += x[i];
        const double mean = s / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) sq += (x[i] - mean) * (x[i] - mean);
        const float m = static_cast<float>(mean), inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps));
        for (size_t i = 0; i < n; ++i) y[i] = (x[i] - m) * inv * nm.w[i] + nm.b[i];
    }

    // y [c.out][To] = conv(x [c.in][T]) with stride, dilation and padding (left, right); To returned. Jobs of 16
    // outputs by 256 output samples, each output sample summed over the inputs and taps in fp32.
    size_t conv1d(const Conv& c, const float* x, size_t T, std::vector<float>& y, size_t stride = 1, size_t dil = 1, size_t padl = 0,
                  size_t padr = 0) {
        const size_t span = dil * (c.k - 1) + 1;
        if (T + padl + padr < span) throw std::runtime_error("chatterbox: a convolution's input is too short");
        const size_t To = (T + padl + padr - span) / stride + 1;
        y.assign(c.out * To, 0.f);
        constexpr size_t OB = 16, TB = 256;
        const size_t ob = (c.out + OB - 1) / OB, tb = (To + TB - 1) / TB;
        pool_.run(ob * tb, [&](size_t job) {
            const size_t o0 = job / tb * OB, t0 = job % tb * TB, on = std::min(OB, c.out - o0), tn = std::min(TB, To - t0);
            const size_t segn = (tn - 1) * stride + span;
            thread_local std::vector<float> seg, acc;
            seg.resize(segn);
            acc.assign(OB * TB, 0.f);
            for (size_t o = 0; o < on; ++o) std::fill(acc.begin() + static_cast<std::ptrdiff_t>(o * TB), acc.begin() + static_cast<std::ptrdiff_t>(o * TB + tn), c.b[o0 + o]);
            for (size_t i = 0; i < c.in; ++i) {
                // the input row's samples this block reads, zero outside
                const int64_t first = static_cast<int64_t>(t0 * stride) - static_cast<int64_t>(padl);
                const float* xr = x + i * T;
                for (size_t s = 0; s < segn; ++s) {
                    const int64_t at = first + static_cast<int64_t>(s);
                    seg[s] = at >= 0 && at < static_cast<int64_t>(T) ? xr[at] : 0.f;
                }
                for (size_t o = 0; o < on; ++o) {
                    const float* w = c.w.data() + ((o0 + o) * c.in + i) * c.k;
                    float* a = acc.data() + o * TB;
                    for (size_t k = 0; k < c.k; ++k) {
                        const float wk = w[k];
                        const float* sp = seg.data() + k * dil;
                        if (stride == 1) {
                            for (size_t t = 0; t < tn; ++t) a[t] += wk * sp[t];
                        } else {
                            for (size_t t = 0; t < tn; ++t) a[t] += wk * sp[t * stride];
                        }
                    }
                }
            }
            for (size_t o = 0; o < on; ++o) std::memcpy(y.data() + (o0 + o) * To + t0, acc.data() + o * TB, tn * 4);
        });
        return To;
    }

    // y [c.out][To] = ConvTranspose1d(x [c.in][T]) with stride s and padding p (weights [in][out][k])
    size_t conv_transpose(const Conv& c, const float* x, size_t T, size_t s, size_t p, std::vector<float>& y) {
        const size_t full = (T - 1) * s + c.k, To = full - 2 * p;
        y.assign(c.out * To, 0.f);
        pool_.run(c.out, [&](size_t o) {
            std::vector<float> acc(full, 0.f);
            for (size_t i = 0; i < c.in; ++i) {
                const float* w = c.w.data() + (i * c.out + o) * c.k;
                const float* xr = x + i * T;
                for (size_t k = 0; k < c.k; ++k) {
                    const float wk = w[k];
                    float* a = acc.data() + k;
                    for (size_t t = 0; t < T; ++t) a[t * s] += wk * xr[t];
                }
            }
            float* yr = y.data() + o * To;
            for (size_t n = 0; n < To; ++n) yr[n] = acc[n + p] + c.b[o];
        });
        return To;
    }

    // Attention of rows q, k, v [T][H * 64] (row strides ldq, ldk, ldv) into out [T][H * 64], softmax over all keys:
    // per head, the scores q k^T and the weighted values p v as bf16 GEMMs (k and v^T packed as Linears; the scores and
    // the softmax in fp32, its weights rounded to bf16 for the second GEMM)
    void attention(const float* q, size_t ldq, const float* k, size_t ldk, const float* v, size_t ldv, size_t T, size_t H, float* out) {
        constexpr size_t hd = 64;
        const size_t Tp = (T + 15) / 16 * 16;
        std::vector<float> kh(Tp * hd, 0.f), vt(hd * Tp, 0.f), s(T * Tp);
        for (size_t h = 0; h < H; ++h) {
            for (size_t j = 0; j < T; ++j) {
                std::memcpy(kh.data() + j * hd, k + j * ldk + h * hd, hd * 4);
                for (size_t e = 0; e < hd; ++e) vt[e * Tp + j] = v[j * ldv + h * hd + e];
            }
            const DLinear Lk = cpu_decoder::make_linear(pool_, kh, Tp, hd), Lv = cpu_decoder::make_linear(pool_, vt, hd, Tp);
            gemm(Lk, q + h * hd, T, ldq, s.data(), Tp);
            pool_.run(T, [&](size_t i) {
                float* r = s.data() + i * Tp;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < T; ++j) mx = std::max(mx, r[j] *= 0.125f);
                double z = 0;
                for (size_t j = 0; j < T; ++j) z += (r[j] = std::exp(r[j] - mx));
                const float inv = static_cast<float>(1.0 / z);
                for (size_t j = 0; j < T; ++j) r[j] *= inv;
                for (size_t j = T; j < Tp; ++j) r[j] = 0.f;
            });
            gemm(Lv, s.data(), T, Tp, out + h * hd, H * hd);
        }
    }

    // The same in fp32 throughout (STRIXFLOW_CHATTERBOX_FP32_ATTENTION=1, for comparisons)
    void attention_fp32(const float* q, size_t ldq, const float* k, size_t ldk, const float* v, size_t ldv, size_t T, size_t H, float* out) {
        constexpr size_t hd = 64;
        const float scale = 0.125f;
        pool_.run(H * T, [&](size_t job) {
            const size_t h = job / T, i = job % T;
            thread_local std::vector<float> s;
            s.resize(T);
            const float* qi = q + i * ldq + h * hd;
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < T; ++j) {
                const float* kj = k + j * ldk + h * hd;
                float d = 0.f;
                for (size_t e = 0; e < hd; ++e) d += qi[e] * kj[e];
                s[j] = d * scale;
                mx = std::max(mx, s[j]);
            }
            double z = 0;
            for (size_t j = 0; j < T; ++j) z += (s[j] = std::exp(s[j] - mx));
            float acc[hd] = {};
            for (size_t j = 0; j < T; ++j) {
                const float pj = s[j];
                const float* vj = v + j * ldv + h * hd;
                for (size_t e = 0; e < hd; ++e) acc[e] += pj * vj[e];
            }
            const float inv = static_cast<float>(1.0 / z);
            float* o = out + i * H * hd + h * hd;
            for (size_t e = 0; e < hd; ++e) o[e] = acc[e] * inv;
        });
    }

    // ---- the flow's encoder: the tokens' embeddings [T][512] to [2T][512]
    // espnet relative positions [2T - 1][512] (index k is the relative position T - 1 - k), x scaled by sqrt(512)
    static std::vector<float> rel_pos(size_t T) {
        const size_t D = 512, n = 2 * T - 1;
        std::vector<float> pe(n * D);
        for (size_t k = 0; k < n; ++k) {
            const double pos = static_cast<double>(T) - 1.0 - static_cast<double>(k);
            for (size_t i = 0; i < D; i += 2) {
                const float div = static_cast<float>(std::exp(static_cast<double>(static_cast<float>(i)) * -(std::log(10000.0) / D)));
                const float a = static_cast<float>(pos) * div;
                pe[k * D + i] = std::sin(a);
                pe[k * D + i + 1] = std::cos(a);
            }
        }
        return pe;
    }

    void embed_layer(const DLinear& L, const Norm& nm, std::vector<float>& x, size_t T) {
        std::vector<float> y(T * 512);
        gemm(L, x.data(), T, 512, y.data(), 512);
        const float sc = std::sqrt(512.f);
        pool_.run(T, [&](size_t r) {
            layer_norm(y.data() + r * 512, x.data() + r * 512, 512, nm);
            for (size_t e = 0; e < 512; ++e) x[r * 512 + e] *= sc;
        });
    }

    void conformer(const ConfLayer& L, std::vector<float>& x, size_t T, const std::vector<float>& pe) {
        constexpr size_t D = 512, H = 8, hd = 64;
        const size_t n = 2 * T - 1;
        std::vector<float> h(T * D), q(T * D), k(T * D), v(T * D), p(n * D), ctx(T * D);
        pool_.run(T, [&](size_t r) { layer_norm(x.data() + r * D, h.data() + r * D, D, L.mha); });
        gemm(L.q, h.data(), T, D, q.data(), D);
        gemm(L.k, h.data(), T, D, k.data(), D);
        gemm(L.v, h.data(), T, D, v.data(), D);
        gemm(L.pos, pe.data(), n, D, p.data(), D);
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        pool_.run(H * T, [&](size_t job) {
            const size_t hh = job / T, i = job % T;
            thread_local std::vector<float> s;
            s.resize(T);
            float qu[hd], qv[hd];
            for (size_t e = 0; e < hd; ++e) {
                qu[e] = q[i * D + hh * hd + e] + L.bu[hh * hd + e];
                qv[e] = q[i * D + hh * hd + e] + L.bv[hh * hd + e];
            }
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < T; ++j) {
                const float* kj = k.data() + j * D + hh * hd;
                const float* pj = p.data() + (T - 1 - i + j) * D + hh * hd;
                float ac = 0.f, bd = 0.f;
                for (size_t e = 0; e < hd; ++e) ac += qu[e] * kj[e], bd += qv[e] * pj[e];
                s[j] = (ac + bd) * scale;
                mx = std::max(mx, s[j]);
            }
            double z = 0;
            for (size_t j = 0; j < T; ++j) z += (s[j] = std::exp(s[j] - mx));
            float acc[hd] = {};
            for (size_t j = 0; j < T; ++j) {
                const float* vj = v.data() + j * D + hh * hd;
                for (size_t e = 0; e < hd; ++e) acc[e] += s[j] * vj[e];
            }
            for (size_t e = 0; e < hd; ++e) ctx[i * D + hh * hd + e] = acc[e] / static_cast<float>(z);
        });
        gemm(L.out, ctx.data(), T, D, x.data(), D, true);
        pool_.run(T, [&](size_t r) { layer_norm(x.data() + r * D, h.data() + r * D, D, L.ff); });
        std::vector<float> f(T * 2048);
        gemm(L.w1, h.data(), T, D, f.data(), 2048);
        pool_.run(T, [&](size_t r) {
            float* fr = f.data() + r * 2048;
            for (size_t e = 0; e < 2048; ++e) fr[e] = fr[e] / (1.f + std::exp(-fr[e]));
        });
        gemm(L.w2, f.data(), T, 2048, x.data(), D, true);
    }

    // [T][C] <-> [C][T]
    static std::vector<float> transpose(const std::vector<float>& a, size_t rows, size_t cols) {
        std::vector<float> b(a.size());
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c) b[c * rows + r] = a[r * cols + c];
        return b;
    }

    // mu [80][2T] of the tokens
    std::vector<float> encode(const std::vector<int32_t>& tokens) {
        const size_t T = tokens.size(), D = 512;
        std::vector<float> x(T * D);
        for (size_t i = 0; i < T; ++i) tok_emb_.row(tokens[i], x.data() + i * D);
        embed_layer(embed_lin_, embed_norm_, x, T);
        // the pre-lookahead layer: conv1 (k4) over the rows and 3 zeros after them, leaky ReLU, conv2 (k3) after 2 zeros
        {
            const std::vector<float> xt = transpose(x, T, D);
            std::vector<float> a, b;
            conv1d(look1_, xt.data(), T, a, 1, 1, 0, 3);
            for (float& e : a) e = e > 0.f ? e : 0.01f * e;
            conv1d(look2_, a.data(), T, b, 1, 1, 2, 0);
            const std::vector<float> bt = transpose(b, D, T);
            for (size_t i = 0; i < x.size(); ++i) x[i] += bt[i];
        }
        {
            const std::vector<float> pe = rel_pos(T);
            for (const ConfLayer& L : enc_) conformer(L, x, T, pe);
        }
        // upsample: nearest x2, 4 zeros before, conv k5
        const size_t T2 = 2 * T;
        {
            const std::vector<float> xt = transpose(x, T, D);
            std::vector<float> u(D * T2), y;
            for (size_t c = 0; c < D; ++c)
                for (size_t t = 0; t < T2; ++t) u[c * T2 + t] = xt[c * T + t / 2];
            conv1d(up_conv_, u.data(), T2, y, 1, 1, 4, 0);
            x = transpose(y, D, T2);
        }
        embed_layer(up_embed_lin_, up_embed_norm_, x, T2);
        {
            const std::vector<float> pe = rel_pos(T2);
            for (const ConfLayer& L : up_enc_) conformer(L, x, T2, pe);
        }
        pool_.run(T2, [&](size_t r) { layer_norm(x.data() + r * D, x.data() + r * D, D, after_norm_); });
        std::vector<float> mu(T2 * 80);
        gemm(enc_proj_, x.data(), T2, D, mu.data(), 80);
        return transpose(mu, T2, 80);
    }

    // ---- the meanflow estimator: the velocity [80][T] at (t, r)
    std::vector<float> time_embed(float t) {
        std::vector<float> s(320), a(1024), b(1024);
        const size_t half = 160;
        const float e = static_cast<float>(std::log(10000.0) / (half - 1));
        for (size_t i = 0; i < half; ++i) {
            const float f = std::exp(static_cast<float>(i) * -e);
            const float v = 1000.f * t * f;
            s[i] = std::sin(v);
            s[half + i] = std::cos(v);
        }
        gemm(time1_, s.data(), 1, 320, a.data(), 1024);
        for (float& v : a) v = v / (1.f + std::exp(-v));
        gemm(time2_, a.data(), 1, 1024, b.data(), 1024);
        return b;
    }

    // a causal block: conv k3 (two zeros before), LayerNorm over the channels, Mish; x [C][T]
    void causal_block(const Conv& c, const Norm& nm, const float* x, size_t T, std::vector<float>& y) {
        conv1d(c, x, T, y, 1, 1, 2, 0);
        const size_t C = c.out;
        pool_.run(T, [&](size_t t) {
            float col[512], o[512];
            for (size_t ch = 0; ch < C; ++ch) col[ch] = y[ch * T + t];
            layer_norm(col, o, C, nm);
            for (size_t ch = 0; ch < C; ++ch) y[ch * T + t] = mish(o[ch]);
        });
    }

    void resnet(const Res& r, std::vector<float>& x, size_t T, const std::vector<float>& temb) {
        std::vector<float> h, h2, rs, m(256), tm(1024);
        causal_block(r.c1, r.n1, x.data(), T, h);
        for (size_t i = 0; i < 1024; ++i) tm[i] = mish(temb[i]);
        gemm(r.mlp, tm.data(), 1, 1024, m.data(), 256);
        for (size_t c = 0; c < 256; ++c)
            for (size_t t = 0; t < T; ++t) h[c * T + t] += m[c];
        causal_block(r.c2, r.n2, h.data(), T, h2);
        conv1d(r.res, x.data(), T, rs);
        for (size_t i = 0; i < h2.size(); ++i) h2[i] += rs[i];
        x = std::move(h2);
    }

    // a transformer block over rows x [T][256]
    void transformer(const Tfm& b, std::vector<float>& x, size_t T) {
        constexpr size_t D = 256;
        std::vector<float> h(T * D), q(T * 512), k(T * 512), v(T * 512), ctx(T * 512), f(T * 1024);
        pool_.run(T, [&](size_t r) { layer_norm(x.data() + r * D, h.data() + r * D, D, b.n1); });
        gemm(b.q, h.data(), T, D, q.data(), 512);
        gemm(b.k, h.data(), T, D, k.data(), 512);
        gemm(b.v, h.data(), T, D, v.data(), 512);
        static const bool fp32 = [] {
            const char* e = std::getenv("STRIXFLOW_CHATTERBOX_FP32_ATTENTION");
            return e && *e && std::strcmp(e, "0") != 0;
        }();
        if (fp32) attention_fp32(q.data(), 512, k.data(), 512, v.data(), 512, T, 8, ctx.data());
        else attention(q.data(), 512, k.data(), 512, v.data(), 512, T, 8, ctx.data());
        gemm(b.o, ctx.data(), T, 512, x.data(), D, true);
        pool_.run(T, [&](size_t r) { layer_norm(x.data() + r * D, h.data() + r * D, D, b.n3); });
        gemm(b.ff1, h.data(), T, D, f.data(), 1024);
        pool_.run(T, [&](size_t r) {
            float* fr = f.data() + r * 1024;
            for (size_t e = 0; e < 1024; ++e) fr[e] = gelu_erf(fr[e]);
        });
        gemm(b.ff2, f.data(), T, 1024, x.data(), D, true);
    }

    void stage(const Stage& s, std::vector<float>& x, size_t T, const std::vector<float>& temb) {
        resnet(s.res, x, T, temb);
        std::vector<float> rows = transpose(x, 256, T);
        for (const Tfm& b : s.tfm) transformer(b, rows, T);
        x = transpose(rows, T, 256);
    }

    std::vector<float> estimate(const std::vector<float>& xt, const std::vector<float>& mu, const std::vector<float>& cond, size_t T, float t, float r,
                                Output& live) {
        // the time: mixer(time_mlp(t) | time_mlp(r))
        std::vector<float> tr(2048), temb(1024);
        {
            const std::vector<float> a = time_embed(t), b = time_embed(r);
            std::copy(a.begin(), a.end(), tr.begin());
            std::copy(b.begin(), b.end(), tr.begin() + 1024);
            gemm(mixer_, tr.data(), 1, 2048, temb.data(), 1024);
        }
        // x | mu | spks | cond: [320][T]
        std::vector<float> x(320 * T);
        std::copy(xt.begin(), xt.end(), x.begin());
        std::copy(mu.begin(), mu.end(), x.begin() + 80 * T);
        for (size_t c = 0; c < 80; ++c) std::fill(x.begin() + static_cast<std::ptrdiff_t>((160 + c) * T), x.begin() + static_cast<std::ptrdiff_t>((161 + c) * T), spk_[c]);
        std::copy(cond.begin(), cond.end(), x.begin() + 240 * T);
        stage(down_, x, T, temb);
        const std::vector<float> skip = x;
        {
            std::vector<float> y;
            conv1d(down_.tail, x.data(), T, y, 1, 1, 2, 0);
            x = std::move(y);
        }
        for (const Stage& m : mid_) stage(m, x, T, temb), live.tick();
        {
            std::vector<float> cat(512 * T);
            std::copy(x.begin(), x.end(), cat.begin());
            std::copy(skip.begin(), skip.end(), cat.begin() + 256 * T);
            x = std::move(cat);
        }
        stage(up_, x, T, temb);
        {
            std::vector<float> y;
            conv1d(up_.tail, x.data(), T, y, 1, 1, 2, 0);
            x = std::move(y);
        }
        std::vector<float> y, out;
        causal_block(final_conv_, final_norm_, x.data(), T, y);
        conv1d(final_proj_, y.data(), T, out);
        return out;
    }

    // ---- HiFT
    void snake(std::vector<float>& x, size_t C, size_t T, const std::vector<float>& alpha) {
        pool_.run(C, [&](size_t c) {
            const float a = alpha[c], ia = 1.f / (a + 1e-9f);
            float* r = x.data() + c * T;
            for (size_t t = 0; t < T; ++t) {
                const float s = std::sin(r[t] * a);
                r[t] += ia * s * s;
            }
        });
    }

    void hres_block(const HResBlock& b, std::vector<float>& x, size_t C, size_t T) {
        for (size_t j = 0; j < b.c1.size(); ++j) {
            std::vector<float> xt = x, y, z;
            snake(xt, C, T, b.a1[j]);
            const size_t k = b.c1[j].k, d = b.dil[j];
            conv1d(b.c1[j], xt.data(), T, y, 1, d, (k * d - d) / 2, (k * d - d) / 2);
            snake(y, C, T, b.a2[j]);
            conv1d(b.c2[j], y.data(), T, z, 1, 1, (k - 1) / 2, (k - 1) / 2);
            for (size_t i = 0; i < x.size(); ++i) x[i] += z[i];
        }
    }

    // the waveform of mel [80][T]
    std::vector<float> vocode(const std::vector<float>& mel, size_t T, uint64_t seed, Output& out) {
        // F0
        std::vector<float> f0(T);
        {
            std::vector<float> a = mel, y;
            for (const Conv& c : f0_conv_) {
                conv1d(c, a.data(), T, y, 1, 1, 1, 1);
                for (float& v : y) v = v > 0.f ? v : std::expm1(v);
                a.swap(y);
            }
            for (size_t t = 0; t < T; ++t) {
                double s = f0_b_;
                for (size_t c = 0; c < 512; ++c) s += static_cast<double>(f0_w_[c]) * a[c * T + t];
                f0[t] = std::fabs(static_cast<float>(s));
            }
        }
        // the harmonic source at 24 kHz (SineGen of 9 harmonics, the l_linear merge, tanh)
        const size_t up = 480, L = T * up;
        std::vector<float> src(L);
        {
            Gauss gs(seed ^ 0x5EEDF00DULL);
            double phase[9] = {};
            float off[9] = {};
            for (size_t h = 1; h < 9; ++h) off[h] = static_cast<float>(-kPi + 2 * kPi * gs.uniform());
            std::vector<float> noise(L * 9);
            gs.fill(noise.data(), noise.size());
            for (size_t n = 0; n < L; ++n) {
                const float f = f0[n / up];
                const bool voiced = f > 10.f;
                const float amp = voiced ? 0.003f : 0.1f / 3.f;
                double m = src_b_;
                for (size_t h = 0; h < 9; ++h) {
                    phase[h] += static_cast<double>(f) * static_cast<double>(h + 1) / 24000.0;
                    phase[h] -= std::floor(phase[h]);
                    const float s = 0.1f * std::sin(static_cast<float>(2 * kPi * phase[h]) + off[h]);
                    m += static_cast<double>(src_w_[h]) * ((voiced ? s : 0.f) + amp * noise[n * 9 + h]);
                }
                src[n] = std::tanh(static_cast<float>(m));
            }
        }
        if (const char* dump = std::getenv("STRIXFLOW_CHATTERBOX_DUMP"); dump && *dump)
            for (const auto& [name, v] : {std::make_pair("chatterbox_f0.f32", &f0), std::make_pair("chatterbox_src.f32", &src)})
                if (FILE* f = std::fopen((std::string(dump) + "/" + name).c_str(), "wb")) {
                    std::fwrite(v->data(), 4, v->size(), f);
                    std::fclose(f);
                }
        // its STFT (n_fft 16, hop 4, periodic Hann, centered with reflection): [18][frames]
        const size_t nfft = 16, hop = 4, F = L / hop + 1;
        float win[16];
        for (size_t i = 0; i < nfft; ++i) win[i] = static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * static_cast<double>(i) / nfft));
        std::vector<float> sst(18 * F);
        double co[2][9][16], si16[2][9][16];         // the DFT's cosines and sines, forward and back
        for (size_t b = 0; b < 9; ++b)
            for (size_t i = 0; i < nfft; ++i)
                for (const int back : {0, 1}) {
                    const double a = (back ? 2 : -2) * kPi * static_cast<double>(b * i) / nfft;
                    co[back][b][i] = std::cos(a);
                    si16[back][b][i] = std::sin(a);
                }
        constexpr size_t kFrames = 512;              // a job of the pool
        pool_.run((F + kFrames - 1) / kFrames, [&](size_t job) {
            for (size_t fr = job * kFrames; fr < std::min(F, (job + 1) * kFrames); ++fr)
                for (size_t b = 0; b < 9; ++b) {
                    double re = 0, im = 0;
                    for (size_t i = 0; i < nfft; ++i) {
                        int64_t at = static_cast<int64_t>(fr * hop + i) - 8;
                        if (at < 0) at = -at;
                        if (at >= static_cast<int64_t>(L)) at = 2 * static_cast<int64_t>(L) - 2 - at;
                        const double v = static_cast<double>(src[static_cast<size_t>(at)]) * win[i];
                        re += v * co[0][b][i];
                        im += v * si16[0][b][i];
                    }
                    sst[b * F + fr] = static_cast<float>(re);
                    sst[(9 + b) * F + fr] = static_cast<float>(im);
                }
        });
        // the generator
        std::vector<float> x, y;
        size_t Tx = conv1d(conv_pre_, mel.data(), T, x, 1, 1, 3, 3);
        for (size_t i = 0; i < 3; ++i) {
            for (float& v : x) v = v > 0.f ? v : 0.1f * v;
            const size_t k = ups_[i].k, u = ups_rate_[i];
            Tx = conv_transpose(ups_[i], x.data(), Tx, u, (k - u) / 2, y);
            x.swap(y);
            const size_t C = ups_[i].out;
            if (i == 2) {
                // reflection pad (1, 0)
                y.assign(C * (Tx + 1), 0.f);
                for (size_t c = 0; c < C; ++c) {
                    y[c * (Tx + 1)] = x[c * Tx + 1];
                    std::memcpy(y.data() + c * (Tx + 1) + 1, x.data() + c * Tx, Tx * 4);
                }
                x.swap(y);
                ++Tx;
            }
            std::vector<float> si;
            const size_t s = src_down_s_[i];
            const size_t Ts = conv1d(src_down_[i], sst.data(), F, si, s, 1, s == 1 ? 0 : s / 2, s == 1 ? 0 : s / 2);
            if (Ts != Tx) throw std::runtime_error("chatterbox: the source's frames are not the vocoder's");
            hres_block(src_res_[i], si, C, Tx);
            for (size_t e = 0; e < x.size(); ++e) x[e] += si[e];
            std::vector<float> sum(x.size(), 0.f);
            for (size_t j = 0; j < 3; ++j) {
                std::vector<float> xb = x;
                hres_block(resblocks_[i * 3 + j], xb, C, Tx);
                for (size_t e = 0; e < sum.size(); ++e) sum[e] += xb[e];
                out.tick();
            }
            for (size_t e = 0; e < sum.size(); ++e) x[e] = sum[e] / 3.f;
        }
        for (float& v : x) v = v > 0.f ? v : 0.01f * v;
        conv1d(conv_post_, x.data(), Tx, y, 1, 1, 3, 3);
        // the ISTFT: magnitude exp (at most 100), phase sin, overlap-added with the window, centered
        const size_t frames = Tx, Lo = (frames - 1) * hop;
        std::vector<double> acc(Lo + nfft, 0.0), wsum(Lo + nfft, 0.0), parts(frames * nfft);
        pool_.run((frames + kFrames - 1) / kFrames, [&](size_t job) {
            for (size_t fr = job * kFrames; fr < std::min(frames, (job + 1) * kFrames); ++fr) {
                double re[9], im[9];
                for (size_t b = 0; b < 9; ++b) {
                    const double mag = std::min(std::exp(static_cast<double>(y[b * frames + fr])), 100.0);
                    const double ph = std::sin(static_cast<double>(y[(9 + b) * frames + fr]));
                    re[b] = mag * std::cos(ph);
                    im[b] = mag * std::sin(ph);
                }
                for (size_t i = 0; i < nfft; ++i) {
                    // the inverse real DFT (irfft: the imaginary parts of bins 0 and 8 ignored)
                    double v = re[0] + re[8] * ((i & 1) ? -1.0 : 1.0);
                    for (size_t b = 1; b < 8; ++b) v += 2 * (re[b] * co[1][b][i] - im[b] * si16[1][b][i]);
                    parts[fr * nfft + i] = v / nfft;
                }
            }
        });
        for (size_t fr = 0; fr < frames; ++fr)
            for (size_t i = 0; i < nfft; ++i) {
                acc[fr * hop + i] += parts[fr * nfft + i] * win[i];
                wsum[fr * hop + i] += static_cast<double>(win[i]) * win[i];
            }
        std::vector<float> wav(Lo);
        for (size_t n = 0; n < Lo; ++n) {
            const size_t at = n + nfft / 2;
            const double v = wsum[at] > 1e-11 ? acc[at] / wsum[at] : 0.0;
            wav[n] = static_cast<float>(std::clamp(v, -0.99, 0.99));
        }
        return wav;
    }

    // ---- S3Gen: the waveform of the speech tokens (out only for its tick())
    std::vector<float> synthesize(const std::vector<int32_t>& speech, uint64_t seed, const Progress& progress, Output& out) {
        const auto t0 = Clock::now();
        std::vector<int32_t> tokens = prompt_tokens_;
        tokens.insert(tokens.end(), speech.begin(), speech.end());
        for (const int32_t t : tokens)
            if (t < 0 || t >= kSpeechCodes) throw std::runtime_error("chatterbox: a speech token is out of range");
        const std::vector<float> mu = encode(tokens);
        const size_t T = 2 * tokens.size(), P = prompt_frames_;
        const double enc_s = since(t0);
        // the condition: the prompt's mel frames, zeros after
        std::vector<float> cond(80 * T, 0.f);
        for (size_t f = 0; f < std::min(P, T); ++f)
            for (size_t c = 0; c < 80; ++c) cond[c * T + f] = prompt_feat_[f * 80 + c];
        std::vector<float> x(80 * T);
        Gauss gs(seed);
        gs.fill(x.data(), x.size());
        if (const char* f = std::getenv("STRIXFLOW_CHATTERBOX_NOISE"); f && *f)
            if (FILE* fp = std::fopen(f, "rb")) {
                std::fread(x.data(), 4, x.size(), fp);
                std::fclose(fp);
            }
        const auto t1 = Clock::now();
        const float ts[3] = {0.f, 0.5f, 1.f};
        for (size_t s = 0; s < 2; ++s) {
            if (progress && !progress("flow", static_cast<int>(s), 2)) throw Cancelled();
            const std::vector<float> v = estimate(x, mu, cond, T, ts[s], ts[s + 1], out);
            const float dt = ts[s + 1] - ts[s];
            for (size_t i = 0; i < x.size(); ++i) x[i] += dt * v[i];
        }
        const double flow_s = since(t1);
        // the frames after the prompt
        const size_t M = T - P;
        std::vector<float> mel(80 * M);
        for (size_t c = 0; c < 80; ++c) std::memcpy(mel.data() + c * M, x.data() + c * T + P, M * 4);
        if (const char* dump = std::getenv("STRIXFLOW_CHATTERBOX_DUMP"); dump && *dump) {
            const auto put = [&](const char* name, const std::vector<float>& v) {
                if (FILE* f = std::fopen((std::string(dump) + "/" + name).c_str(), "wb")) {
                    std::fwrite(v.data(), 4, v.size(), f);
                    std::fclose(f);
                }
            };
            put("chatterbox_mu.f32", mu);
            put("chatterbox_mel.f32", mel);
        }
        const auto t2 = Clock::now();
        std::vector<float> wav = vocode(mel, M, seed, out);
        // trim_fade: the first 20 ms silent, the next 20 ms a raised cosine
        const size_t n = 480;
        for (size_t i = 0; i < std::min(wav.size(), 2 * n); ++i) {
            const float f = i < n ? 0.f : static_cast<float>((std::cos(kPi - kPi * static_cast<double>(i - n) / static_cast<double>(n - 1)) + 1.0) / 2.0);
            wav[i] *= f;
        }
        if (timing())
            std::fprintf(stderr, "  timing chatterbox: %zu tokens -> %zu frames: encoder %.2f s, flow %.2f s, vocoder %.2f s\n", tokens.size(), T,
                         enc_s, flow_s, since(t2));
        return wav;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Info info_;
    Tokenize tok_;
    LiveRate live_rate_{0.76, 1.0, 0.9};
    // T3
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    cpu_decoder::Embedding text_emb_, wpe_;
    cpu_decoder::KvCache prefix_;
    size_t cond_len_ = 0, speech_vocab_ = 0;
    // the flow
    cpu_decoder::Embedding tok_emb_;
    std::vector<float> spk_affine_, spk_affine_b_, spk_, prompt_feat_;
    std::vector<int32_t> prompt_tokens_;
    size_t prompt_frames_ = 0;
    DLinear embed_lin_, up_embed_lin_, enc_proj_, time1_, time2_, mixer_;
    Norm embed_norm_, up_embed_norm_, after_norm_, final_norm_;
    Conv look1_, look2_, up_conv_, final_conv_, final_proj_;
    std::vector<ConfLayer> enc_, up_enc_;
    Stage down_, up_;
    std::vector<Stage> mid_;
    // HiFT
    Conv conv_pre_, conv_post_;
    std::vector<Conv> ups_, src_down_, f0_conv_;
    std::vector<size_t> ups_rate_, src_down_s_;
    std::vector<HResBlock> resblocks_, src_res_;
    std::vector<float> f0_w_, src_w_;
    float f0_b_ = 0.f, src_b_ = 0.f;
};

}  // namespace

bool is_chatterbox(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"chatterbox_turbo_vocab.json", "chatterbox_turbo_merges.txt", "chatterbox_turbo_special_tokens.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    for (const char* t : {"t3/blk.0.attn_qkv.weight", "t3/speech_head.weight", "t3/wpe.weight", "conds/t3.speaker_emb", "conds/gen.prompt_feat",
                          "s3gen/flow.input_embedding.weight", "s3gen/flow.decoder.estimator.time_embed_mixer.weight", "s3gen/v.conv_post.weight"})
        if (!g.has_tensor(t)) return no(std::string("it has no ") + t + " (not Chatterbox Turbo's meanflow S3Gen)");
    return true;
}

std::unique_ptr<NeuTts> make_chatterbox(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer) {
    return std::make_unique<ChatterboxModel>(std::move(g), make_tokenizer);
}

}  // namespace open_diffusion::speech

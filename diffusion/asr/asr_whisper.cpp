// Whisper-architecture speech recognition (audio.cpp's crisperwhisper family: Whisper Large v3 Turbo and its
// fine-tunes, CrisperWhisper 2.0) from the GGUF: the log-mel front end (audio_frontend.hpp), the convolution stem and
// the positional embedding, the encoder (asr_npu.cpp on the NPU, or the CPU's below), the decoder with a KV cache on
// the CPU. The decoding rules are ports of audio.cpp's (models/crisperwhisper: whisper_runtime.cpp's transcribe,
// alignment.cpp's align_words, seek.cpp's plan_seek_window and session.cpp's windows), so a transcript is audio.cpp's
// up to the arithmetic: the prompt <|startoftranscript|> <|lang|> <|transcribe|> <|notimestamps|> (after
// <|startofprev|> and the last 12 committed words, or CrisperWhisper's mode tokens), greedy decoding with the
// checkpoint's suppress_tokens, the loop repair, the coverage and early end-of-text recoveries, word times from the
// alignment heads' cross attention, and continuation windows of up to 30 s that start where the last kept word ends.
#include "asr.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"

#include "audio_frontend.hpp"
#include "engine.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

using cpu_text::avector;

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// The length of text's prefix that ends on a whole UTF-8 code point.
size_t publishable_end(const std::string& text) {
    size_t i = text.size();
    size_t back = 0;
    while (i > 0 && back < 4) {
        const auto c = static_cast<unsigned char>(text[i - 1]);
        if ((c & 0xC0) != 0x80) {
            const size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
            return back + 1 >= need ? text.size() : i - 1;
        }
        --i;
        ++back;
    }
    return text.size();
}

// A tensor's rows [row, row + count) of n values as floats, from the mapped file (F32, F16, BF16).
void rows_of(const gguf::File& g, const std::string& name, size_t row, size_t n, float* out, size_t count = 1) {
    const gguf::Tensor& t = g.tensor(name);
    const uint8_t* d = g.data(t);
    if ((row + count) * n > t.count()) throw std::runtime_error("whisper: a row past the end of " + name);
    for (size_t r = 0; r < count; ++r)
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (row + r) * n + i;
            float v;
            if (t.type == gguf::kF32) std::memcpy(&v, d + 4 * k, 4);
            else if (t.type == gguf::kF16) { uint16_t h; std::memcpy(&h, d + 2 * k, 2); v = gguf::half_to_float(h); }
            else if (t.type == gguf::kBF16) { uint16_t h; std::memcpy(&h, d + 2 * k, 2); v = gguf::bf16_to_float(h); }
            else if (t.type == gguf::kQ8_0) {
                // blocks of 32: an fp16 scale and 32 int8 values (a GGUF of other tools quantizes its tables too)
                const uint8_t* blk = d + (k / 32) * 34;
                uint16_t h;
                std::memcpy(&h, blk, 2);
                v = gguf::half_to_float(h) * static_cast<float>(static_cast<int8_t>(blk[2 + k % 32]));
            } else throw std::runtime_error("whisper: " + name + " is " + t.type_name + ", not a table type read here");
            out[r * n + i] = v;
        }
}

// ---------------------------------------------------------------------------------------------------- CPU encoder

class WhisperCpu final : public WhisperEncoder {
public:
    WhisperCpu(const gguf::File& g, const WhisperDims& d, cpu_text::Pool& pool) : d_(d), pool_(pool), isa_(cpu_text::best_isa()) {
        const size_t D = d.dim, F = d.ffn;
        const auto n = [&](const std::string& hf) { return whisper_name(d, hf); };
        for (size_t l = 0; l < d.layers; ++l) {
            const std::string p = "model.encoder.layers." + std::to_string(l) + ".";
            Layer L;
            L.ln1w = g.floats(n(p + "self_attn_layer_norm.weight"), D);
            L.ln1b = g.floats(n(p + "self_attn_layer_norm.bias"), D);
            L.ln2w = g.floats(n(p + "final_layer_norm.weight"), D);
            L.ln2b = g.floats(n(p + "final_layer_norm.bias"), D);
            std::vector<float> w = g.floats(n(p + "self_attn.q_proj.weight"), D * D);
            const std::vector<float> k = g.floats(n(p + "self_attn.k_proj.weight"), D * D), v = g.floats(n(p + "self_attn.v_proj.weight"), D * D);
            w.insert(w.end(), k.begin(), k.end());
            w.insert(w.end(), v.begin(), v.end());
            std::vector<float> b = g.floats(n(p + "self_attn.q_proj.bias"), D);
            b.resize(2 * D, 0.f);
            const std::vector<float> vb = g.floats(n(p + "self_attn.v_proj.bias"), D);
            b.insert(b.end(), vb.begin(), vb.end());
            L.qkv = PackedLinear(w, 3 * D, D, b);
            L.o = linear(g, n(p + "self_attn.out_proj.weight"), D, D, n(p + "self_attn.out_proj.bias"));
            L.fc1 = linear(g, n(p + "fc1.weight"), F, D, n(p + "fc1.bias"));
            L.fc2 = linear(g, n(p + "fc2.weight"), D, F, n(p + "fc2.bias"));
            layers_.push_back(std::move(L));
        }
        lnw_ = g.floats(n("model.encoder.layer_norm.weight"), D);
        lnb_ = g.floats(n("model.encoder.layer_norm.bias"), D);
    }

    bool npu() const override { return false; }

    void run(float* x) override {
        using namespace cpu_text;
        const size_t T = d_.positions, D = d_.dim, F = d_.ffn, H = d_.heads, hd = D / H, ldx = std::max(D, F) + 32;
        avector<float> qkv(T * 3 * D), core(T * D), ff(T * F), nrm(T * D);
        avector<uint16_t> xb(T * ldx);
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        const auto norm_into = [&](const float* w, const float* b) {
            pool_.run(T, [&](size_t t) {
                layer_norm(x + t * D, nrm.data() + t * D, D, w, b, 1e-5f);
                bf16_row(isa_, nrm.data() + t * D, nullptr, 1.f, xb.data() + t * ldx, D);
            });
        };
        for (const Layer& L : layers_) {
            norm_into(L.ln1w.data(), L.ln1b.data());
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.qkv.L, qkv.data(), 3 * D, false}});
            attention(pool_, qkv.data(), 3 * D, qkv.data() + D, 3 * D, qkv.data() + 2 * D, 3 * D, core.data(), D, T, H, H, hd,
                      scale, false);
            pool_.run(T, [&](size_t t) { bf16_row(isa_, core.data() + t * D, nullptr, 1.f, xb.data() + t * ldx, D); });
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.o.L, x, D, true}});
            norm_into(L.ln2w.data(), L.ln2b.data());
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.fc1.L, ff.data(), F, false}});
            pool_.run(T, [&](size_t t) {
                float* r = ff.data() + t * F;
                for (size_t i = 0; i < F; ++i) r[i] = gelu(r[i]);
                bf16_row(isa_, r, nullptr, 1.f, xb.data() + t * ldx, F);
            });
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.fc2.L, x, D, true}});
        }
        pool_.run(T, [&](size_t t) { layer_norm(x + t * D, x + t * D, D, lnw_.data(), lnb_.data(), 1e-5f); });
    }

private:
    struct Layer {
        std::vector<float> ln1w, ln1b, ln2w, ln2b;
        PackedLinear qkv, o, fc1, fc2;
    };
    WhisperDims d_;
    cpu_text::Pool& pool_;
    cpu_text::Isa isa_;
    std::vector<Layer> layers_;
    std::vector<float> lnw_, lnb_;
};

// ---------------------------------------------------------------------------------------------------- the model

struct Decoded {
    std::vector<int32_t> tokens;
    std::vector<float> attention;               // [tokens][positions], the alignment heads' mean
    bool reached_eos = false;
    double stop_probability = -1.0;
};

struct WordT {
    std::string text;
    double start = -1.0, end = -1.0;
};

// Whether a language is written without spaces between words (its words are groups of characters, joined as they are).
bool unspaced(const std::string& lang) {
    return lang == "zh" || lang == "ja" || lang == "th" || lang == "lo" || lang == "my" || lang == "yue";
}

class Whisper final : public Engine {
public:
    Whisper(std::shared_ptr<const gguf::File> gp, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
            const MakeTokenizer& make_tokenizer, const Options& options)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const auto text = [&](const char* name) { return model_text(g, name); };
        const json cfg = json::parse(text("config.json"));
        const json gen = json::parse(text("generation_config.json"));
        if (cfg.value("model_type", std::string()) != "whisper" || cfg.value("activation_function", std::string()) != "gelu")
            throw std::runtime_error("whisper: the GGUF's config.json is not a Whisper model's");
        d_.layers = cfg.at("encoder_layers").get<size_t>();
        d_.dim = cfg.at("d_model").get<size_t>();
        d_.heads = cfg.at("encoder_attention_heads").get<size_t>();
        d_.ffn = cfg.at("encoder_ffn_dim").get<size_t>();
        d_.positions = cfg.at("max_source_positions").get<size_t>();
        d_.mels = cfg.at("num_mel_bins").get<size_t>();
        dec_layers_ = cfg.at("decoder_layers").get<size_t>();
        dec_heads_ = cfg.at("decoder_attention_heads").get<size_t>();
        dec_ffn_ = cfg.at("decoder_ffn_dim").get<size_t>();
        vocab_ = cfg.at("vocab_size").get<size_t>();
        max_positions_ = cfg.at("max_target_positions").get<size_t>();
        eos_ = cfg.at("eos_token_id").get<int32_t>();
        if (d_.dim % d_.heads || d_.dim % dec_heads_ || d_.ffn != 4 * d_.dim || d_.positions * 2 * 160 != 480000)
            throw std::runtime_error("whisper: an unsupported Whisper configuration");
        for (const auto& id : gen.value("suppress_tokens", json::array()))
            if (id.is_number_integer() && id.get<int64_t>() >= 0 && id.get<int64_t>() < static_cast<int64_t>(vocab_))
                suppress_.push_back(id.get<int32_t>());
        for (const auto& p : gen.at("alignment_heads")) {
            const size_t l = p.at(0).get<size_t>(), h = p.at(1).get<size_t>();
            if (l >= dec_layers_ || h >= dec_heads_) throw std::runtime_error("whisper: an alignment head out of range");
            align_.emplace_back(l, h);
        }
        if (align_.empty()) throw std::runtime_error("whisper: the checkpoint has no alignment heads");
        // tokenizer, control tokens, languages
        tok_ = make_tokenizer(text("tokenizer.json"));
        control_.assign(vocab_, 0);
        for (size_t id = 0; id < vocab_; ++id) {
            const std::string p = tok_.token(static_cast<int32_t>(id));
            control_[id] = (p.size() >= 4 && p.compare(0, 2, "<|") == 0 && p.compare(p.size() - 2, 2, "|>") == 0) ||
                           p.compare(0, 10, "[verbatim_") == 0 || p.compare(0, 10, "[intended_") == 0 || p == "<ctx>" ||
                           p == "<ectx>" || p == "<htx>" || p == "<ehtx>" || p == "<vtx>" || p == "<evtx>" || p == "<sot>" ||
                           p == "<eot>";
        }
        crisper_ = tok_.id("[verbatim_1]") >= 0;
        for (const char* t : {"<|startoftranscript|>", "<|transcribe|>", "<|translate|>", "<|notimestamps|>", "<|startofprev|>"})
            if (tok_.id(t) < 0) throw std::runtime_error(std::string("whisper: the tokenizer has no ") + t);
        if (gen.contains("lang_to_id")) {
            for (auto& [k, v] : gen.at("lang_to_id").items()) {
                const std::string code = k.size() > 4 ? k.substr(2, k.size() - 4) : k;
                languages_.emplace_back(code, v.get<int32_t>());
            }
        } else {
            languages_.emplace_back("en", tok_.id("<|en|>"));
        }
        std::sort(languages_.begin(), languages_.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        info_.model = "whisper";
        info_.sample_rate = 16000;
        info_.window_seconds = 30;
        info_.default_language = "en";
        // translation: the full multilingual decoders only (large-v3-turbo's 4 layers were not trained for it, OpenAI's
        // model card; CrisperWhisper is a transcriber)
        info_.flags = kTimestamps | kLanguage | (languages_.size() > 1 ? kDetect : 0) | kPrompt |
                      (!crisper_ && dec_layers_ >= 24 && languages_.size() > 1 ? kTranslate : 0);
        for (const auto& [code, id] : languages_) info_.languages += (info_.languages.empty() ? "" : "\n") + code;
        // the stem and the positional tables
        const size_t D = d_.dim;
        conv1_ = linear(g, "model.encoder.conv1.weight", D, d_.mels * 3, "model.encoder.conv1.bias");
        conv2_ = linear(g, "model.encoder.conv2.weight", D, D * 3, "model.encoder.conv2.bias");
        pos_ = g.floats("model.encoder.embed_positions.weight", d_.positions * D);
        // the decoder
        const size_t F = dec_ffn_;
        for (size_t l = 0; l < dec_layers_; ++l) {
            const std::string p = "model.decoder.layers." + std::to_string(l) + ".";
            Dec L;
            L.n1w = g.floats(p + "self_attn_layer_norm.weight", D);
            L.n1b = g.floats(p + "self_attn_layer_norm.bias", D);
            L.n2w = g.floats(p + "encoder_attn_layer_norm.weight", D);
            L.n2b = g.floats(p + "encoder_attn_layer_norm.bias", D);
            L.n3w = g.floats(p + "final_layer_norm.weight", D);
            L.n3b = g.floats(p + "final_layer_norm.bias", D);
            std::vector<float> w = g.floats(p + "self_attn.q_proj.weight", D * D);
            std::vector<float> k = g.floats(p + "self_attn.k_proj.weight", D * D), v = g.floats(p + "self_attn.v_proj.weight", D * D);
            w.insert(w.end(), k.begin(), k.end());
            w.insert(w.end(), v.begin(), v.end());
            std::vector<float> b = g.floats(p + "self_attn.q_proj.bias", D);
            b.resize(2 * D, 0.f);
            std::vector<float> vb = g.floats(p + "self_attn.v_proj.bias", D);
            b.insert(b.end(), vb.begin(), vb.end());
            L.qkv = PackedLinear(w, 3 * D, D, b);
            L.o = linear(g, p + "self_attn.out_proj.weight", D, D, p + "self_attn.out_proj.bias");
            L.cq = linear(g, p + "encoder_attn.q_proj.weight", D, D, p + "encoder_attn.q_proj.bias");
            k = g.floats(p + "encoder_attn.k_proj.weight", D * D);
            v = g.floats(p + "encoder_attn.v_proj.weight", D * D);
            k.insert(k.end(), v.begin(), v.end());
            std::vector<float> kvb(D, 0.f);
            vb = g.floats(p + "encoder_attn.v_proj.bias", D);
            kvb.insert(kvb.end(), vb.begin(), vb.end());
            L.ckv = PackedLinear(k, 2 * D, D, kvb);
            L.co = linear(g, p + "encoder_attn.out_proj.weight", D, D, p + "encoder_attn.out_proj.bias");
            L.fc1 = linear(g, p + "fc1.weight", F, D, p + "fc1.bias");
            L.fc2 = linear(g, p + "fc2.weight", D, F, p + "fc2.bias");
            dec_.push_back(std::move(L));
        }
        dnw_ = g.floats("model.decoder.layer_norm.weight", D);
        dnb_ = g.floats("model.decoder.layer_norm.bias", D);
        logits_ = linear(g, "model.decoder.embed_tokens.weight", vocab_, D);
        if (timing()) std::fprintf(stderr, "  timing whisper: the CPU parts loaded, %.2f s\n", since(t0));
        // the encoder
        if (kernels) encoder_ = make_whisper_npu(g, d_, std::move(kernels), device);
        else encoder_ = make_whisper_cpu(g, d_, pool_);
        (void)options;
        if (timing()) std::fprintf(stderr, "  timing whisper: loaded, %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return encoder_->npu(); }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        // the language
        std::string language = request.language;
        for (char& c : language) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (!language.empty() && language != "auto" && lang_id(language) < 0)
            throw std::invalid_argument("the model has no language '" + request.language + "'");
        if (language == "auto") language.clear();
        if (language.empty() && !(info_.flags & kDetect)) language = "en";
        translate_ = request.translate;
        max_tokens_ = request.max_tokens > 0 ? request.max_tokens : 256;
        Result result;
        const int64_t window = 480000, hop = window - 4 * 16000;
        const int64_t total = static_cast<int64_t>(audio.size());
        if (total == 0) return result;
        const bool seek = total > window;
        std::vector<int64_t> starts = {0};
        std::vector<std::string> words;
        {
            std::istringstream s(request.prompt);
            for (std::string w; s >> w;) words.push_back(w);
        }
        size_t next = 0;
        while (next < starts.size()) {
            const int64_t start = starts[next];
            const int64_t valid = std::min(window, total - start);
            const int estimate = static_cast<int>(next + 1 + (total - start - valid + window - 1) / window);
            if (progress && !progress("window", static_cast<int>(next), std::max(estimate, static_cast<int>(next) + 1)))
                throw Cancelled();
            std::string context;
            for (size_t i = words.size() > 12 ? words.size() - 12 : 0; i < words.size(); ++i)
                context += (context.empty() ? "" : " ") + words[i];
            const bool final_window = start + valid >= total;
            const std::vector<float> samples(audio.begin() + start, audio.begin() + start + valid);
            Window w = run_window(samples, language, context,
                                  !seek ? 0.0 : final_window ? 2.0 : 4.0, result);
            if (language.empty()) language = w.language;
            size_t keep = w.words.size();
            std::optional<int64_t> next_start;
            if (seek) {
                const auto plan = plan_seek(start, valid, total, window, window - hop, w);
                keep = plan.first;
                next_start = plan.second;
            }
            double seg_end = static_cast<double>(start) / 16000;
            std::string seg_text;
            // the words of a language written without spaces are joined without one (align_words' languages)
            const char* sep = unspaced(language) ? "" : " ";
            for (size_t i = 0; i < keep; ++i) {
                const WordT& word = w.words[i];
                words.push_back(word.text);
                if (!result.text.empty()) result.text += sep;
                result.text += word.text;
                seg_text += (seg_text.empty() ? "" : sep) + word.text;
                if (word.start >= 0) {
                    const double offset = static_cast<double>(start) / 16000;
                    Word t;
                    t.text = word.text;
                    t.start = word.start + offset;
                    t.end = word.end + offset;
                    if (!result.words.empty()) {
                        t.start = std::max(t.start, result.words.back().end);
                        t.end = std::max(t.end, t.start);
                    }
                    seg_end = std::max(seg_end, t.end);
                    result.words.push_back(t);
                }
            }
            if (!seek) {
                result.text = trim(decode_text(w.decoded.tokens));
                seg_text = result.text;
                seg_end = static_cast<double>(start + valid) / 16000;
            }
            result.segments.push_back({seg_text, static_cast<double>(start) / 16000, seg_end});
            if (next_start) starts.push_back(*next_start);
            ++next;
            ++result.windows;
        }
        if (!request.timestamps) result.words.clear();
        result.language = language;
        return result;
    }

private:
    struct Dec {
        std::vector<float> n1w, n1b, n2w, n2b, n3w, n3b;
        PackedLinear qkv, o, cq, ckv, co, fc1, fc2;
    };
    struct Window {
        Decoded decoded;
        std::vector<float> mel;                 // [mels][frames]
        size_t frames = 0;
        std::vector<WordT> words;
        std::string language;
    };

    int32_t lang_id(const std::string& code) const {
        for (const auto& [c, id] : languages_)
            if (c == code) return id;
        return -1;
    }

    std::string decode_text(const std::vector<int32_t>& tokens) const {
        std::vector<int32_t> visible;
        for (const int32_t id : tokens)
            if (id >= 0 && static_cast<size_t>(id) < control_.size() && !control_[static_cast<size_t>(id)]) visible.push_back(id);
        return visible.empty() ? std::string() : tok_.decode(visible);
    }

    std::vector<int32_t> prompt(const std::string& language, const std::string& context) const {
        std::vector<int32_t> tokens;
        if (!crisper_) {
            if (!context.empty()) {
                tokens.push_back(tok_.id("<|startofprev|>"));
                const auto t = tok_.encode(" " + context);
                tokens.insert(tokens.end(), t.begin(), t.end());
            }
        } else {
            std::string text;
            for (int i = 1; i <= 5; ++i) text += "[verbatim_" + std::to_string(i) + "]";
            if (!context.empty()) text += " <ctx> " + context + " <ectx>";
            tokens = tok_.encode(text);
        }
        tokens.push_back(tok_.id("<|startoftranscript|>"));
        tokens.push_back(lang_id(language));
        tokens.push_back(tok_.id(translate_ ? "<|translate|>" : "<|transcribe|>"));
        tokens.push_back(tok_.id("<|notimestamps|>"));
        return tokens;
    }

    // Whisper's log-mel features (audio_frontend.hpp whisper_log_mel's arithmetic: the periodic Hann window of 400,
    // reflection padding, |DFT|^2 in double, Slaney mel filters, log10 clamped at 1e-10, the maximum less 8, (x + 4)
    // / 4, the last frame dropped), with the DFT of a frame as products with a table of cos / sin on the threads.
    std::vector<float> log_mel(const std::vector<float>& x, size_t* frames) {
        constexpr size_t n_fft = 400, hop = 160, bins = n_fft / 2 + 1;
        if (dft_cos_.empty()) {
            dft_cos_.resize(bins * n_fft);
            dft_sin_.resize(bins * n_fft);
            for (size_t k = 0; k < bins; ++k)
                for (size_t i = 0; i < n_fft; ++i) {
                    const double a = -2.0 * audio::kPi * static_cast<double>(k * i % n_fft) / static_cast<double>(n_fft);
                    const double w = 0.5 - 0.5 * std::cos(2.0 * audio::kPi * static_cast<double>(i) / static_cast<double>(n_fft));
                    dft_cos_[k * n_fft + i] = std::cos(a) * w;
                    dft_sin_[k * n_fft + i] = std::sin(a) * w;
                }
            filters_ = audio::mel_filters(16000, n_fft, d_.mels);
        }
        const size_t pad = n_fft / 2, n = x.size(), M = d_.mels;
        std::vector<double> padded(n + 2 * pad);
        for (size_t i = 0; i < padded.size(); ++i) {
            ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
            if (s < 0) s = -s;
            if (s >= static_cast<ptrdiff_t>(n)) s = 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
            padded[i] = x[static_cast<size_t>(s)];
        }
        const size_t F = 1 + (padded.size() - n_fft) / hop, T = F - 1;
        std::vector<float> out(M * T);
        std::vector<float> mx_part(T, -1e30f);
        pool_.run(T, [&](size_t f) {
            double p[bins];
            const double* fr = padded.data() + f * hop;
            for (size_t k = 0; k < bins; ++k) {
                double re = 0, im = 0;
                const double* c = dft_cos_.data() + k * n_fft;
                const double* s = dft_sin_.data() + k * n_fft;
                for (size_t i = 0; i < n_fft; ++i) re += fr[i] * c[i], im += fr[i] * s[i];
                p[k] = static_cast<double>(static_cast<float>(re * re + im * im));
            }
            float mx = -1e30f;
            for (size_t m = 0; m < M; ++m) {
                double s = 0;
                for (size_t k = 0; k < bins; ++k) s += static_cast<double>(filters_[m * bins + k]) * p[k];
                const float v = static_cast<float>(std::log10(std::max(s, 1e-10)));
                out[m * T + f] = v;
                mx = std::max(mx, v);
            }
            mx_part[f] = mx;
        });
        const float mx = *std::max_element(mx_part.begin(), mx_part.end());
        for (float& v : out) v = (std::max(v, mx - 8.f) + 4.f) / 4.f;
        *frames = T;
        return out;
    }

    // ---- the encoder: mel, stem, layers; the cross keys and values of every decoder layer
    void encode(const std::vector<float>& samples, Window& w, Result& result) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> padded = samples;
        padded.resize(480000, 0.f);
        w.mel = log_mel(padded, &w.frames);
        const double mel_s = since(t0);
        const size_t T1 = w.frames, T = d_.positions, D = d_.dim, M = d_.mels;
        if (T1 != 2 * T) throw std::runtime_error("whisper: the mel has " + std::to_string(T1) + " frames");
        // conv1 (k 3, pad 1) + GELU, conv2 (k 3, stride 2, pad 1) + GELU, + the positions
        const size_t ld1 = M * 3 + 32, ld2 = D * 3 + 32;
        avector<uint16_t> col(std::max(T1 * ld1, T * ld2));
        avector<float> h1(T1 * D), x(T * D);
        pool_.run(T1, [&](size_t t) {
            std::vector<float> r(M * 3);
            for (size_t c = 0; c < M; ++c)
                for (size_t k = 0; k < 3; ++k) {
                    const ptrdiff_t s = static_cast<ptrdiff_t>(t + k) - 1;
                    r[c * 3 + k] = s < 0 || s >= static_cast<ptrdiff_t>(T1) ? 0.f : w.mel[c * T1 + static_cast<size_t>(s)];
                }
            cpu_text::bf16_row(isa_, r.data(), nullptr, 1.f, col.data() + t * ld1, M * 3);
        });
        cpu_text::gemm(pool_, isa_, T1, {{col.data(), ld1, &conv1_.L, h1.data(), D, false}});
        pool_.run(T, [&](size_t t) {
            std::vector<float> r(D * 3);
            for (size_t k = 0; k < 3; ++k) {
                const ptrdiff_t s = static_cast<ptrdiff_t>(2 * t + k) - 1;
                for (size_t c = 0; c < D; ++c)
                    r[c * 3 + k] = s < 0 || s >= static_cast<ptrdiff_t>(T1) ? 0.f : gelu(h1[static_cast<size_t>(s) * D + c]);
            }
            cpu_text::bf16_row(isa_, r.data(), nullptr, 1.f, col.data() + t * ld2, D * 3);
        });
        cpu_text::gemm(pool_, isa_, T, {{col.data(), ld2, &conv2_.L, x.data(), D, false}});
        pool_.run(T, [&](size_t t) {
            for (size_t c = 0; c < D; ++c) x[t * D + c] = gelu(x[t * D + c]) + pos_[t * D + c];
        });
        const double stem_s = since(t0) - mel_s;
        const auto t1 = std::chrono::steady_clock::now();
        encoder_->run(x.data());
        const double enc_s = since(t1);
        if (const char* dump = std::getenv("STRIXFLOW_ASR_DUMP"); dump && *dump) {
            // the window's mel [mels][frames] and the encoder's output [positions][dim], float32 (asr checks)
            static int n = 0;
            const std::string base = std::string(dump) + "\\window" + std::to_string(n++);
            if (FILE* fo = std::fopen((base + "_mel.f32").c_str(), "wb")) { std::fwrite(w.mel.data(), 4, w.mel.size(), fo); std::fclose(fo); }
            if (FILE* fo = std::fopen((base + "_enc.f32").c_str(), "wb")) { std::fwrite(x.data(), 4, x.size(), fo); std::fclose(fo); }
        }
        // the cross keys and values: k [heads][hd][T] (transposed), v [T][D]
        const size_t H = dec_heads_, hd = D / H, ldx = D + 32;
        avector<uint16_t> xb(T * ldx);
        pool_.run(T, [&](size_t t) { cpu_text::bf16_row(isa_, x.data() + t * D, nullptr, 1.f, xb.data() + t * ldx, D); });
        ck_.resize(dec_layers_);
        cv_.resize(dec_layers_);
        avector<float> kv(T * 2 * D);
        for (size_t l = 0; l < dec_layers_; ++l) {
            cpu_text::gemm(pool_, isa_, T, {{xb.data(), ldx, &dec_[l].ckv.L, kv.data(), 2 * D, false}});
            ck_[l].resize(T * D);
            cv_[l].resize(T * D);
            pool_.run(H, [&](size_t h) {
                for (size_t dd = 0; dd < hd; ++dd)
                    for (size_t t = 0; t < T; ++t) ck_[l][(h * hd + dd) * T + t] = kv[t * 2 * D + h * hd + dd];
            });
            pool_.run(T, [&](size_t t) { std::memcpy(cv_[l].data() + t * D, kv.data() + t * 2 * D + D, D * sizeof(float)); });
        }
        result.encode_seconds += since(t0);
        if (timing())
            std::fprintf(stderr, "  timing whisper: window encoded in %.3f s (mel %.3f s, stem %.3f s, layers %.3f s, cross k / v %.3f s)\n",
                         since(t0), mel_s, stem_s, enc_s, since(t1) - enc_s);
    }

    // ---- one decoder step: token at position pos; the logits (when wanted) and the alignment heads' probabilities
    void reset_cache() {
        const size_t D = d_.dim;
        sk_.assign(dec_layers_, std::vector<float>(max_positions_ * D, 0.f));
        sv_.assign(dec_layers_, std::vector<float>(max_positions_ * D, 0.f));
    }

    void step(int32_t token, size_t pos, std::vector<float>* logits, std::vector<float>* align) {
        using namespace cpu_text;
        const size_t D = d_.dim, H = dec_heads_, hd = D / H, F = dec_ffn_, T = d_.positions, ldx = std::max(D, F) + 32;
        std::vector<float> x(D), n(D), q(3 * D), core(D), ff(F);
        avector<uint16_t> xb(ldx);
        rows_of(*g_, "model.decoder.embed_tokens.weight", static_cast<size_t>(token), D, x.data());
        std::vector<float> p(D);
        rows_of(*g_, "model.decoder.embed_positions.weight", pos, D, p.data());
        for (size_t i = 0; i < D; ++i) x[i] += p[i];
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        if (align) align->assign(T, 0.f);
        for (size_t l = 0; l < dec_layers_; ++l) {
            const Dec& L = dec_[l];
            // self attention over the cache
            layer_norm(x.data(), n.data(), D, L.n1w.data(), L.n1b.data(), 1e-5f);
            bf16_row(isa_, n.data(), nullptr, 1.f, xb.data(), D);
            gemm(pool_, isa_, 1, {{xb.data(), ldx, &L.qkv.L, q.data(), 3 * D, false}});
            std::memcpy(sk_[l].data() + pos * D, q.data() + D, D * sizeof(float));
            std::memcpy(sv_[l].data() + pos * D, q.data() + 2 * D, D * sizeof(float));
            pool_.run(H, [&](size_t h) {
                std::vector<float> s(pos + 1);
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j <= pos; ++j) {
                    float dot = 0.f;
                    const float* kj = sk_[l].data() + j * D + h * hd;
                    for (size_t e = 0; e < hd; ++e) dot += q[h * hd + e] * kj[e];
                    s[j] = dot * scale;
                    mx = std::max(mx, s[j]);
                }
                double z = 0;
                for (float& v : s) v = std::exp(v - mx), z += v;
                float acc[256] = {};
                for (size_t j = 0; j <= pos; ++j) {
                    const float* vj = sv_[l].data() + j * D + h * hd;
                    for (size_t e = 0; e < hd; ++e) acc[e] += s[j] * vj[e];
                }
                for (size_t e = 0; e < hd; ++e) core[h * hd + e] = static_cast<float>(acc[e] / z);
            });
            bf16_row(isa_, core.data(), nullptr, 1.f, xb.data(), D);
            gemm(pool_, isa_, 1, {{xb.data(), ldx, &L.o.L, x.data(), D, true}});
            // cross attention
            layer_norm(x.data(), n.data(), D, L.n2w.data(), L.n2b.data(), 1e-5f);
            bf16_row(isa_, n.data(), nullptr, 1.f, xb.data(), D);
            gemm(pool_, isa_, 1, {{xb.data(), ldx, &L.cq.L, q.data(), D, false}});
            std::vector<std::vector<float>> probs(H);
            pool_.run(H, [&](size_t h) {
                std::vector<float>& s = probs[h];
                s.assign(T, 0.f);
                for (size_t e = 0; e < hd; ++e) {
                    const float qe = q[h * hd + e] * scale;
                    const float* kd = ck_[l].data() + (h * hd + e) * T;
                    for (size_t t = 0; t < T; ++t) s[t] += qe * kd[t];
                }
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t t = 0; t < T; ++t) mx = std::max(mx, s[t]);
                double z = 0;
                for (size_t t = 0; t < T; ++t) s[t] = std::exp(s[t] - mx), z += s[t];
                const float inv = static_cast<float>(1.0 / z);
                for (size_t t = 0; t < T; ++t) s[t] *= inv;
                float acc[256] = {};
                for (size_t t = 0; t < T; ++t) {
                    const float* vt = cv_[l].data() + t * D + h * hd;
                    const float pt = s[t];
                    for (size_t e = 0; e < hd; ++e) acc[e] += pt * vt[e];
                }
                for (size_t e = 0; e < hd; ++e) core[h * hd + e] = acc[e];
            });
            if (align)
                for (const auto& [al, ah] : align_)
                    if (al == l)
                        for (size_t t = 0; t < T; ++t) (*align)[t] += probs[ah][t] / static_cast<float>(align_.size());
            bf16_row(isa_, core.data(), nullptr, 1.f, xb.data(), D);
            gemm(pool_, isa_, 1, {{xb.data(), ldx, &L.co.L, x.data(), D, true}});
            // MLP
            layer_norm(x.data(), n.data(), D, L.n3w.data(), L.n3b.data(), 1e-5f);
            bf16_row(isa_, n.data(), nullptr, 1.f, xb.data(), D);
            gemm(pool_, isa_, 1, {{xb.data(), ldx, &L.fc1.L, ff.data(), F, false}});
            for (float& v : ff) v = gelu(v);
            bf16_row(isa_, ff.data(), nullptr, 1.f, xb.data(), F);
            gemm(pool_, isa_, 1, {{xb.data(), ldx, &L.fc2.L, x.data(), D, true}});
        }
        if (!logits) return;
        layer_norm(x.data(), n.data(), D, dnw_.data(), dnb_.data(), 1e-5f);
        bf16_row(isa_, n.data(), nullptr, 1.f, xb.data(), D);
        logits->assign(logits_.L.out, 0.f);
        gemm(pool_, isa_, 1, {{xb.data(), ldx, &logits_.L, logits->data(), logits_.L.out, false}});
        logits->resize(vocab_);
    }

    // The language of a window: <|startoftranscript|> alone, the most likely language token.
    std::string detect() {
        reset_cache();
        std::vector<float> logits;
        step(tok_.id("<|startoftranscript|>"), 0, &logits, nullptr);
        std::string best = "en";
        float mx = -std::numeric_limits<float>::infinity();
        for (const auto& [code, id] : languages_)
            if (logits[static_cast<size_t>(id)] > mx) mx = logits[static_cast<size_t>(id)], best = code;
        return best;
    }

    // ---- whisper_runtime.cpp's decode_from
    void decode_from(Decoded& r, const std::vector<int32_t>& active, size_t keep, std::optional<int32_t> ban_first,
                     size_t min_new = 0, float temperature = 0.f, uint32_t seed = 0) {
        const size_t T = d_.positions;
        std::vector<int32_t> prefix = active;
        prefix.insert(prefix.end(), r.tokens.begin(), r.tokens.begin() + static_cast<std::ptrdiff_t>(keep));
        const size_t steps = std::min<size_t>(max_positions_, prefix.size() + static_cast<size_t>(max_tokens_) - 1);
        std::mt19937 rng(seed);
        r.tokens.resize(keep);
        r.attention.resize(keep * T);
        r.reached_eos = false;
        r.stop_probability = -1.0;
        reset_cache();
        std::vector<float> logits, att;
        int32_t next = 0;
        for (size_t s = 0; s < steps; ++s) {
            const bool last_prefix = s + 1 >= prefix.size();
            step(s < prefix.size() ? prefix[s] : next, s, last_prefix ? &logits : nullptr, last_prefix ? &att : nullptr);
            if (!last_prefix) continue;
            for (const int32_t id : suppress_) logits[static_cast<size_t>(id)] = -std::numeric_limits<float>::infinity();
            if (ban_first && s + 1 == prefix.size()) logits[static_cast<size_t>(*ban_first)] = -std::numeric_limits<float>::infinity();
            if (r.tokens.size() < min_new) logits[static_cast<size_t>(eos_)] = -std::numeric_limits<float>::infinity();
            if (temperature > 0.f) {
                float mx = -std::numeric_limits<float>::infinity();
                for (const float v : logits) mx = std::max(mx, v);
                std::vector<double> p(logits.size());
                double z = 0;
                for (size_t i = 0; i < logits.size(); ++i) z += p[i] = std::exp((logits[i] - mx) / temperature);
                double u = std::uniform_real_distribution<double>(0.0, z)(rng);
                next = static_cast<int32_t>(logits.size() - 1);
                for (size_t i = 0; i < p.size(); ++i) {
                    if (u < p[i]) {
                        next = static_cast<int32_t>(i);
                        break;
                    }
                    u -= p[i];
                }
            } else {
                next = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
            if (!std::isfinite(logits[static_cast<size_t>(next)])) throw std::runtime_error("whisper: non-finite logits");
            if (next == eos_) {
                r.reached_eos = true;
                double sum = 0;
                for (const float v : logits) sum += std::exp(static_cast<double>(v - logits[static_cast<size_t>(next)]));
                r.stop_probability = 1.0 / sum;
                break;
            }
            r.tokens.push_back(next);
            r.attention.insert(r.attention.end(), att.begin(), att.end());
        }
    }

    size_t word_count(const std::vector<int32_t>& tokens) const {
        std::istringstream s(decode_text(tokens));
        size_t n = 0;
        for (std::string w; s >> w;) ++n;
        return n;
    }

    // ---- whisper_runtime.cpp's transcribe: a window
    Window run_window(const std::vector<float>& samples, const std::string& language_in, const std::string& context,
                      double recovery_tail, Result& result) {
        Window w;
        encode(samples, w, result);
        const auto t0 = std::chrono::steady_clock::now();
        w.language = language_in.empty() ? detect() : language_in;
        const std::vector<int32_t> pr = prompt(w.language, context);
        Decoded& r = w.decoded;
        decode_from(r, pr, 0, std::nullopt);
        // the loop repair: keep one repetition, ban the loop starter for one step, at most three times
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::optional<std::pair<size_t, size_t>> loop;
            for (size_t start = 0; start < r.tokens.size() && !loop; ++start)
                for (size_t n = 1; n <= 24; ++n) {
                    const size_t repeats = n <= 2 ? 8 : n == 3 ? 4 : 3;
                    if (start + n * repeats > r.tokens.size()) continue;
                    bool matches = true;
                    for (size_t k = 1; k < repeats && matches; ++k)
                        matches = std::equal(r.tokens.begin() + static_cast<std::ptrdiff_t>(start),
                                             r.tokens.begin() + static_cast<std::ptrdiff_t>(start + n),
                                             r.tokens.begin() + static_cast<std::ptrdiff_t>(start + k * n));
                    if (matches) {
                        loop = std::make_pair(start, n);
                        break;
                    }
                }
            if (!loop) break;
            decode_from(r, pr, loop->first + loop->second, r.tokens[loop->first]);
        }
        // speech energy of the window's mel frames
        const size_t frames = w.frames, bins = d_.mels;
        std::vector<float> energy(frames, 0.f);
        for (size_t f = 0; f < frames; ++f) {
            for (size_t m = 0; m < bins; ++m) energy[f] += w.mel[m * frames + f];
            energy[f] /= static_cast<float>(bins);
        }
        std::vector<float> sorted = energy;
        std::sort(sorted.begin(), sorted.end());
        const auto percentile = [&](double q) {
            const double index = q * static_cast<double>(frames - 1);
            const size_t lo = static_cast<size_t>(index);
            return sorted[lo] + (sorted[std::min(lo + 1, frames - 1)] - sorted[lo]) * (index - static_cast<double>(lo));
        };
        const double floor = percentile(0.1), energy_range = percentile(0.95) - floor, threshold = floor + 0.2 * energy_range;
        // the coverage recovery (CrisperWhisper's other mode; a plain checkpoint's sibling prompt is its prompt, whose
        // greedy decode is the one above: only the sampling below differs from it)
        if (energy_range >= 1e-3) {
            const double speech = 0.01 * static_cast<double>(std::count_if(energy.begin(), energy.end(), [&](float v) { return v > threshold; }));
            size_t best_count = word_count(r.tokens);
            if (speech >= 5.0 && static_cast<double>(best_count) < 0.5 * speech) {
                Decoded best = r;
                size_t reference = best_count;
                if (crisper_) {
                    // the sibling mode's prompt: CrisperWhisper's intended tokens
                    std::string text;
                    for (int i = 1; i <= 5; ++i) text += "[intended_" + std::to_string(i) + "]";
                    if (!context.empty()) text += " <ctx> " + context + " <ectx>";
                    std::vector<int32_t> sib = tok_.encode(text);
                    const std::vector<int32_t> tail(pr.end() - 4, pr.end());
                    sib.insert(sib.end(), tail.begin(), tail.end());
                    decode_from(r, sib, 0, std::nullopt);
                    reference = word_count(r.tokens);
                }
                if (reference >= 8 && static_cast<double>(best_count) < 0.5 * static_cast<double>(reference)) {
                    bool recovered = false;
                    uint32_t seed = 0;
                    for (const float temperature : {0.4f, 0.6f, 0.8f, 1.0f}) {
                        for (int draw = 0; draw < 3 && !recovered; ++draw) {
                            decode_from(r, pr, 0, std::nullopt, 0, temperature, seed++);
                            bool loop = false;
                            for (size_t n = 1; n <= 5 && !loop; ++n)
                                for (size_t start = 0; start + n * 8 <= r.tokens.size() && !loop; ++start) {
                                    loop = true;
                                    for (size_t k = 1; k < 8 && loop; ++k)
                                        loop = std::equal(r.tokens.begin() + static_cast<std::ptrdiff_t>(start),
                                                          r.tokens.begin() + static_cast<std::ptrdiff_t>(start + n),
                                                          r.tokens.begin() + static_cast<std::ptrdiff_t>(start + k * n));
                                }
                            if (loop) continue;
                            const size_t count = word_count(r.tokens);
                            recovered = static_cast<double>(count) >= 0.5 * speech;
                            if (count > best_count || recovered) {
                                best_count = count;
                                best = r;
                            }
                        }
                        if (recovered) break;
                    }
                }
                r = best;
            }
        }
        w.words = align_words(w);
        // the early end-of-text recovery
        if (recovery_tail > 0.0 && r.reached_eos && r.stop_probability < 0.7) {
            double last_end = -1.0;
            for (const auto& word : w.words) last_end = std::max(last_end, word.end);
            size_t active = 0;
            if (last_end >= 0.0 && energy_range >= 1e-3)
                for (size_t f = static_cast<size_t>(last_end / 0.01); f < energy.size(); ++f) active += energy[f] > threshold;
            if (static_cast<double>(active) * 0.01 >= recovery_tail) {
                Decoded old = r;
                decode_from(r, pr, 0, std::nullopt, old.tokens.size() + 1);
                const bool accept = r.reached_eos && r.stop_probability >= 0.9 && r.tokens.size() > old.tokens.size();
                if (accept) w.words = align_words(w);
                else r = old;
            }
        }
        result.decode_seconds += since(t0);
        if (timing())
            std::fprintf(stderr, "  timing whisper: window decoded in %.3f s, %zu tokens, eos %d\n", since(t0), r.tokens.size(),
                         r.reached_eos ? 1 : 0);
        return w;
    }

    // ---- alignment.cpp's align_words
    std::vector<WordT> align_words(const Window& w) const {
        const Decoded& d = w.decoded;
        const size_t frames = d_.positions;
        std::vector<std::vector<size_t>> groups;
        std::vector<size_t> current;
        const auto flush = [&]() {
            if (!current.empty()) groups.push_back(std::move(current));
            current.clear();
        };
        const bool unicode = unspaced(w.language);
        for (size_t i = 0; i < d.tokens.size(); ++i) {
            const int32_t id = d.tokens[i];
            const std::string piece = decode_text({id});
            if (piece.empty() || id == 220 || piece == " ") {
                flush();
                continue;
            }
            if (piece.front() == ' ') flush();
            current.push_back(i);
            if (unicode) {
                std::vector<int32_t> ids;
                for (const size_t k : current) ids.push_back(d.tokens[k]);
                const std::string text = decode_text(ids);
                // the tokenizer decodes the bytes of a character cut between tokens as U+FFFD: not a word's end
                const bool cut = text.size() >= 3 && text.compare(text.size() - 3, 3, "\xEF\xBF\xBD") == 0;
                if (publishable_end(text) == text.size() && !cut) flush();
            }
        }
        flush();
        if (groups.empty()) return {};
        std::vector<float> token_logp(d.attention.size());
        for (size_t t = 0; t < d.tokens.size(); ++t) {
            double sum = 0.0;
            for (size_t f = 0; f < frames; ++f) sum += std::pow(std::max(0.0, static_cast<double>(d.attention[t * frames + f])), 5.0);
            sum = std::max(sum, 1e-8);
            for (size_t f = 0; f < frames; ++f) {
                const double a = std::max(0.0, static_cast<double>(d.attention[t * frames + f]));
                token_logp[t * frames + f] = static_cast<float>(std::log(std::pow(a, 5.0) / sum + 1e-8));
            }
        }
        const size_t mel_frames = w.frames, bins = d_.mels;
        std::vector<float> energy(mel_frames, 0.f);
        for (size_t f = 0; f < mel_frames; ++f) {
            for (size_t m = 0; m < bins; ++m) energy[f] += w.mel[m * mel_frames + f];
            energy[f] /= static_cast<float>(bins);
        }
        std::vector<float> sorted = energy;
        std::sort(sorted.begin(), sorted.end());
        const auto percentile = [&](double q) {
            const double position = q * static_cast<double>(sorted.size() - 1);
            const size_t lo = static_cast<size_t>(position);
            return sorted[lo] + (sorted[std::min(lo + 1, sorted.size() - 1)] - sorted[lo]) * (position - static_cast<double>(lo));
        };
        const double low = percentile(0.1), high = percentile(0.9);
        for (float& v : energy) v = static_cast<float>(std::clamp((v - low) / std::max(1e-6, high - low), 0.0, 1.0));
        std::vector<float> blank(frames);
        for (size_t f = 0; f < frames; ++f) {
            const double position = static_cast<double>(f) * static_cast<double>(mel_frames - 1) / static_cast<double>(frames - 1);
            const size_t lo = static_cast<size_t>(position);
            const double value = energy[lo] + (energy[std::min(lo + 1, mel_frames - 1)] - energy[lo]) * (position - static_cast<double>(lo));
            const double p = std::clamp(1.0 - value, 1e-4, 1.0 - 1e-4);
            blank[f] = static_cast<float>(std::log(std::clamp(p * p * p, 1e-4, 1.0) + 1e-6) - 3.0);
        }
        std::vector<float> emission(groups.size() * frames, -1e9f);
        std::vector<WordT> words;
        for (size_t wi = 0; wi < groups.size(); ++wi) {
            std::vector<int32_t> ids;
            for (size_t j = 0; j < groups[wi].size(); ++j) {
                const size_t t = groups[wi][j];
                ids.push_back(d.tokens[t]);
                for (size_t f = 0; f < frames; ++f) {
                    float& e = emission[wi * frames + f];
                    const float p = token_logp[t * frames + f];
                    e = j == 0 ? p : std::max(e, p) + std::log1p(std::exp(-std::abs(e - p)));
                }
            }
            WordT word;
            word.text = trim(decode_text(ids));
            words.push_back(word);
        }
        const size_t states = 2 * groups.size() + 1;
        std::vector<float> previous(states, -1e9f), next(states);
        std::vector<uint8_t> back(states * frames, 0);
        previous[0] = blank[0];
        for (size_t f = 1; f < frames; ++f) {
            for (size_t s = 0; s < states; ++s) {
                const float advance = s > 0 ? previous[s - 1] : -1e9f;
                const bool take = advance > previous[s];
                back[s * frames + f] = take;
                next[s] = (take ? advance : previous[s]) + (s % 2 == 0 ? blank[f] : emission[(s / 2) * frames + f]);
            }
            previous.swap(next);
        }
        size_t state = 0;
        for (size_t s = 1; s < states; ++s)
            if (previous[s] + static_cast<float>(s) * 1e-4f > previous[state] + static_cast<float>(state) * 1e-4f) state = s;
        for (size_t f = frames; f-- > 0;) {
            if (state % 2 == 1) {
                WordT& word = words[state / 2];
                word.start = static_cast<double>(f) * 0.02;
                if (word.end < 0) word.end = word.start;
            }
            if (f > 0 && back[state * frames + f]) --state;
        }
        WordT* prior = nullptr;
        for (WordT& word : words) {
            if (word.start < 0) continue;
            if (prior) {
                const double gap = word.start - prior->end;
                if (gap > 0 && gap <= 0.1) {
                    prior->end += gap / 2;
                    word.start = prior->end;
                }
            }
            prior = &word;
        }
        return words;
    }

    // ---- seek.cpp's plan_seek_window: (the words kept, the next window's start)
    std::pair<size_t, std::optional<int64_t>> plan_seek(int64_t start, int64_t samples, int64_t input, int64_t window,
                                                        int64_t overlap, const Window& w) const {
        const std::vector<WordT>& words = w.words;
        const double window_sec = static_cast<double>(samples) / 16000, full_sec = static_cast<double>(window) / 16000;
        const double overlap_sec = static_cast<double>(overlap) / 16000;
        const double edge_sec = std::min({1.0, overlap_sec, 0.25 * full_sec}), min_advance_sec = std::min(1.0, 0.25 * full_sec);
        const bool final_window = start + samples >= input;
        size_t keep = words.size();
        double fixed_step = -1.0;
        if (!final_window) {
            while (keep > 0 && (words[keep - 1].start < 0 || words[keep - 1].end > window_sec - edge_sec)) --keep;
            if (!w.decoded.reached_eos && keep == words.size() && keep > 0) --keep;
            if (keep == 0 && w.decoded.reached_eos) {
                const auto first = std::find_if(words.begin(), words.end(), [](const WordT& x) { return x.start >= 0.0; });
                if (first != words.end() && first->start < min_advance_sec) {
                    fixed_step = window_sec - edge_sec;
                    for (size_t i = 0; i < words.size() && (words[i].start < 0.0 || words[i].start < fixed_step); ++i)
                        if (words[i].start >= 0.0) keep = i + 1;
                }
            }
        }
        double last_end = -1.0;
        for (size_t i = 0; i < keep; ++i) last_end = std::max(last_end, words[i].end);
        double advance;
        if (fixed_step >= 0.0) advance = fixed_step;
        else if (last_end >= 0.0) advance = last_end;
        else if (!final_window && keep < words.size() && words[keep].start >= 0.0) advance = words[keep].start;
        else advance = window_sec;
        if (final_window) {
            // the last window stopped early with speech left after its last word: decode the rest too
            const size_t frames = w.frames, bins = d_.mels;
            std::vector<uint8_t> speech(frames, 0);
            if (frames >= 2) {
                std::vector<float> energy(frames, 0.f);
                for (size_t f = 0; f < frames; ++f) {
                    for (size_t m = 0; m < bins; ++m) energy[f] += w.mel[m * frames + f];
                    energy[f] /= static_cast<float>(bins);
                }
                std::vector<float> sorted = energy;
                std::sort(sorted.begin(), sorted.end());
                const auto percentile = [&](double q) {
                    const double index = q * static_cast<double>(frames - 1);
                    const size_t lo = static_cast<size_t>(index);
                    return sorted[lo] + (sorted[std::min(lo + 1, frames - 1)] - sorted[lo]) * (index - static_cast<double>(lo));
                };
                const double floor = percentile(0.1), range = percentile(0.95) - floor;
                if (range >= 1e-3)
                    for (size_t f = 0; f < frames; ++f) speech[f] = energy[f] > floor + 0.2 * range;
            }
            size_t active = 0;
            for (size_t f = static_cast<size_t>(std::max(0.0, last_end) / 0.01); f < speech.size() && f < static_cast<size_t>(window_sec / 0.01); ++f)
                active += speech[f] != 0;
            if (last_end < 0.0 || !w.decoded.reached_eos || window_sec - last_end < 2.0 || 0.01 * static_cast<double>(active) < 1.0)
                return {keep, std::nullopt};
        }
        advance = std::max(advance, min_advance_sec);
        const int64_t next = start + static_cast<int64_t>(std::llround(advance * 16000));
        if (next < input) return {keep, next};
        return {keep, std::nullopt};
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    WhisperDims d_;
    size_t dec_layers_ = 0, dec_heads_ = 0, dec_ffn_ = 0, vocab_ = 0, max_positions_ = 448;
    int32_t eos_ = 0;
    std::vector<int32_t> suppress_;
    std::vector<std::pair<size_t, size_t>> align_;
    std::vector<std::pair<std::string, int32_t>> languages_;
    Tokenizer tok_;
    std::vector<uint8_t> control_;
    bool crisper_ = false, translate_ = false;
    int max_tokens_ = 256;
    Info info_;
    PackedLinear conv1_, conv2_, logits_;
    std::vector<float> pos_, dnw_, dnb_;
    std::vector<Dec> dec_;
    std::unique_ptr<WhisperEncoder> encoder_;
    std::vector<std::vector<float>> ck_, cv_, sk_, sv_;
    std::vector<double> dft_cos_, dft_sin_;
    std::vector<float> filters_;
};

}  // namespace

std::unique_ptr<WhisperEncoder> make_whisper_cpu(const gguf::File& g, const WhisperDims& d, cpu_text::Pool& pool) {
    return std::make_unique<WhisperCpu>(g, d, pool);
}

std::unique_ptr<Engine> make_whisper_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                            const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                            const Options& options) {
    return std::make_unique<Whisper>(std::move(g), std::move(kernels), device, make_tokenizer, options);
}

}  // namespace open_diffusion::asr

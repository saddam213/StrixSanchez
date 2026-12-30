// Boson AI Higgs Audio v3 STT (audio.cpp's higgs_audio_stt) from its GGUF: Whisper Large v3's encoder over chunks of
// 4 s and a Qwen3 1.7B language model that writes the transcript.
//
//   front end   the audio in chunks of 4 s (config.json's chunk_size_seconds), each with Whisper's log-mel of its own
//               (128 bins, floored at the chunk's maximum less 8); a shorter last chunk is padded with zero frames to
//               the longest (a multiple of 16 frames) and its rows past the audio are masked as keys
//   encoder     Whisper's: two convolutions (GELU), the positions of a chunk, 32 pre-LN layers at 1280 with attention
//               within the chunk; then the model's projector: the mean of every two rows, the encoder's LayerNorm, a
//               depthwise convolution of 3 with stride 2, Linear, ReLU, Linear: 12.5 rows a second at the language
//               model's width, the rows of the chunks one after another
//   prompt      "<|im_start|>user\n{instruction}<|audio_bos|><|AUDIO|>...<|audio_eos|><|im_end|>\n<|im_start|>assistant\n",
//               the audio token once per row (their embeddings replaced by the rows). The instruction is the request's
//               prompt, or the model's own: "Transcribe the speech. Output only the spoken words in lowercase with no
//               punctuation."
//   decoding    Qwen3's decoder on the CPU (cpu_decoder.hpp, Q8_0 weights kept 8-bit), greedy to <|endoftext|> or
//               <|im_end|> or max_tokens (1024); the model's text rules (transcribe.py's): a <think> block is dropped
//               (an open one is the transcript), a phrase of 1 to 16 words said again and again is cut to two (a word
//               to three), white space runs become a space
//   long audio  one pass up to 30 s, longer audio in pieces cut at a pause near it (asr_chunks.hpp), the texts joined
//               with a space; STRIXFLOW_HIGGS_SECONDS: another single pass length, STRIXFLOW_HIGGS_CHUNKS=fixed:
//               fixed cuts at it (audio.cpp's own default is a separate request every 4 s, which cuts words in two)
//
// Everything runs on the CPU: the encoder is Whisper Large v3's, but over chunks of 200 rows with masked keys, and the
// Whisper-NPU2 kernel set is one program of whole layers over 1500 rows without a mask.
#include "asr.hpp"
#include "asr_chunks.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"

#include "audio_frontend.hpp"
#include "cpu_decoder.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "npu_lm_set.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

using cpu_text::avector;

double since_h(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

float gelu_erf_h(float v) {
    return 0.5f * v * (1.f + std::erf(v * 0.70710678118654752f));
}

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// transcribe.py's _collapse_ngram: a phrase of n words that the text already ends with max_rep times is dropped
std::vector<std::string> collapse_ngram(const std::vector<std::string>& words, size_t n, size_t max_rep) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < words.size()) {
        bool skip = false;
        if (out.size() >= n && i + n <= words.size()) {
            bool same = true;
            for (size_t j = 0; j < n && same; ++j) same = words[i + j] == out[out.size() - n + j];
            if (same) {
                size_t reps = 1;
                while (out.size() >= n * (reps + 1)) {
                    bool prev = true;
                    const size_t base = out.size() - n * (reps + 1), ref = out.size() - n;
                    for (size_t j = 0; j < n && prev; ++j) prev = out[base + j] == out[ref + j];
                    if (!prev) break;
                    ++reps;
                }
                if (reps >= max_rep) {
                    i += n;
                    skip = true;
                }
            }
        }
        if (!skip) out.push_back(words[i++]);
    }
    return out;
}

std::string post_process(std::string text) {
    for (size_t a = text.find("<think>"); a != std::string::npos; a = text.find("<think>", a)) {
        const size_t b = text.find("</think>", a + 7);
        if (b == std::string::npos) break;
        text.erase(a, b + 8 - a);
    }
    if (const size_t a = text.find("<think>"); a != std::string::npos) text = text.substr(a + 7);
    std::vector<std::string> words;
    for (size_t p = 0; p < text.size();) {
        while (p < text.size() && is_space(text[p])) ++p;
        const size_t s = p;
        while (p < text.size() && !is_space(text[p])) ++p;
        if (s < p) words.push_back(text.substr(s, p - s));
    }
    for (size_t n = 16; n >= 1; --n) words = collapse_ngram(words, n, n == 1 ? 3 : 2);
    std::string out;
    for (const std::string& w : words) out += (out.empty() ? "" : " ") + w;
    return out;
}

struct ELayer {
    std::vector<float> ln1w, ln1b, ln2w, ln2b;
    cpu_decoder::DLinear qkv, o, fc1, fc2;
};

class Higgs final : public Engine {
public:
    Higgs(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, const Options& options)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const json cfg = json::parse(model_text(g, "config.json"));
        const json& a = cfg.at("audio_encoder_config");
        const json& t = cfg.at("text_config");
        D_ = a.at("d_model").get<size_t>();
        H_ = a.at("encoder_attention_heads").get<size_t>();
        F_ = a.at("encoder_ffn_dim").get<size_t>();
        mels_ = a.at("num_mel_bins").get<size_t>();
        positions_ = a.at("max_source_positions").get<size_t>();
        const size_t layers = a.at("encoder_layers").get<size_t>();
        chunk_samples_ = static_cast<size_t>(std::llround(cfg.value("chunk_size_seconds", 4.0) * 16000.0));
        if (D_ % H_ != 0 || D_ % 32 != 0 || cfg.value("projector_temporal_downsample", 2) != 2 || cfg.value("projector_type", std::string("mlp")) != "mlp" ||
            cfg.value("audio_adapter_type", std::string("stack")) != "stack" || chunk_samples_ < 1600 || chunk_samples_ / 320 > positions_ || mels_ % 2 != 0)
            throw std::runtime_error("higgs stt: an unsupported encoder configuration");
        const auto conv = [&](const std::string& n, size_t in) {
            // a convolution as a Linear over rows of 3 frames: W[o][k in + c] = w[o][c][k]
            const std::vector<float> w = g.floats(n + ".weight", D_ * in * 3);
            std::vector<float> f(D_ * 3 * in);
            for (size_t o = 0; o < D_; ++o)
                for (size_t c = 0; c < in; ++c)
                    for (size_t k = 0; k < 3; ++k) f[o * 3 * in + k * in + c] = w[(o * in + c) * 3 + k];
            return cpu_decoder::make_linear(pool_, f, D_, 3 * in, g.floats(n + ".bias", D_));
        };
        conv1_ = conv("audio_tower.conv1", mels_);
        conv2_ = conv("audio_tower.conv2", D_);
        pos_ = g.floats("audio_tower.embed_positions.weight", positions_ * D_);
        enc_.resize(layers);
        for (size_t l = 0; l < layers; ++l) {
            const std::string p = "audio_tower.layers." + std::to_string(l) + ".";
            ELayer& L = enc_[l];
            L.ln1w = g.floats(p + "self_attn_layer_norm.weight", D_);
            L.ln1b = g.floats(p + "self_attn_layer_norm.bias", D_);
            L.ln2w = g.floats(p + "final_layer_norm.weight", D_);
            L.ln2b = g.floats(p + "final_layer_norm.bias", D_);
            L.qkv = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.q_proj.weight", D_}, {p + "self_attn.k_proj.weight", D_}, {p + "self_attn.v_proj.weight", D_}}, D_, true);
            std::vector<float> b = g.floats(p + "self_attn.q_proj.bias", D_);
            b.resize(2 * D_, 0.f);
            const std::vector<float> vb = g.floats(p + "self_attn.v_proj.bias", D_);
            b.insert(b.end(), vb.begin(), vb.end());
            L.qkv.bias = std::move(b);
            L.qkv.fix();
            L.o = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.out_proj.weight", D_}}, D_, true, p + "self_attn.out_proj.bias");
            L.fc1 = cpu_decoder::make_linear(pool_, g, {{p + "fc1.weight", F_}}, D_, true, p + "fc1.bias");
            L.fc2 = cpu_decoder::make_linear(pool_, g, {{p + "fc2.weight", D_}}, F_, true, p + "fc2.bias");
        }
        lnw_ = g.floats("audio_tower.layer_norm.weight", D_);
        lnb_ = g.floats("audio_tower.layer_norm.bias", D_);
        temporal_ = g.floats("audio_encoder_proj.temporal.weight", D_ * 3);
        temporal_b_ = g.floats("audio_encoder_proj.temporal.bias", D_);
        // the language model
        cpu_decoder::Dims d;
        d.layers = t.at("num_hidden_layers").get<size_t>();
        d.dim = t.at("hidden_size").get<size_t>();
        d.ffn = t.at("intermediate_size").get<size_t>();
        d.heads = t.at("num_attention_heads").get<size_t>();
        d.kv_heads = t.at("num_key_value_heads").get<size_t>();
        d.head_dim = t.value("head_dim", d.dim / d.heads);
        d.eps = t.value("rms_norm_eps", 1e-6f);
        d.theta = t.value("rope_theta", 1e6);
        max_positions_ = t.value("max_position_embeddings", 32768);
        proj1_ = cpu_decoder::make_linear(pool_, g, {{"audio_encoder_proj.linear1.weight", d.dim}}, D_, true, "audio_encoder_proj.linear1.bias");
        proj2_ = cpu_decoder::make_linear(pool_, g, {{"audio_encoder_proj.linear2.weight", d.dim}}, d.dim, true, "audio_encoder_proj.linear2.bias");
        audio_token_ = cfg.at("audio_in_token_idx").get<int32_t>();
        const json gen = json::parse(model_text(g, "generation_config.json"));
        if (gen.contains("eos_token_id")) {
            if (gen.at("eos_token_id").is_array())
                for (const auto& e : gen.at("eos_token_id")) eos_.insert(e.get<int32_t>());
            else eos_.insert(gen.at("eos_token_id").get<int32_t>());
        }
        const std::string tj = model_text(g, "tokenizer.json");
        tok_ = make_tokenizer(tj);
        if (const int32_t e = tok_.id("<|im_end|>"); e >= 0) eos_.insert(e);
        const json tokens = json::parse(tj);
        for (const auto& at : tokens.at("added_tokens"))
            if (at.value("special", false)) {
                special_.insert(at.at("id").get<int32_t>());
                markers_.push_back(at.at("content").get<std::string>());
            }
        if (tok_.id("<|AUDIO|>") != audio_token_ || eos_.empty()) throw std::runtime_error("higgs stt: the tokenizer does not have the model's audio token");
        lm_ = cpu_decoder::load_qwen3(pool_, g, d, "layers.", "norm.weight", "embed_tokens.weight", "audio_decoder_proj.text_lm_head.weight", true, true);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        info_.model = "higgs";
        info_.max_tokens = static_cast<int>(kMaxTokens);
        info_.sample_rate = 16000;
        info_.window_seconds = 30;
        // the model takes no language: it is trained on English, and writes what it hears of other languages
        info_.flags = kDetect | kPrompt;
        info_.default_language = "";
        if (const char* dump = std::getenv("STRIXFLOW_ASR_DUMP")) dump_ = dump;
        // the language model's token steps on the NPU where the library has a program of its shape (npu_lm_set.hpp);
        // the prompt stays on the CPU. Not in low memory mode: the NPU holds a second copy of the layers' weights.
        if (!options.cpu && !options.low_memory) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, true, info_.model);
        if (timing())
            std::fprintf(stderr, "  timing higgs: loaded in %.2f s (encoder %zu layers at %zu, LM %zu layers at %zu, %.2f GB of LM weights)\n", since_h(t0),
                         layers, D_, d.layers, d.dim, lm_.bytes() / 1e9);
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return false; }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        std::string instruction = request.prompt;
        while (!instruction.empty() && is_space(instruction.back())) instruction.pop_back();
        while (!instruction.empty() && is_space(instruction.front())) instruction.erase(instruction.begin());
        for (const std::string& m : markers_)
            if (!m.empty() && instruction.find(m) != std::string::npos) throw std::invalid_argument("the prompt holds the model's marker '" + m + "'");
        if (instruction.empty()) instruction = "Transcribe the speech. Output only the spoken words in lowercase with no punctuation.";
        Result result;
        if (audio.empty()) return result;
        std::vector<std::pair<size_t, size_t>> pieces = plan(audio);
        pad_last_piece<size_t>(pieces, 1600);
        const size_t chunks = pieces.size();
        for (size_t c = 0; c < chunks; ++c) {
            const auto check = [&]() {
                if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks))) throw Cancelled();
            };
            check();
            const size_t a = pieces[c].first, b = pieces[c].second;
            const std::vector<float> clip(audio.begin() + static_cast<std::ptrdiff_t>(a), audio.begin() + static_cast<std::ptrdiff_t>(b));
            const size_t max_tokens = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens) : kMaxTokens;
            const std::string text = transcribe_piece(clip, instruction, max_tokens, result, c, check);
            if (!text.empty()) result.text += (result.text.empty() ? "" : " ") + text;
            result.segments.push_back({text, static_cast<double>(a) / 16000, static_cast<double>(b) / 16000});
            ++result.windows;
        }
        return result;
    }

private:
    static constexpr size_t kMaxTokens = 1024;
    static constexpr double kSinglePassSeconds = 30.0;
    static constexpr size_t kPrefillRows = 1024;
    static constexpr size_t kCheckTokens = 8;

    std::vector<std::pair<size_t, size_t>> plan(const std::vector<float>& audio) const {
        double seconds = kSinglePassSeconds;
        if (const char* s = std::getenv("STRIXFLOW_HIGGS_SECONDS"); s && std::atof(s) >= 4.0) seconds = std::min(1200.0, std::atof(s));
        if (fixed_chunks_wanted("STRIXFLOW_HIGGS_CHUNKS")) return fixed_chunks<size_t>(audio.size(), static_cast<size_t>(seconds * 16000));
        if (static_cast<double>(audio.size()) <= seconds * 16000) return {{0, audio.size()}};
        return pause_pieces(audio, seconds);
    }

    // y = x W^T + b over rows of fp32 x (stride `stride`)
    void lin(const cpu_decoder::DLinear& L, const float* x, size_t rows, float* y, size_t ldy, size_t stride = 0) {
        const size_t in = L.in, ldx = in + 32;
        if (stride == 0) stride = in;
        xb_.resize(std::max(xb_.size(), rows * ldx));
        pool_.run(rows, [&](size_t r) { cpu_text::bf16_row(isa_, x + r * stride, nullptr, 1.f, xb_.data() + r * ldx, in); });
        cpu_decoder::gemm(pool_, isa_, rows, {{xb_.data(), ldx, &L, y, ldy, false}});
    }

    // The audio rows [*rows][text width] of a piece; check: called every few layers (it throws to cancel)
    std::vector<float> encode(const std::vector<float>& pcm, size_t* rows, const std::function<void()>& check) {
        // the chunks' features, time-major [C][Tm][mels], zero frames after a short chunk's
        const size_t C = (pcm.size() + chunk_samples_ - 1) / chunk_samples_, M = mels_;
        std::vector<std::vector<float>> mel(C);
        std::vector<size_t> frames(C);
        pool_.run(C, [&](size_t c) {
            const size_t a = c * chunk_samples_, b = std::min(pcm.size(), a + chunk_samples_);
            std::vector<float> chunk(pcm.begin() + static_cast<std::ptrdiff_t>(a), pcm.begin() + static_cast<std::ptrdiff_t>(b));
            if (chunk.size() < 400) chunk.resize(400, 0.f);
            mel[c] = audio::whisper_log_mel(chunk, M, &frames[c]);
        });
        size_t Tm = *std::max_element(frames.begin(), frames.end());
        Tm = (Tm + 15) / 16 * 16;
        const size_t Tc = (Tm - 1) / 2 + 1, R = C * Tc, D = D_;
        if (Tc > positions_ || Tc < 2) throw std::runtime_error("higgs stt: a chunk is outside the encoder's positions");
        // the convolution stem
        avector<float> h1(C * Tm * D), x(R * D);
        {
            const size_t ld1 = 3 * M + 32, ld2 = 3 * D + 32;
            xb_.resize(std::max(xb_.size(), std::max(C * Tm * ld1, R * ld2)));
            pool_.run(C * Tm, [&](size_t i) {
                const size_t c = i / Tm, f = i % Tm;
                float row[3 * 256];
                for (size_t k = 0; k < 3; ++k) {
                    const ptrdiff_t src = static_cast<ptrdiff_t>(f + k) - 1;
                    const bool in = src >= 0 && src < static_cast<ptrdiff_t>(frames[c]);
                    for (size_t m = 0; m < M; ++m) row[k * M + m] = in ? mel[c][m * frames[c] + static_cast<size_t>(src)] : 0.f;
                }
                cpu_text::bf16_row(isa_, row, nullptr, 1.f, xb_.data() + i * ld1, 3 * M);
            });
            cpu_decoder::gemm(pool_, isa_, C * Tm, {{xb_.data(), ld1, &conv1_, h1.data(), D, false}});
            pool_.run(C * Tm, [&](size_t i) {
                float* v = h1.data() + i * D;
                for (size_t e = 0; e < D; ++e) v[e] = gelu_erf_h(v[e]);
            });
            std::vector<float> zero(D, 0.f);
            pool_.run(R, [&](size_t i) {
                const size_t c = i / Tc, r = i % Tc;
                for (size_t k = 0; k < 3; ++k) {
                    const ptrdiff_t src = static_cast<ptrdiff_t>(2 * r + k) - 1;
                    const float* row = src >= 0 && src < static_cast<ptrdiff_t>(Tm) ? h1.data() + (c * Tm + static_cast<size_t>(src)) * D : zero.data();
                    cpu_text::bf16_row(isa_, row, nullptr, 1.f, xb_.data() + i * ld2 + k * D, D);
                }
            });
            cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ld2, &conv2_, x.data(), D, false}});
            pool_.run(R, [&](size_t i) {
                float* v = x.data() + i * D;
                const float* p = pos_.data() + (i % Tc) * D;
                for (size_t e = 0; e < D; ++e) v[e] = gelu_erf_h(v[e]) + p[e];
            });
        }
        // the layers: attention within a chunk, over its valid keys
        const size_t hd = D / H_, ldx = std::max(D, F_) + 32;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        avector<float> qkv(R * 3 * D), core(R * D), ff(R * F_), nrm(R * D);
        xb_.resize(std::max(xb_.size(), R * ldx));
        const auto norm_into = [&](const std::vector<float>& w, const std::vector<float>& b) {
            pool_.run(R, [&](size_t i) {
                layer_norm(x.data() + i * D, nrm.data() + i * D, D, w.data(), b.data(), 1e-5f);
                cpu_text::bf16_row(isa_, nrm.data() + i * D, nullptr, 1.f, xb_.data() + i * ldx, D);
            });
        };
        for (const ELayer& L : enc_) {
            if ((&L - enc_.data()) % 4 == 3) check();
            norm_into(L.ln1w, L.ln1b);
            cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.qkv, qkv.data(), 3 * D, false}});
            pool_.run(C * H_, [&](size_t job) {
                const size_t c = job / H_, h = job % H_, N = (frames[c] - 1) / 2 + 1;
                // the valid keys transposed [head_dim][N]: a query's scores are one pass over them
                std::vector<float> kt(hd * N), sc(N), acc(hd);
                for (size_t j = 0; j < N; ++j) {
                    const float* k = qkv.data() + (c * Tc + j) * 3 * D + D + h * hd;
                    for (size_t e = 0; e < hd; ++e) kt[e * N + j] = k[e];
                }
                float* scp = sc.data();
                float* accp = acc.data();
                for (size_t i = 0; i < Tc; ++i) {
                    const float* q = qkv.data() + (c * Tc + i) * 3 * D + h * hd;
                    for (size_t j = 0; j < N; ++j) scp[j] = 0.f;
                    for (size_t e = 0; e < hd; ++e) {
                        const float qe = q[e] * scale;
                        const float* kr = kt.data() + e * N;
                        for (size_t j = 0; j < N; ++j) scp[j] += qe * kr[j];
                    }
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t j = 0; j < N; ++j) mx = std::max(mx, scp[j]);
                    double z = 0;
                    for (size_t j = 0; j < N; ++j) scp[j] = std::exp(scp[j] - mx), z += scp[j];
                    for (size_t e = 0; e < hd; ++e) accp[e] = 0.f;
                    for (size_t j = 0; j < N; ++j) {
                        const float w = scp[j];
                        const float* v = qkv.data() + (c * Tc + j) * 3 * D + 2 * D + h * hd;
                        for (size_t e = 0; e < hd; ++e) accp[e] += w * v[e];
                    }
                    const float inv = static_cast<float>(1.0 / z);
                    float* o = core.data() + (c * Tc + i) * D + h * hd;
                    for (size_t e = 0; e < hd; ++e) o[e] = accp[e] * inv;
                }
            });
            pool_.run(R, [&](size_t i) { cpu_text::bf16_row(isa_, core.data() + i * D, nullptr, 1.f, xb_.data() + i * ldx, D); });
            cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.o, x.data(), D, true}});
            norm_into(L.ln2w, L.ln2b);
            cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.fc1, ff.data(), F_, false}});
            pool_.run(R, [&](size_t i) {
                float* r = ff.data() + i * F_;
                for (size_t e = 0; e < F_; ++e) r[e] = gelu_erf_h(r[e]);
                cpu_text::bf16_row(isa_, r, nullptr, 1.f, xb_.data() + i * ldx, F_);
            });
            cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.fc2, x.data(), D, true}});
        }
        // the projector: the mean of two rows, LayerNorm, the depthwise convolution (kernel 3, stride 2, a zero row each side)
        const size_t Tp = (Tc - 2) / 2 + 1, To = (Tp - 1) / 2 + 1, Dm = lm_.d.dim;
        avector<float> pooled(C * Tp * D), dw(C * To * D), y(C * To * Dm), z(C * To * Dm);
        pool_.run(C * Tp, [&](size_t i) {
            const size_t c = i / Tp, r = i % Tp;
            const float* a = x.data() + (c * Tc + 2 * r) * D;
            float* o = pooled.data() + i * D;
            for (size_t e = 0; e < D; ++e) o[e] = (a[e] + a[D + e]) / 2.f;
            layer_norm(o, o, D, lnw_.data(), lnb_.data(), 1e-5f);
        });
        pool_.run(C * To, [&](size_t i) {
            const size_t c = i / To, r = i % To;
            float* o = dw.data() + i * D;
            for (size_t e = 0; e < D; ++e) o[e] = temporal_b_[e];
            for (size_t k = 0; k < 3; ++k) {
                const ptrdiff_t src = static_cast<ptrdiff_t>(2 * r + k) - 1;
                if (src < 0 || src >= static_cast<ptrdiff_t>(Tp)) continue;
                const float* in = pooled.data() + (c * Tp + static_cast<size_t>(src)) * D;
                for (size_t e = 0; e < D; ++e) o[e] += temporal_[e * 3 + k] * in[e];
            }
        });
        lin(proj1_, dw.data(), C * To, y.data(), Dm);
        pool_.run(C * To, [&](size_t i) {
            float* r = y.data() + i * Dm;
            for (size_t e = 0; e < Dm; ++e) r[e] = std::max(r[e], 0.f);
        });
        lin(proj2_, y.data(), C * To, z.data(), Dm);
        // a chunk's rows: those of its own frames
        std::vector<float> out;
        size_t n = 0;
        for (size_t c = 0; c < C; ++c) {
            const size_t conv = (frames[c] - 1) / 2 + 1, tower = conv >= 2 ? (conv - 2) / 2 + 1 : 0, valid = tower >= 1 ? (tower - 1) / 2 + 1 : 0;
            out.insert(out.end(), z.data() + c * To * Dm, z.data() + (c * To + std::min(valid, To)) * Dm);
            n += std::min(valid, To);
        }
        *rows = n;
        return out;
    }

    std::string transcribe_piece(const std::vector<float>& pcm, const std::string& instruction, size_t max_tokens, Result& result, size_t index,
                                 const std::function<void()>& check) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t audio_rows = 0;
        const std::vector<float> emb = encode(pcm, &audio_rows, check);
        result.encode_seconds += since_h(t0);
        if (audio_rows == 0) return "";
        if (timing()) std::fprintf(stderr, "  timing higgs: %.2f s -> %zu rows: encoder %.3f s\n", pcm.size() / 16000.0, audio_rows, since_h(t0));
        check();
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids;
        std::vector<size_t> audio_at;
        for (const int32_t id : tok_.encode("<|im_start|>user\n" + instruction + "<|audio_bos|><|AUDIO|><|audio_eos|><|im_end|>\n<|im_start|>assistant\n")) {
            if (id == audio_token_) {
                for (size_t i = 0; i < audio_rows; ++i) {
                    audio_at.push_back(ids.size());
                    ids.push_back(id);
                }
            } else {
                ids.push_back(id);
            }
        }
        if (audio_at.size() != audio_rows) throw std::runtime_error("higgs stt: the prompt does not have one audio marker");
        const size_t P = ids.size(), Dm = lm_.d.dim, V = lm_.d.vocab;
        if (P + max_tokens > max_positions_) throw std::runtime_error("higgs stt: the prompt and its tokens are over the model's positions");
        std::vector<float> x(P * Dm);
        decoder_->embed(ids.data(), P, x.data());
        for (size_t i = 0; i < audio_rows; ++i) std::memcpy(x.data() + audio_at[i] * Dm, emb.data() + i * Dm, Dm * 4);
        cpu_decoder::KvCache cache(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + max_tokens + 1);
        std::vector<float> logits(lm_.head.out);
        for (size_t p = 0; p < P; p += kPrefillRows) {
            if (p > 0) check();
            const size_t n = std::min(kPrefillRows, P - p);
            decoder_->forward(cache, x.data() + p * Dm, n, p + n == P ? logits.data() : nullptr);
        }
        const double prefill_s = since_h(t1);
        if (!dump_.empty()) {
            dump(index, "_enc.f32", emb.data(), emb.size() * 4);
            dump(index, "_ids.i32", ids.data(), ids.size() * 4);
            dump(index, "_logits0.f32", logits.data(), V * 4);
        }
        std::vector<int32_t> out;
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        for (size_t step = 0; step < max_tokens; ++step) {
            if (step % kCheckTokens == kCheckTokens - 1) check();
            const int32_t tok = cpu_decoder::argmax(logits.data(), V);
            if (eos_.count(tok)) break;
            out.push_back(tok);
            if (step + 1 == max_tokens) break;
            decoder_->embed(&tok, 1, x.data());
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        result.decode_seconds += since_h(t1);
        if (!dump_.empty()) dump(index, "_out.i32", out.data(), out.size() * 4);
        if (timing())
            std::fprintf(stderr, "  timing higgs: prompt of %zu rows (%zu audio) prefilled in %.3f s, %zu tokens in %.3f s (%.1f ms a token)\n", P, audio_rows,
                         prefill_s, out.size(), since_h(t1) - prefill_s, out.empty() ? 0.0 : 1000.0 * (since_h(t1) - prefill_s) / out.size());
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing higgs: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        // the control tokens are dropped but <think> and </think>, which the text rules read
        std::vector<int32_t> kept;
        for (const int32_t id : out)
            if (!special_.count(id)) kept.push_back(id);
        return kept.empty() ? std::string() : post_process(tok_.decode(kept));
    }

    void dump(size_t index, const char* name, const void* p, size_t bytes) const {
        const std::string path = (std::filesystem::u8path(dump_) / ("higgs_c" + std::to_string(index) + name)).string();
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(p, 1, bytes, f);
            std::fclose(f);
        }
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Tokenizer tok_;
    Info info_;
    size_t D_ = 0, H_ = 0, F_ = 0, mels_ = 128, positions_ = 1500, chunk_samples_ = 64000, max_positions_ = 32768;
    int32_t audio_token_ = 0;
    std::set<int32_t> eos_, special_;
    std::vector<std::string> markers_;
    cpu_decoder::DLinear conv1_, conv2_, proj1_, proj2_;
    std::vector<float> pos_, lnw_, lnb_, temporal_, temporal_b_;
    std::vector<ELayer> enc_;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the token steps' model on the NPU (null: they run on the CPU)
    avector<uint16_t> xb_;
    std::string dump_;
};

}  // namespace

std::unique_ptr<Engine> make_higgs_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore>, const flm_rt::device*,
                                          const MakeTokenizer& make_tokenizer, const Options& options) {
    return std::make_unique<Higgs>(std::move(g), make_tokenizer, options);
}

}  // namespace open_diffusion::asr

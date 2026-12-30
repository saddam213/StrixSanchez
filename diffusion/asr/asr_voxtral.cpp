// Mistral Voxtral Mini 4B Realtime (audio.cpp's voxtral_realtime) from its GGUF: a causal audio encoder and a language
// model that reads one audio row and writes one token every 80 ms.
//
//   front end   the clip with 32 tokens of silence before it (a token is 1280 samples), padded to a whole token and 17
//               tokens of silence after it; Whisper's log-mel of 128 bins (400-point periodic Hann, hop 160, centred,
//               the last frame dropped) floored at the model's global_log_mel_max less 8, (x + 4) / 4
//   encoder     two causal convolutions (kernel 3, zeros before: stride 1 then stride 2, GELU after each), 32 layers at
//               1280 (RMSNorm, attention of 32 heads of 64 with rotate-half RoPE over the last 750 rows, q / v / o
//               biases, SwiGLU with a bias on its last Linear), RMSNorm; four rows side by side through two Linears
//               with a GELU between: 12.5 rows a second at the language model's width. The layers are cpu_decoder's
//               (Qwen2's layer with a sliding window), run in blocks of rows with the keys and values of the last 749
//               rows kept between two blocks
//   decoding    <s> and 38 [STREAMING_PAD] are the prompt; every row of the language model is a token's embedding
//               plus the audio row at its position, and the token it writes is the next row's. 26 layers at 3072
//               (cpu_decoder.hpp, Q8_0 weights kept 8-bit, a window of 8192 rows), each MLP's input scaled by
//               1 + ada(t) of the delay's time embedding (6 tokens: constant, folded into the norm's weight at load).
//               Greedy, as many steps as the audio has rows, or to </s>; the pad and word-boundary tokens are dropped
//   long audio  one pass over the whole clip (the model is made for streams): the encoder's and the language model's
//               windows slide, memory does not grow with the length past them
//   times       none: the model writes no times. A text token's row follows its word's end by 0.1 to 0.5 s (measured
//               against Whisper's and Parakeet's word times), too loose to offer as word times
//
// The language model's token steps and its head run on the NPU where the library has a program of its shape
// (npu_lm_set.hpp, README "Token steps on the NPU"), up to its window of 8192 rows (11 minutes of audio; the CPU goes on
// from there) and not in low memory mode. The rest runs on the CPU: the encoder is not Whisper's (causal, RoPE, RMSNorm,
// attention of 2048), so no kernel set serves it.
#include "asr.hpp"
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
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

using cpu_text::avector;

double since_v(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

std::string base64_decode(const std::string& s) {
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (const char ch : s) {
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '+') v = 62;
        else if (ch == '/') v = 63;
        else continue;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

float gelu_erf(float v) {
    return 0.5f * v * (1.f + std::erf(v * 0.70710678118654752f));
}

class Voxtral final : public Engine {
public:
    Voxtral(std::shared_ptr<const gguf::File> gp, const Options& options)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const json cfg = json::parse(model_text(g, "config.json"));
        const json& a = cfg.at("audio_config");
        const json& t = cfg.at("text_config");
        const json fe = json::parse(model_text(g, "processor_config.json")).at("feature_extractor");
        mels_ = a.at("num_mel_bins").get<size_t>();
        down_ = cfg.at("downsample_factor").get<size_t>();
        delay_ = cfg.at("default_num_delay_tokens").get<size_t>();
        floor_ = fe.value("global_log_mel_max", 1.5f) - 8.f;
        if (fe.value("n_fft", 400) != 400 || fe.value("hop_length", 160) != 160 || fe.value("sampling_rate", 16000) != 16000 ||
            cfg.value("audio_length_per_tok", 8) != 8 || down_ != 4 || mels_ % 2 != 0)
            throw std::runtime_error("voxtral: an unsupported front end");
        // the encoder
        cpu_decoder::Dims e;
        e.layers = a.at("num_hidden_layers").get<size_t>();
        e.dim = a.at("hidden_size").get<size_t>();
        e.ffn = a.at("intermediate_size").get<size_t>();
        e.heads = a.at("num_attention_heads").get<size_t>();
        e.kv_heads = a.value("num_key_value_heads", e.heads);
        e.head_dim = a.at("head_dim").get<size_t>();
        e.eps = a.value("rms_norm_eps", 1e-5f);
        e.theta = a.at("rope_parameters").value("rope_theta", 1e6);
        e.window = a.value("sliding_window", 750);
        if (e.window < 2) throw std::runtime_error("voxtral: an unsupported encoder window");
        const size_t D = e.dim;
        {
            // the convolutions as Linears over rows of 3 frames: W[o][k in + c] = w[o][c][k]
            const auto conv = [&](const std::string& n, size_t in) {
                const std::vector<float> w = g.floats(n + ".weight", D * in * 3);
                std::vector<float> f(D * 3 * in);
                for (size_t o = 0; o < D; ++o)
                    for (size_t c = 0; c < in; ++c)
                        for (size_t k = 0; k < 3; ++k) f[o * 3 * in + k * in + c] = w[(o * in + c) * 3 + k];
                return cpu_decoder::make_linear(pool_, f, D, 3 * in, g.floats(n + ".bias", D));
            };
            conv1_ = conv("audio_tower.embedder.conv1", mels_);
            conv2_ = conv("audio_tower.embedder.conv2", D);
        }
        enc_.d = e;
        enc_.layers.resize(e.layers);
        const size_t qd = e.qd(), kvd = e.kvd();
        for (size_t l = 0; l < e.layers; ++l) {
            const std::string p = "audio_tower.layers." + std::to_string(l) + ".";
            cpu_decoder::Layer& L = enc_.layers[l];
            L.in_norm = g.floats(p + "self_attn_layer_norm.weight", D);
            L.post_norm = g.floats(p + "final_layer_norm.weight", D);
            L.qkv = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.q_proj.weight", qd}, {p + "self_attn.k_proj.weight", kvd}, {p + "self_attn.v_proj.weight", kvd}}, D, true);
            std::vector<float> b = g.floats(p + "self_attn.q_proj.bias", qd);
            b.resize(qd + kvd, 0.f);
            const std::vector<float> vb = g.floats(p + "self_attn.v_proj.bias", kvd);
            b.insert(b.end(), vb.begin(), vb.end());
            L.qkv.bias = std::move(b);
            L.qkv.fix();
            L.o = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.o_proj.weight", D}}, qd, true, p + "self_attn.o_proj.bias");
            L.gate_up = cpu_decoder::make_linear(pool_, g, {{p + "mlp.gate_proj.weight", e.ffn}, {p + "mlp.up_proj.weight", e.ffn}}, D, true);
            L.down = cpu_decoder::make_linear(pool_, g, {{p + "mlp.down_proj.weight", D}}, e.ffn, true, p + "mlp.down_proj.bias");
        }
        enc_norm_ = g.floats("audio_tower.norm.weight", D);
        // the language model
        cpu_decoder::Dims d;
        d.layers = t.at("num_hidden_layers").get<size_t>();
        d.dim = t.at("hidden_size").get<size_t>();
        d.ffn = t.at("intermediate_size").get<size_t>();
        d.heads = t.at("num_attention_heads").get<size_t>();
        d.kv_heads = t.at("num_key_value_heads").get<size_t>();
        d.head_dim = t.at("head_dim").get<size_t>();
        d.eps = t.value("rms_norm_eps", 1e-5f);
        d.theta = t.at("rope_parameters").value("rope_theta", 1e6);
        d.window = t.value("sliding_window", 8192);
        if (const char* s = std::getenv("STRIXFLOW_VOXTRAL_WINDOW")) d.window = static_cast<size_t>(std::max(64, std::atoi(s)));    // a test
        bos_ = t.value("bos_token_id", 1);
        eos_ = t.value("eos_token_id", 2);
        proj1_ = cpu_decoder::make_linear(pool_, g, {{"multi_modal_projector.linear_1.weight", d.dim}}, D * down_, true);
        proj2_ = cpu_decoder::make_linear(pool_, g, {{"multi_modal_projector.linear_2.weight", d.dim}}, d.dim, true);
        const std::string lp = "language_model.model.";
        lm_ = cpu_decoder::load_qwen3(pool_, g, d, lp + "layers.", lp + "norm.weight", lp + "embed_tokens.weight", "", true, false);
        {
            // ada_rms_norm: the MLP's input times 1 + linear2(GELU(linear1(t))), t the delay's time embedding (cos in
            // the first half, sin in the second): a constant per layer, folded into the norm's weight
            const size_t Dm = d.dim, half = Dm / 2;
            std::vector<float> tc(Dm);
            for (size_t i = 0; i < half; ++i) {
                const double inv = std::exp(-std::log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
                const double v = static_cast<double>(delay_) * inv;
                tc[i] = static_cast<float>(std::cos(v));
                tc[i + half] = static_cast<float>(std::sin(v));
            }
            for (size_t l = 0; l < d.layers; ++l) {
                const std::string p = lp + "layers." + std::to_string(l) + ".ada_rms_norm.";
                const size_t r = static_cast<size_t>(g.tensor(p + "linear1.weight").shape.at(0));
                const std::vector<float> w1 = g.floats(p + "linear1.weight", r * Dm), w2 = g.floats(p + "linear2.weight", Dm * r);
                std::vector<float> h(r);
                for (size_t j = 0; j < r; ++j) {
                    double s = 0;
                    for (size_t i = 0; i < Dm; ++i) s += static_cast<double>(w1[j * Dm + i]) * tc[i];
                    h[j] = gelu_erf(static_cast<float>(s));
                }
                for (size_t i = 0; i < Dm; ++i) {
                    double s = 0;
                    for (size_t j = 0; j < r; ++j) s += static_cast<double>(w2[i * r + j]) * h[j];
                    lm_.layers[l].post_norm[i] *= 1.f + static_cast<float>(s);
                }
            }
        }
        encoder_ = std::make_unique<cpu_decoder::Decoder>(enc_, pool_);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        // Tekken: a token's id is its rank plus the count of special tokens, its text the bytes
        {
            const json tk = json::parse(model_text(g, "tekken.json"));
            const size_t vocab = tk.at("config").at("default_vocab_size").get<size_t>();
            const size_t specials = tk.at("config").at("default_num_special_tokens").get<size_t>();
            if (vocab != lm_.d.vocab || specials == 0 || specials >= vocab) throw std::runtime_error("voxtral: the tokenizer is not the model's");
            specials_ = specials;
            pieces_.resize(vocab);
            const json& v = tk.at("vocab");
            if (v.size() < vocab - specials) throw std::runtime_error("voxtral: the tokenizer's vocabulary is short");
            for (size_t r = 0; r < vocab - specials; ++r) pieces_[r + specials] = base64_decode(v[r].at("token_bytes").get<std::string>());
            int32_t pad = -1, s = -1;
            for (const auto& sp : tk.at("special_tokens")) {
                const std::string str = sp.at("token_str").get<std::string>();
                if (str == "[STREAMING_PAD]") pad = sp.at("rank").get<int32_t>();
                if (str == "<s>") s = sp.at("rank").get<int32_t>();
            }
            if (pad < 0 || s != bos_) throw std::runtime_error("voxtral: the tokenizer has no streaming pad token");
            pad_ = pad;
        }
        info_.model = "voxtral";
        info_.sample_rate = 16000;
        info_.window_seconds = 0;
        info_.flags = kDetect;
        info_.default_language = "";
        if (const char* dump = std::getenv("STRIXFLOW_ASR_DUMP")) dump_ = dump;
        // the language model's token steps on the NPU where the library has a program of its shape (npu_lm_set.hpp); the
        // prompt stays on the CPU. Not in low memory mode: the NPU holds a second copy of the layers' weights.
        if (!options.cpu && !options.low_memory) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, true, info_.model);
        if (timing())
            std::fprintf(stderr, "  timing voxtral: loaded in %.2f s (encoder %zu layers at %zu, LM %zu layers at %zu, %.2f GB of weights)\n", since_v(t0),
                         e.layers, D, d.layers, d.dim, (lm_.bytes() + enc_.bytes() + conv2_.bytes() + proj1_.bytes() + proj2_.bytes()) / 1e9);
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return false; }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        Result result;
        if (audio.empty()) return result;
        const auto check = [&]() {
            if (progress && !progress("window", 0, 1)) throw Cancelled();
        };
        check();
        const auto t0 = std::chrono::steady_clock::now();
        // the padded clip and its features [T][mels]
        constexpr size_t unit = 1280, left = 32;
        const size_t n = audio.size(), right = (unit - n % unit) % unit + (delay_ + 1 + 10) * unit;
        std::vector<float> padded(left * unit + n + right, 0.f);
        std::copy(audio.begin(), audio.end(), padded.begin() + static_cast<std::ptrdiff_t>(left * unit));
        size_t T = 0;
        const std::vector<float> mel = log_mel(padded, &T);
        const size_t E = T / 2, N = E / down_, P = left + delay_ + 1;
        if (T % 8 != 0 || N <= P) throw std::runtime_error("voxtral: the clip's frames are not whole tokens");
        const double mel_s = since_v(t0);
        // the encoder, in blocks of rows
        const size_t D = enc_.d.dim, Dm = lm_.d.dim;
        std::vector<float> emb(N * Dm);
        {
            const size_t W = enc_.d.window;
            cpu_decoder::KvCache cache(enc_.d.layers, enc_.d.kv_heads, enc_.d.head_dim, W - 1 + kBlockRows);
            avector<float> h1, x(kBlockRows * D), y(kBlockRows / down_ * Dm), z(kBlockRows / down_ * Dm);
            avector<uint16_t> xb;
            for (size_t r0 = 0; r0 < E; r0 += kBlockRows) {
                if (r0 > 0) check();
                const size_t R = std::min(kBlockRows, E - r0);
                stem(mel, T, r0, R, h1, xb, x.data());
                if (!dump_.empty() && r0 == 0) dump("_stem.f32", x.data(), R * D * 4);
                encoder_->forward(cache, x.data(), R, nullptr);
                if (cache.len > W - 1) cache.drop_front(cache.len - (W - 1));
                // the final norm, four rows side by side, the projector
                const size_t M = R / down_, in = D * down_, ldx = in + 32;
                xb.resize(std::max(xb.size(), M * ldx));
                pool_.run(R, [&](size_t r) {
                    cpu_text::bf16_row(isa_, x.data() + r * D, enc_norm_.data(), cpu_text::rms_scale(x.data() + r * D, D, enc_.d.eps),
                                       xb.data() + (r / down_) * ldx + (r % down_) * D, D);
                });
                cpu_decoder::gemm(pool_, isa_, M, {{xb.data(), ldx, &proj1_, y.data(), Dm, false}});
                pool_.run(M, [&](size_t m) {
                    float* v = y.data() + m * Dm;
                    for (size_t i = 0; i < Dm; ++i) v[i] = gelu_erf(v[i]);
                    cpu_text::bf16_row(isa_, v, nullptr, 1.f, xb.data() + m * ldx, Dm);
                });
                cpu_decoder::gemm(pool_, isa_, M, {{xb.data(), ldx, &proj2_, z.data(), Dm, false}});
                std::memcpy(emb.data() + (r0 / down_) * Dm, z.data(), M * Dm * 4);
            }
        }
        result.encode_seconds = since_v(t0);
        if (!dump_.empty()) {
            dump("_mel.f32", mel.data(), mel.size() * 4);
            dump("_enc.f32", emb.data(), emb.size() * 4);
        }
        if (timing())
            std::fprintf(stderr, "  timing voxtral: %zu frames -> %zu audio rows: features %.3f s, encoder %.3f s\n", T, N, mel_s, result.encode_seconds - mel_s);
        check();
        // the language model: the prompt's rows, then a row a step
        const auto t1 = std::chrono::steady_clock::now();
        const size_t V = lm_.d.vocab, W = lm_.d.window, steps = N - P;
        const size_t max_text = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens) : std::numeric_limits<size_t>::max();
        std::vector<int32_t> ids(P, pad_);
        ids[0] = bos_;
        std::vector<float> x(P * Dm);
        decoder_->embed(ids.data(), P, x.data());
        for (size_t i = 0; i < P * Dm; ++i) x[i] += emb[i];
        cpu_decoder::KvCache cache(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, std::min(N + 1, W + kSlack));
        std::vector<float> logits(lm_.head.out);
        decoder_->forward(cache, x.data(), P, logits.data());
        const double prefill_s = since_v(t1);
        if (!dump_.empty()) dump("_logits0.f32", logits.data(), V * 4);
        std::vector<int32_t> out;
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        size_t text_tokens = 0;
        for (size_t step = 0; step < steps; ++step) {
            if (step % kCheckTokens == kCheckTokens - 1) check();
            const int32_t tok = cpu_decoder::argmax(logits.data(), V);
            if (tok == eos_) break;
            out.push_back(tok);
            if (static_cast<size_t>(tok) >= specials_ && !pieces_[static_cast<size_t>(tok)].empty() && ++text_tokens >= max_text) break;
            if (step + 1 == steps) break;
            decoder_->embed(&tok, 1, x.data());
            const float* arow = emb.data() + (P + step) * Dm;
            for (size_t i = 0; i < Dm; ++i) x[i] += arow[i];
            // the window slides: the rows no later step sees are dropped once the slack is used up
            if (cache.len >= W + kSlack - 1) cache.drop_front(cache.len - (W - 1));
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        result.decode_seconds = since_v(t1);
        if (!dump_.empty()) dump("_out.i32", out.data(), out.size() * 4);
        if (timing())
            std::fprintf(stderr, "  timing voxtral: prompt of %zu rows prefilled in %.3f s, %zu steps (%zu text tokens) in %.3f s (%.1f ms a step)\n", P,
                         prefill_s, out.size(), text_tokens, since_v(t1) - prefill_s, out.empty() ? 0.0 : 1000.0 * (since_v(t1) - prefill_s) / out.size());
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing voxtral: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        // the text: the pieces of the tokens that are not special
        const double total = static_cast<double>(n) / 16000.0;
        std::string text;
        for (const int32_t id : out)
            if (static_cast<size_t>(id) >= specials_) text += pieces_[static_cast<size_t>(id)];
        size_t b = 0, e = text.size();
        while (b < e && (text[b] == ' ' || text[b] == '\n' || text[b] == '\t' || text[b] == '\r')) ++b;
        while (e > b && (text[e - 1] == ' ' || text[e - 1] == '\n' || text[e - 1] == '\t' || text[e - 1] == '\r')) --e;
        result.text = text.substr(b, e - b);
        result.segments.push_back({result.text, 0.0, total});
        result.windows = 1;
        return result;
    }

private:
    static constexpr size_t kBlockRows = 500;     // encoder rows a block (10 s; a multiple of the downsample factor)
    static constexpr size_t kSlack = 2048;        // rows the language model's cache holds past its window
    static constexpr size_t kCheckTokens = 8;

    // Whisper's log-mel, time-major [frames][mels], with the model's fixed floor
    std::vector<float> log_mel(const std::vector<float>& x, size_t* frames) {
        constexpr size_t n_fft = 400, hop = 160, bins = n_fft / 2 + 1;
        if (dft_cos_.empty()) {
            dft_cos_.resize(bins * n_fft);
            dft_sin_.resize(bins * n_fft);
            for (size_t k = 0; k < bins; ++k)
                for (size_t i = 0; i < n_fft; ++i) {
                    const double ang = -2.0 * audio::kPi * static_cast<double>(k * i % n_fft) / static_cast<double>(n_fft);
                    const double w = 0.5 - 0.5 * std::cos(2.0 * audio::kPi * static_cast<double>(i) / static_cast<double>(n_fft));
                    dft_cos_[k * n_fft + i] = std::cos(ang) * w;
                    dft_sin_[k * n_fft + i] = std::sin(ang) * w;
                }
            filters_ = audio::mel_filters(16000, n_fft, mels_);
        }
        const size_t pad = n_fft / 2, n = x.size(), M = mels_;
        std::vector<double> padded(n + 2 * pad);
        for (size_t i = 0; i < padded.size(); ++i) {
            ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
            if (s < 0) s = -s;
            if (s >= static_cast<ptrdiff_t>(n)) s = 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
            padded[i] = x[static_cast<size_t>(s)];
        }
        const size_t F = 1 + (padded.size() - n_fft) / hop, T = F - 1;
        std::vector<float> out(T * M);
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
            for (size_t m = 0; m < M; ++m) {
                double s = 0;
                const float* fb = filters_.data() + m * bins;
                for (size_t k = 0; k < bins; ++k) s += static_cast<double>(fb[k]) * p[k];
                const float v = std::log10(std::max(static_cast<float>(s), 1e-10f));
                out[f * M + m] = (std::max(v, floor_) + 4.f) / 4.f;
            }
        });
        *frames = T;
        return out;
    }

    // Encoder rows [r0, r0 + R) of the convolution stem into x [R][D]: row r of the second convolution reads rows
    // 2r - 1 .. 2r + 1 of the first, whose row f reads frames f - 2 .. f (zeros before the clip)
    void stem(const std::vector<float>& mel, size_t T, size_t r0, size_t R, avector<float>& h1, avector<uint16_t>& xb, float* x) {
        const size_t D = enc_.d.dim, M = mels_;
        // the first convolution's rows f0 .. f0 + F1 - 1 (f0 = 2 r0 - 1; a row before the clip is zero)
        const ptrdiff_t f0 = 2 * static_cast<ptrdiff_t>(r0) - 1;
        const size_t F1 = 2 * R + 1, ld1 = 3 * M + 32, ld2 = 3 * D + 32;
        h1.resize(F1 * D);
        xb.resize(std::max(xb.size(), std::max(F1 * ld1, R * ld2)));
        std::vector<float> zero(M, 0.f);
        pool_.run(F1, [&](size_t i) {
            const ptrdiff_t f = f0 + static_cast<ptrdiff_t>(i);
            for (size_t k = 0; k < 3; ++k) {
                const ptrdiff_t src = f - 2 + static_cast<ptrdiff_t>(k);
                const float* row = src >= 0 && src < static_cast<ptrdiff_t>(T) ? mel.data() + static_cast<size_t>(src) * M : zero.data();
                cpu_text::bf16_row(isa_, row, nullptr, 1.f, xb.data() + i * ld1 + k * M, M);
            }
        });
        cpu_decoder::gemm(pool_, isa_, F1, {{xb.data(), ld1, &conv1_, h1.data(), D, false}});
        pool_.run(F1, [&](size_t i) {
            float* v = h1.data() + i * D;
            if (f0 + static_cast<ptrdiff_t>(i) < 0) {
                std::fill(v, v + D, 0.f);         // the second convolution's zero padding
                return;
            }
            for (size_t c = 0; c < D; ++c) v[c] = gelu_erf(v[c]);
        });
        pool_.run(R, [&](size_t r) {
            for (size_t k = 0; k < 3; ++k) cpu_text::bf16_row(isa_, h1.data() + (2 * r + k) * D, nullptr, 1.f, xb.data() + r * ld2 + k * D, D);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb.data(), ld2, &conv2_, x, D, false}});
        pool_.run(R, [&](size_t r) {
            float* v = x + r * D;
            for (size_t c = 0; c < D; ++c) v[c] = gelu_erf(v[c]);
        });
    }

    void dump(const char* name, const void* p, size_t bytes) const {
        const std::string path = (std::filesystem::u8path(dump_) / (std::string("voxtral") + name)).string();
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(p, 1, bytes, f);
            std::fclose(f);
        }
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Info info_;
    size_t mels_ = 128, down_ = 4, delay_ = 6, specials_ = 0;
    float floor_ = -6.5f;
    int32_t bos_ = 1, eos_ = 2, pad_ = 32;
    cpu_decoder::DLinear conv1_, conv2_, proj1_, proj2_;
    cpu_decoder::Weights enc_, lm_;
    std::vector<float> enc_norm_;
    std::unique_ptr<cpu_decoder::Decoder> encoder_, decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the token steps' model on the NPU (null: they run on the CPU)
    std::vector<std::string> pieces_;
    std::vector<double> dft_cos_, dft_sin_;
    std::vector<float> filters_;
    std::string dump_;
};

}  // namespace

std::unique_ptr<Engine> make_voxtral_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore>, const flm_rt::device*,
                                            const MakeTokenizer&, const Options& options) {
    return std::make_unique<Voxtral>(std::move(g), options);
}

}  // namespace open_diffusion::asr

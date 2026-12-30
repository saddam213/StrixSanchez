// The two encoders of Qwen3 TTS's Base checkpoints (voice cloning), on the CPU in fp32 from audio.cpp's GGUF file, ports
// of audio.cpp's qwen3_audio_tokenizer_encoder.cpp and models/qwen3_tts/speaker_encoder.cpp (Apache-2.0):
//
//   SpeechEncoder   the Qwen3 speech tokenizer's (12 Hz) encoder, Mimi's: 24 kHz mono through a causal SEANet (a
//                   conv 1 -> 64 k7, then per stage an ELU residual unit (k3 to half the channels, k1 back) and ELU and
//                   a strided conv of kernel 2 s (s = 4, 5, 6, 8; 64 -> 128 -> 256 -> 512 -> 1024), ELU and a conv
//                   1024 -> 512 k3), every conv padded on the left by kernel - stride (zeros) and on the right to whole
//                   strides; 8 transformer layers at 512 (LayerNorm with bias, 8 heads of 64, RoPE on the whole head
//                   at theta 1e4, causal attention over the last `sliding_window` positions, GELU (erf) MLP of 2048,
//                   layer scales); the downsampling conv k4 s2 (no bias, the ends repeated); the semantic and acoustic
//                   input projections (k1, 512 -> 256) and the residual vector quantizers: the semantic codebook's
//                   nearest code, then 15 acoustic codebooks on the residual (Euclidean). 16 codes a frame at 12.5 Hz
//                   (1920 samples).
//   SpeakerEncoder  the ECAPA-TDNN x-vector: a log mel spectrogram (24 kHz, n_fft 1024, hop 256, a periodic Hann
//                   window, the waveform reflected by 384 at both ends and not centred, sqrt(|X|^2 + 1e-9), librosa's
//                   Slaney mel bank of 128 bins to 12 kHz, ln of at least 1e-5); a TDNN 128 -> 512 k5; three SE-Res2Net
//                   blocks (dilation 2, 3, 4: a k1 TDNN, eight 64-channel parts each a k3 TDNN of itself plus the
//                   previous part's output but the first, a k1 TDNN, squeeze-excitation, the input added); the three
//                   blocks' outputs through a k1 TDNN (1536); attentive statistics pooling; a k1 conv to the talker's
//                   width. Every TDNN conv reflects its input by its padding and is followed by ReLU.
//
// Both run on oobleck.hpp's fp32 GEMM (higgs_codec.hpp's packing); the codes are nearest neighbours, so the GEMMs stay
// fp32.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "audio_frontend.hpp"
#include "gguf.hpp"
#include "higgs_codec.hpp"

namespace open_diffusion::qwen3_speech {

namespace enc_detail {

using higgs::ConvW;
using cpu_text::avector;
using cpu_text::Pool;
namespace ops = oobleck::ops;

inline size_t threads_of() { return std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency())); }

// A conv [out][cin][k] of a GGUF as one Linear over k contiguous time-major rows (in = k cin, input index j cin + c)
inline ConvW conv_rows(const gguf::File& g, const std::string& name, size_t out, size_t cin, size_t k, bool bias) {
    const std::vector<float> w = g.floats(name + ".weight", out * cin * k);
    std::vector<float> b;
    if (bias) b = g.floats(name + ".bias", out);
    return higgs::pack_conv(out, k * cin, 1, [&](size_t o, size_t i, size_t) { return w[(o * cin + i % cin) * k + i / cin]; },
                            bias ? &b : nullptr);
}

// y [rows][w.n] = x rows (stride ldx) through w
inline void linear(Pool& pool, ops::Isa isa, const ConvW& w, const float* x, size_t ldx, size_t rows, float* y, size_t ldy,
                   bool add = false) {
    ops::Conv c{};
    c.x = x;
    c.ldx = ldx;
    c.off[0] = 0;
    c.taps = 1;
    c.cin = w.in;
    c.w32 = w.w.data();
    c.bias = w.b.empty() ? nullptr : w.b.data();
    c.n = w.n;
    c.rows = rows;
    c.y = y;
    c.ystep = ldy;
    c.add = add;
    ops::run(pool, isa, {c});
}

inline float elu(float x) { return x > 0.f ? x : std::expm1(x); }

}  // namespace enc_detail

class SpeechEncoder {
public:
    static constexpr size_t kHop = 1920, kDim = 256, kBook = 2048, kGroups = 16;

    // g: the GGUF; c: speech_tokenizer/config.json's "encoder_config"
    SpeechEncoder(const gguf::File& g, const nlohmann::json& c) : pool_(enc_detail::threads_of()), isa_(oobleck::ops::best_isa()) {
        using enc_detail::conv_rows;
        H_ = c.value("hidden_size", size_t{512});
        heads_ = c.value("num_attention_heads", size_t{8});
        hd_ = c.value("head_dim", H_ / heads_);
        ffn_ = c.value("intermediate_size", size_t{2048});
        layers_ = c.value("num_hidden_layers", size_t{8});
        window_ = c.value("sliding_window", size_t{250});
        theta_ = c.value("rope_theta", 10000.f);
        eps_ = c.value("norm_eps", 1e-5f);
        const std::vector<size_t> ratios = c.value("upsampling_ratios", std::vector<size_t>{8, 6, 5, 4});
        if (H_ != 512 || heads_ * hd_ != H_ || c.value("num_filters", 64) != 64 || ratios.size() != 4 ||
            c.value("num_residual_layers", 1) != 1 || c.value("kernel_size", 7) != 7 || c.value("last_kernel_size", 3) != 3 ||
            c.value("codebook_dim", size_t{256}) != kDim || c.value("codebook_size", size_t{2048}) != kBook || !c.value("use_causal_conv", true))
            throw std::runtime_error("qwen3 tts: the speech tokenizer's encoder is not the one this library runs");
        const std::string P = "speech_tokenizer_weights/encoder.";
        // the SEANet: layers 0 (conv), 1 (unit), 3 (conv), 4 (unit), 6, 7, 9, 10, 12 (conv), 14 (the last conv)
        size_t ch = 64;
        stages_.push_back({conv_rows(g, P + "encoder.layers.0.conv", 64, 1, 7, true), 7, 1, 1, 64});
        for (size_t i = 0; i < 4; ++i) {
            const size_t s = ratios[3 - i];                           // the encoder's strides: the decoder's reversed
            const size_t li = 1 + 3 * i;
            Unit u;
            u.ch = ch;
            u.c1 = conv_rows(g, P + "encoder.layers." + std::to_string(li) + ".block.1.conv", ch / 2, ch, 3, true);
            u.c2 = conv_rows(g, P + "encoder.layers." + std::to_string(li) + ".block.3.conv", ch, ch / 2, 1, true);
            units_.push_back(std::move(u));
            stages_.push_back({conv_rows(g, P + "encoder.layers." + std::to_string(li + 2) + ".conv", 2 * ch, ch, 2 * s, true), 2 * s, s, ch,
                               2 * ch});
            ch *= 2;
        }
        stages_.push_back({conv_rows(g, P + "encoder.layers.14.conv", H_, ch, 3, true), 3, 1, ch, H_});
        for (size_t l = 0; l < layers_; ++l) {
            const std::string p = P + "encoder_transformer.layers." + std::to_string(l) + ".";
            Layer L;
            L.qkv = higgs::pack_conv(3 * H_, H_, 1, [&, q = g.floats(p + "self_attn.q_proj.weight", H_ * H_), k = g.floats(p + "self_attn.k_proj.weight", H_ * H_),
                                                     v = g.floats(p + "self_attn.v_proj.weight", H_ * H_)](size_t o, size_t i, size_t) {
                return o < H_ ? q[o * H_ + i] : o < 2 * H_ ? k[(o - H_) * H_ + i] : v[(o - 2 * H_) * H_ + i];
            }, nullptr);
            L.o = conv_rows(g, p + "self_attn.o_proj", H_, H_, 1, false);
            L.fc1 = conv_rows(g, p + "mlp.fc1", ffn_, H_, 1, false);
            L.fc2 = conv_rows(g, p + "mlp.fc2", H_, ffn_, 1, false);
            L.ln1_w = g.floats(p + "input_layernorm.weight", H_);
            L.ln1_b = g.floats(p + "input_layernorm.bias", H_);
            L.ln2_w = g.floats(p + "post_attention_layernorm.weight", H_);
            L.ln2_b = g.floats(p + "post_attention_layernorm.bias", H_);
            L.ls1 = g.floats(p + "self_attn_layer_scale.scale", H_);
            L.ls2 = g.floats(p + "mlp_layer_scale.scale", H_);
            layers_w_.push_back(std::move(L));
        }
        down_ = {conv_rows(g, P + "downsample.conv", H_, H_, 4, false), 4, 2, H_, H_};
        sem_ = conv_rows(g, P + "quantizer.semantic_residual_vector_quantizer.input_proj", kDim, H_, 1, false);
        ac_ = conv_rows(g, P + "quantizer.acoustic_residual_vector_quantizer.input_proj", kDim, H_, 1, false);
        // codebooks: embed_sum / max(cluster_usage, 1e-5)
        const auto book = [&](const std::string& n) {
            const std::vector<float> u = g.floats(n + "cluster_usage", kBook), s = g.floats(n + "embed_sum", kBook * kDim);
            std::vector<float> e(kBook * kDim);
            for (size_t k = 0; k < kBook; ++k)
                for (size_t d = 0; d < kDim; ++d) e[k * kDim + d] = s[k * kDim + d] / std::max(u[k], 1.0e-5f);
            return e;
        };
        books_.push_back(book(P + "quantizer.semantic_residual_vector_quantizer.layers.0.codebook."));
        for (size_t q = 0; q + 1 < kGroups; ++q)
            books_.push_back(book(P + "quantizer.acoustic_residual_vector_quantizer.layers." + std::to_string(q) + ".codebook."));
    }

    // 24 kHz mono -> codes [frames][16], frames = ceil(samples / 1920). latents (optional): the two projections
    // [frames][2][256] (semantic, acoustic) for the checks.
    std::vector<int32_t> encode(const std::vector<float>& audio, size_t* frames, std::vector<float>* latents = nullptr) {
        using namespace enc_detail;
        if (audio.empty()) throw std::invalid_argument("qwen3 tts: the reference audio is empty");
        size_t L = audio.size(), C = 1;
        std::vector<float> x(audio);
        x = conv(stages_[0], x, L, false);
        C = 64;
        for (size_t i = 0; i < 4; ++i) {
            // the residual unit: x + conv2(elu(conv1(elu(x))))
            const Unit& u = units_[i];
            std::vector<float> e(x.size());
            for (size_t j = 0; j < x.size(); ++j) e[j] = elu(x[j]);
            size_t l2 = L;
            std::vector<float> h = conv({u.c1, 3, 1, C, C / 2}, e, l2, false);
            for (float& v : h) v = elu(v);
            h = conv({u.c2, 1, 1, C / 2, C}, h, l2, false);
            for (size_t j = 0; j < x.size(); ++j) x[j] += h[j];
            for (float& v : x) v = elu(v);
            x = conv(stages_[1 + i], x, L, false);
            C *= 2;
        }
        for (float& v : x) v = elu(v);
        x = conv(stages_[5], x, L, false);
        transformer(x, L);
        x = conv(down_, x, L, true);
        const size_t T = L;
        std::vector<float> s(T * sem_.n), a(T * ac_.n);
        linear(pool_, isa_, sem_, x.data(), H_, T, s.data(), sem_.n);
        linear(pool_, isa_, ac_, x.data(), H_, T, a.data(), ac_.n);
        if (latents) {
            latents->assign(T * 2 * kDim, 0.f);
            for (size_t t = 0; t < T; ++t) {
                std::copy_n(s.data() + t * sem_.n, kDim, latents->data() + t * 2 * kDim);
                std::copy_n(a.data() + t * ac_.n, kDim, latents->data() + t * 2 * kDim + kDim);
            }
        }
        // the quantizers
        std::vector<int32_t> codes(T * kGroups);
        pool_.run(T, [&](size_t t) {
            float r[kDim];
            std::copy_n(s.data() + t * sem_.n, kDim, r);
            codes[t * kGroups] = nearest(books_[0], r);
            std::copy_n(a.data() + t * ac_.n, kDim, r);
            for (size_t q = 1; q < kGroups; ++q) {
                const int32_t c = nearest(books_[q], r);
                codes[t * kGroups + q] = c;
                const float* e = books_[q].data() + static_cast<size_t>(c) * kDim;
                for (size_t d = 0; d < kDim; ++d) r[d] -= e[d];
            }
        });
        if (frames) *frames = T;
        return codes;
    }

private:
    struct Stage {
        enc_detail::ConvW w;
        size_t k = 1, s = 1, cin = 1, out = 1;
    };
    struct Unit {
        enc_detail::ConvW c1, c2;
        size_t ch = 0;
    };
    struct Layer {
        enc_detail::ConvW qkv, o, fc1, fc2;
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b, ls1, ls2;
    };

    // A causal conv over x [L][cin]: padded on the left by k - s (zeros, or the first row repeated) and on the right to
    // whole strides; L becomes the output's frames. -> [L'][out]
    std::vector<float> conv(const Stage& st, const std::vector<float>& x, size_t& L, bool replicate) {
        const size_t left = st.k - st.s, right = (st.s - L % st.s) % st.s, P = left + L + right, cin = st.cin;
        std::vector<float> p(P * cin, 0.f);
        std::copy(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(L * cin), p.begin() + static_cast<std::ptrdiff_t>(left * cin));
        if (replicate) {
            for (size_t t = 0; t < left; ++t) std::copy_n(x.data(), cin, p.data() + t * cin);
            for (size_t t = left + L; t < P; ++t) std::copy_n(x.data() + (L - 1) * cin, cin, p.data() + t * cin);
        }
        const size_t n = (P - st.k) / st.s + 1;
        std::vector<float> y(n * st.w.n);
        enc_detail::linear(pool_, isa_, st.w, p.data(), st.s * cin, n, y.data(), st.w.n);
        if (st.w.n != st.out) {
            std::vector<float> c(n * st.out);
            for (size_t t = 0; t < n; ++t) std::copy_n(y.data() + t * st.w.n, st.out, c.data() + t * st.out);
            y.swap(c);
        }
        L = n;
        return y;
    }

    void layer_norm(const float* x, float* y, size_t rows, const std::vector<float>& w, const std::vector<float>& b) {
        pool_.run(rows, [&](size_t r) {
            const float* v = x + r * H_;
            double m = 0, q = 0;
            for (size_t i = 0; i < H_; ++i) m += v[i];
            m /= static_cast<double>(H_);
            for (size_t i = 0; i < H_; ++i) q += (v[i] - m) * (v[i] - m);
            const float inv = static_cast<float>(1.0 / std::sqrt(q / static_cast<double>(H_) + eps_));
            for (size_t i = 0; i < H_; ++i) y[r * H_ + i] = static_cast<float>(v[i] - m) * inv * w[i] + b[i];
        });
    }

    void transformer(std::vector<float>& x, size_t T) {
        using namespace enc_detail;
        const size_t H = H_, hd = hd_, half = hd / 2;
        std::vector<float> n(T * H), qkv(T * 3 * H), o(T * H), f(T * ffn_), y(T * H);
        // RoPE (NeoX halves) at positions 0 ..
        std::vector<float> cs(T * half), sn(T * half);
        for (size_t t = 0; t < T; ++t)
            for (size_t i = 0; i < half; ++i) {
                const float inv = 1.0f / std::pow(theta_, static_cast<float>(2 * i) / static_cast<float>(hd));
                const float a = static_cast<float>(t) * inv;
                cs[t * half + i] = std::cos(a);
                sn[t * half + i] = std::sin(a);
            }
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        for (const Layer& Lw : layers_w_) {
            layer_norm(x.data(), n.data(), T, Lw.ln1_w, Lw.ln1_b);
            linear(pool_, isa_, Lw.qkv, n.data(), H, T, qkv.data(), 3 * H);
            pool_.run(T, [&](size_t t) {
                for (size_t part = 0; part < 2; ++part)
                    for (size_t h = 0; h < heads_; ++h) {
                        float* v = qkv.data() + t * 3 * H + part * H + h * hd;
                        for (size_t i = 0; i < half; ++i) {
                            const float a = v[i], b = v[i + half], c = cs[t * half + i], s = sn[t * half + i];
                            v[i] = a * c - b * s;
                            v[i + half] = b * c + a * s;
                        }
                    }
            });
            // causal attention over the last `window_` positions (keys t - window_ < j <= t)
            pool_.run(heads_ * T, [&](size_t job) {
                const size_t h = job / T, i = job % T, j0 = window_ && i + 1 > window_ ? i + 1 - window_ : 0;
                thread_local std::vector<float> sc;
                sc.resize(i + 1);
                const float* qi = qkv.data() + i * 3 * H + h * hd;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = j0; j <= i; ++j) {
                    const float* kj = qkv.data() + j * 3 * H + H + h * hd;
                    float d = 0.f;
                    for (size_t e = 0; e < hd; ++e) d += qi[e] * kj[e];
                    sc[j] = d * scale;
                    mx = std::max(mx, sc[j]);
                }
                double z = 0;
                for (size_t j = j0; j <= i; ++j) {
                    sc[j] = std::exp(sc[j] - mx);
                    z += sc[j];
                }
                float acc[128] = {};
                for (size_t j = j0; j <= i; ++j) {
                    const float* vj = qkv.data() + j * 3 * H + 2 * H + h * hd;
                    for (size_t e = 0; e < hd; ++e) acc[e] += sc[j] * vj[e];
                }
                const float inv = static_cast<float>(1.0 / z);
                for (size_t e = 0; e < hd; ++e) o[i * H + h * hd + e] = acc[e] * inv;
            });
            linear(pool_, isa_, Lw.o, o.data(), H, T, y.data(), H);
            for (size_t t = 0; t < T; ++t)
                for (size_t e = 0; e < H; ++e) x[t * H + e] += Lw.ls1[e] * y[t * H + e];
            layer_norm(x.data(), n.data(), T, Lw.ln2_w, Lw.ln2_b);
            linear(pool_, isa_, Lw.fc1, n.data(), H, T, f.data(), ffn_);
            pool_.run(T, [&](size_t t) {
                for (size_t e = 0; e < ffn_; ++e) f[t * ffn_ + e] = higgs::gelu_erf(f[t * ffn_ + e]);
            });
            linear(pool_, isa_, Lw.fc2, f.data(), ffn_, T, y.data(), H);
            for (size_t t = 0; t < T; ++t)
                for (size_t e = 0; e < H; ++e) x[t * H + e] += Lw.ls2[e] * y[t * H + e];
        }
    }

    static int32_t nearest(const std::vector<float>& book, const float* r) {
        int32_t best = 0;
        float bd = std::numeric_limits<float>::infinity();
        for (size_t k = 0; k < kBook; ++k) {
            const float* e = book.data() + k * kDim;
            float d = 0.f;
            for (size_t i = 0; i < kDim; ++i) {
                const float v = r[i] - e[i];
                d += v * v;
            }
            if (d < bd) {
                bd = d;
                best = static_cast<int32_t>(k);
            }
        }
        return best;
    }

    enc_detail::Pool pool_;
    oobleck::ops::Isa isa_;
    size_t H_ = 512, heads_ = 8, hd_ = 64, ffn_ = 2048, layers_ = 8, window_ = 250;
    float theta_ = 10000.f, eps_ = 1e-5f;
    std::vector<Stage> stages_;
    std::vector<Unit> units_;
    std::vector<Layer> layers_w_;
    Stage down_;
    enc_detail::ConvW sem_, ac_;
    std::vector<std::vector<float>> books_;
};

class SpeakerEncoder {
public:
    static constexpr size_t kMels = 128, kNfft = 1024, kHop = 256, kC = 512;
    static constexpr int kRate = 24000;

    SpeakerEncoder(const gguf::File& g, size_t dim) : pool_(enc_detail::threads_of()), isa_(oobleck::ops::best_isa()), dim_(dim) {
        const std::string P = "model_weights/speaker_encoder.";
        b0_ = tdnn(g, P + "blocks.0.conv", kC, kMels, 5, 1);
        for (size_t b = 1; b <= 3; ++b) {
            const std::string p = P + "blocks." + std::to_string(b) + ".";
            Block B;
            B.d = b + 1;
            B.t1 = tdnn(g, p + "tdnn1.conv", kC, kC, 1, 1);
            for (size_t i = 0; i < 7; ++i) B.res.push_back(tdnn(g, p + "res2net_block.blocks." + std::to_string(i) + ".conv", 64, 64, 3, B.d));
            B.t2 = tdnn(g, p + "tdnn2.conv", kC, kC, 1, 1);
            B.se1 = tdnn(g, p + "se_block.conv1", 128, kC, 1, 1);
            B.se2 = tdnn(g, p + "se_block.conv2", kC, 128, 1, 1);
            blocks_.push_back(std::move(B));
        }
        mfa_ = tdnn(g, P + "mfa.conv", 3 * kC, 3 * kC, 1, 1);
        asp_t_ = tdnn(g, P + "asp.tdnn.conv", 128, 9 * kC, 1, 1);
        asp_c_ = tdnn(g, P + "asp.conv", 3 * kC, 128, 1, 1);
        fc_ = tdnn(g, P + "fc", dim, 6 * kC, 1, 1);
        filters_ = audio::mel_filters(kRate, kNfft, kMels, 0.0, 12000.0);
    }

    // The log mel features [frames][128] of 24 kHz mono
    std::vector<float> mel(const std::vector<float>& x, size_t* frames) const {
        const size_t pad = (kNfft - kHop) / 2, n = x.size();
        if (n < 2) throw std::invalid_argument("qwen3 tts: the reference audio is too short");
        std::vector<double> p(n + 2 * pad);
        for (size_t i = 0; i < p.size(); ++i) {
            ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
            while (s < 0 || s >= static_cast<ptrdiff_t>(n)) s = s < 0 ? -s : 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
            p[i] = x[static_cast<size_t>(s)];
        }
        if (p.size() < kNfft) throw std::invalid_argument("qwen3 tts: the reference audio is too short");
        const size_t F = 1 + (p.size() - kNfft) / kHop, bins = kNfft / 2 + 1;
        std::vector<double> win(kNfft);
        for (size_t i = 0; i < kNfft; ++i) win[i] = 0.5 - 0.5 * std::cos(2.0 * audio::kPi * static_cast<double>(i) / static_cast<double>(kNfft));
        std::vector<float> out(F * kMels);
        const_cast<enc_detail::Pool&>(pool_).run(F, [&](size_t f) {
            std::vector<double> frame(kNfft), pw;
            for (size_t i = 0; i < kNfft; ++i) frame[i] = p[f * kHop + i] * win[i];
            audio::power_spectrum(frame, pw);
            std::vector<double> mag(bins);
            for (size_t k = 0; k < bins; ++k) mag[k] = std::sqrt(pw[k] + 1e-9);
            for (size_t m = 0; m < kMels; ++m) {
                double s = 0;
                for (size_t k = 0; k < bins; ++k) s += static_cast<double>(filters_[m * bins + k]) * mag[k];
                out[f * kMels + m] = static_cast<float>(std::log(std::max(s, 1e-5)));
            }
        });
        *frames = F;
        return out;
    }

    // The x-vector [dim] of 24 kHz mono
    std::vector<float> embed(const std::vector<float>& audio24) {
        size_t T = 0;
        const std::vector<float> m = mel(audio24, &T);
        std::vector<float> x = conv(b0_, m, T, kMels);                       // [T][512]
        std::vector<float> cat(T * 3 * kC);
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            x = block(blocks_[bi], x, T);
            for (size_t t = 0; t < T; ++t) std::copy_n(x.data() + t * kC, kC, cat.data() + t * 3 * kC + bi * kC);
        }
        std::vector<float> h = conv(mfa_, cat, T, 3 * kC);                    // [T][1536]
        // attentive statistics pooling
        const size_t C = 3 * kC;
        std::vector<double> mean(C, 0.0), sd(C, 0.0);
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < C; ++c) mean[c] += h[t * C + c];
        for (double& v : mean) v /= static_cast<double>(T);
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < C; ++c) sd[c] += (h[t * C + c] - mean[c]) * (h[t * C + c] - mean[c]);
        for (double& v : sd) v = std::sqrt(v / static_cast<double>(T) + 1e-12);
        std::vector<float> a(T * 3 * C);
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < C; ++c) {
                a[t * 3 * C + c] = h[t * C + c];
                a[t * 3 * C + C + c] = static_cast<float>(mean[c]);
                a[t * 3 * C + 2 * C + c] = static_cast<float>(sd[c]);
            }
        std::vector<float> at = conv(asp_t_, a, T, 3 * C);                    // [T][128], ReLU
        for (float& v : at) v = std::tanh(v);
        std::vector<float> w = conv(asp_c_, at, T, 128, false);                // [T][1536]
        for (size_t c = 0; c < C; ++c) {                                       // softmax over time
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t t = 0; t < T; ++t) mx = std::max(mx, w[t * C + c]);
            double z = 0;
            for (size_t t = 0; t < T; ++t) z += std::exp(static_cast<double>(w[t * C + c] - mx));
            for (size_t t = 0; t < T; ++t) w[t * C + c] = static_cast<float>(std::exp(static_cast<double>(w[t * C + c] - mx)) / z);
        }
        std::vector<float> pooled(2 * C);
        for (size_t c = 0; c < C; ++c) {
            double mu = 0, var = 0;
            for (size_t t = 0; t < T; ++t) mu += static_cast<double>(w[t * C + c]) * h[t * C + c];
            for (size_t t = 0; t < T; ++t) var += static_cast<double>(w[t * C + c]) * (h[t * C + c] - mu) * (h[t * C + c] - mu);
            pooled[c] = static_cast<float>(mu);
            pooled[C + c] = static_cast<float>(std::sqrt(var + 1e-12));
        }
        size_t one = 1;
        std::vector<float> e = conv(fc_, pooled, one, 2 * C, false);
        e.resize(dim_);
        return e;
    }

private:
    struct Tdnn {
        enc_detail::ConvW w;
        size_t k = 1, d = 1, cin = 0, out = 0;
    };
    struct Block {
        Tdnn t1, t2, se1, se2;
        std::vector<Tdnn> res;
        size_t d = 1;
    };

    Tdnn tdnn(const gguf::File& g, const std::string& name, size_t out, size_t cin, size_t k, size_t d) const {
        const std::vector<float> w = g.floats(name + ".weight", out * cin * k), b = g.floats(name + ".bias", out);
        Tdnn t;
        t.k = k;
        t.d = d;
        t.cin = cin;
        t.out = out;
        t.w = higgs::pack_conv(out, k * cin, 1, [&](size_t o, size_t i, size_t) { return w[(o * cin + i % cin) * k + i / cin]; }, &b);
        return t;
    }

    // A conv over x [T][cin] (row stride cin), reflected by d (k - 1) / 2 at both ends; ReLU unless relu is false.
    // -> [T][out]
    std::vector<float> conv(const Tdnn& c, const std::vector<float>& x, size_t& T, size_t cin, bool relu = true, size_t ldx = 0,
                            const float* src = nullptr) {
        ldx = ldx ? ldx : cin;
        src = src ? src : x.data();
        const size_t pad = c.d * (c.k - 1) / 2, K = c.k * cin;
        // the k taps of each output row gathered (dilation d)
        std::vector<float> cols(T * K);
        pool_.run(T, [&](size_t t) {
            for (size_t j = 0; j < c.k; ++j) {
                ptrdiff_t s = static_cast<ptrdiff_t>(t + j * c.d) - static_cast<ptrdiff_t>(pad);
                const ptrdiff_t n = static_cast<ptrdiff_t>(T);
                while (s < 0 || s >= n) s = s < 0 ? -s : 2 * (n - 1) - s;
                std::copy_n(src + static_cast<size_t>(s) * ldx, cin, cols.data() + t * K + j * cin);
            }
        });
        std::vector<float> y(T * c.w.n);
        enc_detail::linear(pool_, isa_, c.w, cols.data(), K, T, y.data(), c.w.n);
        std::vector<float> out(T * c.out);
        for (size_t t = 0; t < T; ++t)
            for (size_t o = 0; o < c.out; ++o) {
                const float v = y[t * c.w.n + o];
                out[t * c.out + o] = relu ? std::max(v, 0.f) : v;
            }
        return out;
    }

    std::vector<float> block(const Block& B, const std::vector<float>& in, size_t T) {
        std::vector<float> y = conv(B.t1, in, T, kC);
        // Res2Net: eight parts of 64
        std::vector<float> merged(T * kC), prev;
        for (size_t i = 0; i < 8; ++i) {
            std::vector<float> part(T * 64);
            for (size_t t = 0; t < T; ++t) std::copy_n(y.data() + t * kC + i * 64, 64, part.data() + t * 64);
            if (i >= 2)
                for (size_t j = 0; j < part.size(); ++j) part[j] += prev[j];
            std::vector<float> out = i == 0 ? part : conv(B.res[i - 1], part, T, 64);
            for (size_t t = 0; t < T; ++t) std::copy_n(out.data() + t * 64, 64, merged.data() + t * kC + i * 64);
            prev = std::move(out);
        }
        y = conv(B.t2, merged, T, kC);
        // squeeze-excitation: x sigmoid(conv2(relu(conv1(mean over time))))
        std::vector<float> m(kC, 0.f);
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < kC; ++c) m[c] += y[t * kC + c];
        for (float& v : m) v /= static_cast<float>(T);
        size_t one = 1;
        std::vector<float> s1 = conv(B.se1, m, one, kC);
        std::vector<float> s2 = conv(B.se2, s1, one, 128, false);
        for (float& v : s2) v = 1.f / (1.f + std::exp(-v));
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < kC; ++c) y[t * kC + c] = y[t * kC + c] * s2[c] + in[t * kC + c];
        return y;
    }

    enc_detail::Pool pool_;
    oobleck::ops::Isa isa_;
    size_t dim_ = 0;
    Tdnn b0_, mfa_, asp_t_, asp_c_, fc_;
    std::vector<Block> blocks_;
    std::vector<float> filters_;
};

}  // namespace open_diffusion::qwen3_speech

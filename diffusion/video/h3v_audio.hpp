// MiniMax-H3-Video's sound on the CPU: the DiT's audio rows (32 latent values each at 40 a second, the left channel's
// rows then the right's) to stereo 32 kHz audio (kernels/utilities/dit-chain/export_h3_audio.py writes the weights and
// the bundle's "vae_audio" entry; the sizes below are that entry's).
//
//   The network (diffusers models/autoencoders/autoencoder_kl_minimax_h3_audio.py, AutoencoderKLMiniMaxH3Audio.decode
//     after the pipeline's denormalization, modular_pipelines/minimax_h3/decoders.py): the latents x latents_std +
//     latents_mean, dec_in_proj (1x1, 32 -> 2048), then BigVGAN: conv_pre (kernel 7, 2048 -> 1024), per upsampling
//     rate s a ConvTranspose1d (kernel K, stride s, padding (K - s) / 2: s output samples an input sample) that halves
//     the channels, and three AMP blocks in parallel whose outputs are averaged (kernels 3, 7, 11; each three pairs
//     x += conv(act(conv_d(act(x)))) with dilations 1, 3, 5, the second conv of dilation 1); then an activation,
//     conv_post (kernel 7, 8 -> 1, no bias) and a clamp to [-1, 1]. The rates 5, 5, 2, 2, 2, 2, 2 take 40 Hz to 32 kHz
//     (800 samples a latent) and the channels 1024 to 8. Every activation is alias-free SnakeBeta: x2 up (a transposed
//     depthwise conv of the 12-tap Kaiser-sinc filter f, times 2, the input's ends replicated), x + sin(a x)^2 / b per
//     channel (a = exp(alpha), 1 / b = 1 / (exp(beta) + 1e-9), which the export stores), x2 down (f again, stride 2,
//     the ends replicated). The VAE is mono: the pipeline decodes the two channels as two batch items and interleaves
//     them; nothing is normalized after the clamp.
//   Here the up / snake / down is one pass per row: sample 2n of the upsampled signal is 2 sum_j f[2j + 1] x[n + 2 - j],
//     sample 2n + 1 is 2 sum_j f[2j] x[n + 3 - j] (j < 6, indices clamped to the signal: the replicate padding), and
//     output n is sum_k f[k] s[2n + k - 5] over the snaked samples (clamped the same way).
//
// The activations are time-major, [rows, channels]. A conv of 64 or more outputs is oobleck.hpp's GEMM over the rows
// with the fp32 weights read as they are ("conv64"; a transposed conv a GEMM per output phase of two taps, q and q -
// 1); one of fewer outputs (the last three stages' 32, 16 and 8 channels) a direct loop over its rows ("kio"). A clip
// is decoded whole: its widest stage is 6400 floats a latent (25 x 256 channels), five such buffers, 128 KB a latent
// (26 MB for a 5 s clip), beside the weights (260 MB, read at load in one unbuffered read). A decode runs on the
// machine's hardware threads (set_threads), started for the call and joined before it returns.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "model_files.hpp"
#include "oobleck.hpp"

namespace open_diffusion::h3v {

namespace audio_ops {

using oobleck::ops::avector;
using oobleck::ops::Isa;
using oobleck::ops::Pool;

constexpr size_t TAPS = 12;                                                   // the alias-free filter's

// Rows [n0, n1) of the alias-free SnakeBeta of x [L][C] into d [L][C] (see the header); s: scratch of (2 (n1 - n0) +
// TAPS) C floats; sa, sb: the snake's a and 1 / b per channel; f: the filter.
inline void act_scalar(const float* x, size_t L, size_t C, const float* f, const float* sa, const float* sb, float* d,
                       size_t n0, size_t n1, float* s) {
    const int64_t last = static_cast<int64_t>(L) - 1, mlast = 2 * last + 1;
    const int64_t m_lo = std::max<int64_t>(0, 2 * static_cast<int64_t>(n0) - 5);
    const int64_t m_hi = std::min<int64_t>(mlast, 2 * static_cast<int64_t>(n1) + 4);
    for (int64_t m = m_lo; m <= m_hi; ++m) {
        const int64_t n = m / 2, odd = m & 1;
        float* o = s + (m - m_lo) * static_cast<int64_t>(C);
        for (size_t c = 0; c < C; ++c) {
            float acc = 0.f;
            for (int64_t j = 0; j < 6; ++j) {
                const int64_t i = std::clamp<int64_t>(n + 2 + odd - j, 0, last);
                acc = std::fma(f[2 * j + 1 - odd], x[i * static_cast<int64_t>(C) + static_cast<int64_t>(c)], acc);
            }
            const float u = 2.f * acc;
            const float q = std::sin(sa[c] * u);
            o[c] = u + sb[c] * (q * q);
        }
    }
    for (size_t n = n0; n < n1; ++n)
        for (size_t c = 0; c < C; ++c) {
            float acc = 0.f;
            for (int64_t k = 0; k < static_cast<int64_t>(TAPS); ++k) {
                const int64_t m = std::clamp<int64_t>(2 * static_cast<int64_t>(n) + k - 5, 0, mlast);
                acc = std::fma(f[k], s[(m - m_lo) * static_cast<int64_t>(C) + static_cast<int64_t>(c)], acc);
            }
            d[n * C + c] = acc;
        }
}

#if CPU_TEXT_X86
OOBLECK_AVX512 inline void act_avx512(const float* x, size_t L, size_t C, const float* f, const float* sa,
                                      const float* sb, float* d, size_t n0, size_t n1, float* s) {
    const int64_t last = static_cast<int64_t>(L) - 1, mlast = 2 * last + 1, Ci = static_cast<int64_t>(C);
    const int64_t m_lo = std::max<int64_t>(0, 2 * static_cast<int64_t>(n0) - 5);
    const int64_t m_hi = std::min<int64_t>(mlast, 2 * static_cast<int64_t>(n1) + 4);
    for (int64_t m = m_lo; m <= m_hi; ++m) {
        const int64_t n = m / 2, odd = m & 1;
        const float* src[6];
        __m512 fj[6];
        for (int64_t j = 0; j < 6; ++j) {
            src[j] = x + std::clamp<int64_t>(n + 2 + odd - j, 0, last) * Ci;
            fj[j] = _mm512_set1_ps(f[2 * j + 1 - odd]);
        }
        float* o = s + (m - m_lo) * Ci;
        for (size_t c = 0; c < C; c += 16) {
            __m512 acc = _mm512_mul_ps(fj[0], _mm512_loadu_ps(src[0] + c));
            for (int j = 1; j < 6; ++j) acc = _mm512_fmadd_ps(fj[j], _mm512_loadu_ps(src[j] + c), acc);
            const __m512 u = _mm512_add_ps(acc, acc);
            const __m512 q = oobleck::ops::sin2_avx512(_mm512_mul_ps(_mm512_loadu_ps(sa + c), u));
            _mm512_storeu_ps(o + c, _mm512_add_ps(u, _mm512_mul_ps(_mm512_loadu_ps(sb + c), q)));
        }
    }
    __m512 fk[TAPS];
    for (size_t k = 0; k < TAPS; ++k) fk[k] = _mm512_set1_ps(f[k]);
    for (size_t n = n0; n < n1; ++n) {
        const float* src[TAPS];
        for (int64_t k = 0; k < static_cast<int64_t>(TAPS); ++k)
            src[k] = s + (std::clamp<int64_t>(2 * static_cast<int64_t>(n) + k - 5, 0, mlast) - m_lo) * Ci;
        for (size_t c = 0; c < C; c += 16) {
            __m512 acc = _mm512_mul_ps(fk[0], _mm512_loadu_ps(src[0] + c));
            for (size_t k = 1; k < TAPS; ++k) acc = _mm512_fmadd_ps(fk[k], _mm512_loadu_ps(src[k] + c), acc);
            _mm512_storeu_ps(d + n * C + c, acc);
        }
    }
}

CPU_TEXT_AVX2 inline void act_avx2(const float* x, size_t L, size_t C, const float* f, const float* sa,
                                   const float* sb, float* d, size_t n0, size_t n1, float* s) {
    const int64_t last = static_cast<int64_t>(L) - 1, mlast = 2 * last + 1, Ci = static_cast<int64_t>(C);
    const int64_t m_lo = std::max<int64_t>(0, 2 * static_cast<int64_t>(n0) - 5);
    const int64_t m_hi = std::min<int64_t>(mlast, 2 * static_cast<int64_t>(n1) + 4);
    for (int64_t m = m_lo; m <= m_hi; ++m) {
        const int64_t n = m / 2, odd = m & 1;
        const float* src[6];
        __m256 fj[6];
        for (int64_t j = 0; j < 6; ++j) {
            src[j] = x + std::clamp<int64_t>(n + 2 + odd - j, 0, last) * Ci;
            fj[j] = _mm256_set1_ps(f[2 * j + 1 - odd]);
        }
        float* o = s + (m - m_lo) * Ci;
        for (size_t c = 0; c < C; c += 8) {
            __m256 acc = _mm256_mul_ps(fj[0], _mm256_loadu_ps(src[0] + c));
            for (int j = 1; j < 6; ++j) acc = _mm256_fmadd_ps(fj[j], _mm256_loadu_ps(src[j] + c), acc);
            const __m256 u = _mm256_add_ps(acc, acc);
            const __m256 q = oobleck::ops::sin2_avx2(_mm256_mul_ps(_mm256_loadu_ps(sa + c), u));
            _mm256_storeu_ps(o + c, _mm256_add_ps(u, _mm256_mul_ps(_mm256_loadu_ps(sb + c), q)));
        }
    }
    __m256 fk[TAPS];
    for (size_t k = 0; k < TAPS; ++k) fk[k] = _mm256_set1_ps(f[k]);
    for (size_t n = n0; n < n1; ++n) {
        const float* src[TAPS];
        for (int64_t k = 0; k < static_cast<int64_t>(TAPS); ++k)
            src[k] = s + (std::clamp<int64_t>(2 * static_cast<int64_t>(n) + k - 5, 0, mlast) - m_lo) * Ci;
        for (size_t c = 0; c < C; c += 8) {
            __m256 acc = _mm256_mul_ps(fk[0], _mm256_loadu_ps(src[0] + c));
            for (size_t k = 1; k < TAPS; ++k) acc = _mm256_fmadd_ps(fk[k], _mm256_loadu_ps(src[k] + c), acc);
            _mm256_storeu_ps(d + n * C + c, acc);
        }
    }
}
#endif

// The alias-free SnakeBeta of x [L][C] into d [L][C] (d not x), on the pool in blocks of rows.
inline void activation(Pool& pool, Isa isa, const float* x, size_t L, size_t C, const float* f, const float* snake,
                       float* d) {
    const float* sa = snake;
    const float* sb = snake + C;
    const size_t want = 4 * pool.size();
    const size_t nb = std::max<size_t>(1, std::min((L + want - 1) / want, std::max<size_t>(8, 65536 / C)));
    const size_t blocks = (L + nb - 1) / nb;
    pool.run(blocks, [&](size_t b) {
        thread_local oobleck::ops::avector<float> s;
        const size_t n0 = b * nb, n1 = std::min(L, n0 + nb);
        if (s.size() < (2 * nb + TAPS) * C) s.resize((2 * nb + TAPS) * C);
#if CPU_TEXT_X86
        if (isa == Isa::avx512 && C % 16 == 0) return act_avx512(x, L, C, f, sa, sb, d, n0, n1, s.data());
        if (isa != Isa::scalar && C % 8 == 0) return act_avx2(x, L, C, f, sa, sb, d, n0, n1, s.data());
#endif
        act_scalar(x, L, C, f, sa, sb, d, n0, n1, s.data());
    });
}

// A conv of fewer than 64 outputs: out row m (y + m ystep) = sum_j sum_c x[(m + off[j]) ldx + c] w[j][c][o] + bias,
// plus y's row with add; w "kio" ([taps][cin][cout]).
struct Small {
    const float* x;
    size_t ldx;
    ptrdiff_t off[16];
    size_t taps, cin;
    const float* w;
    const float* bias;
    size_t n, rows;
    float* y;
    size_t ystep;
    bool add;
};

inline void small_scalar(const Small& c, size_t m0, size_t m1) {
    float acc[64];
    for (size_t m = m0; m < m1; ++m) {
        std::fill(acc, acc + c.n, 0.f);
        for (size_t j = 0; j < c.taps; ++j) {
            const float* xr = c.x + (static_cast<ptrdiff_t>(m) + c.off[j]) * static_cast<ptrdiff_t>(c.ldx);
            const float* wj = c.w + j * c.cin * c.n;
            for (size_t ci = 0; ci < c.cin; ++ci)
                for (size_t o = 0; o < c.n; ++o) acc[o] = std::fma(xr[ci], wj[ci * c.n + o], acc[o]);
        }
        float* y = c.y + m * c.ystep;
        for (size_t o = 0; o < c.n; ++o) {
            float t = acc[o] + (c.bias ? c.bias[o] : 0.f);
            if (c.add) t = y[o] + t;
            y[o] = t;
        }
    }
}

#if CPU_TEXT_X86
// cout a multiple of 8 up to 32: a row's outputs in up to 4 AVX2 registers.
CPU_TEXT_AVX2 inline void small_avx2(const Small& c, size_t m0, size_t m1) {
    const size_t nv = c.n / 8;
    for (size_t m = m0; m < m1; ++m) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t j = 0; j < c.taps; ++j) {
            const float* xr = c.x + (static_cast<ptrdiff_t>(m) + c.off[j]) * static_cast<ptrdiff_t>(c.ldx);
            const float* w = c.w + j * c.cin * c.n;
            for (size_t ci = 0; ci < c.cin; ++ci, w += c.n) {
                const __m256 xv = _mm256_broadcast_ss(xr + ci);
                a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w), a0);
                if (nv > 1) a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w + 8), a1);
                if (nv > 2) a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w + 16), a2);
                if (nv > 3) a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w + 24), a3);
            }
        }
        float* y = c.y + m * c.ystep;
        const __m256 acc[4] = {a0, a1, a2, a3};
        for (size_t v = 0; v < nv; ++v) {
            __m256 t = acc[v];
            if (c.bias) t = _mm256_add_ps(t, _mm256_loadu_ps(c.bias + 8 * v));
            if (c.add) t = _mm256_add_ps(_mm256_loadu_ps(y + 8 * v), t);
            _mm256_storeu_ps(y + 8 * v, t);
        }
    }
}
#endif

inline void small(Pool& pool, Isa isa, const std::vector<Small>& batch) {
    struct Job {
        size_t conv, m0, m1;
    };
    std::vector<Job> jobs;
    for (size_t i = 0; i < batch.size(); ++i) {
        const size_t rows = batch[i].rows, mb = std::max<size_t>(64, (rows + 4 * pool.size() - 1) / (4 * pool.size()));
        for (size_t m = 0; m < rows; m += mb) jobs.push_back({i, m, std::min(rows, m + mb)});
    }
    pool.run(jobs.size(), [&](size_t j) {
        const Small& c = batch[jobs[j].conv];
#if CPU_TEXT_X86
        if (isa != Isa::scalar && c.n % 8 == 0 && c.n <= 32) return small_avx2(c, jobs[j].m0, jobs[j].m1);
#endif
        small_scalar(c, jobs[j].m0, jobs[j].m1);
    });
}

}  // namespace audio_ops

class AudioDecoder {
public:
    // Reads entry["file"] through entry (bundle.json's "vae_audio" entry, "kind" "bigvgan"): the weights, 260 MB, in
    // one read.
    AudioDecoder(const ModelFiles& files, const nlohmann::json& entry);

    // The sound of `latents` audio latents a channel from the DiT's audio rows: rows [audio_channels() x latents][ld],
    // the first latent_channels() values of a row its normalized latent, the left channel's rows first: latents x hop()
    // samples a channel, interleaved ([samples, channels]), float32 in [-1, 1] at sample_rate(). With stage_ms, the
    // milliseconds of the input convs, then of each stage's transposed conv and AMP blocks, then of the output (both
    // channels summed).
    std::vector<float> decode(const float* rows, size_t latents, size_t ld, std::vector<double>* stage_ms = nullptr) const;

    size_t sample_rate() const { return sample_rate_; }
    size_t hop() const { return hop_; }
    size_t latent_channels() const { return latent_; }
    size_t audio_channels() const { return audio_; }

    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(audio_ops::Isa isa);
    audio_ops::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

private:
    struct ConvW {
        const float* w = nullptr;                                             // "conv64" or "kio"
        const float* b = nullptr;
        size_t in = 0, out = 0, k = 1;
    };
    struct Pair {
        const float* act1 = nullptr;                                          // snake [2][channels]
        ConvW conv1;
        size_t dilation = 1;
        const float* act2 = nullptr;
        ConvW conv2;
    };
    struct Stage {
        size_t rate = 1, kernel = 1, pad = 0, in = 0, out = 0;
        const float* up = nullptr;                                            // "convt64" or "convtkio", per phase
        const float* up_b = nullptr;
        std::vector<std::vector<Pair>> amps;                                  // per AMP block, its pairs
    };

    void decode_channel(audio_ops::Pool& pool, const float* rows, size_t latents, size_t ld, float* out,
                        size_t out_step, std::vector<double>* stage_ms) const;
    // A conv of w over x's rows [0, rows) (taps at offsets (j - k / 2) dilation) into y, plus y with add.
    void conv(audio_ops::Pool& pool, const ConvW& c, const float* x, size_t rows, size_t dilation, float* y,
              bool add) const;

    size_t latent_ = 0, latent_dim_ = 0, channels_ = 0, audio_ = 0, sample_rate_ = 0, hop_ = 0, lps_ = 40, kernel_ = 7;
    size_t margin_ = 0;
    size_t threads_ = 1;
    audio_ops::Isa isa_ = audio_ops::Isa::scalar;
    cpu_text::WeightBlock weights_;                                           // the file, which the pointers point into
    const float* mean_ = nullptr;
    const float* std_ = nullptr;
    const float* filter_ = nullptr;
    ConvW dec_in_, conv_pre_;
    std::vector<Stage> stages_;
    const float* act_post_ = nullptr;
    const float* conv_post_ = nullptr;                                        // "taps" [kernel][1][channels]
};

inline AudioDecoder::AudioDecoder(const ModelFiles& files, const nlohmann::json& e) {
    // Sizes
    latent_ = e.at("latent_channels").get<size_t>();
    latent_dim_ = e.at("latent_dim").get<size_t>();
    channels_ = e.at("channels").get<size_t>();
    audio_ = e.at("audio_channels").get<size_t>();
    sample_rate_ = e.at("sample_rate").get<size_t>();
    hop_ = e.at("hop").get<size_t>();
    lps_ = e.at("latents_per_second").get<size_t>();
    kernel_ = e.at("kernel").get<size_t>();
    const auto rates = e.at("upsample_rates").get<std::vector<size_t>>();
    const auto kernels = e.at("upsample_kernels").get<std::vector<size_t>>();
    const auto res_k = e.at("resblock_kernels").get<std::vector<size_t>>();
    const auto res_d = e.at("resblock_dilations").get<std::vector<std::vector<size_t>>>();
    size_t hop = 1, ch = channels_;
    bool known = e.value("kind", std::string()) == "bigvgan" && e.value("filter_taps", 0) == static_cast<int>(audio_ops::TAPS) &&
                 rates.size() == kernels.size() && !rates.empty() && res_k.size() == res_d.size() && !res_k.empty() &&
                 latent_ > 0 && audio_ > 0 && kernel_ % 2 == 1 && latent_dim_ % oobleck::ops::PANEL == 0 &&
                 channels_ % oobleck::ops::PANEL == 0 && hop_ * lps_ == sample_rate_;
    for (size_t i = 0; i < rates.size(); ++i) {
        hop *= rates[i];
        known = known && kernels[i] >= rates[i] && (kernels[i] - rates[i]) % 2 == 0 && kernels[i] - rates[i] < 2 * rates[i] &&
                kernels[i] <= 2 * rates[i] && ch % 2 == 0;
        ch /= 2;
        known = known && ch > 0 && (ch % oobleck::ops::PANEL == 0 || (ch % 8 == 0 && ch <= 64));
    }
    for (size_t j = 0; j < res_k.size(); ++j) {
        known = known && res_k[j] % 2 == 1 && res_k[j] <= oobleck::ops::MAX_TAPS && !res_d[j].empty();
        for (size_t d : res_d[j]) margin_ = std::max(margin_, res_k[j] / 2 * d);
    }
    if (!known || hop != hop_) throw std::runtime_error("h3v_audio: unknown vae_audio entry");
    margin_ = std::max(margin_, kernel_ / 2);
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = oobleck::ops::best_isa();

    // Weights: the whole file in one read; tensors checked against their stored shape, type (f32) and layout
    cpu_text::FileWeights w(files.path(e.at("file").get<std::string>()), e.at("tensors"), "h3v_audio: weight ",
                            std::min<size_t>(8, threads_));
    const auto f32 = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return static_cast<const float*>(w.tensor(name, shape, layout, false));
    };
    const auto conv = [&](const std::string& name, size_t out, size_t in, size_t k) {
        ConvW c;
        c.w = f32(name + ".weight", {out, in, k}, out % oobleck::ops::PANEL == 0 ? "conv64" : "kio");
        c.b = f32(name + ".bias", {out}, "plain");
        c.in = in;
        c.out = out;
        c.k = k;
        return c;
    };
    dec_in_ = conv("dec_in_proj", latent_dim_, latent_, 1);
    conv_pre_ = conv("conv_pre", channels_, latent_dim_, kernel_);
    ch = channels_;
    for (size_t i = 0; i < rates.size(); ++i) {
        Stage S;
        S.rate = rates[i];
        S.kernel = kernels[i];
        S.pad = (kernels[i] - rates[i]) / 2;
        S.in = ch;
        S.out = ch / 2;
        S.up = f32("ups." + std::to_string(i) + ".weight", {S.in, S.out, S.kernel},
                   S.out % oobleck::ops::PANEL == 0 ? "convt64" : "convtkio");
        S.up_b = f32("ups." + std::to_string(i) + ".bias", {S.out}, "plain");
        for (size_t j = 0; j < res_k.size(); ++j) {
            std::vector<Pair> amp;
            for (size_t d = 0; d < res_d[j].size(); ++d) {
                const std::string p = "res." + std::to_string(i) + "." + std::to_string(j) + "." + std::to_string(d) + ".";
                Pair P;
                P.act1 = f32(p + "act1", {2, S.out}, "snake");
                P.conv1 = conv(p + "conv1", S.out, S.out, res_k[j]);
                P.dilation = res_d[j][d];
                P.act2 = f32(p + "act2", {2, S.out}, "snake");
                P.conv2 = conv(p + "conv2", S.out, S.out, res_k[j]);
                amp.push_back(P);
            }
            S.amps.push_back(std::move(amp));
        }
        ch = S.out;
        stages_.push_back(std::move(S));
    }
    act_post_ = f32("act_post", {2, ch}, "snake");
    conv_post_ = f32("conv_post.weight", {1, ch, kernel_}, "taps");
    filter_ = f32("filter", {audio_ops::TAPS}, "plain");
    mean_ = f32("latents_mean", {latent_}, "plain");
    std_ = f32("latents_std", {latent_}, "plain");
    weights_ = w.release();
}

inline void AudioDecoder::set_isa(audio_ops::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(oobleck::ops::best_isa()))
        throw std::runtime_error(std::string("h3v_audio: this CPU has no ") + oobleck::ops::isa_name(isa));
    isa_ = isa;
}

inline void AudioDecoder::conv(audio_ops::Pool& pool, const ConvW& c, const float* x, size_t rows, size_t dilation,
                               float* y, bool add) const {
    const ptrdiff_t half = static_cast<ptrdiff_t>(c.k / 2), d = static_cast<ptrdiff_t>(dilation);
    if (c.out % oobleck::ops::PANEL == 0) {
        oobleck::ops::Conv g{};
        g.x = x;
        g.ldx = c.in;
        for (size_t j = 0; j < c.k; ++j) g.off[j] = (static_cast<ptrdiff_t>(j) - half) * d;
        g.taps = c.k;
        g.cin = c.in;
        g.w32 = c.w;
        g.bias = c.b;
        g.n = c.out;
        g.rows = rows;
        g.y = y;
        g.ystep = c.out;
        g.add = add;
        oobleck::ops::run(pool, isa_, {g});
        return;
    }
    audio_ops::Small s{};
    s.x = x;
    s.ldx = c.in;
    for (size_t j = 0; j < c.k; ++j) s.off[j] = (static_cast<ptrdiff_t>(j) - half) * d;
    s.taps = c.k;
    s.cin = c.in;
    s.w = c.w;
    s.bias = c.b;
    s.n = c.out;
    s.rows = rows;
    s.y = y;
    s.ystep = c.out;
    s.add = add;
    audio_ops::small(pool, isa_, {s});
}

inline void AudioDecoder::decode_channel(audio_ops::Pool& pool, const float* rows, size_t latents, size_t ld,
                                         float* out, size_t out_step, std::vector<double>* stage_ms) const {
    using namespace audio_ops;
    const size_t n = stages_.size(), M = margin_;
    auto clock = std::chrono::steady_clock::now();
    const auto lap = [&](size_t stage) {
        if (!stage_ms) return;
        const auto now = std::chrono::steady_clock::now();
        (*stage_ms)[stage] += std::chrono::duration<double, std::milli>(now - clock).count();
        clock = now;
    };

    // Five buffers of the widest stage (and the input convs), M zero rows a side where a conv reads past the ends
    std::vector<size_t> len(n + 1, latents);
    size_t cap = (latents + 2 * M) * std::max(latent_dim_, channels_);
    for (size_t i = 0; i < n; ++i) {
        len[i + 1] = len[i] * stages_[i].rate;
        cap = std::max(cap, (len[i + 1] + 2 * M) * stages_[i].out);
    }
    struct Buffer {
        float* p;
        explicit Buffer(size_t n) : p(static_cast<float*>(::operator new(n * sizeof(float), std::align_val_t(64)))) {}
        ~Buffer() { ::operator delete(p, std::align_val_t(64)); }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
    };
    Buffer buf[5] = {Buffer(cap), Buffer(cap), Buffer(cap), Buffer(cap), Buffer(cap)};
    // a buffer's row 0 for rows of C channels, and its zeroed margins
    const auto at = [&](int b, size_t C) { return buf[b].p + M * C; };
    const auto zero_margins = [&](int b, size_t L, size_t C) {
        std::fill(buf[b].p, buf[b].p + M * C, 0.f);
        std::fill(buf[b].p + (M + L) * C, buf[b].p + (2 * M + L) * C, 0.f);
    };

    // The latents, denormalized; dec_in_proj (1x1) and conv_pre (kernel 7, zeros past the ends)
    avector<float> lat(latents * latent_);
    for (size_t t = 0; t < latents; ++t)
        for (size_t c = 0; c < latent_; ++c) lat[t * latent_ + c] = rows[t * ld + c] * std_[c] + mean_[c];
    conv(pool, dec_in_, lat.data(), latents, 1, at(0, latent_dim_), false);
    zero_margins(0, latents, latent_dim_);
    conv(pool, conv_pre_, at(0, latent_dim_), latents, 1, at(1, channels_), false);
    zero_margins(1, latents, channels_);
    lap(0);

    // Per stage: the transposed conv (in -> X), the AMP blocks (into acc, the first block's; the second's in H; the
    // last one's in X itself), their mean
    int in = 1, X = 0, acc = 2, H = 3, A = 4;
    for (size_t i = 0; i < n; ++i) {
        const Stage& S = stages_[i];
        const size_t L = len[i + 1], C = S.out, cin = S.in;
        const int64_t s = static_cast<int64_t>(S.rate), pad = static_cast<int64_t>(S.pad);
        {
            std::vector<oobleck::ops::Conv> big;
            std::vector<Small> little;
            const size_t per_phase = 2 * cin * C;
            for (int64_t ph = 0; ph < s; ++ph) {
                const int64_t q0 = oobleck::ops::ceil_div(pad - ph, s);
                const int64_t q1 = oobleck::ops::floor_div(static_cast<int64_t>(L) - 1 - ph + pad, s);
                if (q1 < q0) continue;
                const int64_t t0 = q0 * s + ph - pad;
                const float* x = at(in, cin) + q0 * static_cast<int64_t>(cin);
                float* y = at(X, C) + t0 * static_cast<int64_t>(C);
                const float* w = S.up + static_cast<size_t>(ph) * per_phase;
                if (C % oobleck::ops::PANEL == 0) {
                    oobleck::ops::Conv g{};
                    g.x = x;
                    g.ldx = cin;
                    g.off[0] = 0;
                    g.off[1] = -1;
                    g.taps = 2;
                    g.cin = cin;
                    g.w32 = w;
                    g.bias = S.up_b;
                    g.n = C;
                    g.rows = static_cast<size_t>(q1 - q0 + 1);
                    g.y = y;
                    g.ystep = static_cast<size_t>(s) * C;
                    big.push_back(g);
                } else {
                    Small g{};
                    g.x = x;
                    g.ldx = cin;
                    g.off[0] = 0;
                    g.off[1] = -1;
                    g.taps = 2;
                    g.cin = cin;
                    g.w = w;
                    g.bias = S.up_b;
                    g.n = C;
                    g.rows = static_cast<size_t>(q1 - q0 + 1);
                    g.y = y;
                    g.ystep = static_cast<size_t>(s) * C;
                    little.push_back(g);
                }
            }
            if (!big.empty()) oobleck::ops::run(pool, isa_, big);
            if (!little.empty()) small(pool, isa_, little);
            lap(1 + 2 * i);
        }
        std::swap(in, acc);                                                   // the stage's input is done with
        zero_margins(A, L, C);
        const size_t blocks = S.amps.size();
        for (size_t j = 0; j < blocks; ++j) {
            const int h = j == 0 ? acc : j + 1 == blocks ? X : H;
            if (h != X) std::memcpy(at(h, C), at(X, C), L * C * sizeof(float));
            for (const Pair& P : S.amps[j]) {
                activation(pool, isa_, at(h, C), L, C, filter_, P.act1, at(A, C));
                conv(pool, P.conv1, at(A, C), L, P.dilation, at(in, C), false);   // `in` is free until the mean
                activation(pool, isa_, at(in, C), L, C, filter_, P.act2, at(A, C));
                conv(pool, P.conv2, at(A, C), L, 1, at(h, C), true);
            }
            if (j > 0) {
                float* a = at(acc, C);
                const float* b = at(h, C);
                pool.run((L * C + 65535) / 65536, [&](size_t k) {
                    const size_t e0 = k * 65536, e1 = std::min(L * C, e0 + 65536);
                    for (size_t e = e0; e < e1; ++e) a[e] = a[e] + b[e];
                });
            }
        }
        {
            float* a = at(acc, C);
            const float div = static_cast<float>(blocks);
            pool.run((L * C + 65535) / 65536, [&](size_t k) {
                const size_t e0 = k * 65536, e1 = std::min(L * C, e0 + 65536);
                for (size_t e = e0; e < e1; ++e) a[e] = a[e] / div;
            });
        }
        zero_margins(acc, L, C);
        std::swap(in, acc);                                                   // the next stage's input
        lap(2 + 2 * i);
    }

    // The last activation, conv_post (zeros past the ends), the clamp
    const size_t L = len[n], C = stages_.back().out;
    activation(pool, isa_, at(in, C), L, C, filter_, act_post_, at(A, C));
    zero_margins(A, L, C);
    std::vector<float> mono(L);
    oobleck::ops::conv_out(pool, isa_, at(A, C), C, conv_post_, kernel_, 1, L, mono.data());
    for (size_t t = 0; t < L; ++t) out[t * out_step] = std::clamp(mono[t], -1.f, 1.f);
    lap(2 * n + 1);
}

inline std::vector<float> AudioDecoder::decode(const float* rows, size_t latents, size_t ld,
                                               std::vector<double>* stage_ms) const {
    std::vector<float> audio(latents * hop_ * audio_);
    if (stage_ms) stage_ms->assign(2 * stages_.size() + 2, 0.0);
    if (latents == 0) return audio;
    if (ld < latent_) throw std::runtime_error("h3v_audio: a row is shorter than a latent");
    audio_ops::Pool pool(threads_);
    for (size_t c = 0; c < audio_; ++c)
        decode_channel(pool, rows + c * latents * ld, latents, ld, audio.data() + c, audio_, stage_ms);
    return audio;
}

}  // namespace open_diffusion::h3v

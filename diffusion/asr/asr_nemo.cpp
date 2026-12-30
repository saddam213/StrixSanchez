// NeMo's log-mel front end and the dw_striding subsampling (see asr_nemo.hpp), ports of audio.cpp's NemoMelFrontend
// (nemo_mel_frontend.cpp, dsp.cpp) and of its DepthwiseConvSubsampling graph.
#include "asr_nemo.hpp"

#include "audio_frontend.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>

namespace open_diffusion::asr {

namespace {

// audio.cpp's Slaney mel scale in float (dsp.cpp hz_to_mel / mel_to_hz)
float hz_to_mel(float hz) {
    constexpr float kFsp = 200.0f / 3.0f, kMinLogHz = 1000.0f, kMinLogMel = kMinLogHz / kFsp, kLogstep = 0.06875177742094912f;
    return hz >= kMinLogHz ? kMinLogMel + std::log(hz / kMinLogHz) / kLogstep : hz / kFsp;
}

float mel_to_hz(float mel) {
    constexpr float kFsp = 200.0f / 3.0f, kMinLogHz = 1000.0f, kMinLogMel = kMinLogHz / kFsp, kLogstep = 0.06875177742094912f;
    return mel >= kMinLogMel ? kMinLogHz * std::exp(kLogstep * (mel - kMinLogMel)) : mel * kFsp;
}

// [mels][bins], Slaney-normalized (make_mel_filterbank)
std::vector<float> slaney_bank(int rate, size_t n_fft, size_t mels) {
    const float lo = hz_to_mel(0.f), hi = hz_to_mel(static_cast<float>(rate) / 2.f);
    std::vector<float> hz(mels + 2);
    for (size_t i = 0; i < mels + 2; ++i) hz[i] = mel_to_hz(lo + (hi - lo) * static_cast<float>(i) / static_cast<float>(mels + 1));
    const size_t bins = n_fft / 2 + 1;
    std::vector<float> fb(mels * bins, 0.f), freq(bins);
    for (size_t i = 0; i < bins; ++i) freq[i] = static_cast<float>(rate) * 0.5f * static_cast<float>(i) / static_cast<float>(bins - 1);
    for (size_t m = 0; m < mels; ++m) {
        const float left = hz[m], center = hz[m + 1], right = hz[m + 2];
        const float lw = std::max(center - left, 1e-12f), uw = std::max(right - center, 1e-12f);
        const float enorm = 2.0f / std::max(right - left, 1e-12f);
        for (size_t i = 0; i < bins; ++i) {
            const float v = std::max(0.0f, std::min((freq[i] - left) / lw, (right - freq[i]) / uw));
            fb[m * bins + i] = v * enorm;
        }
    }
    return fb;
}

}  // namespace

std::vector<float> nemo_log_mel(const std::vector<float>& audio_in, const NemoMel& c, cpu_text::Pool& pool, size_t* valid_out) {
    std::vector<float> x = audio_in;
    const size_t n = x.size();
    *valid_out = 0;
    if (n == 0) return {};
    // Dither (audio.cpp's, seeded by the sample count: the same audio gets the same noise)
    if (c.dither_mode == NemoMel::kBoxMuller16 && c.dither > 0.f && n >= 16) {
        std::mt19937 rng(static_cast<uint32_t>(n));
        std::vector<float> noise(n);
        const auto uniform = [&]() { return static_cast<float>(rng() & 0xffffffu) * 0x1p-24f; };
        for (float& v : noise) v = uniform();
        const auto block = [](float* v) {
            for (size_t i = 0; i < 8; ++i) {
                const float r = std::sqrt(-2.0f * std::log(1.0f - v[i]));
                const float th = 6.2831853071795864769f * v[i + 8];
                v[i] = r * std::cos(th);
                v[i + 8] = r * std::sin(th);
            }
        };
        for (size_t i = 0; i + 16 <= n; i += 16) block(noise.data() + i);
        if (n % 16 != 0) {
            float* tail = noise.data() + n - 16;
            for (size_t i = 0; i < 16; ++i) tail[i] = uniform();
            block(tail);
        }
        for (size_t i = 0; i < n; ++i) x[i] += c.dither * noise[i];
    } else if (c.dither_mode == NemoMel::kNormal && c.dither > 0.f) {
        throw std::runtime_error("nemo mel: normal dither is not implemented");
    }
    // Pre-emphasis
    if (c.preemphasis != 0.f)
        for (size_t i = n - 1; i > 0; --i) x[i] -= c.preemphasis * x[i - 1];
    // The bank and the window (symmetric Hann in float), once per configuration
    const size_t bins = c.n_fft / 2 + 1, M = c.mels;
    const std::vector<float> fb = c.bank.size() == M * bins ? c.bank : slaney_bank(c.sample_rate, c.n_fft, M);
    std::vector<size_t> lo(M, 0), hi(M, bins);
    for (size_t m = 0; m < M; ++m) {
        while (lo[m] < bins && fb[m * bins + lo[m]] == 0.f) ++lo[m];
        while (hi[m] > lo[m] && fb[m * bins + hi[m] - 1] == 0.f) --hi[m];
    }
    std::vector<float> win(c.win);
    constexpr float kPiF = 3.14159265358979323846f;
    constexpr long double kPiL = 3.14159265358979323846264338327950288L;
    for (size_t i = 0; i < c.win; ++i)
        win[i] = c.window.size() == c.win ? c.window[i]
                 : c.precise_window
                     ? static_cast<float>(0.5f - 0.5f * std::cos(2.0L * kPiL * static_cast<long double>(i) / static_cast<long double>(c.win - 1)))
                     : 0.5f - 0.5f * std::cos(2.0f * kPiF * static_cast<float>(i) / static_cast<float>(c.win - 1));
    // The valid frames: centred (n_fft / 2 of zeros each side), the window in the middle of n_fft
    const size_t valid = n / c.hop, pad = c.n_fft / 2, off = (c.n_fft - c.win) / 2;
    std::vector<float> mel(valid * M);
    pool.run(valid, [&](size_t f) {
        std::vector<std::complex<double>> a(c.n_fft, 0.0);
        const ptrdiff_t start = static_cast<ptrdiff_t>(f * c.hop) - static_cast<ptrdiff_t>(pad);
        for (size_t i = 0; i < c.win; ++i) {
            const ptrdiff_t s = start + static_cast<ptrdiff_t>(off + i);
            const float v = s >= 0 && s < static_cast<ptrdiff_t>(n) ? x[static_cast<size_t>(s)] : 0.f;
            a[off + i] = static_cast<double>(v * win[i]);
        }
        audio::fft(a);
        float p[1025];
        for (size_t k = 0; k < bins; ++k) {
            const float mag = static_cast<float>(std::sqrt(std::norm(a[k])));
            p[k] = mag * mag;
        }
        for (size_t m = 0; m < M; ++m) {
            double s = 0.0;
            for (size_t k = lo[m]; k < hi[m]; ++k) s += static_cast<double>(p[k]) * static_cast<double>(fb[m * bins + k]);
            mel[f * M + m] = std::log(static_cast<float>(s) + 0x1p-24f);
        }
    });
    // Each feature normalized over the valid frames (FeatureNormalizer PerFeature: float sums, n - 1, + 1e-5)
    if (c.norm_f64) {
        // PerBinF64: double moments, n - 1, + 1e-5
        pool.run(M, [&](size_t m) {
            double sum = 0.0;
            for (size_t t = 0; t < valid; ++t) sum += mel[t * M + m];
            const double mean = valid > 0 ? sum / static_cast<double>(valid) : 0.0;
            double var = 0.0;
            for (size_t t = 0; t < valid; ++t) {
                const double d = mel[t * M + m] - mean;
                var += d * d;
            }
            double sd = valid > 1 ? std::sqrt(var / static_cast<double>(valid - 1)) : 0.0;
            if (std::isnan(sd)) sd = 0.0;
            sd += 1.0e-5f;
            for (size_t t = 0; t < valid; ++t) mel[t * M + m] = static_cast<float>((mel[t * M + m] - mean) / sd);
        });
        *valid_out = valid;
        return mel;
    }
    pool.run(M, [&](size_t m) {
        float mean = 0.f;
        for (size_t t = 0; t < valid; ++t) mean += mel[t * M + m];
        if (valid > 0) mean /= static_cast<float>(valid);
        float var = 0.f;
        for (size_t t = 0; t < valid; ++t) {
            const float d = mel[t * M + m] - mean;
            var += d * d;
        }
        float sd = valid > 1 ? std::sqrt(var / static_cast<float>(valid - 1)) : 0.f;
        sd += 1e-5f;
        for (size_t t = 0; t < valid; ++t) mel[t * M + m] = (mel[t * M + m] - mean) / sd;
    });
    *valid_out = valid;
    return mel;
}

void DwStriding::load(const gguf::File& g, const std::vector<std::string>& convs, const std::string& lin, size_t channels,
                      size_t mel_bins, size_t width, bool silu_act) {
    if (convs.size() != 5) throw std::runtime_error("dw_striding: five convolutions");
    C = channels;
    mels = mel_bins;
    out = width;
    silu = silu_act;
    if (mels % 8 != 0) throw std::runtime_error("dw_striding: the mel bins are not a multiple of 8");
    w0 = g.floats(convs[0] + ".weight", C * 9);
    b0 = g.floats(convs[0] + ".bias", C);
    for (size_t i = 0; i < 2; ++i) {
        stage[i].dw = g.floats(convs[1 + 2 * i] + ".weight", C * 9);
        stage[i].db = g.floats(convs[1 + 2 * i] + ".bias", C);
        stage[i].pw = asr::linear(g, convs[2 + 2 * i] + ".weight", C, C, convs[2 + 2 * i] + ".bias");
    }
    linear = asr::linear(g, lin + ".weight", out, C * (mels / 8), lin + ".bias");
}

std::vector<float> DwStriding::run(const std::vector<float>& feats, size_t frames, cpu_text::Pool& pool, cpu_text::Isa isa,
                                   size_t* rows) const {
    const auto act = [&](float v) { return silu ? v / (1.f + std::exp(-v)) : std::max(v, 0.f); };
    // Conv 0 (1 -> C, 3 x 3, stride 2, padding 1) and its activation: [T1][F1][C]
    size_t T = (frames + 1) / 2, F = mels / 2;
    std::vector<float> a(T * F * C);
    pool.run(T, [&](size_t t) {
        for (size_t f = 0; f < F; ++f) {
            float* o = a.data() + (t * F + f) * C;
            for (size_t ch = 0; ch < C; ++ch) o[ch] = b0[ch];
            for (size_t kt = 0; kt < 3; ++kt) {
                const ptrdiff_t ti = static_cast<ptrdiff_t>(2 * t + kt) - 1;
                if (ti < 0 || ti >= static_cast<ptrdiff_t>(frames)) continue;
                for (size_t kf = 0; kf < 3; ++kf) {
                    const ptrdiff_t fi = static_cast<ptrdiff_t>(2 * f + kf) - 1;
                    if (fi < 0 || fi >= static_cast<ptrdiff_t>(mels)) continue;
                    const float v = feats[static_cast<size_t>(ti) * mels + static_cast<size_t>(fi)];
                    const float* w = w0.data() + kt * 3 + kf;
                    for (size_t ch = 0; ch < C; ++ch) o[ch] += w[ch * 9] * v;
                }
            }
            for (size_t ch = 0; ch < C; ++ch) o[ch] = act(o[ch]);
        }
    });
    // Twice: depthwise 3 x 3 of stride 2, pointwise, the activation
    std::vector<float> wt(9 * C);
    cpu_text::avector<uint16_t> xb;
    for (size_t s = 0; s < 2; ++s) {
        const Stage& st = stage[s];
        for (size_t ch = 0; ch < C; ++ch)
            for (size_t k = 0; k < 9; ++k) wt[k * C + ch] = st.dw[ch * 9 + k];
        const size_t T2 = (T + 1) / 2, F2 = F / 2;
        std::vector<float> d(T2 * F2 * C);
        pool.run(T2, [&](size_t t) {
            for (size_t f = 0; f < F2; ++f) {
                float* o = d.data() + (t * F2 + f) * C;
                for (size_t ch = 0; ch < C; ++ch) o[ch] = st.db[ch];
                for (size_t kt = 0; kt < 3; ++kt) {
                    const ptrdiff_t ti = static_cast<ptrdiff_t>(2 * t + kt) - 1;
                    if (ti < 0 || ti >= static_cast<ptrdiff_t>(T)) continue;
                    for (size_t kf = 0; kf < 3; ++kf) {
                        const ptrdiff_t fi = static_cast<ptrdiff_t>(2 * f + kf) - 1;
                        if (fi < 0 || fi >= static_cast<ptrdiff_t>(F)) continue;
                        const float* in = a.data() + (static_cast<size_t>(ti) * F + static_cast<size_t>(fi)) * C;
                        const float* w = wt.data() + (kt * 3 + kf) * C;
                        for (size_t ch = 0; ch < C; ++ch) o[ch] += w[ch] * in[ch];
                    }
                }
            }
        });
        const size_t R = T2 * F2;
        xb.resize(R * C);
        pool.run(T2, [&](size_t t) {
            for (size_t f = 0; f < F2; ++f) cpu_text::bf16_row(isa, d.data() + (t * F2 + f) * C, nullptr, 1.f, xb.data() + (t * F2 + f) * C, C);
        });
        a.assign(R * st.pw.L.out, 0.f);
        cpu_text::gemm(pool, isa, R, {{xb.data(), C, &st.pw.L, a.data(), st.pw.L.out, false}});
        pool.run(T2, [&](size_t t) {
            for (size_t i = t * F2 * C; i < (t + 1) * F2 * C; ++i) a[i] = act(a[i]);
        });
        T = T2;
        F = F2;
    }
    // [T][F][C] -> [T][C F] (channel-major), the Linear
    const size_t K = C * F;
    xb.resize(T * K);
    pool.run(T, [&](size_t t) {
        std::vector<float> row(K);
        for (size_t f = 0; f < F; ++f)
            for (size_t ch = 0; ch < C; ++ch) row[ch * F + f] = a[(t * F + f) * C + ch];
        cpu_text::bf16_row(isa, row.data(), nullptr, 1.f, xb.data() + t * K, K);
    });
    std::vector<float> y(T * linear.L.out);
    cpu_text::gemm(pool, isa, T, {{xb.data(), K, &linear.L, y.data(), linear.L.out, false}});
    if (linear.L.out != out) {
        std::vector<float> z(T * out);
        for (size_t t = 0; t < T; ++t) std::copy(y.begin() + t * linear.L.out, y.begin() + t * linear.L.out + out, z.begin() + t * out);
        y.swap(z);
    }
    *rows = T;
    return y;
}

}  // namespace open_diffusion::asr

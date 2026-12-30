// The CPU audio front end the speech models share: resampling, the short-time Fourier transform and log-mel
// spectrograms. Checked against torch / torchaudio's (resample_check.py, mel_check.py in the sprint's tools).
//
//   resample_hann    torchaudio.functional.resample's default (sinc_interp_hann, lowpass_filter_width 6, rolloff
//                    0.99), summed in double as audio.cpp's OmniVoice port does
//   resample_kaiser  the same with sinc_interp_kaiser (librosa's kaiser_best: width 64, rolloff 0.9475937, beta
//                    14.7696566), in float32 as torchaudio computes it for a float32 waveform (Reverb's references)
//   stft_power       |STFT|^2 of a periodic Hann window, centred with reflection padding (torch.stft's center=True,
//                    pad_mode "reflect"): [frames][n_fft / 2 + 1]
//   mel_filters      librosa's mel filter bank (Slaney's mel scale and area normalization; htk = false), [mels][bins]
//   whisper_log_mel  Whisper's features: n_fft 400, hop 160 at 16 kHz, the last frame dropped, log10 of the mel power
//                    clamped to 1e-10, floored at the maximum less 8, then (x + 4) / 4: [mels][frames]
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace open_diffusion::audio {

constexpr double kPi = 3.14159265358979323846;

// The most values of a resampler's kernel table (phases x taps). The table of two rates with a small common divisor
// (44101 to 16000: 16000 phases of 44135 taps) is past it: those rates are resampled without the table, each output's
// taps computed as it is made and only the taps inside the filter's window summed (the table's other taps are clamped
// to the window's edge, where the window is 0 or within 1e-5 of it). Every pair of the usual rates (8000, 11025, 16000,
// 22050, 24000, 32000, 44100, 48000, 96000) has a table far below it.
constexpr int64_t kResampleTableMax = int64_t(1) << 24;

// The taps [first, last] of phase p whose unclamped position is inside the window (|t| <= lowpass), with a tap of
// margin each side (the caller checks every tap).
inline void resample_window(int64_t p, int64_t next, int64_t orig, int64_t width, int64_t taps, double base,
                            double lowpass, int64_t& first, int64_t& last) {
    const double centre = static_cast<double>(width) + static_cast<double>(orig) * static_cast<double>(p) / static_cast<double>(next);
    const double half = static_cast<double>(orig) * lowpass / base;
    first = std::max<int64_t>(0, static_cast<int64_t>(std::floor(centre - half)) - 1);
    last = std::min<int64_t>(taps - 1, static_cast<int64_t>(std::ceil(centre + half)) + 1);
}

inline std::vector<float> resample_hann(const std::vector<float>& input, int from, int to, int width_taps = 6,
                                        double rolloff = 0.99) {
    if (from <= 0 || to <= 0) throw std::runtime_error("resample: the sample rates must be positive");
    if (input.empty() || from == to) return input;
    const int g = std::gcd(from, to), orig = from / g, next = to / g;
    const double base = static_cast<double>(std::min(orig, next)) * rolloff;
    const int64_t width = static_cast<int64_t>(std::ceil(static_cast<double>(width_taps * orig) / base));
    const int64_t taps = 2 * width + orig;
    const double scale = base / orig, lowpass = static_cast<double>(width_taps);
    const auto tap = [&](int64_t p, int64_t k, bool& inside) {
        double t = (-static_cast<double>(p) / next + static_cast<double>(k - width) / orig) * base;
        inside = std::abs(t) <= lowpass;
        t = std::clamp(t, -lowpass, lowpass);
        const double w = std::pow(std::cos(t * kPi / lowpass / 2.0), 2.0);
        const double a = t * kPi;
        return (std::abs(a) < 1e-12 ? 1.0 : std::sin(a) / a) * w * scale;
    };
    if (static_cast<int64_t>(next) * taps > kResampleTableMax) {
        // rates of a small common divisor: each output's window of taps, computed as it is made
        std::vector<float> padded(static_cast<size_t>(width) + input.size() + static_cast<size_t>(width + orig), 0.f);
        std::copy(input.begin(), input.end(), padded.begin() + width);
        const int64_t steps = (static_cast<int64_t>(padded.size()) - taps) / orig + 1;
        const int64_t n = static_cast<int64_t>(std::ceil(static_cast<double>(next) * input.size() / orig));
        std::vector<float> out(static_cast<size_t>(n), 0.f);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t p = i % next, s = i / next;
            if (s >= steps) break;
            const float* x = padded.data() + s * orig;
            int64_t first = 0, last = -1;
            resample_window(p, next, orig, width, taps, base, lowpass, first, last);
            double acc = 0;
            for (int64_t k = first; k <= last; ++k) {
                bool inside = false;
                const double v = tap(p, k, inside);
                if (inside) acc += static_cast<double>(x[k]) * v;
            }
            out[static_cast<size_t>(i)] = static_cast<float>(acc);
        }
        return out;
    }
    std::vector<double> kernel(static_cast<size_t>(next * taps));
    for (int p = 0; p < next; ++p)
        for (int64_t k = 0; k < taps; ++k) {
            double t = (-static_cast<double>(p) / next + static_cast<double>(k - width) / orig) * base;
            t = std::clamp(t, -lowpass, lowpass);
            const double w = std::pow(std::cos(t * kPi / lowpass / 2.0), 2.0);
            const double a = t * kPi;
            kernel[static_cast<size_t>(p * taps + k)] = (std::abs(a) < 1e-12 ? 1.0 : std::sin(a) / a) * w * scale;
        }
    std::vector<float> padded(static_cast<size_t>(width) + input.size() + static_cast<size_t>(width + orig), 0.f);
    std::copy(input.begin(), input.end(), padded.begin() + width);
    const int64_t steps = (static_cast<int64_t>(padded.size()) - taps) / orig + 1;
    const int64_t n = static_cast<int64_t>(std::ceil(static_cast<double>(next) * input.size() / orig));
    std::vector<float> out(static_cast<size_t>(n), 0.f);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t p = i % next, s = i / next;
        if (s >= steps) break;
        const float* x = padded.data() + s * orig;
        const double* kk = kernel.data() + p * taps;
        double acc = 0;
        for (int64_t k = 0; k < taps; ++k) acc += static_cast<double>(x[k]) * kk[k];
        out[static_cast<size_t>(i)] = static_cast<float>(acc);
    }
    return out;
}

inline double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    const double half = x / 2.0;
    for (int k = 1; k < 500; ++k) {
        term *= (half / k) * (half / k);
        sum += term;
        if (term < sum * 1e-17) break;
    }
    return sum;
}

inline std::vector<float> resample_kaiser(const std::vector<float>& input, int from, int to) {
    if (from <= 0 || to <= 0) throw std::runtime_error("resample: the sample rates must be positive");
    if (input.empty() || from == to) return input;
    constexpr int64_t width_taps = 64;
    constexpr double rolloff = 0.9475937167399596, beta = 14.769656459379392;
    const int64_t g = std::gcd(static_cast<int64_t>(from), static_cast<int64_t>(to)), orig = from / g, next = to / g;
    const double base = static_cast<double>(std::min(orig, next)) * rolloff;
    const int64_t width = static_cast<int64_t>(std::ceil(static_cast<double>(width_taps * orig) / base));
    const int64_t taps = 2 * width + orig;
    const float i0b = static_cast<float>(bessel_i0(beta)), lowpass = static_cast<float>(width_taps);
    if (next * taps > kResampleTableMax) {
        // rates of a small common divisor: each output's window of taps, computed as it is made (the table's formula)
        const int64_t len = static_cast<int64_t>(input.size());
        std::vector<float> padded(static_cast<size_t>(len + 2 * width + orig), 0.f);
        std::copy(input.begin(), input.end(), padded.begin() + width);
        const int64_t n = static_cast<int64_t>(std::ceil(static_cast<double>(next * len) / static_cast<double>(orig)));
        const int64_t pos = (static_cast<int64_t>(padded.size()) - taps) / orig + 1;
        std::vector<float> out;
        out.reserve(static_cast<size_t>(std::min<int64_t>(n, pos * next)));
        for (int64_t j = 0; j < pos && static_cast<int64_t>(out.size()) < n; ++j) {
            const float* x = padded.data() + j * orig;
            for (int64_t p = 0; p < next && static_cast<int64_t>(out.size()) < n; ++p) {
                const float off = static_cast<float>(-p) / static_cast<float>(next);
                int64_t first = 0, last = -1;
                resample_window(p, next, orig, width, taps, base, lowpass, first, last);
                float acc = 0.f;
                for (int64_t k = first; k <= last; ++k) {
                    const float t = (off + static_cast<float>(k - width) / static_cast<float>(orig)) * static_cast<float>(base);
                    if (!(std::abs(t) <= lowpass)) continue;
                    const float r = t / lowpass;
                    const float w = static_cast<float>(bessel_i0(static_cast<double>(static_cast<float>(beta) * std::sqrt(1.f - r * r)))) / i0b;
                    const float tp = t * 3.14159265358979323846f;
                    acc += ((tp == 0.f ? 1.f : std::sin(tp) / tp) * (w * static_cast<float>(base / orig))) * x[k];
                }
                out.push_back(acc);
            }
        }
        return out;
    }
    std::vector<float> kernel(static_cast<size_t>(next * taps));
    for (int64_t p = 0; p < next; ++p) {
        const float off = static_cast<float>(-p) / static_cast<float>(next);
        for (int64_t k = 0; k < taps; ++k) {
            float t = (off + static_cast<float>(k - width) / static_cast<float>(orig)) * static_cast<float>(base);
            t = std::clamp(t, -lowpass, lowpass);
            const float r = t / lowpass;
            const float w = static_cast<float>(bessel_i0(static_cast<double>(static_cast<float>(beta) * std::sqrt(1.f - r * r)))) / i0b;
            const float tp = t * 3.14159265358979323846f;
            kernel[static_cast<size_t>(p * taps + k)] = (tp == 0.f ? 1.f : std::sin(tp) / tp) * (w * static_cast<float>(base / orig));
        }
    }
    const int64_t len = static_cast<int64_t>(input.size());
    std::vector<float> padded(static_cast<size_t>(len + 2 * width + orig), 0.f);
    std::copy(input.begin(), input.end(), padded.begin() + width);
    const int64_t n = static_cast<int64_t>(std::ceil(static_cast<double>(next * len) / static_cast<double>(orig)));
    const int64_t pos = (static_cast<int64_t>(padded.size()) - taps) / orig + 1;
    std::vector<float> out;
    out.reserve(static_cast<size_t>(pos * next));
    for (int64_t j = 0; j < pos; ++j) {
        const float* x = padded.data() + j * orig;
        for (int64_t p = 0; p < next; ++p) {
            const float* kk = kernel.data() + p * taps;
            float acc = 0.f;
            for (int64_t k = 0; k < taps; ++k) acc += kk[k] * x[k];
            out.push_back(acc);
        }
    }
    out.resize(static_cast<size_t>(std::min<int64_t>(n, static_cast<int64_t>(out.size()))));
    return out;
}

// An in-place radix-2 FFT of n (a power of two) values.
inline void fft(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0);
            for (size_t j = 0; j < len / 2; ++j) {
                const auto u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

// |DFT|^2 of a frame of any length n (direct sums for n not a power of two), bins 0..n / 2.
inline void power_spectrum(const std::vector<double>& frame, std::vector<double>& out) {
    const size_t n = frame.size(), bins = n / 2 + 1;
    out.assign(bins, 0.0);
    if ((n & (n - 1)) == 0) {
        std::vector<std::complex<double>> a(frame.begin(), frame.end());
        fft(a);
        for (size_t k = 0; k < bins; ++k) out[k] = std::norm(a[k]);
        return;
    }
    for (size_t k = 0; k < bins; ++k) {
        double re = 0, im = 0;
        for (size_t t = 0; t < n; ++t) {
            const double a = -2.0 * kPi * static_cast<double>(k * t % n) / static_cast<double>(n);
            re += frame[t] * std::cos(a);
            im += frame[t] * std::sin(a);
        }
        out[k] = re * re + im * im;
    }
}

inline std::vector<float> stft_power(const std::vector<float>& x, size_t n_fft, size_t hop, size_t* frames) {
    const size_t pad = n_fft / 2, n = x.size();
    if (n <= pad) throw std::runtime_error("stft: the signal is shorter than half a window");
    std::vector<double> padded(n + 2 * pad);
    for (size_t i = 0; i < padded.size(); ++i) {
        ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
        if (s < 0) s = -s;
        if (s >= static_cast<ptrdiff_t>(n)) s = 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
        padded[i] = x[static_cast<size_t>(s)];
    }
    std::vector<double> win(n_fft);
    for (size_t i = 0; i < n_fft; ++i) win[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_fft));
    const size_t F = 1 + (padded.size() - n_fft) / hop, bins = n_fft / 2 + 1;
    std::vector<float> out(F * bins);
    std::vector<double> frame(n_fft), p;
    for (size_t f = 0; f < F; ++f) {
        for (size_t i = 0; i < n_fft; ++i) frame[i] = padded[f * hop + i] * win[i];
        power_spectrum(frame, p);
        for (size_t k = 0; k < bins; ++k) out[f * bins + k] = static_cast<float>(p[k]);
    }
    *frames = F;
    return out;
}

inline double hz_to_mel(double f) {
    const double f_sp = 200.0 / 3, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp, logstep = std::log(6.4) / 27.0;
    return f < min_log_hz ? f / f_sp : min_log_mel + std::log(f / min_log_hz) / logstep;
}

inline double mel_to_hz(double m) {
    const double f_sp = 200.0 / 3, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp, logstep = std::log(6.4) / 27.0;
    return m < min_log_mel ? f_sp * m : min_log_hz * std::exp(logstep * (m - min_log_mel));
}

inline std::vector<float> mel_filters(int sample_rate, size_t n_fft, size_t mels, double fmin = 0.0, double fmax = -1.0) {
    if (fmax < 0) fmax = sample_rate / 2.0;
    const size_t bins = n_fft / 2 + 1;
    std::vector<double> fft_hz(bins), mel_hz(mels + 2);
    for (size_t k = 0; k < bins; ++k) fft_hz[k] = static_cast<double>(k) * sample_rate / static_cast<double>(n_fft);
    const double m0 = hz_to_mel(fmin), m1 = hz_to_mel(fmax);
    for (size_t i = 0; i < mels + 2; ++i) mel_hz[i] = mel_to_hz(m0 + (m1 - m0) * static_cast<double>(i) / static_cast<double>(mels + 1));
    std::vector<float> w(mels * bins, 0.f);
    for (size_t m = 0; m < mels; ++m) {
        const double lo = mel_hz[m], c = mel_hz[m + 1], hi = mel_hz[m + 2], enorm = 2.0 / (hi - lo);
        for (size_t k = 0; k < bins; ++k) {
            const double up = (fft_hz[k] - lo) / (c - lo), down = (hi - fft_hz[k]) / (hi - c);
            w[m * bins + k] = static_cast<float>(std::max(0.0, std::min(up, down)) * enorm);
        }
    }
    return w;
}

inline std::vector<float> whisper_log_mel(const std::vector<float>& audio16, size_t mels, size_t* frames) {
    constexpr size_t n_fft = 400, hop = 160;
    size_t F = 0;
    const std::vector<float> p = stft_power(audio16, n_fft, hop, &F);
    const size_t bins = n_fft / 2 + 1, T = F - 1;
    const std::vector<float> fb = mel_filters(16000, n_fft, mels);
    std::vector<float> out(mels * T);
    float mx = -1e30f;
    for (size_t m = 0; m < mels; ++m)
        for (size_t t = 0; t < T; ++t) {
            double s = 0;
            for (size_t k = 0; k < bins; ++k) s += static_cast<double>(fb[m * bins + k]) * p[t * bins + k];
            const float v = static_cast<float>(std::log10(std::max(s, 1e-10)));
            out[m * T + t] = v;
            mx = std::max(mx, v);
        }
    for (float& v : out) v = (std::max(v, mx - 8.f) + 4.f) / 4.f;
    *frames = T;
    return out;
}

}  // namespace open_diffusion::audio

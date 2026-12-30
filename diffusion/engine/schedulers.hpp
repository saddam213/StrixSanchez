// The sigmas of a scheduler that is not the model's own, after stable-diffusion.cpp's denoiser.hpp (*Scheduler).
// Each is a function of the model's own time-to-sigma map, so that each model's shift stays in effect: `dense` holds
// the model's sigmas at 1000 steps (dense[0] its first, dense[1000] = 0). sd.cpp's flow denoiser maps its time t
// (0..999, 999 the most noise) to shift((t + 1) / 1000), which is our dense[999 - t]; its sigma_max and sigma_min,
// which Karras, exponential, KL-optimal and bong tangent are defined on, are dense[0] and dense[999]. Every list has
// steps + 1 values, descending from dense[0], the last 0.
#pragma once

#include "sampling.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace open_diffusion::sampling {

// The model's sigma at position `at` (0..dense.size() - 1, fractional) of its dense map, linear between points.
inline float dense_at(const Vec& dense, double at) {
    const size_t j = std::min(static_cast<size_t>(at), dense.size() - 2);
    return static_cast<float>(dense[j] + (at - static_cast<double>(j)) * (dense[j + 1] - dense[j]));
}

// The model's sigma at sd.cpp's flow time t, 0..999.
inline float at_time(const Vec& dense, double t) { return dense_at(dense, 999.0 - std::clamp(t, 0.0, 999.0)); }

// The sigmas of `steps` steps at smoothstep-spaced times (SmoothStepScheduler; t continuous, over the whole map).
inline Vec smoothstep(const Vec& dense, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    const double last = static_cast<double>(dense.size() - 1);
    for (int i = 0; i < steps; ++i) {
        const double u = static_cast<double>(i) / steps;
        out[i] = dense_at(dense, u * u * (3.0 - 2.0 * u) * last);
    }
    return out;
}

// DiscreteScheduler: t = linspace(999, 0, steps).
inline Vec discrete(const Vec& dense, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    for (int i = 0; i < steps; ++i) out[i] = at_time(dense, steps == 1 ? 999.0 : 999.0 - 999.0 * i / (steps - 1));
    return out;
}

// SGMUniformScheduler: t = linspace(999, 0, steps + 1), the last dropped.
inline Vec sgm_uniform(const Vec& dense, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    for (int i = 0; i < steps; ++i) out[i] = at_time(dense, 999.0 - 999.0 * i / steps);
    return out;
}

// SimpleScheduler: every 1000 / steps-th of the 1000 times from the last, t = 999 - floor(i 1000 / steps).
inline Vec simple(const Vec& dense, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    const float factor = 1000.f / static_cast<float>(steps);
    for (int i = 0; i < steps; ++i) out[i] = at_time(dense, std::max(0, 999 - static_cast<int>(i * factor)));
    return out;
}

// LCMScheduler: LCM's 50 training steps, t = (50 - floor(50 i / steps)) 20 - 1.
inline Vec lcm_times(const Vec& dense, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    for (int i = 0; i < steps; ++i) out[i] = at_time(dense, (50 - (i * 50) / steps) * 20 - 1);
    return out;
}

// KarrasScheduler: (max^(1/7) + i / (n - 1) (min^(1/7) - max^(1/7)))^7, Karras et al. 2022 eq. 5, on the flow sigmas.
inline Vec karras(float lo, float hi, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    const float rho = 7.f, a = std::pow(hi, 1.f / rho), b = std::pow(std::max(lo, 1e-6f), 1.f / rho);
    for (int i = 0; i < steps; ++i) out[i] = std::pow(a + (steps == 1 ? 0.f : static_cast<float>(i) / (steps - 1)) * (b - a), rho);
    return out;
}

// ExponentialScheduler: log-linear from sigma max to sigma min.
inline Vec exponential(float lo, float hi, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    const float a = std::log(hi), b = std::log(lo);
    for (int i = 0; i < steps; ++i) out[i] = std::exp(a - (steps == 1 ? 0.f : (a - b) * i / (steps - 1)));
    return out;
}

// KLOptimalScheduler: tan of the angle linear from atan(max) to atan(min).
inline Vec kl_optimal(float lo, float hi, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    const float a = std::atan(std::max(lo, 1e-6f)), b = std::atan(hi);
    for (int i = 0; i < steps; ++i) {
        const float t = steps == 1 ? 0.f : static_cast<float>(i) / (steps - 1);
        out[i] = steps == 1 ? hi : std::tan(t * a + (1.0f - t) * b);
    }
    return out;
}

// BongTangentScheduler: two arctangent curves, sigma max to the middle and the middle to sigma min, pivot 0.6, slope
// 0.2 at 40 steps.
inline Vec bong_curve(int steps, float slope, float pivot, float start, float end) {
    const float pi = 3.14159265358979323846f;
    const auto at = [&](float x) { return ((2.0f / pi) * std::atan(-slope * (x - pivot)) + 1.0f) * 0.5f; };
    Vec out;
    const float smax = at(0.0f), smin = at(static_cast<float>(steps - 1)), range = smax - smin;
    for (int x = 0; x < steps; ++x) {
        if (std::fabs(range) < 1e-8f) out.push_back(steps == 1 ? start : start + (end - start) * x / (steps - 1));
        else out.push_back((at(static_cast<float>(x)) - smin) / range * (start - end) + end);
    }
    return out;
}

inline Vec bong_tangent(float lo, float hi, int steps) {
    if (steps == 1) return {hi, 0.0f};               // sd.cpp's curves would start the one step at the middle
    const int n = steps + 2, midpoint = static_cast<int>((n * 0.6f + n * 0.6f) * 0.5f), pivot = static_cast<int>(n * 0.6f);
    const float slope = 0.2f / (n / 40.0f), middle = lo + (hi - lo) * 0.5f;
    const int len2 = n - midpoint, len1 = n - len2;
    Vec out = bong_curve(len1, slope, static_cast<float>(pivot), hi, middle);
    const Vec second = bong_curve(len2, slope, static_cast<float>(pivot - len1), middle, lo);
    if (!out.empty()) out.pop_back();
    out.insert(out.end(), second.begin(), second.end());
    out.resize(static_cast<size_t>(steps) + 1, lo);
    out[steps] = 0.0f;
    return out;
}

inline double log_beta(double a, double b) { return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b); }

// The regularised incomplete beta function by its continued fraction (Lentz), as sd.cpp's incbeta.
inline double incbeta(double x, double a, double b) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double tiny = 1e-30;
    const auto guard = [&](double d) { return std::abs(d) < tiny ? tiny : d; };
    double c = 1.0, d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0)), h = d;
    for (int m = 1; m <= 200; ++m) {
        double aa = m * (b - m) * x / ((a - 1.0 + 2 * m) * (a + 2 * m));
        d = 1.0 / guard(1.0 + aa * d);
        c = guard(1.0 + aa / c);
        h *= d * c;
        aa = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1.0 + 2 * m));
        d = 1.0 / guard(1.0 + aa * d);
        c = guard(1.0 + aa / c);
        h *= d * c;
        if (std::abs(d * c - 1.0) < 3.0e-7) break;
    }
    return std::exp(a * std::log(x) + b * std::log(1.0 - x) - log_beta(a, b)) / a * h;
}

inline double beta_cdf(double x, double a, double b) {
    if (x <= 0.0 || x >= 1.0) return x <= 0.0 ? 0.0 : 1.0;
    return x < (a + 1.0) / (a + b + 2.0) ? incbeta(x, a, b) : 1.0 - incbeta(1.0 - x, b, a);
}

// The quantile by Newton's method from 0.5 (sd.cpp's beta_ppf).
inline double beta_ppf(double u, double a, double b) {
    double x = 0.5;
    for (int i = 0; i < 30; ++i) {
        const double f = beta_cdf(x, a, b) - u;
        if (std::abs(f) < 1e-10) break;
        x -= f / std::exp((a - 1.0) * std::log(x) + (b - 1.0) * std::log(1.0 - x) - log_beta(a, b));
        x = std::clamp(x, 1e-10, 1.0 - 1e-10);
    }
    return x;
}

// BetaScheduler (alpha = beta = 0.6): t = 999 ppf(1 - i / steps) of the Beta distribution. sd.cpp rounds t and drops
// repeats, which can leave fewer steps than asked; here t stays continuous.
inline Vec beta(const Vec& dense, int steps) {
    Vec out(static_cast<size_t>(steps) + 1, 0.f);
    for (int i = 0; i < steps; ++i)
        out[i] = at_time(dense, i == 0 ? 999.0 : beta_ppf(1.0 - static_cast<double>(i) / steps, 0.6, 0.6) * 999.0);
    return out;
}

// The sigmas of `steps` steps by `scheduler` (not the default), from the model's dense map.
inline Vec scheduler_sigmas(int scheduler, const Vec& dense, int steps) {
    if (dense.size() < 1001) throw std::runtime_error("the scheduler needs the model's sigmas at 1000 steps");
    const float hi = dense[0], lo = dense[999];
    switch (scheduler) {
    case kSmoothstep: return smoothstep(dense, steps);
    case kDiscrete: return discrete(dense, steps);
    case kKarras: return karras(lo, hi, steps);
    case kExponential: return exponential(lo, hi, steps);
    case kSgmUniform: return sgm_uniform(dense, steps);
    case kSimple: return simple(dense, steps);
    case kKlOptimal: return kl_optimal(lo, hi, steps);
    case kLcmTimes: return lcm_times(dense, steps);
    case kBongTangent: return bong_tangent(lo, hi, steps);
    case kBeta: return beta(dense, steps);
    default: throw std::runtime_error("Unknown scheduler " + std::to_string(scheduler));
    }
}

}  // namespace open_diffusion::sampling

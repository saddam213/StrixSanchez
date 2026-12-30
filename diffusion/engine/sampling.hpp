// Sampling on the host: the update of the latents from the velocity the NPU computed, by the sampler asked for (and
// the guidance of a step). Every model here is a flow model: x = (1 - s) x0 + s n, v = n - x0, sigma s from 1 to 0.
// The samplers follow stable-diffusion.cpp's denoiser.hpp (sample_*), whose denoised D = x - s v and derivative
// d = (x - D) / s = v make its ODE dx/ds = d ours exactly; where its noise does not keep the flow marginal
// (1 - s) x0 + s n the flow form is used and the function says so. The sigmas of the schedulers: schedulers.hpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace open_diffusion::sampling {

// StrixFlow.h's SF_SAMPLER_* and SF_SCHEDULER_*
enum Sampler {
    kDefaultSampler = 0, kEuler, kDpmpp2m, kEulerA, kHeun, kDpm2, kDpmpp2sA, kDpmpp2mV2, kIpndm, kIpndmV, kLcm, kTcd,
    kResMultistep, kRes2s, kErSde, kEulerCfgpp, kEulerACfgpp, kEulerGe, kDpmpp2mSde, kDpmpp2mSdeBt, kLms, kSamplers
};
enum Scheduler {
    kDefaultScheduler = 0, kSmoothstep, kDiscrete, kKarras, kExponential, kSgmUniform, kSimple, kKlOptimal, kLcmTimes,
    kBongTangent, kBeta, kSchedulers
};

using Vec = std::vector<float>;

// The first step an image to image of `strength` runs: the last steps * strength of them (and the one they start
// from), as stable-diffusion.cpp counts them.
inline int first_step(int steps, float strength) {
    const int run = std::min(static_cast<int>(static_cast<float>(steps) * strength), steps - 1);
    return steps - 1 - run;
}

// The velocity of a guided step from the prompt's and the negative prompt's.
inline void guide(Vec& cond, const Vec& negative, float guidance) {
    for (size_t i = 0; i < cond.size(); ++i) cond[i] = negative[i] + guidance * (cond[i] - negative[i]);
}

// Adaptive projected guidance (ACE-Step's apg_forward: momentum -0.75, norm threshold 2.5, eta 0), for velocities of
// [frames, channels]: the difference with a negative momentum, its norm over time limited per channel, and only its
// part orthogonal to the prompt's velocity added. One object guides one song.
class Apg {
public:
    void guide(Vec& cond, const Vec& negative, float guidance, size_t frames, size_t channels) {
        if (cond.size() < frames * channels) throw std::runtime_error("the velocity is shorter than the song");
        average_.resize(frames * channels, 0.f);
        for (size_t i = 0; i < average_.size(); ++i) average_[i] = cond[i] - negative[i] - 0.75f * average_[i];
        for (size_t c = 0; c < channels; ++c) {
            double diff = 0.0, norm = 0.0, dot = 0.0;
            for (size_t i = c; i < average_.size(); i += channels) {
                diff += static_cast<double>(average_[i]) * average_[i];
                norm += static_cast<double>(cond[i]) * cond[i];
                dot += static_cast<double>(average_[i]) * cond[i];
            }
            const double scale = diff > 2.5 * 2.5 ? 2.5 / std::sqrt(diff) : 1.0;
            const double along = norm > 0.0 ? dot / norm : 0.0;
            for (size_t i = c; i < average_.size(); i += channels)
                cond[i] = static_cast<float>(cond[i] + (guidance - 1.0) * scale * (average_[i] - along * cond[i]));
        }
    }

private:
    Vec average_;
};

// ---- Noise ----

// splitmix64's finaliser: a well mixed 64-bit value of z.
inline uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Unit normal values for `key`, counter-based (element pairs by Box-Muller from one mixed word each), so that they
// follow from the key alone: no generator state, and nothing shared with the initial noise's.
inline void normals(uint64_t key, Vec& out) {
    const double two_pi = 6.283185307179586;
    for (size_t i = 0; i < out.size(); i += 2) {
        const uint64_t b = mix64(key ^ mix64(i));
        const double u1 = (static_cast<double>(b >> 40) + 0.5) / 16777216.0, u2 = static_cast<double>(b & 0xFFFFFF) / 16777216.0;
        const double r = std::sqrt(-2.0 * std::log(u1));
        out[i] = static_cast<float>(r * std::cos(two_pi * u2));
        if (i + 1 < out.size()) out[i + 1] = static_cast<float>(r * std::sin(two_pi * u2));
    }
}

// The noise of a stochastic step from s to t, unit normal per value. Either a new draw per call (sd.cpp's
// IIDGaussianNoiseSampler) or, as a Brownian tree (BrownianTreeNoiseSampler, torchsde's BrownianTree), the increment
// (W(t) - W(s)) / sqrt(|s - t|) of one Brownian path over [lo, hi] per seed, found by bisection: more steps then
// refine the same picture.
class Noise {
public:
    explicit Noise(uint64_t seed) : seed_(seed) {}

    void use_brownian_tree(double lo, double hi) {
        tree_ = hi > lo;
        lo_ = lo;
        hi_ = hi;
    }

    // x += scale * the noise of the step from s to t
    void add(Vec& x, float scale, float s, float t) {
        if (!tree_) {
            z_.resize(x.size());
            normals(mix64(seed_ + ++calls_), z_);
            for (size_t i = 0; i < x.size(); ++i) x[i] += scale * z_[i];
            return;
        }
        const double a = std::clamp(static_cast<double>(std::min(s, t)), lo_, hi_);
        const double b = std::clamp(static_cast<double>(std::max(s, t)), lo_, hi_);
        const Vec wa = path(a, x.size());
        const Vec& wb = path(b, x.size());
        const float k = scale / static_cast<float>(std::sqrt(std::max(static_cast<double>(std::abs(s - t)), 1e-12)));
        for (size_t i = 0; i < x.size(); ++i) x[i] += k * (wb[i] - wa[i]);
    }

private:
    static constexpr int kDepth = 16;   // a node every (hi - lo) / 65536, linear between them

    // W(t): W(lo) = 0, W(hi) = sqrt(hi - lo) z, and each midpoint from its interval's ends with the bridge's
    // variance (c - m)(m - a) / (c - a), its normals keyed by the node's place in the tree. The last one is kept: a
    // step's end is the next step's start.
    const Vec& path(double t, size_t n) {
        if (t == last_t_ && w_.size() == n) return w_;
        Vec wa(n, 0.f), wc(n), z(n);
        normals(mix64(seed_), wc);
        const float root = static_cast<float>(std::sqrt(hi_ - lo_));
        for (float& f : wc) f *= root;
        double a = lo_, c = hi_;
        uint64_t node = 1;
        for (int d = 0; d < kDepth && t != a && t != c; ++d) {
            const double m = 0.5 * (a + c);
            const float sd = static_cast<float>(std::sqrt((c - m) * (m - a) / (c - a)));
            normals(mix64(seed_ ^ mix64(node)), z);
            for (size_t i = 0; i < n; ++i) z[i] = 0.5f * (wa[i] + wc[i]) + sd * z[i];
            if (t < m) wc.swap(z), c = m, node = 2 * node;
            else wa.swap(z), a = m, node = 2 * node + 1;
        }
        const float w = t == a ? 0.f : t == c ? 1.f : static_cast<float>((t - a) / (c - a));
        w_.resize(n);
        for (size_t i = 0; i < n; ++i) w_[i] = (1.f - w) * wa[i] + w * wc[i];
        last_t_ = t;
        return w_;
    }

    uint64_t seed_;
    uint64_t calls_ = 0;
    bool tree_ = false;
    double lo_ = 0.0, hi_ = 0.0, last_t_ = -1.0;
    Vec z_, w_;
};

// ---- Shared steps ----

// A flow ancestral step (sd.cpp's get_ancestral_step_flow, ComfyUI's sample_euler_ancestral_RF): move to sigma down
// along the model's direction, then x = alpha x + up n lands on sigma t with the flow's marginal.
struct Ancestral {
    float down, up, alpha;
};

// alpha = (1 - t) / (1 - down), up = t sqrt(1 - (down / t alpha)^2): the renoising from down to t.
inline Ancestral renoise_to(float down, float t) {
    const float denom = 1.0f - down;
    if (denom <= 0.0f) return {t, 0.0f, 1.0f};
    const float alpha = (1.0f - t) / denom;
    const float term = std::clamp((down / t) * alpha, -1.0f, 1.0f);
    return {down, t * std::sqrt(std::max(1.0f - term * term, 0.0f)), alpha};
}

// down = t (1 + (t / s - 1) eta), eta up to 1 (sd.cpp clamps it there: past it the flow step is unstable).
inline Ancestral ancestral_flow(float s, float t, float eta) {
    if (eta <= 0.0f || s <= 0.0f || t <= 0.0f) return {t, 0.0f, 1.0f};
    eta = std::min(eta, 1.0f);
    const float down = std::max(0.0f, std::min(t, t * (1.0f + (t / s - 1.0f) * eta)));
    return renoise_to(down, t);
}

// x moved from s to sigma `to` along v as sd.cpp writes it: r x + (1 - r) D with D = x - s v, r = to / s.
inline void move_to(Vec& x, const Vec& v, float s, float to) {
    const float r = to / s;
    for (size_t i = 0; i < x.size(); ++i) x[i] = r * x[i] + (1.0f - r) * (x[i] - s * v[i]);
}

// x = alpha x + up n, the second half of an ancestral step from s to t.
inline void renoise(Vec& x, const Ancestral& a, Noise& noise, float s, float t) {
    if (a.up <= 0.0f) return;
    for (float& f : x) f *= a.alpha;
    noise.add(x, a.up, s, t);
}

// x = D = x - s v, the model's denoised estimate (the last step of most samplers).
inline void to_denoised(Vec& x, const Vec& v, float s) {
    for (size_t i = 0; i < x.size(); ++i) x[i] -= s * v[i];
}

// phi_1(t) = (e^t - 1) / t and phi_2(t) = (phi_1(t) - 1) / t, by series near 0 (sd.cpp's res samplers).
inline float phi1(float t) { return std::fabs(t) < 1e-6f ? 1.0f + t * 0.5f + (t * t) / 6.0f : (std::exp(t) - 1.0f) / t; }
inline float phi2(float t) { return std::fabs(t) < 1e-6f ? 0.5f + t / 6.0f + (t * t) / 24.0f : (phi1(t) - 1.0f) / t; }

// ---- Samplers ----

// One sampler's rule. A step i goes from sig[i] to sig[i + 1] (sig: the run's sigmas, from the step it starts at, the
// last 0) and evaluates the model at evals(s, t), the first always s. advance() gets evaluation j's latents x (what
// the model saw), its velocity v and, guided, the negative prompt's velocity u (CFG++; null unguided), and leaves in x
// the next evaluation's latents.
class Method {
public:
    virtual ~Method() = default;
    virtual Vec evals(float s, float /*t*/) const { return {s}; }
    virtual void advance(const Vec& sig, int i, int j, Vec& x, const Vec& v, const Vec* u, Noise& noise) = 0;
};

// Euler (sample_euler): x += (t - s) v.
class Euler : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        for (size_t k = 0; k < x.size(); ++k) x[k] += (t - s) * v[k];
    }
};

// DPM-Solver++ (2M) in the flow's lambda = log(alpha / sigma), alpha = 1 - sigma (ComfyUI's dpmpp_2m_sde at eta 0;
// sd.cpp's sample_dpmpp_2m takes lambda = -log sigma): x_t = (t / s) x + alpha_t (1 - e^-h) D', D' = x0 + (x0 - x0')
// h / (2 h') from this step's and the last one's x0. First order on the first step, from sigma 1 and to 0.
class Dpmpp2m : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        // lambda -inf at sigma 1, where the step is Euler's
        const double ls = std::log((1.0 - s) / s), lt = std::log((1.0 - t) / t);
        const bool last = t <= 0.f, two = !x0_.empty() && !last && std::isfinite(l_prev_) && std::isfinite(ls);
        const double h = lt - ls;
        const float c = two ? static_cast<float>(0.5 * h / (ls - l_prev_)) : 0.f;
        const float keep = last ? 0.f : t / s, take = last ? 1.f : static_cast<float>(-(1.0 - t) * std::expm1(-h));
        x0_.resize(x.size());
        for (size_t k = 0; k < x.size(); ++k) {
            const float x0 = x[k] - s * v[k];
            const float d = two ? x0 + c * (x0 - x0_[k]) : x0;
            x[k] = keep * x[k] + take * d;
            x0_[k] = x0;
        }
        l_prev_ = ls;
    }

private:
    Vec x0_;
    double l_prev_ = 0.0;
};

// Euler ancestral (sample_euler_ancestral, flow branch, eta 1); DDIM is this at eta 0, which is Euler.
class EulerA : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise& noise) override {
        const float s = sig[i], t = sig[i + 1];
        if (t == 0.f) return to_denoised(x, v, s);
        const Ancestral a = ancestral_flow(s, t, 1.f);
        move_to(x, v, s, a.down);
        renoise(x, a, noise, s, t);
    }
};

// Heun (sample_heun): Euler to t, then the mean of the two slopes from s; Euler alone on the last step.
class Heun : public Method {
public:
    Vec evals(float s, float t) const override { return t > 0.f ? Vec{s, t} : Vec{s}; }
    void advance(const Vec& sig, int i, int j, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float dt = sig[i + 1] - sig[i];
        if (j == 0) {
            x_ = x;
            d_ = v;
            for (size_t k = 0; k < x.size(); ++k) x[k] += v[k] * dt;
            return;
        }
        for (size_t k = 0; k < x.size(); ++k) x[k] = x_[k] + (d_[k] + v[k]) / 2.0f * dt;
    }

private:
    Vec x_, d_;
};

// DPM2 (sample_dpm2): Euler to the midpoint sqrt(s t) in log sigma, then the whole step with its slope.
inline float dpm2_mid(float s, float t) { return std::exp(0.5f * (std::log(s) + std::log(t))); }

class Dpm2 : public Method {
public:
    Vec evals(float s, float t) const override { return t > 0.f ? Vec{s, dpm2_mid(s, t)} : Vec{s}; }
    void advance(const Vec& sig, int i, int j, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        if (j == 0) {
            const float to = t > 0.f ? dpm2_mid(s, t) : t;
            x_ = x;
            for (size_t k = 0; k < x.size(); ++k) x[k] += v[k] * (to - s);
            return;
        }
        for (size_t k = 0; k < x.size(); ++k) x[k] = x_[k] + v[k] * (t - s);
    }

private:
    Vec x_;
};

// DPM++ 2S ancestral, flow form (sample_dpmpp_2s_ancestral_flow, eta 1): the midpoint sigma_s of s and the
// ancestral down in lambda = log((1 - sigma) / sigma), 1 / (sqrt((1 - s) / s (1 - down) / down) + 1); from there
// the step to down, then renoised to t. One evaluation at sigma 1 (the midpoint is s itself) and on the last step.
inline bool at_one(float s) { return 1.0 - s < 1e-6; }
inline float dpmpp2s_mid(float s, float down) { return 1.0f / (std::sqrt(((1 - s) / s) * ((1 - down) / down)) + 1.0f); }

class Dpmpp2sA : public Method {
public:
    Vec evals(float s, float t) const override {
        if (t == 0.f || at_one(s)) return {s};
        return {s, dpmpp2s_mid(s, ancestral_flow(s, t, 1.f).down)};
    }
    void advance(const Vec& sig, int i, int j, Vec& x, const Vec& v, const Vec*, Noise& noise) override {
        const float s = sig[i], t = sig[i + 1];
        if (t == 0.f) return to_denoised(x, v, s);
        const Ancestral a = ancestral_flow(s, t, 1.f);
        if (j == 0 && at_one(s)) {
            move_to(x, v, s, a.down);
            return renoise(x, a, noise, s, t);
        }
        const float mid = dpmpp2s_mid(s, a.down);
        if (j == 0) {
            x_ = x;
            move_to(x, v, s, mid);                   // u = (mid / s) x + (1 - mid / s) D
            return;
        }
        // x = (down / s) x_s + (1 - down / s) D(u)
        const float r = a.down / s;
        for (size_t k = 0; k < x.size(); ++k) x[k] = x_[k] * r + (x[k] - mid * v[k]) * (1.0f - r);
        renoise(x, a, noise, s, t);
    }

private:
    Vec x_;
};

// DPM++ 2M v2 (sample_dpmpp_2m_v2), as sd.cpp writes it in lambda = -log sigma: 2M with r = h_max / h_min of this and
// the last step and the step's factor e^-(mean of the two h).
class Dpmpp2mV2 : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        const float ts = -std::log(s), tn = -std::log(t), h = tn - ts, a = t / s;
        float b = std::exp(-h) - 1.f, c = 0.f;
        if (i > 0 && t != 0.f) {
            const float h_last = ts + std::log(sig[i - 1]);
            const float h_min = std::min(h_last, h), h_max = std::max(h_last, h);
            c = 1.f / (2.f * (h_max / h_min));
            b = std::exp(-(h_max + h_min) / 2.f) - 1.f;
        }
        old_.resize(x.size());
        for (size_t k = 0; k < x.size(); ++k) {
            const float d = x[k] - s * v[k];
            x[k] = a * x[k] - b * ((1.f + c) * d - c * old_[k]);
            old_[k] = d;
        }
    }

private:
    Vec old_;
};

// iPNDM (sample_ipndm) and its variable-step form (sample_ipndm_v): Adams-Bashforth on v from the last up to three
// steps' slopes, order rising with the steps run.
class Ipndm : public Method {
public:
    explicit Ipndm(bool variable) : variable_(variable) {}
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], dt = sig[i + 1] - s;
        const int order = std::min(4, i + 1);
        const size_t n = hist_.size();
        const float r = variable_ && i > 0 ? dt / (s - sig[i - 1]) : 1.f;
        for (size_t k = 0; k < x.size(); ++k) {
            float d = v[k];
            if (order == 2 && variable_) d = ((2.f + r) * v[k] - r * hist_[n - 1][k]) / 2.f;
            else if (order == 2) d = (3.f * v[k] - hist_[n - 1][k]) / 2.f;
            else if (order == 3) d = (23.f * v[k] - 16.f * hist_[n - 1][k] + 5.f * hist_[n - 2][k]) / 12.f;
            else if (order == 4)
                d = (55.f * v[k] - 59.f * hist_[n - 1][k] + 37.f * hist_[n - 2][k] - 9.f * hist_[n - 3][k]) / 24.f;
            x[k] += d * dt;
        }
        if (hist_.size() == 3) hist_.erase(hist_.begin());
        hist_.push_back(v);
    }

private:
    bool variable_;
    std::vector<Vec> hist_;
};

// LCM (sample_lcm, flow branch): x = D, renoised to t: (1 - t) D + t n.
class Lcm : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise& noise) override {
        const float s = sig[i], t = sig[i + 1];
        to_denoised(x, v, s);
        if (t <= 0.f) return;
        for (float& f : x) f *= 1.f - t;
        noise.add(x, t, s, t);
    }
};

// TCD in flow form. sd.cpp's sample_tcd reads SD 1.x's alphas_cumprod, which flow sigmas do not have; its rule is
// to denoise to the earlier time floor((1 - gamma) t) and renoise to t, here sigma (1 - gamma) t (flow time is 1000
// sigma), then the flow renoising. gamma 0.3 as TCD's own default (at 0 it is Euler).
class Tcd : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise& noise) override {
        const float s = sig[i], t = sig[i + 1];
        if (t == 0.f) return to_denoised(x, v, s);
        const Ancestral a = renoise_to((1.f - kGamma) * t, t);
        move_to(x, v, s, a.down);
        renoise(x, a, noise, s, t);
    }

private:
    static constexpr float kGamma = 0.3f;
};

// RES multistep (sample_res_multistep, eta 0): the exponential integrator in lambda = -log sigma with the last
// step's D, b1 = phi1(-h) - phi2(-h) / c2, b2 = phi2(-h) / c2; Euler on the first step and to 0.
class ResMultistep : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        old_.resize(x.size());
        if (t == 0.f || i == 0) {
            for (size_t k = 0; k < x.size(); ++k) {
                old_[k] = x[k] - s * v[k];
                x[k] += v[k] * (t - s);
            }
            return;
        }
        // the last step's down is its t, this step's s (eta 0)
        const float ts = -std::log(s), t_next = -std::log(t), t_prev = -std::log(sig[i - 1]);
        const float h = t_next - ts, c2 = (t_prev - ts) / h;
        float b1 = phi1(-h) - phi2(-h) / c2, b2 = phi2(-h) / c2;
        if (!std::isfinite(b1)) b1 = 0.f;
        if (!std::isfinite(b2)) b2 = 0.f;
        const float e = std::exp(-h);
        for (size_t k = 0; k < x.size(); ++k) {
            const float d = x[k] - s * v[k];
            x[k] = e * x[k] + h * (b1 * d + b2 * old_[k]);
            old_[k] = d;
        }
    }

private:
    Vec old_;
};

// RES 2S (sample_res_2s, eta 0): a second evaluation at c2 = 1/2 of the step in lambda = -log sigma
// (exp(-(t + h / 2)) = sqrt(s t)), x = x0 + h (b1 eps1 + b2 eps2) with eps = D - x0. D on the last step.
class Res2s : public Method {
public:
    Vec evals(float s, float t) const override {
        if (t == 0.f) return {s};
        const float ts = -std::log(s), h = -std::log(t) - ts;
        return {s, std::exp(-(ts + h * 0.5f))};
    }
    void advance(const Vec& sig, int i, int j, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        if (t == 0.f) return to_denoised(x, v, s);
        const float ts = -std::log(s), h = -std::log(t) - ts, mid = std::exp(-(ts + h * 0.5f));
        if (j == 0) {
            const float a21 = 0.5f * phi1(-h * 0.5f);
            x_ = x;
            eps_.resize(x.size());
            for (size_t k = 0; k < x.size(); ++k) {
                eps_[k] = -s * v[k];                 // D - x0
                x[k] = x_[k] + eps_[k] * (h * a21);
            }
            return;
        }
        const float b2 = phi2(-h) / 0.5f, b1 = phi1(-h) - b2;
        for (size_t k = 0; k < x.size(); ++k) x[k] = x_[k] + h * (b1 * eps_[k] + b2 * (x[k] - mid * v[k] - x_[k]));
    }

private:
    Vec x_, eps_;
};

// ER-SDE (sample_er_sde, flow branch, noise scale 1): lambda = s / (1 - s), alpha = 1 - s, the noise scaler
// x (e^(x^0.3) + 10), up to third order from the last two steps' D with the 200-point integrals of sd.cpp.
class ErSde : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise& noise) override {
        if (lambda_.empty())
            for (float s : sig) lambda_.push_back(clamped(s) / std::max(1.0f - clamped(s), 1e-6f));
        const float s = sig[i], t = sig[i + 1];
        Vec d(x.size());
        for (size_t k = 0; k < x.size(); ++k) d[k] = x[k] - s * v[k];
        if (t == 0.f) {
            x = d;
            old_ = std::move(d);
            return;
        }
        const int stage = std::min(3, i + 1);
        const float ls = lambda_[i], lt = lambda_[i + 1];
        const float alpha_s = 1.0f - clamped(s), alpha_t = 1.0f - clamped(t);
        const float scaled_s = scaler(ls), scaled_t = scaler(lt);
        const float r_alpha = alpha_s > 0.0f ? alpha_t / alpha_s : 0.0f, r = scaled_s > 0.0f ? scaled_t / scaled_s : 0.0f;
        for (size_t k = 0; k < x.size(); ++k) x[k] = r_alpha * r * x[k] + alpha_t * (1.0f - r) * d[k];
        if (stage >= 2 && !old_.empty()) {
            const float dt = lt - ls, step = -dt / 200.0f;
            float sum = 0.0f, sum_u = 0.0f;
            for (int p = 0; p < 200; ++p) {
                const float at = lt + p * step, sc = scaler(at);
                if (sc <= 0.0f) continue;
                sum += 1.0f / sc;
                if (stage >= 3 && !old_d_.empty()) sum_u += (at - ls) / sc;
            }
            sum *= step;
            const float denom_d = ls - lambda_[i - 1];
            if (std::fabs(denom_d) > 1e-12f) {
                const float coeff_d = alpha_t * (dt + sum * scaled_t);
                Vec dd(x.size());
                for (size_t k = 0; k < x.size(); ++k) {
                    dd[k] = (d[k] - old_[k]) / denom_d;
                    x[k] += coeff_d * dd[k];
                }
                const float denom_u = stage >= 3 && !old_d_.empty() ? (ls - lambda_[i - 2]) * 0.5f : 0.f;
                if (std::fabs(denom_u) > 1e-12f) {
                    const float coeff_u = alpha_t * (0.5f * dt * dt + sum_u * step * scaled_t);
                    for (size_t k = 0; k < x.size(); ++k) x[k] += coeff_u * ((dd[k] - old_d_[k]) / denom_u);
                }
                old_d_ = std::move(dd);
            }
        }
        const float sq = lt * lt - ls * ls * r * r;
        if (sq > 0.0f) noise.add(x, alpha_t * std::sqrt(sq), s, t);
        old_ = std::move(d);
    }

private:
    static float clamped(float s) { return std::min(std::max(s, 1e-6f), 1.0f - 1e-4f); }
    static float scaler(float x) {
        x = std::max(x, 0.0f);
        return x * (std::exp(std::pow(x, 0.3f)) + 10.0f);
    }
    Vec lambda_, old_, old_d_;
};

// Euler CFG++ (sample_euler_cfg_pp): x = D + t u, the guided D and the negative prompt's velocity. Unguided u is v
// and this is Euler.
class EulerCfgpp : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec* u, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        const Vec& w = u ? *u : v;
        for (size_t k = 0; k < x.size(); ++k) x[k] = (x[k] - s * v[k]) + t * w[k];
    }
};

// Euler ancestral CFG++ (sample_euler_ancestral_cfg_pp, eta 1) in flow form: sd.cpp takes the VE ancestral step
// (down^2 + up^2 = t^2, no alpha) for every model, which leaves x0's weight at 1 - down; here x = alpha (D + down u)
// + up n.
class EulerACfgpp : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec* u, Noise& noise) override {
        const float s = sig[i], t = sig[i + 1];
        if (t == 0.f) return to_denoised(x, v, s);
        const Vec& w = u ? *u : v;
        const Ancestral a = ancestral_flow(s, t, 1.f);
        for (size_t k = 0; k < x.size(); ++k) x[k] = (x[k] - s * v[k]) + a.down * w[k];
        renoise(x, a, noise, s, t);
    }
};

// Gradient estimation (sample_gradient_estimation, eta 0, gamma 2): Euler along gamma v + (1 - gamma) v_last.
class EulerGe : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const float s = sig[i], t = sig[i + 1];
        if (t == 0.f) return to_denoised(x, v, s);
        const float dt = t - s;
        for (size_t k = 0; k < x.size(); ++k) x[k] += (old_.empty() ? v[k] : v[k] * 2.0f + old_[k] * (1.0f - 2.0f)) * dt;
        old_ = v;
    }

private:
    Vec old_;
};

// DPM++ 2M SDE, midpoint, eta 1, in the flow's lambda = log((1 - s) / s) with alpha_t = 1 - t (ComfyUI's
// sample_dpmpp_2m_sde): x = (t / s) e^(-eta h) x + alpha_t (1 - e^-(1 + eta) h) (D + (D - D') / (2 r)) + t
// sqrt(1 - e^(-2 eta h)) n. sd.cpp's sample_dpmpp_2m_sde is the VE form (lambda = -log s, no alpha_t), whose noise
// over-noises a flow model. At sigma 1 (lambda -inf) the step is (1 - t) D + t n; D on the last step.
class Dpmpp2mSde : public Method {
public:
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise& noise) override {
        const float s = sig[i], t = sig[i + 1];
        Vec d(x.size());
        for (size_t k = 0; k < x.size(); ++k) d[k] = x[k] - s * v[k];
        if (t == 0.f) {
            x = d;
        } else {
            const double h = std::log((1.0 - t) / t) - std::log((1.0 - s) / s);
            const bool finite = std::isfinite(h);
            const float keep = finite ? static_cast<float>(t / s * std::exp(-h)) : 0.f;
            const float take = finite ? static_cast<float>(-(1.0 - t) * std::expm1(-2.0 * h)) : 1.f - t;
            const float c = finite && !old_.empty() && std::isfinite(h_last_) ? static_cast<float>(0.5 * h / h_last_) : 0.f;
            old_.resize(x.size());
            for (size_t k = 0; k < x.size(); ++k) x[k] = keep * x[k] + take * (d[k] + c * (d[k] - old_[k]));
            noise.add(x, finite ? static_cast<float>(t * std::sqrt(-std::expm1(-2.0 * h))) : t, s, t);
            h_last_ = h;
        }
        old_ = std::move(d);
    }

private:
    Vec old_;
    double h_last_ = 0.0;
};

// Linear multistep (sample_lms, order 4): x += sum_j c_j d_j, c_j the integral over the step of the Lagrange basis on
// the last steps' sigmas (1000-point midpoint rule). sd.cpp's "history shift" (its default 1) takes the slopes one
// step later in the history (the last one for two terms): shift 0 is k-diffusion's LMS.
class Lms : public Method {
public:
    explicit Lms(int shift = 1) : shift_(shift) {}
    void advance(const Vec& sig, int i, int, Vec& x, const Vec& v, const Vec*, Noise&) override {
        const int steps = static_cast<int>(sig.size()) - 1, max_order = std::min(4, steps), order = std::min(max_order, i + 1);
        float c[4] = {};
        for (int j = 0; j < order; ++j) c[j] = coeff(sig, order, i, j);
        for (size_t k = 0; k < x.size(); ++k) x[k] += v[k] * c[0];
        if (max_order <= 1) return;
        const int size_p1 = static_cast<int>(hist_.size()) + 1, top = static_cast<int>(hist_.size()) - 1;
        if (i > 0)
            for (int j = 2; j <= order; ++j)
                for (size_t k = 0; k < x.size(); ++k) x[k] += hist_[std::min(top, size_p1 - j + shift_)][k] * c[j - 1];
        if (size_p1 == max_order) hist_.erase(hist_.begin());
        hist_.push_back(v);
    }

private:
    static float coeff(const Vec& sig, int order, int m, int j) {
        const float a = sig[m], dx = (sig[m + 1] - a) / 1000.f, s = sig[m - j], b0 = a + 0.5f * dx;
        float sum = 0.0f;
        for (int h = 0; h < 1000; ++h) {
            const float b = h * dx + b0;
            float prod = 1.0f;
            for (int k = 0; k < order; ++k)
                if (k != j) prod *= (b - sig[m - k]) / (s - sig[m - k]);
            sum += prod;
        }
        return sum * dx;
    }
    int shift_;
    std::vector<Vec> hist_;
};

inline std::unique_ptr<Method> make_method(int sampler) {
    switch (sampler) {
    case kDpmpp2m: return std::make_unique<Dpmpp2m>();
    case kEulerA: return std::make_unique<EulerA>();
    case kHeun: return std::make_unique<Heun>();
    case kDpm2: return std::make_unique<Dpm2>();
    case kDpmpp2sA: return std::make_unique<Dpmpp2sA>();
    case kDpmpp2mV2: return std::make_unique<Dpmpp2mV2>();
    case kIpndm: return std::make_unique<Ipndm>(false);
    case kIpndmV: return std::make_unique<Ipndm>(true);
    case kLcm: return std::make_unique<Lcm>();
    case kTcd: return std::make_unique<Tcd>();
    case kResMultistep: return std::make_unique<ResMultistep>();
    case kRes2s: return std::make_unique<Res2s>();
    case kErSde: return std::make_unique<ErSde>();
    case kEulerCfgpp: return std::make_unique<EulerCfgpp>();
    case kEulerACfgpp: return std::make_unique<EulerACfgpp>();
    case kEulerGe: return std::make_unique<EulerGe>();
    case kDpmpp2mSde:
    case kDpmpp2mSdeBt: return std::make_unique<Dpmpp2mSde>();
    case kLms: return std::make_unique<Lms>(0);   // k-diffusion's: sd.cpp's shifted history oversaturates here
    default: return std::make_unique<Euler>();
    }
}

// Whether a sampler evaluates the model more than once in a step (it then needs the modulation of sigmas between
// the steps', which a model distilled to a fixed grid does not have).
inline bool multi_eval(int sampler) { return make_method(sampler)->evals(0.5f, 0.25f).size() > 1; }

// The sigmas the model is evaluated at, every step's in order, and the last step's end (0): the list the modulation
// and DT tables are made for, as a step list is for one evaluation a step.
inline Vec eval_sigmas(int sampler, const Vec& sig) {
    const auto m = make_method(sampler);
    Vec out;
    for (size_t i = 0; i + 1 < sig.size(); ++i)
        for (float s : m->evals(sig[i], sig[i + 1])) out.push_back(s);
    out.push_back(sig.back());
    return out;
}

// One run of a sampler over sig (the run's step sigmas, from the step it starts at, the last 0): the evaluation it
// needs next, and advance() with its velocity. seed: the noise's (stochastic samplers), from the run's.
class Stepper {
public:
    Stepper(int sampler, Vec sig, uint64_t seed) : method_(make_method(sampler)), sig_(std::move(sig)), noise_(seed) {
        if (sampler == kDpmpp2mSdeBt) {
            // the tree spans the run's positive sigmas, as sd.cpp's make_noise_sampler
            float lo = 0.f, hi = 0.f;
            for (float s : sig_)
                if (s > 0.f) lo = lo > 0.f ? std::min(lo, s) : s, hi = std::max(hi, s);
            noise_.use_brownian_tree(lo, hi);
        }
        begin_step();
    }

    bool done() const { return i_ + 1 >= static_cast<int>(sig_.size()); }
    int step() const { return i_; }
    bool first() const { return j_ == 0; }
    float sigma() const { return evals_[j_]; }

    // The velocity at sigma() of the latents x: x becomes the next evaluation's. u: the negative prompt's (guided).
    void advance(Vec& x, const Vec& v, const Vec* u) {
        method_->advance(sig_, i_, j_, x, v, u, noise_);
        if (++j_ < static_cast<int>(evals_.size())) return;
        ++i_;
        j_ = 0;
        begin_step();
    }

private:
    void begin_step() {
        if (!done()) evals_ = method_->evals(sig_[i_], sig_[i_ + 1]);
    }

    std::unique_ptr<Method> method_;
    Vec sig_;
    Noise noise_;
    Vec evals_;
    int i_ = 0, j_ = 0;
};

}  // namespace open_diffusion::sampling

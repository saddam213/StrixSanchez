// Qwen-Image 2.1: what the host computes for a step count, the counterpart of kernels/open_kernels/qwen21_pipeline.py's
// qwen21_sigmas and mod_vectors / qwen21_mod_params (its DT is anima::dt_params).
//
// One modulation serves every block: the time embedding of the step's timestep (an MLP of its sinusoid, no biases), its
// SiLU through one Linear to (scale1, gate1, scale2, gate2) and through another to the final norm's scale, each output
// rounded to bf16 as the bf16 model has it, the gates as tanh(gate). The text is modulated at t = 0 ("causal
// condition"): its runs are the same every step. MOD holds one slot of six vectors per run of the bundle's mod "runs",
// each a list of vector names ("zero" a zero shift).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "schedule.hpp"
#include "zimage.hpp"

namespace open_diffusion::qwen21 {

inline float bf16_round(float x) {
    const uint32_t bits = static_cast<uint32_t>(schedule::bf16_bits(x)) << 16;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

// The pipeline's sigmas with the terminal 0 appended: its sample_sigmas for their own count, else its fallback
// linspace(1, 1 / steps, steps) (numpy's, in double, then float32; the scheduler's shift is 1).
inline std::vector<float> sigmas(int steps, const nlohmann::json& sample) {
    std::vector<float> s(static_cast<size_t>(steps) + 1, 0.f);
    if (static_cast<int>(sample.size()) == steps) {
        for (int i = 0; i < steps; ++i) s[i] = static_cast<float>(sample[i].get<double>());
        return s;
    }
    for (int i = 0; i < steps; ++i) {
        const double step = steps > 1 ? (1.0 / steps - 1.0) / (steps - 1) : 0.0;
        s[i] = static_cast<float>(i == steps - 1 && steps > 1 ? 1.0 / steps : 1.0 + step * i);
    }
    return s;
}

// The base checkpoint's sigmas (Qwen-Image-2.1 has no sample_sigmas): linspace(1, 1 / steps, steps) through the
// exponential shift at mu = calculate_shift of the image's tokens (latents.shape[1]), stretched so the last is the
// scheduler's shift_terminal (0.02), terminal 0 appended. bundle.json's "scheduler" "dynamic_shift" holds [base_seq,
// max_seq, base_shift, max_shift] (256, 8192, 0.5, 0.9) and "shift_terminal"; the sigmas follow (steps, tokens).
inline std::vector<float> dynamic_sigmas(int steps, int tokens, const nlohmann::json& sch) {
    const auto& d = sch.at("dynamic_shift");
    auto s = schedule::shifted_sigmas(steps, schedule::calculate_shift(tokens, d[0].get<double>(), d[1].get<double>(),
                                                                       d[2].get<double>(), d[3].get<double>()));
    if (sch.contains("shift_terminal")) schedule::stretch_to_terminal(s, sch.at("shift_terminal").get<double>());
    return s;
}

// The transformer's timestep: bf16(bf16(float32(sigma * 1000)) / 1000).
inline float model_time(float sigma) { return bf16_round(bf16_round(sigma * 1000.f) / 1000.f); }

// bf16(cos | sin of float32(1000 t) f_i), f_i = exp(-ln(1e4) i / 128) in float32.
inline std::vector<float> time_features(float t, size_t dim = 256) {
    const size_t half = dim / 2;
    std::vector<float> f(dim);
    const float lg = static_cast<float>(-std::log(10000.0)), tt = 1000.f * t;
    for (size_t i = 0; i < half; ++i) {
        const float freq = std::exp(lg * static_cast<float>(i) / static_cast<float>(half));
        const float a = tt * freq;
        f[i] = bf16_round(std::cos(a));
        f[half + i] = bf16_round(std::sin(a));
    }
    return f;
}

inline void bf16_round_all(std::vector<float>& v) {
    for (float& x : v) x = bf16_round(x);
}

// The modulation of timestep t: {"s1", "g1", "s2", "g2", "so", "zero"}, bf16 values, the gates tanh.
inline std::map<std::string, std::vector<float>> mod_vectors(const zimage::HostTensors& host, float t, size_t el) {
    const std::string p = "time_text_embed.timestep_embedder.";
    const std::vector<float> zero(4 * el, 0.f);
    std::vector<float> h = zimage::linear(time_features(t), host.get(p + "linear_1.weight", el * 256), zero.data(), el);
    bf16_round_all(h);
    zimage::silu(h);
    bf16_round_all(h);
    std::vector<float> temb = zimage::linear(h, host.get(p + "linear_2.weight", el * el), zero.data(), el);
    bf16_round_all(temb);
    zimage::silu(temb);
    bf16_round_all(temb);
    std::vector<float> mod = zimage::linear(temb, host.get("modulation.1.weight", 4 * el * el), zero.data(), 4 * el);
    bf16_round_all(mod);
    std::vector<float> so = zimage::linear(temb, host.get("norm_out.linear.weight", el * el), zero.data(), el);
    bf16_round_all(so);
    std::map<std::string, std::vector<float>> out;
    const char* names[4] = {"s1", "g1", "s2", "g2"};
    for (size_t c = 0; c < 4; ++c) out[names[c]].assign(mod.begin() + c * el, mod.begin() + (c + 1) * el);
    for (const char* g : {"g1", "g2"})
        for (float& x : out[g]) x = bf16_round(std::tanh(x));
    out["so"] = std::move(so);
    out["zero"].assign(el, 0.f);
    return out;
}

// MOD for `steps` steps of sig, as bf16 bits: per step one slot of six vectors per run, the run's vectors at 1, 2, ..
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps) {
    const size_t el = mod.at("element").get<size_t>(), slot = mod.at("slot_bytes").get<size_t>() / 2;
    const size_t step_el = mod.at("step_bytes").get<size_t>() / 2;
    zimage::check_mod_layout(zimage::runs_end(mod, el, slot, "qwen21"), step_el, "qwen21");
    if (steps == 0) return {};
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    // the text's modulation, at t = 0, the same for every step
    std::map<std::string, std::vector<float>> text = mod_vectors(host, 0.f, el);
    for (int s = 0; s < steps; ++s) {
        std::map<std::string, std::vector<float>> v = mod_vectors(host, model_time(sig[s]), el);
        for (const char* n : {"s1", "g1", "s2", "g2"}) v[std::string(n) + "_0"] = text.at(n);
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        size_t r = 0;
        for (const auto& run : mod.at("runs")) {
            size_t j = 0;
            for (const auto& name : run.at(1)) {
                const std::vector<float>& vec = v.at(name.get<std::string>());
                uint16_t* dst = base + r * slot + (1 + j++) * el;
                for (size_t i = 0; i < el; ++i) dst[i] = schedule::bf16_bits(vec[i]);
            }
            ++r;
        }
    }
    return out;
}

}  // namespace open_diffusion::qwen21

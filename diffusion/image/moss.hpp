// MOSS-Image: what the host computes for a step count, the counterpart of kernels/open_kernels/moss_pipeline.py's
// moss_sigmas and mod_vectors / moss_mod_params (its DT is anima::dt_params).
//
// The modulation is shared by the 42 blocks: one time embedding per step (an MLP of the sinusoid of the scheduler's
// timestep), one Linear to the six vectors (shift, scale, gate of the attention and of the FFN) and one to the final
// norm's shift and scale, each output rounded to bf16 as the bf16 model has it. A block's norm weights are folded
// into the scale: m = bf16(w bf16(1 + scale)). The planner's MOD holds one slot of six vectors per run (moss_pipeline
// MOD_RUNS): "ln0", then per block "a<j>" and "f<j>".
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "schedule.hpp"
#include "zimage.hpp"

namespace open_diffusion::moss {

inline float bf16_round(float x) {
    const uint32_t bits = static_cast<uint32_t>(schedule::bf16_bits(x)) << 16;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

// torch.linspace in float32 (ATen's: step = (end - start) / (steps - 1) in float, the first half counted from start,
// the second back from end).
inline std::vector<float> linspace32(float start, float end, int steps) {
    std::vector<float> v(static_cast<size_t>(steps), start);
    if (steps < 2) return v;
    const float step = (end - start) / static_cast<float>(steps - 1);
    for (int i = 0; i < steps; ++i) {
        if (i < steps / 2) {
            const float d = step * static_cast<float>(i);
            v[i] = start + d;
        } else {
            const float d = step * static_cast<float>(steps - 1 - i);
            v[i] = end - d;
        }
    }
    return v;
}

// MOSSImageScheduler's sigmas with the terminal 0 appended (steps + 1 values): the grid of `steps` values shifted
// by `shift`, each snapped to the nearest value of the training grid of `train_steps` (ties to the lower). dense: the
// shifted grid as it is, not snapped (the time to sigma map a scheduler reads, whose neighbours snap to one value).
inline std::vector<float> sigmas(int steps, double shift, int train_steps = 1000, bool dense = false) {
    auto grid = [train_steps](int count, double sh) {
        const float lower = static_cast<float>(sh / (train_steps + sh - 1));
        std::vector<float> v = linspace32(1.f, lower, count);
        const float s = static_cast<float>(sh), s1 = static_cast<float>(sh - 1.0);
        for (float& x : v) {
            const float num = s * x, den = 1.f + s1 * x;
            x = num / den;
        }
        return v;
    };
    const std::vector<float> want = grid(steps, shift);
    if (dense) {
        std::vector<float> out = want;
        out.push_back(0.f);
        return out;
    }
    std::vector<float> train = grid(train_steps, 1.0);
    std::reverse(train.begin(), train.end());
    std::vector<float> out;
    for (float x : want) {
        const int upper = std::min(static_cast<int>(std::lower_bound(train.begin(), train.end(), x) - train.begin()),
                                   train_steps - 1);
        const int lower = std::max(upper - 1, 0);
        const float v = std::abs(x - train[lower]) <= std::abs(train[upper] - x) ? train[lower] : train[upper];
        // the scheduler drops repeats: more steps than the training grid resolves
        if (!out.empty() && out.back() == v) throw std::runtime_error("too many steps for MOSS-Image's scheduler");
        out.push_back(v);
    }
    out.push_back(0.f);
    return out;
}

// MOD for `steps` steps of sig, as bf16 bits.
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps) {
    const size_t el = mod.at("element").get<size_t>(), slot = mod.at("slot_bytes").get<size_t>() / 2;
    const size_t step_el = mod.at("step_bytes").get<size_t>() / 2;
    const int layers = mod.at("layers").get<int>();
    // runs 0 .. 2 layers at slot r: the first of two vectors, the rest of three, at elements (1 + k) el
    const std::string what = "moss: bundle.json's \"mod\"";
    if (layers < 0) throw std::runtime_error(what + " has a negative layer count");
    const uint64_t last_run = 2 * static_cast<uint64_t>(layers), vectors = layers > 0 ? 3 : 2;
    zimage::check_mod_layout(checked_add(checked_mul(last_run, slot, what), checked_mul(vectors + 1, el, what), what),
                             step_el, "moss");
    if (steps == 0) return {};
    const size_t half = 128;
    auto bf = [](std::vector<float> v) {
        for (float& x : v) x = bf16_round(x);
        return v;
    };
    auto lin = [&](const std::vector<float>& x, const std::string& m, size_t out) {
        return bf(zimage::linear(x, host.get(m + ".weight", out * x.size()), host.get(m + ".bias", out), out));
    };
    // m = bf16(bf16(w) bf16(1 + scale))
    auto fold = [&](const std::string& weight, const float* scale) {
        const float* w = host.get(weight, el);
        std::vector<float> v(el);
        for (size_t i = 0; i < el; ++i) v[i] = bf16_round(bf16_round(w[i]) * bf16_round(1.f + scale[i]));
        return v;
    };
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    for (int s = 0; s < steps; ++s) {
        // the timestep's sinusoid in double, as float, then bf16: cos | sin of t 10000^(-i / 128)
        const double t = static_cast<double>(sig[s] * 1000.f);
        std::vector<float> emb(2 * half);
        for (size_t i = 0; i < half; ++i) {
            const double ph = t * std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
            emb[i] = bf16_round(static_cast<float>(std::cos(ph)));
            emb[half + i] = bf16_round(static_cast<float>(std::sin(ph)));
        }
        std::vector<float> h = lin(emb, "time_embedding.0", el);
        zimage::silu(h);
        const std::vector<float> time = lin(bf(h), "time_embedding.2", el);
        // shift_a, scale_a, gate_a, shift_f, scale_f, gate_f; the head's shift, scale
        const std::vector<float> v = lin(time, "shared_block_modulation", 6 * el);
        const std::vector<float> head = lin(time, "video_head_modulation", 2 * el);
        const float *shift_a = v.data(), *scale_a = shift_a + el, *gate_a = scale_a + el, *shift_f = gate_a + el,
                    *scale_f = shift_f + el, *gate_f = scale_f + el;
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        size_t run = 0;
        auto put = [&](std::initializer_list<const float*> vecs) {
            size_t k = 0;
            for (const float* p : vecs) {
                uint16_t* dst = base + run * slot + (1 + k++) * el;
                for (size_t i = 0; i < el; ++i) dst[i] = schedule::bf16_bits(p[i]);
            }
            ++run;
        };
        const std::vector<float> m0 = fold("layers.0.norm1.weight", scale_a);
        put({shift_a, m0.data()});
        for (int j = 0; j < layers; ++j) {
            const std::vector<float> m2 = fold("layers." + std::to_string(j) + ".norm2.weight", scale_f);
            put({gate_a, shift_f, m2.data()});
            if (j + 1 < layers) {
                const std::vector<float> m1 = fold("layers." + std::to_string(j + 1) + ".norm1.weight", scale_a);
                put({gate_f, shift_a, m1.data()});
            } else {
                const std::vector<float> mf = fold("final_norm_video.weight", head.data() + el);
                put({gate_f, head.data(), mf.data()});
            }
        }
    }
    return out;
}

}  // namespace open_diffusion::moss

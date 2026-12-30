// ACE-Step 1.5: what the host computes for a step count, the counterpart of kernels/open_kernels/acestep_pipeline.py's
// acestep_sigmas and mod_vectors / acestep_mod_params (its DT is anima::dt_params).
//
// The sigmas are linspace(1, 0, steps + 1) without its last point, shifted (shift t / (1 + (shift - 1) t)), then 0; the
// transformer's timestep is sigma itself. Two time embeddings (time_embed of t, time_embed_r of t - r = 0) each give
// temb = linear_2(silu(linear_1(cos | sin of 1000 t f_i))) and proj = time_proj(silu(temb)) [6 x 2048]; a block's six
// vectors are its scale_shift_table plus the two projs' sum, the final norm's (shift, scale) its table plus the two
// tembs' sum; every module's output rounded to bf16 as the bf16 model has it. MOD holds one slot of six vectors per
// run of the bundle's mod "runs" (a<j>, r<j>, c<j>, f<j>), the run's vectors at 1, 2, 3.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "schedule.hpp"
#include "zimage.hpp"

namespace open_diffusion::acestep {

inline float bf16_round(float x) {
    const uint32_t bits = static_cast<uint32_t>(schedule::bf16_bits(x)) << 16;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

inline void bf16_round_all(std::vector<float>& v) {
    for (float& x : v) x = bf16_round(x);
}

// The pipeline's sigmas with the terminal 0 appended: numpy's linspace(1, 0, steps + 1) in double cast to float32,
// shifted in float32, without its last point.
inline std::vector<float> sigmas(int steps, double shift) {
    std::vector<float> s(static_cast<size_t>(steps) + 1, 0.f);
    const float sh = static_cast<float>(shift);
    for (int i = 0; i < steps; ++i) {
        // numpy's linspace: start + i * step, the last point exactly the stop
        const double step = -1.0 / steps;
        float t = static_cast<float>(1.0 + step * i);
        if (shift != 1.0) t = sh * t / (1.f + (sh - 1.f) * t);
        s[i] = t;
    }
    return s;
}

// (temb [h], proj [6 h]) of one time embedding (prefix "decoder.time_embed." or "decoder.time_embed_r.") at t.
inline void time_embedding(const zimage::HostTensors& host, const std::string& prefix, float t, size_t h,
                           std::vector<float>& temb, std::vector<float>& proj) {
    const size_t half = 128;
    std::vector<float> emb(2 * half);
    // the pipeline's timestep is a bf16 tensor and 1000 t a bf16 product
    const float tt = bf16_round(bf16_round(t) * 1000.f);
    for (size_t i = 0; i < half; ++i) {
        const float exponent = static_cast<float>(-std::log(10000.0)) * static_cast<float>(i) / static_cast<float>(half);
        const float a = tt * std::exp(exponent);
        emb[i] = bf16_round(std::cos(a));
        emb[half + i] = bf16_round(std::sin(a));
    }
    std::vector<float> x = zimage::linear(emb, host.get(prefix + "linear_1.weight", h * 2 * half),
                                          host.get(prefix + "linear_1.bias", h), h);
    bf16_round_all(x);
    zimage::silu(x);
    bf16_round_all(x);
    temb = zimage::linear(x, host.get(prefix + "linear_2.weight", h * h), host.get(prefix + "linear_2.bias", h), h);
    bf16_round_all(temb);
    std::vector<float> s = temb;
    zimage::silu(s);
    bf16_round_all(s);
    proj = zimage::linear(s, host.get(prefix + "time_proj.weight", 6 * h * h), host.get(prefix + "time_proj.bias", 6 * h),
                          6 * h);
    bf16_round_all(proj);
}

// MOD for `steps` steps of sig, as bf16 bits (the bundle's mod: "element", "slot_bytes", "step_bytes", "layers").
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps) {
    const size_t el = mod.at("element").get<size_t>(), slot = mod.at("slot_bytes").get<size_t>() / 2;
    const size_t step_el = mod.at("step_bytes").get<size_t>() / 2, layers = mod.at("layers").get<size_t>();
    const size_t h = el;
    // four runs a layer at slot r (two, three, two and three vectors at elements (1 + k) el): the last run's three
    const std::string what = "acestep: bundle.json's \"mod\"";
    if (layers > 0)
        zimage::check_mod_layout(checked_add(checked_mul(checked_mul(4, layers, what) - 1, slot, what),
                                             checked_mul(4, el, what), what), step_el, "acestep");
    if (steps == 0) return {};
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    // the second path's embedding does not depend on the step (t - r = 0)
    std::vector<float> temb_r, proj_r;
    time_embedding(host, "decoder.time_embed_r.", 0.f, h, temb_r, proj_r);
    const std::string p = "decoder.layers.";
    for (int s = 0; s < steps; ++s) {
        std::vector<float> temb_t, proj_t;
        time_embedding(host, "decoder.time_embed.", sig[s], h, temb_t, proj_t);
        std::vector<float> temb(h), proj(6 * h);
        for (size_t i = 0; i < h; ++i) temb[i] = bf16_round(temb_t[i] + temb_r[i]);
        for (size_t i = 0; i < 6 * h; ++i) proj[i] = bf16_round(proj_t[i] + proj_r[i]);
        // per block: shift_a, scale_a, gate_a, shift_f, scale_f, gate_f
        auto vec = [&](size_t j, size_t c) {
            const float* tab = host.get(p + std::to_string(j) + ".scale_shift_table", 6 * h);
            std::vector<float> v(h);
            for (size_t i = 0; i < h; ++i) v[i] = bf16_round(tab[c * h + i] + proj[c * h + i]);
            return v;
        };
        auto m = [&](const std::string& weight, const std::vector<float>& scale) {
            const float* w = host.get(weight, h);
            std::vector<float> v(h);
            for (size_t i = 0; i < h; ++i) v[i] = bf16_round(bf16_round(w[i]) * bf16_round(1.f + scale[i]));
            return v;
        };
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        size_t run = 0;
        auto put = [&](const std::vector<const std::vector<float>*>& vecs) {
            for (size_t k = 0; k < vecs.size(); ++k) {
                uint16_t* dst = base + run * slot + (1 + k) * el;
                for (size_t i = 0; i < h; ++i) dst[i] = schedule::bf16_bits((*vecs[k])[i]);
            }
            ++run;
        };
        const float* ftab = host.get("decoder.scale_shift_table", 2 * h);
        std::vector<float> fshift(h), fscale(h), zero(h, 0.f);
        for (size_t i = 0; i < h; ++i) {
            fshift[i] = bf16_round(ftab[i] + temb[i]);
            fscale[i] = bf16_round(ftab[h + i] + temb[i]);
        }
        for (size_t j = 0; j < layers; ++j) {
            const std::string b = p + std::to_string(j) + ".";
            const std::vector<float> shift_a = vec(j, 0), scale_a = vec(j, 1), gate_a = vec(j, 2);
            const std::vector<float> shift_f = vec(j, 3), scale_f = vec(j, 4), gate_f = vec(j, 5);
            const std::vector<float> ma = m(b + "self_attn_norm.weight", scale_a);
            std::vector<float> wc(h);
            const float* cw = host.get(b + "cross_attn_norm.weight", h);
            for (size_t i = 0; i < h; ++i) wc[i] = bf16_round(cw[i]);
            const std::vector<float> mf = m(b + "mlp_norm.weight", scale_f);
            put({&shift_a, &ma});                                   // a<j>
            put({&gate_a, &zero, &wc});                             // r<j>
            put({&shift_f, &mf});                                   // c<j>
            if (j + 1 < layers) {                                   // f<j>: gate_f, then block j + 1's norm
                const std::vector<float> nshift = vec(j + 1, 0), nscale = vec(j + 1, 1);
                const std::vector<float> nm = m(p + std::to_string(j + 1) + ".self_attn_norm.weight", nscale);
                put({&gate_f, &nshift, &nm});
            } else {
                const std::vector<float> fm = m("decoder.norm_out.weight", fscale);
                put({&gate_f, &fshift, &fm});
            }
        }
    }
    return out;
}

}  // namespace open_diffusion::acestep

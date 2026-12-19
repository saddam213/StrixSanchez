// Ideogram 4.6: what the host computes for a step count and an image size, the counterpart of
// kernels/open_kernels/ideogram_pipeline.py's ideogram_sigmas and mod_vectors / ideogram_mod_params (DT: zimage's).
//
// The sigmas are the pipeline's logit-normal schedule at the image's resolution-aware mean, mu = 1.25 + 0.25
// ln(pixels / 512^2): sigma_k = 1 - clamp(1 - expit(mu + 2.25 ndtri(s)), t_min, t_max) for s = 1 - k / steps, k <
// steps, then 0 -- so MOD and DT follow the image's token count, not only the step count. The model's timestep is
// t = 1 - sigma. The modulation: a = silu(adaln_proj(t_embedding(t))) (t_embedding: an MLP of sin | cos of 1e4 t
// f_i), each block's adaln_modulation(a) = (scale_msa, gate_msa, scale_mlp, gate_mlp), the final layer's
// adaln_modulation(silu(a)), every output rounded to bf16 as the bf16 model has it. MOD holds per step and block four
// runs (n1, ba, n2, bf: a norm weight times 1 + scale or tanh(gate)), then the final run (1 + scale), each run's
// vector at its second element (the bundle's mod "run_slot_bytes" apart, "block_bytes" per block).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "schedule.hpp"
#include "zimage.hpp"

namespace open_diffusion::ideogram {

inline float bf16_round(float x) {
    const uint32_t bits = static_cast<uint32_t>(schedule::bf16_bits(x)) << 16;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

// The inverse of the standard normal CDF in double: Wichura's AS241 as CPython's statistics module has it (what
// ideogram_pipeline.ndtri calls; torch's ndtri agrees with it to the last float32 bit of every sigma), +-inf at 0, 1.
inline double ndtri(double p) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    const double q = p - 0.5;
    if (std::fabs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        const double num = (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r +
                                 6.7265770927008700853e+4) * r + 4.5921953931549871457e+4) * r +
                               1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r +
                             1.3314166789178437745e+2) * r + 3.3871328727963666080e+0) * q;
        const double den = ((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r +
                                 3.9307895800092710610e+4) * r + 2.1213794301586595867e+4) * r +
                               5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r +
                             4.2313330701600911252e+1) * r + 1.0;
        return num / den;
    }
    double r = q <= 0.0 ? p : 1.0 - p;
    r = std::sqrt(-std::log(r));
    double num, den;
    if (r <= 5.0) {
        r = r - 1.6;
        num = ((((((7.7454501427834140764e-4 * r + 2.2723844989269184583e-2) * r + 2.4178072517745061177e-1) * r +
                   1.2704582524523683826e+0) * r + 3.6478483247632046050e+0) * r + 5.7694972214606914055e+0) * r +
                4.6303378461565452959e+0) * r + 1.4234371107496835773e+0;
        den = ((((((1.0507500716444168432e-9 * r + 5.4759380849953449460e-4) * r + 1.5198666563616457197e-2) * r +
                   1.4810397642748007459e-1) * r + 6.8976733498510000455e-1) * r + 1.6763848301838038494e+0) * r +
                2.0531916266377588219e+0) * r + 1.0;
    } else {
        r = r - 5.0;
        num = ((((((2.0103343992922881327e-7 * r + 2.7115555687434875782e-5) * r + 1.2426609473880784386e-3) * r +
                   2.6532189526576123093e-2) * r + 2.9656057182850489123e-1) * r + 1.7848265399172913358e+0) * r +
                5.4637849111641143699e+0) * r + 6.6579046435011037772e+0;
        den = ((((((2.0442631033899397856e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r +
                   7.8686913114561325910e-4) * r + 1.4875361290850614853e-2) * r + 1.3692988092273580531e-1) * r +
                5.9983220655588793769e-1) * r + 1.0;
    }
    const double x = num / den;
    return q < 0.0 ? -x : x;
}

inline double expit(double y) {
    if (std::isinf(y)) return y > 0 ? 1.0 : 0.0;
    return 1.0 / (1.0 + std::exp(-y));
}

// The pipeline's sigmas with the terminal 0 appended, for an image of `tokens` 16 x 16 px tokens: the bundle's
// scheduler "mu", "std", "alpha", "logsnr_min", "logsnr_max" (1.25, 2.25, 0.25, -15, 18).
inline std::vector<float> sigmas(int steps, int tokens, const nlohmann::json& sch) {
    const double mu = sch.at("mu").get<double>() +
                      sch.at("alpha").get<double>() * std::log(static_cast<double>(tokens) * 256.0 / (512.0 * 512.0));
    const double sd = sch.at("std").get<double>();
    const double t_min = 1.0 / (1.0 + std::exp(0.5 * sch.at("logsnr_max").get<double>()));
    const double t_max = 1.0 / (1.0 + std::exp(0.5 * sch.at("logsnr_min").get<double>()));
    // torch.linspace(0, 1, steps + 1) in double: the first half from 0, the second back from 1
    const int n = steps + 1;
    const double step = 1.0 / (n - 1);
    std::vector<double> t(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double s = i < n / 2 ? step * i : 1.0 - step * (n - 1 - i);
        t[i] = std::min(std::max(1.0 - expit(mu + sd * ndtri(s)), t_min), t_max);
    }
    std::vector<float> out(static_cast<size_t>(steps) + 1, 0.f);
    for (int k = 0; k < steps; ++k) out[k] = static_cast<float>(1.0 - t[n - 1 - k]);
    return out;
}

// The transformer's timestep: bf16(1 - float32(float32(sigma * 1000) / 1000)).
inline float model_time(float sigma) {
    const float ts = sigma * 1000.f;
    return bf16_round(1.f - ts / 1000.f);
}

inline void bf16_round_all(std::vector<float>& v) {
    for (float& x : v) x = bf16_round(x);
}

// a [512]: bf16(silu(bf16(adaln_proj(t_embedding(t))))), t_embedding = bf16(mlp_out(bf16(silu(bf16(mlp_in(bf16(sin |
// cos of float32(1e4 t) f_i))))))), f_i = exp(float32(i * float32(-ln(1e4) / 2303))) in float32.
inline std::vector<float> adaln_input(const zimage::HostTensors& host, float t, size_t h) {
    const size_t half = h / 2;
    const float scaled = 1e4f * t;
    const float lg = static_cast<float>(-std::log(1e4) / static_cast<double>(half - 1));
    std::vector<float> emb(h);
    for (size_t i = 0; i < half; ++i) {
        const float a = scaled * std::exp(static_cast<float>(i) * lg);
        emb[i] = bf16_round(std::sin(a));
        emb[half + i] = bf16_round(std::cos(a));
    }
    std::vector<float> x = zimage::linear(emb, host.get("t_embedding.mlp_in.weight", h * h),
                                          host.get("t_embedding.mlp_in.bias", h), h);
    bf16_round_all(x);
    zimage::silu(x);
    bf16_round_all(x);
    x = zimage::linear(x, host.get("t_embedding.mlp_out.weight", h * h), host.get("t_embedding.mlp_out.bias", h), h);
    bf16_round_all(x);
    const size_t ad = host.index->at("adaln_proj.bias").at("shape").at(0).get<size_t>();
    x = zimage::linear(x, host.get("adaln_proj.weight", ad * h), host.get("adaln_proj.bias", ad), ad);
    bf16_round_all(x);
    zimage::silu(x);
    bf16_round_all(x);
    return x;
}

// MOD for `steps` steps of sig, as bf16 bits (the bundle's mod: "element", "hidden", "layers", "run_slot_bytes",
// "block_bytes", "final_offset", "step_bytes"). The blocks run on the machine's threads.
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps) {
    const size_t el = mod.at("element").get<size_t>(), h = mod.at("hidden").get<size_t>();
    const size_t layers = mod.at("layers").get<size_t>();
    const size_t run_slot = mod.at("run_slot_bytes").get<size_t>() / 2, block = mod.at("block_bytes").get<size_t>() / 2;
    const size_t fin = mod.at("final_offset").get<size_t>() / 2, step_el = mod.at("step_bytes").get<size_t>() / 2;
    // a block's four runs at r run_slot + el (h each), every block_bytes; the final layer's at fin + el
    const std::string what = "ideogram: bundle.json's \"mod\"";
    const uint64_t in_block = checked_add(checked_add(checked_mul(3, run_slot, what), el, what), h, what);
    const uint64_t blocks_end = layers == 0 ? 0 : checked_add(checked_mul(layers - 1, block, what), in_block, what);
    zimage::check_mod_layout(std::max(blocks_end, checked_add(checked_add(fin, el, what), h, what)), step_el, "ideogram");
    if (steps == 0) return {};
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    std::vector<std::vector<float>> a(static_cast<size_t>(steps));
    for (int s = 0; s < steps; ++s) a[s] = adaln_input(host, model_time(sig[s]), h);
    const size_t ad = a.empty() ? 0 : a[0].size();
    // (weight of the run's norm, chunk of adaln_modulation, gate?) for n1, ba, n2, bf
    struct RunDef { const char* norm; size_t chunk; bool gate; };
    const RunDef runs[4] = {{"attention_norm1", 0, false}, {"attention_norm2", 1, true},
                            {"ffn_norm1", 2, false}, {"ffn_norm2", 3, true}};
    auto block_job = [&](size_t j) {
        const std::string p = "layers." + std::to_string(j) + ".";
        const float* w = host.get(p + "adaln_modulation.weight", 4 * h * ad);
        const float* b = host.get(p + "adaln_modulation.bias", 4 * h);
        for (int s = 0; s < steps; ++s) {
            std::vector<float> m = zimage::linear(a[s], w, b, 4 * h);
            bf16_round_all(m);
            for (size_t r = 0; r < 4; ++r) {
                const float* nw = host.get(p + runs[r].norm + ".weight", h);
                uint16_t* dst = out.data() + static_cast<size_t>(s) * step_el + j * block + r * run_slot + el;
                for (size_t i = 0; i < h; ++i) {
                    const float v = m[runs[r].chunk * h + i];
                    const float f = runs[r].gate ? bf16_round(std::tanh(v)) : bf16_round(1.f + v);
                    dst[i] = schedule::bf16_bits(nw[i] * f);
                }
            }
        }
    };
    const size_t threads = std::max<size_t>(1, std::min<size_t>(layers, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(threads);
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            try {
                for (size_t j = t; j < layers; j += threads) block_job(j);
            } catch (...) {
                errors[t] = std::current_exception();
            }
        });
    for (auto& th : pool) th.join();
    for (auto& e : errors)
        if (e) std::rethrow_exception(e);
    // the final layer: 1 + adaln_modulation(silu(a)) (LayerNorm without affine)
    const float* fw = host.get("final_layer.adaln_modulation.weight", h * ad);
    const float* fb = host.get("final_layer.adaln_modulation.bias", h);
    for (int s = 0; s < steps; ++s) {
        std::vector<float> x = a[s];
        zimage::silu(x);
        bf16_round_all(x);
        std::vector<float> f = zimage::linear(x, fw, fb, h);
        uint16_t* dst = out.data() + static_cast<size_t>(s) * step_el + fin + el;
        for (size_t i = 0; i < h; ++i) dst[i] = schedule::bf16_bits(bf16_round(1.f + bf16_round(f[i])));
    }
    return out;
}

}  // namespace open_diffusion::ideogram

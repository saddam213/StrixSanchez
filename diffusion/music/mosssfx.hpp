// MOSS-SoundEffect v2: what the host computes for a step count, the counterpart of kernels/open_kernels/
// mosssfx_pipeline.py's sfx_sigmas and sfx_mod_params (its DT is anima::dt_params), and the static RoPE table.
//
// The sigmas are s r / (1 + (s - 1) r), r = 1 - i / steps, i = 0 .. steps (float32, s the bundle's shift, 5), the last 0;
// the transformer's timestep is 1000 sigma. temb = time_embedding.2(silu(time_embedding.0(sinusoid(t)))) and e =
// time_projection.1(silu(temb)) [6 x 1536], float32 (float64 sums), as the pipeline runs its time path; block j's six
// vectors are its modulation table + e, the head's (shift, scale) its table + temb. MOD per step holds per block the runs
// n1 [slack | 1 + scale_msa | shift_msa | slack], g1 [gate_msa | b_o + W_o b_v], n2 [slack | 1 + scale_mlp | shift_mlp |
// slack], g3 [gate_mlp | b_2] at the bundle's mod "runs" offsets, then the head's run [slack | 1 + scale | shift |
// slack]; a vector of 1536 is two elements of 768, bf16.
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

namespace open_diffusion::mosssfx {

constexpr size_t kHidden = 1536, kFreqDim = 256, kHeadDim = 128, kFrames = 1500;

// The pipeline's sigmas, steps + 1 of them, the last 0 (float32 as dit_runtime / FlowMatchScheduler compute them).
inline std::vector<float> sigmas(int steps, float shift) {
    std::vector<float> s(static_cast<size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) {
        const float r = 1.f - static_cast<float>(i) / static_cast<float>(steps);
        s[static_cast<size_t>(i)] = shift * r / (1.f + (shift - 1.f) * r);
    }
    return s;
}

// y = x W^T + b over one row (W [out, in]), float64 sums, float32 out.
inline std::vector<float> linear64(const std::vector<float>& x, const float* w, const float* b, size_t out) {
    const size_t in = x.size();
    std::vector<float> y(out);
    for (size_t o = 0; o < out; ++o) {
        double s = b ? b[o] : 0.0;
        const float* r = w + o * in;
        for (size_t i = 0; i < in; ++i) s += static_cast<double>(x[i]) * r[i];
        y[o] = static_cast<float>(s);
    }
    return y;
}

inline std::vector<float> silu64(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = x[i];
        y[i] = static_cast<float>(v / (1.0 + std::exp(-v)));
    }
    return y;
}

// (temb [1536], e [6 x 1536]) at the model's timestep t (1000 sigma).
inline void time_vectors(const zimage::HostTensors& host, float t, std::vector<float>& temb, std::vector<float>& e) {
    const size_t H = kHidden, half = kFreqDim / 2;
    std::vector<float> feat(kFreqDim);
    for (size_t i = 0; i < half; ++i) {
        const double f = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
        const double a = static_cast<double>(t) * f;
        feat[i] = static_cast<float>(std::cos(a));
        feat[half + i] = static_cast<float>(std::sin(a));
    }
    const std::vector<float> h = linear64(feat, host.get("time_embedding.0.weight", H * kFreqDim),
                                          host.get("time_embedding.0.bias", H), H);
    temb = linear64(silu64(h), host.get("time_embedding.2.weight", H * H), host.get("time_embedding.2.bias", H), H);
    e = linear64(silu64(temb), host.get("time_projection.1.weight", 6 * H * H), host.get("time_projection.1.bias", 6 * H),
                 6 * H);
}

// MOD for `steps` evaluations at sig (bf16 bits; bundle.json "mod": element, step_bytes, block_bytes, runs, fin, layers).
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig, int steps) {
    const size_t el = mod.at("element").get<size_t>(), step_el = mod.at("step_bytes").get<size_t>() / 2;
    const size_t block_el = mod.at("block_bytes").get<size_t>() / 2, layers = mod.at("layers").get<size_t>();
    const size_t fin = mod.at("fin").get<size_t>() / 2;
    const nlohmann::json& runs = mod.at("runs");
    const size_t H = kHidden;
    if (el * 2 != H || fin + 6 * el > step_el || layers * block_el > fin)
        throw std::runtime_error("mosssfx: bundle.json's \"mod\" is not the model's layout");
    for (const char* r : {"n1", "g1", "n2", "g3"})
        if (runs.at(r).get<size_t>() / 2 + (r[0] == 'n' ? 6 : 4) * el > block_el)
            throw std::runtime_error("mosssfx: a mod run does not fit its block");
    if (steps == 0) return {};
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    const float* head = host.get("head.modulation", 2 * H);
    for (int s = 0; s < steps; ++s) {
        std::vector<float> temb, e;
        time_vectors(host, sig[static_cast<size_t>(s)] * 1000.f, temb, e);
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        // [slack | v0 (2) | v1 (2) | slack] (a norm run) or [v0 (2) | v1 (2)] (a gadd run)
        const auto put = [&](uint16_t* run, const float* v0, const float* v1, bool slack, bool one) {
            uint16_t* d = run + (slack ? el : 0);
            for (size_t i = 0; i < H; ++i) {
                d[i] = schedule::bf16_bits(one ? 1.f + v0[i] : v0[i]);
                d[H + i] = schedule::bf16_bits(v1[i]);
            }
        };
        for (size_t j = 0; j < layers; ++j) {
            const std::string p = "blocks." + std::to_string(j) + ".";
            const float* tab = host.get(p + "modulation", 6 * H);
            std::vector<float> m(6 * H);
            for (size_t i = 0; i < 6 * H; ++i) m[i] = tab[i] + e[i];
            uint16_t* blk = base + j * block_el;
            put(blk + runs.at("n1").get<size_t>() / 2, m.data() + 1 * H, m.data() + 0 * H, true, true);
            put(blk + runs.at("g1").get<size_t>() / 2, m.data() + 2 * H, host.get(p + "self_attn.o_bias_folded", H), false, false);
            put(blk + runs.at("n2").get<size_t>() / 2, m.data() + 4 * H, m.data() + 3 * H, true, true);
            put(blk + runs.at("g3").get<size_t>() / 2, m.data() + 5 * H, host.get(p + "ffn.2.bias", H), false, false);
        }
        std::vector<float> shift(H), scale(H);
        for (size_t i = 0; i < H; ++i) {
            shift[i] = head[i] + temb[i];
            scale[i] = head[H + i] + temb[i];
        }
        put(base + fin, scale.data(), shift.data(), true, true);
    }
    return out;
}

// The static RoPE table [rows, 1536] bf16 (mosssfx_pipeline.rope_table): row p < 1500, each element of 768 [cos 384 |
// sin 384] of its 6 heads' 64 pairs, pair d of a head turning by p f_d, f_d = 1 / 1e4^(2 d / 128); cos / sin in
// float64, rounded to float32, then to bf16; rows from 1500 zero.
inline std::vector<uint16_t> rope_table(size_t rows) {
    const size_t H = kHidden, el = H / 2, heads = el / kHeadDim, half = kHeadDim / 2;
    std::vector<uint16_t> out(rows * H, 0);
    for (size_t p = 0; p < kFrames && p < rows; ++p) {
        uint16_t* row = out.data() + p * H;
        for (size_t d = 0; d < half; ++d) {
            const double f = 1.0 / std::pow(10000.0, static_cast<double>(2 * d) / static_cast<double>(kHeadDim));
            const double a = static_cast<double>(p) * f;
            const uint16_t c = schedule::bf16_bits(static_cast<float>(std::cos(a)));
            const uint16_t s = schedule::bf16_bits(static_cast<float>(std::sin(a)));
            for (size_t e = 0; e < 2; ++e)
                for (size_t h = 0; h < heads; ++h) {
                    row[e * el + h * half + d] = c;
                    row[e * el + el / 2 + h * half + d] = s;
                }
        }
    }
    return out;
}

}  // namespace open_diffusion::mosssfx

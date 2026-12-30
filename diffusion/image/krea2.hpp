// Krea 2 Turbo: what the host computes, the counterpart of kernels/open_kernels/krea2_pipeline.py's krea2_sigmas,
// time_embedding / mod_vectors / krea2_mod_params and layerwise_attention (its DT is anima::dt_params).
//
// The modulation depends on the timestep only: temb = linear_2(gelu_tanh(linear_1(features))), one shared
// time_mod_proj turns gelu_tanh(temb) into six vectors, and each block adds its own learned table. The planner
// folds the norms' weights into the scales: n = (1 + norm.weight) (1 + scale), then the shift; g the gate.
//
// The text fusion stage starts with two "layerwise" blocks whose attention runs across the 12 encoder taps of one
// token: twelve rows per token and head, too small for the NPU's attention, so the host does it between two ops.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "schedule.hpp"
#include "zimage.hpp"

namespace open_diffusion::krea2 {

inline float bf16_round(float x) {
    const uint32_t bits = static_cast<uint32_t>(schedule::bf16_bits(x)) << 16;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

// The pipeline's sigmas with the terminal 0 appended: numpy's linspace(1, 1 / steps, steps) (double, then float32)
// through the scheduler's exponential shift e^mu / (e^mu + (1 / s - 1)) in float32.
inline std::vector<float> sigmas(int steps, double mu) { return schedule::shifted_sigmas(steps, mu); }

// The step's mu from bundle.json's "scheduler": the Turbo's fixed "mu" (1.15); the Raw (base) checkpoint's follows the
// image's tokens (pipeline_krea2.py calculate_shift of latents.shape[1]) with "dynamic_shift" [base_seq, max_seq,
// base_shift, max_shift] from its scheduler_config.json (256, 6400, 0.5, 1.15), so its sigmas are made per (steps,
// tokens) like Ideogram's.
inline double mu(const nlohmann::json& sch, int tokens) {
    if (!sch.contains("dynamic_shift")) return sch.at("mu").get<double>();
    const auto& d = sch.at("dynamic_shift");
    return schedule::calculate_shift(tokens, d[0].get<double>(), d[1].get<double>(), d[2].get<double>(),
                                     d[3].get<double>());
}

inline float gelu_tanh(float x) {
    const float c = static_cast<float>(std::sqrt(2.0 / 3.14159265358979323846));
    return 0.5f * x * (1.f + std::tanh(c * (x + 0.044715f * x * x * x)));
}

// The number of floats a host tensor holds, from its shape.
inline size_t host_size(const nlohmann::json& index, const std::string& name) {
    return checked_elements(index.at(name).at("shape"), "host weight " + name);
}

// MOD for `steps` steps of sig, as bf16 bits, in the layout of the bundle's "mod" entry.
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps) {
    const nlohmann::json& idx = *host.index;
    // a host tensor of at least `least` floats (what is read of it)
    auto get = [&](const std::string& name, size_t least) {
        const size_t n = host_size(idx, name);
        if (n < least) throw std::runtime_error("krea2: host weight " + name + " has another shape");
        return host.get(name, n);
    };
    const size_t el = mod.at("element").get<size_t>(), H = mod.at("hidden").get<size_t>();
    const size_t block = mod.at("block_bytes").get<size_t>() / 2, fin = mod.at("final_offset").get<size_t>() / 2;
    const size_t step_el = mod.at("step_bytes").get<size_t>() / 2;
    const auto& run = mod.at("run_offsets");
    const size_t n1 = run.at("n1").get<size_t>() / 2, g1 = run.at("g1").get<size_t>() / 2;
    const size_t n2 = run.at("n2").get<size_t>() / 2, g2 = run.at("g2").get<size_t>() / 2;
    const size_t t_dim = idx.at("time_embed.linear_1.weight").at("shape").at(1).get<size_t>();
    const size_t t_hid = idx.at("time_embed.linear_1.weight").at("shape").at(0).get<size_t>();
    size_t layers = 0;
    while (idx.contains("transformer_blocks." + std::to_string(layers) + ".scale_shift_table")) ++layers;
    // a block's runs at n1 / n2 (el + 2 H each) and g1 / g2 (H each), every block_bytes; the final layer's at fin
    const std::string what = "krea2: bundle.json's \"mod\"";
    const auto end_of = [&](size_t at, size_t n) { return checked_add(at, n, what); };
    const uint64_t two_h = checked_mul(2, H, what);
    const uint64_t in_block = std::max({end_of(n1, end_of(el, two_h)), end_of(n2, end_of(el, two_h)), end_of(g1, H),
                                        end_of(g2, H)});
    const uint64_t blocks_end = layers == 0 ? 0 : end_of(checked_mul(layers - 1, block, what), in_block);
    zimage::check_mod_layout(std::max(blocks_end, end_of(fin, end_of(el, two_h))), step_el, "krea2");
    if (steps == 0) return {};
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    for (int s = 0; s < steps; ++s) {
        // the model's timestep bf16(float32(sigma * 1000) / 1000), then features of 1000 t, rounded to bf16
        const float t = bf16_round(sig[s] * 1000.f / 1000.f) * 1000.f;
        std::vector<float> feat(t_dim);
        const size_t half = t_dim / 2;
        const float lg = static_cast<float>(std::log(1e4));
        for (size_t i = 0; i < half; ++i) {
            const float a = t * std::exp(-lg * static_cast<float>(i) / static_cast<float>(half));
            feat[i] = bf16_round(std::cos(a));
            feat[half + i] = bf16_round(std::sin(a));
        }
        std::vector<float> h = zimage::linear(feat, get("time_embed.linear_1.weight", t_hid * t_dim),
                                              get("time_embed.linear_1.bias", t_hid), t_hid);
        for (float& v : h) v = gelu_tanh(v);
        const std::vector<float> temb = zimage::linear(h, get("time_embed.linear_2.weight", H * t_hid),
                                                       get("time_embed.linear_2.bias", H), H);
        std::vector<float> act(temb);
        for (float& v : act) v = gelu_tanh(v);
        const std::vector<float> m = zimage::linear(act, get("time_mod_proj.weight", 6 * H * H), get("time_mod_proj.bias", 6 * H), 6 * H);
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        // chunks: prescale, preshift, pregate, postscale, postshift, postgate (+ the block's table)
        for (size_t j = 0; j < layers; ++j) {
            const std::string p = "transformer_blocks." + std::to_string(j) + ".";
            const float* tab = get(p + "scale_shift_table", 6 * H);
            const float* w1 = get(p + "norm1.weight", H);
            const float* w2 = get(p + "norm2.weight", H);
            auto chunk = [&](int c, size_t i) { return m[static_cast<size_t>(c) * H + i] + tab[static_cast<size_t>(c) * H + i]; };
            uint16_t* o = base + j * block;
            for (size_t i = 0; i < H; ++i) {
                o[n1 + el + i] = schedule::bf16_bits((1.f + w1[i]) * (1.f + chunk(0, i)));
                o[n1 + el + H + i] = schedule::bf16_bits(chunk(1, i));
                o[g1 + i] = schedule::bf16_bits(chunk(2, i));
                o[n2 + el + i] = schedule::bf16_bits((1.f + w2[i]) * (1.f + chunk(3, i)));
                o[n2 + el + H + i] = schedule::bf16_bits(chunk(4, i));
                o[g2 + i] = schedule::bf16_bits(chunk(5, i));
            }
        }
        const float* ftab = get("final_layer.scale_shift_table", 2 * H);
        const float* fw = get("final_layer.norm.weight", H);
        for (size_t i = 0; i < H; ++i) {
            base[fin + el + i] = schedule::bf16_bits((1.f + fw[i]) * (1.f + temb[i] + ftab[i]));
            base[fin + el + H + i] = schedule::bf16_bits(temb[i] + ftab[H + i]);
        }
    }
    return out;
}

// A layerwise block's attention (a schedule host op): for each token t in [first, last), its `rows` rows of `in`
// (row t * rows + i, [q | k | v | gate] at the op's columns, `heads` heads of `hd`) give rows of `out`:
//   q, k RMSNorm (eps) times (1 + w); o_i = softmax_j(q_i . k_j / sqrt(hd)) v_j; out_i = o_i sigmoid(gate_i)
// in and out are bf16 rows of in_ld / out_ld elements; the other columns of out are left as they are.
inline void layerwise_attention(const uint16_t* in, uint16_t* out, const nlohmann::json& op, int first, int last,
                                const float* wq, const float* wk) {
    const int rows = op.at("rows_per_token").get<int>(), heads = op.at("heads").get<int>(), hd = op.at("head_dim").get<int>();
    const size_t in_ld = op.at("in_row_elems").get<size_t>(), out_ld = op.at("out_row_elems").get<size_t>();
    const size_t qc = op.at("q_col").get<size_t>(), kc = op.at("k_col").get<size_t>(), vc = op.at("v_col").get<size_t>();
    const size_t gc = op.at("gate_col").get<size_t>();
    const float eps = op.at("eps").get<float>(), scale = 1.f / std::sqrt(static_cast<float>(hd));
    const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; ++w)
        pool.emplace_back([&, w] {
            std::vector<float> q(static_cast<size_t>(rows) * hd), k(q.size()), v(q.size()), s(static_cast<size_t>(rows));
            for (int t = first + w; t < last; t += threads)
                for (int h = 0; h < heads; ++h) {
                    for (int i = 0; i < rows; ++i) {
                        const uint16_t* row = in + (static_cast<size_t>(t) * rows + i) * in_ld + static_cast<size_t>(h) * hd;
                        float sq = 0.f, sk = 0.f;
                        for (int d = 0; d < hd; ++d) {
                            q[i * hd + d] = bf16_to_f32(row[qc + d]);
                            k[i * hd + d] = bf16_to_f32(row[kc + d]);
                            v[i * hd + d] = bf16_to_f32(row[vc + d]);
                            sq += q[i * hd + d] * q[i * hd + d];
                            sk += k[i * hd + d] * k[i * hd + d];
                        }
                        const float rq = 1.f / std::sqrt(sq / hd + eps), rk = 1.f / std::sqrt(sk / hd + eps);
                        for (int d = 0; d < hd; ++d) {
                            q[i * hd + d] *= rq * (1.f + wq[d]);
                            k[i * hd + d] *= rk * (1.f + wk[d]);
                        }
                    }
                    for (int i = 0; i < rows; ++i) {
                        float top = -INFINITY;
                        for (int j = 0; j < rows; ++j) {
                            float dot = 0.f;
                            for (int d = 0; d < hd; ++d) dot += q[i * hd + d] * k[j * hd + d];
                            s[j] = dot * scale;
                            top = std::max(top, s[j]);
                        }
                        float sum = 0.f;
                        for (int j = 0; j < rows; ++j) sum += s[j] = std::exp(s[j] - top);
                        const uint16_t* grow = in + (static_cast<size_t>(t) * rows + i) * in_ld + gc + static_cast<size_t>(h) * hd;
                        uint16_t* orow = out + (static_cast<size_t>(t) * rows + i) * out_ld + static_cast<size_t>(h) * hd;
                        for (int d = 0; d < hd; ++d) {
                            float o = 0.f;
                            for (int j = 0; j < rows; ++j) o += s[j] * v[j * hd + d];
                            const float g = bf16_to_f32(grow[d]);
                            orow[d] = schedule::bf16_bits(o / sum / (1.f + std::exp(-g)));
                        }
                    }
                }
        });
    for (auto& th : pool) th.join();
}

}  // namespace open_diffusion::krea2

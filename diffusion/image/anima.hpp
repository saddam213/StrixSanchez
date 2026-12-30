// Anima: what the host computes for a step count, the counterpart of kernels/open_kernels/anima_pipeline.py's
// anima_sigmas, anima_mod_params and dt_params.
//
// Anima's AdaLN is Cosmos Predict2's with adaln_lora. The timestep is sigma itself (multiplier 1); its features are
// cos | sin of 1024 frequencies, adaln_lora = linear_2(SiLU(linear_1(feat))) and emb = RMSNorm(feat) *
// t_embedding_norm. A sublayer's (shift, scale, gate) = adaln_modulation.2(adaln_modulation.1(SiLU(emb))) + adaln_lora,
// the final layer's (shift, scale) the same with the first two thirds of adaln_lora; none of these linears has a
// bias. No kernel op knows the timestep: the engine writes the vectors into MODA, whose layout is the bundle's "mod"
// entry: per step `slots` slots of five vectors [slack, gate, shift, scale, slack], slot 0 the shift and scale of
// block 0's first sublayer, slot 1 + 3 b + i the gate of block b's sublayer i with the NEXT sublayer's shift and
// scale (the final layer's after the last sublayer). dit_ew adds the 1 to a scale.
#pragma once

#include <algorithm>
#include <atomic>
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

namespace open_diffusion::anima {

namespace detail {

// fn(i) for every i in [0, n) on the machine's threads, which take the next i as they finish one. fn must not throw.
template <class F>
inline void parallel_for(size_t n, const F& fn) {
    const size_t threads = std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
    if (threads <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) fn(i);
        });
    for (std::thread& t : pool) t.join();
}

}  // namespace detail

// ComfyUI's "simple" scheduler over ModelSamplingDiscreteFlow (multiplier 1), terminal 0 appended (steps + 1
// values): step k takes entry 1000 - int(k * 1000 / steps) of the table sigma(t) = shift t / (1 + (shift - 1) t),
// t = i / 1000, in float32 as numpy computes it.
inline std::vector<float> sigmas(int steps, float shift) {
    std::vector<float> s(static_cast<size_t>(steps) + 1, 0.f);
    for (int k = 0; k < steps; ++k) {
        const int i = 1000 - static_cast<int>(k * (1000.0 / steps));
        const float t = static_cast<float>(i) / 1000.f;
        s[k] = shift * t / (1.f + (shift - 1.f) * t);
    }
    return s;
}

// MODA for `steps` steps of sig, as bf16 bits (steps * step_bytes / 2 of them). host holds the timestep embedder,
// t_embedding_norm and every adaLN linear in fp32 (anima_pipeline.host_weight_names); the sizes are mod's and the
// host index's shapes. The sums are double; the features' exp / cos / sin are taken in double and rounded, so a
// bf16 can be one step off numpy's where a value sits on a rounding boundary.
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps) {
    const size_t el = mod.at("element").get<size_t>(), blocks = mod.at("blocks").get<size_t>();
    const auto subs = mod.at("sublayers").get<std::vector<std::string>>();
    const size_t slot = mod.at("slot_bytes").get<size_t>() / 2, slots = mod.at("slots").get<size_t>();
    const size_t step_el = mod.at("step_bytes").get<size_t>() / 2;
    const size_t runs = blocks * subs.size();                      // modulated sublayers; run `runs` is the final layer's
    const std::string what = "anima: bundle.json's \"mod\"";
    if (slots != runs + 1 || slot < checked_mul(5, el, what) || step_el < checked_mul(slots, slot, what))
        throw std::runtime_error("anima: unknown MODA layout");
    if (steps == 0) return {};                                     // the layout's check alone (Engine::Impl::init)
    if (steps < 1 || sig.size() < static_cast<size_t>(steps) + 1) throw std::runtime_error("anima: too few sigmas");

    // Sizes: features fd (cos | sin), the embedder's hidden width, adaln_lora's width, the adaLN rank
    const auto shape = [&](const std::string& name) { return host.index->at(name).at("shape").get<std::vector<size_t>>(); };
    const std::vector<size_t> l1 = shape("t_embedder.1.linear_1.weight");
    const size_t hid = l1.at(0), fd = l1.at(1), half = fd / 2;
    const size_t lora_n = shape("t_embedder.1.linear_2.weight").at(0);
    const size_t rank = shape("blocks.0.adaln_modulation_" + subs.at(0) + ".1.weight").at(0);
    if (lora_n < 3 * el) throw std::runtime_error("anima: adaln_lora is narrower than a sublayer's modulation");
    const float* w1 = host.get("t_embedder.1.linear_1.weight", hid * fd);
    const float* w2 = host.get("t_embedder.1.linear_2.weight", lora_n * hid);
    const float* norm = host.get("t_embedding_norm.weight", fd);
    std::vector<const float*> m1(runs + 1), m2(runs + 1);
    for (size_t b = 0; b < blocks; ++b)
        for (size_t i = 0; i < subs.size(); ++i) {
            const std::string key = "blocks." + std::to_string(b) + ".adaln_modulation_" + subs[i];
            m1[b * subs.size() + i] = host.get(key + ".1.weight", rank * fd);
            m2[b * subs.size() + i] = host.get(key + ".2.weight", 3 * el * rank);
        }
    m1[runs] = host.get("final_layer.adaln_modulation.1.weight", rank * fd);
    m2[runs] = host.get("final_layer.adaln_modulation.2.weight", 2 * el * rank);
    const std::vector<float> zeros(std::max({hid, lora_n, rank, 3 * el}), 0.f);

    // Timestep: per step SiLU(emb) and adaln_lora
    std::vector<std::vector<float>> semb(static_cast<size_t>(steps)), lora(static_cast<size_t>(steps));
    detail::parallel_for(static_cast<size_t>(steps), [&](size_t s) {
        const float t = sig[s], c = static_cast<float>(-std::log(10000.0));
        std::vector<float> feat(fd);
        for (size_t i = 0; i < half; ++i) {
            const float f = static_cast<float>(std::exp(static_cast<double>(c * static_cast<float>(i) / static_cast<float>(half))));
            const double a = static_cast<double>(t * f);
            feat[i] = static_cast<float>(std::cos(a));
            feat[half + i] = static_cast<float>(std::sin(a));
        }
        std::vector<float> h = zimage::linear(feat, w1, zeros.data(), hid);
        zimage::silu(h);
        lora[s] = zimage::linear(h, w2, zeros.data(), lora_n);
        double sq = 0;
        for (float v : feat) sq += static_cast<double>(v) * v;
        const double rms = std::sqrt(sq / static_cast<double>(fd) + 1e-6);
        std::vector<float> e(fd);
        for (size_t i = 0; i < fd; ++i) e[i] = static_cast<float>(static_cast<double>(feat[i]) / rms * norm[i]);
        zimage::silu(e);
        semb[s] = std::move(e);
    });

    // Modulation: per step and run (shift, scale, gate), the final layer's (shift, scale)
    std::vector<std::vector<float>> vec(static_cast<size_t>(steps) * (runs + 1));
    detail::parallel_for(vec.size(), [&](size_t j) {
        const size_t s = j / (runs + 1), r = j % (runs + 1), n = (r == runs ? 2 : 3) * el;
        const std::vector<float> h = zimage::linear(semb[s], m1[r], zeros.data(), rank);
        std::vector<float> m = zimage::linear(h, m2[r], zeros.data(), n);
        for (size_t i = 0; i < n; ++i) m[i] += lora[s][i];
        vec[j] = std::move(m);
    });

    // MODA
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    const auto put = [&](uint16_t* dst, const float* v) {
        for (size_t i = 0; i < el; ++i) dst[i] = schedule::bf16_bits(v[i]);
    };
    for (size_t s = 0; s < static_cast<size_t>(steps); ++s) {
        uint16_t* base = out.data() + s * step_el;
        const std::vector<float>* v = vec.data() + s * (runs + 1);
        put(base + 2 * el, v[0].data());                           // block 0's first shift
        put(base + 3 * el, v[0].data() + el);                      // and scale
        for (size_t k = 0; k < runs; ++k) {
            uint16_t* dst = base + (1 + k) * slot;
            put(dst + el, v[k].data() + 2 * el);                   // this sublayer's gate
            put(dst + 2 * el, v[k + 1].data());                    // the next one's shift
            put(dst + 3 * el, v[k + 1].data() + el);               // and scale
        }
    }
    return out;
}

// DT: per step a slot of (slack, dt as fp32, slack). The model's output is the velocity, so the Euler step's dt is
// sigma_{s+1} - sigma_s.
inline std::vector<uint16_t> dt_params(const std::vector<float>& sig, int steps, size_t el, size_t slot_bytes) {
    zimage::check_dt_layout(el, slot_bytes);
    std::vector<uint16_t> p(static_cast<size_t>(steps) * slot_bytes / 2, 0);
    for (int s = 0; s < steps; ++s) {
        const float dt = sig[s + 1] - sig[s];
        std::memcpy(&p[static_cast<size_t>(s) * slot_bytes / 2 + el], &dt, 4);
    }
    return p;
}

}  // namespace open_diffusion::anima

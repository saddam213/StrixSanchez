// FLUX.3 [klein]: what the host computes for a step count, the counterpart of kernels/open_kernels/flux3_pipeline.py's
// flux3_sigmas and mod_vectors / flux3_mod_params (its DT is anima::dt_params).
//
// The model is step-distilled as a flow map: besides the timestep it is given the target timestep, the next
// sigma (0 after the last step), embedded by its own embedder and added to the image tokens' and the text
// tokens' (which take time 0) embeddings. Five modulation heads (early text and image blocks, single blocks'
// text and image rows, the output norm) turn those into shift, scale and gate vectors; the planner's MODF holds
// them in klein's slots of six vectors, the bundle's "mod" entry names which vector goes where.
#pragma once

#include <algorithm>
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

namespace open_diffusion::flux3 {

inline float bf16_round(float x) {
    const uint32_t bits = static_cast<uint32_t>(schedule::bf16_bits(x)) << 16;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

// The pipeline's sigmas with the terminal 0 appended (steps + 1 values): numpy's linspace(1, 1 / steps, steps)
// (in double, then float32) through the scheduler's static shift in float32.
inline std::vector<float> sigmas(int steps, double shift) {
    std::vector<float> s(static_cast<size_t>(steps) + 1, 0.f);
    const float sh = static_cast<float>(shift), sh1 = static_cast<float>(shift - 1.0);
    for (int i = 0; i < steps; ++i) {
        const double step = steps > 1 ? (1.0 / steps - 1.0) / (steps - 1) : 0.0;
        const float x = static_cast<float>(i == steps - 1 && steps > 1 ? 1.0 / steps : 1.0 + step * i);
        s[i] = sh * x / (1.f + sh1 * x);
    }
    return s;
}

// What the transformer turns into features: bf16(bf16(t / 1000) * 1000) of the scheduler's t = float32(sigma * 1000).
inline float model_time(float sigma) {
    const float t = sigma * 1000.f;
    return bf16_round(bf16_round(t / 1000.f) * 1000.f);
}

// Timesteps(256, flip_sin_to_cos, shift 0) of t, rounded to bf16 as the model sees them.
inline std::vector<float> time_features(float t, size_t dim = 256) {
    const size_t half = dim / 2;
    std::vector<float> f(dim);
    const float lg = static_cast<float>(std::log(10000.0));
    for (size_t i = 0; i < half; ++i) {
        const float freq = std::exp(-lg * static_cast<float>(i) / static_cast<float>(half));
        const float a = t * freq;
        f[i] = bf16_round(std::cos(a));
        f[half + i] = bf16_round(std::sin(a));
    }
    return f;
}

// TimestepEmbedding without biases: linear_2(silu(linear_1 feat)).
inline std::vector<float> embed(const zimage::HostTensors& host, const std::string& prefix,
                                const std::vector<float>& feat,
                                size_t hidden) {
    const std::vector<float> zero(hidden, 0.f);
    std::vector<float> h = zimage::linear(feat, host.get(prefix + "linear_1.weight", hidden * feat.size()), zero.data(),
                                          hidden);
    zimage::silu(h);
    return zimage::linear(h, host.get(prefix + "linear_2.weight", hidden * hidden), zero.data(), hidden);
}

// MODF for `steps` steps of sig, as bf16 bits: per step one slot of six vectors per run of mod["runs"], the run's
// vectors at 1, 2, .. (0 and the rest are slack).
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps) {
    const size_t el = mod.at("element").get<size_t>(), slot = mod.at("slot_bytes").get<size_t>() / 2;
    const size_t step_el = mod.at("step_bytes").get<size_t>() / 2;
    const auto& emb = mod.at("embedders");
    // the base (non-distilled) checkpoint has no target embedder: its bundle's "embedders" has no "target", and the
    // image and text tokens take their own time's embedding alone
    const std::string time = emb.at("time").get<std::string>(), target = emb.value("target", std::string());
    const size_t dim = mod.at("features").value("dim", 256);
    zimage::check_mod_layout(zimage::runs_end(mod, el, slot, "flux3"), step_el, "flux3");
    if (steps == 0) return {};
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    const std::vector<float> zero(el, 0.f);
    for (int s = 0; s < steps; ++s) {
        std::vector<float> img = embed(host, time, time_features(model_time(sig[s]), dim), el);
        std::vector<float> txt = embed(host, time, time_features(0.f, dim), el);
        if (!target.empty()) {
            // the target is the next sigma: 0 after the last step
            const std::vector<float> tgt = embed(host, target, time_features(model_time(sig[s + 1]), dim), el);
            for (size_t i = 0; i < el; ++i) {
                img[i] += tgt[i];
                txt[i] += tgt[i];
            }
        }
        zimage::silu(img);
        zimage::silu(txt);
        // every head's chunks, by (head, chunk)
        std::map<std::string, std::vector<float>> vec;
        for (auto& [head, weight] : mod.at("sources").items()) {
            const auto& chunks = mod.at("chunks").at(head);
            const size_t n = chunks.size() * el;
            // a head's activation: as mod["activation"] names it (an edit's references; heads it does not name:
            // img), else txt for the txt* heads, img for the rest
            const std::string on = mod.contains("activation") ? mod.at("activation").value(head, std::string("img"))
                                                               : head.rfind("txt", 0) == 0 ? "txt" : "img";
            const std::vector<float>& act = on == "txt" ? txt : img;
            const std::vector<float> v = zimage::linear(act, host.get(weight.get<std::string>(), n * el),
                                                        std::vector<float>(n, 0.f).data(), n);
            for (size_t c = 0; c < chunks.size(); ++c)
                vec[head + ":" + chunks[c].get<std::string>()].assign(v.begin() + c * el, v.begin() + (c + 1) * el);
        }
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        size_t r = 0;
        for (const auto& run : mod.at("runs")) {
            size_t j = 0;
            for (const auto& key : run.at(1)) {
                const auto& v = vec.at(key.at(0).get<std::string>() + ":" + key.at(1).get<std::string>());
                uint16_t* dst = base + r * slot + (1 + j) * el;
                for (size_t i = 0; i < el; ++i) dst[i] = schedule::bf16_bits(v[i]);
                ++j;
            }
            ++r;
        }
    }
    return out;
}

}  // namespace open_diffusion::flux3

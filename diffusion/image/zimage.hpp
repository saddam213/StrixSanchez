// Z-Image: what the host computes for a step count, the counterpart of kernels/open_kernels/zimage_pipeline.py's
// zimage_sigmas, zimage_mod_params and dt_params.
//
// Z-Image's AdaLN depends on the timestep only: mod = Linear(256, 4 dim)(t_emb) per block, chunked into scale and
// gate for attention and feed-forward, with gate = tanh(gate) and scale = 1 + scale. The planner folds each into
// the RMSNorm weight its dit_ew op multiplies by, so the kernels need no modulation of their own and the engine
// writes one vector per (step, block, run) into MODZ. The layout is the bundle's "mod" entry.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "bounds.hpp"
#include "schedule.hpp"

namespace open_diffusion::zimage {

// The pipeline's sigmas with the terminal 0 appended (steps + 1 values): torch.linspace(1, 1 / steps, steps) in
// float32 through the scheduler's static shift.
inline std::vector<float> sigmas(int steps, float shift) {
    std::vector<float> s(static_cast<size_t>(steps) + 1, 0.f);
    const float start = 1.f, end = 1.f / static_cast<float>(steps);
    const float step = steps > 1 ? (end - start) / static_cast<float>(steps - 1) : 0.f;
    for (int i = 0; i < steps; ++i) {
        // torch.linspace: from the start in the first half, from the end in the second
        const float x = steps == 1 ? start
                      : i < steps / 2 ? start + step * static_cast<float>(i)
                                      : end - step * (static_cast<float>(steps - 1) - static_cast<float>(i));
        s[i] = shift * x / (1.f + (shift - 1.f) * x);
    }
    return s;
}

// The fp32 host tensors by name ("host" of bundle.json: offset and shape).
struct HostTensors {
    const float* data = nullptr;
    size_t floats = 0;
    const nlohmann::json* index = nullptr;

    const float* get(const std::string& name, size_t count) const {
        const auto& e = index->at(name);
        const size_t at = e.at("offset").get<size_t>() / 4;
        const uint64_t n = checked_elements(e.at("shape"), "host weight " + name);
        if (n != count || !in_range(at, n, floats)) throw std::runtime_error("host weight " + name + " has another shape");
        return data + at;
    }
};

// Throws unless what a step of the modulation writes, up to element `end` (exclusive), lies in its step of step_el
// elements: the layout of bundle.json's "mod" is the model's, so every family checks it before writing (and once at
// load, with no steps).
inline void check_mod_layout(uint64_t end, uint64_t step_el, const char* model) {
    if (end > step_el)
        throw std::runtime_error(std::string(model) + ": bundle.json's \"mod\" writes " + std::to_string(end) +
                                 " elements a step, its step_bytes hold " + std::to_string(step_el));
}

// The elements a step of runs writes where mod["runs"] lists them (FLUX.3, Qwen Image 2.1): run r's vectors at slot r,
// at elements (1 + j) el, el each.
inline uint64_t runs_end(const nlohmann::json& mod, size_t el, size_t slot, const char* model) {
    const std::string what = std::string(model) + ": bundle.json's \"mod\"";
    uint64_t end = 0, r = 0;
    for (const auto& run : mod.at("runs")) {
        const uint64_t vectors = run.at(1).size();
        if (vectors > 0)
            end = std::max(end, checked_add(checked_mul(r, slot, what), checked_mul(vectors + 1, el, what), what));
        ++r;
    }
    return end;
}

// Throws unless a DT slot of slot_bytes holds the fp32 dt at element el.
inline void check_dt_layout(size_t el, size_t slot_bytes) {
    if (slot_bytes % 2 || el > slot_bytes / 2 || slot_bytes / 2 - el < 2)
        throw std::runtime_error("bundle.json's \"mod\": a dt slot of " + std::to_string(slot_bytes) +
                                 " bytes does not hold the dt at element " + std::to_string(el));
}

constexpr size_t kLinearThreads = 16;

// y[n] = x[k] . W[n][k] + b[n], W as PyTorch stores a Linear (out, in).
inline std::vector<float> linear(const std::vector<float>& x, const float* w, const float* b, size_t out) {
    const size_t in = x.size();
    std::vector<float> y(out);
    const auto rows = [&](size_t from, size_t to) {
        for (size_t n = from; n < to; ++n) {
            const float* row = w + n * in;
            double acc = 0;
            for (size_t k = 0; k < in; ++k) acc += static_cast<double>(x[k]) * row[k];
            y[n] = static_cast<float>(acc + b[n]);
        }
    };
    // Rows are independent, so a large layer (the modulation of every block at once) is split over threads: each
    // row sums in the same order, the result is the same bit for bit.
    const size_t threads = out * in < (size_t{1} << 22) ? 1 : std::min<size_t>(kLinearThreads, out);
    if (threads < 2) {
        rows(0, out);
        return y;
    }
    std::vector<std::thread> workers;
    for (size_t t = 0; t < threads; ++t)
        workers.emplace_back(rows, out * t / threads, out * (t + 1) / threads);
    for (auto& worker : workers) worker.join();
    return y;
}

inline void silu(std::vector<float>& x) {
    for (float& v : x) v = v / (1.f + std::exp(-v));
}

// The module a block's tag names: "nr0" -> "noise_refiner.0.", "l12" -> "layers.12.".
inline std::string block_prefix(const std::string& tag) {
    if (tag.rfind("nr", 0) == 0) return "noise_refiner." + tag.substr(2) + ".";
    if (tag.rfind("l", 0) == 0) return "layers." + tag.substr(1) + ".";
    throw std::runtime_error("unknown block " + tag);
}

// MODZ for `steps` steps of sig, as bf16 bits: per step, for each modulated block four runs of one vector
// (attention norm x scale, attention output norm x gate, then the same for the feed-forward), then the final
// layer's scale. A run is a slot of (slack, vector, slack), the final layer's (slack, shift = 0, scale, slack).
inline std::vector<uint16_t> mod_params(const HostTensors& host, const nlohmann::json& mod,
                                        const std::vector<float>& sig,
                                        int steps, float t_scale) {
    const size_t el = mod.at("element").get<size_t>(), slot = mod.at("slot_bytes").get<size_t>() / 2;
    const size_t fin = mod.at("final_offset").get<size_t>() / 2, step_el = mod.at("step_bytes").get<size_t>() / 2;
    const auto blocks = mod.at("blocks").get<std::vector<std::string>>();
    // a block's four runs at slots 4 k .. 4 k + 3 (each written at el .. 2 el), the final layer's at fin + 2 el
    const std::string what = "z-image: bundle.json's \"mod\"";
    const uint64_t run_end = blocks.empty() ? 0 : checked_add(checked_mul(4 * blocks.size() - 1, slot, what), 2 * el, what);
    check_mod_layout(std::max(run_end, checked_add(fin, checked_mul(3, el, what), what)), step_el, "z-image");
    const size_t dim = 256, mid = 1024;
    static const char* norms[4] = {"attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"};
    static const int chunk[4] = {0, 1, 2, 3};                       // scale_msa, gate_msa, scale_mlp, gate_mlp
    std::vector<uint16_t> out(static_cast<size_t>(steps) * step_el, 0);
    for (int s = 0; s < steps; ++s) {
        // TimestepEmbedder of t * t_scale, t = (1000 - 1000 sigma) / 1000: cos | sin of 128 frequencies
        const float t = (1000.f - sig[s] * 1000.f) / 1000.f * t_scale;
        std::vector<float> feat(dim);
        for (size_t i = 0; i < dim / 2; ++i) {
            const float f = std::exp(-std::log(10000.f) * static_cast<float>(i) / static_cast<float>(dim / 2));
            feat[i] = std::cos(t * f);
            feat[dim / 2 + i] = std::sin(t * f);
        }
        std::vector<float> h = linear(feat, host.get("t_embedder.mlp.0.weight", mid * dim),
                                      host.get("t_embedder.mlp.0.bias", mid), mid);
        silu(h);
        const std::vector<float> emb = linear(h, host.get("t_embedder.mlp.2.weight", dim * mid),
                                              host.get("t_embedder.mlp.2.bias", dim), dim);
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        for (size_t k = 0; k < blocks.size(); ++k) {
            const std::string p = block_prefix(blocks[k]);
            const std::vector<float> m = linear(emb, host.get(p + "adaLN_modulation.0.weight", 4 * el * dim),
                                                host.get(p + "adaLN_modulation.0.bias", 4 * el), 4 * el);
            for (int r = 0; r < 4; ++r) {
                const float* w = host.get(p + norms[r] + ".weight", el);
                const float* v = m.data() + static_cast<size_t>(chunk[r]) * el;
                uint16_t* dst = base + (k * 4 + r) * slot + el;
                const bool gate = r % 2 == 1;
                for (size_t i = 0; i < el; ++i)
                    dst[i] = schedule::bf16_bits(w[i] * (gate ? std::tanh(v[i]) : 1.f + v[i]));
            }
        }
        // the final layer: Linear(SiLU(emb)); dit_ew's LayerNorm op adds the 1
        std::vector<float> e = emb;
        silu(e);
        const std::vector<float> scale = linear(e, host.get("all_final_layer.2-1.adaLN_modulation.1.weight", el * dim),
                                                host.get("all_final_layer.2-1.adaLN_modulation.1.bias", el), el);
        uint16_t* dst = base + fin + 2 * el;
        for (size_t i = 0; i < el; ++i) dst[i] = schedule::bf16_bits(scale[i]);
    }
    return out;
}

// DT: per step a slot of (slack, dt as fp32, slack). The model's output is minus the velocity, so the Euler
// step's dt is sigma_s - sigma_{s+1}.
inline std::vector<uint16_t> dt_params(const std::vector<float>& sig, int steps, size_t el, size_t slot_bytes) {
    check_dt_layout(el, slot_bytes);
    std::vector<uint16_t> p(static_cast<size_t>(steps) * slot_bytes / 2, 0);
    for (int s = 0; s < steps; ++s) {
        const float dt = sig[s] - sig[s + 1];
        std::memcpy(&p[static_cast<size_t>(s) * slot_bytes / 2 + el], &dt, 4);
    }
    return p;
}

}  // namespace open_diffusion::zimage

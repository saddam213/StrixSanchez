// The Qwen3 decoder layers the CPU text paths share (ideogram_text.hpp, h3_text.hpp, acestep_text.hpp; moss_text.hpp
// takes the dims, the RoPE frequencies and SwiGLU, anima_text.hpp the dims), on cpu_text.hpp's threads, GEMM and row
// operations:
//
//   Qwen3Dims         an entry's shapes and constants ("qwen", or acestep's "encoder").
//   Qwen3Layer        a layer's weights (layers.<l>. of a TextWeights): pre-norm, x += attention(norm(x)),
//                     x += mlp(norm(x)). Every norm (the layer norms, the q / k norms) is x / sqrt(mean(x^2) + eps)
//                     * w. The attention: q_proj, k_proj and v_proj (no biases), q and k RMSNorm per head, rotate-half
//                     RoPE on all dims at the token's index (tables rounded to bf16), causal or bidirectional, query
//                     head h on key / value head h / (heads / kv_heads), scale 1 / sqrt(head_dim), then o_proj; a
//                     layer with a window sees the keys j with |i - j| <= window. The MLP is SwiGLU.
//   run_qwen3_layers  the layers over the residual stream x [rows, dim] in place, after_layer(l, x) after each.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "cpu_weights.hpp"

namespace open_diffusion::cpu_text {

struct Qwen3Dims {
    size_t layers = 0, dim = 0, ffn = 0, vocab = 0, heads = 0, kv_heads = 0, head_dim = 0;
    double theta = 0;
    float eps = 0;

    // Heads that group, head dims that rotate in halves
    bool attention_ok() const { return heads != 0 && kv_heads != 0 && heads % kv_heads == 0 && head_dim % 2 == 0; }
};

// The shapes of j; a stack of its own (stack) also has its layers and vocab.
inline Qwen3Dims qwen3_dims(const nlohmann::json& j, bool stack = true) {
    Qwen3Dims d;
    if (stack) {
        d.layers = j.at("layers").get<size_t>();
        d.vocab = j.at("vocab").get<size_t>();
    }
    d.dim = j.at("dim").get<size_t>();
    d.ffn = j.at("ffn").get<size_t>();
    d.heads = j.at("heads").get<size_t>();
    d.kv_heads = j.at("kv_heads").get<size_t>();
    d.head_dim = j.at("head_dim").get<size_t>();
    d.theta = j.at("theta").get<double>();
    d.eps = j.at("eps").get<float>();
    return d;
}

struct Qwen3Layer {
    const float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    Linear q, k, v, o, gate, up, down;
    size_t window = 0;                                                         // |i - j| <= window; 0: all keys
};

// The layer at prefix ("language_model.layers.3.").
inline Qwen3Layer qwen3_layer(TextWeights& w, const std::string& p, const Qwen3Dims& d, size_t window = 0) {
    const size_t D = d.dim, F = d.ffn, hd = d.head_dim, qd = d.heads * hd, kvd = d.kv_heads * hd;
    Qwen3Layer L;
    L.in_norm = w.f32(p + "input_layernorm.weight", {D});
    L.q = w.linear(p + "self_attn.q_proj.weight", qd, D);
    L.k = w.linear(p + "self_attn.k_proj.weight", kvd, D);
    L.v = w.linear(p + "self_attn.v_proj.weight", kvd, D);
    L.q_norm = w.f32(p + "self_attn.q_norm.weight", {hd});
    L.k_norm = w.f32(p + "self_attn.k_norm.weight", {hd});
    L.o = w.linear(p + "self_attn.o_proj.weight", D, qd);
    L.post_norm = w.f32(p + "post_attention_layernorm.weight", {D});
    L.gate = w.linear(p + "mlp.gate_proj.weight", F, D);
    L.up = w.linear(p + "mlp.up_proj.weight", F, D);
    L.down = w.linear(p + "mlp.down_proj.weight", D, F);
    L.window = window;
    return L;
}

// RoPE frequencies of rotate-half over `dims` dims: pair i < pairs turns by theta^(-2i / dims) a position.
inline std::vector<float> rope_inv(double theta, size_t pairs, size_t dims) {
    std::vector<float> inv(pairs);
    for (size_t i = 0; i < pairs; ++i)
        inv[i] = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(dims))));
    return inv;
}

// SwiGLU into a GEMM input: y = bf16(silu(gate) up) per row of n values (gate and up row stride ld, y ldy); gate is
// overwritten with silu(gate).
inline void swiglu_bf16(Pool& pool, Isa isa, float* gate, const float* up, size_t ld, size_t rows, size_t n, uint16_t* y,
                        size_t ldy) {
    pool.run(rows, [&](size_t t) {
        sigmoid_row(isa, gate + t * ld, n, true);
        bf16_row(isa, gate + t * ld, up + t * ld, 1.f, y + t * ldy, n);
    });
}

// attention for a layer with a window: bidirectional, query i sees the keys j with |i - j| <= window. q [n, heads,
// dim] and o (row strides ldq, ldo), k and v [n, kv_heads, dim] (ldk, ldv); query head h reads key / value head
// h / (heads / kv_heads). The keys are transposed first so that a query's scores are one pass over its band of them.
inline void window_attention(Pool& pool, const float* q, size_t ldq, const float* k, size_t ldk, const float* v,
                             size_t ldv, float* o, size_t ldo, size_t n, size_t heads, size_t kv_heads, size_t dim,
                             float scale, size_t window) {
    avector<float> kt(kv_heads * dim * n);
    pool.run(kv_heads, [&](size_t g) {
        const size_t N = n, D = dim;                                         // locals, so that MSVC vectorizes
        float* dst = kt.data() + g * D * N;
        for (size_t j = 0; j < N; ++j) {
            const float* src = k + j * ldk + g * D;
            for (size_t d = 0; d < D; ++d) dst[d * N + j] = src[d];
        }
    });
    const size_t QB = 16, blocks = (n + QB - 1) / QB, group = heads / kv_heads;
    pool.run(heads * blocks, [&](size_t job) {
        const size_t N = n, D = dim, W = window;
        const size_t h = job / blocks, g = h / group, i0 = job % blocks * QB, i1 = std::min(N, i0 + QB);
        std::vector<float> sv(std::min(N, 2 * W + 1)), av(D);
        float* s = sv.data();
        float* acc = av.data();
        for (size_t i = i0; i < i1; ++i) {
            // Scores of the keys j0 .. j1 - 1, softmax
            const size_t j0 = i > W ? i - W : 0, j1 = std::min(N, i + W + 1), m = j1 - j0;
            const float* qi = q + i * ldq + h * D;
            for (size_t j = 0; j < m; ++j) s[j] = 0.f;
            for (size_t d = 0; d < D; ++d) {
                const float qd = qi[d];
                const float* kd = kt.data() + (g * D + d) * N + j0;
                for (size_t j = 0; j < m; ++j) s[j] += qd * kd[j];
            }
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < m; ++j) {
                s[j] *= scale;
                mx = std::max(mx, s[j]);
            }
            double sum = 0;
            for (size_t j = 0; j < m; ++j) {
                s[j] = std::exp(s[j] - mx);
                sum += s[j];
            }
            // The values
            for (size_t d = 0; d < D; ++d) acc[d] = 0.f;
            for (size_t j = 0; j < m; ++j) {
                const float p = s[j];
                const float* vj = v + (j0 + j) * ldv + g * D;
                for (size_t d = 0; d < D; ++d) acc[d] += p * vj[d];
            }
            const float inv = static_cast<float>(1.0 / sum);
            float* oi = o + i * ldo + h * D;
            for (size_t d = 0; d < D; ++d) oi[d] = acc[d] * inv;
        }
    });
}

// Called after layer l with the residual stream x [rows, dim].
using Qwen3LayerFn = std::function<void(size_t l, const float* x)>;

// Layers [0, count) over x [T, d.dim] in place, token t at position t; causal or bidirectional (a layer with a
// window smaller than the rows: its band). after_layer (or null) sees the stream after each layer.
inline void run_qwen3_layers(Pool& pool, Isa isa, const Qwen3Dims& d, const Qwen3Layer* layers, size_t count, bool causal,
                             float* x, size_t T, const Qwen3LayerFn& after_layer = nullptr) {
    const size_t D = d.dim, F = d.ffn, hd = d.head_dim, H = d.heads, KV = d.kv_heads;
    const size_t qd = H * hd, kvd = KV * hd, half = hd / 2;
    // bf16 GEMM input; + 32 values (64 bytes) so that consecutive rows do not map to the same cache sets
    const size_t ldx = std::max({D, F, qd}) + 32;
    avector<float> qkv(T * (qd + 2 * kvd)), core(T * qd), gate(T * F), up(T * F);
    avector<uint16_t> xb(T * ldx);

    // RoPE: position t, pair i turns by t theta^(-2i / head_dim)
    std::vector<float> cs, sn;
    rope_table(T, rope_inv(d.theta, half, hd), cs, sn);

    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    for (size_t l = 0; l < count; ++l) {
        const Qwen3Layer& L = layers[l];
        // Attention: projections
        float* q = qkv.data();
        float* k = q + T * qd;
        float* v = k + T * kvd;
        rms_norm_bf16(pool, isa, x, T, D, L.in_norm, d.eps, xb.data(), ldx);
        gemm(pool, isa, T, {{xb.data(), ldx, &L.q, q, qd, false}, {xb.data(), ldx, &L.k, k, kvd, false},
                            {xb.data(), ldx, &L.v, v, kvd, false}});
        // q / k RMSNorm per head, RoPE
        pool.run(T, [&](size_t t) {
            for (size_t h = 0; h < H; ++h) {
                float* qh = q + t * qd + h * hd;
                rms_row(qh, qh, hd, L.q_norm, d.eps);
                rotate(qh, half, 0, half, cs.data() + t * half, sn.data() + t * half);
            }
            for (size_t h = 0; h < KV; ++h) {
                float* kh = k + t * kvd + h * hd;
                rms_row(kh, kh, hd, L.k_norm, d.eps);
                rotate(kh, half, 0, half, cs.data() + t * half, sn.data() + t * half);
            }
        });
        // Attention (causal, all keys, or the window: all keys too when it spans them), o_proj
        if (L.window == 0 || L.window + 1 >= T)
            attention(pool, q, qd, k, kvd, v, kvd, core.data(), qd, T, H, KV, hd, scale, causal);
        else
            window_attention(pool, q, qd, k, kvd, v, kvd, core.data(), qd, T, H, KV, hd, scale, L.window);
        pool.run(T, [&](size_t t) { bf16_row(isa, core.data() + t * qd, nullptr, 1.f, xb.data() + t * ldx, qd); });
        gemm(pool, isa, T, {{xb.data(), ldx, &L.o, x, D, true}});
        // SwiGLU
        rms_norm_bf16(pool, isa, x, T, D, L.post_norm, d.eps, xb.data(), ldx);
        gemm(pool, isa, T, {{xb.data(), ldx, &L.gate, gate.data(), F, false}, {xb.data(), ldx, &L.up, up.data(), F, false}});
        swiglu_bf16(pool, isa, gate.data(), up.data(), F, T, F, xb.data(), ldx);
        gemm(pool, isa, T, {{xb.data(), ldx, &L.down, x, D, true}});
        if (after_layer) after_layer(l, x);
    }
}

}  // namespace open_diffusion::cpu_text

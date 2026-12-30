// Anima's text path on the CPU, once per image: what ComfyUI's Anima makes of a prompt's two token lists, the
// context [rows, 1024] the transformer's cross attention reads (kernels/utilities/dit-chain/export_anima_text.py
// writes the weights and the bundle's "text" entry; the shapes and constants below are that entry's).
//
//   Qwen3-0.6B (comfy/text_encoders/llama.py Qwen3_06B, layer "last"): the Qwen ids through 28 pre-norm layers
//     (RMSNorm eps 1e-6; causal attention with 16 query heads and 8 key / value heads of 128, q and k RMSNorm per
//     head, rotate-half RoPE theta 1e6; SwiGLU 1024 -> 3072 -> 1024), then the final norm: the states [n, 1024].
//   The LLM adapter (comfy/ldm/anima/model.py LLMAdapter, the transformer file's llm_adapter): the T5 ids through
//     its embedding [32128, 1024] and 6 blocks of self attention, cross attention to the Qwen states and an MLP
//     (1024 -> 4096 -> 1024, exact GELU, biases), each on an RMSNorm of the stream and added to it; 16 heads of 64,
//     q and k RMSNorm(64), rotate-half RoPE theta 1e4 (queries and the self attention's keys at the T5 positions,
//     the cross attention's keys at the Qwen positions), no masks. Then out_proj and an RMSNorm.
//   The context: one row per T5 token, then zero rows (preprocess_text_embeds, the prompt weights all 1).
//
// Its file holds bf16, as the checkpoints do, with a Linear's weight transposed to [in, out]. The constructor
// converts the Linears, norms and biases to fp32 (about 2.2 GB); the two embedding tables stay bf16 (0.38 GB) and a
// row is converted when it is looked up. Everything is computed in fp32 (the norms' and attention's sums in double).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "anima.hpp"
#include "cpu_weights.hpp"
#include "qwen3_layers.hpp"

namespace open_diffusion::anima {

namespace text_ops {

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// y = x W + b (add: y += x W + b), x [rows, K] row-major, W [K, N] (a Linear's weight transposed), b null or [N].
struct Gemm {
    const float* x;
    size_t rows, K;
    const float* w;
    const float* b;
    float* y;
    size_t N;
    bool add;
};

// The products of a batch on all threads. A job is 32 columns of one product for all its rows, 8 rows at a time:
// its columns of W come from memory once and from the core's cache for the next 8. Each sum runs over K in order.
constexpr size_t NB = 32, TB = 8;

inline void gemm(const std::vector<Gemm>& batch) {
    std::vector<std::pair<size_t, size_t>> jobs;
    for (size_t g = 0; g < batch.size(); ++g)
        for (size_t n0 = 0; n0 < batch[g].N; n0 += NB) jobs.emplace_back(g, n0);
    detail::parallel_for(jobs.size(), [&](size_t j) {
        const Gemm& g = batch[jobs[j].first];
        const size_t n0 = jobs[j].second, nb = std::min(NB, g.N - n0);
        float acc[TB][NB];
        for (size_t t0 = 0; t0 < g.rows; t0 += TB) {
            const size_t tb = std::min(TB, g.rows - t0);
            for (size_t t = 0; t < tb; ++t) std::fill(acc[t], acc[t] + NB, 0.f);
            for (size_t k = 0; k < g.K; ++k) {
                const float* w = g.w + k * g.N + n0;
                for (size_t t = 0; t < tb; ++t) {
                    const float a = g.x[(t0 + t) * g.K + k];
                    float* r = acc[t];
                    if (nb == NB)
                        for (size_t c = 0; c < NB; ++c) r[c] += a * w[c];
                    else
                        for (size_t c = 0; c < nb; ++c) r[c] += a * w[c];
                }
            }
            for (size_t t = 0; t < tb; ++t) {
                float* y = g.y + (t0 + t) * g.N + n0;
                for (size_t c = 0; c < nb; ++c) {
                    const float v = g.b ? acc[t][c] + g.b[n0 + c] : acc[t][c];
                    y[c] = g.add ? y[c] + v : v;
                }
            }
        }
    });
}

// y = x / sqrt(mean(x^2) + eps) * w for each row of n values (y may be x).
inline void rms_norm(const float* x, float* y, size_t rows, size_t n, const float* w, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* a = x + r * n;
        float* o = y + r * n;
        double sq = 0;
        for (size_t i = 0; i < n; ++i) sq += static_cast<double>(a[i]) * a[i];
        const float s = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + static_cast<double>(eps)));
        for (size_t i = 0; i < n; ++i) o[i] = a[i] * s * w[i];
    }
}

// cos and sin [positions, half] of rotate-half RoPE over 2 half dims: position p, pair i turns by p theta^(-i / half).
inline void rope_table(size_t positions, size_t half, double theta, std::vector<float>& cs, std::vector<float>& sn) {
    cs.resize(positions * half);
    sn.resize(positions * half);
    for (size_t i = 0; i < half; ++i) {
        const float inv = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(i) / static_cast<double>(half)));
        for (size_t p = 0; p < positions; ++p) {
            const double a = static_cast<double>(static_cast<float>(p) * inv);
            cs[p * half + i] = static_cast<float>(std::cos(a));
            sn[p * half + i] = static_cast<float>(std::sin(a));
        }
    }
}

// x [rows, heads, dim] in place, row r at position r: (a, b) = (x_i, x_{i + dim / 2}) -> (a cos - b sin, b cos + a sin).
inline void rope(float* x, size_t rows, size_t heads, size_t dim, const std::vector<float>& cs, const std::vector<float>& sn) {
    const size_t half = dim / 2;
    for (size_t r = 0; r < rows; ++r)
        for (size_t h = 0; h < heads; ++h) {
            float* v = x + (r * heads + h) * dim;
            const float* c = cs.data() + r * half;
            const float* s = sn.data() + r * half;
            for (size_t i = 0; i < half; ++i) {
                const float a = v[i], b = v[i + half];
                v[i] = a * c[i] - b * s[i];
                v[i + half] = b * c[i] + a * s[i];
            }
        }
}

// o = softmax(q k^T / sqrt(dim)) v per head: q and o [tq, heads, dim], k and v [tk, kv_heads, dim], query head h
// reading key / value head h / (heads / kv_heads); causal: query i sees keys 0..i.
inline void attention(const float* q, const float* k, const float* v, float* o, size_t tq, size_t tk, size_t heads,
                      size_t kv_heads, size_t dim, bool causal) {
    const size_t group = heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    detail::parallel_for(heads * tq, [&](size_t job) {
        const size_t h = job / tq, i = job % tq, g = h / group, n = causal ? std::min(i + 1, tk) : tk;
        std::vector<double> p(n), acc(dim, 0.0);
        const float* qi = q + (i * heads + h) * dim;
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < n; ++j) {
            const float* kj = k + (j * kv_heads + g) * dim;
            double s = 0;
            for (size_t d = 0; d < dim; ++d) s += static_cast<double>(qi[d]) * kj[d];
            p[j] = s * scale;
            mx = std::max(mx, p[j]);
        }
        double sum = 0;
        for (size_t j = 0; j < n; ++j) {
            p[j] = std::exp(p[j] - mx);
            sum += p[j];
        }
        for (size_t j = 0; j < n; ++j) {
            const float* vj = v + (j * kv_heads + g) * dim;
            for (size_t d = 0; d < dim; ++d) acc[d] += p[j] * vj[d];
        }
        float* oi = o + (i * heads + h) * dim;
        for (size_t d = 0; d < dim; ++d) oi[d] = static_cast<float>(acc[d] / sum);
    });
}

}  // namespace text_ops

class TextEncoder {
public:
    // Reads text["file"] through text (bundle.json's "text" entry).
    TextEncoder(const ModelFiles& files, const nlohmann::json& text);

    // The context [rows, 1024] float32 row-major for a prompt's ids (the shim's: the tokenizers' ids without special
    // tokens, then the entry's eos ids), zero rows past the T5 tokens. An empty Qwen list is ComfyUI's [qwen_empty].
    // T5 tokens past `rows` cannot be context rows: the adapter gets the first `rows` of them (ComfyUI would give
    // the transformer a longer context; the NPU's cross attention has `rows` keys).
    std::vector<float> context(const std::vector<int32_t>& qwen_ids, const std::vector<int32_t>& t5_ids, int rows) const;

private:
    using Dims = cpu_text::Qwen3Dims;
    struct QwenLayer {
        const float *in_norm, *q, *k, *v, *o, *q_norm, *k_norm, *post_norm, *gate, *up, *down;
    };
    struct Attention {
        const float *norm, *q, *k, *v, *o, *q_norm, *k_norm;
    };
    struct Block {
        Attention self, cross;
        const float *norm_mlp, *mlp0_w, *mlp0_b, *mlp2_w, *mlp2_b;
    };

    std::vector<float> qwen(const std::vector<int32_t>& ids) const;
    std::vector<float> adapter(const std::vector<float>& src, size_t src_rows, const std::vector<int32_t>& ids) const;

    Dims qwen_dims_{}, adapter_dims_{};
    size_t src_dim_ = 0;
    bool final_norm_ = true;
    int32_t qwen_empty_ = 151643;
    std::vector<QwenLayer> qwen_;
    std::vector<Block> blocks_;
    const float *q_final_ = nullptr, *out_w_ = nullptr, *out_b_ = nullptr, *out_norm_ = nullptr;
    std::vector<uint16_t> q_embed_, a_embed_;
    std::vector<std::vector<float>> store_;                        // the fp32 tensors the pointers above point into
};

inline TextEncoder::TextEncoder(const ModelFiles& files, const nlohmann::json& text) {
    // Shapes and constants
    const auto dims = [](const nlohmann::json& j) {
        const Dims d = cpu_text::qwen3_dims(j);
        if (!d.attention_ok()) throw std::runtime_error("anima: unknown attention shape in the text entry");
        return d;
    };
    qwen_dims_ = dims(text.at("qwen"));
    adapter_dims_ = dims(text.at("adapter"));
    final_norm_ = text.at("qwen").value("final_norm", true);
    src_dim_ = text.at("adapter").at("source_dim").get<size_t>();
    qwen_empty_ = text.value("qwen_empty", 151643);
    if (src_dim_ != qwen_dims_.dim || text.at("dtype").get<std::string>() != "bf16")
        throw std::runtime_error("anima: unknown text weights");

    // Weights: bf16 read at each tensor's offset, checked against its stored shape
    const cpu_text::TensorIndex index(text.at("tensors"), "anima: text weight ");
    const std::filesystem::path base_file = files.path(text.at("file").get<std::string>());
    const uint64_t base_size = std::filesystem::is_regular_file(base_file) ? std::filesystem::file_size(base_file) : 0;
    if (base_size == 0) throw std::runtime_error("anima: cannot open " + base_file.string());
    // a user's transformer (transformer_pack.cpp): its LLM adapter from a file of its own ("overlay")
    cpu_text::TensorIndex overlay;
    std::filesystem::path overlay_file;
    uint64_t overlay_size = 0;
    if (text.contains("overlay")) {
        overlay = cpu_text::TensorIndex(text.at("overlay").at("tensors"), "anima: text weight ");
        overlay_file = files.path(text.at("overlay").at("file").get<std::string>());
        overlay_size = std::filesystem::file_size(overlay_file);
    }
    const auto read = [&](const std::string& name, const std::vector<size_t>& shape, bool linear) {
        const bool over = overlay.contains(name);
        const nlohmann::json& e = (over ? overlay : index).find(name, shape, nullptr);
        const std::filesystem::path& file = over ? overlay_file : base_file;
        const uint64_t size = over ? overlay_size : base_size;
        if (e.value("transposed", false) != linear) throw std::runtime_error("anima: text weight " + name + " has another shape");
        std::vector<uint16_t> raw(cpu_text::elements(shape));
        const uint64_t at = e.at("offset").get<uint64_t>(), bytes = raw.size() * 2;
        if (at + bytes > size) throw std::runtime_error("anima: " + file.string() + " ends inside " + name);
        raw.resize(raw.size() + 2048);                       // an unbuffered read writes whole pages
        cpu_text::read_file(file, at, bytes, reinterpret_cast<char*>(raw.data()), 1);
        raw.resize(bytes / 2);
        return raw;
    };
    const auto f32 = [&](const std::string& name, const std::vector<size_t>& shape, bool linear = false) {
        const std::vector<uint16_t> raw = read(name, shape, linear);
        std::vector<float> w(raw.size());
        const size_t chunk = size_t(1) << 16;
        detail::parallel_for((raw.size() + chunk - 1) / chunk, [&](size_t c) {
            for (size_t i = c * chunk, end = std::min(raw.size(), (c + 1) * chunk); i < end; ++i) w[i] = text_ops::bf16_to_f32(raw[i]);
        });
        store_.push_back(std::move(w));
        return static_cast<const float*>(store_.back().data());
    };

    // Qwen3
    const size_t D = qwen_dims_.dim, hd = qwen_dims_.head_dim, qd = qwen_dims_.heads * hd, kvd = qwen_dims_.kv_heads * hd;
    q_embed_ = read("qwen3.embed_tokens.weight", {qwen_dims_.vocab, D}, false);
    for (size_t l = 0; l < qwen_dims_.layers; ++l) {
        const std::string p = "qwen3.layers." + std::to_string(l) + ".";
        QwenLayer L;
        L.in_norm = f32(p + "input_layernorm.weight", {D});
        L.q = f32(p + "self_attn.q_proj.weight", {D, qd}, true);
        L.k = f32(p + "self_attn.k_proj.weight", {D, kvd}, true);
        L.v = f32(p + "self_attn.v_proj.weight", {D, kvd}, true);
        L.o = f32(p + "self_attn.o_proj.weight", {qd, D}, true);
        L.q_norm = f32(p + "self_attn.q_norm.weight", {hd});
        L.k_norm = f32(p + "self_attn.k_norm.weight", {hd});
        L.post_norm = f32(p + "post_attention_layernorm.weight", {D});
        L.gate = f32(p + "mlp.gate_proj.weight", {D, qwen_dims_.ffn}, true);
        L.up = f32(p + "mlp.up_proj.weight", {D, qwen_dims_.ffn}, true);
        L.down = f32(p + "mlp.down_proj.weight", {qwen_dims_.ffn, D}, true);
        qwen_.push_back(L);
    }
    q_final_ = f32("qwen3.norm.weight", {D});

    // The LLM adapter
    const size_t A = adapter_dims_.dim, ad = adapter_dims_.head_dim, inner = adapter_dims_.heads * ad;
    a_embed_ = read("llm_adapter.embed.weight", {adapter_dims_.vocab, A}, false);
    const auto attn = [&](const std::string& p, const std::string& kind, size_t src) {
        Attention t;
        t.norm = f32(p + "norm_" + kind + ".weight", {A});
        const std::string m = p + kind + ".";
        t.q = f32(m + "q_proj.weight", {A, inner}, true);
        t.k = f32(m + "k_proj.weight", {src, inner}, true);
        t.v = f32(m + "v_proj.weight", {src, inner}, true);
        t.o = f32(m + "o_proj.weight", {inner, A}, true);
        t.q_norm = f32(m + "q_norm.weight", {ad});
        t.k_norm = f32(m + "k_norm.weight", {ad});
        return t;
    };
    for (size_t b = 0; b < adapter_dims_.layers; ++b) {
        const std::string p = "llm_adapter.blocks." + std::to_string(b) + ".";
        Block B;
        B.self = attn(p, "self_attn", A);
        B.cross = attn(p, "cross_attn", src_dim_);
        B.norm_mlp = f32(p + "norm_mlp.weight", {A});
        B.mlp0_w = f32(p + "mlp.0.weight", {A, adapter_dims_.ffn}, true);
        B.mlp0_b = f32(p + "mlp.0.bias", {adapter_dims_.ffn});
        B.mlp2_w = f32(p + "mlp.2.weight", {adapter_dims_.ffn, A}, true);
        B.mlp2_b = f32(p + "mlp.2.bias", {A});
        blocks_.push_back(B);
    }
    out_w_ = f32("llm_adapter.out_proj.weight", {A, A}, true);
    out_b_ = f32("llm_adapter.out_proj.bias", {A});
    out_norm_ = f32("llm_adapter.norm.weight", {A});
}

inline std::vector<float> TextEncoder::qwen(const std::vector<int32_t>& ids) const {
    using namespace text_ops;
    const size_t T = ids.size(), D = qwen_dims_.dim, hd = qwen_dims_.head_dim, qd = qwen_dims_.heads * hd, kvd = qwen_dims_.kv_heads * hd, F = qwen_dims_.ffn;
    std::vector<float> x(T * D), xn(T * D), q(T * qd), k(T * kvd), v(T * kvd), att(T * qd), g(T * F), u(T * F);
    for (size_t t = 0; t < T; ++t)
        for (size_t i = 0; i < D; ++i) x[t * D + i] = bf16_to_f32(q_embed_[static_cast<size_t>(ids[t]) * D + i]);
    std::vector<float> cs, sn;
    rope_table(T, hd / 2, qwen_dims_.theta, cs, sn);
    for (const QwenLayer& L : qwen_) {
        // Attention
        rms_norm(x.data(), xn.data(), T, D, L.in_norm, qwen_dims_.eps);
        gemm({{xn.data(), T, D, L.q, nullptr, q.data(), qd, false},
              {xn.data(), T, D, L.k, nullptr, k.data(), kvd, false},
              {xn.data(), T, D, L.v, nullptr, v.data(), kvd, false}});
        rms_norm(q.data(), q.data(), T * qwen_dims_.heads, hd, L.q_norm, qwen_dims_.eps);
        rms_norm(k.data(), k.data(), T * qwen_dims_.kv_heads, hd, L.k_norm, qwen_dims_.eps);
        rope(q.data(), T, qwen_dims_.heads, hd, cs, sn);
        rope(k.data(), T, qwen_dims_.kv_heads, hd, cs, sn);
        attention(q.data(), k.data(), v.data(), att.data(), T, T, qwen_dims_.heads, qwen_dims_.kv_heads, hd, true);
        gemm({{att.data(), T, qd, L.o, nullptr, x.data(), D, true}});
        // SwiGLU
        rms_norm(x.data(), xn.data(), T, D, L.post_norm, qwen_dims_.eps);
        gemm({{xn.data(), T, D, L.gate, nullptr, g.data(), F, false}, {xn.data(), T, D, L.up, nullptr, u.data(), F, false}});
        detail::parallel_for(T, [&](size_t t) {
            for (size_t i = t * F; i < (t + 1) * F; ++i) g[i] = g[i] / (1.f + std::exp(-g[i])) * u[i];
        });
        gemm({{g.data(), T, F, L.down, nullptr, x.data(), D, true}});
    }
    if (final_norm_) rms_norm(x.data(), x.data(), T, D, q_final_, qwen_dims_.eps);
    return x;
}

inline std::vector<float> TextEncoder::adapter(const std::vector<float>& src, size_t S, const std::vector<int32_t>& ids) const {
    using namespace text_ops;
    const size_t T = ids.size(), A = adapter_dims_.dim, hd = adapter_dims_.head_dim, H = adapter_dims_.heads, inner = H * hd, F = adapter_dims_.ffn, SD = src_dim_;
    std::vector<float> x(T * A), xn(T * A), q(T * inner), k(std::max(T, S) * inner), v(std::max(T, S) * inner),
        att(T * inner), h(T * F), y(T * A);
    for (size_t t = 0; t < T; ++t)
        for (size_t i = 0; i < A; ++i) x[t * A + i] = bf16_to_f32(a_embed_[static_cast<size_t>(ids[t]) * A + i]);
    std::vector<float> cs, sn;
    rope_table(std::max(T, S), hd / 2, adapter_dims_.theta, cs, sn);
    for (const Block& B : blocks_) {
        // Self attention: queries and keys at the T5 positions
        rms_norm(x.data(), xn.data(), T, A, B.self.norm, adapter_dims_.eps);
        gemm({{xn.data(), T, A, B.self.q, nullptr, q.data(), inner, false},
              {xn.data(), T, A, B.self.k, nullptr, k.data(), inner, false},
              {xn.data(), T, A, B.self.v, nullptr, v.data(), inner, false}});
        rms_norm(q.data(), q.data(), T * H, hd, B.self.q_norm, adapter_dims_.eps);
        rms_norm(k.data(), k.data(), T * H, hd, B.self.k_norm, adapter_dims_.eps);
        rope(q.data(), T, H, hd, cs, sn);
        rope(k.data(), T, H, hd, cs, sn);
        attention(q.data(), k.data(), v.data(), att.data(), T, T, H, H, hd, false);
        gemm({{att.data(), T, inner, B.self.o, nullptr, x.data(), A, true}});
        // Cross attention to the Qwen states: keys at the Qwen positions
        rms_norm(x.data(), xn.data(), T, A, B.cross.norm, adapter_dims_.eps);
        gemm({{xn.data(), T, A, B.cross.q, nullptr, q.data(), inner, false},
              {src.data(), S, SD, B.cross.k, nullptr, k.data(), inner, false},
              {src.data(), S, SD, B.cross.v, nullptr, v.data(), inner, false}});
        rms_norm(q.data(), q.data(), T * H, hd, B.cross.q_norm, adapter_dims_.eps);
        rms_norm(k.data(), k.data(), S * H, hd, B.cross.k_norm, adapter_dims_.eps);
        rope(q.data(), T, H, hd, cs, sn);
        rope(k.data(), S, H, hd, cs, sn);
        attention(q.data(), k.data(), v.data(), att.data(), T, S, H, H, hd, false);
        gemm({{att.data(), T, inner, B.cross.o, nullptr, x.data(), A, true}});
        // MLP, exact GELU
        rms_norm(x.data(), xn.data(), T, A, B.norm_mlp, adapter_dims_.eps);
        gemm({{xn.data(), T, A, B.mlp0_w, B.mlp0_b, h.data(), F, false}});
        detail::parallel_for(T, [&](size_t t) {
            for (size_t i = t * F; i < (t + 1) * F; ++i)
                h[i] = static_cast<float>(0.5 * h[i] * (1.0 + std::erf(h[i] * 0.70710678118654752440)));
        });
        gemm({{h.data(), T, F, B.mlp2_w, B.mlp2_b, x.data(), A, true}});
    }
    // out_proj, norm
    gemm({{x.data(), T, A, out_w_, out_b_, y.data(), A, false}});
    rms_norm(y.data(), y.data(), T, A, out_norm_, adapter_dims_.eps);
    return y;
}

inline std::vector<float> TextEncoder::context(const std::vector<int32_t>& qwen_ids, const std::vector<int32_t>& t5_ids,
                                               int rows) const {
    // Ids
    if (rows <= 0) throw std::runtime_error("anima: no context rows");
    if (t5_ids.empty()) throw std::runtime_error("anima: no T5 ids (ComfyUI's are at least </s>)");
    const std::vector<int32_t> qids = qwen_ids.empty() ? std::vector<int32_t>{qwen_empty_} : qwen_ids;
    const std::vector<int32_t> tids(t5_ids.begin(), t5_ids.begin() + std::min(t5_ids.size(), static_cast<size_t>(rows)));
    for (int32_t id : qids)
        if (id < 0 || static_cast<size_t>(id) >= qwen_dims_.vocab) throw std::runtime_error("anima: Qwen id out of range");
    for (int32_t id : tids)
        if (id < 0 || static_cast<size_t>(id) >= adapter_dims_.vocab) throw std::runtime_error("anima: T5 id out of range");

    // Qwen3, the adapter, zero rows
    const std::vector<float> src = qwen(qids);
    std::vector<float> out = adapter(src, qids.size(), tids);
    out.resize(static_cast<size_t>(rows) * adapter_dims_.dim, 0.f);
    return out;
}

}  // namespace open_diffusion::anima

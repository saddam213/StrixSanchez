// MOSS-Image's text path on the CPU, once per prompt: the context [tokens, 3072] MOSSImageTransformer puts after the
// image tokens, from the chat-templated prompt's ids (kernels/utilities/dit-chain/export_moss_text.py writes the
// weights and the bundle's "text" entry; the shapes and constants below are that entry's).
//
//   Qwen3.5-9B's text model (transformers 5.27 models/qwen3_5/modeling_qwen3_5.py, Qwen3_5TextModel as Qwen3_5Model
//     runs it on text; the vision tower is not used): the ids' embedding rows through 32 pre-norm layers, x +=
//     mixer(norm(x)), x += mlp(norm(x)), then the final norm: last_hidden_state [n, 4096]. Every Qwen3_5RMSNorm (the
//     layer norms, the q / k norms and the final norm) is x / sqrt(mean(x^2) + 1e-6) * (1 + w). The MLP is SwiGLU
//     4096 -> 12288 -> 4096. The mixer is, by layer_types:
//   - Gated DeltaNet (linear_attention, 24 layers): in_proj_qkv -> 8192 channels, a causal depthwise conv1d along
//     the tokens (kernel 4, no bias) and SiLU, split into q [16 heads x 128], k [16 x 128] and v [32 x 128]; q and
//     k L2-normalised per head (x / sqrt(sum x^2 + 1e-6)), q times 1 / sqrt(128); value head h reads key head h / 2.
//     beta = sigmoid(in_proj_b), g = -exp(A_log) softplus(in_proj_a + dt_bias). Per value head a state S [128 k,
//     128 v], zero before the first token, runs the gated delta rule token by token in fp32: S *= exp(g);
//     delta = beta (v - S^T k); S += k delta^T; o = S^T q. Then RMSNormGated per head, o / sqrt(mean(o^2) + 1e-6)
//     * w * silu(in_proj_z) (w, not 1 + w), and out_proj.
//   - Gated attention (full_attention, every 4th layer): q_proj gives per head 256 query and 256 gate values
//     ([head][query | gate]); q and k RMSNorm per head; rotate-half RoPE on the first 64 of the 256 dims
//     (partial_rotary_factor 0.25), theta 1e7, at the token's index (interleaved mrope: text has the index on all
//     three axes); causal attention, 16 query heads on 4 key / value heads (head h reads h / 4), scale 1 / 16; the
//     output times sigmoid(gate), o_proj.
//   The text embedder (pipeline_moss_image.py _TextProjection, the transformer file's text_embedder): proj
//     4096 -> 3072, then two _TextBlocks, x += proj(attention(norm1(x))), x += ffn_down(situ(ffn_up(y),
//     ffn_gate(y))) with y = norm2(x). Every Linear has a bias; the norms are RMSNorm(eps 1e-6) * w. qkv -> [q | k
//     | v], 24 heads of 128, q / k RMSNorm per head, the text tokens' RoPE, full (non-causal) attention, scale
//     1 / sqrt(128); situ(u, g) = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25). _RoPE puts text token j at (r, f, h,
//     w) = (0, j, 0, 0) with 16 bands per axis (band b = 10000^(-b / 16)): dim i < 64 belongs to axis i / 16, band
//     i % 16, and turns with dim i + 64, so only dims 16..31 (with 80..95) move, by j band(i - 16). It does not
//     depend on the image size.
//
// Its file holds bf16, as the checkpoints do. The Linears (packed for cpu_text.hpp's GEMM, "panel64") and the rest
// stay bf16 in memory (13.3 GiB, one unbuffered read at load); the embedding table stays in the file, and a prompt's
// rows are read when it is encoded. Activations are fp32. A Linear's input is rounded to bf16 (as the bf16
// pipeline's are) and its products are summed in fp32: AVX-512 BF16 (vdpbf16ps) where the CPU has it, else AVX2 /
// FMA, else plain C++. The RoPE tables are rounded to bf16, as both models' are in the pipeline (cast to the
// activations' dtype). An encode runs on the machine's hardware threads (set_threads), started for the call and
// joined before it returns, with denormals flushed to zero on them; the calling thread's MXCSR is restored.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "cpu_weights.hpp"
#include "model_files.hpp"
#include "qwen3_layers.hpp"

namespace open_diffusion::moss {

namespace text_ops {

// The threads, the GEMM and the row operations are cpu_text.hpp's, the weights cpu_weights.hpp's, the dims, RoPE
// frequencies and SwiGLU qwen3_layers.hpp's; the hybrid layers and the gated delta rule are MOSS-Image's own.
using namespace cpu_text;

#if CPU_TEXT_X86
// See delta_rule.
CPU_TEXT_AVX2 inline void delta_rule_avx2(float* S, size_t kdim, size_t vdim, float decay, const float* k,
                                          const float* delta, const float* k1, const float* q1, float* nk, float* nq) {
    const __m256 dk = _mm256_set1_ps(decay);
    for (size_t j = 0; j < vdim; j += 16) {
        const __m256 d0 = _mm256_loadu_ps(delta + j), d1 = _mm256_loadu_ps(delta + j + 8);
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, c0 = a0, c1 = a0;
        float* s = S + j;
        for (size_t i = 0; i < kdim; ++i, s += vdim) {
            const __m256 ki = _mm256_set1_ps(k[i]), ai = _mm256_set1_ps(k1[i]), ci = _mm256_set1_ps(q1[i]);
            const __m256 v0 = _mm256_fmadd_ps(ki, d0, _mm256_mul_ps(dk, _mm256_loadu_ps(s)));
            const __m256 v1 = _mm256_fmadd_ps(ki, d1, _mm256_mul_ps(dk, _mm256_loadu_ps(s + 8)));
            _mm256_storeu_ps(s, v0);
            _mm256_storeu_ps(s + 8, v1);
            a0 = _mm256_fmadd_ps(v0, ai, a0);
            a1 = _mm256_fmadd_ps(v1, ai, a1);
            c0 = _mm256_fmadd_ps(v0, ci, c0);
            c1 = _mm256_fmadd_ps(v1, ci, c1);
        }
        _mm256_storeu_ps(nk + j, a0);
        _mm256_storeu_ps(nk + j + 8, a1);
        _mm256_storeu_ps(nq + j, c0);
        _mm256_storeu_ps(nq + j + 8, c1);
    }
}
#endif

// The value columns of a delta rule job (TextEncoder::hidden).
constexpr size_t VB = 16;

// One token of the gated delta rule on a state S [kdim, vdim] (vdim columns of a head): S = decay S + k delta^T,
// and on the way nk = S^T k1 and nq = S^T q1 of the new state, for the next token's k1 and q1. Column block by
// column block, so that nk and nq stay in registers over the rows; by hand in AVX2 where the CPU has it.
inline void delta_rule(Isa isa, float* S, size_t kdim, size_t vdim, float decay, const float* k, const float* delta,
                       const float* k1, const float* q1, float* nk, float* nq) {
#if CPU_TEXT_X86
    if (isa != Isa::scalar && vdim % 16 == 0) return delta_rule_avx2(S, kdim, vdim, decay, k, delta, k1, q1, nk, nq);
#endif
    std::fill(nk, nk + vdim, 0.f);
    std::fill(nq, nq + vdim, 0.f);
    for (size_t i = 0; i < kdim; ++i) {
        float* s = S + i * vdim;
        const float ki = k[i], a = k1[i], c = q1[i];
        for (size_t j = 0; j < vdim; ++j) {
            const float v = decay * s[j] + ki * delta[j];
            s[j] = v;
            nk[j] += v * a;
            nq[j] += v * c;
        }
    }
}

}  // namespace text_ops

class TextEncoder {
public:
    // Reads text["file"] through text (bundle.json's "text" entry): the weights, 13.3 GiB, in one read.
    TextEncoder(const ModelFiles& files, const nlohmann::json& text);

    // The context [ids.size(), 3072] float32 row-major for a prompt's ids: the tokenizer's ids of the entry's
    // "template" with the trimmed prompt, no special tokens added; 1 to max_tokens() of them (the pipeline truncates
    // at 4096). One row per id, as the pipeline gives the transformer an unpadded prompt.
    std::vector<float> context(const std::vector<int32_t>& ids) const;

    size_t width() const { return embedder_dims_.dim; }
    size_t max_tokens() const { return max_tokens_; }

    // The two halves, for tests: Qwen3.5's last_hidden_state [ids.size(), 4096] float32, and the text embedder on
    // states [rows, 4096] (context(ids) is project(hidden(ids), ids.size())).
    std::vector<float> hidden(const std::vector<int32_t>& ids) const;
    std::vector<float> project(const std::vector<float>& states, size_t rows) const;

    // Threads of an encode (default: the machine's) and the GEMM's instruction set (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(text_ops::Isa isa);
    text_ops::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

private:
    // Qwen3's shapes and the hybrid layers' own
    struct QwenDims : text_ops::Qwen3Dims {
        size_t rotary_dim, key_heads, value_heads, key_dim, value_dim, conv;
    };
    struct EmbedderDims {
        size_t blocks, source_dim, dim, heads, head_dim, ffn, bands;
        double base;
        float eps;
    };
    struct Layer {
        bool linear_attention;
        const float *in_norm, *post_norm;                                    // 1 + w
        text_ops::Linear qkv, z, b, a, out;                                   // Gated DeltaNet
        const float *conv, *neg_a, *dt_bias, *norm;                           // conv [kernel][channels], -exp(A_log)
        text_ops::Linear q, k, v, o;                                          // gated attention
        const float *q_norm, *k_norm;                                         // 1 + w
        text_ops::Linear gate, up, down;
    };
    struct Block {
        const float *norm1, *norm2, *q_norm, *k_norm;
        text_ops::Linear qkv, proj, gate, up, down;
    };
    void check(const std::vector<int32_t>& ids) const;
    std::vector<float> hidden(text_ops::Pool& pool, const std::vector<int32_t>& ids) const;
    std::vector<float> project(text_ops::Pool& pool, const float* states, size_t rows) const;

    QwenDims qwen_dims_{};
    EmbedderDims embedder_dims_{};
    size_t max_tokens_ = 4096, threads_ = 1;
    text_ops::Isa isa_ = text_ops::Isa::scalar;
    text_ops::EmbeddingRows embed_;                                            // the table stays in the file
    text_ops::TextWeights weights_;                                            // everything else, bf16, and the fp32 copies
    std::vector<Layer> layers_;
    const float* final_norm_ = nullptr;
    text_ops::Linear proj_;
    std::vector<Block> blocks_;
};

inline TextEncoder::TextEncoder(const ModelFiles& files, const nlohmann::json& text) {
    // Shapes and constants
    const nlohmann::json& q = text.at("qwen");
    static_cast<text_ops::Qwen3Dims&>(qwen_dims_) = text_ops::qwen3_dims(q);
    qwen_dims_.rotary_dim = q.at("rotary_dim").get<size_t>();
    qwen_dims_.key_heads = q.at("linear_key_heads").get<size_t>();
    qwen_dims_.value_heads = q.at("linear_value_heads").get<size_t>();
    qwen_dims_.key_dim = q.at("linear_key_dim").get<size_t>();
    qwen_dims_.value_dim = q.at("linear_value_dim").get<size_t>();
    qwen_dims_.conv = q.at("conv_kernel").get<size_t>();
    const auto types = q.at("layer_types").get<std::vector<std::string>>();
    const nlohmann::json& e = text.at("embedder");
    embedder_dims_.blocks = e.at("blocks").get<size_t>();
    embedder_dims_.source_dim = e.at("source_dim").get<size_t>();
    embedder_dims_.dim = e.at("dim").get<size_t>();
    embedder_dims_.heads = e.at("heads").get<size_t>();
    embedder_dims_.head_dim = e.at("head_dim").get<size_t>();
    embedder_dims_.ffn = e.at("ffn").get<size_t>();
    embedder_dims_.bands = e.at("rope_bands").get<size_t>();
    embedder_dims_.base = e.at("rope_base").get<double>();
    embedder_dims_.eps = e.at("eps").get<float>();
    max_tokens_ = text.value("max_tokens", size_t(4096));
    if (types.size() != qwen_dims_.layers || qwen_dims_.heads == 0 || qwen_dims_.kv_heads == 0 || qwen_dims_.heads % qwen_dims_.kv_heads ||
        qwen_dims_.rotary_dim % 2 || qwen_dims_.rotary_dim > qwen_dims_.head_dim || qwen_dims_.key_heads == 0 || qwen_dims_.value_heads % qwen_dims_.key_heads ||
        qwen_dims_.value_dim % text_ops::VB || qwen_dims_.conv == 0 || embedder_dims_.heads * embedder_dims_.head_dim != embedder_dims_.dim || 8 * embedder_dims_.bands != embedder_dims_.head_dim ||
        embedder_dims_.source_dim != qwen_dims_.dim || text.at("dtype").get<std::string>() != "bf16")
        throw std::runtime_error("moss: unknown text entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = text_ops::best_isa();

    // Weights: everything but the embedding table, in one read. Every fp32 copy adds 1 (the 1 + w norms) or 0; the
    // + 0 turns -0.0 into +0.0
    weights_ = text_ops::TextWeights("moss", cpu_text::text_parts(text, [&](const std::string& n) { return files.path(n); }),
                                     std::min<size_t>(8, threads_));
    text_ops::TextWeights& wt = weights_;
    const auto tensor = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return wt.tensor(name, shape, layout);
    };
    const auto f32 = [&](const std::string& name, const std::vector<size_t>& shape, float add = 0.f) {
        return wt.f32(name, shape, add);
    };
    const auto linear = [&](const std::string& name, size_t out, size_t in, const float* bias = nullptr) {
        return wt.linear(name, out, in, bias);
    };

    // Qwen3.5: the embedding table stays in the file
    embed_ = wt.embedding("language_model.embed_tokens.weight", qwen_dims_.vocab, qwen_dims_.dim);
    const size_t D = qwen_dims_.dim, F = qwen_dims_.ffn, hd = qwen_dims_.head_dim, VH = qwen_dims_.value_heads;
    const size_t kd = qwen_dims_.key_heads * qwen_dims_.key_dim, vd = VH * qwen_dims_.value_dim, cd = 2 * kd + vd;
    for (size_t l = 0; l < qwen_dims_.layers; ++l) {
        const std::string p = "language_model.layers." + std::to_string(l) + ".";
        Layer L{};
        L.in_norm = f32(p + "input_layernorm.weight", {D}, 1.f);
        if (types[l] == "linear_attention") {
            const std::string a = p + "linear_attn.";
            L.linear_attention = true;
            L.qkv = linear(a + "in_proj_qkv.weight", cd, D);
            L.z = linear(a + "in_proj_z.weight", vd, D);
            L.b = linear(a + "in_proj_b.weight", VH, D);
            L.a = linear(a + "in_proj_a.weight", VH, D);
            const uint16_t* conv = tensor(a + "conv1d.weight", {cd, 1, qwen_dims_.conv}, "plain");
            std::vector<float> ct(qwen_dims_.conv * cd);                              // [channel][tap] -> [tap][channel]
            for (size_t c = 0; c < cd; ++c)
                for (size_t j = 0; j < qwen_dims_.conv; ++j) ct[j * cd + c] = text_ops::bf16_to_f32(conv[c * qwen_dims_.conv + j]);
            L.conv = wt.keep(std::move(ct));
            const uint16_t* a_log = tensor(a + "A_log", {VH}, "plain");
            std::vector<float> neg_a(VH);
            for (size_t h = 0; h < VH; ++h) neg_a[h] = -std::exp(text_ops::bf16_to_f32(a_log[h]));
            L.neg_a = wt.keep(std::move(neg_a));
            L.dt_bias = f32(a + "dt_bias", {VH});
            L.norm = f32(a + "norm.weight", {qwen_dims_.value_dim});
            L.out = linear(a + "out_proj.weight", D, vd);
        } else if (types[l] == "full_attention") {
            const std::string a = p + "self_attn.";
            L.linear_attention = false;
            L.q = linear(a + "q_proj.weight", 2 * qwen_dims_.heads * hd, D);
            L.k = linear(a + "k_proj.weight", qwen_dims_.kv_heads * hd, D);
            L.v = linear(a + "v_proj.weight", qwen_dims_.kv_heads * hd, D);
            L.q_norm = f32(a + "q_norm.weight", {hd}, 1.f);
            L.k_norm = f32(a + "k_norm.weight", {hd}, 1.f);
            L.o = linear(a + "o_proj.weight", D, qwen_dims_.heads * hd);
        } else {
            throw std::runtime_error("moss: unknown layer type " + types[l]);
        }
        L.post_norm = f32(p + "post_attention_layernorm.weight", {D}, 1.f);
        L.gate = linear(p + "mlp.gate_proj.weight", F, D);
        L.up = linear(p + "mlp.up_proj.weight", F, D);
        L.down = linear(p + "mlp.down_proj.weight", D, F);
        layers_.push_back(L);
    }
    final_norm_ = f32("language_model.norm.weight", {D}, 1.f);

    // The text embedder
    const size_t ED = embedder_dims_.dim, EF = embedder_dims_.ffn;
    proj_ = linear("text_embedder.proj.weight", ED, embedder_dims_.source_dim, f32("text_embedder.proj.bias", {ED}));
    for (size_t b = 0; b < embedder_dims_.blocks; ++b) {
        const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
        Block B{};
        B.norm1 = f32(p + "norm1.weight", {ED});
        B.qkv = linear(p + "qkv.weight", 3 * ED, ED, f32(p + "qkv.bias", {3 * ED}));
        B.q_norm = f32(p + "q_norm.weight", {embedder_dims_.head_dim});
        B.k_norm = f32(p + "k_norm.weight", {embedder_dims_.head_dim});
        B.proj = linear(p + "proj.weight", ED, ED, f32(p + "proj.bias", {ED}));
        B.norm2 = f32(p + "norm2.weight", {ED});
        B.gate = linear(p + "ffn_gate.weight", EF, ED, f32(p + "ffn_gate.bias", {EF}));
        B.up = linear(p + "ffn_up.weight", EF, ED, f32(p + "ffn_up.bias", {EF}));
        B.down = linear(p + "ffn_down.weight", ED, EF, f32(p + "ffn_down.bias", {ED}));
        blocks_.push_back(B);
    }
}

inline void TextEncoder::set_isa(text_ops::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(text_ops::best_isa()))
        throw std::runtime_error(std::string("moss: this CPU has no ") + text_ops::isa_name(isa));
    isa_ = isa;
}

inline void TextEncoder::check(const std::vector<int32_t>& ids) const {
    if (ids.empty() || ids.size() > max_tokens_) throw std::runtime_error("moss: a prompt has 1 to max_tokens ids");
    for (int32_t id : ids)
        if (id < 0 || static_cast<size_t>(id) >= qwen_dims_.vocab) throw std::runtime_error("moss: token id out of range");
}

inline std::vector<float> TextEncoder::hidden(text_ops::Pool& pool, const std::vector<int32_t>& ids) const {
    using namespace text_ops;
    const size_t T = ids.size(), D = qwen_dims_.dim, F = qwen_dims_.ffn, hd = qwen_dims_.head_dim, H = qwen_dims_.heads, KV = qwen_dims_.kv_heads;
    const size_t qd = H * hd, kvd = KV * hd, rot = qwen_dims_.rotary_dim / 2;
    const size_t KH = qwen_dims_.key_heads, VH = qwen_dims_.value_heads, kdim = qwen_dims_.key_dim, vdim = qwen_dims_.value_dim;
    const size_t kd = KH * kdim, vd = VH * vdim, cd = 2 * kd + vd;
    // bf16 GEMM input; + 32 values (64 bytes) so that consecutive rows do not map to the same cache sets
    const size_t ldx = std::max({D, F, qd, vd}) + 32;
    avector<float> x(T * D), proj(T * std::max({2 * F, cd + vd + 2 * VH + KH, 2 * qd + 2 * kvd}));
    avector<float> mix(T * std::max(cd, qd)), core(T * std::max(vd, qd));
    avector<uint16_t> xb(T * ldx);

    // Embedding rows, from the file
    embed_.read(ids, x.data());

    // RoPE of the gated attention: position t, pair i turns by t theta^(-2i / rotary_dim)
    std::vector<float> cs, sn;
    rope_table(T, rope_inv(qwen_dims_.theta, rot, 2 * rot), cs, sn);

    for (const Layer& L : layers_) {
        rms_norm_bf16(pool, isa_, x.data(), T, D, L.in_norm, qwen_dims_.eps, xb.data(), ldx);
        if (L.linear_attention) {
            // Gated DeltaNet: projections
            float* qkv = proj.data();
            float* z = qkv + T * cd;
            float* beta = z + T * vd;                                              // in_proj_b, then beta
            float* decay = beta + T * VH;                                          // in_proj_a, then exp(g)
            float* kq = decay + T * VH;                                            // k . q per key head
            gemm(pool, isa_, T, {{xb.data(), ldx, &L.qkv, qkv, cd, false}, {xb.data(), ldx, &L.z, z, vd, false},
                                 {xb.data(), ldx, &L.b, beta, VH, false}, {xb.data(), ldx, &L.a, decay, VH, false}});
            // The causal conv1d and SiLU; q and k L2-normalised per head, q scaled, k . q; beta and exp(g)
            const float q_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kdim)));
            pool.run(T, [&](size_t t) {
                const size_t C = cd, taps = qwen_dims_.conv, K = kdim;                    // locals, so that MSVC vectorizes
                float* m = mix.data() + t * C;
                for (size_t c = 0; c < C; ++c) m[c] = 0.f;
                for (size_t j = 0; j < taps; ++j) {
                    if (t + j + 1 < taps) continue;                                  // before the first token
                    const float* w = L.conv + j * C;
                    const float* in = qkv + (t + j + 1 - taps) * C;
                    for (size_t c = 0; c < C; ++c) m[c] += w[c] * in[c];
                }
                sigmoid_row(isa_, m, C, true);
                for (size_t h = 0; h < 2 * KH; ++h) {
                    float* v = m + h * K;
                    double sq = 0;
                    for (size_t i = 0; i < K; ++i) sq += static_cast<double>(v[i]) * v[i];
                    const float s = static_cast<float>(1.0 / std::sqrt(sq + 1e-6)) * (h < KH ? q_scale : 1.f);
                    for (size_t i = 0; i < K; ++i) v[i] *= s;
                }
                for (size_t h = 0; h < KH; ++h) {
                    const float *qh = m + h * K, *kh = m + kd + h * K;
                    float s = 0;
                    for (size_t i = 0; i < K; ++i) s += kh[i] * qh[i];
                    kq[t * KH + h] = s;
                }
                for (size_t h = 0; h < VH; ++h) {
                    float& b = beta[t * VH + h];
                    float& a = decay[t * VH + h];
                    b = sigmoid(b);
                    const float u = a + L.dt_bias[h];
                    a = std::exp(L.neg_a[h] * (u > 20.f ? u : std::log1p(std::exp(u))));
                }
            });
            // The gated delta rule. A value column's state, delta and output depend only on that column (and the
            // head's k, q, g, beta), so a job is 16 columns of a head over all tokens, its state [128, 16] in L1.
            // One pass over it per token: o = S^T q of the updated state is exp(g) S0^T q + (k . q) delta, and the
            // update sums the next token's S^T k and S^T q on the way
            const size_t blocks = vdim / VB;
            pool.run(VH * blocks, [&](size_t job) {
                const size_t K = kdim, n = T, h = job / blocks, c0 = job % blocks * VB, kh = h / (VH / KH);
                avector<float> S(K * VB, 0.f), sk(VB, 0.f), sq(VB, 0.f), nk(VB), nq(VB), delta(VB);
                for (size_t t = 0; t < n; ++t) {
                    const float* row = mix.data() + t * cd;
                    const float *kt = row + kd + kh * K, *vt = row + 2 * kd + h * vdim + c0;
                    const float dk = decay[t * VH + h], b = beta[t * VH + h], c = kq[t * KH + kh];
                    float* o = core.data() + t * vd + h * vdim + c0;
                    for (size_t j = 0; j < VB; ++j) {
                        delta[j] = b * (vt[j] - dk * sk[j]);
                        o[j] = dk * sq[j] + c * delta[j];
                    }
                    const float* next = mix.data() + std::min(t + 1, n - 1) * cd;
                    delta_rule(isa_, S.data(), K, VB, dk, kt, delta.data(), next + kd + kh * K, next + kh * K,
                               nk.data(), nq.data());
                    sk.swap(nk);
                    sq.swap(nq);
                }
            });
            // RMSNormGated per head (w), times silu(z)
            pool.run(T, [&](size_t t) {
                const size_t V = vdim;
                float* zz = z + t * vd;
                sigmoid_row(isa_, zz, vd, true);
                for (size_t h = 0; h < VH; ++h) {
                    float* o = core.data() + t * vd + h * V;
                    const float s = rms_scale(o, V, qwen_dims_.eps);
                    for (size_t j = 0; j < V; ++j) o[j] = o[j] * s * L.norm[j];
                }
                bf16_row(isa_, core.data() + t * vd, zz, 1.f, xb.data() + t * ldx, vd);
            });
            gemm(pool, isa_, T, {{xb.data(), ldx, &L.out, x.data(), D, true}});
        } else {
            // Gated attention: projections
            float* qg = proj.data();
            float* k = qg + T * 2 * qd;
            float* v = k + T * kvd;
            gemm(pool, isa_, T, {{xb.data(), ldx, &L.q, qg, 2 * qd, false}, {xb.data(), ldx, &L.k, k, kvd, false},
                                 {xb.data(), ldx, &L.v, v, kvd, false}});
            // q / k RMSNorm per head, RoPE on the first rotary_dim dims
            pool.run(T, [&](size_t t) {
                for (size_t h = 0; h < H; ++h) {
                    float* qh = mix.data() + t * qd + h * hd;
                    rms_row(qg + t * 2 * qd + h * 2 * hd, qh, hd, L.q_norm, qwen_dims_.eps);
                    rotate(qh, rot, 0, rot, cs.data() + t * rot, sn.data() + t * rot);
                }
                for (size_t h = 0; h < KV; ++h) {
                    float* kh = k + t * kvd + h * hd;
                    rms_row(kh, kh, hd, L.k_norm, qwen_dims_.eps);
                    rotate(kh, rot, 0, rot, cs.data() + t * rot, sn.data() + t * rot);
                }
            });
            // Causal attention, the output times sigmoid(gate)
            attention(pool, mix.data(), qd, k, kvd, v, kvd, core.data(), qd, T, H, KV, hd,
                      static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd))), true);
            pool.run(T, [&](size_t t) {
                for (size_t h = 0; h < H; ++h) {
                    float* gate = qg + t * 2 * qd + h * 2 * hd + hd;
                    sigmoid_row(isa_, gate, hd, false);
                    bf16_row(isa_, core.data() + t * qd + h * hd, gate, 1.f, xb.data() + t * ldx + h * hd, hd);
                }
            });
            gemm(pool, isa_, T, {{xb.data(), ldx, &L.o, x.data(), D, true}});
        }
        // SwiGLU
        rms_norm_bf16(pool, isa_, x.data(), T, D, L.post_norm, qwen_dims_.eps, xb.data(), ldx);
        float* gate = proj.data();
        float* up = gate + T * F;
        gemm(pool, isa_, T, {{xb.data(), ldx, &L.gate, gate, F, false}, {xb.data(), ldx, &L.up, up, F, false}});
        swiglu_bf16(pool, isa_, gate, up, F, T, F, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &L.down, x.data(), D, true}});
    }

    // The final norm
    std::vector<float> out(T * D);
    pool.run(T, [&](size_t t) { rms_row(x.data() + t * D, out.data() + t * D, D, final_norm_, qwen_dims_.eps); });
    return out;
}

inline std::vector<float> TextEncoder::project(text_ops::Pool& pool, const float* states, size_t T) const {
    using namespace text_ops;
    const size_t S = embedder_dims_.source_dim, D = embedder_dims_.dim, F = embedder_dims_.ffn, H = embedder_dims_.heads, hd = embedder_dims_.head_dim, nb = embedder_dims_.bands;
    const size_t ldx = std::max({S, D, F}) + 32;
    avector<uint16_t> xb(T * ldx);
    avector<float> x(T * D), qkv(T * 3 * D), att(T * D), gate(T * F), up(T * F);

    // proj
    pool.run(T, [&](size_t t) { bf16_row(isa_, states + t * S, nullptr, 1.f, xb.data() + t * ldx, S); });
    gemm(pool, isa_, T, {{xb.data(), ldx, &proj_, x.data(), D, false}});

    // RoPE of the text tokens: token t on axis f, dim nb + b turns by t base^(-b / nb) (float(2b) / float(2nb) is
    // float(b) / float(nb): one correctly rounded division of the same ratio)
    std::vector<float> cs, sn;
    rope_table(T, rope_inv(embedder_dims_.base, nb, 2 * nb), cs, sn);

    for (const Block& B : blocks_) {
        // Attention: qkv, q / k RMSNorm per head, RoPE
        rms_norm_bf16(pool, isa_, x.data(), T, D, B.norm1, embedder_dims_.eps, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.qkv, qkv.data(), 3 * D, false}});
        pool.run(T, [&](size_t t) {
            for (size_t h = 0; h < H; ++h) {
                float* q = qkv.data() + t * 3 * D + h * hd;
                float* k = q + D;
                rms_row(q, q, hd, B.q_norm, embedder_dims_.eps);
                rms_row(k, k, hd, B.k_norm, embedder_dims_.eps);
                rotate(q, hd / 2, nb, 2 * nb, cs.data() + t * nb, sn.data() + t * nb);
                rotate(k, hd / 2, nb, 2 * nb, cs.data() + t * nb, sn.data() + t * nb);
            }
        });
        attention(pool, qkv.data(), 3 * D, qkv.data() + D, 3 * D, qkv.data() + 2 * D, 3 * D, att.data(), D, T, H, H,
                  hd, static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd))), false);
        pool.run(T, [&](size_t t) { bf16_row(isa_, att.data() + t * D, nullptr, 1.f, xb.data() + t * ldx, D); });
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.proj, x.data(), D, true}});
        // FFN: situ(ffn_up, ffn_gate)
        rms_norm_bf16(pool, isa_, x.data(), T, D, B.norm2, embedder_dims_.eps, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.gate, gate.data(), F, false}, {xb.data(), ldx, &B.up, up.data(), F, false}});
        pool.run(T, [&](size_t t) {
            const size_t n = F;
            float* g = gate.data() + t * n;
            const float* u = up.data() + t * n;
            for (size_t i = 0; i < n; ++i) g[i] = 4.f * std::tanh(g[i] / 4.f) * sigmoid(g[i]) * (25.f * std::tanh(u[i] / 25.f));
            bf16_row(isa_, g, nullptr, 1.f, xb.data() + t * ldx, n);
        });
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.down, x.data(), D, true}});
    }
    return std::vector<float>(x.begin(), x.end());
}

inline std::vector<float> TextEncoder::hidden(const std::vector<int32_t>& ids) const {
    check(ids);
    text_ops::Pool pool(threads_);
    return hidden(pool, ids);
}

inline std::vector<float> TextEncoder::project(const std::vector<float>& states, size_t rows) const {
    if (rows == 0 || rows > max_tokens_ || states.size() != rows * embedder_dims_.source_dim)
        throw std::runtime_error("moss: states are not [rows, source_dim]");
    text_ops::Pool pool(threads_);
    return project(pool, states.data(), rows);
}

inline std::vector<float> TextEncoder::context(const std::vector<int32_t>& ids) const {
    // Qwen3.5, then the text embedder
    check(ids);
    text_ops::Pool pool(threads_);
    const std::vector<float> states = hidden(pool, ids);
    return project(pool, states.data(), ids.size());
}

}  // namespace open_diffusion::moss

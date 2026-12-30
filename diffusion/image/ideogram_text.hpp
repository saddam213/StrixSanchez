// Ideogram 4.6's text path on the CPU, once per prompt: the text rows [tokens, 4608] of the transformer's joint
// sequence as its first block sees them, from the chat-templated prompt's ids (kernels/utilities/dit-chain/
// export_ideogram_text.py writes the weights and the bundle's "text" entry; the shapes and constants below are that
// entry's).
//
//   Qwen3-VL-8B-Instruct's language model (transformers 5.27 models/qwen3_vl/modeling_qwen3_vl.py, Qwen3VLTextModel
//     as Qwen3VLModel runs it on text; the vision tower is not used): the ids' embedding rows through 36 pre-norm
//     layers, x += attention(norm(x)), x += mlp(norm(x)). Every Qwen3VLTextRMSNorm (the layer norms and the q / k
//     norms) is x / sqrt(mean(x^2) + 1e-6) * w. The attention: q_proj, k_proj and v_proj (no biases), q and k RMSNorm
//     per head of 128, rotate-half RoPE on all 128 dims, theta 5e6, at the token's index (interleaved mrope: text has
//     the index on all three axes, which makes it plain RoPE), causal, 32 query heads on 8 key / value heads (head h
//     reads h / 4), scale 1 / sqrt(128), then o_proj. The MLP is SwiGLU 4096 -> 12288 -> 4096.
//   The features (pipeline_ideogram4_6.py encode_prompt and _get_text_encoder_hidden_states): hidden_states[i + 1],
//     the residual stream after layer i, for the layers i of QWEN3_VL_ACTIVATION_LAYERS (0, 3, 6, ..., 33, 35; the
//     last one before the final norm, which is not used), stacked as [tokens, 4096, 13]: feature d * 13 + tap, 53248
//     of them a token.
//   The text rows (transformer_ideogram4_6.py, Ideogram46Transformer2DModel.forward): llm_cond_proj (53248 -> 4608,
//     with a bias) of llm_cond_norm (RMSNorm, eps 1e-6, * w) of the features, plus row 0 of embed_image_indicator and
//     row 0 of reference_latent_indicator (a text token is neither an output image nor a reference latent). The
//     input_proj and ref_latent_proj terms are zero on text rows.
//
// Its file holds bf16, as the checkpoints do. The Linears (packed for cpu_text.hpp's GEMM, "panel64") and the rest
// stay bf16 in memory (14.4 GB, one unbuffered read at load); the embedding table stays in the file, and a prompt's
// rows are read when it is encoded. Activations are fp32, the features too. A Linear's input is rounded to bf16 (as
// the bf16 pipeline's are) and its products are summed in fp32: AVX-512 BF16 (vdpbf16ps) where the CPU has it, else
// AVX2 / FMA, else plain C++. The RoPE tables are rounded to bf16, as the pipeline's are (cast to the activations'
// dtype). The projection's bias and the two indicator rows are summed in fp32 at load. An encode runs on the
// machine's hardware threads (set_threads), started for the call and joined before it returns, with denormals
// flushed to zero on them; the calling thread's MXCSR is restored.
#pragma once

#include <algorithm>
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

namespace open_diffusion::ideogram {

class TextEncoder {
public:
    // Reads text["file"] through text (bundle.json's "text" entry): the weights, 14.4 GB, in one read.
    TextEncoder(const ModelFiles& files, const nlohmann::json& text);

    // The text rows [ids.size(), 4608] float32 row-major for a prompt's ids: the tokenizer's ids of the entry's
    // prompt_prefix followed by the prompt (no special tokens added), then its suffix_ids (edit_suffix_ids with
    // reference images); 1 to max_tokens() of them. One row per id, as the pipeline gives the transformer an unpadded
    // prompt.
    std::vector<float> context(const std::vector<int32_t>& ids) const;

    size_t width() const { return dim_; }
    size_t max_tokens() const { return max_tokens_; }

    // The two halves, for tests: the features [ids.size(), 53248] float32, and the text rows of features [rows, 53248]
    // (context(ids) is project(features(ids), ids.size())).
    std::vector<float> features(const std::vector<int32_t>& ids) const;
    std::vector<float> project(const std::vector<float>& features, size_t rows) const;

    // Threads of an encode (default: the machine's) and the GEMM's instruction set (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(cpu_text::Isa isa);
    cpu_text::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

private:
    void check(const std::vector<int32_t>& ids) const;
    std::vector<float> features(cpu_text::Pool& pool, const std::vector<int32_t>& ids) const;
    std::vector<float> project(cpu_text::Pool& pool, const float* features, size_t rows) const;

    cpu_text::Qwen3Dims qwen_dims_{};
    std::vector<size_t> taps_;                                                 // the layers whose output is a feature
    size_t feature_dim_ = 0, dim_ = 0, max_tokens_ = 512, threads_ = 1;
    float feature_eps_ = 1e-6f;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
    cpu_text::EmbeddingRows embed_;                                            // the table stays in the file
    cpu_text::TextWeights weights_;                                            // everything else, bf16, and the fp32 copies
    std::vector<cpu_text::Qwen3Layer> layers_;                                 // up to the last tap
    const float* cond_norm_ = nullptr;
    cpu_text::Linear proj_;                                                    // its bias: the projection's + the indicators'
};

inline TextEncoder::TextEncoder(const ModelFiles& files, const nlohmann::json& text) {
    // Shapes and constants
    qwen_dims_ = cpu_text::qwen3_dims(text.at("qwen"));
    const nlohmann::json& f = text.at("features");
    taps_ = f.at("taps").get<std::vector<size_t>>();
    feature_dim_ = f.at("dim").get<size_t>();
    feature_eps_ = f.at("eps").get<float>();
    dim_ = text.at("dim").get<size_t>();
    max_tokens_ = text.value("max_tokens", size_t(512));
    bool taps_ok = !taps_.empty() && taps_.back() < qwen_dims_.layers;
    for (size_t i = 1; i < taps_.size(); ++i) taps_ok = taps_ok && taps_[i - 1] < taps_[i];
    if (!taps_ok || feature_dim_ != taps_.size() * qwen_dims_.dim || !qwen_dims_.attention_ok() || max_tokens_ == 0 ||
        text.at("dtype").get<std::string>() != "bf16")
        throw std::runtime_error("ideogram: unknown text entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = cpu_text::best_isa();

    // Weights: everything but the embedding table, in one read
    weights_ = cpu_text::TextWeights("ideogram", cpu_text::text_parts(text, [&](const std::string& n) { return files.path(n); }),
                                     std::min<size_t>(8, threads_));
    cpu_text::TextWeights& w = weights_;

    // Qwen3-VL: the embedding table stays in the file; the layers up to the last tap
    embed_ = w.embedding("language_model.embed_tokens.weight", qwen_dims_.vocab, qwen_dims_.dim);
    for (size_t l = 0; l <= taps_.back(); ++l)
        layers_.push_back(cpu_text::qwen3_layer(w, "language_model.layers." + std::to_string(l) + ".", qwen_dims_));

    // The transformer's text rows: llm_cond_norm, llm_cond_proj, its bias plus the indicators' row 0
    cond_norm_ = w.f32("llm_cond_norm.weight", {feature_dim_});
    proj_ = w.linear("llm_cond_proj.weight", dim_, feature_dim_);
    const float* bias = w.f32("llm_cond_proj.bias", {dim_});
    const float* image = w.f32("embed_image_indicator.weight", {2, dim_});
    const float* reference = w.f32("reference_latent_indicator.weight", {2, dim_});
    std::vector<float> b(dim_);
    for (size_t i = 0; i < dim_; ++i) b[i] = bias[i] + image[i] + reference[i];
    proj_.b = w.keep(std::move(b));
}

inline void TextEncoder::set_isa(cpu_text::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(cpu_text::best_isa()))
        throw std::runtime_error(std::string("ideogram: this CPU has no ") + cpu_text::isa_name(isa));
    isa_ = isa;
}

inline void TextEncoder::check(const std::vector<int32_t>& ids) const {
    if (ids.empty() || ids.size() > max_tokens_) throw std::runtime_error("ideogram: a prompt has 1 to max_tokens ids");
    for (int32_t id : ids)
        if (id < 0 || static_cast<size_t>(id) >= qwen_dims_.vocab) throw std::runtime_error("ideogram: token id out of range");
}

inline std::vector<float> TextEncoder::features(cpu_text::Pool& pool, const std::vector<int32_t>& ids) const {
    using namespace cpu_text;
    const size_t T = ids.size(), D = qwen_dims_.dim, taps = taps_.size(), FD = feature_dim_;
    avector<float> x(T * D);
    std::vector<float> out(T * FD);

    // Embedding rows, from the file; the layers. A tap: the residual stream after its layer is feature d * taps + tap
    embed_.read(ids, x.data());
    size_t tap = 0;
    run_qwen3_layers(pool, isa_, qwen_dims_, layers_.data(), layers_.size(), true, x.data(), T, [&](size_t l, const float* xs) {
        if (tap >= taps || taps_[tap] != l) return;
        pool.run(T, [&](size_t t) {
            const size_t N = D, S = taps;                                    // locals, so that MSVC vectorizes
            const float* src = xs + t * N;
            float* dst = out.data() + t * FD + tap;
            for (size_t d = 0; d < N; ++d) dst[d * S] = src[d];
        });
        ++tap;
    });
    return out;
}

inline std::vector<float> TextEncoder::project(cpu_text::Pool& pool, const float* features, size_t T) const {
    using namespace cpu_text;
    // llm_cond_norm into the GEMM's input, llm_cond_proj with the bias and indicator rows
    const size_t S = feature_dim_, D = dim_, ldx = S + 32;
    avector<uint16_t> xb(T * ldx);
    avector<float> y(T * D);
    rms_norm_bf16(pool, isa_, features, T, S, cond_norm_, feature_eps_, xb.data(), ldx);
    gemm(pool, isa_, T, {{xb.data(), ldx, &proj_, y.data(), D, false}});
    return std::vector<float>(y.begin(), y.end());
}

inline std::vector<float> TextEncoder::features(const std::vector<int32_t>& ids) const {
    check(ids);
    cpu_text::Pool pool(threads_);
    return features(pool, ids);
}

inline std::vector<float> TextEncoder::project(const std::vector<float>& features, size_t rows) const {
    if (rows == 0 || rows > max_tokens_ || features.size() != rows * feature_dim_)
        throw std::runtime_error("ideogram: features are not [rows, features]");
    cpu_text::Pool pool(threads_);
    return project(pool, features.data(), rows);
}

inline std::vector<float> TextEncoder::context(const std::vector<int32_t>& ids) const {
    // Qwen3-VL's taps, then the transformer's text rows
    check(ids);
    cpu_text::Pool pool(threads_);
    const std::vector<float> f = features(pool, ids);
    return project(pool, f.data(), ids.size());
}

}  // namespace open_diffusion::ideogram

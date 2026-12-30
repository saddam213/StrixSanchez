// MOSS-SoundEffect v2's text path on the CPU, once per prompt: the DiT's cross-attention context [512, 1536] from the
// prompt's ids (the upstream WanPrompter with its Qwen3TextEncoder, and the DiT's text_embedding).
//
//   Qwen3-1.7B (transformers' Qwen3ForCausalLM, hidden_states[-1]: after the final norm) on the prompt's ids: 28 pre-norm
//     layers of 2048 (16 query heads on 8 key / value heads of 128, q / k RMSNorm per head, rotate-half RoPE theta 1e6,
//     causal; SwiGLU 2048 -> 6144 -> 2048), RMSNorm eps 1e-6 (qwen3_layers.hpp, as ACE-Step's text encoder runs it).
//   The rows past the prompt's ids are zero (the prompter zeroes the padding, 512 rows in all); no ids (an empty negative
//     prompt): every row zero.
//   text_embedding: Linear 2048 -> 1536, GELU (tanh), Linear 1536 -> 1536, every one of the 512 rows (a zero row gives
//     the biases' row).
// The weights are bf16 GEMM panels in the cache's text_encoder.bin (mosssfx_pack.cpp); the activations fp32, a Linear's
// input rounded to bf16 (the upstream pipeline runs its text encoder and the text_embedding in bf16).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "cpu_weights.hpp"
#include "model_files.hpp"
#include "qwen3_layers.hpp"

namespace open_diffusion::mosssfx {

class TextEncoder {
public:
    // Reads text["file"] (bundle.json's "text" entry): Qwen3's layers and text_embedding, 3.2 GiB, the embedding table
    // stays in the file.
    TextEncoder(const ModelFiles& files, const nlohmann::json& text) {
        using namespace cpu_text;
        d_ = qwen3_dims(text.at("qwen"));
        rows_ = text.at("rows").get<size_t>();
        dim_ = text.at("dim").get<size_t>();
        if (!d_.attention_ok() || rows_ == 0 || dim_ == 0 || text.at("dtype").get<std::string>() != "bf16")
            throw std::runtime_error("mosssfx: unknown text entry");
        threads_ = std::max(1u, std::thread::hardware_concurrency());
        isa_ = best_isa();
        weights_ = TextWeights("mosssfx", {{&text.at("tensors"), files.path(text.at("file").get<std::string>())}},
                               std::min<size_t>(8, threads_));
        embed_ = weights_.embedding("text_encoder.embed_tokens.weight", d_.vocab, d_.dim);
        for (size_t l = 0; l < d_.layers; ++l)
            layers_.push_back(qwen3_layer(weights_, "text_encoder.layers." + std::to_string(l) + ".", d_));
        norm_ = weights_.f32("text_encoder.norm.weight", {d_.dim});
        te0_ = weights_.linear("text_embedding.0.weight", dim_, d_.dim, weights_.f32("text_embedding.0.bias", {dim_}));
        te2_ = weights_.linear("text_embedding.2.weight", dim_, dim_, weights_.f32("text_embedding.2.bias", {dim_}));
    }

    size_t rows() const { return rows_; }
    size_t width() const { return dim_; }

    // Qwen3's normed hidden states [rows, 2048] of ids (zero past them), for tests.
    std::vector<float> hidden(const std::vector<int32_t>& ids) const {
        using namespace cpu_text;
        check(ids);
        std::vector<float> out(rows_ * d_.dim, 0.f);
        if (ids.empty()) return out;
        Pool pool(threads_);
        avector<float> x(ids.size() * d_.dim);
        embed_.read(ids, x.data());
        run_qwen3_layers(pool, isa_, d_, layers_.data(), layers_.size(), true, x.data(), ids.size());
        pool.run(ids.size(), [&](size_t t) { rms_row(x.data() + t * d_.dim, out.data() + t * d_.dim, d_.dim, norm_, d_.eps); });
        return out;
    }

    // The context [rows, 1536] float32 row-major: text_embedding of the hidden states.
    std::vector<float> context(const std::vector<int32_t>& ids) const {
        using namespace cpu_text;
        const std::vector<float> h = hidden(ids);
        Pool pool(threads_);
        const size_t S = d_.dim, D = dim_, T = rows_, lds = S + 32, ldd = D + 32;
        avector<uint16_t> xb(T * lds);
        // the hidden states as bf16 (the encoder's output dtype), text_embedding.0
        pool.run(T, [&](size_t t) { bf16_row(isa_, h.data() + t * S, nullptr, 1.f, xb.data() + t * lds, S); });
        avector<float> y(T * D);
        gemm(pool, isa_, T, {{xb.data(), lds, &te0_, y.data(), D, false}});
        // GELU (tanh), rounded to bf16 as text_embedding.2's input
        avector<uint16_t> yb(T * ldd);
        pool.run(T, [&](size_t t) {
            float* r = y.data() + t * D;
            for (size_t i = 0; i < D; ++i) {
                const double v = r[i];
                r[i] = static_cast<float>(0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))));
            }
            bf16_row(isa_, r, nullptr, 1.f, yb.data() + t * ldd, D);
        });
        std::vector<float> out(T * D);
        gemm(pool, isa_, T, {{yb.data(), ldd, &te2_, out.data(), D, false}});
        return out;
    }

private:
    void check(const std::vector<int32_t>& ids) const {
        if (ids.size() > rows_) throw std::runtime_error("mosssfx: a prompt has at most " + std::to_string(rows_) + " ids");
        for (int32_t id : ids)
            if (id < 0 || static_cast<size_t>(id) >= d_.vocab) throw std::runtime_error("mosssfx: token id out of range");
    }

    cpu_text::Qwen3Dims d_{};
    size_t rows_ = 512, dim_ = 1536, threads_ = 1;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
    cpu_text::TextWeights weights_;
    cpu_text::EmbeddingRows embed_;
    std::vector<cpu_text::Qwen3Layer> layers_;
    const float* norm_ = nullptr;
    cpu_text::Linear te0_, te2_;
};

}  // namespace open_diffusion::mosssfx

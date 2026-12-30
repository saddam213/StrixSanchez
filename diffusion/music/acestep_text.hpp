// ACE-Step 1.5's text and condition path on the CPU, once per request: the DiT's cross-attention input [rows, 2048]
// (what the transformer's condition_embedder receives) from the formatted caption's and lyrics' ids, for text2music
// (kernels/utilities/dit-chain/export_acestep_text.py writes the weights, the silence latent and the bundle's "text"
// entry; the shapes and constants below are that entry's).
//
//   Qwen3-Embedding-0.6B (transformers' Qwen3Model) on the caption's ids: the ids' embedding rows through 28 pre-norm
//     layers, x += attention(norm(x)), x += mlp(norm(x)), then the final norm: last_hidden_state [n, 1024]. Every
//     Qwen3RMSNorm (the layer norms, the q / k norms and the final norm) is x / sqrt(mean(x^2) + 1e-6) * w. The
//     attention: q_proj, k_proj and v_proj (no biases), q and k RMSNorm per head of 128, rotate-half RoPE on all 128
//     dims, theta 1e6, at the token's index, causal, 16 query heads on 8 key / value heads (head h reads h / 2),
//     scale 1 / sqrt(128), then o_proj. The MLP is SwiGLU 1024 -> 3072 -> 1024.
//   The condition encoder (diffusers condition_embedder_ace_step.py AceStepConditionEncoder; the checkpoint's own
//     modeling_acestep_v15_turbo.py runs the same model), 2048 wide. Its encoder layer is Qwen3's layer at that width
//     (16 query heads on 8 key / value heads of 128, the same norms and RoPE, SwiGLU 2048 -> 6144 -> 2048) with
//     bidirectional attention: in a sliding_attention layer (0, 2, 4, ...) query i sees the keys j with
//     |i - j| <= 128, in a full_attention layer all of them.
//   - the caption rows: text_projector (1024 -> 2048, no bias) of last_hidden_state.
//   - the lyric rows: the lyrics' ids' rows of Qwen3's embedding table (a lookup: the lyrics do not go through
//     Qwen3's layers), embed_tokens (1024 -> 2048, with a bias), 8 encoder layers, the final norm.
//   - the timbre row: with no reference audio, the silence latent's first 750 frames [750, 64] (the VAE latent of
//     silence) through embed_tokens (64 -> 2048, with a bias), 4 encoder layers and the final norm; its row 0 (the
//     special_token is not prepended). It does not depend on the request and is computed at load.
//   - pack_sequences of one request, every row valid: the lyric rows, the timbre row, the caption rows. The
//     pipeline's encoder_attention_mask is all ones, and the DiT's cross-attention gets no mask (diffusers passes
//     None, the original replaces it with None): a padded batch's padding rows would be attended.
//
// Its file holds bf16, as the checkpoints do. The Linears (packed for cpu_text.hpp's GEMM, "panel64") and the rest
// stay bf16 in memory (1.95 GiB, one unbuffered read at load); the embedding table stays in the file, and a request's
// rows are read when it is encoded. Activations are fp32, the output too. A Linear's input is rounded to bf16 (as the
// bf16 pipeline's are, the silence latent included) and its products are summed in fp32: AVX-512 BF16 (vdpbf16ps)
// where the CPU has it, else AVX2 / FMA, else plain C++. The RoPE tables are rounded to bf16, as the pipeline's are
// (cast to the activations' dtype). An encode runs on the machine's hardware threads (set_threads), started for the
// call and joined before it returns, with denormals flushed to zero on them; the calling thread's MXCSR is restored.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <cstring>
#include <fstream>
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

namespace open_diffusion::acestep {

namespace text_ops {

// The threads, the GEMM, the row operations and attention are cpu_text.hpp's, the weights cpu_weights.hpp's and the
// layers (with the sliding window) qwen3_layers.hpp's.
using namespace cpu_text;

}  // namespace text_ops

class TextEncoder {
public:
    // Reads text["file"] through text (bundle.json's "text" entry): the weights, 1.95 GiB, in one read, and
    // the silence latent; computes the timbre row (about 0.15 s).
    TextEncoder(const ModelFiles& files, const nlohmann::json& text);

    // The DiT's cross-attention input [rows(caption_ids.size(), lyric_ids.size()), 2048] float32 row-major for one
    // request: the lyric rows, the timbre row, the caption rows (what the transformer's condition_embedder receives).
    // caption_ids: the tokenizer's ids of the entry's caption template filled in, no special tokens added, cut to
    // max_caption_tokens() - 1, then eos_id; lyric_ids: the same of the lyric template (max_lyric_tokens()). Every row
    // is valid: the pipeline's mask is all ones and it attends every row.
    std::vector<float> context(const std::vector<int32_t>& caption_ids, const std::vector<int32_t>& lyric_ids) const;

    static size_t rows(size_t caption_ids, size_t lyric_ids) { return lyric_ids + 1 + caption_ids; }
    size_t width() const { return encoder_dims_.dim; }
    size_t max_caption_tokens() const { return max_caption_; }
    size_t max_lyric_tokens() const { return max_lyric_; }

    // The silence latent [silence_frames(), channels()] float32 row-major: text2music's timbre input and the source
    // half of its context latents; silence(frames) is its first frames, tiled past its end (prepare_src_latents).
    const std::vector<float>& silence_latent() const { return silence_; }
    size_t silence_frames() const { return silence_.size() / encoder_dims_.timbre_dim; }
    size_t channels() const { return encoder_dims_.timbre_dim; }
    std::vector<float> silence(size_t frames) const;

    // The parts, for tests: Qwen3's last_hidden_state [n, 1024], the caption rows [n, 2048] (text_projector of it),
    // the lyric rows [n, 2048], the timbre row [2048] (computed at load with the best instruction set) and the timbre
    // row of latents [frames, channels()] (a VAE latent of reference audio; timbre() is timbre(silence(750), 750)).
    std::vector<float> hidden(const std::vector<int32_t>& caption_ids) const;
    std::vector<float> caption(const std::vector<int32_t>& caption_ids) const;
    std::vector<float> lyrics(const std::vector<int32_t>& lyric_ids) const;
    const std::vector<float>& timbre() const { return timbre_; }
    std::vector<float> timbre(const std::vector<float>& latents, size_t frames) const;

    // Threads of an encode (default: the machine's) and the GEMM's instruction set (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(text_ops::Isa isa);
    text_ops::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

private:
    // Qwen3 (causal) or an encoder of the condition encoder (bidirectional)
    struct Stack {
        text_ops::Qwen3Dims d;
        bool causal;
        std::vector<text_ops::Qwen3Layer> layers;
        const float* norm;                                                 // the final norm
    };
    struct EncoderDims {
        size_t dim, text_dim, timbre_dim;
    };

    void check(const std::vector<int32_t>& ids, size_t max, const char* what) const;
    void run(text_ops::Pool& pool, const Stack& s, float* x, size_t rows) const;
    text_ops::avector<float> qwen(text_ops::Pool& pool, const std::vector<int32_t>& ids) const;
    void caption(text_ops::Pool& pool, const std::vector<int32_t>& ids, float* out) const;
    void lyrics(text_ops::Pool& pool, const std::vector<int32_t>& ids, float* out) const;
    std::vector<float> timbre(text_ops::Pool& pool, const float* latents, size_t frames) const;

    Stack qwen_{}, lyric_encoder_{}, timbre_encoder_{};
    EncoderDims encoder_dims_{};
    size_t vocab_ = 0, max_caption_ = 256, max_lyric_ = 2048, timbre_frames_ = 750, threads_ = 1;
    text_ops::Isa isa_ = text_ops::Isa::scalar;
    text_ops::EmbeddingRows embed_;                                            // the table stays in the file
    text_ops::TextWeights weights_;                                            // everything else, bf16, and the fp32 copies
    text_ops::Linear projector_, lyric_embed_, timbre_embed_;
    std::vector<float> silence_, timbre_;
};

inline TextEncoder::TextEncoder(const ModelFiles& files, const nlohmann::json& text) {
    // Shapes and constants
    const nlohmann::json& q = text.at("qwen");
    qwen_.d = text_ops::qwen3_dims(q);
    qwen_.causal = true;
    vocab_ = qwen_.d.vocab;
    const size_t qwen_layers = qwen_.d.layers;
    const nlohmann::json& e = text.at("encoder");
    Stack enc{};
    enc.d = text_ops::qwen3_dims(e, false);
    enc.causal = false;
    lyric_encoder_ = timbre_encoder_ = enc;
    encoder_dims_.dim = enc.d.dim;
    encoder_dims_.text_dim = e.at("text_dim").get<size_t>();
    encoder_dims_.timbre_dim = e.at("timbre_dim").get<size_t>();
    const auto lyric_windows = e.at("lyric_windows").get<std::vector<size_t>>();
    const auto timbre_windows = e.at("timbre_windows").get<std::vector<size_t>>();
    max_caption_ = text.at("caption").value("max_tokens", size_t(256));
    max_lyric_ = text.at("lyric").value("max_tokens", size_t(2048));
    timbre_frames_ = text.value("timbre_frames", size_t(750));
    for (const Stack* s : {&qwen_, &enc})
        if (!s->d.attention_ok()) throw std::runtime_error("acestep: unknown text entry");
    if (text.value("dim", size_t(0)) != encoder_dims_.dim || encoder_dims_.text_dim != qwen_.d.dim || lyric_windows.empty() ||
        timbre_windows.empty() || max_caption_ == 0 || max_lyric_ == 0 || timbre_frames_ == 0 ||
        text.at("dtype").get<std::string>() != "bf16")
        throw std::runtime_error("acestep: unknown text entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = text_ops::best_isa();

    // Weights: everything but the embedding table, in one read
    weights_ = text_ops::TextWeights("acestep", {{&text.at("tensors"), files.path(text.at("file").get<std::string>())}},
                                     std::min<size_t>(8, threads_));
    text_ops::TextWeights& w = weights_;
    const auto layers = [&](Stack& s, const std::string& prefix, size_t count, const std::vector<size_t>& windows) {
        for (size_t l = 0; l < count; ++l)
            s.layers.push_back(text_ops::qwen3_layer(w, prefix + "layers." + std::to_string(l) + ".", s.d,
                                                     windows.empty() ? 0 : windows[l]));
        s.norm = w.f32(prefix + "norm.weight", {s.d.dim});
    };

    // Qwen3: the embedding table stays in the file
    embed_ = w.embedding("text_encoder.embed_tokens.weight", vocab_, qwen_.d.dim);
    layers(qwen_, "text_encoder.", qwen_layers, {});

    // The condition encoder: text_projector, the lyric and timbre encoders
    const size_t D = encoder_dims_.dim;
    projector_ = w.linear("encoder.text_projector.weight", D, encoder_dims_.text_dim);
    lyric_embed_ = w.linear("encoder.lyric_encoder.embed_tokens.weight", D, encoder_dims_.text_dim,
                            w.f32("encoder.lyric_encoder.embed_tokens.bias", {D}));
    layers(lyric_encoder_, "encoder.lyric_encoder.", lyric_windows.size(), lyric_windows);
    timbre_embed_ = w.linear("encoder.timbre_encoder.embed_tokens.weight", D, encoder_dims_.timbre_dim,
                             w.f32("encoder.timbre_encoder.embed_tokens.bias", {D}));
    layers(timbre_encoder_, "encoder.timbre_encoder.", timbre_windows.size(), timbre_windows);

    // The silence latent, float32 [frames, channels]; the timbre row of its first timbre_frames frames
    const nlohmann::json& sl = text.at("silence_latent");
    const auto shape = sl.at("shape").get<std::vector<size_t>>();
    const std::string silence = sl.at("file").get<std::string>();
    const std::vector<char> silence_bytes = files.bytes(silence);   // model.config's entry, or the file
    if (sl.at("dtype").get<std::string>() != "f32" || shape.size() != 2 || shape[0] == 0 || shape[1] != encoder_dims_.timbre_dim ||
        silence_bytes.size() != shape[0] * shape[1] * 4)
        throw std::runtime_error("acestep: unknown silence latent " + silence);
    silence_.resize(shape[0] * shape[1]);
    std::memcpy(silence_.data(), silence_bytes.data(), silence_bytes.size());
    text_ops::Pool pool(threads_);
    timbre_ = timbre(pool, silence_.data(), std::min(timbre_frames_, shape[0]));
}

inline void TextEncoder::set_isa(text_ops::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(text_ops::best_isa()))
        throw std::runtime_error(std::string("acestep: this CPU has no ") + text_ops::isa_name(isa));
    isa_ = isa;
}

inline void TextEncoder::check(const std::vector<int32_t>& ids, size_t max, const char* what) const {
    if (ids.empty() || ids.size() > max)
        throw std::runtime_error(std::string("acestep: ") + what + " has 1 to " + std::to_string(max) + " ids");
    for (int32_t id : ids)
        if (id < 0 || static_cast<size_t>(id) >= vocab_) throw std::runtime_error("acestep: token id out of range");
}

inline void TextEncoder::run(text_ops::Pool& pool, const Stack& s, float* x, size_t T) const {
    text_ops::run_qwen3_layers(pool, isa_, s.d, s.layers.data(), s.layers.size(), s.causal, x, T);
}

inline text_ops::avector<float> TextEncoder::qwen(text_ops::Pool& pool, const std::vector<int32_t>& ids) const {
    // Qwen3's residual stream after its last layer (before the final norm)
    text_ops::avector<float> x(ids.size() * qwen_.d.dim);
    embed_.read(ids, x.data());
    run(pool, qwen_, x.data(), ids.size());
    return x;
}

inline void TextEncoder::caption(text_ops::Pool& pool, const std::vector<int32_t>& ids, float* out) const {
    using namespace text_ops;
    // Qwen3, its final norm into text_projector's input, text_projector
    const avector<float> x = qwen(pool, ids);
    const size_t T = ids.size(), S = qwen_.d.dim, ldx = S + 32;
    avector<uint16_t> xb(T * ldx);
    rms_norm_bf16(pool, isa_, x.data(), T, S, qwen_.norm, qwen_.d.eps, xb.data(), ldx);
    gemm(pool, isa_, T, {{xb.data(), ldx, &projector_, out, encoder_dims_.dim, false}});
}

inline void TextEncoder::lyrics(text_ops::Pool& pool, const std::vector<int32_t>& ids, float* out) const {
    using namespace text_ops;
    // The embedding rows (bf16, embed_tokens' input as they are), embed_tokens, the layers, the final norm
    const size_t T = ids.size(), S = encoder_dims_.text_dim, D = encoder_dims_.dim, ldx = S + 32;
    avector<uint16_t> xb(T * ldx);
    embed_.read(ids, xb.data(), ldx);
    avector<float> x(T * D);
    gemm(pool, isa_, T, {{xb.data(), ldx, &lyric_embed_, x.data(), D, false}});
    run(pool, lyric_encoder_, x.data(), T);
    pool.run(T, [&](size_t t) { rms_row(x.data() + t * D, out + t * D, D, lyric_encoder_.norm, lyric_encoder_.d.eps); });
}

inline std::vector<float> TextEncoder::timbre(text_ops::Pool& pool, const float* latents, size_t T) const {
    using namespace text_ops;
    // embed_tokens of the latents, the layers, the final norm of row 0
    const size_t C = encoder_dims_.timbre_dim, D = encoder_dims_.dim, ldx = C + 32;
    avector<uint16_t> xb(T * ldx);
    pool.run(T, [&](size_t t) { bf16_row(isa_, latents + t * C, nullptr, 1.f, xb.data() + t * ldx, C); });
    avector<float> x(T * D);
    gemm(pool, isa_, T, {{xb.data(), ldx, &timbre_embed_, x.data(), D, false}});
    run(pool, timbre_encoder_, x.data(), T);
    std::vector<float> row(D);
    rms_row(x.data(), row.data(), D, timbre_encoder_.norm, timbre_encoder_.d.eps);
    return row;
}

inline std::vector<float> TextEncoder::silence(size_t frames) const {
    const size_t C = encoder_dims_.timbre_dim, S = silence_frames();
    std::vector<float> out(frames * C);
    for (size_t t = 0; t < frames; ++t) std::copy_n(silence_.data() + t % S * C, C, out.data() + t * C);
    return out;
}

inline std::vector<float> TextEncoder::hidden(const std::vector<int32_t>& ids) const {
    check(ids, max_caption_, "a caption");
    text_ops::Pool pool(threads_);
    const text_ops::avector<float> x = qwen(pool, ids);
    const size_t D = qwen_.d.dim;
    std::vector<float> out(ids.size() * D);
    pool.run(ids.size(), [&](size_t t) { text_ops::rms_row(x.data() + t * D, out.data() + t * D, D, qwen_.norm, qwen_.d.eps); });
    return out;
}

inline std::vector<float> TextEncoder::caption(const std::vector<int32_t>& ids) const {
    check(ids, max_caption_, "a caption");
    text_ops::Pool pool(threads_);
    std::vector<float> out(ids.size() * encoder_dims_.dim);
    caption(pool, ids, out.data());
    return out;
}

inline std::vector<float> TextEncoder::lyrics(const std::vector<int32_t>& ids) const {
    check(ids, max_lyric_, "a lyric");
    text_ops::Pool pool(threads_);
    std::vector<float> out(ids.size() * encoder_dims_.dim);
    lyrics(pool, ids, out.data());
    return out;
}

inline std::vector<float> TextEncoder::timbre(const std::vector<float>& latents, size_t frames) const {
    if (frames == 0 || latents.size() != frames * encoder_dims_.timbre_dim)
        throw std::runtime_error("acestep: latents are not [frames, channels]");
    text_ops::Pool pool(threads_);
    return timbre(pool, latents.data(), frames);
}

inline std::vector<float> TextEncoder::context(const std::vector<int32_t>& caption_ids,
                                               const std::vector<int32_t>& lyric_ids) const {
    // The lyric rows, the timbre row, the caption rows
    check(caption_ids, max_caption_, "a caption");
    check(lyric_ids, max_lyric_, "a lyric");
    text_ops::Pool pool(threads_);
    const size_t L = lyric_ids.size(), D = encoder_dims_.dim;
    std::vector<float> out(rows(caption_ids.size(), L) * D);
    lyrics(pool, lyric_ids, out.data());
    std::copy(timbre_.begin(), timbre_.end(), out.begin() + L * D);
    caption(pool, caption_ids, out.data() + (L + 1) * D);
    return out;
}

}  // namespace open_diffusion::acestep

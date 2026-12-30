// MiniMax-H3's text path on the CPU, once per prompt, for the image model (MiniMax-H3-Image) and the video model
// (MiniMax-H3): TXT0 [tokens, 5376], the text rows of the transformer's packed sequence as its first block receives
// them, from the prompt's ids (kernels/utilities/dit-chain/export_h3_text.py writes the weights and the bundle's "text"
// entry; the shapes and constants below are that entry's).
//
// Both models condition on hidden_states[50] of a Qwen3-VL-32B; ClipProj (NicoLab28/ClipProj-MiniMax-H3, applied as the
// ComfyUI-ClipProj node's ProjectedCLIP._encode applies it) maps a small Qwen3-VL's hidden state into that space:
//
//   Qwen3-VL-4B-Instruct's language model (transformers 5.27 models/qwen3_vl/modeling_qwen3_vl.py, Qwen3VLTextModel
//     on text; the vision tower is not used) on the raw prompt's ids: the embedding rows through its first `tap` (24)
//     pre-norm layers, x += attention(norm(x)), x += mlp(norm(x)); h = hidden_states[tap], the residual stream after
//     layer tap - 1, without the final norm. Every Qwen3VLTextRMSNorm (the layer norms and the q / k norms) is
//     x / sqrt(mean(x^2) + 1e-6) * w. The attention: q_proj, k_proj and v_proj (no biases), q and k RMSNorm per head
//     of 128, rotate-half RoPE on all 128 dims, theta 5e6, at the token's index (text has the index on all three
//     mrope axes, which makes it plain RoPE), causal, 32 query heads on 8 key / value heads (head h reads h / 4),
//     scale 1 / sqrt(128), then o_proj. The MLP is SwiGLU 2560 -> 9728 -> 2560.
//   ClipProj, float32 as the node runs it: xn = (h - mean_in) / std_in; yn = xn @ W (the ridge map [2560, 5120]),
//     plus, with a -mlp file, its residual network of xn (Linears with GELU (erf) between them; without W the network
//     alone); cond = yn * std_out + mean_out; then row 0, Qwen's attention sink, which the calibration left out, is
//     sink_out (a -mlp file has none: the exporter takes the ridge file's).
//   The transformer's text stream (diffusers transformer_minimax_h3_image.py, MiniMaxH3ImageTransformer2DModel.forward
//     up to its first block; the video model's transformer_minimax_h3.py, MiniMaxH3Transformer3DModel.forward, runs
//     the same modules with weights of its own): context_embedder (ComfyUI's condition_proj, 5120 -> 5376 with a
//     bias) of cond, then token_refiner: 2 plain pre-norm blocks, x += attn(norm1(x)), x += ff(norm2(x)), and its
//     final norm. Every norm there is nn.RMSNorm, x / sqrt(mean(x^2) + 1e-5) * w. The attention: to_q, to_k and to_v
//     (5376 -> 7168, no biases), q and k RMSNorm per head of 128 (eps 1e-5), no RoPE, no mask (every row sees every
//     row), 56 heads, scale 1 / sqrt(128), then to_out.0 (7168 -> 5376). The feed-forward: ff.net.0.proj (5376 ->
//     2 x 14336) gives [value | gate], value * silu(gate), then ff.net.2 (14336 -> 5376). No modulation, no biases.
//
// The text window is the entry's max_tokens: 512 for the image model, 1024 for the video model (its prompts are long).
// Its file holds bf16, as the checkpoints do. The Linears (packed for cpu_text.hpp's GEMM, "panel64") and the rest stay
// bf16 in memory (6.0 GiB: Qwen's 24 layers and the transformer's text tensors, one unbuffered read per file at load);
// the embedding table stays in the file, and a prompt's rows are read when it is encoded. A model can read Qwen's part
// from another bundle's file, as the video model reads the image model's file: the entry's "lm" names that file
// (relative to the bundle's directory, or absolute), its size (checked) and the index of the tensors read from it
// (Qwen's embedding table and layers; the rest of that file is not read); "file" then holds the rest (the video model's
// text_refiner.bin: its context_embedder and token_refiner). text_projection.bin holds ClipProj's
// tensors float32 (52 MB), a -mlp network's weights bf16, packed (0.5 GB, its biases float32). Activations are fp32. A
// Linear's input is rounded to bf16 (as the bf16 pipeline's are: cond too, which the transformer casts to its dtype)
// and its products are summed in fp32: AVX-512 BF16 (vdpbf16ps) where the CPU has it, else AVX2 / FMA, else plain
// C++. ClipProj's ridge map is a float32 product (FMA on AVX2); its residual network's inputs are rounded to bf16 like
// a Linear's (the node runs it in fp16), its GELU is fp32. The RoPE tables are rounded to bf16, as the pipeline's are
// (cast to the activations' dtype). An encode runs on the machine's hardware threads (set_threads), started for the
// call and joined before it returns, with denormals flushed to zero on them; the calling thread's MXCSR is restored.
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

namespace open_diffusion::h3 {

namespace text_ops {

// The threads, the GEMM, the row operations and attention are cpu_text.hpp's, the weights cpu_weights.hpp's and the
// Qwen3 layers qwen3_layers.hpp's; the float32 product is H3's own.
using namespace cpu_text;

#if CPU_TEXT_X86
// The tile's accumulators are named variables a<row><half>, each statement unrolled for the MR of the instantiation:
// MSVC keeps an array of them on the stack.
#define H3_TEXT_ROWS(f) f(0) f(1) f(2) f(3) f(4) f(5)

// MR rows by 16 outputs: acc = y (or 0 with init), acc += x[r][i] w[i][0, 16) over the chunk's kn inputs, one FMA a
// term, in order; y = acc. x is the tile's first row at the chunk's first input, w the chunk's first row of the 16
// outputs (row stride ldw).
template <int MR>
CPU_TEXT_AVX2 inline void tile_f32_avx2(const float* x, size_t ldx, const float* w, size_t ldw, size_t kn, float* y,
                                        size_t ldy, bool init) {
#define H3_TEXT_DECLARE(r) __m256 a##r##0 = _mm256_setzero_ps(), a##r##1 = _mm256_setzero_ps();
#define H3_TEXT_LOAD(r)                                \
    if constexpr (MR > r) {                            \
        if (!init) {                                   \
            a##r##0 = _mm256_loadu_ps(y + r * ldy);    \
            a##r##1 = _mm256_loadu_ps(y + r * ldy + 8); \
        }                                              \
    }
#define H3_TEXT_FMA(r)                                              \
    if constexpr (MR > r) {                                         \
        const __m256 xr = _mm256_broadcast_ss(x + r * ldx + i);     \
        a##r##0 = _mm256_fmadd_ps(xr, w0, a##r##0);                 \
        a##r##1 = _mm256_fmadd_ps(xr, w1, a##r##1);                 \
    }
#define H3_TEXT_STORE(r)                             \
    if constexpr (MR > r) {                          \
        _mm256_storeu_ps(y + r * ldy, a##r##0);      \
        _mm256_storeu_ps(y + r * ldy + 8, a##r##1);  \
    }
    H3_TEXT_ROWS(H3_TEXT_DECLARE)
    H3_TEXT_ROWS(H3_TEXT_LOAD)
    for (size_t i = 0; i < kn; ++i, w += ldw) {
        const __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8);
        H3_TEXT_ROWS(H3_TEXT_FMA)
    }
    H3_TEXT_ROWS(H3_TEXT_STORE)
#undef H3_TEXT_DECLARE
#undef H3_TEXT_LOAD
#undef H3_TEXT_FMA
#undef H3_TEXT_STORE
}

using TileF32 = void (*)(const float* x, size_t ldx, const float* w, size_t ldw, size_t kn, float* y, size_t ldy,
                         bool init);

inline TileF32 f32_tile(size_t rows) {
    static const TileF32 table[6] = {tile_f32_avx2<1>, tile_f32_avx2<2>, tile_f32_avx2<3>,
                                     tile_f32_avx2<4>, tile_f32_avx2<5>, tile_f32_avx2<6>};
    return table[rows - 1];
}
#undef H3_TEXT_ROWS
#endif

// y [rows, n] (row stride ldy) = x [rows, k] (row stride ldx) @ w [k, n] (row-major), all float32. A job is a group
// of 64 outputs for a block of rows; it runs the inputs 256 at a time (the group's 64 KB of w stay in the core's L2)
// over all its rows, a tile of 6 rows by 16 outputs at a time. Each output's sum runs over the inputs in order, so the
// result does not depend on the threads. n % 16 == 0.
inline void matmul_f32(Pool& pool, Isa isa, const float* x, size_t ldx, size_t rows, const float* w, size_t k,
                       size_t n, float* y, size_t ldy) {
    constexpr size_t NG = 64, KC = 256, MR = 6;
    const size_t groups = (n + NG - 1) / NG, tiles = (rows + MR - 1) / MR;
    const size_t blocks = std::min(tiles, std::max<size_t>(1, (4 * pool.size() + groups - 1) / groups));
    const size_t block_rows = (tiles + blocks - 1) / blocks * MR;
    const size_t row_blocks = (rows + block_rows - 1) / block_rows;
    pool.run(groups * row_blocks, [&](size_t j) {
        const size_t n0 = j / row_blocks * NG, n1 = std::min(n, n0 + NG);
        const size_t r0 = j % row_blocks * block_rows, r1 = std::min(rows, r0 + block_rows);
        for (size_t k0 = 0; k0 < k; k0 += KC) {
            const size_t kn = std::min(KC, k - k0);
            for (size_t r = r0; r < r1; r += MR) {
                const size_t m = std::min(MR, r1 - r);
                for (size_t c = n0; c < n1; c += 16) {
#if CPU_TEXT_X86
                    if (isa != Isa::scalar) {
                        f32_tile(m)(x + r * ldx + k0, ldx, w + k0 * n + c, n, kn, y + r * ldy + c, ldy, k0 == 0);
                        continue;
                    }
#endif
                    for (size_t i = 0; i < m; ++i) {
                        float acc[16];
                        for (size_t o = 0; o < 16; ++o) acc[o] = k0 == 0 ? 0.f : y[(r + i) * ldy + c + o];
                        for (size_t q = 0; q < kn; ++q) {
                            const float xv = x[(r + i) * ldx + k0 + q];
                            const float* wq = w + (k0 + q) * n + c;
                            for (size_t o = 0; o < 16; ++o) acc[o] += xv * wq[o];
                        }
                        for (size_t o = 0; o < 16; ++o) y[(r + i) * ldy + c + o] = acc[o];
                    }
                }
            }
        }
    });
}

}  // namespace text_ops

class TextEncoder {
public:
    // Reads text["file"] through text (bundle.json's "text" entry): the weights, 6.0 GiB, in one read (and
    // one of text["lm"]["file"], where Qwen's part is another bundle's), and ClipProj's tensors
    // (text["clipproj"]["file"]); about 1.4 s.
    TextEncoder(const ModelFiles& files, const nlohmann::json& text);

    // TXT0 [ids.size(), 5376] float32 row-major for a prompt's ids: the text rows the transformer's first block
    // receives. ids: the tokenizer's ids of the raw prompt (no template, no special tokens added), cut to
    // max_tokens(), at least one (for an empty prompt the caller passes the entry's empty_ids, [151643]). One row
    // per id, as the pipeline gives the
    // transformer an unpadded prompt.
    std::vector<float> context(const std::vector<int32_t>& ids) const;

    size_t width() const { return refiner_dims_.dim; }
    size_t max_tokens() const { return max_tokens_; }

    // The three parts, for tests: Qwen's hidden_states[tap] [ids.size(), 2560]; ClipProj's cond [rows, 5120] of
    // hidden [rows, 2560]; TXT0 [rows, 5376] of cond [rows, 5120]. context(ids) is
    // refine(project(hidden(ids), n), n), bit for bit.
    std::vector<float> hidden(const std::vector<int32_t>& ids) const;
    std::vector<float> project(const std::vector<float>& hidden, size_t rows) const;
    std::vector<float> refine(const std::vector<float>& cond, size_t rows) const;

    // Threads of an encode (default: the machine's) and the GEMM's instruction set (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(text_ops::Isa isa);
    text_ops::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

private:
    struct RefinerDims {
        size_t dim, text_dim, heads, head_dim, ffn, blocks;
        float eps, qk_eps, final_eps;
    };
    struct Block {
        const float *norm1, *norm2, *q_norm, *k_norm;
        text_ops::Linear q, k, v, o, ff_in, ff_out;                          // ff_in: [value | gate]
    };

    void check(const std::vector<int32_t>& ids) const;
    text_ops::avector<float> hidden(text_ops::Pool& pool, const std::vector<int32_t>& ids) const;
    text_ops::avector<float> project(text_ops::Pool& pool, const float* h, size_t rows) const;
    std::vector<float> refine(text_ops::Pool& pool, const float* cond, size_t rows) const;

    text_ops::Qwen3Dims qwen_dims_{};
    RefinerDims refiner_dims_{};
    size_t tap_ = 0, max_tokens_ = 512, threads_ = 1;
    text_ops::Isa isa_ = text_ops::Isa::scalar;
    text_ops::EmbeddingRows embed_;                                            // the table stays in its file
    text_ops::TextWeights weights_;                                            // everything else, bf16, a block a file
    std::vector<text_ops::Qwen3Layer> layers_;                                 // layers 0 .. tap - 1
    text_ops::Linear embedder_;                                                // context_embedder
    std::vector<Block> blocks_;
    const float* final_norm_ = nullptr;
    // ClipProj, pointers into clip_ (text_projection.bin as it is): the standardisation, the ridge map (or null), sink_out (or
    // null), the residual network's Linears (or none)
    text_ops::WeightBlock clip_;
    const float *mean_in_ = nullptr, *std_in_ = nullptr, *mean_out_ = nullptr, *std_out_ = nullptr;
    const float *ridge_ = nullptr, *sink_ = nullptr;
    std::vector<text_ops::Linear> mlp_;
};

inline TextEncoder::TextEncoder(const ModelFiles& files, const nlohmann::json& text) {
    using text_ops::Linear;
    // Shapes and constants
    qwen_dims_ = text_ops::qwen3_dims(text.at("qwen"));
    tap_ = text.at("tap").get<size_t>();
    const nlohmann::json& rf = text.at("refiner");
    refiner_dims_.dim = rf.at("dim").get<size_t>();
    refiner_dims_.text_dim = rf.at("text_dim").get<size_t>();
    refiner_dims_.heads = rf.at("heads").get<size_t>();
    refiner_dims_.head_dim = rf.at("head_dim").get<size_t>();
    refiner_dims_.ffn = rf.at("ffn").get<size_t>();
    refiner_dims_.blocks = rf.at("blocks").get<size_t>();
    refiner_dims_.eps = rf.at("eps").get<float>();
    refiner_dims_.qk_eps = rf.at("qk_eps").get<float>();
    refiner_dims_.final_eps = rf.at("final_eps").get<float>();
    max_tokens_ = text.value("max_tokens", size_t(512));
    if (tap_ == 0 || tap_ > qwen_dims_.layers || !qwen_dims_.attention_ok() || refiner_dims_.heads == 0 || refiner_dims_.dim % 16 || refiner_dims_.text_dim % 16 || max_tokens_ == 0 || text.value("dim", size_t(0)) != refiner_dims_.dim ||
        text.at("dtype").get<std::string>() != "bf16")
        throw std::runtime_error("h3: unknown text entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = text_ops::best_isa();

    // Weights: a file's tensors but the embedding table, in one read a file: the entry's "file" and, where Qwen's part
    // is another bundle's file, the "lm" part's (only the tensors its index names are read from it)
    const auto count = [](const nlohmann::json& t) { return text_ops::elements(t.at("shape").get<std::vector<size_t>>()); };
    // (and, for a user's transformer, its "overlay": the transformer checkpoint's tensors, transformer_pack.cpp)
    std::vector<text_ops::TextWeights::Part> parts =
        cpu_text::text_parts(text, [&](const std::string& n) { return files.path(n); });
    if (text.contains("lm")) {
        const nlohmann::json& lm = text.at("lm");
        // the path relative to the model folder if the file is there, else a file of its name in the model folder or
        // a component folder (ModelFiles::resolve)
        std::filesystem::path file;
        try {
            file = files.resolve(lm.at("file").get<std::string>());
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("h3: ") + e.what() + " (the model reads Qwen's layers from it: the "
                                     "text entry's lm.file, another model's text_encoder.bin)");
        }
        if (lm.contains("size") && std::filesystem::file_size(file) != lm.at("size").get<uint64_t>())
            throw std::runtime_error("h3: " + file.string() + " is not the file the text entry's lm part indexes (its "
                                     "size differs)");
        parts.push_back({&lm.at("tensors"), file});
    }
    weights_ = text_ops::TextWeights("h3", parts, std::min<size_t>(8, threads_));
    text_ops::TextWeights& w = weights_;

    // Qwen3-VL: the embedding table stays in its file; layers 0 .. tap - 1
    embed_ = w.embedding("language_model.embed_tokens.weight", qwen_dims_.vocab, qwen_dims_.dim);
    for (size_t l = 0; l < tap_; ++l)
        layers_.push_back(text_ops::qwen3_layer(w, "language_model.layers." + std::to_string(l) + ".", qwen_dims_));

    // The transformer's text stream: context_embedder, the refiner's blocks, its final norm
    const size_t R = refiner_dims_.dim, RF = refiner_dims_.ffn, rqd = refiner_dims_.heads * refiner_dims_.head_dim;
    embedder_ = w.linear("context_embedder.weight", R, refiner_dims_.text_dim, w.f32("context_embedder.bias", {R}));
    for (size_t b = 0; b < refiner_dims_.blocks; ++b) {
        const std::string p = "token_refiner.refiner_blocks." + std::to_string(b) + ".";
        Block B{};
        B.norm1 = w.f32(p + "norm1.weight", {R});
        B.q = w.linear(p + "attn.to_q.weight", rqd, R);
        B.k = w.linear(p + "attn.to_k.weight", rqd, R);
        B.v = w.linear(p + "attn.to_v.weight", rqd, R);
        B.q_norm = w.f32(p + "attn.norm_q.weight", {refiner_dims_.head_dim});
        B.k_norm = w.f32(p + "attn.norm_k.weight", {refiner_dims_.head_dim});
        B.o = w.linear(p + "attn.to_out.0.weight", R, rqd);
        B.norm2 = w.f32(p + "norm2.weight", {R});
        B.ff_in = w.linear(p + "ff.net.0.proj.weight", 2 * RF, R);
        B.ff_out = w.linear(p + "ff.net.2.weight", R, RF);
        blocks_.push_back(B);
    }
    final_norm_ = w.f32("token_refiner.final_norm.weight", {R});

    // ClipProj, float32 (a residual network's weights bf16, packed), in one read
    const nlohmann::json& cp = text.at("clipproj");
    const nlohmann::json& cidx = cp.at("tensors");
    const std::filesystem::path clip_file = files.path(cp.at("file").get<std::string>());
    uint64_t clip_end = 0;
    for (const auto& t : cidx.items()) {
        const std::string what = "h3: ClipProj tensor " + t.key();
        const uint64_t bytes = checked_mul(count(t.value()), t.value().at("dtype").get<std::string>() == "f32" ? 4 : 2, what);
        clip_end = std::max(clip_end, checked_add(t.value().at("offset").get<uint64_t>(), bytes, what));
    }
    if (clip_end == 0 || std::filesystem::file_size(clip_file) < clip_end)
        throw std::runtime_error("h3: " + clip_file.string() + " is too short");
    clip_ = text_ops::WeightBlock(clip_file, 0, clip_end, std::min<size_t>(8, threads_));
    const text_ops::TensorIndex clip_index(cidx, "h3: ClipProj tensor ");
    const auto clip_tensor = [&](const std::string& name, const std::vector<size_t>& shape, const char* dtype,
                                 const char* layout) -> const char* {
        if (!clip_index.contains(name)) return nullptr;
        return clip_.at(clip_index.find(name, shape, layout, dtype).at("offset").get<uint64_t>());
    };
    const size_t D = qwen_dims_.dim, S = refiner_dims_.text_dim;
    const auto vec = [&](const char* name, size_t n) {
        const char* p = clip_tensor(name, {n}, "f32", "plain");
        if (!p) throw std::runtime_error(std::string("h3: ClipProj has no ") + name);
        return reinterpret_cast<const float*>(p);
    };
    mean_in_ = vec("mean_in", D);
    std_in_ = vec("std_in", D);
    mean_out_ = vec("mean_out", S);
    std_out_ = vec("std_out", S);
    ridge_ = reinterpret_cast<const float*>(clip_tensor("W", {D, S}, "f32", "plain"));
    sink_ = reinterpret_cast<const float*>(clip_tensor("sink_out", {S}, "f32", "plain"));
    // The residual network: mlp.<i> in the order of i, a GELU between two of them (the node's build_residual)
    size_t width = D;
    for (const size_t i : cp.value("mlp_layers", std::vector<size_t>{})) {
        const std::string p = "mlp." + std::to_string(i) + ".";
        if (!cidx.contains(p + "weight")) throw std::runtime_error("h3: ClipProj has no " + p + "weight");
        const size_t out = cidx.at(p + "weight").at("shape").at(0).get<size_t>();
        if (out % 16 || width % 2) throw std::runtime_error("h3: ClipProj tensor " + p + "weight cannot be packed");
        Linear L;
        L.w = reinterpret_cast<const uint16_t*>(clip_tensor(p + "weight", {out, width}, "bf16", "panel64"));
        L.b = reinterpret_cast<const float*>(clip_tensor(p + "bias", {out}, "f32", "plain"));
        L.out = out;
        L.in = width;
        mlp_.push_back(L);
        width = out;
    }
    if ((!ridge_ && mlp_.empty()) || (!mlp_.empty() && width != S))
        throw std::runtime_error("h3: ClipProj has neither a ridge map nor a residual network to " + std::to_string(S));
}

inline void TextEncoder::set_isa(text_ops::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(text_ops::best_isa()))
        throw std::runtime_error(std::string("h3: this CPU has no ") + text_ops::isa_name(isa));
    isa_ = isa;
}

inline void TextEncoder::check(const std::vector<int32_t>& ids) const {
    if (ids.empty() || ids.size() > max_tokens_) throw std::runtime_error("h3: a prompt has 1 to max_tokens ids");
    for (int32_t id : ids)
        if (id < 0 || static_cast<size_t>(id) >= qwen_dims_.vocab) throw std::runtime_error("h3: token id out of range");
}

inline text_ops::avector<float> TextEncoder::hidden(text_ops::Pool& pool, const std::vector<int32_t>& ids) const {
    using namespace text_ops;
    // Embedding rows, from the file; layers 0 .. tap - 1
    const size_t T = ids.size();
    avector<float> x(T * qwen_dims_.dim);
    embed_.read(ids, x.data());
    run_qwen3_layers(pool, isa_, qwen_dims_, layers_.data(), layers_.size(), true, x.data(), T);
    return x;
}

inline text_ops::avector<float> TextEncoder::project(text_ops::Pool& pool, const float* h, size_t T) const {
    using namespace text_ops;
    // The standardised hidden state, float32
    const size_t D = qwen_dims_.dim, S = refiner_dims_.text_dim;
    avector<float> xn(T * D), cond(T * S);
    pool.run(T, [&](size_t t) {
        const size_t N = D;                                                 // a local, so that MSVC vectorizes
        const float* src = h + t * N;
        float* dst = xn.data() + t * N;
        for (size_t i = 0; i < N; ++i) dst[i] = (src[i] - mean_in_[i]) / std_in_[i];
    });
    // yn: the ridge map and / or the residual network (its inputs bf16, a GELU (erf) between two Linears)
    if (ridge_) matmul_f32(pool, isa_, xn.data(), D, T, ridge_, D, S, cond.data(), S);
    if (!mlp_.empty()) {
        size_t width = D;
        for (const Linear& L : mlp_) width = std::max(width, L.out);
        const size_t ldx = width + 32;
        avector<uint16_t> xb(T * ldx);
        avector<float> y(T * width);
        pool.run(T, [&](size_t t) { bf16_row(isa_, xn.data() + t * D, nullptr, 1.f, xb.data() + t * ldx, D); });
        for (size_t l = 0; l < mlp_.size(); ++l) {
            const Linear& L = mlp_[l];
            gemm(pool, isa_, T, {{xb.data(), ldx, &L, y.data(), L.out, false}});
            if (l + 1 == mlp_.size()) break;
            pool.run(T, [&](size_t t) {
                const size_t N = L.out;
                float* v = y.data() + t * N;
                for (size_t i = 0; i < N; ++i) v[i] = 0.5f * v[i] * (1.f + std::erf(v[i] * 0.70710678118654752f));
                bf16_row(isa_, v, nullptr, 1.f, xb.data() + t * ldx, N);
            });
        }
        pool.run(T, [&](size_t t) {
            const size_t N = S;
            const float* src = y.data() + t * N;
            float* dst = cond.data() + t * N;
            if (ridge_)
                for (size_t i = 0; i < N; ++i) dst[i] += src[i];
            else
                for (size_t i = 0; i < N; ++i) dst[i] = src[i];
        });
    }
    // cond = yn std_out + mean_out; row 0 is the attention sink's measured value
    pool.run(T, [&](size_t t) {
        const size_t N = S;
        float* c = cond.data() + t * N;
        if (t == 0 && sink_)
            for (size_t i = 0; i < N; ++i) c[i] = sink_[i];
        else
            for (size_t i = 0; i < N; ++i) c[i] = c[i] * std_out_[i] + mean_out_[i];
    });
    return cond;
}

inline std::vector<float> TextEncoder::refine(text_ops::Pool& pool, const float* cond, size_t T) const {
    using namespace text_ops;
    const size_t S = refiner_dims_.text_dim, D = refiner_dims_.dim, F = refiner_dims_.ffn, H = refiner_dims_.heads, hd = refiner_dims_.head_dim, qd = H * hd;
    // bf16 GEMM input; + 32 values (64 bytes) so that consecutive rows do not map to the same cache sets
    const size_t ldx = std::max({S, D, F, qd}) + 32;
    avector<float> x(T * D), qkv(3 * T * qd), core(T * qd), ff(T * 2 * F);
    avector<uint16_t> xb(T * ldx);

    // context_embedder of cond, rounded to bf16 as the transformer's input
    pool.run(T, [&](size_t t) { bf16_row(isa_, cond + t * S, nullptr, 1.f, xb.data() + t * ldx, S); });
    gemm(pool, isa_, T, {{xb.data(), ldx, &embedder_, x.data(), D, false}});

    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    for (const Block& B : blocks_) {
        // Attention: projections, q / k RMSNorm per head (no RoPE), all rows, to_out.0
        float* q = qkv.data();
        float* k = q + T * qd;
        float* v = k + T * qd;
        rms_norm_bf16(pool, isa_, x.data(), T, D, B.norm1, refiner_dims_.eps, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.q, q, qd, false}, {xb.data(), ldx, &B.k, k, qd, false},
                             {xb.data(), ldx, &B.v, v, qd, false}});
        pool.run(T, [&](size_t t) {
            for (size_t h = 0; h < H; ++h) {
                rms_row(q + t * qd + h * hd, q + t * qd + h * hd, hd, B.q_norm, refiner_dims_.qk_eps);
                rms_row(k + t * qd + h * hd, k + t * qd + h * hd, hd, B.k_norm, refiner_dims_.qk_eps);
            }
        });
        attention(pool, q, qd, k, qd, v, qd, core.data(), qd, T, H, H, hd, scale, false);
        pool.run(T, [&](size_t t) { bf16_row(isa_, core.data() + t * qd, nullptr, 1.f, xb.data() + t * ldx, qd); });
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.o, x.data(), D, true}});
        // SwiGLU: ff.net.0.proj gives [value | gate], value * silu(gate) into ff.net.2
        rms_norm_bf16(pool, isa_, x.data(), T, D, B.norm2, refiner_dims_.eps, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.ff_in, ff.data(), 2 * F, false}});
        swiglu_bf16(pool, isa_, ff.data() + F, ff.data(), 2 * F, T, F, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &B.ff_out, x.data(), D, true}});
    }
    // The refiner's final norm: TXT0
    std::vector<float> out(T * D);
    pool.run(T, [&](size_t t) { rms_row(x.data() + t * D, out.data() + t * D, D, final_norm_, refiner_dims_.final_eps); });
    return out;
}

inline std::vector<float> TextEncoder::hidden(const std::vector<int32_t>& ids) const {
    check(ids);
    text_ops::Pool pool(threads_);
    const text_ops::avector<float> h = hidden(pool, ids);
    return std::vector<float>(h.begin(), h.end());
}

inline std::vector<float> TextEncoder::project(const std::vector<float>& hidden, size_t rows) const {
    if (rows == 0 || rows > max_tokens_ || hidden.size() != rows * qwen_dims_.dim)
        throw std::runtime_error("h3: hidden states are not [rows, " + std::to_string(qwen_dims_.dim) + "]");
    text_ops::Pool pool(threads_);
    const text_ops::avector<float> c = project(pool, hidden.data(), rows);
    return std::vector<float>(c.begin(), c.end());
}

inline std::vector<float> TextEncoder::refine(const std::vector<float>& cond, size_t rows) const {
    if (rows == 0 || rows > max_tokens_ || cond.size() != rows * refiner_dims_.text_dim)
        throw std::runtime_error("h3: cond is not [rows, " + std::to_string(refiner_dims_.text_dim) + "]");
    text_ops::Pool pool(threads_);
    return refine(pool, cond.data(), rows);
}

inline std::vector<float> TextEncoder::context(const std::vector<int32_t>& ids) const {
    // Qwen's hidden state, ClipProj, the transformer's text stream
    check(ids);
    text_ops::Pool pool(threads_);
    const text_ops::avector<float> h = hidden(pool, ids);
    const text_ops::avector<float> c = project(pool, h.data(), ids.size());
    return refine(pool, c.data(), ids.size());
}

}  // namespace open_diffusion::h3

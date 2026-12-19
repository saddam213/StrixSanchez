// LTX-2.5's text path on the CPU, once per prompt: the video context C_v [1024, 4096] and the audio context C_a
// [1024, 2048] the transformer's text attentions read, from the prompt's ids (kernels/utilities/dit-chain/
// export_ltx25_text.py writes the weights and the bundle's "text" entry; the shapes and constants below are that
// entry's).
//
//   The text encoder (transformers 5.27 models/gemma4_unified/modeling_gemma4_unified.py, Gemma4UnifiedModel on
//     text: an LTX fine-tune of Gemma 4 12B, its vision and audio embedders unused). The pipeline runs it on the ids
//     left-padded to 1024 with the padding masked; RoPE depends only on position differences, so only the prompt's n
//     rows are run here, token t at the pipeline's position 1024 - n + t (so the RoPE tables are the pipeline's). The
//     ids' embedding rows (the multimodal placeholder ids embedded as <pad>, as the model does) times 62.0 (sqrt(3840)
//     in bf16, as the bf16 encoder scales them): state 0. Then 48 layers, x += post_attention_norm(attention(
//     input_norm(x))), x += post_feedforward_norm(mlp(pre_feedforward_norm(x))), x *= layer_scalar; the output of
//     layer l is state l + 1, but state 48 is the final norm of layer 47's output (output_hidden_states ties the last
//     state to last_hidden_state). Every norm is x / sqrt(mean(x^2) + 1e-6) * w. The MLP: down(gelu_tanh(gate(x))
//     up(x)), 3840 -> 15360 -> 3840. The attention, by layer_types:
//   - sliding (40 layers; the window, 1024, covers any prompt: plain causal): q_proj -> 16 heads of 256, k_proj and
//     v_proj -> 8 heads of 256 (query head h reads h / 2); q and k RMSNorm per head with weights, v without;
//     rotate-half RoPE on all 128 pairs, theta 1e4.
//   - full (every 6th: 5, 11, .., 47): q_proj -> 16 heads of 512, k_proj -> one head of 512, and the value is that
//     key projection (attention_k_eq_v) normed without weights; q and k RMSNorm with weights; RoPE (proportional) on
//     the first 64 of the 256 pairs, theta 1e6, the other pairs unrotated.
//     Then causal attention with scale 1 (the norms' weights carry it) and o_proj.
//   The connectors (diffusers 0.44 models/condition_embedders/condition_embedder_ltx2.py, LTX2TextConnectors with
//     per-modality projections, as LTX2Pipeline.__call__ calls it): each of the 49 states RMS-normalised per token
//     over its 3840 values (no weight, eps 1e-6), packed [n, 3840 * 49] at column d * 49 + l, times sqrt(dim / 3840)
//     into video_text_proj_in (-> 4096) or audio_text_proj_in (-> 2048), with a bias. The pipeline's padding rows
//     become registers: the prompt's rows first, then row r (n <= r < 1024) = learnable_registers[r % 128]. Then 8
//     blocks over all 1024 rows, no mask: x += attn(RMS(x)), x += ff(RMS(x)) (RMS without weight, eps 1e-6). The
//     attention: to_q, to_k, to_v (biases); q and k RMSNorm across the heads (one norm over the row, weights); split
//     RoPE (rotate-half in each head: row p, pair k of the row turns by (2 p / 4096 - 1) f_k, f_k = 1e4^(k / (pairs -
//     1)) pi / 2, head h owning pairs h head_dim / 2 ..; fp32 tables, as the pipeline applies them); 32 heads (of 128
//     video, 64 audio), scale 1 / sqrt(head_dim); each head's output times 2 sigmoid(to_gate_logits(RMS(x))) (bias);
//     to_out.0 (bias). The feed-forward: gelu_tanh(net.0.proj) into net.2 (4 x dim, biases). Finally RMS (no weight):
//     C_v, C_a.
//
// Its file holds bf16, as the checkpoints do; none of it stays in memory. An encode reads the embedding rows of its
// ids, then streams the rest from the disk in the order it is used, one layer, block or part of a projection (up to
// 0.48 GB) at a time in unbuffered reads (cpu_text.hpp's read_file), the next one read while the current one is
// computed (two buffers, ~1 GB): ~26.6 GB for C_v (Gemma 21.8, the video connector 4.8), 1.6 GB more for C_a. The
// connectors' input (the 49 normalised states, n x 0.36 MB bf16) is kept, so C_a of the last prompt needs only the
// audio connector. Activations are fp32. A Linear's input is rounded to bf16 (as the bf16 pipeline's are) and its
// products are summed in fp32 (cpu_text.hpp's GEMM: AVX-512 BF16 where the CPU has it, else AVX2 / FMA, else plain
// C++). Gemma's RoPE tables are rounded to bf16, as the pipeline's are (cast to the activations' dtype); the
// connectors' are fp32. An encode runs on the machine's hardware threads (set_threads), started for the call and
// joined before it returns, with denormals flushed to zero on them; the calling thread's MXCSR is restored.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "cpu_weights.hpp"
#include "model_files.hpp"

namespace open_diffusion::ltx25 {

namespace text_ops {

// The threads, the GEMM, the row operations, attention and the unbuffered read are cpu_text.hpp's; the index and the
// embedding rows cpu_weights.hpp's.
using namespace cpu_text;

// gelu_tanh(x) = 0.5 x (1 + tanh(u)), u = sqrt(2 / pi) (x + 0.044715 x^3); 0.5 (1 + tanh(u)) is sigmoid(2 u).
inline float gelu(float x) { return x / (1.f + std::exp(-1.5957691216057308f * (x + 0.044715f * x * x * x))); }

#if CPU_TEXT_X86
CPU_TEXT_AVX2 inline void gelu_avx2(float* x, size_t n) {
    const __m256 c = _mm256_set1_ps(-1.5957691216057308f), k = _mm256_set1_ps(0.044715f), one = _mm256_set1_ps(1.f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 u = _mm256_mul_ps(c, _mm256_fmadd_ps(_mm256_mul_ps(k, v), _mm256_mul_ps(v, v), v));
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, exp_avx2(u))));
    }
    for (; i < n; ++i) x[i] = gelu(x[i]);
}
#endif

// x = gelu_tanh(x) for n values.
inline void gelu_row(Isa isa, float* x, size_t n) {
#if CPU_TEXT_X86
    if (isa != Isa::scalar) return gelu_avx2(x, n);
#endif
    for (size_t i = 0; i < n; ++i) x[i] = gelu(x[i]);
}

// y = x / sqrt(mean(x^2) + eps) for one row of n values (y may be x).
inline void rms_plain(const float* x, float* y, size_t n, float eps) {
    const float s = rms_scale(x, n, eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * s;
}

// Ranges of a file read in order, each into one of two buffers while the caller works on the one before: next()
// returns a range's bytes, valid until the call after the next one.
class Stream {
public:
    struct Range {
        uint64_t offset, bytes;
    };

    Stream(std::filesystem::path file, std::vector<Range> ranges, size_t threads)
        : file_(std::move(file)), ranges_(std::move(ranges)), threads_(threads) {
        uint64_t most = 4096;
        for (const Range& r : ranges_) {
            most = std::max(most, r.bytes);
            total_ += r.bytes;
        }
        cap_ = static_cast<size_t>((most + 4095) / 4096 * 4096);
        for (auto& b : buf_) b.reset(static_cast<char*>(::operator new(cap_, std::align_val_t(4096))));
        if (!ranges_.empty()) start(0);
    }

    ~Stream() {
        if (pending_.valid()) pending_.wait();                      // a read in flight writes into a buffer
    }

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    const char* next() {
        if (i_ >= ranges_.size()) throw std::logic_error("ltx25: the text stream has no more ranges");
        const auto t0 = std::chrono::steady_clock::now();
        pending_.get();                                              // the range's read (rethrows its error)
        wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const char* p = buf_[i_ % 2].get();
        if (++i_ < ranges_.size()) start(i_);
        return p;
    }

    uint64_t bytes() const { return total_; }
    double wait_ms() const { return wait_ms_; }

private:
    struct Free {
        void operator()(char* p) const { ::operator delete(p, std::align_val_t(4096)); }
    };

    void start(size_t i) {
        const Range r = ranges_[i];
        char* dst = buf_[i % 2].get();
        pending_ = std::async(std::launch::async, [this, r, dst] { read_file(file_, r.offset, r.bytes, dst, threads_); });
    }

    std::filesystem::path file_;
    std::vector<Range> ranges_;
    size_t threads_ = 8, cap_ = 0, i_ = 0;
    uint64_t total_ = 0;
    double wait_ms_ = 0;
    std::unique_ptr<char, Free> buf_[2];
    std::future<void> pending_;                                      // after buf_: it is waited for first
};

}  // namespace text_ops

class TextEncoder {
public:
    // Reads text["file"]'s index through text (bundle.json's "text" entry); the weights stay on the disk.
    TextEncoder(const ModelFiles& files, const nlohmann::json& text);

    // C_v [rows(), dim()] as bf16 bits, row-major, for a prompt's ids: <bos> and the trimmed prompt's tokens (the
    // entry's template; the tokenizer adds no other special tokens), 0 to max_tokens() of them (none: the registers
    // alone). About 26.6 GB are read from the disk: 6.8 s for 16 tokens, 7.0 s for 256, 7.5 s for 512, 10.3 s for
    // 1024 on a Ryzen AI Max+ 395 whose disk gives 4.3 GB/s (up to ~500 tokens the disk sets the time).
    std::vector<uint16_t> context(const std::vector<int32_t>& ids);

    // C_a [rows(), audio_dim()] the same way. After context() of the same ids only the audio connector runs (1.6 GB,
    // 0.7 to 1 s).
    std::vector<uint16_t> audio_context(const std::vector<int32_t>& ids);

    // Both from one encoder run, the weights streamed once (a null pointer: not wanted): 7.9 s for 256 tokens.
    void contexts(const std::vector<int32_t>& ids, std::vector<uint16_t>* video, std::vector<uint16_t>* audio);

    size_t rows() const { return rows_; }
    size_t dim() const { return video_.dim; }
    size_t audio_dim() const { return audio_.dim; }
    size_t max_tokens() const { return max_tokens_; }
    size_t states() const { return g_.layers + 1; }
    size_t width() const { return g_.dim; }

    // For tests: C_v (audio: C_a) in float32, as context() has it before rounding; on_state(l, state, n) sees the
    // hidden states [n, 3840] of an encoder run, l = 0..48 (with on_state the encoder always runs).
    using StateFn = std::function<void(size_t, const float*, size_t)>;
    std::vector<float> encode(const std::vector<int32_t>& ids, bool audio, const StateFn& on_state = nullptr);

    // Drops the kept connector input of the last prompt.
    void release() {
        xin_ = text_ops::avector<uint16_t>();
        xin_ids_.clear();
        have_xin_ = false;
    }

    // Threads of an encode (default: the machine's), of the disk reads (default 8), and the GEMM's instruction set
    // (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_read_threads(size_t threads) { read_threads_ = std::max<size_t>(1, threads); }
    void set_isa(text_ops::Isa isa);
    text_ops::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

    // The last call's times (ms, the encoder's including its embedding reads) and the bytes it streamed; wait: the
    // time the computation waited for the disk.
    struct Stats {
        double encoder_ms = 0, video_ms = 0, audio_ms = 0, wait_ms = 0;
        uint64_t bytes = 0;
    };
    const Stats& stats() const { return stats_; }

private:
    struct Gemma {
        size_t layers, dim, ffn, vocab, heads, pad_to;
        float eps, embed_scale, attn_scale;
        int32_t pad_id;
        std::vector<int32_t> placeholders;
    };
    // A kind of attention layer
    struct Kind {
        size_t head_dim, kv_heads;
        bool k_eq_v;
        std::vector<float> inv;                                       // the rotated pairs' frequencies
    };
    // A Gemma layer: its range of the text encoder's file and its tensors' offsets in it
    struct Layer {
        bool full;
        uint64_t start, bytes;
        uint64_t in_norm, q, k, v, q_norm, k_norm, o, post_attn, pre_ff, gate, up, down, post_ff, scalar, final_norm;
    };
    struct Block {
        uint64_t start, bytes;
        uint64_t gate_w, gate_b, q_w, q_b, k_w, k_b, v_w, v_b, norm_q, norm_k, o_w, o_b, ff1_w, ff1_b, ff2_w, ff2_b;
    };
    // A connector
    struct Connector {
        size_t dim, heads, head_dim, blocks, ffn, registers;
        float scale;
        uint64_t bias_regs_start, bias_regs_bytes, bias, regs;    // the bias and the registers: one range
        uint64_t proj;                                                // the projection's weight, parts of part_out outputs
        size_t parts, part_out;
        std::vector<Block> block;
        std::vector<float> cs, sn;                                    // RoPE [rows][dim / 2], made at the first use
    };

    void check(const std::vector<int32_t>& ids) const;
    std::vector<text_ops::Stream::Range> ranges(bool encoder, const Connector* video, const Connector* audio,
                                                size_t n) const;
    void run_encoder(text_ops::Pool& pool, text_ops::Stream& st, const std::vector<int32_t>& ids, const StateFn& on_state);
    std::vector<float> run_connector(text_ops::Pool& pool, text_ops::Stream& st, Connector& s, size_t n);
    std::vector<float> run(const std::vector<int32_t>& ids, bool video, bool audio, const StateFn& on_state,
                           std::vector<float>* audio_out);

    Gemma g_{};
    Kind sliding_{}, full_{};
    std::vector<Layer> layers_;
    Connector video_{}, audio_{};
    size_t rows_ = 1024, max_tokens_ = 1024, states_ = 49, source_dim_ = 3840, threads_ = 1, read_threads_ = 8;
    float c_eps_ = 1e-6f, rope_theta_ = 1e4f;
    size_t rope_base_ = 4096;
    text_ops::Isa isa_ = text_ops::Isa::scalar;
    std::filesystem::path file_;
    text_ops::EmbeddingRows embed_;                                    // the table stays in the file
    // The connectors' input of the last encoder run: [n][states * source_dim] bf16, row stride xin_ld_
    text_ops::avector<uint16_t> xin_;
    std::vector<int32_t> xin_ids_;
    bool have_xin_ = false;
    size_t xin_ld_ = 0;
    Stats stats_;
};

inline TextEncoder::TextEncoder(const ModelFiles& files, const nlohmann::json& text) {
    // Shapes and constants
    const nlohmann::json& g = text.at("gemma");
    g_.layers = g.at("layers").get<size_t>();
    g_.dim = g.at("dim").get<size_t>();
    g_.ffn = g.at("ffn").get<size_t>();
    g_.vocab = g.at("vocab").get<size_t>();
    g_.heads = g.at("heads").get<size_t>();
    g_.eps = g.at("eps").get<float>();
    g_.pad_id = g.at("pad_id").get<int32_t>();
    g_.placeholders = g.value("placeholder_ids", std::vector<int32_t>{});
    g_.embed_scale = text.at("embed_scale").get<float>();
    g_.attn_scale = text.at("attn_scale").get<float>();
    g_.pad_to = text.at("pad_to").get<size_t>();
    const auto kind = [](const nlohmann::json& k, bool full) {
        Kind out;
        out.head_dim = k.at("head_dim").get<size_t>();
        out.kv_heads = k.at("kv_heads").get<size_t>();
        out.k_eq_v = full && k.value("k_eq_v", false);
        out.inv = k.at("inv_freq").get<std::vector<float>>();
        return out;
    };
    sliding_ = kind(g.at("sliding"), false);
    full_ = kind(g.at("full"), true);
    const auto types = g.at("layer_types").get<std::vector<std::string>>();
    const nlohmann::json& c = text.at("connectors");
    states_ = c.at("states").get<size_t>();
    source_dim_ = c.at("source_dim").get<size_t>();
    c_eps_ = c.at("eps").get<float>();
    rope_theta_ = c.at("rope_theta").get<float>();
    rope_base_ = c.at("rope_base_seq_len").get<size_t>();
    rows_ = text.at("rows").get<size_t>();
    max_tokens_ = text.at("max_tokens").get<size_t>();
    const auto side = [&](const nlohmann::json& s) {
        Connector out;
        out.dim = s.at("dim").get<size_t>();
        out.heads = s.at("heads").get<size_t>();
        out.head_dim = s.at("head_dim").get<size_t>();
        out.blocks = s.at("blocks").get<size_t>();
        out.ffn = s.at("ffn").get<size_t>();
        out.registers = s.at("registers").get<size_t>();
        out.scale = s.at("scale").get<float>();
        return out;
    };
    video_ = side(c.at("video"));
    audio_ = side(c.at("audio"));
    for (const Kind* k : {&sliding_, &full_})
        if (k->kv_heads == 0 || g_.heads % k->kv_heads || k->head_dim % 2 || k->inv.size() > k->head_dim / 2)
            throw std::runtime_error("ltx25: unknown text entry");
    for (const Connector* s : {&video_, &audio_})
        if (s->heads * s->head_dim != s->dim || s->head_dim % 2 || s->dim % 64 || s->registers == 0 || s->heads % 16)
            throw std::runtime_error("ltx25: unknown text entry");
    if (types.size() != g_.layers || states_ != g_.layers + 1 || source_dim_ != g_.dim || max_tokens_ > rows_ ||
        max_tokens_ > g_.pad_to || rows_ == 0 || text.at("dtype").get<std::string>() != "bf16" || !full_.k_eq_v ||
        full_.kv_heads != 1)
        throw std::runtime_error("ltx25: unknown text entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = text_ops::best_isa();
    // + 32 values (64 bytes) so that consecutive rows do not map to the same cache sets
    xin_ld_ = states_ * source_dim_ + 32;

    // The tensors, checked against their stored shape and layout
    const text_ops::TensorIndex index(text.at("tensors"), "ltx25: text weight ");
    file_ = files.path(text.at("file").get<std::string>());
    uint64_t end = 0;
    std::map<uint64_t, uint64_t> ends;                              // a tensor's offset -> its end, in the file
    const auto at = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        const uint64_t off = index.find(name, shape, layout).at("offset").get<uint64_t>();
        if (off % 4096) throw std::runtime_error("ltx25: text weight " + name + " is not 4096-byte aligned");
        const uint64_t last = checked_add(off, text_ops::bf16_bytes(shape), "ltx25: text weight " + name);
        ends[off] = std::max(ends[off], last);
        end = std::max(end, last);
        return off;
    };
    const auto bytes_of = [&](const std::string& name) {
        const nlohmann::json& t = index.tensors().at(name);
        return checked_add(t.at("offset").get<uint64_t>(), text_ops::bf16_bytes(t.at("shape").get<std::vector<size_t>>()),
                           "ltx25: text weight " + name);
    };
    // A tensor at off lies wholly in the range [start, start + bytes) that is streamed as one (a range's buffer is
    // its own size)
    const auto inside = [&](uint64_t off, uint64_t start, uint64_t bytes) {
        return off >= start && ends.at(off) >= off && in_range(off - start, ends.at(off) - off, bytes);
    };

    // Gemma: the embedding table, the layers (the final norm in the last one's range)
    const size_t D = g_.dim, F = g_.ffn, H = g_.heads;
    embed_ = {file_, at("language_model.embed_tokens.weight", {g_.vocab, D}, "rows"), D, "ltx25"};
    for (size_t l = 0; l < g_.layers; ++l) {
        const std::string p = "language_model.layers." + std::to_string(l) + ".";
        Layer L{};
        L.full = types[l] == "full_attention";
        if (!L.full && types[l] != "sliding_attention") throw std::runtime_error("ltx25: unknown layer type " + types[l]);
        const Kind& k = L.full ? full_ : sliding_;
        const size_t hd = k.head_dim, qd = H * hd, kvd = k.kv_heads * hd;
        L.in_norm = at(p + "input_layernorm.weight", {D}, "plain");
        L.q = at(p + "self_attn.q_proj.weight", {qd, D}, "panel64");
        L.k = at(p + "self_attn.k_proj.weight", {kvd, D}, "panel64");
        L.v = L.full ? 0 : at(p + "self_attn.v_proj.weight", {kvd, D}, "panel64");
        L.q_norm = at(p + "self_attn.q_norm.weight", {hd}, "plain");
        L.k_norm = at(p + "self_attn.k_norm.weight", {hd}, "plain");
        L.o = at(p + "self_attn.o_proj.weight", {D, qd}, "panel64");
        L.post_attn = at(p + "post_attention_layernorm.weight", {D}, "plain");
        L.pre_ff = at(p + "pre_feedforward_layernorm.weight", {D}, "plain");
        L.gate = at(p + "mlp.gate_proj.weight", {F, D}, "panel64");
        L.up = at(p + "mlp.up_proj.weight", {F, D}, "panel64");
        L.down = at(p + "mlp.down_proj.weight", {D, F}, "panel64");
        L.post_ff = at(p + "post_feedforward_layernorm.weight", {D}, "plain");
        L.scalar = at(p + "layer_scalar", {1}, "plain");
        L.final_norm = l + 1 == g_.layers ? at("language_model.norm.weight", {D}, "plain") : 0;
        L.start = L.in_norm;
        const uint64_t layer_end = l + 1 == g_.layers ? bytes_of("language_model.norm.weight") : bytes_of(p + "layer_scalar");
        if (layer_end <= L.start) throw std::runtime_error("ltx25: text weights of layer " + std::to_string(l) + " are not one range");
        L.bytes = layer_end - L.start;
        for (uint64_t off : {L.in_norm, L.q, L.k, L.v, L.q_norm, L.k_norm, L.o, L.post_attn, L.pre_ff, L.gate, L.up, L.down,
                             L.post_ff, L.scalar, L.final_norm})
            if (off && !inside(off, L.start, L.bytes))
                throw std::runtime_error("ltx25: text weights of layer " + std::to_string(l) + " are not one range");
        layers_.push_back(L);
    }

    // The connectors: the projection's bias and the registers (one range), the projection's weight (parts of 16
    // groups of 64 outputs), the blocks (a range each)
    const size_t K = states_ * source_dim_;
    for (auto [s, name] : {std::pair<Connector*, const char*>{&video_, "video"}, {&audio_, "audio"}}) {
        const std::string pre = name;
        const size_t Dc = s->dim, Fc = s->ffn, Hc = s->heads;
        s->bias = at(pre + "_text_proj_in.bias", {Dc}, "plain");
        s->regs = at(pre + "_connector.learnable_registers", {s->registers, Dc}, "plain");
        s->proj = at(pre + "_text_proj_in.weight", {Dc, K}, "panel64");
        s->bias_regs_start = std::min(s->bias, s->regs);
        s->bias_regs_bytes = std::max(bytes_of(pre + "_text_proj_in.bias"), bytes_of(pre + "_connector.learnable_registers")) -
                         s->bias_regs_start;
        s->part_out = std::min<size_t>(Dc, 1024);
        s->parts = (Dc + s->part_out - 1) / s->part_out;
        if (Dc % s->part_out) throw std::runtime_error("ltx25: unknown text entry");
        for (size_t b = 0; b < s->blocks; ++b) {
            const std::string p = pre + "_connector.transformer_blocks." + std::to_string(b) + ".";
            Block B{};
            B.gate_w = at(p + "attn1.to_gate_logits.weight", {Hc, Dc}, "panel64");
            B.gate_b = at(p + "attn1.to_gate_logits.bias", {Hc}, "plain");
            B.q_w = at(p + "attn1.to_q.weight", {Dc, Dc}, "panel64");
            B.q_b = at(p + "attn1.to_q.bias", {Dc}, "plain");
            B.k_w = at(p + "attn1.to_k.weight", {Dc, Dc}, "panel64");
            B.k_b = at(p + "attn1.to_k.bias", {Dc}, "plain");
            B.v_w = at(p + "attn1.to_v.weight", {Dc, Dc}, "panel64");
            B.v_b = at(p + "attn1.to_v.bias", {Dc}, "plain");
            B.norm_q = at(p + "attn1.norm_q.weight", {Dc}, "plain");
            B.norm_k = at(p + "attn1.norm_k.weight", {Dc}, "plain");
            B.o_w = at(p + "attn1.to_out.0.weight", {Dc, Dc}, "panel64");
            B.o_b = at(p + "attn1.to_out.0.bias", {Dc}, "plain");
            B.ff1_w = at(p + "ff.net.0.proj.weight", {Fc, Dc}, "panel64");
            B.ff1_b = at(p + "ff.net.0.proj.bias", {Fc}, "plain");
            B.ff2_w = at(p + "ff.net.2.weight", {Dc, Fc}, "panel64");
            B.ff2_b = at(p + "ff.net.2.bias", {Dc}, "plain");
            B.start = B.gate_w;
            const uint64_t block_end = bytes_of(p + "ff.net.2.bias");
            if (block_end <= B.start) throw std::runtime_error("ltx25: text weights of " + p + " are not one range");
            B.bytes = block_end - B.start;
            for (uint64_t off : {B.gate_w, B.gate_b, B.q_w, B.q_b, B.k_w, B.k_b, B.v_w, B.v_b, B.norm_q, B.norm_k, B.o_w,
                                 B.o_b, B.ff1_w, B.ff1_b, B.ff2_w, B.ff2_b})
                if (!inside(off, B.start, B.bytes))
                    throw std::runtime_error("ltx25: text weights of " + p + " are not one range");
            s->block.push_back(B);
        }
    }
    if (std::filesystem::file_size(file_) < end) throw std::runtime_error("ltx25: " + file_.string() + " is too short");
}

inline void TextEncoder::set_isa(text_ops::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(text_ops::best_isa()))
        throw std::runtime_error(std::string("ltx25: this CPU has no ") + text_ops::isa_name(isa));
    isa_ = isa;
}

inline void TextEncoder::check(const std::vector<int32_t>& ids) const {
    if (ids.size() > max_tokens_) throw std::runtime_error("ltx25: a prompt has 0 to max_tokens ids");
    for (int32_t id : ids)
        if (id < 0 || static_cast<size_t>(id) >= g_.vocab) throw std::runtime_error("ltx25: token id out of range");
}

// The ranges of its file a call reads, in the order it uses them: the encoder's layers (unless its input is kept), then
// each wanted connector (without the projection's weight for an empty prompt).
inline std::vector<text_ops::Stream::Range> TextEncoder::ranges(bool encoder, const Connector* video, const Connector* audio,
                                                                size_t n) const {
    std::vector<text_ops::Stream::Range> r;
    if (encoder && n > 0)
        for (const Layer& L : layers_) r.push_back({L.start, L.bytes});
    for (const Connector* s : {video, audio}) {
        if (!s) continue;
        r.push_back({s->bias_regs_start, s->bias_regs_bytes});
        const uint64_t part = static_cast<uint64_t>(s->part_out) * states_ * source_dim_ * 2;
        if (n > 0)
            for (size_t p = 0; p < s->parts; ++p) r.push_back({s->proj + p * part, part});
        for (const Block& B : s->block) r.push_back({B.start, B.bytes});
    }
    return r;
}

inline void TextEncoder::run_encoder(text_ops::Pool& pool, text_ops::Stream& st, const std::vector<int32_t>& ids,
                                     const StateFn& on_state) {
    using namespace text_ops;
    const size_t T = ids.size(), D = g_.dim, F = g_.ffn, H = g_.heads, S = states_;
    const size_t qd_max = H * std::max(sliding_.head_dim, full_.head_dim);
    const size_t kvd_max = std::max(sliding_.kv_heads * sliding_.head_dim, full_.kv_heads * full_.head_dim);
    // bf16 GEMM input; + 32 values (64 bytes) so that consecutive rows do not map to the same cache sets
    const size_t ldx = std::max({D, F, qd_max}) + 32;
    avector<float> x(T * D), tmp(T * D), q(T * qd_max), k(T * kvd_max), v(T * kvd_max), core(T * qd_max), gate(T * F),
        up(T * F);
    avector<uint16_t> xb(T * ldx);
    xin_.assign(T * xin_ld_, 0);
    have_xin_ = false;

    // Embedding rows, from the file (the placeholder ids embedded as <pad>), times the scale: state 0
    {
        std::vector<int32_t> rows = ids;
        for (int32_t& id : rows)
            if (std::find(g_.placeholders.begin(), g_.placeholders.end(), id) != g_.placeholders.end()) id = g_.pad_id;
        embed_.read(rows, x.data());
        for (size_t i = 0; i < T * D; ++i) x[i] *= g_.embed_scale;
    }

    // A state into the connectors' input: per token RMS over its values, bf16, at column d * S + l
    const auto emit = [&](size_t l, const float* s) {
        pool.run(T, [&](size_t t) {
            const size_t N = D, stride = S;                                 // locals, so that MSVC vectorizes
            const float* row = s + t * N;
            const float r = rms_scale(row, N, c_eps_);
            uint16_t* dst = xin_.data() + t * xin_ld_ + l;
            for (size_t d = 0; d < N; ++d) dst[d * stride] = to_bf16(row[d] * r);
        });
        if (on_state) on_state(l, s, T);
    };
    emit(0, x.data());

    // RoPE at the pipeline's positions pad_to - T + t: pair i turns by position inv[i], cos / sin rounded to bf16
    const auto table = [&](const Kind& kd, std::vector<float>& cs, std::vector<float>& sn) {
        const size_t m = kd.inv.size(), p0 = g_.pad_to - T;
        cs.resize(T * m);
        sn.resize(T * m);
        for (size_t t = 0; t < T; ++t)
            for (size_t i = 0; i < m; ++i) {
                const double a = static_cast<double>(static_cast<float>(p0 + t) * kd.inv[i]);
                cs[t * m + i] = bf16_to_f32(to_bf16(static_cast<float>(std::cos(a))));
                sn[t * m + i] = bf16_to_f32(to_bf16(static_cast<float>(std::sin(a))));
            }
    };
    std::vector<float> s_cs, s_sn, f_cs, f_sn;
    table(sliding_, s_cs, s_sn);
    table(full_, f_cs, f_sn);

    std::vector<float> in_norm(D), q_norm, k_norm, post_attn(D), pre_ff(D), post_ff(D), final_norm(D);
    for (size_t l = 0; l < g_.layers; ++l) {
        const Layer& L = layers_[l];
        const char* base = st.next();
        const auto w = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + (off - L.start)); };
        const auto vec = [&](uint64_t off, std::vector<float>& out, size_t n) {
            out.resize(n);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(w(off)[i]);
        };
        const Kind& kd = L.full ? full_ : sliding_;
        const size_t hd = kd.head_dim, KV = kd.kv_heads, qd = H * hd, kvd = KV * hd, half = hd / 2, rot = kd.inv.size();
        const std::vector<float>& cs = L.full ? f_cs : s_cs;
        const std::vector<float>& sn = L.full ? f_sn : s_sn;
        vec(L.in_norm, in_norm, D);
        vec(L.q_norm, q_norm, hd);
        vec(L.k_norm, k_norm, hd);
        vec(L.post_attn, post_attn, D);
        vec(L.pre_ff, pre_ff, D);
        vec(L.post_ff, post_ff, D);
        const float scalar = bf16_to_f32(*w(L.scalar));
        const Linear Lq{w(L.q), nullptr, qd, D}, Lk{w(L.k), nullptr, kvd, D}, Lo{w(L.o), nullptr, D, qd};
        const Linear Lv{L.full ? nullptr : w(L.v), nullptr, kvd, D};
        const Linear Lg{w(L.gate), nullptr, F, D}, Lu{w(L.up), nullptr, F, D}, Ld{w(L.down), nullptr, D, F};

        // Attention: projections (a full layer's value is its key projection)
        rms_norm_bf16(pool, isa_, x.data(), T, D, in_norm.data(), g_.eps, xb.data(), ldx);
        std::vector<Gemm> qkv = {{xb.data(), ldx, &Lq, q.data(), qd, false}, {xb.data(), ldx, &Lk, k.data(), kvd, false}};
        if (!L.full) qkv.push_back({xb.data(), ldx, &Lv, v.data(), kvd, false});
        gemm(pool, isa_, T, qkv);
        // q / k RMSNorm per head with weights, v without; RoPE on the first rot pairs of q and k
        pool.run(T, [&](size_t t) {
            for (size_t h = 0; h < H; ++h) {
                float* qh = q.data() + t * qd + h * hd;
                rms_row(qh, qh, hd, q_norm.data(), g_.eps);
                rotate(qh, half, 0, rot, cs.data() + t * rot, sn.data() + t * rot);
            }
            for (size_t h = 0; h < KV; ++h) {
                float* kh = k.data() + t * kvd + h * hd;
                float* vh = v.data() + t * kvd + h * hd;
                if (L.full) std::memcpy(vh, kh, hd * 4);
                rms_plain(vh, vh, hd, g_.eps);
                rms_row(kh, kh, hd, k_norm.data(), g_.eps);
                rotate(kh, half, 0, rot, cs.data() + t * rot, sn.data() + t * rot);
            }
        });
        // Causal attention, o_proj, the post-attention norm into the residual
        attention(pool, q.data(), qd, k.data(), kvd, v.data(), kvd, core.data(), qd, T, H, KV, hd, g_.attn_scale, true);
        pool.run(T, [&](size_t t) { bf16_row(isa_, core.data() + t * qd, nullptr, 1.f, xb.data() + t * ldx, qd); });
        gemm(pool, isa_, T, {{xb.data(), ldx, &Lo, tmp.data(), D, false}});
        pool.run(T, [&](size_t t) {
            const size_t N = D;
            float* o = tmp.data() + t * N;
            float* r = x.data() + t * N;
            rms_row(o, o, N, post_attn.data(), g_.eps);
            for (size_t i = 0; i < N; ++i) r[i] += o[i];
        });
        // MLP: gelu_tanh(gate) up into down, the post-feedforward norm into the residual, the layer scalar
        rms_norm_bf16(pool, isa_, x.data(), T, D, pre_ff.data(), g_.eps, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &Lg, gate.data(), F, false}, {xb.data(), ldx, &Lu, up.data(), F, false}});
        pool.run(T, [&](size_t t) {
            gelu_row(isa_, gate.data() + t * F, F);
            bf16_row(isa_, gate.data() + t * F, up.data() + t * F, 1.f, xb.data() + t * ldx, F);
        });
        gemm(pool, isa_, T, {{xb.data(), ldx, &Ld, tmp.data(), D, false}});
        pool.run(T, [&](size_t t) {
            const size_t N = D;
            float* o = tmp.data() + t * N;
            float* r = x.data() + t * N;
            rms_row(o, o, N, post_ff.data(), g_.eps);
            for (size_t i = 0; i < N; ++i) r[i] = (r[i] + o[i]) * scalar;
        });
        // The state: layer l's output, the last layer's after the final norm
        if (l + 1 < g_.layers) {
            emit(l + 1, x.data());
        } else {
            vec(L.final_norm, final_norm, D);
            pool.run(T, [&](size_t t) { rms_row(x.data() + t * D, tmp.data() + t * D, D, final_norm.data(), g_.eps); });
            emit(l + 1, tmp.data());
        }
    }
    xin_ids_ = ids;
    have_xin_ = true;
}

inline std::vector<float> TextEncoder::run_connector(text_ops::Pool& pool, text_ops::Stream& st, Connector& s,
                                                     size_t n) {
    using namespace text_ops;
    const size_t R = rows_, D = s.dim, H = s.heads, hd = s.head_dim, half = hd / 2, Fc = s.ffn, P = D / 2;
    const size_t ldx = std::max(D, Fc) + 32;
    avector<float> X(R * D);

    // The projection's bias and the registers
    std::vector<float> bias(D), regs(s.registers * D);
    {
        const char* base = st.next();
        const uint16_t* b = reinterpret_cast<const uint16_t*>(base + (s.bias - s.bias_regs_start));
        const uint16_t* g = reinterpret_cast<const uint16_t*>(base + (s.regs - s.bias_regs_start));
        for (size_t i = 0; i < D; ++i) bias[i] = bf16_to_f32(b[i]);
        for (size_t i = 0; i < regs.size(); ++i) regs[i] = bf16_to_f32(g[i]);
    }
    // The prompt's rows: the projection of the normalised states (scale, bias), a part of its outputs at a time
    if (n > 0) {
        if (!have_xin_ || xin_ids_.size() != n) throw std::logic_error("ltx25: the connectors have no input");
        for (size_t p = 0; p < s.parts; ++p) {
            const Linear L{reinterpret_cast<const uint16_t*>(st.next()), nullptr, s.part_out, states_ * source_dim_};
            gemm(pool, isa_, n, {{xin_.data(), xin_ld_, &L, X.data() + p * s.part_out, D, false}});
        }
    }
    // Rows n.. the registers
    pool.run(R, [&](size_t r) {
        const size_t N = D;
        float* row = X.data() + r * N;
        if (r < n) {
            const float scale = s.scale;
            for (size_t i = 0; i < N; ++i) row[i] = row[i] * scale + bias[i];
        } else {
            std::memcpy(row, regs.data() + (r % s.registers) * N, N * 4);
        }
    });

    // RoPE: row p, pair i of the row turns by (2 p / base - 1) f_i, f_i = theta^(i / (P - 1)) pi / 2 (fp64, then fp32;
    // the angle an fp32 product as the pipeline's), cos / sin fp32
    if (s.cs.size() != R * P) {
        std::vector<float> f(P);
        for (size_t i = 0; i < P; ++i)
            f[i] = static_cast<float>(std::pow(static_cast<double>(rope_theta_), static_cast<double>(i) / static_cast<double>(P - 1)) *
                                      3.14159265358979323846 / 2.0);
        s.cs.resize(R * P);
        s.sn.resize(R * P);
        pool.run(R, [&](size_t p) {
            const float g = static_cast<float>(p) / static_cast<float>(rope_base_) * 2.f - 1.f;
            for (size_t i = 0; i < P; ++i) {
                const float a = g * f[i];
                s.cs[p * P + i] = static_cast<float>(std::cos(static_cast<double>(a)));
                s.sn[p * P + i] = static_cast<float>(std::sin(static_cast<double>(a)));
            }
        });
    }

    avector<float> q(R * D), k(R * D), v(R * D), core(R * D), gate(R * H), hid(R * Fc);
    avector<uint16_t> xb(R * ldx);
    std::vector<float> gb, qb, kb, vb, nq, nk, ob, b1, b2;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    for (const Block& B : s.block) {
        const char* base = st.next();
        const auto w = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + (off - B.start)); };
        const auto vec = [&](uint64_t off, std::vector<float>& out, size_t len) {
            out.resize(len);
            for (size_t i = 0; i < len; ++i) out[i] = bf16_to_f32(w(off)[i]);
            return out.data();
        };
        const Linear Lg{w(B.gate_w), vec(B.gate_b, gb, H), H, D}, Lq{w(B.q_w), vec(B.q_b, qb, D), D, D};
        const Linear Lk{w(B.k_w), vec(B.k_b, kb, D), D, D}, Lv{w(B.v_w), vec(B.v_b, vb, D), D, D};
        const Linear Lo{w(B.o_w), vec(B.o_b, ob, D), D, D};
        const Linear L1{w(B.ff1_w), vec(B.ff1_b, b1, Fc), Fc, D}, L2{w(B.ff2_w), vec(B.ff2_b, b2, D), D, Fc};
        vec(B.norm_q, nq, D);
        vec(B.norm_k, nk, D);

        // Attention: the gate logits, q, k, v of RMS(x); q / k RMSNorm across the heads, RoPE in each head
        pool.run(R, [&](size_t r) { bf16_row(isa_, X.data() + r * D, nullptr, rms_scale(X.data() + r * D, D, c_eps_), xb.data() + r * ldx, D); });
        gemm(pool, isa_, R, {{xb.data(), ldx, &Lg, gate.data(), H, false}, {xb.data(), ldx, &Lq, q.data(), D, false},
                             {xb.data(), ldx, &Lk, k.data(), D, false}, {xb.data(), ldx, &Lv, v.data(), D, false}});
        pool.run(R, [&](size_t r) {
            float* qr = q.data() + r * D;
            float* kr = k.data() + r * D;
            rms_row(qr, qr, D, nq.data(), c_eps_);
            rms_row(kr, kr, D, nk.data(), c_eps_);
            for (size_t h = 0; h < H; ++h) {
                const float* c = s.cs.data() + r * P + h * half;
                const float* sn = s.sn.data() + r * P + h * half;
                rotate(qr + h * hd, half, 0, half, c, sn);
                rotate(kr + h * hd, half, 0, half, c, sn);
            }
        });
        // All rows, each head's output times 2 sigmoid(its gate logit), to_out.0 into the residual
        attention(pool, q.data(), D, k.data(), D, v.data(), D, core.data(), D, R, H, H, hd, scale, false);
        pool.run(R, [&](size_t r) {
            for (size_t h = 0; h < H; ++h)
                bf16_row(isa_, core.data() + r * D + h * hd, nullptr, 2.f * sigmoid(gate[r * H + h]),
                         xb.data() + r * ldx + h * hd, hd);
        });
        gemm(pool, isa_, R, {{xb.data(), ldx, &Lo, X.data(), D, true}});
        // Feed-forward: gelu_tanh(net.0.proj) into net.2, into the residual
        pool.run(R, [&](size_t r) { bf16_row(isa_, X.data() + r * D, nullptr, rms_scale(X.data() + r * D, D, c_eps_), xb.data() + r * ldx, D); });
        gemm(pool, isa_, R, {{xb.data(), ldx, &L1, hid.data(), Fc, false}});
        pool.run(R, [&](size_t r) {
            gelu_row(isa_, hid.data() + r * Fc, Fc);
            bf16_row(isa_, hid.data() + r * Fc, nullptr, 1.f, xb.data() + r * ldx, Fc);
        });
        gemm(pool, isa_, R, {{xb.data(), ldx, &L2, X.data(), D, true}});
    }
    // The final RMS
    std::vector<float> out(R * D);
    pool.run(R, [&](size_t r) { rms_plain(X.data() + r * D, out.data() + r * D, D, c_eps_); });
    return out;
}

// One call: the encoder (unless its connector input for these ids is kept, or on_state wants its states), then the
// wanted connectors, all of their weights in one stream. Returns C_v (or C_a when only audio is wanted); with both,
// C_a goes to audio_out.
inline std::vector<float> TextEncoder::run(const std::vector<int32_t>& ids, bool video, bool audio,
                                           const StateFn& on_state, std::vector<float>* audio_out) {
    using clk = std::chrono::steady_clock;
    const auto ms = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    check(ids);
    const size_t n = ids.size();
    const bool encoder = on_state || !have_xin_ || xin_ids_ != ids;
    stats_ = Stats{};
    if (encoder) release();
    text_ops::Pool pool(threads_);
    text_ops::Stream st(file_, ranges(encoder, video ? &video_ : nullptr, audio ? &audio_ : nullptr, n), read_threads_);
    stats_.bytes = st.bytes();
    auto t0 = clk::now();
    if (encoder && n > 0) run_encoder(pool, st, ids, on_state);
    if (encoder) {
        xin_ids_ = ids;
        have_xin_ = true;
    }
    stats_.encoder_ms = ms(t0);
    std::vector<float> out;
    if (video) {
        t0 = clk::now();
        out = run_connector(pool, st, video_, n);
        stats_.video_ms = ms(t0);
    }
    if (audio) {
        t0 = clk::now();
        std::vector<float> a = run_connector(pool, st, audio_, n);
        stats_.audio_ms = ms(t0);
        if (video && audio_out) *audio_out = std::move(a);
        else if (!video) out = std::move(a);
    }
    stats_.wait_ms = st.wait_ms();
    return out;
}

inline std::vector<float> TextEncoder::encode(const std::vector<int32_t>& ids, bool audio, const StateFn& on_state) {
    return run(ids, !audio, audio, on_state, nullptr);
}

inline void TextEncoder::contexts(const std::vector<int32_t>& ids, std::vector<uint16_t>* video,
                                  std::vector<uint16_t>* audio) {
    if (!video && !audio) return;
    std::vector<float> a;
    const std::vector<float> c = run(ids, video != nullptr, audio != nullptr, nullptr, &a);
    const auto round = [](const std::vector<float>& f, std::vector<uint16_t>& out) {
        out.resize(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = text_ops::to_bf16(f[i]);
    };
    if (video) round(c, *video);
    if (audio) round(video ? a : c, *audio);
}

inline std::vector<uint16_t> TextEncoder::context(const std::vector<int32_t>& ids) {
    std::vector<uint16_t> out;
    contexts(ids, &out, nullptr);
    return out;
}

inline std::vector<uint16_t> TextEncoder::audio_context(const std::vector<int32_t>& ids) {
    std::vector<uint16_t> out;
    contexts(ids, nullptr, &out);
    return out;
}

}  // namespace open_diffusion::ltx25

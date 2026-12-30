// A causal language model's token step on the NPU: one dispatch of a decoding-layer program per decoder layer (the
// hidden row in, the next out, the row's key and value appended to the cache in the NPU's memory, the weights
// streamed from memory), and one for the head where the program runs it. The programs are FastFlowLM's decoding
// layers (flm-dev-kit/FLM_Xclbin/generic_decoding_layer, one build per shape); this file drives them for any model
// of a program's shape and knows no model.
//
//   Program     a built program and what the host has to know of it: the shape it was compiled for, the addresses of
//               its run-time parameters, the format of each matrix's weight blocks
//   Shape       the model's: layers, the RoPE angles, whether its layers have q / k norms, how its keys differ from
//               the program's
//   Source      where the weights come from, block by block (32 outputs x 256 inputs) in the program's format;
//               weights_source() reads a cpu_decoder's weights: its 8-bit Linears as they are (GGUF's Q8_0 values, a
//               transposition), its bf16 ones quantized per row and 32 inputs, and folds into them what the program
//               computes its own way (RoPE over pairs, an attention or residual factor, fewer K/V heads)
//   Cache       the keys and values of one sequence of tokens in the NPU's memory; several live at once, each grows
//               when it is full. Its state is kept per slot, a layer's by default.
//   Model       the weights in the NPU's buffers and step(): a token's layers as one runlist (the host sleeps in
//               xrt::runlist::wait), then the head's run or none
//   attach()    hooks a Model into a cpu_decoder::Decoder (Decoder::step): the decoder's one-row steps then run
//               here, its prompt rows stay on the CPU and are copied into the NPU's cache before the first step,
//               and what this path cannot run (rows past a window, bidirectional rows, other layer kinds) the CPU runs
//
// Numerics: the hidden row crosses a layer boundary in bf16, the weights are the program's blocks (8-bit: q times a
// bf16 scale per row and 32 inputs), the attention's exponentials come from a table, and the program's bf16 matrix
// multiplies (q.k, the weights times v) run as block floating point: eight values of a sum share the exponent of the
// largest and keep what is left of 8 bits, truncated (AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 in the kernels' build,
// FastFlowLM's flm-dev-kit documents it as its engines' error floor). The logits are not the CPU path's to the bit:
// on Qwen3 1.7B they are about 0.2 off the float model's where the CPU path is 0.03 off, and the next token is the
// float model's in 95 to 97 % of the rows of a forced text where the CPU path has 99 % (a transcript's words: the same).
//
// The NPU lock (npu_lock.hpp) is held per token step and per copy of rows, not by the caller for its request, and
// while a cache's buffers and runs are made or freed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cpu_decoder.hpp"
#include "device_runtime.hpp"

namespace open_diffusion::npu_lm {

// A weight block: 32 outputs x 256 inputs, column by column. q8_0: a bf16 scale per row and 32 inputs (256), then the
// int8 values: 8704 bytes. q4_1: scales, minima (bf16, 256 each), then 4-bit values: 5120 bytes.
enum class Format : uint8_t { q8_0 = 0, q4_1 = 1 };
inline size_t block_bytes(Format f) { return f == Format::q8_0 ? 8704 : 5120; }

// The matrices of a layer in the order the program reads them, and the head.
enum Matrix { kK = 0, kV, kQ, kO, kUp, kGate, kDown, kHead, kMatrices };

struct Program {
    std::string name;                             // for messages
    std::vector<char> xclbin;
    // the shape it was compiled for
    size_t dim = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0;
    size_t vocab = 0;                             // its head's outputs (0: it is never asked for a head)
    bool qk_norm = false;                         // its layers norm q and k per head
    bool qkv_bias = false;                        // its layers add a bias to q, k and v (the Sweep unit's HAS_QKV_BIAS)
    float eps = 1e-6f;                            // its RMS norms' epsilon
    // the addresses of its run-time parameters (the build's rtp_addresses.txt)
    uint32_t rtp_rms = 0, rtp_proj = 0, rtp_qk = 0, rtp_kv = 0;
    // the format of each matrix's blocks
    Format format[kMatrices] = {};
    // bytes of one weight transfer unit: 0, a block of the matrix's format; else the mixed build's unit (two q4_1
    // blocks side by side, or one q8_0 block and zeros)
    size_t unit = 0;
};

// The model as the program runs it.
struct Shape {
    size_t layers = 0, dim = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0, vocab = 0;
    std::vector<float> rope_inv;                  // the angle a position per pair [head_dim / 2]
    float rope_mscale = 1.f;                      // the factor of every cos and sin
    float eps = 1e-6f;
    bool qk_norm = false;
    // q, k and v have a bias (Qwen2's layer). The program adds the q and v biases itself. The k bias is not in the
    // keys of the NPU's memory: they are RoPE(k + bk) - bk, FastFlowLM's rule for this program, since bk is the same in
    // every score of a query (softmax does not see it) and large beside the keys' own values, which the program's
    // scores could then not resolve. The program adds RoPE_pos(bk) - bk, which the host writes per token, after its
    // rotation of k; load, fetch and read_row convert between the host's keys and these.
    bool qkv_bias = false;
    // How the host's keys and values (a cpu_decoder::KvCache's) become the program's, for the rows copied between them:
    bool rope_pairs = false;                      // the host rotates adjacent pairs, the program halves: a head's key
                                                  // here is the host's even elements, then its odd ones
    size_t kv_repeat = 1;                         // a K/V head of the host is this many of the program's
    // The q and k norms' weights are evened out, a power of two per rotated pair of elements: the k weights divided by
    // it, the q weights multiplied. q.k is the same to the bit in exact arithmetic; the program's score sum reads eight
    // elements at a time at the exponent of the largest of them, so a key element of 250 beside ones of 1 (a k weight
    // of 68 with a q weight of 0.003: every Qwen3 has such pairs) costs the others their bits. The keys in the NPU's
    // memory are the host's divided by the same powers; load, fetch and read_row convert.
    bool balance = true;
};

class Source {
public:
    virtual ~Source() = default;
    // Block (R, C) of matrix m of a layer (the head: layer 0) in `format`: outputs 32 R .. 32 R + 31, inputs 256 C ..
    // 256 C + 255; block_bytes(format) bytes at dst. Outputs past the matrix's are zero.
    virtual void block(size_t layer, Matrix m, Format format, size_t R, size_t C, uint8_t* dst) const = 0;
    // A norm's weights in bf16: the layer's input and post-attention norms [dim], its q and k norms [head_dim], the
    // final norm [dim] (layer 0).
    enum Norm { kIn = 0, kPost, kQNorm, kKNorm, kFinal };
    virtual void norm(size_t layer, Norm n, uint16_t* dst) const = 0;
    // The bias of a layer's q, k or v in fp32, in the program's order of heads and elements (kQ: [heads * head_dim];
    // kK, kV: [kv_heads * head_dim]); false when the layers have none.
    virtual bool bias(size_t layer, Matrix m, float* dst) const {
        (void)layer, (void)m, (void)dst;
        return false;
    }
};

// A decoder's shape for a program (its layers and angles, the program's heads), and its weights (Qwen3's layer:
// load_qwen3, load_qwen2) as a source of q8_0 blocks for it. What the program computes its own way is folded into the
// matrices: RoPE over adjacent pairs is a reordering of the rows of every head of Wq and Wk (the program rotates
// halves; q.k is unchanged), an attention factor other than 1 / sqrt(head_dim) is a factor of Wq (no q / k norms
// then), a residual factor one of Wo and Wdown, and a model with fewer K/V heads than the program has each repeated.
Shape shape_of(const cpu_decoder::Decoder& dec, const Program& program);
std::unique_ptr<Source> weights_source(const cpu_decoder::Weights& w, const Shape& shape);

// One q8_0 block (32 outputs x 256 inputs, the inputs of column block C) of a cpu_decoder Linear: output r of the
// block is the Linear's row src[r] (SIZE_MAX: zeros), the values times `factor`. An 8-bit Linear's values are copied,
// a bf16 one's quantized per row and 32 inputs.
void linear_block(const cpu_decoder::DLinear& L, const size_t* src, float factor, size_t C, uint8_t* dst);

// Times of a model's parts, ms, summed over its steps.
struct Times {
    double prepare = 0;                           // the sequences and runs of a step
    double layers = 0;                            // the layers' runlist
    double head = 0;                              // the head's run
    double rows = 0;                              // rows copied to and from the NPU's memory
    size_t steps = 0;
};
// The steps between two readings of a model's times, for a timing log: their count, the parts in ms a step and the
// time of the rows copied.
std::string describe(const Times& now, const Times& before);

class Model {
public:
    // The program's context on the device and the weights in its buffers; head: the head runs on the NPU (the
    // program then has it and the source gives kHead). Throws naming what failed.
    Model(const Program& program, const Shape& shape, const Source& source, const flm_rt::device* device,
          cpu_text::Pool& pool, bool head);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Shape& shape() const;
    bool has_head() const;
    size_t bytes() const;                         // of its buffers in the NPU's memory, without the caches
    const std::string& name() const;              // the program's
    std::string label;                            // whose model this is, for messages (attach_set's `what`)
    size_t head_groups = 1;                       // vocabularies side by side in the decoder's head (the check compares each)
    Times times;

    // The keys and values of one sequence in the NPU's memory, with room for `rows` rows at least, a state per slot
    // (0: a slot per layer). A cache that is let go is kept for the next one asked for.
    class Cache;
    std::shared_ptr<Cache> make_cache(size_t rows, size_t slots = 0);
    size_t rows(const Cache& c) const;
    // The cache keeps its first n rows only.
    void truncate(Cache& c, size_t n);
    // Rows [from, to) of every layer from the host's (k[l], v[l]: [host K/V heads][cap][head_dim] bf16); from is at
    // most the cache's rows, which become `to`.
    void load(Cache& c, const std::vector<cpu_text::avector<uint16_t>>& k, const std::vector<cpu_text::avector<uint16_t>>& v,
              size_t cap, size_t from, size_t to);
    // Rows [from, to) of every layer into the host's.
    void fetch(Cache& c, std::vector<cpu_text::avector<uint16_t>>& k, std::vector<cpu_text::avector<uint16_t>>& v, size_t cap,
               size_t from, size_t to);

    // One token: x [dim] (the row's embedding) at the cache's end, which grows by the row. logits [vocab]: the head's,
    // on the NPU (null: no head run). x_out [dim]: the hidden row after the last layer (null: not read back).
    void step(Cache& c, const float* x, float* logits, float* x_out);
    // Layers [first, first + count) only, for a row at the cache's end, in bf16 as the NPU has it (a test of a layer;
    // the cache's other layers do not get the row, so it is not a step).
    void run_layers(Cache& c, const uint16_t* x, uint16_t* y, size_t first, size_t count);
    // The head alone on a hidden row in bf16, as the last layer leaves it (the head's run norms it): logits [vocab].
    // For an engine that asks its decoder for no logits and reads the head of some rows only.
    void run_head(const uint16_t* x, float* logits);
    // A step on a cache of its own, thrown away: a model's first step makes what the later ones find (the program on the
    // array, a cache's buffers), and speech that is heard while it is made would wait for that. A program that cannot
    // run throws here, at load, and not in a request.
    void warm();
    // Row `row` of a layer as the NPU's cache holds it: k and v [kv_heads * head_dim] bf16 (the keys of a model with
    // biases without the k bias, as they are there).
    void read_row(Cache& c, size_t layer, size_t row, uint16_t* k, uint16_t* v);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// Why `model` cannot run the token steps of a decoder with these dims ("": it can).
std::string refusal(const Model& model, const cpu_decoder::Dims& d);

// dec's one-row steps on `model` from now on (Decoder::step, which forward() asks for a step of one row and
// forward_rows() for each of its rows: every sequence has a cache of its own in the NPU's memory). The decoder must be
// the one whose weights the model holds. Steps past a decoder's window or of a cache with dropped rows stay on the CPU,
// and so do a sequence's first 16 rows and all steps after one that failed. The logits are the NPU's where the model has
// the head,
// else the decoder's head on the CPU; a step asked for none returns the hidden row.
//
// STRIXFLOW_NPU_LM_CHECK=1 (a test): every step runs on both, the CPU's is the result, and when the decoder goes a
// line on stderr says how the NPU's rows and first tokens compared, step by step on the CPU path's sequence.
void attach(cpu_decoder::Decoder& dec, std::shared_ptr<Model> model);
// The same with the model made here from the decoder's weights.
std::shared_ptr<Model> attach(cpu_decoder::Decoder& dec, const Program& program, const flm_rt::device* device, cpu_text::Pool& pool,
                              bool head);

// False when STRIXFLOW_NPU_LM=0 turns the token steps on the NPU off (a test's switch).
bool enabled();
// True with STRIXFLOW_NPU_LM_CHECK=1 (see attach): an engine that runs a head of its own on the NPU leaves it on the CPU
// then, so that the sequence stays the CPU path's.
bool checking();

}  // namespace open_diffusion::npu_lm

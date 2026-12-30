// A Qwen3.5 language model's token step on the NPU: FastFlowLM's Qwen3.5 decoding program (flm-dev-kit/FLM_Xclbin/
// Qwen3_5/qwen3_5_decoding, built with 8-bit weights), whose layers come in periods of four: three Gated DeltaNet
// layers and one gated attention layer. The program sequences a period itself: the hidden row goes in before the
// first layer and comes back after the fourth, so the smallest thing that runs here is a period.
//
//   Layer    a layer's weights as an engine holds them (cpu_decoder Linears with GGUF's Q8_0 values, the norms as
//            they multiply)
//   State    the states of a sequence of tokens in the NPU's memory, per layer run ("slot"): an attention layer's
//            keys and values (bf16 rows), a DeltaNet layer's recurrent state (float32) and its convolution's last rows
//   Model    the weights in the NPU's buffers and run(): whole periods of one row as one runlist
//
// A model that visits a layer more than once a token gives each visit a slot of its own. What is not a layer (an
// embedding, what a model does between two periods, the head) stays with the engine.
//
// Numerics: as npu_lm.hpp's, and the DeltaNet's decay gate must be a float32 one. FastFlowLM's own builds of this unit
// make it from bf16 tables (ab_proj.cc: a softplus that is 0 below -7.75, its exponent floored to a multiple of 1/256),
// so a gate decays at 0.9926 a token or not at all where a model's own decay is between the two, and a state a model
// keeps for thousands of tokens is gone after a few hundred: ACE Music's long songs faded. Our build computes the gate in
// fp32 (README "Token steps on the NPU"); a program for this class has to be one of those.
//
// The NPU lock (npu_lock.hpp) is held per call, and while a sequence's states are freed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cpu_decoder.hpp"
#include "device_runtime.hpp"

namespace open_diffusion::npu_q35 {

// The shape the program was built for (models/sf_q35_d2048.h).
struct Dims {
    size_t D = 2048, F = 6144;                    // width, FFN
    size_t H = 8, KV = 2, HD = 256;               // attention: heads, K/V heads, head size
    size_t KH = 16, KD = 128, VH = 16, VD = 128;  // DeltaNet: key and value heads and their sizes
    size_t conv = 4, rot = 64, period = 4;        // the DeltaNet's convolution, the rotated dims of a head, layers a period
    float eps = 1e-6f;
    size_t channels() const { return 2 * KH * KD + VH * VD; }
    bool full(size_t layer) const { return (layer + 1) % period == 0; }
};

struct Program {
    std::string name;                             // for messages
    std::vector<char> xclbin;
    uint32_t rtp_qk = 0, rtp_kv = 0;              // where the attention cores read the context length
};

// A layer's weights. The pointers must stay valid while the Model is made, not after.
struct Layer {
    bool full = false;
    const std::vector<float>* in_norm = nullptr;      // [D], as it multiplies (1 + w)
    const std::vector<float>* post_norm = nullptr;
    const cpu_decoder::DLinear* gate_up = nullptr;    // gate's F rows, then up's
    const cpu_decoder::DLinear* down = nullptr;
    // attention
    const cpu_decoder::DLinear* qkv = nullptr;        // per head q | gate (2 HD rows), then k, then v
    const cpu_decoder::DLinear* o = nullptr;
    const std::vector<float>* q_norm = nullptr;       // [HD]
    const std::vector<float>* k_norm = nullptr;
    // DeltaNet
    const cpu_decoder::DLinear* qkvz = nullptr;       // q | k | v (channels), then z
    const cpu_decoder::DLinear* ab = nullptr;         // a's VH rows, then b's
    const cpu_decoder::DLinear* out = nullptr;
    const std::vector<float>* conv = nullptr;         // [channels][conv]
    const std::vector<float>* dt_bias = nullptr;      // [VH]
    const std::vector<float>* a_exp = nullptr;        // exp(A_log) [VH]
    const std::vector<float>* norm = nullptr;         // [VD]
};

class Model {
public:
    class State;

    // rope_inv: the angle a position per rotated pair [rot / 2]. Throws what the program or the device refuses.
    Model(const Program& program, const Dims& dims, const std::vector<Layer>& layers, std::vector<float> rope_inv,
          const flm_rt::device* device, cpu_text::Pool& pool);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Dims& dims() const;
    const std::string& name() const;
    size_t bytes() const;                         // the weights in the NPU's buffers

    // The states of one sequence: slot i runs layer layer_of[i] (whole periods in order), all zero, with room for
    // `rows` rows in the attention slots (they grow).
    std::shared_ptr<State> make_state(const std::vector<uint32_t>& layer_of, size_t rows);

    // Slots [first, first + count) (whole periods) for the row at position `pos`, which the attention slots' caches
    // must hold `pos` rows for: x [D] in, the row after the last slot out.
    void run(State& state, size_t first, size_t count, size_t pos, const float* x, float* y);

    // An attention slot's rows [0, rows) from the host's keys and values ([row][KV HD] each, k as it is attended)
    void put_full(State& state, size_t slot, const float* k, const float* v, size_t rows);
    // A DeltaNet slot's state from the host's: S [VH][VD][KD] (S[h][j][i] at j KD + i), tail [conv - 1][channels]
    // (oldest row first); null: zeros
    void put_delta(State& state, size_t slot, const float* S, const float* tail);
    // The same, back: rows [row0, row0 + rows) of an attention slot, a DeltaNet slot's state
    void get_full(State& state, size_t slot, size_t row0, size_t rows, float* k, float* v);
    void get_delta(State& state, size_t slot, float* S, float* tail);

    std::string label;                            // the model's name in a log line

    // What the calls took, in ms (run: the runlists; prepare: the sequences and the rows in and out)
    struct Times {
        double run = 0, prepare = 0;
        size_t runs = 0;
    };
    Times times() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace open_diffusion::npu_q35

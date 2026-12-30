// A causal language model's token step on the NPU (npu_lm.hpp).
//
// The instruction sequences (namespace sequence below) are ported from FastFlowLM's engine of this program,
// flm-dev-kit/FLM_DLL/detail/qwen3_asr_npu/qwen3_asr_npu_sequence.cpp:
//
//     Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
//
// What we changed: the shape, the addresses of the run-time parameters and every matrix's place and row size are
// those of the program and the model given, not constants keyed on Qwen3's sizes, the cache's capacity is an
// argument of each sequence, and a sequence goes to the program's kernel as its instruction buffer (rewritten for
// each length) where FastFlowLM assembles a new program file for each length.
#include "npu_lm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_ext.h"
#include "xrt/experimental/xrt_kernel.h"
#include "xrt/experimental/xrt_xclbin.h"

#include "npu_utils/npu_instr_utils.hpp"

#include "npu_lock.hpp"

namespace open_diffusion::npu_lm {

namespace {

using cpu_text::bf16_to_f32;
using cpu_text::to_bf16;
using clock_type = std::chrono::steady_clock;

double ms_since(clock_type::time_point t) { return std::chrono::duration<double, std::milli>(clock_type::now() - t).count(); }

constexpr size_t kRows = 32, kCols = 256, kGroup = 32;      // a weight block and its scale groups
constexpr size_t kChunk = 16;                               // the attention reads the cache in chunks of rows
constexpr size_t kSlice = 512;                              // up and gate alternate in slices of outputs
constexpr size_t kMinRows = 256;                            // a cache's smallest capacity
constexpr size_t kHostRows = 16;                            // a sequence's first rows are the host's (see attach)
constexpr size_t kBoAlign = size_t(1) << 20;                // FastFlowLM allocates its buffers in whole megabytes
constexpr auto kTimeout = std::chrono::milliseconds(30000);

size_t round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }

// ---------------------------------------------------------------------------------------------------- sequences

namespace sequence {

// The program's tiles: the shim tiles of the hidden row, the cache and the weights, the cores of the run-time
// parameters.
constexpr npu_tiles kXyr = IT2;
constexpr npu_tiles kAttn[2] = {IT3, IT4};
constexpr npu_tiles kMvm[4] = {IT0, IT1, IT6, IT7};
constexpr npu_tiles kAttnQk[4] = {CT03, CT23, CT04, CT24};
constexpr npu_tiles kAttnKv[4] = {CT13, CT33, CT14, CT34};
constexpr npu_tiles kProj[16] = {CT00, CT10, CT20, CT30, CT01, CT11, CT21, CT31, CT06, CT16, CT26, CT36, CT07, CT17, CT27, CT37};
constexpr npu_tiles kRms = CT02;

// A layer run's arguments, and the head run's
constexpr int kArgXy = 0, kArgProj = 1, kArgRms = 2, kArgRope = 3, kArgKv = 4;
constexpr int kArgLogits = 0, kArgHeadW = 1, kArgHeadX = 2, kArgHeadRms = 3;

// A matrix in its buffer, in bf16 elements as the transfers count: where it starts and one band of 32 outputs.
struct Band {
    uint32_t offset = 0, row = 0;
};

struct Layout {
    uint32_t D = 0, DH = 0, DQ = 0, DK = 0, I = 0, vocab_padded = 0;
    bool qk_norm = false;
    bool bias = false;                            // q, k and v have a bias (the Sweep unit's HAS_QKV_BIAS)
    bool one_kvq = true;                          // K, V and Q as one transfer (FastFlowLM's unmixed builds)
    uint32_t rtp_rms = 0, rtp_proj = 0, rtp_qk = 0, rtp_kv = 0;
    Band k, v, q, o, upgate, down, head;
};

// The four stripes of a cache of `cap` rows, in bf16 elements: K heads of the first half, K of the second, V, V.
struct Stripes {
    uint32_t k0 = 0, k1 = 0, v0 = 0, v1 = 0, stride = 0;
    Stripes(uint32_t cap, uint32_t DK) : k1(cap * DK / 2), v0(cap * DK), v1(cap * DK / 2 * 3), stride(DK / 2) {}
};

void send_x(npu_sequence& seq, const Layout& l) {
    seq.npu_dma_memcpy_nd(2, kArgXy, MM2S, kXyr, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, l.D}, {0, 0, 0, 1}, 0, 0, false,
                          aggressive_cache);
}

void send_rms_weights(npu_sequence& seq, const Layout& l) {
    seq.npu_dma_memcpy_nd(2, kArgRms, MM2S, kXyr, bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.D * 2}, {0, 0, 0, 1}, 0, 0, false,
                          aggressive_cache);
}

// cos | sin of the row's position, then the q and k norms where the layers have them, or, where they have biases, the
// position's k shift and the q and v biases (FastFlowLM's sweep_next_edit_npu_sequence.cpp: rope_buffer_len)
void send_rope_rms_weights(npu_sequence& seq, const Layout& l) {
    const uint32_t n = l.bias ? l.DH + l.DK + l.DQ + l.DK : l.qk_norm ? l.DH * 3 : l.DH;
    seq.npu_dma_memcpy_nd(2, kArgRope, MM2S, kXyr, bd_2, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, n}, {0, 0, 0, 1}, 1, 0, false,
                          aggressive_cache);
}

// A matrix of Dout outputs to the projection cores: 16 bands of 32 outputs a round, two pairs of bands a shim tile
void move_weights(npu_sequence& seq, uint32_t Dout, const Band& w, int arg) {
    const uint32_t columns = 4, cores = columns * 4;
    if (Dout == 0 || Dout % (kRows * cores) != 0) throw std::runtime_error("a matrix's outputs are not a multiple of 512");
    for (uint32_t round = 0; round < Dout / kRows / cores; round++) {
        const uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++) {
            seq.npu_dma_memcpy_nd(2, arg, MM2S, kMvm[col], static_cast<npu_bd_id>(bd_1 + bd_offset), it_channel_0,
                                  {0, 0, 0, (round * cores + col * 4) * w.row + w.offset}, {1, 1, 1, 2 * w.row}, {0, 0, 0, 1}, -1, 0,
                                  true, aggressive_cache);
            seq.npu_dma_memcpy_nd(2, arg, MM2S, kMvm[col], static_cast<npu_bd_id>(bd_2 + bd_offset), it_channel_1,
                                  {0, 0, 0, (round * cores + col * 4 + 2) * w.row + w.offset}, {1, 1, 1, 2 * w.row}, {0, 0, 0, 1}, -1,
                                  0, true, aggressive_cache);
        }
        if (round > 0) {
            for (uint32_t col = 0; col < columns; col++) {
                seq.npu_dma_wait(kMvm[col], MM2S, it_channel_0);
                seq.npu_dma_wait(kMvm[col], MM2S, it_channel_1);
            }
        }
    }
    for (uint32_t col = 0; col < columns; col++) {
        seq.npu_dma_wait(kMvm[col], MM2S, it_channel_0);
        seq.npu_dma_wait(kMvm[col], MM2S, it_channel_1);
    }
}

// The new row's key and value into the cache (row L - 1), and the K, V and Q weights that make them
void receive_kv_cache(npu_sequence& seq, const Layout& l, const Stripes& s, uint32_t L) {
    const uint32_t at = (L - 1) * s.stride;
    seq.npu_dma_memcpy_nd(2, kArgKv, S2MM, kAttn[0], bd_0, it_channel_0, {0, 0, 0, at + s.k0}, {1, 1, 1, s.stride}, {0, 0, 0, 1}, -1,
                          0, true);
    seq.npu_dma_memcpy_nd(2, kArgKv, S2MM, kAttn[1], bd_0, it_channel_0, {0, 0, 0, at + s.v0}, {1, 1, 1, s.stride}, {0, 0, 0, 1}, -1,
                          0, true);
    // The second half of the heads. Both halves are armed up front, on a second bd, so the whole write is posted when
    // the projection starts: the weights are packed K | V | Q, so K and V come off the array first.
    seq.npu_dma_memcpy_nd(2, kArgKv, S2MM, kAttn[0], bd_1, it_channel_0, {0, 0, 0, at + s.k1}, {1, 1, 1, s.stride}, {0, 0, 0, 1}, -1,
                          0, true);
    seq.npu_dma_memcpy_nd(2, kArgKv, S2MM, kAttn[1], bd_1, it_channel_0, {0, 0, 0, at + s.v1}, {1, 1, 1, s.stride}, {0, 0, 0, 1}, -1,
                          0, true);
    if (l.one_kvq) {
        move_weights(seq, l.DQ + 2 * l.DK, l.k, kArgProj);
    } else {
        // the mixed build: a transfer per matrix, in the same order
        move_weights(seq, l.DK, l.k, kArgProj);
        move_weights(seq, l.DK, l.v, kArgProj);
        move_weights(seq, l.DQ, l.q, kArgProj);
    }
    seq.npu_dma_wait(kAttn[0], S2MM, it_channel_0);
    seq.npu_dma_wait(kAttn[1], S2MM, it_channel_0);
    seq.npu_dma_wait(kAttn[0], S2MM, it_channel_0);
    seq.npu_dma_wait(kAttn[1], S2MM, it_channel_0);
}

// The cache's L rows, in whole chunks, to the attention
void move_kv_cache(npu_sequence& seq, const Stripes& s, uint32_t L) {
    const uint32_t n = static_cast<uint32_t>(round_up(L, kChunk)) * s.stride;
    seq.npu_dma_memcpy_nd(2, kArgKv, MM2S, kAttn[0], bd_0, it_channel_0, {0, 0, 0, s.k0}, {1, 1, 1, n}, {0, 0, 0, 1}, -1, 0, false,
                          aggressive_cache);
    seq.npu_dma_memcpy_nd(2, kArgKv, MM2S, kAttn[1], bd_0, it_channel_0, {0, 0, 0, s.k1}, {1, 1, 1, n}, {0, 0, 0, 1}, -1, 0, false,
                          aggressive_cache);
    seq.npu_dma_memcpy_nd(2, kArgKv, MM2S, kAttn[0], bd_1, it_channel_1, {0, 0, 0, s.v0}, {1, 1, 1, n}, {0, 0, 0, 1}, -1, 0, false,
                          aggressive_cache);
    seq.npu_dma_memcpy_nd(2, kArgKv, MM2S, kAttn[1], bd_1, it_channel_1, {0, 0, 0, s.v1}, {1, 1, 1, n}, {0, 0, 0, 1}, -1, 0, false,
                          aggressive_cache);
}

// The run-time parameters of a token's layers: the context length L (the new row included) and "a layer, not the
// head". The same for every layer of the token, so they are written once, at the head of the runlist.
void layer_rtp(npu_sequence& seq, const Layout& l, uint32_t L) {
    seq.clear_cmds();
    seq.npu_preemption(0);
    for (int i = 0; i < 4; i++) {
        seq.rtp_write(kAttnQk[i], l.rtp_qk, L);
        seq.rtp_write(kAttnKv[i], l.rtp_kv, L);
    }
    for (int i = 0; i < 16; i++) seq.rtp_write(kProj[i], l.rtp_proj, 1);
    seq.rtp_write(kRms, l.rtp_rms, 1);
    seq.cmds2seq();
}

// One layer at context length L: the same sequence for every layer, only the buffers differ
void layer(npu_sequence& seq, const Layout& l, const Stripes& s, uint32_t L) {
    seq.clear_cmds();
    send_x(seq, l);
    send_rms_weights(seq, l);
    send_rope_rms_weights(seq, l);
    // receive y
    seq.npu_dma_memcpy_nd(2, kArgXy, S2MM, kXyr, bd_10, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.D}, {0, 0, 0, 1}, -1, 0, true);
    receive_kv_cache(seq, l, s, L);               // also moves the K, V and Q weights
    move_kv_cache(seq, s, L);
    move_weights(seq, l.D, l.o, kArgProj);
    move_weights(seq, 2 * l.I, l.upgate, kArgProj);   // up and gate alternate in one band
    move_weights(seq, l.D, l.down, kArgProj);
    seq.npu_dma_wait(kXyr, S2MM, it_channel_1);
    seq.cmds2seq();
}

// The head: the final norm of the hidden row and the logits
void head(npu_sequence& seq, const Layout& l) {
    seq.clear_cmds();
    seq.npu_preemption(0);
    for (int i = 0; i < 16; i++) seq.rtp_write(kProj[i], l.rtp_proj, 0);
    seq.rtp_write(kRms, l.rtp_rms, 0);
    // the logits
    seq.npu_dma_memcpy_nd(2, kArgLogits, S2MM, IT3, bd_15, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.vocab_padded}, {0, 0, 0, 1}, -1, 0,
                          true);
    // the hidden row
    seq.npu_dma_memcpy_nd(2, kArgHeadX, MM2S, kXyr, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, l.D}, {0, 0, 0, 1}, 0, 0, false,
                          aggressive_cache);
    // the final norm's weights
    seq.npu_dma_memcpy_nd(2, kArgHeadRms, MM2S, kXyr, bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.D}, {0, 0, 0, 1}, 0, 0, false,
                          aggressive_cache);
    move_weights(seq, l.vocab_padded, l.head, kArgHeadW);
    seq.npu_dma_wait(IT3, S2MM, it_channel_1);
    seq.cmds2seq();
}

}  // namespace sequence

// ---------------------------------------------------------------------------------------------------- the weights

// Where a matrix is in its buffer and how its blocks are laid: bands of 32 outputs in pairs (block C of the pair's
// first band, of its second, block C + 1 of the first, ...), a band `units` transfer units of `unit` bytes, a unit
// `per` blocks.
struct Placed {
    size_t offset = 0, out = 0, in = 0, block = 0, unit = 0, per = 1, row = 0, bytes = 0;
    Format format = Format::q8_0;

    Placed() = default;
    Placed(size_t out_, size_t in_, Format f, size_t mixed_unit) : out(out_), in(in_), format(f) {
        block = block_bytes(f);
        per = mixed_unit != 0 && f == Format::q4_1 ? 2 : 1;
        unit = mixed_unit != 0 ? mixed_unit : block;
        if (in % (kCols * per) != 0 || out % (2 * kRows) != 0 || per * block > unit)
            throw std::runtime_error("a matrix of " + std::to_string(out) + " x " + std::to_string(in) + " does not fit the program's blocks");
        row = in / kCols / per * unit;
        bytes = out / kRows * row;
    }
    // Block (R, C), from the matrix's start
    size_t at(size_t R, size_t C) const { return R / 2 * 2 * row + C / per * 2 * unit + R % 2 * unit + C % per * block; }
    sequence::Band band() const { return {static_cast<uint32_t>(offset / 2), static_cast<uint32_t>(row / 2)}; }
};

constexpr size_t kNoRow = SIZE_MAX;

// One block of a cpu_decoder Linear's 8-bit weights: output r of the block is the Linear's row src[r] (kNoRow: zeros).
// The same values, the scale of a row and 32 inputs times `factor`, from fp16 to bf16.
void q8_block(const cpu_decoder::DLinear& L, const size_t* src, float factor, size_t C, uint8_t* dst) {
    uint16_t scales[kCols];
    int8_t* qs = reinterpret_cast<int8_t*>(dst + sizeof(scales));
    const size_t blocks = L.in / 32;
    for (size_t r = 0; r < kRows; ++r) {
        if (src[r] == kNoRow) {
            for (size_t g = 0; g < kCols / kGroup; ++g) scales[g * kRows + r] = 0;
            for (size_t c = 0; c < kCols; ++c) qs[c * kRows + r] = 0;
            continue;
        }
        const size_t p = src[r] / 16, oo = src[r] % 16;
        for (size_t g = 0; g < kCols / kGroup; ++g) {
            const size_t blk = (kCols / kGroup) * C + g;
            scales[g * kRows + r] = to_bf16(gguf::half_to_float(L.s[(p * blocks + blk) * 16 + oo]) * factor);
            const int8_t* q = L.q.data() + (p * blocks + blk) * 512 + oo * 2;
            int8_t* d = qs + g * kGroup * kRows + r;
            for (size_t i = 0; i < kGroup; ++i) d[i * kRows] = q[(i / 2) * 32 + (i % 2)];
        }
    }
    std::memcpy(dst, scales, sizeof(scales));
}

// One block of a bf16 Linear (cpu_text's panel64) times `factor`, quantized as GGUF's Q8_0 is: a scale per row and 32
// inputs, the largest magnitude at 127; the scale is the bf16 that is not below it, so no value is clipped.
void bf16_block(const cpu_decoder::DLinear& L, const size_t* src, float factor, size_t C, uint8_t* dst) {
    uint16_t scales[kCols];
    int8_t* qs = reinterpret_cast<int8_t*>(dst + sizeof(scales));
    for (size_t r = 0; r < kRows; ++r) {
        if (src[r] == kNoRow) {
            for (size_t g = 0; g < kCols / kGroup; ++g) scales[g * kRows + r] = 0;
            for (size_t c = 0; c < kCols; ++c) qs[c * kRows + r] = 0;
            continue;
        }
        const size_t row = src[r], o0 = row / 64 * 64, width = std::min<size_t>(64, L.out - o0);
        const uint16_t* grp = L.wbf.data() + o0 * L.in + (row - o0) * 2;
        for (size_t g = 0; g < kCols / kGroup; ++g) {
            float w[kGroup], amax = 0.f;
            for (size_t i = 0; i < kGroup; ++i) {
                const size_t in = kCols * C + g * kGroup + i;
                w[i] = bf16_to_f32(grp[(in / 2) * width * 2 + in % 2]) * factor;
                amax = std::max(amax, std::fabs(w[i]));
            }
            uint16_t s = to_bf16(amax / 127.f);
            if (bf16_to_f32(s) * 127.f < amax) ++s;
            const float d = bf16_to_f32(s), id = d != 0.f ? 1.f / d : 0.f;
            scales[g * kRows + r] = s;
            int8_t* q = qs + g * kGroup * kRows + r;
            for (size_t i = 0; i < kGroup; ++i)
                q[i * kRows] = static_cast<int8_t>(std::clamp<long>(std::lround(w[i] * id), -127, 127));
        }
    }
    std::memcpy(dst, scales, sizeof(scales));
}

class WeightsSource final : public Source {
public:
    WeightsSource(const cpu_decoder::Weights& w, const Shape& s) : w_(w), s_(s) {
        const cpu_decoder::Dims& d = w.d;
        if (d.gpt2 || d.lowrank) throw std::runtime_error("npu_lm: the weights are not Qwen3's layer");
        if (d.layers != s.layers || d.dim != s.dim || d.ffn != s.ffn || d.heads != s.heads || d.head_dim != s.head_dim ||
            s.kv_repeat == 0 || d.kv_heads * s.kv_repeat != s.kv_heads || d.rope_pairs != s.rope_pairs)
            throw std::runtime_error("npu_lm: the weights are not the shape's");
        for (const cpu_decoder::Layer& L : w.layers) {
            if ((!s.qkv_bias && !L.qkv.bias.empty()) || !L.o.bias.empty() || !L.gate_up.bias.empty() || !L.down.bias.empty())
                throw std::runtime_error("npu_lm: the layers have biases, which the program does not");
            if (s.qkv_bias && L.qkv.bias.size() != d.qd() + 2 * d.kvd())
                throw std::runtime_error("npu_lm: the layers do not have the q, k and v biases the program adds");
        }
        // the program's scores are q.k / sqrt(head_dim) and its residuals plain sums
        if (d.attn_scale > 0.f) q_factor_ = static_cast<float>(static_cast<double>(d.attn_scale) * std::sqrt(static_cast<double>(d.head_dim)));
        if (std::fabs(q_factor_ - 1.f) < 1e-6f) q_factor_ = 1.f;
        if (q_factor_ != 1.f && s.qk_norm) throw std::runtime_error("npu_lm: an attention factor cannot be folded into Wq before a q norm");
        residual_ = d.residual;
    }

    void block(size_t layer, Matrix m, Format format, size_t R, size_t C, uint8_t* dst) const override {
        if (format != Format::q8_0) throw std::runtime_error("npu_lm: these weights are given as 8-bit blocks only");
        const cpu_decoder::Dims& d = w_.d;
        const size_t hd = d.head_dim;
        const cpu_decoder::DLinear* L = nullptr;
        size_t row0 = 0, rows = 0;                // the matrix in its Linear, and the program's outputs of it
        float factor = 1.f;
        if (m == kHead) {
            L = &w_.head;
            rows = std::min(L->out, d.vocab);
        } else {
            const cpu_decoder::Layer& lay = w_.layers.at(layer);
            switch (m) {
            case kQ: L = &lay.qkv, rows = d.qd(), factor = q_factor_; break;
            case kK: L = &lay.qkv, rows = s_.kv_heads * hd; break;
            case kV: L = &lay.qkv, rows = s_.kv_heads * hd; break;
            case kO: L = &lay.o, rows = d.dim, factor = residual_; break;
            case kGate: L = &lay.gate_up, row0 = 0, rows = d.ffn; break;
            case kUp: L = &lay.gate_up, row0 = d.ffn, rows = d.ffn; break;
            case kDown: L = &lay.down, rows = d.dim, factor = residual_; break;
            default: throw std::runtime_error("npu_lm: no such matrix");
            }
        }
        if (L->in < kCols * (C + 1)) throw std::runtime_error("npu_lm: a Linear is not its matrix's shape");
        size_t src[kRows];
        for (size_t r = 0; r < kRows; ++r) {
            const size_t o = kRows * R + r;
            if (o >= rows) {
                src[r] = kNoRow;
                continue;
            }
            src[r] = m == kQ || m == kK || m == kV ? qkv_row(m, o) : row0 + o;
            if (src[r] >= L->out) throw std::runtime_error("npu_lm: a Linear is not its matrix's shape");
        }
        if (L->is_q8) q8_block(*L, src, factor, C, dst);
        else bf16_block(*L, src, factor, C, dst);
    }

    void norm(size_t layer, Norm n, uint16_t* dst) const override {
        const std::vector<float>* v = nullptr;
        switch (n) {
        case kIn: v = &w_.layers.at(layer).in_norm; break;
        case kPost: v = &w_.layers.at(layer).post_norm; break;
        case kQNorm: v = &w_.layers.at(layer).q_norm; break;
        case kKNorm: v = &w_.layers.at(layer).k_norm; break;
        default: v = &w_.norm; break;
        }
        const bool per_head = n == kQNorm || n == kKNorm;
        const size_t want = per_head ? w_.d.head_dim : w_.d.dim, half = want / 2;
        if (v->size() != want) throw std::runtime_error("npu_lm: a norm is not its size");
        for (size_t i = 0; i < want; ++i) {
            const size_t at = per_head && s_.rope_pairs ? (i < half ? 2 * i : 2 * (i - half) + 1) : i;
            dst[i] = to_bf16((*v)[at]);
        }
    }

    bool bias(size_t layer, Matrix m, float* dst) const override {
        if (!s_.qkv_bias) return false;
        if (m != kQ && m != kK && m != kV) throw std::runtime_error("npu_lm: no such bias");
        const std::vector<float>& b = w_.layers.at(layer).qkv.bias;
        const size_t n = (m == kQ ? s_.heads : s_.kv_heads) * s_.head_dim;
        for (size_t o = 0; o < n; ++o) dst[o] = b.at(qkv_row(m, o)) * (m == kQ ? q_factor_ : 1.f);
        return true;
    }

private:
    // Output o of the program's q, k or v in the host's fused Linear q | k | v: the host's head (each K/V head
    // repeated), its q and k rows reordered for RoPE
    size_t qkv_row(Matrix m, size_t o) const {
        const cpu_decoder::Dims& d = w_.d;
        const size_t hd = d.head_dim, half = hd / 2;
        size_t h = o / hd, e = o % hd;
        if (m != kQ) h /= s_.kv_repeat;
        if (s_.rope_pairs && m != kV) e = e < half ? 2 * e : 2 * (e - half) + 1;
        return (m == kQ ? 0 : m == kK ? d.qd() : d.qd() + d.kvd()) + h * hd + e;
    }

    const cpu_decoder::Weights& w_;
    Shape s_;
    float q_factor_ = 1.f, residual_ = 1.f;
};

// v x 2^n in bf16: exact, but for a result past the format's range (zero then, or its largest number)
inline uint16_t scale_bf16(uint16_t v, int n) {
    const int e = (v >> 7) & 0xFF;
    if (n == 0 || e == 0 || e == 255) return v;
    const int ne = e + n;
    if (ne <= 0) return static_cast<uint16_t>(v & 0x8000);
    if (ne >= 255) return static_cast<uint16_t>((v & 0x8000) | 0x7F7F);
    return static_cast<uint16_t>((v & 0x807F) | (ne << 7));
}

// Evens out a layer's q and k norms (q, k: [head_dim] bf16, changed in place) with a power of two per rotated pair of
// elements (i, i + head_dim / 2): the larger of the pair's k weights and the larger of its q weights meet in the
// middle, k divided by 2^shift[i] and q multiplied. true when any pair has a power other than 1.
bool balance(uint16_t* q, uint16_t* k, size_t head_dim, int8_t* shift) {
    const size_t half = head_dim / 2;
    bool any = false;
    for (size_t i = 0; i < half; ++i) {
        const double ka = std::max(std::fabs(bf16_to_f32(k[i])), std::fabs(bf16_to_f32(k[i + half])));
        const double qa = std::max(std::fabs(bf16_to_f32(q[i])), std::fabs(bf16_to_f32(q[i + half])));
        int n = 0;
        if (ka > 0 && qa > 0 && std::isfinite(ka) && std::isfinite(qa)) n = static_cast<int>(std::lround(0.5 * std::log2(ka / qa)));
        n = std::clamp(n, -24, 24);
        shift[i] = static_cast<int8_t>(n);
        if (n == 0) continue;
        any = true;
        for (size_t e : {i, i + half}) {
            k[e] = scale_bf16(k[e], -n);
            q[e] = scale_bf16(q[e], n);
        }
    }
    return any;
}

// A buffer in the NPU's memory, zeroed
xrt::bo make_bo(xrt::device& dev, size_t bytes) {
    const size_t padded = round_up(std::max<size_t>(bytes, 1), kBoAlign);
    xrt::bo bo = xrt::ext::bo(dev, padded);
    std::memset(bo.map<void*>(), 0, padded);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return bo;
}

}  // namespace

void linear_block(const cpu_decoder::DLinear& L, const size_t* src, float factor, size_t C, uint8_t* dst) {
    if (L.in < kCols * (C + 1)) throw std::runtime_error("npu_lm: a Linear is not its matrix's shape");
    if (L.is_q8) q8_block(L, src, factor, C, dst);
    else bf16_block(L, src, factor, C, dst);
}

Shape shape_of(const cpu_decoder::Decoder& dec, const Program& program) {
    const cpu_decoder::Weights& w = dec.weights();
    const cpu_decoder::Dims& d = w.d;
    Shape s;
    s.layers = d.layers;
    s.dim = d.dim;
    s.heads = d.heads;
    s.head_dim = d.head_dim;
    s.ffn = d.ffn;
    s.vocab = d.vocab;
    s.kv_repeat = d.kv_heads != 0 && program.kv_heads % d.kv_heads == 0 ? program.kv_heads / d.kv_heads : 1;
    s.kv_heads = d.kv_heads * s.kv_repeat;
    s.rope_inv = dec.rope_inv();
    s.rope_mscale = d.rope_mscale;
    s.eps = d.eps;
    s.qk_norm = !w.layers.empty() && !w.layers[0].q_norm.empty();
    s.qkv_bias = !w.layers.empty() && !w.layers[0].qkv.bias.empty();
    s.rope_pairs = d.rope_pairs;
    // for a test of the program's own numbers
    const char* b = std::getenv("STRIXFLOW_NPU_LM_BALANCE");
    s.balance = !(b && b[0] == '0' && b[1] == 0);
    return s;
}

std::unique_ptr<Source> weights_source(const cpu_decoder::Weights& w, const Shape& shape) { return std::make_unique<WeightsSource>(w, shape); }

bool enabled() {
    const char* v = std::getenv("STRIXFLOW_NPU_LM");
    return !(v && v[0] == '0' && v[1] == 0);
}

bool checking() {
    const char* v = std::getenv("STRIXFLOW_NPU_LM_CHECK");
    return v && *v && !(v[0] == '0' && v[1] == 0);
}

std::string describe(const Times& now, const Times& before) {
    const size_t n = now.steps - before.steps;
    const double per = n ? 1.0 / static_cast<double>(n) : 0.0;
    char line[200];
    std::snprintf(line, sizeof line, "%zu steps on the NPU: layers %.2f, head %.2f, prepare %.2f ms a step; rows copied in %.1f ms", n,
                  (now.layers - before.layers) * per, (now.head - before.head) * per, (now.prepare - before.prepare) * per,
                  now.rows - before.rows);
    return line;
}

// ---------------------------------------------------------------------------------------------------- the model

// A layer's weights with a slot's state: what one run of the program takes
struct Visit {
    uint32_t layer = 0, slot = 0;
    bool operator==(const Visit& o) const { return layer == o.layer && slot == o.slot; }
};

// A sequence in the NPU's memory. The program's kernel takes its instructions as an argument of the run, so another
// length is other words in the same buffer, and the runs stay as they are.
struct Instr {
    std::optional<xrt::bo> bo;
    size_t cap = 0, words = 0;
};

// A cache's runs: the run-time parameters, then a run per visit, as one list. The words are those of one length.
struct Ready {
    uint64_t cache = 0;
    size_t cap = 0, L = 0;
    std::vector<Visit> visits;
    bool valid = false;
    Instr rtp, layer;
    std::vector<xrt::run> runs;
    std::optional<xrt::runlist> list;
};

// A cache's buffers: a slot's keys and values in four stripes of `cap` rows.
struct Stored {
    std::vector<xrt::bo> kv;
    size_t cap = 0;
    size_t rows = 0;                              // the rows it holds
    size_t dirty = 0;                             // rows from here on are zero
    size_t zero_lo = 0, zero_hi = 0;              // rows [zero_lo, zero_hi) are zero too
    uint64_t id = 0;
    Ready ready;
};

// The caches let go, kept for the next ones (their buffers are large); it outlives the model's users.
struct Shelf {
    std::mutex mu;
    std::vector<std::unique_ptr<Stored>> free;
    bool open = true;
};

class Model::Cache {
public:
    Cache(std::unique_ptr<Stored> s, std::shared_ptr<Shelf> shelf) : s_(std::move(s)), shelf_(std::move(shelf)) {}
    ~Cache() {
        // its runs, and its buffers when the shelf does not take them, go under the lock, as they were made (the
        // driver timed another process's command out when buffers were freed beside it)
        npu_lock lock;
        s_->ready = Ready();
        {
            std::lock_guard<std::mutex> guard(shelf_->mu);
            if (shelf_->open && shelf_->free.size() < 2) shelf_->free.push_back(std::move(s_));
        }
        s_.reset();
    }
    Stored& stored() { return *s_; }
    const Stored& stored() const { return *s_; }

private:
    std::unique_ptr<Stored> s_;
    std::shared_ptr<Shelf> shelf_;
};

struct Model::Impl {
    std::string name;
    Shape shape;
    cpu_text::Pool& pool;
    bool head = false;
    sequence::Layout lay;
    Placed mat[kMatrices];
    size_t layer_bytes = 0;

    xrt::device dev;
    xrt::hw_context ctx;
    std::string kernel_name;
    std::vector<xrt::bo> w, rms, rope;            // per layer: the matrices, the two norms, RoPE's row and the q / k norms
                                                  // (with biases: RoPE's row, the k shift, the q and v biases)
    std::vector<float> bk;                        // per layer [DK]: the k bias, which the keys here are without
    std::vector<int8_t> shift;                    // per layer and rotated pair: the keys here are the host's / 2^shift
    std::vector<uint8_t> shifted;                 // per layer: any of its pairs has one
    xrt::bo x, head_w, final_norm, logits;
    npu_sequence seq{device_npu2, false};
    std::optional<xrt::kernel> kernel;
    Instr head_instr;
    std::optional<xrt::run> head_run;
    std::vector<Visit> all;                       // every layer with its own slot: a token
    std::shared_ptr<Shelf> shelf = std::make_shared<Shelf>();
    uint64_t next_id = 1;
    size_t bytes = 0;
    std::mutex mu;

    explicit Impl(cpu_text::Pool& p) : pool(p) {}

    // The sequence just written into `in`'s buffer; false when the buffer or the number of words is another than
    // before, so that the runs that take it have to be made again
    bool write(Instr& in) {
        const std::pair<uint32_t*, size_t> words = seq.dump();
        if (words.first == nullptr || words.second == 0) throw std::runtime_error(name + ": an empty sequence");
        bool same = in.bo.has_value() && in.words == words.second;
        if (!in.bo || in.cap < words.second) {
            in.cap = round_up(words.second + words.second / 8, 1024);
            in.bo.emplace(dev, in.cap * sizeof(uint32_t), xrt::bo::flags::cacheable, kernel->group_id(1));
            same = false;
        }
        in.words = words.second;
        std::memcpy(in.bo->map<void*>(), words.first, words.second * sizeof(uint32_t));
        in.bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, words.second * sizeof(uint32_t), 0);
        return same;
    }

    // A run of the sequence in `in` on these buffers: the opcode, the instructions and how many, then the buffers
    xrt::run make_run(const Instr& in, std::initializer_list<xrt::bo*> args) {
        xrt::run run(*kernel);
        run.set_arg(0, 3);
        run.set_arg(1, *in.bo);
        run.set_arg(2, static_cast<int>(in.words));
        int i = 3;
        for (xrt::bo* bo : args) run.set_arg(i++, *bo);
        return run;
    }

    // The runs of `visits` for a row that makes the cache L rows long
    void prepare(Ready& r, Stored& c, size_t L, const std::vector<Visit>& visits) {
        if (r.valid && r.cache == c.id && r.cap == c.cap && r.L == L && r.visits == visits) return;
        r.valid = false;
        const sequence::Stripes stripes(static_cast<uint32_t>(c.cap), lay.DK);
        sequence::layer_rtp(seq, lay, static_cast<uint32_t>(L));
        bool same = write(r.rtp);
        sequence::layer(seq, lay, stripes, static_cast<uint32_t>(L));
        same = write(r.layer) && same;
        if (!same || !r.list || r.cache != c.id || r.visits != visits) {
            r.list.reset();
            r.runs.clear();
            r.runs.push_back(make_run(r.rtp, {}));
            for (const Visit& v : visits) r.runs.push_back(make_run(r.layer, {&x, &w.at(v.layer), &rms.at(v.layer), &rope.at(v.layer), &c.kv.at(v.slot)}));
            r.list.emplace(ctx);
            for (xrt::run& run : r.runs) r.list->add(run);
        }
        r.cache = c.id;
        r.cap = c.cap;
        r.L = L;
        r.visits = visits;
        r.valid = true;
    }

    void wait(xrt::runlist& list, const char* what) {
        try {
            if (list.wait(kTimeout) == std::cv_status::timeout)
                throw std::runtime_error(name + ": " + what + " did not end on the NPU in " + std::to_string(kTimeout.count() / 1000) + " s");
        } catch (const xrt::runlist::command_error& e) {
            throw std::runtime_error(name + ": " + what + " failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
        }
    }

    std::unique_ptr<Stored> make_stored(size_t rows, size_t slots) {
        auto s = std::make_unique<Stored>();
        s->cap = kMinRows;
        while (s->cap < rows) s->cap *= 2;
        s->kv.reserve(slots);
        for (size_t l = 0; l < slots; ++l) s->kv.push_back(make_bo(dev, s->cap * 2 * lay.DK * 2));
        s->id = next_id++;
        return s;
    }

    // Room for `rows` rows: twice the rows at the least, the rows held copied
    void reserve(Stored& c, size_t rows) {
        if (rows <= c.cap) return;
        std::unique_ptr<Stored> n = make_stored(std::max(rows, c.cap * 2), c.kv.size());
        const sequence::Stripes a(static_cast<uint32_t>(c.cap), lay.DK), b(static_cast<uint32_t>(n->cap), lay.DK);
        const size_t bytes_held = c.rows * a.stride * 2;
        pool.run(c.kv.size(), [&](size_t l) {
            if (bytes_held == 0) return;
            c.kv[l].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            const uint16_t* src = c.kv[l].map<const uint16_t*>();
            uint16_t* dst = n->kv[l].map<uint16_t*>();
            std::memcpy(dst + b.k0, src + a.k0, bytes_held);
            std::memcpy(dst + b.k1, src + a.k1, bytes_held);
            std::memcpy(dst + b.v0, src + a.v0, bytes_held);
            std::memcpy(dst + b.v1, src + a.v1, bytes_held);
            n->kv[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        });
        c.ready = Ready();
        c.kv = std::move(n->kv);
        c.cap = n->cap;
        c.id = n->id;
        c.dirty = c.rows;
        c.zero_lo = c.zero_hi = 0;
    }

    // Rows [from, to) of every slot set to zero
    void zero_rows(Stored& c, size_t from, size_t to) {
        if (to <= from) return;
        const sequence::Stripes s(static_cast<uint32_t>(c.cap), lay.DK);
        const size_t at = from * s.stride, n = (to - from) * s.stride * 2;
        pool.run(c.kv.size(), [&](size_t l) {
            uint16_t* kv = c.kv[l].map<uint16_t*>();
            for (uint32_t stripe : {s.k0, s.k1, s.v0, s.v1}) {
                c.kv[l].sync(XCL_BO_SYNC_BO_FROM_DEVICE, n, (stripe + at) * 2);
                std::memset(kv + stripe + at, 0, n);
                c.kv[l].sync(XCL_BO_SYNC_BO_TO_DEVICE, n, (stripe + at) * 2);
            }
        });
    }

    // What a row at the cache's end needs before its layers run: room, and zeros after it as far as the attention
    // reads (the rows past the length are not fully kept out of it: what an earlier sequence left there would change
    // the answer)
    void make_room(Stored& c) {
        const size_t L = c.rows;
        reserve(c, L + 1);
        const size_t need = std::min(c.cap, round_up(L + 1, kChunk));
        if (c.dirty > L + 1 && !(c.zero_lo <= L + 1 && need <= c.zero_hi)) {
            zero_rows(c, L + 1, std::min(c.dirty, need));
            c.zero_lo = L + 1;
            c.zero_hi = need;
        }
    }

    // cos | sin of position `pos` into the RoPE rows of the visits' layers; with biases also the position's k shift,
    // RoPE_pos(bk) - bk, which the program adds to the key it has rotated (FastFlowLM's fill_rope_token)
    void set_position(size_t pos, const std::vector<Visit>& visits) {
        const size_t half = lay.DH / 2;
        uint16_t cs[256];
        float cf[128], sf[128];
        for (size_t i = 0; i < half; ++i) {
            const float a = static_cast<float>(pos) * shape.rope_inv[i];
            cf[i] = static_cast<float>(std::cos(static_cast<double>(a))) * shape.rope_mscale;
            sf[i] = static_cast<float>(std::sin(static_cast<double>(a))) * shape.rope_mscale;
            cs[i] = to_bf16(cf[i]);
            cs[half + i] = to_bf16(sf[i]);
        }
        for (const Visit& v : visits) {
            uint16_t* row = rope[v.layer].map<uint16_t*>();
            std::memcpy(row, cs, lay.DH * 2);
            size_t n = lay.DH;
            if (lay.bias) {
                uint16_t* shift = row + lay.DH;
                for (size_t h = 0; h < lay.DK / lay.DH; ++h) {
                    const float* a = bk.data() + v.layer * lay.DK + h * lay.DH;
                    const float* b = a + half;
                    for (size_t i = 0; i < half; ++i) {
                        const double c = cf[i], sn = sf[i];
                        shift[h * lay.DH + i] = to_bf16(static_cast<float>(a[i] * c - b[i] * sn - a[i]));
                        shift[h * lay.DH + half + i] = to_bf16(static_cast<float>(a[i] * sn + b[i] * c - b[i]));
                    }
                }
                n += lay.DK;
            }
            rope[v.layer].sync(XCL_BO_SYNC_BO_TO_DEVICE, n * 2, 0);
        }
    }

    // The context of the program on the device: the kernel's name and the hardware context, as FastFlowLM opens it
    void open_program(const Program& p) {
        const xrt::xclbin xclbin(p.xclbin);
        for (const xrt::xclbin::kernel& k : xclbin.get_kernels())
            if (k.get_name().rfind("MLIR_AIE", 0) == 0) {
                kernel_name = k.get_name();
                break;
            }
        if (kernel_name.empty()) throw std::runtime_error("the program has no kernel");
        dev.register_xclbin(xclbin);
        ctx = xrt::hw_context(dev, xclbin.get_uuid());
        kernel.emplace(ctx, kernel_name);
    }
};

Model::Model(const Program& program, const Shape& shape, const Source& source, const flm_rt::device* device, cpu_text::Pool& pool,
             bool head)
    : impl_(std::make_unique<Impl>(pool)) {
    Impl& m = *impl_;
    m.name = program.name.empty() ? std::string("npu_lm") : program.name;
    m.shape = shape;
    m.head = head;
    // The model against the program
    const auto bad = [&](const std::string& what) { return std::runtime_error(m.name + ": " + what); };
    if (shape.dim != program.dim || shape.heads != program.heads || shape.kv_heads != program.kv_heads ||
        shape.head_dim != program.head_dim || shape.ffn != program.ffn || shape.qk_norm != program.qk_norm ||
        shape.qkv_bias != program.qkv_bias)
        throw bad("the model is not the program's shape");
    if (shape.qkv_bias && shape.qk_norm) throw bad("no program has both biases and q / k norms");
    if (shape.eps != program.eps) throw bad("the model's norm epsilon is not the program's");
    if (shape.layers == 0 || shape.head_dim == 0 || shape.head_dim > 256 || shape.rope_inv.size() != shape.head_dim / 2 || shape.kv_repeat == 0 ||
        shape.kv_heads % shape.kv_repeat != 0)
        throw bad("the model's shape is incomplete");
    if (shape.kv_heads % 2 != 0 || shape.ffn % kSlice != 0) throw bad("the shape is not one the program's transfers can carry");
    if (head && (program.vocab == 0 || shape.vocab == 0 || shape.vocab > program.vocab)) throw bad("the program has no head for this vocabulary");
    if (program.xclbin.empty()) throw bad("the program is empty");
    const size_t D = shape.dim, DH = shape.head_dim, DQ = shape.heads * DH, DK = shape.kv_heads * DH, I = shape.ffn;
    const size_t vocab_padded = head ? round_up(program.vocab, D) : 0;

    // The layer's buffer: K, V, Q, then o, then up and gate (alternating in slices), then down
    sequence::Layout& lay = m.lay;
    lay.D = static_cast<uint32_t>(D);
    lay.DH = static_cast<uint32_t>(DH);
    lay.DQ = static_cast<uint32_t>(DQ);
    lay.DK = static_cast<uint32_t>(DK);
    lay.I = static_cast<uint32_t>(I);
    lay.vocab_padded = static_cast<uint32_t>(vocab_padded);
    lay.qk_norm = shape.qk_norm;
    lay.bias = shape.qkv_bias;
    lay.rtp_rms = program.rtp_rms;
    lay.rtp_proj = program.rtp_proj;
    lay.rtp_qk = program.rtp_qk;
    lay.rtp_kv = program.rtp_kv;
    try {
        m.mat[kK] = Placed(DK, D, program.format[kK], program.unit);
        m.mat[kV] = Placed(DK, D, program.format[kV], program.unit);
        m.mat[kQ] = Placed(DQ, D, program.format[kQ], program.unit);
        m.mat[kO] = Placed(D, DQ, program.format[kO], program.unit);
        m.mat[kUp] = Placed(I, D, program.format[kUp], program.unit);
        m.mat[kGate] = Placed(I, D, program.format[kGate], program.unit);
        m.mat[kDown] = Placed(D, I, program.format[kDown], program.unit);
        if (head) m.mat[kHead] = Placed(vocab_padded, D, program.format[kHead], program.unit);
    } catch (const std::exception& e) {
        throw bad(e.what());
    }
    if (m.mat[kUp].row != m.mat[kGate].row) throw bad("up and gate are not of one format");
    size_t off = 0;
    for (Matrix x : {kK, kV, kQ, kO}) {
        m.mat[x].offset = off;
        off += m.mat[x].bytes;
    }
    m.mat[kUp].offset = m.mat[kGate].offset = off;        // the slices' places are worked out where they are packed
    off += m.mat[kUp].bytes + m.mat[kGate].bytes;
    m.mat[kDown].offset = off;
    off += m.mat[kDown].bytes;
    m.layer_bytes = off;
    lay.one_kvq = program.unit == 0;
    if (lay.one_kvq && (m.mat[kK].row != m.mat[kV].row || m.mat[kK].row != m.mat[kQ].row)) throw bad("k, v and q are not of one format");
    lay.k = m.mat[kK].band();
    lay.v = m.mat[kV].band();
    lay.q = m.mat[kQ].band();
    lay.o = m.mat[kO].band();
    lay.upgate = m.mat[kUp].band();
    lay.down = m.mat[kDown].band();
    if (head) lay.head = m.mat[kHead].band();
    if (m.layer_bytes / 2 > UINT32_MAX || m.mat[kHead].bytes / 2 > UINT32_MAX) throw bad("the weights are too large for a transfer's offset");
    // The sequences of this shape can be written (a shape whose transfers do not divide throws here, at load)
    try {
        sequence::layer(m.seq, lay, sequence::Stripes(static_cast<uint32_t>(kMinRows), lay.DK), 1);
        if (head) sequence::head(m.seq, lay);
    } catch (const std::exception& e) {
        throw bad(e.what());
    }

    // The device, the program's context: opened under the lock, as it is closed, and the weights go in under it too
    npu_lock lock;
    // A load that fails from here on frees its buffers and its context before the lock is given back: the members
    // would go after it, beside another process's command
    struct Release {
        std::unique_ptr<Impl>& impl;
        int errors = std::uncaught_exceptions();
        ~Release() {
            if (std::uncaught_exceptions() > errors) impl.reset();
        }
    } release{impl_};
    try {
        m.dev = device ? *device : xrt::device(0u);
        m.open_program(program);
    } catch (const std::exception& e) {
        throw bad(std::string("the program's context could not be opened: ") + e.what());
    }

    // The buffers and the weights in them
    const size_t slice_bands = kSlice / kRows, slice_bytes = slice_bands * m.mat[kUp].row;
    struct Job {
        Matrix x;
        size_t R;
    };
    std::vector<Job> jobs;
    for (Matrix x : {kK, kV, kQ, kO, kUp, kGate, kDown})
        for (size_t R = 0; R < m.mat[x].out / kRows; ++R) jobs.push_back({x, R});
    m.w.reserve(shape.layers);
    m.rms.reserve(shape.layers);
    m.rope.reserve(shape.layers);
    m.shift.assign(shape.layers * (DH / 2), 0);
    m.shifted.assign(shape.layers, 0);
    m.bk.assign(shape.qkv_bias ? shape.layers * DK : 0, 0.f);
    std::vector<float> biases(std::max(DQ, DK));
    for (size_t l = 0; l < shape.layers; ++l) {
        m.w.push_back(make_bo(m.dev, m.layer_bytes));
        m.rms.push_back(make_bo(m.dev, 2 * D * 2));
        m.rope.push_back(make_bo(m.dev, (shape.qkv_bias ? DH + DK + DQ + DK : 3 * DH) * 2));
        m.bytes += round_up(m.layer_bytes, kBoAlign) + 2 * kBoAlign;
        uint8_t* base = m.w[l].map<uint8_t*>();
        pool.run(jobs.size(), [&](size_t j) {
            const Matrix x = jobs[j].x;
            const Placed& p = m.mat[x];
            const size_t R = jobs[j].R;
            // up and gate: slice s of up, slice s of gate, slice s + 1 of up, ...
            const bool sliced = x == kUp || x == kGate;
            const size_t s = R / slice_bands;
            const size_t start = !sliced ? p.offset : p.offset + (2 * s + (x == kGate ? 1 : 0)) * slice_bytes;
            const size_t Rl = sliced ? R % slice_bands : R;
            for (size_t C = 0; C < p.in / kCols; ++C) source.block(l, x, p.format, R, C, base + start + p.at(Rl, C));
        });
        m.w[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        uint16_t* n = m.rms[l].map<uint16_t*>();
        source.norm(l, Source::kIn, n);
        source.norm(l, Source::kPost, n + D);
        m.rms[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        if (shape.qk_norm) {
            uint16_t* r = m.rope[l].map<uint16_t*>();
            source.norm(l, Source::kQNorm, r + DH);
            source.norm(l, Source::kKNorm, r + 2 * DH);
            if (shape.balance) m.shifted[l] = balance(r + DH, r + 2 * DH, DH, m.shift.data() + l * (DH / 2)) ? 1 : 0;
            m.rope[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        if (shape.qkv_bias) {
            // behind cos | sin and the k shift, which every token writes: the q and v biases. The k bias stays here.
            uint16_t* r = m.rope[l].map<uint16_t*>();
            if (!source.bias(l, kQ, biases.data())) throw bad("the weights have no biases");
            for (size_t i = 0; i < DQ; ++i) r[DH + DK + i] = to_bf16(biases[i]);
            source.bias(l, kV, biases.data());
            for (size_t i = 0; i < DK; ++i) r[DH + DK + DQ + i] = to_bf16(biases[i]);
            source.bias(l, kK, m.bk.data() + l * DK);
            m.rope[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        m.all.push_back({static_cast<uint32_t>(l), static_cast<uint32_t>(l)});
    }
    m.x = make_bo(m.dev, D * 2);
    m.bytes += kBoAlign;
    if (head) {
        const Placed& p = m.mat[kHead];
        m.head_w = make_bo(m.dev, p.bytes);
        m.final_norm = make_bo(m.dev, D * 2);
        m.logits = make_bo(m.dev, vocab_padded * 2);
        m.bytes += round_up(p.bytes, kBoAlign) + kBoAlign + round_up(vocab_padded * 2, kBoAlign);
        uint8_t* base = m.head_w.map<uint8_t*>();
        pool.run(p.out / kRows, [&](size_t R) {
            for (size_t C = 0; C < p.in / kCols; ++C) source.block(0, kHead, p.format, R, C, base + p.at(R, C));
        });
        m.head_w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        source.norm(0, Source::kFinal, m.final_norm.map<uint16_t*>());
        m.final_norm.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        sequence::head(m.seq, lay);
        m.write(m.head_instr);
        m.head_run = m.make_run(m.head_instr, {&m.logits, &m.head_w, &m.x, &m.final_norm});
    }
}

Model::~Model() {
    npu_lock lock;
    {
        std::lock_guard<std::mutex> guard(impl_->shelf->mu);
        impl_->shelf->open = false;
        impl_->shelf->free.clear();
    }
    impl_.reset();
}

const Shape& Model::shape() const { return impl_->shape; }
const std::string& Model::name() const { return impl_->name; }
bool Model::has_head() const { return impl_->head; }
size_t Model::bytes() const { return impl_->bytes; }

std::shared_ptr<Model::Cache> Model::make_cache(size_t rows, size_t slots) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> guard(m.mu);
    npu_lock npu;                                 // buffers are made, and a shelved cache's may be made anew
    if (slots == 0) slots = m.shape.layers;
    std::unique_ptr<Stored> s;
    {
        std::lock_guard<std::mutex> lock(m.shelf->mu);
        for (auto it = m.shelf->free.begin(); it != m.shelf->free.end(); ++it)
            if ((*it)->kv.size() == slots) {
                s = std::move(*it);
                m.shelf->free.erase(it);
                break;
            }
    }
    if (s) {
        // one of an earlier sequence: its rows are no longer rows, and what the attention reads past the new ones is
        // zeroed as they come (make_room)
        s->rows = 0;
        s->zero_lo = s->zero_hi = 0;
        s->id = m.next_id++;
        m.reserve(*s, rows);
    } else {
        s = m.make_stored(rows, slots);
    }
    return std::make_shared<Cache>(std::move(s), m.shelf);
}

size_t Model::rows(const Cache& c) const { return c.stored().rows; }

void Model::truncate(Cache& cache, size_t n) {
    Stored& c = cache.stored();
    if (n >= c.rows) return;
    c.rows = n;
    c.zero_lo = c.zero_hi = 0;
}

void Model::load(Cache& cache, const std::vector<cpu_text::avector<uint16_t>>& k, const std::vector<cpu_text::avector<uint16_t>>& v,
                 size_t cap, size_t from, size_t to) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> guard(m.mu);
    Stored& c = cache.stored();
    const size_t layers = m.shape.layers;
    if (from > c.rows || to < from || to > cap || k.size() != layers || v.size() != layers || c.kv.size() != layers)
        throw std::runtime_error(m.name + ": rows for the NPU's cache that are not its next");
    if (to == from) return;
    const auto t0 = clock_type::now();
    npu_lock lock;
    c.rows = from;
    m.reserve(c, to);
    const sequence::Stripes s(static_cast<uint32_t>(c.cap), m.lay.DK);
    const size_t KV = m.shape.kv_heads, hd = m.shape.head_dim, half = KV / 2, rep = m.shape.kv_repeat, hh = hd / 2;
    const bool pairs = m.shape.rope_pairs;
    m.pool.run(layers, [&](size_t l) {
        xrt::bo& bo = c.kv[l];
        uint16_t* kv = bo.map<uint16_t*>();
        const size_t at = from * s.stride, n = (to - from) * s.stride * 2;
        for (uint32_t stripe : {s.k0, s.k1, s.v0, s.v1}) bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, n, (stripe + at) * 2);
        const int8_t* sh = m.shifted[l] ? m.shift.data() + l * hh : nullptr;
        const float* bkl = m.lay.bias ? m.bk.data() + l * m.lay.DK : nullptr;
        for (size_t h = 0; h < KV; ++h) {
            const uint16_t* ks = k[l].data() + (h / rep * cap + from) * hd;
            const uint16_t* vs = v[l].data() + (h / rep * cap + from) * hd;
            uint16_t* kd = kv + (h < half ? s.k0 : s.k1) + at + (h % half) * hd;
            uint16_t* vd = kv + (h < half ? s.v0 : s.v1) + at + (h % half) * hd;
            for (size_t j = 0; j < to - from; ++j) {
                if (!pairs && !sh && !bkl) {
                    std::memcpy(kd + j * s.stride, ks + j * hd, hd * 2);
                } else {
                    // the host's pairs (2 i, 2 i + 1) are the program's halves (i, i + half); the keys here are
                    // without the k bias, and divided by their pair's power of two
                    for (size_t i = 0; i < hh; ++i) {
                        const int by = sh ? -sh[i] : 0;
                        uint16_t a = ks[j * hd + (pairs ? 2 * i : i)], b = ks[j * hd + (pairs ? 2 * i + 1 : hh + i)];
                        if (bkl) {
                            a = to_bf16(bf16_to_f32(a) - bkl[h * hd + i]);
                            b = to_bf16(bf16_to_f32(b) - bkl[h * hd + hh + i]);
                        }
                        kd[j * s.stride + i] = scale_bf16(a, by);
                        kd[j * s.stride + hh + i] = scale_bf16(b, by);
                    }
                }
                std::memcpy(vd + j * s.stride, vs + j * hd, hd * 2);
            }
        }
        for (uint32_t stripe : {s.k0, s.k1, s.v0, s.v1}) bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, n, (stripe + at) * 2);
    });
    c.rows = to;
    c.dirty = std::max(c.dirty, to);
    c.zero_lo = c.zero_hi = 0;
    times.rows += ms_since(t0);
}

void Model::fetch(Cache& cache, std::vector<cpu_text::avector<uint16_t>>& k, std::vector<cpu_text::avector<uint16_t>>& v, size_t cap,
                  size_t from, size_t to) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> guard(m.mu);
    Stored& c = cache.stored();
    const size_t layers = m.shape.layers;
    if (to > c.rows || to < from || to > cap || k.size() != layers || v.size() != layers || c.kv.size() != layers)
        throw std::runtime_error(m.name + ": rows asked of the NPU's cache that it does not hold");
    if (to == from) return;
    const auto t0 = clock_type::now();
    npu_lock lock;
    const sequence::Stripes s(static_cast<uint32_t>(c.cap), m.lay.DK);
    const size_t KV = m.shape.kv_heads, hd = m.shape.head_dim, half = KV / 2, rep = m.shape.kv_repeat, hh = hd / 2;
    const bool pairs = m.shape.rope_pairs;
    m.pool.run(layers, [&](size_t l) {
        xrt::bo& bo = c.kv[l];
        const uint16_t* kv = bo.map<const uint16_t*>();
        const size_t at = from * s.stride, n = (to - from) * s.stride * 2;
        for (uint32_t stripe : {s.k0, s.k1, s.v0, s.v1}) bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, n, (stripe + at) * 2);
        const int8_t* sh = m.shifted[l] ? m.shift.data() + l * hh : nullptr;
        const float* bkl = m.lay.bias ? m.bk.data() + l * m.lay.DK : nullptr;
        // a host head is the first of its copies here
        for (size_t h = 0; h < KV; h += rep) {
            uint16_t* kd = k[l].data() + (h / rep * cap + from) * hd;
            uint16_t* vd = v[l].data() + (h / rep * cap + from) * hd;
            const uint16_t* ks = kv + (h < half ? s.k0 : s.k1) + at + (h % half) * hd;
            const uint16_t* vs = kv + (h < half ? s.v0 : s.v1) + at + (h % half) * hd;
            for (size_t j = 0; j < to - from; ++j) {
                if (!pairs && !sh && !bkl) {
                    std::memcpy(kd + j * hd, ks + j * s.stride, hd * 2);
                } else {
                    for (size_t i = 0; i < hh; ++i) {
                        const int by = sh ? sh[i] : 0;
                        uint16_t a = scale_bf16(ks[j * s.stride + i], by), b = scale_bf16(ks[j * s.stride + hh + i], by);
                        if (bkl) {
                            a = to_bf16(bf16_to_f32(a) + bkl[h * hd + i]);
                            b = to_bf16(bf16_to_f32(b) + bkl[h * hd + hh + i]);
                        }
                        kd[j * hd + (pairs ? 2 * i : i)] = a;
                        kd[j * hd + (pairs ? 2 * i + 1 : hh + i)] = b;
                    }
                }
                std::memcpy(vd + j * hd, vs + j * s.stride, hd * 2);
            }
        }
    });
    times.rows += ms_since(t0);
}

void Model::step(Cache& cache, const float* x, float* logits, float* x_out) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> guard(m.mu);
    if (logits && !m.head) throw std::runtime_error(m.name + ": the head does not run on the NPU");
    Stored& c = cache.stored();
    if (c.kv.size() != m.shape.layers) throw std::runtime_error(m.name + ": the cache is not one of a slot per layer");
    const size_t D = m.shape.dim;
    npu_lock lock;
    auto t = clock_type::now();
    m.make_room(c);
    const size_t L = c.rows + 1;
    Ready& r = c.ready;
    m.prepare(r, c, L, m.all);
    m.set_position(c.rows, m.all);
    uint16_t* xb = m.x.map<uint16_t*>();
    for (size_t i = 0; i < D; ++i) xb[i] = to_bf16(x[i]);
    m.x.sync(XCL_BO_SYNC_BO_TO_DEVICE, D * 2, 0);
    times.prepare += ms_since(t);
    t = clock_type::now();
    r.list->execute();
    m.wait(*r.list, "a token's layers");
    times.layers += ms_since(t);
    c.rows = L;
    c.dirty = std::max(c.dirty, L);
    if (logits) {
        t = clock_type::now();
        m.head_run->start();
        try {
            if (m.head_run->wait2(kTimeout) == std::cv_status::timeout) throw std::runtime_error(m.name + ": the head did not end on the NPU");
        } catch (const xrt::run::command_error& e) {
            throw std::runtime_error(m.name + ": the head failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
        }
        m.logits.sync(XCL_BO_SYNC_BO_FROM_DEVICE, m.shape.vocab * 2, 0);
        const uint16_t* lb = m.logits.map<const uint16_t*>();
        for (size_t i = 0; i < m.shape.vocab; ++i) logits[i] = bf16_to_f32(lb[i]);
        times.head += ms_since(t);
    }
    if (x_out) {
        m.x.sync(XCL_BO_SYNC_BO_FROM_DEVICE, D * 2, 0);
        for (size_t i = 0; i < D; ++i) x_out[i] = bf16_to_f32(xb[i]);
    }
    ++times.steps;
}

void Model::run_layers(Cache& cache, const uint16_t* x, uint16_t* y, size_t first, size_t count) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> guard(m.mu);
    if (first + count > m.shape.layers || count == 0) throw std::runtime_error(m.name + ": no such layers");
    Stored& c = cache.stored();
    if (c.kv.size() != m.shape.layers) throw std::runtime_error(m.name + ": the cache is not one of a slot per layer");
    const size_t D = m.shape.dim;
    std::vector<Visit> visits;
    for (size_t l = first; l < first + count; ++l) visits.push_back({static_cast<uint32_t>(l), static_cast<uint32_t>(l)});
    npu_lock lock;
    m.make_room(c);
    const size_t L = c.rows + 1;
    Ready& r = c.ready;
    m.prepare(r, c, L, visits);
    m.set_position(c.rows, visits);
    uint16_t* xb = m.x.map<uint16_t*>();
    std::memcpy(xb, x, D * 2);
    m.x.sync(XCL_BO_SYNC_BO_TO_DEVICE, D * 2, 0);
    r.list->execute();
    m.wait(*r.list, "a layer");
    r.valid = false;
    c.dirty = std::max(c.dirty, L);
    c.zero_lo = c.zero_hi = 0;
    m.x.sync(XCL_BO_SYNC_BO_FROM_DEVICE, D * 2, 0);
    std::memcpy(y, xb, D * 2);
}

void Model::run_head(const uint16_t* x, float* logits) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> guard(m.mu);
    if (!m.head) throw std::runtime_error(m.name + ": the head does not run on the NPU");
    const size_t D = m.shape.dim;
    npu_lock lock;
    const auto t = clock_type::now();
    std::memcpy(m.x.map<void*>(), x, D * 2);
    m.x.sync(XCL_BO_SYNC_BO_TO_DEVICE, D * 2, 0);
    m.head_run->start();
    try {
        if (m.head_run->wait2(kTimeout) == std::cv_status::timeout) throw std::runtime_error(m.name + ": the head did not end on the NPU");
    } catch (const xrt::run::command_error& e) {
        throw std::runtime_error(m.name + ": the head failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
    }
    m.logits.sync(XCL_BO_SYNC_BO_FROM_DEVICE, m.shape.vocab * 2, 0);
    const uint16_t* lb = m.logits.map<const uint16_t*>();
    for (size_t i = 0; i < m.shape.vocab; ++i) logits[i] = bf16_to_f32(lb[i]);
    times.head += ms_since(t);
}

void Model::warm() {
    const std::shared_ptr<Cache> cache = make_cache(1);
    const std::vector<float> x(impl_->shape.dim, 1.f);
    std::vector<float> logits(impl_->head ? impl_->shape.vocab : 0);
    step(*cache, x.data(), impl_->head ? logits.data() : nullptr, nullptr);
    times = Times{};
}

void Model::read_row(Cache& cache, size_t layer, size_t row, uint16_t* k, uint16_t* v) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> guard(m.mu);
    Stored& c = cache.stored();
    if (layer >= c.kv.size() || row >= c.cap) throw std::runtime_error(m.name + ": no such row");
    const sequence::Stripes s(static_cast<uint32_t>(c.cap), m.lay.DK);
    xrt::bo& bo = c.kv[layer];
    bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t* kv = bo.map<const uint16_t*>();
    const size_t at = row * s.stride;
    std::memcpy(k, kv + s.k0 + at, s.stride * 2);
    std::memcpy(k + s.stride, kv + s.k1 + at, s.stride * 2);
    std::memcpy(v, kv + s.v0 + at, s.stride * 2);
    std::memcpy(v + s.stride, kv + s.v1 + at, s.stride * 2);
    if (layer < m.shifted.size() && m.shifted[layer]) {
        // the keys as the model has them
        const size_t hd = m.shape.head_dim, hh = hd / 2;
        const int8_t* sh = m.shift.data() + layer * hh;
        for (size_t i = 0; i < 2 * s.stride; ++i) k[i] = scale_bf16(k[i], sh[i % hh]);
    }
}

// ---------------------------------------------------------------------------------------------------- the hook

std::string refusal(const Model& model, const cpu_decoder::Dims& d) {
    const Shape& s = model.shape();
    if (d.gpt2 || d.lowrank) return "its layers are not Qwen3's";
    if (d.bidirectional) return "its rows are not causal";
    if (d.layers != s.layers || d.dim != s.dim || d.ffn != s.ffn || d.heads != s.heads || d.kv_heads * s.kv_repeat != s.kv_heads ||
        d.head_dim != s.head_dim || d.rope_pairs != s.rope_pairs)
        return "its shape is not the program's";
    if (d.eps != s.eps) return "its norm epsilon is not the program's";
    return "";
}

namespace {

// A KvCache's rows in a model's cache
struct Rows final : cpu_decoder::KvRows {
    std::shared_ptr<Model> model;
    std::shared_ptr<Model::Cache> cache;
    void fetch(cpu_decoder::KvCache& c, size_t from, size_t to) override { model->fetch(*cache, c.k, c.v, c.cap, from, to); }
};

// STRIXFLOW_NPU_LM_CHECK: every step runs on the NPU and on the CPU, and the CPU's is the result, so the sequence is
// the one the CPU path makes and the NPU's rows are compared on it step by step (its cache holds its own rows). The
// sums are said when the decoder goes.
struct Check {
    std::shared_ptr<Model> model;
    bool inside = false;                          // the CPU's step of the row that is being compared
    size_t steps = 0, tokens = 0, same = 0;
    double row_cos = 0, row_low = 1, logit_cos = 0, logit_low = 1, kl = 0;

    static double cosine(const float* a, const float* b, size_t n) {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < n; ++i) ab += static_cast<double>(a[i]) * b[i], aa += static_cast<double>(a[i]) * a[i], bb += static_cast<double>(b[i]) * b[i];
        return ab / std::max(std::sqrt(aa * bb), 1e-300);
    }
    void row(const float* npu, const float* cpu, size_t n) {
        const double c = cosine(npu, cpu, n);
        ++steps;
        row_cos += c;
        row_low = std::min(row_low, c);
    }
    // The logits of a row: the same first token or not, and KL(CPU || NPU). A logit that is exactly 0 is a padded
    // row's of the head and not a token.
    void logits(const float* npu, const float* cpu, size_t n) {
        size_t a = n, b = n;
        double ma = -1e300, mb = -1e300;
        for (size_t i = 0; i < n; ++i) {
            if (cpu[i] == 0.f && npu[i] == 0.f) continue;
            if (npu[i] > ma) ma = npu[i], a = i;
            if (cpu[i] > mb) mb = cpu[i], b = i;
        }
        if (a == n || b == n) return;
        double za = 0, zb = 0;
        for (size_t i = 0; i < n; ++i) {
            if (cpu[i] == 0.f && npu[i] == 0.f) continue;
            za += std::exp(npu[i] - ma), zb += std::exp(cpu[i] - mb);
        }
        double d = 0;
        for (size_t i = 0; i < n; ++i) {
            if (cpu[i] == 0.f && npu[i] == 0.f) continue;
            const double lp = cpu[i] - mb - std::log(zb), lq = npu[i] - ma - std::log(za);
            d += std::exp(lp) * (lp - lq);
        }
        const double c = cosine(npu, cpu, n);
        ++tokens;
        same += a == b;
        logit_cos += c;
        logit_low = std::min(logit_low, c);
        kl += d;
    }
    ~Check() {
        if (steps == 0) return;
        std::fprintf(stderr, "  check npu_lm: %s on %s: %zu steps beside the CPU's: rows' cosine %.5f (lowest %.5f)", model->label.c_str(),
                     model->name().c_str(), steps, row_cos / static_cast<double>(steps), row_low);
        if (tokens)
            std::fprintf(stderr, "; the same first token in %zu of %zu (%.1f %%), logits' cosine %.5f (lowest %.5f), KL %.4f nats", same, tokens,
                         100.0 * static_cast<double>(same) / static_cast<double>(tokens), logit_cos / static_cast<double>(tokens), logit_low,
                         kl / static_cast<double>(tokens));
        std::fprintf(stderr, "\n");
    }
};

}  // namespace

void attach(cpu_decoder::Decoder& dec, std::shared_ptr<Model> model) {
    const std::string why = refusal(*model, dec.weights().d);
    if (!why.empty()) throw std::runtime_error("npu_lm: the decoder cannot step on the NPU: " + why);
    auto broken = std::make_shared<bool>(false);
    std::shared_ptr<Check> check;
    if (checking()) {
        check = std::make_shared<Check>();
        check->model = model;
    }
    dec.step = [model, broken, check, &dec](cpu_decoder::KvCache& c, float* x, float* logits) -> bool {
        const cpu_decoder::Weights& w = dec.weights();
        const cpu_decoder::Dims& d = w.d;
        if (*broken || c.base != 0 || c.heads != d.kv_heads || c.hd != d.head_dim || c.k.size() != d.layers) return false;
        // the program's rows see every key there is: with a window while it holds them all, then the CPU goes on
        if (d.window != 0 && c.len >= d.window) return false;
        // A sequence's first rows are the host's. Every later row reads them, and the program's arithmetic shows most in
        // them: as steps on the NPU their logits' cosine to float32 was 0.77 to 0.99 (0.998 on average for the rows
        // after), and with rows 0 and 1 from the NPU every later row was worse (the README has the numbers).
        if (c.len < kHostRows) return false;
        if (check && check->inside) return false;
        const bool npu_head = logits != nullptr && model->has_head();
        const size_t D = d.dim, V = model->shape().vocab;
        // check: the NPU's step on a copy of the row
        std::vector<float> xn, ln;
        if (check) {
            xn.assign(x, x + D);
            if (npu_head) ln.resize(std::max(V, w.head.out));
        }
        float* xs = check ? xn.data() : x;
        float* ls = check ? ln.data() : logits;
        try {
            std::shared_ptr<Rows> rows = std::dynamic_pointer_cast<Rows>(c.elsewhere);
            if (!rows || rows->model != model) {
                c.sync();
                rows = std::make_shared<Rows>();
                rows->model = model;
                rows->cache = model->make_cache(c.len + 1);
                c.elsewhere = rows;
                c.device_rows = 0;
            }
            Model::Cache& dc = *rows->cache;
            // the rows the NPU's cache lacks are the host's (the prompt's); rows it has past the cache's are no more
            c.device_rows = std::min({c.device_rows, c.len, model->rows(dc)});
            model->truncate(dc, c.device_rows);
            if (c.device_rows < c.len) {
                if (c.host_rows < c.len) throw std::runtime_error("rows that neither the host nor the NPU holds");
                model->load(dc, c.k, c.v, c.cap, c.device_rows, c.len);
            }
            c.device_rows = c.len;
            // the host's arrays have room for the row too: whoever reads them later fetches it there
            c.reserve(c.len + 1);
            model->step(dc, xs, npu_head ? ls : nullptr, xs);
        } catch (const std::exception& e) {
            // the CPU's step fetches the rows the NPU's cache holds and runs this row again
            std::fprintf(stderr, "StrixFlow: a token step failed on the NPU (%s); the steps run on the CPU from here\n", e.what());
            *broken = true;
            return false;
        }
        if (check) {
            // the CPU's step is the result; the NPU's cache keeps the row it made
            check->inside = true;
            try {
                dec.forward(c, x, 1, logits);
            } catch (...) {
                check->inside = false;
                throw;
            }
            check->inside = false;
            c.device_rows = c.len;
            if (npu_head) {
                cpu_text::rms_row(xs, xs, D, w.norm.data(), d.eps);
                check->row(xs, x, D);
                check->logits(ls, logits, V);
            } else if (w.head.out != 0) {
                // the decoder's head of both rows (a head of the engine's own is not known here)
                std::vector<float> lc(w.head.out), xc(x, x + D);
                ln.resize(w.head.out);
                if (logits) std::copy_n(logits, w.head.out, lc.begin());
                else dec.head_rows(xc.data(), 1, lc.data());
                if (!logits) check->row(xs, x, D);
                dec.head_rows(xs, 1, ln.data());
                if (logits) check->row(xs, x, D);
                // a head of several vocabularies side by side is sampled one by one: each is compared by itself
                const size_t groups = model->head_groups != 0 && w.head.out % model->head_groups == 0 ? model->head_groups : 1;
                for (size_t g = 0, n = w.head.out / groups; g < groups; ++g) check->logits(ln.data() + g * n, lc.data() + g * n, n);
            } else {
                check->row(xs, x, D);
            }
            return true;
        }
        c.host_rows = std::min(c.host_rows, c.len);
        ++c.len;
        c.device_rows = c.len;
        if (!logits) return true;
        if (npu_head) {
            // as forward() leaves it: the row after the final norm, and zeros for a padded head's logits past the vocabulary
            cpu_text::rms_row(x, x, D, w.norm.data(), d.eps);
            if (w.head.out > V) std::fill(logits + V, logits + w.head.out, 0.f);
        } else {
            dec.head_rows(x, 1, logits);
        }
        return true;
    };
}

std::shared_ptr<Model> attach(cpu_decoder::Decoder& dec, const Program& program, const flm_rt::device* device, cpu_text::Pool& pool,
                              bool head) {
    const Shape shape = shape_of(dec, program);
    const std::unique_ptr<Source> source = weights_source(dec.weights(), shape);
    auto model = std::make_shared<Model>(program, shape, *source, device, pool, head);
    attach(dec, model);
    return model;
}

}  // namespace open_diffusion::npu_lm

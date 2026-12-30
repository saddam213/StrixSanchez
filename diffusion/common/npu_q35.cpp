// A Qwen3.5 language model's token step on the NPU (npu_q35.hpp).
//
// The instruction sequences (namespace sequence below) are ported from FastFlowLM's engine of this program,
// flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_npu_sequence.cpp, in its QWEN35_DSEQ_V1 order (every transfer
// waited where it is issued):
//
//     Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
//
// What we changed: the sizes are those of the shape given, every matrix's place is the buffer's of this file, the
// cache's capacity is an argument of the attention sequence, and a sequence goes to the program's kernel as its
// instruction buffer (rewritten for each length) where FastFlowLM assembles a program per length.
#include "npu_q35.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <map>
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

#include "npu_lm.hpp"
#include "npu_lock.hpp"

namespace open_diffusion::npu_q35 {

namespace {

using cpu_text::bf16_to_f32;
using cpu_text::to_bf16;
using clock_type = std::chrono::steady_clock;

double ms_since(clock_type::time_point t) { return std::chrono::duration<double, std::milli>(clock_type::now() - t).count(); }

constexpr size_t kRows = 32, kCols = 256;                   // a weight block
constexpr size_t kBlock = 8704;                             // its bytes: a bf16 scale per row and 32 inputs, the int8 values
constexpr size_t kChunk = 16;                               // the attention reads the cache in chunks of rows
constexpr size_t kSlice = 512;                              // up and gate alternate in slices of outputs
constexpr size_t kMinRows = 256;                            // a cache's smallest capacity
constexpr size_t kBoAlign = size_t(1) << 20;
constexpr size_t kNoRow = SIZE_MAX;
constexpr auto kTimeout = std::chrono::milliseconds(30000);

size_t round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }

// ---------------------------------------------------------------------------------------------------- sequences

namespace sequence {

// The program's tiles: the shim tiles of the hidden row, the attention's cache, the DeltaNet's state, its convolution
// and decay, the weights; the cores that read the context length.
constexpr npu_tiles kXyr = IT2, kAttn = IT3, kState = IT4, kConv = IT5;
constexpr npu_tiles kMvm[4] = {IT0, IT1, IT6, IT7};
constexpr npu_tiles kAttnQk[2] = {CT03, CT23};
constexpr npu_tiles kAttnKv[2] = {CT13, CT33};

// A layer run's arguments
constexpr int kArgXy = 0, kArgProj = 1, kArgRms = 2, kArgAux = 3, kArgState = 4;

// A matrix in its buffer, in bf16 elements as the transfers count: where it starts and one band of 32 outputs.
struct Band {
    uint32_t offset = 0, row = 0;
};

struct Layout {
    uint32_t D = 0, DH = 0, DQ = 0, DK = 0, F = 0, rot = 0;       // the attention layer
    uint32_t C = 0, LDV = 0;                                      // the DeltaNet layer: channels, value width
    uint32_t rtp_qk = 0, rtp_kv = 0;
    Band k, q, gate, o, upgate, down;                             // an attention layer's buffer (k: K, then V)
    Band qkv, z, out, lupgate, ldown;                             // a DeltaNet layer's
    uint32_t conv_w = 0;                                          // the conv's weights, the DeltaNet norm, a | dt
    uint32_t ab_offset = 0, ab_len = 0;                           // alpha's and beta's blocks after them
    uint32_t tail = 0, s_len = 0;                                 // a DeltaNet state: the conv's rows, then S
};

// A matrix of Dout outputs to the projection cores: 16 bands of 32 outputs a round, two pairs of bands a shim tile
void move_weights(npu_sequence& seq, uint32_t Dout, const Band& w) {
    const uint32_t columns = 4, cores = columns * 4;
    if (Dout == 0 || Dout % (kRows * cores) != 0) throw std::runtime_error("a matrix's outputs are not a multiple of 512");
    for (uint32_t round = 0; round < Dout / kRows / cores; round++) {
        const uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++) {
            seq.npu_dma_memcpy_nd(2, kArgProj, MM2S, kMvm[col], static_cast<npu_bd_id>(bd_1 + bd_offset), it_channel_0,
                                  {0, 0, 0, (round * cores + col * 4) * w.row + w.offset}, {1, 1, 1, 2 * w.row}, {0, 0, 0, 1}, -1, 0,
                                  true, aggressive_cache);
            seq.npu_dma_memcpy_nd(2, kArgProj, MM2S, kMvm[col], static_cast<npu_bd_id>(bd_2 + bd_offset), it_channel_1,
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

void send_rms_weights(npu_sequence& seq, const Layout& l) {
    seq.npu_dma_memcpy_nd(2, kArgRms, MM2S, kXyr, bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.D * 2}, {0, 0, 0, 1}, 0, 0, false,
                          aggressive_cache);
}

// The context length L (the new row included), for a token's attention layers: written once, at the head of a runlist
void context(npu_sequence& seq, const Layout& l, uint32_t L) {
    seq.clear_cmds();
    for (int i = 0; i < 2; i++) {
        seq.rtp_write(kAttnQk[i], l.rtp_qk, L);
        seq.rtp_write(kAttnKv[i], l.rtp_kv, L);
    }
    seq.cmds2seq();
}

// The attention layer of a period, at context length L in a cache of `cap` rows: the hidden row is the array's (the
// DeltaNet layer before it left it there) and the period's output row comes back
void attention(npu_sequence& seq, const Layout& l, uint32_t cap, uint32_t L) {
    seq.clear_cmds();
    send_rms_weights(seq, l);
    // cos | sin of the row's position, the q and k norms
    seq.npu_dma_memcpy_nd(2, kArgAux, MM2S, kXyr, bd_2, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, l.rot + 2 * l.DH}, {0, 0, 0, 1}, 1, 0, true,
                          no_cache);
    seq.npu_dma_wait(kXyr, MM2S, it_channel_0);
    // receive y
    seq.npu_dma_memcpy_nd(2, kArgXy, S2MM, kXyr, bd_10, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.D}, {0, 0, 0, 1}, -1, 0, true);
    // the new row's key and value into the cache (row L - 1), and the weights that make them
    const uint32_t at = (L - 1) * l.DK, v0 = cap * l.DK;
    seq.npu_dma_memcpy_nd(2, kArgState, S2MM, kAttn, bd_0, it_channel_0, {0, 0, 0, at}, {1, 1, 1, l.DK}, {0, 0, 0, 1}, -1, 0, true);
    seq.npu_dma_memcpy_nd(2, kArgState, S2MM, kAttn, bd_1, it_channel_0, {0, 0, 0, at + v0}, {1, 1, 1, l.DK}, {0, 0, 0, 1}, -1, 0, true);
    move_weights(seq, 2 * l.DK, l.k);
    move_weights(seq, l.DQ, l.q);
    // the cache's L rows, in whole chunks, to the attention: the keys once the new key is in, then the values
    const uint32_t n = static_cast<uint32_t>(round_up(L, kChunk)) * l.DK;
    seq.npu_dma_wait(kAttn, S2MM, it_channel_0);
    seq.npu_dma_memcpy_nd(2, kArgState, MM2S, kAttn, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, n}, {0, 0, 0, 1}, -1, 0, false,
                          aggressive_cache);
    seq.npu_dma_wait(kAttn, S2MM, it_channel_0);
    seq.npu_dma_memcpy_nd(2, kArgState, MM2S, kAttn, bd_1, it_channel_1, {0, 0, 0, v0}, {1, 1, 1, n}, {0, 0, 0, 1}, -1, 0, false,
                          aggressive_cache);
    move_weights(seq, l.DQ, l.gate);
    move_weights(seq, l.D, l.o);
    move_weights(seq, 2 * l.F, l.upgate);             // up and gate alternate in one band
    move_weights(seq, l.D, l.down);
    seq.npu_dma_wait(kXyr, S2MM, it_channel_1);
    seq.cmds2seq();
}

// A DeltaNet layer; the first of a period takes the hidden row from the host
void delta(npu_sequence& seq, const Layout& l, bool first) {
    seq.clear_cmds();
    if (first)
        seq.npu_dma_memcpy_nd(2, kArgXy, MM2S, kXyr, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, l.D}, {0, 0, 0, 1}, 0, 0, false,
                              aggressive_cache);
    send_rms_weights(seq, l);
    // the convolution's weights, the DeltaNet norm, a | dt
    seq.npu_dma_memcpy_nd(2, kArgAux, MM2S, kConv, bd_2, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.conv_w}, {0, 0, 0, 1}, -1, 0, true,
                          no_cache);
    seq.npu_dma_wait(kConv, MM2S, it_channel_1);
    // the convolution's last rows
    seq.npu_dma_memcpy_nd(2, kArgState, MM2S, kConv, bd_2, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.tail}, {0, 0, 0, 1}, -1, 0, true,
                          no_cache);
    seq.npu_dma_wait(kConv, MM2S, it_channel_1);
    // alpha's and beta's weights
    seq.npu_dma_memcpy_nd(2, kArgAux, MM2S, kConv, bd_13, it_channel_0, {0, 0, 0, l.ab_offset}, {1, 1, 1, l.ab_len}, {0, 0, 0, 1}, -1, 0,
                          true, aggressive_cache);
    seq.npu_dma_wait(kConv, MM2S, it_channel_0);
    move_weights(seq, l.C, l.qkv);
    // the convolution's rows back, the new row the last
    seq.npu_dma_memcpy_nd(2, kArgState, S2MM, kConv, bd_2, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, l.tail}, {0, 0, 0, 1}, -1, 0, true,
                          no_cache);
    seq.npu_dma_wait(kConv, S2MM, it_channel_1);
    // the recurrent state in, and back to the same place
    seq.npu_dma_memcpy_nd(2, kArgState, MM2S, kState, bd_2, it_channel_0, {0, 0, 0, l.tail}, {1, 1, 1, l.s_len}, {0, 0, 0, 1}, -1, 0,
                          false, aggressive_cache);
    seq.npu_dma_memcpy_nd(2, kArgState, S2MM, kState, bd_3, it_channel_0, {0, 0, 0, l.tail}, {1, 1, 1, l.s_len}, {0, 0, 0, 1}, -1, 0,
                          false, no_cache);
    move_weights(seq, l.LDV, l.z);
    move_weights(seq, l.D, l.out);
    move_weights(seq, 2 * l.F, l.lupgate);
    move_weights(seq, l.D, l.ldown);
    seq.cmds2seq();
}

}  // namespace sequence

// ---------------------------------------------------------------------------------------------------- the weights

// Where a matrix is in its buffer: bands of 32 outputs in pairs (block C of the pair's first band, of its second,
// block C + 1 of the first, ...).
struct Placed {
    size_t offset = 0, out = 0, in = 0, row = 0, bytes = 0;

    Placed() = default;
    Placed(size_t out_, size_t in_) : out(out_), in(in_) {
        if (in % kCols != 0 || out % (2 * kRows) != 0)
            throw std::runtime_error("a matrix of " + std::to_string(out) + " x " + std::to_string(in) + " does not fit the program's blocks");
        row = in / kCols * kBlock;
        bytes = out / kRows * row;
    }
    size_t at(size_t R, size_t C) const { return R / 2 * 2 * row + C * 2 * kBlock + R % 2 * kBlock; }
    sequence::Band band() const { return {static_cast<uint32_t>(offset / 2), static_cast<uint32_t>(row / 2)}; }
};

xrt::bo make_bo(xrt::device& dev, size_t bytes) {
    const size_t padded = round_up(std::max<size_t>(bytes, 1), kBoAlign);
    xrt::bo bo = xrt::ext::bo(dev, padded);
    std::memset(bo.map<void*>(), 0, padded);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return bo;
}

// A sequence in the NPU's memory
struct Instr {
    std::optional<xrt::bo> bo;
    size_t cap = 0, words = 0;
};

// The runs of some slots as one list
struct Segment {
    std::vector<xrt::run> runs;
    std::optional<xrt::runlist> list;
};

}  // namespace

// A sequence's states: a buffer a slot
class Model::State {
public:
    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    // Its buffers and runs go under the lock, as they were made: with another process's command in flight the driver
    // timed that command out when a sequence's buffers were freed beside it
    ~State() {
        npu_lock lock;
        segments.clear();
        rtp.bo.reset();
        attn.bo.reset();
        st.clear();
    }

    std::vector<uint32_t> layer_of;
    std::vector<xrt::bo> st;
    size_t cap = 0;                               // rows an attention slot has room for
    Instr rtp, attn;                              // the sequences that depend on the length and the capacity
    size_t rtp_words = 0, attn_words = 0;         // what the segments' runs were made with
    std::map<uint64_t, Segment> segments;         // by first slot and count
};

struct Model::Impl {
    std::string name;
    Dims d;
    cpu_text::Pool& pool;
    sequence::Layout lay;
    std::vector<float> rope_inv;

    xrt::device dev;
    xrt::hw_context ctx;
    std::string kernel_name;
    std::optional<xrt::kernel> kernel;
    std::vector<xrt::bo> w, rms, aux;             // per layer: the matrices, the two norms, the rest
    xrt::bo x;
    npu_sequence seq{device_npu2, false};
    Instr delta_first, delta_next;
    size_t bytes = 0;
    std::mutex mu;
    Times times;

    explicit Impl(cpu_text::Pool& p) : pool(p) {}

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

    xrt::run make_run(const Instr& in, std::initializer_list<xrt::bo*> args) {
        xrt::run run(*kernel);
        run.set_arg(0, 3);
        run.set_arg(1, *in.bo);
        run.set_arg(2, static_cast<int>(in.words));
        int i = 3;
        for (xrt::bo* bo : args) run.set_arg(i++, *bo);
        return run;
    }

    void wait(xrt::runlist& list, const char* what) {
        try {
            if (list.wait(kTimeout) == std::cv_status::timeout)
                throw std::runtime_error(name + ": " + what + " did not end on the NPU in " + std::to_string(kTimeout.count() / 1000) + " s");
        } catch (const xrt::runlist::command_error& e) {
            throw std::runtime_error(name + ": " + what + " failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
        }
    }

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

    bool full_slot(const State& s, size_t slot) const { return d.full(s.layer_of.at(slot)); }
    size_t full_bytes(size_t cap) const { return cap * 2 * lay.DK * 2; }
    size_t delta_bytes() const { return (static_cast<size_t>(lay.tail) + lay.s_len) * 2; }

    // Room for `rows` rows in the attention slots: twice the rows at the least, the rows held copied
    void reserve(State& s, size_t rows) {
        if (rows <= s.cap) return;
        size_t cap = std::max(s.cap, kMinRows);
        while (cap < rows) cap *= 2;
        const size_t old = s.cap;
        pool.run(s.st.size(), [&](size_t i) {
            if (!full_slot(s, i)) return;
            xrt::bo n = make_bo(dev, full_bytes(cap));
            if (old != 0) {
                s.st[i].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                const uint16_t* src = s.st[i].map<const uint16_t*>();
                uint16_t* dst = n.map<uint16_t*>();
                std::memcpy(dst, src, old * lay.DK * 2);
                std::memcpy(dst + cap * lay.DK, src + old * lay.DK, old * lay.DK * 2);
                n.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            }
            s.st[i] = std::move(n);
        });
        s.cap = cap;
        s.segments.clear();
    }

    Segment& segment(State& s, size_t first, size_t count) {
        const uint64_t key = (static_cast<uint64_t>(first) << 32) | count;
        if (s.rtp_words != s.rtp.words || s.attn_words != s.attn.words) {
            s.segments.clear();
            s.rtp_words = s.rtp.words;
            s.attn_words = s.attn.words;
        }
        auto it = s.segments.find(key);
        if (it != s.segments.end()) return it->second;
        Segment& g = s.segments[key];
        g.runs.push_back(make_run(s.rtp, {}));
        for (size_t slot = first; slot < first + count; ++slot) {
            const uint32_t l = s.layer_of[slot];
            const Instr& in = d.full(l) ? s.attn : (slot % d.period == 0 ? delta_first : delta_next);
            g.runs.push_back(make_run(in, {&x, &w.at(l), &rms.at(l), &aux.at(l), &s.st.at(slot)}));
        }
        g.list.emplace(ctx);
        for (xrt::run& run : g.runs) g.list->add(run);
        return g;
    }
};

Model::Model(const Program& program, const Dims& dims, const std::vector<Layer>& layers, std::vector<float> rope_inv,
             const flm_rt::device* device, cpu_text::Pool& pool)
    : impl_(std::make_unique<Impl>(pool)) {
    Impl& m = *impl_;
    m.name = program.name.empty() ? std::string("npu_q35") : program.name;
    m.d = dims;
    const Dims& d = m.d;
    const auto bad = [&](const std::string& what) { return std::runtime_error(m.name + ": " + what); };
    // The program is one shape (models/sf_q35_d2048.h)
    if (d.D != 2048 || d.F != 6144 || d.H != 8 || d.KV != 2 || d.HD != 256 || d.KH != 16 || d.KD != 128 || d.VH != 16 || d.VD != 128 ||
        d.conv != 4 || d.rot != 64 || d.period != 4 || d.eps != 1e-6f)
        throw bad("the model is not the program's shape");
    if (layers.empty() || layers.size() % d.period != 0 || rope_inv.size() != d.rot / 2) throw bad("the model's shape is incomplete");
    if (program.xclbin.empty() || program.rtp_qk == 0 || program.rtp_kv == 0) throw bad("the program is incomplete");
    for (size_t l = 0; l < layers.size(); ++l) {
        const Layer& L = layers[l];
        const bool ok = L.full == d.full(l) && L.in_norm && L.post_norm && L.gate_up && L.down &&
                        (L.full ? (L.qkv && L.o && L.q_norm && L.k_norm) : (L.qkvz && L.ab && L.out && L.conv && L.dt_bias && L.a_exp && L.norm));
        if (!ok) throw bad("layer " + std::to_string(l) + " is not the program's kind");
        for (const cpu_decoder::DLinear* p : {L.gate_up, L.down, L.qkv, L.o, L.qkvz, L.ab, L.out})
            if (p && !p->bias.empty()) throw bad("the layers have biases, which the program does not");
    }
    m.rope_inv = std::move(rope_inv);
    const size_t D = d.D, F = d.F, DH = d.HD, DQ = d.H * DH, DK = d.KV * DH, C = d.channels(), LDV = d.VH * d.VD;
    const size_t VHP = round_up(d.VH, kRows);

    // An attention layer's buffer: K, V, Q, the gate, o, up and gate (alternating in slices), down. A DeltaNet
    // layer's: q | k | v, z, out, up and gate, down.
    Placed aK(DK, D), aV(DK, D), aQ(DQ, D), aG(DQ, D), aO(D, DQ), aUp(F, D), aDown(D, F);
    Placed lQkv(C, D), lZ(LDV, D), lOut(D, LDV), lUp(F, D), lDown(D, F);
    size_t off = 0;
    for (Placed* p : {&aK, &aV, &aQ, &aG, &aO}) {
        p->offset = off;
        off += p->bytes;
    }
    aUp.offset = off;
    off += 2 * aUp.bytes;
    aDown.offset = off;
    const size_t full_bytes = off + aDown.bytes;
    off = 0;
    for (Placed* p : {&lQkv, &lZ, &lOut}) {
        p->offset = off;
        off += p->bytes;
    }
    lUp.offset = off;
    off += 2 * lUp.bytes;
    lDown.offset = off;
    const size_t delta_bytes = off + lDown.bytes;
    // the rest of a DeltaNet layer: the conv's weights [tap][channel], the DeltaNet norm, a | dt (float32, a head
    // padded to 32), then alpha's and beta's blocks
    const size_t conv_w = d.conv * C + d.VD + 2 * VHP * 2;
    const size_t ab_blocks = 2 * (VHP / kRows) * (D / kCols);

    sequence::Layout& lay = m.lay;
    lay.D = static_cast<uint32_t>(D);
    lay.DH = static_cast<uint32_t>(DH);
    lay.DQ = static_cast<uint32_t>(DQ);
    lay.DK = static_cast<uint32_t>(DK);
    lay.F = static_cast<uint32_t>(F);
    lay.rot = static_cast<uint32_t>(d.rot);
    lay.C = static_cast<uint32_t>(C);
    lay.LDV = static_cast<uint32_t>(LDV);
    lay.rtp_qk = program.rtp_qk;
    lay.rtp_kv = program.rtp_kv;
    lay.k = aK.band();
    lay.q = aQ.band();
    lay.gate = aG.band();
    lay.o = aO.band();
    lay.upgate = aUp.band();
    lay.down = aDown.band();
    lay.qkv = lQkv.band();
    lay.z = lZ.band();
    lay.out = lOut.band();
    lay.lupgate = lUp.band();
    lay.ldown = lDown.band();
    lay.conv_w = static_cast<uint32_t>(conv_w);
    lay.ab_offset = static_cast<uint32_t>(conv_w);
    lay.ab_len = static_cast<uint32_t>(ab_blocks * kBlock / 2);
    lay.tail = static_cast<uint32_t>((d.conv - 1) * C);
    lay.s_len = static_cast<uint32_t>(d.VH * d.VD * d.KD * 2);
    try {
        sequence::attention(m.seq, lay, static_cast<uint32_t>(kMinRows), 1);
        sequence::delta(m.seq, lay, true);
    } catch (const std::exception& e) {
        throw bad(e.what());
    }

    // The device, the program's context and the buffers: opened under the lock, as they are closed. The weights are packed
    // without it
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
    sequence::delta(m.seq, lay, true);
    m.write(m.delta_first);
    sequence::delta(m.seq, lay, false);
    m.write(m.delta_next);

    // A matrix's blocks: its output o is row row_of(o) of a Linear (kNoRow: zeros)
    struct Job {
        const cpu_decoder::DLinear* L;
        size_t start;                             // the matrix's (or its slice's) place in the buffer
        const Placed* p;
        size_t R, Rl;                             // the band, and the band within what `start` names
        size_t row0, rows;                        // the Linear's first row of the matrix, the matrix's rows there
        int kind;                                 // 0: rows as they are; 1: a head's q; 2: a head's gate
        bool plain;                               // blocks in plain order (alpha, beta)
    };
    const size_t slice_bands = kSlice / kRows;
    m.w.reserve(layers.size());
    m.rms.reserve(layers.size());
    m.aux.reserve(layers.size());
    for (size_t l = 0; l < layers.size(); ++l) {
        const Layer& L = layers[l];
        const size_t aux_bytes = L.full ? (d.rot + 2 * DH) * 2 : conv_w * 2 + ab_blocks * kBlock;
        m.w.push_back(make_bo(m.dev, L.full ? full_bytes : delta_bytes));
        m.rms.push_back(make_bo(m.dev, 2 * D * 2));
        m.aux.push_back(make_bo(m.dev, aux_bytes));
        m.bytes += round_up(L.full ? full_bytes : delta_bytes, kBoAlign) + kBoAlign + round_up(aux_bytes, kBoAlign);
        std::vector<Job> jobs;
        const auto matrix = [&](const cpu_decoder::DLinear* lin, const Placed& p, size_t row0, int kind) {
            for (size_t R = 0; R < p.out / kRows; ++R) jobs.push_back({lin, p.offset, &p, R, R, row0, p.out, kind, false});
        };
        const auto up_gate = [&](const cpu_decoder::DLinear* lin, const Placed& p) {
            // slice s of up, slice s of gate, slice s + 1 of up, ...; the Linear holds gate's rows, then up's
            const size_t slice_bytes = slice_bands * p.row;
            for (size_t R = 0; R < p.out / kRows; ++R) {
                const size_t s = R / slice_bands;
                jobs.push_back({lin, p.offset + (2 * s) * slice_bytes, &p, R, R % slice_bands, F, F, 0, false});
                jobs.push_back({lin, p.offset + (2 * s + 1) * slice_bytes, &p, R, R % slice_bands, 0, F, 0, false});
            }
        };
        if (L.full) {
            matrix(L.qkv, aK, 2 * DQ, 0);
            matrix(L.qkv, aV, 2 * DQ + DK, 0);
            matrix(L.qkv, aQ, 0, 1);
            matrix(L.qkv, aG, 0, 2);
            matrix(L.o, aO, 0, 0);
            up_gate(L.gate_up, aUp);
            matrix(L.down, aDown, 0, 0);
        } else {
            matrix(L.qkvz, lQkv, 0, 0);
            matrix(L.qkvz, lZ, C, 0);
            matrix(L.out, lOut, 0, 0);
            up_gate(L.gate_up, lUp);
            matrix(L.down, lDown, 0, 0);
        }
        uint8_t* base = m.w[l].map<uint8_t*>();
        const auto pack = [&](const auto& job) {
            pool.run(jobs.size(), job);
        };
        pack([&](size_t j) {
            const Job& job = jobs[j];
            size_t src[kRows];
            for (size_t r = 0; r < kRows; ++r) {
                const size_t o = kRows * job.R + r;
                if (o >= job.rows) {
                    src[r] = kNoRow;
                    continue;
                }
                size_t at = o;
                if (job.kind != 0) at = (o / DH) * 2 * DH + (job.kind == 2 ? DH : 0) + o % DH;
                src[r] = job.row0 + at;
                if (src[r] >= job.L->out) throw std::runtime_error("npu_q35: a Linear is not its matrix's shape");
            }
            for (size_t Cb = 0; Cb < job.p->in / kCols; ++Cb)
                npu_lm::linear_block(*job.L, src, 1.f, Cb, base + job.start + job.p->at(job.Rl, Cb));
        });
        m.w[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        uint16_t* n = m.rms[l].map<uint16_t*>();
        if (L.in_norm->size() != D || L.post_norm->size() != D) throw bad("a norm is not its size");
        for (size_t i = 0; i < D; ++i) {
            n[i] = to_bf16((*L.in_norm)[i]);
            n[D + i] = to_bf16((*L.post_norm)[i]);
        }
        m.rms[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        uint16_t* a = m.aux[l].map<uint16_t*>();
        if (L.full) {
            if (L.q_norm->size() != DH || L.k_norm->size() != DH) throw bad("a norm is not its size");
            for (size_t i = 0; i < DH; ++i) {
                a[d.rot + i] = to_bf16((*L.q_norm)[i]);
                a[d.rot + DH + i] = to_bf16((*L.k_norm)[i]);
            }
        } else {
            if (L.conv->size() != C * d.conv || L.norm->size() != d.VD || L.dt_bias->size() != d.VH || L.a_exp->size() != d.VH)
                throw bad("a DeltaNet layer's vectors are not their sizes");
            for (size_t j = 0; j < d.conv; ++j)
                for (size_t c = 0; c < C; ++c) a[j * C + c] = to_bf16((*L.conv)[c * d.conv + j]);
            for (size_t i = 0; i < d.VD; ++i) a[d.conv * C + i] = to_bf16((*L.norm)[i]);
            // the decay is exp(softplus(alpha + dt) a): a is -exp(A_log)
            float* f = reinterpret_cast<float*>(a + d.conv * C + d.VD);
            for (size_t h = 0; h < VHP; ++h) {
                f[h] = h < d.VH ? -(*L.a_exp)[h] : 0.f;
                f[VHP + h] = h < d.VH ? (*L.dt_bias)[h] : 0.f;
            }
            uint8_t* ab = reinterpret_cast<uint8_t*>(a) + conv_w * 2;
            const size_t per = D / kCols;
            pool.run(2 * per, [&](size_t j) {
                const size_t which = j / per, Cb = j % per;
                size_t src[kRows];
                for (size_t r = 0; r < kRows; ++r) src[r] = r < d.VH ? which * d.VH + r : kNoRow;
                npu_lm::linear_block(*L.ab, src, 1.f, Cb, ab + (which * (VHP / kRows) * per + Cb) * kBlock);
            });
        }
        m.aux[l].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    m.x = make_bo(m.dev, D * 2);
    m.bytes += kBoAlign;
}

Model::~Model() {
    // the context is closed under the lock, as it was opened
    npu_lock lock;
    impl_.reset();
}

const Dims& Model::dims() const { return impl_->d; }
const std::string& Model::name() const { return impl_->name; }
size_t Model::bytes() const { return impl_->bytes; }

Model::Times Model::times() const {
    std::lock_guard<std::mutex> guard(impl_->mu);
    return impl_->times;
}

std::shared_ptr<Model::State> Model::make_state(const std::vector<uint32_t>& layer_of, size_t rows) {
    Impl& m = *impl_;
    if (layer_of.empty() || layer_of.size() % m.d.period != 0) throw std::runtime_error(m.name + ": the slots are not whole periods");
    for (size_t i = 0; i < layer_of.size(); ++i)
        if (layer_of[i] >= m.w.size() || layer_of[i] % m.d.period != i % m.d.period)
            throw std::runtime_error(m.name + ": slot " + std::to_string(i) + " is not its layer's place in a period");
    std::lock_guard<std::mutex> guard(m.mu);
    npu_lock lock;
    auto s = std::make_shared<State>();
    s->layer_of = layer_of;
    s->st.resize(layer_of.size());
    for (size_t i = 0; i < layer_of.size(); ++i)
        if (!m.full_slot(*s, i)) s->st[i] = make_bo(m.dev, m.delta_bytes());
    m.reserve(*s, std::max(rows, kMinRows));
    return s;
}

void Model::run(State& s, size_t first, size_t count, size_t pos, const float* x, float* y) {
    Impl& m = *impl_;
    const Dims& d = m.d;
    if (count == 0 || first % d.period != 0 || count % d.period != 0 || first + count > s.st.size())
        throw std::runtime_error(m.name + ": the slots are not whole periods");
    std::lock_guard<std::mutex> guard(m.mu);
    npu_lock lock;
    const auto t0 = clock_type::now();
    m.reserve(s, pos + 1);
    // cos | sin of the position into the rows of the attention layers that run
    uint16_t cs[256];
    const size_t half = d.rot / 2;
    for (size_t i = 0; i < half; ++i) {
        const double a = static_cast<double>(static_cast<float>(pos) * m.rope_inv[i]);
        cs[i] = to_bf16(static_cast<float>(std::cos(a)));
        cs[half + i] = to_bf16(static_cast<float>(std::sin(a)));
    }
    for (size_t slot = first; slot < first + count; ++slot) {
        if (!m.full_slot(s, slot)) continue;
        xrt::bo& a = m.aux[s.layer_of[slot]];
        std::memcpy(a.map<void*>(), cs, d.rot * 2);
        a.sync(XCL_BO_SYNC_BO_TO_DEVICE, d.rot * 2, 0);
    }
    uint16_t* xb = m.x.map<uint16_t*>();
    for (size_t i = 0; i < d.D; ++i) xb[i] = to_bf16(x[i]);
    m.x.sync(XCL_BO_SYNC_BO_TO_DEVICE, d.D * 2, 0);
    sequence::context(m.seq, m.lay, static_cast<uint32_t>(pos + 1));
    m.write(s.rtp);
    sequence::attention(m.seq, m.lay, static_cast<uint32_t>(s.cap), static_cast<uint32_t>(pos + 1));
    m.write(s.attn);
    Segment& g = m.segment(s, first, count);
    const auto t1 = clock_type::now();
    g.list->execute();
    m.wait(*g.list, "a token's layers");
    const auto t2 = clock_type::now();
    m.x.sync(XCL_BO_SYNC_BO_FROM_DEVICE, d.D * 2, 0);
    for (size_t i = 0; i < d.D; ++i) y[i] = bf16_to_f32(xb[i]);
    m.times.prepare += std::chrono::duration<double, std::milli>(t1 - t0).count() + ms_since(t2);
    m.times.run += std::chrono::duration<double, std::milli>(t2 - t1).count();
    m.times.runs += count;
}

void Model::put_full(State& s, size_t slot, const float* k, const float* v, size_t rows) {
    Impl& m = *impl_;
    if (slot >= s.st.size() || !m.full_slot(s, slot)) throw std::runtime_error(m.name + ": not an attention slot");
    std::lock_guard<std::mutex> guard(m.mu);
    npu_lock lock;
    m.reserve(s, rows + 1);
    if (rows == 0) return;
    const size_t DK = m.lay.DK;
    uint16_t* dst = s.st[slot].map<uint16_t*>();
    m.pool.run(rows, [&](size_t r) {
        uint16_t* kd = dst + r * DK;
        uint16_t* vd = dst + (s.cap + r) * DK;
        for (size_t e = 0; e < DK; ++e) {
            kd[e] = to_bf16(k[r * DK + e]);
            vd[e] = to_bf16(v[r * DK + e]);
        }
    });
    s.st[slot].sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * DK * 2, 0);
    s.st[slot].sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * DK * 2, s.cap * DK * 2);
}

void Model::get_full(State& s, size_t slot, size_t row0, size_t rows, float* k, float* v) {
    Impl& m = *impl_;
    if (slot >= s.st.size() || !m.full_slot(s, slot) || row0 + rows > s.cap) throw std::runtime_error(m.name + ": not an attention slot's rows");
    if (rows == 0) return;
    std::lock_guard<std::mutex> guard(m.mu);
    npu_lock lock;
    const size_t DK = m.lay.DK;
    s.st[slot].sync(XCL_BO_SYNC_BO_FROM_DEVICE, rows * DK * 2, row0 * DK * 2);
    s.st[slot].sync(XCL_BO_SYNC_BO_FROM_DEVICE, rows * DK * 2, (s.cap + row0) * DK * 2);
    const uint16_t* src = s.st[slot].map<const uint16_t*>();
    m.pool.run(rows, [&](size_t r) {
        const uint16_t* ks = src + (row0 + r) * DK;
        const uint16_t* vs = src + (s.cap + row0 + r) * DK;
        for (size_t e = 0; e < DK; ++e) {
            k[r * DK + e] = bf16_to_f32(ks[e]);
            v[r * DK + e] = bf16_to_f32(vs[e]);
        }
    });
}

void Model::put_delta(State& s, size_t slot, const float* S, const float* tail) {
    Impl& m = *impl_;
    const Dims& d = m.d;
    if (slot >= s.st.size() || m.full_slot(s, slot)) throw std::runtime_error(m.name + ": not a DeltaNet slot");
    std::lock_guard<std::mutex> guard(m.mu);
    npu_lock lock;
    uint16_t* t = s.st[slot].map<uint16_t*>();
    for (size_t i = 0; i < m.lay.tail; ++i) t[i] = tail ? to_bf16(tail[i]) : 0;
    // the program keeps a head's state key by key: [i][j] for the host's S[j][i]
    float* dst = reinterpret_cast<float*>(t + m.lay.tail);
    m.pool.run(d.VH, [&](size_t h) {
        float* o = dst + h * d.KD * d.VD;
        const float* in = S ? S + h * d.VD * d.KD : nullptr;
        for (size_t i = 0; i < d.KD; ++i)
            for (size_t j = 0; j < d.VD; ++j) o[i * d.VD + j] = in ? in[j * d.KD + i] : 0.f;
    });
    s.st[slot].sync(XCL_BO_SYNC_BO_TO_DEVICE, m.delta_bytes(), 0);
}

void Model::get_delta(State& s, size_t slot, float* S, float* tail) {
    Impl& m = *impl_;
    const Dims& d = m.d;
    if (slot >= s.st.size() || m.full_slot(s, slot)) throw std::runtime_error(m.name + ": not a DeltaNet slot");
    std::lock_guard<std::mutex> guard(m.mu);
    npu_lock lock;
    s.st[slot].sync(XCL_BO_SYNC_BO_FROM_DEVICE, m.delta_bytes(), 0);
    const uint16_t* t = s.st[slot].map<const uint16_t*>();
    if (tail)
        for (size_t i = 0; i < m.lay.tail; ++i) tail[i] = bf16_to_f32(t[i]);
    if (!S) return;
    const float* src = reinterpret_cast<const float*>(t + m.lay.tail);
    m.pool.run(d.VH, [&](size_t h) {
        const float* in = src + h * d.KD * d.VD;
        float* o = S + h * d.VD * d.KD;
        for (size_t i = 0; i < d.KD; ++i)
            for (size_t j = 0; j < d.VD; ++j) o[j * d.KD + i] = in[i * d.VD + j];
    });
}

}  // namespace open_diffusion::npu_q35

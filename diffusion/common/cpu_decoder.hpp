// A causal language model on the CPU, token by token, with a KV cache: the decoder the speech models' language models
// share (asr_qwen3.cpp, and the TTS / ASR language models after it). Built on cpu_text.hpp's threads, GEMM tiles and row
// operations; nothing here changes what cpu_text.hpp's other users compute.
//
//   Q8 weights    a Linear kept 8-bit in memory as the GGUF holds it (Q8_0: blocks of 32 int8 values and an fp16
//                 scale), repacked in panels of 16 outputs: [out / 16][in / 32][16 input pairs][16 outputs][2] int8 and
//                 [out / 16][in / 32][16] fp16 scales. The GEMM turns a pair row of a panel into bf16 as float(q) d
//                 rounded to nearest even, which is exactly what packing the dequantized weight to bf16 gives
//                 (cpu_text's Linear from gguf::File::floats): the 8-bit path is bit-identical to the bf16 one with half
//                 the memory traffic. One or two rows (a token step) convert in registers; more rows convert a chunk of
//                 a group into a bf16 panel buffer once and run cpu_text's tiles on it.
//   DLinear       a Linear that is either bf16 (cpu_text::Linear) or Q8; gemm() runs a batch of either kind.
//   KvCache       the keys and values of every layer in bf16, [capacity][kv_heads * head_dim].
//   Decoder       Qwen3's layer (pre-RMSNorm, q / k / v without biases, q and k RMSNorm per head, rotate-half RoPE in
//                 fp32 at the token's position, grouped-query attention, o, RMSNorm, SwiGLU) over R new rows at the
//                 cache's end: a prefill (R rows at once, causal among them) or a token step (R = 1). The attention of a
//                 step splits the keys in chunks of 256 over the threads (split-K, merged by their maxima), each key and
//                 value row read once for all query heads of its group. The residual stream is fp32, GEMM inputs bf16.
//   sampling      greedy (argmax) and a sampler with temperature, top-k and top-p.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpu_text.hpp"
#include "gguf.hpp"

namespace open_diffusion::cpu_decoder {

using cpu_text::avector;
using cpu_text::Isa;
using cpu_text::Pool;

// ---------------------------------------------------------------------------------------------------- Q8 weights

struct Q8Linear {
    const int8_t* q = nullptr;                    // [out / 16][in / 32][16 pairs][16 outputs][2]
    const uint16_t* s = nullptr;                  // [out / 16][in / 32][16] fp16
    size_t out = 0, in = 0;                       // out % 16 == 0, in % 32 == 0
};

// A Linear [out, in] (+ bias), bf16 (panel64, cpu_text::Linear) or Q8. out % 16 == 0.
struct DLinear {
    avector<uint16_t> wbf;
    avector<int8_t> q;
    avector<uint16_t> s;
    std::vector<float> bias;
    cpu_text::Linear bf;
    Q8Linear q8;
    bool is_q8 = false;
    size_t out = 0, in = 0;

    DLinear() = default;
    DLinear(DLinear&& o) noexcept { *this = std::move(o); }
    DLinear& operator=(DLinear&& o) noexcept {
        wbf = std::move(o.wbf);
        q = std::move(o.q);
        s = std::move(o.s);
        bias = std::move(o.bias);
        bf = o.bf;
        q8 = o.q8;
        is_q8 = o.is_q8;
        out = o.out;
        in = o.in;
        fix();
        return *this;
    }
    void fix() {
        bf.w = wbf.empty() ? nullptr : wbf.data();
        bf.b = bias.empty() ? nullptr : bias.data();
        q8.q = q.empty() ? nullptr : q.data();
        q8.s = s.empty() ? nullptr : s.data();
    }
    size_t bytes() const { return wbf.size() * 2 + q.size() + s.size() * 2 + bias.size() * 4; }
};

// A part of a Linear: rows [rows, in] of a GGUF tensor (stacked parts make q | k | v, gate | up).
struct Part {
    std::string name;
    size_t rows = 0;
};

namespace detail {

// One Q8_0 block's pair row k (inputs 2k, 2k + 1 of the block) of 16 output rows at `rows` (34 bytes a block, `stride`
// bytes a row): the panel's 32 int8 values.
inline void q8_panel_block(const uint8_t* rows, size_t stride, size_t blk, int8_t* dst, uint16_t* scale) {
    for (size_t o = 0; o < 16; ++o) {
        const uint8_t* b = rows + o * stride + blk * 34;
        std::memcpy(scale + o, b, 2);
        for (size_t k = 0; k < 16; ++k) {
            dst[k * 32 + o * 2] = static_cast<int8_t>(b[2 + 2 * k]);
            dst[k * 32 + o * 2 + 1] = static_cast<int8_t>(b[2 + 2 * k + 1]);
        }
    }
}

// Row r of n values of a 2-D tensor t of g (F32, F16, BF16 or Q8_0) as float, decoded as gguf::File::floats does.
inline void tensor_row(const gguf::File& g, const gguf::Tensor& t, size_t r, size_t n, float* dst) {
    const uint8_t* p = g.data(t);
    switch (t.type) {
    case gguf::kF32: std::memcpy(dst, p + r * n * 4, n * 4); return;
    case gguf::kF16:
    case gguf::kBF16:
        for (size_t e = 0; e < n; ++e) {
            uint16_t h;
            std::memcpy(&h, p + (r * n + e) * 2, 2);
            dst[e] = t.type == gguf::kF16 ? gguf::half_to_float(h) : gguf::bf16_to_float(h);
        }
        return;
    case gguf::kQ8_0:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = p + (r * n / 32 + b) * 34;
            uint16_t h;
            std::memcpy(&h, blk, 2);
            const float d = gguf::half_to_float(h);
            for (size_t e = 0; e < 32; ++e) dst[b * 32 + e] = static_cast<float>(static_cast<int8_t>(blk[2 + e])) * d;
        }
        return;
    case gguf::kQ4_0:
        for (size_t b = 0; b < n / 32; ++b) {
            uint8_t blk[34];
            gguf::q4_0_to_q8_0(p + (r * n / 32 + b) * 18, blk);
            uint16_t h;
            std::memcpy(&h, blk, 2);
            const float d = gguf::half_to_float(h);
            for (size_t e = 0; e < 32; ++e) dst[b * 32 + e] = static_cast<float>(static_cast<int8_t>(blk[2 + e])) * d;
        }
        return;
    default: throw std::runtime_error("cpu_decoder: a tensor is " + t.type_name);
    }
}

}  // namespace detail

// The parts of g (all Q8_0 when q8 is asked, else any type the reader takes) as one Linear [sum of rows, in]: Q8 when
// q8 and every part is Q8_0, else bf16 from the dequantized values. bias: a tensor name (or ""), its length the rows.
inline DLinear make_linear(Pool& pool, const gguf::File& g, const std::vector<Part>& parts, size_t in, bool q8,
                           const std::string& bias = "") {
    DLinear L;
    L.in = in;
    for (const Part& p : parts) L.out += p.rows;
    if (L.out % 16 != 0) throw std::runtime_error("cpu_decoder: a Linear's outputs are not a multiple of 16");
    bool all_q8 = q8 && in % 32 == 0;
    for (const Part& p : parts) {
        const gguf::Tensor& t = g.tensor(p.name);
        if (t.count() != p.rows * in) throw std::runtime_error("cpu_decoder: " + p.name + " is not " + std::to_string(p.rows) + " x " + std::to_string(in));
        if (t.type != gguf::kQ8_0 && t.type != gguf::kQ4_0) all_q8 = false;     // Q4_0 becomes Q8 exactly
    }
    if (all_q8) {
        L.is_q8 = true;
        const size_t blocks = in / 32, panels = L.out / 16;
        L.q.resize(panels * blocks * 512);
        L.s.resize(panels * blocks * 16);
        // The panels of each part (a part's rows are a multiple of 16)
        size_t row0 = 0;
        for (const Part& p : parts) {
            if (p.rows % 16 != 0) throw std::runtime_error("cpu_decoder: a part's rows are not a multiple of 16");
            const gguf::Tensor& t = g.tensor(p.name);
            const uint8_t* data = g.data(t);
            const bool q4 = t.type == gguf::kQ4_0;
            const size_t stride = blocks * 34, first = row0 / 16;
            pool.run(p.rows / 16, [&](size_t pp) {
                const uint8_t* rows = data + pp * 16 * stride;
                std::vector<uint8_t> q8;
                if (q4) {
                    // the panel's 16 rows of Q4_0 blocks as Q8_0 blocks (the same values)
                    q8.resize(16 * stride);
                    const uint8_t* src = data + pp * 16 * blocks * 18;
                    for (size_t b = 0; b < 16 * blocks; ++b) gguf::q4_0_to_q8_0(src + b * 18, q8.data() + b * 34);
                    rows = q8.data();
                }
                for (size_t b = 0; b < blocks; ++b)
                    detail::q8_panel_block(rows, stride, b, L.q.data() + ((first + pp) * blocks + b) * 512,
                                           L.s.data() + ((first + pp) * blocks + b) * 16);
            });
            row0 += p.rows;
        }
    } else {
        // bf16, panel64 (cpu_text::Linear): W[o, i] at (o / 64) 64 in + (i / 2) width 2 + (o % 64) 2 + i % 2
        if (in % 2 != 0) throw std::runtime_error("cpu_decoder: a Linear's inputs are odd");
        L.wbf.assign(L.out * in, 0);
        size_t row0 = 0;
        for (const Part& p : parts) {
            const gguf::Tensor& t = g.tensor(p.name);
            pool.run((p.rows + 15) / 16, [&](size_t blk) {
                std::vector<float> f(in);
                for (size_t r = blk * 16; r < std::min(p.rows, blk * 16 + 16); ++r) {
                    detail::tensor_row(g, t, r, in, f.data());
                    const size_t o = row0 + r, o0 = o / 64 * 64, width = std::min<size_t>(64, L.out - o0);
                    uint16_t* grp = L.wbf.data() + o0 * in;
                    for (size_t i = 0; i < in; ++i) grp[(i / 2) * width * 2 + (o - o0) * 2 + i % 2] = cpu_text::to_bf16(f[i]);
                }
            });
            row0 += p.rows;
        }
    }
    if (!bias.empty()) L.bias = g.floats(bias, L.out);
    L.bf.out = L.out;
    L.bf.in = in;
    L.q8.out = L.out;
    L.q8.in = in;
    L.fix();
    return L;
}

// float -> fp16, rounded to nearest even (normal and subnormal results; overflow to infinity).
inline uint16_t to_half(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    u &= 0x7FFFFFFFu;
    if (u >= 0x47800000u) return static_cast<uint16_t>(sign | (u > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (u < 0x38800000u) {
        // subnormal: shift the mantissa (with its implicit 1) into place, round to nearest even
        if (u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t e = u >> 23, m = (u & 0x7FFFFFu) | 0x800000u, shift = 126 - e;
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = ((u - 0x38000000u) >> 13);
    const uint32_t rem = u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return static_cast<uint16_t>(sign | h);
}

// A tensor [out, in] of any type the reader takes quantized to Q8 as ggml's quantize_row_q8_0 does (a block's scale
// d = max |x| / 127 stored as fp16, q = round(x / d)): for a head the GGUF keeps in F16 (half the memory traffic).
inline DLinear quantize_linear(Pool& pool, const gguf::File& g, const std::string& name, size_t out, size_t in) {
    if (out % 16 != 0 || in % 32 != 0) throw std::runtime_error("cpu_decoder: an unsupported Linear shape to quantize");
    const gguf::Tensor& t = g.tensor(name);
    if (t.count() != out * in) throw std::runtime_error("cpu_decoder: " + name + " is not its shape");
    DLinear L;
    L.is_q8 = true;
    L.out = out;
    L.in = in;
    const size_t blocks = in / 32;
    L.q.resize(out / 16 * blocks * 512);
    L.s.resize(out / 16 * blocks * 16);
    pool.run(out / 16, [&](size_t pp) {
        std::vector<float> row(in);
        for (size_t o = 0; o < 16; ++o) {
            detail::tensor_row(g, t, pp * 16 + o, in, row.data());
            for (size_t b = 0; b < blocks; ++b) {
                float amax = 0.f;
                for (size_t e = 0; e < 32; ++e) amax = std::max(amax, std::fabs(row[b * 32 + e]));
                const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
                L.s[(pp * blocks + b) * 16 + o] = to_half(d);
                int8_t* q = L.q.data() + (pp * blocks + b) * 512;
                for (size_t e = 0; e < 32; ++e) q[(e / 2) * 32 + o * 2 + e % 2] = static_cast<int8_t>(std::lround(row[b * 32 + e] * id));
            }
        }
    });
    L.bf.out = L.q8.out = out;
    L.bf.in = L.q8.in = in;
    L.fix();
    return L;
}

// A Linear [out, in] from float32 weights (row-major) as bf16, with its bias (or none).
inline DLinear make_linear(Pool& pool, const std::vector<float>& w, size_t out, size_t in, std::vector<float> bias = {}) {
    if (out % 16 != 0 || in % 2 != 0 || w.size() != out * in) throw std::runtime_error("cpu_decoder: an unsupported Linear shape");
    DLinear L;
    L.out = out;
    L.in = in;
    L.wbf.assign(out * in, 0);
    pool.run((out + 63) / 64, [&](size_t grp) {
        const size_t o0 = grp * 64, width = std::min<size_t>(64, out - o0);
        uint16_t* dst = L.wbf.data() + o0 * in;
        for (size_t o = 0; o < width; ++o)
            for (size_t i = 0; i < in; ++i) dst[(i / 2) * width * 2 + o * 2 + i % 2] = cpu_text::to_bf16(w[(o0 + o) * in + i]);
    });
    L.bias = std::move(bias);
    L.bf.out = L.q8.out = out;
    L.bf.in = L.q8.in = in;
    L.fix();
    return L;
}

// ---------------------------------------------------------------------------------------------------- the GEMM

struct Gemm {
    const uint16_t* x;                            // bf16 [rows, w->in] (row stride ldx)
    size_t ldx;
    const DLinear* w;
    float* y;                                     // [rows, w->out] (ldy): = x W^T + b, or += with add
    size_t ldy;
    bool add;
};

namespace detail {

#if CPU_TEXT_X86
// The pair row k of a Q8 panel block (32 int8) as 32 bf16: float(q) times its output's scale, rounded to nearest even.
// sl / sh: the block's 16 scales spread over the lanes of outputs 0-7 and 8-15 (two lanes an output).
CPU_TEXT_AVX512BF16 inline __m512i q8_pair_bf16(const int8_t* q, __m512 sl, __m512 sh) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
    const __m512 lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(v))), sl);
    const __m512 hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(v, 1))), sh);
    return (__m512i)_mm512_cvtne2ps_pbh(hi, lo);
}

CPU_TEXT_AVX512BF16 inline void q8_scales(const uint16_t* s, __m512& sl, __m512& sh) {
    const __m512i ilo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i ihi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    const __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
    sl = _mm512_permutexvar_ps(ilo, v);
    sh = _mm512_permutexvar_ps(ihi, v);
}

// MR (1 or 2) rows by NP (1 to 4) panels over all the inputs, the weights converted in registers: a token step's
// GEMV. q / s: panel 0 at block 0, panel p at q + p qstride, s + p sstride.
#define CPU_DEC_ROW(f, r) f(r, 0) f(r, 1) f(r, 2) f(r, 3)
#define CPU_DEC_TILE(f) CPU_DEC_ROW(f, 0) CPU_DEC_ROW(f, 1)
template <int MR, int NP>
CPU_TEXT_AVX512BF16 inline void q8_tile(const uint16_t* x, size_t ldx, const int8_t* q, size_t qstride, const uint16_t* s,
                                        size_t sstride, size_t blocks, float* y, size_t ldy, const float* c, const float* b) {
#define CPU_DEC_DECLARE(r, p) __m512 a##r##p = _mm512_setzero_ps();
#define CPU_DEC_INIT(r, p)                                                                            \
    if constexpr (MR > r && NP > p) {                                                                 \
        if (c) a##r##p = _mm512_loadu_ps(c + r * ldy + p * 16);                                       \
        if (b) a##r##p = _mm512_add_ps(a##r##p, _mm512_loadu_ps(b + p * 16));                         \
    }
#define CPU_DEC_STORE(r, p) \
    if constexpr (MR > r && NP > p) _mm512_storeu_ps(y + r * ldy + p * 16, a##r##p);
    CPU_DEC_TILE(CPU_DEC_DECLARE)
    CPU_DEC_TILE(CPU_DEC_INIT)
    for (size_t blk = 0; blk < blocks; ++blk) {
        __m512 sl0 = _mm512_setzero_ps(), sh0 = sl0, sl1 = sl0, sh1 = sl0, sl2 = sl0, sh2 = sl0, sl3 = sl0, sh3 = sl0;
        q8_scales(s + blk * 16, sl0, sh0);
        if constexpr (NP > 1) q8_scales(s + sstride + blk * 16, sl1, sh1);
        if constexpr (NP > 2) q8_scales(s + 2 * sstride + blk * 16, sl2, sh2);
        if constexpr (NP > 3) q8_scales(s + 3 * sstride + blk * 16, sl3, sh3);
        const int8_t* qb = q + blk * 512;
        const uint16_t* xb = x + blk * 32;
        for (size_t k = 0; k < 16; ++k) {
            const __m512i w0 = q8_pair_bf16(qb + k * 32, sl0, sh0);
            __m512i w1 = w0, w2 = w0, w3 = w0;
            if constexpr (NP > 1) w1 = q8_pair_bf16(qb + qstride + k * 32, sl1, sh1);
            if constexpr (NP > 2) w2 = q8_pair_bf16(qb + 2 * qstride + k * 32, sl2, sh2);
            if constexpr (NP > 3) w3 = q8_pair_bf16(qb + 3 * qstride + k * 32, sl3, sh3);
#define CPU_DEC_DOT(r)                                                                                \
    if constexpr (MR > r) {                                                                           \
        int32_t xv;                                                                                   \
        std::memcpy(&xv, xb + r * ldx + 2 * k, 4);                                                    \
        const __m512i xr = _mm512_set1_epi32(xv);                                                     \
        a##r##0 = _mm512_dpbf16_ps(a##r##0, (__m512bh)xr, (__m512bh)w0);                              \
        if constexpr (NP > 1) a##r##1 = _mm512_dpbf16_ps(a##r##1, (__m512bh)xr, (__m512bh)w1);        \
        if constexpr (NP > 2) a##r##2 = _mm512_dpbf16_ps(a##r##2, (__m512bh)xr, (__m512bh)w2);        \
        if constexpr (NP > 3) a##r##3 = _mm512_dpbf16_ps(a##r##3, (__m512bh)xr, (__m512bh)w3);        \
    }
            CPU_DEC_DOT(0)
            CPU_DEC_DOT(1)
#undef CPU_DEC_DOT
        }
    }
    CPU_DEC_TILE(CPU_DEC_STORE)
#undef CPU_DEC_DECLARE
#undef CPU_DEC_INIT
#undef CPU_DEC_STORE
}
#undef CPU_DEC_ROW
#undef CPU_DEC_TILE

using Q8Tile = void (*)(const uint16_t*, size_t, const int8_t*, size_t, const uint16_t*, size_t, size_t, float*, size_t,
                        const float*, const float*);

inline Q8Tile q8_tile_for(size_t rows, size_t panels) {
    static const Q8Tile table[2][4] = {{q8_tile<1, 1>, q8_tile<1, 2>, q8_tile<1, 3>, q8_tile<1, 4>},
                                       {q8_tile<2, 1>, q8_tile<2, 2>, q8_tile<2, 3>, q8_tile<2, 4>}};
    return table[rows - 1][panels - 1];
}

// Pairs [k0, k0 + kn) of `panels` panels as cpu_text's group layout [kn][panels 16][2] bf16 (kn % 16 == 0).
CPU_TEXT_AVX512BF16 inline void q8_to_bf16_avx512(const Q8Linear& L, size_t panel0, size_t panels, size_t k0, size_t kn,
                                                  uint16_t* dst) {
    const size_t blocks = L.in / 32, width2 = panels * 32;
    for (size_t p = 0; p < panels; ++p) {
        const int8_t* q = L.q + (panel0 + p) * blocks * 512;
        const uint16_t* s = L.s + (panel0 + p) * blocks * 16;
        for (size_t blk = k0 / 16; blk < (k0 + kn) / 16; ++blk) {
            __m512 sl, sh;
            q8_scales(s + blk * 16, sl, sh);
            for (size_t k = 0; k < 16; ++k)
                _mm512_storeu_si512(dst + (blk * 16 + k - k0) * width2 + p * 32, q8_pair_bf16(q + blk * 512 + k * 32, sl, sh));
        }
    }
}
#endif

inline void q8_to_bf16_scalar(const Q8Linear& L, size_t panel0, size_t panels, size_t k0, size_t kn, uint16_t* dst) {
    const size_t blocks = L.in / 32, width2 = panels * 32;
    for (size_t p = 0; p < panels; ++p) {
        const int8_t* q = L.q + (panel0 + p) * blocks * 512;
        const uint16_t* s = L.s + (panel0 + p) * blocks * 16;
        for (size_t blk = k0 / 16; blk < (k0 + kn) / 16; ++blk)
            for (size_t k = 0; k < 16; ++k)
                for (size_t e = 0; e < 32; ++e)
                    dst[(blk * 16 + k - k0) * width2 + p * 32 + e] = cpu_text::to_bf16(
                        static_cast<float>(q[blk * 512 + k * 32 + e]) * gguf::half_to_float(s[blk * 16 + e / 2]));
    }
}

// The Q8 products of a batch on the pool's threads: jobs of (product, group of 64 outputs, block of rows).
inline void gemm_q8(Pool& pool, Isa isa, size_t rows, const std::vector<const Gemm*>& batch) {
    using namespace cpu_text;
    const size_t mr = isa == Isa::avx512bf16 ? MR_AVX512 : MR_PANEL;
    size_t groups = 0;
    for (const Gemm* g : batch) groups += (g->w->out + GROUP - 1) / GROUP;
    // A token step's few rows convert in registers (one job a group); more rows in blocks of tiles per job
    const bool inline_rows = isa == Isa::avx512bf16 && rows <= 2;
    const size_t tiles = (rows + mr - 1) / mr;
    const size_t blocks = inline_rows ? 1 : std::min(tiles, std::max<size_t>(1, (4 * pool.size() + groups - 1) / groups));
    const size_t block_rows = inline_rows ? rows : (tiles + blocks - 1) / blocks * mr;
    struct Job {
        size_t g, n0, r0;
    };
    std::vector<Job> jobs;
    for (size_t g = 0; g < batch.size(); ++g)
        for (size_t n0 = 0; n0 < batch[g]->w->out; n0 += GROUP)
            for (size_t r0 = 0; r0 < rows; r0 += block_rows) jobs.push_back({g, n0, r0});
    pool.run(jobs.size(), [&](size_t j) {
        const Gemm& g = *batch[jobs[j].g];
        const Q8Linear& L = g.w->q8;
        const float* bias = g.w->bias.empty() ? nullptr : g.w->bias.data();
        const size_t n0 = jobs[j].n0, r0 = jobs[j].r0, r1 = std::min(rows, r0 + block_rows);
        const size_t width = std::min(GROUP, L.out - n0), panels = width / 16, blocks_in = L.in / 32;
#if CPU_TEXT_X86
        if (inline_rows) {
            const size_t m = r1 - r0;
            const float* c = g.add ? g.y + r0 * g.ldy + n0 : nullptr;
            q8_tile_for(m, panels)(g.x + r0 * g.ldx, g.ldx, L.q + n0 / 16 * blocks_in * 512, blocks_in * 512,
                                   L.s + n0 / 16 * blocks_in * 16, blocks_in * 16, blocks_in, g.y + r0 * g.ldy + n0, g.ldy, c,
                                   bias ? bias + n0 : nullptr);
            return;
        }
#endif
        // More rows: a chunk of KP pairs of the group as bf16, then cpu_text's tiles over the rows
        thread_local avector<uint16_t> buf;
        buf.resize(KP * GROUP * 2);
        const size_t pairs = L.in / 2, wstep = width * 2;
        for (size_t k0 = 0; k0 < pairs; k0 += KP) {
            const size_t kn = std::min(KP, pairs - k0);
#if CPU_TEXT_X86
            if (isa == Isa::avx512bf16) q8_to_bf16_avx512(L, n0 / 16, panels, k0, kn, buf.data());
            else
#endif
                q8_to_bf16_scalar(L, n0 / 16, panels, k0, kn, buf.data());
            for (size_t r = r0; r < r1; r += mr) {
                const size_t m = std::min(mr, r1 - r);
                const uint16_t* x = g.x + r * g.ldx + 2 * k0;
                float* y = g.y + r * g.ldy + n0;
                const float* c = k0 > 0 || g.add ? y : nullptr;
                const float* b = k0 == 0 && bias ? bias + n0 : nullptr;
#if CPU_TEXT_X86
                if (isa == Isa::avx512bf16) {
                    avx512bf16_tile(m, panels)(x, g.ldx, buf.data(), wstep, kn, y, g.ldy, c, b, nullptr);
                    continue;
                }
                if (isa == Isa::avx2) {
                    for (size_t p = 0; p < panels; ++p)
                        avx2_panel(m)(x, g.ldx, buf.data() + p * 32, wstep, kn, y + p * 16, g.ldy, c ? c + p * 16 : nullptr,
                                      b ? b + p * 16 : nullptr, nullptr);
                    continue;
                }
#endif
                for (size_t p = 0; p < panels; ++p)
                    panel_scalar(m, x, g.ldx, buf.data() + p * 32, wstep, kn, y + p * 16, g.ldy, c ? c + p * 16 : nullptr,
                                 b ? b + p * 16 : nullptr);
            }
        }
    });
}

}  // namespace detail

// The products of a batch (bf16 and Q8 Linears in any mix).
inline void gemm(Pool& pool, Isa isa, size_t rows, const std::vector<Gemm>& batch) {
    std::vector<cpu_text::Gemm> bf;
    std::vector<const Gemm*> q8;
    for (const Gemm& g : batch) {
        if (g.w->is_q8) q8.push_back(&g);
        else bf.push_back({g.x, g.ldx, &g.w->bf, g.y, g.ldy, g.add});
    }
    if (!bf.empty()) cpu_text::gemm(pool, isa, rows, bf);
    if (!q8.empty()) detail::gemm_q8(pool, isa, rows, q8);
}

// ---------------------------------------------------------------------------------------------------- attention

namespace detail {

// One job of the attention: nq query vectors q[i] (head_dim hd, fp32) against nj keys and values of one key / value
// head (bf16 rows of stride ld), query i seeing keys lo[i] to nv[i] - 1 of them (lo: 0 but for a sliding window). Into m[i] (the scores' maximum, -inf when it
// sees none), z[i] (the sum of exp(score - m)) and o[i hd ..] (the values weighted by exp(score - m)). s: nq x CH floats.
inline void attend_chunk_scalar(const float* const* q, const size_t* lo, const size_t* nv, size_t nq, const uint16_t* k,
                                const uint16_t* v, size_t ld, size_t nj, size_t hd, float scale, float* s, size_t CH, float* m,
                                float* z, float* o) {
    std::vector<float> row(hd);
    for (size_t i = 0; i < nq; ++i) {
        for (size_t j = lo[i]; j < nv[i]; ++j) {
            float a = 0.f;
            for (size_t e = 0; e < hd; ++e) a += q[i][e] * cpu_text::bf16_to_f32(k[j * ld + e]);
            s[i * CH + j] = a * scale;
        }
        float mx = -std::numeric_limits<float>::infinity(), sum = 0.f;
        for (size_t j = lo[i]; j < nv[i]; ++j) mx = std::max(mx, s[i * CH + j]);
        for (size_t j = lo[i]; j < nv[i]; ++j) sum += (s[i * CH + j] = std::exp(s[i * CH + j] - mx));
        m[i] = mx;
        z[i] = sum;
        std::fill(o + i * hd, o + (i + 1) * hd, 0.f);
        for (size_t j = lo[i]; j < nv[i]; ++j)
            for (size_t e = 0; e < hd; ++e) o[i * hd + e] += s[i * CH + j] * cpu_text::bf16_to_f32(v[j * ld + e]);
    }
    (void)nj;
}

#if CPU_TEXT_X86
// e^x for 16 floats: Cephes' expf as cpu_text::exp_avx2 (relative error about 1e-7), x clamped to [-87.3, 88.3].
CPU_TEXT_AVX512BF16 inline __m512 exp512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f)));
    const __m512i e = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(e));
}

// 16 bf16 values as fp32.
CPU_TEXT_AVX512BF16 inline __m512 bf16x16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

CPU_TEXT_AVX512BF16 inline void attend_chunk_avx512(const float* const* q, const size_t* lo, const size_t* nv, size_t nq,
                                                    const uint16_t* k, const uint16_t* v, size_t ld, size_t nj, size_t hd,
                                                    float scale, float* s, size_t CH, float* m, float* z, float* o) {
    const size_t E = hd / 16;
    __m512 r[16];
    // Scores
    for (size_t j = 0; j < nj; ++j) {
        for (size_t e = 0; e < E; ++e) r[e] = bf16x16(k + j * ld + e * 16);
        for (size_t i = 0; i < nq; ++i) {
            if (j >= nv[i] || j < lo[i]) continue;
            const float* qi = q[i];
            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(qi), r[0]);
            for (size_t e = 1; e < E; ++e) acc = _mm512_fmadd_ps(_mm512_loadu_ps(qi + e * 16), r[e], acc);
            s[i * CH + j] = _mm512_reduce_add_ps(acc) * scale;
        }
    }
    // Softmax within the chunk
    for (size_t i = 0; i < nq; ++i) {
        float* si = s + i * CH + lo[i];
        const size_t n = nv[i] > lo[i] ? nv[i] - lo[i] : 0;
        if (n == 0) {
            m[i] = -std::numeric_limits<float>::infinity();
            z[i] = 0.f;
            continue;
        }
        __m512 mx = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        for (size_t j = 0; j < n; j += 16) {
            const __mmask16 mk = n - j >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << (n - j)) - 1);
            mx = _mm512_max_ps(mx, _mm512_mask_loadu_ps(_mm512_set1_ps(-std::numeric_limits<float>::infinity()), mk, si + j));
        }
        const float mxs = _mm512_reduce_max_ps(mx);
        const __m512 mv = _mm512_set1_ps(mxs);
        __m512 sum = _mm512_setzero_ps();
        for (size_t j = 0; j < n; j += 16) {
            const __mmask16 mk = n - j >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << (n - j)) - 1);
            const __m512 ev = _mm512_maskz_mov_ps(mk, exp512(_mm512_sub_ps(_mm512_maskz_loadu_ps(mk, si + j), mv)));
            _mm512_mask_storeu_ps(si + j, mk, ev);
            sum = _mm512_add_ps(sum, ev);
        }
        m[i] = mxs;
        z[i] = _mm512_reduce_add_ps(sum);
    }
    // Values
    std::fill(o, o + nq * hd, 0.f);
    for (size_t j = 0; j < nj; ++j) {
        for (size_t e = 0; e < E; ++e) r[e] = bf16x16(v + j * ld + e * 16);
        for (size_t i = 0; i < nq; ++i) {
            if (j >= nv[i] || j < lo[i]) continue;
            const __m512 p = _mm512_set1_ps(s[i * CH + j]);
            float* oi = o + i * hd;
            for (size_t e = 0; e < E; ++e) _mm512_storeu_ps(oi + e * 16, _mm512_fmadd_ps(p, r[e], _mm512_loadu_ps(oi + e * 16)));
        }
    }
}
#endif

}  // namespace detail

// ---------------------------------------------------------------------------------------------------- embeddings

// A token embedding table [vocab, dim] read row by row from the GGUF (F32, F16, BF16 or Q8_0: nothing is kept).
struct Embedding {
    const gguf::File* g = nullptr;
    const gguf::Tensor* t = nullptr;
    size_t vocab = 0, dim = 0;

    Embedding() = default;
    Embedding(const gguf::File& file, const std::string& name, size_t d) : g(&file), t(&file.tensor(name)), dim(d) {
        if (t->shape.size() != 2 || static_cast<size_t>(t->shape[1]) != d) throw std::runtime_error("cpu_decoder: " + name + " is not [vocab, " + std::to_string(d) + "]");
        vocab = static_cast<size_t>(t->shape[0]);
        if (t->type != gguf::kF32 && t->type != gguf::kF16 && t->type != gguf::kBF16 && t->type != gguf::kQ8_0 && t->type != gguf::kQ4_0)
            throw std::runtime_error("cpu_decoder: " + name + " is " + t->type_name);
    }

    void row(int32_t id, float* dst) const {
        if (id < 0 || static_cast<size_t>(id) >= vocab) throw std::runtime_error("cpu_decoder: token " + std::to_string(id) + " is out of the vocabulary");
        detail::tensor_row(*g, *t, static_cast<size_t>(id), dim, dst);
    }
};

// ---------------------------------------------------------------------------------------------------- the decoder

struct Dims {
    size_t layers = 0, dim = 0, ffn = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0;
    double theta = 1e6;
    float eps = 1e-6f;
    bool gpt2 = false;                            // GPT-2's layer (load_gpt2), else Qwen3's
    bool lowrank = false;                         // Qwen3's layer with low-rank Linears (load_lowrank)
    // Qwen3's layer (forward) with a model's own constants; the defaults are Qwen3's
    float attn_scale = 0.f;                       // the scores' factor; 0: 1 / sqrt(head_dim) (Granite: its attention_multiplier)
    float residual = 1.f;                         // x += residual f(x) for the attention and the MLP (Granite: 0.22)
    std::vector<float> rope_inv;                  // the angle a position per pair [head_dim / 2]; empty: theta^(-2 i / head_dim)
    float rope_mscale = 1.f;                      // the factor of every cos and sin (YaRN's magnitude scale)
    size_t window = 0;                            // a token step sees the last `window` keys, itself included; 0: all
    bool rope_pairs = false;                      // RoPE over adjacent pairs (2i, 2i + 1: Mistral's own layout, ggml's
                                                  // NORMAL), else rotate-half (i, i + head_dim / 2); forward() only
    bool bidirectional = false;                   // forward()'s new rows see each other and every key of the cache, not
                                                  // causally (YuE2's acoustic rows: music_yue2.cpp)
    size_t qd() const { return heads * head_dim; }
    size_t kvd() const { return kv_heads * head_dim; }
};

struct Layer {
    std::vector<float> in_norm, post_norm, q_norm, k_norm;
    std::vector<float> in_norm_b, post_norm_b;    // GPT-2: the LayerNorms' biases
    DLinear qkv, o, gate_up, down;                // q | k | v and gate | up stacked (GPT-2: c_fc in gate_up, c_proj in down)
    // load_lowrank: W = U V per Linear (V [rank, in], U [out, rank], the bias with U): the V's of q | k | v and of
    // gate | up stacked, each U taking its slice of their product
    DLinear lr_qkv_v, lr_q_u, lr_k_u, lr_v_u, lr_o_v, lr_o_u, lr_gu_v, lr_g_u, lr_u_u, lr_down_v, lr_down_u;
};

struct Weights {
    Dims d;
    std::vector<Layer> layers;
    std::vector<float> norm, norm_b;
    DLinear head;                                 // [vocab, dim]
    Embedding embed;
    size_t bytes() const {
        size_t n = head.bytes();
        for (const Layer& L : layers) {
            n += L.qkv.bytes() + L.o.bytes() + L.gate_up.bytes() + L.down.bytes();
            for (const DLinear* p : {&L.lr_qkv_v, &L.lr_q_u, &L.lr_k_u, &L.lr_v_u, &L.lr_o_v, &L.lr_o_u, &L.lr_gu_v, &L.lr_g_u,
                                     &L.lr_u_u, &L.lr_down_v, &L.lr_down_u})
                n += p->bytes();
        }
        return n;
    }
};

// A Qwen3 stack from g: layers at prefix ("model.layers."), the final norm, the head (head_name, or the embedding when
// "" or missing: tied), the embedding table. q8: keep Q8_0 Linears 8-bit (else bf16). head_q8: the head too.
inline Weights load_qwen3(Pool& pool, const gguf::File& g, const Dims& d, const std::string& layer_prefix,
                          const std::string& norm, const std::string& embed, const std::string& head, bool q8, bool head_q8) {
    Weights w;
    w.d = d;
    w.layers.resize(d.layers);
    const size_t D = d.dim, F = d.ffn, qd = d.qd(), kvd = d.kvd();
    for (size_t l = 0; l < d.layers; ++l) {
        const std::string p = layer_prefix + std::to_string(l) + ".";
        Layer& L = w.layers[l];
        L.in_norm = g.floats(p + "input_layernorm.weight", D);
        L.post_norm = g.floats(p + "post_attention_layernorm.weight", D);
        // a Llama-style layer has no q / k norms (forward() skips them)
        if (g.has_tensor(p + "self_attn.q_norm.weight")) {
            L.q_norm = g.floats(p + "self_attn.q_norm.weight", d.head_dim);
            L.k_norm = g.floats(p + "self_attn.k_norm.weight", d.head_dim);
        }
        L.qkv = make_linear(pool, g, {{p + "self_attn.q_proj.weight", qd}, {p + "self_attn.k_proj.weight", kvd}, {p + "self_attn.v_proj.weight", kvd}}, D, q8);
        L.o = make_linear(pool, g, {{p + "self_attn.o_proj.weight", D}}, qd, q8);
        L.gate_up = make_linear(pool, g, {{p + "mlp.gate_proj.weight", F}, {p + "mlp.up_proj.weight", F}}, D, q8);
        L.down = make_linear(pool, g, {{p + "mlp.down_proj.weight", D}}, F, q8);
    }
    w.norm = g.floats(norm, D);
    w.embed = Embedding(g, embed, D);
    w.d.vocab = w.embed.vocab;
    const std::string h = !head.empty() && g.has_tensor(head) ? head : embed;
    const size_t rows = static_cast<size_t>(g.tensor(h).shape[0]);
    if (rows % 16 == 0) {
        w.head = make_linear(pool, g, {{h, rows}}, D, head_q8);
    } else {
        // a vocabulary that is not a multiple of 16: zero rows after it (bf16; the logits past the vocabulary are 0)
        std::vector<float> f = g.floats(h, rows * D);
        f.resize((rows + 15) / 16 * 16 * D, 0.f);
        w.head = make_linear(pool, f, (rows + 15) / 16 * 16, D);
    }
    return w;
}

// A GPT-2 stack from g with ggml's names (llama.cpp's gpt2: <prefix>N.attn_norm, attn_qkv, attn_output, ffn_norm,
// ffn_fc, ffn_proj, each with its bias): LayerNorm (weight and bias), fused q | k | v, GELU (tanh) MLP; no positions
// here (GPT-2's learned positions are added to the rows by the caller). norm: the final LayerNorm's prefix
// ("<norm>.weight", "<norm>.bias"); head (with bias when "<head>.bias" exists) and embed as load_qwen3's. A head whose
// rows are not a multiple of 16 is padded with zero rows (bf16; its logits past the vocabulary are 0).
inline Weights load_gpt2(Pool& pool, const gguf::File& g, Dims d, const std::string& layer_prefix, const std::string& norm,
                         const std::string& embed, const std::string& head, bool q8) {
    d.gpt2 = true;
    Weights w;
    w.d = d;
    w.layers.resize(d.layers);
    const size_t D = d.dim, F = d.ffn;
    for (size_t l = 0; l < d.layers; ++l) {
        const std::string p = layer_prefix + std::to_string(l) + ".";
        Layer& L = w.layers[l];
        L.in_norm = g.floats(p + "attn_norm.weight", D);
        L.in_norm_b = g.floats(p + "attn_norm.bias", D);
        L.post_norm = g.floats(p + "ffn_norm.weight", D);
        L.post_norm_b = g.floats(p + "ffn_norm.bias", D);
        L.qkv = make_linear(pool, g, {{p + "attn_qkv.weight", d.qd() + 2 * d.kvd()}}, D, q8, p + "attn_qkv.bias");
        L.o = make_linear(pool, g, {{p + "attn_output.weight", D}}, d.qd(), q8, p + "attn_output.bias");
        L.gate_up = make_linear(pool, g, {{p + "ffn_fc.weight", F}}, D, q8, p + "ffn_fc.bias");
        L.down = make_linear(pool, g, {{p + "ffn_proj.weight", D}}, F, q8, p + "ffn_proj.bias");
    }
    w.norm = g.floats(norm + ".weight", D);
    w.norm_b = g.floats(norm + ".bias", D);
    w.embed = Embedding(g, embed, D);
    w.d.vocab = w.embed.vocab;
    const size_t rows = static_cast<size_t>(g.tensor(head + ".weight").shape[0]);
    std::vector<float> bias = g.has_tensor(head + ".bias") ? g.floats(head + ".bias", rows) : std::vector<float>();
    if (rows % 16 == 0) {
        w.head = make_linear(pool, g, {{head + ".weight", rows}}, D, q8, bias.empty() ? "" : head + ".bias");
    } else {
        const size_t padded = (rows + 15) / 16 * 16;
        std::vector<float> f = g.floats(head + ".weight", rows * D);
        f.resize(padded * D, 0.f);
        if (!bias.empty()) bias.resize(padded, 0.f);
        w.head = make_linear(pool, f, padded, D, std::move(bias));
    }
    return w;
}

// A Qwen3 stack whose Linears are low-rank factors, with audio.cpp's Libra TTS names: <prefix>N.ln1, ln2, qn, kn and
// <prefix>N.{q,k,v,o,gate,up,down}.U [out, rank] / .V [rank, in] with an optional .b [out]; the final norm `norm`. The
// head and the embedding are left empty (the caller's). q8: keep Q8_0 factors 8-bit.
inline Weights load_lowrank(Pool& pool, const gguf::File& g, Dims d, const std::string& layer_prefix, const std::string& norm, bool q8) {
    d.lowrank = true;
    Weights w;
    w.d = d;
    w.layers.resize(d.layers);
    const size_t D = d.dim, F = d.ffn, qd = d.qd(), kvd = d.kvd();
    const auto rank = [&](const std::string& n) { return static_cast<size_t>(g.tensor(n + ".U").shape.at(1)); };
    const auto U = [&](const std::string& n, size_t out) {
        const size_t r = rank(n);
        return make_linear(pool, g, {{n + ".U", out}}, r, q8, g.has_tensor(n + ".b") ? n + ".b" : "");
    };
    for (size_t l = 0; l < d.layers; ++l) {
        const std::string p = layer_prefix + std::to_string(l) + ".";
        Layer& L = w.layers[l];
        L.in_norm = g.floats(p + "ln1", D);
        L.post_norm = g.floats(p + "ln2", D);
        L.q_norm = g.floats(p + "qn", d.head_dim);
        L.k_norm = g.floats(p + "kn", d.head_dim);
        for (const char* n : {"q", "k", "v", "o", "gate", "up", "down"})
            if (!g.has_tensor(p + n + ".U") || !g.has_tensor(p + n + ".V"))
                throw std::runtime_error("cpu_decoder: " + p + n + " is not a low-rank Linear");
        L.lr_qkv_v = make_linear(pool, g, {{p + "q.V", rank(p + "q")}, {p + "k.V", rank(p + "k")}, {p + "v.V", rank(p + "v")}}, D, q8);
        L.lr_q_u = U(p + "q", qd);
        L.lr_k_u = U(p + "k", kvd);
        L.lr_v_u = U(p + "v", kvd);
        L.lr_o_v = make_linear(pool, g, {{p + "o.V", rank(p + "o")}}, qd, q8);
        L.lr_o_u = U(p + "o", D);
        L.lr_gu_v = make_linear(pool, g, {{p + "gate.V", rank(p + "gate")}, {p + "up.V", rank(p + "up")}}, D, q8);
        L.lr_g_u = U(p + "gate", F);
        L.lr_u_u = U(p + "up", F);
        L.lr_down_v = make_linear(pool, g, {{p + "down.V", rank(p + "down")}}, F, q8);
        L.lr_down_u = U(p + "down", D);
    }
    w.norm = g.floats(norm, D);
    return w;
}

// A Qwen2 stack (Qwen3's layer with q / k / v biases and no q / k norms: forward() skips the norms when a layer has
// none) with Hugging Face's names at prefix ("model.layers."), the final norm and the embedding table; no head (empty:
// forward() is then asked for no logits). q8: keep Q8_0 Linears 8-bit.
inline Weights load_qwen2(Pool& pool, const gguf::File& g, const Dims& d, const std::string& layer_prefix, const std::string& norm,
                          const std::string& embed, bool q8) {
    Weights w;
    w.d = d;
    w.layers.resize(d.layers);
    const size_t D = d.dim, F = d.ffn, qd = d.qd(), kvd = d.kvd();
    for (size_t l = 0; l < d.layers; ++l) {
        const std::string p = layer_prefix + std::to_string(l) + ".";
        Layer& L = w.layers[l];
        L.in_norm = g.floats(p + "input_layernorm.weight", D);
        L.post_norm = g.floats(p + "post_attention_layernorm.weight", D);
        L.qkv = make_linear(pool, g, {{p + "self_attn.q_proj.weight", qd}, {p + "self_attn.k_proj.weight", kvd}, {p + "self_attn.v_proj.weight", kvd}}, D, q8);
        std::vector<float> b = g.floats(p + "self_attn.q_proj.bias", qd);
        for (const char* n : {"self_attn.k_proj.bias", "self_attn.v_proj.bias"}) {
            const std::vector<float> v = g.floats(p + n, kvd);
            b.insert(b.end(), v.begin(), v.end());
        }
        L.qkv.bias = std::move(b);
        L.qkv.fix();
        L.o = make_linear(pool, g, {{p + "self_attn.o_proj.weight", D}}, qd, q8);
        L.gate_up = make_linear(pool, g, {{p + "mlp.gate_proj.weight", F}, {p + "mlp.up_proj.weight", F}}, D, q8);
        L.down = make_linear(pool, g, {{p + "mlp.down_proj.weight", D}}, F, q8);
    }
    w.norm = g.floats(norm, D);
    w.embed = Embedding(g, embed, D);
    w.d.vocab = w.embed.vocab;
    return w;
}

struct KvCache;

// The rows of a cache that token steps elsewhere made (the NPU's memory: npu_lm.hpp) and how the host gets them.
struct KvRows {
    virtual ~KvRows() = default;
    // Rows [from, to) of every layer into c.k and c.v
    virtual void fetch(KvCache& c, size_t from, size_t to) = 0;
};

// The keys and values of every layer in bf16, head by head: k[l], v[l] [kv_heads][capacity][head_dim] (a head's rows
// are one stream for the attention).
//
// With token steps elsewhere (Decoder::step) the rows are in two places: k and v hold rows [0, min(host_rows, len)),
// the rows after them are in `elsewhere`, and rows [0, device_rows) of `elsewhere` are this cache's (the prompt is
// copied there before the first step). Whoever is about to read or write k and v calls sync() or host_write() first:
// the rows are fetched once, then, and not after every step.
struct KvCache {
    size_t cap = 0, len = 0, heads = 0, hd = 0;
    size_t base = 0;                              // the position of row 0 (rows dropped from the front)
    std::vector<avector<uint16_t>> k, v;
    size_t host_rows = SIZE_MAX;                  // k and v hold rows [0, min(host_rows, len))
    size_t device_rows = 0;                       // rows [0, device_rows) of `elsewhere` are this cache's
    std::shared_ptr<KvRows> elsewhere;

    KvCache() = default;
    KvCache(size_t layers, size_t kv_heads, size_t head_dim, size_t capacity) { init(layers, kv_heads, head_dim, capacity); }
    // A copy has all its rows in k and v and nothing elsewhere: two caches never share rows
    KvCache(const KvCache& o) : cap(o.cap), len(o.len), heads(o.heads), hd(o.hd), base(o.base), k(o.k), v(o.v) {
        if (o.host_rows < o.len && o.elsewhere) o.elsewhere->fetch(*this, o.host_rows, o.len);
    }
    KvCache& operator=(const KvCache& o) {
        if (this != &o) {
            KvCache copy(o);
            *this = std::move(copy);
        }
        return *this;
    }
    KvCache(KvCache&&) = default;
    KvCache& operator=(KvCache&&) = default;
    void init(size_t layers, size_t kv_heads, size_t head_dim, size_t capacity) {
        heads = kv_heads;
        hd = head_dim;
        cap = capacity;
        len = 0;
        base = 0;
        host_rows = SIZE_MAX;
        device_rows = 0;
        k.assign(layers, avector<uint16_t>(kv_heads * capacity * head_dim));
        v.assign(layers, avector<uint16_t>(kv_heads * capacity * head_dim));
    }
    // Row j of head h of a layer's keys or values
    static uint16_t* row(avector<uint16_t>& a, size_t cap, size_t hd, size_t h, size_t j) { return a.data() + (h * cap + j) * hd; }
    // The rows made elsewhere into k and v: all the cache's rows are the host's after it
    void sync() {
        if (host_rows < len && elsewhere) elsewhere->fetch(*this, host_rows, len);
        host_rows = SIZE_MAX;
    }
    // The host is about to write rows from p0 on: it has the rows before them, and the copy elsewhere ends at p0
    void host_write(size_t p0) {
        sync();
        device_rows = std::min(device_rows, p0);
    }
    // At least n rows (the rows held are kept; when it grows, by half again at the least)
    void reserve(size_t n) {
        if (n <= cap) return;
        const size_t nc = std::max(n, cap + cap / 2), held = std::min(host_rows, len);
        for (auto* set : {&k, &v})
            for (auto& a : *set) {
                avector<uint16_t> b(heads * nc * hd);
                for (size_t h = 0; h < heads; ++h) std::memcpy(b.data() + h * nc * hd, a.data() + h * cap * hd, held * hd * 2);
                a.swap(b);
            }
        cap = nc;
    }
    // The first n rows dropped (a sliding window's rows no step sees again); the rows left keep their positions
    void drop_front(size_t n) {
        if (n == 0 || n > len) return;
        host_write(0);
        for (auto* set : {&k, &v})
            for (auto& a : *set)
                for (size_t h = 0; h < heads; ++h) std::memmove(a.data() + h * cap * hd, a.data() + (h * cap + n) * hd, (len - n) * hd * 2);
        len -= n;
        base += n;
    }
    size_t bytes() const { return 2 * k.size() * heads * cap * hd * 2; }
};

// Times of the decoder's parts, ms, summed over calls.
struct Times {
    double gemm = 0, attention = 0, other = 0, head = 0;
};

class Decoder {
public:
    Decoder(const Weights& w, Pool& pool) : w_(w), pool_(pool), isa_(cpu_text::best_isa()) {
        const Dims& d = w_.d;
        if (d.heads == 0 || d.kv_heads == 0 || d.heads % d.kv_heads != 0 || d.head_dim % 32 != 0 || d.head_dim > 256)
            throw std::runtime_error("cpu_decoder: unsupported attention shape");
        inv_.resize(d.head_dim / 2);
        for (size_t i = 0; i < inv_.size(); ++i)
            inv_[i] = static_cast<float>(1.0 / std::pow(d.theta, static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(d.head_dim))));
        if (!d.rope_inv.empty()) {
            if (d.rope_inv.size() != inv_.size()) throw std::runtime_error("cpu_decoder: rope_inv is not head_dim / 2 values");
            inv_ = d.rope_inv;
        }
    }

    const Weights& weights() const { return w_; }
    Isa isa() const { return isa_; }
    const std::vector<float>& rope_inv() const { return inv_; }   // the angle a position per pair [head_dim / 2]
    Times times;

    // A token step elsewhere (the NPU's: npu_lm.hpp): asked at the top of forward() for a step of one row. It runs the
    // row x [dim] at the cache's end as forward() does (x overwritten, the cache a row longer, the logits when they are
    // asked for) and says true, or it says false ("not me") and the CPU runs the step.
    std::function<bool(KvCache&, float* x, float* logits)> step;

    // The rows x [R, dim] (their embeddings; overwritten) at positions cache.len .. cache.len + R - 1, appended to the
    // cache; the logits [vocab] of the last row into logits (null: none), or of every row with all_rows ([R, vocab]).
    void forward(KvCache& c, float* x, size_t R, float* logits, bool all_rows = false) {
        if (R == 1 && step && step(c, x, logits)) return;
        c.host_write(c.len);
        if (w_.d.gpt2) return forward_gpt2(c, x, R, logits, all_rows);
        if (w_.d.lowrank) return forward_lowrank(c, x, R, logits, all_rows);
        using namespace cpu_text;
        const Dims& d = w_.d;
        const size_t D = d.dim, F = d.ffn, hd = d.head_dim, H = d.heads, KV = d.kv_heads, qd = d.qd(), kvd = d.kvd();
        const size_t qkvd = qd + 2 * kvd, half = hd / 2, p0 = c.len;
        if (R == 0) return;
        c.reserve(p0 + R);
        const size_t ldx = std::max({D, F, qd}) + 32;
        qkv_.resize(R * qkvd);
        core_.resize(R * qd);
        gu_.resize(R * 2 * F);
        xb_.resize(R * ldx);
        // RoPE of the rows' positions: fp32 angles position x inv, cos and sin in fp32 (transformers' default rope)
        cs_.resize(R * half);
        sn_.resize(R * half);
        for (size_t r = 0; r < R; ++r)
            for (size_t i = 0; i < half; ++i) {
                const float a = static_cast<float>(c.base + p0 + r) * inv_[i];
                cs_[r * half + i] = static_cast<float>(std::cos(static_cast<double>(a)));
                sn_[r * half + i] = static_cast<float>(std::sin(static_cast<double>(a)));
            }
        if (d.rope_mscale != 1.f)
            for (size_t i = 0; i < R * half; ++i) cs_[i] *= d.rope_mscale, sn_[i] *= d.rope_mscale;
        const float scale = d.attn_scale > 0.f ? d.attn_scale : static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (size_t l = 0; l < d.layers; ++l) {
            const Layer& L = w_.layers[l];
            auto t = now();
            rows(R, [&](size_t r) {
                bf16_row(isa_, x + r * D, L.in_norm.data(), rms_scale(x + r * D, D, d.eps), xb_.data() + r * ldx, D);
            });
            times.other += ms(t);
            t = now();
            linear(L.qkv, R, ldx, qkv_.data(), qkvd, false);
            times.gemm += ms(t);
            t = now();
            // q / k RMSNorm per head, RoPE, the keys and values into the cache (bf16; the fp32 rows rounded alike)
            uint16_t* kc = c.k[l].data();
            uint16_t* vc = c.v[l].data();
            rows(R, [&](size_t r) {
                float* row = qkv_.data() + r * qkvd;
                for (size_t h = 0; h < H + KV; ++h) {
                    float* v = row + h * hd;
                    if (!L.q_norm.empty()) rms_row(v, v, hd, h < H ? L.q_norm.data() : L.k_norm.data(), d.eps);   // Qwen2 (load_qwen2): none
                    if (d.rope_pairs) {
                        const float* c = cs_.data() + r * half;
                        const float* s = sn_.data() + r * half;
                        for (size_t i = 0; i < half; ++i) {
                            const float a = v[2 * i], b = v[2 * i + 1];
                            v[2 * i] = a * c[i] - b * s[i];
                            v[2 * i + 1] = b * c[i] + a * s[i];
                        }
                    } else {
                        rotate(v, half, 0, half, cs_.data() + r * half, sn_.data() + r * half);
                    }
                }
                for (size_t kv = 0; kv < 2; ++kv)
                    for (size_t h = 0; h < KV; ++h) {
                        float* f = row + qd + kv * kvd + h * hd;
                        uint16_t* dst = (kv == 0 ? kc : vc) + (h * c.cap + p0 + r) * hd;
                        for (size_t e = 0; e < hd; ++e) {
                            dst[e] = to_bf16(f[e]);
                            f[e] = bf16_to_f32(dst[e]);
                        }
                    }
            });
            times.other += ms(t);
            t = now();
            attend(c, l, p0, R, scale, d.window);
            times.attention += ms(t);
            t = now();
            rows(R, [&](size_t r) { bf16_row(isa_, core_.data() + r * qd, nullptr, 1.f, xb_.data() + r * ldx, qd); });
            times.other += ms(t);
            t = now();
            linear(L.o, R, ldx, x, D, true);
            times.gemm += ms(t);
            t = now();
            rows(R, [&](size_t r) {
                bf16_row(isa_, x + r * D, L.post_norm.data(), rms_scale(x + r * D, D, d.eps), xb_.data() + r * ldx, D);
            });
            times.other += ms(t);
            t = now();
            linear(L.gate_up, R, ldx, gu_.data(), 2 * F, false);
            times.gemm += ms(t);
            t = now();
            rows(R, [&](size_t r) {
                float* g = gu_.data() + r * 2 * F;
                sigmoid_row(isa_, g, F, true);
                bf16_row(isa_, g, g + F, 1.f, xb_.data() + r * ldx, F);
            });
            times.other += ms(t);
            t = now();
            linear(L.down, R, ldx, x, D, true);
            times.gemm += ms(t);
        }
        c.len = p0 + R;
        if (logits) {
            const size_t r0 = all_rows ? 0 : R - 1;
            head_rows(x + r0 * D, R - r0, logits);
        }
    }

    // The final norm of n rows x [n, dim] (in place) and their logits [n, head rows]: the end of forward(), also for
    // rows whose layers ran elsewhere (Qwen3's layer only).
    void head_rows(float* x, size_t n, float* logits) {
        using namespace cpu_text;
        const Dims& d = w_.d;
        const size_t D = d.dim, ldx = D + 32;
        const auto t = now();
        xb_.resize(std::max(xb_.size(), n * ldx));
        rows(n, [&](size_t i) {
            rms_row(x + i * D, x + i * D, D, w_.norm.data(), d.eps);
            bf16_row(isa_, x + i * D, nullptr, 1.f, xb_.data() + i * ldx, D);
        });
        gemm(pool_, isa_, n, {{xb_.data(), ldx, &w_.head, logits, w_.head.out, false}});
        times.head += ms(t);
    }

    // One token step of B sequences at once (Qwen3's or Qwen2's layer): row b of x [B, dim] (overwritten) is the next
    // row of caches[b] (at its own position, appended to it); the GEMMs run over the B rows together (the weights read
    // once), each row's attention over its own cache. The same results as B forward() calls of one row each. With
    // token steps elsewhere (step) every row is asked there first, and the rows it leaves are the CPU's.
    void forward_rows(const std::vector<KvCache*>& caches, float* x) {
        const size_t B = caches.size(), D = w_.d.dim;
        if (!step || B == 0) return forward_rows_cpu(caches, x);
        std::vector<KvCache*> rest;
        std::vector<size_t> at;
        for (size_t b = 0; b < B; ++b)
            if (!step(*caches[b], x + b * D, nullptr)) {
                rest.push_back(caches[b]);
                at.push_back(b);
            }
        if (rest.size() == B) return forward_rows_cpu(caches, x);
        if (rest.empty()) return;
        std::vector<float> xr(rest.size() * D);
        for (size_t i = 0; i < rest.size(); ++i) std::memcpy(xr.data() + i * D, x + at[i] * D, D * sizeof(float));
        forward_rows_cpu(rest, xr.data());
        for (size_t i = 0; i < rest.size(); ++i) std::memcpy(x + at[i] * D, xr.data() + i * D, D * sizeof(float));
    }

    // forward_rows() on the CPU
    void forward_rows_cpu(const std::vector<KvCache*>& caches, float* x) {
        using namespace cpu_text;
        const Dims& d = w_.d;
        if (d.gpt2 || d.lowrank) throw std::runtime_error("cpu_decoder: forward_rows runs Qwen layers only");
        const size_t B = caches.size(), D = d.dim, F = d.ffn, hd = d.head_dim, H = d.heads, KV = d.kv_heads, qd = d.qd(), kvd = d.kvd();
        const size_t qkvd = qd + 2 * kvd, half = hd / 2;
        if (B == 0) return;
        for (KvCache* c : caches) {
            c->host_write(c->len);
            c->reserve(c->len + 1);
        }
        const size_t ldx = std::max({D, F, qd}) + 32;
        avector<float> qkv(B * qkvd), core(B * qd), gu(B * 2 * F);
        avector<uint16_t> xb(B * ldx);
        std::vector<float> cs(B * half), sn(B * half);
        for (size_t b = 0; b < B; ++b)
            for (size_t i = 0; i < half; ++i) {
                const float a = static_cast<float>(caches[b]->len) * inv_[i];
                cs[b * half + i] = static_cast<float>(std::cos(static_cast<double>(a)));
                sn[b * half + i] = static_cast<float>(std::sin(static_cast<double>(a)));
            }
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (size_t l = 0; l < d.layers; ++l) {
            const Layer& L = w_.layers[l];
            for (size_t b = 0; b < B; ++b) bf16_row(isa_, x + b * D, L.in_norm.data(), rms_scale(x + b * D, D, d.eps), xb.data() + b * ldx, D);
            gemm(pool_, isa_, B, {{xb.data(), ldx, &L.qkv, qkv.data(), qkvd, false}});
            for (size_t b = 0; b < B; ++b) {
                KvCache& c = *caches[b];
                float* row = qkv.data() + b * qkvd;
                for (size_t h = 0; h < H + KV; ++h) {
                    float* v = row + h * hd;
                    if (!L.q_norm.empty()) rms_row(v, v, hd, h < H ? L.q_norm.data() : L.k_norm.data(), d.eps);
                    if (d.rope_pairs) {
                        // adjacent pairs as forward() rotates them (Llama 3's own layout: HeartMuLa's backbone)
                        const float* c = cs.data() + b * half;
                        const float* s = sn.data() + b * half;
                        for (size_t i = 0; i < half; ++i) {
                            const float a0 = v[2 * i], b0 = v[2 * i + 1];
                            v[2 * i] = a0 * c[i] - b0 * s[i];
                            v[2 * i + 1] = b0 * c[i] + a0 * s[i];
                        }
                    } else {
                        rotate(v, half, 0, half, cs.data() + b * half, sn.data() + b * half);
                    }
                }
                for (size_t kv = 0; kv < 2; ++kv)
                    for (size_t h = 0; h < KV; ++h) {
                        float* f = row + qd + kv * kvd + h * hd;
                        uint16_t* dst = (kv == 0 ? c.k[l].data() : c.v[l].data()) + (h * c.cap + c.len) * hd;
                        for (size_t e = 0; e < hd; ++e) {
                            dst[e] = to_bf16(f[e]);
                            f[e] = bf16_to_f32(dst[e]);
                        }
                    }
                // the row's attention over its cache (attend() reads the step's row from qkv_, writes core_)
                qkv_.resize(qkvd);
                core_.resize(qd);
                std::memcpy(qkv_.data(), row, qkvd * sizeof(float));
                attend(c, l, c.len, 1, scale);
                std::memcpy(core.data() + b * qd, core_.data(), qd * sizeof(float));
            }
            for (size_t b = 0; b < B; ++b) bf16_row(isa_, core.data() + b * qd, nullptr, 1.f, xb.data() + b * ldx, qd);
            gemm(pool_, isa_, B, {{xb.data(), ldx, &L.o, x, D, true}});
            for (size_t b = 0; b < B; ++b) bf16_row(isa_, x + b * D, L.post_norm.data(), rms_scale(x + b * D, D, d.eps), xb.data() + b * ldx, D);
            gemm(pool_, isa_, B, {{xb.data(), ldx, &L.gate_up, gu.data(), 2 * F, false}});
            for (size_t b = 0; b < B; ++b) {
                float* g = gu.data() + b * 2 * F;
                sigmoid_row(isa_, g, F, true);
                bf16_row(isa_, g, g + F, 1.f, xb.data() + b * ldx, F);
            }
            gemm(pool_, isa_, B, {{xb.data(), ldx, &L.down, x, D, true}});
        }
        for (KvCache* c : caches) ++c->len;
    }

    // The embeddings of ids into x [n, dim].
    void embed(const int32_t* ids, size_t n, float* x) const {
        for (size_t i = 0; i < n; ++i) w_.embed.row(ids[i], x + i * w_.d.dim);
    }

    // y = bf16(LayerNorm(x) w + b) for one row of n values (the mean and variance in double, as ggml_norm sums).
    static void layer_norm_bf16(Isa isa, const float* x, const float* w, const float* b, float eps, float* tmp, uint16_t* y, size_t n) {
        double s = 0, sq = 0;
        for (size_t i = 0; i < n; ++i) s += x[i];
        const double mean = s / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) {
            const double v = x[i] - mean;
            sq += v * v;
        }
        const float m = static_cast<float>(mean), inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps));
        for (size_t i = 0; i < n; ++i) tmp[i] = (x[i] - m) * inv * w[i] + b[i];
        cpu_text::bf16_row(isa, tmp, nullptr, 1.f, y, n);
    }

    static float gelu_tanh(float v) {
        return 0.5f * v * (1.f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }

private:
    // GPT-2's layers (load_gpt2) over the R new rows; as forward(), the logits' row count the head's (padded) outputs
    void forward_gpt2(KvCache& c, float* x, size_t R, float* logits, bool all_rows) {
        using namespace cpu_text;
        const Dims& d = w_.d;
        const size_t D = d.dim, F = d.ffn, hd = d.head_dim, H = d.heads, KV = d.kv_heads, qd = d.qd(), kvd = d.kvd();
        const size_t qkvd = qd + 2 * kvd, p0 = c.len;
        if (R == 0) return;
        c.reserve(p0 + R);
        const size_t ldx = std::max({D, F, qd}) + 32;
        qkv_.resize(R * qkvd);
        core_.resize(R * qd);
        gu_.resize(R * F);
        xb_.resize(R * ldx);
        ln_.resize(R * D);
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (size_t l = 0; l < d.layers; ++l) {
            const Layer& L = w_.layers[l];
            auto t = now();
            rows(R, [&](size_t r) {
                layer_norm_bf16(isa_, x + r * D, L.in_norm.data(), L.in_norm_b.data(), d.eps, ln_.data() + r * D, xb_.data() + r * ldx, D);
            });
            times.other += ms(t);
            t = now();
            linear(L.qkv, R, ldx, qkv_.data(), qkvd, false);
            times.gemm += ms(t);
            t = now();
            // the keys and values into the cache (bf16; the fp32 rows rounded alike)
            uint16_t* kc = c.k[l].data();
            uint16_t* vc = c.v[l].data();
            rows(R, [&](size_t r) {
                float* row = qkv_.data() + r * qkvd;
                for (size_t kv = 0; kv < 2; ++kv)
                    for (size_t h = 0; h < KV; ++h) {
                        float* f = row + qd + kv * kvd + h * hd;
                        uint16_t* dst = (kv == 0 ? kc : vc) + (h * c.cap + p0 + r) * hd;
                        for (size_t e = 0; e < hd; ++e) {
                            dst[e] = to_bf16(f[e]);
                            f[e] = bf16_to_f32(dst[e]);
                        }
                    }
            });
            (void)H;
            times.other += ms(t);
            t = now();
            attend(c, l, p0, R, scale);
            times.attention += ms(t);
            t = now();
            rows(R, [&](size_t r) { bf16_row(isa_, core_.data() + r * qd, nullptr, 1.f, xb_.data() + r * ldx, qd); });
            times.other += ms(t);
            t = now();
            linear(L.o, R, ldx, x, D, true);
            times.gemm += ms(t);
            t = now();
            rows(R, [&](size_t r) {
                layer_norm_bf16(isa_, x + r * D, L.post_norm.data(), L.post_norm_b.data(), d.eps, ln_.data() + r * D, xb_.data() + r * ldx, D);
            });
            times.other += ms(t);
            t = now();
            linear(L.gate_up, R, ldx, gu_.data(), F, false);
            times.gemm += ms(t);
            t = now();
            rows(R, [&](size_t r) {
                float* g = gu_.data() + r * F;
                for (size_t i = 0; i < F; ++i) g[i] = gelu_tanh(g[i]);
                bf16_row(isa_, g, nullptr, 1.f, xb_.data() + r * ldx, F);
            });
            times.other += ms(t);
            t = now();
            linear(L.down, R, ldx, x, D, true);
            times.gemm += ms(t);
        }
        c.len = p0 + R;
        if (logits) {
            const auto t = now();
            const size_t r0 = all_rows ? 0 : R - 1, n = R - r0;
            rows(n, [&](size_t i) {
                layer_norm_bf16(isa_, x + (r0 + i) * D, w_.norm.data(), w_.norm_b.data(), d.eps, ln_.data() + i * D, xb_.data() + i * ldx, D);
            });
            gemm(pool_, isa_, n, {{xb_.data(), ldx, &w_.head, logits, w_.head.out, false}});
            times.head += ms(t);
        }
    }

    // y (+)= U (V xb_) for a low-rank Linear, or for V's stacked over several U's (us: each U, its output and whether
    // it adds, the U's taking consecutive slices of the product): the product rounded to bf16 between the two GEMMs
    struct LrOut {
        const DLinear* u;
        float* y;
        bool add;
    };
    void lowrank(const DLinear& v, size_t R, size_t ldx, const std::vector<LrOut>& us, size_t ldy) {
        using namespace cpu_text;
        const size_t r = v.out, ldr = r + 32;
        lr_.resize(R * r);
        lrb_.resize(R * ldr);
        gemm(pool_, isa_, R, {{xb_.data(), ldx, &v, lr_.data(), r, false}});
        rows(R, [&](size_t i) { bf16_row(isa_, lr_.data() + i * r, nullptr, 1.f, lrb_.data() + i * ldr, r); });
        std::vector<Gemm> batch;
        size_t off = 0;
        for (const LrOut& o : us) {
            batch.push_back({lrb_.data() + off, ldr, o.u, o.y, ldy, o.add});
            off += o.u->in;
        }
        if (off != r) throw std::runtime_error("cpu_decoder: a low-rank Linear's factors do not match");
        gemm(pool_, isa_, R, batch);
    }

    // Qwen3's layers with low-rank Linears (load_lowrank) over the R new rows, as forward(); the rows whose logits are
    // asked for (the last, or all with all_rows) are left in x after the final norm, also when logits is null, and
    // the logits are computed only when the head has weights
    void forward_lowrank(KvCache& c, float* x, size_t R, float* logits, bool all_rows) {
        using namespace cpu_text;
        const Dims& d = w_.d;
        const size_t D = d.dim, F = d.ffn, hd = d.head_dim, H = d.heads, KV = d.kv_heads, qd = d.qd(), kvd = d.kvd();
        const size_t qkvd = qd + 2 * kvd, half = hd / 2, p0 = c.len;
        if (R == 0) return;
        c.reserve(p0 + R);
        const size_t ldx = std::max({D, F, qd}) + 32;
        qkv_.resize(R * qkvd);
        core_.resize(R * qd);
        gu_.resize(R * 2 * F);
        xb_.resize(R * ldx);
        cs_.resize(R * half);
        sn_.resize(R * half);
        for (size_t r = 0; r < R; ++r)
            for (size_t i = 0; i < half; ++i) {
                const float a = static_cast<float>(p0 + r) * inv_[i];
                cs_[r * half + i] = static_cast<float>(std::cos(static_cast<double>(a)));
                sn_[r * half + i] = static_cast<float>(std::sin(static_cast<double>(a)));
            }
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (size_t l = 0; l < d.layers; ++l) {
            const Layer& L = w_.layers[l];
            auto t = now();
            rows(R, [&](size_t r) {
                bf16_row(isa_, x + r * D, L.in_norm.data(), rms_scale(x + r * D, D, d.eps), xb_.data() + r * ldx, D);
            });
            times.other += ms(t);
            t = now();
            lowrank(L.lr_qkv_v, R, ldx, {{&L.lr_q_u, qkv_.data(), false}, {&L.lr_k_u, qkv_.data() + qd, false}, {&L.lr_v_u, qkv_.data() + qd + kvd, false}}, qkvd);
            times.gemm += ms(t);
            t = now();
            uint16_t* kc = c.k[l].data();
            uint16_t* vc = c.v[l].data();
            rows(R, [&](size_t r) {
                float* row = qkv_.data() + r * qkvd;
                for (size_t h = 0; h < H + KV; ++h) {
                    float* v = row + h * hd;
                    rms_row(v, v, hd, h < H ? L.q_norm.data() : L.k_norm.data(), d.eps);
                    rotate(v, half, 0, half, cs_.data() + r * half, sn_.data() + r * half);
                }
                for (size_t kv = 0; kv < 2; ++kv)
                    for (size_t h = 0; h < KV; ++h) {
                        float* f = row + qd + kv * kvd + h * hd;
                        uint16_t* dst = (kv == 0 ? kc : vc) + (h * c.cap + p0 + r) * hd;
                        for (size_t e = 0; e < hd; ++e) {
                            dst[e] = to_bf16(f[e]);
                            f[e] = bf16_to_f32(dst[e]);
                        }
                    }
            });
            times.other += ms(t);
            t = now();
            attend(c, l, p0, R, scale);
            times.attention += ms(t);
            t = now();
            rows(R, [&](size_t r) { bf16_row(isa_, core_.data() + r * qd, nullptr, 1.f, xb_.data() + r * ldx, qd); });
            lowrank(L.lr_o_v, R, ldx, {{&L.lr_o_u, x, true}}, D);
            rows(R, [&](size_t r) {
                bf16_row(isa_, x + r * D, L.post_norm.data(), rms_scale(x + r * D, D, d.eps), xb_.data() + r * ldx, D);
            });
            lowrank(L.lr_gu_v, R, ldx, {{&L.lr_g_u, gu_.data(), false}, {&L.lr_u_u, gu_.data() + F, false}}, 2 * F);
            rows(R, [&](size_t r) {
                float* g = gu_.data() + r * 2 * F;
                sigmoid_row(isa_, g, F, true);
                bf16_row(isa_, g, g + F, 1.f, xb_.data() + r * ldx, F);
            });
            lowrank(L.lr_down_v, R, ldx, {{&L.lr_down_u, x, true}}, D);
            times.gemm += ms(t);
        }
        c.len = p0 + R;
        const auto t = now();
        const size_t r0 = all_rows ? 0 : R - 1, n = R - r0;
        rows(n, [&](size_t i) { rms_row(x + (r0 + i) * D, x + (r0 + i) * D, D, w_.norm.data(), d.eps); });
        if (logits && w_.head.out) {
            rows(n, [&](size_t i) { bf16_row(isa_, x + (r0 + i) * D, nullptr, 1.f, xb_.data() + i * ldx, D); });
            gemm(pool_, isa_, n, {{xb_.data(), ldx, &w_.head, logits, w_.head.out, false}});
        }
        times.head += ms(t);
    }

    using clock = std::chrono::steady_clock;
    static clock::time_point now() { return clock::now(); }
    static double ms(clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); }

    // y (+)= xb_ W^T of a layer's Linear
    void linear(const DLinear& L, size_t R, size_t ldx, float* y, size_t ldy, bool add) {
        if (add && w_.d.residual != 1.f) {
            // y += residual (xb_ W^T)
            ext_.resize(R * L.out);
            gemm(pool_, isa_, R, {{xb_.data(), ldx, &L, ext_.data(), L.out, false}});
            const float m = w_.d.residual;
            rows(R, [&](size_t r) {
                float* yr = y + r * ldy;
                const float* e = ext_.data() + r * L.out;
                for (size_t n = 0; n < L.out; ++n) yr[n] += m * e[n];
            });
            return;
        }
        gemm(pool_, isa_, R, {{xb_.data(), ldx, &L, y, ldy, add}});
    }

    // fn(r) for the rows: on this thread when they are few (waking the pool costs more than a few rows' work)
    template <class Fn>
    void rows(size_t R, const Fn& fn) {
        if (R <= 64) {
            for (size_t r = 0; r < R; ++r) fn(r);
        } else {
            pool_.run(R, fn);
        }
    }

    // Attention of the R new rows over the cache (row r sees keys 0 .. p0 + r), the keys in chunks of CH over the
    // threads (split-K, merged by their maxima). A job is one key / value head, one chunk and a block of up to RB rows:
    // each key and value row is read once for the block's rows and the query heads of its group.
    // window: a row sees the last `window` keys only, itself included (0: all).
    void attend(const KvCache& c, size_t l, size_t p0, size_t R, float scale, size_t window = 0) {
        // the first key row r sees
        const auto low = [&](size_t r) { return window > 0 && p0 + r + 1 > window ? p0 + r + 1 - window : size_t(0); };
        const size_t first = low(0);
        const Dims& d = w_.d;
        const size_t H = d.heads, KV = d.kv_heads, hd = d.head_dim, qd = d.qd(), kvd = d.kvd(), qkvd = qd + 2 * kvd;
        constexpr size_t CH = 256, RB = 64;
        const size_t G = H / KV, n_all = p0 + R, chunks = (n_all - first + CH - 1) / CH, Q = R * G, blocks = (R + RB - 1) / RB;
        // the keys row r sees end at `last(r)` (exclusive): p0 + r + 1, or all of them when the rows are bidirectional
        const bool both = d.bidirectional;
        part_m_.assign(KV * chunks * Q, -std::numeric_limits<float>::infinity());
        part_z_.assign(KV * chunks * Q, 0.f);
        part_o_.resize(KV * chunks * Q * hd);
        // Jobs whose block sees some key of the chunk (the rows of a block before a chunk see none of it)
        jobs_.clear();
        for (size_t g = 0; g < KV; ++g)
            for (size_t ch = 0; ch < chunks; ++ch)
                for (size_t b = 0; b < blocks; ++b)
                    if ((both || first + ch * CH <= p0 + std::min(R, (b + 1) * RB) - 1) && first + ch * CH + CH > low(b * RB)) jobs_.push_back({g, ch, b});
        const auto job_fn = [&](size_t j) {
            const size_t g = jobs_[j].g, ch = jobs_[j].ch, b = jobs_[j].b;
            const size_t j0 = first + ch * CH, nj = std::min(n_all, j0 + CH) - j0, r0 = b * RB, r1 = std::min(R, r0 + RB);
            const size_t nq = (r1 - r0) * G;
            thread_local std::vector<float> sbuf;
            thread_local std::vector<const float*> qs;
            thread_local std::vector<size_t> nv, lo;
            sbuf.resize(nq * CH);
            qs.resize(nq);
            nv.resize(nq);
            lo.resize(nq);
            for (size_t r = r0; r < r1; ++r)
                for (size_t h = 0; h < G; ++h) {
                    const size_t i = (r - r0) * G + h;
                    qs[i] = qkv_.data() + r * qkvd + (g * G + h) * hd;
                    nv[i] = both ? nj : std::min(nj, p0 + r + 1 > j0 ? p0 + r + 1 - j0 : 0);
                    lo[i] = low(r) > j0 ? low(r) - j0 : 0;
                }
            const size_t base = (g * chunks + ch) * Q + r0 * G;
            const uint16_t* kc = c.k[l].data() + (g * c.cap + j0) * hd;
            const uint16_t* vc = c.v[l].data() + (g * c.cap + j0) * hd;
#if CPU_TEXT_X86
            if (isa_ == Isa::avx512bf16) {
                detail::attend_chunk_avx512(qs.data(), lo.data(), nv.data(), nq, kc, vc, hd, nj, hd, scale, sbuf.data(), CH, part_m_.data() + base,
                                            part_z_.data() + base, part_o_.data() + base * hd);
                return;
            }
#endif
            detail::attend_chunk_scalar(qs.data(), lo.data(), nv.data(), nq, kc, vc, hd, nj, hd, scale, sbuf.data(), CH, part_m_.data() + base,
                                        part_z_.data() + base, part_o_.data() + base * hd);
        };
        if (jobs_.size() == 1) job_fn(0);
        else pool_.run(jobs_.size(), job_fn);
        // Merge the chunks
        rows(KV * Q, [&](size_t gq) {
            const size_t g = gq / Q, qi = gq % Q, r = qi / G, h = qi % G;
            float M = -std::numeric_limits<float>::infinity();
            for (size_t ch = 0; ch < chunks; ++ch) M = std::max(M, part_m_[(g * chunks + ch) * Q + qi]);
            double z = 0;
            float acc[256];
            std::fill(acc, acc + hd, 0.f);
            for (size_t ch = 0; ch < chunks; ++ch) {
                const size_t idx = (g * chunks + ch) * Q + qi;
                if (part_m_[idx] == -std::numeric_limits<float>::infinity()) continue;
                const float wgt = std::exp(part_m_[idx] - M);
                z += static_cast<double>(part_z_[idx]) * wgt;
                axpy(wgt, part_o_.data() + idx * hd, acc, hd);
            }
            float* out = core_.data() + r * qd + (g * G + h) * hd;
            const float inv = static_cast<float>(1.0 / z);
            for (size_t e = 0; e < hd; ++e) out[e] = acc[e] * inv;
        });
    }

    static float dot(const float* a, const float* b, size_t n) {
#if CPU_TEXT_X86
        return dot_avx512(a, b, n);
#else
        float s = 0.f;
        for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
#endif
    }
    static void axpy(float a, const float* x, float* y, size_t n) {
#if CPU_TEXT_X86
        axpy_avx512(a, x, y, n);
#else
        for (size_t i = 0; i < n; ++i) y[i] += a * x[i];
#endif
    }
#if CPU_TEXT_X86
    CPU_TEXT_AVX512BF16 static float dot_avx512(const float* a, const float* b, size_t n) {
        __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
        for (size_t i = 16; i < n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
        return _mm512_reduce_add_ps(acc);
    }
    CPU_TEXT_AVX512BF16 static void axpy_avx512(float a, const float* x, float* y, size_t n) {
        const __m512 av = _mm512_set1_ps(a);
        for (size_t i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(av, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    }
#endif

    struct AttJob {
        size_t g, ch, b;
    };

    const Weights& w_;
    Pool& pool_;
    Isa isa_;
    std::vector<AttJob> jobs_;
    std::vector<float> inv_, cs_, sn_, part_m_, part_z_, part_o_;
    avector<float> qkv_, core_, gu_, ext_, ln_, lr_;
    avector<uint16_t> xb_, lrb_;
};

// ---------------------------------------------------------------------------------------------------- sampling

// The index of the largest of n values (the first of equals).
inline int32_t argmax(const float* v, size_t n) {
    return static_cast<int32_t>(std::max_element(v, v + n) - v);
}

// A token from logits: greedy at temperature <= 0, else softmax(logits / temperature) over the top_k (0: all) whose
// probabilities sum to top_p (1: all).
inline int32_t sample(const float* logits, size_t n, float temperature, size_t top_k, float top_p, std::mt19937_64& rng) {
    if (temperature <= 0.f) return argmax(logits, n);
    std::vector<std::pair<float, int32_t>> c(n);
    for (size_t i = 0; i < n; ++i) c[i] = {logits[i] / temperature, static_cast<int32_t>(i)};
    const size_t k = top_k == 0 ? n : std::min(top_k, n);
    std::partial_sort(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(k), c.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    c.resize(k);
    const float mx = c[0].first;
    double z = 0;
    for (auto& e : c) z += (e.first = std::exp(e.first - mx));
    double cum = 0;
    size_t keep = 0;
    for (; keep < c.size(); ++keep) {
        cum += c[keep].first / z;
        if (cum >= top_p) {
            ++keep;
            break;
        }
    }
    keep = std::max<size_t>(1, std::min(keep, c.size()));
    double zk = 0;
    for (size_t i = 0; i < keep; ++i) zk += c[i].first;
    std::uniform_real_distribution<double> u(0.0, zk);
    double t = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        t -= c[i].first;
        if (t <= 0) return c[i].second;
    }
    return c[keep - 1].second;
}

}  // namespace open_diffusion::cpu_decoder

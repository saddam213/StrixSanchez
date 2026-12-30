// ACE-Step 1.5's audio VAE decoder on the CPU: the DiT's latents [frames, 64] at 25 Hz to the stereo 48 kHz audio the
// pipeline writes to the wav (kernels/utilities/dit-chain/export_oobleck.py writes the weights and the bundle's
// "vae_audio" entry; the sizes below are that entry's).
//
//   The network (diffusers models/autoencoders/autoencoder_oobleck.py, OobleckDecoder as AutoencoderOobleck.decode
//     runs it): conv1 (kernel 7, 64 -> 2048 channels), five blocks, then snake and conv2 (kernel 7, 128 -> 2
//     channels, no bias). A block (OobleckDecoderBlock) is snake, a transposed conv of stride s (kernel 2s, padding
//     ceil(s / 2), so s output samples an input sample) that halves the channels, and three residual units of
//     dilation 1, 3 and 9: x += conv2(snake(conv1(snake(x)))), conv1 of kernel 7 (padding 3 d), conv2 of kernel 1.
//     The strides 10, 6, 4, 4, 2 take 25 Hz to 250, 1500, 6000, 24000 and 48000 Hz and the channels 2048 to 1024,
//     512, 256, 128, 128. Snake (Snake1d, log scale) is x + sin(a x)^2 / b per channel, a = exp(alpha), 1 / b = 1 /
//     (exp(beta) + 1e-9), which the export stores. Every conv pads with zeros and is weight-normed, W = v g / ||v||
//     with the norm per output channel of a conv and per input channel of a transposed conv; the export folds it
//     into a factor per channel (scale), so the checkpoint's bf16 v is kept as it is: a conv's sums are scaled per
//     output in its epilogue, a transposed conv's inputs per channel by the snake that makes them.
//   The pipeline (pipeline_ace_step.py): the DiT's latents [frames, 64], transposed to the VAE's [64, frames] (here
//     they are read as they are), vae.decode, then if the peak |sample| is over 1 the audio is divided by it, and it
//     is scaled to a peak of -1 dBFS (peak_db). decode() returns that, decode_raw() the decoder's own output.
//
// The activations are time-major, [rows, channels], a row a sample. A conv is then a GEMM over the rows: the input
// rows of tap j are the output rows shifted by (j - 3) d, so the taps sum into one product of K = 7 C inputs without
// an im2col. A transposed conv is s such GEMMs, one per output phase p (output t with (t + pad) % s == p), each of two
// taps: input rows q = (t + pad) / s and q - 1. The weights are packed by the export in groups of 64 outputs
// ("conv64"); a job is one group for a block of rows, the inputs taken up to 1024 at a time, widened from bf16 to an
// fp32 copy that stays in the core's L2 (a thread reuses it while its jobs take the same inputs: a group of the
// 128-channel layers is one such chunk), and the sums kept in a 64-wide strip per row. The tile is 6 rows by 64
// outputs in 24 AVX-512 registers (6 by 16 in AVX2, plain C++ without either): fp32 FMAs, fp32 activations. Each
// output's sum runs over its inputs in order, so the result depends neither on the threads nor on the chunks. The
// scale, the bias, the residual add and the snake that follows are the GEMM's epilogue (a vectorized sin: Cody-Waite
// reduction to [-pi/4, pi/4] and Cephes' polynomials), so a residual unit is two passes over its rows and no layer
// runs a snake of its own.
//
// A sample depends on about 10 latent frames to each side of it, so a long clip is decoded in chunks of frames: a
// chunk's samples need each layer's rows over the chunk widened by what the layers after it see, and are computed
// from exactly those, zero rows outside the clip as the convs pad. The result is the one-chunk result bit for bit and
// the wider rows cost a few percent at 64 frames a chunk. The memory is the weights (169 MB, read at load in one
// unbuffered read) and three activation buffers sized for a chunk's widest stage (48 kHz x 128 channels, 1 MB a frame
// each) besides the output. A decode runs on the machine's hardware threads (set_threads), started for the call and
// joined before it returns, with denormals flushed to zero on them; the calling thread's MXCSR is restored.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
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

// The AVX-512 kernels' instruction set: MSVC compiles any intrinsic as it is, GCC and Clang need the function's target.
#if CPU_TEXT_X86 && (defined(__GNUC__) || defined(__clang__))
#define OOBLECK_AVX512 __attribute__((target("avx512f,avx2,fma")))
#else
#define OOBLECK_AVX512
#endif

namespace open_diffusion::oobleck {

namespace ops {

// The threads, the aligned storage and the weight read are cpu_text.hpp's; the GEMM here is fp32.
using cpu_text::avector;
using cpu_text::Pool;

// The GEMM's instruction set: AVX-512 (F), AVX2 with FMA, or plain C++.
enum class Isa { scalar, avx2, avx512 };

inline const char* isa_name(Isa isa) { return isa == Isa::avx512 ? "avx512" : isa == Isa::avx2 ? "avx2" : "scalar"; }

// The best one this CPU and OS run (CPUID and XCR0).
inline Isa best_isa() {
#if CPU_TEXT_X86
    unsigned r[4] = {};
    const auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int v[4];
        __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
        for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(v[i]);
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return Isa::scalar;
    cpuid(1, 0);
    const bool fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!osxsave || !avx) return Isa::scalar;
#if defined(_MSC_VER)
    const uint64_t xcr0 = _xgetbv(0);
#else
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const uint64_t xcr0 = (static_cast<uint64_t>(hi) << 32) | lo;
#endif
    cpuid(7, 0);
    const bool avx2 = (r[1] >> 5) & 1, avx512f = (r[1] >> 16) & 1;
    if (avx512f && avx2 && fma && (xcr0 & 0xE6) == 0xE6) return Isa::avx512;
    if (avx2 && fma && (xcr0 & 0x6) == 0x6) return Isa::avx2;
#endif
    return Isa::scalar;
}

constexpr size_t PANEL = 64;                                                  // a weight group's outputs
constexpr size_t MR = 6;                                                      // a tile's rows
constexpr size_t KC = 1024;                                                   // inputs a job takes at a time
constexpr size_t MAX_TAPS = 16;

// A run of a tile's inputs: x[off + k] of its row, for k in [0, n); the weights follow on.
struct Seg {
    ptrdiff_t off;
    size_t n;
};

// A conv as a GEMM over rows m in [0, rows): out row m = sum_j sum_c x[(m + off[j]) ldx + c] v[j cin + c], v bf16
// packed "conv64" ([n / 64][taps cin][64]). The epilogue: v = that times scale (if any) plus bias (if any), plus
// y[m] with add; y[m] = v (y non-null, row m at y + m ystep); s[m] = snake(v) times post (if any) (s non-null, at
// s + m sstep; snake [2][n]: a, 1 / b). w32: the same weights in fp32 (64-byte aligned), read as they are instead of
// w (MiniMax-H3's audio decoder, h3v_audio.hpp).
struct Conv {
    const float* x;
    size_t ldx;
    std::array<ptrdiff_t, MAX_TAPS> off;
    size_t taps, cin;
    const uint16_t* w;
    const float* w32;
    const float* scale;
    const float* bias;
    size_t n, rows;
    float* y;
    size_t ystep;
    bool add;
    float* s;
    size_t sstep;
    const float* snake;
    const float* post;
};

// sin(u)^2 = sin(r)^2 or cos(r)^2 with u = r + j pi / 2, |r| <= pi / 4 (Cody-Waite, pi / 2 in three floats with
// FMAs), by Cephes' sinf / cosf polynomials; the sign does not matter. About 1 ulp for |u| up to 1e5 (the decoder's
// stay under 10).
constexpr float TWO_BY_PI = 0.636619746685028076171875f;
constexpr float PI2_A = 1.57079637050628662109375f, PI2_B = -4.37113882867379300296306610107421875e-08f,
                PI2_C = -1.71512451000588190e-15f;
constexpr float SIN_1 = -1.6666654611e-1f, SIN_2 = 8.3321608736e-3f, SIN_3 = -1.9515295891e-4f;
constexpr float COS_1 = 4.166664568298827e-2f, COS_2 = -1.388731625493765e-3f, COS_3 = 2.443315711809948e-5f;

inline float sin2(float u) {
    const float s = std::sin(u);
    return s * s;
}

#if CPU_TEXT_X86
OOBLECK_AVX512 inline __m512 sin2_avx512(__m512 u) {
    const __m512 j = _mm512_roundscale_ps(_mm512_mul_ps(u, _mm512_set1_ps(TWO_BY_PI)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(j, _mm512_set1_ps(PI2_A), u);
    r = _mm512_fnmadd_ps(j, _mm512_set1_ps(PI2_B), r);
    r = _mm512_fnmadd_ps(j, _mm512_set1_ps(PI2_C), r);
    const __m512 z = _mm512_mul_ps(r, r);
    __m512 ps = _mm512_fmadd_ps(_mm512_set1_ps(SIN_3), z, _mm512_set1_ps(SIN_2));
    ps = _mm512_fmadd_ps(ps, z, _mm512_set1_ps(SIN_1));
    ps = _mm512_fmadd_ps(_mm512_mul_ps(ps, z), r, r);
    __m512 pc = _mm512_fmadd_ps(_mm512_set1_ps(COS_3), z, _mm512_set1_ps(COS_2));
    pc = _mm512_fmadd_ps(pc, z, _mm512_set1_ps(COS_1));
    pc = _mm512_fmadd_ps(_mm512_mul_ps(pc, z), z, _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), z, _mm512_set1_ps(1.f)));
    const __mmask16 odd = _mm512_test_epi32_mask(_mm512_cvtps_epi32(j), _mm512_set1_epi32(1));
    const __m512 v = _mm512_mask_blend_ps(odd, ps, pc);
    return _mm512_mul_ps(v, v);
}

CPU_TEXT_AVX2 inline __m256 sin2_avx2(__m256 u) {
    const __m256 j = _mm256_round_ps(_mm256_mul_ps(u, _mm256_set1_ps(TWO_BY_PI)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(j, _mm256_set1_ps(PI2_A), u);
    r = _mm256_fnmadd_ps(j, _mm256_set1_ps(PI2_B), r);
    r = _mm256_fnmadd_ps(j, _mm256_set1_ps(PI2_C), r);
    const __m256 z = _mm256_mul_ps(r, r);
    __m256 ps = _mm256_fmadd_ps(_mm256_set1_ps(SIN_3), z, _mm256_set1_ps(SIN_2));
    ps = _mm256_fmadd_ps(ps, z, _mm256_set1_ps(SIN_1));
    ps = _mm256_fmadd_ps(_mm256_mul_ps(ps, z), r, r);
    __m256 pc = _mm256_fmadd_ps(_mm256_set1_ps(COS_3), z, _mm256_set1_ps(COS_2));
    pc = _mm256_fmadd_ps(pc, z, _mm256_set1_ps(COS_1));
    pc = _mm256_fmadd_ps(_mm256_mul_ps(pc, z), z, _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), z, _mm256_set1_ps(1.f)));
    const __m256i odd = _mm256_and_si256(_mm256_cvtps_epi32(j), _mm256_set1_epi32(1));
    const __m256 v = _mm256_blendv_ps(ps, pc, _mm256_castsi256_ps(_mm256_cmpeq_epi32(odd, _mm256_set1_epi32(1))));
    return _mm256_mul_ps(v, v);
}

// n bf16 values (n % 16 == 0) to fp32.
OOBLECK_AVX512 inline void widen_avx512(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; i += 16) {
        const __m512i v = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm512_store_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(v, 16)));
    }
}

CPU_TEXT_AVX2 inline void widen_avx2(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
        _mm256_store_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(v, 16)));
    }
}

// The tiles' accumulators are named variables a<row><vector>, each statement unrolled by the macros below for the
// MR of the instantiation: MSVC keeps an array of them on the stack.
#define OOBLECK_ROW(f, r) f(r, 0) f(r, 1) f(r, 2) f(r, 3)
#define OOBLECK_TILE(f) OOBLECK_ROW(f, 0) OOBLECK_ROW(f, 1) OOBLECK_ROW(f, 2) OOBLECK_ROW(f, 3) OOBLECK_ROW(f, 4) OOBLECK_ROW(f, 5)
#define OOBLECK_ROWS(f) f(0) f(1) f(2) f(3) f(4) f(5)

// R rows by the group's 64 outputs: acc (the strip, [R][64]) = acc (load) or 0, then per input one 64-byte load of
// each of the 4 vectors of weights, a broadcast of each row's input and 4 R FMAs; acc = the sums. x is the tile's
// first row, w the group (fp32) at the first input of seg.
template <int R>
OOBLECK_AVX512 inline void tile_avx512(const float* x, size_t ldx, const Seg* seg, size_t nseg, const float* w,
                                       float* acc, bool load) {
#define OOBLECK_DECLARE(r, v) __m512 a##r##v = _mm512_setzero_ps();
#define OOBLECK_LOAD(r, v) \
    if constexpr (R > r) a##r##v = _mm512_load_ps(acc + r * PANEL + v * 16);
#define OOBLECK_POINTER(r) const float* x##r = xs + (R > r ? r : 0) * ldx;
#define OOBLECK_DOT(r)                                                    \
    if constexpr (R > r) {                                                \
        const __m512 xr = _mm512_set1_ps(x##r[k]);                        \
        a##r##0 = _mm512_fmadd_ps(xr, w0, a##r##0);                       \
        a##r##1 = _mm512_fmadd_ps(xr, w1, a##r##1);                       \
        a##r##2 = _mm512_fmadd_ps(xr, w2, a##r##2);                       \
        a##r##3 = _mm512_fmadd_ps(xr, w3, a##r##3);                       \
    }
#define OOBLECK_STORE(r, v) \
    if constexpr (R > r) _mm512_store_ps(acc + r * PANEL + v * 16, a##r##v);
    OOBLECK_TILE(OOBLECK_DECLARE)
    if (load) {
        OOBLECK_TILE(OOBLECK_LOAD)
    }
    for (size_t g = 0; g < nseg; ++g) {
        const float* xs = x + seg[g].off;
        OOBLECK_ROWS(OOBLECK_POINTER)
        const size_t n = seg[g].n;
        for (size_t k = 0; k < n; ++k, w += PANEL) {
            const __m512 w0 = _mm512_load_ps(w), w1 = _mm512_load_ps(w + 16), w2 = _mm512_load_ps(w + 32),
                         w3 = _mm512_load_ps(w + 48);
            OOBLECK_ROWS(OOBLECK_DOT)
        }
    }
    OOBLECK_TILE(OOBLECK_STORE)
#undef OOBLECK_DECLARE
#undef OOBLECK_LOAD
#undef OOBLECK_POINTER
#undef OOBLECK_DOT
#undef OOBLECK_STORE
}

// The same in AVX2 for 16 of the group's outputs (w and acc at their first): 2 vectors of weights, 2 R FMAs an input.
template <int R>
CPU_TEXT_AVX2 inline void tile_avx2(const float* x, size_t ldx, const Seg* seg, size_t nseg, const float* w,
                                    float* acc, bool load) {
#define OOBLECK_DECLARE(r, v) __m256 a##r##v = _mm256_setzero_ps();
#define OOBLECK_LOAD(r, v) \
    if constexpr (R > r && v < 2) a##r##v = _mm256_load_ps(acc + r * PANEL + v * 8);
#define OOBLECK_POINTER(r) const float* x##r = xs + (R > r ? r : 0) * ldx;
#define OOBLECK_DOT(r)                                                    \
    if constexpr (R > r) {                                                \
        const __m256 xr = _mm256_broadcast_ss(x##r + k);                  \
        a##r##0 = _mm256_fmadd_ps(xr, w0, a##r##0);                       \
        a##r##1 = _mm256_fmadd_ps(xr, w1, a##r##1);                       \
    }
#define OOBLECK_STORE(r, v) \
    if constexpr (R > r && v < 2) _mm256_store_ps(acc + r * PANEL + v * 8, a##r##v);
    OOBLECK_TILE(OOBLECK_DECLARE)
    if (load) {
        OOBLECK_TILE(OOBLECK_LOAD)
    }
    for (size_t g = 0; g < nseg; ++g) {
        const float* xs = x + seg[g].off;
        OOBLECK_ROWS(OOBLECK_POINTER)
        const size_t n = seg[g].n;
        for (size_t k = 0; k < n; ++k, w += PANEL) {
            const __m256 w0 = _mm256_load_ps(w), w1 = _mm256_load_ps(w + 8);
            OOBLECK_ROWS(OOBLECK_DOT)
        }
    }
    OOBLECK_TILE(OOBLECK_STORE)
#undef OOBLECK_DECLARE
#undef OOBLECK_LOAD
#undef OOBLECK_POINTER
#undef OOBLECK_DOT
#undef OOBLECK_STORE
}
#undef OOBLECK_ROW
#undef OOBLECK_TILE
#undef OOBLECK_ROWS

using Tile = void (*)(const float* x, size_t ldx, const Seg* seg, size_t nseg, const float* w, float* acc, bool load);

inline Tile avx512_tile(size_t rows) {
    static const Tile table[MR] = {tile_avx512<1>, tile_avx512<2>, tile_avx512<3>,
                                   tile_avx512<4>, tile_avx512<5>, tile_avx512<6>};
    return table[rows - 1];
}

inline Tile avx2_tile(size_t rows) {
    static const Tile table[MR] = {tile_avx2<1>, tile_avx2<2>, tile_avx2<3>, tile_avx2<4>, tile_avx2<5>, tile_avx2<6>};
    return table[rows - 1];
}

// One row's epilogue for the group's 64 outputs (see Conv), AVX-512 and AVX2. sa, sb: the snake's a and 1 / b.
OOBLECK_AVX512 inline void finish_avx512(const float* acc, const float* scale, const float* bias, float* y, bool add,
                                         float* s, const float* sa, const float* sb, const float* post) {
    for (size_t v = 0; v < PANEL; v += 16) {
        __m512 t = _mm512_load_ps(acc + v);
        if (scale) t = _mm512_mul_ps(t, _mm512_loadu_ps(scale + v));
        if (bias) t = _mm512_add_ps(t, _mm512_loadu_ps(bias + v));
        if (add) t = _mm512_add_ps(_mm512_loadu_ps(y + v), t);
        if (y) _mm512_storeu_ps(y + v, t);
        if (s) {
            const __m512 q = sin2_avx512(_mm512_mul_ps(_mm512_loadu_ps(sa + v), t));
            __m512 o = _mm512_add_ps(t, _mm512_mul_ps(_mm512_loadu_ps(sb + v), q));
            if (post) o = _mm512_mul_ps(o, _mm512_loadu_ps(post + v));
            _mm512_storeu_ps(s + v, o);
        }
    }
}

CPU_TEXT_AVX2 inline void finish_avx2(const float* acc, const float* scale, const float* bias, float* y, bool add,
                                      float* s, const float* sa, const float* sb, const float* post) {
    for (size_t v = 0; v < PANEL; v += 8) {
        __m256 t = _mm256_load_ps(acc + v);
        if (scale) t = _mm256_mul_ps(t, _mm256_loadu_ps(scale + v));
        if (bias) t = _mm256_add_ps(t, _mm256_loadu_ps(bias + v));
        if (add) t = _mm256_add_ps(_mm256_loadu_ps(y + v), t);
        if (y) _mm256_storeu_ps(y + v, t);
        if (s) {
            const __m256 q = sin2_avx2(_mm256_mul_ps(_mm256_loadu_ps(sa + v), t));
            __m256 o = _mm256_add_ps(t, _mm256_mul_ps(_mm256_loadu_ps(sb + v), q));
            if (post) o = _mm256_mul_ps(o, _mm256_loadu_ps(post + v));
            _mm256_storeu_ps(s + v, o);
        }
    }
}

// The last conv's rows (see conv_out) with 16 channels a vector.
OOBLECK_AVX512 inline void out_avx512(const float* s, size_t C, const float* w, size_t taps, size_t outs, size_t r0,
                                      size_t r1, float* out) {
    const ptrdiff_t half = static_cast<ptrdiff_t>(taps / 2);
    for (size_t t = r0; t < r1; ++t)
        for (size_t o = 0; o < outs; ++o) {
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            for (size_t j = 0; j < taps; ++j) {
                const float* sj = s + (static_cast<ptrdiff_t>(t + j) - half) * static_cast<ptrdiff_t>(C);
                const float* wj = w + (j * outs + o) * C;
                size_t c = 0;
                for (; c + 32 <= C; c += 32) {
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(sj + c), _mm512_loadu_ps(wj + c), a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(sj + c + 16), _mm512_loadu_ps(wj + c + 16), a1);
                }
                for (; c < C; c += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(sj + c), _mm512_loadu_ps(wj + c), a0);
            }
            out[t * outs + o] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        }
}

CPU_TEXT_AVX2 inline void out_avx2(const float* s, size_t C, const float* w, size_t taps, size_t outs, size_t r0,
                                   size_t r1, float* out) {
    const ptrdiff_t half = static_cast<ptrdiff_t>(taps / 2);
    for (size_t t = r0; t < r1; ++t)
        for (size_t o = 0; o < outs; ++o) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (size_t j = 0; j < taps; ++j) {
                const float* sj = s + (static_cast<ptrdiff_t>(t + j) - half) * static_cast<ptrdiff_t>(C);
                const float* wj = w + (j * outs + o) * C;
                size_t c = 0;
                for (; c + 16 <= C; c += 16) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(sj + c), _mm256_loadu_ps(wj + c), a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(sj + c + 8), _mm256_loadu_ps(wj + c + 8), a1);
                }
                for (; c < C; c += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(sj + c), _mm256_loadu_ps(wj + c), a0);
            }
            const __m256 a = _mm256_add_ps(a0, a1);
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_movehdup_ps(h));
            out[t * outs + o] = _mm_cvtss_f32(h);
        }
}
#endif

// The same in plain C++: a tile of rows by the group's 64 outputs, a row's epilogue, the last conv's rows.
inline void tile_scalar(size_t rows, const float* x, size_t ldx, const Seg* seg, size_t nseg, const float* w,
                        float* acc, bool load) {
    float a[MR][PANEL];
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < PANEL; ++o) a[r][o] = load ? acc[r * PANEL + o] : 0.f;
    for (size_t g = 0; g < nseg; ++g)
        for (size_t k = 0; k < seg[g].n; ++k, w += PANEL)
            for (size_t r = 0; r < rows; ++r) {
                const float xr = x[static_cast<ptrdiff_t>(r * ldx) + seg[g].off + static_cast<ptrdiff_t>(k)];
                for (size_t o = 0; o < PANEL; ++o) a[r][o] = std::fma(xr, w[o], a[r][o]);
            }
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < PANEL; ++o) acc[r * PANEL + o] = a[r][o];
}

inline void finish_scalar(const float* acc, const float* scale, const float* bias, float* y, bool add, float* s,
                          const float* sa, const float* sb, const float* post) {
    for (size_t v = 0; v < PANEL; ++v) {
        float t = acc[v];
        if (scale) t *= scale[v];
        if (bias) t += bias[v];
        if (add) t = y[v] + t;
        if (y) y[v] = t;
        if (s) s[v] = (t + sb[v] * sin2(sa[v] * t)) * (post ? post[v] : 1.f);
    }
}

inline void out_scalar(const float* s, size_t C, const float* w, size_t taps, size_t outs, size_t r0, size_t r1,
                       float* out) {
    const ptrdiff_t half = static_cast<ptrdiff_t>(taps / 2);
    for (size_t t = r0; t < r1; ++t)
        for (size_t o = 0; o < outs; ++o) {
            float a = 0.f;
            for (size_t j = 0; j < taps; ++j) {
                const float* sj = s + (static_cast<ptrdiff_t>(t + j) - half) * static_cast<ptrdiff_t>(C);
                const float* wj = w + (j * outs + o) * C;
                for (size_t c = 0; c < C; ++c) a = std::fma(sj[c], wj[c], a);
            }
            out[t * outs + o] = a;
        }
}

inline void widen(Isa isa, const uint16_t* src, float* dst, size_t n) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512) return widen_avx512(src, dst, n);
    if (isa == Isa::avx2) return widen_avx2(src, dst, n);
#endif
    for (size_t i = 0; i < n; ++i) dst[i] = cpu_text::bf16_to_f32(src[i]);
}

// Each run() is a generation: a thread's fp32 copy of weights is only reused within one.
inline std::atomic<uint64_t>& generation() {
    static std::atomic<uint64_t> g{0};
    return g;
}

// A batch of convs on the pool's threads. Jobs: (conv, group of 64 outputs, block of rows), in group order. A job
// takes the inputs in chunks of up to KC (whole taps when they fit), each widened to fp32 (unless the thread's last
// chunk was the same) and run over all the job's rows a tile at a time into the strip; after the last chunk the
// epilogue writes the rows.
inline void run(Pool& pool, Isa isa, const std::vector<Conv>& batch) {
    struct Job {
        size_t conv, group, m0, m1;
    };
    std::vector<Job> jobs;
    std::vector<std::vector<std::pair<size_t, size_t>>> chunks(batch.size());
    for (size_t i = 0; i < batch.size(); ++i) {
        const Conv& c = batch[i];
        if (c.rows == 0) continue;
        // Chunks of the inputs: whole taps up to KC, else KC of a tap's
        const size_t K = c.taps * c.cin;
        if (c.cin <= KC) {
            const size_t per = std::max<size_t>(1, KC / c.cin) * c.cin;
            for (size_t k = 0; k < K; k += per) chunks[i].push_back({k, std::min(K, k + per)});
        } else {
            for (size_t j = 0; j < c.taps; ++j)
                for (size_t k = 0; k < c.cin; k += KC) chunks[i].push_back({j * c.cin + k, j * c.cin + std::min(c.cin, k + KC)});
        }
        // Blocks of rows: a chunk's inputs over the block in about 256 KB, at least 3 jobs a thread
        const size_t groups = c.n / PANEL, width = std::min(c.cin, KC);
        size_t mb = std::clamp<size_t>(65536 / width / MR * MR, 2 * MR, 252);
        const size_t want = 3 * pool.size();
        if (groups * ((c.rows + mb - 1) / mb) < want)
            mb = std::max(2 * MR, ((c.rows * groups + want - 1) / want + MR - 1) / MR * MR);
        for (size_t g = 0; g < groups; ++g)
            for (size_t m = 0; m < c.rows; m += mb) jobs.push_back({i, g, m, std::min(c.rows, m + mb)});
    }

    const uint64_t gen = ++generation();
    pool.run(jobs.size(), [&](size_t j) {
        const Job& job = jobs[j];
        const Conv& c = batch[job.conv];
        thread_local avector<float> strip, wf;
        thread_local const uint16_t* wkey = nullptr;
        thread_local uint64_t wgen = 0;
        if (strip.size() < (job.m1 - job.m0) * PANEL) strip.resize((job.m1 - job.m0) * PANEL);
        if (wf.size() < KC * PANEL) wf.resize(KC * PANEL);
        const size_t K = c.taps * c.cin;
        const uint16_t* group = c.w32 ? nullptr : c.w + job.group * K * PANEL;
        const auto& ch = chunks[job.conv];
        Seg seg[MAX_TAPS];
        for (size_t q = 0; q < ch.size(); ++q) {
            // The chunk's weights in fp32, its runs: one per tap it touches
            const size_t k0 = ch[q].first, k1 = ch[q].second;
            if (c.w32 == nullptr) {
                const uint16_t* src = group + k0 * PANEL;
                if (src != wkey || gen != wgen) {
                    widen(isa, src, wf.data(), (k1 - k0) * PANEL);
                    wkey = src;
                    wgen = gen;
                }
            }
            size_t nseg = 0;
            for (size_t t = k0 / c.cin; t * c.cin < k1; ++t) {
                const size_t lo = std::max(k0, t * c.cin), hi = std::min(k1, (t + 1) * c.cin);
                seg[nseg++] = {c.off[t] * static_cast<ptrdiff_t>(c.ldx) + static_cast<ptrdiff_t>(lo - t * c.cin), hi - lo};
            }
            const float* w = c.w32 ? c.w32 + (job.group * K + k0) * PANEL : wf.data();
            for (size_t m = job.m0; m < job.m1; m += MR) {
                const size_t rows = std::min(MR, job.m1 - m);
                const float* x = c.x + m * c.ldx;
                float* acc = strip.data() + (m - job.m0) * PANEL;
#if CPU_TEXT_X86
                if (isa == Isa::avx512) {
                    avx512_tile(rows)(x, c.ldx, seg, nseg, w, acc, q > 0);
                    continue;
                }
                if (isa == Isa::avx2) {
                    for (size_t p = 0; p < PANEL; p += 16) avx2_tile(rows)(x, c.ldx, seg, nseg, w + p, acc + p, q > 0);
                    continue;
                }
#endif
                tile_scalar(rows, x, c.ldx, seg, nseg, w, acc, q > 0);
            }
        }
        // Epilogue
        const size_t n0 = job.group * PANEL;
        const float* scale = c.scale ? c.scale + n0 : nullptr;
        const float* bias = c.bias ? c.bias + n0 : nullptr;
        const float* sa = c.snake ? c.snake + n0 : nullptr;
        const float* sb = c.snake ? c.snake + c.n + n0 : nullptr;
        const float* post = c.post ? c.post + n0 : nullptr;
        for (size_t m = job.m0; m < job.m1; ++m) {
            const float* acc = strip.data() + (m - job.m0) * PANEL;
            float* y = c.y ? c.y + m * c.ystep + n0 : nullptr;
            float* s = c.s ? c.s + m * c.sstep + n0 : nullptr;
#if CPU_TEXT_X86
            if (isa == Isa::avx512) {
                finish_avx512(acc, scale, bias, y, c.add, s, sa, sb, post);
                continue;
            }
            if (isa == Isa::avx2) {
                finish_avx2(acc, scale, bias, y, c.add, s, sa, sb, post);
                continue;
            }
#endif
            finish_scalar(acc, scale, bias, y, c.add, s, sa, sb, post);
        }
    });
}

// The last conv (no bias): out[t][o] = sum_j sum_c s[t + j - taps / 2][c] w[j][o][c] for rows t in [0, rows), s
// at row 0 (C channels, the rows around it readable), w "taps" ([taps][outs][C]).
inline void conv_out(Pool& pool, Isa isa, const float* s, size_t C, const float* w, size_t taps, size_t outs,
                     size_t rows, float* out) {
    const size_t block = 1024, blocks = (rows + block - 1) / block;
    pool.run(blocks, [&](size_t b) {
        const size_t r0 = b * block, r1 = std::min(rows, r0 + block);
#if CPU_TEXT_X86
        if (isa == Isa::avx512 && C % 16 == 0) return out_avx512(s, C, w, taps, outs, r0, r1, out);
        if (isa != Isa::scalar && C % 8 == 0) return out_avx2(s, C, w, taps, outs, r0, r1, out);
#endif
        out_scalar(s, C, w, taps, outs, r0, r1, out);
    });
}

// Rows [a, b) of a stage.
struct Span {
    int64_t a = 0, b = 0;
    int64_t size() const { return b - a; }
};

inline int64_t floor_div(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
inline int64_t ceil_div(int64_t a, int64_t b) { return -floor_div(-a, b); }

// r widened by h rows a side, within [0, n).
inline Span grow(Span r, int64_t h, int64_t n) { return {std::max<int64_t>(0, r.a - h), std::min(n, r.b + h)}; }

}  // namespace ops

class Decoder {
public:
    // Reads entry["file"] through entry (bundle.json's "vae_audio" entry): the weights, 169 MB, in one read.
    Decoder(const ModelFiles& files, const nlohmann::json& entry);

    // The audio for latents [frames, latent_channels()] float32 row-major (the DiT's own layout): frames hop()
    // samples of audio_channels() channels, interleaved ([samples, channels], left then right), float32 at
    // sample_rate(), as the pipeline returns it and writes it to the wav: peak-normalized to peak_db() dBFS.
    std::vector<float> decode(const float* latents, size_t frames) const;

    // The same before the normalization: the decoder's own output, vae.decode(...).sample transposed. With stage_ms,
    // the milliseconds of conv1, of each block's transposed conv and residual units, and of conv2 (2 per block,
    // plus 2).
    std::vector<float> decode_raw(const float* latents, size_t frames, std::vector<double>* stage_ms = nullptr) const;

    // The pipeline's normalization of a whole clip, in place: divided by the peak |sample| if it is over 1, then
    // scaled to a peak of peak_db() dBFS, in the pipeline's fp32 operations.
    void normalize(std::vector<float>& audio) const;

    size_t sample_rate() const { return sample_rate_; }
    size_t hop() const { return hop_; }
    size_t latent_channels() const { return latent_; }
    size_t audio_channels() const { return audio_; }
    double peak_db() const { return peak_db_; }

    // Threads of a decode (default: the machine's), the GEMM's instruction set (default: the best the CPU has) and
    // the frames of a chunk (default 64: three buffers of about 1 MB a frame).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(ops::Isa isa);
    void set_chunk(size_t frames) { chunk_ = std::max<size_t>(1, frames); }
    ops::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }
    size_t chunk() const { return chunk_; }

    // The floats of each of the three activation buffers a decode of frames allocates (for tests).
    size_t buffer_floats(size_t frames) const;

private:
    struct ConvW {
        const uint16_t* w = nullptr;                                          // "conv64" (or "convt64"), bf16
        const float* scale = nullptr;                                         // per output (per input for "convt64")
        const float* b = nullptr;
        size_t out = 0, in = 0;
    };
    struct Unit {
        const float* snake1 = nullptr;                                        // [2][channels]: a, 1 / b
        ConvW conv1, conv2;
        const float* snake2 = nullptr;
        size_t dilation = 1;
    };
    struct Block {
        size_t stride = 1, in = 0, out = 0;
        const float* snake = nullptr;
        ConvW up;                                                             // the transposed conv, per phase
        std::vector<Unit> units;
    };
    struct Plan {
        ops::Span lat, first;                                                 // latent rows read, conv1's rows
        std::vector<std::array<ops::Span, 4>> rows;                           // per block: the transposed conv's rows, each unit's
        ops::Span out;                                                        // the output samples
    };

    Plan plan(size_t frames, size_t f0, size_t f1) const;

    size_t channels_ = 0, latent_ = 0, audio_ = 0, sample_rate_ = 0, hop_ = 0, kernel_ = 7;
    double peak_db_ = -1.0;
    size_t threads_ = 1, chunk_ = 64, margin_ = 0;
    ops::Isa isa_ = ops::Isa::scalar;
    cpu_text::WeightBlock weights_;                                           // the file, which the pointers point into
    ConvW conv1_;
    std::vector<Block> blocks_;
    const float* snake_ = nullptr;                                            // before conv2
    const float* conv2_ = nullptr;                                            // "taps" [kernel][audio][channels]
};

inline Decoder::Decoder(const ModelFiles& files, const nlohmann::json& e) {
    // Sizes
    channels_ = e.at("channels").get<size_t>();
    const auto mult = e.at("channel_multiples").get<std::vector<size_t>>();
    const auto strides = e.at("upsampling_ratios").get<std::vector<size_t>>();
    const auto dilations = e.at("dilations").get<std::vector<size_t>>();
    kernel_ = e.at("kernel").get<size_t>();
    latent_ = e.at("latent_channels").get<size_t>();
    audio_ = e.at("audio_channels").get<size_t>();
    sample_rate_ = e.at("sample_rate").get<size_t>();
    hop_ = e.at("hop").get<size_t>();
    peak_db_ = e.value("peak_db", -1.0);
    size_t hop = 1;
    for (size_t s : strides) hop *= s;
    bool known = e.value("kind", std::string()) == "oobleck" && mult.size() == strides.size() && !strides.empty() &&
                 hop == hop_ && kernel_ % 2 == 1 && kernel_ <= ops::MAX_TAPS && latent_ > 0 && audio_ > 0 &&
                 channels_ % ops::PANEL == 0 && !dilations.empty() && dilations.size() < 4;
    for (size_t s : strides) known = known && s % 2 == 0;
    for (size_t m : mult) known = known && m > 0;
    if (!known) throw std::runtime_error("oobleck: unknown vae_audio entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = ops::best_isa();
    margin_ = kernel_ / 2 * *std::max_element(dilations.begin(), dilations.end());

    // Weights: the whole file in one read; tensors checked against their stored shape, type (bf16 for the packed
    // convs, else f32) and layout
    cpu_text::FileWeights w(files.path(e.at("file").get<std::string>()), e.at("tensors"), "oobleck: weight ",
                            std::min<size_t>(8, threads_));
    const auto tensor = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return w.tensor(name, shape, layout, std::strcmp(layout, "conv64") == 0 || std::strcmp(layout, "convt64") == 0);
    };
    const auto f32 = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return static_cast<const float*>(tensor(name, shape, layout));
    };
    const auto conv = [&](const std::string& name, size_t out, size_t in, size_t taps) {
        ConvW c;
        c.w = static_cast<const uint16_t*>(tensor(name + ".weight", {out, in, taps}, "conv64"));
        c.scale = f32(name + ".scale", {out}, "scale");
        c.b = f32(name + ".bias", {out}, "plain");
        c.out = out;
        c.in = in;
        return c;
    };
    const auto snake = [&](const std::string& name, size_t ch) { return f32(name, {2, ch}, "snake"); };

    const size_t n = strides.size();
    const auto width = [&](size_t i) { return channels_ * (i == 0 ? 1 : mult[i - 1]); };  // [1] + channel_multiples
    conv1_ = conv("conv1", width(n), latent_, kernel_);
    for (size_t i = 0; i < n; ++i) {
        const std::string p = "block." + std::to_string(i) + ".";
        Block B;
        B.stride = strides[i];
        B.in = width(n - i);
        B.out = width(n - i - 1);
        B.snake = snake(p + "snake1", B.in);
        B.up.w = static_cast<const uint16_t*>(tensor(p + "conv_t1.weight", {B.in, B.out, 2 * B.stride}, "convt64"));
        B.up.scale = f32(p + "conv_t1.scale", {B.in}, "scale");
        B.up.b = f32(p + "conv_t1.bias", {B.out}, "plain");
        B.up.out = B.out;
        B.up.in = B.in;
        for (size_t u = 0; u < dilations.size(); ++u) {
            const std::string q = p + "res_unit" + std::to_string(u + 1) + ".";
            Unit U;
            U.snake1 = snake(q + "snake1", B.out);
            U.conv1 = conv(q + "conv1", B.out, B.out, kernel_);
            U.snake2 = snake(q + "snake2", B.out);
            U.conv2 = conv(q + "conv2", B.out, B.out, 1);
            U.dilation = dilations[u];
            B.units.push_back(U);
        }
        blocks_.push_back(std::move(B));
    }
    snake_ = snake("snake1", channels_);
    conv2_ = f32("conv2.weight", {audio_, channels_, kernel_}, "taps");
    weights_ = w.release();
}

inline void Decoder::set_isa(ops::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(ops::best_isa()))
        throw std::runtime_error(std::string("oobleck: this CPU has no ") + ops::isa_name(isa));
    isa_ = isa;
}

// The rows each layer computes for output frames [f0, f1): from the output back, each layer's rows are the rows the
// layers after it read (a conv's widened by (kernel / 2) d, a transposed conv's inputs q and q - 1), within the stage.
inline Decoder::Plan Decoder::plan(size_t frames, size_t f0, size_t f1) const {
    using ops::Span;
    const size_t n = blocks_.size();
    const int64_t half = static_cast<int64_t>(kernel_ / 2);
    std::vector<int64_t> len(n + 1, static_cast<int64_t>(frames));
    for (size_t i = 0; i < n; ++i) len[i + 1] = len[i] * static_cast<int64_t>(blocks_[i].stride);
    Plan p;
    p.out = {static_cast<int64_t>(f0 * hop_), static_cast<int64_t>(f1 * hop_)};
    p.rows.resize(n);
    Span need = ops::grow(p.out, half, len[n]);
    for (size_t i = n; i-- > 0;) {
        const Block& B = blocks_[i];
        auto& r = p.rows[i];
        const size_t units = B.units.size();
        r[units] = need;
        for (size_t u = units; u-- > 0;)
            r[u] = ops::grow(r[u + 1], half * static_cast<int64_t>(B.units[u].dilation), len[i + 1]);
        const int64_t s = static_cast<int64_t>(B.stride), pad = (s + 1) / 2;
        need = {std::max<int64_t>(0, ops::floor_div(r[0].a + pad, s) - 1),
                std::min(len[i], ops::floor_div(r[0].b - 1 + pad, s) + 1)};
    }
    p.first = need;
    p.lat = ops::grow(need, half, len[0]);
    return p;
}

inline size_t Decoder::buffer_floats(size_t frames) const {
    size_t most = 0;
    for (size_t f0 = 0; f0 < frames; f0 += chunk_) {
        const Plan p = plan(frames, f0, std::min(frames, f0 + chunk_));
        most = std::max(most, static_cast<size_t>(p.first.size() + 2 * static_cast<int64_t>(margin_)) * conv1_.out);
        for (size_t i = 0; i < blocks_.size(); ++i)
            most = std::max(most, static_cast<size_t>(p.rows[i][0].size() + 2 * static_cast<int64_t>(margin_)) * blocks_[i].out);
    }
    return most;
}

inline std::vector<float> Decoder::decode_raw(const float* latents, size_t frames, std::vector<double>* stage_ms) const {
    using namespace ops;
    std::vector<float> audio(frames * hop_ * audio_);
    const size_t n = blocks_.size(), half = kernel_ / 2;
    if (stage_ms) stage_ms->assign(2 * n + 2, 0.0);
    if (frames == 0) return audio;
    std::vector<int64_t> len(n + 1, static_cast<int64_t>(frames));
    for (size_t i = 0; i < n; ++i) len[i + 1] = len[i] * static_cast<int64_t>(blocks_[i].stride);
    auto clock = std::chrono::steady_clock::now();
    const auto lap = [&](size_t stage) {
        if (!stage_ms) return;
        const auto now = std::chrono::steady_clock::now();
        (*stage_ms)[stage] += std::chrono::duration<double, std::milli>(now - clock).count();
        clock = now;
    };

    Pool pool(threads_);
    struct Buffer {
        float* p;
        explicit Buffer(size_t n) : p(static_cast<float*>(::operator new(n * sizeof(float), std::align_val_t(64)))) {}
        ~Buffer() { ::operator delete(p, std::align_val_t(64)); }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
    };
    const size_t cap = buffer_floats(frames);
    Buffer buf[3] = {Buffer(cap), Buffer(cap), Buffer(cap)};                  // not zeroed: every row read is written first
    avector<float> lat;

    // A stage's buffer row of global row g: g - base + margin. Rows outside the stage read as zeros (the convs'
    // padding), so the margin of a span is zeroed where the span ends at the stage's ends
    const int64_t M = static_cast<int64_t>(margin_);
    const auto at = [&](int b, int64_t g, int64_t base, size_t ch) {
        return buf[b].p + (g - base + M) * static_cast<int64_t>(ch);
    };
    const auto zero_ends = [&](int b, int64_t base, Span r, int64_t length, size_t ch) {
        if (r.a == 0) std::fill(at(b, -M, base, ch), at(b, 0, base, ch), 0.f);
        if (r.b == length) std::fill(at(b, length, base, ch), at(b, length + M, base, ch), 0.f);
    };

    for (size_t f0 = 0; f0 < frames; f0 += chunk_) {
        const Plan p = plan(frames, f0, std::min(frames, f0 + chunk_));

        // Latents: the rows conv1 reads, zeros outside the clip
        const size_t L = latent_;
        lat.assign(static_cast<size_t>(p.first.size() + 2 * static_cast<int64_t>(half)) * L, 0.f);
        for (int64_t g = p.lat.a; g < p.lat.b; ++g)
            std::memcpy(lat.data() + (g - p.first.a + static_cast<int64_t>(half)) * static_cast<int64_t>(L),
                        latents + g * static_cast<int64_t>(L), L * sizeof(float));

        // conv1, then block 0's snake (times its transposed conv's input scale): S
        int sb = 0, xb = 1, hb = 2;                                           // the buffers of S, x, and the third
        int64_t base = p.first.a;
        size_t ch = conv1_.out;
        {
            Conv c{};
            c.x = lat.data() + half * L;
            c.ldx = L;
            for (size_t j = 0; j < kernel_; ++j) c.off[j] = static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(half);
            c.taps = kernel_;
            c.cin = L;
            c.w = conv1_.w;
            c.scale = conv1_.scale;
            c.bias = conv1_.b;
            c.n = ch;
            c.rows = static_cast<size_t>(p.first.size());
            c.s = at(sb, p.first.a, base, ch);
            c.sstep = ch;
            c.snake = blocks_[0].snake;
            c.post = blocks_[0].up.scale;
            run(pool, isa_, {c});
            zero_ends(sb, base, p.first, len[0], ch);
            lap(0);
        }

        for (size_t i = 0; i < n; ++i) {
            const Block& B = blocks_[i];
            const auto& r = p.rows[i];
            const int64_t s = static_cast<int64_t>(B.stride), pad = (s + 1) / 2;
            const int64_t prev_base = base;
            const size_t cin = ch;
            base = r[0].a;
            ch = B.out;
            // The transposed conv, a GEMM per phase: x and S (the first unit's snake)
            {
                std::vector<Conv> phases;
                const size_t per_phase = (B.out / PANEL) * 2 * B.in * PANEL;
                for (int64_t ph = 0; ph < s; ++ph) {
                    const int64_t q0 = ops::ceil_div(r[0].a - ph + pad, s), q1 = ops::floor_div(r[0].b - 1 - ph + pad, s);
                    if (q1 < q0) continue;
                    const int64_t t0 = q0 * s + ph - pad;
                    Conv c{};
                    c.x = at(sb, q0, prev_base, cin);
                    c.ldx = cin;
                    c.off[0] = 0;
                    c.off[1] = -1;
                    c.taps = 2;
                    c.cin = cin;
                    c.w = B.up.w + static_cast<size_t>(ph) * per_phase;
                    c.bias = B.up.b;
                    c.n = ch;
                    c.rows = static_cast<size_t>(q1 - q0 + 1);
                    c.y = at(xb, t0, base, ch);
                    c.ystep = static_cast<size_t>(s) * ch;
                    c.s = at(hb, t0, base, ch);
                    c.sstep = static_cast<size_t>(s) * ch;
                    c.snake = B.units[0].snake1;
                    phases.push_back(c);
                }
                run(pool, isa_, phases);
                std::swap(sb, hb);                                            // S is now in hb's old buffer
                zero_ends(sb, base, r[0], len[i + 1], ch);
                lap(1 + 2 * i);
            }
            // The residual units: conv1 (S -> H, snake2), conv2 (H -> x += , S = the next snake)
            for (size_t u = 0; u < B.units.size(); ++u) {
                const Unit& U = B.units[u];
                const Span o = r[u + 1];
                const bool last = u + 1 == B.units.size();
                Conv c1{};
                c1.x = at(sb, o.a, base, ch);
                c1.ldx = ch;
                for (size_t j = 0; j < kernel_; ++j)
                    c1.off[j] = (static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(half)) * static_cast<ptrdiff_t>(U.dilation);
                c1.taps = kernel_;
                c1.cin = ch;
                c1.w = U.conv1.w;
                c1.scale = U.conv1.scale;
                c1.bias = U.conv1.b;
                c1.n = ch;
                c1.rows = static_cast<size_t>(o.size());
                c1.s = at(hb, o.a, base, ch);
                c1.sstep = ch;
                c1.snake = U.snake2;
                run(pool, isa_, {c1});
                Conv c2{};
                c2.x = at(hb, o.a, base, ch);
                c2.ldx = ch;
                c2.off[0] = 0;
                c2.taps = 1;
                c2.cin = ch;
                c2.w = U.conv2.w;
                c2.scale = U.conv2.scale;
                c2.bias = U.conv2.b;
                c2.n = ch;
                c2.rows = static_cast<size_t>(o.size());
                c2.y = at(xb, o.a, base, ch);
                c2.ystep = ch;
                c2.add = true;
                c2.s = at(sb, o.a, base, ch);
                c2.sstep = ch;
                c2.snake = !last ? B.units[u + 1].snake1 : i + 1 < n ? blocks_[i + 1].snake : snake_;
                c2.post = last && i + 1 < n ? blocks_[i + 1].up.scale : nullptr;
                run(pool, isa_, {c2});
                zero_ends(sb, base, o, len[i + 1], ch);
            }
            lap(2 + 2 * i);
        }

        // conv2: the output samples
        conv_out(pool, isa_, at(sb, p.out.a, base, ch), ch, conv2_, kernel_, audio_, static_cast<size_t>(p.out.size()),
                 audio.data() + p.out.a * static_cast<int64_t>(audio_));
        lap(2 * n + 1);
    }
    return audio;
}

inline void Decoder::normalize(std::vector<float>& audio) const {
    // peak = |audio|.amax(); if peak > 1: audio / peak; target / max(peak, 1e-6) as reciprocal() * target, times
    float peak = 0.f;
    for (float v : audio) peak = std::max(peak, std::fabs(v));
    if (peak > 1.f) {
        for (float& v : audio) v = v / peak;
        peak = 0.f;
        for (float v : audio) peak = std::max(peak, std::fabs(v));
    }
    peak = std::max(peak, 1e-6f);
    const float gain = (1.f / peak) * static_cast<float>(std::pow(10.0, peak_db_ / 20.0));
    for (float& v : audio) v = v * gain;
}

inline std::vector<float> Decoder::decode(const float* latents, size_t frames) const {
    std::vector<float> audio = decode_raw(latents, frames);
    normalize(audio);
    return audio;
}

// The VAE's ENCODER (OobleckEncoder as AutoencoderOobleck.encode runs it, for the audio-to-audio tasks' source and
// reference audio; export_oobleck.py --encoder writes vae_encoder.bin and the bundle's "vae_audio_encoder" entry):
// conv1 (kernel 7, 2 -> 128 channels), five blocks, snake, conv2 (kernel 3, 2048 -> 128: the latent distribution's
// mean, then its scale). A block (OobleckEncoderBlock) is three residual units of dilation 1, 3 and 9 at its input
// width (the decoder's units), snake, then a conv of kernel 2s, stride s and padding ceil(s / 2) that widens the
// channels: the strides 2, 4, 4, 6, 10 take 48000 Hz to 24000, 6000, 1500, 250 and 25, the channels 128 to 128, 256,
// 512, 1024, 2048 (a stage's length is the last one's divided by s, rounded down: frames = samples / 1920). The latent
// distribution (OobleckDiagonalGaussianDistribution): std = softplus(scale) + 1e-4, sample() = mean + std noise.
//
// The same GEMMs as the decoder's, time-major. A strided conv's output row t reads the 2s input rows from s t - pad on,
// which are 2s C consecutive floats of the time-major input: it is one tap of K = 2s C inputs whose rows are s C
// floats apart (the export's conv64 of the 2s taps is that tap's matrix). Every conv is weight-normed per output
// channel, so a conv's factor is its epilogue's scale; the snake after a conv is its epilogue too. A frame depends on
// about 6 frames of audio to each side, so a long clip is encoded in chunks of frames like the decoder's (each layer's
// rows over the chunk widened by what the layers after it read, zeros outside the clip as the convs pad): the result
// is the one-chunk result bit for bit, the overlap costs about 20 % at 64 frames a chunk and 10 % at 128. The memory
// is the weights (169 MB) and three buffers sized for a chunk's widest stage (48 kHz x 128 channels: 1 MB a frame
// each) besides the output.
class Encoder {
public:
    // Reads entry["file"] through entry (bundle.json's "vae_audio_encoder" entry): the weights, 169 MB, in one read.
    Encoder(const ModelFiles& files, const nlohmann::json& entry);

    // The frames of samples of audio: samples / hop().
    size_t frames(size_t samples) const;

    // The latent distribution of audio [samples, audio_channels()] float32 interleaved (left then right) at
    // sample_rate() (the pipeline's [channels, samples] transposed): its mean and (std non-null) its std, each
    // [frames(samples), latent_channels()] float32 row-major (the DiT's [T, C], vae.encode(...).latent_dist.mean
    // transposed). With stage_ms, the milliseconds of conv1, of each block's residual units and strided conv, and of
    // conv2 (2 per block, plus 2).
    void encode(const float* audio, size_t samples, std::vector<float>& mean, std::vector<float>* std = nullptr,
                std::vector<double>* stage_ms = nullptr) const;

    // The latents the pipeline takes: mean + std noise (latent_dist.sample(), noise [frames, latent_channels()]
    // standard normal, the caller's: see the task contract for torch's), or the mean with noise null.
    std::vector<float> latents(const float* audio, size_t samples, const float* noise = nullptr) const;

    // The encoder's own output [frames, 2 latent_channels()] (mean, then the raw scale), for tests.
    std::vector<float> encode_raw(const float* audio, size_t samples, std::vector<double>* stage_ms = nullptr) const;

    size_t sample_rate() const { return sample_rate_; }
    size_t hop() const { return hop_; }
    size_t latent_channels() const { return latent_; }
    size_t audio_channels() const { return audio_; }

    // Threads (default: the machine's), the GEMM's instruction set (default: the best the CPU has) and the frames of a
    // chunk (default 128: three buffers of about 1 MB a frame).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(ops::Isa isa);
    void set_chunk(size_t frames) { chunk_ = std::max<size_t>(1, frames); }
    ops::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }
    size_t chunk() const { return chunk_; }

    // The floats of each of the three activation buffers an encode of samples allocates (for tests).
    size_t buffer_floats(size_t samples) const;

private:
    struct ConvW {
        const uint16_t* w = nullptr;                                          // "conv64", bf16
        const float* scale = nullptr;                                         // per output
        const float* b = nullptr;
        size_t out = 0, in = 0;
    };
    struct Unit {
        const float* snake1 = nullptr;                                        // [2][channels]: a, 1 / b
        ConvW conv1, conv2;
        const float* snake2 = nullptr;
        size_t dilation = 1;
    };
    struct Block {
        size_t stride = 1, in = 0, out = 0;
        std::vector<Unit> units;
        const float* snake = nullptr;                                         // before the strided conv
        ConvW down;                                                           // the strided conv, 2 stride taps
    };
    struct Plan {
        ops::Span audio, first;                                               // audio rows read, conv1's rows
        std::vector<std::array<ops::Span, 4>> rows;                           // per block: its input rows, each unit's
        ops::Span last, out;                                                  // the final snake's rows, the frames
    };

    std::vector<int64_t> lengths(size_t samples) const;
    Plan plan(const std::vector<int64_t>& len, size_t f0, size_t f1) const;
    size_t buffer_floats(const std::vector<int64_t>& len) const;

    size_t channels_ = 0, latent_ = 0, audio_ = 0, sample_rate_ = 0, hop_ = 0, kernel_ = 7, out_kernel_ = 3;
    float std_offset_ = 1e-4f;
    size_t threads_ = 1, chunk_ = 128, margin_ = 0;
    ops::Isa isa_ = ops::Isa::scalar;
    cpu_text::WeightBlock weights_;
    ConvW conv1_, conv2_;
    std::vector<Block> blocks_;
    const float* snake_ = nullptr;                                            // before conv2
};

inline Encoder::Encoder(const ModelFiles& files, const nlohmann::json& e) {
    // Sizes
    channels_ = e.at("channels").get<size_t>();
    const auto mult = e.at("channel_multiples").get<std::vector<size_t>>();
    const auto strides = e.at("downsampling_ratios").get<std::vector<size_t>>();
    const auto dilations = e.at("dilations").get<std::vector<size_t>>();
    kernel_ = e.at("kernel").get<size_t>();
    out_kernel_ = e.at("out_kernel").get<size_t>();
    latent_ = e.at("latent_channels").get<size_t>();
    audio_ = e.at("audio_channels").get<size_t>();
    sample_rate_ = e.at("sample_rate").get<size_t>();
    hop_ = e.at("hop").get<size_t>();
    std_offset_ = e.value("std_offset", 1e-4f);
    size_t hop = 1;
    for (size_t s : strides) hop *= s;
    bool known = e.value("kind", std::string()) == "oobleck" && mult.size() == strides.size() && !strides.empty() &&
                 hop == hop_ && kernel_ % 2 == 1 && kernel_ <= ops::MAX_TAPS && out_kernel_ % 2 == 1 &&
                 out_kernel_ <= ops::MAX_TAPS && latent_ > 0 && audio_ > 0 && (2 * latent_) % ops::PANEL == 0 &&
                 channels_ % ops::PANEL == 0 && !dilations.empty() && dilations.size() < 4;
    for (size_t s : strides) known = known && s % 2 == 0;
    for (size_t m : mult) known = known && m > 0;
    if (!known) throw std::runtime_error("oobleck: unknown vae_audio_encoder entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = ops::best_isa();
    margin_ = kernel_ / 2 * *std::max_element(dilations.begin(), dilations.end());
    for (size_t s : strides) margin_ = std::max(margin_, s);
    margin_ = std::max(margin_, out_kernel_ / 2);

    // Weights: the whole file in one read
    cpu_text::FileWeights w(files.path(e.at("file").get<std::string>()), e.at("tensors"), "oobleck: encoder weight ",
                            std::min<size_t>(8, threads_));
    const auto f32 = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return static_cast<const float*>(w.tensor(name, shape, layout, false));
    };
    const auto conv = [&](const std::string& name, size_t out, size_t in, size_t taps) {
        ConvW c;
        c.w = static_cast<const uint16_t*>(w.tensor(name + ".weight", {out, in, taps}, "conv64", true));
        c.scale = f32(name + ".scale", {out}, "scale");
        c.b = f32(name + ".bias", {out}, "plain");
        c.out = out;
        c.in = in;
        return c;
    };
    const auto snake = [&](const std::string& name, size_t ch) { return f32(name, {2, ch}, "snake"); };

    const size_t n = strides.size();
    const auto width = [&](size_t i) { return channels_ * (i == 0 ? 1 : mult[i - 1]); };  // [1] + channel_multiples
    conv1_ = conv("conv1", channels_, audio_, kernel_);
    for (size_t i = 0; i < n; ++i) {
        const std::string p = "block." + std::to_string(i) + ".";
        Block B;
        B.stride = strides[i];
        B.in = width(i);
        B.out = width(i + 1);
        for (size_t u = 0; u < dilations.size(); ++u) {
            const std::string q = p + "res_unit" + std::to_string(u + 1) + ".";
            Unit U;
            U.snake1 = snake(q + "snake1", B.in);
            U.conv1 = conv(q + "conv1", B.in, B.in, kernel_);
            U.snake2 = snake(q + "snake2", B.in);
            U.conv2 = conv(q + "conv2", B.in, B.in, 1);
            U.dilation = dilations[u];
            B.units.push_back(U);
        }
        B.snake = snake(p + "snake1", B.in);
        B.down = conv(p + "conv1", B.out, B.in, 2 * B.stride);
        blocks_.push_back(std::move(B));
    }
    snake_ = snake("snake1", width(n));
    conv2_ = conv("conv2", 2 * latent_, width(n), out_kernel_);
    weights_ = w.release();
}

inline void Encoder::set_isa(ops::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(ops::best_isa()))
        throw std::runtime_error(std::string("oobleck: this CPU has no ") + ops::isa_name(isa));
    isa_ = isa;
}

// Each stage's length: the audio's samples, then per block floor((L + 2 pad - 2s) / s) + 1 (L / s for an even s).
inline std::vector<int64_t> Encoder::lengths(size_t samples) const {
    std::vector<int64_t> len(blocks_.size() + 1, static_cast<int64_t>(samples));
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const int64_t s = static_cast<int64_t>(blocks_[i].stride), pad = (s + 1) / 2;
        len[i + 1] = std::max<int64_t>(0, ops::floor_div(len[i] + 2 * pad - 2 * s, s) + 1);
    }
    return len;
}

inline size_t Encoder::frames(size_t samples) const { return static_cast<size_t>(lengths(samples).back()); }

// The rows each layer computes for output frames [f0, f1): from the output back, each layer's rows are the rows the
// layers after it read (a conv's widened by (kernel / 2) d, a strided conv's 2s inputs from s t - pad), within the
// stage.
inline Encoder::Plan Encoder::plan(const std::vector<int64_t>& len, size_t f0, size_t f1) const {
    using ops::Span;
    const size_t n = blocks_.size();
    const int64_t half = static_cast<int64_t>(kernel_ / 2);
    Plan p;
    p.out = {static_cast<int64_t>(f0), static_cast<int64_t>(f1)};
    p.last = ops::grow(p.out, static_cast<int64_t>(out_kernel_ / 2), len[n]);
    p.rows.resize(n);
    Span need = p.last;
    for (size_t i = n; i-- > 0;) {
        const Block& B = blocks_[i];
        auto& r = p.rows[i];
        const int64_t s = static_cast<int64_t>(B.stride), pad = (s + 1) / 2;
        const size_t units = B.units.size();
        r[units] = {std::max<int64_t>(0, s * need.a - pad), std::min(len[i], s * (need.b - 1) - pad + 2 * s)};
        for (size_t u = units; u-- > 0;)
            r[u] = ops::grow(r[u + 1], half * static_cast<int64_t>(B.units[u].dilation), len[i]);
        need = r[0];
    }
    p.first = need;
    p.audio = ops::grow(need, half, len[0]);
    return p;
}

inline size_t Encoder::buffer_floats(const std::vector<int64_t>& len) const {
    const int64_t frames = len.back(), M2 = 2 * static_cast<int64_t>(margin_);
    size_t most = 0;
    for (int64_t f0 = 0; f0 < frames; f0 += static_cast<int64_t>(chunk_)) {
        const Plan p = plan(len, static_cast<size_t>(f0), static_cast<size_t>(std::min(frames, f0 + static_cast<int64_t>(chunk_))));
        for (size_t i = 0; i < blocks_.size(); ++i)
            most = std::max(most, static_cast<size_t>(p.rows[i][0].size() + M2) * blocks_[i].in);
        most = std::max(most, static_cast<size_t>(p.last.size() + M2) * conv2_.in);
    }
    return most;
}

inline size_t Encoder::buffer_floats(size_t samples) const { return buffer_floats(lengths(samples)); }

inline std::vector<float> Encoder::encode_raw(const float* audio, size_t samples, std::vector<double>* stage_ms) const {
    using namespace ops;
    const size_t n = blocks_.size(), half = kernel_ / 2, L2 = 2 * latent_;
    const std::vector<int64_t> len = lengths(samples);
    const size_t frames = static_cast<size_t>(len[n]);
    std::vector<float> out(frames * L2);
    if (stage_ms) stage_ms->assign(2 * n + 2, 0.0);
    if (frames == 0) return out;
    auto clock = std::chrono::steady_clock::now();
    const auto lap = [&](size_t stage) {
        if (!stage_ms) return;
        const auto now = std::chrono::steady_clock::now();
        (*stage_ms)[stage] += std::chrono::duration<double, std::milli>(now - clock).count();
        clock = now;
    };

    Pool pool(threads_);
    struct Buffer {
        float* p;
        explicit Buffer(size_t n) : p(static_cast<float*>(::operator new(n * sizeof(float), std::align_val_t(64)))) {}
        ~Buffer() { ::operator delete(p, std::align_val_t(64)); }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
    };
    const size_t cap = buffer_floats(len);
    Buffer buf[3] = {Buffer(cap), Buffer(cap), Buffer(cap)};                  // not zeroed: every row read is written first
    avector<float> pa;

    // A stage's buffer row of global row g: g - base + margin; the margins of a span that ends at the stage's ends are
    // zeroed (the convs' padding)
    const int64_t M = static_cast<int64_t>(margin_);
    const auto at = [&](int b, int64_t g, int64_t base, size_t ch) {
        return buf[b].p + (g - base + M) * static_cast<int64_t>(ch);
    };
    const auto zero_ends = [&](int b, int64_t base, Span r, int64_t length, size_t ch) {
        if (r.a == 0) std::fill(at(b, -M, base, ch), at(b, 0, base, ch), 0.f);
        if (r.b == length) std::fill(at(b, length, base, ch), at(b, length + M, base, ch), 0.f);
    };
    // A residual-unit-style conv: x rows [o.a, o.b) of stage buffer xb (C channels), taps around each row
    const auto taps_conv = [&](const float* x, size_t C, size_t taps, size_t dilation, const ConvW& w, size_t rows) {
        Conv c{};
        c.x = x;
        c.ldx = C;
        for (size_t j = 0; j < taps; ++j)
            c.off[j] = (static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(taps / 2)) * static_cast<ptrdiff_t>(dilation);
        c.taps = taps;
        c.cin = C;
        c.w = w.w;
        c.scale = w.scale;
        c.bias = w.b;
        c.n = w.out;
        c.rows = rows;
        return c;
    };

    for (size_t f0 = 0; f0 < frames; f0 += chunk_) {
        const Plan p = plan(len, f0, std::min(frames, f0 + chunk_));

        // The audio: the rows conv1 reads, zeros outside the clip
        const size_t A = audio_;
        pa.assign(static_cast<size_t>(p.first.size() + 2 * static_cast<int64_t>(half)) * A, 0.f);
        for (int64_t g = p.audio.a; g < p.audio.b; ++g)
            std::memcpy(pa.data() + (g - p.first.a + static_cast<int64_t>(half)) * static_cast<int64_t>(A),
                        audio + g * static_cast<int64_t>(A), A * sizeof(float));

        // conv1: x, and S (the first unit's snake)
        int sb = 0, xb = 1, hb = 2;                                           // the buffers of S, x, and the third
        int64_t base = p.first.a;
        size_t ch = conv1_.out;
        {
            Conv c = taps_conv(pa.data() + half * A, A, kernel_, 1, conv1_, static_cast<size_t>(p.first.size()));
            c.y = at(xb, p.first.a, base, ch);
            c.ystep = ch;
            c.s = at(sb, p.first.a, base, ch);
            c.sstep = ch;
            c.snake = blocks_[0].units[0].snake1;
            run(pool, isa_, {c});
            zero_ends(sb, base, p.first, len[0], ch);
            lap(0);
        }

        for (size_t i = 0; i < n; ++i) {
            const Block& B = blocks_[i];
            const auto& r = p.rows[i];
            // The residual units: conv1 (S -> H, snake2), conv2 (H -> x += , S = the next snake)
            for (size_t u = 0; u < B.units.size(); ++u) {
                const Unit& U = B.units[u];
                const Span o = r[u + 1];
                const bool last = u + 1 == B.units.size();
                Conv c1 = taps_conv(at(sb, o.a, base, ch), ch, kernel_, U.dilation, U.conv1, static_cast<size_t>(o.size()));
                c1.s = at(hb, o.a, base, ch);
                c1.sstep = ch;
                c1.snake = U.snake2;
                run(pool, isa_, {c1});
                Conv c2 = taps_conv(at(hb, o.a, base, ch), ch, 1, 1, U.conv2, static_cast<size_t>(o.size()));
                c2.y = at(xb, o.a, base, ch);
                c2.ystep = ch;
                c2.add = true;
                c2.s = at(sb, o.a, base, ch);
                c2.sstep = ch;
                c2.snake = last ? B.snake : B.units[u + 1].snake1;
                run(pool, isa_, {c2});
                zero_ends(sb, base, o, len[i], ch);
            }
            lap(1 + 2 * i);
            // The strided conv: output row t reads S rows s t - pad .. s t - pad + 2s - 1, one tap of 2s ch floats
            // with rows s ch floats apart; x and S (the next block's first unit's snake, or the final snake) of the
            // next stage, into the buffers of x and H (S's buffer is its input)
            {
                const Span R = i + 1 < n ? p.rows[i + 1][0] : p.last;
                const int64_t s = static_cast<int64_t>(B.stride), pad = (s + 1) / 2;
                const int64_t next_base = R.a;
                const size_t next = B.out;
                const int nx = hb, ns = xb;
                Conv c{};
                c.x = at(sb, s * R.a - pad, base, ch);
                c.ldx = static_cast<size_t>(s) * ch;
                c.off[0] = 0;
                c.taps = 1;
                c.cin = 2 * static_cast<size_t>(s) * ch;
                c.w = B.down.w;
                c.scale = B.down.scale;
                c.bias = B.down.b;
                c.n = next;
                c.rows = static_cast<size_t>(R.size());
                const bool last = i + 1 == n;
                if (!last) {
                    c.y = buf[nx].p + (R.a - next_base + M) * static_cast<int64_t>(next);
                    c.ystep = next;
                }
                c.s = buf[ns].p + (R.a - next_base + M) * static_cast<int64_t>(next);
                c.sstep = next;
                c.snake = last ? snake_ : blocks_[i + 1].units[0].snake1;
                run(pool, isa_, {c});
                const int old_s = sb;
                sb = ns;
                xb = nx;
                hb = old_s;
                base = next_base;
                ch = next;
                zero_ends(sb, base, R, len[i + 1], ch);
                lap(2 + 2 * i);
            }
        }

        // conv2: the frames' mean and scale
        {
            Conv c = taps_conv(at(sb, p.out.a, base, ch), ch, out_kernel_, 1, conv2_, static_cast<size_t>(p.out.size()));
            c.y = out.data() + p.out.a * static_cast<int64_t>(L2);
            c.ystep = L2;
            run(pool, isa_, {c});
            lap(2 * n + 1);
        }
    }
    return out;
}

inline void Encoder::encode(const float* audio, size_t samples, std::vector<float>& mean, std::vector<float>* std,
                            std::vector<double>* stage_ms) const {
    const std::vector<float> raw = encode_raw(audio, samples, stage_ms);
    const size_t frames = raw.size() / (2 * latent_), L = latent_;
    mean.resize(frames * L);
    if (std) std->resize(frames * L);
    for (size_t t = 0; t < frames; ++t)
        for (size_t c = 0; c < L; ++c) {
            mean[t * L + c] = raw[t * 2 * L + c];
            if (std) {
                // torch's softplus: x above its threshold (20) as it is, else log1p(exp(x))
                const float x = raw[t * 2 * L + L + c];
                (*std)[t * L + c] = (x > 20.f ? x : std::log1p(std::exp(x))) + std_offset_;
            }
        }
}

inline std::vector<float> Encoder::latents(const float* audio, size_t samples, const float* noise) const {
    std::vector<float> mean, sd;
    encode(audio, samples, mean, noise ? &sd : nullptr);
    if (noise)
        for (size_t i = 0; i < mean.size(); ++i) mean[i] = mean[i] + sd[i] * noise[i];
    return mean;
}

}  // namespace open_diffusion::oobleck

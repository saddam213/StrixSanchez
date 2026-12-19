// LTX-2.5's video VAE decoder on the CPU: the DiT's denoised video latents to the RGB8 frames the pipeline makes of
// them (kernels/utilities/dit-chain/export_ltx25_vae.py writes the weights and the bundle's "vae_video" entry; the
// sizes below are that entry's).
//
//   The network (diffusers models/autoencoders/autoencoder_kl_ltx2.py, LTX2VideoDecoder3d as
//     AutoencoderKLLTX2Video.decode runs it, untiled): conv_in (128 -> 1024 channels) and 2 resnets, then four blocks
//     of an upsampler and resnets: (2, 2, 2) to 512 channels and 2 resnets, (2, 2, 2) to 512 and 4, (2, 1, 1) to 256
//     and 6, (1, 2, 2) to 128 and 4; then PixRMS, SiLU, conv_out (128 -> 48) and the 4 x 4 unpatchify. A resnet is
//     x += conv2(SiLU(PixRMS(conv1(SiLU(PixRMS(x)))))) with PixRMS(x) = x / sqrt(mean_c(x^2) + 1e-8) per position (no
//     weight). Every conv is 3 x 3 x 3 with a bias, zero-padded in height and width and replicate-padded in time (the
//     decoder is not causal: the first and the last frame once more each side). An upsampler is a conv to channels x
//     st sh sw, a depth to space (channel c S + (dt sh + dy) sw + dx to channel c of (f st + dt, y sh + dy, x sw +
//     dx)) and the first st - 1 frames dropped: F latent frames give 8 (F - 1) + 1 frames, a latent 32 x 32 pixels.
//     conv_out's channel c 16 + i 4 + j is pixel (4 y + j, 4 x + i) of RGB channel c.
//   The pipeline (LTX2Pipeline): z = latents x latents_std + latents_mean per channel, vae.decode, then the video
//     processor's (x * 0.5 + 0.5).clamp(0, 1), x 255, rounded (to even) to uint8.
//
// The activations are channel-last, a row of channels a position (f, y, x). A conv is a GEMM over the positions: its
// input is a padded bf16 copy ([T + 2][H + 2][W + 2][C]: zero borders in space, the first and the last frame repeated
// in time), so that each of the 27 taps reads the rows at a fixed offset from the output's, and the weights are the
// checkpoint's bf16, packed by the export in groups of 64 outputs ("conv3d64": cpu_text.hpp's "panel64" packing over
// [out, 27 in]). The
// sums of a group for a block of positions take the inputs a tap and up to 512 channels at a time (64 KB of the
// group's weights, which stay in the core's L2) and run them over the block a tile of 6 positions by the group's 64
// outputs at a time (AVX-512 BF16, vdpbf16ps: 24 registers of fp32 sums), each of the tile's positions read through
// its own pointer, so tiles run on across image rows. Each output's sum runs over its inputs in order (the bias, then
// the taps and channels), so the result depends neither on the threads nor on the blocks.
//   Where a stage has positions for 8 jobs a thread (all but the first stages), a resnet's convs run fused: a job is
// a block of positions over all the output groups, so its epilogue has every channel of its positions and makes the
// next conv's input itself, conv1's SiLU(PixRMS) into a second padded copy, conv2's x += sums and then the next
// conv's input (the next resnet's SiLU(PixRMS(x)), x itself for an upsampler, SiLU(PixRMS(x)) for conv_out): no
// pass over the rows and no fp32 conv1 output. Elsewhere a job is a block by a group, the epilogue stores the sums
// (conv1, fp32) or adds them to x (conv2), and a pass over the rows makes each conv's input. An upsampler's epilogue
// scatters its sums to the upsampled positions (the depth to space), conv_out's writes the pixels. x is fp32. With
// every conv input rounded to bf16 the frames are 56-58 dB from torch's in float32 (PSNR of the uint8 frames of a
// real clip, 512 x 288 and 768 x 512, 49 frames), the bytes at most a few levels apart.
//
// The memory is the weights (0.81 GB, read at load in one unbuffered read) and the decode's buffers, sized at its
// start for its largest stage: x (fp32), two padded inputs (bf16) and the fp32 conv1 output of the stages that are
// not fused (small): work_bytes, 3.0 GB at 768 x 512 x 121, besides the frames. It grows with the video (about 7 GB
// at 1280 x 704 x 121): the decoder sees about 15 latents and 13 latent frames to each side, so exact tiles or
// chunks would mostly recompute each other. A decode runs on the machine's hardware threads (set_threads; SMT's
// second thread a core adds about 40 %), started for the call and joined before it returns, with denormals flushed
// to zero on them; the calling thread's MXCSR is restored. 16 Zen 5 cores (32 threads) run about 2.2 TMAC/s: 512 x
// 288 x 49 (9.0 TMAC) in about 4 s, 768 x 512 x 121 (58.8 TMAC) in about 27 s. Without AVX-512 BF16 the GEMM and
// the passes are plain C++ (the same arithmetic up to the order of a few roundings; about 15 times slower).
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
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
#define LTX25_VAE_AVX512 __attribute__((target("avx512f,avx2,fma")))
#else
#define LTX25_VAE_AVX512
#endif

namespace open_diffusion::ltx25 {

namespace video_ops {

// The threads, the aligned storage, the GEMM's instruction sets and the weight read are cpu_text.hpp's.
using cpu_text::avector;
using cpu_text::Isa;
using cpu_text::Pool;

constexpr size_t GROUP = 64;                                                  // a weight group's outputs
constexpr size_t MR = 6;                                                      // a tile's positions
constexpr size_t KC = 512;                                                    // a tap's channels a chunk takes at most
constexpr size_t BLOCK = 192;                                                 // a job's positions at most
constexpr size_t TAPS = 27;

// A stage's grid: T frames of H x W positions. Its padded copy has T + 2 frames of (H + 2) x (W + 2).
struct Grid {
    size_t T = 0, H = 0, W = 0;
    size_t positions() const { return T * H * W; }
    size_t padded() const { return (T + 2) * (H + 2) * (W + 2); }
    // The padded row of position i ((f, y, x) row-major)
    size_t pad(size_t i) const {
        const size_t x = i % W, y = (i / W) % H, f = i / (W * H);
        return ((f + 1) * (H + 2) + y + 1) * (W + 2) + x + 1;
    }
};

// 64-byte aligned storage of n values, not initialized.
template <class T>
class Buffer {
public:
    explicit Buffer(size_t n)
        : p_(static_cast<T*>(::operator new(std::max<size_t>(1, n) * sizeof(T), std::align_val_t(64)))) {}
    ~Buffer() { ::operator delete(p_, std::align_val_t(64)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* get() const { return p_; }

private:
    T* p_;
};

// A conv's packed weights ("conv3d64": groups of 64 outputs, each [27 in / 2][width][2], column tap * in + c), its
// bias and sizes.
struct ConvW {
    const uint16_t* w = nullptr;
    const float* b = nullptr;
    size_t in = 0, out = 0;
};

// Where a conv's sums go (the epilogue). store: y [positions][out] = the sums; add: y += the sums; d2s: the depth to
// space into y, the next grid's rows of `channels` (out / (st sh sw)), the first st - 1 frames dropped; rgb: the
// unpatchified pixels, (v * 0.5 + 0.5) clamped to [0, 1], into f32 as they are and / or u8 times 255 rounded to even,
// both [T][H patch][W patch][3]; input (a resnet's conv, out == in): v = the sums, or y += the sums and v = y (if y is
// not null), then the next conv's padded input a (same grid) = bf16(v), or with act bf16(SiLU(PixRMS(v))).
struct Sink {
    enum Kind { store, add, d2s, rgb, input } kind = store;
    float* y = nullptr;
    size_t st = 1, sh = 1, sw = 1, channels = 0;
    Grid next;
    uint8_t* u8 = nullptr;
    float* f32 = nullptr;
    size_t patch = 1;
    uint16_t* a = nullptr;
    bool act = false;
    float eps = 0.f;
};

#if CPU_TEXT_X86
// The tiles' accumulators are named variables a<row><panel>, each statement unrolled by the macros below for the
// MR x NP of the instantiation: MSVC keeps an array of them on the stack.
#define LTX25_VAE_ROW(f, r) f(r, 0) f(r, 1) f(r, 2) f(r, 3)
#define LTX25_VAE_TILE(f) LTX25_VAE_ROW(f, 0) LTX25_VAE_ROW(f, 1) LTX25_VAE_ROW(f, 2) LTX25_VAE_ROW(f, 3) LTX25_VAE_ROW(f, 4) LTX25_VAE_ROW(f, 5)
#define LTX25_VAE_ROWS(f) f(0) f(1) f(2) f(3) f(4) f(5)

// R positions by NP panels of 16 outputs: acc = init (the bias) or y (the sums so far), then per input pair one
// 64-byte load of each panel, a broadcast of each position's pair (cpu_text's pair_avx512) and R NP vdpbf16ps; y =
// acc. rows[r] is position r's input at the chunk's first channel, w the group at the chunk's first pair (rows of NP
// 32 values), pf (or null) the next chunk's weights, to prefetch.
template <int R, int NP>
CPU_TEXT_AVX512BF16 inline void tile_avx512bf16(const uint16_t* const* rows, const uint16_t* w, size_t pairs, float* y,
                                                size_t ldy, const float* init, const uint16_t* pf) {
#define LTX25_VAE_DECLARE(r, p) __m512 a##r##p = _mm512_setzero_ps();
#define LTX25_VAE_INIT(r, p) \
    if constexpr (R > r && NP > p) a##r##p = init ? _mm512_loadu_ps(init + p * 16) : _mm512_loadu_ps(y + r * ldy + p * 16);
#define LTX25_VAE_POINTER(r) const uint16_t* x##r = rows[R > r ? r : 0];
#define LTX25_VAE_DOT(r)                                                                              \
    if constexpr (R > r) {                                                                            \
        const __m512i xr = cpu_text::pair_avx512<(NP > 1)>(x##r + 2 * k);                             \
        a##r##0 = _mm512_dpbf16_ps(a##r##0, (__m512bh)xr, (__m512bh)w0);                              \
        if constexpr (NP > 1) a##r##1 = _mm512_dpbf16_ps(a##r##1, (__m512bh)xr, (__m512bh)w1);        \
        if constexpr (NP > 2) a##r##2 = _mm512_dpbf16_ps(a##r##2, (__m512bh)xr, (__m512bh)w2);        \
        if constexpr (NP > 3) a##r##3 = _mm512_dpbf16_ps(a##r##3, (__m512bh)xr, (__m512bh)w3);        \
    }
#define LTX25_VAE_STORE(r, p) \
    if constexpr (R > r && NP > p) _mm512_storeu_ps(y + r * ldy + p * 16, a##r##p);
    constexpr size_t wstep = NP * 32;
    LTX25_VAE_TILE(LTX25_VAE_DECLARE)
    LTX25_VAE_TILE(LTX25_VAE_INIT)
    LTX25_VAE_ROWS(LTX25_VAE_POINTER)
    for (size_t k = 0; k < pairs; ++k, w += wstep) {
        if (pf) {
            for (int p = 0; p < NP; ++p) _mm_prefetch(reinterpret_cast<const char*>(pf + p * 32), _MM_HINT_T0);
            pf += wstep;
        }
        __m512i w0 = _mm512_loadu_si512(w), w1 = w0, w2 = w0, w3 = w0;
        if constexpr (NP > 1) w1 = _mm512_loadu_si512(w + 32);
        if constexpr (NP > 2) w2 = _mm512_loadu_si512(w + 64);
        if constexpr (NP > 3) w3 = _mm512_loadu_si512(w + 96);
        LTX25_VAE_ROWS(LTX25_VAE_DOT)
    }
    LTX25_VAE_TILE(LTX25_VAE_STORE)
#undef LTX25_VAE_DECLARE
#undef LTX25_VAE_INIT
#undef LTX25_VAE_POINTER
#undef LTX25_VAE_DOT
#undef LTX25_VAE_STORE
}
#undef LTX25_VAE_ROW
#undef LTX25_VAE_TILE
#undef LTX25_VAE_ROWS

using Tile = void (*)(const uint16_t* const* rows, const uint16_t* w, size_t pairs, float* y, size_t ldy,
                      const float* init, const uint16_t* pf);

inline Tile avx512bf16_tile(size_t rows, size_t panels) {
    static const Tile table[MR][4] = {
        {tile_avx512bf16<1, 1>, tile_avx512bf16<1, 2>, tile_avx512bf16<1, 3>, tile_avx512bf16<1, 4>},
        {tile_avx512bf16<2, 1>, tile_avx512bf16<2, 2>, tile_avx512bf16<2, 3>, tile_avx512bf16<2, 4>},
        {tile_avx512bf16<3, 1>, tile_avx512bf16<3, 2>, tile_avx512bf16<3, 3>, tile_avx512bf16<3, 4>},
        {tile_avx512bf16<4, 1>, tile_avx512bf16<4, 2>, tile_avx512bf16<4, 3>, tile_avx512bf16<4, 4>},
        {tile_avx512bf16<5, 1>, tile_avx512bf16<5, 2>, tile_avx512bf16<5, 3>, tile_avx512bf16<5, 4>},
        {tile_avx512bf16<6, 1>, tile_avx512bf16<6, 2>, tile_avx512bf16<6, 3>, tile_avx512bf16<6, 4>}};
    return table[rows - 1][panels - 1];
}

// e^x for 16 floats: cpu_text's exp_avx2 (Cephes' expf), lane for lane the same.
LTX25_VAE_AVX512 inline __m512 exp_avx512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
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

// 16 floats to bf16, rounded to nearest even (cpu_text's to_bf16).
LTX25_VAE_AVX512 inline __m256i bf16_avx512(__m512 f) {
    const __m512i u = _mm512_castps_si512(f);
    const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), odd), 16));
}

// One position's C channels (C % 16 == 0) into a conv input: bf16(x), or with act bf16(SiLU(x / sqrt(mean(x^2) +
// eps))), the sum of squares in float64.
LTX25_VAE_AVX512 inline void row_avx512(const float* x, size_t C, bool act, float eps, uint16_t* y) {
    if (!act) {
        for (size_t i = 0; i < C; i += 16)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), bf16_avx512(_mm512_loadu_ps(x + i)));
        return;
    }
    __m512d s0 = _mm512_setzero_pd(), s1 = s0;
    for (size_t i = 0; i < C; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        const __m512d lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
        const __m512d hi = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
        s0 = _mm512_fmadd_pd(lo, lo, s0);
        s1 = _mm512_fmadd_pd(hi, hi, s1);
    }
    const double sq = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    const __m512 s = _mm512_set1_ps(static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(C) + static_cast<double>(eps))));
    const __m512 one = _mm512_set1_ps(1.f), zero = _mm512_setzero_ps();
    for (size_t i = 0; i < C; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + i), s);
        const __m512 silu = _mm512_div_ps(v, _mm512_add_ps(one, exp_avx512(_mm512_sub_ps(zero, v))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), bf16_avx512(silu));
    }
}
#endif

// The same in plain C++: a tile of up to MR positions by `panels` panels, a position's conv input.
inline void tile_scalar(size_t rows, size_t panels, const uint16_t* const* x, const uint16_t* w, size_t pairs, float* y,
                        size_t ldy, const float* init) {
    const size_t width = panels * 16, wstep = width * 2;
    float acc[MR][GROUP], w0[GROUP], w1[GROUP];
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < width; ++o) acc[r][o] = init ? init[o] : y[r * ldy + o];
    for (size_t k = 0; k < pairs; ++k, w += wstep) {
        for (size_t o = 0; o < width; ++o) {
            w0[o] = cpu_text::bf16_to_f32(w[2 * o]);
            w1[o] = cpu_text::bf16_to_f32(w[2 * o + 1]);
        }
        for (size_t r = 0; r < rows; ++r) {
            const float x0 = cpu_text::bf16_to_f32(x[r][2 * k]), x1 = cpu_text::bf16_to_f32(x[r][2 * k + 1]);
            for (size_t o = 0; o < width; ++o) acc[r][o] += x0 * w0[o] + x1 * w1[o];
        }
    }
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < width; ++o) y[r * ldy + o] = acc[r][o];
}

inline void row_scalar(const float* x, size_t C, bool act, float eps, uint16_t* y) {
    const float s = act ? cpu_text::rms_scale(x, C, eps) : 1.f;
    for (size_t i = 0; i < C; ++i) {
        const float v = x[i] * s;
        y[i] = cpu_text::to_bf16(act ? v / (1.f + std::exp(-v)) : v);
    }
}

// Zeroes the borders in space of every frame of a padded copy (C channels).
inline void zero_borders(Pool& pool, uint16_t* a, const Grid& g, size_t C) {
    const size_t Hp = g.H + 2, Wp = g.W + 2;
    pool.run(g.T + 2, [&](size_t f) {
        uint16_t* fr = a + f * Hp * Wp * C;
        std::memset(fr, 0, Wp * C * sizeof(uint16_t));
        std::memset(fr + (Hp - 1) * Wp * C, 0, Wp * C * sizeof(uint16_t));
        for (size_t y = 1; y + 1 < Hp; ++y) {
            std::memset(fr + y * Wp * C, 0, C * sizeof(uint16_t));
            std::memset(fr + (y * Wp + Wp - 1) * C, 0, C * sizeof(uint16_t));
        }
    });
}

// The replicate padding in time: the first frame once more before it, the last once more after it.
inline void repeat_edges(Pool& pool, uint16_t* a, const Grid& g, size_t C) {
    const size_t frame = (g.H + 2) * (g.W + 2) * C, parts = 16, part = (frame + parts - 1) / parts;
    pool.run(2 * parts, [&](size_t j) {
        const size_t at = (j % parts) * part, n = std::min(frame, at + part) - std::min(frame, at);
        if (n == 0) return;
        const size_t dst = j < parts ? 0 : g.T + 1, src = j < parts ? 1 : g.T;
        std::memcpy(a + dst * frame + at, a + src * frame + at, n * sizeof(uint16_t));
    });
}

// One position's C channels into a conv input: bf16(x), or with act bf16(SiLU(PixRMS(x))).
inline void input_row(Isa isa, const float* x, size_t C, bool act, float eps, uint16_t* y) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return row_avx512(x, C, act, eps, y);
#endif
    row_scalar(x, C, act, eps, y);
}

// A conv's padded input from rows x [positions][C] fp32 (a pass over them).
inline void to_input(Pool& pool, Isa isa, const float* x, const Grid& g, size_t C, bool act, float eps, uint16_t* a) {
    pool.run(g.T * g.H, [&](size_t fy) {
        const size_t i0 = fy * g.W;
        uint16_t* dst = a + g.pad(i0) * C;
        for (size_t i = 0; i < g.W; ++i) input_row(isa, x + (i0 + i) * C, C, act, eps, dst + i * C);
    });
    repeat_edges(pool, a, g, C);
}

// The epilogue of a job: the sums of positions [i0, i1) (the strip, rows of GROUP) for outputs [n0, n0 + width).
inline void finish(const Sink& s, const Grid& g, size_t out, const float* strip, size_t i0, size_t i1, size_t n0,
                   size_t width) {
    if (s.kind == Sink::store || s.kind == Sink::add) {
        for (size_t i = i0; i < i1; ++i) {
            const float* v = strip + (i - i0) * GROUP;
            float* y = s.y + i * out + n0;
            if (s.kind == Sink::store) {
                std::memcpy(y, v, width * sizeof(float));
            } else {
                for (size_t o = 0; o < width; ++o) y[o] = v[o] + y[o];
            }
        }
        return;
    }
    if (s.kind == Sink::d2s) {
        // Output o = c S + sub, sub = (dt sh + dy) sw + dx: channel c of (f st + dt - (st - 1), y sh + dy, x sw + dx)
        const size_t S = s.st * s.sh * s.sw, c0 = n0 / S, n = width / S;
        for (size_t i = i0; i < i1; ++i) {
            const size_t x = i % g.W, y = (i / g.W) % g.H, f = i / (g.W * g.H);
            const float* v = strip + (i - i0) * GROUP;
            for (size_t sub = 0; sub < S; ++sub) {
                const size_t dt = sub / (s.sh * s.sw), dy = sub / s.sw % s.sh, dx = sub % s.sw;
                if (f * s.st + dt < s.st - 1) continue;
                const size_t F = f * s.st + dt - (s.st - 1), Y = y * s.sh + dy, X = x * s.sw + dx;
                float* dst = s.y + ((F * s.next.H + Y) * s.next.W + X) * s.channels + c0;
                for (size_t c = 0; c < n; ++c) dst[c] = v[c * S + sub];
            }
        }
        return;
    }
    // rgb: output c p^2 + i p + j is pixel (y p + j, x p + i) of channel c
    const size_t p = s.patch, Wo = g.W * p, Ho = g.H * p;
    for (size_t i = i0; i < i1; ++i) {
        const size_t x = i % g.W, y = (i / g.W) % g.H, f = i / (g.W * g.H);
        const float* v = strip + (i - i0) * GROUP;
        for (size_t o = n0; o < n0 + width; ++o) {
            const size_t c = o / (p * p), xi = o / p % p, yj = o % p;
            const size_t at = ((f * Ho + y * p + yj) * Wo + x * p + xi) * 3 + c;
            float t = v[o - n0] * 0.5f + 0.5f;                               // v * 0.5 is exact: fused or not
            t = std::min(1.f, std::max(0.f, t));
            if (s.f32) s.f32[at] = t;
            if (s.u8) {
                // t * 255 in float32, then rounded half to even (numpy's round)
#if CPU_TEXT_X86
                s.u8[at] = static_cast<uint8_t>(_mm_cvtss_si32(_mm_set_ss(t * 255.f)));
#else
                s.u8[at] = static_cast<uint8_t>(std::nearbyint(t * 255.f));
#endif
            }
        }
    }
}

// A chunk of a conv's inputs: tap `tap`'s channels [c0, c0 + n).
struct Chunk {
    size_t tap, c0, n;
};

// The sums of L's outputs [n0, n0 + width) for the m positions of padded rows prow into y (rows ldy apart): the bias,
// then the chunks in order, each over all the positions a tile at a time, its weights prefetched during the previous
// chunk's first tile; `after` (or null) is prefetched during the last chunk's. off[t]: tap t's input row less the
// output's.
inline void sums(Isa isa, const ConvW& L, const std::vector<Chunk>& chunks, const ptrdiff_t* off, const uint16_t* a,
                 const size_t* prow, size_t m, size_t n0, float* y, size_t ldy, const uint16_t* after) {
    const size_t C = L.in, K = TAPS * C, width = std::min(GROUP, L.out - n0), panels = width / 16;
    const uint16_t* wg = L.w + n0 * K;
    const uint16_t* rows[MR];
    for (size_t q = 0; q < chunks.size(); ++q) {
        const Chunk& ch = chunks[q];
        const uint16_t* w = wg + (ch.tap * C + ch.c0) * width;
        const uint16_t* next = q + 1 < chunks.size() ? wg + (chunks[q + 1].tap * C + chunks[q + 1].c0) * width : after;
        const float* init = q == 0 ? L.b + n0 : nullptr;
        for (size_t r = 0; r < m; r += MR) {
            const size_t n = std::min(MR, m - r);
            for (size_t k = 0; k < n; ++k)
                rows[k] = a + (static_cast<ptrdiff_t>(prow[r + k]) + off[ch.tap]) * static_cast<ptrdiff_t>(C) +
                          static_cast<ptrdiff_t>(ch.c0);
#if CPU_TEXT_X86
            if (isa == Isa::avx512bf16) {
                avx512bf16_tile(n, panels)(rows, w, ch.n / 2, y + r * ldy, ldy, init, r == 0 ? next : nullptr);
                continue;
            }
#endif
            tile_scalar(n, panels, rows, w, ch.n / 2, y + r * ldy, ldy, init);
        }
    }
}

// The positions of a job of a conv into Sink::input: its strip holds all `out` sums of each, 192 KB.
inline size_t input_block(size_t out) {
    return std::clamp<size_t>(49152 / std::max<size_t>(1, out) / MR * MR, MR, BLOCK);
}

// The conv of L over grid g from its padded input a (L.in channels), into s. Into Sink::input a job is a block of
// positions (input_block) over all the output groups, its epilogue the next conv's input; otherwise a job is a block
// of positions (24 to BLOCK, at least 4 jobs a thread where the positions allow) by a group of 64 outputs, the
// blocks of a group together when the weights are larger than the caches hold, else the groups of a block together.
// A job's sums are sums() into its strip; after the last chunk the epilogue writes its rows.
inline void conv(Pool& pool, Isa isa, const ConvW& L, const Grid& g, const uint16_t* a, const Sink& s) {
    const size_t R = g.positions(), C = L.in, K = TAPS * C, groups = (L.out + GROUP - 1) / GROUP;
    if (R == 0) return;
    // Tap (kt, ky, kx)'s input row: the output's padded row plus off
    std::array<ptrdiff_t, TAPS> off{};
    const ptrdiff_t Wp = static_cast<ptrdiff_t>(g.W + 2), plane = static_cast<ptrdiff_t>(g.H + 2) * Wp;
    for (size_t t = 0; t < TAPS; ++t)
        off[t] = (static_cast<ptrdiff_t>(t / 9) - 1) * plane + (static_cast<ptrdiff_t>(t / 3 % 3) - 1) * Wp +
                 static_cast<ptrdiff_t>(t % 3) - 1;
    std::vector<Chunk> chunks;
    for (size_t t = 0; t < TAPS; ++t)
        for (size_t c = 0; c < C; c += KC) chunks.push_back({t, c, std::min(KC, C - c)});

    if (s.kind == Sink::input) {
        const size_t rb = input_block(L.out), blocks = (R + rb - 1) / rb;
        pool.run(blocks, [&](size_t b) {
            const size_t i0 = b * rb, m = std::min(R, i0 + rb) - i0;
            thread_local avector<float> strip;
            thread_local std::vector<size_t> prow;
            if (strip.size() < rb * L.out) strip.resize(rb * L.out);
            prow.resize(m);
            for (size_t i = 0; i < m; ++i) prow[i] = g.pad(i0 + i);
            for (size_t gi = 0; gi < groups; ++gi)
                sums(isa, L, chunks, off.data(), a, prow.data(), m, gi * GROUP, strip.data() + gi * GROUP, L.out,
                     gi + 1 < groups ? L.w + (gi + 1) * GROUP * K : nullptr);
            for (size_t i = 0; i < m; ++i) {
                float* v = strip.data() + i * L.out;
                if (s.y) {
                    float* y = s.y + (i0 + i) * L.out;
                    for (size_t o = 0; o < L.out; ++o) y[o] = v[o] + y[o];
                    v = y;
                }
                input_row(isa, v, L.out, s.act, s.eps, s.a + prow[i] * L.out);
            }
        });
        repeat_edges(pool, s.a, g, L.out);
        return;
    }

    size_t rb = std::clamp<size_t>(R * groups / (4 * pool.size()), 4 * MR, BLOCK);
    rb = (rb + MR - 1) / MR * MR;
    const size_t blocks = (R + rb - 1) / rb;
    const bool by_block = L.out * K * sizeof(uint16_t) <= (size_t(16) << 20);
    pool.run(blocks * groups, [&](size_t j) {
        const size_t b = by_block ? j / groups : j % blocks, gi = by_block ? j % groups : j / blocks;
        const size_t i0 = b * rb, i1 = std::min(R, i0 + rb), n0 = gi * GROUP;
        thread_local avector<float> strip;
        thread_local std::vector<size_t> prow;
        if (strip.size() < BLOCK * GROUP) strip.resize(BLOCK * GROUP);
        prow.resize(i1 - i0);
        for (size_t i = i0; i < i1; ++i) prow[i - i0] = g.pad(i);
        sums(isa, L, chunks, off.data(), a, prow.data(), i1 - i0, n0, strip.data(), GROUP, nullptr);
        finish(s, g, L.out, strip.data(), i0, i1, n0, std::min(GROUP, L.out - n0));
    });
}

}  // namespace video_ops

class VideoDecoder {
public:
    // Called after each conv with the work done so far, in thousandths of the decode's multiply-adds; returning false
    // stops the decode (decode then returns no frames).
    using Progress = std::function<bool(int done, int total)>;

    // Reads entry["file"] through entry (bundle.json's "vae_video" entry): the weights, 0.81 GB, in one read.
    VideoDecoder(const ModelFiles& files, const nlohmann::json& entry);

    // The frames for the DiT's latents: tokens (f, y, x) row-major over frames x h x w, a token's latent_channels()
    // values at the start of its row (row stride ld floats), normalized as the DiT leaves them (before latents_std and
    // latents_mean). Returns RGB8 [out_frames(frames)][scale() h][scale() w][3], the pipeline's frames; empty if
    // progress returned false.
    std::vector<uint8_t> decode(const float* lat, int frames, int h, int w, size_t ld, const Progress& progress = {}) const;

    // For tests: the frames before the uint8 rounding, float32 in [0, 1] (the same layout). With stage_ms, the
    // milliseconds of conv_in, the mid block, each up block and conv_out (each with the passes before its convs),
    // then of all the passes (PixRMS, SiLU, bf16) together.
    std::vector<float> decode_float(const float* lat, int frames, int h, int w, size_t ld,
                                    std::vector<double>* stage_ms = nullptr, const Progress& progress = {}) const;

    // Frames of a video of `frames` latent frames: 8 (frames - 1) + 1.
    int out_frames(int frames) const { return frames > 0 ? (frames - 1) * static_cast<int>(temporal_) + 1 : 0; }
    int scale() const { return static_cast<int>(scale_); }
    int latent_channels() const { return static_cast<int>(latent_); }

    // Threads of a decode (default: the machine's) and the GEMM's instruction set (default: the best the CPU has;
    // anything but AVX-512 BF16 runs the plain C++).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(cpu_text::Isa isa);
    cpu_text::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

    // The bytes a decode allocates at most besides the weights and the frames, and its multiply-adds (for tests).
    size_t work_bytes(int frames, int h, int w) const;
    double macs(int frames, int h, int w) const;

private:
    struct Resnet {
        video_ops::ConvW conv1, conv2;
    };
    struct Block {
        size_t st = 1, sh = 1, sw = 1, in = 0, channels = 0;
        video_ops::ConvW up;
        std::vector<Resnet> resnets;
    };
    // A decode's stages of resnets (the mid block's, then each block's): grid, channels, and whether their convs
    // run into Sink::input (the passes in their epilogue; a job a block of positions over all the outputs, so only
    // where the blocks are many) or into store / add with a pass before each conv. The buffers' values: x (fp32,
    // every stage's residual stream, the upsamplers' outputs), the padded input (bf16, every conv's), the second
    // padded input (the stages into Sink::input) and conv1's output (fp32, the others).
    struct Plan {
        struct Stage {
            video_ops::Grid g;
            size_t C = 0;
            bool fused = false;
        };
        std::vector<Stage> stages;
        size_t x = 0, in = 0, in2 = 0, t = 0;
    };

    Plan plan(size_t frames, size_t h, size_t w) const;
    bool run(const float* lat, size_t frames, size_t h, size_t w, size_t ld, uint8_t* u8, float* f32,
             std::vector<double>* stage_ms, const Progress& progress) const;
    void check(int frames, int h, int w, size_t ld) const;

    size_t latent_ = 0, out_ = 0, patch_ = 0, channels_ = 0, scale_ = 0, temporal_ = 0;
    float eps_ = 1e-8f;
    size_t threads_ = 1;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
    cpu_text::WeightBlock weights_;                                           // the file, which the pointers point into
    const float *mean_ = nullptr, *std_ = nullptr;
    video_ops::ConvW conv_in_, conv_out_;
    std::vector<Resnet> mid_;
    std::vector<Block> blocks_;
};

inline VideoDecoder::VideoDecoder(const ModelFiles& files, const nlohmann::json& e) {
    // Sizes
    latent_ = e.at("latent_channels").get<size_t>();
    out_ = e.at("out_channels").get<size_t>();
    patch_ = e.at("patch").get<size_t>();
    channels_ = e.at("channels").get<size_t>();
    eps_ = e.at("norm_eps").get<float>();
    scale_ = e.at("scale").get<size_t>();
    temporal_ = e.at("temporal_scale").get<size_t>();
    const size_t mid = e.at("mid_resnets").get<size_t>();
    bool known = e.value("kind", std::string()) == "ltx2_video_conv" && latent_ % 16 == 0 && latent_ > 0 &&
                 channels_ % 64 == 0 && channels_ > 0 && out_ * patch_ * patch_ % 16 == 0 && out_ == 3 && patch_ > 0;
    size_t sp = patch_, tp = 1, cin = channels_;
    for (const nlohmann::json& b : e.at("blocks")) {
        Block B;
        const auto stride = b.at("stride").get<std::vector<size_t>>();
        known = known && stride.size() == 3;
        if (!known) break;
        B.st = stride[0];
        B.sh = stride[1];
        B.sw = stride[2];
        B.in = b.at("in").get<size_t>();
        B.channels = b.at("channels").get<size_t>();
        const size_t S = B.st * B.sh * B.sw;
        known = known && B.in == cin && B.channels % 64 == 0 && B.st >= 1 && B.sh >= 1 && B.sw >= 1 &&
                video_ops::GROUP % S == 0;
        B.resnets.resize(b.at("resnets").get<size_t>());
        sp *= B.sh;
        tp *= B.st;
        cin = B.channels;
        blocks_.push_back(std::move(B));
    }
    known = known && !blocks_.empty() && sp == scale_ && tp == temporal_;
    if (!known) throw std::runtime_error("ltx25: unknown vae_video entry");
    for (const Block& B : blocks_)
        if (B.sh != B.sw) throw std::runtime_error("ltx25: unknown vae_video entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = cpu_text::best_isa();

    // Weights: the whole file in one read; tensors checked against their stored shape, type and layout
    cpu_text::FileWeights wf(files.path(e.at("file").get<std::string>()), e.at("tensors"), "ltx25: vae weight ",
                             std::min<size_t>(8, threads_));
    const auto tensor = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return wf.tensor(name, shape, layout, std::strcmp(layout, "conv3d64") == 0);
    };
    const auto conv = [&](const std::string& name, size_t out, size_t in) {
        video_ops::ConvW c;
        c.w = static_cast<const uint16_t*>(tensor(name + ".weight", {out, in, 3, 3, 3}, "conv3d64"));
        c.b = static_cast<const float*>(tensor(name + ".bias", {out}, "plain"));
        c.out = out;
        c.in = in;
        return c;
    };
    mean_ = static_cast<const float*>(tensor("latents_mean", {latent_}, "plain"));
    std_ = static_cast<const float*>(tensor("latents_std", {latent_}, "plain"));
    conv_in_ = conv("conv_in", channels_, latent_);
    for (size_t r = 0; r < mid; ++r)
        mid_.push_back({conv("mid." + std::to_string(r) + ".conv1", channels_, channels_),
                        conv("mid." + std::to_string(r) + ".conv2", channels_, channels_)});
    for (size_t i = 0; i < blocks_.size(); ++i) {
        Block& B = blocks_[i];
        const std::string p = "up." + std::to_string(i) + ".";
        B.up = conv(p + "upsampler", B.channels * B.st * B.sh * B.sw, B.in);
        for (size_t r = 0; r < B.resnets.size(); ++r)
            B.resnets[r] = {conv(p + std::to_string(r) + ".conv1", B.channels, B.channels),
                            conv(p + std::to_string(r) + ".conv2", B.channels, B.channels)};
    }
    conv_out_ = conv("conv_out", out_ * patch_ * patch_, blocks_.back().channels);
    weights_ = wf.release();
}

inline void VideoDecoder::set_isa(cpu_text::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(cpu_text::best_isa()))
        throw std::runtime_error(std::string("ltx25: this CPU has no ") + cpu_text::isa_name(isa));
    isa_ = isa;
}

inline void VideoDecoder::check(int frames, int h, int w, size_t ld) const {
    if (frames <= 0 || h <= 0 || w <= 0 || ld < latent_) throw std::runtime_error("ltx25: no latents to decode");
}

inline double VideoDecoder::macs(int frames, int h, int w) const {
    using video_ops::Grid;
    Grid g{static_cast<size_t>(frames), static_cast<size_t>(h), static_cast<size_t>(w)};
    const auto of = [](const Grid& g, const video_ops::ConvW& L) {
        return static_cast<double>(g.positions()) * static_cast<double>(L.out) * 27.0 * static_cast<double>(L.in);
    };
    double m = of(g, conv_in_);
    for (const Resnet& r : mid_) m += of(g, r.conv1) + of(g, r.conv2);
    for (const Block& B : blocks_) {
        m += of(g, B.up);
        g = {(g.T - 1) * B.st + 1, g.H * B.sh, g.W * B.sw};
        for (const Resnet& r : B.resnets) m += of(g, r.conv1) + of(g, r.conv2);
    }
    return m + of(g, conv_out_);
}

inline VideoDecoder::Plan VideoDecoder::plan(size_t frames, size_t h, size_t w) const {
    using video_ops::Grid;
    Plan p;
    Grid g{frames, h, w};
    size_t C = channels_;
    p.in = g.padded() * latent_;
    p.x = g.positions() * C;
    // A stage into Sink::input where it makes 8 jobs a thread (its strips hold all the channels: up to 512)
    const auto stage = [&](size_t resnets) {
        Plan::Stage s{g, C, C <= 512 && g.positions() / video_ops::input_block(C) >= 8 * threads_};
        if (resnets > 0) {
            p.in = std::max(p.in, g.padded() * C);
            if (s.fused) p.in2 = std::max(p.in2, g.padded() * C);
            else p.t = std::max(p.t, g.positions() * C);
        }
        p.stages.push_back(s);
    };
    stage(mid_.size());
    for (const Block& B : blocks_) {
        p.in = std::max(p.in, g.padded() * C);                                // the upsampler's input
        g = {(g.T - 1) * B.st + 1, g.H * B.sh, g.W * B.sw};
        C = B.channels;
        p.x = std::max(p.x, g.positions() * C);
        stage(B.resnets.size());
    }
    p.in = std::max(p.in, g.padded() * C);                                    // conv_out's input
    return p;
}

inline size_t VideoDecoder::work_bytes(int frames, int h, int w) const {
    const Plan p = plan(static_cast<size_t>(frames), static_cast<size_t>(h), static_cast<size_t>(w));
    return (p.x + p.t) * sizeof(float) + (p.in + p.in2) * sizeof(uint16_t);
}

inline std::vector<uint8_t> VideoDecoder::decode(const float* lat, int frames, int h, int w, size_t ld,
                                                 const Progress& progress) const {
    check(frames, h, w, ld);
    std::vector<uint8_t> video(static_cast<size_t>(out_frames(frames)) * h * scale_ * w * scale_ * out_);
    if (!run(lat, frames, h, w, ld, video.data(), nullptr, nullptr, progress)) return {};
    return video;
}

inline std::vector<float> VideoDecoder::decode_float(const float* lat, int frames, int h, int w, size_t ld,
                                                     std::vector<double>* stage_ms, const Progress& progress) const {
    check(frames, h, w, ld);
    std::vector<float> video(static_cast<size_t>(out_frames(frames)) * h * scale_ * w * scale_ * out_);
    if (!run(lat, frames, h, w, ld, nullptr, video.data(), stage_ms, progress)) return {};
    return video;
}

inline bool VideoDecoder::run(const float* lat, size_t frames, size_t h, size_t w, size_t ld, uint8_t* u8, float* f32,
                              std::vector<double>* stage_ms, const Progress& progress) const {
    using namespace video_ops;
    // The stages' times (decode_float's stage_ms): conv_in, mid, the blocks, conv_out, then the passes
    const size_t stages = blocks_.size() + 3, PASSES = stages;
    if (stage_ms) stage_ms->assign(stages + 1, 0.0);
    auto clock = std::chrono::steady_clock::now();
    const auto lap = [&](size_t stage) {
        if (!stage_ms) return;
        const auto now = std::chrono::steady_clock::now();
        (*stage_ms)[stage] += std::chrono::duration<double, std::milli>(now - clock).count();
        clock = now;
    };
    // The progress, in multiply-adds
    const double total = macs(static_cast<int>(frames), static_cast<int>(h), static_cast<int>(w));
    double done = 0;
    const auto step = [&](const Grid& g, const ConvW& L) {
        done += static_cast<double>(g.positions()) * static_cast<double>(L.out) * 27.0 * static_cast<double>(L.in);
        return !progress || progress(static_cast<int>(std::min(1000.0, std::floor(1000.0 * done / total))), 1000);
    };

    // The buffers, for the whole decode (plan): x, the padded input a (and a2), conv1's output t
    const Plan p = plan(frames, h, w);
    Pool pool(threads_);
    Buffer<float> x(p.x), t(p.t);
    Buffer<uint16_t> a(p.in), a2(p.in2);
    Grid g{frames, h, w};
    size_t C = channels_, stage = 0;
    bool ready = false;                                                       // a holds the next conv's input

    // conv_in: the latents times latents_std plus latents_mean, bf16, padded
    {
        const size_t L = latent_;
        uint16_t* ap = a.get();
        zero_borders(pool, ap, g, L);
        pool.run(g.T * g.H, [&](size_t fy) {
            for (size_t i = fy * g.W; i < (fy + 1) * g.W; ++i) {
                const float* src = lat + i * ld;
                uint16_t* dst = ap + g.pad(i) * L;
                for (size_t c = 0; c < L; ++c) dst[c] = cpu_text::to_bf16(src[c] * std_[c] + mean_[c]);
            }
        });
        repeat_edges(pool, ap, g, L);
        lap(PASSES);
        conv(pool, isa_, conv_in_, g, ap, {Sink::store, x.get()});
        lap(stage);
        if (!step(g, conv_in_)) return false;
    }

    // A stage's resnets, x += conv2(SiLU(PixRMS(conv1(SiLU(PixRMS(x)))))). Into Sink::input: conv1 from a into a2's
    // SiLU(PixRMS), conv2 from a2 into x and a's input of the next conv (SiLU(PixRMS(x)), or after the last resnet
    // the input of the conv after the stage: x itself for an upsampler, SiLU(PixRMS(x)) for conv_out); otherwise each
    // conv after a pass into a, conv1 into t
    const auto resnets = [&](const std::vector<Resnet>& list, const Plan::Stage& st, bool act_after) {
        if (list.empty()) return true;
        zero_borders(pool, a.get(), g, C);
        if (st.fused) {
            zero_borders(pool, a2.get(), g, C);
            to_input(pool, isa_, x.get(), g, C, true, eps_, a.get());
            lap(PASSES);
            for (size_t k = 0; k < list.size(); ++k) {
                Sink s1{Sink::input};
                s1.a = a2.get();
                s1.act = true;
                s1.eps = eps_;
                conv(pool, isa_, list[k].conv1, g, a.get(), s1);
                lap(stage);
                if (!step(g, list[k].conv1)) return false;
                Sink s2{Sink::input, x.get()};
                s2.a = a.get();
                s2.act = k + 1 < list.size() || act_after;
                s2.eps = eps_;
                conv(pool, isa_, list[k].conv2, g, a2.get(), s2);
                lap(stage);
                if (!step(g, list[k].conv2)) return false;
            }
            ready = true;
            return true;
        }
        for (const Resnet& r : list) {
            to_input(pool, isa_, x.get(), g, C, true, eps_, a.get());
            lap(PASSES);
            conv(pool, isa_, r.conv1, g, a.get(), {Sink::store, t.get()});
            lap(stage);
            if (!step(g, r.conv1)) return false;
            to_input(pool, isa_, t.get(), g, C, true, eps_, a.get());
            lap(PASSES);
            conv(pool, isa_, r.conv2, g, a.get(), {Sink::add, x.get()});
            lap(stage);
            if (!step(g, r.conv2)) return false;
        }
        ready = false;
        return true;
    };

    stage = 1;
    if (!resnets(mid_, p.stages[0], blocks_.empty())) return false;
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const Block& B = blocks_[i];
        ++stage;
        // The upsampler: its conv over x as it is, the depth to space into x (the next stage's)
        if (!ready) {
            zero_borders(pool, a.get(), g, C);
            to_input(pool, isa_, x.get(), g, C, false, eps_, a.get());
            lap(PASSES);
        }
        const Grid n{(g.T - 1) * B.st + 1, g.H * B.sh, g.W * B.sw};
        conv(pool, isa_, B.up, g, a.get(), {Sink::d2s, x.get(), B.st, B.sh, B.sw, B.channels, n});
        lap(stage);
        if (!step(g, B.up)) return false;
        g = n;
        C = B.channels;
        ready = false;
        if (!resnets(B.resnets, p.stages[i + 1], i + 1 == blocks_.size())) return false;
    }

    // conv_out over SiLU(PixRMS(x)), the pixels
    ++stage;
    if (!ready) {
        zero_borders(pool, a.get(), g, C);
        to_input(pool, isa_, x.get(), g, C, true, eps_, a.get());
        lap(PASSES);
    }
    Sink s{Sink::rgb};
    s.u8 = u8;
    s.f32 = f32;
    s.patch = patch_;
    conv(pool, isa_, conv_out_, g, a.get(), s);
    lap(stage);
    return step(g, conv_out_);
}

}  // namespace open_diffusion::ltx25

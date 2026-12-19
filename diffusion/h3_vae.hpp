// MiniMax-H3-Image's image VAE decoder on the CPU: the DiT's denoised latents to the RGB8 image the pipeline makes of
// them (kernels/utilities/dit-chain/export_h3_vae.py writes the weights and the bundle's "vae_image" entry; the sizes
// below are that entry's).
//
//   The network (diffusers models/autoencoders/autoencoder_kl_minimax_h3_image.py, MiniMaxH3ImageViTDecoder2d as
//     AutoencoderKLMiniMaxH3Image.decode runs it on a tile): a token per latent, proj_in (24 -> 1024), then 4 learned
//     register tokens and a zero token; 24 pre-norm blocks, x += out(attention(qkv(rms(x)))) and x += ff_out(value
//     silu(gate)) with [value | gate] = ff_in(rms(x)) (SwiGLU 4096); attention over the tile's tokens, 16 heads of 64,
//     q and k RMSNorm per head (no weight) and rotate-half RoPE on each head's first 32 dims (pairs i, i + 16): dims
//     0-7 turn with the token's row, 8-15 with its column, by 2 pi pos 100^(-j / 8) with pos = 2 (k + 1/2) / n - 1 over
//     the tile's n rows or columns (the registers and the zero token at 0); then LayerNorm and proj_out (1024 -> 768,
//     3 channels x 16 x 16 pixels of the latent). The norms' eps is 1e-5. The export folds the pipeline's z std + mean
//     and post_quant_conv into proj_in, the RMSNorm weights into the Linears after them, the LayerScale into out and
//     ff_out, and norm_out's affine and the ImageNet de-normalization (x std + mean per RGB channel) into proj_out: a
//     tile's output is the pipeline's RGB in [0, 1], before its clamp.
//   The pipeline (modular_pipelines/minimax_h3_image/decoders.py): the DiT's rows to latents [24, h, w]
//     (MiniMaxH3ImageAfterDenoiseStep), z std + mean, vae.decode with its tiling (on by default; _split_tiles: tiles
//     of 256 pixels, overlaps of at least 64 widened in steps of 16 until the tiles end at the image's edge, one tile
//     of the whole side where that is not longer; each tile decoded on its own; _stitch_tiles: tile by tile in rows, a
//     linear blend with the upper neighbour over the overlap rows, then with the left neighbour as decoded (not
//     blended) over the overlap columns, the overlap the next tile covers cut off), x std + mean, clamp to [0, 1],
//     times 255 and truncated to uint8. When the requested size is not the canvas it resizes that image with PIL's
//     LANCZOS: resize_lanczos below, bit for bit.
//
// The block Linears run on cpu_text.hpp's GEMM: weights bf16 (the export rounds the folded float32), inputs rounded to
// bf16, sums in fp32; ff_in with the SwiGLU after it in one pass over cpu_text's AVX-512 BF16 tiles (ff_in_swiglu: the
// same bits, without ff_in's fp32 output). proj_out, whose rounding shows in the pixels most, runs as three such GEMMs
// over hi + lo parts of its weights and inputs (x_hi W_hi + x_lo W_hi + x_hi W_lo), about fp32. The rest is fp32:
// proj_in, the residual stream, the norms, RoPE, attention (a job a tile and head: q / k norm and RoPE, then AVX-512
// tiles of 6 queries against all the tile's keys, the softmax in L1), the blend. Where the GEMM is not AVX-512 BF16
// the rows and the attention are cpu_text's (slower; the same arithmetic up to the order of a few sums). A chunk of
// tiles (set_chunk, default 8) runs through the blocks together, the GEMMs over all its rows and attention per tile.
// No row's result depends on the chunk or the threads, so the image does not either. The memory is the weights (0.81
// GB, read at load in one unbuffered read), a chunk's activations (7 MB a tile) and the decoded tiles of up to two
// tile rows (0.8 MB a tile), besides the image. A decode runs on the machine's hardware threads (set_threads), started
// for the call and joined before it returns, with denormals flushed to zero on them; the calling thread's MXCSR is
// restored.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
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

// The AVX-512 kernels' instruction set: MSVC compiles any intrinsic as it is, GCC and Clang need the function's target.
#if CPU_TEXT_X86 && (defined(__GNUC__) || defined(__clang__))
#define H3_VAE_AVX512 __attribute__((target("avx512f,avx2,fma")))
#else
#define H3_VAE_AVX512
#endif

namespace open_diffusion::h3 {

namespace vae_ops {

// The threads, the GEMM and the row operations are cpu_text.hpp's; the rows and the attention of heads of 64 have
// AVX-512 kernels here, for the CPUs with cpu_text's AVX-512 BF16 GEMM (the others run cpu_text's).
using namespace cpu_text;

#if CPU_TEXT_X86
// e^x for 16 floats: cpu_text's exp_avx2 (Cephes' expf), lane for lane the same.
H3_VAE_AVX512 inline __m512 exp_avx512(__m512 x) {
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

// 16 floats to bf16, rounded to nearest even (to_bf16).
H3_VAE_AVX512 inline __m256i bf16_avx512(__m512 f) {
    const __m512i u = _mm512_castps_si512(f);
    const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), odd), 16));
}

// sum x^2 of n floats (n % 16 == 0) in float64.
H3_VAE_AVX512 inline double square_sum_avx512(const float* x, size_t n) {
    __m512d s0 = _mm512_setzero_pd(), s1 = s0;
    for (size_t i = 0; i < n; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        const __m512d lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
        const __m512d hi = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
        s0 = _mm512_fmadd_pd(lo, lo, s0);
        s1 = _mm512_fmadd_pd(hi, hi, s1);
    }
    return _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
}

// y = bf16(x / sqrt(mean(x^2) + eps)) for a row of n floats (n % 16 == 0): rms_norm_bf16 without a weight.
H3_VAE_AVX512 inline void rms_bf16_avx512(const float* x, size_t n, float eps, uint16_t* y) {
    const float s = static_cast<float>(1.0 / std::sqrt(square_sum_avx512(x, n) / static_cast<double>(n) + static_cast<double>(eps)));
    const __m512 sv = _mm512_set1_ps(s);
    for (size_t i = 0; i < n; i += 16)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), bf16_avx512(_mm512_mul_ps(_mm512_loadu_ps(x + i), sv)));
}

// Heads of 64 in place: RMSNorm (no weight), then with cs / sn (16 each) rotate-half RoPE on dims 0-31, pairs (i,
// i + 16): (a, b) -> (a cos - b sin, b cos + a sin), the products rounded before the sum as rotate's are.
H3_VAE_AVX512 inline void qk_heads_avx512(float* v, size_t heads, float eps, const float* cs, const float* sn) {
    for (size_t h = 0; h < heads; ++h, v += 64) {
        const double sq = square_sum_avx512(v, 64);
        const __m512 s = _mm512_set1_ps(static_cast<float>(1.0 / std::sqrt(sq / 64.0 + static_cast<double>(eps))));
        __m512 a = _mm512_mul_ps(_mm512_loadu_ps(v), s), b = _mm512_mul_ps(_mm512_loadu_ps(v + 16), s);
        if (cs) {
            const __m512 c = _mm512_loadu_ps(cs), n = _mm512_loadu_ps(sn);
            const __m512 a2 = _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, n));
            b = _mm512_add_ps(_mm512_mul_ps(b, c), _mm512_mul_ps(a, n));
            a = a2;
        }
        _mm512_storeu_ps(v, a);
        _mm512_storeu_ps(v + 16, b);
        _mm512_storeu_ps(v + 32, _mm512_mul_ps(_mm512_loadu_ps(v + 32), s));
        _mm512_storeu_ps(v + 48, _mm512_mul_ps(_mm512_loadu_ps(v + 48), s));
    }
}

// y = bf16(value silu(gate)) for n floats (n % 16 == 0): sigmoid_row and bf16_row in one pass, the same bits.
H3_VAE_AVX512 inline void swiglu_avx512(const float* value, const float* gate, uint16_t* y, size_t n) {
    const __m512 one = _mm512_set1_ps(1.f), zero = _mm512_setzero_ps();
    for (size_t i = 0; i < n; i += 16) {
        const __m512 g = _mm512_loadu_ps(gate + i);
        const __m512 silu = _mm512_mul_ps(g, _mm512_div_ps(one, _mm512_add_ps(one, exp_avx512(_mm512_sub_ps(zero, g)))));
        const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(value + i), one), silu);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), bf16_avx512(v));
    }
}

// The attention's tiles: R query rows (up to 6) by NV vectors of 16 keys (scores) or by a head's 64 values, the sums
// in named registers a<row><vector> (MSVC keeps an array of them on the stack), unrolled by these macros.
#define H3_VAE_ROW(f, r) f(r, 0) f(r, 1) f(r, 2) f(r, 3)
#define H3_VAE_TILE(f) H3_VAE_ROW(f, 0) H3_VAE_ROW(f, 1) H3_VAE_ROW(f, 2) H3_VAE_ROW(f, 3) H3_VAE_ROW(f, 4) H3_VAE_ROW(f, 5)
#define H3_VAE_ROWS(f) f(0) f(1) f(2) f(3) f(4) f(5)
#define H3_VAE_DECLARE(r, v) __m512 a##r##v = _mm512_setzero_ps();

// s[r][0, 16 NV) = scale sum_d q[r][d] kt[d][0, 16 NV): q's rows ldq apart, kt (the keys transposed) ldk.
template <int R, int NV>
H3_VAE_AVX512 inline void scores_avx512(const float* q, size_t ldq, const float* kt, size_t ldk, size_t dim, float* s,
                                        size_t lds, float scale) {
#define H3_VAE_DOT(r)                                                                \
    if constexpr (R > r) {                                                           \
        const __m512 x = _mm512_set1_ps(q[r * ldq + d]);                             \
        a##r##0 = _mm512_fmadd_ps(x, k0, a##r##0);                                   \
        if constexpr (NV > 1) a##r##1 = _mm512_fmadd_ps(x, k1, a##r##1);             \
        if constexpr (NV > 2) a##r##2 = _mm512_fmadd_ps(x, k2, a##r##2);             \
        if constexpr (NV > 3) a##r##3 = _mm512_fmadd_ps(x, k3, a##r##3);             \
    }
#define H3_VAE_STORE(r, v) \
    if constexpr (R > r && NV > v) _mm512_storeu_ps(s + r * lds + v * 16, _mm512_mul_ps(a##r##v, sc));
    H3_VAE_TILE(H3_VAE_DECLARE)
    for (size_t d = 0; d < dim; ++d) {
        const float* kd = kt + d * ldk;
        const __m512 k0 = _mm512_loadu_ps(kd);
        __m512 k1 = k0, k2 = k0, k3 = k0;
        if constexpr (NV > 1) k1 = _mm512_loadu_ps(kd + 16);
        if constexpr (NV > 2) k2 = _mm512_loadu_ps(kd + 32);
        if constexpr (NV > 3) k3 = _mm512_loadu_ps(kd + 48);
        H3_VAE_ROWS(H3_VAE_DOT)
    }
    const __m512 sc = _mm512_set1_ps(scale);
    H3_VAE_TILE(H3_VAE_STORE)
#undef H3_VAE_DOT
#undef H3_VAE_STORE
}

// y[r][0, 64) = bf16(inv[r] sum_{j < n} p[r][j] v[j][0, 64)): p's rows ldp apart, v's ldv, y's ldy.
template <int R>
H3_VAE_AVX512 inline void values_avx512(const float* p, size_t ldp, const float* v, size_t ldv, size_t n,
                                        const float* inv, uint16_t* y, size_t ldy) {
#define H3_VAE_DOT(r)                                                                \
    if constexpr (R > r) {                                                           \
        const __m512 x = _mm512_set1_ps(p[r * ldp + j]);                             \
        a##r##0 = _mm512_fmadd_ps(x, w0, a##r##0);                                   \
        a##r##1 = _mm512_fmadd_ps(x, w1, a##r##1);                                   \
        a##r##2 = _mm512_fmadd_ps(x, w2, a##r##2);                                   \
        a##r##3 = _mm512_fmadd_ps(x, w3, a##r##3);                                   \
    }
#define H3_VAE_STORE(r, v)                                                                                          \
    if constexpr (R > r)                                                                                            \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + r * ldy + v * 16),                                       \
                            bf16_avx512(_mm512_mul_ps(a##r##v, _mm512_set1_ps(inv[r]))));
    H3_VAE_TILE(H3_VAE_DECLARE)
    for (size_t j = 0; j < n; ++j) {
        const float* vj = v + j * ldv;
        const __m512 w0 = _mm512_loadu_ps(vj), w1 = _mm512_loadu_ps(vj + 16), w2 = _mm512_loadu_ps(vj + 32),
                     w3 = _mm512_loadu_ps(vj + 48);
        H3_VAE_ROWS(H3_VAE_DOT)
    }
    H3_VAE_TILE(H3_VAE_STORE)
#undef H3_VAE_DOT
#undef H3_VAE_STORE
}
#undef H3_VAE_ROW
#undef H3_VAE_TILE
#undef H3_VAE_ROWS
#undef H3_VAE_DECLARE

using ScoreTile = void (*)(const float*, size_t, const float*, size_t, size_t, float*, size_t, float);
using ValueTile = void (*)(const float*, size_t, const float*, size_t, size_t, const float*, uint16_t*, size_t);

inline ScoreTile score_tile(size_t rows, size_t vectors) {
    static const ScoreTile table[6][4] = {
        {scores_avx512<1, 1>, scores_avx512<1, 2>, scores_avx512<1, 3>, scores_avx512<1, 4>},
        {scores_avx512<2, 1>, scores_avx512<2, 2>, scores_avx512<2, 3>, scores_avx512<2, 4>},
        {scores_avx512<3, 1>, scores_avx512<3, 2>, scores_avx512<3, 3>, scores_avx512<3, 4>},
        {scores_avx512<4, 1>, scores_avx512<4, 2>, scores_avx512<4, 3>, scores_avx512<4, 4>},
        {scores_avx512<5, 1>, scores_avx512<5, 2>, scores_avx512<5, 3>, scores_avx512<5, 4>},
        {scores_avx512<6, 1>, scores_avx512<6, 2>, scores_avx512<6, 3>, scores_avx512<6, 4>}};
    return table[rows - 1][vectors - 1];
}

inline ValueTile value_tile(size_t rows) {
    static const ValueTile table[6] = {values_avx512<1>, values_avx512<2>, values_avx512<3>,
                                       values_avx512<4>, values_avx512<5>, values_avx512<6>};
    return table[rows - 1];
}

// A row of scores in place: exp(s - max) for j < n and 0 in [n, n rounded up to 16); returns 1 / the sum.
H3_VAE_AVX512 inline float softmax_avx512(float* s, size_t n) {
    __m512 mx = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    size_t j = 0;
    for (; j + 16 <= n; j += 16) mx = _mm512_max_ps(mx, _mm512_loadu_ps(s + j));
    const __mmask16 tail = static_cast<__mmask16>((1u << (n - j)) - 1u);
    if (j < n) mx = _mm512_mask_max_ps(mx, tail, mx, _mm512_maskz_loadu_ps(tail, s + j));
    const __m512 m = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
    __m512 sum = _mm512_setzero_ps();
    for (j = 0; j + 16 <= n; j += 16) {
        const __m512 e = exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(s + j), m));
        _mm512_storeu_ps(s + j, e);
        sum = _mm512_add_ps(sum, e);
    }
    if (j < n) {
        const __m512 e = _mm512_maskz_mov_ps(tail, exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(s + j), m)));
        _mm512_storeu_ps(s + j, e);
        sum = _mm512_add_ps(sum, e);
    }
    return static_cast<float>(1.0 / static_cast<double>(_mm512_reduce_add_ps(sum)));
}

// ff_in and SwiGLU in one pass: y [rows, F] bf16 = value silu(gate) with [value | gate] = x W^T + b (W [2F, in],
// "panel64"). A job is a group of 64 value outputs and its gate group (g and F / 64 + g) for a block of rows, run a
// tile of 6 rows at a time over all the inputs by cpu_text's AVX-512 BF16 tiles (W's two groups stay in the core's
// L2), then the tile's SwiGLU into y: the bits of cpu_text's gemm and swiglu_avx512, without the [rows, 2F] fp32.
inline void ff_in_swiglu(Pool& pool, size_t rows, const uint16_t* x, size_t ldx, const Linear& L, uint16_t* y,
                         size_t ldy) {
    const size_t F = L.out / 2, groups = F / GROUP, pairs = L.in / 2, wstep = GROUP * 2;
    const size_t tiles = (rows + MR_AVX512 - 1) / MR_AVX512;
    const size_t blocks = std::min(tiles, std::max<size_t>(1, (4 * pool.size() + groups - 1) / groups));
    const size_t block_rows = (tiles + blocks - 1) / blocks * MR_AVX512;
    pool.run(groups * blocks, [&](size_t job) {
        const size_t g = job / blocks, r0 = job % blocks * block_rows, r1 = std::min(rows, r0 + block_rows);
        const uint16_t* wv = L.w + g * GROUP * L.in;
        const uint16_t* wg = L.w + (groups + g) * GROUP * L.in;
        alignas(64) float v[MR_AVX512 * GROUP], gt[MR_AVX512 * GROUP];
        for (size_t r = r0; r < r1; r += MR_AVX512) {
            const size_t m = std::min(MR_AVX512, r1 - r);
            const Tile tile = avx512bf16_tile(m, GROUP / 16);
            tile(x + r * ldx, ldx, wv, wstep, pairs, v, GROUP, nullptr, L.b ? L.b + g * GROUP : nullptr, nullptr);
            tile(x + r * ldx, ldx, wg, wstep, pairs, gt, GROUP, nullptr, L.b ? L.b + F + g * GROUP : nullptr, nullptr);
            for (size_t i = 0; i < m; ++i) swiglu_avx512(v + i * GROUP, gt + i * GROUP, y + (r + i) * ldy + g * GROUP, GROUP);
        }
    });
}

// One head of 64 of a tile's n tokens: q and k RMSNorm (no weight) and RoPE (cs / sn: [turned][16], the first
// `turned` tokens; the rest stay as they are), then o = softmax(q k^T scale) v, bf16 into y (rows ldy apart); q, k
// and v rows ld apart. The queries, the keys transposed (zero past n) and the values go to the thread's buffers first
// (q and k normed and turned on the way), so that the head's 6-query tiles (scores against all keys, softmax in L1,
// values) read them from its L2.
H3_VAE_AVX512 inline void head_avx512(const float* q, const float* k, const float* v, size_t ld, size_t n,
                                      size_t turned, const float* cs, const float* sn, float eps, float scale,
                                      uint16_t* y, size_t ldy) {
    const size_t n16 = (n + 15) / 16 * 16;
    thread_local avector<float> qq, kt, vv, s;
    if (qq.size() < 64 * n) qq.resize(64 * n);
    if (kt.size() < 64 * n16) kt.resize(64 * n16);
    if (vv.size() < 64 * n) vv.resize(64 * n);
    if (s.size() < 6 * n16) s.resize(6 * n16);
    for (size_t d = 0; d < 64; ++d) std::fill(kt.data() + d * n16 + n, kt.data() + (d + 1) * n16, 0.f);
    alignas(64) float kj[64];
    for (size_t j = 0; j < n; ++j) {
        const float* c = j < turned ? cs + j * 16 : nullptr;
        const float* t = j < turned ? sn + j * 16 : nullptr;
        std::memcpy(qq.data() + j * 64, q + j * ld, 64 * sizeof(float));
        qk_heads_avx512(qq.data() + j * 64, 1, eps, c, t);
        std::memcpy(kj, k + j * ld, 64 * sizeof(float));
        qk_heads_avx512(kj, 1, eps, c, t);
        for (size_t d = 0; d < 64; ++d) kt[d * n16 + j] = kj[d];
        std::memcpy(vv.data() + j * 64, v + j * ld, 64 * sizeof(float));
    }
    float inv[6];
    for (size_t r0 = 0; r0 < n; r0 += 6) {
        const size_t rows = std::min<size_t>(6, n - r0);
        for (size_t j = 0; j < n16; j += 64)
            score_tile(rows, std::min<size_t>(4, (n16 - j) / 16))(qq.data() + r0 * 64, 64, kt.data() + j, n16, 64,
                                                                  s.data() + j, n16, scale);
        for (size_t r = 0; r < rows; ++r) inv[r] = softmax_avx512(s.data() + r * n16, n);
        value_tile(rows)(s.data(), n16, vv.data(), 64, n, inv, y + r0 * ldy, ldy);
    }
}
#endif

// One side of the pipeline's tiling (_split_tiles), in pixels: tile i covers [start[i], start[i] + size[i]) and
// overlaps tile i + 1 by overlap[i]; the image keeps its rows (or columns) up to the next tile's overlap.
struct Axis {
    std::vector<size_t> start, size, overlap;
    size_t count() const { return start.size(); }
    size_t kept(size_t i) const { return size[i] - (i + 1 < start.size() ? overlap[i] : 0); }
};

// Tiles of `tile` pixels over `length` (one of the whole length if that is not longer): the fewest whose overlaps are
// all at least min_overlap, the slack then added to the overlaps round-robin in steps of `step`.
inline Axis split(size_t length, size_t tile, size_t min_overlap, size_t step) {
    Axis a;
    if (tile >= length) {
        a.start = {0};
        a.size = {length};
        return a;
    }
    size_t n = (length + tile - 1) / tile;
    while (tile * n < min_overlap * (n - 1) + length) ++n;
    a.overlap.assign(n - 1, min_overlap);
    const size_t slack = tile * n - min_overlap * (n - 1) - length;
    for (size_t i = 0; i < slack / step; ++i) a.overlap[i % (n - 1)] += step;
    a.start.push_back(0);
    for (size_t i = 0; i + 1 < n; ++i) a.start.push_back(a.start.back() + tile - a.overlap[i]);
    a.size.assign(n, tile);
    return a;
}

// PIL's resampling filter (Resample.c): LANCZOS, a sinc windowed by a sinc 3 wide.
inline double sinc(double x) {
    if (x == 0.0) return 1.0;
    x = x * 3.14159265358979323846;
    return std::sin(x) / x;
}

inline double lanczos(double x) { return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3) : 0.0; }

// PIL's coefficients of one resampled axis (precompute_coeffs, then normalize_coeffs_8bpc): output i reads inputs
// [first[i], first[i] + count[i]) with weights k[i * ksize + j], fixed point of 22 fractional bits.
struct Coeffs {
    size_t ksize = 0;
    std::vector<int> first, count;
    std::vector<int32_t> k;
};

constexpr int PRECISION_BITS = 32 - 8 - 2;

inline Coeffs lanczos_coeffs(size_t in_size, size_t out_size) {
    Coeffs c;
    const double scale = static_cast<double>(static_cast<float>(in_size) - 0.f) / static_cast<double>(out_size);
    const double filterscale = std::max(scale, 1.0), support = 3.0 * filterscale;
    c.ksize = static_cast<size_t>(std::ceil(support)) * 2 + 1;
    c.first.resize(out_size);
    c.count.resize(out_size);
    c.k.assign(out_size * c.ksize, 0);
    std::vector<double> w(c.ksize);
    for (size_t xx = 0; xx < out_size; ++xx) {
        const double center = 0.0 + (static_cast<double>(xx) + 0.5) * scale, ss = 1.0 / filterscale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > static_cast<int>(in_size)) xmax = static_cast<int>(in_size);
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            w[x] = lanczos((x + xmin - center + 0.5) * ss);
            ww += w[x];
        }
        for (int x = 0; x < xmax; ++x) {
            const double v = ww != 0.0 ? w[x] / ww : w[x];
            c.k[xx * c.ksize + x] = v < 0 ? static_cast<int32_t>(-0.5 + v * (1 << PRECISION_BITS))
                                          : static_cast<int32_t>(0.5 + v * (1 << PRECISION_BITS));
        }
        c.first[xx] = xmin;
        c.count[xx] = xmax;
    }
    return c;
}

inline uint8_t clip8(int32_t v) {
    const int32_t s = v >> PRECISION_BITS;
    return static_cast<uint8_t>(s < 0 ? 0 : s > 255 ? 255 : s);
}

}  // namespace vae_ops

// PIL's Image.resize((out_w, out_h), Image.LANCZOS) of an RGB8 image [h, w, 3], as the pipeline resizes the decoded
// canvas to the requested size (VaeImageProcessor.resize): the same fixed-point coefficients and the same two passes
// through an 8-bit image, in Pillow's order (ImagingResampleInner: the columns first, unless the height shrinks by
// more than twice what the width does), so the same bytes. On `threads` threads (0: the machine's).
inline std::vector<uint8_t> resize_lanczos(const uint8_t* rgb, size_t w, size_t h, size_t out_w, size_t out_h,
                                           size_t threads = 0) {
    using namespace vae_ops;
    if (w == 0 || h == 0 || out_w == 0 || out_h == 0) throw std::runtime_error("h3: resize of an empty image");
    if (w == out_w && h == out_h) return std::vector<uint8_t>(rgb, rgb + w * h * 3);
    Pool pool(threads ? threads : std::max(1u, std::thread::hardware_concurrency()));
    const Coeffs ch = lanczos_coeffs(w, out_w), cv = lanczos_coeffs(h, out_h);
    // The columns' pass of rows [y0, y1) of src (width sw) into dst, out_w wide
    const auto columns = [&](const uint8_t* src, size_t sw, size_t y0, size_t y1, uint8_t* dst) {
        pool.run(y1 - y0, [&](size_t y) {
            const uint8_t* in = src + (y0 + y) * sw * 3;
            uint8_t* out = dst + y * out_w * 3;
            for (size_t xx = 0; xx < out_w; ++xx) {
                const int32_t* k = ch.k.data() + xx * ch.ksize;
                const uint8_t* p = in + static_cast<size_t>(ch.first[xx]) * 3;
                int32_t s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
                for (int x = 0; x < ch.count[xx]; ++x) {
                    s0 += p[3 * x] * k[x];
                    s1 += p[3 * x + 1] * k[x];
                    s2 += p[3 * x + 2] * k[x];
                }
                out[3 * xx] = clip8(s0);
                out[3 * xx + 1] = clip8(s1);
                out[3 * xx + 2] = clip8(s2);
            }
        });
    };
    // The rows' pass of src (width sw, its row 0 the input's row base) into dst, out_h rows
    const auto rows = [&](const uint8_t* src, size_t sw, size_t base, uint8_t* dst) {
        pool.run(out_h, [&](size_t yy) {
            const int32_t* k = cv.k.data() + yy * cv.ksize;
            const uint8_t* p = src + (static_cast<size_t>(cv.first[yy]) - base) * sw * 3;
            uint8_t* o = dst + yy * sw * 3;
            for (size_t xx = 0; xx < sw * 3; ++xx) {
                int32_t s = 1 << (PRECISION_BITS - 1);
                for (int y = 0; y < cv.count[yy]; ++y) s += p[static_cast<size_t>(y) * sw * 3 + xx] * k[y];
                o[xx] = clip8(s);
            }
        });
    };
    std::vector<uint8_t> mid, out(out_w * out_h * 3);
    const ptrdiff_t dh = static_cast<ptrdiff_t>(h) - static_cast<ptrdiff_t>(out_h);
    const ptrdiff_t dw = static_cast<ptrdiff_t>(w) - static_cast<ptrdiff_t>(out_w);
    if (out_w == w) {
        rows(rgb, w, 0, out.data());
    } else if (out_h == h) {
        columns(rgb, w, 0, h, out.data());
    } else if (!(dh > 0 && dh > dw * 2)) {
        // Columns of only the rows the rows' pass reads, then rows
        const size_t y0 = static_cast<size_t>(cv.first[0]), y1 = static_cast<size_t>(cv.first[out_h - 1] + cv.count[out_h - 1]);
        mid.resize((y1 - y0) * out_w * 3);
        columns(rgb, w, y0, y1, mid.data());
        rows(mid.data(), out_w, y0, out.data());
    } else {
        // Rows (of the input's width), then columns
        mid.resize(w * out_h * 3);
        rows(rgb, w, 0, mid.data());
        columns(mid.data(), w, 0, out_h, out.data());
    }
    return out;
}

class Decoder {
public:
    // Reads entry["file"] through entry (bundle.json's "vae_image" entry): the weights, 0.81 GB, in one read.
    Decoder(const ModelFiles& files, const nlohmann::json& entry);

    // The image for the DiT's latents in its own layout: tokens [latent_h / 2 latent_w / 2 rows, row stride ld >= 96]
    // float32, rows over the token grid row-major, a token's values c * 4 + dy * 2 + dx (channel c of the 24, latent
    // (2 row + dy, 2 column + dx)), as the DiT leaves them: normalized, before z std + mean. Returns RGB8 [16 latent_h,
    // 16 latent_w, 3] row-major, the pipeline's image before its resize to the requested size (resize_lanczos).
    std::vector<uint8_t> decode(const float* tokens, size_t latent_h, size_t latent_w, size_t ld = 96) const;

    // The same for latents [24, latent_h, latent_w] float32 (the DiT's rows unpatchified, still normalized).
    std::vector<uint8_t> decode_planar(const float* latents, size_t latent_h, size_t latent_w) const;

    // For tests: the image before the uint8 truncation, [16 latent_h, 16 latent_w, 3] float32 clamped to [0, 1] (the
    // tokens as decode's). With stage_ms, the milliseconds of 11 stages: proj_in (with the setup), then over the blocks
    // the qkv GEMM, q / k norm and RoPE, attention, the out GEMM, the ff_in GEMM, SwiGLU, the ff_out GEMM and the
    // RMSNorms, then LayerNorm and proj_out, the stitch (with the AVX-512 rows the q / k norm is in the attention's
    // time and the SwiGLU in ff_in's).
    std::vector<float> decode_float(const float* tokens, size_t latent_h, size_t latent_w, size_t ld = 96,
                                    std::vector<double>* stage_ms = nullptr) const;

    size_t latent_channels() const { return latent_; }
    size_t scale() const { return scale_; }
    size_t dit_patch() const { return dit_patch_; }

    // Threads of a decode (default: the machine's), the GEMM's instruction set (default: the best the CPU has) and
    // the tiles a chunk runs at once (default 8; 7 MB of activations a tile, 12 MB without AVX-512 BF16).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(cpu_text::Isa isa);
    void set_chunk(size_t tiles) { chunk_ = std::max<size_t>(1, tiles); }
    cpu_text::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }
    size_t chunk() const { return chunk_; }

    // The tiles of an image of latent_h x latent_w latents, and the bytes a decode of it allocates besides the image
    // (a chunk's activations, the decoded tiles it keeps at most): for tests.
    size_t tiles(size_t latent_h, size_t latent_w) const;
    size_t work_bytes(size_t latent_h, size_t latent_w) const;

private:
    struct Block {
        cpu_text::Linear qkv, out, ff_in, ff_out;
    };
    // Where a latent's 24 values are: the DiT's rows (tokens) or planar
    struct Source {
        const float* p;
        size_t ld, lh, lw;
        bool tokens;
        float at(size_t c, size_t y, size_t x) const {
            return tokens ? p[((y / 2) * (lw / 2) + x / 2) * ld + c * 4 + (y % 2) * 2 + x % 2] : p[(c * lh + y) * lw + x];
        }
    };

    void run(const Source& src, uint8_t* u8, float* f32, std::vector<double>* stage_ms) const;
    size_t rows_max(size_t latent_h, size_t latent_w) const;
    // The AVX-512 rows and attention (heads of 64, RoPE on 32 dims) where the GEMM is AVX-512 BF16
    bool fast() const {
        return CPU_TEXT_X86 && isa_ == cpu_text::Isa::avx512bf16 && head_dim_ == 64 && rope_ == 32 && dim_ % 16 == 0 &&
               ffn_ % 64 == 0;
    }

    size_t latent_ = 0, out_ = 0, scale_ = 0, dim_ = 0, layers_ = 0, heads_ = 0, head_dim_ = 0, ffn_ = 0,
           registers_ = 0, rope_ = 0, dit_patch_ = 0, tile_ = 0, min_overlap_ = 0;
    double theta_ = 100.0;
    float eps_ = 1e-5f;
    size_t threads_ = 1, chunk_ = 8;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
    cpu_text::WeightBlock weights_;                                           // the file, which the pointers point into
    const float *proj_in_w_ = nullptr, *proj_in_b_ = nullptr, *registers_w_ = nullptr;
    std::vector<Block> blocks_;
    cpu_text::Linear out_hi_, out_hi_add_, out_lo_;                           // proj_out: bias with the first only
};

inline Decoder::Decoder(const ModelFiles& files, const nlohmann::json& e) {
    // Sizes
    latent_ = e.at("latent_channels").get<size_t>();
    out_ = e.at("out_channels").get<size_t>();
    scale_ = e.at("scale").get<size_t>();
    dim_ = e.at("dim").get<size_t>();
    layers_ = e.at("layers").get<size_t>();
    heads_ = e.at("heads").get<size_t>();
    head_dim_ = e.at("head_dim").get<size_t>();
    ffn_ = e.at("ffn").get<size_t>();
    registers_ = e.at("registers").get<size_t>();
    rope_ = e.at("rope_dims").get<size_t>();
    theta_ = e.at("rope_theta").get<double>();
    eps_ = e.at("eps").get<float>();
    dit_patch_ = e.at("dit_patch").get<size_t>();
    tile_ = e.at("tile").get<size_t>();
    min_overlap_ = e.at("min_overlap").get<size_t>();
    const bool known = e.value("kind", std::string()) == "h3_vit" && latent_ > 0 && latent_ <= 64 && out_ == 3 && scale_ > 0 &&
                       heads_ * head_dim_ == dim_ && dim_ % 64 == 0 && ffn_ % 64 == 0 && rope_ % 4 == 0 &&
                       rope_ <= head_dim_ && dit_patch_ == 2 && tile_ % scale_ == 0 && min_overlap_ % scale_ == 0 &&
                       min_overlap_ < tile_ && (out_ * scale_ * scale_) % 64 == 0;
    if (!known) throw std::runtime_error("h3: unknown vae_image entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = cpu_text::best_isa();

    // Weights: the whole file in one read; tensors checked against their stored shape, type and layout
    cpu_text::FileWeights w(files.path(e.at("file").get<std::string>()), e.at("tensors"), "h3: vae weight ",
                            std::min<size_t>(8, threads_));
    const auto tensor = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return w.tensor(name, shape, layout, std::strcmp(layout, "panel64") == 0);
    };
    const auto f32 = [&](const std::string& name, const std::vector<size_t>& shape) {
        return static_cast<const float*>(tensor(name, shape, "plain"));
    };
    const auto linear = [&](const std::string& name, size_t out, size_t in, const float* bias) {
        cpu_text::Linear L;
        L.w = static_cast<const uint16_t*>(tensor(name, {out, in}, "panel64"));
        L.b = bias;
        L.out = out;
        L.in = in;
        return L;
    };
    const size_t D = dim_, F = ffn_, P = out_ * scale_ * scale_;
    proj_in_w_ = f32("proj_in.weight", {D, latent_});
    proj_in_b_ = f32("proj_in.bias", {D});
    registers_w_ = f32("register_tokens", {registers_, D});
    for (size_t i = 0; i < layers_; ++i) {
        const std::string p = "blocks." + std::to_string(i) + ".";
        Block B;
        B.qkv = linear(p + "qkv.weight", 3 * D, D, f32(p + "qkv.bias", {3 * D}));
        B.out = linear(p + "out.weight", D, D, f32(p + "out.bias", {D}));
        B.ff_in = linear(p + "ff_in.weight", 2 * F, D, f32(p + "ff_in.bias", {2 * F}));
        B.ff_out = linear(p + "ff_out.weight", D, F, f32(p + "ff_out.bias", {D}));
        blocks_.push_back(B);
    }
    out_hi_ = linear("proj_out.weight", P, D, f32("proj_out.bias", {P}));
    out_hi_add_ = out_hi_;
    out_hi_add_.b = nullptr;
    out_lo_ = linear("proj_out.weight_lo", P, D, nullptr);
    weights_ = w.release();
}

inline void Decoder::set_isa(cpu_text::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(cpu_text::best_isa()))
        throw std::runtime_error(std::string("h3: this CPU has no ") + cpu_text::isa_name(isa));
    isa_ = isa;
}

inline size_t Decoder::tiles(size_t latent_h, size_t latent_w) const {
    return vae_ops::split(latent_h * scale_, tile_, min_overlap_, scale_).count() *
           vae_ops::split(latent_w * scale_, tile_, min_overlap_, scale_).count();
}

// The rows of a chunk at most: its tiles' tokens.
inline size_t Decoder::rows_max(size_t latent_h, size_t latent_w) const {
    const size_t th = std::min(latent_h, tile_ / scale_), tw = std::min(latent_w, tile_ / scale_);
    return std::min(chunk_, tiles(latent_h, latent_w)) * (th * tw + registers_ + 1);
}

inline size_t Decoder::work_bytes(size_t latent_h, size_t latent_w) const {
    // A chunk's rows (see run), the decoded tiles kept at most (two tile rows and a chunk)
    const size_t M = rows_max(latent_h, latent_w), D = dim_, F = ffn_, P = out_ * scale_ * scale_;
    const size_t ldx = std::max(D, F) + 32, ldn = D + 32;
    const size_t wide = fast() ? std::max(3 * D, P) : std::max({2 * F, 4 * D, P});
    const vae_ops::Axis ax = vae_ops::split(latent_w * scale_, tile_, min_overlap_, scale_);
    const size_t th = std::min(latent_h * scale_, tile_), tw = std::min(latent_w * scale_, tile_);
    const size_t kept = std::min(tiles(latent_h, latent_w), 2 * ax.count() + chunk_);
    return M * (D * 4 + ldn * 2 + ldx * 2 + wide * 4) + kept * th * tw * out_ * 4;
}

inline std::vector<uint8_t> Decoder::decode(const float* tokens, size_t latent_h, size_t latent_w, size_t ld) const {
    if (latent_h == 0 || latent_w == 0 || latent_h % dit_patch_ || latent_w % dit_patch_ ||
        ld < latent_ * dit_patch_ * dit_patch_)
        throw std::runtime_error("h3: the latents are not whole tokens of 96 values");
    std::vector<uint8_t> image(latent_h * scale_ * latent_w * scale_ * out_);
    run({tokens, ld, latent_h, latent_w, true}, image.data(), nullptr, nullptr);
    return image;
}

inline std::vector<uint8_t> Decoder::decode_planar(const float* latents, size_t latent_h, size_t latent_w) const {
    if (latent_h == 0 || latent_w == 0) throw std::runtime_error("h3: no latents");
    std::vector<uint8_t> image(latent_h * scale_ * latent_w * scale_ * out_);
    run({latents, 0, latent_h, latent_w, false}, image.data(), nullptr, nullptr);
    return image;
}

inline std::vector<float> Decoder::decode_float(const float* tokens, size_t latent_h, size_t latent_w, size_t ld,
                                                std::vector<double>* stage_ms) const {
    if (latent_h == 0 || latent_w == 0 || latent_h % dit_patch_ || latent_w % dit_patch_ ||
        ld < latent_ * dit_patch_ * dit_patch_)
        throw std::runtime_error("h3: the latents are not whole tokens of 96 values");
    std::vector<float> image(latent_h * scale_ * latent_w * scale_ * out_);
    run({tokens, ld, latent_h, latent_w, true}, nullptr, image.data(), stage_ms);
    return image;
}

inline void Decoder::run(const Source& src, uint8_t* u8, float* f32, std::vector<double>* stage_ms) const {
    using namespace vae_ops;
    const size_t S = scale_, D = dim_, F = ffn_, H = heads_, hd = head_dim_, R = registers_, P = out_ * S * S;
    const size_t W = src.lw * S, half = rope_ / 2, nf = rope_ / 4;
    const Axis ay = split(src.lh * S, tile_, min_overlap_, S), ax = split(src.lw * S, tile_, min_overlap_, S);
    const size_t ny = ay.count(), nx = ax.count(), n_tiles = ny * nx;

    // The stages' times (decode_float's stage_ms)
    // (ATTN_OUT: windows.h defines OUT as an empty macro)
    enum Stage : size_t { EMBED, QKV, QK, ATTN, ATTN_OUT, FF_IN, SWIGLU, FF_OUT, NORMS, PROJ_OUT, STITCH, STAGES };
    if (stage_ms) stage_ms->assign(STAGES, 0.0);
    auto clock = std::chrono::steady_clock::now();
    const auto mark = [&](Stage stage) {
        if (!stage_ms) return;
        const auto now = std::chrono::steady_clock::now();
        (*stage_ms)[stage] += std::chrono::duration<double, std::milli>(now - clock).count();
        clock = now;
    };

    Pool pool(threads_);

    // RoPE of a tile shape (h, w latents), as the module computes it in fp32: inv_freq = 1 / theta^(j / nf), pos = 2
    // (k + 1/2) / n - 1, angle = (2 pi pos) inv_freq; [h w][2 nf] (rows' nf, then columns')
    std::vector<float> inv(nf);
    for (size_t j = 0; j < nf; ++j) {
        const float t = static_cast<float>(j) * (4.f / static_cast<float>(rope_));       // arange(0, 1, 4 / rope_dims)
        inv[j] = 1.f / static_cast<float>(std::pow(theta_, static_cast<double>(t)));
    }
    std::map<std::pair<size_t, size_t>, std::pair<std::vector<float>, std::vector<float>>> ropes;
    const auto rope_of = [&](size_t h, size_t w) -> const std::pair<std::vector<float>, std::vector<float>>& {
        auto& t = ropes[{h, w}];
        if (!t.first.empty()) return t;
        t.first.resize(h * w * half);
        t.second.resize(h * w * half);
        const float two_pi = static_cast<float>(2.0 * 3.14159265358979323846);
        for (size_t r = 0; r < h; ++r)
            for (size_t c = 0; c < w; ++c)
                for (size_t a = 0; a < 2; ++a) {
                    const size_t k = a == 0 ? r : c, n = a == 0 ? h : w;
                    const float pos = 2.f * ((static_cast<float>(k) + 0.5f) / static_cast<float>(n)) - 1.f;
                    for (size_t j = 0; j < nf; ++j) {
                        const float ang = two_pi * pos * inv[j];
                        t.first[(r * w + c) * half + a * nf + j] = static_cast<float>(std::cos(static_cast<double>(ang)));
                        t.second[(r * w + c) * half + a * nf + j] = static_cast<float>(std::sin(static_cast<double>(ang)));
                    }
                }
        return t;
    };

    // The AVX-512 rows and attention where the GEMM is AVX-512 BF16, else cpu_text's
    const bool fast = this->fast();

    // A chunk's buffers: x [M, D] fp32 (the residual stream); bf16 GEMM inputs xn [M, ldn] (the RMSNorms' rows) and xb
    // [M, ldx] (the attention's output, then the SwiGLU's); wide fp32: qkv [M, 3D] (and cpu_text's attention output
    // [M, D] and ff_in's [M, 2F] where the rows are not fast), then proj_out's [patches, P]
    const size_t M = rows_max(src.lh, src.lw), ldx = std::max(D, F) + 32, ldn = D + 32, ldo = D + 32;
    const size_t wide_w = fast ? std::max(3 * D, P) : std::max({2 * F, 4 * D, P});
    avector<float> x(M * D), wide(M * wide_w);
    avector<uint16_t> xn(M * ldn), xb(M * ldx);
    float* qkv = wide.data();
    float* att = wide.data() + M * 3 * D;
    const float att_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    constexpr size_t ROWS = 4;                                                // rows a job of the row passes

    // The decoded tiles, [size_y, size_x, 3] each, kept until the tile row below them is stitched
    std::vector<std::vector<float>> done(n_tiles);
    size_t next_row = 0;                                                      // the next tile row to stitch

    // Stitch tile row i into the image (its rows [start, start + kept)): each pixel from the tile whose kept part
    // holds it, blended over the first overlap rows with the upper tile (as decoded) and then over the first overlap
    // columns with the left tile (as decoded), in the pipeline's fp32 operations; clamped, then uint8 or float
    const auto stitch = [&](size_t i) {
        const size_t ev = i > 0 ? std::min({ay.size[i - 1], ay.size[i], ay.overlap[i - 1]}) : 0;
        pool.run(ay.kept(i), [&](size_t ly) {
            const size_t Y = ay.start[i] + ly;
            const bool vb = ly < ev;
            const float pv = vb ? static_cast<float>(ly) / static_cast<float>(ev) : 0.f, wav = 1.f - pv, wbv = pv;
            for (size_t j = 0; j < nx; ++j) {
                const size_t tw = ax.size[j], eh = j > 0 ? std::min({ax.size[j - 1], tw, ax.overlap[j - 1]}) : 0;
                const float* t = done[i * nx + j].data() + ly * tw * 3;
                const float* up = vb ? done[(i - 1) * nx + j].data() + (ay.size[i - 1] - ev + ly) * tw * 3 : nullptr;
                const float* left = eh ? done[i * nx + j - 1].data() + (ly * ax.size[j - 1] + ax.size[j - 1] - eh) * 3 : nullptr;
                const size_t kept = ax.kept(j);
                for (size_t lx = 0; lx < kept; ++lx) {
                    const bool hb = lx < eh;
                    const float ph = hb ? static_cast<float>(lx) / static_cast<float>(eh) : 0.f, wah = 1.f - ph, wbh = ph;
                    const size_t at = (Y * W + ax.start[j] + lx) * 3;
                    for (size_t c = 0; c < 3; ++c) {
                        float v = t[lx * 3 + c];
                        if (vb) v = up[lx * 3 + c] * wav + v * wbv;
                        if (hb) v = left[lx * 3 + c] * wah + v * wbh;
                        v = std::min(1.f, std::max(0.f, v));
                        if (u8) u8[at + c] = static_cast<uint8_t>(v * 255.f);
                        if (f32) f32[at + c] = v;
                    }
                }
            }
        });
    };

    // The tiles in raster order, in chunks of at most chunk_ as even as they go (121 tiles in 16 of 7 and 8)
    const size_t chunks = (n_tiles + chunk_ - 1) / chunk_;
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        const size_t t0 = chunk * n_tiles / chunks, t1 = (chunk + 1) * n_tiles / chunks;
        // The chunk's tiles: latent window, rows of x
        struct Tile {
            size_t y0, x0, h, w, row, n, patch;                               // patch: its first row of proj_out
        };
        std::vector<Tile> tl;
        size_t rows = 0, patches = 0;
        for (size_t t = t0; t < t1; ++t) {
            const size_t i = t / nx, j = t % nx;
            Tile T{ay.start[i] / S, ax.start[j] / S, ay.size[i] / S, ax.size[j] / S, rows, 0, patches};
            T.n = T.h * T.w + R + 1;
            rows += T.n;
            patches += T.h * T.w;
            tl.push_back(T);
        }
        std::vector<std::pair<size_t, size_t>> row_tile(rows);                // row -> (tile, index in it)
        for (size_t k = 0; k < tl.size(); ++k)
            for (size_t r = 0; r < tl[k].n; ++r) row_tile[tl[k].row + r] = {k, r};
        std::vector<const std::pair<std::vector<float>, std::vector<float>>*> rope(tl.size());
        for (size_t k = 0; k < tl.size(); ++k) rope[k] = &rope_of(tl[k].h, tl[k].w);

        // proj_in (fp32) of each latent, the registers, the zero token
        pool.run(rows, [&](size_t row) {
            const auto [k, r] = row_tile[row];
            const Tile& T = tl[k];
            float* o = x.data() + row * D;
            const size_t hw = T.h * T.w;
            if (r < hw) {
                float z[64];
                const size_t C = latent_;
                for (size_t c = 0; c < C; ++c) z[c] = src.at(c, T.y0 + r / T.w, T.x0 + r % T.w);
                for (size_t o_ = 0; o_ < D; ++o_) {
                    const float* w = proj_in_w_ + o_ * C;
                    float s = 0.f;
                    for (size_t c = 0; c < C; ++c) s += w[c] * z[c];
                    o[o_] = s + proj_in_b_[o_];
                }
            } else if (r < hw + R) {
                std::memcpy(o, registers_w_ + (r - hw) * D, D * sizeof(float));
            } else {
                std::fill(o, o + D, 0.f);
            }
        });
        mark(EMBED);

        // RMSNorm (its weight is in the next Linear) of the rows into xn
        const auto norm = [&] {
            pool.run((rows + ROWS - 1) / ROWS, [&](size_t job) {
                for (size_t row = job * ROWS; row < std::min(rows, job * ROWS + ROWS); ++row) {
#if CPU_TEXT_X86
                    if (fast) {
                        rms_bf16_avx512(x.data() + row * D, D, eps_, xn.data() + row * ldn);
                        continue;
                    }
#endif
                    const float* v = x.data() + row * D;
                    bf16_row(isa_, v, nullptr, rms_scale(v, D, eps_), xn.data() + row * ldn, D);
                }
            });
        };

        for (const Block& B : blocks_) {
            // Attention: qkv, q / k RMSNorm per head and RoPE, attention per tile, out (x +=)
            norm();
            mark(NORMS);
            gemm(pool, isa_, rows, {{xn.data(), ldn, &B.qkv, qkv, 3 * D, false}});
            mark(QKV);
            if (fast) {
#if CPU_TEXT_X86
                // A job per tile and head (q / k norm and RoPE in it), its output bf16 into xb
                pool.run(tl.size() * H, [&](size_t job) {
                    const size_t k = job / H, h = job % H;
                    const Tile& T = tl[k];
                    const float* q = qkv + T.row * 3 * D + h * hd;
                    head_avx512(q, q + D, q + 2 * D, 3 * D, T.n, T.h * T.w, rope[k]->first.data(), rope[k]->second.data(),
                                eps_, att_scale, xb.data() + T.row * ldx + h * hd, ldx);
                });
#endif
            } else {
                // q / k RMSNorm per head and RoPE, attention per tile, its output bf16 into xb
                pool.run(rows, [&](size_t row) {
                    const auto [k, r] = row_tile[row];
                    const bool turn = r < tl[k].h * tl[k].w;
                    const float* cs = turn ? rope[k]->first.data() + r * half : nullptr;
                    const float* sn = turn ? rope[k]->second.data() + r * half : nullptr;
                    for (size_t h = 0; h < 2 * H; ++h) {                      // q heads, then k heads
                        float* v = qkv + row * 3 * D + h * hd;
                        const float s = rms_scale(v, hd, eps_);
                        for (size_t d = 0; d < hd; ++d) v[d] *= s;
                        if (turn) rotate(v, half, 0, half, cs, sn);
                    }
                });
                mark(QK);
                for (const Tile& T : tl) {
                    const float* q = qkv + T.row * 3 * D;
                    attention(pool, q, 3 * D, q + D, 3 * D, q + 2 * D, 3 * D, att + T.row * D, D, T.n, H, H, hd, att_scale,
                              false);
                }
                pool.run(rows, [&](size_t row) { bf16_row(isa_, att + row * D, nullptr, 1.f, xb.data() + row * ldx, D); });
            }
            mark(ATTN);
            gemm(pool, isa_, rows, {{xb.data(), ldx, &B.out, x.data(), D, true}});
            mark(ATTN_OUT);
            // SwiGLU: ff_in, value silu(gate), ff_out (x +=)
            norm();
            mark(NORMS);
            if (fast) {
#if CPU_TEXT_X86
                ff_in_swiglu(pool, rows, xn.data(), ldn, B.ff_in, xb.data(), ldx);
#endif
                mark(FF_IN);
            } else {
                gemm(pool, isa_, rows, {{xn.data(), ldn, &B.ff_in, wide.data(), 2 * F, false}});
                mark(FF_IN);
                pool.run((rows + ROWS - 1) / ROWS, [&](size_t job) {
                    for (size_t row = job * ROWS; row < std::min(rows, job * ROWS + ROWS); ++row) {
                        float* value = wide.data() + row * 2 * F;
                        sigmoid_row(isa_, value + F, F, true);
                        bf16_row(isa_, value, value + F, 1.f, xb.data() + row * ldx, F);
                    }
                });
                mark(SWIGLU);
            }
            gemm(pool, isa_, rows, {{xb.data(), ldx, &B.ff_out, x.data(), D, true}});
            mark(FF_OUT);
        }

        // LayerNorm of the latents' rows (its affine is in proj_out) as hi + lo bf16, proj_out in three GEMMs
        uint16_t* hi = xb.data();
        uint16_t* lo = xb.data() + patches * ldo;
        pool.run(patches, [&](size_t p) {
            size_t k = 0;
            while (k + 1 < tl.size() && tl[k + 1].patch <= p) ++k;
            const float* v = x.data() + (tl[k].row + p - tl[k].patch) * D;
            double sum = 0.0;
            for (size_t d = 0; d < D; ++d) sum += v[d];
            const double mean = sum / static_cast<double>(D);
            double sq = 0.0;
            for (size_t d = 0; d < D; ++d) sq += (v[d] - mean) * (v[d] - mean);
            const float m = static_cast<float>(mean);
            const float rstd = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps_)));
            for (size_t d = 0; d < D; ++d) {
                const float y = (v[d] - m) * rstd;
                const uint16_t b = to_bf16(y);
                hi[p * ldo + d] = b;
                lo[p * ldo + d] = to_bf16(y - bf16_to_f32(b));
            }
        });
        float* pix = wide.data();
        gemm(pool, isa_, patches, {{hi, ldo, &out_hi_, pix, P, false}});
        gemm(pool, isa_, patches, {{lo, ldo, &out_hi_add_, pix, P, true}});
        gemm(pool, isa_, patches, {{hi, ldo, &out_lo_, pix, P, true}});

        // Each latent's 3 x 16 x 16 values into its tile's pixels [size_y, size_x, 3]
        for (size_t k = 0; k < tl.size(); ++k) done[t0 + k].resize(tl[k].h * S * tl[k].w * S * 3);
        pool.run(patches, [&](size_t p) {
            size_t k = 0;
            while (k + 1 < tl.size() && tl[k + 1].patch <= p) ++k;
            const Tile& T = tl[k];
            const size_t r = (p - T.patch) / T.w, c = (p - T.patch) % T.w, tw = T.w * S;
            float* dst = done[t0 + k].data();
            const float* v = pix + p * P;
            for (size_t ch = 0; ch < 3; ++ch)
                for (size_t py = 0; py < S; ++py)
                    for (size_t px = 0; px < S; ++px) dst[((r * S + py) * tw + c * S + px) * 3 + ch] = v[(ch * S + py) * S + px];
        });
        mark(PROJ_OUT);

        // Stitch the tile rows this chunk completed; a row's upper neighbours are not needed after it
        while (next_row < ny && (next_row + 1) * nx <= t1) {
            stitch(next_row);
            if (next_row > 0)
                for (size_t j = 0; j < nx; ++j) std::vector<float>().swap(done[(next_row - 1) * nx + j]);
            ++next_row;
        }
        mark(STITCH);
    }
}

}  // namespace open_diffusion::h3

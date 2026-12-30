// The CPU's half of a layer of ACE Music's DiT when its Linear layers run on the NPU (music_acemusic_dit_npu.cpp). It reads the rows
// the device leaves (bf16) and writes the rows the device goes on with (bf16), and computes in fp32 what music_acemusic.cpp's
// Q35Runner computes:
//
//   residual    the residual stream (fp32): the sum with a branch's rows, the RMSNorm for the next branch, and the DeltaNet's
//               a | b, a product of 32 columns
//   DeltaNet    a causal conv of 4 rows and SiLU over q | k | v, q and k L2-normalized, the gated delta rule over the rows (in
//               either direction) with a state of 128 x 128 a head, the gated RMSNorm (z)
//   attention   q and k RMSNorms and RoPE, softmax over every row, the sigmoid gate
//   refiner     the audio rows' queries against 16 learned rows, added to the residual stream
//
// A head of a DeltaNet is one job, in blocks of rows from the conv to the gated norm, so that nothing leaves the core's own
// caches. The delta rule's values do not see each other (value j's row of the state S and its output are a recurrence of their
// own): 64 of the 128 at a time, whose part of S fits the first cache, and S lies there by key dimension, a vector over 16
// values, so that no sum runs across a register.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "cpu_text.hpp"

namespace open_diffusion::music::acemusicnpu {

// What a layer's mixer has beside its rows.
struct Mixer {
    bool full = false;                              // an attention, else a DeltaNet
    bool backwards = false;                         // the DeltaNet goes over the rows from the last one on
    std::vector<float> taps;                        // the conv's [4][channels of q | k | v], the oldest row's first
    std::vector<float> shift, rate;                 // the decay's by head: dt_bias, exp(A_log)
    std::vector<float> norm;                        // [head width]
    std::vector<float> q_norm, k_norm;              // the attention's [head width]: 1 + w
    std::vector<float> ab;                          // the DeltaNet's a | b for the product: [hidden][64], from its 2 x heads on zeros
    std::vector<float> refiner_k, refiner_v;        // the refiner's by head (set_refiner), empty: none
};

namespace mixers {

constexpr size_t kTaps = 4;                          // the causal conv's
constexpr size_t kLearned = 16;                      // the refiner's rows
constexpr size_t kPanel = 64;                        // the columns of a product: keys, or dims of the values
constexpr size_t kQueries = 24;                      // an attention job's queries
constexpr size_t kRows = 64;                         // a DeltaNet's rows at a time

using cpu_text::avector;
using cpu_text::bf16_to_f32;
using cpu_text::Isa;
using cpu_text::Pool;
using cpu_text::to_bf16;

#if CPU_TEXT_X86
// e^x: cpu_text::exp_avx2's polynomial, 16 values at a time
CPU_TEXT_AVX512BF16 inline __m512 exp16(__m512 x) {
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
    return _mm512_scalef_ps(p, n);
}

CPU_TEXT_AVX512BF16 inline __m512 sigmoid16(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

// 16 bf16 values
CPU_TEXT_AVX512BF16 inline __m512 load16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

CPU_TEXT_AVX512BF16 inline void store16(uint16_t* p, __m512 v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), (__m256i)_mm512_cvtneps_pbh(v)); }
#endif

// ---- the DeltaNet's rows

// n channels of a row after the conv and SiLU: x[t] the row's and the three before it (null: zeros), oldest first
#if CPU_TEXT_X86
CPU_TEXT_AVX512BF16 inline void conv_avx512(const uint16_t* const x[kTaps], const float* taps, size_t channels, size_t n, float* y) {
    for (size_t c = 0; c < n; c += 16) {
        __m512 a = _mm512_mul_ps(load16(x[kTaps - 1] + c), _mm512_loadu_ps(taps + (kTaps - 1) * channels + c));
        for (size_t t = 0; t + 1 < kTaps; ++t)
            if (x[t]) a = _mm512_fmadd_ps(load16(x[t] + c), _mm512_loadu_ps(taps + t * channels + c), a);
        _mm512_storeu_ps(y + c, _mm512_mul_ps(a, sigmoid16(a)));
    }
}

CPU_TEXT_AVX512BF16 inline float square_sum_avx512(const float* x, size_t n) {
    __m512 a = _mm512_setzero_ps(), b = a;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 u = _mm512_loadu_ps(x + i), v = _mm512_loadu_ps(x + i + 16);
        a = _mm512_fmadd_ps(u, u, a);
        b = _mm512_fmadd_ps(v, v, b);
    }
    for (; i < n; i += 16) {
        const __m512 u = _mm512_loadu_ps(x + i);
        a = _mm512_fmadd_ps(u, u, a);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
}
#endif

inline void conv(Isa isa, const uint16_t* const x[kTaps], const float* taps, size_t channels, size_t n, float* y) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return conv_avx512(x, taps, channels, n, y);
#endif
    for (size_t c = 0; c < n; ++c) {
        float a = 0.f;
        for (size_t t = 0; t < kTaps; ++t)
            if (x[t]) a += bf16_to_f32(x[t][c]) * taps[t * channels + c];
        y[c] = cpu_text::silu(a);
    }
}

inline float square_sum(Isa isa, const float* x, size_t n) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return square_sum_avx512(x, n);
#endif
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
    return static_cast<float>(s);
}

// The delta rule for n of a head's values over R rows: q, k [R][W] (stride W), v and o the values' columns of rows of `ld`, g the
// decay of a row and beta its rate. S = g S; d = beta (v - S k); S += d k; o = S q scale. A row's S += d k is done in the next
// row's pass, so S is read and written once a row (and once at the end). S [W][n]: the state before the rows, and after them.
#if CPU_TEXT_X86
// n = 16 V values
template <int V>
CPU_TEXT_AVX512BF16 inline void delta_avx512(size_t R, size_t W, const float* q, const float* k, const float* v, float* o, size_t ld, const float* g,
                                             const float* beta, float scale, float* S) {
    static_assert(V == 2 || V == 4);
    __m512 d0 = _mm512_setzero_ps(), d1 = d0, d2 = d0, d3 = d0;
    const __m512 sc = _mm512_set1_ps(scale);
    const float *kp = k, *qp = q;                    // the row before (the first one's d is 0)
    for (size_t r = 0; r <= R; ++r) {
        const bool last = r == R;
        const float* const kr = last ? k : k + r * W;
        const __m512 decay = _mm512_set1_ps(last ? 1.f : g[r]);
        __m512 o0 = _mm512_setzero_ps(), o1 = o0, o2 = o0, o3 = o0, s0 = o0, s1 = o0, s2 = o0, s3 = o0;
        float* s = S;
#define ACEMUSIC_DELTA(u)                                                               \
    {                                                                                   \
        __m512 x = _mm512_fmadd_ps(d##u, a, _mm512_load_ps(s + 16 * u));                \
        o##u = _mm512_fmadd_ps(x, b, o##u);                                             \
        x = _mm512_mul_ps(x, decay);                                                    \
        s##u = _mm512_fmadd_ps(x, c, s##u);                                             \
        _mm512_store_ps(s + 16 * u, x);                                                 \
    }
        for (size_t i = 0; i < W; ++i, s += 16 * V) {
            const __m512 a = _mm512_set1_ps(kp[i]), b = _mm512_set1_ps(qp[i]), c = _mm512_set1_ps(kr[i]);
            ACEMUSIC_DELTA(0)
            ACEMUSIC_DELTA(1)
            if constexpr (V > 2) {
                ACEMUSIC_DELTA(2)
                ACEMUSIC_DELTA(3)
            }
        }
#undef ACEMUSIC_DELTA
        if (r > 0) {
            float* const to = o + (r - 1) * ld;
            _mm512_storeu_ps(to, _mm512_mul_ps(o0, sc));
            _mm512_storeu_ps(to + 16, _mm512_mul_ps(o1, sc));
            if constexpr (V > 2) {
                _mm512_storeu_ps(to + 32, _mm512_mul_ps(o2, sc));
                _mm512_storeu_ps(to + 48, _mm512_mul_ps(o3, sc));
            }
        }
        if (last) break;
        const float* const vr = v + r * ld;
        const __m512 rate = _mm512_set1_ps(beta[r]);
        d0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vr), s0), rate);
        d1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vr + 16), s1), rate);
        if constexpr (V > 2) {
            d2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vr + 32), s2), rate);
            d3 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vr + 48), s3), rate);
        }
        kp = kr;
        qp = q + r * W;
    }
}
#endif

inline void delta(Isa isa, size_t R, size_t W, size_t n, const float* q, const float* k, const float* v, float* o, size_t ld, const float* g, const float* beta,
                  float scale, float* S) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) {
        if (n == 64) return delta_avx512<4>(R, W, q, k, v, o, ld, g, beta, scale, S);
        if (n == 32) return delta_avx512<2>(R, W, q, k, v, o, ld, g, beta, scale, S);
    }
#endif
    std::vector<float> d(n), sum(n);
    for (size_t r = 0; r < R; ++r) {
        const float *kr = k + r * W, *qr = q + r * W;
        std::fill(sum.begin(), sum.end(), 0.f);
        for (size_t i = 0; i < W; ++i)
            for (size_t j = 0; j < n; ++j) {
                S[i * n + j] *= g[r];
                sum[j] += S[i * n + j] * kr[i];
            }
        for (size_t j = 0; j < n; ++j) d[j] = (v[r * ld + j] - sum[j]) * beta[r];
        std::fill(sum.begin(), sum.end(), 0.f);
        for (size_t i = 0; i < W; ++i)
            for (size_t j = 0; j < n; ++j) {
                S[i * n + j] += d[j] * kr[i];
                sum[j] += S[i * n + j] * qr[i];
            }
        for (size_t j = 0; j < n; ++j) o[r * ld + j] = sum[j] * scale;
    }
}

// y = bf16(x s w silu(z)) for n values, z bf16
#if CPU_TEXT_X86
CPU_TEXT_AVX512BF16 inline void gated_avx512(const float* x, float s, const float* w, const uint16_t* z, size_t n, uint16_t* y) {
    const __m512 sc = _mm512_set1_ps(s);
    for (size_t i = 0; i < n; i += 16) {
        const __m512 v = load16(z + i), gate = _mm512_mul_ps(v, sigmoid16(v));
        store16(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), sc), _mm512_loadu_ps(w + i)), gate));
    }
}
#endif

inline void gated(Isa isa, const float* x, float s, const float* w, const uint16_t* z, size_t n, uint16_t* y) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return gated_avx512(x, s, w, z, n, y);
#endif
    for (size_t i = 0; i < n; ++i) y[i] = to_bf16(x[i] * s * w[i] * cpu_text::silu(bf16_to_f32(z[i])));
}

// ---- the attention's products

// c [rows][64] = a [rows][n] b [n][64], up to 6 rows
#if CPU_TEXT_X86
#define ACEMUSIC_ROW(f, r) f(r, 0) f(r, 1) f(r, 2) f(r, 3)
#define ACEMUSIC_TILE(f) ACEMUSIC_ROW(f, 0) ACEMUSIC_ROW(f, 1) ACEMUSIC_ROW(f, 2) ACEMUSIC_ROW(f, 3) ACEMUSIC_ROW(f, 4) ACEMUSIC_ROW(f, 5)
#define ACEMUSIC_ROWS(f) f(0) f(1) f(2) f(3) f(4) f(5)
template <int M>
CPU_TEXT_AVX512BF16 inline void product_avx512(const float* a, size_t lda, const float* b, size_t n, float* c, size_t ldc) {
#define ACEMUSIC_ZERO(r, p) __m512 s##r##p = _mm512_setzero_ps();
#define ACEMUSIC_ADD(r)                                      \
    if constexpr (M > r) {                                   \
        const __m512 x = _mm512_set1_ps(a[r * lda + i]);     \
        s##r##0 = _mm512_fmadd_ps(x, b0, s##r##0);           \
        s##r##1 = _mm512_fmadd_ps(x, b1, s##r##1);           \
        s##r##2 = _mm512_fmadd_ps(x, b2, s##r##2);           \
        s##r##3 = _mm512_fmadd_ps(x, b3, s##r##3);           \
    }
#define ACEMUSIC_STORE(r, p) \
    if constexpr (M > r) _mm512_storeu_ps(c + r * ldc + 16 * p, s##r##p);
    ACEMUSIC_TILE(ACEMUSIC_ZERO)
    for (size_t i = 0; i < n; ++i, b += kPanel) {
        const __m512 b0 = _mm512_loadu_ps(b), b1 = _mm512_loadu_ps(b + 16), b2 = _mm512_loadu_ps(b + 32), b3 = _mm512_loadu_ps(b + 48);
        ACEMUSIC_ROWS(ACEMUSIC_ADD)
    }
    ACEMUSIC_TILE(ACEMUSIC_STORE)
#undef ACEMUSIC_ZERO
#undef ACEMUSIC_ADD
#undef ACEMUSIC_STORE
}
#undef ACEMUSIC_ROW
#undef ACEMUSIC_TILE
#undef ACEMUSIC_ROWS

// s = e^(scale s - max), the sum of the n values
CPU_TEXT_AVX512BF16 inline float exponents_avx512(float* s, size_t n, float scale) {
    const __m512 sc = _mm512_set1_ps(scale);
    __m512 most = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const auto part = [&](size_t j) { return static_cast<__mmask16>(n - j >= 16 ? 0xFFFF : (1u << (n - j)) - 1); };
    for (size_t j = 0; j < n; j += 16) most = _mm512_mask_max_ps(most, part(j), most, _mm512_mul_ps(_mm512_loadu_ps(s + j), sc));
    const __m512 mx = _mm512_set1_ps(_mm512_reduce_max_ps(most));
    __m512 sum = _mm512_setzero_ps();
    for (size_t j = 0; j < n; j += 16) {
        const __m512 e = _mm512_maskz_mov_ps(part(j), exp16(_mm512_fmsub_ps(_mm512_loadu_ps(s + j), sc, mx)));
        _mm512_storeu_ps(s + j, e);
        sum = _mm512_add_ps(sum, e);
    }
    return _mm512_reduce_add_ps(sum);
}

// y = bf16(x s sigmoid(g)) for n values, g bf16
CPU_TEXT_AVX512BF16 inline void open_avx512(const float* x, float s, const uint16_t* g, size_t n, uint16_t* y) {
    const __m512 sc = _mm512_set1_ps(s);
    for (size_t i = 0; i < n; i += 16) store16(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), sc), sigmoid16(load16(g + i))));
}

// x = bf16 values
CPU_TEXT_AVX512BF16 inline void widen_avx512(const uint16_t* from, size_t n, float* to) {
    for (size_t i = 0; i < n; i += 16) _mm512_storeu_ps(to + i, load16(from + i));
}

// y += x s for n values
CPU_TEXT_AVX512BF16 inline void add_avx512(const float* x, float s, size_t n, float* y) {
    const __m512 sc = _mm512_set1_ps(s);
    for (size_t i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(_mm512_loadu_ps(x + i), sc, _mm512_loadu_ps(y + i)));
}

// ---- the residual stream

// x += y (bf16; null: nothing) for n values, the sum of x's squares
CPU_TEXT_AVX512BF16 inline float sum_avx512(const uint16_t* y, size_t n, float* x) {
    __m512 a = _mm512_setzero_ps(), b = a;
    for (size_t i = 0; i < n; i += 32) {
        __m512 u = _mm512_loadu_ps(x + i), v = _mm512_loadu_ps(x + i + 16);
        if (y) {
            u = _mm512_add_ps(u, load16(y + i));
            v = _mm512_add_ps(v, load16(y + i + 16));
            _mm512_storeu_ps(x + i, u);
            _mm512_storeu_ps(x + i + 16, v);
        }
        a = _mm512_fmadd_ps(u, u, a);
        b = _mm512_fmadd_ps(v, v, b);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
}

// z = x s w for n values, in fp32 (where asked for) and in bf16
CPU_TEXT_AVX512BF16 inline void scaled_avx512(const float* x, float s, const float* w, size_t n, float* z, uint16_t* out) {
    const __m512 sc = _mm512_set1_ps(s);
    for (size_t i = 0; i < n; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), sc), _mm512_loadu_ps(w + i));
        if (z) _mm512_storeu_ps(z + i, v);
        store16(out + i, v);
    }
}
#endif

inline void product(Isa isa, size_t rows, const float* a, size_t lda, const float* b, size_t n, float* c, size_t ldc) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) {
        switch (rows) {
            case 1: return product_avx512<1>(a, lda, b, n, c, ldc);
            case 2: return product_avx512<2>(a, lda, b, n, c, ldc);
            case 3: return product_avx512<3>(a, lda, b, n, c, ldc);
            case 4: return product_avx512<4>(a, lda, b, n, c, ldc);
            case 5: return product_avx512<5>(a, lda, b, n, c, ldc);
            default: return product_avx512<6>(a, lda, b, n, c, ldc);
        }
    }
#endif
    for (size_t r = 0; r < rows; ++r) {
        float* const to = c + r * ldc;
        std::fill(to, to + kPanel, 0.f);
        for (size_t i = 0; i < n; ++i)
            for (size_t p = 0; p < kPanel; ++p) to[p] += a[r * lda + i] * b[i * kPanel + p];
    }
}

// s has room for n rounded up to 16
inline float exponents(Isa isa, float* s, size_t n, float scale) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return exponents_avx512(s, n, scale);
#endif
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < n; ++j) mx = std::max(mx, s[j] *= scale);
    double sum = 0;
    for (size_t j = 0; j < n; ++j) sum += s[j] = std::exp(s[j] - mx);
    return static_cast<float>(sum);
}

inline void open(Isa isa, const float* x, float s, const uint16_t* g, size_t n, uint16_t* y) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return open_avx512(x, s, g, n, y);
#endif
    for (size_t i = 0; i < n; ++i) y[i] = to_bf16(x[i] * s * cpu_text::sigmoid(bf16_to_f32(g[i])));
}

inline void widen(Isa isa, const uint16_t* from, size_t n, float* to) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return widen_avx512(from, n, to);
#endif
    for (size_t i = 0; i < n; ++i) to[i] = bf16_to_f32(from[i]);
}

inline void add(Isa isa, const float* x, float s, size_t n, float* y) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return add_avx512(x, s, n, y);
#endif
    for (size_t i = 0; i < n; ++i) y[i] += x[i] * s;
}

// n is a multiple of 32
inline float sum(Isa isa, const uint16_t* y, size_t n, float* x) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return sum_avx512(y, n, x);
#endif
    double s = 0;
    for (size_t i = 0; i < n; ++i) {
        if (y) x[i] += bf16_to_f32(y[i]);
        s += static_cast<double>(x[i]) * x[i];
    }
    return static_cast<float>(s);
}

inline void scaled(Isa isa, const float* x, float s, const float* w, size_t n, float* z, uint16_t* out) {
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return scaled_avx512(x, s, w, n, z, out);
#endif
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i] * s * w[i];
        if (z) z[i] = v;
        out[i] = to_bf16(v);
    }
}

}  // namespace mixers

// A refiner's keys and values [16][heads x width] as the products take them, by head: the keys [width][64] (a column a key, 48 of
// zeros), the values times its scale in panels of 64 dims [16][64]
inline void set_refiner(Mixer& m, const std::vector<float>& k, const std::vector<float>& v, float scale, size_t heads, size_t width) {
    using namespace mixers;
    const size_t D = heads * width, dims = width / kPanel;
    m.refiner_k.assign(D * kPanel, 0.f);
    m.refiner_v.resize(kLearned * D);
    for (size_t j = 0; j < kLearned; ++j)
        for (size_t e = 0; e < D; ++e) {
            m.refiner_k[e * kPanel + j] = k[j * D + e];
            const size_t h = e / width, p = e % width / kPanel;
            m.refiner_v[((h * dims + p) * kLearned + j) * kPanel + e % kPanel] = v[j * D + e] * scale;
        }
}

// A DeltaNet's a | b [2 x heads][hidden] as the product takes it: at most 64 columns
inline void set_rates(Mixer& m, const std::vector<float>& ab, size_t hidden) {
    using namespace mixers;
    const size_t n = ab.size() / hidden;
    m.ab.assign(hidden * kPanel, 0.f);
    for (size_t j = 0; j < n; ++j)
        for (size_t e = 0; e < hidden; ++e) m.ab[e * kPanel + j] = ab[j * hidden + e];
}

// The mixers over the rows of a window. A width is a multiple of 64 (the DeltaNet's 128, the attention's 256).
class Mixers {
public:
    struct Shape {
        size_t heads = 0, kv_heads = 0, width = 0;      // of the attention
        size_t delta_heads = 0, delta_width = 0;        // of the DeltaNet: heads x width values in q, k, v and z each
        size_t rotated = 0;                             // the attention's first dims that RoPE turns
        double theta = 0;
        float eps = 1e-6f;
    };

    Mixers(cpu_text::Pool& pool, const Shape& shape) : pool_(pool), isa_(cpu_text::best_isa()), s_(shape) {}

    // The rows of the window: RoPE's cosines and sines
    void rows(size_t R) {
        const size_t half = s_.rotated / 2;
        cos_.resize(R * half);
        sin_.resize(R * half);
        for (size_t r = 0; r < R; ++r)
            for (size_t i = 0; i < half; ++i) {
                const float inv = static_cast<float>(std::pow(s_.theta, -2.0 * static_cast<double>(i) / static_cast<double>(s_.rotated)));
                const double a = static_cast<double>(static_cast<float>(r) * inv);
                cos_[r * half + i] = static_cast<float>(std::cos(a));
                sin_[r * half + i] = static_cast<float>(std::sin(a));
            }
    }

    // The residual stream between two branches: x [R][D] += y (null: nothing), z = RMSNorm(x) w (z null: only the sum). Where z
    // goes into a DeltaNet (`next`), its a | b as well.
    void residual(size_t R, size_t D, const uint16_t* y, const float* w, float* x, uint16_t* z, const Mixer* next) {
        using namespace mixers;
        constexpr size_t kGroup = 6;                     // rows of a product
        const bool rates = next && !next->ab.empty();
        if (rates) ab_.resize(R * kPanel);
        pool_.run((R + 4 * kGroup - 1) / (4 * kGroup), [&](size_t job) {
            thread_local avector<float> normed;
            normed.resize(kGroup * D);
            const size_t to = std::min(R, (job + 1) * 4 * kGroup);
            for (size_t r0 = job * 4 * kGroup; r0 < to; r0 += kGroup) {
                const size_t n = std::min(to - r0, kGroup);
                for (size_t i = 0; i < n; ++i) {
                    float* const row = x + (r0 + i) * D;
                    const float s = 1.f / std::sqrt(sum(isa_, y ? y + (r0 + i) * D : nullptr, D, row) / static_cast<float>(D) + s_.eps);
                    if (z) scaled(isa_, row, s, w, D, rates ? normed.data() + i * D : nullptr, z + (r0 + i) * D);
                }
                if (rates) product(isa_, n, normed.data(), D, next->ab.data(), D, ab_.data() + r0 * kPanel, kPanel);
            }
        });
    }

    // A DeltaNet: wide [R][q | k | v | z] (stride ld), out [R][heads x width] (stride ldo); its a | b are residual()'s, from the
    // rows wide was made from. Where the layer has a refiner, its rows are added to the rows from `audio` on of x (stride ldo),
    // the residual stream.
    void delta(const Mixer& m, const uint16_t* wide, size_t ld, size_t R, size_t audio, uint16_t* out, float* x, size_t ldo) {
        using namespace mixers;
        const size_t H = s_.delta_heads, W = s_.delta_width, C = H * W, values = W >= 128 ? 64 : 32;
        const auto row_at = [&](size_t i) { return m.backwards ? R - 1 - i : i; };
        const bool refined = !m.refiner_k.empty() && audio < R;
        const float scale = 1.f / std::sqrt(static_cast<float>(W));
        pool_.run(H, [&](size_t h) {
            thread_local avector<float> S, block;
            S.assign(W * W, 0.f);
            block.resize(4 * kRows * W);
            float *const q = block.data(), *const k = q + kRows * W, *const v = k + kRows * W, *const o = v + kRows * W;
            float g[kRows], b[kRows];
            // the rows in the order of the scan
            for (size_t i0 = 0; i0 < R; i0 += kRows) {
                const size_t n = std::min(R - i0, kRows);
                for (size_t i = 0; i < n; ++i) {
                    const uint16_t* row[kTaps];
                    for (size_t part = 0; part < 3; ++part) {
                        const size_t c = part * C + h * W;
                        for (size_t t = 0; t < kTaps; ++t) row[t] = i0 + i + t + 1 >= kTaps ? wide + row_at(i0 + i + t + 1 - kTaps) * ld + c : nullptr;
                        conv(isa_, row, m.taps.data() + c, 3 * C, W, q + (part * kRows + i) * W);
                    }
                }
                if (refined) refine(m, h, W, n, q, [&](size_t i) { return row_at(i0 + i) >= audio ? x + row_at(i0 + i) * ldo + h * W : nullptr; });
                for (size_t i = 0; i < n; ++i) {
                    for (float* const y : {q + i * W, k + i * W}) {
                        const float inv = 1.f / std::max(std::sqrt(square_sum(isa_, y, W)), 1e-6f);
                        for (size_t e = 0; e < W; ++e) y[e] *= inv;
                    }
                    const float* const in = ab_.data() + row_at(i0 + i) * kPanel;
                    const float a = in[h] + m.shift[h];
                    g[i] = std::exp(-(a > 20.f ? a : std::log1p(std::exp(a))) * m.rate[h]);
                    b[i] = cpu_text::sigmoid(in[H + h]);
                }
                for (size_t j = 0; j < W; j += values) mixers::delta(isa_, n, W, values, q, k, v + j, o + j, W, g, b, scale, S.data() + j * W);
                for (size_t i = 0; i < n; ++i) {
                    const size_t r = row_at(i0 + i);
                    const float sc = 1.f / std::sqrt(square_sum(isa_, o + i * W, W) / static_cast<float>(W) + s_.eps);
                    gated(isa_, o + i * W, sc, m.norm.data(), wide + r * ld + 3 * C + h * W, W, out + r * ldo + h * W);
                }
            }
        });
    }

    // An attention: wide [R][q and gate by head | k | v] (stride ld); the rest as above
    void attention(const Mixer& m, const uint16_t* wide, size_t ld, size_t R, size_t audio, uint16_t* out, float* x, size_t ldo) {
        using namespace mixers;
        const size_t H = s_.heads, G = s_.kv_heads, W = s_.width, half = s_.rotated / 2, keys = (R + kPanel - 1) / kPanel, dims = W / kPanel;
        const bool refined = !m.refiner_k.empty() && audio < R;
        const auto turn = [&](size_t r, float* v) {
            const float *c = cos_.data() + r * half, *s = sin_.data() + r * half;
            for (size_t i = 0; i < half; ++i) {
                const float a = v[i], b = v[i + half];
                v[i] = a * c[i] - b * s[i];
                v[i + half] = b * c[i] + a * s[i];
            }
        };
        const auto normed = [&](const uint16_t* from, const std::vector<float>& w, size_t r, float* to) {
            widen(isa_, from, W, to);
            const float sc = 1.f / std::sqrt(square_sum(isa_, to, W) / static_cast<float>(W) + s_.eps);
            for (size_t e = 0; e < W; ++e) to[e] *= sc * w[e];
            turn(r, to);
        };
        q_.resize(H * R * W);
        k_.resize(G * keys * W * kPanel);
        v_.resize(G * dims * R * kPanel);
        // the queries by head; the keys' panels of 64 rows [dim][row], the values' of 64 dims [row][dim]
        constexpr size_t RB = 64;
        pool_.run((H + G) * keys, [&](size_t job) {
            const size_t h = job / keys, r0 = job % keys * RB, r1 = std::min(R, r0 + RB);
            if (h < H) {
                for (size_t r = r0; r < r1; ++r) normed(wide + r * ld + 2 * h * W, m.q_norm, r, q_.data() + (h * R + r) * W);
                return;
            }
            const size_t g = h - H;
            std::vector<float> row(W);
            float* const panel = k_.data() + (g * keys + r0 / RB) * W * kPanel;
            if (r1 - r0 < kPanel) std::fill(panel, panel + W * kPanel, 0.f);
            for (size_t r = r0; r < r1; ++r) {
                normed(wide + r * ld + 2 * H * W + g * W, m.k_norm, r, row.data());
                for (size_t e = 0; e < W; ++e) panel[e * kPanel + r - r0] = row[e];
                const uint16_t* const v = wide + r * ld + (2 * H + G + g) * W;
                for (size_t p = 0; p < dims; ++p) widen(isa_, v + p * kPanel, kPanel, v_.data() + ((g * dims + p) * R + r) * kPanel);
            }
        });
        const size_t jobs = (R + kQueries - 1) / kQueries, pitch = keys * kPanel;
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(W)));
        pool_.run(H * jobs, [&](size_t job) {
            const size_t h = job / jobs, g = h / (H / G), r0 = job % jobs * kQueries, n = std::min(R, r0 + kQueries) - r0;
            thread_local avector<float> scores, sum;
            scores.resize(kQueries * pitch);
            sum.resize(kQueries * W);
            const float* const q = q_.data() + (h * R + r0) * W;
            for (size_t p = 0; p < keys; ++p) {
                const float* const k = k_.data() + (g * keys + p) * W * kPanel;
                for (size_t i = 0; i < n; i += 6) product(isa_, std::min<size_t>(6, n - i), q + i * W, W, k, W, scores.data() + i * pitch + p * kPanel, pitch);
            }
            float inv[kQueries];
            for (size_t i = 0; i < n; ++i) inv[i] = 1.f / exponents(isa_, scores.data() + i * pitch, R, scale);
            for (size_t p = 0; p < dims; ++p) {
                const float* const v = v_.data() + (g * dims + p) * R * kPanel;
                for (size_t i = 0; i < n; i += 6)
                    product(isa_, std::min<size_t>(6, n - i), scores.data() + i * pitch, pitch, v, R, sum.data() + i * W + p * kPanel, W);
            }
            for (size_t i = 0; i < n; ++i) {
                const size_t r = r0 + i;
                open(isa_, sum.data() + i * W, inv[i], wide + r * ld + (2 * h + 1) * W, W, out + r * ldo + h * W);
            }
            if (refined) refine(m, h, W, n, q, [&](size_t i) { return r0 + i >= audio ? x + (r0 + i) * ldo + h * W : nullptr; });
        });
    }

private:
    // n rows of a head's queries q [n][W] against the head's learned rows; what they give is added at to(row), none where that
    // is null
    template <class To>
    void refine(const Mixer& m, size_t h, size_t W, size_t n, const float* q, const To& to) const {
        using namespace mixers;
        const size_t dims = W / kPanel;
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(W)));
        float score[6 * kPanel], sum[6 * kPanel], inv[6];
        for (size_t i = 0; i < n; i += 6) {
            const size_t c = std::min<size_t>(6, n - i);
            product(isa_, c, q + i * W, W, m.refiner_k.data() + h * W * kPanel, W, score, kPanel);
            for (size_t j = 0; j < c; ++j) inv[j] = 1.f / exponents(isa_, score + j * kPanel, kLearned, scale);
            for (size_t p = 0; p < dims; ++p) {
                product(isa_, c, score, kPanel, m.refiner_v.data() + (h * dims + p) * kLearned * kPanel, kLearned, sum, kPanel);
                for (size_t j = 0; j < c; ++j)
                    if (float* const y = to(i + j)) add(isa_, sum + j * kPanel, inv[j], kPanel, y + p * kPanel);
            }
        }
    }

    cpu_text::Pool& pool_;
    cpu_text::Isa isa_;
    Shape s_;
    cpu_text::avector<float> q_, k_, v_;             // the attention's
    cpu_text::avector<float> ab_;                    // the DeltaNet's a | b [R][64]
    std::vector<float> cos_, sin_;
};

}  // namespace open_diffusion::music::acemusicnpu

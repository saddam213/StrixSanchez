//===- vew.cc ----------------------------------------------------*- C++ -*-===//
//
// vae_ew's kernels (vae_ew.py): FLUX.2's VAE decoder's elementwise ops on NHWC
// activations, one element (VEW_EL bf16 = whole pixels x C channels) per call,
// round-to-nearest-even.
//
//   vew_begin      set round-to-nearest-even, zero the channel sums (every dispatch)
//   vew_stats      accumulate per-channel sum and sum of squares of an element
//   vew_stats_out  per-group (32 groups of C/32 channels) partial sums -> an element:
//                  64 floats [g0 sum, g0 sumsq, g1 sum, ...] as raw bits, then zeros
//   vew_param      the GroupNorm parameter block, one element per call: j = 0 gamma[C]
//                  at 0 and beta[C] at 512; j = 1..16 the 16 cores' partial sums; after
//                  j = 16, a = gamma * rstd and b = beta - mean * a per channel
//   vew_apply      y = x * a + b, then SiLU (R_SILU): GroupNorm(+SiLU), rounded to bf16
//                  once before the SiLU as diffusers' bf16 decode does
//   vew_add        y = a + b (the residual); with R_ADD_STATS, accumulates y's stats
//   vew_rgba       x: 1024 pixels x 4 channels (the decoder's output, 3 real) ->
//                  y: 1024 RGBA8 pixels (4096 bytes; the element's second half unused)
//   vew_dupadd     (VEW_WIDE only) y = a + DupUp3D(b), the Wan 2.2 style residual up
//                  block's shortcut: b holds the block input at half the resolution
//   vew_split      (VEW_WIDE only) y + z = a exactly, y exact in dit_conv's in-core bfp16
//                  (a conv reading [y | z] with weights [W | W] rounds only z)
//
// VEW_WIDE (Qwen-Image 2.1's VAE, qwen21_vae.py; always with VEW_RMS): channels up to
// 1152 (CMAX), an element that is not 4096 (VEW_EL, e.g. 2304 = 2 x 1152), rgba reading
// R_RGBA_PX channels per pixel (the element must hold a power of two of pixels), and
// vew_dupadd. A build without it compiles to what it did before.
//
// Arithmetic as dit_ew's: bf16 x bf16 products into fp32 accumulators, a float that
// scales a vector split into bf16 hi + lo (aie2p has no native fp32 vector multiply).
// x*1 and x*x are exact products, so the statistics are fp32 sums of exact terms.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

#ifndef VEW_EL
#define VEW_EL 4096
#endif
constexpr int EL = VEW_EL;
#ifdef VEW_WIDE
constexpr int CMAX = 1152;
#else
constexpr int CMAX = 512;
#endif
constexpr int GROUPS = 32;
constexpr float EPS = 1e-6f;

// Runtime parameter slots (vae_ew.py RTP_*); the ones after R_NPIX are VEW_WIDE's.
enum {
  R_NPAR, R_CNT_STATS, R_STATS_OUT, R_CNT_APPLY, R_CNT_ADD, R_ADD_STATS_OUT, R_CNT_RGBA,
  R_C, R_SILU, R_ADD_STATS, R_NPIX,
  R_RGBA_PX, R_CNT_DUP, R_DUP_CIN, R_DUP_R, R_DUP_OFF, R_DUP_FY, R_CNT_SPLIT
};

// Per-core state (vae_ew.py `par`, floats): gamma, beta (bf16 bits in the first
// half of their float slots), a_hi, a_lo (bf16), b (float), group sums, channel sums.
constexpr int P_GAMMA = 0;                 // bf16[CMAX]   (in float slots 0 .. CMAX/2)
constexpr int P_BETA = CMAX / 2;           // bf16[CMAX]
constexpr int P_AHI = CMAX;                // bf16[CMAX]
constexpr int P_ALO = CMAX + CMAX / 2;     // bf16[CMAX]
constexpr int P_B = 2 * CMAX;              // float[CMAX]
constexpr int P_GS = 3 * CMAX;             // float[2 * GROUPS]
constexpr int P_ACC = 3 * CMAX + 2 * GROUPS; // float[2 * CMAX]: channel sums, sums of squares
constexpr int P_LEN = 5 * CMAX + 2 * GROUPS;

using VB = aie::vector<bfloat16, 32>;
using AC = aie::accum<accfloat, 32>;
using VF = aie::vector<float, 32>;

static inline AC acc_of(VB v) {
  AC a;
  a.from_vector(v);
  return a;
}
static inline AC acc_of(VF v) {
  AC a;
  a.from_vector(v);
  return a;
}

// silu(x) = h (1 + tanh h), h = x / 2 (exact in bf16), in fp32, rounded once (dit_ew's).
static inline VB silu32(VB x) {
  VB h = aie::mul(x, (bfloat16)0.5f).to_vector<bfloat16>();
  AC ha = acc_of(h);
  VF hf = ha.to_vector<float>();
  VB th;
  th.insert(0, aie::tanh<bfloat16>(hf.extract<16>(0)));
  th.insert(1, aie::tanh<bfloat16>(hf.extract<16>(1)));
  return aie::mac(ha, h, th).to_vector<bfloat16>();
}

#ifdef VEW_WIDE
// R_SILU 2: silu(x) = h (1 + tanh h), h = x / 2, with tanh h from polynomials instead of aie2p's tanh
// (1.4-3.5% rms below |h| = 1): dit_gemm mm_dit.cc's situ_tanh with SITU_TANH[1] (tanh(g / 2), within
// 1e-5 relative below 1, 1e-4 absolute above), the running value and the variable as bf16 hi + lo.
struct Hl {
  VB hi, lo;
};

static inline AC acc_f(float f) {
  AC a;
  a.from_vector(aie::broadcast<float, 32>(f));
  return a;
}

static inline Hl hl(AC p) {
  const VB hi = p.to_vector<bfloat16>();
  return {hi, aie::sub(p, hi).to_vector<bfloat16>()};
}

static inline VB negate(VB v) { return aie::mul(v, (bfloat16)-1.0f).to_vector<bfloat16>(); }

__attribute__((noinline)) static Hl tanh_half(VB x) {
  constexpr float P[5] = {0.49999848f, -0.0416319929f, 0.00408392446f, -0.000353755808f, 1.8075707e-05f};
  constexpr float Q[7] = {0.995018482f, 0.00505286502f, -0.00239178305f, 0.00073474797f,
                          -0.000213091291f, 5.06982506e-05f, -5.24973302e-06f};
  const VB a = aie::max(x, negate(x));
  const Hl u = hl(aie::mul(a, a));
  AC p = acc_f(P[4]);
  for (int i = 3; i >= 0; i--) {
    const Hl ph = hl(p);
    p = aie::mac(aie::mac(aie::mac(acc_f(P[i]), ph.hi, u.hi), ph.hi, u.lo), ph.lo, u.hi);
  }
  const Hl ph = hl(p);
  Hl t = hl(aie::mac(aie::mul(ph.hi, a), ph.lo, a));
  const VB x1 = aie::broadcast<bfloat16, 32>((bfloat16)2.0f);
  const auto past = aie::gt(a, x1);
  if (!past.empty()) {
    const VB ac = aie::min(aie::max(a, x1), aie::broadcast<bfloat16, 32>((bfloat16)10.0f));
    const Hl z = hl(aie::mac(acc_f(-6.0f), ac, (bfloat16)1.0f));
    AC q = acc_f(Q[6]);
    for (int i = 5; i >= 0; i--) {
      const Hl qh = hl(q);
      q = aie::mac(aie::mac(aie::mac(acc_f(Q[i]), qh.hi, z.hi), qh.hi, z.lo), qh.lo, z.hi);
    }
    const Hl t2 = hl(q);
    t = {aie::select(t.hi, t2.hi, past), aie::select(t.lo, t2.lo, past)};
  }
  const auto neg = aie::lt(x, aie::zeros<bfloat16, 32>());
  return {aie::select(t.hi, negate(t.hi), neg), aie::select(t.lo, negate(t.lo), neg)};
}

static inline VB silu_poly(VB x) {
  const VB h = aie::mul(x, (bfloat16)0.5f).to_vector<bfloat16>();
  const Hl t = tanh_half(x);
  const Hl s = hl(aie::add(aie::add(acc_f(1.0f), t.hi), t.lo));
  return aie::mac(aie::mul(h, s.hi), h, s.lo).to_vector<bfloat16>();
}
#endif

// acc[c] += sum over the element's pixels of x[., c]; acc[CMAX + c] += x^2.
static inline void stats_acc(const bfloat16 *__restrict x, float *__restrict acc, int C) {
  const int P = EL / C;
  for (int cv = 0; cv < C; cv += 32) {
    AC s = acc_of(aie::load_v<32>(acc + cv));
    AC q = acc_of(aie::load_v<32>(acc + CMAX + cv));
    for (int p = 0; p < P; p++) {
      VB v = aie::load_v<32>(x + p * C + cv);
      s = aie::add(s, v);
      q = aie::mac(q, v, v);
    }
    aie::store_v(acc + cv, s.to_vector<float>());
    aie::store_v(acc + CMAX + cv, q.to_vector<float>());
  }
}

extern "C" {

// Start of every dispatch: round to nearest even from here on (the core resets to
// floor, and vew_param converts to bf16 before any data kernel runs -- the first
// dispatch after a context load came out 2x less accurate), and zero the channel sums
// the stats ops accumulate into.
void vew_begin(float *__restrict par, int32_t *__restrict rtp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < 2 * CMAX; i++)
    par[P_ACC + i] = 0.0f;
}

void vew_stats(bfloat16 *__restrict x, float *__restrict par, int32_t *__restrict rtp) {
  stats_acc(x, par + P_ACC, rtp[R_C]);
}

void vew_stats_out(bfloat16 *__restrict y, float *__restrict par, int32_t *__restrict rtp) {
  const int C = rtp[R_C], per = C / GROUPS;
  float *__restrict acc = par + P_ACC;
  float *__restrict out = (float *)y;
  for (int g = 0; g < GROUPS; g++) {
    float s = 0.0f, q = 0.0f;
    for (int i = 0; i < per; i++) {
      s += acc[g * per + i];
      q += acc[CMAX + g * per + i];
    }
    out[2 * g] = s;
    out[2 * g + 1] = q;
  }
  for (int i = 2 * GROUPS; i < EL / 2; i++)
    out[i] = 0.0f;
  for (int i = 0; i < 2 * CMAX; i++)
    acc[i] = 0.0f;
}

// Parameter element j = i + shift (vae_ew.py: each core of a pair sees the block one
// element apart; j outside 0..16 is the padding and is dropped).
void vew_param(bfloat16 *__restrict e, float *__restrict par, int32_t i, int32_t shift,
               int32_t *__restrict rtp) {
  const int j = i + shift, C = rtp[R_C];
  bfloat16 *__restrict gamma = (bfloat16 *)(par + P_GAMMA);
  bfloat16 *__restrict beta = (bfloat16 *)(par + P_BETA);
  float *__restrict gs = par + P_GS;
  if (j == 0) {
    for (int c = 0; c < C; c++) {
      gamma[c] = e[c];
      beta[c] = e[CMAX + c];
    }
    for (int g = 0; g < 2 * GROUPS; g++)
      gs[g] = 0.0f;
    return;
  }
  if (j < 1 || j > 16)
    return;
  const float *__restrict part = (const float *)e;
  for (int g = 0; g < 2 * GROUPS; g++)
    gs[g] += part[g];
  if (j < 16)
    return;
  const int per = C / GROUPS;
  const float inv_n = 1.0f / (float(rtp[R_NPIX]) * float(per));
  bfloat16 *__restrict ahi = (bfloat16 *)(par + P_AHI);
  bfloat16 *__restrict alo = (bfloat16 *)(par + P_ALO);
  float *__restrict bb = par + P_B;
  for (int g = 0; g < GROUPS; g++) {
    const float mean = gs[2 * g] * inv_n;
    float var = gs[2 * g + 1] * inv_n - mean * mean;
    const float rstd = aie::invsqrt((var > 0.0f ? var : 0.0f) + EPS);
    for (int i2 = 0; i2 < per; i2++) {
      const int c = g * per + i2;
      const float a = float(gamma[c]) * rstd;
      const bfloat16 hi = (bfloat16)a;
      ahi[c] = hi;
      alo[c] = (bfloat16)(a - float(hi));
      bb[c] = float(beta[c]) - mean * a;
    }
  }
}

#ifdef VEW_RMS
// A VEW_RMS build (vae_ew.py: every stream of the set has "norm": "rms") has the Wan 2.1 /
// Qwen-Image VAE's RMS_norm in place of GroupNorm: per PIXEL over its C channels,
//   y = x / max(|x|_2, 1e-12) * g,   g = sqrt(C real) * gamma from the host
// (the channels that pad C real to C are zero and stay zero: g is zero there), then SiLU. No
// statistics pass: the block's element 0 (gamma) is all it reads (vew_param, j = 0).
void vew_apply(bfloat16 *__restrict x, bfloat16 *__restrict y, float *__restrict par,
               int32_t *__restrict rtp) {
  const int C = rtp[R_C], P = EL / C;
  const bool silu = rtp[R_SILU] != 0;
#ifdef VEW_WIDE
  const bool poly = rtp[R_SILU] == 2;
#endif
  const bfloat16 *__restrict g = (const bfloat16 *)(par + P_GAMMA);
  for (int p = 0; p < P; p++) {
    const bfloat16 *__restrict xp = x + p * C;
    bfloat16 *__restrict yp = y + p * C;
    AC q = aie::zeros<accfloat, 32>();
    for (int cv = 0; cv < C; cv += 32) {
      VB v = aie::load_v<32>(xp + cv);
      q = aie::mac(q, v, v);
    }
    const float rs = aie::invsqrt(aie::reduce_add(q.to_vector<float>()) + 1e-24f);
    const bfloat16 hi = (bfloat16)rs, lo = (bfloat16)(rs - float(hi));
    for (int cv = 0; cv < C; cv += 32) {
      VB v = aie::load_v<32>(xp + cv);
      VB u = aie::mac(aie::mul(v, hi), v, lo).to_vector<bfloat16>();
      VB t = aie::mul(u, aie::load_v<32>(g + cv)).to_vector<bfloat16>();
#ifdef VEW_WIDE
      aie::store_v(yp + cv, poly ? silu_poly(t) : silu ? silu32(t) : t);
#else
      aie::store_v(yp + cv, silu ? silu32(t) : t);
#endif
    }
  }
}
#else
void vew_apply(bfloat16 *__restrict x, bfloat16 *__restrict y, float *__restrict par,
               int32_t *__restrict rtp) {
  const int C = rtp[R_C], P = EL / C;
  const bool silu = rtp[R_SILU] != 0;
  const bfloat16 *__restrict ahi = (const bfloat16 *)(par + P_AHI);
  const bfloat16 *__restrict alo = (const bfloat16 *)(par + P_ALO);
  const float *__restrict bb = par + P_B;
  for (int cv = 0; cv < C; cv += 32) {
    const VB h = aie::load_v<32>(ahi + cv), l = aie::load_v<32>(alo + cv);
    const AC b0 = acc_of(aie::load_v<32>(bb + cv));
    for (int p = 0; p < P; p++) {
      VB v = aie::load_v<32>(x + p * C + cv);
      VB t = aie::mac(aie::mac(b0, v, h), v, l).to_vector<bfloat16>();
      aie::store_v(y + p * C + cv, silu ? silu32(t) : t);
    }
  }
}
#endif

void vew_add(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict y,
             float *__restrict par, int32_t *__restrict rtp) {
  for (int i = 0; i < EL; i += 32)
    aie::store_v(y + i, aie::add(acc_of(aie::load_v<32>(a + i)), aie::load_v<32>(b + i))
                            .to_vector<bfloat16>());
  if (rtp[R_ADD_STATS])
    stats_acc(y, par + P_ACC, rtp[R_C]);
}

#ifdef VEW_ESR
// (VEW_ESR only: ESRGAN's set, vae_ew.py "esr") y = a + s b, s = hi + lo given as the bf16
// bits of both in rtp[12] / rtp[13]: fp32 a, plus b hi, plus b lo (exact products), rounded
// to bf16 once, to nearest even. RRDBNet's block residual x + 0.2 rrdb(x).
void vew_axpy(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict y,
              int32_t *__restrict rtp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const uint16_t hb = (uint16_t)rtp[12], lb = (uint16_t)rtp[13];
  bfloat16 hi, lo;
  __builtin_memcpy(&hi, &hb, 2);
  __builtin_memcpy(&lo, &lb, 2);
  for (int i = 0; i < EL; i += 32) {
    const VB v = aie::load_v<32>(b + i);
    aie::store_v(y + i, aie::mac(aie::mac(acc_of(aie::load_v<32>(a + i)), v, hi), v, lo)
                            .to_vector<bfloat16>());
  }
}
#endif

#ifdef VEW_WIDE
// x: EL / S pixels of S channels (R_RGBA_PX; the first 3 real) -> y: as many RGBA8 pixels,
// 4 EL / S bytes at the element's start.
void vew_rgba(bfloat16 *__restrict x, bfloat16 *__restrict y, int32_t *__restrict rtp) {
  uint8_t *__restrict o = (uint8_t *)y;
  const int S = rtp[R_RGBA_PX];
  for (int p = 0; p < EL / S; p++) {
    for (int c = 0; c < 3; c++) {
      float f = float(x[S * p + c]) * 127.5f + 127.5f;
      int v = int(f + 0.5f);
      o[4 * p + c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
    o[4 * p + 3] = 255;
  }
}

// y = a + DupUp3D(b) for one element of the up block's output a (EL / C pixels of a row, C
// channels each). b is the matching element of the block input at half the resolution:
// output pixel p reads input pixel p / 2 of b, R_DUP_CIN values apart. The input channel
// of output channel c is r c + o (r = R_DUP_R, 1 or 2; o = R_DUP_OFF, or the output row's
// parity fy when R_DUP_FY): diffusers' DupUp3D with first_chunk for one frame keeps
// channel c (factor_t 2, in = out), 2c + 1 (factor_t 2, in = 2 out) or 2c + fy (factor_t 1,
// in = 2 out). vae_ew.py streams the even output rows of a column first, then the odd.
void vew_dupadd(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict y,
                float *__restrict par, int32_t *__restrict rtp, int32_t fy) {
  const int C = rtp[R_C], cin = rtp[R_DUP_CIN], P = EL / C;
  const int o = rtp[R_DUP_FY] ? fy : rtp[R_DUP_OFF];
  if (rtp[R_DUP_R] == 1) {
    for (int p = 0; p < P; p++) {
      const bfloat16 *__restrict bp = b + (p >> 1) * cin;
      for (int cv = 0; cv < C; cv += 32)
        aie::store_v(y + p * C + cv, aie::add(acc_of(aie::load_v<32>(a + p * C + cv)),
                                              aie::load_v<32>(bp + cv)).to_vector<bfloat16>());
    }
    return;
  }
  for (int p = 0; p < P; p++) {
    const bfloat16 *__restrict bp = b + (p >> 1) * cin;
    for (int cv = 0; cv < C; cv += 32) {
      aie::vector<bfloat16, 64> v = aie::concat(aie::load_v<32>(bp + 2 * cv), aie::load_v<32>(bp + 2 * cv + 32));
      VB s = o ? aie::filter_odd(v) : aie::filter_even(v);
      aie::store_v(y + p * C + cv, aie::add(acc_of(aie::load_v<32>(a + p * C + cv)), s)
                                       .to_vector<bfloat16>());
    }
  }
}

static inline uint16_t bf_bits(bfloat16 v) {
  uint16_t b;
  __builtin_memcpy(&b, &v, 2);
  return b;
}

static inline bfloat16 bf_of(uint16_t b) {
  bfloat16 v;
  __builtin_memcpy(&v, &b, 2);
  return v;
}

// y = hi(a), z = a - hi(a), both exact. dit_conv converts A to bfp16ebs8 in-core: blocks of 8
// consecutive channels share the largest one's exponent e, an 8-bit mantissa each, rounded to
// nearest even (step 2^(e - 133)), the block moving to e + 1 when the largest rounds to 128. hi is
// that rounding with |mantissa| <= 127: the conversion keeps it exactly, so a conv reading [hi | lo]
// with weights [W | W] only rounds lo, whose error is the step's 2^-7. lo is a multiple of a's last
// bit below the step: exact in bf16.
void vew_split(bfloat16 *__restrict a, bfloat16 *__restrict y, bfloat16 *__restrict z,
               int32_t *__restrict rtp) {
  for (int i = 0; i < EL; i += 8) {
    int e = 0;
    for (int j = 0; j < 8; j++) {
      const int ej = (bf_bits(a[i + j]) >> 7) & 0xFF;
      e = ej > e ? ej : e;
    }
    for (int j = 0; j < 8; j++) {
      const uint16_t b = bf_bits(a[i + j]);
      const int ex = (b >> 7) & 0xFF;
      uint16_t h = 0;
      const int k = e - ex + 1;                    // a / step = sig / 2^k, sig = 1.mant as 8 bits
      if (e >= 7 && ex > 0 && k <= 8) {
        const int sig = 128 | (b & 0x7F);
        int m = sig >> k;
        const int r = sig & ((1 << k) - 1), half = 1 << (k - 1);
        if (r > half || (r == half && (m & 1)))
          m++;
        if (m > 127)
          m = 127;
        if (m) {
          int t = 6;                               // m's top bit
          while (!(m >> t))
            t--;
          h = (uint16_t)((b & 0x8000) | ((e - 6 + t) << 7) | ((m << (7 - t)) & 0x7F));
        }
      }
      const bfloat16 hb = bf_of(h);
      y[i + j] = hb;
      z[i + j] = (bfloat16)(float(a[i + j]) - float(hb));
    }
  }
}
#else
void vew_rgba(bfloat16 *__restrict x, bfloat16 *__restrict y, int32_t *__restrict rtp) {
  uint8_t *__restrict o = (uint8_t *)y;
  for (int p = 0; p < EL / 4; p++) {
    for (int c = 0; c < 3; c++) {
      float f = float(x[4 * p + c]) * 127.5f + 127.5f;
      int v = int(f + 0.5f);
      o[4 * p + c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
    o[4 * p + 3] = 255;
  }
}
#endif

} // extern "C"

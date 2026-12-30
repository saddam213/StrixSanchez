//===- snake.cc --------------------------------------------------*- C++ -*-===//
//
// snake_ew's kernels (snake_ew.py): the Snake activation of ACE Music's conv decoder and the sum
// at the end of its blocks, one element (EL bf16 = whole pixels x C channels of one row) a call.
//
//   snk_begin     round to nearest even, the counters to the start (every dispatch)
//   snk_param     one element: a record of 32 bytes for each row this column computes
//   snk_snake     y = x + sin(alpha x)^2 / beta, alpha and beta constant over a row
//   snk_upsnake   y = a + (b at 1 / fs of the rows and 1 / ts of the pixels), z = snake(y)
//   snk_upadd     the sum alone
//
// The snake, 32 values at a time, bf16 x bf16 products in fp32 accumulators:
//   t = x alpha / pi + 192          alpha / pi as bf16 hi + lo; |x alpha / pi| < 64
//   r = t - bf16(t)                 the ulp of bf16 in [128, 256) is 1: r is t to the nearest
//                                   integer, exactly, in [-1/2, 1/2]
//   v = r P(r r)                    sqrt(1 / beta) sin(pi r): P of degree 3 (snake_ew.py SINE,
//                                   6e-7 of a sine), the root folded into its coefficients
//   y = x + v v                     rounded to bf16 once
// with r, r r, the last two Horner steps and v as bf16 hi + lo (about 16 bits), so the sine is
// good to 2^-13 and y as good as its bf16.
//
// It runs as five loops over 16 vectors: one loop holds too many values for the registers and
// waits for every result; the small ones pipeline (Peano: 6 to 16 cycles a vector, about 63 in
// all with their start and end). Two cores of a column keep up with the DDR at that.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

constexpr int EL = SNK_EL;
constexpr int REC = 8;                  // floats of a row's record
constexpr int NV = 16;                  // vectors of a run of the snake's loops
static_assert(EL % (NV * 32) == 0);

// Runtime parameter slots (snake_ew.py R_*)
enum { R_NPAR, R_CNT_SNAKE, R_CNT_UPSNAKE, R_CNT_UPADD, R_C, R_EPR, R_ROWS_B, R_FS, R_TS };

using VB = aie::vector<bfloat16, 32>;
using VF = aie::vector<float, 32>;
using AC = aie::accum<accfloat, 32>;

// Written before they are read in every dispatch, so they need no initial value (.bss).
alignas(64) static float rec[SNK_ROWS * REC];         // the rows' records
alignas(64) static float kc[4][32];                   // a row's c0, c1, c2 and 192, broadcast
alignas(64) static bfloat16 tr[NV * 64], tu[NV * 64], tp[NV * 64];
static int32_t at_el, at_row, k_row;                  // element in the row, row in the stream, row kc is of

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

#define SNK_LOOP AIE_PREPARE_FOR_PIPELINING AIE_LOOP_MIN_ITERATION_COUNT(NV)
// not static: the compiler would see that p0 writes where it reads and give its loop up
#define SNK_FN __attribute__((noinline)) void

// the fp32 value a as bf16 hi + lo into p and p + 32
#define SNK_SPLIT(p, a)                                       \
  {                                                           \
    const VB hi = (a).to_vector<bfloat16>();                  \
    aie::store_v(p, hi);                                      \
    p += 32;                                                  \
    aie::store_v(p, aie::msc(a, hi, one).to_vector<bfloat16>()); \
    p += 32;                                                  \
  }

// r (hi, lo) from x
SNK_FN snk_r(const bfloat16 *__restrict x, bfloat16 *__restrict r, const float *__restrict k, bfloat16 a_hi,
             bfloat16 a_lo) {
  const VB ah = aie::broadcast<bfloat16, 32>(a_hi), al = aie::broadcast<bfloat16, 32>(a_lo);
  const VB one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  const AC kn = acc_of(aie::load_v<32>(k + 96));
  SNK_LOOP
  for (int i = 0; i < NV; i++) {
    const VB xv = aie::load_v<32>(x);
    x += 32;
    const AC t = aie::mac(aie::mac(kn, xv, ah), xv, al);
    const AC d = aie::msc(t, t.to_vector<bfloat16>(), one);
    SNK_SPLIT(r, d)
  }
}

// u = r r (hi, lo)
SNK_FN snk_u(const bfloat16 *__restrict r, bfloat16 *__restrict u) {
  const VB one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  SNK_LOOP
  for (int i = 0; i < NV; i++) {
    const VB rh = aie::load_v<32>(r);
    r += 32;
    const VB rl = aie::load_v<32>(r);
    r += 32;
    const AC q = aie::mac(aie::mac(aie::mul(rh, rh), rh, rl), rh, rl);
    SNK_SPLIT(u, q)
  }
}

// c1 + u (c2 + u c3) (hi, lo); u's lo is worth nothing here
SNK_FN snk_p1(const bfloat16 *__restrict u, bfloat16 *__restrict p, const float *__restrict k, bfloat16 c3s) {
  const VB c3 = aie::broadcast<bfloat16, 32>(c3s);
  const VB one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  const AC k1 = acc_of(aie::load_v<32>(k + 32)), k2 = acc_of(aie::load_v<32>(k + 64));
  SNK_LOOP
  for (int i = 0; i < NV; i++) {
    const VB uh = aie::load_v<32>(u);
    u += 64;
    const AC p1 = aie::mac(k1, aie::mac(k2, uh, c3).to_vector<bfloat16>(), uh);
    SNK_SPLIT(p, p1)
  }
}

// c0 + u p (hi, lo); q may be p (each value is read before it is written)
SNK_FN snk_p0(const bfloat16 *__restrict u, const bfloat16 *__restrict p, bfloat16 *__restrict q,
              const float *__restrict k) {
  const VB one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  const AC k0 = acc_of(aie::load_v<32>(k));
  SNK_LOOP
  for (int i = 0; i < NV; i++) {
    const VB uh = aie::load_v<32>(u);
    u += 32;
    const VB ul = aie::load_v<32>(u);
    u += 32;
    const VB ph = aie::load_v<32>(p);
    p += 32;
    const VB pl = aie::load_v<32>(p);
    p += 32;
    const AC p0 = aie::mac(aie::mac(aie::mac(k0, ph, uh), ph, ul), pl, uh);
    SNK_SPLIT(q, p0)
  }
}

// y = x + (r p)^2
SNK_FN snk_y(const bfloat16 *__restrict x, const bfloat16 *__restrict r, const bfloat16 *__restrict p,
             bfloat16 *__restrict y) {
  SNK_LOOP
  for (int i = 0; i < NV; i++) {
    const VB rh = aie::load_v<32>(r);
    r += 32;
    const VB rl = aie::load_v<32>(r);
    r += 32;
    const VB ph = aie::load_v<32>(p);
    p += 32;
    const VB pl = aie::load_v<32>(p);
    p += 32;
    const AC v = aie::mac(aie::mac(aie::mul(rh, ph), rh, pl), rl, ph);
    const VB vh = v.to_vector<bfloat16>();
    const VB vl = aie::sub(v, vh).to_vector<bfloat16>();
    const AC o = aie::mac(aie::mac(aie::mac(acc_of(aie::load_v<32>(x)), vh, vh), vh, vl), vh, vl);
    x += 32;
    aie::store_v(y, o.to_vector<bfloat16>());
    y += 32;
  }
}

// snake of one element, all of one row; row is the row's place among the column's
static __attribute__((noinline)) void snake_el(const bfloat16 *__restrict x, bfloat16 *__restrict y, int row) {
  const float *__restrict e = rec + row * REC;
  const bfloat16 *__restrict b = (const bfloat16 *)e;             // alpha / pi hi, lo, c3, 0; then c0, c1, c2
  if (row != k_row) {
    for (int j = 0; j < 3; j++) {
      const VF v = aie::broadcast<float, 32>(e[2 + j]);
      aie::store_v(kc[j], v);
    }
    k_row = row;
  }
  const bfloat16 a_hi = b[0], a_lo = b[1], c3 = b[2];
  for (int i = 0; i < EL; i += NV * 32) {
    snk_r(x + i, tr, kc[0], a_hi, a_lo);
    snk_u(tr, tu);
    snk_p1(tu, tp, kc[0], c3);
    snk_p0(tu, tp, tp, kc[0]);
    snk_y(x + i, tr, tp, y + i);
  }
}

// y = a + nearest(b): b holds the element's own pixels (ts 1), or its first half (ts 2)
static __attribute__((noinline)) void sum_el(const bfloat16 *__restrict a, const bfloat16 *__restrict b,
                                             bfloat16 *__restrict y, int C, int ts) {
  if (ts == 1) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(EL / 32)
    for (int i = 0; i < EL / 32; i++) {
      aie::store_v(y, aie::add(acc_of(aie::load_v<32>(a)), aie::load_v<32>(b)).to_vector<bfloat16>());
      a += 32;
      b += 32;
      y += 32;
    }
    return;
  }
  for (int p = 0; p < EL / C; p++) {
    const bfloat16 *__restrict bp = b + (p >> 1) * C;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(4)
    for (int i = 0; i < C / 32; i++) {
      aie::store_v(y, aie::add(acc_of(aie::load_v<32>(a)), aie::load_v<32>(bp)).to_vector<bfloat16>());
      a += 32;
      bp += 32;
      y += 32;
    }
  }
}

extern "C" {

// Start of every dispatch (the core resets to floor rounding).
void snk_begin(int32_t *__restrict rtp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  at_el = 0;
  at_row = 0;
  k_row = -1;
  const VF n = aie::broadcast<float, 32>(192.0f);
  aie::store_v(kc[3], n);
}

void snk_param(bfloat16 *__restrict e, int32_t *__restrict rtp) {
  const float *__restrict p = (const float *)e;
  for (int i = 0; i < SNK_ROWS * REC; i += 16)
    aie::store_v(rec + i, aie::load_v<16>(p + i));
}

// the elements come row by row, R_EPR of a row to each core of a column
void snk_snake(bfloat16 *__restrict x, bfloat16 *__restrict y, int32_t *__restrict rtp) {
  snake_el(x, y, at_row);
  if (++at_el == rtp[R_EPR]) {
    at_el = 0;
    at_row++;
  }
}

// a's rows come R_FS apart: the rows 0, fs, 2 fs .. of the column, then 1, fs + 1 ..; b's in order, once for each pass
void snk_upsnake(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict y, bfloat16 *__restrict z,
                 int32_t *__restrict rtp) {
  sum_el(a, b, y, rtp[R_C], rtp[R_TS]);
  snake_el(y, z, at_row);
  if (++at_el == rtp[R_EPR]) {
    at_el = 0;
    at_row += rtp[R_FS];
    if (at_row >= rtp[R_FS] * rtp[R_ROWS_B])            // the next pass
      at_row -= rtp[R_FS] * rtp[R_ROWS_B] - 1;
  }
}

void snk_upadd(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict y, int32_t *__restrict rtp) {
  sum_el(a, b, y, rtp[R_C], rtp[R_TS]);
}

}

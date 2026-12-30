//===- mm_fine.cc -----------------------------------------------*- C++ -*-===//
//
// The microkernel of dit_gemm's FINE sets (dit_gemm.py, DG_FINE=1): mm_dit.cc's quarter of the
// C tile with the two roundings gone that the host's packing cannot help.
//
//   A = Ahi + Alo   Ahi = bfp16(A) as in mm_dit.cc, Alo = bfp16(A - Ahi): 16 bits below the
//                   largest of 8 values instead of 8 (dit_conv's mm_two.cc does the same)
//   C += Ahi B + Alo B              in fp32 over the whole K walk, bf16 once at its end
//
// B stays in one bfp16 term, so what is left is the rounding of the weights.
//
// The C tile has half the rows of the plain sets' (64 x 128), so in fp32 it takes the same 32 KB:
// of every 8x8 block's four vectors two are kept in the C object, which is as large as the bf16
// tile that leaves in it, and two in a buffer beside it (rest); dit_fine_end rounds the tile in
// place. A comes in quarters of 16 rows, two rows of 8x8 blocks: converted once (a_two), then
// every pair of column blocks runs over them. B's blocks are read in the order they are used,
// [column pair][k block][column] (one stream; the core has two load fifos), which the memtile
// makes of pack.py's order: the packed weights are the plain sets'.
//
//===----------------------------------------------------------------------===//

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

constexpr int BLOCKS = DIM_M * DIM_N / 64;   // 8x8 blocks of the C tile
constexpr int HALF = 32;                     // values of a block in each of its two buffers

#ifdef MATMUL_ONLY

using Q64 = aie::block_vector<bfp16ebs8, 64>;

constexpr int M_Q = DIM_M / 4;               // rows of a quarter
constexpr int COL_A = DIM_K / 8, COL_B = DIM_N / 8;
constexpr int Q_BYTES = 72;                  // an 8x8 block of bfp16ebs8
static_assert(M_Q == 16 && COL_B % 2 == 0);

// the 8x8 identity in bfp16ebs8 (exponent byte, 8 mantissas; 64 = 1.0 at exponent 127)
alignas(64) static const uint8_t ONE_Q[2 * 64] = {
    127, 64, 0, 0, 0, 0, 0, 0, 0,   127, 0, 64, 0, 0, 0, 0, 0, 0,
    127, 0, 0, 64, 0, 0, 0, 0, 0,   127, 0, 0, 0, 64, 0, 0, 0, 0,
    127, 0, 0, 0, 0, 64, 0, 0, 0,   127, 0, 0, 0, 0, 0, 64, 0, 0,
    127, 0, 0, 0, 0, 0, 0, 64, 0,   127, 0, 0, 0, 0, 0, 0, 0, 64};

// the quarter's blocks in two terms: [k block][row][hi, lo]
alignas(64) __attribute__((section(".data"))) static uint8_t q_a[COL_A * 2 * 2 * Q_BYTES] = {0};

static __attribute__((noinline)) void a_two(const bfloat16 *__restrict a0, const bfloat16 *__restrict a1,
                                            bfp16ebs8 *__restrict q) {
  aie::block_vector_input_buffer_stream<bfp16ebs8, 64> one((const bfp16ebs8 *)ONE_Q);
  const Q64 I = one.pop();
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(q);
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int i = 0; i < COL_A; i++) {
    aie::accum<accfloat, 64> r0, r1;
    r0 = aie::load_v<64>(a0);
    a0 += 64;
    r1 = aie::load_v<64>(a1);
    a1 += 64;
    const Q64 h0 = r0.to_vector<bfp16ebs8>();
    const Q64 h1 = r1.to_vector<bfp16ebs8>();
    r0 = msc_8x8_8x8T(h0, I, r0);            // A - Ahi, exact: every sum has one term
    r1 = msc_8x8_8x8T(h1, I, r1);
    out.push(h0);
    out.push(r0.to_vector<bfp16ebs8>());
    out.push(h1);
    out.push(r1.to_vector<bfp16ebs8>());
  }
}

static inline __attribute__((always_inline)) void load(aie::accum<accfloat, 64> &a, const float *c, const float *r) {
  a.from_vector(aie::concat(aie::load_v<HALF>(c), aie::load_v<HALF>(r)));
}

static inline __attribute__((always_inline)) void store(const aie::accum<accfloat, 64> &a, float *c, float *r) {
  const aie::vector<float, 64> v = a.template to_vector<float>();
  aie::store_v(c, v.template extract<HALF>(0));
  aie::store_v(r, v.template extract<HALF>(1));
}

// a 2x2 block of C over the K step: the rows' blocks at c0 / r0 and c1 / r1, two column blocks each
static __attribute__((noinline)) void mac_2x2(const bfp16ebs8 *__restrict qa, const bfp16ebs8 *__restrict qb,
                                              float *__restrict c0, float *__restrict r0, float *__restrict c1,
                                              float *__restrict r1) {
  aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sa(qa), sb(qb);
  aie::accum<accfloat, 64> c00, c01, c10, c11;
  load(c00, c0, r0);
  load(c01, c0 + HALF, r0 + HALF);
  load(c10, c1, r1);
  load(c11, c1 + HALF, r1 + HALF);
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int i = 0; i < COL_A; i++) {
    const Q64 a0h = sa.pop(), a0l = sa.pop(), a1h = sa.pop(), a1l = sa.pop();
    const Q64 b0 = sb.pop(), b1 = sb.pop();
    c00 = mac_8x8_8x8T(a0h, b0, c00);
    c10 = mac_8x8_8x8T(a1h, b0, c10);
    c01 = mac_8x8_8x8T(a0h, b1, c01);
    c11 = mac_8x8_8x8T(a1h, b1, c11);
    c00 = mac_8x8_8x8T(a0l, b0, c00);
    c10 = mac_8x8_8x8T(a1l, b0, c10);
    c01 = mac_8x8_8x8T(a0l, b1, c01);
    c11 = mac_8x8_8x8T(a1l, b1, c11);
  }
  store(c00, c0, r0);
  store(c01, c0 + HALF, r0 + HALF);
  store(c10, c1, r1);
  store(c11, c1 + HALF, r1 + HALF);
}

extern "C" {

// the quarter of C the next call adds to (mm_dit.cc: in .data, reset by dit_fine_zero)
__attribute__((section(".data"))) int oflm_dit_quarter = 0;

void dit_matmul_quarter(bfloat16 *__restrict pA, bfp16ebs8 *__restrict pB, bfloat16 *__restrict pC, float *__restrict pR) {
  const int at = oflm_dit_quarter * M_Q * DIM_N / 2;
  oflm_dit_quarter = (oflm_dit_quarter + 1) & 3;
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  a_two(pA, pA + COL_A * 64, (bfp16ebs8 *)q_a);
  float *c = (float *)pC + at, *r = pR + at;
  for (int j = 0; j < COL_B; j += 2)
    mac_2x2((const bfp16ebs8 *)q_a, (const bfp16ebs8 *)((const uint8_t *)pB + j * COL_A * Q_BYTES), c + j * HALF,
            r + j * HALF, c + (COL_B + j) * HALF, r + (COL_B + j) * HALF);
  aie::set_rounding(saved);
}

}

#endif

#ifdef ZERO_ONLY

extern "C" {

extern int oflm_dit_quarter;

void dit_fine_zero(bfloat16 *__restrict c, float *__restrict rest) {
  oflm_dit_quarter = 0;
  const aie::vector<float, HALF> zeros = aie::zeros<float, HALF>();
  float *__restrict f = (float *)c;
  for (int b = 0; b < BLOCKS; b++) {
    aie::store_v(f + b * HALF, zeros);
    aie::store_v(rest + b * HALF, zeros);
  }
}

// the finished sums to bf16, in place: a block's 64 values take the bytes of its first half
void dit_fine_end(bfloat16 *c, float *__restrict rest) {
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int b = 0; b < BLOCKS; b++) {
    aie::accum<accfloat, 64> s;
    s.from_vector(aie::concat(aie::load_v<HALF>((const float *)(c + b * 64)), aie::load_v<HALF>(rest + b * HALF)));
    aie::store_v(c + b * 64, s.to_vector<bfloat16>());
  }
  aie::set_rounding(saved);
}

}

#endif

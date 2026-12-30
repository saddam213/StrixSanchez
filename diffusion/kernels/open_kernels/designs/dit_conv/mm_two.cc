//===- mm_two.cc ------------------------------------------------*- C++ -*-===//
//
// The microkernel of dit_conv's TWO sets (dit_conv.py "two"): mm_dit.cc's quarter of the C tile
// with A and B in two bfp16 terms each, for convs whose input must stay as good as bf16.
//
//   A = Ahi + Alo   Ahi = bfp16(A) as in mm_dit.cc, Alo = bfp16(A - Ahi): the first conversion
//                   keeps 8 bits below the largest of 8 channels, the two together 16
//   B = Bhi + Blo   the same split, made by the packer (conv_pack.py)
//   C += Ahi Bhi + Alo Bhi + Ahi Blo    (Alo Blo is 2^-16 of it and left out), C in fp32
//
// A - Ahi is computed as A - Ahi I in the fp32 accumulator (I the identity: each sum has one
// term, so the product and the difference are exact).
//
// A quarter is 4 rows of 8x8 blocks: two rows at a time are converted once (q_a), then every
// pair of column blocks runs over them. One stream each for A and B (the core has two load
// fifos), so B's blocks are in the order they are used: [column pair][k block][column][hi, lo].
// Peano pipelines both loops: 12 cycles a pair of A blocks, 12 a K step of a 2x2 block (its 12
// MACs). A quarter is about 950 cycles for 32 output channels; its A takes 1024 to arrive.
//
//===----------------------------------------------------------------------===//

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

using Q64 = aie::block_vector<bfp16ebs8, 64>;

constexpr int M_Q = DIM_M / 4;          // pixels of a quarter
constexpr int ROW_A = M_Q / 8, COL_A = DIM_K / 8, COL_B = DIM_N / 8;
constexpr int Q_BYTES = 72;             // an 8x8 block of bfp16ebs8
static_assert(ROW_A % 2 == 0 && COL_B % 2 == 0);

// the 8x8 identity in bfp16ebs8 (exponent byte, 8 mantissas; 64 = 1.0 at exponent 127)
alignas(64) static const uint8_t ONE_Q[2 * 64] = {
    127, 64, 0, 0, 0, 0, 0, 0, 0,   127, 0, 64, 0, 0, 0, 0, 0, 0,
    127, 0, 0, 64, 0, 0, 0, 0, 0,   127, 0, 0, 0, 64, 0, 0, 0, 0,
    127, 0, 0, 0, 0, 64, 0, 0, 0,   127, 0, 0, 0, 0, 0, 64, 0, 0,
    127, 0, 0, 0, 0, 0, 0, 64, 0,   127, 0, 0, 0, 0, 0, 0, 0, 64};

// two rows of A's blocks in two terms: [k block][row][hi, lo]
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
    r0 = msc_8x8_8x8T(h0, I, r0);
    r1 = msc_8x8_8x8T(h1, I, r1);
    out.push(h0);
    out.push(r0.to_vector<bfp16ebs8>());
    out.push(h1);
    out.push(r1.to_vector<bfp16ebs8>());
  }
}

// a 2x2 block of C (rows c0, c1; two column blocks each) over the K step
static __attribute__((noinline)) void mac_2x2(const bfp16ebs8 *__restrict qa, const bfp16ebs8 *__restrict qb,
                                              float *__restrict c0, float *__restrict c1) {
  aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sa(qa), sb(qb);
  aie::accum<accfloat, 64> c00, c01, c10, c11;
  c00.from_vector(aie::load_v<64>(c0));
  c01.from_vector(aie::load_v<64>(c0 + 64));
  c10.from_vector(aie::load_v<64>(c1));
  c11.from_vector(aie::load_v<64>(c1 + 64));
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int i = 0; i < COL_A; i++) {
    const Q64 a0h = sa.pop(), a0l = sa.pop(), a1h = sa.pop(), a1l = sa.pop();
    const Q64 b0h = sb.pop(), b0l = sb.pop(), b1h = sb.pop(), b1l = sb.pop();
    c00 = mac_8x8_8x8T(a0h, b0h, c00);
    c10 = mac_8x8_8x8T(a1h, b0h, c10);
    c01 = mac_8x8_8x8T(a0h, b1h, c01);
    c11 = mac_8x8_8x8T(a1h, b1h, c11);
    c00 = mac_8x8_8x8T(a0l, b0h, c00);
    c10 = mac_8x8_8x8T(a1l, b0h, c10);
    c01 = mac_8x8_8x8T(a0l, b1h, c01);
    c11 = mac_8x8_8x8T(a1l, b1h, c11);
    c00 = mac_8x8_8x8T(a0h, b0l, c00);
    c10 = mac_8x8_8x8T(a1h, b0l, c10);
    c01 = mac_8x8_8x8T(a0h, b1l, c01);
    c11 = mac_8x8_8x8T(a1h, b1l, c11);
  }
  aie::store_v(c0, c00.template to_vector<float>());
  aie::store_v(c0 + 64, c01.template to_vector<float>());
  aie::store_v(c1, c10.template to_vector<float>());
  aie::store_v(c1 + 64, c11.template to_vector<float>());
}

extern "C" {

// the quarter of C the next call adds to (mm_dit.cc: in .data, reset by dit_conv_bias)
__attribute__((section(".data"))) int oflm_dit_quarter = 0;

void dit_matmul_quarter(bfloat16 *__restrict pA, bfp16ebs8 *__restrict pB, float *__restrict pC) {
  float *cq = pC + oflm_dit_quarter * M_Q * DIM_N;
  oflm_dit_quarter = (oflm_dit_quarter + 1) & 3;
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int z = 0; z < ROW_A; z += 2) {
    a_two(pA + z * COL_A * 64, pA + (z + 1) * COL_A * 64, (bfp16ebs8 *)q_a);
    for (int j = 0; j < COL_B; j += 2)
      mac_2x2((const bfp16ebs8 *)q_a, (const bfp16ebs8 *)((const uint8_t *)pB + j * COL_A * 2 * Q_BYTES),
              cq + (z * COL_B + j) * 64, cq + ((z + 1) * COL_B + j) * 64);
  }
  aie::set_rounding(saved);
}

}

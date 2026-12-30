//===- conv.cc --------------------------------------------------*- C++ -*-===//
//
// dit_conv's tile prologue. The matmul is dit_gemm's (mm_dit.cc, built with
// -DMATMUL_ONLY into the same core); this file starts every output tile.
//
// dit_conv_bias: the first B object of every tile carries the tile's 128 output
// channel biases as raw bf16 in its first 256 bytes (conv_pack.py pack_conv). C starts
// as that row broadcast down all 128 pixels instead of zero, so the conv's bias
// costs no pass of its own. Also resets mm_dit.cc's quarter counter, which
// dit_gemm's zero kernel does there.
//
// C tile layout (mm_dit.cc): [quarter 4][row block 4][column block 16][8 rows][8
// columns], so every 8x8 block of column block j is bias[8j .. 8j+7] on each row.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

extern "C" {

extern int oflm_dit_quarter;

#ifdef DC_F32
// An F32 set (dit_conv.py "f32"): the bias object's first DIM_N x 4 bytes are the tile's biases
// as fp32, and C, the fp32 accumulator [row block][column block][8][8], starts as them.
void dit_conv_bias(bfloat16 *__restrict b, float *__restrict c) {
  oflm_dit_quarter = 0;
  const float *__restrict bf = (const float *)b;
  for (int j = 0; j < DIM_N / 8; j++) {
    aie::vector<float, 8> v8 = aie::load_v<8>(bf + 8 * j);
    aie::vector<float, 16> v16 = aie::concat(v8, v8);
    aie::vector<float, 32> v32 = aie::concat(v16, v16);
    for (int rb = 0; rb < DIM_M / 8; rb++) {
      aie::store_v(c + (rb * (DIM_N / 8) + j) * 64, v32);
      aie::store_v(c + (rb * (DIM_N / 8) + j) * 64 + 32, v32);
    }
  }
}

// Its epilogue, after the K walk: C rounded to bf16 once (to nearest even) into the tile the
// drain sends (the same layout), then LeakyReLU as below where RTP_ACT is 1.
void dit_conv_act(float *__restrict acc, bfloat16 *__restrict c, int *__restrict rtp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bool act = rtp[2] != 0;
  const bfloat16 hi = (bfloat16)0.2f;
  const bfloat16 lo = (bfloat16)(0.2f - float(hi));
  for (int i = 0; i < DIM_M * DIM_N; i += 32) {
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(acc + i));
    aie::vector<bfloat16, 32> v = a.to_vector<bfloat16>();
    if (act) {
      aie::vector<bfloat16, 32> s = aie::mac(aie::mul(v, hi), v, lo).to_vector<bfloat16>();
      v = aie::max(v, s);
    }
    aie::store_v(c + i, v);
  }
}
#else
void dit_conv_bias(bfloat16 *__restrict b, bfloat16 *__restrict c) {
  oflm_dit_quarter = 0;
  for (int j = 0; j < DIM_N / 8; j++) {
    aie::vector<bfloat16, 8> v8 = aie::load_v<8>(b + 8 * j);
    aie::vector<bfloat16, 16> v16 = aie::concat(v8, v8);
    aie::vector<bfloat16, 32> v32 = aie::concat(v16, v16);
    aie::vector<bfloat16, 64> blk = aie::concat(v32, v32);
    for (int rb = 0; rb < DIM_M / 8; rb++)
      aie::store_v(c + (rb * (DIM_N / 8) + j) * 64, blk);
  }
}

#endif

#if defined(DC_ACT) && !defined(DC_F32)
// A DC_ACT build (dit_conv.py: every stream of the set has "act") ends each output tile
// with this, after the K walk: LeakyReLU(0.2) of the finished bf16 C tile when the
// stream's RTP_ACT slot is 1 (ESRGAN's RRDB convs), nothing when it is 0. y = max(x,
// 0.2 x), with 0.2 x as x * hi + x * lo in fp32 (hi = bf16(0.2), lo = bf16(0.2 - hi);
// both products exact) rounded to bf16 once, to nearest even. Element-wise, so the C
// tile's blocked layout does not matter. A build without DC_ACT compiles to what it did
// before.
void dit_conv_act(bfloat16 *__restrict c, int *__restrict rtp) {
  if (rtp[2] == 0)
    return;
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 hi = (bfloat16)0.2f;
  const bfloat16 lo = (bfloat16)(0.2f - float(hi));
  for (int i = 0; i < DIM_M * DIM_N; i += 32) {
    aie::vector<bfloat16, 32> v = aie::load_v<32>(c + i);
    aie::vector<bfloat16, 32> s = aie::mac(aie::mul(v, hi), v, lo).to_vector<bfloat16>();
    aie::store_v(c + i, aie::max(v, s));
  }
}
#endif

}

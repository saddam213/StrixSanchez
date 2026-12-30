//===- fa_dit.cc ----------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: MIT
// Copyright (C) 2025, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Flash-attention compute kernels for dit_fa (dit_fa.py). The arithmetic --
// the 8x8x8 mmul loop, the row max, exp(G - u), the rescale exponential and
// the fp32 running sum -- is attn_npu2.cc's, as vendored in
// ../whisper_fa/attn_npu2.cc (Xilinx/mlir-air e91630a,
// programming_examples/flash_attention/kernel_fusion_based, MIT; see
// open_kernels/PROVENANCE.md), with that file's Whisper changes (fp32 running
// sum, software exp2 for the rescale factor, round-to-nearest-even).
//
// What is different here, and why:
//
//   - The head dimension is split into DC-wide chunks inside the core.
//     Q is captured once per pass as NDCH chunks, K and V arrive as
//     [LKP, DC] pieces and each piece is one mmul call; the output
//     accumulator is the whole [TQ, DFULL] slab. At d = 128 the unchunked
//     tiles need ~80 KB of a 64 KB L1 (whisper_fa's own formula).
//   - No cascade. Each core walks every key for its own TQ query rows and
//     finishes its own softmax, so there is no merge; see dit_fa.py.
//   - One call per key chunk for the softmax update (softmax_step), with its
//     scratch in this file's .bss, instead of seven IRON-level calls.
//   - The mask takes the key length and the causal flag at run time
//     (apply_mask), so one xclbin serves the DiT and the text encoder.
//   - Head dim 256 (dit_fa.py DF_DFULL=256, FA_PIPE): the kernels at the end of
//     this file, on bfp16 operands kept in L1 (see there). The head-dim-128
//     build compiles none of them.
//   - A banded (sliding-window) mask, |i - j| <= window, the window a runtime
//     parameter (dit_fa.py DF_WIN, FA_WIN: mask_band and win_chunk0). A build
//     without FA_WIN compiles none of it.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

// Compile-time shape (dit_fa.py passes FA_*; bare names like DC collide with
// aie_api identifiers when given as -D macros).
#ifndef FA_TQ
#define FA_TQ 32 // query rows per core
#endif
#ifndef FA_LKP
#define FA_LKP 64 // keys per chunk
#endif
#ifndef FA_DC
#define FA_DC 64 // head-dim chunk: the K/V/Q piece one mmul call consumes
#endif
#ifndef FA_DFULL
#define FA_DFULL 128 // head dimension
#endif
#ifndef FA_QROWS_PASS
#define FA_QROWS_PASS 512 // query rows a group covers per pass (cores x TQ)
#endif
constexpr int TQ = FA_TQ;
constexpr int LKP = FA_LKP;
constexpr int DC = FA_DC;
constexpr int DFULL = FA_DFULL;
constexpr int QROWS_PASS = FA_QROWS_PASS;

constexpr int NDCH = DFULL / DC;
static_assert(DFULL % DC == 0, "head dim must be whole chunks");
static_assert(TQ % 32 == 0, "row loops load 32 rows at a time");
static_assert(LKP % 16 == 0 && DC % 16 == 0, "mmul 2x2 blocking");
// A Q block (two cores' rows) is the size of a K block -- they share a fifo.
static_assert(2 * TQ == LKP, "Q block must be the size of a K block");

constexpr int G_ELEMS = TQ * LKP;
constexpr int GP_ELEMS = TQ * DFULL;
constexpr int BLOCK_STRIDE = TQ * 8; // between 8-column blocks, all tiles here

// scale: log2(e) / sqrt(DFULL), applied inside the exponentials.
constexpr double sqrt_d = (DFULL == 64)    ? 8.0
                          : (DFULL == 128) ? 11.313708498984761
                          : (DFULL == 256) ? 16.0
                          : (DFULL == 512) ? 22.627416997969522
                                           : 0.0;
static_assert(sqrt_d != 0.0, "add sqrt(DFULL) for this head dim");
// exp_fix's quadratic (see there)
#define FA_EXP_C0 1.4406570f
#define FA_EXP_C1 -0.671875f
#define FA_EXP_C2 0.2275390625f
#define log2e (1.44269504089 / sqrt_d)

static inline bfloat16 bf16_lowest() {
  uint16_t u = 0xff7f;
  return *(bfloat16 *)&u;
}
static inline bfloat16 bf16_neg_inf() {
  uint16_t u = 0xff80;
  return *(bfloat16 *)&u;
}

// attn_npu2.cc's matmul_vectorized_2x2_mmul, unchanged. A and C are 8x8-block
// column-major ([col block][row block][8][8]); B is K (transpose_b, blocks
// [k block][n block]) or V (blocks [n block][k block]).
template <typename T_in, typename T_out, unsigned rowA, unsigned colA,
          unsigned colB, unsigned r, unsigned s, unsigned t, bool transpose_b>
static inline void matmul_2x2(const T_in *__restrict pA,
                              const T_in *__restrict pB, T_out *__restrict pC) {
  using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;
  for (unsigned z = 0; z < rowA; z += 2)
    chess_prepare_for_pipelining chess_loop_range(2, ) {
      T_out *__restrict pC1 = pC + (z)*MMUL::size_C;
      T_out *__restrict pC2 = pC + ((z + 1)) * MMUL::size_C;
      for (unsigned j = 0; j < colB; j += 2) {
        const T_in *__restrict pA1 = pA + (z)*MMUL::size_A;
        const T_in *__restrict pA2 = pA + ((z + 1)) * MMUL::size_A;
        const T_in *__restrict pB1 = pB + (j)*colA * MMUL::size_B;
        const T_in *__restrict pB2 = pB + (j + 1) * colA * MMUL::size_B;
        aie::vector<T_out, MMUL::size_C> acc_C00 = aie::load_v<MMUL::size_C>(pC1);
        aie::vector<T_out, MMUL::size_C> acc_C01 =
            aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C * rowA);
        aie::vector<T_out, MMUL::size_C> acc_C10 = aie::load_v<MMUL::size_C>(pC2);
        aie::vector<T_out, MMUL::size_C> acc_C11 =
            aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C * rowA);
        MMUL C00(acc_C00);
        MMUL C01(acc_C01);
        MMUL C10(acc_C10);
        MMUL C11(acc_C11);
        for (unsigned i = 0; i < colA; ++i) {
          aie::vector<T_in, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pA1);
          pA1 += rowA * MMUL::size_A;
          aie::vector<T_in, MMUL::size_A> A1 = aie::load_v<MMUL::size_A>(pA2);
          pA2 += rowA * MMUL::size_A;
          aie::vector<T_in, MMUL::size_B> B0, B1;
          if constexpr (transpose_b) {
            const T_in *__restrict pBk0 = pB + (i * colB + j) * MMUL::size_B;
            const T_in *__restrict pBk1 = pB + (i * colB + (j + 1)) * MMUL::size_B;
            B0 = aie::transpose(aie::load_v<MMUL::size_B>(pBk0), t, s);
            B1 = aie::transpose(aie::load_v<MMUL::size_B>(pBk1), t, s);
          } else {
            B0 = aie::load_v<MMUL::size_B>(pB1);
            B1 = aie::load_v<MMUL::size_B>(pB2);
          }
          pB1 += MMUL::size_B;
          pB2 += MMUL::size_B;
          C00.mac(A0, B0);
          C01.mac(A0, B1);
          C10.mac(A1, B0);
          C11.mac(A1, B1);
        }
        aie::store_v(pC1, C00.template to_vector<T_out>());
        pC1 += MMUL::size_C * rowA;
        aie::store_v(pC1, C01.template to_vector<T_out>());
        pC1 += MMUL::size_C * rowA;
        aie::store_v(pC2, C10.template to_vector<T_out>());
        pC2 += MMUL::size_C * rowA;
        aie::store_v(pC2, C11.template to_vector<T_out>());
        pC2 += MMUL::size_C * rowA;
      }
    }
}

// attn_npu2.cc's exp2f_poly16 (from mlir-aie aie_kernels/aie2p/exp2f_vec.cc,
// Apache-2.0 WITH LLVM-exception): aie::exp2<float> does not exist on aie2p,
// and the bf16 LUT is 6-49% off on the rescale factor's domain.
static __attribute__((noinline)) aie::vector<float, 16>
exp2f_poly16(aie::vector<float, 16> x) {
  constexpr int N = 16;
  x = aie::max(x, aie::broadcast<float, N>(-111.0f));
  aie::mask<N> overflow = aie::ge(x, aie::broadcast<float, N>(128.0f));
  x = aie::min(x, aie::broadcast<float, N>(127.999f));
  aie::vector<int32_t, N> ki = aie::to_fixed<int32_t>(x);
  aie::vector<float, N> kf = aie::to_float<float>(ki);
  aie::vector<int32_t, N> one = aie::broadcast<int32_t, N>(1);
  aie::vector<int32_t, N> zero = aie::broadcast<int32_t, N>(0);
  ki = aie::sub(ki, aie::select(zero, one, aie::lt(x, kf)));
  aie::vector<float, N> f = aie::sub(x, aie::to_float<float>(ki));
  aie::vector<float, N> p = aie::broadcast<float, N>(0.0013333558f);
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, N>(0.0096181291f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, N>(0.0555041087f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, N>(0.2402265069f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, N>(0.6931471805f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, N>(1.0f));
  aie::vector<int32_t, N> ebits =
      aie::upshift(aie::add(ki, aie::broadcast<int32_t, N>(127)), 23);
  aie::vector<float, N> p2k = ebits.template cast_to<float>();
  aie::vector<float, N> result = aie::mul(p, p2k).to_vector<float>();
  aie::vector<int32_t, N> pos_inf_bits = aie::broadcast<int32_t, N>(0x7f800000);
  aie::vector<float, N> pos_inf = pos_inf_bits.template cast_to<float>();
  return aie::select(result, pos_inf, overflow);
}

// Row max of G ([TQ, LKP], 8x8-block column-major) into out[TQ].
static inline void row_max(const bfloat16 *__restrict in, bfloat16 *__restrict out) {
  constexpr int col_blocks = LKP / 8;
  constexpr int row_blocks = TQ / 8;
  aie::vector<bfloat16, 64> lowest_vec = aie::broadcast<bfloat16, 64>(bf16_lowest());
  for (int rb = 0; rb < row_blocks; rb++) {
    const bfloat16 *__restrict p = in + rb * 64;
    aie::vector<bfloat16, 64> m = lowest_vec;
    for (int cb = 0; cb < col_blocks; cb++)
      chess_prepare_for_pipelining chess_loop_range(8, ) {
        m = aie::max(m, aie::load_v<64>(p + cb * BLOCK_STRIDE));
      }
    aie::vector<bfloat16, 64> t = aie::transpose(m, 8, 8);
    aie::vector<bfloat16, 32> a = aie::max(t.extract<32>(0), t.extract<32>(1));
    aie::vector<bfloat16, 16> b = aie::max(a.extract<16>(0), a.extract<16>(1));
    aie::vector<bfloat16, 8> c = aie::max(b.extract<8>(0), b.extract<8>(1));
    aie::store_v(out + rb * 8, c);
  }
}

// Replicate each of 32 per-row values 8 times, in the 4-row x 8-lane groups a
// 32-lane load of an 8x8 block covers: rep[g*32 + row_in_group*8 + lane].
static inline void replicate_rows32(const bfloat16 *__restrict v32,
                                    bfloat16 *__restrict rep) {
  using V = aie::vector<bfloat16, 32>;
  V uv = aie::load_v<32>(v32);
  auto z1 = aie::interleave_zip(uv, uv, 1);
  auto z2a = aie::interleave_zip(z1.first, z1.first, 2);
  auto z2b = aie::interleave_zip(z1.second, z1.second, 2);
  auto z3a = aie::interleave_zip(z2a.first, z2a.first, 4);
  auto z3b = aie::interleave_zip(z2a.second, z2a.second, 4);
  auto z3c = aie::interleave_zip(z2b.first, z2b.first, 4);
  auto z3d = aie::interleave_zip(z2b.second, z2b.second, 4);
  aie::store_v(rep + 0, z3a.first);
  aie::store_v(rep + 32, z3a.second);
  aie::store_v(rep + 64, z3b.first);
  aie::store_v(rep + 96, z3b.second);
  aie::store_v(rep + 128, z3c.first);
  aie::store_v(rep + 160, z3c.second);
  aie::store_v(rep + 192, z3d.first);
  aie::store_v(rep + 224, z3d.second);
}

#ifndef FA_EXP_FIX
#define FA_EXP_FIX 0
#endif

// The hardware exp2 (aie::exp2<bfloat16>) returns 2^n * (1 + f), f the input's
// fraction truncated to 7 bits: a linear mantissa, +3.8% mean / +6.1% worst
// (utilities/aie-probes/exp2_probe.py). FA_EXP_FIX multiplies by h(1 + f) ~
// 2^(f + 1/256) / (1 + f), a quadratic in the returned mantissa: rms error 3e-3
// on [-2, 0]. Coefficients: fa_emul.py's EXP_FIX (bf16 c1/c2, fp32 c0).
static inline __attribute__((always_inline)) aie::vector<bfloat16, 32>
exp_fix(aie::vector<bfloat16, 32> y) {
  aie::vector<int16_t, 32> yi = y.template cast_to<int16_t>();
  aie::vector<int16_t, 32> mi =
      aie::bit_or(aie::bit_and(yi, aie::broadcast<int16_t, 32>(0x007F)),
                  aie::broadcast<int16_t, 32>(0x3F80));
  aie::vector<bfloat16, 32> m = mi.template cast_to<bfloat16>();
  aie::vector<bfloat16, 32> m2 = aie::mul(m, m).template to_vector<bfloat16>();
  aie::accum<accfloat, 32> h;
  h.from_vector(aie::broadcast<float, 32>(FA_EXP_C0));
  h = aie::mac(h, m, aie::broadcast<bfloat16, 32>((bfloat16)FA_EXP_C1));
  h = aie::mac(h, m2, aie::broadcast<bfloat16, 32>((bfloat16)FA_EXP_C2));
  return aie::mul(y, h.template to_vector<bfloat16>()).template to_vector<bfloat16>();
}

// G = exp2(G*c - m*c) in place for one 4-row group (n 8-column blocks); nuc =
// the group's -m*c, replicated per lane (32 floats: rows x 8). The argument is
// formed in fp32 (c split into bf16 hi + lo), so neither c nor G - m is rounded
// to bf16.
template <int n>
static inline __attribute__((always_inline)) void
exp_cols(bfloat16 *__restrict p, const float *__restrict nuc,
         aie::vector<bfloat16, 16> sc_hi, aie::vector<bfloat16, 16> sc_lo) {
  using V = aie::vector<bfloat16, 32>;
  const aie::vector<float, 16> nu0 = aie::load_v<16>(nuc);
  const aie::vector<float, 16> nu1 = aie::load_v<16>(nuc + 16);
  V v[n];
#pragma clang loop unroll(full)
  for (int cb = 0; cb < n; cb++)
    v[cb] = aie::load_v<32>(p + cb * BLOCK_STRIDE);
#pragma clang loop unroll(full)
  for (int cb = 0; cb < n; cb++) {
    aie::vector<bfloat16, 16> lo = v[cb].template extract<16>(0);
    aie::vector<bfloat16, 16> hi = v[cb].template extract<16>(1);
    aie::accum<accfloat, 16> a0, a1;
    a0.from_vector(nu0);
    a1.from_vector(nu1);
    a0 = aie::mac(aie::mac(a0, lo, sc_hi), lo, sc_lo);
    a1 = aie::mac(aie::mac(a1, hi, sc_hi), hi, sc_lo);
    V d;
    d.insert(0, aie::exp2<bfloat16>(a0.to_vector<float>()));
    d.insert(1, aie::exp2<bfloat16>(a1.to_vector<float>()));
#if FA_EXP_FIX
    d = exp_fix(d);
#endif
    v[cb] = d;
  }
#pragma clang loop unroll(full)
  for (int cb = 0; cb < n; cb++)
    aie::store_v(p + cb * BLOCK_STRIDE, v[cb]);
}

// Multiply 32 rows of a block-column-major tile with TQ rows and ncols columns
// by rep's per-row factors (replicate_rows32).
template <int ncols>
static inline void scale_rows(bfloat16 *__restrict x, const bfloat16 *__restrict rep) {
  using V = aie::vector<bfloat16, 32>;
  constexpr int col_blocks = ncols / 8;
  constexpr int chunk = col_blocks < 8 ? col_blocks : 8;
  static_assert(col_blocks % chunk == 0);
  for (int gi = 0; gi < 8; gi++) {
    V rv = aie::load_v<32>(rep + gi * 32);
    bfloat16 *__restrict p = x + gi * 32;
#pragma clang loop unroll(disable)
    for (int c0 = 0; c0 < col_blocks; c0 += chunk) {
      V v[chunk];
#pragma clang loop unroll(full)
      for (int cb = 0; cb < chunk; cb++)
        v[cb] = aie::load_v<32>(p + (c0 + cb) * BLOCK_STRIDE);
#pragma clang loop unroll(full)
      for (int cb = 0; cb < chunk; cb++)
        v[cb] = aie::mul(v[cb], rv).template to_vector<bfloat16>();
#pragma clang loop unroll(full)
      for (int cb = 0; cb < chunk; cb++)
        aie::store_v(p + (c0 + cb) * BLOCK_STRIDE, v[cb]);
    }
  }
}

// Per-row values are kept "replicated": row r's value in lanes r*8 .. r*8+7, the
// layout of an 8-column mmul tile and of replicate_rows32's table.
alignas(64) static bfloat16 s_rep[TQ * 8];   // scratch: a per-row bf16 value, replicated
alignas(64) static float s_nuc[TQ * 8];      // -m*c, replicated (exp argument offset)
alignas(64) static bfloat16 s_newmax[TQ];
alignas(64) static bfloat16 s_resc[TQ];

// Lazy rescale: the reference max m moves only when a row's chunk max exceeds it
// by more than TAU (log2 units), so P = exp2((s - m)c) <= 2^TAU (bf16 O and fp32 l
// have the range; bfp16's shared exponent is relative) and the O / l rescale runs on
// a handful of chunks per pass, not all. The rescale's frequency depends on the data:
// on wide score spreads (make_test.py --qk-scale 2-3) TAU 8 ran ~20% slower and TAU 32
// doesn't. klein's real scores rarely rescale at either (<1% of tile-chunk pairs at
// TAU 8, utilities/dit-chain/attn_rescales.py), so for klein the change is small.
#ifndef FA_TAU
#define FA_TAU 32
#endif
constexpr float TAU = float(FA_TAU);

// The exp2 argument is G*(hi + lo) - m*c: G times c split in bf16 hi + lo, m times c in fp32.
// hi + lo is c to 16 bits (a relative 2.1e-6 off at head dim 128), so a row's own maximum gets
// 2.1e-6 m c instead of 0, which is past exp2's range (128) from scores of 4.9e8 on: P is inf,
// O / l NaN. Every score of a row has the same offset, so below that it cancels in O / l. A
// build with FA_EXP_MATCH (dit_fa.py DF_EXP_MATCH, the FLUX.1 VAE's mid attention, whose
// scores reach 5e8) forms m*c with hi + lo too (exact in fp32: m is bf16), so the maximum's
// argument is 0; no instruction is added.
#ifndef FA_EXP_MATCH
#define FA_EXP_MATCH 0
#endif

// l += rowsum(P) on the MAC array: P [TQ, LKP] @ ones [LKP, 8], fp32 out, into the
// replicated l. The mmul sees P in bfp16 exactly as pv's does, so l normalises the
// weights O was actually built from.
static inline void rowsum_mmul(const bfloat16 *__restrict g, float *__restrict l) {
  using MMUL = aie::mmul<8, 8, 8, bfloat16, bfloat16, accauto>;
  const aie::vector<bfloat16, 64> ones = aie::broadcast<bfloat16, 64>((bfloat16)1.0f);
  for (int z = 0; z < TQ / 8; z++) {
    MMUL C;
    C.mul(aie::load_v<64>(g + z * 64), ones);
    for (int i = 1; i < LKP / 8; i++)
      C.mac(aie::load_v<64>(g + (z + i * (TQ / 8)) * 64), ones);
    aie::vector<float, 64> sv = C.template to_vector<float>();
    float *__restrict pl = l + z * 64;
    for (int j = 0; j < 64; j += 16)
      aie::store_v(pl + j, aie::add(aie::load_v<16>(pl + j), sv.extract<16>(j / 16)));
  }
}

// dst[i] (fp32) = bf16 src[i] * k, n values.
static inline void widen_scale(const bfloat16 *__restrict src, float *__restrict dst,
                               float k, int n) {
  for (int i = 0; i < n; i += 16) {
    aie::accum<accfloat, 16> a;
    a.from_vector(aie::load_v<16>(src + i));
    aie::store_v(dst + i,
                 aie::mul(a.template to_vector<float>(), k).template to_vector<float>());
  }
}

extern "C" {

#define SET_ROUNDING() ::aie::set_rounding(::aie::rounding_mode::conv_even)

// Q capture. A Q block is two cores' TQ rows x DFULL; the memtile emits it as
// NDCH [2*TQ, DC] chunks in mmul order, [DC/8][2*TQ/8][8][8], so chunk `dch`
// holds this core's rows (sub = 0 or 1 of the pair) as TQ/8-block runs, one
// per 8-column block. The matmul wants [dch][cb][rb][8][8].
void capture_q(bfloat16 *__restrict src, bfloat16 *__restrict dst, int32_t dch,
               int32_t sub) {
  SET_ROUNDING();
  constexpr int RUN = TQ * 8;
  for (int cb = 0; cb < DC / 8; cb++) {
    const bfloat16 *__restrict ps = src + (cb * 2 + sub) * RUN;
    bfloat16 *__restrict pd = dst + dch * (TQ * DC) + cb * RUN;
    for (int j = 0; j < RUN; j += 32)
      aie::store_v(pd + j, aie::load_v<32>(ps + j));
  }
}

// Start of a pass: zero the output accumulator, reset the running max/sum.
// sp = l, replicated ([TQ * 8] fp32).
void pass_init(bfloat16 *__restrict gp, bfloat16 *__restrict up, float *__restrict sp) {
  SET_ROUNDING();
  aie::vector<bfloat16, 32> z = aie::zeros<bfloat16, 32>();
  for (int i = 0; i < GP_ELEMS; i += 32)
    aie::store_v(gp + i, z);
#ifdef FA_WIN
  // m starts finite: a row whose keys are all masked so far (a band starts past the first
  // chunks) keeps m = -1e30 through a rescale its tile's other rows set off, so its masked
  // G*c - m*c stays hugely negative (P = 0). From lowest, G*c - m*c would be lowest times
  // the rounding error of c's bf16 split, whose sign depends on the head dim.
  aie::vector<bfloat16, 32> lo = aie::broadcast<bfloat16, 32>((bfloat16)-1e30f);
#else
  aie::vector<bfloat16, 32> lo = aie::broadcast<bfloat16, 32>(bf16_lowest());
#endif
  for (int i = 0; i < TQ; i += 32)
    aie::store_v(up + i, lo);
  aie::vector<float, 16> zf = aie::zeros<float, 16>();
  for (int i = 0; i < TQ * 8; i += 16)
    aie::store_v(sp + i, zf);
}

void zero_g(bfloat16 *__restrict g) {
  SET_ROUNDING();
  aie::vector<bfloat16, 32> z = aie::zeros<bfloat16, 32>();
  for (int i = 0; i < G_ELEMS; i += 32)
    aie::store_v(g + i, z);
}

// G += Q[:, chunk c] @ K_piece^T  (K piece [LKP, DC])
void qk(bfloat16 *q, bfloat16 *k, bfloat16 *g, int32_t c) {
  SET_ROUNDING();
  matmul_2x2<bfloat16, bfloat16, TQ / 8, DC / 8, LKP / 8, 8, 8, 8, true>(
      q + c * (TQ * DC), k, g);
}

// O[:, chunk c] += P @ V_piece  (V piece [LKP, DC])
void pv(bfloat16 *g, bfloat16 *v, bfloat16 *gp, int32_t c) {
  SET_ROUNDING();
  matmul_2x2<bfloat16, bfloat16, TQ / 8, LKP / 8, DC / 8, 8, 8, 8, false>(
      g, v, gp + c * (TQ * DC));
}

#ifdef FA_GAP
// A build with FA_GAP (dit_fa.py DF_GAP, FLUX.3's family) also masks the keys in
// [gap_lo, gap_hi) = [rtp[6], rtp[7]) for every row: its joint sequence is [text
// window | the rest of the 512 text rows | image], and the rows between the window
// and the image are no tokens. Done before apply_mask's own bounds, which only
// mask more. A whole 8-column block of G is TQ x 8 contiguous values.
static inline void mask_gap(bfloat16 *__restrict g, int32_t lo, int32_t hi, int32_t col0) {
  int32_t j0 = lo - col0, j1 = hi - col0;
  if (j0 < 0)
    j0 = 0;
  if (j1 > LKP)
    j1 = LKP;
  if (j0 >= j1)
    return;
  const bfloat16 ninf = bf16_lowest();
  const aie::vector<bfloat16, 32> v = aie::broadcast<bfloat16, 32>(ninf);
  for (int32_t j = j0; j < j1;) {
    if (j % 8 == 0 && j + 8 <= j1) {
      bfloat16 *__restrict p = g + (j / 8) * BLOCK_STRIDE;
      for (int i = 0; i < TQ * 8; i += 32)
        aie::store_v(p + i, v);
      j += 8;
    } else {
      for (int row = 0; row < TQ; row++)
        g[(row / 8) * 64 + (row % 8) * 8 + (j / 8) * BLOCK_STRIDE + (j % 8)] = ninf;
      j++;
    }
  }
}
#endif

#ifdef FA_WIN
// A build with FA_WIN (dit_fa.py DF_WIN, ACE-Step's family) takes a window at rtp[8]
// (0: none): key j is kept for query row i when |i - j| <= window, besides valid_len
// and causal. A window stream sends each pass only the key chunks its rows' bands reach,
// the same number for every pass (rtp[2]), so chunk c of a pass is the stream's chunk
// win_chunk0 + c (dit_fa.py _win_chunks computes the same).
constexpr int RTP_WINDOW = 8;

static inline int32_t win_chunk0(const int32_t *__restrict rtp, int32_t pass) {
  const int32_t w = rtp[RTP_WINDOW];
  if (w <= 0)
    return 0;
  constexpr int32_t PER_PASS = QROWS_PASS / LKP;
  int32_t c0 = pass * PER_PASS - (w + LKP - 1) / LKP; // the chunk of the pass's row 0 - w
  const int32_t last = rtp[1] * PER_PASS - rtp[2];   // a window is self attention: lk = L
  if (c0 > last)
    c0 = last;
  return c0 < 0 ? 0 : c0;
}

// A 32-value vector of G is 4 rows x 8 keys of an 8x8 block (lane r * 8 + q), where j - i
// is the vector's own j - i plus q - r: s_dq = q - r, s_q = q.
alignas(64) static const int16_t s_dq[32] = {0,  1,  2,  3, 4, 5, 6, 7, -1, 0,  1,  2, 3, 4, 5, 6,
                                             -2, -1, 0,  1, 2, 3, 4, 5, -3, -2, -1, 0, 1, 2, 3, 4};
alignas(64) static const int16_t s_q[32] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                            0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};

static inline int16_t clamp16(int32_t x) { return (int16_t)(x < -16 ? -16 : (x > 16 ? 16 : x)); }

// Mask the keys of the tile (first row row0, first key col0) outside dlo <= j - i <= dhi
// or at or past vlen, a vector at a time; a tile or vector kept whole is left alone.
static void mask_band(bfloat16 *__restrict g, int32_t row0, int32_t col0, int32_t dlo,
                      int32_t dhi, int32_t vlen) {
  const int32_t dmin = col0 - (row0 + TQ - 1), dmax = col0 + LKP - 1 - row0;
  if (dmin >= dlo && dmax <= dhi && col0 + LKP <= vlen)
    return;
  const aie::vector<bfloat16, 32> ninf = aie::broadcast<bfloat16, 32>(bf16_lowest());
  if (dmax < dlo || dmin > dhi || col0 >= vlen) {
    for (int i = 0; i < G_ELEMS; i += 32)
      aie::store_v(g + i, ninf);
    return;
  }
  const aie::vector<int16_t, 32> dq = aie::load_v<32>(s_dq), q = aie::load_v<32>(s_q);
  for (int cb = 0; cb < LKP / 8; cb++) {
    const int32_t j0 = col0 + cb * 8;
    const int32_t vq = vlen - j0; // lanes with q >= vq are past valid_len
    bfloat16 *__restrict p = g + cb * BLOCK_STRIDE;
    for (int v = 0; v < TQ / 4; v++) {
      const int32_t base = j0 - (row0 + 4 * v);
      const int32_t lo = dlo - base, hi = dhi - base; // kept: lo <= q - r <= hi
      if (lo <= -3 && hi >= 7 && vq >= 8)
        continue;
      const aie::mask<32> m = aie::lt(dq, aie::broadcast<int16_t, 32>(clamp16(lo))) |
                              aie::gt(dq, aie::broadcast<int16_t, 32>(clamp16(hi))) |
                              aie::ge(q, aie::broadcast<int16_t, 32>(clamp16(vq)));
      aie::store_v(p + v * 32, aie::select(aie::load_v<32>(p + v * 32), ninf, m));
    }
  }
}
#endif

// Key mask for one chunk: column j of chunk `chunk` is masked for query row r
// of pass `pass` when j >= valid_len, or (causal) when j > r. rtp = the core's
// runtime parameters (dit_fa.py RTP_*): [.., valid_len @3, causal @4, the
// core's first row within a pass @5].
#ifdef FA_GAP
// Causal 2 (a DF_GAP build: Qwen-Image 2.1's edit prefix, qwen21_pipeline.py EDIT_NOTES) is block-causal: row r sees
// keys <= r, and a row of a reference also every key of its reference. The rows are QWEN21_EDIT_LEAD text rows, then
// rtp[7] references of rtp[6] rows each with QWEN21_EDIT_GAP text rows after each; rtp[6] / rtp[7] are no key gap then.
constexpr int32_t QWEN21_EDIT_LEAD = 8, QWEN21_EDIT_GAP = 6;
#endif

// The keys a causal row r keeps: those below this (r + 1, or its reference's end with causal 2). It never decreases
// with r.
static inline int32_t causal_bound(const int32_t *__restrict rtp, int32_t r) {
#ifdef FA_GAP
  if (rtp[4] == 2) {
    const int32_t t = rtp[6], n = rtp[7], rel = r - QWEN21_EDIT_LEAD;
    if (t > 0 && rel >= 0) {
      const int32_t per = t + QWEN21_EDIT_GAP, k = rel / per;
      if (k < n && rel - k * per < t)
        return QWEN21_EDIT_LEAD + k * per + t;
    }
  }
#endif
  return r + 1;
}

void apply_mask(bfloat16 *__restrict g, int32_t *__restrict rtp, int32_t pass,
                int32_t chunk) {
  SET_ROUNDING();
#ifdef FA_WIN
  chunk += win_chunk0(rtp, pass);
#endif
#ifdef FA_GAP
  if (rtp[4] != 2)
    mask_gap(g, rtp[6], rtp[7], chunk * LKP);
#endif
#ifdef FA_WIN
  // the band, valid_len and causal in one: kept when dlo <= j - i <= dhi and j < valid_len
  int32_t dlo = -(1 << 30), dhi = 1 << 30;
  if (rtp[RTP_WINDOW] > 0) {
    dlo = -rtp[RTP_WINDOW];
    dhi = rtp[RTP_WINDOW];
  }
  if (rtp[4] && dhi > 0)
    dhi = 0;
  mask_band(g, pass * QROWS_PASS + rtp[5], chunk * LKP, dlo, dhi, rtp[3]);
#else
  const int32_t valid_len = rtp[3];
  const int32_t causal = rtp[4];
  const int32_t row0 = pass * QROWS_PASS + rtp[5];
  const int32_t col0 = chunk * LKP;
  // Last column any row may keep; all rows keep everything up to it?
  int32_t keep_all = valid_len; // columns < keep_all kept by every row
  if (causal && causal_bound(rtp, row0) < keep_all)
    keep_all = causal_bound(rtp, row0);
  if (col0 + LKP <= keep_all)
    return;
  int32_t keep_any = valid_len; // columns >= keep_any masked for every row
  if (causal && causal_bound(rtp, row0 + TQ - 1) < keep_any)
    keep_any = causal_bound(rtp, row0 + TQ - 1);
  // bf16 lowest, not -inf: the exp argument is formed as G*c - m*c, and
  // -inf*c - m*c must stay finite (it underflows to exactly 0 in exp2).
  const bfloat16 ninf = bf16_lowest();
  if (col0 >= keep_any) {
    aie::vector<bfloat16, 32> v = aie::broadcast<bfloat16, 32>(ninf);
    for (int i = 0; i < G_ELEMS; i += 32)
      aie::store_v(g + i, v);
    return;
  }
  // Ragged: per element.
  for (int row = 0; row < TQ; row++) {
    int32_t bound = valid_len;
    if (causal && causal_bound(rtp, row0 + row) < bound)
      bound = causal_bound(rtp, row0 + row);
    bfloat16 *__restrict p = g + (row / 8) * 64 + (row % 8) * 8;
    for (int j = 0; j < LKP; j++)
      if (col0 + j >= bound)
        p[(j / 8) * BLOCK_STRIDE + (j % 8)] = ninf;
  }
#endif
}

// One key chunk of the online softmax, after G holds this chunk's scores
// (log2(e)/sqrt(d) = c is applied here, not to Q):
//   if any row's chunk max > m + TAU/c:   m' = max(m, rowmax G), r = exp2((m - m')c),
//                                         O *= r, l *= r, m = m'
//   G = exp2(G c - m c);  l += rowsum(G)
// up = m (bf16), sp = l (fp32, replicated), gp = O (bf16, [TQ, DFULL]).
void softmax_step(bfloat16 *__restrict g, bfloat16 *__restrict up,
                  float *__restrict sp, bfloat16 *__restrict gp) {
  SET_ROUNDING();
  using V = aie::vector<bfloat16, 32>;
  const float c = float(log2e);
  const bfloat16 sc_hi_s = (bfloat16)log2e;
  const bfloat16 sc_lo_s = (bfloat16)(float(log2e) - float(sc_hi_s));
#if FA_EXP_MATCH
  const float nc = -(float(sc_hi_s) + float(sc_lo_s));
#else
  const float nc = -c;
#endif
  row_max(g, s_newmax);
  bool resc = false;
  const V tau = aie::broadcast<bfloat16, 32>((bfloat16)(TAU / c));
  for (int i = 0; i < TQ; i += 32)
    resc |= !aie::gt(aie::load_v<32>(s_newmax + i),
                     aie::add(aie::load_v<32>(up + i), tau)).empty();
  if (resc) {
    for (int i = 0; i < TQ; i += 16) {
      aie::vector<bfloat16, 16> u = aie::load_v<16>(up + i);
      aie::vector<bfloat16, 16> mn = aie::max(u, aie::load_v<16>(s_newmax + i));
      aie::accum<accfloat, 16> au, am;
      au.from_vector(u);
      am.from_vector(mn);
      aie::vector<float, 16> d = aie::sub(au.to_vector<float>(), am.to_vector<float>());
      d = aie::max(d, aie::broadcast<float, 16>(-1e30f));
      aie::vector<float, 16> e = exp2f_poly16(aie::mul(d, c).template to_vector<float>());
      aie::accum<accfloat, 16> ea;
      ea.from_vector(e);
      aie::store_v(s_resc + i, ea.template to_vector<bfloat16>());
      aie::store_v(up + i, mn);
    }
    for (int rh = 0; rh < TQ / 32; rh++) {
      // O *= r and l *= r, with the same bf16 r
      replicate_rows32(s_resc + rh * 32, s_rep);
      scale_rows<DFULL>(gp + rh * 256, s_rep);
      float *__restrict pl = sp + rh * 256;
      for (int j = 0; j < 256; j += 16) {
        aie::accum<accfloat, 16> ra;
        ra.from_vector(aie::load_v<16>(s_rep + j));
        aie::store_v(pl + j, aie::mul(aie::load_v<16>(pl + j), ra.to_vector<float>())
                                 .template to_vector<float>());
      }
      // -m*c for the exponentials
      replicate_rows32(up + rh * 32, s_rep);
      widen_scale(s_rep, s_nuc + rh * 256, nc, 256);
    }
  }
  const aie::vector<bfloat16, 16> sc_hi = aie::broadcast<bfloat16, 16>(sc_hi_s);
  const aie::vector<bfloat16, 16> sc_lo = aie::broadcast<bfloat16, 16>(sc_lo_s);
  for (int gi = 0; gi < TQ / 4; gi++)
    exp_cols<LKP / 8>(g + gi * 32, s_nuc + gi * 32, sc_hi, sc_lo);
  rowsum_mmul(g, sp);
}

// End of a pass: O /= l (l replicated, so its bf16 inverse is scale_rows' table).
void finalize(float *__restrict sp, bfloat16 *__restrict gp) {
  SET_ROUNDING();
  for (int rh = 0; rh < TQ / 32; rh++) {
    for (int j = 0; j < 256; j += 16) {
      aie::accum<accfloat, 16> a;
      a.from_vector(aie::load_v<16>(sp + rh * 256 + j));
#ifdef FA_WIN
      // a row with no key in its band (past valid_len + window) has l = 0 and O = 0: O
      // stays 0 (1 / 0 would make it NaN). A row with a key has l >= 1.
      aie::store_v(s_rep + j, aie::inv(aie::max(a.template to_vector<bfloat16>(),
                                                aie::broadcast<bfloat16, 16>((bfloat16)0x1p-64f))));
#else
      aie::store_v(s_rep + j, aie::inv(a.template to_vector<bfloat16>()));
#endif
    }
    scale_rows<DFULL>(gp + rh * 256, s_rep);
  }
}

#if defined(FA_PIPE) && FA_PIPE
} // extern "C": the PIPE helpers are C++ (templates), its kernels follow in a block of their own

// The D = 256 build's matmuls (dit_fa.py PIPE). aie2p's bf16 mmul is emulated
// (AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16): for every mac, aie::mmul converts both
// 8x8 operands to bfp16 and runs the native C += A B^T (mac_8x8_8x8T, B given [n][k]),
// transposing its [k][n] B first. matmul_2x2 so converted each Q block 8 times a call
// and each K block twice, qk's transpose_b turned K's [key][d] blocks into [d][key]
// only for aie::mmul to turn them back, and at DC 32 the partial scores G went through
// bf16 memory 8 times a chunk: qk was 7 cycles a mac (2026-12-15 profile, 46 ms at 4608).
// Here:
//   - Q and P are converted once (Q per pass, P per chunk) and kept in L1 as bfp16;
//   - K reaches qk as key-block pieces, [8 keys][D] (dit_fa.py PIPE's memtile pattern),
//     so one call computes 4 whole tiles of G in registers over all D/8 d blocks: no
//     partial G in memory, G rounded to bf16 once (more accurate than 8 roundings);
//   - K's [key][d] blocks go to the native op as they are; V's are transposed once.
// pv's values and order are aie::mmul's: bit-identical to pv.
static_assert(TQ == 32, "qk_bfp / pv_bfp: a column of 4 row blocks, two row-block pairs");
constexpr int RB = TQ / 8;   // row blocks of a tile
constexpr int BFP_BYTES = 72; // a bfp16 8x8 block in memory: 64 mantissas and 8 exponents, packed
// bfp16 blocks are read with aie_api's fifo pops, so they are kept in the order the mac
// loops use them, and every stream starts on 64 bytes. Q (128 blocks): [zp][d block][rb % 2]
// for the row-block pairs zp: one stream per pair (the core has two load fifos). P (32
// blocks): [key block][rb].
using bfp_in = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using bfp_out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
constexpr int QB_PAIR = (DFULL / 8) * 2 * BFP_BYTES; // bytes of one row-block pair of Q

static inline v64bfp16ebs8 bfp_of(aie::vector<bfloat16, 64> x) {
  aie::accum<accfloat, 64> a;
  a.from_vector(x);
  return ::to_v64bfp16ebs8(a);
}

static inline aie::accum<accfloat, 64> acc_of(const bfloat16 *__restrict p) {
  aie::accum<accfloat, 64> a;
  a.from_vector(aie::load_v<64>(p));
  return a;
}

// G's column of tiles for key block j (8x8 tiles [key block][row block]: tiles (z, j) at
// (j * RB + z) * 64) = Q K_j^T, whole: qb = Q in bfp16, k = the key-block piece
// [d block][8 keys][8 d] (its [key][d] blocks are the native op's [n][k] B).
static inline void qk_bfp(const int8_t *__restrict qb, const bfloat16 *__restrict k,
                          bfloat16 *__restrict g, int j) {
  constexpr int DB = DFULL / 8;
  bfp_in q01((const bfp16ebs8 *)qb), q23((const bfp16ebs8 *)(qb + QB_PAIR));
  aie::accum<accfloat, 64> c0 = aie::zeros<accfloat, 64>(), c1 = aie::zeros<accfloat, 64>();
  aie::accum<accfloat, 64> c2 = aie::zeros<accfloat, 64>(), c3 = aie::zeros<accfloat, 64>();
  for (int i = 0; i < DB; i++)
    chess_prepare_for_pipelining chess_loop_range(DB, DB) {
      const v64bfp16ebs8 kb = bfp_of(aie::load_v<64>(k + i * 64));
      c0 = ::mac_8x8_8x8T_conf(q01.pop(), kb, c0, 0, 0, 0);
      c1 = ::mac_8x8_8x8T_conf(q01.pop(), kb, c1, 0, 0, 0);
      c2 = ::mac_8x8_8x8T_conf(q23.pop(), kb, c2, 0, 0, 0);
      c3 = ::mac_8x8_8x8T_conf(q23.pop(), kb, c3, 0, 0, 0);
    }
  bfloat16 *__restrict pc = g + j * RB * 64;
  aie::store_v(pc, c0.template to_vector<bfloat16>());
  aie::store_v(pc + 64, c1.template to_vector<bfloat16>());
  aie::store_v(pc + 128, c2.template to_vector<bfloat16>());
  aie::store_v(pc + 192, c3.template to_vector<bfloat16>());
}

// O[:, chunk dch] (8x8 blocks [d block][row block]) += P V_piece; pb = P in bfp16
// (softmax_step_c), the V piece [d block][key block][8 keys][8 d] as it arrives: its
// [key][d] blocks are [k][n], transposed for the native op.
static inline void pv_bfp(const int8_t *__restrict pb, const bfloat16 *__restrict v,
                          bfloat16 *__restrict o, int dch) {
  constexpr int DB = DC / 8, KB = LKP / 8;
  bfloat16 *__restrict oc = o + dch * (TQ * DC);
  for (int n = 0; n < DB; n++)
    chess_prepare_for_pipelining chess_loop_range(DB, DB) {
      bfp_in ps((const bfp16ebs8 *)pb);
      bfloat16 *__restrict pc = oc + n * RB * 64;
      aie::accum<accfloat, 64> c0 = acc_of(pc), c1 = acc_of(pc + 64);
      aie::accum<accfloat, 64> c2 = acc_of(pc + 128), c3 = acc_of(pc + 192);
      for (int kk = 0; kk < KB; kk++) {
        const v64bfp16ebs8 vb =
            bfp_of(aie::transpose(aie::load_v<64>(v + (n * KB + kk) * 64), 8, 8));
        c0 = ::mac_8x8_8x8T_conf(ps.pop(), vb, c0, 0, 0, 0);
        c1 = ::mac_8x8_8x8T_conf(ps.pop(), vb, c1, 0, 0, 0);
        c2 = ::mac_8x8_8x8T_conf(ps.pop(), vb, c2, 0, 0, 0);
        c3 = ::mac_8x8_8x8T_conf(ps.pop(), vb, c3, 0, 0, 0);
      }
      aie::store_v(pc, c0.template to_vector<bfloat16>());
      aie::store_v(pc + 64, c1.template to_vector<bfloat16>());
      aie::store_v(pc + 128, c2.template to_vector<bfloat16>());
      aie::store_v(pc + 192, c3.template to_vector<bfloat16>());
    }
}

// The pipelined chunk loop (dit_fa.py PIPE): chunk c's Q K^T (into G) and chunk c - 1's
// P V (out of its bfp16 P) run piece by piece, so the K fifo and the V fifo drain
// together; the softmax step of chunk c then turns G into the next P.
extern "C" {

#ifdef FA_PROF
// Profiling builds (dit_fa.py DF_EXPT=prof, D = 256 only): cycles per pass in each kernel,
// written over the first 16 values of the pass's output tile by finalize_c (row 0: period,
// chunk loop, qk, pv; row 1: softmax (with the P conversion), mask, unused, Q capture;
// uint32 pairs). The output is then not attention; the runtime sequence enables each core's
// processor bus first, which the timer read needs.
// (aie::tile::cycles() calls get_cycles(), which Peano does not define: the core
// module's Timer_Low register instead, read through the tile's memory-mapped space.)
static uint32_t s_prof[8];
static uint32_t s_t_init, s_t_fin;
static inline uint32_t prof_now() { return read_tm(0x340F8); }
#define PROF_BEGIN() const uint32_t prof_t0 = prof_now()
#define PROF_END(slot) s_prof[slot] += prof_now() - prof_t0
#else
#define PROF_BEGIN()
#define PROF_END(slot)
#endif

// G's tiles for key block j (the j-th piece of the chunk's K) = Q K_j^T.
void qk_c(int8_t *__restrict qb, bfloat16 *__restrict k, bfloat16 *__restrict g, int32_t j) {
  PROF_BEGIN();
  SET_ROUNDING();
  qk_bfp(qb, k, g, j);
  PROF_END(2);
}

// P V of the chunk before the one qk_c is on (its P is pb, from the last softmax step).
void pv_c(int8_t *__restrict pb, bfloat16 *__restrict v, bfloat16 *__restrict gp, int32_t d) {
  PROF_BEGIN();
  SET_ROUNDING();
  pv_bfp(pb, v, gp, d);
  PROF_END(3);
}

#ifdef FA_GAP
#define MASK_KEYS mask_gap
#else
// Keys [lo, hi) of chunk col0 masked for every row: mask_gap's code (a DF_GAP build has it).
static inline void mask_keys(bfloat16 *__restrict g, int32_t lo, int32_t hi, int32_t col0) {
  int32_t j0 = lo - col0, j1 = hi - col0;
  if (j0 < 0)
    j0 = 0;
  if (j1 > LKP)
    j1 = LKP;
  const bfloat16 ninf = bf16_lowest();
  const aie::vector<bfloat16, 32> v = aie::broadcast<bfloat16, 32>(ninf);
  for (int32_t j = j0; j < j1;) {
    if (j % 8 == 0 && j + 8 <= j1) {
      bfloat16 *__restrict p = g + (j / 8) * BLOCK_STRIDE;
      for (int i = 0; i < TQ * 8; i += 32)
        aie::store_v(p + i, v);
      j += 8;
    } else {
      for (int row = 0; row < TQ; row++)
        g[(row / 8) * 64 + (row % 8) * 8 + (j / 8) * BLOCK_STRIDE + (j % 8)] = ninf;
      j++;
    }
  }
}
#define MASK_KEYS mask_keys
#endif

// apply_mask; without causal, the keys past valid_len are the same columns for every row,
// so the chunk that straddles valid_len is masked by columns, not element by element (7%
// of a 4608-token pass went to that one chunk). Masks exactly apply_mask's elements.
void apply_mask_c(bfloat16 *__restrict g, int32_t *__restrict rtp, int32_t pass, int32_t c) {
  PROF_BEGIN();
#ifdef FA_WIN
  apply_mask(g, rtp, pass, c); // a FA_WIN build's apply_mask masks by vectors throughout
#else
  if (rtp[4]) {
    apply_mask(g, rtp, pass, c);
  } else {
    SET_ROUNDING();
    const int32_t col0 = c * LKP;
#ifdef FA_GAP
    mask_gap(g, rtp[6], rtp[7], col0);
#endif
    MASK_KEYS(g, rtp[3], col0 + LKP, col0);
  }
#endif
  PROF_END(5);
}

// softmax_step, then P (G, exponentiated) into bfp16 for the next 8 pv_c calls: the
// conversion every pv used to do per call.
void softmax_step_c(bfloat16 *__restrict g, bfloat16 *__restrict up, float *__restrict sp,
                    bfloat16 *__restrict gp, int8_t *__restrict pb) {
  PROF_BEGIN();
  softmax_step(g, up, sp, gp);
  bfp_out out((bfp16ebs8 *)pb);   // G's block (key block kb, row block rb) at kb * RB + rb
  for (int b = 0; b < (LKP / 8) * RB; b++)
    chess_prepare_for_pipelining {
      out << acc_of(g + 64 * b);
    }
  PROF_END(4);
}

// Q into bfp16, [zp][d block][rb % 2]. Off fifo B (cores 8-15): a Q block's head-dim chunk
// dch, [DC/8 col blocks][2 cores' 8 row blocks][8][8] (capture_q's order); this core's
// row blocks (sub = its half) for d blocks dch * DC/8 .. go to both pairs' streams.
void capture_qb_c(bfloat16 *__restrict src, int8_t *__restrict qb, int32_t dch, int32_t sub) {
  PROF_BEGIN();
  SET_ROUNDING();
  constexpr int RUN = TQ * 8, DB = DC / 8;
  bfp_out o0((bfp16ebs8 *)(qb + BFP_BYTES * (dch * DB * 2)));
  bfp_out o1((bfp16ebs8 *)(qb + QB_PAIR + BFP_BYTES * (dch * DB * 2)));
  for (int cb = 0; cb < DB; cb++) {
    const bfloat16 *__restrict ps = src + (cb * 2 + sub) * RUN;
    o0 << acc_of(ps);
    o0 << acc_of(ps + 64);
    o1 << acc_of(ps + 128);
    o1 << acc_of(ps + 192);
  }
  PROF_END(7);
}

// Off fifo A (cores 0-7), whose memtile emits key-block pieces: a Q block arrives as its
// 8 row blocks, [D/8 d blocks][8 rows][8]; this core's row blocks 2 zp and 2 zp + 1 (two
// pieces held at once) make pair zp's stream.
void capture_qa_c(bfloat16 *__restrict src0, bfloat16 *__restrict src1, int8_t *__restrict qb,
                  int32_t zp) {
  PROF_BEGIN();
  SET_ROUNDING();
  bfp_out out((bfp16ebs8 *)(qb + zp * QB_PAIR));
  for (int i = 0; i < DFULL / 8; i++) {
    out << acc_of(src0 + 64 * i);
    out << acc_of(src1 + 64 * i);
  }
  PROF_END(7);
}

void pass_init_c(bfloat16 *__restrict gp, bfloat16 *__restrict up, float *__restrict sp) {
#ifdef FA_PROF
  s_t_init = prof_now();
#endif
  pass_init(gp, up, sp);
}

void finalize_c(float *__restrict sp, bfloat16 *__restrict gp) {
  finalize(sp, gp);
#ifdef FA_PROF
  const uint32_t t = prof_now();
  s_prof[0] = t - s_t_fin;   // since the last pass ended (the first pass: garbage)
  s_prof[1] = t - s_t_init;  // pass_init to here: the chunk loop
  s_t_fin = t;
  uint32_t *o = (uint32_t *)gp;
  for (int i = 0; i < 8; i++) {
    o[i] = s_prof[i];        // bf16 [rb 0][8 rows][8]: rows 0 and 1 of column block 0
    s_prof[i] = 0;
  }
#endif
}
#endif

} // extern "C"

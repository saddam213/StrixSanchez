//===- mm_dit.cc ------------------------------------------------*- C++ -*-===//
//
// The microkernel of dit_gemm.py: one (DIM_M/4 x DIM_K) bf16 A sub-tile times a
// (DIM_K x DIM_N) bfp16ebs8 B tile, accumulated into one quarter of the
// (DIM_M x DIM_N) bf16 C tile that stays resident in L1 across the whole K walk.
//
// zero_vectorized and matmul_vectorized_2x2_bfp16_bf16 are copied verbatim from
// mlir-aie aie_kernels/aie2p/mm_bfp_mixed.cc (mlir-aie 1.4.2, Apache-2.0 WITH
// LLVM-exception) -- the stock kernel mlir-aie CI runs on npu2 with Peano. Two
// deliberate departures from upstream, both measured
// (utilities/dit-gemm-bench/README.md):
//
//   - Round-to-nearest-even for the call. Upstream leaves the core's default,
//     floor, in force; both in-kernel conversions (A bf16 -> bfp16, and the fp32
//     accumulator -> bf16 after every DIM_K of K) then round toward -inf and the
//     bias accumulates over K: rel_fro 8.3e-02 with a -7% mean offset at
//     K = 3072, against 1.06e-02 with this fix.
//   - The quarter-tile counter lives in .data with external linkage and the zero
//     kernel resets it at the start of every output tile. A static in .bss is
//     only as initialised as the loader makes it.
//
// And one in the schedule only, not the arithmetic: the K loop of a 2x2 block (8
// steps) is unrolled, each A sub-tile is converted to bfp16 where it is loaded, and
// the build (dit_gemm.py MATMUL_FLAGS, dit_conv.py) turns off Peano's pre-RA
// scheduler and its pointer chaining. Every C block still gets the same conversions
// (A0 through the accumulator, A1 through the multiply by ones, crrnd conv_even)
// and the same 8 MACs in the same order; only the bundles move. Upstream's rolled
// loop pipelines at 6 cycles a step and pays 54 more of fill and drain per block
// (84 a block, 1396 a call); unrolled it is one block of 64 (1109 a call, 2.17
// cycles a MAC instead of 2.73, counted from the bundles, stalls not included).
// The B streams also fill once a block instead of before every pop: their pop
// count is now known. With the pre-RA scheduler on, the unrolled block spills its
// accumulators (94 cycles); without the pointer flag it is 67.
//
// Why not the asymmetric-tile-buffering example's own microkernel: it is
// scheduled for chess (chess_storage register pinning, closed-source compiler);
// Peano spills its twelve 9-byte block vectors and C comes back NaN/inf in ~2/3
// of every quarter tile.
//
//===----------------------------------------------------------------------===//

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

template <typename T, int M, int N>
void zero_vectorized(T *__restrict c) {
  constexpr int r = 512 / (sizeof(T) * 8);
  static_assert((M * N) % r == 0);
  const aie::vector<T, r> zeros = aie::zeros<T, r>();
  const T *__restrict c_end = c + M * N;
  for (; c < c_end; c += r) {
    aie::store_v(c, zeros);
  }
}

// This kernel is a variation of the conventional matrix multiplications in the
// repo that uses different datatypes for the A and B and performs a conversion
// for the A matrix. This kernel should be followed along with the equivalent on
// in bfp16 only on mm.cc
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t>
void matmul_vectorized_2x2_bfp16_bf16(const bfloat16 *__restrict pA,
                                      const bfp16ebs8 *__restrict pB,
                                      bfloat16 *__restrict pC) {
  const unsigned sizeA = r * s;
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;

  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(4)
  for (unsigned z = 0; z < rowA; z += 2) {
    bfloat16 *__restrict pC1 = pC + (z * colB + 0) * sizeC;
    bfloat16 *__restrict pC2 = pC + ((z + 1) * colB + 0) * sizeC;

    for (unsigned j = 0; j < colB; j += 2)
#ifdef OPT_PERF_ENABLED
      AIE_LOOP_FLATTEN
#endif
      {
        const bfloat16 *__restrict pA1 = pA + (z * colA + 0) * sizeA;
        const bfloat16 *__restrict pA2 = pA + ((z + 1) * colA + 0) * sizeA;

        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB1bfp16(pB);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB2bfp16(pB);
        // For non transposed matrix
        // pB1bfp16.seek(j);
        // pB2bfp16.seek(j + 1);
        pB1bfp16.seek(j * colA);
        pB2bfp16.seek((j + 1) * colA);

        aie::vector<bfloat16, sizeA> A0;
        aie::vector<bfloat16, sizeA> A1;
        aie::block_vector<bfp16ebs8, sizeB> B0;
        aie::block_vector<bfp16ebs8, sizeB> B1;

        aie::accum<accfloat, sizeC> accC00(aie::load_v<sizeC>(pC1));
        aie::accum<accfloat, sizeC> accC01(aie::load_v<sizeC>(pC1 + sizeC));
        aie::accum<accfloat, sizeC> accC10(aie::load_v<sizeC>(pC2));
        aie::accum<accfloat, sizeC> accC11(aie::load_v<sizeC>(pC2 + sizeC));

        aie::accum<accfloat, 64> accA0;
        aie::accum<accfloat, 64> accA1;

        // Unrolled (see the header): the K loop of the block is one straight run.
#pragma clang loop unroll(full)
        for (unsigned i = 0; i < colA; ++i)
#ifdef OPT_PERF_ENABLED
          AIE_LOOP_FLATTEN
#endif
          {
            A0 = aie::load_v<sizeA>(pA1);
            pA1 += sizeA;
            A1 = aie::load_v<sizeA>(pA2);
            pA2 += sizeA;

            // Convert A0 into bfp16
            accA0 = A0;
            const aie::block_vector<bfp16ebs8, sizeA> A0q =
                accA0.to_vector<bfp16ebs8>();
            // Convert A1 into bfp16 through a different path (see bfp
            // conversion example)
            accA1 = mul_elem_64(A1, concat(broadcast_one_to_v32bfloat16(),
                                           broadcast_one_to_v32bfloat16()));
            const aie::block_vector<bfp16ebs8, sizeA> A1q =
                accA1.to_vector<bfp16ebs8>();

            // For non transposed matrix
            // B0 = pB1bfp16.pop_seek(colB - 1);
            // B1 = pB2bfp16.pop_seek(colB - 1);
            B0 = pB1bfp16.pop();
            B1 = pB2bfp16.pop();

            accC00 = mac_8x8_8x8T(A0q, B0, accC00);
            accC01 = mac_8x8_8x8T(A0q, B1, accC01);
            accC10 = mac_8x8_8x8T(A1q, B0, accC10);
            accC11 = mac_8x8_8x8T(A1q, B1, accC11);
          }

        aie::store_v(pC1, accC00.template to_vector<bfloat16>());
        pC1 += sizeC;
        aie::store_v(pC1, accC01.template to_vector<bfloat16>());
        pC1 += sizeC;
        aie::store_v(pC2, accC10.template to_vector<bfloat16>());
        pC2 += sizeC;
        aie::store_v(pC2, accC11.template to_vector<bfloat16>());
        pC2 += sizeC;
      }
  }
}

extern "C" {

extern int oflm_dit_quarter;

#if defined(MATMUL_ONLY) && defined(DC_F32)
}  // extern "C"

// dit_conv's F32 sets (dit_conv.py "f32"): C stays fp32 in L1 over the whole K walk.
// matmul_vectorized_2x2_bfp16_bf16 with C loaded and stored as float, so the
// accumulator is never rounded to bf16 between two K steps; A's conversion, the B
// stream and the MACs are the same. A build without DC_F32 does not see this.
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t>
void matmul_vectorized_2x2_bfp16_f32(const bfloat16 *__restrict pA,
                                     const bfp16ebs8 *__restrict pB,
                                     float *__restrict pC) {
  const unsigned sizeA = r * s;
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;

  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(4)
  for (unsigned z = 0; z < rowA; z += 2) {
    float *__restrict pC1 = pC + (z * colB + 0) * sizeC;
    float *__restrict pC2 = pC + ((z + 1) * colB + 0) * sizeC;

    for (unsigned j = 0; j < colB; j += 2) {
      const bfloat16 *__restrict pA1 = pA + (z * colA + 0) * sizeA;
      const bfloat16 *__restrict pA2 = pA + ((z + 1) * colA + 0) * sizeA;

      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB1bfp16(pB);
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB2bfp16(pB);
      pB1bfp16.seek(j * colA);
      pB2bfp16.seek((j + 1) * colA);

      aie::vector<bfloat16, sizeA> A0;
      aie::vector<bfloat16, sizeA> A1;
      aie::block_vector<bfp16ebs8, sizeB> B0;
      aie::block_vector<bfp16ebs8, sizeB> B1;

      aie::accum<accfloat, sizeC> accC00, accC01, accC10, accC11;
      accC00.from_vector(aie::load_v<sizeC>(pC1));
      accC01.from_vector(aie::load_v<sizeC>(pC1 + sizeC));
      accC10.from_vector(aie::load_v<sizeC>(pC2));
      accC11.from_vector(aie::load_v<sizeC>(pC2 + sizeC));

      aie::accum<accfloat, 64> accA0;
      aie::accum<accfloat, 64> accA1;

#pragma clang loop unroll(full)
      for (unsigned i = 0; i < colA; ++i) {
        A0 = aie::load_v<sizeA>(pA1);
        pA1 += sizeA;
        A1 = aie::load_v<sizeA>(pA2);
        pA2 += sizeA;
        accA0 = A0;
        const aie::block_vector<bfp16ebs8, sizeA> A0q = accA0.to_vector<bfp16ebs8>();
        accA1 = mul_elem_64(A1, concat(broadcast_one_to_v32bfloat16(),
                                       broadcast_one_to_v32bfloat16()));
        const aie::block_vector<bfp16ebs8, sizeA> A1q = accA1.to_vector<bfp16ebs8>();
        B0 = pB1bfp16.pop();
        B1 = pB2bfp16.pop();
        accC00 = mac_8x8_8x8T(A0q, B0, accC00);
        accC01 = mac_8x8_8x8T(A0q, B1, accC01);
        accC10 = mac_8x8_8x8T(A1q, B0, accC10);
        accC11 = mac_8x8_8x8T(A1q, B1, accC11);
      }

      aie::store_v(pC1, accC00.template to_vector<float>());
      pC1 += sizeC;
      aie::store_v(pC1, accC01.template to_vector<float>());
      pC1 += sizeC;
      aie::store_v(pC2, accC10.template to_vector<float>());
      pC2 += sizeC;
      aie::store_v(pC2, accC11.template to_vector<float>());
      pC2 += sizeC;
    }
  }
}

extern "C" {

__attribute__((section(".data"))) int oflm_dit_quarter = 0;

void dit_matmul_quarter(bfloat16 *__restrict pA, bfp16ebs8 *__restrict pB,
                        float *__restrict pC) {
  constexpr int r = 8, s = 8, t = 8;
  constexpr int m = DIM_M / 4, k = DIM_K, n = DIM_N;
  static_assert(m % (2 * r) == 0 && k % s == 0 && n % (2 * t) == 0);
  float *pCq = pC + oflm_dit_quarter * m * n;
  oflm_dit_quarter = (oflm_dit_quarter + 1) & 3;
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  matmul_vectorized_2x2_bfp16_f32<m / r, k / s, n / t, r, s, t>(pA, pB, pCq);
  aie::set_rounding(saved);
}
#elif defined(MATMUL_ONLY)
__attribute__((section(".data"))) int oflm_dit_quarter = 0;

void dit_matmul_quarter(bfloat16 *__restrict pA, bfp16ebs8 *__restrict pB,
                      bfloat16 *__restrict pC) {
  constexpr int r = 8, s = 8, t = 8;
  constexpr int m = DIM_M / 4, k = DIM_K, n = DIM_N;
  static_assert(m % (2 * r) == 0 && k % s == 0 && n % (2 * t) == 0);
  bfloat16 *pCq = pC + oflm_dit_quarter * m * n;
  oflm_dit_quarter = (oflm_dit_quarter + 1) & 3;
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  matmul_vectorized_2x2_bfp16_bf16<m / r, k / s, n / t, r, s, t>(pA, pB, pCq);
  aie::set_rounding(saved);
}
#endif

#if defined(EPI_ONLY) && defined(EPI_SITU)
// MOSS-Image's FFN activation in place of SwiGLU (DG_EPI=situ, the whole kernel set's): the same
// tiles and columns (pack.interleave_swiglu of [gate | hidden]), columns 0..63 become
//   situ(hidden, gate) = 4 tanh(gate / 4) sigmoid(gate) * 25 tanh(hidden / 25)
// (pipeline_moss_image.py _situ), computed as 2 tanh(g / 4) (1 + tanh(g / 2)) * 25 tanh(h / 25).
// aie2p's tanh would scale every activation by its 1.4-3.5% error, so tanh is two polynomials in
// a = |x| (situ_coefs.py): s a P(a^2) up to s a = 1, then Q(min(a, 5 / s) - 3 / s), Horner with the
// running value and the variable as bf16 hi + lo (aie2p has no fp32 vector multiply). Within 1e-5
// relative below 1 and 1e-4 absolute above; the activation within 1.7e-3 rms of the exact one (the
// result's bf16 rounding; diffusers' op-by-op bf16 is 3.4e-3).
namespace {
using EV = aie::vector<bfloat16, 32>;
using EA = aie::accum<accfloat, 32>;
struct Hl {
  EV hi, lo;
};
struct SituTanh {
  float p[5], q[7], x1, x2, mid;
};
// scale * tanh(s x), x1 = 1 / s, x2 = 5 / s, mid = 3 / s
constexpr SituTanh SITU_TANH[3] = {
    // 2 tanh(g / 4)
    {{0.49999848f, -0.0104079982f, 0.000255245279f, -5.5274345e-06f, 7.06082304e-08f},
     {1.99003696f, 0.00505286502f, -0.00119589153f, 0.000183686992f, -2.66364113e-05f, 3.16864066e-06f, -1.64054157e-07f},
     4.0f, 20.0f, 12.0f},
    // tanh(g / 2)
    {{0.49999848f, -0.0416319929f, 0.00408392446f, -0.000353755808f, 1.8075707e-05f},
     {0.995018482f, 0.00505286502f, -0.00239178305f, 0.00073474797f, -0.000213091291f, 5.06982506e-05f, -5.24973302e-06f},
     2.0f, 10.0f, 6.0f},
    // 25 tanh(h / 25)
    {{0.99999696f, -0.000532889506f, 3.34555097e-07f, -1.85469931e-10f, 6.06520043e-14f},
     {24.8754616f, 0.01010573f, -0.000382685277f, 9.40477366e-06f, -2.18205486e-07f, 4.15320089e-09f, -3.44046493e-11f},
     25.0f, 125.0f, 75.0f},
};

inline EA acc_f(float f) {
  EA a;
  a.from_vector(aie::broadcast<float, 32>(f));
  return a;
}

// p as bf16 hi + lo (exact to 16 bits)
inline Hl hl(EA p) {
  const EV hi = p.to_vector<bfloat16>();
  return {hi, aie::sub(p, hi).to_vector<bfloat16>()};
}

inline EV negate(EV v) { return aie::mul(v, (bfloat16)-1.0f).to_vector<bfloat16>(); }

// scale * tanh(s x) as bf16 hi + lo
__attribute__((noinline)) Hl situ_tanh(EV x, const SituTanh &k) {
  const EV a = aie::max(x, negate(x));
  // a P(a^2): Horner in u = a^2 (a bf16 square is exact as hi + lo)
  const Hl u = hl(aie::mul(a, a));
  EA p = acc_f(k.p[4]);
  for (int i = 3; i >= 0; i--) {
    const Hl ph = hl(p);
    p = aie::mac(aie::mac(aie::mac(acc_f(k.p[i]), ph.hi, u.hi), ph.hi, u.lo), ph.lo, u.hi);
  }
  const Hl ph = hl(p);
  Hl t = hl(aie::mac(aie::mul(ph.hi, a), ph.lo, a));
  const EV x1 = aie::broadcast<bfloat16, 32>((bfloat16)k.x1);
  const auto past = aie::gt(a, x1);
  if (!past.empty()) {
    // Q(z), z = min(max(a, x1), x2) - mid (exact as hi + lo)
    const EV ac = aie::min(aie::max(a, x1), aie::broadcast<bfloat16, 32>((bfloat16)k.x2));
    const Hl z = hl(aie::mac(acc_f(-k.mid), ac, (bfloat16)1.0f));
    EA q = acc_f(k.q[6]);
    for (int i = 5; i >= 0; i--) {
      const Hl qh = hl(q);
      q = aie::mac(aie::mac(aie::mac(acc_f(k.q[i]), qh.hi, z.hi), qh.hi, z.lo), qh.lo, z.hi);
    }
    const Hl t2 = hl(q);
    t = {aie::select(t.hi, t2.hi, past), aie::select(t.lo, t2.lo, past)};
  }
  const auto neg = aie::lt(x, aie::zeros<bfloat16, 32>());
  return {aie::select(t.hi, negate(t.hi), neg), aie::select(t.lo, negate(t.lo), neg)};
}
} // namespace

void dit_swiglu_epi(bfloat16 *__restrict c, int32_t *__restrict rtp, int32_t t) {
  if (t % rtp[2] < rtp[3])
    return;
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int run = 0; run < DIM_M * DIM_N / 1024; run++) {
    bfloat16 *__restrict g = c + run * 1024;
    const bfloat16 *__restrict h = g + 512;
    for (int i = 0; i < 512; i += 32) {
      const EV gv = aie::load_v<32>(g + i), hv = aie::load_v<32>(h + i);
      const Hl t4 = situ_tanh(gv, SITU_TANH[0]), t2 = situ_tanh(gv, SITU_TANH[1]);
      const Hl sh = situ_tanh(hv, SITU_TANH[2]);
      // 1 + tanh(g / 2), then the gate 2 tanh(g / 4) (1 + tanh(g / 2))
      const Hl s = hl(aie::add(aie::add(acc_f(1.0f), t2.hi), t2.lo));
      const Hl gate = hl(aie::mac(aie::mac(aie::mul(t4.hi, s.hi), t4.hi, s.lo), t4.lo, s.hi));
      aie::store_v(g + i, aie::mac(aie::mac(aie::mul(gate.hi, sh.hi), gate.hi, sh.lo), gate.lo, sh.hi)
                              .to_vector<bfloat16>());
    }
  }
  aie::set_rounding(saved);
}
#elif defined(EPI_ONLY) && defined(EPI_SILU)
// SwiGLU as below with silu from a polynomial (DG_EPI=silu, the whole kernel set's): aie2p's tanh took
// about 3 dB of an MLP of ACE Music's DiT. silu(g) = max(g, 0) - a F(a) with a = |g| and
// F(a) = 1 / (e^a + 1), F by Horner's rule in z = min(a, 8) / 4 - 1 (silu_coefs.py). A mac takes bf16
// factors, so every step rounds: a F(a) comes out within 1e-3 rms, 3.5e-3 at most (bf16 itself 4e-4
// rms), and as 0 for a gate past -8. A step waits for the one before it, so four vectors take turns:
// 37 cycles for 32 values where the tanh takes 47 (counted from the bundles).
void dit_swiglu_epi(bfloat16 *__restrict c, int32_t *__restrict rtp, int32_t t) {
  if (t % rtp[2] < rtp[3])
    return;
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  using VB = aie::vector<bfloat16, 32>;
  using AB = aie::accum<accfloat, 32>;
  constexpr int STEPS = 8, LANES = 32, TURNS = 4;
  constexpr float F[STEPS + 1] = {0.01806640625f, -0.07080078125f, 0.1376953125f, -0.1669921875f, 0.140625f,
                                  -0.0869140625f, -0.00372314453125f, 0.076171875f, -0.0439453125f};
  auto constant = [](float f) {
    AB a;
    a.from_vector(aie::broadcast<bfloat16, LANES>((bfloat16)f));
    return a;
  };
  const VB top = aie::broadcast<bfloat16, LANES>((bfloat16)8.0f), zero = aie::zeros<bfloat16, LANES>();
  for (int run = 0; run < DIM_M * DIM_N / 1024; run++) {
    bfloat16 *__restrict pg = c + run * 1024;
    const bfloat16 *__restrict pu = pg + 512;
    for (int i = 0; i < 512; i += TURNS * LANES) {
      VB g[TURNS], a[TURNS], z[TURNS], p[TURNS];
#pragma clang loop unroll(full)
      for (int k = 0; k < TURNS; k++) {
        g[k] = aie::load_v<LANES>(pg + i + k * LANES);
        a[k] = aie::max(g[k], aie::mul(g[k], (bfloat16)-1.0f).to_vector<bfloat16>());
        z[k] = aie::mac(constant(-1.0f), aie::min(a[k], top), (bfloat16)0.25f).to_vector<bfloat16>();
        p[k] = aie::broadcast<bfloat16, LANES>((bfloat16)F[STEPS]);
      }
#pragma clang loop unroll(full)
      for (int s = STEPS - 1; s >= 0; s--) {
        const AB f = constant(F[s]);
#pragma clang loop unroll(full)
        for (int k = 0; k < TURNS; k++)
          p[k] = aie::mac(f, p[k], z[k]).to_vector<bfloat16>();
      }
#pragma clang loop unroll(full)
      for (int k = 0; k < TURNS; k++) {
        const VB u = aie::load_v<LANES>(pu + i + k * LANES);
        const VB d = aie::mul(a[k], p[k]).to_vector<bfloat16>();
        aie::store_v(pg + i + k * LANES, aie::msc(aie::mul(aie::max(g[k], zero), u), d, u).to_vector<bfloat16>());
      }
    }
  }
  aie::set_rounding(saved);
}
#elif defined(EPI_ONLY)
// SwiGLU epilogue, in place, on a finished C tile whose 128 columns are 64 gate + the
// matching 64 up columns (pack.py interleave_swiglu): columns 0..63 become
// silu(gate) * up, 64..127 are left as they are (the drain sends them to scratch).
// The tile is 4 quarters x 4 row blocks, each a contiguous run of 16 8x8 column blocks,
// so gate is the first 512 values of every 1024-value run and up the last 512, at
// matching positions. Runs only on tiles in the epilogue range: column group
// t % rtp[2] >= rtp[3] (dit_gemm.py RTP layout). silu(g) = h (1 + tanh h), h = g / 2;
// aie2p's tanh is approximate (1.4-3.5% rms below |x| = 2) and the leading 1 keeps
// its effect under ~0.5% (utilities/aie-probes/vecmath_probe.py).
void dit_swiglu_epi(bfloat16 *__restrict c, int32_t *__restrict rtp, int32_t t) {
  if (t % rtp[2] < rtp[3])
    return;
  aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  using VB = aie::vector<bfloat16, 32>;
  for (int run = 0; run < DIM_M * DIM_N / 1024; run++) {
    bfloat16 *__restrict g = c + run * 1024;
    const bfloat16 *__restrict u = g + 512;
    for (int i = 0; i < 512; i += 32) {
      VB h = aie::mul(aie::load_v<32>(g + i), (bfloat16)0.5f).to_vector<bfloat16>();
      aie::accum<accfloat, 32> ha;
      ha.from_vector(h);
      aie::vector<float, 32> hf = ha.to_vector<float>();
      VB th;
      th.insert(0, aie::tanh<bfloat16>(hf.extract<16>(0)));
      th.insert(1, aie::tanh<bfloat16>(hf.extract<16>(1)));
      VB sg = aie::mac(ha, h, th).to_vector<bfloat16>();
      aie::store_v(g + i, aie::mul(sg, aie::load_v<32>(u + i)).to_vector<bfloat16>());
    }
  }
  aie::set_rounding(saved);
}
#endif

#ifdef ZERO_ONLY
void dit_zero_c(bfloat16 *__restrict cOut) {
  oflm_dit_quarter = 0;
  zero_vectorized<bfloat16, DIM_M, DIM_N>(cOut);
}
#endif
}

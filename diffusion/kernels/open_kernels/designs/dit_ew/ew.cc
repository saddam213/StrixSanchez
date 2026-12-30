//===- ew.cc -----------------------------------------------------*- C++ -*-===//
//
// dit_ew's kernels (dit_ew.py): the row-wise and elementwise ops of a diffusion
// transformer step, one row element (EW_EL bf16) per call, round-to-nearest-even.
//
//   ln_mod_row     y = LN(x) * (1 + scale) + shift                   (FLUX.2 norm1/norm2/norm_out)
//                  or, R_NORM = 1, y = RMSNorm(x) * w                  (Qwen3 input/post-attn norm)
//   res_ln_mod_row x' = x + gate * y (R_UNIT_GATE: x + y);  z = the norm of x', as above
//   qk_row         per-head RMSNorm (weights wq / wk), then RoPE: FLUX.2's 4-axis interleaved
//                  pairs, or (R_ROPE = 1) Qwen3's 1-D rotate-half, theta 1e6
//   bin_row        swiglu: silu(a) * b     euler: a + dt * b
//   un_row         silu
//
// EW_KREA (Krea 2, krea2_pipeline.py: hidden 6144 = two 3072 elements, EW_NPAR 4) replaces SwiGLU
// and SiLU by what that model needs: bin_row sigmul a * sigmoid(b) (the attention's output gate)
// and gadd a + g * b (a gated residual, each core of a pair keeping its half of g: R_PSPLIT);
// un_row GELU (EW_ANIMA's); res_ln_mod_row with R_NORM 2, the RMSNorm of a 6144 row read as its
// two elements on one core (A, B) with a full-row scale and shift; its image RoPE is Z-Image's
// without the first axis (always the identity in Krea 2), and a qk element's tail is copied.
//
// EW_QWEN21 (Qwen-Image 2.1, qwen21_pipeline.py: EL 4096, its text encoder Qwen3-VL's on the NPU) has its RoPE in
// two row modes (qwen21_rope_token), GELU as the unary op and no SwiGLU (dit_gemm's epilogue does it).
//
// EW_MOSS (MOSS-Image, moss_pipeline.py: no text encoder on the NPU, its FFN activation is dit_gemm's
// situ epilogue) has no SwiGLU and no Qwen3 RoPE; R_NORM 3 is an RMSNorm times scale plus shift (the
// model's modulated norms: the host folds the norm's weight into the scale); qk's RoPE is the model's
// (moss_rope_token) on rotate-half pairs.
//
// EW_IDEOGRAM (Ideogram 4.6, ideogram_pipeline.py: EL 2304, hidden 4608 = two elements, heads of 256) has only
// what that model's plan runs: res_ln_mod_row's two-element row norms, R_NORM 2 (RMSNorm, Krea 2's form) and
// R_NORM 4 (LayerNorm, the final layer's), each times scale plus shift; qk_row's per-head RMSNorm over 256 and the
// model's MRoPE (ideogram_rope_token); euler. No SwiGLU, no unary op (un_row copies), no single-element norm.
//
// EW_ACESTEP (ACE-Step 1.5's DiT, diffusers ace_step_transformer.py: EL 2048, 16 q heads and 8 k / v heads of 128) has
// only what that model's plan runs: the RMSNorm ops times scale plus shift (R_NORM 3; R_NORM 1: times a weight, no
// shift), with a gate or a unit gate; qk_row's per-head RMSNorm and Qwen3's rotate-half RoPE at the token's index
// (acestep_rope_token), or the norm alone (R_ROPE 10: the cross-attention's q and k); euler. No SwiGLU, no unary op
// (un_row copies), no LayerNorm. ACE-Step 1.5 XL runs the same code at EL 2560 (hidden 2560, 32 q heads and 8 k / v
// heads): a fused row's q is A = q heads 0-19 and B = [q heads 20-31 | k heads 0-7] (dit_ew.py).
//
// EW_HEARTMULA (HeartMuLa's flow transformer, heartmula_pipeline.py: EL 3072 for its rows of 1536 and of 3072 values;
// with EW_ACESTEP) is that build with another qk_row: the model has no q / k norm, so a head takes the rotate-half RoPE
// alone (aturn_heads, R_ROPE 9). Its rows of 1536 run the norms with R_W 1536.
//
// EW_H3 (MiniMax-H3-Image, diffusers transformer_minimax_h3_image.py: EL 2688, hidden 5376 = two elements, 56 heads of
// 128 with q and k padded to 63 head slots = three elements of 21 heads) has only what that model's plan runs:
// res_ln_mod_row's two-element RMSNorm times scale plus shift (R_NORM 2, eps 1e-5), qk_row's per-head RMSNorm (eps
// 1e-5) and the model's partial 3-axis RoPE (h3_rope_token: the first 96 of 128 dims), or the norm alone (R_ROPE 12),
// bin_row's gadd (a + g * b, each core of a pair keeping its half of g: R_PSPLIT, as Krea 2's) and euler. No SwiGLU,
// no unary op (un_row copies), no LayerNorm, no single-element norm. EW_H3V (MiniMax-H3-Video, diffusers
// transformer_minimax_h3.py; with EW_H3) adds qk_row's R_ROPE 13: the video model's rows [text window | audio segment |
// video] in one dispatch, their layout and turns in the request element (h3v_rope_token).
//
// EW_LTX (LTX-2.5's video stream, diffusers transformer_ltx2.py: EL 2048, hidden 4096 = two elements, 32 heads of 128)
// has only what that model's plan runs: res_ln_mod_row's two-element RMSNorm (R_NORM 2, eps 1e-6) times scale plus
// shift, or of the row plus a bias times a weight (R_BIAS: the q / k norms, rms_norm_across_heads, the projection's
// bias added first), and its LayerNorm (R_NORM 4, the final layer's); ln_mod_row's "mod" (x * scale + shift, no norm:
// the text keys' and values' input); bin_row's gadd with an optional bias (a + g (b + bias)), rope_tab (the "split"
// RoPE from a streamed per-token table of cos / sin: every head turns its own frequencies, so nothing is built in the
// core), hgate (the per-head output gate 2 sigmoid(G + b_g) times the head plus the v bias) and euler; un_row's GELU in
// the model's tanh form. Nothing else: no qk_row, no SwiGLU, no in-core RoPE tables.
//
// EW_ASR (the speech encoders' layers: Whisper's, whisper_pipeline.py at EL 1280) has the default build's norm ops
// with the parameter runs as the host writes them (a LayerNorm's weight and bias as they are, no 1 added), un_row's
// exact GELU or (R_ROPE 1) SiLU, bin_row's euler and SwiGLU, and no qk_row (absolute positions: no RoPE, no q / k norm).
//
// Arithmetic: bf16 x bf16 products into fp32 accumulators, 32 lanes. aie2p has no
// native fp32 vector multiply (it is emulated, and a first fp32 version of these
// kernels ran 4-6x slower than their DMA), so a float scalar that multiplies a vector
// (rstd, dt, cos/sin) is split into bf16 hi + lo and applied as two MACs -- exact to
// fp32 rounding. Values are rounded to bf16 where diffusers' bf16 pipeline rounds
// them: the LayerNorm / RMSNorm output before the modulation / weight, the residual
// stream, 1 + scale.
//
// LN and RMSNorm run over the first W columns (a runtime parameter); columns W..EL of
// a norm's output are written as zeros. Per-dispatch parameter vectors (the modulation
// shift/scale/gate, the qk weights and RoPE tables, Euler's dt) arrive ahead of the
// rows and are copied into `par` by load_param.
//
// Accuracy notes (utilities/aie-probes/vecmath_probe.py, exp2_probe.py): aie2p's
// vector tanh is an approximation (1.4-3.5% rms below |x| = 2). SiLU is written
// 0.5x(1 + tanh(x/2)), where the leading 1 keeps tanh's error under ~0.5% of the
// result.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

#include <aie_api/aie.hpp>

#ifndef EW_EL
#define EW_EL 3072 // bf16 per row element (FLUX.2 [klein] hidden size)
#endif
#ifndef EW_NPAR
#if defined(EW_KREA) || defined(EW_IDEOGRAM) || defined(EW_H3) || defined(EW_LTX)
#define EW_NPAR 4 // a 6144 (Krea 2), 4608 (Ideogram 4.6), 5376 (MiniMax-H3) or 4096 (LTX-2.5) row's scale and shift (dit_ew.py N_PAR_MAX)
#else
#define EW_NPAR 3 // parameter elements a core keeps
#endif
#endif
constexpr int EL = EW_EL;
constexpr int HD = 128; // head dim
constexpr float EPS = 1e-6f;

// Runtime parameter slots (dit_ew.py RTP_*).
enum {
  R_NPAR, R_CNT_LN, R_CNT_RES, R_CNT_QK, R_CNT_BIN, R_CNT_UN, R_W, R_IDX_GATE,
  R_IDX_SHIFT, R_IDX_SCALE, R_BINOP, R_ROW0, R_ROW_STEP, R_N_TXT, R_GRID_W, R_HEADS,
  R_NORM, R_UNIT_GATE, R_ROPE, R_B_QH, R_B_KH, R_N_IMG, R_PSPLIT, R_BIAS
};
enum { BIN_SWIGLU = 1, BIN_EULER = 2, BIN_SIGMUL = 3, BIN_GADD = 4, BIN_ROPE_TAB = 5, BIN_HGATE = 6 };

// The RoPE helpers Qwen-Image 2.1's build calls once a row: compiled for size there (the core's 16 KB program memory
// holds its text encoder's, its edit text pass's and the transformer's RoPE); the same arithmetic.
#ifdef EW_QWEN21
#define QR_SMALL __attribute__((noinline, minsize))
#else
#define QR_SMALL __attribute__((noinline))
#endif

// qk parameter block (make_test.py qk_params / qwen_qk_params): element 0 = wq[128],
// wk[128] (bf16); elements 1-2 = fp32 RoPE tables, as raw bits.
//   FLUX.2: FINE[p] = cos[16], sin[16] of p*f_j (p < 64), then COARSE[a] of 64a*f_j (a < 8).
//   Qwen3:  T64[a], T8[b], T1[c] = cos[64], sin[64] of (64a | 8b | c)*f_j (a, b, c < 8):
//           position 64a + 8b + c by two angle additions.
constexpr int ROPE_FINE = 0, ROPE_COARSE = 64 * 32;
constexpr int QROPE_T64 = 0, QROPE_T8 = 8 * 128, QROPE_T1 = 16 * 128;

using VB = aie::vector<bfloat16, 32>;
using AC = aie::accum<accfloat, 32>;
using VF16 = aie::vector<float, 16>;

struct Split { bfloat16 hi, lo; };
static inline Split split(float f) {
  bfloat16 hi = (bfloat16)f;
  return {hi, (bfloat16)(f - float(hi))};
}
static inline AC acc_of(VB v) {
  AC a;
  a.from_vector(v);
  return a;
}
static inline AC acc_bcast(float f) {
  AC a;
  a.from_vector(aie::broadcast<float, 32>(f));
  return a;
}
// a + v * s, s a float split into bf16 hi + lo
static inline AC mac_s(AC a, VB v, Split s) {
  return aie::mac(aie::mac(a, v, s.hi), v, s.lo);
}

// Sum and sum of squares of x[0:W] (bf16) in fp32; LayerNorm mean and 1/std, or for
// RMSNorm (rms) mean 0 and 1/rms.
static inline void ln_stats(const bfloat16 *__restrict x, int W, float &mean, float &rstd,
                            bool rms) {
  AC s = aie::zeros<accfloat, 32>(), q = aie::zeros<accfloat, 32>();
  for (int i = 0; i < W; i += 32) {
    VB v = aie::load_v<32>(x + i);
    s = aie::add(s, v);
    q = aie::mac(q, v, v);
  }
  const float inv_w = 1.0f / float(W);
  mean = rms ? 0.0f : aie::reduce_add(s.to_vector<float>()) * inv_w;
  float var = aie::reduce_add(q.to_vector<float>()) * inv_w - mean * mean;
  rstd = aie::invsqrt((var > 0.0f ? var : 0.0f) + EPS);
}

// y[0:W] = bf16((x - mean) * rstd) * onep + shift; y[W:EL] = 0. onep = bf16(1 + scale),
// or the RMSNorm weight with shift = null (no shift). One shared copy in an EW_KREA build (four
// callers there: inlined, they overflow the core's program memory) and in an EW_IDEOGRAM, EW_H3 or EW_LTX build.
#if defined(EW_KREA) || defined(EW_IDEOGRAM) || defined(EW_H3) || defined(EW_LTX)
#define LN_APPLY_INLINE __attribute__((noinline))
#else
#define LN_APPLY_INLINE inline
#endif
static LN_APPLY_INLINE void ln_apply(const bfloat16 *__restrict x, bfloat16 *__restrict y,
                            const bfloat16 *__restrict onep,
                            const bfloat16 *__restrict shift, int W, float mean,
                            float rstd) {
  const Split r = split(rstd);
  const AC off = acc_bcast(-mean * rstd);
  for (int i = 0; i < W; i += 32) {
    VB t = mac_s(off, aie::load_v<32>(x + i), r).to_vector<bfloat16>();
    AC o = shift ? aie::mac(acc_of(aie::load_v<32>(shift + i)), t, aie::load_v<32>(onep + i))
                 : aie::mul(t, aie::load_v<32>(onep + i));
    aie::store_v(y + i, o.to_vector<bfloat16>());
  }
  const VB z = aie::zeros<bfloat16, 32>();
  for (int i = W; i < EL; i += 32)
    aie::store_v(y + i, z);
}

// silu(x) = h (1 + tanh h), h = x / 2 (exact in bf16), in fp32, rounded once.
static inline VB silu32(VB x) {
  VB h = aie::mul(x, (bfloat16)0.5f).to_vector<bfloat16>();
  AC ha = acc_of(h);
  aie::vector<float, 32> hf = ha.to_vector<float>();
  VB th;
  th.insert(0, aie::tanh<bfloat16>(hf.extract<16>(0)));
  th.insert(1, aie::tanh<bfloat16>(hf.extract<16>(1)));
  return aie::mac(ha, h, th).to_vector<bfloat16>();
}

// Interleaved-pair swap: [x0, x1, x2, x3, ...] -> [x1, x0, x3, x2, ...].
static inline VB pair_swap(VB v) {
  auto u = aie::interleave_unzip(v, v, 1);
  return aie::interleave_zip(u.second, u.first, 1).first;
}

// Per-dim RoPE factors of the current token as bf16 hi + lo; sign baked into sin so
// that out = y*cos + pair_swap(y)*sin.
alignas(64) static bfloat16 s_chi[HD], s_clo[HD], s_shi[HD], s_slo[HD];
alignas(64) static float s_c[HD], s_s[HD];

// One 32-dim RoPE axis block: dims 32*axis + 2j, +1 rotate by (c_j, s_j) (fp32 16). One shared copy
// in an EW_KREA build (program memory).
#ifdef EW_KREA
#define ROPE_AXIS_INLINE __attribute__((noinline))
#else
#define ROPE_AXIS_INLINE inline
#endif
static ROPE_AXIS_INLINE void rope_axis(int axis, VF16 c, VF16 s) {
  const VF16 ns = aie::sub(aie::zeros<float, 16>(), s);
  auto cc = aie::interleave_zip(c, c, 1);
  auto ss = aie::interleave_zip(ns, s, 1);
  aie::store_v(s_c + 32 * axis, cc.first);
  aie::store_v(s_c + 32 * axis + 16, cc.second);
  aie::store_v(s_s + 32 * axis, ss.first);
  aie::store_v(s_s + 32 * axis + 16, ss.second);
}

static inline VF16 mulf(VF16 a, VF16 b) { return aie::mul(a, b).template to_vector<float>(); }

// RoPE factors for global token g of the joint [text; image] sequence: text token l:
// axis 3 (dims 96-127) by l; image token k: axis 1 by k / grid_w, axis 2 by k % grid_w.
// Other axes are the identity. An edit appends its reference images, each of the image's
// grid (klein's [text | generated | references]): with n_img tokens in the image, image token
// k >= n_img is token k % n_img of reference k / n_img, whose axis 0 turns by REF_T times
// its number (diffusers' t = 10 for the first reference, 20 for the second).
// Once per token; the fp32 work here is 128 values.
//
// EW_FLUX3 (FLUX.3 [klein], flux3_pipeline.py) is this RoPE with three changes: the model scales
// the image's h and w positions by 0.5, so its tables are of HALF angles (p * f_j / 2, theta
// 10000) and a text token turns axis 3 by 2l; COARSE has 16 entries (positions < 1024); and a
// reference r is (t 0, h, w, l -r): axis 3 by -2r (axis 0 stays the identity).
constexpr int REF_T = 10;
static void rope_split();
// The image tokens' RoPE is the model's, chosen when the kernel is built (EW_ZIMAGE, EW_ANIMA,
// EW_KREA, EW_MOSS): two do not fit a core's program memory.
#if defined(EW_LTX)
// LTX-2.5 builds no RoPE in the core: its turns come from a per-token table on stream B (bin_row's rope_tab).
#elif defined(EW_IDEOGRAM)
// Ideogram 4.6's MRoPE: heads of 256, theta 5e6, 128 pairs with f_i = 5e6^(-i / 128). The model pairs dim i with
// dim i + 128 (rotate-half); its q and k output channels (and the q / k norm weights) are packed permuted to
// interleaved pairs, so pair i is dims (2i, 2i + 1) here. Pair i turns by t f_i, or by h f_i for i in H = {i < 60,
// i % 3 == 1}, or by w f_i for i in W = {i < 60, i % 3 == 2} (the model's interleaved mrope_section (24, 20, 20)).
// Rows are [text | image], split at n_txt (R_N_TXT: 512): text row g is at (g, g, g), every pair turned by g f_i;
// image row g is token k = g - n_txt at 65536 + (0, h, w), (h, w) = (k / grid_w, k % grid_w).
// Tables (fp32 from bf16 slot 512 of the parameter block, make_test.py ideogram_qk_params; f_i is the model's float32
// inv_freq): BASE = cos[128] sin[128] of 65536 f_i, then BIT[k] = cos[128] sin[128] of 2^k f_i, k < 9. A row's turn is
// the product of the tables of its position's set bits (text positions < 512, image h and w clamped to 255: rows past
// the image are padding and only have to stay finite), composed in fp32. A core's rows are 2 apart, so after its first
// row of an op the turn is mostly the last one's times BIT[1]: a text row after a text row (every pair), an image
// token after the one before it in its grid row (the W pairs). Any other row is built from the tables again (a
// core's first image row, a new grid row). The fp32 drift over a core's run is < 1e-5 (make_test emulation: 8.4e-6
// at 512 + 4096 rows). Then split into bf16 hi + lo for the heads.
constexpr int IHD = 256, IPR = IHD / 2;      // head dim, pairs
constexpr int IT_BIT = 2 * IPR;              // floats: BASE, then BIT[k] at IT_BIT + 2 IPR k
constexpr float EPS_RMS = 1e-5f;             // the model's RMSNorm eps (blocks, q / k); the final LayerNorm's is EPS
// lanes of pair blocks 0-3 (pairs 16 j .. 16 j + 15) in H and in W
constexpr unsigned IMASK_H[4] = {0x2492u, 0x9249u, 0x4924u, 0x0492u};
constexpr unsigned IMASK_W[4] = {0x4924u, 0x2492u, 0x9249u, 0x0924u};
alignas(64) static float s_ic[IPR], s_is[IPR];
alignas(64) static bfloat16 s_ich[IHD], s_icl[IHD], s_ish[IHD], s_isl[IHD];
static int s_irow = -1, s_ih, s_iw;          // the row s_ic / s_is hold, and its image token's (h, w) (unclamped)

// pairs [p, p + 16) of s_ic / s_is turned by (cq, sq)
static inline void iturn(int p, VF16 cq, VF16 sq) {
  const VF16 c = aie::load_v<16>(s_ic + p), s = aie::load_v<16>(s_is + p);
  aie::store_v(s_ic + p, aie::sub(mulf(c, cq), mulf(s, sq)));
  aie::store_v(s_is + p, aie::add(mulf(s, cq), mulf(c, sq)));
}

// Row g's factors into s_ich / s_icl (cos) and s_ish / s_isl (sin, its sign baked in: out = y c + pair_swap(y) s).
// fresh: the op's first row on this core (built from the tables).
static __attribute__((noinline)) void ideogram_rope_token(const float *__restrict tab, int g, int n_txt, int grid_w,
                                                          bool fresh) {
  const VF16 one = aie::broadcast<float, 16>(1.0f), zero = aie::zeros<float, 16>();
  const float *bit = tab + IT_BIT, *bit1 = bit + 2 * IPR;   // BIT[1]: 2 f_i, the step between a core's rows
  if (grid_w < 1)
    grid_w = 1;
  const bool next = !fresh && g == s_irow + 2, after_txt = s_irow < n_txt;
  s_irow = g;
  int npr = IPR;                             // pairs to split again
  if (next && after_txt && g < n_txt && g <= 511) {
    for (int i = 0; i < IPR; i += 16)
      iturn(i, aie::load_v<16>(bit1 + i), aie::load_v<16>(bit1 + IPR + i));
  } else if (next && !after_txt && s_iw + 2 < grid_w && s_iw + 2 <= 255 && s_ih <= 255) {
    // w + 2 in the same grid row: the W pairs (all below 64; pairs 64-127 keep BASE and its split)
    s_iw += 2;
    for (int j = 0; j < 4; j++) {
      const aie::mask<16> m = aie::mask<16>::from_uint32(IMASK_W[j]);
      iturn(16 * j, aie::select(one, aie::load_v<16>(bit1 + 16 * j), m),
            aie::select(zero, aie::load_v<16>(bit1 + IPR + 16 * j), m));
    }
    npr = 64;
  } else if (g < n_txt) {
    const int p = g < 0 ? 0 : g > 511 ? 511 : g;
    for (int i = 0; i < IPR; i += 16) {
      aie::store_v(s_ic + i, one);
      aie::store_v(s_is + i, zero);
    }
    for (int k = 0; k < 9; k++)
      if (p >> k & 1) {
        const float *e = bit + k * 2 * IPR;
        for (int i = 0; i < IPR; i += 16)
          iturn(i, aie::load_v<16>(e + i), aie::load_v<16>(e + IPR + i));
      }
  } else {
    const int k = g - n_txt;
    int h = k / grid_w, w = k - h * grid_w;
    s_ih = h;
    s_iw = w;
    if (h > 255)
      h = 255;
    if (w > 255)
      w = 255;
    for (int i = 0; i < IPR; i += 16) {
      aie::store_v(s_ic + i, aie::load_v<16>(tab + i));
      aie::store_v(s_is + i, aie::load_v<16>(tab + IPR + i));
    }
    // bit b of h turns the H lanes of pairs 0-59, bit b of w the W lanes; the others keep their factor
    for (int b = 0; b < 8; b++) {
      const unsigned hb = h >> b & 1, wb = w >> b & 1;
      if (!(hb | wb))
        continue;
      const float *e = bit + b * 2 * IPR;
      for (int j = 0; j < 4; j++) {
        const aie::mask<16> m = aie::mask<16>::from_uint32((hb ? IMASK_H[j] : 0u) | (wb ? IMASK_W[j] : 0u));
        iturn(16 * j, aie::select(one, aie::load_v<16>(e + 16 * j), m),
              aie::select(zero, aie::load_v<16>(e + IPR + 16 * j), m));
      }
    }
  }
  // pair i -> lanes 2i, 2i + 1: cos (c, c), sin (-s, s); bf16 hi, lo = fp32 - hi
  for (int i = 0; i < npr; i += 16) {
    const VF16 c = aie::load_v<16>(s_ic + i), s = aie::load_v<16>(s_is + i);
    const auto cc = aie::interleave_zip(c, c, 1);
    const auto ss = aie::interleave_zip(aie::sub(zero, s), s, 1);
    AC ac, as;
    ac.from_vector(aie::concat(cc.first, cc.second));
    as.from_vector(aie::concat(ss.first, ss.second));
    const VB ch = ac.to_vector<bfloat16>(), sh = as.to_vector<bfloat16>();
    aie::store_v(s_ich + 2 * i, ch);
    aie::store_v(s_icl + 2 * i, aie::sub(ac, ch).to_vector<bfloat16>());
    aie::store_v(s_ish + 2 * i, sh);
    aie::store_v(s_isl + 2 * i, aie::sub(as, sh).to_vector<bfloat16>());
  }
}

// RMSNorm (weight w, eps 1e-5) then the row's turn, `heads` heads of 256. A head's 8 vectors are one unrolled block,
// so their dependency chains overlap (rolled, the loop is latency-bound: 2x slower than the DMA). The factor and
// weight loads are indexed by a volatile zero read once per head: without it the compiler hoists all 40 of them out
// of the head loop and spills them, 2.9 KB, past the core's 2 KB stack into the parameter block.
static volatile int s_izero = 0;
static __attribute__((noinline)) void iqk_heads(const bfloat16 *__restrict x, bfloat16 *__restrict y,
                                                const bfloat16 *__restrict w, int heads) {
  for (int h = 0; h < heads; h++) {
    const int z = s_izero;
    const bfloat16 *__restrict ch = s_ich + z, *__restrict cl = s_icl + z, *__restrict sh = s_ish + z,
                               *__restrict sl = s_isl + z, *__restrict wz = w + z;
    const bfloat16 *__restrict xh = x + h * IHD;
    bfloat16 *__restrict yh = y + h * IHD;
    AC q0 = aie::zeros<accfloat, 32>(), q1 = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(full)
    for (int i = 0; i < IHD; i += 64) {
      const VB v0 = aie::load_v<32>(xh + i), v1 = aie::load_v<32>(xh + i + 32);
      q0 = aie::mac(q0, v0, v0);
      q1 = aie::mac(q1, v1, v1);
    }
    const Split rs =
        split(aie::invsqrt(aie::reduce_add(aie::add(q0, q1).to_vector<float>()) * (1.0f / IHD) + EPS_RMS));
#pragma clang loop unroll(full)
    for (int i = 0; i < IHD; i += 32) {
      const VB u = mac_s(aie::zeros<accfloat, 32>(), aie::load_v<32>(xh + i), rs).to_vector<bfloat16>();
      const VB t = aie::mul(u, aie::load_v<32>(wz + i)).to_vector<bfloat16>();
      const VB ts = pair_swap(t);
      AC o = aie::mul(t, aie::load_v<32>(ch + i));
      o = aie::mac(o, t, aie::load_v<32>(cl + i));
      o = aie::mac(o, ts, aie::load_v<32>(sh + i));
      o = aie::mac(o, ts, aie::load_v<32>(sl + i));
      aie::store_v(yh + i, o.to_vector<bfloat16>());
    }
  }
}
#elif defined(EW_ACESTEP)
// ACE-Step 1.5's RoPE (its DiT's self-attention; diffusers _ace_step_rotary_freqs): Qwen3's rotate-half pairs
// (i, i + 64) of a head of 128, f_i = 1e6^(-i / 64) as the model's float32 inv_freq (make_test.py
// ACESTEP_INV_FREQ_BITS), position = the token's index: row g = R_ROW0 + t R_ROW_STEP (tok0 + the row). Tables (fp32,
// from bf16 slot 256 of the parameter block, make_test.py acestep_qk_params): BIT[k] = cos[64] sin[64] of 2^k f_i,
// k < 13. A row's turn is the product of the tables of its position's set bits, composed in fp32 (positions < 8192; one
// past it is clamped: such a row only has to stay finite). A core's rows are 2 apart, so after its first row of an op
// the turn is the last one's times BIT[1]. Then split into bf16 hi + lo for aqk_heads. R_ROPE 10 ("acestep_norm") is
// the identity: the norm alone.
constexpr int AP = HD / 2, ABITS = 13;       // pairs of a head, BIT tables
constexpr int ROPE_ACESTEP = 9;              // dit_ew.py R_ROPE "acestep" (10: "acestep_norm")
static int s_arow = -1;                      // the row s_c / s_s hold (pairs 0..63)

// pairs [p, p + 16) of s_c / s_s turned by (cq, sq)
static inline void aturn(int p, VF16 cq, VF16 sq) {
  const VF16 c = aie::load_v<16>(s_c + p), s = aie::load_v<16>(s_s + p);
  aie::store_v(s_c + p, aie::sub(mulf(c, cq), mulf(s, sq)));
  aie::store_v(s_s + p, aie::add(mulf(s, cq), mulf(c, sq)));
}

// Row g's factors into s_chi / s_clo (cos) and s_shi / s_slo (sin), dims 0..63: out[i] = y[i] c - y[i + 64] s,
// out[i + 64] = y[i + 64] c + y[i] s. fresh: the op's first row on this core (built from the tables).
static __attribute__((noinline)) void acestep_rope_token(const float *__restrict tab, int g, bool rope, bool fresh) {
  const VF16 one = aie::broadcast<float, 16>(1.0f), zero = aie::zeros<float, 16>();
  if (!rope) {                               // the norm alone: cos 1, sin 0, set at the op's first row
    s_arow = -1;
    if (!fresh)
      return;
    for (int i = 0; i < AP; i += 16) {
      aie::store_v(s_c + i, one);
      aie::store_v(s_s + i, zero);
    }
  } else if (!fresh && g == s_arow + 2) {
    const float *bit1 = tab + 2 * AP;        // BIT[1]: 2 f_i, the step between a core's rows
    for (int i = 0; i < AP; i += 16)
      aturn(i, aie::load_v<16>(bit1 + i), aie::load_v<16>(bit1 + AP + i));
    s_arow = g;
  } else {
    const int p = g < 0 ? 0 : g > (1 << ABITS) - 1 ? (1 << ABITS) - 1 : g;
    for (int i = 0; i < AP; i += 16) {
      aie::store_v(s_c + i, one);
      aie::store_v(s_s + i, zero);
    }
    for (int k = 0; k < ABITS; k++)
      if (p >> k & 1) {
        const float *e = tab + k * 2 * AP;
        for (int i = 0; i < AP; i += 16)
          aturn(i, aie::load_v<16>(e + i), aie::load_v<16>(e + AP + i));
      }
    s_arow = g;
  }
  // bf16 hi, lo = fp32 - hi
  for (int i = 0; i < AP; i += 32) {
    AC ac, as;
    ac.from_vector(aie::concat(aie::load_v<16>(s_c + i), aie::load_v<16>(s_c + i + 16)));
    as.from_vector(aie::concat(aie::load_v<16>(s_s + i), aie::load_v<16>(s_s + i + 16)));
    const VB ch = ac.to_vector<bfloat16>(), sh = as.to_vector<bfloat16>();
    aie::store_v(s_chi + i, ch);
    aie::store_v(s_clo + i, aie::sub(ac, ch).to_vector<bfloat16>());
    aie::store_v(s_shi + i, sh);
    aie::store_v(s_slo + i, aie::sub(as, sh).to_vector<bfloat16>());
  }
}

#ifdef EW_HEARTMULA
// The row's turn alone, `heads` heads of 128: out[i] = x[i] c - x[i + 64] s, out[i + 64] = x[i + 64] c + x[i] s (c, s: the
// row's factors as bf16 hi + lo, dims 0..63), in fp32, rounded once. The factor loads are indexed by a volatile zero read
// per head: without it the compiler hoists them out of the loop and spills (aqk_heads below).
static volatile int s_azero = 0;
static __attribute__((noinline)) void aturn_heads(const bfloat16 *__restrict x, bfloat16 *__restrict y, int heads) {
  for (int h = 0; h < heads; h++) {
    const int z = s_azero;
    const bfloat16 *__restrict ch = s_chi + z, *__restrict cl = s_clo + z, *__restrict sh = s_shi + z,
                               *__restrict sl = s_slo + z;
    const bfloat16 *__restrict xh = x + h * HD;
    bfloat16 *__restrict yh = y + h * HD;
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; j++) {
      const VB a = aie::load_v<32>(xh + 32 * j), b = aie::load_v<32>(xh + 64 + 32 * j);
      const VB c = aie::load_v<32>(ch + 32 * j), cq = aie::load_v<32>(cl + 32 * j), s = aie::load_v<32>(sh + 32 * j),
               sq = aie::load_v<32>(sl + 32 * j);
      const AC lo = aie::msc(aie::msc(aie::mac(aie::mul(a, c), a, cq), b, s), b, sq);
      const AC hi = aie::mac(aie::mac(aie::mac(aie::mul(b, c), b, cq), a, s), a, sq);
      aie::store_v(yh + 32 * j, lo.to_vector<bfloat16>());
      aie::store_v(yh + 64 + 32 * j, hi.to_vector<bfloat16>());
    }
  }
}
#else
// m / 128 for a head's sum of squares m >= 0: its exponent less 7, exact (a sum under 2^-119 is 0 next to eps; Inf and
// NaN stay). A float multiply is a library call on this core (__mulsf3: most of qk_heads_half's per-head time).
static inline float div_hd(float m) {
  const int b = __builtin_bit_cast(int, m);
  if (b < (8 << 23))
    return 0.0f;
  return b < (255 << 23) ? __builtin_bit_cast(float, b - (7 << 23)) : m;
}

// 1 / rms of the head of 128 at xh (eps 1e-6) as bf16 hi + lo
static inline Split head_rstd(const bfloat16 *__restrict xh) {
  const VB v0 = aie::load_v<32>(xh), v1 = aie::load_v<32>(xh + 32), v2 = aie::load_v<32>(xh + 64),
           v3 = aie::load_v<32>(xh + 96);
  AC q0 = aie::mul(v0, v0), q1 = aie::mul(v1, v1);
  q0 = aie::mac(q0, v2, v2);
  q1 = aie::mac(q1, v3, v3);
  return split(aie::invsqrt(div_hd(aie::reduce_add(aie::add(q0, q1).to_vector<float>())) + EPS));
}

// One head: t = bf16(bf16(x rs) w), then out[i] = t[i] c - t[i + 64] s, out[i + 64] = t[i + 64] c + t[i] s (c, s: the
// row's factors as bf16 hi + lo, dims 0..63)
static inline void head_apply(const bfloat16 *__restrict xh, bfloat16 *__restrict yh, const bfloat16 *__restrict w,
                              Split rs, const bfloat16 *__restrict ch, const bfloat16 *__restrict cl,
                              const bfloat16 *__restrict sh, const bfloat16 *__restrict sl) {
  const AC z = aie::zeros<accfloat, 32>();
  VB t[4];
#pragma clang loop unroll(full)
  for (int j = 0; j < 4; j++)
    t[j] = aie::mul(mac_s(z, aie::load_v<32>(xh + 32 * j), rs).to_vector<bfloat16>(), aie::load_v<32>(w + 32 * j))
               .to_vector<bfloat16>();
#pragma clang loop unroll(full)
  for (int j = 0; j < 2; j++) {
    const VB c = aie::load_v<32>(ch + 32 * j), cq = aie::load_v<32>(cl + 32 * j), s = aie::load_v<32>(sh + 32 * j),
             sq = aie::load_v<32>(sl + 32 * j);
    const AC lo = aie::msc(aie::msc(aie::mac(aie::mul(t[j], c), t[j], cq), t[j + 2], s), t[j + 2], sq);
    const AC hi = aie::mac(aie::mac(aie::mac(aie::mul(t[j + 2], c), t[j + 2], cq), t[j], s), t[j], sq);
    aie::store_v(yh + 32 * j, lo.to_vector<bfloat16>());
    aie::store_v(yh + 64 + 32 * j, hi.to_vector<bfloat16>());
  }
}

// RMSNorm (weight w) then the row's turn, `heads` heads of 128, two at a time so that their dependency chains overlap.
// The factor and weight loads are indexed by a volatile zero read per pair: without it the compiler hoists them out of
// the loop and spills (ew.cc iqk_heads, Ideogram 4.6).
static volatile int s_azero = 0;
static __attribute__((noinline)) void aqk_heads(const bfloat16 *__restrict x, bfloat16 *__restrict y,
                                                const bfloat16 *__restrict w, int heads) {
  for (int h = 0; h < heads; h += 2) {
    const int z = s_azero;
    const bfloat16 *__restrict ch = s_chi + z, *__restrict cl = s_clo + z, *__restrict sh = s_shi + z,
                               *__restrict sl = s_slo + z, *__restrict wz = w + z;
    const bfloat16 *__restrict x0 = x + h * HD;
    if (h + 1 < heads) {
      const Split r0 = head_rstd(x0), r1 = head_rstd(x0 + HD);
      head_apply(x0, y + h * HD, wz, r0, ch, cl, sh, sl);
      head_apply(x0 + HD, y + (h + 1) * HD, wz, r1, ch, cl, sh, sl);
    } else {
      head_apply(x0, y + h * HD, wz, head_rstd(x0), ch, cl, sh, sl);
    }
  }
}
#endif // EW_HEARTMULA
#elif defined(EW_H3)
// MiniMax-H3-Image's RoPE (diffusers MiniMaxH3ImageRotaryPosEmbed, _apply_rotary_emb): rotate-half over the first 96 of
// a head's 128 dims, pairs (i, i + 48); pair i turns by p_a f_(i % 16), a = i / 16 the axis (t, h, w), f_j =
// 10000^(-j / 16) the model's float32 inv_freq; dims 96-127 are not turned. The q and k output channels (and the q / k
// norm weights) are packed permuted (make_test.py h3_perm) so that pair i is dims (2i, 2i + 1): each axis is one block
// of 16 pairs, lanes 32a .. 32a + 31. Rows are [text | image] split at n_txt (R_N_TXT: 512): text row g is at (g, 0, 0);
// image row g is token k = g - n_txt, (r, c) = (k / grid_w, k % grid_w), at (L, o_h + r D, o_w + c D), L the prompt's
// tokens and D, o_h, o_w the image's (D = 64 / sqrt(Hl Wl), o_h = 16 (1 - Hl / sqrt(Hl Wl)), Hl x Wl its latent): so
// the image's turns come from a parameter element the host writes per request.
// Tables (make_test.py h3_qk_params), fp32: element 0 from bf16 slot 256 (after wq, wk): BIT[k] = cos[16] sin[16] of
// 2^k f, k < 9 (the text positions < 512); element 1, the request's (make_test.py h3_rope_request): grid_w (an int32)
// and 15 spare, LT = cos[16] sin[16] of L f, BH = of o_h f, BW = of o_w f, DBIT[k] = of 2^k D f, k < 9 (r and c
// clamped to 511: rows past the image are padding and only have to stay finite). A row's turn is composed in fp32 from
// the tables. A core's rows are 2 apart, so after its first row of an op the turn is mostly the last one's times BIT[1]
// (a text row after a text row: block t) or DBIT[1] (an image token after the one before it in its grid row: block w);
// any other row is built from the tables again. Then split into bf16 hi + lo for hqk_heads. R_ROPE 12 ("h3_norm") is
// the identity: the norm alone (it reads element 0's weights only).
constexpr int H3_BITS = 9;                   // BIT and DBIT tables: text positions, r and c < 512
constexpr int H3T_LT = 16, H3T_BH = H3T_LT + 32, H3T_BW = H3T_BH + 32, H3T_DBIT = H3T_BW + 32;  // floats in element 1
constexpr int ROPE_H3 = 11;                  // dit_ew.py R_ROPE "h3" (12: "h3_norm")
constexpr float EPS_H3 = 1e-5f;              // the model's RMSNorm eps (the block, q / k and final norms)
alignas(64) static float s_hc[48], s_hs[48]; // the row's cos / sin of pairs 0-47 (blocks t, h, w)
alignas(64) static bfloat16 s_hch[96], s_hcl[96], s_hsh[96], s_hsl[96];   // per lane, bf16 hi + lo
static int s_hrow = -1, s_hcol;              // the row s_hc / s_hs hold, and its image token's c (unclamped)

// pairs [p, p + 16) of s_hc / s_hs turned by the table entry e (cos[16] sin[16])
static inline void hturn(int p, const float *__restrict e) {
  const VF16 cq = aie::load_v<16>(e), sq = aie::load_v<16>(e + 16);
  const VF16 c = aie::load_v<16>(s_hc + p), s = aie::load_v<16>(s_hs + p);
  aie::store_v(s_hc + p, aie::sub(mulf(c, cq), mulf(s, sq)));
  aie::store_v(s_hs + p, aie::add(mulf(s, cq), mulf(c, sq)));
}

// pairs [p, p + 16) = the entry e (null: the identity), turned by the entries of `bits` (2^k steps) of v's set bits
static __attribute__((noinline)) void hblock(int p, const float *__restrict e, const float *__restrict bits, int v) {
  if (e) {
    aie::store_v(s_hc + p, aie::load_v<16>(e));
    aie::store_v(s_hs + p, aie::load_v<16>(e + 16));
  } else {
    aie::store_v(s_hc + p, aie::broadcast<float, 16>(1.0f));
    aie::store_v(s_hs + p, aie::zeros<float, 16>());
  }
  for (int k = 0; k < H3_BITS; k++)
    if (v >> k & 1)
      hturn(p, bits + 32 * k);
}

// Row g's factors into s_hch / s_hcl (cos) and s_hsh / s_hsl (sin, its sign baked in: out = y c + pair_swap(y) s), lanes
// 0-95. tab: BIT (element 0), req: the request (element 1). fresh: the op's first row on this core (built from the
// tables); rope false: the identity (the norm alone; req is not read).
static __attribute__((noinline)) void h3_rope_token(const float *__restrict tab, const float *__restrict req, int g,
                                                    int n_txt, bool rope, bool fresh) {
  const float *dbit = req + H3T_DBIT;
  int b0 = 0, nb = 3;                        // the blocks to split again: [b0, b0 + nb)
  if (!rope) {                               // the norm alone: cos 1, sin 0, set at the op's first row
    s_hrow = -1;
    if (!fresh)
      return;
    for (int p = 0; p < 48; p += 16)
      hblock(p, nullptr, tab, 0);
  } else {
    const bool next = !fresh && g == s_hrow + 2, after_txt = s_hrow < n_txt;
    s_hrow = g;
    if (g < n_txt) {
      if (next && g <= 511) {                // the text row before it times BIT[1]: block t alone
        hturn(0, tab + 32);
        nb = 1;
      } else {
        hblock(0, nullptr, tab, g < 0 ? 0 : g > 511 ? 511 : g);
        hblock(16, nullptr, tab, 0);
        hblock(32, nullptr, tab, 0);
      }
    } else {
      int gw = *(const int *)req;
      if (gw < 1)
        gw = 1;
      if (next && !after_txt && s_hcol + 2 < gw && s_hcol + 2 <= 511) {
        s_hcol += 2;                         // c + 2 in the same grid row: block w times DBIT[1]
        hturn(32, dbit + 32);
        b0 = 2;
        nb = 1;
      } else {
        const int k = g - n_txt, r = k / gw, c = k - r * gw;
        s_hcol = c;
        hblock(0, req + H3T_LT, tab, 0);
        hblock(16, req + H3T_BH, dbit, r > 511 ? 511 : r);
        hblock(32, req + H3T_BW, dbit, c > 511 ? 511 : c);
      }
    }
  }
  // pair 16 b + j -> lanes 32 b + 2 j, + 1: cos (c, c), sin (-s, s); bf16 hi, lo = fp32 - hi
  const VF16 zero = aie::zeros<float, 16>();
  for (int b = b0; b < b0 + nb; b++) {
    const VF16 c = aie::load_v<16>(s_hc + 16 * b), s = aie::load_v<16>(s_hs + 16 * b);
    const auto cc = aie::interleave_zip(c, c, 1);
    const auto ss = aie::interleave_zip(aie::sub(zero, s), s, 1);
    AC ac, as;
    ac.from_vector(aie::concat(cc.first, cc.second));
    as.from_vector(aie::concat(ss.first, ss.second));
    const VB ch = ac.to_vector<bfloat16>(), sh = as.to_vector<bfloat16>();
    aie::store_v(s_hch + 32 * b, ch);
    aie::store_v(s_hcl + 32 * b, aie::sub(ac, ch).to_vector<bfloat16>());
    aie::store_v(s_hsh + 32 * b, sh);
    aie::store_v(s_hsl + 32 * b, aie::sub(as, sh).to_vector<bfloat16>());
  }
}

// m / 128 for a head's sum of squares m >= 0: its exponent less 7, exact (ACE-Step's div_hd: a float multiply is a
// library call on this core)
static inline float h3_div_hd(float m) {
  const int b = __builtin_bit_cast(int, m);
  if (b < (8 << 23))
    return 0.0f;
  return b < (255 << 23) ? __builtin_bit_cast(float, b - (7 << 23)) : m;
}

// 1 / rms of the head of 128 at xh (eps 1e-5) as bf16 hi + lo
static inline Split h3_head_rstd(const bfloat16 *__restrict xh) {
  const VB v0 = aie::load_v<32>(xh), v1 = aie::load_v<32>(xh + 32), v2 = aie::load_v<32>(xh + 64),
           v3 = aie::load_v<32>(xh + 96);
  AC q0 = aie::mul(v0, v0), q1 = aie::mul(v1, v1);
  q0 = aie::mac(q0, v2, v2);
  q1 = aie::mac(q1, v3, v3);
  return split(aie::invsqrt(h3_div_hd(aie::reduce_add(aie::add(q0, q1).to_vector<float>())) + EPS_H3));
}

// One head: t = bf16(bf16(x rs) w); dims 0-95 (the interleaved pairs) out = t c + pair_swap(t) s (c, s: the row's
// factors as bf16 hi + lo), dims 96-127 out = t
static inline void h3_head_apply(const bfloat16 *__restrict xh, bfloat16 *__restrict yh,
                                 const bfloat16 *__restrict w, Split rs, const bfloat16 *__restrict ch,
                                 const bfloat16 *__restrict cl, const bfloat16 *__restrict sh,
                                 const bfloat16 *__restrict sl) {
  const AC z = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(full)
  for (int j = 0; j < 3; j++) {
    const VB t = aie::mul(mac_s(z, aie::load_v<32>(xh + 32 * j), rs).to_vector<bfloat16>(),
                          aie::load_v<32>(w + 32 * j)).to_vector<bfloat16>();
    const VB ts = pair_swap(t);
    AC o = aie::mul(t, aie::load_v<32>(ch + 32 * j));
    o = aie::mac(o, t, aie::load_v<32>(cl + 32 * j));
    o = aie::mac(o, ts, aie::load_v<32>(sh + 32 * j));
    o = aie::mac(o, ts, aie::load_v<32>(sl + 32 * j));
    aie::store_v(yh + 32 * j, o.to_vector<bfloat16>());
  }
  aie::store_v(yh + 96, aie::mul(mac_s(z, aie::load_v<32>(xh + 96), rs).to_vector<bfloat16>(),
                                 aie::load_v<32>(w + 96)).to_vector<bfloat16>());
}

// RMSNorm (weight w) then the row's turn, `heads` heads of 128, two at a time so that their dependency chains overlap;
// the factor and weight loads indexed by a volatile zero read per pair (ACE-Step's aqk_heads: else they are hoisted
// out of the loop and spilled)
static volatile int s_hzero = 0;
static __attribute__((noinline)) void hqk_heads(const bfloat16 *__restrict x, bfloat16 *__restrict y,
                                                const bfloat16 *__restrict w, int heads) {
  for (int h = 0; h < heads; h += 2) {
    const int z = s_hzero;
    const bfloat16 *__restrict ch = s_hch + z, *__restrict cl = s_hcl + z, *__restrict sh = s_hsh + z,
                               *__restrict sl = s_hsl + z, *__restrict wz = w + z;
    const bfloat16 *__restrict x0 = x + h * HD;
    if (h + 1 < heads) {
      const Split r0 = h3_head_rstd(x0), r1 = h3_head_rstd(x0 + HD);
      h3_head_apply(x0, y + h * HD, wz, r0, ch, cl, sh, sl);
      h3_head_apply(x0 + HD, y + (h + 1) * HD, wz, r1, ch, cl, sh, sl);
    } else {
      h3_head_apply(x0, y + h * HD, wz, h3_head_rstd(x0), ch, cl, sh, sl);
    }
  }
}
#ifdef EW_H3V
// MiniMax-H3-Video's RoPE (R_ROPE 13, "h3v"; diffusers transformer_minimax_h3.py MiniMaxH3RotaryPosEmbed and the modular
// pipeline's build_packed_sequence): the image model's turn (h3_rope_token's blocks t, h, w of 16 pairs) over the video
// model's rows [text window | audio segment | video], all three in one dispatch. Element 1 (the request's, make_test.py
// h3v_rope_request) holds the row layout as int32 words (H3V_*) and fp32 tables of cos[16] sin[16] (H3VT_*): LT of L f,
// BH of o_h f, BW of o_w f, BWR of (o_w + (grid_w - 1) D) f, DBIT[k] of 2^k D f (k < 9), FBIT[k] of 85 2^k / 3 f (k < 5)
// and FS5[m] of 5 S5[m] / 3 f (m < 5, S5 = 0, 1, 5, 9, 13); element 0's BIT[k] of 2^k f run to k < 11. Row g < a0 (the
// text window, then the audio segment's padding) is at (g, 0, 0); audio row g < v0, k = g - a0, channel ch = k >= A,
// latent i = k - ch A, at (L + i, 0, ch ? BWR : BW); video row g, k = g - v0 = f tpf + r grid_w + c, f = 5 q + m, at (L
// + 85 / 3 q + 5 / 3 S5[m], o_h + r D, o_w + c D) (the model's L + 5 / 3 S(f), S(f) = 17 q + S5[m] the pixel frames
// before latent frame f). Clamped: g and i to 2047, q to 31, r and c to 511 (rows past the video continue its frames:
// padding, only finite). A core's rows are 2 apart: a row is the last one's turn times BIT[1] (text and audio: block t)
// or DBIT[1] (a video token after the one before it in its grid row: block w) while it stays in the run of the last row
// built from the tables (s_vlast: that run's last row); any other row is built from the tables again.
constexpr int ROPE_H3V = 13;                 // dit_ew.py R_ROPE "h3v"
constexpr int H3V_TMAX = 2047;               // element 0's BIT[k], k < 11: the text and audio positions
enum { H3V_GW = 0, H3V_TPF = 2, H3V_A = 4, H3V_A0 = 7, H3V_V0 = 8 };   // element 1's int32 words the kernel reads
constexpr int H3VT_LT = 16, H3VT_BH = 48, H3VT_BW = 80, H3VT_BWR = 112, H3VT_DBIT = 144, H3VT_FBIT = 432,
              H3VT_FS5 = 592;                // floats in element 1
static int s_vlast;                          // the last row of the run of the last row built from the tables

// hturn, one copy (its h3v callers would inline it several times)
static __attribute__((noinline)) void hvturn(int p, const float *__restrict e) { hturn(p, e); }

// block t of a text or audio row: the entry e (null: the identity) turned by element 0's BIT of position p < 2048
// (hblock's nine bits, then bits 9 and 10)
static __attribute__((noinline)) void hvtime(const float *__restrict e, const float *__restrict tab, int p) {
  hblock(0, e, tab, p & 511);
  if (p & 512)
    hvturn(0, tab + 32 * 9);
  if (p & 1024)
    hvturn(0, tab + 32 * 10);
}

// Row g's factors into s_hch / s_hcl (cos) and s_hsh / s_hsl (sin, its sign baked in), lanes 0-95, as h3_rope_token's.
// tab: element 0's BIT tables, req: the request (element 1). fresh: the op's first row on this core.
static __attribute__((noinline)) void h3v_rope_token(const float *__restrict tab, const float *__restrict req, int g,
                                                     bool fresh) {
  const int *__restrict hd = (const int *)req;
  const int a0 = hd[H3V_A0], v0 = hd[H3V_V0];
  int b0 = 0, nb = 3;                        // the blocks to split again: [b0, b0 + nb)
  if (!fresh && g == s_hrow + 2 && g <= s_vlast) {
    if (g < v0) {                            // text, audio: position + 2, block t times BIT[1]
      hvturn(0, tab + 32);
      nb = 1;
    } else {                                 // c + 2 in the same grid row: block w times DBIT[1]
      hvturn(32, req + H3VT_DBIT + 32);
      b0 = 2;
      nb = 1;
    }
  } else if (g < a0) {                       // the text window and the audio segment's padding: (g, 0, 0)
    hvtime(nullptr, tab, g < 0 ? 0 : g > H3V_TMAX ? H3V_TMAX : g);
    hblock(16, nullptr, tab, 0);
    hblock(32, nullptr, tab, 0);
    s_vlast = a0 - 1 < H3V_TMAX ? a0 - 1 : H3V_TMAX;
  } else if (g < v0) {                       // audio: (L + i, 0, BW or BWR)
    const int na = hd[H3V_A], k = g - a0, ch = k >= na, i = ch ? k - na : k;
    hvtime(req + H3VT_LT, tab, i > H3V_TMAX ? H3V_TMAX : i);
    hblock(16, nullptr, tab, 0);
    hblock(32, req + (ch ? H3VT_BWR : H3VT_BW), tab, 0);
    const int end = ch ? v0 - 1 : a0 + na - 1, lim = g - i + H3V_TMAX;     // the channel's last row; the clamp's
    s_vlast = end < lim ? end : lim;
  } else {                                   // video: (L + 85 / 3 q + 5 / 3 S5[m], o_h + r D, o_w + c D)
    int gw = hd[H3V_GW], tpf = hd[H3V_TPF];
    if (gw < 1)
      gw = 1;
    if (tpf < 1)
      tpf = 1;
    const int k = g - v0, f = k / tpf, rem = k - f * tpf, r = rem / gw, c = rem - r * gw, q = f / 5, m = f - 5 * q;
    hblock(0, req + H3VT_LT, req + H3VT_FBIT, q > 31 ? 31 : q);
    if (m)
      hvturn(0, req + H3VT_FS5 + 32 * m);
    hblock(16, req + H3VT_BH, req + H3VT_DBIT, r > 511 ? 511 : r);
    hblock(32, req + H3VT_BW, req + H3VT_DBIT, c > 511 ? 511 : c);
    const int end = g - c + gw - 1, lim = g - c + 511;                     // the grid row's last token; the clamp's
    s_vlast = end < lim ? end : lim;
  }
  s_hrow = g;
  // pair 16 b + j -> lanes 32 b + 2 j, + 1: cos (c, c), sin (-s, s); bf16 hi, lo = fp32 - hi
  const VF16 zero = aie::zeros<float, 16>();
  for (int b = b0; b < b0 + nb; b++) {
    const VF16 c = aie::load_v<16>(s_hc + 16 * b), s = aie::load_v<16>(s_hs + 16 * b);
    const auto cc = aie::interleave_zip(c, c, 1);
    const auto ss = aie::interleave_zip(aie::sub(zero, s), s, 1);
    AC ac, as;
    ac.from_vector(aie::concat(cc.first, cc.second));
    as.from_vector(aie::concat(ss.first, ss.second));
    const VB ch = ac.to_vector<bfloat16>(), sh = as.to_vector<bfloat16>();
    aie::store_v(s_hch + 32 * b, ch);
    aie::store_v(s_hcl + 32 * b, aie::sub(ac, ch).to_vector<bfloat16>());
    aie::store_v(s_hsh + 32 * b, sh);
    aie::store_v(s_hsl + 32 * b, aie::sub(as, sh).to_vector<bfloat16>());
  }
}
#endif // EW_H3V
#elif defined(EW_MOSS)
// MOSS-Image's RoPE: rotate-half pairs (i, i + 64); dim i < 64 is band i % 16 of axis i / 16 (r, f,
// h, w), f_k = 10000^(-k / 16) on every axis. The model's positions: text token j at (0, j, 0, 0),
// image token (h, w) of an H x W grid at (0, L, h - (H - 1) / 2, w - (W - 1) / 2), L the prompt's
// tokens. Attention sees position differences only, so each axis is shifted: text (0, j, (H - 1) / 2,
// (W - 1) / 2), image (0, L, h, w) -- integers but the text's half-integer h and w: the tables hold
// HALF angles (p f_k / 2) and the kernel turns 2j, H - 1, W - 1 and 2L, 2h, 2w. Rows are [text 512 |
// image]: a text row j >= L (the window's padding) is the identity; image rows past the image are
// padding (turned as if they continued the grid: they only have to stay finite).
// An edit's references (moss_pipeline EDIT_NOTES) are a qk op of their own whose rows start at tok0 =
// MOSS_REF: row g = MOSS_REF + j of the reference part, n_txt its padding rows (they are the identity),
// n_img a reference's tokens (the image's grid), so k = j - n_txt is token k % n_img of reference k / n_img,
// at the model's (1 + k / n_img, 0, h - (H - 1) / 2, w - (W - 1) / 2): shifted as the image's, (2 (1 + k /
// n_img), 0, 2h, 2w) in half steps.
// Table: cos[16] sin[16] of (64a | 8b | c) f / 2 with a < 32, b < 8, c < 8 (half positions < 2048).
constexpr int MOSS_TXT = 512;
constexpr int MOSS_REF = 16384;
constexpr int MROPE_MID = 32 * 32, MROPE_LOW = MROPE_MID + 8 * 32; // floats
static __attribute__((noinline)) void mrope_axis(const float *__restrict tab, int axis, int p) {
  if (p < 0)
    p = 0;
  if (p > 2047)
    p = 2047;
  const float *pa = tab + (p >> 6) * 32, *pb = tab + MROPE_MID + ((p >> 3) & 7) * 32,
              *pc = tab + MROPE_LOW + (p & 7) * 32;
  VF16 c = aie::load_v<16>(pa), s = aie::load_v<16>(pa + 16);
  for (const float *q : {pb, pc}) {
    const VF16 cq = aie::load_v<16>(q), sq = aie::load_v<16>(q + 16);
    const VF16 cn = aie::sub(mulf(c, cq), mulf(s, sq));
    s = aie::add(mulf(s, cq), mulf(c, sq));
    c = cn;
  }
  aie::store_v(s_c + 16 * axis, c);
  aie::store_v(s_s + 16 * axis, s);
}

// Row g's factors into s_chi / s_clo (cos) and s_shi / s_slo (sin), dims 0..63 (qk_heads_half's).
static __attribute__((noinline)) void moss_rope_token(const float *__restrict tab, int g, int n_txt, int grid_w,
                                                      int n_img) {
  if (grid_w < 1)
    grid_w = 1;
  const VF16 one = aie::broadcast<float, 16>(1.0f), zero = aie::zeros<float, 16>();
  aie::store_v(s_c, one);
  aie::store_v(s_s, zero);
  if (g >= MOSS_REF) {
    const int k = g - MOSS_REF - n_txt;
    for (int i = 16; i < 64; i += 16) {
      aie::store_v(s_c + i, one);
      aie::store_v(s_s + i, zero);
    }
    if (k >= 0) {
      const int n = n_img < 1 ? 1 : n_img, r = k / n, t = k - r * n, h = t / grid_w;
      mrope_axis(tab, 0, 2 * (r + 1));
      mrope_axis(tab, 2, 2 * h);
      mrope_axis(tab, 3, 2 * (t - h * grid_w));
    }
  } else if (g < MOSS_TXT && g >= n_txt) {
    for (int i = 16; i < 64; i += 16) {
      aie::store_v(s_c + i, one);
      aie::store_v(s_s + i, zero);
    }
  } else if (g < MOSS_TXT) {
    mrope_axis(tab, 1, 2 * g);
    mrope_axis(tab, 2, n_img / grid_w - 1);
    mrope_axis(tab, 3, grid_w - 1);
  } else {
    const int k = g - MOSS_TXT, h = k / grid_w;
    mrope_axis(tab, 1, 2 * n_txt);
    mrope_axis(tab, 2, 2 * h);
    mrope_axis(tab, 3, 2 * (k - h * grid_w));
  }
  for (int i = 0; i < 64; i += 16) {
    aie::accum<accfloat, 16> c, sn;
    c.from_vector(aie::load_v<16>(s_c + i));
    sn.from_vector(aie::load_v<16>(s_s + i));
    aie::store_v(s_chi + i, c.template to_vector<bfloat16>());
    aie::store_v(s_shi + i, sn.template to_vector<bfloat16>());
  }
  for (int i = 0; i < 64; i++) {
    s_clo[i] = (bfloat16)(s_c[i] - float(s_chi[i]));
    s_slo[i] = (bfloat16)(s_s[i] - float(s_shi[i]));
  }
}
#elif defined(EW_QWEN21)
// Qwen-Image 2.1's RoPE: interleaved pairs (2i, 2i + 1) on three axes, frame (pairs 0-7, f = 10000^(-k / 8)),
// height (pairs 8-35) and width (pairs 36-63, both f = 10000^(-k / 28)). The model's positions: text token p at
// (p, p, p), the image's token (h, w) of an H x W grid at (L, h - ceil(H / 2), w - ceil(W / 2)) after L text
// tokens. Attention sees differences only, so the height and width axes are shifted by ceil(H / 2) and
// ceil(W / 2): text (p, p + cH, p + cW), image (L, h, w), whole and >= 0. Three row modes (R_ROPE): 6 the text
// rows (row g is token g; n_img / grid_w give H, W), 7 the image rows (row g is image token g, L = n_txt; rows past
// the image continue the grid: they are padding and only have to stay finite), 15 an edit's prefix of text and
// reference rows (below).
// Tables (fp32, parameter elements 1-2), 3 levels of (64a | 8b | c) with a < 16, b < 8, c < 8 (positions < 1024,
// clamped past it): the frame's entries cos[16] sin[16] (8 lanes used), then height / width's cos[32] sin[32] (28).
constexpr int QR_HW = 32 * 32;                 // the height / width table, after the frame's 32 entries of 32 floats
alignas(64) static float s_qc[32], s_qs[32];
// cos, sin of position p over 16 lanes of a table whose entries are `stride` floats (cos at 0, sin at stride / 2),
// lanes from `lane0`, into s_qc / s_qs at `out`
static QR_SMALL void qr_angle(const float *__restrict tab, int stride, int lane0, int p, int out) {
  if (p < 0)
    p = 0;
  if (p > 1023)
    p = 1023;
  const int half = stride / 2;
  const float *pa = tab + (p >> 6) * stride + lane0, *pb = tab + (16 + ((p >> 3) & 7)) * stride + lane0,
              *pc = tab + (24 + (p & 7)) * stride + lane0;
  VF16 c = aie::load_v<16>(pa), s = aie::load_v<16>(pa + half);
  for (const float *q : {pb, pc}) {
    const VF16 cq = aie::load_v<16>(q), sq = aie::load_v<16>(q + half);
    const VF16 cn = aie::sub(mulf(c, cq), mulf(s, sq));
    s = aie::add(mulf(s, cq), mulf(c, sq));
    c = cn;
  }
  aie::store_v(s_qc + out, c);
  aie::store_v(s_qs + out, s);
}

// Pairs [p0, p0 + n) of s_c / s_s from lanes [l0, l0 + n) of s_qc / s_qs, interleaved: out = y c + swap(y) s.
static inline void qr_put(int p0, int l0, int n) {
  for (int i = 0; i < n; i++) {
    const float c = s_qc[l0 + i], s = s_qs[l0 + i];
    s_c[2 * (p0 + i)] = c;
    s_c[2 * (p0 + i) + 1] = c;
    s_s[2 * (p0 + i)] = -s;
    s_s[2 * (p0 + i) + 1] = s;
  }
}

// Mode 15, an edit's prefix (qwen21_pipeline.py EDIT_NOTES): the transformer's rows of the text and the references
// in their order, QWEN21_EDIT_LEAD text rows, then n_txt references of n_img latent tokens (the image's grid, grid_w
// wide), QWEN21_EDIT_GAP text rows after each but the last, then the rest of the text. A reference's token (h, w) at
// (b, h, w), b its frame position; a text row at p as mode 6, p its token's place less what the references before it
// take beyond max(H, W) positions each (make_test.py qwen21_prefix_positions).
constexpr int QWEN21_EDIT_LEAD = 8, QWEN21_EDIT_GAP = 6;

static QR_SMALL void qwen21_rope_token(const float *__restrict tab, int g, int mode, int n_txt, int grid_w,
                                        int n_img) {
  if (grid_w < 1)
    grid_w = 1;
  const int gh = n_img / grid_w;
  int pf, ph, pw;
  if (mode == 7) {
    pf = n_txt;
    ph = g / grid_w;
    pw = g - ph * grid_w;
  } else {
    int p = g;
    pf = -1;
    if (mode == 15 && g >= QWEN21_EDIT_LEAD && n_img > 0) {
      const int rel = g - QWEN21_EDIT_LEAD, per = n_img + QWEN21_EDIT_GAP, k = rel / per, w = rel - k * per;
      const int m = gh > grid_w ? gh : grid_w;
      if (k < n_txt && w < n_img) {
        pf = QWEN21_EDIT_LEAD + k * (m + QWEN21_EDIT_GAP);
        ph = w / grid_w;
        pw = w - ph * grid_w;
      } else {
        p = g - (k < n_txt ? k + 1 : n_txt) * (n_img - m);
      }
    }
    if (pf < 0) {
      pf = p;
      ph = p + (gh + 1) / 2;
      pw = p + (grid_w + 1) / 2;
    }
  }
  qr_angle(tab, 32, 0, pf, 0);
  qr_put(0, 0, 8);
  qr_angle(tab + QR_HW, 64, 0, ph, 0);
  qr_angle(tab + QR_HW, 64, 16, ph, 16);
  qr_put(8, 0, 28);
  qr_angle(tab + QR_HW, 64, 0, pw, 0);
  qr_angle(tab + QR_HW, 64, 16, pw, 16);
  qr_put(36, 0, 28);
  rope_split();
}
#elif !defined(EW_ZIMAGE) && !defined(EW_ANIMA) && !defined(EW_KREA)
// One axis turned by position p = 64 hi + lo: FINE[lo] and COARSE[hi] by one angle addition
// (cos(a+b) = ca cb - sa sb, sin(a+b) = sa cb + ca sb; exact for hi = 0, whose cos is 1 and sin 0).
// p < 512 (8176 px of image). A position past the tables is clamped: the rows that pad a
// sequence to its kernel's length lie past the image and only have to stay finite. One copy
// for the three axes that use it: the core's program memory is nearly full.
static __attribute__((noinline)) void rope_pos(const float *__restrict tab, int axis, int p) {
#ifdef EW_FLUX3
  if (p > 1023)
    p = 1023;
#else
  if (p > 511)
    p = 511;
#endif
  const float *ph = tab + ROPE_COARSE + (p >> 6) * 32, *pl = tab + ROPE_FINE + (p & 63) * 32;
  VF16 ca = aie::load_v<16>(ph), sa = aie::load_v<16>(ph + 16);
  VF16 cb = aie::load_v<16>(pl), sb = aie::load_v<16>(pl + 16);
  rope_axis(axis, aie::sub(mulf(ca, cb), mulf(sa, sb)), aie::add(mulf(sa, cb), mulf(ca, sb)));
}

// The grid is grid_w tokens wide and as tall as the image; n_img is the generated image's
// token count when a reference follows it (0: none), so the grid need not be square.
static __attribute__((noinline)) void rope_token(const float *__restrict tab, int g, int n_txt, int grid_w, int n_img) {
  const VF16 one = aie::broadcast<float, 16>(1.0f), zero = aie::zeros<float, 16>();
  for (int a = 0; a < 4; a++)
    rope_axis(a, one, zero);
  if (g < n_txt) {
#ifdef EW_FLUX3
    rope_pos(tab, 3, 2 * g);
#else
    rope_pos(tab, 3, g);
#endif
  } else {
    int k = g - n_txt;
    if (grid_w < 1)
      grid_w = 1;
    // the references follow the image, each of its size: reference r (from 1) turns axis 0 by REF_T * r
    int ref = 0;
    if (n_img > 0)
      while (k >= n_img) {
        k -= n_img;
        ref++;
      }
#ifdef EW_FLUX3
    if (ref) { // FLUX.3: l = -r, a negative angle: axis 3's sines change sign
      rope_pos(tab, 3, 2 * ref);
      for (int i = 0; i < 32; i += 16)
        aie::store_v(s_s + 96 + i, aie::sub(aie::zeros<float, 16>(), aie::load_v<16>(s_s + 96 + i)));
    }
#else
    if (ref)
      rope_pos(tab, 0, REF_T * ref);
#endif
    const int h = k / grid_w, w = k - h * grid_w;
    rope_pos(tab, 1, h);
    rope_pos(tab, 2, w);
  }
  rope_split();
}
#elif defined(EW_ANIMA)
// Anima's RoPE (Cosmos-Predict2's, one frame): three axes of 22, 21 and 21 pairs (t, h, w). The
// model pairs dim i with dim i + 64; the weights are packed with q's and k's output channels
// permuted to interleaved pairs (anima_pipeline.py), so pair p is dims (2p, 2p + 1) here. t is 0
// (the identity: pairs 0-21), h is pairs 22-42 and w pairs 43-63, which do not fall on the 16-pair
// blocks a vector holds: as for Z-Image a block's turn is the product of "terms", one table each
// (lanes of another axis hold the identity):
//   table 0: h pairs 0-9 -> block 1 lanes 6-15       table 1: h pairs 10-20 -> block 2 lanes 0-10
//   table 2: w pairs 0-4 -> block 2 lanes 11-15      table 3: w pairs 5-20 -> block 3
// A table is 3 levels, cos[16] sin[16] of (64a | 8b | c) * f with a < 4, b < 8, c < 8: positions
// < 256 (a 4096 px side), clamped past it. The four tables (2560 floats) do not fit the two
// parameter elements after the weights at EL 2048, so they start right after wq / wk in element 0.
constexpr int AROPE_MID = 4 * 32, AROPE_LOW = AROPE_MID + 8 * 32, AROPE_TABLE = AROPE_LOW + 8 * 32;
alignas(64) static float s_zc[16], s_zs[16];
static __attribute__((noinline)) void arope_term(const float *__restrict tab, int p, bool first) {
  if (p > 255) p = 255;
  const float *pa = tab + (p >> 6) * 32, *pb = tab + AROPE_MID + ((p >> 3) & 7) * 32,
              *pc = tab + AROPE_LOW + (p & 7) * 32;
  VF16 c = aie::load_v<16>(pa), s = aie::load_v<16>(pa + 16);
  for (const float *q : {pb, pc}) {
    const VF16 cq = aie::load_v<16>(q), sq = aie::load_v<16>(q + 16);
    const VF16 cn = aie::sub(mulf(c, cq), mulf(s, sq));
    s = aie::add(mulf(s, cq), mulf(c, sq));
    c = cn;
  }
  if (!first) {
    const VF16 c0 = aie::load_v<16>(s_zc), s0 = aie::load_v<16>(s_zs);
    const VF16 cn = aie::sub(mulf(c0, c), mulf(s0, s));
    s = aie::add(mulf(s0, c), mulf(c0, s));
    c = cn;
  }
  aie::store_v(s_zc, c);
  aie::store_v(s_zs, s);
}

// Rows are [image | padding]: row g < n_img is image token (0, g / grid_w, g % grid_w); the rows
// after it get the identity. n_img = 0 is a per-head RMSNorm with no RoPE at all (the cross
// attention's q and k).
static __attribute__((noinline)) void anima_rope_token(const float *__restrict tab, int g, int grid_w, int n_img) {
  const VF16 one = aie::broadcast<float, 16>(1.0f), zero = aie::zeros<float, 16>();
  rope_axis(0, one, zero);
  if (g >= n_img) {
    for (int a = 1; a < 4; a++)
      rope_axis(a, one, zero);
  } else {
    if (grid_w < 1)
      grid_w = 1;
    const int h = g / grid_w, w = g - h * grid_w;
    arope_term(tab, h, true);
    rope_axis(1, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
    arope_term(tab + AROPE_TABLE, h, true);
    arope_term(tab + 2 * AROPE_TABLE, w, false);
    rope_axis(2, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
    arope_term(tab + 3 * AROPE_TABLE, w, true);
    rope_axis(3, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
  }
  rope_split();
}
#else
// Z-Image's RoPE: three axes of 16, 24 and 24 pairs (dims 32, 48, 48), which do not fall on the
// 16-pair blocks a vector holds. So a block's turn is the product of "terms": term k turns
// block ZT_BLOCK[k] by a position, from table k (ZROPE: 3 levels of 8 entries, cos[16] sin[16]
// of (64a | 8b | c) * f; lanes that belong to another axis hold the identity, cos 1 sin 0).
//   table 0: axis 0 -> block 0      table 1: axis 1 pairs 0-15 -> block 1
//   table 2: axis 1 pairs 16-23 -> block 2 lanes 0-7     table 3: axis 2 pairs 0-7 -> block 2 lanes 8-15
//   table 4: axis 2 pairs 8-23 -> block 3
// Positions < 512. A block's (c, s) is kept in s_zc / s_zs between its terms.
constexpr int ZROPE_TABLE = 3 * 8 * 32;
alignas(64) static float s_zc[16], s_zs[16];
static __attribute__((noinline)) void zrope_term(const float *__restrict tab, int p, bool first) {
  if (p > 511) p = 511;
  const float *pa = tab + (p >> 6) * 32, *pb = tab + 256 + ((p >> 3) & 7) * 32, *pc = tab + 512 + (p & 7) * 32;
  VF16 c = aie::load_v<16>(pa), s = aie::load_v<16>(pa + 16);
  for (const float *q : {pb, pc}) {
    const VF16 cq = aie::load_v<16>(q), sq = aie::load_v<16>(q + 16);
    const VF16 cn = aie::sub(mulf(c, cq), mulf(s, sq));
    s = aie::add(mulf(s, cq), mulf(c, sq));
    c = cn;
  }
  if (!first) {
    const VF16 c0 = aie::load_v<16>(s_zc), s0 = aie::load_v<16>(s_zs);
    const VF16 cn = aie::sub(mulf(c0, c), mulf(s0, s));
    s = aie::add(mulf(s0, c), mulf(c0, s));
    c = cn;
  }
  aie::store_v(s_zc, c);
  aie::store_v(s_zs, s);
}

#ifdef EW_KREA
// Krea 2's RoPE: Z-Image's axes (16, 24 and 24 pairs; theta 1000 in the tables) at positions (0, h, w)
// for an image token and (0, 0, 0) for a text token, so the first axis is always the identity and
// its table is left out: tables 0-3 here are Z-Image's 1-4. Rows are [image | the rest]: row g <
// n_img is image token (0, g / grid_w, g % grid_w), every other row (the bucket's padding, the
// text) the identity.
static __attribute__((noinline)) void krea_rope_token(const float *__restrict tab, int g, int grid_w, int n_img) {
  const VF16 one = aie::broadcast<float, 16>(1.0f), zero = aie::zeros<float, 16>();
  rope_axis(0, one, zero);
  if (g < 0 || g >= n_img) {
    for (int a = 1; a < 4; a++)
      rope_axis(a, one, zero);
  } else {
    if (grid_w < 1)
      grid_w = 1;
    const int h = g / grid_w, w = g - h * grid_w;
    zrope_term(tab, h, true);
    rope_axis(1, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
    zrope_term(tab + ZROPE_TABLE, h, true);
    zrope_term(tab + 2 * ZROPE_TABLE, w, false);
    rope_axis(2, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
    zrope_term(tab + 3 * ZROPE_TABLE, w, true);
    rope_axis(3, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
  }
  rope_split();
}
#else
// Rows are [image | image padding | caption | padding]: row g < n_img is image token
// (cap_pos, g / grid_w, g % grid_w); the model pads the image to a multiple of 32 tokens with its
// pad token at (0, 0, 0), the identity; the rows after that are caption tokens (1, 0, 0), (2, 0, 0)..
// cap_pos is the padded caption length + 1, up to 513: a first coordinate past the tables' 511 is
// turned in two terms.
static __attribute__((noinline)) void zimage_rope_token(const float *__restrict tab, int g, int cap_pos, int grid_w, int n_img) {
  const VF16 one = aie::broadcast<float, 16>(1.0f), zero = aie::zeros<float, 16>();
  const bool image = g < n_img;
  const int cap0 = (n_img + 31) & ~31;
  if (grid_w < 1)
    grid_w = 1;
  const int h = image ? g / grid_w : 0, w = image ? g - h * grid_w : 0;
  const int p0 = image ? cap_pos : g < cap0 ? 0 : g - cap0 + 1;
  zrope_term(tab, p0 > 511 ? 511 : p0, true);
  if (p0 > 511)
    zrope_term(tab, p0 - 511, false);
  rope_axis(0, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
  if (!image) {
    for (int a = 1; a < 4; a++)
      rope_axis(a, one, zero);
  } else {
    zrope_term(tab + ZROPE_TABLE, h, true);
    rope_axis(1, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
    zrope_term(tab + 2 * ZROPE_TABLE, h, true);
    zrope_term(tab + 3 * ZROPE_TABLE, w, false);
    rope_axis(2, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
    zrope_term(tab + 4 * ZROPE_TABLE, w, true);
    rope_axis(3, aie::load_v<16>(s_zc), aie::load_v<16>(s_zs));
  }
  rope_split();
}
#endif // EW_KREA
#endif

#if defined(EW_ANIMA) || defined(EW_KREA) || defined(EW_QWEN21) || defined(EW_ASR)
// Anima's MLP activation (and Krea 2's and Qwen-Image 2.1's text projection's), the exact (erf) GELU, in place of SiLU in
// un_row: aie2p's tanh and exp2 are too coarse for it (ew.cc's header), so it is arithmetic only.
// gelu(x) = relu(x) - a Phi(-a), a = min(|x|, 4): the correction is at most 0.17, and -Phi(-a) is a
// degree 6 polynomial in a (weighted least squares on [0, 4]), Horner with the running value split
// into bf16 hi + lo. Within 4.3e-4 of the exact GELU before the result is rounded to bf16
// (make_test.py gelu_model). Krea 2's tanh-approximate GELU is within 3e-4 of the exact one.
constexpr float GELU_C[7] = {-0.4990483522415161f, 0.3853737711906433f,   0.05017339810729027f,
                             -0.14475251734256744f, 0.05918065086007118f, -0.010195006616413593f,
                             0.0006612308789044619f};
static inline VB gelu32(VB x) {
  VB a = aie::max(x, aie::mul(x, (bfloat16)-1.0f).to_vector<bfloat16>());
  a = aie::min(a, aie::broadcast<bfloat16, 32>((bfloat16)4.0f));
  AC p = acc_bcast(GELU_C[6]);
  for (int k = 5; k >= 0; k--) {
    const VB hi = p.to_vector<bfloat16>();
    const VB lo = aie::sub(p, hi).to_vector<bfloat16>();
    p = aie::mac(aie::mac(acc_bcast(GELU_C[k]), hi, a), lo, a);
  }
  const VB hi = p.to_vector<bfloat16>();
  const VB lo = aie::sub(p, hi).to_vector<bfloat16>();
  return aie::mac(aie::mac(acc_of(aie::max(x, aie::zeros<bfloat16, 32>())), hi, a), lo, a)
      .to_vector<bfloat16>();
}
#endif

// s_c / s_s as bf16 hi (vector), then lo = fp32 - hi rounded to bf16 (scalar, 2 x 128 per token).
static QR_SMALL void rope_split() {
  for (int i = 0; i < HD; i += 16) {
    aie::accum<accfloat, 16> c, sn;
    c.from_vector(aie::load_v<16>(s_c + i));
    sn.from_vector(aie::load_v<16>(s_s + i));
    aie::store_v(s_chi + i, c.template to_vector<bfloat16>());
    aie::store_v(s_shi + i, sn.template to_vector<bfloat16>());
  }
  for (int i = 0; i < HD; i++) {
    s_clo[i] = (bfloat16)(s_c[i] - float(s_chi[i]));
    s_slo[i] = (bfloat16)(s_s[i] - float(s_shi[i]));
  }
}

// (The qk helpers are noinline: qk_row calls each up to three times, and inlined copies
// overflow the core's 16 KB program memory.)
#ifdef EW_QWEN21
// Qwen-Image 2.1's text encoder (Qwen3-VL's language model): its positions reach 1023 in an edit's text pass, where
// the pictures' vision rows sit in the prompt, so its tables have T64[8..15] too, after T1 (make_test.py
// qwen_rope_tables(long=True); a text-to-image pass stays under 512 and never reads them).
constexpr int QROPE_T64B = 3 * 8 * 128;
alignas(64) static float s_vc[64], s_vs[64];

// cos / sin of g f_j, j < 64, into s_c / s_s (positions clamped to [0, 1023]).
static QR_SMALL void qwen_rope_angles(const float *__restrict tab, int g) {
  if (g < 0)
    g = 0;
  if (g > 1023)
    g = 1023;
  const int hi = g >> 6;
  const float *pa = tab + (hi < 8 ? QROPE_T64 + hi * 128 : QROPE_T64B + (hi - 8) * 128);
  const float *pb = tab + QROPE_T8 + ((g >> 3) & 7) * 128;
  const float *pc = tab + QROPE_T1 + (g & 7) * 128;
  for (int i = 0; i < 64; i += 16) {
    VF16 ca = aie::load_v<16>(pa + i), sa = aie::load_v<16>(pa + 64 + i);
    VF16 cb = aie::load_v<16>(pb + i), sb = aie::load_v<16>(pb + 64 + i);
    VF16 c1 = aie::sub(mulf(ca, cb), mulf(sa, sb)), s1 = aie::add(mulf(sa, cb), mulf(ca, sb));
    VF16 cc = aie::load_v<16>(pc + i), sc = aie::load_v<16>(pc + 64 + i);
    aie::store_v(s_c + i, aie::sub(mulf(c1, cc), mulf(s1, sc)));
    aie::store_v(s_s + i, aie::add(mulf(s1, cc), mulf(c1, sc)));
  }
}

// s_c / s_s into the hi / lo bf16 factors qk_heads_half reads.
static QR_SMALL void qwen_rope_split() {
  for (int i = 0; i < 64; i += 16) {
    aie::accum<accfloat, 16> c, sn;
    c.from_vector(aie::load_v<16>(s_c + i));
    sn.from_vector(aie::load_v<16>(s_s + i));
    aie::store_v(s_chi + i, c.template to_vector<bfloat16>());
    aie::store_v(s_shi + i, sn.template to_vector<bfloat16>());
  }
  for (int i = 0; i < 64; i++) {
    s_clo[i] = (bfloat16)(s_c[i] - float(s_chi[i]));
    s_slo[i] = (bfloat16)(s_s[i] - float(s_shi[i]));
  }
}

static void qwen_rope_token(const float *__restrict tab, int g) {
  qwen_rope_angles(tab, g);
  qwen_rope_split();
}

// Mode 14 ("qwen_vl"): the text pass of an edit, a prompt with n_ref pictures in it (qwen21_pipeline.py EDIT_NOTES,
// make_test.py qwen_vl_positions): QWEN_VL_LEAD text rows, then each picture's n_img vision rows (its merged grid,
// grid_w wide) and QWEN_VL_GAP text rows after each but the last, then the rest of the text. A text row turns by p, its
// place less what the pictures before it take beyond max(grid_h, grid_w) positions each; a vision token (h, w) of
// picture k by Qwen3-VL's interleaved MRoPE: pair j < 60 with j % 3 == 1 by b + h, with j % 3 == 2 by b + w, the
// others by b, b the picture's first position.
constexpr int QWEN_VL_LEAD = 22, QWEN_VL_GAP = 6;

// The lanes of pairs j < 60 with j % 3 == r, 16 a vector (Qwen3-VL's interleaved mrope_section (24, 20, 20)).
constexpr uint32_t mrope_lanes(int i, int r) {
  uint32_t m = 0;
  for (int l = 0; l < 16; l++)
    if (16 * i + l < 60 && (16 * i + l) % 3 == r)
      m |= 1u << l;
  return m;
}
static constexpr uint32_t kMropeH[4] = {mrope_lanes(0, 1), mrope_lanes(1, 1), mrope_lanes(2, 1), mrope_lanes(3, 1)};
static constexpr uint32_t kMropeW[4] = {mrope_lanes(0, 2), mrope_lanes(1, 2), mrope_lanes(2, 2), mrope_lanes(3, 2)};

static QR_SMALL void qwen_vl_rope_token(const float *__restrict tab, int g, int n_ref, int grid_w, int n_img) {
  if (grid_w < 1)
    grid_w = 1;
  const int rel = g - QWEN_VL_LEAD;
  if (rel < 0 || n_ref <= 0 || n_img <= 0) {
    qwen_rope_token(tab, g);
    return;
  }
  const int gh = n_img / grid_w, m = gh > grid_w ? gh : grid_w;
  const int per = n_img + QWEN_VL_GAP, k = rel / per, w = rel - k * per;
  if (k >= n_ref || w >= n_img) {
    qwen_rope_token(tab, g - (k < n_ref ? k + 1 : n_ref) * (n_img - m));
    return;
  }
  const int b = QWEN_VL_LEAD + k * (m + QWEN_VL_GAP), h = w / grid_w;
  // the h lanes' angles, then the t lanes' blended in, then the w lanes' (whole vectors, lanes by mask)
  qwen_rope_angles(tab, b + h);
  for (int i = 0; i < 64; i += 16) {
    aie::store_v(s_vc + i, aie::load_v<16>(s_c + i));
    aie::store_v(s_vs + i, aie::load_v<16>(s_s + i));
  }
  qwen_rope_angles(tab, b);
  for (int i = 0; i < 4; i++) {
    const aie::mask<16> mh = aie::mask<16>::from_uint32(kMropeH[i]);
    aie::store_v(s_vc + 16 * i, aie::select(aie::load_v<16>(s_c + 16 * i), aie::load_v<16>(s_vc + 16 * i), mh));
    aie::store_v(s_vs + 16 * i, aie::select(aie::load_v<16>(s_s + 16 * i), aie::load_v<16>(s_vs + 16 * i), mh));
  }
  qwen_rope_angles(tab, b + (w - h * grid_w));
  for (int i = 0; i < 4; i++) {
    const aie::mask<16> mw = aie::mask<16>::from_uint32(kMropeW[i]);
    aie::store_v(s_c + 16 * i, aie::select(aie::load_v<16>(s_vc + 16 * i), aie::load_v<16>(s_c + 16 * i), mw));
    aie::store_v(s_s + 16 * i, aie::select(aie::load_v<16>(s_vs + 16 * i), aie::load_v<16>(s_s + 16 * i), mw));
  }
  qwen_rope_split();
}
#else
// Qwen3 rotate-half RoPE factors for position g: cos/sin of g*f_j, j < 64, into
// s_chi/s_clo (cos) and s_shi/s_slo (sin), dims 0..63 (the pair (j, j+64) shares them).
static __attribute__((noinline)) void qwen_rope_token(const float *__restrict tab, int g) {
  const float *pa = tab + QROPE_T64 + (g >> 6) * 128;
  const float *pb = tab + QROPE_T8 + ((g >> 3) & 7) * 128;
  const float *pc = tab + QROPE_T1 + (g & 7) * 128;
  for (int i = 0; i < 64; i += 16) {
    VF16 ca = aie::load_v<16>(pa + i), sa = aie::load_v<16>(pa + 64 + i);
    VF16 cb = aie::load_v<16>(pb + i), sb = aie::load_v<16>(pb + 64 + i);
    VF16 c1 = aie::sub(mulf(ca, cb), mulf(sa, sb)), s1 = aie::add(mulf(sa, cb), mulf(ca, sb));
    VF16 cc = aie::load_v<16>(pc + i), sc = aie::load_v<16>(pc + 64 + i);
    aie::store_v(s_c + i, aie::sub(mulf(c1, cc), mulf(s1, sc)));
    aie::store_v(s_s + i, aie::add(mulf(s1, cc), mulf(c1, sc)));
  }
  for (int i = 0; i < 64; i += 16) {
    aie::accum<accfloat, 16> c, sn;
    c.from_vector(aie::load_v<16>(s_c + i));
    sn.from_vector(aie::load_v<16>(s_s + i));
    aie::store_v(s_chi + i, c.template to_vector<bfloat16>());
    aie::store_v(s_shi + i, sn.template to_vector<bfloat16>());
  }
  for (int i = 0; i < 64; i++) {
    s_clo[i] = (bfloat16)(s_c[i] - float(s_chi[i]));
    s_slo[i] = (bfloat16)(s_s[i] - float(s_shi[i]));
  }
}
#endif

// RMSNorm (weight w) then Qwen3 rotate-half RoPE of one row of `heads` heads:
// out[j] = t[j] c_j - t[j+64] s_j,  out[j+64] = t[j+64] c_j + t[j] s_j.
static __attribute__((noinline)) void qk_heads_half(const bfloat16 *__restrict x, bfloat16 *__restrict y,
                                 const bfloat16 *__restrict w, int heads) {
  for (int h = 0; h < heads; h++) {
    const bfloat16 *__restrict xh = x + h * HD;
    bfloat16 *__restrict yh = y + h * HD;
    AC q = aie::zeros<accfloat, 32>();
    for (int i = 0; i < HD; i += 32) {
      VB v = aie::load_v<32>(xh + i);
      q = aie::mac(q, v, v);
    }
    const Split rs = split(aie::invsqrt(aie::reduce_add(q.to_vector<float>()) *
                                            (1.0f / HD) + EPS));
    for (int i = 0; i < 64; i += 32) {
      VB lo = aie::mul(mac_s(aie::zeros<accfloat, 32>(), aie::load_v<32>(xh + i), rs)
                           .to_vector<bfloat16>(), aie::load_v<32>(w + i)).to_vector<bfloat16>();
      VB hi = aie::mul(mac_s(aie::zeros<accfloat, 32>(), aie::load_v<32>(xh + 64 + i), rs)
                           .to_vector<bfloat16>(), aie::load_v<32>(w + 64 + i)).to_vector<bfloat16>();
      VB ch = aie::load_v<32>(s_chi + i), cl = aie::load_v<32>(s_clo + i);
      VB sh = aie::load_v<32>(s_shi + i), sl = aie::load_v<32>(s_slo + i);
      AC o_lo = aie::mac(aie::mul(lo, ch), lo, cl);
      o_lo = aie::msc(aie::msc(o_lo, hi, sh), hi, sl);
      AC o_hi = aie::mac(aie::mul(hi, ch), hi, cl);
      o_hi = aie::mac(aie::mac(o_hi, lo, sh), lo, sl);
      aie::store_v(yh + i, o_lo.to_vector<bfloat16>());
      aie::store_v(yh + 64 + i, o_hi.to_vector<bfloat16>());
    }
  }
}

static inline void copy_heads(const bfloat16 *__restrict x, bfloat16 *__restrict y, int heads) {
  for (int i = 0; i < heads * HD; i += 32)
    aie::store_v(y + i, aie::load_v<32>(x + i));
}

// RMSNorm (weight w) then RoPE of one row of `heads` heads.
static __attribute__((noinline)) void qk_heads(const bfloat16 *__restrict x, bfloat16 *__restrict y,
                            const bfloat16 *__restrict w, int heads) {
  for (int h = 0; h < heads; h++) {
    const bfloat16 *__restrict xh = x + h * HD;
    bfloat16 *__restrict yh = y + h * HD;
    AC q = aie::zeros<accfloat, 32>();
    for (int i = 0; i < HD; i += 32) {
      VB v = aie::load_v<32>(xh + i);
      q = aie::mac(q, v, v);
    }
    const Split rs = split(aie::invsqrt(aie::reduce_add(q.to_vector<float>()) *
                                            (1.0f / HD) + EPS));
    for (int i = 0; i < HD; i += 32) {
      VB u = mac_s(aie::zeros<accfloat, 32>(), aie::load_v<32>(xh + i), rs)
                 .to_vector<bfloat16>();
      VB t = aie::mul(u, aie::load_v<32>(w + i)).to_vector<bfloat16>();
      VB ts = pair_swap(t);
      AC o = aie::mul(t, aie::load_v<32>(s_chi + i));
      o = aie::mac(o, t, aie::load_v<32>(s_clo + i));
      o = aie::mac(o, ts, aie::load_v<32>(s_shi + i));
      o = aie::mac(o, ts, aie::load_v<32>(s_slo + i));
      aie::store_v(yh + i, o.to_vector<bfloat16>());
    }
  }
}

static inline void zero_tail(bfloat16 *__restrict y, int from) {
  const VB z = aie::zeros<bfloat16, 32>();
  for (int i = from; i < EL; i += 32)
    aie::store_v(y + i, z);
}

#ifdef EW_LTX
// LTX-2.5's helpers (bin_row's hgate, res_ln_mod_row's q / k norms, un_row's GELU). An element is 16 heads of 128: half
// of the video stream's 4096 row (q, k, the attention output).
#ifdef EW_WAN
// MOSS-SoundEffect v2 (dit_ew.py EW_ROPE=wan): the same ops at EL 768, a 1536 row of 12 heads (hgate is not used)
static_assert(EL == 768, "EW_WAN is MOSS-SoundEffect v2's DiT at EW_EL 768");
#else
static_assert(EL == 2048, "EW_LTX is LTX-2.5's video stream at EW_EL 2048");
#endif
constexpr int LHEADS = EL / HD;              // heads in an element
constexpr int LTAB = EL / 2;                 // rope_tab: an element's pairs (cos at [0, LTAB), sin at [LTAB, EL))
// hgate: dit_ew.py's "heads" view hands an element of B a window of the gate logits whose first chunk (CHUNK = EL / 2)
// ends with the logits of the element's 16 heads
constexpr int LGATES = EL / 2 - LHEADS;
#ifdef EW_WAN
alignas(32) static bfloat16 s_lgh[16], s_lgl[16];             // hgate's 16-lane stores (not used at EL 768)
#else
alignas(32) static bfloat16 s_lgh[LHEADS], s_lgl[LHEADS];   // the element's 16 gates as bf16 hi + lo
#endif

// 2 sigmoid(x) of 16 lanes in fp32 (the per-head attention gate; the model's factor 2 makes a zero logit a gate of 1).
// e = exp(-|x|) = 2^y, y = -|x| log2(e) (|x| clamped at 64: the gate is then 0 or 2 to fp32), as 2^n 2^f: n = round(y)
// added to the exponent field, 2^f (f in [-0.5, 0.5]) by its degree-6 Taylor polynomial (rel. error < 1.3e-7); then
// r = 1 / (1 + e) by Newton's method from 24/17 - 8/17 d (d in [1, 2], three steps); sigmoid(x) = r for x >= 0, e r
// below (no cancellation for large negative logits).
constexpr float LEXP2_C[7] = {1.0f, 0.6931471805599453f, 0.2402265069591007f, 0.05550410866482158f,
                              0.009618129107628477f, 0.0013333558146428443f, 0.00015403530393381606f};
static inline VF16 lbc(float f) { return aie::broadcast<float, 16>(f); }
static __attribute__((noinline)) VF16 ltx_gate2(VF16 x) {
  const VF16 zero = aie::zeros<float, 16>();
  const VF16 ax = aie::min(aie::max(x, aie::sub(zero, x)), lbc(64.0f));
  const VF16 y = mulf(ax, lbc(-1.4426950408889634f));
  const aie::vector<int32, 16> n = aie::to_fixed<int32>(y, 0);
  const VF16 f = aie::sub(y, aie::to_float<float>(n, 0));
  VF16 p = lbc(LEXP2_C[6]);
  for (int k = 5; k >= 0; k--)
    p = aie::add(mulf(p, f), lbc(LEXP2_C[k]));
  const VF16 e = aie::vector_cast<float>(aie::add(aie::vector_cast<int32>(p), aie::upshift(n, 23)));
  const VF16 d = aie::add(e, lbc(1.0f));
  VF16 r = aie::sub(lbc(24.0f / 17.0f), mulf(d, lbc(8.0f / 17.0f)));
  for (int k = 0; k < 3; k++)
    r = mulf(r, aie::sub(lbc(2.0f), mulf(d, r)));
  const VF16 s = aie::select(r, mulf(e, r), aie::lt(x, zero));
  return aie::add(s, s);
}

// y = bf16(bf16((x + b) rstd) w): an element of the q / k norms (rms_norm_across_heads) of the row plus the projection's
// bias, (x + b) rstd in fp32 (rstd as bf16 hi + lo)
static __attribute__((noinline)) void ltx_norm_bias(const bfloat16 *__restrict x, const bfloat16 *__restrict b,
                                                     bfloat16 *__restrict y, const bfloat16 *__restrict w, float rstd) {
  const Split r = split(rstd);
  const AC z = aie::zeros<accfloat, 32>();
  for (int i = 0; i < EL; i += 32) {
    const VB t = mac_s(mac_s(z, aie::load_v<32>(x + i), r), aie::load_v<32>(b + i), r).to_vector<bfloat16>();
    aie::store_v(y + i, aie::mul(t, aie::load_v<32>(w + i)).to_vector<bfloat16>());
  }
}

// LTX-2.5's FF activation, the tanh-approximate GELU (its config's "gelu-approximate"): gelu(x) = relu(x) + a P, a =
// min(|x|, 4.5), P ~ -(1 - tanh(sqrt(2 / pi) (a + 0.044715 a^3))) / 2 by two degree-6 polynomials, in t = a on [0, 2) and
// t = a - 2 on [2, 4.5] (exact in bf16), each lane's coefficients chosen per step; Horner with the running value as bf16
// hi + lo (gelu32's form). Within 1.3e-5 of the tanh GELU before the result is rounded to bf16 (make_test.py
// ltx_gelu_model); one polynomial over [0, 4.5] in this arithmetic is 3e-4 off at best, gelu32 (erf) 7e-4. LGELU_NV
// vectors at a time, their Horner chains interleaved: one chain alone is latency-bound (3.2x the op's DMA floor), two
// are 1.9x, four spill (2.2x); one degree-9 polynomial in a centred variable (no selects) is 2.3x.
constexpr float LGELU_C0[7] = {-0.4997609555721283f, 0.39602452516555786f, 0.011836303398013115f,
                               -0.0886925533413887f, 0.019606877118349075f, 0.0032966940198093653f,
                               -0.0011250207899138331f};
constexpr float LGELU_C1[7] = {-0.02270601876080036f, 0.05459735542535782f, -0.0555298775434494f,
                               0.030268356204032898f, -0.009201307781040668f, 0.0014524701982736588f,
                               -9.045760816661641e-05f};
constexpr int LGELU_NV = 2;
static inline void lgelu_nv(const bfloat16 *__restrict x, bfloat16 *__restrict y) {
  VB xv[LGELU_NV], a[LGELU_NV], t[LGELU_NV];
  aie::mask<32> m[LGELU_NV];
  AC p[LGELU_NV];
#pragma clang loop unroll(full)
  for (int v = 0; v < LGELU_NV; v++) {
    xv[v] = aie::load_v<32>(x + 32 * v);
    a[v] = aie::min(aie::max(xv[v], aie::mul(xv[v], (bfloat16)-1.0f).to_vector<bfloat16>()),
                    aie::broadcast<bfloat16, 32>((bfloat16)4.5f));
    m[v] = aie::ge(a[v], aie::broadcast<bfloat16, 32>((bfloat16)2.0f));
    t[v] = aie::select(a[v], aie::sub(acc_of(a[v]), acc_bcast(2.0f)).to_vector<bfloat16>(), m[v]);
    p[v].from_vector(aie::select(aie::broadcast<float, 32>(LGELU_C0[6]), aie::broadcast<float, 32>(LGELU_C1[6]), m[v]));
  }
#pragma clang loop unroll(full)
  for (int k = 5; k >= 0; k--) {
#pragma clang loop unroll(full)
    for (int v = 0; v < LGELU_NV; v++) {
      const VB hi = p[v].to_vector<bfloat16>();
      const VB lo = aie::sub(p[v], hi).to_vector<bfloat16>();
      AC c;
      c.from_vector(aie::select(aie::broadcast<float, 32>(LGELU_C0[k]), aie::broadcast<float, 32>(LGELU_C1[k]), m[v]));
      p[v] = aie::mac(aie::mac(c, hi, t[v]), lo, t[v]);
    }
  }
#pragma clang loop unroll(full)
  for (int v = 0; v < LGELU_NV; v++) {
    const VB hi = p[v].to_vector<bfloat16>();
    const VB lo = aie::sub(p[v], hi).to_vector<bfloat16>();
    aie::store_v(y + 32 * v, aie::mac(aie::mac(acc_of(aie::max(xv[v], aie::zeros<bfloat16, 32>())), hi, a[v]), lo, a[v])
                                 .to_vector<bfloat16>());
  }
}
#endif // EW_LTX

extern "C" {

#ifdef EW_NOP // timing builds only (DE_NOP=1): every row kernel returns at once
#define SET_ROUNDING() return
#else
#define SET_ROUNDING() ::aie::set_rounding(::aie::rounding_mode::conv_even)
#endif

// par[slot] = e, slot = i + shift, dropped outside [0, EW_NPAR): the i-th parameter
// element a core receives (dit_ew.py streams p[-1], p[0], p[0], .., p[n] to a pair).
// For the LN ops the scale vector is stored as bf16(1 + scale), as diffusers rounds it.
void load_param(bfloat16 *__restrict e, bfloat16 *__restrict par, int32_t i, int32_t shift,
                int32_t *__restrict rtp) {
  SET_ROUNDING();
#if defined(EW_IDEOGRAM)
  // Ideogram 4.6's runs hold every vector as the kernels use it (the host computes its scales)
  const int slot = i + shift;
  if (slot < 0 || slot >= EW_NPAR)
    return;
  bfloat16 *__restrict d = par + slot * EL;
  for (int k = 0; k < EL; k += 32)
    aie::store_v(d + k, aie::load_v<32>(e + k));
#elif defined(EW_ACESTEP) || defined(EW_ASR)
  // ACE-Step 1.5's runs hold every vector as the kernels use it (the host folds a norm's weight and 1 + scale); so do
  // the speech encoders' (EW_ASR: a LayerNorm's weight and bias as they are, no 1 added)
  const int slot = i + shift;
  if (slot < 0 || slot >= EW_NPAR)
    return;
  bfloat16 *__restrict d = par + slot * EL;
  for (int k = 0; k < EL; k += 32)
    aie::store_v(d + k, aie::load_v<32>(e + k));
#elif defined(EW_H3) || defined(EW_LTX)
  // MiniMax-H3's (and LTX-2.5's) runs hold every vector as the kernels use it (the host folds a norm's weight and 1 +
  // scale). R_PSPLIT (gadd; LTX-2.5's mod and hgate too): the pair's cores take alternate elements of the run, each its
  // own half of the row's vectors, so the i-th element a core receives is its slot i.
  const int slot = rtp[R_PSPLIT] ? i : i + shift;
  if (slot < 0 || slot >= EW_NPAR)
    return;
  bfloat16 *__restrict d = par + slot * EL;
  for (int k = 0; k < EL; k += 32)
    aie::store_v(d + k, aie::load_v<32>(e + k));
#elif defined(EW_KREA)
  // R_PSPLIT: the pair's cores take alternate elements of the run (dit_ew.py p_split), each its
  // own half of a 6144 row's vectors, so the i-th element a core receives is its slot i. Krea 2
  // has no LayerNorm op: a scale is never stored as 1 + scale.
  const int slot = rtp[R_PSPLIT] ? i : i + shift;
  if (slot < 0 || slot >= EW_NPAR)
    return;
  bfloat16 *__restrict d = par + slot * EL;
  for (int k = 0; k < EL; k += 32)
    aie::store_v(d + k, aie::load_v<32>(e + k));
#else
  const int slot = i + shift;
  if (slot < 0 || slot >= EW_NPAR)
    return;
  bfloat16 *__restrict d = par + slot * EL;
  const bool onep = (rtp[R_CNT_LN] | rtp[R_CNT_RES]) && !rtp[R_NORM] &&
                    slot == rtp[R_IDX_SCALE];
  const VB one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  for (int k = 0; k < EL; k += 32) {
    VB v = aie::load_v<32>(e + k);
    aie::store_v(d + k, onep ? aie::add(v, one) : v);
  }
#endif
}

#ifdef EW_IDEOGRAM
// Ideogram 4.6 has no single-element norm (dit_ew.py refuses ln_mod in its build).
void ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict y, bfloat16 *__restrict par,
                int32_t *__restrict rtp) {}

// One 2 EL row (4608): x = its first element, yb = its second. z, xo = bf16(norm) * scale + shift of each, the
// vectors' halves in slots IDX + 0 (first) and IDX + 1 (second). R_NORM 2: RMSNorm (eps 1e-5: the model's block
// and sandwich norms); R_NORM 4: LayerNorm (eps 1e-6: the final layer's, no affine).
void res_ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict yb, bfloat16 *__restrict z,
                    bfloat16 *__restrict xo, bfloat16 *__restrict par,
                    int32_t *__restrict rtp) {
  SET_ROUNDING();
  const bool ln = rtp[R_NORM] == 4;
  AC s = aie::zeros<accfloat, 32>(), q = aie::zeros<accfloat, 32>();
  for (int i = 0; i < EL; i += 32) {
    VB u = aie::load_v<32>(x + i), v = aie::load_v<32>(yb + i);
    s = aie::add(aie::add(s, u), v);
    q = aie::mac(aie::mac(q, u, u), v, v);
  }
  const float inv_w = 0.5f / float(EL);
  const float mean = ln ? aie::reduce_add(s.to_vector<float>()) * inv_w : 0.0f;
  const float var = aie::reduce_add(q.to_vector<float>()) * inv_w - mean * mean;
  const float rstd = aie::invsqrt((var > 0.0f ? var : 0.0f) + (ln ? EPS : EPS_RMS));
  const int sc = rtp[R_IDX_SCALE], sh = rtp[R_IDX_SHIFT];
  ln_apply(x, z, par + sc * EL, par + sh * EL, EL, mean, rstd);
  ln_apply(yb, xo, par + (sc + 1) * EL, par + (sh + 1) * EL, EL, mean, rstd);
}
#elif defined(EW_H3)
// MiniMax-H3 has no single-element norm (dit_ew.py refuses ln_mod in its build).
void ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict y, bfloat16 *__restrict par,
                int32_t *__restrict rtp) {}

// One 2 EL row (5376): x = its first element, yb = its second. z, xo = bf16(RMSNorm(row)) * scale + shift of each (eps
// 1e-5, R_NORM 2), the vectors' halves in slots IDX + 0 (first) and IDX + 1 (second): the block norms (scale = w (1 +
// scale_m), shift_m of the rows' modality) and the final norm (scale = w (1 + scale_f), shift_f).
void res_ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict yb, bfloat16 *__restrict z,
                    bfloat16 *__restrict xo, bfloat16 *__restrict par,
                    int32_t *__restrict rtp) {
  SET_ROUNDING();
  AC q = aie::zeros<accfloat, 32>();
  for (int i = 0; i < EL; i += 32) {
    VB u = aie::load_v<32>(x + i), v = aie::load_v<32>(yb + i);
    q = aie::mac(aie::mac(q, u, u), v, v);
  }
  const float rstd = aie::invsqrt(aie::reduce_add(q.to_vector<float>()) * (0.5f / float(EL)) + EPS_H3);
  const int sc = rtp[R_IDX_SCALE], sh = rtp[R_IDX_SHIFT];
  ln_apply(x, z, par + sc * EL, par + sh * EL, EL, 0.0f, rstd);
  ln_apply(yb, xo, par + (sc + 1) * EL, par + (sh + 1) * EL, EL, 0.0f, rstd);
}
#elif defined(EW_LTX)
// LTX-2.5's "mod" (dit_ew.py op "mod"): y = x S + H, no norm (the text keys' and values' input C (1 + scale_kv) +
// shift_kv, S = 1 + scale_kv as the host computes it). A p_split run: the core's halves of S and H in slots R_IDX_SCALE
// and R_IDX_SHIFT.
void ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict y, bfloat16 *__restrict par,
                int32_t *__restrict rtp) {
  SET_ROUNDING();
  const bfloat16 *__restrict s = par + rtp[R_IDX_SCALE] * EL, *__restrict h = par + rtp[R_IDX_SHIFT] * EL;
  for (int i = 0; i < EL; i += 32)
    aie::store_v(y + i, aie::mac(acc_of(aie::load_v<32>(h + i)), aie::load_v<32>(x + i), aie::load_v<32>(s + i))
                            .to_vector<bfloat16>());
}

// One 2 EL row (4096): x = its first element, yb = its second, the vectors' halves in slots IDX + 0 (first) and IDX + 1
// (second). R_NORM 2: z, xo = bf16(RMSNorm(row)) * S + H (eps 1e-6: the block norms, S = 1 + scale, H = shift), or with
// a bias (R_BIAS = its slot + 1) bf16(RMSNorm(row + b)) * S, no shift (the q / k norms: one RMS over the whole row,
// rms_norm_across_heads, S = w; b the projection's bias, which the model's GEMM adds before the norm). R_NORM 4:
// bf16(LayerNorm(row)) * S + H (eps 1e-6, the final layer's).
void res_ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict yb, bfloat16 *__restrict z,
                    bfloat16 *__restrict xo, bfloat16 *__restrict par,
                    int32_t *__restrict rtp) {
  SET_ROUNDING();
  const bool ln = rtp[R_NORM] == 4;
  const int bs = rtp[R_BIAS], sc = rtp[R_IDX_SCALE], sh = rtp[R_IDX_SHIFT];
  const bfloat16 *__restrict b0 = par + (bs ? bs - 1 : 0) * EL, *__restrict b1 = b0 + EL;
  AC s = aie::zeros<accfloat, 32>(), q = aie::zeros<accfloat, 32>();
  if (bs) {
    // the sum of (x + b)^2 = x^2 + 2 x b + b^2: every product exact in fp32
    for (int i = 0; i < EL; i += 32) {
      const VB u = aie::load_v<32>(x + i), v = aie::load_v<32>(yb + i), bu = aie::load_v<32>(b0 + i),
               bv = aie::load_v<32>(b1 + i);
      q = aie::mac(aie::mac(aie::mac(aie::mac(q, u, u), u, bu), u, bu), bu, bu);
      q = aie::mac(aie::mac(aie::mac(aie::mac(q, v, v), v, bv), v, bv), bv, bv);
    }
  } else {
    for (int i = 0; i < EL; i += 32) {
      const VB u = aie::load_v<32>(x + i), v = aie::load_v<32>(yb + i);
      s = aie::add(aie::add(s, u), v);
      q = aie::mac(aie::mac(q, u, u), v, v);
    }
  }
  const float inv_w = 0.5f / float(EL);
  const float mean = ln ? aie::reduce_add(s.to_vector<float>()) * inv_w : 0.0f;
  const float var = aie::reduce_add(q.to_vector<float>()) * inv_w - mean * mean;
  const float rstd = aie::invsqrt((var > 0.0f ? var : 0.0f) + EPS);
  if (bs) {
    ltx_norm_bias(x, b0, z, par + sc * EL, rstd);
    ltx_norm_bias(yb, b1, xo, par + (sc + 1) * EL, rstd);
  } else {
    ln_apply(x, z, par + sc * EL, par + sh * EL, EL, mean, rstd);
    ln_apply(yb, xo, par + (sc + 1) * EL, par + (sh + 1) * EL, EL, mean, rstd);
  }
}
#else
void ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict y, bfloat16 *__restrict par,
                int32_t *__restrict rtp) {
  SET_ROUNDING();
  const int W = rtp[R_W];
#if defined(EW_KREA) || defined(EW_ACESTEP) // ACE-Step 1.5's norms are all RMSNorms too
  const bool rms = true; // Krea 2's norms are all RMSNorms (and the LayerNorm code does not fit)
#else
  const bool rms = rtp[R_NORM];
#endif
#if defined(EW_MOSS) || defined(EW_ACESTEP)
  const bool shifted = rtp[R_NORM] != 1; // R_NORM 3: RMSNorm * scale + shift
#else
  const bool shifted = !rms;
#endif
  float mean, rstd;
  ln_stats(x, W, mean, rstd, rms);
  ln_apply(x, y, par + rtp[R_IDX_SCALE] * EL, shifted ? par + rtp[R_IDX_SHIFT] * EL : nullptr, W,
           mean, rstd);
}

// xo = bf16(x + gate * yb) (the residual stream); z = LN(xo)(1 + scale) + shift.
void res_ln_mod_row(bfloat16 *__restrict x, bfloat16 *__restrict yb, bfloat16 *__restrict z,
                    bfloat16 *__restrict xo, bfloat16 *__restrict par,
                    int32_t *__restrict rtp) {
  SET_ROUNDING();
#ifdef EW_KREA
  if (rtp[R_NORM] == 2) {
    // One 2 EL row: x = its first element, yb = its second. z, xo = bf16(x * rstd) * scale + shift
    // of each, the vectors' halves in slots IDX + 0 (first) and IDX + 1 (second).
    AC q = aie::zeros<accfloat, 32>();
    for (int i = 0; i < EL; i += 32) {
      VB u = aie::load_v<32>(x + i), v = aie::load_v<32>(yb + i);
      q = aie::mac(aie::mac(q, u, u), v, v);
    }
    const float rstd = aie::invsqrt(aie::reduce_add(q.to_vector<float>()) * (0.5f / float(EL)) + EPS);
    const int sc = rtp[R_IDX_SCALE], sh = rtp[R_IDX_SHIFT];
    ln_apply(x, z, par + sc * EL, par + sh * EL, EL, 0.0f, rstd);
    ln_apply(yb, xo, par + (sc + 1) * EL, par + (sh + 1) * EL, EL, 0.0f, rstd);
    return;
  }
#endif
  const int W = rtp[R_W];
#if defined(EW_KREA) || defined(EW_ACESTEP) // ACE-Step 1.5 has no LayerNorm either
  const bool rms = true; // R_NORM 1: Krea 2 has no LayerNorm
#else
  const bool rms = rtp[R_NORM];
#endif
  const bfloat16 *__restrict g = par + rtp[R_IDX_GATE] * EL;
  const VB one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  const bool unit = rtp[R_UNIT_GATE];
  AC s = aie::zeros<accfloat, 32>(), q = aie::zeros<accfloat, 32>();
#ifdef EW_ASR
  // The speech encoders keep their residual stream less its row mean: every reader of it is a LayerNorm, which does not
  // see the mean, and in bf16 a large common offset of a row would round its variation away (Whisper's quiet frames).
  // xo = bf16(x + gate y - mean(x + gate y)), the sum in fp32.
  AC s0 = aie::zeros<accfloat, 32>();
  for (int i = 0; i < W; i += 32)
    s0 = aie::add(s0, aie::mac(acc_of(aie::load_v<32>(x + i)), unit ? one : aie::load_v<32>(g + i),
                               aie::load_v<32>(yb + i)).to_vector<float>());
  const aie::vector<float, 32> mneg = aie::broadcast<float, 32>(-aie::reduce_add(s0.to_vector<float>()) / float(W));
  for (int i = 0; i < W; i += 32) {
    VB r = aie::mac(aie::add(acc_of(aie::load_v<32>(x + i)), mneg), unit ? one : aie::load_v<32>(g + i),
                    aie::load_v<32>(yb + i)).to_vector<bfloat16>();
    aie::store_v(xo + i, r);
    s = aie::add(s, r);
    q = aie::mac(q, r, r);
  }
#else
  for (int i = 0; i < W; i += 32) {
    VB r = aie::mac(acc_of(aie::load_v<32>(x + i)), unit ? one : aie::load_v<32>(g + i),
                    aie::load_v<32>(yb + i)).to_vector<bfloat16>();
    aie::store_v(xo + i, r);
    s = aie::add(s, r);
    q = aie::mac(q, r, r);
  }
#endif
  const VB zz = aie::zeros<bfloat16, 32>();
  for (int i = W; i < EL; i += 32)
    aie::store_v(xo + i, zz);
  const float inv_w = 1.0f / float(W);
  const float mean = rms ? 0.0f : aie::reduce_add(s.to_vector<float>()) * inv_w;
  const float var = aie::reduce_add(q.to_vector<float>()) * inv_w - mean * mean;
  const float rstd = aie::invsqrt((var > 0.0f ? var : 0.0f) + EPS);
#if defined(EW_MOSS) || defined(EW_ACESTEP)
  const bool shifted = rtp[R_NORM] != 1; // R_NORM 3: RMSNorm * scale + shift
#else
  const bool shifted = !rms;
#endif
  ln_apply(xo, z, par + rtp[R_IDX_SCALE] * EL, shifted ? par + rtp[R_IDX_SHIFT] * EL : nullptr, W,
           mean, rstd);
}
#endif // EW_IDEOGRAM

#ifdef EW_IDEOGRAM
// Ideogram 4.6: an element of q heads (A) and one of k heads (B) of token rtp[ROW0] + t * rtp[ROW_STEP], RMSNorm
// per head of 256 (wq: bf16 slots 0-255, wk: 256-511) then the row's MRoPE (tables from slot 512). A: R_HEADS heads
// (wq); B: R_B_QH q heads (wq), then R_B_KH k heads (wk). Heads past them are copied through.
void qk_row(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict ao,
            bfloat16 *__restrict bo, bfloat16 *__restrict par, int32_t *__restrict rtp,
            int32_t t) {
  SET_ROUNDING();
  constexpr int NH = EL / IHD;
  const int g = rtp[R_ROW0] + t * rtp[R_ROW_STEP];
  const int ha = rtp[R_HEADS], bq = rtp[R_B_QH], bk = rtp[R_B_KH];
  ideogram_rope_token((const float *)(par + 2 * IHD), g, rtp[R_N_TXT], rtp[R_GRID_W], t == 0);
  iqk_heads(a, ao, par, ha);
  iqk_heads(b, bo, par, bq);
  iqk_heads(b + bq * IHD, bo + bq * IHD, par + IHD, bk);
  copy_heads(a + ha * IHD, ao + ha * IHD, (NH - ha) * (IHD / HD));
  copy_heads(b + (bq + bk) * IHD, bo + (bq + bk) * IHD, (NH - bq - bk) * (IHD / HD));
}
#elif defined(EW_ACESTEP)
// ACE-Step 1.5: two row elements of token rtp[ROW0] + t * rtp[ROW_STEP], RMSNorm per head of 128 (wq: bf16 slots 0-127,
// wk: 128-255), then the token's rotate-half RoPE (tables from slot 256), or with R_ROPE 10 the norm alone. A: R_HEADS
// heads (wq); B: R_B_QH heads (wq), then R_B_KH heads (wk). Heads past them are copied through (the self-attention's
// [k | v] element: B_QH 0, B_KH 8, its v heads as they were). The XL (EL 2560): A = 20 q heads, B = [12 q | 8 k].
// HeartMuLa (EL 3072): A = 24 q heads, B = 24 k heads, each turned only (no norm: slots 0-255 are not read).
void qk_row(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict ao,
            bfloat16 *__restrict bo, bfloat16 *__restrict par, int32_t *__restrict rtp,
            int32_t t) {
  SET_ROUNDING();
  const int g = rtp[R_ROW0] + t * rtp[R_ROW_STEP];
  const int ha = rtp[R_HEADS], bq = rtp[R_B_QH], bk = rtp[R_B_KH];
  acestep_rope_token((const float *)(par + 2 * HD), g, rtp[R_ROPE] == ROPE_ACESTEP, t == 0);
#ifdef EW_HEARTMULA
  aturn_heads(a, ao, ha);
  aturn_heads(b, bo, bq + bk);
#else
  aqk_heads(a, ao, par, ha);
  aqk_heads(b, bo, par, bq);
  aqk_heads(b + bq * HD, bo + bq * HD, par + HD, bk);
#endif
  copy_heads(a + ha * HD, ao + ha * HD, EL / HD - ha);
  copy_heads(b + (bq + bk) * HD, bo + (bq + bk) * HD, EL / HD - bq - bk);
}
#elif defined(EW_H3)
// MiniMax-H3-Image: two row elements (21 heads each) of token rtp[ROW0] + t * rtp[ROW_STEP], RMSNorm per head of 128
// (wq: bf16 slots 0-127, wk: 128-255, eps 1e-5), then the row's partial RoPE (h3_rope_token: element 0's tables from
// slot 256, element 1 the request's), or with R_ROPE 12 the norm alone. A: R_HEADS heads (wq); B: R_B_QH heads (wq),
// then R_B_KH heads (wk). Heads past them are copied through (the third q / k element's 7 pad slots, when the plan gives
// it 14 heads). An EW_H3V build (MiniMax-H3-Video) also has R_ROPE 13: the video model's rows (h3v_rope_token).
void qk_row(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict ao,
            bfloat16 *__restrict bo, bfloat16 *__restrict par, int32_t *__restrict rtp,
            int32_t t) {
  SET_ROUNDING();
  const int g = rtp[R_ROW0] + t * rtp[R_ROW_STEP];
  const int ha = rtp[R_HEADS], bq = rtp[R_B_QH], bk = rtp[R_B_KH];
#ifdef EW_H3V
  if (rtp[R_ROPE] == ROPE_H3V)
    h3v_rope_token((const float *)(par + 2 * HD), (const float *)(par + EL), g, t == 0);
  else
#endif
  h3_rope_token((const float *)(par + 2 * HD), (const float *)(par + EL), g, rtp[R_N_TXT], rtp[R_ROPE] == ROPE_H3,
                t == 0);
  hqk_heads(a, ao, par, ha);
  hqk_heads(b, bo, par, bq);
  hqk_heads(b + bq * HD, bo + bq * HD, par + HD, bk);
  copy_heads(a + ha * HD, ao + ha * HD, EL / HD - ha);
  copy_heads(b + (bq + bk) * HD, bo + (bq + bk) * HD, EL / HD - bq - bk);
}
#elif defined(EW_LTX) || defined(EW_ASR)
// LTX-2.5 has no qk op (dit_ew.py refuses it in its build): its q / k norms are res_ln_mod_row's (with R_BIAS), its
// RoPE bin_row's rope_tab. Nor have the speech encoders (EW_ASR): absolute positions, no q / k norms.
void qk_row(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict ao,
            bfloat16 *__restrict bo, bfloat16 *__restrict par, int32_t *__restrict rtp,
            int32_t t) {}
#else
// Two row elements of token rtp[ROW0] + t * rtp[ROW_STEP], RMSNorm per head then RoPE.
// Element A: rtp[HEADS] heads, all q (weight wq). Element B: rtp[B_QH] q heads, then
// rtp[B_KH] k heads (weight wk), the rest of its 24 copied through (Qwen3's v heads
// share the fused q|k|v row). FLUX.2: A = q, B = k (B_QH 0, B_KH 24).
void qk_row(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict ao,
            bfloat16 *__restrict bo, bfloat16 *__restrict par, int32_t *__restrict rtp,
            int32_t t) {
  SET_ROUNDING();
  const int g = rtp[R_ROW0] + t * rtp[R_ROW_STEP];
  const float *tab = (const float *)(par + EL);
  const int ha = rtp[R_HEADS], bq = rtp[R_B_QH], bk = rtp[R_B_KH];
#if !defined(EW_ANIMA) && !defined(EW_MOSS) // an Anima build has no Qwen3 path and no SwiGLU (its
                 // text encoder is not on the NPU): with them its RoPE and GELU overflow the core's
                 // program memory (MOSS-Image's text encoder is not on the NPU either)
#ifdef EW_QWEN21
  if (rtp[R_ROPE] == 1 || rtp[R_ROPE] == 14) {
    if (rtp[R_ROPE] == 14)
      qwen_vl_rope_token(tab, g, rtp[R_N_TXT], rtp[R_GRID_W], rtp[R_N_IMG]);
    else
      qwen_rope_token(tab, g);
#else
  if (rtp[R_ROPE] == 1) {
#endif
#ifdef EW_FLUX3
    // FLUX.3's prompt window: the rows from n_txt on (the prompt's tokens) are its padding,
    // which the pipeline gives position id 1 (n_txt 0: every row at its own position)
    const int n = rtp[R_N_TXT];
    qwen_rope_token(tab, n > 0 && g >= n ? 1 : g);
#elif !defined(EW_QWEN21)
    qwen_rope_token(tab, g);
#endif
    qk_heads_half(a, ao, par, ha);
    qk_heads_half(b, bo, par, bq);
    qk_heads_half(b + bq * HD, bo + bq * HD, par + HD, bk);
  } else
#endif
  {
#if defined(EW_MOSS)
    // A = q heads, B = k heads (b_q_heads 0), rotate-half pairs
    moss_rope_token(tab, g, rtp[R_N_TXT], rtp[R_GRID_W], rtp[R_N_IMG]);
    qk_heads_half(a, ao, par, ha);
    qk_heads_half(b, bo, par, bq);
    qk_heads_half(b + bq * HD, bo + bq * HD, par + HD, bk);
#else
#if defined(EW_ANIMA)
    anima_rope_token((const float *)(par + 2 * HD), g, rtp[R_GRID_W], rtp[R_N_IMG]);
#elif defined(EW_KREA)
    krea_rope_token(tab, g, rtp[R_GRID_W], rtp[R_N_IMG]);
#elif defined(EW_ZIMAGE)
    zimage_rope_token(tab, g, rtp[R_N_TXT], rtp[R_GRID_W], rtp[R_N_IMG]);
#elif defined(EW_QWEN21)
    qwen21_rope_token(tab, g, rtp[R_ROPE], rtp[R_N_TXT], rtp[R_GRID_W], rtp[R_N_IMG]);
#else
    rope_token(tab, g, rtp[R_N_TXT], rtp[R_GRID_W], rtp[R_N_IMG]);
#endif
    qk_heads(a, ao, par, ha);
    qk_heads(b, bo, par, bq);
    qk_heads(b + bq * HD, bo + bq * HD, par + HD, bk);
#endif // EW_MOSS
  }
#ifdef EW_KREA
  // A's heads past R_HEADS are copied through (Krea 2's second qk op passes a gate element
  // through A untouched, its k heads being in B)
  copy_heads(a + ha * HD, ao + ha * HD, EL / HD - ha);
#else
  zero_tail(ao, ha * HD);
#endif
  copy_heads(b + (bq + bk) * HD, bo + (bq + bk) * HD, EL / HD - bq - bk);
}
#endif // EW_IDEOGRAM

void bin_row(bfloat16 *__restrict a, bfloat16 *__restrict b, bfloat16 *__restrict y,
             bfloat16 *__restrict par, int32_t *__restrict rtp) {
  SET_ROUNDING();
#if defined(EW_KREA)
  if (rtp[R_BINOP] == BIN_SIGMUL) {
    // a * sigmoid(b), sigmoid(b) = (1 + tanh(b / 2)) / 2: silu32's form without its factor b
    const VB half = aie::broadcast<bfloat16, 32>((bfloat16)0.5f);
    for (int i = 0; i < EL; i += 32) {
      VB h = aie::mul(aie::load_v<32>(b + i), (bfloat16)0.5f).to_vector<bfloat16>();
      aie::vector<float, 32> hf = acc_of(h).to_vector<float>();
      VB th;
      th.insert(0, aie::tanh<bfloat16>(hf.extract<16>(0)));
      th.insert(1, aie::tanh<bfloat16>(hf.extract<16>(1)));
      VB s = aie::mac(acc_of(half), half, th).to_vector<bfloat16>();
      aie::store_v(y + i, aie::mul(aie::load_v<32>(a + i), s).to_vector<bfloat16>());
    }
  } else if (rtp[R_BINOP] == BIN_GADD) {
    // a + g * b, g the core's half of the gate (slot R_IDX_GATE, R_PSPLIT)
    const bfloat16 *__restrict g = par + rtp[R_IDX_GATE] * EL;
    for (int i = 0; i < EL; i += 32)
      aie::store_v(y + i, aie::mac(acc_of(aie::load_v<32>(a + i)), aie::load_v<32>(g + i),
                                   aie::load_v<32>(b + i)).to_vector<bfloat16>());
  } else
#elif defined(EW_H3)
  if (rtp[R_BINOP] == BIN_GADD) {
    // a + g * b, g the core's half of the gate (slot R_IDX_GATE, R_PSPLIT: Krea 2's gadd)
    const bfloat16 *__restrict g = par + rtp[R_IDX_GATE] * EL;
    for (int i = 0; i < EL; i += 32)
      aie::store_v(y + i, aie::mac(acc_of(aie::load_v<32>(a + i)), aie::load_v<32>(g + i),
                                   aie::load_v<32>(b + i)).to_vector<bfloat16>());
  } else
#elif defined(EW_LTX)
  if (rtp[R_BINOP] == BIN_GADD) {
    // a + g (b + bias): g the core's half of the gate (slot R_IDX_GATE, R_PSPLIT: Krea 2's gadd), bias its half of the
    // output projection's bias (slot R_BIAS - 1; R_BIAS 0: none)
    const bfloat16 *__restrict g = par + rtp[R_IDX_GATE] * EL;
    const int bs = rtp[R_BIAS];
    if (bs) {
      const bfloat16 *__restrict bo = par + (bs - 1) * EL;
      for (int i = 0; i < EL; i += 32) {
        const VB gv = aie::load_v<32>(g + i);
        aie::store_v(y + i, aie::mac(aie::mac(acc_of(aie::load_v<32>(a + i)), gv, aie::load_v<32>(b + i)), gv,
                                     aie::load_v<32>(bo + i)).to_vector<bfloat16>());
      }
    } else {
      for (int i = 0; i < EL; i += 32)
        aie::store_v(y + i, aie::mac(acc_of(aie::load_v<32>(a + i)), aie::load_v<32>(g + i),
                                     aie::load_v<32>(b + i)).to_vector<bfloat16>());
    }
  } else if (rtp[R_BINOP] == BIN_ROPE_TAB) {
    // rope_tab: a = 16 heads of 128 (q or k), b = their turns [cos LTAB | sin LTAB] from the per-token table, pair
    // 64 h + d turning dims (d, d + 64) of head h: y_d = a_d c - a_(d+64) s, y_(d+64) = a_(d+64) c + a_d s (diffusers'
    // apply_split_rotary_emb), in fp32, rounded once
    for (int h = 0; h < LHEADS; h++)
      for (int d = 0; d < HD / 2; d += 32) {
        const VB lo = aie::load_v<32>(a + h * HD + d), hi = aie::load_v<32>(a + h * HD + HD / 2 + d);
        const VB c = aie::load_v<32>(b + h * (HD / 2) + d), s = aie::load_v<32>(b + LTAB + h * (HD / 2) + d);
        aie::store_v(y + h * HD + d, aie::msc(aie::mul(lo, c), hi, s).to_vector<bfloat16>());
        aie::store_v(y + h * HD + HD / 2 + d, aie::mac(aie::mul(hi, c), lo, s).to_vector<bfloat16>());
      }
  } else if (rtp[R_BINOP] == BIN_HGATE) {
    // hgate: y_h = 2 sigmoid(G_h + b_g,h) (a_h + b_v,h) for the element's 16 heads h: G their logits (b, the heads
    // view: at LGATES), b_g the run's gate element (slot R_IDX_GATE: the core's 16 heads first), b_v the core's half of
    // the v bias (slot R_BIAS - 1; R_BIAS 0: none), exact here because every attention row's weights sum to 1
    aie::accum<accfloat, 16> gl;
    gl.from_vector(aie::load_v<16>(b + LGATES));
    gl = aie::add(gl, aie::load_v<16>(par + rtp[R_IDX_GATE] * EL));
    aie::accum<accfloat, 16> ga;
    ga.from_vector(ltx_gate2(gl.to_vector<float>()));
    const aie::vector<bfloat16, 16> gh = ga.to_vector<bfloat16>();
    aie::store_v(s_lgh, gh);
    aie::store_v(s_lgl, aie::sub(ga, gh).to_vector<bfloat16>());
    const int bs = rtp[R_BIAS];
    const bfloat16 *__restrict bv = par + (bs ? bs - 1 : 0) * EL;
    for (int h = 0; h < LHEADS; h++) {
      const bfloat16 hi = s_lgh[h], lo = s_lgl[h];
      for (int i = h * HD; i < (h + 1) * HD; i += 32) {
        const VB o = aie::load_v<32>(a + i);
        AC acc = aie::mac(aie::mul(o, hi), o, lo);
        if (bs) {
          const VB v = aie::load_v<32>(bv + i);
          acc = aie::mac(aie::mac(acc, v, hi), v, lo);
        }
        aie::store_v(y + i, acc.to_vector<bfloat16>());
      }
    }
  } else
#elif !defined(EW_ANIMA) && !defined(EW_MOSS) && !defined(EW_QWEN21) && !defined(EW_IDEOGRAM) && !defined(EW_ACESTEP)
  if (rtp[R_BINOP] == BIN_SWIGLU) {
    for (int i = 0; i < EL; i += 32)
      aie::store_v(y + i, aie::mul(silu32(aie::load_v<32>(a + i)), aie::load_v<32>(b + i))
                              .to_vector<bfloat16>());
  } else
#endif
  { // BIN_EULER: dt is par[0:2] as an fp32
    const Split dt = split(*(const float *)par);
    for (int i = 0; i < EL; i += 32)
      aie::store_v(y + i, mac_s(acc_of(aie::load_v<32>(a + i)), aie::load_v<32>(b + i), dt)
                              .to_vector<bfloat16>());
  }
}

void un_row(bfloat16 *__restrict a, bfloat16 *__restrict y, int32_t *__restrict rtp) {
  SET_ROUNDING();
#if defined(EW_LTX) // LTX-2.5's FF activation: the tanh-approximate GELU (dit_ew.py "gelu"), LGELU_NV vectors at a time
  for (int i = 0; i < EL; i += 32 * LGELU_NV)
    lgelu_nv(a + i, y + i);
#elif defined(EW_ASR) // the speech encoders: GELU (Whisper's MLP) or, R_ROPE 1, SiLU (dit_ew.py "gelu" / "silu")
  if (rtp[R_ROPE] == 1)
    for (int i = 0; i < EL; i += 32)
      aie::store_v(y + i, silu32(aie::load_v<32>(a + i)));
  else
    for (int i = 0; i < EL; i += 32)
      aie::store_v(y + i, gelu32(aie::load_v<32>(a + i)));
#else
  for (int i = 0; i < EL; i += 32)
#if defined(EW_ANIMA) || defined(EW_KREA) || defined(EW_QWEN21) // the model's unary op: GELU (dit_ew.py "gelu")
    aie::store_v(y + i, gelu32(aie::load_v<32>(a + i)));
#elif defined(EW_IDEOGRAM) // no unary op in Ideogram 4.6's plan (dit_ew.py refuses silu / gelu): a copy
    aie::store_v(y + i, aie::load_v<32>(a + i));
#elif defined(EW_ACESTEP) // none in ACE-Step 1.5's either (its SwiGLU is dit_gemm's epilogue): a copy
    aie::store_v(y + i, aie::load_v<32>(a + i));
#elif defined(EW_H3) // none in MiniMax-H3's either (its SwiGLU is dit_gemm's epilogue): a copy
    aie::store_v(y + i, aie::load_v<32>(a + i));
#else
    aie::store_v(y + i, silu32(aie::load_v<32>(a + i)));
#endif
#endif // EW_LTX
}

} // extern "C"

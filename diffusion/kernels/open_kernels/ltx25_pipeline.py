r"""ltx25_pipeline: LTX-2.5 (Lightricks' distilled audio-video DiT as unsloth/LTX-2.5-FP8 ships its diffusers bf16
transformer/; diffusers' LTX2VideoTransformer3DModel and LTX2Pipeline are the reference) text-to-video on the NPU, the
video stream only (the transformer's isolate_modalities: no audio-to-video cross attention, so the video does not read
the audio) -- the schedule of a token bucket (the 8 denoising steps; the text path and the VAE are the CPU's), the
weight packing, the parameter buffers, the RoPE table the engine writes per request and the stream specs, on the kernel
sets klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew built EW_EL=2048 EW_ROPE=ltx). Read h3_pipeline and
acestep_pipeline first.

The video stream: hidden 4096 = 32 heads of 128, 48 blocks; RMSNorm eps 1e-6 without weights in the blocks; every
attention Linear and gate Linear has a bias, the FF none:
    n = RMS(x) (1 + scale_msa) + shift_msa
    q, k, v, g = n W_q + b_q, n W_k + b_k, n W_v + b_v, n W_g + b_g          g: 32 gate logits, one per head
    q = RMS(q) w_q, k = RMS(k) w_k                                         across heads: one RMS over the 4096 row
    q, k <- RoPE_v;  o_h = 2 sigmoid(g_h) softmax(q_h k_h^T / sqrt(128)) v_h;  x += gate_msa (o W_o + b_o)
    n = RMS(x) (1 + scale_tq) + shift_tq;  c = C (1 + scale_kv) + shift_kv   C: the text context [1024, 4096]
    q = RMS(n W_q' + b_q') w_q', k = RMS(c W_k' + b_k') w_k', v = c W_v' + b_v', g = n W_g' + b_g'   no RoPE, no mask
    x += gate_tq (o' W_o' + b_o')                                          o': the cross attention, gated as above
    n = RMS(x) (1 + scale_mlp) + shift_mlp;  x += gate_mlp gelu_tanh(n W_1) W_2              4096 -> 16384 -> 4096
Every token shares the timestep t = 1000 sigma, so a step's modulation is vectors: time_embed(t) gives temb [9 x 4096]
and emb [4096]; block j's nine are its scale_shift_table + temb (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
gate_mlp, shift_tq, scale_tq, gate_tq), its (shift_kv, scale_kv) its prompt_scale_shift_table + prompt_adaln(t) [2 x
4096]. Ends: x = lat W_in + b_in;  v = (LN(x) (1 + scale) + shift) W_out + b_out, (shift, scale) = scale_shift_table +
emb (LayerNorm eps 1e-6, no affine), the velocity.

On the NPU (dit_ew EW_EL=2048: a 4096 row is two elements; no op reads four elements of a row, so a residual and the
next norm are two ops). The biases ride dit_ew parameter elements, not ones columns (512 zero rows on every K would cost
+3.9 GB and +7% GEMM): q / k's in their norm op (rms2 with a bias), v's and the gate's in hgate (exact: an attention
row's weights sum to 1, and the gate depends on the token, so b_v cannot go into b_o), b_o in gadd. x_emb and final keep
the ones column (LAT's and ZF's). Per block, in dispatch order:
    norm1 (rms2: X -> N1); q|k|v|g (gemm, N 13312 = q | k | v | 32 logits | zeros); q norm, k norm (rms2 with b and w, in
    place); RoPE q, RoPE k (rope_tab from the request's table ROPE, in place); attention (dit_fa, keys < n); hgate (O <-
    2 s(G + b_g)(O + b_v) per head); o (gemm -> Y); gadd (X += gate_msa (Y + b_o)); norm2 (-> N1); the context's
    modulation (mod: C -> CM); q'|g' (gemm, N 5120 = q' | 32 logits | zeros); k'|v' (gemm over CM's 1024 rows, N 8192);
    q' norm, k' norm (rms2, in place); cross attention (dit_fa, 1024 keys); hgate; o' (gemm); gadd (gate_tq, b_o');
    norm3; ff in (gemm, 16384); GELU (dit_ew's, the model's tanh form to 1.25e-5); ff out (gemm); gadd (gate_mlp, no
    bias)
    and per step: x_emb (LAT -> X) first; after the blocks the final LayerNorm (ln2: X -> ZF), final (gemm -> V, its
    bias via ZF's ones column), euler LAT += dt_s V.

Rows. The bucket's N video rows (n <= N in use, any frames x height x width): token (f, y, x) row-major, f < F (latent
frames, (frames - 1) / 8 + 1), y < H / 32, x < W / 32. Attention keys: [0, n) (the valid length, a head); the rows past n
are padding (finite: LAT's padding rows are zeros with the ones column, ROPE's zeros). The cross attention's 1024 keys
are the context's rows, always all of them (the CPU text path fills the prompt's padding with the connectors' registers).

LAT rows are [128 values | 1.0 at column 128 | zeros], 512 apart: the pipeline's own packing (patch 1: value c = latent
channel c), normalized latents (the decoder denormalizes); x_emb and final are the checkpoint's matrices.

RoPE ("split": rotate-half inside a head, pair d = dims (d, d + 64)): the request's table ROPE [N, 4096] bf16 (rope_table:
the engine writes it once per request, schedule inputs "rope"), element e of a row = [cos 1024 | sin 1024] of pairs
1024 e .. 1024 e + 1023; head h owns pairs 64 h .. 64 h + 63; pairs 0 and 1 are the identity, pair 2 + 3 k + a turns
by (2 u_a - 1) F_k (axis a = t, h, w; F_k = 1e4^(k / 681) pi / 2 in float32, k < 682), u the token's position as a
fraction of the base size (the midpoint of its pixel span over 20 s, 2048 px, 2048 px).

Sigmas: the distilled checkpoint's fixed grid (DISTILLED_SIGMA_VALUES), FlowMatchEulerDiscreteScheduler with shift 1
(float32, terminal 0): 8 steps, the model's timestep 1000 sigma (exact in float32), dt = sigma_next - sigma (x += dt v).
Nothing depends on the video's size: MOD and DT are made once, at export (mod_8.bin, dt_8.bin), as the bf16 pipeline
computes the modulation (every module's output rounded to bf16).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "LTX-2.5-Distilled-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 16384)

# ---------------------------------------------------------------------------- shape

H = 4096                                     # the video stream's hidden: two dit_ew elements
EL = 2048                                    # dit_ew's row element
HEADS, HD = 32, 128
EL_HEADS = EL // HD                          # 16 heads per dit_ew element
X_LD = H                                     # X, N1, O, Y, C, CM, ROPE rows
K_COL, V_COL, G_COL = H, 2 * H, 3 * H        # the fused row [q | k | v | 32 gate logits | zeros]
QKVG_LD = 3 * H + 1024                       # 13312 (dit_gemm N % 1024: the 32 logits cost 1024 columns)
TQ_LD, TQ_G_COL = H + 1024, H                # the cross attention's [q | 32 gate logits | zeros] (5120)
TKV_LD, TKV_V_COL = 2 * H, H                 # the context's [k | v] (8192)
MLP = 4 * H                                  # 16384
N_LAYERS = 48
L_TXT = 1024                                 # context rows: the text path's output, always 1024 (registers pad it)
LAT_CH, LAT_LD, LAT_ONE = 128, 512, 128      # a token's values, the row (x_emb's K: one row a GEMM row), the ones column
V_LD = 1024                                  # final's N: 128 real columns
ZF_LD, ZF_ONE = H + 512, H                   # the final norm's rows (4608): proj_out's bias at the ones column
EULER_ROWS = EL // 128                       # tokens per euler element (16)
STEPS = 8
SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875)   # DISTILLED_SIGMA_VALUES, then 0
TRAIN_STEPS = 1000
NORM_EPS = 1e-6                              # the blocks' RMSNorms, the q / k norms and the final LayerNorm
FRAME_STEP, VAE_T, VAE_S = 8, 8, 32          # frames 8 k + 1; a latent frame is 8 frames, a token 32 x 32 px
PATCH_PX = SIZE_STEP = 32
FPS = 24.0                                   # the pipeline's default frame rate (the RoPE's: frame_rate / motion_speed)
CAUSAL_OFFSET = 1                            # the VAE's first frame is one frame long

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported), and dit_fa's head dimension.
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "ltx"}
FA_HD = HD

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads; head_slots): the self
# attention's valid length only (the cross attention's keys are always the 1024 context rows; the RoPE is the
# request's table, no ew op takes a head).
ATTN_HEADS = {"vl": "video"}

# What the engine sets a head to, by the name an op's "heads" gives (the schedule repeats it).
HEAD_VALUES = {
    "video": "n = F (H / 32) (W / 32), the video's tokens, F = (frames - 1) / 8 + 1: the self attention's valid key length",
}

# ---------------------------------------------------------------------------- dit_ew (EW_ROPE=ltx), in one place
#
# Every dit_ew spec and parameter run this plan uses is built here (designs/dit_ew/README.md, LTX-2.5: the EW_ROPE=ltx
# build's ops, make_test.ltx_* their parameter helpers). A run is "slack" (n_par elements with a readable element each
# side, every core of a pair reads all of them) or "split" (p_split: 2 n_par elements, core r of a pair reads elements
# r, 2 + r, ..: each core its half of every vector, no slack). The host folds 1 + scale (S); the kernels add nothing.
#   norm    rms2   Y, Z = bf16(RMS([A, B])) S + H              [slack | S (2) | H (2) | slack]   block norms
#   qknorm  rms2   Y, Z = bf16(RMS([A, B] + b)) w               [slack | w (2) | b (2) | slack]   q / k norms, no shift
#   fin     ln2    Y, Z = bf16(LN([A, B])) S + H                [slack | S (2) | H (2) | slack]   the final norm
#   gadd           Y = A + g (B + b)                            [g (2) | b (2)], split           attention residuals
#   gaddf          Y = A + g B                                  [g (2)], split                   the FF residual
#   mod            Y = A S + H                                  [S (2) | H (2)], split           the context's modulation
#   hgate          O_h = 2 s(G_h + b_g,h)(O_h + b_v,h)          [b_v (2) | b_g (2)], split       b_g: 16 heads an element
#   rope_tab       y_d = x_d c - x_(d+64) s, y_(d+64) = x_(d+64) c + x_d s   B = the table          no run
#   gelu           Y = gelu_tanh(A) in place (two degree-6 fits, 1.25e-5)                         no run
#   euler          Y = A + dt B                                 [slack | dt (fp32) | slack]
EW_RUNS = {
    "norm": {"n_par": 4, "idx": {"scale": 0, "shift": 2}},
    "qknorm": {"n_par": 4, "idx": {"scale": 0, "bias": 2}},
    "fin": {"n_par": 4, "idx": {"scale": 0, "shift": 2}},
    "gadd": {"n_par": 2, "idx": {"gate": 0, "bias": 1}, "p_split": 1},
    "gaddf": {"n_par": 1, "idx": {"gate": 0}, "p_split": 1},
    "mod": {"n_par": 2, "idx": {"scale": 0, "shift": 1}, "p_split": 1},
    "hgate": {"n_par": 2, "idx": {"bias": 0, "gate": 1}, "p_split": 1},
}
HEADS_BEFORE = 1008                          # hgate's "heads" view reads columns [off - 1008, off + 40) of a row


def run_elems(kind: str) -> int:
    """A run's elements as it sits in its buffer: n_par with a slack element each side, or 2 n_par split."""
    r = EW_RUNS[kind]
    return 2 * r["n_par"] if r.get("p_split") else r["n_par"] + 2


bf = fx.bf                                   # float32 of bf16(x), round to nearest even


def _vec2(v) -> np.ndarray:
    """A 4096 vector as two elements [2, EL] (bf16)."""
    return np.asarray(v, np.float32).reshape(2, EL).astype(bfloat16)


def run_norm(scale1, shift) -> np.ndarray:
    """rms2 / ln2 run (bf16 [6, EL]): slack, S = 1 + scale (as the model rounds it), H = shift, slack."""
    out = np.zeros((6, EL), bfloat16)
    out[1:3], out[3:5] = _vec2(scale1), _vec2(shift)
    return out


def run_qknorm(w, bias) -> np.ndarray:
    """rms2 with a bias (bf16 [6, EL]): slack, the norm's weight w, the projection's bias b, slack
    (make_test.ltx_qk_norm_params(w, b) between the slack)."""
    out = np.zeros((6, EL), bfloat16)
    out[1:3], out[3:5] = _vec2(w), _vec2(bias)
    return out


def run_split(*vecs) -> np.ndarray:
    """A split run of 4096 vectors (bf16 [2 len(vecs), EL]): [a 0:2048 | a 2048:4096 | b 0:2048 | ..]."""
    return np.concatenate([_vec2(v) for v in vecs])


def run_gadd(gate, bias) -> np.ndarray:
    """make_test.ltx_gate_params(g, b_o)."""
    return run_split(gate, bias)


def run_gaddf(gate) -> np.ndarray:
    """make_test.ltx_gate_params(g): the FF residual's (no bias)."""
    return run_split(gate)


def run_mod(scale1, shift) -> np.ndarray:
    """mod's run: S, H (the same four elements as make_test.ltx_norm_params(scale_kv, shift_kv))."""
    return run_split(scale1, shift)


def run_hgate(bias_v, bias_g) -> np.ndarray:
    """hgate's run (bf16 [4, EL]): b_v's halves, then per element its 16 heads' b_g (the rest of the element zero):
    make_test.ltx_hgate_params(b_v, b_g)."""
    g = np.zeros((2, EL), np.float32)
    g[0, :EL_HEADS], g[1, :EL_HEADS] = np.asarray(bias_g, np.float32)[:EL_HEADS], np.asarray(bias_g, np.float32)[EL_HEADS:]
    return np.concatenate([_vec2(bias_v), g.astype(bfloat16)])


def _view(T, ld, off=0, E=1):
    return {"off": off, "ld": ld, "T": T, "E": E}


def _sizes(X, B, P, Y, Z):
    return {"X": X, "B": B, "P": P, "Y": Y, "Z": Z}


def _run_fields(kind: str) -> dict:
    r = EW_RUNS[kind]
    out = {"p_off": 0 if r.get("p_split") else EL, "n_par": r["n_par"], "idx": dict(r["idx"])}
    if r.get("p_split"):
        out["p_split"] = 1
    return out


def ew_norm(T: int, ld_a: int, ld_y: int, kind: str = "norm", y_rows: int | None = None) -> dict:
    """rms2 (or ln2: kind "fin") of a 4096 row read as its two elements on one core, A rows ld_a apart into Y rows ld_y
    apart (the columns past 4096 not touched)."""
    yr = y_rows or T
    return {"op": "res_ln_mod", "norm": "ln2" if kind == "fin" else "rms2", "a": _view(T, ld_a), "b": _view(T, ld_a, EL),
            "y": _view(T, ld_y), "z": _view(T, ld_y, EL), **_run_fields(kind),
            "sizes": _sizes(T * ld_a, T * ld_a, run_elems(kind) * EL, yr * ld_y, yr * ld_y)}


def ew_qknorm(T: int, ld: int, off: int, size: int) -> dict:
    """rms2 with a bias, in place on the 4096 columns at `off` of rows ld apart (q or k of a fused row)."""
    return {"op": "res_ln_mod", "norm": "rms2", "a": _view(T, ld, off), "b": _view(T, ld, off + EL),
            "y": _view(T, ld, off), "z": _view(T, ld, off + EL), **_run_fields("qknorm"),
            "sizes": _sizes(size, size, run_elems("qknorm") * EL, size, size)}


def ew_gadd(T: int, kind: str = "gadd") -> dict:
    """X += g (Y + b) (kind "gaddf": X += g Y), E = 2 views of X and Y (rows 4096 apart), in place."""
    return {"op": "gadd", "a": _view(T, X_LD, 0, 2), "b": _view(T, X_LD, 0, 2), "y": _view(T, X_LD, 0, 2),
            **_run_fields(kind), "sizes": _sizes(T * X_LD, T * X_LD, run_elems(kind) * EL, T * X_LD, EL)}


def ew_mod(T: int) -> dict:
    """CM = C S + H over the context's rows (E = 2)."""
    return {"op": "mod", "a": _view(T, X_LD, 0, 2), "y": _view(T, X_LD, 0, 2), **_run_fields("mod"),
            "sizes": _sizes(T * X_LD, EL, run_elems("mod") * EL, T * X_LD, EL)}


def ew_rope(T: int, off: int) -> dict:
    """rope_tab in place on q or k (the fused row's 4096 columns at `off`, E = 2), B the table ROPE (E = 2)."""
    size = T * QKVG_LD
    return {"op": "rope_tab", "a": _view(T, QKVG_LD, off, 2), "b": _view(T, X_LD, 0, 2), "y": _view(T, QKVG_LD, off, 2),
            "sizes": _sizes(size, T * X_LD, EL, size, EL)}


def ew_hgate(T: int, g_ld: int, g_col: int) -> dict:
    """hgate in place on O (E = 2); B a "heads" view of the 32 logits at column g_col of rows g_ld apart: it reads
    columns [g_col - 1008, g_col + 40) of a row (two 1024-value chunks 8 apart, element e's first chunk ending with heads
    16 e ..'s logits)."""
    assert g_col >= HEADS_BEFORE, g_col
    return {"op": "hgate", "a": _view(T, X_LD, 0, 2), "b": {"kind": "heads", "off": g_col, "ld": g_ld, "T": T},
            "y": _view(T, X_LD, 0, 2), **_run_fields("hgate"),
            "sizes": _sizes(T * X_LD, T * g_ld, run_elems("hgate") * EL, T * X_LD, EL)}


def ew_gelu(T: int) -> dict:
    """GELU in place on FF's rows (E = 8)."""
    return {"op": "gelu", "a": _view(T, MLP, 0, MLP // EL), "y": _view(T, MLP, 0, MLP // EL),
            "sizes": _sizes(T * MLP, EL, EL, T * MLP, EL)}


def ew_euler(N: int) -> dict:
    """LAT += dt V: tile views of 16 tokens x 128 (LAT rows 512 apart, V rows 1024 apart: the NPU-tested strides)."""
    return fx.euler_stream(N, EL, LAT_LD, V_LD)


# ---------------------------------------------------------------------------- sizes

bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens


def latent_grid(frames: int, height: int, width: int) -> tuple[int, int, int]:
    """(F, Hl, Wl): the latent frames and the latent's size of a video of `frames` (8 k + 1) frames of height x width px
    (multiples of 32)."""
    if frames < 1 or (frames - 1) % FRAME_STEP or height % VAE_S or width % VAE_S or height <= 0 or width <= 0:
        raise ValueError(f"a video is 8 k + 1 frames of multiples of 32 px (got {frames} x {height} x {width})")
    return (frames - 1) // VAE_T + 1, height // VAE_S, width // VAE_S


def video_tokens(frames: int, height: int, width: int) -> int:
    F, Hl, Wl = latent_grid(frames, height, width)
    return F * Hl * Wl


# ---------------------------------------------------------------------------- sigmas and modulation

def ltx25_sigmas() -> np.ndarray:
    """The scheduler's sigmas (float32, STEPS + 1 values, terminal 0): the grid as float32 (shift 1 leaves it)."""
    return np.append(np.array(SIGMAS, np.float32), np.float32(0)).astype(np.float32)


def model_time(sig: np.ndarray | None = None) -> np.ndarray:
    """The transformer's timesteps (float32, one per step): the scheduler's sigma * 1000 (also prompt_adaln's sigma)."""
    sig = ltx25_sigmas() if sig is None else np.asarray(sig, np.float32)
    return (sig[:-1] * np.float32(TRAIN_STEPS)).astype(np.float32)


def step_dt(sig: np.ndarray | None = None) -> np.ndarray:
    """dt_s = sigma_{s+1} - sigma_s (float32): the scheduler's step, x + dt v."""
    sig = ltx25_sigmas() if sig is None else np.asarray(sig, np.float32)
    return (sig[1:] - sig[:-1]).astype(np.float32)


def timestep_features(ts) -> np.ndarray:
    """Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0) of t (float32 as diffusers' get_timestep_embedding):
    [cos | sin] of t f_i, f_i = exp(-ln(1e4) i / 128). exp, cos and sin are taken in float64 and rounded to float32
    once: torch's float32 ones are (numpy's float32 ones are not: 9 bf16 features of the grid's would differ)."""
    half = 128
    expo = (np.float32(-math.log(10000.0)) * np.arange(half, dtype=np.float32)).astype(np.float32) / np.float32(half)
    freq = np.exp(expo.astype(np.float64)).astype(np.float32)
    ang = (np.asarray(ts, np.float32)[:, None] * freq[None, :]).astype(np.float32).astype(np.float64)
    return np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)


def _linear(x, get, p: str) -> np.ndarray:
    """A bf16 Linear as the pipeline runs it: bf16 inputs and weights, an fp32 accumulation (here float64, then
    float32) with the bias, the output rounded to bf16 once."""
    y = np.asarray(x, np.float64) @ bf(get(p + "weight")).astype(np.float64).T + bf(get(p + "bias")).astype(np.float64)
    return bf(y.astype(np.float32))


def _silu(x) -> np.ndarray:
    """SiLU of bf16 values, rounded to bf16 (torch computes a bf16 tensor's in float32)."""
    x = np.asarray(x, np.float64)
    return bf((x / (1.0 + np.exp(-x))).astype(np.float32))


def adaln_single(get, prefix: str, ts) -> tuple[np.ndarray, np.ndarray]:
    """(out, emb) of an LTX2AdaLayerNormSingle at the model's timesteps ts, as the bf16 pipeline computes it: emb =
    linear_2(silu(linear_1(bf16(features(t))))) (embedded_timestep), out = linear(silu(emb)); bf16 values as float32."""
    p = prefix + "emb.timestep_embedder."
    tp = bf(timestep_features(ts))
    emb = _linear(_silu(_linear(tp, get, p + "linear_1.")), get, p + "linear_2.")
    return _linear(_silu(emb), get, prefix + "linear."), emb


# the nine vectors of a block's scale_shift_table + temb, in its order, and the prompt table's two
MOD_CHUNKS = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp", "shift_tq", "scale_tq",
              "gate_tq")
KV_CHUNKS = ("shift_kv", "scale_kv")


def time_vectors(get, ts: np.ndarray | None = None) -> dict:
    """{"temb": [steps, 9 x 4096], "emb": [steps, 4096], "temb_p": [steps, 2 x 4096]} at the model's timesteps (default
    model_time()): time_embed(t) and prompt_adaln(sigma = t, the pipeline passes the timestep), bf16 values."""
    ts = model_time() if ts is None else np.asarray(ts, np.float32)
    temb, emb = adaln_single(get, "time_embed.", ts)
    temb_p, _ = adaln_single(get, "prompt_adaln.", ts)
    return {"temb": temb, "emb": emb, "temb_p": temb_p}


def mod_vectors(get, tv: dict, blocks=range(N_LAYERS)) -> dict:
    """{(block, chunk): float32 [steps, 4096]} (MOD_CHUNKS and KV_CHUNKS: the table + the step's vector, a bf16 add) and
    {("final", "shift" | "scale")}: scale_shift_table + emb. bf16 values."""
    steps = len(tv["emb"])
    out = {}
    for j in blocks:
        t = bf(get(f"transformer_blocks.{j}.scale_shift_table"))
        m = bf(t[None] + tv["temb"].reshape(steps, len(MOD_CHUNKS), H))
        for c, name in enumerate(MOD_CHUNKS):
            out[(j, name)] = np.ascontiguousarray(m[:, c])
        t = bf(get(f"transformer_blocks.{j}.prompt_scale_shift_table"))
        m = bf(t[None] + tv["temb_p"].reshape(steps, len(KV_CHUNKS), H))
        for c, name in enumerate(KV_CHUNKS):
            out[(j, name)] = np.ascontiguousarray(m[:, c])
    t = bf(get("scale_shift_table"))
    out[("final", "shift")], out[("final", "scale")] = bf(t[0][None] + tv["emb"]), bf(t[1][None] + tv["emb"])
    return out


# MOD, per step: per block seven runs, each on its own pages (an element of 2048 bf16 is one 4 KiB page), then the final
# run:
#   n1 [slack | 1 + scale_msa | shift_msa | slack]     g1 [gate_msa | b_o] (split)
#   n2 [slack | 1 + scale_tq | shift_tq | slack]       kv [1 + scale_kv | shift_kv] (split; the context's modulation)
#   g2 [gate_tq | b_o'] (split)                        n3 [slack | 1 + scale_mlp | shift_mlp | slack]
#   g3 [gate_mlp] (split)                              final [slack | 1 + scale | shift | slack]
# 1 + scale is rounded to bf16 as the model rounds it; the to_out biases ride the gadd runs (static, repeated per step:
# a run is one buffer).
PAGE = 4096
MOD_RUNS = (("n1", "norm"), ("g1", "gadd"), ("n2", "norm"), ("kv", "mod"), ("g2", "gadd"), ("n3", "norm"),
            ("g3", "gaddf"))
RUN_OFF, _o = {}, 0
for _name, _kind in MOD_RUNS:
    RUN_OFF[_name] = _o
    _o += run_elems(_kind) * EL * 2
BLOCK_SLOT = _o                              # bytes of a block's runs (34 pages)
RUN_KIND = dict(MOD_RUNS)
FIN_OFF = N_LAYERS * BLOCK_SLOT
MOD_STEP = FIN_OFF + run_elems("fin") * EL * 2
DT_SLOT = kp.DT_SLOT * EL * 2                # bytes: slack, dt (fp32 at its start), slack, pad (4 pages)
assert EL * 2 % PAGE == 0 and BLOCK_SLOT % PAGE == 0 and MOD_STEP % PAGE == 0 and DT_SLOT % PAGE == 0
del _o, _name, _kind


def mod_offset(s: int, j: int, run: str) -> int:
    """MOD's byte offset of step s, block j's run (n1, g1, n2, kv, g2, n3, g3)."""
    return s * MOD_STEP + j * BLOCK_SLOT + RUN_OFF[run]


def fin_offset(s: int) -> int:
    """MOD's byte offset of step s's final run."""
    return s * MOD_STEP + FIN_OFF


def ltx25_mod_params(get, tv: dict | None = None, blocks=range(N_LAYERS)) -> np.ndarray:
    """MOD (bf16 [steps * MOD_STEP / 2]) of the fixed grid (time_vectors(get) unless given); get reads the transformer
    as float32. Blocks not in `blocks` are left zero."""
    tv = time_vectors(get) if tv is None else tv
    steps = len(tv["emb"])
    v = mod_vectors(get, tv, blocks)
    out = np.zeros(steps * MOD_STEP // 2, bfloat16)
    one = np.float32(1)

    def put(off, run):
        out[off // 2:off // 2 + run.size] = run.ravel()
    for j in blocks:
        p = f"transformer_blocks.{j}."
        b_o1, b_o2 = bf(get(p + "attn1.to_out.0.bias")), bf(get(p + "attn2.to_out.0.bias"))
        for s in range(steps):
            m = {c: v[(j, c)][s] for c in MOD_CHUNKS + KV_CHUNKS}
            put(mod_offset(s, j, "n1"), run_norm(bf(one + m["scale_msa"]), m["shift_msa"]))
            put(mod_offset(s, j, "g1"), run_gadd(m["gate_msa"], b_o1))
            put(mod_offset(s, j, "n2"), run_norm(bf(one + m["scale_tq"]), m["shift_tq"]))
            put(mod_offset(s, j, "kv"), run_mod(bf(one + m["scale_kv"]), m["shift_kv"]))
            put(mod_offset(s, j, "g2"), run_gadd(m["gate_tq"], b_o2))
            put(mod_offset(s, j, "n3"), run_norm(bf(one + m["scale_mlp"]), m["shift_mlp"]))
            put(mod_offset(s, j, "g3"), run_gaddf(m["gate_mlp"]))
    for s in range(steps):
        put(fin_offset(s), run_norm(bf(one + v[("final", "scale")][s]), v[("final", "shift")][s]))
    return out


def dt_params(sig: np.ndarray | None = None) -> np.ndarray:
    """DT: per step dt = sigma_{s+1} - sigma_s as fp32 at its slot's second element."""
    sig = ltx25_sigmas() if sig is None else np.asarray(sig, np.float32)
    return kp.dt_params(sig, len(sig) - 1, el=EL, slot=DT_SLOT // 2)


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def _x_emb(g) -> np.ndarray:
    """proj_in over a LAT row, its bias at the ones column."""
    out = _grid(g("proj_in.weight").T, 512, H)
    out[LAT_ONE] = g("proj_in.bias")
    return out


def _final(g) -> np.ndarray:
    """proj_out over a ZF row, its bias at the ones column."""
    out = _grid(g("proj_out.weight").T, ZF_LD, V_LD)
    out[ZF_ONE, :LAT_CH] = g("proj_out.bias")
    return out


def _qkvg(g, p: str) -> np.ndarray:
    """attn1's [q | k | v | 32 gate logits | zeros] without biases (they ride the ew runs)."""
    out = np.zeros((H, QKVG_LD), np.float32)
    for c, col in (("to_q", 0), ("to_k", K_COL), ("to_v", V_COL)):
        out[:, col:col + H] = g(p + f"attn1.{c}.weight").T
    out[:, G_COL:G_COL + HEADS] = g(p + "attn1.to_gate_logits.weight").T
    return out


def _tq(g, p: str) -> np.ndarray:
    """attn2's [q' | 32 gate logits | zeros] (from the norm2 rows)."""
    out = np.zeros((H, TQ_LD), np.float32)
    out[:, :H] = g(p + "attn2.to_q.weight").T
    out[:, TQ_G_COL:TQ_G_COL + HEADS] = g(p + "attn2.to_gate_logits.weight").T
    return out


def _tkv(g, p: str) -> np.ndarray:
    """attn2's [k' | v'] (from the modulated context rows)."""
    return np.concatenate([g(p + "attn2.to_k.weight").T, g(p + "attn2.to_v.weight").T], 1)


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N], source tensors)}; get reads the transformer."""
    specs = {"x_emb": (512, H, _x_emb, ("proj_in.weight", "proj_in.bias")),
             "final": (ZF_LD, V_LD, _final, ("proj_out.weight", "proj_out.bias"))}
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}."
        a1 = tuple(p + f"attn1.{c}.weight" for c in ("to_q", "to_k", "to_v", "to_gate_logits"))
        specs |= {
            f"l{j}.qkvg": (H, QKVG_LD, lambda g, p=p: _qkvg(g, p), a1),
            f"l{j}.o": (H, H, lambda g, p=p: g(p + "attn1.to_out.0.weight").T, (p + "attn1.to_out.0.weight",)),
            f"l{j}.tq": (H, TQ_LD, lambda g, p=p: _tq(g, p), (p + "attn2.to_q.weight", p + "attn2.to_gate_logits.weight")),
            f"l{j}.tkv": (H, TKV_LD, lambda g, p=p: _tkv(g, p), (p + "attn2.to_k.weight", p + "attn2.to_v.weight")),
            f"l{j}.to": (H, H, lambda g, p=p: g(p + "attn2.to_out.0.weight").T, (p + "attn2.to_out.0.weight",)),
            f"l{j}.ffin": (H, MLP, lambda g, p=p: g(p + "ff.net.0.proj.weight").T, (p + "ff.net.0.proj.weight",)),
            f"l{j}.ffout": (MLP, H, lambda g, p=p: g(p + "ff.net.2.weight").T, (p + "ff.net.2.weight",)),
        }
    return specs


def small_tensor_names() -> list[str]:
    """What PARAMS and MOD read besides the GEMM weights: every block's biases, norm weights and tables, and the global
    time modules (exporters keep these while the shards come and go)."""
    names = ["scale_shift_table"]
    for m in ("time_embed.", "prompt_adaln."):
        names += [m + f"emb.timestep_embedder.linear_{i}.{t}" for i in (1, 2) for t in ("weight", "bias")]
        names += [m + "linear.weight", m + "linear.bias"]
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}."
        names += [p + "scale_shift_table", p + "prompt_scale_shift_table"]
        for a in ("attn1", "attn2"):
            names += [p + f"{a}.{c}.bias" for c in ("to_q", "to_k", "to_v", "to_out.0", "to_gate_logits")]
            names += [p + f"{a}.norm_q.weight", p + f"{a}.norm_k.weight"]
    return names


# ---------------------------------------------------------------------------- parameters

def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs, per block: the q / k norms (bias and weight) of both attentions and the hgate runs
    (b_v, b_g)."""
    slots = []
    for j in range(N_LAYERS):
        slots += [(f"qn{j}", run_elems("qknorm")), (f"kn{j}", run_elems("qknorm")), (f"hg{j}", run_elems("hgate")),
                  (f"tqn{j}", run_elems("qknorm")), (f"tkn{j}", run_elems("qknorm")), (f"hgx{j}", run_elems("hgate"))]
    return slots


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def fill_params(get, blocks=range(N_LAYERS)) -> np.ndarray:
    """PARAMS contents (bf16): every block's q / k norm runs (the projections' biases, the norms' weights) and hgate runs
    (v's bias, the gate logits' bias), both attentions. Blocks not in `blocks` are left zero."""
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)

    def put(name, run):
        off, nb = table[name]
        assert run.size * 2 == nb, (name, run.shape, nb)
        out[off // 2:off // 2 + run.size] = run.ravel()
    for j in blocks:
        p = f"transformer_blocks.{j}."
        for a, (qn, kn, hg) in (("attn1", ("qn", "kn", "hg")), ("attn2", ("tqn", "tkn", "hgx"))):
            put(f"{qn}{j}", run_qknorm(get(p + f"{a}.norm_q.weight"), get(p + f"{a}.to_q.bias")))
            put(f"{kn}{j}", run_qknorm(get(p + f"{a}.norm_k.weight"), get(p + f"{a}.to_k.bias")))
            put(f"{hg}{j}", run_hgate(get(p + f"{a}.to_v.bias"), get(p + f"{a}.to_gate_logits.bias")))
    return out


# ---------------------------------------------------------------------------- the RoPE table (the engine's, per request)

ROPE_THETA = 10000.0
ROPE_K = H // 6                              # 682 frequencies per axis
ROPE_PAD = H // 2 - 3 * ROPE_K               # 2 identity pairs at the front of a row
ROPE_BASE = (20.0, 2048.0, 2048.0)           # pos_embed_max_pos (s), base_height, base_width (px)


def rope_freqs() -> np.ndarray:
    """F_k, k < 682 (float32): 1e4^(k / 681) pi / 2 in float64, rounded to float32 -- the model's frequencies bit for bit
    (torch.linspace and pow in float64 with rope_double_precision, then .float())."""
    k = np.arange(ROPE_K, dtype=np.float64)
    return (np.power(ROPE_THETA, k / (ROPE_K - 1)) * (math.pi / 2.0)).astype(np.float32)


def rope_fractions(frames: int, height: int, width: int, fps: float = FPS) -> tuple[np.ndarray, ...]:
    """(u_t [F], u_h [Hl], u_w [Wl]) float64: a latent index's position as a fraction of the base size, the midpoint of
    its span: frame f spans frames [max(0, 8 f - 7), 8 f + 1) (the VAE's causal first frame), u_t = (max(0, 8 f - 7) +
    8 f + 1) / (40 fps) (seconds over 20, one division by the float64 product 40 fps); row y spans px [32 y, 32 y + 32),
    u_h = (32 y + 16) / 2048, u_w likewise (exact)."""
    F, Hl, Wl = latent_grid(frames, height, width)
    f = np.arange(F, dtype=np.int64)
    start = np.maximum(0, VAE_T * f + CAUSAL_OFFSET - VAE_T)
    end = VAE_T * f + VAE_T + CAUSAL_OFFSET - VAE_T
    u_t = (start + end).astype(np.float64) / (2.0 * ROPE_BASE[0] * float(fps))
    u_h = (VAE_S * np.arange(Hl, dtype=np.float64) + VAE_S / 2) / ROPE_BASE[1]
    u_w = (VAE_S * np.arange(Wl, dtype=np.float64) + VAE_S / 2) / ROPE_BASE[2]
    return u_t, u_h, u_w


def rope_angles(frames: int, height: int, width: int, fps: float = FPS) -> np.ndarray:
    """[n, 2048] float64: every token's (f, y, x row-major) pair angles; pairs 0, 1 zero (the identity), pair 2 + 3 k + a
    = (2 u_a - 1) F_k, a = 0, 1, 2 for t, h, w."""
    u = rope_fractions(frames, height, width, fps)
    F, Hl, Wl = len(u[0]), len(u[1]), len(u[2])
    fr = rope_freqs().astype(np.float64)
    ang = [(2.0 * ua - 1.0)[:, None] * fr[None, :] for ua in u]          # [F | Hl | Wl, 682]
    out = np.zeros((F, Hl, Wl, ROPE_K, 3))
    out[..., 0] = ang[0][:, None, None, :]
    out[..., 1] = ang[1][None, :, None, :]
    out[..., 2] = ang[2][None, None, :, :]
    return np.concatenate([np.zeros((F * Hl * Wl, ROPE_PAD)), out.reshape(F * Hl * Wl, 3 * ROPE_K)], 1)


def rope_table(frames: int, height: int, width: int, fps: float = FPS, rows: int | None = None) -> np.ndarray:
    """The request's table ROPE (bf16 [rows, 4096], default rows = the video's tokens n): row r < n = token r ((f, y, x)
    row-major), element e = [cos | sin] of pairs 1024 e .. 1024 e + 1023 (rope_angles), each cos / sin computed in float64
    and rounded to float32, then to bf16 (round to nearest even both times); rows n.. zero. The engine writes the
    bucket's N rows once per request (schedule inputs "rope")."""
    ang = rope_angles(frames, height, width, fps)
    n = len(ang)
    rows = n if rows is None else rows
    if rows < n:
        raise ValueError(f"{n} tokens do not fit {rows} rows")
    c = np.cos(ang).astype(np.float32).astype(bfloat16).reshape(n, 2, EL // 2)
    s = np.sin(ang).astype(np.float32).astype(bfloat16).reshape(n, 2, EL // 2)
    out = np.zeros((rows, H), bfloat16)
    out[:n] = np.concatenate([c, s], 2).reshape(n, H)
    return out


def rope_input(N: int) -> dict:
    """The schedule's "rope" input: what the engine writes into ROPE per request."""
    return {"buffer": "ROPE", "offset": 0, "rows": N, "row_elems": H, "bytes": N * H * 2,
            "from": "frames, height, width, fps (the RoPE's frame rate: frame_rate / motion_speed, 24 by default)",
            "values": "ltx25_pipeline.rope_table(frames, height, width, fps, rows=N): all N rows, rewritten whenever the "
                      "video's frames, size or frame rate change",
            "formula": "token r = (f, y, x) row-major (f < F = (frames - 1) / 8 + 1, y < height / 32, x < width / 32). "
                       "u_t = (max(0, 8 f - 7) + 8 f + 1) / (40 fps), u_h = (32 y + 16) / 2048, u_w = (32 x + 16) / "
                       "2048 (float64; u_t one division by the float64 product 40 fps). Pair i < 2: angle 0; pair i = 2 + "
                       "3 k + a (k < 682, a = 0, 1, 2 for t, h, w): angle (2 u_a - 1) F_k in float64, F_k the float32 "
                       "freq_bits[k] (= float32(1e4^(k / 681) pi / 2)). Row r, element e (e = 0, 1; 2048 bf16 each): "
                       "bf16(float32(cos(angle of pair 1024 e + j))) for j < 1024, then the same of sin (float64 cos / "
                       "sin, rounded to float32, then to bf16, round to nearest even both times). Rows past the video's "
                       "tokens zero. Head h's dims (d, d + 64) turn by pair 64 h + d",
            "freq_bits": [int(b) for b in rope_freqs().view(np.uint32)]}


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024) -> fx.ZPlan:
    """A token bucket: the 8 steps over `tokens` video rows (a multiple of 512); no text phase (C is the CPU's) and no
    VAE. An op that takes runtime parameters has "heads": {slot: HEAD_VALUES name}; every op carries "block" (-1 outside
    the blocks). pl.meta["blocks"]: step 0's (first, last) op index of every block."""
    assert steps == STEPS, f"the distilled checkpoint runs its fixed {STEPS}-step grid"
    N = tokens
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "C": L_TXT * X_LD, "CM": L_TXT * X_LD, "TKV": L_TXT * TKV_LD,
        "X": N * X_LD, "N1": N * X_LD, "QKVG": N * QKVG_LD, "O": N * X_LD, "Y": N * X_LD,
        "TQ": N * TQ_LD, "FF": N * MLP, "ROPE": N * X_LD, "ZF": N * ZF_LD, "V": Tp * V_LD,
        "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl, blocks=True)
    whole, par, op, gemm, ew = rec.whole, rec.par, rec.op, rec.gemm, rec.ew

    def cols(n, ld, rows_):
        return ("buf", n, 0, rows_ * ld * 2)

    def mod(s, j, run):
        return ("buf", "MOD", mod_offset(s, j, run), run_elems(RUN_KIND[run]) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    X, N1, QKVG, O, Y, TQ, FF, ROPE, ZF = (whole(n) for n in ("X", "N1", "QKVG", "O", "Y", "TQ", "FF", "ROPE", "ZF"))
    C, CM, TKV = whole("C"), whole("CM"), whole("TKV")
    meta_blocks = []
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        rec.block = -1
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", X, "proj_in")
        for j in range(N_LAYERS):
            rec.block = j
            b0 = len(ops)
            # self attention
            ew(f"m{N}_norm", X, X, mod(s, j, "n1"), N1, N1, f"l{j} norm1 (1 + scale_msa, shift_msa)")
            gemm(f"m{N}_qkvg", N1, f"l{j}.qkvg", QKVG, f"l{j} q|k|v|gate logits")
            ew(f"m{N}_qn", QKVG, QKVG, par(f"qn{j}"), QKVG, QKVG, f"l{j} q norm (+ b_q, w_q)")
            ew(f"m{N}_kn", QKVG, QKVG, par(f"kn{j}"), QKVG, QKVG, f"l{j} k norm (+ b_k, w_k)")
            ew(f"m{N}_rq", QKVG, ROPE, None, QKVG, None, f"l{j} q RoPE")
            ew(f"m{N}_rk", QKVG, ROPE, None, QKVG, None, f"l{j} k RoPE")
            op("fa", f"m{N}_attn", [QKVG] * 3 + [O], f"l{j} attention", ATTN_HEADS)
            ew(f"m{N}_hg", O, QKVG, par(f"hg{j}"), O, None, f"l{j} attention x 2 sigmoid(gate) (+ b_v, b_g)")
            gemm(f"m{N}_o", O, f"l{j}.o", Y, f"l{j} attn1 to_out")
            ew(f"m{N}_gadd", X, Y, mod(s, j, "g1"), X, None, f"l{j} residual (gate_msa, + b_o)")
            # text cross attention
            ew(f"m{N}_norm", X, X, mod(s, j, "n2"), N1, N1, f"l{j} norm2 (1 + scale_tq, shift_tq)")
            ew(f"m{L_TXT}_mod", C, None, mod(s, j, "kv"), CM, None, f"l{j} context (1 + scale_kv, shift_kv)")
            gemm(f"m{N}_tq", N1, f"l{j}.tq", TQ, f"l{j} cross q|gate logits")
            gemm(f"m{L_TXT}_tkv", CM, f"l{j}.tkv", TKV, f"l{j} cross k|v")
            ew(f"m{N}_tqn", TQ, TQ, par(f"tqn{j}"), TQ, TQ, f"l{j} cross q norm (+ b_q, w_q)")
            ew(f"m{L_TXT}_tkn", TKV, TKV, par(f"tkn{j}"), TKV, TKV, f"l{j} cross k norm (+ b_k, w_k)")
            op("fa", f"m{N}_xattn", [TQ, TKV, TKV, O], f"l{j} cross attention")
            ew(f"m{N}_hgx", O, TQ, par(f"hgx{j}"), O, None, f"l{j} cross attention x 2 sigmoid(gate) (+ b_v, b_g)")
            gemm(f"m{N}_o", O, f"l{j}.to", Y, f"l{j} attn2 to_out")
            ew(f"m{N}_gadd", X, Y, mod(s, j, "g2"), X, None, f"l{j} residual (gate_tq, + b_o)")
            # feed forward
            ew(f"m{N}_norm", X, X, mod(s, j, "n3"), N1, N1, f"l{j} norm3 (1 + scale_mlp, shift_mlp)")
            gemm(f"m{N}_ffin", N1, f"l{j}.ffin", FF)
            ew(f"m{N}_gelu", FF, None, None, FF, None, f"l{j} GELU")
            gemm(f"m{N}_ffout", FF, f"l{j}.ffout", Y)
            ew(f"m{N}_gaddf", X, Y, mod(s, j, "g3"), X, None, f"l{j} residual (gate_mlp)")
            if s == 0:
                meta_blocks.append((b0, len(ops) - 1))
        rec.block = -1
        ew(f"m{N}_fin", X, X, ("buf", "MOD", fin_offset(s), run_elems("fin") * EL * 2), ZF, ZF,
           "norm_out (1 + scale, shift)")
        gemm(f"m{N}_final", ZF, "final", cols("V", V_LD, N), "proj_out")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    pl.meta["blocks"] = meta_blocks
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format; an op with runtime parameters
    has a fifth element, its heads)."""
    buffers = dict(pl.buffers)
    N = pl.tokens
    Tp = EULER_ROWS * euler_elems(N)

    ops = fx.schedule_ops(pl)
    return {
        "model": "ltx25", "kind": "video", "tokens": N, "steps": pl.steps, "text_tokens": L_TXT,
        # a LAT row and how much of it is the latent: the rest is the ones column and zeros
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        # MOD and DT of the fixed grid (nothing else changes them), PARAMS with the q / k norms' biases and weights and
        # the hgate runs; every other buffer starts zeroed
        "init": fx.step_init(pl),
        # [buffer, first element, element stride, count]: bf16 1.0, written when the buffers are made (LAT's again
        # whenever the host rewrites the latents)
        "ones": [["LAT", LAT_ONE, LAT_LD, Tp], ["ZF", ZF_ONE, ZF_LD, N]],
        "inputs": {
            # C: the CPU text path's video context C_v [1024, 4096] (the connectors' output: the prompt's rows and the
            # registers after them), written once per prompt; read by every block and step (the modulation is per step)
            "context": "C", "context_rows": L_TXT, "context_dim": H, "context_ld": X_LD,
            # LAT rows 0..n-1: the noise, then the latents, the first 128 values of a 512 row (token (f, y, x)
            # row-major, value c = latent channel c, normalized); the rows past n zero (and 1.0 in the ones column) at
            # a request's start: the steps move them
            "latents": "LAT", "latent_values": LAT_CH, "latent_row_elems": LAT_LD,
            "video": {"grid_w": "width / 32", "grid_h": "F (height / 32): the latent frames stacked",
                      "tokens": "F (height / 32) (width / 32) <= N", "order": "(f, y, x) row-major"},
            # before a request's first step: rope_table(frames, height, width, fps, rows=N) into ROPE
            "rope": rope_input(N),
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {f"m{L_TXT}_tkv": dict(M=L_TXT, K=H, N=TKV_LD, role="block cross k|v over the modulated context's rows")}
    for N in buckets:
        out[f"m{N}_qkvg"] = dict(M=N, K=H, N=QKVG_LD, role=f"block q|k|v|gate logits (N 12320 -> 13312), {N} rows")
        out[f"m{N}_o"] = dict(M=N, K=H, N=H, role=f"block attn1 / attn2 to_out, {N} rows")
        out[f"m{N}_tq"] = dict(M=N, K=H, N=TQ_LD, role=f"block cross q|gate logits (N 4128 -> 5120), {N} rows")
        out[f"m{N}_ffin"] = dict(M=N, K=H, N=MLP, role=f"block ff in (no epilogue: dit_ew's GELU), {N} rows")
        out[f"m{N}_ffout"] = dict(M=N, K=MLP, N=H, role=f"block ff out, {N} rows")
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=H, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="proj_in (K 128 -> 512, bias row 128)")
        out[f"m{N}_final"] = dict(M=N, K=ZF_LD, N=V_LD, role="proj_out (N 128 -> 1024, bias row 4096)")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """The self attention (keys < n: a head) and the cross attention (the 1024 context rows), head dim 128."""
    out = {}
    for N in buckets:
        out[f"m{N}_attn"] = dict(L=N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                 layout=dict(qkv_ld=QKVG_LD, k_col=K_COL, v_col=V_COL, o_ld=X_LD),
                                 role="self attention (keys < n)")
        out[f"m{N}_xattn"] = dict(L=N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0, lk=L_TXT,
                                  layout=dict(qkv_ld=TQ_LD, q_ld=TQ_LD, k_ld=TKV_LD, v_ld=TKV_LD, k_col=0,
                                              v_col=TKV_V_COL, o_ld=X_LD),
                                  role="text cross attention (the 1024 context rows)")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    """dit_ew specs at EL = 2048, EW_ROPE=ltx (EW_ENV), from the builders above."""
    out = {f"m{L_TXT}_mod": ew_mod(L_TXT),
           f"m{L_TXT}_tkn": ew_qknorm(L_TXT, TKV_LD, 0, L_TXT * TKV_LD)}
    for N in buckets:
        out[f"m{N}_norm"] = ew_norm(N, X_LD, X_LD)
        out[f"m{N}_qn"] = ew_qknorm(N, QKVG_LD, 0, N * QKVG_LD)
        out[f"m{N}_kn"] = ew_qknorm(N, QKVG_LD, K_COL, N * QKVG_LD)
        out[f"m{N}_rq"] = ew_rope(N, 0)
        out[f"m{N}_rk"] = ew_rope(N, K_COL)
        out[f"m{N}_hg"] = ew_hgate(N, QKVG_LD, G_COL)
        out[f"m{N}_gadd"] = ew_gadd(N)
        out[f"m{N}_gaddf"] = ew_gadd(N, "gaddf")
        out[f"m{N}_tqn"] = ew_qknorm(N, TQ_LD, 0, N * TQ_LD)
        out[f"m{N}_hgx"] = ew_hgate(N, TQ_LD, TQ_G_COL)
        out[f"m{N}_gelu"] = ew_gelu(N)
        out[f"m{N}_fin"] = ew_norm(N, X_LD, ZF_LD, "fin")
        out[f"m{N}_euler"] = ew_euler(N)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role)."""
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the self attention's valid length (the cross attention's keys
    are fixed, no ew stream takes a head)."""
    return fx.head_slots(sets, fa=lambda s: "lk" not in s)


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what a video in a bucket can need. vl: its tokens n, a bucket taking the videos above
    the bucket below it (the smallest every video below it)."""
    return {"vl": fx.below_ranges(buckets)}


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 6144]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")
        print(fx.streams_line(bucket_streams([N])))
    print("sigmas:", ltx25_sigmas().tolist())
    print("model timesteps:", model_time().tolist())
    print("dt:", step_dt().tolist())
    print(f"MOD {MOD_STEP} bytes a step ({STEPS * MOD_STEP / 2 ** 20:.1f} MiB in all), DT slot {DT_SLOT} bytes, "
          f"PARAMS {param_table()[1]} bytes")
    for v in ((49, 288, 512), (49, 512, 768), (121, 512, 768)):
        print(f"{v[0]} frames of {v[2]} x {v[1]}: grid {latent_grid(*v)}, {video_tokens(*v)} tokens")

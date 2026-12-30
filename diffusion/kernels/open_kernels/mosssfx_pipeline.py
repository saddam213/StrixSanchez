r"""mosssfx_pipeline: MOSS-SoundEffect v2 (OpenMOSS-Team/MOSS-SoundEffect-v2.0; the upstream moss_soundeffect_v2 package's
WanAudioModel, diffsynth/models/wan_audio_dit.py and wan_video_dit.py, and its pipeline are the reference) text to sound
effects on the NPU -- the schedule of its one bucket (the request's cross keys and values once, then the denoising
steps), the weight packing, the parameter buffers and the stream specs, on the kernel sets klein_pipeline.py runs on
(dit_gemm, dit_fa, dit_ew built EW_EL=768 EW_ROPE=wan: the EW_ROPE=ltx build's ops at a row of two elements of 768).
The text encoder (Qwen3-1.7B, its final norm) and the model's text_embedding run on the CPU (mosssfx_text.hpp), and so
does the DAC decoder (mosssfx_dac.hpp): this module plans the DiT only. Read ltx25_pipeline first: the ops are its.

The transformer (Wan 2.1's 1.3B DiT over audio latents, patch 1): hidden 1536 = 12 heads of 128, 30 blocks, FFN 8960,
every Linear with a bias, LayerNorm eps 1e-6:
    n = LN(x) (1 + scale_msa) + shift_msa                                   no affine
    q, k, v = n W_q + b_q, n W_k + b_k, n W_v + b_v
    q = RMS(q) w_q, k = RMS(k) w_k                                          across heads: one RMS over the 1536 row
    q, k <- RoPE (interleaved pairs, theta 1e4, at the frame's index);   x += gate_msa (attn(q, k, v) W_o + b_o)
    n = LN(x) w_3 + b_3                                                     norm3, affine
    q = RMS(n W_q' + b_q') w_q';  k, v of the context C (k = RMS(C W_k' + b_k') w_k', v = C W_v' + b_v')
    x += attn(q, k, v) W_o' + b_o'                                         no gate, no RoPE, no mask
    n = LN(x) (1 + scale_mlp) + shift_mlp;  x += gate_mlp (gelu_tanh(n W_1 + b_1) W_2 + b_2)
Every token shares the timestep t = 1000 sigma: temb = time_embedding(sinusoid(t)) [1536], e = time_projection(temb)
[6 x 1536]; block j's six vectors are its modulation table + e (shift_msa, scale_msa, gate_msa, shift_mlp,
scale_mlp, gate_mlp); the head's (shift, scale) its table + temb. Ends: x = lat W_in + b_in (patch_embedding, a k = 1
conv); v = (LN(x) (1 + scale) + shift) W_out + b_out, the velocity.

On the NPU (dit_ew EW_EL=768: a 1536 row is two elements, as LTX-2.5's 4096 row is two of 2048). The biases: q / k's
in their norm op (rms2 with a bias), v's folded into o's (exact: an attention row's weights sum to 1, b_o' = b_o + W_o
b_v), b_o in gadd, b_1 through a ones column (N1's column 1536, ffin's K 2048: the GELU takes no bias), b_2 in gadd,
b_in and b_out through LAT's and ZF's ones columns. norm3's affine is a norm run of its own (static, in PARAMS) and the
cross residual a gadd with a gate of ones (PARAMS). Per request, once (phase "text"): every block's cross [k' | v']
(gemm over the context's 512 rows) and the norm of k'. Per block, in dispatch order:
    norm1 (ln2: X -> N1); q|k|v (gemm, N 5120 = q | k | v | zeros); q norm, k norm (rms2 with b and w, in place);
    RoPE q, RoPE k (rope_tab from ROPE, in place); attention (dit_fa, keys < 1500); o (gemm -> Y); gadd (X += gate_msa
    (Y + b_o')); norm3 (ln2 with w_3, b_3 -> N1); q' (gemm, N 2048); q' norm (rms2, in place); cross attention (dit_fa,
    the 512 context rows); o' (gemm -> Y); gadd (X += Y + b_o''); norm2 (ln2 -> N1); ff in (gemm, K 2048: the ones
    column, N 9216 = 8960 + zeros); GELU (dit_ew's tanh form); ff out (gemm -> Y); gadd (X += gate_mlp (Y + b_2))
    and per step: x_emb (LAT -> X) first; after the blocks the head's LayerNorm (ln2: X -> ZF), final (gemm -> V, its
    bias via ZF's ones column), euler LAT += dt_s V.

Rows. The canvas is always the model's 30 s: 1500 latent frames (48 kHz, DAC hop 960), in the one bucket of 1536 rows;
the 36 rows past it are padding the self attention does not read (valid length 1500, built in: no head). The cross
attention's 512 keys are the context's rows, always all of them (the text path zeroes the prompt's padding rows before
text_embedding, as the upstream prompter does). A shorter sound is the canvas's first seconds, cut after the decoder.

LAT rows are [128 values | 1.0 at column 128 | zeros], 512 apart (latent channel c at value c).

RoPE ("split": rotate-half inside a head, pair d = dims (d, d + 64)): the model turns interleaved pairs (2 i, 2 i + 1) by
p f_i, f_i = 1e4^(-2 i / 128) (precompute_freqs_cis_1d, its three chunks concatenated back: every pair turns, at the
frame index p); q's and k's output columns (and the norms' weights and biases) are permuted per head at packing time,
dim 2 i -> i, 2 i + 1 -> 64 + i, which leaves q k^T and the row RMS as they are. The table ROPE [1536, 1536] bf16: row p,
element e = [cos 384 | sin 384] of the pairs of heads 6 e .. 6 e + 5 (pair 64 h + d turns dims d, d + 64 of head h by p
f_d), each cos / sin in float64, rounded to float32, then to bf16; rows past 1500 zero. It never changes: the engine's
packer writes it (rope.bin, schedule init).

Sigmas: the pipeline's shifted schedule, sigma_i = s r / (1 + (s - 1) r), r = 1 - i / steps (float32, s = 5), the last
0; the model's timestep 1000 sigma; dt = sigma_next - sigma (x += dt v). Guidance: v = v_neg + g (v_pos - v_neg) on the
host, the negative prompt's context (the empty prompt: zero rows through text_embedding) as the second condition.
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

FAMILY = "MOSS-SoundEffect-v2-NPU2"
DEFAULT_BUCKETS = (1536,)                    # the 30 s canvas: 1500 frames

# ---------------------------------------------------------------------------- shape

H = 1536                                     # hidden: two dit_ew elements
EL = 768                                     # dit_ew's row element
HEADS, HD = 12, 128
EL_HEADS = EL // HD                          # 6 heads per dit_ew element
X_LD = 2048                                  # X, N1, O, Y, TQ rows (dit_gemm's N % 1024: zeros past 1536)
ONE_COL = H                                  # N1's and ZF's ones column (ffin's and final's bias row)
K_COL, V_COL = H, 2 * H                      # the fused row [q | k | v | zeros]
QKV_LD = 3 * H + 512                         # 5120
TKV_LD, TKV_V_COL = 2 * H, H                 # the context's [k | v] (3072)
MLP = 8960
MLP_LD = 9216                                # 12 elements; zero columns past 8960 (gelu(0) = 0, ffout's rows zero)
N_LAYERS = 30
L_TXT = 512                                  # context rows: the text path's, always 512
CTX_DIM = 2048                               # Qwen3-1.7B's hidden (the text path's), before text_embedding
FRAMES = 1500                                # the canvas: 30 s x 48000 / 960
LAT_CH, LAT_LD, LAT_ONE = 128, 512, 128      # a token's values, the row, the ones column
V_LD = 1024                                  # final's N: 128 real columns
ZF_LD = X_LD                                 # the head's norm rows: proj_out's bias at the ones column
EULER_ROWS = EL // 128                       # tokens per euler element (6)
STEPS = 8                                    # the schedules' step count (the engine sizes MOD / DT for a request's)
DEFAULT_STEPS = 50                           # the engine's default (the pipeline's 100: see the README)
SHIFT = 5.0
GUIDANCE = 4.0
TRAIN_STEPS = 1000
FREQ_DIM = 256
NORM_EPS = 1e-6
SAMPLE_RATE = 48000
HOP = 960
MAX_SECONDS = 30
ROPE_THETA = 10000.0

EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "wan"}
FA_HD = HD
HEAD_VALUES = {}

# ---------------------------------------------------------------------------- dit_ew (EW_ROPE=wan), in one place
#   norm    ln2    Y, Z = bf16(LN([A, B])) S + H                [slack | S (2) | H (2) | slack]   the block norms
#   qknorm  rms2   Y, Z = bf16(RMS([A, B] + b)) w               [slack | w (2) | b (2) | slack]   q / k norms
#   gadd           Y = A + g (B + b)                            [g (2) | b (2)], split           residuals
#   rope_tab       y_d = x_d c - x_(d+64) s, y_(d+64) = x_(d+64) c + x_d s   B = the table          no run
#   gelu           Y = gelu_tanh(A) in place                                                      no run
#   euler          Y = A + dt B                                 [slack | dt (fp32) | slack]
EW_RUNS = {
    "norm": {"n_par": 4, "idx": {"scale": 0, "shift": 2}},
    "qknorm": {"n_par": 4, "idx": {"scale": 0, "bias": 2}},
    "gadd": {"n_par": 2, "idx": {"gate": 0, "bias": 1}, "p_split": 1},
}
PAGE = 4096


def run_elems(kind: str) -> int:
    r = EW_RUNS[kind]
    return 2 * r["n_par"] if r.get("p_split") else r["n_par"] + 2


def run_bytes(kind: str) -> int:
    """A run's bytes, whole pages (a view's offset)."""
    nb = run_elems(kind) * EL * 2
    return nb + (-nb) % PAGE


bf = fx.bf


def _vec2(v) -> np.ndarray:
    return np.asarray(v, np.float32).reshape(2, EL).astype(bfloat16)


def run_norm(scale, shift) -> np.ndarray:
    out = np.zeros((6, EL), bfloat16)
    out[1:3], out[3:5] = _vec2(scale), _vec2(shift)
    return out


def run_qknorm(w, bias) -> np.ndarray:
    out = np.zeros((6, EL), bfloat16)
    out[1:3], out[3:5] = _vec2(w), _vec2(bias)
    return out


def run_gadd(gate, bias) -> np.ndarray:
    return np.concatenate([_vec2(gate), _vec2(bias)])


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


def ew_norm(T: int, ld_a: int, ld_y: int) -> dict:
    """ln2 of a 1536 row read as its two elements, A rows ld_a apart into Y rows ld_y apart."""
    return {"op": "res_ln_mod", "norm": "ln2", "a": _view(T, ld_a), "b": _view(T, ld_a, EL),
            "y": _view(T, ld_y), "z": _view(T, ld_y, EL), **_run_fields("norm"),
            "sizes": _sizes(T * ld_a, T * ld_a, run_elems("norm") * EL, T * ld_y, T * ld_y)}


def ew_qknorm(T: int, ld: int, off: int, size: int) -> dict:
    """rms2 with a bias, in place on the 1536 columns at `off` of rows ld apart."""
    return {"op": "res_ln_mod", "norm": "rms2", "a": _view(T, ld, off), "b": _view(T, ld, off + EL),
            "y": _view(T, ld, off), "z": _view(T, ld, off + EL), **_run_fields("qknorm"),
            "sizes": _sizes(size, size, run_elems("qknorm") * EL, size, size)}


def ew_gadd(T: int) -> dict:
    """X += g (Y + b), E = 2 views of X and Y (rows X_LD apart), in place."""
    return {"op": "gadd", "a": _view(T, X_LD, 0, 2), "b": _view(T, X_LD, 0, 2), "y": _view(T, X_LD, 0, 2),
            **_run_fields("gadd"), "sizes": _sizes(T * X_LD, T * X_LD, run_elems("gadd") * EL, T * X_LD, EL)}


def ew_rope(T: int, off: int) -> dict:
    """rope_tab in place on q or k (the fused row's 1536 columns at `off`, E = 2), B the table ROPE (rows of 1536)."""
    size = T * QKV_LD
    return {"op": "rope_tab", "a": _view(T, QKV_LD, off, 2), "b": _view(T, H, 0, 2), "y": _view(T, QKV_LD, off, 2),
            "sizes": _sizes(size, T * H, EL, size, EL)}


def ew_gelu(T: int) -> dict:
    """GELU in place on FF's rows (E = 12)."""
    return {"op": "gelu", "a": _view(T, MLP_LD, 0, MLP_LD // EL), "y": _view(T, MLP_LD, 0, MLP_LD // EL),
            "sizes": _sizes(T * MLP_LD, EL, EL, T * MLP_LD, EL)}


def ew_euler(N: int) -> dict:
    return fx.euler_stream(N, EL, LAT_LD, V_LD)


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)

# ---------------------------------------------------------------------------- sigmas and modulation


def sfx_sigmas(steps: int = DEFAULT_STEPS, shift: float = SHIFT) -> np.ndarray:
    """The schedule (float32, steps + 1 values, the last 0): s r / (1 + (s - 1) r), r = 1 - i / steps (dit_runtime's
    DitSchedule::Shifted, the upstream FlowMatchScheduler's for denoising strength 1, in float32)."""
    i = np.arange(steps + 1, dtype=np.float32)
    r = np.float32(1) - i / np.float32(steps)
    s = np.float32(shift)
    return (s * r / (np.float32(1) + (s - np.float32(1)) * r)).astype(np.float32)


def timestep_features(ts) -> np.ndarray:
    """sinusoidal_embedding_1d(256, t): [cos | sin] of t 1e4^(-i / 128), in float64 (the model's), to float32."""
    half = FREQ_DIM // 2
    f = np.power(10000.0, -np.arange(half, dtype=np.float64) / half)
    ang = np.asarray(ts, np.float64)[:, None] * f[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)


def _linear(x, get, p: str) -> np.ndarray:
    """A Linear in float32 (the upstream pipeline runs the time path in float32), float64 sums."""
    y = np.asarray(x, np.float64) @ np.asarray(get(p + "weight"), np.float64).T + np.asarray(get(p + "bias"), np.float64)
    return y.astype(np.float32)


def _silu(x) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def time_vectors(get, ts) -> dict:
    """{"temb": [steps, 1536], "e": [steps, 6 x 1536]} at the model's timesteps (float32)."""
    feat = timestep_features(ts)
    temb = _linear(_silu(_linear(feat, get, "time_embedding.0.")), get, "time_embedding.2.")
    e = _linear(_silu(temb), get, "time_projection.1.")
    return {"temb": temb, "e": e}


MOD_CHUNKS = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")
# MOD, per step: per block four runs on their own pages, then the head's run:
#   n1 [slack | 1 + scale_msa | shift_msa | slack]     g1 [gate_msa | b_o'] (split)
#   n2 [slack | 1 + scale_mlp | shift_mlp | slack]     g3 [gate_mlp | b_2] (split)
#   final [slack | 1 + scale | shift | slack]
MOD_RUNS = (("n1", "norm"), ("g1", "gadd"), ("n2", "norm"), ("g3", "gadd"))
RUN_OFF, _o = {}, 0
for _name, _kind in MOD_RUNS:
    RUN_OFF[_name] = _o
    _o += run_bytes(_kind)
BLOCK_SLOT = _o
RUN_KIND = dict(MOD_RUNS)
FIN_OFF = N_LAYERS * BLOCK_SLOT
MOD_STEP = FIN_OFF + run_bytes("norm")
DT_SLOT = kp.DT_SLOT * EL * 2
DT_SLOT += (-DT_SLOT) % PAGE
del _o, _name, _kind


def mod_offset(s: int, j: int, run: str) -> int:
    return s * MOD_STEP + j * BLOCK_SLOT + RUN_OFF[run]


def fin_offset(s: int) -> int:
    return s * MOD_STEP + FIN_OFF


def folded_o_bias(get, p: str, attn: str) -> np.ndarray:
    """b_o + W_o b_v (float32 from float64): v's bias through the attention (rows of weights summing to 1) and o."""
    wo = np.asarray(get(p + f"{attn}.o.weight"), np.float64)
    return (np.asarray(get(p + f"{attn}.o.bias"), np.float64) + wo @ np.asarray(get(p + f"{attn}.v.bias"), np.float64)
            ).astype(np.float32)


def sfx_mod_params(get, sig: np.ndarray) -> np.ndarray:
    """MOD (bf16 [steps * MOD_STEP / 2]) for the steps of sig (sfx_sigmas)."""
    steps = len(sig) - 1
    ts = (np.asarray(sig[:steps], np.float32) * np.float32(TRAIN_STEPS)).astype(np.float32)
    tv = time_vectors(get, ts)
    out = np.zeros(steps * MOD_STEP // 2, bfloat16)
    one = np.float32(1)

    def put(off, run):
        out[off // 2:off // 2 + run.size] = run.ravel()
    for j in range(N_LAYERS):
        p = f"blocks.{j}."
        tab = np.asarray(get(p + "modulation"), np.float32).reshape(6, H)
        b_o = folded_o_bias(get, p, "self_attn")
        b_2 = np.asarray(get(p + "ffn.2.bias"), np.float32)
        for s in range(steps):
            m = (tab + tv["e"][s].reshape(6, H)).astype(np.float32)
            put(mod_offset(s, j, "n1"), run_norm(one + m[1], m[0]))
            put(mod_offset(s, j, "g1"), run_gadd(m[2], b_o))
            put(mod_offset(s, j, "n2"), run_norm(one + m[4], m[3]))
            put(mod_offset(s, j, "g3"), run_gadd(m[5], b_2))
    head = np.asarray(get("head.modulation"), np.float32).reshape(2, H)
    for s in range(steps):
        shift, scale = head[0] + tv["temb"][s], head[1] + tv["temb"][s]
        put(fin_offset(s), run_norm(one + scale, shift))
    return out


def dt_params(sig: np.ndarray) -> np.ndarray:
    return kp.dt_params(sig, len(sig) - 1, el=EL, slot=DT_SLOT // 2)


# ---------------------------------------------------------------------------- weights

_grid = fx.grid


def head_perm() -> np.ndarray:
    """New column c of a head <- the model's dim: c = i <- 2 i, c = 64 + i <- 2 i + 1 (interleaved pairs to halves)."""
    p = np.zeros(HD, np.int64)
    p[:HD // 2] = np.arange(0, HD, 2)
    p[HD // 2:] = np.arange(1, HD, 2)
    return p


def qk_perm() -> np.ndarray:
    """The permutation of a q or k row of 12 heads (head_perm per head)."""
    hp = head_perm()
    return np.concatenate([h * HD + hp for h in range(HEADS)])


def _x_emb(g) -> np.ndarray:
    """patch_embedding (Conv1d 128 -> 1536, k = 1) over a LAT row, its bias at the ones column."""
    w = np.asarray(g("patch_embedding.weight"), np.float32).reshape(H, LAT_CH)
    out = _grid(w.T, LAT_LD, X_LD)
    out[LAT_ONE, :H] = g("patch_embedding.bias")
    return out


def _final(g) -> np.ndarray:
    """head.head (1536 -> 128) over a ZF row, its bias at the ones column."""
    out = _grid(np.asarray(g("head.head.weight"), np.float32).T, ZF_LD, V_LD)
    out[ONE_COL, :LAT_CH] = g("head.head.bias")
    return out


def _qkv(g, p: str) -> np.ndarray:
    """self_attn's [q | k | v | zeros] without biases, q's and k's columns permuted per head."""
    perm = qk_perm()
    out = np.zeros((H, QKV_LD), np.float32)
    out[:, 0:H] = np.asarray(g(p + "self_attn.q.weight"), np.float32)[perm].T
    out[:, K_COL:K_COL + H] = np.asarray(g(p + "self_attn.k.weight"), np.float32)[perm].T
    out[:, V_COL:V_COL + H] = np.asarray(g(p + "self_attn.v.weight"), np.float32).T
    return out


def _wide(w) -> np.ndarray:
    """A [1536 out, K in] weight as [K, 2048] (zero columns past 1536)."""
    w = np.asarray(w, np.float32)
    return _grid(w.T, w.shape[1], X_LD)


def _tkv(g, p: str) -> np.ndarray:
    return np.concatenate([np.asarray(g(p + "cross_attn.k.weight"), np.float32).T,
                           np.asarray(g(p + "cross_attn.v.weight"), np.float32).T], 1)


def _ffin(g, p: str) -> np.ndarray:
    """ffn.0 (1536 -> 8960) over an N1 row, its bias at the ones column: [2048, 9216]."""
    out = np.zeros((X_LD, MLP_LD), np.float32)
    out[:H, :MLP] = np.asarray(g(p + "ffn.0.weight"), np.float32).T
    out[ONE_COL, :MLP] = g(p + "ffn.0.bias")
    return out


def _ffout(g, p: str) -> np.ndarray:
    out = np.zeros((MLP_LD, X_LD), np.float32)
    out[:MLP, :H] = np.asarray(g(p + "ffn.2.weight"), np.float32).T
    return out


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the DiT under its own names (dit/ stripped)."""
    specs = {"x_emb": (LAT_LD, X_LD, _x_emb), "final": (ZF_LD, V_LD, _final)}
    for j in range(N_LAYERS):
        p = f"blocks.{j}."
        specs |= {
            f"l{j}.qkv": (H, QKV_LD, lambda g, p=p: _qkv(g, p)),
            f"l{j}.o": (H, X_LD, lambda g, p=p: _wide(g(p + "self_attn.o.weight"))),
            f"l{j}.qc": (H, X_LD, lambda g, p=p: _wide(g(p + "cross_attn.q.weight"))),
            f"l{j}.kvc": (H, TKV_LD, lambda g, p=p: _tkv(g, p)),
            f"l{j}.oc": (H, X_LD, lambda g, p=p: _wide(g(p + "cross_attn.o.weight"))),
            f"l{j}.ffin": (X_LD, MLP_LD, lambda g, p=p: _ffin(g, p)),
            f"l{j}.ffout": (MLP_LD, X_LD, lambda g, p=p: _ffout(g, p)),
        }
    return specs


# what the host computes the modulation from (transformer_host.bin, fp32)
def host_weight_names() -> list[tuple[str, list[int]]]:
    out = [("time_embedding.0.weight", [H, FREQ_DIM]), ("time_embedding.0.bias", [H]),
           ("time_embedding.2.weight", [H, H]), ("time_embedding.2.bias", [H]),
           ("time_projection.1.weight", [6 * H, H]), ("time_projection.1.bias", [6 * H]),
           ("head.modulation", [1, 2, H])]
    for j in range(N_LAYERS):
        p = f"blocks.{j}."
        out += [(p + "modulation", [1, 6, H]), (p + "self_attn.o_bias_folded", [H]), (p + "ffn.2.bias", [H])]
    return out


# ---------------------------------------------------------------------------- parameters

def param_slots() -> list[tuple[str, int]]:
    """The static runs, per block: the q / k norms of both attentions, norm3's affine, the cross residual's gadd."""
    slots = []
    for j in range(N_LAYERS):
        slots += [(f"qn{j}", run_elems("qknorm")), (f"kn{j}", run_elems("qknorm")), (f"tqn{j}", run_elems("qknorm")),
                  (f"tkn{j}", run_elems("qknorm")), (f"n3_{j}", run_elems("norm")), (f"gc{j}", run_elems("gadd"))]
    return slots


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    table, off = {}, 0
    for name, n in param_slots():
        nb = n * EL * 2
        table[name] = (off, nb)
        off += nb + (-nb) % PAGE
    return table, off


def fill_params(get) -> np.ndarray:
    """PARAMS (bf16): every block's q / k norm runs (the projection's bias, the norm's weight; self attention's
    permuted per head), norm3's (w_3, b_3) and the cross residual's (ones, b_o + W_o b_v)."""
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    perm = qk_perm()

    def put(name, run):
        off, nb = table[name]
        assert run.size * 2 == nb, (name, run.shape, nb)
        out[off // 2:off // 2 + run.size] = run.ravel()
    for j in range(N_LAYERS):
        p = f"blocks.{j}."
        a = p + "self_attn."
        put(f"qn{j}", run_qknorm(np.asarray(get(a + "norm_q.weight"))[perm], np.asarray(get(a + "q.bias"))[perm]))
        put(f"kn{j}", run_qknorm(np.asarray(get(a + "norm_k.weight"))[perm], np.asarray(get(a + "k.bias"))[perm]))
        c = p + "cross_attn."
        put(f"tqn{j}", run_qknorm(get(c + "norm_q.weight"), get(c + "q.bias")))
        put(f"tkn{j}", run_qknorm(get(c + "norm_k.weight"), get(c + "k.bias")))
        put(f"n3_{j}", run_norm(get(p + "norm3.weight"), get(p + "norm3.bias")))
        put(f"gc{j}", run_gadd(np.ones(H, np.float32), folded_o_bias(get, p, "cross_attn")))
    return out


# ---------------------------------------------------------------------------- the RoPE table (static)

def rope_freqs() -> np.ndarray:
    """f_d, d < 64 (float64): 1 / 1e4^(2 d / 128) (precompute_freqs_cis in float64)."""
    return 1.0 / (ROPE_THETA ** (np.arange(0, HD, 2)[:HD // 2].astype(np.float64) / HD))


def rope_table(rows: int = DEFAULT_BUCKETS[0]) -> np.ndarray:
    """ROPE (bf16 [rows, 1536]): row p < 1500, element e = [cos | sin] of the 384 pairs of heads 6 e .. 6 e + 5 (pair 64 h'
    + d of the element turns head 6 e + h''s dims d, d + 64 by p f_d); rows from 1500 zero."""
    ang = np.arange(FRAMES, dtype=np.float64)[:, None] * rope_freqs()[None, :]               # [1500, 64]
    c = np.cos(ang).astype(np.float32).astype(bfloat16)
    s = np.sin(ang).astype(np.float32).astype(bfloat16)
    el = np.concatenate([np.tile(c, (1, EL_HEADS)), np.tile(s, (1, EL_HEADS))], 1)           # [1500, 768]
    out = np.zeros((rows, H), bfloat16)
    out[:FRAMES] = np.concatenate([el, el], 1)
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1536) -> fx.ZPlan:
    """The bucket: the request's cross keys and values, then `steps` steps over its 1536 rows."""
    N = tokens
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "CE": L_TXT * H, "X": N * X_LD, "N1": N * X_LD, "QKV": N * QKV_LD, "O": N * X_LD, "Y": N * X_LD,
        "TQ": N * X_LD, "FF": N * MLP_LD, "ROPE": N * H, "ZF": N * ZF_LD, "V": Tp * V_LD,
        "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    for j in range(N_LAYERS):
        B[f"TKV{j}"] = L_TXT * TKV_LD * 2
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl, blocks=True)
    whole, par, op, gemm, ew = rec.whole, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, j, run):
        return ("buf", "MOD", mod_offset(s, j, run), run_elems(RUN_KIND[run]) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    def p(name):
        off, nb = pl.params[name]
        return ("buf", "PARAMS", off, nb)

    # -- once per request: every block's cross keys and values of the context, the norm of the keys
    rec.phase = "text"
    rec.block = -1
    for j in range(N_LAYERS):
        tkv = whole(f"TKV{j}")
        gemm(f"m{L_TXT}_tkv", whole("CE"), f"l{j}.kvc", tkv, f"l{j} cross k|v")
        ew(f"m{L_TXT}_tkn", tkv, tkv, p(f"tkn{j}"), tkv, tkv, f"l{j} cross k norm (+ b_k, w_k)")

    X, N1, QKV, O, Y, TQ, FF, ROPE, ZF = (whole(n) for n in ("X", "N1", "QKV", "O", "Y", "TQ", "FF", "ROPE", "ZF"))
    meta_blocks = []
    first = len(ops)
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        rec.block = -1
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", X, "patch_embedding")
        for j in range(N_LAYERS):
            rec.block = j
            b0 = len(ops)
            ew(f"m{N}_norm", X, X, mod(s, j, "n1"), N1, N1, f"l{j} norm1 (1 + scale_msa, shift_msa)")
            gemm(f"m{N}_qkv", N1, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            ew(f"m{N}_qn", QKV, QKV, p(f"qn{j}"), QKV, QKV, f"l{j} q norm (+ b_q, w_q)")
            ew(f"m{N}_kn", QKV, QKV, p(f"kn{j}"), QKV, QKV, f"l{j} k norm (+ b_k, w_k)")
            ew(f"m{N}_rq", QKV, ROPE, None, QKV, None, f"l{j} q RoPE")
            ew(f"m{N}_rk", QKV, ROPE, None, QKV, None, f"l{j} k RoPE")
            op("fa", f"m{N}_attn", [QKV] * 3 + [O], f"l{j} attention")
            gemm(f"m{N}_o", O, f"l{j}.o", Y, f"l{j} self_attn o")
            ew(f"m{N}_gadd", X, Y, mod(s, j, "g1"), X, None, f"l{j} residual (gate_msa, + b_o')")
            ew(f"m{N}_norm", X, X, p(f"n3_{j}"), N1, N1, f"l{j} norm3 (w_3, b_3)")
            gemm(f"m{N}_qc", N1, f"l{j}.qc", TQ, f"l{j} cross q")
            ew(f"m{N}_tqn", TQ, TQ, p(f"tqn{j}"), TQ, TQ, f"l{j} cross q norm (+ b_q, w_q)")
            op("fa", f"m{N}_xattn", [TQ, whole(f"TKV{j}"), whole(f"TKV{j}"), O], f"l{j} cross attention")
            gemm(f"m{N}_o", O, f"l{j}.oc", Y, f"l{j} cross_attn o")
            ew(f"m{N}_gadd", X, Y, p(f"gc{j}"), X, None, f"l{j} residual (cross, + b_o'')")
            ew(f"m{N}_norm", X, X, mod(s, j, "n2"), N1, N1, f"l{j} norm2 (1 + scale_mlp, shift_mlp)")
            gemm(f"m{N}_ffin", N1, f"l{j}.ffin", FF, f"l{j} ffn.0 (+ b_1: the ones column)")
            ew(f"m{N}_gelu", FF, None, None, FF, None, f"l{j} GELU")
            gemm(f"m{N}_ffout", FF, f"l{j}.ffout", Y, f"l{j} ffn.2")
            ew(f"m{N}_gadd", X, Y, mod(s, j, "g3"), X, None, f"l{j} residual (gate_mlp, + b_2)")
            if s == 0:
                meta_blocks.append((b0, len(ops) - 1))
        rec.block = -1
        ew(f"m{N}_fin", X, X, ("buf", "MOD", fin_offset(s), run_elems("norm") * EL * 2), ZF, ZF,
           "head norm (1 + scale, shift)")
        gemm(f"m{N}_final", ZF, "final", whole("V"), "head")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    pl.meta["blocks"] = meta_blocks
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    buffers = dict(pl.buffers)
    N = pl.tokens
    Tp = EULER_ROWS * euler_elems(N)
    ops = fx.schedule_ops(pl)
    return {
        "model": "mosssfx", "kind": "audio", "tokens": N, "steps": pl.steps, "text_tokens": L_TXT,
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        # PARAMS (the norms' and residuals' static runs), MOD and DT of the schedules' step count (the engine writes
        # a request's), ROPE (the static table): files of the engine's packing
        "init": fx.step_init(pl) | {"ROPE": "rope.bin"},
        "ones": [["LAT", LAT_ONE, LAT_LD, Tp], ["N1", ONE_COL, X_LD, N], ["ZF", ONE_COL, ZF_LD, N]],
        "inputs": {
            # CE: the CPU text path's context (Qwen3's hidden states, zero past the prompt, through text_embedding)
            # [512, 1536], every row of it read
            "context": "CE", "context_rows": L_TXT, "context_dim": H, "context_ld": H,
            "latents": "LAT", "latent_values": LAT_CH, "latent_row_elems": LAT_LD,
            "audio": {"frames": FRAMES, "channels": LAT_CH, "sample_rate": SAMPLE_RATE, "hop": HOP},
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {f"m{L_TXT}_tkv": dict(M=L_TXT, K=H, N=TKV_LD, role="block cross k|v over the context's 512 rows")}
    for N in buckets:
        out[f"m{N}_qkv"] = dict(M=N, K=H, N=QKV_LD, layout={"lda": X_LD, "a_size": N * X_LD},
                                role=f"block q|k|v (N 4608 -> 5120), {N} rows")
        out[f"m{N}_o"] = dict(M=N, K=H, N=X_LD, layout={"lda": X_LD, "a_size": N * X_LD},
                              role=f"block self / cross o (N 1536 -> 2048), {N} rows")
        out[f"m{N}_qc"] = dict(M=N, K=H, N=X_LD, layout={"lda": X_LD, "a_size": N * X_LD},
                               role=f"block cross q (N 1536 -> 2048), {N} rows")
        out[f"m{N}_ffin"] = dict(M=N, K=X_LD, N=MLP_LD, role=f"block ffn.0 (K 2048: the ones column; no epilogue), {N} rows")
        out[f"m{N}_ffout"] = dict(M=N, K=MLP_LD, N=X_LD, role=f"block ffn.2, {N} rows")
        out[f"m{N}_x_emb"] = dict(M=N, K=LAT_LD, N=X_LD, role="patch_embedding (K 128 -> 512, bias row 128)")
        out[f"m{N}_final"] = dict(M=N, K=ZF_LD, N=V_LD, role="head (N 128 -> 1024, bias row 1536)")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """The self attention (keys < 1500, built in) and the cross attention (the 512 context rows), head dim 128."""
    out = {}
    for N in buckets:
        out[f"m{N}_attn"] = dict(L=N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=FRAMES,
                                 layout=dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=X_LD),
                                 role="self attention (keys < 1500)")
        out[f"m{N}_xattn"] = dict(L=N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0, lk=L_TXT,
                                  layout=dict(qkv_ld=X_LD, q_ld=X_LD, k_ld=TKV_LD, v_ld=TKV_LD, k_col=0,
                                              v_col=TKV_V_COL, o_ld=X_LD),
                                  role="text cross attention (the 512 context rows)")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    out = {f"m{L_TXT}_tkn": ew_qknorm(L_TXT, TKV_LD, 0, L_TXT * TKV_LD)}
    for N in buckets:
        out[f"m{N}_norm"] = ew_norm(N, X_LD, X_LD)
        out[f"m{N}_qn"] = ew_qknorm(N, QKV_LD, 0, N * QKV_LD)
        out[f"m{N}_kn"] = ew_qknorm(N, QKV_LD, K_COL, N * QKV_LD)
        out[f"m{N}_rq"] = ew_rope(N, 0)
        out[f"m{N}_rk"] = ew_rope(N, K_COL)
        out[f"m{N}_gadd"] = ew_gadd(N)
        out[f"m{N}_tqn"] = ew_qknorm(N, X_LD, 0, N * X_LD)
        out[f"m{N}_gelu"] = ew_gelu(N)
        out[f"m{N}_fin"] = ew_norm(N, X_LD, ZF_LD)
        out[f"m{N}_euler"] = ew_euler(N)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """No runtime parameters: the self attention's valid length is built in (the canvas is fixed)."""
    return {}


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    return {}


if __name__ == "__main__":
    pl = plan()
    print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")
    print(fx.streams_line(bucket_streams(list(DEFAULT_BUCKETS))))
    print("sigmas(8):", sfx_sigmas(8).tolist())
    print(f"MOD {MOD_STEP} bytes a step, DT slot {DT_SLOT} bytes, PARAMS {param_table()[1]} bytes")

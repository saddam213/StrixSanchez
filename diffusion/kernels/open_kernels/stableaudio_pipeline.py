r"""stableaudio_pipeline: Stable Audio 3 (Stability AI's stable-audio-3-small-music / -small-sfx, stable-audio-tools'
DiffusionTransformer with ContinuousTransformer; audio.cpp's GGUF files are the weights) on the NPU -- the schedule of a
token bucket (the cross attention's keys and values once per request, then the denoising steps), the weight packing, the
parameter buffers and the stream specs, on the kernel sets acestep_pipeline.py runs on (dit_gemm, dit_fa, dit_ew). The
prompt encoder (T5Gemma b-b-ul2's encoder, the learned padding, the seconds embedder and to_cond_embed) and the
autoencoder run on the CPU (sa3_text.hpp, sa3_vae.hpp): this module plans the DiT only. Read acestep_pipeline first.

There is no bundle on disk: the engine packs the weights of this plan from the GGUF at first load (sa3_pack.hpp, the C++
counterpart of dit_weight_specs and fill_params) and caches them beside the file; the schedules and bundle.json come
from the library (export_sa3_bundle.py writes them into the kernel set, pack-kernels.ps1 ships them).

The transformer (stable-audio-tools models/transformer.py, TransformerBlock with global_cond adaLN): hidden 1024, 20
blocks of 16 heads of 64, no biases but the MLP's:
    x += sigmoid(1 - g_a) * to_out(attn(RMSNorm(x) w_a (1 + s_a) + b_a))   q / k RMSNorm per head (eps 1e-6), NeoX
                                                                           RoPE on dims 0..31 of a head (theta 1e4)
    x += to_out_c(cross(RMSNorm(x) w_c))                                   keys / values: to_cond_embed(condition)
    x += to_local_embed(local)                                             per frame (0 on the memory rows)
    x += sigmoid(1 - g_f) * down(silu(gate n) * up n),  n = RMSNorm(x) w_f (1 + s_f) + b_f   (MLP 4096, with biases)
(block RMSNorm eps 1e-5.) The six modulation vectors of a block are its to_scale_shift_gate plus
global_cond_embedder(to_global_embed(seconds) + to_timestep_embed(expo_fourier(t))). x = project_in(x0 + preprocess(x0))
with 64 memory tokens prepended (at positions 0..63); after the blocks the memory rows are dropped, and v =
project_out(x) + postprocess(project_out(x)) -- no final norm.

Rows (M = a multiple of 512): [frames 0..T) [padding T..M-64) [memory tokens M-64..M). Self attention keys: valid
length M and dit_fa's key gap [T, M-64) (a DF_GAP set: gap_lo = T is a head). RoPE positions: a frame's row + 64, a
memory row's index. The reference has up to three padding frames past the request's (the latent length aligned to
two latents), whose values it zeroes but whose keys stay in the softmax (V-zeroing); here the song is made at the
request's frames, the padding frames are not made (0.3 to 0.8 % of a step's velocity at 10 s, less for longer songs).

Heads of 64 sit in slots of 128 (dit_fa and dit_ew run heads of 128): q and k slot dims [0, 16) = the model's dims
[0, 16), [64, 80) = [16, 32) (the rotated pairs (i, i + 16) become dit_ew acestep's (i, i + 64)), [16, 48) = [32, 64)
(not rotated: their pairs' frequency is 0); v and the output dims [0, 64) = the model's. The zero half of a slot halves
the RMSNorm's mean of squares (the norm gives sqrt 2 more) and dit_fa scales by 1 / sqrt 128: the k weights are divided
by sqrt 2 (the score then is the model's q k / 8 exactly).

Biases: the MLP's input bias rides on a ones column of Zn (column 1024 of rows 1536 wide); its output bias on a ones
column of the MLP's activations, made by an extra gate | up pair: gate 0 x + 64, up 0 x + 1 / 64, silu(64) / 64 = 1.

Per request, in dispatch order:
    text     per block kv_c of the condition rows C (the CPU's to_cond_embed output) and the norm of its keys
    step s   x_emb: LAT -> X; norm a of block 0; 20 blocks; final -> V; euler (left out: the steps run on the host)
The sampler is stable-audio-tools' ping-pong (x0 = x - sigma v, then x = (1 - sigma') x0 + sigma' noise) on the host;
sigmas: LogSNRShift(rate 0): sigmoid(8.2 t - 2) of linspace(1, 0, steps + 1), the ends kept.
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

# The model this module plans: Small (music and SFX share the network), or Medium where stableaudio_medium_pipeline.py
# runs this file with SA3_VARIANT = "medium"
VARIANT = globals().get("SA3_VARIANT", "small")
MEDIUM = VARIANT == "medium"
FAMILY = "StableAudio-3-Medium-NPU2" if MEDIUM else "StableAudio-3-Small-NPU2"
# rows of a bucket: frames + the 64 memory tokens; up to 120 s (1292 latents); Medium's also to its 380 s (4096
# latents and the memory tokens in 4608 rows)
DEFAULT_BUCKETS = (512, 1024, 1536) + ((2048, 3072, 4608) if MEDIUM else ())
# the longest song: Small's 120 s (its sample_size), Medium's 380 s (16777216 samples: 4096 latents) where its buckets
# reach (the bundle's max_frames; the engine also caps it at the largest bucket)
MAX_FRAMES = 4096 if MEDIUM else 1292

# ---------------------------------------------------------------------------- shape

H = 1536 if MEDIUM else 1024                 # transformer hidden = dit_ew's row element
EL = H
N_LAYERS = 24 if MEDIUM else 20
HEADS = H // 64
HDM, HD = 64, 128                            # the model's head, dit_fa's slot
Q = HEADS * HD                               # a row of q (or k, v) slots: 2048
# Medium's differential attention (both attentions): out = softmax(q k) v - softmax(q' k') v, no lambda
# (stable-audio-tools Attention(differential=True)). Two dit_fa dispatches over the same v write the two outputs side
# by side ([o | o'], O_LD = 2 Q) and to_out runs over both with its weight stacked as [W; -W] (K = 2 Q): the difference
# is taken in the GEMM's fp32 accumulation, so no kernel is added. Self attention rows: [q | k | v | q' | k'].
DIFF = MEDIUM
QKV_LD = (5 if DIFF else 3) * Q
K_COL, V_COL = Q, 2 * Q
QD_COL, KD_COL = 3 * Q, 4 * Q                # q' and k' (Medium)
O_LD = 2 * Q if DIFF else Q                  # the attention outputs [o | o'] (Medium)
QC_LD = 2 * Q if DIFF else Q                 # the cross q [q | q'] (Medium)
KVC_LD = 3 * Q if DIFF else 2 * Q            # a block's cross keys and values [k | v], Medium's [k | k' | v]
KVC_V = 2 * Q if DIFF else Q
QK_ELEMS = 4 if DIFF else 2                  # the qk ops a row: q | k element pairs (and q' | k')
# X and AO rows (the residual stream, the outputs of x_emb, to_out and the MLP): dit_gemm's N % 1024, so Medium's 1536
# in rows of 2048 (zero columns past H)
X_LD = -(-H // 1024) * 1024
MLP = 4 * H
MLP_LD = MLP + 512                           # the MLP with the ones pair (a multiple of 512 so N % 1024)
FF_LD = 2 * MLP_LD                           # ffin's N: gate | up interleaved 64 | 64
ONES_GATE = 64.0                             # the ones pair: silu(64) * (1 / 64) = 1
ZN_LD = H + 512                              # Zn rows: ffin's bias at the ones column H
ZN_ONE = H
MEM = 64                                     # memory tokens, the last rows of a bucket
C_ROWS = 512                                 # condition rows: 256 prompt tokens + 1 seconds token
C_LEN = 257
C_DIM = H                                    # the condition after to_cond_embed (the CPU's)
LAT_LD, LAT_VALUES = 512, 256                # a LAT row: the latent's 256 values, the memory one-hot at 256..319
LAT_MEM = 256
V_LD = 1024                                  # final's N: 256 real columns
STEPS = 8
NORM_EPS = 1e-5
LATENTS_PER_SECOND = 44100 / 4096
SAMPLE_RATE = 44100
ROPE_DIMS, ROPE_THETA = 32, 10000.0          # RotaryEmbedding(max(64 // 2, 32)) of ContinuousTransformer

EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "acestep"}
EULER_ROWS = EL // 128

HEAD_VALUES = {
    "image": "T, the song's latent frames",
    "rows": "M, the bucket's rows (frames, padding and the memory tokens)",
}
SELF_HEADS = {"vl": "rows", "gl": "image"}
GL_BASE = fx.GL_BASE


def frames_of(seconds: float) -> int:
    """The latent frames of a song of `seconds` (stable-audio-tools: ceil(int(seconds * sr) / 4096))."""
    return -(-int(seconds * SAMPLE_RATE) // 4096)


def bucket_frames(M: int) -> int:
    return M - MEM


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)
bf = fx.bf


def sa3_sigmas(steps: int = STEPS, sigma_max: float = 1.0) -> np.ndarray:
    """LogSNRShift(rate 0, anchor -6.2, end 2.0) of torch.linspace(sigma_max, 0, steps + 1) (float32), the first point
    sigma_max and the last 0 (build_schedule)."""
    t = fx.linspace32(sigma_max, 0.0, steps + 1)
    logsnr = (np.float32(2.0) - t * np.float32(2.0 - (-6.2))).astype(np.float32)
    out = (1.0 / (1.0 + np.exp(logsnr.astype(np.float64)))).astype(np.float32)
    out[t <= 0] = 0.0
    out[t >= 1] = 1.0
    out[0] = np.float32(sigma_max)
    return out


silu = fx.silu32


def expo_features(t: np.ndarray, dim: int = 256, fmin: float = 0.5, fmax: float = 10000.0) -> np.ndarray:
    """ExpoFourierFeatures(dim, fmin, fmax) of t [n] (float32): cos | sin of t f 2 pi, f = exp(linspace(0, 1) (ln fmax -
    ln fmin) + ln fmin)."""
    half = dim // 2
    ramp = fx.linspace32(0.0, 1.0, half)
    freqs = np.exp(ramp * np.float32(math.log(fmax) - math.log(fmin)) + np.float32(math.log(fmin))).astype(np.float32)
    args = (np.asarray(t, np.float32)[:, None] * freqs[None, :] * np.float32(2 * math.pi)).astype(np.float32)
    return np.concatenate([np.cos(args), np.sin(args)], 1).astype(np.float32)


def linear(x, w, b=None):
    y = x.astype(np.float32) @ w.astype(np.float32).T
    return y + b if b is not None else y


def seconds_embedding(get, seconds: float, smin=0.0, smax=384.0) -> np.ndarray:
    """NumberConditioner: the normalized seconds through ExpoFourierFeatures(256) and Linear(256, 768): [768]."""
    s = (min(max(seconds, smin), smax) - smin) / (smax - smin)
    f = expo_features(np.array([s], np.float32))
    p = "conditioner.conditioners.seconds_total.embedder.embedding.1."
    return linear(f, get(p + "weight"), get(p + "bias"))[0]


def mod_vectors(get, sig: np.ndarray, seconds_emb: np.ndarray, steps: int | None = None) -> dict:
    """{(block, chunk): float32 [steps, H]}: to_scale_shift_gate + global_cond_embedder(to_global_embed(seconds) +
    to_timestep_embed(expo(t))), in float32 (the reference model's)."""
    steps = len(sig) - 1 if steps is None else steps
    t = np.asarray(sig[:steps], np.float32)
    p = "model.model."
    g = linear(silu(linear(seconds_emb[None], get(p + "to_global_embed.0.weight"))), get(p + "to_global_embed.2.weight"))
    te = linear(silu(linear(expo_features(t), get(p + "to_timestep_embed.0.weight"), get(p + "to_timestep_embed.0.bias"))),
                get(p + "to_timestep_embed.2.weight"), get(p + "to_timestep_embed.2.bias"))
    gl = g + te                                                                    # [steps, H]
    q = p + "transformer.global_cond_embedder."
    gc = linear(silu(linear(gl, get(q + "0.weight"), get(q + "0.bias"))), get(q + "2.weight"), get(q + "2.bias"))
    out = {}
    for j in range(N_LAYERS):
        m = get(f"{p}transformer.layers.{j}.to_scale_shift_gate")[None] + gc       # [steps, 6 H]
        for c, name in enumerate(("scale_a", "shift_a", "gate_a", "scale_f", "shift_f", "gate_f")):
            out[(j, name)] = m[:, c * H:(c + 1) * H]
    return out


# MOD, per step: a run per norm (a slot of six vectors [slack, v1, v2, v3, slack, pad], acestep's layout):
#   a0    (block 0's norm before self attention)        shift_a, m_a = w_a (1 + s_a)                  (ln_mod)
#   r<j>  (self attention residual + cross norm)        sigmoid(1 - g_a), shift 0, w_c                 (res_ln_mod)
#   c<j>  (cross residual + MLP norm)                   shift_f, m_f = w_f (1 + s_f)                  (res_ln_mod, unit gate)
#   f<j>  (MLP residual + the next block's norm)        sigmoid(1 - g_f), shift_a / m_a of block j + 1 (the last
#                                                        block: 0 and 1, its norm output is not read)
MOD_RUNS = ["a0"] + [f"{k}{j}" for j in range(N_LAYERS) for k in "rcf"]
RUN_INDEX = {name: i for i, name in enumerate(MOD_RUNS)}
MOD_SLOT = -(-6 * EL * 2 // 4096) * 4096
MOD_STEP = len(MOD_RUNS) * MOD_SLOT
DT_SLOT = kp.DT_SLOT * EL * 2


def sa3_mod_params(get, sig: np.ndarray, seconds_emb: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MOD for the steps of `sig`: bf16 [steps * MOD_STEP / 2]. The vectors are float32 here, rounded to bf16 once."""
    steps = len(sig) - 1 if steps is None else steps
    v = mod_vectors(get, sig, seconds_emb, steps)
    p = "model.model.transformer.layers."
    out = np.zeros((steps, len(MOD_RUNS), MOD_SLOT // 2), bfloat16)
    zero, one = np.zeros((steps, H), np.float32), np.ones((steps, H), np.float32)

    def m(j, kind):                          # the norm's weight times (1 + scale)
        w = get(f"{p}{j}.{'pre_norm' if kind == 'a' else 'ff_norm'}.gamma")
        return w[None, :] * (1.0 + v[(j, f"scale_{kind}")])

    def gate(j, kind):
        return 1.0 / (1.0 + np.exp(-(1.0 - v[(j, f"gate_{kind}")].astype(np.float64)))).astype(np.float32)

    def put(run, *vecs):
        for k, vec in enumerate(vecs):
            out[:, RUN_INDEX[run], (1 + k) * EL:(2 + k) * EL] = np.asarray(vec, np.float32).astype(bfloat16)
    put("a0", v[(0, "shift_a")], m(0, "a"))
    for j in range(N_LAYERS):
        put(f"r{j}", gate(j, "a"), zero, np.broadcast_to(get(f"{p}{j}.cross_attend_norm.gamma"), (steps, H)))
        put(f"c{j}", v[(j, "shift_f")], m(j, "f"))
        if j + 1 < N_LAYERS:
            put(f"f{j}", gate(j, "f"), v[(j + 1, "shift_a")], m(j + 1, "a"))
        else:
            put(f"f{j}", gate(j, "f"), zero, one)
    return out.reshape(-1)


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2)


# ---------------------------------------------------------------------------- weights

_grid = fx.grid


def qk_slots() -> np.ndarray:
    """slot (0..127) -> the model's head dim, or -1 for a zero slot (q and k)."""
    s = -np.ones(HD, np.int64)
    s[0:16] = np.arange(0, 16)
    s[64:80] = np.arange(16, 32)
    s[16:48] = np.arange(32, 64)
    return s


QK_SLOT = qk_slots()


def head_cols(w: np.ndarray, slots: np.ndarray | None) -> np.ndarray:
    """w [HEADS * 64, K] (a q, k or v projection, rows = outputs) as [K, Q]: each head's 64 outputs in its slot of 128
    (slots: slot -> head dim, or None for dims 0..63), zero elsewhere."""
    K = w.shape[1]
    out = np.zeros((K, Q), np.float32)
    for h in range(HEADS):
        for s in range(HD):
            d = (s if s < HDM else -1) if slots is None else int(slots[s])
            if d >= 0:
                out[:, h * HD + s] = w[h * HDM + d]
    return out


def head_rows(w: np.ndarray) -> np.ndarray:
    """to_out [H, HEADS * 64] as [Q, H]: head h's 64 inputs at rows h * 128 .. + 64, zero rows in the slots' rest."""
    out = np.zeros((Q, w.shape[0]), np.float32)
    for h in range(HEADS):
        out[h * HD:h * HD + HDM] = w[:, h * HDM:(h + 1) * HDM].T
    return out


def _x_emb(g) -> np.ndarray:
    """project_in(x + preprocess_conv(x)) over a LAT row [x 256 | memory one-hot 64 | zeros]: rows 0..255 the folded
    weight (W_in (I + W_pre))^T, row 256 + i memory token i."""
    p = "model.model."
    w_pre = g(p + "preprocess_conv.weight")[:, :, 0]                               # [256, 256]
    w_in = g(p + "transformer.project_in.weight")                                  # [H, 256]
    fold = w_in.astype(np.float64) @ (np.eye(256) + w_pre.astype(np.float64))      # [H, 256]
    out = np.zeros((LAT_LD, X_LD), np.float32)
    out[:256, :H] = fold.T
    out[LAT_MEM:LAT_MEM + MEM, :H] = g(p + "transformer.memory_tokens")
    return out


def _final(g) -> np.ndarray:
    """postprocess_conv(project_out(x)) + project_out(x) = ((I + W_post) W_out) x: [H, V_LD]."""
    p = "model.model."
    w_post = g(p + "postprocess_conv.weight")[:, :, 0]                             # [256, 256]
    w_out = g(p + "transformer.project_out.weight")                                # [256, H]
    fold = (np.eye(256) + w_post.astype(np.float64)) @ w_out.astype(np.float64)    # [256, H]
    out = np.zeros((H, V_LD), np.float32)
    out[:, :256] = fold.T
    return out


def _qkv(g, p) -> np.ndarray:
    w = g(p + "self_attn.to_qkv.weight")                                           # [3 H, H], Medium [5 H, H]
    q, k, v = w[:H], w[H:2 * H], w[2 * H:3 * H]
    cols = [head_cols(q, QK_SLOT), head_cols(k, QK_SLOT), head_cols(v, None)]
    if DIFF:                                                                       # q', k' (chunk(5): q k v q' k')
        cols += [head_cols(w[3 * H:4 * H], QK_SLOT), head_cols(w[4 * H:], QK_SLOT)]
    return np.concatenate(cols, 1)


def _kvc(g, p) -> np.ndarray:
    w = g(p + "cross_attn.to_kv.weight")                                           # [2 H, H], Medium [3 H, H]: k k' v
    return np.concatenate([head_cols(w[i * H:(i + 1) * H], None) for i in range(3 if DIFF else 2)], 1)


def _qc(g, p) -> np.ndarray:
    w = g(p + "cross_attn.to_q.weight")                                            # [H, H], Medium [2 H, H]: q q'
    return np.concatenate([head_cols(w[i * H:(i + 1) * H], None) for i in range(2 if DIFF else 1)], 1)


def _o(w: np.ndarray) -> np.ndarray:
    """to_out as [O_LD, H]: Medium's over [o | o'] is [W; -W] (the differential attention's difference)."""
    r = np.pad(head_rows(w), ((0, 0), (0, X_LD - H)))
    return np.concatenate([r, -r], 0) if DIFF else r


def _ffin(g, p) -> np.ndarray:
    """[ZN_LD, FF_LD]: rows 0..H-1 the weight, row H (Zn's ones column) the bias; gate | up each padded to MLP_LD with
    the ones pair at MLP; interleaved 64 | 64 for the epilogue."""
    w, b = g(p + "ff.ff.0.proj.weight"), g(p + "ff.ff.0.proj.bias")              # [2 MLP, H]: GLU: x half, gate half
    up_w, gate_w = w[:MLP], w[MLP:]
    up_b, gate_b = b[:MLP], b[MLP:]
    gate = np.zeros((ZN_LD, MLP_LD), np.float32)
    up = np.zeros((ZN_LD, MLP_LD), np.float32)
    gate[:H, :MLP], gate[ZN_ONE, :MLP] = gate_w.T, gate_b
    up[:H, :MLP], up[ZN_ONE, :MLP] = up_w.T, up_b
    gate[ZN_ONE, MLP] = ONES_GATE
    up[ZN_ONE, MLP] = 1.0 / ONES_GATE
    return kp._pack().interleave_swiglu(np.concatenate([gate, up], 1))


def _ffout(g, p) -> np.ndarray:
    w, b = g(p + "ff.ff.2.weight"), g(p + "ff.ff.2.bias")                         # [H, MLP]
    out = np.zeros((MLP_LD, X_LD), np.float32)
    out[:MLP, :H] = w.T
    out[MLP, :H] = b
    return out


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get(name) reads a tensor of the checkpoint under its own
    name without model_weights/ (model.model.*), in its torch shape, float32."""
    specs = {"x_emb": (LAT_LD, X_LD, _x_emb), "final": (H, V_LD, _final)}
    for j in range(N_LAYERS):
        p = f"model.model.transformer.layers.{j}."
        specs |= {
            f"l{j}.qkv": (H, QKV_LD, lambda g, p=p: _qkv(g, p)),
            f"l{j}.o": (O_LD, X_LD, lambda g, p=p: _o(g(p + "self_attn.to_out.weight"))),
            f"l{j}.qc": (H, QC_LD, lambda g, p=p: _qc(g, p)),
            f"l{j}.kvc": (H, KVC_LD, lambda g, p=p: _kvc(g, p)),
            f"l{j}.oc": (O_LD, X_LD, lambda g, p=p: _o(g(p + "cross_attn.to_out.weight"))),
            f"l{j}.ffin": (ZN_LD, FF_LD, lambda g, p=p: _ffin(g, p)),
            f"l{j}.ffout": (MLP_LD, X_LD, lambda g, p=p: _ffout(g, p)),
        }
    return specs


# ---------------------------------------------------------------------------- parameters

QK_PAR = -(-3584 // EL)                      # the qk run: wq | wk and the RoPE tables (3584 bf16 slots: 4 elements, 3 at 1536)
NORM_PAR = 1                                 # a cross attention q / k norm run: the weights alone
ONE_PAR = 1                                  # euler's dt = 1 (the local embedding's add)


def param_slots() -> list[tuple[str, int]]:
    slots = [("one", ONE_PAR + 2)]
    for j in range(N_LAYERS):
        slots += [(f"qk_l{j}", QK_PAR + 2), (f"qc_l{j}", NORM_PAR + 2), (f"kc_l{j}", NORM_PAR + 2)]
    return slots


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def rope_inv_freq() -> np.ndarray:
    """The model's float32 inv_freq: 1 / 10000 ** (arange(0, 32, 2) / 32) (RotaryEmbedding(32)), 16 values."""
    return (1.0 / (np.float32(ROPE_THETA) ** (np.arange(0, ROPE_DIMS, 2, dtype=np.float32) / np.float32(ROPE_DIMS)))
            ).astype(np.float32)


def rope_tables(inv_freq: np.ndarray | None = None) -> np.ndarray:
    """fp32 [13 * 128]: BIT[k] = cos[64], sin[64] of 2^k f_i, f_i the model's for slot pairs i < 16 and 0 after (the
    identity: cos 1, sin 0)."""
    f = np.zeros(64, np.float64)
    f[:16] = (rope_inv_freq() if inv_freq is None else inv_freq).astype(np.float64)
    return np.concatenate([np.concatenate([np.cos(2.0 ** k * f), np.sin(2.0 ** k * f)]) for k in range(13)]
                          ).astype(np.float32)


def slot_weight(w: np.ndarray) -> np.ndarray:
    """A q / k norm weight [64] in the slot order (zero slots 0)."""
    out = np.zeros(HD, np.float32)
    for s in range(HD):
        if QK_SLOT[s] >= 0:
            out[s] = w[QK_SLOT[s]]
    return out


def qk_params(wq, wk, inv_freq: np.ndarray | None = None) -> np.ndarray:
    """dit_ew acestep qk block at EL 1024 (QK_PAR elements): wq | wk in bf16 slots 0-255, the tables from 256."""
    tab = rope_tables(inv_freq).view(np.uint16).view(bfloat16)
    out = np.zeros(QK_PAR * EL, dtype=bfloat16)
    out[:HD], out[HD:2 * HD] = bf(wq), bf(wk)
    out[2 * HD:2 * HD + tab.size] = tab
    return out


def fill_params(get_dit) -> np.ndarray:
    """PARAMS (bf16): dt 1 for the local embedding's add; per block the self attention's q / k norms (slot order, k
    divided by sqrt 2) with the RoPE tables, and the cross attention's q norm and k norm (k / sqrt 2)."""
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    one = np.zeros(EL, bfloat16)
    one[:2] = np.array([1.0], np.float32).view(np.uint16).view(bfloat16)
    put("one", one)
    r2 = np.float32(1.0 / math.sqrt(2.0))
    inv_freq = get_dit("model.model.transformer.rotary_pos_emb.inv_freq")      # the checkpoint's float32 buffer
    for j in range(N_LAYERS):
        p = f"model.model.transformer.layers.{j}."
        wq, wk = slot_weight(get_dit(p + "self_attn.q_norm.gamma")), slot_weight(get_dit(p + "self_attn.k_norm.gamma"))
        put(f"qk_l{j}", qk_params(wq, wk * r2, inv_freq))
        cq = np.zeros(HD, np.float32)
        ck = np.zeros(HD, np.float32)
        cq[:HDM], ck[:HDM] = get_dit(p + "cross_attn.q_norm.gamma"), get_dit(p + "cross_attn.k_norm.gamma") * r2
        put(f"qc_l{j}", qk_params(cq, cq, inv_freq)[:NORM_PAR * EL])
        put(f"kc_l{j}", qk_params(ck, ck, inv_freq)[:NORM_PAR * EL])
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024) -> fx.ZPlan:
    """A token bucket of `tokens` rows (a multiple of 512): the request's cross keys and values, then `steps` steps."""
    M = tokens
    F = bucket_frames(M)
    Tp = EULER_ROWS * euler_elems(M)
    pl = fx.new_plan(steps, M, {
        "CTX": C_ROWS * C_DIM, "X": M * X_LD, "Zn": M * ZN_LD, "QKV": M * QKV_LD, "QC": M * QC_LD, "O": M * O_LD, "AO": M * X_LD,
        "FF": M * FF_LD, "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    for j in range(N_LAYERS):
        B[f"KVC{j}"] = C_ROWS * KVC_LD * 2
    for j in range(N_LAYERS):
        B[f"LE{j}"] = M * H * 2
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, run, vecs=3):
        return ("buf", "MOD", s * MOD_STEP + RUN_INDEX[run] * MOD_SLOT, (vecs + 2) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    rec.phase = "text"
    for j in range(N_LAYERS):
        kvc = whole(f"KVC{j}")
        gemm("c_kv", whole("CTX"), f"l{j}.kvc", kvc, f"l{j} cross k|v")
        ew("c_knorm", kvc, kvc, par(f"kc_l{j}"), kvc, kvc, f"l{j} cross k norm (the k slots' two elements)")
        if DIFF:
            ew("c_knorm1", kvc, kvc, par(f"kc_l{j}"), kvc, kvc, f"l{j} cross k' norm (the k' slots' two elements)")

    X, Zn, QKV, QC, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKV", "QC", "O", "AO", "FF"))
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{M}_x_emb", whole("LAT"), "x_emb", X, "project_in (+ preprocess), the memory tokens")
        ew(f"m{M}_ln", X, None, mod(s, "a0", 2), Zn, None, "l0 pre_norm")
        for j in range(N_LAYERS):
            gemm(f"m{M}_qkv", Zn, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            for e in range(QK_ELEMS):
                what = "q / k" if e < 2 else "q' / k'"
                ew(f"m{M}_qkf{e}", QKV, QKV, par(f"qk_l{j}"), QKV, QKV,
                   f"l{j} {what} norm + rope, frames, heads {8 * (e % 2)}..")
                ew(f"m{M}_qkm{e}", QKV, QKV, par(f"qk_l{j}"), QKV, QKV,
                   f"l{j} {what} norm + rope, memory, heads {8 * (e % 2)}..")
            op("fa", f"m{M}_attn", [QKV] * 3 + [O], f"l{j} self attention", SELF_HEADS)
            if DIFF:
                op("fa", f"m{M}_attnd", [QKV] * 3 + [O], f"l{j} self attention q' k' (o')", SELF_HEADS)
            gemm(f"m{M}_o", O, f"l{j}.o", AO)
            ew(f"m{M}_res", X, AO, mod(s, f"r{j}"), Zn, X, f"l{j} residual (gate_a) + cross_attend_norm")
            gemm(f"m{M}_qc", Zn, f"l{j}.qc", QC, f"l{j} cross q")
            ew(f"m{M}_qnorm", QC, QC, par(f"qc_l{j}"), QC, QC, f"l{j} cross q norm (two halves of the rows)")
            op("fa", f"m{M}_xattn", [QC, whole(f"KVC{j}"), whole(f"KVC{j}"), O], f"l{j} cross attention")
            if DIFF:
                op("fa", f"m{M}_xattnd", [QC, whole(f"KVC{j}"), whole(f"KVC{j}"), O], f"l{j} cross attention q' k' (o')")
            gemm(f"m{M}_oc", O, f"l{j}.oc", AO)
            ew(f"m{M}_le", X, whole(f"LE{j}"), par("one"), X, None, f"l{j} + to_local_embed (dt 1)")
            ew(f"m{M}_res1", X, AO, mod(s, f"c{j}", 2), Zn, X, f"l{j} residual (cross) + ff_norm")
            gemm(f"m{M}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{M}_ffout", FF, f"l{j}.ffout", AO)
            ew(f"m{M}_res", X, AO, mod(s, f"f{j}"), Zn, X, f"l{j} residual (gate_f) + l{j + 1} pre_norm")
        gemm(f"m{M}_final", X, "final", rows("V", V_LD, 0, M), "project_out (+ postprocess)")
        ew(f"m{M}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    buffers = dict(pl.buffers)
    M = pl.tokens
    Tp = EULER_ROWS * euler_elems(M)
    ops = fx.schedule_ops(pl)
    return {
        "model": "stableaudio", "kind": "audio", "tokens": bucket_frames(M), "rows": M, "steps": pl.steps,
        "text_tokens": C_ROWS, "latent_channels": LAT_LD, "latent_values": LAT_VALUES,
        "buffers": buffers,
        # PARAMS from the cache the engine packs (params.bin); MOD and DT are the host's, per request
        "init": {"PARAMS": "params.bin"},
        "ones": [["Zn", ZN_ONE, ZN_LD, M]],
        "inputs": {
            # CTX rows 0..256: the CPU's condition (to_cond_embed of [prompt 256 | seconds 1]); rows 257.. zero
            "context": "CTX", "context_rows": C_ROWS, "context_dim": C_DIM, "context_ld": C_DIM, "latents": "LAT",
            "memory": {"row": M - MEM, "rows": MEM, "column": LAT_MEM},
            "local": {"buffers": [f"LE{j}" for j in range(N_LAYERS)], "ld": H},
            "audio": {"frames_per_token": 1, "channels": LAT_VALUES, "latents_per_second": LATENTS_PER_SECOND,
                      "sample_rate": SAMPLE_RATE},
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# ---------------------------------------------------------------------------- streams

GAP0 = fx.GAP0


def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {"c_kv": dict(M=C_ROWS, K=C_DIM, N=KVC_LD, role="block cross k|v")}
    zn = {"lda": ZN_LD, "a_size": 0}
    for M in buckets:
        out[f"m{M}_qkv"] = dict(M=M, K=H, N=QKV_LD, layout={"lda": ZN_LD}, role=f"block q|k|v, {M} rows")
        out[f"m{M}_qc"] = dict(M=M, K=H, N=QC_LD, layout={"lda": ZN_LD}, role=f"block cross q, {M} rows")
        out[f"m{M}_o"] = dict(M=M, K=O_LD, N=X_LD, role=f"block to_out, {M} rows")
        out[f"m{M}_oc"] = dict(M=M, K=O_LD, N=X_LD, role=f"block cross to_out, {M} rows")
        out[f"m{M}_ffin"] = dict(M=M, K=ZN_LD, N=FF_LD, layout={"epi": {"first_cb": 0}},
                                 role=f"block ff gate|up (bias row {ZN_ONE}), {M} rows")
        out[f"m{M}_ffout"] = dict(M=M, K=MLP_LD, N=X_LD, layout={"a_gather": True},
                                  role=f"block ff down (bias row {MLP}), {M} rows")
        out[f"m{M}_x_emb"] = dict(M=M, K=LAT_LD, N=X_LD, role="project_in (K 256 + 64 memory one-hot -> 512)")
        out[f"m{M}_final"] = dict(M=M, K=H, N=V_LD, **({"layout": {"lda": X_LD}} if X_LD != H else {}),
                                  role="project_out (N 256 -> 1024)")
    del zn
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """Self attention (keys < M, but the gap [T, M - 64)) and cross attention (keys < 257); a DF_GAP set."""
    out = {}
    for M in buckets:
        lay = dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=O_LD)
        out[f"m{M}_attn"] = dict(L=M, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0, layout=lay,
                                 gap_lo=GL_BASE, gap_hi=M - MEM,
                                 role="self attention (keys < M, not [T, M - 64))")
        xlay = dict(qkv_ld=QC_LD, q_ld=QC_LD, k_ld=KVC_LD, v_ld=KVC_LD, k_col=0, v_col=KVC_V, o_ld=O_LD)
        out[f"m{M}_xattn"] = dict(L=M, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=C_LEN, lk=C_ROWS,
                                  layout=xlay, role="cross attention (keys < 257)") | GAP0
        if DIFF:
            # the second map of the differential attention: q' k' (columns of their own), the same v, into o'
            out[f"m{M}_attnd"] = dict(out[f"m{M}_attn"], layout=lay | dict(q_col=QD_COL, k_col=KD_COL, o_col=Q),
                                      role="self attention q' k' -> o' (keys < M, not [T, M - 64))")
            out[f"m{M}_xattnd"] = dict(out[f"m{M}_xattn"], layout=xlay | dict(q_col=Q, k_col=Q, o_col=Q),
                                       role="cross attention q' k' -> o' (keys < 257)")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    el = EL

    def view(T, ld=X_LD, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def ln(T):
        return {"op": "ln_mod", "norm": "rms_shift", "a": view(T), "y": view(T, ZN_LD), "p_off": el, "n_par": 2,
                "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * X_LD, "B": el, "P": 4 * el, "Y": T * ZN_LD, "Z": el}}

    def res(T):
        return {"op": "res_ln_mod", "norm": "rms_shift", "a": view(T), "b": view(T), "y": view(T, ZN_LD),
                "z": view(T), "p_off": el, "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2},
                "sizes": {"X": T * X_LD, "B": T * X_LD, "P": 5 * el, "Y": T * ZN_LD, "Z": T * X_LD}}

    def res_unit(T):
        return {"op": "res_ln_mod", "norm": "rms_shift", "unit_gate": 1, "a": view(T), "b": view(T),
                "y": view(T, ZN_LD), "z": view(T), "p_off": el, "n_par": 2, "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * X_LD, "B": T * X_LD, "P": 4 * el, "Y": T * ZN_LD, "Z": T * X_LD}}

    def qk(M, row0, T, tok0, e):
        # rows [row0, row0 + T) of the fused row in place: A = q heads 8e.. (wq), B = k heads 8e.. (wk); Medium's
        # e 2, 3: q' and k' (the same norms and RoPE)
        qc, kc = (0, K_COL) if e < 2 else (QD_COL, KD_COL)
        a = {"off": row0 * QKV_LD + qc + (e % 2) * el, "ld": QKV_LD, "T": T, "E": 1}
        b = {"off": row0 * QKV_LD + kc + (e % 2) * el, "ld": QKV_LD, "T": T, "E": 1}
        return {"op": "qk", "rope": "acestep", "a": a, "b": b, "y": dict(a), "z": dict(b), "p_off": el,
                "n_par": QK_PAR, "tok0": tok0, "heads": el // HD, "b_q_heads": 0, "b_k_heads": el // HD,
                "sizes": {k: M * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": (QK_PAR + 2) * el}}

    def q_norm(M):
        # the cross q [M, 2048] as 2 M rows of one element: A = rows [0, M), B = [M, 2 M) (Medium's [q | q'] [M, 4
        # elements] as 4 M rows: A = [0, 2 M), B = [2 M, 4 M))
        n = QC_LD // el * M // 2
        return {"op": "qk", "rope": "acestep_norm", "a": view(n, el, 0), "b": view(n, el, n * el),
                "y": view(n, el, 0), "z": view(n, el, n * el), "p_off": el, "n_par": NORM_PAR, "heads": el // HD,
                "b_q_heads": el // HD, "b_k_heads": 0,
                "sizes": {k: M * QC_LD for k in ("X", "B", "Y", "Z")} | {"P": (NORM_PAR + 2) * el}}

    def k_norm(e0=0):
        # the condition's keys in place: KVC rows [k 2048 | v 2048], A = k slots' element 0, B = element 1 (Medium's
        # [k | k' | v]: e0 2 for k')
        a, b = view(C_ROWS, KVC_LD, e0 * el), view(C_ROWS, KVC_LD, (e0 + 1) * el)
        return {"op": "qk", "rope": "acestep_norm", "a": a, "b": b, "y": dict(a), "z": dict(b), "p_off": el,
                "n_par": NORM_PAR, "heads": el // HD, "b_q_heads": el // HD, "b_k_heads": 0,
                "sizes": {k: C_ROWS * KVC_LD for k in ("X", "B", "Y", "Z")} | {"P": (NORM_PAR + 2) * el}}

    def add(T):
        # X += 1 * LE: E = 1 row views (dt 1); LE rows are H apart
        return {"op": "euler", "a": view(T), "b": view(T, H), "y": view(T), "p_off": el, "n_par": 1,
                "sizes": {"X": T * X_LD, "B": T * H, "P": 3 * el, "Y": T * X_LD, "Z": el}}

    out = {"c_knorm": k_norm()} | ({"c_knorm1": k_norm(2)} if DIFF else {})
    for M in buckets:
        out[f"m{M}_ln"], out[f"m{M}_res"], out[f"m{M}_res1"] = ln(M), res(M), res_unit(M)
        for e in range(QK_ELEMS):
            out[f"m{M}_qkf{e}"] = qk(M, 0, M - MEM, MEM, e)
            out[f"m{M}_qkm{e}"] = qk(M, M - MEM, MEM, 0, e)
        out[f"m{M}_qnorm"] = q_norm(M)
        out[f"m{M}_le"] = add(M)
        out[f"m{M}_euler"] = fx.euler_stream(M, el, LAT_LD, V_LD)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the self attention's valid length and key gap."""
    return fx.head_slots(sets, fa=lambda s: bool(s.get("gap_lo")))


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    """vl: the bucket's rows; gl: the song's frames (a bucket takes the songs above the bucket below it)."""
    out = {"vl": {}, "gl": {}}
    below = 0
    for M in sorted(buckets):
        out["vl"][M] = [M]
        out["gl"][M] = list(range(max(1, bucket_frames(below) + 1) if below else 1, bucket_frames(M) + 1))
        below = M
    return out


if __name__ == "__main__":
    for M in [int(a) for a in sys.argv[1:]] or list(DEFAULT_BUCKETS):
        pl = plan(tokens=M)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")
        print(fx.streams_line(bucket_streams([M])))
    print("sigmas", sa3_sigmas().tolist())

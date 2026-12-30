r"""acestep_pipeline: ACE-Step 1.5 turbo (ACE-Music/Ace-Step1.5's acestep-v15-turbo; diffusers' AceStepTransformer1DModel
and AceStepPipeline are the reference) text-to-music on the NPU -- the schedule of a token bucket (the cross attention's
keys and values once per request, then the denoising steps), the weight packing, the parameter buffers and the stream
specs, on the kernel sets klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew). The condition encoder (Qwen3-Embedding
of the caption, the lyric and timbre encoders) runs on the CPU (acestep_text.hpp), and so does the audio VAE
(oobleck.hpp): this module plans the DiT only. Read moss_pipeline and krea2_pipeline first.

The transformer: hidden 2048, 24 blocks, no biases in the blocks:
    x += g_a * o(attn(RMSNorm(x) w_a (1 + s_a) + b_a))      self attention: 16 query heads, 8 key / value heads of
                                                            128, q / k RMSNorm per head, rotate-half RoPE (theta 1e6) at
                                                            the token index; even blocks see keys within 128 tokens
    x += o_c(cross(RMSNorm(x) w_c))                         q from x, keys / values from the condition, q / k RMSNorm,
                                                            no RoPE, no modulation
    x += g_f * down(silu(gate n) * up n),  n = RMSNorm(x) w_f (1 + s_f) + b_f          (MLP 6144)
(RMSNorm eps 1e-6.) The modulation depends on the timestep only: proj = time_proj(silu(time_embed(t))) +
time_proj_r(silu(time_embed_r(t - r))) with r = t (so the second path is constant), each block's six vectors are its
scale_shift_table + proj; the final norm's (shift, scale) are its table + the two embeddings' sum.

Tokens. A token is two latent frames (25 frames a second, 64 channels; patch 2): T = ceil(frames / 2) rows. Its input is
the two frames' [context 128 | noisy 64] (context: the silence latent and a mask of ones for text2music), one Conv1d
with kernel = stride = 2: a GEMM over the LAT row [noisy f0 64 | noisy f1 64 | context f0 128 | context f1 128 | 1.0 at
column 384 | zeros] (LAT rows 512 apart; the host writes the context once, euler turns the noisy 128). The output is
ConvTranspose1d's two frames: V rows [frame 2t 64 | frame 2t + 1 64].

Condition. The CPU's encoder_hidden_states [L, 2048] (L = lyric tokens + 1 timbre + caption tokens <= 2305) go into CTX
rows (2560 wide: a ones column at 2048 for condition_embedder's bias); once per request the NPU makes C =
condition_embedder(CTX) and, per block, its cross keys and values KVC<j> = [k_norm(k_proj C) | v_proj C].

Per request, in dispatch order:
    text     cond_emb; per block kv_c and the norm of its keys
    step s   x_emb: LAT -> X; norm a of block 0; 24 blocks; final -> V; euler LAT += dt_s V
Sigmas: linspace(1, 0, steps + 1) without its last point, shifted (shift 3: 3 t / (1 + 2 t)), then 0; the transformer's
timestep is sigma itself (num_train_timesteps 1). dt = sigma_next - sigma (the output is the velocity).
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

# The model this module plans: ACE-Step 1.5 turbo, or XL turbo when acestep_xl_pipeline.py runs this file as a module of
# its own with ACESTEP_VARIANT = "xl" (the same plan at XL's sizes).
VARIANT = globals().get("ACESTEP_VARIANT", "turbo")
XL = VARIANT == "xl"
FAMILY = "ACE-Step-1.5-XL-Turbo-NPU2" if XL else "ACE-Step-1.5-Turbo-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (512, 1024, 1536, 2048, 2560, 3072, 3584, 4096)

# ---------------------------------------------------------------------------- shape

H = 2560 if XL else 2048                     # transformer hidden = dit_ew's row element
HL = 3072 if XL else H                       # the hidden rows' stride (dit_gemm's N % 1024): zeros past H
EL = H
HEADS, KV_HEADS, HD = (32 if XL else 16), 8, 128
Q, KV = HEADS * HD, KV_HEADS * HD            # 2048 (XL 4096), 1024
QKV_LD = Q + 2 * KV                          # a fused row [q | k | v]
K_COL, V_COL = Q, Q + KV
MLP = 9728 if XL else 6144
MLP_LD = -(-MLP // 1024) * 1024              # the MLP padded to dit_gemm's N (XL: 10240; zero gate and up: silu(0) 0 = 0)
N_LAYERS = 32 if XL else 24
WINDOW = 128                                 # the sliding blocks' key window (|i - j| <= 128)
SLIDING = tuple(j % 2 == 0 for j in range(N_LAYERS))   # layer_types: sliding, full, sliding, ...
C_DIM = 2048                                 # the condition encoder's width
C_ROWS = 2560                                # condition rows (lyrics 2048 + timbre 1 + caption 256 = 2305 at most)
C_MAX = 2048 + 1 + 256                       # the most rows a request has (export_acestep_text's max_tokens)
CTX_LD, CTX_ONE = C_DIM + 512, C_DIM         # CTX rows: condition_embedder's bias at the ones column
KVC_LD = 2 * KV                              # a block's cross keys and values [k | v]
FRAMES_PER_TOKEN, LAT_CH = 2, 64
NOISY = FRAMES_PER_TOKEN * LAT_CH            # a token's noisy values (128)
CONTEXT = FRAMES_PER_TOKEN * 2 * LAT_CH      # its context values (256)
LAT_LD, LAT_ONE = 512, NOISY + CONTEXT       # the row, x_emb's bias column (384)
V_LD = 1024                                  # final's N: 128 real columns
ONE_LD = -(-(H + 1) // 512) * 512            # ZF rows: proj_out's bias at the ones column H (2560, XL 3072)
EULER_ROWS = EL // 128                       # tokens per euler element (16)
STEPS = 8
SHIFT = 3.0
T_DIM = 256
TIME_SCALE = 1000.0
LATENTS_PER_SECOND = 25.0
SAMPLE_RATE = 48000
NORM_EPS = 1e-6

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported).
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "acestep"}

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as the base value a stream is
# built with (the probe values: flex_plan's, head_slots).
VT_BASE = 13                                 # dit_fa: the self attention's valid length (T), a head
HEAD_VALUES = {
    "image": "T, the song's tokens (latent frames / 2, rounded up)",
    "text": "L, the condition's rows (lyrics + timbre + caption)",
}
SELF_HEADS = {"vl": "image"}
CROSS_HEADS = {"vl": "text"}

# ---------------------------------------------------------------------------- modulation

# MOD, per step: per block four runs, then the final run; a run is a slot of six vectors [slack, v1, v2, v3, slack, pad]
# (MOSS-Image's layout):
#   a<j>  (the norm before self attention)      shift_a, m_a = w_a (1 + s_a)                     (ln_mod, block 0 only)
#   r<j>  (self attention residual + cross norm) g_a, shift 0, w_c                                 (res_ln_mod)
#   c<j>  (cross residual + MLP norm)           shift_f, m_f = w_f (1 + s_f)                      (res_ln_mod, unit gate)
#   f<j>  (MLP residual + the next norm)        g_f, shift_a / m_a of block j + 1, or the final's  (res_ln_mod)
MOD_RUNS = [f"{k}{j}" for j in range(N_LAYERS) for k in "arcf"]
RUN_INDEX = {name: i for i, name in enumerate(MOD_RUNS)}
MOD_SLOT = -(-6 * EL * 2 // 4096) * 4096     # bytes, whole pages (a view's offset): XL's 7.5 pages round to 8
MOD_STEP = len(MOD_RUNS) * MOD_SLOT          # bytes per step
DT_SLOT = kp.DT_SLOT * EL * 2                # bytes: slack, dt (fp32 at its start), slack, pad
MOD_CHUNKS = ("shift_a", "scale_a", "gate_a", "shift_f", "scale_f", "gate_f")


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens


def qc_rows(tokens: int) -> int:
    """The cross q buffer's rows: the tokens (turbo), or for XL (a row of 4096 is 1.6 elements, read as consecutive
    elements in two halves on 16 cores) a multiple of 20; the rows past the tokens are zeros."""
    return 20 * -(-tokens // 20) if XL else tokens


bf = fx.bf                                   # float32 of bf16(x), round to nearest even


def frames_of(seconds: float) -> int:
    """The latent frames of a song of `seconds` (prepare_latents: ceil(duration * latents_per_second))."""
    return int(math.ceil(seconds * LATENTS_PER_SECOND))


def tokens_of(frames: int) -> int:
    return -(-frames // FRAMES_PER_TOKEN)


def acestep_sigmas(steps: int = STEPS, shift: float = SHIFT) -> np.ndarray:
    """The pipeline's sigmas, terminal 0 appended (float32): _get_timestep_schedule's linspace(1, 0, steps + 1) in
    float32, shifted, without its last point (FlowMatchEulerDiscreteScheduler with shift 1 appends the 0)."""
    t = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64).astype(np.float32)
    if shift != 1.0:
        t = fx.shift_sigmas(t, shift)
    return np.append(t[:-1], np.float32(0)).astype(np.float32)


silu = fx.silu32


def time_embedding(get, prefix: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(temb [n, 2048], proj [n, 6, 2048]) of AceStepTimestepEmbedding at t [n] (float32): diffusers' Timesteps(256,
    flip_sin_to_cos=True, shift 0) of 1000 t (cos | sin of t f_i, f_i = exp(-ln(1e4) i / 128)), linear_1, silu,
    linear_2 = temb; time_proj(silu(temb)) = proj; bf16 at every module's output. The pipeline's timestep is a bf16
    tensor and 1000 t is a bf16 product (1000, 952, 900, 832, 752, 644, 500, 300 for the turbo's sigmas)."""
    half = T_DIM // 2
    exponent = (-math.log(10000.0) * np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)
    freqs = np.exp(exponent).astype(np.float32)
    args = bf(bf(t) * np.float32(TIME_SCALE))[:, None] * freqs[None, :]
    emb = bf(np.concatenate([np.cos(args), np.sin(args)], 1))
    h = bf(silu(bf(emb @ get(prefix + "linear_1.weight").T + get(prefix + "linear_1.bias"))))
    temb = bf(h @ get(prefix + "linear_2.weight").T + get(prefix + "linear_2.bias"))
    proj = bf(bf(silu(temb)) @ get(prefix + "time_proj.weight").T + get(prefix + "time_proj.bias"))
    return temb, proj.reshape(len(temb), 6, H)


def mod_vectors(get, sig: np.ndarray, steps: int | None = None) -> dict:
    """{(block, chunk): float32 [steps, 2048]} and {("final", "shift" | "scale")}, bf16 values."""
    steps = len(sig) - 1 if steps is None else steps
    t = np.asarray(sig[:steps], np.float32)
    temb_t, proj_t = time_embedding(get, "decoder.time_embed.", t)
    temb_r, proj_r = time_embedding(get, "decoder.time_embed_r.", np.zeros_like(t))
    temb, proj = bf(temb_t + temb_r), bf(proj_t + proj_r)
    out = {}
    for j in range(N_LAYERS):
        m = bf(get(f"decoder.layers.{j}.scale_shift_table")[0][None] + proj)       # [steps, 6, 2048]
        for c, name in enumerate(MOD_CHUNKS):
            out[(j, name)] = m[:, c]
    tab = get("decoder.scale_shift_table")[0]                                        # [2, 2048]: shift, scale
    out[("final", "shift")] = bf(tab[0][None] + temb)
    out[("final", "scale")] = bf(tab[1][None] + temb)
    return out


def acestep_mod_params(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MOD for the steps of `sig` (acestep_sigmas): bf16 [steps * MOD_STEP / 2]."""
    steps = len(sig) - 1 if steps is None else steps
    v = mod_vectors(get, sig, steps)

    def m(weight, scale):                    # the norm's weight times bf16(1 + scale)
        return bf(bf(get(weight))[None, :] * bf(1 + scale))
    out = np.zeros((steps, len(MOD_RUNS), MOD_SLOT // 2), bfloat16)
    zero = np.zeros((steps, H), np.float32)

    def put(run, *vecs):
        for k, vec in enumerate(vecs):
            out[:, RUN_INDEX[run], (1 + k) * EL:(2 + k) * EL] = vec.astype(bfloat16)
    p = "decoder.layers."
    for j in range(N_LAYERS):
        put(f"a{j}", v[(j, "shift_a")], m(f"{p}{j}.self_attn_norm.weight", v[(j, "scale_a")]))
        put(f"r{j}", v[(j, "gate_a")], zero, np.broadcast_to(bf(get(f"{p}{j}.cross_attn_norm.weight")), (steps, H)))
        put(f"c{j}", v[(j, "shift_f")], m(f"{p}{j}.mlp_norm.weight", v[(j, "scale_f")]))
        if j + 1 < N_LAYERS:
            put(f"f{j}", v[(j, "gate_f")], v[(j + 1, "shift_a")],
                m(f"{p}{j + 1}.self_attn_norm.weight", v[(j + 1, "scale_a")]))
        else:
            put(f"f{j}", v[(j, "gate_f")], v[("final", "shift")], m("decoder.norm_out.weight", v[("final", "scale")]))
    return out.reshape(-1)


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_{s+1} - sigma_s as fp32 at its slot's second vector."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2)


# transformer_host.bin: what acestep_mod_params reads (the engine builds MOD for any step count), bf16 as the
# checkpoint.
def host_weight_names() -> list[str]:
    names = [f"decoder.{e}.{m}.{p}" for e in ("time_embed", "time_embed_r")
             for m in ("linear_1", "linear_2", "time_proj") for p in ("weight", "bias")]
    for j in range(N_LAYERS):
        names += [f"decoder.layers.{j}.scale_shift_table"]
        names += [f"decoder.layers.{j}.{n}.weight" for n in ("self_attn_norm", "cross_attn_norm", "mlp_norm")]
    return names + ["decoder.scale_shift_table", "decoder.norm_out.weight"]


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def _x_emb(g) -> np.ndarray:
    """proj_in (Conv1d 192 -> 2048, kernel = stride = 2) over a LAT row [noisy f0 | noisy f1 | context f0 | context f1 |
    1]: a frame's channels are [context 128 | noisy 64] (cat([context_latents, hidden_states]))."""
    w, b = g("decoder.proj_in.1.weight"), g("decoder.proj_in.1.bias")              # [H, 192, 2]
    out = np.zeros((512, HL), np.float32)
    for k in range(FRAMES_PER_TOKEN):
        out[k * LAT_CH:(k + 1) * LAT_CH, :H] = w[:, 128:192, k].T                   # noisy frame k
        c0 = NOISY + k * 128
        out[c0:c0 + 128, :H] = w[:, 0:128, k].T                                      # context frame k
    out[LAT_ONE, :H] = b
    return out


def _final(g) -> np.ndarray:
    """proj_out (ConvTranspose1d 2048 -> 64, kernel = stride = 2) over a ZF row: V column k * 64 + c is channel c of
    frame 2 t + k; the bias at the ones column."""
    w, b = g("decoder.proj_out.1.weight"), g("decoder.proj_out.1.bias")            # [2048, 64, 2]
    out = np.zeros((ONE_LD, V_LD), np.float32)
    for k in range(FRAMES_PER_TOKEN):
        out[:H, k * LAT_CH:(k + 1) * LAT_CH] = w[:, :, k]
        out[H, k * LAT_CH:(k + 1) * LAT_CH] = b
    return out


def _cond_emb(g) -> np.ndarray:
    out = _grid(g("decoder.condition_embedder.weight").T, CTX_LD, HL)
    out[CTX_ONE, :H] = g("decoder.condition_embedder.bias")
    return out


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the checkpoint under ACE-Step's own key layout
    (decoder.*; export_acestep_bundle renames a diffusers transformer's). The hidden rows' padding (HL, XL's) and the
    MLP's (MLP_LD) are zero rows and columns."""
    sw = kp._pack().interleave_swiglu

    def ffin(g, p):
        # silu(gate x) * up x: gate and up each padded to MLP_LD outputs, then interleaved for the epilogue
        return sw(np.concatenate([_grid(g(p + "mlp.gate_proj.weight"), MLP_LD, HL),
                                  _grid(g(p + "mlp.up_proj.weight"), MLP_LD, HL)]).T)

    specs = {
        "x_emb": (512, HL, _x_emb),
        "final": (ONE_LD, V_LD, _final),
        "cond_emb": (CTX_LD, HL, _cond_emb),
    }
    for j in range(N_LAYERS):
        p = f"decoder.layers.{j}."
        specs |= {
            f"l{j}.qkv": (HL, QKV_LD, lambda g, p=p: _grid(np.concatenate(
                [g(p + f"self_attn.{c}_proj.weight") for c in "qkv"]).T, HL, QKV_LD)),
            f"l{j}.o": (Q, HL, lambda g, p=p: _grid(g(p + "self_attn.o_proj.weight").T, Q, HL)),
            f"l{j}.qc": (HL, Q, lambda g, p=p: _grid(g(p + "cross_attn.q_proj.weight").T, HL, Q)),
            f"l{j}.kvc": (HL, KVC_LD, lambda g, p=p: _grid(np.concatenate(
                [g(p + f"cross_attn.{c}_proj.weight") for c in "kv"]).T, HL, KVC_LD)),
            f"l{j}.oc": (Q, HL, lambda g, p=p: _grid(g(p + "cross_attn.o_proj.weight").T, Q, HL)),
            f"l{j}.ffin": (HL, 2 * MLP_LD, lambda g, p=p: ffin(g, p)),
            f"l{j}.ffout": (MLP_LD, HL, lambda g, p=p: _grid(g(p + "mlp.down_proj.weight").T, MLP_LD, HL)),
        }
    return specs


# ---------------------------------------------------------------------------- parameters

QK_PAR = 2                                   # the self attention's qk run: wq | wk and the RoPE tables (acestep_qk_params)
NORM_PAR = 1                                 # a cross attention q / k norm run ("acestep_norm"): the weights alone


def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs: every block's self attention qk block and cross attention q and k norms."""
    slots = []
    for j in range(N_LAYERS):
        slots += [(f"qk_l{j}", QK_PAR + 2), (f"qc_l{j}", NORM_PAR + 2), (f"kc_l{j}", NORM_PAR + 2)]
    return slots


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def ew_params():
    """dit_ew's parameter builders at EL 2048 (make_test.py reads EW_EL when it is loaded)."""
    return fx.ew_params(EL)


def fill_params(get_dit) -> np.ndarray:
    """PARAMS contents (bf16): per block the self attention's q / k norm weights with the RoPE tables, and the cross
    attention's q norm and k norm, each in both weight slots of its own run (its two halves of rows read one each)."""
    ewp = ew_params()
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for j in range(N_LAYERS):
        p = f"decoder.layers.{j}."
        put(f"qk_l{j}", ewp.acestep_qk_params(get_dit(p + "self_attn.q_norm.weight"), get_dit(p + "self_attn.k_norm.weight")))
        wq, wk = get_dit(p + "cross_attn.q_norm.weight"), get_dit(p + "cross_attn.k_norm.weight")
        put(f"qc_l{j}", ewp.acestep_qk_params(wq, wq)[:NORM_PAR * EL])
        put(f"kc_l{j}", ewp.acestep_qk_params(wk, wk)[:NORM_PAR * EL])
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024) -> fx.ZPlan:
    """A token bucket: the request's cross keys and values, then `steps` steps over `tokens` rows (a multiple of 512).
    An op that takes runtime parameters has "heads": {slot: HEAD_VALUES name}."""
    N = tokens
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "CTX": C_ROWS * CTX_LD, "C": C_ROWS * HL, "X": N * HL, "Zn": N * HL, "QKV": N * QKV_LD, "QC": qc_rows(N) * Q,
        "O": N * Q, "AO": N * HL, "FF": N * 2 * MLP_LD, "ZF": N * ONE_LD, "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512,
        "DUMMY": EL,
    })
    B = pl.buffers
    for j in range(N_LAYERS):
        B[f"KVC{j}"] = C_ROWS * KVC_LD * 2
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, run, vecs=3):
        return ("buf", "MOD", s * MOD_STEP + RUN_INDEX[run] * MOD_SLOT, (vecs + 2) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    # -- once per request: the condition through condition_embedder, then every block's cross keys and values
    rec.phase = "text"
    gemm("c_emb", whole("CTX"), "cond_emb", whole("C"), "condition_embedder")
    for j in range(N_LAYERS):
        kvc = whole(f"KVC{j}")
        gemm("c_kv", whole("C"), f"l{j}.kvc", kvc, f"l{j} cross k|v")
        ew("c_knorm", kvc, kvc, par(f"kc_l{j}"), kvc, kvc, f"l{j} cross k norm (two halves of the rows)")

    X, Zn, QKV, QC, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKV", "QC", "O", "AO", "FF"))
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", X, "proj_in")
        ew(f"m{N}_ln", X, None, mod(s, "a0", 2), Zn, None, "l0 self_attn_norm")
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            gemm(f"m{N}_qkv", Zn, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            ew(f"m{N}_qk", QKV, QKV, par(f"qk_l{j}"), QKV, QKV, f"l{j} q / k norm + rope")
            op("fa", f"m{N}_attn_sw" if SLIDING[j] else f"m{N}_attn", [QKV] * 3 + [O], f"l{j} self attention", SELF_HEADS)
            gemm(f"m{N}_o", O, f"l{j}.o", AO)
            ew(f"m{N}_res", X, AO, mod(s, f"r{j}"), Zn, X, f"l{j} residual (gate_a) + cross_attn_norm")
            gemm(f"m{N}_qc", Zn, f"l{j}.qc", rows("QC", Q, 0, N), f"l{j} cross q")
            ew(f"m{N}_qnorm", QC, QC, par(f"qc_l{j}"), QC, QC, f"l{j} cross q norm (two halves of the rows)")
            op("fa", f"m{N}_xattn", [rows("QC", Q, 0, N), whole(f"KVC{j}"), whole(f"KVC{j}"), O],
               f"l{j} cross attention", CROSS_HEADS)
            gemm(f"m{N}_oc", O, f"l{j}.oc", AO)
            ew(f"m{N}_res1", X, AO, mod(s, f"c{j}", 2), Zn, X, f"l{j} residual (cross) + mlp_norm")
            gemm(f"m{N}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{N}_ffout", FF, f"l{j}.ffout", AO)
            if not last:
                ew(f"m{N}_res", X, AO, mod(s, f"f{j}"), Zn, X, f"l{j} residual (gate_f) + l{j + 1} self_attn_norm")
            else:
                ew(f"m{N}_resf", X, AO, mod(s, f"f{j}"), whole("ZF"), X, f"l{j} residual (gate_f) + norm_out")
        gemm(f"m{N}_final", whole("ZF"), "final", rows("V", V_LD, 0, N), "proj_out")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format; an op with runtime parameters
    has a fifth element, its heads)."""
    buffers = dict(pl.buffers)
    N = pl.tokens
    Tp = EULER_ROWS * euler_elems(N)

    ops = fx.schedule_ops(pl)
    return {
        "model": "acestep", "kind": "audio", "tokens": N, "steps": pl.steps, "text_tokens": C_ROWS,
        # a LAT row and how much of it the steps turn: the two frames' noisy values; the context after them is the
        # host's (written once per request), then the ones column
        "latent_channels": LAT_LD, "latent_values": NOISY,
        "buffers": buffers,
        "init": fx.step_init(pl),
        "ones": [["LAT", LAT_ONE, LAT_LD, Tp], ["CTX", CTX_ONE, CTX_LD, C_ROWS], ["ZF", H, ONE_LD, N]],
        "inputs": {
            # CTX rows 0..L-1: the CPU's condition (acestep_text.hpp), 2048 values of a 2560 row; rows L.. zero
            "context": "CTX", "context_rows": C_ROWS, "context_dim": C_DIM, "context_ld": CTX_LD, "latents": "LAT",
            "audio": {"frames_per_token": FRAMES_PER_TOKEN, "channels": LAT_CH, "noisy": [0, NOISY],
                      "context": [NOISY, CONTEXT], "context_frame": ["silence", "ones"],
                      "latents_per_second": LATENTS_PER_SECOND, "sample_rate": SAMPLE_RATE},
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {
        "c_emb": dict(M=C_ROWS, K=CTX_LD, N=HL, role=f"condition_embedder (bias row {CTX_ONE})"),
        "c_kv": dict(M=C_ROWS, K=HL, N=KVC_LD, role="block cross k|v"),
    }
    for N in buckets:
        out[f"m{N}_qkv"] = dict(M=N, K=HL, N=QKV_LD, role=f"block q|k|v, {N} rows")
        for n, what, k, n_ in (("o", "o", Q, HL), ("qc", "cross q", HL, Q), ("oc", "cross o", Q, HL)):
            out[f"m{N}_{n}"] = dict(M=N, K=k, N=n_, role=f"block {what}, {N} rows")
        out[f"m{N}_ffin"] = dict(M=N, K=HL, N=2 * MLP_LD, layout={"epi": {"first_cb": 0}},
                                 role=f"block mlp gate|up, {N} rows")
        out[f"m{N}_ffout"] = dict(M=N, K=MLP_LD, N=HL, layout={"a_gather": True}, role=f"block mlp down, {N} rows")
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=HL, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="proj_in (K 384 -> 512, bias row 384)")
        out[f"m{N}_final"] = dict(M=N, K=ONE_LD, N=V_LD, role=f"proj_out (N 128 -> 1024, bias row {H})")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """Self attention (full, and within the window on the sliding blocks) and cross attention; valid lengths are
    heads."""
    out = {}
    for N in buckets:
        lay = dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=Q)
        # a DF_WIN set: every stream writes its window (0: none)
        out[f"m{N}_attn"] = dict(L=N, heads=HEADS, kv_heads=KV_HEADS, causal=0, valid_len=VT_BASE, window=0,
                                 layout=lay, role="self attention (keys < T)")
        out[f"m{N}_attn_sw"] = dict(L=N, heads=HEADS, kv_heads=KV_HEADS, causal=0, valid_len=VT_BASE, window=WINDOW,
                                    layout=lay, role="self attention, sliding (|i - j| <= 128, keys < T)")
        out[f"m{N}_xattn"] = dict(L=N, heads=HEADS, kv_heads=KV_HEADS, causal=0, valid_len=VT_BASE, lk=C_ROWS,
                                  window=0, layout=dict(qkv_ld=Q, q_ld=Q, k_ld=KVC_LD, v_ld=KVC_LD, k_col=0, v_col=KV,
                                                        o_ld=Q),
                                  role="cross attention (keys < L)")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    """dit_ew specs at EL = 2048, EW_ROPE=acestep (EW_ENV)."""
    el = EL

    def view(T, ld=HL, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def ln(T):
        return {"op": "ln_mod", "norm": "rms_shift", "a": view(T), "y": view(T), "p_off": el, "n_par": 2,
                "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * HL, "B": el, "P": 4 * el, "Y": T * HL, "Z": el}}

    def res(T, ld_y=HL):
        return {"op": "res_ln_mod", "norm": "rms_shift", "a": view(T), "b": view(T), "y": view(T, ld_y), "z": view(T),
                "p_off": el, "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2},
                "sizes": {"X": T * HL, "B": T * HL, "P": 5 * el, "Y": T * ld_y, "Z": T * HL}}

    def res_unit(T):
        # the cross attention's residual (no gate): the run [shift | scale]
        return {"op": "res_ln_mod", "norm": "rms_shift", "unit_gate": 1, "a": view(T), "b": view(T), "y": view(T),
                "z": view(T), "p_off": el, "n_par": 2, "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * HL, "B": T * HL, "P": 4 * el, "Y": T * HL, "Z": T * HL}}

    def qk(T):
        # the self attention's fused rows in place: A = the row's first element (q heads, wq), B = the next element
        # (the rest of q, then k: wk; v past them). Turbo: A = q 16 heads, B = [k 8 heads | v copied]; XL: A = q
        # heads 0-19, B = [q heads 20-31 | k 8 heads], v not read
        heads_a = el // HD
        return {"op": "qk", "rope": "acestep", "a": view(T, QKV_LD, 0), "b": view(T, QKV_LD, el),
                "y": view(T, QKV_LD, 0), "z": view(T, QKV_LD, el), "p_off": el, "n_par": QK_PAR, "tok0": 0,
                "heads": heads_a, "b_q_heads": HEADS - heads_a, "b_k_heads": KV_HEADS,
                "sizes": {k: T * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": (QK_PAR + 2) * el}}

    def norm_halves(T, heads, bq, bk):
        # the per-head RMSNorm alone ("acestep_norm") in place on rows of one element, as two halves of the rows (A, B)
        h2 = T // 2
        return {"op": "qk", "rope": "acestep_norm", "a": view(h2, el, 0), "b": view(h2, el, h2 * el),
                "y": view(h2, el, 0), "z": view(h2, el, h2 * el), "p_off": el, "n_par": NORM_PAR, "heads": heads,
                "b_q_heads": bq, "b_k_heads": bk,
                "sizes": {k: T * el for k in ("X", "B", "Y", "Z")} | {"P": (NORM_PAR + 2) * el}}

    def q_norm(T):
        # the cross q in place, wq in both slots. Turbo: two halves of the rows. XL: a row is 1.6 elements, so QC is
        # read as consecutive elements (the norm alone does not depend on the position), over qc_rows(T) rows (the
        # rows past T are zeros and stay zeros) in two halves of n2 elements
        if not XL:
            return norm_halves(T, HEADS, HEADS, 0)
        R = qc_rows(T)
        n2 = R * Q // el // 2
        return {"op": "qk", "rope": "acestep_norm", "a": view(n2, el, 0), "b": view(n2, el, n2 * el),
                "y": view(n2, el, 0), "z": view(n2, el, n2 * el), "p_off": el, "n_par": NORM_PAR, "heads": el // HD,
                "b_q_heads": el // HD, "b_k_heads": 0,
                "sizes": {k: R * Q for k in ("X", "B", "Y", "Z")} | {"P": (NORM_PAR + 2) * el}}

    def k_norm():
        # the condition's keys in place: KVC rows [k 8 heads | v 8 heads], the k heads normed (wk in both slots), v
        # untouched. Turbo: two halves of the rows. XL: the rows' k alone ("w" views: an element is 2.5 rows' k)
        if not XL:
            return norm_halves(C_ROWS, KV_HEADS, 0, KV_HEADS)
        h2 = C_ROWS // 2

        def kv(off):
            return {"off": off, "ld": KVC_LD, "T": h2, "w": KV}
        return {"op": "qk", "rope": "acestep_norm", "a": kv(0), "b": kv(h2 * KVC_LD), "y": kv(0), "z": kv(h2 * KVC_LD),
                "p_off": el, "n_par": NORM_PAR, "heads": el // HD, "b_q_heads": 0, "b_k_heads": el // HD,
                "sizes": {k: C_ROWS * KVC_LD for k in ("X", "B", "Y", "Z")} | {"P": (NORM_PAR + 2) * el}}

    out = {"c_knorm": k_norm()}
    for N in buckets:
        out[f"m{N}_ln"], out[f"m{N}_res"], out[f"m{N}_res1"] = ln(N), res(N), res_unit(N)
        out[f"m{N}_resf"] = res(N, ONE_LD)
        out[f"m{N}_qk"] = qk(N)
        out[f"m{N}_qnorm"] = q_norm(N)
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role)."""
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: every attention's valid length."""
    return fx.head_slots(sets)


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what a request in a bucket can need. vl: T (self attention; a bucket takes the songs
    above the bucket below it, the smallest every song below it) and L (cross attention, 1..C_MAX)."""
    return {"vl": {N: sorted(set(ts) | set(range(1, C_MAX + 1))) for N, ts in fx.below_ranges(buckets).items()}}


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")
        print(fx.streams_line(bucket_streams([N])))
    print("sigmas", acestep_sigmas().tolist())

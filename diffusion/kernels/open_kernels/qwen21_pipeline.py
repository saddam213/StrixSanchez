r"""qwen21_pipeline: Qwen-Image 2.1 Turbo (Qwen/Qwen-Image-2.1-Turbo, the 8-step 7B; diffusers'
QwenImage21Transformer2DModel and QwenImage21Pipeline are the reference) text-to-image on the NPU -- the
schedule of a token bucket (text encoder, the text tokens' pass through the blocks, the denoising steps),
the weight packing, the parameter buffers and the stream specs, on the kernel sets klein_pipeline.py runs on.
The VAE is qwen21_vae.py's configuration. Read flux3_pipeline, krea2_pipeline and moss_pipeline first.

The transformer: hidden 4096 = 32 heads of 128, 32 single-stream blocks over [text | image], no biases:
    n = LN(x) (1 + scale1)                                   (LayerNorm without affine, eps 1e-6)
    x += tanh(gate1) * o(attn(n))                            attn: q / k RMSNorm per head (weights), RoPE
    n = LN(x) (1 + scale2)
    x += tanh(gate2) * out(silu(gate_layer(n)) * proj(n))   (MLP 12288)
One modulation for every block: (scale1, gate1, scale2, gate2) = modulation(silu(temb)); the final norm
LN(x) (1 + norm_out.linear(silu(temb))), then proj_out (4096 -> 64). temb = linear_2(silu(linear_1(cos |
sin of 1000 t f_i))), f_i = exp(-ln(1e4) i / 128), t = bf16(bf16(sigma * 1000) / 1000).

Block-causal attention ("causal_condition"): the text is causal and modulated at t = 0, the image attends
to all the text and to itself. So the text's pass through the blocks does not depend on the step or the
image: it runs once per image in the text phase, and each block's text keys and values are kept (QKVT<j>,
as the pipeline's KV cache). A step runs the image rows only: per block the text k | v are copied into
the joint buffer's rows 0..511 and the image's queries attend to [text 512 | image N] (dit_fa's cross
form, lk = 512 + N; valid length 512 + T and the key gap [L, 512), the text window's padding).

RoPE (dit_ew EW_ROPE=qwen21): interleaved pairs, axes frame (pairs 0-7, f = 1e4^(-k / 8)), height (8-35)
and width (36-63, f = 1e4^(-k / 28)). The model's positions: text token p at (p, p, p), the image's (h, w)
of an H x W grid at (L, h - ceil(H / 2), w - ceil(W / 2)); each axis shifted (attention sees differences):
text (p, p + ceil(H / 2), p + ceil(W / 2)) in the text phase ("qwen21_text"), image (L, h, w) in the
steps ("qwen21_image").

Text. The pipeline's template: PROMPT_PREFIX + prompt (one string) + the suffix's 5 tokens; Qwen3-VL-8B's
language model (36 layers, hidden 4096, GQA 32 / 8, RoPE theta 5e6; mRoPE with equal components is 1-D)
to the last layer's output BEFORE the final norm; the system part's 14 tokens are dropped after the
encoder: the text is encoder rows 14..n-1, L = n - 14 rows (<= 498). Then txt_in: zero-centred RMSNorm
(the weight + 1), in_layer, tanh GELU (dit_ew's erf GELU, within 3e-4), out_layer -> XTX [512, 4096].

Per image, in dispatch order:
    text     the encoder (36 layers) -> CTX; txt_in -> XTX; 32 blocks over XTX's 512 rows at t = 0 (the
             last one to its q / k only): each block's q | k | v -> QKVT<j>
    step s   x_emb: LAT -> X; norm1; 32 blocks over the image rows (k | v of the text copied in before the
             attention); the final norm; proj_out -> V; euler LAT += dt_s V
    (the VAE is its own configuration: qwen21_vae.py)

Sizes are multiples of 32 px (the pipeline floors to them): the grid is even both ways.

LAT rows: [64 values | zeros], 128 apart: token (h, w) row-major, channel c (the pipeline's plain
flatten). The VAE configuration applies latents_std / latents_mean.

Modulation is the host's (MOD, qwen21_mod_params, from transformer_host.bin): per step one 6-vector slot per run
[slack, v1, v2(, v3), slack, pad], the runs MOD_RUNS: the text's at t = 0 ("tln", "ta", "tf") and the
image's ("ln", "a", "f", "fl"), the gates as tanh(gate). The text phase reads step 0's text runs.
"""

from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "Qwen-Image-2.1-Turbo-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)

# ---------------------------------------------------------------------------- shape

H = 4096                                     # transformer hidden = dit_ew's row element
EL = H
HEADS, HD = 32, 128
QKV_LD = 3 * H                               # a fused row [q | k | v]
MLP = 12288
FF_N = 2 * MLP                               # ffin: SwiGLU tiles of [gate_layer | proj]
N_LAYERS = 32
L_TXT = 512                                  # the text window of the joint sequence
LAT_CH, LAT_LD = 64, 128                     # a token's values, the row
V_LD = 1024                                  # proj_out's N: 64 real columns
EULER_ROWS = EL // 128                       # tokens per euler element (32)
SAMPLE_SIGMAS = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)
STEPS = len(SAMPLE_SIGMAS)
T_DIM = 256
SIZE_STEP = 32                               # px: the latent grid is even both ways

# The text encoder: Qwen3-VL-8B's language model (Qwen3-8B's shape), to the last layer, before the norm.
TE_LAYERS, TE_HID, TE_PAD, TE_Q, TE_KV, TE_MLP = 36, 4096, 4096, 4096, 1024, 12288
TE_HEADS, TE_KV_HEADS = TE_Q // HD, TE_KV // HD
TE_QKV_LD = 2 * EL                           # QT rows: [q 4096 | k 1024, v 1024, pad 2048], two elements
TE_THETA = 5e6
TE_PREFIX = "model.language_model."         # Qwen3VLForConditionalGeneration's keys
TE_ROWS = 512
PAD_ID = 151643
SYS_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_PREFIX = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n"
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
PREFIX_TOKENS = 14                           # the system message's tokens: dropped after the encoder
SUFFIX_IDS = (151645, 198, 151644, 77091, 198)
MAX_PROMPT = TE_ROWS - len(SUFFIX_IDS)       # the prefix and the prompt, together
CTX_ROWS = TE_ROWS + 16                      # txt_in reads rows 14..525

# klein_pipeline's text encoder helpers read its active shape: this encoder's, while they run
TE_SHAPE = kp.Shape(H=H, MLP=MLP, HEADS=HEADS, HD=HD, N_DBL=0, N_SGL=0, L_TXT=L_TXT, PATCH_PX=16,
                    LAT_CH=LAT_CH, TE_LAYERS=TE_LAYERS, TE_HID=TE_HID, TE_PAD=TE_PAD, TE_Q=TE_Q, TE_KV=TE_KV,
                    TE_MLP=TE_MLP, TAPS=(TE_LAYERS,), CTX_LD=TE_HID, STEPS=STEPS, family=FAMILY)

# The dit_ew build this model's streams need.
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "qwen21"}

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads).
from flex_plan import (  # noqa: E402  (the probe values most families share)
    VL_PROBE,
    CP_BASE, CP_PROBE,                       # dit_ew qk (image rows): n_txt, L
    GL_BASE, GL_PROBE,                       # dit_fa (DF_GAP): gap_lo, L
)
GW_BASE, GW_PROBE = 4, 78                    # dit_ew qk: grid_w (even)
NI_BASE, NI_PROBE = 16, 80                   # dit_ew qk (text rows): n_img
QKT_HEADS = {"gw": "grid_w", "ni": "image"}
QKI_HEADS = {"gw": "grid_w", "cp": "text"}

HEAD_VALUES = {
    "te_tokens": "n = the prefix, the prompt and the suffix's tokens (<= 512)",
    "text": "L = n - 14: the text rows",
    "image": "T, the image's tokens",
    "text_rows+image": "512 + T",
    "grid_w": "the image's width in tokens (px / 16)",
}

# ---------------------------------------------------------------------------- modulation

# (run, (vector names)): an ln run is (shift, scale), a res run (gate, shift, scale); "zero" is a zero
# shift, the gates are tanh(gate), the scales raw (dit_ew stores bf16(1 + scale) for a LayerNorm)
MOD_RUNS = [
    ("tln", ("zero", "s1_0")), ("ta", ("g1_0", "zero", "s2_0")), ("tf", ("g2_0", "zero", "s1_0")),
    ("ln", ("zero", "s1")), ("a", ("g1", "zero", "s2")), ("f", ("g2", "zero", "s1")), ("fl", ("g2", "zero", "so")),
]
RUN_INDEX = {name: i for i, (name, _) in enumerate(MOD_RUNS)}
MOD_SLOT = 6 * EL * 2                        # bytes
MOD_STEP = len(MOD_RUNS) * MOD_SLOT          # bytes per step
DT_SLOT = kp.DT_SLOT * EL * 2                # bytes


@contextmanager
def te_shape():
    """klein_pipeline's active shape set to this text encoder's for the duration."""
    previous = kp.set_shape(TE_SHAPE)
    try:
        yield
    finally:
        kp.set_shape(previous)


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens
bf = fx.bf                                   # float32 of bf16(x), round to nearest even


# ---------------------------------------------------------------------------- host setup

def token_ids(tokenizer, prompt: str) -> tuple[np.ndarray, int]:
    """(ids [512] padded with <|endoftext|>, n): PROMPT_PREFIX + prompt tokenized as one string (an empty
    prompt is " ", as the pipeline makes it), cut to leave room for the suffix, then the suffix ids."""
    ids = tokenizer.encode(PROMPT_PREFIX + (prompt or " "), add_special_tokens=False).ids
    ids = list(ids[:MAX_PROMPT]) + list(SUFFIX_IDS)
    out = np.full(TE_ROWS, PAD_ID, np.int64)
    out[:len(ids)] = ids
    return out, len(ids)


def qwen21_sigmas(steps: int = STEPS) -> np.ndarray:
    """The pipeline's sigmas, terminal 0 appended (float32): its sample_sigmas for 8 steps; for another
    count the pipeline's own fallback, linspace(1, 1 / steps, steps) (the scheduler's shift is 1)."""
    s = np.array(SAMPLE_SIGMAS, np.float32) if steps == STEPS else \
        np.linspace(1.0, 1.0 / steps, steps).astype(np.float32)
    return np.append(s, np.float32(0)).astype(np.float32)


def sigmas_dynamic(steps: int, tokens: int, shift, terminal: float) -> np.ndarray:
    """The base checkpoint's sigmas (Qwen-Image-2.1, no sample_sigmas), terminal 0 appended (float32), as
    FlowMatchEulerDiscreteScheduler computes them: linspace(1, 1 / steps, steps) through the exponential shift at
    mu = calculate_shift(tokens, *shift) (shift = [base_seq, max_seq, base_shift, max_shift] of its
    scheduler_config.json), then stretched so the last is `terminal` (shift_terminal); numpy's float32 throughout
    (diffusion/image/qwen21.hpp dynamic_sigmas is this, bit for bit)."""
    base_seq, max_seq, base_shift, max_shift = shift
    m = (max_shift - base_shift) / (max_seq - base_seq)
    mu = tokens * m + (base_shift - m * base_seq)
    s = np.linspace(1.0, 1.0 / steps, steps).astype(np.float32)
    e = np.float32(math.exp(mu))
    s = (e / (e + (np.float32(1) / s - np.float32(1)))).astype(np.float32)
    one_minus = (np.float32(1) - s).astype(np.float32)
    s = (np.float32(1) - one_minus / (one_minus[-1] / np.float32(1 - terminal))).astype(np.float32)
    return np.append(s, np.float32(0)).astype(np.float32)


def model_time(sig) -> np.ndarray:
    """The transformer's timestep: bf16(bf16(float32(sigma * 1000)) / 1000) (the denoise loop casts the
    scheduler's timestep to the latents' bf16 and divides by 1000 in bf16), as float32."""
    t = bf(np.asarray(sig, np.float32) * np.float32(1000))
    return bf(t / np.float32(1000))


def time_features(t: np.ndarray) -> np.ndarray:
    """bf16(cos | sin of float32(1000 t) f_i), f_i = exp(-ln(1e4) i / 128) in float32."""
    half = T_DIM // 2
    freqs = np.exp(np.float32(-math.log(10000)) * np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)
    ang = (np.float32(1000) * np.asarray(t, np.float32))[:, None] * freqs[None, :]
    return bf(np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32))


silu = fx.silu


def mod_vectors(get, sig: np.ndarray, steps: int | None = None) -> dict[str, np.ndarray]:
    """{name: float32 [steps, 4096]} of MOD_RUNS' vectors (bf16 values; the gates already tanh)."""
    steps = len(sig) - 1 if steps is None else steps
    t = np.concatenate([model_time(sig[:steps]), np.zeros(1, np.float32)])       # the last row: t = 0
    p = "time_text_embed.timestep_embedder."
    temb = bf(bf(silu(bf(time_features(t) @ get(p + "linear_1.weight").T))) @ get(p + "linear_2.weight").T)
    act = bf(silu(temb))
    mod = bf(act @ get("modulation.1.weight").T)
    so = bf(act @ get("norm_out.linear.weight").T)
    s1, g1, s2, g2 = (mod[:, i * H:(i + 1) * H] for i in range(4))
    g1, g2 = bf(np.tanh(g1)), bf(np.tanh(g2))
    out = {"s1": s1[:steps], "g1": g1[:steps], "s2": s2[:steps], "g2": g2[:steps], "so": so[:steps],
           "zero": np.zeros((steps, H), np.float32)}
    for n, v in (("s1_0", s1), ("g1_0", g1), ("s2_0", s2), ("g2_0", g2)):
        out[n] = np.repeat(v[-1:], steps, 0)
    return out


def qwen21_mod_params(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MOD for the steps of `sig` (qwen21_sigmas): bf16 [steps * MOD_STEP / 2]."""
    steps = len(sig) - 1 if steps is None else steps
    v = mod_vectors(get, sig, steps)
    out = np.zeros((steps, len(MOD_RUNS), 6, EL), bfloat16)
    for r, (_, names) in enumerate(MOD_RUNS):
        for j, n in enumerate(names):
            out[:, r, 1 + j] = v[n].astype(bfloat16)
    return out.reshape(-1)


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_{s+1} - sigma_s as fp32 at its slot's second vector."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2)


def host_weight_names() -> list[str]:
    """transformer_host.bin: what qwen21_mod_params reads (bf16 as the checkpoint has them)."""
    p = "time_text_embed.timestep_embedder."
    return [p + "linear_1.weight", p + "linear_2.weight", "modulation.1.weight", "norm_out.linear.weight"]


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer."""
    sw = kp._pack().interleave_swiglu
    specs = {
        "x_emb": (512, H, lambda g: _grid(g("img_in.weight").T, 512, H)),
        "ti.l1": (H, H, lambda g: g("txt_in.in_layer.weight").T.copy()),
        "ti.l2": (H, H, lambda g: g("txt_in.out_layer.weight").T.copy()),
        "final": (H, V_LD, lambda g: _grid(g("proj_out.weight").T, H, V_LD)),
    }
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}."
        specs |= {
            f"l{j}.qkv": (H, QKV_LD, lambda g, p=p: np.concatenate([g(p + f"attn.to_{c}.weight") for c in "qkv"]).T),
            f"l{j}.o": (H, H, lambda g, p=p: g(p + "attn.to_out.0.weight").T.copy()),
            # silu(gate_layer x) * proj x
            f"l{j}.ffin": (H, FF_N, lambda g, p=p: sw(np.concatenate(
                [g(p + "img_mlp.gate_layer.weight"), g(p + "img_mlp.proj.weight")]).T)),
            f"l{j}.ffout": (MLP, H, lambda g, p=p: g(p + "img_mlp.out.weight").T.copy()),
        }
    return specs


def te_getter(get):
    """klein's text encoder names (model.layers.N...) on Qwen3VLForConditionalGeneration's."""
    return lambda name: get(name.replace("model.", TE_PREFIX, 1))


def te_weight_specs() -> dict[str, tuple]:
    """The text encoder's GEMM weights (layers 0-35, o_proj / down_proj at 4096); get is te_getter's."""
    with te_shape():
        return kp.te_weight_specs(TE_LAYERS, TE_PAD)


# ---------------------------------------------------------------------------- parameters

def param_slots() -> list[tuple[str, int]]:
    """The static runs: every block's qk block, txt_in's norm, a zero dt, the text encoder's."""
    slots = [(f"qk_l{j}", 5) for j in range(N_LAYERS)] + [("ti_norm", 3), ("zero", 3)]
    return slots + kp.te_param_slots(TE_LAYERS, TE_LAYERS)


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def ew_params():
    """dit_ew's parameter builders at EL 4096 (make_test.py reads EW_EL when it is loaded)."""
    return fx.ew_params(EL)


def fill_params(get_dit, get_te) -> np.ndarray:
    """PARAMS contents (bf16): q / k norm weights with Qwen-Image 2.1's RoPE tables, txt_in's norm (its
    zero-centred weight + 1), a zero dt, the text encoder's (Qwen tables at theta 5e6). get_te is
    te_getter's."""
    ewp = ew_params()
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, norm_vec = kp.param_writer(table, out, EL)
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}.attn."
        put(f"qk_l{j}", ewp.qwen21_qk_params(get_dit(p + "norm_q.weight"), get_dit(p + "norm_k.weight")))
    put("ti_norm", norm_vec(1.0 + get_dit("txt_in.text_norm.weight")))
    put("zero", np.zeros(EL, bfloat16))
    with te_shape():
        kp.fill_te_params(put, norm_vec, ewp, get_te, TE_LAYERS, TE_LAYERS,
                          qk_params=lambda wq, wk: ewp.qwen_qk_params(wq, wk, TE_THETA))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024) -> fx.ZPlan:
    """A token bucket: the text phase and `steps` steps over `tokens` image rows (a multiple of 512), no VAE.
    An op that takes runtime parameters has "heads": {slot: HEAD_VALUES name}."""
    N, M = tokens, tokens + L_TXT
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "XT": TE_ROWS * TE_PAD, "ZT": TE_ROWS * TE_PAD, "QT": TE_ROWS * TE_QKV_LD, "OT": TE_ROWS * TE_Q,
        "AT": TE_ROWS * TE_PAD, "GT": TE_ROWS * 2 * TE_MLP, "CTX": CTX_ROWS * TE_HID,
        "ZI": L_TXT * H, "G1": L_TXT * H, "XTX": L_TXT * H, "ZTX": L_TXT * H, "OTX": L_TXT * H, "ATX": L_TXT * H,
        "FFT": L_TXT * FF_N,
        **{f"QKVT{j}": L_TXT * QKV_LD for j in range(N_LAYERS)},
        "X": N * H, "Zn": N * H, "QKV": M * QKV_LD, "O": N * H, "AO": N * H, "FF": N * FF_N,
        "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, op, gemm, ew = rec.whole, rec.rows, rec.op, rec.gemm, rec.ew

    def par(name):
        # the encoder's last layer is tapped before its norm: the tap's normed output is not read
        return rec.par("te0_in" if name == f"te{TE_LAYERS}_in" else name)

    def mod(s, run):
        r = RUN_INDEX[run]
        return ("buf", "MOD", s * MOD_STEP + r * MOD_SLOT, (len(MOD_RUNS[r][1]) + 2) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    # -- text encoder (once per image), the last layer's output -> CTX
    rec.phase = "text"
    kp.text_encoder_ops(gemm, ew, op, whole, par, TE_LAYERS, (TE_LAYERS,))
    for o in ops:
        if o["stream"] == "te_attn":
            o["heads"] = {"vl": "te_tokens"}

    # -- txt_in over the text rows (encoder rows 14..525) -> XTX
    ew("ti_rms", rows("CTX", TE_HID, PREFIX_TOKENS, L_TXT), None, par("ti_norm"), whole("ZI"), None, "txt_in norm")
    gemm("te_o", whole("ZI"), "ti.l1", whole("G1"), "txt_in.in_layer")
    ew("ti_gelu", whole("G1"), None, None, whole("G1"), None, "txt_in GELU")
    gemm("te_o", whole("G1"), "ti.l2", whole("XTX"), "txt_in.out_layer")

    # -- the text's pass through the blocks at t = 0: each block's q | k | v -> QKVT<j>
    XTX, ZTX, OTX, ATX, FFT = (whole(n) for n in ("XTX", "ZTX", "OTX", "ATX", "FFT"))
    ew("m512_ln", XTX, None, mod(0, "tln"), ZTX, None, "text l0 norm1")
    for j in range(N_LAYERS):
        qkvt = whole(f"QKVT{j}")
        gemm("m512_qkv", ZTX, f"l{j}.qkv", qkvt, f"text l{j} q|k|v")
        ew("m512_qkt", qkvt, qkvt, par(f"qk_l{j}"), qkvt, qkvt, f"text l{j} q / k norm + rope", QKT_HEADS)
        if j == N_LAYERS - 1:                    # the last block's text output is not read
            break
        op("fa", "m512_tattn", [qkvt] * 3 + [OTX], f"text l{j} attention (causal)", {"vl": "text"})
        gemm("te_o", OTX, f"l{j}.o", ATX)
        ew("m512_res", XTX, ATX, mod(0, "ta"), ZTX, XTX, f"text l{j} residual + norm2")
        gemm("te_gu", ZTX, f"l{j}.ffin", FFT)
        gemm("te_down", FFT, f"l{j}.ffout", ATX)
        ew("m512_res", XTX, ATX, mod(0, "tf"), ZTX, XTX, f"text l{j} residual + l{j + 1} norm1")

    # -- denoising steps: the image rows
    X, Zn, QKV, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKV", "O", "AO", "FF"))
    qi = rows("QKV", QKV_LD, L_TXT, N)
    attn_heads = {"vl": "text_rows+image", "gl": "text"}
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", X, "img_in")
        ew(f"m{N}_ln", X, None, mod(s, "ln"), Zn, None, "l0 norm1")
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            gemm(f"m{N}_qkv", Zn, f"l{j}.qkv", qi, f"l{j} q|k|v")
            ew("m512_kvcopy", whole(f"QKVT{j}"), whole(f"QKVT{j}"), par("zero"), rows("QKV", QKV_LD, 0, L_TXT), None,
               f"l{j} the text's k | v -> QKV")
            ew(f"m{N}_qki", qi, qi, par(f"qk_l{j}"), qi, qi, f"l{j} q / k norm + rope", QKI_HEADS)
            op("fa", f"m{N}_attn", [qi, QKV, QKV, O], f"l{j} attention", attn_heads)
            gemm(f"m{N}_o", O, f"l{j}.o", AO)
            ew(f"m{N}_res", X, AO, mod(s, "a"), Zn, X, f"l{j} residual + norm2")
            gemm(f"m{N}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{N}_ffout", FF, f"l{j}.ffout", AO)
            ew(f"m{N}_res", X, AO, mod(s, "fl" if last else "f"), Zn, X,
               f"l{j} residual + " + ("norm_out" if last else f"l{j + 1} norm1"))
        gemm(f"m{N}_final", Zn, "final", rows("V", V_LD, 0, N), "proj_out")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


# ---------------------------------------------------------------------------- edits

EDIT_NOTES = r"""An edit's configuration e<K> (edit_plan, edit_rows): K = N + r, N image rows (a multiple of 512, at most
EDIT_IMAGE_ROWS) and r <= MAX_REFS references, R = r N reference rows. The references have the image's size (the
host resizes them): the pipeline with image=[r pictures] at output_resolution = the image's side. A configuration
serves r or fewer references (the reference count is a head). Per image, in dispatch order:

    text     Qwen3-VL's language model over S = te_rows(R) rows (edit_prompt_ids): TE_LEAD rows (the system message,
             "user\n<image1><|vision_start|>"), each picture's V = T / 4 vision rows (qwen21_vision.hpp's merger rows,
             which the host writes into XT in place of the <|image_pad|> embeddings) and TE_GAP rows after each but
             the last ("<|vision_end|> <imageK><|vision_start|>"), "<|vision_end|>", the prompt, the suffix; causal,
             valid length the tokens. qk "qwen_vl" (Qwen3-VL's interleaved MRoPE, positions < 1024: PARAME's
             tables); after layers 0, 1 and 2 the deepstack rows DS0-2 (the host's, zero but at the vision rows) are
             added to the residual (euler dt 1, PARAME "one"). The last layer's output -> CTX; txt_in over rows 14..
             -> XTI (S rows).
    refs     x_emb over LATR (R rows; the references' latents in its last rT rows, as the engine writes them) -> XR.
    host     host_ops "qwen21_prefix": the prefix XP (P = prefix_rows(R) rows), the transformer's text and reference
             rows in the model's order: EDIT_LEAD text rows (XTI 0..7), each reference's T rows (XR) with EDIT_GAP
             text rows after each but the last, then the rest of the text; Lp = edit_prefix_rows() rows, zeros after.
    prefix   the 32 blocks over XP at t = 0 (MOD step 0's text runs), each block's q | k | v into rows 0..P-1 of its
             own joint buffer QKV<j> (P + N rows), the last block to its q / k only: the pipeline's KV cache. qk
             "qwen21_prefix" (make_test.py qwen21_prefix_positions); attention block-causal (dit_fa causal 2: keys up to
             the row, and a reference row every key of its own reference; valid length Lp).
    step s   as text to image over the image's N rows, each block's q | k | v into rows P.. of QKV<j>; the image's
             queries attend to [prefix | image] (dit_fa's cross form, lk = P + N; valid length P + T, key gap [Lp, P));
             qk "qwen21_image" at the frame position after the prefix (make_test.py qwen21_edit_frame).

Positions stay under 1024 (the tables' reach): the engine refuses an edit whose prompt and references would pass it.
The text-to-image streams and schedules are untouched: an edit adds streams (the text pass at S rows, the prefix at P
rows where no bucket has them, the attention forms, the two qk modes) and buffers (PARAME, DS0-2, LATR, XR, XTI, the
prefix's, QKV<j>)."""

MAX_REFS = 3
EDIT_IMAGE_ROWS = 4096                       # an edit's image rows at most: the largest image (1 MP)
TE_LEAD, TE_GAP = 22, 6                      # make_test.py QWEN_VL_LEAD / QWEN_VL_GAP (ew.cc qwen_vl_rope_token)
EDIT_LEAD, EDIT_GAP = 8, 6                   # make_test.py QWEN21_EDIT_LEAD / GAP (ew.cc mode 15, fa_dit.cc causal 2)
assert TE_LEAD == PREFIX_TOKENS + EDIT_LEAD
# The edit template's ids (QwenImage21Pipeline.prompt_template_ti2i): the system message and "user\n<image1>
# <|vision_start|>"; between two pictures "<|vision_end|> <imageK><|vision_start|>" (K's digit at EDIT_DIGIT[0]: id
# EDIT_DIGIT[1] + K, "<image2>" 17); after the last "<|vision_end|>"; then the prompt tokenized alone and SUFFIX_IDS.
EDIT_PREFIX_IDS = (151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198,
                   151644, 872, 198, 27, 1805, 16, 29, 151652)
EDIT_BETWEEN_IDS = (151653, 366, 1805, 17, 29, 151652)
EDIT_DIGIT = (3, 15)
EDIT_AFTER_IDS = (151653,)
IMAGE_PAD_ID = 151655
# the vision tower's weights (qwen21_vision.hpp): Qwen's mmproj GGUF of Qwen3-VL-8B-Instruct, whose tensors are Qwen-Image
# 2.1's text_encoder visual.* (Q8_0); not in the model folder: Amuse's stable-diffusion.cpp entry downloads it, and
# model.config records it as optional (bundle.json "edit_refs" "vision")
VISION_FILE = "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
MAX_POSITION = 1023                          # the RoPE tables' reach
assert len(EDIT_PREFIX_IDS) == TE_LEAD and len(EDIT_BETWEEN_IDS) == TE_GAP
DEFAULT_EDITS = tuple(N + r for N in DEFAULT_BUCKETS for r in range(1, MAX_REFS + 1))

# runtime parameters of the edit streams
GH_BASE, GH_PROBE = 19, 85                   # dit_fa (DF_GAP): gap_hi (the band's reference count with causal 2)
TE_QK_HEADS = {"ni": "vision_tokens", "gw": "vision_grid_w", "cp": "refs"}
PREFIX_QK_HEADS = {"ni": "image", "gw": "grid_w", "cp": "refs"}
PREFIX_ATTN_HEADS = {"vl": "edit_prefix", "gl": "image", "gh": "refs"}
EDIT_QKI_HEADS = {"gw": "grid_w", "cp": "edit_frame"}
EDIT_ATTN_HEADS = {"vl": "prefix_rows+image", "gl": "edit_prefix"}
EDIT_HEAD_VALUES = {
    "vision_tokens": "V = T / 4: a picture's vision rows in the text pass",
    "vision_grid_w": "the picture's merged grid width (px / 32)",
    "refs": "r, the references",
    "edit_prefix": "Lp: the prefix's rows in use (edit_prefix_rows)",
    "prefix_rows+image": "P + T",
    "edit_frame": "the image's frame position after the prefix (qwen21_edit_frame)",
}


def edit_rows(K: int) -> tuple[int, int, int]:
    """(N, R, r) of the edit configuration e<K>: K = N + r, N image rows, r references of N rows at most each."""
    N, r = K - K % 512, K % 512
    assert 0 < N <= EDIT_IMAGE_ROWS and 1 <= r <= MAX_REFS, K
    return N, r * N, r


def te_rows(R: int) -> int:
    """S: the text pass's rows, the template and prompt's 512 tokens at most and R / 4 vision rows (a multiple of 512)."""
    return -(-(L_TXT + R // 4) // 512) * 512


def prefix_rows(R: int) -> int:
    """P: the prefix's rows, the text's 498 at most (512 less the system message's) and the references' R."""
    return L_TXT + R


def vision_rows(R: int, r: int) -> int:
    """The text pass's rows from TE_LEAD on that the deepstack adds cover: the pictures' and the text between them, in
    whole 128-row blocks (the host's rows are zero past the last picture)."""
    return -(-(R // 4 + (r - 1) * TE_GAP) // 128) * 128


def edit_prompt_ids(prompt_ids, refs: int, vision_tokens: int) -> list[int]:
    """The text pass's ids: IMAGE_PAD_ID at the vision rows (the host writes them), the prompt's ids tokenized alone."""
    ids = list(EDIT_PREFIX_IDS)
    for k in range(refs):
        ids += [IMAGE_PAD_ID] * vision_tokens
        if k + 1 < refs:
            between = list(EDIT_BETWEEN_IDS)
            between[EDIT_DIGIT[0]] = EDIT_DIGIT[1] + k + 2
            ids += between
    return ids + list(EDIT_AFTER_IDS) + list(prompt_ids) + list(SUFFIX_IDS)


def edit_prefix_rows(te_tokens: int, refs: int, T: int) -> int:
    """Lp: the prefix's rows, the text pass's tokens less the system message's and each picture's T / 4 vision rows,
    plus each reference's T latent rows."""
    return te_tokens - PREFIX_TOKENS - refs * (T // 4) + refs * T


class EditPlan(fx.ZPlan):
    """An edit's plan: its key is e<K> (edit_rows: K = N + r)."""

    def __init__(self, *args, K: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = K
        self.N, self.R, self.r = edit_rows(K)

    @property
    def key(self) -> str:
        return f"e{self.K}"


def edit_param_slots() -> list[tuple[str, int]]:
    """PARAME: the text pass's qk runs (the long tables) and a dt of 1 (the deepstack adds)."""
    return [(f"te{l}_qkv", 5) for l in range(TE_LAYERS)] + [("one", 3)]


def edit_param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(edit_param_slots(), EL)


def fill_edit_params(get_te) -> np.ndarray:
    """PARAME contents (bf16): every text encoder layer's q / k norm weights with Qwen3-VL's tables to position 1023
    (theta 5e6), then a run whose dt (its second element's first fp32) is 1. get_te is te_getter's."""
    ewp = ew_params()
    table, total = edit_param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for l in range(TE_LAYERS):
        p = f"model.layers.{l}.self_attn."
        with te_shape():
            put(f"te{l}_qkv", ewp.qwen_qk_params(get_te(p + "q_norm.weight"), get_te(p + "k_norm.weight"), TE_THETA,
                                                 long=True))
    one = np.zeros(EL, bfloat16)
    one[:2] = np.array([1.0], np.float32).view(np.uint16).view(bfloat16)
    put("one", one)
    return out


def edit_plan(K: int, steps: int = STEPS) -> EditPlan:
    """The edit configuration e<K> (EDIT_NOTES): the text pass, the references, the prefix, `steps` steps."""
    N, R, r = edit_rows(K)
    S, P = te_rows(R), prefix_rows(R)
    VR = vision_rows(R, r)
    assert TE_LEAD + VR <= S
    Tp = EULER_ROWS * euler_elems(N)
    pl = EditPlan(0, steps, tokens=N, K=K)
    B = pl.buffers
    for n, nb in {
        "XT": S * TE_PAD, "ZT": S * TE_PAD, "QT": S * TE_QKV_LD, "OT": S * TE_Q, "AT": S * TE_PAD,
        "GT": S * 2 * TE_MLP, "CTX": (S + 16) * TE_HID, "DS0": S * TE_PAD, "DS1": S * TE_PAD, "DS2": S * TE_PAD,
        "ZI": S * H, "G1": S * H, "XTI": S * H, "LATR": R * LAT_LD + 512, "XR": R * H,
        "XP": P * H, "ZP": P * H, "OP": P * H, "AP": P * H, "FFP": P * FF_N,
        **{f"QKV{j}": (P + N) * QKV_LD for j in range(N_LAYERS)},
        "X": N * H, "Zn": N * H, "O": N * H, "AO": N * H, "FF": N * FF_N,
        "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    }.items():
        B[n] = nb * 2
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()
    pl.meta["edit_params"], B["PARAME"] = edit_param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, op, gemm, ew = rec.whole, rec.rows, rec.op, rec.gemm, rec.ew

    def par(name):
        return rec.par("te0_in" if name == f"te{TE_LAYERS}_in" else name)

    def pare(name):
        off, nb = pl.meta["edit_params"][name]
        return ("buf", "PARAME", off, nb)

    def mod(s, run):
        i = RUN_INDEX[run]
        return ("buf", "MOD", s * MOD_STEP + i * MOD_SLOT, (len(MOD_RUNS[i][1]) + 2) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    # -- the text pass: Qwen3-VL's language model over the prompt and the pictures' vision rows -> CTX
    rec.phase = "text"
    XT, ZT, QT, OT, AT, GT = (whole(n) for n in ("XT", "ZT", "QT", "OT", "AT", "GT"))
    ew(f"te{S}_rms", XT, None, par("te0_in"), ZT, None, "te0 input_layernorm")
    for l in range(TE_LAYERS):
        gemm(f"te{S}_qkv", ZT, f"te{l}.qkv", QT)
        ew(f"te{S}_qk", QT, QT, pare(f"te{l}_qkv"), QT, QT, f"te{l} q/k norm + MRoPE", TE_QK_HEADS)
        op("fa", f"te{S}_attn", [QT, QT, QT, OT], f"te{l} attention", {"vl": "te_tokens"})
        gemm(f"te{S}_o", OT, f"te{l}.o", AT)
        ew(f"te{S}_res_rms", XT, AT, par(f"te{l}_post"), ZT, XT, f"te{l} residual + post norm")
        gemm(f"te{S}_gu", ZT, f"te{l}.gu", GT)
        gemm(f"te{S}_down", GT, f"te{l}.down", AT)
        if l < 3:                                # the deepstack rows join the residual with the MLP's output
            v = rows("AT", TE_PAD, TE_LEAD, VR)
            ew(f"te{S}_ds", v, rows(f"DS{l}", TE_PAD, TE_LEAD, VR), pare("one"), v, None, f"te{l} + deepstack {l}")
        if l + 1 == TE_LAYERS:
            ew(f"te{S}_tap{TE_LAYERS}", XT, AT, par(f"te{TE_LAYERS}_in"), ZT, whole("CTX"),
               f"hidden state {TE_LAYERS} -> CTX")
        else:
            ew(f"te{S}_res_rms", XT, AT, par(f"te{l + 1}_in"), ZT, XT, f"te{l} residual + next norm")

    # -- txt_in over the text pass's rows (CTX rows 14..) -> XTI; the references' x_emb -> XR
    ew(f"m{S}_tirms", rows("CTX", TE_HID, PREFIX_TOKENS, S), None, par("ti_norm"), whole("ZI"), None, "txt_in norm")
    gemm(f"te{S}_o", whole("ZI"), "ti.l1", whole("G1"), "txt_in.in_layer")
    ew(f"m{S}_gelu", whole("G1"), None, None, whole("G1"), None, "txt_in GELU")
    gemm(f"te{S}_o", whole("G1"), "ti.l2", whole("XTI"), "txt_in.out_layer")
    gemm(f"m{R}_x_emb", whole("LATR"), "x_emb", whole("XR"), "img_in (references)")

    # -- the prefix (the host assembles XP first), its pass through the blocks at t = 0
    pl.meta["host_ops"] = [{"before_op": len(ops)}]
    XP, ZP, OP, AP, FFP = (whole(n) for n in ("XP", "ZP", "OP", "AP", "FFP"))
    ew(f"m{P}_ln", XP, None, mod(0, "tln"), ZP, None, "prefix l0 norm1")
    for j in range(N_LAYERS):
        qkvp = rows(f"QKV{j}", QKV_LD, 0, P)
        gemm(f"m{P}_qkv", ZP, f"l{j}.qkv", qkvp, f"prefix l{j} q|k|v")
        ew(f"m{P}_qkp", qkvp, qkvp, par(f"qk_l{j}"), qkvp, qkvp, f"prefix l{j} q / k norm + rope", PREFIX_QK_HEADS)
        if j == N_LAYERS - 1:                    # the last block's prefix output is not read
            break
        op("fa", f"b{P}_attn", [qkvp] * 3 + [OP], f"prefix l{j} attention (block-causal)", PREFIX_ATTN_HEADS)
        gemm(f"m{P}_o", OP, f"l{j}.o", AP)
        ew(f"m{P}_res", XP, AP, mod(0, "ta"), ZP, XP, f"prefix l{j} residual + norm2")
        gemm(f"m{P}_ffin", ZP, f"l{j}.ffin", FFP)
        gemm(f"m{P}_ffout", FFP, f"l{j}.ffout", AP)
        ew(f"m{P}_res", XP, AP, mod(0, "tf"), ZP, XP, f"prefix l{j} residual + l{j + 1} norm1")

    # -- denoising steps: the image rows, keys [prefix | image]
    X, Zn, O, AO, FF = (whole(n) for n in ("X", "Zn", "O", "AO", "FF"))
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", X, "img_in")
        ew(f"m{N}_ln", X, None, mod(s, "ln"), Zn, None, "l0 norm1")
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            qi = rows(f"QKV{j}", QKV_LD, P, N)
            gemm(f"m{N}_qkv", Zn, f"l{j}.qkv", qi, f"l{j} q|k|v")
            ew(f"m{N}_qki", qi, qi, par(f"qk_l{j}"), qi, qi, f"l{j} q / k norm + rope", EDIT_QKI_HEADS)
            op("fa", f"e{K}_attn", [qi, whole(f"QKV{j}"), whole(f"QKV{j}"), O], f"l{j} attention", EDIT_ATTN_HEADS)
            gemm(f"m{N}_o", O, f"l{j}.o", AO)
            ew(f"m{N}_res", X, AO, mod(s, "a"), Zn, X, f"l{j} residual + norm2")
            gemm(f"m{N}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{N}_ffout", FF, f"l{j}.ffout", AO)
            ew(f"m{N}_res", X, AO, mod(s, "fl" if last else "f"), Zn, X,
               f"l{j} residual + " + ("norm_out" if last else f"l{j + 1} norm1"))
        gemm(f"m{N}_final", Zn, "final", rows("V", V_LD, 0, N), "proj_out")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def edit_entries(pl: EditPlan, base: dict) -> dict:
    """What an edit's schedule adds to the bucket schedule `base` (EDIT_NOTES)."""
    S, P = te_rows(pl.R), prefix_rows(pl.R)
    return {
        "refs": pl.R,
        "init": base["init"] | {"PARAME": "params_edit.bin"},
        "inputs": base["inputs"] | {
            # the text pass: S rows of XT (edit_prompt_ids: the embeddings, the pictures' vision rows in place of
            # image_pad_id's), at most max_text_tokens of them text; DS0-2 rows the pictures' deepstack rows there
            "te_rows": S, "max_text_tokens": L_TXT,
            # the references' latents: rT rows at the END of LATR's R rows (LAT's row format)
            "reference_latents": "LATR", "reference_rows": pl.R, "max_refs": pl.r,
            "edit_text": {
                "prefix_ids": list(EDIT_PREFIX_IDS), "between_ids": list(EDIT_BETWEEN_IDS), "digit": list(EDIT_DIGIT),
                "after_ids": list(EDIT_AFTER_IDS), "image_pad_id": IMAGE_PAD_ID, "vision": "XT", "vision_ld": TE_PAD,
                "vision_dim": TE_HID, "deepstack": ["DS0", "DS1", "DS2"], "lead": TE_LEAD, "gap": TE_GAP,
                "max_position": MAX_POSITION,
            },
        },
        # before the prefix's first op: XP from XTI's text rows and XR's references (EDIT_NOTES "host")
        "host_ops": [h | {"action": "qwen21_prefix", "text": "XTI", "refs": "XR", "out": "XP", "row_elems": H,
                          "prefix_rows": P, "lead": EDIT_LEAD, "gap": EDIT_GAP, "system_tokens": PREFIX_TOKENS}
                     for h in pl.meta["host_ops"]],
        "head_values": base["head_values"] | EDIT_HEAD_VALUES,
    }


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format; an op with
    runtime parameters has a fifth element, its heads); an edit's with its entries (edit_entries)."""
    sch = _schedule(pl)
    return sch | (edit_entries(pl, sch) if isinstance(pl, EditPlan) else {})


def _schedule(pl: fx.ZPlan) -> dict:
    buffers = dict(pl.buffers)

    ops = fx.schedule_ops(pl)
    return {
        "model": "qwen21", "tokens": pl.tokens, "steps": pl.steps, "text_tokens": L_TXT,
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        "init": fx.step_init(pl),
        "ones": [],                                      # no bias anywhere
        "inputs": {
            # XT rows 0..n-1: the embeddings of PROMPT_PREFIX + prompt (one string, at most te_rows - 5
            # tokens) and the 5 suffix ids; rows n..511 <|endoftext|>
            "tokens": "XT", "token_row_elems": TE_PAD, "te_rows": TE_ROWS, "pad_id": PAD_ID,
            "prompt_prefix": PROMPT_PREFIX, "suffix_ids": list(SUFFIX_IDS), "prefix_tokens": PREFIX_TOKENS,
            "max_prompt_tokens": MAX_PROMPT, "latents": "LAT",
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# The VAE: Qwen-Image 2.1's own (qwen21_vae.py).
def plan_vae(R: int = 512) -> fx.ZPlan:
    import qwen21_vae as qv
    return qv.plan_vae(R)


def vae_schedule(pl: fx.ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    import qwen21_vae as qv
    return qv.vae_schedule(pl, table, index, weight_bytes, block_bytes)


# ---------------------------------------------------------------------------- streams

GAP0 = fx.GAP0                               # a DF_GAP set's stream without a key gap


def _te_gemms(S: int, prefix: str) -> dict[str, dict]:
    """The text encoder's GEMMs over S rows (named <prefix>qkv, o, gu, down)."""
    return {
        f"{prefix}qkv": dict(M=S, K=TE_HID, N=TE_Q + 2 * TE_KV,
                             layout={"ldc": TE_QKV_LD, "c_size": S * TE_QKV_LD}, role="text_encoder.qkv (ldc 8192)"),
        f"{prefix}o": dict(M=S, K=TE_Q, N=TE_PAD, role="text_encoder.o, txt_in, the text blocks' o"),
        f"{prefix}gu": dict(M=S, K=TE_HID, N=2 * TE_MLP, layout={"epi": {"first_cb": 0}},
                            role="text_encoder.gate_up, the text blocks' ffin"),
        f"{prefix}down": dict(M=S, K=TE_MLP, N=TE_PAD, layout={"a_gather": True},
                              role="text_encoder.down, the text blocks' ffout"),
    }


def _block_gemms(N: int) -> dict[str, dict]:
    """A block's GEMMs over N rows."""
    return {
        f"m{N}_qkv": dict(M=N, K=H, N=QKV_LD, role=f"block q|k|v, {N} rows"),
        f"m{N}_o": dict(M=N, K=H, N=H, role=f"block o, {N} rows"),
        f"m{N}_ffin": dict(M=N, K=H, N=FF_N, layout={"epi": {"first_cb": 0}}, role=f"block ffin, {N} rows"),
        f"m{N}_ffout": dict(M=N, K=MLP, N=H, layout={"a_gather": True}, role=f"block ffout, {N} rows"),
    }


def _x_emb(N: int) -> dict[str, dict]:
    return {f"m{N}_x_emb": dict(M=N, K=512, N=H, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                role="img_in (K 64 -> 512)")}


def gemm_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """The text phase's GEMMs are all 512 rows at 4096: the encoder's te_o / te_gu / te_down serve txt_in and
    the text blocks' o / ffin / ffout too. An edit's text pass runs them at S rows, its prefix the blocks' at P."""
    out = _te_gemms(TE_ROWS, "te_") | {"m512_qkv": dict(M=L_TXT, K=H, N=QKV_LD, role="the text blocks' q|k|v")}
    assert TE_MLP == MLP and TE_HID == H
    for N in buckets:
        out |= _x_emb(N) | _block_gemms(N)
        out[f"m{N}_final"] = dict(M=N, K=H, N=V_LD, role="proj_out (N 64 -> 1024)")
    for K in edits:
        N, R, _ = edit_rows(K)
        out |= _te_gemms(te_rows(R), f"te{te_rows(R)}_") | _x_emb(R) | _block_gemms(prefix_rows(R))
        out |= _x_emb(N) | _block_gemms(N)
        out[f"m{N}_final"] = dict(M=N, K=H, N=V_LD, role="proj_out (N 64 -> 1024)")
    return out


def fa_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """Every stream of the set carries its key gap (GAP0: none): the set is a DF_GAP build. An edit's prefix
    attention is causal 2 (block-causal), whose gap_lo / gap_hi are the reference's rows and count."""
    out = {
        "te_attn": dict(L=TE_ROWS, heads=TE_HEADS, kv_heads=TE_KV_HEADS, causal=1, valid_len=TE_ROWS,
                        layout=dict(qkv_ld=TE_QKV_LD, k_col=TE_Q, v_col=TE_Q + TE_KV, o_ld=TE_Q),
                        role="text_encoder.attention") | GAP0,
        "m512_tattn": dict(L=L_TXT, heads=HEADS, kv_heads=HEADS, causal=1, valid_len=L_TXT,
                           layout=dict(qkv_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                           role="the text blocks' attention (causal, keys < L)") | GAP0,
    }
    for N in buckets:
        out[f"m{N}_attn"] = dict(L=N, lk=L_TXT + N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                 layout=dict(q_ld=QKV_LD, k_ld=QKV_LD, v_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                                 gap_lo=GL_BASE, gap_hi=L_TXT,
                                 role="block attention: image queries, keys [text 512 | image] < 512 + T, not [L, 512)")
    for K in edits:
        N, R, _ = edit_rows(K)
        S, P = te_rows(R), prefix_rows(R)
        out[f"te{S}_attn"] = dict(L=S, heads=TE_HEADS, kv_heads=TE_KV_HEADS, causal=1, valid_len=S,
                                  layout=dict(qkv_ld=TE_QKV_LD, k_col=TE_Q, v_col=TE_Q + TE_KV, o_ld=TE_Q),
                                  role="an edit's text pass: text_encoder.attention") | GAP0
        out[f"b{P}_attn"] = dict(L=P, heads=HEADS, kv_heads=HEADS, causal=2, valid_len=P,
                                 layout=dict(qkv_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                                 gap_lo=GL_BASE, gap_hi=GH_BASE,
                                 role="an edit's prefix attention: block-causal (keys < Lp)")
        out[f"e{K}_attn"] = dict(L=N, lk=P + N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                 layout=dict(q_ld=QKV_LD, k_ld=QKV_LD, v_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                                 gap_lo=GL_BASE, gap_hi=P,
                                 role="an edit's block attention: image queries, keys [prefix P | image] < P + T, "
                                      "not [Lp, P)")
    return out


def _view(T, ld=H, off=0, E=1):
    return {"off": off, "ld": ld, "T": T, "E": E}


def _ln(T):
    return {"op": "ln_mod", "a": _view(T), "y": _view(T), "p_off": EL, "n_par": 2, "idx": {"shift": 0, "scale": 1},
            "sizes": {"X": T * H, "B": EL, "P": 4 * EL, "Y": T * H, "Z": EL}}


def _res(T):
    return {"op": "res_ln_mod", "a": _view(T), "b": _view(T), "y": _view(T), "z": _view(T), "p_off": EL, "n_par": 3,
            "idx": {"gate": 0, "shift": 1, "scale": 2},
            "sizes": {"X": T * H, "B": T * H, "P": 5 * EL, "Y": T * H, "Z": T * H}}


def _rms(T):
    return {"op": "ln_mod", "norm": "rms", "W": TE_HID, "a": _view(T), "y": _view(T), "p_off": EL, "n_par": 1,
            "idx": {"scale": 0}, "sizes": {"X": T * H, "B": EL, "P": 3 * EL, "Y": T * H, "Z": EL}}


def _qk(T, rope, **kw):
    """A qk spec over T rows of the fused [q | k | v] rows (QKV_LD)."""
    return {"op": "qk", "rope": rope, "a": _view(T, QKV_LD), "b": _view(T, QKV_LD, H), "y": _view(T, QKV_LD),
            "z": _view(T, QKV_LD, H), "p_off": EL, "n_par": 3, "tok0": 0, "heads": HEADS, "b_q_heads": 0,
            "b_k_heads": HEADS, "sizes": {k: T * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * EL}} | kw


def _te_ew(S: int) -> dict[str, dict]:
    """The text encoder's dit_ew specs over S rows (the last layer's output into CTX's S + 16 rows) and txt_in's."""
    el, view = EL, _view
    return {
        "te_rms": _rms(S),
        "te_res_rms": {"op": "res_ln_mod", "norm": "rms", "unit_gate": 1, "W": TE_HID, "a": view(S),
                       "b": view(S), "y": view(S), "z": view(S), "p_off": el, "n_par": 1,
                       "idx": {"scale": 0},
                       "sizes": {"X": S * H, "B": S * H, "P": 3 * el, "Y": S * H, "Z": S * H}},
        # Qwen3's q / k in a [q | k, v, pad] row of two elements: A = q (32 heads), B = k (8 heads), v copied
        "te_qk": {"op": "qk", "rope": "qwen", "a": view(S, TE_QKV_LD), "b": view(S, TE_QKV_LD, el),
                  "y": view(S, TE_QKV_LD), "z": view(S, TE_QKV_LD, el), "p_off": el, "n_par": 3,
                  "heads": TE_HEADS, "b_q_heads": 0, "b_k_heads": TE_KV_HEADS,
                  "sizes": {k: S * TE_QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}},
        # the last layer's output (hidden state 36, before the final norm) -> CTX rows 0..S-1
        f"te_tap{TE_LAYERS}": {"op": "res_ln_mod", "norm": "rms", "unit_gate": 1, "W": TE_HID, "a": view(S),
                               "b": view(S), "y": view(S), "z": view(S), "p_off": el, "n_par": 1,
                               "idx": {"scale": 0},
                               "sizes": {"X": S * H, "B": S * H, "P": 3 * el, "Y": S * H,
                                         "Z": (S + 16) * H}},
        "ti_rms": _rms(S) | {"sizes": {"X": S * H, "B": el, "P": 3 * el, "Y": S * H, "Z": el}},
        "ti_gelu": {"op": "gelu", "a": view(S), "y": view(S),
                    "sizes": {"X": S * H, "B": el, "P": el, "Y": S * H, "Z": el}},
    }


def ew_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """dit_ew specs at EL = 4096, EW_ROPE=qwen21 (EW_ENV)."""
    el, view = EL, _view
    assert TE_ROWS == L_TXT and CTX_ROWS == TE_ROWS + 16
    out = _te_ew(TE_ROWS) | {
        "m512_ln": _ln(L_TXT), "m512_res": _res(L_TXT),
        "m512_qkt": _qk(L_TXT, "qwen21_text", grid_w=GW_BASE, n_img=NI_BASE, n_txt=0),
        # the text's k | v (QKVT<j> columns 4096..12287) -> the joint buffer's rows 0..511: euler with dt 0
        "m512_kvcopy": {"op": "euler", "a": view(L_TXT, QKV_LD, H, 2), "b": view(L_TXT, QKV_LD, H, 2),
                        "y": view(L_TXT, QKV_LD, H, 2), "p_off": el, "n_par": 1,
                        "sizes": {"X": L_TXT * QKV_LD, "B": L_TXT * QKV_LD, "P": 3 * el, "Y": L_TXT * QKV_LD,
                                  "Z": el}},
    }
    for N in buckets:
        out |= _image_ew(N)
    for K in edits:
        out |= _edit_ew_streams(K)
    return out


def _image_ew(N: int) -> dict[str, dict]:
    return {f"m{N}_ln": _ln(N), f"m{N}_res": _res(N),
            f"m{N}_qki": _qk(N, "qwen21_image", grid_w=GW_BASE, n_txt=CP_BASE, n_img=0),
            f"m{N}_euler": fx.euler_stream(N, EL, LAT_LD, V_LD)}


def _edit_ew_streams(K: int) -> dict[str, dict]:
    """An edit's dit_ew specs: its text pass's at S rows (EDIT_NOTES), txt_in's, the prefix's at P rows, the image's."""
    N, R, r = edit_rows(K)
    S, P, VR = te_rows(R), prefix_rows(R), vision_rows(R, r)
    te = _te_ew(S)
    view = _view
    return {
        f"te{S}_rms": te["te_rms"], f"te{S}_res_rms": te["te_res_rms"],
        f"te{S}_qk": te["te_qk"] | {"rope": "qwen_vl", "grid_w": GW_BASE, "n_img": NI_BASE, "n_txt": CP_BASE},
        f"te{S}_tap{TE_LAYERS}": te[f"te_tap{TE_LAYERS}"],
        # the deepstack rows into the MLP's output, from TE_LEAD on: euler with dt 1
        f"te{S}_ds": {"op": "euler", "a": view(VR, TE_PAD), "b": view(VR, TE_PAD), "y": view(VR, TE_PAD),
                      "p_off": EL, "n_par": 1,
                      "sizes": {"X": VR * TE_PAD, "B": VR * TE_PAD, "P": 3 * EL, "Y": VR * TE_PAD, "Z": EL}},
        f"m{S}_tirms": te["ti_rms"], f"m{S}_gelu": te["ti_gelu"],
        f"m{P}_ln": _ln(P), f"m{P}_res": _res(P),
        f"m{P}_qkp": _qk(P, "qwen21_prefix", grid_w=GW_BASE, n_img=NI_BASE, n_txt=CP_BASE),
    } | _image_ew(N)


def bucket_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets and edit configurations (export_flex_kernels.bucket_streams' role)."""
    return {"gemm": gemm_streams(buckets, edits), "fa": fa_streams(buckets, edits), "ew": ew_streams(buckets, edits)}


def vae_streams(R: int = 512) -> dict[str, dict]:
    import qwen21_vae as qv
    return qv.vae_streams(R)


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: every attention's valid length, the step
    attention's key gap, the qk streams' grid width and image or text tokens."""
    out = {}
    for n, s in sets["fa"].items():
        out[("fa", n)] = {"vl": (s["valid_len"] or s.get("lk") or s["L"], VL_PROBE)}
        if s.get("gap_lo"):
            out[("fa", n)]["gl"] = (s["gap_lo"], GL_PROBE)
        if s.get("causal") == 2:                 # block-causal: gap_hi is the references' count
            out[("fa", n)]["gh"] = (s["gap_hi"], GH_PROBE)
    for n, s in sets["ew"].items():
        if s["op"] == "qk" and s.get("rope") == "qwen21_text":
            out[("ew", n)] = {"gw": (GW_BASE, GW_PROBE), "ni": (NI_BASE, NI_PROBE)}
        elif s["op"] == "qk" and s.get("rope") == "qwen21_image":
            out[("ew", n)] = {"gw": (GW_BASE, GW_PROBE), "cp": (CP_BASE, CP_PROBE)}
        elif s["op"] == "qk" and s.get("rope") in ("qwen_vl", "qwen21_prefix"):
            out[("ew", n)] = {"gw": (GW_BASE, GW_PROBE), "ni": (NI_BASE, NI_PROBE), "cp": (CP_BASE, CP_PROBE)}
    return out


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: vl: the encoder's tokens and the text rows (1..512) and 512 + T; gl / cp:
    the text rows; ni: the image's tokens (a multiple of 4: the grid is even); gw: the grid width (even)."""
    out = {"vl": {}, "gw": {}, "ni": {}, "cp": {}, "gl": {}}
    for N in buckets:
        image = [t for t in range(fx.first_token(N, buckets), N + 1) if t % 4 == 0]
        out["vl"][N] = sorted(set(range(1, TE_ROWS + 1)) | {L_TXT + t for t in image})
        out["gw"][N] = [w for w in range(grid_min, grid_max + 1) if w % 2 == 0]
        out["ni"][N] = image
        out["cp"][N] = out["gl"][N] = list(range(1, L_TXT + 1))
    return out


def edit_images(N: int) -> list[int]:
    """The image tokens an edit configuration of N image rows takes: above the bucket below it (256, 16 x 16, at the
    smallest), multiples of 4 (the grid is even)."""
    lo = 256 if N == DEFAULT_BUCKETS[0] else N - 512 + 4
    return [t for t in range(lo, N + 1) if t % 4 == 0]


def edit_grids(N: int, grid_min: int = 16, grid_max: int = 256) -> list[tuple[int, int]]:
    """(T, W) of the images an edit configuration of N image rows takes: grids even both ways, sides in [grid_min,
    grid_max] tokens."""
    return [(t, w) for t in edit_images(N) for w in range(grid_min, grid_max + 1, 2)
            if t % w == 0 and (t // w) % 2 == 0 and grid_min <= t // w <= grid_max]


def edit_config(edits: list[int], T: int, refs: int) -> int:
    """The configuration the engine runs an edit of a T-token image and `refs` references in (Engine::Impl::
    smallest_edit_config: the smallest key whose image rows and reference rows hold it), 0 when none."""
    fits = [K for K in edits if edit_rows(K)[0] >= T and edit_rows(K)[1] >= refs * T]
    return min(fits) if fits else 0


def edit_head_values(edits: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[str, list[int]]]:
    """{slot: {e<K>: [values]}}: what an edit can need in the configuration the engine runs it in (edit_config): an
    image of T tokens on a grid W wide, n references of its size, a prompt of 1 token or more. A text pass's tokens:
    the template, the prompt (the text 512 at most) and n T / 4 vision rows; the prefix: the text but the system
    message and n T rows; the frame after it: its text rows and n max(H, W); positions past MAX_POSITION are refused by
    the engine."""
    out = {s: {f"e{K}": set() for K in edits} for s in ("vl", "gl", "gh", "gw", "ni", "cp")}
    t_max = L_TXT - PREFIX_TOKENS                    # the text rows of the prefix, at most
    for N in sorted({edit_rows(K)[0] for K in edits}):
        for T, W in edit_grids(N, grid_min, grid_max):
            m = max(T // W, W)
            for n in range(1, MAX_REFS + 1):
                K = edit_config(edits, T, n)
                if not K or edit_rows(K)[0] != N:
                    continue
                k, (_, R, _) = f"e{K}", edit_rows(K)
                t_min = EDIT_LEAD + (n - 1) * EDIT_GAP + len(EDIT_AFTER_IDS) + 1 + len(SUFFIX_IDS)
                lp = range(t_min + n * T, t_max + n * T + 1)                            # edit_prefix
                out["vl"][k] |= set(range(PREFIX_TOKENS + t_min + n * (T // 4),
                                          min(te_rows(R), L_TXT + n * (T // 4)) + 1))   # te_tokens
                out["vl"][k] |= set(lp) | {prefix_rows(R) + T}                          # .., prefix_rows+image
                out["gl"][k] |= set(lp) | {T}                                           # .., image (the band)
                out["gh"][k].add(n)                                                     # refs (the band)
                out["gw"][k] |= {W, W // 2}                                             # grid_w, vision_grid_w
                out["ni"][k] |= {T, T // 4}                                             # image, vision_tokens
                out["cp"][k] |= {n} | set(range(t_min + n * m, min(MAX_POSITION, t_max + n * m) + 1))   # refs, frame
    return {s: {k: sorted(v) for k, v in d.items()} for s, d in out.items()}


def edit_info(K: int) -> dict:
    """flex_kernels.json's entry of e<K> beside its ELF and schedule (engine_impl.hpp edit_image_rows, edit_ref_rows)."""
    N, R, r = edit_rows(K)
    return {"image_rows": N, "ref_rows": R, "max_refs": r}


if __name__ == "__main__":
    edits = [int(a[1:]) for a in sys.argv[1:] if a.startswith("e")]
    for K in edits:
        pl = edit_plan(K)
        text = sum(1 for o in pl.ops if o["phase"] == "text")
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, text and prefix {text}")
        print(fx.streams_line(bucket_streams([], [K])))
    for N in [int(a) for a in sys.argv[1:] if not a.startswith("e")] or ([] if edits else [1024, 4096]):
        pl = plan(tokens=N)
        text = sum(1 for o in pl.ops if o["phase"] == "text")
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, text phase {text}")
        print(fx.streams_line(bucket_streams([N])))
    print("sigmas", qwen21_sigmas().tolist())

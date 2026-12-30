r"""zimage_pipeline: Z-Image Turbo text-to-image on the NPU -- the schedule of a token bucket
(text encoder, caption embedder and context refiner, the denoising steps), the VAE's own
configuration, the weight packing, the parameter buffers and the stream specs, on the
kernel sets klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew; dit_conv / vae_ew for the
VAE). What is generic comes from klein_pipeline; read that module first.

Z-Image (diffusers' ZImageTransformer2DModel): hidden 3840 = 30 heads of 128, one stream of
blocks -- 2 noise refiner blocks over the image tokens, 2 context refiner blocks over the
caption tokens, 30 main blocks over [image | caption] -- each
    x += gate_msa * RMSNorm(attn(RMSNorm(x) * scale_msa));  x += gate_mlp * RMSNorm(ff(RMSNorm(x) * scale_mlp))
with ff = w2(silu(w1 x) * w3 x), per-head RMSNorm of q and k and a 3-axis RoPE. The
context refiner is not modulated (scale = gate = 1) and has no timestep input.

Widths. dit_ew's row element is the hidden, 3840 (EW_EL=3840, EW_ROPE=zimage). dit_gemm
needs K % 512 and N % 1024, which 3840 is not, so every hidden-wide buffer has a row
stride of HP = 4096: 256 padding columns the GEMMs write as zeros (zero weight columns)
and read against zero weight rows, and that dit_ew / dit_fa never touch. The first of
them, column 3840, is where a bias lives: a buffer whose column 3840 is a constant 1 gives
the GEMM that reads it a bias in weight row 3840 (the VAE attention's QIN does the same).
The fused q|k|v row is [3840 q | 3840 k | 3840 v | 768 zeros] = 12288.

Rows. A bucket of N image tokens (a multiple of 512) runs images of T <= N tokens of any
grid. The caption is the prompt's P tokens and, as in diffusers, the learned cap_pad_token
in the rows that pad it to L, the next multiple of 32: those rows are ordinary caption
rows (positions P + 1 .. L; diffusers builds zero positions for them and then truncates
them away) that take part in every attention. The main blocks' sequence is [image T |
caption L | padding], M = N + 512 rows. The image is padded the same way, with
x_pad_token at position (0, 0, 0), to T32, the next multiple of 32: the image part is
[T tokens | T32 - T pad rows] and the caption starts at row T32. Attention does not depend
on the order given the RoPE ids (dit_ew qk: row g < T is image token (cap_pos, g / grid_w,
g % grid_w), rows T..T32-1 get the identity, the rows after are caption tokens (g - T32 +
1, 0, 0), cap_pos = L + 1), and one valid length masks the rest: T32 in the noise refiner,
L in the context refiner, T32 + L in the main blocks. Rows past the valid length are
computed and never read.

Per image, in dispatch order:

    text      Qwen3-4B layers 1-35 (klein's text encoder ops, 35 layers, no taps). The
              residual pass that finishes layer 35 applies the caption embedder's RMSNorm
              as its "next norm", so ZT holds RMSNorm(hidden_states[-2]) * w; cap_emb
              (bias through ZT's ones column) -> CAP; THE HOST writes cap_pad_token to
              CAP rows P..L-1; the 2 context refiner blocks over CAP's 512 rows (valid
              length L). CAP rows 0..L-1 are the refined caption
    step s    THE HOST rewrites LAT's pad rows T..T32-1 (zero values, 1.0 in the ones and
              the pad column); x_emb: LAT -> X rows 0..N-1 (bias through LAT's ones
              column, and a pad row embeds to x_pad_token through its pad column); the 2
              noise refiner blocks over them; then THE HOST copies CAP's first L rows to X
              at row T32 (and should clear X from row T32 + L to the end, which nothing
              else resets);
              one RMSNorm over all M rows; the 30 main blocks; the last one's residual op
              is the final layer's LayerNorm * (1 + scale) over the image rows; final
              (bias through Zn's ones column) -> V; euler LAT += dt_s V
    (the VAE is its own configuration, plan_vae: the engine decodes in 512 px tiles)

Modulation is the host's: scale and gate depend only on the timestep, so they are folded
into dit_ew parameter vectors (zimage_mod_params) and no kernel op is modulation-aware. A
modulated sublayer is two ops -- RMSNorm of its output times (norm2.weight * tanh(gate)),
then a unit-gate residual add with the NEXT sublayer's RMSNorm times (norm1.weight * (1 +
scale)) -- reading one vector each from MODZ, a per-step buffer whose views move by
MODZ_STEP bytes per step (klein's DT / MOD pattern, so the engine's stride logic holds).

Host inputs per image: XT (the prompt tokens' embedding rows, 4096 apart), te_attn's valid
length, LAT rows [64 latent values | 1.0 at column 64 | zeros] (128 apart; a token's value
(2 dy + dx) * 16 + c is channel c of latent pixel (2 y + dy, 2 x + dx)), the runtime
parameters of the ops (their "heads" in the schedule), the caption's pad rows and, in
every step, LAT's pad rows and the caption copy. Per step count: MODZ and DT. Once at
load: PARAMS, the ones columns of ZT and Zn.

LAT's pad column. x_embedder is a GEMM over a LAT row, so a row that must embed to a
constant needs a constant input: column LAT_PAD holds 1.0 in the pad rows and 0 elsewhere,
and its weight row is x_pad_token - bias, so [zeros | 1.0 | .. | 1.0] embeds to
x_pad_token. The Euler step runs over all rows and all 128 columns, adding dt * V: V is
zero past column 64 (the final layer's padded outputs), so neither constant column moves,
but a pad row's 64 values do (the final layer's output for that row), which is why the
host writes the pad rows again before every step. The column is 72, not 65, so that its
weights do not share a bfp16 block of 8 (one exponent) with the bias row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "Z-Image-Turbo-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)

# ---------------------------------------------------------------------------- shape

H = 3840                                     # transformer hidden = dit_ew's row element
EL = H
HP = 4096                                    # row stride of a hidden-wide buffer (dit_gemm K, N)
ONE_COL = H                                  # the padding column that holds a GEMM's constant 1
MLP = 10240                                  # int(dim / 3 * 8)
HEADS, HD = 30, 128
QKV_LD = 3 * HP                              # [q | k | v | zeros]: N % 1024
N_REFINER, N_LAYERS = 2, 30
L_CAP = 512                                  # caption rows (the pipeline's max_sequence_length)
CAP_HID = 2560                               # Qwen3-4B hidden_states[-2]
SEQ_MULTI = 32                               # transformer_z_image.SEQ_MULTI_OF
CAP_MAX = 512                                # prompt tokens in use (cap_pos <= 513 in ew.cc)
LAT_CH = 64                                  # a token's values: 16 channels x 2 x 2
LAT_LD = 128                                 # LAT row stride (dit_ew's euler steps 128 per token)
LAT_ONE = 64                                 # LAT's ones column: x_embedder's bias row
LAT_PAD = 72                                 # LAT's pad column: 1.0 in an image pad row (x_pad_token - bias)
V_LD = 1024                                  # final layer's N: 64 real columns
EULER_ROWS = EL // 128                       # tokens per euler element
STEPS = 8                                    # Turbo: 8 forwards
SHIFT = 3.0                                  # scheduler_config.json (static)
T_SCALE = 1000.0
ADALN_DIM = 256

# The text encoder is klein-4B's Qwen3-4B, run to layer 35 of 36 (hidden_states[-2]).
TE_LAYERS = 35
TE_HID, TE_Q, TE_KV, TE_MLP = 2560, 4096, 1024, 9728
TE_PAD = HP                                  # XT / ZT / AT row stride (te_o's and te_down's N)
QT_LD = 2 * EL                               # q|k|v (6144) in two dit_ew elements: 30 q heads, then 2 q + 8 k + 8 v

VAE_SCALING, VAE_SHIFT = 0.3611, 0.1159      # vae/config.json

# Blocks by tag, and where their weights are in the checkpoint.
CTX_BLOCKS = [f"cr{b}" for b in range(N_REFINER)]
MOD_BLOCKS = [f"nr{b}" for b in range(N_REFINER)] + [f"l{j}" for j in range(N_LAYERS)]
BLOCKS = CTX_BLOCKS + MOD_BLOCKS
X_EMB, FINAL = "all_x_embedder.2-1.", "all_final_layer.2-1."
NORMS = (("an1", "attention_norm1"), ("an2", "attention_norm2"), ("fn1", "ffn_norm1"), ("fn2", "ffn_norm2"))


def block_prefix(tag: str) -> str:
    for short, module in (("cr", "context_refiner."), ("nr", "noise_refiner."), ("l", "layers.")):
        if tag.startswith(short):
            return module + tag[len(short):] + "."
    raise KeyError(tag)


# MODZ, per step: for each modulated block four runs of ONE vector (slack, vector, slack),
# then the final layer's run of two (slack, shift = 0, scale, slack). A view must start on
# a 4 KiB page and a 3840 vector is 7680 bytes, so a run sits in a page-aligned slot.
#   a1 = attention_norm1.weight * (1 + scale_msa)     g1 = attention_norm2.weight * tanh(gate_msa)
#   a2 = ffn_norm1.weight * (1 + scale_mlp)           g2 = ffn_norm2.weight * tanh(gate_mlp)
MOD_RUNS = ("a1", "g1", "a2", "g2")
MOD_SLOT = 24576                             # bytes: 3 vectors (23040), page-aligned
FIN_SLOT = 32768                             # bytes: 4 vectors (30720), page-aligned
FIN_OFF = len(MOD_BLOCKS) * len(MOD_RUNS) * MOD_SLOT
MODZ_STEP = FIN_OFF + FIN_SLOT               # bytes per step
DT_SLOT = 24576                              # bytes: slack, dt, slack (the size of klein's slot)

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads),
# as the base value a stream is built with and the value of its probe build.
from flex_plan import CP_BASE, GW_BASE, NI_BASE  # noqa: E402  (the qk streams' base values; head_slots)
QK_HEADS = {"gw": "grid_w", "ni": "image", "cp": "cap_pos"}

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported).
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "zimage"}


euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens
bucket_key = fx.bucket_key


def image_rows(tokens: int) -> int:
    """T32: the image's tokens and the x_pad_token rows that pad them to 32; the caption's
    first row."""
    return tokens + (-tokens) % SEQ_MULTI


def caption_rows(prompt_tokens: int) -> int:
    """L: the prompt's tokens and the cap_pad_token rows that pad them to 32."""
    return prompt_tokens + (-prompt_tokens) % SEQ_MULTI


def cap_pos(prompt_tokens: int) -> int:
    """The image tokens' first RoPE coordinate: one past the caption's rows."""
    return caption_rows(prompt_tokens) + 1


# ---------------------------------------------------------------------------- host setup

def chat_text(prompt: str) -> str:
    """Qwen3's chat template, one user turn, generation prompt, enable_thinking=True (the
    template then adds nothing after the assistant header)."""
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def token_ids(tokenizer, prompt: str) -> tuple[np.ndarray, int]:
    """(ids [512] right-padded, real length P <= CAP_MAX). The caption's features are the
    first P rows: the pipeline drops the tokenizer's padding before the transformer."""
    ids, n = kp.token_ids(tokenizer, prompt, chat_text)
    ids[CAP_MAX:] = kp.PAD_ID
    return ids, min(n, CAP_MAX)


def zimage_sigmas(steps: int = STEPS, shift: float = SHIFT) -> np.ndarray:
    """ZImagePipeline's sigmas, terminal 0 appended (float32, steps + 1 values):
    get_default_z_image_sigmas' linspace(1, 1 / steps, steps) through
    FlowMatchEulerDiscreteScheduler's static shift (the base checkpoint's is 6). `steps`
    transformer forwards; the model card's "num_inference_steps=9 is 8 forwards" was the
    older pipeline, whose ninth sigma was 0 -- its 8 forwards are steps = 8 here."""
    s = fx.shift_sigmas(fx.linspace32(1.0, 1.0 / steps, steps), shift)
    return np.append(s, np.float32(0)).astype(np.float32)


def timesteps(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """What the transformer is given as t in step s: (1000 - 1000 sigma_s) / 1000, float32."""
    steps = len(sig) - 1 if steps is None else steps
    t = np.asarray(sig[:steps], np.float32) * np.float32(1000)
    return ((np.float32(1000) - t) / np.float32(1000)).astype(np.float32)


silu = fx.silu


def t_embedding(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """adaln_input per step, float32 [steps, 256]: TimestepEmbedder of t * t_scale
    (cos | sin of 128 frequencies, Linear 256 -> 1024, SiLU, Linear 1024 -> 256)."""
    feat = fx.timestep_features(timesteps(sig, steps) * np.float32(T_SCALE), ADALN_DIM)
    h = feat @ get("t_embedder.mlp.0.weight").T + get("t_embedder.mlp.0.bias")
    return (silu(h) @ get("t_embedder.mlp.2.weight").T + get("t_embedder.mlp.2.bias")).astype(np.float32)


def mod_vectors(get, emb: np.ndarray, tag: str) -> dict[str, np.ndarray]:
    """A modulated block's four MODZ vectors per step, float32 [steps, 3840] each."""
    p = block_prefix(tag)
    mod = emb @ get(p + "adaLN_modulation.0.weight").T + get(p + "adaLN_modulation.0.bias")
    sc_msa, ga_msa, sc_mlp, ga_mlp = np.split(mod, 4, axis=1)   # the block's chunk order
    w = {k: get(p + n + ".weight") for k, n in NORMS}
    return {"a1": w["an1"] * (1 + sc_msa), "g1": w["an2"] * np.tanh(ga_msa),
            "a2": w["fn1"] * (1 + sc_mlp), "g2": w["fn2"] * np.tanh(ga_mlp)}


def final_scale(get, emb: np.ndarray) -> np.ndarray:
    """The final layer's scale per step (dit_ew's LayerNorm op adds the 1)."""
    return (silu(emb) @ get(FINAL + "adaLN_modulation.1.weight").T
            + get(FINAL + "adaLN_modulation.1.bias")).astype(np.float32)


def zimage_mod_params(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MODZ for the steps of `sig` (zimage_sigmas): bf16 [steps * MODZ_STEP / 2].
    get reads the transformer checkpoint (float32)."""
    steps = len(sig) - 1 if steps is None else steps
    emb = t_embedding(get, sig, steps)
    out = np.zeros(steps * MODZ_STEP // 2, bfloat16)
    step = np.arange(steps) * (MODZ_STEP // 2)
    for k, tag in enumerate(MOD_BLOCKS):
        vecs = mod_vectors(get, emb, tag)
        for r, run in enumerate(MOD_RUNS):
            o = (k * len(MOD_RUNS) + r) * MOD_SLOT // 2 + EL
            for s in range(steps):
                out[step[s] + o:step[s] + o + EL] = vecs[run][s].astype(np.float32).astype(bfloat16)
    scale = final_scale(get, emb)
    for s in range(steps):
        o = step[s] + FIN_OFF // 2 + 2 * EL              # slack, shift (zeros), scale
        out[o:o + EL] = scale[s].astype(bfloat16)
    return out


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_s - sigma_{s+1} as fp32 at its slot's second vector. The
    sign is the pipeline's noise_pred = -model_output folded into the Euler step."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2, sign=-1.0)


# The fp32 tensors the engine needs to build MODZ for another step count, in file order.
def host_weight_names() -> list[str]:
    names = ["t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias",
             "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias"]
    for tag in MOD_BLOCKS:
        p = block_prefix(tag)
        names += [p + "adaLN_modulation.0.weight", p + "adaLN_modulation.0.bias"]
        names += [p + n + ".weight" for _, n in NORMS]
    names += [FINAL + "adaLN_modulation.1.weight", FINAL + "adaLN_modulation.1.bias"]
    # the caption's pad rows (the host writes them); x_pad_token is in x_emb's weight, here
    # for reference
    return names + ["cap_pad_token", "x_pad_token"]


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def _with_bias(w: np.ndarray, bias: np.ndarray, K: int, N: int, row: int) -> np.ndarray:
    out = _grid(w, K, N)
    out[row, :bias.size] = bias
    return out


def _x_emb(g) -> np.ndarray:
    """x_embedder over a LAT row: the 64 values, the bias at the ones column, and at the pad
    column what turns the bias into x_pad_token."""
    bias = g(X_EMB + "bias")
    out = _with_bias(g(X_EMB + "weight").T, bias, 512, HP, LAT_ONE)
    out[LAT_PAD, :H] = g("x_pad_token").reshape(H) - bias
    return out


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer.
    Hidden-wide operands are padded 3840 -> 4096 with zeros (module docstring); a bias is
    the weight row its input buffer has a constant 1 in."""
    sw = kp._pack().interleave_swiglu
    specs = {
        "x_emb": (512, HP, _x_emb),
        "cap_emb": (HP, HP, lambda g: _with_bias(g("cap_embedder.1.weight").T, g("cap_embedder.1.bias"),
                                                 HP, HP, ONE_COL)),
        "final": (HP, V_LD, lambda g: _with_bias(g(FINAL + "linear.weight").T, g(FINAL + "linear.bias"),
                                                 HP, V_LD, ONE_COL)),
    }
    for tag in BLOCKS:
        p = block_prefix(tag)
        specs |= {
            f"{tag}.qkv": (HP, QKV_LD, lambda g, p=p: _grid(np.concatenate(
                [g(p + f"attention.to_{c}.weight") for c in "qkv"]).T, HP, QKV_LD)),
            f"{tag}.out": (HP, HP, lambda g, p=p: _grid(g(p + "attention.to_out.0.weight").T, HP, HP)),
            # silu(w1 x) * w3 x: w1 is the gate, w3 the up
            f"{tag}.ffin": (HP, 2 * MLP, lambda g, p=p: _grid(sw(np.concatenate(
                [g(p + "feed_forward.w1.weight"), g(p + "feed_forward.w3.weight")]).T), HP, 2 * MLP)),
            f"{tag}.ffout": (MLP, HP, lambda g, p=p: _grid(g(p + "feed_forward.w2.weight").T, MLP, HP)),
        }
    return specs


def te_weight_specs() -> dict[str, tuple]:
    """The text encoder's GEMM weights (Qwen3-4B layers 0-34); get reads text_encoder/.
    klein's, with the output rows padded to 4096; they read klein's active shape, which
    must be the 4B's (its text encoder is this one)."""
    assert (kp.TE_HID, kp.TE_Q, kp.TE_KV, kp.TE_MLP) == (TE_HID, TE_Q, TE_KV, TE_MLP), \
        "Z-Image's text encoder is Qwen3-4B: klein_pipeline's active shape must be KLEIN_4B"
    return kp.te_weight_specs(TE_LAYERS, TE_PAD)


def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs (a vector of slack on each side): every block's qk block,
    the context refiner's norm weights, the text encoder's, the caption embedder's norm."""
    slots = [(f"qk_{tag}", 5) for tag in BLOCKS]
    slots += [(f"{tag}_{n}", 3) for tag in CTX_BLOCKS for n, _ in NORMS]
    return slots + kp.te_param_slots(TE_LAYERS, TE_LAYERS) + [("cap_norm", 3)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def fill_params(get_dit, get_te) -> np.ndarray:
    """PARAMS contents (bf16): qk norm weights + RoPE tables, RMSNorm weights."""
    ewp = fx.ew_params(EL)
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, norm_vec = kp.param_writer(table, out, EL)
    for tag in BLOCKS:
        p = block_prefix(tag) + "attention."
        put(f"qk_{tag}", ewp.zimage_qk_params(get_dit(p + "norm_q.weight"), get_dit(p + "norm_k.weight")))
    for tag in CTX_BLOCKS:
        for n, key in NORMS:
            put(f"{tag}_{n}", norm_vec(get_dit(block_prefix(tag) + key + ".weight")))
    kp.fill_te_params(put, norm_vec, ewp, get_te, TE_LAYERS, TE_LAYERS)
    put("cap_norm", norm_vec(get_dit("cap_embedder.0.weight")))
    return out


# ---------------------------------------------------------------------------- schedule

ZPlan = fx.ZPlan                             # a bucket's plan, or the VAE configuration's (flex_plan)


def plan(steps: int = STEPS, tokens: int = 1024) -> ZPlan:
    """A token bucket: the text phase and `steps` steps over `tokens` image rows (a multiple
    of 512), no VAE. An op that takes runtime parameters has "heads": {slot: what the
    engine sets it to} -- vl: "prompt" (its tokens P), "caption" (its rows L), "image_rows"
    (T32, the image's tokens and pad rows) or "image_rows+caption" (T32 + L); gw: "grid_w";
    ni: "image" (its tokens T: the kernel pads to T32 itself); cp: "cap_pos" (L + 1).
    Streams are named by their row count, so one stream serves ops with different values:
    the heads belong to the op, not to the stream."""
    N, M = tokens, tokens + L_CAP
    Tp = EULER_ROWS * euler_elems(N)                     # the euler's padded token count
    pl = fx.new_plan(steps, N, {
        "XT": L_CAP * TE_PAD, "ZT": L_CAP * TE_PAD, "QT": L_CAP * QT_LD, "OT": L_CAP * TE_Q,
        "AT": L_CAP * TE_PAD, "GT": L_CAP * 2 * TE_MLP, "CAP": L_CAP * HP,
        "X": M * HP, "Zn": M * HP, "O": M * HP, "AO": M * HP, "QKV": M * QKV_LD, "FF": M * 2 * MLP,
        "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    B["DT"], B["MODZ"] = steps * DT_SLOT, steps * MODZ_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, par, op, gemm, ew = rec.whole, rec.par, rec.op, rec.gemm, rec.ew

    def rows(n, cols, count):
        return ("buf", n, 0, count * cols * 2)

    def mz(s, tag, run):
        k = MOD_BLOCKS.index(tag) * len(MOD_RUNS) + MOD_RUNS.index(run)
        return ("buf", "MODZ", s * MODZ_STEP + k * MOD_SLOT, 3 * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    def block(tag, R, x, qk, vl, g1, a2, g2, nxt, fin=None):
        """One block over the first R rows; x: the residual rows. Zn holds its normed input.
        nxt: the next sublayer's norm vector; fin: the final layer's run instead (the last
        main block, whose residual op then norms the N image rows by LayerNorm)."""
        zn, o, ao = rows("Zn", HP, R), rows("O", HP, R), rows("AO", HP, R)
        qkv, ff = rows("QKV", QKV_LD, R), rows("FF", 2 * MLP, R)
        gemm(f"m{R}_qkv", zn, f"{tag}.qkv", qkv)
        ew(qk, qkv, qkv, par(f"qk_{tag}"), qkv, qkv, f"{tag} qk", QK_HEADS if qk != "cap_qk" else None)
        op("fa", f"m{R}_attn", [qkv] * 3 + [o], f"{tag} attention", {"vl": vl})
        gemm(f"m{R}_out", o, f"{tag}.out", ao)
        ew(f"m{R}_rms", ao, None, g1, o, None, f"{tag} attention_norm2 x gate")
        ew(f"m{R}_res", x, o, a2, zn, x, f"{tag} res1 + ffn_norm1")
        gemm(f"m{R}_ffin", zn, f"{tag}.ffin", ff)
        gemm(f"m{R}_ffout", ff, f"{tag}.ffout", ao)
        ew(f"m{R}_rms", ao, None, g2, o, None, f"{tag} ffn_norm2 x gate")
        if fin:
            xi = rows("X", HP, N)
            ew(f"m{N}_fin", xi, rows("O", HP, N), fin, rows("Zn", HP, N), xi, f"{tag} res2 + norm_final")
        else:
            ew(f"m{R}_res", x, o, nxt, zn, x, f"{tag} res2 + next norm")

    # -- text encoder, caption embedder, context refiner (once per image: no timestep)
    rec.phase = "text"
    kp.text_encoder_ops(gemm, ew, op, whole, par, TE_LAYERS,
                        last=("cap_norm", f"hidden state {TE_LAYERS} + cap_embedder norm"))
    for o in ops:
        if o["stream"] == "te_attn":
            o["heads"] = {"vl": "prompt"}
    cap = whole("CAP")
    gemm("m512_out", whole("ZT"), "cap_emb", cap, "cap_embedder")
    pl.meta["pad_op"] = len(ops)                         # the host writes the pad rows before it
    ew("m512_rms", cap, None, par("cr0_an1"), rows("Zn", HP, L_CAP), None, "cr0 attention_norm1")
    for b, tag in enumerate(CTX_BLOCKS):
        # the last block's "next norm" is not read: any run will do
        nxt = par(f"{CTX_BLOCKS[b + 1]}_an1" if b + 1 < N_REFINER else "cr0_an1")
        block(tag, L_CAP, cap, "cap_qk", "caption", par(f"{tag}_an2"), par(f"{tag}_fn1"),
              par(f"{tag}_fn2"), nxt)

    # -- denoising steps
    xn, xm = rows("X", HP, N), whole("X")
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", xn)
        ew(f"m{N}_rms", xn, None, mz(s, "nr0", "a1"), rows("Zn", HP, N), None, "nr0 attention_norm1")
        for b in range(N_REFINER):
            tag = f"nr{b}"
            # the last refiner block's "next norm" is the first main block's, which the
            # op after the caption copy computes again over all rows
            nxt = mz(s, f"nr{b + 1}" if b + 1 < N_REFINER else "l0", "a1")
            block(tag, N, xn, f"m{N}_qk", "image_rows", mz(s, tag, "g1"), mz(s, tag, "a2"), mz(s, tag, "g2"), nxt)
        pl.meta["caption_op"] = len(ops) - first         # the host writes the caption rows before it
        ew(f"m{M}_rms", xm, None, mz(s, "l0", "a1"), whole("Zn"), None, "l0 attention_norm1")
        for j in range(N_LAYERS):
            tag, last = f"l{j}", j == N_LAYERS - 1
            block(tag, M, xm, f"m{M}_qk", "image_rows+caption", mz(s, tag, "g1"), mz(s, tag, "a2"),
                  mz(s, tag, "g2"), None if last else mz(s, f"l{j + 1}", "a1"),
                  fin=("buf", "MODZ", s * MODZ_STEP + FIN_OFF, 4 * EL * 2) if last else None)
        gemm(f"m{N}_final", rows("Zn", HP, N), "final", rows("V", V_LD, N))
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def vae_variant(scaling: float = VAE_SCALING, shift: float = VAE_SHIFT):
    import vae_decoder as vd
    return vd.flux1_patch_variant(scaling, shift, token_row=LAT_LD)


def plan_vae(R: int = 512) -> ZPlan:
    """The VAE as its own configuration: the decode of one R x R tile, from LAT rows as the
    transformer leaves them (128 apart, 64 values) to RGBA. No transformer ops: Z-Image has
    no square whole-image kernel set, the engine decodes every size in tiles of this one."""
    import vae_decoder as vd
    return fx.vae_plan(vd.plan(R, vae_variant()), R)


def schedule(pl: ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (export_flex_kernels.write_schedule's
    format; an op with runtime parameters has a fifth element, its heads)."""
    buffers = dict(pl.buffers)
    N = pl.tokens
    Tp = EULER_ROWS * euler_elems(N)

    ops = fx.schedule_ops(pl)
    return {
        "model": "z-image", "tokens": N, "steps": pl.steps, "text_tokens": L_CAP,
        # a LAT row and how much of it is the latent: the rest is the ones column and zeros
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        # MODZ and DT of the plan's step count: the bundle's files (the engine writes both
        # again for another count)
        "init": fx.step_init(pl, "MODZ"),
        # [buffer, first element, element stride, count]: bf16 1.0, written when the buffers
        # are made (LAT's again whenever the host rewrites the latents)
        "ones": [["ZT", ONE_COL, TE_PAD, L_CAP], ["Zn", ONE_COL, HP, N], ["LAT", LAT_ONE, LAT_LD, Tp]],
        # the image's pad rows, T..T32-1 (T32 = T rounded up to `multiple`): before EVERY
        # step the host writes each as zeros with bf16 1.0 in `ones` (the Euler step moves a
        # pad row's values; `ones` are LAT's ones column and its pad column)
        "pad_rows": {"buffer": "LAT", "row_elems": LAT_LD, "multiple": SEQ_MULTI, "ones": [LAT_ONE, LAT_PAD]},
        "inputs": {
            "tokens": "XT", "token_row_elems": TE_PAD, "latents": "LAT",
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MODZ", "mod_step_bytes": MODZ_STEP,
            # the caption is L rows, the prompt's P tokens padded to `caption_multiple`: before
            # op `caption_pad_op` of the schedule the host writes `caption_pad` (bundle.json's
            # host table, bf16 in the first 3840 of a row) to rows P..L-1 of `caption`; before
            # op `caption_op` of every step it copies rows 0..L-1 of `caption` to row T32 of
            # `caption_to` (the rows from T32 + L to the end are best cleared with it)
            "caption": "CAP", "caption_to": "X", "caption_row_elems": HP,
            "caption_multiple": SEQ_MULTI, "caption_max": CAP_MAX,
            "caption_pad": "cap_pad_token", "caption_pad_op": pl.meta["pad_op"],
            "caption_op": pl.meta["caption_op"],
        },
        "ops": ops,
    }


def vae_schedule(pl: ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    """The VAE configuration's schedule (export_bundle's, with no transformer): table / index
    are vae_decoder.pack_weights' weight slices and GroupNorm blocks. Its LAT is tile rows
    of the bucket's LAT layout (the values past 64 of a row are not read)."""
    import vae_decoder as vd
    return fx.vae_schedule(pl, table, index, weight_bytes, block_bytes, vd.BLOCK * vd.EL * 2, "z-image", LAT_LD,
                           LAT_CH)


# ---------------------------------------------------------------------------- streams

def _block_gemm(M: int) -> dict[str, dict]:
    return {
        f"m{M}_qkv": dict(M=M, K=HP, N=QKV_LD, role=f"block.qkv, {M} rows"),
        f"m{M}_out": dict(M=M, K=HP, N=HP, role=f"block.out, {M} rows"),
        f"m{M}_ffin": dict(M=M, K=HP, N=2 * MLP, layout={"epi": {"first_cb": 0}}, role=f"block.ff_in, {M} rows"),
        f"m{M}_ffout": dict(M=M, K=MLP, N=HP, layout={"a_gather": True}, role=f"block.ff_out, {M} rows"),
    }


def _row_counts(buckets: list[int]) -> list[int]:
    """The row counts blocks run over: the caption's 512, each bucket's N and N + 512.
    Streams are named by them, so neighbouring buckets share theirs."""
    return sorted({L_CAP} | {r for N in buckets for r in (N, N + L_CAP)})


def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    pad = {"lda": TE_PAD, "a_size": L_CAP * TE_PAD}
    out = {
        "te_qkv": dict(M=L_CAP, K=TE_HID, N=TE_Q + 2 * TE_KV,
                       layout=pad | {"ldc": QT_LD, "c_size": L_CAP * QT_LD}, role="text_encoder.qkv"),
        "te_o": dict(M=L_CAP, K=TE_Q, N=TE_PAD, role="text_encoder.o"),
        "te_gu": dict(M=L_CAP, K=TE_HID, N=2 * TE_MLP, layout=pad | {"epi": {"first_cb": 0}},
                      role="text_encoder.gate_up"),
        "te_down": dict(M=L_CAP, K=TE_MLP, N=TE_PAD, layout={"a_gather": True}, role="text_encoder.down"),
    }
    for M in _row_counts(buckets):
        out |= _block_gemm(M)
    for N in buckets:
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=HP, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="x_embedder (K 128 -> 512, bias row 64)")
        out[f"m{N}_final"] = dict(M=N, K=HP, N=V_LD, role="final_layer.linear (N 64 -> 1024, bias row 3840)")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    out = {"te_attn": dict(L=L_CAP, heads=TE_Q // HD, kv_heads=TE_KV // HD, causal=1, valid_len=L_CAP,
                           layout=dict(qkv_ld=QT_LD, k_col=TE_Q, v_col=TE_Q + TE_KV, o_ld=TE_Q),
                           role="text_encoder.attention")}
    for M in _row_counts(buckets):
        out[f"m{M}_attn"] = dict(L=M, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                 layout=dict(qkv_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=HP),
                                 role=f"block.attention, {M} rows")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    """dit_ew specs at EL = 3840 (EW_ENV): every view reads one element per row out of a
    wider row."""
    el = EL

    def view(T, ld=HP, off=0):
        return {"off": off, "ld": ld, "T": T, "E": 1}

    def rms(T, W=None):
        return {"op": "ln_mod", "norm": "rms", **({"W": W} if W else {}), "a": view(T), "y": view(T),
                "p_off": el, "n_par": 1, "idx": {"scale": 0},
                "sizes": {"X": T * HP, "B": el, "P": 3 * el, "Y": T * HP, "Z": el}}

    def res(T, W=None):
        return {"op": "res_ln_mod", "norm": "rms", "unit_gate": 1, **({"W": W} if W else {}),
                "a": view(T), "b": view(T), "y": view(T), "z": view(T), "p_off": el, "n_par": 1,
                "idx": {"scale": 0},
                "sizes": {"X": T * HP, "B": T * HP, "P": 3 * el, "Y": T * HP, "Z": T * HP}}

    def qk(T, **rope):
        return {"op": "qk", "rope": "zimage", "a": view(T, QKV_LD), "b": view(T, QKV_LD, H),
                "y": view(T, QKV_LD), "z": view(T, QKV_LD, H), "p_off": el, "n_par": 3, "tok0": 0,
                "heads": HEADS, **rope,
                "sizes": {k: T * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}

    out = {
        "te_rms": rms(L_CAP, TE_HID), "te_res_rms": res(L_CAP, TE_HID),
        # q|k|v [512, 6144] in a 7680 row: A = q heads 0-29, B = q 30-31, k 0-7, then v
        # (and the row's zero tail) copied through
        "te_qk": {"op": "qk", "rope": "qwen", "a": view(L_CAP, QT_LD), "b": view(L_CAP, QT_LD, el),
                  "y": view(L_CAP, QT_LD), "z": view(L_CAP, QT_LD, el), "p_off": el, "n_par": 3,
                  "heads": HEADS, "b_q_heads": TE_Q // HD - HEADS, "b_k_heads": TE_KV // HD,
                  "sizes": {k: L_CAP * QT_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}},
        # caption rows only: n_img = 0 makes every row a caption token (g + 1, 0, 0); no heads
        "cap_qk": qk(L_CAP, n_txt=0, grid_w=1, n_img=0),
    }
    for M in _row_counts(buckets):
        out[f"m{M}_rms"], out[f"m{M}_res"] = rms(M), res(M)
        if M != L_CAP or L_CAP in buckets:
            out[f"m{M}_qk"] = qk(M, n_txt=CP_BASE, grid_w=GW_BASE, n_img=NI_BASE)
    for N in buckets:
        # the last main block's residual add, then the final layer's LayerNorm * (1 + scale)
        out[f"m{N}_fin"] = {"op": "res_ln_mod", "unit_gate": 1, "a": view(N), "b": view(N), "y": view(N),
                            "z": view(N), "p_off": el, "n_par": 2, "idx": {"shift": 0, "scale": 1},
                            "sizes": {"X": N * HP, "B": N * HP, "P": 4 * el, "Y": N * HP, "Z": N * HP}}
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role)."""
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def vae_streams(R: int = 512) -> dict[str, dict]:
    """{set: {stream: spec}} of the VAE configuration -- vae_decoder's, which do not depend
    on the VAE's input stage: they are FLUX.2 klein's vae<R> streams."""
    import vae_decoder as vd
    return fx.vae_roles(vd.stream_specs([R]))


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the streams a head sets
    (export_flex_kernels.patched's role, with cp, the image tokens' first coordinate)."""
    return fx.head_slots(sets, qk=("gw", "ni", "cp"))


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what an image in a bucket can need. A bucket's ELF holds
    the streams of N and N + 512 rows and the caption's, so its valid lengths run from 1
    (a one-token prompt) to N + 512 (a full image and caption). ni is the image's own
    token count; the valid lengths are multiples of 32 but for the prompt's."""
    out = {"vl": {}, "gw": {}, "ni": {}, "cp": {}}
    for N in buckets:
        out["vl"][N] = list(range(1, N + L_CAP + 1))
        out["gw"][N] = fx.grid_values(grid_min, grid_max)
        out["ni"][N] = list(range(fx.first_token(N, buckets), N + 1))
        out["cp"][N] = [L + 1 for L in range(SEQ_MULTI, CAP_MAX + 1, SEQ_MULTI)]
    return out


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, caption copy before step op {pl.meta['caption_op']} of {pl.meta['step_ops']}")
        print(*fx.phase_lines(pl), fx.streams_line(bucket_streams([N])), sep="\n")
    print(fx.vae_line(plan_vae(), vae_streams()))

r"""krea2_pipeline: Krea 2 Turbo (krea/Krea-2-Turbo, the 8-step distilled 13B; diffusers'
Krea2Transformer2DModel and Krea2Pipeline are the reference) text-to-image on the NPU -- the
schedule of a token bucket (text encoder, text fusion, the denoising steps), the VAE's own
configuration (Anima's: the same Qwen-Image VAE), the weight packing, the parameter buffers and
the stream specs, on the kernel sets klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew; dit_conv /
vae_ew for the VAE). Read zimage_pipeline and flux3_pipeline first.

The transformer: hidden 6144 = 48 query heads of 128, 12 key / value heads (GQA), 28 single-stream
blocks over [text | image], no biases in the blocks:
    n = RMSNorm(x) (1 + w) (1 + prescale) + preshift          (RMSNorm eps 1e-5, w zero-centred)
    x += pregate * to_out(attn(n) * sigmoid(to_gate(n)))       attn: q / k RMSNorm per head, RoPE
    n = RMSNorm(x) (1 + w2) (1 + postscale) + postshift
    x += postgate * down(silu(gate(n)) * up(n))                (MLP 16384)
The modulation depends on the timestep only: temb = MLP(sinusoid(1000 t)); every block's six vectors
are chunk6(time_mod_proj(gelu(temb))) + its own table; the final layer's scale / shift are temb +
its table (no gelu, no projection). RoPE axes (32, 48, 48) pairs (16, 24, 24), theta 1000, an
image token at (0, h, w), a text token at (0, 0, 0): the first axis never turns.

Widths. dit_ew's element is 3072 (EW_EL=3072, EW_ROPE=krea): a 6144 row is two elements. dit_ew
cannot hold a 6144 row's three modulation vectors and its row buffers in a core's 64 KB, so the
modulated sublayer boundary is two ops: gadd (x += gate * branch, E = 2 views, each core of a pair
keeping its half of the gate) and the row norm "rms2" (a 6144 row read as its two elements on ONE
core, its scale and shift whole: 4 parameter elements). The fused input GEMM is [q 6144 | k 1536 |
v 1536 | gate 6144] (N 15360); the q / k norm and RoPE are two qk ops (q heads 0-23 | 24-47; then
the k|v element, with the gate's first element passed through A); sigmul applies the attention's
output gate. FF gate|up fused with dit_gemm's SwiGLU epilogue (N 32768), down gathered (K 16384).

Rows. [image N | text 512], M = N + 512: the bucket's N image rows (T <= N in use, any grid) and the
text window. The text rows are copied from TXT (txt_in's output) at the start of every step (dit_ew
euler with dt 0). Attention keys: [0, T) and [N, N + L) -- valid length N + L and dit_fa's key gap
[T, N) (a DF_GAP set: gap_lo = T is a head, gap_hi = N the stream's). dit_ew qk (EW_ROPE=krea):
row g < T is image token (0, g / grid_w, g % grid_w), every other row the identity. No pad tokens:
the pipeline's text padding is masked everywhere and dropped here, which is exact (the text rows'
RoPE is the identity and the refiner has none, so the text's order does not matter).

Text. The pipeline's template: PROMPT_PREFIX + prompt (tokenized as one string), truncated, then
the suffix's 5 tokens; the encoder (Qwen3-VL-4B's language model = FLUX.3's, layers 1-35, causal,
positions 0..n-1 -- the pipeline's cumulative positions skip its middle padding, so they are the
compact sequence's) taps hidden states 2, 5, .., 35 into CTX: tap i of token t is CTX row 12 t + i
(3072 apart, 2560 used). The first 34 tokens (the system prompt and the user header) are dropped
after the encoder: the text is tokens 34..n-1, L = n - 34 rows (prompt P + suffix 5; P <= 473, the
encoder's 512 rows; the pipeline allows 507).

Text fusion, once per image (no timestep), all its GEMMs on the NPU:
    layerwise  2 pre-norm blocks over CTX's 6144 rows (2560 wide, 20 heads, SwiGLU 6912), each
               token's 12 tap rows attending to each other: that attention (q / k RMSNorm, 12 x 12
               softmax, * sigmoid(gate)) is THE HOST'S (host_ops, layerwise_attention below): dit_fa
               needs 512 query rows a head, and dit_ew has no program memory left
    projector  F row j = sum_i w_i CTX row 12 (34 + j) + i: 12 dit_ew euler ops (F = w_0 x_0 first)
    refiner    2 blocks over F's 512 rows (keys < L), attention on dit_fa, then txt_in: RMSNorm ->
               linear_1 (bias via ZI's ones column) -> GELU (dit_ew's erf GELU; the model's is the
               tanh form, within 3e-4) -> linear_2 (bias via G1's ones column) -> TXT [512, 6144]

Per image, in dispatch order:
    text     the encoder (35 layers, 12 taps), the layerwise blocks (two host actions), the
             projector, the refiner blocks, txt_in
    step s   x_emb: LAT -> X rows 0..N-1 (bias via LAT's ones column); TXT -> X rows N..; norm1 of
             block 0; 28 blocks (the last one's postgate residual over the image rows only, then
             the final layer's norm into ZF); final (bias via ZF's ones column) -> V; euler LAT +=
             dt_s V
    (the VAE is its own configuration, Anima's plan_vae: the engine decodes in 512 px tiles)

LAT rows are Anima's / Z-Image's: [64 values | 1.0 at column 64 | zeros], 128 apart, a token's value
(2 dy + dx) * 16 + c = channel c of latent pixel (2 y + dy, 2 x + dx) (the model packs c * 4 + 2 dy
+ dx: x_emb's rows and final's columns are permuted at pack time). The VAE configuration applies
latents_std / latents_mean (Anima's constants, the same).

Modulation is the host's (MOD, krea2_mod_params, from transformer_host.bin): per step and block, runs n1 =
[slack | a1 | s1 | slack], g1 = [pregate], n2, g2, then the final run (module MOD_* below).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_dit_kernels as xk  # noqa: E402  (stream helpers; no IRON import)
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "Krea-2-Turbo-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)

# ---------------------------------------------------------------------------- shape

H = 6144                                     # transformer hidden: two dit_ew elements
EL = 3072                                    # dit_ew's row element
HEADS, KV_HEADS, HD = 48, 12, 128
KV = KV_HEADS * HD                           # 1536
K_COL, V_COL, G_COL = H, H + KV, H + 2 * KV  # a fused row [q | k | v | gate]
QKVG_LD = 2 * H + 2 * KV                     # 15360
MLP = 16384
N_LAYERS = 28
L_TXT = 512                                  # text rows of the joint sequence (max_sequence_length)
LAT_CH, LAT_LD, LAT_ONE = 64, 128, 64        # a token's values, the row, x_emb's bias column
V_LD = 1024                                  # final's N: 64 real columns
ONE_LD = H + 512                             # ZF and G1 rows: a ones column at H for the next GEMM's bias
EULER_ROWS = EL // 128                       # tokens per euler element (24)
STEPS = 8
MU = 1.15                                    # the distilled checkpoint's fixed time shift
T_DIM = 256
NORM_EPS = 1e-5                              # the model's RMSNorm eps (dit_ew's kernels use 1e-6)

# The text encoder: Qwen3-VL-4B-Instruct's language model -- FLUX.3's (bit-equal tensors), klein's
# text encoder ops at its widths, RoPE theta 5e6 (mRoPE with equal components: 1-D), to the last tap.
TAPS = tuple(range(2, 36, 3))                # hidden_states 2, 5, .., 35 (text_encoder_select_layers)
N_TAPS = len(TAPS)                           # 12
TE_LAYERS = max(TAPS)
TE_HID, TE_Q, TE_KV, TE_MLP, TE_PAD = 2560, 4096, 1024, 9728, 3072
TE_HEADS, TE_KV_HEADS = TE_Q // HD, TE_KV // HD
TE_THETA = 5e6
TE_PREFIX = "language_model."               # Qwen3VLModel's keys
TE_ROWS = 512                                # the encoder's rows: prefix, prompt, suffix, pad tokens
PAD_ID = 151643                              # <|endoftext|>, the tokenizer's pad token
PROMPT_PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
                 "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
                 "<|im_start|>user\n")
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
PREFIX_TOKENS = 34                           # prompt_template_encode_start_idx: dropped after the encoder
SUFFIX_IDS = (151645, 198, 151644, 77091, 198)
MAX_PROMPT = TE_ROWS - PREFIX_TOKENS - len(SUFFIX_IDS)   # 473 prompt tokens
TEXT_MAX = TE_ROWS - PREFIX_TOKENS           # 478 text rows (L)

# The text fusion: 2560 wide in 3072 rows (dit_gemm N % 1024; dit_ew's element), 20 heads, no GQA.
F_HID, F_LD, F_HEADS = 2560, 3072, 20
F_MLP, F_MLP_P = 6912, 7168                  # SwiGLU width, padded to K % 512
LW_ROWS = N_TAPS * TE_ROWS                   # 6144: CTX's tap rows the layerwise blocks run over
CTX_ROWS = N_TAPS * (TE_ROWS + 4)            # 6192: the projector's last view reads row 12 * 513 + 11
LW_QKVG_LD = 4 * F_HID                       # 10240: [q | k | v | gate], what the host's attention reads
RF_QKVG_LD = 4 * F_LD                        # 12288: [q, 0 | k, 0 | v, 0 | gate, 0], each part an element
PJ_ROWS = 480                                # the projector's rows: TEXT_MAX rounded up to 16
ZI_LD, ZI_ONE = F_LD + 512, F_LD             # txt_in's normed input (3584) and its ones column
LW_BLOCKS = RF_BLOCKS = 2

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as the
# base value a stream is built with and the value of its probe build.
from flex_plan import (  # noqa: E402  (the base values most families share; their probes: flex_plan.head_slots)
    GW_BASE,                                 # dit_ew qk: grid_w
    NI_BASE,                                 # dit_ew qk: n_img (the image's tokens)
    GL_BASE,                                 # dit_fa (DF_GAP): gap_lo, the image's tokens
)
QK_HEADS = {"gw": "grid_w", "ni": "image"}

# What the engine sets a head to, by the name an op's "heads" gives (the schedule repeats it).
HEAD_VALUES = {
    "te_tokens": "n = 34 + P + 5: the encoder's tokens (prefix, prompt, suffix)",
    "text": "L = n - 34: the text rows",
    "image": "T: the image's tokens",
    "image_rows+text": "N + L: the bucket's image rows and the text rows",
    "grid_w": "the image's width in tokens (px / 16)",
}

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported).
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "krea"}

# ---------------------------------------------------------------------------- modulation

# MOD, per step: per block four runs, then the final layer's. An n run is [slack | scale 6144 |
# shift 6144 | slack] (dit_ew rms2: 4 parameter elements between a slack element each side), a g run
# the 6144 gate itself (gadd's p_split: no slack). Every run starts on a 4 KiB page.
#   n1 = (1 + norm1.weight) (1 + prescale), preshift      g1 = pregate
#   n2 = (1 + norm2.weight) (1 + postscale), postshift    g2 = postgate
#   final = (1 + final_layer.norm.weight) (1 + scale_f), shift_f
MOD_RUNS = ("n1", "g1", "n2", "g2")
N_SLOT = 6 * EL * 2                          # bytes
G_SLOT = 2 * EL * 2
RUN_OFF = {"n1": 0, "g1": N_SLOT, "n2": N_SLOT + G_SLOT, "g2": 2 * N_SLOT + G_SLOT}
BLOCK_SLOT = 2 * N_SLOT + 2 * G_SLOT         # 98304
FIN_OFF = N_LAYERS * BLOCK_SLOT
MOD_STEP = FIN_OFF + N_SLOT                  # bytes per step
DT_SLOT = kp.DT_SLOT * EL * 2                # bytes: slack, dt (fp32 at its start), slack, pad
MOD_CHUNKS = ("prescale", "preshift", "pregate", "postscale", "postshift", "postgate")


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens


# ---------------------------------------------------------------------------- host setup

def token_ids(tokenizer, prompt: str) -> tuple[np.ndarray, int]:
    """(ids [512] padded with <|endoftext|>, n = the encoder's tokens). The pipeline tokenizes
    PROMPT_PREFIX + prompt as one string (a prompt's first token can merge with the prefix's last:
    the cut at 34 is by position), truncates it and appends the suffix; tokenizer: a
    `tokenizers.Tokenizer` (no special tokens added: the template spells them)."""
    ids = tokenizer.encode(PROMPT_PREFIX + prompt, add_special_tokens=False).ids
    ids = list(ids[:TE_ROWS - len(SUFFIX_IDS)]) + list(SUFFIX_IDS)
    out = np.full(TE_ROWS, PAD_ID, np.int64)
    out[:len(ids)] = ids
    return out, len(ids)


def krea2_sigmas(steps: int = STEPS, mu: float = MU) -> np.ndarray:
    """The pipeline's sigmas, terminal 0 appended (float32, steps + 1 values): linspace(1, 1/steps,
    steps) through FlowMatchEulerDiscreteScheduler's exponential time shift at mu = 1.15 (float32
    arithmetic, as the scheduler's numpy does it). The Raw (base) checkpoint's mu follows the image's
    tokens: base_mu."""
    s = np.linspace(1.0, 1.0 / steps, steps).astype(np.float32)
    e = math.exp(mu)
    s = (e / (e + (1 / s - 1) ** 1.0)).astype(np.float32)
    return np.append(s, np.float32(0)).astype(np.float32)


def base_mu(tokens: int, shift) -> float:
    """The Raw checkpoint's mu: pipeline_krea2.calculate_shift of the image's tokens with shift = [base_seq,
    max_seq, base_shift, max_shift] of its scheduler_config.json (diffusion/image/krea2.hpp mu)."""
    base_seq, max_seq, base_shift, max_shift = shift
    m = (max_shift - base_shift) / (max_seq - base_seq)
    return tokens * m + (base_shift - m * base_seq)


def model_time(sig) -> np.ndarray:
    """The transformer's timestep input: bf16(float32(sigma * 1000) / 1000), as float32."""
    t = np.asarray(sig, np.float32) * np.float32(1000)
    return (t / np.float32(1000)).astype(bfloat16).astype(np.float32)


def gelu_tanh(x):
    x = np.asarray(x, np.float32)
    return (0.5 * x * (1.0 + np.tanh(np.float32(math.sqrt(2.0 / math.pi)) * (x + np.float32(0.044715) * x ** 3)))
            ).astype(np.float32)


def time_embedding(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """temb [steps, 6144] float32: Krea2TimestepEmbedding of the model's timestep (cos | sin of
    1000 t f_i, f_i = exp(-ln(1e4) i / 128), as bf16; linear_1, tanh GELU, linear_2)."""
    steps = len(sig) - 1 if steps is None else steps
    t = model_time(sig[:steps]) * np.float32(1e3)
    half = T_DIM // 2
    freqs = np.exp(-math.log(1e4) * np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)
    args = t[:, None] * freqs[None, :]
    emb = np.concatenate([np.cos(args), np.sin(args)], 1).astype(bfloat16).astype(np.float32)
    h = emb @ get("time_embed.linear_1.weight").T + get("time_embed.linear_1.bias")
    return (gelu_tanh(h) @ get("time_embed.linear_2.weight").T + get("time_embed.linear_2.bias")).astype(np.float32)


def mod_vectors(get, sig: np.ndarray, steps: int | None = None) -> dict:
    """{(block, chunk): float32 [steps, 6144]} (chunks MOD_CHUNKS) and {("final", "scale" | "shift")}."""
    temb = time_embedding(get, sig, steps)
    mod = gelu_tanh(temb) @ get("time_mod_proj.weight").T + get("time_mod_proj.bias")
    mod = mod.reshape(len(temb), 6, H)
    out = {}
    for j in range(N_LAYERS):
        m = mod + get(f"transformer_blocks.{j}.scale_shift_table")[None]
        for c, name in enumerate(MOD_CHUNKS):
            out[(j, name)] = m[:, c].astype(np.float32)
    tab = get("final_layer.scale_shift_table")
    out[("final", "scale")] = (temb + tab[0]).astype(np.float32)
    out[("final", "shift")] = (temb + tab[1]).astype(np.float32)
    return out


def krea2_mod_params(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MOD for the steps of `sig` (krea2_sigmas): bf16 [steps * MOD_STEP / 2]. get reads transformer_host.bin's
    tensors (or the checkpoint) as float32."""
    steps = len(sig) - 1 if steps is None else steps
    v = mod_vectors(get, sig, steps)
    out = np.zeros(steps * MOD_STEP // 2, bfloat16)
    for s in range(steps):
        base = s * MOD_STEP // 2
        for j in range(N_LAYERS):
            o = base + j * BLOCK_SLOT // 2
            for n, (scale, shift, w) in (("n1", ("prescale", "preshift", "norm1")),
                                          ("n2", ("postscale", "postshift", "norm2"))):
                a = (1 + get(f"transformer_blocks.{j}.{w}.weight")) * (1 + v[(j, scale)][s])
                p = o + RUN_OFF[n] // 2 + EL
                out[p:p + H], out[p + H:p + 2 * H] = a.astype(bfloat16), v[(j, shift)][s].astype(bfloat16)
            for g, chunk in (("g1", "pregate"), ("g2", "postgate")):
                p = o + RUN_OFF[g] // 2
                out[p:p + H] = v[(j, chunk)][s].astype(bfloat16)
        a = (1 + get("final_layer.norm.weight")) * (1 + v[("final", "scale")][s])
        p = base + FIN_OFF // 2 + EL
        out[p:p + H], out[p + H:p + 2 * H] = a.astype(bfloat16), v[("final", "shift")][s].astype(bfloat16)
    return out


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_{s+1} - sigma_s as fp32 at its slot's second vector (the output is
    the velocity; scheduler.step's x + (sigma_next - sigma) v)."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2)


# transformer_host.bin: what krea2_mod_params reads (the engine builds MOD for any step count) and what the
# layerwise attention (a host action) reads, all bf16 as FLUX.3's (the engine reads one dtype for the
# whole file; time_mod_proj alone is 0.45 GB so). diffusers keeps the norm weights in fp32: their bf16
# rounding (2^-9 of w) is below the bf16 rounding of the vectors they scale.
def host_weight_names() -> list[str]:
    names = [f"time_embed.linear_{i}.{p}" for i in (1, 2) for p in ("weight", "bias")]
    names += ["time_mod_proj.weight", "time_mod_proj.bias"]
    for j in range(N_LAYERS):
        names += [f"transformer_blocks.{j}.{n}" for n in ("scale_shift_table", "norm1.weight", "norm2.weight")]
    names += ["final_layer.scale_shift_table", "final_layer.norm.weight"]
    return names + [f"text_fusion.layerwise_blocks.{b}.attn.norm_{c}.weight"
                    for b in range(LW_BLOCKS) for c in "qk"]


def host_dtype(name: str) -> str:
    """transformer_host.bin's dtype of a tensor: "bf16" for all (Engine::read_host's host_bf16 is per file)."""
    return "bf16"


# ---------------------------------------------------------------------------- the host's attention

def layerwise_attention(qkvg: np.ndarray, wq: np.ndarray, wk: np.ndarray) -> np.ndarray:
    """THE HOST ACTION of a layerwise block (schedule "host_ops"), in numpy: what the C++ engine
    ports. qkvg [tokens, 12, 10240] (float32 of QL's bf16; QL row 12 t + i is tap i of encoder
    token t, [q | k | v | gate] each 20 heads of 128); wq / wk the block's attn.norm_q / norm_k
    weights (float32 [128], zero-centred). Returns [tokens, 12, 2560] float32, to be written to OL
    rows 12 t + i, columns 0..2559, as bf16 (columns 2560..3071 stay zero). For token t and head h:
        q_i = RMSNorm(q_i) (1 + wq), k_i = RMSNorm(k_i) (1 + wk)    (eps 1e-5, over the 128 dims)
        o_i = sum_j softmax_j(q_i . k_j / sqrt(128)) v_j            (i, j < 12; no mask, no RoPE)
        out_i = o_i * sigmoid(gate_i)
    The engine runs it for the text's encoder tokens 34 .. n-1 only (rows of the others stay 0)."""
    T = qkvg.shape[0]
    x = qkvg.reshape(T, N_TAPS, 4, F_HEADS, HD).astype(np.float32)
    q, k, v, g = x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3]

    def rms(t, w):
        return t / np.sqrt((t * t).mean(-1, keepdims=True) + np.float32(NORM_EPS)) * (1 + w).astype(np.float32)
    q, k = rms(q, wq), rms(k, wk)
    s = np.einsum("tihd,tjhd->thij", q, k) / np.float32(math.sqrt(HD))
    s -= s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    o = np.einsum("thij,tjhd->tihd", p, v)
    return (o / (1 + np.exp(-g))).reshape(T, N_TAPS, F_HID).astype(np.float32)


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def lat_order() -> np.ndarray:
    """LAT column j -> the model's patch channel: j = (2 dy + dx) * 16 + c is the model's c * 4 + 2 dy + dx."""
    j = np.arange(LAT_CH)
    return (j % 16) * 4 + j // 16


def _x_emb(g) -> np.ndarray:
    """img_in over a LAT row: the 64 values (rows permuted to LAT's order), the bias at the ones column."""
    out = _grid(g("img_in.weight").T[lat_order()], 512, H)
    out[LAT_ONE] = g("img_in.bias")
    return out


def _final(g) -> np.ndarray:
    """final_layer.linear (output columns in LAT's order) over a ZF row, the bias at its ones column."""
    o = lat_order()
    out = _grid(g("final_layer.linear.weight")[o].T, ONE_LD, V_LD)
    out[H, :LAT_CH] = g("final_layer.linear.bias")[o]
    return out


def _with_bias(w: np.ndarray, bias: np.ndarray, K: int, N: int, row: int) -> np.ndarray:
    out = _grid(w, K, N)
    out[row, :bias.size] = bias
    return out


def _fusion_specs(tag: str, p: str, qkvg_ld: int) -> dict[str, tuple]:
    """A text fusion block's GEMMs (K = 2560, read out of 3072 rows). qkvg: [q | k | v | gate],
    each 2560 wide in parts of qkvg_ld / 4 (layerwise 2560: what the host reads; refiner 3072: each
    part a dit_ew element). The MLP padded 6912 -> 7168 (zero columns, zero rows)."""
    sw = kp._pack().interleave_swiglu
    part = qkvg_ld // 4

    def qkvg(g):
        out = np.zeros((F_HID, qkvg_ld), np.float32)
        for i, c in enumerate(("to_q", "to_k", "to_v", "to_gate")):
            out[:, i * part:i * part + F_HID] = g(p + f"attn.{c}.weight").T
        return out

    def ffin(g):
        gate, up = (_grid(g(p + f"ff.{c}.weight").T, F_HID, F_MLP_P) for c in ("gate", "up"))
        return sw(np.concatenate([gate, up], 1))
    return {
        f"{tag}.qkvg": (F_HID, qkvg_ld, qkvg),
        f"{tag}.out": (F_HID, F_LD, lambda g: _grid(g(p + "attn.to_out.0.weight").T, F_HID, F_LD)),
        f"{tag}.ffin": (F_HID, 2 * F_MLP_P, ffin),
        f"{tag}.ffout": (F_MLP_P, F_LD, lambda g: _grid(g(p + "ff.down.weight").T, F_MLP_P, F_LD)),
    }


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer."""
    sw = kp._pack().interleave_swiglu
    specs = {
        "x_emb": (512, H, _x_emb),
        "final": (ONE_LD, V_LD, _final),
        "ti.l1": (ZI_LD, H, lambda g: _with_bias(g("txt_in.linear_1.weight").T, g("txt_in.linear_1.bias"),
                                                 ZI_LD, H, ZI_ONE)),
        "ti.l2": (ONE_LD, H, lambda g: _with_bias(g("txt_in.linear_2.weight").T, g("txt_in.linear_2.bias"),
                                                  ONE_LD, H, H)),
    }
    for b in range(LW_BLOCKS):
        specs |= _fusion_specs(f"lw{b}", f"text_fusion.layerwise_blocks.{b}.", LW_QKVG_LD)
    for b in range(RF_BLOCKS):
        specs |= _fusion_specs(f"rf{b}", f"text_fusion.refiner_blocks.{b}.", RF_QKVG_LD)
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}."
        specs |= {
            f"l{j}.qkvg": (H, QKVG_LD, lambda g, p=p: np.concatenate(
                [g(p + f"attn.to_{c}.weight") for c in ("q", "k", "v", "gate")]).T),
            f"l{j}.out": (H, H, lambda g, p=p: g(p + "attn.to_out.0.weight").T),
            # silu(gate x) * up x
            f"l{j}.ffin": (H, 2 * MLP, lambda g, p=p: sw(np.concatenate(
                [g(p + "ff.gate.weight"), g(p + "ff.up.weight")]).T)),
            f"l{j}.ffout": (MLP, H, lambda g, p=p: g(p + "ff.down.weight").T),
        }
    return specs


def te_getter(get):
    """klein's text encoder names (model.layers.N...) on Qwen3VLModel's (language_model.layers.N...)."""
    return lambda name: get(name.replace("model.", TE_PREFIX, 1))


def te_weight_specs() -> dict[str, tuple]:
    """The text encoder's GEMM weights (layers 0-34); get is te_getter's. klein's, which read klein's
    active shape: it must be the 4B's (Qwen3-4B, this encoder's widths)."""
    assert (kp.TE_HID, kp.TE_Q, kp.TE_KV, kp.TE_MLP) == (TE_HID, TE_Q, TE_KV, TE_MLP), \
        "Krea 2's text encoder has Qwen3-4B's shape: klein_pipeline's active shape must be KLEIN_4B"
    return kp.te_weight_specs(TE_LAYERS, TE_PAD)


# ---------------------------------------------------------------------------- parameters

def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs: the blocks' and the refiner's qk blocks, the fusion's and txt_in's
    norm weights, the projector's weights and a zero dt (euler runs), the text encoder's."""
    slots = [(f"qk_l{j}", 5) for j in range(N_LAYERS)] + [(f"rf{b}_qk", 5) for b in range(RF_BLOCKS)]
    for tag in [f"lw{b}" for b in range(LW_BLOCKS)] + [f"rf{b}" for b in range(RF_BLOCKS)]:
        slots += [(f"{tag}_n1", 3), (f"{tag}_n2", 3)]
    slots += [("ti_norm", 3), ("zero", 3)] + [(f"proj{i}", 3) for i in range(N_TAPS)]
    return slots + kp.te_param_slots(TE_LAYERS, TE_LAYERS + 1)


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def ew_params():
    """dit_ew's parameter builders at EL 3072 (make_test.py reads EW_EL when it is loaded)."""
    return fx.ew_params(EL)


def projector_weights(get_dit) -> np.ndarray:
    """text_fusion.projector's 12 weights as a bf16 pipeline has them (float32)."""
    return get_dit("text_fusion.projector.weight").reshape(-1).astype(bfloat16).astype(np.float32)


def fill_params(get_dit, get_te) -> np.ndarray:
    """PARAMS contents (bf16): q / k norm weights (1 + w) with Krea 2's RoPE tables, the fusion's
    norms (1 + w), the projector's weights as euler dt values (tap 0's minus 1: F = x0 + (w0 - 1) x0),
    a zero dt, the text encoder's (Qwen tables at theta 5e6). get_te is te_getter's."""
    ewp = ew_params()
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, norm_vec = kp.param_writer(table, out, EL)

    def one(name):
        return 1.0 + get_dit(name)
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}.attn."
        put(f"qk_l{j}", ewp.krea_qk_params(one(p + "norm_q.weight"), one(p + "norm_k.weight")))
    for b in range(RF_BLOCKS):
        p = f"text_fusion.refiner_blocks.{b}.attn."
        put(f"rf{b}_qk", ewp.krea_qk_params(one(p + "norm_q.weight"), one(p + "norm_k.weight")))
    for kind, tag in (("layerwise", "lw"), ("refiner", "rf")):
        for b in range(2):
            for n in ("norm1", "norm2"):
                put(f"{tag}{b}_n{n[-1]}", norm_vec(one(f"text_fusion.{kind}_blocks.{b}.{n}.weight")))
    put("ti_norm", norm_vec(one("txt_in.norm.weight")))
    put("zero", np.zeros(EL, bfloat16))
    w = projector_weights(get_dit)
    for i in range(N_TAPS):
        v = np.zeros(EL, bfloat16)
        v[:2] = np.array([w[i] - 1 if i == 0 else w[i]], np.float32).view(np.uint16).view(bfloat16)
        put(f"proj{i}", v)
    kp.fill_te_params(put, norm_vec, ewp, get_te, TE_LAYERS, TE_LAYERS + 1,
                      qk_params=lambda wq, wk: ewp.qwen_qk_params(wq, wk, TE_THETA))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024) -> fx.ZPlan:
    """A token bucket: the text phase and `steps` steps over `tokens` image rows (a multiple of
    512), no VAE. An op that takes runtime parameters has "heads": {slot: HEAD_VALUES name}.
    pl.meta["host_ops"]: the layerwise attention before op "before_op" (schedule "host_ops")."""
    N, M = tokens, tokens + L_TXT
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "XT": TE_ROWS * TE_PAD, "ZT": TE_ROWS * TE_PAD, "QT": TE_ROWS * (TE_Q + 2 * TE_KV), "OT": TE_ROWS * TE_Q,
        "AT": TE_ROWS * TE_PAD, "GT": TE_ROWS * 2 * TE_MLP,
        "CTX": CTX_ROWS * F_LD, "ZL": LW_ROWS * F_LD, "QL": LW_ROWS * LW_QKVG_LD, "OL": LW_ROWS * F_LD,
        "AL": LW_ROWS * F_LD, "FFL": LW_ROWS * 2 * F_MLP_P,
        "F": L_TXT * F_LD, "ZR": L_TXT * F_LD, "QR": L_TXT * RF_QKVG_LD, "OR": L_TXT * F_LD,
        "AR": L_TXT * F_LD, "FFR": L_TXT * 2 * F_MLP_P, "ZI": L_TXT * ZI_LD, "G1": L_TXT * ONE_LD,
        "TXT": L_TXT * H,
        "X": M * H, "Zn": M * H, "QKVG": M * QKVG_LD, "O": M * H, "AO": M * H, "FF": M * 2 * MLP,
        "ZF": N * ONE_LD, "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, j, run):
        return ("buf", "MOD", s * MOD_STEP + j * BLOCK_SLOT + RUN_OFF[run], N_SLOT if run[0] == "n" else G_SLOT)

    def fin(s):
        return ("buf", "MOD", s * MOD_STEP + FIN_OFF, N_SLOT)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    # -- text encoder (once per image: no timestep), the 12 taps into CTX
    rec.phase = "text"
    kp.text_encoder_ops(gemm, ew, op, whole, par, TE_LAYERS, TAPS)
    for o in ops:
        if o["stream"] == "te_attn":
            o["heads"] = {"vl": "te_tokens"}

    # -- text fusion: the layerwise blocks over CTX's tap rows (the residual stream in place)
    ctx = rows("CTX", F_LD, 0, LW_ROWS)
    zl, ql, ol, al, ffl = (whole(n) for n in ("ZL", "QL", "OL", "AL", "FFL"))
    ew("lw_rms", ctx, None, par("lw0_n1"), zl, None, "lw0 norm1")
    pl.meta["host_ops"] = []
    for b in range(LW_BLOCKS):
        gemm("lw_qkvg", zl, f"lw{b}.qkvg", ql, f"lw{b} q|k|v|gate")
        # THE HOST: QL -> OL (layerwise_attention) before the out-projection
        pl.meta["host_ops"].append({"before_op": len(ops), "block": b})
        gemm("lw_out", ol, f"lw{b}.out", al)
        ew("lw_res", ctx, al, par(f"lw{b}_n2"), zl, ctx, f"lw{b} residual + norm2")
        gemm("lw_ffin", zl, f"lw{b}.ffin", ffl)
        gemm("lw_ffout", ffl, f"lw{b}.ffout", al)
        # the last block's "next norm" is not read: any run will do
        ew("lw_res", ctx, al, par("lw1_n1"), zl, ctx, f"lw{b} residual" + (" + lw1 norm1" if b == 0 else ""))

    # -- the projector: F rows 0..479 = sum_i w_i (tap i of encoder token 34 + j)
    F = whole("F")
    pj = (PJ_ROWS - 1) * N_TAPS * F_LD + EL

    def tap(i):
        return ("buf", "CTX", (N_TAPS * PREFIX_TOKENS + i) * F_LD * 2, pj * 2)
    ew("pj0", tap(0), tap(0), par("proj0"), F, None, "projector, tap 0")
    for i in range(1, N_TAPS):
        ew("pj", F, tap(i), par(f"proj{i}"), F, None, f"projector, tap {i}")

    # -- the refiner blocks over F (keys < L), then txt_in -> TXT
    zr, qr, orr, ar, ffr = (whole(n) for n in ("ZR", "QR", "OR", "AR", "FFR"))
    ew("te_rms", F, None, par("rf0_n1"), zr, None, "rf0 norm1")
    for b in range(RF_BLOCKS):
        gemm("rf_qkvg", zr, f"rf{b}.qkvg", qr, f"rf{b} q|k|v|gate")
        ew("rf_qk", qr, qr, par(f"rf{b}_qk"), qr, qr, f"rf{b} q / k norm")
        op("fa", "rf_attn", [qr] * 3 + [orr], f"rf{b} attention", {"vl": "text"})
        ew("rf_sig", orr, qr, None, orr, None, f"rf{b} attention x sigmoid(gate)")
        gemm("rf_out", orr, f"rf{b}.out", ar)
        ew("te_res_rms", F, ar, par(f"rf{b}_n2"), zr, F, f"rf{b} residual + norm2")
        gemm("rf_ffin", zr, f"rf{b}.ffin", ffr)
        gemm("rf_ffout", ffr, f"rf{b}.ffout", ar)
        if b + 1 < RF_BLOCKS:
            ew("te_res_rms", F, ar, par(f"rf{b + 1}_n1"), zr, F, f"rf{b} residual + rf{b + 1} norm1")
        else:
            ew("rf_res_ti", F, ar, par("ti_norm"), whole("ZI"), F, f"rf{b} residual + txt_in norm")
    gemm("ti_l1", whole("ZI"), "ti.l1", whole("G1"), "txt_in.linear_1")
    ew("ti_gelu", whole("G1"), None, None, whole("G1"), None, "txt_in GELU")
    gemm("ti_l2", whole("G1"), "ti.l2", whole("TXT"), "txt_in.linear_2")

    # -- denoising steps
    X, Zn, QKVG, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKVG", "O", "AO", "FF"))
    xi = rows("X", H, 0, N)
    attn_heads = {"vl": "image_rows+text", "gl": "image"}
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", xi, "img_in")
        ew("m512_copy", whole("TXT"), whole("TXT"), par("zero"), rows("X", H, N, L_TXT), None, "text rows -> X")
        ew(f"m{M}_norm", X, X, mod(s, 0, "n1"), Zn, Zn, "l0 norm1")
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            gemm(f"m{M}_qkvg", Zn, f"l{j}.qkvg", QKVG, f"l{j} q|k|v|gate")
            ew(f"m{M}_qkq", QKVG, QKVG, par(f"qk_l{j}"), QKVG, QKVG, f"l{j} q norm + rope", QK_HEADS)
            ew(f"m{M}_qkk", QKVG, QKVG, par(f"qk_l{j}"), QKVG, QKVG, f"l{j} k norm + rope", QK_HEADS)
            op("fa", f"m{M}_attn", [QKVG] * 3 + [O], f"l{j} attention", attn_heads)
            ew(f"m{M}_sig", O, QKVG, None, O, None, f"l{j} attention x sigmoid(gate)")
            gemm(f"m{M}_out", O, f"l{j}.out", AO)
            ew(f"m{M}_gadd", X, AO, mod(s, j, "g1"), X, None, f"l{j} residual (pregate)")
            ew(f"m{M}_norm", X, X, mod(s, j, "n2"), Zn, Zn, f"l{j} norm2")
            gemm(f"m{M}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{M}_ffout", FF, f"l{j}.ffout", AO)
            if not last:
                ew(f"m{M}_gadd", X, AO, mod(s, j, "g2"), X, None, f"l{j} residual (postgate)")
                ew(f"m{M}_norm", X, X, mod(s, j + 1, "n1"), Zn, Zn, f"l{j + 1} norm1")
            else:                                # the text rows' last residual is not read
                ew(f"m{N}_gadd", xi, rows("AO", H, 0, N), mod(s, j, "g2"), xi, None,
                   f"l{j} residual (postgate), image rows")
                ew(f"m{N}_fin", xi, xi, fin(s), whole("ZF"), whole("ZF"), "final_layer norm")
        gemm(f"m{N}_final", whole("ZF"), "final", rows("V", V_LD, 0, N), "final_layer.linear")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def host_ops(pl: fx.ZPlan) -> list[dict]:
    """The schedule's host actions: before op `before_op` of the text phase the host runs
    layerwise_attention of block `block` from QL into OL."""
    return [{"before_op": h["before_op"], "kind": "layerwise_attention", "block": h["block"],
             "in": "QL", "in_row_elems": LW_QKVG_LD, "q_col": 0, "k_col": F_HID, "v_col": 2 * F_HID,
             "gate_col": 3 * F_HID, "out": "OL", "out_row_elems": F_LD, "rows_per_token": N_TAPS,
             "first_token": PREFIX_TOKENS, "tokens": "text", "heads": F_HEADS, "head_dim": HD,
             "eps": NORM_EPS, "norm_q": f"text_fusion.layerwise_blocks.{h['block']}.attn.norm_q.weight",
             "norm_k": f"text_fusion.layerwise_blocks.{h['block']}.attn.norm_k.weight",
             "norm_weight": "1 + w (host.bin)"} for h in pl.meta["host_ops"]]


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format; an op with
    runtime parameters has a fifth element, its heads)."""
    buffers = dict(pl.buffers)
    N = pl.tokens
    Tp = EULER_ROWS * euler_elems(N)

    ops = fx.schedule_ops(pl)
    return {
        "model": "krea2", "tokens": N, "steps": pl.steps, "text_tokens": L_TXT,
        # a LAT row and how much of it is the latent: the rest is the ones column and zeros
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        # MOD and DT of the plan's step count: the bundle's files (the engine writes both again
        # for another count, from transformer_host.bin); every other buffer starts zeroed
        "init": fx.step_init(pl),
        # [buffer, first element, element stride, count]: bf16 1.0, written when the buffers are
        # made (LAT's again whenever the host rewrites the latents)
        "ones": [["LAT", LAT_ONE, LAT_LD, Tp], ["ZF", H, ONE_LD, N], ["ZI", ZI_ONE, ZI_LD, L_TXT],
                 ["G1", H, ONE_LD, L_TXT]],
        "inputs": {
            # XT rows 0..n-1: the embeddings of PROMPT_PREFIX + prompt (one string, at most
            # te_rows - 5 tokens) and the 5 suffix ids; rows n..511 <|endoftext|>
            "tokens": "XT", "token_row_elems": TE_PAD, "te_rows": TE_ROWS, "pad_id": PAD_ID,
            "prompt_prefix": PROMPT_PREFIX, "suffix_ids": list(SUFFIX_IDS), "prefix_tokens": PREFIX_TOKENS,
            "max_prompt_tokens": MAX_PROMPT, "latents": "LAT",
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "host_ops": host_ops(pl),
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# The VAE: Qwen-Image's, bf16-equal tensor for tensor to Anima's qwen_image_vae (and the latent
# format's std / mean are Anima's): Anima's configuration, its packing and its schedule.
def plan_vae(R: int = 512) -> fx.ZPlan:
    import anima_pipeline as ap
    return ap.plan_vae(R)


def vae_schedule(pl: fx.ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    import anima_pipeline as ap
    return ap.vae_schedule(pl, table, index, weight_bytes, block_bytes) | {"model": "krea2"}


# ---------------------------------------------------------------------------- streams

GAP0 = fx.GAP0                               # a DF_GAP set's stream without a key gap


def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = xk.qwen3_te_streams(TE_ROWS, hidden=TE_HID, heads=TE_HEADS, kv_heads=TE_KV_HEADS,
                              mlp=TE_MLP, pad=TE_PAD)

    def lda(M):
        return {"lda": F_LD, "a_size": M * F_LD}
    for pre, M, qn, what in (("lw", LW_ROWS, LW_QKVG_LD, "text_fusion.layerwise"),
                             ("rf", L_TXT, RF_QKVG_LD, "text_fusion.refiner")):
        out[f"{pre}_qkvg"] = dict(M=M, K=F_HID, N=qn, layout=lda(M), role=f"{what} q|k|v|gate")
        out[f"{pre}_out"] = dict(M=M, K=F_HID, N=F_LD, layout=lda(M), role=f"{what} to_out")
        out[f"{pre}_ffin"] = dict(M=M, K=F_HID, N=2 * F_MLP_P, layout=lda(M) | {"epi": {"first_cb": 0}},
                                  role=f"{what} ff gate|up (6912 -> 7168)")
        out[f"{pre}_ffout"] = dict(M=M, K=F_MLP_P, N=F_LD, layout={"a_gather": True}, role=f"{what} ff down")
    out["ti_l1"] = dict(M=L_TXT, K=ZI_LD, N=H, layout={"ldc": ONE_LD, "c_size": L_TXT * ONE_LD},
                        role="txt_in.linear_1 (bias row 3072)")
    out["ti_l2"] = dict(M=L_TXT, K=ONE_LD, N=H, role="txt_in.linear_2 (bias row 6144)")
    for N in buckets:
        R = N + L_TXT
        out[f"m{R}_qkvg"] = dict(M=R, K=H, N=QKVG_LD, role=f"block q|k|v|gate, {R} rows")
        out[f"m{R}_out"] = dict(M=R, K=H, N=H, role=f"block to_out, {R} rows")
        out[f"m{R}_ffin"] = dict(M=R, K=H, N=2 * MLP, layout={"epi": {"first_cb": 0}}, role=f"block ff gate|up, {R} rows")
        out[f"m{R}_ffout"] = dict(M=R, K=MLP, N=H, layout={"a_gather": True}, role=f"block ff down, {R} rows")
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=H, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="img_in (K 128 -> 512, bias row 64)")
        out[f"m{N}_final"] = dict(M=N, K=ONE_LD, N=V_LD, role="final_layer.linear (N 64 -> 1024, bias row 6144)")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """Every stream of the set carries its key gap (GAP0: none): the set is a DF_GAP build."""
    out = {
        "te_attn": dict(L=TE_ROWS, heads=TE_HEADS, kv_heads=TE_KV_HEADS, causal=1, valid_len=TE_ROWS,
                        layout=dict(qkv_ld=TE_Q + 2 * TE_KV, k_col=TE_Q, v_col=TE_Q + TE_KV, o_ld=TE_Q),
                        role="text_encoder.attention") | GAP0,
        "rf_attn": dict(L=L_TXT, heads=F_HEADS, kv_heads=F_HEADS, causal=0, valid_len=0,
                        layout=dict(qkv_ld=RF_QKVG_LD, k_col=F_LD, v_col=2 * F_LD, o_ld=F_LD),
                        role="text_fusion.refiner attention (keys < L)") | GAP0,
    }
    for N in buckets:
        out[f"m{N + L_TXT}_attn"] = dict(L=N + L_TXT, heads=HEADS, kv_heads=KV_HEADS, causal=0, valid_len=0,
                                         layout=dict(qkv_ld=QKVG_LD, k_col=K_COL, v_col=V_COL, o_ld=H),
                                         gap_lo=GL_BASE, gap_hi=N,
                                         role="block attention (keys < N + L, not [T, N))")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    """dit_ew specs at EL = 3072, EW_ROPE=krea (EW_ENV)."""
    el = EL

    def view(T, ld, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def rms(T, ld_y=F_LD):
        return {"op": "ln_mod", "norm": "rms", "W": F_HID, "a": view(T, F_LD), "y": view(T, ld_y),
                "p_off": el, "n_par": 1, "idx": {"scale": 0},
                "sizes": {"X": T * F_LD, "B": el, "P": 3 * el, "Y": T * ld_y, "Z": el}}

    def res(T, ld_y=F_LD):
        return {"op": "res_ln_mod", "norm": "rms", "unit_gate": 1, "W": F_HID, "a": view(T, F_LD),
                "b": view(T, F_LD), "y": view(T, ld_y), "z": view(T, F_LD), "p_off": el, "n_par": 1,
                "idx": {"scale": 0},
                "sizes": {"X": T * F_LD, "B": T * F_LD, "P": 3 * el, "Y": T * ld_y, "Z": T * F_LD}}

    def norm2(T, ld_y):
        # a 6144 row's two elements on one core; run [slack | scale (2) | shift (2) | slack]
        return {"op": "res_ln_mod", "norm": "rms2", "a": view(T, H), "b": view(T, H, el),
                "y": view(T, ld_y), "z": view(T, ld_y, el), "p_off": el, "n_par": 4,
                "idx": {"scale": 0, "shift": 2},
                "sizes": {"X": T * H, "B": T * H, "P": 6 * el, "Y": T * ld_y, "Z": T * ld_y}}

    def gadd(T):
        return {"op": "gadd", "a": view(T, H, 0, 2), "b": view(T, H, 0, 2), "y": view(T, H, 0, 2),
                "p_off": 0, "n_par": 1, "p_split": 1, "idx": {"gate": 0},
                "sizes": {"X": T * H, "B": T * H, "P": 2 * el, "Y": T * H, "Z": el}}

    def qk(T, a_off, b_off, heads, bq, bk):
        return {"op": "qk", "rope": "krea", "a": view(T, QKVG_LD, a_off), "b": view(T, QKVG_LD, b_off),
                "y": view(T, QKVG_LD, a_off), "z": view(T, QKVG_LD, b_off), "p_off": el, "n_par": 3,
                "tok0": 0, "grid_w": GW_BASE, "n_img": NI_BASE, "heads": heads, "b_q_heads": bq,
                "b_k_heads": bk, "sizes": {k: T * QKVG_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}

    # klein's text encoder streams at this element (its shape is this encoder's; positions are
    # the rows: no n_txt), the 12 taps into CTX: tap i of token t is CTX row 12 t + i
    te = xk.klein_ew_streams([], hidden=el, mlp=3 * el, text_tokens=TE_ROWS, patch_px=16, te=xk.TE_4B)
    out = {"te_rms": te["te_rms"], "te_res_rms": te["te_res_rms"], "te_qk": te["te_qk"]}
    for i, k in enumerate(TAPS):
        out[f"te_tap{k}"] = {
            "op": "res_ln_mod", "norm": "rms", "unit_gate": 1, "W": TE_HID, "a": view(TE_ROWS, el),
            "b": view(TE_ROWS, el), "y": view(TE_ROWS, el), "z": view(TE_ROWS, N_TAPS * F_LD, F_LD * i),
            "p_off": el, "n_par": 1, "idx": {"scale": 0},
            "sizes": {"X": TE_ROWS * el, "B": TE_ROWS * el, "P": 3 * el, "Y": TE_ROWS * el,
                      "Z": CTX_ROWS * F_LD}}
    out["lw_rms"], out["lw_res"] = rms(LW_ROWS), res(LW_ROWS)
    pj = (PJ_ROWS - 1) * N_TAPS * F_LD + el
    out["pj0"] = {"op": "euler", "a": view(PJ_ROWS, N_TAPS * F_LD), "b": view(PJ_ROWS, N_TAPS * F_LD),
                  "y": view(PJ_ROWS, F_LD), "p_off": el, "n_par": 1,
                  "sizes": {"X": pj, "B": pj, "P": 3 * el, "Y": PJ_ROWS * F_LD, "Z": el}}
    out["pj"] = {"op": "euler", "a": view(PJ_ROWS, F_LD), "b": view(PJ_ROWS, N_TAPS * F_LD),
                 "y": view(PJ_ROWS, F_LD), "p_off": el, "n_par": 1,
                 "sizes": {"X": PJ_ROWS * F_LD, "B": pj, "P": 3 * el, "Y": PJ_ROWS * F_LD, "Z": el}}
    # the refiner's q / k: per-head RMSNorm, no RoPE (n_img 0); A = q (20 heads, 4 zero heads copied),
    # B = k (20 heads, 4 copied)
    out["rf_qk"] = {"op": "qk", "rope": "krea", "a": view(L_TXT, RF_QKVG_LD), "b": view(L_TXT, RF_QKVG_LD, F_LD),
                    "y": view(L_TXT, RF_QKVG_LD), "z": view(L_TXT, RF_QKVG_LD, F_LD), "p_off": el, "n_par": 3,
                    "tok0": 0, "grid_w": 1, "n_img": 0, "heads": F_HEADS, "b_q_heads": 0, "b_k_heads": F_HEADS,
                    "sizes": {k: L_TXT * RF_QKVG_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}
    out["rf_sig"] = {"op": "sigmul", "a": view(L_TXT, F_LD), "b": view(L_TXT, RF_QKVG_LD, 3 * F_LD),
                     "y": view(L_TXT, F_LD),
                     "sizes": {"X": L_TXT * F_LD, "B": L_TXT * RF_QKVG_LD, "P": el, "Y": L_TXT * F_LD, "Z": el}}
    out["rf_res_ti"] = res(L_TXT, ZI_LD)
    out["ti_gelu"] = {"op": "gelu", "a": view(L_TXT, ONE_LD, 0, 2), "y": view(L_TXT, ONE_LD, 0, 2),
                      "sizes": {"X": L_TXT * ONE_LD, "B": el, "P": el, "Y": L_TXT * ONE_LD, "Z": el}}
    # TXT -> X's text rows: euler with dt 0 (y = a exactly)
    out["m512_copy"] = {"op": "euler", "a": view(L_TXT, H, 0, 2), "b": view(L_TXT, H, 0, 2),
                        "y": view(L_TXT, H, 0, 2), "p_off": el, "n_par": 1,
                        "sizes": {"X": L_TXT * H, "B": L_TXT * H, "P": 3 * el, "Y": L_TXT * H, "Z": el}}
    for N in buckets:
        M = N + L_TXT
        out[f"m{M}_norm"], out[f"m{M}_gadd"] = norm2(M, H), gadd(M)
        out[f"m{M}_qkq"] = qk(M, 0, el, el // HD, el // HD, 0)              # q heads 0-23 | 24-47
        out[f"m{M}_qkk"] = qk(M, G_COL, K_COL, 0, 0, KV_HEADS)               # gate (copied) | k, v
        out[f"m{M}_sig"] = {"op": "sigmul", "a": view(M, H, 0, 2), "b": view(M, QKVG_LD, G_COL, 2),
                            "y": view(M, H, 0, 2),
                            "sizes": {"X": M * H, "B": M * QKVG_LD, "P": el, "Y": M * H, "Z": el}}
        out[f"m{N}_gadd"], out[f"m{N}_fin"] = gadd(N), norm2(N, ONE_LD)
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role)."""
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def vae_streams(R: int = 512) -> dict[str, dict]:
    """{set: {stream: spec}} of the VAE configuration: Anima's, its attention stream with GAP0 (the
    fa set is one DF_GAP build)."""
    import anima_pipeline as ap
    out = ap.vae_streams(R)
    out["fa"] = {n: sp | GAP0 for n, sp in out["fa"].items()}
    return out


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: every attention's valid length, the
    blocks' key gap (gl), the blocks' qk streams' grid width and image tokens."""
    return fx.head_slots(sets, qk=("gw", "ni"))


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what an image in a bucket can need. vl: the encoder's tokens
    (39..512), the text rows (5..478) and N + L; gl / ni: the image's tokens; gw: the grid width."""
    out = {"vl": {}, "gw": {}, "ni": {}, "gl": {}}
    sfx = len(SUFFIX_IDS)
    for N in buckets:
        out["vl"][N] = sorted(set(range(PREFIX_TOKENS + sfx, TE_ROWS + 1)) | set(range(sfx, TEXT_MAX + 1))
                              | set(range(N + sfx, N + TEXT_MAX + 1)))
        out["gw"][N] = fx.grid_values(grid_min, grid_max)
        out["ni"][N] = out["gl"][N] = list(range(fx.first_token(N, buckets), N + 1))
    return out


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, "
              f"host ops before {[h['before_op'] for h in pl.meta['host_ops']]}")
        print(*fx.phase_lines(pl), fx.streams_line(bucket_streams([N])), sep="\n")
    print(fx.vae_line(plan_vae(), vae_streams()))

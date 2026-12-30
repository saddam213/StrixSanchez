r"""ideogram_pipeline: Ideogram 4.6 dev with the TurboTime few-step deltas merged (akhaliq/Ideogram-4.6-dev-TurboTime's
ideogram_4.6_turbotime_bf16.safetensors; diffusers' Ideogram46Transformer2DModel and Ideogram46Pipeline are the
reference) text-to-image on the NPU -- the schedule of a token bucket (the denoising steps; the text path is the
CPU's), the VAE's own configuration (FLUX.2's decoder with Ideogram's BatchNorm), the weight packing, the parameter
buffers and the stream specs, on the kernel sets klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew; dit_conv /
vae_ew for the VAE). Read moss_pipeline and krea2_pipeline first.

The transformer: hidden 4608 = 18 heads of 256, 34 single-stream blocks over [text | image], no biases in the
blocks, sandwich norms:
    x += tanh(g_a) * RMSNorm(o(attn(RMSNorm(x) w1 (1 + s_a)))) w2        attn: q / k RMSNorm per head, MRoPE
    x += tanh(g_f) * RMSNorm(w2(silu(w1 n) * w3 n)) w4,  n = RMSNorm(x) w3n (1 + s_f)        (MLP 12288)
(RMSNorm eps 1e-5.) The modulation depends on the timestep only: a = silu(adaln_proj(t_embedding(t))) [512], each
block's (s_a, g_a, s_f, g_f) = its adaln_modulation(a) [4 x 4608]; the final layer is LayerNorm(x) (1 + its
adaln_modulation(silu(a))) (no affine, eps 1e-6), then linear 4608 -> 128 with a bias. t = 1 - sigma (0 is noise),
t_embedding = MLP(sin | cos of 1e4 t f_i), f_i = exp(-ln(1e4) i / 2303), i < 2304.

MRoPE (rotate-half, theta 5e6, 128 frequency pairs f_i = 5e6^(-i / 128)): a text token at (p, p, p), p its index
in the prompt (every pair turns by p f_i); an image token (h, w) at 65536 + (0, h, w): pair i turns by (65536 +
c_i) f_i, c_i = h for i < 60 with i % 3 == 1, w for i < 60 with i % 3 == 2, else 0. q / k channels are permuted
at pack time so pair (i, i + 128) of a head is (2 i, 2 i + 1) (dit_ew EW_ROPE=ideogram turns interleaved pairs).

Widths. dit_ew's element is 2304 (EW_EL=2304, EW_ROPE=ideogram): a 4608 row is two elements, normed on one core
(Krea 2's rms2: the row's halves as A and B, 4 parameter elements). dit_gemm's N % 1024: the hidden buffers X,
AO, TXT and ZF are 5120 wide (columns 4608.. zero; ZF's 4608 a ones column for the final bias); Zn and O are 4608
wide (dit_gemm's K = 4608). The fused input GEMM is [q 4608 | k 4608 | v 4608 | 512 zero] (N 14336). FF w1|w3
fused with dit_gemm's SwiGLU epilogue (N 24576), w2 gathered (K 12288). Attention: dit_fa at head dim 256 (the
whole fa set: DF_DFULL 256).

Sublayer boundary, three dit_ew ops (no op reads four elements of a row): bnorm (AO = RMSNorm(AO) w2 tanh(g), rms2
in place), add (X += AO: euler with dt 1 over E = 2 views), norm (Zn = RMSNorm(X) w1 (1 + s), rms2 into Zn).

Text, on the CPU, once per prompt (ideogram_text.hpp, export_ideogram_text.py): Qwen3-VL-8B's language model over
the chat-templated prompt (<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n), its hidden states after
layers 0, 3, .., 33 and 35 (13 x 4096, dim-major), RMSNorm(53248), llm_cond_proj, plus the text rows' indicator
embeddings: TXT [512, 5120], the prompt's L rows (L <= 512), zero after.

Rows. [text 512 | image N], M = 512 + N (MOSS-Image's): the text window and the bucket's N image rows (T <= N in
use, any grid). The text rows are copied from TXT at the start of every step (dit_ew euler with dt 0). Attention
keys: [0, L) and [512, 512 + T) -- valid length 512 + T and dit_fa's key gap [L, 512) (a DF_GAP set).

Per step, in dispatch order:
    x_emb: LAT -> X rows 512.. (bias and the image rows' indicator embeddings via LAT's ones column); TXT -> X rows
    0..511; norm of block 0; 34 blocks (the last one's FF bnorm and add over the image rows only, then the final
    LayerNorm into ZF); final -> V; euler LAT += dt_s V
    (the VAE is its own configuration, FLUX.2's decoder with Ideogram's BatchNorm statistics: the engine decodes in
    512 px tiles)

LAT rows are [128 values | 1.0 at column 128 | zeros], 256 apart: token (h, w) row-major, value (2 dy + dx) * 32 +
c = channel c of latent pixel (2 h + dy, 2 w + dx) -- the pipeline's own packing, so x_emb and final are the
checkpoint's matrices; the VAE's latent_in applies Ideogram's BatchNorm in that order (ideogram_latent_in).

Sigmas: the pipeline's logit-normal schedule, resolution-aware: mu = 1.25 + 0.25 ln(pixels / 512^2), std 2.25,
sigma_k = expit(mu + std ndtri(1 - k / steps)) clamped to the logsnr range, k < steps, then 0 -- it depends on the
image's size, so MOD and DT are made per (steps, tokens) (pixels = 256 tokens).

Modulation is the host's (MOD, ideogram_mod_params, from transformer_host.bin): per step and block four runs
n1 = w1 (1 + s_a), ba = w2 tanh(g_a), n2 = w3n (1 + s_f), bf = w4 tanh(g_f), each [slack | scale 4608 | shift 4608
(zero) | slack] on its own 4 KiB pages, then the final run (1 + scale_f). dt = sigma_s - sigma_{s+1} (the output is
the velocity towards the data: scheduler.step(-v)).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "Ideogram-4.6-TurboTime-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)
# the edit configurations e<N> (export_flex_kernels --edits): up to the largest image (1024 x 1024)
DEFAULT_EDITS = tuple(range(1024, 4096 + 1, 512))

# ---------------------------------------------------------------------------- shape

H = 4608                                     # transformer hidden: two dit_ew elements
EL = 2304                                    # dit_ew's row element
H_LD = 5120                                  # X, AO, TXT, ZF rows (dit_gemm N % 1024)
HEADS, HD = 18, 256
QKV_LD = 14336                               # [q 4608 | k 4608 | v 4608 | 512 zero]
K_COL, V_COL = H, 2 * H
MLP = 12288
N_LAYERS = 34
L_TXT = 512                                  # text rows (the templated prompt's tokens, at most)
TEXT_DIM = 53248                             # 13 taps x 4096 (llm_cond_proj's input)
LAT_CH, LAT_LD, LAT_ONE = 128, 256, 128      # a token's values, the row, x_emb's bias column
V_LD = 1024                                  # final's N: 128 real columns
ONE_LD = H_LD                                # ZF rows: the final's bias at the ones column H
EULER_ROWS = EL // 128                       # tokens per euler element (18)
STEPS = 4                                    # TurboTime's recommended count
PATCH_PX = 16                                # a token is 16 x 16 px (VAE x8, patch 2)
SIZE_STEP = 16
MU, STD, ALPHA = 1.25, 2.25, 0.25            # the pipeline's schedule (mu at 512 x 512, its resolution shift)
LOGSNR_MIN, LOGSNR_MAX = -15.0, 18.0
BASE_PIXELS = 512 * 512
TRAIN_STEPS = 1000
THETA = 5e6
IMAGE_POS = 65536                            # IMAGE_POSITION_OFFSET
PROMPT_PREFIX = "<|im_start|>user\n"
SUFFIX_IDS = (151645, 198, 151644, 77091, 198)   # <|im_end|>\n<|im_start|>assistant\n
CHAT_TEMPLATE = PROMPT_PREFIX + "{prompt}<|im_end|>\n<|im_start|>assistant\n"

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported), and dit_fa's head
# dimension (the whole fa set's).
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "ideogram"}
FA_HD = HD

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as the base value a
# stream is built with and the value of its probe build.
from flex_plan import (  # noqa: E402  (the base values most families share; their probes: flex_plan.head_slots)
    GW_BASE,                                 # dit_ew qk: grid_w
    GL_BASE,                                 # dit_fa (DF_GAP): gap_lo, L
)
QK_HEADS = {"gw": "grid_w"}
ATTN_HEADS = {"vl": "text_rows+image", "gl": "text"}

# What the engine sets a head to, by the name an op's "heads" gives (the schedule repeats it).
HEAD_VALUES = {
    "text": "L, the templated prompt's tokens (the text rows, <= 512)",
    "text_rows+image": "512 + T",
    "grid_w": "the image's width in tokens (px / 16)",
}

# ---------------------------------------------------------------------------- modulation

PAGE = 4096
MOD_RUNS = ("n1", "ba", "n2", "bf")
RUN_BYTES = 6 * EL * 2                       # [slack | scale x2 | shift x2 | slack]
RUN_SLOT = RUN_BYTES + (-RUN_BYTES) % PAGE   # every run on its own pages (a view starts on a page)
BLOCK_SLOT = len(MOD_RUNS) * RUN_SLOT
FIN_OFF = N_LAYERS * BLOCK_SLOT
MOD_STEP = FIN_OFF + RUN_SLOT                # bytes per step
DT_SLOT = kp.DT_SLOT * EL * 2 + (-(kp.DT_SLOT * EL * 2)) % PAGE   # bytes: slack, dt (fp32), slack, pad
MOD_CHUNKS = ("scale_msa", "gate_msa", "scale_mlp", "gate_mlp")


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens


# ---------------------------------------------------------------------------- edits

EDIT_NOTES = """An edit's configuration e<N> (plan(refs=R)): N image rows and R = ref_rows(N) reference rows.
The checkpoint edits natively (Ideogram46Pipeline reference_images): a reference is VAE-encoded, normalised by the
VAE's BatchNorm and packed by patch 4 into tokens of 32 x 32 px (512 values: a quarter of the image's tokens for a
reference of the image's size), and enters as rows between the text and the image:
    row = ref_latent_proj(token) + embed_image_indicator[0] + reference_latent_indicator[1]
at MRoPE position (b, b + y, b + x), b = L (the prompt's tokens), (y, x) its place in the reference's grid. The rows
run through every block like any other row (the same modulation, full joint attention); only the image rows are read.

Rows [text 512 | references R | image N], M = 512 + R + N. The reference's tokens sit at the END of their part (rows
512 + R - rT .. 512 + R), so the attention's keys are [0, L) and [512 + R - rT, 512 + R + T): ONE masked range
[L, 512 + R - rT), both ends set by heads (gl, gh), and the valid length (vl). R is 512 for N <= 2048 and 1024 above,
so M is the row count of the bucket N + R: every GEMM stream and every row norm / residual stream is that bucket's.

The reference rows are constant over the steps: the host makes them once per image (REFX, as TXT) and every step
copies them into X (dit_ew euler with dt 0).

MRoPE without a kernel change: an image row is BASE (the table of 65536 f_i in the qk run) turned by (0, h, w), so a
reference row is the SAME row class with BASE = the table of b f_i. The qk op runs per part: the text rows (PARAMS),
the reference rows with PARAMR (the blocks' q / k norm weights again, BASE written by the host for the prompt's b =
L; rows before n_txt = R - rT are the part's padding), the image rows (PARAMS). One reference only: a second one's
base b + 1 + max(gh, gw) would need a table of its own per reference (a kernel change: pick BASE by k / n_img).

The text-to-image streams and schedules are untouched: an edit adds the streams e<M>_attn (dit_fa with gap_hi from a
head), m512_qkt<e>, m<R>_qkr<e>, m<N>_qki<e> (and m<R>_copy when R is not 512) and its own buffers REFX and PARAMR."""

REF_PATCH = 4                                # the references' patch (the image's is 2)
REF_PX = 32                                  # a reference token's pixels a side
REF_VALUES = 512                             # its values: 32 channels x 4 x 4, (dy, dx, c)
MAX_REFS = 1
GH_BASE, GH_PROBE = 19, 85                   # dit_fa (DF_GAP): gap_hi (FLUX.3's edit values)
CP_BASE, CP_PROBE = fx.CP_BASE, fx.CP_PROBE  # dit_ew qk: n_txt (the reference part's padding rows)
REF_QK_HEADS = {"cp": "ref_lead", "gw": "ref_grid_w"}
EDIT_ATTN_HEADS = {"vl": "edit_rows+image", "gl": "text", "gh": "edit_gap"}
EDIT_HEAD_VALUES = {
    "ref_lead": "R - rT: the reference part's padding rows (its qk rows before it are not reference tokens)",
    "ref_grid_w": "the reference's width in its tokens (px / 32)",
    "edit_gap": "512 + R - rT: the joint attention's masked keys end (from the prompt's L)",
    "edit_rows+image": "512 + R + T: the joint attention's valid length",
}
# the tensors the host makes the reference rows from (bf16 in transformer_edit_host.bin, as the checkpoint has them)
REF_HOST = ("ref_latent_proj.weight", "ref_latent_proj.bias", "embed_image_indicator.weight",
            "reference_latent_indicator.weight")


def ref_rows(tokens: int) -> int:
    """R of the edit configuration e<tokens>: a reference of the image's size has a quarter of its tokens."""
    return 512 if tokens <= 2048 else 1024


class EditPlan(fx.ZPlan):
    """An edit's plan: its key is e<N> (the image's rows), refs its reference rows R."""

    def __init__(self, *args, refs: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.refs = refs

    @property
    def key(self) -> str:
        return f"e{self.tokens}"


def ref_param_table() -> tuple[dict[str, tuple[int, int]], int]:
    """PARAMR: every block's qk run again (the reference rows' BASE table is the host's)."""
    return kp.param_table([(f"qk_l{j}", QK_PAR + 2) for j in range(N_LAYERS)], EL)


def ref_base_table(b: int) -> np.ndarray:
    """fp32 [256]: cos[128], sin[128] of b f_i -- a reference's BASE (make_test.py ideogram_rope_tables' of 65536)."""
    return ew_params().ideogram_rope_tables(b)[:HD].copy()


def ref_table_offsets() -> list[int]:
    """The byte offset of every block's BASE table in PARAMR: after the run's slack element and its wq / wk."""
    table, _ = ref_param_table()
    return [table[f"qk_l{j}"][0] + (EL + 2 * HD) * 2 for j in range(N_LAYERS)]


def fill_ref_params(get_dit, b: int | None = None) -> np.ndarray:
    """PARAMR contents (bf16): fill_params' qk runs; with b, the BASE tables of a prompt of b tokens (what the host
    writes per image), else the image's (the file's: every table is written before it is read)."""
    ewp = ew_params()
    table, total = ref_param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    perm = head_perm()
    for j in range(N_LAYERS):
        p = f"layers.{j}.attention."
        put(f"qk_l{j}", ewp.ideogram_qk_params(get_dit(p + "norm_q.weight")[perm], get_dit(p + "norm_k.weight")[perm]))
    if b is not None:
        base = ref_base_table(b).view(np.uint16).view(bfloat16)
        for off in ref_table_offsets():
            out[off // 2:off // 2 + base.size] = base
    return out


def ref_embed(get, tokens: np.ndarray) -> np.ndarray:
    """The reference rows of tokens [n, 512] (float32 [n, 4608], bf16 values as the bf16 model has them):
    ref_latent_proj, then the two indicator embeddings of a reference row, each sum rounded."""
    x = bf(bf(tokens) @ get("ref_latent_proj.weight").T + get("ref_latent_proj.bias"))
    x = bf(x + get("embed_image_indicator.weight")[0])
    return bf(x + get("reference_latent_indicator.weight")[1])


bf = fx.bf                                   # float32 of bf16(x), round to nearest even


def linspace64(start: float, end: float, steps: int) -> np.ndarray:
    """torch.linspace in float64 (ATen's: the first half from start, the second half back from end)."""
    if steps == 1:
        return np.array([start], np.float64)
    step = (end - start) / (steps - 1)
    i = np.arange(steps)
    return np.where(i < steps // 2, start + step * i, end - step * (steps - 1 - i)).astype(np.float64)


def ndtri(p: float) -> float:
    """The inverse of the standard normal CDF in float64 (Wichura's AS241, the stdlib's), +-inf at 0 and 1."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    return NormalDist().inv_cdf(p)


def expit(y: float) -> float:
    if y == math.inf:
        return 1.0
    if y == -math.inf:
        return 0.0
    return 1.0 / (1.0 + math.exp(-y))


def schedule_mu(tokens: int) -> float:
    """The resolution-aware mean: mu + alpha ln(pixels / 512^2), pixels = 256 tokens."""
    return MU + ALPHA * math.log(tokens * PATCH_PX * PATCH_PX / BASE_PIXELS)


def ideogram_sigmas(steps: int = STEPS, tokens: int = 4096) -> np.ndarray:
    """The pipeline's sigmas, terminal 0 appended (float32, steps + 1 values): _logit_normal_sigmas in float64 at
    the image's mu, cast to float32 (FlowMatchEulerDiscreteScheduler, shift 1, takes them as they are)."""
    mu = schedule_mu(tokens)
    t_min = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX))
    t_max = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN))
    t = np.array([min(max(1.0 - expit(mu + STD * ndtri(s)), t_min), t_max)
                  for s in linspace64(0.0, 1.0, steps + 1)], np.float64)
    sig = (1.0 - t)[::-1][:-1].astype(np.float32)
    return np.append(sig, np.float32(0)).astype(np.float32)


def model_time(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """The transformer's timestep: bf16(1 - float32(float32(sigma * 1000) / 1000)), as float32."""
    steps = len(sig) - 1 if steps is None else steps
    t = np.asarray(sig[:steps], np.float32) * np.float32(TRAIN_STEPS)
    return bf(np.float32(1) - (t / np.float32(TRAIN_STEPS)).astype(np.float32))


silu = fx.silu32


def adaln_input(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """a [steps, 512] as the bf16 model has it: silu(adaln_proj(t_embedding(t))), every module's output rounded
    to bf16."""
    tm = model_time(sig, steps)
    scaled = (np.float32(1e4) * tm).astype(np.float32)
    half = H // 2
    freq = np.exp(np.arange(half, dtype=np.float32) * np.float32(-math.log(1e4) / (half - 1))).astype(np.float32)
    ph = (scaled[:, None] * freq[None, :]).astype(np.float32)
    emb = bf(np.concatenate([np.sin(ph), np.cos(ph)], 1))
    h = bf(silu(bf(emb @ get("t_embedding.mlp_in.weight").T + get("t_embedding.mlp_in.bias"))))
    t_cond = bf(h @ get("t_embedding.mlp_out.weight").T + get("t_embedding.mlp_out.bias"))
    return bf(silu(bf(t_cond @ get("adaln_proj.weight").T + get("adaln_proj.bias"))))


def mod_vectors(get, sig: np.ndarray, steps: int | None = None) -> dict:
    """{(block, chunk): float32 [steps, 4608]} (MOD_CHUNKS: 1 + scale and tanh(gate), bf16 values) and
    {("final", "scale")}: 1 + the final layer's scale."""
    a = adaln_input(get, sig, steps)
    out = {}
    for j in range(N_LAYERS):
        m = bf(a @ get(f"layers.{j}.adaln_modulation.weight").T + get(f"layers.{j}.adaln_modulation.bias"))
        for c, name in enumerate(MOD_CHUNKS):
            v = m[:, c * H:(c + 1) * H]
            out[(j, name)] = bf(np.tanh(v)) if name.startswith("gate") else bf(np.float32(1) + v)
    f = bf(bf(silu(a)) @ get("final_layer.adaln_modulation.weight").T + get("final_layer.adaln_modulation.bias"))
    out[("final", "scale")] = bf(np.float32(1) + f)
    return out


def ideogram_mod_params(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MOD for the steps of `sig` (ideogram_sigmas): bf16 [steps * MOD_STEP / 2]. get reads transformer_host.bin's
    tensors (or the checkpoint) as float32."""
    steps = len(sig) - 1 if steps is None else steps
    v = mod_vectors(get, sig, steps)
    out = np.zeros(steps * MOD_STEP // 2, bfloat16)
    runs = {"n1": ("attention_norm1", "scale_msa"), "ba": ("attention_norm2", "gate_msa"),
            "n2": ("ffn_norm1", "scale_mlp"), "bf": ("ffn_norm2", "gate_mlp")}
    for s in range(steps):
        base = s * MOD_STEP // 2
        for j in range(N_LAYERS):
            for r, run in enumerate(MOD_RUNS):
                w, chunk = runs[run]
                p = base + (j * BLOCK_SLOT + r * RUN_SLOT) // 2 + EL
                out[p:p + H] = (get(f"layers.{j}.{w}.weight") * v[(j, chunk)][s]).astype(bfloat16)
        p = base + FIN_OFF // 2 + EL
        out[p:p + H] = v[("final", "scale")][s].astype(bfloat16)
    return out


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_s - sigma_{s+1} as fp32 at its slot's second vector (scheduler.step(-v): x +
    (sigma_next - sigma) (-v))."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2, sign=-1.0)


# transformer_host.bin: what ideogram_mod_params reads (the engine builds MOD for any step count and size), bf16 as the
# checkpoint: the time embedding, adaln_proj, every block's modulation and norm weights, the final modulation.
def host_weight_names() -> list[str]:
    names = [f"t_embedding.{m}.{p}" for m in ("mlp_in", "mlp_out") for p in ("weight", "bias")]
    names += ["adaln_proj.weight", "adaln_proj.bias"]
    for j in range(N_LAYERS):
        names += [f"layers.{j}.adaln_modulation.weight", f"layers.{j}.adaln_modulation.bias"]
        names += [f"layers.{j}.{n}.weight" for n in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2")]
    return names + ["final_layer.adaln_modulation.weight", "final_layer.adaln_modulation.bias"]


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def head_perm() -> np.ndarray:
    """A head's channel order on the NPU: channel 2 i is the model's i, 2 i + 1 its i + 128 (rotate-half pairs
    as interleaved ones)."""
    out = np.empty(HD, np.int64)
    out[0::2], out[1::2] = np.arange(HD // 2), np.arange(HD // 2) + HD // 2
    return out


def qk_perm() -> np.ndarray:
    """The permutation of a q or k projection's 4608 outputs (head_perm in every head)."""
    return (np.arange(HEADS)[:, None] * HD + head_perm()[None, :]).reshape(-1)


def _x_emb(g) -> np.ndarray:
    """input_proj over a LAT row (the pipeline's packing as it is), the bias plus the image rows' indicator
    embeddings (embed_image_indicator[1], reference_latent_indicator[0]) at the ones column."""
    out = _grid(g("input_proj.weight").T, 512, H_LD)
    out[LAT_ONE, :H] = (g("input_proj.bias") + g("embed_image_indicator.weight")[1]
                        + g("reference_latent_indicator.weight")[0])
    return out


def _final(g) -> np.ndarray:
    """final_layer.linear over a ZF row, the bias at its ones column."""
    out = _grid(g("final_layer.linear.weight").T, ONE_LD, V_LD)
    out[H, :LAT_CH] = g("final_layer.linear.bias")
    return out


def _qkv(g, p: str) -> np.ndarray:
    """The fused [q | k | v] projection (the checkpoint's attention.qkv rows: q, k, v), q and k permuted per head,
    zero columns to 14336."""
    w = g(p + "attention.qkv.weight")                 # [13824, 4608]
    q, k, v = w[:H], w[H:2 * H], w[2 * H:]
    perm = qk_perm()
    return _grid(np.concatenate([q[perm], k[perm], v]).T, H, QKV_LD)


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer."""
    sw = kp._pack().interleave_swiglu
    specs = {
        "x_emb": (512, H_LD, _x_emb),
        "final": (ONE_LD, V_LD, _final),
    }
    for j in range(N_LAYERS):
        p = f"layers.{j}."
        specs |= {
            f"l{j}.qkv": (H, QKV_LD, lambda g, p=p: _qkv(g, p)),
            f"l{j}.o": (H, H_LD, lambda g, p=p: _grid(g(p + "attention.o.weight").T, H, H_LD)),
            # silu(w1 x) * w3 x
            f"l{j}.ffin": (H, 2 * MLP, lambda g, p=p: sw(np.concatenate(
                [g(p + "feed_forward.w1.weight"), g(p + "feed_forward.w3.weight")]).T)),
            f"l{j}.ffout": (MLP, H_LD, lambda g, p=p: _grid(g(p + "feed_forward.w2.weight").T, MLP, H_LD)),
        }
    return specs


# ---------------------------------------------------------------------------- parameters

QK_PAR = 3                                   # a qk run's parameter elements (dit_ew EW_ROPE=ideogram)


def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs: every block's qk block, a zero dt (the text rows' copy) and a dt of 1 (the
    residual adds)."""
    return [(f"qk_l{j}", QK_PAR + 2) for j in range(N_LAYERS)] + [("zero", 3), ("one", 3)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def ew_params():
    """dit_ew's parameter builders at EL 2304 (make_test.py reads EW_EL when it is loaded)."""
    return fx.ew_params(EL)


def dt_vec(dt: float) -> np.ndarray:
    """A dit_ew euler parameter element: dt as fp32 at its start."""
    v = np.zeros(EL, bfloat16)
    v[:2] = np.array([dt], np.float32).view(np.uint16).view(bfloat16)
    return v


def fill_params(get_dit) -> np.ndarray:
    """PARAMS contents (bf16): every block's q / k norm weights (permuted per head) with the MRoPE tables, a zero
    dt and a dt of 1."""
    ewp = ew_params()
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    perm = head_perm()
    for j in range(N_LAYERS):
        p = f"layers.{j}.attention."
        put(f"qk_l{j}", ewp.ideogram_qk_params(get_dit(p + "norm_q.weight")[perm], get_dit(p + "norm_k.weight")[perm]))
    put("zero", dt_vec(0.0))
    put("one", dt_vec(1.0))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024, refs: int = 0) -> fx.ZPlan:
    """A token bucket: `steps` steps over `tokens` image rows (a multiple of 512), no VAE. An op that takes
    runtime parameters has "heads": {slot: HEAD_VALUES name}. The text phase is the host's (TXT).
    refs > 0: an edit's configuration (EDIT_NOTES) with `refs` reference rows (ref_rows(tokens))."""
    assert tokens > 0 and tokens % 512 == 0, tokens
    assert refs % 512 == 0, refs
    N, R = tokens, refs
    M = L_TXT + R + N
    I0 = L_TXT + R                               # the image's first row
    Tp = EULER_ROWS * euler_elems(N)
    pl = EditPlan(0, steps, tokens=N, refs=R) if R else fx.ZPlan(0, steps, tokens=N)
    B = pl.buffers
    for n, nb in {
        "TXT": L_TXT * H_LD, "X": M * H_LD, "Zn": M * H, "QKV": M * QKV_LD, "O": M * H, "AO": M * H_LD,
        "FF": M * 2 * MLP, "ZF": N * ONE_LD, "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    }.items():
        B[n] = nb * 2
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()
    if R:
        B["REFX"] = R * H_LD * 2
        pl.meta["ref_params"], B["PARAMR"] = ref_param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, j, run):
        return ("buf", "MOD", s * MOD_STEP + j * BLOCK_SLOT + MOD_RUNS.index(run) * RUN_SLOT, RUN_BYTES)

    def fin(s):
        return ("buf", "MOD", s * MOD_STEP + FIN_OFF, RUN_BYTES)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    def parr(name):
        off, nb = pl.meta["ref_params"][name]
        return ("buf", "PARAMR", off, nb)

    X, Zn, QKV, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKV", "O", "AO", "FF"))
    xi, aoi = rows("X", H_LD, I0, N), rows("AO", H_LD, I0, N)
    # an edit's qk runs per part: (what, first row, rows, stream, the run's view, heads)
    parts = [("text", 0, L_TXT, "m512_qkt", par, None), ("references", L_TXT, R, f"m{R}_qkr", parr, REF_QK_HEADS),
             ("image", I0, N, f"m{N}_qki", par, QK_HEADS)]
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", xi, "input_proj")
        ew("m512_copy", whole("TXT"), whole("TXT"), par("zero"), rows("X", H_LD, 0, L_TXT), None, "text rows -> X")
        if R:
            ew(f"m{R}_copy", whole("REFX"), whole("REFX"), par("zero"), rows("X", H_LD, L_TXT, R), None,
               "reference rows -> X")
        ew(f"m{M}_norm", X, X, mod(s, 0, "n1"), Zn, Zn, "l0 attention_norm1")
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            gemm(f"m{M}_qkv", Zn, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            if R:
                for what, r0, n, stream, run, heads in parts:
                    v = rows("QKV", QKV_LD, r0, n)
                    for e in (0, 1):
                        ew(f"{stream}{e}", v, v, run(f"qk_l{j}"), v, v,
                           f"l{j} q / k norm + rope, {what}, heads {9 * e}-{9 * e + 8}", heads)
                op("fa", f"e{M}_attn", [QKV] * 3 + [O], f"l{j} attention", EDIT_ATTN_HEADS)
            else:
                ew(f"m{M}_qk0", QKV, QKV, par(f"qk_l{j}"), QKV, QKV, f"l{j} q / k norm + rope, heads 0-8", QK_HEADS)
                ew(f"m{M}_qk1", QKV, QKV, par(f"qk_l{j}"), QKV, QKV, f"l{j} q / k norm + rope, heads 9-17", QK_HEADS)
                op("fa", f"m{M}_attn", [QKV] * 3 + [O], f"l{j} attention", ATTN_HEADS)
            gemm(f"m{M}_o", O, f"l{j}.o", AO)
            ew(f"m{M}_bnorm", AO, AO, mod(s, j, "ba"), AO, AO, f"l{j} attention_norm2 x tanh(gate_msa)")
            ew(f"m{M}_add", X, AO, par("one"), X, None, f"l{j} residual (attention)")
            ew(f"m{M}_norm", X, X, mod(s, j, "n2"), Zn, Zn, f"l{j} ffn_norm1")
            gemm(f"m{M}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{M}_ffout", FF, f"l{j}.ffout", AO)
            if not last:
                ew(f"m{M}_bnorm", AO, AO, mod(s, j, "bf"), AO, AO, f"l{j} ffn_norm2 x tanh(gate_mlp)")
                ew(f"m{M}_add", X, AO, par("one"), X, None, f"l{j} residual (ffn)")
                ew(f"m{M}_norm", X, X, mod(s, j + 1, "n1"), Zn, Zn, f"l{j + 1} attention_norm1")
            else:                                # the text rows' last residual is not read
                ew(f"m{N}_bnorm", aoi, aoi, mod(s, j, "bf"), aoi, aoi, f"l{j} ffn_norm2 x tanh(gate_mlp), image rows")
                ew(f"m{N}_add", xi, aoi, par("one"), xi, None, f"l{j} residual (ffn), image rows")
                ew(f"m{N}_fin", xi, xi, fin(s), whole("ZF"), whole("ZF"), "final_layer norm")
        gemm(f"m{N}_final", whole("ZF"), "final", rows("V", V_LD, 0, N), "final_layer.linear")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format; an op with runtime
    parameters has a fifth element, its heads)."""
    N = pl.tokens
    Tp = EULER_ROWS * euler_elems(N)
    sch = {
        "model": "ideogram", "tokens": N, "steps": pl.steps, "text_tokens": L_TXT,
        # a LAT row and how much of it is the latent: the rest is the ones column and zeros
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": dict(pl.buffers),
        # MOD and DT of the plan's step count at the bucket's own size: the bundle's files (the engine writes
        # both again for another count or size, from transformer_host.bin); every other buffer starts zeroed
        "init": fx.step_init(pl),
        # [buffer, first element, element stride, count]: bf16 1.0, written when the buffers are made (LAT's
        # again whenever the host rewrites the latents)
        "ones": [["LAT", LAT_ONE, LAT_LD, Tp], ["ZF", H, ONE_LD, N]],
        "inputs": {
            # TXT rows 0..L-1: the CPU text path's context (ideogram_text.hpp), 4608 values of a 5120 row; rows
            # L..511 zero
            "context": "TXT", "context_rows": L_TXT, "context_dim": H, "context_ld": H_LD, "latents": "LAT",
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": fx.schedule_ops(pl),
    }
    return sch | (edit_entries(pl, sch) if isinstance(pl, EditPlan) else {})


def edit_entries(pl: "EditPlan", base: dict) -> dict:
    """What an edit's schedule adds to the bucket schedule `base` (EDIT_NOTES): the reference part, how the host
    makes its rows (REFX) and its MRoPE base (PARAMR), the head values its ops name (each merged into base's entry,
    after its keys)."""
    ewp = ew_params()
    return {
        "refs": pl.refs,
        "init": base["init"] | {"PARAMR": "params_edit.bin"},
        "inputs": base["inputs"] | {
            "reference_rows": pl.refs, "max_refs": MAX_REFS,
            # a reference: the picture at the image's size floored to multiples of token_px a side, VAE-encoded with
            # `patch` (vae_encoder.hpp encode(.., patch): `values` values a token), then a row of REFX each (the
            # last rT of its R rows, `ld` apart): weight x + bias, plus each of `add`'s rows ([tensor, row]), every
            # sum rounded to bf16 (ref_embed; the tensors are bundle.json "edit" "host"'s)
            "reference_embed": {"buffer": "REFX", "ld": H_LD, "dim": H, "values": REF_VALUES, "patch": REF_PATCH,
                                "token_px": REF_PX, "weight": REF_HOST[0], "bias": REF_HOST[1],
                                "add": [[REF_HOST[2], 0], [REF_HOST[3], 1]]},
            # the references' MRoPE base: at each of `tables` (byte offsets in `buffer`) fp32 cos[pairs], sin[pairs]
            # of b f_i, b the prompt's rows (L) and f_i the float32 of inv_freq_bits (ref_base_table)
            "reference_rope": {"buffer": "PARAMR", "tables": ref_table_offsets(), "pairs": HD // 2,
                               "inv_freq_bits": [int(b) for b in ewp.IDEO_INV_FREQ_BITS]},
        },
        "head_values": base["head_values"] | EDIT_HEAD_VALUES,
    }


# ---------------------------------------------------------------------------- the VAE

def ideogram_latent_in(sd: dict):
    """vae_decoder's latent_in for Ideogram's packing: per phase p = 2 dy + dx the 1x1 map from a LAT row (value
    p * 32 + c) to post_quant_conv's output, with Ideogram's BatchNorm (its own statistics, indexed by the packed
    value, eps 1e-4) folded in: z = x sqrt(var + eps) + mean."""
    import vae_decoder as vd
    s = np.sqrt(np.asarray(sd["bn.running_var"], np.float64) + 1e-4)
    m = np.asarray(sd["bn.running_mean"], np.float64)
    Wp = np.asarray(sd["post_quant_conv.weight"], np.float64)[:, :, 0, 0]
    bp = np.asarray(sd["post_quant_conv.bias"], np.float64)
    ws = np.zeros((4, vd.LATENT_CH, 4 * vd.LATENT_CH, 1, 1))
    bs = np.zeros((4, vd.LATENT_CH))
    for p in range(4):
        k = p * vd.LATENT_CH + np.arange(vd.LATENT_CH)
        ws[p, :, k, 0, 0] = (Wp * s[k][None, :]).T
        bs[p] = bp + Wp @ m[k]
    return ws, bs


def vae_variant():
    import vae_decoder as vd
    return vd.Variant("ideogram", vd.LATENT_CH, ideogram_latent_in,
                      "latent_in (Ideogram's BatchNorm, unpatchify, post_quant_conv)")


def plan_vae(R: int = 512) -> fx.ZPlan:
    """The VAE as its own configuration: FLUX.3's (klein's vae<R> plan), its attention as 2 heads of 256 (the fa
    set is a head-dim-256 build)."""
    import flux3_pipeline as fp
    return fp.plan_vae(R, hd=FA_HD)


def vae_schedule(pl: fx.ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    import flux3_pipeline as fp
    return fp.vae_schedule(pl, table, index, weight_bytes, block_bytes) | {"model": "ideogram"}


# ---------------------------------------------------------------------------- streams

GAP0 = fx.GAP0                               # a DF_GAP set's stream without a key gap


def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for N in buckets:
        R = N + L_TXT
        out[f"m{R}_qkv"] = dict(M=R, K=H, N=QKV_LD, role=f"block q|k|v (N 13824 -> 14336), {R} rows")
        out[f"m{R}_o"] = dict(M=R, K=H, N=H_LD, role=f"block o (N 4608 -> 5120), {R} rows")
        out[f"m{R}_ffin"] = dict(M=R, K=H, N=2 * MLP, layout={"epi": {"first_cb": 0}},
                                 role=f"block ff w1|w3 (SwiGLU), {R} rows")
        out[f"m{R}_ffout"] = dict(M=R, K=MLP, N=H_LD, layout={"a_gather": True},
                                  role=f"block ff w2 (N 4608 -> 5120), {R} rows")
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=H_LD, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="input_proj (K 128 -> 512, bias row 128)")
        out[f"m{N}_final"] = dict(M=N, K=ONE_LD, N=V_LD, role="final_layer.linear (N 128 -> 1024, bias row 4608)")
    return out


def fa_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """Every stream of the set carries its key gap (GAP0: none): the set is a DF_GAP build at head dim 256."""
    out = {}
    for N in buckets:
        out[f"m{N + L_TXT}_attn"] = dict(L=N + L_TXT, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                         layout=dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=H),
                                         gap_lo=GL_BASE, gap_hi=L_TXT,
                                         role="joint attention (keys < 512 + T, not [L, 512))")
    for N in edits:                              # EDIT_NOTES: both ends of the gap from heads
        M = L_TXT + ref_rows(N) + N
        out[f"e{M}_attn"] = dict(L=M, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                 layout=dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=H),
                                 gap_lo=GL_BASE, gap_hi=GH_BASE,
                                 role="edit joint attention (keys < 512 + R + T, not [L, 512 + R - rT))")
    return out


def ew_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """dit_ew specs at EL = 2304, EW_ROPE=ideogram (EW_ENV)."""
    el = EL

    def view(T, ld, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def norm(T, ld_a, ld_y, kind="rms2", y_rows=None):
        # a 4608 row's two elements on one core; run [slack | scale (2) | shift (2) | slack]
        return {"op": "res_ln_mod", "norm": kind, "a": view(T, ld_a), "b": view(T, ld_a, el),
                "y": view(T, ld_y), "z": view(T, ld_y, el), "p_off": el, "n_par": 4,
                "idx": {"scale": 0, "shift": 2},
                "sizes": {"X": T * ld_a, "B": T * ld_a, "P": 6 * el, "Y": (y_rows or T) * ld_y,
                          "Z": (y_rows or T) * ld_y}}

    def add(T):
        return {"op": "euler", "a": view(T, H_LD, 0, 2), "b": view(T, H_LD, 0, 2), "y": view(T, H_LD, 0, 2),
                "p_off": el, "n_par": 1,
                "sizes": {"X": T * H_LD, "B": T * H_LD, "P": 3 * el, "Y": T * H_LD, "Z": el}}

    def qk(T, e):
        # q heads 9e..9e+8 in A, k heads 9e..9e+8 in B, in place
        return {"op": "qk", "rope": "ideogram", "a": view(T, QKV_LD, e * el), "b": view(T, QKV_LD, K_COL + e * el),
                "y": view(T, QKV_LD, e * el), "z": view(T, QKV_LD, K_COL + e * el), "p_off": el, "n_par": QK_PAR,
                # n_img 0: the build ignores it, but without it the stream's n_img would follow grid_w and the
                # probe build would differ in more words than the grid_w head's
                "tok0": 0, "n_txt": L_TXT, "grid_w": GW_BASE, "n_img": 0, "heads": el // HD, "b_q_heads": 0,
                "b_k_heads": el // HD, "sizes": {k: T * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": (QK_PAR + 2) * el}}

    out = {"m512_copy": add(L_TXT)}
    for N in buckets:
        M = N + L_TXT
        out[f"m{M}_norm"] = norm(M, H_LD, H)
        out[f"m{M}_bnorm"], out[f"m{N}_bnorm"] = norm(M, H_LD, H_LD), norm(N, H_LD, H_LD)
        out[f"m{M}_add"], out[f"m{N}_add"] = add(M), add(N)
        out[f"m{N}_fin"] = norm(N, H_LD, ONE_LD, "ln2")
        out[f"m{M}_qk0"], out[f"m{M}_qk1"] = qk(M, 0), qk(M, 1)
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    for N in edits:                              # an edit's qk per part (EDIT_NOTES)
        R = ref_rows(N)
        out.setdefault(f"m{R}_copy", add(R))
        for e in (0, 1):
            out[f"m512_qkt{e}"] = qk(L_TXT, e) | {"grid_w": 1}           # every row a text row
            out[f"m{R}_qkr{e}"] = qk(R, e) | {"n_txt": CP_BASE}          # [padding | reference tokens]
            out[f"m{N}_qki{e}"] = qk(N, e) | {"n_txt": 0}                # image rows only
    return out


def bucket_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role) and of the edit
    configurations `edits` (image rows N): each runs on the GEMM and row streams of the bucket N + ref_rows(N), which
    are added (without the bucket's other streams) where the buckets do not go that far."""
    missing = [N for N in edits if N not in buckets]
    assert not missing, f"an edit configuration e<N> needs the bucket N: {missing}"
    gemm, ew = gemm_streams(buckets), ew_streams(buckets, edits)
    for B in sorted({N + ref_rows(N) for N in edits} - set(buckets)):
        M = B + L_TXT
        gemm |= {n: s for n, s in gemm_streams([B]).items() if n.startswith(f"m{M}_")}
        ew |= {n: s for n, s in ew_streams([B]).items() if n in (f"m{M}_norm", f"m{M}_bnorm", f"m{M}_add")}
    return {"gemm": gemm, "fa": fa_streams(buckets, edits), "ew": ew}


def vae_streams(R: int = 512) -> dict[str, dict]:
    """{set: {stream: spec}} of the VAE configuration: FLUX.3's (FLUX.2's decoder), its attention as 2 heads of 256
    with GAP0."""
    import flux3_pipeline as fp
    return fp.vae_streams(R, hd=FA_HD)


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the attention's valid length and key gap (gl), the qk
    streams' grid width."""
    out = fx.head_slots(sets, qk=("gw",), gh=(GH_BASE, GH_PROBE))
    for n, s in sets["ew"].items():
        if s["op"] == "qk" and s.get("grid_w") == GW_BASE and s.get("n_txt") == CP_BASE:
            out[("ew", n)]["cp"] = (CP_BASE, CP_PROBE)          # an edit's references (m<R>_qkr)
    return out


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what an image in a bucket can need. vl: 512 + T; gl: the prompt's tokens
    (6..512: the template alone is 8); gw: the grid width."""
    out = {"vl": {}, "gw": {}, "gl": {}}
    for N in buckets:
        out["vl"][N] = list(range(L_TXT + fx.first_token(N, buckets), L_TXT + N + 1))
        out["gw"][N] = fx.grid_values(grid_min, grid_max)
        out["gl"][N] = list(range(1, L_TXT + 1))
    return out


def edit_head_values(edits: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[str, list[int]]]:
    """{slot: {e<N>: [values]}}: what an edit in configuration e<N> can need, for images of T <= N tokens that no
    smaller configuration holds (T > N', the configuration's before; the engine runs an edit in the smallest one) and
    a reference of rT <= R tokens (grid sides half the image's)."""
    out = {s: {} for s in ("vl", "gw", "gl", "gh", "cp")}
    edits = sorted(edits)
    for i, N in enumerate(edits):
        R, k = ref_rows(N), f"e{N}"
        lo = edits[i - 1] if i else 0
        out["vl"][k] = list(range(L_TXT + R + lo + 1, L_TXT + R + N + 1))
        out["gw"][k] = list(range(grid_min // 2, grid_max + 1))
        out["gl"][k] = list(range(1, L_TXT + 1))
        out["gh"][k] = list(range(L_TXT, L_TXT + R))
        out["cp"][k] = list(range(R))
    return out


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")
        print(fx.streams_line(bucket_streams([N])))
    for T in (1024, 4096, 8192):
        print(f"sigmas at {T} tokens:", ideogram_sigmas(STEPS, T).tolist())

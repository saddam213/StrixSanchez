r"""h3_pipeline: MiniMax-H3-Image (MiniMaxAI/MiniMax-H3-Image, distilled to a fixed grid of 6 steps with one output
head per step; WaveCut/MiniMax-H3-Image-Pruned's diffusers shards, whose AdaLN projections take a one-hot code of the
grid's timesteps; diffusers' MiniMaxH3ImageTransformer2DModel and the minimax_h3_image modular pipeline are the
reference) text-to-image on the NPU -- the schedule of a token bucket (the 6 denoising steps; the text path and the VAE
are the CPU's), the weight packing, the parameter buffers and the stream specs, on the kernel sets klein_pipeline.py
runs on (dit_gemm, dit_fa, dit_ew). Read ideogram_pipeline and krea2_pipeline first.

The transformer: hidden 5376, 56 heads of 128 (attention width 7168 > hidden), 50 single-stream blocks over [text |
image], no biases in the blocks:
    n = RMSNorm(x) w1 (1 + scale_msa) + shift_msa                  (RMSNorm eps 1e-5)
    x += gate_msa * o(attn(n))                                      attn: q / k RMSNorm per head (eps 1e-5), RoPE
    n = RMSNorm(x) w2 (1 + scale_mlp) + shift_mlp
    x += gate_mlp * down(value(n) * silu(gate(n)))                  (MLP 14336; ff.net.0.proj = [value | gate])
The modulation depends on the step and the row's modality: adaln_proj(silu(temb(t))) holds 3 modalities x 6 x 5376
(0 image, 1 text, 2 audio), t = 1 - sigma unscaled (0 is noise); in text-to-image every row is at the step's t, an
image row reads modality 0 and a text row modality 1. The final layer is RMSNorm(x) wf (1 + scale_f) + shift_f
(norm_out.linear: shift, scale), then the step's own head pdd_proj_out[s] (5376 -> 96 with a bias, fp32).

RoPE: rotate-half on the first 96 of a head's 128 dims, pair (i, i + 48), i < 48, turned by p[i // 16] f_(i % 16),
f_j = 1e4^(-j / 16), p = (t, h, w): a text row j at (j, 0, 0); an image token (r, c) at (L, o_h + r D, o_w + c D), L
the prompt's tokens, D = 64 / sqrt(Hl Wl), o_h = 16 (1 - Hl / sqrt(Hl Wl)), o_w likewise (Hl, Wl the latent's size,
px / 16: 1024 x 1024 is D 1, o 0). q / k channels are permuted at pack time so pair (i, i + 48) of a head is (2 i,
2 i + 1); dims 96..127 stay. dit_ew qk "h3" turns the text rows from static tables (PARAMS) and the image rows from a
per-request element the host writes into every block's qk run (rope_request: the grid's width, L, the grid's origin
and step), so the qk streams take no heads.

Widths. dit_ew's element is 2688 (EW_EL=2688, EW_ROPE=h3): a 5376 row is two elements, normed on one core (rms2, 4
parameter elements); the gated residual adds are gadd (p_split: each core of a pair keeps its half of the gate).
dit_gemm's N % 1024 and K % 512: X, Y and TXT0 rows are 6144 wide (columns 5376.. zero), N1 rows 5632 = the GEMMs' K
(a ones column at 5376 for the heads' bias, zeros after). q and k get 63 head slots (3 elements of 21 heads, slots
56-62 zero) so the qk op reads whole elements: the fused row is [q 8064 | k 8064 | v 7168 | 256 zero] (N 23552).
FF value|gate fused with dit_gemm's SwiGLU epilogue (N 28672), down gathered (K 14336). Attention: dit_fa at head
dim 128, a DF_GAP set.

Text, on the CPU, once per prompt (h3_text.hpp): the prompt's raw tokens (no template, at most 512) through
Qwen3-VL-4B's layers 0-23, ClipProj, context_embedder, the 2 refiner blocks and their final RMSNorm: TXT0 [512,
6144], the prompt's L rows (5376 values each), zero after.

Rows. [text 512 | image N], M = 512 + N: the text window and the bucket's N image rows (T <= N in use, any grid).
Block 0's norm1 and its attention residual read the text rows straight from TXT0 (no copy). Attention keys: [0, L)
and [512, 512 + T) -- valid length 512 + T and dit_fa's key gap [L, 512).

Per step s, in dispatch order:
    x_emb: LAT -> X rows 512.. (proj_in's bias via LAT's ones column); block 0's norm1 (text rows from TXT0, image
    rows); 50 blocks: q|k|v, q / k norm + RoPE (3 elements), attention, o, residual (text, image), norm2 (text,
    image), ff in, ff out, residual (text, image), the next block's norm1 (text, image) -- the last block's text rows
    are not read after its attention, so their residuals and norm are skipped; the final norm (image rows into N1);
    pdd{s} -> V (the step's own head, its bias via N1's ones column); euler LAT += dt_s V

LAT rows are [96 values | 1.0 at column 96 | zeros], 128 apart: token (r, c) row-major, value 4 ch + 2 dy + dx =
channel ch of latent pixel (2 r + dy, 2 c + dx) -- the pipeline's own packing (patch (1, 2, 2)), so x_emb and the
heads are the checkpoint's matrices. The VAE is the CPU's (h3_vae.hpp): no VAE configuration here.

Sigmas: the checkpoint's grid (pdd_config.json), exactly 6 steps, through the pipeline's float32 round trip (t =
float32(1 - sigma), sigma = float32(1 - t)); the model's timestep is the scheduler's float32(1 - sigma), dt = sigma_s -
sigma_{s+1} in float32 (the output is a data-ward velocity: x + (sigma - sigma_next) v). Nothing depends on the image's
size: MOD and DT are made once, at export (mod_6.bin, dt_6.bin).

Modulation (MOD, h3_mod_params, from the checkpoint's own time embedder and AdaLN projections): per step, block and
modality four runs, n1 = [slack | w1 (1 + scale_msa) | shift_msa | slack], g1 = [gate_msa], n2 = [slack | w2 (1 +
scale_mlp) | shift_mlp | slack], g2 = [gate_mlp]; after the blocks the final run [slack | wf (1 + scale_f) | shift_f |
slack]. Every run starts on a 4 KiB page.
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

FAMILY = "MiniMax-H3-Image-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)

# ---------------------------------------------------------------------------- shape

H = 5376                                     # transformer hidden: two dit_ew elements
EL = 2688                                    # dit_ew's row element
X_LD = 6144                                  # X, Y, TXT0 rows (dit_gemm N % 1024)
K_LD = 5632                                  # N1 rows = the GEMMs' K (K % 512): H values, the ones column, zeros
ONE_COL = H                                  # N1's ones column: the heads' bias row
HEADS, HD = 56, 128
INNER = HEADS * HD                           # 7168: v and the attention output
EL_HEADS = EL // HD                          # 21 heads per dit_ew element
SLOTS = 63                                   # q / k head slots: 3 elements of 21 heads (56-62 zero)
QK_ELEMS = SLOTS // EL_HEADS                 # 3 qk dispatches
K_COL, V_COL = SLOTS * HD, 2 * SLOTS * HD    # 8064, 16128
QKV_LD = 23552                               # [q 8064 | k 8064 | v 7168 | 256 zero]
MLP = 14336
N_LAYERS = 50
L_TXT = 512                                  # text rows: the prompt's tokens, at most
TEXT_DIM = 5120                              # context_embedder's input (the CPU text path's)
LAT_CH, LAT_LD, LAT_ONE = 96, 128, 96        # a token's values, the row, x_emb's bias column
V_LD = 1024                                  # the heads' N: 96 real columns
PDD_BYTES = K_LD * V_LD * 9 // 8             # one head packed (bfp16: 9 bytes per 8 values), a whole number of pages
EULER_ROWS = EL // 128                       # tokens per euler element (21)
STEPS = 6                                    # the distilled grid: one output head per step
PATCH_PX = 32                                # a token is 32 x 32 px (VAE x16, patch 2)
SIZE_STEP = 32
SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)
MODALITIES = 3                               # the AdaLN table's rows: t_index * 3 + tag
TAG_IMAGE, TAG_TEXT = 0, 1
NORM_EPS = 1e-5                              # every RMSNorm of the model (blocks, q / k, norm_out)
ROPE_FREQS, ROPE_THETA = 16, 10000.0         # frequencies per axis (t, h, w)
ROT = 2 * 3 * ROPE_FREQS                     # 96 rotated dims of a head
SPATIAL = 32                                 # the image axes' scale (_ROPE_SPATIAL_SCALE)

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported), and dit_fa's head dimension.
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "h3"}
FA_HD = HD

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as the base value a stream
# is built with and the value of its probe build: the attention's only (the qk op's grid is in its run's request
# element).
from flex_plan import GL_BASE  # noqa: E402  (dit_fa (DF_GAP): gap_lo, L; its probe: flex_plan.head_slots)
ATTN_HEADS = {"vl": "text_rows+image", "gl": "text"}

# What the engine sets a head to, by the name an op's "heads" gives (the schedule repeats it).
HEAD_VALUES = {
    "text": "L, the prompt's tokens (the text rows in use, 1..512)",
    "text_rows+image": "512 + T, T the image's tokens",
}

# ---------------------------------------------------------------------------- modulation

PAGE = 4096
MOD_CHUNKS = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")   # adaln_proj's order
MOD_RUNS = ("n1", "g1", "n2", "g2")
N_RUN = 6 * EL * 2                           # bytes: rms2's [slack | scale x2 | shift x2 | slack]
G_RUN = 2 * EL * 2                           # bytes: gadd's gate itself (p_split: no slack)


def _page(nb: int) -> int:
    return nb + (-nb) % PAGE


N_SLOT, G_SLOT = _page(N_RUN), _page(G_RUN)  # every run starts on a page (a view starts on a page)
RUN_OFF = {"n1": 0, "g1": N_SLOT, "n2": N_SLOT + G_SLOT, "g2": 2 * N_SLOT + G_SLOT}
MOD_SLOT = 2 * N_SLOT + 2 * G_SLOT           # one modality of a block
BLOCK_SLOT = 2 * MOD_SLOT                    # [image | text], by tag
FIN_OFF = N_LAYERS * BLOCK_SLOT
MOD_STEP = FIN_OFF + N_SLOT                  # bytes per step
DT_SLOT = _page(kp.DT_SLOT * EL * 2)         # bytes: slack, dt (fp32 at its start), slack, pad


def mod_offset(s: int, j: int, tag: int, run: str) -> int:
    """MOD's byte offset of step s, block j, modality `tag`'s run (n1, g1, n2, g2)."""
    return s * MOD_STEP + j * BLOCK_SLOT + tag * MOD_SLOT + RUN_OFF[run]


def fin_offset(s: int) -> int:
    """MOD's byte offset of step s's final run."""
    return s * MOD_STEP + FIN_OFF


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens


bf = fx.bf                                   # float32 of bf16(x), round to nearest even


silu = fx.silu32                             # float32; the one-hot code's large negative inputs give -0


def h3_sigmas() -> np.ndarray:
    """The scheduler's sigmas (float32, STEPS + 1 values, terminal 0): the checkpoint's grid through the pipeline's
    round trip, t = float32(1 - sigma) (the subtraction in float64), then sigma = float32(1 - t)."""
    t = np.array([1.0 - s for s in SIGMAS[:-1]], np.float32)
    return np.append((np.float32(1) - t).astype(np.float32), np.float32(0)).astype(np.float32)


def model_time(sig: np.ndarray | None = None) -> np.ndarray:
    """The transformer's timesteps (float32, one per step): the scheduler's timesteps, float32(1 - sigma)."""
    sig = h3_sigmas() if sig is None else np.asarray(sig, np.float32)
    return (np.float32(1) - sig[:-1]).astype(np.float32)


def step_dt(sig: np.ndarray | None = None) -> np.ndarray:
    """dt_s = sigma_s - sigma_{s+1} (float32): the scheduler's velocity form, x + dt v."""
    sig = h3_sigmas() if sig is None else np.asarray(sig, np.float32)
    return (sig[:-1] - sig[1:]).astype(np.float32)


def timestep_features(ts) -> np.ndarray:
    """Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0) of the model's t (unscaled), float32 as diffusers'
    get_timestep_embedding: [cos | sin] of t f_i, f_i = exp(-ln(1e4) i / 128)."""
    half = 128
    expo = (np.float32(-math.log(10000.0)) * np.arange(half, dtype=np.float32)).astype(np.float32) / np.float32(half)
    ang = (np.asarray(ts, np.float32)[:, None] * np.exp(expo).astype(np.float32)[None, :]).astype(np.float32)
    return np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)


def time_embedding(get, ts) -> np.ndarray:
    """temb [steps, time_embed_dim] (float32, the time embedder's precision): linear_1, SiLU, linear_2 -- the pruned
    checkpoint's narrow embedder as it is (its code of the grid's timesteps), or the full one."""
    h = silu(timestep_features(ts) @ get("time_embedder.linear_1.weight").T + get("time_embedder.linear_1.bias"))
    return (h @ get("time_embedder.linear_2.weight").T + get("time_embedder.linear_2.bias")).astype(np.float32)


def adaln_input(get, ts) -> np.ndarray:
    """What every AdaLN projection reads: silu(temb) at temb's float32, then bf16 (the projections' dtype)."""
    return bf(silu(time_embedding(get, ts)))


def mod_vectors(get, ts: np.ndarray | None = None) -> dict:
    """{(block, tag, chunk): float32 [steps, 5376]} (MOD_CHUNKS; bf16 values, the bf16 projection's outputs) and
    {("final", "shift" | "scale")}: norm_out.linear's. The projections run in bf16 as the pipeline loads them (fp32
    accumulation, one rounding)."""
    ts = model_time() if ts is None else np.asarray(ts, np.float32)
    a = adaln_input(get, ts)
    out = {}
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}.adaln_proj.linear."
        m = bf(a @ bf(get(p + "weight")).T + bf(get(p + "bias"))).reshape(len(ts), MODALITIES, len(MOD_CHUNKS), H)
        for tag in (TAG_IMAGE, TAG_TEXT):
            for c, name in enumerate(MOD_CHUNKS):
                out[(j, tag, name)] = np.ascontiguousarray(m[:, tag, c])
    f = bf(a @ bf(get("norm_out.linear.weight")).T + bf(get("norm_out.linear.bias"))).reshape(len(ts), 2, H)
    out[("final", "shift")], out[("final", "scale")] = np.ascontiguousarray(f[:, 0]), np.ascontiguousarray(f[:, 1])
    return out


def h3_mod_params(get, ts: np.ndarray | None = None) -> np.ndarray:
    """MOD (bf16 [steps * MOD_STEP / 2]) at the model's timesteps ts (default model_time()): per step, block and
    modality the rms2 runs n1 = [slack | bf16(w1 (1 + scale_msa)) | shift_msa | slack] (S folded in fp32, rounded once:
    make_test.h3_norm_params) and n2 likewise with w2 and the mlp chunks, the gadd runs g1 = gate_msa, g2 = gate_mlp
    (h3_gate_params); then the final run [slack | bf16(wf (1 + scale_f)) | shift_f | slack]. get reads the checkpoint as
    float32."""
    ts = model_time() if ts is None else np.asarray(ts, np.float32)
    v = mod_vectors(get, ts)
    ewp = ew_params()
    out = np.zeros(len(ts) * MOD_STEP // 2, bfloat16)
    runs = (("n1", "g1", "norm1", "shift_msa", "scale_msa", "gate_msa"),
            ("n2", "g2", "norm2", "shift_mlp", "scale_mlp", "gate_mlp"))
    w = {(j, n): bf(get(f"transformer_blocks.{j}.{n}.weight")) for j in range(N_LAYERS) for n in ("norm1", "norm2")}
    wf = bf(get("norm_out.norm.weight"))
    for s in range(len(ts)):
        for j in range(N_LAYERS):
            for tag in (TAG_IMAGE, TAG_TEXT):
                for nr, gr, norm, sh, sc, g in runs:
                    p = mod_offset(s, j, tag, nr) // 2 + EL
                    out[p:p + 2 * H] = ewp.h3_norm_params(w[(j, norm)], v[(j, tag, sc)][s], v[(j, tag, sh)][s]).ravel()
                    p = mod_offset(s, j, tag, gr) // 2
                    out[p:p + H] = ewp.h3_gate_params(v[(j, tag, g)][s]).ravel()
        p = fin_offset(s) // 2 + EL
        out[p:p + 2 * H] = ewp.h3_norm_params(wf, v[("final", "scale")][s], v[("final", "shift")][s]).ravel()
    return out


def dt_params(sig: np.ndarray | None = None) -> np.ndarray:
    """DT: per step dt = sigma_s - sigma_{s+1} as fp32 at its slot's second vector (x + dt v, v data-ward)."""
    sig = h3_sigmas() if sig is None else np.asarray(sig, np.float32)
    return kp.dt_params(sig, len(sig) - 1, el=EL, slot=DT_SLOT // 2, sign=-1.0)


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def head_perm() -> np.ndarray:
    """A head's channel order on the NPU: 2 i is the model's i, 2 i + 1 its i + 48 (i < 48: the rotate-half pairs as
    interleaved ones); 96..127 stay."""
    out = np.arange(HD)
    out[0:ROT:2], out[1:ROT:2] = np.arange(ROT // 2), np.arange(ROT // 2) + ROT // 2
    return out


def qk_perm() -> np.ndarray:
    """The permutation of a q or k projection's 7168 outputs (head_perm in every head)."""
    return (np.arange(HEADS)[:, None] * HD + head_perm()[None, :]).reshape(-1)


def _x_emb(g) -> np.ndarray:
    """proj_in over a LAT row (the pipeline's packing as it is), its bias at the ones column."""
    out = _grid(g("proj_in.weight").T, 512, X_LD)
    out[LAT_ONE, :H] = g("proj_in.bias")
    return out


def _pdd(g, s: int) -> np.ndarray:
    """Step s's head pdd_proj_out[s] over an N1 row, its bias at the ones column."""
    out = _grid(g(f"pdd_proj_out.{s}.weight").T, K_LD, V_LD)
    out[ONE_COL, :LAT_CH] = g(f"pdd_proj_out.{s}.bias")
    return out


def _qkv(g, p: str) -> np.ndarray:
    """The fused [q | k | v] projection: q and k permuted per head (head_perm) in 63 head slots each, v as it is."""
    perm = qk_perm()
    out = np.zeros((K_LD, QKV_LD), np.float32)
    out[:H, :INNER] = g(p + "attn.to_q.weight")[perm].T
    out[:H, K_COL:K_COL + INNER] = g(p + "attn.to_k.weight")[perm].T
    out[:H, V_COL:V_COL + INNER] = g(p + "attn.to_v.weight").T
    return out


def _ffin(g, p: str) -> np.ndarray:
    """ff.net.0.proj ([value 14336 | gate 14336] rows: value * silu(gate)) as dit_gemm's SwiGLU input (gate, then up),
    K padded to 5632."""
    w = g(p + "ff.net.0.proj.weight")
    out = np.zeros((K_LD, 2 * MLP), np.float32)
    out[:H, :MLP], out[:H, MLP:] = w[MLP:].T, w[:MLP].T
    del w
    return kp._pack().interleave_swiglu(out)


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer."""
    specs = {"x_emb": (512, X_LD, _x_emb)}
    for s in range(STEPS):
        specs[f"pdd{s}"] = (K_LD, V_LD, lambda g, s=s: _pdd(g, s))
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}."
        specs |= {
            f"l{j}.qkv": (K_LD, QKV_LD, lambda g, p=p: _qkv(g, p)),
            f"l{j}.o": (INNER, X_LD, lambda g, p=p: _grid(g(p + "attn.to_out.0.weight").T, INNER, X_LD)),
            f"l{j}.ffin": (K_LD, 2 * MLP, lambda g, p=p: _ffin(g, p)),
            f"l{j}.ffout": (MLP, X_LD, lambda g, p=p: _grid(g(p + "ff.net.2.weight").T, MLP, X_LD)),
        }
    return specs


# ---------------------------------------------------------------------------- parameters

# dit_ew's EW_ROPE=h3 parameter runs (designs/dit_ew/README.md, MiniMax-H3-Image), built by its make_test.py at EL 2688
# (ew_params): rms2 h3_norm_params, gadd h3_gate_params, qk h3_qk_params. A qk run is [slack | static | request | slack]
# ("n_par": 2): the static element holds wq | wk (h3_perm's order) and the text rows' tables, the request element (the
# host's, h3_rope_request) the image's grid_w (int32 word 0), then the turns of L, of the grid's origin and step.
QK_PAR = 2
REQ_ELEM = 1
REQ_BYTES = 1600                             # the request element's used bytes (make_test.H3_REQ_LEN bf16 slots)


def ew_params():
    """dit_ew's parameter builders at EL 2688 (make_test.py reads EW_EL when it is loaded)."""
    return fx.ew_params(EL)


def image_axes(Hl: int, Wl: int) -> tuple[np.ndarray, np.ndarray]:
    """The pipeline's h and w coordinates of an image of Hl x Wl latents (px / 16), float64 as
    _spatial_position_grid makes them: Hl / 2 and Wl / 2 tokens, centred, 32 / sqrt(Hl Wl) * 2 apart."""
    sq = np.sqrt(Hl * Wl)

    def axis(dim):
        ratio = dim / sq
        left = (1.0 - ratio) / 2.0
        return np.linspace(left, left + ratio, dim // 2, endpoint=False) * SPATIAL
    return axis(Hl), axis(Wl)


def row_positions(rows, L: int, Hl: int, Wl: int, n_txt: int = L_TXT) -> np.ndarray:
    """[rows, 3] float64: the (t, h, w) of joint-sequence rows as the model turns them (float32 positions): a text row j
    < n_txt at (j, 0, 0); image token k = row - n_txt at (L, h[k // grid_w], w[k % grid_w]), grid_w = Wl / 2 (tokens
    past the image: the same grid continued)."""
    g = np.asarray(rows, np.int64)
    gw = Wl // 2
    hg, wg = image_axes(Hl, Wl)
    d = 2.0 * SPATIAL / math.sqrt(Hl * Wl)
    pos = np.zeros((g.size, 3), np.float64)
    txt = g < n_txt
    pos[txt, 0] = g[txt]
    r, c = (g[~txt] - n_txt) // gw, (g[~txt] - n_txt) % gw
    pos[~txt, 0] = L
    pos[~txt, 1] = np.where(r < len(hg), hg[np.minimum(r, len(hg) - 1)], hg[0] + r * d)
    pos[~txt, 2] = wg[c]
    return pos.astype(np.float32).astype(np.float64)


def rope_request(L: int, Hl: int, Wl: int) -> np.ndarray:
    """The qk run's request element (make_test.h3_rope_request; EL bf16 slots, REQ_BYTES used): grid_w = Wl / 2 as an
    int32 and 15 spare words, then fp32 cos[16] | sin[16] of L f, of o_h f, of o_w f and DBIT[k] of 2^k D f (k < 9). L:
    the prompt's tokens; Hl x Wl: the image's latent (px / 16 = 2 grid_h x 2 grid_w). The host writes it into every
    block's run before a request's first step (schedule inputs "rope")."""
    return ew_params().h3_rope_request(L, Hl, Wl)


def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs: every block's qk block (its slack elements included)."""
    return [(f"qk_l{j}", QK_PAR + 2) for j in range(N_LAYERS)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def rope_offsets() -> list[int]:
    """PARAMS' byte offsets of every block's request element (where the host writes rope_request)."""
    table, _ = param_table()
    return [table[f"qk_l{j}"][0] + (1 + REQ_ELEM) * EL * 2 for j in range(N_LAYERS)]


def rope_input() -> dict:
    """The schedule's "rope" input: where the host writes the request element and what it holds."""
    offs = rope_offsets()
    assert all(b - a == offs[1] - offs[0] for a, b in zip(offs, offs[1:])), offs
    return {"buffer": "PARAMS", "offset": offs[0], "stride": offs[1] - offs[0], "count": len(offs), "offsets": offs,
            "bytes": EL * 2, "used_bytes": REQ_BYTES, "from": "L, grid_w, grid_h",
            "values": "make_test.h3_rope_request(L, Hl = 2 grid_h, Wl = 2 grid_w) (h3_pipeline.rope_request), the same "
                      "element at every offset, the rest of it zero",
            "formula": "word 0: grid_w (int32), words 1-15 zero; then fp32 cos[16] | sin[16] of L f (LT), of o_h f (BH), "
                       "of o_w f (BW), and DBIT[k] = cos[16] | sin[16] of 2^k D f for k < 9: angles in float64, cos / "
                       "sin rounded to float32 once. f_j: the model's float32 inv_freq, 1 / 10000 ** (2 j / 32) "
                       "(make_test.H3_INV_FREQ_BITS); D = 64 / sqrt(Hl Wl), o_h = 16 (1 - Hl / sqrt(Hl Wl)), o_w = 16 (1 - "
                       "Wl / sqrt(Hl Wl))"}


def fill_params(get_dit, request: np.ndarray | None = None) -> np.ndarray:
    """PARAMS contents (bf16): every block's qk run (make_test.h3_qk_params): the q / k norm weights permuted per head
    and the text rows' tables; the request elements zero (or `request` in every block)."""
    ewp = ew_params()
    perm = head_perm()
    assert np.array_equal(ewp.h3_perm(), perm), "the packed q / k order is the kernel's"
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}.attn."
        put(f"qk_l{j}", ewp.h3_qk_params(get_dit(p + "norm_q.weight")[perm], get_dit(p + "norm_k.weight")[perm],
                                         request))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024) -> fx.ZPlan:
    """A token bucket: the 6 steps over `tokens` image rows (a multiple of 512); no text phase (TXT0 is the CPU's) and
    no VAE. An op that takes runtime parameters has "heads": {slot: HEAD_VALUES name}."""
    assert steps == STEPS, f"the checkpoint has one output head per step of its {STEPS}-step grid"
    N, M = tokens, tokens + L_TXT
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "TXT0": L_TXT * X_LD, "X": M * X_LD, "N1": M * K_LD, "QKV": M * QKV_LD, "O": M * INNER, "Y": M * X_LD,
        "FF": M * 2 * MLP, "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, j, tag, run):
        return ("buf", "MOD", mod_offset(s, j, tag, run), N_RUN if run[0] == "n" else G_RUN)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    QKV, O, FF, N1, Y, T0 = (whole(n) for n in ("QKV", "O", "FF", "N1", "Y", "TXT0"))
    xt, xi = rows("X", X_LD, 0, L_TXT), rows("X", X_LD, L_TXT, N)
    nt, ni = rows("N1", K_LD, 0, L_TXT), rows("N1", K_LD, L_TXT, N)
    yt, yi = rows("Y", X_LD, 0, L_TXT), rows("Y", X_LD, L_TXT, N)
    T, I = TAG_TEXT, TAG_IMAGE

    def norms(s, j, run, text_from, what):
        # the text rows (512, their own modulation) and the image rows (N), each into N1
        ew("m512_norm", text_from, text_from, mod(s, j, T, run), nt, nt, f"{what}, text rows")
        ew(f"m{N}_norm", xi, xi, mod(s, j, I, run), ni, ni, f"{what}, image rows")

    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", xi, "proj_in")
        norms(s, 0, "n1", T0, "l0 norm1 (text rows from TXT0)")
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            gemm(f"m{M}_qkv", N1, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            for e in range(QK_ELEMS):
                h0 = e * EL_HEADS
                ew(f"m{M}_qk{e}", QKV, QKV, par(f"qk_l{j}"), QKV, QKV,
                   f"l{j} q / k norm + rope, heads {h0}-{min(h0 + EL_HEADS, HEADS) - 1}")
            op("fa", f"m{M}_attn", [QKV] * 3 + [O], f"l{j} attention", ATTN_HEADS)
            gemm(f"m{M}_o", O, f"l{j}.o", Y)
            if not last:                         # the last block's text rows are not read after its attention
                ew("m512_gadd", T0 if j == 0 else xt, yt, mod(s, j, T, "g1"), xt, None,
                   f"l{j} residual (gate_msa), text rows" + (" (TXT0 + gate y)" if j == 0 else ""))
            ew(f"m{N}_gadd", xi, yi, mod(s, j, I, "g1"), xi, None, f"l{j} residual (gate_msa), image rows")
            if not last:
                norms(s, j, "n2", xt, f"l{j} norm2")
            else:
                ew(f"m{N}_norm", xi, xi, mod(s, j, I, "n2"), ni, ni, f"l{j} norm2, image rows")
            gemm(f"m{M}_ffin", N1, f"l{j}.ffin", FF)
            gemm(f"m{M}_ffout", FF, f"l{j}.ffout", Y)
            if not last:
                ew("m512_gadd", xt, yt, mod(s, j, T, "g2"), xt, None, f"l{j} residual (gate_mlp), text rows")
            ew(f"m{N}_gadd", xi, yi, mod(s, j, I, "g2"), xi, None, f"l{j} residual (gate_mlp), image rows")
            if not last:
                norms(s, j + 1, "n1", xt, f"l{j + 1} norm1")
        ew(f"m{N}_norm", xi, xi, ("buf", "MOD", fin_offset(s), N_RUN), ni, ni, "norm_out, image rows")
        # the six heads are one weight (w:pdd, back to back): step s reads its head at s PDD_BYTES, so every step's
        # ops are step 0's moved by fixed strides (the engine's step template)
        op("gemm", f"m{N}_final", [ni, ("wv", "pdd", s * PDD_BYTES, PDD_BYTES), rows("V", V_LD, 0, N)],
           f"pdd_proj_out.{s}")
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
        "model": "h3", "tokens": N, "steps": pl.steps, "text_tokens": L_TXT,
        # a LAT row and how much of it is the latent: the rest is the ones column and zeros
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        # MOD and DT of the fixed grid (nothing else changes them), PARAMS with the q / k norm weights and the RoPE's
        # static tables (its request elements zero: see inputs "rope"); every other buffer starts zeroed
        "init": fx.step_init(pl),
        # [buffer, first element, element stride, count]: bf16 1.0, written when the buffers are made (LAT's again
        # whenever the host rewrites the latents)
        "ones": [["LAT", LAT_ONE, LAT_LD, Tp], ["N1", ONE_COL, K_LD, N + L_TXT]],
        "inputs": {
            # TXT0 rows 0..L-1: the CPU text path's output (h3_text.hpp: the refiner's final RMSNorm), 5376 values of a
            # 6144 row; rows L..511 zero (rewritten whole for every prompt)
            "context": "TXT0", "context_rows": L_TXT, "context_dim": H, "context_ld": X_LD,
            # LAT rows 0..T-1: the noise, then the latents, the first 96 values of a 128 row (token (r, c) row-major,
            # value 4 ch + 2 dy + dx); the rows past T zero (and 1.0 in the ones column) at a request's start: the
            # steps move them
            "latents": "LAT", "latent_values": LAT_CH, "latent_row_elems": LAT_LD,
            # before a request's first step: rope_request(L, 2 grid_h, 2 grid_w) (EL bf16 slots) at every offset
            # (bytes) of PARAMS, one per block
            "rope": rope_input(),
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# ---------------------------------------------------------------------------- streams

GAP0 = fx.GAP0                               # a DF_GAP set's stream without a key gap


def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for N in buckets:
        R = N + L_TXT
        out[f"m{R}_qkv"] = dict(M=R, K=K_LD, N=QKV_LD, role=f"block q|k|v (q, k in 63 head slots; N 23296 -> 23552), "
                                                            f"{R} rows")
        out[f"m{R}_o"] = dict(M=R, K=INNER, N=X_LD, role=f"block to_out (N 5376 -> 6144), {R} rows")
        out[f"m{R}_ffin"] = dict(M=R, K=K_LD, N=2 * MLP, layout={"epi": {"first_cb": 0}},
                                 role=f"block ff value|gate (SwiGLU), {R} rows")
        out[f"m{R}_ffout"] = dict(M=R, K=MLP, N=X_LD, layout={"a_gather": True},
                                  role=f"block ff down (N 5376 -> 6144), {R} rows")
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=X_LD, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="proj_in (K 96 -> 512, bias row 96)")
        out[f"m{N}_final"] = dict(M=N, K=K_LD, N=V_LD, role="pdd_proj_out[s] (N 96 -> 1024, bias row 5376)")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """Every stream of the set carries its key gap: the set is a DF_GAP build at head dim 128."""
    out = {}
    for N in buckets:
        out[f"m{N + L_TXT}_attn"] = dict(L=N + L_TXT, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                         layout=dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=INNER),
                                         gap_lo=GL_BASE, gap_hi=L_TXT,
                                         role="joint attention (keys < 512 + T, not [L, 512))")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    """dit_ew specs at EL = 2688, EW_ROPE=h3 (EW_ENV; designs/dit_ew/README.md, MiniMax-H3-Image)."""
    el = EL

    def view(T, ld, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def norm(T):
        # a 5376 row's two elements on one core, X or TXT0 rows (6144 apart) into N1 (5632 apart, its ones column kept);
        # the run [slack | S (2) | H (2) | slack] (h3_norm_params), eps 1e-5
        return {"op": "res_ln_mod", "norm": "rms2", "a": view(T, X_LD), "b": view(T, X_LD, el),
                "y": view(T, K_LD), "z": view(T, K_LD, el), "p_off": el, "n_par": 4,
                "idx": {"scale": 0, "shift": 2},
                "sizes": {"X": T * X_LD, "B": T * X_LD, "P": 6 * el, "Y": T * K_LD, "Z": T * K_LD}}

    def gadd(T):
        # y = a + gate b in place on X's rows (a: X or TXT0, b: Y), E = 2 views; the run is the gate itself
        # (h3_gate_params: no slack)
        return {"op": "gadd", "a": view(T, X_LD, 0, 2), "b": view(T, X_LD, 0, 2), "y": view(T, X_LD, 0, 2),
                "p_off": 0, "n_par": 1, "p_split": 1, "idx": {"gate": 0},
                "sizes": {"X": T * X_LD, "B": T * X_LD, "P": 2 * el, "Y": T * X_LD, "Z": el}}

    def qk(T, e):
        # q slots 21e.. in A, the same k slots in B, in place; rows [text 512 | image]; the image's grid is in the run's
        # request element (no heads); the third element's last 7 slots are padding, copied through
        nh = min(EL_HEADS, HEADS - e * EL_HEADS)
        return {"op": "qk", "rope": "h3", "a": view(T, QKV_LD, e * el), "b": view(T, QKV_LD, K_COL + e * el),
                "y": view(T, QKV_LD, e * el), "z": view(T, QKV_LD, K_COL + e * el), "p_off": el, "n_par": QK_PAR,
                "tok0": 0, "n_txt": L_TXT, "heads": nh, "b_q_heads": 0, "b_k_heads": nh,
                "sizes": {k: T * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": (QK_PAR + 2) * el}}

    out = {"m512_norm": norm(L_TXT), "m512_gadd": gadd(L_TXT)}
    for N in buckets:
        M = N + L_TXT
        out[f"m{N}_norm"], out[f"m{N}_gadd"] = norm(N), gadd(N)
        for e in range(QK_ELEMS):
            out[f"m{M}_qk{e}"] = qk(M, e)
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role)."""
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the attention's valid length and key gap (gl); the qk
    streams take none (the grid is in their run's request element)."""
    return fx.head_slots(sets)


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what an image in a bucket can need. vl: 512 + T; gl: the prompt's tokens (1..512:
    an empty prompt is one token). grid_min / grid_max: export_flex_kernels' signature (no grid head here)."""
    out = {"vl": {}, "gl": {}}
    for N in buckets:
        out["vl"][N] = list(range(L_TXT + fx.first_token(N, buckets), L_TXT + N + 1))
        out["gl"][N] = list(range(1, L_TXT + 1))
    return out


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")
        print(fx.streams_line(bucket_streams([N])))
    print("sigmas:", h3_sigmas().tolist())
    print("model timesteps:", model_time().tolist())
    print("dt:", step_dt().tolist())
    print(f"MOD {MOD_STEP} bytes a step ({STEPS * MOD_STEP / 2 ** 20:.1f} MiB in all), DT slot {DT_SLOT} bytes, "
          f"PARAMS {param_table()[1]} bytes")

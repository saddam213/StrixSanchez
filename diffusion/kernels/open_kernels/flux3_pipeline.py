r"""flux3_pipeline: FLUX.3 [klein] (black-forest-labs/flux-3-image-klein, the 16-step flow-map
distilled 5.5B; diffusers' Flux3Transformer2DModel and modular_pipelines/flux3 are the
reference) text-to-image on the NPU -- the schedule of a token bucket (text encoder, the
denoising steps), the VAE's own configuration, the weight packing, the parameter buffers and
the stream specs, on the kernel sets klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew;
dit_conv / vae_ew for the VAE). Read klein_pipeline and zimage_pipeline first: this is FLUX.2
klein's single block everywhere, laid out the way Z-Image's buckets are.

The transformer: hidden 3072 = 24 heads of 128, MLP 9216 (SwiGLU), no biases. Three token
modes -- the text context, the image, and an edit's references (image_cond) -- each run 5
per-mode blocks that attend within the mode only, then text and image (and references) run 28
joint single blocks. EVERY block is the parallel form klein's single blocks have:
    n = LN(x) (1 + scale) + shift;   x = x + gate (attn(n) + ff(n))
with separate q, k, v, to_out, ff.linear_in, ff.linear_out matrices, packed fused as klein's
single blocks are: one input GEMM [q | k | v | SwiGLU tiles] (N 27648), one output GEMM over
[attention | SwiGLU hidden] (K 12288). Per-head RMSNorm of q and k, then a 4-axis RoPE (t, h,
w, l; 16 pairs each, theta 10000) with the image's h and w scaled by 0.5. The modulation is
per mode, ONE Linear(3072, 9216) per mode shared by its 5 blocks and one per mode shared by
the 28 single blocks: image tokens at the flow timestep t, text (and references) at t = 0,
and -- the flow map -- the embedding of the timestep the step jumps to (target_timestep, the
next sigma) added to EVERY mode's. norm_out (image rows only): LN (1 + scale) + shift.

What does not depend on the step: the text encoder and the context embedder only. The text's
modulation is silu(temb(0) + temb_target(sigma_{s+1})): the target timestep reaches the text
blocks, so the 5 text blocks run every step (from the context embedder's output, kept in TXT0).

Rows. One buffer of M = 512 + N rows, [text 512 | image N]: the text window is the prompt's P
tokens padded with <|endoftext|> to L = min(80 ceil(P / 80), 512) (the pipeline's pad_multiple,
max_sequence_length 512); the transformer attends to those pad tokens, not to rows L..511. A
bucket of N image tokens (a multiple of 512) runs images of T <= N tokens of any grid, rows 512
+ T.. are padding. Every op works on a STATIC row range (text rows, image rows, all rows), so
the per-mode modulation is klein's per-part ew ops. The attentions:
    text blocks      rows 0..511, keys < L          (valid length L)
    image blocks     rows 512.., keys < T          (valid length T)
    single blocks    all rows, keys < 512 + T but not [L, 512)   (valid length and dit_fa's
                     key gap, a DF_GAP build: fa_dit.cc mask_gap)
RoPE (dit_ew qk, EW_ROPE=flux3): text row l is (0, 0, 0, l); image token k = row - 512 is (0,
k / grid_w / 2, (k % grid_w) / 2, 0) -- half-angle tables, so the kernel turns integer h, w
and 2l.

Per image, in dispatch order:

    text      Qwen3-VL-4B-Instruct's language model, layers 1-32 (klein's text encoder ops; its
              shape is Qwen3-4B's): rows 0..P-1 the prompt, rows P..511 <|endoftext|>. te_attn's
              valid length is P (causal), and te_qk turns rows from P on at position 1 (the
              pipeline's position_ids for the padding; dit_ew's n_txt in an EW_ROPE=flux3
              build); RoPE theta 5e6 is the tables'. The taps (hidden states 4, 8, .., 32) go
              to CTX [512, 21504] at column 2560 i (8 taps of 2560 = 20480, one element's spill
              after the last); ctx_emb (K 20480) -> TXT0 [512, 3072]
    step s    x_emb: LAT -> X image rows; the first norms (text from TXT0, image from X); 5 text
              blocks (the first one's residual reads TXT0 and writes X: no copy); 5 image
              blocks; 28 single blocks (the last one's text residual is skipped: no output
              reads it, and its image residual applies norm_out); proj_out -> V; euler LAT +=
              dt_s V
    (the VAE is its own configuration, plan_vae: the engine decodes in 512 px tiles; it is
    FLUX.2's: bf16(FLUX.3's float32 VAE) == FLUX.2 klein's, tensor for tensor)

Modulation is the host's (MODF, flux3_mod_params), from the bf16 tensors in transformer_host.bin: per
step s, with tb(x) = bf16(bf16(float32(x * 1000) / 1000) * 1000) and feat(t) = bf16(cos | sin of
t exp(-ln(10000) i / 128), i < 128):
    img = TE(feat(tb(sigma_s))) + TT(feat(tb(sigma_{s+1})))       TE: timestep_embedder,
    txt = TE(feat(0)) + TT(feat(tb(sigma_{s+1})))                 TT: target_timestep_embedder
    (sh, sc, ga) of mode m = chunk3(W_m silu(.)): early / single, image / txt
    (sc, sh) of norm_out = chunk2(W_out silu(img))
(TE / TT: linear_2(silu(linear_1 x)), no biases; sigma_16 = 0.) The runs are klein's: an op
reads one 6-vector slot [slack, v1, v2(, v3), slack, pad] of a step's MODF (module MOD_RUNS).
dt = sigma_{s+1} - sigma_s (the output is the velocity). Sigmas: linspace(1, 1/steps, steps)
through FlowMatchEulerDiscreteScheduler's static shift 6.93, terminal 0 appended.

Host inputs per image: XT (the 512 token rows' embeddings, 3072 apart, pad rows included),
LAT rows [128 latent values] (128 apart; token (h, w) row-major; channel c * 4 + 2 dy + dx as
the pipeline packs them; noise, then the model's values: the VAE configuration applies the
BatchNorm), the heads of the ops (prompt P, window L, image T, grid width). Per step count:
MODF and DT. Once: PARAMS.

Edits (not planned yet): references are VAE-encoded (vae_encoder, the same VAE) and packed
like the latents, x_embedders.image_cond, 5 image_cond blocks at the text's timestep (t = 0 +
target), then joined in the single blocks with l = -1, -2, .. (EW_ROPE=flux3 turns a reference
token k >= n_img on axis 3 by -2r). A bucket's [text | image N | reference N] has a second key
gap [512 + T, 512 + N) unless T = N: dit_fa's FA_GAP would need a second range (RTP_LEN 10).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_dit_kernels as xk  # noqa: E402  (stream helpers; no IRON import)
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "FLUX.3-image-klein-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)
# the edit configurations e<K> (export_flex_kernels --edits; edit_rows: K reference rows, K image rows up to 4096):
# four references of the largest image (1024 x 1024) at most
DEFAULT_EDITS = tuple(range(1024, 16384 + 1, 512))

# ---------------------------------------------------------------------------- shape

H = 3072                                     # transformer hidden = dit_ew's row element
EL = H
HEADS, HD = 24, 128
MLP = 9216                                   # mlp_ratio 3
N_MODE = 5                                   # per-mode blocks of each mode (num_layers)
N_SGL = 28                                   # joint single blocks
IN_N = 3 * H + 2 * MLP                       # a block's input GEMM: q | k | v | SwiGLU tiles
OUT_K = H + MLP                              # its output GEMM: [attention | SwiGLU hidden]
FU_LD = xk.fu_width(H, MLP)                  # 33792: q | k | v | attention (64-of-128) | SwiGLU
L_TXT = 512                                  # text rows (max_sequence_length)
TXT_MULTIPLE = 80                            # the pipeline's pad_multiple
LAT_CH = 128                                 # a token's values: 32 channels x 2 x 2
LAT_LD = 128
V_LD = 1024                                  # proj_out's N: 128 real columns
PATCH_PX = 16
EULER_ROWS = EL // 128                       # tokens per euler element (24)
STEPS = 16                                   # the distilled checkpoint's
SHIFT = 6.93                                 # Flux3SetTimestepsStep's constant shift
T_DIM = 256                                  # timestep_channels
IMAGE_ROPE_SCALE = 0.5

# The text encoder: Qwen3-VL-4B-Instruct's language model -- Qwen3-4B's shape (klein's text
# encoder ops and streams as they are), its own weights, RoPE theta 5e6 (mRoPE, all three
# position components equal for text: a 1-D RoPE), run to the last tap.
TAPS = (4, 8, 12, 16, 20, 24, 28, 32)       # text_encoder_out_layers
TE_LAYERS = max(TAPS)
TE_HID, TE_Q, TE_KV, TE_MLP, TE_PAD = 2560, 4096, 1024, 9728, 3072
TE_HEADS, TE_KV_HEADS = TE_Q // HD, TE_KV // HD
TE_THETA = 5e6
TE_PREFIX = "model.language_model."         # Qwen3VLForConditionalGeneration's keys
CTX_K = len(TAPS) * TE_HID                   # 20480 = joint_attention_dim
CTX_LD = kp._row(CTX_K + TE_PAD - TE_HID)    # 21504: the last tap writes one element past 20480
PAD_ID = 151643                              # <|endoftext|>, the tokenizer's pad token
PAD_POSITION = 1                             # the pipeline's position id of every pad token

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported).
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "flux3"}

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as
# the base value a stream is built with and the value of its probe build.
from flex_plan import (  # noqa: E402  (the base values most families share; their probes: flex_plan.head_slots)
    GW_BASE,                                 # dit_ew qk: grid_w
    NI_BASE,                                 # dit_ew qk: n_img (an edit's references)
    CP_BASE,                                 # dit_ew qk (te_qk): n_txt, the prompt's tokens
    GL_BASE,                                 # dit_fa (DF_GAP): gap_lo, the text window
)

# What the engine sets a head to, by the name an op's "heads" gives (the schedule repeats it).
HEAD_VALUES = {
    "prompt": "P, the prompt's tokens (<= 512)",
    "window": "L = min(80 ceil(P / 80), 512), the text rows the transformer attends to",
    "image": "T, the image's tokens",
    "text_rows+image": "512 + T",
    "grid_w": "the image's width in tokens (px / 16)",
}

# ---------------------------------------------------------------------------- modulation

# MODF, per step: one 6-vector slot per run (klein's MOD_SLOT; 36864 bytes, 4 KiB aligned). An
# ln run is (shift, scale), a res run (gate, shift, scale): the gate of the block it ends and
# the shift / scale of the next norm.
MOD_RUNS = [
    ("ln_txt", [("txt_e", "sh"), ("txt_e", "sc")]),
    ("ln_img", [("img_e", "sh"), ("img_e", "sc")]),
    ("res_txt", [("txt_e", "ga"), ("txt_e", "sh"), ("txt_e", "sc")]),        # text blocks 0-3
    ("res_txt_last", [("txt_e", "ga"), ("txt_s", "sh"), ("txt_s", "sc")]),   # text block 4
    ("res_img", [("img_e", "ga"), ("img_e", "sh"), ("img_e", "sc")]),
    ("res_img_last", [("img_e", "ga"), ("img_s", "sh"), ("img_s", "sc")]),
    ("sgl_txt", [("txt_s", "ga"), ("txt_s", "sh"), ("txt_s", "sc")]),        # single blocks 0-26
    ("sgl_img", [("img_s", "ga"), ("img_s", "sh"), ("img_s", "sc")]),
    ("sgl_img_last", [("img_s", "ga"), ("out", "sh"), ("out", "sc")]),       # block 27 + norm_out
]
RUN_INDEX = {name: i for i, (name, _) in enumerate(MOD_RUNS)}
MOD_SLOT = 6 * EL * 2                        # bytes
MODF_STEP = len(MOD_RUNS) * MOD_SLOT         # bytes per step
DT_SLOT = kp.DT_SLOT * EL * 2                # bytes: slack, dt (fp32 at its start), slack, pad
# the modulation heads (Flux3Modulation) and what their chunks are
MOD_SRC = {"txt_e": "early_stream_modulations.txt.linear.weight",
           "img_e": "early_stream_modulations.image.linear.weight",
           "txt_s": "single_stream_modulations.txt.linear.weight",
           "img_s": "single_stream_modulations.image.linear.weight",
           "out": "norm_out.linear.weight"}
MOD_CHUNKS = {"txt_e": ("sh", "sc", "ga"), "img_e": ("sh", "sc", "ga"), "txt_s": ("sh", "sc", "ga"),
              "img_s": ("sh", "sc", "ga"), "out": ("sc", "sh")}


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens


# ---------------------------------------------------------------------------- host setup

def chat_text(prompt: str) -> str:
    """Qwen3-VL-Instruct's chat template, one user turn, generation prompt (no system turn,
    no thinking block)."""
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def text_window(prompt_tokens: int) -> int:
    """L: the prompt's tokens padded to the pipeline's multiple of 80, at most 512."""
    return min(-(-prompt_tokens // TXT_MULTIPLE) * TXT_MULTIPLE, L_TXT)


def token_ids(tokenizer, prompt: str) -> tuple[np.ndarray, int]:
    """(ids [512] right-padded with <|endoftext|>, real length P <= 512)."""
    return kp.token_ids(tokenizer, prompt, chat_text)


def flux3_sigmas(steps: int = STEPS) -> np.ndarray:
    """The pipeline's sigmas, terminal 0 appended (float32, steps + 1 values):
    np.linspace(1, 1 / steps, steps) through FlowMatchEulerDiscreteScheduler's static shift."""
    s = fx.shift_sigmas(np.linspace(1.0, 1.0 / steps, steps).astype(np.float32), SHIFT)
    return np.append(s, np.float32(0)).astype(np.float32)


def model_time(sig) -> np.ndarray:
    """What the transformer turns into features: bf16(bf16(t / 1000) * 1000) of the scheduler's
    timestep t = float32(sigma * 1000) (the denoise loop casts t / 1000 to the latents' bf16,
    the model multiplies by 1000 in bf16)."""
    t = np.asarray(sig, np.float32) * np.float32(1000)
    t = (t / np.float32(1000)).astype(bfloat16).astype(np.float32)
    return (t * np.float32(1000)).astype(bfloat16).astype(np.float32)


def time_features(t: np.ndarray) -> np.ndarray:
    """Timesteps(256, flip_sin_to_cos, shift 0) of t [n], as bf16 values (float32 [n, 256])."""
    return fx.timestep_features(t, T_DIM).astype(bfloat16).astype(np.float32)


silu = fx.silu


def _embed(get, prefix: str, feat: np.ndarray) -> np.ndarray:
    """TimestepEmbedding without biases: linear_2(silu(linear_1 feat)), float32."""
    h = feat @ get(prefix + "linear_1.weight").T
    return (silu(h) @ get(prefix + "linear_2.weight").T).astype(np.float32)


def mod_vectors(get, sig: np.ndarray, steps: int | None = None, flow_map: bool = True) -> dict[str, np.ndarray]:
    """{(mode, chunk): float32 [steps, 3072]} of every vector MOD_RUNS names, per step.
    get(name) reads the transformer (float32). The base checkpoint is no flow map (flow_map False):
    it has no target embedder, and each mode takes its own time's embedding alone."""
    steps = len(sig) - 1 if steps is None else steps
    t = model_time(sig[:steps])
    img = _embed(get, "timestep_embedder.", time_features(t))
    txt = _embed(get, "timestep_embedder.", time_features(np.zeros(1, np.float32)))
    if flow_map:
        target = model_time(sig[1:steps + 1])        # the next sigma: 0 after the last step
        tgt = _embed(get, "target_timestep_embedder.", time_features(target))
        img, txt = img + tgt, txt + tgt
    act = {"img": silu(img), "txt": silu(txt)}
    out = {}
    for mode, weight in MOD_SRC.items():
        v = act["txt" if mode.startswith("txt") else "img"] @ get(weight).T
        for i, c in enumerate(MOD_CHUNKS[mode]):
            out[(mode, c)] = v[:, i * H:(i + 1) * H].astype(np.float32)
    return out


def flux3_mod_params(get, sig: np.ndarray, steps: int | None = None, flow_map: bool = True) -> np.ndarray:
    """MODF for the steps of `sig` (flux3_sigmas): bf16 [steps * MODF_STEP / 2]."""
    steps = len(sig) - 1 if steps is None else steps
    vec = mod_vectors(get, sig, steps, flow_map)
    out = np.zeros((steps, len(MOD_RUNS), 6, EL), bfloat16)
    for r, (_, vecs) in enumerate(MOD_RUNS):
        for j, key in enumerate(vecs):
            out[:, r, 1 + j] = vec[key].astype(bfloat16)
    return out.reshape(-1)


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_{s+1} - sigma_s as fp32 at its slot's second vector."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2)


# The tensors the engine needs to build MODF for another step count, in file order (bf16 in
# transformer_host.bin, as the checkpoint has them).
def host_weight_names(flow_map: bool = True) -> list[str]:
    names = [f"{e}.linear_{i}.weight" for e in ("timestep_embedder", "target_timestep_embedder")[:1 + flow_map]
             for i in (1, 2)]
    return names + list(MOD_SRC.values())


# ---------------------------------------------------------------------------- edits

EDIT_NOTES = """An edit's configuration e<R> (plan(refs=R), edit_rows): N image rows and R reference rows (N = R up to
EDIT_IMAGE_ROWS, the largest image; the configurations past it hold more references, not a larger image).
Rows [text 512 | references R | image N]: the references' tokens sit at the END of their part (rows
512 + R - rT .. 512 + R for r references of T tokens), the image's at the start of its own, so the
joint attention's keys are [0, L) and [512 + R - rT, 512 + R + T): ONE masked range [L, 512 + R - rT)
(dit_fa's gap, both ends set by heads) and the valid length. Every op works on a static row range, so
each part has its own modulation (MODR: the references at the text's timestep, t = 0 + target) and
its own qk op:
    references  x_embedders.image_cond once per image (LATR -> REF0), 5 image_cond blocks (their own
                weights, transformer_edit.bin) attending within the part (keys [R - rT, R): gap [0, R - rT));
                qk "m<R>_qkr": rows from tok0 = R, n_txt = 2R - rT - T, so a reference row is image
                token k = T + j and EW_ROPE=flux3 turns it as reference 1 + j / T (l = -1, -2, ..),
                the pipeline's image_cond_ids
    joint       the text rows' qk (m512_qkt), the references' (m<R>_qkr), the image's (m<N>_qki)
    the last single block's reference rows are not read
The text-to-image streams and schedules are untouched: an edit adds streams (e<R>_rattn, e<M>_jattn,
m<R>_qkr, and the GEMMs of M = 512 + R + N rows where no bucket has them) and its own buffers (LATR,
REF0, MODR, PARAMR)."""

# MODR, per step: the references' runs (MODF's slot format), from the image_cond modulation heads
# applied to the text's activation silu(temb(0) + temb_target(sigma_{s+1})).
REF_RUNS = [
    ("ln_ref", [("ref_e", "sh"), ("ref_e", "sc")]),
    ("res_ref", [("ref_e", "ga"), ("ref_e", "sh"), ("ref_e", "sc")]),       # reference blocks 0-3
    ("res_ref_last", [("ref_e", "ga"), ("ref_s", "sh"), ("ref_s", "sc")]),  # reference block 4
    ("sgl_ref", [("ref_s", "ga"), ("ref_s", "sh"), ("ref_s", "sc")]),       # single blocks 0-26
]
REF_RUN_INDEX = {name: i for i, (name, _) in enumerate(REF_RUNS)}
MODR_STEP = len(REF_RUNS) * MOD_SLOT
REF_MOD_SRC = {"ref_e": "early_stream_modulations.image_cond.linear.weight",
               "ref_s": "single_stream_modulations.image_cond.linear.weight"}
REF_BLOCKS = [(f"ref{b}", f"mode_blocks.image_cond.{b}.") for b in range(N_MODE)]
# the references' qk heads: n_txt = 2R - rT - T (ref_cp), the grid's width, n_img = T
REF_QK_HEADS = {"cp": "ref_cp", "gw": "grid_w", "ni": "image"}
EDIT_HEAD_VALUES = {
    "ref_cp": "2R - rT - T: the references' qk rows (from tok0 = R) before it are padding",
    "ref_rows": "R, the reference part's rows",
    "ref_lead": "R - rT: the reference part's padding rows, masked (the gap's end in its attention)",
    "edit_gap": "512 + R - rT: the joint attention's masked keys end (from the window L)",
    "edit_rows+image": "512 + R + T: the joint attention's valid length",
}
GH_BASE, GH_PROBE = 19, 85                   # dit_fa (DF_GAP): gap_hi


EDIT_IMAGE_ROWS = 4096                       # an edit's image rows at most: the largest image (1 MP)


def edit_rows(K: int) -> tuple[int, int]:
    """(N, R) of the edit configuration e<K>: R = K reference rows, N = K image rows up to EDIT_IMAGE_ROWS (the
    configurations past it hold more references, not a larger image)."""
    return min(K, EDIT_IMAGE_ROWS), K


def edit_plan(K: int, steps: int = None) -> "EditPlan":
    """The plan of the edit configuration e<K> (edit_rows)."""
    N, R = edit_rows(K)
    return plan(STEPS if steps is None else steps, N, refs=R)


class EditPlan(fx.ZPlan):
    """An edit's plan: its key is e<R> (the references' rows; the image's N = R up to EDIT_IMAGE_ROWS)."""

    def __init__(self, *args, refs: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.refs = refs

    @property
    def key(self) -> str:
        return f"e{self.refs}"


def ref_mod_params(get, sig: np.ndarray, steps: int | None = None, flow_map: bool = True) -> np.ndarray:
    """MODR for the steps of `sig`: bf16 [steps * MODR_STEP / 2]. A model that is no flow map (the base) has no
    target embedder: its references' activation is silu(TE(0)), the same at every step."""
    steps = len(sig) - 1 if steps is None else steps
    act = np.repeat(_embed(get, "timestep_embedder.", time_features(np.zeros(1, np.float32))), steps, axis=0)
    if flow_map:
        act = act + _embed(get, "target_timestep_embedder.", time_features(model_time(sig[1:steps + 1])))
    act = silu(act)
    vec = {}
    for mode, weight in REF_MOD_SRC.items():
        v = act @ get(weight).T
        for i, c in enumerate(("sh", "sc", "ga")):
            vec[(mode, c)] = v[:, i * H:(i + 1) * H].astype(np.float32)
    out = np.zeros((steps, len(REF_RUNS), 6, EL), bfloat16)
    for r, (_, vecs) in enumerate(REF_RUNS):
        for j, key in enumerate(vecs):
            out[:, r, 1 + j] = vec[key].astype(bfloat16)
    return out.reshape(-1)


def ref_weight_specs() -> dict[str, tuple]:
    """An edit's own GEMM weights (transformer_edit.bin): x_embedders.image_cond and the 5 image_cond blocks,
    packed as the image's (dit_weight_specs)."""
    sw = kp._pack().interleave_swiglu
    specs = {"x_emb_ref": (512, H, lambda g: _grid(g("x_embedders.image_cond.weight").T, 512, H))}
    for tag, p in REF_BLOCKS:
        specs |= {
            f"{tag}.in": (H, IN_N, lambda g, p=p: sw(np.concatenate(
                [g(p + f"attn.to_{c}.weight") for c in "qkv"] + [g(p + "ff.linear_in.weight")]).T, 3 * H)),
            f"{tag}.out": (OUT_K, H, lambda g, p=p: np.concatenate(
                [g(p + "attn.to_out.0.weight"), g(p + "ff.linear_out.weight")], axis=1).T.copy()),
        }
    return specs


def ref_host_weight_names() -> list[str]:
    """The tensors the engine needs to build MODR for another step count (bf16 in transformer_edit_host.bin)."""
    return list(REF_MOD_SRC.values())


def ref_param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table([(f"qk_{tag}", 5) for tag, _ in REF_BLOCKS], EL)


def fill_ref_params(get_dit) -> np.ndarray:
    """PARAMR contents (bf16): the image_cond blocks' q / k norm weights with FLUX.3's tables."""
    ewp = ew_params()
    table, total = ref_param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for tag, p in REF_BLOCKS:
        put(f"qk_{tag}", ewp.flux3_qk_params(get_dit(p + "attn.norm_q.weight"), get_dit(p + "attn.norm_k.weight")))
    return out


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


BLOCKS = [(f"txt{b}", f"txt_mode_blocks.{b}.") for b in range(N_MODE)] + \
         [(f"img{b}", f"mode_blocks.image.{b}.") for b in range(N_MODE)] + \
         [(f"sgl{j}", f"single_transformer_blocks.{j}.") for j in range(N_SGL)]


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer. A
    block is klein's single block: in = [q | k | v | ff.linear_in (SwiGLU tiles)], out =
    [to_out | ff.linear_out] stacked on K (attention output first, as FU holds them)."""
    sw = kp._pack().interleave_swiglu
    specs = {
        "ctx_emb": (CTX_K, H, lambda g: g("context_embedder.weight").T.copy()),
        "x_emb": (512, H, lambda g: _grid(g("x_embedders.image.weight").T, 512, H)),
        "proj_out": (H, V_LD, lambda g: _grid(g("proj_out.weight").T, H, V_LD)),
    }
    for tag, p in BLOCKS:
        specs |= {
            f"{tag}.in": (H, IN_N, lambda g, p=p: sw(np.concatenate(
                [g(p + f"attn.to_{c}.weight") for c in "qkv"] + [g(p + "ff.linear_in.weight")]).T, 3 * H)),
            f"{tag}.out": (OUT_K, H, lambda g, p=p: np.concatenate(
                [g(p + "attn.to_out.0.weight"), g(p + "ff.linear_out.weight")], axis=1).T.copy()),
        }
    return specs


def te_getter(get):
    """klein's text encoder names (model.layers.N...) on the Qwen3-VL checkpoint's."""
    return lambda name: get(name.replace("model.", TE_PREFIX, 1))


def te_weight_specs() -> dict[str, tuple]:
    """The text encoder's GEMM weights (layers 0-31); get is te_getter's. klein's, which read
    klein's active shape: it must be the 4B's (Qwen3-4B, this encoder's widths)."""
    assert (kp.TE_HID, kp.TE_Q, kp.TE_KV, kp.TE_MLP) == (TE_HID, TE_Q, TE_KV, TE_MLP), \
        "FLUX.3's text encoder has Qwen3-4B's shape: klein_pipeline's active shape must be KLEIN_4B"
    return kp.te_weight_specs(TE_LAYERS, TE_PAD)


def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs: every block's qk block, then the text encoder's (layer 32's
    input norm is the last tap's, whose normed output is not read)."""
    return [(f"qk_{tag}", 5) for tag, _ in BLOCKS] + kp.te_param_slots(TE_LAYERS, TE_LAYERS + 1)


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def ew_params():
    """dit_ew's parameter builders at EL 3072 (make_test.py reads EW_EL when it is loaded)."""
    return fx.ew_params(EL)


def fill_params(get_dit, get_te) -> np.ndarray:
    """PARAMS contents (bf16): every block's q / k norm weights and FLUX.3's half-angle RoPE
    tables, the text encoder's (Qwen tables at theta 5e6) and RMSNorm weights. get_te is
    te_getter's."""
    ewp = ew_params()
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, norm_vec = kp.param_writer(table, out, EL)
    for tag, p in BLOCKS:
        put(f"qk_{tag}", ewp.flux3_qk_params(get_dit(p + "attn.norm_q.weight"), get_dit(p + "attn.norm_k.weight")))
    kp.fill_te_params(put, norm_vec, ewp, get_te, TE_LAYERS, TE_LAYERS + 1,
                      qk_params=lambda wq, wk: ewp.qwen_qk_params(wq, wk, TE_THETA))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024, refs: int = 0) -> fx.ZPlan:
    """A token bucket: the text phase and `steps` steps over `tokens` image rows (a multiple of
    512), no VAE. An op that takes runtime parameters has "heads": {slot: HEAD_VALUES name}.
    Streams are named by their row count (m<R>_...): one stream serves ops with other values.
    refs > 0: an edit's configuration (EDIT_NOTES), with `refs` reference rows (a bucket size)."""
    assert tokens > 0 and tokens % 512 == 0, tokens
    N, R = tokens, refs
    M = L_TXT + R + N
    I0 = L_TXT + R                               # the image's first row
    Tp = EULER_ROWS * euler_elems(N)
    pl = EditPlan(0, steps, tokens=N, refs=R) if R else fx.ZPlan(0, steps, tokens=N)
    B = pl.buffers
    for n, nb in {
        "XT": L_TXT * TE_PAD, "ZT": L_TXT * TE_PAD, "QT": L_TXT * (TE_Q + 2 * TE_KV), "OT": L_TXT * TE_Q,
        "AT": L_TXT * TE_PAD, "GT": L_TXT * 2 * TE_MLP, "CTX": L_TXT * CTX_LD, "TXT0": L_TXT * H,
        "X": M * H, "Zn": M * H, "AO": M * H, "FU": M * FU_LD, "V": Tp * V_LD,
        "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    }.items():
        B[n] = nb * 2
    B["DT"], B["MODF"] = steps * DT_SLOT, steps * MODF_STEP
    pl.params, B["PARAMS"] = param_table()
    if R:
        B["REF0"], B["LATR"] = R * H * 2, (R * LAT_LD + 512) * 2
        B["MODR"] = steps * MODR_STEP
        pl.meta["ref_params"], B["PARAMR"] = ref_param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, run):
        r = RUN_INDEX[run]
        return ("buf", "MODF", s * MODF_STEP + r * MOD_SLOT, (len(MOD_RUNS[r][1]) + 2) * EL * 2)

    def modr(s, run):
        r = REF_RUN_INDEX[run]
        return ("buf", "MODR", s * MODR_STEP + r * MOD_SLOT, (len(REF_RUNS[r][1]) + 2) * EL * 2)

    def parr(name):
        off, nb = pl.meta["ref_params"][name]
        return ("buf", "PARAMR", off, nb)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    def mode_blocks(b, s, modes):
        """Per-mode block b of every mode, op by op (the modes are independent until the
        single blocks: one kernel-set switch per op kind, not per mode). modes: (tag, first
        row, rows, qk stream, its heads, attention stream, its heads, the residual's input
        for block 0 (TXT0 for the text: the context embedder's output, kept), run prefix,
        the modulation's view (mod or modr), the qk parameters' (par or parr)).
        Zn's rows hold the block's modulated norm on entry; the residual op writes X's rows
        and the next norm (the mode's, or after block 4 the single blocks')."""
        last = b == N_MODE - 1
        v = {tag: (rows("Zn", H, r0, R), rows("FU", FU_LD, r0, R), rows("AO", H, r0, R), rows("X", H, r0, R))
             for tag, r0, R, *_ in modes}
        for tag, r0, R, *_ in modes:
            gemm(f"m{R}_in", v[tag][0], f"{tag}{b}.in", v[tag][1])
        for tag, r0, R, qk, qk_heads, *_, qkp in modes:
            fu = v[tag][1]
            ew(qk, fu, fu, qkp(f"qk_{tag}{b}"), fu, fu, f"{tag}{b} qk", qk_heads)
        for tag, r0, R, qk, qk_heads, attn, attn_heads, *_ in modes:
            op("fa", attn, [v[tag][1]] * 4, f"{tag}{b} attention", attn_heads)
        for tag, r0, R, *_ in modes:
            gemm(f"m{R}_out", v[tag][1], f"{tag}{b}.out", v[tag][2])
        for tag, r0, R, qk, qk_heads, attn, attn_heads, x0, run, modv, _ in modes:
            zn, _, ao, x = v[tag]
            ew(f"m{R}_res", x0 if b == 0 and x0 else x, ao, modv(s, f"{run}_last" if last else run), zn, x,
               f"{tag}{b} residual + " + ("single norm" if last else "next norm"))

    # -- text encoder, context embedder (once per image: no timestep)
    rec.phase = "text"
    kp.text_encoder_ops(gemm, ew, op, whole, par, TE_LAYERS, TAPS)
    for o in ops:
        if o["stream"] == "te_attn":
            o["heads"] = {"vl": "prompt"}
        elif o["stream"] == "te_qk":
            o["heads"] = {"cp": "prompt"}
    gemm("ctx_emb", whole("CTX"), "ctx_emb", whole("TXT0"), "context_embedder")
    if R:                                        # the references' embedding (their latents do not move)
        gemm(f"m{R}_x_emb", whole("LATR"), "x_emb_ref", whole("REF0"), "x_embedders.image_cond")

    # -- denoising steps
    txt0 = whole("TXT0")
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", rows("X", H, I0, N))
        ew("m512_ln", txt0, None, mod(s, "ln_txt"), rows("Zn", H, 0, L_TXT), None, "text norm (txt mode)")
        if R:
            ew(f"m{R}_ln", whole("REF0"), None, modr(s, "ln_ref"), rows("Zn", H, L_TXT, R), None,
               "reference norm (image_cond mode)")
        ew(f"m{N}_ln", rows("X", H, I0, N), None, mod(s, "ln_img"), rows("Zn", H, I0, N), None,
           "image norm (image mode)")
        modes = [("txt", 0, L_TXT, "m512_qkt", None, "m512_attn", {"vl": "window"}, txt0, "res_txt", mod, par)]
        if R:
            modes.append(("ref", L_TXT, R, f"m{R}_qkr", REF_QK_HEADS, f"e{R}_rattn", {"vl": "ref_rows", "gh": "ref_lead"},
                          whole("REF0"), "res_ref", modr, parr))
        modes.append(("img", I0, N, f"m{N}_qki", {"gw": "grid_w"}, f"m{N}_attn", {"vl": "image"}, None,
                      "res_img", mod, par))
        for b in range(N_MODE):
            mode_blocks(b, s, modes)
        for j in range(N_SGL):
            tag, last = f"sgl{j}", j == N_SGL - 1
            gemm(f"m{M}_in", whole("Zn"), f"{tag}.in", whole("FU"))
            if R:                                # per part: the references are not where qkj's rows put them
                ft, fr, fi = rows("FU", FU_LD, 0, L_TXT), rows("FU", FU_LD, L_TXT, R), rows("FU", FU_LD, I0, N)
                ew("m512_qkt", ft, ft, par(f"qk_{tag}"), ft, ft, f"{tag} qk text")
                ew(f"m{R}_qkr", fr, fr, par(f"qk_{tag}"), fr, fr, f"{tag} qk references", REF_QK_HEADS)
                ew(f"m{N}_qki", fi, fi, par(f"qk_{tag}"), fi, fi, f"{tag} qk image", {"gw": "grid_w"})
                op("fa", f"e{M}_jattn", [whole("FU")] * 4, f"{tag} attention",
                   {"vl": "edit_rows+image", "gl": "window", "gh": "edit_gap"})
            else:
                ew(f"m{M}_qkj", whole("FU"), whole("FU"), par(f"qk_{tag}"), whole("FU"), whole("FU"),
                   f"{tag} qk", {"gw": "grid_w"})
                op("fa", f"m{M}_jattn", [whole("FU")] * 4, f"{tag} attention",
                   {"vl": "text_rows+image", "gl": "window"})
            gemm(f"m{M}_out", whole("FU"), f"{tag}.out", whole("AO"))
            if not last:                     # the last block's text (and references') rows are not read
                xt = rows("X", H, 0, L_TXT)
                ew("m512_res", xt, rows("AO", H, 0, L_TXT), mod(s, "sgl_txt"), rows("Zn", H, 0, L_TXT), xt,
                   f"{tag} residual text")
                if R:
                    xr = rows("X", H, L_TXT, R)
                    ew(f"m{R}_res", xr, rows("AO", H, L_TXT, R), modr(s, "sgl_ref"), rows("Zn", H, L_TXT, R), xr,
                       f"{tag} residual references")
            xi = rows("X", H, I0, N)
            ew(f"m{N}_res", xi, rows("AO", H, I0, N), mod(s, "sgl_img_last" if last else "sgl_img"),
               rows("Zn", H, I0, N), xi, f"{tag} residual image" + (" + norm_out" if last else ""))
        gemm(f"m{N}_proj_out", rows("Zn", H, I0, N), "proj_out", rows("V", V_LD, 0, N))
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format; an op
    with runtime parameters has a fifth element, its heads)."""
    sch = {
        "model": "flux3", "tokens": pl.tokens, "steps": pl.steps, "text_tokens": L_TXT,
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": dict(pl.buffers),
        # MODF and DT of the plan's step count: the bundle's files (the engine writes both
        # again for another count, from transformer_host.bin)
        "init": fx.step_init(pl, "MODF"),
        "ones": [],                                      # no bias anywhere
        "inputs": {
            "tokens": "XT", "token_row_elems": TE_PAD, "latents": "LAT",
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MODF", "mod_step_bytes": MODF_STEP,
            # the text window: P prompt tokens (<= max_tokens), rows P..511 <|endoftext|>; the
            # transformer attends to L = min(window_multiple ceil(P / window_multiple), 512)
            "max_tokens": L_TXT, "pad_id": PAD_ID, "window_multiple": TXT_MULTIPLE,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": fx.schedule_ops(pl),
    }
    return sch | (edit_entries(pl, sch) if isinstance(pl, EditPlan) else {})


def edit_entries(pl: "EditPlan", base: dict) -> dict:
    """What an edit's schedule adds to the bucket schedule `base` (EDIT_NOTES): the reference part, MODR / PARAMR
    and their files, the head values its ops name (each merged into base's entry, after its keys)."""
    return {
        "refs": pl.refs,
        "init": base["init"] | {"PARAMR": "params_edit.bin", "MODR": f"modr_{pl.steps}.bin"},
        "inputs": base["inputs"] | {
            # the references' latents: rT rows at the END of LATR's R rows (LAT's row format)
            "reference_latents": "LATR", "reference_rows": pl.refs,
            "mod_ref": "MODR", "mod_ref_step_bytes": MODR_STEP,
        },
        "head_values": base["head_values"] | EDIT_HEAD_VALUES,
    }


def plan_vae(R: int = 512, hd: int = 128) -> fx.ZPlan:
    """The VAE as its own configuration: the decode of one R x R tile from LAT rows as the
    transformer leaves them (128 apart, 128 values) to RGBA -- klein's vae<R> plan (FLUX2
    variant: BatchNorm, unpatchify and post_quant_conv in latent_in). hd: the fa set's head
    dimension (vae_decoder.plan)."""
    import vae_decoder as vd
    return fx.vae_plan(vd.plan(R, hd=hd), R)


def vae_schedule(pl: fx.ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    """The VAE configuration's schedule (zimage_pipeline.vae_schedule's format)."""
    import vae_decoder as vd
    return fx.vae_schedule(pl, table, index, weight_bytes, block_bytes, vd.BLOCK * vd.EL * 2, "flux3", LAT_LD, LAT_CH)


# ---------------------------------------------------------------------------- streams

def _row_counts(buckets: list[int]) -> list[int]:
    """The row counts blocks run over: the text's 512, each bucket's N and N + 512."""
    return sorted({L_TXT} | {r for N in buckets for r in (N, N + L_TXT)})


GAP0 = fx.GAP0                               # a DF_GAP set's stream without a key gap


def gemm_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    out = xk.qwen3_te_streams(L_TXT, hidden=TE_HID, heads=TE_HEADS, kv_heads=TE_KV_HEADS,
                              mlp=TE_MLP, pad=TE_PAD)
    out["ctx_emb"] = dict(M=L_TXT, K=CTX_K, N=H, layout={"lda": CTX_LD, "a_size": L_TXT * CTX_LD},
                          role="context_embedder (CTX row stride 21504)")
    for R in _row_counts(buckets):
        out[f"m{R}_in"] = dict(M=R, K=H, N=IN_N, role=f"block q|k|v|ff_in, {R} rows",
                               layout={"ldc": FU_LD, "epi": {"first_cb": 3 * H // 1024, "gap": 2 * H}})
        out[f"m{R}_out"] = dict(M=R, K=OUT_K, N=H, role=f"block to_out|ff_out, {R} rows",
                                layout={"a_gather": True, "a_col": 3 * H, "lda": FU_LD, "a_size": R * FU_LD})
    for N in buckets:
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=H, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="x_embedders.image (K 128 -> 512)")
        out[f"m{N}_proj_out"] = dict(M=N, K=H, N=V_LD, role="proj_out (N 128 -> 1024)")
    for K in edits:                              # an edit's single blocks: 512 + R + N rows, its references' blocks R
        N, R = edit_rows(K)
        for M in (R, L_TXT + R + N):
            out.setdefault(f"m{M}_in", dict(M=M, K=H, N=IN_N, role=f"block q|k|v|ff_in, {M} rows",
                                            layout={"ldc": FU_LD, "epi": {"first_cb": 3 * H // 1024, "gap": 2 * H}}))
            out.setdefault(f"m{M}_out", dict(M=M, K=OUT_K, N=H, role=f"block to_out|ff_out, {M} rows",
                                             layout={"a_gather": True, "a_col": 3 * H, "lda": FU_LD,
                                                     "a_size": M * FU_LD}))
        out.setdefault(f"m{R}_x_emb", dict(M=R, K=512, N=H, layout={"lda": LAT_LD, "a_size": R * LAT_LD + 512},
                                           role="x_embedders.image (K 128 -> 512)"))
    return out


def fa_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """Every stream of the set carries its key gap (GAP0: none): the set is a DF_GAP build."""
    out = {"te_attn": dict(L=L_TXT, heads=TE_HEADS, kv_heads=TE_KV_HEADS, causal=1, valid_len=L_TXT,
                           layout=dict(qkv_ld=TE_Q + 2 * TE_KV, k_col=TE_Q, v_col=TE_Q + TE_KV, o_ld=TE_Q),
                           role="text_encoder.attention") | GAP0}
    lay = dict(qkv_ld=FU_LD, k_col=H, v_col=2 * H, o_ld=FU_LD, o_col=3 * H, o_interleave=1)
    for R in sorted({L_TXT} | set(buckets)):
        out[f"m{R}_attn"] = dict(L=R, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0, layout=lay,
                                 role="per-mode attention" if R == L_TXT else "per-mode attention (image)") | GAP0
    for N in buckets:
        out[f"m{N + L_TXT}_jattn"] = dict(L=N + L_TXT, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                          layout=lay, gap_lo=GL_BASE, gap_hi=L_TXT,
                                          role="joint attention (keys < 512 + T, not [L, 512))")
    for K in edits:                              # EDIT_NOTES: both ends of the gap from heads
        N, R = edit_rows(K)
        out[f"e{R}_rattn"] = dict(L=R, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0, layout=lay,
                                  gap_lo=0, gap_hi=GH_BASE, role="reference attention (keys [R - rT, R))")
        out[f"e{L_TXT + R + N}_jattn"] = dict(L=L_TXT + R + N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                              layout=lay, gap_lo=GL_BASE, gap_hi=GH_BASE,
                                              role="edit joint attention (keys < 512 + R + T, not [L, 512 + R - rT))")
    return out


def ew_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """dit_ew specs at EL = 3072, EW_ROPE=flux3 (EW_ENV)."""
    el = EL

    def view(T, ld=H, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def ln(T):
        return {"op": "ln_mod", "a": view(T), "y": view(T), "p_off": el, "n_par": 2,
                "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * H, "B": el, "P": 4 * el, "Y": T * H, "Z": el}}

    def res(T):
        return {"op": "res_ln_mod", "a": view(T), "b": view(T), "y": view(T), "z": view(T),
                "p_off": el, "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2},
                "sizes": {"X": T * H, "B": T * H, "P": 5 * el, "Y": T * H, "Z": T * H}}

    def qk(T, n_txt, grid_w):
        # q heads in A at column 0 of FU, k heads in B at column 3072, in place; n_img 0 (no
        # reference): rows past the image's grid are padding, turned and never read
        return {"op": "qk", "rope": "flux3", "a": view(T, FU_LD), "b": view(T, FU_LD, H),
                "y": view(T, FU_LD), "z": view(T, FU_LD, H), "p_off": el, "n_par": 3, "tok0": 0,
                "n_txt": n_txt, "grid_w": grid_w, "n_img": 0, "heads": HEADS,
                "sizes": {k: T * FU_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}

    # klein's text encoder streams (its shape is this encoder's), te_qk with the prompt's
    # length in n_txt (rows from it on at position 1), and the 8 taps into CTX's 21504 row
    te = xk.klein_ew_streams([], hidden=H, mlp=MLP, text_tokens=L_TXT, patch_px=PATCH_PX, te=xk.TE_4B)
    out = {"te_rms": te["te_rms"], "te_res_rms": te["te_res_rms"], "te_qk": te["te_qk"] | {"n_txt": CP_BASE}}
    out |= kp.te_tap_streams(TAPS, L_TXT, TE_HID, CTX_LD, el)
    out["m512_ln"], out["m512_res"] = ln(L_TXT), res(L_TXT)
    out["m512_qkt"] = qk(L_TXT, L_TXT, 1)                # text rows: (0, 0, 0, l)
    for N in buckets:
        out[f"m{N}_ln"], out[f"m{N}_res"] = ln(N), res(N)
        out[f"m{N}_qki"] = qk(N, 0, GW_BASE)             # image rows only
        out[f"m{N + L_TXT}_qkj"] = qk(N + L_TXT, L_TXT, GW_BASE)   # [text 512 | image]
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    for K in edits:                              # the references' rows from token R (EDIT_NOTES)
        N, R = edit_rows(K)
        out.setdefault(f"m{R}_ln", ln(R))
        out.setdefault(f"m{R}_res", res(R))
        out[f"m{R}_qkr"] = qk(R, CP_BASE, GW_BASE) | {"tok0": R, "n_img": NI_BASE}
    return out


def bucket_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role) and of the
    edit configurations `edits` (edit_rows: image rows N, each a bucket too, and reference rows R)."""
    assert {edit_rows(K)[0] for K in edits} <= set(buckets), "an edit configuration's streams include its bucket's"
    return {"gemm": gemm_streams(buckets, edits), "fa": fa_streams(buckets, edits), "ew": ew_streams(buckets, edits)}


def vae_streams(R: int = 512, hd: int = 128) -> dict[str, dict]:
    """{set: {stream: spec}} of the VAE configuration: klein's vae<R> streams, its attention
    stream with GAP0 (the fa set is one DF_GAP build). hd: the fa set's head dimension."""
    import vae_decoder as vd
    return {kset: {n: sp | GAP0 for n, sp in specs.items()} if kset == "fa" else specs
            for kset, specs in fx.vae_roles(vd.stream_specs([R], hd=hd)).items()}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: every attention's valid length, the
    joint attention's key gap (gl), the image qk streams' grid width, te_qk's prompt length."""
    out = fx.head_slots(sets, gh=(GH_BASE, GH_PROBE))
    slots = fx.QK_SLOTS
    for n, s in sets["ew"].items():
        if s["op"] != "qk":
            continue
        if s.get("tok0"):                        # an edit's references (m<R>_qkr)
            out[("ew", n)] = {k: slots[k] for k in ("cp", "gw", "ni")}
        elif s.get("grid_w") == GW_BASE:
            out[("ew", n)] = {"gw": slots["gw"]}
        elif s.get("rope") == "qwen":
            out[("ew", n)] = {"cp": slots["cp"]}
    return out


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what an image in a bucket can need. vl: the prompt and its
    window (1..512), the image (T) and the joint length (512 + T); cp: the prompt; gl: the
    windows (multiples of 80, and 512)."""
    out = {"vl": {}, "gw": {}, "cp": {}, "gl": {}}
    windows = sorted({text_window(p) for p in range(1, L_TXT + 1)})
    for N in buckets:
        lo = fx.first_token(N, buckets)
        out["vl"][N] = sorted(set(range(1, L_TXT + 1)) | set(range(lo, N + 1))
                              | set(range(L_TXT + lo, L_TXT + N + 1)))
        out["gw"][N] = fx.grid_values(grid_min, grid_max)
        out["cp"][N] = list(range(1, L_TXT + 1))
        out["gl"][N] = windows
    return out


def edit_head_values(edits: list[int], grid_min: int = 16, grid_max: int = 256,
                     max_refs: int = 4) -> dict[str, dict[str, list[int]]]:
    """{slot: {e<K>: [values]}}: what an edit in configuration e<K> (edit_rows: N, R) can need: images of T <= N
    tokens and r <= max_refs references whose rT tokens no smaller configuration holds (the engine runs an edit in
    the smallest one: rT in (R', R], R' the configuration's before, 0 for the first)."""
    windows = sorted({text_window(p) for p in range(1, L_TXT + 1)})
    out = {s: {} for s in ("vl", "gw", "cp", "gl", "gh", "ni")}
    edits = sorted(edits)
    for i, K in enumerate(edits):
        (N, R), k = edit_rows(K), f"e{K}"
        lo = edit_rows(edits[i - 1])[1] if i else 0
        pairs = [(r, T) for r in range(1, max_refs + 1) for T in range(lo // r + 1, min(N, R // r) + 1)]
        images = {T for _, T in pairs}
        out["vl"][k] = sorted(set(range(1, L_TXT + 1)) | images | {R} | {L_TXT + R + T for T in images})
        out["gw"][k] = fx.grid_values(grid_min, grid_max)
        out["cp"][k] = sorted(set(range(1, L_TXT + 1)) | {2 * R - r * T - T for r, T in pairs})
        out["gl"][k] = windows
        out["gh"][k] = sorted({R - r * T for r, T in pairs} | {L_TXT + R - r * T for r, T in pairs})
        out["ni"][k] = sorted(images)
    return out


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step")
        print(*fx.phase_lines(pl), fx.streams_line(bucket_streams([N])), sep="\n")
    print(fx.vae_line(plan_vae(), vae_streams()))

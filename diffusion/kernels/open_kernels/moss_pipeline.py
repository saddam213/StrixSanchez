r"""moss_pipeline: MOSS-Image (OpenMOSS-Team/MOSS-Image-SFT with the 4-step LoRA of
akhaliq/MOSS-Image-SFT-4-steps merged; pipeline_moss_image.py is the reference) text-to-image on the
NPU -- the schedule of a token bucket (the denoising steps; the text encoder is the CPU's), the VAE's
own configuration (FLUX.3's: FLUX.2's VAE), the weight packing, the parameter buffers and the stream
specs, on the kernel sets klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew; dit_conv / vae_ew for
the VAE). Read flux3_pipeline and krea2_pipeline first.

The transformer: hidden 3072 = 24 heads of 128, 42 single-stream pre-norm blocks over [text | image],
no biases in the blocks:
    n = RMSNorm(x) w1 (1 + scale_a) + shift_a                     (RMSNorm eps 1e-6, w1 the block's)
    x += gate_a * o(attn(n))                                      attn: q / k RMSNorm per head, RoPE
    n = RMSNorm(x) w2 (1 + scale_f) + shift_f
    x += gate_f * down(situ(hidden(n), gate(n)))                  (MLP 8192)
    situ(h, g) = 4 tanh(g / 4) sigmoid(g) * 25 tanh(h / 25)
The modulation is SHARED by the 42 blocks: (shift_a, scale_a, gate_a, shift_f, scale_f, gate_f) =
shared_block_modulation(time), time = time_embedding(cos | sin of t 10000^(-i / 128)), t the
scheduler's timestep (sigma * 1000); the host folds each block's norm weights in. The final norm:
RMSNorm(x) w (1 + scale) + shift, (shift, scale) = video_head_modulation(time). RoPE: four axes (r, f,
h, w) of 16 bands, f_k = 10000^(-k / 16), rotate-half pairs; text token j at (0, j, 0, 0), image
token (h, w) at (0, L, h - (H - 1) / 2, w - (W - 1) / 2) for a prompt of L tokens (dit_ew
EW_ROPE=moss turns them, each axis shifted to whole half-steps: ew.cc moss_rope_token).

Text, on the CPU, once per prompt (moss_text.hpp, export_moss_text.py): Qwen3.5-9B's last hidden state
of the chat-templated prompt (CHAT_TEMPLATE: the pipeline's enable_thinking template), through the
model's text_embedder (proj 4096 -> 3072, two refiner blocks): TXT [512, 3072], the prompt's L rows
(L <= 512), zero after.

Rows. [text 512 | image N], M = 512 + N: the text window and the bucket's N image rows (T <= N in use,
any grid). The text rows are copied from TXT at the start of every step (dit_ew euler with dt 0).
Attention keys: [0, L) and [512, 512 + T) -- valid length 512 + T and dit_fa's key gap [L, 512)
(a DF_GAP set: gap_lo = L is a head, gap_hi = 512 the stream's). The text's order and padding are
the pipeline's: it runs each prompt at its true length.

Per step, in dispatch order:
    x_emb: LAT -> X rows 512.. (the bias via LAT's ones column); TXT -> X rows 0..511; norm1 of block
    0; 42 blocks (the last one's FF residual over the image rows only, then the final norm into Zn's
    image rows); final -> V; euler LAT += dt_s V
    (the VAE is its own configuration, FLUX.3's plan_vae: the engine decodes in 512 px tiles. MOSS-Image's
    VAE is FLUX.2's encoder and BatchNorm with a smaller distilled decoder: FLUX.2's own decoder reads
    its latents)

The FF activation is dit_gemm's epilogue in a DG_EPI=situ build (mm_dit.cc): the ffin weight is
[gate | hidden] in the epilogue's interleaved order, ffout reads the 64-of-128 result (a_gather).

LAT rows are [128 values | 1.0 at column 128 | zeros], 256 apart: token (h, w) row-major, channel
c * 4 + 2 dy + dx (the pipeline's packing, FLUX.2's); noise, then the model's values (the VAE
configuration applies the BatchNorm).

Modulation is the host's (MOD, moss_mod_params, from transformer_host.bin): per step one 6-vector slot per run
[slack, v1, v2(, v3), slack, pad]: "ln0" (shift_a, m1 of block 0), then per block j "a<j>" (gate_a,
shift_f, m2 of j) and "f<j>" (gate_f, shift_a, m1 of j + 1; the last block's: gate_f, the head's
shift, the final m), m = bf16(w bf16(1 + scale)). dt = sigma_{s+1} - sigma_s (the output is the
velocity). Sigmas: MOSSImageScheduler's (moss_sigmas).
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

FAMILY = "MOSS-Image-Turbo-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)

# ---------------------------------------------------------------------------- shape

H = 3072                                     # transformer hidden = dit_ew's row element
EL = H
HEADS, HD = 24, 128
QKV_LD = 3 * H                               # a fused row [q | k | v]
MLP = 8192
FF_N = 2 * MLP                               # ffin: [gate | hidden] in situ tiles
N_LAYERS = 42
L_TXT = 512                                  # text rows (the prompt's tokens, at most)
TEXT_DIM = 4096                              # Qwen3.5-9B's hidden size (the text_embedder's input)
LAT_CH, LAT_LD, LAT_ONE = 128, 256, 128      # a token's values, the row, x_emb's bias column
V_LD = 1024                                  # final's N: 128 real columns
EULER_ROWS = EL // 128                       # tokens per euler element (24)
STEPS = 4                                    # the 4-step LoRA's
SHIFT = 5.0                                  # MOSSImageScheduler's shift (training_shift 1)
TRAIN_STEPS = 1000
T_DIM = 256                                  # freq_dim
CHAT_TEMPLATE = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported), and dit_gemm's
# epilogue (DG_EPI: the whole kernel set's).
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "moss"}
GEMM_EPI = "situ"

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as the base
# value a stream is built with and the value of its probe build.
from flex_plan import (  # noqa: E402  (the base values most families share; their probes: flex_plan.head_slots)
    GW_BASE,                                 # dit_ew qk: grid_w
    NI_BASE,                                 # dit_ew qk: n_img (the image's tokens)
    CP_BASE,                                 # dit_ew qk: n_txt (the prompt's tokens L)
    GL_BASE,                                 # dit_fa (DF_GAP): gap_lo, L
)
QK_HEADS = {"gw": "grid_w", "ni": "image", "cp": "text"}
ATTN_HEADS = {"vl": "text_rows+image", "gl": "text"}

# What the engine sets a head to, by the name an op's "heads" gives (the schedule repeats it).
HEAD_VALUES = {
    "text": "L, the prompt's tokens (the text encoder's rows, <= 512)",
    "image": "T, the image's tokens",
    "text_rows+image": "512 + T",
    "grid_w": "the image's width in tokens (px / 16)",
}

# ---------------------------------------------------------------------------- modulation

MOD_RUNS = ["ln0"] + [f"{k}{j}" for j in range(N_LAYERS) for k in "af"]
RUN_INDEX = {name: i for i, name in enumerate(MOD_RUNS)}
MOD_SLOT = 6 * EL * 2                        # bytes
MOD_STEP = len(MOD_RUNS) * MOD_SLOT          # bytes per step
DT_SLOT = kp.DT_SLOT * EL * 2                # bytes: slack, dt (fp32 at its start), slack, pad
MOD_CHUNKS = ("shift_a", "scale_a", "gate_a", "shift_f", "scale_f", "gate_f")


bucket_key = fx.bucket_key
euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens
bf = fx.bf                                   # float32 of bf16(x), round to nearest even
linspace32 = fx.linspace32                   # torch.linspace in float32


def moss_sigmas(steps: int = STEPS) -> np.ndarray:
    """MOSSImageScheduler's sigmas, terminal 0 appended (float32): the shifted grid of `steps` values,
    each snapped to the nearest of the training grid's 1000 (ties to the lower), repeats dropped."""
    def grid(count, shift):
        lower = np.float32(shift / (TRAIN_STEPS + shift - 1))
        return fx.shift_sigmas(linspace32(1.0, float(lower), count), shift)
    sig = grid(steps, SHIFT)
    train = grid(TRAIN_STEPS, 1.0)[::-1].copy()
    upper = np.minimum(np.searchsorted(train, sig, side="left"), TRAIN_STEPS - 1)
    lower = np.maximum(upper - 1, 0)
    near = np.where(np.abs(sig - train[lower]) <= np.abs(train[upper] - sig), lower, upper)
    s = train[near]
    s = s[np.concatenate([[True], s[1:] != s[:-1]])]
    return np.append(s, np.float32(0)).astype(np.float32)


def timesteps(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """The transformer's timestep: float32(sigma * 1000)."""
    steps = len(sig) - 1 if steps is None else steps
    return (np.asarray(sig[:steps], np.float32) * np.float32(TRAIN_STEPS)).astype(np.float32)


def time_embedding(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """time [steps, 3072] as the bf16 model has it: Linear -> SiLU -> Linear of bf16(cos | sin of t
    10000^(-i / 128)), each output rounded to bf16 (float32 values)."""
    t = timesteps(sig, steps).astype(np.float64)
    half = T_DIM // 2
    freq = 10000.0 ** (-np.arange(half, dtype=np.float64) / half)
    ph = t[:, None] * freq[None, :]
    emb = bf(np.concatenate([np.cos(ph), np.sin(ph)], 1).astype(np.float32))
    h = bf(emb @ get("time_embedding.0.weight").T + get("time_embedding.0.bias"))
    h = bf(h / (1 + np.exp(-h)))
    return bf(h @ get("time_embedding.2.weight").T + get("time_embedding.2.bias"))


def mod_vectors(get, sig: np.ndarray, steps: int | None = None) -> dict:
    """{chunk: float32 [steps, 3072]} (MOD_CHUNKS, and "head_shift" / "head_scale"), bf16 values."""
    time = time_embedding(get, sig, steps)
    mod = bf(time @ get("shared_block_modulation.weight").T + get("shared_block_modulation.bias"))
    head = bf(time @ get("video_head_modulation.weight").T + get("video_head_modulation.bias"))
    out = {c: mod[:, i * H:(i + 1) * H] for i, c in enumerate(MOD_CHUNKS)}
    out["head_shift"], out["head_scale"] = head[:, :H], head[:, H:]
    return out


def moss_mod_params(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MOD for the steps of `sig` (moss_sigmas): bf16 [steps * MOD_STEP / 2]."""
    steps = len(sig) - 1 if steps is None else steps
    v = mod_vectors(get, sig, steps)

    def m(weight, scale):                    # the norm's weight times bf16(1 + scale)
        return bf(bf(get(weight))[None, :] * bf(1 + scale))
    out = np.zeros((steps, len(MOD_RUNS), 6, EL), bfloat16)

    def put(run, *vecs):
        for k, vec in enumerate(vecs):
            out[:, RUN_INDEX[run], 1 + k] = vec.astype(bfloat16)
    put("ln0", v["shift_a"], m("layers.0.norm1.weight", v["scale_a"]))
    for j in range(N_LAYERS):
        put(f"a{j}", v["gate_a"], v["shift_f"], m(f"layers.{j}.norm2.weight", v["scale_f"]))
        if j + 1 < N_LAYERS:
            put(f"f{j}", v["gate_f"], v["shift_a"], m(f"layers.{j + 1}.norm1.weight", v["scale_a"]))
        else:
            put(f"f{j}", v["gate_f"], v["head_shift"], m("final_norm_video.weight", v["head_scale"]))
    return out.reshape(-1)


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_{s+1} - sigma_s as fp32 at its slot's second vector."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2)


# transformer_host.bin: what moss_mod_params reads (the engine builds MOD for any step count), bf16 as the checkpoint.
def host_weight_names() -> list[str]:
    names = [f"time_embedding.{i}.{p}" for i in (0, 2) for p in ("weight", "bias")]
    names += [f"{m}.{p}" for m in ("shared_block_modulation", "video_head_modulation") for p in ("weight", "bias")]
    names += [f"layers.{j}.norm{n}.weight" for j in range(N_LAYERS) for n in (1, 2)]
    return names + ["final_norm_video.weight"]


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def _x_emb(g) -> np.ndarray:
    """video_embedder over a LAT row: the 128 values, the bias at the ones column."""
    out = _grid(g("video_embedder.weight").T, 512, H)
    out[LAT_ONE] = g("video_embedder.bias")
    return out


def lora_merged(get, lora_get, scale: float = 1.0):
    """get with the turbo LoRA merged into the blocks' proj weights in float32: W + s up @ down,
    s = alpha / rank (apply_lora.py's unmerged fp32 LoRA, merged). lora_get reads the LoRA file."""
    def merged(name):
        w = get(name)
        parts = name.split(".")
        if len(parts) == 5 and parts[0] == "layers" and parts[2] == "proj" and parts[3] in LORA_TARGETS:
            key = f"diffusion_model.layers.{parts[1]}.proj.{parts[3]}"
            down, up = lora_get(key + ".lora_down.weight"), lora_get(key + ".lora_up.weight")
            alpha = float(np.asarray(lora_get(key + ".alpha")).reshape(-1)[0])
            w = w.astype(np.float32) + np.float32(scale * alpha / down.shape[0]) * (up.astype(np.float32) @ down.astype(np.float32))
        return w
    return merged


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer (with the LoRA
    merged: lora_merged)."""
    sw = kp._pack().interleave_swiglu
    specs = {
        "x_emb": (512, H, _x_emb),
        "final": (H, V_LD, lambda g: _grid(g("final_linear_video.weight").T, H, V_LD)),
    }
    for j in range(N_LAYERS):
        p = f"layers.{j}.proj."

        def ffin(g, p=p):
            w = g(p + "ffn_up_gate.weight")     # [hidden 8192 | gate 8192] rows (chunk(2): hidden first)
            return sw(np.concatenate([w[MLP:], w[:MLP]]).T)
        specs |= {
            f"l{j}.qkv": (H, QKV_LD, lambda g, p=p: np.concatenate([g(p + f"{c}.weight") for c in "qkv"]).T),
            f"l{j}.o": (H, H, lambda g, p=p: g(p + "o.weight").T),
            f"l{j}.ffin": (H, FF_N, ffin),
            f"l{j}.ffout": (MLP, H, lambda g, p=p: g(p + "ffn_down.weight").T),
        }
    return specs


# ---------------------------------------------------------------------------- parameters

def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs: every block's qk block, a zero dt (the text rows' copy)."""
    return [(f"qk_l{j}", 5) for j in range(N_LAYERS)] + [("zero", 3)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def ew_params():
    """dit_ew's parameter builders at EL 3072 (make_test.py reads EW_EL when it is loaded)."""
    return fx.ew_params(EL)


def fill_params(get_dit) -> np.ndarray:
    """PARAMS contents (bf16): every block's q / k norm weights with MOSS-Image's RoPE table, a zero dt."""
    ewp = ew_params()
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for j in range(N_LAYERS):
        put(f"qk_l{j}", ewp.moss_qk_params(get_dit(f"layers.{j}.q_norm.weight"), get_dit(f"layers.{j}.k_norm.weight")))
    put("zero", np.zeros(EL, bfloat16))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024, refs: int = 0) -> fx.ZPlan:
    """A token bucket: `steps` steps over `tokens` image rows (a multiple of 512), no VAE. An op that
    takes runtime parameters has "heads": {slot: HEAD_VALUES name}. The text phase is the host's (TXT).
    refs > 0: an edit's configuration (EDIT_NOTES, edit_plan) with `refs` reference rows."""
    if refs:
        return _edit_plan(steps, tokens, refs)
    N, M = tokens, tokens + L_TXT
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "TXT": L_TXT * H, "X": M * H, "Zn": M * H, "QKV": M * QKV_LD, "O": M * H, "AO": M * H, "FF": M * FF_N,
        "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    B["DT"], B["MOD"] = steps * DT_SLOT, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, run, vecs=3):
        return ("buf", "MOD", s * MOD_STEP + RUN_INDEX[run] * MOD_SLOT, (vecs + 2) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    X, Zn, QKV, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKV", "O", "AO", "FF"))
    xi, zi, aoi = rows("X", H, L_TXT, N), rows("Zn", H, L_TXT, N), rows("AO", H, L_TXT, N)
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", xi, "video_embedder")
        ew("m512_copy", whole("TXT"), whole("TXT"), par("zero"), rows("X", H, 0, L_TXT), None, "text rows -> X")
        ew(f"m{M}_ln", X, None, mod(s, "ln0", 2), Zn, None, "l0 norm1")
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            gemm(f"m{M}_qkv", Zn, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            ew(f"m{M}_qk", QKV, QKV, par(f"qk_l{j}"), QKV, QKV, f"l{j} q / k norm + rope", QK_HEADS)
            op("fa", f"m{M}_attn", [QKV] * 3 + [O], f"l{j} attention", ATTN_HEADS)
            gemm(f"m{M}_o", O, f"l{j}.o", AO)
            ew(f"m{M}_res", X, AO, mod(s, f"a{j}"), Zn, X, f"l{j} residual (gate_a) + norm2")
            gemm(f"m{M}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{M}_ffout", FF, f"l{j}.ffout", AO)
            if not last:
                ew(f"m{M}_res", X, AO, mod(s, f"f{j}"), Zn, X, f"l{j} residual (gate_f) + l{j + 1} norm1")
            else:                                # the text rows' last residual is not read
                ew(f"m{N}_res", xi, aoi, mod(s, f"f{j}"), zi, xi, f"l{j} residual (gate_f), image rows + final norm")
        gemm(f"m{N}_final", zi, "final", rows("V", V_LD, 0, N), "final_linear_video")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format; an op with
    runtime parameters has a fifth element, its heads)."""
    buffers = dict(pl.buffers)
    N = pl.tokens
    Tp = EULER_ROWS * euler_elems(N)

    ops = fx.schedule_ops(pl)
    sch = {
        "model": "moss", "tokens": N, "steps": pl.steps, "text_tokens": L_TXT,
        # a LAT row and how much of it is the latent: the rest is the ones column and zeros
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        # MOD and DT of the plan's step count: the bundle's files (the engine writes both again for
        # another count, from transformer_host.bin); every other buffer starts zeroed
        "init": fx.step_init(pl),
        # [buffer, first element, element stride, count]: bf16 1.0, written when the buffers are made
        # (LAT's again whenever the host rewrites the latents)
        "ones": [["LAT", LAT_ONE, LAT_LD, Tp]],
        "inputs": {
            # TXT rows 0..L-1: the CPU text path's context (moss_text.hpp), rows L..511 zero
            "context": "TXT", "context_rows": L_TXT, "context_dim": H, "latents": "LAT",
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        "head_values": HEAD_VALUES,
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }
    return sch | (edit_entries(pl, sch) if isinstance(pl, EditPlan) else {})


# ---------------------------------------------------------------------------- edits

EDIT_NOTES = """An edit's configuration e<K> (edit_plan, edit_rows): N = min(K, EDIT_IMAGE_ROWS) image rows and R = K
reference rows. The released model does not edit: an edit LoRA does (chinoll's Moss-Image-Edit, trained on the SFT,
its ComfyUI node's native_edit.py and stable-diffusion.cpp's moss_image.hpp are the reference). A reference is
VAE-encoded (FLUX.2's VAE, packed and normalised like the latents: vae_encoder.hpp) and embedded by the SAME
video_embedder, and its rows run through the same 42 blocks with no weights of their own, but:
    - at timestep 0: their modulation is the shared modulation of time_embedding(t = 0) (MODR, one slot of runs
      in MOD's format, the same for every step; ref_mod_params), the final norm never reads them;
    - their attention is isolated: text and image queries see every key (text, references, image), a
      reference's queries only the references' keys (all references);
    - RoPE: reference i (from 0) token (h, w) of its H x W grid at (1 + i, 0, h - (H - 1) / 2, w - (W - 1) / 2);
      the text and image keep their text-to-image positions (chinoll's "text_start" anchor).
References are taken at the output's size (each has T tokens and the image's grid), so a reference's
centred h and w shift exactly as the image's do (ew.cc moss_rope_token's half steps).

Rows [text 512 | references R | image N], M = 512 + R + N. The references' rT tokens sit at the END of their
part (rows 512 + R - rT .. 512 + R), so the body attention's keys are [0, L) and [512 + R - rT, 512 + R + T):
ONE masked range [L, 512 + R - rT) (dit_fa's gap, gl and gh heads) and the valid length. Per block:
    q|k|v     all M rows (m<M>_qkv)
    qk        per part: text (m512_qkt: tok0 0), references (m<R>_qkr: tok0 MOSS_REF, n_txt R - rT, the
              part's padding rows, n_img T: reference k / T), image (m<N>_qki: tok0 512)
    attention e<M>_attn over all rows (the reference rows' outputs are wrong: they saw every key), then
              e<R>_rattn over the reference rows alone (keys [R - rT, R): gap [0, R - rT)), which overwrites
              them
    o, ffn    all M rows
    norms and residuals per part: text and image with MOD, the references with MODR; the last block's text
              and reference residuals are not read
The references' rows are video_embedder(LATR) again every step (m<R>_x_emb; LATR is LAT's row format with its
ones column: rT rows at the END of its R rows). The text-to-image streams and schedules are untouched: an edit
adds streams (e<M>_attn, e<R>_rattn, m512_ln / m512_res, m<R>_ln, m<N>_ln, the three qk streams and, where no
bucket has them, the GEMMs of M rows and the reference rows' x_emb / res) and its buffers (LATR, MODR)."""

EDIT_IMAGE_ROWS = 4096                       # an edit's image rows at most: the largest image (1 MP)
# the edit configurations e<K> (export_flex_kernels --edits): one reference up to 1 MP, two up to 1 MP, four up to
# 2048 tokens
DEFAULT_EDITS = tuple(range(1024, 8192 + 1, 512))
MAX_REFS = 4                                 # chinoll's LoRA: up to four references
MOSS_REF = 16384                             # ew.cc: a qk row from it is a reference row
GH_BASE, GH_PROBE = fx.GH_BASE, fx.GH_PROBE  # dit_fa (DF_GAP): gap_hi
REF_QK_HEADS = {"cp": "ref_lead", "gw": "grid_w", "ni": "image"}
EDIT_ATTN_HEADS = {"vl": "edit_rows+image", "gl": "text", "gh": "edit_gap"}
REF_ATTN_HEADS = {"vl": "ref_rows", "gh": "ref_lead"}
EDIT_HEAD_VALUES = {
    "ref_rows": "R, the reference part's rows",
    "ref_lead": "R - rT: the reference part's padding rows (masked; their qk rows are the identity)",
    "edit_gap": "512 + R - rT: the body attention's masked keys end (from the prompt's L)",
    "edit_rows+image": "512 + R + T: the body attention's valid length",
}


def edit_rows(K: int) -> tuple[int, int]:
    """(N, R) of the edit configuration e<K>: R = K reference rows, N = K image rows up to EDIT_IMAGE_ROWS."""
    return min(K, EDIT_IMAGE_ROWS), K


class EditPlan(fx.ZPlan):
    """An edit's plan: its key is e<R> (the references' rows; the image's N = R up to EDIT_IMAGE_ROWS)."""

    def __init__(self, *args, refs: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.refs = refs

    @property
    def key(self) -> str:
        return f"e{self.refs}"


def edit_plan(K: int, steps: int | None = None) -> "EditPlan":
    """The plan of the edit configuration e<K> (edit_rows)."""
    N, R = edit_rows(K)
    return plan(STEPS if steps is None else steps, N, refs=R)


def ref_mod_params(get) -> np.ndarray:
    """MODR: the references' runs, MOD's slot format for one step at timestep 0 (bf16 [MOD_STEP / 2])."""
    return moss_mod_params(get, np.zeros(2, np.float32), 1)


def _edit_plan(steps: int, tokens: int, refs: int) -> EditPlan:
    assert tokens > 0 and tokens % 512 == 0 and refs > 0 and refs % 512 == 0, (tokens, refs)
    N, R = tokens, refs
    M = L_TXT + R + N
    I0 = L_TXT + R                               # the image's first row
    Tp = EULER_ROWS * euler_elems(N)
    pl = EditPlan(0, steps, tokens=N, refs=R)
    for n, nb in {
        "TXT": L_TXT * H, "X": M * H, "Zn": M * H, "QKV": M * QKV_LD, "O": M * H, "AO": M * H, "FF": M * FF_N,
        "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL, "LATR": R * LAT_LD + 512,
    }.items():
        pl.buffers[n] = nb * 2
    B = pl.buffers
    B["DT"], B["MOD"], B["MODR"] = steps * DT_SLOT, steps * MOD_STEP, MOD_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, rows, par, op, gemm, ew = rec.whole, rec.rows, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, run, vecs=3):
        return ("buf", "MOD", s * MOD_STEP + RUN_INDEX[run] * MOD_SLOT, (vecs + 2) * EL * 2)

    def modr(s, run, vecs=3):                    # the same slot every step (timestep 0)
        return ("buf", "MODR", RUN_INDEX[run] * MOD_SLOT, (vecs + 2) * EL * 2)

    def dt(s):
        return ("buf", "DT", s * DT_SLOT, 3 * EL * 2)

    QKV, O, AO, FF = (whole(n) for n in ("QKV", "O", "AO", "FF"))
    Zn = whole("Zn")
    # the parts: (what, first row, rows, modulation, qk stream, its tok0's heads)
    parts = [("text", 0, L_TXT, mod, "m512_qkt", QK_HEADS),
             ("references", L_TXT, R, modr, f"m{R}_qkr", REF_QK_HEADS),
             ("image", I0, N, mod, f"m{N}_qki", QK_HEADS)]

    def norm_or_res(s, run, first, vecs=3):
        for what, r0, n, m, *_ in parts:
            x, z = rows("X", H, r0, n), rows("Zn", H, r0, n)
            if first:
                ew(f"m{n}_ln", x, None, m(s, run, vecs), z, None, f"l0 norm1, {what}")
            else:
                ew(f"m{n}_res", x, rows("AO", H, r0, n), m(s, run), z, x, f"{run} residual + norm, {what}")

    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", whole("LAT"), "x_emb", rows("X", H, I0, N), "video_embedder")
        gemm(f"m{R}_x_emb", whole("LATR"), "x_emb", rows("X", H, L_TXT, R), "video_embedder, references")
        ew("m512_copy", whole("TXT"), whole("TXT"), par("zero"), rows("X", H, 0, L_TXT), None, "text rows -> X")
        norm_or_res(s, "ln0", True, 2)
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            gemm(f"m{M}_qkv", Zn, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            for what, r0, n, _, stream, heads in parts:
                v = rows("QKV", QKV_LD, r0, n)
                ew(stream, v, v, par(f"qk_l{j}"), v, v, f"l{j} q / k norm + rope, {what}", heads)
            op("fa", f"e{M}_attn", [QKV] * 3 + [O], f"l{j} attention", EDIT_ATTN_HEADS)
            qr = rows("QKV", QKV_LD, L_TXT, R)
            op("fa", f"e{R}_rattn", [qr] * 3 + [rows("O", H, L_TXT, R)], f"l{j} attention, references",
               REF_ATTN_HEADS)
            gemm(f"m{M}_o", O, f"l{j}.o", AO)
            norm_or_res(s, f"a{j}", False)
            gemm(f"m{M}_ffin", Zn, f"l{j}.ffin", FF)
            gemm(f"m{M}_ffout", FF, f"l{j}.ffout", AO)
            if not last:
                norm_or_res(s, f"f{j}", False)
            else:                                # the text and reference rows' last residual is not read
                xi = rows("X", H, I0, N)
                ew(f"m{N}_res", xi, rows("AO", H, I0, N), mod(s, f"f{j}"), rows("Zn", H, I0, N), xi,
                   f"l{j} residual (gate_f), image rows + final norm")
        gemm(f"m{N}_final", rows("Zn", H, I0, N), "final", rows("V", V_LD, 0, N), "final_linear_video")
        ew(f"m{N}_euler", whole("LAT"), whole("V"), dt(s), whole("LAT"), None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def edit_entries(pl: "EditPlan", base: dict) -> dict:
    """What an edit's schedule adds to the bucket schedule `base` (EDIT_NOTES): the references' latents and their ones
    column, MODR, the head values its ops name (each merged into base's entry, after its keys)."""
    return {
        "refs": pl.refs,
        "ones": base["ones"] + [["LATR", LAT_ONE, LAT_LD, pl.refs]],
        "inputs": base["inputs"] | {
            # the references' latents: rT rows at the END of LATR's R rows (LAT's row format)
            "reference_latents": "LATR", "reference_rows": pl.refs, "max_refs": MAX_REFS,
            # MODR: one slot of MOD's runs at this timestep, read by every step (ref_mod_params)
            "mod_ref": "MODR", "mod_ref_timestep": 0,
        },
        "head_values": base["head_values"] | EDIT_HEAD_VALUES,
    }


# The VAE: FLUX.2's (MOSS-Image's encoder and BatchNorm are FLUX.2's, bit for bit): FLUX.3's
# configuration, its packing and its schedule.
def plan_vae(R: int = 512) -> fx.ZPlan:
    import flux3_pipeline as fp
    return fp.plan_vae(R)


def vae_schedule(pl: fx.ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    import flux3_pipeline as fp
    return fp.vae_schedule(pl, table, index, weight_bytes, block_bytes) | {"model": "moss"}


# ---------------------------------------------------------------------------- streams

GAP0 = fx.GAP0                               # a DF_GAP set's stream without a key gap


def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for N in buckets:
        R = N + L_TXT
        out[f"m{R}_qkv"] = dict(M=R, K=H, N=QKV_LD, role=f"block q|k|v, {R} rows")
        out[f"m{R}_o"] = dict(M=R, K=H, N=H, role=f"block o, {R} rows")
        out[f"m{R}_ffin"] = dict(M=R, K=H, N=FF_N, layout={"epi": {"first_cb": 0}},
                                 role=f"block ffn gate|hidden (situ), {R} rows")
        out[f"m{R}_ffout"] = dict(M=R, K=MLP, N=H, layout={"a_gather": True}, role=f"block ffn_down, {R} rows")
        out[f"m{N}_x_emb"] = dict(M=N, K=512, N=H, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                  role="video_embedder (K 128 -> 512, bias row 128)")
        out[f"m{N}_final"] = dict(M=N, K=H, N=V_LD, role="final_linear_video (N 128 -> 1024)")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """Every stream of the set carries its key gap (GAP0: none): the set is a DF_GAP build."""
    out = {}
    for N in buckets:
        out[f"m{N + L_TXT}_attn"] = dict(L=N + L_TXT, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                         layout=dict(qkv_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                                         gap_lo=GL_BASE, gap_hi=L_TXT,
                                         role="joint attention (keys < 512 + T, not [L, 512))")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    """dit_ew specs at EL = 3072, EW_ROPE=moss (EW_ENV)."""
    el = EL

    def view(T, ld=H, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def ln(T):
        return {"op": "ln_mod", "norm": "rms_shift", "a": view(T), "y": view(T), "p_off": el, "n_par": 2,
                "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * H, "B": el, "P": 4 * el, "Y": T * H, "Z": el}}

    def res(T):
        return {"op": "res_ln_mod", "norm": "rms_shift", "a": view(T), "b": view(T), "y": view(T), "z": view(T),
                "p_off": el, "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2},
                "sizes": {"X": T * H, "B": T * H, "P": 5 * el, "Y": T * H, "Z": T * H}}

    out = {"m512_copy": {"op": "euler", "a": view(L_TXT), "b": view(L_TXT), "y": view(L_TXT), "p_off": el,
                         "n_par": 1, "sizes": {"X": L_TXT * H, "B": L_TXT * H, "P": 3 * el, "Y": L_TXT * H, "Z": el}}}
    for N in buckets:
        M = N + L_TXT
        out[f"m{M}_ln"], out[f"m{M}_res"], out[f"m{N}_res"] = ln(M), res(M), res(N)
        # q heads in A at column 0, k heads in B at column 3072, in place
        out[f"m{M}_qk"] = {"op": "qk", "rope": "moss", "a": view(M, QKV_LD), "b": view(M, QKV_LD, H),
                           "y": view(M, QKV_LD), "z": view(M, QKV_LD, H), "p_off": el, "n_par": 3, "tok0": 0,
                           "n_txt": CP_BASE, "grid_w": GW_BASE, "n_img": NI_BASE, "heads": HEADS,
                           "b_q_heads": 0, "b_k_heads": HEADS,
                           "sizes": {k: M * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    return out


def bucket_streams(buckets: list[int], edits=()) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets (export_flex_kernels.bucket_streams' role) and of the edit
    configurations `edits` (edit_rows: image rows N, each a bucket, and reference rows R; EDIT_NOTES): the bucket
    streams as they are, then what the edits add."""
    gemm, fa, ew = gemm_streams(buckets), fa_streams(buckets), ew_streams(buckets)
    missing = [K for K in edits if edit_rows(K)[0] not in buckets]
    assert not missing, f"an edit configuration's image rows must be a bucket: {missing}"
    for K in edits:
        N, R = edit_rows(K)
        M = L_TXT + R + N
        # the GEMMs of M rows and the reference rows' x_emb: a bucket's where one has them
        for n, s in gemm_streams([M - L_TXT, R]).items():
            if n.startswith(f"m{M}_") or n == f"m{R}_x_emb":
                gemm.setdefault(n, s)
        fa[f"e{M}_attn"] = dict(L=M, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                layout=dict(qkv_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                                gap_lo=GL_BASE, gap_hi=GH_BASE,
                                role="edit body attention (keys < 512 + R + T, not [L, 512 + R - rT))")
        fa[f"e{R}_rattn"] = dict(L=R, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                 layout=dict(qkv_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                                 gap_lo=0, gap_hi=GH_BASE, role="reference attention (keys [R - rT, R))")
        for n, s in _edit_ew_streams(N, R).items():
            ew.setdefault(n, s)
    return {"gemm": gemm, "fa": fa, "ew": ew}


def _edit_ew_streams(N: int, R: int) -> dict[str, dict]:
    """The row streams of an edit's parts (EDIT_NOTES): norms and residuals of 512, R and N rows, the three qk."""
    el = EL

    def view(T, ld=H, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def ln(T):
        return {"op": "ln_mod", "norm": "rms_shift", "a": view(T), "y": view(T), "p_off": el, "n_par": 2,
                "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * H, "B": el, "P": 4 * el, "Y": T * H, "Z": el}}

    def res(T):
        return {"op": "res_ln_mod", "norm": "rms_shift", "a": view(T), "b": view(T), "y": view(T), "z": view(T),
                "p_off": el, "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2},
                "sizes": {"X": T * H, "B": T * H, "P": 5 * el, "Y": T * H, "Z": T * H}}

    def qk(T, tok0):
        return {"op": "qk", "rope": "moss", "a": view(T, QKV_LD), "b": view(T, QKV_LD, H),
                "y": view(T, QKV_LD), "z": view(T, QKV_LD, H), "p_off": el, "n_par": 3, "tok0": tok0,
                "n_txt": CP_BASE, "grid_w": GW_BASE, "n_img": NI_BASE, "heads": HEADS,
                "b_q_heads": 0, "b_k_heads": HEADS,
                "sizes": {k: T * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}

    out = {}
    for T in (L_TXT, R, N):
        out[f"m{T}_ln"], out[f"m{T}_res"] = ln(T), res(T)
    out["m512_qkt"] = qk(L_TXT, 0)
    out[f"m{R}_qkr"] = qk(R, MOSS_REF)
    out[f"m{N}_qki"] = qk(N, L_TXT)
    return out


def vae_streams(R: int = 512) -> dict[str, dict]:
    """{set: {stream: spec}} of the VAE configuration: FLUX.3's (FLUX.2's VAE), its attention with GAP0."""
    import flux3_pipeline as fp
    return fp.vae_streams(R)


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the attention's valid length and key gap
    (gl), the qk streams' grid width, image tokens and prompt tokens."""
    return fx.head_slots(sets, qk=("gw", "ni", "cp"))


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what an image in a bucket can need. vl: 512 + T; gl / cp: the prompt's
    tokens (1..512); ni: the image's tokens; gw: the grid width."""
    out = {"vl": {}, "gw": {}, "ni": {}, "cp": {}, "gl": {}}
    for N in buckets:
        lo = fx.first_token(N, buckets)
        out["vl"][N] = list(range(L_TXT + lo, L_TXT + N + 1))
        out["gw"][N] = fx.grid_values(grid_min, grid_max)
        out["ni"][N] = list(range(lo, N + 1))
        out["cp"][N] = out["gl"][N] = list(range(1, L_TXT + 1))
    return out


def edit_head_values(edits: list[int], grid_min: int = 16, grid_max: int = 256,
                     max_refs: int = MAX_REFS) -> dict[str, dict[str, list[int]]]:
    """{slot: {e<K>: [values]}}: what an edit in configuration e<K> (edit_rows: N, R) can need: images of T <= N
    tokens and r <= max_refs references of T tokens whose rT rows no smaller configuration holds (the engine runs an
    edit in the smallest one: rT in (R', R], R' the configuration's before, 0 for the first)."""
    out = {s: {} for s in ("vl", "gw", "ni", "cp", "gl", "gh")}
    edits = sorted(edits)
    for i, K in enumerate(edits):
        (N, R), k = edit_rows(K), f"e{K}"
        lo = edit_rows(edits[i - 1])[1] if i else 0
        pairs = [(r, T) for r in range(1, max_refs + 1) for T in range(lo // r + 1, min(N, R // r) + 1)]
        images = sorted({T for _, T in pairs})
        leads = sorted({R - r * T for r, T in pairs})
        out["vl"][k] = sorted({R} | {L_TXT + R + T for T in images})
        out["gw"][k] = fx.grid_values(grid_min, grid_max)
        out["ni"][k] = images
        out["cp"][k] = sorted(set(range(1, L_TXT + 1)) | set(leads))
        out["gl"][k] = list(range(1, L_TXT + 1))
        out["gh"][k] = sorted(set(leads) | {L_TXT + v for v in leads})
    return out


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")
        print(fx.streams_line(bucket_streams([N])))
    print(fx.vae_line(plan_vae(), vae_streams()))
    print("sigmas", moss_sigmas().tolist())

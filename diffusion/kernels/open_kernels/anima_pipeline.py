r"""anima_pipeline: Anima (circlestone-labs/Anima, a 2B finetune of NVIDIA Cosmos-Predict2;
ComfyUI's comfy/ldm/cosmos/predict2.py is the reference) text-to-image on the NPU -- the
schedule of a token bucket, the VAE's own configuration, the weight packing, the parameter
buffers and the stream specs, on the kernel sets klein_pipeline.py and zimage_pipeline.py run
on (dit_gemm, dit_fa, dit_ew; dit_conv / vae_ew for the VAE). Read zimage_pipeline first: this
is built the same way.

The transformer: hidden 2048 = 16 heads of 128, 28 blocks, no biases, no learned positions.
A block is three sublayers f (self attention, cross attention over the text context, MLP):
    n = LayerNorm(x) * (1 + scale) + shift;   x = x + gate * f(n)
with shift, scale, gate = L2(L1(SiLU(emb))) + adaln_lora, a function of the timestep only.
Self attention: per-head RMSNorm of q and k, then a 3-axis RoPE (t, h, w = 22, 21, 21 pairs;
t is 0). Cross attention: q from n, k and v from the context [512, 1024], per-head RMSNorm of
q and k, no RoPE, no mask (the context's zero rows take part, as in the reference). MLP:
2048 -> 8192, exact GELU, -> 2048.

Widths. dit_ew's row element is the hidden, 2048 (EW_EL=2048, EW_ROPE=anima), which is also a
dit_gemm K and N: no padding columns, no ones columns (the model has no bias).

Rows. A bucket of N image tokens (a multiple of 512) runs images of T <= N tokens of any
grid: rows [image T | padding]. The text is not in the sequence, so every stream of a bucket
is N rows. The self attention masks the keys from T on (its valid length, a head); the rows
past T are computed and never read. Row g < T is token (g / grid_w, g % grid_w).

Per image, in dispatch order:

    text      THE HOST writes the context to CTX [512, 1024] bf16 (Qwen3-0.6B and the LLM
              adapter run on the CPU; rows past the prompt's are ZEROS, they are keys too).
              Per block: one GEMM CTX -> KV[b] = [k | v] (4096 wide), then the per-head
              RMSNorm of k in place (dit_ew qk, no RoPE). The context does not depend on
              the timestep: once per image, 56 dispatches
    step s    x_emb: LAT -> X; LayerNorm with block 0's first shift / scale -> Zn; the 28
              blocks; the last residual op applies the final layer's LayerNorm; final -> V;
              euler LAT += dt_s V
    (the VAE is its own configuration, plan_vae: the engine decodes in 512 px tiles)

A block (Zn holds the modulated norm of X on entry):
    gemm qkv     Zn -> QKV [q | k | v]            ew qk       RMSNorm + RoPE of q, k in place
    fa attn      QKV -> O (valid length T)        gemm out    O -> AO
    ew res       X += gate_sa * AO;  Zn = LN(X) (1 + scale_ca) + shift_ca
    gemm xq      Zn -> QX                         ew qn       RMSNorm of q in place (no RoPE)
    fa xattn     QX, KV[b] (512 keys) -> O        gemm xout   O -> AO
    ew res       X += gate_ca * AO;  Zn = LN(X) (1 + scale_mlp) + shift_mlp
    gemm ffin    Zn -> FF (8192)                  ew gelu     FF in place
    gemm ffout   FF -> AO
    ew res       X += gate_mlp * AO; Zn = LN(X) (1 + scale') + shift'   (the next block's
                 self attention, or the final layer's)
The gate of a sublayer and the shift / scale of the NEXT one are one dit_ew res_ln_mod, so a
block is 14 dispatches and a step 28 * 14 + 4 = 396.

Modulation is the host's (MODA, anima_mod_params): no kernel op knows the timestep. dt is
sigma_{s+1} - sigma_s (the model's output is the velocity).

Channel orders. The model pairs RoPE dim i with dim i + 64 of a head; ew.cc turns the pairs
(2i, 2i + 1). So q_proj's and k_proj's output channels (and q_norm / k_norm) of the SELF
attention are packed permuted within each head: packed channel 2i is the model's i, 2i + 1
its i + 64. q and k get the same permutation, so q . k is the model's. A LAT row is a
token's 64 values in the model's OUTPUT order, (2 dy + dx) * 16 + c = channel c of latent
pixel (2 y + dy, 2 x + dx) -- Z-Image's LAT layout, so the Euler step and the VAE's input
stage are the same -- and it is x_embedder, whose input order is c * 4 + 2 dy + dx, that is
packed with its rows permuted. Its 4 mask inputs are zero for text-to-image and are dropped.

Host inputs per image: CTX, LAT rows [64 latent values | zeros] (128 apart; noise, then
the model's values: the VAE configuration applies the latent format's std and mean), the
heads (the image's tokens T and grid width). Per step count: MODA and DT. Once: PARAMS.

The VAE is Qwen-Image's (Wan 2.1's layout) for one frame: every causal 3x3x3 conv is its
last temporal slice as a 2D conv, the channel counts 96 / 192 / 384 are zero-padded to 128 /
256 / 512 (dit_conv's and vae_ew's units; the padding channels stay zero through every op),
its per-pixel RMS norm is vae_ew's rms_apply ("norm": "rms" sets), and the mid attention is
vae_decoder's rank-128 factoring (wan_attention_weights).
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

FAMILY = "Anima-Turbo-NPU2"
# The buckets the shipped kernel set and model directories are built for: export_flex_kernels' and the bundle
# exporter's default (the layout hash depends on the list, so a kernel set and a bundle must use the same one).
DEFAULT_BUCKETS = (1024, 1536, 2048, 2560, 3072, 3584, 4096)
PREFIX = "model.diffusion_model."            # the checkpoint's key prefix (ComfyUI's single file)


def checkpoint_prefix(names) -> str:
    """The key prefix of a transformer file: the Turbo / aesthetic files' PREFIX; anima-base's file has the same
    tensors under the training prefix net."""
    return "net." if any(n.startswith("net.") for n in names) else PREFIX

# ---------------------------------------------------------------------------- shape

H = 2048                                     # transformer hidden = dit_ew's row element
EL = H
HEADS, HD = 16, 128
N_BLOCKS = 28
MLP = 8192
QKV_LD = 3 * H                               # [q | k | v]
L_CTX, CTX_DIM = 512, 1024                   # the text context: rows, width
KV_LD = 2 * H                                # a block's context [k | v]
KV_BYTES = L_CTX * KV_LD * 2                 # one block's slice of KV
LAT_CH = 64                                  # a token's values: 2 x 2 x 16 channels
LAT_LD = 128                                 # LAT row stride (dit_ew's euler steps 128 per token)
V_LD = 1024                                  # final layer's N: 64 real columns
EULER_ROWS = EL // 128                       # tokens per euler element
STEPS = 8                                    # Turbo: 8 forwards, CFG 1
SHIFT = 3.0                                  # comfy/supported_models.py Anima sampling_settings
ADALN_DIM = 256
SUBLAYERS = ("self_attn", "cross_attn", "mlp")

# Wan 2.1's latent format (comfy/latent_formats.py Wan21): the VAE decodes z * std + mean.
LATENTS_MEAN = (-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921)
LATENTS_STD = (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
               3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160)

# MODA, per step: 1 + 3 * 28 slots of 5 vectors [slack, gate, shift, scale, slack] (a vector
# is 2048 bf16 = one 4 KiB page, so a slot is 5 pages).
#   slot 0                 gate unused (zeros); shift, scale of block 0's self attention
#   slot 1 + 3 b + i       gate of block b's sublayer i (self, cross, mlp); shift, scale of the
#                          NEXT sublayer: (b, i + 1), then (b + 1, 0), then the final layer's
# scale is the model's (dit_ew adds the 1).
MOD_SLOT = 5 * EL * 2                        # bytes
MOD_SLOTS = 1 + 3 * N_BLOCKS
MODA_STEP = MOD_SLOTS * MOD_SLOT             # bytes per step
DT_SLOT = 3 * EL * 2                         # bytes: slack, dt (fp32 at its start), slack

from flex_plan import GW_BASE, NI_BASE  # noqa: E402  (the qk streams' base values; head_slots)
QK_HEADS = {"gw": "grid_w", "ni": "image"}

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported).
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "anima"}

# packed channel -> the model's channel within a head (split-half pairs to interleaved)
PAIR_PERM = np.stack([np.arange(64), np.arange(64) + 64], axis=1).reshape(128)
HEAD_PERM = (np.arange(HEADS)[:, None] * HD + PAIR_PERM[None, :]).reshape(H)
# LAT column (2 dy + dx) * 16 + c -> x_embedder's input column c * 4 + 2 dy + dx
LAT_PERM = np.array([c * 4 + p for p in range(4) for c in range(16)])


euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens
bucket_key = fx.bucket_key


# ---------------------------------------------------------------------------- host setup

def anima_sigmas(steps: int = STEPS) -> np.ndarray:
    """ComfyUI's "simple" scheduler over ModelSamplingDiscreteFlow (shift 3, multiplier 1),
    terminal 0 appended (float32, steps + 1 values): entry 1000 - int(k * 1000 / steps) of
    the 1000-entry table sigma(t) = 3 t / (1 + 2 t), t = i / 1000."""
    t = np.array([(1000 - int(k * (1000 / steps))) for k in range(steps)], np.float32) / np.float32(1000)
    return np.append(fx.shift_sigmas(t, SHIFT), np.float32(0)).astype(np.float32)


silu = fx.silu


def t_embedding(get, sig: np.ndarray, steps: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(emb [steps, 2048], adaln_lora [steps, 6144]) float32. The model's timestep is sigma
    itself (multiplier 1): Timesteps' cos | sin of 1024 frequencies, adaln_lora =
    linear_2(SiLU(linear_1(feat))), emb = RMSNorm(feat) * t_embedding_norm.weight."""
    steps = len(sig) - 1 if steps is None else steps
    feat = fx.timestep_features(np.asarray(sig[:steps], np.float32), H)
    lora = silu(feat @ get("t_embedder.1.linear_1.weight").T) @ get("t_embedder.1.linear_2.weight").T
    rms = np.sqrt((feat.astype(np.float64) ** 2).mean(1, keepdims=True) + 1e-6)
    emb = feat / rms * get("t_embedding_norm.weight")
    return emb.astype(np.float32), lora.astype(np.float32)


def _mod(get, key: str, emb: np.ndarray) -> np.ndarray:
    """adaln_modulation of `key`: Linear(256 <- 2048), Linear(n <- 256) of SiLU(emb)."""
    return (silu(emb) @ get(key + ".1.weight").T) @ get(key + ".2.weight").T


def mod_vectors(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """float32 [steps, 3 * 28 + 1, 3, 2048]: (shift, scale, gate) of every sublayer in order,
    then the final layer's (shift, scale, zeros)."""
    emb, lora = t_embedding(get, sig, steps)
    out = np.zeros((emb.shape[0], 3 * N_BLOCKS + 1, 3, H), np.float32)
    for b in range(N_BLOCKS):
        for i, sub in enumerate(SUBLAYERS):
            m = _mod(get, f"blocks.{b}.adaln_modulation_{sub}", emb) + lora
            out[:, 3 * b + i] = m.reshape(-1, 3, H)
    m = _mod(get, "final_layer.adaln_modulation", emb) + lora[:, :2 * H]
    out[:, -1, :2] = m.reshape(-1, 2, H)
    return out


def anima_mod_params(get, sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """MODA for the steps of `sig` (anima_sigmas): bf16 [steps * MODA_STEP / 2]. get reads
    the transformer checkpoint without its prefix (float32)."""
    v = mod_vectors(get, sig, steps)                     # [steps, 85, (shift, scale, gate), H]
    out = np.zeros((v.shape[0], MOD_SLOTS, 5, EL), bfloat16)
    out[:, 0, 2], out[:, 0, 3] = v[:, 0, 0].astype(bfloat16), v[:, 0, 1].astype(bfloat16)
    for k in range(3 * N_BLOCKS):
        out[:, 1 + k, 1] = v[:, k, 2].astype(bfloat16)            # this sublayer's gate
        out[:, 1 + k, 2] = v[:, k + 1, 0].astype(bfloat16)        # the next one's shift
        out[:, 1 + k, 3] = v[:, k + 1, 1].astype(bfloat16)        # and scale
    return out.reshape(-1)


def dt_params(sig: np.ndarray, steps: int | None = None) -> np.ndarray:
    """DT: per step dt = sigma_{s+1} - sigma_s as fp32 at its slot's second vector."""
    steps = len(sig) - 1 if steps is None else steps
    return kp.dt_params(sig, steps, el=EL, slot=DT_SLOT // 2)


# The fp32 tensors the engine needs to build MODA for another step count, in file order
# (names without the checkpoint's prefix).
def host_weight_names() -> list[str]:
    names = ["t_embedder.1.linear_1.weight", "t_embedder.1.linear_2.weight", "t_embedding_norm.weight"]
    for b in range(N_BLOCKS):
        for sub in SUBLAYERS:
            names += [f"blocks.{b}.adaln_modulation_{sub}.{i}.weight" for i in (1, 2)]
    return names + [f"final_layer.adaln_modulation.{i}.weight" for i in (1, 2)]


# ---------------------------------------------------------------------------- weights

_grid = fx.grid                              # w [k, n] in a zero [K, N] (at row0, col0)


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N])}; get reads the transformer
    without its prefix. A GEMM's B is the Linear's weight transposed."""
    specs = {
        # LAT's 64 values in the model's output order: the input columns permuted, mask dropped
        "x_emb": (512, H, lambda g: _grid(g("x_embedder.proj.1.weight")[:, LAT_PERM].T, 512, H)),
        "final": (H, V_LD, lambda g: _grid(g("final_layer.linear.weight").T, H, V_LD)),
    }
    for b in range(N_BLOCKS):
        sa, ca, mlp = f"blocks.{b}.self_attn.", f"blocks.{b}.cross_attn.", f"blocks.{b}.mlp."
        specs |= {
            f"b{b}.xkv": (CTX_DIM, KV_LD, lambda g, p=ca: np.concatenate(
                [g(p + "k_proj.weight"), g(p + "v_proj.weight")]).T.copy()),
            f"b{b}.qkv": (H, QKV_LD, lambda g, p=sa: np.concatenate(
                [g(p + "q_proj.weight")[HEAD_PERM], g(p + "k_proj.weight")[HEAD_PERM],
                 g(p + "v_proj.weight")]).T.copy()),
            f"b{b}.out": (H, H, lambda g, p=sa: g(p + "output_proj.weight").T.copy()),
            f"b{b}.xq": (H, H, lambda g, p=ca: g(p + "q_proj.weight").T.copy()),
            f"b{b}.xout": (H, H, lambda g, p=ca: g(p + "output_proj.weight").T.copy()),
            f"b{b}.ffin": (H, MLP, lambda g, p=mlp: g(p + "layer1.weight").T.copy()),
            f"b{b}.ffout": (MLP, H, lambda g, p=mlp: g(p + "layer2.weight").T.copy()),
        }
    return specs


def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs (a vector of slack on each side of 3): per block the self
    attention's qk block, the cross attention's q norm and its k norm."""
    return [(f"{n}_b{b}", 5) for b in range(N_BLOCKS) for n in ("qk", "xq", "xk")]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def fill_params(get) -> np.ndarray:
    """PARAMS contents (bf16). qk_b: q_norm / k_norm of the self attention (permuted as the
    weights) and the RoPE tables. xq_b / xk_b: the cross attention's q_norm / k_norm in the
    FIRST weight slot (dit_ew norms its A element with it; no tables: no row is turned)."""
    ewp = fx.ew_params(EL)
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for b in range(N_BLOCKS):
        sa, ca = f"blocks.{b}.self_attn.", f"blocks.{b}.cross_attn."
        put(f"qk_b{b}", ewp.anima_qk_params(get(sa + "q_norm.weight")[PAIR_PERM],
                                            get(sa + "k_norm.weight")[PAIR_PERM]))
        for n, key in (("xq", "q_norm"), ("xk", "k_norm")):
            v = np.zeros(3 * EL, bfloat16)
            v[:HD] = get(ca + key + ".weight").astype(bfloat16)
            put(f"{n}_b{b}", v)
    return out


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = 1024) -> fx.ZPlan:
    """A token bucket: the text phase and `steps` steps over `tokens` rows (a multiple of
    512), no VAE. Heads: {slot: what the engine sets it to} -- vl: "image" (its tokens T);
    gw: "grid_w"; ni: "image"."""
    N = tokens
    Tp = EULER_ROWS * euler_elems(N)
    pl = fx.new_plan(steps, N, {
        "CTX": L_CTX * CTX_DIM, "KV": N_BLOCKS * L_CTX * KV_LD,
        "X": N * H, "Zn": N * H, "O": N * H, "AO": N * H, "QX": N * H, "QKV": N * QKV_LD,
        "FF": N * MLP, "V": Tp * V_LD, "LAT": Tp * LAT_LD + 512, "DUMMY": EL,
    })
    B = pl.buffers
    B["DT"], B["MODA"] = steps * DT_SLOT, steps * MODA_STEP
    pl.params, B["PARAMS"] = param_table()

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, par, op, gemm, ew = rec.whole, rec.par, rec.op, rec.gemm, rec.ew

    def mod(s, k):
        return ("buf", "MODA", s * MODA_STEP + k * MOD_SLOT, MOD_SLOT)

    def kv(b):
        return ("buf", "KV", b * KV_BYTES, KV_BYTES)

    x, zn, o, ao, qx = whole("X"), whole("Zn"), whole("O"), whole("AO"), whole("QX")
    qkv, ff, lat = whole("QKV"), whole("FF"), whole("LAT")

    # -- the context's k | v of every block (once per image)
    rec.phase = "text"
    pl.meta["context_op"] = 0                            # the host writes CTX before it
    for b in range(N_BLOCKS):
        gemm("ctx_kv", whole("CTX"), f"b{b}.xkv", kv(b))
        ew("ctx_kn", kv(b), kv(b), par(f"xk_b{b}"), kv(b), kv(b), f"b{b} cross k norm")

    # -- denoising steps
    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{N}_x_emb", lat, "x_emb", x)
        ew(f"m{N}_ln", x, None, mod(s, 0), zn, None, "b0 self norm")
        for b in range(N_BLOCKS):
            k = 1 + 3 * b
            gemm(f"m{N}_qkv", zn, f"b{b}.qkv", qkv)
            ew(f"m{N}_qk", qkv, qkv, par(f"qk_b{b}"), qkv, qkv, f"b{b} qk", QK_HEADS)
            op("fa", f"m{N}_attn", [qkv] * 3 + [o], f"b{b} self attention", {"vl": "image"})
            gemm(f"m{N}_out", o, f"b{b}.out", ao)
            ew(f"m{N}_res", x, ao, mod(s, k), zn, x, f"b{b} self residual + cross norm")
            gemm(f"m{N}_out", zn, f"b{b}.xq", qx)
            # the B / Z lane only copies: AO is free here
            ew(f"m{N}_qn", qx, ao, par(f"xq_b{b}"), qx, ao, f"b{b} cross q norm")
            op("fa", f"m{N}_xattn", [qx, kv(b), kv(b), o], f"b{b} cross attention")
            gemm(f"m{N}_out", o, f"b{b}.xout", ao)
            ew(f"m{N}_res", x, ao, mod(s, k + 1), zn, x, f"b{b} cross residual + mlp norm")
            gemm(f"m{N}_ffin", zn, f"b{b}.ffin", ff)
            ew(f"m{N}_gelu", ff, None, None, ff, None, f"b{b} gelu")
            gemm(f"m{N}_ffout", ff, f"b{b}.ffout", ao)
            ew(f"m{N}_res", x, ao, mod(s, k + 2), zn, x,
               f"b{b} mlp residual + " + ("final norm" if b == N_BLOCKS - 1 else "next norm"))
        gemm(f"m{N}_final", zn, "final", whole("V"))
        ew(f"m{N}_euler", lat, whole("V"), ("buf", "DT", s * DT_SLOT, DT_SLOT), lat, None, f"euler {s}")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """A bucket's schedule as the engine replays it (zimage_pipeline.schedule's format)."""
    buffers = dict(pl.buffers)

    ops = fx.schedule_ops(pl)
    return {
        "model": "anima", "tokens": pl.tokens, "steps": pl.steps, "text_tokens": L_CTX,
        # a LAT row and how much of it is the latent (the rest stays zero)
        "latent_channels": LAT_LD, "latent_values": LAT_CH,
        "buffers": buffers,
        "init": fx.step_init(pl, "MODA"),
        "ones": [],                                      # no bias anywhere: no ones columns
        "inputs": {
            "latents": "LAT", "dt": "DT", "dt_slot_bytes": DT_SLOT,
            "mod": "MODA", "mod_step_bytes": MODA_STEP,
            # the text context (the CPU's Qwen3-0.6B + LLM adapter): before op `context_op`
            # the host writes `context_rows` rows of `context_dim` bf16, zeros past the prompt's
            "context": "CTX", "context_rows": L_CTX, "context_dim": CTX_DIM,
            "context_op": pl.meta["context_op"],
        },
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {"ctx_kv": dict(M=L_CTX, K=CTX_DIM, N=KV_LD, role="block.cross k|v of the context")}
    for N in buckets:
        out |= {
            f"m{N}_x_emb": dict(M=N, K=512, N=H, layout={"lda": LAT_LD, "a_size": N * LAT_LD + 512},
                                role="x_embedder (K 64 -> 512)"),
            f"m{N}_qkv": dict(M=N, K=H, N=QKV_LD, role="block.self q|k|v"),
            f"m{N}_out": dict(M=N, K=H, N=H, role="block.self out, cross q, cross out"),
            f"m{N}_ffin": dict(M=N, K=H, N=MLP, role="block.mlp.layer1"),
            f"m{N}_ffout": dict(M=N, K=MLP, N=H, role="block.mlp.layer2"),
            f"m{N}_final": dict(M=N, K=H, N=V_LD, role="final_layer.linear (N 64 -> 1024)"),
        }
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for N in buckets:
        out[f"m{N}_attn"] = dict(L=N, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                 layout=dict(qkv_ld=QKV_LD, k_col=H, v_col=2 * H, o_ld=H),
                                 role="block.self attention")
        # N query rows of QX against the context's 512 keys in KV[b] = [k | v] (no mask)
        out[f"m{N}_xattn"] = dict(L=N, lk=L_CTX, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                                  layout=dict(q_ld=H, k_ld=KV_LD, v_ld=KV_LD, v_col=H, o_ld=H),
                                  role="block.cross attention")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    """dit_ew specs at EL = 2048, EW_ROPE=anima (EW_ENV)."""
    el = EL

    def view(T, ld=H, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def qk(T, ld, b_off, bk, **rope):
        return {"op": "qk", "rope": "anima", "a": view(T, ld), "b": view(T, ld, b_off),
                "y": view(T, ld), "z": view(T, ld, b_off), "p_off": el, "n_par": 3, "tok0": 0,
                "heads": HEADS, "b_k_heads": bk, **rope,
                "sizes": {k: T * ld for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}

    # the context's k heads normed in place, its v copied through; n_img 0: no row is turned
    out = {"ctx_kn": qk(L_CTX, KV_LD, H, 0, grid_w=1, n_img=0)}
    for N in buckets:
        out[f"m{N}_ln"] = {"op": "ln_mod", "a": view(N), "y": view(N), "p_off": 2 * el, "n_par": 2,
                           "idx": {"shift": 0, "scale": 1},
                           "sizes": {"X": N * H, "B": el, "P": 5 * el, "Y": N * H, "Z": el}}
        out[f"m{N}_res"] = {"op": "res_ln_mod", "a": view(N), "b": view(N), "y": view(N), "z": view(N),
                            "p_off": el, "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2},
                            "sizes": {k: N * H for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}
        out[f"m{N}_qk"] = qk(N, QKV_LD, H, HEADS, grid_w=GW_BASE, n_img=NI_BASE)
        out[f"m{N}_qn"] = qk(N, H, 0, 0, grid_w=1, n_img=0)      # A = QX, B = a buffer to copy
        out[f"m{N}_gelu"] = {"op": "gelu", "a": view(N, MLP, 0, MLP // el), "y": view(N, MLP, 0, MLP // el),
                             "sizes": {"X": N * MLP, "B": el, "P": el, "Y": N * MLP, "Z": el}}
        out[f"m{N}_euler"] = fx.euler_stream(N, el, LAT_LD, V_LD)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """{set: {stream: spec}} of the buckets."""
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the self attention's valid length
    and the image qk's grid. The cross attention and the norm-only qk streams have none."""
    return fx.head_slots(sets, qk=("gw", "ni"), fa=lambda s: not s.get("lk"))


def head_values(buckets: list[int], grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: an image of T tokens in bucket N has vl = ni = T."""
    out = {"vl": {}, "gw": {}, "ni": {}}
    for N in buckets:
        lo = fx.first_token(N, buckets)
        out["vl"][N] = list(range(lo, N + 1))
        out["gw"][N] = fx.grid_values(grid_min, grid_max)
        out["ni"][N] = list(range(lo, N + 1))
    return out


# ---------------------------------------------------------------------------- VAE

VAE_DIM = 96                                 # Qwen-Image VAE: dims 384, 384, 384, 192, 96
VAE_BLOCK = 19                               # a norm's parameter block, elements (vae_decoder.BLOCK)


def _pad(c: int) -> int:
    """A channel count as the kernels hold it: 96 / 192 / 384 -> 128 / 256 / 512."""
    return -(-c // 128) * 128 if c != 384 else 512


def vae_units() -> list[tuple]:
    """The decoder in order: ("resnet", key, stage, cin, cout) | ("attn", key) |
    ("up", key, stage, cin, cout) | ("out", key); channel counts are the model's."""
    d = VAE_DIM
    units = [("resnet", "decoder.middle.0", 0, 4 * d, 4 * d), ("attn", "decoder.middle.1"),
             ("resnet", "decoder.middle.2", 0, 4 * d, 4 * d)]
    i, cin = 0, 4 * d
    for stage, cout in enumerate((4 * d, 4 * d, 2 * d, d)):
        for _ in range(3):
            units.append(("resnet", f"decoder.upsamples.{i}", stage, cin, cout))
            i, cin = i + 1, cout
        if stage < 3:
            units.append(("up", f"decoder.upsamples.{i}", stage, cin, cin // 2))
            i, cin = i + 1, cin // 2
    return units + [("out", "decoder.head")]


def wan_attention_weights(sd: dict, key: str, rank: int = 128) -> np.ndarray:
    """The mid attention's GEMM B [1024, 2048] (float64): vae_decoder.attention_weights for
    Wan's AttentionBlock (one head of 384, to_qkv and proj 1x1 convs with bias) over a 512
    wide row whose channels 384.. are zero and whose column 512 is a constant 1.
    Scores [x, 1] Ma y^T, Ma = [Wq^T Wk; bq Wk] (k's bias is the same for every key: it
    cancels in the softmax), factored at rank 128; q' carries sqrt(128 / 384) (dit_fa scales
    by 1 / sqrt(128), the VAE by 1 / sqrt(384)); proj and both value biases fold into v''."""
    import vae_decoder as vd
    C = 4 * VAE_DIM
    w = np.asarray(sd[key + ".to_qkv.weight"], np.float64).reshape(3 * C, C)
    bias = np.asarray(sd[key + ".to_qkv.bias"], np.float64)
    Wq, Wk, Wv = w[:C], w[C:2 * C], w[2 * C:]
    bq, bv = bias[:C], bias[2 * C:]
    Wo = np.asarray(sd[key + ".proj.weight"], np.float64).reshape(C, C)
    bo = np.asarray(sd[key + ".proj.bias"], np.float64)
    Ma = np.concatenate([Wq.T @ Wk, (bq @ Wk)[None]], 0)             # [385, 384]
    P, s, Qt = np.linalg.svd(Ma, full_matrices=False)
    sign = np.sign(Qt[np.arange(len(s)), np.abs(Qt).argmax(1)])      # see vae_decoder
    P, Qt = P * sign, Qt * sign[:, None]
    U = P[:, :rank] * np.sqrt(s[:rank]) * math.sqrt(128 / C)
    V = Qt[:rank].T * np.sqrt(s[:rank])
    B = np.zeros((vd.QIN_W, vd.QKV_N))
    for h in range(4):
        B[:C, 128 * h:128 * (h + 1)] = U[:C]
        B[512, 128 * h:128 * (h + 1)] = U[C]
        B[:C, 512 + 128 * h:512 + 128 * (h + 1)] = V
    B[:C, 1024:1024 + C] = Wv.T @ Wo.T
    B[512, 1024:1024 + C] = bv @ Wo.T + bo
    return B


def vae_pack_weights(sd: dict) -> tuple[np.ndarray, dict, np.ndarray, dict]:
    """The Qwen-Image VAE's state dict (numpy; ComfyUI's keys) -> vae_decoder.pack_weights'
    four: (weights bytes, {key: (offset, nbytes)}, norm blocks (bf16 [n * 19 * 4096]),
    {norm key: block index}). A block holds sqrt(C) * gamma where GroupNorm's gamma is."""
    import vae_decoder as vd
    conv_pack, pack_b = vd._dit_conv_pack()
    parts, table, off = [], {}, 0

    def add(key, arr):
        nonlocal off
        arr = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        pad = -arr.size % vd.ALIGN
        table[key] = (off, arr.size)
        parts.append(np.concatenate([arr, np.zeros(pad, np.uint8)]))
        off += arr.size + pad

    def conv(key, cin, up=False):
        """A conv as 2D (a causal 3D conv's last temporal slice), channels zero-padded to
        the buffers' (cin: the input tensor's)."""
        w, b = np.asarray(sd[key + ".weight"], np.float32), np.asarray(sd[key + ".bias"], np.float32)
        if w.ndim == 5:
            w = w[:, :, -1]
        co = _pad(w.shape[0])
        wp, bp = np.zeros((co, cin) + w.shape[2:], np.float32), np.zeros(co, np.float32)
        wp[:w.shape[0], :w.shape[1]], bp[:b.size] = w, b
        add(key, conv_pack.pack_conv(wp, bp, taps=w.shape[2] * w.shape[3], up=up, cin=cin))

    # latent_in: a LAT row's 64 values ((2 dy + dx) * 16 + c) -> conv2(z * std + mean), per phase
    W2 = np.asarray(sd["conv2.weight"], np.float64).reshape(16, 16)
    b2 = np.asarray(sd["conv2.bias"], np.float64)
    std, mean = np.array(LATENTS_STD), np.array(LATENTS_MEAN)
    ws, bs = np.zeros((4, 16, LAT_LD, 1, 1)), np.zeros((4, 16))
    for p in range(4):
        ws[p, :, p * 16:(p + 1) * 16, 0, 0] = W2 * std[None, :]
        bs[p] = b2 + W2 @ mean
    add("latent_in", conv_pack.pack_conv_phases(ws.astype(np.float32), bs.astype(np.float32)))
    conv("decoder.conv1", 128)
    norms = []
    for u in vae_units():
        if u[0] == "resnet":
            _, key, _, ci, co = u
            conv(key + ".residual.2", _pad(ci))
            conv(key + ".residual.6", _pad(co))
            if ci != co:
                conv(key + ".shortcut", _pad(ci))
            norms += [key + ".residual.0", key + ".residual.3"]
        elif u[0] == "attn":
            add("attn_qkv", pack_b(wan_attention_weights(sd, u[1]).astype(np.float32)))
            norms.append(u[1] + ".norm")
        elif u[0] == "up":
            conv(u[1] + ".resample.1", _pad(u[3]), up=True)
        else:
            conv(u[1] + ".2", 128)
            norms.append(u[1] + ".0")
    blocks = np.zeros(len(norms) * VAE_BLOCK * vd.EL, bfloat16)
    index = {}
    for i, key in enumerate(norms):
        gamma = np.asarray(sd[key + ".gamma"], np.float32).reshape(-1)
        e = (i * VAE_BLOCK + 1) * vd.EL
        blocks[e:e + gamma.size] = (gamma * np.float32(math.sqrt(gamma.size))).astype(bfloat16)
        index[key] = i
    return np.concatenate(parts), table, blocks, index


def wan_plan(R: int = 512):
    """vae_decoder.plan's counterpart for the Qwen-Image VAE: the decode of one R x R tile
    from LAT rows (128 apart, 64 values) to RGBA. Same buffer conventions; every vae_ew
    spec carries "norm": "rms" (the set's build)."""
    import vae_decoder as vd
    pl = vd.Plan(R)
    B = pl.buffers
    L, h = R // 8, R // 16
    res = [L * 2 ** i for i in range(4)]
    units = vae_units()
    cin_of = {0: 512, 1: 256, 2: 256, 3: 128}            # a stage's input channels, padded
    cout_of = {0: 512, 1: 512, 2: 256, 3: 128}
    B["LAT"] = vd.Buf(h, h, LAT_LD, h, border=0, extra_rows=4)
    B["Z0"] = vd.Buf(L, L, 128, vd._parts(h) * (L + 2))
    B["QIN"] = vd.Buf(L, L, vd.QIN_W, L, border=0)
    B["QKV"] = vd.Buf(L, L, vd.QKV_N, L, border=0)
    B["O"] = vd.Buf(L, L, 512, L, border=0)
    B["OUT"] = vd.Buf(R, R, 128, R + 2)
    B["RGBA"] = vd.Buf(R * R // 1024, 1, vd.EL, 1, border=0)
    B["DUMMY"] = vd.Buf(1, 1, VAE_BLOCK * vd.EL, 1, border=0)
    for i, r in enumerate(res):                          # one channel count per buffer (vae_decoder)
        src = L if i == 0 else res[i - 1]
        B[f"X{i}"] = vd.Buf(r, r, cin_of[i], vd._parts(src) * (r + 2), extra_rows=1)
        for n in ("G", "T", "S"):
            B[f"{n}{i}"] = vd.Buf(r, r, cout_of[i], vd._parts(r) * (r + 2), extra_rows=1)
        if cin_of[i] != cout_of[i]:
            B[f"GI{i}"] = vd.Buf(r, r, cin_of[i], vd._parts(r) * (r + 2), extra_rows=1)

    def conv(taps, src, dst, Hh, W, cin, cout, wkey, up=False, what=""):
        spec = {"H": Hh, "W": W, "Cin": cin, "Cout": cout, "up": up,
                "x": B[src].view(), "y": B[dst].view()}
        pl.op("conv" if taps == 9 else "conv1", spec, [("buf", src), ("w", wkey), ("buf", dst)], what or wkey)

    def vew(op, C, Hh, W, a=None, b=None, y=None, gn=None, what="", **kw):
        spec = {"op": op, "C": C, "H": Hh, "W": W, "norm": "rms", **kw, "stats_off": 0}
        sizes = {"X": vd.EL, "B": vd.EL, "S": VAE_BLOCK * vd.EL, "Y": vd.EL}
        for role, ref in (("a", a), ("b", b), ("y", y)):
            if ref is None:
                continue
            v = B[ref[0]].view(**ref[1])
            spec[role] = v
            sizes[{"a": "X", "b": "B", "y": "Y"}[role]] = (Hh + 2 * v["border"]) * v["pitch"] * v.get("px_stride", C)
        if op == "rgba":
            spec["y"] = {"off": 0}
            sizes["Y"] = B["RGBA"].nelems
        spec["sizes"] = sizes
        args = [("buf", a[0]) if a else ("buf", "DUMMY"), ("buf", b[0]) if b else ("buf", "DUMMY"),
                ("gn", gn) if gn else ("buf", "DUMMY"), ("buf", y[0]) if y else ("buf", "DUMMY")]
        pl.op("vew", spec, args, what or op)

    x = "X0"
    conv(1, "LAT", "Z0", h, h, LAT_LD, 128, "latent_in", up=True,
         what="latent_in (std, mean, unpatchify, conv2)")
    conv(9, "Z0", "X0", L, L, 128, 512, "decoder.conv1")
    for u in units:
        if u[0] == "resnet":
            _, key, i, ci, co = u
            ci, co, r = _pad(ci), _pad(co), res[i]
            G, T, S = f"G{i}", f"T{i}", f"S{i}"
            GI = G if ci == co else f"GI{i}"
            vew("rms_apply", ci, r, r, a=(x, {}), y=(GI, {}), gn=key + ".residual.0", silu=True,
                what=key + ".norm1")
            conv(9, GI, T, r, r, ci, co, key + ".residual.2")
            vew("rms_apply", co, r, r, a=(T, {}), y=(G, {}), gn=key + ".residual.3", silu=True,
                what=key + ".norm2")
            conv(9, G, T, r, r, co, co, key + ".residual.6")
            if ci != co:
                conv(1, x, S, r, r, ci, co, key + ".shortcut")
                x = S
            vew("add", co, r, r, a=(x, {}), b=(T, {}), y=(x, {}), what=key + " residual")
        elif u[0] == "attn":
            r, T = res[0], res[0] * res[0]
            vew("rms_apply", 512, r, r, a=(x, {}), y=("QIN", {"px_stride": vd.QIN_W}),
                gn=u[1] + ".norm", what=u[1] + ".norm")
            pl.op("gemm", {"M": T, "K": vd.QIN_W, "N": vd.QKV_N},
                  [("buf", "QIN"), ("w", "attn_qkv"), ("buf", "QKV")], u[1] + " q'|k'|v''")
            pl.op("fa", {"L": T, "heads": 4, "kv_heads": 4, "causal": 0, "valid_len": 0,
                         "layout": {"qkv_ld": vd.QKV_N, "k_col": 512, "v_col": 1024, "o_ld": 512}},
                  [("buf", "QKV")] * 3 + [("buf", "O")], u[1] + " attention")
            vew("add", 512, r, r, a=(x, {}), b=("O", {}), y=(x, {}), what=u[1] + " residual")
        elif u[0] == "up":
            _, key, i, ci, co = u
            conv(9, x, f"X{i + 1}", res[i], res[i], _pad(ci), _pad(co), key + ".resample.1", up=True)
            x = f"X{i + 1}"
        else:
            r = res[3]
            vew("rms_apply", 128, r, r, a=(x, {}), y=("G3", {}), gn=u[1] + ".0", silu=True, what=u[1] + ".0")
            conv(9, "G3", "OUT", r, r, 128, 128, u[1] + ".2")
            vew("rgba", 128, r, r, a=("OUT", {}), y=("RGBA", {}), what="rgba")
    return pl


def plan_vae(R: int = 512) -> fx.ZPlan:
    """The VAE as its own configuration (zimage_pipeline.plan_vae's role)."""
    return fx.vae_plan(wan_plan(R), R)


def vae_streams(R: int = 512) -> dict[str, dict]:
    """{set: {stream: spec}} of the VAE configuration."""
    return fx.vae_roles(wan_plan(R).streams)


def vae_schedule(pl: fx.ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    """The VAE configuration's schedule (zimage_pipeline.vae_schedule's format; vae_S holds
    the RMS norms' blocks where a FLUX VAE has its GroupNorms')."""
    import vae_decoder as vd
    return fx.vae_schedule(pl, table, index, weight_bytes, block_bytes, VAE_BLOCK * vd.EL * 2, "anima", LAT_LD,
                           LAT_CH)


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [1024, 4096]:
        pl = plan(tokens=N)
        print(fx.plan_line(pl), *fx.phase_lines(pl), fx.streams_line(bucket_streams([N])), sep="\n")
    print(fx.vae_line(plan_vae(), vae_streams()))

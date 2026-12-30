r"""speech_pipeline: the masked-token speech generators on the NPU -- OmniVoice (k2-fsa's, a bidirectional Qwen3-0.6B
of 28 layers over text and 8 codebooks of audio tokens) and Reverb TTS (Software Mansion's, OmniVoice pruned to 24
layers, 12 query and 6 key / value heads, MLP 2048) -- on the kernel sets acestep_pipeline.py runs on (dit_gemm, dit_fa,
dit_ew built EW_EL=1024 EW_ROPE=acestep, four parameter elements: stableaudio_pipeline's build). audio.cpp's GGUF files
are the weights: the engine packs them at first load (speech_pack.cpp, the C++ counterpart of weight_specs and
fill_params) into a cache beside the file; the schedules and model_bundle.json come from the library (this module
writes them into the kernel set, pack-kernels.ps1 ships them). The embeddings, the final norm's heads, the sampling and
the audio codec run on the CPU (speech.cpp): this module plans the transformer's layers only.

The layer (transformers' Qwen3DecoderLayer, no causal mask), hidden 1024, RMSNorm eps 1e-6:
    x += o(attn(RoPE(q_norm(q h)), RoPE(k_norm(k h)), v h)),  h = RMSNorm(x) w_in      16 q heads, 8 kv heads of 128
    x += down(silu(gate n) * up n),  n = RMSNorm(x) w_post                              MLP 3072
RoPE: rotate-half over the whole head (pairs i, i + 64), theta 1e6, at the token's row. Reverb runs as a padded
OmniVoice: its 12 q heads in slots 0-11 of 16 (q heads 12-15 zero weights: their outputs are zero rows of o), its 6
kv heads in slots 0-5 of 8 (zero), its MLP of 2048 in 3072 (zero gate / up / down: silu(0) 0 = 0). Group h -> h // 2
is the same in both.

Rows of a pass (M, a multiple of 512): two sequences packed back to back, [A: rows 0..a) [B: rows a..a+b) [padding].
Attention runs twice per layer on the same stream with views of their own (the engine rebinds them per request): op 1
queries rows [0, M) against keys [0, va), op 2 queries rows [a, a + M) against keys [ka, ka + vb), each with its valid
length as a head. RoPE positions are the rows' indices; within a sequence attention depends on position differences
only, so B's offset changes nothing.
    OmniVoice (classifier-free guidance): A = the conditional row (style | text | reference | target), B = the
    unconditional row (the target alone): va = len(A), a = ka = len(A), vb = len(B).
    Reverb (prefix never sees the target): A = the prefix (rows [0, P), keys [0, P)), op 2's queries are the target
    rows [P, P + T) against all keys: a = P, ka = 0, vb = P + T.
The rows past a + b and op 1's rows past a are garbage that nothing reads (op 2 overwrites O's rows from a on).

Per pass, in dispatch order ("programs" of the schedule):
    first   ln: X -> Zn (layer 0's input norm)
    layer   (once per layer, weights l<j>.*, parameters of layer j) q|k|v; q / k norm + RoPE (q heads; k heads, v
            copied); attention op 1 and op 2; o; residual + post norm; gate|up (SwiGLU epilogue); down; residual + the
            next layer's input norm (the last layer's: the final norm) -> Zn
The host writes X (the token embeddings, bf16) before a pass and reads Zn's rows of the target frames after it: the
audio heads (8 x 1025 logits a row), the guidance and the sampling are the host's, in fp32.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "OmniVoice-NPU2"
DEFAULT_BUCKETS = (512, 1024, 1536, 2048, 2560)
MODELS = ("omnivoice", "reverb")

# ---------------------------------------------------------------------------- shape

H = 1024                                     # hidden = dit_ew's row element
EL = H
HEADS, KV_HEADS, HD = 16, 8, 128
Q, KV = HEADS * HD, KV_HEADS * HD            # 2048, 1024
QKV_LD = Q + 2 * KV                          # [q 2048 | k 1024 | v 1024]: four elements
K_COL, V_COL = Q, Q + KV
MLP = 3072                                   # OmniVoice's (Reverb's 2048 padded)
MLP_LD = MLP
N_LAYERS = 28                                # the most a model has (OmniVoice; Reverb 24)
NORM_EPS = 1e-6
ROPE_THETA = 1e6
QK_PAR = 4                                   # a qk run: wq | wk and the RoPE tables (3584 bf16 slots: 4 elements)
NORM_PAR = 2                                 # a norm run: shift | scale

EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "acestep"}
VT_BASE = 13                                 # dit_fa: the valid length, a head
HEAD_VALUES = {"a": "op 1's valid keys", "b": "op 2's valid keys"}

# the models' own shapes (the GGUF's), which the packer pads to the plan's
MODEL_SHAPES = {
    "omnivoice": {"layers": 28, "heads": 16, "kv_heads": 8, "mlp": 3072, "vocab": 151676, "text_rank": 0},
    "reverb": {"layers": 24, "heads": 12, "kv_heads": 6, "mlp": 2048, "vocab": 62035, "text_rank": 256},
}


bucket_key = fx.bucket_key
bf = fx.bf


# ---------------------------------------------------------------------------- weights

def _grid(w, K, N):
    out = np.zeros((K, N), np.float32)
    out[:w.shape[0], :w.shape[1]] = w
    return out


def layer_weight_specs() -> dict[str, tuple[int, int]]:
    """{a layer's packed weight: (K, N)}: the same for every layer; transformer.bin holds them layer by layer in this
    order (layer j's at j * layer_bytes + its offset)."""
    return {"qkv": (H, QKV_LD), "o": (Q, H), "ffin": (H, 2 * MLP_LD), "ffout": (MLP_LD, H)}


def layer_weights(get, j: int, model: str = "omnivoice") -> dict[str, np.ndarray]:
    """Layer j's packed weights as float32 [K, N] from get(name) (the GGUF's "weights/llm.layers.<j>.*" in PyTorch
    shapes): q | k | v with the model's heads in the plan's slots, o's rows likewise, gate | up interleaved 64 | 64
    (dit_gemm's SwiGLU epilogue), down."""
    s = MODEL_SHAPES[model]
    p = f"llm.layers.{j}."
    qw, kw, vw = get(p + "self_attn.q_proj.weight"), get(p + "self_attn.k_proj.weight"), get(p + "self_attn.v_proj.weight")
    qkv = np.zeros((H, QKV_LD), np.float32)
    qkv[:, :s["heads"] * HD] = qw.T
    qkv[:, K_COL:K_COL + s["kv_heads"] * HD] = kw.T
    qkv[:, V_COL:V_COL + s["kv_heads"] * HD] = vw.T
    o = _grid(get(p + "self_attn.o_proj.weight").T, Q, H)
    sw = kp._pack().interleave_swiglu
    ffin = sw(np.concatenate([_grid(get(p + "mlp.gate_proj.weight"), MLP_LD, H),
                              _grid(get(p + "mlp.up_proj.weight"), MLP_LD, H)]).T)
    ffout = _grid(get(p + "mlp.down_proj.weight").T, MLP_LD, H)
    return {"qkv": qkv, "o": o, "ffin": ffin, "ffout": ffout}


# ---------------------------------------------------------------------------- parameters

LAYER_RUNS = (("in", NORM_PAR), ("post", NORM_PAR), ("qk", QK_PAR), ("kk", QK_PAR))


def param_slots() -> list[tuple[str, int]]:
    """Every layer's runs (input norm, post norm, the q heads' qk run, the k heads'), then the final norm's."""
    slots = [(f"{n}{j}", k + 2) for j in range(N_LAYERS) for n, k in LAYER_RUNS]
    return slots + [("fin", NORM_PAR + 2)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def rope_inv_freq() -> np.ndarray:
    """Qwen3's float32 inv_freq: 1 / theta ** (arange(0, 128, 2) / 128), 64 values."""
    return (1.0 / (np.float32(ROPE_THETA) ** (np.arange(0, HD, 2, dtype=np.float32) / np.float32(HD)))).astype(np.float32)


def rope_tables() -> np.ndarray:
    """fp32 [13 * 128]: BIT[k] = cos[64], sin[64] of 2^k f_i (dit_ew acestep's position tables)."""
    f = rope_inv_freq().astype(np.float64)
    return np.concatenate([np.concatenate([np.cos(2.0 ** k * f), np.sin(2.0 ** k * f)]) for k in range(13)]).astype(np.float32)


def qk_params(wq, wk) -> np.ndarray:
    """A qk run's vectors (QK_PAR elements): wq | wk in bf16 slots 0-255, the tables from 256."""
    tab = rope_tables().view(np.uint16).view(bfloat16)
    out = np.zeros(QK_PAR * EL, dtype=bfloat16)
    out[:HD], out[HD:2 * HD] = bf(wq), bf(wk)
    out[2 * HD:2 * HD + tab.size] = tab
    return out


def norm_params(w) -> np.ndarray:
    """A norm run's vectors: shift 0, scale w."""
    out = np.zeros(NORM_PAR * EL, dtype=bfloat16)
    out[EL:EL + w.size] = bf(w)
    return out


def fill_params(get, model: str = "omnivoice") -> np.ndarray:
    """PARAMS (bf16): per layer its input and post norms (shift 0, scale w), the q heads' qk run (wq in both slots:
    A and B are q), the k heads' (wk in the wq slot: A is k, B is v, copied), then the final norm. A model with fewer
    layers leaves the rest zero."""
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for j in range(MODEL_SHAPES[model]["layers"]):
        p = f"llm.layers.{j}."
        put(f"in{j}", norm_params(get(p + "input_layernorm.weight")))
        put(f"post{j}", norm_params(get(p + "post_attention_layernorm.weight")))
        wq, wk = get(p + "self_attn.q_norm.weight"), get(p + "self_attn.k_norm.weight")
        put(f"qk{j}", qk_params(wq, wq))
        put(f"kk{j}", qk_params(wk, wk))
    put("fin", norm_params(get("llm.norm.weight")))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(tokens: int = 1024) -> fx.ZPlan:
    """A bucket of `tokens` rows: the first op and one layer's ops (the engine replays the layer program per layer,
    with that layer's weights and parameter runs). Weight args ("w", name) are a layer's; parameter args ("p", run)
    are "in" / "post" / "qk" / "kk" of the layer or "next" (the next layer's "in", the last layer's "fin")."""
    M = tokens
    pl = fx.new_plan(0, M, {"X": M * H, "Zn": M * H, "QKV": 2 * M * QKV_LD, "O": 2 * M * Q, "AO": M * H,
                            "FF": M * 2 * MLP_LD, "DUMMY": EL})
    pl.params, pl.buffers["PARAMS"] = param_table()
    rec = fx.Recorder(pl)
    whole, op, gemm = rec.whole, rec.op, rec.gemm
    X, Zn, QKV, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKV", "O", "AO", "FF"))
    D = rec.D

    def ew(stream, a, b, p, y, z, what, **extra):
        o = {"set": "ew", "stream": stream, "args": [a, b or D, ("p", p), y, z or D], "what": what, "phase": rec.phase}
        o.update(extra)
        pl.ops.append(o)

    def rows(buf, ld, n):
        return ("buf", buf, 0, n * ld * 2)

    rec.phase = "first"
    ew(f"m{M}_ln", X, None, "in", Zn, None, "l0 input norm")
    rec.phase = "layer"
    gemm(f"m{M}_qkv", Zn, "qkv", QKV, "q|k|v")
    ew(f"m{M}_qkq", QKV, QKV, "qk", QKV, QKV, "q norm + rope (q heads 0-7 | 8-15)")
    ew(f"m{M}_qkk", QKV, QKV, "kk", QKV, QKV, "k norm + rope (k heads 0-7; v copied)")
    # op 1: queries [0, M), keys [0, va); op 2: queries [a, a + M), keys [ka, ka + vb): views shifted per request
    q1, kv1 = rows("QKV", QKV_LD, M), rows("QKV", QKV_LD, M)
    pl.ops.append({"set": "fa", "stream": f"m{M}_attn", "args": [q1, kv1, kv1, rows("O", Q, M)],
                   "what": "attention op 1", "phase": "layer", "heads": {"vl": "a"}})
    pl.ops.append({"set": "fa", "stream": f"m{M}_attn", "args": [q1, kv1, kv1, rows("O", Q, M)],
                   "what": "attention op 2", "phase": "layer", "heads": {"vl": "b"},
                   "shift": ["q", "k", "k", "q"]})
    gemm(f"m{M}_o", O, "o", AO, "o")
    ew(f"m{M}_res", X, AO, "post", Zn, X, "residual + post norm")
    gemm(f"m{M}_ffin", Zn, "ffin", FF, "gate|up (SwiGLU)")
    gemm(f"m{M}_ffout", FF, "ffout", AO, "down")
    ew(f"m{M}_res", X, AO, "next", Zn, X, "residual + the next input norm")
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """{"programs": {"first": [...], "layer": [...]}}: an op is [set, stream, [arg...], extras]; an arg is [buffer,
    byte offset, bytes], ["w:<name>", 0, 0] (the layer's weight) or ["p:<run>", 0, 0] (a parameter run, see plan);
    extras {"heads": {slot: value name}, "shift": [per arg: "q" (row a), "k" (row ka) or ""]}."""
    buffers = dict(pl.buffers)
    M = pl.tokens

    def arg(ref):
        if ref[0] == "buf":
            _, n, o, nb = ref
            return [n, o, 0 if (o == 0 and nb == buffers[n]) else nb]
        if ref[0] == "w":
            return [f"w:{ref[1]}", 0, 0]
        if ref[0] == "p":
            return [f"p:{ref[1]}", 0, 0]
        raise ValueError(ref)

    progs = {"first": [], "layer": []}
    for o in pl.ops:
        extra = {k: o[k] for k in ("heads", "shift") if k in o}
        progs[o["phase"]].append([o["set"], o["stream"], [arg(r) for r in o["args"]], extra])
    return {"model": "speech", "rows": M, "buffers": buffers, "row_bytes": {"X": H * 2, "Zn": H * 2, "QKV": QKV_LD * 2,
                                                                           "O": Q * 2},
            "input": "X", "output": "Zn", "programs": progs, "head_values": HEAD_VALUES}


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        out[f"m{M}_qkv"] = dict(M=M, K=H, N=QKV_LD, role=f"q|k|v, {M} rows")
        out[f"m{M}_o"] = dict(M=M, K=Q, N=H, role=f"o, {M} rows")
        out[f"m{M}_ffin"] = dict(M=M, K=H, N=2 * MLP_LD, layout={"epi": {"first_cb": 0}}, role=f"gate|up, {M} rows")
        out[f"m{M}_ffout"] = dict(M=M, K=MLP_LD, N=H, layout={"a_gather": True}, role=f"down, {M} rows")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        lay = dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=Q)
        out[f"m{M}_attn"] = dict(L=M, heads=HEADS, kv_heads=KV_HEADS, causal=0, valid_len=VT_BASE, layout=lay,
                                 role="bidirectional attention (keys < the valid length)")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    el = EL

    def view(T, ld=H, off=0):
        return {"off": off, "ld": ld, "T": T, "E": 1}

    def ln(T):
        return {"op": "ln_mod", "norm": "rms_shift", "a": view(T), "y": view(T), "p_off": el, "n_par": NORM_PAR,
                "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * H, "B": el, "P": (NORM_PAR + 2) * el, "Y": T * H, "Z": el}}

    def res(T):
        return {"op": "res_ln_mod", "norm": "rms_shift", "unit_gate": 1, "a": view(T), "b": view(T), "y": view(T),
                "z": view(T), "p_off": el, "n_par": NORM_PAR, "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * H, "B": T * H, "P": (NORM_PAR + 2) * el, "Y": T * H, "Z": T * H}}

    def qk(M, ea, eb, ha, bq, bk):
        # rows [0, M) of the fused row in place: A = element ea (ha heads, wq), B = element eb (bq q heads with wq,
        # then bk k heads with wk, the rest copied)
        a = {"off": ea * el, "ld": QKV_LD, "T": M, "E": 1}
        b = {"off": eb * el, "ld": QKV_LD, "T": M, "E": 1}
        return {"op": "qk", "rope": "acestep", "a": a, "b": b, "y": dict(a), "z": dict(b), "p_off": el,
                "n_par": QK_PAR, "tok0": 0, "heads": ha, "b_q_heads": bq, "b_k_heads": bk,
                "sizes": {k: 2 * M * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": (QK_PAR + 2) * el}}

    out = {}
    for M in buckets:
        out[f"m{M}_ln"], out[f"m{M}_res"] = ln(M), res(M)
        out[f"m{M}_qkq"] = qk(M, 0, 1, el // HD, el // HD, 0)
        out[f"m{M}_qkk"] = qk(M, 2, 3, el // HD, 0, 0)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    return fx.head_slots(sets)


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    """vl: any valid length up to the bucket's rows (both ops' sequences can be any length)."""
    return {"vl": {M: list(range(1, M + 1)) for M in buckets}}


# ---------------------------------------------------------------------------- the bundle the kernel set carries

def bundle(layout: str, buckets: list[int]) -> dict:
    """model_bundle.json: what the engine packs (the per-layer weight table, PARAMS' runs) and the shapes it checks a
    GGUF against."""
    import export_dit_kernels as xk  # noqa: E402
    table, total = param_table()
    weights, off = {}, 0
    for name, (K, N) in layer_weight_specs().items():
        nb = K * N * 9 // 8
        weights[name] = {"K": K, "N": N, "offset": off, "bytes": nb}
        off += nb + (-nb) % kp.ALIGN
    return {
        "format": "strixflow-speech-bundle-v1", "family": FAMILY, "layout": layout,
        "weight_format": xk.WEIGHT_FORMAT, "buckets": sorted(buckets),
        "hidden": H, "heads": HEADS, "kv_heads": KV_HEADS, "head_dim": HD, "mlp": MLP, "qkv_ld": QKV_LD,
        "k_col": K_COL, "v_col": V_COL, "max_layers": N_LAYERS, "eps": NORM_EPS, "theta": ROPE_THETA,
        "models": MODEL_SHAPES,
        "layer_weights": weights, "layer_bytes": off,
        "params": {k: list(v) for k, v in table.items()}, "params_bytes": total,
        "element": EL, "norm_par": NORM_PAR, "qk_par": QK_PAR, "align": kp.ALIGN,
    }


def write_bundle(kernel_set: Path) -> Path:
    """Writes model_bundle.json into a built kernel set (its manifest's buckets and layout, which must be this
    module's)."""
    import export_dit_kernels as xk  # noqa: E402
    man = json.loads((kernel_set / "flex_kernels.json").read_text(encoding="utf-8"))
    buckets = sorted(int(b) for b in man["buckets"])
    layout = xk.layout_hash(bucket_streams(buckets))
    if man.get("family") != FAMILY or man.get("layout") != layout:
        raise SystemExit(f"{kernel_set} is not this module's {FAMILY} set (layout {man.get('layout')} / {layout})")
    f = kernel_set / "model_bundle.json"
    f.write_text(json.dumps(bundle(layout, buckets), indent=1), encoding="utf-8")
    return f


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--bundle":
        print(write_bundle(Path(sys.argv[2])))
        raise SystemExit(0)
    for M in [int(a) for a in sys.argv[1:]] or list(DEFAULT_BUCKETS):
        pl = plan(M)
        print(f"{fx.plan_line(pl)}, {len(pl.ops)} ops ({len(pl.ops) - 1} a layer)")
        print(fx.streams_line(bucket_streams([M])))

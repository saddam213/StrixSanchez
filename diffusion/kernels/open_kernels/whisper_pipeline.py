r"""whisper_pipeline: the encoder of the Whisper-architecture speech recognizers -- Whisper Large v3 Turbo, its
fine-tunes (TheWhisper) and CrisperWhisper 2.0 (Whisper large: the same encoder, 32 layers at 1280) -- on the NPU, on
the kernels acestep_pipeline.py runs on (dit_gemm, dit_fa) and dit_ew built EW_EL=1280 EW_ROPE=asr (LayerNorm with
the weight and bias as given, GELU as the unary op; asr builds have no qk and no RoPE). audio.cpp's GGUF files are the
weights: the engine packs them at first load (asr_npu.cpp, the C++ counterpart of layer_weights and fill_params) into a
cache beside the file; the schedules and model_bundle.json come from the library (this module writes them into the
kernel set, pack-kernels.ps1 ships them). The mel front end, the convolution stem and the positional embedding, and the
decoder run on the CPU (asr_whisper.cpp): this module plans the encoder's layers only.

The layer (transformers' WhisperEncoderLayer), hidden 1280, 20 heads of 64, LayerNorm eps 1e-5:
    x += out(attn(q h, k h, v h)),  h = LN(x) w1 + b1          q and v with biases, k without, scale 1 / 8
    x += fc2(gelu(fc1 n)),          n = LN(x) w2 + b2          MLP 5120, exact (erf) GELU
and after the last layer LN(x) w + b (the encoder's layer_norm). A 30 s window is 1500 positions (the convolution
stem halves the 3000 mel frames); a bucket is 1536 rows, the last 36 padding that the attention's keys skip.

Layout (M = 1536 rows):
    X   [M, 1280]  the residual stream (bf16)
    Zn  [M, 1536]  a norm's output, columns 0..1279; column 1280 is 1 (the host writes it once): the biases of the
                   GEMMs that read Zn ride on it (weight row 1280)
    QKV [M, 8192]  q | k | v, each 20 heads in slots of 128 (the head's 64 dims first, then 64 zero dims): q at 0, k at
                   2560, v at 5120. dit_fa runs heads of 128 and scales by 1 / sqrt(128): q's weights and bias are
                   multiplied by sqrt 2, so the score is the model's q k / 8
    O   [M, 3072]  the attention's heads in slots of 128 (dims 64..127 zero, v's); column 2560 is 1 (written once: dit_fa
                   writes columns 0..2559). The out projection reads O gathered (dit_gemm a_gather: the first 64 of every
                   128 columns, K 1536): K 0..1279 the heads, K 1280 the ones column, its bias
    AO  [M, 2048]  the out projection's and fc2's output (N a multiple of 1024: columns 1280.. zero weights)
    FF  [M, 6144]  fc1's output: 5120 values and column 5120, fc1's bias 16 on Zn's ones column; GELU runs over the
                   5120 (four elements a row), so FF's column 5120 stays 16 and fc2's weight row 5120 is its bias / 16
                   (fc2 reads K 5632 of the rows of 6144)

Per pass, in dispatch order ("programs" of the schedule):
    first   ln: X -> Zn (layer 0's self_attn_layer_norm)
    layer   (once per layer: weights of layer j, parameter runs of layer j) q|k|v; attention; out; residual + LN2 ->
            Zn; fc1; GELU; fc2; residual + the next layer's LN1 (the last layer's: the encoder's layer_norm) -> Zn
The host writes X (the convolution stem's output plus the positional embedding, bf16) and reads Zn's 1500 rows.
"""

from __future__ import annotations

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

FAMILY = "Whisper-NPU2"
DEFAULT_BUCKETS = (1536,)
POSITIONS = 1500                             # a 30 s window's encoder positions

# ---------------------------------------------------------------------------- shape

H = 1280                                     # hidden = dit_ew's row element
EL = H
HEADS, HDM, HD = 20, 64, 128                 # the model's heads of 64 in dit_fa's slots of 128
SLOTS = HEADS * HD                           # a q (k, v) row of slots: 2560
QKV_LD = 8192                                # q | k | v (7680) padded to N % 1024
K_COL, V_COL = SLOTS, 2 * SLOTS
ZN_LD, ZN_ONE = 1536, H                      # Zn: K 1536 for the GEMMs that read it, the ones column at 1280
O_LD, O_ONE = 3072, SLOTS                    # O: 24 slots (the gather's K 1536), the ones column at 2560
O_K = 1536
AO_LD = 2048
MLP = 5120
FF_LD, FF_ONE, FF_K = 6144, MLP, 5632        # fc1's N; its ones column; fc2's K
ONES_FF = 16.0                               # fc1's bias on its ones column: gelu(16) = 16 (and it is not GELU'd)
N_LAYERS = 32                                # the most a model has (Whisper large's 32)

# Whisper medium (whisper_medium_pipeline.py runs this module again with WHISPER_VARIANT = "medium"): 24 layers at 1024,
# 16 heads of 64, MLP 4096. Zn 1536 (the ones column at 1024), q | k | v 3 x 2048 slots, O 3072 (16 slots, the ones
# column at 2048, the gather's K 1536), AO 1024, FF 5120 (the ones column at 4096), fc2's K 4608; dit_ew EW_EL=1024.
WHISPER_VARIANT = globals().get("WHISPER_VARIANT", "large")
if WHISPER_VARIANT == "medium":
    FAMILY = "Whisper-Medium-NPU2"
    H = EL = 1024
    HEADS = 16
    SLOTS = HEADS * HD
    QKV_LD = 3 * SLOTS
    K_COL, V_COL = SLOTS, 2 * SLOTS
    ZN_LD, ZN_ONE = 1536, H
    O_LD, O_ONE, O_K = 3072, SLOTS, 1536
    AO_LD = 1024
    MLP = 4096
    FF_LD, FF_ONE, FF_K = 5120, MLP, 4608
    N_LAYERS = 24
elif WHISPER_VARIANT != "large":
    raise ValueError(WHISPER_VARIANT)
NORM_EPS = 1e-5
Q_SCALE = math.sqrt(2.0)                     # dit_fa's 1 / sqrt(128) to the model's 1 / sqrt(64)

EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "asr"}

# the GGUF's names of a layer's tensors (transformers' WhisperEncoderLayer)
PFX = "model.encoder."

bucket_key = fx.bucket_key
bf = fx.bf


# ---------------------------------------------------------------------------- weights

def layer_weight_specs() -> dict[str, tuple[int, int]]:
    """{a layer's packed weight: (K, N)}: the same for every layer; transformer.bin holds them layer by layer in this
    order (layer j's at j * layer_bytes + its offset)."""
    return {"qkv": (ZN_LD, QKV_LD), "o": (O_K, AO_LD), "fc1": (ZN_LD, FF_LD), "fc2": (FF_K, AO_LD)}


def _slots(w: np.ndarray) -> np.ndarray:
    """[out 1280, in] (heads of 64) -> [in, 2560]: head h's 64 outputs at columns 128 h .. 128 h + 63."""
    t = w.reshape(HEADS, HDM, -1)
    out = np.zeros((w.shape[1], HEADS, HD), np.float32)
    out[:, :, :HDM] = t.transpose(2, 0, 1)
    return out.reshape(w.shape[1], SLOTS)


def _bias_slots(b: np.ndarray) -> np.ndarray:
    out = np.zeros((HEADS, HD), np.float32)
    out[:, :HDM] = b.reshape(HEADS, HDM)
    return out.reshape(SLOTS)


def layer_weights(get, j: int) -> dict[str, np.ndarray]:
    """Layer j's packed weights as float32 [K, N] from get(name) (the GGUF's names, PyTorch shapes)."""
    p = f"{PFX}layers.{j}."
    qkv = np.zeros((ZN_LD, QKV_LD), np.float32)
    qkv[:H, 0:SLOTS] = _slots(get(p + "self_attn.q_proj.weight")) * Q_SCALE
    qkv[H, 0:SLOTS] = _bias_slots(get(p + "self_attn.q_proj.bias")) * Q_SCALE
    qkv[:H, K_COL:K_COL + SLOTS] = _slots(get(p + "self_attn.k_proj.weight"))
    qkv[:H, V_COL:V_COL + SLOTS] = _slots(get(p + "self_attn.v_proj.weight"))
    qkv[H, V_COL:V_COL + SLOTS] = _bias_slots(get(p + "self_attn.v_proj.bias"))
    o = np.zeros((O_K, AO_LD), np.float32)
    o[:H, :H] = get(p + "self_attn.out_proj.weight").T             # K: head h's dims at 64 h (the gather)
    o[H, :H] = get(p + "self_attn.out_proj.bias")
    fc1 = np.zeros((ZN_LD, FF_LD), np.float32)
    fc1[:H, :MLP] = get(p + "fc1.weight").T
    fc1[H, :MLP] = get(p + "fc1.bias")
    fc1[H, FF_ONE] = ONES_FF
    fc2 = np.zeros((FF_K, AO_LD), np.float32)
    fc2[:MLP, :H] = get(p + "fc2.weight").T
    fc2[FF_ONE, :H] = get(p + "fc2.bias") / ONES_FF
    return {"qkv": qkv, "o": o, "fc1": fc1, "fc2": fc2}


# ---------------------------------------------------------------------------- parameters

NORM_PAR = 3                                 # a norm run: [gate (unused) | shift | scale]


def param_slots() -> list[tuple[str, int]]:
    """Every layer's two norms (self_attn_layer_norm, final_layer_norm), then the encoder's layer_norm."""
    slots = [(f"{n}{j}", NORM_PAR + 2) for j in range(N_LAYERS) for n in ("ln1", "ln2")]
    return slots + [("fin", NORM_PAR + 2)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def norm_params(w, b) -> np.ndarray:
    """A norm run's vectors: gate 0 (unit gate), shift b, scale w (as given: the asr build adds no 1)."""
    out = np.zeros(NORM_PAR * EL, dtype=bfloat16)
    out[EL:2 * EL] = bf(b)
    out[2 * EL:3 * EL] = bf(w)
    return out


def fill_params(get, layers: int = N_LAYERS) -> np.ndarray:
    """PARAMS (bf16): per layer its two norms, then the encoder's layer_norm. A model with fewer layers leaves the rest
    zero."""
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for j in range(layers):
        p = f"{PFX}layers.{j}."
        put(f"ln1{j}", norm_params(get(p + "self_attn_layer_norm.weight"), get(p + "self_attn_layer_norm.bias")))
        put(f"ln2{j}", norm_params(get(p + "final_layer_norm.weight"), get(p + "final_layer_norm.bias")))
    put("fin", norm_params(get(PFX + "layer_norm.weight"), get(PFX + "layer_norm.bias")))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(tokens: int = 1536) -> fx.ZPlan:
    """A bucket of `tokens` rows: the first op and one layer's ops (the engine replays the layer program per layer,
    with that layer's weights and parameter runs). Weight args ("w", name) are a layer's; parameter args ("p", run)
    are "ln1" / "ln2" of the layer or "next" (the next layer's "ln1", the last layer's "fin")."""
    M = tokens
    pl = fx.new_plan(0, M, {"X": M * H, "Zn": M * ZN_LD, "QKV": M * QKV_LD, "O": M * O_LD, "AO": M * AO_LD,
                            "FF": M * FF_LD, "DUMMY": EL})
    pl.params, pl.buffers["PARAMS"] = param_table()
    rec = fx.Recorder(pl)
    whole, gemm = rec.whole, rec.gemm
    X, Zn, QKV, O, AO, FF = (whole(n) for n in ("X", "Zn", "QKV", "O", "AO", "FF"))
    D = rec.D

    def ew(stream, a, b, p, y, z, what):
        pl.ops.append({"set": "ew", "stream": stream, "args": [a, b or D, ("p", p) if p else D, y, z or D],
                       "what": what, "phase": rec.phase})

    rec.phase = "first"
    ew(f"m{M}_ln", X, None, "ln1", Zn, None, "l0 self_attn_layer_norm")
    rec.phase = "layer"
    gemm(f"m{M}_qkv", Zn, "qkv", QKV, "q|k|v (+ q, v biases)")
    pl.ops.append({"set": "fa", "stream": f"m{M}_attn", "args": [QKV, QKV, QKV, O], "what": "attention",
                   "phase": "layer"})
    gemm(f"m{M}_o", O, "o", AO, "out (+ bias)")
    ew(f"m{M}_res", X, AO, "ln2", Zn, X, "residual + final_layer_norm")
    gemm(f"m{M}_fc1", Zn, "fc1", FF, "fc1 (+ bias, the ones column)")
    ew(f"m{M}_gelu", FF, None, None, FF, None, "GELU")
    gemm(f"m{M}_fc2", FF, "fc2", AO, "fc2 (+ bias)")
    ew(f"m{M}_res", X, AO, "next", Zn, X, "residual + the next self_attn_layer_norm")
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """{"programs": {"first": [...], "layer": [...]}}: an op is [set, stream, [arg...], extras]; an arg is [buffer,
    byte offset, bytes], ["w:<name>", 0, 0] (the layer's weight) or ["p:<run>", 0, 0] (a parameter run, see plan)."""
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
        progs[o["phase"]].append([o["set"], o["stream"], [arg(r) for r in o["args"]], {}])
    return {"model": "whisper", "rows": M, "positions": POSITIONS, "buffers": buffers,
            "row_bytes": {"X": H * 2, "Zn": ZN_LD * 2, "QKV": QKV_LD * 2, "O": O_LD * 2, "AO": AO_LD * 2,
                          "FF": FF_LD * 2},
            "ones": [["Zn", ZN_ONE], ["O", O_ONE]],
            "input": "X", "output": "Zn", "programs": progs}


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        out[f"m{M}_qkv"] = dict(M=M, K=ZN_LD, N=QKV_LD, role=f"q|k|v, {M} rows")
        out[f"m{M}_o"] = dict(M=M, K=O_K, N=AO_LD, layout={"a_gather": True}, role=f"out, {M} rows")
        out[f"m{M}_fc1"] = dict(M=M, K=ZN_LD, N=FF_LD, role=f"fc1, {M} rows")
        out[f"m{M}_fc2"] = dict(M=M, K=FF_K, N=AO_LD, layout={"lda": FF_LD, "a_size": M * FF_LD},
                                role=f"fc2, {M} rows")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        lay = dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=O_LD)
        out[f"m{M}_attn"] = dict(L=M, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=POSITIONS, layout=lay,
                                 role="bidirectional attention over the window's 1500 positions")
    return out


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    el = EL

    def view(T, ld, E=1, off=0):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def ln(T):
        return {"op": "ln_mod", "a": view(T, H), "y": view(T, ZN_LD), "p_off": el, "n_par": NORM_PAR,
                "idx": {"shift": 1, "scale": 2}, "W": H,
                "sizes": {"X": T * H, "B": el, "P": (NORM_PAR + 2) * el, "Y": T * ZN_LD, "Z": el}}

    def res(T):
        return {"op": "res_ln_mod", "unit_gate": 1, "a": view(T, H), "b": view(T, AO_LD), "y": view(T, ZN_LD),
                "z": view(T, H), "p_off": el, "n_par": NORM_PAR, "idx": {"gate": 0, "shift": 1, "scale": 2},
                "W": H, "sizes": {"X": T * H, "B": T * AO_LD, "P": (NORM_PAR + 2) * el, "Y": T * ZN_LD, "Z": T * H}}

    def gelu(T):
        return {"op": "gelu", "a": view(T, FF_LD, MLP // el), "y": view(T, FF_LD, MLP // el),
                "sizes": {"X": T * FF_LD, "B": el, "P": el, "Y": T * FF_LD, "Z": el}}

    out = {}
    for M in buckets:
        out[f"m{M}_ln"], out[f"m{M}_res"], out[f"m{M}_gelu"] = ln(M), res(M), gelu(M)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """No heads: the window is always 1500 positions (dit_fa's valid length is built in)."""
    return {}


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    return {}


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
        "format": "strixflow-whisper-bundle-v1", "family": FAMILY, "layout": layout,
        "weight_format": xk.WEIGHT_FORMAT, "buckets": sorted(buckets), "positions": POSITIONS,
        "hidden": H, "heads": HEADS, "head_dim": HDM, "slot": HD, "mlp": MLP, "qkv_ld": QKV_LD,
        "k_col": K_COL, "v_col": V_COL, "zn_ld": ZN_LD, "zn_one": ZN_ONE, "o_ld": O_LD, "o_one": O_ONE, "o_k": O_K,
        "ao_ld": AO_LD, "ff_ld": FF_LD, "ff_one": FF_ONE, "ff_k": FF_K, "ones_ff": ONES_FF, "q_scale": Q_SCALE,
        "max_layers": N_LAYERS, "eps": NORM_EPS,
        "layer_weights": weights, "layer_bytes": off,
        "params": {k: list(v) for k, v in table.items()}, "params_bytes": total,
        "element": EL, "norm_par": NORM_PAR, "align": kp.ALIGN,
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

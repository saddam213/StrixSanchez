r"""granite_pipeline: the GEMMs of IBM Granite Speech 5.0 TurboCTC's Conformer encoder (granite_encoder.py: 16 layers at
1024, MLP 4096, 8 heads of 128, a convolution module of 2048 channels, the CTC head of 16384) on dit_gemm, one GEMM a
dispatch: the host (asr_granite.cpp) runs everything else -- the front end, the LayerNorms, the biases, the activations,
the depthwise convolution and the attention -- and calls a program of this set for each Linear. audio.cpp's GGUF is the
weights: the engine packs them at first load (asr_npu.cpp) into a cache beside the file.

Why the attention is the host's: Granite's attention is block-local (blocks of 128 frames) with Shaw relative positions,
score(i, j) = q_i (k_j + r_(i - j)) / sqrt(128). The relative term is a bias of every score that depends on the query and
on i - j; dit_fa has no score-bias input, and the only exact rewrite as extra key / query columns (q' = [q | u_i], k' =
[k | onehot(j mod 128)], u_i[m] = q_i r_(i - m), head dim 256) needs u, a per-row skew of q R^T, made on the host anyway,
plus one dispatch per 128-row block (dit_fa's passes are 512 rows and its masks are a band, not block-diagonal). The
attention is 1.5 % of the encoder's arithmetic; the GEMMs are the rest, so the host keeps it in fp32.

Rows: a 30 s window is 1500 frames at layer 0, 750 at layer 1 and 375 from layer 2 on (layers 0 and 1 halve them), so
the set holds each GEMM at 512, 1024 and 1536 rows ("M"); a call runs the smallest that holds its rows, the rows past
them zero. K is padded to a multiple of 512 (the input projection's 320 to 512), N is a multiple of 1024 already.

Programs: "<shape>_m<M>", one op each: [gemm, stream, [["A", 0, M K 2], ["w:<slot>", 0, 0], ["C", 0, M N 2]], {}];
the host binds the weight view of the slot it calls ("l<j>.ff1a", ..., "in", "out", "out_mid").
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "Granite-NPU2"
DEFAULT_BUCKETS = (1536,)                    # one configuration holds every M
ROWS = (512, 1024, 1536)
D, F, C2, VOCAB, FEAT = 1024, 4096, 2048, 16384, 320
LAYERS = 16

# shape name: (K, N) and the M it is built at
SHAPES = {
    "in": ((512, D), ROWS),                  # input_linear (K 320 padded)
    "ffa": ((D, F), ROWS),                   # feed_forward1 / 2 linear1, conv pointwise_lin1 (N 2 x 2048)
    "ffb": ((F, D), ROWS),                   # feed_forward1 / 2 linear2
    "qkv": ((D, 3 * D), ROWS),               # q | k | v
    "o": ((D, D), ROWS),                     # o_proj
    "pw2": ((C2, D), ROWS),                  # conv pointwise_lin2
    "out": ((D, VOCAB), (512, 1024)),        # the CTC head (layer 8 and the last: 375 rows a full window)
    "mid": ((VOCAB, D), (512, 1024)),        # out_mid
}

# a slot's shape: every Linear the host calls
LAYER_SLOTS = {"ff1a": "ffa", "ff1b": "ffb", "qkv": "qkv", "o": "o", "pw1": "ffa", "pw2": "pw2", "ff2a": "ffa",
               "ff2b": "ffb"}
GLOBAL_SLOTS = {"in": "in", "out": "out", "out_mid": "mid"}
A_MAX = max(M * K for (K, N), ms in SHAPES.values() for M in ms)
C_MAX = max(M * N for (K, N), ms in SHAPES.values() for M in ms)

EW_ENV = {"EW_EL": str(D), "EW_ROPE": "asr"}
bucket_key = fx.bucket_key


def program(shape: str, M: int) -> str:
    return f"{shape}_m{M}"


def plan(tokens: int = 1536) -> fx.ZPlan:
    pl = fx.new_plan(0, tokens, {"A": A_MAX, "C": C_MAX})
    pl.buffers["PARAMS"] = 0
    for shape, ((K, N), ms) in SHAPES.items():
        for M in ms:
            pl.ops.append({"set": "gemm", "stream": f"{shape}_m{M}",
                           "args": [("buf", "A", 0, M * K * 2), ("w", shape), ("buf", "C", 0, M * N * 2)],
                           "what": f"{shape} at {M} rows", "phase": program(shape, M)})
    # the placeholders a configuration needs (it holds the gemm, fa and ew sets): never run
    pl.ops.append({"set": "fa", "stream": "unused_attn", "args": [("buf", "A", 0, 0), ("buf", "A", 0, 0), ("buf", "A", 0, 0),
                                                                    ("buf", "C", 0, 0)], "what": "placeholder", "phase": "_unused"})
    pl.ops.append({"set": "ew", "stream": "unused_silu", "args": [("buf", "A", 0, 0), ("buf", "A", 0, 0), ("buf", "A", 0, 0),
                                                                    ("buf", "C", 0, 0), ("buf", "C", 0, 0)], "what": "placeholder",
                   "phase": "_unused"})
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    buffers = {k: v for k, v in pl.buffers.items() if v}
    progs = {}
    for o in pl.ops:
        if o["phase"] == "_unused":
            continue
        a, w, c = o["args"]
        progs[o["phase"]] = [[o["set"], o["stream"], [[a[1], a[2], a[3]], [f"w:{w[1]}", 0, 0], [c[1], c[2], c[3]]], {}]]
    return {"model": "granite", "rows": pl.tokens, "buffers": buffers, "programs": progs,
            "shapes": {s: {"K": K, "N": N, "M": list(ms)} for s, ((K, N), ms) in SHAPES.items()}}


def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    return {f"{s}_m{M}": dict(M=M, K=K, N=N, role=f"{s}, {M} rows") for s, ((K, N), ms) in SHAPES.items() for M in ms}


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """The GEMMs, and a placeholder attention and dit_ew stream (never run: a configuration holds the three sets)."""
    fa = {"unused_attn": dict(L=512, heads=2, kv_heads=2, causal=0, valid_len=0,
                              layout=dict(qkv_ld=768, k_col=256, v_col=512, o_ld=256), role="placeholder")}
    v = {"off": 0, "ld": D, "T": 512, "E": 1}
    ew = {"unused_silu": {"op": "silu", "a": v, "y": dict(v), "sizes": {"X": 512 * D, "B": D, "P": D, "Y": 512 * D, "Z": D}}}
    return {"gemm": gemm_streams(buckets), "fa": fa, "ew": ew}


def head_slots(sets: dict[str, dict]) -> dict:
    return {}


def head_values(buckets: list[int]) -> dict:
    return {}


def bundle(layout: str) -> dict:
    """model_bundle.json: the packed weights' table (slot -> shape, offset, bytes)."""
    import export_dit_kernels as xk  # noqa: E402
    slots, off = {}, 0

    def add(name, shape):
        nonlocal off
        (K, N), _ = SHAPES[shape]
        nb = K * N * 9 // 8
        slots[name] = {"shape": shape, "K": K, "N": N, "offset": off, "bytes": nb}
        off += nb + (-nb) % kp.ALIGN

    for name, shape in GLOBAL_SLOTS.items():
        add(name, shape)
    for j in range(LAYERS):
        for name, shape in LAYER_SLOTS.items():
            add(f"l{j}.{name}", shape)
    return {"format": "strixflow-granite-bundle-v1", "family": FAMILY, "layout": layout,
            "weight_format": xk.WEIGHT_FORMAT, "rows": list(ROWS), "layers": LAYERS, "hidden": D, "mlp": F,
            "conv": C2, "vocab": VOCAB, "features": FEAT, "slots": slots, "weight_bytes": off,
            "shapes": {s: {"K": K, "N": N, "M": list(ms)} for s, ((K, N), ms) in SHAPES.items()}}


def write_bundle(kernel_set: Path) -> Path:
    import export_dit_kernels as xk  # noqa: E402
    man = json.loads((kernel_set / "flex_kernels.json").read_text(encoding="utf-8"))
    buckets = sorted(int(b) for b in man["buckets"])
    layout = xk.layout_hash(bucket_streams(buckets))
    if man.get("family") != FAMILY or man.get("layout") != layout:
        raise SystemExit(f"{kernel_set} is not this module's {FAMILY} set (layout {man.get('layout')} / {layout})")
    f = kernel_set / "model_bundle.json"
    f.write_text(json.dumps(bundle(layout), indent=1), encoding="utf-8")
    return f


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--bundle":
        print(write_bundle(Path(sys.argv[2])))
        raise SystemExit(0)
    pl = plan()
    print(f"{fx.plan_line(pl)}: {len(pl.ops)} programs, {fx.streams_line(bucket_streams([1536]))}")

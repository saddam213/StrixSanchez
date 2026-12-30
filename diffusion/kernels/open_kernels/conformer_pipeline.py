r"""conformer_pipeline: the GEMMs of the Conformer speech recognizers on dit_gemm, one GEMM a dispatch, granite_pipeline.py's
scheme for the other encoders: the host (asr_cohere.cpp, asr_fastconformer.cpp) runs the front end, the subsampling, the
norms, the biases, the activations, the attention and the depthwise convolution, and calls a program of this set for each
Linear. audio.cpp's GGUF is the weights: the engine packs them at first load (asr_npu.cpp's slot GEMMs) into a cache
beside the file.

A family is one model size: its GEMM shapes (K padded to a multiple of 512, N to a multiple of 1024: dit_gemm's tiles;
the host reads the Linear's own outputs back and its inputs past the Linear's are zero), the rows each shape is built at,
and the slots (every Linear the host calls, "l<j>.<name>" for encoder layer j, and the model's others) with their shape.

  Cohere2-Nano-NPU2   Cohere Transcribe 2.0 Nano (audio.cpp's cohere_asr2): 24 layers at 768 (8 heads of 96, MLP 2304
                      a SwiGLU with gate | up as one GEMM, the convolution module's pointwise 1536 and 768), the bridge to
                      the decoder (768 -> 1024) and each decoder layer's cross keys | values (1024 -> 2048). A chunk is at
                      most 35 s = 438 frames after the subsampling: every GEMM at 512 rows.

Programs: "<shape>_m<M>", one op each: [gemm, stream, [["A", 0, M K 2], ["w:<slot>", 0, 0], ["C", 0, M N 2]], {}]; the
host binds the weight view of the slot it calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402


def _cohere_nano() -> dict:
    layers, decoder = 24, 4
    shapes = {
        "gu": ((1024, 5120), (512,)),        # feed_forward1 / 2 gate | up (768 -> 2 x 2304)
        "dn": ((2560, 1024), (512,)),        # feed_forward1 / 2 down (2304 -> 768)
        "qkv": ((1024, 3072), (512,)),       # q | k | v (768 -> 3 x 768)
        "sq": ((1024, 1024), (512,)),        # o_proj, pointwise_conv2 (768 -> 768), the bridge (768 -> 1024)
        "wide": ((1024, 2048), (512,)),      # pointwise_conv1 (768 -> 1536), the decoder's cross k | v (1024 -> 2048)
    }
    layer = {"ff1gu": "gu", "ff1d": "dn", "qkv": "qkv", "o": "sq", "pw1": "wide", "pw2": "sq", "ff2gu": "gu", "ff2d": "dn"}
    glob = {"bridge": "sq"}
    glob.update({f"d{j}.ckv": "wide" for j in range(decoder)})
    return dict(model="cohere", bucket=512, shapes=shapes, layer_slots=layer, global_slots=glob, layers=layers,
                info=dict(hidden=768, heads=8, mlp=2304, decoder_layers=decoder))


def _fastconformer(model: str, d: int, ff: int, layers: int, rows: tuple, pos_rows: tuple, proj_n: int) -> dict:
    """NeMo's FastConformer (Parakeet, Canary, Cohere 03-2026): per layer linear1 / linear2 of both feed forwards, q | k | v,
    the out and position projections, the convolution module's pointwise convolutions; "proj" the encoder's projection
    to the decoder. K and N padded to dit_gemm's 512 / 1024."""
    def up(v, m):
        return (v + m - 1) // m * m
    K, KF = up(d, 512), up(ff, 512)
    shapes = {
        "ffa": ((K, up(ff, 1024)), rows),
        "ffb": ((KF, up(d, 1024)), rows),
        "qkv": ((K, up(3 * d, 1024)), rows),
        "sq": ((K, up(d, 1024)), pos_rows),     # out, pos (2T - 1 rows), pointwise_conv2
        "pw1": ((K, up(2 * d, 1024)), rows),
        "proj": ((K, up(proj_n, 1024)), rows),
    }
    layer = {"ff1a": "ffa", "ff1b": "ffb", "qkv": "qkv", "o": "sq", "pos": "sq", "pw1": "pw1", "pw2": "sq", "ff2a": "ffa",
             "ff2b": "ffb"}
    return dict(model=model, bucket=max(pos_rows), shapes=shapes, layer_slots=layer, global_slots={"proj": "proj"},
                layers=layers, info=dict(hidden=d, mlp=ff))


FAMILIES = {"Cohere2-Nano-NPU2": _cohere_nano,
            # Parakeet TDT 0.6B v3: 24 layers at 1024, full context up to 1500 frames (the position projection's 2T - 1
            # rows in blocks of 1536), the joint's encoder projection 1024 -> 640
            "Parakeet-TDT-NPU2": lambda: _fastconformer("parakeet", 1024, 4096, 24, (512, 1024, 1536), (512, 1024, 1536), 640),
            # Canary 180M Flash: 17 layers at 512, chunks of 40 s (500 frames, positions 999 rows), the projection to the
            # decoder 512 -> 1024
            "Canary-180M-NPU2": lambda: _fastconformer("canary", 512, 2048, 17, (512,), (512, 1024), 1024),
            # Cohere Transcribe 03-2026: 48 layers at 1280, chunks of 35 s (438 frames, positions 875 rows), 1280 -> 1024
            "Cohere-Transcribe-NPU2": lambda: _fastconformer("cohere0326", 1280, 5120, 48, (512,), (512, 1024), 1024)}
EW_ENV = {"EW_EL": "1024", "EW_ROPE": "asr"}
EL = 1024
bucket_key = fx.bucket_key


def spec(family: str) -> dict:
    return FAMILIES[family]()


def program(shape: str, M: int) -> str:
    return f"{shape}_m{M}"


def plan(family: str, tokens: int | None = None) -> fx.ZPlan:
    s = spec(family)
    shapes = s["shapes"]
    a_max = max(M * K for (K, N), ms in shapes.values() for M in ms)
    c_max = max(M * N for (K, N), ms in shapes.values() for M in ms)
    pl = fx.new_plan(0, tokens or s["bucket"], {"A": a_max, "C": c_max})
    pl.buffers["PARAMS"] = 0
    for shape, ((K, N), ms) in shapes.items():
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


def schedule(family: str, pl: fx.ZPlan) -> dict:
    s = spec(family)
    buffers = {k: v for k, v in pl.buffers.items() if v}
    progs = {}
    for o in pl.ops:
        if o["phase"] == "_unused":
            continue
        a, w, c = o["args"]
        progs[o["phase"]] = [[o["set"], o["stream"], [[a[1], a[2], a[3]], [f"w:{w[1]}", 0, 0], [c[1], c[2], c[3]]], {}]]
    return {"model": s["model"], "rows": pl.tokens, "buffers": buffers, "programs": progs,
            "shapes": {n: {"K": K, "N": N, "M": list(ms)} for n, ((K, N), ms) in s["shapes"].items()}}


def bucket_streams(family: str, buckets: list[int]) -> dict:
    """The GEMMs, and a placeholder attention and dit_ew stream (never run: a configuration holds the three sets)."""
    s = spec(family)
    gemm = {f"{n}_m{M}": dict(M=M, K=K, N=N, role=f"{n}, {M} rows") for n, ((K, N), ms) in s["shapes"].items() for M in ms}
    fa = {"unused_attn": dict(L=512, heads=2, kv_heads=2, causal=0, valid_len=0,
                              layout=dict(qkv_ld=768, k_col=256, v_col=512, o_ld=256), role="placeholder")}
    v = {"off": 0, "ld": EL, "T": 512, "E": 1}
    ew = {"unused_silu": {"op": "silu", "a": v, "y": dict(v), "sizes": {"X": 512 * EL, "B": EL, "P": EL, "Y": 512 * EL, "Z": EL}}}
    return {"gemm": gemm, "fa": fa, "ew": ew}


def head_slots(sets: dict[str, dict]) -> dict:
    return {}


def head_values(buckets: list[int]) -> dict:
    return {}


def bundle(family: str, layout: str) -> dict:
    """model_bundle.json: the packed weights' table (slot -> shape, offset, bytes)."""
    import export_dit_kernels as xk  # noqa: E402
    s = spec(family)
    slots, off = {}, 0

    def add(name, shape):
        nonlocal off
        (K, N), _ = s["shapes"][shape]
        nb = K * N * 9 // 8
        slots[name] = {"shape": shape, "K": K, "N": N, "offset": off, "bytes": nb}
        off += nb + (-nb) % kp.ALIGN

    for name, shape in s["global_slots"].items():
        add(name, shape)
    for j in range(s["layers"]):
        for name, shape in s["layer_slots"].items():
            add(f"l{j}.{name}", shape)
    return {"format": "strixflow-conformer-bundle-v1", "family": family, "model": s["model"], "layout": layout,
            "weight_format": xk.WEIGHT_FORMAT, "layers": s["layers"], **s["info"], "slots": slots, "weight_bytes": off,
            "shapes": {n: {"K": K, "N": N, "M": list(ms)} for n, ((K, N), ms) in s["shapes"].items()}}


def write_bundle(family: str, kernel_set: Path) -> Path:
    import export_dit_kernels as xk  # noqa: E402
    man = json.loads((kernel_set / "flex_kernels.json").read_text(encoding="utf-8"))
    buckets = sorted(int(b) for b in man["buckets"])
    layout = xk.layout_hash(bucket_streams(family, buckets))
    if man.get("family") != family or man.get("layout") != layout:
        raise SystemExit(f"{kernel_set} is not this module's {family} set (layout {man.get('layout')} / {layout})")
    f = kernel_set / "model_bundle.json"
    f.write_text(json.dumps(bundle(family, layout), indent=1), encoding="utf-8")
    return f


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--bundle":
        print(write_bundle(sys.argv[2], Path(sys.argv[3])))
        raise SystemExit(0)
    for fam in FAMILIES:
        pl = plan(fam)
        print(f"{fam}: {fx.plan_line(pl)}: {len(pl.ops)} programs, {fx.streams_line(bucket_streams(fam, [spec(fam)['bucket']]))}")

r"""acemusic_dit_pipeline: the GEMMs of the flow transformer of ACE Music V1 Flash (audio.cpp's ace_music, its denoiser) on
dit_gemm. audio.cpp's GGUF is the weights: the engine packs them at first load (music_acemusic_dit_npu.cpp, the C++ counterpart
of layer_weights) into a cache beside the file; the schedule and model_bundle.json come from the library (this module writes them
into the kernel set). ACE Music's decoder has a kernel set of its own (acemusic_pipeline.py).

An evaluation runs 24 layers of 2048 over R rows [prompt | lyrics | null vocal | time | audio frames], at most 512 + 2048 + 2 +
768. The layers' token mixers are a Gated DeltaNet (a causal convolution of 4 rows and a recurrence over the rows, in either
direction) or, every 4th layer, a gated attention over all rows: both stay on the CPU in fp32 (music_acemusic_mixers.hpp:
0.1 s of an evaluation's 2.75 s), so does the refiner of the last 6 layers. The products of a layer are the NPU's:
    n = RMSNorm(x) (1 + w_in);       wide = [q | k | v | z] n  (DeltaNet, 8192)  or  [q, gate by head | k | v] n  (attention, 5120)
    x += out mix(wide, n)            the CPU's: mix, and a | b of the DeltaNet (32 values a row, from n)
    m = RMSNorm(x) (1 + w_post);     x += down(silu(gate m) * up m)                                                 eps 1e-6

The residual stream and the norms are the CPU's too, in fp32. With dit_ew's res_ln_mod a layer would be one round trip instead
of three, but its bf16 stream is rounded three times a layer: the replay of a song's last evaluation had a velocity cosine of
0.99933 against the CPU's so, and 0.99961 with an fp32 stream (the first evaluation: 0.99992 and 0.99996). dit_gemm's own
SwiGLU epilogue, on aie2p's tanh, took it to 0.99917 on the device; with DG_EPI=silu the device gave 0.99960 and 0.99997. The
rest was spread over the four GEMMs and the 24 layers alike (bfp16 operands, sums rounded to bf16 every 64 of K), and it is no
noise: a layer rounds alike in every evaluation, so the errors of a window's 16 add up. A 30 s song was 18.9 dB from the CPU
path's, its latents 30.0 dB, while an error of the size of the Q8_0 file's rounding moves them by 36.5 dB (in torch, fp32).
So the set is built DG_FINE=1 (activations in two bfp16 terms, sums in fp32): 0.99989 and 0.99998, latents 35.2 dB, the song
26.7 dB; an evaluation takes 1.35 times as long. What is left is the weights' one bfp16 term, as large as the file's own rounding.

Rows do not see each other on the NPU, so a window needs no mask: it runs in the smallest row count of ROWS that holds it, the
rows past it zero. One bucket holds every row count's streams ("m<rows>_...").

Buffers (M rows, bf16; the engine makes them for the row count it uses):
    Zn    [M, 2048]    the normed rows, written by the host
    W     [M, 8192]    the wide rows (an attention's are 5120 apart), read by the host
    MIX   [M, 2048]    what the mixer gives, written by the host
    AO    [M, 2048]    out's and down's output, read by the host
    FF    [M, 12288]   gate | up with the SwiGLU epilogue (the first 64 of every 128 columns), the device's alone

Programs ("w:<name>": the layer's weight), three round trips a layer:
    m<M>_delta, m<M>_full    Zn -> W, by the layer's kind
    m<M>_out                 MIX -> AO
    m<M>_mlp                 Zn -> gate | up -> down -> AO
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "ACEMusic-DiT-NPU2"
ROWS = tuple(range(512, 3584 + 1, 512))      # the row counts: up to the most a window has (3330)
DEFAULT_BUCKETS = (ROWS[-1],)

EL = 2048                                    # the hidden size
MLP = 6144
LAYERS, INTERVAL = 24, 4                     # every 4th layer is an attention
KINDS = {"delta": 8192, "full": 5120}        # a kind's wide rows
NORM_EPS = 1e-6
EW_EL = 1024                                 # of the dit_ew a configuration holds and nothing here runs: the speech recognizers'
EW_ENV = {"EW_EL": str(EW_EL), "EW_ROPE": "asr"}
GEMM_EPI = "silu"                            # dit_gemm's epilogue (DG_EPI): SwiGLU without aie2p's tanh
GEMM_FINE = True                             # dit_gemm's activations in two bfp16 terms, its sums in fp32 (DG_FINE)
PREFIX = "dit/model.transformer.layers."

bucket_key = fx.bucket_key


def kind(layer: int) -> str:
    return "full" if (layer + 1) % INTERVAL == 0 else "delta"


# ---------------------------------------------------------------------------- weights

def weight_specs(k: str) -> dict[str, tuple[int, int]]:
    """{a layer's packed weight: (K, N)}"""
    return {"in": (EL, KINDS[k]), "out": (EL, EL), "ffin": (EL, 2 * MLP), "ffout": (MLP, EL)}


def layer_weights(get, layer: int) -> dict[str, np.ndarray]:
    """A layer's weights as float32 [K, N] from get(name) (the GGUF's tensors, [out, in]); gate | up interleaved 64 | 64
    (dit_gemm's SwiGLU epilogue)."""
    p = f"{PREFIX}{layer}."
    a, names, out = (("self_attn.", ("q_proj", "k_proj", "v_proj"), "o_proj") if kind(layer) == "full" else
                     ("linear_attn.", ("in_proj_qkv", "in_proj_z"), "out_proj"))
    w = {"in": np.concatenate([get(f"{p}{a}{n}.weight") for n in names]).T, "out": get(f"{p}{a}{out}.weight").T,
         "ffin": kp._pack().interleave_swiglu(np.concatenate([get(p + "mlp.gate_proj.weight"), get(p + "mlp.up_proj.weight")]).T),
         "ffout": get(p + "mlp.down_proj.weight").T}
    specs = weight_specs(kind(layer))
    assert all(w[n].shape == s for n, s in specs.items()), {n: v.shape for n, v in w.items()}
    return {n: np.ascontiguousarray(v, np.float32) for n, v in w.items()}


def layer_table(k: str) -> tuple[dict[str, tuple[int, int, int, int]], int]:
    """{weight: (K, N, byte offset in the layer, bytes)}, a layer's bytes."""
    table, off = {}, 0
    for name, (K, N) in weight_specs(k).items():
        nb = K * N * 9 // 8
        table[name] = (K, N, off, nb)
        off += nb + (-nb) % kp.ALIGN
    return table, off


# ---------------------------------------------------------------------------- schedule

ROW_ELEMENTS = {"Zn": EL, "W": max(KINDS.values()), "MIX": EL, "AO": EL, "FF": 2 * MLP}


def plan(tokens: int = DEFAULT_BUCKETS[0]) -> fx.ZPlan:
    """The bucket: the programs of every row count up to `tokens`. The engine replays them per layer, with the layer's weights
    ("w", name)."""
    pl = fx.new_plan(0, tokens, {n: tokens * e for n, e in ROW_ELEMENTS.items()})
    pl.buffers["PARAMS"] = 0

    def op(program, kset, stream, args, what):
        pl.ops.append({"set": kset, "stream": stream, "args": args, "what": what, "phase": program})

    for M in (m for m in ROWS if m <= tokens):
        Zn, MIX, AO, FF = (("buf", n, 0, M * ROW_ELEMENTS[n] * 2) for n in ("Zn", "MIX", "AO", "FF"))
        for k, wide in KINDS.items():
            op(f"m{M}_{k}", "gemm", f"m{M}_{k}", [Zn, ("w", "in"), ("buf", "W", 0, M * wide * 2)], "the wide rows")
        op(f"m{M}_out", "gemm", f"m{M}_out", [MIX, ("w", "out"), AO], "out")
        op(f"m{M}_mlp", "gemm", f"m{M}_ffin", [Zn, ("w", "ffin"), FF], "gate | up (SwiGLU)")
        op(f"m{M}_mlp", "gemm", f"m{M}_ffout", [FF, ("w", "ffout"), AO], "down")
    # the placeholders a configuration needs (it holds the gemm, fa and ew sets): never run
    Zn, AO = ("buf", "Zn", 0, 0), ("buf", "AO", 0, 0)
    op("_unused", "fa", "unused_attn", [Zn, Zn, Zn, AO], "placeholder")
    op("_unused", "ew", "unused_silu", [Zn, Zn, Zn, AO, AO], "placeholder")
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """{"rows": [...], "row_elements": {buffer: values a row}, "programs": {name: [...]}}: an op is [set, stream, [arg...]]; an
    arg is [buffer, byte offset, bytes] or ["w:<name>", 0, 0] (the layer's weight)."""
    def arg(ref):
        return [ref[1], ref[2], ref[3]] if ref[0] == "buf" else [f"{ref[0]}:{ref[1]}", 0, 0]

    progs = {}
    for o in pl.ops:
        if o["phase"] != "_unused":
            progs.setdefault(o["phase"], []).append([o["set"], o["stream"], [arg(r) for r in o["args"]]])
    return {"model": "acemusic_dit", "tokens": pl.tokens, "rows": [m for m in ROWS if m <= pl.tokens], "row_elements": ROW_ELEMENTS,
            "programs": progs}


# ---------------------------------------------------------------------------- streams

def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """The GEMMs, and a placeholder attention and dit_ew stream (never run: a configuration holds the three sets)."""
    gemm = {}
    for M in (m for m in ROWS if m <= max(buckets)):
        for k, wide in KINDS.items():
            gemm[f"m{M}_{k}"] = dict(M=M, K=EL, N=wide, role=f"wide rows of a {k} layer, {M} rows")
        gemm[f"m{M}_out"] = dict(M=M, K=EL, N=EL, role=f"out, {M} rows")
        gemm[f"m{M}_ffin"] = dict(M=M, K=EL, N=2 * MLP, layout={"epi": {"first_cb": 0}}, role=f"mlp gate|up, {M} rows")
        gemm[f"m{M}_ffout"] = dict(M=M, K=MLP, N=EL, layout={"a_gather": True}, role=f"mlp down, {M} rows")
    fa = {"unused_attn": dict(L=512, heads=2, kv_heads=2, causal=0, valid_len=0,
                              layout=dict(qkv_ld=768, k_col=256, v_col=512, o_ld=256), role="placeholder")}
    v = {"off": 0, "ld": EW_EL, "T": 512, "E": 1}
    ew = {"unused_silu": {"op": "silu", "a": v, "y": dict(v), "sizes": {"X": 512 * EW_EL, "B": EW_EL, "P": EW_EL, "Y": 512 * EW_EL, "Z": EW_EL}}}
    return {"gemm": gemm, "fa": fa, "ew": ew}


def head_slots(sets: dict[str, dict]) -> dict:
    return {}


def head_values(buckets: list[int]) -> dict:
    return {}


# ---------------------------------------------------------------------------- the bundle the kernel set carries

def bundle(layout: str) -> dict:
    """model_bundle.json: what the engine packs (the layers one after the other in one file) and the shapes it checks a GGUF
    against."""
    import export_dit_kernels as xk  # noqa: E402
    tables = {k: layer_table(k) for k in KINDS}
    layers, at = [], 0
    for layer in range(LAYERS):
        layers.append({"kind": kind(layer), "offset": at})
        at += tables[kind(layer)][1]
    return {
        "format": "strixflow-acemusic-dit-bundle-v1", "family": FAMILY, "layout": layout, "weight_format": xk.WEIGHT_FORMAT,
        "rows": list(ROWS), "hidden": EL, "mlp": MLP, "eps": NORM_EPS, "align": kp.ALIGN,
        "kinds": {k: {"wide": KINDS[k], "bytes": nb,
                      "weights": {n: {"K": K, "N": N, "offset": o, "bytes": b} for n, (K, N, o, b) in table.items()}}
                  for k, (table, nb) in tables.items()},
        "layers": layers, "weight_bytes": at,
    }


def write_bundle(kernel_set: Path) -> Path:
    """Writes model_bundle.json into a built kernel set (whose layout must be this module's)."""
    import export_dit_kernels as xk  # noqa: E402
    man = json.loads((kernel_set / "flex_kernels.json").read_text(encoding="utf-8"))
    buckets = sorted(int(b) for b in man["buckets"])
    layout = xk.layout_hash(bucket_streams(buckets))
    if man.get("family") != FAMILY or man.get("layout") != layout or buckets != list(DEFAULT_BUCKETS):
        raise SystemExit(f"{kernel_set} is not this module's {FAMILY} set (layout {man.get('layout')} / {layout})")
    f = kernel_set / "model_bundle.json"
    f.write_text(json.dumps(bundle(layout), indent=1), encoding="utf-8")
    return f


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--bundle":
        print(write_bundle(Path(sys.argv[2])))
        raise SystemExit(0)
    pl = plan()
    sets = bucket_streams(list(DEFAULT_BUCKETS))
    print(fx.streams_line(sets))
    by = {}
    for o in pl.ops:
        by.setdefault(o["phase"], []).append(o)
    replay = [o for layer in range(LAYERS) for p in (kind(layer), "out", "mlp") for o in by[f"m1024_{p}"]]
    macs = sum(s["M"] * s["K"] * s["N"] for o in replay for s in (sets["gemm"][o["stream"]],))
    print(f"an evaluation at 1024 rows: {len(replay)} dispatches in {3 * LAYERS} programs, {macs / 1e12:.2f} TMAC")
    print(f"weights {bundle('-')['weight_bytes']} bytes")

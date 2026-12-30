r"""yue2_pipeline: YuE2 3B's acoustic flow (the NAR, m-a-p's mixture of transformers as audio.cpp's yue2 runs it) on
the NPU, on the kernel sets acestep_pipeline.py runs on (dit_gemm, dit_fa, dit_ew built EW_EL=2048 EW_ROPE=acestep: the
NAR's layer is ACE-Step's self attention block at the same sizes). audio.cpp's GGUF is the weights: the engine packs
them at first load (music_yue2_npu.cpp, the C++ counterpart of layer_weights and fill_params) into a cache beside the
file; the schedules and model_bundle.json come from the library (this module writes them into the kernel set,
pack-kernels.ps1 ships them). The language model (the AR), the flow's sampling, the projections in and out (vae2llm,
the time embedding, latent_pos_embed, llm2vae) and the VAE run on the CPU (music_yue2.cpp): this module plans the NAR's
28 layers only.

The layer (Qwen3's with the nar_ weights), hidden 2048, RMSNorm eps 1e-6:
    x += o(attn(RoPE(q_norm(q h)), RoPE(k_norm(k h)), v h)),  h = RMSNorm(x) w_in      16 q heads, 8 kv heads of 128
    x += down(silu(gate n) * up n),  n = RMSNorm(x) w_post                              MLP 6144
The rows see each other and every key of the AR's context: the attention's keys are [the context's P rows | the
bucket's own], bidirectional. RoPE: rotate-half over the whole head (pairs i, i + 64), theta 1e6. The CPU runs the
rows at positions P + r (after the context); here they are at r (dit_ew's tok0 0 + row) and the host turns the
context's keys (the AR's cache, rotated at their positions j) back by P once per song, so every score sees the
position difference P + r - j as on the CPU.

Buffers of a bucket of M rows (a multiple of 512; the song's frames + 2 rows):
    X, Zn, AO [M, 2048]   the residual stream, the normed rows, the projections' outputs
    Q, O      [M, 2048]   the queries, the attention's output
    FF        [M, 12288]  gate | up with the SwiGLU epilogue (the first 64 of every 128 columns)
    KV        [LK, 2048]  per layer ("per_layer": the engine binds layer j's own buffer): [k | v] of the context in rows
                          [0, P) (written by the host once per song) and the bucket's rows' from row P (the kv GEMM
                          and the qk op write them through views the engine shifts by P rows: "shift" "p")
LK = keys(M) = 2 M + 1536 rows: a song fits a bucket when its rows R <= M, P + M <= LK and P + R is in the bucket's
range of valid-length heads (valid_range: the heads are most of a configuration's ELF, and the time to open it grows
faster than their count).

Per evaluation, in dispatch order ("programs" of the schedule):
    first   ln: X -> Zn (layer 0's input norm)
    layer   (once per layer, weights l<j>.*, parameters of layer j, KV of layer j) q; k|v (into KV at row P); q / k
            norm + RoPE (q heads; k heads, v copied); attention (queries Q, keys KV [0, P + R): a head); o; residual
            + post norm; gate|up (SwiGLU epilogue); down; residual + the next layer's input norm (the last layer's:
            model.norm) -> Zn
The host writes X (bf16) before an evaluation and reads Zn's rows of the frames after it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "YuE2-NPU2"
# a bucket is a song's NAR rows (latent frames + 2, 25 a second): 8192 holds 327 s
DEFAULT_BUCKETS = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192)

# ---------------------------------------------------------------------------- shape

H = 2048                                     # hidden = dit_ew's row element
EL = H
HEADS, KV_HEADS, HD = 16, 8, 128
Q, KV = HEADS * HD, KV_HEADS * HD            # 2048, 1024
KV_LD = 2 * KV                               # a KV row [k 1024 | v 1024]
MLP = 6144
MLP_LD = MLP
N_LAYERS = 28
NORM_EPS = 1e-6
ROPE_THETA = 1e6
QK_PAR = 2                                   # a qk run: wq | wk and the RoPE tables (acestep_qk_params)
NORM_PAR = 2                                 # a norm run: shift | scale
PREFIX_SLACK = 1536                          # LK - 2 M: the context rows past the song's own frames a bucket holds

EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "acestep"}
# dit_gemm's finer products (HeartMuLa's and ACE Music's: "silu" and True) are left out here: every product came out 5 to 7 dB
# nearer to the exact one, an evaluation only 3 dB, because the residual stream and the attention are bf16
GEMM_EPI = ""                                # dit_gemm's epilogue (DG_EPI): the plain SwiGLU
GEMM_FINE = False                            # dit_gemm's activations in two bfp16 terms, its sums in fp32 (DG_FINE)
VT_BASE = 13                                 # dit_fa: the valid length, a head
HEAD_VALUES = {"keys": "P + R, the context's rows and the song's"}


def keys(M: int) -> int:
    """The attention's key rows of bucket M (a multiple of dit_fa's 64)."""
    return 2 * M + PREFIX_SLACK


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
    return {"q": (H, Q), "kv": (H, KV_LD), "o": (Q, H), "ffin": (H, 2 * MLP_LD), "ffout": (MLP_LD, H)}


def layer_weights(get, j: int, prefix: str = "model_weights/model.layers.", nar: bool = True) -> dict[str, np.ndarray]:
    """Layer j's packed weights as float32 [K, N] from get(name) (the GGUF's tensors in PyTorch shapes): q, k | v, o,
    gate | up interleaved 64 | 64 (dit_gemm's SwiGLU epilogue), down. nar: the NAR's weights (nar_*), else the AR's."""
    p = f"{prefix}{j}."
    a, m = ("nar_self_attn.", "nar_mlp.") if nar else ("self_attn.", "mlp.")
    q = get(p + a + "q_proj.weight").T
    kv = np.concatenate([get(p + a + "k_proj.weight"), get(p + a + "v_proj.weight")]).T
    o = get(p + a + "o_proj.weight").T
    sw = kp._pack().interleave_swiglu
    ffin = sw(np.concatenate([get(p + m + "gate_proj.weight"), get(p + m + "up_proj.weight")]).T)
    ffout = get(p + m + "down_proj.weight").T
    return {"q": np.ascontiguousarray(q, np.float32), "kv": np.ascontiguousarray(kv, np.float32),
            "o": np.ascontiguousarray(o, np.float32), "ffin": np.ascontiguousarray(ffin, np.float32),
            "ffout": np.ascontiguousarray(ffout, np.float32)}


# ---------------------------------------------------------------------------- parameters

LAYER_RUNS = (("in", NORM_PAR), ("post", NORM_PAR), ("qk", QK_PAR))


def param_slots() -> list[tuple[str, int]]:
    """Every layer's runs (input norm, post norm, the qk run), then the final norm's."""
    slots = [(f"{n}{j}", k + 2) for j in range(N_LAYERS) for n, k in LAYER_RUNS]
    return slots + [("fin", NORM_PAR + 2)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def norm_params(w) -> np.ndarray:
    """A norm run's vectors: shift 0, scale w."""
    out = np.zeros(NORM_PAR * EL, dtype=bfloat16)
    out[EL:EL + w.size] = bf(w)
    return out


def fill_params(get, prefix: str = "model_weights/model.layers.", norm: str = "model_weights/model.norm.weight",
                nar: bool = True) -> np.ndarray:
    """PARAMS (bf16): per layer its input and post norms (shift 0, scale w), the qk run (wq, wk and the RoPE tables:
    acestep_qk_params), then the final norm."""
    ewp = fx.ew_params(EL)
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    a = "nar_self_attn." if nar else "self_attn."
    for j in range(N_LAYERS):
        p = f"{prefix}{j}."
        put(f"in{j}", norm_params(get(p + ("nar_input_layernorm.weight" if nar else "input_layernorm.weight"))))
        put(f"post{j}", norm_params(get(p + ("nar_pre_mlp_layernorm.weight" if nar else "post_attention_layernorm.weight"))))
        put(f"qk{j}", ewp.acestep_qk_params(get(p + a + "q_norm.weight"), get(p + a + "k_norm.weight")))
    put("fin", norm_params(get(norm)))
    return out


# ---------------------------------------------------------------------------- schedule

def plan(tokens: int = 1024) -> fx.ZPlan:
    """A bucket of `tokens` rows: the first op and one layer's ops (the engine replays the layer program per layer,
    with that layer's weights, parameter runs and KV buffer). Weight args ("w", name) are a layer's; parameter args
    ("p", run) are "in" / "post" / "qk" of the layer or "next" (the next layer's "in", the last layer's "fin")."""
    M = tokens
    LK = keys(M)
    pl = fx.new_plan(0, M, {"X": M * H, "Zn": M * H, "Q": M * Q, "KV": LK * KV_LD, "O": M * Q, "AO": M * H,
                            "FF": M * 2 * MLP_LD, "DUMMY": EL})
    pl.params, pl.buffers["PARAMS"] = param_table()
    pl.meta["per_layer"] = ["KV"]
    pl.meta["keys"] = LK
    rec = fx.Recorder(pl)
    whole = rec.whole
    X, Zn, Qb, KVb, O, AO, FF = (whole(n) for n in ("X", "Zn", "Q", "KV", "O", "AO", "FF"))
    D = rec.D
    kv_rows = ("buf", "KV", 0, M * KV_LD * 2)          # the bucket's own rows: shifted by P per song

    def ew(stream, a, b, p, y, z, what, **extra):
        o = {"set": "ew", "stream": stream, "args": [a, b or D, ("p", p), y, z or D], "what": what, "phase": rec.phase}
        o.update(extra)
        pl.ops.append(o)

    def gemm(stream, a, w, c, what, **extra):
        o = {"set": "gemm", "stream": stream, "args": [a, ("w", w), c], "what": what, "phase": rec.phase}
        o.update(extra)
        pl.ops.append(o)

    rec.phase = "first"
    ew(f"m{M}_ln", X, None, "in", Zn, None, "l0 input norm")
    rec.phase = "layer"
    gemm(f"m{M}_sq", Zn, "q", Qb, "q")
    gemm(f"m{M}_sq", Zn, "kv", kv_rows, "k|v (rows from P)", shift=["", "", "p"])
    ew(f"m{M}_qk", Qb, kv_rows, "qk", Qb, kv_rows, "q / k norm + rope (q heads; k heads, v copied)",
       shift=["", "p", "", "", "p"])
    pl.ops.append({"set": "fa", "stream": f"m{M}_attn", "args": [Qb, KVb, KVb, O],
                   "what": "attention over [context | rows]", "phase": "layer", "heads": {"vl": "keys"}})
    gemm(f"m{M}_sq", O, "o", AO, "o")
    ew(f"m{M}_res", X, AO, "post", Zn, X, "residual + post norm")
    gemm(f"m{M}_ffin", Zn, "ffin", FF, "gate|up (SwiGLU)")
    gemm(f"m{M}_ffout", FF, "ffout", AO, "down")
    ew(f"m{M}_res", X, AO, "next", Zn, X, "residual + the next input norm")
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """{"programs": {"first": [...], "layer": [...]}}: an op is [set, stream, [arg...], extras]; an arg is [buffer,
    byte offset, bytes], ["w:<name>", 0, 0] (the layer's weight) or ["p:<run>", 0, 0] (a parameter run, see plan);
    extras {"heads": {slot: value name}, "shift": [per arg: "p" (row P, the context's rows) or ""]}. A buffer in
    "per_layer" is one buffer a layer."""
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
    return {"model": "yue2", "rows": M, "keys": pl.meta["keys"], "buffers": buffers, "per_layer": pl.meta["per_layer"],
            "row_bytes": {"X": H * 2, "Zn": H * 2, "Q": Q * 2, "KV": KV_LD * 2, "O": Q * 2},
            "input": "X", "output": "Zn", "programs": progs, "head_values": HEAD_VALUES}


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        out[f"m{M}_sq"] = dict(M=M, K=H, N=Q, role=f"q, k|v and o (2048 x 2048), {M} rows")
        out[f"m{M}_ffin"] = dict(M=M, K=H, N=2 * MLP_LD, layout={"epi": {"first_cb": 0}}, role=f"gate|up, {M} rows")
        out[f"m{M}_ffout"] = dict(M=M, K=MLP_LD, N=H, layout={"a_gather": True}, role=f"down, {M} rows")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        lay = dict(qkv_ld=Q, q_ld=Q, k_ld=KV_LD, v_ld=KV_LD, k_col=0, v_col=KV, o_ld=Q)
        out[f"m{M}_attn"] = dict(L=M, heads=HEADS, kv_heads=KV_HEADS, causal=0, valid_len=VT_BASE, lk=keys(M),
                                 layout=lay, role="bidirectional attention over [context | rows] (keys < the valid length)")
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

    def qk(T):
        # A = Q's rows (16 q heads, wq), B = the rows' [k 8 heads (wk) | v copied] in KV, both in place
        return {"op": "qk", "rope": "acestep", "a": view(T, Q), "b": view(T, KV_LD), "y": view(T, Q),
                "z": view(T, KV_LD), "p_off": el, "n_par": QK_PAR, "tok0": 0, "heads": HEADS, "b_q_heads": 0,
                "b_k_heads": KV_HEADS,
                "sizes": {"X": T * Q, "B": T * KV_LD, "Y": T * Q, "Z": T * KV_LD, "P": (QK_PAR + 2) * el}}

    out = {}
    for M in buckets:
        out[f"m{M}_ln"], out[f"m{M}_res"], out[f"m{M}_qk"] = ln(M), res(M), qk(M)
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    return fx.head_slots(sets)


def valid_range(buckets: list[int]) -> dict[int, tuple[int, int]]:
    """{M: (the fewest, the most keys P + R a song in bucket M runs with)}. The context holds the song's codes (P > R),
    and a bucket takes the songs past the one below (R > its M - 2), so P + R > 2 (M below) - 3; the smallest bucket
    takes every song. A song whose keys fall below its bucket's range (a long context with a short song) runs on the
    CPU: the engine checks the range (model_bundle.json "valid")."""
    out, below = {}, 0
    for M in sorted(buckets):
        out[M] = (1 if below == 0 else 2 * below - 3, keys(M))
        below = M
    return out


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    """vl: the keys P + R of a song in bucket M (valid_range)."""
    return {"vl": {M: list(range(lo, hi + 1)) for M, (lo, hi) in valid_range(buckets).items()}}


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
        "format": "strixflow-yue2-bundle-v1", "family": FAMILY, "layout": layout,
        "weight_format": xk.WEIGHT_FORMAT, "buckets": sorted(buckets), "keys": {str(M): keys(M) for M in sorted(buckets)},
        "valid": {str(M): list(r) for M, r in valid_range(buckets).items()},
        "hidden": H, "heads": HEADS, "kv_heads": KV_HEADS, "head_dim": HD, "mlp": MLP, "kv_ld": KV_LD,
        "layers": N_LAYERS, "eps": NORM_EPS, "theta": ROPE_THETA,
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
        print(f"{fx.plan_line(pl)}, {len(pl.ops)} ops ({len(pl.ops) - 1} a layer), keys {keys(M)}")
        print(fx.streams_line(bucket_streams([M])))

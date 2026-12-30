r"""heartmula_pipeline: the flow transformer of HeartMuLa's codec (HeartCodec's flow_matching.estimator as audio.cpp's
heartmula runs it) on the NPU, on dit_gemm built DG_EPI=silu DG_FINE=1 (its finer products: the errors of ten evaluations
add up), dit_fa and dit_ew built EW_EL=3072 EW_ROPE=heartmula. audio.cpp's GGUF is the weights: the engine packs them at
first load (music_heartmula_npu.cpp, the C++ counterpart of block_weights and fill_params) into a cache beside the file;
the schedule and model_bundle.json come from the library (this module writes them into the kernel set, pack-kernels.ps1
ships them). The language model, the flow's sampling, the projections in, between and out (a convolution of 3 taps and a
Linear each), the time embeddings, the final modulations and the scalar decoder run on the CPU (music_heartmula.cpp):
this module plans the two stacks of blocks only.

A velocity estimate runs two sequences (the unconditional one first) of 744 frames, a chunk of 29.76 s at 25 a second
(always: a shorter song is repeated to it), through two stacks:
    a   24 blocks at 1536: 24 heads of 64, MLP 4096
    b    6 blocks at 3072: 24 heads of 128, MLP 8192
The block, both stacks', without biases and without q / k norms; its six modulation vectors are the stack's of the step
(AdaLN single) plus the block's own table:
    x += gate_msa o(attn(RoPE(q h), RoPE(k h), v h)),  h = RMSNorm(x) w_attn (1 + scale_msa) + shift_msa      bidirectional
    x += gate_mlp down(silu(gate n) * up n),           n = RMSNorm(x) w_mlp (1 + scale_mlp) + shift_mlp       eps 1e-6
RoPE: the adjacent dims (2 i, 2 i + 1) of a head of hd by pos 10000^(-2 i / hd).

Rows: one bucket of 1536 holds both sequences, the first at rows [0, 744), the second at [768, 1512) (the attention's
keys come in 64s: 744 of its 768 are read, a built-in valid length). A layer runs one attention op twice, over the rows
from 0 and from 768 (views the schedule holds): a pass is 512 query rows, so each covers 1024, and the second overwrites
the first's rows from 768. The RoPE's positions are the rows: the second sequence's are 768 on, which the attention does
not see (its scores depend on the difference of two positions).

Both stacks run in rows of 3072 (one core program and one configuration for both widths): stack a's residual stream is
the first 1536 columns, the rest zero ("W"). Heads sit in slots of 128 (dit_fa's): q and k have the model's dim 2 i in
slot dim i and 2 i + 1 in 64 + i (dit_ew's pairs), v its dims in order, a head of 64's other dims zero. dit_fa scales the
scores by 1 / sqrt(128): the q weights of heads of 64 are times sqrt(2). The projection after the attention reads heads
of 64 gathered (the first 64 of every 128 columns).

Buffers (M = 1536 rows):
    X, Zn, AO [M, 3072]     the residual stream, the normed and modulated rows, the projections' outputs
    QKV       [1792, 9216]  q | k | v (1792 = 768 + 1024: the second attention's query rows)
    O         [1792, 3072]  the attention's output
    FF        [M, 16384]    gate | up with the SwiGLU epilogue (the first 64 of every 128 columns); stack a's rows are 8192
    PARAMS                  the runs of param_slots: a qk run a stack (the RoPE's tables), and the runs of an evaluation's
                            modulation, which the host writes before each (fill_params)

Per evaluation, in dispatch order ("programs" of the schedule):
    <s>_first   ln: X -> Zn (block 0's attention norm)
    <s>_block   (once per block, weights and "mid" / "end" runs of the block) q|k|v; RoPE; attention twice; o; residual
                (gate_msa) + the MLP's norm; gate|up (SwiGLU epilogue); down; residual (gate_mlp) + the next block's norm
                (the last block's is not read)
The host writes X (bf16) before a stack and reads X after it: the final norm is a LayerNorm in fp32 on the CPU.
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

FAMILY = "HeartMuLa-NPU2"
DEFAULT_BUCKETS = (1536,)

# ---------------------------------------------------------------------------- shape

EL = 3072                                    # dit_ew's row element: a row of either stack
HEADS, HD = 24, 128                          # both stacks' heads, dit_fa's slots
QKV_LD = 3 * EL                              # a QKV row [q | k | v], 24 slots of 128 each
K_COL, V_COL = EL, 2 * EL
FRAMES = 744                                 # a chunk's latent frames: a sequence's rows
SEQUENCES = 2
SEQ_ROWS = 768                               # rows from one sequence to the next: FRAMES to dit_fa's 64 keys
Q_ROWS = 1024                                # an attention op's query rows (a multiple of 512)
A_ROWS = (SEQUENCES - 1) * SEQ_ROWS + Q_ROWS   # the rows of QKV and O
NORM_EPS = 1e-6
ROPE_THETA = 10000.0
QK_PAR, LN_PAR, RES_PAR = 2, 2, 3            # a run's elements: the RoPE tables; shift | scale; gate | shift | scale

EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "heartmula"}
GEMM_EPI = "silu"                            # dit_gemm's epilogue (DG_EPI): SwiGLU without aie2p's tanh
GEMM_FINE = True                             # dit_gemm's activations in two bfp16 terms, its sums in fp32 (DG_FINE)

ESTIMATOR = "codec_weights/flow_matching.estimator."


class Stack:
    """One of the two stacks of blocks: its sizes and where its weights and parameter runs are."""

    def __init__(self, name: str, prefix: str, width: int, mlp: int, blocks: int):
        self.name, self.prefix, self.width, self.mlp, self.blocks = name, prefix, width, mlp, blocks
        self.head_dim = width // HEADS
        self.out = -(-width // 1024) * 1024  # the width o and down write: dit_gemm's N % 1024
        assert self.head_dim in (64, 128)

    def weight_specs(self) -> dict[str, tuple[int, int]]:
        """{a block's packed weight: (K, N)}: the same for every block of the stack."""
        return {"qkv": (self.width, QKV_LD), "o": (self.width, self.out), "ffin": (self.width, 2 * self.mlp),
                "ffout": (self.mlp, self.out)}


STACKS = (Stack("a", "transformer_blocks.", 1536, 4096, 24), Stack("b", "transformer_blocks_2.", 3072, 8192, 6))
FF_LD = 2 * max(s.mlp for s in STACKS)

bucket_key = fx.bucket_key
bf = fx.bf


# ---------------------------------------------------------------------------- weights

def turn_columns(w: np.ndarray, hd: int, scale: float = 1.0) -> np.ndarray:
    """q or k as packed: w [D, D] (PyTorch's: out, in) -> [D (in), HEADS * 128], head h's dim 2 i at column 128 h + i and
    dim 2 i + 1 at 128 h + 64 + i."""
    D, half = w.shape[1], hd // 2
    out = np.zeros((D, HEADS * HD), np.float32)
    i = np.arange(half)
    for h in range(HEADS):
        out[:, h * HD + i] = w[h * hd + 2 * i].T * np.float32(scale)
        out[:, h * HD + 64 + i] = w[h * hd + 2 * i + 1].T * np.float32(scale)
    return out


def slot_columns(w: np.ndarray, hd: int) -> np.ndarray:
    """v as packed: head h's dim d at column 128 h + d."""
    out = np.zeros((w.shape[1], HEADS * HD), np.float32)
    for h in range(HEADS):
        out[:, h * HD:h * HD + hd] = w[h * hd:(h + 1) * hd].T
    return out


def block_weights(get, s: Stack, j: int) -> dict[str, np.ndarray]:
    """Block j's packed weights as float32 [K, N] from get(name) (the GGUF's tensors in PyTorch shapes): q | k | v in slots
    (q times sqrt(128 / hd)), o, gate | up interleaved 64 | 64 (dit_gemm's SwiGLU epilogue), down."""
    p = f"{ESTIMATOR}{s.prefix}{j}."
    hd = s.head_dim
    qkv = np.concatenate([turn_columns(get(p + "attn.q_proj.weight"), hd, math.sqrt(HD / hd)),
                          turn_columns(get(p + "attn.k_proj.weight"), hd), slot_columns(get(p + "attn.v_proj.weight"), hd)], 1)
    ffin = kp._pack().interleave_swiglu(np.concatenate([get(p + "mlp.gate.weight"), get(p + "mlp.up.weight")]).T)
    specs = s.weight_specs()
    out = {"qkv": qkv, "o": fx.grid(get(p + "attn.o_proj.weight").T, *specs["o"]), "ffin": ffin,
           "ffout": fx.grid(get(p + "mlp.down.weight").T, *specs["ffout"])}
    return {k: np.ascontiguousarray(v, np.float32) for k, v in out.items()}


def block_table(s: Stack) -> tuple[dict[str, tuple[int, int, int, int]], int]:
    """{weight: (K, N, byte offset in the block, bytes)}, a block's bytes."""
    table, off = {}, 0
    for name, (K, N) in s.weight_specs().items():
        nb = K * N * 9 // 8
        table[name] = (K, N, off, nb)
        off += nb + (-nb) % kp.ALIGN
    return table, off


# ---------------------------------------------------------------------------- parameters

def param_slots() -> list[tuple[str, int]]:
    """Per stack: its qk run, block 0's attention norm ("first"), and per block "mid" (the attention's residual and the
    MLP's norm) and "end" (the MLP's residual and the next block's attention norm)."""
    slots = []
    for s in STACKS:
        slots += [(f"{s.name}_qk", QK_PAR + 2), (f"{s.name}_first", LN_PAR + 2)]
        slots += [(f"{s.name}_{n}{j}", RES_PAR + 2) for j in range(s.blocks) for n in ("mid", "end")]
    return slots


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def rows_of(*vecs) -> np.ndarray:
    """The vectors of a run (float32, up to 3072 values each), each rounded to bf16 once and filled up with zeros."""
    out = np.zeros((len(vecs), EL), bfloat16)
    for r, v in zip(out, vecs):
        r[:len(v)] = np.asarray(v, np.float32).astype(bfloat16)
    return out.reshape(-1)


def fill_qk_params(out: np.ndarray) -> None:
    """The two static runs: the RoPE's tables (make_test.py heartmula_qk_params)."""
    ewp = fx.ew_params(EL)
    put, _ = kp.param_writer(param_table()[0], out, EL)
    for s in STACKS:
        put(f"{s.name}_qk", ewp.heartmula_qk_params(s.head_dim))


def fill_params(get, out: np.ndarray, mods: dict[str, np.ndarray]) -> None:
    """The runs of one evaluation. mods: {stack: its AdaLN single's modulation of the step, [6 D]}: a block's vectors are
    mods + its scale_shift_table, in the order shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp."""
    put, _ = kp.param_writer(param_table()[0], out, EL)
    one = np.float32(1)
    for s in STACKS:
        p, D = ESTIMATOR + s.prefix, s.width
        parts = [mods[s.name].reshape(6, D) + get(f"{p}{j}.scale_shift_table") for j in range(s.blocks)]
        attn = [get(f"{p}{j}.attn_norm.weight") * (one + parts[j][1]) for j in range(s.blocks)]
        mlp = [get(f"{p}{j}.mlp_norm.weight") * (one + parts[j][4]) for j in range(s.blocks)]
        put(f"{s.name}_first", rows_of(parts[0][0], attn[0]))
        for j in range(s.blocks):
            put(f"{s.name}_mid{j}", rows_of(parts[j][2], parts[j][3], mlp[j]))
            last = j + 1 == s.blocks           # its norm is not read: shift 0, scale 1
            put(f"{s.name}_end{j}", rows_of(parts[j][5], np.zeros(D) if last else parts[j + 1][0],
                                            np.ones(D) if last else attn[j + 1]))


# ---------------------------------------------------------------------------- schedule

def plan(tokens: int = DEFAULT_BUCKETS[0]) -> fx.ZPlan:
    """The bucket: each stack's first op and one block's ops (the engine replays the block program per block, with that
    block's weights and runs). Weight args ("w", name) are a block's; parameter args ("p", run) are "qk" and "first" of the
    stack, "mid" and "end" of the block."""
    M = tokens
    assert M == SEQUENCES * SEQ_ROWS, f"the bucket holds {SEQUENCES} sequences of {SEQ_ROWS} rows (got {M})"
    pl = fx.new_plan(0, M, {"X": M * EL, "Zn": M * EL, "AO": M * EL, "QKV": A_ROWS * QKV_LD, "O": A_ROWS * EL,
                            "FF": M * FF_LD, "DUMMY": EL})
    pl.params, pl.buffers["PARAMS"] = param_table()
    rec = fx.Recorder(pl)
    X, Zn, AO, QKV, O, FF = (rec.whole(n) for n in ("X", "Zn", "AO", "QKV", "O", "FF"))
    D = rec.D

    def op(kset, stream, args, what):
        pl.ops.append({"set": kset, "stream": stream, "args": args, "what": what, "phase": rec.phase})

    for s in STACKS:
        n = s.name
        rec.phase = f"{n}_first"
        op("ew", f"{n}_ln", [X, D, ("p", "first"), Zn, D], "block 0's attention norm")
        rec.phase = f"{n}_block"
        op("gemm", f"{n}_qkv", [Zn, ("w", "qkv"), QKV], "q|k|v")
        op("ew", "qk", [QKV, QKV, ("p", "qk"), QKV, QKV], "RoPE of q and k")
        for b in range(SEQUENCES):
            q = rec.rows("QKV", QKV_LD, b * SEQ_ROWS, Q_ROWS)
            op("fa", "attn", [q, q, q, rec.rows("O", EL, b * SEQ_ROWS, Q_ROWS)], f"attention of sequence {b}")
        op("gemm", f"{n}_o", [O, ("w", "o"), AO], "o")
        op("ew", f"{n}_res", [X, AO, ("p", "mid"), Zn, X], "residual (gate_msa) + the MLP's norm")
        op("gemm", f"{n}_ffin", [Zn, ("w", "ffin"), FF], "gate|up (SwiGLU)")
        op("gemm", f"{n}_ffout", [FF, ("w", "ffout"), AO], "down")
        op("ew", f"{n}_res", [X, AO, ("p", "end"), Zn, X], "residual (gate_mlp) + the next block's norm")
    return pl


def schedule(pl: fx.ZPlan) -> dict:
    """{"stacks": [...], "programs": {"<stack>_first": [...], "<stack>_block": [...]}}: an op is [set, stream, [arg...]]; an
    arg is [buffer, byte offset, bytes (0: the whole buffer)], ["w:<name>", 0, 0] (the block's weight) or ["p:<run>", 0, 0]
    (a parameter run, see plan)."""
    buffers = dict(pl.buffers)

    def arg(ref):
        if ref[0] == "buf":
            _, n, o, nb = ref
            return [n, o, 0 if (o == 0 and nb == buffers[n]) else nb]
        return [f"{ref[0]}:{ref[1]}", 0, 0]

    progs = {}
    for o in pl.ops:
        progs.setdefault(o["phase"], []).append([o["set"], o["stream"], [arg(r) for r in o["args"]]])
    return {"model": "heartmula", "rows": pl.tokens, "buffers": buffers, "row_bytes": EL * 2, "input": "X", "output": "X",
            "stacks": [{"name": s.name, "blocks": s.blocks, "first": f"{s.name}_first", "block": f"{s.name}_block"}
                       for s in STACKS],
            "programs": progs}


# ---------------------------------------------------------------------------- streams

def gemm_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        for s in STACKS:
            n, D = s.name, s.width
            wide = {} if D == EL else {"layout": {"lda": EL}}
            # o reads the heads' slots: gathered where a head is 64 of its 128 columns
            slot = {} if s.head_dim == HD else {"layout": {"a_gather": True, "ldc": EL}}
            ffout = {"a_gather": True} | ({} if s.out == EL else {"ldc": EL})
            out[f"{n}_qkv"] = dict(M=M, K=D, N=QKV_LD, **wide, role=f"stack {n}: q|k|v")
            out[f"{n}_o"] = dict(M=M, K=D, N=s.out, **slot, role=f"stack {n}: o")
            out[f"{n}_ffin"] = dict(M=M, K=D, N=2 * s.mlp, layout=wide.get("layout", {}) | {"epi": {"first_cb": 0}},
                                    role=f"stack {n}: gate|up")
            out[f"{n}_ffout"] = dict(M=M, K=s.mlp, N=s.out, layout=ffout, role=f"stack {n}: down")
    return out


def fa_streams(buckets: list[int]) -> dict[str, dict]:
    """The one attention of both stacks: a sequence's keys (744 of 768) for 1024 query rows, the valid length built in."""
    return {"attn": dict(L=Q_ROWS, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=FRAMES, lk=SEQ_ROWS,
                         layout=dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=EL),
                         role="bidirectional attention of a sequence (keys < 744)")}


def ew_streams(buckets: list[int]) -> dict[str, dict]:
    out = {}
    for M in buckets:
        def view(ld=EL, off=0):
            return {"off": off, "ld": ld, "T": M, "E": 1}

        for s in STACKS:
            width = {} if s.width == EL else {"W": s.width}
            out[f"{s.name}_ln"] = {
                "op": "ln_mod", "norm": "rms_shift", "a": view(), "y": view(), "p_off": EL, "n_par": LN_PAR,
                "idx": {"shift": 0, "scale": 1}, **width,
                "sizes": {"X": M * EL, "B": EL, "P": (LN_PAR + 2) * EL, "Y": M * EL, "Z": EL}}
            out[f"{s.name}_res"] = {
                "op": "res_ln_mod", "norm": "rms_shift", "a": view(), "b": view(), "y": view(), "z": view(), "p_off": EL,
                "n_par": RES_PAR, "idx": {"gate": 0, "shift": 1, "scale": 2}, **width,
                "sizes": {"X": M * EL, "B": M * EL, "P": (RES_PAR + 2) * EL, "Y": M * EL, "Z": M * EL}}
        q, k = view(QKV_LD), view(QKV_LD, K_COL)
        out["qk"] = {"op": "qk", "rope": "heartmula", "a": q, "b": k, "y": q, "z": k, "p_off": EL, "n_par": QK_PAR,
                     "tok0": 0, "heads": HEADS, "b_q_heads": 0, "b_k_heads": HEADS,
                     "sizes": {n: M * QKV_LD for n in "XBYZ"} | {"P": (QK_PAR + 2) * EL}}
    return out


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """No runtime parameters: a sequence is always 744 rows (the attention's valid length is built in)."""
    return {}


def head_values(buckets: list[int]) -> dict[str, dict[int, list[int]]]:
    return {}


# ---------------------------------------------------------------------------- the bundle the kernel set carries

def bundle(layout: str) -> dict:
    """model_bundle.json: what the engine packs (each stack's blocks, one after the other in one file), PARAMS' runs and
    the shapes it checks a GGUF against."""
    import export_dit_kernels as xk  # noqa: E402
    table, total = param_table()
    stacks, at = [], 0
    for s in STACKS:
        weights, block_bytes = block_table(s)
        stacks.append({"name": s.name, "prefix": s.prefix, "width": s.width, "head_dim": s.head_dim, "mlp": s.mlp,
                       "blocks": s.blocks, "offset": at, "block_bytes": block_bytes,
                       "weights": {n: {"K": K, "N": N, "offset": o, "bytes": nb} for n, (K, N, o, nb) in weights.items()}})
        at += s.blocks * block_bytes
    return {
        "format": "strixflow-heartmula-bundle-v1", "family": FAMILY, "layout": layout, "weight_format": xk.WEIGHT_FORMAT,
        "bucket": DEFAULT_BUCKETS[0], "frames": FRAMES, "sequences": SEQUENCES, "sequence_rows": SEQ_ROWS,
        "heads": HEADS, "slot": HD, "eps": NORM_EPS, "theta": ROPE_THETA, "element": EL, "align": kp.ALIGN,
        "stacks": stacks, "weight_bytes": at,
        "params": {k: list(v) for k, v in table.items()}, "params_bytes": total,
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
    by = {}
    for o in pl.ops:
        by.setdefault(o["phase"], []).append(o)
    replay = [o for s in STACKS for o in by[f"{s.name}_first"] + by[f"{s.name}_block"] * s.blocks]
    print(f"{fx.plan_line(pl)} an evaluation's programs; replayed {len(replay)} dispatches, {fx.switches(replay)} kernel-set "
          "switches")
    print(fx.streams_line(bucket_streams(list(DEFAULT_BUCKETS))))
    print(f"weights {sum(s.blocks * block_table(s)[1] for s in STACKS)} bytes, PARAMS {param_table()[1]} bytes")

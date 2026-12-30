r"""flex_plan: the scaffolding the token-bucket planners share (zimage_pipeline.py and the families after it). The
model-specific parts (buffers, ops, modulation runs, streams) stay in each planner; this is what they record them
with and how a plan becomes a schedule.

    ZPlan              a bucket's plan (or a VAE configuration's, tokens 0) and what its schedule tells the engine
    Recorder           the op builder: buffer views (whole, rows, par) and op / gemm / ew, each op tagged with the
                       recorder's phase (and block, where a planner tags them)
    schedule_ops       a plan's ops as the schedule lists them
    vae_plan           a VAE decoder plan (vae_decoder / anima_pipeline.wan_plan / qwen21_vae) as a configuration
    vae_schedule       a VAE configuration's schedule
    euler_elems, euler_stream   dit_ew's Euler step over a bucket's LAT rows
    ew_params          dit_ew's parameter builders at a row element (make_test.py reads EW_EL when it is loaded)
    bf, grid           bf16 rounding, a weight in a zero-padded GEMM shape
    the probe values   the base and probe values of the head slots most families share, GAP0

What every planner had a copy of (a planner keeps its own where its numbers differ on purpose):
    new_plan           a bucket's plan with its activation buffers (the plan() preamble)
    step_init          a schedule's "init": PARAMS and the default step count's MOD / DT files
    bucket_key, euler_elems_of, first_token, below_ranges, grid_values   bucket and head-value arithmetic
    fa_slots, QK_SLOTS, head_slots      the head slots of the attention and dit_ew qk streams
    vae_roles          a VAE configuration's streams with the roles the manifest shows
    silu, silu32, linspace32, shift_sigmas, timestep_features   the numerics several families share
    switches, plan_line, phase_lines, vae_line   the planners' __main__ diagnostics
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import klein_pipeline as kp  # noqa: E402

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as the base value a stream
# is built with and the value of its probe build (a family whose kernels need others has its own).
VL_PROBE = 77                                # dit_fa: valid_len (its base is the stream's own length)
GW_BASE, GW_PROBE = 3, 77                    # dit_ew qk: grid_w
NI_BASE, NI_PROBE = 5, 79                    # dit_ew qk: n_img (the image's tokens)
CP_BASE, CP_PROBE = 7, 83                    # dit_ew qk: n_txt (the prompt's tokens)
GL_BASE, GL_PROBE = 13, 81                   # dit_fa (DF_GAP): gap_lo
GH_BASE, GH_PROBE = 1031, 87                # dit_fa (DF_GAP): gap_hi (a family that sets its gap end per request)
GAP0 = {"gap_lo": 0, "gap_hi": 0}            # a DF_GAP set's stream without a key gap


# ---------------------------------------------------------------------------- plans

@dataclass
class ZPlan(kp.Plan):
    meta: dict = field(default_factory=dict)             # what the schedule tells the engine

    @property
    def key(self) -> str:
        return kp.bucket_key(self.tokens) if self.tokens else f"vae{self.R}"


class Recorder:
    """A plan's ops as a planner records them. The views are ("buf", name, byte offset, bytes); D is the DUMMY
    buffer an ew op passes for the inputs it does not read. Set phase (and block, with blocks=True) before the ops
    they belong to."""

    def __init__(self, pl: ZPlan, blocks: bool = False):
        self.pl, self.phase, self.block = pl, "", (-1 if blocks else None)
        self.D = self.whole("DUMMY")

    def whole(self, n: str) -> tuple:
        return ("buf", n, 0, self.pl.buffers[n])

    def rows(self, n: str, ld: int, r0: int, count: int) -> tuple:
        """`count` rows of `ld` elements from row r0."""
        return ("buf", n, r0 * ld * 2, count * ld * 2)

    def par(self, name: str) -> tuple:
        """A PARAMS run (param_table's)."""
        off, nb = self.pl.params[name]
        return ("buf", "PARAMS", off, nb)

    def op(self, kset: str, stream: str, args, what: str, heads: dict | None = None) -> None:
        o = {"set": kset, "stream": stream, "args": list(args), "what": what, "phase": self.phase}
        if self.block is not None:
            o["block"] = self.block
        if heads:
            o["heads"] = dict(heads)
        self.pl.ops.append(o)

    def gemm(self, stream: str, a, w: str, c, what: str | None = None) -> None:
        self.op("gemm", stream, [a, ("w", w), c], what or w)

    def ew(self, stream: str, a, b, p, y, z, what: str, heads: dict | None = None) -> None:
        D = self.D
        self.op("ew", stream, [a, b or D, p or D, y, z or D], what, heads)


def schedule_ops(pl: ZPlan) -> list:
    """The plan's ops as a schedule lists them: [set, stream, [arg...], phase] and, for an op with runtime parameters,
    its heads. An arg is [buffer, byte offset, bytes] (bytes 0: the whole buffer), [w:name, 0, 0] (a weight) or
    [w:name, offset, bytes] (a view of one, "wv")."""
    buffers = pl.buffers

    def arg(ref):
        if ref[0] == "buf":
            _, n, o, nb = ref
            return [n, o, 0 if (o == 0 and nb == buffers[n]) else nb]
        if ref[0] == "w":
            return [f"w:{ref[1]}", 0, 0]
        if ref[0] == "wv":                                   # a view of a weight: (name, byte offset, bytes)
            return [f"w:{ref[1]}", ref[2], ref[3]]
        raise ValueError(ref)

    return [[o["set"], o["stream"], [arg(r) for r in o["args"]], o["phase"]]
            + ([o["heads"]] if "heads" in o else []) for o in pl.ops]


# ---------------------------------------------------------------------------- VAE configurations

RGBA = {"rgba": "v_RGBA", "rgba_row_bytes": 8192, "rgba_used_bytes": 4096}


def vae_plan(vp, R: int) -> ZPlan:
    """The VAE as its own configuration: a decoder plan's buffers (kp.vae_buffer names) and ops, phase "vae"."""
    pl = ZPlan(R, 0, vae=vp)
    for n, b in vp.buffers.items():
        pl.buffers[kp.vae_buffer(n)] = b.nelems * 2
    for o in vp.ops:
        args = [("buf", kp.vae_buffer(k), 0, pl.buffers[kp.vae_buffer(k)]) if kind == "buf"
                else (f"vae_{kind}", k) for kind, k in o["args"]]
        pl.ops.append({"set": o["set"], "stream": o["stream"], "args": args, "what": o["what"],
                       "phase": "vae"})
    return pl


def vae_schedule(pl: ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int, block: int, model: str,
                 latent_channels: int, latent_values: int, outputs: dict = RGBA) -> dict:
    """A VAE configuration's schedule (export_bundle's, with no transformer): table / index are the packing's weight
    slices (vae_W) and norm blocks (vae_S, `block` bytes each); its LAT is tile rows of the bucket's LAT layout."""
    buffers = dict(pl.buffers) | {"vae_W": weight_bytes, "vae_S": block_bytes}

    def arg(ref):
        if ref[0] == "buf":
            _, n, o, nb = ref
            return [n, o, 0 if (o == 0 and nb == buffers[n]) else nb]
        if ref[0] == "vae_w":
            o, n = table[ref[1]]
            return ["vae_W", o, n]
        if ref[0] == "vae_gn":
            return ["vae_S", index[ref[1]] * block, block]
        raise ValueError(ref)

    return {
        "model": model, "R": pl.R, "steps": 0, "image_tokens": (pl.R // 16) ** 2,
        "latent_channels": latent_channels, "latent_values": latent_values, "buffers": buffers,
        "init": {"vae_W": "vae_decoder_npu.bin", "vae_S": "vae_S.bin", "v_QIN": f"qin_{pl.R}.bin"},
        "inputs": {"latents": "LAT"},
        "outputs": outputs,
        "ops": [[o["set"], o["stream"], [arg(r) for r in o["args"]], o["phase"]] for o in pl.ops],
    }


# ---------------------------------------------------------------------------- streams and parameters

def euler_elems(tokens: int, rows: int) -> int:
    """dit_ew euler's elements (`rows` tokens x 128 values each), whole per core (16)."""
    n = -(-tokens // rows)
    return n + (-n) % 16


def euler_stream(tokens: int, el: int, lat_ld: int, v_ld: int, v_col: int = 0) -> dict:
    """dit_ew's Euler step LAT += dt V over a bucket's `tokens` rows (tile24 elements of el // 128 tokens): LAT rows
    of lat_ld, V rows of v_ld (from column v_col)."""
    n = euler_elems(tokens, el // 128)
    Tp = el // 128 * n

    def tile(ld, off=0):
        return {"kind": "tile24", "off": off, "ld": ld, "n": n}
    return {"op": "euler", "a": tile(lat_ld), "b": tile(v_ld, v_col), "y": tile(lat_ld), "p_off": el, "n_par": 1,
            "real_T": tokens, "sizes": {"X": Tp * lat_ld, "B": Tp * v_ld, "P": 3 * el, "Y": Tp * lat_ld, "Z": el}}


def ew_params(el: int):
    """dit_ew's parameter builders at row element `el` (make_test.py reads EW_EL when it is loaded); EW_EL as it
    was."""
    saved = os.environ.get("EW_EL")
    ewp = kp._ew_params(el)
    if saved is None:
        del os.environ["EW_EL"]
    else:
        os.environ["EW_EL"] = saved
    return ewp


def bf(x) -> np.ndarray:
    """float32 of bf16(x), round to nearest even."""
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


def grid(w: np.ndarray, K: int, N: int, row0: int = 0, col0: int = 0) -> np.ndarray:
    """w [k, n] at (row0, col0) of a zero [K, N] (float32): the padding a GEMM shape needs."""
    out = np.zeros((K, N), np.float32)
    out[row0:row0 + w.shape[0], col0:col0 + w.shape[1]] = w
    return out


# ---------------------------------------------------------------------------- what the planners share

bucket_key = kp.bucket_key                   # a token bucket's name: t<tokens>


def euler_elems_of(rows: int):
    """A planner's euler_elems(tokens): dit_ew euler's elements of `rows` tokens x 128 values, whole per core."""
    def elems(tokens: int) -> int:
        return euler_elems(tokens, rows)
    return elems


def new_plan(steps: int, tokens: int, elems: dict[str, int]) -> ZPlan:
    """A token bucket's plan (tokens a positive multiple of 512) with its activation buffers, elems {name: bf16
    elements} in schedule order; the planner adds its per-step buffers (DT, MOD), PARAMS and the ops."""
    assert tokens > 0 and tokens % 512 == 0, tokens
    pl = ZPlan(0, steps, tokens=tokens)
    for n, nb in elems.items():
        pl.buffers[n] = nb * 2
    return pl


def step_init(pl: ZPlan, mod: str = "MOD") -> dict[str, str]:
    """A bucket schedule's "init": the buffers the engine fills from the model directory's files at load, PARAMS and
    the plan's step count's modulation (mod, <mod lower case>_<steps>.bin) and DT (dt_<steps>.bin)."""
    return {"PARAMS": "params.bin", mod: f"{mod.lower()}_{pl.steps}.bin", "DT": f"dt_{pl.steps}.bin"}


# Head values: a bucket N takes the requests above the bucket below it, the smallest bucket every one below it too.

def first_token(N: int, buckets: list[int]) -> int:
    """The fewest image tokens bucket N runs (buckets 512 apart): 1 for the smallest, else N - 511."""
    return 1 if N == min(buckets) else N - 512 + 1


def below_ranges(buckets: list[int]) -> dict[int, list[int]]:
    """{N: the token counts from one past the bucket below to N} (buckets at any distance)."""
    out, below = {}, 0
    for N in sorted(buckets):
        out[N] = list(range(below + 1, N + 1))
        below = N
    return out


def grid_values(grid_min: int, grid_max: int) -> list[int]:
    """The grid widths a gw head exists for."""
    return list(range(grid_min, grid_max + 1))


def fa_slots(s: dict, gh: tuple[int, int] = (GH_BASE, GH_PROBE)) -> dict[str, tuple[int, int]]:
    """An attention stream's head slots, {slot: (base value, probe value)}: vl, its valid length; gl where it has a key
    gap (DF_GAP), the gap's first key; gh where the gap's end is a head too (a stream built with gap_hi gh's base: a
    family with its own gh values passes them)."""
    slots = {"vl": (s["valid_len"] or s["L"], VL_PROBE)}
    if s.get("gap_lo"):
        slots["gl"] = (s["gap_lo"], GL_PROBE)
    if s.get("gap_hi") == gh[0]:
        slots["gh"] = gh
    return slots


# dit_ew qk's head slots: gw the grid's width, ni the image's tokens, cp the prompt's tokens (or a family's coordinate)
QK_SLOTS = {"gw": (GW_BASE, GW_PROBE), "ni": (NI_BASE, NI_PROBE), "cp": (CP_BASE, CP_PROBE)}


def head_slots(sets: dict[str, dict], qk: tuple = (), fa=None,
               gh: tuple[int, int] = (GH_BASE, GH_PROBE)) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}, export_flex_kernels' Family.slots: fa_slots of every
    attention stream (those `fa(spec)` accepts, when given), and the qk slots named in `qk` of every dit_ew qk stream
    built with the grid's base value (GW_BASE; the norm-only qk streams have grid_w 1)."""
    out = {}
    for n, s in sets["fa"].items():
        if fa is None or fa(s):
            out[("fa", n)] = fa_slots(s, gh)
    if qk:
        for n, s in sets["ew"].items():
            if s["op"] == "qk" and s.get("grid_w") == GW_BASE:
                out[("ew", n)] = {k: QK_SLOTS[k] for k in qk}
    return out


def vae_roles(streams: dict[str, dict]) -> dict[str, dict]:
    """A VAE configuration's {set: {stream: spec}} with the role flex_kernels.json shows for its gemm and fa
    streams."""
    out: dict[str, dict] = {}
    for kset, specs in streams.items():
        role = {"gemm": "vae.attention.qkv", "fa": "vae.attention"}.get(kset)
        out[kset] = {n: sp | ({"role": role} if role else {}) for n, sp in specs.items()}
    return out


# Numerics more than one family computes the same way (bit for bit: a family whose reference rounds otherwise keeps
# its own).

def silu(x):
    """x sigmoid(x) in x's own precision."""
    return x / (1.0 + np.exp(-x))


def silu32(x) -> np.ndarray:
    """x sigmoid(x) in float32; exp overflows to inf for large negative inputs: x / inf = -0."""
    x = np.asarray(x, np.float32)
    with np.errstate(over="ignore"):
        return (x / (np.float32(1) + np.exp(-x))).astype(np.float32)


def linspace32(start: float, end: float, steps: int) -> np.ndarray:
    """torch.linspace in float32 (ATen's: step = (end - start) / (steps - 1) in float; the first half from start, the
    second half back from end)."""
    s, e = np.float32(start), np.float32(end)
    if steps == 1:
        return np.array([s], np.float32)
    step = np.float32((e - s) / np.float32(steps - 1))
    i = np.arange(steps)
    lo = (s + step * i.astype(np.float32)).astype(np.float32)
    hi = (e - step * (steps - 1 - i).astype(np.float32)).astype(np.float32)
    return np.where(i < steps // 2, lo, hi).astype(np.float32)


def shift_sigmas(s: np.ndarray, shift: float) -> np.ndarray:
    """A flow-matching scheduler's static shift of the sigmas s: shift s / (1 + (shift - 1) s), float32."""
    return (np.float32(shift) * s / (np.float32(1) + np.float32(shift - 1) * s)).astype(np.float32)


def timestep_features(t: np.ndarray, dim: int) -> np.ndarray:
    """diffusers' Timesteps(dim, flip_sin_to_cos, shift 0) of t [n]: cos | sin of t exp(-ln(1e4) i / (dim / 2)),
    float32 [n, dim]."""
    half = dim // 2
    freqs = np.exp(-math.log(10000) * np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)
    ang = np.asarray(t, np.float32)[:, None] * freqs[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------- diagnostics (a planner's __main__)

def switches(ops: list[dict]) -> int:
    """The kernel-set switches of ops in dispatch order."""
    return sum(1 for a, b in zip(ops, ops[1:]) if a["set"] != b["set"])


def plan_line(pl: ZPlan) -> str:
    """"<key>: <ops> dispatches, activations <GiB> GiB"."""
    return f"{pl.key}: {len(pl.ops)} dispatches, activations {sum(pl.buffers.values()) / 2 ** 30:.2f} GiB"


def phase_lines(pl: ZPlan, phases=("text", "step0")) -> list[str]:
    """A line per phase: its dispatches and kernel-set switches."""
    by = {}
    for o in pl.ops:
        by.setdefault(o["phase"], []).append(o)
    return [f"   {ph:6s} {len(by[ph]):4d} dispatches, {switches(by[ph]):3d} kernel-set switches" for ph in phases]


def streams_line(sets: dict[str, dict]) -> str:
    return f"   streams: { {k: len(v) for k, v in sets.items()} }"


def vae_line(vp: ZPlan, streams: dict[str, dict]) -> str:
    """The VAE configuration's dispatches and streams per set."""
    return f"{vp.key}: {len(vp.ops)} dispatches, streams {({k: len(v) for k, v in streams.items()})}"

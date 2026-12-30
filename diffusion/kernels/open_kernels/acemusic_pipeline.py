r"""acemusic_pipeline: the blocks of ACE Music V1's spectral decoder (audio latents to the spectrum of 48 kHz stereo) on
the NPU, on dit_conv (its "two" builds of 9, 6 and 1 taps) and snake_ew. audio.cpp's GGUF is the weights: the engine
packs them at first load (music_acemusic_npu.cpp, the C++ counterpart of conv_weights and snake_rows) into a cache beside
the file; the schedule and model_bundle.json come from the library (this module writes them into the kernel set).

A tile is 128 latent frames, the CPU path's (music_acemusic.cpp SpectralDecoder; its overlap and cross-fade are the
host's). The bottleneck (three Linear layers) gives 1024 channels on 128 time steps x 8 frequency bins; eight blocks
follow, then a 7x7 convolution to the real and imaginary parts and an inverse STFT, both on the CPU. A block on x:
    s = 1x1(x);  h = 3x3(snake(x)) + b1;  h = snake(h);  u = up(h) + b;  out = u + nearest(s)
    snake(v) = v + sin(alpha v)^2 / beta: alpha and beta one value for each frequency bin of the block's grid
After block 0 the 2048 channels are two sides (left and right) of 1024; blocks 1 to 7 run once for each with the same
weights.

The grid is transposed: rows are frequency bins, a row's pixels the time steps, so a row has one alpha and one beta and
snake_ew takes them by row. up is a strided transposed convolution whose output pixel reads the 2 nearest source
pixels of an axis it upsamples (3 of one it does not): a set of convolutions on the source grid, one for each output
phase (dit_conv's "up" [frequency factor, time factor]; phase_weights), 2 rows x 3 pixels ("conv6", taps = 6).

    block  grid (F x T)   channels       up       | a tile's activations go through these streams, in this order:
    0      8 x 128        1024 -> 2048   1 x 1    |   conv:b0_conv1, snake:b0_snake  (once, both sides')
    1      8 x 128        1024 -> 1024   2 x 2    |   and for each side
    2      16 x 256       1024 -> 512    2 x 2    |   conv1:b0_sc, conv:b0_up (the side's half of the weights), snake:b0_end
    3      32 x 512       512 -> 512     2 x 1    |   blocks 1 to 7: conv1:b<i>_sc, conv:b<i>_conv1, snake:b<i>_snake,
    4      64 x 512       512 -> 512     2 x 1    |                  conv6:b<i>_up, snake:b<i>_end
    5      128 x 512      512 -> 256     4 x 1    |
    6      512 x 512      256 -> 256     2 x 1    |   <i>_end: u + nearest(s) in place and the next block's snake(x),
    7      1024 x 512     256 -> 128     2 x 1    |            the sum alone after block 7

Numbers: activations bf16 (every op rounds once, to nearest even), convolutions with activations and weights in two bfp16
terms and fp32 sums (mm_two.cc), so a convolution's error is its output's rounding. With one term the tile's cosine to
fp32 is 0.9998, with two 0.99996 (the bf16 grid itself).

Buffers (bf16, NHWC, zero-bordered as dit_conv's: F + 2 rows of T + 2 pixels):
    X0, Z0     block 0's x and snake(x), written by the host
    A          P: x of the block at work, then the up convolution's output in its place and the sum (the shortcut has
               read x before); Z1 .. Z7: snake(x) of every block, regions of their own (the 3x3 convolution reads their
               border, which nothing writes)
    H          H0 .. H7: the 3x3 convolution's output and its snake in place (the up convolution reads the border)
    SC         the shortcut's output
    S          a block's alpha and beta records (snake_pack.row_records), one part for each block: h and the x before it
               have the same rows
    DUMMY      an argument an op does not read
The host reads the last block's output from P.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _d in ("dit_conv", "dit_gemm", "snake_ew"):
    sys.path.insert(0, str(HERE / "designs" / _d))
import conv_pack  # noqa: E402
import snake_pack  # noqa: E402

FAMILY = "ACEMusic-NPU2"
FORMAT = "strixflow-acemusic-kernels-v1"
MANIFEST = "flex_kernels.json"           # pack-kernels.ps1 reads a set's family from it
FRAMES = 128                             # latent frames of a tile: the time steps of block 0's grid
SIDES = 2
N_TILE = 32                              # dit_conv's output channels a tile ("f32")
ALIGN = 4096                             # a buffer's regions and a convolution's weights start aligned (XRT views)
SETS = {"conv": 9, "conv6": 6, "conv1": 1, "snake": 0}      # taps of the dit_conv sets
S_BYTES = snake_pack.N_COLS * snake_pack.PER_COL * snake_pack.EL * 2     # one block's part of S


class Block:
    """A block's grid (F frequency bins x T time steps), channels and upsampling (fr by frequency, fp by time)."""

    def __init__(self, i: int, F: int, T: int, cin: int, cout: int, fr: int, fp: int):
        self.i, self.F, self.T, self.cin, self.cout, self.fr, self.fp = i, F, T, cin, cout, fr, fp


def _blocks() -> tuple[Block, ...]:
    out, F, T, cin = [], 8, FRAMES, 1024
    for i, (cout, fr, fp) in enumerate(((2048, 1, 1), (1024, 2, 2), (512, 2, 2), (512, 2, 1), (512, 2, 1),
                                        (256, 4, 1), (256, 2, 1), (128, 2, 1))):
        out.append(Block(i, F, T, cin, cout, fr, fp))
        F, T, cin = F * fr, T * fp, cout // (SIDES if i == 0 else 1)
    return tuple(out)


BLOCKS = _blocks()
OUT_F, OUT_T, OUT_C = BLOCKS[-1].F * BLOCKS[-1].fr, BLOCKS[-1].T * BLOCKS[-1].fp, BLOCKS[-1].cout


# ---------------------------------------------------------------------------------------------- buffers

def grid_bytes(F: int, T: int, C: int) -> int:
    """A zero-bordered buffer of F rows of T pixels."""
    return (F + 2) * (T + 2) * C * 2


def _aligned(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def regions() -> tuple[dict[str, tuple[str, int, int]], dict[str, int]]:
    """({region: (buffer, byte offset, bytes)}, {buffer: bytes})."""
    out, size = {}, {}

    def put(name, buf, nb):
        at = size.get(buf, 0)
        out[name] = (buf, at, nb)
        size[buf] = at + _aligned(nb)

    b0 = BLOCKS[0]
    put("X0", "X0", grid_bytes(b0.F, b0.T, b0.cin))
    put("Z0", "Z0", grid_bytes(b0.F, b0.T, b0.cin))
    put("P", "A", max([grid_bytes(b.F, b.T, b.cin) for b in BLOCKS[1:]] + [grid_bytes(OUT_F, OUT_T, OUT_C)]))
    for b in BLOCKS[1:]:
        put(f"Z{b.i}", "A", grid_bytes(b.F, b.T, b.cin))
    for b in BLOCKS:
        put(f"H{b.i}", "H", grid_bytes(b.F, b.T, b.cout))
    put("SC", "SC", max(grid_bytes(b.F, b.T, side_channels(b)) for b in BLOCKS))
    put("S", "S", len(BLOCKS) * S_BYTES)
    put("DUMMY", "DUMMY", snake_pack.EL * 2)
    return out, size


def side_channels(b: Block) -> int:
    """The channels a side of the block's output has."""
    return b.cout // (SIDES if b.i == 0 else 1)


# ---------------------------------------------------------------------------------------------- streams

def conv_spec(b: Block, cin: int, cout: int, up: bool = False) -> dict:
    s = {"H": b.F, "W": b.T, "Cin": cin, "Cout": cout, "up": [b.fr, b.fp] if up else False, "act": 0, "f32": 1, "two": 1}
    return s


def snake_spec(op: str, F: int, T: int, C: int, up=None, z_off: int = 0) -> dict:
    """The rows F x T x C in place; up: the sum's shortcut on the source grid; z_off: Z's elements from P's start."""
    n = (F + 2) * (T + 2) * C
    v = {"off": 0, "pitch": T + 2}
    s = {"op": op, "C": C, "H": F, "W": T, "a": v, "y": v,
         "sizes": {"X": n, "B": snake_pack.EL, "S": S_BYTES // 2, "Y": n}}
    if up:
        fr, fp = up
        s |= {"up": [fr, fp], "b": {"off": 0, "pitch": T // fp + 2}}
        s["sizes"]["B"] = (F // fr + 2) * (T // fp + 2) * C
    if z_off:
        s["z"] = {"off": z_off, "pitch": T + 2}
        s["sizes"]["Y"] = z_off + n
    return s


def streams() -> dict[str, dict[str, dict]]:
    """{set: {stream: spec}}."""
    reg, _ = regions()
    conv, conv6, conv1, snake = {}, {}, {}, {}
    for b in BLOCKS:
        n, side = f"b{b.i}", side_channels(b)
        conv[f"{n}_conv1"] = conv_spec(b, b.cin, b.cout)
        conv1[f"{n}_sc"] = conv_spec(b, b.cin, side)
        if b.i == 0:
            conv[f"{n}_up"] = conv_spec(b, b.cout, side)
        else:
            conv6[f"{n}_up"] = conv_spec(b, b.cout, side, True)
        snake[f"{n}_snake"] = snake_spec("snake", b.F, b.T, b.cout)
        F, T = b.F * b.fr, b.T * b.fp
        if b.i + 1 < len(BLOCKS):
            snake[f"{n}_end"] = snake_spec("upsnake", F, T, side, (b.fr, b.fp), (reg[f"Z{b.i + 1}"][1] - reg["P"][1]) // 2)
        else:
            snake[f"{n}_end"] = snake_spec("upadd", F, T, side, (b.fr, b.fp))
    return {"conv": conv, "conv6": conv6, "conv1": conv1, "snake": snake}


# ---------------------------------------------------------------------------------------------- programs

def programs() -> dict[str, list]:
    """{"both": [...], "side0": [...], "side1": [...]}: ops [set, stream, [arg...]], an arg [buffer, byte offset, bytes
    (0: to its end)] or ["w:<convolution>", 0, 0] (its packed weights)."""
    reg, size = regions()

    def r(name, end=False):
        buf, off, nb = reg[name]
        return [buf, off, 0 if end or (off == 0 and _aligned(nb) == size[buf]) else nb]

    def w(name):
        return [f"w:{name}", 0, 0]

    def s(i):
        return ["S", i * S_BYTES, S_BYTES]

    out = {"both": [["conv", "b0_conv1", [r("Z0"), w("b0_conv1"), r("H0")]],
                    ["snake", "b0_snake", [r("H0"), r("DUMMY"), s(0), r("H0")]]]}
    P = r("P", True)                                                  # to A's end: b<i>_end writes P and Z<i + 1>
    for side in range(SIDES):
        ops = [["conv1", "b0_sc", [r("X0"), w(f"b0_sc{side}"), r("SC")]],
               ["conv", "b0_up", [r("H0"), w(f"b0_up{side}"), P]],
               ["snake", "b0_end", [P, r("SC"), s(1), P]]]
        for b in BLOCKS[1:]:
            n = f"b{b.i}"
            ops += [["conv1", f"{n}_sc", [P, w(f"{n}_sc"), r("SC")]],
                    ["conv", f"{n}_conv1", [r(f"Z{b.i}"), w(f"{n}_conv1"), r(f"H{b.i}")]],
                    ["snake", f"{n}_snake", [r(f"H{b.i}"), r("DUMMY"), s(b.i), r(f"H{b.i}")]],
                    ["conv6", f"{n}_up", [r(f"H{b.i}"), w(f"{n}_up"), P]],
                    ["snake", f"{n}_end", [P, r("SC"), s(min(b.i + 1, len(BLOCKS) - 1)), P]]]
        out[f"side{side}"] = ops
    return out


# ---------------------------------------------------------------------------------------------- weights

def phase_weights(u: np.ndarray, fr: int, fp: int) -> np.ndarray:
    """The upsampling convolution's tensor [cout fp fr, cin, kt, kf] (time, frequency) as convolutions on the source grid:
    [fr fp phases (jf, jp)][cout, cin, rows, 3 pixels], rows 2 (dit_conv's 6 taps) or, with factors 1 x 1, 3."""
    n, cin, kt, kf = u.shape
    cout = n // (fr * fp)
    out = np.zeros((fr * fp, cout, cin, 2 if fr > 1 else 3, 3), np.float32)
    for jf in range(fr):
        for jp in range(fp):
            y, q = divmod(jp + (fp // 2 if fp > 1 else 0), fp)
            p = (jf + (fr // 2 if fr > 1 else 0)) % fr
            sel = (np.arange(cout) * fp + q) * fr + p
            for dt in range(kt):
                for df in range(kf):              # the frequency taps are the phase's two rows (dit_conv.py taps = 6)
                    out[jf * fp + jp, :, :, df, y + dt] = u[sel, :, dt, df]
    return out


def conv_list() -> list[dict]:
    """The convolutions in the weight buffer's order: name, the tensor and bias in "decoder/block.<i>.", kind, phases,
    channels, rows x 3 pixels of taps, the first output channel of the tensor's, byte offset and bytes."""
    out, at = [], 0
    for b in BLOCKS:
        p, side = f"decoder/block.{b.i}.", side_channels(b)
        n = SIDES if b.i == 0 else 1
        rows = [("conv1", f"b{b.i}_conv1", "conv1.weight", "conv1.bias", 1, 1, b.cin, b.cout, 3, 3, 0)]
        for h in range(n):
            tag = str(h) if n > 1 else ""
            rows.append(("up", f"b{b.i}_up{tag}", "upsample.weight", "bias", b.fr, b.fp, b.cout, side,
                         2 if b.i else 3, 3, h * side))
            rows.append(("shortcut", f"b{b.i}_sc{tag}", "shortcut.weight", "", 1, 1, b.cin, side, 1, 1, h * side))
        for kind, name, w, bias, fr, fp, cin, cout, kh, kw, first in rows:
            nb = fr * fp * (cout // N_TILE) * (1 + cin // conv_pack.K_T * kh * kw) * conv_pack.K_T * N_TILE * 9 // 4
            out.append({"name": name, "kind": kind, "tensor": p + w, "bias": p + bias if bias else "", "up": [fr, fp],
                        "cin": cin, "cout": cout, "taps": [kh, kw], "first": first, "offset": at, "bytes": nb})
            at += _aligned(nb)
    return out


def weight_bytes() -> int:
    c = conv_list()[-1]
    return c["offset"] + _aligned(c["bytes"])


def conv_weights(get, c: dict) -> tuple[np.ndarray, np.ndarray]:
    """(weights [phases, cout, cin, rows, pixels], biases [phases, cout]) of a convolution of conv_list from get(name), the
    GGUF's tensors in PyTorch's shapes: [cout, cin, time, frequency]."""
    fr, fp = c["up"]
    sel = slice(c["first"], c["first"] + c["cout"])
    u = np.asarray(get(c["tensor"]), np.float32)
    w = phase_weights(u, fr, fp) if c["kind"] == "up" else u.transpose(0, 1, 3, 2)[None]
    b = np.asarray(get(c["bias"]), np.float32).reshape(-1) if c["bias"] else np.zeros(w.shape[1], np.float32)
    return np.ascontiguousarray(w[:, sel]), np.repeat(b[None, sel], fr * fp, 0)


def pack_model(get) -> np.ndarray:
    """The weight buffer."""
    out = np.zeros(weight_bytes(), np.uint8)
    for c in conv_list():
        p = conv_pack.pack_conv_two(*conv_weights(get, c), N_TILE)
        assert p.size == c["bytes"], (c["name"], p.size, c["bytes"])
        out[c["offset"]:c["offset"] + p.size] = p
    return out


def snake_rows(get) -> np.ndarray:
    """S."""
    return np.concatenate([snake_pack.row_records(np.asarray(get(f"decoder/block.{b.i}.alpha")).reshape(-1),
                                                  np.asarray(get(f"decoder/block.{b.i}.inverse_beta")).reshape(-1), b.F)
                           for b in BLOCKS])


# ---------------------------------------------------------------------------------------------- what the runner reads

def schedule() -> dict:
    reg, size = regions()
    grid = lambda F, T, C: {"rows": F, "pixels": T, "channels": C, "pitch": T + 2}  # noqa: E731
    b0 = BLOCKS[0]
    return {"model": "acemusic", "frames": FRAMES, "sides": SIDES, "buffers": size, "programs": programs(),
            "input": {"x": "X0", "snake": "Z0", "grid": grid(b0.F, b0.T, b0.cin)},
            "output": {"buffer": reg["P"][0], "offset": reg["P"][1], "grid": grid(OUT_F, OUT_T, OUT_C)},
            "rows": {"buffer": "S", "bytes": S_BYTES, "columns": snake_pack.N_COLS, "cores": snake_pack.PER_COL,
                     "record": snake_pack.REC, "bins": [b.F for b in BLOCKS]}}


def bundle(layout: str) -> dict:
    """model_bundle.json: what the engine packs and the shapes it checks a GGUF against."""
    return {"format": "strixflow-acemusic-bundle-v1", "family": FAMILY, "layout": layout, "tile_channels": N_TILE,
            "align": ALIGN, "weight_bytes": weight_bytes(), "convs": conv_list(), "sine": list(snake_pack.SINE)}


if __name__ == "__main__":
    st = streams()
    _, size = regions()
    print("streams " + ", ".join(f"{k} {len(v)}" for k, v in st.items()))
    print("buffers " + ", ".join(f"{k} {v / 2 ** 20:.1f}" for k, v in size.items()) + f" MiB: {sum(size.values()) / 2 ** 20:.0f} MiB")
    print(f"weights {weight_bytes() / 2 ** 20:.1f} MiB in {len(conv_list())} convolutions")
    print("ops a tile: " + ", ".join(f"{k} {len(v)}" for k, v in programs().items()))
    print(json.dumps(st["snake"]["b1_end"]))

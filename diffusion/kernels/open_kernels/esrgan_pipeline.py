r"""esrgan_pipeline: RRDBNet (ESRGAN / Real-ESRGAN: num_feat 64, num_grow_ch 32, 3 channels in and out, any number of
blocks, x4 or x2) on the NPU, in tiles of T x T input pixels. One kernel set (ESRGAN-NPU2) serves every such model:
the weights are packed when a model file is loaded (diffusion\image\upscaler.cpp packs them as pack_model does here), the
block count and the scale only choose how many times the block program runs and which tail runs.

The network (sd.cpp esrgan.hpp, BasicSR rrdbnet_arch.py):
    feat = conv_first(x);  body = feat
    per block (RRDB): out = rdb3(rdb2(rdb1(body))); body = body + 0.2 out
        RDB(x): x1..x4 = lrelu(conv1..4([x, x1, ...])) (dense concatenation), x + 0.2 conv5([x, x1..x4])
    feat = feat + conv_body(body)
    x4: lrelu(conv_up1(up2x(feat))), lrelu(conv_up2(up2x(.)));  x2: conv_up1 only
    out = conv_last(lrelu(conv_hr(.)))
Every conv is 3x3 and runs on dit_conv (designs\dit_conv: bfp16 weights, bf16 activations converted to bfp16 in the
core); the adds on vae_ew. What this plan adds to them, each a build option a set without it does not have
(designs\dit_conv\dit_conv.py, designs\vae_ew\vae_ew.py):
    - "f32" (F32): tiles of 32 output channels whose C stays fp32 in L1 over the whole K walk and is rounded to bf16
      once (the stock kernel's tile is 128 channels, C re-rounded to bf16 every 64 of K: F32 False, the first set);
      the biases fp32
    - "act": LeakyReLU(0.2) as the conv's epilogue on its finished C tile (conv.cc DC_ACT), per stream
    - "px_stride" on a conv's x and y views: the dense concatenation is one buffer per RDB slot, CAT, of CAT_PX
      channels a pixel: [x 64 | x1 32 | x2 32 | x3 32 | x4 32] (192; with tiles of 128, conv4's 96 zeros after it: 288).
      conv_k reads its first Cin (64, 128, 128, 192, 192: Cin 96 and 160 padded with zero weights) and writes its
      output tile at channel 64 + 32 (k - 1). A conv reads channels it also writes, or an earlier dense block wrote
      (conv2's 96..127, conv4's 160..191), only with zero weights, in 8-channel blocks of their own: what it reads
      there never counts.
    - "axpy" in vae_ew (VEW_ESR): the block residual body + 0.2 rdb3, one rounding. The RDB's own 0.2 is folded into
      conv5's weights and bias (fold), so its residual is a plain add.
Numbers (PROOF.md in the sprint's upscale study): conv_first reads the input as 0..255 (exact in bf16, 1/255 in its
weights), each colour in an 8-channel bfp block of its own and split in two, hi = the value with its last bit
cleared from 128 on and lo = that bit, so the in-core bfp16 conversion keeps both exactly: IN channel 16 c + 8 p
holds colour c, part p (0 hi, 1 lo); conv_first's weights repeat each colour's for its two parts.

Buffers (bf16, NHWC, zero-bordered: dit_conv's layout, a grid G has G + 2 rows of G + 2 pixels and one spare row;
OUT_PX is 64, 128 with tiles of 128):
    IN      T, 64 channels a pixel (48 used)            FEAT   T, OUT_PX (conv_first's 64, then feat + conv_body)
    CAT_A/B/C  T, CAT_PX (the dense concatenations)     C5     T, OUT_PX (conv5's and conv_body's output)
    U1      2T, OUT_PX                                  U2, U3 4T, OUT_PX (x2: U2 at 2T)Programs (lists of ops; an op is [set, stream, [args]], an arg [buffer, byte offset, bytes (0: all)] or [w:<conv>, 0,
0]): "first" (conv_first twice, into FEAT and CAT_A), "block" (one RRDB; its weights are named rdb<r>.conv<k>, the
runner prefixes body.<i>.), "trunk", then "x4" or "x2", whose last op writes the output ("outputs": its buffer, grid
and pixel stride; channels 0..2 are RGB in 0..1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "designs" / "dit_conv"))
sys.path.insert(0, str(HERE / "designs" / "dit_gemm"))

FAMILY = "ESRGAN-NPU2"
FORMAT = "tensorstack-esrgan-kernels-v1"
MANIFEST = "flex_kernels.json"           # pack-kernels.ps1 reads a set's family from it
NF, GC = 64, 32
# The convs' output tile: 32 channels with C in fp32 over the whole K walk (dit_conv's "f32" set), or the stock
# kernel's 128 with C in bf16, re-rounded every 64 of K (F32 False: what the first kernel set was).
F32 = True
N_TILE = 32 if F32 else 128
IN_PX = 64                               # IN's channels a pixel: colour c part p at 16 c + 8 p
CAT_PX = NF + 3 * GC + N_TILE            # conv4 writes N_TILE channels at 160: 192 (288 with tiles of 128)
OUT_PX = max(NF, N_TILE)                 # FEAT, C5, U*: 64 channels padded to the tile (128 with tiles of 128)
RES_SCALE = 0.2
# Tile sizes of the shipped set; the runner takes the largest unless asked. Against the network on the whole image in
# fp32, the fp32 network tiled differs by (x4plus, a 512 x 512 image): T 128 / halo 16 46.3 dB, 128 / 32 51.0 dB,
# 256 / 32 59.0 dB, 256 / 48 63.3 dB; the NPU's own numbers cost about as much as 128 / 16 (PROOF.md).
DEFAULT_TILES = (128, 256)
DEFAULT_HALO = 32                        # input pixels a tile reads past the part of the image it gives
ALIGN = 4096                             # a conv's packed weights start aligned in the weight buffer (XRT views)
SETS = ("conv", "vew")


# ---------------------------------------------------------------------------------------------- buffers and streams

def geom(G: int) -> tuple[int, int]:
    """(rows, pitch) of a zero-bordered buffer of grid G: G + 2 rows of G + 2 pixels, and one spare row."""
    return G + 3, G + 2


def buffers(T: int) -> dict[str, int]:
    """{name: bytes} of a tile of T."""
    def b(G, px):
        r, p = geom(G)
        return r * p * px * 2
    return {"IN": b(T, IN_PX), "FEAT": b(T, OUT_PX), "CAT_A": b(T, CAT_PX), "CAT_B": b(T, CAT_PX),
            "CAT_C": b(T, CAT_PX), "C5": b(T, OUT_PX), "U1": b(2 * T, OUT_PX), "U2": b(4 * T, OUT_PX),
            "U3": b(4 * T, OUT_PX), "DUMMY": 8192}


def view(G: int, px: int, off: int = 0) -> dict:
    return {"off": off, "pitch": geom(G)[1], "border": 1, "px_stride": px}


def conv_spec(G: int, cin: int, x: dict, y: dict, act: int, up: bool = False, cout: int = NF) -> dict:
    """cout: the real output channels, padded to the tile (N_TILE)."""
    s = {"H": G, "W": G, "Cin": cin, "Cout": -(-cout // N_TILE) * N_TILE, "up": up, "x": x, "y": y, "act": act}
    return s | {"f32": 1} if F32 else s


def vew_spec(op: str, T: int, a: dict, b: dict, y: dict, **kw) -> dict:
    sz = lambda v: (T + 2) * v["pitch"] * v["px_stride"]  # noqa: E731
    return {"op": op, "C": NF, "H": T, "W": T, "a": a, "b": b, "y": y, "stats_off": 0, "esr": 1, **kw,
            "sizes": {"X": sz(a), "B": sz(b), "S": 4096, "Y": sz(y)}}


def streams(T: int) -> dict[str, dict[str, dict]]:
    """{set: {stream: spec}} of tile T."""
    k = f"t{T}"
    cat, f128 = view(T, CAT_PX), view(T, OUT_PX)
    conv = {
        f"{k}_first_feat": conv_spec(T, IN_PX, view(T, IN_PX), f128, 0),
        f"{k}_first_cat": conv_spec(T, IN_PX, view(T, IN_PX), cat, 0),
    }
    for j, cin in enumerate((64, 128, 128, 192), 1):
        conv[f"{k}_c{j}"] = conv_spec(T, cin, cat, view(T, CAT_PX, NF + GC * (j - 1)), 1, cout=GC)
    conv[f"{k}_c5"] = conv_spec(T, 192, cat, f128, 0)
    conv[f"{k}_body"] = conv_spec(T, NF, cat, f128, 0)
    conv[f"{k}_up1"] = conv_spec(T, NF, f128, view(2 * T, OUT_PX), 1, up=True)
    conv[f"{k}_up2"] = conv_spec(2 * T, NF, view(2 * T, OUT_PX), view(4 * T, OUT_PX), 1, up=True)
    for s in (2, 4):
        g = view(s * T, OUT_PX)
        conv[f"{k}_hr{s}"] = conv_spec(s * T, NF, g, g, 1)
        conv[f"{k}_last{s}"] = conv_spec(s * T, NF, g, g, 0, cout=3)
    vew = {f"{k}_add": vew_spec("add", T, cat, f128, cat),
           f"{k}_axpy": vew_spec("axpy", T, cat, cat, cat, scale=RES_SCALE),
           f"{k}_trunk": vew_spec("add", T, f128, f128, f128)}
    return {"conv": conv, "vew": vew}


def all_streams(tiles=DEFAULT_TILES) -> dict[str, dict[str, dict]]:
    out = {s: {} for s in SETS}
    for T in tiles:
        for s, v in streams(T).items():
            out[s].update(v)
    return out


def programs(T: int) -> dict[str, list]:
    k = f"t{T}"
    W = lambda name: [f"w:{name}", 0, 0]  # noqa: E731
    B = lambda name: [name, 0, 0]  # noqa: E731
    first = [["conv", f"{k}_first_feat", [B("IN"), W("conv_first"), B("FEAT")]],
             ["conv", f"{k}_first_cat", [B("IN"), W("conv_first"), B("CAT_A")]]]
    block = []
    for r, (x, out) in enumerate((("CAT_A", "CAT_B"), ("CAT_B", "CAT_C"), ("CAT_C", "CAT_B")), 1):
        for j in range(1, 5):
            block.append(["conv", f"{k}_c{j}", [B(x), W(f"rdb{r}.conv{j}"), B(x)]])
        block.append(["conv", f"{k}_c5", [B(x), W(f"rdb{r}.conv5"), B("C5")]])
        block.append(["vew", f"{k}_add", [B(x), B("C5"), B("DUMMY"), B(out)]])
    block.append(["vew", f"{k}_axpy", [B("CAT_A"), B("CAT_B"), B("DUMMY"), B("CAT_A")]])
    trunk = [["conv", f"{k}_body", [B("CAT_A"), W("conv_body"), B("C5")]],
             ["vew", f"{k}_trunk", [B("FEAT"), B("C5"), B("DUMMY"), B("FEAT")]]]
    x4 = [["conv", f"{k}_up1", [B("FEAT"), W("conv_up1"), B("U1")]],
          ["conv", f"{k}_up2", [B("U1"), W("conv_up2"), B("U2")]],
          ["conv", f"{k}_hr4", [B("U2"), W("conv_hr"), B("U3")]],
          ["conv", f"{k}_last4", [B("U3"), W("conv_last"), B("U2")]]]
    x2 = [["conv", f"{k}_up1", [B("FEAT"), W("conv_up1"), B("U1")]],
          ["conv", f"{k}_hr2", [B("U1"), W("conv_hr"), B("U2")]],
          ["conv", f"{k}_last2", [B("U2"), W("conv_last"), B("U1")]]]
    return {"first": first, "block": block, "trunk": trunk, "x4": x4, "x2": x2}


def schedule(T: int) -> dict:
    """What the runner reads of tile T (schedule_esrgan_t<T>.json)."""
    r1, p1 = geom(T)
    return {"format": FORMAT, "tile": T, "cout_tile": N_TILE, "bias": "f32" if F32 else "bf16",
            "buffers": buffers(T), "programs": programs(T),
            "input": {"buffer": "IN", "pitch": p1, "px_stride": IN_PX, "layout": "rgb 16c + 8p, p 0 hi 1 lo, 0..255"},
            "outputs": {"x4": {"buffer": "U2", "grid": 4 * T, "pitch": geom(4 * T)[1], "px_stride": OUT_PX},
                        "x2": {"buffer": "U1", "grid": 2 * T, "pitch": geom(2 * T)[1], "px_stride": OUT_PX}}}


# ---------------------------------------------------------------------------------------------- weights

def model_config(sd: dict) -> tuple[int, int]:
    """(blocks, scale) of an RRDBNet state dict with BasicSR's names (sd.cpp's detect_from_weights)."""
    nb = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("body."))
    scale = 4 if "conv_up2.weight" in sd else 2 if "conv_up1.weight" in sd else 1
    return nb, scale


def conv_order(nb: int, scale: int) -> list[str]:
    """The convs in the weight buffer's order (upscaler.cpp packs them in the same)."""
    names = ["conv_first"] + [f"body.{i}.rdb{r}.conv{j}" for i in range(nb) for r in (1, 2, 3) for j in range(1, 6)]
    names += ["conv_body", "conv_up1"] + (["conv_up2"] if scale == 4 else []) + ["conv_hr", "conv_last"]
    return names


def conv_weights(sd: dict, name: str) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """(w, b, the input tensor's channels, up) of a conv as the kernel takes them: conv_first's for IN's layout and
    0..255, conv5's with 0.2 folded."""
    w = np.asarray(sd[name + ".weight"], np.float32)
    b = np.asarray(sd[name + ".bias"], np.float32)
    if name == "conv_first":
        wi = np.zeros((w.shape[0], IN_PX, 3, 3), np.float32)
        for c in range(3):
            for p in range(2):
                wi[:, 16 * c + 8 * p] = w[:, c] / np.float32(255.0)
        return wi, b, IN_PX, False
    if name.endswith(".conv5"):
        return w * np.float32(RES_SCALE), b * np.float32(RES_SCALE), 192, False
    if ".rdb" in name:
        j = int(name[-1])
        return w, b, (64, 128, 128, 192)[j - 1], False
    return w, b, NF, name in ("conv_up1", "conv_up2")


def pack_model(sd: dict) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """The weight buffer and {conv: (byte offset, bytes)}."""
    import conv_pack
    nb, scale = model_config(sd)
    parts, table, off = [], {}, 0
    for name in conv_order(nb, scale):
        w, b, cin, up = conv_weights(sd, name)
        p = conv_pack.pack_conv(w, b, 9, up, cin, N_TILE, F32)
        table[name] = (off, int(p.size))
        pad = -p.size % ALIGN
        parts.append(np.concatenate([p, np.zeros(pad, np.uint8)]))
        off += p.size + pad
    return np.concatenate(parts), table


# ---------------------------------------------------------------------------------------------- input and tiles

def split_input(rgb: np.ndarray) -> np.ndarray:
    """[h, w, 3] uint8 -> [h, w, IN_PX] float32: colour c's hi (its last bit cleared from 128 on) at 16 c, lo at
    16 c + 8."""
    v = rgb.astype(np.int32)
    hi = np.where(v >= 128, v & ~1, v)
    out = np.zeros(rgb.shape[:2] + (IN_PX,), np.float32)
    for c in range(3):
        out[..., 16 * c] = hi[..., c]
        out[..., 16 * c + 8] = v[..., c] - hi[..., c]
    return out


def tile_starts(n: int, T: int, halo: int) -> list[int]:
    """Tile origins along an axis of n >= T pixels: every T - 2 halo, the last one ending at n."""
    if n <= T:
        return [0]
    step = T - 2 * halo
    s = list(range(0, n - T, step)) + [n - T]
    return sorted(set(s))


def ramp_weights(starts: list[int], n: int, T: int, halo: int, scale: int) -> list[np.ndarray]:
    """Per tile, its blend weight over its T * scale output pixels along an axis: at an edge another tile overlaps,
    0 over the outer halo / 2 input pixels, then rising over the next halo; 1 elsewhere (upscaler.cpp's)."""
    m, r = halo // 2, halo
    out = []
    for i, s in enumerate(starts):
        x = (np.arange(T * scale) + 0.5) / scale            # input pixel coordinate of each output pixel
        w = np.ones(T * scale)
        if i > 0:
            w *= np.clip((x - m) / r, 0, 1)
        if i + 1 < len(starts):
            w *= np.clip((T - m - x) / r, 0, 1)
        out.append(w)
    return out


def bf(x) -> np.ndarray:
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


if __name__ == "__main__":
    for T in DEFAULT_TILES:
        st = streams(T)
        mb = sum(buffers(T).values()) / 2 ** 20
        n = {k: len(v) for k, v in st.items()}
        print(f"t{T}: streams {n}, activations {mb:.0f} MiB; block program {len(programs(T)['block'])} ops")

r"""Host packing for dit_conv's weights: what make_test.py tests is what the model packer ships.

pack_conv(w, b, taps, up) -> uint8, per virtual output-channel tile v (128 channels; with
`up`, v = phase * (Cout/128) + channel tile):
    one bias object   1024 v8bfp16ebs8 elements (9216 bytes): the tile's 128 biases as
                      raw bf16 in the first 256 bytes, zeros after (conv.cc)
    the K walk        dit_gemm's pack_b of the [K, 128] weight slice, K ordered
                      (cin chunk of 64, ky, kx, channel) -- the band readers' order
Cin is zero-padded to a multiple of 64 and Cout to one of 128.

`up` (nearest 2x upsample, then the conv) is computed on the source grid as 4 output
phases (py, px). Output row 2y + py reads upsampled row 2y + py - 1 + ky, which is source
row y - 1 + sy with sy = (py + ky + 1) // 2; so each phase is a 3x3 conv on the source
whose tap (sy, sx) is the sum of the original taps that land on it (4 of its 9 taps are
non-zero).

pack_conv_two is a TWO set's ("two", mm_two.cc): the same tiles and K order, every B object
twice as long, its blocks [column pair][k block][column][hi, lo][8 output channels][9 bytes]
with hi = bfp16(w) and lo = bfp16(w - hi).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dit_gemm"))
from pack import bfp16ebs8_decode, bfp16ebs8_encode, pack_b, unpack_b  # noqa: E402

K_T, N_T = 64, 128
B_OBJ = 9216            # bytes of one 64 x 128 bfp16ebs8 B object


# An F32 set's tiles (dit_conv.py "f32"): n_t = 32 output channels, pack_b's layout at that width, and the bias
# object (as large as a B object, 64 x n_t x 9 / 8 bytes) holding the biases as fp32. n_t = 128 is pack_b itself.
def _pack_b_n(b: np.ndarray, n_t: int) -> np.ndarray:
    if n_t == N_T:
        return pack_b(b)
    K, N = b.shape
    t = np.asarray(b, np.float32).reshape(K // K_T, K_T // 8, 8, N // n_t, n_t // 8, 8)
    return bfp16ebs8_encode(t.transpose(3, 0, 4, 1, 5, 2).reshape(-1))


def _unpack_b_n(packed: np.ndarray, K: int, n_t: int) -> np.ndarray:
    if n_t == N_T:
        return unpack_b(packed, K, n_t)
    t = bfp16ebs8_decode(packed).reshape(1, K // K_T, n_t // 8, K_T // 8, 8, 8)
    return t.transpose(1, 3, 5, 0, 2, 4).reshape(K, n_t)


def pad_channels(w: np.ndarray, b: np.ndarray, cin: int | None = None, n_t: int = N_T):
    """Zero-pad Cout to a multiple of 128 (n_t) and Cin to a multiple of 64 (or to `cin`, the
    input tensor's channel count, when it has more)."""
    co, ci = w.shape[:2]
    cop, cip = -(-co // n_t) * n_t, max(-(-ci // K_T) * K_T, cin or 0)
    wp = np.zeros((cop, cip) + w.shape[2:], np.float32)
    wp[:co, :ci] = w
    bp = np.zeros(cop, np.float32)
    bp[:co] = b
    return wp, bp


def phase_weights(w: np.ndarray) -> np.ndarray:
    """[Cout, Cin, 3, 3] -> [4 phases (py, px), Cout, Cin, 3 sy, 3 sx]."""
    out = np.zeros((4,) + w.shape, np.float64)
    for py in range(2):
        for px in range(2):
            for ky in range(3):
                for kx in range(3):
                    sy, sx = (py + ky + 1) // 2, (px + kx + 1) // 2
                    out[2 * py + px, :, :, sy, sx] += w[:, :, ky, kx]
    return out


def k_rows(w: np.ndarray) -> np.ndarray:
    """[Cout, Cin, kh, kw] -> [K, Cout], K = (cin chunk, ky, kx, channel in chunk)."""
    co, ci, kh, kw = w.shape
    t = w.reshape(co, ci // K_T, K_T, kh, kw).transpose(1, 3, 4, 2, 0)
    return t.reshape(ci * kh * kw, co)


def pack_conv(w: np.ndarray, b: np.ndarray, taps: int = 9, up: bool = False,
              cin: int | None = None, n_t: int = N_T, f32_bias: bool = False) -> np.ndarray:
    """One conv (w [Cout, Cin, kh, kw], b [Cout]); `up`: nearest-2x upsample first;
    `cin`: the input tensor's channel count if it is padded beyond the weights'; n_t, f32_bias: an F32 set's
    tiles (above)."""
    w = np.asarray(w, np.float32)
    assert w.shape[2] * w.shape[3] == taps, (w.shape, taps)
    if up:
        return pack_conv_phases(phase_weights(w), np.stack([np.asarray(b)] * 4), cin, n_t, f32_bias)
    return pack_conv_phases(w[None], np.asarray(b)[None], cin, n_t, f32_bias)


def pack_conv_phases(wp: np.ndarray, bp: np.ndarray, cin: int | None = None, n_t: int = N_T,
                     f32_bias: bool = False) -> np.ndarray:
    """Per-phase weights wp [phases, Cout, Cin, kh, kw] and biases bp [phases, Cout]:
    virtual tile v = phase * (Cout/128) + channel tile (dit_conv.py's "up")."""
    out = []
    b_obj = K_T * n_t * 9 // 8
    for w, b in zip(wp, bp):
        w, b = pad_channels(np.asarray(w, np.float32), np.asarray(b, np.float32), cin, n_t)
        m = k_rows(w)
        for ct in range(m.shape[1] // n_t):
            bias = np.zeros(b_obj, np.uint8)
            if f32_bias:
                bias[:4 * n_t] = b[ct * n_t:(ct + 1) * n_t].astype(np.float32).view(np.uint8)
            else:
                bias[:2 * n_t] = b[ct * n_t:(ct + 1) * n_t].astype(bfloat16).view(np.uint8)
            out += [bias, _pack_b_n(m[:, ct * n_t:(ct + 1) * n_t], n_t)]
    return np.concatenate(out)


def unpack_conv(packed: np.ndarray, cin: int, cout: int, taps: int = 9, up: bool = False, n_t: int = N_T,
                f32_bias: bool = False):
    """The weights and biases the kernel uses: ([phases, Cout, Cin_pad, kh, kw] float64,
    [phases, Cout_pad] float64 bf16 (f32_bias: fp32) biases). cin/cout are the padded counts."""
    k = cin * taps
    b_obj = K_T * n_t * 9 // 8
    per = b_obj + k * n_t * 9 // 8
    n_ph = 4 if up else 1
    kh = 3 if taps == 9 else 1
    ws = np.zeros((n_ph, cout, cin, kh, kh))
    bias = np.zeros((n_ph, cout))
    for p in range(n_ph):
        for ct in range(cout // n_t):
            blk = packed[(p * (cout // n_t) + ct) * per:][:per]
            if f32_bias:
                bias[p, ct * n_t:(ct + 1) * n_t] = blk[:4 * n_t].view(np.float32)
            else:
                bias[p, ct * n_t:(ct + 1) * n_t] = (blk[:2 * n_t].view(np.uint16).astype(np.uint32)
                                                     << 16).view(np.float32)
            m = _unpack_b_n(blk[b_obj:], k, n_t)                 # [K, n_t]
            t = m.reshape(cin // K_T, kh, kh, K_T, n_t).transpose(4, 0, 3, 1, 2)
            ws[p, ct * n_t:(ct + 1) * n_t] = t.reshape(n_t, cin, kh, kh)
    return ws, bias


def _pack_two_tile(b: np.ndarray) -> np.ndarray:
    """One channel tile [K, n_t] in two bfp16 terms, a B object per K_T rows (the module docstring's order)."""
    K, N = b.shape
    t = np.asarray(b, np.float32).reshape(K // K_T, K_T // 8, 8, N // 16, 2, 8)
    t = np.ascontiguousarray(t.transpose(0, 3, 1, 4, 5, 2))       # [obj, pair, k block, column, 8 n, 8 k]
    hi = bfp16ebs8_encode(t.reshape(-1))
    lo = bfp16ebs8_encode((t.reshape(-1).astype(np.float64) - bfp16ebs8_decode(hi)).astype(np.float32))
    return np.stack([hi.reshape(-1, 72), lo.reshape(-1, 72)], 1).reshape(-1)


def _unpack_two_tile(packed: np.ndarray, K: int, n_t: int) -> np.ndarray:
    """What the kernel multiplies by: hi + lo as float64 [K, n_t]."""
    q = packed.reshape(-1, 2, 72)
    t = bfp16ebs8_decode(q[:, 0].reshape(-1)) + bfp16ebs8_decode(q[:, 1].reshape(-1))
    t = t.reshape(K // K_T, n_t // 16, K_T // 8, 2, 8, 8)
    return t.transpose(0, 2, 5, 1, 3, 4).reshape(K, n_t)


def pack_conv_two(wp: np.ndarray, bp: np.ndarray, n_t: int = 32) -> np.ndarray:
    """A TWO set's conv: per phase weights wp [phases, Cout, Cin, kh, kw] (Cin a multiple of 64, Cout of n_t) and
    biases bp [phases, Cout]; virtual tile v = phase * (Cout / n_t) + channel tile. Per tile the bias object (a B
    object's bytes, the biases as fp32 at its start), then its K walk."""
    out = []
    b_obj = K_T * n_t * 9 // 8 * 2
    for w, b in zip(wp, bp):
        assert w.shape[1] % K_T == 0 and w.shape[0] % n_t == 0, w.shape
        m = k_rows(np.asarray(w, np.float32))
        for ct in range(m.shape[1] // n_t):
            bias = np.zeros(b_obj, np.uint8)
            bias[:4 * n_t] = np.asarray(b[ct * n_t:(ct + 1) * n_t], np.float32).view(np.uint8)
            out += [bias, _pack_two_tile(m[:, ct * n_t:(ct + 1) * n_t])]
    return np.concatenate(out)


def unpack_conv_two(packed: np.ndarray, phases: int, cin: int, cout: int, kh: int, kw: int, n_t: int = 32):
    """(weights [phases, Cout, Cin, kh, kw] float64, biases [phases, Cout]) as the kernel uses them."""
    k = cin * kh * kw
    b_obj = K_T * n_t * 9 // 8 * 2
    per = b_obj + k * n_t * 9 // 8 * 2
    ws, bias = np.zeros((phases, cout, cin, kh, kw)), np.zeros((phases, cout))
    for v in range(phases * (cout // n_t)):
        p, ct = divmod(v, cout // n_t)
        blk = packed[v * per:(v + 1) * per]
        bias[p, ct * n_t:(ct + 1) * n_t] = blk[:4 * n_t].view(np.float32)
        t = _unpack_two_tile(blk[b_obj:], k, n_t).reshape(cin // K_T, kh, kw, K_T, n_t).transpose(4, 0, 3, 1, 2)
        ws[p, ct * n_t:(ct + 1) * n_t] = t.reshape(n_t, cin, kh, kw)
    return ws, bias

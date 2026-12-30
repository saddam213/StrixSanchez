r"""h3v_vae_pipeline: the 36 blocks of MiniMax-H3's video decoder (MiniMaxH3VideoViTDecoder3d, the ViT h3v_vae.hpp runs
on the CPU) on the NPU -- a configuration of its own in MiniMax-H3-Video's kernel set ("vae", as Z-Image's VAE is one of
its set), on the kernels the DiT runs on as they are (dit_gemm, dit_fa at head dim 128 with DF_GAP, dit_ew built
EW_EL=2688 EW_ROPE=h3v): no kernel source of its own. The ends stay the CPU's (h3v_vae.hpp: the tiles and clips, proj_in,
the registers, LayerNorm and proj_out, the stitch and the blends), and so does the whole decoder where the kernel set or
the bundle has no such configuration. Read h3v_pipeline and h3_pipeline first.

The block (h3v_vae.hpp's header has the module): hidden 2048, 32 heads of 64, SwiGLU 8192, pre-norm, biases on every
Linear; the RMSNorm weights, the LayerScale and the norms' affines are already folded into the Linears of the bundle's
vae_decoder.bin (export_h3v_vae.py), which is where these weights are read from:
    n = RMSNorm(x)                                                  (no weight, eps 1e-5)
    x += out(attn(qkv(n)))                                          q / k RMSNorm per head of 64 (no weight), RoPE
    n = RMSNorm(x)
    x += ff_out(value silu(gate)), [value | gate] = ff_in(n)
A tile-clip is 7 latent frames of a 16 x 16 tile (1792 tokens, frame-major, then row-major), 4 registers and a zero
token: 1797 rows that attend to each other and to nothing else. Every tile of a video whose sides are at least 256 px
is 16 x 16 (the decoder's tiles are 256 px), so this is the only shape here: a smaller video is the CPU's.

How a block of that shape runs on kernels made for hidden 5376 and heads of 128: by zero padding, which none of the
operations sees (it is what H3-Image's own q / k slots 56-62 and dit_fa's `--pad-from` test do).
    rows      a unit is 2048 rows: [4 registers | zero token | 1792 tokens | 251 padding], the rows that are not turned
              first (the kernel's text range); UNITS units side by side make the configuration's M = 8192 rows. The
              GEMMs, the norms and the residuals run over all M rows at once, the q / k operation and the attention
              once per unit on its rows (valid length 1797, built into the stream: no head kernels).
    X, Y      rows 6144 apart as the DiT's, the 2048 values first, zeros after. X holds the residual stream times
              X_SCALE = sqrt(5376 / 2048) (the engine writes it so and divides what it reads back; out and ff_out,
              which add to it, carry the factor in their weights), because of the norm:
    norm      rms2 over the row's two elements of 2688 (5376 values, 3328 of them zero): of X_SCALE x it is X_SCALE
              times the model's RMSNorm of x, with the model's eps exactly (the mean over 5376 of the scaled squares
              is the mean over 2048 of x's); 1 / X_SCALE is folded into the weights that read the normed rows
              (NORM_FOLD). S = 1; H = 1 at column 2048: N1's ones column, the biases' row of the two GEMMs that read
              N1 (K 2560).
    q, k      a head of 64 in a slot of 128 (head_map): its 24 rotated pairs (i, i + 24) as the kernel's interleaved
              pairs (2 p, 2 p + 1) of the axis blocks t, h, w (16 pairs each: the first 8 used), its 16 plain dims at
              96..111, zeros elsewhere. 32 slots of the 42 of two elements: QKV = [q 5376 | k 5376 | v 4096 | zero]
              (15360). The projection's q and k outputs are times QK_FOLD = sqrt(2), so that the per-slot RMSNorm of
              128 is sqrt(2) times the head's of 64 with the model's eps exactly; dit_fa divides the scores by
              sqrt(128), not 8: together a factor sqrt(2), taken out by the k norm weight WK = 181 / 256.
    RoPE      qk "h3v" with a request element of this decoder's (rope_request): rows < 5 are its text range, whose
              tables in the static element are the identity; the tokens are its video rows (grid 16 x 16, 7 frames),
              the angle of axis a's frequency j at position p being 2 pi inv_j (2 (p + 1/2) / n - 1), linear in p, so
              the kernel's tables hold its origin (LT, BH, BW) and steps (FS5 and FBIT for the frames, DBIT for rows
              and columns); lanes 8..15 of a block are zero dims and turn by nothing. The request never changes, so
              the whole PARAMS buffer is static: nothing is written per decode.
    v, O      a head's 64 values, then 64 zeros: the attention's output has the same form, which the out GEMM reads
              gathered (the first 64 of every 128). O rows are 5120 apart: column 4096 (the gather's 2048) is a ones
              column the host writes once, the out bias' row. FF rows are 17408 apart for the same reason: the SwiGLU
              GEMM writes 16384, the ones column is 16384 (the gather's 8192).
The weights are packed like the DiT's (bfp16ebs8): vae_decoder_npu.bin, a buffer per block (W<i>: qkv, o, ffin, ffout).

Per decode call the engine writes the units' rows into X (bf16), replays the schedule and reads X back: the residual
stream is bf16 here, fp32 on the CPU.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import h3v_pipeline as hv  # noqa: E402  (the kernel set's widths and dit_ew stream specs)
import klein_pipeline as kp  # noqa: E402

FAMILY = hv.FAMILY

# ---------------------------------------------------------------------------- shape

# The decoder (bundle.json "vae_video": check_entry)
D, HEADS, HD, FFN, LAYERS = 2048, 32, 64, 8192, 36
REGISTERS, ROPE_DIMS, AXES, THETA, EPS = 4, 48, 3, 100.0, 1e-5
ROPE_FREQS = ROPE_DIMS // (2 * AXES)         # 8 frequencies an axis
CLIP, TILE = 7, 16                           # a tile-clip: latent frames, latents a side
R = TILE * 16                                # the configuration's name: vae256 (the tile's pixels)
TOKENS = CLIP * TILE * TILE                  # 1792
SPECIAL = REGISTERS + 1                      # the registers and the zero token: the rows that are not turned
USED = SPECIAL + TOKENS                      # 1797: the attention's valid length
UNIT_ROWS = 2048                             # a unit's rows (dit_fa: tokens % 512)
UNITS = 4                                    # tile-clips a pass
M = UNITS * UNIT_ROWS

# The kernel set's (h3v_pipeline's): dit_ew's element, a head slot, X / Y and N1 rows
EL, SLOT, EL_SLOTS = hv.EL, hv.HD, hv.EL_HEADS
X_LD, N1_LD = hv.X_LD, hv.K_LD
QK_ELEMS = -(-HEADS // EL_SLOTS)             # 2 elements of 21 slots hold the 32 heads
ONE_COL = D                                  # N1's ones column (the norm's shift)
K_IN = D + 512                               # the GEMMs over N1: 2048 values, the ones column, zeros
K_COL, V_COL = QK_ELEMS * EL, 2 * QK_ELEMS * EL
QKV_LD = 15360                               # [q 5376 | k 5376 | v 4096 | 512 zero] (dit_gemm N % 1024)
O_ONE, O_LD = HEADS * SLOT, HEADS * SLOT + 1024      # the out GEMM's gathered K 2560: its ones column at 4096
K_O = O_LD // 2
FF_ONE, FF_LD = 2 * FFN, 2 * FFN + 1024      # the SwiGLU rows and the ff_out GEMM's ones column (gathered K 8704)
K_FFOUT = FF_LD // 2
X_SCALE = math.sqrt(2.0 * EL / D)            # X's values over the model's residual stream
NORM_FOLD = 1.0 / X_SCALE                    # the model's normed value over the kernel's
QK_FOLD = math.sqrt(SLOT / HD)               # the q and k projections' outputs over the model's
WQ, WK = 1.0, 181.0 / 256.0                  # the q / k norm weights: WQ WK = 1 / sqrt(2) to 1e-4 (bf16 values)

assert QK_ELEMS * EL_SLOTS >= HEADS and V_COL + HEADS * SLOT <= QKV_LD and QKV_LD % 1024 == 0
assert K_IN % 512 == 0 and K_O % 512 == 0 and K_FFOUT % 512 == 0 and D % 1024 == 0 and (2 * FFN) % 1024 == 0

# dit_ew's build and dit_fa's head dimension: the kernel set's own
EW_ENV, FA_HD = hv.EW_ENV, hv.FA_HD


def clip_span(e: dict) -> int:
    """Latent frames of a clip (h3v_vae.hpp clips_of: the step of clip_length frames and its overlap)."""
    ts = e["temporal_scale"]
    step = (e["clip_length"] + ts - 1) // ts
    return step + (step - e["token_drop"] % step) % step


def check_entry(e: dict) -> None:
    """Refuse a "vae_video" entry that is not the decoder this plan is of."""
    want = {"kind": "h3_vit_video", "dim": D, "layers": LAYERS, "heads": HEADS, "head_dim": HD, "ffn": FFN,
            "registers": REGISTERS, "rope_dims": ROPE_DIMS, "rope_axes": AXES, "rope_theta": THETA, "eps": EPS}
    bad = {k: e.get(k) for k, v in want.items() if e.get(k) != v}
    if bad or e["tile"] // e["scale"] != TILE or clip_span(e) != CLIP:
        raise ValueError(f"the vae_video entry is not this plan's decoder: {bad or 'tile or clip'}")


# ---------------------------------------------------------------------------- packing

def head_map() -> np.ndarray:
    """[64]: a head's dim d is dim head_map()[d] of its slot of 128: pair (p, p + 24), p = 8 a + j (axis a, frequency
    j), at (2 q, 2 q + 1), q = 16 a + j (the kernel's pair q of block a); the plain dims 48..63 at 96..111."""
    half = ROPE_DIMS // 2
    out = np.zeros(HD, np.int64)
    for a in range(AXES):
        for j in range(ROPE_FREQS):
            out[a * ROPE_FREQS + j] = 2 * (hv.ROPE_FREQS * a + j)
            out[a * ROPE_FREQS + j + half] = 2 * (hv.ROPE_FREQS * a + j) + 1
    out[ROPE_DIMS:] = hv.ROT + np.arange(HD - ROPE_DIMS)
    return out


def qk_cols() -> np.ndarray:
    """[2048]: the column of q's (or k's) output h * 64 + d within its 5376."""
    return (np.arange(HEADS)[:, None] * SLOT + head_map()[None, :]).reshape(-1)


def v_cols() -> np.ndarray:
    """[2048]: the column of v's output (and of the attention's) h * 64 + d: the first 64 of its head's 128."""
    return (np.arange(HEADS)[:, None] * SLOT + np.arange(HD)[None, :]).reshape(-1)


def _qkv(g, i: int) -> np.ndarray:
    """The fused [q | k | v] projection over an N1 row (the bias at its ones column), q and k in head slots."""
    w, b = g(f"blocks.{i}.qkv.weight"), g(f"blocks.{i}.qkv.bias")
    cols = np.concatenate([qk_cols(), K_COL + qk_cols(), V_COL + v_cols()])
    fold = np.concatenate([np.full(2 * D, QK_FOLD), np.ones(D)]).astype(np.float32)
    out = np.zeros((K_IN, QKV_LD), np.float32)
    out[:D, cols] = w.T * np.float32(NORM_FOLD) * fold
    out[ONE_COL, cols] = b * fold
    return out


def _o(g, i: int) -> np.ndarray:
    """out over the attention's gathered row (the bias at the ones column, gathered index 2048), times X_SCALE."""
    out = np.zeros((K_O, D), np.float32)
    out[:D] = g(f"blocks.{i}.out.weight").T * np.float32(X_SCALE)
    out[D] = g(f"blocks.{i}.out.bias") * np.float32(X_SCALE)
    return out


def _ffin(g, i: int) -> np.ndarray:
    """ff_in ([value 8192 | gate 8192] outputs) as dit_gemm's SwiGLU input (gate, then up), the bias at N1's ones
    column."""
    w, b = g(f"blocks.{i}.ff_in.weight"), g(f"blocks.{i}.ff_in.bias")
    out = np.zeros((K_IN, 2 * FFN), np.float32)
    out[:D, :FFN], out[:D, FFN:] = w[FFN:].T * np.float32(NORM_FOLD), w[:FFN].T * np.float32(NORM_FOLD)
    out[ONE_COL, :FFN], out[ONE_COL, FFN:] = b[FFN:], b[:FFN]
    return kp._pack().interleave_swiglu(out)


def _ffout(g, i: int) -> np.ndarray:
    """ff_out over the SwiGLU's gathered row (the bias at the ones column, gathered index 8192), times X_SCALE."""
    out = np.zeros((K_FFOUT, D), np.float32)
    out[:FFN] = g(f"blocks.{i}.ff_out.weight").T * np.float32(X_SCALE)
    out[FFN] = g(f"blocks.{i}.ff_out.bias") * np.float32(X_SCALE)
    return out


# A block's packed weights in its buffer W<i>, in order: (name, K, N, builder(get, block) -> float32 [K, N]); get reads
# the decoder's folded tensors (vae_decoder.bin's) as float32 in PyTorch's shapes.
BLOCK_WEIGHTS = (("qkv", K_IN, QKV_LD, _qkv), ("o", K_O, D, _o), ("ffin", K_IN, 2 * FFN, _ffin),
                 ("ffout", K_FFOUT, D, _ffout))


def weight_table() -> tuple[dict[str, tuple[int, int]], int]:
    """{name: (byte offset in a block's buffer, bytes)}, a block's bytes; every weight starts on a 4 KiB page."""
    table, off = {}, 0
    for name, K, N, _ in BLOCK_WEIGHTS:
        nb = K * N * 9 // 8
        assert nb % hv.hp.PAGE == 0, (name, nb)
        table[name] = (off, nb)
        off += nb
    return table, off


def block_tensor_names(i: int) -> list[str]:
    return [f"blocks.{i}.{n}.{p}" for n in ("qkv", "out", "ff_in", "ff_out") for p in ("weight", "bias")]


def pack_block(get, i: int) -> np.ndarray:
    """Block i's buffer (uint8): its four weights packed by dit_gemm's pack_b."""
    pack = kp._pack()
    return np.concatenate([pack.pack_b(build(get, i)) for _, _, _, build in BLOCK_WEIGHTS])


# ---------------------------------------------------------------------------- parameters

PARAM_SLOTS = [("norm", 6), ("gate", 2), ("qk", 4)]      # elements: rms2 [slack | S 2 | H 2 | slack], gadd [g 2], qk


def ew_params():
    return hv.ew_params()


def inv_freq() -> np.ndarray:
    """[8] float32: the module's inv_freq, 1 / theta^(j / 8)."""
    t = np.arange(ROPE_FREQS, dtype=np.float32) * np.float32(2 * AXES / ROPE_DIMS)
    return (np.float32(1) / np.power(THETA, t.astype(np.float64)).astype(np.float32)).astype(np.float32)


def _turn(p: float) -> np.ndarray:
    """A table of the request: cos[16] | sin[16] of 2 pi p inv_j for the 8 lanes in use, the identity after."""
    ang = np.zeros(hv.ROPE_FREQS)
    ang[:ROPE_FREQS] = 2.0 * math.pi * p * inv_freq().astype(np.float64)
    return np.concatenate([np.cos(ang), np.sin(ang)])


def rope_request() -> np.ndarray:
    """The qk run's request element (make_test.h3v_rope_request's words) for a unit's rows: rows < SPECIAL the text
    range (a0 = v0 = SPECIAL, no audio rows), then the tokens (f, r, c) of CLIP frames of TILE x TILE. Position n of
    an axis of length len is 2 (n + 1/2) / len - 1 turns of 2 pi inv_j: LT, BH and BW hold position 0's, FS5[m] m
    frames, FBIT[k] 5 2^k frames, DBIT[k] 2^k rows or columns."""
    ewp = ew_params()
    tab = np.zeros(ewp.H3V_REQ_WORDS, np.float32)
    hdr = {"grid_w": TILE, "grid_h": TILE, "tpf": TILE * TILE, "F": CLIP, "A": 0, "P": 0, "n_txt": SPECIAL,
           "a0": SPECIAL, "v0": SPECIAL, "N": TOKENS, "L": 0}
    tab[:16].view(np.int32)[:len(ewp.H3V_HDR)] = [hdr[k] for k in ewp.H3V_HDR]

    def put(word, p):
        tab[word:word + 32] = _turn(p).astype(np.float32)

    put(ewp.H3V_T_LT, 1.0 / CLIP - 1.0)
    put(ewp.H3V_T_BH, 1.0 / TILE - 1.0)
    put(ewp.H3V_T_BW, 1.0 / TILE - 1.0)
    put(ewp.H3V_T_BWR, 0.0)
    for k in range(ewp.H3V_DBITS):
        put(ewp.H3V_T_DBIT + 32 * k, 2.0 ** k * 2.0 / TILE)
    for k in range(ewp.H3V_FBITS):
        put(ewp.H3V_T_FBIT + 32 * k, 5.0 * 2.0 ** k * 2.0 / CLIP)
    for m in range(len(ewp.H3V_S5)):
        put(ewp.H3V_T_FS5 + 32 * m, m * 2.0 / CLIP)
    out = np.zeros(EL, bfloat16)
    out[:2 * tab.size] = tab.view(np.uint16).view(bfloat16)
    return out


def qk_params() -> np.ndarray:
    """The qk run's two elements (make_test.h3v_qk_params' layout): the static one holds wq | wk (WQ, WK on every dim)
    and BIT[k], k < 11, all the identity (the special rows are not turned); then the request."""
    ewp = ew_params()
    ident = np.tile(np.concatenate([np.ones(16), np.zeros(16)]), ewp.H3V_TBITS).astype(np.float32)
    out = np.zeros(2 * EL, bfloat16)
    out[:SLOT], out[SLOT:2 * SLOT] = bfloat16(WQ), bfloat16(WK)
    out[2 * SLOT:2 * SLOT + 2 * ident.size] = ident.view(np.uint16).view(bfloat16)
    out[EL:] = rope_request()
    return out


def norm_params() -> np.ndarray:
    """The rms2 run's four elements: S = 1; H = 1 at N1's ones column, 0 elsewhere."""
    out = np.zeros((4, EL), bfloat16)
    out[:2] = bfloat16(1.0)
    out[2, ONE_COL] = bfloat16(1.0)
    return out


def gate_params() -> np.ndarray:
    """The gadd run: 1 over the 2048 values (the LayerScale is in the weights), 0 over the padding."""
    out = np.zeros(2 * EL, bfloat16)
    out[:D] = bfloat16(1.0)
    return out


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(PARAM_SLOTS, EL)


def fill_params() -> np.ndarray:
    """PARAMS (bf16): the three runs every block shares. Nothing in it depends on the video."""
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    put("norm", norm_params().ravel())
    put("qk", qk_params())
    off = table["gate"][0] // 2
    out[off:off + 2 * EL] = gate_params()
    return out


def row_angles() -> np.ndarray:
    """[UNIT_ROWS, 24] float64: the module's angle of each row's pair p = 8 a + j as it computes them (float32): 0 for
    the special rows; the padding rows continue the frames (finite, never read)."""
    inv = inv_freq()
    out = np.zeros((UNIT_ROWS, AXES * ROPE_FREQS), np.float64)
    k = np.arange(UNIT_ROWS - SPECIAL)
    at = (k // (TILE * TILE), k // TILE % TILE, k % TILE)
    for a, n in enumerate((CLIP, TILE, TILE)):
        pos = np.float32(2) * ((at[a].astype(np.float32) + np.float32(0.5)) / np.float32(n)) - np.float32(1)
        ang = (np.float32(2.0 * math.pi) * pos)[:, None] * inv[None, :]
        out[SPECIAL:, a * ROPE_FREQS:(a + 1) * ROPE_FREQS] = ang.astype(np.float32)
    return out


# ---------------------------------------------------------------------------- schedule

def plan() -> fx.ZPlan:
    """The configuration: the 36 blocks over UNITS units, from X (the host's rows) back into X."""
    pl = fx.ZPlan(R, 0)
    B = pl.buffers
    for n, ld in {"X": X_LD, "N1": N1_LD, "QKV": QKV_LD, "O": O_LD, "Y": X_LD, "FF": FF_LD}.items():
        B[n] = M * ld * 2
    B["DUMMY"] = EL * 2
    wtab, wbytes = weight_table()
    for i in range(LAYERS):
        B[f"W{i}"] = wbytes
    pl.params, B["PARAMS"] = param_table()

    rec = fx.Recorder(pl)
    rec.phase = "vae"
    whole, par = rec.whole, rec.par
    X, N1, QKV, O, Y, FF = (whole(n) for n in ("X", "N1", "QKV", "O", "Y", "FF"))

    def w(i, name):
        off, nb = wtab[name]
        return ("buf", f"W{i}", off, nb)

    def norm(what):
        rec.ew(f"m{M}_norm", X, X, par("norm"), N1, N1, what)

    def gadd(what):
        rec.ew(f"m{M}_gadd", X, Y, par("gate"), X, None, what)

    units = [(rec.rows("QKV", QKV_LD, u * UNIT_ROWS, UNIT_ROWS), rec.rows("O", O_LD, u * UNIT_ROWS, UNIT_ROWS))
             for u in range(UNITS)]
    norm("l0 norm1")
    for i in range(LAYERS):
        rec.op("gemm", f"vd{M}_qkv", [N1, w(i, "qkv"), QKV], f"l{i} q|k|v")
        for u, (q, _) in enumerate(units):
            for e in range(QK_ELEMS):
                rec.ew(f"vd{UNIT_ROWS}_qk{e}", q, q, par("qk"), q, q, f"l{i} q / k norm + rope, unit {u}, element {e}")
        for u, (q, o) in enumerate(units):
            rec.op("fa", fa_name(), [q, q, q, o], f"l{i} attention, unit {u}")
        rec.op("gemm", f"vd{M}_o", [O, w(i, "o"), Y], f"l{i} out")
        gadd(f"l{i} residual (attention)")
        norm(f"l{i} norm2")
        rec.op("gemm", f"vd{M}_ffin", [N1, w(i, "ffin"), FF], f"l{i} ff value|gate")
        rec.op("gemm", f"vd{M}_ffout", [FF, w(i, "ffout"), Y], f"l{i} ff out")
        gadd(f"l{i} residual (ff)")
        if i + 1 < LAYERS:
            norm(f"l{i + 1} norm1")
    return pl


def fa_name() -> str:
    return f"vd{UNIT_ROWS}_attn"


def block_ops(pl: fx.ZPlan) -> list[int]:
    """Ops of each block: a block ends with its ff residual and the next block's first norm."""
    ends = [i for i, o in enumerate(pl.ops) if o["what"].endswith("residual (ff)")]
    ends = [min(e + 1, len(pl.ops) - 1) for e in ends]
    counts = [b - a for a, b in zip([-1] + ends, ends)]
    assert len(counts) == LAYERS and sum(counts) == len(pl.ops), counts
    return counts


WEIGHTS_FILE, PARAMS_FILE = "vae_decoder_npu.bin", "vae_npu_params.bin"


def schedule(pl: fx.ZPlan, layout: str = "") -> dict:
    """The configuration's schedule as the engine replays it (a VAE configuration's: every op in phase "vae", no
    steps). "decoder" is what the engine needs to lay a chunk's tile-clips out in X and to know whether a video's
    tile-clips are this plan's; "init" names a file, or [file, byte offset] for a buffer that is a part of one."""
    _, wbytes = weight_table()
    init = {"PARAMS": PARAMS_FILE} | {f"W{i}": [WEIGHTS_FILE, i * wbytes] for i in range(LAYERS)}
    return {
        "model": "h3v", "kind": "video_decoder", "R": pl.R, "steps": 0, "image_tokens": USED,
        "latent_channels": X_LD, "latent_values": D, "layout": layout,
        "buffers": dict(pl.buffers), "init": init,
        # the ones columns of the gathered GEMMs' inputs (their biases' rows): outside what dit_fa and the SwiGLU
        # GEMM write, so written once
        "ones": [["O", O_ONE, O_LD, M], ["FF", FF_ONE, FF_LD, M]],
        "inputs": {"latents": "X"},
        "decoder": {
            "buffer": "X", "row_elems": X_LD, "dim": D, "units": UNITS, "unit_rows": UNIT_ROWS, "scale": X_SCALE,
            "clip": CLIP, "tile": TILE, "tokens": TOKENS, "special": SPECIAL, "layers": LAYERS,
            # the ops of each block in order (the first block's with the norm before it): the engine runs a block,
            # reports the decode's progress and may stop
            "block_ops": block_ops(pl),
            "rows": "unit u's rows from u * unit_rows: the 4 registers, the zero token, then the 1792 tokens (f, r, c) "
                    "row-major (h3v_vae.hpp's rows with the tokens last); the rows after them and the units not in "
                    "use zero; a row's 2048 values times `scale` first, zeros after. Read back from the same rows "
                    "after the ops (over `scale`)",
        },
        "ops": fx.schedule_ops(pl),
    }


# ---------------------------------------------------------------------------- streams

def _view(T, ld, off=0, E=1):
    return {"off": off, "ld": ld, "T": T, "E": E}


def ew_qk(e: int) -> dict:
    """qk "h3v" over a unit's rows: q slots 21 e.. in A, the same k slots in B, in place on the fused row (h3v_pipeline's
    ew_qk at this row's columns; element 1's last 10 slots are padding)."""
    nh = min(EL_SLOTS, HEADS - e * EL_SLOTS)
    T = UNIT_ROWS
    return {"op": "qk", "rope": "h3v", "a": _view(T, QKV_LD, e * EL), "b": _view(T, QKV_LD, K_COL + e * EL),
            "y": _view(T, QKV_LD, e * EL), "z": _view(T, QKV_LD, K_COL + e * EL), "p_off": EL, "n_par": hv.QK_PAR,
            "tok0": 0, "heads": nh, "b_q_heads": 0, "b_k_heads": nh,
            "sizes": {k: T * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": (hv.QK_PAR + 2) * EL}}


def vae_streams(r: int = R) -> dict[str, dict]:
    """{set: {stream: spec}} of the configuration (export_flex_kernels' vae_streams). The norm and the residual are
    h3v_pipeline's own streams at M rows."""
    assert r == R, r
    gemm = {
        f"vd{M}_qkv": dict(M=M, K=K_IN, N=QKV_LD, layout={"lda": N1_LD}, role="decoder q|k|v (heads of 64 in slots)"),
        f"vd{M}_o": dict(M=M, K=K_O, N=D, layout={"a_gather": True, "lda": O_LD, "ldc": X_LD}, role="decoder out"),
        f"vd{M}_ffin": dict(M=M, K=K_IN, N=2 * FFN, layout={"lda": N1_LD, "ldc": FF_LD, "epi": {"first_cb": 0}},
                            role="decoder ff value|gate (SwiGLU)"),
        f"vd{M}_ffout": dict(M=M, K=K_FFOUT, N=D, layout={"a_gather": True, "lda": FF_LD, "ldc": X_LD},
                             role="decoder ff out"),
    }
    fa = {fa_name(): dict(L=UNIT_ROWS, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=USED,
                          layout=dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=O_LD), **hv.GAP0,
                          role="decoder attention over a tile-clip (heads of 64 zero-padded to 128)")}
    ew = {f"m{M}_norm": hv.ew_norm(M), f"m{M}_gadd": hv.ew_gadd(M)}
    ew |= {f"vd{UNIT_ROWS}_qk{e}": ew_qk(e) for e in range(QK_ELEMS)}
    return {"gemm": gemm, "fa": fa, "ew": ew}


if __name__ == "__main__":
    pl = plan()
    sw = sum(1 for a, b in zip(pl.ops, pl.ops[1:]) if a["set"] != b["set"])
    wt, wb = weight_table()
    print(f"{pl.key}: {len(pl.ops)} dispatches, {sw} kernel-set switches, activations "
          f"{sum(v for k, v in pl.buffers.items() if not k.startswith('W')) / 2 ** 30:.2f} GiB, weights "
          f"{LAYERS * wb / 2 ** 30:.2f} GiB ({wb} bytes a block: {wt}), PARAMS {param_table()[1]} bytes")
    macs = sum(s["K"] * s["N"] for s in vae_streams()["gemm"].values())
    real = 3 * D * D + D * D + 2 * FFN * D + FFN * D
    print(f"GEMM: {macs / 1e6:.1f} M multiply-adds a row and block (the model's {real / 1e6:.1f} M), "
          f"{2 * macs * UNIT_ROWS * LAYERS / 1e12:.2f} TFLOP a unit")

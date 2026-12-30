r"""dit_ew: the row-wise and elementwise ops of a diffusion transformer step, one xclbin.

    ln_mod       Y = LN(A) * (1 + scale) + shift                 A: rows      params: shift, scale
                 "norm": "rms":  Y = RMSNorm(A) * w                                 params: w
    res_ln_mod   Z = A + gate * B;  Y = LN(Z) * (1 + scale) + shift          params: gate, shift, scale
                 "norm": "rms", "unit_gate": 1:  Z = A + B;  Y = RMSNorm(Z) * w      params: w
    qk           Y = rope(rmsnorm(A; wq)), Z = rope(rmsnorm(B; wk)) (A = q rows, B = k rows)
                 "rope": "qwen", "b_q_heads": 8, "b_k_heads": 8: Qwen3's fused q|k|v row as two
                 elements (A = q heads 0-23; B = q 24-31, k 0-7, v 0-7 copied through),
                 rotate-half RoPE
    swiglu       Y = silu(A) * B
    euler        Y = A + dt * B                                  params: dt
    silu         Y = silu(A)
    gelu         Y = gelu(A) (exact erf GELU to 4.3e-4): the unary op of an EW_ROPE=anima build,
                 which has it in place of silu
    qk, "rope": "anima": Anima's 3-axis RoPE (built with EW_ROPE=anima, as "zimage" is with
                 EW_ROPE=zimage); with "n_img": 0 no row is turned: a per-head RMSNorm only
    qk in an EW_ROPE=flux3 build: FLUX's 4-axis RoPE from half-angle tables (FLUX.3's image
                 positions are scaled by 0.5), and with "rope": "qwen" the rows from "n_txt" on
                 at position 1 (FLUX.3's padded prompt window)
    EW_ROPE=krea (Krea 2, hidden 6144 = two elements of 3072; krea2_pipeline.py): 4 parameter
    elements per core (N_PAR_MAX), single-buffered Y, and
        sigmul       Y = A * sigmoid(B)                          (in place of swiglu)
        gadd         Y = A + gate * B, "p_split": 1 -- views of E = 2, each core of a pair takes
                     its half of the gate (the run is the 6144 vector itself, no slack)
        ln_mod2      "res_ln_mod" with "norm": "rms2": Y, Z = RMSNorm of the 6144 row whose halves
                     are A and B, times scale plus shift (run: slack, scale 6144, shift 6144, slack)
        gelu         the unary op (as EW_ROPE=anima's); qk "rope": "krea": Z-Image's RoPE minus
                     its first axis (positions (0, h, w), the rest the identity), A's tail copied
    EW_ROPE=qwen21 (Qwen-Image 2.1 at EL 4096, qwen21_pipeline.py): qk "rope": "qwen21_text" (rows are
                 text tokens: (p, p + ceil(H / 2), p + ceil(W / 2)), H = n_img / grid_w) or "qwen21_image"
                 (rows are image tokens: (n_txt, h, w)) or "qwen21_prefix" (an edit's text and reference rows,
                 n_txt references: make_test.py qwen21_prefix_positions), interleaved pairs; "rope": "qwen" for its
                 text encoder and "qwen_vl" for its edit text pass (n_txt pictures of n_img vision rows, Qwen3-VL's
                 MRoPE: make_test.py qwen_vl_positions); gelu as the unary op; no swiglu
    EW_ROPE=moss (MOSS-Image, moss_pipeline.py; its FFN activation is dit_gemm's situ epilogue):
        ln_mod / res_ln_mod with "norm": "rms_shift": Y = RMSNorm(A) * scale + shift
        qk "rope": "moss": the model's 4-axis rotate-half RoPE over rows [text 512 | image]
                     (ew.cc moss_rope_token: n_txt the prompt's tokens L, n_img and grid_w the
                     image's grid); no SwiGLU, no Qwen3 RoPE
    EW_ROPE=ideogram (Ideogram 4.6 at EW_EL=2304, ideogram_pipeline.py: hidden 4608 = two elements, heads
    of 256; 4 parameter elements per core, A and Y double-buffered). Its ops, and nothing else:
        res_ln_mod   "norm": "rms2": Krea 2's two-element RMSNorm (eps 1e-5, the model's) times scale
                     plus shift; "norm": "ln2": the same with a LayerNorm (eps 1e-6: the final layer's)
        qk           "rope": "ideogram": RMSNorm per head of 256 (eps 1e-5), then the model's MRoPE
                     (ew.cc ideogram_rope_token); rows [text | image] split at "n_txt", "grid_w" the
                     image's width; at most EL / 256 = 9 heads per element. Give "n_img": 0 (unused):
                     without it R_N_IMG follows grid_w and a grid_w head's probe build differs twice
        euler        E = 2 row views, tile24 views of EL / 128 = 18 tokens
    EW_ROPE=acestep (ACE-Step 1.5's DiT at EW_EL=2048: hidden 2048, 16 q heads and 8 k / v heads of 128). Its ops,
    and nothing else:
        ln_mod, res_ln_mod  "norm": "rms_shift": Y = RMSNorm(Z) * scale + shift (eps 1e-6; the host folds the norm's
                     weight and 1 + scale into scale), "norm": "rms": Y = RMSNorm(Z) * scale (no shift vector);
                     res_ln_mod with a gate, or "unit_gate": 1 (Z = A + B, the cross-attention's residual)
        qk           "rope": "acestep": per-head RMSNorm (wq / wk), then Qwen3's rotate-half RoPE (theta 1e6) at
                     position tok0 + row (< 8192); A = 16 q heads, B = [8 k heads | 8 v heads copied through]: give
                     "heads": 16, "b_q_heads": 0, "b_k_heads": 8. "rope": "acestep_norm": the norm alone (the
                     cross-attention's q: B a second q element, "b_q_heads": 16, "b_k_heads": 0; or the condition's
                     [k | v] rows)
        euler        E = 1 row views, tile24 views of EL / 128 = 16 tokens
    The same build at EW_EL=2560 is ACE-Step 1.5 XL's (hidden 2560, rows 3072 apart; 32 q heads and 8 k / v heads of
    128): the norms as above on rows of 2560 (the columns past them are not touched); qk "acestep" on the fused row
    [q 4096 | k 1024 | v 1024] as A = q heads 0-19, B = [q heads 20-31 | k heads 0-7] ("heads": 20, "b_q_heads": 12,
    "b_k_heads": 8; v is not read); "acestep_norm" on the cross q read as consecutive elements of its rows (rows of
    4096 are 1.6 elements: the buffer holds whole elements, its rows rounded up to a multiple of 20) and on the
    condition's k through views of "w": 1024 values per row (an element spans 2.5 rows; v is not read); euler tile24
    views of 20 tokens. ACE-Step's per-head norm alone does not care where a row starts: "w" views are only for it
    EW_ROPE=heartmula (HeartMuLa's flow transformer at EW_EL=3072, heartmula_pipeline.py: blocks of 1536 and of 3072
    values a row, 24 heads of 128 slots in both): the acestep build's ops as they are, but for
        ln_mod, res_ln_mod  also on rows of 1536 values in elements of 3072 ("W": 1536: the columns past them are zero)
        qk           "rope": "heartmula", in place of acestep's two: the rotate-half RoPE from the run's tables
                     (make_test.py heartmula_qk_params), no norm (the model has none); A = 24 q heads, B = 24 k heads
    EW_ROPE=h3 (MiniMax-H3-Image at EW_EL=2688: hidden 5376 = two elements in rows 6144 apart, 56 heads of 128 with q
    and k padded to 63 head slots = three elements of 21 heads; 4 parameter elements per core, A and Y double-buffered).
    Its ops, and nothing else:
        res_ln_mod   "norm": "rms2": the two-element RMSNorm (eps 1e-5, the model's) times scale plus shift, the run
                     [slack | scale (2) | shift (2) | slack]; the columns past 5376 are not touched
        gadd         Y = A + gate * B, "p_split": 1 (as Krea 2's): views of E = 2, the run the 5376 gate itself
        qk           "rope": "h3": RMSNorm per head of 128 (eps 1e-5), then the model's partial 3-axis RoPE (the first
                     96 dims, pairs packed interleaved); rows [text | image] split at "n_txt" (512); the run is two
                     elements, the second the request's (make_test.py h3_rope_request: the prompt's length, the image's
                     grid and position scale), so the stream has no heads. "rope": "h3_norm": the norm alone (the first
                     element). A = an element of q heads (wq), B = the same element of k heads (wk): "heads": 21,
                     "b_q_heads": 0, "b_k_heads": 21 (14 and 14 for the third, its 7 pad slots copied through)
        euler        tile24 views of EL / 128 = 21 tokens (the latent step), E = 2 row views
    EW_ROPE=h3v (MiniMax-H3-Video at EW_EL=2688): the h3 build's ops as they are, and
        qk           "rope": "h3v": the h3 qk over the video model's rows [text window | audio segment (its rows at the
                     end) | video], all three in one dispatch: the run is [static | request] (make_test.py h3v_qk_params,
                     h3v_rope_request), the request element holding the row layout (the audio segment's first row and
                     the video's, the grid, the audio latents) and the turns of L, the grid's origin and step, the
                     right channel's width and the frame times; no n_txt. Heads as "h3"'s
    EW_ROPE=ltx (LTX-2.5's video stream at EW_EL=2048: hidden 4096 = two elements of 16 heads of 128; 4 parameter
    elements per core, A and Y double-buffered). Its ops, and nothing else:
        res_ln_mod   "norm": "rms2": the two-element RMSNorm (eps 1e-6) times scale plus shift (the block norms, the run
                     [slack | scale (2) | shift (2) | slack]), or with "idx": {"scale": 0, "bias": 2} of the row plus a
                     bias times a weight, no shift (the q / k norms: rms_norm_across_heads, the projection's bias added
                     first, in place on the fused row); "norm": "ln2": the LayerNorm (eps 1e-6) times scale plus shift
        mod          Y = A * scale + shift, no norm (the text keys' and values' input), E = 2 views, "p_split": 1, the run
                     [scale (2) | shift (2)], "idx": {"scale": 0, "shift": 1}
        gadd         Y = A + gate * (B + bias), "p_split": 1: views of E = 2, the run [gate (2) | bias (2)] ("idx":
                     {"gate": 0, "bias": 1}) or [gate (2)] without a bias
        rope_tab     Y = the "split" RoPE of A (q or k, E = 2, in place on the fused row) by the per-token table B (rows
                     of 4096: element e = [cos 1024 | sin 1024] of pairs 1024 e .., pair 64 h + d turning dims d, d + 64
                     of head h); no parameters
        hgate        Y = 2 sigmoid(G_h + b_g,h) (A_h + b_v,h) per head of A (the attention output, E = 2): B a view
                     {"kind": "heads", "off": the first gate logit's column, "ld", "T"}, the run [b_v (2) | b_g (2: 16
                     values each)], "p_split": 1, "idx": {"bias": 0, "gate": 1}
        gelu         the tanh GELU (the model's "gelu-approximate") in place, E = 8 views of the FF rows
        euler        tile24 views of EL / 128 = 16 tokens (the latent step)
    EW_ROPE=asr (the speech encoders, whisper_pipeline.py at EW_EL=1280): ln_mod / res_ln_mod as a LayerNorm (no
    "norm" key) or "rms", the run's scale used as given (Y = LN(A) * scale + shift: no 1 added); gelu (exact) and
    silu as unary ops (R_ROPE 1 selects SiLU); euler, swiglu; no qk.

Every op is an instruction stream over ONE static configuration: the core program runs
each op's loop a runtime number of times (zero for the ops not asked for), so a whole
model's elementwise work shares one hardware context. Kernels: ew.cc.

Topology: 16 cores, 2 per column (rows 2-3). Per column, two input streams (A, B) come
in through the memtile and split between the pair; two output streams (Y, Z) join there
on the way out -- 6 memtile S2MM and 6 MM2S, the channel budget, which is why it is 2
cores per column and not 4. The ops are DDR-bound: 16 cores are plenty.

The unit of work is a row element of EL bf16 (the transformer hidden: 3072 on FLUX.2
[klein] 4B, 4096 on the 9B; a 4B q/k row is 24 heads). A stream reads a "view" of a buffer: T tokens, each E consecutive
elements of 3072 starting at column `off`, row stride `ld` (the fused QKV/MLP buffers
are read in place). Column c takes tokens [c*T/8, (c+1)*T/8); within a column the
elements alternate between its two cores. Euler reads latents in "tile24" views instead
(EL / 128 tokens x 128 channels per element: 24 on the 4B, 32 on the 9B).

Parameter vectors (P) ride stream A ahead of the rows. The pair's split hands
alternate elements to its two cores, and a shim BD cannot repeat with stride 0, so one
fill streams p[-1], p[0], p[0], p[1], p[1], ..., p[n]: core 0 sees p[-1], p[0], .. and
core 1 sees p[0], p[1], .., and load_param stores each at its slot (dropping p[-1] and
p[n]). The run [p_off, p_off + n_par*3072) must therefore have one vector of readable
memory on each side. The modulation layout is the engine's: the spec names the run and
which vector in it is gate/shift/scale.

The spec (JSON, env DE_SPEC for build_design.py) -- see make_test.py for examples:
    {"op": "ln_mod", "a": view, "y": view, "p_off": 0, "n_par": 2,
     "idx": {"shift": 0, "scale": 1}, "W": 3072, "sizes": {"X": .., "B": .., "P": .., "Y": .., "Z": ..}}
    view = {"off": int, "ld": int, "T": int, "E": int}  or  {"kind": "tile24", "off", "ld", "n": elements}
           or {"off", "ld", "T", "w": values per row}: T rows of w values (w < EL), read as one stream whose
           elements are its consecutive EL values (they span rows); a column's rows must be whole element pairs
           or {"kind": "heads", "off", "ld", "T"} (EW_ROPE=ltx, hgate's B): two elements per row, element e a window
           of the row whose first chunk ends with the 16 values at columns off + 16 e .. (the gate logits of heads
           16 e .. 16 e + 15): it reads columns [off - CHUNK + 16, off + 40)
    qk: also "tok0" (the first token's index in the joint sequence), "n_txt", "grid_w", "heads"
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import (
    Buffer, CompileTime, ExternalFunction, In, Kernel, ObjectFifo, Out, Program, Runtime,
    TaskGroup, Worker, WorkerRuntimeBarrier,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile

HERE = Path(__file__).resolve().parent
KERNEL_SRC = str(HERE / "ew.cc")

# The row element is a compile-time constant in the kernel: the DMA shapes, the chunk count
# per row and -DEW_EL are all built from it, so a family with another hidden size is a
# REBUILD of this design with EW_EL set (export_dit_kernels passes the family's hidden), not
# a different stream spec.
EL = int(os.environ.get("EW_EL", "3072"))
# The innermost DMA dimension (a shim BD's d0 is <= 1023 words). A row is a whole number of chunks:
# 1024 where that divides the row (3072, 4096), else the largest multiple of 64 up to 1536 that does
# (1280 for 3840). A chunk count that rounds down leaves the cores waiting for the rest of a row.
CHUNK = 1024 if EL % 1024 == 0 else next(d for d in range(1536, 0, -64) if EL % d == 0)
N_COLS, PER_COL = 8, 2
# Krea 2 (EW_ROPE=krea): its 6144 row's norm holds 4 parameter elements (ew.cc EW_NPAR)
KREA = os.environ.get("EW_ROPE") == "krea"
# Ideogram 4.6 (EW_ROPE=ideogram, EW_EL=2304): its 4608 row's norms hold 4 too; its heads are 256 wide
IDEOGRAM = os.environ.get("EW_ROPE") == "ideogram"
# ACE-Step 1.5 (EW_ROPE=acestep, EW_EL=2048; the XL at EW_EL=2560): its RMSNorm ops, its qk (Qwen3's RoPE at positions
# < ACE_POS, or the norm alone) and euler; nothing else
# HeartMuLa's flow (EW_ROPE=heartmula, EW_EL=3072): that build with a qk that turns q and k and does not norm them
HEARTMULA = os.environ.get("EW_ROPE") == "heartmula"
ACESTEP = os.environ.get("EW_ROPE") == "acestep" or HEARTMULA
ACE_POS = 8192                    # ew.cc ABITS: the RoPE's positions
# MiniMax-H3-Image (EW_ROPE=h3, EW_EL=2688): its 5376 row's norms hold 4 parameter elements; its two-element norm, gadd,
# qk (the model's partial 3-axis RoPE, or the norm alone) and euler; nothing else. MiniMax-H3-Video (EW_ROPE=h3v) is
# that build plus qk "h3v" (the video model's rows: text, audio and video in one dispatch)
H3V = os.environ.get("EW_ROPE") == "h3v"
H3 = os.environ.get("EW_ROPE") == "h3" or H3V
# LTX-2.5 (EW_ROPE=ltx, EW_EL=2048): its video stream's ops (the two-element norms, also with the q / k bias, mod, gadd
# with a bias, rope_tab from a streamed table, hgate, the tanh GELU, euler); nothing else
# MOSS-SoundEffect v2 (EW_ROPE=wan, EW_EL=768: mosssfx_pipeline.py): the EW_ROPE=ltx build's ops at a row of two
# elements of 768 (hidden 1536, 6 heads of 128 an element); hgate is not used
WAN = os.environ.get("EW_ROPE") == "wan"
LTX = os.environ.get("EW_ROPE") == "ltx" or WAN
# The speech encoders (EW_ROPE=asr: Whisper's layers at EW_EL=1280, whisper_pipeline.py): the LayerNorm ops with the
# runs as given (no 1 added to the scale), GELU and SiLU as unary ops, euler; no qk
ASR = os.environ.get("EW_ROPE") == "asr"
# Stable Audio 3 (EW_ROPE=acestep at EW_EL=1024, stableaudio_pipeline.py): its qk run's tables (3584 bf16 slots) are four
# elements of 1024
N_PAR_MAX = 4 if KREA or IDEOGRAM or H3 or LTX or (ACESTEP and 3 * EL < 3584) else 3
HEAD_DIM = 256 if IDEOGRAM else 128
STACK = 0x800
L1_BYTES = 64 * 1024              # aie2p data memory per core tile


def l1_depth(el: int, n_par: int = N_PAR_MAX) -> int:
    """Depth of the per-core A and Y row FIFOs: 2 when the tile's 64 KB allows it.

    A core holds `n_par` parameter elements of EL bf16 (the modulation, or the qk weights
    and RoPE tables) plus its row FIFOs (A, B, Y, Z). At EL 3072 (4B) six rows + par is
    55 KB and double buffering fits; at EL 4096 (9B) that is 73 KB, over the tile, so the
    9B runs the rows single-buffered (57 KB). EW_EL is part of the build stamp, so the two
    shapes are separate builds rather than one silently reusing the other."""
    return 2 if n_par * el * 2 + 6 * el * 2 + STACK + 2048 <= L1_BYTES else 1


def l1_depths(el: int) -> tuple[int, int]:
    """(A, Y) FIFO depths. A Krea 2 build's 4 parameter elements (24 KB at EL 3072) leave room
    for five row buffers, not six: A stays double-buffered, Y is single (with the kernels'
    .bss, ~2.2 KB, six would overflow the tile by ~0.2 KB). An Ideogram 4.6 build's (18 KB at
    EL 2304) leave room for all six: 45 KB with the rows, ~3 KB of .bss (its RoPE factors). A
    MiniMax-H3 build's (21 KB at EL 2688) too: 52.5 KB with the rows, 1.2 KB of .bss, 57.1 KB
    of the tile with the 2 KB stack."""
    return (2, 1) if KREA else (l1_depth(el),) * 2

(R_NPAR, R_CNT_LN, R_CNT_RES, R_CNT_QK, R_CNT_BIN, R_CNT_UN, R_W, R_IDX_GATE, R_IDX_SHIFT,
 R_IDX_SCALE, R_BINOP, R_ROW0, R_ROW_STEP, R_N_TXT, R_GRID_W, R_HEADS, R_NORM, R_UNIT_GATE,
 R_ROPE, R_B_QH, R_B_KH, R_N_IMG, R_PSPLIT, R_BIAS) = range(24)
RTP_LEN = 24
BINOPS = {"swiglu": 1, "euler": 2, "sigmul": 3, "gadd": 4, "rope_tab": 5, "hgate": 6}
OPS_2IN = {"res_ln_mod", "qk", "swiglu", "euler", "sigmul", "gadd", "rope_tab", "hgate"}
OPS_2OUT = {"res_ln_mod", "qk"}


def view_elems(v: dict) -> int:
    if "w" in v:                       # rows of w values, one stream (whole element pairs per column: check_spec)
        return v["T"] * v["w"] // EL
    if v.get("kind") == "heads":       # hgate's gate logits: two elements per row
        return 2 * v["T"]
    return v["n"] if v.get("kind") == "tile24" else v["T"] * v["E"]


def check_spec(s: dict) -> str | None:
    n = view_elems(s["a"])
    if n % (N_COLS * PER_COL):
        return f"dit_ew needs a multiple of {N_COLS * PER_COL} row elements per stream (got {n})"
    for k in ("b", "y", "z"):
        if k in s and view_elems(s[k]) != n:
            return f"view {k} has {view_elems(s[k])} elements, a has {n}"
    for k in ("a", "b", "y", "z"):
        v = s.get(k)
        if v and "w" in v:
            if v["T"] % N_COLS or (v["T"] // N_COLS * v["w"]) % (PER_COL * EL) or v["w"] % 32:
                return f"view {k}: a column's rows of {v['w']} values must be whole pairs of {EL} elements"
        elif v and v.get("kind") == "heads":
            if v["T"] % N_COLS or v["off"] < CHUNK - EL // 128:
                return f"view {k}: T must split over {N_COLS} columns, and the window starts {CHUNK - EL // 128} before off"
        elif v and v.get("kind") != "tile24" and (v["T"] % N_COLS or (v["T"] // N_COLS * v["E"]) % PER_COL):
            return f"view {k}: T must split evenly over {N_COLS} columns x {PER_COL} cores"
    return None


def _col_pattern(v: dict, c: int):
    """(offset, sizes, strides) of column c's share of a view."""
    if v.get("kind") == "tile24":
        # One row element of (EL / 128) tokens x 128 channels -- 24 tokens on the 4B,
        # 32 on the 9B. "tile24" is the name the 4B gave it; the size follows EL.
        rows = EL // 128
        per = v["n"] // N_COLS
        return (v["off"] + c * per * rows * v["ld"], [per, rows, 128], [rows * v["ld"], v["ld"], 1])
    per = v["T"] // N_COLS
    if v.get("kind") == "heads":
        # EW_ROPE=ltx's hgate: a token's two elements are windows of its row, element e's first chunk ending with the 16
        # values at off + 16 e (heads 16 e ..: ew.cc LGATES). Chunks of CHUNK values nh / 2 apart from off - CHUNK + nh
        # (a shim BD's d0 is <= 1023 words, so an element is its two chunks)
        nh = EL // 128
        return (v["off"] - (CHUNK - nh) + c * per * v["ld"], [per, 2 * (EL // CHUNK), CHUNK],
                [v["ld"], nh // (EL // CHUNK), 1])
    if "w" in v:
        # rows of w values (w < EL): d0 the largest divisor of w up to 1536 bf16 (a shim BD's d0 is <= 1023 words)
        d = next(d for d in range(min(v["w"], 1536), 0, -32) if v["w"] % d == 0)
        return (v["off"] + c * per * v["ld"], [per, v["w"] // d, d], [v["ld"], d, 1])
    return (v["off"] + c * per * v["ld"], [per, v["E"] * EL // CHUNK, CHUNK],
            [v["ld"], CHUNK, 1])


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def dit_ew(X: In, B: In, P: In, Y: Out, Z: Out, *, spec: CompileTime[str]):
    s = json.loads(spec)
    why = check_spec(s)
    assert why is None, why
    op = s["op"]

    el_ty = np.ndarray[(EL,), np.dtype[bfloat16]]
    l2_ty = np.ndarray[(PER_COL * EL,), np.dtype[bfloat16]]
    par_ty = np.ndarray[(N_PAR_MAX * EL,), np.dtype[bfloat16]]
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]

    _ef = ExternalFunction("load_param", source_file=KERNEL_SRC,
                           arg_types=[el_ty, par_ty, np.int32, np.int32, rtp_ty],
                           compile_flags=[f"-DEW_EL={EL}", "-Wno-deprecated-declarations"]
                           + (["-DEW_NOP"] if os.environ.get("DE_NOP") else [])
                           # the image tokens' RoPE is built in: EW_ROPE=zimage for Z-Image, FLUX's otherwise
                           + (["-DEW_ZIMAGE"] if os.environ.get("EW_ROPE") == "zimage" else [])
                           # Anima: its RoPE, and GELU as the unary op in place of SiLU
                           + (["-DEW_ANIMA"] if os.environ.get("EW_ROPE") == "anima" else [])
                           # FLUX.3: FLUX's RoPE at half angles for the image, and the Qwen
                           # prompt window's pad rows at position 1 (ew.cc)
                           + (["-DEW_FLUX3"] if os.environ.get("EW_ROPE") == "flux3" else [])
                           # Krea 2: sigmul / gadd / GELU, the two-element row norm, its RoPE
                           + (["-DEW_KREA"] if KREA else [])
                           # MOSS-Image: its RoPE and the shifted RMSNorm
                           + (["-DEW_MOSS"] if os.environ.get("EW_ROPE") == "moss" else [])
                           # Qwen-Image 2.1: its RoPE (text / image row modes), GELU as the unary op
                           + (["-DEW_QWEN21"] if os.environ.get("EW_ROPE") == "qwen21" else [])
                           # Ideogram 4.6: the two-element row norms (RMS and LayerNorm), its MRoPE over
                           # heads of 256, euler; nothing else
                           + (["-DEW_IDEOGRAM"] if IDEOGRAM else [])
                           # ACE-Step 1.5: the RMSNorm ops, its RoPE (or the norm alone), euler; nothing else
                           + (["-DEW_ACESTEP"] if ACESTEP else [])
                           # Stable Audio 3 (ACE-Step's build at EL 1024): four parameter elements
                           + (["-DEW_NPAR=4"] if ACESTEP and N_PAR_MAX == 4 else [])
                           # HeartMuLa: ACE-Step 1.5's, its qk without the norm
                           + (["-DEW_HEARTMULA"] if HEARTMULA else [])
                           # MiniMax-H3: the two-element norm, gadd, its RoPE (or the norm alone), euler; nothing else
                           + (["-DEW_H3"] if H3 else [])
                           # MiniMax-H3-Video: all of MiniMax-H3's, and qk "h3v"
                           + (["-DEW_H3V"] if H3V else [])
                           # LTX-2.5: the two-element norms (with the q / k bias), mod, gadd with a bias, rope_tab,
                           # hgate, the tanh GELU, euler; nothing else
                           + (["-DEW_LTX"] if LTX else [])
                           # MOSS-SoundEffect v2: LTX-2.5's ops at EW_EL 768
                           + (["-DEW_WAN"] if WAN else [])
                           # the speech encoders: LayerNorm with the runs as given, GELU or SiLU; nothing else
                           + (["-DEW_ASR"] if ASR else []))
    obj = _ef.object_file_name
    k_param = Kernel("load_param", obj, [el_ty, par_ty, np.int32, np.int32, rtp_ty])
    k_ln = Kernel("ln_mod_row", obj, [el_ty, el_ty, par_ty, rtp_ty])
    k_res = Kernel("res_ln_mod_row", obj, [el_ty, el_ty, el_ty, el_ty, par_ty, rtp_ty])
    k_qk = Kernel("qk_row", obj, [el_ty, el_ty, el_ty, el_ty, par_ty, rtp_ty, np.int32])
    k_bin = Kernel("bin_row", obj, [el_ty, el_ty, el_ty, par_ty, rtp_ty])
    k_un = Kernel("un_row", obj, [el_ty, el_ty, rtp_ty])
    kernels = [k_param, k_ln, k_res, k_qk, k_bin, k_un]

    offs = [i * EL for i in range(PER_COL)]
    A3, B3, Y3, Z3 = [], [], [], []
    A1, B1, Y1, Z1 = {}, {}, {}, {}
    for c in range(N_COLS):
        dep, dep_y = l1_depths(EL)
        for name, lst, l1, depth in (("A", A3, A1, dep), ("B", B3, B1, 1)):
            f = ObjectFifo(l2_ty, name=f"{name}_L3L2_{c}", depth=2)
            lst.append(f)
            parts = f.cons().split(offs, tile=Tile(c, 1), obj_types=[el_ty] * PER_COL,
                                   names=[f"{name}_L2L1_{c}_{r}" for r in range(PER_COL)],
                                   depths=[depth] * PER_COL)
            for r in range(PER_COL):
                l1[(c, r)] = parts[r].cons()
        for name, lst, l1, depth in (("Y", Y3, Y1, dep_y), ("Z", Z3, Z1, 1)):
            f = ObjectFifo(l2_ty, name=f"{name}_L2L3_{c}", depth=2)
            lst.append(f)
            parts = f.prod().join(offs, tile=Tile(c, 1), obj_types=[el_ty] * PER_COL,
                                  names=[f"{name}_L1L2_{c}_{r}" for r in range(PER_COL)],
                                  depths=[depth] * PER_COL)
            for r in range(PER_COL):
                l1[(c, r)] = parts[r].prod()

    rtp, barriers = {}, {}

    def make_core_fn(r):
        return lambda *args: core_fn(r, *args)

    def core_fn(r, a_in, b_in, y_out, z_out, kern, par, my_rtp, barrier):
        k_param, k_ln, k_res, k_qk, k_bin, k_un = kern
        barrier.wait_for_value(1)
        for i in range_(my_rtp[R_NPAR]):
            e = a_in.acquire(1)
            k_param(e, par, i, r - 1, my_rtp)
            a_in.release(1)
        for _ in range_(my_rtp[R_CNT_LN]):
            x = a_in.acquire(1)
            y = y_out.acquire(1)
            k_ln(x, y, par, my_rtp)
            a_in.release(1)
            y_out.release(1)
        for _ in range_(my_rtp[R_CNT_RES]):
            x = a_in.acquire(1)
            yb = b_in.acquire(1)
            z = y_out.acquire(1)
            xo = z_out.acquire(1)
            k_res(x, yb, z, xo, par, my_rtp)
            a_in.release(1)
            b_in.release(1)
            y_out.release(1)
            z_out.release(1)
        for t in range_(my_rtp[R_CNT_QK]):
            q = a_in.acquire(1)
            k = b_in.acquire(1)
            qo = y_out.acquire(1)
            ko = z_out.acquire(1)
            k_qk(q, k, qo, ko, par, my_rtp, t)
            a_in.release(1)
            b_in.release(1)
            y_out.release(1)
            z_out.release(1)
        for _ in range_(my_rtp[R_CNT_BIN]):
            a = a_in.acquire(1)
            b = b_in.acquire(1)
            y = y_out.acquire(1)
            k_bin(a, b, y, par, my_rtp)
            a_in.release(1)
            b_in.release(1)
            y_out.release(1)
        for _ in range_(my_rtp[R_CNT_UN]):
            a = a_in.acquire(1)
            y = y_out.acquire(1)
            k_un(a, y, my_rtp)
            a_in.release(1)
            y_out.release(1)
        barrier.release_with_value(1)

    workers = []
    for c in range(N_COLS):
        for r in range(PER_COL):
            rtp[(c, r)] = Buffer(rtp_ty, name=f"rtp_{c}_{r}",
                                 initial_value=np.zeros(RTP_LEN, dtype=np.int32),
                                 use_write_rtp=True)
            barriers[(c, r)] = WorkerRuntimeBarrier()
            workers.append(Worker(make_core_fn(r), [
                A1[(c, r)], B1[(c, r)], Y1[(c, r)], Z1[(c, r)], kernels,
                Buffer(par_ty, name=f"par_{c}_{r}"), rtp[(c, r)], barriers[(c, r)]],
                tile=Tile(c, 2 + r), stack_size=STACK))

    n_el = view_elems(s["a"])
    per_core = n_el // (N_COLS * PER_COL)
    n_par = s.get("n_par", 0)
    idx = s.get("idx", {})
    cnt_slot = {"ln_mod": R_CNT_LN, "res_ln_mod": R_CNT_RES, "qk": R_CNT_QK,
                "swiglu": R_CNT_BIN, "euler": R_CNT_BIN, "silu": R_CNT_UN, "gelu": R_CNT_UN,
                "sigmul": R_CNT_BIN, "gadd": R_CNT_BIN, "mod": R_CNT_LN, "rope_tab": R_CNT_BIN,
                "hgate": R_CNT_BIN}[op]
    # the unary op is the build's: GELU with EW_ROPE=anima, krea, qwen21 or ltx (the tanh form there), SiLU otherwise
    # (an EW_ROPE=asr build has both: R_ROPE 1 selects SiLU)
    assert op not in ("silu", "gelu") or ASR or (op == "gelu") == (os.environ.get("EW_ROPE") in
                                                                   ("anima", "krea", "qwen21", "ltx", "wan")), op
    if ASR:
        assert op in ("ln_mod", "res_ln_mod", "gelu", "silu", "euler", "swiglu"), f"an EW_ROPE=asr build has no {op}"
        assert op not in ("ln_mod", "res_ln_mod") or s.get("norm") in (None, "rms"), \
            "asr ln_mod / res_ln_mod: a LayerNorm (no norm key) or rms"
    # Qwen-Image 2.1's RoPE modes are an EW_ROPE=qwen21 build's (which has no swiglu)
    assert (s.get("rope") in ("qwen21_text", "qwen21_image", "qwen21_prefix", "qwen_vl")) <= (
        os.environ.get("EW_ROPE") == "qwen21"), s.get("rope")
    assert not (os.environ.get("EW_ROPE") == "qwen21" and op == "swiglu"), "an EW_ROPE=qwen21 build has no swiglu"
    # Krea 2's ops are a Krea build's (SwiGLU is not in it), and a Krea build has no SwiGLU; the
    # two-element RMSNorm is Krea 2's, Ideogram 4.6's and MiniMax-H3's, gadd Krea 2's and MiniMax-H3's
    assert (op == "sigmul" or s.get("rope") == "krea") <= KREA, op
    assert (op == "gadd") <= (KREA or H3 or LTX), "gadd needs EW_ROPE=krea, h3 or ltx"
    assert (s.get("norm") == "rms2") <= (KREA or IDEOGRAM or H3 or LTX), "norm rms2 needs EW_ROPE=krea, ideogram, h3 or ltx"
    assert not (KREA and op == "swiglu"), "an EW_ROPE=krea build has no swiglu"
    p_split = int(s.get("p_split", 0))
    assert not p_split or ((KREA or H3 or LTX) and op == "gadd") or (LTX and op in ("mod", "hgate")), \
        "p_split is a Krea, MiniMax-H3 or LTX-2.5 build's gadd (LTX-2.5's mod and hgate too)"
    # FLUX.3's RoPE is the default path of an EW_ROPE=flux3 build: a stream that names it needs the build
    assert s.get("rope") != "flux3" or os.environ.get("EW_ROPE") == "flux3", "rope flux3 needs EW_ROPE=flux3"
    # MOSS-Image's ops are an EW_ROPE=moss build's, and it has no SwiGLU
    MOSS = os.environ.get("EW_ROPE") == "moss"
    assert (s.get("rope") == "moss") <= MOSS, "rope moss needs EW_ROPE=moss"
    assert (s.get("norm") == "rms_shift") <= (MOSS or ACESTEP), "norm rms_shift needs EW_ROPE=moss or acestep"
    assert not (MOSS and op in ("swiglu", "gelu")), f"an EW_ROPE=moss build has no {op}"
    # ACE-Step 1.5's ops are an EW_ROPE=acestep build's, and it has nothing else: the RMSNorm ops, its qk (heads of
    # 128; RoPE positions tok0 + row < ACE_POS), euler
    assert (s.get("rope") in ("acestep", "acestep_norm")) <= (ACESTEP and not HEARTMULA), "rope acestep needs EW_ROPE=acestep"
    # HeartMuLa's qk (the turn alone) is an EW_ROPE=heartmula build's, and it has no other
    assert (s.get("rope") == "heartmula") <= HEARTMULA, "rope heartmula needs EW_ROPE=heartmula"
    if ACESTEP:
        assert op in ("ln_mod", "res_ln_mod", "qk", "euler"), f"an EW_ROPE=acestep build has no {op}"
        assert op not in ("ln_mod", "res_ln_mod") or s.get("norm") in ("rms_shift", "rms"), \
            "acestep ln_mod / res_ln_mod: norm rms_shift or rms"
        if op == "qk":
            nh = EL // HEAD_DIM
            assert s.get("rope") in (("heartmula",) if HEARTMULA else ("acestep", "acestep_norm")), \
                "acestep qk: rope acestep or acestep_norm (an EW_ROPE=heartmula build: heartmula)"
            ha, bq, bk = s.get("heads", nh), s.get("b_q_heads", 0), s.get("b_k_heads", nh)
            assert 0 <= ha <= nh and bq >= 0 and bk >= 0 and bq + bk <= nh, ("heads", ha, bq, bk)
            assert s["rope"] == "acestep_norm" or 0 <= s.get("tok0", 0) and s.get("tok0", 0) + s["a"]["T"] <= ACE_POS, \
                f"acestep qk: RoPE positions tok0 + row below {ACE_POS}"
    # views of "w" values per row: an element spans rows, so only for an op that does not care where a row starts
    # (ACE-Step's per-head norm alone: the XL's condition keys, read without their values)
    assert all("w" not in s[k] for k in ("a", "b", "y", "z") if k in s) or s.get("rope") == "acestep_norm", \
        "views of w values per row are for the acestep_norm qk"
    # Ideogram 4.6's ops are an EW_ROPE=ideogram build's, and it has nothing else: the two-element
    # norms, its qk (heads of 256, at most EL / 256 of them per element), euler
    assert (s.get("rope") == "ideogram") <= IDEOGRAM, "rope ideogram needs EW_ROPE=ideogram"
    assert (s.get("norm") == "ln2") <= (IDEOGRAM or LTX), "norm ln2 needs EW_ROPE=ideogram or ltx"
    if IDEOGRAM:
        assert op in ("res_ln_mod", "qk", "euler"), f"an EW_ROPE=ideogram build has no {op}"
        assert op != "res_ln_mod" or s.get("norm") in ("rms2", "ln2"), "ideogram res_ln_mod: norm rms2 or ln2"
        if op == "qk":
            nh = EL // HEAD_DIM
            assert s.get("rope") == "ideogram" and "n_txt" in s, "ideogram qk: rope ideogram and n_txt (the split row)"
            ha, bq, bk = s.get("heads", nh), s.get("b_q_heads", 0), s.get("b_k_heads", nh)
            assert 0 <= ha <= nh and bq >= 0 and bk >= 0 and bq + bk <= nh, ("heads", ha, bq, bk)
    # MiniMax-H3's ops are an EW_ROPE=h3 build's, and it has nothing else: the two-element norm, gadd, its qk (heads of
    # 128; the RoPE's request tables in the parameter element), euler
    assert (s.get("rope") in ("h3", "h3_norm")) <= H3, "rope h3 needs EW_ROPE=h3"
    # MiniMax-H3-Video's qk "h3v" is an EW_ROPE=h3v build's: its rows' layout and turns are the run's request element
    # (make_test.py h3v_rope_request), so the run is two elements and the stream takes no n_txt
    assert (s.get("rope") == "h3v") <= H3V, "rope h3v needs EW_ROPE=h3v"
    assert s.get("rope") != "h3v" or (op == "qk" and n_par == 2), "h3v qk: the run [slack | static | request | slack]"
    if H3:
        assert op in ("res_ln_mod", "qk", "gadd", "euler"), f"an EW_ROPE=h3 build has no {op}"
        assert op != "res_ln_mod" or s.get("norm") == "rms2", "h3 res_ln_mod: norm rms2"
        if op == "qk":
            nh = EL // HEAD_DIM
            assert s.get("rope") in ("h3", "h3_norm", "h3v"), "h3 qk: rope h3 or h3_norm (h3v: also h3v)"
            assert s["rope"] != "h3" or "n_txt" in s, "h3 qk: n_txt (the split row)"
            ha, bq, bk = s.get("heads", nh), s.get("b_q_heads", 0), s.get("b_k_heads", nh)
            assert 0 <= ha <= nh and bq >= 0 and bk >= 0 and bq + bk <= nh, ("heads", ha, bq, bk)
    # LTX-2.5's ops are an EW_ROPE=ltx build's, and it has nothing else: the two-element norms (rms2 with a scale and a
    # shift, or with the q / k bias and weight; ln2), mod, gadd (with an optional bias), rope_tab, hgate, gelu (tanh),
    # euler. A bias vector ("idx": {"bias": slot}) and a heads view are its own too
    assert (op in ("mod", "rope_tab", "hgate")) <= LTX, f"op {op} needs EW_ROPE=ltx"
    assert ("bias" in idx) <= LTX, "a bias vector (idx bias) needs EW_ROPE=ltx"
    assert all(s[k].get("kind") != "heads" for k in ("a", "b", "y", "z") if k in s and not (k == "b" and op == "hgate")), \
        "a heads view is hgate's B"
    if LTX:
        assert (EL == 2048 and CHUNK == 1024) or (WAN and EL == 768), "EW_ROPE=ltx is LTX-2.5's video stream at EW_EL 2048"
        assert op in ("res_ln_mod", "mod", "gadd", "rope_tab", "hgate", "gelu", "euler"), \
            f"an EW_ROPE=ltx build has no {op}"
        if op == "res_ln_mod":
            assert s.get("norm") in ("rms2", "ln2") and n_par == 4 and not p_split, \
                "ltx res_ln_mod: norm rms2 or ln2, a run of four elements (two vectors of the 4096 row)"
            assert "bias" not in idx or (s["norm"] == "rms2" and "shift" not in idx), \
                "ltx res_ln_mod: the bias is the q / k norms' (rms2, a weight and no shift)"
        if op in ("mod", "hgate", "gadd"):
            assert p_split and all(view_elems(s[k]) == 2 * s[k]["T"] for k in ("a", "y")), \
                f"ltx {op}: p_split, E = 2 views (each core of a pair keeps its half of the vectors)"
        if op == "mod":
            assert n_par == 2 and "scale" in idx and "shift" in idx, "ltx mod: the run [scale (2) | shift (2)]"
        if op == "hgate":
            assert s["b"].get("kind") == "heads" and n_par == 2 and "gate" in idx, \
                "ltx hgate: B a heads view, the run [b_v (2) | b_g (2)] with idx bias and gate"
        if op == "rope_tab":
            assert not n_par and all(view_elems(s[k]) == 2 * s[k]["T"] for k in ("a", "b", "y")), \
                "ltx rope_tab: E = 2 views of q / k and the table, no parameters"
    sizes = s["sizes"]
    tys = [np.ndarray[(sizes[k],), np.dtype[bfloat16]] for k in ("X", "B", "P", "Y", "Z")]

    def sequence(x, b, p, y, z, a_prods, b_prods, y_conses, z_conses):
        for (c, r), buf in rtp.items():
            # a p_split run streams n_par elements to each core of a pair, no slack
            vals = {R_NPAR: (n_par if p_split else n_par + 1) if n_par else 0, cnt_slot: per_core,
                    R_W: s.get("W", EL),
                    R_IDX_GATE: idx.get("gate", 0), R_IDX_SHIFT: idx.get("shift", 0),
                    R_IDX_SCALE: idx.get("scale", 0), R_BINOP: BINOPS.get(op, 0),
                    R_HEADS: s.get("heads", EL // HEAD_DIM),
                    R_NORM: {"rms": 1, "rms2": 2, "rms_shift": 3, "ln2": 4}.get(s.get("norm"), 0),
                    R_UNIT_GATE: int(s.get("unit_gate", 0)),
                    R_ROPE: {"qwen": 1, "zimage": 2, "anima": 3, "krea": 4, "moss": 5, "qwen21_text": 6,
                             "qwen21_image": 7, "ideogram": 8, "acestep": 9, "acestep_norm": 10, "h3": 11,
                             "h3_norm": 12, "h3v": 13, "heartmula": 9, "qwen_vl": 14,
                             "qwen21_prefix": 15}.get(s.get("rope"), 0)
                    if not ASR else int(op == "silu"),
                    R_B_QH: s.get("b_q_heads", 0),
                    R_B_KH: s.get("b_k_heads", EL // HEAD_DIM), R_PSPLIT: p_split,
                    # EW_ROPE=ltx: the bias vector's slot + 1 (0: none)
                    R_BIAS: idx["bias"] + 1 if "bias" in idx else 0}
            if op == "qk":
                vals |= {R_ROW0: s.get("tok0", 0) + c * (s["a"]["T"] // N_COLS) + r,
                         R_ROW_STEP: PER_COL, R_N_TXT: s.get("n_txt", 0),
                         R_GRID_W: s.get("grid_w", 1),
                         # the generated image's tokens when a reference follows (0: none);
                         # a square grid's by default, as before the grid could be any shape
                         R_N_IMG: s.get("n_img", s.get("grid_w", 1) ** 2)}
            for k in range(RTP_LEN):
                buf[k] = vals.get(k, 0)
        for bar in barriers.values():
            bar.set(1)
        tg = TaskGroup()
        for c in range(N_COLS):
            if n_par and p_split:
                # p[0], p[1], .., p[2 n - 1]: core 0 gets the even elements, core 1 the odd ones
                a_prods[c].fill(p, offset=s["p_off"],
                                sizes=[n_par, PER_COL, EL // CHUNK, CHUNK],
                                strides=[PER_COL * EL, EL, CHUNK, 1], group=tg)
            elif n_par:
                # p[-1], p[0], p[0], p[1], ..., p[n]: see the module docstring
                a_prods[c].fill(p, offset=s["p_off"] - EL,
                                sizes=[n_par + 1, PER_COL, EL // CHUNK, CHUNK],
                                strides=[EL, EL, CHUNK, 1], group=tg)
            off, sz, st = _col_pattern(s["a"], c)
            a_prods[c].fill(x, offset=off, sizes=sz, strides=st, group=tg)
            if op in OPS_2IN:
                off, sz, st = _col_pattern(s["b"], c)
                b_prods[c].fill(b, offset=off, sizes=sz, strides=st, group=tg)
            off, sz, st = _col_pattern(s["y"], c)
            y_conses[c].drain(y, offset=off, sizes=sz, strides=st, wait=True, group=tg)
            if op in OPS_2OUT:
                off, sz, st = _col_pattern(s["z"], c)
                z_conses[c].drain(z, offset=off, sizes=sz, strides=st, wait=True, group=tg)
        tg.finish()

    a_prods = [A3[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)]
    b_prods = [B3[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)]
    y_conses = [Y3[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)]
    z_conses = [Z3[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)]
    rt = Runtime(sequence, tys + [a_prods, b_prods, y_conses, z_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# build_design.py convention: DE_SPEC is the stream's JSON spec.
DESIGN = dit_ew
SPECIALIZE = dict(spec=os.environ.get("DE_SPEC", json.dumps({
    "op": "ln_mod", "a": {"off": 0, "ld": EL, "T": 512, "E": 1},
    "y": {"off": 0, "ld": EL, "T": 512, "E": 1}, "p_off": EL, "n_par": 2,
    "idx": {"shift": 0, "scale": 1},
    "sizes": {"X": 512 * EL, "B": EL, "P": 4 * EL, "Y": 512 * EL, "Z": EL}})))

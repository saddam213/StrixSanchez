r"""snake_ew: the elementwise ops of a Snake conv decoder (ACE Music's), one xclbin.

    snake     Y = snake(A) = A + sin(alpha A)^2 / beta, alpha and beta one value for each row
              (the rows are the frequency bins of acemusic_pipeline.py's transposed grid)
    upsnake   Y = A + nearest(B), Z = snake(Y): the end of an upsampling block and the
              activation the next one starts with. B is the shortcut on the source grid: row r
              of A takes B's row r // fr, pixel p its pixel p // fp ("up": [fr, fp], fr 1 to 4,
              fp 1 or 2)
    upadd     Y = A + nearest(B): the last block's

Views are vae_ew's: NHWC bf16, {"off", "pitch" (pixels per row), "border": 1 (default) if the
image starts at row 1, column 1 of a zero-bordered buffer (dit_conv's layout)}; H, W, C are A's.
In place (Y over A) is fine: an element is written after it was read. Kernels: snake.cc.

Topology: vae_ew's -- 16 cores, 2 per column (rows 2-3); per column two input streams (A, B)
split between the pair and two output streams (Y, Z) joined. The unit is an element of 4096
bf16, whole pixels of one row (EL % C == 0, W C a multiple of 2 EL). Column c takes rows
[c H / 8, (c + 1) H / 8), its elements alternate between its two cores. For upsnake and upadd
a column's rows come fr apart -- the rows 0, fr, 2 fr .., then 1, fr + 1 .. -- so B's rows are
read in order, once for each of the fr passes (a shim BD cannot repeat with stride 0); with fp 2
an element of B is the A element's pixels at half the resolution in its first half and what
follows them in the other (an overlapping read, not used).

The rows' constants: S holds, from "s_off", 8 columns x 2 cores x one element: the records of the
column's rows (at most SNK_ROWS = 128 of them), the same for both cores of the column
(snake_pack.py row_records). They go ahead of the data in the A stream.

    SE_SPEC='{"op": "snake", ...}' python build_design.py designs/snake_ew/snake_ew.py <out>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron import (
    Buffer, CompileTime, ExternalFunction, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker,
    WorkerRuntimeBarrier,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.utils import config as _aie_config

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from snake_pack import EL, N_COLS, PER_COL, SNK_ROWS  # noqa: E402

KERNEL_SRC = str(HERE / "snake.cc")
_AIE_KERNELS_INC = Path(_aie_config.cxx_header_path()) / "aie_kernels"

CHUNK = 1024                     # innermost DMA dimension (a shim BD's d0 is <= 1023 words)
STACK = 0x800
(R_NPAR, R_CNT_SNAKE, R_CNT_UPSNAKE, R_CNT_UPADD, R_C, R_EPR, R_ROWS_B, R_FS, R_TS) = range(9)
RTP_LEN = 12


def view_base(v: dict, C: int, row: int) -> int:
    b = v.get("border", 1)
    return v["off"] + ((b + row) * v["pitch"] + b) * C


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def snake_ew(X: In, B: In, S: In, Y: Out, *, spec: CompileTime[str]):
    s = json.loads(spec)
    op, C, H, W = s["op"], s["C"], s["H"], s["W"]
    fr, fp = s.get("up", [1, 1])
    assert op in ("snake", "upsnake", "upadd") and (op != "snake" or (fr, fp) == (1, 1)), (op, fr, fp)
    assert H % (N_COLS * fr) == 0 and C % 32 == 0 and EL % C == 0 and W % fp == 0, (H, W, C, fr, fp)
    assert (W * C) % (PER_COL * EL) == 0 and fp in (1, 2) and (fp == 1 or EL // C % 2 == 0), (W, C, fp)
    rows = H // N_COLS                             # of a column
    epr = W * C // (PER_COL * EL)                  # elements of a row for each core
    per_core = rows * epr
    params = op != "upadd"
    assert not params or rows <= SNK_ROWS, rows

    el_ty = np.ndarray[(EL,), np.dtype[bfloat16]]
    l2_ty = np.ndarray[(PER_COL * EL,), np.dtype[bfloat16]]
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]
    _ef = ExternalFunction("snk_begin", source_file=KERNEL_SRC, arg_types=[rtp_ty],
                           compile_flags=[f"-DSNK_EL={EL}", f"-DSNK_ROWS={SNK_ROWS}", f"-I{_AIE_KERNELS_INC}"])
    obj = _ef.object_file_name
    kernels = [_ef,
               Kernel("snk_param", obj, [el_ty, rtp_ty]),
               Kernel("snk_snake", obj, [el_ty, el_ty, rtp_ty]),
               Kernel("snk_upsnake", obj, [el_ty, el_ty, el_ty, el_ty, rtp_ty]),
               Kernel("snk_upadd", obj, [el_ty, el_ty, el_ty, rtp_ty])]

    offs = [i * EL for i in range(PER_COL)]
    A3, B3, Y3, Z3 = [], [], [], []
    A1, B1, Y1, Z1 = {}, {}, {}, {}
    for c in range(N_COLS):
        for name, lst, l1, depth in (("A", A3, A1, 2), ("B", B3, B1, 1)):
            f = ObjectFifo(l2_ty, name=f"{name}_L3L2_{c}", depth=2)
            lst.append(f)
            parts = f.cons().split(offs, tile=Tile(c, 1), obj_types=[el_ty] * PER_COL,
                                   names=[f"{name}_L2L1_{c}_{r}" for r in range(PER_COL)],
                                   depths=[depth] * PER_COL)
            for r in range(PER_COL):
                l1[(c, r)] = parts[r].cons()
        for name, lst, l1, depth in (("Y", Y3, Y1, 2), ("Z", Z3, Z1, 1)):
            f = ObjectFifo(l2_ty, name=f"{name}_L2L3_{c}", depth=2)
            lst.append(f)
            parts = f.prod().join(offs, tile=Tile(c, 1), obj_types=[el_ty] * PER_COL,
                                  names=[f"{name}_L1L2_{c}_{r}" for r in range(PER_COL)],
                                  depths=[depth] * PER_COL)
            for r in range(PER_COL):
                l1[(c, r)] = parts[r].prod()

    def core_fn(a_in, b_in, y_out, z_out, kern, my_rtp, barrier):
        k_begin, k_param, k_snake, k_upsnake, k_upadd = kern
        barrier.wait_for_value(1)
        k_begin(my_rtp)
        for _ in range_(my_rtp[R_NPAR]):
            e = a_in.acquire(1)
            k_param(e, my_rtp)
            a_in.release(1)
        for _ in range_(my_rtp[R_CNT_SNAKE]):
            a = a_in.acquire(1)
            y = y_out.acquire(1)
            k_snake(a, y, my_rtp)
            a_in.release(1)
            y_out.release(1)
        for _ in range_(my_rtp[R_CNT_UPSNAKE]):
            a = a_in.acquire(1)
            b = b_in.acquire(1)
            y = y_out.acquire(1)
            z = z_out.acquire(1)
            k_upsnake(a, b, y, z, my_rtp)
            a_in.release(1)
            b_in.release(1)
            y_out.release(1)
            z_out.release(1)
        for _ in range_(my_rtp[R_CNT_UPADD]):
            a = a_in.acquire(1)
            b = b_in.acquire(1)
            y = y_out.acquire(1)
            k_upadd(a, b, y, my_rtp)
            a_in.release(1)
            b_in.release(1)
            y_out.release(1)
        barrier.release_with_value(1)

    rtp, barriers, workers = {}, {}, []
    for c in range(N_COLS):
        for r in range(PER_COL):
            rtp[(c, r)] = Buffer(rtp_ty, name=f"rtp_{c}_{r}", initial_value=np.zeros(RTP_LEN, dtype=np.int32),
                                 use_write_rtp=True)
            barriers[(c, r)] = WorkerRuntimeBarrier()
            # the tile names its allocation: a composed ELF (compose_elf.py) is built without the flag above, and the
            # default one leaves holes between the buffers and too little in one piece for the kernel's tables
            workers.append(Worker(core_fn, [A1[(c, r)], B1[(c, r)], Y1[(c, r)], Z1[(c, r)], kernels, rtp[(c, r)],
                                            barriers[(c, r)]], tile=Tile(c, 2 + r), stack_size=STACK,
                                  allocation_scheme="basic-sequential"))

    sizes = s["sizes"]
    tys = [np.ndarray[(sizes[k],), np.dtype[bfloat16]] for k in ("X", "B", "S", "Y")]

    def fill_a(v, c):
        """(offset, sizes, strides) of column c's rows of A, Y or Z, fr passes of the rows fr apart."""
        rs = v["pitch"] * C
        if fr == 1:
            return view_base(v, C, c * rows), [1, rows, W * C // CHUNK, CHUNK], [0, rs, CHUNK, 1]
        return view_base(v, C, c * rows), [fr, rows // fr, W * C // CHUNK, CHUNK], [rs, fr * rs, CHUNK, 1]

    def fill_b(v, c):
        """One pass over column c's rows of B, an element for every element of A."""
        rb, rs = rows // fr, v["pitch"] * C
        base = view_base(v, C, c * rb)
        if fp == 1:
            return base, [1, rb, W * C // CHUNK, CHUNK], [0, rs, CHUNK, 1]
        return base, [rb, W * C // EL, EL // CHUNK, CHUNK], [rs, EL // 2, CHUNK, 1]

    assert fp == 1 or rows // fr <= 64             # the outermost dimension of a shim BD

    def sequence(x, b, st, y, a_prods, b_prods, y_conses, z_conses):
        vals = {R_NPAR: int(params), R_CNT_SNAKE: per_core if op == "snake" else 0,
                R_CNT_UPSNAKE: per_core if op == "upsnake" else 0, R_CNT_UPADD: per_core if op == "upadd" else 0,
                R_C: C, R_EPR: epr, R_ROWS_B: rows // fr, R_FS: fr, R_TS: fp}
        for buf in rtp.values():
            for k in range(RTP_LEN):
                buf[k] = vals.get(k, 0)
        for bar in barriers.values():
            bar.set(1)
        tg = TaskGroup()
        for c in range(N_COLS):
            if params:
                a_prods[c].fill(st, offset=s.get("s_off", 0) + c * PER_COL * EL,
                                sizes=[1, PER_COL, EL // CHUNK, CHUNK], strides=[0, EL, CHUNK, 1], group=tg)
            off, sz, stv = fill_a(s["a"], c)
            a_prods[c].fill(x, offset=off, sizes=sz, strides=stv, group=tg)
            if op != "snake":
                off, sz, stv = fill_b(s["b"], c)
                for _ in range(fr):
                    b_prods[c].fill(b, offset=off, sizes=sz, strides=stv, group=tg)
            off, sz, stv = fill_a(s["y"], c)
            y_conses[c].drain(y, offset=off, sizes=sz, strides=stv, wait=True, group=tg)
            if op == "upsnake":         # Z: a view of the same argument as Y
                off, sz, stv = fill_a(s["z"], c)
                z_conses[c].drain(y, offset=off, sizes=sz, strides=stv, wait=True, group=tg)
        tg.finish()

    a_prods = [A3[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)]
    b_prods = [B3[c].prod(tile=Tile(c, 0)) for c in range(N_COLS)]
    y_conses = [Y3[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)]
    z_conses = [Z3[c].cons(tile=Tile(c, 0)) for c in range(N_COLS)]
    rt = Runtime(sequence, tys + [a_prods, b_prods, y_conses, z_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# build_design.py convention: SE_SPEC is the stream's JSON spec.
DESIGN = snake_ew
SPECIALIZE = dict(spec=os.environ.get("SE_SPEC", json.dumps({
    "op": "snake", "C": 128, "H": 64, "W": 128, "a": {"off": 0, "pitch": 130}, "y": {"off": 0, "pitch": 130},
    "sizes": {"X": 66 * 130 * 128, "B": 4096, "S": 16 * EL, "Y": 66 * 130 * 128}})))

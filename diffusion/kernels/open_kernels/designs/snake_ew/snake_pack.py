r"""The rows' constants of snake_ew: what make_test.py tests is what the planner and the engine write.

A record is 32 bytes: bf16 alpha / pi (hi, lo), c3, 0 and fp32 c0, c1, c2, 0, 0 with c = the sine's
coefficients times sqrt(1 / beta) (snake.cc: y = x + (r P(r^2))^2, r = alpha x / pi to the nearest integer).
"""

from __future__ import annotations

import numpy as np
from ml_dtypes import bfloat16

EL = 4096                        # bf16 of an element
N_COLS, PER_COL = 8, 2
SNK_ROWS = 128                   # rows of a column with constants of their own
REC = 32                         # bytes of a row's record

# sin(pi r) = r (S0 + S1 u + S2 u^2 + S3 u^3), u = r^2, |r| <= 1/2, within 6e-7
SINE = (3.1415820121765137, -5.167142868041992, 2.541898488998413, -0.5546348690986633)


def row_records(alpha: np.ndarray, inv_beta: np.ndarray, H: int) -> np.ndarray:
    """S's part of one dispatch over H rows: uint8 [8 columns][2 cores][EL x 2 bytes], the records of a
    column's rows for each of its cores."""
    alpha, ib = np.asarray(alpha, np.float64), np.asarray(inv_beta, np.float64)
    assert len(alpha) == len(ib) == H and H % N_COLS == 0 and H // N_COLS <= SNK_ROWS
    assert (ib > 0).all(), "the root of 1 / beta is folded into the sine"
    a = alpha / np.pi
    hi = a.astype(np.float32).astype(bfloat16)
    lo = (a - hi.astype(np.float64)).astype(np.float32).astype(bfloat16)
    g = np.sqrt(ib)
    rec = np.zeros(H, np.dtype([("b", np.uint16, 4), ("f", np.float32, 4)]))
    rec["b"][:, 0], rec["b"][:, 1] = hi.view(np.uint16), lo.view(np.uint16)
    rec["b"][:, 2] = (g * SINE[3]).astype(np.float32).astype(bfloat16).view(np.uint16)
    for i in range(3):
        rec["f"][:, i] = (g * SINE[i]).astype(np.float32)
    assert rec.dtype.itemsize == 24
    out = np.zeros((N_COLS, PER_COL, EL * 2 // REC, REC), np.uint8)
    n = H // N_COLS
    out[:, :, :n, :24] = rec.view(np.uint8).reshape(N_COLS, 1, n, 24)
    return out.reshape(-1)

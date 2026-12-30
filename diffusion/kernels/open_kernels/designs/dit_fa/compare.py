r"""Check a dit_fa run (make_test.py's o.bin) against float64 SDPA.

    python compare.py <testdir> [--heads-sample N] [--rows-sample N]

Scores every sampled head on a sample of query rows (--rows-sample 0: all of them): rel_fro
over the sampled block, worst row cosine, finiteness. PASS gate (GATE_REL_FRO) is set from
the bf16/bfp16 arithmetic this kernel does; see README.md for where the number comes from.
A row that keeps no key (a window's rows past valid_len + window) has no reference: it is
left out of the scores and only has to be finite (the kernel writes 0).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

GATE_REL_FRO = 3e-2


def bf(x):
    return x.view(bfloat16).astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("testdir")
    ap.add_argument("--heads-sample", type=int, default=6)
    ap.add_argument("--rows-sample", type=int, default=512)
    a = ap.parse_args()
    d = Path(a.testdir)
    r = np.load(d / "ref.npz")
    L, H, KVH = int(r["L"]), int(r["heads"]), int(r["kv_heads"])
    causal, valid = int(r["causal"]), int(r["valid_len"])
    D = int(r["d"]) if "d" in r else 128                # the head dim (make_test.py --d)
    window = int(r["window"]) if "window" in r else 0   # a DF_WIN build's (make_test.py --window)
    q, k, v = bf(r["q"]), bf(r["k"]), bf(r["v"])
    o_ld = int(r["o_ld"]) if "o_ld" in r else H * D     # a wider row: the columns past the heads stay 0
    o = np.fromfile(d / "o.bin", dtype=bfloat16).astype(np.float64).reshape(L, o_ld)
    if o[:, H * D:].any():
        print(f"FAIL: the output's columns past {H * D} were written")
        return 1
    o = o[:, :H * D]

    heads = np.unique(np.linspace(0, H - 1, min(a.heads_sample, H)).astype(int))
    n_rows = L if a.rows_sample <= 0 else min(a.rows_sample, L)
    rows = np.unique(np.linspace(0, L - 1, n_rows).astype(int))
    cols = np.arange(k.shape[0])[None, :]               # the keys: L, or a cross attention's lk
    mask = np.broadcast_to(cols >= valid, (rows.size, k.shape[0]))
    if "gap" in r and causal != 2:                      # a DF_GAP build's masked keys [lo, hi)
        mask = mask | ((cols >= int(r["gap"][0])) & (cols < int(r["gap"][1])))
    if causal == 2:                                     # block-causal (fa_dit.cc causal_bound): gap = T, refs
        t, n = int(r["gap"][0]), int(r["gap"][1])
        rel = rows - 8
        kk, w = np.divmod(np.maximum(rel, 0), t + 6)
        bound = np.where((rel >= 0) & (kk < n) & (w < t), 8 + kk * (t + 6) + t, rows + 1)
        mask = mask | (cols >= bound[:, None])
    elif causal:
        mask = mask | (cols > rows[:, None])
    if window:
        mask = mask | (np.abs(cols - rows[:, None]) > window)
    live = ~mask.all(1)                                 # rows that keep a key
    dead = rows[~live]
    if dead.size:
        print(f"  {dead.size} sampled rows keep no key (rows {dead.min()}..{dead.max()}): "
              f"finite {bool(np.isfinite(o[dead]).all())}, max |o| {np.abs(o[dead]).max():.3g}")
    rows, mask = rows[live], mask[live]
    worst_rf, worst_cos, ok = 0.0, 1.0, bool(np.isfinite(o).all())
    for h in heads:
        kh = h // (H // KVH)
        qh = q[rows, h * D:(h + 1) * D]
        kk, vv = k[:, kh * D:(kh + 1) * D], v[:, kh * D:(kh + 1) * D]
        s = qh @ kk.T / np.sqrt(D)
        s = np.where(mask, -np.inf, s)
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        ref = p @ vv
        got = o[rows, h * D:(h + 1) * D]
        rf = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        cos = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30)
        worst_rf, worst_cos = max(worst_rf, rf), min(worst_cos, cos.min())
        print(f"  head {h:3d}: rel_fro {rf:.3e}  min row cos {cos.min():.5f}")
    verdict = ok and worst_rf <= GATE_REL_FRO
    print(f"{'PASS' if verdict else 'FAIL'}: worst rel_fro {worst_rf:.3e} (gate {GATE_REL_FRO:.0e}), "
          f"worst row cos {worst_cos:.5f}, finite {ok}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())

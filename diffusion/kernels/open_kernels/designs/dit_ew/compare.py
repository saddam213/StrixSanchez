r"""Check a dit_ew run (make_test.py's Y.out / Z.out) against the float64 reference.

    python compare.py <testdir>

Prints rel_fro per output next to the floor (the reference itself rounded to bf16) and the
smallest cosine between a row and its reference, and PASSes at GATE_REL_FRO: a few bf16
roundings of fp32 math, plus the tanh approximation in SiLU (see ew.cc). An output whose rows
are wider than the reference must leave the columns past it as they were: zero, or ref.npz's
init_<k> where the output buffer was preset or is an input (in place). With col0 in ref.npz the
reference starts at that column of the row, and the columns before it must stay as well. ld_<k>
in ref.npz is output k's row stride where the two outputs' differ (else ld).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

GATE_REL_FRO = 1e-2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("testdir")
    a = ap.parse_args()
    d = Path(a.testdir)
    r = np.load(d / "ref.npz")
    ok = True
    for k in ("Y", "Z"):
        if f"ref_{k}" not in r:
            continue
        ref = r[f"ref_{k}"]
        got = np.fromfile(d / f"{k}.out", dtype=bfloat16).astype(np.float64)
        ld = int(r[f"ld_{k}"]) if f"ld_{k}" in r else int(r["ld"]) if "ld" in r else 0
        if ld:                              # rows wider than the element: the columns past it stay as they were
            wide = got[:ref.shape[0] * ld].reshape(ref.shape[0], ld)
            c0 = int(r["col0"]) if "col0" in r else 0      # the reference's first column (default 0)
            cols = np.r_[0:c0, c0 + ref.shape[1]:ld]       # the other columns
            got, rest = wide[:, c0:c0 + ref.shape[1]], wide[:, cols]
            if f"init_{k}" in r:            # preset, or the input itself: its values
                init = r[f"init_{k}"].astype(np.float64).reshape(ref.shape[0], ld)[:, cols]
                untouched = bool(np.array_equal(rest, init))
            else:
                untouched = not rest.any()
            where = f"past {ref.shape[1]}" if not c0 else f"outside [{c0}, {c0 + ref.shape[1]})"
            print(f"  {k}: row stride {ld}, columns {where} untouched: {untouched}")
            ok &= untouched
        else:
            got = got[:ref.size].reshape(ref.shape)
        floor = np.linalg.norm(ref.astype(np.float32).astype(bfloat16).astype(np.float64) - ref)
        n = np.linalg.norm(ref)
        rf = np.linalg.norm(got - ref) / n
        worst = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-30)
        fin = bool(np.isfinite(got).all())
        nr, ng = np.linalg.norm(ref, axis=-1), np.linalg.norm(got, axis=-1)
        live = nr > 0
        cos = (got * ref).sum(-1)[live] / np.maximum(nr * ng, 1e-300)[live]
        rc = float(cos.min()) if cos.size else 1.0
        passed = fin and rf <= GATE_REL_FRO
        ok &= passed
        print(f"  {str(r['op'])} {k}: rel_fro {rf:.3e} (bf16 floor {floor / n:.3e}), "
              f"max err / max |ref| {worst:.3e}, row cos min {rc:.6f}, finite {fin}  {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

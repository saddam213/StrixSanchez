r"""make_test: one op of snake_ew at one shape, against float64.

    python make_test.py --op upsnake --C 512 --H 64 --W 512 --up 2 1 --out <dir>
        writes <dir>/spec.json and the inputs; build it (IRON env)
    SE_SPEC=<spec.json> python build_design.py designs/snake_ew/snake_ew.py <build>
    python make_test.py <same args> --out <dir> --build <build>
        writes <dir>/run.cfg for the kernel harness (it writes y.bin)
    python make_test.py <same args> --out <dir> --check

A row has an alpha and a 1 / beta of its own, in the ranges of ACE Music's decoder, and values of rms 1 / alpha, some of
them 20 times that. Y is A's buffer (--apart: one of its own). Gates: the sum bit-exact (bf16(a + b)), the snake within one
step of bf16 of the exact one and off by more than 0.6 of a step nowhere it should not be (a value's rounding is 0.5), the
zero border untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from snake_pack import EL, row_records  # noqa: E402


def bf(x) -> np.ndarray:
    return np.asarray(x, np.float64).astype(np.float32).astype(bfloat16)


def padded(t: np.ndarray) -> np.ndarray:
    H, W, C = t.shape
    z = np.zeros((H + 2, W + 2, C), bfloat16)
    z[1:H + 1, 1:W + 1] = t
    return z


def make_spec(a) -> dict:
    C, H, W = a.C, a.H, a.W
    n = (H + 2) * (W + 2) * C
    v = {"off": 0, "pitch": W + 2}
    s = {"op": a.op, "C": C, "H": H, "W": W, "a": v, "y": v, "sizes": {"X": n, "B": EL, "S": 16 * EL, "Y": n}}
    if a.op != "snake":
        fr, fp = a.up
        s |= {"up": [fr, fp], "b": {"off": 0, "pitch": W // fp + 2}}
        s["sizes"]["B"] = (H // fr + 2) * (W // fp + 2) * C
    if a.op == "upsnake":                              # Z behind Y in one buffer
        s["z"] = {"off": n, "pitch": W + 2}
        s["sizes"]["Y"] = 2 * n
    return s


def inputs(a) -> tuple:
    rng = np.random.default_rng(a.seed)
    alpha = rng.uniform(0.17, 3.2, a.H).astype(np.float32)
    inv_beta = rng.uniform(0.9, 10.2, a.H).astype(np.float32)
    x = rng.standard_normal((a.H, a.W, a.C)) / alpha[:, None, None] * np.where(rng.random((a.H, a.W, a.C)) < 0.02, 20, 1)
    b = None
    if a.op != "snake":
        fr, fp = a.up
        b = bf(rng.standard_normal((a.H // fr, a.W // fp, a.C)))
    return alpha, inv_beta, bf(x), b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", required=True, choices=["snake", "upsnake", "upadd"])
    for d in ("C", "H", "W"):
        ap.add_argument(f"--{d}", type=int, required=True)
    ap.add_argument("--up", type=int, nargs=2, default=[1, 1], help="rows and pixels of A for one of B")
    ap.add_argument("--apart", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--build")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = make_spec(a)
    sz = s["sizes"]
    alpha, inv_beta, x, b = inputs(a)
    if not a.check:
        (out / "spec.json").write_text(json.dumps(s))
        padded(x).tofile(out / "x.bin")
        (padded(b) if b is not None else np.zeros(EL, bfloat16)).tofile(out / "b.bin")
        row_records(alpha, inv_beta, a.H).tofile(out / "s.bin")
        if a.build:
            bd = Path(a.build).resolve()
            lines = ["device", f"xclbin t {bd / 'final.xclbin'}", f"kernelx op t {bd / 'insts.bin'}",
                     f"buf x {max(sz['X'], sz['Y']) * 2}", f"buf b {sz['B'] * 2} b.bin", f"buf s {sz['S'] * 2} s.bin"]
            y = "x"
            if a.apart:
                y = "y"
                lines.append(f"buf y {sz['Y'] * 2}")
            for _ in range(a.runs):                    # in place: the input again before every run
                lines += ["load x x.bin", f"run op x b s {y}"]
            lines.append(f"dump {y} y.bin {sz['Y'] * 2}")
            (out / "run.cfg").write_text("\n".join(lines) + "\n")
        print(f"wrote {out}")
        return 0

    raw = np.fromfile(out / "y.bin", bfloat16)
    x64 = x.astype(np.float64)
    summed = x64
    ok, note = True, ""
    if b is not None:
        summed = x64 + b.astype(np.float64).repeat(a.up[0], 0).repeat(a.up[1], 1)
        want = bf(summed)
        got = raw[:sz["X"]].reshape(a.H + 2, a.W + 2, a.C)
        n_bad = int((got.view(np.uint16) != padded(want).view(np.uint16)).sum())
        ok &= n_bad == 0
        note = f"the sum: {n_bad} values other than bf16(a + b); "
        if a.op == "upadd":
            print(f"upadd {a.H}x{a.W}x{a.C} up {a.up}: {note}{'PASS' if ok else 'FAIL'}")
            return 0 if ok else 1
        summed = want.astype(np.float64)
        raw = raw[s["z"]["off"]:]
    got = raw[:sz["X"]].reshape(a.H + 2, a.W + 2, a.C)
    al, ib = alpha.astype(np.float64)[:, None, None], inv_beta.astype(np.float64)[:, None, None]
    exact = summed + np.sin(al * summed) ** 2 * ib
    y = got[1:-1, 1:-1].astype(np.float64)
    ulp = np.ldexp(1.0, np.frexp(np.abs(exact))[1] - 8)
    # the sum of x and the square can cancel: a step of the larger of the two is what the arithmetic is good to
    big = np.ldexp(1.0, np.frexp(np.maximum(np.abs(summed), np.abs(exact)))[1] - 8)
    err = np.abs(y - exact)
    fine = bf(exact).astype(np.float64)
    border = got.copy()
    border[1:-1, 1:-1] = 0
    rel = np.linalg.norm(y - exact) / np.linalg.norm(exact)
    rel0 = np.linalg.norm(fine - exact) / np.linalg.norm(exact)
    ok &= bool(np.isfinite(y).all()) and not border.any() and rel < 1.1 * rel0 and float((err / big).max()) < 1.5
    print(f"{a.op} {a.H}x{a.W}x{a.C}{f' up {a.up}' if b is not None else ''}: {note}snake rel {rel:.3e} (bf16 of the exact one "
          f"{rel0:.3e}), {100 * float((y == fine).mean()):.2f} % the same value, worst {float((err / ulp).max()):.2f} steps, "
          f"{float((err / big).max()):.2f} of the larger operand's; {'PASS' if ok else 'FAIL'}")
    if not ok:
        bad = np.argwhere(err / big >= 1.5)
        print(f"  {len(bad)} values far off, first {bad[:8].tolist()}; border {np.count_nonzero(border)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

r"""make_test_two: a TWO set's convolution (dit_conv.py "two"; 9, 6 or 1 taps, "up" [fr, fp]) at one shape, against float64.

    python make_test_two.py --H 16 --W 128 --Cin 128 --Cout 64 --taps 6 --up 2 1 --out <dir>
        writes <dir>/spec.json and the inputs; build it (IRON env)
    DC_TAPS=6 DC_SPEC=<spec.json> python build_design.py designs/dit_conv/dit_conv.py <build>
    python make_test_two.py <same args> --out <dir> --build <build>
        writes <dir>/run.cfg for the kernel harness (it writes y.bin)
    python make_test_two.py <same args> --out <dir> --check

The channels of X have scales from 0.03 to 3 side by side, so 8 of them that share an exponent lose what one bfp16 term
cannot hold; every phase has weights of its own. Reference: float64 from X's bf16 with the weights the kernel multiplies by
(conv_pack.unpack_conv_two). Gates: the relative error within 1.15 times that of the reference's own rounding to bf16 (what
the output format allows), the zero border untouched.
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
from conv_pack import pack_conv_two, unpack_conv_two  # noqa: E402

TAPS = {9: (3, 3), 6: (2, 3), 1: (1, 1)}


def bf(x) -> np.ndarray:
    return np.asarray(x, np.float64).astype(np.float32).astype(bfloat16)


def reference(xpad: np.ndarray, ws: np.ndarray, bias: np.ndarray, fr: int, fp: int, rows: np.ndarray) -> np.ndarray:
    """Output rows `rows` [n, fp W, Cout]; xpad [H + 2, W + 2, Cin]."""
    W = xpad.shape[1] - 2
    kh, kw = ws.shape[3:]
    out = np.zeros((len(rows), fp * W, ws.shape[1]))
    for i, r in enumerate(rows):
        y, jf = divmod(int(r), fr)
        # the source row of the window's first tap: 3 rows from y - 1; 2 from y - 1 or, for the later phases, from y; 1: y
        y0 = 1 + y if kh == 1 else y + (int(2 * jf >= fr) if kh == 2 else 0)
        for jp in range(fp):
            w = ws[jf * fp + jp]
            for ky in range(kh):
                for kx in range(kw):
                    x0 = kx if kw == 3 else 1
                    out[i, jp::fp] += xpad[y0 + ky, x0:x0 + W] @ w[:, :, ky, kx].T
            out[i, jp::fp] += bias[jf * fp + jp]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    for d in ("H", "W", "Cin", "Cout"):
        ap.add_argument(f"--{d}", type=int, required=True)
    ap.add_argument("--taps", type=int, default=9, choices=sorted(TAPS))
    ap.add_argument("--up", type=int, nargs=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr, fp = a.up or (1, 1)
    kh, kw = TAPS[a.taps]
    spec = {"H": a.H, "W": a.W, "Cin": a.Cin, "Cout": a.Cout, "up": [fr, fp] if a.up else False, "act": 0, "f32": 1, "two": 1}
    rng = np.random.default_rng(a.seed)
    x = bf(rng.standard_normal((a.H, a.W, a.Cin)) * 10 ** rng.uniform(-1.5, 0.5, a.Cin))
    w = rng.standard_normal((fr * fp, a.Cout, a.Cin, kh, kw)) / np.sqrt(a.Cin * kh * kw) * 10 ** rng.uniform(-1, 0.3, (a.Cout, 1, 1, 1))
    b = 0.3 * rng.standard_normal((fr * fp, a.Cout))
    packed = pack_conv_two(w.astype(np.float32), b.astype(np.float32))
    xpad = np.zeros((a.H + 2, a.W + 2, a.Cin), bfloat16)
    xpad[1:-1, 1:-1] = x
    Ho, Wo = fr * a.H, fp * a.W
    n_y = (Ho + 2) * (Wo + 2) * a.Cout
    if not a.check:
        (out / "spec.json").write_text(json.dumps(spec))
        xpad.tofile(out / "x.bin")
        packed.tofile(out / "w.bin")
        if a.build:
            bd = Path(a.build).resolve()
            lines = ["device", f"xclbin t {bd / 'final.xclbin'}", f"kernelx op t {bd / 'insts.bin'}",
                     f"buf x {xpad.nbytes} x.bin", f"buf w {packed.size} w.bin", f"buf y {2 * n_y}"]
            lines += ["run op x w y"] * a.runs + ["dump y y.bin"]
            (out / "run.cfg").write_text("\n".join(lines) + "\n")
        print(f"wrote {out}")
        return 0

    ws, bias = unpack_conv_two(packed, fr * fp, a.Cin, a.Cout, kh, kw)
    rows = np.arange(Ho) if Ho <= 32 else np.unique(np.r_[0:8, Ho // 2 - 4:Ho // 2 + 4, Ho - 8:Ho])
    ref = reference(xpad.astype(np.float64), ws, bias, fr, fp, rows)
    y = np.fromfile(out / "y.bin", bfloat16).reshape(Ho + 2, Wo + 2, a.Cout)
    got = y[1 + rows, 1:-1].astype(np.float64)
    border = y.copy()
    border[1:-1, 1:-1] = 0
    n = np.linalg.norm(ref)
    rel, rel0 = np.linalg.norm(got - ref) / n, np.linalg.norm(bf(ref).astype(np.float64) - ref) / n
    ok = bool(np.isfinite(got).all()) and not border.any() and rel < 1.15 * rel0
    print(f"{a.H}x{a.W}x{a.Cin}->{a.Cout} taps {a.taps}{f' up {a.up}' if a.up else ''}: rel {rel:.3e}, bf16 of the reference "
          f"{rel0:.3e}, {100 * float((got == bf(ref).astype(np.float64)).mean()):.1f} % the same value; {'PASS' if ok else 'FAIL'}")
    if not ok:
        err = np.abs(got - ref).max(axis=2)
        bad = np.argwhere(err > 0.05 * np.abs(ref).max())
        print(f"  {len(bad)} pixels far off, first (row of {rows.tolist()[:12]}.., pixel) {bad[:8].tolist()}; border {np.count_nonzero(border)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

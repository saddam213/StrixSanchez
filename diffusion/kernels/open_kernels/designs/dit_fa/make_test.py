r"""Test vectors for dit_fa, for open_kernels/harness's run_kernel.

    python make_test.py --xclbin <x> --insts <i> --out <testdir> --L 4608 --heads 24
                        [--kv-heads H] [--causal] [--valid-len N] [--qk-scale S] [--seed S]
                        [--d 256 [--pad-from 128]] [--window W]
    python make_test.py --kernels <set> --stream <name> --out <testdir>     (an exported set)

Q, K, V are token-major [L, heads*D] (K/V [L, kv_heads*D]), D = --d (128; 256 for a
DF_DFULL=256 build), N(0, 1) scaled by --qk-scale (Q and K both, so scores scale by
its square: 1 gives a flat softmax, 3 a peaked one). --pad-from N: heads of N dims
zero-padded to D, Q scaled by sqrt(D / N) (a model with heads of N run in a D build).
Writes q.bin k.bin v.bin, ref.npz (the inputs, for compare.py) and run.cfg (three
runs, dump of O).

Then (Windows):
    open_kernels\harness\out\run_kernel.exe <testdir>\run.cfg
    python compare.py <testdir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin")
    ap.add_argument("--insts")
    ap.add_argument("--kernels")
    ap.add_argument("--stream")
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--kv-heads", type=int, default=0)
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--block", default="",
                    help="T,refs: block-causal (causal 2, a DF_GAP build: Qwen-Image 2.1's edit prefix): refs references of "
                         "T rows after 8 text rows, 6 between, each seeing its whole self")
    ap.add_argument("--valid-len", type=int, default=0)
    ap.add_argument("--qk-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--qkv-ld", type=int, default=0,
                    help="Q, K, V read in place out of one fused buffer of this row stride (DF_QKV_LD), "
                         "q at column 0, with --k-col / --v-col; the rest of a row is noise")
    ap.add_argument("--k-col", type=int, default=0)
    ap.add_argument("--v-col", type=int, default=0)
    ap.add_argument("--o-ld", type=int, default=0, help="the output's row stride (DF_O_LD)")
    ap.add_argument("--lk", type=int, default=0,
                    help="cross attention: K and V have this many rows (DF_LK), in buffers of their own")
    ap.add_argument("--gap", default="",
                    help="lo,hi: a DF_GAP build's masked keys [lo, hi) (build it with DF_GAP=1 "
                         "DF_GAP_LO=lo DF_GAP_HI=hi)")
    ap.add_argument("--d", type=int, default=128, help="the head dim (the build's DF_DFULL)")
    ap.add_argument("--pad-from", type=int, default=0,
                    help="heads of this many dims zero-padded to --d, Q scaled by sqrt(d / n)")
    ap.add_argument("--window", type=int, default=0,
                    help="a DF_WIN build's window: keys with |i - j| > W masked (the build's DF_WINDOW)")
    a = ap.parse_args()
    gap = [int(x) for x in a.gap.split(",")] if a.gap else [0, 0]
    if a.block:                          # causal 2: the gap slots are the band's rows and count
        gap, a.causal = [int(x) for x in a.block.split(",")], 2
    if a.lk and (a.kernels or a.qkv_ld or a.causal or a.window):
        ap.error("--lk goes with --xclbin / --insts and separate, unmasked or --valid-len K / V")

    if a.kernels:
        kdir = Path(a.kernels).resolve()
        s = json.loads((kdir / "dit_fa.json").read_text())["streams"][a.stream]
        if s.get("layout"):
            raise SystemExit(f"stream {a.stream} has a strided layout {s['layout']}; this harness "
                             "allocates compact Q/K/V/O buffers and cannot test it")
        xclbin, insts = kdir / "final.xclbin", kdir / f"insts_{a.stream}.bin"
        if s.get("layout"):
            ap.error(f"stream {a.stream!r} uses a runtime layout not supported by this test generator")
        L, heads, kvh = s["L"], s["heads"], s.get("kv_heads", s["heads"])
        causal, valid = bool(s.get("causal", 0)), s.get("valid_len", 0)
        D = s.get("head_dim", 128)
        window = s.get("window", 0)
    else:
        xclbin, insts = Path(a.xclbin).resolve(), Path(a.insts).resolve()
        L, heads, kvh = a.L, a.heads, a.kv_heads or a.heads
        causal, valid = a.causal, a.valid_len
        D = a.d
        window = a.window
    lk = a.lk or L
    valid = valid or lk

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    q = rng.standard_normal((L, heads * D), dtype=np.float32) * a.qk_scale
    k = rng.standard_normal((lk, kvh * D), dtype=np.float32) * a.qk_scale
    v = rng.standard_normal((lk, kvh * D), dtype=np.float32)
    if a.pad_from:                       # heads of pad_from dims, zero past them; Q carries the scale
        for x in (q, k, v):
            x.reshape(x.shape[0], -1, D)[:, :, a.pad_from:] = 0
        q *= np.sqrt(D / a.pad_from)
    q, k, v = q.astype(bfloat16), k.astype(bfloat16), v.astype(bfloat16)
    for n, x in (("q", q), ("k", k), ("v", v)):
        x.tofile(out / f"{n}.bin")
    o_ld = a.o_ld or heads * D
    np.savez(out / "ref.npz", q=q.view(np.uint16), k=k.view(np.uint16), v=v.view(np.uint16),
             L=L, heads=heads, kv_heads=kvh, causal=causal, valid_len=valid, o_ld=o_ld, lk=lk,
             gap=np.array(gap), d=D, window=window)

    ob = L * o_ld * 2
    cfg = ["device", f"xclbin G {xclbin}", f"kernelx k G {insts}"]
    if a.qkv_ld:
        fused = rng.standard_normal((L, a.qkv_ld), dtype=np.float32).astype(bfloat16)
        fused[:, :heads * D] = q
        fused[:, a.k_col:a.k_col + kvh * D] = k
        fused[:, a.v_col:a.v_col + kvh * D] = v
        fused.tofile(out / "qkv.bin")
        cfg += [f"buf qkv {fused.nbytes} qkv.bin", f"buf o {ob}"] + ["run k qkv qkv qkv o"] * a.runs
    else:
        cfg += [f"buf q {q.nbytes} q.bin", f"buf k {k.nbytes} k.bin", f"buf v {v.nbytes} v.bin",
                f"buf o {ob}"] + ["run k q k v o"] * a.runs
    cfg += [f"dump o o.bin {ob}", ""]
    (out / "run.cfg").write_text("\n".join(cfg))
    gflop = 4 * heads * L * lk * D / 1e9
    print(f"L={L} lk={lk} heads={heads}/{kvh} d={D} causal={causal} valid={valid} window={window}: "
          f"{gflop:.1f} GFLOP -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

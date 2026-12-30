r"""export_h3v_vae_npu: MiniMax-H3's video decoder blocks for the NPU (open_kernels/h3v_vae_pipeline.py), from a bundle
that already has the CPU decoder's files (export_h3v_vae.py: vae_decoder.bin and bundle.json's "vae_video").

    python utilities\dit-chain\export_h3v_vae_npu.py --bundle <dir>

Nothing is downloaded: the block Linears are read from vae_decoder.bin (the folded bf16 weights the CPU decoder runs)
and packed for dit_gemm in the planner's layout. The decoder's ends (proj_in, the registers, LayerNorm and proj_out)
stay the CPU's and keep reading vae_decoder.bin, which is not changed.

    vae_decoder_npu.bin     36 blocks' packed weights back to back (qkv, o, ffin, ffout a block: 3.94 GB); each block is
                            a buffer of the configuration, read from its offset
    vae_npu_params.bin      dit_ew's parameters (the norm's, the residual's and the q / k run's with the RoPE tables)
    schedule_vae256.json    the configuration's schedule, with the kernel streams' layout hash ("layout": the kernel
                            set's flex_kernels.json "vae" entry must have the same one)
    bundle.json             gets "vae": the schedule's name. With it, and a kernel set that has the configuration, the
                            engine runs the blocks on the NPU; without either, on the CPU as before.

--check N packs block N only and compares it with what vae_decoder_npu.bin holds (after a planner change).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "open_kernels"))
import bundle_io as BIO  # noqa: E402
import export_dit_kernels as xk  # noqa: E402  (layout_hash)
import h3v_vae_pipeline as vp  # noqa: E402


def getter(bundle: Path, entry: dict):
    """get(name) -> float32 in PyTorch's shape of vae_decoder.bin's tensor (a "panel64" Linear unpacked, a "plain"
    float32)."""
    f = np.memmap(bundle / entry["file"], np.uint8, "r")

    def get(name: str) -> np.ndarray:
        t = entry["tensors"][name]
        shape, n = t["shape"], int(np.prod(t["shape"]))
        if t["layout"] == "plain" and t["dtype"] == "f32":
            return np.frombuffer(f, np.float32, n, t["offset"]).reshape(shape).copy()
        out, inp = shape
        if t["layout"] != "panel64" or t["dtype"] != "bf16" or out % 64:
            raise SystemExit(f"{name}: not a tensor this export reads ({t['dtype']}, {t['layout']})")
        raw = np.frombuffer(f, np.uint16, n, t["offset"]).reshape(out // 64, inp // 2, 64, 2)
        w = np.ascontiguousarray(raw.transpose(0, 2, 1, 3)).reshape(out, inp)
        return (w.astype(np.uint32) << 16).view(np.float32)
    return get


def _block(job) -> np.ndarray:
    bundle, i = job
    entry = BIO.read_bundle(Path(bundle))["vae_video"]
    return vp.pack_block(getter(Path(bundle), entry), i)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", required=True, help="the model directory (with vae_decoder.bin and bundle.json)")
    ap.add_argument("--jobs", type=int, default=6, help="blocks packed at a time (3 GB of memory each)")
    ap.add_argument("--skip-weights", action="store_true",
                    help="vae_decoder_npu.bin is there: write the other files only")
    ap.add_argument("--check", type=int, default=None, help="pack this block and compare it with vae_decoder_npu.bin's")
    a = ap.parse_args()
    out = Path(a.bundle).resolve()
    bundle = BIO.read_bundle(out)
    if "vae_video" not in bundle:
        raise SystemExit(f"{out} has no \"vae_video\" entry (export_h3v_vae.py)")
    vp.check_entry(bundle["vae_video"])
    _, wbytes = vp.weight_table()
    wfile = out / vp.WEIGHTS_FILE

    if a.check is not None:
        got = _block((str(out), a.check))
        want = np.fromfile(wfile, np.uint8, wbytes, offset=a.check * wbytes)
        same = got.size == want.size and bool((got == want).all())
        print(f"block {a.check}: {'the same' if same else 'DIFFERENT'}")
        return 0 if same else 1

    t0 = time.time()
    if not a.skip_weights:
        with BIO.WeightsFile(wfile, 1, size=vp.LAYERS * wbytes) as wf, ProcessPoolExecutor(a.jobs) as ex:
            for i, packed in enumerate(ex.map(_block, [(str(out), i) for i in range(vp.LAYERS)])):
                assert packed.nbytes == wbytes and wf.add(packed) == i * wbytes, i
                print(f"  block {i}  ({time.time() - t0:.0f} s)", flush=True)
    elif not wfile.is_file() or wfile.stat().st_size != vp.LAYERS * wbytes:
        raise SystemExit(f"--skip-weights: {wfile} is not this planner's")
    vp.fill_params().view(np.uint8).tofile(out / vp.PARAMS_FILE)
    pl = vp.plan()
    layout = xk.layout_hash(vp.vae_streams())
    name = f"schedule_{pl.key}.json"
    (out / name).write_text(json.dumps(vp.schedule(pl, layout)), encoding="utf-8")
    BIO.update_bundle(out, {"vae": name})
    print(f"OK: {vp.WEIGHTS_FILE} ({vp.LAYERS * wbytes / 2 ** 30:.2f} GiB), {vp.PARAMS_FILE}, {name} (layout {layout}), "
          f"bundle.json \"vae\" in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

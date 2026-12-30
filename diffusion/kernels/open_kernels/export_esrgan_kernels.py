r"""export_esrgan_kernels: the ESRGAN-NPU2 kernel set (esrgan_pipeline.py), which runs every RRDBNet 64 / 32 upscaler
(diffusion\image\upscaler.cpp, sf_upscale_*): its conv and vew sets, one ELF per tile size, the tile's schedule and the
manifest.

    . C:\dev\mlir-aie\iron_env.ps1
    python open_kernels\export_esrgan_kernels.py --out <build folder> [--tiles 128] [--jobs 3]

Writes flex_esrgan_t<T>.elf (the conv and vew sets as one hardware context, compose_elf.py's layout: a configure-only
kernel per set in `main`, a kernel per stream), schedule_esrgan_t<T>.json (esrgan_pipeline.schedule) and, last,
flex_kernels.json ("format" tensorstack-esrgan-kernels-v1; pack-kernels.ps1 reads its family). The kernel set folder
is those files. A stream's compile fails now and then with `llc: error: invalid argument`: run again, the builds are
kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compose_elf as ce  # noqa: E402
import esrgan_pipeline as ep  # noqa: E402
import export_dit_kernels as xk  # noqa: E402


def compose(out: Path, T: int, specs: dict[str, dict], jobs: int) -> dict:
    """The tile's ELF from the built sets (export_flex_kernels' VAE configuration, without heads)."""
    names = [s for s in ep.SETS if specs.get(s)]
    prjs = {(s, n): out / xk.SET_DIRS[s] / "build" / n / "final.prj" for s in names for n in specs[s]}
    for k, p in prjs.items():
        if not (p / "aie.mlir").is_file():
            raise SystemExit(f"{p / 'aie.mlir'} is missing: build stream {k[1]} of set {k[0]}")
    work = out / "elf_build"
    first = {s: next(iter(specs[s])) for s in names}
    cfg_text = ce.module_text([ce.device_text(prjs[(s, first[s])], s, first[s]) for s in names], names)
    cfg_objs = list({o.name: o for s in names for o in ce._objs(prjs[(s, first[s])])}.values())

    def one(key):
        s, n = key
        return key, ce._aiecc(work / s / n, ce.module_text([ce.device_text(prjs[key], s, n)], [s]), ce._objs(prjs[key]))

    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        cfg_f = ex.submit(ce._aiecc, work / f"_config_t{T}", cfg_text, cfg_objs)
        built = dict(ex.map(one, prjs))
        cfg_prj = cfg_f.result()
    print(f"  composed {len(prjs)} streams in {time.time() - t0:.0f} s", flush=True)

    cfg = json.loads((cfg_prj / "full_elf_config.json").read_text())
    main = {k["name"]: k for k in cfg["xrt-kernels"]}["main"]
    pdis = main["PDIs"]
    empties = tuple(sorted(p["id"] for p in pdis if Path(p["PDI_file"]).stem.startswith("empty")))
    if len(empties) != 2:
        raise SystemExit(f"the configuration build has {len(empties)} empty devices, expected 2")
    inst = []
    for s in names:
        a, b = ce.cfg_variants((cfg_prj / f"npu_insts_full_elf_main_cfg_{s}.bin").read_bytes(), empties)
        for nm, code in ((f"cfg_{s}_a", a), (f"cfg_{s}_b", b)):
            f = work / f"cfg_t{T}" / f"{nm}.bin"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(code)
            inst.append({"TXN_ctrl_code_file": str(f.resolve()), "id": nm})
    kernels = [{"name": "main", "PDIs": pdis, "arguments": main["arguments"], "instance": inst}]
    for s in names:
        n_args = max(ce.arg_count(prjs[(s, n)]) for n in specs[s])
        insts = []
        for n in specs[s]:
            f = built[(s, n)] / f"npu_insts_full_elf_{s}_{n}.bin"
            if not f.is_file():
                raise SystemExit(f"{f} is missing")
            insts.append({"TXN_ctrl_code_file": str(f.resolve()), "id": n})
        kernels.append({"name": s, "PDIs": pdis,
                        "arguments": [{"name": f"arg_{i}", "offset": hex(8 * i), "type": "char *"} for i in range(n_args)],
                        "instance": insts})
    cfg_json = work / f"full_elf_config_t{T}.json"
    cfg_json.write_text(json.dumps({"xrt-kernels": kernels}, indent=2))
    elf = out / f"flex_esrgan_t{T}.elf"
    tmp = out / (elf.name + ".tmp")
    r = subprocess.run(["aiebu-asm", "-t", "aie2_config", "-j", str(cfg_json), "-o", str(tmp)],
                       capture_output=True, text=True)
    if r.returncode or not tmp.is_file():
        raise SystemExit(f"aiebu-asm failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    tmp.replace(elf)
    sched = f"schedule_esrgan_t{T}.json"
    (out / sched).write_text(json.dumps(ep.schedule(T)), encoding="utf-8")
    print(f"  {elf} ({elf.stat().st_size / 2 ** 20:.1f} MiB), {sched}", flush=True)
    return {"elf": elf.name, "schedule": sched, "sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
            "sets": names, "cfg": {s: [f"main:cfg_{s}_a", f"main:cfg_{s}_b"] for s in names}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", default=",".join(map(str, ep.DEFAULT_TILES)))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="compose from the streams already built")
    a = ap.parse_args()
    tiles = sorted({int(t) for t in a.tiles.split(",")})
    if any(t % 128 for t in tiles):
        raise SystemExit("a tile is a multiple of 128 pixels")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / ep.MANIFEST).unlink(missing_ok=True)
    specs = ep.all_streams(tiles)
    if not a.no_build:
        xk.build_vae_sets(out, specs, ep.FAMILY, a.force, a.jobs, {})
    manifest = {"format": ep.FORMAT, "family": ep.FAMILY, "layout": xk.layout_hash(specs), "nf": ep.NF,
                "gc": ep.GC, "halo": ep.DEFAULT_HALO, "buckets": {}, "tiles": {}}
    for T in tiles:
        manifest["tiles"][str(T)] = compose(out, T, ep.streams(T), a.jobs)
    (out / ep.MANIFEST).write_text(json.dumps(manifest | {"complete": True}, indent=2) + "\n", encoding="utf-8")
    print(f"OK: tiles {tiles} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

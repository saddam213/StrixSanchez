r"""export_acemusic_kernels: the ACEMusic-NPU2 kernel set (acemusic_pipeline.py), which runs the blocks of ACE Music V1's
spectral decoder: its three dit_conv sets (9, 6 and 1 taps, "two") and its snake_ew set in one ELF, the program and the
description of the weights.

    . C:\dev\mlir-aie\iron_env.ps1
    python open_kernels\export_acemusic_kernels.py --out <build folder> [--jobs 4]

Writes flex_acemusic.elf (one hardware context, compose_elf.py's layout: a configure-only kernel per set in `main`, a
kernel per stream), schedule_acemusic.json (acemusic_pipeline.schedule), model_bundle.json (acemusic_pipeline.bundle) and,
last, flex_kernels.json (pack-kernels.ps1 reads its family; its one bucket is the tile's 128 frames). The kernel set folder
is those files. A stream's compile fails now and then with `llc: error: invalid argument`: run again, the builds are kept.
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
import acemusic_pipeline as ap  # noqa: E402
import compose_elf as ce  # noqa: E402
import export_dit_kernels as xk  # noqa: E402

SNAKE_DESIGN = HERE / "designs" / "snake_ew" / "snake_ew.py"


def design(kset: str) -> tuple[Path, str, dict]:
    """(design, its spec's environment variable, the build options) of a set."""
    taps = ap.SETS[kset]
    return (xk.CONV_DESIGN, "DC_SPEC", {"DC_TAPS": taps}) if taps else (SNAKE_DESIGN, "SE_SPEC", {})


def build_sets(out: Path, specs: dict[str, dict], force: bool, jobs: int) -> None:
    for kset, streams in specs.items():
        path, env_key, extra = design(kset)
        kout = out / kset
        kout.mkdir(exist_ok=True)
        marker = kout / "streams.json"
        marker.unlink(missing_ok=True)
        print(f"{path.stem} set ({kset}): {len(streams)} streams -> {kout}", flush=True)
        dirs = xk.build_many({n: (sp | extra, {env_key: json.dumps(sp), **extra}, path, kout) for n, sp in streams.items()},
                             force, jobs)
        xk.assemble(kout, dirs, marker, {"family": ap.FAMILY, "kernel": path.stem, **extra, "streams": streams})


def compose(out: Path, specs: dict[str, dict], jobs: int) -> dict:
    """The ELF from the built sets: the manifest's bucket."""
    names = list(specs)
    prjs = {(s, n): out / s / "build" / n / "final.prj" for s in names for n in specs[s]}
    for k, p in prjs.items():
        if not (p / "aie.mlir").is_file():
            raise SystemExit(f"{p / 'aie.mlir'} is missing: build stream {k[1]} of set {k[0]}")
    work = out / "elf_build"
    first = {s: next(iter(specs[s])) for s in names}
    cfg_text = ce.module_text([ce.device_text(prjs[(s, first[s])], s, first[s]) for s in names], names)
    cfg_objs = {}
    for s in names:                                  # the convolution sets' objects have the same names
        for o in ce._objs(prjs[(s, first[s])]):
            if cfg_objs.setdefault(o.name, o).read_bytes() != o.read_bytes():
                raise SystemExit(f"{o} is another object than {cfg_objs[o.name]}")

    def one(key):
        s, n = key
        return key, ce._aiecc(work / s / n, ce.module_text([ce.device_text(prjs[key], s, n)], [s]), ce._objs(prjs[key]))

    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        cfg_f = ex.submit(ce._aiecc, work / "_config", cfg_text, list(cfg_objs.values()))
        built = dict(ex.map(one, prjs))
        cfg_prj = cfg_f.result()
    print(f"  composed {len(prjs)} streams in {time.time() - t0:.0f} s", flush=True)

    main = {k["name"]: k for k in json.loads((cfg_prj / "full_elf_config.json").read_text())["xrt-kernels"]}["main"]
    pdis = main["PDIs"]
    empties = tuple(sorted(p["id"] for p in pdis if Path(p["PDI_file"]).stem.startswith("empty")))
    if len(empties) != 2:
        raise SystemExit(f"the configuration build has {len(empties)} empty devices, expected 2")
    inst = []
    for s in names:
        for v, code in zip("ab", ce.cfg_variants((cfg_prj / f"npu_insts_full_elf_main_cfg_{s}.bin").read_bytes(), empties)):
            f = work / "cfg" / f"cfg_{s}_{v}.bin"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(code)
            inst.append({"TXN_ctrl_code_file": str(f.resolve()), "id": f"cfg_{s}_{v}"})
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
    cfg_json = work / "full_elf_config.json"
    cfg_json.write_text(json.dumps({"xrt-kernels": kernels}, indent=2))
    elf = out / "flex_acemusic.elf"
    tmp = out / (elf.name + ".tmp")
    r = subprocess.run(["aiebu-asm", "-t", "aie2_config", "-j", str(cfg_json), "-o", str(tmp)], capture_output=True, text=True)
    if r.returncode or not tmp.is_file():
        raise SystemExit(f"aiebu-asm failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    tmp.replace(elf)
    print(f"  {elf} ({elf.stat().st_size / 2 ** 20:.1f} MiB)", flush=True)
    return {"elf": elf.name, "schedule": "schedule_acemusic.json", "sha256": hashlib.sha256(elf.read_bytes()).hexdigest()}


def main() -> int:
    pa = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    pa.add_argument("--out", required=True)
    pa.add_argument("--jobs", type=int, default=4)
    pa.add_argument("--force", action="store_true")
    pa.add_argument("--no-build", action="store_true", help="compose from the streams already built")
    a = pa.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / ap.MANIFEST).unlink(missing_ok=True)
    specs = ap.streams()
    if not a.no_build:
        build_sets(out, specs, a.force, a.jobs)
    layout = xk.layout_hash(specs)
    manifest = {"format": ap.FORMAT, "family": ap.FAMILY, "layout": layout, "sets": list(specs),
                "cfg": {s: [f"main:cfg_{s}_a", f"main:cfg_{s}_b"] for s in specs},
                "buckets": {str(ap.FRAMES): compose(out, specs, a.jobs)}}
    (out / "schedule_acemusic.json").write_text(json.dumps(ap.schedule()), encoding="utf-8")
    (out / "model_bundle.json").write_text(json.dumps(ap.bundle(layout), indent=1), encoding="utf-8")
    (out / ap.MANIFEST).write_text(json.dumps(manifest | {"complete": True}, indent=2) + "\n", encoding="utf-8")
    print(f"OK -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

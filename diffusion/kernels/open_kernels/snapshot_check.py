r"""snapshot_check: the planners against built kernel sets, and against a digest of themselves -- the gate for a
planner or exporter refactor (no build, no checkpoint, a few seconds).

    python -I -B open_kernels\snapshot_check.py <kernel set or a folder of them> [...]
        [--record <digest.json>] [--compare <digest.json>]

A folder of kernel sets may be the runtime's xclbins folder (run\xclbins: a set is <family>\open_kernels). Per kernel
set (a folder with flex_kernels.json), its family's planner rebuilds every bucket's and edit's schedule_*.json and the
layout hash: both must equal the set's. --record writes a digest of what the planners export beyond that (each
bucket's schedule at other step counts, the streams of every set, the head slots and values, the VAE plan and its
schedule, the parameter table, the weight shapes, the sigmas and DT, the module constants); --compare checks the
planners against such a digest made before a change. Exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_flex_kernels as fk  # noqa: E402

SIMPLE = (int, float, str, bool, tuple, list, dict)


def kernel_sets(paths: list[str]) -> list[Path]:
    """The kernel set folders named, or found one level below a named folder (or in its open_kernels folder: the
    runtime's xclbins\\<family>\\open_kernels)."""
    out = []
    for p in map(Path, paths):
        if (p / fk.MANIFEST).is_file():
            out.append(p)
            continue
        for d in sorted(p.iterdir()):
            out += [s for s in (d, d / "open_kernels") if (s / fk.MANIFEST).is_file()]
    return out


def dumps(x) -> str:
    """JSON of x, tuple keys as strings, numpy values as lists."""
    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(w) for k, w in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(w) for w in v]
        if hasattr(v, "tolist"):
            return v.tolist()
        return v
    return json.dumps(plain(x), default=repr)


def attempt(fn, *args, **kw) -> str:
    """dumps(fn(...)), or the exception's type and text."""
    try:
        return dumps(fn(*args, **kw))
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def fake_vae_tables(pl) -> tuple[dict, dict]:
    """vae_schedule's weight table and norm index made up from the plan's refs (any values do: both builds get the
    same)."""
    table, index = {}, {}
    for o in pl.ops:
        for r in o["args"]:
            if r[0].endswith("_w") and r[1] not in table:
                table[r[1]] = (4096 * len(table), 100 + len(table))
            elif r[0].endswith("_gn") and r[1] not in index:
                index[r[1]] = len(index)
    return table, index


def digest(fam, buckets: list[int]) -> dict[str, str]:
    """{item: sha256} of what the family's planner exports."""
    mod = SimpleNamespace(**fam.schedule.__globals__)      # the planner's module (acestep XL's has no import name)
    items = {}
    for T in buckets:
        items[f"schedule t{T}"] = attempt(lambda: fam.schedule(fam.plan(T)))
        for steps in (1, 2, 3):
            items[f"schedule t{T} steps {steps}"] = attempt(lambda: mod.schedule(mod.plan(steps, T)))
    sets = fam.streams(buckets)
    items["streams"] = dumps(sets)
    items["slots"] = attempt(fam.slots, sets)
    items["values"] = attempt(fam.values, buckets)
    if fam.vae:
        items["vae streams"] = attempt(fam.vae_streams, fam.vae)
    if hasattr(mod, "plan_vae"):
        def vae():
            pl = mod.plan_vae(512)
            table, index = fake_vae_tables(pl)
            return [pl.key, pl.buffers, pl.ops, mod.vae_schedule(pl, table, index, 12345, 678)]
        items["vae plan"] = attempt(vae)
    for name in ("param_table", "host_weight_names", "param_slots"):
        if hasattr(mod, name):
            items[name] = attempt(getattr(mod, name))
    for name in ("dit_weight_specs", "te_weight_specs"):
        if hasattr(mod, name):
            items[name] = attempt(lambda: {k: list(v[:2]) for k, v in getattr(mod, name)().items()})
    for name in dir(mod):
        if name.endswith("_sigmas") and callable(getattr(mod, name)):
            items[name] = attempt(getattr(mod, name))
            items[name + " dt"] = attempt(lambda: mod.dt_params(getattr(mod, name)()).tobytes().hex())
    items["dt_params()"] = attempt(lambda: mod.dt_params().tobytes().hex())
    consts = {k: dumps(getattr(mod, k)) for k in dir(mod) if k.isupper() and isinstance(getattr(mod, k), SIMPLE)}
    items["constants"] = dumps({k: v for k, v in consts.items() if " at 0x" not in v})   # not FAMILIES' functions
    return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in items.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets", nargs="+", help="kernel set folders, or folders holding them")
    ap.add_argument("--record", help="write the planners' digest here")
    ap.add_argument("--compare", help="check the planners against this digest")
    a = ap.parse_args()
    bad, digests = 0, {}
    for d in kernel_sets(a.sets):
        man = json.loads((d / fk.MANIFEST).read_text(encoding="utf-8"))
        name, t0 = man["family"], time.time()
        if man.get("format") == "tensorstack-esrgan-kernels-v1":
            # the upscaler's set (esrgan_pipeline.py): its tiles' schedules and the layout of their streams
            import esrgan_pipeline as ep
            import export_dit_kernels as xk
            tiles = sorted(int(t) for t in man["tiles"])
            diff = [T for T in tiles if (d / man["tiles"][str(T)]["schedule"]).read_bytes()
                    != json.dumps(ep.schedule(T)).encode("utf-8")]
            lay_ok = xk.layout_hash(ep.all_streams(tiles)) == man.get("layout")
            print(f"{name:32s} schedules equal {len(tiles) - len(diff)}/{len(tiles)}{' DIFF ' + str(diff) if diff else ''}; "
                  f"layout {'equal' if lay_ok else 'DIFF'} ({time.time() - t0:.1f} s)", flush=True)
            bad += bool(diff or not lay_ok)
            if a.record or a.compare:
                digests[name] = {"streams": hashlib.sha256(dumps(ep.all_streams(tiles)).encode()).hexdigest(),
                                 "constants": hashlib.sha256(dumps({k: getattr(ep, k) for k in dir(ep) if k.isupper()
                                                                    and isinstance(getattr(ep, k), SIMPLE)}).encode()).hexdigest()}
            continue
        if man.get("format") == "strixflow-acemusic-kernels-v1":
            # ACE Music's decoder (acemusic_pipeline.py): its schedule, what the engine packs by, the layout of its streams
            import acemusic_pipeline as am
            import export_dit_kernels as xk
            lay_ok = xk.layout_hash(am.streams()) == man.get("layout")
            sch_ok = (d / man["buckets"][str(am.FRAMES)]["schedule"]).read_text(encoding="utf-8") == json.dumps(am.schedule())
            bun_ok = json.loads((d / "model_bundle.json").read_text(encoding="utf-8")) == json.loads(json.dumps(am.bundle(man.get("layout"))))
            print(f"{name:32s} schedule {'equal' if sch_ok else 'DIFF'}; bundle {'equal' if bun_ok else 'DIFF'}; "
                  f"layout {'equal' if lay_ok else 'DIFF'} ({time.time() - t0:.1f} s)", flush=True)
            bad += not (lay_ok and sch_ok and bun_ok)
            if a.record or a.compare:
                digests[name] = {"streams": hashlib.sha256(dumps(am.streams()).encode()).hexdigest(),
                                 "bundle": hashlib.sha256(dumps(am.bundle("")).encode()).hexdigest()}
            continue
        fam = fk.FAMILIES[name]()
        buckets = sorted(int(b) for b in man["buckets"])
        sets = fam.streams(buckets)
        vae = fam.vae_streams(fam.vae) if fam.vae else {}
        diff = [T for T in buckets
                if (d / man["buckets"][str(T)]["schedule"]).read_bytes()
                != json.dumps(fam.schedule(fam.plan(T))).encode("utf-8")]
        diff += [f"e{N}" for N in sorted(int(e) for e in man.get("edits", {}))
                 if (d / man["edits"][str(N)]["schedule"]).read_bytes()
                 != json.dumps(fam.schedule(fam.edit_plan(N))).encode("utf-8")]
        # export_flex_kernels.compose's layout: a family whose VAE configuration is optional (vae_layout) keeps the
        # VAE's streams out of it
        layout = fam.layout(fk.merged(sets, {} if fam.vae_layout else vae)) if fam.layout else None
        lay_ok = layout == man.get("layout")
        fields = {k: (man.get(k), v) for k, v in (("text_tokens", fam.text_tokens), ("size_step", fam.size_step))
                  if man.get(k) != v}
        n_sch = len(buckets) + len(man.get("edits", {}))
        line = (f"{name:32s} schedules equal {n_sch - len(diff)}/{n_sch}"
                f"{' DIFF ' + str(diff) if diff else ''}; layout {'equal' if lay_ok else 'DIFF'}"
                f"{'; manifest fields differ ' + str(fields) if fields else ''}")
        bad += bool(diff or not lay_ok or fields)
        if a.record or a.compare:
            digests[name] = digest(fam, buckets)
        if a.compare:
            want = json.loads(Path(a.compare).read_text(encoding="utf-8")).get(name, {})
            changed = sorted(k for k in want.keys() | digests[name].keys() if want.get(k) != digests[name].get(k))
            line += f"; digest {'equal' if not changed else 'DIFF ' + str(changed)}"
            bad += bool(changed)
        print(f"{line} ({time.time() - t0:.1f} s)", flush=True)
    if a.record:
        Path(a.record).write_text(json.dumps(digests, indent=1), encoding="utf-8")
        print(f"digest of {len(digests)} families -> {a.record}")
    print("OK" if not bad else f"{bad} kernel set(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

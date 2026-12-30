r"""bundle_io: what every model-directory exporter writes the same way.

    update_bundle        bundle.json read, changed in place and written back: an exporter's entries replace theirs
                         where they stand, every other exporter's entries are kept (one rule for all of them)
    write_config         config.json, the same way
    WeightsFile          a file of tensors, each at a multiple of `align`, written to <name>.part and renamed when it is
                         complete and as long as expected
    Progress             transformer.bin.part and progress.json for an export that runs in parts (a run resumes where
                         the last one stopped)
    write_weights        transformer.bin packed by a process pool; weight_table / read_weights / check_weights: its
                         table from the shapes alone, read back and checked (--skip-weights)
    write_split_weights  transformer.bin and text_encoder.bin, for a model whose text encoder runs on the NPU
    write_host           transformer_host.bin; raw_tensor, host_getter
    write_vae_files      vae_decoder_npu.bin, vae_S.bin, qin_<R>.bin and the VAE configuration's schedule
    write_schedules      the buckets' schedule_<key>.json; layout: their layout hash
    parse_buckets, copy_legal, same_files
    link_same            a base bundle's files that are byte-equal to its turbo sibling's, made hard links
    add_guidance_args    --default-steps / --guidance / --negative / --link-from; guidance_entries: their "scheduler" keys
    write_embed          a text encoder's embedding table as raw bf16 (text_embeddings.bin)

Importing it puts open_kernels (the planners) and this folder (safetensors_np) on the path, so an exporter imports
its planner and the checkpoint reader directly.

Text files are written as Path.write_text writes them (newlines translated), so a file whose content is unchanged is
rewritten byte for byte.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / "open_kernels", HERE):         # diffusion\kernels\open_kernels, utilities\dit-chain
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ALIGN = 4096
BUNDLE = "bundle.json"
CONFIG = "config.json"
TRANSFORMER = "transformer.bin"          # bundle.json "weights_file": the transformer's packed weights
TEXT_ENCODER = "text_encoder.bin"        # an NPU text encoder's packed weights (their entries' "file")


# ---------------------------------------------------------------------------- JSON files

def write_json(path: Path, obj, indent=None, newline: bool = False, retries: int = 50) -> None:
    """path written through a temporary file (path + .tmp), the replace retried while another process has the file
    open (Windows)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent) + ("\n" if newline else ""), encoding="utf-8")
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.1)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def read_bundle(directory: Path) -> dict:
    """bundle.json of a model directory ({} when there is none)."""
    return read_json(Path(directory) / BUNDLE)


def update_bundle(directory: Path, entries: dict, owned=()) -> list[str]:
    """bundle.json with `entries` written into it: each replaces its key where the key stands (a new key goes last), a
    key of `owned` that entries lack is dropped, every other key is kept as it is. Returns the keys kept."""
    path = Path(directory) / BUNDLE
    bundle = read_json(path)
    kept = [k for k in bundle if k not in entries and k not in owned]
    bundle = {k: v for k, v in bundle.items() if k in entries or k not in owned} | entries
    write_json(path, bundle, indent=1)
    return kept


def write_config(directory: Path, config: dict) -> None:
    """config.json with `config` written into it (its other keys kept)."""
    path = Path(directory) / CONFIG
    write_json(path, read_json(path) | config, indent=1, newline=True)


# ---------------------------------------------------------------------------- weights files

class WeightsFile:
    """A file of tensors written in order, each at a multiple of `align` (1: back to back). It is written as
    <name>.part and renamed to its name on close, after a check against `size` (the bytes it must have) when given.

        with WeightsFile(out / "transformer.bin") as wf:
            table[name] = {"offset": wf.add(packed), "bytes": packed.nbytes}
    """

    def __init__(self, path: Path, align: int = ALIGN, size: int | None = None):
        self.path, self.align, self.size = Path(path), align, size
        self.part = self.path.with_name(self.path.name + ".part")
        self.f = open(self.part, "wb")
        self.off = 0

    def add(self, data: np.ndarray, offset: int | None = None) -> int:
        """Write data at the next aligned offset (or at `offset`, which must not be before it); returns the offset."""
        at = self.off + (-self.off % self.align) if offset is None else offset
        if at < self.off:
            raise ValueError(f"{self.path.name}: offset {at} is before the end {self.off}")
        self.f.write(b"\0" * (at - self.off))
        np.ascontiguousarray(data).tofile(self.f)
        self.off = at + data.nbytes
        return at

    def close(self) -> None:
        self.f.close()
        if self.size is not None and self.off != self.size:
            raise SystemExit(f"{self.part}: {self.off} bytes, expected {self.size}")
        self.part.replace(self.path)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is None:
            self.close()
        else:
            self.f.close()


class Progress:
    """transformer.bin.part and the table of what it holds so far (progress.json in `work`), for an export that packs in
    several runs; `tag` (when given) ties the table to what it was packed from."""

    def __init__(self, out: Path, work: Path, tag: dict | None = None):
        self.part, self.file = out / "transformer.bin.part", work / "progress.json"
        d = read_json(self.file)
        self.weights = d.get("weights", {})
        if tag is not None and self.weights and d.get("tag") != tag:
            raise SystemExit(f"{self.file} was packed with {d.get('tag')}, not {tag}: delete it and {self.part}")
        self.tag = tag
        end = max((e["offset"] + e["bytes"] for e in self.weights.values()), default=0)
        final = out / "transformer.bin"
        if not self.part.is_file() and self.weights and final.is_file() and final.stat().st_size == end:
            self.part = final                    # a finished export: transformer.bin holds every recorded weight
        elif self.part.is_file():
            size = self.part.stat().st_size
            if size < end:
                raise SystemExit(f"{self.part}: {size} bytes, progress.json records {end}: delete both and pack again")
            if size > end:
                print(f"{self.part}: cut back from {size} to {end} bytes (a weight was cut short)", flush=True)
                with open(self.part, "r+b") as f:
                    f.truncate(end)
        elif self.weights:
            raise SystemExit(f"{self.file} records {len(self.weights)} weights but {self.part} is missing")

    def add(self, name: str, packed: np.ndarray) -> None:
        with open(self.part, "ab") as f:
            off = f.tell()
            pad = -off % ALIGN
            f.write(b"\0" * pad)
            packed.tofile(f)
            f.flush()
            os.fsync(f.fileno())
        self.weights[f"w:{name}"] = {"offset": off + pad, "bytes": int(packed.size)}
        write_json(self.file, ({"tag": self.tag} if self.tag is not None else {}) | {"weights": self.weights})


def weight_table(sizes, align: int = ALIGN) -> tuple[dict, int]:
    """transformer.bin's table ({w:name: {offset, bytes}}) for (name, bytes) in file order, and the file's size: fixed
    by the shapes alone (a packed weight is K N 9 / 8 bytes)."""
    table, off = {}, 0
    for name, nb in sizes:
        off += -off % align
        table[f"w:{name}"] = {"offset": off, "bytes": nb}
        off += nb
    return table, off


def packed_sizes(*specs: dict) -> list[tuple[str, int]]:
    """(name, bytes) of planner weight specs ({name: (K, N, ...)}), in order."""
    return [(name, s[0] * s[1] * 9 // 8) for spec in specs for name, s in spec.items()]


def write_weights(path: Path, todo: list[tuple[str, tuple]], worker, jobs: int, every: int = 20,
                  sizes: list[tuple[str, int]] | None = None) -> dict:
    """transformer.bin: worker(job) packs each (name, job) of todo in a pool of `jobs` processes, in todo's order;
    returns {w:name: {offset, bytes}}. With sizes (packed_sizes'), each weight must have its size and the file the
    table's."""
    table, total = weight_table(sizes) if sizes is not None else (None, None)
    weights, t0 = {}, time.time()
    with WeightsFile(path, size=total) as wf, ProcessPoolExecutor(jobs) as ex:
        for i, ((name, _), packed) in enumerate(zip(todo, ex.map(worker, [job for _, job in todo]))):
            weights[f"w:{name}"] = {"offset": wf.add(packed), "bytes": int(packed.size)}
            if table is not None and weights[f"w:{name}"] != table[f"w:{name}"]:
                raise SystemExit(f"{name}: {packed.size} bytes packed, the table has {table[f'w:{name}']}")
            if i % every == 0 or i == len(todo) - 1:
                print(f"  [{i + 1}/{len(todo)}] {name}  {wf.off / 2**30:.2f} GiB  {time.time() - t0:.0f} s", flush=True)
    return weights


def write_split_weights(out: Path, dit: list[tuple[str, tuple]], te: list[tuple[str, tuple]], worker, jobs: int,
                        dit_sizes: list[tuple[str, int]], te_sizes: list[tuple[str, int]], every: int = 20) -> dict:
    """transformer.bin (dit) and text_encoder.bin (te, the NPU text encoder), each written by write_weights from
    offset 0 in its todo's order: a text encoder packed alike for two models is the same file. Returns one table,
    the te entries with "file": text_encoder.bin (the engine's Impl::weight_file)."""
    weights = write_weights(out / TRANSFORMER, dit, worker, jobs, every, dit_sizes)
    text = write_weights(out / TEXT_ENCODER, te, worker, jobs, every, te_sizes)
    return weights | {k: v | {"file": TEXT_ENCODER} for k, v in text.items()}


def read_weights(out: Path) -> dict:
    """--skip-weights: transformer.bin's table as the last run left it (weights.json, else bundle.json's)."""
    if (out / "weights.json").is_file():
        return read_json(out / "weights.json")
    return read_bundle(out)["weights"]


def check_weights(out: Path, weights: dict, sizes) -> None:
    """--skip-weights: the table must hold the planner's weights at their sizes (any order: a resumed pack's) and
    each file it names (an entry's "file", else transformer.bin) be as long as its entries say."""
    if {k: v["bytes"] for k, v in weights.items()} != {f"w:{n}": nb for n, nb in sizes}:
        raise SystemExit("--skip-weights: the weights table is not this planner's (pack them again)")
    for name in {e.get("file", TRANSFORMER) for e in weights.values()}:
        end = max(e["offset"] + e["bytes"] for e in weights.values() if e.get("file", TRANSFORMER) == name)
        if not (out / name).is_file() or (out / name).stat().st_size != end:
            raise SystemExit(f"--skip-weights: {name}'s size is not its table's (pack them again)")


# ---------------------------------------------------------------------------- transformer_host.bin

def raw_tensor(st, name: str) -> tuple[np.ndarray, dict]:
    """A tensor's raw bytes and its safetensors entry."""
    f_, meta = st._where[name]
    mm, base = st._maps[f_]
    lo, hi = meta["data_offsets"]
    return np.asarray(mm[base + lo:base + hi]), meta


def raw_bf16(st, names, round_f32: bool = False):
    """(name, raw bytes, entry) of checkpoint tensors stored as BF16 (transformer_host.bin holds them as they are).
    round_f32: an F32 checkpoint's tensors rounded to bf16 (to nearest even), what its bf16 inference runs (ACE-Step
    XL SFT ships F32 files of a bf16 model)."""
    for name in names:
        raw, meta = raw_tensor(st, name)
        if meta["dtype"] == "F32" and round_f32:
            raw = raw.view("<f4").astype(bfloat16).view(np.uint8)
        elif meta["dtype"] != "BF16":
            raise SystemExit(f"{name}: {meta['dtype']}, transformer_host.bin holds the checkpoint's BF16")
        yield name, raw, {"shape": list(meta["shape"]), "dtype": "bf16"}


def write_host(path: Path, tensors, align: int = ALIGN) -> dict:
    """transformer_host.bin from (name, data, entry) in order, each at a multiple of align; returns
    {name: {offset, **entry}}."""
    host = {}
    with WeightsFile(path, align) as wf:
        for name, data, entry in tensors:
            host[name] = {"offset": wf.add(data)} | entry
    return host


def host_getter(path: Path, table: dict):
    """get(name) -> float32 of transformer_host.bin's entry (what the engine reads): f32, else bf16."""
    mm = np.memmap(path, np.uint8, "r")

    def get(name):
        e = table[name]
        f32 = e.get("dtype") == "f32"
        n = int(np.prod(e["shape"]))
        raw = np.asarray(mm[e["offset"]:e["offset"] + n * (4 if f32 else 2)])
        v = raw.view(np.float32) if f32 else (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return v.reshape(e["shape"]).astype(np.float32)
    return get


def write_embed(te, path: Path) -> dict:
    """model.embed_tokens of a text encoder (safetensors_np.SafeTensors) as raw bf16 rows (Engine::set_tokens reads
    bf16); returns the tensor's safetensors entry (its shape is the table's rows and width)."""
    f_, meta = te._where["model.embed_tokens.weight"]
    mm, base = te._maps[f_]
    lo, hi = meta["data_offsets"]
    raw = np.asarray(mm[base + lo:base + hi])
    dt = meta["dtype"]
    if dt == "BF16":
        raw.tofile(path)
    elif dt in ("F32", "F16"):
        raw.view(np.float32 if dt == "F32" else np.float16).astype(bfloat16).tofile(path)
    else:
        raise SystemExit(f"embed_tokens dtype {dt} is not supported (BF16, F16 or F32)")
    return meta


# ---------------------------------------------------------------------------- VAE, schedules, layout

def write_vae_files(out: Path, planner, packed, R: int = 512) -> tuple[object, str, list[str]]:
    """The VAE configuration's files from a packing's (weights, table, norm blocks, index): vae_decoder_npu.bin,
    vae_S.bin, qin_<R>.bin (QIN's constant column 512) and its schedule (planner.plan_vae / vae_schedule). Returns
    (the plan, the schedule's file name, the files)."""
    wbytes, vtable, blocks, vindex = packed
    wbytes.tofile(out / "vae_decoder_npu.bin")
    blocks.view(np.uint16).tofile(out / "vae_S.bin")
    vpl = planner.plan_vae(R)
    qin = vpl.vae.buffers["QIN"]
    q = np.zeros((qin.H * qin.W, qin.C), bfloat16)
    q[:, 512] = 1
    q.tofile(out / f"qin_{vpl.R}.bin")
    vname = f"schedule_{vpl.key}.json"
    (out / vname).write_text(json.dumps(planner.vae_schedule(vpl, vtable, vindex, wbytes.size, blocks.size * 2)),
                             encoding="utf-8")
    return vpl, vname, ["vae_decoder_npu.bin", "vae_S.bin", f"qin_{vpl.R}.bin", vname]


def write_schedules(out: Path, planner, buckets: list[int], steps: int, schedule=None) -> dict[str, str]:
    """schedule_<key>.json of each bucket (planner.plan / schedule, or `schedule(plan)`); returns {bucket: file}."""
    schedules = {}
    for N in buckets:
        pl = planner.plan(steps, N)
        name = f"schedule_{pl.key}.json"
        (out / name).write_text(json.dumps((schedule or planner.schedule)(pl)), encoding="utf-8")
        schedules[str(N)] = name
        print(f"{name}: {len(pl.ops)} ops, {len(pl.buffers)} buffers, {sum(pl.buffers.values()) / 2**30:.2f} GiB",
              flush=True)
    return schedules


def layout(planner, buckets: list[int], vae_R: int | None = None) -> str:
    """The layout hash of the buckets' streams (and the VAE configuration's at vae_R): the kernel set's."""
    import export_dit_kernels as xk
    sets = planner.bucket_streams(buckets)
    if vae_R:
        for kset, specs in planner.vae_streams(vae_R).items():
            sets.setdefault(kset, {}).update(specs)
    return xk.layout_hash(sets)


# ---------------------------------------------------------------------------- arguments, files

def parse_buckets(text: str, what: str = "image tokens") -> list[int]:
    """--buckets: token counts, positive multiples of 512, sorted."""
    buckets = sorted({int(b) for b in text.split(",")})
    if any(b <= 0 or b % 512 for b in buckets):
        raise SystemExit(f"a bucket is a positive multiple of 512 {what}")
    return buckets


def copy_legal(src: Path, out: Path, names) -> list[str]:
    """The licence files of src present among names (a name, or (source name, name in out)), copied; returns their
    names in out."""
    files = []
    for n in names:
        a, b = (n, n) if isinstance(n, str) else n
        if (src / a).is_file():
            shutil.copyfile(src / a, out / b)
            files.append(b)
    return files


def same_files(a: Path, b: Path, names) -> dict[str, bool]:
    """{name: byte-equal} of files in two directories (a file missing in a is not equal)."""
    return {n: (a / n).is_file() and (a / n).read_bytes() == (b / n).read_bytes() for n in names}


def file_hash(path: Path) -> str:
    """sha256 of a file, read in parts (weights files do not fit in memory twice)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def link_same(src: Path, out: Path, names, whole: int = 1 << 30) -> dict[str, str]:
    """--link-from: each file of out that is byte-equal (sha256) to the one of that name in src is replaced by a hard
    link to src's, so a base bundle and its turbo sibling hold the files they share (VAE, text encoder, tokenizer)
    once. Files over `whole` bytes (the weights, which a base does not share) are skipped: hashing them would read
    gigabytes twice from the shared disk. Returns {name: sha256} of the linked files."""
    linked = {}
    for n in names:
        a, b = src / n, out / n
        if not (a.is_file() and b.is_file()) or a.stat().st_size != b.stat().st_size or os.path.samefile(a, b):
            continue
        if a.stat().st_size > whole:
            continue
        h = file_hash(b)
        if h == file_hash(a):
            b.unlink()
            os.link(a, b)
            linked[n] = h
    return linked


# ---------------------------------------------------------------------------- guidance

def add_guidance_args(parser, what: str = "the checkpoint's") -> None:
    """The sampling defaults of a base (non-distilled) checkpoint for bundle.json's "scheduler": the engine's default
    step count and guidance, and the default negative prompt."""
    parser.add_argument("--default-steps", type=int, default=None,
                        help=f"bundle.json's default step count (default: --steps); {what} pipeline's default")
    parser.add_argument("--guidance", type=float, default=None,
                        help="the default guidance scale g of v = v_neg + g (v_pos - v_neg); 1 is none")
    parser.add_argument("--negative", default=None,
                        help="the default negative prompt (\"\" for the empty prompt through the template)")
    parser.add_argument("--link-from", default=None,
                        help="a bundle (the turbo sibling) whose byte-equal files become hard links")


def guidance_entries(a) -> dict:
    """bundle.json "scheduler" keys from add_guidance_args' arguments: "steps" (the default, which may differ from the
    step count the schedules were planned for: the engine sizes MOD / DT for any count), "guidance" and "negative"
    where given. Nothing when none is given, so a turbo export is unchanged."""
    keys = {"steps": a.default_steps, "guidance": a.guidance, "negative": a.negative}
    return {k: v for k, v in keys.items() if v is not None}

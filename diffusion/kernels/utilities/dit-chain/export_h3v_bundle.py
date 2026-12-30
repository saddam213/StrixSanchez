r"""export_h3v_bundle: MiniMax-H3's video DiT (multimodalart/MiniMax-H3-Pruned's diffusers transformer, a turbo LoRA
merged in) as a model directory -- the h3v_pipeline presets' schedules as files a native engine replays
(export_h3_bundle.py's layout, for this model). The transformer is read straight from Hugging Face by HTTP range
requests, a block at a time: its 40 GB of shards are never on the disk (one block's GEMM tensors, 0.77 GB, sit in a
temporary file while they are packed, the next block's while it is fetched; each is deleted once packed).

    python utilities\dit-chain\export_h3v_bundle.py --out <dir> --lora <minimax_h3_fl2v_turbo_4step_v0.1.safetensors>
        [--configs <MiniMaxAI/MiniMax-H3 folder with LICENSE>] [--buckets 3584,...] [--jobs 4]
        [--lora-alpha 8] [--lora-strength 1] [--shift-video 12] [--shift-audio 3] [--skip-weights] [--status]
        [--handoff <dir> [--handoff-max 3]]

--lora: the turbo LoRA (diffusers PEFT keys, lightx2v/Minimax-h3-Turbo); a missing file is downloaded first (the
default v0.1 4-step file at the pinned revision, its sha256 checked). Its alpha: per-layer ".alpha" tensors, else the
file's metadata "alpha", else --lora-alpha (8: ModelTC's inference script's, the v0.1 file has none); scale = alpha /
rank x strength. W += scale B A in float32 on every block's q, k, v, o, ff in and ff out, before the bfp16 packing.
LoRAs with an AdaLN part (8-step v1.2) are refused (their MOD term is not done here). The LoRA's token-refiner deltas
belong to the CPU text path's refiner (bundle.json "turbo" says so).

Work folder <out>\export_h3v: the shard headers, small.safetensors (every tensor MOD, PARAMS and the end weights read:
0.1 GB), progress.json (the weights packed so far; a rerun resumes, a weight cut short is cut off
transformer.bin.part) and stream\ (the block files). --status prints what is packed.

    bundle.json          family, kind "video", the layout hash, buckets (presets' rows) -> schedule files, the presets,
                         weights (name -> {offset, bytes} in transformer.bin), the MOD layout, the schedulers' numbers,
                         the turbo LoRA, the video and audio rules, the engine's inputs. The CPU text path's "text", the
                         decoders' "vae_video" / "vae_audio" entries and any other entry this script does not write are
                         kept
    config.json          model_type h3v, family, buckets, steps, the layout hash
    schedule_t<M>.json   a preset (h3v_pipeline.schedule): buffers, init, ones, inputs, outputs, ops
    transformer.bin      every transformer GEMM weight in dit_gemm's bfp16 packing (the LoRA merged), each 4 KiB
                         aligned
    weights.json         transformer.bin's table, written as soon as transformer.bin is complete (--skip-weights
                         reads it)
    params.bin           PARAMS: the q / k norm weights with the RoPE's static tables (the request elements zero: the
                         engine writes h3v_pipeline.rope_request there per request, schedule inputs "rope")
    mod_4.bin, dt_4.bin  MOD and DT of the fixed 4-step grids (video and audio shifts), from the checkpoint's time table,
                         folded AdaLN projections and biases
    LICENSE, NOTICE      the MiniMax H3 Community License and the NOTICE its section III.4 requires (with the
                         modification notice of III.2)

The preset schedules depend on nothing but the planner: export_flex_kernels.py --family MiniMax-H3-Video-NPU2 writes the
same files beside its ELFs. No decoder configuration: both decoders are the CPU's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import threading
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import klein_pipeline as kp  # noqa: E402  (bundle_io puts open_kernels on the path)
import h3v_pipeline as hv  # noqa: E402
from safetensors_np import SafeTensors  # noqa: E402

WORK = "export_h3v"
UA = {"User-Agent": "tensor-reader/1.0"}
CHUNK = 32 << 20
FETCH_JOBS = 8
# the transformer (pinned): multimodalart/MiniMax-H3-Pruned, AdaLN folded to rank 8
REPO, REVISION = "multimodalart/MiniMax-H3-Pruned", "1a0ef5e65b639e84af81d883817968532180e9c7"
INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"
# the licence (pinned): MiniMaxAI/MiniMax-H3's LICENSE
LICENSE_REPO, LICENSE_REVISION = "MiniMaxAI/MiniMax-H3", "12253298adb81e36757eabebb81d2ba1c0cc70cc"
NOTICE = ("MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright \u00a9 2026 MiniMax. All "
          "Rights Reserved.")
# the default turbo LoRA (pinned): lightx2v/Minimax-h3-Turbo's FL2VA 4-step v0.1
LORA_REPO, LORA_REVISION = "lightx2v/Minimax-h3-Turbo", "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e"
LORA_FILES = {"minimax_h3_fl2v_turbo_4step_v0.1.safetensors":
              (1383677888, "5ff4a12c8b4599fec716e1b15a45e504e0d1129111896bdcde5ac4a15e395b29"),
              "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors":
              (1383677808, "97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b")}
LORA_ALPHA_DEFAULT = 8                       # ModelTC/Minimax-H3-Turbo inference_minimax_h3.py DEFAULT_LORA_ALPHA
# the bundle.json entries this script writes (every other entry of an existing bundle.json is kept)
OWN = ("family", "kind", "layout", "buckets", "presets", "preset_rule", "steps", "token_px", "weights_file", "weights",
       "mod",
       "scheduler", "turbo", "video", "audio", "inputs", "ew", "fa", "gemm", "text_rows", "max_tokens", "latent",
       "checkpoint")
# the transformer's config as the planner has it (the repo's config.json is checked against it)
CONFIG = {"num_layers": hv.N_LAYERS, "num_attention_heads": hv.HEADS, "attention_head_dim": hv.HD,
          "hidden_size": hv.H, "ffn_dim": hv.MLP, "in_channels": 24, "audio_in_channels": hv.AUD_CH,
          "patch_size": [1, 2, 2], "text_dim": hv.TEXT_DIM, "rope_freq_dim": hv.ROPE_FREQS, "rope_theta": 10000.0,
          "norm_eps": hv.NORM_EPS, "qk_norm_eps": hv.NORM_EPS, "final_norm_eps": hv.NORM_EPS,
          "adaln_rank": hv.ADALN_RANK, "time_table_size": hv.TIME_TABLE + 1}


def expected_shapes() -> dict[str, tuple[str, list[int]]]:
    """Every tensor this export reads: (dtype, shape) as the planner was built for."""
    H, I, F = hv.H, hv.INNER, hv.MLP
    out = {"time_embedder.table": ("F32", [hv.TIME_TABLE + 1, hv.ADALN_RANK]),
           "norm_out.linear.weight": ("BF16", [2 * H, hv.ADALN_RANK]), "norm_out.folded_bias": ("F32", [2 * H]),
           "norm_out.norm.weight": ("BF16", [H]),
           "proj_in.weight": ("F32", [H, hv.VID_CH]), "proj_in.bias": ("F32", [H]),
           "audio_proj_in.weight": ("F32", [H, hv.AUD_CH]), "audio_proj_in.bias": ("F32", [H]),
           "proj_out.weight": ("F32", [hv.VID_CH, H]), "proj_out.bias": ("F32", [hv.VID_CH]),
           "audio_proj_out.weight": ("F32", [hv.AUD_CH, H]), "audio_proj_out.bias": ("F32", [hv.AUD_CH])}
    for j in range(hv.N_LAYERS):
        p = f"transformer_blocks.{j}."
        out |= {p + "adaln_proj.linear.weight": ("BF16", [hv.MODALITIES * 6 * H, hv.ADALN_RANK]),
                p + "adaln_proj.folded_bias": ("F32", [hv.MODALITIES * 6 * H]),
                p + "norm1.weight": ("BF16", [H]), p + "norm2.weight": ("BF16", [H]),
                p + "attn.norm_q.weight": ("BF16", [hv.HD]), p + "attn.norm_k.weight": ("BF16", [hv.HD]),
                p + "attn.to_q.weight": ("BF16", [I, H]), p + "attn.to_k.weight": ("BF16", [I, H]),
                p + "attn.to_v.weight": ("BF16", [I, H]), p + "attn.to_out.0.weight": ("BF16", [H, I]),
                p + "ff.net.0.proj.weight": ("BF16", [2 * F, H]), p + "ff.net.2.weight": ("BF16", [H, F])}
    return out


# ---------------------------------------------------------------------------- HTTP range reads

def http_get(url: str, a: int, b: int) -> bytes:
    """bytes [a, b) of url, with retries."""
    for i in range(10):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", **UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if len(data) == b - a:
                return data
            raise IOError(f"short read: {len(data)} of {b - a} bytes")
        except Exception as e:  # noqa: BLE001
            print(f"  {url.rsplit('/', 1)[-1]} [{a}, {b}): retry {i + 1}: {e}", flush=True)
            time.sleep(2 + 3 * i)
    raise SystemExit(f"failed: {url} [{a}, {b})")


def http_text(url: str) -> bytes:
    for i in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  {url}: retry {i + 1}: {e}", flush=True)
            time.sleep(2 + 3 * i)
    raise SystemExit(f"failed: {url}")


def hf_url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"


class Remote:
    """The pinned transformer's shards on Hugging Face: their headers (cached in the work folder) and tensors by
    range."""

    def __init__(self, work: Path):
        self.dir = work / "headers"
        self.dir.mkdir(parents=True, exist_ok=True)
        f = self.dir / "index.json"
        if not f.is_file():
            f.write_bytes(http_text(hf_url(REPO, REVISION, INDEX)))
        self.where = json.loads(f.read_text(encoding="utf-8"))["weight_map"]
        self.hdr = {}

    def header(self, shard: str) -> tuple[dict, int]:
        """(header, data start) of a shard."""
        if shard not in self.hdr:
            f = self.dir / (shard + ".json")
            if not f.is_file():
                url = hf_url(REPO, REVISION, "transformer/" + shard)
                n = struct.unpack("<Q", http_get(url, 0, 8))[0]
                f.write_bytes(json.dumps({"n": n, "header": json.loads(http_get(url, 8, 8 + n))}).encode("utf-8"))
            d = json.loads(f.read_text(encoding="utf-8"))
            d["header"].pop("__metadata__", None)
            self.hdr[shard] = (d["header"], 8 + d["n"])
        return self.hdr[shard]

    def meta(self, name: str) -> dict:
        return self.header(self.where[name])[0][name]

    def config(self) -> dict:
        return json.loads(http_text(hf_url(REPO, REVISION, "transformer/config.json")))

    def fetch(self, names: list[str], out: Path, jobs: int = FETCH_JOBS, what: str = "") -> int:
        """The tensors `names` into the safetensors file `out` (as stored), written once complete: pieces of at most
        CHUNK bytes fetched in parallel. Returns the bytes fetched."""
        want = []
        for name in names:
            shard = self.where[name]
            hdr, base = self.header(shard)
            m = hdr[name]
            a, b = m["data_offsets"]
            want.append((name, hf_url(REPO, REVISION, "transformer/" + shard), m["dtype"], m["shape"], base + a,
                         base + b))
        pieces = [(i, u, c, min(e, c + CHUNK)) for i, (_, u, _, _, s, e) in enumerate(want) for c in range(s, e, CHUNK)]
        t0 = time.time()
        header, off = {}, 0
        for name, _, dt, shape, s, e in want:
            header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + e - s]}
            off += e - s
        hb = json.dumps(header).encode("utf-8")
        hb += b" " * (-len(hb) % 8)
        tmp = out.with_name(out.name + ".part")
        starts = {i: s for i, (_, _, _, _, s, _) in enumerate(want)}
        at = {}
        o = 8 + len(hb)
        for i, (_, _, _, _, s, e) in enumerate(want):
            at[i] = o
            o += e - s
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            f.truncate(o)
            lock = threading.Lock()

            def one(pc):
                i, u, c, e = pc
                data = http_get(u, c, e)
                with lock:
                    f.seek(at[i] + c - starts[i])
                    f.write(data)
                return e - c
            with ThreadPoolExecutor(jobs) as ex:
                total = sum(ex.map(one, pieces))
        tmp.replace(out)
        dt = time.time() - t0
        if what:
            print(f"  fetched {what}: {total / 2**30:.2f} GiB in {dt:.0f} s ({total / 2**20 / max(dt, 1e-3):.1f} MiB/s)",
                  flush=True)
        return total


def fetch_file(path: Path, repo: str, revision: str, name: str, size: int, sha: str) -> None:
    """A whole file of a repo (pinned) by range requests, its size and sha256 checked."""
    url = hf_url(repo, revision, name)
    tmp = path.with_name(path.name + ".part")
    t0 = time.time()
    with open(tmp, "wb") as f:
        f.truncate(size)
        lock = threading.Lock()

        def one(c):
            data = http_get(url, c, min(size, c + CHUNK))
            with lock:
                f.seek(c)
                f.write(data)
        with ThreadPoolExecutor(FETCH_JOBS) as ex:
            list(ex.map(one, range(0, size, CHUNK)))
    if file_sha256(tmp) != sha:
        raise SystemExit(f"{tmp}: not the sha256 of {repo}/{name}")
    tmp.replace(path)
    print(f"downloaded {path} ({size / 2**30:.2f} GiB, {time.time() - t0:.0f} s)", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------- the turbo LoRA

def lora_keys(st: SafeTensors, module: str) -> tuple[str, str] | None:
    for a, b in ((".lora_A.default.weight", ".lora_B.default.weight"), (".lora_A.weight", ".lora_B.weight")):
        if module + a in st._where and module + b in st._where:
            return module + a, module + b
    return None


def lora_plan(path: Path, alpha_default: float, strength: float) -> dict:
    """{"scales": {module: scale}, ...} of a diffusers-key LoRA over the blocks' Linears: rank from the factors, alpha
    per layer (".alpha" tensors), else the file's metadata "alpha", else alpha_default."""
    st = SafeTensors(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n)).get("__metadata__") or {}
    names = st.names()
    if any(".adaln_proj." in k or k.startswith("norm_out.") for k in names):
        raise SystemExit(f"{path}: the LoRA has an AdaLN part (its MOD term is not exported here): not supported")
    scales, ranks, sources = {}, set(), set()
    for m in hv.lora_modules():
        keys = lora_keys(st, m)
        if keys is None:
            raise SystemExit(f"{path}: no LoRA factors for {m}")
        r = st._where[keys[0]][1]["shape"][0]
        ranks.add(r)
        if m + ".alpha" in st._where:
            alpha, src = float(st.get(m + ".alpha").reshape(-1)[0]), "per-layer alpha tensors"
        elif "alpha" in meta:
            alpha, src = float(meta["alpha"]), "the file's metadata"
        else:
            alpha, src = float(alpha_default), "--lora-alpha (the file has none)"
        sources.add(src)
        scales[m] = alpha / r * strength
    other = [k for k in names if k.startswith("transformer_blocks.") and not any(k.startswith(m + ".") for m in scales)]
    if other:
        raise SystemExit(f"{path}: LoRA tensors of modules this export does not merge: {other[:4]}")
    refiner = sorted({k.split(".lora_")[0] for k in names if k.startswith("token_refiner.")})
    vals = sorted(set(scales.values()))
    return {"file": path.name, "sha256": None, "ranks": sorted(ranks), "alpha_source": sorted(sources),
            "scale": vals[0] if len(vals) == 1 else vals, "strength": strength, "scales": scales,
            "metadata": {k: v for k, v in meta.items() if k in ("alpha", "key_format", "floating_dtype")},
            "refiner_modules": refiner}


class Source:
    """get(name) -> float32: the tensors of the given safetensors files, with a LoRA's update merged into the Linears
    it targets (W + scale B A in float32)."""

    def __init__(self, files, lora: Path | None = None, scales: dict | None = None):
        self.st = [SafeTensors(f) for f in files if f]
        self.lora = SafeTensors(lora) if lora else None
        self.scales = scales or {}

    def has(self, name: str) -> bool:
        return any(name in st._where for st in self.st)

    def raw(self, name: str) -> np.ndarray:
        for st in self.st:
            if name in st._where:
                return st.get(name)
        raise KeyError(name)

    def get(self, name: str) -> np.ndarray:
        w = self.raw(name)
        m = name[:-len(".weight")] if name.endswith(".weight") else None
        if self.lora is not None and m in self.scales:
            a, b = lora_keys(self.lora, m)
            w += hv.lora_delta(self.lora.get(a), self.lora.get(b), self.scales[m])
        return w


def _pack_one(job: tuple) -> np.ndarray:
    """One weight, built and packed (a pool worker)."""
    name, files, lora, scales_file = job
    scales = json.loads(Path(scales_file).read_text(encoding="utf-8"))["scales"] if scales_file else None
    src = Source(files, Path(lora) if lora else None, scales)
    K, N, build, _ = hv.dit_weight_specs()[name]
    b = build(src.get)
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


# ---------------------------------------------------------------------------- export

def check_remote(remote: Remote) -> None:
    """The shards' tensors this export reads and the transformer's config, against the planner's."""
    want = expected_shapes()
    bad = {}
    for name, (dt, shape) in want.items():
        if name not in remote.where:
            bad[name] = "missing"
            continue
        m = remote.meta(name)
        if m["dtype"] != dt or list(m["shape"]) != shape:
            bad[name] = (m["dtype"], m["shape"], dt, shape)
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {dict(list(bad.items())[:6])}")
    cfg = remote.config()
    diff = {k: (cfg.get(k), v) for k, v in CONFIG.items() if cfg.get(k) != v}
    if diff:
        raise SystemExit(f"transformer/config.json: not the transformer these schedules were built for: {diff}")


def small_file(remote: Remote, work: Path) -> Path:
    """small.safetensors: every tensor MOD, PARAMS and the end weights read (fetched once)."""
    f = work / "small.safetensors"
    if not f.is_file():
        remote.fetch(hv.small_tensor_names(), f, what="the small tensors")
    return f


HANDOFF_WAIT = 1800                          # s without room in --handoff before the hand-off is given up


def release(f: Path, handoff: list, most: int) -> None:
    """A packed block's file: deleted, or moved into handoff[0] for a consumer (a reference run) that deletes it after
    use -- at most `most` files there: this waits for room, and after HANDOFF_WAIT without any it gives the hand-off up
    for the rest of the run (handoff[0] = None) and deletes the files from then on."""
    if handoff[0] is None:
        f.unlink()
        return
    handoff[0].mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while len(list(handoff[0].glob("b*.safetensors"))) >= most:
        if time.time() - t0 > HANDOFF_WAIT:
            print(f"  handoff: {handoff[0]} stayed full for {HANDOFF_WAIT} s: given up, {f.name} deleted", flush=True)
            handoff[0] = None
            f.unlink()
            return
        time.sleep(5)
    f.replace(handoff[0] / f.name)


def pack_weights(remote: Remote, work: Path, out: Path, small: Path, lora: Path | None, plan_: dict,
                 jobs: int, handoff: Path | None = None, handoff_max: int = 3) -> dict:
    """Pack every weight not yet in progress.json, block by block (block j + 1 fetched while block j is packed);
    returns the weights' table."""
    scales_file = work / "lora.json"
    BIO.write_json(scales_file, {"scales": plan_["scales"]} if lora else {"scales": {}})
    tag = {"lora": plan_.get("sha256"), "scale": plan_.get("scale"), "repo": REPO, "revision": REVISION}
    prog = BIO.Progress(out, work, tag)
    specs = hv.dit_weight_specs()
    stream = work / "stream"
    stream.mkdir(exist_ok=True)
    t0 = time.time()

    def block_file(j: int) -> Path:
        f = stream / f"b{j}.safetensors"
        if not f.is_file():
            remote.fetch(hv.block_tensor_names(j), f, what=f"block {j}")
        return f

    todo_blocks = [j for j in range(hv.N_LAYERS) if any(f"w:{n}" not in prog.weights for n in hv.block_weights(j))]
    handoff = [handoff]
    with ProcessPoolExecutor(jobs) as packers, ThreadPoolExecutor(1) as fetcher:
        glob = [n for n in hv.GLOBAL_WEIGHTS if f"w:{n}" not in prog.weights]
        nxt = fetcher.submit(block_file, todo_blocks[0]) if todo_blocks else None
        for name, packed in zip(glob, packers.map(_pack_one, [(n, [str(small)], None, None) for n in glob])):
            prog.add(name, packed)
        for i, j in enumerate(todo_blocks):
            f = nxt.result()
            nxt = fetcher.submit(block_file, todo_blocks[i + 1]) if i + 1 < len(todo_blocks) else None
            names = [n for n in hv.block_weights(j) if f"w:{n}" not in prog.weights]
            jobs_ = [(n, [str(f), str(small)], str(lora) if lora else None, str(scales_file) if lora else None)
                     for n in names]
            for name, packed in zip(names, packers.map(_pack_one, jobs_)):
                K, N = specs[name][:2]
                assert packed.size == K * N * 9 // 8, (name, packed.size)
                prog.add(name, packed)
            release(f, handoff, handoff_max)
            print(f"  block {j:2d} packed: {prog.part.stat().st_size / 2**30:.2f} GiB, {time.time() - t0:.0f} s",
                  flush=True)
    return prog.weights


def preset_entries(buckets: list[int], layout: str) -> dict:
    """bundle.json's entries that name the kernel set's buckets (a new set of buckets rewrites only these)."""
    ps = [hv.preset(b) for b in buckets]
    return {
        "layout": layout,
        "buckets": {str(p.rows): f"schedule_{p.key}.json" for p in ps},
        # a preset: an audio segment and video rows N_b; the engine snaps frames up to 17 n + 5 and takes the preset of
        # the fewest rows whose segment holds the 2 A audio rows and whose video rows the F (h / 32) (w / 32) tokens
        "presets": {str(p.rows): p.describe() for p in ps},
        "preset_rule": "frames' = 17 n + 5 >= frames, A = round(frames' 40 / 24); the preset of the fewest rows with "
                       "audio_segment >= 2 A and video_rows >= F (height / 32) (width / 32), F = 5 n + 2; none: refuse",
        "max_video_tokens": max(p.video_rows for p in ps),
        "max_frames": max(p.max_frames for p in ps),
    }


def bundle_entries(buckets: list[int], weights: dict, layout: str, plan_: dict, sig_v, sig_a, args) -> dict:
    """bundle.json's entries this script owns."""
    pe = preset_entries(buckets, layout)
    return {
        "family": hv.FAMILY, "kind": "video", "layout": layout,
        "buckets": pe["buckets"], "presets": pe["presets"], "preset_rule": pe["preset_rule"],
        "steps": hv.STEPS, "token_px": hv.PATCH_PX,      # pixels per token side
        "weights_file": "transformer.bin", "weights": weights,
        "mod": {"element": hv.EL, "hidden": hv.H, "layers": hv.N_LAYERS, "tags": ["video", "text", "audio"],
                "runs": list(hv.MOD_RUNS), "run_offsets": hv.RUN_OFF, "n_run_bytes": hv.N_RUN, "g_run_bytes": hv.G_RUN,
                "tag_bytes": hv.MOD_SLOT, "block_bytes": hv.BLOCK_SLOT, "final_offset": hv.FIN_OFF,
                "finals": ["video (t_v)", "audio (t_a)"], "final_bytes": hv.N_SLOT, "step_bytes": hv.MOD_STEP,
                "dt_slot_bytes": hv.DT_SLOT, "dt_step_bytes": hv.DT_STEP, "dt_slots": ["video", "audio"],
                "chunks": list(hv.MOD_CHUNKS),
                "formulas": {
                    "t": "the scheduler's timestep float32(1 - sigma): video and text rows t_v, audio rows t_a",
                    "c": "time_embedder.table [1025, 8] (float32) lerped at clamp(t, 0, 1) * 1024 (torch.lerp)",
                    "mod": "bf16(float32(bf16(bf16(c) adaln_proj.linear.weight^T)) + adaln_proj.folded_bias) as "
                           "[3 tags, 6 chunks, 5376]: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp; "
                           "video rows tag 0, text 1, audio 2",
                    "n1": "bf16(norm1.weight * (1 + scale_msa)) folded in fp32 (make_test.h3_norm_params), shift_msa",
                    "g1": "gate_msa (make_test.h3_gate_params)",
                    "n2": "bf16(norm2.weight * (1 + scale_mlp)), shift_mlp", "g2": "gate_mlp",
                    "final": "bf16(norm_out.norm.weight * (1 + scale)), shift: bf16(float32(bf16(bf16(c) "
                             "norm_out.linear.weight^T)) + norm_out.folded_bias) = [shift | scale], at t_v and at t_a"}},
        "scheduler": {"steps": hv.STEPS, "shift_video": args.shift_video, "shift_audio": args.shift_audio,
                      "sigmas": sig_v.tolist(), "sigmas_audio": sig_a.tolist(),
                      "timesteps": hv.model_time(sig_v).tolist(), "timesteps_audio": hv.model_time(sig_a).tolist(),
                      "dt": hv.step_dt(sig_v).tolist(), "dt_audio": hv.step_dt(sig_a).tolist(),
                      "sigmas_rule": "MiniMaxH3Scheduler.set_timesteps(steps + 1): base = linspace(1, 0, steps + 1), "
                                     "sigma = s base / (1 + (s - 1) base) in float32, s the shift (video, audio)",
                      "dt_rule": "sigma - sigma_next (float32): x + dt v, v the data-ward velocity",
                      "cfg": "none (guidance-distilled)"},
        "turbo": {k: v for k, v in plan_.items() if k != "scales"} | {
            "repo": LORA_REPO, "revision": LORA_REVISION,
            "merged": "W += scale B A in float32 on every block's attn.to_q / to_k / to_v / to_out.0, ff.net.0.proj, "
                      "ff.net.2, before the bfp16 packing",
            "refiner": "the LoRA also updates token_refiner.refiner_blocks.0-1 (to_q, to_k, to_v, to_out.0, "
                       "ff.net.0.proj, ff.net.2): the CPU text path's refiner (the \"text\" entry) must merge the same "
                       "factors at the same scale",
            "why": "lightx2v's 4-step v0.1: trained at 544p with mixed aspect ratios (the closest to these small "
                   "canvases), a DMD checkpoint of text-to-video+audio at 4 NFE, its shifts 12 / 3; alpha 8 / rank 128 "
                   "as ModelTC's diffusers inference script runs it (the file has no alpha; Kijai's ComfyUI conversion "
                   "bakes 0.125 instead)"},
        "video": {"frame_step": hv.FRAME_STEP, "first_frames": hv.FIRST_FRAMES, "latent_step": hv.LATENT_STEP,
                  "latent_first": hv.LATENT_FIRST, "frame_rate": hv.FPS,
                  "frames": "17 n + 5", "latent_frames": "5 n + 2", "size_step": hv.SIZE_STEP,
                  "token_px": hv.PATCH_PX, "aspect": [0.25, 4.0], "tokens": "latent_frames (height / 32) (width / 32)",
                  "grid_w": "width / 32", "grid_h": "height / 32", "order": "(f, r, c) row-major",
                  "max_video_tokens": pe["max_video_tokens"], "max_frames": pe["max_frames"],
                  "rope": "h3v_pipeline.rope_request(L, frames, height, width, preset): the schedules' inputs \"rope\""},
        "audio": {"latents_per_second": hv.AUDIO_RATE, "channels": hv.AUDIO_CHANNELS, "sample_rate": hv.SAMPLE_RATE,
                  "latents": "A = round(frames / 24 * 40) a channel", "rows": "2 A, channel-major",
                  "values": hv.AUD_CH, "decoder": "the CPU's (vae_audio): latents x std + mean, then per channel"},
        "inputs": {
            "context": {"buffer": "TXT0", "rows": hv.L_TXT, "dim": hv.H, "row_elems": hv.X_LD,
                        "when": "once per prompt: the CPU text path's output (the video checkpoint's context_embedder, "
                                "refiner and final norm), the prompt's L rows, zeros after"},
            "latents": {"buffer": "LAT", "row_elems": hv.LAT_LD,
                        "when": "at a request's start: N(0, 1) noise (float32 -> bf16) into the video rows' 96 values "
                                "and the audio rows' 32 values (the schedule's inputs \"latent_rows\"), every other "
                                "word as made (zeros, 1.0 in the ones columns); after the last step the same rows are "
                                "the latents"},
            "rope": {"buffer": "PARAMS", "when": "before a request's first step: rope_request(L, frames, height, width, "
                                                 "preset) at each of the schedule's 50 offsets"},
            "heads": {"gl": "L, the prompt's tokens", "vl": "1024 + seg + N (seg: the preset's audio segment)",
                      "gh": "1024 + seg - 2 A: the first audio row"}},
        "ew": hv.EW_ENV, "fa": {"DF_GAP": 1, "head_dim": hv.FA_HD}, "gemm": {},
        "text_rows": hv.L_TXT, "max_tokens": hv.L_TXT,   # the prompt's tokens at most (the shim cuts it there)
        "latent": {"video": {"channels": 24, "values": hv.VID_CH, "row": hv.LAT_LD, "ones_column": hv.VID_ONE,
                             "order": "token (f, r, c) row-major, value 4 ch + 2 dy + dx = channel ch of latent pixel "
                                      "(2 r + dy, 2 c + dx) (the pipeline's patchify)"},
                   "audio": {"channels": hv.AUD_CH, "values": hv.AUD_CH, "row": hv.LAT_LD, "ones_column": hv.AUD_ONE,
                             "order": "channel-major rows (left 0..A-1, right 0..A-1), value = latent channel"},
                   "decoders": "the CPU's (vae_video, vae_audio): the schedules' \"outputs\" give the rows"},
        "checkpoint": {"transformer": f"{REPO}@{REVISION} transformer/ (diffusers, AdaLN folded to rank 8), read by "
                                      "HTTP range requests", "license": f"{LICENSE_REPO}@{LICENSE_REVISION} LICENSE"},
    }


def build(out: Path, buckets: list[int], lora: Path | None, configs: Path | None, args) -> list[str]:
    """Pack what is missing and write the model directory. Returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    work = out / WORK
    work.mkdir(exist_ok=True)
    remote = Remote(work)
    check_remote(remote)
    sig_v, sig_a = hv.grids(args.shift_video, args.shift_audio)
    specs = hv.dit_weight_specs()
    total = sum(K * N * 9 // 8 for K, N, _, _ in specs.values())
    plan_ = {"file": None, "scale": 0.0, "scales": {}}
    if lora is not None:
        name = lora.name
        if not lora.is_file():
            if name not in LORA_FILES:
                raise SystemExit(f"{lora} is missing (and not a file this script knows how to download)")
            fetch_file(lora, LORA_REPO, LORA_REVISION, name, *LORA_FILES[name])
        sha = file_sha256(lora)
        if name in LORA_FILES and LORA_FILES[name][1] != sha:
            raise SystemExit(f"{lora}: its sha256 is not lightx2v's {name}")
        plan_ = lora_plan(lora, args.lora_alpha, args.lora_strength) | {"sha256": sha}
        print(f"turbo LoRA {name}: rank {plan_['ranks']}, scale {plan_['scale']} (alpha from "
              f"{plan_['alpha_source']}), {len(plan_['refiner_modules'])} refiner modules left to the text path",
              flush=True)
    else:
        print("no --lora: the base transformer (49 NFE at its own grid, not this 4-step one)", flush=True)
    print(f"{REPO}@{REVISION[:12]}: the transformer's GEMM weights pack to {total / 2**30:.2f} GiB in {len(specs)} "
          f"weights", flush=True)
    if args.status:
        prog = BIO.Progress(out, work, {"lora": plan_.get("sha256"), "scale": plan_.get("scale"), "repo": REPO,
                                    "revision": REVISION})
        blocks = sum(all(f"w:{n}" in prog.weights for n in hv.block_weights(j)) for j in range(hv.N_LAYERS))
        print(f"packed {len(prog.weights)} of {len(specs)} weights ({blocks} of {hv.N_LAYERS} blocks); small tensors "
              f"{'kept' if (work / 'small.safetensors').is_file() else 'not fetched yet'}", flush=True)
        return []
    small = small_file(remote, work)
    sizes = BIO.packed_sizes(specs)
    if args.skip_weights:
        weights = BIO.read_json(out / "weights.json")
        BIO.check_weights(out, weights, sizes)
    else:
        weights = pack_weights(remote, work, out, small, lora, plan_, args.jobs,
                               Path(args.handoff).resolve() if args.handoff else None, args.handoff_max)
        if {k: v["bytes"] for k, v in weights.items()} != {f"w:{n}": nb for n, nb in sizes}:
            raise SystemExit("not every weight is packed")
        part = out / "transformer.bin.part"
        if part.is_file():
            part.replace(out / "transformer.bin")
        BIO.write_json(out / "weights.json", weights)
        shutil.rmtree(work / "stream", ignore_errors=True)
    files = ["transformer.bin", "weights.json"]
    print(f"transformer.bin: {len(weights)} weights, {(out / 'transformer.bin').stat().st_size / 2**30:.2f} GiB",
          flush=True)

    # PARAMS, MOD and DT from the small tensors: everything the fixed grids need
    t0 = time.time()
    src = Source([small])
    hv.fill_params(src.raw).tofile(out / "params.bin")
    hv.h3v_mod_params(src.raw, sig_v, sig_a).tofile(out / f"mod_{hv.STEPS}.bin")
    hv.dt_params(sig_v, sig_a).tofile(out / f"dt_{hv.STEPS}.bin")
    print(f"params.bin, mod_{hv.STEPS}.bin, dt_{hv.STEPS}.bin ({time.time() - t0:.0f} s)", flush=True)
    files += ["params.bin", f"mod_{hv.STEPS}.bin", f"dt_{hv.STEPS}.bin"]

    # the licence and its NOTICE (with the modification notice)
    lic = configs / "LICENSE" if configs is not None else None
    if lic is not None and lic.is_file():
        shutil.copyfile(lic, out / "LICENSE")
    else:
        (out / "LICENSE").write_bytes(http_text(hf_url(LICENSE_REPO, LICENSE_REVISION, "LICENSE")))
    (out / "NOTICE").write_text(
        NOTICE + "\n\nThe transformer.bin, params.bin and mod / dt files of this folder are modified files: they are "
        f"the transformer of {REPO} (a Model Derivative of {LICENSE_REPO}), with the turbo LoRA "
        f"{plan_.get('file') or '(none)'} of {LORA_REPO} merged into it, repacked for an NPU.\n", encoding="utf-8")
    files += ["LICENSE", "NOTICE"]

    files += BIO.write_schedules(out, hv, buckets, hv.STEPS, lambda pl: hv.schedule(pl, sig_v, sig_a)).values()

    layout = BIO.layout(hv, buckets)
    # the others' entries are read just before writing (they write into the same bundle.json)
    kept = BIO.update_bundle(out, bundle_entries(buckets, weights, layout, plan_, sig_v, sig_a, args), OWN)
    if kept:
        print(f"bundle.json: kept {kept}", flush=True)
    for k in ("text", "vae_video", "vae_audio"):
        if k not in kept:
            print(f"no {k} entry yet: its exporter writes it into the same folder", flush=True)
    BIO.write_config(out, {"model_type": "h3v", "family": hv.FAMILY, "buckets": buckets, "steps": hv.STEPS,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", default=None, help="the turbo LoRA's file (downloaded first when missing and known)")
    ap.add_argument("--lora-alpha", type=float, default=LORA_ALPHA_DEFAULT,
                    help="alpha when the LoRA carries none (default 8)")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--shift-video", type=float, default=hv.SHIFT_VIDEO)
    ap.add_argument("--shift-audio", type=float, default=hv.SHIFT_AUDIO)
    ap.add_argument("--configs", default=None, help="a folder with MiniMaxAI/MiniMax-H3's LICENSE (else it is fetched)")
    ap.add_argument("--buckets", default=",".join(map(str, hv.DEFAULT_BUCKETS)),
                    help=f"presets by their rows (h3v_pipeline.PRESETS: {sorted(hv.PRESETS)})")
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin and weights.json; rewrite the rest")
    ap.add_argument("--status", action="store_true", help="what is packed so far")
    ap.add_argument("--handoff", default=None,
                    help="move each packed block's file here for a reference run (which deletes it) instead of "
                         "deleting it")
    ap.add_argument("--handoff-max", type=int, default=3, help="block files in --handoff at most")
    a = ap.parse_args()
    buckets = sorted({int(b) for b in a.buckets.split(",")})
    for b in buckets:
        hv.preset(b)
    build(Path(a.out).resolve(), buckets, Path(a.lora).resolve() if a.lora else None,
          Path(a.configs).resolve() if a.configs else None, a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

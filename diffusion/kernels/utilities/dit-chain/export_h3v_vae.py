r"""export_h3v_vae: MiniMax-H3's video VAE decoder for the engine's CPU decoder (diffusion/video/h3v_vae.hpp).

    python utilities\dit-chain\export_h3v_vae.py --bundle <dir>                     (the Hub's MiniMaxAI/MiniMax-H3 vae/)
    python utilities\dit-chain\export_h3v_vae.py --bundle <dir> --vae <local vae dir>

The VAE is diffusers' AutoencoderKLMiniMaxH3 (vae/config.json and its float32 safetensors shards, 10.4 GB). Only what
a decode runs is exported: post_quant_conv and the ViT decoder (MiniMaxH3VideoViTDecoder3d: a tile-clip's latents one
token each, 4 register tokens and a zero token after them, 36 pre-norm blocks of width 2048, LayerNorm, then proj_out
to the 4 frames x 16 x 16 RGB pixels of each latent). By default the decoder's tensors are read from the Hugging Face
Hub with HTTP range requests, a block at a time (9.69 GB of the shards; the encoder's 0.72 GB are not read), so the
checkpoint never sits on the disk; --vae reads a local copy of vae/ instead. The affine steps around the Linears are
folded, in float64, into them, so the decoder takes the DiT's normalized latents and gives the pipeline's RGB in
[0, 1] (before its clamp):

  proj_in   W_in W_pq diag(latents_std), bias W_in (W_pq latents_mean + b_pq) + b_in: the pipeline's z std + mean
            (decoders.py, MiniMaxH3VideoDecodeStep), post_quant_conv (a 1 x 1 x 1 conv) and proj_in
  qkv       [to_q; to_k; to_v] diag(norm1.weight): the block's RMSNorm weight, its three projections as one Linear
  out       diag(scale1) to_out.0, bias scale1 b: the LayerScale
  ff_in     ff.net.0.proj diag(norm2.weight): outputs [value 8192 | gate 8192], the block takes value silu(gate)
  ff_out    diag(scale2) ff.net.2, bias scale2 b
  proj_out  diag(pixel_std) W_out diag(norm_out.weight), bias pixel_std (W_out norm_out.bias + b_out) + pixel_mean:
            norm_out's affine and the pipeline's ImageNet de-normalization (output o is RGB channel o // 1024 of
            frame o // 256 % 4 and pixel (o // 16 % 16, o % 16) of the latent's 4 x 16 x 16)

The tiles' and the clips' blends are convex combinations per pixel, so the de-normalization moves before them
unchanged.

    vae_decoder.bin  every tensor 64-byte aligned, in the order the decoder runs: the block Linears' weights bf16
                     (rounded to nearest even from the folded float32) and packed for cpu_text.hpp's GEMM, proj_out's
                     as two such bf16 parts (hi + lo = the float32 weight to 2^-16), the rest float32 (4.86 GB)
    bundle.json      gets (or replaces) its "vae_video" entry: the file, each tensor's offset, shape, type and
                     layout, the decoder's sizes, the pipeline's tiling and the clips' geometry; the file is created if
                     missing, its other keys are kept (it is read and written back right after vae_decoder.bin, so
                     that entries others add meanwhile stay; --entry-only writes only the entry, for a vae_decoder.bin
                     already there)

Layouts ("shape" is PyTorch's [out, in] for a Linear):
  "panel64"  bf16: a Linear's weight in groups of 64 outputs, each [in / 2][64][2] (export_moss_text.pack)
  "plain"    float32 as PyTorch holds it (proj_in.weight [2048, 24], register_tokens [4, 2048], the biases)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import export_moss_text as XM  # noqa: E402  (pack, bf16_bits: the GEMM layout)
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = 64
PIXEL_MEAN = (0.485, 0.456, 0.406)       # MiniMaxH3ModularPipeline.pixel_mean / pixel_std (ImageNet)
PIXEL_STD = (0.229, 0.224, 0.225)
TILE, MIN_OVERLAP = 256, 64              # AutoencoderKLMiniMaxH3.tile_sample_min_* (pixels); tiling is on
DIT_PATCH = 2                            # the transformer's patch_size (1, 2, 2): a token is 2 x 2 latents
REPO, SUBFOLDER = "MiniMaxAI/MiniMax-H3", "vae"
INDEX = "diffusion_pytorch_model.safetensors.index.json"
SINGLE = "diffusion_pytorch_model.safetensors"
PIECE = 16 << 20                         # bytes a range request reads at most
_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


class Hub:
    """A diffusers checkpoint folder on the Hugging Face Hub (config.json, safetensors shards) read with HTTP range
    requests: each shard's header once, then the tensors asked for, in pieces of PIECE bytes on `jobs` threads."""

    def __init__(self, repo: str, subfolder: str, revision: str = "main", jobs: int = 8):
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/{subfolder}/"
        self.describe = f"{repo} {subfolder}/ ({revision}), range requests"
        self.jobs = jobs
        self.config = json.loads(self._get(self.base + "config.json"))
        try:
            files = sorted(set(json.loads(self._get(self.base + INDEX))["weight_map"].values()))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            files = [SINGLE]
        self._where = {}
        for f in files:
            n = struct.unpack("<Q", self._range(f, 0, 8))[0]
            header = json.loads(self._range(f, 8, 8 + n))
            for name, meta in header.items():
                if name != "__metadata__":
                    self._where[name] = (f, meta, 8 + n)

    @staticmethod
    def _get(url: str, headers: dict | None = None, size: int | None = None) -> bytes:
        """The body of url, with retries; with size, exactly that many bytes."""
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "export-h3v-vae/1.0", **(headers or {})})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if size is not None and len(data) != size:
                    raise IOError(f"read {len(data)} of {size} bytes")
                return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404) or attempt == 7:
                    raise
                print(f"  retry {attempt + 1}: {e}", flush=True)
            except Exception as e:  # noqa: BLE001
                if attempt == 7:
                    raise
                print(f"  retry {attempt + 1}: {e}", flush=True)
            time.sleep(2 + 3 * attempt)
        raise AssertionError("unreachable")

    def _range(self, file: str, a: int, b: int) -> bytes:
        """bytes [a, b) of a file of the folder."""
        return self._get(self.base + file, {"Range": f"bytes={a}-{b - 1}"}, b - a)

    def names(self) -> list[str]:
        return list(self._where)

    def fetch(self, names: list[str]) -> dict[str, np.ndarray]:
        """The tensors, float32: each file's byte ranges joined where they touch, read in pieces in parallel."""
        spans = {}
        for name in names:
            f, meta, base = self._where[name]
            a, b = meta["data_offsets"]
            spans.setdefault(f, []).append((base + a, base + b, name))
        runs = []                                   # (file, start, end, [(name, start, end)])
        for f, s in spans.items():
            s.sort()
            for a, b, name in s:
                if runs and runs[-1][0] == f and runs[-1][2] == a:
                    runs[-1][2] = b
                    runs[-1][3].append((name, a, b))
                else:
                    runs.append([f, a, b, [(name, a, b)]])
        pieces = [(k, c, min(r[2], c + PIECE)) for k, r in enumerate(runs) for c in range(r[1], r[2], PIECE)]
        with ThreadPoolExecutor(self.jobs) as ex:
            data = list(ex.map(lambda p: self._range(runs[p[0]][0], p[1], p[2]), pieces))
        out = {}
        for k, r in enumerate(runs):
            buf = b"".join(d for p, d in zip(pieces, data) if p[0] == k)
            for name, a, b in r[3]:
                meta = self._where[name][1]
                dt = _DT[meta["dtype"]]
                raw = np.frombuffer(buf, dtype=dt, count=(b - a) // np.dtype(dt).itemsize, offset=a - r[1])
                if meta["dtype"] == "BF16":
                    raw = (raw.astype(np.uint32) << 16).view(np.float32)
                out[name] = raw.astype(np.float32).reshape(meta["shape"])
        return out


class Local:
    """The same for a local copy of the folder (config.json and its safetensors)."""

    def __init__(self, directory: Path):
        self.describe = str(directory)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self._st = SafeTensors(directory)

    def names(self) -> list[str]:
        return self._st.names()

    def fetch(self, names: list[str]) -> dict[str, np.ndarray]:
        return {name: self._st.get(name) for name in names}


def config(c: dict, layers: int | None) -> dict:
    """The decoder's sizes from the VAE's config.json, checked against what the C++ decoder runs."""
    if c.get("_class_name") != "AutoencoderKLMiniMaxH3":
        raise SystemExit("config.json: not an AutoencoderKLMiniMaxH3")
    heads, hd = c["decoder_num_attention_heads"], c["decoder_attention_head_dim"]
    rope = int(hd * c["decoder_rope_dim_ratio"])
    scale = math.prod(c["spatial_downsample_factors"])
    temporal = math.prod(c["temporal_downsample_factors"])
    if rope % 6 or rope > hd or c["out_channels"] != 3 or len(c["latents_mean"]) != c["latent_channels"]:
        raise SystemExit(f"config.json: rotary dims {rope} of {hd}, {c['out_channels']} outputs: not what the decoder runs")
    if c["token_drop"] <= 0 or c["clip_length"] <= 0:
        raise SystemExit("config.json: no temporal overlap (token_drop 0): not what the decoder runs")
    n = c["decoder_num_layers"]
    if layers is not None and not 0 < layers <= n:
        raise SystemExit(f"--layers {layers}: the decoder has {n}")
    return {"latent_channels": c["latent_channels"], "out_channels": c["out_channels"], "scale": scale,
            "temporal_scale": temporal, "layers": layers or n, "all_layers": n, "heads": heads, "head_dim": hd,
            "dim": heads * hd, "ffn": heads * hd * c["decoder_ffn_mult"], "registers": c["decoder_num_register_tokens"],
            "rope_dims": rope, "rope_theta": float(c["decoder_rope_theta"]), "eps": float(c["decoder_norm_eps"]),
            "clip_length": c["clip_length"], "token_drop": c["token_drop"], "latents_mean": c["latents_mean"],
            "latents_std": c["latents_std"]}


ENDS = ["post_quant_conv.weight", "post_quant_conv.bias", "decoder.proj_in.weight", "decoder.proj_in.bias",
        "decoder.register_tokens", "decoder.norm_out.weight", "decoder.norm_out.bias", "decoder.proj_out.weight",
        "decoder.proj_out.bias"]
BLOCK = ["norm1.weight", "norm2.weight", "scale1", "scale2"] + [
    f"attn.to_{x}.{p}" for x in ("q", "k", "v", "out.0") for p in ("weight", "bias")] + [
    f"ff.net.{i}.{p}" for i in ("0.proj", "2") for p in ("weight", "bias")]


def block_names(i: int) -> list[str]:
    return [f"decoder.transformer_blocks.{i}.{k}" for k in BLOCK]


def folded_ends(t: dict, c: dict) -> tuple[list, list]:
    """proj_in and register_tokens (first), proj_out (last), folded (see the docstring), float64: (name, array,
    kind) with kind "gemm2" (proj_out's weight, stored as hi + lo) or "f32"."""
    d, C = c["dim"], c["latent_channels"]
    g = {k: v.astype(np.float64) for k, v in t.items()}
    w_pq, b_pq = g["post_quant_conv.weight"].reshape(C, C), g["post_quant_conv.bias"]
    w_in, b_in = g["decoder.proj_in.weight"], g["decoder.proj_in.bias"]
    mean, std = np.array(c["latents_mean"], np.float64), np.array(c["latents_std"], np.float64)
    first = [("proj_in.weight", (w_in @ w_pq) * std[None, :], "f32"),
             ("proj_in.bias", w_in @ (w_pq @ mean + b_pq) + b_in, "f32"),
             ("register_tokens", g["decoder.register_tokens"].reshape(c["registers"], d), "f32")]
    gamma, beta = g["decoder.norm_out.weight"], g["decoder.norm_out.bias"]
    w_out, b_out = g["decoder.proj_out.weight"], g["decoder.proj_out.bias"]
    per = w_out.shape[0] // c["out_channels"]
    ch_std, ch_mean = np.repeat(np.array(PIXEL_STD), per), np.repeat(np.array(PIXEL_MEAN), per)
    last = [("proj_out.weight", ch_std[:, None] * w_out * gamma[None, :], "gemm2"),
            ("proj_out.bias", ch_std * (w_out @ beta + b_out) + ch_mean, "f32")]
    return first, last


def folded_block(t: dict, i: int) -> list:
    """Block i's Linears, folded (see the docstring), float64: (name, array, kind), kind "gemm" or "f32"."""
    p, q = f"decoder.transformer_blocks.{i}.", f"blocks.{i}."

    def get(name: str) -> np.ndarray:
        return t[p + name].astype(np.float64)

    n1, n2, s1, s2 = get("norm1.weight"), get("norm2.weight"), get("scale1"), get("scale2")
    return [(q + "qkv.weight", np.concatenate([get(f"attn.to_{x}.weight") for x in "qkv"]) * n1[None, :], "gemm"),
            (q + "qkv.bias", np.concatenate([get(f"attn.to_{x}.bias") for x in "qkv"]), "f32"),
            (q + "out.weight", get("attn.to_out.0.weight") * s1[:, None], "gemm"),
            (q + "out.bias", get("attn.to_out.0.bias") * s1, "f32"),
            (q + "ff_in.weight", get("ff.net.0.proj.weight") * n2[None, :], "gemm"),
            (q + "ff_in.bias", get("ff.net.0.proj.bias"), "f32"),
            (q + "ff_out.weight", get("ff.net.2.weight") * s2[:, None], "gemm"),
            (q + "ff_out.bias", get("ff.net.2.bias") * s2, "f32")]


def stored(name: str, a: np.ndarray, kind: str) -> list[tuple[str, np.ndarray, list[int], str, str]]:
    """A folded tensor as written: (name, array, PyTorch shape, dtype, layout); proj_out's weight as two bf16 parts."""
    if kind == "f32":
        return [(name, np.ascontiguousarray(a, np.float32), list(a.shape), "f32", "plain")]
    w32 = a.astype(np.float32)
    hi = XM.bf16_bits(w32)
    parts = [(name, XM.pack(hi), list(a.shape), "bf16", "panel64")]
    if kind == "gemm2":
        lo = XM.bf16_bits(w32 - (hi.astype(np.uint32) << 16).view(np.float32))
        parts.append((name[:-len("weight")] + "weight_lo", XM.pack(lo), list(a.shape), "bf16", "panel64"))
    return parts


def layout(c: dict) -> list[tuple[str, list[int], str, str]]:
    """vae_decoder.bin's tensors in the order they are written (the decoder's): (name, PyTorch shape, dtype, layout)."""
    d, f, C = c["dim"], c["ffn"], c["latent_channels"]
    n = c["out_channels"] * c["temporal_scale"] * c["scale"] ** 2
    plain = lambda name, shape: (name, shape, "f32", "plain")           # noqa: E731
    panel = lambda name, shape: (name, shape, "bf16", "panel64")        # noqa: E731
    ts = [plain("proj_in.weight", [d, C]), plain("proj_in.bias", [d]), plain("register_tokens", [c["registers"], d])]
    for i in range(c["layers"]):
        q = f"blocks.{i}."
        ts += [panel(q + "qkv.weight", [3 * d, d]), plain(q + "qkv.bias", [3 * d]), panel(q + "out.weight", [d, d]),
               plain(q + "out.bias", [d]), panel(q + "ff_in.weight", [2 * f, d]), plain(q + "ff_in.bias", [2 * f]),
               panel(q + "ff_out.weight", [d, f]), plain(q + "ff_out.bias", [d])]
    return ts + [panel("proj_out.weight", [n, d]), panel("proj_out.weight_lo", [n, d]), plain("proj_out.bias", [n])]


def index_of(c: dict) -> tuple[dict, int]:
    """Each tensor's place in vae_decoder.bin (64-byte aligned, in layout's order) and the file's size."""
    index, off = {}, 0
    for name, shape, dtype, lay in layout(c):
        off += -off % ALIGN
        index[name] = {"offset": off, "shape": shape, "dtype": dtype, "layout": lay}
        off += math.prod(shape) * (2 if dtype == "bf16" else 4)
    return index, off


def write_weights(src, c: dict, path: Path) -> int:
    """vae_decoder.bin from the source's tensors, a block at a time (the next one read while this one is folded and
    written); every tensor checked against layout(). Returns the bytes of blocks read."""
    want = iter(layout(c))
    t0, fetched = time.time(), 0
    with BIO.WeightsFile(path, ALIGN) as wf:
        def write(ts: list) -> None:
            for name, a, kind in ts:
                for sname, arr, shape, dtype, lay in stored(name, a, kind):
                    if next(want) != (sname, shape, dtype, lay):
                        raise SystemExit(f"{sname} {shape} {dtype} {lay}: not what the decoder reads there")
                    wf.add(arr)

        ends = src.fetch(ENDS)
        first, last = folded_ends(ends, c)
        del ends
        write(first)
        with ThreadPoolExecutor(1) as ahead:
            pending = ahead.submit(src.fetch, block_names(0))
            for i in range(c["layers"]):
                t = pending.result()
                if i + 1 < c["layers"]:
                    pending = ahead.submit(src.fetch, block_names(i + 1))
                fetched += sum(a.nbytes for a in t.values())
                write(folded_block(t, i))
                del t
                el = time.time() - t0
                print(f"  block {i + 1}/{c['layers']}: {fetched / 1e9:.2f} GB read, {el:.0f} s "
                      f"({fetched / 1e6 / max(el, 1e-9):.1f} MB/s)", flush=True)
        write(last)
    if next(want, None) is not None:
        raise SystemExit("vae_decoder.bin: tensors missing")
    print(f"read {fetched / 1e9:.2f} GB of blocks in {time.time() - t0:.0f} s", flush=True)
    return fetched


def build(src, bundle_dir: Path, file: str, layers: int | None, entry_only: bool = False) -> list[str]:
    """Write the weights file and the "vae_video" entry of bundle.json (entry_only: the entry of the weights file
    there, which must have the size its tensors give); returns the files."""
    c = config(src.config, layers)
    index, size = index_of(c)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    path = bundle_dir / "bundle.json"
    source = src.describe
    if entry_only:
        if not (bundle_dir / file).exists() or (bundle_dir / file).stat().st_size != size:
            raise SystemExit(f"{bundle_dir / file}: not the {size:,} bytes of a {c['layers']}-block export")
        if path.exists():
            source = json.loads(path.read_text(encoding="utf-8")).get("vae_video", {}).get("source", source)
    else:
        names = set(src.names())
        have = {k for k in names if k.startswith("decoder.") or k.startswith("post_quant_conv.")}
        used = set(ENDS) | {n for i in range(c["layers"]) for n in block_names(i)}
        skipped = {n for i in range(c["layers"], c["all_layers"]) for n in block_names(i)}
        if have - skipped != used:
            raise SystemExit(f"decoder: unused {sorted(have - skipped - used)[:5]}, missing {sorted(used - have)[:5]}")
        print(f"source: {source}; {c['layers']} of {c['all_layers']} blocks", flush=True)
        write_weights(src, c, bundle_dir / file)
        if (bundle_dir / file).stat().st_size != size:
            raise SystemExit(f"{bundle_dir / file}: {(bundle_dir / file).stat().st_size:,} bytes, {size:,} expected")

    entry = {
        "file": file, "align": ALIGN, "kind": "h3_vit_video",
        # layouts: see the docstring; "shape" is PyTorch's
        "tensors": index,
        # folded into proj_in / qkv / out / ff_in / ff_out / proj_out (see the docstring): the decoder reads the DiT's
        # normalized latents and writes RGB in [0, 1] before the clamp
        "folded": ["latents_std", "latents_mean", "post_quant_conv", "norm1", "norm2", "scale1", "scale2",
                   "norm_out", "pixel_std", "pixel_mean"],
        # MiniMaxH3VideoViTDecoder3d: one token per latent of a tile-clip, then `registers` register tokens and one
        # zero token; `layers` blocks x += out(attention(qkv(rms(x)))), x += ff_out(value silu(gate)), value | gate =
        # ff_in(rms(x)); q, k RMSNorm per head (no weight), rotate-half RoPE on the first rope_dims of each head
        # (pairs i, i + rope_dims / 2; angle i = 2 pi pos[axis i / (rope_dims / 6)] theta^(-(i % (rope_dims / 6)) /
        # (rope_dims / 6)) over the axes (frames, rows, columns), pos = 2 (k + 1/2) / n - 1 over the tile-clip's n,
        # 0 for the registers and the zero token); LayerNorm; proj_out to out_channels x temporal_scale x scale x
        # scale pixels a latent (channel, frame, row, column)
        "latent_channels": c["latent_channels"], "out_channels": c["out_channels"], "scale": c["scale"],
        "temporal_scale": c["temporal_scale"], "dim": c["dim"], "layers": c["layers"], "heads": c["heads"],
        "head_dim": c["head_dim"], "ffn": c["ffn"], "registers": c["registers"], "rope_dims": c["rope_dims"],
        "rope_axes": 3, "rope_theta": c["rope_theta"], "eps": c["eps"],
        # the DiT's rows: a token is dit_patch x dit_patch latents of a latent frame, value c * dit_patch^2 + dy *
        # dit_patch + dx; tokens frame-major, then row-major
        "dit_patch": DIT_PATCH,
        # AutoencoderKLMiniMaxH3's tiling (on by default): tiles of `tile` pixels, overlaps of at least `min_overlap`
        # widened in steps of `scale` (_split_tiles), linear blends, rows then columns (_stitch_tiles)
        "tile": TILE, "min_overlap": MIN_OVERLAP,
        # AutoencoderKLMiniMaxH3._decode: clips of ceil(clip_length / temporal_scale) + (-token_drop mod that) latents
        # (7: [5 i, 5 i + 7), the last latent repeated past the end), each decoded to 28 frames of which 3-19 are
        # kept and 23-27 cross-faded linearly into the next clip's first 5 (the last clip's appended); 17 n + 5
        # frames for 5 n + 2 latent frames
        "clip_length": c["clip_length"], "token_drop": c["token_drop"],
        # then, as decoders.py and the video processor: clamp to [0, 1], times 255, rounded (to even) to uint8
        "source": source,
    }
    BIO.update_bundle(bundle_dir, {"vae_video": entry})
    return [file, "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--vae", help="a local copy of the VAE's folder (config.json and its safetensors) instead of the Hub")
    p.add_argument("--repo", default=REPO, help=f"the Hub repository (default {REPO})")
    p.add_argument("--subfolder", default=SUBFOLDER, help=f"its VAE folder (default {SUBFOLDER})")
    p.add_argument("--revision", default="main", help="the Hub revision (default main)")
    p.add_argument("--jobs", type=int, default=8, help="parallel range requests (default 8)")
    p.add_argument("--file", default="vae_decoder.bin", help="the weights file in the bundle (default vae_decoder.bin)")
    p.add_argument("--layers", type=int, help="tests: only the first N blocks (the entry says N)")
    p.add_argument("--entry-only", action="store_true",
                   help="only (re)write bundle.json's entry for the weights file already there (reads config.json)")
    a = p.parse_args()
    out = Path(a.bundle).resolve()
    if a.vae:
        vae = Path(a.vae).resolve()
        if not (vae / "config.json").exists():
            raise SystemExit(f"{vae} has no config.json")
        src = Local(vae)
    else:
        src = Hub(a.repo, a.subfolder, a.revision, a.jobs)
    for name in build(src, out, a.file, a.layers, a.entry_only):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

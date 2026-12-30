r"""export_h3_text: MiniMax-H3's text path with ClipProj for the engine's CPU encoder (diffusion/image/h3_text.hpp), for the
image model (MiniMax-H3-Image) and the video model (MiniMax-H3).

    python utilities\dit-chain\export_h3_text.py --text-encoder <Qwen3-VL-4B-Instruct>
        --clipproj <mmh3-4b-ClipProj-v3.1.safetensors> --dit <MiniMax-H3-Image transformer> --bundle <dir>
        [--sink <the ridge file, for a -mlp file>] [--max-tokens 512]
    python utilities\dit-chain\export_h3_text.py --lm-from <an exported MiniMax-H3-Image bundle>
        --dit <MiniMax-H3 transformer, e.g. hf://multimodalart/MiniMax-H3-Pruned/transformer> --bundle <dir>
        --max-tokens 1024 [--lora <the DiT's turbo LoRA> [--lora-scale 0.0625]] [--clipproj <file> [--sink <file>]]
    python utilities\dit-chain\export_h3_text.py --clipproj-only --clipproj <another ClipProj file of the same tap
        and widths, e.g. mmh3-4b-ClipProj-v3.1-mlp.safetensors> [--sink <ridge file>] --bundle <dir>

The text path (diffusion/image/h3_text.hpp has the math): Qwen3-VL-4B-Instruct's language model (the text_encoder,
transformers' Qwen3VLModel, keys under [model.]language_model.; the vision tower is not used) over the raw prompt;
hidden_states[tap], the residual stream after its first `tap` layers (24, ClipProj's metadata; no final norm); ClipProj
(NicoLab28/ClipProj-MiniMax-H3, applied as the ComfyUI-ClipProj node applies it), which maps it to the [n, 5120]
hidden state of the 32B encoder both models were trained on; then the transformer's context_embedder and
token_refiner (diffusers MiniMaxH3ImageTransformer2DModel, MiniMaxH3Transformer3DModel for the video model, keys
context_embedder. and token_refiner.): TXT0, the text rows its first block receives. Any bf16 Qwen3-VL-4B checkpoint
serves (FLUX.3 klein's text_encoder is this one), and any MiniMax-H3 transformer with diffusers keys: a folder of
shards (only the shards holding the text tensors are read, from diffusion_pytorch_model.safetensors.index.json;
WaveCut's pruned one, the official transformer_diffusers; for the video model multimodalart's pruned one or the
official transformer), one file, or hf://<owner>/<repo>[@<revision>][/<folder>], a public Hugging Face repo's folder
read by HTTP range requests at that revision (default: its current commit; the entry's "dit_source"): the index, the
config, the shards' headers and the text tensors' bytes, nothing else is fetched or stored (1.6 GB of
multimodalart/MiniMax-H3-Pruned's 40 GB).

--lora: a LoRA merged into the DiT (diffusers PEFT keys, <module>.lora_A[.default].weight [rank, in] and
<module>.lora_B[.default].weight [out, rank], e.g. lightx2v's turbo LoRAs, which update the token refiner's to_q, to_k,
to_v, to_out.0, ff.net.0.proj and ff.net.2 too): its context_embedder. / token_refiner. factors are merged the way
export_h3v_bundle.py merges the blocks', W += scale B A in float32 (h3v_pipeline.lora_delta), and the sum rounded to
bf16 (the rest of the file is the DiT's, not read). scale = alpha / rank, alpha from per-layer ".alpha" tensors, else
the file's metadata "alpha", else --lora-alpha (8, as ModelTC's inference script and export_h3v_bundle.py take it; the
v0.1 4-step file has none: 8 / 128 = 0.0625); --lora-scale sets it outright. The entry's "lora" records the file, its
sha256, the scales and the modules merged; a bundle whose "turbo" entry names another LoRA or scale is warned about.

--lm-from (the video model): the two models differ only in the transformer's context_embedder and token_refiner, so
the video bundle reads Qwen's part (the embedding table and layers 0 .. tap - 1, 5.6 GB) from the image bundle's
text_encoder.bin instead of a copy: text_refiner.bin holds the transformer's text tensors alone (1.6 GB), and the
entry's "lm" indexes the image bundle's Qwen tensors: that file's path, relative to the bundle's directory (absolute
where there is none, as on another drive; the engine reads only ../<folder>/<file> as a path, any other form is the
file's name, looked for in the model and component folders), its size, which the engine checks, and the Qwen
tensors' index as the image bundle's entry has it. The image bundle's qwen sizes and tap are taken, its
text_projection.bin and "clipproj" copied (unless --clipproj gives a file of that tap), and its tokenizer.json copied
(unless --tokenizer; MiniMax-H3's is byte-identical). A model folder moved elsewhere needs the "lm" path rewritten.
The video model's prompts are long (its sample request is 537 tokens): --max-tokens 1024.

    text_encoder.bin     every tensor as bf16 (the checkpoints' own values), each 4096-byte aligned: the embedding
                         table first, row-major [vocab, 2560], which the engine reads a row at a time; then Qwen's
                         layers 0 .. tap - 1 in the order they run (layers tap .. 35 are not needed and not written),
                         then the transformer's context_embedder and token_refiner (with --lora, its deltas merged); a
                         Linear's weight packed for the CPU GEMM (below), norms and biases as they are
    text_refiner.bin     with --lm-from, instead of text_encoder.bin: the transformer's context_embedder and
                         token_refiner alone, as text_encoder.bin has them
    text_projection.bin  ClipProj's tensors, each 4096-byte aligned: mean_in, std_in, mean_out, std_out, sink_out and
                         the ridge map W [2560, 5120] (y = x @ W) float32, as the node computes (the file holds them
                         fp16, each exact in float32); a -mlp file's residual network (mlp.<i>, a GELU between two)
                         with its weights rounded to bf16 and packed (the node runs it in fp16), its biases float32. A
                         -mlp file has no W (the network alone) and no sink_out: --sink names the ridge file of the
                         same tap and target model whose sink_out is taken (the 32B's attention sink row, a constant
                         of the target)
    tokenizer.json       Qwen3-VL's tokenizer (the encoder's own: the node tokenizes with it)
    bundle.json          its "text" entry: the files, each tensor's offset, stored shape, dtype and layout, the sizes
                         and constants, and how the pipeline turns a prompt into ids. The entry's keys are added or
                         replaced (an "lm" part is dropped when the export writes its own Qwen part), its other keys
                         and the rest of the file are kept; the file is created as {"text": ...} if there is none.

--clipproj-only swaps the projection of an exported bundle: text_projection.bin and the entry's "clipproj" are
rewritten for another ClipProj file of the bundle's tap and widths, text_encoder.bin (text_refiner.bin) and the rest
are kept.

A packed Linear ("layout": "panel64", export_moss_text.pack): the weight W [out, in] ("shape" is PyTorch's [out, in])
in groups of 64 outputs, the last one narrower when out % 64 != 0 (out is a multiple of 16), each group
[in / 2][width][2]: W[o, i] at (o // 64) * 64 * in + (i // 2) * width * 2 + (o % 64) * 2 + i % 2. "rows" is a plain
row-major table, "plain" a tensor as PyTorch holds it (ClipProj's W as the file holds it, [in, out]).

How the pipeline tokenizes (the node's ProjectedCLIP.tokenize; diffusers MiniMaxH3ImageTextEncoderStep and the video
model's MiniMaxH3TextEncoderStep the same): the prompt as given (no template, no trim), tokenizer(prompt,
add_special_tokens=False), every id a row; an empty prompt (no ids) is [151643] (<|endoftext|>, the node's PAD_TOKEN).
The model reads at most 4096 tokens; the engine's text window is max_tokens rows, a longer prompt is cut there.
MiniMax-H3's tokenizer folders hold the same tokenizer.json, but their tokenizer_config.json makes transformers add 7
special tokens (<d> 151669 .. <|caption_end|> 151675): with the encoder's tokenizer.json they are plain text, as in
the node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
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
import export_moss_text as XM  # noqa: E402  (pack, raw: the same GEMM layout)
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = XM.ALIGN
# the language model's keys: Qwen3VLForConditionalGeneration's, Qwen3VLModel's, a text-only Qwen3's
QWEN_PREFIXES = ("model.language_model.", "language_model.", "model.")
QWEN_INDEX = "language_model."                       # the names in the index
DIT_PREFIXES = ("context_embedder.", "token_refiner.")
EMPTY = "<|endoftext|>"                              # an empty prompt's one token (ComfyUI-ClipProj's PAD_TOKEN)
EMPTY_ID = 151643
MAX_TOKENS = 512
CLIP_VECTORS = ("mean_in", "std_in", "mean_out", "std_out")
HUB = "hf://"                                        # --dit read from a Hugging Face repo by range requests
HUB_URL = "https://huggingface.co"
HUB_CHUNK = 32 << 20                                 # a range request's bytes
SHARED_FILE = "text_refiner.bin"                       # --lm-from: the transformer's text tensors alone
LORA_ALPHA = 8.0                                     # a LoRA file without alpha (ModelTC's DEFAULT_LORA_ALPHA)
LORA_SUFFIXES = ((".lora_A.default.weight", ".lora_B.default.weight"), (".lora_A.weight", ".lora_B.weight"))


def qwen_config(path: Path) -> dict:
    """Qwen3-VL's text sizes and constants from the text encoder's config.json, checked against what the encoder
    runs (text positions put the index on all of mrope's axes: plain RoPE whatever the sections)."""
    c = json.loads(path.read_text(encoding="utf-8"))
    t = c.get("text_config", c)
    rope = t.get("rope_parameters") or t.get("rope_scaling") or {}
    theta = rope.get("rope_theta", t.get("rope_theta"))
    head_dim = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    section = rope.get("mrope_section")
    if (t.get("attention_bias") or t["hidden_act"] != "silu" or rope.get("rope_type", "default") != "default"
            or theta is None or (section is not None and sum(section) != head_dim // 2)):
        raise SystemExit(f"{path}: not the Qwen3-VL text model this export knows")
    return {"layers": t["num_hidden_layers"], "dim": t["hidden_size"], "ffn": t["intermediate_size"],
            "vocab": t["vocab_size"], "heads": t["num_attention_heads"], "kv_heads": t["num_key_value_heads"],
            "head_dim": head_dim, "theta": float(theta), "eps": t["rms_norm_eps"]}


def refiner_config(c: dict, where: str) -> dict:
    """The transformer's text stream sizes and constants from its config.json (MiniMaxH3ImageTransformer2DModel,
    MiniMaxH3Transformer3DModel or multimodalart's MiniMaxH3PrunedTransformer3DModel)."""
    if not str(c.get("_class_name", "")).startswith("MiniMaxH3"):
        raise SystemExit(f"{where}: not a MiniMax-H3 transformer config")
    return {"dim": c["hidden_size"], "text_dim": c["text_dim"], "heads": c["num_attention_heads"],
            "head_dim": c["attention_head_dim"], "ffn": c["ffn_dim"], "blocks": c["num_refiner_layers"],
            "eps": c["norm_eps"], "qk_eps": c["qk_norm_eps"], "final_eps": c["final_norm_eps"]}


def qwen_specs(c: dict, tap: int) -> list[tuple[str, list[int], str]]:
    """The language model's tensors in file order, layers 0 .. tap - 1: (name without the prefix, PyTorch's shape,
    layout)."""
    d, f, hd = c["dim"], c["ffn"], c["head_dim"]
    qd, kvd = c["heads"] * hd, c["kv_heads"] * hd
    s = [("embed_tokens.weight", [c["vocab"], d], "rows")]
    for i in range(tap):
        p = f"layers.{i}."
        s += [(p + "input_layernorm.weight", [d], "plain"),
              (p + "self_attn.q_proj.weight", [qd, d], "panel64"),
              (p + "self_attn.k_proj.weight", [kvd, d], "panel64"),
              (p + "self_attn.v_proj.weight", [kvd, d], "panel64"),
              (p + "self_attn.q_norm.weight", [hd], "plain"),
              (p + "self_attn.k_norm.weight", [hd], "plain"),
              (p + "self_attn.o_proj.weight", [d, qd], "panel64"),
              (p + "post_attention_layernorm.weight", [d], "plain"),
              (p + "mlp.gate_proj.weight", [f, d], "panel64"),
              (p + "mlp.up_proj.weight", [f, d], "panel64"),
              (p + "mlp.down_proj.weight", [d, f], "panel64")]
    return s


def dit_specs(r: dict) -> list[tuple[str, list[int], str]]:
    """The transformer's text stream tensors in the order they run."""
    d, hd, f = r["dim"], r["head_dim"], r["ffn"]
    inner = r["heads"] * hd
    s = [("context_embedder.weight", [d, r["text_dim"]], "panel64"), ("context_embedder.bias", [d], "plain")]
    for b in range(r["blocks"]):
        p = f"token_refiner.refiner_blocks.{b}."
        s += [(p + "norm1.weight", [d], "plain"),
              (p + "attn.to_q.weight", [inner, d], "panel64"),
              (p + "attn.to_k.weight", [inner, d], "panel64"),
              (p + "attn.to_v.weight", [inner, d], "panel64"),
              (p + "attn.norm_q.weight", [hd], "plain"),
              (p + "attn.norm_k.weight", [hd], "plain"),
              (p + "attn.to_out.0.weight", [d, inner], "panel64"),
              (p + "norm2.weight", [d], "plain"),
              (p + "ff.net.0.proj.weight", [2 * f, d], "panel64"),       # [value | gate]
              (p + "ff.net.2.weight", [d, f], "panel64")]
    return s + [("token_refiner.final_norm.weight", [d], "plain")]


def qwen_prefix(st: SafeTensors) -> str:
    """The language model's key prefix in the text encoder's checkpoint."""
    names = set(st.names())
    for p in QWEN_PREFIXES:
        if p + "embed_tokens.weight" in names and p + "layers.0.self_attn.q_proj.weight" in names:
            return p
    raise SystemExit("the text encoder has no Qwen3 language model (embed_tokens, layers.0.self_attn.q_proj)")


def hub_get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    """A public Hugging Face file's bytes [start, end), or all of it, with retries."""
    headers = {"User-Agent": "export_h3_text/1.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end - 1}"
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as r:
                data = r.read()
            if start is None or len(data) == end - start:
                return data
            raise OSError(f"{len(data)} of {end - start} bytes")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            print(f"  {url}: {e}, retrying", flush=True)
        except OSError as e:
            print(f"  {url}: {e}, retrying", flush=True)
        time.sleep(2 + 3 * attempt)
    raise SystemExit(f"cannot read {url}")


class HubBytes:
    """A remote safetensors file sliced like SafeTensors' memory map: [a:b] fetches those bytes, HUB_CHUNK at a time
    on a few connections."""

    def __init__(self, url: str):
        self.url = url

    def __getitem__(self, s: slice) -> np.ndarray:
        pieces = [(c, min(s.stop, c + HUB_CHUNK)) for c in range(s.start, s.stop, HUB_CHUNK)]
        with ThreadPoolExecutor(6) as ex:
            data = b"".join(ex.map(lambda p: hub_get(self.url, p[0], p[1]), pieces))
        return np.frombuffer(data, np.uint8)


class HubCheckpoint(SafeTensors):
    """The text tensors of a transformer folder in a public Hugging Face repo, hf://<owner>/<repo>[@<revision>]
    [/<folder>], read by HTTP range requests at that revision (default: the repo's current commit): config.json, the
    index, the headers of the shards holding context_embedder. / token_refiner. tensors, and a tensor's bytes when it
    is written (export_moss_text.raw reads the memory maps it replaces)."""

    def __init__(self, spec: str):
        # (SafeTensors.__init__ opens local files: not called; get() and export_moss_text.raw read _where and _maps)
        parts = spec[len(HUB):].strip("/").split("/")
        if len(parts) < 2:
            raise SystemExit(f"{spec}: not hf://<owner>/<repo>[@<revision>][/<folder>]")
        name, _, revision = parts[1].partition("@")
        repo, folder = f"{parts[0]}/{name}", "/".join(parts[2:])
        commit = json.loads(hub_get(f"{HUB_URL}/api/models/{repo}/revision/{revision or 'main'}"))["sha"]
        base = f"{HUB_URL}/{repo}/resolve/{commit}/" + (folder + "/" if folder else "")
        self.config = json.loads(hub_get(base + "config.json"))
        try:
            wm = json.loads(hub_get(base + "diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
            files = sorted({f for k, f in wm.items() if k.startswith(DIT_PREFIXES)})
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            files = ["diffusion_pytorch_model.safetensors"]
        if not files:
            raise SystemExit(f"{spec}: no context_embedder / token_refiner tensors in its index")
        self._where, self._maps = {}, {}
        for f in files:
            n = struct.unpack("<Q", hub_get(base + f, 0, 8))[0]
            header = json.loads(hub_get(base + f, 8, 8 + n))
            self._maps[f] = (HubBytes(base + f), 8 + n)
            for k, meta in header.items():
                if k != "__metadata__":
                    self._where[k] = (f, meta)
        self.source = f"{repo}@{commit}" + (f"/{folder}" if folder else "")
        print(f"transformer: {self.source}: {', '.join(files)} (range requests)")


def dit_checkpoint(path: str) -> tuple[SafeTensors, dict, str]:
    """The transformer's text tensors, its config.json and where they came from: a diffusers folder (only the shards
    its diffusion_pytorch_model.safetensors.index.json names for context_embedder. and token_refiner. are opened),
    one .safetensors file (config.json beside it) or hf://<owner>/<repo>[/<folder>] (HubCheckpoint)."""
    if path.startswith(HUB):
        st = HubCheckpoint(path)
        return st, st.config, st.source
    p = Path(path).resolve()
    if not p.exists():
        raise SystemExit(f"{p} does not exist")
    read = lambda f: json.loads(f.read_text(encoding="utf-8"))  # noqa: E731
    if p.is_file():
        return SafeTensors(p), read(p.parent / "config.json"), p.name
    index = p / "diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        files = sorted({f for k, f in read(index)["weight_map"].items() if k.startswith(DIT_PREFIXES)})
    else:
        files = [f.name for f in sorted(p.glob("*.safetensors"))]
    if not files:
        raise SystemExit(f"{p}: no safetensors with context_embedder / token_refiner tensors")
    st = SafeTensors(p / files[0])
    for f in files[1:]:
        other = SafeTensors(p / f)
        st._where.update(other._where)
        st._maps.update(other._maps)
    print(f"transformer: {', '.join(files)}")
    return st, read(p / "config.json"), p.name


def safetensors_header(path: Path) -> tuple[dict, dict]:
    """A safetensors file's tensors {name: meta} and its metadata."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}, hdr.get("__metadata__") or {}


class Lora:
    """--lora: a LoRA's factors for the transformer's text tensors (context_embedder. / token_refiner. modules with a
    lora_A / lora_B pair; its other factors are the DiT's) and their scales; merge() adds one to a Linear's weight."""

    def __init__(self, path: Path, scale: float | None, alpha_default: float):
        names, meta = safetensors_header(path)
        self.path, self.st = path, SafeTensors(path)
        self.factors, self.scales, ranks, sources = {}, {}, set(), set()
        for m in sorted({k.split(".lora_")[0] for k in names if ".lora_" in k and k.startswith(DIT_PREFIXES)}):
            keys = next(((m + a, m + b) for a, b in LORA_SUFFIXES if m + a in names and m + b in names), None)
            if keys is None:
                raise SystemExit(f"{path}: {m} has no lora_A / lora_B pair")
            rank = names[keys[0]]["shape"][0]
            if scale is not None:
                s, source = scale, "--lora-scale"
            elif m + ".alpha" in names:
                s, source = float(self.st.get(m + ".alpha").reshape(-1)[0]) / rank, "per-layer alpha tensors"
            elif "alpha" in meta:
                s, source = float(meta["alpha"]) / rank, "the file's metadata"
            else:
                s, source = alpha_default / rank, f"alpha {alpha_default:g} (the file has none) / rank"
            self.factors[m + ".weight"], self.scales[m + ".weight"] = keys, s
            ranks.add(rank)
            sources.add(source)
        self.ranks, self.sources = sorted(ranks), sorted(sources)

    def merge(self, name: str, w: np.ndarray) -> np.ndarray:
        """The bf16 bits of w + scale B A (w: a Linear's bf16 bits [out, in]): the update in float32 as
        h3v_pipeline.lora_delta computes it (export_h3v_bundle.py's merge), added to w in float32, rounded to bf16."""
        a, b = self.factors[name]
        A, B = self.st.get(a), self.st.get(b)
        if A.ndim != 2 or B.ndim != 2 or B.shape[1] != A.shape[0] or (B.shape[0], A.shape[1]) != w.shape:
            raise SystemExit(f"{self.path}: the factors of {name} are {list(B.shape)} x {list(A.shape)}, the weight "
                             f"{list(w.shape)}")
        delta = (np.float32(self.scales[name]) * (np.asarray(B, np.float32) @ np.asarray(A, np.float32))).astype(
            np.float32)
        return XM.bf16_bits((np.asarray(w, np.uint16).astype(np.uint32) << 16).view(np.float32) + delta)

    def entry(self) -> dict:
        """The text entry's "lora"."""
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            for chunk in iter(lambda: f.read(64 << 20), b""):
                h.update(chunk)
        scales = sorted(set(self.scales.values()))
        return {"file": self.path.name, "sha256": h.hexdigest(), "ranks": self.ranks,
                "scale": scales[0] if len(scales) == 1 else self.scales, "scale_source": self.sources,
                "modules": sorted(k[:-len(".weight")] for k in self.factors),
                "merged": "W += scale B A in float32 (h3v_pipeline.lora_delta, as export_h3v_bundle.py merges the "
                          "blocks'), rounded to bf16"}


def clipproj(path: Path, sink: Path | None, d_in: int, d_out: int) -> tuple[dict, list[int], dict, str | None]:
    """ClipProj's tensors as float32 (the residual network's weights as they are), its residual layers, metadata and
    the file sink_out came from."""
    names, meta = safetensors_header(path)
    st = SafeTensors(path)
    for k in CLIP_VECTORS:
        if k not in names:
            raise SystemExit(f"{path}: no {k} (not a ClipProj file?)")
    t = {k: st.get(k) for k in CLIP_VECTORS + ("W", "sink_out") if k in names}
    layers = sorted({int(k.split(".")[1]) for k in names if k.startswith("mlp.")})
    for i in layers:
        t[f"mlp.{i}.weight"] = st.get(f"mlp.{i}.weight")
        if f"mlp.{i}.bias" in names:
            t[f"mlp.{i}.bias"] = st.get(f"mlp.{i}.bias")
    if t["mean_in"].shape != (d_in,) or t["mean_out"].shape != (d_out,):
        raise SystemExit(f"{path}: maps {t['mean_in'].shape[0]} -> {t['mean_out'].shape[0]}, the encoder gives "
                         f"{d_in} and the transformer reads {d_out}")
    if "W" not in t and not layers:
        raise SystemExit(f"{path}: neither a ridge map W nor a residual network")
    if "W" in t and t["W"].shape != (d_in, d_out):
        raise SystemExit(f"{path}: W is {list(t['W'].shape)}, expected [{d_in}, {d_out}]")
    width = d_in
    for i in layers:
        w = t[f"mlp.{i}.weight"]
        if w.ndim != 2 or w.shape[1] != width:
            raise SystemExit(f"{path}: mlp.{i}.weight is {list(w.shape)} after a width of {width}")
        if f"mlp.{i}.bias" not in t:
            t[f"mlp.{i}.bias"] = np.zeros(w.shape[0], np.float32)
        width = w.shape[0]
    if layers and width != d_out:
        raise SystemExit(f"{path}: the residual network gives {width}, expected {d_out}")
    source = None
    if "sink_out" not in t and sink is not None:
        # A -mlp file: the ridge file's sink_out, if it projects the same tap to the same target
        s_names, s_meta = safetensors_header(sink)
        for k in ("tap", "target_model", "d_in", "d_out"):
            if k in meta and k in s_meta and meta[k] != s_meta[k]:
                raise SystemExit(f"{sink}: its {k} {s_meta[k]!r} is not {path.name}'s {meta[k]!r}")
        if "sink_out" not in s_names:
            raise SystemExit(f"{sink}: no sink_out")
        t["sink_out"] = SafeTensors(sink).get("sink_out")
        source = sink.name
    elif "sink_out" in t:
        source = path.name
    if "sink_out" in t and t["sink_out"].shape != (d_out,):
        raise SystemExit(f"sink_out is {list(t['sink_out'].shape)}, expected [{d_out}]")
    if "sink_out" not in t:
        print(f"  warning: {path.name} has no sink_out and no --sink was given: row 0 is projected like the others "
              f"(the node does the same, but token 0 is Qwen's attention sink, which the calibration left out)")
    return t, layers, meta, source


def write_clipproj(path: Path, t: dict, layers: list[int]) -> dict:
    """text_projection.bin; returns its tensor index."""
    index, off = {}, 0
    order = [k for k in CLIP_VECTORS + ("sink_out", "W") if k in t]
    for i in layers:
        order += [f"mlp.{i}.weight", f"mlp.{i}.bias"]
    with open(path, "wb") as f:
        for name in order:
            a = np.ascontiguousarray(t[name], np.float32)
            f.write(b"\0" * (-off % ALIGN))
            off += -off % ALIGN
            if name.startswith("mlp.") and name.endswith(".weight"):
                data, dtype, layout = XM.pack(XM.bf16_bits(a)), "bf16", "panel64"
            else:
                data, dtype, layout = a, "f32", "plain"
            data.tofile(f)
            index[name] = {"offset": off, "shape": list(a.shape), "dtype": dtype, "layout": layout}
            off += data.nbytes
    return index


def clip_entry(bundle_dir: Path, clip: Path, t: dict, layers: list[int], meta: dict, sink_source: str | None) -> dict:
    """Write text_projection.bin; returns the entry's "clipproj": cond = ((h - mean_in) / std_in @ W [+ mlp]) * std_out
    + mean_out, row 0 = sink_out; float32 but the residual network's weights; mlp_layers: its Linears in order, a GELU
    (erf) between two of them."""
    index = write_clipproj(bundle_dir / "text_projection.bin", t, layers)
    return {"file": "text_projection.bin", "align": ALIGN, "tensors": index, "mlp_layers": layers, "source": clip.name,
            "sink_source": sink_source, "metadata": meta}


def swap_clipproj(bundle_dir: Path, clip: Path, sink: Path | None) -> list[str]:
    """--clipproj-only: text_projection.bin and the entry's "clipproj" for another ClipProj file of the bundle's tap and
    widths; returns the files."""
    path = bundle_dir / "bundle.json"
    text = json.loads(path.read_text(encoding="utf-8")).get("text", {}) if path.is_file() else {}
    if "clipproj" not in text or "tap" not in text:
        raise SystemExit(f"{path}: no H3 text entry; export the whole text path first")
    t, layers, meta, sink_source = clipproj(clip, sink, text["qwen"]["dim"], text["refiner"]["text_dim"])
    if int(meta.get("tap", 0)) != text["tap"]:
        raise SystemExit(f"{clip}: its tap {meta.get('tap')!r} is not the bundle's {text['tap']} (text_encoder.bin "
                         f"holds layers 0..{text['tap'] - 1})")
    print(f"ClipProj {clip.name}: {'ridge' if 'W' in t else 'no ridge'}"
          f"{', residual ' + str(layers) if layers else ''}, sink_out from {sink_source}")
    text["clipproj"] = clip_entry(bundle_dir, clip, t, layers, meta, sink_source)
    BIO.update_bundle(bundle_dir, {"text": text})
    return ["text_projection.bin", "bundle.json"]


def write_text(path: Path, parts: list, lora: Lora | None = None) -> dict:
    """text_encoder.bin from (checkpoint, its key prefix, the index's prefix, specs), a LoRA's factors merged into the
    weights they name; returns the tensor index."""
    index, off = {}, 0
    with open(path, "wb") as f:
        for st, src, dst, specs in parts:
            missing = [src + name for name, _, _ in specs if src + name not in st._where]
            if missing:
                raise SystemExit(f"missing {missing[:5]}")
            for name, shape, layout in specs:
                w = XM.raw(st, src + name)
                if list(w.shape) != shape:
                    raise SystemExit(f"{src + name}: shape {list(w.shape)}, expected {shape}")
                if lora is not None and dst + name in lora.factors:
                    w = lora.merge(dst + name, w)
                f.write(b"\0" * (-off % ALIGN))
                off += -off % ALIGN
                if layout == "rows":                                   # the embedding table, 128 MB at a time
                    step = max(1, (128 << 20) // (w.shape[1] * 2))
                    for r in range(0, w.shape[0], step):
                        np.ascontiguousarray(w[r:r + step]).tofile(f)
                elif layout == "panel64":
                    XM.pack(w).tofile(f)
                else:
                    np.ascontiguousarray(w).tofile(f)
                index[dst + name] = {"offset": off, "shape": shape, "layout": layout}
                off += w.size * 2
            print(f"  {dst + '*' if dst else 'the transformer'}: {off / 2**30:.2f} GiB written", flush=True)
    return index


def tokenizer_check(tokenizer: Path) -> list[int]:
    """The empty prompt's ids, checked against the tokenizer: <|endoftext|> is EMPTY_ID; with the tokenizers package
    also an empty prompt gives no ids and H3's own special tokens are plain text."""
    tok = json.loads(tokenizer.read_text(encoding="utf-8"))
    added = {t["content"]: t["id"] for t in tok["added_tokens"]}
    if added.get(EMPTY) != EMPTY_ID:
        raise SystemExit(f"{tokenizer}: {EMPTY} is not {EMPTY_ID}")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("  (no tokenizers package: the tokenization is not checked)")
        return [EMPTY_ID]
    t = Tokenizer.from_file(str(tokenizer))
    if t.encode("", add_special_tokens=False).ids:
        raise SystemExit(f"{tokenizer}: an empty prompt has ids")
    if any(i >= 151669 for i in t.encode("<d>[English] hi</d><|caption_end|>", add_special_tokens=False).ids):
        raise SystemExit(f"{tokenizer}: has MiniMax-H3's own special tokens; take the encoder's tokenizer.json")
    return [EMPTY_ID]


def shared_lm(lm_bundle: Path, bundle_dir: Path) -> tuple[dict, dict]:
    """--lm-from: an exported bundle's text entry (MiniMax-H3-Image's) and the "lm" part that indexes its Qwen tensors
    (checked: the embedding table and layers 0 .. tap - 1, inside the file): the file's path relative to bundle_dir
    (absolute where there is none), its size and the index as that entry has it."""
    path = lm_bundle / "bundle.json"
    src = json.loads(path.read_text(encoding="utf-8")).get("text", {}) if path.is_file() else {}
    if not {"file", "tensors", "qwen", "tap", "clipproj", "tokenizer"} <= src.keys():
        raise SystemExit(f"{path}: no H3 text entry (export_h3_text.py)")
    if "lm" in src:
        raise SystemExit(f"{path}: reads Qwen's layers from {src['lm']['file']} itself: take that bundle")
    file = (lm_bundle / src["file"]).resolve()
    want = {QWEN_INDEX + name: [shape, layout] for name, shape, layout in qwen_specs(src["qwen"], src["tap"])}
    index = {k: v for k, v in src["tensors"].items() if k.startswith(QWEN_INDEX)}
    if index.keys() != want.keys() or any([v["shape"], v["layout"]] != want[k] for k, v in index.items()):
        raise SystemExit(f"{path}: its Qwen tensors are not the embedding table and layers 0..{src['tap'] - 1}")
    size = file.stat().st_size
    if any(v["offset"] + 2 * int(np.prod(v["shape"])) > size for v in index.values()):
        raise SystemExit(f"{file} is shorter than its index")
    try:
        rel = Path(os.path.relpath(file, bundle_dir)).as_posix()
    except ValueError:                                         # another drive: no relative path
        rel = file.as_posix()
    return src, {"file": rel, "size": size, "tensors": index}


def build(text_encoder: Path | None, config: Path | None, tokenizer: Path | None, clip: Path | None,
          sink: Path | None, dit: str, bundle_dir: Path, max_tokens: int, lm_from: Path | None,
          lora: Lora | None = None) -> list[str]:
    """Write text_encoder.bin (with lm_from: text_refiner.bin; a LoRA's text factors merged), text_projection.bin and
    the tokenizer, and the "text" entry into bundle.json; returns the files."""
    tr, dit_config, dit_source = dit_checkpoint(dit)
    refiner = refiner_config(dit_config, dit)
    d_specs = dit_specs(refiner)
    unused = sorted({k for k in tr.names() if k.startswith(DIT_PREFIXES)} - {n for n, _, _ in d_specs})
    if unused:
        raise SystemExit(f"the transformer has text tensors this export does not know: {unused[:5]}")
    # the LoRA: its text factors must name the stream's Linears; the bundle's DiT should have the same one merged
    path = bundle_dir / "bundle.json"
    turbo = json.loads(path.read_text(encoding="utf-8")).get("turbo") if path.is_file() else None
    lora_entry = None
    if lora is not None:
        unknown = sorted(set(lora.factors) - {n for n, _, layout in d_specs if layout == "panel64"})
        if unknown:
            raise SystemExit(f"{lora.path}: LoRA factors of text tensors this export does not merge: {unknown[:4]}")
        lora_entry = lora.entry()
        print(f"LoRA {lora.path.name}: {len(lora.factors)} text Linears, rank {lora.ranks}, scale "
              f"{lora_entry['scale']} ({', '.join(lora.sources)})")
        if not lora.factors:
            print("  warning: the LoRA has no context_embedder / token_refiner factors: the text tensors are kept")
        if turbo and (turbo.get("sha256") != lora_entry["sha256"] or turbo.get("scale") != lora_entry["scale"]):
            print(f"  warning: the bundle's DiT has {turbo.get('file')} merged at scale {turbo.get('scale')}: not this "
                  f"LoRA or scale")
    elif turbo and turbo.get("file"):
        print(f"  warning: the bundle's DiT has {turbo['file']} merged (\"turbo\"), the text path no LoRA (--lora)")
    lm = None
    if lm_from:
        # Qwen's part: the other bundle's file, indexed; its ClipProj and tokenizer unless others are given
        src, lm = shared_lm(lm_from, bundle_dir)
        qwen, tap = src["qwen"], src["tap"]
        tokenizer = tokenizer or (lm_from / src["tokenizer"])
    else:
        qwen = qwen_config(config)
        te = SafeTensors(text_encoder)
        src_q = qwen_prefix(te)
    if clip:
        t, layers, meta, sink_source = clipproj(clip, sink, qwen["dim"], refiner["text_dim"])
        if lm_from and int(meta.get("tap", 0)) != tap:
            raise SystemExit(f"{clip}: its tap {meta.get('tap')!r} is not the shared layers' {tap}")
        tap = int(meta.get("tap", 0))
        clip_note = (f"ClipProj {clip.name}: {'ridge' if 'W' in t else 'no ridge'}"
                     f"{', residual ' + str(layers) if layers else ''}, sink_out from {sink_source}")
    else:
        projection = dict(src["clipproj"])
        if projection["tensors"]["mean_out"]["shape"] != [refiner["text_dim"]]:
            raise SystemExit(f"{lm_from}: its ClipProj maps to {projection['tensors']['mean_out']['shape']}, the "
                             f"transformer reads {refiner['text_dim']}")
        clip_note = f"ClipProj {projection['source']} (the shared bundle's)"
    if not 0 < tap <= qwen["layers"]:
        raise SystemExit(f"{clip or lm_from}: its tap {tap!r} is not a layer of the {qwen['layers']}-layer encoder")
    if lm_from:
        where = f"layers 0..{tap - 1} of {qwen['layers']} in {lm['file']} ({lm['size']:,} bytes, shared)"
    else:
        where = f"({src_q}*): layers 0..{tap - 1} of {qwen['layers']}"
    print(f"Qwen3-VL {where}; {clip_note}; refiner: {refiner['blocks']} blocks")
    if not tokenizer.is_file():
        raise SystemExit(f"{tokenizer} does not exist")
    empty_ids = tokenizer_check(tokenizer)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    name = SHARED_FILE if lm_from else "text_encoder.bin"
    parts = [(tr, "", "", d_specs)]
    if not lm_from:
        parts.insert(0, (te, src_q, QWEN_INDEX, qwen_specs(qwen, tap)))
    index = write_text(bundle_dir / name, parts, lora)
    if clip:
        projection = clip_entry(bundle_dir, clip, t, layers, meta, sink_source)
    else:
        shutil.copyfile(lm_from / projection["file"], bundle_dir / "text_projection.bin")
        projection["file"] = "text_projection.bin"
    files = [name, "text_projection.bin"]
    dst = bundle_dir / "tokenizer.json"
    if not dst.is_file() or dst.read_bytes() != tokenizer.read_bytes():
        shutil.copyfile(tokenizer, dst)
        files.append("tokenizer.json")
    text = {
        "file": name, "dtype": "bf16", "align": ALIGN,
        # layouts: "rows" (the embedding table), "panel64" (a Linear's weight packed for the GEMM, see the
        # docstring), "plain"; "shape" is PyTorch's
        "tensors": index,
        # with --lm-from: Qwen's tensors, in another bundle's file (relative to this bundle's directory, or absolute;
        # the engine checks its size); "tensors" holds the rest
        **({"lm": lm} if lm else {}),
        "qwen": qwen,
        # hidden_states[tap]: the residual stream after layers 0 .. tap - 1 (the ones in text_encoder.bin), no final
        # norm
        "tap": tap,
        # ClipProj (clip_entry): cond = ((h - mean_in) / std_in @ W [+ mlp]) * std_out + mean_out, row 0 = sink_out
        "clipproj": projection,
        # the transformer's context_embedder (text_dim -> dim) and token_refiner (blocks, heads x head_dim, SwiGLU
        # ffn, RMSNorm eps / qk_eps / final_eps), and where they were read
        "refiner": refiner, "dit_source": dit_source,
        # with --lora: the LoRA whose text factors are merged into them (file, sha256, scale, modules)
        **({"lora": lora_entry} if lora_entry else {}),
        # TXT0's width, and the engine's text window: a longer prompt is cut to max_tokens
        "dim": refiner["dim"], "max_tokens": max_tokens,
        # tokenization (see the docstring): ids = encode(prompt, no special tokens added) as given (no template, no
        # trim), cut to max_tokens; no ids: empty_ids
        "tokenizer": "tokenizer.json", "qwen_template": "{prompt}", "trim": False, "empty_ids": empty_ids,
    }
    text = BIO.read_bundle(bundle_dir).get("text", {}) | text
    for key, given in (("lm", lm), ("lora", lora_entry)):
        if not given:
            text.pop(key, None)
    BIO.update_bundle(bundle_dir, {"text": text})
    return files + ["bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--text-encoder",
                   help="Qwen3-VL-4B's directory (Qwen/Qwen3-VL-4B-Instruct), or its .safetensors file (config.json "
                        "beside it)")
    p.add_argument("--config", help="the text encoder's config.json (default: in or beside --text-encoder)")
    p.add_argument("--tokenizer",
                   help="its tokenizer.json, or a directory holding it (default: the text encoder's; with --lm-from "
                        "that bundle's)")
    p.add_argument("--clipproj",
                   help="the ClipProj file (mmh3-4b-ClipProj-v3.1.safetensors, or -mlp; with --lm-from the default "
                        "is that bundle's)")
    p.add_argument("--sink", help="for a -mlp file: the ridge file of the same tap and target whose sink_out is taken")
    p.add_argument("--dit",
                   help="the MiniMax-H3(-Image) transformer: its diffusers folder (shards and index, config.json), one "
                        ".safetensors file (config.json beside it), or hf://<owner>/<repo>[@<revision>][/<folder>] read "
                        "by range requests (e.g. hf://multimodalart/MiniMax-H3-Pruned/transformer)")
    p.add_argument("--lm-from",
                   help="an exported MiniMax-H3-Image bundle whose text_encoder.bin's Qwen layers this bundle reads "
                        "(the video model): text_refiner.bin holds the transformer's text tensors alone")
    p.add_argument("--lora",
                   help="a LoRA merged into the DiT (e.g. lightx2v's turbo): its context_embedder / token_refiner "
                        "factors are merged, W += scale B A in float32")
    p.add_argument("--lora-scale", type=float,
                   help="the LoRA's scale outright (default: alpha / rank, alpha from the file or --lora-alpha)")
    p.add_argument("--lora-alpha", type=float, default=LORA_ALPHA,
                   help=f"the alpha of a LoRA file that has none (default {LORA_ALPHA:g}, ModelTC's)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                   help="the engine's longest prompt, in tokens (the video model: 1024)")
    p.add_argument("--clipproj-only", action="store_true",
                   help="only swap the projection of the bundle's text entry (text_projection.bin), "
                        "text_encoder.bin is kept")
    a = p.parse_args()
    out = Path(a.bundle).resolve()
    clip = Path(a.clipproj).resolve() if a.clipproj else None
    sink = Path(a.sink).resolve() if a.sink else None
    lora_file = Path(a.lora).resolve() if a.lora else None
    for f in ((clip,) if clip else ()) + ((sink,) if sink else ()) + ((lora_file,) if lora_file else ()):
        if not f.is_file():
            raise SystemExit(f"{f} does not exist")
    if a.lora_scale is not None and not lora_file:
        p.error("--lora-scale needs --lora")
    lora = Lora(lora_file, a.lora_scale, a.lora_alpha) if lora_file else None
    if a.clipproj_only:
        if not clip:
            p.error("--clipproj-only needs --clipproj")
        if lora:
            p.error("--clipproj-only keeps the text tensors: no --lora")
        files = swap_clipproj(out, clip, sink)
    elif a.lm_from:
        if not a.dit:
            p.error("--lm-from needs --dit (the transformer whose context_embedder and token_refiner are written)")
        if a.text_encoder:
            p.error("--lm-from takes Qwen's layers from that bundle: no --text-encoder")
        lm_from = Path(a.lm_from).resolve()
        if lm_from == out:
            p.error("--lm-from names another bundle than --bundle")
        tokenizer = Path(a.tokenizer).resolve() if a.tokenizer else None
        if tokenizer and tokenizer.is_dir():
            tokenizer = tokenizer / "tokenizer.json"
        files = build(None, None, tokenizer, clip, sink, a.dit, out, a.max_tokens, lm_from, lora)
    else:
        if not a.text_encoder or not a.dit or not clip:
            p.error("--text-encoder, --clipproj and --dit are needed (but with --clipproj-only or --lm-from)")
        te = Path(a.text_encoder).resolve()
        te_dir = te if te.is_dir() else te.parent
        config = Path(a.config).resolve() if a.config else te_dir / "config.json"
        tokenizer = Path(a.tokenizer).resolve() if a.tokenizer else te_dir
        if tokenizer.is_dir():
            tokenizer = tokenizer / "tokenizer.json"
        for f in (config, tokenizer):
            if not f.is_file():
                raise SystemExit(f"{f} does not exist")
        if te.is_dir() and not list(te.glob("*.safetensors")):
            raise SystemExit(f"{te} has no safetensors")
        files = build(te, config, tokenizer, clip, sink, a.dit, out, a.max_tokens, None, lora)
    for name in files:
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""export_ltx25_text: LTX-2.5's text path for the engine's CPU encoder (diffusion/video/ltx25_text.hpp).

    python utilities\dit-chain\export_ltx25_text.py --checkpoint <LTX-2.5 diffusers folder> --bundle <dir>
        [--max-tokens 1024] [--delete-sources]

The text path (diffusion/video/ltx25_text.hpp has the math): the text encoder (text_encoder/, transformers'
Gemma4UnifiedForConditionalGeneration, an LTX fine-tune of Gemma 4 12B, keys under model.language_model.; its vision
and audio embedders are not used) over the prompt's ids, all 49 hidden states; then the connectors (connectors/,
diffusers' LTX2TextConnectors): every state RMS-normalised per token, video_text_proj_in / audio_text_proj_in, the
learnable registers in the rows after the prompt, 8 transformer blocks each and a final RMS: the video context C_v
[1024, 4096] and the audio context C_a [1024, 2048] the transformer's text attentions read. Any LTX-2.5 checkpoint
in diffusers' layout serves (unsloth/LTX-2.5-FP8 holds the bf16 folders as Lightricks/LTX-2.5-Diffusers has them).

    text_encoder.bin  every tensor as bf16 (the checkpoints' own values), each 4096-byte aligned, in the order the
                    engine streams them from the disk: the embedding table first, row-major [262144, 3840], of which
                    the engine reads a prompt's rows; then Gemma's 48 layers, each one contiguous range in the order
                    its tensors are used (the final norm after layer 47); then the video connector: its projection's
                    bias, the registers, the projection's weight, the 8 blocks; then the audio connector the same way.
                    A Linear's weight packed for the CPU GEMM (below), norms, biases, registers and layer scalars as
                    they are.
    tokenizer.json  the LTX-2.5 tokenizer (Gemma 4's, tokenizer/tokenizer.json)
    bundle.json     its "text" entry: the file, each tensor's offset, stored shape and layout, the sizes and
                    constants, Gemma's RoPE frequencies, and how the pipeline turns a prompt into ids. The entry is
                    replaced, the rest of the file is kept (re-read just before it is written); the file is created as
                    {"text": ...} if there is none.

--delete-sources deletes each source shard (text_encoder\model-*.safetensors, connectors\diffusion_pytorch_model-*)
as soon as every tensor of it that text_encoder.bin holds has been written and read back equal, so the export needs
about one shard of extra space (~6 GB at the peak) instead of a second copy of the weights (30 GB). The shard's other
tensors (the text encoder's vision and audio embedders) go with it.

A packed Linear ("layout": "panel64", export_moss_text.pack): the weight W [out, in] ("shape" is PyTorch's [out, in])
in groups of 64 outputs, the last one narrower when out % 64 != 0 (out is a multiple of 16), each group
[in / 2][width][2]: W[o, i] at (o // 64) * 64 * in + (i // 2) * width * 2 + (o % 64) * 2 + i % 2. A group is a
contiguous range, so the engine streams the projections a part of their groups at a time. "rows" is a plain row-major
table, "plain" a tensor as PyTorch holds it.

The RoPE frequencies of Gemma's layers are the encoder's own fp32 values: with torch installed they are computed as
transformers computes them (torch's fp32 pow); without it with numpy's fp32 pow, which gives two of the 192 an ulp
apart. The connectors' (fp64, then fp32) the engine computes itself.

How the prompt becomes ids (Lightricks' LTXGemmaTokenizer, ltx-core text_encoders/gemma/tokenizer.py; ComfyUI's
LTX-2 tokenizer adds <bos> too): prompt.strip(); the tokenizer's ids (it adds no special tokens), cut at 1024;
<bos> (2) prepended when it is not the first id; cut to 1024; left-padded to 1024 with <pad> (mask 0; the connectors
put their registers in those rows). The engine's tokenizer adds no special tokens either, so the entry's template
"<bos>{prompt}" with "trim" gives the same ids: <bos> and the trimmed prompt's tokens, cut to max_tokens. An empty
prompt is [<bos>]. (diffusers' LTX2Pipeline tokenizes with add_special_tokens=True, which gives no <bos> with the
shipped tokenizer under transformers 5: its post-processor adds none and add_bos_token is unset. The model was
trained with it.)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import export_moss_text as XM  # noqa: E402  (pack: the same GEMM layout)

ALIGN = XM.ALIGN
GROUP = XM.GROUP
GEMMA = "model.language_model."                      # the text encoder's keys
GEMMA_INDEX = "language_model."                      # the names in the index
MAX_TOKENS = 1024
TEMPLATE = "<bos>{prompt}"
BOS = "<bos>"
PROJ_PART_GROUPS = 16                                # a projection streams 16 groups (1024 outputs) at a time


def gemma_config(path: Path) -> dict:
    """Gemma 4's text sizes and constants from text_encoder/config.json, checked against what the engine runs."""
    c = json.loads(path.read_text(encoding="utf-8"))
    t = c["text_config"]
    types = t["layer_types"]
    rope = t["rope_parameters"]
    full, sliding = rope["full_attention"], rope["sliding_attention"]
    if (c.get("model_type") != "gemma4_unified" or t.get("attention_bias") or not t.get("attention_k_eq_v")
            or t["hidden_activation"] != "gelu_pytorch_tanh" or t.get("enable_moe_block")
            or t.get("num_kv_shared_layers") or t.get("hidden_size_per_layer_input")
            or t.get("use_double_wide_mlp") or t.get("use_bidirectional_attention") == "all"
            or set(types) != {"sliding_attention", "full_attention"} or len(types) != t["num_hidden_layers"]
            or sliding.get("rope_type", "default") != "default" or full.get("rope_type") != "proportional"
            or full.get("factor", 1.0) != 1.0):
        raise SystemExit(f"{path}: not the Gemma 4 text model this export knows")
    return {"layers": t["num_hidden_layers"], "dim": t["hidden_size"], "ffn": t["intermediate_size"],
            "vocab": t["vocab_size"], "heads": t["num_attention_heads"], "eps": t["rms_norm_eps"],
            "layer_types": types, "sliding_window": t["sliding_window"],
            "sliding": {"head_dim": t["head_dim"], "kv_heads": t["num_key_value_heads"],
                        "theta": float(sliding["rope_theta"])},
            # k_eq_v: the value is the key projection's output before k_norm; proportional RoPE on the first pairs
            "full": {"head_dim": t["global_head_dim"], "kv_heads": t["num_global_key_value_heads"], "k_eq_v": True,
                     "theta": float(full["rope_theta"]),
                     "partial_rotary_factor": float(full.get("partial_rotary_factor", 1.0))},
            "pad_id": t["pad_token_id"], "bos_id": t["bos_token_id"],
            # ids the encoder embeds as <pad> (its multimodal placeholders)
            "placeholder_ids": sorted({c["image_token_id"], c["video_token_id"], c["audio_token_id"]})}


def connectors_config(path: Path, source_dim: int, states: int) -> dict:
    """LTX2TextConnectors' sizes from connectors/config.json (LTX-2.3 / 2.5: per-modality projections)."""
    c = json.loads(path.read_text(encoding="utf-8"))
    if (c.get("_class_name") != "LTX2TextConnectors" or not c.get("per_modality_projections")
            or not c.get("proj_bias") or c.get("rope_type") != "split" or c.get("causal_temporal_positioning")
            or c["caption_channels"] != source_dim or c["text_proj_in_factor"] != states):
        raise SystemExit(f"{path}: not the LTX2TextConnectors this export knows")

    def side(k: str, dim: int) -> dict:
        heads, hd = c[f"{k}_connector_num_attention_heads"], c[f"{k}_connector_attention_head_dim"]
        if heads * hd != dim or not c[f"{k}_gated_attn"] or not c[f"{k}_connector_num_learnable_registers"]:
            raise SystemExit(f"{path}: the {k} connector is not the one this export knows")
        return {"dim": dim, "heads": heads, "head_dim": hd, "blocks": c[f"{k}_connector_num_layers"],
                "ffn": 4 * dim, "registers": c[f"{k}_connector_num_learnable_registers"],
                # per_token_rms_norm(states) * sqrt(dim / caption_channels) into the projection
                "scale": math.sqrt(dim / c["caption_channels"])}

    return {"states": states, "source_dim": source_dim, "eps": 1e-6,
            "rope_theta": float(c["rope_theta"]), "rope_base_seq_len": c["connector_rope_base_seq_len"],
            "video": side("video", c["video_hidden_dim"]), "audio": side("audio", c["audio_hidden_dim"])}


def bf16_value(x: float) -> float:
    """x rounded to bf16 (nearest even), as a float."""
    b = XM.bf16_bits(np.float32([x]))
    return float((b.astype(np.uint32) << 16).view(np.float32)[0])


def gemma_inv_freq(theta: float, head_dim: int, pairs: int) -> tuple[list[float], str]:
    """The rotated pairs' inverse frequencies 1 / theta^(2i / head_dim), i < pairs, in fp32 as transformers computes
    them (Gemma4UnifiedTextRotaryEmbedding, the default and the proportional rope init)."""
    try:
        import torch
        inv = 1.0 / (theta ** (torch.arange(0, 2 * pairs, 2, dtype=torch.int64).to(torch.float) / head_dim))
        return [float(v) for v in inv.numpy().astype(np.float32)], "torch"
    except ImportError:
        e = np.arange(0, 2 * pairs, 2).astype(np.float32) / np.float32(head_dim)
        inv = np.float32(1) / (np.float32(theta) ** e)
        return [float(v) for v in inv.astype(np.float32)], "numpy"


def gemma_specs(c: dict) -> list[tuple[str, list[int], str]]:
    """Gemma's tensors in file order: (name without the prefix, PyTorch's shape, layout)."""
    d, f, h = c["dim"], c["ffn"], c["heads"]
    s = [("embed_tokens.weight", [c["vocab"], d], "rows")]
    for i, kind in enumerate(c["layer_types"]):
        p = f"layers.{i}."
        a = c["full"] if kind == "full_attention" else c["sliding"]
        hd, kvd = a["head_dim"], a["kv_heads"] * a["head_dim"]
        s += [(p + "input_layernorm.weight", [d], "plain"),
              (p + "self_attn.q_proj.weight", [h * hd, d], "panel64"),
              (p + "self_attn.k_proj.weight", [kvd, d], "panel64")]
        if kind != "full_attention":
            s.append((p + "self_attn.v_proj.weight", [kvd, d], "panel64"))
        s += [(p + "self_attn.q_norm.weight", [hd], "plain"),
              (p + "self_attn.k_norm.weight", [hd], "plain"),
              (p + "self_attn.o_proj.weight", [d, h * hd], "panel64"),
              (p + "post_attention_layernorm.weight", [d], "plain"),
              (p + "pre_feedforward_layernorm.weight", [d], "plain"),
              (p + "mlp.gate_proj.weight", [f, d], "panel64"),
              (p + "mlp.up_proj.weight", [f, d], "panel64"),
              (p + "mlp.down_proj.weight", [d, f], "panel64"),
              (p + "post_feedforward_layernorm.weight", [d], "plain"),
              (p + "layer_scalar", [1], "plain")]
    return s + [("norm.weight", [d], "plain")]


def connector_specs(c: dict, side: str) -> list[tuple[str, list[int], str]]:
    """One connector's tensors in file order: (name, PyTorch's shape, layout)."""
    s = c[side]
    d, f, h, k = s["dim"], s["ffn"], s["heads"], c["states"] * c["source_dim"]
    out = [(f"{side}_text_proj_in.bias", [d], "plain"),
           (f"{side}_connector.learnable_registers", [s["registers"], d], "plain"),
           (f"{side}_text_proj_in.weight", [d, k], "panel64")]
    for b in range(s["blocks"]):
        p = f"{side}_connector.transformer_blocks.{b}."
        out += [(p + "attn1.to_gate_logits.weight", [h, d], "panel64"), (p + "attn1.to_gate_logits.bias", [h], "plain"),
                (p + "attn1.to_q.weight", [d, d], "panel64"), (p + "attn1.to_q.bias", [d], "plain"),
                (p + "attn1.to_k.weight", [d, d], "panel64"), (p + "attn1.to_k.bias", [d], "plain"),
                (p + "attn1.to_v.weight", [d, d], "panel64"), (p + "attn1.to_v.bias", [d], "plain"),
                (p + "attn1.norm_q.weight", [d], "plain"), (p + "attn1.norm_k.weight", [d], "plain"),
                (p + "attn1.to_out.0.weight", [d, d], "panel64"), (p + "attn1.to_out.0.bias", [d], "plain"),
                (p + "ff.net.0.proj.weight", [f, d], "panel64"), (p + "ff.net.0.proj.bias", [f], "plain"),
                (p + "ff.net.2.weight", [d, f], "panel64"), (p + "ff.net.2.bias", [d], "plain")]
    return out


class Shards:
    """A sharded safetensors folder read with plain file reads (no memory maps, so that a finished shard can be
    deleted at once): every tensor's file, dtype, shape and byte range."""

    def __init__(self, folder: Path, index_name: str):
        wm = json.loads((folder / index_name).read_text(encoding="utf-8"))["weight_map"]
        self.folder, self.where = folder, {}
        for f in sorted(set(wm.values())):
            with open(folder / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            for name, meta in hdr.items():
                if name != "__metadata__":
                    a, b = meta["data_offsets"]
                    self.where[name] = (f, meta["dtype"], meta["shape"], 8 + n + a, b - a)

    def bits(self, name: str) -> np.ndarray:
        """A tensor's bf16 bits."""
        f, dtype, shape, at, size = self.where[name]
        if dtype != "BF16":
            raise SystemExit(f"{name} is {dtype}, not BF16")
        with open(self.folder / f, "rb") as fh:
            fh.seek(at)
            a = np.frombuffer(fh.read(size), np.uint16)
        if a.size * 2 != size:
            raise SystemExit(f"cannot read {name} from {f}")
        return a.reshape(shape)


def unpack(p: np.ndarray, out: int, inp: int) -> np.ndarray:
    """pack's inverse: the [out, in] weight of a panel64 tensor."""
    full = out // GROUP * GROUP
    parts = []
    if full:
        parts.append(p[:full * inp].reshape(full // GROUP, inp // 2, GROUP, 2).transpose(0, 2, 1, 3).reshape(full, inp))
    if full < out:
        parts.append(p[full * inp:].reshape(inp // 2, out - full, 2).transpose(1, 0, 2).reshape(out - full, inp))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def spot_check(p: np.ndarray, w: np.ndarray, rng: np.random.Generator) -> bool:
    """A few thousand elements of a packed weight at the documented formula's index."""
    out, inp = w.shape
    o, i = rng.integers(0, out, 4096), rng.integers(0, inp, 4096)
    width = np.minimum(GROUP, out - o // GROUP * GROUP)
    at = (o // GROUP) * GROUP * inp + (i // 2) * width * 2 + (o % GROUP) * 2 + i % 2
    return bool(np.array_equal(p[at], w[o, i]))


def write_text(path: Path, parts: list, delete: bool) -> dict:
    """text_encoder.bin from parts [(Shards, key prefix, index prefix, specs)]: each tensor written, read back and
    compared; with delete, a shard is deleted once its last tensor in text_encoder.bin is. Returns the tensor index."""
    # The tensors still to be written of each shard
    left = {}
    for st, src, _, specs in parts:
        missing = [src + name for name, _, _ in specs if src + name not in st.where]
        if missing:
            raise SystemExit(f"missing {missing[:5]}")
        for name, _, _ in specs:
            left.setdefault((id(st), st.where[src + name][0]), set()).add(src + name)
    count = {k: len(v) for k, v in left.items()}
    index, off = {}, 0
    rng = np.random.default_rng(0)
    with open(path, "wb") as f, open(path, "rb") as back:
        for st, src, dst, specs in parts:
            for name, shape, layout in specs:
                w = st.bits(src + name)
                if list(w.shape) != shape:
                    raise SystemExit(f"{src + name}: shape {list(w.shape)}, expected {shape}")
                f.write(b"\0" * (-off % ALIGN))
                off += -off % ALIGN
                data = XM.pack(w) if layout == "panel64" else np.ascontiguousarray(w).reshape(-1)
                data.tofile(f)
                f.flush()
                # Read back and compare: unpacked to the checkpoint's own [out, in], and at the layout's formula
                back.seek(off)
                got = np.frombuffer(back.read(data.nbytes), np.uint16)
                same = got.size == w.size and (
                    np.array_equal(unpack(got, *shape), w) and spot_check(got, w, rng) if layout == "panel64"
                    else np.array_equal(got, w.reshape(-1)))
                if not same:
                    raise SystemExit(f"{src + name}: text_encoder.bin does not read back equal")
                index[dst + name] = {"offset": off, "shape": shape, "layout": layout}
                off += data.nbytes
                del w, data, got
                # A shard all of whose tensors are in text_encoder.bin
                key = (id(st), st.where[src + name][0])
                left[key].discard(src + name)
                if not left[key]:
                    shard = st.folder / key[1]
                    print(f"  {shard.parent.name}\\{shard.name}: its {count[key]} tensors written and read back; "
                          f"text_encoder.bin {off / 2**30:.2f} GiB", flush=True)
                    if delete:
                        gc.collect()
                        shard.unlink()
                        print(f"    deleted {shard}", flush=True)
    return index


def tokenizer_check(tokenizer: Path, bos_id: int) -> None:
    """<bos> is the added special token bos_id; with the tokenizers package also the template's ids: <bos> then the
    prompt's (no other special tokens added), as LTXGemmaTokenizer gives them."""
    tok = json.loads(tokenizer.read_text(encoding="utf-8"))
    added = {t["content"]: (t["id"], t.get("special")) for t in tok["added_tokens"]}
    if added.get(BOS) != (bos_id, True):
        raise SystemExit(f"{tokenizer}: {BOS} is not the special token {bos_id}")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("  (no tokenizers package: the tokenization is not checked)")
        return
    t = Tokenizer.from_file(str(tokenizer))
    text = "A red fox trots across a frozen creek at dawn, mist rising."
    plain = t.encode(text, add_special_tokens=False).ids
    if t.encode(BOS + text, add_special_tokens=False).ids != [bos_id] + plain or bos_id in plain:
        raise SystemExit(f"{tokenizer}: \"{BOS}\" + prompt does not give [{bos_id}] + the prompt's ids")
    if t.encode("", add_special_tokens=False).ids or t.encode(BOS, add_special_tokens=False).ids != [bos_id]:
        raise SystemExit(f"{tokenizer}: an empty prompt is not [{bos_id}]")


def build(ckpt: Path, bundle_dir: Path, max_tokens: int, delete: bool) -> list[str]:
    """Write text_encoder.bin and the tokenizer, and the "text" entry into bundle.json; returns the files."""
    gemma = gemma_config(ckpt / "text_encoder" / "config.json")
    conn = connectors_config(ckpt / "connectors" / "config.json", gemma["dim"], gemma["layers"] + 1)
    sl, fu = gemma["sliding"], gemma["full"]
    sl["inv_freq"], source = gemma_inv_freq(sl["theta"], sl["head_dim"], sl["head_dim"] // 2)
    fu["inv_freq"], _ = gemma_inv_freq(fu["theta"], fu["head_dim"], int(fu["partial_rotary_factor"] * fu["head_dim"] // 2))
    tokenizer = ckpt / "tokenizer" / "tokenizer.json"
    tokenizer_check(tokenizer, gemma["bos_id"])
    te = Shards(ckpt / "text_encoder", "model.safetensors.index.json")
    cn = Shards(ckpt / "connectors", "diffusion_pytorch_model.safetensors.index.json")
    g_specs = gemma_specs(gemma)
    c_specs = connector_specs(conn, "video") + connector_specs(conn, "audio")
    unknown = sorted(set(cn.where) - {n for n, _, _ in c_specs})
    if unknown:
        raise SystemExit(f"the connectors have tensors this export does not know: {unknown[:5]}")
    print(f"Gemma: {gemma['layers']} layers ({gemma['layer_types'].count('full_attention')} global), RoPE frequencies "
          f"from {source}; connectors: video {conn['video']['blocks']} x {conn['video']['dim']}, audio "
          f"{conn['audio']['blocks']} x {conn['audio']['dim']}", flush=True)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    files = ["text_encoder.bin"]
    dst = bundle_dir / "tokenizer.json"
    if not dst.is_file() or dst.read_bytes() != tokenizer.read_bytes():
        shutil.copyfile(tokenizer, dst)
        files.append("tokenizer.json")
    index = write_text(bundle_dir / "text_encoder.bin", [(te, GEMMA, GEMMA_INDEX, g_specs), (cn, "", "", c_specs)],
                       delete)
    text = {
        "file": "text_encoder.bin", "dtype": "bf16", "align": ALIGN,
        # layouts: "rows" (the embedding table), "panel64" (a Linear's weight packed for the GEMM, see the
        # docstring), "plain"; "shape" is PyTorch's
        "tensors": index,
        # Gemma 4 (ltx25_text.hpp): sliding layers (head_dim, kv_heads, RoPE on all pairs) and full ones (one
        # key / value head, the value = the key projection, RoPE on the inv_freq's pairs, the rest unrotated);
        # inv_freq: the rotated pairs' frequencies, fp32
        "gemma": gemma,
        # the embedding's scale as the bf16 encoder applies it: bf16(sqrt(dim)); attention without a scale
        "embed_scale": bf16_value(math.sqrt(gemma["dim"])), "attn_scale": 1.0,
        # the pipeline left-pads the prompt to pad_to rows: token t of n is at position pad_to - n + t
        "pad_to": max_tokens,
        "connectors": conn,
        # the contexts: rows (the prompt's then registers) x dim (video), audio_dim (audio)
        "rows": max_tokens, "dim": conn["video"]["dim"], "audio_dim": conn["audio"]["dim"],
        # the engine's text window: a longer prompt is cut to max_tokens ids (the <bos> included)
        "max_tokens": max_tokens,
        # tokenization (see the docstring): ids = encode(template with the trimmed prompt, no special tokens added),
        # cut to max_tokens
        "tokenizer": "tokenizer.json", "qwen_template": TEMPLATE, "trim": True,
    }
    BIO.update_bundle(bundle_dir, {"text": text})
    return files + ["bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True,
                   help="the LTX-2.5 diffusers folder (text_encoder, connectors, tokenizer)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="the pipeline's prompt length (its padding)")
    p.add_argument("--delete-sources", action="store_true",
                   help="delete each source shard once all of its tensors in text_encoder.bin are written and read "
                        "back")
    a = p.parse_args()
    ckpt, out = Path(a.checkpoint).resolve(), Path(a.bundle).resolve()
    for sub in ("text_encoder", "connectors"):
        if not list((ckpt / sub).glob("*.safetensors")):
            raise SystemExit(f"{ckpt / sub} has no safetensors")
    for name in build(ckpt, out, a.max_tokens, a.delete_sources):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""export_moss_text: MOSS-Image's text path for the engine's CPU encoder (diffusion/image/moss_text.hpp).

    python utilities\dit-chain\export_moss_text.py --checkpoint <MOSS-Image-SFT> --bundle <dir> [--merge]

The text path is the pipeline's (pipeline_moss_image.py: MOSSImagePipeline.encode_prompt, then
MOSSImageTransformer.forward's text_embedder): Qwen3.5-9B's text model (text_encoder/, transformers' Qwen3_5Model,
keys under language_model.; the vision tower is not used) over the chat-templated prompt, its last_hidden_state
after the final norm, then the transformer's text_embedder (transformer/, keys under text_embedder.) over those
states with the text tokens' RoPE; the context is text_embedder's output, one row per token.

    text_encoder.bin  every tensor as bf16 (the checkpoints' own values), each 4096-byte aligned: the embedding
                    table first, row-major [vocab, 4096], which the engine reads a row at a time; then the layers
                    and the text_embedder in the order they run, a Linear's weight packed for the CPU GEMM
                    (below), norms, biases and the rest as they are
    text.json       the bundle.json "text" entry: the file, each tensor's offset, stored shape and layout, both
                    models' sizes and constants, and how the pipeline turns a prompt into ids (--merge also puts it
                    into bundle.json, if there is one)
    tokenizer.json  the MOSS-Image tokenizer (Qwen3.5's)

A packed Linear ("layout": "panel64"): the weight W [out, in] ("shape" is PyTorch's [out, in]) in groups of 64
outputs, the last one narrower when out % 64 != 0 (out is a multiple of 16), each group [in / 2][width][2]:
W[o, i] at (o // 64) * 64 * in + (i // 2) * width * 2 + (o % 64) * 2 + i % 2. 64 bytes of a group are one
AVX-512 BF16 operand, 16 outputs times 2 consecutive inputs; a group's 64 outputs over all inputs are one stream.
"rows" is a plain row-major table, "plain" a tensor as PyTorch holds it.

How the pipeline tokenizes (encode_prompt): tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
add_generation_prompt=True, enable_thinking=True), i.e. the template below with the prompt trimmed (the chat
template's |trim), then the tokenizer with truncation at 4096 tokens; the template's special tokens are in the text
and no others are added (Qwen's tokenizer has no BOS). One prompt at a time, no padding: the context has a row per
token.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = 4096
GROUP = 64
QWEN_PREFIX = "language_model."
EMBEDDER_PREFIX = "text_embedder."
TEMPLATE = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
MAX_TOKENS = 4096


def qwen_config(path: Path) -> dict:
    """Qwen3.5's text sizes and constants from text_encoder/config.json, checked against what the encoder runs."""
    t = json.loads(path.read_text(encoding="utf-8"))["text_config"]
    rope = t["rope_parameters"]
    head_dim = t["head_dim"]
    rotary = int(head_dim * rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0)))
    kinds = set(t["layer_types"])
    if (not t.get("attn_output_gate") or t.get("attention_bias") or rope.get("rope_type", "default") != "default"
            or t["hidden_act"] != "silu" or not kinds <= {"linear_attention", "full_attention"}
            or t.get("mlp_only_layers") or len(t["layer_types"]) != t["num_hidden_layers"]):
        raise SystemExit("text_encoder/config.json: not the Qwen3.5 text model this export knows")
    return {"layers": t["num_hidden_layers"], "dim": t["hidden_size"], "ffn": t["intermediate_size"],
            "vocab": t["vocab_size"], "eps": t["rms_norm_eps"], "layer_types": t["layer_types"],
            # gated full attention: q_proj gives per head [query | gate]; RoPE on the first rotary_dim dims
            "heads": t["num_attention_heads"], "kv_heads": t["num_key_value_heads"], "head_dim": head_dim,
            "rotary_dim": rotary, "theta": float(rope["rope_theta"]),
            # Gated DeltaNet
            "linear_key_heads": t["linear_num_key_heads"], "linear_value_heads": t["linear_num_value_heads"],
            "linear_key_dim": t["linear_key_head_dim"], "linear_value_dim": t["linear_value_head_dim"],
            "conv_kernel": t["linear_conv_kernel_dim"]}


def embedder_config(path: Path) -> dict:
    """The text_embedder's sizes from transformer/config.json (MOSSImageTransformer: 2 _TextBlocks, _RoPE with
    head_dim / 8 bands per axis)."""
    c = json.loads(path.read_text(encoding="utf-8"))
    dim, heads = c["dim"], c["num_heads"]
    return {"blocks": 2, "source_dim": c["text_dim"], "dim": dim, "heads": heads, "head_dim": dim // heads,
            "ffn": c["ffn_dim"], "eps": 1e-6, "rope_bands": dim // heads // 8, "rope_base": float(c["rope_base"])}


def qwen_specs(c: dict) -> list[tuple[str, list[int], str]]:
    """Qwen3.5's tensors in file order: (name without "language_model.", PyTorch's shape, layout)."""
    d, f, hd = c["dim"], c["ffn"], c["head_dim"]
    kd = c["linear_key_heads"] * c["linear_key_dim"]
    vh = c["linear_value_heads"]
    vd = vh * c["linear_value_dim"]
    s = [("embed_tokens.weight", [c["vocab"], d], "rows")]
    for i, kind in enumerate(c["layer_types"]):
        p = f"layers.{i}."
        s.append((p + "input_layernorm.weight", [d], "plain"))
        if kind == "linear_attention":
            a = p + "linear_attn."
            s += [(a + "in_proj_qkv.weight", [2 * kd + vd, d], "panel64"),
                  (a + "in_proj_z.weight", [vd, d], "panel64"),
                  (a + "in_proj_b.weight", [vh, d], "panel64"),
                  (a + "in_proj_a.weight", [vh, d], "panel64"),
                  (a + "conv1d.weight", [2 * kd + vd, 1, c["conv_kernel"]], "plain"),
                  (a + "A_log", [vh], "plain"),
                  (a + "dt_bias", [vh], "plain"),
                  (a + "norm.weight", [c["linear_value_dim"]], "plain"),
                  (a + "out_proj.weight", [d, vd], "panel64")]
        else:
            a = p + "self_attn."
            s += [(a + "q_proj.weight", [2 * c["heads"] * hd, d], "panel64"),
                  (a + "k_proj.weight", [c["kv_heads"] * hd, d], "panel64"),
                  (a + "v_proj.weight", [c["kv_heads"] * hd, d], "panel64"),
                  (a + "q_norm.weight", [hd], "plain"),
                  (a + "k_norm.weight", [hd], "plain"),
                  (a + "o_proj.weight", [d, c["heads"] * hd], "panel64")]
        s += [(p + "post_attention_layernorm.weight", [d], "plain"),
              (p + "mlp.gate_proj.weight", [f, d], "panel64"),
              (p + "mlp.up_proj.weight", [f, d], "panel64"),
              (p + "mlp.down_proj.weight", [d, f], "panel64")]
    return s + [("norm.weight", [d], "plain")]


def embedder_specs(c: dict) -> list[tuple[str, list[int], str]]:
    """The text_embedder's tensors in file order: (name without "text_embedder.", PyTorch's shape, layout)."""
    d, f = c["dim"], c["ffn"]
    s = [("proj.weight", [d, c["source_dim"]], "panel64"), ("proj.bias", [d], "plain")]
    for b in range(c["blocks"]):
        p = f"blocks.{b}."
        s += [(p + "norm1.weight", [d], "plain"),
              (p + "qkv.weight", [3 * d, d], "panel64"), (p + "qkv.bias", [3 * d], "plain"),
              (p + "q_norm.weight", [c["head_dim"]], "plain"), (p + "k_norm.weight", [c["head_dim"]], "plain"),
              (p + "proj.weight", [d, d], "panel64"), (p + "proj.bias", [d], "plain"),
              (p + "norm2.weight", [d], "plain"),
              (p + "ffn_gate.weight", [f, d], "panel64"), (p + "ffn_gate.bias", [f], "plain"),
              (p + "ffn_up.weight", [f, d], "panel64"), (p + "ffn_up.bias", [f], "plain"),
              (p + "ffn_down.weight", [d, f], "panel64"), (p + "ffn_down.bias", [d], "plain")]
    return s


def bf16_bits(w: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits, rounded to nearest even (exact for values that were bf16)."""
    u = np.ascontiguousarray(w, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16).astype(np.uint16)


def raw(st: SafeTensors, name: str) -> np.ndarray:
    """A tensor's bf16 bits, memory-mapped (another dtype is read and rounded to bf16)."""
    f, meta = st._where[name]
    if meta["dtype"] != "BF16":
        print(f"  {name} is {meta['dtype']}: rounded to bf16", flush=True)
        return bf16_bits(st.get(name))
    mm, base = st._maps[f]
    a, b = meta["data_offsets"]
    return np.asarray(mm[base + a:base + b]).view(np.uint16).reshape(meta["shape"])


def pack(w: np.ndarray) -> np.ndarray:
    """A Linear's weight [out, in] in the GEMM's layout: groups of 64 outputs (the last one narrower), each
    [in / 2][width][2]."""
    out, inp = w.shape
    if out % 16 or inp % 2:
        raise SystemExit(f"a Linear of {out} x {inp} cannot be packed (out % 16, in % 2)")
    full = out // GROUP * GROUP
    parts = []
    if full:
        g = w[:full].reshape(full // GROUP, GROUP, inp // 2, 2).transpose(0, 2, 1, 3)
        parts.append(np.ascontiguousarray(g).reshape(-1))
    if full < out:
        g = w[full:].reshape(out - full, inp // 2, 2).transpose(1, 0, 2)
        parts.append(np.ascontiguousarray(g).reshape(-1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def write_text(path: Path, parts: list[tuple[SafeTensors, str, list]]) -> dict:
    """text_encoder.bin from (checkpoint, its key prefix, specs); returns the tensor index (names with the prefix)."""
    index, off = {}, 0
    with open(path, "wb") as f:
        for st, prefix, specs in parts:
            have = {k[len(prefix):] for k in st.names() if k.startswith(prefix)}
            want = {name for name, _, _ in specs}
            if have != want:
                raise SystemExit(f"{prefix}: missing {sorted(want - have)[:5]}, unexpected {sorted(have - want)[:5]}")
            for name, shape, layout in specs:
                w = raw(st, prefix + name)
                if list(w.shape) != shape:
                    raise SystemExit(f"{prefix + name}: shape {list(w.shape)}, expected {shape}")
                f.write(b"\0" * (-off % ALIGN))
                off += -off % ALIGN
                if layout == "rows":                                   # the embedding table, 128 MB at a time
                    step = max(1, (128 << 20) // (w.shape[1] * 2))
                    for r in range(0, w.shape[0], step):
                        np.ascontiguousarray(w[r:r + step]).tofile(f)
                elif layout == "panel64":
                    pack(w).tofile(f)
                else:
                    np.ascontiguousarray(w).tofile(f)
                index[prefix + name] = {"offset": off, "shape": shape, "layout": layout}
                off += w.size * 2
                if layout == "rows" or "layers." in name and name.endswith("down_proj.weight"):
                    print(f"  {prefix + name}: {off / 2**30:.2f} GiB written", flush=True)
    return index


def build(ckpt: Path, bundle_dir: Path, merge: bool) -> list[str]:
    """Write text_encoder.bin, text.json and the tokenizer (and "text" into bundle.json with merge); returns the
    files."""
    qwen = qwen_config(ckpt / "text_encoder" / "config.json")
    emb = embedder_config(ckpt / "transformer" / "config.json")
    if emb["source_dim"] != qwen["dim"]:
        raise SystemExit(f"the text_embedder reads {emb['source_dim']} wide states, Qwen3.5 gives {qwen['dim']}")
    te = SafeTensors(ckpt / "text_encoder")
    dit = SafeTensors(ckpt / "transformer")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = write_text(bundle_dir / "text_encoder.bin", [(te, QWEN_PREFIX, qwen_specs(qwen)),
                                                         (dit, EMBEDDER_PREFIX, embedder_specs(emb))])
    shutil.copyfile(ckpt / "tokenizer" / "tokenizer.json", bundle_dir / "tokenizer.json")
    text = {
        "file": "text_encoder.bin", "dtype": "bf16", "align": ALIGN,
        # layouts: "rows" (the embedding table), "panel64" (a Linear's weight packed for the GEMM, see the
        # docstring), "plain"; "shape" is PyTorch's
        "tensors": index,
        "qwen": qwen, "embedder": emb,
        "dim": emb["dim"], "max_tokens": MAX_TOKENS,
        # tokenization (see the docstring): ids = encode(template with the trimmed prompt, no added special tokens)
        "tokenizer": "tokenizer.json", "template": TEMPLATE, "trim": True,
    }
    (bundle_dir / "text.json").write_text(json.dumps(text, indent=1), encoding="utf-8")
    files = ["text_encoder.bin", "text.json", "tokenizer.json"]
    if merge and (bundle_dir / "bundle.json").exists():
        BIO.update_bundle(bundle_dir, {"text": text})
        files.append("bundle.json")
    return files


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, help="MOSS-Image's directory (text_encoder, transformer, tokenizer)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--merge", action="store_true", help="also add the entry to the directory's bundle.json as \"text\"")
    a = p.parse_args()
    ckpt, out = Path(a.checkpoint).resolve(), Path(a.bundle).resolve()
    for sub in ("text_encoder", "transformer"):
        if not list((ckpt / sub).glob("*.safetensors")):
            raise SystemExit(f"{ckpt / sub} has no safetensors")
    for name in build(ckpt, out, a.merge):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

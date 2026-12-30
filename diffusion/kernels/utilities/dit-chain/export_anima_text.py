r"""export_anima_text: Anima's text path for the engine's CPU encoder (diffusion/image/anima_text.hpp), added to a
bundle export_anima_bundle.py wrote.

    python utilities\dit-chain\export_anima_text.py --checkpoint <Anima split_files> --bundle <dir>
        --qwen-tokenizer <Qwen3 tokenizer.json> --t5-tokenizer <T5 tokenizer.json>

The text path is ComfyUI's: Qwen3-0.6B (text_encoders/, keys under model.) over the prompt's Qwen tokens, its last
hidden state after the final norm, then the transformer's LLM adapter (diffusion_models/, keys under
model.diffusion_model.llm_adapter., anima-base's under net.llm_adapter.) over the prompt's T5 tokens with cross
attention to those states; the context is the adapter's output, one row per T5 token, then zero rows.

    text_encoder.bin     every tensor of both as bf16 (the checkpoints' own values), each 64-byte aligned; a
                         Linear's weight transposed to [in, out], the embedding tables, norms and biases as they are
    bundle.json "text"   the file, each tensor's offset and stored shape, both models' sizes and constants, and how
                         ComfyUI turns a prompt into the two id lists
    tokenizer.json       the Qwen tokenizer (Qwen3's, the same vocabulary and merges as ComfyUI's qwen25_tokenizer)
    tokenizer_t5.json    the T5 tokenizer (T5's sentencepiece vocabulary, t5xxl's)

How ComfyUI tokenizes (comfy/text_encoders/anima.py, sd1_clip.SDTokenizer), for a prompt without weight syntax:
Qwen: the prompt as it is, no special tokens, no template, no limit; an empty list becomes [151643] (min_length 1,
pad <|endoftext|>). T5: the prompt's tokens without special tokens, then </s> (1), no limit. ComfyUI parses
"(text:1.2)" / "(text)" weights and the escapes \( \) first (both tokenizers see the text without them, each
weighted segment tokenized on its own) and scales the adapter's output rows by the T5 weights; the engine's prompts
have weight 1. Run this after export_anima_bundle.py (it reads the bundle's "context"); either can run again later,
each keeps the other's entries of bundle.json.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = 64
QWEN_PREFIX = "model."
# the Turbo / aesthetic files' prefix, then anima-base's (its file keeps the training prefix net.)
ADAPTER_PREFIXES = ("model.diffusion_model.llm_adapter.", "net.llm_adapter.")

# comfy/text_encoders/llama.py Qwen3_06BConfig (layer "last": the final norm is applied)
QWEN = {"layers": 28, "dim": 1024, "heads": 16, "kv_heads": 8, "head_dim": 128, "ffn": 3072, "vocab": 151936,
        "theta": 1000000.0, "eps": 1e-6, "final_norm": True, "causal": True}
# comfy/ldm/anima/model.py LLMAdapter: 16 heads of 64, RMSNorm everywhere, RoPE theta 10000, no masks
ADAPTER = {"layers": 6, "dim": 1024, "source_dim": 1024, "heads": 16, "kv_heads": 16, "head_dim": 64, "ffn": 4096,
           "vocab": 32128, "theta": 10000.0, "eps": 1e-6}


def qwen_specs(c: dict) -> list[tuple[str, list[int], bool]]:
    """Qwen3's tensors in file order: (name without "model.", PyTorch's shape, is a Linear's weight)."""
    d, hd = c["dim"], c["head_dim"]
    s = [("embed_tokens.weight", [c["vocab"], d], False)]
    for i in range(c["layers"]):
        p = f"layers.{i}."
        s += [(p + "input_layernorm.weight", [d], False),
              (p + "self_attn.q_proj.weight", [c["heads"] * hd, d], True),
              (p + "self_attn.k_proj.weight", [c["kv_heads"] * hd, d], True),
              (p + "self_attn.v_proj.weight", [c["kv_heads"] * hd, d], True),
              (p + "self_attn.o_proj.weight", [d, c["heads"] * hd], True),
              (p + "self_attn.q_norm.weight", [hd], False),
              (p + "self_attn.k_norm.weight", [hd], False),
              (p + "post_attention_layernorm.weight", [d], False),
              (p + "mlp.gate_proj.weight", [c["ffn"], d], True),
              (p + "mlp.up_proj.weight", [c["ffn"], d], True),
              (p + "mlp.down_proj.weight", [d, c["ffn"]], True)]
    return s + [("norm.weight", [d], False)]


def adapter_specs(c: dict) -> list[tuple[str, list[int], bool]]:
    """The LLM adapter's tensors in file order: (name without its prefix, PyTorch's shape, is a Linear's weight)."""
    d, hd, inner = c["dim"], c["head_dim"], c["heads"] * c["head_dim"]
    s = [("embed.weight", [c["vocab"], d], False)]
    for b in range(c["layers"]):
        p = f"blocks.{b}."
        for att, norm, src in (("self_attn", "norm_self_attn", d), ("cross_attn", "norm_cross_attn", c["source_dim"])):
            s += [(p + norm + ".weight", [d], False),
                  (p + att + ".q_proj.weight", [inner, d], True),
                  (p + att + ".k_proj.weight", [inner, src], True),
                  (p + att + ".v_proj.weight", [inner, src], True),
                  (p + att + ".o_proj.weight", [d, inner], True),
                  (p + att + ".q_norm.weight", [hd], False),
                  (p + att + ".k_norm.weight", [hd], False)]
        s += [(p + "norm_mlp.weight", [d], False),
              (p + "mlp.0.weight", [c["ffn"], d], True), (p + "mlp.0.bias", [c["ffn"]], False),
              (p + "mlp.2.weight", [d, c["ffn"]], True), (p + "mlp.2.bias", [d], False)]
    return s + [("out_proj.weight", [d, d], True), ("out_proj.bias", [d], False), ("norm.weight", [d], False)]


def bf16_bits(w: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits, rounded to nearest even (exact for values that were bf16)."""
    u = np.ascontiguousarray(w, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16).astype(np.uint16)


def write_text(path: Path, parts: list[tuple[SafeTensors, str, str, list]]) -> dict:
    """text_encoder.bin from (checkpoint, its key prefix, the file's name prefix, specs); returns the tensor index."""
    index, off = {}, 0
    with open(path, "wb") as f:
        for st, src_prefix, prefix, specs in parts:
            have = {k[len(src_prefix):] for k in st.names() if k.startswith(src_prefix)}
            want = {name for name, _, _ in specs}
            if have != want:
                raise SystemExit(f"{src_prefix}: missing {sorted(want - have)[:5]}, unexpected {sorted(have - want)[:5]}")
            for name, shape, linear in specs:
                dtype = st._where[src_prefix + name][1]["dtype"]
                w = st.get(src_prefix + name)
                if list(w.shape) != shape:
                    raise SystemExit(f"{src_prefix + name}: shape {list(w.shape)}, expected {shape}")
                if dtype != "BF16":
                    print(f"  {src_prefix + name} is {dtype}: rounded to bf16", flush=True)
                if linear:
                    w = w.T                                            # [in, out]
                bits = bf16_bits(w)
                f.write(b"\0" * (-off % ALIGN))
                off += -off % ALIGN
                bits.tofile(f)
                index[prefix + name] = {"offset": off, "shape": list(bits.shape), "transposed": linear}
                off += bits.size * 2
    return index


def build(ckpt: Path, bundle_dir: Path, qwen_tokenizer: Path, t5_tokenizer: Path) -> list[str]:
    """Write text_encoder.bin and the tokenizers, add "text" to bundle.json; returns the files written."""
    context = BIO.read_bundle(bundle_dir)["context"]
    rows, dim = context["rows"], context["dim"]
    if dim != ADAPTER["dim"]:
        raise SystemExit(f"the bundle's context is {dim} wide, the adapter's output {ADAPTER['dim']}")
    te = SafeTensors(ckpt / "text_encoders")
    dit = SafeTensors(ckpt / "diffusion_models")
    adapter_prefix = next((p for p in ADAPTER_PREFIXES if any(k.startswith(p) for k in dit.names())), ADAPTER_PREFIXES[0])
    index = write_text(bundle_dir / "text_encoder.bin", [(te, QWEN_PREFIX, "qwen3.", qwen_specs(QWEN)),
                                                         (dit, adapter_prefix, "llm_adapter.", adapter_specs(ADAPTER))])
    shutil.copyfile(qwen_tokenizer, bundle_dir / "tokenizer.json")
    shutil.copyfile(t5_tokenizer, bundle_dir / "tokenizer_t5.json")
    text = {
        "file": "text_encoder.bin", "dtype": "bf16", "align": ALIGN,
        # a Linear's weight is stored transposed: "shape" [in, out], "transposed" true
        "tensors": index,
        "qwen": QWEN, "adapter": ADAPTER,
        "rows": rows, "dim": dim,
        # tokenization (see the docstring): ids = encode(template with the prompt, no special tokens) + [eos if >= 0];
        # an empty Qwen list becomes [qwen_empty]
        "qwen_tokenizer": "tokenizer.json", "t5_tokenizer": "tokenizer_t5.json",
        "qwen_template": "{prompt}", "t5_template": "{prompt}",
        "qwen_eos": -1, "t5_eos": 1, "qwen_empty": 151643,
    }
    BIO.update_bundle(bundle_dir, {"text": text})
    return ["text_encoder.bin", "tokenizer.json", "tokenizer_t5.json", "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, help="Anima's split_files directory (text_encoders, diffusion_models)")
    p.add_argument("--bundle", required=True, help="the bundle directory export_anima_bundle.py wrote")
    p.add_argument("--qwen-tokenizer", required=True, help="Qwen3's tokenizer.json (Qwen/Qwen3-0.6B)")
    p.add_argument("--t5-tokenizer", required=True, help="T5's tokenizer.json (google-t5/t5-small or ComfyUI's t5_tokenizer)")
    a = p.parse_args()
    ckpt, out = Path(a.checkpoint).resolve(), Path(a.bundle).resolve()
    for sub in ("text_encoders", "diffusion_models"):
        if not list((ckpt / sub).glob("*.safetensors")):
            raise SystemExit(f"{ckpt / sub} has no safetensors")
    if not (out / "bundle.json").exists():
        raise SystemExit(f"{out} has no bundle.json: run export_anima_bundle.py first")
    for name in build(ckpt, out, Path(a.qwen_tokenizer), Path(a.t5_tokenizer)):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

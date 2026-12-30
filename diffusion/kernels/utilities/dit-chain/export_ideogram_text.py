r"""export_ideogram_text: Ideogram 4.6's text path for the engine's CPU encoder (diffusion/image/ideogram_text.hpp).

    python utilities\dit-chain\export_ideogram_text.py --text-encoder <Qwen3-VL-8B text_encoder>
        --tokenizer <tokenizer.json> --dit <Ideogram 4.6 transformer .safetensors> --bundle <dir> [--max-tokens 512]

The text path is the pipeline's (pipeline_ideogram4_6.py: Ideogram46Pipeline.encode_prompt, then
Ideogram46Transformer2DModel.forward up to its first block): Qwen3-VL-8B-Instruct's language model (the
text_encoder, transformers' Qwen3VLModel, keys under [model.]language_model.; the vision tower is not used) over the
chat-templated prompt; hidden_states[i + 1], the residual stream after layer i (before the final norm, which is not
used), for the 13 layers i of QWEN3_VL_ACTIVATION_LAYERS, stacked [n, 4096, 13] (feature d * 13 + tap); then the
transformer's llm_cond_norm and llm_cond_proj, plus the text role's indicator rows (row 0 of embed_image_indicator
and of reference_latent_indicator). Any bf16 Qwen3-VL-8B checkpoint serves (Qwen-Image-2.1's text_encoder is one),
and any Ideogram 4.6 transformer file with these tensors (ComfyUI's single file, TurboTime merged or not).

    text_encoder.bin  every tensor as bf16 (the checkpoints' own values), each 4096-byte aligned: the embedding
                    table first, row-major [vocab, 4096], which the engine reads a row at a time; then the layers up
                    to the last tap in the order they run, then the transformer's text tensors; a Linear's weight
                    packed for the CPU GEMM (below), norms, biases and the indicators as they are
    tokenizer.json  Qwen3-VL's tokenizer
    bundle.json     its "text" entry: the file, each tensor's offset, stored shape and layout, the sizes and
                    constants, and how the pipeline turns a prompt into ids. The entry's keys are added or replaced,
                    its other keys (export_ideogram_bundle.py's) and the rest of the file are kept; the file is
                    created as {"text": ...} if there is none.

A packed Linear ("layout": "panel64", export_moss_text.pack): the weight W [out, in] ("shape" is PyTorch's
[out, in]) in groups of 64 outputs, the last one narrower when out % 64 != 0 (out is a multiple of 16), each group
[in / 2][width][2]: W[o, i] at (o // 64) * 64 * in + (i // 2) * width * 2 + (o % 64) * 2 + i % 2. "rows" is a plain
row-major table, "plain" a tensor as PyTorch holds it.

How the pipeline tokenizes (encode_prompt): f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n" (the
prompt as given, no trim), tokenizer(text, add_special_tokens=False); more than max_sequence_length (2048) tokens is
an error there, the engine cuts the prompt to max_tokens. The special tokens split the text, so the ids are those of
prompt_prefix + prompt followed by suffix_ids (checked here with the tokenizer). With reference images (an edit) the
user turn goes on with the images and the assistant turn is left out: edit_suffix_ids instead. One prompt at a time,
no padding: a row per token.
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
import export_moss_text as XM  # noqa: E402  (pack, raw: the same GEMM layout)
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = XM.ALIGN
# the language model's keys: Qwen3VLForConditionalGeneration's, Qwen3VLModel's, a text-only Qwen3's
QWEN_PREFIXES = ("model.language_model.", "language_model.", "model.")
QWEN_INDEX = "language_model."                       # the names in the index
TAPS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)   # pipeline_ideogram4_6.QWEN3_VL_ACTIVATION_LAYERS
FEATURE_EPS = 1e-6                                   # llm_cond_norm's
PROMPT_PREFIX = "<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
EDIT_SUFFIX = "<|im_end|>\n"
MAX_TOKENS = 512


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
            or theta is None or (section is not None and sum(section) != head_dim // 2)
            or t["num_hidden_layers"] <= max(TAPS)):
        raise SystemExit(f"{path}: not the Qwen3-VL text model this export knows")
    return {"layers": t["num_hidden_layers"], "dim": t["hidden_size"], "ffn": t["intermediate_size"],
            "vocab": t["vocab_size"], "heads": t["num_attention_heads"], "kv_heads": t["num_key_value_heads"],
            "head_dim": head_dim, "theta": float(theta), "eps": t["rms_norm_eps"]}


def qwen_specs(c: dict) -> list[tuple[str, list[int], str]]:
    """The language model's tensors in file order, up to the last tap: (name without the prefix, PyTorch's shape,
    layout)."""
    d, f, hd = c["dim"], c["ffn"], c["head_dim"]
    qd, kvd = c["heads"] * hd, c["kv_heads"] * hd
    s = [("embed_tokens.weight", [c["vocab"], d], "rows")]
    for i in range(max(TAPS) + 1):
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


def head_specs(dim: int, features: int) -> list[tuple[str, list[int], str]]:
    """The transformer's tensors of the text rows, in file order."""
    return [("llm_cond_norm.weight", [features], "plain"),
            ("llm_cond_proj.weight", [dim, features], "panel64"),
            ("llm_cond_proj.bias", [dim], "plain"),
            ("embed_image_indicator.weight", [2, dim], "plain"),
            ("reference_latent_indicator.weight", [2, dim], "plain")]


def qwen_prefix(st: SafeTensors) -> str:
    """The language model's key prefix in the text encoder's checkpoint."""
    names = set(st.names())
    for p in QWEN_PREFIXES:
        if p + "embed_tokens.weight" in names and p + "layers.0.self_attn.q_proj.weight" in names:
            return p
    raise SystemExit("the text encoder has no Qwen3 language model (embed_tokens, layers.0.self_attn.q_proj)")


def dit_prefix(st: SafeTensors) -> str:
    """The transformer's key prefix (none in ComfyUI's and diffusers' files)."""
    found = [k[:-len("llm_cond_proj.weight")] for k in st.names() if k.endswith("llm_cond_proj.weight")]
    if len(found) != 1:
        raise SystemExit("the transformer file has no (or more than one) llm_cond_proj.weight")
    return found[0]


def write_text(path: Path, parts: list[tuple[SafeTensors, str, str, list]]) -> dict:
    """text_encoder.bin from (checkpoint, its key prefix, the index's prefix, specs); returns the tensor index."""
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
                if layout == "rows" or name.endswith("down_proj.weight") or name == "llm_cond_proj.weight":
                    print(f"  {dst + name}: {off / 2**30:.2f} GiB written", flush=True)
    return index


def prompt_ids(tokenizer: Path) -> tuple[list[int], list[int]]:
    """suffix_ids and edit_suffix_ids from the tokenizer: with the tokenizers package, the suffixes encoded and the
    pipeline's whole text checked against prefix + prompt, then the suffix; without it, the tokens looked up."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        tok = json.loads(tokenizer.read_text(encoding="utf-8"))
        ids = {t["content"]: t["id"] for t in tok["added_tokens"]} | tok["model"]["vocab"]
        nl = ids["Ċ"]                                            # "\n" in the byte-level vocabulary
        return ([ids["<|im_end|>"], nl, ids["<|im_start|>"], ids["assistant"], nl],
                [ids["<|im_end|>"], nl])
    t = Tokenizer.from_file(str(tokenizer))
    suffix = t.encode(SUFFIX, add_special_tokens=False).ids
    edit = t.encode(EDIT_SUFFIX, add_special_tokens=False).ids
    for p in ("A photo of a cat", " a lead space, a tail  ", "line\nbreak\n", "深夜 \"KEEP OUT\" \U0001f389"):
        whole = t.encode(PROMPT_PREFIX + p + SUFFIX, add_special_tokens=False).ids
        if whole != t.encode(PROMPT_PREFIX + p, add_special_tokens=False).ids + suffix:
            raise SystemExit(f"{tokenizer}: the suffix does not split from the prompt {p!r}")
    return suffix, edit


def build(text_encoder: Path, config: Path, tokenizer: Path, dit: Path, bundle_dir: Path, max_tokens: int) -> list[str]:
    """Write text_encoder.bin and the tokenizer, and the "text" entry into bundle.json; returns the files."""
    qwen = qwen_config(config)
    features = len(TAPS) * qwen["dim"]
    te = SafeTensors(text_encoder)
    tr = SafeTensors(dit)
    src_q, src_t = qwen_prefix(te), dit_prefix(tr)
    dim = XM.raw(tr, src_t + "llm_cond_proj.bias").shape[0]
    norm = XM.raw(tr, src_t + "llm_cond_norm.weight").shape
    if norm != (features,):
        raise SystemExit(f"llm_cond_norm reads {norm}, the taps give {features} features")
    q_specs = qwen_specs(qwen)
    unused = sorted({k[len(src_q):] for k in te.names() if k.startswith(src_q)} - {n for n, _, _ in q_specs})
    print(f"text encoder ({src_q}*): {len(q_specs)} tensors; not used: {unused[:4]}{' ...' if len(unused) > 4 else ''}")
    suffix, edit_suffix = prompt_ids(tokenizer)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = write_text(bundle_dir / "text_encoder.bin", [(te, src_q, QWEN_INDEX, q_specs),
                                                         (tr, src_t, "", head_specs(dim, features))])
    files = ["text_encoder.bin"]
    dst = bundle_dir / "tokenizer.json"
    if not dst.is_file() or dst.read_bytes() != tokenizer.read_bytes():
        shutil.copyfile(tokenizer, dst)
        files.append("tokenizer.json")
    text = {
        "file": "text_encoder.bin", "dtype": "bf16", "align": ALIGN,
        # layouts: "rows" (the embedding table), "panel64" (a Linear's weight packed for the GEMM, see the
        # docstring), "plain"; "shape" is PyTorch's
        "tensors": index,
        "qwen": qwen,
        # the residual stream after these layers, feature d * len(taps) + tap; llm_cond_norm's eps
        "features": {"taps": list(TAPS), "dim": features, "eps": FEATURE_EPS},
        "dim": dim, "max_tokens": max_tokens,
        # tokenization (see the docstring): ids = encode(prompt_prefix + prompt, no added special tokens), cut to
        # max_tokens - len(suffix_ids), then suffix_ids (edit_suffix_ids with reference images)
        "tokenizer": "tokenizer.json", "prompt_prefix": PROMPT_PREFIX, "suffix_ids": suffix,
        "edit_suffix_ids": edit_suffix,
    }
    # the bundle exporter's keys of the entry (its template) stay
    BIO.update_bundle(bundle_dir, {"text": BIO.read_bundle(bundle_dir).get("text", {}) | text})
    return files + ["bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--text-encoder", required=True,
                   help="Qwen3-VL-8B's text_encoder directory, or its .safetensors file (config.json beside it)")
    p.add_argument("--config", help="the text encoder's config.json (default: in or beside --text-encoder)")
    p.add_argument("--tokenizer", required=True, help="Qwen3-VL's tokenizer.json, or a directory holding it")
    p.add_argument("--dit", required=True, help="the Ideogram 4.6 transformer's .safetensors file")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="the engine's longest prompt, in tokens")
    a = p.parse_args()
    te = Path(a.text_encoder).resolve()
    config = Path(a.config).resolve() if a.config else (te if te.is_dir() else te.parent) / "config.json"
    tokenizer = Path(a.tokenizer).resolve()
    if tokenizer.is_dir():
        tokenizer = tokenizer / "tokenizer.json"
    dit, out = Path(a.dit).resolve(), Path(a.bundle).resolve()
    for f in (config, tokenizer, dit):
        if not f.is_file():
            raise SystemExit(f"{f} does not exist")
    if te.is_dir() and not list(te.glob("*.safetensors")):
        raise SystemExit(f"{te} has no safetensors")
    for name in build(te, config, tokenizer, dit, out, a.max_tokens):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

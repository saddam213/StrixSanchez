r"""export_acestep_text: ACE-Step 1.5's text and condition path for the engine's CPU encoder (diffusion/music/acestep_text.hpp).

    python utilities\dit-chain\export_acestep_text.py --text-encoder <Qwen3-Embedding-0.6B>
        --checkpoint <acestep-v15-turbo> --bundle <dir> [--silence <silence_latent.pt>]

The path is the pipeline's text2music conditioning (diffusers pipeline_ace_step.py: AceStepPipeline._format_prompt and
encode_prompt, the reference-less timbre input of __call__, then AceStepConditionEncoder.forward; the checkpoint's own
modeling_acestep_v15_turbo.py runs the same condition encoder): the caption, formatted with the SFT template, through
Qwen3-Embedding-0.6B (transformers' Qwen3Model, its last_hidden_state after the final norm) and the condition encoder's
text_projector; the formatted lyrics' rows of the same embedding table (a lookup, not the layers) through the lyric
encoder; the silence latent's first 750 frames through the timbre encoder, its first row. The DiT's cross-attention
input (what its condition_embedder receives) is the three packed, every row valid: the lyric rows, the timbre row, the
caption rows. The checkpoint is in ACE-Step's own layout (the condition encoder under encoder.; the DiT, decoder., and
the audio tokenizers are not read).

    text_encoder.bin    every tensor as bf16 (the checkpoints' own values), each 4096-byte aligned: Qwen3's embedding
                        table first, row-major [vocab, 1024], which the engine reads a row at a time; then Qwen3's
                        layers and final norm, the text_projector, the lyric encoder and the timbre encoder in the
                        order they run; a Linear's weight packed for the CPU GEMM (below), norms and biases as they are
    silence_latent.bin  the VAE latent of silence, float32 [frames, 64] row-major (silence_latent.pt holds it as
                        [1, 64, frames]): text2music's timbre input and, tiled, the source half of its context latents
    tokenizer.json      Qwen3-Embedding's tokenizer
    bundle.json         its "text" entry: the files, each tensor's offset, stored shape and layout, the sizes and
                        constants, and how the pipeline turns a request into ids. The entry's keys are added or
                        replaced, its other keys and the rest of the file are kept; the file is created as
                        {"text": ...} if there is none.

A packed Linear ("layout": "panel64", export_moss_text.pack): the weight W [out, in] ("shape" is PyTorch's [out, in])
in groups of 64 outputs, the last one narrower when out % 64 != 0 (out is a multiple of 16), each group
[in / 2][width][2]: W[o, i] at (o // 64) * 64 * in + (i // 2) * width * 2 + (o % 64) * 2 + i % 2. "rows" is a plain
row-major table, "plain" a tensor as PyTorch holds it.

How the pipeline builds the two strings and their ids (encode_prompt, one request: padding="longest" pads nothing):
  caption  the entry's caption template with {instruction} (text2music's), {caption} (as given) and {metas}: the metas
           template with {bpm} (str(bpm) when bpm > 0), {timesignature} and {keyscale} (as given when not blank), each
           "N/A" otherwise, and {duration}: int(seconds) of the requested length (the pipeline's audio_duration, 60
           when none is given)
  lyrics   the lyric template with {language} ("en" by default) and {lyrics} (as given, "" for none)
Each placeholder is replaced once, the substituted text is not scanned again. Then tokenizer(text, truncation=True,
max_length=max_tokens): the template's <|endoftext|> is the special token eos_id in the text, and the tokenizer's
post-processor appends one more after the truncation, so ids = encode(text, no special tokens added)[:max_tokens - 1]
+ [eos_id] (checked here with the tokenizers package). The condition rows are len(lyric ids) + 1 + len(caption ids),
at most 2048 + 1 + 256.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import pickle
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import export_moss_text as XM  # noqa: E402  (pack, raw: the same GEMM layout)
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = XM.ALIGN
QWEN_PREFIXES = ("", "model.")                       # Qwen3Model's keys, or Qwen3ForCausalLM's
QWEN_INDEX = "text_encoder."                         # Qwen3's names in the index
ENCODER = "encoder."                                 # the condition encoder's keys, in the checkpoint and the index
# pipeline_ace_step.py: SFT_GEN_PROMPT, DEFAULT_DIT_INSTRUCTION, _build_metadata_string, _format_prompt, encode_prompt
CAPTION_TEMPLATE = "# Instruction\n{instruction}\n\n# Caption\n{caption}\n\n# Metas\n{metas}<|endoftext|>\n"
INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
METAS_TEMPLATE = "- bpm: {bpm}\n- timesignature: {timesignature}\n- keyscale: {keyscale}\n- duration: {duration} seconds\n"
UNKNOWN = "N/A"
LYRIC_TEMPLATE = "# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>"
LANGUAGE = "en"
MAX_CAPTION = 256                                    # encode_prompt's max_text_length
MAX_LYRIC = 2048                                     # and max_lyric_length
EOS = "<|endoftext|>"


def qwen_config(path: Path) -> dict:
    """Qwen3-Embedding's sizes and constants from its config.json, checked against what the encoder runs."""
    c = json.loads(path.read_text(encoding="utf-8"))
    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
    theta = rope.get("rope_theta", c.get("rope_theta"))
    head_dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    if (c.get("model_type") != "qwen3" or c.get("attention_bias") or c["hidden_act"] != "silu"
            or rope.get("rope_type", "default") != "default" or theta is None or c.get("use_sliding_window")):
        raise SystemExit(f"{path}: not the Qwen3 text model this export knows")
    return {"layers": c["num_hidden_layers"], "dim": c["hidden_size"], "ffn": c["intermediate_size"],
            "vocab": c["vocab_size"], "heads": c["num_attention_heads"], "kv_heads": c["num_key_value_heads"],
            "head_dim": head_dim, "theta": float(theta), "eps": c["rms_norm_eps"]}


def encoder_config(path: Path, st: SafeTensors) -> tuple[dict, int]:
    """The condition encoder's sizes from the checkpoint's tensors (an XL model's encoder is narrower than its DiT),
    its constants and per layer attention windows from config.json; and the timbre input's frames."""
    c = json.loads(path.read_text(encoding="utf-8"))
    if (c.get("attention_bias") or c.get("hidden_act", "silu") != "silu"
            or (c.get("rope_scaling") or {}).get("rope_type", "default") != "default"):
        raise SystemExit(f"{path}: not the ACE-Step condition encoder this export knows")
    names = set(st.names())

    def shape(name: str) -> list[int]:
        if ENCODER + name not in names:
            raise SystemExit(f"the checkpoint has no {ENCODER + name} (not ACE-Step's own layout?)")
        return st._where[ENCODER + name][1]["shape"]

    def layers(encoder: str) -> int:
        n = 0
        while f"{ENCODER}{encoder}.layers.{n}.input_layernorm.weight" in names:
            n += 1
        return n

    dim, text_dim = shape("lyric_encoder.embed_tokens.weight")
    head_dim = shape("lyric_encoder.layers.0.self_attn.q_norm.weight")[0]
    lyric, timbre = layers("lyric_encoder"), layers("timbre_encoder")
    # AceStepEncoderLayer(config, i): layer_types[i]; the sliding layers' window only with use_sliding_window
    types = c.get("layer_types") or ["sliding_attention" if i % 2 == 0 else "full_attention"
                                     for i in range(max(lyric, timbre))]
    window = int(c.get("sliding_window") or 0) if c.get("use_sliding_window", True) else 0
    enc = {"dim": dim, "ffn": shape("lyric_encoder.layers.0.mlp.gate_proj.weight")[0],
           "heads": shape("lyric_encoder.layers.0.self_attn.q_proj.weight")[0] // head_dim,
           "kv_heads": shape("lyric_encoder.layers.0.self_attn.k_proj.weight")[0] // head_dim, "head_dim": head_dim,
           "theta": float(c.get("rope_theta", 1e6)), "eps": c.get("rms_norm_eps", 1e-6), "text_dim": text_dim,
           "timbre_dim": shape("timbre_encoder.embed_tokens.weight")[1],
           "lyric_windows": [window if types[i] == "sliding_attention" else 0 for i in range(lyric)],
           "timbre_windows": [window if types[i] == "sliding_attention" else 0 for i in range(timbre)]}
    if lyric == 0 or timbre == 0 or shape("text_projector.weight") != [dim, text_dim]:
        raise SystemExit("the checkpoint's condition encoder is not the one this export knows")
    return enc, int(c.get("timbre_fix_frame", 750))


def layer_specs(p: str, dim: int, ffn: int, heads: int, kv_heads: int, head_dim: int) -> list:
    """One pre-norm layer's tensors in file order (Qwen3's decoder layer and ACE-Step's encoder layer alike)."""
    qd, kvd = heads * head_dim, kv_heads * head_dim
    return [(p + "input_layernorm.weight", [dim], "plain"),
            (p + "self_attn.q_proj.weight", [qd, dim], "panel64"),
            (p + "self_attn.k_proj.weight", [kvd, dim], "panel64"),
            (p + "self_attn.v_proj.weight", [kvd, dim], "panel64"),
            (p + "self_attn.q_norm.weight", [head_dim], "plain"),
            (p + "self_attn.k_norm.weight", [head_dim], "plain"),
            (p + "self_attn.o_proj.weight", [dim, qd], "panel64"),
            (p + "post_attention_layernorm.weight", [dim], "plain"),
            (p + "mlp.gate_proj.weight", [ffn, dim], "panel64"),
            (p + "mlp.up_proj.weight", [ffn, dim], "panel64"),
            (p + "mlp.down_proj.weight", [dim, ffn], "panel64")]


def qwen_specs(c: dict) -> list:
    """Qwen3's tensors in file order: (name without the prefix, PyTorch's shape, layout)."""
    s = [("embed_tokens.weight", [c["vocab"], c["dim"]], "rows")]
    for i in range(c["layers"]):
        s += layer_specs(f"layers.{i}.", c["dim"], c["ffn"], c["heads"], c["kv_heads"], c["head_dim"])
    return s + [("norm.weight", [c["dim"]], "plain")]


def encoder_specs(e: dict) -> list:
    """The condition encoder's tensors in file order: (name without "encoder.", PyTorch's shape, layout)."""
    d = e["dim"]
    s = [("text_projector.weight", [d, e["text_dim"]], "panel64")]
    for name, width, n in (("lyric_encoder", e["text_dim"], len(e["lyric_windows"])),
                           ("timbre_encoder", e["timbre_dim"], len(e["timbre_windows"]))):
        s += [(f"{name}.embed_tokens.weight", [d, width], "panel64"), (f"{name}.embed_tokens.bias", [d], "plain")]
        for i in range(n):
            s += layer_specs(f"{name}.layers.{i}.", d, e["ffn"], e["heads"], e["kv_heads"], e["head_dim"])
        s.append((f"{name}.norm.weight", [d], "plain"))
    return s


DIFFUSERS_NAMES = ((".to_q.", ".q_proj."), (".to_k.", ".k_proj."), (".to_v.", ".v_proj."), (".to_out.0.", ".o_proj."),
                   (".norm_q.", ".q_norm."), (".norm_k.", ".k_norm."))


def checkpoint_names(st: SafeTensors) -> SafeTensors:
    """The condition encoder's tensors under the checkpoint's names: ACE-Step's own checkpoint as it is, a diffusers
    condition_encoder folder (an "-diffusers" repo's, e.g. XL turbo's) with encoder. put before its names and its
    attention's names (to_q, norm_q, to_out.0, ..) turned back into ACE-Step's (q_proj, q_norm, o_proj, ..)."""
    if any(k.startswith(ENCODER) for k in st.names()):
        return st
    where = {}
    for k, v in st._where.items():
        for a, b in DIFFUSERS_NAMES:
            k = k.replace(a, b)
        where[ENCODER + k] = v
    st._where = where
    return st


def qwen_prefix(st: SafeTensors) -> str:
    """Qwen3's key prefix in the text encoder's checkpoint."""
    names = set(st.names())
    for p in QWEN_PREFIXES:
        if p + "embed_tokens.weight" in names and p + "layers.0.self_attn.q_proj.weight" in names:
            return p
    raise SystemExit("the text encoder has no Qwen3 model (embed_tokens, layers.0.self_attn.q_proj)")


def write_text(path: Path, parts: list) -> dict:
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
            print(f"  {dst}*: {off / 2**30:.2f} GiB written", flush=True)
    return index


def torch_tensor(path: Path) -> np.ndarray:
    """The tensor a torch.save file holds, read without torch: the zip's data.pkl unpickled with only
    torch._utils._rebuild_tensor_v2, the storage types and OrderedDict allowed (anything else is refused), the
    storages from its data/ entries."""
    kinds = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
             "BFloat16Storage": np.uint16}
    with zipfile.ZipFile(path) as z:
        pkl = next((n for n in z.namelist() if n == "data.pkl" or n.endswith("/data.pkl")), None)
        if pkl is None:
            raise SystemExit(f"{path}: not a torch.save file")
        root = pkl[:-len("data.pkl")]

        def rebuild(storage, offset, size, stride, *_):
            a = np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                                strides=tuple(s * storage.itemsize for s in stride))
            a = np.array(a)
            return (a.astype(np.uint32) << 16).view(np.float32) if a.dtype == np.uint16 else a

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return rebuild
                if module == "torch" and name in kinds:
                    return name
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                raise pickle.UnpicklingError(f"{path}: {module}.{name} is not part of a tensor")

            def persistent_load(self, pid):
                if not isinstance(pid, tuple) or len(pid) != 5 or pid[0] != "storage" or pid[1] not in kinds:
                    raise pickle.UnpicklingError(f"{path}: unknown storage {pid!r}")
                return np.frombuffer(z.read(f"{root}data/{pid[2]}"), dtype=kinds[pid[1]], count=pid[4])

        t = Reader(io.BytesIO(z.read(pkl))).load()
    if not isinstance(t, np.ndarray):
        raise SystemExit(f"{path}: holds no single tensor")
    return t


def silence_latent(path: Path, channels: int) -> np.ndarray:
    """The silence latent [frames, channels] float32 from silence_latent.pt ([1, channels, frames], the VAE's layout)
    or a .npy of either layout."""
    t = np.load(path) if path.suffix == ".npy" else torch_tensor(path)
    t = np.asarray(t, np.float32).reshape(t.shape[-2:]) if t.ndim == 3 and t.shape[0] == 1 else np.asarray(t, np.float32)
    if t.ndim != 2 or channels not in t.shape:
        raise SystemExit(f"{path}: {list(t.shape)} is not a [1, {channels}, frames] latent")
    return np.ascontiguousarray(t.T if t.shape[0] == channels and t.shape[1] != channels else t)


def tokenizer_check(tokenizer: Path) -> int:
    """eos_id; with the tokenizers package also the docstring's contract checked on filled-in templates: the pipeline's
    tokenizer call (the post-processor appending <|endoftext|>, the truncation keeping it) against
    encode(text, no special tokens added)[:max_length - 1] + [eos_id]."""
    tok = json.loads(tokenizer.read_text(encoding="utf-8"))
    eos = {t["content"]: t["id"] for t in tok["added_tokens"]}[EOS]
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("  (no tokenizers package: the tokenization is not checked)")
        return eos
    t = Tokenizer.from_file(str(tokenizer))
    metas = METAS_TEMPLATE.format(bpm=96, timesignature="4", keyscale="A minor", duration=120)
    texts = [CAPTION_TEMPLATE.format(instruction=INSTRUCTION, caption=" A song, {braces} and\nlines ", metas=metas),
             LYRIC_TEMPLATE.format(language=LANGUAGE, lyrics=""),
             LYRIC_TEMPLATE.format(language="ja", lyrics="[verse]\n深夜の街 \"KEEP OUT\"\n\n[chorus]\nla la la\U0001f389")]
    if t.encode(EOS, add_special_tokens=False).ids != [eos]:
        raise SystemExit(f"{tokenizer}: {EOS} is not one token")
    for text in texts:
        plain = t.encode(text, add_special_tokens=False).ids
        for n in (8, 24, 4096):
            t.enable_truncation(n)
            if t.encode(text).ids != plain[:n - 1] + [eos]:
                raise SystemExit(f"{tokenizer}: its ids are not encode(text)[:max - 1] + [{eos}] ({text[:30]!r})")
        t.no_truncation()
    return eos


def build(text_encoder: Path, config: Path, tokenizer: Path, ckpt: Path, silence: Path, bundle_dir: Path,
          null_condition: bool = False) -> list[str]:
    """Write text_encoder.bin, the silence latent and the tokenizer, and the "text" entry into bundle.json; returns the
    files. null_condition: also the checkpoint's null_condition_emb, the unconditional input of a guided (SFT /
    base) model: the condition encoder's output rows all replaced by it, with the condition's mask."""
    qwen = qwen_config(config)
    te = SafeTensors(text_encoder)
    st = checkpoint_names(SafeTensors(ckpt))
    src_q = qwen_prefix(te)
    enc, timbre_frames = encoder_config(ckpt / "config.json", st)
    if enc["text_dim"] != qwen["dim"]:
        raise SystemExit(f"the condition encoder reads {enc['text_dim']} wide states, Qwen3 gives {qwen['dim']}")
    q_specs, e_specs = qwen_specs(qwen), encoder_specs(enc)
    unused = sorted({k[len(ENCODER):] for k in st.names() if k.startswith(ENCODER)} - {n for n, _, _ in e_specs})
    print(f"Qwen3 ({src_q or 'no prefix'}): {len(q_specs)} tensors; condition encoder: {len(e_specs)} tensors, not "
          f"used: {unused}")
    eos = tokenizer_check(tokenizer)
    sil = silence_latent(silence, enc["timbre_dim"])
    print(f"silence latent: {list(sil.shape)}, timbre input: its first {timbre_frames} frames")

    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = write_text(bundle_dir / "text_encoder.bin",
                       [(te, src_q, QWEN_INDEX, q_specs), (st, ENCODER, ENCODER, e_specs)])
    sil.tofile(bundle_dir / "silence_latent.bin")
    files = ["text_encoder.bin", "silence_latent.bin"]
    if null_condition:
        null = np.ascontiguousarray(st.get("null_condition_emb"), "<f4").reshape(-1)
        if null.size != enc["dim"]:
            raise SystemExit(f"null_condition_emb has {null.size} values, the condition's rows {enc['dim']}")
        null.tofile(bundle_dir / "null_condition.bin")
        files.append("null_condition.bin")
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
        # the condition encoder: its width, the layers' sizes, its inputs' widths and per layer the attention window
        # (query i sees the keys j with |i - j| <= window; 0: all keys)
        "encoder": enc,
        "dim": enc["dim"],
        # text2music's timbre input: the silence latent's first timbre_frames frames (also the context latents' source)
        "silence_latent": {"file": "silence_latent.bin", "dtype": "f32", "shape": list(sil.shape)},
        "timbre_frames": timbre_frames,
        # the strings and their ids (see the docstring): ids = encode(text, no special tokens added)[:max_tokens - 1]
        # + [eos_id]; the condition rows are the lyric rows, the timbre row, the caption rows
        "tokenizer": "tokenizer.json", "eos_id": eos,
        "caption": {"template": CAPTION_TEMPLATE, "instruction": INSTRUCTION, "metas": METAS_TEMPLATE,
                    "unknown": UNKNOWN, "max_tokens": MAX_CAPTION},
        "lyric": {"template": LYRIC_TEMPLATE, "language": LANGUAGE, "max_tokens": MAX_LYRIC},
    }
    if null_condition:
        # f32 little endian [dim]: every row of the unconditional condition
        text["null_condition"] = "null_condition.bin"
    BIO.update_bundle(bundle_dir, {"text": BIO.read_bundle(bundle_dir).get("text", {}) | text})
    return files + ["bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--text-encoder", required=True,
                   help="Qwen3-Embedding-0.6B's directory, or its .safetensors file (config.json beside it)")
    p.add_argument("--config", help="the text encoder's config.json (default: in or beside --text-encoder)")
    p.add_argument("--tokenizer", help="its tokenizer.json, or a directory holding it (default: the text encoder's)")
    p.add_argument("--checkpoint", required=True,
                   help="the ACE-Step model's directory (model.safetensors in ACE-Step's layout, config.json), or a "
                        "diffusers repo's condition_encoder folder (XL turbo's; then give --silence)")
    p.add_argument("--silence", help="the silence latent (default: silence_latent.pt in --checkpoint)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--null-condition", action="store_true",
                   help="also write null_condition.bin (the unconditional input of the SFT / base models' guidance)")
    a = p.parse_args()
    te = Path(a.text_encoder).resolve()
    te_dir = te if te.is_dir() else te.parent
    config = Path(a.config).resolve() if a.config else te_dir / "config.json"
    tokenizer = Path(a.tokenizer).resolve() if a.tokenizer else te_dir
    if tokenizer.is_dir():
        tokenizer = tokenizer / "tokenizer.json"
    ckpt, out = Path(a.checkpoint).resolve(), Path(a.bundle).resolve()
    silence = Path(a.silence).resolve() if a.silence else ckpt / "silence_latent.pt"
    for f in (config, tokenizer, ckpt / "config.json", silence):
        if not f.is_file():
            raise SystemExit(f"{f} does not exist")
    for d in (te_dir, ckpt):
        if not list(d.glob("*.safetensors")):
            raise SystemExit(f"{d} has no safetensors")
    for name in build(te, config, tokenizer, ckpt, silence, out, a.null_condition):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

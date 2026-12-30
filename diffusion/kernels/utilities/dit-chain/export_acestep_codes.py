r"""export_acestep_codes: ACE-Step 1.5's audio tokenizer and detokenizer for the engine's CPU path
(diffusion/music/acestep_codes.hpp), the cover task's source latents.

    python utilities\dit-chain\export_acestep_codes.py --checkpoint <acestep-v15-turbo> --bundle <dir>

The checkpoint is in ACE-Step's own layout (model.safetensors and config.json; --checkpoint may also name a
.safetensors file that holds the tokenizer.* and detokenizer.* tensors, with config.json beside it). Only tokenizer.*
(AudioTokenizer: audio_acoustic_proj, the attention pooler, the FSQ quantizer) and detokenizer.* (AudioTokenDetokenizer)
are read; diffusers' AceStepAudioTokenizer and AceStepAudioTokenDetokenizer (models/autoencoders/
audio_tokenizer_ace_step.py) hold the same tensors under the same names.

    transformer_codes.bin  every tensor as bf16 (the checkpoint's own values), each 4096-byte aligned, in the order
                           the two run; a Linear's weight packed for the CPU GEMM ("panel64", see
                           export_acestep_text.py) except the quantizer's 6-wide projections, which are "plain"
    bundle.json            its "audio_codes" entry: the file, each tensor's offset, stored shape and layout, the
                           sizes and constants; the entry is added or replaced, the rest of the file is kept

The network (pipeline_ace_step.py prepare_src_latents for task "cover" with source audio: quantized =
audio_tokenizer.tokenize(src_latents, silence_latent), src_latents = audio_token_detokenizer(quantized)[:frames]):
  tokenize     latents [T, 64] padded with the silence latent's first frames to a multiple of pool_window (5), in
               patches of 5 frames: audio_acoustic_proj (64 -> 2048), the pooler's embed_tokens (2048 -> 2048), the
               special_token row put first (6 rows a patch), the encoder layers (window 128: every row sees the
               patch), the final norm, row 0 -> [T / 5, 2048]; the quantizer: project_in (2048 -> 6, fp32),
               z = tanh(z / c) c with c = 1 + 1 / (level - 1), per dim q = 2 / (level - 1) floor((level - 1)
               (clamp(z, -1, 1) + 1) / 2 + 0.5) - 1, project_out (6 -> 2048, fp32): quantized [T / 5, 2048]; the
               index of a token is sum_d (level_d - 1)(q_d + 1) / 2 basis_d, basis the levels' running product
  detokenize   quantized [N, 2048]: embed_tokens (2048 -> 2048), each token's row repeated pool_window times plus
               special_tokens [5, 2048] (5 rows a token), the encoder layers, the final norm, proj_out (2048 -> 64):
               [5 N, 64]
The encoder layers are ACE-Step's encoder layer (export_acestep_text.layer_specs: Qwen3's layer at 2048, bidirectional,
RoPE at the row's index in its patch).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import export_acestep_text as XA  # noqa: E402  (layer_specs, write_text: the same file layout)
from safetensors_np import SafeTensors  # noqa: E402

FILE = "transformer_codes.bin"


def sizes(config: Path, st: SafeTensors) -> dict:
    """The two networks' sizes from config.json, checked against the tensors."""
    c = json.loads(config.read_text(encoding="utf-8"))
    if c.get("attention_bias") or c.get("hidden_act", "silu") != "silu":
        raise SystemExit(f"{config}: not the ACE-Step tokenizer this export knows")
    names = set(st.names())

    def layers(prefix: str) -> int:
        n = 0
        while f"{prefix}layers.{n}.input_layernorm.weight" in names:
            n += 1
        return n

    tl, dl = layers("tokenizer.attention_pooler."), layers("detokenizer.")
    n = max(tl, dl)
    types = c.get("layer_types") or ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(n)]
    window = int(c.get("sliding_window") or 0) if c.get("use_sliding_window", True) else 0
    hd = c.get("head_dim", 128)
    shape = lambda k: st._where[k][1]["shape"]  # noqa: E731
    # the XL models' DiT is wider than the tokenizer, which keeps the encoders' sizes (encoder_*)
    enc = lambda k: c.get("encoder_" + k, c[k])  # noqa: E731
    d = {"dim": enc("hidden_size"), "ffn": enc("intermediate_size"), "heads": enc("num_attention_heads"),
         "kv_heads": enc("num_key_value_heads"), "head_dim": hd, "theta": float(c.get("rope_theta", 1e6)),
         "eps": c.get("rms_norm_eps", 1e-6), "acoustic_dim": c["audio_acoustic_hidden_dim"],
         "pool_window": c["pool_window_size"], "fsq_levels": c["fsq_input_levels"],
         "fsq_quantizers": c.get("fsq_input_num_quantizers", 1),
         "tokenizer_windows": [window if types[i] == "sliding_attention" else 0 for i in range(tl)],
         "detokenizer_windows": [window if types[i] == "sliding_attention" else 0 for i in range(dl)]}
    if (tl == 0 or dl == 0 or d["fsq_quantizers"] != 1 or c.get("fsq_dim", d["dim"]) != d["dim"]
            or shape("tokenizer.quantizer.project_in.weight") != [len(d["fsq_levels"]), d["dim"]]
            or shape("detokenizer.special_tokens") != [1, d["pool_window"], d["dim"]]
            or shape("tokenizer.audio_acoustic_proj.weight") != [d["dim"], d["acoustic_dim"]]):
        raise SystemExit("the checkpoint's audio tokenizer is not the one this export knows")
    return d


def specs(d: dict) -> list:
    """The tensors in file order: (name, PyTorch's shape, layout)."""
    D, A, F, Q = d["dim"], d["acoustic_dim"], d["ffn"], len(d["fsq_levels"])

    def stack(p: str, n: int) -> list:
        s = []
        for i in range(n):
            s += XA.layer_specs(f"{p}layers.{i}.", D, F, d["heads"], d["kv_heads"], d["head_dim"])
        return s + [(p + "norm.weight", [D], "plain")]

    t = "tokenizer."
    s = [(t + "audio_acoustic_proj.weight", [D, A], "panel64"), (t + "audio_acoustic_proj.bias", [D], "plain"),
         (t + "attention_pooler.embed_tokens.weight", [D, D], "panel64"),
         (t + "attention_pooler.embed_tokens.bias", [D], "plain"),
         (t + "attention_pooler.special_token", [1, 1, D], "plain")]
    s += stack(t + "attention_pooler.", len(d["tokenizer_windows"]))
    s += [(t + "quantizer.project_in.weight", [Q, D], "plain"), (t + "quantizer.project_in.bias", [Q], "plain"),
          (t + "quantizer.project_out.weight", [D, Q], "plain"), (t + "quantizer.project_out.bias", [D], "plain")]
    k = "detokenizer."
    s += [(k + "embed_tokens.weight", [D, D], "panel64"), (k + "embed_tokens.bias", [D], "plain"),
          (k + "special_tokens", [1, d["pool_window"], D], "plain")]
    s += stack(k, len(d["detokenizer_windows"]))
    s += [(k + "proj_out.weight", [A, D], "panel64"), (k + "proj_out.bias", [A], "plain")]
    return s


def build(ckpt: Path, bundle_dir: Path) -> list[str]:
    """Write transformer_codes.bin and the "audio_codes" entry of bundle.json; returns the files."""
    st = SafeTensors(ckpt)
    config = (ckpt if ckpt.is_dir() else ckpt.parent) / "config.json"
    d = sizes(config, st)
    sp = specs(d)
    have = {k for k in st.names() if k.startswith(("tokenizer.", "detokenizer."))}
    if have != {n for n, _, _ in sp}:
        raise SystemExit(f"unused {sorted(have - {n for n, _, _ in sp})[:5]}, "
                         f"missing {sorted({n for n, _, _ in sp} - have)[:5]}")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = XA.write_text(bundle_dir / FILE, [(st, "", "", sp)])
    entry = {
        "file": FILE, "dtype": "bf16", "align": XA.ALIGN,
        # layouts: "panel64" (a Linear's weight packed for the GEMM), "plain"; "shape" is PyTorch's
        "tensors": index,
        # the encoder layers' sizes (ACE-Step's encoder layer, as the "text" entry's "encoder") and per layer the
        # attention window (query i sees the keys j with |i - j| <= window; 0: all keys) of the tokenizer's pooler
        # and the detokenizer; a patch is pool_window + 1 rows, a token pool_window rows
        **{k: d[k] for k in ("dim", "ffn", "heads", "kv_heads", "head_dim", "theta", "eps")},
        "tokenizer_windows": d["tokenizer_windows"], "detokenizer_windows": d["detokenizer_windows"],
        # latents [T, acoustic_dim] at 25 Hz, pool_window of them a token (5 Hz); FSQ of the levels (one quantizer):
        # a token's index is in [0, prod(levels))
        "acoustic_dim": d["acoustic_dim"], "pool_window": d["pool_window"], "fsq_levels": d["fsq_levels"],
    }
    BIO.update_bundle(bundle_dir, {"audio_codes": entry})
    return [FILE, "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True,
                   help="the ACE-Step model's directory (model.safetensors, config.json), or a .safetensors file "
                        "with the tokenizer.* and detokenizer.* tensors (config.json beside it)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    a = p.parse_args()
    ckpt, out = Path(a.checkpoint).resolve(), Path(a.bundle).resolve()
    for name in build(ckpt, out):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""export_h3_vae: MiniMax-H3-Image's image VAE decoder for the engine's CPU decoder (diffusion/image/h3_vae.hpp).

    python utilities\dit-chain\export_h3_vae.py --vae <MiniMax-H3-Image\vae_diffusers> --bundle <dir>

The VAE is diffusers' AutoencoderKLMiniMaxH3Image (vae_diffusers/config.json, diffusion_pytorch_model.safetensors,
float32). Only what a decode runs is exported: post_quant_conv and the ViT decoder (MiniMaxH3ImageViTDecoder2d: a
tile's latents one token each, 4 register tokens and a zero token after them, 24 pre-norm blocks, LayerNorm, then
proj_out to the 16 x 16 RGB pixels of each latent). The affine steps around them are folded, in float64, into the
Linears next to them, so the decoder takes the DiT's normalized latents and gives the pipeline's RGB in [0, 1]
(before its clamp):

  proj_in   W_in W_pq diag(latents_std), bias W_in (W_pq latents_mean + b_pq) + b_in: the pipeline's z std + mean
            (decoders.py, MiniMaxH3ImageDecodeStep), post_quant_conv (a 1 x 1 conv) and proj_in
  qkv       [to_q; to_k; to_v] diag(norm1.weight): the block's RMSNorm weight, its three projections as one Linear
  out       diag(scale1) to_out.0, bias scale1 b: the LayerScale
  ff_in     ff.net.0.proj diag(norm2.weight): outputs [value 4096 | gate 4096], the block takes value silu(gate)
  ff_out    diag(scale2) ff.net.2, bias scale2 b
  proj_out  diag(pixel_std) W_out diag(norm_out.weight), bias pixel_std (W_out norm_out.bias + b_out) + pixel_mean:
            norm_out's affine and the pipeline's ImageNet de-normalization (output o is RGB channel o // 256 of
            pixel (o // 16 % 16, o % 16) of the latent's 16 x 16)

The blend of the tiles is a convex combination per pixel, so the de-normalization moves before it unchanged.

    vae_decoder.bin  every tensor 64-byte aligned, in the order the decoder runs: the block Linears' weights bf16
                  (rounded to nearest even from the folded float32) and packed for cpu_text.hpp's GEMM, proj_out's
                  as two such bf16 parts (hi + lo = the float32 weight to 2^-16), the rest float32
    bundle.json   gets (or replaces) its "vae_image" entry: the file, each tensor's offset, shape, type and layout,
                  the decoder's sizes and the pipeline's tiling; the file is created if missing and its other keys
                  are kept

Layouts ("shape" is PyTorch's [out, in] for a Linear):
  "panel64"  bf16: a Linear's weight in groups of 64 outputs, each [in / 2][64][2] (export_moss_text.pack)
  "plain"    float32 as PyTorch holds it (proj_in.weight [1024, 24], register_tokens [4, 1024], the biases)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import export_moss_text as XM  # noqa: E402  (pack, bf16_bits: the GEMM layout)
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = 64
PIXEL_MEAN = (0.485, 0.456, 0.406)       # MiniMaxH3ImageModularPipeline.pixel_mean / pixel_std (ImageNet)
PIXEL_STD = (0.229, 0.224, 0.225)
TILE, MIN_OVERLAP = 256, 64              # AutoencoderKLMiniMaxH3Image.tile_sample_min_* (pixels); tiling is on
DIT_PATCH = 2                            # the transformer's patch_size (1, 2, 2): a token is 2 x 2 latents


def config(path: Path) -> dict:
    """The decoder's sizes from vae_diffusers/config.json, checked against what the C++ decoder runs."""
    c = json.loads(path.read_text(encoding="utf-8"))
    if c.get("_class_name") != "AutoencoderKLMiniMaxH3Image":
        raise SystemExit(f"{path}: not an AutoencoderKLMiniMaxH3Image")
    heads, hd = c["decoder_num_attention_heads"], c["decoder_attention_head_dim"]
    rope = int(hd * c["decoder_rope_dim_ratio"])
    scale = math.prod(c["spatial_downsample_factors"])
    if rope % 4 or rope > hd or c["out_channels"] != 3 or len(c["latents_mean"]) != c["latent_channels"]:
        raise SystemExit(f"{path}: rotary dims {rope} of {hd}, {c['out_channels']} outputs: not what the decoder runs")
    return {"latent_channels": c["latent_channels"], "out_channels": c["out_channels"], "scale": scale,
            "layers": c["decoder_num_layers"], "heads": heads, "head_dim": hd, "dim": heads * hd,
            "ffn": heads * hd * c["decoder_ffn_mult"], "registers": c["decoder_num_register_tokens"],
            "rope_dims": rope, "rope_theta": float(c["decoder_rope_theta"]), "eps": float(c["decoder_norm_eps"]),
            "latents_mean": c["latents_mean"], "latents_std": c["latents_std"]}


def folded(st: SafeTensors, c: dict) -> list[tuple[str, np.ndarray, str]]:
    """The decoder's tensors in the order it runs, folded (see the docstring), float64: (name, array, kind) with
    kind "gemm" (a block Linear's weight [out, in]), "gemm2" (proj_out's, stored as hi + lo) or "f32"."""
    d, C = c["dim"], c["latent_channels"]
    used = set()

    def get(name: str) -> np.ndarray:
        used.add(name)
        return st.get(name).astype(np.float64)

    out = []
    # proj_in: z std + mean, post_quant_conv, proj_in
    w_pq = get("post_quant_conv.weight").reshape(C, C)
    b_pq = get("post_quant_conv.bias")
    w_in, b_in = get("decoder.proj_in.weight"), get("decoder.proj_in.bias")
    mean, std = np.array(c["latents_mean"], np.float64), np.array(c["latents_std"], np.float64)
    out.append(("proj_in.weight", (w_in @ w_pq) * std[None, :], "f32"))
    out.append(("proj_in.bias", w_in @ (w_pq @ mean + b_pq) + b_in, "f32"))
    out.append(("register_tokens", get("decoder.register_tokens").reshape(c["registers"], d), "f32"))
    for i in range(c["layers"]):
        p, q = f"decoder.transformer_blocks.{i}.", f"blocks.{i}."
        n1, n2 = get(p + "norm1.weight"), get(p + "norm2.weight")
        s1, s2 = get(p + "scale1"), get(p + "scale2")
        out.append((q + "qkv.weight", np.concatenate([get(p + f"attn.to_{x}.weight") for x in "qkv"]) * n1[None, :], "gemm"))
        out.append((q + "qkv.bias", np.concatenate([get(p + f"attn.to_{x}.bias") for x in "qkv"]), "f32"))
        out.append((q + "out.weight", get(p + "attn.to_out.0.weight") * s1[:, None], "gemm"))
        out.append((q + "out.bias", get(p + "attn.to_out.0.bias") * s1, "f32"))
        out.append((q + "ff_in.weight", get(p + "ff.net.0.proj.weight") * n2[None, :], "gemm"))
        out.append((q + "ff_in.bias", get(p + "ff.net.0.proj.bias"), "f32"))
        out.append((q + "ff_out.weight", get(p + "ff.net.2.weight") * s2[:, None], "gemm"))
        out.append((q + "ff_out.bias", get(p + "ff.net.2.bias") * s2, "f32"))
    # proj_out: norm_out's affine, the ImageNet de-normalization
    gamma, beta = get("decoder.norm_out.weight"), get("decoder.norm_out.bias")
    w_out, b_out = get("decoder.proj_out.weight"), get("decoder.proj_out.bias")
    per = w_out.shape[0] // c["out_channels"]
    ch_std, ch_mean = np.repeat(np.array(PIXEL_STD), per), np.repeat(np.array(PIXEL_MEAN), per)
    out.append(("proj_out.weight", ch_std[:, None] * w_out * gamma[None, :], "gemm2"))
    out.append(("proj_out.bias", ch_std * (w_out @ beta + b_out) + ch_mean, "f32"))

    # Every tensor a decode reads is used, the encoder's are not
    have = {k for k in st.names() if k.startswith("decoder.") or k.startswith("post_quant_conv.")}
    if have != used:
        raise SystemExit(f"decoder: unused {sorted(have - used)[:5]}, missing {sorted(used - have)[:5]}")
    return out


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


def check(c: dict, ts: list) -> None:
    """The shapes the C++ decoder derives from the sizes."""
    d, f, n = c["dim"], c["ffn"], c["out_channels"] * c["scale"] ** 2
    shapes = {name: shape for name, _, shape, _, _ in ts}
    want = {"proj_in.weight": [d, c["latent_channels"]], "register_tokens": [c["registers"], d],
            "proj_out.weight": [n, d], "proj_out.weight_lo": [n, d], "proj_out.bias": [n]}
    for i in range(c["layers"]):
        q = f"blocks.{i}."
        want |= {q + "qkv.weight": [3 * d, d], q + "out.weight": [d, d], q + "ff_in.weight": [2 * f, d],
                 q + "ff_out.weight": [d, f]}
    for name, shape in want.items():
        if shapes.get(name) != shape:
            raise SystemExit(f"{name}: shape {shapes.get(name)}, expected {shape}")


def build(vae: Path, bundle_dir: Path) -> list[str]:
    """Write vae_decoder.bin and the "vae_image" entry of bundle.json; returns the files."""
    c = config(vae / "config.json")
    st = SafeTensors(vae / "diffusion_pytorch_model.safetensors")
    ts = [s for name, a, kind in folded(st, c) for s in stored(name, a, kind)]
    check(c, ts)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    with BIO.WeightsFile(bundle_dir / "vae_decoder.bin", ALIGN) as wf:
        for name, a, shape, dtype, layout in ts:
            index[name] = {"offset": wf.add(a), "shape": shape, "dtype": dtype, "layout": layout}
    entry = {
        "file": "vae_decoder.bin", "align": ALIGN, "kind": "h3_vit",
        # layouts: see the docstring; "shape" is PyTorch's
        "tensors": index,
        # folded into proj_in / qkv / out / ff_in / ff_out / proj_out (see the docstring): the decoder reads the DiT's
        # normalized latents and writes RGB in [0, 1] before the clamp
        "folded": ["latents_std", "latents_mean", "post_quant_conv", "norm1", "norm2", "scale1", "scale2",
                   "norm_out", "pixel_std", "pixel_mean"],
        # MiniMaxH3ImageViTDecoder2d: one token per latent, then `registers` register tokens and one zero token;
        # `layers` blocks x += out(attention(qkv(rms(x)))), x += ff_out(value silu(gate)), value | gate = ff_in(rms(x));
        # q, k RMSNorm per head (no weight), rotate-half RoPE on the first rope_dims of each head (pairs i, i +
        # rope_dims / 2; angle i = 2 pi pos[axis i / (rope_dims / 4)] theta^(-(i % (rope_dims / 4)) / (rope_dims / 4)),
        # pos = 2 (k + 1/2) / n - 1 per axis (rows, columns), 0 for the registers and the zero token); LayerNorm;
        # proj_out to out_channels x scale x scale pixels a latent
        "latent_channels": c["latent_channels"], "out_channels": c["out_channels"], "scale": c["scale"],
        "dim": c["dim"], "layers": c["layers"], "heads": c["heads"], "head_dim": c["head_dim"], "ffn": c["ffn"],
        "registers": c["registers"], "rope_dims": c["rope_dims"], "rope_theta": c["rope_theta"], "eps": c["eps"],
        # the DiT's rows: a token is dit_patch x dit_patch latents, value c * dit_patch^2 + dy * dit_patch + dx
        "dit_patch": DIT_PATCH,
        # AutoencoderKLMiniMaxH3Image's tiling (on by default): tiles of `tile` pixels, overlaps of at least
        # `min_overlap` widened in steps of `scale` (_split_tiles), linear blends, rows then columns (_stitch_tiles)
        "tile": TILE, "min_overlap": MIN_OVERLAP,
        # then, as decoders.py: clamp to [0, 1], times 255, truncated to uint8
    }
    BIO.update_bundle(bundle_dir, {"vae_image": entry})
    return ["vae_decoder.bin", "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--vae", required=True, help="the VAE's directory (config.json, diffusion_pytorch_model.safetensors)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    a = p.parse_args()
    vae, out = Path(a.vae).resolve(), Path(a.bundle).resolve()
    if not (vae / "diffusion_pytorch_model.safetensors").exists():
        raise SystemExit(f"{vae} has no diffusion_pytorch_model.safetensors")
    for name in build(vae, out):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

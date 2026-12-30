r"""export_vae_encoder: an image model's VAE encoder for the engine's CPU encoder (diffusion/image/vae_encoder.hpp).

    python utilities\dit-chain\export_vae_encoder.py --model <name> --vae <the VAE's folder or file> --bundle <dir>

An image to the values the engine's LAT rows hold at sigma 0 for it: the mode (mean) of the posterior, with the
pipeline's normalisation and packing. Models (--model) and what they run:

  klein, flux3, moss   FLUX.2 AutoencoderKL (diffusers AutoencoderKLFlux2): GroupNorm resnets, mid attention, 32
                       latent channels; the pipeline's 2 x 2 patchify (value 4 c + 2 dy + dx) and BatchNorm over the
                       128 packed values
  ideogram             the same network with Ideogram's own BatchNorm statistics, packed (2 dy + dx) 32 + c
                       (ideogram_pipeline.py)
  zimage               FLUX.1 AutoencoderKL (16 channels, no quant_conv), (z - shift_factor) scaling_factor, packed
                       (2 dy + dx) 16 + c (vae_decoder.flux1_patch_variant)
  anima, krea2         the Qwen-Image VAE (Wan 2.1) on one frame: RMS norm resnets, mid attention, (z - latents_mean) /
                       latents_std, packed (2 dy + dx) 16 + c (anima_pipeline.py's latent_in); Anima's file has
                       ComfyUI's names (wan_names)
  qwen21               AutoencoderKLQwenImage21 (Wan 2.2 style): RGBA in (alpha 1), x16, residual down blocks with an
                       averaging shortcut, 64 channels, (z - mean) / std, no packing
  h3                   MiniMax-H3-Image's AutoencoderKLMiniMaxH3Image: the causal CNN encoder of its video VAE on one
                       frame (GroupNorm resnets, reflect padding, no attention), ImageNet pixels, x16, 24 channels,
                       (z - mean) / std, packed 4 c + 2 dy + dx; the pipeline encodes in tiles (256 px, overlaps of at
                       least 64 px, linear blends of the latents), so the encoder does too

A causal 3D conv on one frame is its last temporal slice (the frames before it are zero padding); a downsample3d's
time_conv does not run on the first frame. What is linear after the network is folded at export, in float64:
quant_conv's mean half into conv_out (its output channels are z's), the RMS norm's sqrt(C) into its weight, the
attention's 1 / sqrt(C) into its query rows. The normalisation is an affine per packed value (out_scale, out_shift),
applied by the encoder after the packing, since FLUX.2's BatchNorm depends on the patch position.

    vae_encoder.bin   every tensor 64-byte aligned, in the order the encoder runs: the 3 x 3 convs (but conv_in) and
                      the Linears bf16, rounded to nearest even and packed for cpu_text.hpp's GEMM, the rest float32
    bundle.json       gets (or replaces) its "vae_encoder" entry: the file, the network as a list of ops, each
                      tensor's offset, shape, dtype and layout; its other keys are kept

Layouts ("shape" is [out, in] for a Linear, [out, 9 in] for a conv):
  "panel64"   bf16, cpu_text.hpp's Linear: groups of 64 outputs, each [in / 2][width][2]; a 3 x 3 conv's input
              column is (3 ky + kx) in + c (the taps' inputs one after the other)
  "taps_out"  float32 [9 in, out]: conv_in's weight, row (3 ky + kx) in + c (conv_in runs in float32: its input is the
              picture itself)
  "plain"     float32 as it is
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import export_moss_text as XM  # noqa: E402  (pack, bf16_bits: the GEMM layout)
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = 64
FILE = "vae_encoder.bin"
IMAGENET_MEAN = (0.485, 0.456, 0.406)    # MiniMaxH3ImageModularPipeline.pixel_mean / pixel_std
IMAGENET_STD = (0.229, 0.224, 0.225)
H3_TILE, H3_OVERLAP = 256, 64            # AutoencoderKLMiniMaxH3Image.tile_sample_min_* / tile_sample_min_overlap_*
MODELS = ("klein", "flux3", "moss", "ideogram", "zimage", "anima", "krea2", "qwen21", "h3")


def wan_names(names) -> dict:
    """ComfyUI's names of the Qwen-Image VAE (Anima's qwen_image_vae.safetensors) -> diffusers' (Krea 2's)."""
    rules = [(r"^conv1\.", "quant_conv."), (r"^conv2\.", "post_quant_conv."), (r"^encoder\.conv1\.", "encoder.conv_in."),
             (r"^encoder\.downsamples\.", "encoder.down_blocks."), (r"^encoder\.middle\.0\.", "encoder.mid_block.resnets.0."),
             (r"^encoder\.middle\.1\.", "encoder.mid_block.attentions.0."),
             (r"^encoder\.middle\.2\.", "encoder.mid_block.resnets.1."), (r"^encoder\.head\.0\.", "encoder.norm_out."),
             (r"^encoder\.head\.2\.", "encoder.conv_out."), (r"\.residual\.0\.", ".norm1."), (r"\.residual\.2\.", ".conv1."),
             (r"\.residual\.3\.", ".norm2."), (r"\.residual\.6\.", ".conv2."), (r"\.shortcut\.", ".conv_shortcut.")]
    out = {}
    for n in names:
        m = n
        for a, b in rules:
            m = re.sub(a, b, m)
        out[m] = n
    return out


class Weights:
    """A VAE checkpoint's tensors by diffusers' name (float64), each read once at most; `unused` lists the encoder's
    tensors nothing read."""

    def __init__(self, path: Path, rename: bool = False):
        self.st = SafeTensors(path)
        self.names = wan_names(self.st.names()) if rename else {n: n for n in self.st.names()}
        self.used = set()

    def __call__(self, name: str) -> np.ndarray:
        self.used.add(name)
        return self.st.get(self.names[name]).astype(np.float64)

    def has(self, name: str) -> bool:
        return name in self.names

    def unused(self, prefixes) -> list[str]:
        skip = (".time_conv.",)                                  # downsample3d's, not run on the first frame
        return sorted(n for n in self.names if n.startswith(prefixes) and n not in self.used and not any(s in n for s in skip))


class Net:
    """The encoder as the engine runs it: ops (JSON) and tensors (name, array, kind) in run order."""

    def __init__(self, w: Weights, norm: str):
        self.w, self.norm, self.ops, self.tensors = w, norm, [], []

    def add(self, name, a, kind):
        self.tensors.append((name, np.asarray(a, np.float64), kind))

    def conv(self, name, key):
        """A 3 x 3 conv (2D, or a causal 3D one's last temporal slice): [out, 9 in], column (3 ky + kx) in + c."""
        k = self.w(key + ".weight")
        if k.ndim == 5:
            k = k[:, :, -1]
        o, i = k.shape[:2]
        self.add(name + ".weight", k.transpose(0, 2, 3, 1).reshape(o, 9 * i), "gemm")
        self.add(name + ".bias", self.w(key + ".bias"), "f32")
        return o, i

    def linear(self, name, key):
        k = self.w(key + ".weight")
        self.add(name + ".weight", k.reshape(k.shape[0], k.shape[1]), "gemm")
        self.add(name + ".bias", self.w(key + ".bias"), "f32")

    def norm_tensors(self, name, key, C):
        """A GroupNorm's weight and bias, or an RMS norm's gamma times sqrt(C) (F.normalize(x) sqrt(C) gamma)."""
        if self.norm == "group":
            self.add(name + ".weight", self.w(key + ".weight"), "f32")
            self.add(name + ".bias", self.w(key + ".bias"), "f32")
        else:
            self.add(name + ".weight", self.w(key + ".gamma").reshape(C) * math.sqrt(C), "f32")

    def conv_in(self, key):
        k = self.w(key + ".weight")
        if k.ndim == 5:
            k = k[:, :, -1]
        o, i = k.shape[:2]
        self.ops.append({"op": "conv_in", "in": i, "out": o})
        self.add("conv_in.weight", k.transpose(2, 3, 1, 0).reshape(9 * i, o), "taps_out")
        self.add("conv_in.bias", self.w(key + ".bias"), "f32")
        return o

    def resnet(self, key, n1, n2, c1, c2, sc):
        """x = shortcut(x) + conv2(silu(norm2(conv1(silu(norm1(x))))))."""
        p = f"ops.{len(self.ops)}."
        co, ci = self.w(key + c1 + ".weight").shape[:2]
        self.ops.append({"op": "resnet", "in": ci, "out": co})
        self.norm_tensors(p + "norm1", key + n1, ci)
        self.conv(p + "conv1", key + c1)
        self.norm_tensors(p + "norm2", key + n2, co)
        self.conv(p + "conv2", key + c2)
        if ci != co:
            self.linear(p + "shortcut", key + sc)
        return co

    def down(self, key):
        """conv 3 x 3, stride 2, after a pad of the right column and the bottom row (zeros or reflected)."""
        p = f"ops.{len(self.ops)}."
        co, ci = self.conv(p + "conv", key)
        if co != ci:
            raise SystemExit(f"{key}: a downsample of {ci} -> {co} channels")
        self.ops.append({"op": "down", "channels": co})

    def attention(self, key, C, fused):
        """x += out(attention(q, k, v)), one head of C, q k v from norm(x); the query rows carry 1 / sqrt(C)."""
        p = f"ops.{len(self.ops)}."
        self.ops.append({"op": "attention", "channels": C})
        if fused:                                               # Wan: to_qkv, proj (1 x 1 convs)
            self.norm_tensors(p + "norm", key + "norm", C)
            wq = self.w(key + "to_qkv.weight").reshape(3 * C, C)
            bq = self.w(key + "to_qkv.bias")
            wo, bo = self.w(key + "proj.weight").reshape(C, C), self.w(key + "proj.bias")
        else:                                                   # diffusers Attention: to_q, to_k, to_v, to_out.0
            self.norm_tensors(p + "norm", key + "group_norm", C)
            wq = np.concatenate([self.w(key + f"to_{x}.weight") for x in "qkv"])
            bq = np.concatenate([self.w(key + f"to_{x}.bias") for x in "qkv"])
            wo, bo = self.w(key + "to_out.0.weight"), self.w(key + "to_out.0.bias")
        s = np.ones(3 * C)
        s[:C] = 1.0 / math.sqrt(C)
        self.add(p + "qkv.weight", wq * s[:, None], "gemm")
        self.add(p + "qkv.bias", bq * s, "f32")
        self.add(p + "out.weight", wo, "gemm")
        self.add(p + "out.bias", bo, "f32")

    def out(self, norm_key, conv_key, z, quant=None):
        """silu(norm_out(x)), then conv_out with quant_conv's mean half folded in: the posterior's mean, z channels
        (padded with zero outputs to a multiple of 16, the GEMM's)."""
        p = f"ops.{len(self.ops)}."
        k = self.w(conv_key + ".weight")
        if k.ndim == 5:
            k = k[:, :, -1]
        b = self.w(conv_key + ".bias")
        C = k.shape[1]
        if quant is not None:
            q = self.w(quant + ".weight")
            q = q.reshape(q.shape[0], q.shape[1])[:z]
            k, b = np.einsum("zk,kiyx->ziyx", q, k), q @ b + self.w(quant + ".bias")[:z]
        else:
            k, b = k[:z], b[:z]
        zp = -(-z // 16) * 16
        kp, bp = np.zeros((zp,) + k.shape[1:]), np.zeros(zp)
        kp[:z], bp[:z] = k, b
        self.ops.append({"op": "out", "in": C, "out": zp, "latent": z})
        self.norm_tensors(p + "norm", norm_key, C)
        self.add(p + "conv.weight", kp.transpose(0, 2, 3, 1).reshape(zp, 9 * C), "gemm")
        self.add(p + "conv.bias", bp, "f32")


def flux(w: Weights, z: int) -> Net:
    """diffusers AutoencoderKL / AutoencoderKLFlux2's Encoder: 4 DownEncoderBlock2D of 2 resnets (a downsample after
    the first 3), the mid block's resnet, attention and resnet, then GroupNorm, SiLU, conv_out (and quant_conv)."""
    n = Net(w, "group")
    n.conv_in("encoder.conv_in")
    for b in range(4):
        for r in range(2):
            n.resnet(f"encoder.down_blocks.{b}.resnets.{r}.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
        if w.has(f"encoder.down_blocks.{b}.downsamplers.0.conv.weight"):
            n.down(f"encoder.down_blocks.{b}.downsamplers.0.conv")
    C = n.resnet("encoder.mid_block.resnets.0.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
    n.attention("encoder.mid_block.attentions.0.", C, fused=False)
    n.resnet("encoder.mid_block.resnets.1.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
    n.out("encoder.conv_norm_out", "encoder.conv_out", z, "quant_conv" if w.has("quant_conv.weight") else None)
    return n


def wan21(w: Weights, z: int) -> Net:
    """AutoencoderKLQwenImage's QwenImageEncoder3d on the first frame: down_blocks is a flat list of resnets and
    resamples (a "resample" conv: a downsample), the mid block, RMS norm, SiLU, conv_out, quant_conv."""
    n = Net(w, "rms")
    n.conv_in("encoder.conv_in")
    i = 0
    while w.has(f"encoder.down_blocks.{i}.conv1.weight") or w.has(f"encoder.down_blocks.{i}.resample.1.weight"):
        k = f"encoder.down_blocks.{i}."
        if w.has(k + "conv1.weight"):
            n.resnet(k, "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
        else:
            n.down(k + "resample.1")
        i += 1
    C = n.resnet("encoder.mid_block.resnets.0.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
    n.attention("encoder.mid_block.attentions.0.", C, fused=True)
    n.resnet("encoder.mid_block.resnets.1.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
    n.out("encoder.norm_out", "encoder.conv_out", z, "quant_conv")
    return n


def wan22(w: Weights, z: int, temporal: list[bool]) -> Net:
    """AutoencoderKLQwenImage21's encoder (is_residual): per level a residual down block, x = downsample(resnets(x))
    + avg_down(x at the block's start); the avg_down of a level with temporal downsampling averages over a zero frame
    in front of the image too (QwenImage21AvgDown3D's pad), the last level's is the identity."""
    n = Net(w, "rms")
    C = n.conv_in("encoder.conv_in")
    i = 0
    while w.has(f"encoder.down_blocks.{i}.resnets.0.conv1.weight"):
        k = f"encoder.down_blocks.{i}."
        down = w.has(k + "downsampler.resample.1.weight")
        n.ops.append({"op": "save"})
        r = 0
        cin = C
        while w.has(f"{k}resnets.{r}.conv1.weight"):
            C = n.resnet(f"{k}resnets.{r}.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
            r += 1
        if down:
            n.down(k + "downsampler.resample.1")
        n.ops.append({"op": "avg_add", "in": cin, "out": C, "frames": 2 if down and temporal[i] else 1,
                      "factor": 2 if down else 1})
        i += 1
    C = n.resnet("encoder.mid_block.resnets.0.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
    n.attention("encoder.mid_block.attentions.0.", C, fused=True)
    n.resnet("encoder.mid_block.resnets.1.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
    n.out("encoder.norm_out", "encoder.conv_out", z, "quant_conv")
    return n


def h3(w: Weights, z: int) -> Net:
    """MiniMaxH3ImageEncoder3d on one frame: per level 2 resnets and a downsample where its spatial factor is 2, then
    GroupNorm, SiLU, conv_out, quant_conv."""
    n = Net(w, "group")
    n.conv_in("encoder.conv_in")
    b = 0
    while w.has(f"encoder.down_blocks.{b}.resnets.0.conv1.weight"):
        r = 0
        while w.has(f"encoder.down_blocks.{b}.resnets.{r}.conv1.weight"):
            n.resnet(f"encoder.down_blocks.{b}.resnets.{r}.", "norm1", "norm2", "conv1", "conv2", "conv_shortcut")
            r += 1
        if w.has(f"encoder.down_blocks.{b}.downsamplers.0.conv.weight"):
            n.down(f"encoder.down_blocks.{b}.downsamplers.0.conv")
        b += 1
    n.out("encoder.norm_out", "encoder.conv_out", z, "quant_conv")
    return n


def packing(z: int, patch: int, order: str, scale: np.ndarray, shift: np.ndarray) -> dict:
    """The entry's output stage: a token is patch x patch latents, its value k (order "c_dy_dx": c p^2 + dy p + dx,
    "dy_dx_c": (dy p + dx) z + c) is packed[k] out_scale[k] + out_shift[k]."""
    return {"latent_channels": z, "patch": patch, "order": order, "values": z * patch * patch, "scale_shift": (scale, shift)}


def by_channel(z: int, patch: int, order: str, a: np.ndarray) -> np.ndarray:
    """A per-channel vector as a per-packed-value one."""
    k = np.arange(z * patch * patch)
    return a[k // (patch * patch)] if order == "c_dy_dx" else a[k % z]


def build_model(model: str, vae: Path) -> tuple[Net, dict]:
    """The network and the entry's other keys for one model."""
    if vae.is_dir():
        cfg_path = vae / "config.json"
        weights = vae / "diffusion_pytorch_model.safetensors"
    else:
        cfg_path, weights = None, vae
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else {}
    w = Weights(weights, rename=model == "anima")
    zeros = {"padding": "zeros", "pixel_scale": [2 / 255] * 3, "pixel_shift": [-1.0] * 3}
    if model in ("klein", "flux3", "moss", "ideogram"):
        if cfg.get("_class_name") != "AutoencoderKLFlux2":
            raise SystemExit(f"{vae}: not an AutoencoderKLFlux2")
        z = cfg["latent_channels"]
        net = flux(w, z)
        order = "dy_dx_c" if model == "ideogram" else "c_dy_dx"
        # BatchNorm over the packed values (indexed the way the pipeline packs them): (x - mean) / sqrt(var + eps)
        s = np.sqrt(w("bn.running_var") + cfg["batch_norm_eps"])
        extra = zeros | {"norm": {"kind": "group", "groups": cfg["norm_num_groups"], "eps": 1e-6}, "scale": 8,
                         **packing(z, 2, order, 1 / s, -w("bn.running_mean") / s)}
    elif model == "zimage":
        if cfg.get("_class_name") != "AutoencoderKL":
            raise SystemExit(f"{vae}: not an AutoencoderKL")
        z = cfg["latent_channels"]
        net = flux(w, z)
        a, b = cfg["scaling_factor"], cfg["shift_factor"]
        extra = zeros | {"norm": {"kind": "group", "groups": cfg["norm_num_groups"], "eps": 1e-6}, "scale": 8,
                         **packing(z, 2, "dy_dx_c", np.full(4 * z, a), np.full(4 * z, -a * b))}
    elif model in ("anima", "krea2", "qwen21"):
        if model == "anima":                                     # a ComfyUI file: AutoencoderKLQwenImage's defaults
            cfg = {"_class_name": "AutoencoderKLQwenImage", "z_dim": 16,
                   "latents_mean": [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
                                    -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921],
                   "latents_std": [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
                                   2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]}
        z = cfg["z_dim"]
        mean, std = np.array(cfg["latents_mean"], np.float64), np.array(cfg["latents_std"], np.float64)
        if model == "qwen21":
            if cfg.get("_class_name") != "AutoencoderKLQwenImage21" or not cfg.get("is_residual") or cfg.get("patch_size"):
                raise SystemExit(f"{vae}: not the AutoencoderKLQwenImage21 this exporter knows")
            net = wan22(w, z, cfg["temperal_downsample"])
            patch, order, scale = 1, "c_dy_dx", int(cfg["scale_factor_spatial"])
            pixels = {"pixel_scale": [2 / 255] * 4, "pixel_shift": [-1.0] * 4}       # RGBA, alpha 255
        else:
            if cfg.get("_class_name") != "AutoencoderKLQwenImage":
                raise SystemExit(f"{vae}: not an AutoencoderKLQwenImage")
            net = wan21(w, z)
            patch, order, scale = 2, "dy_dx_c", 8
            pixels = {"pixel_scale": [2 / 255] * 3, "pixel_shift": [-1.0] * 3}
        extra = {"padding": "zeros", **pixels, "norm": {"kind": "rms"}, "scale": scale,
                 **packing(z, patch, order, by_channel(z, patch, order, 1 / std), by_channel(z, patch, order, -mean / std))}
    elif model == "h3":
        if cfg.get("_class_name") != "AutoencoderKLMiniMaxH3Image" or cfg.get("spatial_padding_mode") != "reflect":
            raise SystemExit(f"{vae}: not an AutoencoderKLMiniMaxH3Image")
        z = cfg["latent_channels"]
        net = h3(w, z)
        mean, std = np.array(cfg["latents_mean"], np.float64), np.array(cfg["latents_std"], np.float64)
        extra = {"padding": "reflect", "pixel_scale": [1 / (255 * s) for s in IMAGENET_STD],
                 "pixel_shift": [-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
                 "norm": {"kind": "group", "groups": cfg["norm_num_groups"], "eps": cfg["norm_eps"]},
                 "scale": math.prod(cfg["spatial_downsample_factors"]),
                 **packing(z, 2, "c_dy_dx", by_channel(z, 2, "c_dy_dx", 1 / std), by_channel(z, 2, "c_dy_dx", -mean / std)),
                 "tile": {"size": H3_TILE, "min_overlap": H3_OVERLAP}}
    else:
        raise SystemExit(f"unknown model {model}")
    left = w.unused(("encoder.", "quant_conv."))
    if left:
        raise SystemExit(f"{model}: encoder tensors not used: {left[:5]}")
    return net, extra


def stored(name: str, a: np.ndarray, kind: str):
    """(name, bytes, shape, dtype, layout) as written."""
    if kind == "gemm":
        return name, XM.pack(XM.bf16_bits(a.astype(np.float32))), list(a.shape), "bf16", "panel64"
    return name, np.ascontiguousarray(a, np.float32), list(a.shape), "f32", "taps_out" if kind == "taps_out" else "plain"


def build(model: str, vae: Path, bundle_dir: Path) -> list[str]:
    """Write vae_encoder.bin and the "vae_encoder" entry of bundle.json; returns the files."""
    net, extra = build_model(model, vae)
    scale, shift = extra.pop("scale_shift")
    net.add("out_scale", scale, "f32")
    net.add("out_shift", shift, "f32")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    with BIO.WeightsFile(bundle_dir / FILE, ALIGN) as wf:
        for t in net.tensors:
            name, a, shape, dtype, layout = stored(*t)
            index[name] = {"offset": wf.add(a), "shape": shape, "dtype": dtype, "layout": layout}
    entry = {"file": FILE, "kind": "conv_vae_encoder", "model": model, "in_channels": len(extra["pixel_scale"]),
             **extra, "ops": net.ops, "tensors": index}
    BIO.update_bundle(bundle_dir, {"vae_encoder": entry})
    return [FILE, "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--vae", required=True, help="the VAE's folder (config.json, diffusion_pytorch_model.safetensors), "
                                                "for anima its qwen_image_vae.safetensors")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    a = p.parse_args()
    out = Path(a.bundle).resolve()
    for name in build(a.model, Path(a.vae).resolve(), out):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

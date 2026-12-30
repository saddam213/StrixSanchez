r"""export_ltx25_vae: LTX-2.5's video VAE decoder for the engine's CPU decoder (diffusion/video/ltx25_vae.hpp).

    python utilities\dit-chain\export_ltx25_vae.py --vae <LTX-2.5\vae> --bundle <dir>

The VAE is diffusers' AutoencoderKLLTX2Video (vae/config.json, vae/diffusion_pytorch_model.safetensors, bf16); only
its decoder is exported (LTX2VideoDecoder3d as AutoencoderKLLTX2Video.decode runs it, untiled), and only the
configuration LTX-2.5 ships: non-causal, no timestep conditioning, no noise injection, no upsampler residuals, zero
spatial padding. The network, with PixRMS(x) = x / sqrt(mean_c(x^2) + 1e-8) per pixel (no weight) and every conv
3 x 3 x 3 with a bias, zero-padded in height and width and replicate-padded in time (the first and the last frame
once more):

  conv_in    latent_channels -> channels
  mid        `mid_resnets` resnets: x += conv2(SiLU(PixRMS(conv1(SiLU(PixRMS(x))))))
  blocks     each an upsampler, conv in -> channels * st * sh * sw then depth to space (channel c * S + (dt * sh +
             dy) * sw + dx goes to (c, f st + dt, y sh + dy, x sw + dx)) and the first st - 1 frames dropped, then
             `resnets` resnets at `channels`
  conv_out   SiLU(PixRMS(x)) -> out_channels * patch^2, unpatchified: channel c * patch^2 + i * patch + j is pixel
             (y patch + j, x patch + i) of RGB channel c (diffusers' permute puts the first patch index on x)

The pipeline (LTX2Pipeline): the DiT's normalized latents z, z * latents_std / scaling_factor + latents_mean,
vae.decode, then the video processor's (x * 0.5 + 0.5).clamp(0, 1), x 255, rounded, uint8. latents_std is stored
divided by scaling_factor (1.0 here).

    vae_decoder.bin  every tensor 64-byte aligned, in the order the decoder runs: the convs' weights bf16 as the
                   checkpoint holds them, packed for the GEMM; the biases, latents_mean and latents_std float32
    bundle.json    gets (or replaces) its "vae_video" entry: the file, each tensor's offset, shape, type and layout,
                   the network's sizes; the file is created if missing, its other keys are kept (it is read and
                   written back right after vae_decoder.bin, so that entries others add meanwhile stay)

Layouts ("shape" is PyTorch's):
  "conv3d64"  bf16: a Conv3d's weight [out, in, 3, 3, 3] as a GEMM matrix [out, 27 in], column k = tap * in + c with
              tap = (kt * 3 + ky) * 3 + kx, packed in groups of 64 outputs (the last one narrower when out % 64 != 0;
              out % 16 == 0), each [27 in / 2][width][2]: W[o, k] at (o // 64) * 64 * 27 in + (k // 2) * width * 2
              + (o % 64) * 2 + k % 2 (cpu_text.hpp's "panel64" over that matrix)
  "plain"     float32: a bias, latents_mean, latents_std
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
import export_moss_text as XM  # noqa: E402  (pack: the GEMM layout)
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = 64
STRIDES = {"spatiotemporal": [2, 2, 2], "temporal": [2, 1, 1], "spatial": [1, 2, 2]}
NORM_EPS = 1e-8                          # PerChannelRMSNorm's default, which every decoder norm uses


def config(path: Path) -> dict:
    """The decoder's structure from vae/config.json as LTX2VideoDecoder3d.__init__ derives it, checked against what
    the C++ decoder runs."""
    c = json.loads(path.read_text(encoding="utf-8"))
    if c.get("_class_name") != "AutoencoderKLLTX2Video":
        raise SystemExit(f"{path}: not an AutoencoderKLLTX2Video")
    n = len(c["decoder_layers_per_block"]) - 1
    as_list = lambda v, k: list(v) if isinstance(v, (list, tuple)) else [v] * k  # noqa: E731
    scaling = as_list(c["decoder_spatio_temporal_scaling"], n)
    noise = as_list(c["decoder_inject_noise"], n + 1)
    residual = as_list(c["upsample_residual"], n)
    unsupported = [k for k, bad in [
        ("decoder_causal", c["decoder_causal"]), ("timestep_conditioning", c["timestep_conditioning"]),
        ("decoder_inject_noise", any(noise)), ("upsample_residual", any(residual)),
        ("decoder_spatio_temporal_scaling", not all(scaling)), ("patch_size_t", c["patch_size_t"] != 1),
        ("decoder_spatial_padding_mode", c["decoder_spatial_padding_mode"] != "zeros")] if bad]
    if unsupported:
        raise SystemExit(f"{path}: {', '.join(unsupported)}: not what the decoder runs")
    # LTX2VideoDecoder3d: block_out_channels, layers_per_block and upsample_factor reversed, upsample_type as it is
    boc = list(reversed(c["decoder_block_out_channels"]))
    layers = list(reversed(c["decoder_layers_per_block"]))
    factor = list(reversed(c["upsample_factor"]))
    out = boc[0]
    blocks = []
    for i in range(len(boc)):
        cin, inp, out = out, out // factor[i], boc[i] // factor[i]
        if inp != out or out * factor[i] != cin:
            raise SystemExit(f"{path}: up block {i} has a conv_in resnet ({inp} -> {out}): not what the decoder runs")
        stride = STRIDES[c["upsample_type"][i]]
        blocks.append({"stride": stride, "in": cin, "channels": out, "resnets": layers[i + 1]})
    patch = c["patch_size"]
    scale = patch * math.prod(b["stride"][1] for b in blocks)
    temporal = math.prod(b["stride"][0] for b in blocks)
    if scale != c["spatial_compression_ratio"] or temporal != c["temporal_compression_ratio"]:
        raise SystemExit(f"{path}: compression {scale} x {temporal}, the config says "
                         f"{c['spatial_compression_ratio']} x {c['temporal_compression_ratio']}")
    return {"latent_channels": c["latent_channels"], "out_channels": c["out_channels"], "patch": patch,
            "scale": scale, "temporal_scale": temporal, "channels": boc[0], "mid_resnets": layers[0],
            "blocks": blocks, "scaling_factor": float(c["scaling_factor"])}


def bf16_bits(st: SafeTensors, name: str) -> np.ndarray:
    """A bf16 tensor's bits as stored."""
    f, meta = st._where[name]
    if meta["dtype"] != "BF16":
        raise SystemExit(f"{name} is {meta['dtype']}, bf16 expected")
    mm, base = st._maps[f]
    a, b = meta["data_offsets"]
    return np.asarray(mm[base + a:base + b]).view(np.uint16).reshape(meta["shape"])


def tensors(st: SafeTensors, c: dict) -> list[tuple[str, np.ndarray, list[int], str, str]]:
    """The decoder's tensors in the order it runs: (name, stored array, PyTorch shape, dtype, layout)."""
    out = []
    used = set()

    def plain(name: str, a: np.ndarray):
        out.append((name, np.ascontiguousarray(a, np.float32), list(a.shape), "f32", "plain"))

    def conv(name: str, key: str):
        w = bf16_bits(st, key + ".weight")
        o, i = w.shape[:2]
        if w.shape[2:] != (3, 3, 3):
            raise SystemExit(f"{key}: kernel {w.shape[2:]}, 3 x 3 x 3 expected")
        m = np.ascontiguousarray(w.transpose(0, 2, 3, 4, 1)).reshape(o, 27 * i)      # column tap * in + c
        out.append((name + ".weight", XM.pack(m), list(w.shape), "bf16", "conv3d64"))
        plain(name + ".bias", st.get(key + ".bias"))
        used.update({key + ".weight", key + ".bias"})

    def resnet(name: str, key: str):
        conv(name + ".conv1", key + ".conv1.conv")
        conv(name + ".conv2", key + ".conv2.conv")

    mean, std = st.get("latents_mean"), st.get("latents_std")
    plain("latents_mean", mean)
    plain("latents_std", (std.astype(np.float64) / c["scaling_factor"]).astype(np.float32))
    used.update({"latents_mean", "latents_std"})
    p = "decoder."
    conv("conv_in", p + "conv_in.conv")
    for r in range(c["mid_resnets"]):
        resnet(f"mid.{r}", f"{p}mid_block.resnets.{r}")
    for i, b in enumerate(c["blocks"]):
        conv(f"up.{i}.upsampler", f"{p}up_blocks.{i}.upsamplers.0.conv.conv")
        for r in range(b["resnets"]):
            resnet(f"up.{i}.{r}", f"{p}up_blocks.{i}.resnets.{r}")
    conv("conv_out", p + "conv_out.conv")

    # Every decoder tensor is used, the encoder's are not
    have = {k for k in st.names() if not k.startswith("encoder.")}
    if have != used:
        raise SystemExit(f"decoder: unused {sorted(have - used)[:5]}, missing {sorted(used - have)[:5]}")
    return out


def check(c: dict, ts: list) -> None:
    """The shapes the C++ decoder derives from the sizes."""
    shapes = {name: shape for name, _, shape, _, _ in ts}
    L, ch = c["latent_channels"], c["channels"]
    want = {"latents_mean": [L], "latents_std": [L], "conv_in.weight": [ch, L, 3, 3, 3], "conv_in.bias": [ch]}
    for r in range(c["mid_resnets"]):
        for k in ("conv1", "conv2"):
            want |= {f"mid.{r}.{k}.weight": [ch, ch, 3, 3, 3], f"mid.{r}.{k}.bias": [ch]}
    for i, b in enumerate(c["blocks"]):
        n = b["channels"] * math.prod(b["stride"])
        want |= {f"up.{i}.upsampler.weight": [n, b["in"], 3, 3, 3], f"up.{i}.upsampler.bias": [n]}
        for r in range(b["resnets"]):
            for k in ("conv1", "conv2"):
                want |= {f"up.{i}.{r}.{k}.weight": [b["channels"]] * 2 + [3, 3, 3], f"up.{i}.{r}.{k}.bias": [b["channels"]]}
    n = c["out_channels"] * c["patch"] ** 2
    want |= {"conv_out.weight": [n, c["blocks"][-1]["channels"], 3, 3, 3], "conv_out.bias": [n]}
    if set(want) != set(shapes):
        raise SystemExit(f"tensors: unexpected {sorted(set(shapes) - set(want))[:5]}, missing {sorted(set(want) - set(shapes))[:5]}")
    for name, shape in want.items():
        if shapes[name] != shape:
            raise SystemExit(f"{name}: shape {shapes[name]}, expected {shape}")


def build(vae: Path, bundle_dir: Path, file: str) -> list[str]:
    """Write the weights file and the "vae_video" entry of bundle.json; returns the files."""
    c = config(vae / "config.json")
    st = SafeTensors(vae / "diffusion_pytorch_model.safetensors")
    ts = tensors(st, c)
    check(c, ts)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    with BIO.WeightsFile(bundle_dir / file, ALIGN) as wf:
        for name, a, shape, dtype, layout in ts:
            a = np.ascontiguousarray(a, np.uint16 if dtype == "bf16" else np.float32)
            index[name] = {"offset": wf.add(a), "shape": shape, "dtype": dtype, "layout": layout}
    entry = {
        "file": file, "align": ALIGN, "kind": "ltx2_video_conv",
        # layouts: see the docstring; "shape" is PyTorch's
        "tensors": index,
        # latents_std is divided by it
        "folded": ["scaling_factor"],
        # LTX2VideoDecoder3d (see the docstring): conv_in to `channels`, `mid_resnets` resnets, the blocks (upsampler
        # in -> channels * st * sh * sw, depth to space, the first st - 1 frames dropped; `resnets` resnets), conv_out
        # to out_channels * patch^2 and the unpatchify; PixRMS eps norm_eps; convs 3 x 3 x 3, zero padding in space,
        # replicate padding in time
        "latent_channels": c["latent_channels"], "out_channels": c["out_channels"], "patch": c["patch"],
        "channels": c["channels"], "mid_resnets": c["mid_resnets"], "blocks": c["blocks"], "norm_eps": NORM_EPS,
        # the DiT's tokens: a latent (f, y, x) each, frames 8 (F - 1) + 1, pixels scale a latent
        "scale": c["scale"], "temporal_scale": c["temporal_scale"],
        # then, as LTX2Pipeline's video processor: (x * 0.5 + 0.5).clamp(0, 1), x 255, rounded to uint8
    }
    BIO.update_bundle(bundle_dir, {"vae_video": entry})
    return [file, "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--vae", required=True, help="the VAE's directory (config.json, diffusion_pytorch_model.safetensors)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--file", default="vae_decoder.bin", help="the weights file in the bundle (default vae_decoder.bin)")
    a = p.parse_args()
    vae, out = Path(a.vae).resolve(), Path(a.bundle).resolve()
    if not (vae / "diffusion_pytorch_model.safetensors").exists():
        raise SystemExit(f"{vae} has no diffusion_pytorch_model.safetensors")
    for name in build(vae, out, a.file):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

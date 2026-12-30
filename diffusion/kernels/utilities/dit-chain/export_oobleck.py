r"""export_oobleck: ACE-Step 1.5's audio VAE decoder (or encoder) for the engine's CPU decoder and encoder
(diffusion/common/oobleck.hpp).

    python utilities\dit-chain\export_oobleck.py --vae <Ace-Step1.5\vae> --bundle <dir> [--encoder]

The VAE is diffusers' AutoencoderOobleck (vae/config.json, vae/diffusion_pytorch_model.safetensors, bf16); its
decoder is exported (OobleckDecoder: conv1, five OobleckDecoderBlocks, snake1, conv2), or with --encoder its encoder
instead (OobleckEncoder: conv1, five OobleckEncoderBlocks, snake1, conv2; see ENCODER below). Every convolution is weight-
normed (torch.nn.utils.weight_norm, dim 0): W = v g / ||v||, the norm over all of v's axes but the first, which is
the output channel of a Conv1d ([out, in, k]) and the input channel of a ConvTranspose1d ([in, out, k]). The fold
is done here and stored exactly: v as the checkpoint's bf16 and the factor g / ||v|| per channel as float32
(computed in float64), W = v * scale; conv2 (2 outputs) is stored folded, float32. Snake1d's log-scale parameters
are stored as the forward uses them: exp(alpha) and 1 / (exp(beta) + 1e-9), float32 as torch computes them.

    vae_decoder.bin  every tensor 64-byte aligned, in the order the decoder runs
    bundle.json    gets (or replaces) its "vae_audio" entry: the file, each tensor's offset, shape, type and
                   layout, the network's sizes and the pipeline's post-processing; the file is created if missing
                   and its other keys are kept

Layouts ("shape" is PyTorch's):
  "conv64"   bf16: a Conv1d's v [out, in, k] for the decoder's GEMM, in groups of 64 outputs, each [k * in][64]:
             row tap * in + c holds v[o, c, tap] for the group's 64 outputs o (out % 64 == 0)
  "convt64"  bf16: a ConvTranspose1d's v [in, out, 2s] (stride s) as s GEMMs, one per output phase p (output t
             with (t + pad) % s == p, pad = ceil(s / 2)), each a conv64 matrix of 2 taps: tap 0 reads input
             q = (t + pad) // s with v[:, :, p], tap 1 reads q - 1 with v[:, :, p + s]: [s][out / 64][2 in][64]
  "scale"    float32: g / ||v|| per output channel of a Conv1d ([out]), per input channel of a ConvTranspose1d
             ([in])
  "taps"     float32: conv2's folded weight [out, in, k] as [k][out][in]
  "snake"    float32 [2, channels]: exp(alpha), then 1 / (exp(beta) + 1e-9)
  "plain"    float32: a bias

ENCODER (--encoder): the audio-to-audio tasks' source and reference audio to latents (pipeline_ace_step.py
prepare_src_latents, prepare_reference_audio_latents: vae.encode(audio).latent_dist).

    vae_encoder.bin  every tensor 64-byte aligned, in the order the encoder runs
    bundle.json      gets (or replaces) its "vae_audio_encoder" entry, its other keys are kept

  conv1 (kernel 7, audio channels -> channels), a block per downsampling ratio s (OobleckEncoderBlock: three
  residual units of dilation 1, 3, 9 at the block's input width, snake1, then conv1 of kernel 2s, stride s, padding
  ceil(s / 2) to channels * channel_multiples[i + 1]: stored "conv64" as a conv of 2s taps, the engine reads it as one
  tap of 2s rows), snake1, conv2 (kernel 3, padding 1, channels * multiple -> 2 latent channels: mean then scale).
  Every conv has a bias here, conv2 included, and is stored as conv64 + scale + bias.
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
from safetensors_np import SafeTensors  # noqa: E402

ALIGN = 64
GROUP = 64
KERNEL = 7                    # the residual units' and the first / last convs' kernel
DILATIONS = [1, 3, 9]         # OobleckDecoderBlock's res_unit1..3
PEAK_DB = -1.0                # pipeline_ace_step.py: the decoded audio is peak-normalized to -1 dBFS
OUT_KERNEL = 3                # OobleckEncoder's conv2
STD_OFFSET = 1e-4             # OobleckDiagonalGaussianDistribution: std = softplus(scale) + 1e-4
ENCODER_FILE = "vae_encoder.bin"


def config(path: Path) -> dict:
    """The decoder's sizes from vae/config.json, checked against what the C++ decoder runs."""
    c = json.loads(path.read_text(encoding="utf-8"))
    if c.get("_class_name") != "AutoencoderOobleck":
        raise SystemExit(f"{path}: not an AutoencoderOobleck")
    down = c["downsampling_ratios"]
    if any(s % 2 for s in down) or len(c["channel_multiples"]) != len(down):
        raise SystemExit(f"{path}: odd strides or a channel multiple per stride expected")
    return {"channels": c["decoder_channels"], "channel_multiples": c["channel_multiples"],
            "upsampling_ratios": down[::-1], "latent_channels": c["decoder_input_channels"],
            "audio_channels": c["audio_channels"], "sample_rate": c["sampling_rate"], "hop": math.prod(down)}


def bf16_bits(st: SafeTensors, name: str) -> np.ndarray:
    """A bf16 tensor's bits as stored."""
    f, meta = st._where[name]
    if meta["dtype"] != "BF16":
        raise SystemExit(f"{name} is {meta['dtype']}, bf16 expected")
    mm, base = st._maps[f]
    a, b = meta["data_offsets"]
    return np.asarray(mm[base + a:base + b]).view(np.uint16).reshape(meta["shape"])


def weight_norm(st: SafeTensors, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """A weight-normed conv's v (bf16 bits) and g / ||v|| per channel of axis 0 (float64 to float32)."""
    v = st.get(prefix + ".weight_v").astype(np.float64)
    g = st.get(prefix + ".weight_g").astype(np.float64).reshape(-1)
    norm = np.sqrt((v * v).sum(axis=tuple(range(1, v.ndim))))
    return bf16_bits(st, prefix + ".weight_v"), (g / norm).astype(np.float32)


def snake(st: SafeTensors, prefix: str) -> np.ndarray:
    """Snake1d's parameters as its forward uses them, [2, channels] float32."""
    alpha = st.get(prefix + ".alpha").reshape(-1)
    beta = st.get(prefix + ".beta").reshape(-1)
    a = np.exp(alpha)
    ib = np.float32(1.0) / (np.exp(beta) + np.float32(1e-9))
    return np.stack([a, ib]).astype(np.float32)


def conv64(w: np.ndarray) -> np.ndarray:
    """A Conv1d's weight [out, in, k] as [out / 64][k * in][64]."""
    out, inp, k = w.shape
    if out % GROUP:
        raise SystemExit(f"a conv of {out} outputs cannot be packed")
    t = w.transpose(2, 1, 0).reshape(k * inp, out)                       # row tap * in + c
    return np.ascontiguousarray(t.reshape(k * inp, out // GROUP, GROUP).transpose(1, 0, 2))


def convt64(w: np.ndarray, s: int) -> np.ndarray:
    """A ConvTranspose1d's weight [in, out, 2s] as [s][out / 64][2 in][64] (see the docstring)."""
    inp, out, k = w.shape
    if k != 2 * s:
        raise SystemExit(f"a transposed conv of kernel {k} and stride {s}")
    phases = [conv64(np.stack([w[:, :, p], w[:, :, p + s]], axis=2).transpose(1, 0, 2)) for p in range(s)]
    return np.stack(phases)


def tensors(st: SafeTensors, c: dict) -> list[tuple[str, np.ndarray, list[int], str]]:
    """The decoder's tensors in the order it runs: (name, stored array, PyTorch shape, layout)."""
    p = "decoder."
    out = []

    def conv(name: str):
        v, scale = weight_norm(st, p + name)
        out.append((name + ".weight", conv64(v), list(v.shape), "conv64"))
        out.append((name + ".scale", scale, [v.shape[0]], "scale"))
        out.append((name + ".bias", st.get(p + name + ".bias"), [v.shape[0]], "plain"))

    def act(name: str):
        a = snake(st, p + name)
        out.append((name, a, list(a.shape), "snake"))

    conv("conv1")
    for i, s in enumerate(c["upsampling_ratios"]):
        b = f"block.{i}."
        act(b + "snake1")
        v, scale = weight_norm(st, p + b + "conv_t1")
        out.append((b + "conv_t1.weight", convt64(v, s), list(v.shape), "convt64"))
        out.append((b + "conv_t1.scale", scale, [v.shape[0]], "scale"))
        out.append((b + "conv_t1.bias", st.get(p + b + "conv_t1.bias"), [v.shape[1]], "plain"))
        for r in range(1, len(DILATIONS) + 1):
            u = f"{b}res_unit{r}."
            act(u + "snake1")
            conv(u + "conv1")
            act(u + "snake2")
            conv(u + "conv2")
    act("snake1")
    v = st.get(p + "conv2.weight_v").astype(np.float64)
    g = st.get(p + "conv2.weight_g").astype(np.float64)
    w = (v * (g / np.sqrt((v * v).sum(axis=(1, 2), keepdims=True)))).astype(np.float32)
    out.append(("conv2.weight", np.ascontiguousarray(w.transpose(2, 0, 1)), list(w.shape), "taps"))

    # Every decoder tensor is used
    used = set()
    for name, _, _, layout in out:
        if layout in ("conv64", "convt64", "taps"):
            used |= {p + name[:-len("weight")] + "weight_v", p + name[:-len("weight")] + "weight_g"}
        elif layout == "snake":
            used |= {p + name + ".alpha", p + name + ".beta"}
        elif layout == "plain":
            used.add(p + name)
    have = {k for k in st.names() if k.startswith(p)}
    if have != used:
        raise SystemExit(f"decoder: unused {sorted(have - used)[:5]}, missing {sorted(used - have)[:5]}")
    return out


def check(c: dict, ts: list) -> None:
    """The shapes the C++ decoder derives from the sizes."""
    mult = [1] + c["channel_multiples"]
    n = len(c["upsampling_ratios"])
    shapes = {name: shape for name, _, shape, _ in ts}
    want = {"conv1.weight": [c["channels"] * mult[-1], c["latent_channels"], KERNEL],
            "conv2.weight": [c["audio_channels"], c["channels"], KERNEL]}
    for i, s in enumerate(c["upsampling_ratios"]):
        cin, cout = c["channels"] * mult[n - i], c["channels"] * mult[n - i - 1]
        want[f"block.{i}.conv_t1.weight"] = [cin, cout, 2 * s]
        for r in range(1, len(DILATIONS) + 1):
            want[f"block.{i}.res_unit{r}.conv1.weight"] = [cout, cout, KERNEL]
            want[f"block.{i}.res_unit{r}.conv2.weight"] = [cout, cout, 1]
    for name, shape in want.items():
        if shapes.get(name) != shape:
            raise SystemExit(f"{name}: shape {shapes.get(name)}, expected {shape}")


def encoder_tensors(st: SafeTensors, c: dict) -> list[tuple[str, np.ndarray, list[int], str]]:
    """The encoder's tensors in the order it runs: (name, stored array, PyTorch shape, layout)."""
    p = "encoder."
    out = []

    def conv(name: str):
        v, scale = weight_norm(st, p + name)
        out.append((name + ".weight", conv64(v), list(v.shape), "conv64"))
        out.append((name + ".scale", scale, [v.shape[0]], "scale"))
        out.append((name + ".bias", st.get(p + name + ".bias"), [v.shape[0]], "plain"))

    def act(name: str):
        a = snake(st, p + name)
        out.append((name, a, list(a.shape), "snake"))

    conv("conv1")
    for i in range(len(c["downsampling_ratios"])):
        b = f"block.{i}."
        for r in range(1, len(DILATIONS) + 1):
            u = f"{b}res_unit{r}."
            act(u + "snake1")
            conv(u + "conv1")
            act(u + "snake2")
            conv(u + "conv2")
        act(b + "snake1")
        conv(b + "conv1")
    act("snake1")
    conv("conv2")

    used = set()
    for name, _, _, layout in out:
        if layout == "conv64":
            used |= {p + name[:-len("weight")] + "weight_v", p + name[:-len("weight")] + "weight_g"}
        elif layout == "snake":
            used |= {p + name + ".alpha", p + name + ".beta"}
        elif layout == "plain":
            used.add(p + name)
    have = {k for k in st.names() if k.startswith(p)}
    if have != used:
        raise SystemExit(f"encoder: unused {sorted(have - used)[:5]}, missing {sorted(used - have)[:5]}")
    return out


def encoder_check(c: dict, ts: list) -> None:
    """The shapes the C++ encoder derives from the sizes."""
    mult = [1] + c["channel_multiples"]
    shapes = {name: shape for name, _, shape, _ in ts}
    want = {"conv1.weight": [c["channels"], c["audio_channels"], KERNEL],
            "conv2.weight": [2 * c["latent_channels"], c["channels"] * mult[-1], OUT_KERNEL]}
    for i, s in enumerate(c["downsampling_ratios"]):
        cin, cout = c["channels"] * mult[i], c["channels"] * mult[i + 1]
        want[f"block.{i}.conv1.weight"] = [cout, cin, 2 * s]
        for r in range(1, len(DILATIONS) + 1):
            want[f"block.{i}.res_unit{r}.conv1.weight"] = [cin, cin, KERNEL]
            want[f"block.{i}.res_unit{r}.conv2.weight"] = [cin, cin, 1]
    for name, shape in want.items():
        if shapes.get(name) != shape:
            raise SystemExit(f"{name}: shape {shapes.get(name)}, expected {shape}")


def build_encoder(vae: Path, bundle_dir: Path) -> list[str]:
    """Write vae_encoder.bin and the "vae_audio_encoder" entry of bundle.json; returns the files."""
    raw = json.loads((vae / "config.json").read_text(encoding="utf-8"))
    config(vae / "config.json")                                          # the same checks as the decoder's
    c = {"channels": raw["encoder_hidden_size"], "channel_multiples": raw["channel_multiples"],
         "downsampling_ratios": raw["downsampling_ratios"], "latent_channels": raw["decoder_input_channels"],
         "audio_channels": raw["audio_channels"], "sample_rate": raw["sampling_rate"],
         "hop": math.prod(raw["downsampling_ratios"])}
    st = SafeTensors(vae / "diffusion_pytorch_model.safetensors")
    ts = encoder_tensors(st, c)
    encoder_check(c, ts)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    with BIO.WeightsFile(bundle_dir / ENCODER_FILE, ALIGN) as wf:
        for name, a, shape, layout in ts:
            bf16 = layout == "conv64"
            a = np.ascontiguousarray(a, np.uint16 if bf16 else np.float32)
            index[name] = {"offset": wf.add(a), "shape": shape, "dtype": "bf16" if bf16 else "f32", "layout": layout}
    entry = {
        "file": ENCODER_FILE, "align": ALIGN, "kind": "oobleck",
        # layouts: see the docstring; "shape" is PyTorch's
        "tensors": index,
        # OobleckEncoder: conv1 (kernel 7) to channels, a block per downsampling ratio s (residual units of the
        # dilations at the block's input width, snake, conv of kernel 2s and stride s to channels * channel_multiples[i]),
        # snake, conv2 (kernel out_kernel) to 2 latent_channels: the latent distribution's mean, then its scale
        "channels": c["channels"], "channel_multiples": c["channel_multiples"],
        "downsampling_ratios": c["downsampling_ratios"], "dilations": DILATIONS, "kernel": KERNEL,
        "out_kernel": OUT_KERNEL,
        # audio [samples, audio_channels] interleaved at sample_rate -> latents [samples // hop, latent_channels]:
        # mean, or mean + (softplus(scale) + std_offset) noise (latent_dist.sample())
        "latent_channels": c["latent_channels"], "audio_channels": c["audio_channels"],
        "sample_rate": c["sample_rate"], "hop": c["hop"], "std_offset": STD_OFFSET,
    }
    BIO.update_bundle(bundle_dir, {"vae_audio_encoder": entry})
    return [ENCODER_FILE, "bundle.json"]


def build(vae: Path, bundle_dir: Path) -> list[str]:
    """Write vae_decoder.bin and the "vae_audio" entry of bundle.json; returns the files."""
    c = config(vae / "config.json")
    st = SafeTensors(vae / "diffusion_pytorch_model.safetensors")
    ts = tensors(st, c)
    check(c, ts)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    with BIO.WeightsFile(bundle_dir / "vae_decoder.bin", ALIGN) as wf:
        for name, a, shape, layout in ts:
            bf16 = layout in ("conv64", "convt64")
            a = np.ascontiguousarray(a, np.uint16 if bf16 else np.float32)
            index[name] = {"offset": wf.add(a), "shape": shape, "dtype": "bf16" if bf16 else "f32", "layout": layout}
    entry = {
        "file": "vae_decoder.bin", "align": ALIGN, "kind": "oobleck",
        # layouts: see the docstring; "shape" is PyTorch's
        "tensors": index,
        # OobleckDecoder: conv1 (kernel 7) to channels * channel_multiples[-1], a block per upsampling ratio (snake,
        # transposed conv, residual units of the dilations), snake, conv2 (kernel 7, no bias) to the audio channels
        "channels": c["channels"], "channel_multiples": c["channel_multiples"],
        "upsampling_ratios": c["upsampling_ratios"], "dilations": DILATIONS, "kernel": KERNEL,
        # latents [frames, latent_channels] (the DiT's [T, C]; the pipeline transposes them to the VAE's [C, T]),
        # hop audio samples a frame
        "latent_channels": c["latent_channels"], "audio_channels": c["audio_channels"],
        "sample_rate": c["sample_rate"], "hop": c["hop"],
        # pipeline_ace_step.py after vae.decode: divide by the peak if it is over 1, then scale to this peak
        "peak_db": PEAK_DB,
    }
    BIO.update_bundle(bundle_dir, {"vae_audio": entry})
    return ["vae_decoder.bin", "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--vae", required=True, help="the VAE's directory (config.json, diffusion_pytorch_model.safetensors)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    p.add_argument("--encoder", action="store_true",
                   help="export the encoder (vae_encoder.bin, \"vae_audio_encoder\") instead of the decoder")
    a = p.parse_args()
    vae, out = Path(a.vae).resolve(), Path(a.bundle).resolve()
    if not (vae / "diffusion_pytorch_model.safetensors").exists():
        raise SystemExit(f"{vae} has no diffusion_pytorch_model.safetensors")
    for name in (build_encoder if a.encoder else build)(vae, out):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""export_h3_audio: MiniMax-H3's audio VAE decoder for the engine's CPU decoder (diffusion/video/h3v_audio.hpp), the sound of
a MiniMax-H3-Video.

    python utilities\dit-chain\export_h3_audio.py --vae <minimax_h3_audio_vae_fp32.safetensors | audio_vae dir> --bundle <dir>

The VAE is diffusers' AutoencoderKLMiniMaxH3Audio (MiniMaxAI/MiniMax-H3 audio_vae/, weight-normed: weight_g /
weight_v) or Comfy-Org/MiniMax-H3's vae/minimax_h3_audio_vae_fp32.safetensors (the same names, the norm folded into
plain weights, latents_mean / latents_std as tensors). Only the decode path is exported, all of it float32 (the
checkpoint is fp32 and diffusers keeps it so: bf16 "degrades audibly"):

  dec_in_proj (1x1 conv, 32 -> 2048), the BigVGAN decoder: conv_pre (kernel 7, 2048 -> 1024), per upsampling rate s
  a ConvTranspose1d (kernel K, stride s, padding (K - s) / 2) that halves the channels and three AMP blocks in
  parallel (kernels 3, 7, 11; their mean), each three pairs (an alias-free SnakeBeta, a conv of dilation d; another,
  a conv of dilation 1) added to its input; then an alias-free SnakeBeta, conv_post (kernel 7, 8 -> 1, no bias) and a
  clamp to [-1, 1]. Alias-free SnakeBeta: up x2 (a transposed depthwise conv of the 12-tap Kaiser-sinc filter, times
  2, replicate padding), x + 1 / (exp(beta) + 1e-9) sin(exp(alpha) x)^2, down x2 (the same filter, stride 2,
  replicate padding). Every filter of the checkpoint is the same 12 taps, stored once.

    vae_decoder_audio.bin  every tensor 64-byte aligned, in the order the decoder runs
    bundle.json            gets (or replaces) its "vae_audio" entry, its other keys are kept

Layouts ("shape" is PyTorch's; every tensor float32):
  "conv64"    a Conv1d's weight [out, in, k] for the decoder's GEMM, in groups of 64 outputs, each [k * in][64]: row
              tap * in + c holds w[o, c, tap] for the group's 64 outputs o (out % 64 == 0)
  "kio"       a Conv1d's weight of fewer than 64 outputs as [k][in][out]
  "convt64"   a ConvTranspose1d's weight [in, out, K] (stride s, pad (K - s) / 2) as s GEMMs, one per output phase p
              (output t with (t + pad) % s == p), each a conv64 matrix of 2 taps: tap 0 reads input q = (t + pad) // s
              with w[:, :, p], tap 1 reads q - 1 with w[:, :, p + s] (zeros where p + s >= K): [s][out / 64][2 in][64]
  "convtkio"  the same for fewer than 64 outputs: [s][2][in][out]
  "snake"     [2, channels]: exp(alpha), then 1 / (exp(beta) + 1e-9), as torch computes them in fp32
  "taps"      conv_post's weight [out, in, k] as [k][out][in]
  "plain"     a bias, the filter, latents_mean / latents_std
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
FILE = "vae_decoder_audio.bin"
LATENTS_PER_SECOND = 40       # 32 kHz / hop 800

# AutoencoderKLMiniMaxH3Audio's defaults (the released config.json has the same)
DEFAULTS = {"latent_dim": 2048, "latent_channels": 32, "decoder_dim": 1024,
            "decoder_rates": [5, 5, 2, 2, 2, 2, 2], "decoder_kernel_sizes": [9, 9, 4, 4, 4, 4, 4],
            "resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "sampling_rate": 32000}


def open_vae(path: Path) -> tuple[SafeTensors, dict, np.ndarray, np.ndarray]:
    """The checkpoint, its sizes and its latents' mean and std."""
    if path.is_dir():
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        st = SafeTensors(path / "diffusion_pytorch_model.safetensors")
        mean, std = np.array(cfg["latents_mean"], np.float32), np.array(cfg["latents_std"], np.float32)
    else:
        st = SafeTensors(path)
        cfg = {}
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            meta = json.loads(f.read(n)).get("__metadata__", {})
        if "minimax_h3_audio_vae" in meta:
            kw = json.loads(meta["minimax_h3_audio_vae"]).get("kwargs", {})
            cfg = {k: kw[k] for k in ("latent_dim", "decoder_dim", "decoder_rates") if k in kw}
        mean, std = st.get("latents_mean").astype(np.float32), st.get("latents_std").astype(np.float32)
    c = DEFAULTS | {k: cfg[k] for k in DEFAULTS if k in cfg}
    if math.prod(c["decoder_rates"]) * LATENTS_PER_SECOND != c["sampling_rate"]:
        raise SystemExit(f"rates {c['decoder_rates']} at {c['sampling_rate']} Hz are not {LATENTS_PER_SECOND} latents a second")
    return st, c, mean, std


def weight(st: SafeTensors, name: str) -> np.ndarray:
    """A conv's weight, weight norm folded (dim 0) in float64 where the checkpoint has it unfolded."""
    if name + ".weight" in st._where:
        return st.get(name + ".weight")
    v = st.get(name + ".weight_v").astype(np.float64)
    g = st.get(name + ".weight_g").astype(np.float64)
    norm = np.sqrt((v * v).sum(axis=tuple(range(1, v.ndim)), keepdims=True))
    return (v * g / norm).astype(np.float32)


def conv64(w: np.ndarray) -> np.ndarray:
    """A Conv1d's weight [out, in, k] as [out / 64][k * in][64]."""
    out, inp, k = w.shape
    t = w.transpose(2, 1, 0).reshape(k * inp, out)
    return np.ascontiguousarray(t.reshape(k * inp, out // GROUP, GROUP).transpose(1, 0, 2))


def phases(w: np.ndarray, s: int) -> list[np.ndarray]:
    """A ConvTranspose1d's weight [in, out, K] as s Conv1d weights [out, in, 2] (tap 0: q, tap 1: q - 1)."""
    inp, out, k = w.shape
    zero = np.zeros((inp, out), np.float32)
    return [np.stack([w[:, :, p], w[:, :, p + s] if p + s < k else zero], axis=2).transpose(1, 0, 2) for p in range(s)]


def snake(st: SafeTensors, prefix: str) -> np.ndarray:
    a = np.exp(st.get(prefix + ".alpha").reshape(-1).astype(np.float32))
    ib = np.float32(1.0) / (np.exp(st.get(prefix + ".beta").reshape(-1).astype(np.float32)) + np.float32(1e-9))
    return np.stack([a, ib]).astype(np.float32)


def tensors(st: SafeTensors, c: dict, mean: np.ndarray, std: np.ndarray):
    """The decoder's tensors in the order it runs: (name, stored array, PyTorch shape, layout)."""
    out, used = [], set()
    filters = []

    def conv(src: str, name: str):
        w = weight(st, src)
        used.update({src + ".weight", src + ".weight_v", src + ".weight_g"})
        o = w.shape[0]
        out.append((name + ".weight", conv64(w) if o % GROUP == 0 else np.ascontiguousarray(w.transpose(2, 1, 0)),
                    list(w.shape), "conv64" if o % GROUP == 0 else "kio"))
        out.append((name + ".bias", st.get(src + ".bias"), [o], "plain"))
        used.add(src + ".bias")

    def act(src: str, name: str):
        a = snake(st, src + ".act")
        used.update({src + ".act.alpha", src + ".act.beta"})
        out.append((name, a, list(a.shape), "snake"))
        for f in ("upsample.filter", "downsample.lowpass.filter"):
            filters.append(st.get(f"{src}.{f}").reshape(-1))
            used.add(f"{src}.{f}")

    conv("dec_in_proj", "dec_in_proj")
    conv("decoder.conv_pre", "conv_pre")
    ch = c["decoder_dim"]
    nk = len(c["resblock_kernel_sizes"])
    for i, (s, k) in enumerate(zip(c["decoder_rates"], c["decoder_kernel_sizes"])):
        src = f"decoder.ups.{i}.0"
        w = weight(st, src)
        used.update({src + ".weight", src + ".weight_v", src + ".weight_g", src + ".bias"})
        if list(w.shape) != [ch, ch // 2, k] or (k - s) % 2:
            raise SystemExit(f"{src}: shape {list(w.shape)}, expected {[ch, ch // 2, k]} with K - s even")
        ch //= 2
        if ch % GROUP == 0:
            packed = np.stack([conv64(p) for p in phases(w, s)])
            layout = "convt64"
        else:
            packed = np.stack([np.ascontiguousarray(p.transpose(2, 1, 0)) for p in phases(w, s)])
            layout = "convtkio"
        out.append((f"ups.{i}.weight", packed, list(w.shape), layout))
        out.append((f"ups.{i}.bias", st.get(src + ".bias"), [ch], "plain"))
        for j, (kk, dil) in enumerate(zip(c["resblock_kernel_sizes"], c["resblock_dilation_sizes"])):
            r = f"decoder.resblocks.{i * nk + j}"
            for d in range(len(dil)):
                act(f"{r}.activations.{2 * d}", f"res.{i}.{j}.{d}.act1")
                conv(f"{r}.convs1.{d}", f"res.{i}.{j}.{d}.conv1")
                act(f"{r}.activations.{2 * d + 1}", f"res.{i}.{j}.{d}.act2")
                conv(f"{r}.convs2.{d}", f"res.{i}.{j}.{d}.conv2")
    act("decoder.activation_post", "act_post")
    w = weight(st, "decoder.conv_post")
    used.update({"decoder.conv_post.weight", "decoder.conv_post.weight_v", "decoder.conv_post.weight_g"})
    out.append(("conv_post.weight", np.ascontiguousarray(w.transpose(2, 0, 1)), list(w.shape), "taps"))

    # every alias-free activation has the same filter, up and down
    f0 = filters[0]
    if any(f.shape != f0.shape or np.any(f != f0) for f in filters):
        raise SystemExit("the activations' filters differ: the decoder stores one")
    out.append(("filter", f0.astype(np.float32), [int(f0.size)], "plain"))
    out.append(("latents_mean", mean, [int(mean.size)], "plain"))
    out.append(("latents_std", std, [int(std.size)], "plain"))

    have = {k for k in st.names() if k.startswith(("decoder.", "dec_in_proj."))}
    if have - used:
        raise SystemExit(f"decoder: unused {sorted(have - used)[:5]}")
    return out


def build(vae: Path, bundle_dir: Path) -> list[str]:
    """Write vae_decoder_audio.bin and the "vae_audio" entry of bundle.json; returns the files."""
    st, c, mean, std = open_vae(vae)
    ts = tensors(st, c, mean, std)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    with BIO.WeightsFile(bundle_dir / FILE, ALIGN) as wf:
        for name, a, shape, layout in ts:
            index[name] = {"offset": wf.add(np.ascontiguousarray(a, np.float32)), "shape": shape, "dtype": "f32",
                           "layout": layout}
    entry = {
        "file": FILE, "align": ALIGN, "kind": "bigvgan",
        # layouts: see the docstring; "shape" is PyTorch's
        "tensors": index,
        # dec_in_proj to latent_dim, conv_pre (kernel 7) to channels, per upsampling rate a transposed conv (its
        # kernel, padding (kernel - rate) / 2) that halves the channels and the AMP blocks (resblock kernels and
        # dilations), the alias-free SnakeBeta (filter_taps, x2), conv_post (kernel 7) to one channel, clamp
        "latent_channels": c["latent_channels"], "latent_dim": c["latent_dim"], "channels": c["decoder_dim"],
        "upsample_rates": c["decoder_rates"], "upsample_kernels": c["decoder_kernel_sizes"],
        "resblock_kernels": c["resblock_kernel_sizes"], "resblock_dilations": c["resblock_dilation_sizes"],
        "kernel": 7, "filter_taps": int(ts[-3][1].size),
        # the DiT's normalized latents x latents_std + latents_mean; mono, run once per stereo channel (the video's
        # audio rows: the left channel's latents, then the right's); hop samples a latent at sample_rate
        "audio_channels": 2, "sample_rate": c["sampling_rate"], "hop": math.prod(c["decoder_rates"]),
        "latents_per_second": LATENTS_PER_SECOND,
    }
    BIO.update_bundle(bundle_dir, {"vae_audio": entry})
    return [FILE, "bundle.json"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--vae", required=True,
                   help="minimax_h3_audio_vae_fp32.safetensors, or the audio_vae directory (config.json, safetensors)")
    p.add_argument("--bundle", required=True, help="the bundle directory (created if missing)")
    a = p.parse_args()
    vae, out = Path(a.vae).resolve(), Path(a.bundle).resolve()
    for name in build(vae, out):
        print(f"{name}: {(out / name).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

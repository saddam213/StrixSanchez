r"""export_sa3_bundle: Stable Audio 3's bundle description (stableaudio_pipeline.py), for a model read from audio.cpp's
GGUF file. There is no model folder: the engine packs the weights from the GGUF at first load (diffusion\music\sa3_pack.cpp)
into a cache beside the file, and reads the bundle's small files from the library's kernel set. This script writes
those small files into the kernel set folder (pack-kernels.ps1 ships every file of it):

    model_bundle.json     the bundle.json of every Stable Audio 3 GGUF of the family: family, kind "audio", the layout
                          hash (the kernel set's), the buckets' schedules (schedule_t<N>.json, written by
                          export_flex_kernels.py), the weights' table in transformer.bin (name -> {offset, bytes}, fixed
                          by the shapes), the host tensors' table in transformer_host.bin (fp32), the MOD layout, the
                          scheduler, the audio settings and the CPU parts' entries (read from the GGUF)

With --pack <folder> it also packs a GGUF the way the engine does, in Python (the reference the C++ packer is compared
with byte for byte): transformer.bin, transformer_host.bin, params.bin.

    refenv\Scripts\python.exe export_sa3_bundle.py --kernels <kernel set folder> [--pack <folder> --gguf <file>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPEN = HERE.parent.parent / "open_kernels"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(OPEN))
import bundle_io as BIO  # noqa: E402

BUNDLE_NAME = "model_bundle.json"
GLOBAL = "sa3.global"                        # to_global_embed(seconds): the engine writes it per request


def planner(medium: bool = False):
    if medium:
        import stableaudio_medium_pipeline as sp  # noqa: F401
        return sp
    import stableaudio_pipeline as sp
    return sp


def host_tensors(sp) -> list[tuple[str, list[int]]]:
    """What sa3.hpp's mod_params reads, fp32, in transformer_host.bin's order."""
    H = sp.H
    p = "model.model."
    out = [(p + "to_timestep_embed.0.weight", [H, 256]), (p + "to_timestep_embed.0.bias", [H]),
           (p + "to_timestep_embed.2.weight", [H, H]), (p + "to_timestep_embed.2.bias", [H]),
           (p + "transformer.global_cond_embedder.0.weight", [H, H]), (p + "transformer.global_cond_embedder.0.bias", [H]),
           (p + "transformer.global_cond_embedder.2.weight", [6 * H, H]),
           (p + "transformer.global_cond_embedder.2.bias", [6 * H])]
    for j in range(sp.N_LAYERS):
        q = f"{p}transformer.layers.{j}."
        out += [(q + "to_scale_shift_gate", [6 * H]), (q + "pre_norm.gamma", [H]), (q + "ff_norm.gamma", [H]),
                (q + "cross_attend_norm.gamma", [H])]
    return out + [(GLOBAL, [H])]


def host_table(sp) -> tuple[dict, int]:
    table, off = {}, 0
    for name, shape in host_tensors(sp):
        off += -off % BIO.ALIGN
        table[name] = {"offset": off, "shape": shape, "dtype": "f32"}
        off += int(np.prod(shape)) * 4
    return table, off


def bundle(sp, layout: str) -> dict:
    weights, total = BIO.weight_table(BIO.packed_sizes(sp.dit_weight_specs()))
    host, host_bytes = host_table(sp)
    buckets = {str(M): f"schedule_{sp.bucket_key(M)}.json" for M in sp.DEFAULT_BUCKETS}
    return {
        "family": sp.FAMILY, "kind": "audio", "layout": layout, "buckets": buckets,
        "weights_file": "transformer.bin", "weights": weights, "weights_bytes": total,
        "host_file": "transformer_host.bin", "host": host, "host_bytes": host_bytes,
        "params_file": "params.bin", "params_bytes": sp.param_table()[1],
        "params": {name: list(v) for name, v in sp.param_table()[0].items()},
        "mod": {"element": sp.EL, "slot_bytes": sp.MOD_SLOT, "step_bytes": sp.MOD_STEP, "layers": sp.N_LAYERS,
                "dt_slot_bytes": sp.DT_SLOT, "runs": sp.MOD_RUNS},
        "scheduler": {"steps": sp.STEPS, "guidance": 1.0, "sampler": "pingpong", "logsnr_end": 2.0,
                      "logsnr_anchor": -6.2},
        "audio": {"latents_per_second": sp.LATENTS_PER_SECOND, "sample_rate": sp.SAMPLE_RATE, "channels": 2,
                  "hop": 4096, "latent_channels": sp.LAT_VALUES, "frames_per_token": 1, "memory_tokens": sp.MEM,
                  "max_frames": sp.MAX_FRAMES, "padding_seconds": 6.0},
        # the CPU parts, read from the GGUF file itself (sa3_text.hpp, sa3_vae.hpp)
        "text": {"gguf": True, "max_tokens": 256, "dim": 768, "context_dim": sp.C_DIM, "global": GLOBAL},
        "vae_audio": {"gguf": True},
        "max_tokens": 256,
        "gguf": {"family": "stable_audio", "hidden": sp.H, "depth": sp.N_LAYERS, "heads": sp.HEADS} |
                ({"differential": True} if sp.DIFF else {}),
        "pack": {"format": "strixflow-sa3-pack-v1"},
    }


def pack(sp, gguf_path: Path, out: Path) -> None:
    """transformer.bin, transformer_host.bin and params.bin of a GGUF, as the engine's packer writes them."""
    sys.path.insert(0, r"C:\AmuseTest\NpuImage\sprint6\src")
    from sa3_emulate import Gets
    get = Gets(str(gguf_path))
    out.mkdir(parents=True, exist_ok=True)
    PACK = sp.kp._pack()
    weights, total = BIO.weight_table(BIO.packed_sizes(sp.dit_weight_specs()))
    with open(out / "transformer.bin", "wb") as f:
        f.truncate(total)
        for name, (K, N, build) in sp.dit_weight_specs().items():
            w = build(get).astype(np.float32)
            e = weights[f"w:{name}"]
            f.seek(e["offset"])
            f.write(PACK.pack_b(w).tobytes())
    host, host_bytes = host_table(sp)
    with open(out / "transformer_host.bin", "wb") as f:
        f.truncate(host_bytes)
        for name, e in host.items():
            if name == GLOBAL:
                continue
            f.seek(e["offset"])
            f.write(get(name).astype(np.float32).reshape(-1).tobytes())
    sp.fill_params(get).tofile(out / "params.bin")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kernels", required=True, help="the family's kernel set folder (flex_kernels.json)")
    ap.add_argument("--medium", action="store_true")
    ap.add_argument("--pack", help="also pack --gguf into this folder (the reference for the C++ packer)")
    ap.add_argument("--gguf")
    a = ap.parse_args()
    sp = planner(a.medium)
    kdir = Path(a.kernels)
    manifest = json.loads((kdir / "flex_kernels.json").read_text(encoding="utf-8"))
    if manifest.get("family") != sp.FAMILY:
        raise SystemExit(f"{kdir} is {manifest.get('family')}'s kernel set, not {sp.FAMILY}'s")
    layout = BIO.layout(sp, list(sp.DEFAULT_BUCKETS))
    if manifest.get("layout") != layout:
        raise SystemExit(f"the kernel set's layout {manifest.get('layout')} is not the planner's {layout}")
    for M in sp.DEFAULT_BUCKETS:
        if not (kdir / f"schedule_{sp.bucket_key(M)}.json").exists():
            raise SystemExit(f"{kdir} has no schedule_{sp.bucket_key(M)}.json")
    BIO.write_json(kdir / BUNDLE_NAME, bundle(sp, layout), indent=1)
    print(f"{kdir / BUNDLE_NAME}: layout {layout}")
    if a.pack:
        pack(sp, Path(a.gguf), Path(a.pack))
        print(f"packed {a.gguf} -> {a.pack}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

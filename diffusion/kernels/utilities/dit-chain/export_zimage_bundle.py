r"""export_zimage_bundle: Z-Image (Turbo or base) as a model directory -- the zimage_pipeline schedules
as files a native engine replays (export_bundle.py's layout, for the other model).

    python utilities\dit-chain\export_zimage_bundle.py --checkpoint <Z-Image-Turbo snapshot>
        --text-encoder <a directory with Qwen3-4B's safetensors> --out <dir> [--buckets 1024,...]

The checkpoint is diffusers' layout (transformer/, vae/, tokenizer/). Its text encoder is
Qwen3-4B, byte for byte FLUX.2 klein 4B's: --text-encoder names a directory that has the
weights when the checkpoint's own text_encoder/ was not downloaded.

The base checkpoint (Tongyi-MAI/Z-Image) has the Turbo's shapes and runs on its kernel set: its
scheduler's static shift is 6 instead of 3, and its sampling defaults (--default-steps,
--guidance, --negative) go into bundle.json's "scheduler". --link-from the Turbo bundle makes
the files both share (VAE, embedding table, tokenizer) hard links.

    bundle.json          family, the layout hash, buckets -> schedule files, the VAE's
                         schedule, weights (name -> {offset, bytes} in transformer.bin, the
                         text encoder's with "file" text_encoder.bin), host (name -> {offset,
                         shape} in transformer_host.bin), the MODZ layout, the scheduler's
                         numbers, the prompt template, the embedding table
    config.json          model_type z-image, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (zimage_pipeline.schedule): buffers, init, ones
                         columns, inputs, ops [[set, stream, [arg...], phase, heads?]]
    schedule_vae512.json the VAE's own configuration: one 512 x 512 tile
    transformer.bin      every transformer GEMM weight in dit_gemm's bfp16 packing,
                         concatenated, each 4 KiB aligned
    text_encoder.bin     the text encoder's (Qwen3-4B's layers), packed the same way
    params.bin           PARAMS (qk norm weights + RoPE tables, the static norm weights)
    modz_<steps>.bin, dt_<steps>.bin   MODZ and DT of the default step count
    transformer_host.bin  fp32: the timestep embedder, every block's adaLN linear and the four
                         norm weights it scales, the final layer's adaLN linear -- what
                         zimage_pipeline.zimage_mod_params reads, so the engine can build
                         MODZ for any step count
    vae_decoder_npu.bin, vae_S.bin, qin_512.bin   the VAE's packed weights, GroupNorm blocks, QIN
    text_embeddings.bin  model.embed_tokens as raw bf16 [151936, 2560]
    tokenizer.json       the checkpoint's

Weights are packed straight into their files (no per-weight cache: packed they are 11 GiB,
and a cache would hold them twice). The bucket schedules depend on nothing but the
planner: export_flex_kernels.py --family Z-Image-Turbo-NPU2 writes the same files beside
its ELFs (zimage_pipeline.schedule), and those are the ones a kernel set ships.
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
import klein_pipeline as kp  # noqa: E402  (bundle_io puts open_kernels on the path)
from safetensors_np import SafeTensors  # noqa: E402
import zimage_pipeline as zp  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, zp.DEFAULT_BUCKETS))   # the planner's: the kernel set's


def _pack_one(job: tuple[str, str, str]) -> np.ndarray:
    """One weight, packed (a pool worker: a fresh interpreter at klein's default shape)."""
    which, name, directory = job
    K, N, build = (zp.dit_weight_specs() if which == "dit" else zp.te_weight_specs())[name]
    b = build(SafeTensors(directory).get)
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """The weights table's weights and their packed sizes, in its order."""
    return BIO.packed_sizes(zp.dit_weight_specs(), zp.te_weight_specs())


def write_weights(out: Path, dit_dir: Path, te_dir: Path, jobs: int) -> dict:
    """transformer.bin and text_encoder.bin, each in schedule order of the names; returns {w:name: {offset, bytes}}
    (the text encoder's with "file")."""
    dit = [(n, ("dit", n, str(dit_dir))) for n in zp.dit_weight_specs()]
    te = [(n, ("te", n, str(te_dir))) for n in zp.te_weight_specs()]
    return BIO.write_split_weights(out, dit, te, _pack_one, jobs, BIO.packed_sizes(zp.dit_weight_specs()),
                                   BIO.packed_sizes(zp.te_weight_specs()))


def write_vae(ckpt: Path, out: Path):
    """The VAE configuration's files from the checkpoint's vae folder (bundle_io.write_vae_files)."""
    import vae_decoder as vd
    vcfg = json.loads((ckpt / "vae" / "config.json").read_text())
    vst = SafeTensors(ckpt / "vae")
    return BIO.write_vae_files(out, zp, vd.pack_weights(
        {k: vst.get(k) for k in vst._where if k.startswith("decoder.")},
        zp.vae_variant(vcfg["scaling_factor"], vcfg["shift_factor"])))


def bundle_entries(buckets: list[int], steps: int, layout: str, schedules: dict, vname: str, weights: dict,
                   host: dict, embed_shape, shift: float = zp.SHIFT, sampling: dict | None = None) -> dict:
    """bundle.json's entries this script writes."""
    return {
        "family": zp.FAMILY, "layout": layout, "buckets": schedules, "vae": vname,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        "mod": {"element": zp.EL, "blocks": zp.MOD_BLOCKS, "runs": list(zp.MOD_RUNS),
                "slot_bytes": zp.MOD_SLOT, "final_offset": zp.FIN_OFF, "step_bytes": zp.MODZ_STEP,
                "dt_slot_bytes": zp.DT_SLOT},
        "scheduler": {"shift": shift, "steps": steps, "t_scale": zp.T_SCALE, **(sampling or {})},
        "ew": zp.EW_ENV,
        "tokenizer": "tokenizer.json", "prompt_template": zp.chat_text("{prompt}"),
        # the prompt's tokens in use (the text encoder's rows are 512: zimage_pipeline.CAP_MAX)
        "max_tokens": zp.CAP_MAX, "text_rows": zp.L_CAP, "pad_id": kp.PAD_ID,
        "embed": {"file": "text_embeddings.bin", "rows": int(embed_shape[0]), "dim": int(embed_shape[1])},
    }


def build(ckpt: Path, te_dir: Path, out: Path, buckets: list[int], jobs: int = 4,
          steps: int = zp.STEPS, skip_weights: bool = False, sampling: dict | None = None) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit, te = SafeTensors(ckpt / "transformer"), SafeTensors(te_dir)
    cfg = json.loads((ckpt / "transformer" / "config.json").read_text())
    want = dict(dim=zp.H, n_heads=zp.HEADS, n_layers=zp.N_LAYERS, n_refiner_layers=zp.N_REFINER,
                cap_feat_dim=zp.CAP_HID, in_channels=16, axes_dims=[32, 48, 48], rope_theta=256.0,
                t_scale=zp.T_SCALE)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    # a static shift (the Turbo's 3, the base's 6): zimage_sigmas takes it, the engine reads it from bundle.json
    sch = json.loads((ckpt / "scheduler" / "scheduler_config.json").read_text())
    shift = float(sch.get("shift", 0))
    if shift <= 0 or sch.get("use_dynamic_shifting"):
        bad["scheduler"] = sch
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad} (expected {want})")
    files = []

    if skip_weights:
        weights = BIO.read_weights(out)
        BIO.check_weights(out, weights, weight_sizes())
    else:
        weights = write_weights(out, ckpt / "transformer", te_dir, jobs)
    files += [BIO.TRANSFORMER, BIO.TEXT_ENCODER]
    for n in (BIO.TRANSFORMER, BIO.TEXT_ENCODER):
        print(f"{n}: {sum(e.get('file', BIO.TRANSFORMER) == n for e in weights.values())} weights, "
              f"{(out / n).stat().st_size / 2**30:.2f} GiB", flush=True)

    zp.fill_params(dit.get, te.get).tofile(out / "params.bin")
    sig = zp.zimage_sigmas(steps, shift)
    zp.zimage_mod_params(dit.get, sig).tofile(out / f"modz_{steps}.bin")
    zp.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    # fp32 back to back
    host = BIO.write_host(out / "transformer_host.bin", ((n, w.astype("<f4"), {"shape": list(w.shape)})
                                                         for n in zp.host_weight_names() for w in [dit.get(n)]),
                          align=1)
    files += ["params.bin", f"modz_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    vpl, vname, vfiles = write_vae(ckpt, out)
    files += vfiles

    meta = BIO.write_embed(te, out / "text_embeddings.bin")
    shutil.copyfile(ckpt / "tokenizer" / "tokenizer.json", out / "tokenizer.json")
    files += ["text_embeddings.bin", "tokenizer.json"]

    schedules = BIO.write_schedules(out, zp, buckets, steps)
    files += list(schedules.values())
    layout = BIO.layout(zp, buckets, vpl.R)
    BIO.update_bundle(out, bundle_entries(buckets, steps, layout, schedules, vname, weights, host, meta["shape"],
                                          shift, sampling))
    BIO.write_config(out, {"model_type": "z-image", "family": zp.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the Z-Image-Turbo (or Z-Image) diffusers checkpoint")
    ap.add_argument("--text-encoder", default=None,
                    help="a directory with Qwen3-4B's safetensors (default: the checkpoint's text_encoder)")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--steps", type=int, default=zp.STEPS, help="the step count MODZ / DT are written for")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin, text_encoder.bin and their table in bundle.json; "
                         "rewrite the rest")
    BIO.add_guidance_args(ap)
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    te_dir = Path(a.text_encoder).resolve() if a.text_encoder else ckpt / "text_encoder"
    if not list(te_dir.glob("*.safetensors")):
        raise SystemExit(f"{te_dir} has no safetensors: give --text-encoder (Qwen3-4B, e.g. FLUX.2 klein 4B's)")
    out = Path(a.out).resolve()
    files = build(ckpt, te_dir, out, BIO.parse_buckets(a.buckets), a.jobs, a.steps, a.skip_weights,
                  BIO.guidance_entries(a))
    if a.link_from:
        for n, h in BIO.link_same(Path(a.link_from).resolve(), out, files).items():
            print(f"linked {n} (sha256 {h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""export_anima_bundle: Anima as a model directory -- the anima_pipeline schedules as files a
native engine replays (export_zimage_bundle.py's layout, for this model).

    python utilities\dit-chain\export_anima_bundle.py --checkpoint <Anima split_files> --out <dir>
        [--buckets 1024,...] [--steps 8]

anima-base has the Turbo's tensors (keys under net.) and runs on its kernel set and schedule
(ComfyUI's sampling settings are the model type's, not the file's); its sampling defaults
(--default-steps, --guidance, --negative) go into bundle.json's "scheduler", and --link-from
the Turbo bundle makes the files both share (the VAE's) hard links.

The checkpoint is ComfyUI's split layout: diffusion_models/ (one safetensors, keys under
model.diffusion_model.) and vae/ (the Qwen-Image VAE). The text path (Qwen3-0.6B and the
transformer file's llm_adapter) runs on the CPU and is not exported here: the engine writes
its result, the context [512, 1024], into CTX.

    bundle.json          family, the layout hash, buckets -> schedule files, the VAE's
                         schedule, weights (name -> {offset, bytes} in transformer.bin), host
                         (name -> {offset, shape} in transformer_host.bin), the MODA layout, the
                         scheduler's numbers, the context's shape
    config.json          model_type anima, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (anima_pipeline.schedule)
    schedule_vae512.json the VAE's own configuration: one 512 x 512 tile
    transformer.bin      every transformer GEMM weight in dit_gemm's bfp16 packing, each 4 KiB
                         aligned
    params.bin           PARAMS (qk norm weights + RoPE tables, the cross attention's norms)
    moda_<steps>.bin, dt_<steps>.bin   MODA and DT of the default step count
    transformer_host.bin  fp32: the timestep embedder, t_embedding_norm, every sublayer's and
                         the final layer's adaLN linears -- what anima_pipeline.anima_mod_params
                         reads, so the engine can build MODA for any step count
    vae_decoder_npu.bin, vae_S.bin, qin_512.bin   the VAE's packed weights, RMS norm blocks, QIN
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import klein_pipeline as kp  # noqa: E402  (bundle_io puts open_kernels on the path)
from safetensors_np import SafeTensors  # noqa: E402
import anima_pipeline as ap  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, ap.DEFAULT_BUCKETS))   # the planner's: the kernel set's


def _getter(directory):
    st = SafeTensors(directory)
    prefix = ap.checkpoint_prefix(st._where)
    return lambda name: st.get(prefix + name)


def _pack_one(job: tuple[str, str]) -> np.ndarray:
    """One weight, packed (a pool worker)."""
    name, directory = job
    K, N, build = ap.dit_weight_specs()[name]
    b = build(_getter(directory))
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """transformer.bin's weights and their packed sizes, in its order."""
    return BIO.packed_sizes(ap.dit_weight_specs())


def write_weights(path: Path, dit_dir: Path, jobs: int) -> dict:
    """transformer.bin, in the order of the names; returns {w:name: {offset, bytes}}."""
    todo = [(n, (n, str(dit_dir))) for n in ap.dit_weight_specs()]
    return BIO.write_weights(path, todo, _pack_one, jobs, sizes=weight_sizes())


def write_vae(ckpt: Path, out: Path):
    """The VAE configuration's files from the checkpoint's vae folder (bundle_io.write_vae_files)."""
    vst = SafeTensors(ckpt / "vae")
    return BIO.write_vae_files(out, ap, ap.vae_pack_weights(
        {k: vst.get(k) for k in vst._where if k.startswith(("decoder.", "conv2."))}))


def bundle_entries(steps: int, layout: str, schedules: dict, vname: str, weights: dict, host: dict,
                   sampling: dict | None = None) -> dict:
    """bundle.json's entries this script writes (export_anima_text.py adds "text")."""
    return {
        "family": ap.FAMILY, "layout": layout, "buckets": schedules, "vae": vname,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        # MODA: per step `slots` slots of 5 vectors [slack, gate, shift, scale, slack]; slot 0 is
        # block 0's first shift / scale, slot 1 + 3 b + i the gate of block b's sublayer i with
        # the next sublayer's shift / scale (anima_pipeline.anima_mod_params)
        "mod": {"element": ap.EL, "blocks": ap.N_BLOCKS, "sublayers": list(ap.SUBLAYERS),
                "slot_bytes": ap.MOD_SLOT, "slots": ap.MOD_SLOTS, "step_bytes": ap.MODA_STEP,
                "dt_slot_bytes": ap.DT_SLOT},
        "scheduler": {"shift": ap.SHIFT, "steps": steps, "schedule": "simple", "t_scale": 1.0, **(sampling or {})},
        "ew": ap.EW_ENV,
        # the text path is the CPU's: [rows, dim] bf16 into CTX, zeros past the prompt's rows
        "context": {"rows": ap.L_CTX, "dim": ap.CTX_DIM},
        "latent": {"channels": 16, "mean": list(ap.LATENTS_MEAN), "std": list(ap.LATENTS_STD),
                   "folded_into_vae": True},
    }


def build(ckpt: Path, out: Path, buckets: list[int], jobs: int = 4, steps: int = ap.STEPS,
          skip_weights: bool = False, sampling: dict | None = None) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit_dir = ckpt / "diffusion_models"
    st = SafeTensors(dit_dir)
    get = _getter(dit_dir)
    want = {"x_embedder.proj.1.weight": [ap.H, 68], "final_layer.linear.weight": [ap.LAT_CH, ap.H],
            f"blocks.{ap.N_BLOCKS - 1}.mlp.layer1.weight": [ap.MLP, ap.H],
            "blocks.0.cross_attn.k_proj.weight": [ap.H, ap.CTX_DIM],
            "t_embedder.1.linear_2.weight": [3 * ap.H, ap.H]}
    prefix = ap.checkpoint_prefix(st._where)
    bad = {k: None if prefix + k not in st._where else list(get(k).shape) for k in want}
    bad = {k: v for k, v in bad.items() if v != want[k]}
    if bad or prefix + f"blocks.{ap.N_BLOCKS}.mlp.layer1.weight" in st._where:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad} (expected {want})")
    files = []

    if skip_weights:
        weights = BIO.read_weights(out)
        BIO.check_weights(out, weights, weight_sizes())
    else:
        weights = write_weights(out / "transformer.bin", dit_dir, jobs)
    files.append("transformer.bin")
    print(f"transformer.bin: {len(weights)} weights, {(out / 'transformer.bin').stat().st_size / 2**30:.2f} GiB",
          flush=True)

    ap.fill_params(get).tofile(out / "params.bin")
    sig = ap.anima_sigmas(steps)
    ap.anima_mod_params(get, sig).tofile(out / f"moda_{steps}.bin")
    ap.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    # fp32 back to back
    host = BIO.write_host(out / "transformer_host.bin", ((n, w.astype("<f4"), {"shape": list(w.shape)})
                                                         for n in ap.host_weight_names() for w in [get(n)]), align=1)
    files += ["params.bin", f"moda_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    vpl, vname, vfiles = write_vae(ckpt, out)
    files += vfiles

    schedules = BIO.write_schedules(out, ap, buckets, steps)
    files += list(schedules.values())
    layout = BIO.layout(ap, buckets, vpl.R)
    kept = BIO.update_bundle(out, bundle_entries(steps, layout, schedules, vname, weights, host, sampling))
    if kept:
        print(f"bundle.json: kept {kept}", flush=True)
    BIO.write_config(out, {"model_type": "anima", "family": ap.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap_.add_argument("--checkpoint", required=True, help="Anima's split_files directory")
    ap_.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap_.add_argument("--steps", type=int, default=ap.STEPS, help="the step count MODA / DT are written for")
    ap_.add_argument("--skip-weights", action="store_true",
                     help="keep --out's transformer.bin and its table in bundle.json; rewrite the rest")
    BIO.add_guidance_args(ap_)
    a = ap_.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    for sub in ("diffusion_models", "vae"):
        if not list((ckpt / sub).glob("*.safetensors")):
            raise SystemExit(f"{ckpt / sub} has no safetensors")
    out = Path(a.out).resolve()
    files = build(ckpt, out, BIO.parse_buckets(a.buckets), a.jobs, a.steps, a.skip_weights, BIO.guidance_entries(a))
    if a.link_from:
        for n, h in BIO.link_same(Path(a.link_from).resolve(), out, files).items():
            print(f"linked {n} (sha256 {h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

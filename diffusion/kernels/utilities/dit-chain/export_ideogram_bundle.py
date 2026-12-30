r"""export_ideogram_bundle: Ideogram 4.6 dev with the TurboTime deltas (premerged) as a model directory -- the
ideogram_pipeline schedules as files a native engine replays (export_moss_bundle.py's layout, for this model).

    python utilities\dit-chain\export_ideogram_bundle.py --checkpoint <folder of ideogram_4.6_turbotime_bf16.safetensors>
        --vae <Ideogram 4.6's vae\ folder> --out <dir> [--buckets 1024,...] [--text-encoder <Qwen3-VL-8B folder>]

    bundle.json          family, the layout hash, buckets -> schedule files, the VAE's schedule, weights (name ->
                         {offset, bytes} in transformer.bin), host (name -> {offset, shape, dtype} in
                         transformer_host.bin), the MOD layout, the scheduler's numbers, the text settings (the CPU
                         text path's entry, written by export_ideogram_text.py into the same bundle.json, kept)
    config.json          model_type ideogram, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (ideogram_pipeline.schedule): buffers, init, ones, inputs, ops
    schedule_vae512.json the VAE's own configuration: one 512 x 512 tile (FLUX.2's decoder, attention as 2 heads of 256)
    transformer.bin      every transformer GEMM weight in dit_gemm's bfp16 packing, concatenated, each 4 KiB aligned
    params.bin           PARAMS (q / k norm weights with the MRoPE tables, a zero dt, a dt of 1)
    mod_<steps>.bin, dt_<steps>.bin   MOD and DT of the default step count at 1024 x 1024 (the engine makes both
                         again for the image's size)
    transformer_host.bin  what ideogram_pipeline.ideogram_mod_params reads (the time embedding, adaln_proj, the blocks'
                         modulations and norm weights, the final modulation), bf16 as the checkpoint
    vae_decoder_npu.bin, vae_S.bin, qin_512.bin   the VAE's packed weights, GroupNorm blocks, QIN: Ideogram's VAE
                         (FLUX.2's network, its own BatchNorm statistics: ideogram_pipeline.ideogram_latent_in)
    tokenizer.json       Qwen3-VL's tokenizer (export_ideogram_text.py writes it too)
    text_encoder.bin     the CPU text path's weights (export_ideogram_text.py writes it into the same folder)
    LICENSE, NOTICE.txt  the checkpoint's (Ideogram 4.6 non-commercial)

With --edits (on a directory this script wrote; ideogram_pipeline.EDIT_NOTES), what an edit adds -- the checkpoint
folder then only has to hold the four edit tensors (ref_latent_proj's weight and bias, embed_image_indicator,
reference_latent_indicator: 4.8 MB of the 26 GB file):
    transformer_edit_host.bin  those tensors (bf16): the host makes the reference rows from them
    params_edit.bin      PARAMR: the blocks' qk runs again (params.bin's), whose MRoPE base the host writes per image
    schedule_e<N>.json   an edit's configuration (N image rows, ref_rows(N) reference rows)
    bundle.json "edit"   the host tensors' table and the configurations

The bucket schedules depend on nothing but the planner: export_flex_kernels.py --family Ideogram-4.6-TurboTime-NPU2
writes the same files beside its ELFs.

The dev checkpoint itself (ideogram_4.6_bf16.safetensors, the same tensors without the TurboTime deltas) runs on the
same kernel set: --source names it in bundle.json, its sampling defaults (--default-steps 12, --guidance 1: it was not
trained for guidance) go into "scheduler", and --link-from the TurboTime bundle makes the files both share hard links.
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
import ideogram_pipeline as ip  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, ip.DEFAULT_BUCKETS))   # the planner's: the kernel set's


def _pack_one(job: tuple[str, str]) -> np.ndarray:
    """One weight, packed (a pool worker)."""
    name, dit_dir = job
    K, N, build = ip.dit_weight_specs()[name]
    b = build(SafeTensors(dit_dir).get)
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """transformer.bin's weights and their packed sizes, in its order."""
    return BIO.packed_sizes(ip.dit_weight_specs())


def write_weights(path: Path, dit_dir: Path, jobs: int) -> dict:
    """transformer.bin, in the specs' order; returns {w:name: {offset, bytes}}."""
    todo = [(n, (n, str(dit_dir))) for n in ip.dit_weight_specs()]
    return BIO.write_weights(path, todo, _pack_one, jobs, every=10, sizes=weight_sizes())


def write_vae(vae_dir: Path, out: Path):
    """The VAE configuration's files: FLUX.2's network with Ideogram's BatchNorm (fp32 statistics as they are), its
    attention at the fa set's head dimension (bundle_io.write_vae_files)."""
    import vae_decoder as vd
    vst = SafeTensors(vae_dir)
    sd = {k: vst.get(k).astype(np.float32) for k in vst._where if not k.endswith("num_batches_tracked")}
    return BIO.write_vae_files(out, ip, vd.pack_weights(sd, ip.vae_variant(), hd=ip.FA_HD))


def text_entry(out: Path) -> dict:
    """The CPU text path's entry (export_ideogram_text.py writes it into bundle.json), with the prompt's template:
    the pipeline's f-string, no trim."""
    text = dict(BIO.read_bundle(out).get("text", {}))
    text |= BIO.read_json(out / "text.json")
    if not text:
        print("no text entry: run export_ideogram_text.py into the same folder", flush=True)
    return text | {"qwen_template": ip.CHAT_TEMPLATE, "trim": False, "text_rows": ip.L_TXT}


# bundle.json's "checkpoint" "file": the Turbo's; the dev (base) checkpoint, with the same tensors, is named by
# --source (ideogram_4.6_bf16.safetensors of ideogram-ai/Ideogram-4.6-dev-Comfy, mirrored by ausboss)
TURBO_SOURCE = "ideogram_4.6_turbotime_bf16.safetensors (akhaliq/Ideogram-4.6-dev-TurboTime)"


def bundle_entries(steps: int, layout: str, schedules: dict, vname: str, weights: dict, host: dict,
                   text: dict, sampling: dict | None = None, source: str = TURBO_SOURCE) -> dict:
    """bundle.json's entries this script writes."""
    return {
        "family": ip.FAMILY, "layout": layout, "buckets": schedules, "vae": vname,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        # MOD: per step and block four runs [slack, vector, zero shift x2, slack] on their own pages (n1, ba, n2,
        # bf), then the final run (ideogram_pipeline.ideogram_mod_params)
        "mod": {"element": ip.EL, "hidden": ip.H, "layers": ip.N_LAYERS, "runs": list(ip.MOD_RUNS),
                "run_bytes": ip.RUN_BYTES, "run_slot_bytes": ip.RUN_SLOT, "block_bytes": ip.BLOCK_SLOT,
                "final_offset": ip.FIN_OFF, "step_bytes": ip.MOD_STEP, "dt_slot_bytes": ip.DT_SLOT,
                "chunks": list(ip.MOD_CHUNKS),
                "formulas": {
                    "t": "bf16(1 - float32(float32(sigma * 1000) / 1000))",
                    "a": "bf16(silu(bf16(adaln_proj(bf16(mlp_out(bf16(silu(bf16(mlp_in(bf16(sin | cos of 1e4 t "
                         "f_i))))))))))), f_i = exp(-ln(1e4) i / 2303)",
                    "mod": "bf16(layers.j.adaln_modulation(a)): scale_msa, gate_msa, scale_mlp, gate_mlp",
                    "n1": "attention_norm1.weight * bf16(1 + scale_msa)", "ba": "attention_norm2.weight * "
                    "bf16(tanh(gate_msa))", "n2": "ffn_norm1.weight * bf16(1 + scale_mlp)",
                    "bf": "ffn_norm2.weight * bf16(tanh(gate_mlp))",
                    "final": "bf16(1 + bf16(final_layer.adaln_modulation(bf16(silu(a)))))"}},
        "scheduler": {"mu": ip.MU, "std": ip.STD, "alpha": ip.ALPHA, "logsnr_min": ip.LOGSNR_MIN,
                      "logsnr_max": ip.LOGSNR_MAX, "base_pixels": ip.BASE_PIXELS, "train_steps": ip.TRAIN_STEPS,
                      "steps": steps,
                      "sigmas": "logit-normal at mu + alpha ln(pixels / base_pixels): expit(mu + std ndtri(1 - k / "
                                "steps)) clamped, terminal 0 (depends on the image's size)",
                      "dt": "sigma - sigma_next (the output is the velocity towards the data)",
                      "cfg": "none (guidance_scale 1)"} | (sampling or {}),
        "ew": ip.EW_ENV, "fa": {"DF_GAP": 1, "head_dim": ip.FA_HD}, "gemm": {},
        "tokenizer": "tokenizer.json", "prompt_template": ip.CHAT_TEMPLATE, "max_tokens": ip.L_TXT,
        "text_rows": ip.L_TXT,
        "text": text,
        "latent": {"channels": ip.LAT_CH, "row": ip.LAT_LD,
                   "vae": "FLUX.2's decoder with Ideogram's BatchNorm (folded into latent_in, (dy, dx, c) order)"},
        "checkpoint": {"file": source,
                       "vae": "vae/diffusion_pytorch_model.safetensors of ideogram-ai/Ideogram-4.6-dev"},
    }


def check_checkpoint(dit) -> None:
    """The shapes these schedules were built for (the Comfy file has no config.json)."""
    def shape(name):
        return list(dit._where[name][1]["shape"])
    layers = len({k.split(".")[1] for k in dit._where if k.startswith("layers.")})
    want = {"layers": (layers, ip.N_LAYERS), "input_proj": (shape("input_proj.weight"), [ip.H, ip.LAT_CH]),
            "qkv": (shape("layers.0.attention.qkv.weight"), [3 * ip.H, ip.H]),
            "w1": (shape("layers.0.feed_forward.w1.weight"), [ip.MLP, ip.H]),
            "norm_q": (shape("layers.0.attention.norm_q.weight"), [ip.HD]),
            "llm_cond_proj": (shape("llm_cond_proj.weight"), [ip.H, ip.TEXT_DIM]),
            "final": (shape("final_layer.linear.weight"), [ip.LAT_CH, ip.H])}
    bad = {k: v for k, v in want.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad}")


def build(ckpt: Path, vae_dir: Path, out: Path, buckets: list[int], jobs: int = 4, steps: int = ip.STEPS,
          skip_weights: bool = False, te_dir: Path | None = None, sampling: dict | None = None,
          source: str = TURBO_SOURCE) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit = SafeTensors(ckpt)
    check_checkpoint(dit)
    files = []

    # the weights' table is kept beside transformer.bin as soon as it is written (a later --skip-weights run reads it)
    if skip_weights:
        weights = BIO.read_weights(out)
        BIO.check_weights(out, weights, weight_sizes())
    else:
        weights = write_weights(out / "transformer.bin", ckpt, jobs)
        BIO.write_json(out / "weights.json", weights)
    files.append("transformer.bin")
    print(f"transformer.bin: {len(weights)} weights, {(out / 'transformer.bin').stat().st_size / 2**30:.2f} GiB",
          flush=True)

    ip.fill_params(dit.get).tofile(out / "params.bin")
    host = BIO.write_host(out / "transformer_host.bin", BIO.raw_bf16(dit, ip.host_weight_names()))
    sig = ip.ideogram_sigmas(steps, 4096)
    ip.ideogram_mod_params(BIO.host_getter(out / "transformer_host.bin", host), sig).tofile(out / f"mod_{steps}.bin")
    ip.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    files += ["params.bin", f"mod_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    vpl, vname, vfiles = write_vae(vae_dir, out)
    files += vfiles

    if not (out / "tokenizer.json").is_file() and te_dir is not None:
        for cand in (te_dir / "tokenizer.json", te_dir.parent / "tokenizer" / "tokenizer.json",
                     te_dir.parent / "processor" / "tokenizer.json"):
            if cand.is_file():
                shutil.copyfile(cand, out / "tokenizer.json")
                break
    if (out / "tokenizer.json").is_file():
        files.append("tokenizer.json")
    files += BIO.copy_legal(ckpt, out, [("LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL", "LICENSE"), "NOTICE.txt"])

    schedules = BIO.write_schedules(out, ip, buckets, steps)
    files += list(schedules.values())
    layout = BIO.layout(ip, buckets, vpl.R)
    BIO.update_bundle(out, bundle_entries(steps, layout, schedules, vname, weights, host, text_entry(out), sampling,
                                          source))
    BIO.write_config(out, {"model_type": "ideogram", "family": ip.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def build_edit(ckpt: Path, out: Path, edits: list[int], steps: int = ip.STEPS) -> list[str]:
    """An edit's files in a model directory build() wrote (its other files are not touched but bundle.json)."""
    dit = SafeTensors(ckpt)
    # PARAMR is PARAMS' first runs (every block's qk run, in the same order): no checkpoint read
    table, total = ip.ref_param_table()
    params, _ = ip.param_table()
    if any(params[k] != v for k, v in table.items()):
        raise SystemExit("PARAMR's runs are not PARAMS' first ones")
    with open(out / "params.bin", "rb") as f:
        head = f.read(total)
    if len(head) != total:
        raise SystemExit(f"{out / 'params.bin'} is shorter than PARAMR")
    (out / "params_edit.bin").write_bytes(head)
    host = BIO.write_host(out / "transformer_edit_host.bin", BIO.raw_bf16(dit, ip.REF_HOST))
    configs = {}
    for N in edits:
        pl = ip.plan(steps, N, refs=ip.ref_rows(N))
        name = f"schedule_{pl.key}.json"
        (out / name).write_text(json.dumps(ip.schedule(pl)), encoding="utf-8")
        configs[str(N)] = name
        print(f"{name}: {len(pl.ops)} ops, {sum(pl.buffers.values()) / 2**30:.2f} GiB", flush=True)
    BIO.update_bundle(out, {"edit": {
        "configs": configs, "max_refs": ip.MAX_REFS, "host_file": "transformer_edit_host.bin", "host": host,
        "reference": {"patch": ip.REF_PATCH, "token_px": ip.REF_PX, "values": ip.REF_VALUES,
                      "rows": {str(N): ip.ref_rows(N) for N in edits},
                      "position": "(b, b + y, b + x), b the prompt's tokens"}}})
    files = ["transformer_edit_host.bin", "params_edit.bin", "bundle.json", *configs.values()]
    print(f"edit -> {out}: {', '.join(files)}")
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the folder of ideogram_4.6_turbotime_bf16.safetensors")
    ap.add_argument("--vae", default=None, help="Ideogram 4.6's vae folder (diffusers AutoencoderKLFlux2)")
    ap.add_argument("--edits", default="", help="only an edit's files, for these configurations (image tokens), "
                                                "into --out's existing model directory")
    ap.add_argument("--text-encoder", default=None, help="Qwen3-VL-8B's folder (its tokenizer.json, if the bundle has none)")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--steps", type=int, default=ip.STEPS, help="the step count MOD / DT are written for")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin and its table in bundle.json; rewrite the rest")
    ap.add_argument("--source", default=TURBO_SOURCE, help="bundle.json's checkpoint file name and repository")
    BIO.add_guidance_args(ap)
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    if not list(ckpt.glob("*.safetensors")):
        raise SystemExit(f"{ckpt} has no safetensors")
    out = Path(a.out).resolve()
    if a.edits:
        build_edit(ckpt, out, BIO.parse_buckets(a.edits), a.steps)
        return 0
    if not a.vae:
        raise SystemExit("--vae is required")
    files = build(ckpt, Path(a.vae).resolve(), out, BIO.parse_buckets(a.buckets), a.jobs, a.steps, a.skip_weights,
                  Path(a.text_encoder).resolve() if a.text_encoder else None, BIO.guidance_entries(a), a.source)
    if a.link_from:
        for n, h in BIO.link_same(Path(a.link_from).resolve(), out, files).items():
            print(f"linked {n} (sha256 {h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

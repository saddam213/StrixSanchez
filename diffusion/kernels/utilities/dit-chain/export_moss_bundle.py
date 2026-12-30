r"""export_moss_bundle: MOSS-Image with its 4-step LoRA as a model directory -- the moss_pipeline schedules as
files a native engine replays (export_flux3_bundle.py's layout, for this model).

    python utilities\dit-chain\export_moss_bundle.py --checkpoint <MOSS-Image-SFT diffusers folders:
        transformer\, tokenizer\> --lora <folder of moss_image_sft_4step_v2.0.safetensors>
        --vae <FLUX.2 klein's vae\ folder> --out <dir> [--buckets 1024,...] [--flux3-bundle <dir>]

    bundle.json          family, the layout hash, buckets -> schedule files, the VAE's schedule, weights
                         (name -> {offset, bytes} in transformer.bin), host (name -> {offset, shape, dtype}
                         in transformer_host.bin), the MOD layout, the scheduler's numbers, the text settings (the
                         CPU text path's entry, export_moss_text.py's text.json, merged in)
    config.json          model_type moss, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (moss_pipeline.schedule): buffers, init, ones, inputs, ops
    schedule_vae512.json the VAE's own configuration: one 512 x 512 tile (FLUX.3's: FLUX.2's VAE)
    transformer.bin      every transformer GEMM weight (the LoRA merged in float32) in dit_gemm's bfp16
                         packing, concatenated, each 4 KiB aligned
    params.bin           PARAMS (q / k norm weights with MOSS-Image's RoPE table, a zero dt)
    mod_<steps>.bin, dt_<steps>.bin   MOD and DT of the default step count (from transformer_host.bin)
    transformer_host.bin  what moss_pipeline.moss_mod_params reads (the time embedding, the shared and
                         head modulations, the blocks' and the final norm weights), bf16 as the checkpoint
    vae_decoder_npu.bin, vae_S.bin, qin_512.bin   the VAE's packed weights, GroupNorm blocks, QIN: FLUX.2 klein's
                         (MOSS-Image's encoder and BatchNorm are bit for bit FLUX.2's); --flux3-bundle checks
                         the bytes against FLUX.3's files
    tokenizer.json       Qwen3.5's tokenizer
    text_encoder.bin     the CPU text path's weights (export_moss_text.py writes it into the same folder)
    LICENSE              the checkpoint's (Apache-2.0)

The bucket schedules depend on nothing but the planner: export_flex_kernels.py --family
MOSS-Image-Turbo-NPU2 writes the same files beside its ELFs.

Without --lora it is MOSS-Image-SFT itself, the base the Turbo's LoRA was trained on: same kernel set, its sampling
defaults (--default-steps, --guidance, --negative) in bundle.json's "scheduler", and the pipeline's negative pass,
which bypasses one block (--uncond-skip-layer, uncond_skip_layers=(22,)): "negative_skip" holds that block's step ops
[first, last] (step 0's indices) and "negative_mod_copy" the MOD slot the negative pass reads instead of the previous
block's last one ({from, to, bytes} within a step's MOD). The block boundary is fused: the residual op after block
j - 1's FFN also normalises for block j, with run "f<j-1>" = (gate_f, shift_a, m(layers.j.norm1, scale_a)); without
block j the next block's norm is needed there, and gate_f and shift_a are shared, so run "f<j>" is exactly it.
--link-from the Turbo bundle makes the files both share (VAE, tokenizer, text_encoder.bin) hard links.

With --edits (on a directory this script wrote; moss_pipeline.EDIT_NOTES), what an edit adds, which reads no checkpoint:
the references run through the model's own blocks, with its own modulation at timestep 0 (MODR, which the engine makes
from transformer_host.bin), so an edit has no weights or tables of its own. The edit itself is an edit LoRA's (chinoll's
Moss-Image-Edit, merged at run time like any LoRA); the image to image VAE encoder (export_vae_encoder.py) encodes the
references.
    schedule_e<K>.json   an edit's configuration (moss_pipeline.edit_plan: K reference rows, min(K, 4096) image rows)
    bundle.json "edit"   the configurations, the references' count and how they run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import klein_pipeline as kp  # noqa: E402  (bundle_io puts open_kernels on the path)
from safetensors_np import SafeTensors  # noqa: E402
import moss_pipeline as mp  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, mp.DEFAULT_BUCKETS))   # the planner's: the kernel set's


def getter(dit_dir: str, lora_dir: str):
    """The transformer's tensors with the LoRA merged (float32); without a LoRA ("") the checkpoint's own."""
    st = SafeTensors(dit_dir)
    return mp.lora_merged(st.get, SafeTensors(lora_dir).get) if lora_dir else st.get


def _pack_one(job: tuple[str, str, str]) -> np.ndarray:
    """One weight, packed (a pool worker)."""
    name, dit_dir, lora_dir = job
    K, N, build = mp.dit_weight_specs()[name]
    b = build(getter(dit_dir, lora_dir))
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """transformer.bin's weights and their packed sizes, in its order."""
    return BIO.packed_sizes(mp.dit_weight_specs())


def write_weights(path: Path, dit_dir: Path, lora_dir: Path | None, jobs: int) -> dict:
    """transformer.bin, in the specs' order; returns {w:name: {offset, bytes}}."""
    todo = [(n, (n, str(dit_dir), str(lora_dir) if lora_dir else "")) for n in mp.dit_weight_specs()]
    return BIO.write_weights(path, todo, _pack_one, jobs, every=10, sizes=weight_sizes())


def write_vae(vae_dir: Path, out: Path):
    """The VAE configuration's files: FLUX.2 klein's network, packed from its bf16 values (FLUX.3's packing and
    schedule; bundle_io.write_vae_files)."""
    import vae_decoder as vd
    vst = SafeTensors(vae_dir)
    sd = {k: vst.get(k).astype(bfloat16).astype(np.float32) for k in vst._where
          if not k.endswith("num_batches_tracked")}
    return BIO.write_vae_files(out, mp, vd.pack_weights(sd))


def text_entry(out: Path) -> dict:
    """The CPU text path's entry (export_moss_text.py's text.json), with the prompt's template."""
    text = BIO.read_json(out / "text.json")
    if not text:
        print("no text.json: run export_moss_text.py into the same folder, then this again with --skip-weights",
              flush=True)
    return text | {"qwen_template": mp.CHAT_TEMPLATE, "text_rows": mp.L_TXT}


def negative_skip(schedule: dict, layer: int) -> dict:
    """The "scheduler" entries of a negative pass that bypasses block `layer` (see the docstring), from a bucket's
    schedule: step 0's ops from the block's first GEMM to the residual op after its FFN, and the MOD runs."""
    ops = [o for o in schedule["ops"] if o[3] == "step0"]
    uses = lambda o, w: any(a[0] == f"w:l{layer}.{w}" for a in o[2])
    first = next(i for i, o in enumerate(ops) if uses(o, "qkv"))
    last = next(i for i, o in enumerate(ops) if uses(o, "ffout")) + 1
    runs = list(mp.MOD_RUNS)
    src, dst = runs.index(f"f{layer}") * mp.MOD_SLOT, runs.index(f"f{layer - 1}") * mp.MOD_SLOT
    # the ops are the block's and the ops around them read the runs named here (a check, not an assumption)
    assert ops[first - 1][2][2][:2] == ["MOD", dst] and ops[last][2][2][:2] == ["MOD", src], (ops[first - 1], ops[last])
    return {"negative_skip": [first, last], "negative_mod_copy": {"from": src, "to": dst, "bytes": mp.MOD_SLOT},
            "negative_skip_layer": layer}


def bundle_entries(steps: int, layout: str, schedules: dict, vname: str, weights: dict, host: dict,
                   text: dict, scheduler: dict | None = None, lora: bool = True) -> dict:
    """bundle.json's entries this script writes."""
    return {
        "family": mp.FAMILY, "layout": layout, "buckets": schedules, "vae": vname,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        # MOD: per step one slot of 6 vectors [slack, v1, v2(, v3), slack, pad] per run, in run order
        # (moss_pipeline.moss_mod_params)
        "mod": {"element": mp.EL, "runs": list(mp.MOD_RUNS), "slot_bytes": mp.MOD_SLOT, "step_bytes": mp.MOD_STEP,
                "dt_slot_bytes": mp.DT_SLOT, "chunks": list(mp.MOD_CHUNKS), "layers": mp.N_LAYERS,
                "formulas": {
                    "t": "float32(sigma * 1000)",
                    "time": "bf16(linear_2(bf16(silu(bf16(linear_0(bf16(cos | sin of t 10000^(-i / 128))))))))",
                    "mod": "bf16(shared_block_modulation(time)): shift_a, scale_a, gate_a, shift_f, scale_f, gate_f",
                    "head": "bf16(video_head_modulation(time)): shift, scale",
                    "m": "bf16(bf16(norm weight) * bf16(1 + scale))",
                    "ln0": "shift_a, m(layers.0.norm1, scale_a)", "a<j>": "gate_a, shift_f, m(layers.j.norm2, scale_f)",
                    "f<j>": "gate_f, shift_a, m(layers.j+1.norm1, scale_a); the last: gate_f, head shift, "
                            "m(final_norm_video, head scale)"}},
        "scheduler": {"shift": mp.SHIFT, "training_shift": 1.0, "train_steps": mp.TRAIN_STEPS, "steps": steps,
                      "sigmas": "MOSSImageScheduler: the shifted grid snapped to the training grid, terminal 0",
                      "dt": "sigma_next - sigma", "cfg": "none (guidance_scale 1)"} | (scheduler or {}),
        "ew": mp.EW_ENV, "fa": {"DF_GAP": 1}, "gemm": {"DG_EPI": mp.GEMM_EPI},
        "tokenizer": "tokenizer.json", "prompt_template": mp.CHAT_TEMPLATE, "max_tokens": mp.L_TXT,
        "text_rows": mp.L_TXT,
        "text": text,
        "latent": {"channels": mp.LAT_CH, "row": mp.LAT_LD,
                   "vae": "FLUX.2 klein's (BatchNorm folded into latent_in)"},
        **({"lora": {"file": "moss_image_sft_4step_v2.0.safetensors (akhaliq/MOSS-Image-SFT-4-steps)",
                     "merged": "float32, alpha / rank, into layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}"}}
           if lora else {}),
    }


def build(ckpt: Path, lora_dir: Path | None, vae_dir: Path, out: Path, buckets: list[int], jobs: int = 4,
          steps: int = mp.STEPS, skip_weights: bool = False, flux3_bundle: Path | None = None,
          sampling: dict | None = None, skip_layer: int | None = None) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit = SafeTensors(ckpt / "transformer")
    cfg = json.loads((ckpt / "transformer" / "config.json").read_text())
    want = dict(dim=mp.H, ffn_dim=mp.MLP, freq_dim=mp.T_DIM, latent_channels=mp.LAT_CH, num_heads=mp.HEADS,
                num_layers=mp.N_LAYERS, rope_base=10000.0, text_dim=mp.TEXT_DIM)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    sc = json.loads((ckpt / "scheduler" / "scheduler_config.json").read_text())
    if (sc.get("shift"), sc.get("training_shift"), sc.get("num_train_timesteps")) != (mp.SHIFT, 1.0, mp.TRAIN_STEPS):
        bad["scheduler"] = {k: sc.get(k) for k in ("shift", "training_shift", "num_train_timesteps")}
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad}")
    files = []

    if skip_weights:
        weights = BIO.read_weights(out)
        BIO.check_weights(out, weights, weight_sizes())
    else:
        weights = write_weights(out / "transformer.bin", ckpt / "transformer", lora_dir, jobs)
    files.append("transformer.bin")
    print(f"transformer.bin: {len(weights)} weights, {(out / 'transformer.bin').stat().st_size / 2**30:.2f} GiB",
          flush=True)

    mp.fill_params(dit.get).tofile(out / "params.bin")
    host = BIO.write_host(out / "transformer_host.bin", BIO.raw_bf16(dit, mp.host_weight_names()))
    sig = mp.moss_sigmas(steps)
    mp.moss_mod_params(BIO.host_getter(out / "transformer_host.bin", host), sig).tofile(out / f"mod_{steps}.bin")
    mp.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    files += ["params.bin", f"mod_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    vpl, vname, vfiles = write_vae(vae_dir, out)
    files += vfiles
    if flux3_bundle:
        same = BIO.same_files(flux3_bundle, out, vfiles[:3])
        print(f"VAE files byte-equal to {flux3_bundle}'s: {same}", flush=True)

    shutil.copyfile(ckpt / "tokenizer" / "tokenizer.json", out / "tokenizer.json")
    files.append("tokenizer.json")
    files += BIO.copy_legal(ckpt, out, ["LICENSE"])

    schedules = BIO.write_schedules(out, mp, buckets, steps)
    files += list(schedules.values())
    layout = BIO.layout(mp, buckets, vpl.R)
    scheduler = dict(sampling or {})
    if lora_dir is None:
        scheduler["cfg"] = "v = v_neg + guidance (v_pos - v_neg), in float32"
    if skip_layer is not None:
        scheduler |= negative_skip(BIO.read_json(out / schedules[str(buckets[0])]), skip_layer)
    BIO.update_bundle(out, bundle_entries(steps, layout, schedules, vname, weights, host, text_entry(out), scheduler,
                                          lora_dir is not None))
    BIO.write_config(out, {"model_type": "moss", "family": mp.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def build_edit(out: Path, edits: list[int]) -> list[str]:
    """An edit's files in a model directory build() wrote (its other files are not touched but bundle.json)."""
    bundle = BIO.read_json(out / "bundle.json")
    if not bundle or bundle.get("family") != mp.FAMILY:
        raise SystemExit(f"{out} is not a {mp.FAMILY} directory")
    steps = int(bundle["scheduler"]["steps"])
    configs = {}
    for K in edits:
        pl = mp.edit_plan(K, steps)
        name = f"schedule_{pl.key}.json"
        (out / name).write_text(json.dumps(mp.schedule(pl)), encoding="utf-8")
        configs[str(K)] = name
        print(f"{name}: {len(pl.ops)} ops, {sum(pl.buffers.values()) / 2**30:.2f} GiB", flush=True)
    BIO.update_bundle(out, {"edit": {
        "configs": configs, "max_refs": mp.MAX_REFS,
        "reference": {
            "latents": "the image's: each reference at the output's size, VAE-encoded (vae_encoder) into LATR",
            "rows": {str(K): mp.edit_rows(K)[1] for K in edits},
            "position": "reference i: (1 + i, 0, h - (H - 1) / 2, w - (W - 1) / 2); text and image as in text to image",
            "attention": "text and image queries see every key; a reference's queries the references' only",
            # MODR: the bundle's "mod" (moss.hpp mod_params) at this timestep, one slot every step reads
            "mod_timestep": 0},
        "lora": "an edit LoRA (chinoll/Moss-Image-Edit: Comfy-Org/MOSS-Image loras/moss_image_edit_lora_rank_64_bf16)"}})
    files = ["bundle.json", *configs.values()]
    print(f"edit -> {out}: {', '.join(files)}")
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--edits", default="", help="only an edit's files, for these configurations (reference rows), "
                                                "into the directory --out (no checkpoint read)")
    ap.add_argument("--checkpoint", default=None, help="the MOSS-Image-SFT diffusers folders")
    ap.add_argument("--lora", default=None, help="the folder of the 4-step LoRA's safetensors (none: the SFT base)")
    ap.add_argument("--vae", default=None, help="FLUX.2 klein's vae folder")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--steps", type=int, default=mp.STEPS, help="the step count MOD / DT are written for")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin and its table in bundle.json; rewrite the rest")
    ap.add_argument("--flux3-bundle", default=None, help="FLUX.3's model directory: check the VAE files are its own")
    ap.add_argument("--uncond-skip-layer", type=int, default=None,
                    help="the block the negative pass bypasses (the SFT pipeline's uncond_skip_layers: 22)")
    BIO.add_guidance_args(ap)
    a = ap.parse_args()
    if a.edits:
        build_edit(Path(a.out).resolve(), BIO.parse_buckets(a.edits))
        return 0
    if not a.checkpoint or not a.vae:
        raise SystemExit("--checkpoint and --vae are needed (but with --edits)")
    ckpt = Path(a.checkpoint).resolve()
    if not list((ckpt / "transformer").glob("*.safetensors")):
        raise SystemExit(f"{ckpt / 'transformer'} has no safetensors")
    out = Path(a.out).resolve()
    files = build(ckpt, Path(a.lora).resolve() if a.lora else None, Path(a.vae).resolve(), out,
                  BIO.parse_buckets(a.buckets), a.jobs, a.steps, a.skip_weights,
                  Path(a.flux3_bundle).resolve() if a.flux3_bundle else None, BIO.guidance_entries(a),
                  a.uncond_skip_layer)
    if a.link_from:
        for n, h in BIO.link_same(Path(a.link_from).resolve(), out, files).items():
            print(f"linked {n} (sha256 {h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

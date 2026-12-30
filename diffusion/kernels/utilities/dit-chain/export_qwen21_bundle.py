r"""export_qwen21_bundle: Qwen-Image 2.1 Turbo as a model directory -- the qwen21_pipeline schedules as files a native
engine replays (export_krea2_bundle.py's layout, for this model).

    python utilities\dit-chain\export_qwen21_bundle.py --checkpoint <Qwen-Image-2.1-Turbo diffusers folders:
        transformer\, text_encoder\, processor\, vae\> --out <dir> [--buckets 1024,...] [--skip-weights]

    bundle.json          family, the layout hash, buckets -> schedule files, the VAE's schedule, weights (name ->
                         {offset, bytes} in transformer.bin, the text encoder's with "file" text_encoder.bin), host
                         (name -> {offset, shape, dtype} in transformer_host.bin), the MOD layout, the scheduler's
                         numbers, the prompt's prefix / suffix and text settings, the embedding table
    config.json          model_type qwen21, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (qwen21_pipeline.schedule)
    schedule_vae512.json the VAE's own configuration (qwen21_vae.py), with vae_decoder_npu.bin, vae_S.bin and its
                         inputs
    transformer.bin      every transformer GEMM weight in dit_gemm's bfp16 packing, 4 KiB aligned
    text_encoder.bin     the text encoder's (its language model's layers), packed the same way
    params.bin           PARAMS (q / k norm weights with the RoPE tables, txt_in's norm, a zero dt, the encoder's)
    params_edit.bin      PARAME of the edit configurations (qwen21_pipeline.fill_edit_params: the text pass's q / k
                         norms with Qwen3-VL's tables to position 1023, a dt of 1)
    mod_<steps>.bin, dt_<steps>.bin   MOD and DT of the default step count (from transformer_host.bin)
    transformer_host.bin  what qwen21_pipeline.qwen21_mod_params reads, bf16 as the checkpoint
    text_embeddings.bin  the language model's embed_tokens as raw bf16 [151936, 4096]
    tokenizer.json       the processor's
    LICENSE              the checkpoint's (Qwen Research License)

Edits (qwen21_pipeline.py EDIT_NOTES): bundle.json "edit_refs" names the vision tower's GGUF (qp.VISION_FILE), which
the folder does not hold (Amuse's stable-diffusion.cpp entry downloads it, the engine finds it in a component folder):
pack it with pack-model.py --optional=<that file> from a folder that has it, then leave it out of the upload. The
entry is "edit_refs", not "edit", as the model was online before its edits (FLUX.3 klein base's rule).

The bucket schedules depend on nothing but the planner: export_flex_kernels.py --family Qwen-Image-2.1-Turbo-NPU2 writes
the same files beside its ELFs.

The base checkpoint (Qwen/Qwen-Image-2.1) has the Turbo's shapes and runs on its kernel set. It has no sample_sigmas: its
scheduler shifts by the image's tokens and stretches to a terminal sigma, so bundle.json's "scheduler" gets
"dynamic_shift" and "shift_terminal" from its scheduler_config.json instead (qwen21_pipeline.sigmas_dynamic,
diffusion/image/qwen21.hpp dynamic_sigmas); MOD / DT of the init files are those of the largest bucket. Its sampling defaults
(--default-steps, --guidance, --negative) go into "scheduler" too, and --link-from the Turbo bundle makes the files
both share hard links.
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
import qwen21_pipeline as qp  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, qp.DEFAULT_BUCKETS))   # the planner's: the kernel set's


def _pack_one(job: tuple[str, str, str]) -> np.ndarray:
    """One weight, packed (a pool worker)."""
    which, name, directory = job
    st = SafeTensors(directory)
    K, N, build = (qp.dit_weight_specs() if which == "dit" else qp.te_weight_specs())[name]
    with qp.te_shape():
        b = build(st.get if which == "dit" else qp.te_getter(st.get))
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """The weights table's weights and their packed sizes, in its order."""
    return BIO.packed_sizes(qp.dit_weight_specs(), qp.te_weight_specs())


def write_weights(out: Path, dit_dir: Path, te_dir: Path, jobs: int) -> dict:
    """transformer.bin and text_encoder.bin, each in the specs' order; returns {w:name: {offset, bytes}} (the text
    encoder's with "file")."""
    dit = [(n, ("dit", n, str(dit_dir))) for n in qp.dit_weight_specs()]
    te = [(n, ("te", n, str(te_dir))) for n in qp.te_weight_specs()]
    return BIO.write_split_weights(out, dit, te, _pack_one, jobs, BIO.packed_sizes(qp.dit_weight_specs()),
                                   BIO.packed_sizes(qp.te_weight_specs()))


def write_vae(ckpt: Path, out: Path) -> tuple[str, list[str]]:
    """The VAE configuration's files (qwen21_vae.py): (its schedule's name, the files)."""
    import qwen21_vae as qv
    return qv.write_bundle_files(ckpt / "vae", out)


def turbo_scheduler(steps: int) -> dict:
    """The Turbo's "scheduler": its fixed sample_sigmas."""
    return {"sample_sigmas": list(qp.SAMPLE_SIGMAS), "steps": steps,
            "sigmas": "sample_sigmas for 8 steps, else linspace(1, 1 / steps, steps); terminal 0",
            "dt": "sigma_next - sigma", "cfg": "none"}


def base_scheduler(sch: dict, steps: int) -> dict:
    """The base checkpoint's "scheduler": its scheduler_config's dynamic shift and terminal stretch."""
    return {"dynamic_shift": [sch["base_image_seq_len"], sch["max_image_seq_len"], sch["base_shift"], sch["max_shift"]],
            "shift_terminal": sch["shift_terminal"], "steps": steps,
            "sigmas": "linspace(1, 1 / steps, steps), exponential shift at mu = calculate_shift(image tokens, "
                      "*dynamic_shift), stretched to shift_terminal; terminal 0 (per steps and tokens)",
            "dt": "sigma_next - sigma"}


def bundle_entries(steps: int, layout: str, schedules: dict, vname: str, weights: dict, host: dict,
                   embed_shape, scheduler: dict) -> dict:
    """bundle.json's entries this script writes."""
    return {
        "family": qp.FAMILY, "layout": layout, "buckets": schedules, "vae": vname,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        # MOD: per step one slot of 6 vectors [slack, v1, v2(, v3), slack, pad] per run, in run order
        # (qwen21_pipeline.qwen21_mod_params); the text runs are t = 0's
        "mod": {"element": qp.EL, "runs": [[n, list(v)] for n, v in qp.MOD_RUNS], "slot_bytes": qp.MOD_SLOT,
                "step_bytes": qp.MOD_STEP, "dt_slot_bytes": qp.DT_SLOT,
                "formulas": {
                    "t": "bf16(bf16(float32(sigma * 1000)) / 1000), and 0 for the text runs",
                    "temb": "bf16(linear_2(bf16(silu(bf16(linear_1(bf16(cos | sin of float32(1000 t) f_i)))))))",
                    "modulation": "bf16(modulation.1(bf16(silu(temb)))): scale1, gate1, scale2, gate2; the gates tanh",
                    "out": "bf16(norm_out.linear(bf16(silu(temb)))): the final norm's scale"}},
        "scheduler": scheduler,
        "ew": qp.EW_ENV, "fa": {"DF_GAP": 1}, "size_step": qp.SIZE_STEP,
        "tokenizer": "tokenizer.json",
        "text": {"prompt_prefix": qp.PROMPT_PREFIX, "prompt_suffix": qp.PROMPT_SUFFIX, "suffix_ids": list(qp.SUFFIX_IDS),
                 "prefix_tokens": qp.PREFIX_TOKENS, "te_rows": qp.TE_ROWS, "max_prompt_tokens": qp.MAX_PROMPT,
                 "pad_id": qp.PAD_ID, "text_rows": qp.L_TXT, "empty_prompt": " "},
        "embed": {"file": "text_embeddings.bin", "rows": int(embed_shape[0]), "dim": int(embed_shape[1])},
        "latent": {"channels": qp.LAT_CH, "row": qp.LAT_LD, "vae": "Qwen-Image 2.1's (qwen21_vae.py)"},
        # edits: the edit configurations are the kernel set's (e<N + r>), their PARAME params_edit.bin
        "edit_refs": {"vision": {"file": qp.VISION_FILE}, "max_refs": qp.MAX_REFS},
    }


def build(ckpt: Path, out: Path, buckets: list[int], jobs: int = 4, steps: int = qp.STEPS,
          skip_weights: bool = False, sampling: dict | None = None) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit, te = SafeTensors(ckpt / "transformer"), SafeTensors(ckpt / "text_encoder")
    get_te = qp.te_getter(te.get)
    cfg = json.loads((ckpt / "transformer" / "config.json").read_text())
    want = dict(attention_head_dim=qp.HD, num_attention_heads=qp.HEADS, num_layers=qp.N_LAYERS, mlp_ratio=3,
                in_channels=qp.LAT_CH, out_channels=qp.LAT_CH, patch_size=1, axes_dims_rope=[16, 56, 56],
                context_in_dim=qp.TE_HID, causal_condition=True)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    tcfg = json.loads((ckpt / "text_encoder" / "config.json").read_text())["text_config"]
    twant = dict(hidden_size=qp.TE_HID, num_attention_heads=qp.TE_HEADS, num_key_value_heads=qp.TE_KV_HEADS,
                 head_dim=qp.HD, intermediate_size=qp.TE_MLP, num_hidden_layers=qp.TE_LAYERS, rms_norm_eps=1e-6,
                 rope_theta=qp.TE_THETA)
    bad |= {f"text_config.{k}": tcfg.get(k) for k, v in twant.items() if tcfg.get(k) != v}
    mi = json.loads((ckpt / "model_index.json").read_text())
    sch = json.loads((ckpt / "scheduler" / "scheduler_config.json").read_text())
    # the Turbo samples its fixed sigmas; the base shifts by the image's tokens (its scheduler_config)
    base = "sample_sigmas" not in mi and sch.get("use_dynamic_shifting") and sch.get("time_shift_type") == "exponential"
    if not base and tuple(mi.get("sample_sigmas", ())) != qp.SAMPLE_SIGMAS:
        bad["model_index.sample_sigmas"] = mi.get("sample_sigmas")
    scheduler = (base_scheduler(sch, steps) if base else turbo_scheduler(steps)) | (sampling or {})
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad}")
    files = []

    if skip_weights:
        weights = BIO.read_weights(out)
        BIO.check_weights(out, weights, weight_sizes())
    else:
        weights = write_weights(out, ckpt / "transformer", ckpt / "text_encoder", jobs)
    files += [BIO.TRANSFORMER, BIO.TEXT_ENCODER]
    for n in (BIO.TRANSFORMER, BIO.TEXT_ENCODER):
        print(f"{n}: {sum(e.get('file', BIO.TRANSFORMER) == n for e in weights.values())} weights, "
              f"{(out / n).stat().st_size / 2**30:.2f} GiB", flush=True)

    qp.fill_params(dit.get, get_te).tofile(out / "params.bin")
    qp.fill_edit_params(get_te).tofile(out / "params_edit.bin")
    host = BIO.write_host(out / "transformer_host.bin", BIO.raw_bf16(dit, qp.host_weight_names()))
    sig = qp.sigmas_dynamic(steps, max(buckets), scheduler["dynamic_shift"], scheduler["shift_terminal"]) if base \
        else qp.qwen21_sigmas(steps)
    qp.qwen21_mod_params(BIO.host_getter(out / "transformer_host.bin", host), sig).tofile(out / f"mod_{steps}.bin")
    qp.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    files += ["params.bin", "params_edit.bin", f"mod_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    vname, vfiles = write_vae(ckpt, out)
    files += vfiles

    raw, meta = BIO.raw_tensor(te, qp.TE_PREFIX + "embed_tokens.weight")
    if meta["dtype"] != "BF16":
        raise SystemExit(f"embed_tokens is {meta['dtype']}: Engine::set_tokens reads bf16")
    if not skip_weights or not (out / "text_embeddings.bin").is_file():
        raw.tofile(out / "text_embeddings.bin")
    shutil.copyfile(ckpt / "processor" / "tokenizer.json", out / "tokenizer.json")
    files += ["text_embeddings.bin", "tokenizer.json"]
    files += BIO.copy_legal(ckpt, out, ["LICENSE"])

    schedules = BIO.write_schedules(out, qp, buckets, steps)
    files += list(schedules.values())
    # the kernel set's layout always holds the VAE configuration's streams (export_flex_kernels)
    layout = BIO.layout(qp, buckets, 512)
    BIO.update_bundle(out, bundle_entries(steps, layout, schedules, vname, weights, host, meta["shape"], scheduler))
    BIO.write_config(out, {"model_type": "qwen21", "family": qp.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the Qwen-Image-2.1-Turbo diffusers folders")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--steps", type=int, default=qp.STEPS, help="the step count MOD / DT are written for")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin, text_encoder.bin and their table in bundle.json; "
                         "rewrite the rest")
    BIO.add_guidance_args(ap)
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    for sub in ("transformer", "text_encoder", "vae"):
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

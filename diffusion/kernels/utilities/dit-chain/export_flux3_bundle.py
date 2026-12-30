r"""export_flux3_bundle: FLUX.3 [klein] as a model directory -- the flux3_pipeline schedules as
files a native engine replays (export_zimage_bundle.py's layout, for this model).

    python utilities\dit-chain\export_flux3_bundle.py --checkpoint <flux-3-image-klein diffusers
        folders: transformer\, text_encoder\, vae\> --out <dir> [--buckets 1024,...]
        [--klein-bundle <FLUX.2-klein-4B-NPU2 model directory>]

    bundle.json          family, the layout hash, buckets -> schedule files, the VAE's
                         schedule, weights (name -> {offset, bytes} in transformer.bin, the
                         text encoder's with "file" text_encoder.bin), host (name -> {offset,
                         shape, dtype} in transformer_host.bin), the MODF layout, the
                         scheduler's numbers, the text window, the prompt template, the
                         embedding table
    config.json          model_type flux3, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (flux3_pipeline.schedule): buffers, init, inputs, ops
                         [[set, stream, [arg...], phase, heads?]]
    schedule_vae512.json the VAE's own configuration: one 512 x 512 tile
    transformer.bin      every transformer GEMM weight in dit_gemm's bfp16 packing,
                         concatenated, each 4 KiB aligned
    text_encoder.bin     the text encoder's (Qwen3-VL's language model layers), packed the same way
    params.bin           PARAMS (the q / k norm weights with FLUX.3's half-angle RoPE tables,
                         the text encoder's with Qwen tables at theta 5e6, its RMSNorm weights)
    modf_<steps>.bin, dt_<steps>.bin   MODF and DT of the default step count
    transformer_host.bin  the two timestep embedders, the four modulation heads and norm_out's
                         linear, BF16 as the checkpoint has them (dtype "bf16" in the table):
                         what flux3_pipeline.flux3_mod_params reads, so the engine can build
                         MODF for any step count
    vae_decoder_npu.bin, vae_S.bin, qin_512.bin   the VAE's packed weights, GroupNorm blocks, QIN:
                         FLUX.2 klein's (bf16 of FLUX.3's float32 VAE is klein's, tensor for
                         tensor); --klein-bundle checks the bytes against its files
    text_embeddings.bin  the language model's embed_tokens as raw bf16 [151936, 2560]
    tokenizer.json       the text encoder's (Qwen3-VL)
    LICENSE.md           the checkpoint's

With --edits (on a directory this script wrote; flux3_pipeline.EDIT_NOTES), what an edit adds, beside the
text-to-image files, which stay as they are:
    transformer_edit.bin  x_embedders.image_cond and the 5 image_cond blocks, packed as transformer.bin's
    transformer_edit_host.bin  the two image_cond modulation heads (bf16): MODR for any step count
    params_edit.bin      PARAMR (the image_cond blocks' q / k norm weights, FLUX.3's tables)
    modr_<steps>.bin     MODR of the default step count
    schedule_e<N>.json   an edit's configuration (N image rows, N reference rows)
    bundle.json "edit"   their tables and the configurations ("edit_refs" for the base checkpoint, which StrixFlow
                         reads as "edit": its edit files are optional in its model.config, see pack-model.py)

Weights are packed straight into their files (no per-weight cache). The bucket schedules depend
on nothing but the planner: export_flex_kernels.py --family FLUX.3-image-klein-NPU2 writes the
same files beside its ELFs.

The base checkpoint (flux-3-image-klein-base) has the same tensors but the target timestep
embedder (it is no flow map): its "mod" "embedders" has no "target" and transformer_host.bin no target
tensors (diffusion/image/flux3.hpp mod_params then adds none). Its sampling defaults (--default-steps,
--guidance, --negative) go into "scheduler", and --link-from the Turbo bundle makes the files
both share hard links.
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
import flux3_pipeline as fp  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, fp.DEFAULT_BUCKETS))   # the planner's: the kernel set's


def _pack_one(job: tuple[str, str, str]) -> np.ndarray:
    """One weight, packed (a pool worker: a fresh interpreter at klein's default shape)."""
    which, name, directory = job
    st = SafeTensors(directory)
    K, N, build = (fp.dit_weight_specs() if which == "dit" else fp.te_weight_specs())[name]
    b = build(st.get if which == "dit" else fp.te_getter(st.get))
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """The weights table's weights and their packed sizes, in its order."""
    return BIO.packed_sizes(fp.dit_weight_specs(), fp.te_weight_specs())


def write_weights(out: Path, dit_dir: Path, te_dir: Path, jobs: int) -> dict:
    """transformer.bin and text_encoder.bin, each in schedule order of the names; returns {w:name: {offset, bytes}}
    (the text encoder's with "file")."""
    dit = [(n, ("dit", n, str(dit_dir))) for n in fp.dit_weight_specs()]
    te = [(n, ("te", n, str(te_dir))) for n in fp.te_weight_specs()]
    return BIO.write_split_weights(out, dit, te, _pack_one, jobs, BIO.packed_sizes(fp.dit_weight_specs()),
                                   BIO.packed_sizes(fp.te_weight_specs()))


def _pack_ref(job: tuple[str, str]) -> np.ndarray:
    """One of an edit's weights, packed (a pool worker)."""
    name, directory = job
    K, N, build = fp.ref_weight_specs()[name]
    b = build(SafeTensors(directory).get)
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def build_edit(ckpt: Path, out: Path, edits: list[int], jobs: int = 4, steps: int = fp.STEPS) -> list[str]:
    """An edit's files in a model directory build() wrote (its other files are not touched but bundle.json)."""
    dit = SafeTensors(ckpt / "transformer")
    todo = [(n, (n, str(ckpt / "transformer"))) for n in fp.ref_weight_specs()]
    weights = BIO.write_weights(out / "transformer_edit.bin", todo, _pack_ref, jobs,
                                sizes=BIO.packed_sizes(fp.ref_weight_specs()))
    fp.fill_ref_params(dit.get).tofile(out / "params_edit.bin")
    cfg = json.loads((ckpt / "transformer" / "config.json").read_text(encoding="utf-8"))
    flow_map = bool(cfg.get("flow_map", False))
    fp.ref_mod_params(dit.get, fp.flux3_sigmas(steps), flow_map=flow_map).tofile(out / f"modr_{steps}.bin")
    host = BIO.write_host(out / "transformer_edit_host.bin", BIO.raw_bf16(dit, fp.ref_host_weight_names()))
    configs = {}
    for N in edits:
        pl = fp.edit_plan(N, steps)
        name = f"schedule_{pl.key}.json"
        (out / name).write_text(json.dumps(fp.schedule(pl)), encoding="utf-8")
        configs[str(N)] = name
        print(f"{name}: {len(pl.ops)} ops, {sum(pl.buffers.values()) / 2**30:.2f} GiB", flush=True)
    # the base's entry is "edit_refs" (StrixFlow reads it as "edit"): its edits came after its first upload, and a
    # StrixFlow.dll released before them, which knows "edit" only, must not offer edits its folder has no files for.
    # The Turbo's stays "edit", as it was uploaded with its edits.
    key, other = ("edit", "edit_refs") if flow_map else ("edit_refs", "edit")
    BIO.update_bundle(out, {key: {
        "configs": configs, "max_refs": 4, "weights_file": "transformer_edit.bin", "weights": weights,
        "host_file": "transformer_edit_host.bin", "host": host,
        # MODR: "mod"'s format (flux3.hpp mod_params), every head on the text's activation
        # silu(TE(0) + TT(target)) ("activation"); the embedders are transformer_host.bin's
        "mod": {"element": fp.EL, "runs": [[n, [list(v) for v in vs]] for n, vs in fp.REF_RUNS],
                "slot_bytes": fp.MOD_SLOT, "step_bytes": fp.MODR_STEP, "sources": fp.REF_MOD_SRC,
                "chunks": {k: ["sh", "sc", "ga"] for k in fp.REF_MOD_SRC},
                "activation": {k: "txt" for k in fp.REF_MOD_SRC},
                "embedders": {"time": "timestep_embedder."} | (
                    {"target": "target_timestep_embedder."} if flow_map else {}),
                "features": {"dim": fp.T_DIM, "flip_sin_to_cos": True, "max_period": 10000,
                             "time": "bf16(bf16(float32(sigma * 1000) / 1000) * 1000)", "bf16": True}}}},
                      owned=(other,))
    files = ["transformer_edit.bin", "transformer_edit_host.bin", "params_edit.bin", f"modr_{steps}.bin", "bundle.json",
             *configs.values()]
    print(f"edit -> {out}: {', '.join(files)}")
    return files


def write_vae(vae_dir: Path, out: Path):
    """The VAE configuration's files: FLUX.2 klein's network (bf16 of these float32 tensors is klein's checkpoint),
    packed from the bf16 values the pipeline runs it at (bundle_io.write_vae_files)."""
    import vae_decoder as vd
    vst = SafeTensors(vae_dir)
    sd = {k: vst.get(k).astype(bfloat16).astype(np.float32) for k in vst._where
          if not k.endswith("num_batches_tracked")}
    return BIO.write_vae_files(out, fp, vd.pack_weights(sd))


def bundle_entries(steps: int, layout: str, schedules: dict, vname: str, weights: dict, host: dict,
                   embed_shape, flow_map: bool = True, sampling: dict | None = None) -> dict:
    """bundle.json's entries this script writes."""
    return {
        "family": fp.FAMILY, "layout": layout, "buckets": schedules, "vae": vname,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        # MODF: per step one slot of 6 vectors [slack, v1, v2(, v3), slack, pad] per run, in run
        # order; a vector (mode, chunk) is chunk `chunk` of sources[mode] @ silu(emb), emb =
        # TE(time) + TT(target) for the image modes and out, TE(0) + TT(target) for txt
        # (flux3_pipeline.mod_vectors); the base (no flow map) has no "target": TE(time), TE(0)
        "mod": {"element": fp.EL, "runs": [[n, [list(v) for v in vs]] for n, vs in fp.MOD_RUNS],
                "slot_bytes": fp.MOD_SLOT, "step_bytes": fp.MODF_STEP, "dt_slot_bytes": fp.DT_SLOT,
                "sources": fp.MOD_SRC, "chunks": {k: list(v) for k, v in fp.MOD_CHUNKS.items()},
                "embedders": {"time": "timestep_embedder."} | (
                    {"target": "target_timestep_embedder."} if flow_map else {}),
                "features": {"dim": fp.T_DIM, "flip_sin_to_cos": True, "max_period": 10000,
                             "time": "bf16(bf16(float32(sigma * 1000) / 1000) * 1000)", "bf16": True}},
        "scheduler": {"shift": fp.SHIFT, "steps": steps, "sigmas": "linspace(1, 1/steps, steps), static shift"} | (
                     {"target": "the next sigma, 0 after the last step"} if flow_map else {}) | {
                     "dt": "sigma_next - sigma"} | (sampling or {}),
        "ew": fp.EW_ENV, "fa": {"DF_GAP": 1},
        "tokenizer": "tokenizer.json", "prompt_template": fp.chat_text("{prompt}"),
        "max_tokens": fp.L_TXT, "text_rows": fp.L_TXT, "pad_id": fp.PAD_ID,
        "window_multiple": fp.TXT_MULTIPLE, "pad_position": fp.PAD_POSITION,
        "embed": {"file": "text_embeddings.bin", "rows": int(embed_shape[0]), "dim": int(embed_shape[1])},
        "latent": {"channels": fp.LAT_CH, "vae": "FLUX.2 klein's (BatchNorm folded into latent_in)"},
    }


def build(ckpt: Path, out: Path, buckets: list[int], jobs: int = 4, steps: int = fp.STEPS,
          skip_weights: bool = False, klein_bundle: Path | None = None, sampling: dict | None = None) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit, te = SafeTensors(ckpt / "transformer"), SafeTensors(ckpt / "text_encoder")
    get_te = fp.te_getter(te.get)
    cfg = json.loads((ckpt / "transformer" / "config.json").read_text())
    want = dict(attention_head_dim=fp.HD, num_attention_heads=fp.HEADS, num_layers=fp.N_MODE,
                num_single_layers=fp.N_SGL, in_channels=fp.LAT_CH, joint_attention_dim=fp.CTX_K,
                mlp_ratio=3.0, axes_dims_rope=[32, 32, 32, 32], rope_theta=10000, timestep_channels=fp.T_DIM)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    # the Turbo is a flow map (a target timestep embedder); the base is not
    flow_map = bool(cfg.get("flow_map", False))
    tcfg = json.loads((ckpt / "text_encoder" / "config.json").read_text())["text_config"]
    twant = dict(hidden_size=fp.TE_HID, num_attention_heads=fp.TE_HEADS, num_key_value_heads=fp.TE_KV_HEADS,
                 head_dim=fp.HD, intermediate_size=fp.TE_MLP, rope_theta=fp.TE_THETA, rms_norm_eps=1e-6)
    bad |= {f"text_config.{k}": tcfg.get(k) for k, v in twant.items() if tcfg.get(k) != v}
    if tcfg.get("num_hidden_layers", 0) < fp.TE_LAYERS + 1:
        bad["text_config.num_hidden_layers"] = tcfg.get("num_hidden_layers")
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

    fp.fill_params(dit.get, get_te).tofile(out / "params.bin")
    sig = fp.flux3_sigmas(steps)
    fp.flux3_mod_params(dit.get, sig, flow_map=flow_map).tofile(out / f"modf_{steps}.bin")
    fp.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    host = BIO.write_host(out / "transformer_host.bin", BIO.raw_bf16(dit, fp.host_weight_names(flow_map)))
    files += ["params.bin", f"modf_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    vpl, vname, vfiles = write_vae(ckpt / "vae", out)
    files += vfiles
    if klein_bundle:
        same = BIO.same_files(klein_bundle, out, vfiles[:3])
        print(f"VAE files byte-equal to {klein_bundle}'s: {same}", flush=True)

    raw, meta = BIO.raw_tensor(te, fp.TE_PREFIX + "embed_tokens.weight")
    if meta["dtype"] != "BF16":
        raise SystemExit(f"embed_tokens is {meta['dtype']}: Engine::set_tokens reads bf16")
    raw.tofile(out / "text_embeddings.bin")
    shutil.copyfile(ckpt / "text_encoder" / "tokenizer.json", out / "tokenizer.json")
    files += ["text_embeddings.bin", "tokenizer.json"]
    files += BIO.copy_legal(ckpt, out, ["LICENSE.md"])

    schedules = BIO.write_schedules(out, fp, buckets, steps)
    files += list(schedules.values())
    layout = BIO.layout(fp, buckets, vpl.R)
    BIO.update_bundle(out, bundle_entries(steps, layout, schedules, vname, weights, host, meta["shape"], flow_map,
                                          sampling))
    BIO.write_config(out, {"model_type": "flux3", "family": fp.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the flux-3-image-klein diffusers folders")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--steps", type=int, default=fp.STEPS, help="the step count MODF / DT are written for")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin, text_encoder.bin and their table in bundle.json; "
                         "rewrite the rest")
    ap.add_argument("--klein-bundle", default=None,
                    help="FLUX.2-klein-4B-NPU2's model directory: check the VAE files are its own")
    ap.add_argument("--edits", default="", help="only an edit's files, for these configurations (image tokens), "
                                                "into --out's existing model directory")
    BIO.add_guidance_args(ap)
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    if a.edits:
        build_edit(ckpt, Path(a.out).resolve(), BIO.parse_buckets(a.edits), a.jobs, a.steps)
        return 0
    for sub in ("transformer", "text_encoder", "vae"):
        if not list((ckpt / sub).glob("*.safetensors")):
            raise SystemExit(f"{ckpt / sub} has no safetensors")
    out = Path(a.out).resolve()
    files = build(ckpt, out, BIO.parse_buckets(a.buckets), a.jobs, a.steps, a.skip_weights,
                  Path(a.klein_bundle).resolve() if a.klein_bundle else None, BIO.guidance_entries(a))
    if a.link_from:
        for n, h in BIO.link_same(Path(a.link_from).resolve(), out, files).items():
            print(f"linked {n} (sha256 {h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

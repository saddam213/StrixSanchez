r"""export_krea2_bundle: Krea 2 Turbo as a model directory -- the krea2_pipeline schedules as files a
native engine replays (export_flux3_bundle.py's layout, for this model).

    python utilities\dit-chain\export_krea2_bundle.py --checkpoint <Krea-2-Turbo diffusers folders:
        transformer\, text_encoder\, tokenizer\, vae\> --out <dir> [--buckets 1024,...]
        [--anima-bundle <Anima-Turbo-NPU2 model directory>]

    bundle.json          family, the layout hash, buckets -> schedule files, the VAE's schedule,
                         weights (name -> {offset, bytes} in transformer.bin, the text encoder's
                         with "file" text_encoder.bin), host (name -> {offset, shape, dtype} in
                         transformer_host.bin), the MOD layout, the scheduler's numbers, the
                         prompt template and text settings, the host's layerwise attention, the
                         embedding table
    config.json          model_type krea2, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (krea2_pipeline.schedule): buffers, init, ones, inputs,
                         host_ops, ops [[set, stream, [arg...], phase, heads?]]
    schedule_vae512.json the VAE's own configuration: one 512 x 512 tile (Anima's)
    transformer.bin      every transformer and text-fusion GEMM weight in dit_gemm's bfp16
                         packing, concatenated, each 4 KiB aligned
    text_encoder.bin     the text encoder's (its language model's layers), packed the same way
    params.bin           PARAMS (q / k norm weights with Krea 2's RoPE tables, the fusion's and
                         txt_in's norms, the projector's weights as dt values, the text encoder's)
    mod_<steps>.bin, dt_<steps>.bin   MOD and DT of the default step count (from transformer_host.bin)
    transformer_host.bin  what krea2_pipeline.krea2_mod_params reads (time_embed, time_mod_proj, the
                         blocks' tables and norms, the final layer's) and the layerwise attention's
                         q / k norms, bf16 (dtype "bf16" in the table) as FLUX.3's
    vae_decoder_npu.bin, vae_S.bin, qin_512.bin   the VAE's packed weights, RMS norm blocks, QIN: Anima's
                         (Krea 2's VAE is bf16-equal to qwen_image_vae, tensor for tensor);
                         --anima-bundle checks the bytes against its files
    text_embeddings.bin  the language model's embed_tokens as raw bf16 [151936, 2560]
    tokenizer.json       the tokenizer's
    LICENSE.pdf          the checkpoint's

Weights are packed straight into their files (no per-weight cache). The bucket schedules depend on
nothing but the planner: export_flex_kernels.py --family Krea-2-Turbo-NPU2 writes the same files
beside its ELFs.

Krea 2 Raw (the base, is_distilled false) has the Turbo's shapes and runs on its kernel set: its mu
follows the image's tokens ("dynamic_shift" in bundle.json's "scheduler", from its
scheduler_config.json), its sampling defaults (--default-steps, --guidance in the standard form,
--negative) go there too, and --link-from the Turbo bundle makes the files both share hard links.
"""

from __future__ import annotations

import argparse
import json
import re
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
import krea2_pipeline as k2  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, k2.DEFAULT_BUCKETS))   # the planner's: the kernel set's


def _pack_one(job: tuple[str, str, str]) -> np.ndarray:
    """One weight, packed (a pool worker: a fresh interpreter at klein's default shape)."""
    which, name, directory = job
    st = SafeTensors(directory)
    K, N, build = (k2.dit_weight_specs() if which == "dit" else k2.te_weight_specs())[name]
    b = build(st.get if which == "dit" else k2.te_getter(st.get))
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """The weights table's weights and their packed sizes, in its order."""
    return BIO.packed_sizes(k2.dit_weight_specs(), k2.te_weight_specs())


def write_weights(out: Path, dit_dir: Path, te_dir: Path, jobs: int) -> dict:
    """transformer.bin and text_encoder.bin, each in the specs' order; returns {w:name: {offset, bytes}} (the text
    encoder's with "file")."""
    dit = [(n, ("dit", n, str(dit_dir))) for n in k2.dit_weight_specs()]
    te = [(n, ("te", n, str(te_dir))) for n in k2.te_weight_specs()]
    return BIO.write_split_weights(out, dit, te, _pack_one, jobs, BIO.packed_sizes(k2.dit_weight_specs()),
                                   BIO.packed_sizes(k2.te_weight_specs()), every=10)


def host_tensors(dit):
    """transformer_host.bin's tensors: krea2_pipeline.host_weight_names, as host_dtype says (f32: the checkpoint's
    float32; bf16: rounded to nearest even)."""
    for name in k2.host_weight_names():
        dtype = k2.host_dtype(name)
        v = dit.get(name)
        yield name, v.astype(np.float32) if dtype == "f32" else v.astype(bfloat16), {"shape": list(v.shape),
                                                                                       "dtype": dtype}


def comfy_vae_key(k: str) -> str | None:
    """diffusers AutoencoderKLQwenImage's decoder key -> ComfyUI's Wan VAE key (anima_pipeline's
    vae_pack_weights reads those); None for what the decode does not use."""
    if k.startswith("post_quant_conv."):
        return "conv2." + k.split(".", 1)[1]
    if not k.startswith("decoder."):
        return None
    for a, b in (("decoder.conv_in.", "decoder.conv1."), ("decoder.norm_out.", "decoder.head.0."),
                 ("decoder.conv_out.", "decoder.head.2."), ("decoder.mid_block.resnets.0.", "decoder.middle.0."),
                 ("decoder.mid_block.attentions.0.", "decoder.middle.1."),
                 ("decoder.mid_block.resnets.1.", "decoder.middle.2.")):
        if k.startswith(a):
            k = b + k[len(a):]
    m = re.match(r"decoder\.up_blocks\.(\d+)\.(resnets|upsamplers)\.(\d+)\.(.*)", k)
    if m:
        k = f"decoder.upsamples.{4 * int(m[1]) + (int(m[3]) if m[2] == 'resnets' else 3)}.{m[4]}"
    if re.match(r"decoder\.(middle\.[02]|upsamples\.\d+)\.", k):
        for a, b in (("norm1.", "residual.0."), ("conv1.", "residual.2."), ("norm2.", "residual.3."),
                     ("conv2.", "residual.6."), ("conv_shortcut.", "shortcut.")):
            k = k.replace("." + a, "." + b)
    return k


def write_vae(vae_dir: Path, out: Path):
    """The VAE configuration's files: Anima's network, packed from the bf16 values (its checkpoint's) under ComfyUI's
    keys (bundle_io.write_vae_files)."""
    import anima_pipeline as ap
    vst = SafeTensors(vae_dir)
    sd = {}
    for k in vst.names():
        c = comfy_vae_key(k)
        if c is not None:
            sd[c] = vst.get(k).astype(bfloat16).astype(np.float32)
    return BIO.write_vae_files(out, k2, ap.vae_pack_weights(sd))


def base_scheduler(sch: dict) -> dict:
    """The Raw (base) checkpoint's "scheduler" keys: mu from the image's tokens (krea2_pipeline.base_mu,
    diffusion/image/krea2.hpp mu), guidance in the standard form (the pipeline's v_pos + g (v_pos - v_neg) is G = 1 + g)."""
    # "mu" stays the Turbo's number: krea2.hpp mu takes dynamic_shift first
    return {"dynamic_shift": [sch["base_image_seq_len"], sch["max_image_seq_len"], sch["base_shift"], sch["max_shift"]],
            "cfg": "v = v_neg + guidance (v_pos - v_neg) (the pipeline's g is guidance - 1)"}


def bundle_entries(steps: int, layout: str, schedules: dict, vname: str, weights: dict, host: dict,
                   embed_shape, scheduler: dict | None = None) -> dict:
    """bundle.json's entries this script writes."""
    return {
        "family": k2.FAMILY, "layout": layout, "buckets": schedules, "vae": vname,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        # MOD: per step, per block runs n1 [slack | a1 | s1 | slack], g1 [g1], n2, g2, then the final
        # run [slack | af | sf | slack]; vectors 6144 bf16, slack 3072 (krea2_pipeline.krea2_mod_params)
        "mod": {"element": k2.EL, "hidden": k2.H, "runs": list(k2.MOD_RUNS), "run_offsets": k2.RUN_OFF,
                "n_run_bytes": k2.N_SLOT, "g_run_bytes": k2.G_SLOT, "block_bytes": k2.BLOCK_SLOT,
                "final_offset": k2.FIN_OFF, "step_bytes": k2.MOD_STEP, "dt_slot_bytes": k2.DT_SLOT,
                "chunks": list(k2.MOD_CHUNKS),
                "formulas": {
                    "t": "bf16(float32(sigma * 1000) / 1000)",
                    "temb": "linear_2(gelu_tanh(linear_1(bf16(cos | sin of 1000 t exp(-ln(1e4) i / 128), i < 128))))",
                    "block": "chunk6(time_mod_proj(gelu_tanh(temb))) + transformer_blocks.j.scale_shift_table",
                    "n1": "(1 + norm1.weight) (1 + prescale), preshift", "g1": "pregate",
                    "n2": "(1 + norm2.weight) (1 + postscale), postshift", "g2": "postgate",
                    "final": "(1 + final_layer.norm.weight) (1 + temb + table[0]), temb + table[1]"}},
        "scheduler": {"mu": k2.MU, "steps": steps, "shift": "exponential: e^mu / (e^mu + (1 / s - 1))",
                      "sigmas": "linspace(1, 1/steps, steps), shifted, terminal 0", "dt": "sigma_next - sigma",
                      "cfg": "none (guidance_scale 0)"} | (scheduler or {}),
        "ew": k2.EW_ENV, "fa": {"DF_GAP": 1},
        "tokenizer": "tokenizer.json",
        "text": {"prompt_prefix": k2.PROMPT_PREFIX, "prompt_suffix": k2.PROMPT_SUFFIX,
                 "suffix_ids": list(k2.SUFFIX_IDS), "prefix_tokens": k2.PREFIX_TOKENS,
                 "te_rows": k2.TE_ROWS, "max_prompt_tokens": k2.MAX_PROMPT, "pad_id": k2.PAD_ID,
                 "taps": list(k2.TAPS), "text_rows": k2.L_TXT,
                 "layerwise_attention": "krea2_pipeline.layerwise_attention, before each schedule host_op"},
        "embed": {"file": "text_embeddings.bin", "rows": int(embed_shape[0]), "dim": int(embed_shape[1])},
        "latent": {"channels": k2.LAT_CH, "row": k2.LAT_LD, "order": "(2 dy + dx) * 16 + c",
                   "vae": "Anima's Qwen-Image VAE (latents_std / latents_mean folded into latent_in)"},
    }


def build(ckpt: Path, out: Path, buckets: list[int], jobs: int = 4, steps: int = k2.STEPS,
          skip_weights: bool = False, anima_bundle: Path | None = None, sampling: dict | None = None) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit, te = SafeTensors(ckpt / "transformer"), SafeTensors(ckpt / "text_encoder")
    get_te = k2.te_getter(te.get)
    cfg = json.loads((ckpt / "transformer" / "config.json").read_text())
    want = dict(attention_head_dim=k2.HD, num_attention_heads=k2.HEADS, num_key_value_heads=k2.KV_HEADS,
                num_layers=k2.N_LAYERS, intermediate_size=k2.MLP, in_channels=k2.LAT_CH, axes_dims_rope=[32, 48, 48],
                rope_theta=1000.0, norm_eps=k2.NORM_EPS, timestep_embed_dim=k2.T_DIM, num_text_layers=k2.N_TAPS,
                text_hidden_dim=k2.F_HID, text_num_attention_heads=k2.F_HEADS, text_num_key_value_heads=k2.F_HEADS,
                text_intermediate_size=k2.F_MLP, num_layerwise_text_blocks=k2.LW_BLOCKS,
                num_refiner_text_blocks=k2.RF_BLOCKS)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    tcfg = json.loads((ckpt / "text_encoder" / "config.json").read_text())["text_config"]
    twant = dict(hidden_size=k2.TE_HID, num_attention_heads=k2.TE_HEADS, num_key_value_heads=k2.TE_KV_HEADS,
                 head_dim=k2.HD, intermediate_size=k2.TE_MLP, rms_norm_eps=1e-6)
    bad |= {f"text_config.{k}": tcfg.get(k) for k, v in twant.items() if tcfg.get(k) != v}
    if tcfg.get("rope_parameters", {}).get("rope_theta") != k2.TE_THETA:
        bad["text_config.rope_parameters.rope_theta"] = tcfg.get("rope_parameters")
    if tcfg.get("num_hidden_layers", 0) < k2.TE_LAYERS + 1:
        bad["text_config.num_hidden_layers"] = tcfg.get("num_hidden_layers")
    mi = json.loads((ckpt / "model_index.json").read_text())
    if list(mi.get("text_encoder_select_layers", [])) != list(k2.TAPS):
        bad["model_index"] = {k: mi.get(k) for k in ("text_encoder_select_layers", "is_distilled")}
    # the Turbo (is_distilled) samples at mu 1.15; Raw shifts by the image's tokens (its scheduler_config)
    sch = json.loads((ckpt / "scheduler" / "scheduler_config.json").read_text())
    scheduler = ({} if mi.get("is_distilled") else base_scheduler(sch)) | (sampling or {})
    mu = k2.base_mu(max(buckets), scheduler["dynamic_shift"]) if "dynamic_shift" in scheduler else k2.MU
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

    k2.fill_params(dit.get, get_te).tofile(out / "params.bin")
    host = BIO.write_host(out / "transformer_host.bin", host_tensors(dit))
    sig = k2.krea2_sigmas(steps, mu)            # the init files: Raw's at the largest bucket
    k2.krea2_mod_params(BIO.host_getter(out / "transformer_host.bin", host), sig).tofile(out / f"mod_{steps}.bin")
    k2.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    files += ["params.bin", f"mod_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    vpl, vname, vfiles = write_vae(ckpt / "vae", out)
    files += vfiles
    if anima_bundle:
        same = BIO.same_files(anima_bundle, out, vfiles[:3])
        av = anima_bundle / vname
        if av.is_file():
            a, b = json.loads(av.read_text()), json.loads((out / vname).read_text())
            same[vname + " (but its model)"] = {**a, "model": None} == {**b, "model": None}
        print(f"VAE files equal to {anima_bundle}'s: {same}", flush=True)

    raw, meta = BIO.raw_tensor(te, k2.TE_PREFIX + "embed_tokens.weight")
    if meta["dtype"] != "BF16":
        raise SystemExit(f"embed_tokens is {meta['dtype']}: Engine::set_tokens reads bf16")
    raw.tofile(out / "text_embeddings.bin")
    shutil.copyfile(ckpt / "tokenizer" / "tokenizer.json", out / "tokenizer.json")
    files += ["text_embeddings.bin", "tokenizer.json"]
    files += BIO.copy_legal(ckpt, out, ["LICENSE.pdf", "LICENSE.md", "LICENSE"])

    schedules = BIO.write_schedules(out, k2, buckets, steps)
    files += list(schedules.values())
    layout = BIO.layout(k2, buckets, vpl.R)
    BIO.update_bundle(out, bundle_entries(steps, layout, schedules, vname, weights, host, meta["shape"], scheduler))
    BIO.write_config(out, {"model_type": "krea2", "family": k2.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the Krea-2-Turbo diffusers folders")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--steps", type=int, default=k2.STEPS, help="the step count MOD / DT are written for")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin, text_encoder.bin and their table in bundle.json; "
                         "rewrite the rest")
    ap.add_argument("--anima-bundle", default=None,
                    help="Anima-Turbo-NPU2's model directory: check the VAE files are its own")
    BIO.add_guidance_args(ap)
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    for sub in ("transformer", "text_encoder", "vae"):
        if not list((ckpt / sub).glob("*.safetensors")):
            raise SystemExit(f"{ckpt / sub} has no safetensors")
    out = Path(a.out).resolve()
    files = build(ckpt, out, BIO.parse_buckets(a.buckets), a.jobs, a.steps, a.skip_weights,
                  Path(a.anima_bundle).resolve() if a.anima_bundle else None, BIO.guidance_entries(a))
    if a.link_from:
        for n, h in BIO.link_same(Path(a.link_from).resolve(), out, files).items():
            print(f"linked {n} (sha256 {h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

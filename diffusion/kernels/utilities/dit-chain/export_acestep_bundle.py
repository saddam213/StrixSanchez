r"""export_acestep_bundle: ACE-Step 1.5 turbo as a model directory -- the acestep_pipeline schedules as files a native
engine replays (export_moss_bundle.py's layout, for this model).

    python utilities\dit-chain\export_acestep_bundle.py --checkpoint <acestep-v15-turbo folder (model.safetensors)>
        --text-encoder <Qwen3-Embedding-0.6B folder> --out <dir> [--buckets 512,1024,...]

    bundle.json          family, kind "audio", the layout hash, buckets -> schedule files, weights (name -> {offset,
                         bytes} in transformer.bin), host (name -> {offset, shape, dtype} in transformer_host.bin),
                         the MOD layout, the scheduler's numbers, the audio settings; the CPU text path's "text"
                         entry (export_acestep_text.py) and the audio VAE's "vae_audio" entry (export_oobleck.py)
                         are kept
    config.json          model_type acestep, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (acestep_pipeline.schedule): buffers, init, ones, inputs, ops
    transformer.bin      every DiT GEMM weight in dit_gemm's bfp16 packing, concatenated, each 4 KiB aligned
    params.bin           PARAMS (the q / k norm weights with the RoPE tables)
    mod_<steps>.bin, dt_<steps>.bin   MOD and DT of the default step count (from transformer_host.bin)
    transformer_host.bin  what acestep_pipeline.acestep_mod_params reads, bf16 as the checkpoint
    tokenizer.json       Qwen3-Embedding's tokenizer (export_acestep_text.py writes it too)

The bucket schedules depend on nothing but the planner: export_flex_kernels.py --family ACE-Step-1.5-Turbo-NPU2 writes
the same files beside its ELFs.

The SFT (and base) checkpoints (is_turbo false) have the turbo's tensors and run on its kernel set: their sampling
defaults (--default-steps, --guidance, --guidance-type apg) go into bundle.json's "scheduler"; the unconditional input
is the checkpoint's null_condition_emb (export_acestep_text.py --null-condition). --link-from the turbo bundle makes the
files both share hard links.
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
import acestep_pipeline as ap  # noqa: E402  (XL turbo: acestep_xl_pipeline, chosen by the checkpoint's hidden size)

DEFAULT_BUCKETS = ",".join(map(str, ap.DEFAULT_BUCKETS))   # the planner's: the kernel set's
# diffusers' AceStepTransformer1DModel names (an "-diffusers" repo's transformer folder) -> ACE-Step's own (decoder.*)
DIFFUSERS_NAMES = ((".to_q.", ".q_proj."), (".to_k.", ".k_proj."), (".to_v.", ".v_proj."), (".to_out.0.", ".o_proj."),
                   (".norm_q.", ".q_norm."), (".norm_k.", ".k_norm."), ("proj_in_conv.", "proj_in.1."),
                   ("proj_out_conv.", "proj_out.1."))


def planner(xl: bool):
    """The planner module of the turbo or of XL turbo."""
    if not xl:
        return ap
    import acestep_xl_pipeline as axp
    return axp


def checkpoint_planner(ckpt: Path):
    """The planner of the checkpoint: XL turbo's (hidden 2560) or the turbo's, by its config.json."""
    return planner(json.loads((ckpt / "config.json").read_text()).get("hidden_size") == 2560)


def open_checkpoint(ckpt) -> "SafeTensors":
    """The DiT's tensors under ACE-Step's own names: its checkpoint as it is, or a diffusers transformer folder (XL
    turbo's) with decoder. put before its names and the attention's and convolutions' names turned back."""
    st = SafeTensors(ckpt)
    if any(k.startswith("decoder.") for k in st.names()):
        return st
    where = {}
    for k, v in st._where.items():
        for a, b in DIFFUSERS_NAMES:
            k = k.replace(a, b)
        where["decoder." + k] = v
    st._where = where
    return st


def _pack_one(job: tuple[str, str, bool]) -> np.ndarray:
    """One weight, packed (a pool worker)."""
    name, ckpt, xl = job
    K, N, build = planner(xl).dit_weight_specs()[name]
    b = build(open_checkpoint(ckpt).get)
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes(pp) -> list[tuple[str, int]]:
    """transformer.bin's weights and their packed sizes, in its order (pp: the planner)."""
    return BIO.packed_sizes(pp.dit_weight_specs())


def write_weights(pp, path: Path, ckpt: Path, jobs: int) -> dict:
    """transformer.bin, in the specs' order (pp: the planner); returns {w:name: {offset, bytes}}."""
    todo = [(n, (n, str(ckpt), pp.XL)) for n in pp.dit_weight_specs()]
    return BIO.write_weights(path, todo, _pack_one, jobs, sizes=weight_sizes(pp))


def bundle_entries(pp, buckets: list[int], steps: int, layout: str, schedules: dict, weights: dict, host: dict,
                   text: dict, sampling: dict | None = None) -> dict:
    """bundle.json's entries this script writes (pp: the planner); "vae_audio" is export_oobleck.py's."""
    return {
        "family": pp.FAMILY, "kind": "audio", "layout": layout, "buckets": schedules,
        "weights_file": "transformer.bin", "weights": weights,
        "host_file": "transformer_host.bin", "host": host,
        # MOD: per step one slot of 6 vectors [slack, v1, v2, v3, slack, pad] per run, in run order
        # (acestep_pipeline.acestep_mod_params)
        "mod": {"element": pp.EL, "runs": list(pp.MOD_RUNS), "slot_bytes": pp.MOD_SLOT, "step_bytes": pp.MOD_STEP,
                "dt_slot_bytes": pp.DT_SLOT, "chunks": list(pp.MOD_CHUNKS), "layers": pp.N_LAYERS,
                "formulas": {
                    "t": "sigma (num_train_timesteps 1); time_embed_r at t - r = 0",
                    "temb": "bf16(linear_2(bf16(silu(bf16(linear_1(bf16(cos | sin of bf16(1000 bf16(t)) f_i)))))))",
                    "proj": "bf16(time_proj(bf16(silu(temb)))) of both paths, summed",
                    "block": "bf16(scale_shift_table + proj): shift_a, scale_a, gate_a, shift_f, scale_f, gate_f",
                    "final": "bf16(scale_shift_table + temb): shift, scale",
                    "m": "bf16(bf16(norm weight) * bf16(1 + scale))",
                    "a<j>": "shift_a, m(self_attn_norm, scale_a)", "r<j>": "gate_a, 0, cross_attn_norm weight",
                    "c<j>": "shift_f, m(mlp_norm, scale_f)",
                    "f<j>": "gate_f, shift_a / m of block j + 1; the last: gate_f, final shift, m(norm_out, final scale)"}},
        "scheduler": {"shift": pp.SHIFT, "steps": steps, "train_steps": 1,
                      "sigmas": "linspace(1, 0, steps + 1)[:-1] shifted (shift t / (1 + (shift - 1) t)), terminal 0",
                      "dt": "sigma_next - sigma", "cfg": "none (turbo)"} | (sampling or {}),
        "ew": pp.EW_ENV, "fa": {}, "gemm": {},
        "tokenizer": "tokenizer.json", "max_tokens": pp.C_ROWS, "text_rows": pp.C_ROWS,
        # export_acestep_text.py's entry (kept where it is, {} until it has run)
        "text": text,
        "audio": {"sample_rate": pp.SAMPLE_RATE, "latents_per_second": pp.LATENTS_PER_SECOND,
                  "frames_per_token": pp.FRAMES_PER_TOKEN, "channels": pp.LAT_CH,
                  "max_seconds": max(buckets) * pp.FRAMES_PER_TOKEN / pp.LATENTS_PER_SECOND},
    }


def build(ckpt: Path, te_dir: Path | None, out: Path, buckets: list[int], jobs: int = 4, steps: int | None = None,
          skip_weights: bool = False, pp=None, sampling: dict | None = None) -> list[str]:
    """Write the model directory; returns the files written. pp: the planner (default: the checkpoint's), steps
    (default: its step count)."""
    pp = pp or checkpoint_planner(ckpt)
    steps = steps or pp.STEPS
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt / "config.json").read_text())
    want = dict(hidden_size=pp.H, intermediate_size=pp.MLP, num_attention_heads=pp.HEADS,
                num_key_value_heads=pp.KV_HEADS, head_dim=pp.HD, num_hidden_layers=pp.N_LAYERS,
                audio_acoustic_hidden_dim=pp.LAT_CH, sliding_window=pp.WINDOW)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    # the turbo runs without guidance; an SFT / base checkpoint is guided (APG with the null condition)
    if not cfg.get("is_turbo") and not (sampling or {}).get("guidance"):
        bad["is_turbo"] = "false: give --guidance (and --guidance-type apg)"
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad}")
    dit = open_checkpoint(ckpt)
    files = []

    if skip_weights:
        weights = BIO.read_weights(out)
        BIO.check_weights(out, weights, weight_sizes(pp))
    else:
        weights = write_weights(pp, out / "transformer.bin", ckpt, jobs)
        BIO.write_json(out / "weights.json", weights)
    files.append("transformer.bin")
    print(f"transformer.bin: {len(weights)} weights, {(out / 'transformer.bin').stat().st_size / 2**30:.2f} GiB",
          flush=True)

    pp.fill_params(dit.get).tofile(out / "params.bin")
    # XL SFT / base ship F32 files of a bf16 model: rounded to bf16 as its inference runs it
    host = BIO.write_host(out / "transformer_host.bin", BIO.raw_bf16(dit, pp.host_weight_names(), round_f32=True))
    sig = pp.acestep_sigmas(steps)
    pp.acestep_mod_params(BIO.host_getter(out / "transformer_host.bin", host), sig).tofile(out / f"mod_{steps}.bin")
    pp.dt_params(sig).tofile(out / f"dt_{steps}.bin")
    files += ["params.bin", f"mod_{steps}.bin", f"dt_{steps}.bin", "transformer_host.bin"]

    if not (out / "tokenizer.json").is_file() and te_dir is not None and (te_dir / "tokenizer.json").is_file():
        shutil.copyfile(te_dir / "tokenizer.json", out / "tokenizer.json")
    if (out / "tokenizer.json").is_file():
        files.append("tokenizer.json")

    schedules = BIO.write_schedules(out, pp, buckets, steps)
    files += list(schedules.values())
    layout = BIO.layout(pp, buckets)
    text = BIO.read_bundle(out).get("text", {})
    sampling = dict(sampling or {})
    if not cfg.get("is_turbo"):
        sampling["cfg"] = "APG on v (guidance_type), the null condition as the unconditional input"
    BIO.update_bundle(out, bundle_entries(pp, buckets, steps, layout, schedules, weights, host, text, sampling))
    BIO.write_config(out, {"model_type": "acestep", "family": pp.FAMILY, "buckets": buckets, "steps": steps,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    a_ = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a_.add_argument("--checkpoint", required=True,
                    help="the acestep-v15-turbo folder, or XL turbo's diffusers transformer folder (hidden 2560)")
    a_.add_argument("--text-encoder", default=None, help="Qwen3-Embedding-0.6B's folder (its tokenizer.json)")
    a_.add_argument("--buckets", default=DEFAULT_BUCKETS, help="song token counts, multiples of 512")
    a_.add_argument("--out", required=True)
    a_.add_argument("--jobs", type=int, default=4, help="packing processes")
    a_.add_argument("--steps", type=int, default=None,
                    help="the step count MOD / DT are written for (default: the checkpoint's model's)")
    a_.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin and its table; rewrite the rest")
    a_.add_argument("--guidance-type", default=None, help="the guidance's kind for bundle.json (apg for ACE-Step 1.5)")
    BIO.add_guidance_args(a_)
    a = a_.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    if not list(ckpt.glob("*.safetensors")) or not (ckpt / "config.json").is_file():
        raise SystemExit(f"{ckpt} has no safetensors or no config.json")
    # XL turbo (hidden 2560) has a plan of its own
    out = Path(a.out).resolve()
    sampling = ({"guidance_type": a.guidance_type} if a.guidance_type else {}) | BIO.guidance_entries(a)
    files = build(ckpt, Path(a.text_encoder).resolve() if a.text_encoder else None, out,
                  BIO.parse_buckets(a.buckets, "tokens"), a.jobs, a.steps, a.skip_weights, checkpoint_planner(ckpt),
                  sampling)
    if a.link_from:
        for n, h in BIO.link_same(Path(a.link_from).resolve(), out, files).items():
            print(f"linked {n} (sha256 {h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

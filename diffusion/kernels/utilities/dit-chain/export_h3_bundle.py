r"""export_h3_bundle: MiniMax-H3-Image (WaveCut/MiniMax-H3-Image-Pruned's diffusers transformer) as a model directory --
the h3_pipeline schedules as files a native engine replays (export_ideogram_bundle.py's layout, for this model).

    python utilities\dit-chain\export_h3_bundle.py --checkpoint <MiniMax-H3-Image-Pruned\transformer>
        --configs <MiniMax-H3-Image folder: pdd_config.json, LICENSE> --out <dir> [--buckets 1024,...] [--jobs 4]
        [--skip-weights]

    bundle.json          family, the layout hash, buckets -> schedule files, weights (name -> {offset, bytes} in
                         transformer.bin), the MOD layout, the scheduler's numbers, the canvas rule. The CPU text path's
                         "text" and the VAE's "vae_image" entries (export_h3_text.py, export_h3_vae.py write them into
                         the same bundle.json), and any other entry this script does not write, are kept
    config.json          model_type h3, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (h3_pipeline.schedule): buffers, init, ones, inputs, ops
    transformer.bin      every transformer GEMM weight in dit_gemm's bfp16 packing, concatenated, each 4 KiB aligned
    weights.json         transformer.bin's table, written as soon as transformer.bin is complete (--skip-weights
                         reads it)
    params.bin           PARAMS: the q / k norm weights with the RoPE's static tables (the request elements zero: the
                         engine writes h3_pipeline.rope_request there per request, schedule inputs "rope")
    mod_6.bin, dt_6.bin  MOD and DT of the fixed 6-step grid (nothing else changes them), from the checkpoint's own
                         time embedder and AdaLN projections at the grid's timesteps
    LICENSE              the MiniMax-H3-Image Community License (from --configs)

The bucket schedules depend on nothing but the planner: export_flex_kernels.py --family MiniMax-H3-Image-NPU2 writes the
same files beside its ELFs. No VAE configuration: the image VAE is the CPU's.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import klein_pipeline as kp  # noqa: E402  (bundle_io puts open_kernels on the path)
from safetensors_np import SafeTensors  # noqa: E402
import h3_pipeline as hp  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, hp.DEFAULT_BUCKETS))   # the planner's: the kernel set's
# the bundle.json entries this script writes (every other entry of an existing bundle.json is kept)
OWN = ("family", "layout", "buckets", "steps", "token_px", "weights_file", "weights", "mod", "scheduler", "canvas", "ew",
       "fa", "gemm", "text_rows", "max_tokens", "latent", "checkpoint")


def _pack_one(job: tuple[str, str]) -> np.ndarray:
    """One weight, packed (a pool worker)."""
    name, dit_dir = job
    K, N, build = hp.dit_weight_specs()[name]
    b = build(SafeTensors(dit_dir).get)
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def weight_sizes() -> list[tuple[str, int]]:
    """transformer.bin's weights and their packed sizes, in its order: its table is fixed by the shapes alone."""
    return BIO.packed_sizes(hp.dit_weight_specs())


def write_weights(path: Path, dit_dir: Path, jobs: int) -> dict:
    """transformer.bin, in the specs' order; returns {w:name: {offset, bytes}}."""
    todo = [(n, (n, str(dit_dir))) for n in hp.dit_weight_specs()]
    return BIO.write_weights(path, todo, _pack_one, jobs, every=10, sizes=weight_sizes())


def engine_weights(weights: dict) -> dict:
    """The table bundle.json gives the engine: the six PDD heads as one weight, w:pdd (they are back to back), whose
    step s view the schedules read at s * PDD_BYTES."""
    heads = [weights[f"w:pdd{s}"] for s in range(hp.STEPS)]
    if any(h["bytes"] != hp.PDD_BYTES or h["offset"] != heads[0]["offset"] + s * hp.PDD_BYTES
           for s, h in enumerate(heads)):
        raise SystemExit("transformer.bin's PDD heads are not back to back")
    out = {k: v for k, v in weights.items() if not (k.startswith("w:pdd") and k[5:].isdigit())}
    out["w:pdd"] = {"offset": heads[0]["offset"], "bytes": hp.STEPS * hp.PDD_BYTES}
    return out


def check_checkpoint(dit) -> dict:
    """The shapes these schedules were built for; returns what the report prints (the AdaLN input width: 8 in the
    pruned form, 2688 in the official one)."""
    def shape(name):
        if name not in dit._where:
            raise SystemExit(f"not the checkpoint these schedules were built for: {name} is missing")
        return list(dit._where[name][1]["shape"])
    blocks = len({k.split(".")[1] for k in dit._where if k.startswith("transformer_blocks.")})
    heads = len({k.split(".")[1] for k in dit._where if k.startswith("pdd_proj_out.")})
    b0 = "transformer_blocks.0."
    adaln = shape(b0 + "adaln_proj.linear.weight")
    want = {"blocks": (blocks, hp.N_LAYERS), "pdd heads": (heads, hp.STEPS),
            "proj_in": (shape("proj_in.weight"), [hp.H, hp.LAT_CH]),
            "to_q": (shape(b0 + "attn.to_q.weight"), [hp.INNER, hp.H]),
            "to_k": (shape(b0 + "attn.to_k.weight"), [hp.INNER, hp.H]),
            "to_v": (shape(b0 + "attn.to_v.weight"), [hp.INNER, hp.H]),
            "to_out": (shape(b0 + "attn.to_out.0.weight"), [hp.H, hp.INNER]),
            "ff in": (shape(b0 + "ff.net.0.proj.weight"), [2 * hp.MLP, hp.H]),
            "ff out": (shape(b0 + "ff.net.2.weight"), [hp.H, hp.MLP]),
            "norm_q": (shape(b0 + "attn.norm_q.weight"), [hp.HD]),
            "norm1": (shape(b0 + "norm1.weight"), [hp.H]),
            "pdd": (shape("pdd_proj_out.0.weight"), [hp.LAT_CH, hp.H]),
            "adaln out": (adaln[0], hp.MODALITIES * len(hp.MOD_CHUNKS) * hp.H),
            "norm_out out": (shape("norm_out.linear.weight")[0], 2 * hp.H),
            "time embedder": (shape("time_embedder.linear_2.weight")[0], adaln[1])}
    bad = {k: v for k, v in want.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad}")
    return {"adaln_input": adaln[1], "time_embed_hidden": shape("time_embedder.linear_1.weight")[0],
            "dtypes": sorted({m["dtype"] for _, m in dit._where.values()})}


def check_grid(configs: Path | None) -> None:
    """pdd_config.json's sigmas must be the planner's grid (the heads are distilled on it)."""
    if configs is None or not (configs / "pdd_config.json").is_file():
        print("no pdd_config.json (--configs): the grid is h3_pipeline.SIGMAS unchecked", flush=True)
        return
    cfg = json.loads((configs / "pdd_config.json").read_text(encoding="utf-8"))
    if cfg.get("num_inference_steps") != hp.STEPS or tuple(cfg.get("sigmas", ())) != hp.SIGMAS:
        raise SystemExit(f"pdd_config.json's grid is not h3_pipeline's: {cfg}")


def build(ckpt: Path, out: Path, buckets: list[int], jobs: int = 4, skip_weights: bool = False,
          configs: Path | None = None) -> list[str]:
    """Write the model directory; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    dit = SafeTensors(ckpt)
    info = check_checkpoint(dit)
    check_grid(configs)
    print(f"checkpoint: {len(dit._where)} tensors, dtypes {info['dtypes']}, AdaLN input {info['adaln_input']} "
          f"(time embedder {info['time_embed_hidden']} -> {info['adaln_input']})", flush=True)
    files = []

    # the weights' table is kept beside transformer.bin as soon as it is complete (a --skip-weights run reads it)
    if skip_weights:
        weights = BIO.read_weights(out)
        BIO.check_weights(out, weights, weight_sizes())
    else:
        weights = write_weights(out / "transformer.bin", ckpt, jobs)
        BIO.write_json(out / "weights.json", weights)
    files += ["transformer.bin", "weights.json"]
    print(f"transformer.bin: {len(weights)} weights, {(out / 'transformer.bin').stat().st_size / 2**30:.2f} GiB",
          flush=True)

    # PARAMS, MOD and DT: everything the fixed grid needs (no transformer_host.bin: nothing is made again per request
    # but the RoPE's request element)
    hp.fill_params(dit.get).tofile(out / "params.bin")
    t0 = time.time()
    ts = hp.model_time()
    hp.h3_mod_params(dit.get, ts).tofile(out / f"mod_{hp.STEPS}.bin")
    hp.dt_params().tofile(out / f"dt_{hp.STEPS}.bin")
    print(f"params.bin, mod_{hp.STEPS}.bin, dt_{hp.STEPS}.bin ({time.time() - t0:.0f} s)", flush=True)
    files += ["params.bin", f"mod_{hp.STEPS}.bin", f"dt_{hp.STEPS}.bin"]

    if configs is not None:
        files += BIO.copy_legal(configs, out, ["LICENSE"])

    schedules = BIO.write_schedules(out, hp, buckets, hp.STEPS)
    files += list(schedules.values())
    layout = BIO.layout(hp, buckets)
    kept = BIO.update_bundle(out, bundle_entries(layout, schedules, engine_weights(weights)), OWN)
    if kept:
        print(f"bundle.json: kept {kept}", flush=True)
    if "text" not in kept:
        print("no text entry: export_h3_text.py writes it into the same folder", flush=True)
    BIO.write_config(out, {"model_type": "h3", "family": hp.FAMILY, "buckets": buckets, "steps": hp.STEPS,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def bundle_entries(layout: str, schedules: dict, weights: dict) -> dict:
    """bundle.json's entries this script writes (OWN); weights: the engine's table (engine_weights)."""
    sig = hp.h3_sigmas()
    return {
        "family": hp.FAMILY, "layout": layout, "buckets": schedules, "steps": hp.STEPS,
        "token_px": hp.PATCH_PX,                 # pixels per token side (the other families' 16)
        "weights_file": "transformer.bin", "weights": weights,
        # MOD: per step, block and modality (image, then text) the runs n1 [slack, scale x2, shift x2, slack], g1 [gate
        # x2], n2, g2, each on its own pages; then the final run (h3_pipeline.h3_mod_params)
        "mod": {"element": hp.EL, "hidden": hp.H, "layers": hp.N_LAYERS, "modalities": ["image", "text"],
                "runs": list(hp.MOD_RUNS), "run_offsets": hp.RUN_OFF, "n_run_bytes": hp.N_RUN,
                "g_run_bytes": hp.G_RUN, "modality_bytes": hp.MOD_SLOT, "block_bytes": hp.BLOCK_SLOT,
                "final_offset": hp.FIN_OFF, "step_bytes": hp.MOD_STEP, "dt_slot_bytes": hp.DT_SLOT,
                "chunks": list(hp.MOD_CHUNKS),
                "formulas": {
                    "t": "the scheduler's timestep float32(1 - sigma)",
                    "temb": "time_embedder(Timesteps(256, flip_sin_to_cos)(t)) (float32: linear_1, silu, linear_2)",
                    "a": "bf16(silu(temb))",
                    "mod": "bf16(transformer_blocks.j.adaln_proj.linear(a)) as [3 modalities, 6 chunks, 5376]: "
                           "shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp; image rows modality 0, "
                           "text rows 1",
                    "n1": "bf16(norm1.weight * (1 + scale_msa)) folded in fp32 (make_test.h3_norm_params), shift_msa",
                    "g1": "gate_msa (make_test.h3_gate_params)",
                    "n2": "bf16(norm2.weight * (1 + scale_mlp)), shift_mlp", "g2": "gate_mlp",
                    "final": "bf16(norm_out.norm.weight * (1 + scale)), shift: bf16(norm_out.linear(a)) = "
                             "[shift | scale]"}},
        "scheduler": {"steps": hp.STEPS, "grid": list(hp.SIGMAS), "sigmas": sig.tolist(),
                      "timesteps": hp.model_time(sig).tolist(), "dt": hp.step_dt(sig).tolist(),
                      "sigmas_rule": "the checkpoint's grid (pdd_config.json): t = float32(1 - sigma), sigma = "
                                     "float32(1 - t), terminal 0",
                      "dt_rule": "sigma - sigma_next (float32): x + dt v, v the data-ward velocity",
                      "heads": "step s runs pdd_proj_out[s] (w:pdd, s PDD_BYTES on)",
                      "cfg": "none (guidance-distilled)"},
        # MiniMax-H3-Image's own rule: an image below 4 MP is generated on a canvas scaled up to 4 MP (sides multiples
        # of 32) and resized back after decoding. The engine uses the smallest bucket's area instead (an image below it
        # runs in that bucket anyway; 4 MP takes 3.5 times as long), STRIXFLOW_CANVAS_AREA asks for this one
        "canvas": {"size_step": hp.SIZE_STEP, "patch_px": hp.PATCH_PX, "min_generation_area": 2048 * 2048,
                   "rule": "scale = max(1, sqrt(min_area / (w h))); sides floor(side scale / 32) * 32 (the "
                           "pipeline rounds: floor keeps T <= the bucket); decode, then LANCZOS to w x h"},
        "ew": hp.EW_ENV, "fa": {"DF_GAP": 1, "head_dim": hp.FA_HD}, "gemm": {},
        "text_rows": hp.L_TXT, "max_tokens": hp.L_TXT,  # the prompt's tokens at most (the shim cuts it there)
        "latent": {"channels": 24, "values": hp.LAT_CH, "row": hp.LAT_LD,
                   "order": "token (r, c) row-major, its 96 values first in a LAT row: 4 ch + 2 dy + dx = channel ch "
                            "of latent pixel (2 r + dy, 2 c + dx) (the pipeline's patchify); column 96 is 1.0",
                   "vae": "the CPU's (h3_vae.hpp): decode(lat, 2 grid_h, 2 grid_w, ld 128)"},
        "checkpoint": {"transformer": "WaveCut/MiniMax-H3-Image-Pruned transformer/ (diffusers, AdaLN as a one-hot "
                                      "code of the grid's timesteps)",
                       "configs": "MiniMaxAI/MiniMax-H3-Image (pdd_config.json, LICENSE)"},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the transformer folder (diffusers shards) of "
                                                        "WaveCut/MiniMax-H3-Image-Pruned")
    ap.add_argument("--configs", default=None, help="MiniMaxAI/MiniMax-H3-Image's folder (pdd_config.json, LICENSE)")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="image token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin and weights.json; rewrite the rest")
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve()
    if not list(ckpt.glob("*.safetensors")):
        raise SystemExit(f"{ckpt} has no safetensors")
    build(ckpt, Path(a.out).resolve(), BIO.parse_buckets(a.buckets), a.jobs, a.skip_weights,
          Path(a.configs).resolve() if a.configs else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

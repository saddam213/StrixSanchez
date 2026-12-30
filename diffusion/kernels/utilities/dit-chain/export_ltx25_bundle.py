r"""export_ltx25_bundle: LTX-2.5's distilled DiT (unsloth/LTX-2.5-FP8's diffusers transformer/), its video stream, as a
model directory -- the ltx25_pipeline schedules as files a native engine replays (export_h3_bundle.py's layout, for this
model), packed shard by shard so the source shards and the packed weights never have to be on disk together.

    python utilities\dit-chain\export_ltx25_bundle.py --checkpoint <LTX-2.5\transformer> --configs <LTX-2.5 folder:
        LICENSE> --out <dir> [--buckets 1024,...] [--jobs 4] [--skip-weights] [--status]

Shard by shard: every run packs the weights whose tensors are in the shards present (a shard still downloading is
skipped), appends them to transformer.bin.part and records them in <out>\export_ltx25\progress.json; it keeps what
PARAMS and MOD read (every block's biases, norm weights and tables: 9 MB) and the time embeddings of the 8 steps in the
same folder, and lists the shards it no longer needs (delete them, bring the next, run again). Once every weight is
packed it writes the model directory. A crash mid-weight is undone on the next run (transformer.bin.part is cut back
to the last recorded weight). The order of the weights in transformer.bin is the order they were packed in:
weights.json has the table.

    bundle.json          family, kind "video", the layout hash, buckets -> schedule files, weights (name -> {offset,
                         bytes} in transformer.bin), the MOD layout, the scheduler's numbers, the video rules, the
                         latent row. The CPU text path's "text" and the decoder's "vae_video" entries (written into
                         the same bundle.json by their exporters), and any other entry this script does not write,
                         are kept
    config.json          model_type ltx25, family, buckets, steps, the layout hash
    schedule_t<N>.json   a token bucket (ltx25_pipeline.schedule): buffers, init, ones, inputs, ops
    transformer.bin      every transformer GEMM weight of the video stream in dit_gemm's bfp16 packing, each 4 KiB
                         aligned (14.9 GB)
    weights.json         transformer.bin's table, written once transformer.bin is complete (--skip-weights reads it)
    params.bin           PARAMS: per block the q / k norms' weights and biases and the hgate runs (v's and the gate
                         logits' biases), both attentions
    mod_8.bin, dt_8.bin  MOD and DT of the fixed 8-step grid (nothing else changes them), from the checkpoint's own
                         time_embed, prompt_adaln and tables at the grid's timesteps, as the bf16 pipeline computes them
    LICENSE              the LTX-2 Community License (from --configs)

The bucket schedules depend on nothing but the planner: export_flex_kernels.py --family LTX-2.5-Distilled-NPU2 writes the
same files beside its ELFs. No VAE configuration: the video decoder is the CPU's.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import klein_pipeline as kp  # noqa: E402  (bundle_io puts open_kernels on the path)
from safetensors_np import SafeTensors  # noqa: E402
import ltx25_pipeline as lp  # noqa: E402

DEFAULT_BUCKETS = ",".join(map(str, lp.DEFAULT_BUCKETS))   # the planner's: the kernel set's
WORK = "export_ltx25"
# the bundle.json entries this script writes (every other entry of an existing bundle.json is kept)
OWN = ("family", "kind", "layout", "buckets", "steps", "token_px", "weights_file", "weights", "mod", "scheduler", "video",
       "inputs", "ew", "fa", "gemm", "text_rows", "max_tokens", "latent", "streams", "checkpoint")
# what the time embeddings read (cached as the 8 steps' vectors, not as tensors)
TIME_MODULES = ("time_embed.", "prompt_adaln.")
TIME_TENSORS = tuple(m + t for m in TIME_MODULES for t in
                     [f"emb.timestep_embedder.linear_{i}.{p}" for i in (1, 2) for p in ("weight", "bias")]
                     + ["linear.weight", "linear.bias"])
# the transformer's config as the planner has it (a config.json beside the shards is checked against it)
CONFIG = {"num_layers": lp.N_LAYERS, "num_attention_heads": lp.HEADS, "attention_head_dim": lp.HD,
          "cross_attention_dim": lp.H, "in_channels": lp.LAT_CH, "out_channels": lp.LAT_CH, "patch_size": 1,
          "patch_size_t": 1, "ff_bias": False, "gated_attn": True, "cross_attn_mod": True, "use_prompt_adaln_single": True,
          "rope_type": "split", "qk_norm": "rms_norm_across_heads", "norm_eps": lp.NORM_EPS, "rope_theta": lp.ROPE_THETA,
          "pos_embed_max_pos": 20, "base_height": 2048, "base_width": 2048, "vae_scale_factors": [8, 32, 32],
          "causal_offset": lp.CAUSAL_OFFSET, "rope_double_precision": True, "timestep_scale_multiplier": 1000,
          "activation_fn": "gelu-approximate", "norm_elementwise_affine": False, "attention_bias": True,
          "attention_out_bias": True}


def expected_shapes() -> dict[str, list[int]]:
    """Every tensor this export reads, with the shape the planner was built for."""
    H, HEADS, MLP = lp.H, lp.HEADS, lp.MLP
    out = {"proj_in.weight": [H, lp.LAT_CH], "proj_in.bias": [H], "proj_out.weight": [lp.LAT_CH, H],
           "proj_out.bias": [lp.LAT_CH], "scale_shift_table": [2, H]}
    for m, n_mod in (("time_embed.", 9), ("prompt_adaln.", 2)):
        p = m + "emb.timestep_embedder."
        out |= {p + "linear_1.weight": [H, 256], p + "linear_1.bias": [H], p + "linear_2.weight": [H, H],
                p + "linear_2.bias": [H], m + "linear.weight": [n_mod * H, H], m + "linear.bias": [n_mod * H]}
    for j in range(lp.N_LAYERS):
        p = f"transformer_blocks.{j}."
        out |= {p + "scale_shift_table": [len(lp.MOD_CHUNKS), H], p + "prompt_scale_shift_table": [len(lp.KV_CHUNKS), H],
                p + "ff.net.0.proj.weight": [MLP, H], p + "ff.net.2.weight": [H, MLP]}
        for a in ("attn1", "attn2"):
            for c in ("to_q", "to_k", "to_v", "to_out.0"):
                out |= {p + f"{a}.{c}.weight": [H, H], p + f"{a}.{c}.bias": [H]}
            out |= {p + f"{a}.to_gate_logits.weight": [HEADS, H], p + f"{a}.to_gate_logits.bias": [HEADS],
                    p + f"{a}.norm_q.weight": [H], p + f"{a}.norm_k.weight": [H]}
    return out


def bits(x: np.ndarray) -> np.ndarray:
    """bf16 bits (uint16) of float32 values that are bf16 (the checkpoint's: exact)."""
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def unbits(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


class Store:
    """The checkpoint's tensors: the complete shards of --checkpoint, then the work folder's copies (small/, src/)."""

    def __init__(self, ckpt: Path | None, work: Path, quiet: bool = False):
        self.work = work
        self.shards, self.where = {}, {}
        for f in (sorted(ckpt.glob("*.safetensors")) if ckpt else []):
            try:
                with open(f, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    hdr = json.loads(fh.read(n))
            except (struct.error, ValueError):           # not even its header yet: a download just started
                if not quiet:
                    print(f"{f.name}: {f.stat().st_size} bytes, no complete header (still downloading?): skipped",
                          flush=True)
                continue
            hdr.pop("__metadata__", None)
            need = 8 + n + max((m["data_offsets"][1] for m in hdr.values()), default=0)
            if f.stat().st_size < need:
                if not quiet:
                    print(f"{f.name}: {f.stat().st_size} of {need} bytes (still downloading?): skipped", flush=True)
                continue
            st = SafeTensors(f)
            self.shards[f.name] = st
            for name in st.names():
                self.where.setdefault(name, f.name)

    def shard_meta(self, name: str) -> dict:
        st = self.shards[self.where[name]]
        return st._where[name][1]

    def cached(self, name: str) -> Path | None:
        for sub in ("small", "src"):
            p = self.work / sub / (name + ".npy")
            if p.is_file():
                return p
        return None

    def has(self, name: str) -> bool:
        return name in self.where or self.cached(name) is not None

    def get(self, name: str) -> np.ndarray:
        if name in self.where:
            return self.shards[self.where[name]].get(name)
        p = self.cached(name)
        if p is None:
            raise KeyError(f"{name}: not in the shards present nor in {self.work}")
        return unbits(np.load(p))

    def keep(self, name: str, sub: str) -> None:
        """Copy a tensor of a shard into the work folder (raw bf16)."""
        d = self.work / sub
        d.mkdir(parents=True, exist_ok=True)
        meta = self.shard_meta(name)
        if meta["dtype"] != "BF16":
            raise SystemExit(f"{name}: {meta['dtype']}, the export keeps bf16 tensors")
        tmp = d / (name + ".tmp.npy")
        np.save(tmp, bits(self.get(name)))
        tmp.replace(d / (name + ".npy"))


def check_checkpoint(store: Store, ckpt: Path | None) -> None:
    """The shapes and dtypes of the tensors present, and the config beside them, against what the planner was built
    for."""
    want = expected_shapes()
    bad = {}
    for name, f in store.where.items():
        if name in want:
            meta = store.shards[f]._where[name][1]
            if list(meta["shape"]) != want[name] or meta["dtype"] != "BF16":
                bad[name] = (meta["dtype"], meta["shape"], want[name])
    if bad:
        raise SystemExit(f"not the checkpoint these schedules were built for: {bad}")
    cfg = ckpt / "config.json" if ckpt else None
    if cfg and cfg.is_file():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        diff = {k: (c.get(k), v) for k, v in CONFIG.items() if c.get(k) != v}
        if diff:
            raise SystemExit(f"{cfg}: not the transformer these schedules were built for: {diff}")


def _pack_one(job: tuple[str, str, str]) -> np.ndarray:
    """One weight, packed (a pool worker)."""
    name, ckpt, work = job
    store = Store(Path(ckpt) if ckpt else None, Path(work), quiet=True)
    K, N, build, _ = lp.dit_weight_specs()[name]
    b = build(store.get)
    assert b.shape == (K, N), (name, b.shape, (K, N))
    return kp.pack_b_cols(b)


def pack_weights(store: Store, ckpt: Path | None, work: Path, out: Path, jobs: int) -> dict:
    """Pack every weight whose tensors are all here (keeping the tensors of a weight split over two shards until its
    other part arrives); returns progress.weights."""
    prog = BIO.Progress(out, work)
    specs = lp.dit_weight_specs()
    todo, parts = [], []
    for name, (K, N, _, srcs) in specs.items():
        if f"w:{name}" in prog.weights:
            continue
        have = [s for s in srcs if store.has(s)]
        if len(have) == len(srcs):
            todo.append(name)
        elif have:
            parts += [s for s in have if s in store.where]
    for s in parts:
        store.keep(s, "src")
    if parts:
        print(f"kept {len(parts)} tensors of weights split over shards: {parts}", flush=True)
    if todo:
        t0 = time.time()
        nb = sum(specs[n][0] * specs[n][1] * 9 // 8 for n in todo)
        print(f"packing {len(todo)} weights ({nb / 2**30:.2f} GiB), {jobs} at a time", flush=True)
        jobs_ = [(n, str(ckpt) if ckpt else "", str(work)) for n in todo]
        with ProcessPoolExecutor(jobs) as ex:
            for i, (name, packed) in enumerate(zip(todo, ex.map(_pack_one, jobs_))):
                K, N = specs[name][:2]
                assert packed.size == K * N * 9 // 8, (name, packed.size)
                prog.add(name, packed)
                if i % 8 == 0 or i == len(todo) - 1:
                    print(f"  [{i + 1}/{len(todo)}] {name}  {prog.part.stat().st_size / 2**30:.2f} GiB  "
                          f"{time.time() - t0:.0f} s", flush=True)
    # the split weights' kept tensors are not needed once they are packed
    for name, (_, _, _, srcs) in specs.items():
        if f"w:{name}" in prog.weights:
            for s in srcs:
                p = work / "src" / (s + ".npy")
                if p.is_file():
                    p.unlink()
    return prog.weights


def keep_small(store: Store, work: Path) -> list[str]:
    """Copy what PARAMS and MOD read (lp.small_tensor_names, but the time modules) out of the shards; compute the 8
    steps' time vectors once the time modules are all here. Returns what is still missing."""
    small = [n for n in lp.small_tensor_names() if n not in TIME_TENSORS]
    for n in small:
        if n in store.where and not (work / "small" / (n + ".npy")).is_file():
            store.keep(n, "small")
    tvf = work / "time_vectors.npz"
    if not tvf.is_file() and all(n in store.where for n in TIME_TENSORS):
        tv = lp.time_vectors(store.get)
        tmp = work / "time_vectors.tmp.npz"
        np.savez(tmp, timesteps=lp.model_time(), **tv)
        tmp.replace(tvf)
        print(f"time vectors of the {lp.STEPS} steps -> {tvf}", flush=True)
    missing = [n for n in small if not (work / "small" / (n + ".npy")).is_file()]
    return missing + ([] if tvf.is_file() else ["time_embed / prompt_adaln (the time vectors)"])


def time_vectors(work: Path) -> dict:
    z = np.load(work / "time_vectors.npz")
    if not np.array_equal(z["timesteps"], lp.model_time()):
        raise SystemExit(f"{work / 'time_vectors.npz'}: made for other timesteps")
    return {k: z[k] for k in ("temb", "emb", "temb_p")}


def done_shards(store: Store, packed: dict, work: Path) -> list[str]:
    """The shards present whose every tensor this export reads is packed or kept."""
    specs = lp.dit_weight_specs()
    by_src = {}
    for name, (_, _, _, srcs) in specs.items():
        for s in srcs:
            by_src[s] = name
    out = []
    for f, st in store.shards.items():
        ok = True
        for n in st.names():
            if n in by_src:
                ok &= f"w:{by_src[n]}" in packed
            elif n in TIME_TENSORS:
                ok &= (work / "time_vectors.npz").is_file()
            elif n in expected_shapes():
                ok &= (work / "small" / (n + ".npy")).is_file()
        if ok:
            out.append(f)
    return out


def build(ckpt: Path | None, out: Path, buckets: list[int], jobs: int = 4, skip_weights: bool = False,
          configs: Path | None = None, status: bool = False) -> list[str]:
    """Pack what the shards present allow; write the model directory once everything is packed. Returns the files
    written (none while weights are missing)."""
    out.mkdir(parents=True, exist_ok=True)
    work = out / WORK
    work.mkdir(exist_ok=True)
    store = Store(ckpt, work)
    check_checkpoint(store, ckpt)
    specs = lp.dit_weight_specs()
    total = sum(K * N * 9 // 8 for K, N, _, _ in specs.values())
    print(f"checkpoint: {len(store.shards)} shards present ({sorted(store.shards)}), {len(store.where)} tensors; the "
          f"video stream's weights pack to {total / 2**30:.2f} GiB in {len(specs)} weights", flush=True)
    if status:
        prog = BIO.Progress(out, work)
        print(f"packed {len(prog.weights)} of {len(specs)} weights; missing small tensors: "
              f"{len(keep_small(Store(None, work, True), work))}", flush=True)
        return []

    if skip_weights:
        weights = BIO.read_json(out / "weights.json")
        BIO.check_weights(out, weights, BIO.packed_sizes(specs))
    else:
        weights = pack_weights(store, ckpt, work, out, jobs)
    missing_small = keep_small(store, work)
    done = done_shards(store, weights, work)
    if done:
        print(f"shards done (everything this export reads from them is packed or kept in {work}): {done}", flush=True)
    left = [n for n in specs if f"w:{n}" not in weights]
    if left or missing_small:
        need = sorted({f for n in left for s in specs[n][3] for f in [store.where.get(s, "?")]} - {"?"})
        print(f"not complete: {len(left)} weights to pack ({left[:6]}{' ..' if len(left) > 6 else ''}), "
              f"{len(missing_small)} small tensors missing ({missing_small[:4]}{' ..' if len(missing_small) > 4 else ''})"
              f"{'; ' + str(need) if need else ''}: bring the next shards and run again", flush=True)
        return []

    files = []
    if not skip_weights:
        part = out / "transformer.bin.part"
        if not part.is_file():                   # a finished export run again: transformer.bin is already the table's
            part = out / "transformer.bin"
        end = max(e["offset"] + e["bytes"] for e in weights.values())
        if part.stat().st_size != end:
            raise SystemExit(f"{part}: {part.stat().st_size} bytes, the table says {end}")
        if part.name != "transformer.bin":
            part.replace(out / "transformer.bin")
        BIO.write_json(out / "weights.json", weights)
        for p in (work / "src",):
            shutil.rmtree(p, ignore_errors=True)
    files += ["transformer.bin", "weights.json"]
    print(f"transformer.bin: {len(weights)} weights, {(out / 'transformer.bin').stat().st_size / 2**30:.2f} GiB",
          flush=True)

    # PARAMS, MOD and DT from the kept tensors: everything the fixed grid needs (no transformer_host.bin: nothing is
    # made again per request but the RoPE table)
    t0 = time.time()
    kept = Store(None, work, quiet=True)
    lp.fill_params(kept.get).tofile(out / "params.bin")
    lp.ltx25_mod_params(kept.get, time_vectors(work)).tofile(out / f"mod_{lp.STEPS}.bin")
    lp.dt_params().tofile(out / f"dt_{lp.STEPS}.bin")
    print(f"params.bin, mod_{lp.STEPS}.bin, dt_{lp.STEPS}.bin ({time.time() - t0:.0f} s)", flush=True)
    files += ["params.bin", f"mod_{lp.STEPS}.bin", f"dt_{lp.STEPS}.bin"]

    lic = BIO.copy_legal(configs, out, ["LICENSE"]) if configs is not None else []
    if not lic:
        print("no LICENSE (--configs): the model directory needs the LTX-2 Community License", flush=True)
    files += lic

    schedules = BIO.write_schedules(out, lp, buckets, lp.STEPS)
    files += list(schedules.values())
    layout = BIO.layout(lp, buckets)
    sig = lp.ltx25_sigmas()
    mine = {
        "family": lp.FAMILY, "kind": "video", "layout": layout, "buckets": schedules, "steps": lp.STEPS,
        "token_px": lp.PATCH_PX,                  # pixels per token side
        "weights_file": "transformer.bin", "weights": weights,
        # MOD: per step and block the runs n1, g1, n2, kv, g2, n3, g3, each on its own pages, then the final run
        # (ltx25_pipeline.ltx25_mod_params)
        "mod": {"element": lp.EL, "hidden": lp.H, "layers": lp.N_LAYERS, "runs": [r for r, _ in lp.MOD_RUNS],
                "run_kinds": dict(lp.MOD_RUNS), "run_offsets": lp.RUN_OFF, "block_bytes": lp.BLOCK_SLOT,
                "final_offset": lp.FIN_OFF, "step_bytes": lp.MOD_STEP, "dt_slot_bytes": lp.DT_SLOT,
                "chunks": list(lp.MOD_CHUNKS), "kv_chunks": list(lp.KV_CHUNKS),
                "formulas": {
                    "t": "the scheduler's timestep 1000 sigma (float32); prompt_adaln gets the same value",
                    "features": "Timesteps(256, flip_sin_to_cos) of t, float32 (exp / cos / sin correctly rounded), "
                                "then bf16",
                    "time_embed": "emb = linear_2(silu(linear_1(features))), temb = linear(silu(emb)) [9 x 4096] "
                                  "(bf16 modules: fp32 accumulation, every output rounded to bf16)",
                    "prompt_adaln": "temb_p = linear(silu(linear_2(silu(linear_1(features))))) [2 x 4096]",
                    "block": "bf16(scale_shift_table + temb) = shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, "
                             "gate_mlp, shift_tq, scale_tq, gate_tq; bf16(prompt_scale_shift_table + temb_p) = "
                             "shift_kv, scale_kv",
                    "n1": "[slack | bf16(1 + scale_msa) | shift_msa | slack]", "g1": "[gate_msa | attn1.to_out.0.bias]",
                    "n2": "[slack | bf16(1 + scale_tq) | shift_tq | slack]",
                    "kv": "[bf16(1 + scale_kv) | shift_kv]", "g2": "[gate_tq | attn2.to_out.0.bias]",
                    "n3": "[slack | bf16(1 + scale_mlp) | shift_mlp | slack]", "g3": "[gate_mlp]",
                    "final": "[slack | bf16(1 + scale) | shift | slack], (shift, scale) = bf16(scale_shift_table + "
                             "emb)"}},
        "scheduler": {"steps": lp.STEPS, "grid": list(lp.SIGMAS), "sigmas": sig.tolist(),
                      "timesteps": lp.model_time(sig).tolist(), "dt": lp.step_dt(sig).tolist(),
                      "sigmas_rule": "the distilled checkpoint's grid (DISTILLED_SIGMA_VALUES) as float32, terminal 0 "
                                     "(FlowMatchEulerDiscreteScheduler, shift 1)",
                      "dt_rule": "sigma_next - sigma (float32): x + dt v", "timestep": "1000 sigma",
                      "cfg": "none (distilled; guidance 1, no STG, no modality guidance)"},
        "video": {"frame_step": lp.FRAME_STEP, "frame_rate": lp.FPS, "frames": "8 k + 1",
                  "latent_frames": "(frames - 1) / 8 + 1", "size_step": lp.SIZE_STEP, "token_px": lp.PATCH_PX,
                  "tokens": "latent_frames (height / 32) (width / 32)", "grid_w": "width / 32",
                  "grid_h": "latent_frames (height / 32): the latent frames stacked", "order": "(f, y, x) row-major",
                  "max_video_tokens": max(buckets),
                  "rope": "ltx25_pipeline.rope_table(frames, height, width, fps): the schedules' inputs \"rope\"; fps "
                          "is frame_rate / motion_speed (frame_rate by default)"},
        # what the engine writes into a bucket's buffers (every schedule's "inputs" has the same with its sizes)
        "inputs": {
            "context": {"buffer": "C", "rows": lp.L_TXT, "dim": lp.H, "row_elems": lp.X_LD,
                        "when": "once per prompt: the CPU text path's video context C_v (the connectors' output, the "
                                "registers in the prompt's padding), bf16"},
            "latents": {"buffer": "LAT", "values": lp.LAT_CH, "row_elems": lp.LAT_LD, "ones_column": lp.LAT_ONE,
                        "when": "at a request's start: the noise (normal, float32 -> bf16) of the video's tokens in "
                                "(f, y, x) row-major order, the rows past them zero (1.0 in the ones column); after "
                                "the last step the first 128 values of the tokens' rows are the latents"},
            "rope": {"buffer": "ROPE", "row_elems": lp.H,
                     "when": "before a request's first step, whenever frames, size or fps change: rope_table(frames, "
                             "height, width, fps, rows=N), all N rows of the bucket",
                     "formula": lp.rope_input(lp.EL)["formula"]},
            "heads": {"vl": "video: n = latent_frames (height / 32) (width / 32), the self attention's valid length "
                            "(the cross attention takes none: its 1024 keys are fixed)"}},
        "ew": lp.EW_ENV, "fa": {"head_dim": lp.FA_HD}, "gemm": {},
        "text_rows": lp.L_TXT, "max_tokens": lp.L_TXT,   # the prompt's tokens at most (the shim cuts it there)
        "latent": {"channels": lp.LAT_CH, "values": lp.LAT_CH, "row": lp.LAT_LD,
                   "order": "token (f, y, x) row-major, its 128 values first in a LAT row (value c = latent channel c, "
                            "patch 1); column 128 is 1.0",
                   "normalized": "the DiT's latents are normalized: the decoder takes x * latents_std / scaling_factor "
                                 "+ latents_mean (the VAE's)",
                   "vae": "the CPU's (vae_video)"},
        "streams": "video only (M1): the audio stream and the audio-video cross attentions are not run "
                   "(the transformer's isolate_modalities)",
        "checkpoint": {"transformer": "unsloth/LTX-2.5-FP8 transformer/ (diffusers bf16 shards of Lightricks' distilled "
                                      "DiT)", "configs": "the same repo (LICENSE)"},
    }
    kept = BIO.update_bundle(out, mine, OWN)
    if kept:
        print(f"bundle.json: kept {kept}", flush=True)
    for k in ("text", "vae_video"):
        if k not in kept:
            print(f"no {k} entry yet: its exporter writes it into the same folder", flush=True)
    BIO.write_config(out, {"model_type": "ltx25", "family": lp.FAMILY, "buckets": buckets, "steps": lp.STEPS,
                           "layout": layout})
    files += ["bundle.json", "config.json"]
    print(f"-> {out} (layout {layout})")
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", default=None, help="the transformer folder (diffusers shards, any of them present)")
    ap.add_argument("--configs", default=None, help="the LTX-2.5 folder with LICENSE")
    ap.add_argument("--buckets", default=DEFAULT_BUCKETS, help="video token counts, multiples of 512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="packing processes")
    ap.add_argument("--skip-weights", action="store_true",
                    help="keep --out's transformer.bin and weights.json; rewrite the rest from the kept tensors")
    ap.add_argument("--status", action="store_true", help="what is packed and kept so far")
    a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve() if a.checkpoint else None
    if ckpt is not None and not ckpt.is_dir():
        raise SystemExit(f"{ckpt} is not a folder")
    build(ckpt, Path(a.out).resolve(), BIO.parse_buckets(a.buckets, "video tokens"), a.jobs, a.skip_weights,
          Path(a.configs).resolve() if a.configs else None, a.status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

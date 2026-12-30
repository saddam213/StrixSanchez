r"""export_acestep_gguf: ACE-Step 1.5 base from audio.cpp's GGUF file (ace-step-1.5-base-q8_0.gguf: the DiT with its
condition encoder, audio tokenizer and detokenizer, Qwen3-Embedding-0.6B, the Oobleck VAE and the 5 Hz planner LM, which
is not used). There is no model folder: the engine packs the weights from the GGUF at its first load
(diffusion\music\acestep_pack.cpp) into a cache beside the file and reads the bundle's small files from the turbo's kernel
set (ACE-Step-1.5-Turbo-NPU2: the base has the turbo's shapes). This script

  1. exports a bundle folder from the GGUF with the bundle exporters themselves (export_acestep_bundle.py,
     export_acestep_text.py --null-condition, export_oobleck.py, its --encoder, export_acestep_codes.py) reading the
     GGUF's tensors (Q8_0 and F16 ones as float32): the reference the C++ packer is compared with byte for byte, and a
     folder the engine loads as it is;
  2. with --kernels, writes that bundle's bundle.json into the kernel set folder as model_bundle_<variant>.json, with
     what the packer needs: "gguf" (the namespaces of the GGUF's tensors, the schedules' step count and shift, the size
     of every cache file) and the PARAMS table ("params", "params_bytes").

    refenv\Scripts\python.exe export_acestep_gguf.py --gguf <file> --out <bundle folder> [--kernels <kernel set folder>]
        [--steps 50] [--guidance 7] [--skip-weights]

The sampling defaults (scheduler "steps", "guidance", APG with the learned null condition, shift 3) are diffusers'
AceStepPipeline's for a base checkpoint and the model card's 50 steps.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle_io as BIO  # noqa: E402
import export_acestep_bundle as EB  # noqa: E402
import export_acestep_codes as EC  # noqa: E402
import export_acestep_text as ET  # noqa: E402
import export_oobleck as EO  # noqa: E402
import klein_pipeline as kp  # noqa: E402

CACHE_FILES = ("transformer.bin", "transformer_host.bin", "params.bin", "text_encoder.bin", "transformer_codes.bin",
               "vae_decoder.bin", "vae_encoder.bin", "silence_latent.bin", "null_condition.bin")


class Gguf:
    """audio.cpp's GGUF: metadata, the tensors under their real names (audiocpp.tensor_names / tensor_shapes, PyTorch
    order), the embedded files; F32, F16, BF16 and Q8_0 read."""
    TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 30: "BF16"}

    def __init__(self, path):
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.pos = 8
        nt, nkv = self._u64(), self._u64()
        self.kv = {}
        for _ in range(nkv):
            k = self._str()
            self.kv[k] = self._val(self._u32())
        stored = []
        for _ in range(nt):
            name = self._str()
            dims = [self._u64() for _ in range(self._u32())]
            t, off = self._u32(), self._u64()
            stored.append((name, self.TYPES.get(t, str(t)), dims, off))
        align = self.kv.get("general.alignment", 32)
        self.data = (self.pos + align - 1) // align * align
        names = self.kv.get("audiocpp.tensor_names")
        ranks, shp = self.kv.get("audiocpp.tensor_ranks"), self.kv.get("audiocpp.tensor_shapes")
        self.tensors, p = {}, 0
        for i, (name, t, dims, off) in enumerate(stored):
            shape = list(reversed(dims))
            if names is not None:
                name, r = names[i], int(ranks[i])
                shape = [int(x) for x in shp[p:p + r]]
                p += r
            self.tensors[name] = (t, shape, off)
        self.fnames = list(self.kv.get("audiocpp.embedded_files.names", []))

    def _u32(self):
        v = struct.unpack_from("<I", self.mm, self.pos)[0]
        self.pos += 4
        return v

    def _u64(self):
        v = struct.unpack_from("<Q", self.mm, self.pos)[0]
        self.pos += 8
        return v

    def _str(self):
        n = self._u64()
        s = bytes(self.mm[self.pos:self.pos + n])
        self.pos += n
        return s.decode("utf-8", "replace")

    def _val(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._u32(), self._u64()
            if et == 8:
                return [self._str() for _ in range(n)]
            dt = np.dtype({0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16, 4: np.uint32, 5: np.int32,
                           6: np.float32, 7: np.bool_, 10: np.uint64, 11: np.int64, 12: np.float64}[et])
            a = np.frombuffer(self.mm, dtype=dt, count=n, offset=self.pos).copy()
            self.pos += n * dt.itemsize
            return a
        f = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
        v = struct.unpack_from(f, self.mm, self.pos)[0]
        self.pos += struct.calcsize(f)
        return v

    def file(self, name):
        o = self.kv["audiocpp.embedded_files.offsets"]
        i = self.fnames.index(name)
        return bytes(self.kv["audiocpp.embedded_files.data"][int(o[i]):int(o[i + 1])])

    def get(self, name):
        t, shape, off = self.tensors[name]
        n = int(np.prod(shape))
        s = self.data + off
        if t == "F32":
            a = np.frombuffer(self.mm, np.float32, n, s).copy()
        elif t == "F16":
            a = np.frombuffer(self.mm, np.float16, n, s).astype(np.float32)
        elif t == "BF16":
            a = (np.frombuffer(self.mm, np.uint16, n, s).astype(np.uint32) << 16).view(np.float32)
        elif t == "Q8_0":
            blk = np.frombuffer(self.mm, np.uint8, n // 32 * 34, s).reshape(-1, 34)
            a = (blk[:, 2:].copy().view(np.int8).astype(np.float32) *
                 blk[:, :2].copy().view(np.float16).astype(np.float32)).reshape(-1)
        else:
            raise SystemExit(f"{name}: type {t} is not read")
        return a.reshape(shape)


class GgufST:
    """safetensors_np.SafeTensors' interface over one namespace of the GGUF (the bundle exporters read it so)."""

    def __init__(self, g: Gguf, ns: str):
        self.g, self._maps, self._where, self._real, self.converted = g, {"g": (g.mm, g.data)}, {}, {}, set()
        for real, (t, shape, off) in g.tensors.items():
            p, _, name = real.partition("/")
            if p != ns:
                continue
            n = int(np.prod(shape))
            if t in ("F32", "BF16"):
                meta = {"dtype": t, "shape": shape, "data_offsets": [off, off + n * (4 if t == "F32" else 2)]}
            else:                                         # F16, Q8_0: read as float32 (raw_tensor below)
                self.converted.add(name)
                meta = {"dtype": "F32", "shape": shape, "data_offsets": [0, 0]}
            self._where[name], self._real[name] = ("g", meta), real

    def names(self):
        return list(self._where)

    def get(self, name):
        if name in self.converted or self._where[name][1]["dtype"] == "F32":
            return self.g.get(self._real[name]).astype(np.float32)
        return self.g.get(self._real[name])


def export(gguf: Path, out: Path, variant: str, steps: int, guidance: float, skip_weights: bool) -> None:
    g = Gguf(gguf)
    if g.kv.get("audiocpp.model_spec.family") != "ace_step":
        raise SystemExit(f"{gguf} is not an audio.cpp ACE-Step file")
    stage = out / "_stage"
    for d in ("ckpt", "te", "vae"):
        (stage / d).mkdir(parents=True, exist_ok=True)
    (stage / "ckpt" / "config.json").write_bytes(g.file(f"acestep-v15-{variant}/config.json"))
    (stage / "te" / "config.json").write_bytes(g.file("Qwen3-Embedding-0.6B/config.json"))
    (stage / "te" / "tokenizer.json").write_bytes(g.file("Qwen3-Embedding-0.6B/tokenizer.json"))
    (stage / "vae" / "config.json").write_bytes(g.file("vae/config.json"))
    (stage / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
    np.save(stage / "silence.npy", np.asarray(g.get(f"dit_{variant}_silence_latent/silence_latent"), np.float32))
    sts = {"ckpt": GgufST(g, f"dit_{variant}_weights"), "te": GgufST(g, "text_encoder_weights"),
           "vae": GgufST(g, "vae_weights")}

    def open_st(path):
        p = Path(path)
        return sts[p.name if p.is_dir() else p.parent.name]
    for m in (EB, ET, EO, EC):
        m.SafeTensors = open_st
    EB.open_checkpoint = lambda ckpt: sts["ckpt"]
    raw_tensor = BIO.raw_tensor

    def raw_tensor_f32(st, name):
        if isinstance(st, GgufST) and name in st.converted:
            a = np.ascontiguousarray(st.get(name), "<f4")
            return a.view(np.uint8).reshape(-1), {"dtype": "F32", "shape": list(a.shape)}
        return raw_tensor(st, name)
    BIO.raw_tensor = raw_tensor_f32

    def write_weights(pp, path, ckpt, jobs):
        # transformer.bin in this process (the exporter's pool would open the checkpoint itself)
        table, total = BIO.weight_table(EB.weight_sizes(pp))
        weights = {}
        with BIO.WeightsFile(path, size=total) as wf:
            for name, (K, N, build) in pp.dit_weight_specs().items():
                packed = kp.pack_b_cols(build(sts["ckpt"].get))
                weights[f"w:{name}"] = {"offset": wf.add(packed), "bytes": int(packed.size)}
                if weights[f"w:{name}"] != table[f"w:{name}"]:
                    raise SystemExit(f"{name}: not the table's packing")
        return weights
    EB.write_weights = write_weights

    pp = EB.checkpoint_planner(stage / "ckpt")
    # the schedules at the kernel set's step count; the default step count is the scheduler's "steps"
    EB.build(stage / "ckpt", stage / "te", out, list(pp.DEFAULT_BUCKETS), 1, None, skip_weights, pp,
             {"guidance_type": "apg", "guidance": guidance, "steps": steps})
    ET.build(stage / "te", stage / "te" / "config.json", stage / "te" / "tokenizer.json", stage / "ckpt",
             stage / "silence.npy", out, null_condition=True)
    EO.build(stage / "vae", out)
    EO.build_encoder(stage / "vae", out)
    EC.build(stage / "ckpt", out)


def model_bundle(out: Path, kernels: Path, variant: str) -> Path:
    """The kernel set's model_bundle_<variant>.json from the exported bundle."""
    b = json.loads((out / "bundle.json").read_text(encoding="utf-8"))
    pp = EB.ap
    table, total = pp.param_table()
    steps = json.loads((out / "config.json").read_text())["steps"]
    files = {n: (out / n).stat().st_size for n in CACHE_FILES}
    files |= {f"mod_{steps}.bin": (out / f"mod_{steps}.bin").stat().st_size,
              f"dt_{steps}.bin": (out / f"dt_{steps}.bin").stat().st_size}
    # the base model's own tasks beside text2music, repaint and cover (the engine's AudioTask Extract, Lego, Complete)
    if variant == "base":
        b["audio_tasks"] = ["extract", "lego", "complete"]
    b["params"] = {name: list(v) for name, v in table.items()}
    b["params_bytes"] = total
    b["gguf"] = {"family": "ace_step", "variant": variant, "dit": f"dit_{variant}_weights/",
                 "text": "text_encoder_weights/", "vae": "vae_weights/",
                 "silence": f"dit_{variant}_silence_latent/silence_latent",
                 "tokenizer": "Qwen3-Embedding-0.6B/tokenizer.json", "schedule_steps": steps,
                 "schedule_shift": pp.SHIFT, "files": files}
    if b.get("layout") != json.loads((kernels / "flex_kernels.json").read_text())["layout"]:
        raise SystemExit(f"{kernels}: not the layout of the bundle")
    dst = kernels / f"model_bundle_{variant}.json"
    dst.write_text(json.dumps(b, indent=1), encoding="utf-8")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True, help="the bundle folder to export (the C++ packer's reference)")
    ap.add_argument("--kernels", help="the ACE-Step-1.5-Turbo-NPU2 kernel set folder: write model_bundle_<variant>.json")
    ap.add_argument("--variant", default="base")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--skip-weights", action="store_true", help="keep --out's transformer.bin")
    ap.add_argument("--bundle-only", action="store_true", help="only write the model bundle from --out")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if not a.bundle_only:
        export(Path(a.gguf).resolve(), out, a.variant, a.steps, a.guidance, a.skip_weights)
    if a.kernels:
        print(f"wrote {model_bundle(out, Path(a.kernels).resolve(), a.variant)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

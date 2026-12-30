r"""export_mosssfx_bundle: MOSS-SoundEffect v2's bundle description (mosssfx_pipeline.py), for the model read from
audio.cpp's GGUF file (moss-soundeffect-v2-q8_0.gguf). There is no model folder: the engine packs the weights from the
GGUF at its first load (diffusion\music\mosssfx_pack.cpp) into a cache beside the file and reads the bundle's small files
from the library's kernel set. This script writes into the kernel set folder (pack-kernels.ps1 ships every file of it):

    model_bundle.json   family, kind "audio", the layout hash (the kernel set's), the bucket's schedule, the weights'
                        table in transformer.bin (fixed by the shapes), the host tensors' table in transformer_host.bin
                        (fp32), the PARAMS table, the MOD layout, the scheduler, the audio settings, the text path's
                        table in text_encoder.bin (Qwen3-1.7B and the model's text_embedding, bf16; the GEMM panels of
                        export_acestep_text.py), the DAC's entry (read from the GGUF itself) and "gguf" (the cache
                        files and their sizes)

With --pack <folder> --gguf <file> it also packs the GGUF the way the engine does, in Python (the reference the C++
packer is compared with byte for byte): transformer.bin, transformer_host.bin, params.bin, text_encoder.bin, rope.bin,
mod_8.bin, dt_8.bin.

    refenv\Scripts\python.exe export_mosssfx_bundle.py --kernels <kernel set folder> [--pack <folder> --gguf <file>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPEN = HERE.parent.parent / "open_kernels"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(OPEN))
import bundle_io as BIO  # noqa: E402
import export_acestep_gguf as EG  # noqa: E402  (the audio.cpp GGUF reader)
import export_moss_text as XM  # noqa: E402  (pack: the CPU GEMM's panel layout)
import mosssfx_pipeline as mp  # noqa: E402

BUNDLE_NAME = "model_bundle.json"
TEXT_ALIGN = 4096
QWEN = {"layers": 28, "dim": 2048, "ffn": 6144, "vocab": 151936, "heads": 16, "kv_heads": 8, "head_dim": 128,
        "theta": 1000000.0, "eps": 1e-6}


def host_table() -> tuple[dict, int]:
    table, off = {}, 0
    for name, shape in mp.host_weight_names():
        off += -off % BIO.ALIGN
        table[name] = {"offset": off, "shape": shape, "dtype": "f32"}
        off += int(np.prod(shape)) * 4
    return table, off


def text_specs() -> list[tuple[str, list[int], str]]:
    """text_encoder.bin's tensors in order: Qwen3-1.7B (export_acestep_text.layer_specs' layout) and text_embedding."""
    q = QWEN
    s = [("text_encoder.embed_tokens.weight", [q["vocab"], q["dim"]], "rows")]
    for i in range(q["layers"]):
        p = f"text_encoder.layers.{i}."
        qd, kvd = q["heads"] * q["head_dim"], q["kv_heads"] * q["head_dim"]
        s += [(p + "input_layernorm.weight", [q["dim"]], "plain"),
              (p + "self_attn.q_proj.weight", [qd, q["dim"]], "panel64"),
              (p + "self_attn.k_proj.weight", [kvd, q["dim"]], "panel64"),
              (p + "self_attn.v_proj.weight", [kvd, q["dim"]], "panel64"),
              (p + "self_attn.q_norm.weight", [q["head_dim"]], "plain"),
              (p + "self_attn.k_norm.weight", [q["head_dim"]], "plain"),
              (p + "self_attn.o_proj.weight", [q["dim"], qd], "panel64"),
              (p + "post_attention_layernorm.weight", [q["dim"]], "plain"),
              (p + "mlp.gate_proj.weight", [q["ffn"], q["dim"]], "panel64"),
              (p + "mlp.up_proj.weight", [q["ffn"], q["dim"]], "panel64"),
              (p + "mlp.down_proj.weight", [q["dim"], q["ffn"]], "panel64")]
    s.append(("text_encoder.norm.weight", [q["dim"]], "plain"))
    s += [("text_embedding.0.weight", [mp.H, q["dim"]], "panel64"), ("text_embedding.0.bias", [mp.H], "plain"),
          ("text_embedding.2.weight", [mp.H, mp.H], "panel64"), ("text_embedding.2.bias", [mp.H], "plain")]
    return s


def text_table() -> tuple[dict, int]:
    index, off = {}, 0
    for name, shape, layout in text_specs():
        off += -off % TEXT_ALIGN
        index[name] = {"offset": off, "shape": shape, "layout": layout}
        off += int(np.prod(shape)) * 2
    return index, off


def gguf_name(name: str) -> str:
    """The GGUF's tensor of a text table name."""
    if name.startswith("text_encoder."):
        return "text_encoder/model." + name[len("text_encoder."):]
    return "dit/" + name


def bundle(layout: str) -> dict:
    weights, total = BIO.weight_table(BIO.packed_sizes(mp.dit_weight_specs()))
    host, host_bytes = host_table()
    ptable, pbytes = mp.param_table()
    text, text_bytes = text_table()
    steps = mp.STEPS
    files = {"transformer.bin": total, "transformer_host.bin": host_bytes, "params.bin": pbytes,
             "text_encoder.bin": text_bytes, "rope.bin": mp.DEFAULT_BUCKETS[0] * mp.H * 2,
             f"mod_{steps}.bin": steps * mp.MOD_STEP, f"dt_{steps}.bin": steps * mp.DT_SLOT}
    return {
        "family": mp.FAMILY, "kind": "audio", "layout": layout,
        "buckets": {str(N): f"schedule_{mp.bucket_key(N)}.json" for N in mp.DEFAULT_BUCKETS},
        "weights_file": "transformer.bin", "weights": weights, "weights_bytes": total,
        "host_file": "transformer_host.bin", "host": host, "host_bytes": host_bytes,
        "params_file": "params.bin", "params_bytes": pbytes, "params": {n: list(v) for n, v in ptable.items()},
        "mod": {"element": mp.EL, "step_bytes": mp.MOD_STEP, "block_bytes": mp.BLOCK_SLOT, "layers": mp.N_LAYERS,
                "runs": dict(mp.RUN_OFF), "fin": mp.FIN_OFF, "dt_slot_bytes": mp.DT_SLOT},
        "scheduler": {"steps": mp.DEFAULT_STEPS, "shift": mp.SHIFT, "guidance": mp.GUIDANCE, "train_steps": mp.TRAIN_STEPS,
                      "sigmas": "s r / (1 + (s - 1) r), r = 1 - i / steps, the last 0", "cfg": "v_neg + g (v_pos - v_neg)"},
        "audio": {"sample_rate": mp.SAMPLE_RATE, "channels": 1, "hop": mp.HOP, "frames": mp.FRAMES,
                  "latent_channels": mp.LAT_CH, "max_seconds": mp.MAX_SECONDS, "latents_per_second": mp.SAMPLE_RATE / mp.HOP},
        "text": {"file": "text_encoder.bin", "dtype": "bf16", "align": TEXT_ALIGN, "tensors": text, "qwen": QWEN,
                 "rows": mp.L_TXT, "dim": mp.H, "pad_id": 151643, "duration_suffix": " duration: {seconds:.1f}s"},
        "vae_audio": {"gguf": True, "kind": "dac", "prefix": "vae/"},
        "tokenizer": "tokenizer.json", "max_tokens": mp.L_TXT, "text_rows": mp.L_TXT,
        "gguf": {"family": "moss_soundeffect", "dit": "dit/", "files": files, "schedule_steps": steps,
                 "tokenizer": "tokenizer.json"},
        "pack": {"format": "strixflow-mosssfx-pack-v1"},
    }


def pack(g: EG.Gguf, out: Path) -> None:
    """The cache's files as the engine's packer writes them."""
    out.mkdir(parents=True, exist_ok=True)

    def get(name):
        if name.endswith("self_attn.o_bias_folded"):
            return mp.folded_o_bias(get, name[:-len("self_attn.o_bias_folded")], "self_attn")
        return np.asarray(g.get("dit/" + name), np.float32)
    PACK = mp.kp._pack()
    weights, total = BIO.weight_table(BIO.packed_sizes(mp.dit_weight_specs()))
    with open(out / "transformer.bin", "wb") as f:
        f.truncate(total)
        for name, (K, N, build) in mp.dit_weight_specs().items():
            w = build(get).astype(np.float32)
            assert w.shape == (K, N), (name, w.shape)
            f.seek(weights[f"w:{name}"]["offset"])
            f.write(PACK.pack_b(w).tobytes())
    host, host_bytes = host_table()
    with open(out / "transformer_host.bin", "wb") as f:
        f.truncate(host_bytes)
        for name, e in host.items():
            f.seek(e["offset"])
            f.write(np.asarray(get(name), np.float32).reshape(-1).tobytes())
    mp.fill_params(get).tofile(out / "params.bin")
    text, text_bytes = text_table()
    with open(out / "text_encoder.bin", "wb") as f:
        f.truncate(text_bytes)
        for name, e in text.items():
            w = g.get(gguf_name(name))
            t = g.tensors[gguf_name(name)][0]
            bits = (np.frombuffer(g.mm, np.uint16, w.size, g.data + g.tensors[gguf_name(name)][2]).reshape(w.shape)
                    if t == "BF16" else XM.bf16_bits(np.asarray(w, np.float32)))
            if e["layout"] == "panel64":
                bits = XM.pack(bits)
            f.seek(e["offset"])
            f.write(np.ascontiguousarray(bits).tobytes())
    mp.rope_table().tofile(out / "rope.bin")
    sig = mp.sfx_sigmas(mp.STEPS)
    mp.sfx_mod_params(get, sig).tofile(out / f"mod_{mp.STEPS}.bin")
    mp.dt_params(sig).tofile(out / f"dt_{mp.STEPS}.bin")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kernels", required=True, help="the family's kernel set folder (flex_kernels.json)")
    ap.add_argument("--pack", help="also pack --gguf into this folder (the reference for the C++ packer)")
    ap.add_argument("--gguf")
    a = ap.parse_args()
    kdir = Path(a.kernels)
    flex = json.loads((kdir / "flex_kernels.json").read_text())
    if flex.get("family") != mp.FAMILY:
        raise SystemExit(f"{kdir} is {flex.get('family')}'s kernel set")
    b = bundle(flex["layout"])
    (kdir / BUNDLE_NAME).write_text(json.dumps(b, indent=1), encoding="utf-8")
    print(f"wrote {kdir / BUNDLE_NAME}")
    if a.pack:
        pack(EG.Gguf(a.gguf), Path(a.pack))
        print(f"packed {a.pack}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

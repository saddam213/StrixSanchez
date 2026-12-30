r"""pack_map: how a family's transformer files are made from its checkpoint, read off the planner, so the engine packs a
user's safetensors or GGUF file of the transformer itself (diffusion\engine\transformer_pack.cpp).

    python utilities\dit-chain\pack_map.py --family <family> --shapes <checkpoint folder, file, or folder of header
        JSONs> --out <pack_map.json> [--verify all|sample|none]

The files of a bundle that depend on the transformer's weights are transformer.bin (the GEMM weights, packed for
dit_gemm), transformer_host.bin (the tensors the host computes the modulation from) and the transformer's runs of
params.bin (its q / k norm weights beside constant RoPE tables and the text encoder's norms). This script does not
restate the planner's recipes: as lora_map.py does, it runs them on probe tensors and reads back where each value
landed.

- A packed weight (dit_weight_specs: K x N float32, then pack_b): each source tensor is probed alone (the others zero),
  so a value that is coef * one element of it is found with its coefficient, and a value made of two tensors (Z-Image's
  x_pad_token - bias) is two placements that add. A tensor's placement is separable (its outputs to packed columns,
  its inputs to packed rows, as a Linear's transpose) or, when it is not, flat (its flat index to the packed flat
  index), both as runs; an output at several columns (FLUX.2's modulation vectors that two runs read) is one placement
  per copy. The packed weight is zero, then every placement adds coef * the tensor's values in order.
- params.bin: the planner's fill_params with the text encoder's tensors zero and the transformer's probed bit by bit
  (each value 1 or 2), which tells the element of the transformer each dependent bf16 slot holds; the engine copies
  the base bundle's params.bin and writes those slots (bf16, rounded to nearest even). A slot that is bf16(w + c)
  (Qwen Image 2.1's and Krea 2's norms are 1 + w) is found the same way ("add"); what is not a copy of one element is a
  family's own entry ("params_f32": Krea 2's projector, a float32 of a bf16 value in two words, "f32").
- transformer_host.bin: the planner's list of host tensors and their dtype; the engine writes them at the base
  bundle's offsets.
- aliases: the names other layouts give the same tensors (ComfyUI's, BFL's, the GGUF converters'): renames, and
  fused tensors whose row slices are the canonical tensors (in any order), each written per family in FAMILIES and
  checked against the published files, which this script does not read.

Every recipe is checked before the map is written: the planner's builders and fill_params run on random tensors and
the map's reconstruction must equal them bit for bit (--verify sample: the first, second and last block of each kind
and every other weight; all: every weight).

pack_map.json, in diffusion\kernels\open_kernels\pack_maps\<family>.json (pack-kernels.ps1 ships it with the kernel
set as pack_map.json):
    {"format": "pack-map-1", "family", "tensors": {name: shape}, "weights": [{"name", "n"?, "K", "N",
      "place": [{"tensor", "coef", "rows": runs, "cols": runs} | {"tensor", "coef", "flat": runs}]}],
     "host": [{"name", "tensor", "dtype"}], "params": [{"tensor", "runs", "add"?, "f32"?: [[src, dst, add]]}],
     "aliases": [{"name", "renames": [[from, to]], "fused": [{"into", "parts", "rows"?}]}],
     "detect": [tensor names that tell the family],
     "sections"?: [{"entry", "entries", "feature", "weights", "host", "params", "params_file"}]}
runs: [[src0, dst0, count, step], ...] (src0 + j -> dst0 + j * step). "{n}" in a name stands for every n of "n".
A host entry may be "variant": true (a tensor only some of the family's bases read: FLUX.3 Turbo's target timestep
embedder); the base's table says whether it is packed. A section packs the files of a bundle entry of its own from the
same checkpoint (FLUX.3's edit: transformer_edit.bin, transformer_edit_host.bin, params_edit.bin), traced the same way;
it is a feature, off for a file without its tensors. "text"?: {"entry", "file", "tensors": [{"name", "tensor"}]}: the
checkpoint's tensors the CPU text path reads (Anima's LLM adapter), packed into transformer_text.bin in the base's
encoding of each (transformer_pack.cpp reads it off the base's text index). "groups"?: [{"name", "parts"}]: a bundle
weight that is packed weights back to back (MiniMax-H3's w:pdd). "mod"?: {"kind", "tensors", "free"}: a file the engine
computes from these tensors (kind "h3": MiniMax-H3's mod_6.bin), "free" ones of any shape.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "open_kernels"))
import lora_map as LM  # noqa: E402

FORMAT = "pack-map-1"
SHIFT = float(1 << 23)


# ---------------------------------------------------------------------------- families

def _qwen3_te_shape(hid: int, hd: int = 128):
    """A Qwen3 text encoder's norm shapes by name (fill_params reads only its norms)."""
    def shape(name: str) -> list[int]:
        if name.endswith(("q_norm.weight", "k_norm.weight")):
            return [hd]
        if name.endswith(("layernorm.weight", "norm.weight")):
            return [hid]
        raise KeyError(f"text encoder tensor {name}: no shape known")
    return shape


def _zimage():
    import zimage_pipeline as zp
    comfy = {
        "name": "ComfyUI",
        "renames": [["all_x_embedder.2-1.", "x_embedder."], ["all_final_layer.2-1.", "final_layer."],
                    [".attention.to_out.0.", ".attention.out."], [".attention.norm_q.", ".attention.q_norm."],
                    [".attention.norm_k.", ".attention.k_norm."]],
        "fused": [{"into": ".attention.qkv.weight",
                   "parts": [".attention.to_q.weight", ".attention.to_k.weight", ".attention.to_v.weight"]}],
    }
    return {
        "planner": zp, "specs": zp.dit_weight_specs(),
        "host": [(n, "f32") for n in zp.host_weight_names()],
        "fill_params": zp.fill_params, "te_shape": _qwen3_te_shape(zp.TE_HID),
        "aliases": [comfy],
        "detect": ["cap_embedder.1.weight", "layers.0.attention.to_q.weight", "noise_refiner.0.adaLN_modulation.0.weight",
                   "context_refiner.0.attention.to_q.weight", "x_pad_token", "cap_pad_token"],
    }


def _klein():
    import klein_pipeline as kp
    kp.set_shape(kp.SHAPES["FLUX.2-klein-4B-NPU2"])
    dbl = {"attn.to_out.0.weight": "img_attn.proj.weight", "attn.to_add_out.weight": "txt_attn.proj.weight",
           "ff.linear_in.weight": "img_mlp.0.weight", "ff.linear_out.weight": "img_mlp.2.weight",
           "ff_context.linear_in.weight": "txt_mlp.0.weight", "ff_context.linear_out.weight": "txt_mlp.2.weight",
           "attn.norm_q.weight": "img_attn.norm.query_norm.scale", "attn.norm_k.weight": "img_attn.norm.key_norm.scale",
           "attn.norm_added_q.weight": "txt_attn.norm.query_norm.scale",
           "attn.norm_added_k.weight": "txt_attn.norm.key_norm.scale"}
    renames = [["time_guidance_embed.timestep_embedder.linear_1.", "time_in.in_layer."],
               ["time_guidance_embed.timestep_embedder.linear_2.", "time_in.out_layer."],
               ["context_embedder.", "txt_in."], ["x_embedder.", "img_in."], ["proj_out.", "final_layer.linear."],
               ["double_stream_modulation_img.linear.", "double_stream_modulation_img.lin."],
               ["double_stream_modulation_txt.linear.", "double_stream_modulation_txt.lin."],
               ["single_stream_modulation.linear.", "single_stream_modulation.lin."],
               ["single_transformer_blocks.{n}.attn.to_qkv_mlp_proj.", "single_blocks.{n}.linear1."],
               ["single_transformer_blocks.{n}.attn.to_out.", "single_blocks.{n}.linear2."],
               ["single_transformer_blocks.{n}.attn.norm_q.weight", "single_blocks.{n}.norm.query_norm.scale"],
               ["single_transformer_blocks.{n}.attn.norm_k.weight", "single_blocks.{n}.norm.key_norm.scale"]]
    renames += [[f"transformer_blocks.{{n}}.{a}", f"double_blocks.{{n}}.{b}"] for a, b in dbl.items()]
    H = kp.H
    bfl = {
        "name": "BFL",
        "renames": renames,
        "fused": [{"into": "double_blocks.{n}.img_attn.qkv.weight",
                   "parts": ["transformer_blocks.{n}.attn.to_q.weight", "transformer_blocks.{n}.attn.to_k.weight",
                             "transformer_blocks.{n}.attn.to_v.weight"]},
                  {"into": "double_blocks.{n}.txt_attn.qkv.weight",
                   "parts": ["transformer_blocks.{n}.attn.add_q_proj.weight",
                             "transformer_blocks.{n}.attn.add_k_proj.weight",
                             "transformer_blocks.{n}.attn.add_v_proj.weight"]},
                  # BFL's final modulation is (shift, scale) where diffusers' norm_out is (scale, shift)
                  {"into": "final_layer.adaLN_modulation.1.weight", "parts": ["norm_out.linear.weight"],
                   "rows": [[H, 0, H], [0, H, H]]}],
    }
    return {
        "planner": kp, "specs": kp.dit_weight_specs(), "host": [],
        "fill_params": kp.fill_params, "te_shape": _qwen3_te_shape(kp.TE_HID),
        "aliases": [bfl],
        "detect": ["double_stream_modulation_img.linear.weight", "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
                   "transformer_blocks.0.attn.add_q_proj.weight"],
    }


def _qwen21():
    import qwen21_pipeline as qp
    # ComfyUI's (and the GGUF converters') feed-forward input is one [gate_layer; proj] tensor
    comfy = {"name": "ComfyUI", "renames": [],
             "fused": [{"into": ".img_mlp.gate_up.weight", "parts": [".img_mlp.gate_layer.weight", ".img_mlp.proj.weight"]}]}
    return {
        "planner": qp, "specs": qp.dit_weight_specs(),
        "host": [(n, "bf16") for n in qp.host_weight_names()],
        "fill_params": qp.fill_params, "te_shape": _qwen3_te_shape(qp.TE_HID),
        "aliases": [comfy],
        "detect": ["txt_in.in_layer.weight", "txt_in.text_norm.weight", "modulation.1.weight",
                   "transformer_blocks.0.img_mlp.out.weight"],
    }


def _krea2():
    import krea2_pipeline as k2
    # ComfyUI's names (blocks, txtfusion, wq, qknorm, prenorm, mod.lin, tmlp, tproj, txtmlp, first, last), applied in
    # order to the planner's
    comfy = {
        "name": "ComfyUI",
        "renames": [["final_layer.scale_shift_table", "last.modulation.lin"], ["final_layer.norm.weight", "last.norm.scale"],
                    ["final_layer.", "last."], ["img_in.", "first."], ["time_embed.linear_1.", "tmlp.0."],
                    ["time_embed.linear_2.", "tmlp.2."], ["time_mod_proj.", "tproj.1."], ["txt_in.norm.weight", "txtmlp.0.scale"],
                    ["txt_in.linear_1.", "txtmlp.1."], ["txt_in.linear_2.", "txtmlp.3."], ["text_fusion.", "txtfusion."],
                    ["transformer_blocks.", "blocks."], [".attn.to_q.", ".attn.wq."], [".attn.to_k.", ".attn.wk."],
                    [".attn.to_v.", ".attn.wv."], [".attn.to_gate.", ".attn.gate."], [".attn.to_out.0.", ".attn.wo."],
                    [".attn.norm_q.weight", ".attn.qknorm.qnorm.scale"], [".attn.norm_k.weight", ".attn.qknorm.knorm.scale"],
                    [".ff.", ".mlp."], [".norm1.weight", ".prenorm.scale"], [".norm2.weight", ".postnorm.scale"],
                    [".scale_shift_table", ".mod.lin"]],
        "fused": [],
    }
    # the projector's 12 weights go into params.bin as float32 (bf16 values, tap 0's less 1: krea2_pipeline.fill_params)
    table, _ = k2.param_table()
    proj = "text_fusion.projector.weight"
    f32 = [{"tensor": proj, "runs": [], "f32": [[i, table[f"proj{i}"][0] // 2 + k2.EL, -1.0 if i == 0 else 0.0]
                                                 for i in range(k2.N_TAPS)]}]
    return {
        "planner": k2, "specs": k2.dit_weight_specs(),
        "host": [(n, k2.host_dtype(n)) for n in k2.host_weight_names()],
        "fill_params": k2.fill_params, "te_shape": _qwen3_te_shape(k2.TE_HID),
        "params_skip": {proj}, "params_f32": f32,
        "aliases": [comfy],
        "detect": ["text_fusion.projector.weight", "time_mod_proj.weight", "txt_in.norm.weight",
                   "transformer_blocks.0.attn.to_gate.weight"],
    }


def _flux3():
    import flux3_pipeline as fp
    H = fp.H
    # BFL's names (the GGUF converters' and ComfyUI's), applied in order to the planner's; checked against unsloth's
    # BF16 GGUF value for value
    bfl = {
        "name": "BFL",
        "renames": [["target_timestep_embedder.linear_1.", "ref_time_in.in_layer."],
                    ["target_timestep_embedder.linear_2.", "ref_time_in.out_layer."],
                    ["timestep_embedder.linear_1.", "time_in.in_layer."], ["timestep_embedder.linear_2.", "time_in.out_layer."],
                    ["context_embedder.", "txt_in."], ["x_embedders.", "emb_in."], ["mode_blocks.", "content_mode_blocks."],
                    ["single_transformer_blocks.", "single_blocks."], [".attn.to_q.", ".q_proj."], [".attn.to_k.", ".k_proj."],
                    [".attn.to_v.", ".v_proj."], [".attn.to_out.0.", ".attn_out."], [".ff.linear_in.", ".mlp_in."],
                    [".ff.linear_out.", ".mlp_out."], [".attn.norm_q.weight", ".norm.query_norm.scale"],
                    [".attn.norm_k.weight", ".norm.key_norm.scale"], [".linear.weight", ".lin.weight"],
                    ["proj_out.", "final_layer.image.linear."]],
        # BFL's final modulation is (shift, scale) where diffusers' norm_out is (scale, shift)
        "fused": [{"into": "final_layer.image.adaLN_modulation.1.weight", "parts": ["norm_out.linear.weight"],
                   "rows": [[H, 0, H], [0, H, H]]}],
    }
    target = {f"target_timestep_embedder.linear_{i}.weight" for i in (1, 2)}
    return {
        "planner": fp, "specs": fp.dit_weight_specs(),
        # the Turbo (a flow map) has the target timestep embedder, the base not: the base folder's table says which
        "host": [(n, "bf16") for n in fp.host_weight_names(True)], "host_variant": target,
        "fill_params": lambda g, te: fp.fill_params(g, fp.te_getter(te)), "te_shape": _qwen3_te_shape(fp.TE_HID),
        # an edit's own weights (bundle.json "edit", the base's "edit_refs"): the image_cond blocks, their modulation
        # heads and q / k norms, from the same checkpoint; a file without them runs with edits off
        "sections": [{"entry": "edit", "entries": ["edit", "edit_refs"], "feature": "edit",
                      "specs": fp.ref_weight_specs(), "host": [(n, "bf16") for n in fp.ref_host_weight_names()],
                      "fill_params": lambda g, te: fp.fill_ref_params(g), "params_file": "params_edit.bin"}],
        "aliases": [bfl],
        "detect": ["early_stream_modulations.image.linear.weight", "x_embedders.image.weight",
                   "txt_mode_blocks.0.attn.to_q.weight", "single_stream_modulations.txt.linear.weight"],
    }


def _anima():
    import anima_pipeline as ap
    import export_anima_text as at
    # the LLM adapter lives in the transformer file and runs in the CPU text path: its tensors go into
    # transformer_text.bin as text_encoder.bin holds them (export_anima_text.write_text), "llm_adapter." in both
    text = [("llm_adapter." + n, "llm_adapter." + n) for n, _, _ in at.adapter_specs(at.ADAPTER)]
    return {
        "planner": ap, "specs": ap.dit_weight_specs(),
        "host": [(n, "f32") for n in ap.host_weight_names()],
        "fill_params": lambda g, te: ap.fill_params(g), "te_shape": _qwen3_te_shape(1024),
        "text": text,
        "aliases": [],
        "detect": ["t_embedding_norm.weight", "llm_adapter.embed.weight", "blocks.0.adaln_modulation_cross_attn.1.weight",
                   "x_embedder.proj.1.weight"],
    }


def _moss():
    import moss_pipeline as mp
    import export_moss_text as mt
    # the text embedder lives in the transformer file and runs in the CPU text path (export_moss_text.py): its tensors
    # go into transformer_text.bin as text_encoder.bin holds them, "text_embedder." in both. The Turbo base is the
    # SFT checkpoint with the 4-step LoRA merged in float32 (export_moss_bundle.py): a Turbo file is that merge
    emb = {"blocks": 2, "source_dim": 4096, "dim": mp.H, "heads": 24, "head_dim": mp.H // 24, "ffn": mp.MLP}
    text = [("text_embedder." + n, "text_embedder." + n) for n, _, _ in mt.embedder_specs(emb)]
    return {
        "planner": mp, "specs": mp.dit_weight_specs(),
        "host": [(n, "bf16") for n in mp.host_weight_names()],
        "fill_params": lambda g, te: mp.fill_params(g), "te_shape": _qwen3_te_shape(4096),
        "text": text,
        # the GGUF converters' (stable-diffusion.cpp's) fused attention input [q; k; v], checked against the published
        # merged 4-step GGUF row by row
        "aliases": [{"name": "GGUF", "renames": [],
                     "fused": [{"into": ".proj.qkv.weight", "parts": [".proj.q.weight", ".proj.k.weight", ".proj.v.weight"]}]}],
        "detect": ["shared_block_modulation.weight", "video_head_modulation.weight", "text_embedder.proj.weight",
                   "layers.0.proj.q.weight"],
    }


def _ideogram():
    import ideogram_pipeline as ip
    import export_ideogram_text as it
    # llm_cond_norm, llm_cond_proj and the indicators run in the CPU text path (export_ideogram_text.head_specs): into
    # transformer_text.bin as text_encoder.bin holds them, the same names in both. The edit (bundle.json "edit") has no
    # weights of its own: its host tensors (the reference projection and the indicators, transformer_edit_host.bin) and
    # params_edit.bin, params.bin's first runs (export_ideogram_bundle.build_edit)
    text = [(n, n) for n, _, _ in it.head_specs(ip.H, 13 * 4096)]
    _, total = ip.ref_param_table()
    return {
        "planner": ip, "specs": ip.dit_weight_specs(),
        "host": [(n, "bf16") for n in ip.host_weight_names()],
        "fill_params": lambda g, te: ip.fill_params(g), "te_shape": _qwen3_te_shape(4096),
        "text": text,
        "sections": [{"entry": "edit", "feature": "edit", "specs": {},
                      "host": [(n, "bf16") for n in ip.REF_HOST],
                      "fill_params": lambda g, te: np.asarray(ip.fill_params(g))[:total // 2],
                      "params_file": "params_edit.bin"}],
        "aliases": [],
        "detect": ["llm_cond_proj.weight", "llm_cond_norm.weight", "embed_image_indicator.weight", "adaln_proj.weight"],
    }


def _h3():
    import h3_pipeline as hp
    import export_h3_text as ht
    # context_embedder and token_refiner run in the CPU text path (export_h3_text.dit_specs): into transformer_text.bin
    r = {"dim": hp.H, "head_dim": hp.HD, "ffn": hp.MLP, "heads": hp.HEADS, "blocks": 2, "text_dim": hp.TEXT_DIM}
    text = [(n, n) for n, _, _ in ht.dit_specs(r)]
    # mod_6.bin, from the time embedder, the AdaLN projections and the norms (h3_pipeline.h3_mod_params, the bundle's
    # "mod" layout): the engine's "h3" hook. The time embedder and the projections' inputs differ between the pruned
    # form the bundle was made from (a one-hot code of the grid's timesteps: input 8) and the official checkpoint
    # (input 2688): "free" shapes, any input width
    free = [f"time_embedder.linear_{i}.{p}" for i in (1, 2) for p in ("weight", "bias")]
    free += [f"transformer_blocks.{j}.adaln_proj.linear.{p}" for j in range(hp.N_LAYERS) for p in ("weight", "bias")]
    free += ["norm_out.linear.weight", "norm_out.linear.bias"]
    norms = [f"transformer_blocks.{j}.norm{n}.weight" for j in range(hp.N_LAYERS) for n in (1, 2)] + ["norm_out.norm.weight"]
    return {
        "planner": hp, "specs": hp.dit_weight_specs(), "host": [],
        "fill_params": lambda g, te: hp.fill_params(g), "te_shape": _qwen3_te_shape(2560),
        "text": text,
        # the bundle's w:pdd is the six heads back to back (export_h3_bundle.engine_weights)
        "groups": [{"name": "pdd", "parts": [f"pdd{s}" for s in range(hp.STEPS)]}],
        "mod": {"kind": "h3", "tensors": free + norms, "free": free},
        "aliases": [],
        "detect": ["token_refiner.final_norm.weight", "pdd_proj_out.0.weight", "context_embedder.weight",
                   "transformer_blocks.0.adaln_proj.linear.weight"],
    }


FAMILIES = {
    "Z-Image-Turbo-NPU2": _zimage,
    "FLUX.2-klein-4B-NPU2": _klein,
    "Qwen-Image-2.1-Turbo-NPU2": _qwen21,
    "Krea-2-Turbo-NPU2": _krea2,
    "FLUX.3-image-klein-NPU2": _flux3,
    "Anima-Turbo-NPU2": _anima,
    "MOSS-Image-Turbo-NPU2": _moss,
    "Ideogram-4.6-TurboTime-NPU2": _ideogram,
    "MiniMax-H3-Image-NPU2": _h3,
}


# ---------------------------------------------------------------------------- tracing a packed weight

class Single:
    """get() for a builder with one tensor probed (kind ones / row / row2 / col, as lora_map.Probe) and every other
    tensor zero; records the names asked for."""

    def __init__(self, shape_of, target: str | None, kind: str):
        self.shape_of, self.target, self.kind, self.names = shape_of, target, kind, []

    def __call__(self, name: str) -> np.ndarray:
        if name not in self.names:
            self.names.append(name)
        shape = list(self.shape_of(name))
        out = shape[0] if shape else 1
        inner = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        if name != self.target:
            return np.zeros(shape, np.float32)
        if self.kind == "ones":
            v = np.ones((out, inner), np.float32)
        elif self.kind == "col":
            v = np.broadcast_to(np.arange(inner, dtype=np.float32) + 1, (out, inner)).copy()
        else:
            add = 1 + (SHIFT if self.kind == "row2" else 0)
            v = np.broadcast_to((np.arange(out, dtype=np.float32) + add)[:, None], (out, inner)).copy()
        return v.reshape(shape) if shape else v.reshape(())


def tensors_of(build, K: int, N: int, shape_of) -> list[str]:
    """The tensors a builder reads, in the order it reads them."""
    p = Single(shape_of, None, "ones")
    b = np.asarray(build(p))
    assert b.shape == (K, N), (b.shape, (K, N))
    return p.names


def trace_weight(name: str, K: int, N: int, build, shape_of) -> list[dict]:
    """The placements of a packed weight: each tensor probed alone, its values grouped by coefficient."""
    place = []
    for t in tensors_of(build, K, N, shape_of):
        shape = list(shape_of(t))
        inner = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        out = {k: np.asarray(build(Single(shape_of, t, k)), np.float32) for k in ("ones", "row", "row2", "col")}
        C = out["ones"]
        nz = C != 0
        if not nz.any():
            continue
        coefs = np.unique(C[nz])
        for c in coefs.tolist():
            m = C == c
            cf = np.float32(c)
            # a copy times c: row = c (o + 1), row2 = c (o + 1 + SHIFT), col = c (i + 1), exactly
            if not (out["row2"][m] - out["row"][m] == cf * np.float32(SHIFT)).all():
                raise SystemExit(f"{name}: {t} is not a copy of its values (times {c}): a recipe this map cannot "
                                 "say; give the family a hook")
            entry = {"tensor": t, "coef": float(c)}
            ks = np.nonzero(m.any(axis=1))[0]
            ns = np.nonzero(m.any(axis=0))[0]
            sep = None
            if m[np.ix_(ks, ns)].all():
                # a block of the packed weight: separable when o follows the column and i the row alone
                O = out["row"][np.ix_(ks, ns)] / cf - 1
                I = out["col"][np.ix_(ks, ns)] / cf - 1
                o_of_n, i_of_k = O[0], I[:, 0]
                if (O == o_of_n[None, :]).all() and (I == i_of_k[:, None]).all() and \
                        (o_of_n == np.round(o_of_n)).all() and (i_of_k == np.round(i_of_k)).all():
                    o_of_n, i_of_k = o_of_n.astype(np.int64), i_of_k.astype(np.int64)
                    if len(np.unique(i_of_k)) == len(i_of_k):
                        # an output at several columns (FLUX.2's modulation vectors that two runs read): one
                        # placement per copy, the k-th copy of each output in the k-th
                        copy = np.empty(len(o_of_n), np.int64)
                        count = {}
                        for j, o in enumerate(o_of_n.tolist()):
                            copy[j] = count.get(o, 0)
                            count[o] = copy[j] + 1
                        ii = np.argsort(i_of_k)
                        rows = LM.runs(i_of_k[ii], ks[ii])
                        sep = []
                        for g in range(int(copy.max()) + 1):
                            sel = copy == g
                            oo = np.argsort(o_of_n[sel], kind="stable")
                            sep.append((rows, LM.runs(o_of_n[sel][oo], ns[sel][oo])))
                del O, I
            if sep is not None:
                for rows, cols in sep:
                    place.append(dict(entry, rows=rows, cols=cols))
                continue
            else:
                kk, nn = np.nonzero(m)
                o = out["row"][m] / cf - 1
                i = out["col"][m] / cf - 1
                if not ((o == np.round(o)).all() and (i == np.round(i)).all()):
                    raise SystemExit(f"{name}: {t} is not a copy of its values (times {c})")
                flat_src = o.astype(np.int64) * inner + i.astype(np.int64)
                if len(np.unique(flat_src)) != len(flat_src):
                    raise SystemExit(f"{name}: {t} has a value at two places with one coefficient (flat runs need one)")
                order = np.argsort(flat_src)
                entry["flat"] = LM.runs(flat_src[order], (kk * N + nn)[order])
            place.append(entry)
        del out
    return place


def apply_place(place: list[dict], K: int, N: int, get) -> np.ndarray:
    """A packed weight's float32 values from its placements (what transformer_pack.cpp does)."""
    out = np.zeros((K, N), np.float32)
    flat = out.reshape(-1)
    for p in place:
        t = np.asarray(get(p["tensor"]), np.float32)
        t = t.reshape(t.shape[0] if t.ndim else 1, -1)
        c = np.float32(p["coef"])
        v = t if c == 1 else (-t if c == -1 else t * c)
        if "rows" in p:
            i, k = LM.run_pairs(p["rows"])
            o, n = LM.run_pairs(p["cols"])
            out[np.ix_(k, n)] += v[np.ix_(o, i)].T
        else:
            s, d = LM.run_pairs(p["flat"])
            flat[d] += v.reshape(-1)[s]
    return out


# ---------------------------------------------------------------------------- params.bin

def trace_params(fill_params, shape_of, te_shape, skip=()) -> tuple[list[dict], np.ndarray]:
    """The transformer's slots of params.bin as runs per tensor (src element -> dst bf16 element), and the bf16
    params with the transformer zero. The tensors of `skip` are zero throughout (a family's own entries say where
    they go: Krea 2's projector, "params_f32")."""
    names = []

    def rec(name):
        if name in skip:
            return np.zeros(shape_of(name), np.float32)
        if name not in names:
            names.append(name)
        return np.ones(shape_of(name), np.float32)

    def te(name):
        return np.zeros(te_shape(name), np.float32)

    fill_params(rec, te)
    sizes = [int(np.prod(shape_of(n))) or 1 for n in names]
    base = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    def run(value_of):
        return np.asarray(fill_params(lambda n: np.zeros(shape_of(n), np.float32) if n in skip else
                                      value_of(n).reshape(shape_of(n)), te)).view(np.uint16).copy()

    p0 = run(lambda n: np.zeros(int(np.prod(shape_of(n))) or 1, np.float32))
    p1 = run(lambda n: np.ones(int(np.prod(shape_of(n))) or 1, np.float32))
    dep = np.nonzero(p0 != p1)[0]
    # a slot is bf16(w + add): add is its value with the transformer zero (Qwen Image 2.1's txt_in norm is 1 + w)
    add = (p0[dep].astype(np.uint32) << 16).view(np.float32)
    one = (add + np.float32(1)).astype(bfloat16).view(np.uint16)
    two = (add + np.float32(2)).astype(bfloat16).view(np.uint16)
    if not (p1[dep] == one).all() or (one == two).any():
        raise SystemExit("params: a transformer value is not a copy (1 -> 1)")
    idx = np.zeros(len(dep), np.int64)
    bits = int(base[-1] + 1).bit_length()
    for b in range(bits):
        def val(n, b=b):
            j = names.index(n)
            g = np.arange(base[j], base[j + 1], dtype=np.int64) + 1
            return np.where((g >> b) & 1, np.float32(2), np.float32(1))
        pb = run(val)[dep]
        if not ((pb == one) | (pb == two)).all():
            raise SystemExit("params: a transformer value is not a copy (2 -> 2)")
        idx |= (pb == two).astype(np.int64) << b
    idx -= 1
    out = []
    for j, n in enumerate(names):
        m = (idx >= base[j]) & (idx < base[j + 1])
        if not m.any():
            continue
        s, d = idx[m] - base[j], dep[m]
        adds = np.unique(add[m])
        if len(adds) != 1:
            raise SystemExit(f"params: {n}'s slots add {adds.tolist()}: one value per tensor")
        order = np.argsort(s, kind="stable")
        out.append({"tensor": n, "runs": LM.runs(s[order], d[order])} |
                   ({"add": float(adds[0])} if adds[0] != 0 else {}))
    # every dependent slot accounted for once
    assert sum(len(LM.run_pairs(e["runs"])[0]) for e in out) == len(dep)
    return out, p0


def apply_params(entries: list[dict], p0: np.ndarray, get) -> np.ndarray:
    """params.bin's bf16 words from the base's (p0) and the transformer's runs."""
    out = p0.copy()
    for e in entries:
        v = np.asarray(get(e["tensor"]), np.float32).reshape(-1)
        for src, dst, add in e.get("f32", []):
            # a float32 of the bf16 value (plus add) in two words
            x = v[src].astype(bfloat16).astype(np.float32)
            w = np.array([x + np.float32(add) if add else x], np.float32).view(np.uint16)
            out[dst:dst + 2] = w
        if "add" in e:
            v = (np.float32(e["add"]) + v).astype(np.float32)
        if e["runs"]:
            s, d = LM.run_pairs(e["runs"])
            out[d] = v[s].astype(bfloat16).view(np.uint16)
    return out


# ---------------------------------------------------------------------------- the map

def template_weights(specs: dict, shape_of, log=print) -> list[dict]:
    """Every packed weight's placements, the blocks of one kind traced three times (first, second, last) and the
    rest written as one entry with "{n}" when the three agree."""
    groups = {}
    for w in specs:
        t, n = LM.block_of(w)
        groups.setdefault(t, []).append((n, w))
    out = []
    for t, members in groups.items():
        def one(w):
            K, N, build = specs[w][:3]
            return trace_weight(w, K, N, build, shape_of)
        if len(members) <= 3 or members[0][0] is None:
            for _, w in members:
                K, N = specs[w][:2]
                out.append({"name": w, "K": K, "N": N, "place": one(w)})
            continue
        sample = [members[0], members[1], members[-1]]
        ns = [n for n, _ in members]
        refs = []
        for n, w in sample:
            pat = re.compile(rf"(?<![0-9]){n}(?![0-9])")
            refs.append(json.dumps([dict(p, tensor=pat.sub("{n}", p["tensor"], count=1)) for p in one(w)],
                                   sort_keys=True))
        contiguous = ns == list(range(ns[0], ns[0] + len(ns)))
        if len(set(refs)) == 1 and contiguous:
            K, N = specs[sample[0][1]][:2]
            out.append({"name": t, "n": [ns[0], ns[-1]], "K": K, "N": N, "place": json.loads(refs[0])})
        else:
            log(f"  {t}: the blocks differ, traced one by one")
            for _, w in members:
                K, N = specs[w][:2]
                out.append({"name": w, "K": K, "N": N, "place": one(w)})
    return out


def expand(entry: dict) -> list[tuple[str, dict]]:
    """(weight name, entry for that block) of a map entry."""
    if "n" not in entry:
        return [(entry["name"], entry)]
    res = []
    for n in range(entry["n"][0], entry["n"][1] + 1):
        s = str(n)
        res.append((entry["name"].replace("{n}", s), dict(entry, place=[dict(p, tensor=p["tensor"].replace("{n}", s))
                                                                      for p in entry["place"]])))
    return res


def random_getter(shape_of, seed: int = 1):
    """Deterministic random tensors by name (not bf16-exact: the params' rounding is tested too)."""
    cache = {}

    def get(name):
        if name not in cache:
            h = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little")
            rng = np.random.default_rng(h)
            cache[name] = rng.standard_normal(shape_of(name)).astype(np.float32)
        return cache[name]
    return get


def verify(fam: dict, weights: list[dict], params: list[dict], p0: np.ndarray, shape_of, mode: str, log=print):
    """The map's reconstruction against the planner's builders and fill_params on random tensors, bit for bit (fam: the
    family, or one of its sections: "specs", "fill_params", "te_shape")."""
    if mode == "none":
        return
    specs = fam["specs"]
    get = random_getter(shape_of)
    todo = []
    for e in weights:
        items = expand(e)
        if mode == "sample" and len(items) > 3:
            items = [items[0], items[1], items[-1]]
        todo += items
    for w, e in todo:
        K, N, build = specs[w][:3]
        want = np.asarray(build(get), np.float32)
        have = apply_place(e["place"], K, N, get)
        if not np.array_equal(want.view(np.uint32), have.view(np.uint32)):
            bad = int(np.count_nonzero(want.view(np.uint32) != have.view(np.uint32)))
            raise SystemExit(f"verify: {w}: {bad} values differ from the planner's")
    log(f"  verified {len(todo)} packed weights bit for bit")
    te = lambda n: np.zeros(fam["te_shape"](n), np.float32)  # noqa: E731
    want = np.asarray(fam["fill_params"](get, te)).view(np.uint16)
    have = apply_params(params, p0, get)
    if not np.array_equal(want, have):
        raise SystemExit(f"verify: params.bin: {int(np.count_nonzero(want != have))} words differ")
    log(f"  verified params.bin ({len(want)} words) bit for bit")


def used_tensors(weights: list[dict], params: list[dict], host) -> set:
    used = set()
    for e in weights:
        for _, x in expand(e):
            used |= {p["tensor"] for p in x["place"]}
    return used | {e["tensor"] for e in params} | {n for n, _ in host}


def build_map(family: str, shapes: dict, verify_mode: str = "sample", log=print) -> dict:
    fam = FAMILIES[family]()
    # a checkpoint whose names are under a prefix (ComfyUI's single files: model.diffusion_model.): the names without it
    if not all(n in shapes for n in fam["detect"]):
        for p in ("model.diffusion_model.", "diffusion_model.", "net.", "model.", "transformer."):
            if all(p + n in shapes for n in fam["detect"]):
                shapes = {k[len(p):]: v for k, v in shapes.items() if k.startswith(p)}
                log(f"  names under {p}")
                break
    specs = fam["specs"]
    shape_of = lambda n: shapes[n]  # noqa: E731
    weights = template_weights(specs, shape_of, log)
    params, p0 = trace_params(fam["fill_params"], shape_of, fam["te_shape"], fam.get("params_skip", ()))
    params += fam.get("params_f32", [])
    verify(fam, weights, params, p0, shape_of, verify_mode, log)
    used = used_tensors(weights, params, fam["host"])
    # sections: the packed files of a bundle entry of their own (an edit's: bundle.json "edit"), from the same
    # checkpoint; their tensors are the feature's, which a file may lack (the feature is then off)
    sections = []
    for s in fam.get("sections", []):
        sw = template_weights(s["specs"], shape_of, log)
        sp, sp0 = trace_params(s["fill_params"], shape_of, fam["te_shape"])
        verify(dict(s, te_shape=fam["te_shape"]), sw, sp, sp0, shape_of, verify_mode, log)
        own = used_tensors(sw, sp, s["host"]) - used
        log(f"  section {s['entry']}: {sum(len(expand(e)) for e in sw)} packed weights, {len(own)} tensors of its own")
        sections.append({"entry": s["entry"], "entries": s.get("entries", [s["entry"]]), "feature": s.get("feature", ""),
                         "weights": sw, "host": [{"name": n, "tensor": n, "dtype": d} for n, d in s["host"]],
                         "params": sp, "params_file": s["params_file"]})
        used |= own
    # the CPU text path's tensors of the transformer (text_encoder.bin's in the base): packed into transformer_text.bin
    # in the base's encoding of each (its index entry), checked against the base by the proof, not here
    text = [{"name": n, "tensor": t} for n, t in fam.get("text", [])]
    for e in text:
        if e["tensor"] not in shapes:
            raise SystemExit(f"text tensor {e['tensor']} not in the checkpoint")
    used |= {e["tensor"] for e in text}
    # a family's own hook ("mod": the engine computes the file from these tensors) and its weight groups
    mod = fam.get("mod")
    if mod:
        for n in mod["tensors"]:
            if n not in shapes:
                raise SystemExit(f"mod tensor {n} not in the checkpoint")
        used |= set(mod["tensors"])
    missing = [n for n in fam["detect"] if n not in shapes]
    if missing:
        raise SystemExit(f"detect names not in the checkpoint: {missing}")
    # a transformer tensor no packed file takes is read by another file (a CPU text path's): a user's checkpoint that
    # changes it would run with the base's, so such a family needs a check of it (or a hook) before its map ships
    unused = sorted(set(shapes) - used - {"__metadata__", "__file__"})
    if unused:
        log(f"  WARNING: {len(unused)} checkpoint tensors are in no packed file (e.g. {unused[:3]}): the engine "
            "would run the base's values for them")
    variant = fam.get("host_variant", set())
    out = {
        "format": FORMAT, "family": family,
        "tensors": {n: list(shapes[n]) for n in sorted(used)},
        "weights": weights,
        # "variant": a host tensor only some of the family's bases read (FLUX.3 Turbo's target timestep embedder):
        # the base's table says whether it is packed, and a file that has one its base does not read is refused
        "host": [{"name": n, "tensor": n, "dtype": d} | ({"variant": True} if n in variant else {}) for n, d in fam["host"]],
        "params": params,
        "aliases": fam["aliases"],
        "detect": fam["detect"],
    }
    if sections:
        out["sections"] = sections
    if text:
        out["text"] = {"entry": "text", "file": "transformer_text.bin", "tensors": text}
    if fam.get("groups"):
        out["groups"] = fam["groups"]
    if mod:
        out["mod"] = mod
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--shapes", required=True, help="the checkpoint (file or folder) or a folder of its headers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", default="sample", choices=("all", "sample", "none"))
    a = ap.parse_args()
    m = build_map(a.family, LM.source_shapes(Path(a.shapes)), a.verify)
    text = json.dumps(m, separators=(",", ":"))
    Path(a.out).write_text(text, encoding="utf-8")
    n = sum(len(expand(e)) for e in m["weights"])
    print(f"{a.family}: {n} packed weights in {len(m['weights'])} entries, {len(m['host'])} host tensors, "
          f"{len(m['params'])} params tensors, {len(text) / 1024:.1f} KiB -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

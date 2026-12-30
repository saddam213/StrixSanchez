r"""lora_map: where a LoRA's update of each transformer Linear goes in a model's packed weights, read off the planner.

    python utilities\dit-chain\lora_map.py --family <family> --shapes <checkpoint folder, file, or folder of header
        JSONs> --out <lora_map.json>

The engine merges a LoRA into the packed weights (diffusion\engine\lora.hpp): W + scale * up @ down, decoded, added and
encoded again block by block. Where W's rows and columns are in a packed weight is the packing recipe of the planner's
dit_weight_specs (fused q | k | v, SwiGLU tiles, per-head permutations, zero padding, weights stacked on K). This
script does not restate that recipe: it runs every builder on probe tensors whose values name their own row or column
(exact in float32) and reads back where each value landed. A Linear's weight [out, in] lands as a separable map
(output o -> packed column, input i -> packed row) in one or more packed weights; a vector (a bias, a norm's weight)
lands the same way as a weight of one input, on one packed row (a bias rides on the row the activations' ones column
meets). Anything else (a difference of two tensors, a norm folded into a weight as a product) is left out.

lora_map.json, beside the kernel set's ELFs (one per family: it depends on the planner only):
    {"format": "lora-map-1", "family": ..., "modules": [{"module": "transformer_blocks_{n}_attn_to_q", "n": [0, 4],
      "out": 3072, "in": 3072, "place": [{"weight": "dbl{n}.img_qkv", "K": 3072, "N": 9216,
      "rows": [[i0, k0, count, step], ...], "cols": [[o0, n0, count, step], ...]}]}, ...]}
module: the LoRA key's module, dots as '_' and without its prefix, and for a vector "<module>.bias" or
"<module>.weight" (in 1); "{n}" stands for every n of "n" ([first, last],
step 1). rows: runs of the module's inputs to the packed weight's rows (input i0 + j -> row k0 + j * step), cols: of
its outputs to the packed columns. A module of another layout of the same model (ComfyUI's fused qkv, kohya's names)
is an alias: its outputs are those of its parts one after the other (ALIASES), its bias the parts' biases.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "open_kernels"))

FORMAT = "lora-map-1"
SHIFT = float(1 << 23)       # the second row probe's offset: a value that is a copy keeps it, a product does not

# family -> (planner module, the checkpoint's name of a planner name)
PLANNERS = {
    "FLUX.2-klein-4B-NPU2": ("klein_pipeline", None),
    "Z-Image-Turbo-NPU2": ("zimage_pipeline", None),
    "Anima-Turbo-NPU2": ("anima_pipeline", lambda pl: lambda n: pl.PREFIX + n),
    "FLUX.3-image-klein-NPU2": ("flux3_pipeline", None),
    "Krea-2-Turbo-NPU2": ("krea2_pipeline", None),
    "MOSS-Image-Turbo-NPU2": ("moss_pipeline", None),
    "Qwen-Image-2.1-Turbo-NPU2": ("qwen21_pipeline", None),
    "Ideogram-4.6-TurboTime-NPU2": ("ideogram_pipeline", None),
    "MiniMax-H3-Image-NPU2": ("h3_pipeline", None),
    "ACE-Step-1.5-Turbo-NPU2": ("acestep_pipeline", None),
    "ACE-Step-1.5-XL-Turbo-NPU2": ("acestep_xl_pipeline", None),
    "LTX-2.5-Distilled-NPU2": ("ltx25_pipeline", None),
    "MiniMax-H3-Video-NPU2": ("h3v_pipeline", None),
}

# Other layouts of a model's modules: alias -> its parts, whose outputs it stacks in this order; a part is a module
# or (module, first output, outputs) for a slice of one. Names as the map has them ('_' for '.', "{n}" for a block).
def _renames(groups, names) -> dict:
    """{alias group + '_' + alias name: [target group + '_' + target name]} for every pair of groups and names."""
    return {f"{ga}_{a}": [f"{gt}_{t}"] for ga, gt in groups for a, t in names.items()}


def _klein(pl) -> dict:
    double = {"img_attn_qkv": ["attn_to_q", "attn_to_k", "attn_to_v"],
              "txt_attn_qkv": ["attn_add_q_proj", "attn_add_k_proj", "attn_add_v_proj"],
              "img_attn_proj": ["attn_to_out_0"], "txt_attn_proj": ["attn_to_add_out"],
              "img_mlp_0": ["ff_linear_in"], "img_mlp_2": ["ff_linear_out"],
              "txt_mlp_0": ["ff_context_linear_in"], "txt_mlp_2": ["ff_context_linear_out"]}
    return {**{f"double_blocks_{{n}}_{a}": [f"transformer_blocks_{{n}}_{p}" for p in ps] for a, ps in double.items()},
            "single_blocks_{n}_linear1": ["single_transformer_blocks_{n}_attn_to_qkv_mlp_proj"],
            "single_blocks_{n}_linear2": ["single_transformer_blocks_{n}_attn_to_out"]}


def _flux3(pl) -> dict:
    # ComfyUI's names (content_mode_blocks, single_blocks, q_proj, attn_out, mlp_in)
    return _renames([("content_mode_blocks_image_{n}", "mode_blocks_image_{n}"), ("txt_mode_blocks_{n}", "txt_mode_blocks_{n}"),
                     ("single_blocks_{n}", "single_transformer_blocks_{n}")],
                    {"q_proj": "attn_to_q", "k_proj": "attn_to_k", "v_proj": "attn_to_v", "attn_out": "attn_to_out_0",
                     "mlp_in": "ff_linear_in", "mlp_out": "ff_linear_out"})


def _krea2(pl) -> dict:
    # ComfyUI's and ai-toolkit's names (blocks, txtfusion, wq, mlp.up)
    return _renames([("blocks_{n}", "transformer_blocks_{n}"),
                     ("txtfusion_layerwise_blocks_{n}", "text_fusion_layerwise_blocks_{n}"),
                     ("txtfusion_refiner_blocks_{n}", "text_fusion_refiner_blocks_{n}")],
                    {"attn_wq": "attn_to_q", "attn_wk": "attn_to_k", "attn_wv": "attn_to_v", "attn_gate": "attn_to_gate",
                     "attn_wo": "attn_to_out_0", "mlp_up": "ff_up", "mlp_gate": "ff_gate", "mlp_down": "ff_down"})


def _ideogram(pl) -> dict:
    # diffusers' names: q / k / v are slices of the checkpoint's fused qkv
    qkv, H = "layers_{n}_attention_qkv", pl.H
    return {"layers_{n}_attention_to_q": [(qkv, 0, H)], "layers_{n}_attention_to_k": [(qkv, H, H)],
            "layers_{n}_attention_to_v": [(qkv, 2 * H, H)], "layers_{n}_attention_to_out_0": ["layers_{n}_attention_o"]}


def _h3(pl) -> dict:
    # ComfyUI's names: fused qkv, and fc1 = [gate; value] where diffusers' ff.net.0.proj is [value; gate]
    p, M = "transformer_blocks_{n}", pl.MLP
    return {"blocks_{n}_attn_qkv_proj": [f"{p}_attn_to_{c}" for c in "qkv"], "blocks_{n}_attn_out_proj": [f"{p}_attn_to_out_0"],
            "blocks_{n}_mlp_fc1": [(f"{p}_ff_net_0_proj", M, M), (f"{p}_ff_net_0_proj", 0, M)],
            "blocks_{n}_mlp_fc2": [f"{p}_ff_net_2"]}


ALIASES = {"FLUX.2-klein-4B-NPU2": _klein, "FLUX.3-image-klein-NPU2": _flux3, "Krea-2-Turbo-NPU2": _krea2,
           "Ideogram-4.6-TurboTime-NPU2": _ideogram, "MiniMax-H3-Image-NPU2": _h3, "MiniMax-H3-Video-NPU2": _h3}
# PEFT files of ACE-Step name the decoder's modules without "decoder."
ALIAS_PREFIX = {"ACE-Step-1.5-Turbo-NPU2": "decoder_", "ACE-Step-1.5-XL-Turbo-NPU2": "decoder_"}


# ---------------------------------------------------------------------------- shapes

def source_shapes(path: Path) -> dict[str, list[int]]:
    """{tensor: shape} of a checkpoint: a .safetensors file, a folder of them, or a folder of their headers as JSON
    ({name: {shape}}, or {"header": {...}})."""
    files = [path] if path.is_file() else sorted(path.glob("*.safetensors")) + sorted(path.glob("*.json"))
    out = {}
    for f in files:
        if f.suffix == ".safetensors":
            with open(f, "rb") as fh:
                head = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        else:
            head = json.loads(f.read_text(encoding="utf-8"))
            head = head.get("header", head)
            if not isinstance(head, dict) or "weight_map" in head:
                continue
        out |= {k: v["shape"] for k, v in head.items() if isinstance(v, dict) and "shape" in v}
    return out


# ---------------------------------------------------------------------------- tracing

class Probe:
    """get() for a builder: every tensor it asks for gets ranges of values of its own, in the order asked (the same
    in every run of one builder). kind "ones": 1 everywhere; "row" / "row2": base + o + 1 (row2 SHIFT more); "col":
    base + i + 1 (a weight's input index; o and i are the first and the flattened other dimensions)."""

    def __init__(self, shape_of, kind: str):
        self.shape_of, self.kind = shape_of, kind
        self.names, self.rows, self.cols, self.base_r, self.base_c = [], [], [], [], []

    def __call__(self, name: str) -> np.ndarray:
        shape = list(self.shape_of(name))
        out = shape[0] if shape else 1
        inner = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        if name not in self.names:
            self.base_r.append(sum(self.rows))
            self.base_c.append(sum(self.cols))
            self.names.append(name)
            self.rows.append(out)
            self.cols.append(inner)
        j = self.names.index(name)
        if self.kind == "ones":
            v = np.ones((out, inner), np.float32)
        elif self.kind == "col":
            v = np.broadcast_to(np.arange(inner, dtype=np.float32) + (self.base_c[j] + 1), (out, inner)).copy()
        else:
            add = self.base_r[j] + 1 + (SHIFT if self.kind == "row2" else 0)
            v = np.broadcast_to((np.arange(out, dtype=np.float32) + add)[:, None], (out, inner)).copy()
        assert self.base_r[j] + out < SHIFT and self.base_c[j] + inner < SHIFT, name
        return v.reshape(shape) if shape else v.reshape(())


def runs(src: np.ndarray, dst: np.ndarray) -> list[list[int]]:
    """[[src0, dst0, count, step], ...] for src (ascending) -> dst: maximal runs of consecutive src whose dst moves by
    one step."""
    out = []
    j, n = 0, len(src)
    while j < n:
        step = int(dst[j + 1] - dst[j]) if j + 1 < n and src[j + 1] == src[j] + 1 else 1
        e = j + 1
        while e < n and src[e] == src[e - 1] + 1 and dst[e] - dst[e - 1] == step:
            e += 1
        out.append([int(src[j]), int(dst[j]), e - j, step])
        j = e
    return out


def trace(name: str, K: int, N: int, build, shape_of) -> tuple[dict, list[str]]:
    """{tensor: {"rows": runs, "cols": runs}} of the weights (2-D) and vectors (1-D, as [out, 1]) packed weight `name`
    holds as a separable copy, and notes on what else it holds."""
    probes = {k: Probe(shape_of, k) for k in ("ones", "row", "row2", "col")}
    out = {}
    for k, p in probes.items():
        b = np.asarray(build(p), np.float32)
        assert b.shape == (K, N), (name, b.shape, (K, N))
        out[k] = b
    p = probes["row"]
    copy = (out["ones"] == 1) & (out["row2"] - out["row"] == SHIFT)
    notes = []
    other = int(np.count_nonzero((out["ones"] != 0) & ~copy))
    if other:
        notes.append(f"{name}: {other} values are not a copy of one weight value")
    R, C = out["row"], out["col"]
    found = {}
    for j, t in enumerate(p.names):
        shape = list(shape_of(t))
        if len(shape) == 1:
            shape = [shape[0], 1]
        elif len(shape) != 2 or not t.endswith(".weight"):
            continue
        mask = copy & (R > p.base_r[j]) & (R <= p.base_r[j] + p.rows[j]) & (C > p.base_c[j]) & \
            (C <= p.base_c[j] + p.cols[j])
        if not mask.any():
            continue
        ks, ns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
        sub = mask[np.ix_(ks, ns)]
        o_of_n = R[ks[0], ns] if sub[0].all() else None
        i_of_k = C[ks, ns[0]] if sub[:, 0].all() else None
        ok = sub.all() and o_of_n is not None and i_of_k is not None and \
            (R[np.ix_(ks, ns)] == o_of_n[None, :]).all() and (C[np.ix_(ks, ns)] == i_of_k[:, None]).all()
        if not ok:
            notes.append(f"{name}: {t} is not a separable copy, left out")
            continue
        o = (o_of_n - p.base_r[j] - 1).astype(np.int64)
        i = (i_of_k - p.base_c[j] - 1).astype(np.int64)
        if len(np.unique(o)) != len(o) or len(np.unique(i)) != len(i):
            notes.append(f"{name}: {t} has a row or column twice, left out")
            continue
        if len(o) != shape[0] or len(i) != shape[1]:
            notes.append(f"{name}: {t} uses {len(o)} of {shape[0]} outputs, {len(i)} of {shape[1]} inputs")
        oo, ii = np.argsort(o), np.argsort(i)
        found[t] = {"shape": shape, "rows": runs(i[ii], ks[ii]), "cols": runs(o[oo], ns[oo])}
    return found, notes


# ---------------------------------------------------------------------------- the map

NUM = re.compile(r"(?<![0-9])[0-9]+(?![0-9])")


def template(module: str, place: list[dict]) -> tuple[str, int | None, str]:
    """(module with its block number as {n}, n, the placements with the same number as {n}) for the number of the
    module that every placement's weight name has too; the module as it is when there is none."""
    weights = [p["weight"] for p in place]
    for m in NUM.finditer(module):
        n = m.group()
        pat = re.compile(rf"(?<![0-9]){n}(?![0-9])")
        if all(pat.search(w) for w in weights):
            t = module[:m.start()] + "{n}" + module[m.end():]
            ps = [dict(p, weight=pat.sub("{n}", p["weight"], count=1)) for p in place]
            return t, int(n), json.dumps(ps, sort_keys=True)
    return module, None, json.dumps(place, sort_keys=True)


def compress(modules: dict[str, dict]) -> list[dict]:
    """Module entries with the blocks of one kind folded into one entry per run of consecutive n."""
    groups = {}
    for module, e in modules.items():
        t, n, key = template(module, e["place"])
        groups.setdefault((t, e["out"], e["in"], key), []).append((n, module))
    out = []
    for (t, o, i, key), members in sorted(groups.items()):
        if members[0][0] is None or len(members) == 1:
            for _, module in members:
                out.append({"module": module, **{k: modules[module][k] for k in ("out", "in", "place")}})
            continue
        ns = sorted(n for n, _ in members)
        start = ns[0]
        for a, b in zip(ns, ns[1:] + [None]):
            if b != a + 1:
                out.append({"module": t, "n": [start, a], "out": o, "in": i, "place": json.loads(key)})
                start = b
    return out


def run_pairs(rs: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """The (src, dst) pairs of runs."""
    src = np.concatenate([np.arange(a, a + c) for a, _, c, _ in rs])
    dst = np.concatenate([d + s * np.arange(c) for _, d, c, s in rs])
    return src, dst


def expand_alias(parts: list, modules: dict[str, dict]) -> dict | None:
    """An alias's entry: its parts' outputs one after the other, by packed weight; None when a part is missing or the
    parts' inputs differ."""
    parts = [(p, 0, None) if isinstance(p, str) else tuple(p) for p in parts]
    if any(p not in modules for p, _, _ in parts) or len({modules[p]["in"] for p, _, _ in parts}) != 1:
        return None
    cols, rows, off = {}, {}, 0
    for p, first, count in parts:
        count = modules[p]["out"] - first if count is None else count
        for pl in modules[p]["place"]:
            if rows.setdefault(pl["weight"], (pl["K"], pl["N"], pl["rows"]))[2] != pl["rows"]:
                return None
            o, n = run_pairs(pl["cols"])
            keep = (o >= first) & (o < first + count)
            c = cols.setdefault(pl["weight"], [[], []])
            c[0].append(o[keep] - first + off)
            c[1].append(n[keep])
        off += count
    place = []
    for w, (o, n) in cols.items():
        o, n = np.concatenate(o), np.concatenate(n)
        order = np.argsort(o)
        K, N, r = rows[w]
        place.append({"weight": w, "K": K, "N": N, "rows": r, "cols": runs(o[order], n[order])})
    return {"out": off, "in": modules[parts[0][0]]["in"], "place": place}


def block_of(name: str) -> tuple[str, int | None]:
    """(name with its first number as {n}, the number), or (name, None)."""
    m = NUM.search(name)
    return (name[:m.start()] + "{n}" + name[m.end():], int(m.group())) if m else (name, None)


def number_as(found: dict, n: int | None, to: str) -> dict:
    """found with block number n written as `to` in its tensors' names (the first occurrence of the number)."""
    if n is None:
        return found
    pat = re.compile(rf"(?<![0-9]){n}(?![0-9])")
    return {pat.sub(to, t, count=1): f for t, f in found.items()}


def build_map(family: str, shapes: dict[str, list[int]], log=print) -> dict:
    """The family's lora_map (module -> placements) from its planner's dit_weight_specs and the checkpoint's shapes.
    The blocks of one kind are built by one lambda: the first, second and last are traced and must agree, the others
    are theirs with the block's number."""
    import importlib
    mod_name, rename = PLANNERS[family]
    pl = importlib.import_module(mod_name)
    to_ckpt = rename(pl) if rename else (lambda n: n)
    # an edit's own packed weights (FLUX.3's image_cond blocks, transformer_edit.bin) take a LoRA as the others do
    specs = pl.dit_weight_specs() | (pl.ref_weight_specs() if hasattr(pl, "ref_weight_specs") else {})
    groups = {}
    for w in specs:
        t, n = block_of(w)
        groups.setdefault(t, []).append((n, w))
    traced = {}

    def one(w):
        K, N, build = specs[w][:3]
        found, notes = trace(w, K, N, build, lambda n: shapes[to_ckpt(n)])
        for note in notes:
            log("  " + note)
        traced[w] = found
        return found
    for t, members in groups.items():
        if len(members) <= 3 or members[0][0] is None:
            for _, w in members:
                one(w)
            continue
        sample = [members[0], members[1], members[-1]]
        ref = [json.dumps(number_as(one(w), n, "{n}"), sort_keys=True) for n, w in sample]
        if len(set(ref)) != 1:
            log(f"  {t}: the blocks differ, tracing every one")
            for _, w in members[2:-1]:
                one(w)
            continue
        for n, w in members[2:-1]:
            traced[w] = {k.replace("{n}", str(n), 1): v for k, v in json.loads(ref[0]).items()}

    modules = {}
    for w, found in traced.items():
        K, N = specs[w][:2]
        for t, f in found.items():
            base, param = t.rsplit(".", 1)
            module = base.replace(".", "_") + ("" if len(shapes[to_ckpt(t)]) == 2 else "." + param)
            e = modules.setdefault(module, {"out": f["shape"][0], "in": f["shape"][1], "place": []})
            e["place"].append({"weight": w, "K": K, "N": N, "rows": f["rows"], "cols": f["cols"]})
    aliases = ALIASES[family](pl) if family in ALIASES else {}
    if family in ALIAS_PREFIX:
        pre = ALIAS_PREFIX[family]
        aliases |= {m[len(pre):]: [m] for m in modules if m.startswith(pre)}
    # the biases of an alias's parts make its bias
    aliases |= {a + ".bias": [p + ".bias" if isinstance(p, str) else (p[0] + ".bias", *p[1:]) for p in ps]
                for a, ps in list(aliases.items()) if not a.endswith(".bias")}
    for alias, parts in aliases.items():
        first = parts[0] if isinstance(parts[0], str) else parts[0][0]
        pat = re.compile("^" + re.escape(first).replace(r"\{n\}", "([0-9]+)") + "$")
        blocks = sorted({int(m.group(1)) for k in modules for m in [pat.match(k)] if m}) if "{n}" in first else [None]
        for n in blocks:
            f = (lambda s: s.replace("{n}", str(n))) if n is not None else (lambda s: s)
            e = expand_alias([f(p) if isinstance(p, str) else (f(p[0]), *p[1:]) for p in parts], modules)
            if e is None and alias.endswith(".bias"):
                continue   # the parts have no bias
            if e is None:
                log(f"  alias {f(alias)}: its parts do not fit, left out")
            else:
                modules[f(alias)] = e
    return {"format": FORMAT, "family": family, "modules": compress(modules)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family", required=True, choices=sorted(PLANNERS))
    ap.add_argument("--shapes", required=True, help="the checkpoint (file or folder) or a folder of its headers")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = build_map(a.family, source_shapes(Path(a.shapes)))
    text = json.dumps(m, separators=(",", ":"))
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"{a.family}: {len(m['modules'])} entries, {len(text) / 1024:.1f} KiB -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

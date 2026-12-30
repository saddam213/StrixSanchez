r"""export_flex_kernels: a diffusion family's kernels by token bucket, for images of any size
(FLUX.2 [klein] 4B by default; --family Z-Image-Turbo-NPU2 for Z-Image).

A square build (export_dit_kernels.py) compiles one size into every stream. Here the
transformer is built per BUCKET of image tokens (a multiple of 512): the grid's width, the
reference offset and the rows in use are runtime parameters, written by small head kernels
that run before the op they set. One bucket then serves every width x height whose token
count fits it, the rows past the image being masked out of the attention.

    . C:\dev\mlir-aie\iron_env.ps1
    python open_kernels\export_flex_kernels.py [--family <family>] --out <dir> [--buckets 2560,3072] [--edits 1024]
        [--jobs 3]

--buckets and --edits default to the family's shipped lists (its planner's DEFAULT_BUCKETS / DEFAULT_EDITS, which
its bundle exporter uses too: the layout hash depends on the bucket list).

Writes per bucket t<N>: flex_t<N>.elf (conditioning, text encoder and the steps, one
hardware context) and schedule_t<N>.json, and flex_kernels.json, the manifest, last.

Heads (kernels of a set, they take no arguments and only write one parameter on every core):
    fa:vl<n>   the attention's valid key length n
    ew:gw<n>   dit_ew qk: the grid is n tokens wide
    ew:ni<n>   dit_ew qk: the generated image has n tokens and a reference follows (0: none);
               Z-Image: the image has n tokens (its pad rows and the caption follow)
    ew:cp<n>   dit_ew qk, Z-Image: the image tokens' first RoPE coordinate is n; FLUX.3's text
               encoder: the prompt has n tokens (the rows after it are at position 1)
    fa:gl<n>   dit_fa, a DF_GAP set: the masked key range starts at n (FLUX.3: the text window;
               Krea 2: the image's tokens, its padding rows to the bucket being masked)

A family is a `Family` record: its streams, the streams a head sets, the values a head can
take, its plan and schedule, and how its dit_ew is built. klein's VAE is a square set's
(export_dit_kernels.py); a family with `vae` has none, so its VAE is built here as a
configuration of its own, flex_vae<R>.elf: the conv, conv1 and vew sets and the VAE's
streams of the gemm and fa sets, from vae_decoder's specs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compose_elf as ce  # noqa: E402
import export_dit_kernels as xk  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FORMAT = "tensorstack-flex-kernels-v1"
MANIFEST = "flex_kernels.json"
FAMILY = "FLUX.2-klein-4B-NPU2"
SETS = {"gemm": ".", "fa": "fa", "ew": "ew"}
MARKERS = {"gemm": "dit_kernels.json", "fa": "dit_fa.json", "ew": "dit_ew.json"}
PROBE = "_probe"
STEP = 1                          # image tokens between two sizes a head exists for: every size in 16 px steps
GRID_MIN = 16                     # narrowest grid a head exists for (256 px)
GRID_MAX = 256                    # widest grid a head exists for (4096 px)
VL_BASE, VL_PROBE = None, 77      # dit_fa writes the stream's own length when none is given
GW_BASE, GW_PROBE = 3, 77
NI_BASE, NI_PROBE = 5, 79
# the dit_ew spec key a head slot is: a probe build is the stream with the slots' probe values
SLOT_KEY = {"gw": "grid_w", "ni": "n_img", "cp": "n_txt"}
# the same for dit_fa's slots (gl, gh: a DF_GAP build's first masked key and the first key past the gap)
FA_SLOT_KEY = {"vl": "valid_len", "gl": "gap_lo", "gh": "gap_hi"}
# the sets a VAE configuration may hold ("ew": MiniMax-H3-Video's decoder is a transformer, h3v_vae_pipeline)
VAE_SETS = ("gemm", "fa", "ew", "conv", "conv1", "vew")


def bucket_streams(buckets: list[int]) -> dict[str, dict]:
    """{set: {stream: spec}}: the shared streams (text, conditioning) and each bucket's."""
    fam, fa = xk.FAMILIES[FAMILY], xk.FA_FAMILIES[FAMILY]
    h, f, L = fam["hidden"], fam["mlp"], fam["text_tokens"]
    kp.set_shape(kp.SHAPES[FAMILY])
    el = h
    fu = xk.fu_width(h, f)
    ffin, ffout = {"epi": {"first_cb": 0}}, {"a_gather": True}

    gemm = xk.klein_streams([], **fam)                    # txt_*, t_emb*, mod, ctx_emb, te_*
    fas = xk.klein_fa_streams([], **fa)                   # te_attn
    ew = xk.klein_ew_streams([], **fam)                   # te_*, t_silu, taps

    def view(T, ld=h, off=0, E=1):
        return {"off": off, "ld": ld, "T": T, "E": E}

    def ln(T):
        return {"op": "ln_mod", "a": view(T), "y": view(T), "p_off": el, "n_par": 2,
                "idx": {"shift": 0, "scale": 1},
                "sizes": {"X": T * h, "B": el, "P": 4 * el, "Y": T * h, "Z": el}}

    def res(T):
        return {"op": "res_ln_mod", "a": view(T), "b": view(T), "y": view(T), "z": view(T),
                "p_off": el, "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2},
                "sizes": {"X": T * h, "B": T * h, "P": 5 * el, "Y": T * h, "Z": T * h}}

    def qk(T, ld, tok0):
        return {"op": "qk", "a": view(T, ld), "b": view(T, ld, h), "y": view(T, ld),
                "z": view(T, ld, h), "p_off": el, "n_par": 3, "tok0": tok0, "n_txt": L,
                "grid_w": GW_BASE, "n_img": NI_BASE, "heads": h // 128,
                "sizes": {k: T * ld for k in ("X", "B", "Y", "Z")} | {"P": 5 * el}}

    # the text part of the double blocks: the same for every bucket
    ew["txt_ln_txt"], ew["txt_res_txt"] = ln(L), res(L)
    ew["txt_qk_txt"] = qk(L, 3 * h, 0) | {"grid_w": 1, "n_img": 0}   # text rows: no grid, no head
    h3 = 3 * fa["heads"] * 128
    for T in buckets:
        key, M = kp.bucket_key(T), T + L
        gemm.update({
            f"r{key}_img_qkv": dict(M=T, K=h, N=3 * h, role="double.image.qkv"),
            f"r{key}_img_out": dict(M=T, K=h, N=h, role="double.image.out"),
            f"r{key}_img_ffin": dict(M=T, K=h, N=2 * f, layout=ffin, role="double.image.ff_in"),
            f"r{key}_img_ffout": dict(M=T, K=f, N=h, layout=ffout, role="double.image.ff_out"),
            f"r{key}_sgl_in": dict(M=M, K=h, N=3 * h + 2 * f, role="single.qkv_mlp_in",
                                   layout={"ldc": fu, "epi": {"first_cb": 3 * h // 1024, "gap": 2 * h}}),
            f"r{key}_sgl_out": dict(M=M, K=h + f, N=h, role="single.out",
                                    layout={"a_gather": True, "a_col": 3 * h, "lda": fu, "a_size": M * fu}),
            f"r{key}_x_emb": dict(M=T, K=512, N=h, layout={"lda": 128, "a_size": T * 128 + 512},
                                  role="x_embedder (K 128 -> 512)"),
            f"r{key}_proj_out": dict(M=T, K=h, N=1024, role="proj_out (N 128 -> 1024)"),
        })
        base = dict(L=M, heads=fa["heads"], kv_heads=fa["heads"], causal=0, valid_len=0)
        fas[f"r{key}_attn_dbl"] = base | dict(
            layout=dict(qkv_ld=h3, k_col=h3 // 3, v_col=2 * h3 // 3, o_ld=h3 // 3), role="double.attention")
        fas[f"r{key}_attn_sgl"] = base | dict(
            layout=dict(qkv_ld=fu, k_col=h3 // 3, v_col=2 * h3 // 3, o_ld=fu, o_col=h3, o_interleave=1),
            role="single.attention")
        ew[f"r{key}_ln_img"], ew[f"r{key}_res_img"], ew[f"r{key}_res_all"] = ln(T), res(T), res(M)
        ew[f"r{key}_qk_img"] = qk(T, 3 * h, L)
        ew[f"r{key}_qk_sgl"] = qk(M, fu, 0)
        n = kp.euler_elems(T)
        Tp = kp.euler_tile_rows() * n
        tile = lambda ld: {"kind": "tile24", "off": 0, "ld": ld, "n": n}  # noqa: E731
        ew[f"r{key}_euler"] = {"op": "euler", "a": tile(kp.LAT_CH), "b": tile(1024), "y": tile(kp.LAT_CH),
                               "p_off": el, "n_par": 1, "real_T": T,
                               "sizes": {"X": Tp * kp.LAT_CH, "B": Tp * 1024, "P": 3 * el,
                                         "Y": Tp * kp.LAT_CH, "Z": el}}
    return {"gemm": gemm, "fa": fas, "ew": ew}


def patched(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the streams a head sets."""
    out = {}
    for n, s in sets["fa"].items():
        out[("fa", n)] = {"vl": (s["valid_len"] or s["L"], VL_PROBE)}
    for n, s in sets["ew"].items():
        if s["op"] == "qk" and s.get("grid_w") == GW_BASE:
            out[("ew", n)] = {"gw": (GW_BASE, GW_PROBE), "ni": (NI_BASE, NI_PROBE)}
    return out


# ----------------------------------------------------------------------------- stream builds

def build_sets(out: Path, fam: Family, sets: dict[str, dict], vae: dict[str, dict], force: bool,
               jobs: int) -> None:
    """sets: the buckets' streams (the ones a head may set, so they get probe builds); vae:
    the VAE configuration's, built beside them."""
    from dit_gemm import check_shape  # noqa: E402  (imports IRON)

    probes = fam.slots(sets)
    sets = merged(sets, vae)
    gemm = sets["gemm"]
    bad = {n: why for n, s in gemm.items() if (why := check_shape(s["M"], s["K"], s["N"]))}
    if bad:
        raise SystemExit(f"unsupported GEMM shape(s): {bad}")
    marker = out / MARKERS["gemm"]
    marker.unlink(missing_ok=True)
    print(f"dit_gemm: {len(gemm)} streams -> {out}", flush=True)
    # the epilogue's activation is compiled into the set's core program: part of every stream's stamp
    # when it is not SwiGLU (the other families' stamps stay what they were)
    epi = {"epi_fn": fam.gemm_epi} if fam.gemm_epi else {}
    fine = {"fine": 1} if fam.gemm_fine else {}
    dirs = xk.build_many({n: ({"M": s["M"], "K": s["K"], "N": s["N"],
                               **({"layout": s["layout"]} if "layout" in s else {}), **epi, **fine},
                              {"DG_M": s["M"], "DG_K": s["K"], "DG_N": s["N"],
                               "DG_LAYOUT": json.dumps(s.get("layout", {})), "DG_EPI": fam.gemm_epi,
                               "DG_FINE": int(fam.gemm_fine)},
                              xk.DESIGN, out) for n, s in gemm.items()}, force, jobs)
    xk.assemble(out, dirs, marker, {"family": fam.name, "kernel": "dit_gemm", "streams": gemm})

    sys.path.insert(0, str(HERE / "designs" / "dit_fa"))
    from dit_fa import check_shape as fa_check  # noqa: E402

    fas = sets["fa"]
    bad = {n: why for n, s in fas.items()
           if (why := fa_check(s["L"], s["heads"], s["kv_heads"], s.get("lk"), window=s.get("window", 0)))}
    if bad:
        raise SystemExit(f"unsupported attention shape(s): {bad}")
    # a sliding window on any stream (ACE-Step's) makes the whole set DF_WIN, one core program: every
    # stream of it writes its window, 0 for none (its full and cross attention, the VAE's)
    win_set = any(s.get("window") for s in fas.values())
    fa_out = out / "fa"
    fa_out.mkdir(exist_ok=True)
    marker = fa_out / MARKERS["fa"]
    marker.unlink(missing_ok=True)
    keys = ("L", "heads", "kv_heads", "causal", "valid_len", "layout")

    # the VAE's streams of a vae_fa_exp_match family: a core program of their own (the VAE configuration's), so
    # they are left out of the set's one-xclbin check; the other streams' stamps and builds stay what they were
    matched = set(vae.get("fa", {})) if fam.vae_fa_exp_match else set()

    def fa_job(s, match=False):
        # a cross attention: "lk" key rows, and K / V buffers of their own row strides (layout
        # q_ld / k_ld / v_ld); a stream without them has the stamp and the build it always had
        lay = s["layout"]
        cross = ({"lk": s["lk"]} if s.get("lk") else {})
        # a DF_GAP set's streams (FLUX.3) carry their masked key range, [0, 0) for none: the
        # build flag is the whole set's (one core program), so every stream of it has one
        gap = {k: s[k] for k in ("gap_lo", "gap_hi") if k in s}
        # the head dimension is compiled in (DF_DFULL, the whole set's): part of the stamp when it is not 128 (the
        # other families' stamps stay what they were)
        dfull = {"dfull": fam.fa_dfull} if fam.fa_dfull != 128 else {}
        # a DF_WIN set's streams carry their window in the stamp, 0 for none (the other families'
        # stamps stay what they were)
        win = {"window": s.get("window", 0)} if win_set else {}
        exp_match = {"exp_match": 1} if match else {}
        return ({**{k: s[k] for k in keys}, **cross, **gap, **win, "exp_fix": fam.fa_exp_fix, "tau": xk.FA_TAU, **dfull,
                 **exp_match},
                {"DF_DFULL": fam.fa_dfull, "DF_EXP_MATCH": int(match),
                 "DF_LK": s.get("lk", 0), "DF_Q_LD": lay.get("q_ld", 0), "DF_K_LD": lay.get("k_ld", 0),
                 "DF_V_LD": lay.get("v_ld", 0), "DF_GAP": int(bool(gap)),
                 "DF_GAP_LO": gap.get("gap_lo", 0), "DF_GAP_HI": gap.get("gap_hi", 0),
                 "DF_WIN": int(win_set), "DF_WINDOW": s.get("window", 0)} |
                {"DF_L": s["L"], "DF_HEADS": s["heads"], "DF_KV_HEADS": s["kv_heads"],
                 "DF_CAUSAL": s["causal"], "DF_VALID_LEN": s["valid_len"], "DF_EXP_FIX": fam.fa_exp_fix,
                 "DF_TAU": xk.FA_TAU, "DF_QKV_LD": s["layout"].get("qkv_ld", 0),
                 "DF_K_COL": s["layout"].get("k_col", 0), "DF_V_COL": s["layout"].get("v_col", 0),
                 "DF_O_LD": s["layout"].get("o_ld", 0), "DF_O_COL": s["layout"].get("o_col", 0),
                 "DF_O_INTERLEAVE": s["layout"].get("o_interleave", 0)} |
                # Q's column offset where a stream has one (Stable Audio 3 Medium's second map); the others' build
                # environments stay what they were
                ({"DF_Q_COL": lay["q_col"]} if lay.get("q_col") else {}),
                xk.FA_DESIGN, fa_out)

    fa_jobs = {n: fa_job(s, n in matched) for n, s in fas.items()}
    fa_jobs |= {n + PROBE: fa_job(fas[n] | {FA_SLOT_KEY[slot]: probe for slot, (_, probe) in slots.items()})
                for (kset, n), slots in probes.items() if kset == "fa"}
    print(f"dit_fa: {len(fas)} streams and {len(fa_jobs) - len(fas)} probes -> {fa_out}", flush=True)
    dirs = xk.build_many(fa_jobs, force, jobs)
    xk.assemble(fa_out, dirs, marker, {"family": fam.name, "kernel": "dit_fa", "streams": fas}, own=matched)

    import os
    ew_el = fam.ew_el
    # dit_ew reads both when it is imported, here and in every stream's build
    os.environ["EW_EL"] = str(ew_el)
    os.environ["EW_ROPE"] = fam.ew_rope
    sys.path.insert(0, str(HERE / "designs" / "dit_ew"))
    from dit_ew import check_spec  # noqa: E402

    ews = sets["ew"]
    bad = {n: why for n, s in ews.items() if (why := check_spec(s))}
    if bad:
        raise SystemExit(f"unsupported dit_ew stream(s): {bad}")
    ew_out = out / "ew"
    ew_out.mkdir(exist_ok=True)
    marker = ew_out / MARKERS["ew"]
    marker.unlink(missing_ok=True)
    ew_jobs = dict(ews)
    for (kset, n), slots in probes.items():
        if kset == "ew":
            ew_jobs[n + PROBE] = ews[n] | {SLOT_KEY[slot]: probe for slot, (_, probe) in slots.items()}
    print(f"dit_ew: {len(ews)} streams and {len(ew_jobs) - len(ews)} probes -> {ew_out}", flush=True)
    # The image RoPE is compiled in, like the row element: both are part of a stream's stamp,
    # so two families' builds never pass for each other (klein's stamps stay what they were).
    rope = {"ew_rope": fam.ew_rope} if fam.ew_rope else {}
    dirs = xk.build_many({n: (s | {"ew_el": ew_el} | rope,
                              {"DE_SPEC": json.dumps(s), "EW_EL": str(ew_el), "EW_ROPE": fam.ew_rope},
                              xk.EW_DESIGN, ew_out) for n, s in ew_jobs.items()}, force, jobs)
    xk.assemble(ew_out, dirs, marker, {"family": fam.name, "kernel": "dit_ew", "row_element": ew_el,
                                       **({"rope": fam.ew_rope} if fam.ew_rope else {}), "streams": ews})
    xk.build_vae_sets(out, {k: v for k, v in vae.items() if k not in SETS}, fam.name, force, jobs, {})


# ----------------------------------------------------------------------------- heads

def split_slots(base: bytes, probe: bytes, slots: dict[str, tuple[int, int]], what: str):
    """A stream's control code as (tail, {slot: head}). A head is the write32 ops that write
    the slot's value, one per core; the tail everything else in order. Found by the words in
    which a probe build with other values differs."""
    a, b = np.frombuffer(base, np.uint32), np.frombuffer(probe, np.uint32)
    if a.size != b.size:
        raise SystemExit(f"{what}: the probe build differs in length")
    diff = np.nonzero(a != b)[0]
    ops = ce.txn_ops(base)
    first_dma = next(i for i, op in enumerate(ops) if op[0] != ce.TXN_WRITE32)
    heads, taken, claimed = {}, set(), 0
    for slot, (vb, vp) in slots.items():
        words = [int(w) for w in diff if a[w] == vb and b[w] == vp]
        claimed += len(words)
        at = {w * 4 for w in words}
        mine = [i for i, op in enumerate(ops) if any(op[1] <= x < op[1] + op[2] for x in at)]
        if not mine or len(mine) != len(words) or any(
                ops[i][0] != ce.TXN_WRITE32 or (w * 4 - ops[i][1]) != ce.WRITE32_VALUE
                for i, w in zip(mine, sorted(words))):
            raise SystemExit(f"{what}: slot {slot} is not the value of one write32 per word ({len(words)} words)")
        if mine[-1] >= first_dma:
            raise SystemExit(f"{what}: a write of slot {slot} comes after the first DMA op")
        heads[slot] = ce.txn(base, [ops[i] for i in mine])
        taken |= set(mine)
    if claimed != diff.size:
        raise SystemExit(f"{what}: {diff.size - claimed} differing words belong to no slot")
    return ce.txn(base, [op for i, op in enumerate(ops) if i not in taken]), heads


def head_with(head: bytes, value: int) -> bytes:
    words = np.frombuffer(head, np.uint32).copy()
    words[[(op[1] + ce.WRITE32_VALUE) // 4 for op in ce.txn_ops(head)]] = value
    return words.tobytes()


def head_shape(head: bytes) -> bytes:
    """A head with its value zeroed: equal for two streams whose heads write the same cores."""
    return head_with(head, 0)


def head_values(buckets: list[int], text_tokens: int, image_max: int = 0) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what an image in a bucket can need. An edit runs in the smallest
    bucket that holds its image and references, n (1 + r) rows: ni is an image's n of at most image_max
    tokens (0: no limit) for which some r >= 1 puts the rows in the bucket's range."""
    out = {"vl": {}, "gw": {}, "ni": {}}
    for T in buckets:
        # the smallest bucket takes every image below it too
        lo = 0 if T == min(buckets) else T - 512
        sizes = list(range(lo + STEP, T + 1, STEP))
        out["vl"][T] = list(range(1, text_tokens + 1)) + [text_tokens + t for t in sizes]
        out["gw"][T] = list(range(GRID_MIN, GRID_MAX + 1))
        most = min(T // 2, image_max) if image_max else T // 2
        out["ni"][T] = [0] + [n for n in range(STEP, most + 1, STEP) if T // n >= 2 and T // n * n > lo]
    return out


# ----------------------------------------------------------------------------- families

def klein_schedule(pl) -> dict:
    """The bucket's schedule as the engine replays it (export_bundle.py's, without a VAE).
    TF and DT depend on the image's token count and step count: the engine writes them."""
    buffers = dict(pl.buffers)

    def arg(ref):
        if ref[0] == "buf":
            _, n, o, nb = ref
            return [n, o, 0 if (o == 0 and nb == buffers[n]) else nb]
        if ref[0] == "w":
            return [f"w:{ref[1]}", 0, 0]
        raise ValueError(ref)

    return {"tokens": pl.tokens, "steps": pl.steps, "latent_channels": kp.LAT_CH, "buffers": buffers,
            "init": {"PARAMS": "params.bin"},
            "inputs": {"tokens": "XT", "token_row_elems": kp.TE_PAD, "latents": "LAT",
                       "timestep_features": "TF", "dt": "DT"},
            "ops": [[o["set"], o["stream"], [arg(r) for r in o["args"]], o["phase"]] for o in pl.ops]}


@dataclass(frozen=True)
class Family:
    """What the exporter needs to know about a model: everything else is the same build."""
    name: str
    streams: object               # buckets -> {set: {stream: spec}}
    slots: object                 # {set: {stream: spec}} -> {(set, stream): {slot: (base, probe)}}
    values: object                # buckets -> {slot: {bucket: [values]}}
    plan: object                  # a bucket's tokens -> its plan
    schedule: object              # a plan -> the schedule the engine replays
    text_tokens: int
    ew_el: int                    # dit_ew's row element (EW_EL)
    ew_rope: str = ""             # dit_ew's image RoPE (EW_ROPE; "": FLUX's)
    vae: int = 0                  # the tile size of a VAE configuration built here (0: none)
    vae_streams: object = None    # tile size -> {set: {stream: spec}}
    vae_schedule: str = ""        # the VAE schedule's file name (the model directory has it)
    # the VAE configuration is optional for a model directory (a decoder that also runs on the CPU): its streams are
    # not in the family's layout hash, flex_kernels.json's "vae" entry has one of its own
    vae_layout: bool = False
    layout: object = None        # {set: {stream: spec}} -> the hash a model directory carries
    gemm_epi: str = ""            # dit_gemm's epilogue activation (DG_EPI; "": SwiGLU), the whole set's
    gemm_fine: bool = False       # dit_gemm built DG_FINE (activations in two bfp16 terms, sums in fp32), the whole set's
    size_step: int = 16           # px: an image's sides are multiples of it (flex_kernels.json "size_step")
    fa_dfull: int = 128           # dit_fa's head dimension (DF_DFULL), the whole set's
    # dit_fa built DF_EXP_FIX (fa_dit.cc FA_EXP_FIX: the hardware exp2's linear mantissa corrected, rms 3e-3 for
    # its +3.8 %), the whole set's: Stable Audio 3 Medium's differential attention subtracts two softmaxes, whose
    # independent weight errors the plain exp2 leaves in the difference
    fa_exp_fix: int = 0
    # the VAE configuration's dit_fa streams built DF_EXP_MATCH (fa_dit.cc FA_EXP_MATCH: the FLUX.1 VAE's mid
    # attention, whose scores overflow exp2 otherwise). Not in the layout: the VAE has a core program of its own
    vae_fa_exp_match: bool = False
    # edit configurations e<N> (a family whose references have parts of their own: FLUX.3): streams
    # takes them as a second argument, edit_plan(N) is one's plan, edit_values(edits) {slot: {e<N>: values}}
    edit_plan: object = None
    edit_values: object = None
    # what flex_kernels.json says of the configuration e<N> beside its ELF and schedule (a family whose reference
    # rows are not N: Ideogram 4.6's "ref_rows", "ref_token_px", "max_refs")
    edit_info: object = None
    # the buckets and edit configurations the shipped kernel set is built for (the planner's DEFAULT_BUCKETS /
    # DEFAULT_EDITS, which its bundle exporter uses too): --buckets' and --edits' defaults
    buckets: tuple = ()
    edits: tuple = ()
    # an image's tokens at most when the buckets go past it (klein's: the larger ones hold an edit's references);
    # 0: the largest bucket
    image_tokens: int = 0


# klein's shipped buckets (beside its square sizes): images to 8192 tokens, the larger buckets an edit's references
# (1024 x 1024 with seven at 32768)
KLEIN_BUCKETS = tuple(range(1024, 32768 + 1, 512))
# an image's tokens at most (2 MP): the buckets past it hold an edit's references (flex_kernels.json "image_tokens")
KLEIN_IMAGE_TOKENS = 8192


def _klein() -> Family:
    return Family(FAMILY, bucket_streams, patched, lambda buckets: head_values(buckets, kp.L_TXT, KLEIN_IMAGE_TOKENS),
                  lambda tokens: kp.plan(0, tokens=tokens), klein_schedule, kp.L_TXT,
                  xk.FAMILIES[FAMILY]["hidden"], buckets=KLEIN_BUCKETS, image_tokens=KLEIN_IMAGE_TOKENS)


def _zimage() -> Family:
    import zimage_pipeline as zp

    def values(buckets):
        return zp.head_values(buckets, GRID_MIN, GRID_MAX)

    return Family(zp.FAMILY, zp.bucket_streams, zp.head_slots, values,
                  lambda tokens: zp.plan(tokens=tokens), zp.schedule, zp.L_CAP, zp.EL,
                  ew_rope=zp.EW_ENV["EW_ROPE"], vae=512, vae_streams=zp.vae_streams,
                  vae_schedule=f"schedule_{zp.plan_vae(512).key}.json", layout=xk.layout_hash,
                  vae_fa_exp_match=True, buckets=zp.DEFAULT_BUCKETS)


def _anima() -> Family:
    """Anima (Cosmos-Predict2 2B): anima_pipeline.py. Its text path runs on the CPU, so
    text_tokens is the context rows the cross attention reads (no text encoder streams)."""
    import anima_pipeline as ap

    def values(buckets):
        return ap.head_values(buckets, GRID_MIN, GRID_MAX)

    return Family(ap.FAMILY, ap.bucket_streams, ap.head_slots, values,
                  lambda tokens: ap.plan(tokens=tokens), ap.schedule, ap.L_CTX, ap.EL,
                  ew_rope=ap.EW_ENV["EW_ROPE"], vae=512, vae_streams=ap.vae_streams,
                  vae_schedule=f"schedule_{ap.plan_vae(512).key}.json", layout=xk.layout_hash,
                  buckets=ap.DEFAULT_BUCKETS)


def _flux3() -> Family:
    """FLUX.3 [klein] (flux3_pipeline.py): klein's single block in every block, its text encoder
    (Qwen3-VL's language model) on the NPU, dit_ew built EW_ROPE=flux3 and dit_fa with DF_GAP
    (every fa stream of the set, the VAE's too, carries gap_lo / gap_hi)."""
    import flux3_pipeline as fp

    def values(buckets):
        return fp.head_values(buckets, GRID_MIN, GRID_MAX)

    def edit_values(edits):
        return fp.edit_head_values(edits, GRID_MIN, GRID_MAX)

    def edit_info(K):
        # a configuration past the largest image holds more references: its image rows are fewer than its key's
        N, R = fp.edit_rows(K)
        return {"image_rows": N} if N != K else {}

    return Family(fp.FAMILY, fp.bucket_streams, fp.head_slots, values,
                  lambda tokens: fp.plan(tokens=tokens), fp.schedule, fp.L_TXT, fp.EL,
                  ew_rope=fp.EW_ENV["EW_ROPE"], vae=512, vae_streams=fp.vae_streams,
                  vae_schedule=f"schedule_{fp.plan_vae(512).key}.json", layout=xk.layout_hash,
                  edit_plan=fp.edit_plan, edit_values=edit_values, edit_info=edit_info,
                  buckets=fp.DEFAULT_BUCKETS, edits=fp.DEFAULT_EDITS)


def _krea2() -> Family:
    """Krea 2 Turbo (krea2_pipeline.py): hidden 6144 as two dit_ew elements (EW_ROPE=krea: gadd,
    sigmul, the two-element row norm, GELU, its RoPE), its text encoder (FLUX.3's Qwen3-VL) and text
    fusion on the NPU but for the layerwise attention (a host action in the schedule), dit_fa with
    DF_GAP (the image's padding rows between the image and the text), Anima's VAE."""
    import krea2_pipeline as k2

    def values(buckets):
        return k2.head_values(buckets, GRID_MIN, GRID_MAX)

    return Family(k2.FAMILY, k2.bucket_streams, k2.head_slots, values,
                  lambda tokens: k2.plan(tokens=tokens), k2.schedule, k2.L_TXT, k2.EL,
                  ew_rope=k2.EW_ENV["EW_ROPE"], vae=512, vae_streams=k2.vae_streams,
                  vae_schedule=f"schedule_{k2.plan_vae(512).key}.json", layout=xk.layout_hash,
                  buckets=k2.DEFAULT_BUCKETS)


def _moss() -> Family:
    """MOSS-Image (moss_pipeline.py): 42 single-stream blocks at 3072, its text encoder on the CPU (no text
    streams), dit_ew built EW_ROPE=moss (its RoPE, the shifted RMSNorm), dit_gemm's epilogue situ (DG_EPI),
    dit_fa with DF_GAP (the text window's padding rows), FLUX.3's VAE (FLUX.2's)."""
    import moss_pipeline as mp

    def values(buckets):
        return mp.head_values(buckets, GRID_MIN, GRID_MAX)

    def edit_values(edits):
        return mp.edit_head_values(edits, GRID_MIN, GRID_MAX)

    def edit_info(K):
        # a configuration past the largest image holds more references: its image rows are fewer than its key's
        N, R = mp.edit_rows(K)
        return ({"image_rows": N} if N != K else {}) | {"max_refs": mp.MAX_REFS}

    return Family(mp.FAMILY, mp.bucket_streams, mp.head_slots, values,
                  lambda tokens: mp.plan(tokens=tokens), mp.schedule, mp.L_TXT, mp.EL,
                  ew_rope=mp.EW_ENV["EW_ROPE"], vae=512, vae_streams=mp.vae_streams,
                  vae_schedule=f"schedule_{mp.plan_vae(512).key}.json", layout=xk.layout_hash,
                  gemm_epi=mp.GEMM_EPI, edit_plan=mp.edit_plan, edit_values=edit_values, edit_info=edit_info,
                  buckets=mp.DEFAULT_BUCKETS, edits=mp.DEFAULT_EDITS)


def _qwen21() -> Family:
    """Qwen-Image 2.1 Turbo (qwen21_pipeline.py): 32 single-stream blocks at 4096, its text encoder (Qwen3-VL-8B's
    language model) and the text's pass through the blocks on the NPU, dit_ew built EW_EL=4096 EW_ROPE=qwen21,
    dit_fa with DF_GAP (the step attention's keys skip the text window's padding), its own VAE (qwen21_vae.py);
    sizes in multiples of 32 px. Edit configurations e<N + r> (qwen21_pipeline.py EDIT_NOTES): the text pass with
    the pictures' vision rows, the prefix of text and references through the blocks once, the steps."""
    import qwen21_pipeline as qp

    def values(buckets):
        return qp.head_values(buckets, GRID_MIN, GRID_MAX)

    def edit_values(edits):
        return qp.edit_head_values(edits, GRID_MIN, GRID_MAX)

    return Family(qp.FAMILY, qp.bucket_streams, qp.head_slots, values,
                  lambda tokens: qp.plan(tokens=tokens), qp.schedule, qp.L_TXT, qp.EL,
                  ew_rope=qp.EW_ENV["EW_ROPE"], vae=512, vae_streams=qp.vae_streams,
                  vae_schedule=f"schedule_{qp.plan_vae(512).key}.json", layout=xk.layout_hash,
                  size_step=qp.SIZE_STEP, edit_plan=qp.edit_plan, edit_values=edit_values, edit_info=qp.edit_info,
                  buckets=qp.DEFAULT_BUCKETS, edits=qp.DEFAULT_EDITS)


def _ideogram() -> Family:
    """Ideogram 4.6 with TurboTime (ideogram_pipeline.py): 34 single-stream blocks at 4608 = 18 heads of 256, its text
    path on the CPU (no text streams), dit_ew built EW_EL=2304 EW_ROPE=ideogram (a row is two elements), dit_fa at head
    dim 256 with DF_GAP (the whole set: DF_DFULL), FLUX.2's VAE with Ideogram's BatchNorm (attention as 2 heads of 256)."""
    import ideogram_pipeline as ip

    def values(buckets):
        return ip.head_values(buckets, GRID_MIN, GRID_MAX)

    def edit_values(edits):
        return ip.edit_head_values(edits, GRID_MIN, GRID_MAX)

    def edit_info(tokens):
        return {"ref_rows": ip.ref_rows(tokens), "ref_token_px": ip.REF_PX, "max_refs": ip.MAX_REFS}

    return Family(ip.FAMILY, ip.bucket_streams, ip.head_slots, values,
                  lambda tokens: ip.plan(tokens=tokens), ip.schedule, ip.L_TXT, ip.EL,
                  ew_rope=ip.EW_ENV["EW_ROPE"], vae=512, vae_streams=ip.vae_streams,
                  vae_schedule=f"schedule_{ip.plan_vae(512).key}.json", layout=xk.layout_hash,
                  size_step=ip.SIZE_STEP, fa_dfull=ip.FA_HD,
                  edit_plan=lambda tokens: ip.plan(tokens=tokens, refs=ip.ref_rows(tokens)),
                  edit_values=edit_values, edit_info=edit_info, buckets=ip.DEFAULT_BUCKETS, edits=ip.DEFAULT_EDITS)


def _acestep() -> Family:
    """ACE-Step 1.5 turbo (acestep_pipeline.py): text to music, 24 blocks at 2048 over a song's tokens (two latent
    frames each), its condition (Qwen3-Embedding, the lyric and timbre encoders) and its decoder (Oobleck) on the CPU,
    dit_ew built EW_EL=2048 EW_ROPE=acestep, dit_fa's key window on the sliding blocks and the cross attention's keys
    (the condition's rows); no VAE configuration. A bucket is a song's tokens, 12.5 a second."""
    import acestep_pipeline as asp

    return Family(asp.FAMILY, asp.bucket_streams, asp.head_slots, asp.head_values,
                  lambda tokens: asp.plan(tokens=tokens), asp.schedule, asp.C_ROWS, asp.EL,
                  ew_rope=asp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=asp.DEFAULT_BUCKETS)


def _stableaudio() -> Family:
    """Stable Audio 3 Small (stableaudio_pipeline.py; music and SFX share the network): text to audio, 20 blocks at 1024
    over a song's latent frames (10.8 a second) and 64 memory tokens, its condition (T5Gemma, the seconds embedder and
    to_cond_embed) and its autoencoder on the CPU, dit_ew built EW_EL=1024 EW_ROPE=acestep (four parameter elements),
    dit_fa with DF_GAP (the self attention's keys skip the padding rows between the frames and the memory tokens); no
    VAE configuration. Its weights are packed by the engine from audio.cpp's GGUF (sa3_pack.hpp)."""
    import stableaudio_pipeline as sap

    return Family(sap.FAMILY, sap.bucket_streams, sap.head_slots, sap.head_values,
                  lambda tokens: sap.plan(tokens=tokens), sap.schedule, sap.C_ROWS, sap.EL,
                  ew_rope=sap.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=sap.DEFAULT_BUCKETS)


def _stableaudio_medium() -> Family:
    """Stable Audio 3 Medium (stableaudio_medium_pipeline.py: stableaudio_pipeline.py at 24 blocks of 1536 = 24 heads of
    64, MLP 6144): Small's plan with the differential attention as two dit_fa streams a attention (the second with Q at
    a column of its own, DF_Q_COL) into [o | o'] and to_out over both ([W; -W]); dit_ew built EW_EL=1536
    EW_ROPE=acestep (three parameter elements)."""
    import stableaudio_medium_pipeline as smp

    return Family(smp.FAMILY, smp.bucket_streams, smp.head_slots, smp.head_values,
                  lambda tokens: smp.plan(tokens=tokens), smp.schedule, smp.C_ROWS, smp.EL,
                  ew_rope=smp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=smp.DEFAULT_BUCKETS, fa_exp_fix=1)


def _speech() -> Family:
    """The masked-token speech generators (speech_pipeline.py): OmniVoice (28 bidirectional Qwen3 layers at 1024) and
    Reverb TTS (24, padded to OmniVoice's heads and MLP) on one set, two sequences packed in a bucket's rows (the
    guidance row, or Reverb's prefix and target) with two attention ops a layer on views the engine shifts per request;
    dit_ew built EW_EL=1024 EW_ROPE=acestep (four parameter elements), no VAE configuration. The embeddings, the audio
    heads, the sampling and the codec are the CPU's; the weights are packed by the engine from audio.cpp's GGUF
    (speech_pack.cpp)."""
    import speech_pipeline as spp

    return Family(spp.FAMILY, spp.bucket_streams, spp.head_slots, spp.head_values, spp.plan, spp.schedule, 0, spp.EL,
                  ew_rope=spp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=spp.DEFAULT_BUCKETS)


def _yue2() -> Family:
    """YuE2 3B's acoustic flow, the NAR (yue2_pipeline.py): 28 bidirectional Qwen3 layers at 2048 (ACE-Step's block sizes)
    over a song's frames, whose attention also sees the AR's context (keys and values of up to 2 M + 1536 rows, a KV
    buffer a layer that the host fills once per song); dit_ew built EW_EL=2048 EW_ROPE=acestep, no VAE configuration.
    The language model, the flow's sampling and the projections in and out are the CPU's; the weights are packed by the
    engine from audio.cpp's GGUF (music_yue2_npu.cpp)."""
    import yue2_pipeline as yp

    return Family(yp.FAMILY, yp.bucket_streams, yp.head_slots, yp.head_values, yp.plan, yp.schedule, 0, yp.EL,
                  ew_rope=yp.EW_ENV["EW_ROPE"], gemm_epi=yp.GEMM_EPI, gemm_fine=yp.GEMM_FINE, layout=xk.layout_hash,
                  buckets=yp.DEFAULT_BUCKETS)


def _heartmula() -> Family:
    """The flow transformer of HeartMuLa's codec (heartmula_pipeline.py): 24 bidirectional blocks at 1536 = 24 heads of 64 in
    slots of 128, then 6 at 3072 = 24 heads of 128, over two sequences of 744 frames in one bucket of 1536 rows (an attention
    op a sequence, no runtime parameters); dit_gemm built DG_EPI=silu DG_FINE=1, both widths on one dit_ew built EW_EL=3072
    EW_ROPE=heartmula, no VAE configuration. The language model, the flow's sampling, its projections and the scalar decoder
    are the CPU's; the weights are packed by the engine from audio.cpp's GGUF (music_heartmula_npu.cpp)."""
    import heartmula_pipeline as hm

    return Family(hm.FAMILY, hm.bucket_streams, hm.head_slots, hm.head_values, hm.plan, hm.schedule, 0, hm.EL,
                  ew_rope=hm.EW_ENV["EW_ROPE"], gemm_epi=hm.GEMM_EPI, gemm_fine=hm.GEMM_FINE, layout=xk.layout_hash,
                  buckets=hm.DEFAULT_BUCKETS)


def _acemusic_dit() -> Family:
    """The GEMMs of ACE Music V1 Flash's flow transformer (acemusic_dit_pipeline.py): 24 layers at 2048 (MLP 6144) whose token
    mixers (a Gated DeltaNet, a gated attention) are the CPU's; one bucket holds the streams of every row count up to 3584, and
    a placeholder fa and ew stream; dit_gemm built DG_EPI=silu DG_FINE=1, dit_ew EW_EL=1024 EW_ROPE=asr, no VAE
    configuration. Its weights are packed by the engine from audio.cpp's GGUF (music_acemusic_dit_npu.cpp)."""
    import acemusic_dit_pipeline as ad

    return Family(ad.FAMILY, ad.bucket_streams, ad.head_slots, ad.head_values, ad.plan, ad.schedule, 0, ad.EW_EL,
                  ew_rope=ad.EW_ENV["EW_ROPE"], gemm_epi=ad.GEMM_EPI, gemm_fine=ad.GEMM_FINE, layout=xk.layout_hash,
                  buckets=ad.DEFAULT_BUCKETS)


def _whisper() -> Family:
    """The Whisper-architecture speech recognizers' encoder (whisper_pipeline.py): 32 layers at 1280 = 20 heads of 64
    in slots of 128 over a 30 s window's 1500 positions (one bucket of 1536 rows), dit_ew built EW_EL=1280
    EW_ROPE=asr (LayerNorm with its weight and bias as given, exact GELU), no VAE configuration. The mel front end,
    the convolution stem and the decoder are the CPU's; the weights are packed by the engine from audio.cpp's GGUF
    (asr_npu.cpp)."""
    import whisper_pipeline as wp

    return Family(wp.FAMILY, wp.bucket_streams, wp.head_slots, wp.head_values, wp.plan, wp.schedule, 0, wp.EL,
                  ew_rope=wp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=wp.DEFAULT_BUCKETS)


def _whisper_medium() -> Family:
    """Whisper medium's encoder (whisper_medium_pipeline.py: whisper_pipeline.py at 24 layers of 1024 = 16 heads of 64,
    MLP 4096), dit_ew built EW_EL=1024 EW_ROPE=asr; the rest as _whisper's."""
    import whisper_medium_pipeline as wm

    return Family(wm.FAMILY, wm.bucket_streams, wm.head_slots, wm.head_values, wm.plan, wm.schedule, 0, wm.EL,
                  ew_rope=wm.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=wm.DEFAULT_BUCKETS)


def _granite() -> Family:
    """Granite Speech 5.0 TurboCTC's encoder GEMMs (granite_pipeline.py): one GEMM a program at 512, 1024 and 1536 rows,
    and a placeholder fa and ew stream each (a configuration holds the three sets); the host runs the rest, the attention
    with its relative positions included; dit_ew built EW_EL=1024 EW_ROPE=asr, no VAE configuration. The weights are
    packed by the engine from audio.cpp's GGUF (asr_npu.cpp)."""
    import granite_pipeline as gp

    return Family(gp.FAMILY, gp.bucket_streams, gp.head_slots, gp.head_values, gp.plan, gp.schedule, 0, gp.D,
                  ew_rope=gp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=gp.DEFAULT_BUCKETS)


def _conformer(family: str):
    """A Conformer speech recognizer's GEMMs (conformer_pipeline.py: Cohere Transcribe 2.0 Nano, the FastConformer
    models): granite_pipeline.py's scheme, one GEMM a program at the family's row counts, a placeholder fa and ew stream;
    the host runs the rest. The weights are packed by the engine from audio.cpp's GGUF (asr_npu.cpp's slot GEMMs)."""
    def make() -> Family:
        import conformer_pipeline as cp

        return Family(family, lambda b: cp.bucket_streams(family, b), cp.head_slots, cp.head_values,
                      lambda tokens=None: cp.plan(family, tokens), lambda pl: cp.schedule(family, pl), 0, cp.EL,
                      ew_rope=cp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=(cp.spec(family)["bucket"],))
    return make


def _acestep_xl() -> Family:
    """ACE-Step 1.5 XL turbo (acestep_xl_pipeline.py: acestep_pipeline.py at XL's sizes): 32 blocks at 2560 (rows of
    3072 for dit_gemm), 32 query heads, MLP 9728 padded to 10240; dit_ew built EW_EL=2560 EW_ROPE=acestep."""
    import acestep_xl_pipeline as axp

    return Family(axp.FAMILY, axp.bucket_streams, axp.head_slots, axp.head_values,
                  lambda tokens: axp.plan(tokens=tokens), axp.schedule, axp.C_ROWS, axp.EL,
                  ew_rope=axp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=axp.DEFAULT_BUCKETS)


def _h3() -> Family:
    """MiniMax-H3-Image (h3_pipeline.py): 50 single-stream blocks at 5376 = 56 heads of 128 (q / k in 63 head slots),
    6 fixed steps with a head each; its text path and VAE on the CPU (no text streams, no VAE configuration), dit_ew
    built EW_EL=2688 EW_ROPE=h3 (a row is two elements), dit_fa at head dim 128 with DF_GAP (the text window's padding
    keys); sizes in multiples of 32 px (a token is 32 x 32 px)."""
    import h3_pipeline as hp

    def values(buckets):
        return hp.head_values(buckets, GRID_MIN, GRID_MAX)

    return Family(hp.FAMILY, hp.bucket_streams, hp.head_slots, values,
                  lambda tokens: hp.plan(tokens=tokens), hp.schedule, hp.L_TXT, hp.EL,
                  ew_rope=hp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, size_step=hp.SIZE_STEP,
                  buckets=hp.DEFAULT_BUCKETS)


def _ltx25() -> Family:
    """LTX-2.5, distilled (ltx25_pipeline.py), its video stream: 48 blocks at 4096 = 32 heads of 128 over a video's
    tokens (latent frames x H / 32 x W / 32), 8 fixed steps; its text path and video decoder on the CPU (no text streams,
    no VAE configuration), dit_ew built EW_EL=2048 EW_ROPE=ltx (a row is two elements; the RoPE from the per-token table
    the host writes), dit_fa at head dim 128 (the self attention's valid length a head; the cross attention's 1024
    context rows fixed); sizes in multiples of 32 px."""
    import ltx25_pipeline as lp

    return Family(lp.FAMILY, lp.bucket_streams, lp.head_slots, lp.head_values,
                  lambda tokens: lp.plan(tokens=tokens), lp.schedule, lp.L_TXT, lp.EL,
                  ew_rope=lp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, size_step=lp.SIZE_STEP,
                  buckets=lp.DEFAULT_BUCKETS)


def _mosssfx() -> Family:
    """MOSS-SoundEffect v2 (mosssfx_pipeline.py): Wan 2.1's 1.3B DiT over audio latents, 30 blocks at 1536 = 12 heads of 128
    over the fixed 30 s canvas (1500 frames, one bucket of 1536 rows), its text path (Qwen3-1.7B, text_embedding) and DAC
    decoder on the CPU (no text streams, no VAE configuration), dit_ew built EW_EL=768 EW_ROPE=wan (LTX-2.5's two-element
    ops at a row of 1536), dit_fa at head dim 128 (the self attention's valid length built in, no heads). Its weights are
    packed by the engine from audio.cpp's GGUF (mosssfx_pack.hpp)."""
    import mosssfx_pipeline as mp

    return Family(mp.FAMILY, mp.bucket_streams, mp.head_slots, mp.head_values,
                  lambda tokens: mp.plan(tokens=tokens), mp.schedule, mp.L_TXT, mp.EL,
                  ew_rope=mp.EW_ENV["EW_ROPE"], layout=xk.layout_hash, buckets=mp.DEFAULT_BUCKETS)


def _h3v() -> Family:
    """MiniMax-H3 video with sound (h3v_pipeline.py): H3-Image's 50 blocks over [text 1024 | audio segment | video] rows
    with three modulation tags, 4 steps (a turbo LoRA merged at export); its text path and both decoders on the CPU (no
    text streams), dit_ew built EW_EL=2688 EW_ROPE=h3v (the qk run's request element holds the
    video's grid and frames and the audio rows), dit_fa at head dim 128 with DF_GAP (the text window's and the audio
    segment's padding keys, one range whose end is the preset's). A bucket is a preset's joint rows
    (h3v_pipeline.PRESETS: frames and video rows); sizes in multiples of 32 px. Its VAE configuration is the video
    decoder's 36 blocks on the same kernels (h3v_vae_pipeline.py), optional for a model directory: the decoder runs on
    the CPU where the directory has no schedule for it."""
    import h3v_pipeline as hv
    import h3v_vae_pipeline as vp

    def values(buckets):
        return hv.head_values(buckets, GRID_MIN, GRID_MAX)

    return Family(hv.FAMILY, hv.bucket_streams, hv.head_slots, values,
                  lambda tokens: hv.plan(tokens=tokens), hv.schedule, hv.L_TXT, hv.EL,
                  ew_rope=hv.EW_ENV["EW_ROPE"], layout=xk.layout_hash, size_step=hv.SIZE_STEP,
                  vae=vp.R, vae_streams=vp.vae_streams, vae_schedule=f"schedule_{vp.plan().key}.json",
                  vae_layout=True, buckets=hv.DEFAULT_BUCKETS)


FAMILIES = {FAMILY: _klein, "Z-Image-Turbo-NPU2": _zimage, "Anima-Turbo-NPU2": _anima,
            "FLUX.3-image-klein-NPU2": _flux3, "Krea-2-Turbo-NPU2": _krea2, "MOSS-Image-Turbo-NPU2": _moss,
            "Qwen-Image-2.1-Turbo-NPU2": _qwen21, "Ideogram-4.6-TurboTime-NPU2": _ideogram,
            "ACE-Step-1.5-Turbo-NPU2": _acestep, "ACE-Step-1.5-XL-Turbo-NPU2": _acestep_xl,
            "StableAudio-3-Small-NPU2": _stableaudio, "StableAudio-3-Medium-NPU2": _stableaudio_medium,
            "OmniVoice-NPU2": _speech, "YuE2-NPU2": _yue2, "HeartMuLa-NPU2": _heartmula, "Whisper-NPU2": _whisper,
            "ACEMusic-DiT-NPU2": _acemusic_dit,
            "Granite-NPU2": _granite, "Cohere2-Nano-NPU2": _conformer("Cohere2-Nano-NPU2"),
            "Whisper-Medium-NPU2": _whisper_medium, "Parakeet-TDT-NPU2": _conformer("Parakeet-TDT-NPU2"),
            "Canary-180M-NPU2": _conformer("Canary-180M-NPU2"), "Cohere-Transcribe-NPU2": _conformer("Cohere-Transcribe-NPU2"),
            "MiniMax-H3-Image-NPU2": _h3, "LTX-2.5-Distilled-NPU2": _ltx25, "MiniMax-H3-Video-NPU2": _h3v,
            "MOSS-SoundEffect-v2-NPU2": _mosssfx}


def merged(sets: dict[str, dict], vae: dict[str, dict]) -> dict[str, dict]:
    """The buckets' streams and the VAE configuration's, set by set (the gemm and fa sets
    hold streams of both)."""
    out = {s: dict(v) for s, v in sets.items()}
    for s, v in vae.items():
        out.setdefault(s, {}).update(v)
    return out


# ----------------------------------------------------------------------------- ELFs

def compose(out: Path, buckets: list[int], fam: Family, sets: dict[str, dict], vae: dict[str, dict],
            jobs: int, edits: list[int] = (), bucket_configs: bool = True) -> dict:
    t0 = time.time()
    probes = fam.slots(sets)
    streams = {s: list(v) for s, v in merged(sets, vae).items()}
    prjs = {(s, n): out / xk.SET_DIRS[s] / "build" / n / "final.prj" for s, ns in streams.items() for n in ns}
    prjs |= {(s, n + PROBE): out / xk.SET_DIRS[s] / "build" / (n + PROBE) / "final.prj" for (s, n) in probes}
    for k, p in prjs.items():
        if not (p / "aie.mlir").is_file():
            raise SystemExit(f"{p / 'aie.mlir'} is missing: build stream {k[1]} of set {k[0]}")
    work = out / "elf_build"
    names = list(SETS)

    def config_text(set_names, first):
        """A configuration build's module and objects: every named set's device (with one of
        its streams) and main's cfg kernels, so all PDIs are under one numbering."""
        text = ce.module_text([ce.device_text(prjs[(s, first[s])], s, first[s]) for s in set_names], set_names)
        return text, list({o.name: o for s in set_names for o in ce._objs(prjs[(s, first[s])])}.values())

    cfg_text, cfg_objs = config_text(names, {s: streams[s][0] for s in names})
    vae_names = [s for s in VAE_SETS if vae.get(s)]
    if vae_names:
        vae_text, vae_objs = config_text(vae_names, {s: next(iter(vae[s])) for s in vae_names})

    def one(key):
        s, n = key
        return key, ce._aiecc(work / s / n, ce.module_text([ce.device_text(prjs[key], s, n)], [s]),
                              ce._objs(prjs[key]))

    print(f"compose: {len(prjs)} streams in {len(streams)} sets, {jobs} builds at a time -> {work}", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        cfg_f = ex.submit(ce._aiecc, work / "_config", cfg_text, cfg_objs)
        vae_f = ex.submit(ce._aiecc, work / "_config_vae", vae_text, vae_objs) if vae_names else None
        built = dict(ex.map(one, prjs))
        cfg_prj = cfg_f.result()
        vae_prj = vae_f.result() if vae_f else None
    print(f"  built in {time.time() - t0:.0f} s", flush=True)

    def write(f: Path, data: bytes) -> Path:
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.is_file() or f.read_bytes() != data:
            f.write_bytes(data)
        return f

    def configuration(prj: Path, set_names, cfg_dir: str):
        """(PDIs, main's arguments, main's cfg kernels) of a configuration build; each set's
        cfg kernel in its two variants (compose_elf.cfg_variants)."""
        cfg = json.loads((prj / "full_elf_config.json").read_text())
        main = {k["name"]: k for k in cfg["xrt-kernels"]}["main"]
        pdis = main["PDIs"]
        empties = tuple(sorted(p["id"] for p in pdis if Path(p["PDI_file"]).stem.startswith("empty")))
        if len(empties) != 2:
            raise SystemExit(f"the configuration build has {len(empties)} empty devices, expected 2")
        inst = []
        for s in set_names:
            a, b = ce.cfg_variants((prj / f"npu_insts_full_elf_main_cfg_{s}.bin").read_bytes(), empties)
            for name, code in ((f"cfg_{s}_a", a), (f"cfg_{s}_b", b)):
                inst.append({"TXN_ctrl_code_file": str(write(work / cfg_dir / f"{name}.bin", code).resolve()),
                             "id": name})
        return pdis, main["arguments"], inst

    pdis, main_args, cfg_inst = configuration(cfg_prj, names, "cfg")

    def ctrl(key) -> Path:
        s, n = key
        f = built[key] / f"npu_insts_full_elf_{s}_{n}.bin"
        if not f.is_file():
            raise SystemExit(f"{f} is missing")
        return f

    def link(key: str, kernels: list[dict]) -> Path:
        """The ELF of a configuration from its kernels (aiecc's own last step)."""
        cfg_json = work / f"full_elf_config_{key}.json"
        cfg_json.write_text(json.dumps({"xrt-kernels": kernels}, indent=2))
        elf = out / f"flex_{key}.elf"
        tmp = out / (elf.name + ".tmp")
        r = subprocess.run(["aiebu-asm", "-t", "aie2_config", "-j", str(cfg_json), "-o", str(tmp)],
                           capture_output=True, text=True)
        if r.returncode or not tmp.is_file():
            raise SystemExit(f"aiebu-asm failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        tmp.replace(elf)
        return elf

    def arguments(s, used):
        n_args = max(ce.arg_count(prjs[(s, n)]) for n in used)
        return [{"name": f"arg_{i}", "offset": hex(8 * i), "type": "char *"} for i in range(n_args)]

    # tails and heads of the streams a head sets; a slot's head is one per set
    tails, shapes, needs = {}, {}, {}
    for (s, n), slots in probes.items():
        tail, heads = split_slots(ctrl((s, n)).read_bytes(), ctrl((s, n + PROBE)).read_bytes(), slots,
                                  f"{s}:{n}")
        tails[(s, n)] = write(work / "tail" / s / f"{n}.bin", tail)
        needs[n] = list(slots)
        for slot, head in heads.items():
            shape = head_shape(head)
            if shapes.setdefault((s, slot), shape) != shape:
                raise SystemExit(f"{s}:{n}: its {slot} head writes other words than another stream's")
    slot_set = {slot: s for (s, slot) in shapes}
    values = fam.values(buckets)

    manifest = {"format": FORMAT, "family": fam.name, "sets": names, "token_step": STEP, "size_step": fam.size_step,
                "text_tokens": fam.text_tokens, "grid_max": GRID_MAX,
                **({"image_tokens": fam.image_tokens} if fam.image_tokens and fam.image_tokens < max(buckets) else {}),
                "buckets": {},
                "cfg": {s: [f"main:cfg_{s}_a", f"main:cfg_{s}_b"] for s in names},
                "heads": {slot: f"{slot_set[slot]}:{slot}{{n}}" for slot in slot_set},
                "needs": needs}
    def link_config(key: str, pl, vals: dict) -> dict:
        """A configuration's ELF and schedule (a bucket's, or an edit's); vals: {slot: [values]}."""
        used = {s: [] for s in names}
        for o in pl.ops:
            if o["stream"] not in used[o["set"]]:
                used[o["set"]].append(o["stream"])
        missing = [f"{s}:{n}" for s, ns in used.items() for n in ns if n not in streams[s]]
        if missing:
            raise SystemExit(f"{key} runs streams that were not built: {missing}")
        out_kernels = [{"name": "main", "PDIs": pdis, "arguments": main_args, "instance": cfg_inst}]
        for s in names:
            inst = [{"TXN_ctrl_code_file": str((tails.get((s, n)) or ctrl((s, n))).resolve()), "id": n}
                    for n in used[s]]
            for slot, vs in vals.items():
                if slot_set.get(slot) != s:
                    continue
                for v in vs:
                    f = write(work / "head" / s / f"{slot}{v}.bin", head_with(shapes[(s, slot)], v))
                    inst.append({"TXN_ctrl_code_file": str(f.resolve()), "id": f"{slot}{v}"})
            out_kernels.append({"name": s, "PDIs": pdis, "arguments": arguments(s, used[s]), "instance": inst})
        elf = link(key, out_kernels)
        schedule = write_schedule(out, fam, pl)
        print(f"  {elf} ({elf.stat().st_size / 2**20:.1f} MiB), {schedule}", flush=True)
        # the hash tells an installer that a rebuilt ELF of the same size is another file
        return {"elf": elf.name, "schedule": schedule, "sha256": hashlib.sha256(elf.read_bytes()).hexdigest()}

    for T in buckets if bucket_configs else ():
        manifest["buckets"][str(T)] = link_config(kp.bucket_key(T), fam.plan(T),
                                                  {slot: vs[T] for slot, vs in values.items() if T in vs})
    if edits:
        evalues = fam.edit_values(edits)
        manifest["edits"] = {str(N): link_config(f"e{N}", fam.edit_plan(N),
                                                 {slot: vs[f"e{N}"] for slot, vs in evalues.items()})
                             | (fam.edit_info(N) if fam.edit_info else {})
                             for N in edits}
    if vae_names:
        # the VAE's own configuration: its sets under their own PDI numbering, no heads
        vpdis, vargs, vinst = configuration(vae_prj, vae_names, "cfg_vae")
        kernels = [{"name": "main", "PDIs": vpdis, "arguments": vargs, "instance": vinst}]
        for s in vae_names:
            inst = [{"TXN_ctrl_code_file": str(ctrl((s, n)).resolve()), "id": n} for n in vae[s]]
            kernels.append({"name": s, "PDIs": vpdis, "arguments": arguments(s, list(vae[s])), "instance": inst})
        elf = link(f"vae{fam.vae}", kernels)
        manifest["vae"] = {"R": fam.vae, "elf": elf.name, "schedule": fam.vae_schedule,
                           "sha256": hashlib.sha256(elf.read_bytes()).hexdigest(), "sets": vae_names,
                           "cfg": {s: [f"main:cfg_{s}_a", f"main:cfg_{s}_b"] for s in vae_names}}
        print(f"  {elf} ({elf.stat().st_size / 2**20:.1f} MiB)", flush=True)
    if fam.ew_rope:
        manifest["ew"] = {"EW_EL": str(fam.ew_el), "EW_ROPE": fam.ew_rope}
    if fam.gemm_epi or fam.gemm_fine:
        manifest["gemm"] = {**({"DG_EPI": fam.gemm_epi} if fam.gemm_epi else {}), **({"DG_FINE": 1} if fam.gemm_fine else {})}
    if fam.layout:
        # the text-to-image streams' (a model directory's layout): edit configurations add streams, not change them
        # (an --edits-only build has no VAE streams of its own: the family's, as the base set has them)
        lvae = fam.vae_streams(fam.vae) if fam.vae and not bucket_configs else vae
        manifest["layout"] = fam.layout(merged(fam.streams(buckets) if edits else sets,
                                               {} if fam.vae_layout else lvae))
        if fam.vae_layout and vae_names:
            manifest["vae"]["layout"] = fam.layout(vae)
    return manifest


def write_schedule(out: Path, fam: Family, pl) -> str:
    name = f"schedule_{pl.key}.json"
    (out / name).write_text(json.dumps(fam.schedule(pl)), encoding="utf-8")
    return name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family", default=FAMILY, choices=sorted(FAMILIES))
    ap.add_argument("--buckets", default=None,
                    help="image token counts, multiples of 512, e.g. 2560,3072 (default: the family's shipped set, "
                         "its planner's DEFAULT_BUCKETS)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="compose from the streams already built")
    ap.add_argument("--edits", default=None,
                    help="edit configurations e<N> (image tokens, each a bucket), e.g. 1024; \"\" for none "
                         "(default: the family's shipped set, its planner's DEFAULT_EDITS)")
    ap.add_argument("--edits-only", action="store_true",
                    help="build and compose the edit configurations only, and write --base-set's manifest with them "
                         "added (copy the base set's files beside them)")
    ap.add_argument("--base-set", default=None, help="with --edits-only: the built kernel set the edits are added to")
    a = ap.parse_args()
    fam = FAMILIES[a.family]()
    buckets = sorted({int(b) for b in a.buckets.split(",")} if a.buckets is not None else set(fam.buckets))
    if not buckets or any(b <= 0 or b % 512 for b in buckets):
        raise SystemExit("a bucket is a positive multiple of 512 image tokens")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)
    edits = sorted({int(b) for b in a.edits.split(",") if b} if a.edits is not None else set(fam.edits))
    if edits and not fam.edit_plan:
        raise SystemExit(f"{fam.name} has no edit configurations")
    sets = fam.streams(buckets, edits) if edits else fam.streams(buckets)
    vae = fam.vae_streams(fam.vae) if fam.vae else {}
    base = None
    if a.edits_only:
        # the edit configurations alone, added to a built kernel set (--base-set) whose bucket and VAE configurations
        # stay the files they are: only the streams the edits run are built (their own core programs: an edit's ELF
        # holds its sets' PDIs, so a design changed since the base set was built touches no configuration of it)
        if not edits or not a.base_set:
            raise SystemExit("--edits-only needs --edits and --base-set")
        base = json.loads((Path(a.base_set) / MANIFEST).read_text(encoding="utf-8"))
        used = {s: set() for s in sets}
        for K in edits:
            for o in fam.edit_plan(K).ops:
                used[o["set"]].add(o["stream"])
        sets = {s: {n: sp for n, sp in v.items() if n in used[s]} for s, v in sets.items()}
        vae = {}
    if not a.no_build:
        build_sets(out, fam, sets, vae, a.force, a.jobs)
    manifest = compose(out, buckets, fam, sets, vae, a.jobs, edits, bucket_configs=base is None)
    if base is not None:
        manifest = merge_edits(base, manifest)
    (out / MANIFEST).write_text(json.dumps(manifest | {"complete": True}, indent=2) + "\n", encoding="utf-8")
    print(f"OK: {len(buckets)} buckets{' (the base set' + chr(39) + 's)' if base else ''}, {len(edits)} edits -> {out}")
    return 0


def merge_edits(base: dict, edits: dict) -> dict:
    """A built kernel set's manifest with the edit configurations of an --edits-only build added: the same family and
    layout (the text-to-image streams'), its buckets and VAE as they are; heads and needs of both (a stream both run
    must need the same slots)."""
    for k in ("family", "layout", "sets", "token_step", "size_step", "text_tokens", "grid_max", "cfg"):
        if base.get(k) != edits.get(k):
            raise SystemExit(f"the base set's {k} is not this build's: {base.get(k)!r} / {edits.get(k)!r}")
    for n, slots in edits["needs"].items():
        if n in base["needs"] and base["needs"][n] != slots:
            raise SystemExit(f"stream {n} needs {slots} here, {base['needs'][n]} in the base set")
    for slot, h in edits["heads"].items():
        if slot in base["heads"] and base["heads"][slot] != h:
            raise SystemExit(f"head {slot} is {h} here, {base['heads'][slot]} in the base set")
    out = {k: v for k, v in base.items() if k != "complete"}
    out["heads"] = base["heads"] | edits["heads"]
    out["needs"] = base["needs"] | edits["needs"]
    out["edits"] = edits["edits"]
    return out


if __name__ == "__main__":
    raise SystemExit(main())

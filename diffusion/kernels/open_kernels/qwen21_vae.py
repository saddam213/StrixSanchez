r"""qwen21_vae: Qwen-Image 2.1's VAE decoder (diffusers AutoencoderKLQwenImage21, Qwen/Qwen-Image-2.1-Turbo
vae\) on the NPU as a configuration of its own -- the plan of one 512 x 512 tile, its streams, the weight
packing and its schedule (anima_pipeline's VAE functions, same interface). The engine decodes an image in
overlapping tiles of it (Engine::decode_tiles); its input is the transformer's latents, its output RGBA8.

The network (decoder_base_dim 144, z_dim 64, dim_mult [1, 2, 4, 8, 8], is_residual: Wan 2.2's layout), for
one frame, every causal 3D conv being its last temporal slice as a 2D conv (diffusers' image specialization
already is a Conv2d), on a latent grid of R / 16:
    post_quant_conv   1x1, 64 -> 64, of z * latents_std + latents_mean (the pipeline's)
    conv_in           3x3, 64 -> 1152
    mid               resnet, attention (one head of 1152), resnet; 1152 channels at R / 16
    up blocks 0..4    in -> out channels 1152 -> 1152, 1152 -> 1152, 1152 -> 576, 576 -> 288, 288 -> 144,
                      at R / 16, R / 8, R / 4, R / 2, R: each is 3 resnets (the first in -> out, a 1x1
                      conv_shortcut when they differ), then (blocks 0-3) the upsampler, nearest 2x and a
                      3x3 conv (out -> out), plus DupUp3D(the block's input): the residual up block's
                      shortcut, a nearest 2x upsample whose output channel c is the input's channel c
                      (blocks 0, 1), 2c + 1 (block 2: factor_t 2, first_chunk keeps the second frame)
                      or 2c + fy, fy the output row's parity (block 3: factor_t 1)
    head              RMS norm, SiLU, conv_out 3x3, 144 -> 4 (RGBA: the alpha is dropped), clamp
    resnet            x -> RMS norm, SiLU, conv1, RMS norm, SiLU, conv2, + shortcut(x)
    RMS norm          per pixel over its channels: x / max(|x|_2, 1e-12) * sqrt(C) * gamma

On the kernels (dit_conv for the convs, vae_ew for the norms and adds, dit_gemm + dit_fa for the attention):

    latent_in   conv1 LATS -> Z0: a LAT row is a token's 64 values, the transformer's (normalized)
                latents in channel order, rows token (y, x) row-major, 64 apart (latent_channels
                64: the engine copies latent_values = 64 values of each transformer row into it);
                post_quant_conv with latents_std folded into its weights and post_quant_conv(mean)
                into its bias. It is a 1x1 conv of its own because conv_in pads with zeros: a bias
                folded through it would be wrong on the tile's border pixels
    split       vae_ew LAT -> LATS = [hi | lo] and Z0 -> Z0S: hi + lo is the input exactly and hi
                is what dit_conv's in-core bfp16 conversion keeps exactly, so latent_in and conv_in
                (weights [W | W]) round only lo: their inputs as good as bf16. The decoder is most
                sensitive to its input: with these two convs' inputs rounded to bfp16 a detailed
                image lost 3 dB (more in emulation); conv_in read 128 channels before too
    conv_in     conv Z0S (128 channels: hi, lo of 64) -> X0
    resnet      rms_apply + SiLU, conv1, rms_apply + SiLU, conv2, [conv1 1x1 shortcut], add; at R / 16
                and R / 8 the SiLU is vae_ew's polynomial one ("silu": 2: aie2p's tanh is 1.4-3.5 %
                off, the norm's output 1e-2; 1.7e-3 with it, worth 2.5 dB on a detailed image)
    attention   rms_apply -> QIN [T, 1536] (column 1152 the constant 1, from qin_<R>.bin), one
                dit_gemm [q' x9, 0 | k' x9, 0 | v'', 0] (N 4096), dit_fa (10 heads of 128), add. The
                score form [x, 1] Ma x^T (Ma = [Wq^T Wk; bq Wk]; k's bias cancels in the softmax) is
                factored at rank 128 (anima_pipeline.wan_attention_weights; its singular values
                fall to 0.5 % of the first at 128: on a real image the attention's output is 5e-4
                off, the block's 1.5e-4), q' carries sqrt(128 / 1152); v'' = Wv^T Wo^T with both
                value biases in its ones row. dit_fa needs an even head count: 9 heads carry v''
                (1152 = 9 x 128), the 10th is zeros
    upsample    conv on the source grid, 4 output phases (dit_conv "up": nearest 2x folded in)
    dupadd      vae_ew Y = A + DupUp3D(B), in place on the upsample's output (a new op)
    head        rms_apply + SiLU, conv_out (128 channels, 4 real), rgba -> RGBA8 (channels 0-2)

Channels. dit_conv's output channels come in 128s and its input channels in 64s; vae_ew needs C % 32 and
whole pixels in an element. So a conv's output holds cpad(c) = 1152 / 640 / 384 / 256 channels per pixel
(the padding is exact zeros: zero weights and bias), a norm's output -- the next conv's input -- npad(c) =
1152 / 576 / 320 / 192, and the vae_ew ops run over vc(c) = c channels (192 for 144: 48 zeros) of a pixel
whose stride is the buffer's (vae_ew "px_stride"). The 1152-channel layers do not fit vae_ew's element of
4096 nor its 512 channels: this configuration's vew set is WIDE (vae_ew "el": 2304, vew.cc VEW_WIDE:
element 2304 = 2 x 1152, up to 1152 channels, dupadd, rgba reading 18 channels a pixel so that an element
is 128 whole pixels: Y is [R^2 / 128][4608 bytes], the first 512 of each used). A column's rows must be a
whole, even number of elements, and 2304's factor 9 is not in the last stage's 64 rows x 512 pixels x 192
channels: its rms_apply and add ops also cover each row's right border pixel (vae_ew W = R + 1), which is
zero in every buffer they read and so stays zero in the one they write.

Buffers are dit_conv's zero-bordered NHWC (vae_decoder's conventions: one channel count per buffer, a
conv on a grid narrower than 128 writes garbage parts past each output row's right border, so its output's
pitch is (128 / W)(W + 2)). Per stage i (resolution R / 16 * 2^i): X<i> its input, R<i> the residual
stream (written by the first resnet: X<i> is DupUp3D's source), G<i> / GI<i> norm outputs, T<i> conv
outputs, S<i> a shortcut's output. Only the borders and the padding channels need to be zero, and only
zeros are ever written there; but for QIN's ones column (qin_<R>.bin) no buffer keeps state from one tile
to the next.

Deviations from the reference: bf16 activations rounded after every op, bfp16 weights, dit_conv's in-core
bfp16 activations (blocks of 8 channels) and bf16 accumulator every 64 of K, the attention at rank 128,
aie2p's tanh in the SiLU from R / 4 on, the output clamped and rounded to 8 bits. A 512 tile decoded on the
NPU against diffusers' fp32 decode of the same latents (a real image encoded by the model's own encoder):
48.4 dB on a photograph, 44.6 dB on a very detailed landscape (the VAE's own round trip of it is 27.4 dB;
diffusers' bf16 decode is 53.3 dB). Without the split and the polynomial SiLU they were 44.9 and 39.1 dB.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flex_plan as fx  # noqa: E402
import vae_decoder as vd  # noqa: E402

MODEL = "qwen21"
Z_DIM = 64                       # latent channels: a transformer token's values
LAT_LD = 64                      # the VAE's LAT row: the 64 values (the engine copies them in)
DIM = 144                        # decoder_base_dim
DIM_MULT = (1, 2, 4, 8, 8)
DIMS = tuple(DIM * m for m in (DIM_MULT[-1],) + DIM_MULT[::-1])   # 1152, 1152, 1152, 576, 288, 144
TEMPORAL_UP = (True, True, True, False)   # temperal_downsample [False, True, True, True] reversed
EL = 2304                        # the wide vew set's element (vae_ew "el")
RGBA_PX = 18                     # rgba reads 18 channels a pixel: an element is 128 pixels
VAE_BLOCK = 3                    # an RMS norm's block, elements: pad, g = sqrt(C) gamma, pad
QIN_W = 1536                     # attention GEMM K: 1152 channels, the ones column (1152), zeros
ONES_COL = 1152
ATT_HEADS = 10                   # dit_fa heads of 128 (an even count): v'' in 9, zeros in the 10th
QKV_N = 4096                     # q' x10 | k' x10 | v'' and zeros (N % 1024)
O_LD = ATT_HEADS * 128
RANK = 128
GAP0 = fx.GAP0                     # the family's fa set is a DF_GAP build: a stream without a key gap
SPLIT_INPUT = ("latent_in", "decoder.conv_in")   # the convs that read their input split (hi | lo)
POLY_SILU_STAGES = (0, 1)        # their norms' SiLU with vae_ew's polynomial tanh ("silu": 2)

# the checkpoint's vae\config.json (write_bundle_files reads the file itself)
LATENTS_MEAN = (0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.651,
                0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391,
                -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342,
                -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.368,
                0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162,
                1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304)
LATENTS_STD = (3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65, 3.9308, 3.0904,
               2.8778, 3.7675, 3.732, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
               3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467, 3.9037, 3.2947, 5.077, 3.5075,
               3.27, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
               3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959, 3.8747, 3.7608, 3.5735, 3.149,
               3.7662, 3.6746, 3.4563, 3.8161)


def cpad(c: int) -> int:
    """A conv output's channels per pixel: dit_conv's Cout is a multiple of 128."""
    return -(-c // 128) * 128


def npad(c: int) -> int:
    """A norm output's channels per pixel, the next conv's Cin: a multiple of 64."""
    return -(-c // 64) * 64


def vc(c: int) -> int:
    """The channels a vae_ew op runs over for a tensor of c real ones: % 32, whole pixels in EL."""
    v = -(-c // 32) * 32
    while EL % v:
        v += 32
    return v


def dup_select(i: int) -> dict:
    """Up block i's DupUp3D(in, out, factor_t, 2) with first_chunk, as vae_ew dupadd's "dup": the input
    channel of output channel c at (2y + fy, 2x + fx) is r c + off, or r c + fy ("fy": 1). Derived from
    diffusers' repeat_interleave / view / permute, and checked."""
    cin, cout = DIMS[i], DIMS[i + 1]
    ft = 2 if TEMPORAL_UP[i] else 1
    factor = ft * 4
    rep = cout * factor // cin
    sel = {(fy, fx): [(c * factor + (ft - 1) * 4 + fy * 2 + fx) // rep for c in range(cout)]
           for fy in range(2) for fx in range(2)}
    r = cin // cout
    for fy in range(2):
        assert sel[(fy, 0)] == sel[(fy, 1)], "DupUp3D's channel depends on the column"
    o0 = sel[(0, 0)][0]
    o1 = sel[(1, 0)][0]
    for fy, o in ((0, o0), (1, o1)):
        assert sel[(fy, 0)] == [r * c + o for c in range(cout)], (i, fy)
    return {"r": r, "fy": 1} if o0 != o1 else {"r": r, "off": o0}


# ---------------------------------------------------------------------------- the plan

def qwen21_plan(R: int = 512) -> vd.Plan:
    """The decode of one R x R tile, from LAT rows (64 values each) to RGBA8 (vae_decoder.plan's form)."""
    pl = vd.Plan(R)
    B = pl.buffers
    h = R // 16
    res = [h << i for i in range(5)]
    parts = vd._parts

    def stage_buf(name, r, C, src=None, border=1):
        """A buffer at resolution r: a conv on a source grid narrower than 128 writes garbage parts."""
        p = parts(src or r)
        B[name] = vd.Buf(r, r, C, p * (r + 2) if border else r, border=border, extra_rows=max(1, p - 1))

    B["LAT"] = vd.Buf(h, h, LAT_LD, h, border=0, extra_rows=4)           # 1152 rows: split's whole elements
    B["LATS"] = vd.Buf(h, h, 2 * LAT_LD, h, border=0, extra_rows=4)      # [hi | lo] of LAT
    stage_buf("Z0", h, 128)
    stage_buf("Z0S", h, 128)                                             # [hi | lo] of Z0's 64 channels
    B["QIN"] = vd.Buf(h, h, QIN_W, h, border=0)
    B["QKV"] = vd.Buf(h, h, QKV_N, h, border=0)
    B["O"] = vd.Buf(h, h, O_LD, h, border=0)
    stage_buf("X0", h, cpad(DIMS[0]))
    for i, r in enumerate(res):
        ci, co = DIMS[i], DIMS[i + 1]
        if i:
            stage_buf(f"X{i}", r, cpad(ci), src=res[i - 1])     # the upsample's output
        stage_buf(f"G{i}", r, npad(co))
        stage_buf(f"T{i}", r, cpad(co))
        if ci != co:
            stage_buf(f"GI{i}", r, npad(ci))
        # the residual stream: the upsample's input (zero-bordered, its Cin npad), or at the last stage
        # the shortcut's own output (no upsample follows)
        stage_buf(f"R{i}", r, npad(co) if i < 4 else cpad(co))
        if ci != co and i < 4:
            stage_buf(f"S{i}", r, cpad(co))
    stage_buf("OUT", R, 128)
    B["RGBA"] = vd.Buf(R * R * RGBA_PX // EL, 1, EL, 1, border=0)
    B["DUMMY"] = vd.Buf(1, 1, VAE_BLOCK * EL, 1, border=0)

    def conv(taps, src, dst, r, wkey, up=False, what=""):
        cin, cout = B[src].C, B[dst].C
        spec = {"H": r, "W": r, "Cin": cin, "Cout": cout, "up": up, "x": B[src].view(), "y": B[dst].view()}
        pl.op("conv" if taps == 9 else "conv1", spec, [("buf", src), ("w", wkey), ("buf", dst)], what or wkey)

    def vew(op, C, r, a=None, b=None, y=None, gn=None, what="", **kw):
        # A column's rows must be a whole, even number of elements. The element's factor 9 (2304 =
        # 256 x 9) is not in 64 rows x 512 x 192 channels (the last stage's 144 real ones): such an op
        # also covers each row's right border pixel (W + 1), zero in every buffer it reads, zero out
        names = [n for n in (a, b, y) if n]
        W = r
        if ((r // 8) * r * (kw.get("rgba_px") if op == "rgba" else C)) % (2 * EL):
            assert op in ("rms_apply", "add") and all(B[n].border == 1 and B[n].pitch >= r + 2 for n in names), \
                (op, C, r)
            W = r + 1
        assert ((r // 8) * W * (kw.get("rgba_px") if op == "rgba" else C)) % (4 * EL if op == "dupadd" else 2 * EL) == 0, \
            (op, C, r)
        spec = {"op": op, "C": C, "H": r, "W": W, "norm": "rms", "el": EL, **kw, "stats_off": 0}
        sizes = {"X": EL, "B": EL, "S": VAE_BLOCK * EL, "Y": EL}
        for role, name in (("a", a), ("b", b), ("y", y)):
            if name is None:
                continue
            v = B[name].view()
            px = kw.get("cin", C) if role == "b" and op == "dupadd" else C
            if B[name].C != px:
                v["px_stride"] = B[name].C
            spec[role] = v
            sizes[{"a": "X", "b": "B", "y": "Y"}[role]] = B[name].nelems
        if op == "rgba":
            spec["y"] = {"off": 0}
        spec["sizes"] = sizes
        args = [("buf", a or "DUMMY"), ("buf", b or "DUMMY"),
                ("gn", gn) if gn else ("buf", "DUMMY"), ("buf", y or "DUMMY")]
        pl.op("vew", spec, args, what or op)

    def split(src, dst, Hh, W, view, what):
        """vae_ew split of src's first 64 channels into dst = [hi | lo] (same pixel layout), over Hh rows of
        W pixels of `view` (a column's rows must be whole elements: see the module docstring)."""
        C = LAT_LD
        assert ((Hh // 8) * W * C) % (2 * EL) == 0, (src, Hh, W)
        a = view | ({"px_stride": B[src].C} if B[src].C != C else {})
        y = view | {"px_stride": B[dst].C}
        spec = {"op": "split", "C": C, "H": Hh, "W": W, "norm": "rms", "el": EL, "a": a, "y": y,
                "z": y | {"off": C}, "stats_off": 0,
                "sizes": {"X": B[src].nelems, "B": EL, "S": VAE_BLOCK * EL, "Y": B[dst].nelems}}
        pl.op("vew", spec, [("buf", src), ("buf", "DUMMY"), ("buf", "DUMMY"), ("buf", dst)], what)

    def resnet(key, i, x, y, ci, co):
        """x -> y (in place when y is x) at stage i; ci / co the model's channels."""
        r = res[i]
        G, T = f"G{i}", f"T{i}"
        GI = G if ci == co else f"GI{i}"
        silu = 2 if i in POLY_SILU_STAGES else True
        vew("rms_apply", vc(ci), r, a=x, y=GI, gn=key + ".norm1", silu=silu, what=key + ".norm1")
        conv(9, GI, T, r, key + ".conv1")
        vew("rms_apply", vc(co), r, a=T, y=G, gn=key + ".norm2", silu=silu, what=key + ".norm2")
        conv(9, G, T, r, key + ".conv2")
        if ci == co:
            vew("add", vc(co), r, a=x, b=T, y=y, what=key + " residual")
        elif B[y].C == B[T].C:          # the shortcut straight into the residual stream
            conv(1, x, y, r, key + ".conv_shortcut")
            vew("add", vc(co), r, a=y, b=T, y=y, what=key + " residual")
        else:
            S = f"S{i}"
            conv(1, x, S, r, key + ".conv_shortcut")
            vew("add", vc(co), r, a=S, b=T, y=y, what=key + " residual")

    def attention(key):
        r = res[0]
        T = r * r
        vew("rms_apply", DIMS[0], r, a="X0", y="QIN", gn=key + ".norm", what=key + ".norm")
        pl.op("gemm", {"M": T, "K": QIN_W, "N": QKV_N}, [("buf", "QIN"), ("w", "attn_qkv"), ("buf", "QKV")],
              key + " q'|k'|v''")
        pl.op("fa", {"L": T, "heads": ATT_HEADS, "kv_heads": ATT_HEADS, "causal": 0, "valid_len": 0,
                     "layout": {"qkv_ld": QKV_N, "k_col": ATT_HEADS * 128, "v_col": 2 * ATT_HEADS * 128,
                                "o_ld": O_LD}} | GAP0,
              [("buf", "QKV")] * 3 + [("buf", "O")], key + " attention")
        vew("add", DIMS[0], r, a="X0", b="O", y="X0", what=key + " residual")

    # the decoder's input stage is where the in-core bfp16 rounding of the activations costs most: both
    # convs read their input split, [hi | lo] (LAT: its 1152 rows as 8 rows of 144; Z0: 4 rows of 36 pixels
    # a column, the zero right border -- it stays zero -- and 3 columns of latent_in's garbage parts, which
    # only conv_in's garbage parts read)
    split("LAT", "LATS", 8, 144, {"off": 0, "pitch": 144, "border": 0}, "LAT split (hi | lo)")
    conv(1, "LATS", "Z0", h, "latent_in", what="latent_in (latents_std, latents_mean, post_quant_conv)")
    split("Z0", "Z0S", h, h + 4, {"off": 0, "pitch": B["Z0"].pitch, "border": 1}, "Z0 split (hi | lo)")
    conv(9, "Z0S", "X0", h, "decoder.conv_in")
    mid = "decoder.mid_block."
    resnet(mid + "resnets.0", 0, "X0", "X0", DIMS[0], DIMS[0])
    attention(mid + "attentions.0")
    resnet(mid + "resnets.1", 0, "X0", "X0", DIMS[0], DIMS[0])
    for i in range(5):
        ci, co = DIMS[i], DIMS[i + 1]
        key = f"decoder.up_blocks.{i}."
        x, Rb = f"X{i}", f"R{i}"
        resnet(key + "resnets.0", i, x, Rb, ci, co)
        resnet(key + "resnets.1", i, Rb, Rb, co, co)
        resnet(key + "resnets.2", i, Rb, Rb, co, co)
        if i < 4:
            nx = f"X{i + 1}"
            conv(9, Rb, nx, res[i], key + "upsampler.resample.1", up=True)
            vew("dupadd", vc(co), res[i + 1], a=nx, b=x, y=nx, cin=ci, dup=dup_select(i),
                what=key + "avg_shortcut (DupUp3D) + residual")
    vew("rms_apply", vc(DIMS[5]), R, a="R4", y="G4", gn="decoder.norm_out", silu=True, what="decoder.norm_out")
    conv(9, "G4", "OUT", R, "decoder.conv_out")
    vew("rgba", 128, R, a="OUT", y="RGBA", rgba_px=RGBA_PX, what="rgba")
    return pl


def plan_vae(R: int = 512) -> fx.ZPlan:
    """The VAE as its own configuration (anima_pipeline.plan_vae's role)."""
    return fx.vae_plan(qwen21_plan(R), R)


def vae_streams(R: int = 512) -> dict[str, dict]:
    """{set: {stream: spec}} of the VAE configuration. Its fa stream carries GAP0 (the family's fa set is one
    DF_GAP build) and its vew streams "el" (the set is built wide)."""
    out: dict[str, dict] = {}
    for kset, specs in qwen21_plan(R).streams.items():
        role = {"gemm": "vae.attention.qkv", "fa": "vae.attention"}.get(kset)
        out[kset] = {n: sp | ({"role": role} if role else {}) for n, sp in specs.items()}
    return out


# ---------------------------------------------------------------------------- weights

def attention_weights(sd: dict, key: str = "decoder.mid_block.attentions.0", rank: int = RANK) -> np.ndarray:
    """The mid attention's GEMM B [QIN_W, QKV_N] (float64), anima_pipeline.wan_attention_weights for one
    head of 1152: q' = [x, 1] U (x 10), k' = x V (x 10), v'' = [x, 1] [Wv^T Wo^T; bv Wo^T + bo]."""
    C = DIMS[0]
    w = np.asarray(sd[key + ".to_qkv.weight"], np.float64).reshape(3 * C, C)
    bias = np.asarray(sd[key + ".to_qkv.bias"], np.float64)
    Wq, Wk, Wv = w[:C], w[C:2 * C], w[2 * C:]
    bq, bv = bias[:C], bias[2 * C:]
    Wo = np.asarray(sd[key + ".proj.weight"], np.float64).reshape(C, C)
    bo = np.asarray(sd[key + ".proj.bias"], np.float64)
    Ma = np.concatenate([Wq.T @ Wk, (bq @ Wk)[None]], 0)             # [C + 1, C]
    P, s, Qt = np.linalg.svd(Ma, full_matrices=False)
    sign = np.sign(Qt[np.arange(len(s)), np.abs(Qt).argmax(1)])      # see vae_decoder.attention_weights
    P, Qt = P * sign, Qt * sign[:, None]
    U = P[:, :rank] * np.sqrt(s[:rank]) * math.sqrt(128 / C)          # dit_fa scales by 1 / sqrt(128)
    V = Qt[:rank].T * np.sqrt(s[:rank])
    Bm = np.zeros((QIN_W, QKV_N))
    for hd in range(C // 128):                                       # the 10th head stays zero
        Bm[:C, 128 * hd:128 * (hd + 1)] = U[:C]
        Bm[ONES_COL, 128 * hd:128 * (hd + 1)] = U[C]
        Bm[:C, O_LD + 128 * hd:O_LD + 128 * (hd + 1)] = V
    v0 = 2 * O_LD
    Bm[:C, v0:v0 + C] = Wv.T @ Wo.T
    Bm[ONES_COL, v0:v0 + C] = bv @ Wo.T + bo
    return Bm


def latent_in_weights(sd: dict, mean=LATENTS_MEAN, std=LATENTS_STD) -> tuple[np.ndarray, np.ndarray]:
    """post_quant_conv(z * std + mean) as one 1x1 map of the transformer's values: ([64, 64, 1, 1], [64])."""
    W = np.asarray(sd["post_quant_conv.weight"], np.float64).reshape(Z_DIM, Z_DIM)
    b = np.asarray(sd["post_quant_conv.bias"], np.float64)
    std, mean = np.asarray(std, np.float64), np.asarray(mean, np.float64)
    return (W * std[None, :])[:, :, None, None], b + W @ mean


def vae_pack_weights(sd: dict, mean=LATENTS_MEAN, std=LATENTS_STD) -> tuple[np.ndarray, dict, np.ndarray, dict]:
    """The VAE's state dict (numpy float32, diffusers' keys: decoder.*, post_quant_conv.*) -> (weights bytes,
    {key: (offset, nbytes)}, RMS norm blocks (bf16 [n * VAE_BLOCK * EL]: element 1 of a block holds
    sqrt(C) * gamma), {norm key: block index}) -- anima_pipeline.vae_pack_weights' four, for qwen21_plan."""
    conv_pack, pack_b = vd._dit_conv_pack()
    pl = qwen21_plan(512)
    parts, table, off = [], {}, 0

    def add(key, arr):
        nonlocal off
        arr = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        pad = -arr.size % vd.ALIGN
        table[key] = (off, arr.size)
        parts.append(np.concatenate([arr, np.zeros(pad, np.uint8)]))
        off += arr.size + pad

    f = lambda k: np.asarray(sd[k], np.float32)  # noqa: E731
    w, b = latent_in_weights(sd, mean, std)
    norms = []
    for o in pl.ops:
        s = pl.streams[o["set"]][o["stream"]]
        if o["set"] in ("conv", "conv1"):
            key = o["args"][1][1]
            if key in table:
                continue
            if key == "latent_in":
                wt, bt = w.astype(np.float32), b.astype(np.float32)
            else:
                wt, bt = f(key + ".weight"), f(key + ".bias")
            if key in SPLIT_INPUT:                      # it reads [hi | lo]: weights [W | W]
                wt = np.concatenate([wt, wt], axis=1)
            taps = wt.shape[2] * wt.shape[3]
            assert wt.shape[1] <= s["Cin"] and cpad(wt.shape[0]) == s["Cout"], (key, wt.shape, s["Cin"], s["Cout"])
            add(key, conv_pack.pack_conv(wt, bt, taps=taps, up=s["up"], cin=s["Cin"]))
        elif o["set"] == "gemm":
            add("attn_qkv", pack_b(attention_weights(sd).astype(np.float32)))
        elif o["set"] == "vew" and o["args"][2][0] == "gn":
            if o["args"][2][1] not in norms:
                norms.append(o["args"][2][1])
    blocks = np.zeros(len(norms) * VAE_BLOCK * EL, bfloat16)
    index = {}
    for i, key in enumerate(norms):
        gamma = np.asarray(sd[key + ".gamma"], np.float32).reshape(-1)
        e = (i * VAE_BLOCK + 1) * EL
        blocks[e:e + gamma.size] = (gamma * np.float32(math.sqrt(gamma.size))).astype(bfloat16)
        index[key] = i
    return np.concatenate(parts), table, blocks, index


# ---------------------------------------------------------------------------- schedule

def vae_schedule(pl: fx.ZPlan, table: dict, index: dict, weight_bytes: int, block_bytes: int) -> dict:
    """The VAE configuration's schedule (anima_pipeline.vae_schedule's format)."""
    # a LAT row: the 64 values of a token (the engine copies latent_values of each transformer row); rgba: an element
    # of 2304 bf16 per 128 pixels, their RGBA8 in its first 512 bytes
    return fx.vae_schedule(pl, table, index, weight_bytes, block_bytes, VAE_BLOCK * EL * 2, MODEL, LAT_LD, Z_DIM,
                           {"rgba": "v_RGBA", "rgba_row_bytes": 2 * EL, "rgba_used_bytes": 4 * EL // RGBA_PX})


def qin(pl: fx.ZPlan) -> np.ndarray:
    """QIN's contents: zeros but the ones column (rms_apply writes the channels before it every tile)."""
    q = pl.vae.buffers["QIN"]
    out = np.zeros((q.H * q.W, q.C), bfloat16)
    out[:, ONES_COL] = 1
    return out


def write_bundle_files(vae_dir: Path, out: Path) -> tuple[str, list[str]]:
    """Pack the VAE from the checkpoint's vae folder (diffusers: config.json, safetensors) and write the
    configuration's files into the model directory: vae_decoder_npu.bin, vae_S.bin, qin_512.bin and the schedule.
    Returns (the schedule's file name, the files written)."""
    sys.path.insert(0, str(HERE.parent / "utilities" / "dit-chain"))
    from safetensors_np import SafeTensors  # noqa: E402

    vae_dir, out = Path(vae_dir), Path(out)
    cfg = json.loads((vae_dir / "config.json").read_text(encoding="utf-8"))
    for k, want in (("z_dim", Z_DIM), ("decoder_base_dim", DIM), ("dim_mult", list(DIM_MULT)),
                    ("is_residual", True), ("num_res_blocks", 2), ("out_channels", 4),
                    ("temperal_downsample", list(TEMPORAL_UP[::-1]))):
        if cfg.get(k) != want:
            raise SystemExit(f"{vae_dir}: {k} is {cfg.get(k)}, this configuration is built for {want}")
    st = SafeTensors(vae_dir)
    sd = {k: st.get(k) for k in st.names() if k.startswith(("decoder.", "post_quant_conv."))}
    wbytes, table, blocks, index = vae_pack_weights(sd, cfg["latents_mean"], cfg["latents_std"])
    out.mkdir(parents=True, exist_ok=True)
    wbytes.tofile(out / "vae_decoder_npu.bin")
    blocks.view(np.uint16).tofile(out / "vae_S.bin")
    pl = plan_vae(512)
    qin(pl).tofile(out / f"qin_{pl.R}.bin")
    name = f"schedule_{pl.key}.json"
    (out / name).write_text(json.dumps(vae_schedule(pl, table, index, wbytes.size, blocks.size * 2)),
                            encoding="utf-8")
    return name, ["vae_decoder_npu.bin", "vae_S.bin", f"qin_{pl.R}.bin", name]


if __name__ == "__main__":
    vp = qwen21_plan(512)
    n = {k: len(v) for k, v in vp.streams.items()}
    by = {}
    for o in vp.ops:
        by[o["set"]] = by.get(o["set"], 0) + 1
    mib = sum(b.nelems for b in vp.buffers.values()) * 2 / 2 ** 20
    print(f"vae512: {len(vp.ops)} dispatches {by}, streams {n}, activation buffers {mib:.0f} MiB")
    sw = sum(1 for a, b in zip(vp.ops, vp.ops[1:]) if a["set"] != b["set"])
    print(f"   kernel-set switches: {sw}")
    for i in range(4):
        print(f"   up block {i}: DupUp3D {dup_select(i)}")

r"""Test vectors for one dit_ew op, for open_kernels/harness's run_kernel.

    python make_test.py --op <op> --out <testdir> [--T 4608] [--seed 0]
    DE_SPEC=<testdir>/spec.json contents -> build_design.py designs/dit_ew/dit_ew.py <build>
    python make_test.py --op <op> --out <testdir> --build <build>    (writes run.cfg)
    open_kernels\harness\out\run_kernel.exe <testdir>\run.cfg
    python compare.py <testdir>

ops: ln_mod, res_ln_mod, qk, swiglu, euler, silu. Shapes follow FLUX.2 [klein] 4B:
hidden 3072, 24 heads of 128, the SwiGLU half 9216 read out of an [T, 18432] ff_in
output, q/k read out of an [T, 9216] fused QKV buffer, latents [T, 128] with the
velocity in an [T, 1024] (N-padded proj_out) buffer.

The reference (ref.npz) is float64 math on the bf16 inputs, the formulas of diffusers'
transformer_flux2.py.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

EL = int(os.environ.get("EW_EL", "3072"))   # the family's hidden (klein_pipeline sets it)
HD = 128
THETA = 2000.0


def bf(x):
    return np.asarray(x, dtype=np.float32).astype(bfloat16)


def rope_freqs():
    return 1.0 / (THETA ** (np.arange(0, 32, 2, dtype=np.float64) / 32))


def rope_tables() -> np.ndarray:
    """fp32 [3072]: FINE[p] = cos[16], sin[16] of p*f (p < 64), COARSE[a] of 64a*f (a < 8)."""
    f = rope_freqs()
    t = np.zeros(EL, dtype=np.float32)
    for p in range(64):
        a = p * f
        t[p * 32:p * 32 + 16], t[p * 32 + 16:p * 32 + 32] = np.cos(a), np.sin(a)
    for a in range(8):
        ang = 64 * a * f
        o = 64 * 32 + a * 32
        t[o:o + 16], t[o + 16:o + 32] = np.cos(ang), np.sin(ang)
    return t


QWEN_THETA = 1e6


def qwen_rope_tables(theta: float = QWEN_THETA, long: bool = False) -> np.ndarray:
    """fp32 [3072] (long: [4096]): T64[a], T8[b], T1[c] = cos[64], sin[64] of (64a | 8b | c) * f_j, positions < 512;
    long adds T64[8..15] at 3072 (ew.cc QROPE_T64B), positions < 1024 (Qwen-Image 2.1's edit text pass, its
    vision rows). theta: the encoder's rope_theta (Qwen3's 1e6; FLUX.3's Qwen3-VL 5e6)."""
    f = 1.0 / (theta ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
    t = np.zeros(EL, dtype=np.float32)
    for k, step in enumerate((64, 8, 1)):
        for i in range(8):
            a = i * step * f
            o = k * 8 * 128 + i * 128
            t[o:o + 64], t[o + 64:o + 128] = np.cos(a), np.sin(a)
    if long:
        assert EL >= 4096, EL
        for i in range(8, 16):
            a = i * 64 * f
            o = 3 * 8 * 128 + (i - 8) * 128
            t[o:o + 64], t[o + 64:o + 128] = np.cos(a), np.sin(a)
    return t


def qwen_qk_params(wq, wk, theta: float = QWEN_THETA, long: bool = False) -> np.ndarray:
    e0 = np.zeros(EL, dtype=bfloat16)
    e0[:HD], e0[HD:2 * HD] = bf(wq), bf(wk)
    return np.concatenate([e0, qwen_rope_tables(theta, long).view(np.uint16).view(bfloat16)])


# Qwen3-VL's language model over a prompt with pictures ("rope": "qwen_vl", EW_ROPE=qwen21: Qwen-Image 2.1's edit text
# pass): rotate-half pairs j < 64 (theta of the tables), interleaved mrope_section (24, 20, 20): pair j turns by the
# token's h position for j < 60 with j % 3 == 1, by its w position for j < 60 with j % 3 == 2, else by its t position.
# Rows: QWEN_VL_LEAD text rows (the system message, "user\n<image1><|vision_start|>"), then n_ref pictures of n_img
# vision rows each (a merged grid grid_w wide), QWEN_VL_GAP text rows after each but the last ("<|vision_end|>
# <imageK><|vision_start|>"), then the rest of the text. A text row is at (p, p, p); picture k's vision token (h, w) at
# (b, b + h, b + w), b its first position; a picture takes max(grid_h, grid_w) positions (get_rope_index).
QWEN_VL_LEAD, QWEN_VL_GAP = 22, 6


def qwen_vl_positions(g, n_ref, grid_w, n_img) -> np.ndarray:
    """Positions [T, 3] (t, h, w) of rows g (ew.cc qwen_vl_position)."""
    g = np.asarray(g, np.int64)
    out = np.stack([g, g, g], 1)
    if n_ref <= 0 or n_img <= 0:
        return out
    m = max(n_img // grid_w, grid_w)
    rel = g - QWEN_VL_LEAD
    per = n_img + QWEN_VL_GAP
    k, w = np.divmod(np.maximum(rel, 0), per)
    vis = (rel >= 0) & (k < n_ref) & (w < n_img)
    before = np.where(rel < 0, 0, np.where((k < n_ref) & (w < n_img), k, np.minimum(k + 1, n_ref)))
    p = g - before * (n_img - m)
    out = np.stack([p, p, p], 1)
    b = QWEN_VL_LEAD + k * (m + QWEN_VL_GAP)
    out[vis] = np.stack([b, b + w // grid_w, b + w % grid_w], 1)[vis]
    return out


def qwen_vl_rope_ref(y, g, n_ref, grid_w, n_img, theta: float = 5e6):
    """Qwen3-VL's interleaved MRoPE of y [T, heads, 128] (float64), rotate-half."""
    f = 1.0 / (theta ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
    pos = qwen_vl_positions(g, n_ref, grid_w, n_img).astype(np.float64)
    j = np.arange(64)
    axis = np.where((j < 60) & (j % 3 == 1), 1, np.where((j < 60) & (j % 3 == 2), 2, 0))
    ang = pos[:, axis] * f[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = y[..., :64], y[..., 64:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


# FLUX.3 [klein] (EW_ROPE=flux3): FLUX's four axes of 16 pairs (t, h, w, l), theta 10000, with the
# image's h and w positions scaled by 0.5 (image_rope_scale). The tables hold HALF angles: an
# image token turns axes 1 and 2 by its integer h and w, a text token axis 3 by 2l, a reference r
# axis 3 by -2r. FINE[p] (p < 64) then COARSE[a] (a < 16): positions < 1024.
FLUX3_THETA = 10000.0
FLUX3_IMAGE_SCALE = 0.5


def flux3_freqs() -> np.ndarray:
    return 1.0 / (FLUX3_THETA ** (np.arange(0, 32, 2, dtype=np.float64) / 32))


def flux3_rope_tables() -> np.ndarray:
    """fp32 [EL]: FINE[p] = cos[16], sin[16] of p f / 2 (p < 64), COARSE[a] of 64 a f / 2 (a < 16)."""
    f = flux3_freqs() * FLUX3_IMAGE_SCALE
    t = np.zeros(EL, dtype=np.float32)
    for p in range(64):
        t[p * 32:p * 32 + 16], t[p * 32 + 16:p * 32 + 32] = np.cos(p * f), np.sin(p * f)
    for a in range(16):
        o = 64 * 32 + a * 32
        t[o:o + 16], t[o + 16:o + 32] = np.cos(64 * a * f), np.sin(64 * a * f)
    return t


def flux3_qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block of an EW_ROPE=flux3 build: the norm weights, then the tables."""
    e0 = np.zeros(EL, dtype=bfloat16)
    e0[:HD], e0[HD:2 * HD] = bf(wq), bf(wk)
    return np.concatenate([e0, flux3_rope_tables().view(np.uint16).view(bfloat16)])


def flux3_rope_ref(y, g, n_txt, grid_w, n_img=0):
    """Interleaved 4-axis RoPE of y [..., 128] (float64) for joint rows g of [text | image |
    references]: text (0, 0, 0, l), image (0, h/2, w/2, 0), reference r (0, h/2, w/2, -r) --
    diffusers' Flux3 ids, rows past the image's grid clamped like the kernel's tables."""
    g = np.asarray(g)
    pos = np.zeros((len(g), 4))
    txt = g < n_txt
    pos[txt, 3] = g[txt]
    k = g[~txt] - n_txt
    ref = np.zeros_like(k)
    if n_img > 0:
        ref, k = k // n_img, k % n_img
    h, w = k // max(grid_w, 1), k % max(grid_w, 1)
    pos[~txt, 1] = np.minimum(h, 1023) * FLUX3_IMAGE_SCALE
    pos[~txt, 2] = np.minimum(w, 1023) * FLUX3_IMAGE_SCALE
    pos[~txt, 3] = -ref
    ang = np.concatenate([np.outer(pos[:, a], flux3_freqs()) for a in range(4)], axis=1)   # [T, 64]
    cos = np.repeat(np.cos(ang), 2, axis=1)[:, None, :]
    sin = np.repeat(np.sin(ang), 2, axis=1)[:, None, :]
    rot = np.stack([-y[..., 1::2], y[..., 0::2]], axis=-1).reshape(y.shape)
    return y * cos + rot * sin


def qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block: 3 elements (bf16 slots)."""
    e0 = np.zeros(EL, dtype=bfloat16)
    e0[:HD], e0[HD:2 * HD] = bf(wq), bf(wk)
    tab = rope_tables().view(np.uint16).view(bfloat16)
    return np.concatenate([e0, tab])


# Z-Image: three RoPE axes of 16, 24 and 24 pairs (dims 32, 48, 48), theta 256. ew.cc turns a
# 16-pair block by the product of terms, one table each; a lane of another axis holds the identity.
ZIMAGE_AXES = (32, 48, 48)
ZIMAGE_THETA = 256.0
#               (axis, first pair of the axis, first lane, pairs)
ZIMAGE_TABLES = ((0, 0, 0, 16), (1, 0, 0, 16), (1, 16, 0, 8), (2, 0, 8, 8), (2, 8, 0, 16))


def zimage_freqs(axis: int) -> np.ndarray:
    d = ZIMAGE_AXES[axis]
    return 1.0 / (ZIMAGE_THETA ** (np.arange(0, d, 2, dtype=np.float64) / d))


def zimage_rope_tables() -> np.ndarray:
    """fp32 [5 * 768]: per table, 3 levels of 8 entries: cos[16], sin[16] of (64a | 8b | c) * f."""
    t = np.zeros(len(ZIMAGE_TABLES) * 768, dtype=np.float32)
    for k, (axis, pair0, lane0, n) in enumerate(ZIMAGE_TABLES):
        f = np.zeros(16)
        f[lane0:lane0 + n] = zimage_freqs(axis)[pair0:pair0 + n]
        for level, step in enumerate((64, 8, 1)):
            for i in range(8):
                o = k * 768 + level * 256 + i * 32
                t[o:o + 16], t[o + 16:o + 32] = np.cos(i * step * f), np.sin(i * step * f)
    return t


def zimage_qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "zimage": the norm weights, then the tables."""
    tab = zimage_rope_tables()
    assert tab.size <= EL, (tab.size, EL)
    full = np.zeros(EL, dtype=np.float32)
    full[:tab.size] = tab
    e0 = np.zeros(EL, dtype=bfloat16)
    e0[:HD], e0[HD:2 * HD] = bf(wq), bf(wk)
    return np.concatenate([e0, full.view(np.uint16).view(bfloat16)])


def zimage_rope_ref(y, g, cap_pos, grid_w, n_img):
    """Interleaved 3-axis RoPE of y [..., 128] (float64) for row indices g of
    [image | image padding to a multiple of 32 | caption]: image row (cap_pos, g // grid_w,
    g % grid_w), padding row (0, 0, 0), caption row (g - start + 1, 0, 0)."""
    g = np.asarray(g)
    img = g < n_img
    cap0 = -(-n_img // 32) * 32
    pos = np.zeros((len(g), 3))
    pos[img, 0], pos[img, 1], pos[img, 2] = cap_pos, g[img] // grid_w, g[img] % grid_w
    pos[g >= cap0, 0] = g[g >= cap0] - cap0 + 1
    ang = np.concatenate([np.outer(pos[:, a], zimage_freqs(a)) for a in range(3)], axis=1)   # [T, 64]
    cos = np.repeat(np.cos(ang), 2, axis=1)[:, None, :]
    sin = np.repeat(np.sin(ang), 2, axis=1)[:, None, :]
    swap = np.stack([-y[..., 1::2], y[..., 0::2]], axis=-1).reshape(y.shape)
    return y * cos + swap * sin


# Krea 2 (EW_EL=3072 EW_ROPE=krea): Z-Image's axes at theta 1000, positions (0, h, w) for an image
# token and (0, 0, 0) for the rest, so the first axis never turns and its table is left out: the four
# tables of Z-Image's axes 1 and 2 fill the two parameter elements after the weights at EL 3072.
KREA_AXES = (32, 48, 48)
KREA_THETA = 1000.0
KREA_TABLES = ZIMAGE_TABLES[1:]


def krea_freqs(axis: int) -> np.ndarray:
    d = KREA_AXES[axis]
    return 1.0 / (KREA_THETA ** (np.arange(0, d, 2, dtype=np.float64) / d))


def krea_rope_tables() -> np.ndarray:
    """fp32 [4 * 768]: Z-Image's table layout (3 levels of 8 entries, cos[16], sin[16]) for tables 1-4."""
    t = np.zeros(len(KREA_TABLES) * 768, dtype=np.float32)
    for k, (axis, pair0, lane0, n) in enumerate(KREA_TABLES):
        f = np.zeros(16)
        f[lane0:lane0 + n] = krea_freqs(axis)[pair0:pair0 + n]
        for level, step in enumerate((64, 8, 1)):
            for i in range(8):
                o = k * 768 + level * 256 + i * 32
                t[o:o + 16], t[o + 16:o + 32] = np.cos(i * step * f), np.sin(i * step * f)
    return t


def krea_qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "krea": the norm weights, then the tables (EL 3072:
    they fill elements 1-2 exactly). wq / wk are the weights the kernel multiplies by (Krea 2's
    zero-centred norms: 1 + weight)."""
    tab = krea_rope_tables()
    assert tab.size == EL, (tab.size, EL)
    e0 = np.zeros(EL, dtype=bfloat16)
    e0[:HD], e0[HD:2 * HD] = bf(wq), bf(wk)
    return np.concatenate([e0, tab.view(np.uint16).view(bfloat16)])


def krea_rope_ref(y, g, grid_w, n_img):
    """Interleaved RoPE of y [..., 128] (float64) for rows g of [image | the rest]: image row
    (0, g // grid_w, g % grid_w), the identity after it."""
    g = np.asarray(g)
    img = g < n_img
    h, w = np.where(img, g // grid_w, 0), np.where(img, g % grid_w, 0)
    ang = np.concatenate([np.zeros((len(g), KREA_AXES[0] // 2)), np.outer(h, krea_freqs(1)),
                          np.outer(w, krea_freqs(2))], axis=1)                     # [T, 64]
    cos = np.repeat(np.cos(ang), 2, axis=1)[:, None, :]
    sin = np.repeat(np.sin(ang), 2, axis=1)[:, None, :]
    swap = np.stack([-y[..., 1::2], y[..., 0::2]], axis=-1).reshape(y.shape)
    return y * cos + swap * sin


# MOSS-Image (EW_EL=3072 EW_ROPE=moss): rotate-half pairs (i, i + 64), dim i < 64 band i % 16 of axis
# i / 16 (r, f, h, w), f_k = 10000^(-k / 16). Rows [text 512 | image]: text row j < L at half positions
# (0, 2j, H - 1, W - 1), image token k at (0, 2L, 2h, 2w); text rows j >= L the identity (ew.cc
# moss_rope_token: the model's positions, each axis shifted so that they are whole half-steps).
MOSS_TXT = 512
# An edit's reference rows: a qk op from tok0 = MOSS_REF, n_txt its padding rows, n_img a reference's tokens:
# token k = g - MOSS_REF - n_txt at (2 (1 + k / n_img), 0, 2h, 2w) of its reference's grid (the image's)
MOSS_REF = 16384


def moss_freqs() -> np.ndarray:
    return 10000.0 ** (-np.arange(16, dtype=np.float64) / 16)


def moss_rope_tables() -> np.ndarray:
    """fp32 [1536]: cos[16], sin[16] of (64a | 8b | c) * f / 2, a < 32, b < 8, c < 8."""
    f = moss_freqs() / 2
    t = np.zeros(1536, dtype=np.float32)
    o = 0
    for count, step in ((32, 64), (8, 8), (8, 1)):
        for i in range(count):
            t[o:o + 16], t[o + 16:o + 32] = np.cos(i * step * f), np.sin(i * step * f)
            o += 32
    return t


def moss_qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "moss": the norm weights, the table (element 1), a spare."""
    tab = moss_rope_tables()
    assert tab.size * 2 == EL, (tab.size, EL)
    e0 = np.zeros(EL, dtype=bfloat16)
    e0[:HD], e0[HD:2 * HD] = bf(wq), bf(wk)
    return np.concatenate([e0, tab.view(np.uint16).view(bfloat16), np.zeros(EL, bfloat16)])


def moss_positions(g, n_txt, grid_w, n_img) -> np.ndarray:
    """Half positions [T, 4] (r, f, h, w) of rows g of [text 512 | image]."""
    g = np.asarray(g)
    pos = np.zeros((len(g), 4))
    txt = (g < MOSS_TXT) & (g < n_txt)
    pos[txt, 1], pos[txt, 2], pos[txt, 3] = 2 * g[txt], n_img // grid_w - 1, grid_w - 1
    img = (g >= MOSS_TXT) & (g < MOSS_REF)
    k = g[img] - MOSS_TXT
    pos[img, 1], pos[img, 2], pos[img, 3] = 2 * n_txt, 2 * (k // grid_w), 2 * (k % grid_w)
    ref = g >= MOSS_REF + n_txt
    k = g[ref] - MOSS_REF - n_txt
    t = k % max(n_img, 1)
    pos[ref, 0], pos[ref, 2], pos[ref, 3] = 2 * (1 + k // max(n_img, 1)), 2 * (t // grid_w), 2 * (t % grid_w)
    return pos


def moss_rope_ref(y, g, n_txt, grid_w, n_img):
    """Rotate-half RoPE of y [T, heads, 128] (float64): out[i] = y[i] c - y[i + 64] s, out[i + 64] =
    y[i + 64] c + y[i] s, the angle of dim i < 64 half position(axis i // 16) * f[i % 16] / 2."""
    pos = moss_positions(g, n_txt, grid_w, n_img)
    ang = (pos[:, :, None] * (moss_freqs() / 2)[None, None, :]).reshape(len(pos), 64)
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = y[..., :64], y[..., 64:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


# Qwen-Image 2.1 (EW_EL=4096 EW_ROPE=qwen21): interleaved pairs, frame pairs 0-7 (f = 10000^(-k / 8)), height
# 8-35 and width 36-63 (f = 10000^(-k / 28)). Text rows (mode "qwen21_text") at (p, p + ceil(H / 2), p + ceil(W / 2)),
# image rows ("qwen21_image") at (L, h, w) (ew.cc qwen21_rope_token).
def qwen21_freqs() -> tuple[np.ndarray, np.ndarray]:
    return 10000.0 ** (-np.arange(8) / 8), 10000.0 ** (-np.arange(28) / 28)


def qwen21_rope_tables() -> np.ndarray:
    """fp32 [3072]: the frame's 32 entries of cos[16] sin[16], then height / width's 32 entries of cos[32]
    sin[32]; entries (64a, a < 16), (8b, b < 8), (c, c < 8)."""
    ff, fhw = qwen21_freqs()
    pos = [64 * a for a in range(16)] + [8 * b for b in range(8)] + list(range(8))
    fr = np.zeros((32, 2, 16), np.float64)
    hw = np.zeros((32, 2, 32), np.float64)
    for e, p in enumerate(pos):
        fr[e, 0, :8], fr[e, 1, :8] = np.cos(p * ff), np.sin(p * ff)
        hw[e, 0, :28], hw[e, 1, :28] = np.cos(p * fhw), np.sin(p * fhw)
    return np.concatenate([fr.reshape(-1), hw.reshape(-1)]).astype(np.float32)


def qwen21_qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "qwen21_*": the norm weights, then the tables (elements 1-2)."""
    tab = qwen21_rope_tables()
    e12 = np.zeros(2 * EL, bfloat16)
    e12[:tab.size * 2] = tab.view(np.uint16).view(bfloat16)
    e0 = np.zeros(EL, dtype=bfloat16)
    e0[:HD], e0[HD:2 * HD] = bf(wq), bf(wk)
    return np.concatenate([e0, e12])


def qwen21_positions(g, image, n_txt, grid_w, n_img) -> np.ndarray:
    """Positions [T, 3] (frame, height, width) of rows g, shifted as ew.cc turns them. image: True for
    "qwen21_image", False for "qwen21_text", "prefix" for "qwen21_prefix" (qwen21_prefix_positions, n_txt the
    references)."""
    g = np.asarray(g)
    if isinstance(image, str):
        return qwen21_prefix_positions(g, n_txt, grid_w, n_img)
    if image:
        return np.stack([np.full(len(g), n_txt), g // grid_w, g % grid_w], 1)
    gh = n_img // grid_w
    return np.stack([g, g + (gh + 1) // 2, g + (grid_w + 1) // 2], 1)


# Qwen-Image 2.1's edit prefix ("rope": "qwen21_prefix"): the transformer's rows of the text and the references, in
# their order: QWEN21_EDIT_LEAD text rows ("<|im_start|>user\n<image1><|vision_start|>"), then n_ref references of
# n_img latent tokens each (grid_w wide, the image's grid: a reference has the image's size), QWEN21_EDIT_GAP text rows
# after each but the last, then the rest of the text. A text row at p, (p, p, p) shifted as "qwen21_text" (+ ceil(H /
# 2), + ceil(W / 2)); reference k's token (h, w) at (b, h, w), b its frame position (QwenImage21Rope: a reference takes
# max(H, W) positions, its h / w centred, which the shift cancels).
QWEN21_EDIT_LEAD, QWEN21_EDIT_GAP = 8, 6


def qwen21_prefix_positions(g, n_ref, grid_w, n_img) -> np.ndarray:
    """Positions [T, 3] of the edit prefix's rows g (ew.cc qwen21_rope_token, mode 15)."""
    g = np.asarray(g, np.int64)
    gh = n_img // grid_w
    m = max(gh, grid_w)
    rel = g - QWEN21_EDIT_LEAD
    per = n_img + QWEN21_EDIT_GAP
    k, w = np.divmod(np.maximum(rel, 0), per)
    ref = (rel >= 0) & (k < n_ref) & (w < n_img)
    before = np.where(rel < 0, 0, np.where(ref, k, np.minimum(k + 1, n_ref)))
    p = g - before * (n_img - m)
    out = np.stack([p, p + (gh + 1) // 2, p + (grid_w + 1) // 2], 1)
    b = QWEN21_EDIT_LEAD + k * (m + QWEN21_EDIT_GAP)
    out[ref] = np.stack([b, w // grid_w, w % grid_w], 1)[ref]
    return out


def qwen21_edit_frame(text_rows: int, n_ref: int, grid_w: int, n_img: int) -> int:
    """The edited image's frame position after a prefix of text_rows text rows and n_ref references: the steps' "cp"."""
    return text_rows + n_ref * max(n_img // grid_w, grid_w)


def qwen21_rope_ref(y, g, image, n_txt, grid_w, n_img):
    """Interleaved RoPE of y [T, heads, 128] (float64)."""
    ff, fhw = qwen21_freqs()
    pos = qwen21_positions(g, image, n_txt, grid_w, n_img).astype(np.float64)
    ang = np.concatenate([np.outer(pos[:, 0], ff), np.outer(pos[:, 1], fhw), np.outer(pos[:, 2], fhw)], 1)  # [T, 64]
    cos = np.repeat(np.cos(ang), 2, axis=1)[:, None, :]
    sin = np.repeat(np.sin(ang), 2, axis=1)[:, None, :]
    swap = np.stack([-y[..., 1::2], y[..., 0::2]], axis=-1).reshape(y.shape)
    return y * cos + swap * sin


# Ideogram 4.6 (EW_EL=2304 EW_ROPE=ideogram): heads of 256, MRoPE theta 5e6 over 128 pairs, f_i = 5e6^(-i / 128).
# Pair i turns by the t position, or by h for i in H = {i < 60, i % 3 == 1}, or by w for i in W = {i < 60,
# i % 3 == 2} (Ideogram46MRoPE's interleaved mrope_section (24, 20, 20)). Rows [text | image] split at n_txt (512):
# text row g at (g, g, g), image token k = g - n_txt at 65536 + (0, k // grid_w, k % grid_w). The model's
# rotate-half pair (i, i + 128) is packed as dims (2i, 2i + 1): ideogram_pipeline.py permutes q's and k's output
# channels and the q / k norm weights by ideogram_perm (ew.cc ideogram_rope_token).
IDEO_HD = 256
IDEO_THETA = 5e6
IDEO_SECTION = (24, 20, 20)
IDEO_POS0 = 65536                    # IMAGE_POSITION_OFFSET
IDEO_TXT = 512
IDEO_BITS = 9                        # BIT tables: text positions < 512, image h and w < 256 (the first 8)
IDEO_EPS = 1e-5                      # the model's RMSNorm eps (blocks, q / k); its final LayerNorm's is 1e-6
IDEO_QKV_LD = 14336                  # a fused row [q 4608 | k 4608 | v 4608 | pad 512]
IDEO_X_LD = 5120                     # the residual stream's rows: [4608 | a ones column | 511 more]


# The model's frequencies are its float32 inv_freq buffer (non-persistent: diffusers computes it at init, in float32,
# and keeps it float32): 1 / 5e6 ** (arange(0, 256, 2, float32) / 256), all float32. torch's float32 pow is not
# correctly rounded (34 of the 128 differ by an ulp from 5e6^(-i / 128) rounded to float32) and powf differs from one
# C library to the next, so they are torch's values (2.15, CPU), bit for bit.
IDEO_INV_FREQ_BITS = (
    0x3f800000, 0x3f62efbc, 0x3f492c28, 0x3f32555e, 0x3f1e165d, 0x3f0c23c9, 0x3ef875a7, 0x3edc4089,
    0x3ec33f3a, 0x3ead14a8, 0x3e996e52, 0x3e880312, 0x3e712429, 0x3e55c3be, 0x3e3d7efc, 0x3e27fb8e,
    0x3e14e963, 0x3e04017c, 0x3dea09db, 0x3dcf77dd, 0x3db7ea1a, 0x3da308e6, 0x3d908687, 0x3d801e1b,
    0x3d63251b, 0x3d495b78, 0x3d327f50, 0x3d1e3b8c, 0x3d0c44bf, 0x3cf8b016, 0x3cdc7456, 0x3cc36d26,
    0x3cad3d5e, 0x3c999268, 0x3c88230f, 0x3c715ce0, 0x3c55f605, 0x3c3dab8d, 0x3c282311, 0x3c150c69,
    0x3c042088, 0x3bea40e6, 0x3bcfa8a9, 0x3bb8155c, 0x3ba32f3e, 0x3b90a885, 0x3b803c3d, 0x3b635a87,
    0x3b498ad3, 0x3b32a94b, 0x3b1e60c3, 0x3b0c65bc, 0x3af8ea93, 0x3adca830, 0x3ac39b1c, 0x3aad661c,
    0x3a99b686, 0x3a884314, 0x3a7195a5, 0x3a562856, 0x3a3dd829, 0x3a284a9c, 0x3a152f76, 0x3a043f9b,
    0x39ea77ff, 0x39cfd980, 0x39b840a8, 0x39a3559f, 0x3990ca8b, 0x39805a66, 0x39639000, 0x3949ba3a,
    0x3932d34f, 0x391e8603, 0x390c86c1, 0x38f9251f, 0x38dcdc14, 0x38c3c91e, 0x38ad8ee4, 0x3899daad,
    0x38886320, 0x3871ce76, 0x38565ab5, 0x383e04cf, 0x38287230, 0x3815528d, 0x38045eb6, 0x37eaaf23,
    0x37d00a62, 0x37b86bfc, 0x37a37c09, 0x3790ec99, 0x37807896, 0x3763c586, 0x3749e9ab, 0x3732fd5f,
    0x371eab4b, 0x370ca7cf, 0x36f95fb6, 0x36dd1006, 0x36c3f72a, 0x36adb7b6, 0x3699fedc, 0x36888334,
    0x36720755, 0x36568d1f, 0x363e3180, 0x362899ce, 0x361575ab, 0x36047dd8, 0x35eae655, 0x35d03b50,
    0x35b8975d, 0x35a3a27c, 0x35910eae, 0x358096cd, 0x3563fb18, 0x354a1929, 0x35332777, 0x351ed09d,
    0x350cc8e3, 0x34f99a5e, 0x34dd4405, 0x34c42540, 0x34ade091, 0x349a2314, 0x3488a34f, 0x34724042,
)


def ideogram_freqs() -> np.ndarray:
    """f_i, i < 128: the model's float32 inv_freq (IDEO_INV_FREQ_BITS), as float64. The tables and the reference
    turn by exact float64 multiples of these (the model rounds pos * f_i to float32 first: ~0.004 rad at 65536)."""
    return np.array(IDEO_INV_FREQ_BITS, np.uint32).view(np.float32).astype(np.float64)


def ideogram_axes() -> np.ndarray:
    """[128]: the position axis (0 t, 1 h, 2 w) pair i turns by, picked as Ideogram46MRoPE.forward picks it."""
    ax = np.zeros(IDEO_HD // 2, np.int64)
    for axis, offset in ((1, 1), (2, 2)):
        ax[np.arange(offset, IDEO_SECTION[axis] * 3, 3)] = axis
    return ax


def ideogram_perm() -> np.ndarray:
    """[256]: packed dim j of a head holds the model's dim perm[j] (dims 2i, 2i + 1 <- the model's i, i + 128).
    Pack a q / k output channel or a norm weight w (model order) as w[..., perm]."""
    return np.stack([np.arange(IDEO_HD // 2), np.arange(IDEO_HD // 2) + IDEO_HD // 2], 1).reshape(-1)


def ideogram_rope_tables(base: int = IDEO_POS0) -> np.ndarray:
    """fp32 [2560]: BASE = cos[128], sin[128] of 65536 f, then BIT[k] = cos[128], sin[128] of 2^k f, k < 9.
    base: another position for BASE -- an edit's reference rows are image rows from the prompt's length b, (b, b + h,
    b + w) (ideogram_pipeline.py EDIT_NOTES: the host writes that table per image)."""
    f = ideogram_freqs()
    t = [np.cos(base * f), np.sin(base * f)]
    for k in range(IDEO_BITS):
        t += [np.cos(2.0 ** k * f), np.sin(2.0 ** k * f)]
    return np.concatenate(t).astype(np.float32)


def ideogram_qk_params(wq, wk, base: int = IDEO_POS0) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "ideogram" (3 elements of 2304 bf16: "n_par": 3): wq and wk (256 each,
    already in the packed order: w_model[ideogram_perm()]) in bf16 slots 0-255 and 256-511, the tables (fp32, as
    raw bits) from slot 512 to 5631, zeros after."""
    tab = ideogram_rope_tables(base).view(np.uint16).view(bfloat16)
    out = np.zeros(3 * EL, dtype=bfloat16)
    assert 2 * IDEO_HD + tab.size <= out.size, (tab.size, EL)
    out[:IDEO_HD], out[IDEO_HD:2 * IDEO_HD] = bf(wq), bf(wk)
    out[2 * IDEO_HD:2 * IDEO_HD + tab.size] = tab
    return out


def ideogram_positions(g, n_txt, grid_w, base: int = IDEO_POS0) -> np.ndarray:
    """Positions [T, 3] (t, h, w) of rows g, clamped as ew.cc clamps them: text (g, g, g) (g < 512), image
    65536 + (0, h, w) (h, w < 256); base: the BASE table's position when not the image's (a reference's rows)."""
    g = np.asarray(g)
    pos = np.repeat(np.minimum(g, 511)[:, None], 3, 1).astype(np.float64)
    img = g >= n_txt
    k = g[img] - n_txt
    pos[img] = base + np.stack([np.zeros_like(k), np.minimum(k // grid_w, 255),
                                     np.minimum(k % grid_w, 255)], 1)
    return pos


def ideogram_rope_ref(y, pos):
    """The model's MRoPE of y [T, heads, 256] in the MODEL's channel order (float64): the angle of pair i is
    pos[:, axis(i)] f_i, emb = cat(angle, angle), out = y cos(emb) + rotate_half(y) sin(emb)."""
    ang = pos[:, ideogram_axes()] * ideogram_freqs()[None, :]           # [T, 128]
    emb = np.concatenate([ang, ang], 1)[:, None, :]
    half = IDEO_HD // 2
    rot = np.concatenate([-y[..., half:], y[..., :half]], -1)
    return y * np.cos(emb) + rot * np.sin(emb)


# ACE-Step 1.5 (EW_EL=2048 EW_ROPE=acestep): its DiT's self-attention q (16 heads of 128) and k (8 heads), RMSNorm per
# head (eps 1e-6), then Qwen3's rotate-half RoPE: dim i pairs with dim i + 64, both turned by pos * f_i, theta 1e6, pos
# the token's index (diffusers ace_step_transformer.py: get_1d_rotary_pos_embed(128, arange(T), 1e6, use_real=True,
# repeat_interleave_real=False), i.e. cos = cat(cos(pos f), cos(pos f)), and apply_rotary_emb(use_real_unbind_dim=-2)).
# The cross-attention's q and k: the RMSNorm alone ("rope": "acestep_norm").
# ACE-Step 1.5 XL is the same build at EW_EL=2560: hidden 2560 in rows 3072 apart (dit_gemm's N % 1024, zero columns
# 2560..3071), 32 q heads and 8 k / v heads; the tests below take its shapes when EL is 2560.
ACE_HD = 128
ACE_BITS = 13                        # BIT tables: positions < 8192 (dit_ew.py ACE_POS)
ACE_XL = EL == 2560
ACE_QH, ACE_KVH = (32 if ACE_XL else 16), 8      # q heads, k / v heads
ACE_QKV_LD = (ACE_QH + 2 * ACE_KVH) * ACE_HD     # the self-attention's fused row [q | k | v]: 4096 (XL: 6144)
ACE_KV_LD = 2 * ACE_KVH * ACE_HD                 # the condition's cross keys and values [k 1024 | v 1024]
# The model's frequencies are get_1d_rotary_pos_embed's float32 1 / 1e6 ** (arange(0, 128, 2, float32) / 128), torch's
# values (2.15, CPU) bit for bit: 24 of the 64 differ by an ulp from 1e6^(-i / 64) rounded to float32.
ACESTEP_INV_FREQ_BITS = (
    0x3f800000, 0x3f4e4bad, 0x3f263de0, 0x3f05f6ef, 0x3ed7e89b, 0x3eadfcff, 0x3e8c3504, 0x3e61f835,
    0x3e361887, 0x3e12bd91, 0x3dec7fd6, 0x3dbe94c6, 0x3d99940d, 0x3d778513, 0x3d47763f, 0x3d20bc1d,
    0x3d0186e3, 0x3cd0c1a8, 0x3ca8398b, 0x3c879008, 0x3c5a7bf2, 0x3c301052, 0x3c0de12d, 0x3be4aa46,
    0x3bb8449c, 0x3b947dae, 0x3b6f520e, 0x3b40dac5, 0x3b1b690d, 0x3afa78f0, 0x3ac9d75c, 0x3aa2a6f7,
    0x3a83126f, 0x3a533f28, 0x3a2a3b44, 0x3a092e02, 0x39dd1725, 0x39b229fb, 0x398f9272, 0x39676492,
    0x393a7753, 0x39164324, 0x38f22ce2, 0x38c327b5, 0x389d43a4, 0x387d75d4, 0x384c3fbe, 0x382497ab,
    0x3804a2b2, 0x37d5c441, 0x37ac431d, 0x378ad0ed, 0x375fba4f, 0x37344a0e, 0x371148e3, 0x36ea2732,
    0x36bcb0c1, 0x36980e02, 0x36751070, 0x36457bab, 0x361f23e4, 0x36003dec, 0x35ceaf79, 0x35a68e4c,
)


def acestep_freqs() -> np.ndarray:
    """f_i, i < 64: the model's float32 inv_freq (ACESTEP_INV_FREQ_BITS), as float64. The tables and the reference turn
    by exact float64 multiples of these (the model rounds pos * f_i to float32 first: at most 1.2e-4 rad below 4096)."""
    return np.array(ACESTEP_INV_FREQ_BITS, np.uint32).view(np.float32).astype(np.float64)


def acestep_rope_tables() -> np.ndarray:
    """fp32 [13 * 128]: BIT[k] = cos[64], sin[64] of 2^k f, k < 13."""
    f = acestep_freqs()
    return np.concatenate([np.concatenate([np.cos(2.0 ** k * f), np.sin(2.0 ** k * f)])
                           for k in range(ACE_BITS)]).astype(np.float32)


def acestep_qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "acestep" (2 elements of 2048 bf16: "n_par": 2): wq and wk (128 each, the
    model's norm_q / norm_k weights as they are) in bf16 slots 0-127 and 128-255, the tables (fp32, as raw bits) from
    slot 256 to 3583, zeros after. "acestep_norm" reads the weights alone: its first element ("n_par": 1) is enough."""
    tab = acestep_rope_tables().view(np.uint16).view(bfloat16)
    out = np.zeros(2 * EL, dtype=bfloat16)
    assert 2 * ACE_HD + tab.size <= out.size, (tab.size, EL)
    out[:ACE_HD], out[ACE_HD:2 * ACE_HD] = bf(wq), bf(wk)
    out[2 * ACE_HD:2 * ACE_HD + tab.size] = tab
    return out


def acestep_rope_ref(y, pos):
    """The model's RoPE of y [T, heads, 128] (float64) at positions pos [T], exact angles pos * f_i:
    out[i] = y[i] cos - y[i + 64] sin, out[i + 64] = y[i + 64] cos + y[i] sin."""
    ang = np.asarray(pos, np.float64)[:, None] * acestep_freqs()[None, :]       # [T, 64]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    lo, hi = y[..., :ACE_HD // 2], y[..., ACE_HD // 2:]
    return np.concatenate([lo * c - hi * s, hi * c + lo * s], -1)


def acestep_norm_ref(y, w):
    """RMSNorm per head of y [T, heads, 128] (float64), eps 1e-6, times the bf16 weight."""
    return y / np.sqrt((y ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)


# HeartMuLa's flow transformer (EW_EL=3072 EW_ROPE=heartmula; heartmula_pipeline.py): its blocks of 1536 are 24 heads of
# hd = 64 and its blocks of 3072 are 24 heads of hd = 128, both in slots of 128. The model turns the dims (2 i, 2 i + 1) of a
# head by pos * f_i, f_i = float32(10000^(-2 i / hd)), i < hd / 2, and norms neither q nor k. The q and k columns are
# packed with dim 2 i at slot dim i and dim 2 i + 1 at slot dim 64 + i (ACE-Step's pairs), the slot's other dims zero.
HEARTMULA_THETA = 10000.0


def heartmula_freqs(hd: int) -> np.ndarray:
    """f_i of the slot's pairs (i, i + 64), i < 64, for heads of hd: the model's float32 values as float64, 0 for the
    pairs past hd / 2 (zero dims of a head of 64: not turned)."""
    f = np.zeros(ACE_HD // 2)
    i = np.arange(hd // 2, dtype=np.float64)
    f[:hd // 2] = np.power(HEARTMULA_THETA, -2.0 * i / hd).astype(np.float32)
    return f


def heartmula_qk_params(hd: int) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "heartmula" (2 elements of 3072 bf16: "n_par": 2): the tables BIT[k] = cos[64],
    sin[64] of 2^k f, k < 13 (fp32, as raw bits) in bf16 slots 256 to 3583 (ACE-Step's places), zeros elsewhere (slots
    0-255 are not read: there is no norm)."""
    f = heartmula_freqs(hd)
    tab = np.concatenate([np.concatenate([np.cos(2.0 ** k * f), np.sin(2.0 ** k * f)])
                          for k in range(ACE_BITS)]).astype(np.float32).view(np.uint16).view(bfloat16)
    out = np.zeros(2 * EL, dtype=bfloat16)
    assert 2 * ACE_HD + tab.size <= out.size, (tab.size, EL)
    out[2 * ACE_HD:2 * ACE_HD + tab.size] = tab
    return out


def heartmula_rope_ref(y, pos, hd: int):
    """The turn of y [T, heads, 128] (float64, packed slots) at positions pos [T], exact angles pos * f_i: out[i] = y[i]
    cos - y[i + 64] sin, out[i + 64] = y[i + 64] cos + y[i] sin."""
    ang = np.asarray(pos, np.float64)[:, None] * heartmula_freqs(hd)[None, :]   # [T, 64]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    lo, hi = y[..., :ACE_HD // 2], y[..., ACE_HD // 2:]
    return np.concatenate([lo * c - hi * s, hi * c + lo * s], -1)


# MiniMax-H3-Image (EW_EL=2688 EW_ROPE=h3; diffusers transformer_minimax_h3_image.py): hidden 5376 = two elements in rows
# 6144 apart (X, N1, Y: dit_gemm's N % 1024; N1's column 5376 the head biases' ones column, written by the host), 56
# heads of 128 with q and k padded to 63 head slots = three elements of 21 heads: the fused row [q 8064 | k 8064 | v 7168
# | 256 zero] (23552). RMSNorm eps 1e-5 everywhere. RoPE (MiniMaxH3ImageRotaryPosEmbed, _apply_rotary_emb): rotate-half
# over the first 96 of 128 dims, pair (i, i + 48) turned by p_a f_(i % 16), a = i // 16 the axis (t, h, w), f_j =
# 10000^(-j / 16); dims 96-127 are not turned. Text row j at (j, 0, 0); after the prompt's L tokens the image token (r, c)
# at (L, o_h + r D, o_w + c D), D = 64 / sqrt(Hl Wl), o_h = 16 (1 - Hl / sqrt(Hl Wl)), o_w = 16 (1 - Wl / sqrt(Hl Wl)) for
# a latent of Hl x Wl = 2 grid_h x 2 grid_w (before_denoise.py _frame_position_grid). The pair (i, i + 48) is packed as
# dims (2i, 2i + 1): the q / k output channels and norm weights are permuted by h3_perm at pack time (ew.cc
# h3_rope_token). L, D and the offsets change with the prompt and the image, so the qk run's second element is the
# request's, which the host writes per request (h3_rope_request), the image's grid_w in it: the qk streams take no heads.
H3_HD = 128
H3_HEADS = 56                        # real heads; q and k have 63 slots (the third element's last 7 are padding)
H3_TXT = 512                         # text rows: the prompt window (n_txt)
H3_BITS = 9                          # BIT / DBIT tables: text positions, r and c < 512 (ew.cc H3_BITS)
H3_EPS = 1e-5
H3_X_LD = 6144                       # X, N1, Y rows: [5376 | N1's ones column at 5376 | zeros]
H3_QKV_LD = 23552                    # [q 63 slots | k 63 slots | v 56 heads | 256 zero]
H3_K_COL, H3_V_COL = 8064, 16128
H3_SIGMAS = (1.0, 0.96752, 0.88755, 0.75, 0.53277, 0.23201, 0.0)     # pdd_config.json: dt_s = sigma_s - sigma_s+1
# The model's frequencies are its float32 inv_freq buffer, 1 / 10000 ** (arange(0, 32, 2, float32) / 32): torch's values
# (2.15, CPU) bit for bit (4 of the 16 differ by an ulp from 10000^(-j / 16) rounded to float32).
H3_INV_FREQ_BITS = (
    0x3f800000, 0x3f0ff59a, 0x3ea1e89b, 0x3e361887, 0x3dcccccd, 0x3d6655c2, 0x3d0186e3, 0x3c91ad39,
    0x3c23d70a, 0x3bb8449c, 0x3b4f3e38, 0x3ae91528, 0x3a83126f, 0x3a136a16, 0x39a5cb60, 0x393a7753,
)
# The qk run's request element: its used bf16 slots (fp32 words: grid_w and 15 spare, LT, BH, BW, DBIT[9]), zeros after
H3_REQ_LEN = 2 * (16 + 3 * 32 + 32 * H3_BITS)                # 800 bf16 slots (1600 bytes)


def h3_freqs() -> np.ndarray:
    """f_j, j < 16: the model's float32 inv_freq (H3_INV_FREQ_BITS), as float64. The tables and the reference turn by
    exact float64 multiples of these (the model rounds the position and p f_j to float32: < 4e-5 rad)."""
    return np.array(H3_INV_FREQ_BITS, np.uint32).view(np.float32).astype(np.float64)


def h3_perm() -> np.ndarray:
    """[128]: packed dim j of a head holds the model's dim perm[j] (dims 2i, 2i + 1 <- the model's i, i + 48 for i < 48;
    dims 96-127 as they are). Pack a q / k output channel or a norm weight w (model order) as w[..., perm]."""
    return np.concatenate([np.stack([np.arange(48), np.arange(48) + 48], 1).reshape(-1), np.arange(96, 128)])


def h3_image_axes(Hl: int, Wl: int) -> tuple[float, float, float]:
    """(o_h, o_w, D) of an image whose latent is Hl x Wl (px / 16; Hl / 2 x Wl / 2 tokens): token (r, c) is at (o_h +
    r D, o_w + c D), D = 64 / sqrt(Hl Wl), o_h = 16 (1 - Hl / sqrt(Hl Wl)), o_w = 16 (1 - Wl / sqrt(Hl Wl)) (diffusers'
    np.linspace(left, left + ratio, n, endpoint=False) * 32, to float64 rounding)."""
    s = np.sqrt(float(Hl) * float(Wl))
    return 16.0 * (1.0 - Hl / s), 16.0 * (1.0 - Wl / s), 64.0 / s


def h3_text_tables() -> np.ndarray:
    """fp32 [288]: BIT[k] = cos[16], sin[16] of 2^k f, k < 9 (the text rows' positions < 512)."""
    f = h3_freqs()
    return np.concatenate([np.concatenate([np.cos(2.0 ** k * f), np.sin(2.0 ** k * f)])
                           for k in range(H3_BITS)]).astype(np.float32)


def h3_rope_request(L: int, Hl: int, Wl: int) -> np.ndarray:
    """The qk run's request element (EL bf16 slots, fp32 values as raw bits), which the host writes into every block's
    run per prompt and image: grid_w = Wl / 2 (an int32) and 15 spare, then cos[16], sin[16] of L f (LT: the image rows'
    t), of o_h f (BH), of o_w f (BW), and DBIT[k] of 2^k D f, k < 9 (h3_image_axes; angles in float64, rounded to fp32
    once), zeros past H3_REQ_LEN. L: the prompt's tokens; Hl x Wl: the image's latent (px / 16)."""
    f = h3_freqs()
    o_h, o_w, d = h3_image_axes(Hl, Wl)
    t = [np.zeros(16)]
    for p in (L, o_h, o_w):
        t += [np.cos(p * f), np.sin(p * f)]
    for k in range(H3_BITS):
        t += [np.cos(2.0 ** k * d * f), np.sin(2.0 ** k * d * f)]
    tab = np.concatenate(t).astype(np.float32)
    tab[:1].view(np.int32)[0] = Wl // 2
    out = np.zeros(EL, dtype=bfloat16)
    assert 2 * tab.size == H3_REQ_LEN <= EL, (tab.size, EL)
    out[:H3_REQ_LEN] = tab.view(np.uint16).view(bfloat16)
    return out


def h3_qk_params(wq, wk, request: np.ndarray | None = None) -> np.ndarray:
    """dit_ew qk parameter run for "rope": "h3" (two elements of 2688 bf16, "n_par": 2; the planner adds a slack element
    on each side). Element 0, static: wq and wk (128 each, in the packed order: w_model[h3_perm()]) in bf16 slots 0-127
    and 128-255, the text tables (fp32 as raw bits) from slot 256, zeros after. Element 1: the request's
    (h3_rope_request(L, Hl, Wl); zeros unless given), which the host rewrites in every block's run per request.
    "h3_norm" reads element 0 alone ("n_par": 1 is enough)."""
    tab = h3_text_tables().view(np.uint16).view(bfloat16)
    out = np.zeros(2 * EL, dtype=bfloat16)
    assert 2 * H3_HD + tab.size <= EL, (tab.size, EL)
    out[:H3_HD], out[H3_HD:2 * H3_HD] = bf(wq), bf(wk)
    out[2 * H3_HD:2 * H3_HD + tab.size] = tab
    if request is not None:
        out[EL:] = request
    return out


def h3_norm_params(w, scale, shift) -> np.ndarray:
    """An "rms2" run's four elements (bf16 [4, 2688]; the planner adds a slack element on each side: "n_par": 4, "idx":
    {"scale": 0, "shift": 2}): S = w (1 + scale) folded in fp32 and rounded once, then shift, each as its two halves.
    w the norm's weight, (scale, shift) the modulation of the rows' modality (5376 each)."""
    s = np.asarray(w, np.float32) * (np.float32(1) + np.asarray(scale, np.float32))
    return bf(np.concatenate([s, np.asarray(shift, np.float32)])).reshape(4, EL)


def h3_gate_params(g) -> np.ndarray:
    """A "gadd" run (bf16 [2, 2688]: "n_par": 1, "p_split": 1, "idx": {"gate": 0}, no slack): the 5376 gate's halves."""
    return bf(g).reshape(2, EL)


def h3_positions(g, n_txt: int, L: int, Hl: int, Wl: int) -> np.ndarray:
    """Positions [T, 3] (t, h, w) of rows g of [text n_txt | image], clamped as ew.cc clamps them: text row g at (g, 0, 0)
    (g < 512); image token k = g - n_txt at (L, o_h + r D, o_w + c D), (r, c) = (k // grid_w, k % grid_w) each < 512,
    grid_w = Wl / 2 (the rows past the image are padding: they only have to stay finite)."""
    g = np.asarray(g)
    pos = np.zeros((len(g), 3))
    txt = g < n_txt
    pos[txt, 0] = np.minimum(g[txt], 511)
    k = g[~txt] - n_txt
    o_h, o_w, d = h3_image_axes(Hl, Wl)
    gw = Wl // 2
    pos[~txt, 0] = L
    pos[~txt, 1] = o_h + np.minimum(k // gw, 511) * d
    pos[~txt, 2] = o_w + np.minimum(k % gw, 511) * d
    return pos


def h3_rope_ref(y, pos):
    """The model's RoPE of y [T, heads, 128] in the MODEL's channel order (float64): pair i < 48 = dims (i, i + 48) turned
    by pos[:, i // 16] f_(i % 16) (out[i] = y[i] c - y[i + 48] s, out[i + 48] = y[i + 48] c + y[i] s), dims 96-127 as
    they are."""
    ang = (pos[:, :, None] * h3_freqs()[None, None, :]).reshape(len(pos), 48)
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    lo, hi = y[..., :48], y[..., 48:96]
    return np.concatenate([lo * c - hi * s, hi * c + lo * s, y[..., 96:]], -1)


def h3_norm_ref(y, w):
    """RMSNorm per head of y [T, heads, 128] (float64), eps 1e-5, times the bf16 weight."""
    return y / np.sqrt((y ** 2).mean(-1, keepdims=True) + H3_EPS) * bf(w).astype(np.float64)


# MiniMax-H3-Video (EW_EL=2688 EW_ROPE=h3v; diffusers transformer_minimax_h3.py, the modular pipeline's
# build_packed_sequence): the image model's blocks, every h3 op as it is, over rows [text window 1024 | audio segment |
# video]: the audio segment (2 A rows padded to a multiple of 512) holds its rows at its END (from a0 = 1024 + P: channel
# 0's A latents, then channel 1's), the video's F x grid_h x grid_w tokens follow from v0 = 1024 + seg (frame-major, then
# row-major), padded to a multiple of 512. The RoPE is the image model's (h3_perm's packing, blocks t, h, w of 16 pairs,
# the model's float32 inv_freq) at the video model's positions: text row j at (j, 0, 0); audio latent i of channel ch at
# (L + i, 0, w_ch), w_0 = o_w the width grid's first point, w_1 = o_w + (grid_w - 1) D its last; video token (f, r, c) at
# (L + 5/3 S(f), o_h + r D, o_w + c D), S(f) = 17 (f // 5) + S5[f % 5] the pixel frames before latent frame f (the VAE's
# 17-frame chunks of 5 latents). qk "h3v" composes every row's turn in the core from the static BIT tables (element 0,
# k < 11) and the request element (element 1, h3v_rope_request), which also holds the row layout: one dispatch per q / k
# element pair turns all three row ranges.
H3V_TXT = 1024                       # the text window (rows [L, 1024) are its padding)
H3V_SEG = 512                        # the audio segment's and the video rows' padding granule
H3V_TBITS = 11                       # element 0's BIT[k]: rows of the text window and the audio segment, audio latents < 2048
H3V_DBITS = 9                        # DBIT[k]: grid rows and columns < 512
H3V_FBITS = 5                        # FBIT[k]: five-latent chunks q < 32 (latent frames < 160)
H3V_S5 = (0, 1, 5, 9, 13)            # pixel frames before latent frame 5 q + m within its chunk
H3V_FPS, H3V_AUDIO_RATE = 24, 40     # video frames and audio latents a second
# The request element (fp32 / int32 words as raw bits in bf16 slots, zeros after H3V_REQ_WORDS): int32 words 0-15 (H3V_HDR,
# then zeros), fp32 tables of 32 words (cos[16] | sin[16]) from word 16
H3V_HDR = ("grid_w", "grid_h", "tpf", "F", "A", "P", "n_txt", "a0", "v0", "N", "L")
H3V_T_LT, H3V_T_BH, H3V_T_BW, H3V_T_BWR = 16, 48, 80, 112
H3V_T_DBIT = 144                                     # + 32 k, k < 9
H3V_T_FBIT = H3V_T_DBIT + 32 * H3V_DBITS             # 432, + 32 k, k < 5
H3V_T_FS5 = H3V_T_FBIT + 32 * H3V_FBITS              # 592, + 32 m, m < 5
H3V_REQ_WORDS = H3V_T_FS5 + 32 * len(H3V_S5)         # 752 (3008 bytes)


def h3v_audio_latents(F: int) -> int:
    """A, the audio latents of a channel for F = 5 n + 2 latent frames: 17 n + 5 pixel frames at 24 fps, 40 latents a
    second, rounded (the pipeline's audio_latent_num_frames)."""
    n = (F - 2) // 5
    assert F == 5 * n + 2 and n >= 0, f"latent frames are 5 n + 2, got {F}"
    return int(round((17 * n + 5) / H3V_FPS * H3V_AUDIO_RATE))


def h3v_layout(F: int, grid_h: int, grid_w: int, A: int, n_txt: int = H3V_TXT, seg: int | None = None) -> dict:
    """A request's rows: the text window [0, n_txt), the audio segment [n_txt, n_txt + seg) (seg: 2 A rounded up to
    H3V_SEG unless given) whose 2 A rows are its last (from a0 = n_txt + P), the video's N = F tpf tokens (tpf = grid_h
    grid_w) from v0 = n_txt + seg, padded to N_b (a multiple of H3V_SEG); M = n_txt + seg + N_b rows."""
    N, tpf = F * grid_h * grid_w, grid_h * grid_w
    seg = seg if seg is not None else max(H3V_SEG, -(-2 * A // H3V_SEG) * H3V_SEG)
    P = seg - 2 * A
    assert P >= 0 and 1 <= A < 2048 and n_txt + P <= 2048 and F >= 1 and 1 <= grid_w < 512 and 1 <= grid_h < 512, \
        (F, grid_h, grid_w, A, n_txt, seg)
    N_b = -(-N // H3V_SEG) * H3V_SEG
    return {"grid_w": grid_w, "grid_h": grid_h, "tpf": tpf, "F": F, "A": A, "P": P, "n_txt": n_txt, "a0": n_txt + P,
            "v0": n_txt + seg, "N": N, "seg": seg, "N_b": N_b, "M": n_txt + seg + N_b}


def h3v_rope_request(L: int, F: int, Hl: int, Wl: int, A: int, n_txt: int = H3V_TXT,
                     seg: int | None = None) -> np.ndarray:
    """The qk run's request element for "rope": "h3v" (EL bf16 slots holding fp32 / int32 words as raw bits, zeros past
    word H3V_REQ_WORDS), which the host writes into every block's qk run per request. L: the prompt's tokens (1 ..
    n_txt); F: latent frames; Hl x Wl: the latent (px / 16 = 2 grid_h x 2 grid_w); A: audio latents a channel; n_txt,
    seg: the text window and the audio segment (h3v_layout).
    int32 words 0-15: grid_w, grid_h, tpf = grid_h grid_w, F, A, P, n_txt, a0 = n_txt + P, v0 = n_txt + seg, N = F tpf,
    L, then 0 (the kernel reads grid_w, tpf, A, a0 and v0). fp32 from word 16, 32 words each, cos[16] then sin[16] of
    p f_j (f_j the model's float32 inv_freq as float64, the angle p f_j in float64, cos / sin rounded to float32 once):
    LT (word 16) p = L; BH (48) p = o_h; BW (80) p = o_w; BWR (112) p = o_w + (grid_w - 1) D; DBIT[k] (144 + 32 k, k < 9)
    p = 2^k D; FBIT[k] (432 + 32 k, k < 5) p = 85 2^k / 3; FS5[m] (592 + 32 m, m < 5) p = 5 S5[m] / 3, S5 = (0, 1, 5, 9,
    13). s = sqrt(Hl Wl), D = 64 / s, o_h = 16 (1 - Hl / s), o_w = 16 (1 - Wl / s) (h3_image_axes), all in float64."""
    lay = h3v_layout(F, Hl // 2, Wl // 2, A, n_txt, seg)
    assert 1 <= L <= n_txt and Hl % 2 == 0 and Wl % 2 == 0, (L, Hl, Wl)
    f = h3_freqs()
    o_h, o_w, d = h3_image_axes(Hl, Wl)
    gw = Wl // 2
    ps = [float(L), o_h, o_w, o_w + (gw - 1) * d]
    ps += [2.0 ** k * d for k in range(H3V_DBITS)]
    ps += [2.0 ** k * 85.0 / 3.0 for k in range(H3V_FBITS)]
    ps += [5.0 * s / 3.0 for s in H3V_S5]
    tab = np.zeros(H3V_REQ_WORDS, np.float32)
    tab[16:] = np.concatenate([np.concatenate([np.cos(p * f), np.sin(p * f)]) for p in ps]).astype(np.float32)
    hdr = tab[:16].view(np.int32)
    hdr[:len(H3V_HDR)] = [L if k == "L" else lay[k] for k in H3V_HDR]
    out = np.zeros(EL, dtype=bfloat16)
    assert 2 * tab.size <= EL, (tab.size, EL)
    out[:2 * tab.size] = tab.view(np.uint16).view(bfloat16)
    return out


def h3v_text_tables() -> np.ndarray:
    """fp32 [352]: BIT[k] = cos[16], sin[16] of 2^k f, k < 11 (h3_text_tables' nine, then two more)."""
    f = h3_freqs()
    return np.concatenate([np.concatenate([np.cos(2.0 ** k * f), np.sin(2.0 ** k * f)])
                           for k in range(H3V_TBITS)]).astype(np.float32)


def h3v_qk_params(wq, wk, request: np.ndarray | None = None) -> np.ndarray:
    """dit_ew qk parameter run for "rope": "h3v" (two elements of 2688 bf16, "n_par": 2; the planner adds a slack element
    on each side): h3_qk_params' with BIT[k] for k < 11 in the static element (wq, wk in the packed order in bf16 slots
    0-255, the tables from slot 256; its first nine are h3's, so the run serves "h3" and "h3_norm" too), element 1 the
    request's (h3v_rope_request; zeros unless given)."""
    tab = h3v_text_tables().view(np.uint16).view(bfloat16)
    out = np.zeros(2 * EL, dtype=bfloat16)
    assert 2 * H3_HD + tab.size <= EL, (tab.size, EL)
    out[:H3_HD], out[H3_HD:2 * H3_HD] = bf(wq), bf(wk)
    out[2 * H3_HD:2 * H3_HD + tab.size] = tab
    if request is not None:
        out[EL:] = request
    return out


def h3v_positions(g, L: int, F: int, Hl: int, Wl: int, A: int, n_txt: int = H3V_TXT,
                  seg: int | None = None) -> np.ndarray:
    """Positions [T, 3] (t, h, w), float64, of rows g as qk "h3v" turns them (ew.cc h3v_rope_token): a row < a0 (the
    text window, then the audio segment's padding) at (min(g, 2047), 0, 0); audio row a0 + k (k < 2 A), channel ch = k
    // A, latent i = k - ch A, at (L + min(i, 2047), 0, o_w + ch (grid_w - 1) D); video row v0 + k, f = k // tpf, (r, c)
    = divmod(k % tpf, grid_w), q = min(f // 5, 31), m = f % 5, at (L + 85 / 3 q + 5 / 3 S5[m], o_h + min(r, 511) D, o_w
    + min(c, 511) D). On the model's rows these are its positions (build_packed_sequence); rows past the video continue
    its frames (padding: they only have to stay finite)."""
    lay = h3v_layout(F, Hl // 2, Wl // 2, A, n_txt, seg)
    o_h, o_w, d = h3_image_axes(Hl, Wl)
    a0, v0, gw, tpf = lay["a0"], lay["v0"], lay["grid_w"], lay["tpf"]
    g = np.asarray(g, np.int64)
    pos = np.zeros((g.size, 3))
    txt, aud, vid = g < a0, (g >= a0) & (g < v0), g >= v0
    pos[txt, 0] = np.clip(g[txt], 0, 2047)
    k = g[aud] - a0
    ch = (k >= A).astype(np.int64)
    pos[aud, 0] = L + np.minimum(k - ch * A, 2047)
    pos[aud, 2] = o_w + ch * (gw - 1) * d
    k = g[vid] - v0
    f, rem = k // tpf, k % tpf
    q, m = np.minimum(f // 5, 31), f % 5
    pos[vid, 0] = L + 85.0 / 3.0 * q + 5.0 / 3.0 * np.asarray(H3V_S5, np.float64)[m]
    pos[vid, 1] = o_h + np.minimum(rem // gw, 511) * d
    pos[vid, 2] = o_w + np.minimum(rem % gw, 511) * d
    return pos


# LTX-2.5 (EW_EL=2048 EW_ROPE=ltx; diffusers transformer_ltx2.py), the video stream: hidden 4096 = two elements of 16
# heads of 128. Every norm has eps 1e-6: the block norms an RMSNorm without a weight, times 1 + scale plus shift; the q / k
# norms one RMSNorm over the whole 4096 row (rms_norm_across_heads) with a weight, after the projection's bias; the final
# norm a LayerNorm without affine. Rows: the fused self-attention row QKVG [q 4096 | k 4096 | v 4096 | 32 gate logits |
# zeros] (13312), the text query row TQ [q 4096 | 32 gate logits | zeros] (5120), the text keys and values [k | v] (8192),
# FF rows 16384, ZF rows 4608 (proj_out's ones column at 4096), LAT rows 512 (the ones column at 128), V rows 1024. The
# RoPE is "split" (apply_split_rotary_emb: rotate-half within each head, dims d and d + 64) with 2048 pairs a row, pairs
# 0 and 1 the identity, pair 2 + 3 k + a turned by axis a (t, h, w) at frequency k < 682, head h owning pairs 64 h ..
# 64 h + 63: every head turns its own frequencies, so the turns are a per-token table the host writes once per request
# (ltx_rope_table), not built in the core.
LTX_D = 4096
LTX_HD = 128
LTX_EPS = 1e-6
LTX_QKVG_LD, LTX_G_COL = 13312, 12288    # QKVG and its gate logits' column
LTX_TQ_LD, LTX_TQ_G_COL = 5120, 4096     # TQ and its gate logits' column
LTX_FF = 16384
LTX_ZF_LD = 4608
LTX_THETA = 10000.0                      # rope_theta
LTX_MAX_POS = (20, 2048, 2048)           # pos_embed_max_pos, base_height, base_width
LTX_VAE_SCALE = (8, 32, 32)              # vae_scale_factors; causal_offset 1
LTX_SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)   # the distilled schedule


def ltx_norm_params(scale, shift) -> np.ndarray:
    """A block norm's run (also the final LayerNorm's and mod's): bf16 [4, 2048] = S (two halves) then H (two halves),
    S = 1 + scale folded in fp32 and rounded once (the model rounds its 1 + scale to bf16 the same way), H = shift. rms2 /
    ln2: the planner adds a slack element on each side ("n_par": 4, "idx": {"scale": 0, "shift": 2}); mod reads the same
    four elements as a p_split run ("n_par": 2, "p_split": 1, "idx": {"scale": 0, "shift": 1})."""
    s = np.float32(1) + np.asarray(scale, np.float32)
    return bf(np.concatenate([s, np.asarray(shift, np.float32)])).reshape(4, EL)


def ltx_qk_norm_params(w, b) -> np.ndarray:
    """The q / k norm's run (rms2 with a bias): bf16 [4, 2048] = w (norm_q / norm_k's weight, two halves) then b (to_q /
    to_k's bias, two halves); the planner adds a slack element on each side ("n_par": 4, "idx": {"scale": 0, "bias":
    2})."""
    return bf(np.concatenate([np.asarray(w, np.float32), np.asarray(b, np.float32)])).reshape(4, EL)


def ltx_gate_params(g, bias=None) -> np.ndarray:
    """A gadd run (p_split, no slack): bf16 [2, 2048] = the 4096 gate's halves ("n_par": 1, "idx": {"gate": 0}), or [4,
    2048] with the output projection's bias after them ("n_par": 2, "idx": {"gate": 0, "bias": 1})."""
    v = [np.asarray(g, np.float32)] + ([] if bias is None else [np.asarray(bias, np.float32)])
    return bf(np.concatenate(v)).reshape(-1, EL)


def ltx_hgate_params(b_v, b_g) -> np.ndarray:
    """An hgate run (p_split, no slack): bf16 [4, 2048] = to_v's bias (two halves), then the gate bias (to_gate_logits'
    32 values) as two elements whose first 16 values are heads 0-15 and 16-31 ("n_par": 2, "idx": {"bias": 0, "gate":
    1})."""
    out = np.zeros((4, EL), bfloat16)
    out[:2] = bf(b_v).reshape(2, EL)
    g = bf(b_g).reshape(2, LTX_D // LTX_HD // 2)
    out[2, :g.shape[1]], out[3, :g.shape[1]] = g[0], g[1]
    return out


def ltx_rope_freqs() -> np.ndarray:
    """[682] float32: the model's frequencies (LTX2AudioVideoRotaryPosEmbed, rope_double_precision): theta^linspace(0, 1,
    682) in float64 (torch's linspace: the first half from the start, the second from the end), times pi, / 2, rounded
    to float32."""
    n = LTX_D // 6
    step = 1.0 / (n - 1)
    i = np.arange(n, dtype=np.float64)
    lin = np.where(i < n // 2, i * step, 1.0 - step * (n - 1 - i))
    return (LTX_THETA ** lin * np.pi / 2.0).astype(np.float32)


def ltx_video_grid(F: int, H: int, W: int, fps: float = 24.0) -> np.ndarray:
    """[F H W, 3] float32: the latent tokens' positions (t, h, w) in (f, h, w) row-major order as fractions of
    (20, 2048, 2048), in the model's float32 arithmetic (prepare_video_coords and the forward's midpoint): pixel bounds
    [8 f, 8 f + 8) shifted by 1 - 8 and clamped at 0 then / fps for the time, [32 h, 32 h + 32) and [32 w, 32 w + 32) in
    space; the midpoint; / max_pos. Frame 0 is at 0.5 / 24 s, frame f at (8 f - 3) / 24 s."""
    f, h, w = np.meshgrid(np.arange(F, dtype=np.float32), np.arange(H, dtype=np.float32),
                          np.arange(W, dtype=np.float32), indexing="ij")
    out = []
    for axis, g in enumerate((f, h, w)):
        s0 = g.reshape(-1) * np.float32(LTX_VAE_SCALE[axis])
        s1 = (g.reshape(-1) + np.float32(1)) * np.float32(LTX_VAE_SCALE[axis])
        if axis == 0:
            s0 = np.maximum(s0 + np.float32(1) - np.float32(8), np.float32(0)) / np.float32(fps)
            s1 = np.maximum(s1 + np.float32(1) - np.float32(8), np.float32(0)) / np.float32(fps)
        out.append(((s0 + s1) / np.float32(2)) / np.float32(LTX_MAX_POS[axis]))
    return np.stack(out, 1).astype(np.float32)


def ltx_rope_angles(F: int, H: int, W: int, fps: float = 24.0) -> np.ndarray:
    """[F H W, 2048] float32: every pair's angle, (2 grid_a - 1) f_k in float32 as the model computes it, pair 2 + 3 k +
    a for axis a and frequency k; pairs 0 and 1 (the padding) 0."""
    ang = (ltx_video_grid(F, H, W, fps)[:, :, None] * np.float32(2) - np.float32(1)) * ltx_rope_freqs()[None, None, :]
    out = np.zeros((F * H * W, LTX_D // 2), np.float32)
    out[:, 2:] = ang.transpose(0, 2, 1).reshape(F * H * W, -1)
    return out


def ltx_rope_table(F: int, H: int, W: int, rows: int | None = None, fps: float = 24.0) -> np.ndarray:
    """rope_tab's table, bf16 [rows, 4096], which the host writes once per request: row t = token t's [cos 1024 | sin
    1024] of pairs 0-1023 (heads 0-15: element 0), then of pairs 1024-2047 (heads 16-31: element 1); pair 64 h + d turns
    dims d and d + 64 of head h. cos / sin of the model's float32 angles (ltx_rope_angles) to float32, then bf16. Rows
    past the F H W tokens (the bucket's padding) are the identity."""
    n = F * H * W
    rows = rows or n
    ang = ltx_rope_angles(F, H, W, fps).astype(np.float64)
    c = np.ones((rows, LTX_D // 2), np.float32)
    s = np.zeros((rows, LTX_D // 2), np.float32)
    c[:n], s[:n] = np.cos(ang), np.sin(ang)
    h = LTX_D // 4
    return bf(np.concatenate([c[:, :h], s[:, :h], c[:, h:], s[:, h:]], 1))


def ltx_rope_ref(y, ang):
    """The model's split RoPE of y [T, 32, 128] (float64) by angles [T, 2048] (pair 64 h + d of head h): out[d] = y[d] c
    - y[d + 64] s, out[d + 64] = y[d + 64] c + y[d] s, at the exact cos / sin of the angles."""
    a = np.asarray(ang, np.float64).reshape(len(ang), LTX_D // LTX_HD, LTX_HD // 2)
    c, s = np.cos(a), np.sin(a)
    lo, hi = y[..., :LTX_HD // 2], y[..., LTX_HD // 2:]
    return np.concatenate([lo * c - hi * s, hi * c + lo * s], -1)


def ltx_gelu_ref(x):
    """The tanh-approximate GELU (torch gelu(approximate="tanh")), float64."""
    x = np.asarray(x, np.float64)
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


# ew.cc lgelu32: relu(x) + a P(t), a = min(|x|, 4.5), P by interval (t = a below 2, a - 2 from 2): -Phi_t(-a) to degree 6
LTX_GELU_C = ((-0.4997609555721283, 0.39602452516555786, 0.011836303398013115, -0.0886925533413887,
               0.019606877118349075, 0.0032966940198093653, -0.0011250207899138331),
              (-0.02270601876080036, 0.05459735542535782, -0.0555298775434494, 0.030268356204032898,
               -0.009201307781040668, 0.0014524701982736588, -9.045760816661641e-05))


def ltx_gelu_model(x):
    """ew.cc lgelu32's arithmetic on bf16 inputs (fp32 accumulators, the running value as bf16 hi + lo), before the
    result is rounded to bf16: float32."""
    r = lambda v: np.asarray(v, np.float32).astype(bfloat16).astype(np.float32)  # noqa: E731
    x = np.asarray(x, np.float32)
    a = np.minimum(np.abs(x), np.float32(4.5))
    m = a >= 2
    t = np.where(m, a - np.float32(2), a).astype(np.float32)
    c0, c1 = LTX_GELU_C
    p = np.where(m, np.float32(c1[-1]), np.float32(c0[-1])).astype(np.float32)
    for k in range(len(c0) - 2, -1, -1):
        hi = r(p)
        p = (np.where(m, np.float32(c1[k]), np.float32(c0[k])).astype(np.float32) + hi * t) + r(p - hi) * t
    hi = r(p)
    return (np.maximum(x, 0) + hi * a) + r(p - hi) * a


# Anima (Cosmos-Predict2, one frame): three RoPE axes of 22, 21 and 21 pairs (t, h, w); t = 0, so
# its pairs 0-21 are never turned. theta 10000 * 4^(42/40) for h and w (the model's extrapolation
# ratio 4). ew.cc turns interleaved pairs: the model's split-half pair (i, i + 64) is packed as
# dims (2i, 2i + 1) (anima_pipeline.py permutes q's and k's output channels).
ANIMA_PAIRS = (22, 21, 21)
ANIMA_THETA = 10000.0 * 4.0 ** (42 / 40)
#              (axis 0 = h / 1 = w, first pair of the axis, first lane, pairs), blocks 1, 2, 2, 3
ANIMA_TABLES = ((0, 0, 6, 10), (0, 10, 0, 11), (1, 0, 11, 5), (1, 5, 0, 16))
ANIMA_TABLE = (4 + 8 + 8) * 32    # floats: levels 64a (a < 4), 8b, c


def anima_freqs() -> np.ndarray:
    """The 21 frequencies of the h axis (and of w)."""
    return 1.0 / (ANIMA_THETA ** (np.arange(0, 42, 2, dtype=np.float64) / 42))


def anima_rope_tables() -> np.ndarray:
    """fp32 [4 * 640]: per table the levels (64a, a < 4), (8b), (c): cos[16], sin[16] each."""
    t = np.zeros(len(ANIMA_TABLES) * ANIMA_TABLE, dtype=np.float32)
    for k, (_, pair0, lane0, n) in enumerate(ANIMA_TABLES):
        f = np.zeros(16)
        f[lane0:lane0 + n] = anima_freqs()[pair0:pair0 + n]
        o = k * ANIMA_TABLE
        for step, count in ((64, 4), (8, 8), (1, 8)):
            for i in range(count):
                t[o:o + 16], t[o + 16:o + 32] = np.cos(i * step * f), np.sin(i * step * f)
                o += 32
    return t


def anima_qk_params(wq, wk) -> np.ndarray:
    """dit_ew qk parameter block for "rope": "anima": wq, wk, then the tables from bf16 slot 256
    (they do not fit the two elements after the weights at EL 2048)."""
    tab = anima_rope_tables().view(np.uint16).view(bfloat16)
    out = np.zeros(3 * EL, dtype=bfloat16)
    assert 2 * HD + tab.size <= out.size, (tab.size, EL)
    out[:HD], out[HD:2 * HD] = bf(wq), bf(wk)
    out[2 * HD:2 * HD + tab.size] = tab
    return out


def anima_rope_ref(y, g, grid_w, n_img):
    """Interleaved RoPE of y [..., 128] (float64) for rows g of [image | padding]: image row
    (0, g // grid_w, g % grid_w), the identity after it."""
    g = np.asarray(g)
    img = g < n_img
    h, w = np.where(img, g // grid_w, 0), np.where(img, g % grid_w, 0)
    f = anima_freqs()
    ang = np.concatenate([np.zeros((len(g), ANIMA_PAIRS[0])), np.outer(h, f), np.outer(w, f)], axis=1)
    cos = np.repeat(np.cos(ang), 2, axis=1)[:, None, :]
    sin = np.repeat(np.sin(ang), 2, axis=1)[:, None, :]
    swap = np.stack([-y[..., 1::2], y[..., 0::2]], axis=-1).reshape(y.shape)
    return y * cos + swap * sin


# ew.cc's GELU (EW_ANIMA): relu(x) + a * poly(a), a = min(|x|, 4), poly = -Phi(-a) to degree 6.
GELU_C = (-0.4990483522415161, 0.3853737711906433, 0.05017339810729027, -0.14475251734256744,
          0.05918065086007118, -0.010195006616413593, 0.0006612308789044619)


def gelu_ref(x):
    """The exact (erf) GELU, float64."""
    import math
    x = np.asarray(x, np.float64)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def gelu_model(x):
    """ew.cc gelu32's arithmetic on bf16 inputs (fp32 accumulators, the running value as bf16
    hi + lo), before the result is rounded to bf16: float32."""
    r = lambda v: np.asarray(v, np.float32).astype(bfloat16).astype(np.float32)  # noqa: E731
    x = np.asarray(x, np.float32)
    a = np.minimum(np.abs(x), np.float32(4))
    p = np.full_like(a, np.float32(GELU_C[-1]))
    for c in GELU_C[-2::-1]:
        hi = r(p)
        p = (np.float32(c) + hi * a) + r(p - hi) * a
    hi = r(p)
    return (np.maximum(x, 0) + hi * a) + r(p - hi) * a


REF_T = 10                        # diffusers' time coordinate of an edit's first reference


def rope_ref(y, g, n_txt, grid_w):
    """Interleaved 4-axis RoPE of y [..., 128] (float64) for global token indices g:
    text (0, 0, 0, l), generated (0, h, w, 0), then reference (REF_T, h, w, 0)."""
    f = rope_freqs()
    pos = np.zeros((len(g), 4))
    txt = g < n_txt
    pos[txt, 3] = g[txt]
    k = g[~txt] - n_txt
    ref = k >= grid_w * grid_w
    k = np.where(ref, k - grid_w * grid_w, k)
    pos[~txt, 0] = np.where(ref, REF_T, 0)
    pos[~txt, 1], pos[~txt, 2] = k // grid_w, k % grid_w
    ang = np.concatenate([np.outer(pos[:, a], f) for a in range(4)], axis=1)   # [T, 64]
    cos = np.repeat(np.cos(ang), 2, axis=1)[:, None, :]
    sin = np.repeat(np.sin(ang), 2, axis=1)[:, None, :]
    rot = np.stack([-y[..., 1::2], y[..., 0::2]], axis=-1).reshape(y.shape)
    return y * cos + rot * sin


def ln(x, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + eps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", required=True,
                    choices=["ln_mod", "res_ln_mod", "qk", "swiglu", "euler", "silu",
                             "rms", "res_rms", "res_ln_unit", "qk_qwen", "qk_zimage",
                             "qk_anima", "qnorm_anima", "gelu", "qk_flux3", "qk_qwen_flux3",
                             "qk_krea", "qk_krea_k", "rms2_krea", "gadd_krea", "sigmul_krea",
                             "qk_moss", "rms_shift", "res_rms_shift", "qk_qwen21_text", "qk_qwen21_image",
                             "qk_qwen_vl", "qk_qwen21_prefix",
                             "rms2_ideogram", "ln2_ideogram", "euler2_ideogram", "euler_ideogram", "qk_ideogram",
                             "res_rms_shift_unit", "res_rms_gate", "qk_acestep", "qnorm_acestep", "euler1_acestep",
                             "euler_acestep", "rms2_h3", "gadd_h3", "euler_h3", "qk_h3", "rms2_ltx", "qknorm_ltx",
                             "ln2_ltx", "mod_ltx", "gadd_ltx", "rope_ltx", "hgate_ltx", "gelu_ltx", "euler_ltx",
                             "qk_h3v", "qk_heartmula"])
    ap.add_argument("--ld", type=int, default=None,
                    help="rms / res_rms / res_ln_unit: the buffers' row stride, wider than the element "
                         "(Z-Image: 4096 over the 3840 element); the columns past it are not the kernel's. Also "
                         "rms_shift / res_rms_shift / res_rms_shift_unit / res_rms_gate / euler1_acestep (ACE-Step "
                         "1.5 XL: 3072 over the 2560 element)")
    ap.add_argument("--y-ld", type=int, default=None,
                    help="res_rms_shift / res_rms_shift_unit / res_rms_gate: Y's row stride (ACE-Step 1.5 XL's final "
                         "norm: ZF, 3584, its ones column at 2560 and the rest preset, which the op must leave); "
                         "rms2_h3: N1's (default 6144)")
    ap.add_argument("--W", type=int, default=None,
                    help="rms / res_rms: the norm's width (default 2560); rms_shift / res_rms_shift: the same (default "
                         "the element; HeartMuLa's rows of 1536 in elements of 3072)")
    ap.add_argument("--hd", type=int, default=128, choices=[64, 128], help="qk_heartmula: the model's head width")
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build", default=None, help="build dir: write run.cfg against it")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--edit", action="store_true",
                    help="qk: an edit's [text | generated | reference] sequence at 512² "
                         "(grid 32, T = 512 + 2 x 1024)")
    ap.add_argument("--inplace", action="store_true",
                    help="rms2_ideogram: the output is X itself (res_rms_shift / res_rms_shift_unit / res_rms_gate: Z "
                         "is)")
    ap.add_argument("--dt", type=float, default=1.0, help="euler2_ideogram: 1 (a residual add, in place), 0 (a copy)")
    ap.add_argument("--elem", type=int, default=0, help="qk_ideogram: the q / k element (0: heads 0-8, 1: 9-17)")
    ap.add_argument("--grid-w", type=int, default=32, help="qk_ideogram: the image's width in tokens")
    ap.add_argument("--ref-base", type=int, default=0,
                    help="qk_ideogram: an edit's reference part -- the BASE table of this position (the prompt's "
                         "length b), rows [--n-txt padding rows | reference tokens at (b, b + h, b + w)]")
    ap.add_argument("--n-txt", type=int, default=None, help="qk_ideogram: the split row (default 512)")
    ap.add_argument("--tok0", type=int, default=0, help="qk_acestep: the first row's position")
    ap.add_argument("--kv", action="store_true",
                    help="qnorm_acestep: the condition's [k | v] rows (8 heads normed, 8 copied; XL: the k heads "
                         "alone, v not read) instead of q rows")
    ap.add_argument("--lat-ld", type=int, default=512, help="euler_acestep: the latent rows' stride")
    ap.add_argument("--lat-off", type=int, default=0, help="euler_acestep: the latent's first column in its row")
    ap.add_argument("--v-ld", type=int, default=512, help="euler_acestep: the velocity rows' stride")
    ap.add_argument("--grid-h", type=int, default=None,
                    help="qk_h3: the image's height in tokens (default: the image rows / --grid-w)")
    ap.add_argument("--L", type=int, default=326,
                    help="qk_h3 / qk_h3v: the prompt's tokens (the media rows' first t position)")
    ap.add_argument("--norm", action="store_true", help="qk_h3: \"h3_norm\", the per-head RMSNorm alone")
    ap.add_argument("--moss-ref", action="store_true",
                    help="qk_moss: an edit's reference part (tok0 MOSS_REF, two references of 20 x 12 tokens)")
    ap.add_argument("--head", type=int, default=0, help="euler_h3: the step s (its PDD head's columns 128 s.., its dt)")
    ap.add_argument("--grid", default=None,
                    help="rope_ltx: the latent grid F,H,W whose tokens fill the rows (default by T: 1024 -> 7,9,16 "
                         "(512x288, 49 frames: 1008 tokens), 3072 -> 7,16,24, 4096 -> 4,32,32, else T,1,1)")
    ap.add_argument("--g-ld", type=int, default=None, help="hgate_ltx: the gate logits' row stride (QKVG's 13312)")
    ap.add_argument("--g-col", type=int, default=None, help="hgate_ltx: the first gate logit's column (QKVG's 12288)")
    ap.add_argument("--no-bias", action="store_true", help="gadd_ltx / hgate_ltx: without the bias vector")
    ap.add_argument("--video", default="12,9,16",
                    help="qk_h3v: the video's latent frames, grid rows and grid columns F,H,W (default 12,9,16: 512x288, "
                         "39 frames, M 3584; 37,9,16: 512x288, 124 frames, M 7168)")
    ap.add_argument("--audio", type=int, default=None, help="qk_h3v: audio latents a channel (default the model's for F)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    op = a.op
    T = a.T or {"silu": 16, "euler": 4096}.get(op, 2560 if a.edit else 4608)
    row = lambda T_, off=0, ld=EL, E=1: {"off": off, "ld": ld, "T": T_, "E": E}  # noqa: E731
    pvec = lambda n: (rng.standard_normal((n, EL)) * 0.5).astype(np.float32)  # noqa: E731
    bufs, ref, spec = {}, {}, {"op": op}
    out_ld = None                          # the outputs' row stride where it is not the reference's width
    # Ideogram tests: run.cfg's buffer arguments where outputs alias inputs or one another ("args"), the buffers
    # reloaded before every run ("reload", in place) and what is dumped as <name>.out ("dump"); the spec's sizes
    # (size_over) and ref.npz's init_<k> (an output's columns past the reference must keep these values)
    harness, size_over, extra = None, None, {}

    def with_pad(p):
        """P = [pad, p..., pad]: dit_ew reads one vector either side of the run."""
        return np.concatenate([np.zeros(EL, bfloat16), bf(p).reshape(-1), np.zeros(EL, bfloat16)])

    def widen(m, ld):
        """m [T, EL] in rows ld apart, junk in the columns past EL (ACE-Step 1.5 XL's rows of 3072): the op must
        neither use nor write them"""
        if ld == m.shape[1]:
            return m
        w = bf(rng.standard_normal((m.shape[0], ld)) * 3)
        w[:, :m.shape[1]] = m
        return w

    def res_out(ld):
        """Y and Z of the residual norms: rows ld apart; Y --y-ld apart (ACE-Step 1.5 XL's final norm into ZF, preset
        with its ones column at EL and junk after it, which the op must leave); with --inplace Z is X itself (the
        planner's residual stream). (views, size_over, harness, extra), the last three None / {} for plain buffers."""
        y_ld = a.y_ld or ld
        views = {"y": row(T, ld=y_ld), "z": row(T, ld=ld)}
        if y_ld == ld and not a.inplace:
            return views, None, None, {}
        sz = {"X": T * ld, "B": T * ld, "P": int(np.asarray(bufs["P"]).size), "Y": T * y_ld, "Z": T * ld}
        h = {"args": "X B P Y X" if a.inplace else "X B P Y Z", "dump": {"Y": "Y", "Z": "X" if a.inplace else "Z"}}
        ex = {"ld_Y": np.array(y_ld), "ld_Z": np.array(ld)}
        if a.inplace:
            h["reload"] = ["X"]
            ex["init_Z"] = np.asarray(bufs["X"]).astype(np.float32)
        if y_ld != ld:
            y0 = bf(rng.standard_normal((T, y_ld)) * 3)
            y0[:, EL] = 1.0
            bufs["Y"] = y0
            h["init"] = ["Y"]
            ex["init_Y"] = y0.astype(np.float32)
        return views, sz, h, ex

    if op == "ln_mod":
        x = bf(rng.standard_normal((T, EL)) * 2 + rng.standard_normal((T, 1)))
        p = pvec(2)                                     # shift, scale
        bufs = {"X": x, "P": with_pad(p)}
        spec |= {"a": row(T), "y": row(T), "p_off": EL, "n_par": 2,
                 "idx": {"shift": 0, "scale": 1}}
        ps = bf(p).astype(np.float64)
        ref["Y"] = ln(x.astype(np.float64)) * (1 + ps[1]) + ps[0]
    elif op == "res_ln_mod":
        x = bf(rng.standard_normal((T, EL)) * 4)
        y = bf(rng.standard_normal((T, EL)))
        p = pvec(3)                                     # gate, shift, scale
        bufs = {"X": x, "B": y, "P": with_pad(p)}
        spec |= {"a": row(T), "b": row(T), "y": row(T), "z": row(T), "p_off": EL, "n_par": 3,
                 "idx": {"gate": 0, "shift": 1, "scale": 2}}
        ps = bf(p).astype(np.float64)
        xn = x.astype(np.float64) + ps[0] * y.astype(np.float64)
        ref["Z"] = xn
        ref["Y"] = ln(bf(xn).astype(np.float64)) * (1 + ps[2]) + ps[1]
    elif op == "qk":
        qkv = bf(rng.standard_normal((T, 3 * EL)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        n_txt, grid_w = 512, 32 if a.edit else 64
        bufs = {"X": qkv, "B": qkv, "P": with_pad(qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, 0, 3 * EL), "b": row(T, EL, 3 * EL), "y": row(T), "z": row(T),
                 "p_off": EL, "n_par": 3, "tok0": 0, "n_txt": n_txt, "grid_w": grid_w,
                 "heads": EL // HD}
        g = np.arange(T)
        for name, cols, w in (("Y", slice(0, EL), wq), ("Z", slice(EL, 2 * EL), wk)):
            h = qkv[:, cols].astype(np.float64).reshape(T, EL // HD, HD)
            hn = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            ref[name] = rope_ref(hn, g, n_txt, grid_w).reshape(T, EL)
    elif op == "qk_zimage":                 # Z-Image: rows [image | caption | padding], 3-axis RoPE
        spec["op"] = "qk"
        qkv = bf(rng.standard_normal((T, 3 * EL)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        grid_w, n_img, cap_pos = 70, 70 * 51, 513       # 1120 x 816 (14 pad rows), a 512 token caption
        bufs = {"X": qkv, "B": qkv, "P": with_pad(zimage_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, 0, 3 * EL), "b": row(T, EL, 3 * EL), "y": row(T), "z": row(T),
                 "p_off": EL, "n_par": 3, "tok0": 0, "n_txt": cap_pos, "grid_w": grid_w,
                 "n_img": n_img, "heads": EL // HD, "rope": "zimage"}
        g = np.arange(T)
        for name, cols, w in (("Y", slice(0, EL), wq), ("Z", slice(EL, 2 * EL), wk)):
            h = qkv[:, cols].astype(np.float64).reshape(T, EL // HD, HD)
            hn = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            ref[name] = zimage_rope_ref(hn, g, cap_pos, grid_w, n_img).reshape(T, EL)
    elif op == "qk_flux3":                  # FLUX.3 (EW_ROPE=flux3): [text 512 | image | pad] of a single
        spec["op"] = "qk"                   # block's fused row, 832 x 1184 px (52 x 74 tokens) in 4096
        T = a.T or 4608
        ld = 11 * EL                        # klein's FU row (33792): q at 0, k at EL
        qkv = bf(rng.standard_normal((T, ld)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        n_txt, grid_w = 512, 52
        bufs = {"X": qkv, "B": qkv, "P": with_pad(flux3_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, 0, ld), "b": row(T, EL, ld), "y": row(T), "z": row(T),
                 "p_off": EL, "n_par": 3, "tok0": 0, "n_txt": n_txt, "grid_w": grid_w, "n_img": 0,
                 "heads": EL // HD, "rope": "flux3"}
        g = np.arange(T)
        for name, cols, w in (("Y", slice(0, EL), wq), ("Z", slice(EL, 2 * EL), wk)):
            h = qkv[:, cols].astype(np.float64).reshape(T, EL // HD, HD)
            hn = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            ref[name] = flux3_rope_ref(hn, g, n_txt, grid_w).reshape(T, EL)
    elif op == "qk_qwen_flux3":             # FLUX.3's text encoder (EW_ROPE=flux3): Qwen3-VL, theta 5e6,
        T = a.T or 512                      # rows from n_txt = 37 (the prompt) on at position 1
        qkv = bf(rng.standard_normal((T, 2 * EL)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        ha, theta, n_txt = EL // HD, 5e6, 37
        bufs = {"X": qkv, "B": qkv, "P": with_pad(qwen_qk_params(wq, wk, theta).reshape(3, EL))}
        spec |= {"op": "qk", "rope": "qwen", "a": row(T, 0, 2 * EL), "b": row(T, EL, 2 * EL),
                 "y": row(T), "z": row(T), "p_off": EL, "n_par": 3, "heads": ha,
                 "b_q_heads": 32 - ha, "b_k_heads": 8, "n_txt": n_txt}
        f = 1.0 / (theta ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
        ang = np.outer(np.where(np.arange(T) < n_txt, np.arange(T), 1), f)
        cos = np.concatenate([np.cos(ang)] * 2, 1)[:, None, :]
        sin = np.concatenate([np.sin(ang)] * 2, 1)[:, None, :]
        x64 = qkv.astype(np.float64).reshape(T, 2 * EL // HD, HD)

        def norm_rope(hd, w):
            hn = hd / np.sqrt((hd ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            return hn * cos + np.concatenate([-hn[..., 64:], hn[..., :64]], -1) * sin

        q, k = norm_rope(x64[:, :32], wq), norm_rope(x64[:, 32:40], wk)
        ref["Y"] = q[:, :ha].reshape(T, EL)
        ref["Z"] = np.concatenate([q[:, ha:], k, x64[:, 40:]], 1).reshape(T, EL)
    elif op in ("qk_anima", "qnorm_anima"):
        # Anima (EW_EL=2048 EW_ROPE=anima): rows [image | padding] of the fused q|k|v; qnorm: the
        # cross attention's per-head RMSNorm of q alone (n_img 0: no RoPE; B is copied through)
        spec["op"] = "qk"
        T = a.T or 1024
        qkv = bf(rng.standard_normal((T, 3 * EL)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        grid_w, n_img = (62, 62 * 15) if op == "qk_anima" else (1, 0)      # 992 x 240 px: 930 tokens
        bk = EL // HD if op == "qk_anima" else 0
        bufs = {"X": qkv, "B": qkv, "P": with_pad(anima_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, 0, 3 * EL), "b": row(T, EL, 3 * EL), "y": row(T), "z": row(T),
                 "p_off": EL, "n_par": 3, "tok0": 0, "grid_w": grid_w, "n_img": n_img,
                 "heads": EL // HD, "b_k_heads": bk, "rope": "anima"}
        g = np.arange(T)
        for name, cols, w in (("Y", slice(0, EL), wq), ("Z", slice(EL, 2 * EL), wk)):
            h = qkv[:, cols].astype(np.float64).reshape(T, EL // HD, HD)
            hn = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            ref[name] = anima_rope_ref(hn, g, grid_w, n_img).reshape(T, EL)
        if not bk:
            ref["Z"] = qkv[:, EL:2 * EL].astype(np.float64)
    elif op == "gelu":                     # Anima's MLP: [T, 4 * EL] in place (EW_ROPE=anima builds)
        T = a.T or 1024
        x = bf(rng.standard_normal((T, 4 * EL)) * 2)
        bufs = {"X": x}
        spec |= {"a": row(T, 0, 4 * EL, 4), "y": row(T, 0, 4 * EL, 4)}
        ref["Y"] = gelu_ref(x)
    elif op == "swiglu":
        ff = bf(rng.standard_normal((T, 6 * EL)) * 2)
        bufs = {"X": ff, "B": ff}
        spec |= {"a": row(T, 0, 6 * EL, 3), "b": row(T, 3 * EL, 6 * EL, 3),
                 "y": row(T, 0, 3 * EL, 3)}
        g, u = ff[:, :3 * EL].astype(np.float64), ff[:, 3 * EL:].astype(np.float64)
        ref["Y"] = g / (1 + np.exp(-g)) * u
    elif op == "euler":
        rows = EL // 128                                # euler tiles: rows tokens x 128 ch
        n = -(-T // rows)
        n += (-n) % 16                                  # whole elements per core
        Tp = n * rows
        x = np.zeros((Tp, 128), bfloat16)
        x[:T] = bf(rng.standard_normal((T, 128)))
        v = np.zeros((Tp, 1024), bfloat16)
        v[:T, :128] = bf(rng.standard_normal((T, 128)))
        dt = np.float32(-0.2734)
        p = np.zeros((1, EL), dtype=np.float32)
        pb = np.zeros(EL, bfloat16)
        pb[:2] = np.array([dt], dtype=np.float32).view(np.uint16).view(bfloat16)
        bufs = {"X": x, "B": v, "P": np.concatenate([np.zeros(EL, bfloat16), pb,
                                                      np.zeros(EL, bfloat16)])}
        tile = lambda ld: {"kind": "tile24", "off": 0, "ld": ld, "n": n}  # noqa: E731
        spec |= {"a": tile(128), "b": tile(1024), "y": tile(128), "p_off": EL, "n_par": 1,
                 "real_T": T}
        ref["Y"] = x.astype(np.float64) + float(dt) * v[:, :128].astype(np.float64)
    elif op in ("rms", "res_rms"):         # Qwen3 RMSNorm over W = 2560 of the 3072 element
        W = a.W or 2560
        ld = a.ld or EL                    # a wider row: its columns past EL hold what the kernel must not touch
        junk = lambda: bf(rng.standard_normal((T, ld)) * 3)  # noqa: E731
        x = junk()
        x[:, :EL] = 0
        x[:, :W] = bf(rng.standard_normal((T, W)) * 3)
        wv = np.zeros((1, EL), np.float32)
        wv[0, :W] = rng.uniform(0.2, 2.0, W)
        spec |= {"op": "ln_mod" if op == "rms" else "res_ln_mod", "norm": "rms", "W": W,
                 "a": row(T, ld=ld), "y": row(T, ld=ld), "p_off": EL, "n_par": 1, "idx": {"scale": 0}}
        bufs = {"X": x, "P": with_pad(wv)}
        xf = x[:, :EL].astype(np.float64)
        if op == "res_rms":
            y = junk()
            y[:, :EL] = 0
            y[:, :W] = bf(rng.standard_normal((T, W)))
            bufs["B"] = y
            spec |= {"unit_gate": 1, "b": row(T, ld=ld), "z": row(T, ld=ld)}
            xf = xf + y[:, :EL].astype(np.float64)
            ref["Z"] = xf
            xf = bf(xf).astype(np.float64)
        n = xf[:, :W] / np.sqrt((xf[:, :W] ** 2).mean(-1, keepdims=True) + 1e-6)
        yref = np.zeros((T, EL))
        yref[:, :W] = bf(n).astype(np.float64) * bf(wv[0, :W]).astype(np.float64)
        ref["Y"] = yref
        out_ld = ld
    elif op == "res_ln_unit":              # Z-Image's last block: Z = A + B, Y = LN(Z) (1 + scale) + shift
        ld = a.ld or EL
        x = bf(rng.standard_normal((T, ld)) * 4)
        y = bf(rng.standard_normal((T, ld)))
        p = pvec(2)                                     # shift, scale
        bufs = {"X": x, "B": y, "P": with_pad(p)}
        spec |= {"op": "res_ln_mod", "unit_gate": 1, "a": row(T, ld=ld), "b": row(T, ld=ld),
                 "y": row(T, ld=ld), "z": row(T, ld=ld), "p_off": EL, "n_par": 2,
                 "idx": {"shift": 0, "scale": 1}}
        ps = bf(p).astype(np.float64)
        xn = x[:, :EL].astype(np.float64) + y[:, :EL].astype(np.float64)
        ref["Z"] = xn
        ref["Y"] = ln(bf(xn).astype(np.float64)) * bf(1 + ps[1]).astype(np.float64) + ps[0]
        out_ld = ld
    elif op == "qk_qwen":                  # fused q|k|v in two elements: A = the first EL / 128 q heads,
        T = a.T or 512                     # B = the other q heads, k, then v (and the row's tail) copied
        qkv = bf(rng.standard_normal((T, 2 * EL)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        ha = EL // HD                      # 24 on the 3072 element (8 q heads in B), 30 on 3840 (2)
        bufs = {"X": qkv, "B": qkv, "P": with_pad(qwen_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"op": "qk", "rope": "qwen", "a": row(T, 0, 2 * EL), "b": row(T, EL, 2 * EL),
                 "y": row(T), "z": row(T), "p_off": EL, "n_par": 3, "heads": ha,
                 "b_q_heads": 32 - ha, "b_k_heads": 8}
        f = 1.0 / (QWEN_THETA ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
        ang = np.outer(np.arange(T), f)
        cos = np.concatenate([np.cos(ang)] * 2, 1)[:, None, :]
        sin = np.concatenate([np.sin(ang)] * 2, 1)[:, None, :]

        def norm_rope(hd, w):
            hn = hd / np.sqrt((hd ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            rot = np.concatenate([-hn[..., 64:], hn[..., :64]], -1)
            return hn * cos + rot * sin

        x64 = qkv.astype(np.float64).reshape(T, 2 * EL // HD, HD)
        q = norm_rope(x64[:, :32], wq)
        k = norm_rope(x64[:, 32:40], wk)
        ref["Y"] = q[:, :ha].reshape(T, EL)
        ref["Z"] = np.concatenate([q[:, ha:], k, x64[:, 40:]], 1).reshape(T, EL)
    elif op in ("qk_krea", "qk_krea_k"):
        # Krea 2 (EW_EL=3072 EW_ROPE=krea): a main block's fused row [q 6144 | k 1536, v 1536 | gate
        # 6144] (15360), rows [image (a 47 x 32 grid) | the rest]. qk_krea: A = q heads 0-23, B = q
        # heads 24-47 (both wq); qk_krea_k: A = the gate's first element, copied through (0 heads),
        # B = k heads 0-11 (wk), then v copied
        spec["op"] = "qk"
        T = a.T or 2048
        ld = 5 * EL
        qkv = bf(rng.standard_normal((T, ld)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        grid_w, n_img = 47, 47 * 32
        k_op = op == "qk_krea_k"
        a_off, b_off = (3 * EL, 2 * EL) if k_op else (0, EL)
        bufs = {"X": qkv, "B": qkv, "P": with_pad(krea_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, a_off, ld), "b": row(T, b_off, ld), "y": row(T), "z": row(T),
                 "p_off": EL, "n_par": 3, "tok0": 0, "grid_w": grid_w, "n_img": n_img, "rope": "krea",
                 "heads": 0 if k_op else EL // HD, "b_q_heads": 0 if k_op else EL // HD,
                 "b_k_heads": 12 if k_op else 0}
        g = np.arange(T)

        def norm_rope(hd, w):
            hn = hd / np.sqrt((hd ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            return krea_rope_ref(hn, g, grid_w, n_img)

        xa = qkv[:, a_off:a_off + EL].astype(np.float64).reshape(T, EL // HD, HD)
        xb = qkv[:, b_off:b_off + EL].astype(np.float64).reshape(T, EL // HD, HD)
        if k_op:
            ref["Y"] = xa.reshape(T, EL)
            ref["Z"] = np.concatenate([norm_rope(xb[:, :12], wk), xb[:, 12:]], 1).reshape(T, EL)
        else:
            ref["Y"] = norm_rope(xa, wq).reshape(T, EL)
            ref["Z"] = norm_rope(xb, wq).reshape(T, EL)
    elif op == "rms2_krea":
        # Krea 2's modulated norm of a 6144 row read as its two elements (A, B) on one core:
        # [Y | Z] = bf16(RMSNorm(row)) * scale + shift, the run [slack, scale 6144, shift 6144, slack]
        T = a.T or 2048
        x = bf(rng.standard_normal((T, 2 * EL)) * 3 + rng.standard_normal((T, 1)))
        p = pvec(4)                                     # scale (two halves), shift (two halves)
        bufs = {"X": x, "B": x, "P": with_pad(p)}
        spec |= {"op": "res_ln_mod", "norm": "rms2", "a": row(T, 0, 2 * EL), "b": row(T, EL, 2 * EL),
                 "y": row(T), "z": row(T), "p_off": EL, "n_par": 4, "idx": {"scale": 0, "shift": 2}}
        xf = x.astype(np.float64)
        n = bf(xf / np.sqrt((xf ** 2).mean(-1, keepdims=True) + 1e-6)).astype(np.float64)
        ps = bf(p).astype(np.float64)
        yref = n * np.concatenate([ps[0], ps[1]]) + np.concatenate([ps[2], ps[3]])
        ref["Y"], ref["Z"] = yref[:, :EL], yref[:, EL:]
    elif op == "gadd_krea":
        # Krea 2's gated residual: Y = A + gate * B over 6144 rows as E = 2 views (a pair's core 0
        # gets every first half, core 1 every second), each core keeping its half of the gate
        # (p_split: the run is the 6144 vector itself)
        T = a.T or 2048
        x = bf(rng.standard_normal((T, 2 * EL)) * 4)
        y = bf(rng.standard_normal((T, 2 * EL)))
        gate = (rng.standard_normal(2 * EL) * 0.5).astype(np.float32)
        bufs = {"X": x, "B": y, "P": bf(gate)}
        spec |= {"op": "gadd", "a": row(T, 0, 2 * EL, 2), "b": row(T, 0, 2 * EL, 2),
                 "y": row(T, 0, 2 * EL, 2), "p_off": 0, "n_par": 1, "p_split": 1, "idx": {"gate": 0}}
        ref["Y"] = x.astype(np.float64) + bf(gate).astype(np.float64) * y.astype(np.float64)
    elif op == "sigmul_krea":
        # Krea 2's attention output gate: Y = A * sigmoid(B), A the attention output [T, 6144], B the
        # gate at column 9216 of the fused [T, 15360] row (E = 2 views)
        T = a.T or 2048
        o = bf(rng.standard_normal((T, 2 * EL)))
        qkvg = bf(rng.standard_normal((T, 5 * EL)) * 2)
        bufs = {"X": o, "B": qkvg}
        spec |= {"op": "sigmul", "a": row(T, 0, 2 * EL, 2), "b": row(T, 3 * EL, 5 * EL, 2),
                 "y": row(T, 0, 2 * EL, 2)}
        ref["Y"] = o.astype(np.float64) / (1 + np.exp(-qkvg[:, 3 * EL:].astype(np.float64)))
    elif op == "qk_moss":
        # MOSS-Image (EW_EL=3072 EW_ROPE=moss): the fused row [q | k | v] (9216) of rows [text 512 |
        # image], a 1536-token bucket holding a 47 x 32 grid (1504 tokens; 32 padding rows), a prompt of
        # 300 tokens. A = q (24 heads, wq), B = k (24 heads, wk)
        spec["op"] = "qk"
        T = a.T or 2048
        ld = 3 * EL
        qkv = bf(rng.standard_normal((T, ld)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        n_txt, grid_w, n_img = 300, 47, 47 * 32
        tok0 = 0
        if a.moss_ref:
            # an edit's reference part (1024 rows): two references of a 20 x 12 grid at its end, 544 padding rows
            T = a.T or 1024
            qkv = qkv[:T]
            grid_w, n_img = 20, 240
            n_txt, tok0 = T - 2 * n_img, MOSS_REF
        bufs = {"X": qkv, "B": qkv, "P": with_pad(moss_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, 0, ld), "b": row(T, EL, ld), "y": row(T), "z": row(T), "p_off": EL,
                 "n_par": 3, "tok0": tok0, "n_txt": n_txt, "grid_w": grid_w, "n_img": n_img, "rope": "moss",
                 "heads": EL // HD, "b_q_heads": 0, "b_k_heads": EL // HD}
        g = tok0 + np.arange(T)
        for name, cols, w in (("Y", slice(0, EL), wq), ("Z", slice(EL, 2 * EL), wk)):
            h = qkv[:, cols].astype(np.float64).reshape(T, EL // HD, HD)
            hn = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            ref[name] = moss_rope_ref(hn, g, n_txt, grid_w, n_img).reshape(T, EL)
    elif op == "qk_qwen_vl":
        # Qwen-Image 2.1's edit text pass (EW_EL=4096 EW_ROPE=qwen21, "rope": "qwen_vl"): Qwen3-VL-8B's fused [q | k,
        # v, pad] row of two elements over 1024 rows: the lead, two pictures of a 12 x 16 merged grid (192 vision rows
        # each) with the gap between them, then text to row 1023 (positions past 511: the long tables)
        T = a.T or 1024
        qkv = bf(rng.standard_normal((T, 2 * EL)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        n_ref, grid_w, n_img = 2, 16, 12 * 16
        bufs = {"X": qkv, "B": qkv, "P": with_pad(qwen_qk_params(wq, wk, 5e6, long=True).reshape(3, EL))}
        spec |= {"op": "qk", "rope": "qwen_vl", "a": row(T, 0, 2 * EL), "b": row(T, EL, 2 * EL),
                 "y": row(T), "z": row(T), "p_off": EL, "n_par": 3, "heads": 32, "b_q_heads": 0, "b_k_heads": 8,
                 "n_txt": n_ref, "grid_w": grid_w, "n_img": n_img}
        g = np.arange(T)

        def norm_rope(hd, w):
            hn = hd / np.sqrt((hd ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            return qwen_vl_rope_ref(hn, g, n_ref, grid_w, n_img, 5e6)

        x64 = qkv.astype(np.float64).reshape(T, 2 * EL // HD, HD)
        ref["Y"] = norm_rope(x64[:, :32], wq).reshape(T, EL)
        ref["Z"] = np.concatenate([norm_rope(x64[:, 32:40], wk), x64[:, 40:]], 1).reshape(T, EL)
    elif op == "qk_qwen21_prefix":
        # Qwen-Image 2.1's edit prefix ("rope": "qwen21_prefix"): the fused row [q | k | v] over 1536 rows, three
        # references of a 16 x 24 grid (384 tokens each) after the lead, the gaps between them, then text
        spec["op"] = "qk"
        T = a.T or 1536
        ld = 3 * EL
        qkv = bf(rng.standard_normal((T, ld)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        n_ref, grid_w, n_img = 3, 24, 16 * 24
        bufs = {"X": qkv, "B": qkv, "P": with_pad(qwen21_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, 0, ld), "b": row(T, EL, ld), "y": row(T), "z": row(T), "p_off": EL, "n_par": 3,
                 "tok0": 0, "n_txt": n_ref, "grid_w": grid_w, "n_img": n_img, "rope": "qwen21_prefix",
                 "heads": EL // HD, "b_q_heads": 0, "b_k_heads": EL // HD}
        g = np.arange(T)
        for name, cols, w in (("Y", slice(0, EL), wq), ("Z", slice(EL, 2 * EL), wk)):
            h = qkv[:, cols].astype(np.float64).reshape(T, EL // HD, HD)
            hn = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            ref[name] = qwen21_rope_ref(hn, g, "prefix", n_ref, grid_w, n_img).reshape(T, EL)
    elif op in ("qk_qwen21_text", "qk_qwen21_image"):
        # Qwen-Image 2.1 (EW_EL=4096 EW_ROPE=qwen21): the fused row [q | k | v] (12288). Text: 512 text rows with
        # a 34 x 47 grid's offsets (ceil 17, 24); image: a 1536 bucket holding a 47 x 32 grid (1504 tokens) after
        # 300 text tokens. A = q (32 heads, wq), B = k (32 heads, wk)
        spec["op"] = "qk"
        image = op.endswith("image")
        T = a.T or (1536 if image else 512)
        ld = 3 * EL
        qkv = bf(rng.standard_normal((T, ld)) * 2)
        wq, wk = rng.uniform(0.5, 1.5, HD), rng.uniform(0.5, 1.5, HD)
        n_txt, grid_w, n_img = (300, 47, 47 * 32) if image else (0, 47, 47 * 34)
        bufs = {"X": qkv, "B": qkv, "P": with_pad(qwen21_qk_params(wq, wk).reshape(3, EL))}
        spec |= {"a": row(T, 0, ld), "b": row(T, EL, ld), "y": row(T), "z": row(T), "p_off": EL, "n_par": 3,
                 "tok0": 0, "n_txt": n_txt, "grid_w": grid_w, "n_img": n_img,
                 "rope": "qwen21_image" if image else "qwen21_text", "heads": EL // HD, "b_q_heads": 0,
                 "b_k_heads": EL // HD}
        g = np.arange(T)
        for name, cols, w in (("Y", slice(0, EL), wq), ("Z", slice(EL, 2 * EL), wk)):
            h = qkv[:, cols].astype(np.float64).reshape(T, EL // HD, HD)
            hn = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * bf(w).astype(np.float64)
            ref[name] = qwen21_rope_ref(hn, g, image, n_txt, grid_w, n_img).reshape(T, EL)
    elif op == "rms_shift":
        # MOSS-Image's modulated norm (EW_ROPE=moss; ACE-Step 1.5's too, EW_ROPE=acestep): Y = bf16(RMSNorm(x)) * scale
        # + shift. --ld: rows that many apart (ACE-Step 1.5 XL: 3072), junk past EL
        spec["op"] = "ln_mod"
        ld = a.ld or EL
        x = bf(rng.standard_normal((T, EL)) * 2 + rng.standard_normal((T, 1)))
        p = pvec(2)                                     # shift, scale
        bufs = {"X": widen(x, ld), "P": with_pad(p)}
        spec |= {"norm": "rms_shift", "a": row(T, ld=ld), "y": row(T, ld=ld), "p_off": EL, "n_par": 2,
                 "idx": {"shift": 0, "scale": 1}}
        ps = bf(p).astype(np.float64)
        xf = x.astype(np.float64)
        if a.W:                                         # a narrower row: the columns past W are not read and leave as 0
            spec["W"] = a.W
            xf = xf[:, :a.W]
        n = bf(xf / np.sqrt((xf ** 2).mean(-1, keepdims=True) + 1e-6)).astype(np.float64)
        ref["Y"] = n * ps[1, :n.shape[1]] + ps[0, :n.shape[1]]
        ref["Y"] = np.pad(ref["Y"], ((0, 0), (0, EL - n.shape[1])))
        out_ld = ld if ld != EL else None
    elif op == "res_rms_shift":
        # MOSS-Image's (and ACE-Step 1.5's) gated residual + the next modulated norm: Z = x + gate * y,
        # Y = bf16(RMSNorm(Z)) * scale + shift. --ld / --y-ld / --inplace: res_out. --W: rms_shift's
        spec["op"] = "res_ln_mod"
        ld = a.ld or EL
        x = bf(rng.standard_normal((T, EL)) * 4)
        y = bf(rng.standard_normal((T, EL)))
        p = pvec(3)                                     # gate, shift, scale
        bufs = {"X": widen(x, ld), "B": widen(y, ld), "P": with_pad(p)}
        views, size_over, harness, extra = res_out(ld)
        spec |= {"norm": "rms_shift", "a": row(T, ld=ld), "b": row(T, ld=ld), **views, "p_off": EL,
                 "n_par": 3, "idx": {"gate": 0, "shift": 1, "scale": 2}}
        ps = bf(p).astype(np.float64)
        xn = x.astype(np.float64) + ps[0] * y.astype(np.float64)
        if a.W:
            spec["W"] = a.W
            xn[:, a.W:] = 0.0
        ref["Z"] = xn
        W = a.W or EL
        zf = bf(xn[:, :W]).astype(np.float64)
        n = bf(zf / np.sqrt((zf ** 2).mean(-1, keepdims=True) + 1e-6)).astype(np.float64)
        ref["Y"] = np.pad(n * ps[2, :W] + ps[1, :W], ((0, 0), (0, EL - W)))
        out_ld = ld if size_over or ld != EL else None
    elif op in ("rms2_ideogram", "ln2_ideogram", "euler2_ideogram"):
        # Ideogram 4.6 (EW_EL=2304 EW_ROPE=ideogram): 4608 rows as two elements, X rows IDEO_X_LD apart: [4608 |
        # 1.0 | junk], the columns past 4608 not the kernel's (an output there must leave them as they were).
        #   rms2 / ln2: res_ln_mod, A, B = a row's halves; the run [slack, scale (2), shift (2), slack]. rms2 into
        #     Zn (rows 4608 apart; --inplace: into X), ln2 (the final layer) into ZF (rows IDEO_X_LD apart, its
        #     ones column and junk preset)
        #   euler2: E = 2 views; --dt 1: X += B in place (the residual adds); --dt 0: Y = A (the text rows' copy)
        H2, LD = 2 * EL, a.ld or IDEO_X_LD

        def wide(rows, offset):
            m = bf(rng.standard_normal((rows, LD)) * 2)
            m[:, :H2] = bf(rng.standard_normal((rows, H2)) * 3 + rng.standard_normal((rows, 1)) * offset)
            m[:, H2] = 1.0
            return m

        if op == "euler2_ideogram":
            T = a.T or (1536 if a.dt else 512)
            x = wide(T, 1)
            bufs = {"X": x, "P": np.zeros(3 * EL, bfloat16)}
            bufs["P"][EL:EL + 2] = np.array([a.dt], np.float32).view(np.uint16).view(bfloat16)
            spec |= {"op": "euler", "a": row(T, 0, LD, 2), "b": row(T, 0, LD, 2), "y": row(T, 0, LD, 2),
                     "p_off": EL, "n_par": 1}
            size_over = {"X": T * LD, "B": T * LD, "P": 3 * EL, "Y": T * LD, "Z": EL}
            if a.dt:
                y = bf(rng.standard_normal((T, LD)))
                bufs["B"] = y
                harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
                ref["Y"] = x[:, :H2].astype(np.float64) + float(np.float32(a.dt)) * y[:, :H2].astype(np.float64)
                extra["init_Y"] = x.astype(np.float32)
            else:
                y0 = wide(T, 0)
                bufs["Y"] = y0
                harness = {"args": "X X P Y Z", "init": ["Y"], "dump": {"Y": "Y"}}
                ref["Y"] = x[:, :H2].astype(np.float64)
                extra["init_Y"] = y0.astype(np.float32)
        else:
            final = op == "ln2_ideogram"
            T = a.T or (1024 if final else 1536)
            x = wide(T, 4 if final else 1)
            p = pvec(4)                                     # scale (two halves), shift (two halves)
            bufs = {"X": x, "P": with_pad(p)}
            spec |= {"op": "res_ln_mod", "norm": "ln2" if final else "rms2", "a": row(T, 0, LD),
                     "b": row(T, EL, LD), "p_off": EL, "n_par": 4, "idx": {"scale": 0, "shift": 2}}
            xf = x[:, :H2].astype(np.float64)
            if final:
                n = bf(ln(xf, 1e-6)).astype(np.float64)
            else:
                n = bf(xf / np.sqrt((xf ** 2).mean(-1, keepdims=True) + IDEO_EPS)).astype(np.float64)
            ps = bf(p).astype(np.float64)
            ref["Y"] = n * np.concatenate([ps[0], ps[1]]) + np.concatenate([ps[2], ps[3]])
            if final or a.inplace:                          # into rows LD apart: ZF, or X itself
                spec |= {"y": row(T, 0, LD), "z": row(T, EL, LD)}
                size_over = {k: T * LD for k in ("X", "B", "Y", "Z")} | {"P": 6 * EL}
                if a.inplace:
                    harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
                    extra["init_Y"] = x.astype(np.float32)
                else:
                    y0 = wide(T, 0)
                    bufs["Y"] = y0
                    harness = {"args": "X X P Y Y", "init": ["Y"], "dump": {"Y": "Y"}}
                    extra["init_Y"] = y0.astype(np.float32)
            else:                                           # into Zn, rows 4608 apart
                spec |= {"y": row(T, 0, H2), "z": row(T, EL, H2)}
                size_over = {"X": T * LD, "B": T * LD, "P": 6 * EL, "Y": T * H2, "Z": T * H2}
                harness = {"args": "X X P Y Y", "dump": {"Y": "Y"}}
        out_ld = LD if "init_Y" in extra else H2
    elif op == "euler_ideogram":
        # Ideogram 4.6's latent step, in place: LAT += dt V over tile24 views of EL / 128 = 18 tokens. LAT rows
        # 256 apart [128 values | 1.0 | zeros], V rows 1024 apart (128 real columns, junk after)
        N = a.T or 1024
        rows = EL // 128
        n = -(-N // rows)
        n += (-n) % 16                                  # whole elements per core
        Tp = n * rows
        lat = np.zeros((Tp, 256), bfloat16)
        lat[:N, :128] = bf(rng.standard_normal((N, 128)))
        lat[:, 128] = 1.0
        v = bf(rng.standard_normal((Tp, 1024)) * 3)
        v[:, :128] = bf(rng.standard_normal((Tp, 128)))
        dt = np.float32(-0.2734)
        pb = np.zeros(3 * EL, bfloat16)
        pb[EL:EL + 2] = np.array([dt], np.float32).view(np.uint16).view(bfloat16)
        bufs = {"X": lat, "B": v, "P": pb}
        tile = lambda ld: {"kind": "tile24", "off": 0, "ld": ld, "n": n}  # noqa: E731
        spec |= {"op": "euler", "a": tile(256), "b": tile(1024), "y": tile(256), "p_off": EL, "n_par": 1,
                 "real_T": N}
        size_over = {"X": Tp * 256, "B": Tp * 1024, "P": 3 * EL, "Y": Tp * 256, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        ref["Y"] = lat[:, :128].astype(np.float64) + float(dt) * v[:, :128].astype(np.float64)
        extra["init_Y"] = lat.astype(np.float32)
        out_ld = 256
        T = N
    elif op == "qk_ideogram":
        # Ideogram 4.6 (EW_EL=2304 EW_ROPE=ideogram): the fused row [q 4608 | k 4608 | v 4608 | pad 512] of rows
        # [text 512 | image (grid_w wide)], --elem e: A = q heads 9e..9e+8 (wq), B = k heads 9e..9e+8 (wk). The
        # reference is the model's math in its own channel order (RMSNorm eps 1e-5, rotate-half MRoPE), moved
        # to the packed order (ideogram_perm) only at the end
        spec["op"] = "qk"
        n_txt = IDEO_TXT if a.n_txt is None else a.n_txt
        base = a.ref_base or IDEO_POS0
        T = a.T or n_txt + 1024
        ld, e, grid_w, nh = IDEO_QKV_LD, a.elem, a.grid_w, EL // IDEO_HD
        qkv = bf(rng.standard_normal((T, ld)) * 2 + rng.standard_normal((T, 1)))
        wq_m, wk_m = rng.uniform(0.5, 1.5, IDEO_HD), rng.uniform(0.5, 1.5, IDEO_HD)   # the model's order
        perm = ideogram_perm()
        a_off, b_off = e * EL, 2 * EL + e * EL
        bufs = {"X": qkv, "P": with_pad(ideogram_qk_params(wq_m[perm], wk_m[perm], base).reshape(3, EL))}
        spec |= {"rope": "ideogram", "a": row(T, a_off, ld), "b": row(T, b_off, ld), "y": row(T), "z": row(T),
                 "p_off": EL, "n_par": 3, "tok0": 0, "n_txt": n_txt, "grid_w": grid_w,
                 "heads": nh, "b_q_heads": 0, "b_k_heads": nh}
        size_over = {"X": T * ld, "B": T * ld, "P": 5 * EL, "Y": T * EL, "Z": T * EL}
        harness = {"args": "X X P Y Z", "dump": {"Y": "Y", "Z": "Z"}}
        pos = ideogram_positions(np.arange(T), n_txt, grid_w, base)
        for name, off, w in (("Y", a_off, wq_m), ("Z", b_off, wk_m)):
            hp = qkv[:, off:off + EL].astype(np.float64).reshape(T, nh, IDEO_HD)
            hm = np.empty_like(hp)
            hm[..., perm] = hp                              # the model's order
            hn = hm / np.sqrt((hm ** 2).mean(-1, keepdims=True) + IDEO_EPS) * bf(w).astype(np.float64)
            ref[name] = ideogram_rope_ref(hn, pos)[..., perm].reshape(T, EL)
    elif op == "res_rms_shift_unit":
        # ACE-Step 1.5's cross-attention residual + the MLP's modulated norm: Z = x + y (a unit gate),
        # Y = bf16(RMSNorm(Z)) * scale + shift; the run [slack, shift, scale, slack]. --ld / --y-ld / --inplace: res_out
        spec["op"] = "res_ln_mod"
        ld = a.ld or EL
        x = bf(rng.standard_normal((T, EL)) * 4)
        y = bf(rng.standard_normal((T, EL)))
        p = pvec(2)                                     # shift, scale
        bufs = {"X": widen(x, ld), "B": widen(y, ld), "P": with_pad(p)}
        views, size_over, harness, extra = res_out(ld)
        spec |= {"norm": "rms_shift", "unit_gate": 1, "a": row(T, ld=ld), "b": row(T, ld=ld), **views,
                 "p_off": EL, "n_par": 2, "idx": {"shift": 0, "scale": 1}}
        ps = bf(p).astype(np.float64)
        xn = x.astype(np.float64) + y.astype(np.float64)
        ref["Z"] = xn
        zf = bf(xn).astype(np.float64)
        n = bf(zf / np.sqrt((zf ** 2).mean(-1, keepdims=True) + 1e-6)).astype(np.float64)
        ref["Y"] = n * ps[1] + ps[0]
        out_ld = ld if size_over or ld != EL else None
    elif op == "res_rms_gate":
        # ACE-Step 1.5's self-attention residual + the cross-attention's norm (a weight, no modulation):
        # Z = x + gate * y, Y = bf16(RMSNorm(Z)) * w ("norm": "rms", no shift vector); the run [slack, gate, w, slack].
        # --ld / --y-ld / --inplace: res_out
        spec["op"] = "res_ln_mod"
        ld = a.ld or EL
        x = bf(rng.standard_normal((T, EL)) * 4)
        y = bf(rng.standard_normal((T, EL)))
        p = pvec(2)                                     # gate, w
        bufs = {"X": widen(x, ld), "B": widen(y, ld), "P": with_pad(p)}
        views, size_over, harness, extra = res_out(ld)
        spec |= {"norm": "rms", "a": row(T, ld=ld), "b": row(T, ld=ld), **views, "p_off": EL, "n_par": 2,
                 "idx": {"gate": 0, "scale": 1}}
        ps = bf(p).astype(np.float64)
        xn = x.astype(np.float64) + ps[0] * y.astype(np.float64)
        ref["Z"] = xn
        zf = bf(xn).astype(np.float64)
        n = bf(zf / np.sqrt((zf ** 2).mean(-1, keepdims=True) + 1e-6)).astype(np.float64)
        ref["Y"] = n * ps[1]
        out_ld = ld if size_over or ld != EL else None
    elif op == "qk_acestep":
        # ACE-Step 1.5 (EW_EL=2048 EW_ROPE=acestep): the self-attention's fused row [q 2048 | k 1024 | v 1024] of T
        # tokens at positions tok0 + row: A = q (16 heads, wq), B = [k (8 heads, wk) | v (8 heads, copied through)].
        # ACE-Step 1.5 XL (EW_EL=2560): the row [q 4096 | k 1024 | v 1024], A = q heads 0-19, B = [q heads 20-31 | k]
        # (b_q_heads 12, b_k_heads 8), v not read. The reference is the model's math (RMSNorm, rotate-half RoPE at exact
        # angles of the float32 f_i). --inplace: y and z written back into the fused row, as the planner runs it (Y.out
        # is the whole row: q | k | v, v as it was)
        spec["op"] = "qk"
        T = a.T or 4096
        ld, nh, qh, kh = ACE_QKV_LD, EL // ACE_HD, ACE_QH, ACE_KVH
        qkv = bf(rng.standard_normal((T, ld)) * 2 + rng.standard_normal((T, 1)))
        wq, wk = rng.uniform(0.5, 1.5, ACE_HD), rng.uniform(0.5, 1.5, ACE_HD)
        bufs = {"X": qkv, "P": with_pad(acestep_qk_params(wq, wk).reshape(2, EL))}
        spec |= {"rope": "acestep", "a": row(T, 0, ld), "b": row(T, EL, ld), "p_off": EL, "n_par": 2, "tok0": a.tok0,
                 "heads": nh, "b_q_heads": qh - nh, "b_k_heads": kh}
        pos = a.tok0 + np.arange(T)
        x64 = qkv.astype(np.float64).reshape(T, ld // ACE_HD, ACE_HD)
        q = acestep_rope_ref(acestep_norm_ref(x64[:, :qh], wq), pos)
        k = acestep_rope_ref(acestep_norm_ref(x64[:, qh:qh + kh], wk), pos)
        full = np.concatenate([q, k, x64[:, qh + kh:]], 1)             # the row as the op leaves it: [q | k | v]
        if a.inplace:
            spec |= {"y": row(T, 0, ld), "z": row(T, EL, ld)}
            size_over = {"X": T * ld, "B": T * ld, "P": 4 * EL, "Y": T * ld, "Z": T * ld}
            harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
            ref["Y"] = full.reshape(T, ld)
        else:
            spec |= {"y": row(T), "z": row(T)}
            size_over = {"X": T * ld, "B": T * ld, "P": 4 * EL, "Y": T * EL, "Z": T * EL}
            harness = {"args": "X X P Y Z", "dump": {"Y": "Y", "Z": "Z"}}
            ref["Y"] = full[:, :nh].reshape(T, EL)
            ref["Z"] = full[:, nh:2 * nh].reshape(T, EL)
    elif op == "qk_heartmula":
        # HeartMuLa's flow (EW_EL=3072 EW_ROPE=heartmula): the fused row [q 3072 | k 3072 | v 3072] of 24 slots of 128 each,
        # q (A) and k (B) turned at positions tok0 + row, v not read. --hd 64: a slot's dims 32-63 and 96-127 are zero, as
        # the packed weights leave them. --inplace: written back into the fused row, as the planner runs it
        spec["op"] = "qk"
        T = a.T or 1536
        ld, nh = 3 * EL, EL // ACE_HD
        qkv = bf(rng.standard_normal((T, ld)) * 2 + rng.standard_normal((T, 1)))
        slots = qkv.reshape(T, 3 * nh, ACE_HD)          # a view
        half = a.hd // 2
        slots[:, :2 * nh, half:64], slots[:, :2 * nh, 64 + half:] = 0, 0
        bufs = {"X": qkv, "P": with_pad(heartmula_qk_params(a.hd).reshape(2, EL))}
        spec |= {"rope": "heartmula", "a": row(T, 0, ld), "b": row(T, EL, ld), "p_off": EL, "n_par": 2, "tok0": a.tok0,
                 "heads": nh, "b_q_heads": 0, "b_k_heads": nh}
        full = slots.astype(np.float64)
        full[:, :2 * nh] = heartmula_rope_ref(full[:, :2 * nh], a.tok0 + np.arange(T), a.hd)
        if a.inplace:
            spec |= {"y": row(T, 0, ld), "z": row(T, EL, ld)}
            size_over = {"X": T * ld, "B": T * ld, "P": 4 * EL, "Y": T * ld, "Z": T * ld}
            harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
            ref["Y"] = full.reshape(T, ld)
        else:
            spec |= {"y": row(T), "z": row(T)}
            size_over = {"X": T * ld, "B": T * ld, "P": 4 * EL, "Y": T * EL, "Z": T * EL}
            harness = {"args": "X X P Y Z", "dump": {"Y": "Y", "Z": "Z"}}
            ref["Y"] = full[:, :nh].reshape(T, EL)
            ref["Z"] = full[:, nh:2 * nh].reshape(T, EL)
    elif op == "qnorm_acestep" and ACE_XL:
        # ACE-Step 1.5 XL's cross-attention norms (EW_EL=2560; "rope": "acestep_norm"), in place. q (default): rows of
        # 4096 (32 heads, wq). A row is 1.6 elements, so the buffer is read as consecutive elements (views of ld EL), A
        # its first half and B the second (both the wq slot); it holds T rounded up to 20 rows (whole element pairs on
        # 16 cores; the rows past T zeros). --kv: the condition's [k 1024 | v 1024] rows (2560): views of "w": 1024
        # values per row read the k heads alone (an element is 2.5 rows' k), A = rows [0, T / 2) (the wq slot), B = rows
        # [T / 2, T) (b_k_heads: the wk slot); v is not read and must stay as it was. The run is one element (n_par 1)
        spec["op"] = "qk"
        nh = EL // ACE_HD
        wq, wk = rng.uniform(0.5, 1.5, ACE_HD), rng.uniform(0.5, 1.5, ACE_HD)
        if a.kv:
            T = a.T or 2560
            h2, ld, kw = T // 2, ACE_KV_LD, ACE_KVH * ACE_HD
            rows = T
            x = bf(rng.standard_normal((T, ld)) * 2 + rng.standard_normal((T, 1)))
            vw = lambda off: {"off": off, "ld": ld, "T": h2, "w": kw}  # noqa: E731
            spec |= {"rope": "acestep_norm", "a": vw(0), "b": vw(h2 * ld), "y": vw(0), "z": vw(h2 * ld), "p_off": EL,
                     "n_par": 1, "heads": nh, "b_q_heads": 0, "b_k_heads": nh}
            o = x.astype(np.float64).reshape(T, ld // ACE_HD, ACE_HD)
            o[:h2, :ACE_KVH] = acestep_norm_ref(o[:h2, :ACE_KVH], wq)
            o[h2:, :ACE_KVH] = acestep_norm_ref(o[h2:, :ACE_KVH], wk)
        else:
            T = a.T or 1024
            ld = ACE_QH * ACE_HD
            rows = -(-T // 20) * 20
            n2 = rows * ld // EL // 2
            x = np.zeros((rows, ld), bfloat16)
            x[:T] = bf(rng.standard_normal((T, ld)) * 2 + rng.standard_normal((T, 1)))
            fl = lambda off: {"off": off, "ld": EL, "T": n2, "E": 1}  # noqa: E731
            spec |= {"rope": "acestep_norm", "a": fl(0), "b": fl(n2 * EL), "y": fl(0), "z": fl(n2 * EL), "p_off": EL,
                     "n_par": 1, "heads": nh, "b_q_heads": nh, "b_k_heads": 0}
            o = acestep_norm_ref(x.astype(np.float64).reshape(rows, ld // ACE_HD, ACE_HD), wq)
        bufs = {"X": x, "P": with_pad(acestep_qk_params(wq, wk)[:EL].reshape(1, EL))}
        size_over = {k: rows * ld for k in ("X", "B", "Y", "Z")} | {"P": 3 * EL}
        harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
        ref["Y"] = o.reshape(rows, ld)
        T = rows
    elif op == "qnorm_acestep":
        # ACE-Step 1.5's cross-attention ("rope": "acestep_norm": the per-head RMSNorm alone), in place on rows
        # [T, 2048] read as two elements: A = rows [0, T / 2), B = rows [T / 2, T). q (default): 16 q heads each, wq
        # (B: b_q_heads 16). --kv: the condition's [k 1024 | v 1024] rows: A's first 8 heads (the wq slot), B's
        # (b_k_heads 8: the wk slot), the v heads copied through. The run is the weights' element alone ("n_par": 1)
        spec["op"] = "qk"
        T = a.T or 1024
        h2, nh = T // 2, EL // ACE_HD
        x = bf(rng.standard_normal((T, EL)) * 2 + rng.standard_normal((T, 1)))
        wq, wk = rng.uniform(0.5, 1.5, ACE_HD), rng.uniform(0.5, 1.5, ACE_HD)
        bufs = {"X": x, "P": with_pad(acestep_qk_params(wq, wk)[:EL].reshape(1, EL))}
        ha, bq, bk = (nh // 2, 0, nh // 2) if a.kv else (nh, nh, 0)
        spec |= {"rope": "acestep_norm", "a": row(h2), "b": row(h2, h2 * EL), "y": row(h2), "z": row(h2, h2 * EL),
                 "p_off": EL, "n_par": 1, "heads": ha, "b_q_heads": bq, "b_k_heads": bk}
        size_over = {k: T * EL for k in ("X", "B", "Y", "Z")} | {"P": 3 * EL}
        harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
        x64 = x.astype(np.float64).reshape(T, nh, ACE_HD)
        if a.kv:
            o = x64.copy()
            o[:h2, :ha] = acestep_norm_ref(x64[:h2, :ha], wq)
            o[h2:, :bk] = acestep_norm_ref(x64[h2:, :bk], wk)
        else:
            o = acestep_norm_ref(x64, wq)
        ref["Y"] = o.reshape(T, EL)
    elif op == "euler1_acestep":
        # ACE-Step 1.5: Y = A + dt B over rows of EL (E = 1 views), --dt any; --inplace: into X (a residual add). --ld:
        # rows that many apart (XL: 3072), junk past EL that stays as it was
        T = a.T or 1024
        ld = a.ld or EL
        x = bf(rng.standard_normal((T, EL)) * 2)
        y = bf(rng.standard_normal((T, EL)))
        dt = np.float32(a.dt)
        pb = np.zeros(3 * EL, bfloat16)
        pb[EL:EL + 2] = np.array([dt], np.float32).view(np.uint16).view(bfloat16)
        bufs = {"X": widen(x, ld), "B": widen(y, ld), "P": pb}
        spec |= {"op": "euler", "a": row(T, ld=ld), "b": row(T, ld=ld), "y": row(T, ld=ld), "p_off": EL, "n_par": 1}
        size_over = {"X": T * ld, "B": T * ld, "P": 3 * EL, "Y": T * ld, "Z": EL}
        harness = ({"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}} if a.inplace
                   else {"args": "X B P Y Z", "dump": {"Y": "Y"}})
        ref["Y"] = x.astype(np.float64) + float(dt) * y.astype(np.float64)
        if ld != EL:
            out_ld = ld
            if a.inplace:
                extra["init_Y"] = bufs["X"].astype(np.float32)
    elif op == "euler_acestep":
        # ACE-Step 1.5's latent step, in place: LAT[:, off:off + 128] += dt V[:, :128] over tile24 views of
        # EL / 128 = 16 tokens (XL: 20); LAT rows --lat-ld apart (512) with the latent from column --lat-off, V rows
        # --v-ld apart. Every other column of LAT must stay as it was
        N = a.T or 1024
        rows = EL // 128
        n = -(-N // rows)
        n += (-n) % 16                                  # whole elements per core
        Tp = n * rows
        LL, LO, VL = a.lat_ld, a.lat_off, a.v_ld
        lat = bf(rng.standard_normal((Tp, LL)) * 3)
        lat[:N, LO:LO + 128] = bf(rng.standard_normal((N, 128)))
        v = bf(rng.standard_normal((Tp, VL)) * 3)
        v[:, :128] = bf(rng.standard_normal((Tp, 128)))
        dt = np.float32(-0.2734)
        pb = np.zeros(3 * EL, bfloat16)
        pb[EL:EL + 2] = np.array([dt], np.float32).view(np.uint16).view(bfloat16)
        bufs = {"X": lat, "B": v, "P": pb}
        tile = lambda ld, off=0: {"kind": "tile24", "off": off, "ld": ld, "n": n}  # noqa: E731
        spec |= {"op": "euler", "a": tile(LL, LO), "b": tile(VL), "y": tile(LL, LO), "p_off": EL, "n_par": 1,
                 "real_T": N}
        size_over = {"X": Tp * LL, "B": Tp * VL, "P": 3 * EL, "Y": Tp * LL, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        ref["Y"] = lat[:, LO:LO + 128].astype(np.float64) + float(dt) * v[:, :128].astype(np.float64)
        extra["init_Y"] = lat.astype(np.float32)
        extra["col0"] = np.array(LO)
        out_ld = LL
        T = N
    elif op == "rms2_h3":
        # MiniMax-H3 (EW_EL=2688 EW_ROPE=h3): the modulated norm of a 5376 row read as its two elements (A, B) on one
        # core, X rows --ld apart (6144; 5376: TXT0, block 0's text rows) with junk past 5376 that must not be read,
        # into N1 (rows --y-ld apart, 6144; the planner's 5632; preset with its ones column at 5376 and junk after, which
        # must stay): [Y | Z] = bf16(RMSNorm(row)) * S + H (eps 1e-5), the run [slack | S (2) | H (2) | slack] of
        # h3_norm_params(w, scale, shift): S = w (1 + scale). The references of the H3 tests are float32 (the buffers
        # are wide)
        T = a.T or 4096
        H2, LD, YLD = 2 * EL, a.ld or H3_X_LD, a.y_ld or H3_X_LD
        x = bf(rng.standard_normal((T, LD)) * 2)
        x[:, :H2] = bf(rng.standard_normal((T, H2)) * 3 + rng.standard_normal((T, 1)))
        p = h3_norm_params(rng.uniform(0.5, 1.5, H2), rng.standard_normal(H2) * 0.5, rng.standard_normal(H2) * 0.5)
        y0 = bf(rng.standard_normal((T, YLD)) * 3)
        y0[:, H2] = 1.0
        bufs = {"X": x, "P": with_pad(p), "Y": y0}
        spec |= {"op": "res_ln_mod", "norm": "rms2", "a": row(T, 0, LD), "b": row(T, EL, LD), "y": row(T, 0, YLD),
                 "z": row(T, EL, YLD), "p_off": EL, "n_par": 4, "idx": {"scale": 0, "shift": 2}}
        size_over = {"X": T * LD, "B": T * LD, "P": 6 * EL, "Y": T * YLD, "Z": T * YLD}
        harness = {"args": "X X P Y Y", "init": ["Y"], "dump": {"Y": "Y"}}
        xf = x[:, :H2].astype(np.float64)
        n = bf(xf / np.sqrt((xf ** 2).mean(-1, keepdims=True) + H3_EPS)).astype(np.float64)
        ps = bf(p).astype(np.float64)
        ref["Y"] = (n * np.concatenate([ps[0], ps[1]]) + np.concatenate([ps[2], ps[3]])).astype(np.float32)
        extra["init_Y"] = y0.astype(np.float32)
        out_ld = YLD
    elif op == "gadd_h3":
        # MiniMax-H3's gated residual X += gate * Y over the rows' 5376 (E = 2 views, rows 6144 apart: a pair's core 0
        # gets every first half, core 1 every second, each keeping its half of the gate: p_split, the run the 5376 gate
        # itself), in place on X; X's columns past 5376 hold junk that must stay, Y's are not read. --ld 5376: A is
        # TXT0 (rows 5376 apart: block 0's text rows), the output X preset (junk)
        T = a.T or 4096
        H2, LD = 2 * EL, H3_X_LD
        txt0 = a.ld == H2
        x = bf(rng.standard_normal((T, H2 if txt0 else LD)) * 4)
        y = bf(rng.standard_normal((T, LD)))
        gate = (rng.standard_normal(H2) * 0.5).astype(np.float32)
        bufs = {"X": x, "B": y, "P": h3_gate_params(gate)}
        spec |= {"op": "gadd", "a": row(T, 0, x.shape[1], 2), "b": row(T, 0, LD, 2), "y": row(T, 0, LD, 2),
                 "p_off": 0, "n_par": 1, "p_split": 1, "idx": {"gate": 0}}
        size_over = {"X": x.size, "B": T * LD, "P": H2, "Y": T * LD, "Z": EL}
        ref["Y"] = (x[:, :H2].astype(np.float64) + bf(gate).astype(np.float64) * y[:, :H2].astype(np.float64)
                    ).astype(np.float32)
        if txt0:
            y0 = bf(rng.standard_normal((T, LD)) * 3)
            bufs["Y"] = y0
            harness = {"args": "X B P Y Z", "init": ["Y"], "dump": {"Y": "Y"}}
            extra["init_Y"] = y0.astype(np.float32)
        else:
            harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
            extra["init_Y"] = x.astype(np.float32)
        out_ld = LD
    elif op == "euler_h3":
        # MiniMax-H3's latent step, in place: LAT[:, :128] += dt V[:, 128 s:128 s + 128] over tile24 views of EL / 128 =
        # 21 tokens (n elements: ceil(N / 21) rounded up to 16, so LAT and V hold 21 n rows). LAT rows --lat-ld apart
        # (512: proj_in's K) [96 values | 1.0 | zeros to 128 | junk after, which must stay]; V rows 1024 apart, the PDD
        # head of step s (--head) at columns [128 s, 128 s + 96), zeros to 128 s + 128 (so the ones column stays 1.0
        # exactly), junk elsewhere; dt = sigma_s - sigma_s+1 (fp32)
        N = a.T or 4096
        rows = EL // 128
        n = -(-N // rows)
        n += (-n) % 16                                  # whole elements per core
        Tp = n * rows
        LL, VL, s = a.lat_ld, 1024, a.head
        lat = bf(rng.standard_normal((Tp, LL)) * 3)
        lat[:, :128] = 0
        lat[:N, :96] = bf(rng.standard_normal((N, 96)))
        lat[:N, 96] = 1.0
        v = bf(rng.standard_normal((Tp, VL)) * 3)
        v[:, 128 * s:128 * s + 96] = bf(rng.standard_normal((Tp, 96)))
        v[:, 128 * s + 96:128 * s + 128] = 0
        dt = np.float32(H3_SIGMAS[s] - H3_SIGMAS[s + 1])
        pb = np.zeros(3 * EL, bfloat16)
        pb[EL:EL + 2] = np.array([dt], np.float32).view(np.uint16).view(bfloat16)
        bufs = {"X": lat, "B": v, "P": pb}
        tile = lambda ld, off=0: {"kind": "tile24", "off": off, "ld": ld, "n": n}  # noqa: E731
        spec |= {"op": "euler", "a": tile(LL), "b": tile(VL, 128 * s), "y": tile(LL), "p_off": EL, "n_par": 1,
                 "real_T": N}
        size_over = {"X": Tp * LL, "B": Tp * VL, "P": 3 * EL, "Y": Tp * LL, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        ref["Y"] = (lat[:, :128].astype(np.float64) + float(dt) * v[:, 128 * s:128 * s + 128].astype(np.float64)
                    ).astype(np.float32)
        extra["init_Y"] = lat.astype(np.float32)
        out_ld = LL
        T = N
    elif op == "qk_h3":
        # MiniMax-H3 (EW_EL=2688 EW_ROPE=h3): rows [text 512 | image: a --grid-h x --grid-w grid in the bucket's T - 512
        # rows, padding after] of the fused row [q 63 slots | k 63 slots | v | pad] (--ld 23552; a smaller --ld keeps the
        # test small: the q element at 0, the k element at EL). --elem e: A = q head slots 21e..21e + 20 (wq), B = the k
        # slots (wk); the third element's slots 56-62 are padding (junk here), copied through ("heads" 14). The run's
        # request element holds the prompt's --L tokens and the image's grid. The reference is the model's math in its
        # own channel order (RMSNorm eps 1e-5, the rotate-half RoPE of dims 0-95 at exact angles of the float32 f_j),
        # moved to the packed order (h3_perm) at the end. --norm: "h3_norm", the norm alone (the run's static element
        # alone). --inplace: y and z written back into the row (Y.out is the whole buffer, as it is left)
        spec["op"] = "qk"
        T = a.T or H3_TXT + 4096
        ld, e, gw = a.ld or H3_QKV_LD, a.elem, a.grid_w
        gh = a.grid_h or (T - H3_TXT) // gw
        nh = min(EL // H3_HD, H3_HEADS - e * (EL // H3_HD))       # 21, 21, 14
        a_off, b_off = (e * EL, H3_K_COL + e * EL) if ld == H3_QKV_LD else (0, EL)
        qkv = bf(rng.standard_normal((T, ld)) * 2 + rng.standard_normal((T, 1)))
        wq_m, wk_m = rng.uniform(0.5, 1.5, H3_HD), rng.uniform(0.5, 1.5, H3_HD)     # the model's order
        perm = h3_perm()
        npar = 1 if a.norm else 2
        run = h3_qk_params(wq_m[perm], wk_m[perm], h3_rope_request(a.L, 2 * gh, 2 * gw))[:npar * EL]
        bufs = {"X": qkv, "P": with_pad(run.reshape(npar, EL))}
        spec |= {"rope": "h3_norm" if a.norm else "h3", "a": row(T, a_off, ld), "b": row(T, b_off, ld), "p_off": EL,
                 "n_par": npar, "tok0": 0, "n_txt": H3_TXT, "heads": nh, "b_q_heads": 0, "b_k_heads": nh}
        pos = h3_positions(np.arange(T), H3_TXT, a.L, 2 * gh, 2 * gw)
        full = qkv.astype(np.float64)
        for off, w in ((a_off, wq_m), (b_off, wk_m)):
            hp = qkv[:, off:off + nh * H3_HD].astype(np.float64).reshape(T, nh, H3_HD)
            hm = np.empty_like(hp)
            hm[..., perm] = hp                              # the model's order
            hn = h3_norm_ref(hm, w)
            full[:, off:off + nh * H3_HD] = (hn if a.norm else h3_rope_ref(hn, pos))[..., perm].reshape(T, -1)
        extra |= {"h3_L": np.array(a.L), "h3_grid": np.array([gh, gw]), "h3_cols": np.array([a_off, b_off, nh])}
        if a.inplace:
            spec |= {"y": row(T, a_off, ld), "z": row(T, b_off, ld)}
            size_over = {"X": T * ld, "B": T * ld, "P": (npar + 2) * EL, "Y": T * ld, "Z": T * ld}
            harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
            ref["Y"] = full.astype(np.float32)
        else:
            spec |= {"y": row(T), "z": row(T)}
            size_over = {"X": T * ld, "B": T * ld, "P": (npar + 2) * EL, "Y": T * EL, "Z": T * EL}
            harness = {"args": "X X P Y Z", "dump": {"Y": "Y", "Z": "Z"}}
            ref["Y"] = full[:, a_off:a_off + EL].astype(np.float32)
            ref["Z"] = full[:, b_off:b_off + EL].astype(np.float32)
    elif op == "qk_h3v":
        # MiniMax-H3-Video (EW_EL=2688 EW_ROPE=h3v): a preset's M rows [text 1024 | audio segment, its 2 A rows at the end
        # | video --video F,H,W tokens, padded to 512] (h3v_layout) of the fused row [q 63 slots | k 63 slots | v | pad]
        # (--ld 23552; a smaller --ld keeps the test small: the q element at 0, the k element at EL). --elem e: A = q head
        # slots 21e..21e + 20 (wq), B = the k slots (wk); element 2's slots 56-62 are padding (junk here), copied through
        # ("heads" 14). The run's request element (h3v_rope_request) holds the prompt's --L tokens, the video's grid and
        # the row layout: the stream takes no heads. The reference is the model's math in its own channel order (RMSNorm
        # eps 1e-5, the rotate-half RoPE of dims 0-95 at exact float64 angles of the float32 f_j) at h3v_positions,
        # moved to the packed order (h3_perm) at the end. --inplace: y and z written back into the row (Y.out is the
        # whole buffer, as it is left)
        spec["op"] = "qk"
        F, gh, gw = (int(v) for v in a.video.split(","))
        A = a.audio if a.audio is not None else h3v_audio_latents(F)
        lay = h3v_layout(F, gh, gw, A)
        T = lay["M"]
        assert a.T in (None, T), f"qk_h3v: T is the layout's M ({T})"
        ld, e = a.ld or H3_QKV_LD, a.elem
        nh = min(EL // H3_HD, H3_HEADS - e * (EL // H3_HD))       # 21, 21, 14
        a_off, b_off = (e * EL, H3_K_COL + e * EL) if ld == H3_QKV_LD else (0, EL)
        qkv = bf(rng.standard_normal((T, ld), np.float32) * 2 + rng.standard_normal((T, 1), np.float32))
        wq_m, wk_m = rng.uniform(0.5, 1.5, H3_HD), rng.uniform(0.5, 1.5, H3_HD)     # the model's order
        perm = h3_perm()
        run = h3v_qk_params(wq_m[perm], wk_m[perm], h3v_rope_request(a.L, F, 2 * gh, 2 * gw, A))
        bufs = {"X": qkv, "P": with_pad(run.reshape(2, EL))}
        spec |= {"rope": "h3v", "a": row(T, a_off, ld), "b": row(T, b_off, ld), "p_off": EL, "n_par": 2, "tok0": 0,
                 "heads": nh, "b_q_heads": 0, "b_k_heads": nh}
        pos = h3v_positions(np.arange(T), a.L, F, 2 * gh, 2 * gw, A)
        cols = {}
        for off, w in ((a_off, wq_m), (b_off, wk_m)):
            hp = qkv[:, off:off + nh * H3_HD].astype(np.float64).reshape(T, nh, H3_HD)
            hm = np.empty_like(hp)
            hm[..., perm] = hp                              # the model's order
            cols[off] = h3_rope_ref(h3_norm_ref(hm, w), pos)[..., perm].reshape(T, -1).astype(np.float32)
        extra |= {"h3v_L": np.array(a.L), "h3v_video": np.array([F, gh, gw]), "h3v_A": np.array(A),
                  "h3_cols": np.array([a_off, b_off, nh])}
        if a.inplace:
            spec |= {"y": row(T, a_off, ld), "z": row(T, b_off, ld)}
            size_over = {"X": T * ld, "B": T * ld, "P": 4 * EL, "Y": T * ld, "Z": T * ld}
            harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
            full = qkv.astype(np.float32)
            for off in cols:
                full[:, off:off + nh * H3_HD] = cols[off]
            ref["Y"] = full
        else:
            spec |= {"y": row(T), "z": row(T)}
            size_over = {"X": T * ld, "B": T * ld, "P": 4 * EL, "Y": T * EL, "Z": T * EL}
            harness = {"args": "X X P Y Z", "dump": {"Y": "Y", "Z": "Z"}}
            for k, off in (("Y", a_off), ("Z", b_off)):
                y = qkv[:, off:off + EL].astype(np.float32)
                y[:, :nh * H3_HD] = cols[off]
                ref[k] = y
    elif op in ("rms2_ltx", "ln2_ltx"):
        # LTX-2.5 (EW_EL=2048 EW_ROPE=ltx): a norm of the residual stream, its 4096 row read as the two elements (A, B)
        # of one core, X rows --ld apart (4096; wider: junk past 4096, not read). rms2_ltx: a block norm, [Y | Z] =
        # bf16(RMSNorm(x)) * S + H into N1 (rows --y-ld apart, 4096) or --inplace into X; ln2_ltx: the final layer's
        # bf16(LayerNorm(x)) * S + H into ZF (rows 4608 apart, its ones column at 4096 and junk after preset: they stay).
        # eps 1e-6; the run [slack | S (2) | H (2) | slack] of ltx_norm_params(scale, shift), S = 1 + scale. The
        # references of the LTX tests are float32 (the buffers are wide)
        final = op == "ln2_ltx"
        T = a.T or 4096
        LD = a.ld or LTX_D
        YLD = LTX_ZF_LD if final else LD if a.inplace else a.y_ld or LTX_D
        x = bf(rng.standard_normal((T, LD)) * 2)
        x[:, :LTX_D] = bf(rng.standard_normal((T, LTX_D)) * 3 + rng.standard_normal((T, 1)) * (4 if final else 1))
        p = ltx_norm_params(rng.standard_normal(LTX_D) * 0.5, rng.standard_normal(LTX_D) * 0.5)
        bufs = {"X": x, "P": with_pad(p)}
        spec |= {"op": "res_ln_mod", "norm": "ln2" if final else "rms2", "a": row(T, 0, LD), "b": row(T, EL, LD),
                 "y": row(T, 0, YLD), "z": row(T, EL, YLD), "p_off": EL, "n_par": 4, "idx": {"scale": 0, "shift": 2}}
        xf = x[:, :LTX_D].astype(np.float64)
        nrm = ln(xf, LTX_EPS) if final else xf / np.sqrt((xf ** 2).mean(-1, keepdims=True) + LTX_EPS)
        ps = p.astype(np.float64)
        ref["Y"] = (bf(nrm).astype(np.float64) * np.concatenate([ps[0], ps[1]]) + np.concatenate([ps[2], ps[3]])
                    ).astype(np.float32)
        size_over = {"X": T * LD, "B": T * LD, "P": 6 * EL, "Y": T * YLD, "Z": T * YLD}
        if a.inplace:
            harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
            extra["init_Y"] = x.astype(np.float32)
        elif YLD > LTX_D:                                  # preset rows (ZF: the ones column at 4096, junk after)
            y0 = bf(rng.standard_normal((T, YLD)) * 3)
            y0[:, LTX_D] = 1.0
            bufs["Y"] = y0
            harness = {"args": "X X P Y Y", "init": ["Y"], "dump": {"Y": "Y"}}
            extra["init_Y"] = y0.astype(np.float32)
        else:
            harness = {"args": "X X P Y Y", "dump": {"Y": "Y"}}
        out_ld = YLD
    elif op == "qknorm_ltx":
        # LTX-2.5's q / k norms (rms2 with the projection's bias: rms_norm_across_heads), in place on the fused row (--ld
        # 13312, QKVG; 8192, the text keys' [k | v]; 4096, q alone: the test kept small): --elem 0 (q, columns 0-4095) or
        # 1 (k, 4096-8191), [A | B] = bf16(RMSNorm(row + b)) * w (eps 1e-6), the run [slack | w (2) | b (2) | slack] of
        # ltx_qk_norm_params(w, b). Every other column of the row must stay as it was
        T = a.T or 4096
        LD = a.ld or LTX_QKVG_LD
        off = a.elem * LTX_D
        assert off + LTX_D <= LD, (off, LD)
        x = bf(rng.standard_normal((T, LD)) * 2 + rng.standard_normal((T, 1)))
        p = ltx_qk_norm_params(rng.uniform(0.5, 1.5, LTX_D), rng.standard_normal(LTX_D) * 0.5)
        bufs = {"X": x, "P": with_pad(p)}
        spec |= {"op": "res_ln_mod", "norm": "rms2", "a": row(T, off, LD), "b": row(T, off + EL, LD),
                 "y": row(T, off, LD), "z": row(T, off + EL, LD), "p_off": EL, "n_par": 4,
                 "idx": {"scale": 0, "bias": 2}}
        size_over = {"X": T * LD, "B": T * LD, "P": 6 * EL, "Y": T * LD, "Z": T * LD}
        harness = {"args": "X X P X X", "reload": ["X"], "dump": {"Y": "X"}}
        u = x[:, off:off + LTX_D].astype(np.float64) + p[2:].reshape(-1).astype(np.float64)
        nrm = bf(u / np.sqrt((u ** 2).mean(-1, keepdims=True) + LTX_EPS)).astype(np.float64)
        ref["Y"] = (nrm * p[:2].reshape(-1).astype(np.float64)).astype(np.float32)
        extra |= {"init_Y": x.astype(np.float32), "col0": np.array(off)}
        out_ld = LD
    elif op == "mod_ltx":
        # LTX-2.5's mod: the text keys' and values' input C (1 + scale_kv) + shift_kv, no norm: Y = A * S + H over E = 2
        # views of C [T, 4096] (the 1024 text rows) into Y (--inplace: C itself); the p_split run [S (2) | H (2)] of
        # ltx_norm_params(scale, shift), each core of a pair keeping its halves
        T = a.T or 1024
        x = bf(rng.standard_normal((T, LTX_D)) * 2)
        p = ltx_norm_params(rng.standard_normal(LTX_D) * 0.5, rng.standard_normal(LTX_D) * 0.5)
        bufs = {"X": x, "P": p}
        spec |= {"op": "mod", "a": row(T, 0, LTX_D, 2), "y": row(T, 0, LTX_D, 2), "p_off": 0, "n_par": 2,
                 "p_split": 1, "idx": {"scale": 0, "shift": 1}}
        ps = p.astype(np.float64)
        ref["Y"] = (x.astype(np.float64) * np.concatenate([ps[0], ps[1]]) + np.concatenate([ps[2], ps[3]])
                    ).astype(np.float32)
        if a.inplace:
            size_over = {"X": T * LTX_D, "B": EL, "P": 4 * EL, "Y": T * LTX_D, "Z": EL}
            harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
    elif op == "gadd_ltx":
        # LTX-2.5's gated residual X += g (AO + b_o) over E = 2 views (rows 4096 apart), in place on X; the p_split run
        # [g (2) | b_o (2)] of ltx_gate_params(g, b_o), or with --no-bias [g (2)] (the FF's residual)
        T = a.T or 4096
        x = bf(rng.standard_normal((T, LTX_D)) * 4)
        y = bf(rng.standard_normal((T, LTX_D)))
        bo = None if a.no_bias else rng.standard_normal(LTX_D) * 0.3
        p = ltx_gate_params(rng.standard_normal(LTX_D) * 0.5, bo)
        bufs = {"X": x, "B": y, "P": p}
        spec |= {"op": "gadd", "a": row(T, 0, LTX_D, 2), "b": row(T, 0, LTX_D, 2), "y": row(T, 0, LTX_D, 2),
                 "p_off": 0, "n_par": len(p) // 2, "p_split": 1,
                 "idx": {"gate": 0} if bo is None else {"gate": 0, "bias": 1}}
        size_over = {"X": T * LTX_D, "B": T * LTX_D, "P": p.size, "Y": T * LTX_D, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        pg = p.astype(np.float64)
        yb = y.astype(np.float64) + (0.0 if bo is None else np.concatenate([pg[2], pg[3]]))
        ref["Y"] = (x.astype(np.float64) + np.concatenate([pg[0], pg[1]]) * yb).astype(np.float32)
    elif op == "rope_ltx":
        # LTX-2.5's rope_tab: the split RoPE of q (--elem 0) or k (--elem 1) in place on the fused row (--ld 13312,
        # QKVG; 4096, q alone: the test kept small) by the per-token table B [T, 4096] (ltx_rope_table) of a latent grid
        # (--grid), its padding rows the identity. The reference turns by the exact cos / sin of the model's float32
        # angles (the table holds them rounded to bf16); every other column of the row must stay as it was
        T = a.T or 4096
        F, Hh, Ww = (tuple(map(int, a.grid.split(","))) if a.grid else
                     {1024: (7, 9, 16), 3072: (7, 16, 24), 4096: (4, 32, 32)}.get(T, (T, 1, 1)))
        n = F * Hh * Ww
        assert n <= T, (n, T)
        LD = a.ld or LTX_QKVG_LD
        off = a.elem * LTX_D
        assert off + LTX_D <= LD, (off, LD)
        x = bf(rng.standard_normal((T, LD)) * 2 + rng.standard_normal((T, 1)))
        bufs = {"X": x, "B": ltx_rope_table(F, Hh, Ww, rows=T)}
        spec |= {"op": "rope_tab", "a": row(T, off, LD, 2), "b": row(T, 0, LTX_D, 2), "y": row(T, off, LD, 2)}
        size_over = {"X": T * LD, "B": T * LTX_D, "P": EL, "Y": T * LD, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        ang = np.zeros((T, LTX_D // 2))
        ang[:n] = ltx_rope_angles(F, Hh, Ww)
        q = x[:, off:off + LTX_D].astype(np.float64).reshape(T, LTX_D // LTX_HD, LTX_HD)
        ref["Y"] = ltx_rope_ref(q, ang).reshape(T, LTX_D).astype(np.float32)
        extra |= {"init_Y": x.astype(np.float32), "col0": np.array(off), "ltx_grid": np.array([F, Hh, Ww])}
        out_ld = LD
    elif op == "hgate_ltx":
        # LTX-2.5's hgate: the attention output O [T, 4096] in place, O_h = 2 sigmoid(G_h + b_g,h) (O_h + b_v,h), G the 32
        # gate logits at column --g-col of rows --g-ld apart (QKVG's 12288 of 13312 by default; TQ's 4096 of 5120; a
        # narrower row keeps the test small) read through a heads view; the p_split run [b_v (2) | b_g (2)] of
        # ltx_hgate_params(b_v, b_g) (--no-bias: "idx" without the bias, b_v not used). Logits up to +-100 (the clamp)
        T = a.T or 4096
        GL, GC = a.g_ld or LTX_QKVG_LD, a.g_col or LTX_G_COL
        o = bf(rng.standard_normal((T, LTX_D)))
        gb = bf(rng.standard_normal((T, GL)) * 3)
        gl = rng.standard_normal((T, 32)) * 3
        big = rng.random((T, 32)) < 0.01
        gl[big] = rng.choice([-100.0, -40.0, 40.0, 100.0], int(big.sum()))
        gb[:, GC:GC + 32] = bf(gl)
        p = ltx_hgate_params(rng.standard_normal(LTX_D) * 0.3, rng.standard_normal(32))
        bufs = {"X": o, "B": gb, "P": p}
        spec |= {"op": "hgate", "a": row(T, 0, LTX_D, 2), "b": {"kind": "heads", "off": GC, "ld": GL, "T": T},
                 "y": row(T, 0, LTX_D, 2), "p_off": 0, "n_par": 2, "p_split": 1,
                 "idx": {"gate": 1} if a.no_bias else {"bias": 0, "gate": 1}}
        size_over = {"X": T * LTX_D, "B": T * GL, "P": 4 * EL, "Y": T * LTX_D, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        pg = p.astype(np.float64)
        gate = 2.0 / (1.0 + np.exp(-(gb[:, GC:GC + 32].astype(np.float64) + np.concatenate([pg[2, :16], pg[3, :16]]))))
        ov = o.astype(np.float64) + (0.0 if a.no_bias else np.concatenate([pg[0], pg[1]]))
        ref["Y"] = (ov.reshape(T, 32, LTX_HD) * gate[:, :, None]).reshape(T, LTX_D).astype(np.float32)
    elif op == "gelu_ltx":
        # LTX-2.5's FF activation (the tanh GELU, "gelu-approximate") in place over FF rows [T, 16384], E = 8 views
        T = a.T or 4096
        x = bf(rng.standard_normal((T, LTX_FF)) * 2)
        bufs = {"X": x}
        spec |= {"op": "gelu", "a": row(T, 0, LTX_FF, 8), "y": row(T, 0, LTX_FF, 8)}
        size_over = {"X": T * LTX_FF, "B": EL, "P": EL, "Y": T * LTX_FF, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        ref["Y"] = ltx_gelu_ref(x).astype(np.float32)
    elif op == "euler_ltx":
        # LTX-2.5's latent step, in place: LAT[:, :128] += dt V[:, :128] over tile24 views of EL / 128 = 16 tokens (n
        # elements: ceil(N / 16) rounded up to 16, so LAT and V hold 16 n rows). LAT rows --lat-ld apart (512: x_emb's K)
        # [128 values | 1.0 | junk after, which must stay]; V rows 1024 apart (the final GEMM's N; junk past 128); dt =
        # sigma_s+1 - sigma_s of the distilled schedule's step --head (fp32)
        N = a.T or 4096
        rows = EL // 128
        n = -(-N // rows)
        n += (-n) % 16                                  # whole elements per core
        Tp = n * rows
        LL, VL, s = a.lat_ld, 1024, a.head
        lat = bf(rng.standard_normal((Tp, LL)) * 3)
        lat[:N, :128] = bf(rng.standard_normal((N, 128)))
        lat[:, 128] = 1.0
        v = bf(rng.standard_normal((Tp, VL)) * 3)
        v[:, :128] = bf(rng.standard_normal((Tp, 128)))
        dt = np.float32(LTX_SIGMAS[s + 1]) - np.float32(LTX_SIGMAS[s])
        pb = np.zeros(3 * EL, bfloat16)
        pb[EL:EL + 2] = np.array([dt], np.float32).view(np.uint16).view(bfloat16)
        bufs = {"X": lat, "B": v, "P": pb}
        tile = lambda ld: {"kind": "tile24", "off": 0, "ld": ld, "n": n}  # noqa: E731
        spec |= {"op": "euler", "a": tile(LL), "b": tile(VL), "y": tile(LL), "p_off": EL, "n_par": 1, "real_T": N}
        size_over = {"X": Tp * LL, "B": Tp * VL, "P": 3 * EL, "Y": Tp * LL, "Z": EL}
        harness = {"args": "X B P X Z", "reload": ["X"], "dump": {"Y": "X"}}
        ref["Y"] = (lat[:, :128].astype(np.float64) + float(dt) * v[:, :128].astype(np.float64)).astype(np.float32)
        extra["init_Y"] = lat.astype(np.float32)
        out_ld = LL
        T = N
    elif op == "silu":
        x = bf(rng.standard_normal((T, EL)) * 3)
        bufs = {"X": x}
        spec |= {"a": row(T), "y": row(T)}
        xf = x.astype(np.float64)
        ref["Y"] = xf / (1 + np.exp(-xf))

    outs = {"Y": ref["Y"].shape}
    if "Z" in ref:
        outs["Z"] = ref["Z"].shape
    sizes = {k: int(np.asarray(bufs[k]).size) if k in bufs else EL for k in ("X", "B", "P")}
    sizes |= {k: int(np.prod(outs[k])) if k in outs else EL for k in ("Y", "Z")}
    if op == "euler":
        sizes["Y"] = int(np.asarray(bufs["X"]).size)
    if out_ld:
        sizes |= {k: outs[k][0] * out_ld for k in outs}
    if size_over:
        sizes = dict(size_over)
    spec["sizes"] = sizes
    (out / "spec.json").write_text(json.dumps(spec))
    for k in ("X", "B", "P"):
        np.asarray(bufs.get(k, np.zeros(EL, bfloat16)), dtype=bfloat16).tofile(out / f"{k}.bin")
    for k in (harness or {}).get("init", ()):
        np.asarray(bufs[k], dtype=bfloat16).tofile(out / f"{k}.bin")
    np.savez(out / "ref.npz", op=op, ld=out_ld or 0, **{f"ref_{k}": v for k, v in ref.items()},
             **{f"shape_{k}": np.array(v.shape) for k, v in ref.items()}, **extra)

    if a.build:
        b = Path(a.build).resolve()
        cfg = ["device", f"xclbin G {b / 'final.xclbin'}", f"kernelx k G {b / 'insts.bin'}"]
        cfg += [f"buf {k} {sizes[k] * 2} {k}.bin" for k in ("X", "B", "P")]
        if harness:
            init = harness.get("init", ())
            cfg += [f"buf {k} {sizes[k] * 2}" + (f" {k}.bin" if k in init else "") for k in ("Y", "Z")]
            for _ in range(a.runs):
                cfg += [f"load {k} {k}.bin" for k in harness.get("reload", ())]
                cfg += [f"run k {harness['args']}"]
            cfg += [f"dump {src} {k}.out {sizes[src] * 2}" for k, src in harness["dump"].items()] + [""]
        else:
            cfg += [f"buf {k} {sizes[k] * 2}" for k in ("Y", "Z")]
            cfg += ["run k X B P Y Z"] * a.runs
            cfg += [f"dump {k} {k}.out {sizes[k] * 2}" for k in outs] + [""]
        (out / "run.cfg").write_text("\n".join(cfg))
    print(f"{op}: T={T} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

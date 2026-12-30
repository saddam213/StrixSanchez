r"""h3v_pipeline: MiniMax-H3 (MiniMaxAI/MiniMax-H3's joint video and audio DiT as multimodalart/MiniMax-H3-Pruned ships
it: diffusers shards, every AdaLN projection folded to rank 8 over an interpolated time table; diffusers'
MiniMaxH3Transformer3DModel, the checkpoint's remote-code MiniMaxH3PrunedTransformer3DModel and the minimax_h3 modular
pipeline are the reference) text to video with sound on the NPU, 4 steps with a turbo LoRA merged into the weights at
export -- the schedule of a preset (the 4 denoising steps; the text path and both decoders are the CPU's), the weight
packing, the parameter buffers, the request element the engine writes and the stream specs, on the kernel sets
klein_pipeline.py runs on (dit_gemm, dit_fa, dit_ew built EW_EL=2688 EW_ROPE=h3v). H3-Image's blocks over video and audio
rows: read h3_pipeline first.

The transformer: H3-Image's 50 single-stream blocks (hidden 5376, 56 heads of 128, SwiGLU 14336, RMSNorm eps 1e-5, no
biases), every block tensor the same name and shape. A row's modulation is its (timestep, tag)'s: video rows tag 0 and
text rows tag 1 at the video's t, audio rows tag 2 at the audio's t (the two schedules of a step); norm_out's at the
row's t. Ends: proj_in (96 -> 5376) over video rows, audio_proj_in (32 -> 5376) over audio rows, proj_out (5376 -> 96)
and audio_proj_out (5376 -> 32), fp32 with biases. The pruned AdaLN: c(t) = lerp of time_embedder.table [1025, 8] at
t * 1024 (no SiLU), a block's modulation bf16(float32(bf16(bf16(c) W8^T)) + folded_bias) [3 tags, 6 chunks, 5376],
norm_out's likewise [shift | scale].

Rows. [text 1024 | audio segment seg | video N_b], M = 1024 + seg + N_b:
    text      rows 0..L-1 the prompt (TXT0, the CPU text path's output); L..1023 padding
    audio     the bucket's segment of seg rows (a multiple of 512) holds 2 A rows (A = round(frames 40 / 24) latents a
              channel, stereo), its LAST 2 A, channel-major (left 0..A-1, then right), its first P = seg - 2 A rows
              padding -- so the text window's padding and the segment's are one key range [L, 1024 + P)
    video     N = F (height / 32) (width / 32) tokens (f, r, c) row-major (F = 5 n + 2 latent frames of 17 n + 5
              frames), then padding to N_b
Attention keys: [0, L), [1024 + P, 1024 + seg + N): dit_fa's key gap [L, 1024 + P) (gap_lo the head "gl" = L, gap_hi the
head "gh" = 1024 + P) and its valid length (the head "vl" = 1024 + seg + N). The padding rows are keys nobody reads and
queries nobody reads back: a video's rows see what they would see in a segment of exactly 2 A rows.

Buckets (presets): a preset is (seg, N_b), named by its rows M (unique: PRESETS). It runs every 17 n + 5 frames whose 2 A
<= seg (up to Preset.max_frames) at any width x height (multiples of 32) whose N <= N_b: the frames' A and P are the
request's (the qk run's request element and the head gh), the grid and frames too, N the head vl's. The engine picks:
frames snapped up to 17 n + 5 (the pipeline's align_num_frames), then the preset of the fewest rows that holds the audio
and the video. t3584 (seg 512, N_b 2048: 512x288 up to 39 frames), t7168 (512, 5632: 512x288x124), t9728 (512, 8192:
640x352x124), t14848 (1024, 12800: 768x448 / 448x768 x124, 512x288 up to 294 frames); a seg of 512 holds up to 141
frames, 1024 up to 294.

Positions (RoPE: H3-Image's rotate-half on a head's first 96 dims, 16 frequencies per axis t, h, w, f_j = the model's
float32 inv_freq): text row j at (j, 0, 0); audio row (ch, k) at (L + k, 0, w_0 if ch == 0 else w_last); video token
(f, r, c) at (L + T(f), h_r, w_c), T(f) = 5/3 (0, 1, 5, 9, 13)[f % 5] + 85/3 (f // 5) (the cumulative 5/3 (1, 4, 4, 4,
4) spans, float64), h_r = o_h + r D, w_c = o_w + c D (H3-Image's axes: D = 64 / sqrt(Hl Wl), o_h = 16 (1 - Hl / sqrt(Hl
Wl)), o_w likewise, Hl x Wl = px / 16); positions float64, rounded to float32 by the model. dit_ew qk "h3v" turns the
three row ranges from static tables (PARAMS) and a per-request element the host writes into every block's qk run
(rope_request: the grid, F, A, P, L and the tables of its origins and steps).

Widths and the rest of the packing: h3_pipeline's (X, Y, TXT0 rows 6144; N1 rows 5632 with the ones column at 5376;
QKV [q 63 slots | k 63 slots | v 7168 | 256 zero]; FF value|gate with dit_gemm's SwiGLU epilogue; q / k channels
permuted per head, head_perm).

Per step s, in dispatch order:
    x_emb audio (LAT's segment -> X rows 1024.., audio_proj_in, its bias via LAT's ones column 32), x_emb video (LAT's
    video rows -> X rows 1024 + seg.., proj_in, ones column 96); block 0's norm1 (text rows from TXT0, audio, video);
    50 blocks: q|k|v, q / k norm + RoPE (3 elements), attention, o, residual (text, audio, video), norm2 (3), ff in, ff
    out, residual (3), the next block's norm1 (3) -- the last block's text rows are not read after its attention, so
    their residuals and norm are skipped; the final norm (audio rows at t_a, video rows at t_v, into N1); one head GEMM
    over N1's media rows -> V (proj_out at columns 0..95, audio_proj_out at 128..159, biases via N1's ones column);
    euler video LAT += dt_v V[:, 0:128] over the video rows, euler audio LAT += dt_a V[:, 128:256] over the segment.

LAT rows (128 apart): [lead pad LP | audio segment seg | video N_b | tail pad]: the audio euler's tile views (21 tokens
an element, 336 a core column pair) cover the lead pad and the segment exactly (LP = their rows - seg), the video
euler's start at the video rows and run into the tail; every view starts on a 4 KiB page. A video row is [96 values |
1.0 at 96 | 0] (value 4 ch + 2 dy + dx = channel ch of latent pixel (2 r + dy, 2 c + dx): the pipeline's patchify), an
audio row [32 values | 1.0 at 32 | 0] (value = latent channel). V's rows are LAT's: the head GEMM writes the media
rows, the pads stay zero, so an euler over a pad row adds 0 (the audio euler's V columns 128..255 of a video row and the
video euler's 96..127 are zero by the head's packing: the ones columns stay 1.0 exactly).

Sigmas: MiniMaxH3Scheduler's two grids at the turbo LoRA's shifts (video 12, audio 3 for lightx2v's 4-step v0.1):
base = linspace(1, 0, steps + 1), sigma = s base / (1 + (s - 1) base) (float32), t = float32(1 - sigma), dt = sigma -
sigma_next (float32: x + dt v, v the data-ward velocity; the scheduler's blend form is the same update to float32
rounding). Nothing depends on the video's size or the prompt: MOD and DT are made once, at export (mod_4.bin, dt_4.bin).

Modulation (MOD, h3v_mod_params): per step, block and tag (video, text, audio) H3-Image's four runs n1 = [slack | w1 (1
+ scale_msa) | shift_msa | slack], g1 = [gate_msa], n2, g2 (each on its own 4 KiB pages); after the blocks the final
runs [slack | wf (1 + scale_f) | shift_f | slack] at t_v (video rows) and at t_a (audio rows). DT: per step [dt_v slot |
dt_a slot].
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_pipeline as hp  # noqa: E402  (H3-Image's packing, widths and dit_ew parameter builders)
import flex_plan as fx  # noqa: E402
import klein_pipeline as kp  # noqa: E402

FAMILY = "MiniMax-H3-Video-NPU2"

# ---------------------------------------------------------------------------- shape (H3-Image's blocks)

H, EL, X_LD, K_LD, ONE_COL = hp.H, hp.EL, hp.X_LD, hp.K_LD, hp.ONE_COL
HEADS, HD, INNER = hp.HEADS, hp.HD, hp.INNER
EL_HEADS, SLOTS, QK_ELEMS = hp.EL_HEADS, hp.SLOTS, hp.QK_ELEMS
K_COL, V_COL, QKV_LD = hp.K_COL, hp.V_COL, hp.QKV_LD
MLP, N_LAYERS, NORM_EPS = hp.MLP, hp.N_LAYERS, hp.NORM_EPS
L_TXT = 1024                                 # the text window: the prompt's tokens, at most
TEXT_DIM = 5120                              # context_embedder's input (the CPU text path's)
LAT_LD = 128                                 # a LAT row
VID_CH, VID_ONE = 96, 96                     # a video token's values (24 channels x 2 x 2), x_emb's bias column
AUD_CH, AUD_ONE = 32, 32                     # an audio latent's values, x_emb's bias column
V_LD = 1024                                  # the head GEMM's N
HEAD_V_COL, HEAD_A_COL = 0, 128              # V's columns of proj_out (96) and of audio_proj_out (32)
EULER_ROWS = EL // 128                       # tokens per euler element (21)
SEG_STEP = 512                               # the audio segment's granularity (dit_gemm M % 512)
VID_STEP = 512                               # a preset's video rows (N_b) likewise
STEPS = 4                                    # the turbo LoRA's NFE
PATCH_PX = SIZE_STEP = 32                    # a token is 32 x 32 px (VAE x16, patch 2)
VAE_S = 16
FPS = 24
FRAME_STEP, FIRST_FRAMES = 17, 5             # frames 17 n + 5 (the VAE's 17-frame chunks to 5 latents)
LATENT_STEP, LATENT_FIRST = 5, 2             # latent frames 5 n + 2
AUDIO_RATE = 40                              # audio latents a second (32 kHz, hop 800)
AUDIO_CHANNELS = 2                           # stereo, channel-major rows
SAMPLE_RATE = 32000
MODALITIES = 3                               # the AdaLN table's rows: t_index * 3 + tag
TAG_VIDEO, TAG_TEXT, TAG_AUDIO = 0, 1, 2
TAGS = (TAG_VIDEO, TAG_TEXT, TAG_AUDIO)
TIME_TABLE = 1024                            # time_embedder.table's intervals (1025 rows)
ADALN_RANK = 8
ROPE_FREQS, ROT = hp.ROPE_FREQS, hp.ROT      # 16 frequencies per axis, 96 rotated dims of a head
SPATIAL = hp.SPATIAL                         # _ROPE_SPATIAL_SCALE
FRAME_RESCALE = 5.0 / 3.0                    # _ROPE_FRAME_RESCALE
FRAMES_PER_LATENT = (1, 4, 4, 4, 4)          # _ROPE_FRAMES_PER_LATENT

# The turbo LoRA merged at export (export_h3v_bundle.py --lora): lightx2v/Minimax-h3-Turbo's FL2VA 4-step v0.1 (544p,
# mixed aspect ratios, a DMD checkpoint of text-to-video+audio at 4 NFE), its training shifts 12 (video) and 3 (audio),
# alpha 8 over rank 128 (ModelTC's diffusers inference script: the file has no alpha of its own).
SHIFT_VIDEO, SHIFT_AUDIO = 12.0, 3.0
LORA_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")

# The dit_ew build this model's streams need (dit_ew.py reads both when it is imported), and dit_fa's head dimension.
EW_ENV = {"EW_EL": str(EL), "EW_ROPE": "h3v"}
FA_HD = HD

# Runtime parameters an op's stream takes from head kernels (export_flex_kernels' heads), as the base value a stream
# is built with and the value of its probe build: the attention's (the qk op's grid is in its run's request element).
from flex_plan import (  # noqa: E402  (the probe values most families share)
    VL_PROBE,
    GL_BASE, GL_PROBE,                       # dit_fa (DF_GAP): gap_lo, L
    GH_BASE, GH_PROBE,                       # dit_fa (DF_GAP): gap_hi, the first audio row
)
ATTN_HEADS = {"vl": "media", "gl": "text", "gh": "audio"}

# What the engine sets a head to, by the name an op's "heads" gives (the schedule repeats it).
HEAD_VALUES = {
    "text": "L, the prompt's tokens (the text rows in use, 1..1024): the key gap's start",
    "media": "1024 + seg + N: the text window, the preset's audio segment and the video's tokens N = F (height / 32) "
             "(width / 32): the attention's valid length",
    "audio": "1024 + seg - 2 A: the first audio row (A = round(frames 40 / 24)), the key gap's end",
}


bf = fx.bf                                   # float32 of bf16(x), round to nearest even


def page(nb: int) -> int:
    return nb + (-nb) % hp.PAGE


# ---------------------------------------------------------------------------- frames, tokens, presets

def align_frames(frames: int) -> int:
    """frames snapped up to the next 17 n + 5 (the pipeline's align_num_frames)."""
    if frames < 1:
        raise ValueError(f"frames must be positive (got {frames})")
    return frames + (FIRST_FRAMES - frames % FRAME_STEP) % FRAME_STEP


def latent_frames(frames: int) -> int:
    """F = 5 n + 2 for frames = 17 n + 5 (video_latent_num_frames)."""
    if frames < FIRST_FRAMES or frames % FRAME_STEP != FIRST_FRAMES:
        raise ValueError(f"a video is 17 n + 5 frames (got {frames})")
    return (frames - FIRST_FRAMES) // FRAME_STEP * LATENT_STEP + LATENT_FIRST


def audio_latents(frames: int) -> int:
    """A = round(frames / 24 * 40), the audio latents a channel (audio_latent_num_frames; frames 17 n + 5 never tie)."""
    return int(round(frames / FPS * AUDIO_RATE))


def video_grid(frames: int, height: int, width: int) -> tuple[int, int, int]:
    """(F, grid_h, grid_w): latent frames and tokens down and across of a video (sides multiples of 32 px)."""
    if height % PATCH_PX or width % PATCH_PX or height <= 0 or width <= 0:
        raise ValueError(f"sides are multiples of {PATCH_PX} px (got {width} x {height})")
    return latent_frames(frames), height // PATCH_PX, width // PATCH_PX


def video_tokens(frames: int, height: int, width: int) -> int:
    F, gh, gw = video_grid(frames, height, width)
    return F * gh * gw


euler_elems = fx.euler_elems_of(EULER_ROWS)    # dit_ew euler's elements of a bucket's tokens


def audio_rows(frames: int) -> int:
    """2 A: the audio rows of a video (both channels)."""
    return AUDIO_CHANNELS * audio_latents(frames)


@dataclass(frozen=True)
class Preset:
    """A bucket: an audio segment of `seg` rows and `video_rows` N_b video token rows (multiples of 512). It runs every
    17 n + 5 frames whose 2 A audio rows fit the segment and whose F (height / 32) (width / 32) tokens fit N_b."""
    seg: int
    video_rows: int

    def __post_init__(self):
        if self.seg <= 0 or self.seg % SEG_STEP:
            raise ValueError(f"a preset's audio segment is a positive multiple of {SEG_STEP} (got {self.seg})")
        if self.video_rows <= 0 or self.video_rows % VID_STEP:
            raise ValueError(f"a preset's video rows are a positive multiple of {VID_STEP} (got {self.video_rows})")

    @property
    def max_frames(self) -> int:
        """The most frames (17 n + 5) whose audio rows fit the segment."""
        n = 0
        while audio_rows(FIRST_FRAMES + FRAME_STEP * (n + 1)) <= self.seg:
            n += 1
        return FIRST_FRAMES + FRAME_STEP * n

    def audio_pad(self, frames: int) -> int:
        """P: the segment's padding rows before a video's audio rows."""
        if audio_rows(frames) > self.seg:
            raise ValueError(f"{frames} frames have {audio_rows(frames)} audio rows, the segment {self.seg}")
        return self.seg - audio_rows(frames)

    def gap_hi(self, frames: int) -> int:
        """The key gap's end (the head gh): the first audio row."""
        return L_TXT + self.audio_pad(frames)

    @property
    def rows(self) -> int:
        """M: the joint sequence's rows."""
        return L_TXT + self.seg + self.video_rows

    @property
    def audio_tiles(self) -> int:
        """Rows the audio euler covers: the lead pad and the segment."""
        return EULER_ROWS * euler_elems(self.seg)

    @property
    def lead(self) -> int:
        """LP: LAT's / V's rows before the audio segment."""
        return self.audio_tiles - self.seg

    @property
    def video_tiles(self) -> int:
        """Rows the video euler covers from the first video row."""
        return EULER_ROWS * euler_elems(self.video_rows)

    @property
    def lat_rows(self) -> int:
        return self.lead + self.seg + self.video_tiles

    @property
    def key(self) -> str:
        return kp.bucket_key(self.rows)

    def fits(self, frames: int, tokens: int) -> bool:
        """Whether a video of `frames` (17 n + 5) and `tokens` video tokens runs in the preset."""
        return audio_rows(frames) <= self.seg and tokens <= self.video_rows

    def describe(self) -> dict:
        """The preset's numbers: rows of the joint sequence (X, N1, ...) and of LAT / V (lat_*: the lead pad's rows
        before the segment, the segment's end = the video's first LAT and V row). A video's audio rows are the segment's
        last 2 A: X rows from x_video_row - 2 A, LAT rows from lat_video_row - 2 A."""
        return {"video_rows": self.video_rows, "rows": self.rows, "audio_segment": self.seg,
                "max_audio_latents": self.seg // AUDIO_CHANNELS, "max_frames": self.max_frames,
                "x_video_row": L_TXT + self.seg, "lat_lead": self.lead, "lat_video_row": self.lead + self.seg,
                "lat_rows": self.lat_rows}


# Every preset a planner knows, by its rows M (which must be unique: it is the bucket's name): 512x288 up to 39 frames,
# 512x288x124, 640x352x124 and 768x448x124 (or 512x288 up to 294 frames, 12 s).
KNOWN_PRESETS = [Preset(512, 2048), Preset(512, 5632), Preset(512, 8192), Preset(1024, 12800)]
PRESETS = {p.rows: p for p in KNOWN_PRESETS}
assert len(PRESETS) == len(KNOWN_PRESETS), "two presets have the same rows"
DEFAULT_BUCKETS = tuple(PRESETS)


def preset(rows: int) -> Preset:
    if rows not in PRESETS:
        raise KeyError(f"no preset has {rows} rows (h3v_pipeline.KNOWN_PRESETS: {sorted(PRESETS)})")
    return PRESETS[rows]


def pick_preset(frames: int, tokens: int, buckets=None) -> Preset | None:
    """The engine's rule: the preset of the fewest rows whose segment holds the frames' audio rows and whose video rows
    hold the tokens (frames already 17 n + 5); None when none does."""
    ok = [p for p in (preset(b) for b in (buckets or PRESETS)) if p.fits(frames, tokens)]
    return min(ok, key=lambda p: p.rows) if ok else None


def select_preset(frames: int, height: int, width: int, buckets=None) -> Preset:
    """What the engine does: frames snapped to 17 n + 5, then pick_preset."""
    frames = align_frames(frames)
    n = video_tokens(frames, height, width)
    p = pick_preset(frames, n, buckets)
    if p is None:
        raise ValueError(f"no preset runs {frames} frames of {width} x {height} ({n} video tokens)")
    return p


# ---------------------------------------------------------------------------- sigmas and modulation

def h3v_sigmas(shift: float, steps: int = STEPS) -> np.ndarray:
    """A schedule's sigmas (float32, steps + 1 values, terminal 0): MiniMaxH3Scheduler.set_timesteps(steps + 1):
    base = linspace(1, 0, steps + 1) (float32), sigma = s base / (1 + (s - 1) base) in float32."""
    base = np.linspace(1.0, 0.0, steps + 1).astype(np.float32)
    s = np.float32(shift)
    sig = (s * base / (np.float32(1) + (s - np.float32(1)) * base)).astype(np.float32)
    assert (np.diff(sig) < 0).all() and sig[-1] == 0, sig
    return sig


def model_time(sig: np.ndarray) -> np.ndarray:
    """The transformer's timesteps (float32, one per step): float32(1 - sigma)."""
    sig = np.asarray(sig, np.float32)
    return (np.float32(1) - sig[:-1]).astype(np.float32)


def step_dt(sig: np.ndarray) -> np.ndarray:
    """dt_s = sigma_s - sigma_{s+1} (float32): x + dt v, v the data-ward velocity."""
    sig = np.asarray(sig, np.float32)
    return (sig[:-1] - sig[1:]).astype(np.float32)


def grids(shift_video: float = SHIFT_VIDEO, shift_audio: float = SHIFT_AUDIO, steps: int = STEPS):
    """(sigmas video, sigmas audio)."""
    return h3v_sigmas(shift_video, steps), h3v_sigmas(shift_audio, steps)


def time_coords(table, ts) -> np.ndarray:
    """c(t) [n, 8] float32: MiniMaxH3PrunedTimeEmbedder, the table row lerp at clamp(t, 0, 1) * 1024 (float32;
    torch.lerp's two-sided formula)."""
    tab = np.asarray(table, np.float32)
    n = tab.shape[0] - 1
    pos = (np.clip(np.asarray(ts, np.float32), np.float32(0), np.float32(1)) * np.float32(n)).astype(np.float32)
    lo = np.minimum(np.floor(pos), n - 1).astype(np.int64)
    w = (pos - lo.astype(np.float32)).astype(np.float32)[:, None]
    a, b = tab[lo], tab[lo + 1]
    out = np.where(np.abs(w) < np.float32(0.5), a + w * (b - a), b - (b - a) * (np.float32(1) - w))
    return out.astype(np.float32)


def adaln_out(w8, folded_bias, c) -> np.ndarray:
    """A pruned AdaLN module's output [n, out] (bf16 values as float32): bf16(float32(bf16(bf16(c) W8^T)) +
    folded_bias) -- the 8-wide bf16 Linear (fp32 accumulation, its output rounded once), the fp32 bias outside it."""
    y = bf(bf(c) @ bf(w8).T)
    return bf(y + np.asarray(folded_bias, np.float32))


MOD_CHUNKS = hp.MOD_CHUNKS                   # adaln_proj's order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
MOD_RUNS = hp.MOD_RUNS                       # gate_mlp; the runs n1, g1, n2, g2
N_RUN, G_RUN, N_SLOT, G_SLOT = hp.N_RUN, hp.G_RUN, hp.N_SLOT, hp.G_SLOT
RUN_OFF, MOD_SLOT = hp.RUN_OFF, hp.MOD_SLOT  # one tag of a block
BLOCK_SLOT = MODALITIES * MOD_SLOT           # [video | text | audio], by tag
FIN_OFF = N_LAYERS * BLOCK_SLOT              # then the final runs: [video (t_v) | audio (t_a)]
MOD_STEP = FIN_OFF + 2 * N_SLOT              # bytes per step
DT_SLOT = hp.DT_SLOT                         # bytes: slack, dt (fp32 at its start), slack, pad
DT_STEP = 2 * DT_SLOT                        # [dt_v | dt_a]
assert BLOCK_SLOT % hp.PAGE == 0 and MOD_STEP % hp.PAGE == 0 and DT_SLOT % hp.PAGE == 0


def mod_offset(s: int, j: int, tag: int, run: str) -> int:
    """MOD's byte offset of step s, block j, tag `tag`'s run (n1, g1, n2, g2)."""
    return s * MOD_STEP + j * BLOCK_SLOT + tag * MOD_SLOT + RUN_OFF[run]


def fin_offset(s: int, audio: bool = False) -> int:
    """MOD's byte offset of step s's final run (the video rows', or the audio rows')."""
    return s * MOD_STEP + FIN_OFF + (N_SLOT if audio else 0)


def dt_offset(s: int, audio: bool = False) -> int:
    return s * DT_STEP + (DT_SLOT if audio else 0)


def small_tensor_names() -> list[str]:
    """What MOD, PARAMS and the end weights read besides the blocks' GEMM weights (exporters keep these)."""
    names = ["time_embedder.table", "norm_out.linear.weight", "norm_out.folded_bias", "norm_out.norm.weight",
             "proj_in.weight", "proj_in.bias", "audio_proj_in.weight", "audio_proj_in.bias",
             "proj_out.weight", "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias"]
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}."
        names += [p + "adaln_proj.linear.weight", p + "adaln_proj.folded_bias", p + "norm1.weight", p + "norm2.weight",
                  p + "attn.norm_q.weight", p + "attn.norm_k.weight"]
    return names


def mod_vectors(get, sig_v: np.ndarray, sig_a: np.ndarray, blocks=range(N_LAYERS)) -> dict:
    """{(block, tag, chunk): float32 [steps, 5376]} at each tag's timesteps (video and text t_v, audio t_a) and
    {("final", "video" | "audio", "shift" | "scale")}: norm_out's at t_v / t_a. bf16 values (adaln_out)."""
    tv, ta = model_time(sig_v), model_time(sig_a)
    table = get("time_embedder.table")
    cv, ca = time_coords(table, tv), time_coords(table, ta)
    steps = len(tv)
    out = {}
    for j in blocks:
        p = f"transformer_blocks.{j}.adaln_proj."
        w8, fb = get(p + "linear.weight"), get(p + "folded_bias")
        mv = adaln_out(w8, fb, cv).reshape(steps, MODALITIES, len(MOD_CHUNKS), H)
        ma = adaln_out(w8, fb, ca).reshape(steps, MODALITIES, len(MOD_CHUNKS), H)
        for tag in TAGS:
            m = ma if tag == TAG_AUDIO else mv
            for c, name in enumerate(MOD_CHUNKS):
                out[(j, tag, name)] = np.ascontiguousarray(m[:, tag, c])
    w8, fb = get("norm_out.linear.weight"), get("norm_out.folded_bias")
    for which, c in (("video", cv), ("audio", ca)):
        f = adaln_out(w8, fb, c).reshape(steps, 2, H)
        out[("final", which, "shift")] = np.ascontiguousarray(f[:, 0])
        out[("final", which, "scale")] = np.ascontiguousarray(f[:, 1])
    return out


def h3v_mod_params(get, sig_v: np.ndarray | None = None, sig_a: np.ndarray | None = None,
                   blocks=range(N_LAYERS), final: bool = True) -> np.ndarray:
    """MOD (bf16 [steps * MOD_STEP / 2]) of the grids (default the turbo's: grids()): per step, block and tag the rms2
    runs n1 = [slack | bf16(w1 (1 + scale_msa)) | shift_msa | slack] (folded in fp32, rounded once:
    make_test.h3_norm_params), n2 likewise with w2 and the mlp chunks, the gadd runs g1 = gate_msa, g2 = gate_mlp; then
    the final runs (video at t_v, audio at t_a) [slack | bf16(wf (1 + scale_f)) | shift_f | slack]. get reads the
    checkpoint as float32. Blocks not in `blocks` (and the finals unless `final`) are left zero."""
    if sig_v is None or sig_a is None:
        sig_v, sig_a = grids()
    steps = len(sig_v) - 1
    v = mod_vectors(get, sig_v, sig_a, blocks)
    ewp = ew_params()
    out = np.zeros(steps * MOD_STEP // 2, bfloat16)
    runs = (("n1", "g1", "norm1", "shift_msa", "scale_msa", "gate_msa"),
            ("n2", "g2", "norm2", "shift_mlp", "scale_mlp", "gate_mlp"))
    for j in blocks:
        w = {n: bf(get(f"transformer_blocks.{j}.{n}.weight")) for n in ("norm1", "norm2")}
        for s in range(steps):
            for tag in TAGS:
                for nr, gr, norm, sh, sc, g in runs:
                    p = mod_offset(s, j, tag, nr) // 2 + EL
                    out[p:p + 2 * H] = ewp.h3_norm_params(w[norm], v[(j, tag, sc)][s], v[(j, tag, sh)][s]).ravel()
                    p = mod_offset(s, j, tag, gr) // 2
                    out[p:p + H] = ewp.h3_gate_params(v[(j, tag, g)][s]).ravel()
    if final:
        wf = bf(get("norm_out.norm.weight"))
        for s in range(steps):
            for which in ("video", "audio"):
                p = fin_offset(s, which == "audio") // 2 + EL
                out[p:p + 2 * H] = ewp.h3_norm_params(wf, v[("final", which, "scale")][s],
                                                      v[("final", which, "shift")][s]).ravel()
    return out


def dt_params(sig_v: np.ndarray | None = None, sig_a: np.ndarray | None = None) -> np.ndarray:
    """DT: per step [dt_v | dt_a], each its slot (dt = sigma_s - sigma_{s+1} as fp32 at the slot's second element)."""
    if sig_v is None or sig_a is None:
        sig_v, sig_a = grids()
    steps = len(sig_v) - 1
    slot = DT_SLOT // 2
    dv = kp.dt_params(sig_v, steps, el=EL, slot=slot, sign=-1.0).reshape(steps, 1, slot)
    da = kp.dt_params(sig_a, steps, el=EL, slot=slot, sign=-1.0).reshape(steps, 1, slot)
    return np.concatenate([dv, da], 1).reshape(-1)


# ---------------------------------------------------------------------------- weights

def lora_delta(A: np.ndarray, B: np.ndarray, scale: float) -> np.ndarray:
    """scale B A (float32 [out, in]): a LoRA's update of a Linear's weight, computed in float32."""
    return (np.float32(scale) * (np.asarray(B, np.float32) @ np.asarray(A, np.float32))).astype(np.float32)


def lora_modules() -> list[str]:
    """The blocks' Linears a turbo LoRA updates (their names without ".weight")."""
    return [f"transformer_blocks.{j}.{t}" for j in range(N_LAYERS) for t in LORA_TARGETS]


def _x_emb(g, w: str, b: str, ch: int) -> np.ndarray:
    """An input projection over a LAT row (ch values, then the ones column: its bias)."""
    out = hp._grid(g(w).T, 512, X_LD)
    out[ch, :H] = g(b)
    return out


def _head(g) -> np.ndarray:
    """proj_out at V's columns 0..95 and audio_proj_out at 128..159 over an N1 row, their biases at the ones column."""
    out = np.zeros((K_LD, V_LD), np.float32)
    out[:H, HEAD_V_COL:HEAD_V_COL + VID_CH] = g("proj_out.weight").T
    out[ONE_COL, HEAD_V_COL:HEAD_V_COL + VID_CH] = g("proj_out.bias")
    out[:H, HEAD_A_COL:HEAD_A_COL + AUD_CH] = g("audio_proj_out.weight").T
    out[ONE_COL, HEAD_A_COL:HEAD_A_COL + AUD_CH] = g("audio_proj_out.bias")
    return out


def dit_weight_specs() -> dict[str, tuple]:
    """{packed name: (K, N, builder(get) -> float32 [K, N], source tensors)}; get reads the transformer (with the turbo
    LoRA merged into the blocks' Linears: the exporter's getter)."""
    specs = {
        "x_emb_v": (512, X_LD, lambda g: _x_emb(g, "proj_in.weight", "proj_in.bias", VID_CH),
                    ("proj_in.weight", "proj_in.bias")),
        "x_emb_a": (512, X_LD, lambda g: _x_emb(g, "audio_proj_in.weight", "audio_proj_in.bias", AUD_CH),
                    ("audio_proj_in.weight", "audio_proj_in.bias")),
        "head": (K_LD, V_LD, _head, ("proj_out.weight", "proj_out.bias", "audio_proj_out.weight",
                                     "audio_proj_out.bias")),
    }
    for j in range(N_LAYERS):
        p = f"transformer_blocks.{j}."
        specs |= {
            f"l{j}.qkv": (K_LD, QKV_LD, lambda g, p=p: hp._qkv(g, p),
                          tuple(p + f"attn.to_{c}.weight" for c in "qkv")),
            f"l{j}.o": (INNER, X_LD, lambda g, p=p: hp._grid(g(p + "attn.to_out.0.weight").T, INNER, X_LD),
                        (p + "attn.to_out.0.weight",)),
            f"l{j}.ffin": (K_LD, 2 * MLP, lambda g, p=p: hp._ffin(g, p), (p + "ff.net.0.proj.weight",)),
            f"l{j}.ffout": (MLP, X_LD, lambda g, p=p: hp._grid(g(p + "ff.net.2.weight").T, MLP, X_LD),
                            (p + "ff.net.2.weight",)),
        }
    return specs


def block_weights(j: int) -> list[str]:
    return [f"l{j}.qkv", f"l{j}.o", f"l{j}.ffin", f"l{j}.ffout"]


GLOBAL_WEIGHTS = ("x_emb_v", "x_emb_a", "head")


def block_tensor_names(j: int) -> list[str]:
    """Block j's GEMM weights' source tensors (0.77 GB bf16)."""
    p = f"transformer_blocks.{j}."
    return [p + n for n in ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight",
                            "ff.net.0.proj.weight", "ff.net.2.weight")]


# ---------------------------------------------------------------------------- parameters

# dit_ew's EW_ROPE=h3v parameter runs (designs/dit_ew/README.md, MiniMax-H3-Video), built by its make_test.py at EL 2688
# (ew_params): rms2 h3_norm_params, gadd h3_gate_params (H3-Image's), qk [slack | static | request | slack] ("n_par":
# 2, h3v_qk_params): the static element holds wq | wk (h3_perm's order) and BIT[k] (k < 11), the request element the
# host's (rope_request: make_test.h3v_rope_request, the rows' layout and the turns' tables).
QK_PAR = 2
REQ_ELEM = 1


def ew_params():
    """dit_ew's parameter builders at EL 2688 (make_test.py reads EW_EL when it is loaded)."""
    return hp.ew_params()


def qk_static(ewp, wq, wk, request: np.ndarray | None = None) -> np.ndarray:
    """A block's qk run ([static | request], bf16 [2, EL]): make_test.h3v_qk_params."""
    return ewp.h3v_qk_params(wq, wk, request)


def request_values(L: int, frames: int, height: int, width: int, p: Preset) -> dict:
    """What a request's element is made of (and the heads): the prompt's tokens, the video's grid and frames, the audio
    rows and where each row range starts."""
    if not 1 <= L <= L_TXT:
        raise ValueError(f"the prompt has 1..{L_TXT} tokens (got {L})")
    F, gh, gw = video_grid(frames, height, width)
    if not p.fits(frames, F * gh * gw):
        raise ValueError(f"{frames} frames of {width} x {height} do not run in preset {p}")
    P = p.audio_pad(frames)
    return {"L": L, "grid_w": gw, "grid_h": gh, "tokens_per_frame": gh * gw, "F": F, "A": audio_latents(frames),
            "P": P, "audio_row0": L_TXT + P, "video_row0": L_TXT + p.seg, "N": F * gh * gw, "Hl": height // VAE_S,
            "Wl": width // VAE_S, "vl": L_TXT + p.seg + F * gh * gw, "gl": L, "gh": L_TXT + P}


def rope_request(L: int, frames: int, height: int, width: int, p: Preset) -> np.ndarray:
    """The qk run's request element (EL bf16 slots): make_test.h3v_rope_request(L, F, Hl, Wl, A, n_txt=1024, seg) --
    int32 grid_w, grid_h, tpf, F, A, P, n_txt, a0, v0, N, L, then fp32 cos | sin tables of L f, o_h f, o_w f, (o_w +
    (grid_w - 1) D) f, 2^k D f (k < 9), 85 2^k f / 3 (k < 5), 5 S5[m] f / 3 (m < 5) (designs/dit_ew/README.md). The host
    writes it into every block's run before a request's first step (schedule inputs "rope")."""
    r = request_values(L, frames, height, width, p)
    return ew_params().h3v_rope_request(L, r["F"], r["Hl"], r["Wl"], r["A"], n_txt=L_TXT, seg=p.seg)


def request_bytes() -> int:
    """The request element's used bytes (make_test.H3V_REQ_WORDS fp32 / int32 words)."""
    return 4 * ew_params().H3V_REQ_WORDS


def param_slots() -> list[tuple[str, int]]:
    """The static parameter runs: every block's qk block (its slack elements included)."""
    return [(f"qk_l{j}", QK_PAR + 2) for j in range(N_LAYERS)]


def param_table() -> tuple[dict[str, tuple[int, int]], int]:
    return kp.param_table(param_slots(), EL)


def rope_offsets() -> list[int]:
    """PARAMS' byte offsets of every block's request element (where the host writes rope_request)."""
    table, _ = param_table()
    return [table[f"qk_l{j}"][0] + (1 + REQ_ELEM) * EL * 2 for j in range(N_LAYERS)]


def rope_input() -> dict:
    """The schedule's "rope" input: where the host writes the request element and what it depends on."""
    offs = rope_offsets()
    assert all(b - a == offs[1] - offs[0] for a, b in zip(offs, offs[1:])), offs
    return {"buffer": "PARAMS", "offset": offs[0], "stride": offs[1] - offs[0], "count": len(offs), "offsets": offs,
            "bytes": EL * 2, "used_bytes": request_bytes(),
            "from": "L (the prompt's tokens), frames (F, A, P = seg - 2 A), height, width (grid_h = height / 32, "
                    "grid_w = width / 32, Hl = height / 16, Wl = width / 16)",
            "values": "h3v_pipeline.rope_request(L, frames, height, width, preset) (make_test.h3v_rope_request), the "
                      "same element at every offset, the rest of it zero; rewritten whenever L, frames or the size "
                      "change",
            "rows": "text rows 0..1023 (j < L the prompt), the audio segment 1024..1024 + seg - 1 (its first P rows "
                    "padding, then 2 A audio rows channel-major), the video rows from 1024 + seg (token k = (f, r, c) "
                    "row-major, k < N; padding after)"}


def fill_params(get_dit, request: np.ndarray | None = None, blocks=range(N_LAYERS)) -> np.ndarray:
    """PARAMS contents (bf16): every block's qk run: the q / k norm weights permuted per head and the text rows' tables;
    the request elements zero (or `request` in every block). Blocks not in `blocks` are left zero."""
    ewp = ew_params()
    perm = hp.head_perm()
    assert np.array_equal(ewp.h3_perm(), perm), "the packed q / k order is the kernel's"
    table, total = param_table()
    out = np.zeros(total // 2, bfloat16)
    put, _ = kp.param_writer(table, out, EL)
    for j in blocks:
        p = f"transformer_blocks.{j}.attn."
        put(f"qk_l{j}", qk_static(ewp, get_dit(p + "norm_q.weight")[perm], get_dit(p + "norm_k.weight")[perm],
                                  request))
    return out


# ---------------------------------------------------------------------------- positions (the reference's)

def video_times(F: int, L: int) -> np.ndarray:
    """The rotary time of each latent frame (float64, _temporal_position_grid): L + the cumulative 5/3 (1, 4, 4, 4, 4)
    spans before it."""
    spans = np.array([FRAME_RESCALE * FRAMES_PER_LATENT[i % len(FRAMES_PER_LATENT)] for i in range(F)], np.float64)
    return float(L) + np.concatenate([np.zeros(1), np.cumsum(spans[:-1])])


def row_positions(rows, L: int, frames: int, p: Preset, height: int, width: int) -> np.ndarray:
    """[rows, 3] float64: the (t, h, w) of joint-sequence rows as the model turns them (float32 positions): text row j
    at (j, 0, 0); the segment's padding at (L, 0, 0); audio row i = 2 A-row index ch A + k at (L + k, 0, w_0 | w_last);
    video row k at (L + T(f), h_r, w_c) for (f, r, c) = k's, the rows past N continuing the frames."""
    g = np.asarray(rows, np.int64)
    F, gh, gw = video_grid(frames, height, width)
    A = audio_latents(frames)
    hg, wg = hp.image_axes(height // VAE_S, width // VAE_S)
    pos = np.zeros((g.size, 3), np.float64)
    txt = g < L_TXT
    pos[txt, 0] = g[txt]
    a0, v0 = L_TXT + p.audio_pad(frames), L_TXT + p.seg
    pad = (g >= L_TXT) & (g < a0)
    pos[pad, 0] = L
    aud = (g >= a0) & (g < v0)
    i = g[aud] - a0
    pos[aud, 0] = L + i % A
    pos[aud, 2] = np.where(i // A == 0, wg[0], wg[-1])
    vid = g >= v0
    k = g[vid] - v0
    f, r, c = k // (gh * gw), (k // gw) % gh, k % gw
    times = video_times(int(f.max()) + 1 if f.size else 1, L)
    pos[vid, 0] = times[f]
    pos[vid, 1] = hg[r]
    pos[vid, 2] = wg[c]
    return pos.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------------------- schedule

def plan(steps: int = STEPS, tokens: int = DEFAULT_BUCKETS[0]) -> fx.ZPlan:
    """A preset (PRESETS[tokens]: `tokens` is its joint rows M): the 4 steps over [text 1024 | audio seg | video N_b];
    no text phase (TXT0 is the CPU's) and no decoder. An op that takes runtime parameters has "heads": {slot:
    HEAD_VALUES name}."""
    p = preset(tokens)
    M, seg, Nb, LP = p.rows, p.seg, p.video_rows, p.lead
    pl = fx.ZPlan(0, steps, tokens=M)
    B = pl.buffers
    for n, nb in {
        "TXT0": L_TXT * X_LD, "X": M * X_LD, "N1": M * K_LD, "QKV": M * QKV_LD, "O": M * INNER, "Y": M * X_LD,
        "FF": M * 2 * MLP, "V": p.lat_rows * V_LD, "LAT": p.lat_rows * LAT_LD + 512, "DUMMY": EL,
    }.items():
        B[n] = nb * 2
    B["DT"], B["MOD"] = steps * DT_STEP, steps * MOD_STEP
    pl.params, B["PARAMS"] = param_table()
    pl.meta["preset"] = p

    ops = pl.ops
    rec = fx.Recorder(pl)
    whole, par, op, gemm, ew = rec.whole, rec.par, rec.op, rec.gemm, rec.ew

    def rows(n, ld, r0, count):
        ref = rec.rows(n, ld, r0, count)
        assert ref[2] % hp.PAGE == 0, (n, r0, ld)            # a view starts on a page
        return ref

    def mod(s, j, tag, run):
        return ("buf", "MOD", mod_offset(s, j, tag, run), N_RUN if run[0] == "n" else G_RUN)

    def fin(s, audio):
        return ("buf", "MOD", fin_offset(s, audio), N_RUN)

    def dt(s, audio):
        return ("buf", "DT", dt_offset(s, audio), 3 * EL * 2)

    QKV, O, N1, T0 = (whole(n) for n in ("QKV", "O", "N1", "TXT0"))
    a0, v0 = L_TXT, L_TXT + seg                                # X / N1 / Y rows of the segment and of the video
    x = {"t": rows("X", X_LD, 0, L_TXT), "a": rows("X", X_LD, a0, seg), "v": rows("X", X_LD, v0, Nb)}
    n1 = {"t": rows("N1", K_LD, 0, L_TXT), "a": rows("N1", K_LD, a0, seg), "v": rows("N1", K_LD, v0, Nb)}
    y = {"t": rows("Y", X_LD, 0, L_TXT), "a": rows("Y", X_LD, a0, seg), "v": rows("Y", X_LD, v0, Nb)}
    stream = {"t": L_TXT, "a": seg, "v": Nb}
    tag = {"t": TAG_TEXT, "a": TAG_AUDIO, "v": TAG_VIDEO}
    name = {"t": "text", "a": "audio", "v": "video"}
    def lat_in(r0, count):
        # x_emb's A: `count` LAT rows read 512 values each (lda 128): the view runs 512 values past its last row
        ref = rows("LAT", LAT_LD, r0, count)
        return ref[:3] + (ref[3] + 512 * 2,)

    lat_a, lat_v = lat_in(LP, seg), lat_in(LP + seg, Nb)
    media = rows("N1", K_LD, a0, seg + Nb)
    fa = fa_name(p)

    def norms(s, j, run, what, text_from=None, kinds="tav"):
        # each row range into N1 with its tag's modulation (the text rows from X, or from TXT0 in block 0)
        for k in kinds:
            src = text_from if (k == "t" and text_from is not None) else x[k]
            ew(f"m{stream[k]}_norm", src, src, mod(s, j, tag[k], run), n1[k], n1[k], f"{what}, {name[k]} rows")

    def gadds(s, j, run, what, kinds="tav"):
        for k in kinds:
            a = T0 if (k == "t" and j == 0 and run == "g1") else x[k]
            ew(f"m{stream[k]}_gadd", a, y[k], mod(s, j, tag[k], run), x[k], None,
               f"{what}, {name[k]} rows" + (" (TXT0 + gate y)" if a is T0 else ""))

    for s in range(steps):
        rec.phase = f"step{s}"
        first = len(ops)
        gemm(f"m{seg}_x_emb", lat_a, "x_emb_a", x["a"], "audio_proj_in")
        gemm(f"m{Nb}_x_emb", lat_v, "x_emb_v", x["v"], "proj_in")
        norms(s, 0, "n1", "l0 norm1", text_from=T0)
        for j in range(N_LAYERS):
            last = j == N_LAYERS - 1
            kinds = "av" if last else "tav"      # the last block's text rows are not read after its attention
            gemm(f"m{M}_qkv", N1, f"l{j}.qkv", QKV, f"l{j} q|k|v")
            for e in range(QK_ELEMS):
                h0 = e * EL_HEADS
                ew(f"m{M}_qk{e}", QKV, QKV, par(f"qk_l{j}"), QKV, QKV,
                   f"l{j} q / k norm + rope, heads {h0}-{min(h0 + EL_HEADS, HEADS) - 1}")
            op("fa", fa, [QKV] * 3 + [O], f"l{j} attention", ATTN_HEADS)
            gemm(f"m{M}_o", O, f"l{j}.o", whole("Y"))
            gadds(s, j, "g1", f"l{j} residual (gate_msa)", kinds)
            norms(s, j, "n2", f"l{j} norm2", kinds=kinds)
            gemm(f"m{M}_ffin", N1, f"l{j}.ffin", whole("FF"))
            gemm(f"m{M}_ffout", whole("FF"), f"l{j}.ffout", whole("Y"))
            gadds(s, j, "g2", f"l{j} residual (gate_mlp)", kinds)
            if not last:
                norms(s, j + 1, "n1", f"l{j + 1} norm1")
        ew(f"m{seg}_norm", x["a"], x["a"], fin(s, True), n1["a"], n1["a"], "norm_out (t_a), audio rows")
        ew(f"m{Nb}_norm", x["v"], x["v"], fin(s, False), n1["v"], n1["v"], "norm_out (t_v), video rows")
        gemm(f"m{seg + Nb}_head", media, "head", rows("V", V_LD, LP, seg + Nb),
             "proj_out (V columns 0..95) | audio_proj_out (128..159)")
        ew(f"m{Nb}_euler", rows("LAT", LAT_LD, LP + seg, p.video_tiles), rows("V", V_LD, LP + seg, p.video_tiles),
           dt(s, False), rows("LAT", LAT_LD, LP + seg, p.video_tiles), None, f"euler {s}, video rows (dt_v)")
        ew(f"m{seg}_euler_a", rows("LAT", LAT_LD, 0, p.audio_tiles), rows("V", V_LD, 0, p.audio_tiles),
           dt(s, True), rows("LAT", LAT_LD, 0, p.audio_tiles), None, f"euler {s}, audio segment (dt_a)")
    pl.meta["step_ops"] = len(ops) - first
    return pl


def fa_name(p: Preset) -> str:
    """The attention stream: the preset's rows (the key gap's bounds are heads)."""
    return f"m{p.rows}_attn"


def schedule(pl: fx.ZPlan, sig_v: np.ndarray | None = None, sig_a: np.ndarray | None = None) -> dict:
    """A preset's schedule as the engine replays it (zimage_pipeline.schedule's format; an op with runtime parameters
    has a fifth element, its heads)."""
    p = pl.meta["preset"]
    buffers = dict(pl.buffers)
    M, seg, Nb, LP = p.rows, p.seg, p.video_rows, p.lead
    if sig_v is None or sig_a is None:
        sig_v, sig_a = grids()

    ops = fx.schedule_ops(pl)
    lat = {"video": {"row": LP + seg, "rows": "N (<= video_rows)", "values": VID_CH, "ones_column": VID_ONE,
                     "order": "token (f, r, c) row-major, its 96 values first in a LAT row: 4 ch + 2 dy + dx = channel "
                              "ch of latent pixel (2 r + dy, 2 c + dx) of latent frame f (the pipeline's patchify)"},
           # the audio rows are the request's: 2 A rows ending at the segment's end (the engine adds "row" = end - 2 A
           # and "rows" = 2 A for the video it selects)
           "audio": {"end": LP + seg, "values": AUD_CH, "ones_column": AUD_ONE,
                     "order": "channel-major: rows 0..A-1 the left channel's latents 0..A-1, then the right's; value c "
                              "= latent channel c"}}
    return {
        "model": "h3v", "kind": "video", "tokens": M, "steps": pl.steps, "text_tokens": L_TXT,
        "preset": p.describe(),
        # a LAT row and how much of a video row is the latent: the rest is the ones column and zeros
        "latent_channels": LAT_LD, "latent_values": VID_CH,
        "buffers": buffers,
        # MOD and DT of the fixed grids (nothing else changes them), PARAMS with the q / k norm weights and the RoPE's
        # static tables (its request elements zero: see inputs "rope"); every other buffer starts zeroed
        "init": fx.step_init(pl),
        # [buffer, first element, element stride, count]: bf16 1.0, written when the buffers are made (LAT's again
        # whenever the host rewrites the latents): the audio segment's ones column, the video rows' (and the tail's),
        # N1's (the heads' bias)
        "ones": [["LAT", LP * LAT_LD + AUD_ONE, LAT_LD, seg], ["LAT", (LP + seg) * LAT_LD + VID_ONE, LAT_LD,
                                                                 p.video_tiles], ["N1", ONE_COL, K_LD, M]],
        "inputs": {
            # TXT0 rows 0..L-1: the CPU text path's output (the video checkpoint's context_embedder, the 2 refiner
            # blocks and their final RMSNorm), 5376 values of a 6144 row; rows L..1023 zero (rewritten whole for every
            # prompt)
            "context": "TXT0", "context_rows": L_TXT, "context_dim": H, "context_ld": X_LD,
            # LAT at a request's start: N(0, 1) noise (float32 -> bf16) in exactly the video rows' 96 values and the
            # audio rows' 32 values below; every other word as the buffer was made (zeros, 1.0 in the ones columns)
            "latents": "LAT", "latent_row_elems": LAT_LD, "latent_values": VID_CH,
            "latent_rows": lat,
            "noise": f"video: LAT rows {LP + seg} .. {LP + seg} + N - 1, values 0..95; audio: LAT rows {LP + seg} - 2 A "
                     f".. {LP + seg - 1}, values 0..31 (the pipeline draws the video's [24, F, Hl, Wl] first, then the "
                     f"audio rows [2 A, 32])",
            "video": {"grid_w": "width / 32", "grid_h": "height / 32", "latent_frames": "F = 5 n + 2 of 17 n + 5 "
                      "frames", "tokens": "N = F grid_h grid_w <= video_rows", "order": "(f, r, c) row-major"},
            # before a request's first step: rope_request(L, frames, height, width, preset) at every offset of PARAMS
            "rope": rope_input(),
            "dt": "DT", "dt_slot_bytes": DT_SLOT, "dt_step_bytes": DT_STEP, "dt_slots": ["video", "audio"],
            "mod": "MOD", "mod_step_bytes": MOD_STEP,
        },
        # after the last step the decoders read LAT (bf16): the video rows' and the audio rows' values
        "outputs": {"latents": "LAT", "row_elems": LAT_LD, **lat},
        "head_values": HEAD_VALUES,
        "heads": {"gl": "text: L", "vl": f"media: {L_TXT + seg} + N", "gh": f"audio: {L_TXT + seg} - 2 A"},
        "scheduler": {"sigmas": np.asarray(sig_v).tolist(), "sigmas_audio": np.asarray(sig_a).tolist()},
        "step_ops": pl.meta["step_ops"],
        "ops": ops,
    }


# ---------------------------------------------------------------------------- streams

GAP0 = hp.GAP0


def _view(T, ld, off=0, E=1):
    return {"off": off, "ld": ld, "T": T, "E": E}


def ew_norm(T: int) -> dict:
    """rms2: a 5376 row's two elements on one core, X or TXT0 rows (6144 apart) into N1 (5632 apart, its ones column
    kept); the run [slack | S (2) | H (2) | slack] (h3_norm_params), eps 1e-5 (h3_pipeline's)."""
    return {"op": "res_ln_mod", "norm": "rms2", "a": _view(T, X_LD), "b": _view(T, X_LD, EL),
            "y": _view(T, K_LD), "z": _view(T, K_LD, EL), "p_off": EL, "n_par": 4,
            "idx": {"scale": 0, "shift": 2},
            "sizes": {"X": T * X_LD, "B": T * X_LD, "P": 6 * EL, "Y": T * K_LD, "Z": T * K_LD}}


def ew_gadd(T: int) -> dict:
    """y = a + gate b in place on X's rows (a: X or TXT0, b: Y), E = 2 views; the run is the gate itself
    (h3_pipeline's)."""
    return {"op": "gadd", "a": _view(T, X_LD, 0, 2), "b": _view(T, X_LD, 0, 2), "y": _view(T, X_LD, 0, 2),
            "p_off": 0, "n_par": 1, "p_split": 1, "idx": {"gate": 0},
            "sizes": {"X": T * X_LD, "B": T * X_LD, "P": 2 * EL, "Y": T * X_LD, "Z": EL}}


def ew_qk(M: int, e: int) -> dict:
    """qk "h3v": q slots 21e.. in A, the same k slots in B, in place on the fused row over all M rows; the row ranges,
    the grid and the frames are in the run's request element (no heads, no "n_txt"); the third element's last 7 slots
    are padding, copied through."""
    nh = min(EL_HEADS, HEADS - e * EL_HEADS)
    return {"op": "qk", "rope": "h3v", "a": _view(M, QKV_LD, e * EL), "b": _view(M, QKV_LD, K_COL + e * EL),
            "y": _view(M, QKV_LD, e * EL), "z": _view(M, QKV_LD, K_COL + e * EL), "p_off": EL, "n_par": QK_PAR,
            "tok0": 0, "heads": nh, "b_q_heads": 0, "b_k_heads": nh,
            "sizes": {k: M * QKV_LD for k in ("X", "B", "Y", "Z")} | {"P": (QK_PAR + 2) * EL}}


def ew_euler(rows_: int, v_col: int) -> dict:
    """LAT += dt V over tile views of 21 tokens x 128 (LAT rows 128 apart, V rows 1024 apart from column v_col)."""
    return fx.euler_stream(rows_, EL, LAT_LD, V_LD, v_col)


def _presets(buckets) -> list[Preset]:
    return [preset(int(b)) for b in buckets]


def gemm_streams(buckets) -> dict[str, dict]:
    out = {}
    for p in _presets(buckets):
        M = p.rows
        out[f"m{M}_qkv"] = dict(M=M, K=K_LD, N=QKV_LD, role=f"block q|k|v (q, k in 63 head slots; N 23296 -> 23552), "
                                                            f"{M} rows")
        out[f"m{M}_o"] = dict(M=M, K=INNER, N=X_LD, role=f"block to_out (N 5376 -> 6144), {M} rows")
        out[f"m{M}_ffin"] = dict(M=M, K=K_LD, N=2 * MLP, layout={"epi": {"first_cb": 0}},
                                 role=f"block ff value|gate (SwiGLU), {M} rows")
        out[f"m{M}_ffout"] = dict(M=M, K=MLP, N=X_LD, layout={"a_gather": True},
                                  role=f"block ff down (N 5376 -> 6144), {M} rows")
        for r in (p.seg, p.video_rows):
            out[f"m{r}_x_emb"] = dict(M=r, K=512, N=X_LD, layout={"lda": LAT_LD, "a_size": r * LAT_LD + 512},
                                      role="proj_in / audio_proj_in over LAT rows (K 96 or 32 -> 512, bias row 96 or "
                                           "32)")
        r = p.seg + p.video_rows
        out[f"m{r}_head"] = dict(M=r, K=K_LD, N=V_LD, role="proj_out | audio_proj_out over the media rows (N 96 + 32 "
                                                           "-> 1024, bias row 5376)")
    return out


def fa_streams(buckets) -> dict[str, dict]:
    """Every stream of the set carries its key gap: the set is a DF_GAP build at head dim 128."""
    out = {}
    for p in _presets(buckets):
        out[fa_name(p)] = dict(L=p.rows, heads=HEADS, kv_heads=HEADS, causal=0, valid_len=0,
                               layout=dict(qkv_ld=QKV_LD, k_col=K_COL, v_col=V_COL, o_ld=INNER),
                               gap_lo=GL_BASE, gap_hi=GH_BASE,
                               role=f"joint attention (keys < 1024 + {p.seg} + N, not [L, 1024 + {p.seg} - 2 A))")
    return out


def ew_streams(buckets) -> dict[str, dict]:
    """dit_ew specs at EL = 2688, EW_ROPE=h3v (EW_ENV)."""
    out = {f"m{L_TXT}_norm": ew_norm(L_TXT), f"m{L_TXT}_gadd": ew_gadd(L_TXT)}
    for p in _presets(buckets):
        for r in (p.seg, p.video_rows):
            out[f"m{r}_norm"], out[f"m{r}_gadd"] = ew_norm(r), ew_gadd(r)
        for e in range(QK_ELEMS):
            out[f"m{p.rows}_qk{e}"] = ew_qk(p.rows, e)
        out[f"m{p.video_rows}_euler"] = ew_euler(p.video_rows, HEAD_V_COL)
        out[f"m{p.seg}_euler_a"] = ew_euler(p.seg, HEAD_A_COL)
    return out


def bucket_streams(buckets) -> dict[str, dict]:
    """{set: {stream: spec}} of the presets (export_flex_kernels.bucket_streams' role); buckets are presets' rows."""
    return {"gemm": gemm_streams(buckets), "fa": fa_streams(buckets), "ew": ew_streams(buckets)}


def head_slots(sets: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(set, stream): {slot: (base value, probe value)}}: the attention's valid length and key gap (gl, gh); the qk
    streams take none (the grid is in their run's request element)."""
    out = {}
    for n, s in sets["fa"].items():
        out[("fa", n)] = {"vl": (s["valid_len"] or s["L"], VL_PROBE), "gl": (s["gap_lo"], GL_PROBE),
                          "gh": (s["gap_hi"], GH_PROBE)}
    return out


def head_values(buckets, grid_min: int = 16, grid_max: int = 256) -> dict[str, dict[int, list[int]]]:
    """{slot: {bucket: [values]}}: what a video in a preset can need, of every frames (17 n + 5) and tokens N = F k (k =
    grid_h grid_w, the tokens of a frame) pick_preset sends there: vl 1024 + seg + N, gh 1024 + seg - 2 A; gl the
    prompt's tokens (1..1024: an empty prompt is one token). grid_min / grid_max: export_flex_kernels' signature (no grid
    head here)."""
    ps = _presets(buckets)
    vl, gh = {p.rows: set() for p in ps}, {p.rows: set() for p in ps}
    most = max(p.video_rows for p in ps)
    for frames in range(FIRST_FRAMES, max(p.max_frames for p in ps) + 1, FRAME_STEP):
        F = latent_frames(frames)
        for n in range(F, most + 1, F):
            p = pick_preset(frames, n, buckets)
            if p is not None:
                vl[p.rows].add(L_TXT + p.seg + n)
                gh[p.rows].add(p.gap_hi(frames))
    return {"vl": {M: sorted(v) for M, v in vl.items()}, "gl": {p.rows: list(range(1, L_TXT + 1)) for p in ps},
            "gh": {M: sorted(v) for M, v in gh.items()}}


if __name__ == "__main__":
    for M in [int(a) for a in sys.argv[1:]] or list(DEFAULT_BUCKETS):
        p = preset(M)
        pl = plan(tokens=M)
        print(f"{pl.key}: {p.describe()}")
        print(f"   {len(pl.ops)} dispatches, activations {sum(pl.buffers.values()) / 2 ** 30:.2f} GiB, "
              f"{pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches; streams "
              f"{ {k: len(v) for k, v in bucket_streams([M]).items()} }")
    sv, sa = grids()
    print("sigmas video:", sv.tolist(), "audio:", sa.tolist())
    print("timesteps video:", model_time(sv).tolist(), "audio:", model_time(sa).tolist())
    print("dt video:", step_dt(sv).tolist(), "audio:", step_dt(sa).tolist())
    print(f"MOD {MOD_STEP} bytes a step ({STEPS * MOD_STEP / 2 ** 20:.1f} MiB in all), DT {DT_STEP} bytes a step, "
          f"PARAMS {param_table()[1]} bytes")
    for v in ((22, 288, 512), (39, 288, 512), (124, 288, 512), (124, 352, 640), (124, 448, 768), (294, 288, 512)):
        q = select_preset(*v)
        print(f"{v[0]} frames of {v[2]} x {v[1]}: grid {video_grid(*v)}, {video_tokens(*v)} tokens -> {q.key} "
              f"(P {q.audio_pad(v[0])})")

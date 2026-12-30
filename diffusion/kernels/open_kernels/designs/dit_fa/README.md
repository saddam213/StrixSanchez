# dit_fa: flash attention at head dim 128 (FLUX.2 [klein] 4B and its text encoder), or 256

`dit_fa.py` (IRON) + `fa_dit.cc` (kernels). One xclbin; every shape is an instruction
stream over it (checked: the 512-token, 1536-token, 4608-token and causal-GQA builds are
identical modulo UUID, `export_gemm_rtp.xclbin_identical_mod_uuid`). Head dim 256 is a
build option, `DF_DFULL=256` (Ideogram 4.6: 18 heads of 256), see
[Head dim 256](#head-dim-256-df_dfull256-2026-12-15); without it every build is the one
described here, bit for bit.

    O[t, h*128:(h+1)*128] = softmax(Q_h K_kv(h)^T / sqrt(128)) V_kv(h)

Q, K, V, O are bf16 and token-major (`[tokens, ld]`, head h at columns `col + h*128`), the
layout the QKV GEMM writes and the out-projection reads. Q/K/V can be three views of one
fused buffer. Options per stream: `kv_heads` (GQA), `causal`, `valid_len` (keys at or past
it are masked; the text encoder's padded prompt), and in a `DF_WIN` set a sliding `window`
(keys with |i - j| > window masked, see [Sliding window](#sliding-window-df_win1-2026-12-15)).

## Status (2026-09-26, HX 370, turbo, quiet machine)

| build | 24 heads x 4608² x 128 (klein 1024², joint) | TFLOPS | rel_fro vs fp64 | min row cos |
|---|---:|---:|---:|---:|
| first version (eager rescale) | 40.6 ms | 6.4 | 2.9e-2 | 0.9991 |
| **current** (lazy rescale, row sums on the MAC array, fp32 exp argument) | **30.5 ms** | **8.6** | 2.6e-2 | 0.9993 |
| current + `FA_EXP_FIX` | 33.2 ms | 7.9 | 1.9e-2 | 0.9997 |

Random N(0,1) Q/K/V, median of 11 warm runs. The text encoder's mode (32/8 heads x 512²,
causal, valid_len 77) passes at the same error. The current build is ~0.76 s of attention
per 1024² denoising step (25 blocks); the plan's gate was 6 TFLOPS.

**The time depends on the data** (2026-09-30). The lazy rescale fires whenever a row's
chunk max passes its reference max by more than TAU, so a wider score spread means more
rescales, at roughly 1 ms per 1% of (tile, chunk) pairs. `TAU` (`DF_TAU`, `FA_TAU`) went
from 8 to 32, which removes that cost on wide spreads. Medians of 20 runs,
`make_test.py --qk-scale`:

| qk-scale | TAU 8 | TAU 32 |
|---:|---:|---:|
| 1 | 30.8 ms | 31.3 ms |
| 2 | 37.7 ms | 31.2 ms |
| 3 | 38.2 ms | 31.8 ms |

rel_fro against fp64 is the same for both: 2.6e-2 at scale 1, 4.2e-2 at scale 3.
`compare.py`'s 3e-2 gate fits scale-1 data only.

**klein's real scores rarely rescale:** 0.07-0.96% of pairs at TAU 8 and ≤ 0.08% at
TAU 32, over 6 attention ops of a 1024² image
(`utilities/dit-chain/attn_rescales.py`). So for klein, TAU 32 saves under ~0.5 ms per
call. On the same op, real inputs ran 0.9-1.5 ms slower than N(0, σ) inputs of the same
std. That doesn't explain why the engine's `attn_sgl` measures ~36.7 ms against 32-33 ms
in the probes (`specs/open-diffusion/archive/phase7-speed.md`).

A hardware-context change between dit_gemm and dit_fa costs 2.2-2.5 ms each way
(`xclbin` x2 in one run_kernel cfg, alternating dispatches vs solo).

## Head dim 256 (`DF_DFULL=256`, 2026-12-15)

A build option for the whole set (every stream of a family's fa set shares one core
program, like `DF_GAP`): `DF_DFULL=256`. Unset or 128, nothing changes (8 representative
builds -- klein's double and interleaved single attention, the causal GQA text encoder,
Qwen-Image 2.1's gap / causal / GQA streams, Anima's strided cross attention, an
`DF_EXP_FIX` build -- rebuilt before and after: `insts.bin` and all 32 core ELFs identical
byte for byte, the xclbin identical modulo its UUIDs, also with `DF_DFULL=128` set). The
exporter passes it as the family's `fa_dfull` (`export_flex_kernels.py`).

**Shape rules: the same as at 128** (`check_shape`): tokens % 512, keys % 64, heads % 2,
heads % kv_heads. 18 heads are 9 a group. Everything else is as at 128: fused or separate
Q/K/V (`DF_QKV_LD`, `DF_K_COL`, `DF_V_COL`, `DF_Q_LD`/`DF_K_LD`/`DF_V_LD`), cross attention
(`DF_LK`), GQA, causal, `valid_len` and the `DF_GAP` key range as runtime parameters (the
same RTP slots, so `fa:vl` / `fa:gl` heads work unchanged), `DF_O_LD`/`DF_O_COL`, and
`DF_O_INTERLEAVE` (each head's 64-column pieces 128 apart: head h's dims d at
`o_col + 2hD + 128(d // 64) + d % 64`, the same rule as at 128). Not at 256: `DF_EXP_FIX`
(its softmax does not fit the program memory; the exporter never sets it).

**Why it is not just `FA_DFULL=256`.** At 256 the output accumulator is 16 KB, so with
TQ 32 the [64, 64] fifo pieces do not fit L1; the pieces are halved instead (DC 32, A and
B 2 x 4 KB each), which keeps TQ 32 and the 512-row pass (halving TQ would have doubled
the K/V traffic). That straight port ran **46.3 ms** at 4608 x 18 heads and was
compute-bound, not DMA-bound: a per-kernel cycle profile (`DF_EXPT=prof`, below) put Q·Kᵀ
at 52% of the loop, 7.1 cycles a mac. aie2p's bf16 mmul is emulated: `aie::mmul` converts
both 8x8 operands to bfp16 for every mac and transposes B for the native
`mac_8x8_8x8T` (B given [n][k]); `matmul_2x2` converted each Q block 8 times a call, qk's
`transpose_b` turned K's [key][d] blocks into [d][key] only for the mmul to turn them
back, and at DC 32 the partial scores went through bf16 memory 8 times a chunk. The 256
core program (`PIPE`: `make_core_fn_pipe`, fa_dit.cc `FA_PIPE`) therefore:

| step | 4608 x 18 x 256 |
|---|---:|
| straight port (DC 32, emulated mmul) | 46.3 ms |
| Q per pass and P per chunk converted to bfp16 once, kept in L1; native macs; Q·Kᵀ of chunk c and P·V of chunk c − 1 alternate piece by piece | 41.9 ms |
| fifo A's memtile emits K as key-block pieces [8 keys, 256]: a qk call computes 4 whole score tiles in registers (no partial scores in memory, no zero_g, one bf16 rounding) | 30.6 ms |
| the chunk that straddles `valid_len` masked by columns, not element by element (non-causal) | **28.9 ms** |

P·V is bit-identical to the 128 kernel's arithmetic (same bfp16 operands, same order);
Q·Kᵀ rounds the scores once instead of once per head-dim chunk, which is slightly more
accurate. Q captured off fifo A now arrives as row blocks and is taken two pieces at a time
(`capture_qa_c`); off B as head-dim chunks (`capture_qb_c`). L1 per core: A and B 2 x 4 KB,
output 16 KB, Q in bfp16 9 KB, G 4 KB, P in bfp16 2.3 KB, state, .bss and the 4 KB stack
(~54 KB). **Program memory is the tight one**: 16 KB a core, 14.4-15.0 KB used (the Q
capture and the chunk's piece loops are `range_` loops for that reason).

Where the time goes now (4608, profile): Q·Kᵀ 34%, P·V 38%, softmax step (with the P
conversion) 19%, mask 2%, waits/calls 7%; with no compute at all the same run takes
~22-24 ms (the K/V DMA). P·V's remaining cost is the P pops (two load-unit-B slots a
block) and V's transposes; a 2x2 mac blocking ran out of accumulator registers (aie2p has
five 2048-bit ones) and spilled.

Times (Strix Halo, 1.79 GHz, warm medians; 18 heads, Ideogram's layout: q | k | v in place
out of a row of 14336, `valid_len` and the key gap set):

| tokens | 1024 | 1536 | 2048 | 2560 | 3072 | 3584 | 4096 | 4608 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ms | 2.0 | 3.9 | 6.5 | 9.7 | 13.5 | 18.0 | 23.1 | 28.9 |
| TFLOPS | 9.6 | 11.1 | 11.9 | 12.5 | 12.9 | 13.2 | 13.4 | 13.5 |

(The 128 kernel: 24 x 4608² x 128 in 29.4 ms, 8.9 TFLOPS.) The VAE's attention as 2 heads
of 256 over 4096 tokens: 2.7 ms.

Accuracy (`compare.py`, rel_fro against fp64 SDPA on N(0, 1) inputs, gate 3e-2):

| test | worst rel_fro | worst row cos |
|---|---:|---:|
| joint [512 text + 1024 image], 18 heads, gap [300, 512), valid 1400, fused Q/K/V | 2.48e-2 | 0.99929 |
| the same at 4608, Ideogram's layout (gap [77, 512), valid 4430) | 2.58e-2 | 0.99935 |
| cross: 1024 queries over 1536 keys, gap | 2.51e-2 | 0.99921 |
| cross: 512 keys of a [k \| v] row (K_LD / V_LD / V_COL), valid 300 | 2.59e-2 | 0.99922 |
| causal GQA 32 / 8, heads of 128 zero-padded to 256, Q x sqrt(2), valid 300 | 2.58e-2 | 0.99903 |
| causal GQA 16 / 4, valid 900 | 2.55e-2 | 0.99907 |
| O interleaved into a wider row | 2.44e-2 | 0.99912 |
| VAE: 4096 tokens, 2 heads | 2.55e-2 | 0.99936 |

Profiling a 256 build: `DF_EXPT=prof` compiles `FA_PROF`, which times each kernel with the
core's Timer_Low (`read_tm(0x340F8)`; the runtime sequence first enables every core's
processor bus, or the read hangs the core) and writes the cycles per pass over the first 16
values of each pass's output tile (layout in fa_dit.cc). The output is then not attention.
`DF_EXPT=noqk,nopv,nosm` skip kernels for ablations, as before.

## Sliding window (`DF_WIN=1`, 2026-12-15)

ACE-Step 1.5's DiT (diffusers `ace_step_transformer.py`, `_create_4d_mask`) keeps only the
keys with |i - j| <= 128 on every other block (`sliding_window` 128, both sides inclusive,
non-causal) and attends fully on the others, with cross attention beside them. Every stream
of a set shares one core program, so the window is a **runtime parameter**: a `DF_WIN=1`
build (the whole set's, like `DF_GAP`) compiles `FA_WIN` and gives each core's RTP buffer a
ninth slot, `RTP_WINDOW` (8), which **every stream of the set writes**: its `DF_WINDOW`, 0
for none (the RTPs outlive a dispatch). Without `DF_WIN` nothing changes, bit for bit
(below).

- **Mask** (fa_dit.cc `mask_band`): key j is kept for row i when `dlo <= j - i <= dhi` and
  `j < valid_len`, with `dlo, dhi = -window, window` (unbounded without a window) and
  `dhi = min(dhi, 0)` for causal; the gap of a `DF_GAP` set as before. i and j are the
  stream's own token numbers. A FA_WIN build masks every chunk this way, by vectors of
  4 rows x 8 keys (int16 compares on `j - i`, a select): tiles kept whole return at once,
  tiles masked whole are filled, and the chunk that straddles `valid_len` goes by columns.
- **Key chunks** (dit_fa.py `_win_chunks`, fa_dit.cc `win_chunk0`): pass p's rows reach keys
  [512p - w, 512p + 511 + w], the same `floor((511 + w) / 64) + ceil(w / 64) + 1` chunks for
  every pass (12 at w = 128); a window stream fills K and V with those only (the first and
  last passes' held inside the stream) and writes that count as `RTP_CHUNKS`. The kernel
  recomputes a pass's first chunk from (pass, window, passes, chunks). At 4096 tokens a
  pass gets 12 chunks of 64 instead of 64.
- **Rows with no key** (past `valid_len + window`: the bucket's padding rows) are written 0,
  never NaN: `finalize` floors l at 2^-64 (l >= 1 for any row with a key, so those are
  unchanged), and m starts at -1e30, not bf16 lowest, so a row masked whole keeps P = 0
  through a rescale its tile's other rows set off (from lowest, `G c - m c` is lowest times
  the rounding error of c's bf16 split, whose sign depends on the head dim).
- Skipping, inside a pass, the chunks outside one core's own band (5 of the 12) would save
  nothing: K and V are broadcast to the group's 16 cores and a core's fifo holds one chunk,
  so the cores move in step, and every chunk of a pass's band is some core's.

Shape rules: as without (`check_shape`), plus `window >= 0` and a window is self attention
(keys = tokens, `lk == L`); `valid_len`, causal, GQA, the gap and every layout combine with
it. Exporter: a set's streams all carry `"window"` (0 for none) -> `DF_WIN=1`,
`DF_WINDOW=<window>` (`export_flex_kernels.py` `fa_job`).

Times (Strix Halo, warm medians; ACE-Step's layout: 16 / 8 heads of 128, q | k | v in place
out of a row of 4096, O [L, 2048]; the machine ran other NPU jobs, the full times wander by
up to 25% between runs):

| stream (one `DF_WIN` set) | 1024 tokens | 4096 tokens |
|---|---:|---:|
| window 128 (valid_len 1000 / 3000) | 1.17 ms | **4.15 ms** |
| full, window 0 (valid_len 1000 / 3000) | 1.31 ms | 16.0 ms |
| full, a build without `DF_WIN` | | 17.0 ms |
| cross: 4096 queries over 2560 keys of a [k \| v] row, valid 1700 | | 10.5 ms |

At 4096 tokens the window is 3.9x faster than full attention. With no compute at all
(`DF_EXPT=noqk,nopv,nosm`) the window stream still takes 3.0 ms (full: 9.3 ms): a pass's 12
chunks and its Q (a third as much again as its K on fifo A) are near the memtile broadcast's
bandwidth, so the window streams are bound by data movement where the full ones are bound by
compute. Lower would take fewer bytes a pass, e.g. both query heads of a GQA pair over one
K / V stream (L1 has no room for a second Q and O). The full stream is no slower in a
`DF_WIN` set than without (its chunk straddling `valid_len` is masked by vectors there).

Accuracy (`compare.py --rows-sample 0`: every row, rel_fro against fp64 SDPA on N(0, 1)
inputs, gate 3e-2):

| test (the 128 `DF_WIN` set unless noted) | worst rel_fro | worst row cos |
|---|---:|---:|
| window 128, 1024 tokens, valid 1000 | 2.52e-2 | 0.99901 |
| window 128, 4096 tokens, valid 3000 (rows 3128.. keep no key: written 0) | 2.49e-2 | 0.99886 |
| window 128, 4096 tokens, valid 4096 | 2.46e-2 | 0.99886 |
| full, 1024 / 4096 tokens, valid 1000 / 3000 | 2.47e-2 / 2.60e-2 | 0.99921 / 0.99914 |
| cross, 2560 keys of a [k \| v] row (`K_LD` / `V_LD` / `V_COL`), valid 1700 | 2.58e-2 | 0.99905 |
| window 128 at 512 tokens (a pass gets all 8 chunks), valid 400 | 2.59e-2 | 0.99908 |
| window 100, 1536 tokens, valid 1400 (tiles of live and dead rows) | 2.52e-2 | 0.99875 |
| window 200, 2048 tokens, valid 1999 | 2.48e-2 | 0.99863 |
| window 128 and causal, valid 900 | 2.54e-2 | 0.99904 |
| window 128 and a gap [300, 400) (a `DF_GAP` + `DF_WIN` set) | 2.52e-2 | 0.99908 |
| window 128 at head dim 256 (`DF_DFULL=256`, 4 heads, 1024 tokens) | 2.50e-2 | 0.99917 |

The 10 streams of the 128 set build one xclbin (identical modulo UUIDs). Without `DF_WIN`
the regression builds above (klein's double and single attention, the causal GQA text
encoder, Qwen-Image 2.1's gap / causal / GQA streams, Anima's strided cross attention, a
`DF_EXP_FIX` build) and Ideogram's 256 streams (m1024, m4608, the joint gap test) are
identical byte for byte (`insts.bin` and the core ELFs), the 256 output too. Program memory:
a `DF_WIN` core is 11.0 KB of .text at 128 (10.7 without), 13.5 KB at 256.

## Topology, and why it is not whisper_fa's

- 32 cores = 2 groups of 16 (columns 0-3, 4-7). A group works on one head; each core
  owns 32 query rows (a pass = 512 rows) and walks **all** keys itself. No cascade, no
  merge.
- K reaches a group through one memtile (fifo A), V through another (fifo B), each
  broadcast to all 16 cores. The pass's Q tiles ride the same broadcasts ahead of the
  keys; each core keeps its own rows (whisper_fa's selective capture).
- L3 → memtile moves whole `[64, 128]` row blocks; the memtile emits each as its two
  `[64, 64]` head-dim chunks, already in mmul block order. The core splits d = 128 into
  two 64-wide chunks for the mmul calls.
- Output: the core accumulates straight into its acquired output element (no extra
  L1); a column's 4 cores join at their memtile, which streams the 128-row block out
  row-major.
- L1 per core ≈ 59 KB of 64: A/B fifos 2 × 2 × 8 KB, output 8 KB, Q 8 KB, scores 4 KB,
  running sum 1 KB, .bss 1.7 KB, stack 4 KB.

whisper_fa (the cascade port of MLIR-AIR's `kernel_fusion_based`) measured **~1.9 TFLOPS**
at its own shape (20 × 1536² × 64, 6.3 ms): 60 serialized 6-chunk iterations with a full
drain between each, and K/V re-streamed once per 256 query rows. Here a pass is 72 chunks
at 4608 tokens, two passes are in flight, and K/V cross DDR once per 512 query rows.
Upstream MLIR-AIR's own newer designs (`attn_npu2_headspatial`, `temporal_causal`) drop
the cascade for the same reasons.

Where the time goes (ablation at 4608 × 2 heads, 3.38 ms, first version): no compute at
all 1.17 ms (the DMA floor); without the softmax update −1.35 ms; without P·V −0.56 ms;
without Q·Kᵀ no change. The softmax update was ~40% — hence the lazy rescale and the
row sums on the MAC array.

## Accuracy

`utilities/dit-ref/fa_emul.py` models this kernel's arithmetic and matches hardware to
~7e-3 (errors ~2-3e-2 vs fp64). Attribution (current kernel, random inputs):

| change | rel_fro |
|---|---:|
| as built | 2.58e-2 |
| exp2 exactly rounded | 1.85e-2 |
| `FA_EXP_FIX` | 1.88e-2 |
| eager rescale (first version) | 2.84e-2 |
| Q/K, P/V, accumulator in higher precision | ~2.4e-2 each |

**The aie2p hardware exp2 is not bf16-accurate.** `aie::exp2<bfloat16>` returns
`2^n * (1 + f)` with f the fraction of the input truncated to 7 bits — a linear
mantissa (Mitchell's approximation): exact at integers, +6.1% at half-integers, +3.8% mean
(`utilities/aie-probes/exp2_probe.py` dumps it; `fa_emul.hw_exp2` is bit-exact). The mean
cancels in the softmax normalisation; the variation does not. AMD's own aie2p softmax
kernel uses the same instruction. `FA_EXP_FIX` (build flag, `DF_EXP_FIX=1`) multiplies by
a quadratic in the returned mantissa; it costs a 3 KB stack frame and +9% kernel time
(30.5 -> 33.2 ms).

**Decision (2026-09-26): shipped without it.** Image study (`utilities/dit-ref/
klein_quant_study.py`, the first kernel's arithmetic, `C:\dev\ditref-out\klein_512_s4`):

| variant (512², 4 steps, 8 prompts) | LPIPS vs bf16 mean / max | PSNR |
|---|---|---:|
| fp32 (noise floor) | 0.0129 / 0.031 | 33.4 dB |
| dit_gemm arithmetic | 0.0150 / 0.031 | 31.7 dB |
| attention, exact exp (`attn-fa-exact`) | 0.0164 / 0.033 | 30.7 dB |
| attention, hardware exp (`attn-fa`) | 0.0220 / 0.067 | 30.2 dB |
| GEMM + attention, hardware exp (the whole NPU DiT) | 0.0288 / 0.081 | 28.3 dB |
| (w8a8 GEMM, for scale: drift, not broken) | 0.0512 / 0.132 | 25.7 dB |

Text stays correct and legible in every variant; the hardware exp moves small details
(sign framing, rug pattern), the worst prompt being the neon sign. That is drift, not
breakage, under the project's "maximum speed without breaking quality" rule. Build with
`--fa-exp-fix` / `DF_EXP_FIX=1` if drift ever matters.

**Huge scores: `FA_EXP_MATCH`.** The exp2 argument is `G*(hi + lo) - m*c`, c split in bf16
hi + lo for G and fp32 for m. hi + lo is c to 16 bits (a relative 2.1e-6 off at head dim 128,
4.9e-6 at 256), so a row's own maximum gets an argument of 2.1e-6 m c, not 0. The offset is
the same for every score of a row and cancels in O / l, until it passes exp2's range: from
scores of 4.9e8 on (2.9e8 at 256) P is inf and the row NaN. The FLUX.1 VAE's mid attention
(Z-Image's VAE) reaches 5e8 and decoded black tiles. A build with `DF_EXP_MATCH=1`
(`-DFA_EXP_MATCH=1`) forms m*c with hi + lo too, exact in fp32 since m is bf16, so the
maximum's argument is 0 at any score; no instruction is added. `export_flex_kernels.py`
builds the VAE configuration's fa streams with it for a family with `vae_fa_exp_match`
(Z-Image); the VAE configuration is a core program of its own, so the buckets' streams, the
layout hash and every other family's kernels are unchanged.

## Build and test

```
. C:\dev\mlir-aie\iron_env.ps1
$env:DF_L=4608; $env:DF_HEADS=24          # DF_KV_HEADS, DF_CAUSAL, DF_VALID_LEN, DF_EXP_FIX, DF_EXP_MATCH, DF_DFULL, DF_WIN + DF_WINDOW
python open_kernels\build_design.py open_kernels\designs\dit_fa\dit_fa.py <out>
xrt-smi configure --pmode turbo
python open_kernels\designs\dit_fa\make_test.py --xclbin <out>\final.xclbin --insts <out>\insts.bin --out <t> --L 4608 --heads 24
open_kernels\harness\out\run_kernel.exe <t>\run.cfg
python open_kernels\designs\dit_fa\compare.py <t>
C:\dev\ditref-venv\Scripts\python.exe utilities\dit-ref\fa_emul.py --check <t>
```

A `DF_DFULL=256` build is tested with `make_test.py --d 256` (`--pad-from 128`: heads of 128
zero-padded to 256 with Q scaled by sqrt(2), a 128-dim model run in a 256 set); compare.py
reads the head dim from the test. (`fa_emul.py` models the 128 kernel only.) A `DF_WIN`
stream is tested with `make_test.py --window <its DF_WINDOW>`; `compare.py --rows-sample 0`
scores every row, and the rows that keep no key only have to be finite.

Shape constraints: tokens % 512, keys % 64, heads % 2, heads % kv_heads (at either head dim);
a window is self attention (keys = tokens).

## Layouts (for the chain tests / engine)

Build-time (instruction stream) options, `DF_*` env for `build_design.py`, `layout` in
`export_dit_kernels.py`'s streams:

- `DF_QKV_LD`, `DF_K_COL`, `DF_V_COL`: Q/K/V read in place out of one fused buffer (klein's
  double-block QKV [T, 9216], single-block FU [T, 33792], the text encoder's [512, 6144]).
- `DF_O_LD`, `DF_O_COL`, `DF_O_INTERLEAVE`: the output's row stride and column, and with
  interleave each head's 128 dims written as two 64-column halves 128 apart — the
  64-of-128 layout dit_gemm's gathered A reads, so a single block's out-projection reads
  [attention | SwiGLU] straight out of FU.
- K/V fills go as `[lk/rs, rs, 128]` row blocks, `rs` rows small enough that `rs * ld`
  stays under a BD stride's 2^20 words (64 rows of a 33792-wide buffer did not).

## Traps hit getting here

1. **A shim BD's outermost dimension wraps silently above 64.** A `[72, 2, 64, 64]` K
   fill read chunks 0-7 nine times: right byte count, no hang, garbage output. Splitting
   the stream into several fills per pass hung instead. Fix: 2-D/3-D fills of whole row
   blocks (`[n_chunks, 64, 128]` has its large count in a middle dimension) and the
   head-dim split done by the memtile.
2. **A join's `dims_to_stream` applies per joined part**, not to the joined buffer.
3. **`-DDC=...` breaks aie_api** (`AIE_RegFile::DC`); the kernel's knobs are `FA_*`.
4. **Stack**: `softmax_step` with `FA_EXP_FIX` has a 3 KB frame; at a 3 KB stack the
   array hung. Check `st ..., [sp, #-N]` in `llvm-objdump -d` when a kernel grows.
5. Masked scores are bf16 `lowest`, not −inf: the exp argument is `S*c - m*c` in fp32,
   and −inf would stay −inf through a path that expects finite values.
6. **A row with every key masked** (a window's rows past `valid_len + window`) ends with
   l = 0, and O / l is NaN; and while m is still `lowest`, a rescale set off by the tile's
   other rows gives its masked keys `exp2(lowest * (c_hi + c_lo - c))`, +inf or 0 by the
   sign of c's bf16 rounding error (0 at 128, +inf at 256). A NaN in a padding row is not
   harmless: P = 0 times a NaN V row is NaN for every row of the next attention. FA_WIN
   floors l and starts m at -1e30.

## Not done

- Speed pass: exp-fix cost (a LUT via `aie::parallel_lookup` instead of the quadratic),
  the text encoder's per-element ragged mask (FA_WIN's `mask_band` does it by vectors; in
  every build it would change their ELFs, not their output), K/V in bfp16 from their
  producer.
- Window streams are bound by data movement (Sliding window above): both query heads of a
  GQA pair over one K/V stream would halve it.
- The text encoder's `valid_len` is per prompt: it is an RTP value in the instruction
  stream, so the engine has to patch it (or the stream is rebuilt per length).
- The VAE's d = 512 attention (one head, 16384 tokens) needs a different Q/output split.
- Export: `export_dit_kernels.py` does not build dit_fa streams yet.

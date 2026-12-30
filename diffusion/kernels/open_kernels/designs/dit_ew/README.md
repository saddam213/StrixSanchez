# dit_ew: the elementwise and row-wise ops of a FLUX.2 [klein] denoising step

`dit_ew.py` (IRON) + `ew.cc` (kernels). One static xclbin; every op/shape is an
instruction stream over it (checked: the six op builds below are identical modulo UUID,
`export_gemm_rtp.xclbin_identical_mod_uuid`).

| op | math (diffusers `transformer_flux2.py`) | streams |
|---|---|---|
| `ln_mod` | `LN(x) * (1 + scale) + shift` (norm1/norm2/norm_out) | A → Y |
| `res_ln_mod` | `x' = x + gate * y`, then `LN(x') * (1 + scale) + shift` | A, B → Y (z), Z (x') |
| `qk` | per-head RMSNorm (`norm_q`/`norm_k` weights), then 4-axis interleaved RoPE, q and k at once | A, B → Y, Z |
| `swiglu` | `silu(g) * u` (`Flux2SwiGLU`) | A, B → Y |
| `euler` | `x + dt * v` (flow-match Euler step) | A, B → Y |
| `silu` | `silu(x)` (timestep MLP, modulation input) | A → Y |

`res_ln_mod` exists because klein's modulation is shared by every block: the residual
update after attention or the MLP is always followed by the next LayerNorm+modulate, so
the pair is one pass over the residual stream.

## Status (2026-09-26, HX 370, turbo), 4608 rows (klein 1024², joint sequence)

| op | time | DMA floor (no compute) | traffic | rel_fro vs fp64 (bf16 floor) |
|---|---:|---:|---:|---:|
| ln_mod | 1.54 ms | 1.17 ms | 57 MB | 2.8e-3 (1.7e-3) |
| res_ln_mod | 2.00 ms | 2.14 ms | 113 MB | Y 2.8e-3, Z 1.6e-3 (1.7e-3) |
| qk | 3.2 ms | 2.28 ms | 113 MB | 2.6e-3 (1.7e-3) |
| swiglu (9216 wide) | 4.2 ms | 4.42 ms | 255 MB | 5.4e-3 (1.7e-3) |
| euler (4096 × 128) | 0.17 ms | — | — | 1.7e-3 (1.7e-3) |
| silu (16 rows) | 0.13 ms | — | — | 3.5e-3 (1.6e-3) |

res_ln_mod and swiglu run at the DDR limit (~55-60 GB/s); ln_mod and qk are ~30-40%
over theirs. The norm ops' error above the floor is the extra bf16 rounding of the norm
output before the modulation/weight, which diffusers' bf16 pipeline also does; SiLU's
is the hardware tanh (below). About 0.25 s per 1024² step in total at these speeds
(5 double + 20 single blocks); the dit_gemm epilogue fusions of the plan (SwiGLU, then
qk norm+RoPE) remove the two largest.

## Topology

- 16 cores, 2 per column (rows 2-3). Per column, A and B come in through the memtile and
  split between the pair; Y and Z join there on the way out. That is 6 memtile S2MM and
  6 MM2S — the budget, hence 2 cores per column. The ops are DDR-bound; 16 is plenty.
- The core program has one loop per op with a runtime trip count (RTP): zero for the ops
  not asked for. One configuration serves every op.
- The work unit is a row element of 3072 bf16 (klein's hidden size; a q/k row is 24
  heads). A stream reads a *view* of a buffer — T tokens, each E consecutive elements of
  3072 at column `off`, row stride `ld` — so the fused QKV / ff_in buffers are read in
  place. Column c takes tokens `[c*T/8, (c+1)*T/8)`; within a column the elements
  alternate between the two cores. The shim BD is `[T/8, E*3, 1024]` (d0 ≤ 1023 words).
- Euler reads latents as `tile24` views (24 tokens × 128 channels per element), so the
  velocity can come straight out of an N-padded proj_out buffer.
- Parameter vectors ride stream A ahead of the rows. A shim BD cannot stride by 0, so one
  fill streams `p[-1], p[0], p[0], p[1], …, p[n]` and each core of the pair keeps its
  share (the run needs one readable vector on each side).
- RoPE is generated in-core from 9 KB of fp32 tables in the parameter block: FINE
  (positions 0-63) for klein's h/w axes, FINE + COARSE (multiples of 64) by angle
  addition for the text index axis. Nothing per token is streamed.

## Arithmetic

aie2p's fp32 vector multiply is emulated: the first version of these kernels, written in
fp32 16-lane vectors, ran 4-6× slower than its DMA (ln_mod 6.6-9.4 ms). The kernels now
use bf16 × bf16 → fp32-accumulator MACs on 32 lanes; a float scalar that multiplies a
vector (1/std, dt, cos/sin) is split into bf16 hi + lo and applied as two MACs, which is
exact to fp32 rounding.

SiLU is `0.5x(1 + tanh(x/2))`. aie2p's vector tanh is an approximation (1.4-3.5% rms
below |x| = 2, `utilities/aie-probes/vecmath_probe.py`); the leading 1 keeps its error
under ~0.5% of the result. bf16 `inv`/`invsqrt` are bf16-accurate but scalar loops, so
they appear only per row.

## Build and test

```
python open_kernels\designs\dit_ew\make_test.py --op qk --out <t>            # spec.json + inputs + reference
$env:DE_SPEC = Get-Content <t>\spec.json
python open_kernels\build_design.py open_kernels\designs\dit_ew\dit_ew.py <build>
python open_kernels\designs\dit_ew\make_test.py --op qk --out <t> --build <build>
open_kernels\harness\out\run_kernel.exe <t>\run.cfg
python open_kernels\designs\dit_ew\compare.py <t>
```

`DE_NOP=1` builds a variant whose kernels return at once: the DMA floor of a stream.

## Text-encoder modes (Qwen3-4B, added with the Phase 4 chain)

| spec | op |
|---|---|
| `"norm": "rms"` on `ln_mod` / `res_ln_mod` | RMSNorm × weight (HF Qwen3RMSNorm's rounding: normalised value to bf16, then × weight); with `"unit_gate": 1` the residual is a plain add |
| `"rope": "qwen"`, `"b_q_heads": 8`, `"b_k_heads": 8` on `qk` | Qwen3's fused q\|k\|v row [512, 6144] as two elements: A = q heads 0-23, B = q heads 24-31, k heads 0-7, v heads 0-7 copied through; rotate-half RoPE, θ = 1e6, positions 0-511 by two angle additions over three 8-entry fp32 tables |
| `"W": 2560` | the hidden size inside the 3072 element; the padding columns are written as zeros |

All pass standalone at the bf16 floor (`make_test.py --op rms / res_rms / qk_qwen`), and
the 27-layer text encoder runs on them (`utilities/dit-chain/`). The qk helpers are
`noinline`: inlined three times each they overflow the core's 16 KB program memory.

The SwiGLU op is no longer used by klein: dit_gemm's epilogue does it (Phase 3).

## Ideogram 4.6 (`EW_EL=2304 EW_ROPE=ideogram`, ideogram_pipeline.py)

Hidden 4608 = two elements of 2304 (CHUNK 1152), 18 heads of 256. The build has only what the
model's plan runs; everything else (other RoPEs, Qwen3's, SwiGLU, SiLU / GELU, the single-element
norms) is compiled out: 11 KB of core program (of 16), 4 parameter elements, A and Y double-buffered,
about 50 KB of the 64 KB tile (2 KB stack, 18 KB parameters, 27 KB rows, 3 KB `.bss`).

| spec | op |
|---|---|
| `res_ln_mod`, `"norm": "rms2"` | A, B = a 4608 row's halves on one core: Y, Z = bf16(RMSNorm(row)) × scale + shift, eps 1e-5 (the model's). The block norms (scale = w1 (1 + scale), shift 0) and the sandwich norms (scale = tanh(gate) w2, then euler with dt 1); in place is fine |
| `res_ln_mod`, `"norm": "ln2"` | the same with a LayerNorm, eps 1e-6: the final layer (scale = 1 + scale, shift 0) |
| `qk`, `"rope": "ideogram"` | RMSNorm per head of 256 (eps 1e-5), then the model's MRoPE; rows [text \| image] split at `"n_txt"` (512), `"grid_w"` the image's width (a head; give `"n_img": 0`, which the build ignores, or a probe build moves R_N_IMG too); A = 9 q heads (wq), B = 9 k heads (wk) |
| `euler` | Y = A + dt B: E = 2 row views (the residual adds, dt 1; the text rows' copy, dt 0, exact) and tile24 views of 18 tokens × 128 (the latent step) |

Parameter runs (elements of 2304 bf16, a slack element before and after each): rms2 / ln2
`[scale 0:2304 | scale 2304:4608 | shift 0:2304 | shift 2304:4608]`, `"n_par": 4, "idx": {"scale": 0,
"shift": 2}`, written as the kernel multiplies (it adds no 1); qk `make_test.ideogram_qk_params(wq, wk)`,
`"n_par": 3`: the permuted weights (dims 2i, 2i + 1 = the model's i, i + 128) in slots 0-511, then fp32
tables, BASE = cos / sin of 65536 f_i and BIT[k] = cos / sin of 2^k f_i (k < 9), f_i the model's float32
`inv_freq` bit for bit; euler `[dt (fp32)]`, `"n_par": 1`.

MRoPE: a row's turn is composed in fp32 from the tables: text row g by the bits of g (g < 512), image
token (h, w) BASE times the bits of h on the pairs {i < 60, i % 3 == 1} and of w on {i < 60, i % 3 == 2}
(h, w clamped to 255). A core's rows are 2 apart, so after its first row the turn is the last one's times
BIT[1] (a text row after a text row; an image token after the previous one of its grid row, the w pairs
only); other rows are built from the tables again. A reference image of an edit is the same row class
with another BASE: its token (y, x) sits at (b, b + y, b + x), b the prompt's length, so the references'
rows run as a stream of their own (`"n_txt"` = the padding rows before them, a head) on a second
parameter run whose BASE the host writes per image (`ideogram_pipeline.ref_base_table`; test:
`make_test.py --op qk_ideogram --ref-base <b> --n-txt <lead>`). One base per run, so one reference. The drift
stays under 1e-5 (8.4e-6 at 512 + 4096 rows), against a bf16 step of 4e-3 and the model's own fp32 angle
error of 2e-3 rad at 65536. Built per row from the bits alone, the RoPE and a rolled head loop made qk 2.3× its DMA floor; each head's 8 vectors
are now one unrolled block (its factor loads indexed by a volatile zero, or the compiler hoists all 40
of them and spills 2.9 KB past the 2 KB stack into the parameter block).

Status (2026-12-15, Strix Halo), single-op tests, `make_test.py --op <op>` with `EW_EL=2304
EW_ROPE=ideogram`:

| test | rows | time | DMA floor | rel_fro (bf16 floor) | row cos min |
|---|---:|---:|---:|---:|---:|
| `rms2_ideogram` (X ld 5120 → Zn ld 4608) | 1536 | 0.54 ms | | 1.661e-3 (1.660e-3) | 0.999998 |
| `rms2_ideogram --inplace` (ld 5120) | 1536 | 0.60 ms | | 1.661e-3 (1.660e-3) | 0.999998 |
| `ln2_ideogram` (ld 5120 → ZF ld 5120, ones column kept) | 1024 | 0.39 ms | | 1.662e-3 (1.660e-3) | 0.999998 |
| `euler2_ideogram --dt 1` (in place, E 2, ld 5120) | 1536 | 0.79 ms | | 1.724e-3 (1.724e-3) | 0.999998 |
| `euler2_ideogram --dt 0` (copy) | 512 | 0.32 ms | | 0 (exact) | 1 |
| `euler_ideogram` (tile24: LAT ld 256, V ld 1024) | 1152 tokens | 0.18 ms | | 1.658e-3 (1.658e-3) | 0.999998 |
| `qk_ideogram --elem 0` / `1` (grid 32) | 512 + 1024 | 0.60 ms | 0.46 ms | 2.84e-3 (1.66e-3) | 0.999995 |
| `qk_ideogram --T 4608 --grid-w 64` | 512 + 4096 | 1.43 ms | 1.18 ms | 2.86e-3 (1.66e-3) | 0.999995 |

The qk reference is the model's math in its own channel order (RMSNorm, rotate-half MRoPE with
`Ideogram46MRoPE`'s axis choice, exact float64 angles of the float32 f_i), moved to the packed order
at the end. Outputs whose rows are wider than the element are checked to leave the rest of the row as
it was (`compare.py`: zero, or `init_<k>` in ref.npz when the buffer is preset or the input itself).

## ACE-Step 1.5 (`EW_EL=2048 EW_ROPE=acestep`, diffusers `ace_step_transformer.py`)

Hidden 2048 = one element (CHUNK 1024), 16 q heads and 8 k / v heads of 128 (GQA). The build has only what the
model's plan runs; everything else (the other RoPEs, Qwen3's text-encoder path, SwiGLU, SiLU / GELU, LayerNorm) is
compiled out: 12.4 KB of core program (of 16), 3 parameter elements, A and Y double-buffered, about 40 KB of the
64 KB tile (2 KB stack, 12 KB parameters, 24 KB rows, 2 KB `.bss`).

| spec | op |
|---|---|
| `ln_mod` / `res_ln_mod`, `"norm": "rms_shift"` | Y = bf16(RMSNorm(Z)) × scale + shift, eps 1e-6 (MOSS's R_NORM 3), the norm's weight and 1 + scale folded into scale by the host; `res_ln_mod`: Z = A + gate × B, or A + B with `"unit_gate": 1` |
| `res_ln_mod`, `"norm": "rms"` | the same without a shift vector: Y = bf16(RMSNorm(Z)) × w (the cross-attention's norm) |
| `qk`, `"rope": "acestep"` | RMSNorm per head of 128 (eps 1e-6, norm_q / norm_k as they are), then Qwen3's rotate-half RoPE (θ 1e6) at position `tok0` + row, < 8192; A = 16 q heads (wq), B = [8 k heads (wk) \| 8 v heads copied]: `"heads": 16, "b_q_heads": 0, "b_k_heads": 8` |
| `qk`, `"rope": "acestep_norm"` | the per-head RMSNorm alone (the cross-attention's q and k), any rows: q as two halves of its rows (`"b_q_heads": 16, "b_k_heads": 0`), or the condition's [k \| v] rows (`"heads": 8, "b_k_heads": 8`, wk in both slots) |
| `euler` | Y = A + dt B: E = 1 row views (dt 1: a residual add in place; dt 0: an exact copy), tile24 views of 16 tokens × 128 (the latent step; LAT rows 512 apart, the latent at any column) |

A qk spec must give `b_k_heads` (its default is the element's 16 heads). The cross-attention's q runs in place as two
halves of its rows, A = rows [0, T/2) and B = rows [T/2, T), so both streams carry work; positions are not used.

Parameter runs (elements of 2048 bf16, a slack element before and after each): ln_mod `[shift | scale]`,
`"n_par": 2, "idx": {"shift": 0, "scale": 1}`; res_ln_mod `[gate | shift | scale]`, `"n_par": 3, "idx": {"gate": 0,
"shift": 1, "scale": 2}`, unit gate `[shift | scale]` (`"n_par": 2`), `"norm": "rms"` `[gate | w]` (`"idx": {"gate": 0,
"scale": 1}`); qk `make_test.acestep_qk_params(wq, wk)`, `"n_par": 2`: wq and wk in bf16 slots 0-127 and 128-255, the
fp32 tables from slot 256: BIT[k] = cos / sin of 2^k f_i, k < 13, f_i diffusers' float32 inv_freq bit for bit (torch's
pow: 24 of the 64 differ by an ulp from the correctly rounded value); `"acestep_norm"` reads the weights alone (the
run's first element, `"n_par": 1`); euler `[dt (fp32)]`, `"n_par": 1`.

RoPE: a core's rows are 2 apart. Its first row of an op is built from the bits of its position (fp32 products of the
BIT tables), every next row is the last one's turn times BIT[1]. The drift over a core's 256 rows of a 4096 row stream
is 1.3e-5 (an fp32 emulation of the composition), against a bf16 step of 3.9e-3 and the model's own fp32 angle error
of 1.2e-4 rad. The heads
are a routine of the build's own (`aqk_heads`): two heads per iteration, and a head's sum of squares / 128 as an
exponent subtraction (a float multiply is a library call on the core, most of `qk_heads_half`'s per-head time), which
took qk from 1.53 ms (`qk_heads_half`) to its DMA floor.

Status (2026-12-15, Strix Halo), single-op tests, `make_test.py --op <op>` with `EW_EL=2048 EW_ROPE=acestep`:

| test | rows | rel_fro (bf16 floor) | row cos min |
|---|---:|---:|---:|
| `rms_shift` (ln_mod) | 1024 | 1.662e-3 (1.660e-3) | 0.999998 |
| `res_rms_shift` (gate): Y / Z | 1024 | 1.663e-3 (1.661e-3) / 1.647e-3 (1.647e-3) | 0.999998 |
| `res_rms_shift_unit`: Y / Z | 1024 | 1.668e-3 (1.667e-3) / 1.713e-3 (1.713e-3) | 0.999998 |
| `res_rms_gate` (`"norm": "rms"`, gate): Y / Z | 1024 | 1.662e-3 (1.658e-3) / 1.647e-3 (1.647e-3) | 0.999997 |
| `qk_acestep` (positions 0-4095): q / k (v copied exactly) | 4096 | 2.865e-3 / 2.855e-3 (1.66e-3) | 0.999995 / 0.999994 |
| `qk_acestep --inplace` (the fused row) | 4096 | 1.801e-3 (1.045e-3) | 0.999998 |
| `qk_acestep --tok0 2048` / `--tok0 1000` | 2048 / 3072 | q 2.874e-3 / 2.872e-3, k 2.874e-3 / 2.866e-3 | 0.999995 |
| `qnorm_acestep` (q, two halves in place) | 1024 | 2.347e-3 (1.661e-3) | 0.999997 |
| `qnorm_acestep --kv` (8 heads normed, 8 copied) | 1024 | 9.70e-4 (6.87e-4) | 0.999999 |
| `euler1_acestep` (dt -0.2734 / in place dt 1 / dt 0) | 1024 | 1.661e-3 / 1.768e-3 / 0 (exact) | 0.999998 |
| `euler_acestep --lat-off 256` (LAT ld 512, V ld 512) | 1024 tokens | 1.661e-3 (1.661e-3), other columns kept | 0.999998 |

The qk outputs against diffusers' own code on the same inputs (`RMSNorm`, `_ace_step_rotary_freqs`,
`apply_rotary_emb(use_real_unbind_dim=-2)`): q 2.865e-3, k 2.855e-3 against the model in float32, 2.2e-3 against it in
bfloat16 (its cos / sin rounded to bf16).

Times at 4096 rows (a 5-minute song), the minimum of 27 runs, against the `DE_NOP=1` build of the same stream:

| op | time | DMA floor |
|---|---:|---:|
| ln_mod rms_shift | 0.62 ms | 0.51 ms |
| res_ln_mod rms_shift, gate / unit gate | 0.95 / 0.94 ms | 0.92 / 0.93 ms |
| qk acestep, in place on the fused [T, 4096] row | 1.06 ms | 1.05 ms |
| qk acestep_norm, the cross-attention's q [T, 2048] | 0.62 ms | 0.61 ms |
| euler, E = 1 in place / tile24 (4096 tokens) | 0.87 / 0.20 ms | 0.86 / 0.20 ms |

## ACE-Step 1.5 XL (`EW_EL=2560 EW_ROPE=acestep`)

The turbo's build at the XL's hidden size, with the same kernels: hidden 2560 is one element (CHUNK 1280), 32 q heads
and 8 k / v heads of 128. dit_gemm needs N % 1024, so the hidden buffers' rows are 3072 apart (zero columns 2560..3071);
every op reads and writes the first 2560 values of a row and leaves the rest as it is (the padding, ZF's ones column at
2560, the fused row's v heads). 12.2 KB of core program (of 16), 1.4 KB of the 2 KB stack (aqk_heads' frame), 3
parameter elements, A and Y double-buffered: 49.1 KB of the 64 KB tile (2 KB stack, 15 KB parameters, 30 KB rows, 2 KB
`.bss`).

| spec | op |
|---|---|
| `ln_mod` / `res_ln_mod`, `"norm": "rms_shift"` (or `"rms"`) | the turbo's, on views `{"ld": 3072, "E": 1}` (X, AO, Zn; Z in place on X); the final norm's Y is ZF, `"ld": 3584` |
| `qk`, `"rope": "acestep"` | the fused row [q 4096 \| k 1024 \| v 1024] (6144) in place: A = q heads 0-19 (`"off": 0`), B = [q heads 20-31 \| k heads 0-7] (`"off": 2560`), `"heads": 20, "b_q_heads": 12, "b_k_heads": 8`; v is not read |
| `qk`, `"rope": "acestep_norm"`, the cross q | QC's rows of 4096 are 1.6 elements, so QC is read as consecutive elements (views `{"ld": 2560, "E": 1}`): A = elements [0, n2), B = [n2, 2 n2), n2 = 16 ceil(T / 20); `"heads": 20, "b_q_heads": 20, "b_k_heads": 0`. QC holds 20 ceil(T / 20) rows (whole element pairs on 16 cores); the rows past T only have to be finite (zeros stay zeros) |
| `qk`, `"rope": "acestep_norm"`, the condition's keys | KVC rows [k 1024 \| v 1024] (2560) through views of `"w": 1024` values per row, the k heads alone (an element is 2.5 rows' k): A = rows 0-1279, B = rows 1280-2559, `"heads": 20, "b_q_heads": 0, "b_k_heads": 20`, wk in both slots; v is not read |
| `euler` | tile24 views of 20 tokens (n = ceil(T / 20) elements rounded up to 16: LAT ld 512, V ld 1024), E = 1 row views (ld 3072) |

A view `{"off", "ld", "T", "w"}` streams T rows of w values (w < EL) as one: its elements are consecutive EL values of
the stream and span rows, so only an op that does not care where a row starts may use it (dit_ew.py asserts
`acestep_norm`), and a column's T / 8 rows must be whole element pairs. T rows of 4096 are 1.6 T elements, a whole
number of element pairs on the 16 cores (a multiple of 32) only when 20 divides T, hence the cross q's rows rounded up
to 20 (at most 16 more rows for T a multiple of 512). No view of these overlaps another (in-place ops whose views
overlap race on their writes).

Parameter runs (elements of 2560 bf16, a slack element before and after each) are the turbo's:
`make_test.acestep_qk_params(wq, wk)` is two elements (`"n_par": 2`), the cross norms' runs its first element alone
(`"n_par": 1`). A vector is 5120 bytes, not a whole number of 4 KiB pages: the planner starts each run and each MOD /
DT slot on a page (`kp.param_table`'s ALIGN does it for PARAMS; the turbo's MOD slot of six vectors is 7.5 pages here).

Status (2026-12-15, Strix Halo), single-op tests, `make_test.py --op <op>` with `EW_EL=2560 EW_ROPE=acestep` (the
acestep tests take the XL's shapes at EL 2560; `--ld 3072` puts junk in the columns past 2560, which must stay):

| test | rows | rel_fro (bf16 floor) | row cos min |
|---|---:|---:|---:|
| `rms_shift --ld 3072` (ln_mod) | 1024 | 1.659e-3 (1.658e-3) | 0.999998 |
| `res_rms_shift --ld 3072` (gate), Z out of place / `--inplace`: Y / Z | 1024 | 1.663e-3 (1.661e-3) / 1.653e-3 (1.653e-3) | 0.999998 |
| `res_rms_shift_unit --ld 3072 --inplace`: Y / Z | 1024 | 1.663e-3 (1.661e-3) / 1.712e-3 (1.712e-3) | 0.999998 |
| `res_rms_shift --ld 3072 --y-ld 3584 --inplace` (the final norm into ZF, its ones column kept): Y / Z | 1024 | 1.663e-3 (1.661e-3) / 1.653e-3 (1.653e-3) | 0.999998 |
| `res_rms_gate --ld 3072 --inplace` (`"norm": "rms"`): Y / Z | 1024 | 1.661e-3 (1.656e-3) / 1.653e-3 (1.653e-3) | 0.999998 |
| `qk_acestep` (positions 0-4095): Y = q 0-19 / Z = [q 20-31 \| k] | 4096 | 2.870e-3 / 2.864e-3 (1.659e-3) | 0.999995 |
| `qk_acestep --inplace` (the fused row; v bit-exact) | 4096 | 2.052e-3 (1.187e-3) | 0.999997 |
| `qk_acestep --tok0 2048 --inplace` / `--tok0 1000` (Y / Z) | 2048 / 3072 | 2.093e-3 (1.209e-3) / 2.873e-3, 2.872e-3 (1.659e-3) | 0.999995 |
| `qnorm_acestep` (cross q, rows 520 / 1040; the zero rows stay zero) | 512 / 1024 | 2.350e-3 / 2.346e-3 (1.66e-3) | 0.999997 |
| `qnorm_acestep --kv` (k heads through `"w"` views; v bit-exact) | 2560 | 1.019e-3 (7.20e-4) | 0.999999 |
| `euler1_acestep --ld 3072` (dt -0.2734 / in place dt 1 / dt 0) | 1024 | 1.664e-3 / 1.768e-3 / 0 (exact) | 0.999998 |
| `euler_acestep --v-ld 1024` (lat-off 0 / 256) | 1024 / 1000 tokens | 1.664e-3 / 1.661e-3, other columns kept | 0.999998 |

The qk outputs against diffusers' own code at the XL's shapes (`RMSNorm`, `_ace_step_rotary_freqs`,
`apply_rotary_emb(use_real_unbind_dim=-2)`, 32 / 8 heads, theta from the model's config): q 2.869e-3, k 2.859e-3
against the model in float32, 2.2e-3 against it in bfloat16; v as it was.

Times at 4096 rows, the minimum of 27 runs, against the `DE_NOP=1` build of the same stream (every stream of the build
has the same core ELFs and an xclbin identical modulo UUID):

| op | time | DMA floor |
|---|---:|---:|
| ln_mod rms_shift (X into Zn, rows 3072 apart) | 0.73 ms | 0.61 ms |
| res_ln_mod rms_shift, gate / unit gate (Z in place on X) | 1.26 / 1.25 ms | 1.27 / 1.26 ms |
| res_ln_mod rms_shift, the final norm (Y into ZF, ld 3584) | 1.28 ms | 1.28 ms |
| qk acestep, in place on the fused [T, 6144] row | 1.28 ms | 1.28 ms |
| qk acestep_norm, the cross q (QC's 4100 rows of 4096) | 1.06 ms | 1.05 ms |
| qk acestep_norm, the condition's keys (2560 rows, `"w"` views; once per request) | 0.31 ms | 0.31 ms |
| euler, E = 1 in place (ld 3072) / tile24 (4096 tokens) | 1.03 / 0.22 ms | 1.07 / 0.24 ms |

## HeartMuLa (`EW_EL=3072 EW_ROPE=heartmula`, heartmula_pipeline.py)

The flow transformer of HeartMuLa's codec: blocks of 1536 = 24 heads of 64 and blocks of 3072 = 24 heads of 128, both in
rows of 3072 (one element, CHUNK 1536) with 24 head slots of 128. It is the ACE-Step build with another qk (the model
norms neither q nor k): 10.8 KB of core program (of 16), 3 parameter elements, A and Y double-buffered.

| spec | op |
|---|---|
| `ln_mod` / `res_ln_mod`, `"norm": "rms_shift"` | ACE-Step's. With `"W": 1536` a row is its first 1536 columns: the norm's mean is over them, the columns past them are not read and leave as zeros (Y and Z) |
| `qk`, `"rope": "heartmula"` | the rotate-half RoPE alone, pairs (i, 64 + i) of a slot, at position `tok0` + row, < 8192: A = 24 q heads, B = 24 k heads: `"heads": 24, "b_q_heads": 0, "b_k_heads": 24` |

The model turns the adjacent dims (2 i, 2 i + 1) of a head of hd by pos 10000^(-2 i / hd): the planner packs q's and k's
columns with dim 2 i at slot dim i and 2 i + 1 at 64 + i, a head of 64's other dims zero. The qk run is
`make_test.heartmula_qk_params(hd)`, `"n_par": 2`: ACE-Step's fp32 tables from bf16 slot 256 (slots 0-255 are not read), the
angles of the pairs past hd / 2 zero, so one stream serves both widths with a run each. The row's turn is composed as
ACE-Step's; `aturn_heads` applies it in fp32 and rounds once.

Status (2026-12-25, Strix Halo), single-op tests at the kernel set's 1536 rows, `make_test.py --op <op>` with `EW_EL=3072
EW_ROPE=heartmula`; the time is one run's:

| test | rel_fro (bf16 floor) | row cos min | time |
|---|---:|---:|---:|
| `rms_shift --T 1536` (ln_mod) | 1.663e-3 (1.661e-3) | 0.999998 | 0.46 ms |
| `rms_shift --T 1536 --W 1536` | 1.660e-3 (1.658e-3) | 0.999998 | 0.40 ms |
| `res_rms_shift --T 1536 --inplace` (Z on X): Y / Z | 1.660e-3 (1.658e-3) / 1.653e-3 (1.653e-3) | 0.999998 | 0.71 ms |
| `res_rms_shift --T 1536 --inplace --W 1536`: Y / Z | 1.662e-3 (1.660e-3) / 1.655e-3 (1.655e-3) | 0.999998 | 0.73 ms |
| `qk_heartmula --hd 128 --inplace` (q \| k of the q \| k \| v rows, v bit-exact) | 1.356e-3 (1.354e-3) | 0.999999 | 0.72 ms |
| `qk_heartmula --hd 64 --inplace` | 1.175e-3 (1.173e-3) | 0.999999 | 0.79 ms |
| `qk_heartmula --hd 128 --tok0 2000`: Y / Z | 1.663e-3 / 1.663e-3 (1.660e-3) | 0.999998 | 0.63 ms |

A block of each width on the kernel set's own streams (sequences of 744 rows at 0 and 768, the model's weights and the
rows of its first evaluation) against float32: 0.999987 at 1536 (worst row 0.999965), 0.999990 at 3072 (0.999956).

## MiniMax-H3-Image (`EW_EL=2688 EW_ROPE=h3`, diffusers `transformer_minimax_h3_image.py`)

Hidden 5376 = two elements of 2688 (CHUNK 1344) in rows 6144 apart (dit_gemm's N % 1024: X, N1, Y; N1's column 5376 is
the head biases' ones column, written by the host), 56 heads of 128 with q and k padded to 63 head slots: the fused row
[q 8064 | k 8064 | v 7168 | 256 zero] (23552), q and k three elements of 21 heads each. The build has only what the
model's plan runs (the two-element RMSNorm, gadd, qk, euler); everything else is compiled out: 10.8 KB of core program
(of 16), 4 parameter elements, A and Y double-buffered: 57.1 KB of the 64 KB tile (2 KB stack, 21 KB parameters, 31.5 KB
rows, 1.2 KB `.bss`).

| spec | op |
|---|---|
| `res_ln_mod`, `"norm": "rms2"` | A, B = a 5376 row's halves on one core: Y, Z = bf16(RMSNorm(row)) × S + H, eps 1e-5. The text rows and the image rows are separate dispatches, each with its modality's run. A, B rows 6144 apart (5376: TXT0, block 0's text rows); the columns past 5376 are neither read nor written (N1's ones column stays) |
| `gadd`, `"p_split": 1` | Y = A + gate × B over E = 2 views (Krea 2's): X += G ⊙ Y in place, or TXT0 + G ⊙ Y into X (block 0's text rows) |
| `qk`, `"rope": "h3"` | RMSNorm per head of 128 (eps 1e-5), then the model's partial 3-axis RoPE on the first 96 dims (ew.cc h3_rope_token); rows [text 512 \| image] split at `"n_txt"`; A = q slots 21e..21e + 20 (wq), B = the same k slots (wk), in place on the fused row: `"heads": 21, "b_q_heads": 0, "b_k_heads": 21` (element 2: 14 and 14, slots 56-62 copied through). The stream takes no heads: the image's grid is in the run's request element |
| `qk`, `"rope": "h3_norm"` | the per-head RMSNorm alone (the token refiner's q and k): the run's first element only |
| `euler` | Y = A + dt B: tile24 views of EL / 128 = 21 tokens (the latent step: LAT rows 512 or 128 apart, V rows 1024 apart with step s's PDD head at column 128 s; its columns 128 s + 96.. must be zero, so LAT's ones column stays 1.0 exactly) |

Parameter runs (elements of 2688 bf16): rms2 `[slack | S 0:2688 | S 2688:5376 | H 0:2688 | H 2688:5376 | slack]`,
`"n_par": 4, "idx": {"scale": 0, "shift": 2}`, `make_test.h3_norm_params(w, scale, shift)` (S = w (1 + scale) folded in
fp32 and rounded once, H = shift); gadd `[g 0:2688 | g 2688:5376]` without slack, `"n_par": 1, "p_split": 1, "idx":
{"gate": 0}`, `make_test.h3_gate_params(g)`; qk `[slack | static | request | slack]`, `"n_par": 2`,
`make_test.h3_qk_params(wq, wk, request)`: the static element holds wq and wk (the packed order, `w_model[h3_perm()]`) in
bf16 slots 0-255 and fp32 BIT[k] = cos[16] sin[16] of 2^k f_j (k < 9) from slot 256; the request element
(`make_test.h3_rope_request(L, Hl, Wl)`, 1600 bytes used) holds grid_w = Wl / 2 as an int32 and 15 spare, then cos[16]
sin[16] of L f (LT), of o_h f (BH), of o_w f (BW), DBIT[k] of 2^k D f (k < 9); `"h3_norm"` reads the static element
alone (`"n_par": 1`); euler `[dt (fp32)]`, `"n_par": 1`.

The request element depends on the prompt's tokens L and the image's latent Hl x Wl (px / 16) only: the host writes it
into every block's qk run when either changes (D = 64 / sqrt(Hl Wl), o_h = 16 (1 - Hl / sqrt(Hl Wl)), o_w = 16 (1 - Wl /
sqrt(Hl Wl)); f_j the model's float32 `inv_freq`, `H3_INV_FREQ_BITS`; angles in float64, cos / sin rounded to float32).
The q / k output channels and norm weights are packed permuted (`h3_perm`: dims 2i, 2i + 1 = the model's i, i + 48 for
i < 48, dims 96-127 as they are), so each axis is one block of 16 pairs.

RoPE: packed pair i turns by p_a f_(i % 16), a = i / 16 (t, h, w); text row g at (g, 0, 0), image token k = g - 512 at
(L, o_h + r D, o_w + c D), (r, c) = (k / grid_w, k % grid_w) clamped to 511 (rows past the image are padding: finite).
A row's turn is composed in fp32 from the tables; a core's rows are 2 apart, so the next row is mostly the last one's
times BIT[1] (text: the t block) or DBIT[1] (image tokens in the same grid row: the w block); a core's first row of an op
and the first token of a grid row are built from the tables again. The heads are ACE-Step's `aqk_heads` form (two at a
time, the sum of squares / 128 by an exponent subtraction), the rotation on a head's first three vectors, the fourth
(dims 96-127) its normed value.

Status (2026-12-15, Strix Halo), single-op tests, `make_test.py --op <op>` with `EW_EL=2688 EW_ROPE=h3` (the references
of these tests are float32: the buffers are wide):

| test | rows | rel_fro (bf16 floor) | row cos min |
|---|---:|---:|---:|
| `rms2_h3` (X → N1, rows 6144 apart, N1's ones column and the junk after it kept) | 4096 / 4608 | 1.665e-3 (1.663e-3) / 1.665e-3 (1.662e-3) | 0.999998 |
| `rms2_h3 --y-ld 5632` (into N1 rows 5632 apart, h3_pipeline's) | 4096 | 1.665e-3 (1.663e-3) | 0.999998 |
| `rms2_h3 --ld 5376` (TXT0 → N1) | 512 | 1.664e-3 (1.662e-3) | 0.999998 |
| `gadd_h3` (in place, X's columns past 5376 kept) | 4096 / 4608 | 1.650e-3 (1.650e-3) | 0.999998 |
| `gadd_h3 --ld 5376` (TXT0 + G ⊙ Y → X) | 512 | 1.649e-3 (1.649e-3) | 0.999998 |
| `euler_h3 --head 5` (LAT ld 512, V at column 640; the other columns kept) / `--lat-ld 128 --head 0` | 4096 / 1024 tokens | 1.655e-3 (1.655e-3) / 1.657e-3 (1.657e-3) | 0.999998 |
| `qk_h3 --grid-w 64` (L 326): q / k | 512 + 4096 | 2.676e-3 / 2.710e-3 (1.660e-3) | 0.999996 |
| `qk_h3 --elem 2` (14 heads, the 7 pad slots bit-exact) | 512 + 4096 | 1.433e-3 / 1.524e-3 (8.9e-4 / 9.3e-4) | 0.999998 |
| `qk_h3 --grid-w 80 --grid-h 50 --L 200` (96 padding rows) | 512 + 4096 | 2.678e-3 / 2.713e-3 (1.660e-3) | 0.999996 |
| `qk_h3 --grid-w 45 --grid-h 91 --L 1` (an odd width) | 512 + 4096 | 2.651e-3 / 2.671e-3 (1.660e-3) | 0.999996 |
| `qk_h3 --grid-w 32 --L 512` | 512 + 1024 | 2.652e-3 / 2.642e-3 (1.659e-3) | 0.999996 |
| `qk_h3 --inplace` (the fused row; the other columns bit-exact), elements 1 / 0, 2 | 4608 / 1536 | 6.5e-4 / 6.4e-4, 5.1e-4 (the whole row) | 1.000000 |
| `qk_h3 --norm` (`"h3_norm"`) | 512 + 1024 | 2.348e-3 / 2.347e-3 (1.66e-3) | 0.999997 |

The qk outputs against diffusers' own code on the same inputs (the pipeline's `build_image_packed_sequence` positions,
`MiniMaxH3ImageRotaryPosEmbed`, `nn.RMSNorm(128, eps=1e-5)` with the weights, `_apply_rotary_emb`; the packed heads
un-permuted), the prompt's rows and the image's: q 2.68e-3, k 2.72e-3 against the model in float32 (the 80 x 50 image
2.69e-3 / 2.73e-3, in place at 4608 rows 2.72e-3 / 2.72e-3, the norm alone 2.35e-3), 3.6e-3 against it in bfloat16 (its
cos / sin rounded to bf16).

Times at 4608 rows (512 text + 4096 image), the minimum of 54 runs (qk: 90), against the `DE_NOP=1` build of the same
stream (the NPU shared with other jobs: a few percent of noise either way):

| op | time | DMA floor |
|---|---:|---:|
| rms2, the image rows (4096) / the text rows from TXT0 (512) | 1.22 / 0.26 ms | 1.18 ms / |
| gadd in place, the image rows / the text rows (TXT0 → X) | 1.96 / 0.32 ms | 2.00 ms / |
| qk h3, one element pair in place on the fused row (three per block) | 1.56 ms | 1.52 ms |
| euler tile24 (4096 tokens) | 0.19 ms | 0.22 ms |

Per block at the 4 MP canvas: two norms and two residuals (text and image dispatches each) and three qk, about 12 ms.

## LTX-2.5 (`EW_EL=2048 EW_ROPE=ltx`, diffusers `transformer_ltx2.py`)

The video stream of LTX-2.5's DiT (ltx25_pipeline.py, M1: no audio ops yet): hidden 4096 = two elements of 2048 (CHUNK
1024), 32 heads of 128, every norm eps 1e-6. The build has only what that stream's plan runs; everything else (every
in-core RoPE and the qk op, SwiGLU, SiLU, the erf GELU, the single-element norms) is compiled out: 10.1 KB of core program
(of 16), 4 parameter elements, A and Y double-buffered: 42.2 KB of the 64 KB tile (2 KB stack, 16 KB parameters, 24 KB
rows, 0.2 KB RTP / `.data` / `.bss`).

| spec | op |
|---|---|
| `res_ln_mod`, `"norm": "rms2"` | A, B = a 4096 row's halves on one core: Y, Z = bf16(RMSNorm(row)) × S + H: the block norms (norm1, norm2, norm3; S = 1 + scale, H = shift of the step's modulation); in place is fine |
| `res_ln_mod`, `"norm": "rms2"`, `"idx": {"scale": 0, "bias": 2}` | the q / k norms (rms_norm_across_heads): Y, Z = bf16(RMSNorm(row + b)) × w, b the projection's bias (row + b exact in fp32: the model's GEMM adds it before rounding), w norm_q / norm_k's weight, no shift; in place on the fused row (QKVG's q at 0 and k at 4096, TQ's q, the text keys at 0 of [k \| v]) |
| `res_ln_mod`, `"norm": "ln2"` | bf16(LayerNorm(row)) × S + H: the final layer, into ZF (rows 4608: proj_out's ones column at 4096 and the columns past it are not touched) |
| `mod` | Y = A × S + H, no norm: the text keys' and values' input C_v (1 + scale_kv) + shift_kv; E = 2 views, `"p_split": 1` (each core of a pair keeps its halves of S and H) |
| `gadd` | Y = A + g × (B + bias), `"p_split": 1` (Krea 2's gadd with the output projection's bias): X += gate (AO + b_o) in place; without `"bias"` in `idx` the FF's residual |
| `rope_tab` | Y = the split RoPE of A (q or k, E = 2, in place on the fused row) by the per-token table B (E = 2 views of its rows of 4096); no parameters |
| `hgate` | Y = 2 sigmoid(G_h + b_g,h) (A_h + b_v,h) per head h of A (the attention output, E = 2), G read through a `"heads"` view of the gate logits; `"p_split": 1` |
| `gelu` | the tanh GELU (the config's `gelu-approximate`) in place, E = 8 views of the FF rows (16384) |
| `euler` | Y = A + dt B: tile24 views of EL / 128 = 16 tokens (the latent step: LAT rows 512 apart, V rows 1024) |

Parameter runs (elements of 2048 bf16), written as the kernels use them (the host folds 1 + scale): rms2 / ln2 `[slack |
S 0:2048 | S 2048:4096 | H 0:2048 | H 2048:4096 | slack]`, `"n_par": 4, "idx": {"scale": 0, "shift": 2}`,
`make_test.ltx_norm_params(scale, shift)` (S = 1 + scale folded in fp32 and rounded once, as the model rounds it); the q /
k norms `[slack | w (2) | b (2) | slack]`, `"n_par": 4, "idx": {"scale": 0, "bias": 2}`,
`make_test.ltx_qk_norm_params(w, b)`; mod the same four elements as ltx_norm_params without slack, `"n_par": 2,
"p_split": 1, "idx": {"scale": 0, "shift": 1}`; gadd `[g (2) | b_o (2)]`, `"n_par": 2, "p_split": 1, "idx": {"gate": 0,
"bias": 1}`, or `[g (2)]`, `"n_par": 1` (`make_test.ltx_gate_params(g, b_o)`; a run is one buffer, so the step's gate and
the block's static b_o sit together, e.g. b_o copied after the gate in each step's MOD slot); hgate `[b_v (2) | b_g heads
0-15 | b_g heads 16-31]` (each b_g element's first 16 values, zeros after), `"n_par": 2, "p_split": 1, "idx": {"bias": 0,
"gate": 1}`, `make_test.ltx_hgate_params(b_v, b_g)`; euler `[dt (fp32)]`, `"n_par": 1`. A bias is named by `"idx":
{"bias": slot}` (RTP slot R_BIAS = slot + 1, 0 none), an LTX build's alone.

rope_tab's table (`make_test.ltx_rope_table(F, H, W, rows)`, bf16 [N, 4096], the host's, once per request): row t = [cos
1024 | sin 1024] of pairs 0-1023 (heads 0-15: element 0), then [cos 1024 | sin 1024] of pairs 1024-2047 (heads 16-31:
element 1); pair 64 h + d turns dims d and d + 64 of head h: y_d = x_d c - x_(d+64) s, y_(d+64) = x_(d+64) c + x_d s
(`apply_split_rotary_emb`). The model's pairs: 0 and 1 the identity (its padding), 2 + 3 k + a = axis a (t, h, w) at
frequency f_k, k < 682, angle (2 g_a - 1) f_k in float32 with g the token's position over (20, 2048, 2048)
(`ltx_video_grid`: frame 0 at 0.5 / 24 s, frame f at (8 f - 3) / 24 s; h, w at 32 h + 16, 32 w + 16 px) and f_k =
float32(1e4^linspace(0, 1, 682) pi / 2) (`ltx_rope_freqs`); cos / sin of the float32 angle, rounded to bf16 (equal, value
for value, to diffusers' `LTX2AudioVideoRotaryPosEmbed` cos / sin rounded to bf16 at the three grids tested). Rows past
the tokens (the bucket's padding) are the identity. Every head turns its own 64 frequencies, so nothing is built in the
core: the turns ride stream B, 8 KB a token and op.

hgate's `"heads"` view `{"kind": "heads", "off": G, "ld", "T"}` (G the first gate logit's column: QKVG's 12288, TQ's 4096)
is two elements a row, element e a window of the row whose first chunk ends with the 16 logits of heads 16 e ..: chunks
of 1024 values 8 apart from G - 1008 (a shim BD's d0 is at most 1023 words, so a window is two chunks), reading columns
[G - 1008, G + 40) of every row (G >= 1008). The gate 2 sigmoid(G + b_g) is computed in fp32 for the element's 16 heads at
once (`ltx_gate2`): exp(-|x|) = 2^n 2^f (n = round(-|x| log2 e) into the exponent, 2^f by a degree-6 polynomial), 1 / (1 +
e) by three Newton steps, e / (1 + e) for a negative logit; then applied as bf16 hi + lo with the v bias, in fp32.

The GELU is the model's tanh form (gelu32, the other builds' erf polynomial, is up to 7e-4 from it): gelu(x) = relu(x) +
a P(t), a = min(|x|, 4.5), P ~ -(1 - tanh(sqrt(2 / pi) (a + 0.044715 a^3))) / 2 by two degree-6 polynomials, t = a on [0,
2) and t = a - 2 on [2, 4.5] (exact in bf16), each lane's coefficients chosen per step, Horner with the running value as
bf16 hi + lo (`ew.cc LGELU_C0 / LGELU_C1`, `make_test.LTX_GELU_C`): within 1.25e-5 of the tanh GELU before the output's
rounding, and `make_test.ltx_gelu_model` reproduces the NPU's outputs bit for bit (16.8 M of 16.8 M). One polynomial over
[0, 4.5] in this arithmetic is 2.7e-4 off at best (degree 6; higher degrees lose to Horner's cancellation). Two vectors
go at a time, their Horner chains interleaved: one chain alone is latency-bound at 3.2x the op's DMA floor.

Status (2026-12-16, Strix Halo), single-op tests, `make_test.py --op <op>` with `EW_EL=2048 EW_ROPE=ltx` (the references
are float32: the buffers are wide; untouched columns checked by compare.py):

| test | rows | rel_fro (bf16 floor) | row cos min |
|---|---:|---:|---:|
| `rms2_ltx` (X → N1, rows 4096) / `--inplace` | 1024, 4096 / 4096 | 1.663e-3 (1.660e-3) | 0.999998 |
| `ln2_ltx` (X → ZF, rows 4608, its ones column and the junk after it kept) | 1024 / 4096 | 1.663e-3 / 1.664e-3 (1.660e-3) | 0.999998 |
| `qknorm_ltx` in place on QKVG (13312): q `--elem 0` / k `--elem 1`, the other columns kept | 1024 | 1.662e-3 / 1.662e-3 (1.659e-3) | 0.999998 |
| `qknorm_ltx --ld 8192` (the text keys of [k \| v]) / `--ld 4096` (q alone) | 1024 / 4096 | 1.661e-3 / 1.659e-3 (1.659e-3 / 1.657e-3) | 0.999998 |
| `mod_ltx` (C → Y) / `--inplace` | 1024 / 4096 | 1.659e-3 / 1.660e-3 (the same: exact) | 0.999998 |
| `gadd_ltx` (with b_o, in place) / `--no-bias` | 1024, 4096 / 4096 | 1.651e-3 / 1.653e-3 (the same) | 0.999998 |
| `rope_ltx` on QKVG: q / k (512x288x49: 1008 tokens in 1024 rows) | 1024 | 2.104e-3 / 2.101e-3 (1.645e-3) | 0.999997 |
| `rope_ltx --ld 4096` (768x512x49: 2688 tokens in 3072 rows / 1024x1024x25: 4096) | 3072 / 4096 | 1.985e-3 (1.550e-3) / 2.127e-3 (1.658e-3) | 0.999997 |
| `hgate_ltx`: QKVG's gates / TQ's (`--g-ld 5120 --g-col 4096`), logits to +-100 | 1024 | 1.661e-3 / 1.662e-3 (the same) | 0.999998 |
| `hgate_ltx --g-ld 2048 --g-col 1024` / `--no-bias` | 4096 / 1024 | 1.662e-3 / 1.641e-3 (the same) | 0.999998 |
| `gelu_ltx` (FF [T, 16384] in place) | 1024 / 4096 | 1.264e-3 / 1.265e-3 (the same) | 0.999999 |
| `euler_ltx --head 7` / `--head 6` (LAT ld 512, V ld 1024; the other columns kept) | 1008 / 4096 tokens | 1.658e-3 / 1.664e-3 (the same) | 0.999998 |

Against diffusers' own modules on the same inputs (the model in float32 / in bfloat16):
`RMSNorm(4096, 1e-6, no affine)` × (1 + scale) + shift 2.25e-3 / 2.73e-3; `LayerNorm` (norm_out) 2.25e-3 / 2.73e-3;
`nn.RMSNorm(4096, 1e-6)` with the weight on q + b 2.35e-3 / 3.31e-3; `apply_split_rotary_emb` with the module's cos / sin
2.12e-3 / 2.43e-3; the processor's gate `2 sigmoid(logits)` × (O + b_v) 1.66e-3 / 3.18e-3; `FeedForward("gelu-approximate")`'s
GELU(approximate="tanh") 1.26e-3 / 5.3e-5. The float32 figures are the output's bf16 rounding plus, for the norms, the
normalised value's (which the model rounds in bf16 too), and for rope_tab the table's.

Times at 4096 rows, the minimum of 54 runs, against the `DE_NOP=1` build of the same stream:

| op | time | DMA floor |
|---|---:|---:|
| rms2, a block norm (X → N1) | 0.99 ms | 0.95 ms |
| ln2, the final norm (X → ZF) | 1.01 ms | 0.93 ms |
| rms2 with the bias, a q / k norm in place (q alone, rows 4096) | 1.19 ms | 1.05 ms |
| mod, in place | 1.00 ms | 0.99 ms |
| gadd with the bias, in place | 1.50 ms | 1.48 ms |
| rope_tab, in place, and its table (q alone, rows 4096) | 1.55 ms | 1.49 ms |
| hgate, in place, the heads view | 1.54 ms | 1.52 ms |
| gelu, FF [4096, 16384] in place | 6.35 ms | 3.39 ms |
| euler, tile24 (4096 tokens) | 0.23 ms | 0.22 ms |

The GELU is compute-bound (its polynomial, a coefficient select a step): 1.9x its floor (one vector at a time 3.2x).
hgate's heads view reads 8 KB a token for its 32 logits, a third of the op's traffic. Per block of the video stream at
4096 tokens: about 24 ms of these ops (three block norms, three q / k norms, two rope_tab, two hgate, three gadd, the
GELU; mod and the text keys' norm at 1024 rows).

The other variants are unchanged: their 16 core ELFs, kernel object, instruction stream and make_test spec are
byte-identical before and after (klein, klein 9B, Z-Image, Anima, FLUX.3, MOSS, Krea 2, Qwen-Image 2.1, Ideogram 4.6,
ACE-Step 1.5 at EL 2048 and 2560, MiniMax-H3), and the MLIR (runtime sequences, DMA patterns, RTP writes, core programs)
of 74 existing op specs is identical.

## MiniMax-H3-Video (`EW_EL=2688 EW_ROPE=h3v`, diffusers `transformer_minimax_h3.py`)

The video model's DiT is H3-Image's block (hidden 5376 = two elements, 56 heads of 128 with q and k in 63 head slots, eps
1e-5) over rows [text window 1024 | audio segment | video] (h3v_pipeline.py). The build is the h3 build (`-DEW_H3
-DEW_H3V`: every h3 op as it is, run once per tag: text, audio, video) plus qk `"h3v"`, which turns all three row ranges
in one dispatch: 13.1 KB of core program (of 16; h3's 10.8), 4 parameter elements, A and Y double-buffered: 57.1 KB of the
64 KB tile, as h3's (4 bytes more `.bss`).

| spec | op |
|---|---|
| `res_ln_mod` `"rms2"`, `gadd` `"p_split": 1`, `euler` tile24, `qk` `"h3"` / `"h3_norm"` | the h3 build's (MiniMax-H3-Image above), unchanged; one dispatch per tag: the norms and residuals of the text rows, the audio segment and the video rows, each with its tag's run (text and video at t_v, audio at t_a); the euler of the video rows (dt_v, V columns 0-95) and of the audio rows (dt_a, V columns 128-159) |
| `qk`, `"rope": "h3v"` | RMSNorm per head of 128 (eps 1e-5), then the model's partial 3-axis RoPE (h3's: the first 96 dims, pairs packed by h3_perm) at the video model's positions, over all M rows: A = q slots 21e..21e + 20 (wq), B = the same k slots (wk), in place on the fused row: `"heads": 21, "b_q_heads": 0, "b_k_heads": 21` (14 and 14 for element 2, its slots 56-62 copied through), `"n_par": 2`, `"tok0"` the view's first row; no `"n_txt"`: the layout is the run's request element's |

Rows (`make_test.h3v_layout(F, grid_h, grid_w, A)`): the text window [0, 1024) (the prompt's L rows, its padding after),
the audio segment [1024, 1024 + seg), seg = 2 A rounded up to 512, whose 2 A rows are its last (from a0 = 1024 + P, P = seg
- 2 A: channel 0's A latents, then channel 1's), the video's N = F grid_h grid_w tokens from v0 = 1024 + seg (frame-major,
then row-major), padded to N_b (a multiple of 512): M = 1024 + seg + N_b (512x288x39: 1024 + 512 (P 382, 130 audio rows) +
2048 (1728 tokens) = 3584; 512x288x124: 1024 + 512 (P 98, 414) + 5632 (5328) = 7168). The positions are the pipeline's
(`build_packed_sequence`): text row j at (j, 0, 0); audio latent i of channel ch at (L + i, 0, w_ch), w_0 = o_w and w_1 =
o_w + (grid_w - 1) D (the width grid's first and last points); video token (f, r, c) at (L + 5/3 S(f), o_h + r D, o_w + c
D), S(f) = 17 q + S5[m] for f = 5 q + m, S5 = (0, 1, 5, 9, 13) (the pixel frames before latent frame f: the VAE's 17-frame
chunks of 5 latents); D, o_h, o_w H3-Image's (`h3_image_axes` of the latent Hl x Wl = 2 grid_h x 2 grid_w).

Parameter run: qk `[slack | static | request | slack]`, `"n_par": 2`, `make_test.h3v_qk_params(wq, wk, request)`: the
static element is h3_qk_params' with BIT[k] = cos[16] sin[16] of 2^k f for k < 11 (h3's nine and two more: the rows of
the text window and the audio segment, and the audio latents, < 2048), so it serves `"h3"` and `"h3_norm"` too; the
request element (`make_test.h3v_rope_request(L, F, Hl, Wl, A, n_txt=1024, seg=None)`, 752 of its 1344 words), which the
host writes into every block's run per request (fp32 / int32 words as raw bits, zeros after):

| words | contents |
|---|---|
| 0-15 | int32: grid_w = Wl / 2, grid_h = Hl / 2, tpf = grid_h grid_w, F, A, P, n_txt (1024), a0 = n_txt + P, v0 = n_txt + seg, N = F tpf, L, then 0 (the kernel reads grid_w, tpf, A, a0 and v0) |
| 16-47 | LT: cos[16] sin[16] of p f, p = L |
| 48-79 | BH: p = o_h |
| 80-111 | BW: p = o_w |
| 112-143 | BWR: p = o_w + (grid_w - 1) D |
| 144 + 32 k, k < 9 | DBIT[k]: p = 2^k D |
| 432 + 32 k, k < 5 | FBIT[k]: p = 85 2^k / 3 (2^k five-latent chunks) |
| 592 + 32 m, m < 5 | FS5[m]: p = 5 S5[m] / 3 |

f_j is the model's float32 inv_freq (`H3_INV_FREQ_BITS`) as a double, p f_j a double product, its cos / sin in double
rounded to float32 once; s = sqrt(Hl Wl), D = 64 / s, o_h = 16 (1 - Hl / s), o_w = 16 (1 - Wl / s), all in double (h3.hpp's
rope_request); FBIT's p is ldexp(85, k) / 3, FS5's 5.0 S5[m] / 3.0, BWR's o_w + (grid_w - 1) D. A C++ rendering of
h3.hpp's form reproduces the element byte for byte (seven requests, 512x288x39 to 1344x768x345).

RoPE in the core (ew.cc h3v_rope_token): a row's turn is composed in fp32 from the tables, as h3's. Row g < a0 (the text
window, then the audio segment's padding) at (g, 0, 0) from BIT; audio row g < v0, k = g - a0, ch = k >= A, i = k - ch A:
block t = LT times BIT of i, block h the identity, block w BW or BWR; video row, k = g - v0 = f tpf + r grid_w + c: block t
= LT times FBIT of q times FS5[m], block h = BH times DBIT of r, block w = BW times DBIT of c. Clamped: g and i to 2047, q
to 31 (160 latent frames), r and c to 511; rows past the video continue its frames (padding, and the rows of the attention's
key gap: only finite). A core's rows are 2 apart: a row is the last one's turn times BIT[1] (text, audio of the same
channel: block t) or DBIT[1] (the next token of a grid row: block w) while it stays in the run of the last row built from
the tables (`s_vlast`); any other row (a core's first of the op, a new range, channel or grid row) is built again. In an
fp32 emulation of every core's rows (512x288x39 .. 960x544x124, 640x352x243, 15 s on a 4 x 4 grid) the turns stay within
1.8e-5 of the exact ones, against a bf16 step of 4e-3; the angles reach ~1500 rad (L 1024 + 575 latents at 15 s).

The euler's views are 336 rows granular (16 elements of 21 tokens): the audio step's view must not reach a video row (V's
columns 128-159 hold the audio head's output on every media row), so it ends at the video's first row and starts 21 n rows
before it; when that is more than the segment (A = 207: 672 rows of 512) LAT and V need the difference in rows before the
segment (V rows the head GEMM never writes: zero, so the step leaves them).

Status (2026-12-16, Strix Halo), single-op tests, `make_test.py --op <op>` with `EW_EL=2688 EW_ROPE=h3v` (`qk_h3v --video
F,H,W --L <L>`: the request of a prompt of L tokens and a video of F latent frames on an H x W grid, A the model's; the
references of these tests are float32, the buffers being wide):

| test | rows | rel_fro q / k (bf16 floor 1.66e-3) | row cos min |
|---|---:|---:|---:|
| `qk_h3v --video 12,9,16 --L 537 --ld 5376` (512x288x39), elements 0 / 1 (`--L 1024`) | 3584 | 2.638e-3 / 2.643e-3, 2.639e-3 / 2.645e-3 | 0.999996 |
| `qk_h3v --video 12,9,16 --inplace` (the fused row, the other columns bit-exact), elements 2 (`--L 537`) / 0 (`--L 300`) | 3584 | 2.645e-3 / 2.626e-3, 2.647e-3 / 2.626e-3 | 0.999995 |
| `qk_h3v --video 12,16,9 --L 1 --ld 5376` (288x512: an odd grid width, an empty prompt) | 3584 | 2.635e-3 / 2.642e-3 | 0.999996 |
| `qk_h3v --video 37,9,16 --L 537 --ld 5376` (512x288x124) / `--L 1024 --elem 1 --inplace` | 7168 | 2.680e-3 / 2.692e-3, 2.679e-3 / 2.695e-3 | 0.999995 |
| `qk_h3v --video 102,4,4 --L 777 --ld 5376` (15 s of frames, A 575: a 1536-row segment) | 4608 | 2.604e-3 / 2.596e-3 | 0.999995 |
| `qk_h3v --video 37,11,20` (640x352x124) / `72,11,20` (640x352x243, seg 1024) / `37,17,30` (960x544x124), `--ld 5376` | 9728 / 17920 / 20480 | 2.691e-3 / 2.703e-3, 2.705e-3 / 2.711e-3, 2.718e-3 / 2.724e-3 | 0.999995 |
| `rms2_h3` (X → N1, rows 6144) / `--ld 5376 --y-ld 5632` (TXT0 → N1) | 4096 / 1024 | 1.665e-3 (1.663e-3) / 1.661e-3 (1.659e-3) | 0.999998 |
| `gadd_h3` (in place) / `euler_h3 --head 1` (V at column 128) | 4096 | 1.650e-3 (1.650e-3) / 1.649e-3 (1.649e-3) | 0.999998 |
| `qk_h3 --grid-w 32 --ld 5376` (the image's qk) / `--norm` (`"h3_norm"`) | 512 + 1024 | 2.652e-3 / 2.642e-3, 2.348e-3 / 2.347e-3 | 0.999996 |

The qk outputs against diffusers' own code on the same inputs (the positions of `MiniMaxH3PrepareLayoutStep.
build_packed_sequence` for t2va with the request's L, latent and A, `MiniMaxH3RotaryPosEmbed`, `nn.RMSNorm(128, eps=1e-5)`
with the weights, `_apply_rotary_emb`; the packed heads un-permuted; the model's rows mapped to the layout's): 2.61e-3 ..
2.73e-3 against the model in float32 (text rows 2.3-2.5e-3, audio 2.6e-3, video 2.7e-3), 2.72e-3 .. 2.90e-3 against it
in float32 with its cos / sin rounded to bf16, 3.43e-3 .. 3.70e-3 against it in bfloat16, whose own distance from the
float32 model is 2.5e-3 .. 2.7e-3.

Times, in place on the fused row (ld 23552), the minimum of 54 runs, against the `DE_NOP=1` build of the same stream (the
NPU shared with other jobs: a few percent of noise either way):

| op | time | DMA floor |
|---|---:|---:|
| qk h3v, M 7168 (512x288x124), one element pair | 2.13 ms | 2.09 ms |
| qk h3v, M 3584 (512x288x39), one element pair | 1.17 ms | 1.16 ms |

Three qk dispatches a block: 6.4 ms at M 7168, 3.5 ms at M 3584.

The other variants are unchanged: their 16 core ELFs, kernel object, instruction stream and make_test spec are
byte-identical before and after (klein, klein 9B, Z-Image, Anima, FLUX.3, MOSS, Krea 2, Qwen-Image 2.1, Ideogram 4.6,
ACE-Step 1.5 at EL 2048 and 2560, MiniMax-H3, LTX-2.5), and the MLIR (runtime sequences, DMA patterns, RTP writes, core
programs) of 91 existing op specs is identical.

## MOSS-Image edits (`EW_EL=3072 EW_ROPE=moss`)

An edit's reference rows (moss_pipeline EDIT_NOTES) are a qk op of their own whose rows start at `"tok0": 16384`
(`MOSS_REF`): row j of the reference part with `n_txt` its padding rows (the identity) and `n_img` a reference's tokens
is token (j - n_txt) % n_img of reference (j - n_txt) / n_img, turned at (2 (1 + reference), 0, 2h, 2w) in half steps
(ew.cc moss_rope_token's first branch: axis r, which text and image rows never turn). The text and image rows' branches
are unchanged, and the shipped MOSS set's ELFs are not rebuilt (`export_flex_kernels.py --edits-only`). Single-op
test (2026-12-20, Strix Halo): `make_test.py --op qk_moss --moss-ref` (1024 rows, two references of 20 x 12 after 544
padding rows): q / k rel_fro 2.509e-3 / 2.502e-3 (bf16 floor 1.659e-3), row cos min 0.999996, 0.82 ms.

## Not done

- VAE ops (GroupNorm stats/apply+SiLU, upsample, to-RGB8) come with `dit_conv`.

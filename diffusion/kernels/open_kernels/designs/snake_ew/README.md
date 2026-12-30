# snake_ew: the elementwise ops of a Snake conv decoder

This is one xclbin for ACE Music V1's spectral decoder (`open_kernels\acemusic_pipeline.py`).
Each op is an instruction stream over it, selected by runtime loop counts. The kernels are in
`snake.cc`; the design and the spec are documented in `snake_ew.py`.

| op | does | reads | writes |
|---|---|---|---|
| `snake` | `x + sin(alpha x)^2 / beta` | A, the rows' constants (S) | Y (in place is fine) |
| `upsnake` | `Y = A + nearest(B)`, `Z = snake(Y)` | A, B, S | Y (in place), Z |
| `upadd` | `Y = A + nearest(B)` | A, B | Y (in place) |

`nearest(B)` is B on the source grid: `"up": [fr, fp]`, fr 1 to 4 rows and fp 1 or 2 pixels of
A for one of B. One stream does what ends an upsampling block (the convolution's output plus
the shortcut) and what the next block starts with (its snake), so the rows are read once.

## A constant for each row

The model's snake has an alpha and a beta for each frequency bin, not for each channel. The
planner's grids are therefore transposed: rows are the frequency bins and a row's pixels the
time steps, so that a whole element (4096 bf16 of one row) has one alpha and one beta. A record
of 32 bytes for each row (`snake_pack.row_records`) goes ahead of the data in the A stream, once
for each core; a column holds at most 128 rows (`SNK_ROWS`), 1024 rows of an image in all. The
sum alone (`upadd`) needs none and has no such limit.

## The sine

`t = x alpha / pi` is reduced to `r` in [-1/2, 1/2] by adding 192 and taking the bf16 of the
sum: a bf16 between 128 and 256 has an ulp of 1. So `|x alpha / pi|` must stay under 64 (the
model reaches 8.2). `sin(pi r)` is an odd polynomial of degree 7 (6e-7), with the root of
1 / beta folded into its coefficients (beta must be positive). Every product takes its operands
in two bf16 terms, so `sin` is good to 2^-13 and Y is as good as its bf16: the error to float64
is 1.62e-3 to 1.66e-3 where the rounding of the exact result alone is 1.61e-3 to 1.66e-3.

One loop over the elements does not pipeline (too many values for the registers). Five loops
over 16 vectors do: 63 cycles for 32 values, and two cores a column keep up with the DDR.

## Topology

vae_ew's: 16 cores, 2 per column; per column A and B are split between the pair and Y and Z
joined; the unit is an element of 4096 bf16, always whole pixels of one row (so C divides 4096
and W C is a multiple of 8192). Column c takes the rows [c H / 8, (c + 1) H / 8).

For an upsampled sum a column's rows come fr apart (0, fr, 2 fr .. then 1, fr + 1 ..): B's rows
are then read in order, once for each of the fr passes. With fp 2 an element of B is half used:
the read overlaps the next one.

## Files

- `snake_ew.py`: the design and its spec.
- `snake.cc`: the kernels.
- `snake_pack.py`: the rows' records, used by the test, the planner and (in C++) the engine.
- `make_test.py`: spec -> build -> run -> check against float64 (`--op snake|upsnake|upadd`).

```
python make_test.py --op upsnake --C 256 --H 64 --W 512 --up 2 1 --out <t>
SE_SPEC=<spec.json> python ../../build_design.py snake_ew.py <b>
python make_test.py --op upsnake --C 256 --H 64 --W 512 --up 2 1 --out <t> --build <b>
```

## Results (2026-12-25, Ryzen AI Max+ 395)

The sums are exact (the bf16 of the exact sum, bit for bit), the snakes as above.

| op | shape (H x W, C) | time |
|---|---|---:|
| `snake` | 64 x 512, 128 | 0.50 ms |
| `upsnake`, 2 x 1 | 64 x 512, 256 | 1.11 ms |
| `upsnake`, 1 x 1 | 32 x 512, 512 | 1.12 ms |
| `upadd`, 2 x 1 | 128 x 512, 128 | 0.89 ms |

## Traps

- **The tiles name their allocation** (`allocation_scheme="basic-sequential"`). A composed ELF
  (`compose_elf.py`) is built without the design's own aiecc flags, and the default scheme puts
  the 8 KB buffers in banks of 16 KB with holes between them: the largest free piece is then
  smaller than the kernel's tables and the link fails (`section '.bss' will not fit`).
- **Peano gives up a loop whose pointers may meet.** The five loops are separate functions with
  external linkage, or the compiler sees that the last Horner step writes where it reads.

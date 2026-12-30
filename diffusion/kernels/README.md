# Image kernels

The sources of the NPU kernels that run the image models (FLUX.2 [klein] 4B, Z-Image Turbo, Anima Turbo, FLUX.3 [klein], Krea 2 Turbo, MOSS-Image Turbo, Qwen Image 2.1 Turbo, Ideogram 4.6 Turbo and MiniMax-H3-Image), the music models (ACE-Step 1.5 turbo and XL turbo) and the video models (LTX-2.5, MiniMax-H3-Video), and the scripts that build them. They are a fork of the image kernels of [OpenFlowLM-Next](https://github.com/Atomic-Germ/OpenFlowLM-Next) at commit `4fabaf3bb1250f11f134b7e34e536f90e1056d3e` (MIT, `open_kernels\LICENSE`; `open_kernels\PROVENANCE.md` and `..\THIRD-PARTY-NOTICES.txt` name what the designs derive from). The folders keep upstream's layout so a file can be compared with its original.

Only what the image models need was copied:

| Path | Contents |
|---|---|
| `open_kernels\designs\dit_gemm`, `dit_fa`, `dit_ew`, `dit_conv`, `vae_ew` | the kernel designs: matrix multiply, attention, element-wise ops, convolution |
| `open_kernels\klein_pipeline.py` | the planner: every op of an image, its kernel and its buffers |
| `open_kernels\zimage_pipeline.py` | the planner of Z-Image Turbo, on the same kernel designs (`dit_ew` built with `EW_EL=3840`, `EW_ROPE=zimage`) |
| `open_kernels\anima_pipeline.py` | Anima Turbo (Cosmos-Predict2 2B): cross attention to a context the CPU computes, its own VAE (`EW_ROPE=anima`) |
| `open_kernels\flux3_pipeline.py` | FLUX.3 [klein]: klein's single block in every block, Qwen3-VL's language model as the text encoder (`EW_ROPE=flux3`, `dit_fa` with a key gap) |
| `open_kernels\moss_pipeline.py` | MOSS-Image (with its 4-step LoRA merged): 42 single-stream blocks with a shared modulation, its RoPE (`EW_ROPE=moss`), the situ FFN activation as `dit_gemm`'s epilogue (`DG_EPI=situ`); the text encoder is the CPU's |
| `open_kernels\krea2_pipeline.py` | Krea 2 Turbo: hidden 6144 as two `dit_ew` elements, grouped-query attention, FLUX.3's text encoder and a text fusion whose layerwise attention is a host action (`EW_ROPE=krea`) |
| `open_kernels\qwen21_pipeline.py`, `qwen21_vae.py` | Qwen Image 2.1 Turbo: Qwen3-VL-8B's language model as the text encoder, the text's pass through the 32 blocks once per image (block-causal attention: the steps read its cached keys and values), its RoPE (`EW_ROPE=qwen21`, `EW_EL=4096`), sizes in multiples of 32; its own VAE (Wan 2.2 style, 16x, `vae_ew`'s wide build) |
| `open_kernels\ideogram_pipeline.py` | Ideogram 4.6 with TurboTime: 34 single-stream blocks at 4608 = 18 heads of 256 (`dit_fa` at head dim 256, `DF_DFULL=256`), a row as two `dit_ew` elements of 2304 (`EW_ROPE=ideogram`), its size-aware logit-normal sigmas; the text path is the CPU's; FLUX.2's VAE with Ideogram's BatchNorm statistics |
| `open_kernels\h3_pipeline.py` | MiniMax-H3-Image (WaveCut's pruned transformer): 50 single-stream blocks at 5376 = 56 heads of 128 (a row as two `dit_ew` elements of 2688, `EW_ROPE=h3`, its partial 3-axis RoPE from a per-request table the engine writes), tokens of 32 px, its 6-step distilled grid with an output head per step; the text path (Qwen3-VL-4B with ClipProj) and the VAE (a ViT) are the CPU's |
| `open_kernels\ltx25_pipeline.py` | LTX-2.5 distilled (video): the 48 blocks' video stream at 4096 = 32 heads of 128 (a row as two `dit_ew` elements of 2048, `EW_ROPE=ltx`: gated heads, q / k norms across heads with their biases, a per-token RoPE table the engine writes, the text's keys and values made again each step from the CPU's context), its fixed 8-sigma grid; the text path (Gemma 4 and the connectors) and the video decoder are the CPU's |
| `open_kernels\h3v_pipeline.py` | MiniMax-H3-Video (multimodalart's pruned transformer with a turbo LoRA merged): H3-Image's 50 blocks over [text 1024 \| audio segment \| video] rows with three modulations per block (`EW_ROPE=h3v`: H3's ops and a RoPE over the three row ranges from a per-request element), presets per frame count (the audio segment and the attention's key gap are built in), its 4-step grid for video and audio; the text path and the video decoder are the CPU's |
| `open_kernels\acestep_pipeline.py`, `acestep_xl_pipeline.py` | ACE-Step 1.5 turbo and XL turbo (the same plan at XL's sizes: hidden 2560 in rows of 3072, 32 query heads, `EW_EL=2560`) (music): 24 blocks at 2048 over a song's tokens (two latent frames each), self attention with a key window of 128 on every other block (`dit_fa`'s `DF_WIN`), cross attention to the condition the CPU computes (`EW_ROPE=acestep`); no VAE on the NPU (the audio decoder is the CPU's) |
| `open_kernels\yue2_pipeline.py` | YuE2 3B's acoustic flow, the NAR (music): 28 bidirectional Qwen3 layers at 2048 (ACE-Step's block sizes, `EW_ROPE=acestep`) over a song's frames, the attention's keys and values [the language model's context \| the rows] in a buffer a layer that the host fills once per song (`dit_fa`'s `lk`: `2 M + 1536` key rows), the rows' views shifted by the context's length; the language model, the projections and the VAE are the CPU's |
| `open_kernels\vae_decoder.py`, `vae_encoder.py` | the plans of the VAE |
| `open_kernels\h3v_vae_pipeline.py` | MiniMax-H3-Video's video decoder blocks on the NPU, the optional VAE configuration of its kernel set |
| `open_kernels\esrgan_pipeline.py`, `export_esrgan_kernels.py` | the image upscaler (RRDBNet: ESRGAN, Real-ESRGAN): its tiles' buffers, programs and streams on `dit_conv` (with its fp32 C tiles of 32 channels, `"f32"`, its `"act"` epilogue and `"px_stride"` views) and `vae_ew` (with `axpy`), the weight packing the shim mirrors, and the build of its kernel set `ESRGAN-NPU2` (see "Image upscaling" in the README of the shim) |
| `open_kernels\flex_plan.py` | what the token-bucket planners share: the plan recorder, the schedule format, the VAE configuration, head slots and values, shared numerics, the `__main__` diagnostics |
| `open_kernels\export_dit_kernels.py`, `compose_elf.py`, `build_design.py` | build of the kernel sets of the square sizes, one ELF per size |
| `open_kernels\export_flex_kernels.py` | build of the token buckets, for images of any size |
| `open_kernels\snapshot_check.py` | the planners against built kernel sets and against a digest of themselves (no build, no checkpoint) |
| `open_kernels\lora_maps\` | each family's `lora_map.json` (`utilities\dit-chain\lora_map.py`), shipped with its kernel set |
| `utilities\dit-chain\` | the exporters that pack a model directory (bundle) from a checkpoint (see its README) |
| `npu_offload\gemm_rtp` | helpers of the exporters |

A planner (`<family>_pipeline.py`) holds what is the model's own: its constants, numerics (bit-matched to the reference pipeline and mirrored in `diffusion\<family>.hpp`), weight builders (`dit_weight_specs`) and the op sequence of a bucket (`plan()`), its streams and its `schedule()`. What every planner needs the same way is in `flex_plan.py`; a family keeps its own copy only where its numbers or rules differ on purpose. Each planner's `DEFAULT_BUCKETS` (and `DEFAULT_EDITS`) is the list its shipped kernel set and model directories are built for.

## Changed from upstream

Upstream compiles every kernel for one square size, so a model runs the sizes it was built for and nothing else. The changes make the size a runtime parameter:

- **Token buckets** (`export_flex_kernels.py`, `klein_pipeline.plan(tokens=...)`): the transformer only depends on the number of image tokens, so its kernels are built per bucket of tokens (multiples of 512) instead of per size. An image runs in the smallest bucket that holds it; the rows past the image are padding that the attention masks out (`dit_fa`'s `valid_len`).
- **Runtime parameters as head kernels**: the grid width, the valid length and the tokens of the image are register writes in a stream's control code. The exporter builds each such stream twice with different values, finds the writes that differ, takes them out of the stream and makes one small kernel per value (`fa:vl<n>`, `ew:gw<n>`, `ew:ni<n>`). The engine runs the heads it needs in front of the op.
- **`dit_ew` rotary positions** (`ew.cc`): the reference of an edit started at `grid_w * grid_w`, which only holds for a square; it is now a parameter (`R_N_IMG`), and several references can follow the image, each of its size and one step further along the first axis. Positions run to 511 on each axis instead of 63.
- The VAE is not in a bucket: the engine runs the VAE of the 512 x 512 set over the image in overlapping tiles.
- **Model families**: `dit_ew` is built per family (`EW_ROPE`), with that family's rotary positions and row ops, since all of them do not fit in a core's program memory. `dit_fa` reads strided Q, K and V, runs grouped-query heads and can leave a range of keys out (`DF_GAP`: the padding rows between the image and the text). `dit_gemm`'s epilogue activation is per family too (`DG_EPI`): SwiGLU, or MOSS-Image's situ with `tanh` as polynomials (aie2p's own is 1-3% off).

## Build

A model runs from two folders made for each other: its **kernel set** (built here, hours per family, no checkpoint needed) and its **model directory** or bundle (packed from the published checkpoint by `utilities\dit-chain`, no NPU needed). Both carry a layout hash of the bucket list and stream specs, and the engine refuses a pair that does not match, so both must be built from the same bucket list: the planner's `DEFAULT_BUCKETS`, which both exporters take by default.

### Environment

- Windows. An AMD XDNA2 NPU is not needed to build (only to run).
- mlir-aie 1.4.2 with llvm-aie (Peano), installed in `C:\dev\mlir-aie` with its Python virtual environment `C:\dev\mlir-aie\ironenv` (Python 3.13; upstream's `docs/BUILD.md`), and XRT in `C:\Xilinx\XRT`. `. C:\dev\mlir-aie\iron_env.ps1` (written by mlir-aie's `utils/iron_setup.py`) activates the environment and puts `aiecc`, `aiebu-asm`, Peano and XRT on the path: every kernel build runs in it. The builds run on Windows; the WSL statements in upstream's files do not apply here.
- Python packages: `numpy` and `ml_dtypes` for the planners and every exporter (both are in `ironenv`, which is enough to plan, run `snapshot_check.py` and build kernels); the text-path exporters (`export_*_text.py`, `generate.py`) also need `tokenizers`, `export_bundle.py` needs `huggingface_hub` for `--gguf-repo` and a checkpoint without `transformer\config.json`, `export_ltx25_text.py` uses `torch` when it is there. There is no requirements file, and which Python the text exporters were run with is not recorded (`ironenv` has neither `tokenizers` nor `huggingface_hub`).
- Working directory: `diffusion\kernels` (the commands below are relative to it; the scripts find their modules from their own location).
- Disk: the build folder of a family holds every stream's build (about 1 GB each for Z-Image's and LTX-2.5's on this machine).

### Kernel sets

```
. C:\dev\mlir-aie\iron_env.ps1
python open_kernels\export_flex_kernels.py --family <family> --out <build folder> [--jobs 3]
```

or `..\..\build-kernels.ps1 -Family <family> -Out <build folder>`, which runs the same until it completes: a stream's compile fails now and then with `llc: error: invalid argument`, and the exporter keeps what it built, so a run again continues. `--buckets` and `--edits` default to the family's shipped lists (the planner's `DEFAULT_BUCKETS` / `DEFAULT_EDITS`):

| Family (`--family`) | Buckets | Edits | VAE configuration |
|---|---|---|---|
| `FLUX.2-klein-4B-NPU2` | 1024 to 32768, every 512 (`export_flex_kernels.KLEIN_BUCKETS`; an image has 8192 tokens at most, `KLEIN_IMAGE_TOKENS`, the larger buckets hold an edit's references) | in its square sets | its square sets' |
| `Z-Image-Turbo-NPU2`, `Anima-Turbo-NPU2`, `Krea-2-Turbo-NPU2`, `Qwen-Image-2.1-Turbo-NPU2` | 1024, 1536, 2048, 2560, 3072, 3584, 4096 | | `flex_vae512.elf` |
| `MOSS-Image-Turbo-NPU2` | 1024 to 4096, every 512 | 1024 to 8192, every 512 (reference rows; image rows as many, up to 4096: `moss_pipeline.edit_rows`); `--edits-only --base-set <set>` adds them to a built set | `flex_vae512.elf` |
| `FLUX.3-image-klein-NPU2` | 1024 to 4096, every 512 | 1024 to 16384, every 512 (reference rows; image rows as many, up to 4096: `flux3_pipeline.edit_rows`) | `flex_vae512.elf` |
| `Ideogram-4.6-TurboTime-NPU2` | 1024 to 4096, every 512 | 1024 to 4096, every 512 | `flex_vae512.elf` |
| `MiniMax-H3-Image-NPU2` | 1024 to 4096, every 512 (tokens of 32 px: 4096 is 4 MP) | | none (the CPU decodes) |
| `ACE-Step-1.5-Turbo-NPU2`, `ACE-Step-1.5-XL-Turbo-NPU2` | 512 to 4096, every 512 (a song's tokens, 12.5 a second: 4096 is 327 s) | | none |
| `YuE2-NPU2` | 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192 (a song's NAR rows, 25 a second: 8192 is 327 s; `2 M + 1536` keys each) | | none |
| `LTX-2.5-Distilled-NPU2` | 1024, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 16384 (latent tokens of 32 px x 8 frames) | | none |
| `MiniMax-H3-Video-NPU2` | 3584, 7168, 9728, 14848 (the presets' joint rows, `h3v_pipeline.PRESETS`) | | `flex_vae256.elf`, optional (the decoder's blocks) |

A family's kernel set is `flex_kernels.json` and the `flex_t*.elf`, `flex_e*.elf`, `flex_vae*.elf` and `schedule_*.json` files it names. There is no install step for these sets: copy exactly those files from the build folder into the kernel set folder (`..\..\run\xclbins\<family>\open_kernels`, which `pack-kernels.ps1` packs into the library by default; to try a set without rebuilding the library, put it in `open_kernels\` of the model folder), and nothing else the build folder holds (the gemm set's `final.xclbin`, `insts_*.bin`, `dit_kernels.json`, `toolchain.json`, `build-kernels.ps1`'s `export-*.log`, ELFs of earlier bucket lists). For klein, these files go beside its square sets' `diffusion_kernels.json`; its square sizes are built by `export_dit_kernels.py` (see "Image generation" in the README of the shim).

`pack-kernels.ps1 [-Kernels <kernel set folder> [...]]` (in the repository root, run by `build-shim.ps1`) packs kernel sets as `build\kernels.zip`, each under `<family>/`, with the family's `lora_maps\<family>.json` as `lora_map.json`, and `diffusion\THIRD-PARTY-NOTICES.txt` once at the root; `inject.cmake` builds the zip into `StrixFlow.dll` as a resource. It packs every top-level file of a folder, so point it at kernel set folders, not build folders. Signing the library covers the ELFs inside it.

### Model directories

The exporters are in `utilities\dit-chain`; each writes its entries into `bundle.json` through `bundle_io.update_bundle`, so the exporters of one model directory can run in any order and again (the bucket exporter first is the usual order: the others add to its directory). `--buckets` defaults to the planner's `DEFAULT_BUCKETS`. The inputs are the published checkpoints in diffusers layout unless noted; every script's docstring lists its arguments and what it writes.

| Model | Exporters, in the usual order |
|---|---|
| FLUX.2 [klein] 4B | `export_bundle.py --checkpoint <snapshot> --resolutions 512,1024 --edits 512,1024 --out <dir>`; `export_vae_encoder.py --model klein` |
| Z-Image Turbo | `export_zimage_bundle.py --checkpoint <snapshot> --text-encoder <Qwen3-4B> --out <dir>`; `export_vae_encoder.py --model zimage` |
| Anima Turbo | `export_anima_bundle.py --checkpoint <split_files> --out <dir>`; `export_anima_text.py --checkpoint <split_files> --bundle <dir> --qwen-tokenizer <..> --t5-tokenizer <..>`; `export_vae_encoder.py --model anima` |
| FLUX.3 [klein] | `export_flux3_bundle.py --checkpoint <folders> --out <dir>`; then `export_flux3_bundle.py ... --out <dir> --edits 1024,1536,2048` (the edit files; the kernel set's schedules of the edit configurations are the ones the engine runs, so a directory need not list every configuration, into the same directory); `export_vae_encoder.py --model flux3` |
| Krea 2 Turbo | `export_krea2_bundle.py --checkpoint <folders> --out <dir>`; `export_vae_encoder.py --model krea2` |
| MOSS-Image Turbo | `export_moss_bundle.py --checkpoint <SFT> --lora <4-step LoRA folder> --vae <FLUX.2 klein vae> --out <dir>`; `export_moss_text.py --checkpoint <SFT> --bundle <dir>`; `export_vae_encoder.py --model moss` |
| Qwen Image 2.1 Turbo | `export_qwen21_bundle.py --checkpoint <folders> --out <dir>`; `export_vae_encoder.py --model qwen21` |
| Ideogram 4.6 Turbo | `export_ideogram_bundle.py --checkpoint <..> --vae <..> --out <dir>`; `export_ideogram_text.py --text-encoder <..> --tokenizer <..> --dit <..> --bundle <dir>`; `export_ideogram_bundle.py ... --out <dir> --edits 1024,2048,3072`; `export_vae_encoder.py --model ideogram` |
| MiniMax-H3-Image | `export_h3_bundle.py --checkpoint <transformer> --configs <..> --out <dir>`; `export_h3_text.py --text-encoder <..> --clipproj <..> --dit <..> --bundle <dir>`; `export_h3_vae.py --vae <..> --bundle <dir>`; `export_vae_encoder.py --model h3` |
| ACE-Step 1.5 turbo / XL turbo | `export_acestep_bundle.py --checkpoint <..> --text-encoder <Qwen3-Embedding-0.6B> --out <dir>`; `export_acestep_text.py --text-encoder <..> --checkpoint <..> --bundle <dir>`; `export_oobleck.py --vae <..> --bundle <dir>` |
| LTX-2.5 | `export_ltx25_bundle.py --checkpoint <transformer> --configs <..> --out <dir>`; `export_ltx25_text.py --checkpoint <..> --bundle <dir>`; `export_ltx25_vae.py --vae <..> --bundle <dir>` |
| MiniMax-H3-Video | `export_h3v_bundle.py --out <dir> --lora <turbo LoRA>`; `export_h3_text.py --lm-from <the H3-Image bundle> --dit <..> --bundle <dir> --max-tokens 1024 --lora <..>`; `export_h3v_vae.py --bundle <dir>`; optionally `export_h3v_vae_npu.py --bundle <dir>` |

`export_vae_encoder.py` also takes `--vae <the model's VAE folder or file> --bundle <dir>` (the encoder is what image to image, inpainting and edits need). A base (not distilled) checkpoint of a family runs on the same kernel set: the same exporter with `--default-steps` / `--guidance` / `--negative`, and `--link-from <the turbo directory>` to hard-link the files both share. `lora_map.py --family <family> --shapes <checkpoint or its headers> --out open_kernels\lora_maps\<family>.json` writes a family's LoRA map; run it again after a planner changes how it packs a weight. Not established from the code: which exact checkpoint revisions the shipped directories were packed from, and what writes `preview.json` (nothing in this tree does).

### Checking a change: snapshot_check

```
python -I -B open_kernels\snapshot_check.py ..\..\run\xclbins [--record <digest.json>] [--compare <digest.json>]
```

For every built kernel set (a folder with `flex_kernels.json`, or a folder of them such as the runtime's `xclbins`) the planner rebuilds every bucket's and edit's schedule and the layout hash, and both must equal the set's, byte for byte. `--record` before a planner change and `--compare` after it also check what the planners export beyond the shipped files (schedules at other step counts, streams, head slots and values, the VAE plan, parameter tables, weight shapes, sigmas, module constants). It runs in seconds in `ironenv`. It does not cover the model directories (`bundle.json`, packed weights, init files), the weight builders beyond their shapes, or anything that needs a checkpoint.

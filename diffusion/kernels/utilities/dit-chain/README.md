# dit-chain: the model directory exporters

The scripts that pack a model directory (a bundle: `bundle.json`, the schedules, the packed weights and the CPU
paths' files) from a published checkpoint, for the engine in `diffusion\engine\engine.cpp`. `diffusion\kernels\README.md`
has the environment and the per-model recipe; this file says what each script is.

- `safetensors_np.py`: reads (bf16) weights straight from a model's safetensors with numpy only; every exporter
  reads its checkpoint with it.
- `generate.py`: FLUX.2 [klein] 4B, prompt to PNG through the pyxrt host, every op on the NPU (the first test of
  the whole chain). Its run paths import `chain_test_vae` / `chain_test_vae_enc` and `open_kernels\harness\npu_host`,
  which are not in this repository, so only its packing (`ensure_packed`, used by `export_bundle.py`) works from a
  fresh clone.
- `export_bundle.py`: FLUX.2 [klein] 4B's model directory (square sizes and edits, `klein_pipeline`).
- `export_zimage_bundle.py`: the same for Z-Image Turbo, from
  `open_kernels/zimage_pipeline.py`'s schedules (token buckets and the VAE's own
  configuration).
- `export_anima_bundle.py`, `export_flux3_bundle.py`, `export_krea2_bundle.py`: the same for
  Anima Turbo, FLUX.3 [klein] and Krea 2 Turbo. `export_anima_text.py` writes Anima's text
  encoder (`text_encoder.bin`), which runs on the CPU.
- `export_moss_bundle.py`, `export_moss_text.py`: MOSS-Image with its 4-step LoRA merged (in float32,
  before packing) and its CPU text path's weights (`text_encoder.bin`, the GEMM weights pre-packed).
- `export_qwen21_bundle.py`: Qwen Image 2.1 Turbo, its text encoder (Qwen3-VL-8B's language model,
  `text_embeddings.bin`) on the NPU and its own VAE (`qwen21_vae.write_bundle_files`).
- `export_ideogram_bundle.py`, `export_ideogram_text.py`: Ideogram 4.6 with TurboTime (ComfyUI's
  single file) with FLUX.2's VAE and Ideogram's own BatchNorm statistics, and its CPU text path
  (13 tapped layers of Qwen3-VL-8B and the model's projection, `text_encoder.bin`).
- `export_acestep_bundle.py`, `export_acestep_text.py`, `export_oobleck.py`: ACE-Step 1.5 turbo and XL turbo
  (music): the DiT for the NPU (XL turbo from its diffusers transformer folder, the planner chosen by the hidden
  size), its CPU condition path (Qwen3-Embedding-0.6B, the lyric and timbre encoders, `text_encoder.bin`,
  `silence_latent.bin`; XL turbo's from its diffusers condition_encoder folder) and its CPU audio decoder
  (`vae_decoder.bin`, the same for both).
- `export_ltx25_bundle.py`, `export_ltx25_text.py`, `export_ltx25_vae.py`: LTX-2.5 distilled (the diffusers
  folders): the DiT's video stream for the NPU, packed one shard at a time so the shards can be deleted as they are
  done; the text path for the CPU (Gemma 4 12B and the connectors, `text_encoder.bin`, streamed per prompt); the conv VAE's
  decoder for the CPU (`vae_decoder.bin`).
- `export_h3v_bundle.py`, `export_h3v_vae.py`: MiniMax-H3-Video (multimodalart's pruned transformer and MiniMax's
  video VAE decoder, both read from the Hub by range requests, so the checkpoints never sit on the disk): the DiT for
  the NPU with the turbo LoRA merged in float32 before packing, and the ViT video decoder for the CPU. Its text path is
  `export_h3_text.py --lm-from <H3-Image bundle> --dit hf://...` (the video model's own refiner, `--lora` for the
  turbo's refiner part; Qwen's layers read from H3-Image's `text_encoder.bin`). `export_h3v_vae_npu.py --bundle <dir>` then
  adds the decoder's 36 blocks for the NPU (optional: `vae_decoder_npu.bin`, packed from `vae_decoder.bin` in a minute, its
  parameters and `schedule_vae256.json`, bundle.json's `"vae"`): with them and a kernel set that has the decoder's
  configuration (`flex_vae256.elf`, `open_kernels/h3v_vae_pipeline.py`) a clip decodes about twice as fast;
  without either the decoder runs on the CPU as before.
- `export_h3_bundle.py`: MiniMax-H3-Image (WaveCut's pruned transformer, the configs of MiniMax's own
  repository): the DiT for the NPU, its six output heads back to back as one weight (`w:pdd`, a step
  reads its own at a fixed stride) and the MOD and DT of the 6-step grid. Run `export_h3_text.py` and
  `export_h3_vae.py` into the same folder.
- `export_h3_text.py`: MiniMax-H3-Image's CPU text path with ClipProj (Qwen3-VL-4B layers 0-23, the
  projection in `text_projection.bin`, the transformer's context_embedder and token refiner, `text_encoder.bin`);
  `--clipproj-only` swaps the projection (e.g. a `-mlp` file) without rewriting `text_encoder.bin`.
- `export_h3_vae.py`: MiniMax-H3-Image's image decoder (a ViT in 256 px tiles) for the CPU (`vae_decoder.bin`).
- `export_vae_encoder.py`: every image model's VAE encoder for the CPU (`vae_encoder.bin`, the "vae_encoder"
  entry; `diffusion/image/vae_encoder.hpp` runs it): a picture to its LAT values, for image to image and edits.
- `lora_map.py`: a family's `lora_map.json`, where the engine merges each module of an adapter and the biases that ride on a ones row (`diffusion\engine\lora.hpp`), read off
  the planner's `dit_weight_specs` by tracing them with probe tensors (the checkpoint's shapes, from the checkpoint or its
  headers); the maps are in `open_kernels\lora_maps` and `pack-kernels.ps1` ships them with the kernel sets. Run it
  again after a planner changes how it packs a weight.
- `pack_map.py`: a family's `pack_map.json`, how the engine packs a user's transformer checkpoint (safetensors or GGUF) into the
  bundle's `transformer.bin`, `transformer_host.bin` and `params.bin` (`diffusion\engine\transformer_pack.hpp`), read off the
  planner by tracing `dit_weight_specs` and `fill_params` with probe tensors and checked against them on random tensors bit
  for bit; the maps are in `open_kernels\pack_maps` and `pack-kernels.ps1` ships them with the kernel sets. A family is
  added in its `FAMILIES` (planner, host tensors, the other layouts' names, the tensors that tell it).
- `bundle_io.py`: what the exporters write the same way. Every exporter writes `bundle.json` through
  `update_bundle`: its entries replace theirs where they stand and every other exporter's entries stay, so the
  exporters of one model directory run in any order and again. Also the weights files (`WeightsFile`, `Progress`
  for the exports that run in parts), `transformer_host.bin`, the VAE configuration's files, the schedules, `config.json` and
  `text_embeddings.bin` (`write_embed`). Importing it puts `open_kernels` and this folder on the path, so an exporter imports
  its planner and `safetensors_np` directly. After a change to a planner or an exporter, run
  `open_kernels/snapshot_check.py` against the built kernel sets (`diffusion\kernels\README.md`).

## History: FLUX.2 [klein] on the NPU (2026-09)

The results below were measured when klein first ran on the NPU, with block-level chain tests (`chain_test*.py`)
and reference captures (`utilities/dit-ref`) that are not in this repository; they are kept for the decisions they
record. The commands that produced them are left out.

### DiT blocks (2026-09-26)

DiT blocks. Metric: rel_fro of the block's update (output − input), which the residual
would otherwise hide. The gate is the plan's: the NPU no further from diffusers than
1.25× the CPU emulation of its own arithmetic (`capture_goldens.py`'s `npu_*`).

| block | NPU vs emulation | NPU vs diffusers | emulation vs diffusers | bf16 output floor |
|---|---:|---:|---:|---:|
| double 0, 512² | 9.1e-3 | 9.8e-3 | 9.4e-3 | 2.6e-3 |
| single 0, 512² | 3.2e-2 | 3.6e-2 | 3.4e-2 | 2.0e-2 |
| single 10, 512² | 3.3e-2 | 3.6e-2 | 3.3e-2 | 1.9e-2 |
| double 0, 1024² | 1.1e-2 | 1.4e-2 | — | 2.6e-3 |
| single 0, 1024² | 3.4e-2 | 3.9e-2 | — | 1.6e-2 |
| single 10, 1024² | 2.9e-2 | 3.5e-2 | — | 1.6e-2 |

All PASS. Single blocks sit near 3e-2 because rounding the output to bf16 alone costs
~2e-2 of the update (the residual is large next to it), paid by both sides. 17
dispatches per double block, 6 per single. The SwiGLU epilogue reproduces dit_ew's
SwiGLU bit for bit (512² results identical before and after Phase 3).

Text encoder, 29 real tokens, 217 dispatches: real-token rows 5.9-7.3e-3 from the
emulation of the NPU arithmetic (emulation vs bf16: 1.2e-2); the zero-padded hidden
columns stay exactly 0 through 27 layers. PASS.

### The text encoder's padding rows

The prompt is right-padded to 512 and the DiT attends to all 512 rows, so the 483
padding rows' hidden states matter. They are hypersensitive to bfp16: 0.4-0.9 rel_fro on
the NPU against bf16, 0.2-0.7 in the emulation. Image study (`klein_quant_study.py`,
512², DiT in bf16, LPIPS vs bf16; noise floor 0.013):

| text encoder | LPIPS mean / max |
|---|---|
| NPU arithmetic, all rows | 0.092 / 0.24 |
| NPU real rows, bf16 padding rows | **0.017** / 0.039 |
| bf16 real rows, NPU padding rows | 0.086 / 0.21 |
| NPU arithmetic + power-of-two q/k smoothing | 0.085 / 0.13 |
| **plain fp32 text encoder** (no NPU arithmetic) | **0.053** / 0.084 |

The drift is entirely the padding rows, and it is not specific to the NPU: the padding
rows are chaotic under any numerical change -- a more accurate fp32 text encoder already
moves the images 0.053 from the bf16 run. The NPU's 0.09 is <2x that, so the bf16 pad
rows are not a target worth chasing. It is drift, not breakage: the worst prompt ("A
storefront sign that reads OPEN LATE") renders "OPEN LATE" where bf16 rendered only
"OPEN". **Decision: the text encoder runs on the NPU's normal arithmetic.**

Where the pad-row error comes from (layer 9, attention only): bfp16 Q/K dominate —
Qwen3's k_norm weights have outliers (layer 0: max 44 vs median 2). Balancing q/k per
RoPE pair by powers of two in the norm weights (exact, free) cuts real-row attention error
40x and pad-row error ~2x, but at image level it only reshuffles which prompts drift
(mean 0.092 -> 0.085), so it is not used.

### The VAE decoder (2026-09-26)

The chain test covers 8 prompts' latents and compares against diffusers' fp32 decode of
the same bf16 latents. At 512², every op runs on the NPU:

| stage (prompt 0) | rel_fro |
|---|---:|
| conv_in | 1.1e-2 |
| mid block | 5.4e-2 |
| up0 / up1 / up2 | 3.9e-2 / 4.4e-2 / 3.5e-2 |
| up3 | 1.8e-2 |
| conv_out | 1.8e-2 |

The images score PSNR 45.1 dB mean (min 43.8) and **LPIPS 0.0014 mean, 0.0017 max**,
10× under the DiT's noise floor. PASS.

The CPU emulation of the NPU arithmetic alone was 0.0002. The rest is the rank-128
attention (0.0004 alone) and the tanh-based SiLU.

A decode takes **~476 ms**:

| kernel set | time |
|---|---:|
| convs | 298 ms |
| vae_ew | 145 ms |
| 1×1 convs | 21 ms |
| attention (gemm + fa) | 10 ms |

Those times include the 71 kernel-set switches, which cost ~2.4 ms each (~170 ms). The
compute itself is ~300 ms. In the profile (`--profile`), 71 of the 102 ops run right after
a switch.

At 1024² (2 prompts, `goldens_vae_1024`) it also passes. The stages are within 1.2-6.2e-2,
the images score PSNR 44.3 dB and **LPIPS 0.0029 mean, 0.0032 max**, and a decode takes
**1.28-1.33 s**:

| kernel set | time |
|---|---:|
| convs | 0.81 s |
| vae_ew | 0.35 s |
| attention | 62 ms |
| 1×1 | 53 ms |

The largest ops are the upsample convs of up1 and up2 (101 and 86 ms) and the attention
(62 ms). The first decode after the sets are loaded takes 6.2 s (1.4 s at 512²): context
and instruction first-use. An engine warms up at load.

**Fixed 2026-09-27: the image's edge pixels.** Up blocks 2 and 3 narrow their channels
(512 → 256, 256 → 128) in their first resnet, and that resnet's GroupNorm output shared
a buffer with the narrower layout.
- Producers write the interior only, so each layout's interior landed on the other's
  zero border. The convs then read it as padding.
- The left, right and bottom edge pixels were off by 7-9 levels; the interior was ~1.
- Every decode depended on what the previous one left.

Now a zero-bordered buffer holds one channel count (`GI<i>`, `vae_decoder.plan`). Repeat
decodes are identical. At 512² the test gives PSNR **46.7 dB** and LPIPS **0.0011** (was
45.1 dB / 0.0014), and the late stages improved: up2 3.1e-2, up3 1.7e-2, conv_out
1.5e-2.

### The whole image (2026-09-27, generate.py)

The run takes 8 study prompts with the study's fixed noise (512²). LPIPS against the bf16
CPU run:

| | LPIPS mean / max |
|---|---|
| everything on the NPU | 0.107 / 0.191 |
| DiT + VAE on the NPU, bf16 text embeddings (`--ctx-ref`) | 0.044 / 0.092 |
| (CPU emulation of the DiT's linears + attention) | (0.029 / 0.081) |
| (CPU emulation of the text encoder alone) | (0.092 / 0.241) |

- The images are coherent, and the text prompts render legibly. The drift is what the
  studies predict.
- The extra DiT drift is the conditioning GEMMs: timestep MLP, modulation and embedders.
  They share dit_gemm's bf16-accumulator arithmetic, which the study left in bf16, and
  the modulation vectors come out 2-3% from diffusers'.
  - Injecting diffusers' exact vectors takes the 7 non-chaotic prompts from 0.038 to
    0.028.
- `generate.py` and the engine (upstream's `src/open_diffusion`, now `diffusion\engine\engine.cpp`) gave pixel-identical
  images for the same inputs.
- The DiT's final latents are deterministic run to run.

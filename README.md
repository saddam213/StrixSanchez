# StrixSanchez

Local AI on the NPU of AMD Ryzen AI processors.

This repository holds my NPU projects: software that runs AI models on the AMD XDNA2 NPU, with no GPU and no cloud.

---

## StrixFlow
Local AI on the NPU of AMD Ryzen AI processors: chat, speech recognition, image, music and video generation, all on the XDNA2 NPU with no GPU and no cloud.

It builds one library, `StrixFlow.dll`, with a plain C interface (`StrixFlow.h`) that any application can call.

## What it runs

| | Models |
|---|---|
| **Chat** | The language models of [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM), with images and audio in the conversation where the model takes them |
| **Speech** | Whisper and other speech recognition models, whole clips or live |
| **Images** | FLUX.2 [klein] 4B, FLUX.3 [klein], Z-Image, Anima, Krea 2, MOSS-Image, Qwen Image 2.1, Ideogram 4.6, MiniMax-H3-Image |
| **Music** | ACE-Step 1.5 and ACE-Step 1.5 XL: a song with lyrics from a description, up to about five minutes |
| **Video** | LTX-2.5 and MiniMax-H3-Video (pictures only for now, no sound) |

## What it can do

- **Any image size** in steps of 16 pixels, from 256 pixels a side up to about 2 megapixels (1 megapixel for some models).
- **Image editing** from reference images with FLUX.2 [klein], FLUX.3 [klein] and Ideogram 4.6.
- **Image to image, inpainting and outpainting**: start from a picture, or repaint only the part under a mask.
- **LoRA** for every image, music and video model, in the common file formats.
- **Guidance, negative prompts, samplers and schedulers** on the models that support them.
- **Previews** of an image while it is being made, and cancelling at any step.
- **A low memory mode** that loads each part of a model only while it is used.
- **Several models at once**: the NPU runs one job at a time, so applications that share it take turns automatically. A chat keeps answering while an image is made, only slower.

## How fast

FLUX.2 [klein] 4B on a Ryzen AI Max+ 395, 4 steps:

| Size | Time | Memory |
|---|---|---|
| 512 x 512 | 3.4 s | 10 GB |
| 1024 x 1024 | 10.8 s | 14 GB |
| 1920 x 1088 | 27 s | 12 GB |
| Edit at 1024 x 1024, one reference | 24 s | 17.5 GB |

The first image of a size takes a few seconds longer. The same seed gives the same image.

## What you need
- Windows 11.
- A processor with an AMD XDNA2 NPU (Ryzen AI 300 series or newer) and a current NPU driver.
- System memory for the model: the NPU uses system memory, not video memory. Small models run in 8 GB; the largest image and video models need 32 GB or more.


## What is in the repository

| Path | Contents |
|---|---|
| `StrixFlow.h`, `StrixFlow.cpp` | the C interface and its implementation |
| `diffusion\` | the engine for image, music and video models |
| `build-shim.ps1`, `inject.cmake` | the build |

## Credits and licences

StrixFlow stands on the work of others:

- **[FastFlowLM](https://github.com/FastFlowLM/FastFlowLM)** runs the language and speech models. It is not part of this repository and has its own licence terms.
- **[OpenFlowLM-Next](https://github.com/Atomic-Germ/OpenFlowLM-Next)** (MIT): the image engine and its NPU kernels in `diffusion\` are a fork of it. Ours adds any image size, edits from several references, previews, cancelling, LoRA, and the music and video models.
- **mlir-aie** and **llvm-aie** compile the kernels, and **miniz** reads the packed files.

Their licences are in `diffusion\LICENSE` and `diffusion\THIRD-PARTY-NOTICES.txt`, and must go wherever the library goes.

Each model has the licence of its authors. Check it before you use a model, above all commercially.
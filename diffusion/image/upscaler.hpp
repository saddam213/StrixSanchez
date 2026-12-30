// Image upscaling on the NPU: RRDBNet (ESRGAN, Real-ESRGAN and the many models trained on it) with 64 features and
// 32 growth channels, any number of blocks, x4 or x2, from its published file (GGUF as stable-diffusion.cpp's
// converter writes it, or safetensors; BasicSR's tensor names or old ESRGAN's model.N ones), on one kernel set for
// every such model (ESRGAN-NPU2: kernels/open_kernels/esrgan_pipeline.py and export_esrgan_kernels.py).
//
// The weights are read and packed for the kernels when the file is loaded (nothing is written to disk). An image runs
// in tiles of the kernel set's tile size (T x T input pixels) that overlap by twice the halo; each tile is the whole
// network on the NPU (conv_first, the blocks, the trunk and the upsampling tail: dit_conv and vae_ew streams replayed
// as one hardware context, like a diffusion configuration), and the tiles' outputs are blended with ramps in the
// overlaps, their outer halo / 2 pixels left out. A side of the image shorter than the tile is padded by reflection
// (only there does the result differ from the network run on the whole image, near those edges).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

constexpr const char* kUpscaleFamily = "ESRGAN-NPU2";
constexpr const char* kUpscaleFormat = "tensorstack-esrgan-kernels-v1";

// Whether `file` is an upscaler this engine runs: "" when it is, else why not (not a GGUF or safetensors file, not
// an RRDBNet, not 64 / 32, a scale or tensor type it does not run). Reads the file's header only.
std::string upscaler_problem(const std::filesystem::path& file);

// The kernel set of the upscaler: the folder kernels_dir if given, else the one built into the library. Null with
// *why when it cannot be used.
std::shared_ptr<const KernelStore> find_upscale_kernels(const std::string& kernels_dir, std::string* why);

class Upscaler {
public:
    struct Options {
        int tile = 0;           // a tile size of the kernel set; 0: its first
        int halo = -1;          // input pixels a tile reads past the part it gives, each side; -1: the kernel set's
    };
    // weights: the model's file. dev: the device to open the context on (null: device 0). Opens the NPU context, makes
    // its kernels and buffers and packs the weights: throws when the file or the kernel set cannot be used.
    Upscaler(const std::filesystem::path& weights, std::shared_ptr<const KernelStore> kernels,
             const flm_rt::device* dev = nullptr, Options options = {});
    ~Upscaler();
    Upscaler(const Upscaler&) = delete;
    Upscaler& operator=(const Upscaler&) = delete;

    int scale() const;          // 4 or 2
    int blocks() const;         // the RRDB blocks (23 for RealESRGAN x4plus, 6 for its anime 6B)
    int tile() const;
    int halo() const;
    // The largest side of an input, and whether width x height is one (both > 0, each side at most max_side(), the
    // output under 2^31 bytes): "" when it is.
    static int max_side();
    std::string size_problem(int width, int height) const;
    // The tiles an image of width x height runs in.
    int tiles(int width, int height) const;

    // rgb: height rows of width x 3 bytes (RGB8); out: (height x scale) rows of (width x scale) x 3 bytes.
    // progress(tiles done, tiles) is called before each tile with nothing in flight (where the caller may let another
    // process's call run) and once at the end; false stops the image (Cancelled is thrown).
    void upscale(const uint8_t* rgb, int width, int height, uint8_t* out,
                 const std::function<bool(int done, int total)>& progress = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace open_diffusion

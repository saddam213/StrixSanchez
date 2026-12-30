// ACE Music's decoder on the NPU (music_acemusic.cpp's NPU part; its flow transformer has a kernel set of its own,
// music_acemusic_dit_npu.hpp): the ACEMusic-NPU2 kernel set
// (kernels/open_kernels/acemusic_pipeline.py) runs the eight blocks of the spectral decoder over a tile of 128 latent
// frames, for the left side and the right one after the other. The bottleneck before the blocks and the inverse STFT are
// the CPU path's; the output convolution between the blocks and the STFT is computed here, on the CPU, from the rows as
// the device leaves them. The weights are the GGUF's, packed at the first load into the cache beside the file
// (npu_cache.hpp, decoder.bin).
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cpu_text.hpp"
#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace music::acemusicnpu {

constexpr const char* kKernelFamily = "ACEMusic-NPU2";              // the decoder's kernel set
constexpr const char* kDitKernelFamily = "ACEMusic-DiT-NPU2";       // the flow transformer's

// The kernel set of a family of the two: the folder's (kernels_dir; it holds one of them, the other is the library's then) or
// the library's; null with *why.
std::shared_ptr<const KernelStore> find_kernels(const char* family, const std::string& kernels_dir, std::string* why);

// The packed convolutions in the cache (packed at the first load).
struct Pack {
    std::filesystem::path dir;                    // decoder.bin
    double seconds = 0;                           // to pack, or to check the cache
    bool packed = false;                          // packed now (not found in the cache)
};
Pack ensure_pack(const gguf::File& g, const KernelStore& kernels);

// The decoder's blocks and output convolution. It takes the NPU lock itself, in turns of a block to a tile's side.
class Decoder {
public:
    static constexpr size_t kFrames = 128;        // a tile's latent frames

    Decoder(const gguf::File& g, const std::shared_ptr<const KernelStore>& kernels, const Pack& pack, const flm_rt::device* device,
            cpu_text::Pool& pool);
    ~Decoder();
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    // A tile from the bottleneck's output x [128 steps][8 bins][1024] (fp32) to its spectra: side(s, re, im) is called with
    // side s's real and imaginary parts [512 steps][2048 bins] once they are there. check is called between two turns, with
    // nothing in flight and the lock free; what it throws ends the tile (the next one is as good as any).
    using Side = std::function<void(size_t side, const std::vector<float>& re, const std::vector<float>& im)>;
    void run(const float* x, const std::function<void()>& check, const Side& side);

    // What the tiles so far took: the blocks on the device, the rows to it and from it, the output convolution.
    struct Times {
        double npu = 0, copies = 0, convolution = 0;
        size_t tiles = 0;
    };
    const Times& times() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace music::acemusicnpu
}  // namespace open_diffusion

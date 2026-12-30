// HeartMuLa on the NPU (music_heartmula.cpp's NPU part): the HeartMuLa-NPU2 kernel set
// (kernels/open_kernels/heartmula_pipeline.py) runs the two stacks of transformer blocks of the codec's flow, 24 at 1536
// and 6 at 3072, over the two sequences of a velocity estimate at once. The weights are the GGUF's, packed at the first
// load into the cache beside the file (npu_cache.hpp, flow.bin).
#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include "cpu_text.hpp"
#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace music::heartmulanpu {

constexpr const char* kKernelFamily = "HeartMuLa-NPU2";

// The kernel set: the folder's (kernels_dir) or the library's; null with *why.
std::shared_ptr<const KernelStore> find_kernels(const std::string& kernels_dir, std::string* why);

// The packed blocks in the cache (packed at the first load).
struct Pack {
    std::filesystem::path dir;                    // flow.bin
    double seconds = 0;                           // to pack, or to check the cache
    bool packed = false;                          // packed now (not found in the cache)
};
Pack ensure_pack(const gguf::File& g, const KernelStore& kernels);

// The flow's stacks of blocks on the NPU: 0 the blocks at 1536, 1 the blocks at 3072. It takes the NPU lock itself, for
// as long as the device works (a stack's run).
class Flow {
public:
    Flow(const gguf::File& g, const std::shared_ptr<const KernelStore>& kernels, const Pack& pack, const flm_rt::device* device,
         cpu_text::Pool& pool);
    ~Flow();
    Flow(const Flow&) = delete;
    Flow& operator=(const Flow&) = delete;

    // Whether the kernel set runs B sequences of T rows (up to two of 744: every estimate of the flow).
    bool fits(size_t B, size_t T) const;
    // A stack's blocks over the rows x [B T][width] (fp32, in place), T as fits() takes it; mod [6][width] is the
    // stack's modulation of the step (its AdaLN single, without the blocks' own tables). after (or null: a check's): the
    // blocks run one at a time and after(j, x) is called with the rows after block j.
    using After = std::function<void(size_t block, const float* x)>;
    void run(size_t stack, const float* mod, size_t B, float* x, const After& after = nullptr);

    size_t bytes() const;                         // the weights on the device
    std::array<double, 2> npu_seconds() const;    // each stack's runs' time on the device so far

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace music::heartmulanpu
}  // namespace open_diffusion

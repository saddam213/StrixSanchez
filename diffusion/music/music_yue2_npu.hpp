// YuE2 on the NPU (music_yue2.cpp's NPU parts): the YuE2-NPU2 kernel set (kernels/open_kernels/yue2_pipeline.py) runs
// the NAR's 28 layers over a song's rows, their attention over [the AR's context | the rows]. The weights are the GGUF's,
// packed at the first load into the cache beside the file (npu_cache.hpp): the NAR's layers (nar.bin) and their PARAMS
// (params.bin).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cpu_decoder.hpp"
#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace music::yue2npu {

constexpr const char* kKernelFamily = "YuE2-NPU2";

// The kernel set: the folder's (kernels_dir) or the library's; null with *why.
std::shared_ptr<const KernelStore> find_kernels(const std::string& kernels_dir, std::string* why);

// A layer's packed weights: name -> (byte offset in the layer, bytes); names q, kv, o, ffin, ffout.
struct LayerTable {
    size_t layer_bytes = 0;
    std::map<std::string, std::pair<size_t, size_t>> weights;
};

// The packed weights in the cache (packed at the first load) and the kernel set's tables.
struct Pack {
    std::filesystem::path dir;                    // nar.bin, params.bin
    LayerTable table;                             // a layer's weights
    std::vector<int> buckets;
    double seconds = 0;                           // to pack, or to check the cache
    bool packed = false;                          // packed now (not found in the cache)
};
Pack ensure_pack(const gguf::File& g, const KernelStore& kernels);

// The NAR's layers on the NPU.
class Nar {
public:
    Nar(const gguf::File& g, std::shared_ptr<const KernelStore> kernels, const Pack& pack, const flm_rt::device* device,
        cpu_text::Pool& pool);
    ~Nar();
    Nar(const Nar&) = delete;
    Nar& operator=(const Nar&) = delete;

    // Whether a song of R rows over a context of P rows has a bucket.
    bool fits(size_t P, size_t R) const;
    // Once per song: its bucket opened, the context's keys (turned back by P positions) and values into every layer's KV
    // rows [0, P), the views at row P and the attention's valid keys P + R.
    void begin(const cpu_decoder::KvCache& c, size_t R);
    // One evaluation: the rows x [R][2048] (fp32) through the 28 layers and model.norm into out [R][2048].
    void run(const float* x, float* out);
    // The song's buffers let go of (the KV buffers are 0.4 GB at 1024 rows, 2 GB at 8192); the bucket's hardware context
    // and kernels are kept for the next song in it.
    void end();
    double npu_seconds() const;
    int bucket() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace music::yue2npu
}  // namespace open_diffusion

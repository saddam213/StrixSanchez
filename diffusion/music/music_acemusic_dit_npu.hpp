// ACE Music's flow transformer on the NPU (music_acemusic.cpp's NPU part): the ACEMusic-DiT-NPU2 kernel set
// (kernels/open_kernels/acemusic_dit_pipeline.py) runs the large products of its 24 layers. The residual stream, the norms and
// the token mixers between the products (the Gated DeltaNet's recurrence, the attention, the refiner) are the CPU's, in fp32
// (music_acemusic_mixers.hpp). What comes before the layers and after them is the CPU path's. The weights are the GGUF's, packed
// at the first load into the cache beside the file (npu_cache.hpp, dit\layers.bin).
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

#include "cpu_text.hpp"
#include "device_runtime.hpp"
#include "kernel_store.hpp"
#include "music_acemusic_mixers.hpp"
#include "music_acemusic_npu.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace music::acemusicnpu {

// The transformer's shape, from its config.json.
struct DitShape {
    size_t hidden = 0, mlp = 0, layers = 0, interval = 0;    // every interval-th layer is an attention
    Mixers::Shape mixers;
};

// The packed layers in the cache (packed at the first load).
Pack ensure_dit_pack(const gguf::File& g, const KernelStore& kernels);

// The transformer's layers. It takes the NPU lock itself, for a product or a few at a time.
class Dit {
public:
    Dit(const gguf::File& g, const std::shared_ptr<const KernelStore>& kernels, const Pack& pack, const flm_rt::device* device, cpu_text::Pool& pool,
        const DitShape& shape);
    ~Dit();
    Dit(const Dit&) = delete;
    Dit& operator=(const Dit&) = delete;

    // The most rows an evaluation may have.
    size_t max_rows() const;
    // x [rows][hidden] (fp32) through the layers, in place; `audio`: the first audio row (the refiner's rows are the ones from
    // it on). after (null: nobody asks) is called with a layer's number once x is what it leaves. What run throws leaves x
    // undefined and nothing in flight.
    using After = std::function<void(size_t layer)>;
    void run(float* x, size_t rows, size_t audio, const After& after);

    // What the evaluations so far took: the products on the device and the waits for it, the rows to it and from it, the token
    // mixers, the residual stream with its norms.
    struct Times {
        double npu = 0, waits = 0, copies = 0, mixers = 0, residual = 0;
        size_t evaluations = 0;
    };
    const Times& times() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace music::acemusicnpu
}  // namespace open_diffusion

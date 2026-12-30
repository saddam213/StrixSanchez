// What speech.cpp (the model, the CPU parts) and speech_npu.cpp (the generator's layers on the NPU) share: the
// generator's shapes and one pass of its layers over two packed sequences. See speech.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// The generator's backbone (config.json's llm_config): a Qwen3 of `layers` layers.
struct Dims {
    std::string model;                               // "omnivoice" / "reverb"
    size_t layers = 0, dim = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0, vocab = 0, rank = 0;
    float eps = 1e-6f;
    double theta = 1e6;
    size_t codebooks = 8, codes = 1025;              // 1024 codes and the mask
    int32_t mask_id = 1024;
};

// One pass of the layers over rows [0, a + b): sequence A is rows [0, a), B rows [a, a + b). Attention op 1: A's
// queries see keys [0, va); op 2: B's queries see keys [ka, ka + vb); a key bias (Reverb's polish: CPU only) adds `bias`
// to the scores of keys [bias_lo, bias_hi) for B's queries. Token t is at position t. x: the embeddings [a + b][dim];
// rows: the rows whose hidden state after the final norm is returned in out [rows.size()][dim].
struct Pass {
    const float* x = nullptr;
    size_t a = 0, b = 0, va = 0, ka = 0, vb = 0;
    float bias = 0.f;
    size_t bias_lo = 0, bias_hi = 0;
    const std::vector<size_t>* rows = nullptr;
    float* out = nullptr;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual void run(const Pass& pass) = 0;
    // The most rows a pass takes (a + b), 0: any.
    virtual size_t max_rows() const = 0;
    virtual bool npu() const = 0;
};

// The layers on the CPU (fp32 activations, bf16 GEMMs: cpu_text.hpp's), from the GGUF.
std::unique_ptr<Backend> make_cpu_backend(const gguf::File& g, const Dims& d);
// The layers on the NPU (the OmniVoice-NPU2 kernel set): the weights packed into the cache at the first load.
std::unique_ptr<Backend> make_npu_backend(const gguf::File& g, const Dims& d, std::shared_ptr<const KernelStore> kernels,
                                          const flm_rt::device* device);
// The kernel set: the folder's (kernels_dir) or the library's; null with *why.
std::shared_ptr<const KernelStore> find_kernels(const std::string& kernels_dir, std::string* why);

}  // namespace speech
}  // namespace open_diffusion

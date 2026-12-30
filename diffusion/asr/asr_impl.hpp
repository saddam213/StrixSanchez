// What the speech recognizers share (asr.cpp, asr_whisper.cpp, asr_granite.cpp, asr_npu.cpp): the GGUF Linear as
// cpu_text's packed bf16, the Whisper encoder's shapes and the encoder backends. See asr.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cpu_text.hpp"
#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace asr {

// A Linear [out, in] (float, row-major) as cpu_text's packed bf16 (panel64), out padded to a multiple of 16 with zero
// rows; the bias (or none) in fp32, padded the same way.
struct PackedLinear {
    cpu_text::avector<uint16_t> w;
    std::vector<float> b;
    cpu_text::Linear L;
    PackedLinear() = default;
    PackedLinear(const std::vector<float>& f, size_t out, size_t in, const std::vector<float>& bias = {});
    PackedLinear(PackedLinear&& o) noexcept;
    PackedLinear& operator=(PackedLinear&& o) noexcept;
};

// The GGUF tensor `name` as a PackedLinear [out, in] with its bias `bias` (or none).
PackedLinear linear(const gguf::File& g, const std::string& name, size_t out, size_t in, const std::string& bias = "");

// A model file's text: the GGUF's embedded file of that name (audio.cpp's), else the file beside the GGUF (a GGUF with
// Hugging Face names and the model's config.json, tokenizer.json and generation_config.json in its folder).
std::string model_text(const gguf::File& g, const std::string& name);

// LayerNorm of one row of n values (eps) times w plus b, into y (y may be x).
void layer_norm(const float* x, float* y, size_t n, const float* w, const float* b, float eps);
// The exact (erf) GELU.
float gelu(float x);

// Whisper's encoder (config.json's): layers of `dim` = heads of `dim / heads`, MLP `ffn`, `positions` per window.
struct WhisperDims {
    size_t layers = 0, dim = 0, heads = 0, ffn = 0, positions = 1500, mels = 128;
    bool openai = false;    // the weights have OpenAI's names (encoder.blocks.<j>.attn.query, ...), not Hugging Face's
    std::string prefix;     // before every name (audio.cpp's tensor source, "weights/")
};

// The GGUF name of a Whisper encoder weight given by Hugging Face's name (model.encoder.layers.<j>.self_attn.q_proj.weight,
// model.encoder.layer_norm.weight, ...): the same with d.openai false, else OpenAI's (encoder.blocks.<j>.attn.query.weight,
// encoder.ln_post.weight, ...).
std::string whisper_name(const WhisperDims& d, const std::string& hf);

// The encoder's layers and its final LayerNorm over x [positions][dim] in place (x: the convolution stem's output
// plus the positional embedding).
class WhisperEncoder {
public:
    virtual ~WhisperEncoder() = default;
    virtual void run(float* x) = 0;
    virtual bool npu() const = 0;
};

std::unique_ptr<WhisperEncoder> make_whisper_cpu(const gguf::File& g, const WhisperDims& d, cpu_text::Pool& pool);
// The layers on the NPU (the Whisper-NPU2 kernel set): the weights packed into the cache at the first load.
std::unique_ptr<WhisperEncoder> make_whisper_npu(const gguf::File& g, const WhisperDims& d,
                                                 std::shared_ptr<const KernelStore> kernels,
                                                 const flm_rt::device* device);

// The GEMMs of the Granite encoder: y [rows, L.out] (ldy) = x L^T (no bias: the caller adds it), x bf16 [rows, L.in] (ldx).
class GraniteGemms {
public:
    virtual ~GraniteGemms() = default;
    // slot: the weight's place in the backend ("l<j>.<name>" or "in", "out", "out_mid")
    virtual void run(const std::string& slot, const cpu_text::Linear& L, size_t rows, const uint16_t* x, size_t ldx, float* y,
                     size_t ldy) = 0;
    virtual bool npu() const = 0;
};
// The Granite GEMMs on the NPU (the Granite-NPU2 kernel set), its weights packed into the cache at the first load.
std::unique_ptr<GraniteGemms> make_granite_npu(const gguf::File& g, std::shared_ptr<const KernelStore> kernels,
                                               const flm_rt::device* device, cpu_text::Pool& pool);
// The GEMMs on the CPU (bf16, cpu_text's), the backend when no kernel set serves a model.
std::unique_ptr<GraniteGemms> make_cpu_gemms(cpu_text::Pool& pool);

// A slot's weight as dit_gemm's B [K, N] (float32, row-major; K past the Linear's inputs and N past its outputs zero).
using SlotWeight = std::function<std::vector<float>(const std::string& slot, size_t K, size_t N)>;
// The GEMMs of a GEMM-only kernel set (granite_pipeline.py, conformer_pipeline.py: one program a shape and row count,
// model_bundle.json's "slots" table of each weight's shape, offset and bytes) on the NPU: the slots packed by `weight`
// into the cache at the first load (format pack_format, the set `family`), schedules checked to be `model`'s.
std::unique_ptr<GraniteGemms> make_slot_npu(const gguf::File& g, std::shared_ptr<const KernelStore> kernels,
                                            const flm_rt::device* device, cpu_text::Pool& pool, const std::string& family,
                                            const std::string& pack_format, const std::string& model, const SlotWeight& weight);

bool timing();

}  // namespace asr
}  // namespace open_diffusion

// Text to speech from audio.cpp's GGUF files: OmniVoice (k2-fsa's) and Reverb TTS (Software Mansion's), the masked
// token generators over the Higgs Audio v2 codec's 8 codebooks. The generator's layers run on the NPU (the
// OmniVoice-NPU2 kernel set, speech_pipeline.py; speech_npu.cpp), the embeddings, the audio heads, the sampling, the
// text rules and the codec (higgs_codec.hpp) on the CPU (speech.cpp). The weights are the GGUF's, packed for the NPU
// at the first load into a cache beside the file (npu_cache.hpp).
//
// The request's rules are audio.cpp's ports of the models' own pipelines (OmniVoice's prompt_builder, generator and
// postprocess, Reverb's frontend, sampler and session): see speech.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

constexpr const char* kKernelFamily = "OmniVoice-NPU2";

// What a request asks for (StrixFlow.h sf_speech_request).
struct Request {
    std::string text, language, voice, reference_text, instruction;
    std::vector<float> voice_audio;                 // mono, at voice_rate
    int voice_rate = 0;
    float speed = 0.f;                              // 0: 1
    float duration = 0.f;                           // seconds; 0: estimated from the text
    uint64_t seed = 0;
    int steps = 0;                                  // 0: the model's
    float guidance = -1.f;                          // < 0: the model's
    // The speech while it is made (speech_stream.hpp): finished samples in order, each once; false cancels. Unset, every
    // engine runs as if it did not exist: the same split of the text, the same samples.
    std::function<bool(const float* samples, size_t count)> on_audio;
};

// What a model does (StrixFlow.h sf_speech_info's flags).
enum Flags : int32_t {
    kClone = 1, kInstruction = 2, kReferenceText = 4, kPresets = 8, kSpeed = 16, kDuration = 32, kGuidance = 64,
    kLanguage = 128,
};

struct Info {
    int sample_rate = 24000;
    int32_t flags = 0;
    int default_steps = 0, max_steps = 0;
    float default_guidance = 0.f;
    std::string voices, languages, default_voice;   // "\n" between names
    std::string model;                              // "omnivoice" / "reverb"
};

// A text's token ids (the GGUF's tokenizer.json, made by the caller from its bytes).
using Tokenize = std::function<std::vector<int32_t>(const std::string& text)>;
using MakeTokenizer = std::function<Tokenize(const std::string& tokenizer_json)>;
// stage ("encode", "step", "decode"), index, count; false cancels (Cancelled is thrown).
using Progress = std::function<bool(const char* stage, int index, int count)>;

// "omnivoice" or "reverb" for a GGUF of audio.cpp's omnivoice or reverb family this library runs, else "" with *why.
std::string family_of(const gguf::File& g, std::string* why = nullptr);
// Whether a family's generator runs on the NPU (OmniVoice, Reverb: the OmniVoice-NPU2 kernel set); every other family
// runs wholly on the CPU and takes no kernel set.
bool uses_npu(const std::string& family);
// Whether path is (or is a folder holding exactly one) such GGUF file; the file in *file. Reads its header only.
bool is_model(const std::filesystem::path& path, std::filesystem::path* file = nullptr, std::string* why = nullptr);

struct Options {
    bool low_memory = false;                        // the codec's encoder loaded per reference and released; a language model's steps on the CPU
    bool cpu = false;                               // the generator, or a language model's steps, on the CPU (also STRIXFLOW_SPEECH_CPU=1)
};

class Model {
public:
    // kernels: the OmniVoice-NPU2 set (null: the generator runs on the CPU). Throws naming what failed.
    Model(const std::filesystem::path& file, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
          const MakeTokenizer& make_tokenizer, Options options);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Info& info() const;
    // Any part of it runs on the NPU; holds_npu: the generator does, through a whole request, so the caller holds the
    // NPU's lock for the request (a language model that steps on the NPU takes it step by step itself).
    bool on_npu() const;
    bool holds_npu() const;
    // The most samples generate() returns for the request (checked: an empty text, an unknown voice, a voice
    // without its transcript throw here, before anything runs).
    size_t bound(const Request& request);
    // The speech, mono float at info().sample_rate; with request.on_audio exactly the samples it was handed.
    std::vector<float> generate(const Request& request, const Progress& progress);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace speech
}  // namespace open_diffusion

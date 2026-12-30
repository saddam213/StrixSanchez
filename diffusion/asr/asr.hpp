// Speech to text from audio.cpp's GGUF files with an engine of our own (not FastFlowLM's speech engines):
//
//   whisper   the Whisper architecture (audio.cpp's "crisperwhisper" family: Whisper Large v3 Turbo, its fine-tunes
//             such as TheWhisper, CrisperWhisper 2.0): the encoder's layers on the NPU (the Whisper-NPU2 kernel set,
//             whisper_pipeline.py; asr_npu.cpp), the log-mel front end, the convolution stem and the decoder (with a
//             KV cache) on the CPU (asr_whisper.cpp). audio.cpp's decoding rules: greedy, the loop repair, the
//             coverage and early end-of-text recoveries, word times from the alignment heads' cross attention, 30 s
//             continuation windows that start where the last kept word ends.
//   granite   IBM Granite Speech 5.0 TurboCTC (audio.cpp's "granite5asr"): a 16-layer Conformer with block-local Shaw
//             relative-position attention, greedy CTC and word times on its 80 ms grid (asr_granite.cpp); its GEMMs on
//             the NPU where a kernel set serves them, its attention, convolution module and front end on the CPU.
//
// The weights are the GGUF's; a model whose layers run on the NPU packs them at the first load into a cache beside the
// file (npu_cache.hpp).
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

namespace asr {

constexpr const char* kWhisperKernels = "Whisper-NPU2";
constexpr const char* kGraniteKernels = "Granite-NPU2";
constexpr const char* kCohereNanoKernels = "Cohere2-Nano-NPU2";
constexpr const char* kWhisperMediumKernels = "Whisper-Medium-NPU2";
constexpr const char* kParakeetKernels = "Parakeet-TDT-NPU2";
constexpr const char* kCanaryKernels = "Canary-180M-NPU2";
constexpr const char* kCohere0326Kernels = "Cohere-Transcribe-NPU2";

// A tokenizer.json's functions (made by the caller from the GGUF's bytes).
struct Tokenizer {
    std::function<std::vector<int32_t>(const std::string& text)> encode;   // no special tokens added
    std::function<std::string(const std::vector<int32_t>& ids)> decode;    // special tokens kept
    std::function<int32_t(const std::string& token)> id;                    // -1: none
    std::function<std::string(int32_t id)> token;                           // the vocabulary's piece
};
using MakeTokenizer = std::function<Tokenizer(const std::string& tokenizer_json)>;

// stage ("encode", "decode"), index, count; false cancels (Cancelled is thrown).
using Progress = std::function<bool(const char* stage, int index, int count)>;

enum Flags : int32_t {
    kTimestamps = 1,       // word times
    kLanguage = 2,         // the language is chosen by the request
    kDetect = 4,           // or detected (an empty language)
    kTranslate = 8,        // the translate task (Whisper's, to English)
    kPrompt = 16,          // a prompt the transcript continues from
    kSpeakers = 32,        // segments carry speaker labels (diarization)
};

struct Info {
    int sample_rate = 16000;
    int32_t flags = 0;
    int window_seconds = 30;
    std::string languages;                          // "\n" between ISO codes
    std::string default_language;                   // "" for none (detected or not taken)
    std::string model;                              // "whisper" / "granite"
    int max_tokens = 448;                           // the most a request's max_tokens may be (the model's default
                                                    // where that is more: Higgs 1024, VibeVoice 32768)
};

struct Request {
    const float* samples = nullptr;                 // mono
    size_t count = 0;
    int rate = 16000;                               // any rate: resampled to the model's
    std::string language;                           // "" : the model's default, or detected
    bool translate = false;
    bool timestamps = false;
    std::string prompt;
    int max_tokens = 0;                             // 0: 256 a window
};

struct Word {
    std::string text;
    double start = 0, end = 0;                      // seconds of the request's audio
    float confidence = -1.f;                        // -1: none
};

struct Segment {
    std::string text;
    double start = 0, end = 0;
    std::string speaker;                            // the speaker's label ("S01", ...), "" where the model gives none
};

struct Result {
    std::string text, language;
    std::vector<Word> words;
    std::vector<Segment> segments;                  // a window's committed text
    double encode_seconds = 0, decode_seconds = 0;  // summed over the windows
    int windows = 0;
};

// "whisper", "granite" or "cohere" for a GGUF of audio.cpp's crisperwhisper, granite5asr or cohere_asr2 family this
// library runs, else "" with *why.
std::string family_of(const gguf::File& g, std::string* why = nullptr);
// The kernel set a model's NPU part runs on (its family's, for the sizes the set was built for), or "" when no set
// serves it and it runs on the CPU. Reads the GGUF's config.json.
std::string kernels_for(const gguf::File& g, const std::string& family);
// Whether path is (or is a folder holding exactly one) such GGUF file; the file in *file. Reads its header only.
bool is_model(const std::filesystem::path& path, std::filesystem::path* file = nullptr, std::string* why = nullptr);
// The kernel set a family's encoder runs on: the folder's (kernels_dir) or the library's; null with *why.
std::shared_ptr<const KernelStore> find_kernels(const std::string& family, const std::string& kernels_dir,
                                                std::string* why);

struct Options {
    bool low_memory = false;
    bool cpu = false;                               // the encoder on the CPU (also STRIXFLOW_ASR_CPU=1)
};

class Model {
public:
    // kernels: the family's set (null: the encoder runs on the CPU). Throws naming what failed.
    Model(const std::filesystem::path& file, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
          const MakeTokenizer& make_tokenizer, Options options);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Info& info() const;
    // Any part of it runs on the NPU; holds_npu: one that does through a whole request, so the caller holds the NPU's
    // lock for the request (a language model that steps on the NPU takes it step by step itself).
    bool on_npu() const;
    bool holds_npu() const;
    // Checks a request (std::invalid_argument for an unknown language, a task the model has not), then transcribes
    // it window by window; progress between windows (the caller yields the NPU there).
    Result transcribe(const Request& request, const Progress& progress);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace asr
}  // namespace open_diffusion

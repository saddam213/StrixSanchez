// A speech recognizer family behind asr::Model (asr.cpp): Whisper (asr_whisper.cpp) or Granite (asr_granite.cpp).
#pragma once

#include <memory>
#include <vector>

#include "asr.hpp"

namespace open_diffusion::asr {

class Engine {
public:
    virtual ~Engine() = default;
    virtual const Info& info() const = 0;
    // a part of it runs on the NPU through a whole request: the caller holds the NPU's lock for the request
    virtual bool npu() const = 0;
    // its language model's token steps run on the NPU (npu_lm.hpp), which takes the lock step by step
    virtual bool npu_steps() const { return false; }
    // audio: mono at info().sample_rate; the request's other fields as given (its samples are not read).
    virtual Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) = 0;
};

std::unique_ptr<Engine> make_whisper_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                            const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                            const Options& options);
std::unique_ptr<Engine> make_cohere_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                           const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                           const Options& options);
// family: "parakeet", "canary" or "cohere0326"
std::unique_ptr<Engine> make_fastconformer_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                                  const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                                  const Options& options, const std::string& family);
// Qwen3-ASR (0.6B, 1.7B) and Confucius4 R2T2 (confucius: its text rules); asr_qwen3.cpp
std::unique_ptr<Engine> make_qwen3_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                          const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                          const Options& options, bool confucius);
// MOSS Transcribe Diarize (asr_moss.cpp): speaker labels and times per segment
std::unique_ptr<Engine> make_moss_diarize_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                                 const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                                 const Options& options);
// GigaAM Multilingual v2 (asr_gigaam.cpp): the Zapformer encoder and the e2e RNN-T head, on the CPU
std::unique_ptr<Engine> make_gigaam_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                           const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                           const Options& options);
// IBM Granite Speech 5.0 2B (asr_granite2b.cpp): a Conformer encoder, a Q-Former projector and the Granite language model
std::unique_ptr<Engine> make_granite_speech_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                                   const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                                   const Options& options);
// Mistral Voxtral Mini 4B Realtime (asr_voxtral.cpp): a causal encoder and a language model that writes a token every 80 ms
std::unique_ptr<Engine> make_voxtral_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                            const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                            const Options& options);
// Boson AI Higgs Audio v3 STT (asr_higgs.cpp): Whisper Large v3's encoder over chunks of 4 s and a Qwen3 language model
std::unique_ptr<Engine> make_higgs_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                          const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                          const Options& options);
// Microsoft VibeVoice ASR (asr_vibevoice.cpp): two convolution tokenizers over 24 kHz samples and a Qwen2.5 language
// model that writes the turns with their speakers and times
std::unique_ptr<Engine> make_vibevoice_asr_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                                  const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                                  const Options& options);
std::unique_ptr<Engine> make_granite_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                            const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                            const Options& options);

}  // namespace open_diffusion::asr

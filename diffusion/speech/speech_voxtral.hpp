// Voxtral TTS (Mistral AI's Voxtral-4B-TTS-2603, audio.cpp's voxtral_tts family) behind speech::Model: see
// speech_voxtral.cpp.
#pragma once

#include <memory>
#include <string>

#include "speech_neutts.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// Whether g is a Voxtral TTS GGUF this library runs ("" with *why when not).
bool is_voxtral_tts(const gguf::File& g, std::string* why);
// The model behind the CPU speech interface NeuTTS uses (speech_neutts.hpp). npu: the language model's frame steps on
// the NPU where the library has a program of its shape (npu_lm_set.hpp), else all of it on the CPU.
std::unique_ptr<NeuTts> make_voxtral_tts(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, bool npu);

}  // namespace speech
}  // namespace open_diffusion

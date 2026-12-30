// Qwen3 TTS (Qwen's Qwen3-TTS-12Hz, audio.cpp's qwen3_tts family) behind speech::Model: see speech_qwen3tts.cpp.
#pragma once

#include <memory>
#include <string>

#include "speech_neutts.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// Whether g is a Qwen3 TTS GGUF this library runs ("" with *why when not).
bool is_qwen3tts(const gguf::File& g, std::string* why);
// The model behind the CPU speech interface NeuTTS uses (speech_neutts.hpp). npu: its talker's frame steps run on the
// NPU where the library has a program of its shape (npu_lm_set.hpp), else all of it on the CPU.
std::unique_ptr<NeuTts> make_qwen3tts(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, bool npu);

}  // namespace speech
}  // namespace open_diffusion

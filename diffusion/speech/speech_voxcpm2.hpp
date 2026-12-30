// VoxCPM2 (OpenBMB's, audio.cpp's voxcpm2 family) behind speech::Model: see speech_voxcpm2.cpp.
#pragma once

#include <memory>
#include <string>

#include "speech_neutts.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// Whether g is a VoxCPM2 GGUF this library runs ("" with *why when not).
bool is_voxcpm2(const gguf::File& g, std::string* why);
// The model behind the CPU speech interface NeuTTS uses (speech_neutts.hpp). npu: the two language models' patch steps
// on the NPU where the library has a program of their shape (npu_lm_set.hpp), else all of it on the CPU.
std::unique_ptr<NeuTts> make_voxcpm2(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, bool npu);

}  // namespace speech
}  // namespace open_diffusion

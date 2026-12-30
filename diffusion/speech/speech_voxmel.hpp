// VoxMel 0.6B (VoxDance Lab's, audio.cpp's voxmel_tts family) behind speech::Model: see speech_voxmel.cpp.
#pragma once

#include <memory>
#include <string>

#include "speech_neutts.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// Whether g is a VoxMel GGUF this library runs ("" with *why when not).
bool is_voxmel(const gguf::File& g, std::string* why);
// The model behind the CPU speech interface NeuTTS uses (speech_neutts.hpp).
std::unique_ptr<NeuTts> make_voxmel(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer);

}  // namespace speech
}  // namespace open_diffusion

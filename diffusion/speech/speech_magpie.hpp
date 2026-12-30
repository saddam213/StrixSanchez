// MagpieTTS Multilingual 357M (NVIDIA's, audio.cpp's magpie_tts family) behind speech::Model: see speech_magpie.cpp.
#pragma once

#include <memory>
#include <string>

#include "speech_neutts.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// Whether g is a MagpieTTS GGUF this library runs ("" with *why when not).
bool is_magpie(const gguf::File& g, std::string* why);
// The model behind the CPU speech interface NeuTTS uses (speech_neutts.hpp).
std::unique_ptr<NeuTts> make_magpie(std::shared_ptr<const gguf::File> g);

}  // namespace speech
}  // namespace open_diffusion

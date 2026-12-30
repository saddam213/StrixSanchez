// tiny-voca (n4ze3m's, audio.cpp's tiny_voca family) behind speech::Model: see speech_tinyvoca.cpp.
#pragma once

#include <memory>
#include <string>

#include "speech_neutts.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// Whether g is a tiny-voca GGUF this library runs ("" with *why when not).
bool is_tinyvoca(const gguf::File& g, std::string* why);
// The model behind the CPU speech interface NeuTTS uses (speech_neutts.hpp).
std::unique_ptr<NeuTts> make_tinyvoca(std::shared_ptr<const gguf::File> g);

}  // namespace speech
}  // namespace open_diffusion

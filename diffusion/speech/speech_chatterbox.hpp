// Chatterbox Turbo (Resemble AI's, audio.cpp's chatterbox_turbo family) behind speech::Model: see speech_chatterbox.cpp.
#pragma once

#include <memory>
#include <string>

#include "speech_neutts.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

// Whether g is a Chatterbox Turbo GGUF this library runs ("" with *why when not).
bool is_chatterbox(const gguf::File& g, std::string* why);
// The model behind the CPU speech interface NeuTTS uses (speech_neutts.hpp).
std::unique_ptr<NeuTts> make_chatterbox(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer);

}  // namespace speech
}  // namespace open_diffusion

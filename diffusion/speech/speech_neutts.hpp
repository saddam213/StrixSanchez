// NeuTTS (Neuphonic's NeuTTS 2E, audio.cpp's neutts family) behind speech::Model: see speech_neutts.cpp.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "speech.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace speech {

class NeuTts {
public:
    virtual ~NeuTts() = default;
    virtual const Info& info() const = 0;
    // Whether its language model's token steps run on the NPU (npu_lm_set.hpp); they take the NPU step by step.
    virtual bool npu_steps() const { return false; }
    // The most samples generate() returns (checked: an empty text, an unknown voice or emotion throw here).
    virtual size_t bound(const Request& r) = 0;
    virtual std::vector<float> generate(const Request& r, const Progress& progress) = 0;
};

// Whether g is a NeuTTS GGUF this library runs ("" with *why when not).
bool is_neutts(const gguf::File& g, std::string* why);
std::unique_ptr<NeuTts> make_neutts(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer);

}  // namespace speech
}  // namespace open_diffusion

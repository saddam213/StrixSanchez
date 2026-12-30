// The generation models that load from one GGUF file of audio.cpp's like a bundle folder (ModelFiles): Stable Audio 3
// (sa3_pack.hpp), ACE-Step 1.5 base (acestep_pack.hpp) and MOSS-SoundEffect v2 (mosssfx_pack.hpp). Each has a kernel
// set in the library holding its model bundle (bundle.json's counterpart) and packs its weights into a cache beside the
// file at its first load.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace open_diffusion {

namespace gguf { class File; }

namespace gguf_models {

struct Model {
    std::string family;                  // the kernel set
    std::string bundle;                  // its model bundle's name in the set (model_bundle.json, model_bundle_<v>.json)
    int kind = 0;                        // the model's kind as sf_model_kind gives it (2: audio)
    enum Pack { kStableAudio, kAceStep, kMossSfx } pack = kStableAudio;   // its packer
};

// The model a GGUF file is, from its header; family "" when it is none (*why says why).
Model model_of(const gguf::File& g, std::string* why = nullptr);

// Whether `path` is (or is a folder holding exactly one, and no bundle) GGUF file of a model model_of() knows; the file
// in *file and the model in *model. Reads its header only.
bool is_model(const std::filesystem::path& path, std::filesystem::path* file = nullptr, Model* model = nullptr,
              std::string* why = nullptr);

// The cache folder of the GGUF model: packed when missing or stale. bundle: its model bundle.
std::filesystem::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const Model& model,
                                   const nlohmann::json& bundle);

}  // namespace gguf_models
}  // namespace open_diffusion

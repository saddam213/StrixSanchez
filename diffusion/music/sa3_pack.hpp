// Stable Audio 3 from audio.cpp's GGUF file: what makes such a file a model the engine loads like a bundle folder.
//
// The bundle's small files (bundle.json as the kernel set's model_bundle.json, the schedules) are the library's: the
// kernel set of the family (export_sa3_bundle.py writes them, pack-kernels.ps1 ships them). The weight files are made
// from the GGUF at its first load, by the planner's packing (stableaudio_pipeline.py dit_weight_specs and fill_params,
// dit_gemm's pack_b): transformer.bin (the DiT's GEMM weights, bfp16), transformer_host.bin (what the host computes the
// modulation from, fp32), params.bin (PARAMS: the q / k norm weights and RoPE tables) and tokenizer.json (the GGUF's
// own). They are kept in a cache beside the file, "<file>.npu-cache\", and found again while cache.json matches: the
// GGUF's size, time and the SHA-256 of its first MiB, the kernel layout and the packing's format. A folder that
// cannot be written there is made under %LOCALAPPDATA%\StrixFlow\npu-cache\ instead.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace open_diffusion {

class KernelStore;

namespace gguf { class File; }

namespace sa3 {

// The family's kernel set name of a GGUF file of audio.cpp's stable_audio family, or "" when it is none this library
// runs (another family, or a Stable Audio 3 whose shape has no kernel set: *why says which).
std::string family_of(const gguf::File& g, std::string* why = nullptr);

// Whether `path` is (or is a folder holding exactly one) GGUF file of a model of a family family_of() knows; the file
// in *file. Reads its header only.
bool is_model(const std::filesystem::path& path, std::filesystem::path* file = nullptr, std::string* why = nullptr);

// The cache of a GGUF model: its folder, made (packed) when it is missing or does not match. bundle: the family's
// model_bundle.json. Throws naming what failed.
std::filesystem::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const nlohmann::json& bundle);

}  // namespace sa3
}  // namespace open_diffusion

// MOSS-SoundEffect v2 from audio.cpp's GGUF file: what makes such a file a model the engine loads like a bundle folder.
//
// The bundle's small files (bundle.json as the kernel set's model_bundle.json, the schedule) are the library's: the
// kernel set MOSS-SoundEffect-v2-NPU2 (utilities\dit-chain\export_mosssfx_bundle.py writes the bundle). The weight
// files are made from the GGUF at its first load, as export_mosssfx_bundle.py --pack makes them: transformer.bin (the
// DiT's GEMM weights, bfp16: mosssfx_pipeline.py dit_weight_specs, dit_gemm's pack_b; q's and k's columns permuted per
// head for the RoPE), transformer_host.bin (the modulation's tensors and the folded output biases, fp32), params.bin
// (the q / k norms' and norm3's runs), text_encoder.bin (Qwen3-1.7B and the model's text_embedding, bf16 GEMM panels),
// rope.bin (the static RoPE table), mod_8.bin, dt_8.bin and tokenizer.json. The DAC decoder reads the GGUF itself. They
// are kept in the cache beside the file (npu_cache.hpp) while cache.json matches.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace open_diffusion {

namespace gguf { class File; }

namespace mosssfx_pack {

// The kernel set family of a GGUF file of audio.cpp's moss_soundeffect family, or "" (*why says why).
std::string family_of(const gguf::File& g, std::string* why = nullptr);

// The cache of the GGUF: its folder, made (packed) when it is missing or does not match. bundle: the model bundle.
std::filesystem::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const nlohmann::json& bundle);

}  // namespace mosssfx_pack
}  // namespace open_diffusion

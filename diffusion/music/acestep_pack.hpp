// ACE-Step 1.5 from audio.cpp's GGUF file (base): what makes such a file a model the engine loads like a bundle folder.
//
// The bundle's small files (bundle.json as the kernel set's model_bundle_<variant>.json, the schedules) are the
// library's: the kernel set of the turbo, ACE-Step-1.5-Turbo-NPU2, whose kernels every 2048-wide ACE-Step 1.5 DiT runs
// on (utilities\dit-chain\export_acestep_gguf.py writes the bundle, pack-kernels.ps1 ships it). The weight files are
// made from the GGUF at its first load, as the bundle exporters write them from the published checkpoints
// (export_acestep_bundle.py, export_acestep_text.py, export_oobleck.py, export_acestep_codes.py): transformer.bin (the
// DiT's GEMM weights, bfp16: acestep_pipeline.py dit_weight_specs, dit_gemm's pack_b), transformer_host.bin (the
// modulation's tensors, bf16), params.bin (the q / k norm weights with the RoPE tables), text_encoder.bin (Qwen3-
// Embedding-0.6B and the condition encoder, bf16 GEMM panels), transformer_codes.bin (the audio tokenizer and
// detokenizer), vae_decoder.bin and vae_encoder.bin (the Oobleck VAE with its weight norm folded), silence_latent.bin,
// null_condition.bin, mod_8.bin, dt_8.bin and tokenizer.json. They are kept in the cache beside the file
// (npu_cache.hpp) while cache.json matches.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace open_diffusion {

namespace gguf { class File; }

namespace acestep_pack {

// The kernel set family of a GGUF file of audio.cpp's ace_step family and the name of its model bundle in that set
// (model_bundle_base.json), or "" when it is none this library runs (*why says which: the turbo, SFT and XL files have
// bundles of their own to download).
std::string family_of(const gguf::File& g, std::string* bundle_name = nullptr, std::string* why = nullptr);

// The cache of the GGUF: its folder, made (packed) when it is missing or does not match. bundle: the model bundle.
std::filesystem::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const nlohmann::json& bundle);

}  // namespace acestep_pack
}  // namespace open_diffusion

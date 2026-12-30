// The language model programs of npu_lm.hpp as a kernel set of the library, and attach() with it.
//
// The set ("LM-NPU2", diffusion/kernels/lm/flex_kernels.json beside the program files) names every program with the
// shape it was built for, the addresses of its run-time parameters and the format of its weights. An engine with a
// cpu_decoder::Decoder calls attach_set() once its weights are loaded and keeps the pointer: the decoder's one-row
// steps then run on the NPU, on the program of its shape. Without one, with STRIXFLOW_NPU_LM=0, or when the load fails
// on the NPU (said on stderr), the steps stay on the CPU and the engine is as it was.
#pragma once

#include <functional>
#include <memory>
#include <string>

#include "npu_lm.hpp"
#include "npu_q35.hpp"

namespace open_diffusion::npu_lm {

constexpr const char* kSetFamily = "LM-NPU2";
constexpr const char* kSetFormat = "strixflow-lm-programs-v1";

// How this process opens the NPU (the library: as every model's load does, in performance mode). Without it a model
// opens the first device itself.
void set_device(std::function<const flm_rt::device*()> open);

// The set's program for a decoder: its width, heads, head size and FFN, K/V heads the decoder's or a multiple of
// them, q and k norms or none as the decoder, its epsilon; with `head` a head of the decoder's vocabulary at least
// (the smallest such). False and why when the set has none or cannot be read. The set is the library's own, or the
// folder STRIXFLOW_LM_KERNELS names (a test of a set before it is packed).
bool find_program(const cpu_decoder::Decoder& dec, bool head, Program* out, std::string* why);

// The decoder's token steps on the NPU with the set's program: the model, or null when they stay on the CPU.
// head: the program runs the head too where it has one for the vocabulary, else the decoder's own runs on the CPU.
// what: the model's name for the log. device: the engine's own where it has one, else set_device()'s.
std::shared_ptr<Model> attach_set(cpu_decoder::Decoder& dec, cpu_text::Pool& pool, bool head, const std::string& what,
                                  const flm_rt::device* device = nullptr);

// A Qwen3.5 language model's layers (npu_q35.hpp) on the set's program of that unit ("unit": "qwen3_5"): the model, or
// null when its token steps stay on the CPU (the same switches and messages). STRIXFLOW_Q35_PROGRAM names a program
// file to take instead of the set's (the test of a program before it is in the set).
std::shared_ptr<npu_q35::Model> attach_q35(const npu_q35::Dims& dims, const std::vector<npu_q35::Layer>& layers, std::vector<float> rope_inv,
                                           cpu_text::Pool& pool, const std::string& what, const flm_rt::device* device = nullptr);

}  // namespace open_diffusion::npu_lm

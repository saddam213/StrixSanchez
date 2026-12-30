// The model families the engine runs, and what differs between them in its maths: one entry per family, found once
// when a model is loaded (Engine::Impl::family). A bundle with square sizes is FLUX.2 [klein] (with or without
// token buckets); a bundle of token buckets only names its family in its schedules' "model".
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace open_diffusion {

namespace zimage { struct HostTensors; }

struct Family {
    enum Id { kKlein, kZImage, kAnima, kFlux3, kKrea2, kMoss, kQwen21, kIdeogram, kAceStep, kH3, kH3Video, kLtx25,
              kStableAudio, kMossSfx };
    // The RoPE the host writes per request (Engine::Impl::write_rope)
    enum Rope { kNoRope, kH3Rope, kH3VideoRope, kLtxRope };

    Id id;
    const char* model;                  // the schedules' "model" ("" for klein)
    bool fixed_grid;                    // distilled to a fixed step grid: the bundle's sigmas, MOD and DT only
    bool negated_velocity;              // predicts the negated velocity (its DT is too)
    // its sigmas always follow the image's tokens (a bundle with "dynamic_shift" does too, whatever this says)
    bool sigmas_follow_tokens;
    Rope rope;
    // The model's own sigmas: steps + 1 of them for n = steps, its time to sigma map at n = 1000 times for dense (a
    // scheduler's). Null for a fixed grid.
    std::vector<float> (*sigmas)(const nlohmann::json& bundle, int n, int steps, int tokens, bool dense);
    // The modulation of the evaluations at `eval_sigmas` (bundle.json "mod"), from the host tensors. Null for klein
    // (its TF and DT are the schedule's) and for a fixed grid.
    std::vector<uint16_t> (*mod_params)(const zimage::HostTensors& host, const nlohmann::json& bundle,
                                        const std::vector<float>& eval_sigmas, int evals);
};

// The family of a model: klein's for a bundle of square sizes (buckets_only false), else the one its schedules name.
// Throws for a name this engine does not know.
const Family& find_family(bool buckets_only, const std::string& model);

}  // namespace open_diffusion

// The model families' table: see families.hpp.
#include "families.hpp"

#include "acestep.hpp"
#include "anima.hpp"
#include "flux3.hpp"
#include "ideogram.hpp"
#include "krea2.hpp"
#include "moss.hpp"
#include "mosssfx.hpp"
#include "qwen21.hpp"
#include "sa3.hpp"
#include "schedule.hpp"
#include "zimage.hpp"

#include <stdexcept>

#include "nlohmann/json.hpp"

namespace open_diffusion {
namespace {

using json = nlohmann::json;

// FLUX.2 [klein]: shifted by the image's tokens at the step count (n is 1000 for a scheduler's dense map)
std::vector<float> klein_sigmas(const json&, int n, int steps, int tokens, bool) {
    return schedule::shifted_sigmas(n, schedule::empirical_mu(tokens, steps));
}

std::vector<float> zimage_sigmas(const json& bundle, int n, int, int, bool) {
    return zimage::sigmas(n, bundle.at("scheduler").at("shift").get<float>());
}

std::vector<float> anima_sigmas(const json& bundle, int n, int, int, bool) {
    return anima::sigmas(n, bundle.at("scheduler").at("shift").get<float>());
}

std::vector<float> flux3_sigmas(const json& bundle, int n, int, int, bool) {
    return flux3::sigmas(n, bundle.at("scheduler").at("shift").get<double>());
}

std::vector<float> krea2_sigmas(const json& bundle, int n, int, int tokens, bool) {
    return krea2::sigmas(n, krea2::mu(bundle.at("scheduler"), tokens));
}

std::vector<float> moss_sigmas(const json& bundle, int n, int, int, bool dense) {
    const json& sch = bundle.at("scheduler");
    return moss::sigmas(n, sch.at("shift").get<double>(), sch.value("train_steps", 1000), dense);
}

std::vector<float> qwen21_sigmas(const json& bundle, int n, int, int tokens, bool) {
    const json& sch = bundle.at("scheduler");
    return sch.contains("sample_sigmas") ? qwen21::sigmas(n, sch.at("sample_sigmas"))
                                         : qwen21::dynamic_sigmas(n, tokens, sch);
}

std::vector<float> ideogram_sigmas(const json& bundle, int n, int, int tokens, bool) {
    return ideogram::sigmas(n, tokens, bundle.at("scheduler"));
}

std::vector<float> acestep_sigmas(const json& bundle, int n, int, int, bool) {
    return acestep::sigmas(n, bundle.at("scheduler").at("shift").get<double>());
}

// Stable Audio 3: LogSNRShift(rate 0) of linspace(1, 0, steps + 1) (an init audio's sigma_max is the engine's:
// Engine::Impl::model_sigmas)
std::vector<float> sa3_sigmas(const json&, int n, int, int, bool) {
    return sa3::sigmas(n);
}

std::vector<uint16_t> sa3_mod(const zimage::HostTensors& host, const json& bundle, const std::vector<float>& eval_sigmas,
                              int evals) {
    return sa3::mod_params(host, bundle, eval_sigmas, evals);
}

// MOSS-SoundEffect v2: shifted (the bundle's shift), its time path's modulation
std::vector<float> mosssfx_sigmas(const json& bundle, int n, int, int, bool) {
    return mosssfx::sigmas(n, bundle.at("scheduler").at("shift").get<float>());
}

std::vector<uint16_t> mosssfx_mod(const zimage::HostTensors& host, const json& bundle, const std::vector<float>& eval_sigmas,
                                  int evals) {
    return mosssfx::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

std::vector<uint16_t> zimage_mod(const zimage::HostTensors& host, const json& bundle,
                                 const std::vector<float>& eval_sigmas, int evals) {
    return zimage::mod_params(host, bundle.at("mod"), eval_sigmas, evals,
                              bundle.at("scheduler").at("t_scale").get<float>());
}

std::vector<uint16_t> anima_mod(const zimage::HostTensors& host, const json& bundle,
                                const std::vector<float>& eval_sigmas, int evals) {
    return anima::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

// FLUX.3's target embedding of an evaluation is the next one's sigma (the next step's for one a step)
std::vector<uint16_t> flux3_mod(const zimage::HostTensors& host, const json& bundle,
                                const std::vector<float>& eval_sigmas, int evals) {
    return flux3::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

std::vector<uint16_t> krea2_mod(const zimage::HostTensors& host, const json& bundle,
                                const std::vector<float>& eval_sigmas, int evals) {
    return krea2::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

std::vector<uint16_t> moss_mod(const zimage::HostTensors& host, const json& bundle,
                               const std::vector<float>& eval_sigmas, int evals) {
    return moss::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

std::vector<uint16_t> qwen21_mod(const zimage::HostTensors& host, const json& bundle,
                                 const std::vector<float>& eval_sigmas, int evals) {
    return qwen21::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

std::vector<uint16_t> ideogram_mod(const zimage::HostTensors& host, const json& bundle,
                                   const std::vector<float>& eval_sigmas, int evals) {
    return ideogram::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

std::vector<uint16_t> acestep_mod(const zimage::HostTensors& host, const json& bundle,
                                  const std::vector<float>& eval_sigmas, int evals) {
    return acestep::mod_params(host, bundle.at("mod"), eval_sigmas, evals);
}

//  id                  model       fixed  negated  tokens rope                  sigmas           mod_params
const Family kFamilies[] = {
    {Family::kKlein,    "",         false, false,   false, Family::kNoRope,      klein_sigmas,    nullptr},
    {Family::kZImage,   "z-image",  false, true,    false, Family::kNoRope,      zimage_sigmas,   zimage_mod},
    {Family::kAnima,    "anima",    false, false,   false, Family::kNoRope,      anima_sigmas,    anima_mod},
    {Family::kFlux3,    "flux3",    false, false,   false, Family::kNoRope,      flux3_sigmas,    flux3_mod},
    {Family::kKrea2,    "krea2",    false, false,   false, Family::kNoRope,      krea2_sigmas,    krea2_mod},
    {Family::kMoss,     "moss",     false, false,   false, Family::kNoRope,      moss_sigmas,     moss_mod},
    {Family::kQwen21,   "qwen21",   false, false,   false, Family::kNoRope,      qwen21_sigmas,   qwen21_mod},
    {Family::kIdeogram, "ideogram", false, true,    true,  Family::kNoRope,      ideogram_sigmas, ideogram_mod},
    {Family::kAceStep,  "acestep",  false, false,   false, Family::kNoRope,      acestep_sigmas,  acestep_mod},
    {Family::kH3,       "h3",       true,  false,   false, Family::kH3Rope,      nullptr,         nullptr},
    {Family::kH3Video,  "h3v",      true,  false,   false, Family::kH3VideoRope, nullptr,         nullptr},
    {Family::kLtx25,    "ltx25",    true,  false,   false, Family::kLtxRope,     nullptr,         nullptr},
    {Family::kStableAudio, "stableaudio", false, false, false, Family::kNoRope,   sa3_sigmas,      sa3_mod},
    {Family::kMossSfx,  "mosssfx",  false, false,   false, Family::kNoRope,      mosssfx_sigmas,  mosssfx_mod},
};

}  // namespace

const Family& find_family(bool buckets_only, const std::string& model) {
    if (!buckets_only) return kFamilies[0];
    for (const Family& f : kFamilies)
        if (f.id != Family::kKlein && model == f.model) return f;
    if (model.empty()) throw std::runtime_error("the model's schedules name no model family (\"model\")");
    throw std::runtime_error("the model's schedules name the model family \"" + model +
                             "\", which this engine does not know (a newer model than StrixFlow.dll?)");
}

}  // namespace open_diffusion

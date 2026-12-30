// The generation models of one GGUF file: see gguf_models.hpp.
#include "gguf_models.hpp"

#include "acestep_pack.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "mosssfx_pack.hpp"
#include "sa3_pack.hpp"

#include <cstring>
#include <fstream>

namespace fs = std::filesystem;

namespace open_diffusion::gguf_models {

Model model_of(const gguf::File& g, std::string* why) {
    Model m;
    const std::string fam = g.string_or("audiocpp.model_spec.family", "");
    if (fam == "ace_step") {
        m.family = acestep_pack::family_of(g, &m.bundle, why);
        m.pack = Model::kAceStep;
    } else if (fam == "moss_soundeffect") {
        m.family = mosssfx_pack::family_of(g, why);
        m.bundle = "model_bundle.json";
        m.pack = Model::kMossSfx;
    } else {
        m.family = sa3::family_of(g, why);
        m.bundle = "model_bundle.json";
    }
    m.kind = 2;
    return m;
}

bool is_model(const fs::path& path, fs::path* file, Model* model, std::string* why) {
    std::error_code ec;
    fs::path f = path;
    if (fs::is_directory(path, ec)) {
        // a folder of exactly one GGUF (and no bundle of its own)
        if (fs::exists(path / ModelFiles::kConfigFile, ec) || fs::exists(path / "bundle.json", ec)) return false;
        int n = 0;
        for (const auto& e : fs::directory_iterator(path, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".gguf") {
                f = e.path();
                ++n;
            }
        }
        if (n != 1) {
            if (why) *why = n == 0 ? "the folder has no GGUF file" : "the folder has more than one GGUF file";
            return false;
        }
    } else if (!fs::is_regular_file(path, ec)) {
        return false;
    }
    char magic[4] = {};
    {
        std::ifstream s(f, std::ios::binary);
        s.read(magic, 4);
        if (!s || std::memcmp(magic, "GGUF", 4) != 0) return false;
    }
    const gguf::File g(f, true);
    const Model m = model_of(g, why);
    if (m.family.empty()) return false;
    if (file) *file = f;
    if (model) *model = m;
    return true;
}

fs::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const Model& model, const nlohmann::json& bundle) {
    if (model.pack == Model::kAceStep) return acestep_pack::ensure_cache(g, bundle);
    if (model.pack == Model::kMossSfx) return mosssfx_pack::ensure_cache(g, bundle);
    return sa3::ensure_cache(g, bundle);
}

}  // namespace open_diffusion::gguf_models

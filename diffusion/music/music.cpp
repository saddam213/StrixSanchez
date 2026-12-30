// The music models with a language model: which GGUF files they are, and the model behind sf_audio_*. See music.hpp.
#include "music.hpp"

#include "gguf.hpp"
#include "model_files.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace open_diffusion::music {

namespace {

std::string u8(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

}  // namespace

std::string family_of(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return std::string();
    };
    if (g.string_or("general.architecture", "") != "audiocpp") return no("it is not an audio.cpp GGUF file");
    const std::string fam = g.string_or("audiocpp.model_spec.family", "");
    if (fam == "heartmula") return is_heartmula(g, why) ? fam : std::string();
    if (fam == "ace_music") return is_acemusic(g, why) ? fam : std::string();
    if (fam == "yue2") return is_yue2(g, why) ? fam : std::string();
    return no("audio.cpp family \"" + fam + "\" is not a music model with a language model");
}

bool is_model(const fs::path& path, fs::path* file, std::string* why) {
    std::error_code ec;
    fs::path f = path;
    if (fs::is_directory(path, ec)) {
        if (fs::exists(path / ModelFiles::kConfigFile, ec) || fs::exists(path / "bundle.json", ec)) return false;
        std::vector<fs::path> ggufs;
        for (const auto& e : fs::directory_iterator(path, ec))
            if (e.is_regular_file(ec) && e.path().extension() == ".gguf") ggufs.push_back(e.path());
        if (ggufs.size() > 1) {
            // a YuE2 folder: its model GGUF beside its VAE GGUF (yue2-3b-*.gguf, yue2-vae-*.gguf); of two model
            // files the Q8_0 one (audio.cpp's default; the file itself is passed to load the other)
            int n = 0;
            bool q8 = false;
            for (const fs::path& p : ggufs) {
                const std::string name = u8(p.filename());
                if (name.rfind("yue2-", 0) != 0 || name.rfind("yue2-vae", 0) == 0) continue;
                ++n;
                if (!q8) f = p;
                if (name.find("q8_0") != std::string::npos) f = p, q8 = true;
            }
            if (n == 0 || (n > 1 && !q8)) {
                if (why) *why = "the folder has more than one GGUF file";
                return false;
            }
        } else if (ggufs.size() == 1) {
            f = ggufs.front();
        } else {
            if (why) *why = "the folder has no GGUF file";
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
    if (family_of(g, why).empty()) return false;
    if (file) *file = f;
    return true;
}

Model::Model(const fs::path& file, const MakeTokenizer& make_tokenizer, Options options) {
    auto g = std::make_shared<const gguf::File>(file);
    std::string why;
    const std::string fam = family_of(*g, &why);
    if (fam == "heartmula") gen_ = make_heartmula(g, make_tokenizer, options);
    else if (fam == "ace_music") gen_ = make_acemusic(g, make_tokenizer, options);
    else if (fam == "yue2") gen_ = make_yue2(g, make_tokenizer, options);
    else throw std::runtime_error(u8(file) + ": " + why);
}

Model::~Model() = default;

}  // namespace open_diffusion::music

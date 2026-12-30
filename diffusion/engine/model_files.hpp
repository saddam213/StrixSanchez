// A model's files, by name, from its folder, its model.config and its component folders, and the zip reader under
// model.config and the library's kernel archive.
//
// A model's files (ModelFiles): its small files (bundle.json, the schedules, the tables) from model.config, a zip in the
// model folder (pack-model.py), or loose in the folder; its weight files (is_weight_name) from the model folder or
// one of the component folders the caller names, checked against model.config's record of them (files.json).
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace open_diffusion {

class KernelStore;
namespace gguf { class File; }

// A zip archive in memory (the library's resource) or in a file (model.config, kept open): its central directory is
// read once, an entry is inflated (and its CRC checked) when it is asked for. Safe to use from several threads.
class ZipArchive {
public:
    ZipArchive();
    ~ZipArchive();
    ZipArchive(const ZipArchive&) = delete;
    ZipArchive& operator=(const ZipArchive&) = delete;

    // The archive at data (it must outlive this); "" or why not.
    std::string open_memory(const void* data, size_t size);
    // The archive in a file, read through miniz's read callback; "" or why not.
    std::string open_file(const std::filesystem::path& path);

    bool exists(const std::string& name) const;
    bool has_prefix(const std::string& prefix) const;
    // The entries' names, in name order.
    std::vector<std::string> names() const;
    // The entry's bytes; `what` names the archive in messages. Throws when the entry claims more than `most` bytes
    // (0: any size).
    std::vector<char> bytes(const std::string& name, const std::string& what, uint64_t most = 0);

private:
    struct State;
    std::unique_ptr<State> state_;
};

// A model's files. Two kinds, told apart by name (is_weight_name):
// - a weight file (transformer*.bin, text_*.bin, vae_decoder*.bin, vae_encoder*.bin, tokenizer*.json, mmproj*: a vision
//   tower's GGUF) is a file on
//   disk, looked for in the model folder first, then in each component folder in order. Where model.config records it,
//   the file found must hold at least the bytes the model uses, and the first and last MiB of them must hash to the
//   record's: a file of another model, or a truncated one, is refused by name, folder and problem.
// - any other file (bundle.json, config.json, preview.json, schedule_*.json, the tables) is an entry of model.config
//   when the folder has one, else a file in the model folder. model.config wins over a loose bundle.json beside it.
// A folder without model.config is today's layout: every file loose, no record, nothing checked.
// The archive's directory is read once and kept open; an entry is inflated each time it is asked for (low memory mode
// reads files again per request). Safe to use from several threads.
class ModelFiles {
public:
    static constexpr const char* kConfigFile = "model.config";
    static constexpr const char* kRecordEntry = "files.json";
    static constexpr const char* kRecordFormat = "strixflow-model-files-v1";
    static constexpr const char* kRecordFiles = "files";         // the weight files every load needs
    static constexpr const char* kRecordOptional = "optional";   // those only a feature reads (recorded_optional)
    static constexpr uint64_t kFingerprintBytes = 1u << 20;   // hashed at each end of a weight file's used bytes
    // The most an entry of model.config may hold when inflated: the largest of the packed models is 54 MB (a step
    // table); an entry that claims more is refused before anything is allocated for it.
    static constexpr uint64_t kMaxEntryBytes = uint64_t(256) << 20;

    // Opens the model folder (its model.config, if it has one) and remembers the component folders. Throws when
    // model.config cannot be read or its record does not parse.
    ModelFiles(const std::filesystem::path& dir, std::vector<std::filesystem::path> components);
    // A model folder, or a model in one GGUF file (sa3_pack.hpp: Stable Audio 3 in audio.cpp's GGUF, the file itself or a
    // folder holding it alone). A GGUF model has no files of its own beside the GGUF: its small files are the kernel
    // set's (kernels_dir, or the family's set in the library: bundle.json is its model_bundle.json, the schedules
    // its own), its weight files the packed cache beside the GGUF (made here at the first load: sa3::ensure_cache).
    ModelFiles(const std::filesystem::path& dir, std::vector<std::filesystem::path> components,
               const std::string& kernels_dir);
    // A model folder whose transformer comes from elsewhere (transformer_pack.hpp: a user's checkpoint packed into a
    // cache): each name of `overrides` (transformer.bin, transformer_host.bin, params.bin) is that file, wherever the
    // folder or its model.config has it, and model.config's record of it is not applied (the cache has its own).
    ModelFiles(const std::filesystem::path& dir, std::vector<std::filesystem::path> components,
               std::map<std::string, std::filesystem::path> overrides);
    ~ModelFiles();
    ModelFiles(const ModelFiles&) = delete;
    ModelFiles& operator=(const ModelFiles&) = delete;

    const std::filesystem::path& dir() const { return dir_; }
    // A GGUF model: its file (null otherwise), and the kernel set its small files come from.
    const std::shared_ptr<const gguf::File>& gguf() const { return gguf_; }
    const std::shared_ptr<const KernelStore>& gguf_kernels() const { return store_; }
    const std::vector<std::filesystem::path>& components() const { return components_; }
    bool packed() const { return zip_ != nullptr; }

    // Whether a name is a weight file's: a large file that stays loose beside model.config and may come from a
    // component folder.
    static bool is_weight_name(const std::string& name);
    // Whether a name is a bare file name (not empty, not . or .., no / \ or :): the only names a model's files may
    // have, so that none leads out of the model and component folders.
    static bool is_bare_name(const std::string& name);

    // Whether the model has the file (an entry of model.config, or a file where path() would look).
    bool exists(const std::string& name) const;
    // Whether model.config holds it.
    bool in_config(const std::string& name) const;
    // The file's bytes: model.config's entry, else the file on disk (path(name)).
    std::vector<char> bytes(const std::string& name) const;
    nlohmann::json json(const std::string& name) const;
    // A file's bytes as JSON; throws naming the file and where it is (model.config or the folder) when they do not
    // parse.
    nlohmann::json parse(const std::string& name, const std::vector<char>& data) const;
    // A file on disk: a weight file in the model folder or a component folder (checked against the record the first
    // time), any other in the model folder. Throws, naming the folders looked in, when there is none.
    std::filesystem::path path(const std::string& name) const;
    // A weight file in a sibling of the model folder ("../<other model>/text_encoder.bin", MiniMax-H3-Video's text.lm):
    // the file there if it exists, else the weight file of its name found as path() finds one. Any other form (an
    // absolute path, more levels) is only its file name, looked for as path() does.
    std::filesystem::path resolve(const std::string& relative) const;
    // The model folder and, if any, the component folders, for messages.
    std::string describe() const;
    // The weight files model.config records as needed (files.json "files"; none for a loose folder): a load finds and
    // checks each of them first.
    std::vector<std::string> recorded() const;
    // The weight files model.config records as optional (files.json "optional"): only a feature of the model reads
    // them (an edit's weights, an audio encoder). A folder without one loads with that feature off; one that is there
    // is checked as the needed ones are.
    std::vector<std::string> recorded_optional() const;
    bool is_optional(const std::string& name) const;

private:
    struct Record {
        uint64_t bytes = 0;
        std::string head, tail;   // SHA-256 of the first and the last kFingerprintBytes of the used bytes, hex
        bool optional = false;    // recorded under "optional"
    };

    std::filesystem::path find(const std::string& name) const;   // empty when there is none
    void check(const std::string& name, const std::filesystem::path& file) const;
    // Throws unless name is a bare file name (is_bare_name).
    void check_name(const std::string& name) const;
    // The model folder's model.config, for messages.
    std::string config_path() const;

    std::filesystem::path dir_;
    std::vector<std::filesystem::path> components_;
    std::unique_ptr<ZipArchive> zip_;
    // a GGUF model (gguf()): the file, the kernel set of its small files, the cache of its packed weights (dir_)
    std::shared_ptr<const gguf::File> gguf_;
    std::shared_ptr<const KernelStore> store_;
    std::string store_bundle_ = "model_bundle.json";   // bundle.json's name in the kernel set (gguf_models.hpp)
    std::string store_name(const std::string& name) const;
    std::map<std::string, Record> records_;
    std::map<std::string, std::filesystem::path> overrides_;
    mutable std::mutex checked_mutex_;
    mutable std::map<std::string, std::filesystem::path> checked_;   // name -> the file that passed the check
};

// What a model folder holds, from its model.config or loose bundle.json ("kind"): 1 image, 2 audio, 3 video, 0 none
// (no bundle: a language model's folder, or no model). A GGUF model (the file, or a folder of it alone) is 2 (audio). Throws when the bundle cannot be read or names a kind this
// library does not know (a newer model).
int model_kind(const std::filesystem::path& dir);

// A path as UTF-8, for messages (path::string() is the ANSI code page's, which may not hold the name).
inline std::string path_utf8(const std::filesystem::path& path) {
    const auto s = path.u8string();
    return std::string(s.begin(), s.end());
}

}  // namespace open_diffusion

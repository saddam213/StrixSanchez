// A model's files and the zip reader. See model_files.hpp.
#include "model_files.hpp"

#include "gguf.hpp"
#include "kernel_store.hpp"
#include "gguf_models.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>

#include "../third_party/miniz/miniz.h"

#pragma comment(lib, "bcrypt.lib")

namespace fs = std::filesystem;

namespace open_diffusion {

struct ZipArchive::State {
    mz_zip_archive zip{};
    bool open = false;
    HANDLE file = INVALID_HANDLE_VALUE;
    std::map<std::string, mz_uint> entries;
    std::mutex mutex;

    ~State() {
        if (open) mz_zip_reader_end(&zip);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }

    void index() {
        const mz_uint count = mz_zip_reader_get_num_files(&zip);
        for (mz_uint i = 0; i < count; ++i) {
            mz_zip_archive_file_stat stat;
            if (mz_zip_reader_file_stat(&zip, i, &stat) && !stat.m_is_directory) entries[stat.m_filename] = i;
        }
    }

    // miniz's read callback: n bytes at file_ofs (positioned reads, so no seek is shared between calls)
    static size_t read_file(void* opaque, mz_uint64 file_ofs, void* buf, size_t n) {
        auto* self = static_cast<State*>(opaque);
        size_t done = 0;
        while (done < n) {
            OVERLAPPED at{};
            const mz_uint64 pos = file_ofs + done;
            at.Offset = static_cast<DWORD>(pos);
            at.OffsetHigh = static_cast<DWORD>(pos >> 32);
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(n - done, 1u << 30));
            DWORD got = 0;
            if (!ReadFile(self->file, static_cast<char*>(buf) + done, chunk, &got, &at) || got == 0) break;
            done += got;
        }
        return done;
    }
};

ZipArchive::ZipArchive() : state_(std::make_unique<State>()) {}

ZipArchive::~ZipArchive() = default;

std::string ZipArchive::open_memory(const void* data, size_t size) {
    State& s = *state_;
    if (!mz_zip_reader_init_mem(&s.zip, data, size, 0))
        return std::string("it is damaged: ") + mz_zip_get_error_string(mz_zip_get_last_error(&s.zip));
    s.open = true;
    s.index();
    return {};
}

std::string ZipArchive::open_file(const fs::path& path) {
    State& s = *state_;
    s.file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    if (s.file == INVALID_HANDLE_VALUE) return "it cannot be opened";
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(s.file, &size)) return "its size cannot be read";
    s.zip.m_pRead = &State::read_file;
    s.zip.m_pIO_opaque = &s;
    if (!mz_zip_reader_init(&s.zip, static_cast<mz_uint64>(size.QuadPart), 0))
        return std::string("it is not a zip archive or is damaged: ") +
               mz_zip_get_error_string(mz_zip_get_last_error(&s.zip));
    s.open = true;
    s.index();
    return {};
}

bool ZipArchive::exists(const std::string& name) const { return state_->entries.count(name) != 0; }

std::vector<std::string> ZipArchive::names() const {
    std::vector<std::string> out;
    for (const auto& [name, index] : state_->entries) out.push_back(name);
    return out;
}

bool ZipArchive::has_prefix(const std::string& prefix) const {
    auto it = state_->entries.lower_bound(prefix);
    return it != state_->entries.end() && it->first.rfind(prefix, 0) == 0;
}

std::vector<char> ZipArchive::bytes(const std::string& name, const std::string& what, uint64_t most) {
    State& s = *state_;
    auto it = s.entries.find(name);
    if (it == s.entries.end()) throw std::runtime_error(what + " has no " + name);
    std::lock_guard<std::mutex> lock(s.mutex);
    mz_zip_archive_file_stat stat;
    if (!mz_zip_reader_file_stat(&s.zip, it->second, &stat)) throw std::runtime_error(what + " cannot read " + name);
    // the size an entry claims is allocated before anything is inflated: an archive of a download says it
    if (most != 0 && stat.m_uncomp_size > most)
        throw std::runtime_error(what + ": its entry " + name + " claims " + std::to_string(stat.m_uncomp_size) +
                                 " bytes, more than the " + std::to_string(most) + " an entry may hold");
    std::vector<char> data(static_cast<size_t>(stat.m_uncomp_size));
    if (!mz_zip_reader_extract_to_mem(&s.zip, it->second, data.data(), data.size(), 0))
        throw std::runtime_error(what + " cannot inflate " + name + ": " +
                                 mz_zip_get_error_string(mz_zip_get_last_error(&s.zip)));
    return data;
}

namespace {

// SHA-256 of n bytes of the file from offset, as lowercase hex (Windows CNG).
std::string sha256_range(const fs::path& file, uint64_t offset, uint64_t n) {
    std::ifstream f(file, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path_utf8(file));
    std::vector<char> data(static_cast<size_t>(n));
    f.seekg(static_cast<std::streamoff>(offset));
    if (!f.read(data.data(), static_cast<std::streamsize>(n))) throw std::runtime_error("cannot read " + path_utf8(file));
    BCRYPT_ALG_HANDLE alg = nullptr;
    unsigned char digest[32];
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0)
        throw std::runtime_error("SHA-256 is not available");
    const NTSTATUS status = BCryptHash(alg, nullptr, 0, reinterpret_cast<PUCHAR>(data.data()), static_cast<ULONG>(n),
                                       digest, sizeof(digest));
    BCryptCloseAlgorithmProvider(alg, 0);
    if (status != 0) throw std::runtime_error("SHA-256 failed");
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (unsigned char b : digest) {
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    return out;
}

}  // namespace

ModelFiles::ModelFiles(const fs::path& dir, std::vector<fs::path> components)
    : dir_(dir), components_(std::move(components)) {
    std::error_code ec;
    const fs::path config = dir_ / kConfigFile;
    if (!fs::is_regular_file(config, ec)) return;
    auto zip = std::make_unique<ZipArchive>();
    const std::string why = zip->open_file(config);
    if (!why.empty()) throw std::runtime_error(path_utf8(config) + ": " + why);
    zip_ = std::move(zip);
    if (!zip_->exists(kRecordEntry)) return;
    const std::vector<char> text = zip_->bytes(kRecordEntry, path_utf8(config), kMaxEntryBytes);
    const nlohmann::json record = nlohmann::json::parse(text.begin(), text.end(), nullptr, false);
    if (!record.is_object() || record.value("format", std::string()) != kRecordFormat || !record.contains("files"))
        throw std::runtime_error(path_utf8(config) + ": its " + kRecordEntry + " is not format " + kRecordFormat);
    // "files": the weight files every load needs; "optional": those only a feature of the model reads (a StrixFlow.dll
    // released before them reads "files" only, so a folder without them still loads there)
    for (const char* key : {kRecordFiles, kRecordOptional}) {
        if (!record.contains(key)) continue;
        if (!record.at(key).is_object())
            throw std::runtime_error(path_utf8(config) + ": its " + kRecordEntry + " \"" + key + "\" is not an object");
        const bool optional = std::string(key) == kRecordOptional;
        for (const auto& [name, f] : record.at(key).items()) {
            if (!is_bare_name(name))
                throw std::runtime_error(path_utf8(config) + ": its " + kRecordEntry + " records the file \"" + name +
                                         "\", which is not a bare file name");
            if (records_.count(name))
                throw std::runtime_error(path_utf8(config) + ": its " + kRecordEntry + " records the file " + name +
                                         " twice");
            Record r;
            try {
                r.bytes = f.at("bytes").get<uint64_t>();
                r.head = f.at("head").get<std::string>();
                r.tail = f.at("tail").get<std::string>();
            } catch (const nlohmann::json::exception& e) {
                throw std::runtime_error(path_utf8(config) + ": its " + kRecordEntry + " entry of " + name + ": " + e.what());
            }
            r.optional = optional;
            records_[name] = std::move(r);
        }
    }
}

ModelFiles::ModelFiles(const fs::path& dir, std::vector<fs::path> components, const std::string& kernels_dir)
    : components_(std::move(components)) {
    fs::path file;
    gguf_models::Model model;
    if (!gguf_models::is_model(dir, &file, &model)) {
        // a model folder as it always was
        ModelFiles plain(dir, components_);
        dir_ = plain.dir_;
        zip_ = std::move(plain.zip_);
        records_ = std::move(plain.records_);
        return;
    }
    gguf_ = std::make_shared<const gguf::File>(file);
    std::string why;
    const std::string family = model.family;
    store_bundle_ = model.bundle;
    if (!kernels_dir.empty()) {
        store_ = folder_kernels(fs::u8path(kernels_dir));
    } else {
        store_ = embedded_kernels(family, &why);
        if (!store_) throw std::runtime_error(path_utf8(file) + ": no kernel set of " + family + " in StrixFlow.dll: " + why);
    }
    if (!store_->exists(store_bundle_))
        throw std::runtime_error(store_->describe() + " has no " + store_bundle_ + ": it is not a kernel set of this GGUF model");
    const nlohmann::json bundle = store_->json(store_bundle_);
    if (bundle.value("family", std::string()) != family)
        throw std::runtime_error(store_->describe() + " is " + bundle.value("family", std::string("?")) +
                                 "'s kernel set, the model is " + family);
    // the packed weights, made from the GGUF the first time (a minute), then found again
    dir_ = gguf_models::ensure_cache(gguf_, model, bundle);
}

ModelFiles::ModelFiles(const fs::path& dir, std::vector<fs::path> components, std::map<std::string, fs::path> overrides)
    : ModelFiles(dir, std::move(components)) {
    for (const auto& [name, file] : overrides) check_name(name);
    overrides_ = std::move(overrides);
}

// A GGUF model's small file in its kernel set: bundle.json is its model bundle there (model_bundle.json, or
// model_bundle_<variant>.json for a set that serves more than one model), every other its own name
std::string ModelFiles::store_name(const std::string& name) const {
    return name == "bundle.json" ? store_bundle_ : name;
}

ModelFiles::~ModelFiles() = default;

bool ModelFiles::is_weight_name(const std::string& name) {
    // "mmproj": a vision tower's GGUF of another download (Qwen-Image 2.1's edits read Qwen3-VL-8B's, the
    // stable-diffusion.cpp entry's file), found in a component folder
    static const char* const prefixes[] = {"transformer", "text_encoder", "text_embeddings", "text_refiner",
                                           "text_projection", "vae_decoder", "vae_encoder", "tokenizer", "mmproj"};
    if (name.find_first_of("/\\") != std::string::npos) return false;
    return std::any_of(std::begin(prefixes), std::end(prefixes),
                       [&](const char* p) { return name.rfind(p, 0) == 0; });
}

bool ModelFiles::is_bare_name(const std::string& name) {
    return !name.empty() && name != "." && name != ".." && name.find_first_of("/\\:") == std::string::npos;
}

void ModelFiles::check_name(const std::string& name) const {
    if (!is_bare_name(name))
        throw std::runtime_error("the model " + path_utf8(dir_) + " names the file \"" + name +
                                 "\": a model's files are bare file names in its folder");
}

std::string ModelFiles::config_path() const { return path_utf8(dir_ / kConfigFile); }

bool ModelFiles::in_config(const std::string& name) const {
    if (overrides_.count(name)) return false;
    if (store_) return !is_weight_name(name) && name != "params.bin" && store_->exists(store_name(name));
    return zip_ && zip_->exists(name);
}

fs::path ModelFiles::find(const std::string& name) const {
    check_name(name);
    std::error_code ec;
    if (!overrides_.empty()) {
        auto it = overrides_.find(name);
        if (it != overrides_.end()) return fs::is_regular_file(it->second, ec) ? it->second : fs::path();
    }
    if (fs::is_regular_file(dir_ / name, ec)) return dir_ / name;
    if (!is_weight_name(name)) return {};
    for (const fs::path& c : components_)
        if (fs::is_regular_file(c / name, ec)) return c / name;
    return {};
}

bool ModelFiles::exists(const std::string& name) const { return in_config(name) || !find(name).empty(); }

void ModelFiles::check(const std::string& name, const fs::path& file) const {
    if (overrides_.count(name)) return;
    auto it = records_.find(name);
    if (it == records_.end()) return;
    {
        std::lock_guard<std::mutex> lock(checked_mutex_);
        auto done = checked_.find(name);
        if (done != checked_.end() && done->second == file) return;
    }
    const Record& r = it->second;
    const auto where = [&] { return name + " in " + path_utf8(file.parent_path()); };   // made only to throw
    std::error_code ec;
    const uint64_t size = fs::file_size(file, ec);
    if (ec) throw std::runtime_error(where() + " cannot be read");
    if (size < r.bytes)
        throw std::runtime_error(where() + " is too short: the model uses its first " + std::to_string(r.bytes) +
                                 " bytes, the file has " + std::to_string(size) + " (truncated, or another model's file)");
    const uint64_t n = std::min<uint64_t>(kFingerprintBytes, r.bytes);
    if (sha256_range(file, 0, n) != r.head || sha256_range(file, r.bytes - n, n) != r.tail)
        throw std::runtime_error(where() + " is not the file this model was packed with: the fingerprint of the " +
                                 std::to_string(r.bytes) + " bytes it uses differs (another model's " + name +
                                 ", or a damaged file)");
    std::lock_guard<std::mutex> lock(checked_mutex_);
    checked_[name] = file;
}

fs::path ModelFiles::path(const std::string& name) const {
    const fs::path file = find(name);
    if (file.empty()) {
        if (!is_weight_name(name))
            throw std::runtime_error(name + " is not in " + (packed() ? config_path() + " or " : std::string()) +
                                     "the model folder " + path_utf8(dir_));
        throw std::runtime_error(name + " is missing: it is not in " + describe());
    }
    check(name, file);
    return file;
}

fs::path ModelFiles::resolve(const std::string& relative) const {
    // "../<folder>/<weight name>": a sibling model's file; anything else is its file name only
    const fs::path given(relative);
    std::vector<std::string> parts;
    for (const fs::path& p : given) parts.push_back(p.string());
    const std::string name = given.filename().string();
    if (!given.has_root_name() && !given.has_root_directory() && parts.size() == 3 && parts[0] == ".." &&
        is_bare_name(parts[1]) && is_bare_name(parts[2]) && is_weight_name(parts[2])) {
        std::error_code ec;
        const fs::path there = (dir_ / ".." / parts[1] / parts[2]).lexically_normal();
        if (fs::is_regular_file(there, ec)) {
            check(name, there);
            return there;
        }
    }
    return path(name);
}

std::vector<char> ModelFiles::bytes(const std::string& name) const {
    check_name(name);
    if (store_ && in_config(name)) return store_->bytes(store_name(name));
    if (in_config(name)) return zip_->bytes(name, config_path(), kMaxEntryBytes);
    const fs::path file = path(name);
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path_utf8(file));
    std::vector<char> data(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    if (!f.read(data.data(), static_cast<std::streamsize>(data.size()))) throw std::runtime_error("cannot read " + path_utf8(file));
    return data;
}

nlohmann::json ModelFiles::json(const std::string& name) const {
    return parse(name, bytes(name));
}

nlohmann::json ModelFiles::parse(const std::string& name, const std::vector<char>& data) const {
    try {
        return nlohmann::json::parse(data.begin(), data.end());
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(name + " of " + (store_ ? store_->describe() : in_config(name) ? config_path() : path_utf8(dir_)) +
                                 " does not parse: " + e.what());
    }
}

std::string ModelFiles::describe() const {
    if (gguf_) return "the model " + path_utf8(gguf_->path()) + " (its packed weights in " + path_utf8(dir_) + ")";
    std::string s = "the model folder " + path_utf8(dir_);
    if (components_.empty()) return s + " (no component folders given)";
    s += " or the component folders";
    for (size_t i = 0; i < components_.size(); ++i) s += (i ? ", " : " ") + path_utf8(components_[i]);
    return s;
}

std::vector<std::string> ModelFiles::recorded() const {
    std::vector<std::string> names;
    for (const auto& [name, r] : records_)
        if (!r.optional && !overrides_.count(name)) names.push_back(name);
    return names;
}

std::vector<std::string> ModelFiles::recorded_optional() const {
    std::vector<std::string> names;
    for (const auto& [name, r] : records_)
        if (r.optional && !overrides_.count(name)) names.push_back(name);
    return names;
}

bool ModelFiles::is_optional(const std::string& name) const {
    auto it = records_.find(name);
    return it != records_.end() && it->second.optional;
}

int model_kind(const fs::path& dir) {
    std::error_code ec;
    // a model in one GGUF file: Stable Audio 3, a song's model
    gguf_models::Model model;
    if (gguf_models::is_model(dir, nullptr, &model)) return model.kind;
    if (!fs::is_directory(dir, ec)) return 0;
    const ModelFiles files(dir, {});
    if (!files.exists("bundle.json")) return 0;
    const std::string kind = files.json("bundle.json").value("kind", std::string());
    if (kind == "audio") return 2;
    if (kind == "video") return 3;
    if (kind.empty() || kind == "image") return 1;
    throw std::runtime_error("bundle.json of " + path_utf8(dir) + " is a model of kind \"" + kind +
                             "\", which this StrixFlow.dll does not run (a newer model?)");
}

}  // namespace open_diffusion

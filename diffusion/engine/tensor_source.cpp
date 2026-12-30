// A user's transformer checkpoint (safetensors or GGUF), mapped. See tensor_source.hpp.
#include "tensor_source.hpp"

#include "gguf.hpp"
#include "model_files.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <regex>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::tensors {

float e4m3_to_float(uint8_t v) {
    const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    if (e == 15 && m == 7) return NAN;
    const float x = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(static_cast<float>(8 + m), e - 10);
    return s ? -x : x;
}

float e5m2_to_float(uint8_t v) { return gguf::half_to_float(static_cast<uint16_t>(v) << 8); }

struct Source::Mapped {
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
    const uint8_t* data = nullptr;
    uint64_t size = 0;

    explicit Mapped(const fs::path& path) {
        const std::string what = path_utf8(path);
        file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error(what + " cannot be opened");
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(file, &s)) {
            release();
            throw std::runtime_error(what + ": its size cannot be read");
        }
        size = static_cast<uint64_t>(s.QuadPart);
        if (size < 16) {
            release();
            throw std::runtime_error(what + " is too short to be a model file");
        }
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping) data = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!data) {
            release();
            throw std::runtime_error(what + " cannot be mapped");
        }
    }
    ~Mapped() { release(); }
    void release() {
        if (data) UnmapViewOfFile(data);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        data = nullptr;
        mapping = nullptr;
        file = INVALID_HANDLE_VALUE;
    }
};

namespace {

bool is_gguf(const fs::path& p) {
    char magic[4] = {};
    std::ifstream s(p, std::ios::binary);
    s.read(magic, 4);
    return s && std::memcmp(magic, "GGUF", 4) == 0;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// The shards of the set a file of "<name>-00001-of-00003.safetensors" is part of; just the file otherwise.
std::vector<fs::path> shard_set(const fs::path& file) {
    static const std::regex pat(R"((.*)-([0-9]+)-of-([0-9]+)\.safetensors)", std::regex::icase);
    std::smatch m;
    const std::string name = path_utf8(file.filename());
    if (!std::regex_match(name, m, pat)) return {file};
    const std::string stem = m[1], width = m[2], total = m[3];
    const int n = std::stoi(total);
    if (n <= 0 || n > 1000) return {file};
    std::vector<fs::path> out;
    for (int i = 1; i <= n; ++i) {
        std::string idx = std::to_string(i);
        idx = std::string(width.size() > idx.size() ? width.size() - idx.size() : 0, '0') + idx;
        const fs::path p = file.parent_path() / fs::u8path(stem + "-" + idx + "-of-" + total + ".safetensors");
        std::error_code ec;
        if (!fs::is_regular_file(p, ec))
            throw std::runtime_error(path_utf8(file) + " is shard " + m[2].str() + " of " + total + ", and " +
                                     path_utf8(p.filename()) + " is not beside it");
        out.push_back(p);
    }
    return out;
}

// The files of a folder: its index's shards, else every *.safetensors, else its one GGUF.
std::vector<fs::path> folder_files(const fs::path& dir, bool* gguf) {
    std::error_code ec;
    std::vector<fs::path> index, st, gg;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        const std::string n = lower(path_utf8(e.path().filename()));
        if (n.size() > 22 && n.substr(n.size() - 22) == ".safetensors.index.json") index.push_back(e.path());
        else if (e.path().extension() == ".safetensors") st.push_back(e.path());
        else if (e.path().extension() == ".gguf") gg.push_back(e.path());
    }
    *gguf = false;
    if (index.size() == 1) {
        std::ifstream f(index[0], std::ios::binary);
        const json j = json::parse(f, nullptr, false);
        if (!j.is_object() || !j.contains("weight_map") || !j.at("weight_map").is_object())
            throw std::runtime_error(path_utf8(index[0]) + " is not a safetensors index (no weight_map)");
        std::set<std::string> names;
        for (auto& [k, v] : j.at("weight_map").items())
            if (v.is_string()) names.insert(v.get<std::string>());
        std::vector<fs::path> out;
        for (const auto& n : names) {
            // a bare file name beside the index, nothing that leads out of the folder
            if (n.empty() || n == "." || n == ".." || n.find_first_of("/\\:") != std::string::npos)
                throw std::runtime_error(path_utf8(index[0]) + " names the shard \"" + n + "\"");
            out.push_back(dir / fs::u8path(n));
        }
        return out;
    }
    if (index.size() > 1) throw std::runtime_error(path_utf8(dir) + " holds more than one safetensors index");
    if (!st.empty()) {
        std::sort(st.begin(), st.end());
        return st;
    }
    if (gg.size() == 1) {
        *gguf = true;
        return gg;
    }
    throw std::runtime_error(path_utf8(dir) + " holds no safetensors file" +
                             (gg.size() > 1 ? " and more than one GGUF file" : " or GGUF file"));
}

}  // namespace

Source::Source(const fs::path& path) : path_(path) {
    std::error_code ec;
    bool gguf = false;
    if (fs::is_directory(path, ec)) {
        files_ = folder_files(path, &gguf);
    } else if (fs::is_regular_file(path, ec)) {
        const std::string n = lower(path_utf8(path.filename()));
        if (is_gguf(path)) {
            gguf = true;
            files_ = {path};
        } else if (n.size() > 22 && n.substr(n.size() - 22) == ".safetensors.index.json") {
            files_ = folder_files(path.parent_path(), &gguf);
        } else {
            files_ = shard_set(path);
        }
    } else {
        throw std::runtime_error(path_utf8(path) + " does not exist");
    }
    if (gguf) {
        gguf_ = std::make_shared<const gguf::File>(files_[0]);
        for (const std::string& key : {"general.architecture", "general.name"})
            if (gguf_->has(key)) metadata_[key] = gguf_->string_or(key, "");
        for (const std::string& name : gguf_->tensor_names()) {
            const gguf::Tensor& t = gguf_->tensor(name);
            Info i;
            i.shape = t.shape;
            i.count = t.count();
            i.ggml = t.type;
            i.type = gguf::type_label(t.type);
            i.offset = t.offset;
            i.bytes = t.bytes;
            uint64_t values = 0, bytes = 0;
            if (gguf::block_of(t.type, &values, &bytes)) i.block = values;
            else i.problem = "GGML type " + i.type + " is not read (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, "
                             "Q3_K, Q4_K, Q5_K and Q6_K are)";
            tensors_[name] = std::move(i);
        }
        return;
    }
    for (const fs::path& f : files_) open_safetensors(f);
    // ComfyUI's per-tensor scales of FP8 weights: "<module>.scale_weight" (a "scaled_fp8" file) or
    // "<module>.weight_scale" (its newer quantized files), one value each
    for (auto& [name, i] : tensors_) {
        if (i.type != "F8_E4M3" && i.type != "F8_E5M2") continue;
        if (name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0) continue;
        const std::string module = name.substr(0, name.size() - 7);
        for (const std::string& s : {module + ".scale_weight", module + ".weight_scale"}) {
            auto it = tensors_.find(s);
            if (it == tensors_.end()) continue;
            if (it->second.count != 1)
                i.problem = "an FP8 weight with " + std::to_string(it->second.count) + " scales (" + s +
                            ", a block-scaled quantization) is not read; per-tensor scaled FP8 is";
            else if (it->second.type != "F32" && it->second.type != "BF16" && it->second.type != "F16")
                i.problem = "its scale " + s + " is of type " + it->second.type;
            else
                i.scale = s;
            break;
        }
    }
    // torchao's FP8 of a module (unsloth's FP8 files): "<module>._weight_qdata" and "<module>._weight_scale", one
    // scale per row ([out, 1], the metadata's "PerRow" granularity) or one for the tensor; seen as "<module>.weight"
    std::vector<std::pair<std::string, Info>> added;
    for (const auto& [name, i] : tensors_) {
        static const std::string q = "._weight_qdata";
        if (name.size() <= q.size() || name.compare(name.size() - q.size(), q.size(), q) != 0) continue;
        const std::string module = name.substr(0, name.size() - q.size());
        if (tensors_.count(module + ".weight")) continue;
        Info w = i;
        auto s = tensors_.find(module + "._weight_scale");
        const uint64_t rows = i.shape.empty() ? 1 : static_cast<uint64_t>(i.shape[0]);
        auto meta = metadata_.find(module + ".weight");
        const bool per_row_named = meta != metadata_.end() && meta->second.find("PerRow") != std::string::npos;
        if (i.type != "F8_E4M3" && i.type != "F8_E5M2") {
            w.problem = "torchao's quantized " + i.type + " weights are not read (its FP8 ones are)";
        } else if (s == tensors_.end()) {
            w.problem = "it has no " + module + "._weight_scale";
        } else if (s->second.type != "F32" && s->second.type != "BF16" && s->second.type != "F16") {
            w.problem = "its scale " + s->first + " is of type " + s->second.type;
        } else if (s->second.count == 1) {
            w.scale = s->first;
        } else if (s->second.count == rows && per_row_named) {
            w.scale = s->first;
            w.scale_rows = true;
        } else {
            w.problem = "an FP8 weight with " + std::to_string(s->second.count) + " scales (" + s->first +
                        ", not one per row) is not read; per-tensor and per-row scaled FP8 are";
        }
        added.emplace_back(module + ".weight", std::move(w));
    }
    for (auto& [name, i] : added) tensors_[name] = std::move(i);
}

Source::~Source() = default;

void Source::open_safetensors(const fs::path& file) {
    auto m = std::make_unique<Mapped>(file);
    const std::string what = path_utf8(file);
    uint64_t header = 0;
    std::memcpy(&header, m->data, 8);
    if (header > m->size - 8 || header > (uint64_t(100) << 20))
        throw std::runtime_error(what + " is not a safetensors file (its header is damaged)");
    const json head = json::parse(m->data + 8, m->data + 8 + header, nullptr, false);
    if (!head.is_object()) throw std::runtime_error(what + " is not a safetensors file (its header does not parse)");
    const uint64_t base = 8 + header, data_bytes = m->size - base;
    const int index = static_cast<int>(maps_.size());
    static const std::map<std::string, uint64_t> widths = {
        {"BOOL", 1}, {"U8", 1}, {"I8", 1}, {"F8_E4M3", 1}, {"F8_E5M2", 1}, {"F8_E8M0", 1}, {"U16", 2}, {"I16", 2},
        {"F16", 2}, {"BF16", 2}, {"U32", 4}, {"I32", 4}, {"F32", 4}, {"U64", 8}, {"I64", 8}, {"F64", 8}};
    for (auto& [name, t] : head.items()) {
        if (name == "__metadata__") {
            if (t.is_object())
                for (auto& [k, v] : t.items()) metadata_[k] = v.is_string() ? v.get<std::string>() : v.dump();
            continue;
        }
        const std::runtime_error bad(what + ": its tensor " + name + " is not a safetensors entry");
        if (!t.is_object() || !t.contains("dtype") || !t.at("dtype").is_string() || !t.contains("shape") ||
            !t.at("shape").is_array() || !t.contains("data_offsets") || !t.at("data_offsets").is_array() ||
            t.at("data_offsets").size() != 2 || !t.at("data_offsets")[0].is_number_unsigned() ||
            !t.at("data_offsets")[1].is_number_unsigned())
            throw bad;
        Info i;
        i.type = t.at("dtype").get<std::string>();
        i.file = index;
        const uint64_t begin = t.at("data_offsets")[0].get<uint64_t>(), end = t.at("data_offsets")[1].get<uint64_t>();
        if (begin > end || end > data_bytes) throw std::runtime_error(what + ": the tensor " + name + " lies past the end of the file");
        uint64_t count = 1;
        for (const auto& d : t.at("shape")) {
            if (!d.is_number_unsigned() || d.get<uint64_t>() > static_cast<uint64_t>(INT_MAX)) throw bad;
            const uint64_t v = d.get<uint64_t>();
            if (v != 0 && count > UINT64_MAX / v) throw bad;
            count *= v;
            i.shape.push_back(static_cast<int64_t>(v));
        }
        i.count = count;
        i.offset = base + begin;
        i.bytes = end - begin;
        auto w = widths.find(i.type);
        if (w == widths.end() || count > UINT64_MAX / w->second || count * w->second != i.bytes)
            throw std::runtime_error(what + ": the tensor " + name + " does not hold the data of its shape and type");
        static const std::set<std::string> read = {"F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"};
        if (!read.count(i.type))
            i.problem = "its type " + i.type + " is not read (F32, F16, BF16, F8_E4M3 and F8_E5M2 are)";
        if (tensors_.count(name)) throw std::runtime_error(what + ": the tensor " + name + " is in two of its shards");
        tensors_[name] = std::move(i);
    }
    maps_.push_back(std::move(m));
}

const Info& Source::info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error(path_utf8(path_) + " has no tensor " + name);
    return it->second;
}

void Source::read(const std::string& name, uint64_t first, uint64_t count, float* dst) const {
    const Info& i = info(name);
    if (!i.problem.empty()) throw std::runtime_error(path_utf8(path_) + ": the tensor " + name + ": " + i.problem);
    if (first > i.count || count > i.count - first || first % i.block || count % i.block)
        throw std::runtime_error(path_utf8(path_) + ": a read of the tensor " + name + " outside it or across its blocks");
    if (gguf_) {
        uint64_t values = 0, bytes = 0;
        gguf::block_of(i.ggml, &values, &bytes);
        gguf::dequantize(i.ggml, gguf_->data(gguf_->tensor(name)) + first / values * bytes, count, dst);
        return;
    }
    const uint8_t* p = maps_[static_cast<size_t>(i.file)]->data + i.offset;
    if (i.type == "F32") {
        std::memcpy(dst, p + first * 4, static_cast<size_t>(count) * 4);
    } else if (i.type == "BF16") {
        for (uint64_t k = 0; k < count; ++k) {
            uint16_t h;
            std::memcpy(&h, p + 2 * (first + k), 2);
            dst[k] = gguf::bf16_to_float(h);
        }
    } else if (i.type == "F16") {
        for (uint64_t k = 0; k < count; ++k) {
            uint16_t h;
            std::memcpy(&h, p + 2 * (first + k), 2);
            dst[k] = gguf::half_to_float(h);
        }
    } else {
        const bool e4 = i.type == "F8_E4M3";
        float scale = 1.f;
        std::vector<float> row_scales;
        const uint64_t inner = i.shape.empty() ? 1 : i.count / std::max<uint64_t>(1, static_cast<uint64_t>(i.shape[0]));
        if (!i.scale.empty() && i.scale_rows) {
            row_scales = floats(i.scale);
        } else if (!i.scale.empty()) {
            float s[1];
            read(i.scale, 0, 1, s);
            scale = s[0];
        }
        for (uint64_t k = 0; k < count; ++k) {
            const uint8_t v = p[first + k];
            const float x = e4 ? e4m3_to_float(v) : e5m2_to_float(v);
            dst[k] = i.scale.empty() ? x : x * (i.scale_rows ? row_scales[static_cast<size_t>((first + k) / inner)] : scale);
        }
    }
}

std::vector<float> Source::floats(const std::string& name) const {
    std::vector<float> out(static_cast<size_t>(info(name).count));
    read(name, 0, out.size(), out.data());
    return out;
}

}  // namespace open_diffusion::tensors

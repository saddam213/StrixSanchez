// LoRA for the diffusion engine: the adapters of safetensors files, merged into the packed weights.
//
// The NPU kernels are fixed, so an adapter cannot run as extra layers: the update it makes to a weight is added to
// that weight. The weights are packed for dit_gemm (kernels/open_kernels/designs/dit_gemm/pack.py): B = W^T as
// [K inputs, N outputs], blocks of 8 inputs of one output sharing an exponent byte with 8 int8 mantissas
// (bfp16ebs8), tiles of 64 x 128 column-major. A block is decoded, the update added and the block encoded again with
// the encoder of pack.py, so a weight that no adapter touches keeps its bytes.
//
// Where a module's rows and columns are in the packed weights is a lora_map.json (Map: the kernel set's, else the
// model folder's), written from the planner's packing by kernels/utilities/dit-chain/lora_map.py: fused q | k | v,
// SwiGLU tiles, permuted heads, zero padding, the biases on a ones row and the other layouts of a model's keys are all
// in it, so nothing here knows a model.
//
// Every kind of adapter is a dense update of a Linear's [out, in] weight, made one output row at a time where it is
// merged (Delta, row()):
//   pair    LoRA: scale * up @ down (lora_A / lora_B, lora_down / lora_up, a 2-D lora_mid folded into up)
//   loha    LyCORIS LoHa: scale * (w1_a @ w1_b) * (w2_a @ w2_b), element by element
//   lokr    LyCORIS LoKr: scale * kron(w1, w2), either factor full or a low-rank a @ b
//   diff    a full difference (.diff; .diff_b, .b_norm for a bias and .w_norm for a norm's weight as 1-wide rows)
// and DoRA (.dora_scale, .magnitude: one value per output) rescales a row of W + update as LyCORIS does, which needs
// the row of W: it is decoded from the packed blocks. scale is strength * alpha / rank for a pair (alpha: the
// module's .alpha, else the file's, else the rank; or the module's .scale), strength * alpha / rank of w1_b (LoHa) or
// of the low-rank factor (LoKr; 1 when both are full or there is no alpha) and strength for a diff, as
// stable-diffusion.cpp has them.
//
// Keys: the module with any of the usual prefixes (diffusers' transformer., ComfyUI's diffusion_model., kohya's
// lora_unet_, LyCORIS's lycoris_, PEFT's base_model.model.) and its tensors' suffixes in any of their spellings.
// Modules of text encoders and the VAE, convolution factors (Tucker cores, 4-D weights) and DoRA on the inputs are
// skipped; each is counted by why.
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "full_speed.hpp"

namespace open_diffusion::lora {

// A run of a module's inputs (or outputs) in a packed weight: index src + j is at dst + j * step, j < count.
struct Run {
    int src = 0, dst = 0, count = 0, step = 1;
};

// Where a module's weight [out, in] is in one packed weight of K inputs and N outputs.
struct Place {
    std::string weight;
    int K = 0, N = 0;
    std::vector<Run> rows, cols;
};

struct Module {
    int out = 0, in = 0;
    std::vector<Place> place;
};

// A lora_map.json: module (dots as '_', no prefix) -> its places; an entry with "{n}" stands for every
// block n of its "n" range. A vector (a bias, a norm's weight) is "<module>.bias" / "<module>.weight", in 1.
class Map {
public:
    static Map read(const std::filesystem::path& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path.string());
        return parse(std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()), path.string());
    }

    // The map in `text`; `name` says where it is from, for errors.
    static Map parse(const std::string& text, const std::string& name) {
        const nlohmann::json j = nlohmann::json::parse(text);
        if (j.value("format", std::string()) != "lora-map-1") throw std::runtime_error(name + " is not a LoRA map");
        auto runs = [](const nlohmann::json& a) {
            std::vector<Run> out;
            for (const auto& r : a) out.push_back({r[0].get<int>(), r[1].get<int>(), r[2].get<int>(), r[3].get<int>()});
            return out;
        };
        Map m;
        for (const auto& e : j.at("modules")) {
            const bool blocks = e.contains("n");
            const int first = blocks ? e["n"][0].get<int>() : 0, last = blocks ? e["n"][1].get<int>() : 0;
            for (int n = first; n <= last; ++n) {
                auto block = [&](std::string s) {
                    for (size_t at; blocks && (at = s.find("{n}")) != std::string::npos;) s.replace(at, 3, std::to_string(n));
                    return s;
                };
                Module& mod = m.modules_[block(e.at("module").get<std::string>())];
                mod.out = e.at("out").get<int>();
                mod.in = e.at("in").get<int>();
                for (const auto& p : e.at("place"))
                    mod.place.push_back({block(p.at("weight").get<std::string>()), p.at("K").get<int>(), p.at("N").get<int>(),
                                         runs(p.at("rows")), runs(p.at("cols"))});
            }
        }
        return m;
    }

    const Module* find(const std::string& module) const {
        auto it = modules_.find(module);
        return it == modules_.end() ? nullptr : &it->second;
    }

private:
    std::map<std::string, Module> modules_;
};

// A safetensors file, read whole. Every tensor's entry is checked when it is read: its data in the file and as many
// bytes as its shape holds (dimensions up to INT_MAX), so a shape can be trusted where the data is indexed.
class File {
public:
    // path: UTF-8 (sf_image_set_loras)
    explicit File(const std::string& path) : path_(path) {
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open " + path);
        const auto size = static_cast<uint64_t>(f.tellg());
        f.seekg(0);
        uint64_t header = 0;
        if (size < 8 || !f.read(reinterpret_cast<char*>(&header), 8) || header > size - 8)
            throw std::runtime_error(path + " is not a safetensors file");
        std::string text(static_cast<size_t>(header), '\0');
        f.read(text.data(), static_cast<std::streamsize>(header));
        try {
            head_ = nlohmann::json::parse(text);
        } catch (const std::exception&) {
            throw std::runtime_error(path + " is not a safetensors file");
        }
        data_.resize(static_cast<size_t>(size - 8 - header));
        if (!f.read(data_.data(), static_cast<std::streamsize>(data_.size())))
            throw std::runtime_error("cannot read " + path);
        if (!head_.is_object()) throw std::runtime_error(path + " is not a safetensors file");
        for (auto& [name, t] : head_.items())
            if (name != "__metadata__") check(name, t);
    }

    const std::string& path() const { return path_; }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        for (auto& [k, v] : head_.items())
            if (k != "__metadata__") out.push_back(k);
        return out;
    }

    bool has(const std::string& name) const { return head_.contains(name); }

    // A __metadata__ entry, "" when there is none.
    std::string metadata(const std::string& key) const {
        if (!head_.contains("__metadata__") || !head_["__metadata__"].contains(key)) return {};
        const auto& v = head_["__metadata__"][key];
        return v.is_string() ? v.get<std::string>() : v.dump();
    }

    std::vector<size_t> shape(const std::string& name) const {
        return head_.at(name).at("shape").get<std::vector<size_t>>();
    }

    // Throws unless floats(name) reads the tensor's type.
    void check_type(const std::string& name) const {
        static const std::set<std::string> read = {"F32", "F64", "I64", "I32", "BF16", "F16"};
        const std::string dtype = head_.at(name).at("dtype").get<std::string>();
        if (!read.count(dtype)) throw std::runtime_error("tensor " + name + " has type " + dtype + ", not a number type");
    }

    // A tensor as float32, whatever float type it is stored as (or integer type: an alpha may be I64).
    std::vector<float> floats(const std::string& name) const {
        check_type(name);
        const auto& t = head_.at(name);
        const std::string dtype = t.at("dtype").get<std::string>();
        const auto at = t.at("data_offsets").get<std::vector<uint64_t>>();
        if (at.size() != 2 || at[1] < at[0] || at[1] > data_.size()) throw std::runtime_error("bad tensor " + name);
        const char* p = data_.data() + at[0];
        const size_t bytes = static_cast<size_t>(at[1] - at[0]);
        std::vector<float> out;
        auto each = [&](size_t width, auto convert) {
            out.resize(bytes / width);
            for (size_t i = 0; i < out.size(); ++i) out[i] = convert(p + i * width);
        };
        if (dtype == "F32") {
            out.resize(bytes / 4);
            std::memcpy(out.data(), p, out.size() * 4);
        } else if (dtype == "F64") {
            each(8, [](const char* q) { double v; std::memcpy(&v, q, 8); return static_cast<float>(v); });
        } else if (dtype == "I64") {
            each(8, [](const char* q) { int64_t v; std::memcpy(&v, q, 8); return static_cast<float>(v); });
        } else if (dtype == "I32") {
            each(4, [](const char* q) { int32_t v; std::memcpy(&v, q, 4); return static_cast<float>(v); });
        } else if (dtype == "BF16") {
            each(2, [](const char* q) {
                uint16_t h;
                std::memcpy(&h, q, 2);
                const uint32_t bits = static_cast<uint32_t>(h) << 16;
                float v;
                std::memcpy(&v, &bits, 4);
                return v;
            });
        } else if (dtype == "F16") {
            each(2, [](const char* q) {
                uint16_t h;
                std::memcpy(&h, q, 2);
                const int e = (h >> 10) & 31, m = h & 1023;
                float v = e == 0 ? std::ldexp(static_cast<float>(m), -24)
                        : e == 31 ? (m ? NAN : INFINITY)
                        : std::ldexp(static_cast<float>(m | 1024), e - 25);
                return (h & 0x8000) ? -v : v;
            });
        } else {
            throw std::runtime_error("tensor " + name + " has type " + dtype + ", not a number type");
        }
        return out;
    }

private:
    // The bytes of a value of a safetensors dtype, 0 for a type whose size is not a whole number of bytes or unknown.
    // A type floats() does not read is checked for its size too, and refused only when a tensor of it is read.
    static size_t width(const std::string& dtype) {
        static const std::map<std::string, size_t> widths = {
            {"BOOL", 1}, {"U8", 1}, {"I8", 1}, {"F8_E4M3", 1}, {"F8_E5M2", 1}, {"F8_E8M0", 1}, {"U16", 2}, {"I16", 2},
            {"F16", 2}, {"BF16", 2}, {"U32", 4}, {"I32", 4}, {"F32", 4}, {"U64", 8}, {"I64", 8}, {"F64", 8}};
        auto it = widths.find(dtype);
        return it == widths.end() ? 0 : it->second;
    }

    // A tensor's entry: a dtype, its data inside the file, dimensions up to INT_MAX and as many bytes as they hold.
    void check(const std::string& name, const nlohmann::json& t) const {
        const std::runtime_error bad(path_ + ": bad tensor " + name);
        if (!t.is_object() || !t.contains("dtype") || !t.at("dtype").is_string() || !t.contains("shape") ||
            !t.at("shape").is_array() || !t.contains("data_offsets") || !t.at("data_offsets").is_array() ||
            t.at("data_offsets").size() != 2 || !t.at("data_offsets")[0].is_number_unsigned() ||
            !t.at("data_offsets")[1].is_number_unsigned())
            throw bad;
        const uint64_t begin = t.at("data_offsets")[0].get<uint64_t>(), end = t.at("data_offsets")[1].get<uint64_t>();
        if (begin > end || end > data_.size()) throw bad;
        uint64_t count = 1;
        for (const auto& n : t.at("shape")) {
            if (!n.is_number_unsigned() || n.get<uint64_t>() > static_cast<uint64_t>(INT_MAX)) throw bad;
            const uint64_t v = n.get<uint64_t>();
            if (v != 0 && count > UINT64_MAX / v) throw bad;
            count *= v;
        }
        const size_t w = width(t.at("dtype").get<std::string>());
        if (w != 0 && (count > UINT64_MAX / w || count * w != end - begin))
            throw std::runtime_error(path_ + ": tensor " + name + " does not hold the data of its shape");
    }

    std::string path_;
    nlohmann::json head_;
    std::vector<char> data_;
};

enum class Kind { pair, loha, lokr, diff };

// One adapter module's update at one of its places (or at a host tensor: weight "host:<name>", no place).
struct Delta {
    std::string weight;
    const Place* place = nullptr;
    int out = 0, in = 0, rank = 0;
    float scale = 1.f;                                    // strength * alpha / rank; with DoRA without the strength
    std::shared_ptr<const std::vector<float>> up, down;   // a pair: [out, rank], [rank, in]
    Kind kind = Kind::pair;
    // the other kinds' tensors, read when the delta is merged: loha w1_a, w1_b, w2_a, w2_b; lokr w1 (or w1_a, w1_b),
    // w2 (or w2_a, w2_b), "" for the factors it does not have; diff the difference
    std::shared_ptr<const File> file;
    std::vector<std::string> names;
    int o2 = 0, i2 = 0;                                   // lokr: w2's shape
    std::string magnitude;                                // DoRA's magnitude ("" without DoRA)
    float strength = 1.f;                                 // DoRA's strength
    bool plain() const { return kind == Kind::pair && magnitude.empty(); }
};

// The modules of the files that were not merged, by why.
struct Skipped {
    int text = 0;    // text encoder and VAE modules
    int kind = 0;    // adapters of no supported kind (DoRA on the inputs, incomplete factors)
    int conv = 0;    // convolution factors: Tucker cores (lora_mid, hada_t, lokr_t2), kernels larger than 1 x 1
    int other = 0;   // no place in the model, or not its shape
    int total() const { return text + kind + conv + other; }
};

inline bool ends_with(const std::string& s, const std::string& end) {
    return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0;
}

inline bool starts_with(const std::string& s, const std::string& start) { return s.compare(0, start.size(), start) == 0; }

// The alpha of a file without per-module ones: PEFT keeps it in the metadata (lora_adapter_metadata) or in an
// adapter_config.json beside the file, some trainers as an "alpha" entry; 0 when there is none (alpha = rank) or the
// converter baked alpha / rank into up ("baked_scale").
inline float file_alpha(const File& file) {
    auto peft = [](const std::string& text) {
        const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
        return j.is_object() && j.contains("lora_alpha") && j["lora_alpha"].is_number() ? j["lora_alpha"].get<float>() : 0.f;
    };
    if (const float a = peft(file.metadata("lora_adapter_metadata"))) return a;
    const std::filesystem::path config = std::filesystem::path(file.path()).parent_path() / "adapter_config.json";
    if (std::filesystem::is_regular_file(config)) {
        std::ifstream f(config, std::ios::binary);
        if (const float a = peft(std::string(std::istreambuf_iterator<char>(f), {}))) return a;
    }
    if (!file.metadata("baked_scale").empty()) return 0.f;
    try {
        const std::string a = file.metadata("alpha");
        return a.empty() ? 0.f : std::stof(a);
    } catch (const std::exception&) {
        return 0.f;
    }
}

// A key's module as the map spells it: without its prefixes, dots as '_'.
inline std::string module_name(std::string module) {
    static const std::vector<std::string> prefixes = {"base_model.model.", "model.diffusion_model.", "diffusion_model.",
                                                      "transformer.", "unet.", "lora_unet_", "lora_transformer_",
                                                      "lycoris_", "lora.", "pipe.dit."};
    for (size_t at; (at = module.find(".processor.")) != std::string::npos;) module.erase(at, 10);   // old diffusers
    for (bool again = true; again;) {
        again = false;
        for (const std::string& prefix : prefixes)
            if (starts_with(module, prefix)) {
                module.erase(0, prefix.size());
                again = true;
            }
    }
    std::replace(module.begin(), module.end(), '.', '_');
    return module;
}

// The host tensors (fp32, the model's own layout) by the name a key's module has for them: a matrix as its module,
// a vector as "<module>.weight" / "<module>.bias". host: the bundle's "host" entries.
inline std::map<std::string, std::string> host_index(const nlohmann::json& host) {
    std::map<std::string, std::string> out;
    for (auto& [name, e] : host.items()) {
        const size_t dot = name.rfind('.');
        if (dot == std::string::npos) continue;
        std::string module = name.substr(0, dot), param = name.substr(dot + 1);
        std::replace(module.begin(), module.end(), '.', '_');
        const size_t dims = e.at("shape").size();
        if (dims == 2 && param == "weight") out.emplace(module, name);
        if (dims == 1 && (param == "weight" || param == "bias")) out.emplace(module + "." + param, name);
    }
    return out;
}

// The updates of a file that have a place in the model, one delta per place. host: host_index of the model's fp32
// tensors the engine keeps for itself (the AdaLN of a model whose modulation is computed on the host): an update of
// one of those gets weight "host:<tensor name>" and is added to it in the model's own layout.
inline std::vector<Delta> deltas(const std::shared_ptr<const File>& file, float strength, const Map& map, Skipped* skipped,
                                 const std::map<std::string, std::string>* host = nullptr) {
    // the tensors of a module by their role, every spelling of a suffix (longest first where one ends another)
    static const std::vector<std::pair<std::string, std::string>> suffixes = {
        {".lora_A.default.weight", "down"}, {".lora_B.default.weight", "up"}, {".lora_A.weight", "down"},
        {".lora_B.weight", "up"}, {".lora_down.weight", "down"}, {".lora_up.weight", "up"}, {".lora.down.weight", "down"},
        {".lora.up.weight", "up"}, {"_lora.down.weight", "down"}, {"_lora.up.weight", "up"},
        {".lora_linear_layer.down.weight", "down"}, {".lora_linear_layer.up.weight", "up"}, {".lora_down", "down"},
        {".lora_up", "up"}, {".lora_A", "down"}, {".lora_B", "up"}, {".lora_mid.weight", "mid"},
        {".lora.mid.weight", "mid"}, {"_lora.mid.weight", "mid"}, {".alpha", "alpha"}, {".scale", "scale"},
        {".lora_linear", "alpha"}, {".hada_w1_a", "hada_w1_a"}, {".hada_w1_b", "hada_w1_b"}, {".hada_w2_a", "hada_w2_a"},
        {".hada_w2_b", "hada_w2_b"}, {".hada_t1", "conv"}, {".hada_t2", "conv"}, {".lokr_w1_a", "lokr_w1_a"},
        {".lokr_w1_b", "lokr_w1_b"}, {".lokr_w2_a", "lokr_w2_a"}, {".lokr_w2_b", "lokr_w2_b"}, {".lokr_w1", "lokr_w1"},
        {".lokr_w2", "lokr_w2"}, {".lokr_t2", "conv"}, {".diff_b", "diff_b"}, {".diff", "diff"}, {".w_norm", "w_norm"},
        {".b_norm", "b_norm"}, {".dora_scale", "dora"}, {".lora_magnitude_vector.default.weight", "dora"},
        {".lora_magnitude_vector.weight", "dora"}, {".lora_magnitude_vector", "dora"}, {".magnitude", "dora"}};
    static const std::vector<std::string> text_prefixes = {"lora_te", "te_", "te1_", "te2_", "te3_", "text_encoder",
                                                           "text_model", "cond_stage_model", "conditioner", "clip_l",
                                                           "clip_g", "t5xxl", "lora_vae", "vae_", "first_stage_model"};
    std::map<std::string, std::map<std::string, std::string>> mods;   // module -> role -> tensor
    std::map<std::string, bool> other;                                // modules with tensors of no role
    for (const std::string& name : file->names()) {
        std::string role;
        size_t cut = 0;
        for (const auto& [suffix, r] : suffixes)
            if (name.size() > suffix.size() && ends_with(name, suffix)) {
                role = r;
                cut = suffix.size();
                break;
            }
        // a scale is a scalar; a longer one is a model's own tensor of that name
        if (role == "scale" && file->floats(name).size() != 1) role.clear();
        if (role.empty()) {
            const size_t dot = name.rfind('.');
            other[module_name(dot == std::string::npos ? name : name.substr(0, dot))] = true;
            continue;
        }
        mods[module_name(name.substr(0, name.size() - cut))][role] = name;
    }

    const float alpha_file = file_alpha(*file);
    // MOSS-Image Edit's converter: per-module alphas in the metadata's adapter_config
    std::map<std::string, float> alpha_meta;
    if (alpha_file == 0.f) {
        const nlohmann::json config = nlohmann::json::parse(file->metadata("adapter_config"), nullptr, false);
        if (config.is_object() && config.value("format", std::string()) == "moss-edit-lora" && config.contains("modules") &&
            config["modules"].is_object())
            for (auto& [target, spec] : config["modules"].items())
                if (spec.is_object() && spec.contains("alpha") && spec["alpha"].is_number())
                    alpha_meta[module_name(target)] = spec["alpha"].get<float>();
    }
    auto flat = [](const std::vector<size_t>& s) {   // [a, b] or [a, b, 1, 1]
        return s.size() >= 2 && std::all_of(s.begin() + 2, s.end(), [](size_t n) { return n == 1; });
    };
    auto scalar = [&](const std::map<std::string, std::string>& t, const char* role, float& value) {
        auto it = t.find(role);
        if (it == t.end()) return false;
        const auto v = file->floats(it->second);
        if (v.empty()) return false;
        value = v[0];
        return true;
    };

    std::vector<Delta> out;
    // place an update of `target` (a module, or "<module>.bias" / "<module>.weight" for a vector): at the host tensor
    // of that name, else at the map's places, when its shape is theirs
    auto place = [&](const std::string& target, Delta d) {
        auto own = host ? host->find(target) : decltype(host->end())();
        if (host && own != host->end()) {
            d.weight = "host:" + own->second;
            out.push_back(std::move(d));
            return true;
        }
        const Module* mod = map.find(target);
        if (!mod || mod->out != d.out || mod->in != d.in) return false;
        for (const Place& p : mod->place) {
            Delta e = d;
            e.weight = p.weight;
            e.place = &p;
            out.push_back(std::move(e));
        }
        return true;
    };

    for (auto& [module, t] : mods) {
        auto has = [&](const char* role) { return t.count(role) != 0; };
        auto shape = [&](const char* role) { return file->shape(t.at(role)); };
        if (std::any_of(text_prefixes.begin(), text_prefixes.end(), [&](const std::string& p) { return starts_with(module, p); })) {
            ++skipped->text;
            continue;
        }
        if (has("conv")) {
            ++skipped->conv;
            continue;
        }
        // the weight's update
        Delta d;
        d.file = file;
        bool weight = true, ok = true, conv = false;
        auto matrix = [&](const char* role, size_t& rows, size_t& cols) {
            const auto s = shape(role);
            if (s.size() > 2 && !flat(s)) conv = true;
            if (!flat(s)) return false;
            rows = s[0];
            cols = s[1];
            return true;
        };
        if (has("up") && has("down")) {
            size_t o, r, r2, i, m1 = 0, m2 = 0;
            ok = matrix("up", o, r) && matrix("down", r2, i);
            if (has("mid")) ok = ok && matrix("mid", m1, m2) && m1 == r && m2 == r2;
            else ok = ok && r == r2;
            ok = ok && r > 0;
            if (ok) {
                d.out = static_cast<int>(o);
                d.in = static_cast<int>(i);
                d.rank = static_cast<int>(r2);
                auto up = file->floats(t.at("up"));
                if (has("mid")) {   // up @ mid: a pair of rank r2
                    const auto mid = file->floats(t.at("mid"));
                    std::vector<float> folded(o * r2, 0.f);
                    for (size_t a = 0; a < o; ++a)
                        for (size_t b = 0; b < r; ++b)
                            for (size_t c = 0; c < r2; ++c) folded[a * r2 + c] += up[a * r + b] * mid[b * r2 + c];
                    up = std::move(folded);
                }
                d.up = std::make_shared<const std::vector<float>>(std::move(up));
                d.down = std::make_shared<const std::vector<float>>(file->floats(t.at("down")));
                float alpha = alpha_file > 0.f ? alpha_file : static_cast<float>(d.rank);
                if (auto it = alpha_meta.find(module); it != alpha_meta.end()) alpha = it->second;
                scalar(t, "alpha", alpha);
                d.scale = alpha / static_cast<float>(d.rank);
                scalar(t, "scale", d.scale);
            }
        } else if (has("diff")) {
            d.kind = Kind::diff;
            const auto s = shape("diff");
            if (s.size() == 1) weight = false;   // a vector's difference: like w_norm
            size_t o = 0, i = 0;
            ok = s.size() == 1 || matrix("diff", o, i);
            d.out = static_cast<int>(o);
            d.in = static_cast<int>(i);
            d.names = {t.at("diff")};
            d.scale = 1.f;
        } else if (has("hada_w1_a") && has("hada_w1_b") && has("hada_w2_a") && has("hada_w2_b")) {
            d.kind = Kind::loha;
            size_t o1, r1, ra, i1, o2, r2, rb, i2;
            ok = matrix("hada_w1_a", o1, r1) && matrix("hada_w1_b", ra, i1) && matrix("hada_w2_a", o2, r2) &&
                 matrix("hada_w2_b", rb, i2) && r1 == ra && r2 == rb && o1 == o2 && i1 == i2 && r1 > 0;
            d.out = static_cast<int>(o1);
            d.in = static_cast<int>(i1);
            d.rank = static_cast<int>(r1);
            d.names = {t.at("hada_w1_a"), t.at("hada_w1_b"), t.at("hada_w2_a"), t.at("hada_w2_b")};
            float alpha = 0.f;
            d.scale = scalar(t, "alpha", alpha) ? alpha / static_cast<float>(d.rank) : 1.f;
        } else if ((has("lokr_w1") || (has("lokr_w1_a") && has("lokr_w1_b"))) &&
                   (has("lokr_w2") || (has("lokr_w2_a") && has("lokr_w2_b")))) {
            d.kind = Kind::lokr;
            // a factor's shape [rows, cols] and its rank (0: full)
            auto factor = [&](const char* full, const char* a, const char* b, size_t& rows, size_t& cols, size_t& rank) {
                rank = 0;
                if (has(full)) return matrix(full, rows, cols);
                size_t ra;
                return matrix(a, rows, rank) && matrix(b, ra, cols) && ra == rank && rank > 0;
            };
            size_t o1, i1, r1, o2, i2, r2;
            ok = factor("lokr_w1", "lokr_w1_a", "lokr_w1_b", o1, i1, r1) && factor("lokr_w2", "lokr_w2_a", "lokr_w2_b", o2, i2, r2);
            // each dimension is at most INT_MAX (File), their products need not be
            if (ok && (o1 * o2 > static_cast<size_t>(INT_MAX) || i1 * i2 > static_cast<size_t>(INT_MAX)))
                throw std::runtime_error(file->path() + ": " + module + "'s LoKr update is too large");
            d.out = static_cast<int>(o1 * o2);
            d.in = static_cast<int>(i1 * i2);
            d.o2 = static_cast<int>(o2);
            d.i2 = static_cast<int>(i2);
            for (const char* role : {"lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b"})
                d.names.push_back(has(role) ? t.at(role) : std::string());
            d.rank = static_cast<int>(r2 ? r2 : r1 ? r1 : 1);
            float alpha = 0.f;
            d.scale = d.rank > 1 && scalar(t, "alpha", alpha) ? alpha / static_cast<float>(d.rank) : 1.f;
        } else {
            weight = false;
            if (has("up") || has("down") || has("mid") || std::any_of(t.begin(), t.end(), [](const auto& e) {
                    return starts_with(e.first, "hada_") || starts_with(e.first, "lokr_");
                }))
                ok = false;   // a factor without its partner
        }
        int placed = 0, missed = 0;
        if (weight && ok) {
            if (has("dora")) {
                const auto s = shape("dora");
                const size_t n = s.empty() ? 1 : s[0] * (s.size() > 1 ? s[1] : 1);
                if (n != static_cast<size_t>(d.out) || (s.size() > 1 && s[1] != 1)) {
                    ++skipped->kind;   // a magnitude per input (LyCORIS's wd_on_out off)
                    continue;
                }
                d.magnitude = t.at("dora");
                d.strength = strength;
            } else {
                d.scale *= strength;
            }
            (place(module, std::move(d)) ? placed : missed)++;
        } else if (!ok) {
            ++(conv ? skipped->conv : skipped->kind);
            continue;
        }
        // vectors: the bias's and the norm's weight's differences
        auto vector = [&](const char* role, const std::string& target) {
            const auto s = shape(role);
            Delta v;
            v.file = file;
            v.kind = Kind::diff;
            v.out = static_cast<int>(s.empty() ? 1 : s[0]);
            v.in = 1;
            v.scale = strength;
            v.names = {t.at(role)};
            if (s.size() > 1) ++missed;
            else (place(target, std::move(v)) ? placed : missed)++;
        };
        if (has("diff_b")) vector("diff_b", module + ".bias");
        if (has("b_norm")) vector("b_norm", module + ".bias");
        if (has("w_norm")) vector("w_norm", module + ".weight");
        if (has("diff") && !weight) vector("diff", module + ".weight");
        if (missed || !placed) ++skipped->other;
    }
    for (auto& [module, _] : other)
        if (mods.find(module) == mods.end()) ++skipped->other;
    return out;
}

// pack.py's bfp16ebs8_encode for one block: 8 values to an exponent byte and 8 int8, round to nearest.
inline void encode_block(const float* v, uint8_t* out) {
    uint32_t bits[8];
    std::memcpy(bits, v, 32);
    int64_t max_exp = 0;
    for (uint32_t b : bits) max_exp = std::max<int64_t>(max_exp, (b >> 23) & 0xFF);
    out[0] = static_cast<uint8_t>(max_exp);
    for (int i = 0; i < 8; ++i) {
        const int64_t exp = (bits[i] >> 23) & 0xFF;
        int64_t mant = (bits[i] & 0x7FFFFF) | (exp != 0 ? 1 << 23 : 0);
        if (bits[i] >> 31) mant = -mant;
        const int64_t shift = 17 + std::min<int64_t>(max_exp - exp, 31);
        const int64_t value = (mant + (int64_t{1} << (shift - 1))) >> shift;   // floor
        out[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp<int64_t>(value, -128, 127)));
    }
}

inline void decode_block(const uint8_t* in, float* v) {
    const float scale = std::ldexp(1.f, static_cast<int>(in[0]) - 133);   // exact: a power of two times a small integer
    for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(static_cast<int8_t>(in[1 + i])) * scale;
}

// The block of packed row k (a multiple of 8) and column n in a packed weight of K rows.
inline uint8_t* block_at(uint8_t* packed, int K, int k, int n) {
    const size_t tile = static_cast<size_t>(n / 128), nb = static_cast<size_t>(n % 128) / 8, nin = n % 8;
    const size_t kt = static_cast<size_t>(k / 64), kb = static_cast<size_t>(k % 64) / 8;
    return packed + (((((tile * (K / 64) + kt) * 16 + nb) * 8 + kb) * 8 + nin) * 9);
}

// A delta's tensors that are read when it is merged (all but a pair's up and down).
struct Factors {
    std::vector<float> a, b, c, d, magnitude;
};

// Throws unless load(d) can read every tensor of the delta. With File's checks of the shapes, load() then fails on
// memory only: called for every delta before a weight changes.
inline void check(const Delta& d) {
    for (const std::string& name : d.names)
        if (!name.empty()) d.file->check_type(name);
    if (!d.magnitude.empty()) d.file->check_type(d.magnitude);
}

inline Factors load(const Delta& d) {
    Factors f;
    auto get = [&](size_t j) { return j < d.names.size() && !d.names[j].empty() ? d.file->floats(d.names[j]) : std::vector<float>(); };
    if (d.kind == Kind::loha || d.kind == Kind::diff) {
        f.a = get(0);
        f.b = get(1);
        f.c = get(2);
        f.d = get(3);
    } else if (d.kind == Kind::lokr) {
        // a: w1, full; b: w2 full, or c @ d
        f.a = get(0);
        if (f.a.empty()) {
            const auto a = get(1), b = get(2);
            const size_t rank = d.file->shape(d.names[1])[1], rows = a.size() / rank, cols = b.size() / rank;
            f.a.assign(rows * cols, 0.f);
            for (size_t i = 0; i < rows; ++i)
                for (size_t r = 0; r < rank; ++r)
                    for (size_t j = 0; j < cols; ++j) f.a[i * cols + j] += a[i * rank + r] * b[r * cols + j];
        }
        f.b = get(3);
        if (f.b.empty()) {
            f.c = get(4);
            f.d = get(5);
        }
    }
    if (!d.magnitude.empty()) f.magnitude = d.file->floats(d.magnitude);
    return f;
}

// Row o of a delta's update, scale included, into acc[0, in); tmp: in floats of scratch.
inline void row(const Delta& d, const Factors& f, int o, float* acc, float* tmp) {
    const int in = d.in;
    // acc = rows a[o] @ b of a low-rank product of rank r
    auto product = [in](const float* a, const float* b, int r, float* out) {
        std::fill(out, out + in, 0.f);
        for (int j = 0; j < r; ++j) {
            const float x = a[j];
            const float* __restrict y = b + static_cast<size_t>(j) * in;
            for (int i = 0; i < in; ++i) out[i] += x * y[i];
        }
    };
    switch (d.kind) {
    case Kind::pair: {
        const int r = d.rank;
        product(d.up->data() + static_cast<size_t>(o) * r, d.down->data(), r, acc);
        for (int i = 0; i < in; ++i) acc[i] *= d.scale;
        break;
    }
    case Kind::loha: {
        const int r1 = static_cast<int>(f.a.size() / d.out), r2 = static_cast<int>(f.c.size() / d.out);
        product(f.a.data() + static_cast<size_t>(o) * r1, f.b.data(), r1, tmp);
        product(f.c.data() + static_cast<size_t>(o) * r2, f.d.data(), r2, acc);
        for (int i = 0; i < in; ++i) acc[i] *= d.scale * tmp[i];
        break;
    }
    case Kind::lokr: {
        // kron(w1, w2)[o, i] = w1[o / o2, i / i2] * w2[o % o2, i % i2]
        const int o2 = d.o2, i2 = d.i2, i1 = in / i2, oo = o % o2;
        const float* w1 = f.a.data() + static_cast<size_t>(o / o2) * i1;
        const float* w2 = f.b.data() + static_cast<size_t>(oo) * i2;
        if (f.b.empty()) {   // w2 = c @ d, its row oo
            const int r = static_cast<int>(f.c.size() / o2);
            std::fill(tmp, tmp + i2, 0.f);
            for (int j = 0; j < r; ++j) {
                const float x = f.c[static_cast<size_t>(oo) * r + j];
                const float* y = f.d.data() + static_cast<size_t>(j) * i2;
                for (int i = 0; i < i2; ++i) tmp[i] += x * y[i];
            }
            w2 = tmp;
        }
        for (int a = 0; a < i1; ++a) {
            const float x = d.scale * w1[a];
            float* out = acc + static_cast<size_t>(a) * i2;
            for (int i = 0; i < i2; ++i) out[i] = x * w2[i];
        }
        break;
    }
    case Kind::diff: {
        const float* src = f.a.data() + static_cast<size_t>(o) * in;
        for (int i = 0; i < in; ++i) acc[i] = d.scale * src[i];
        break;
    }
    }
}

// DoRA (LyCORIS's weight_decompose, the norm per output): W' = (W + u) * (s * (m / |W + u| - 1) + 1), u the row's
// update without the strength s; acc: u in, W' - W out. w: the row of W.
inline void dora(const Delta& d, const Factors& f, int o, const float* w, float* acc) {
    double sum = 0;
    for (int i = 0; i < d.in; ++i) {
        const double v = static_cast<double>(w[i]) + acc[i];
        sum += v * v;
    }
    const float norm = static_cast<float>(std::sqrt(sum)) + 1.1920929e-7f;
    const float k = d.strength * (f.magnitude[static_cast<size_t>(o)] / norm - 1.f);
    for (int i = 0; i < d.in; ++i) acc[i] += (w[i] + acc[i]) * k;
}

// Add the deltas to an fp32 tensor in PyTorch's layout, [out, in] row-major (a vector: in 1).
inline void apply_host(float* w, size_t out, size_t in, const std::vector<const Delta*>& deltas) {
    std::vector<Factors> factors(deltas.size());
    bool any_dora = false;
    for (size_t j = 0; j < deltas.size(); ++j)
        if (!deltas[j]->plain()) {
            factors[j] = load(*deltas[j]);
            any_dora |= !deltas[j]->magnitude.empty();
        }
    const size_t threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            full_speed();
            std::vector<float> acc(in), tmp(in), orig(any_dora ? in : 0);
            for (size_t o = t; o < out; o += threads) {
                if (any_dora) std::copy(w + o * in, w + o * in + in, orig.begin());   // DoRA's W: the tensor's own
                for (size_t j = 0; j < deltas.size(); ++j) {
                    const Delta* d = deltas[j];
                    if (static_cast<size_t>(d->out) != out || static_cast<size_t>(d->in) != in) continue;
                    if (d->plain()) {
                        const float* up = d->up->data() + o * d->rank;
                        for (int r = 0; r < d->rank; ++r) {
                            const float a = d->scale * up[r];
                            const float* down = d->down->data() + static_cast<size_t>(r) * d->in;
                            for (size_t i = 0; i < in; ++i) w[o * in + i] += a * down[i];
                        }
                        continue;
                    }
                    row(*d, factors[j], static_cast<int>(o), acc.data(), tmp.data());
                    if (!d->magnitude.empty()) dora(*d, factors[j], static_cast<int>(o), orig.data(), acc.data());
                    for (size_t i = 0; i < in; ++i) w[o * in + i] += acc[i];
                }
            }
        });
    for (auto& th : pool) th.join();
}

// A place's runs as a table: index -> packed row or column, -1 where the index has none.
inline std::vector<int> table(const std::vector<Run>& runs, int size) {
    std::vector<int> out(static_cast<size_t>(size), -1);
    for (const Run& r : runs)
        for (int j = 0; j < r.count; ++j)
            if (r.src + j >= 0 && r.src + j < size) out[static_cast<size_t>(r.src + j)] = r.dst + j * r.step;
    return out;
}

// Add the deltas (all for this weight, at places of K inputs x N outputs) to a packed weight. Only the blocks a delta
// changes are decoded and encoded again: encoding a decoded block is not exact when it holds a -128 (pack.py
// clamps to [-128, 127], and -128 x 2^e reads back as a power of two one exponent up). DoRA reads W from the blocks
// as the model has them, before any delta of this call.
inline void apply(uint8_t* packed, int K, int N, const std::vector<const Delta*>& deltas) {
    // each delta's output at a packed column, and the packed row of each of its inputs
    std::vector<std::vector<int>> out_at(deltas.size()), row_of(deltas.size());
    std::vector<Factors> factors(deltas.size());
    int widest = 0;
    for (size_t j = 0; j < deltas.size(); ++j) {
        const Delta& d = *deltas[j];
        const std::vector<int> col = table(d.place->cols, d.out);
        out_at[j].assign(static_cast<size_t>(N), -1);
        for (int o = 0; o < d.out; ++o)
            if (col[o] >= 0 && col[o] < N) out_at[j][static_cast<size_t>(col[o])] = o;
        row_of[j] = table(d.place->rows, d.in);
        if (!d.plain()) factors[j] = load(d);
        widest = std::max(widest, d.in);
    }
    // Columns in groups of G: a row of a delta's down is read once for the whole group (rank x in floats per column
    // would otherwise stream from L3 for every column). Each column's values are summed in the same order either way.
    constexpr int G = 16;
    const int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            full_speed();
            std::vector<float> columns(static_cast<size_t>(K) * G), sums, acc(widest), tmp(widest), w(widest);
            for (int n0 = t * G; n0 < N; n0 += threads * G) {
                const int g = std::min(G, N - n0);
                bool any[G] = {};
                for (size_t j = 0; j < deltas.size(); ++j) {
                    const Delta& d = *deltas[j];
                    const int* rows = row_of[j].data();
                    const int in = d.in, rank = d.rank;   // locals: the compiler vectorizes loops with a local bound
                    if (!d.plain()) {
                        // a row of the update at a time, put in place (on a zero column for the column's first delta)
                        for (int c = 0; c < g; ++c) {
                            const int o = out_at[j][static_cast<size_t>(n0 + c)];
                            if (o < 0) continue;
                            row(d, factors[j], o, acc.data(), tmp.data());
                            if (!d.magnitude.empty()) {
                                for (int i = 0; i < in; ++i) {
                                    w[i] = 0.f;
                                    if (rows[i] < 0 || rows[i] >= K) continue;
                                    float v[8];
                                    decode_block(block_at(packed, K, rows[i] & ~7, n0 + c), v);
                                    w[i] = v[rows[i] & 7];
                                }
                                dora(d, factors[j], o, w.data(), acc.data());
                            }
                            float* column = columns.data() + static_cast<size_t>(c) * K;
                            if (!any[c]) std::fill(column, column + K, 0.f);
                            for (int i = 0; i < in; ++i)
                                if (rows[i] >= 0 && rows[i] < K) column[rows[i]] += acc[i];
                            any[c] = true;
                        }
                        continue;
                    }
                    // a column's first delta is summed in the module's input order (contiguous) and then put in place:
                    // the same float sums as adding it into a zero column rank by rank
                    int first[G], outs[G], m = 0;
                    for (int c = 0; c < g; ++c) {
                        const int o = out_at[j][static_cast<size_t>(n0 + c)];
                        if (o < 0) continue;
                        float* column = columns.data() + static_cast<size_t>(c) * K;
                        if (any[c]) {
                            const float* up = d.up->data() + static_cast<size_t>(o) * rank;
                            for (int r = 0; r < rank; ++r) {
                                const float a = d.scale * up[r];
                                const float* down = d.down->data() + static_cast<size_t>(r) * in;
                                for (int i = 0; i < in; ++i)
                                    if (rows[i] >= 0 && rows[i] < K) column[rows[i]] += a * down[i];
                            }
                            continue;
                        }
                        first[m] = c;
                        outs[m++] = o;
                    }
                    if (m == 0) continue;
                    sums.assign(static_cast<size_t>(in) * m, 0.f);
                    for (int r = 0; r < rank; ++r) {
                        const float* __restrict down = d.down->data() + static_cast<size_t>(r) * in;
                        for (int q = 0; q < m; ++q) {
                            const float a = d.scale * (*d.up)[static_cast<size_t>(outs[q]) * rank + r];
                            float* __restrict acc_q = sums.data() + static_cast<size_t>(q) * in;
                            for (int i = 0; i < in; ++i) acc_q[i] += a * down[i];
                        }
                    }
                    for (int q = 0; q < m; ++q) {
                        float* column = columns.data() + static_cast<size_t>(first[q]) * K;
                        const float* acc_q = sums.data() + static_cast<size_t>(q) * in;
                        std::fill(column, column + K, 0.f);
                        for (int i = 0; i < in; ++i)
                            if (rows[i] >= 0 && rows[i] < K) column[rows[i]] = acc_q[i];
                        any[first[q]] = true;
                    }
                }
                for (int c = 0; c < g; ++c) {
                    if (!any[c]) continue;
                    const float* column = columns.data() + static_cast<size_t>(c) * K;
                    for (int k = 0; k < K; k += 8) {
                        if (std::all_of(column + k, column + k + 8, [](float x) { return x == 0.f; })) continue;
                        uint8_t* block = block_at(packed, K, k, n0 + c);
                        float v[8];
                        decode_block(block, v);
                        for (int i = 0; i < 8; ++i) v[i] += column[k + i];
                        encode_block(v, block);
                    }
                }
            }
        });
    for (auto& th : pool) th.join();
}

}  // namespace open_diffusion::lora

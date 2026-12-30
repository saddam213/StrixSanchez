// Diffusion engine: find_kernels and the manifests, init, the weights, an edit's and the host's tensors, release. See
// engine_impl.hpp.
#include "engine_impl.hpp"
#include "acestep_codes.hpp"
#include "acestep_text.hpp"
#include "anima_text.hpp"
#include "flux3.hpp"
#include "h3_text.hpp"
#include "h3_vae.hpp"
#include "h3v_audio.hpp"
#include "h3v_vae.hpp"
#include "ideogram_text.hpp"
#include "lora.hpp"
#include "ltx25_text.hpp"
#include "ltx25_vae.hpp"
#include "moss_text.hpp"
#include "mosssfx_dac.hpp"
#include "mosssfx_text.hpp"
#include "oobleck.hpp"
#include "qwen21_vision.hpp"
#include "sa3.hpp"
#include "sa3_vae.hpp"
#include "vae_encoder.hpp"

namespace open_diffusion {

namespace {

// Why a kernel set of `manifest`'s layout does not fit a model of `layout`.
std::string layout_problem(const json& manifest, const std::string& layout) {
    return "the kernel set's layout " + manifest.value("layout", std::string("(none)")) + " is not the model's " +
           layout + " (built from other kernel code; rebuild one of them)";
}

// The kernel set's token buckets (flex_kernels.json, export_flex_kernels.py) if it holds a complete set of them;
// *why otherwise. Their layout and family are the caller's to compare (klein's set names no layout).
bool read_flex_manifest(const KernelStore& kernels, json* out, std::string* why) {
    if (!kernels.exists("flex_kernels.json")) {
        *why = "no flex_kernels.json";
        return false;
    }
    const std::vector<char> text = kernels.bytes("flex_kernels.json");
    json j = json::parse(text.begin(), text.end(), nullptr, false);
    if (!j.is_object()) {
        *why = "flex_kernels.json does not parse";
        return false;
    }
    if (j.value("format", std::string()) != kFlexFormat) {
        *why = "flex_kernels.json is not format " + std::string(kFlexFormat);
        return false;
    }
    if (!j.value("complete", false)) {
        *why = "the kernel set's token buckets are incomplete";
        return false;
    }
    *out = std::move(j);
    return true;
}

// The manifest if the store holds a complete set of this format and layout; *why otherwise.
bool read_manifest(const KernelStore& kernels, const std::string& layout, json* out, std::string* why) {
    if (!kernels.exists("diffusion_kernels.json")) {
        // a kernel set of token buckets only (Z-Image): flex_kernels.json carries the layout
        json j;
        if (!read_flex_manifest(kernels, &j, why)) {
            if (!kernels.exists("flex_kernels.json")) *why = "no diffusion_kernels.json or flex_kernels.json";
            return false;
        }
        if (j.value("layout", std::string()) != layout) {
            *why = layout_problem(j, layout);
            return false;
        }
        if (out) *out = json();
        return true;
    }
    const std::vector<char> text = kernels.bytes("diffusion_kernels.json");
    json j = json::parse(text.begin(), text.end(), nullptr, false);
    if (j.is_discarded()) { *why = "diffusion_kernels.json does not parse"; return false; }
    if (j.value("format", std::string()) != kKernelsFormat) {
        *why = "diffusion_kernels.json is not format " + std::string(kKernelsFormat);
        return false;
    }
    if (!j.value("complete", false)) { *why = "the kernel set is incomplete"; return false; }
    if (j.value("layout", std::string()) != layout) {
        *why = layout_problem(j, layout);
        return false;
    }
    if (!j.contains("elf") || !j["elf"].is_object() || j["elf"].empty()) {
        *why = "diffusion_kernels.json names no ELF";
        return false;
    }
    for (auto& [res, elf] : j["elf"].items())
        if (!elf.is_string() || !kernels.exists(elf.get<std::string>())) {
            *why = "the kernel set's " + res + " ELF is missing";
            return false;
        }
    if (out) *out = std::move(j);
    return true;
}

// The paths bundle.json gives that leave the model folder, by file name ({"file": "../<other model>/<name>"}: MiniMax-
// H3-Video's text.lm).
void outside_paths(const json& node, std::map<std::string, std::string>* out) {
    if (node.is_object()) {
        if (node.contains("file") && node.at("file").is_string()) {
            const std::string f = node.at("file").get<std::string>();
            if (f.rfind("../", 0) == 0 || f.rfind("..\\", 0) == 0) (*out)[fs::path(f).filename().string()] = f;
        }
        for (const auto& [key, value] : node.items()) outside_paths(value, out);
    } else if (node.is_array()) {
        for (const auto& value : node) outside_paths(value, out);
    }
}

// The bundle entries of a model's features that a folder may be without (pack-model.py FEATURE_ENTRIES, the same
// list): an edit's own weights ("edit"; FLUX.3 klein base's is "edit_refs", read as "edit"), ACE-Step's audio encoder
// and audio tokenizer, MiniMax-H3-Video's audio decoder. Every other entry's files are needed.
constexpr const char* kFeatureEntries[] = {"edit", "vae_audio_encoder", "audio_codes", "vae_audio"};

// The weight files an entry of bundle.json reads ("file", "weights_file", "host_file", at any depth), by file name.
void entry_files(const json& node, std::set<std::string>* out) {
    if (node.is_object()) {
        for (const char* key : {"file", "weights_file", "host_file"})
            if (node.contains(key) && node.at(key).is_string())
                out->insert(fs::path(node.at(key).get<std::string>()).filename().string());
        for (const auto& [key, value] : node.items()) entry_files(value, out);
    } else if (node.is_array()) {
        for (const auto& value : node) entry_files(value, out);
    }
}

// A feature entry that reads a weight file model.config records as optional which the model and component folders
// do not have is taken out of the bundle: the model loads, and the feature is off as for a bundle without it
// (sf_image_sampling, sf_audio_tasks, sf_video_audio_info say so; a request for it fails as there).
void drop_absent_features(const ModelFiles& files, json* bundle, std::map<std::string, std::string>* absent) {
    if (files.recorded_optional().empty()) return;
    for (const char* entry : kFeatureEntries) {
        if (!bundle->contains(entry)) continue;
        std::set<std::string> names;
        entry_files(bundle->at(entry), &names);
        for (const std::string& name : names) {
            if (!files.is_optional(name) || files.exists(name)) continue;
            (*absent)[entry] = name;
            bundle->erase(entry);
            break;
        }
    }
}

// Every weight file model.config records is found and is the one recorded, before anything is loaded: a wrong or
// missing component fails the load, not a run later (a CPU part is made at its first use in low memory mode). An
// optional one is checked the same way when the folder has it (drop_absent_features took out the features of those
// it has not).
void check_weight_files(const ModelFiles& files, const json& bundle) {
    std::vector<std::string> names = files.recorded();
    for (const std::string& name : files.recorded_optional())
        if (files.exists(name)) names.push_back(name);
    if (names.empty()) return;
    const Probe probe("check the weight files");
    std::map<std::string, std::string> outside;
    outside_paths(bundle, &outside);
    for (const std::string& name : names) {
        auto it = outside.find(name);
        if (it != outside.end()) files.resolve(it->second);
        else files.path(name);
    }
}

}  // namespace

bool kernels_usable(const KernelStore& kernels, const std::string& layout, std::string* why) {
    return read_manifest(kernels, layout, nullptr, why);
}

bool local_kernels_allowed() {
    const char* v = std::getenv("STRIXFLOW_LOCAL_KERNELS");
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

std::shared_ptr<const KernelStore> find_kernels(const ModelFiles& model, const std::string& kernels_dir,
                                                std::string* report) {
    if (!kernels_dir.empty()) return folder_kernels(fs::u8path(kernels_dir));
    json bundle = model.json("bundle.json");
    const std::string layout = bundle.at("layout").get<std::string>();
    std::string why;
    *report = "No kernel set for the model.";
    // a set beside the model overrides the library's (a test or newer build of the kernels), but only where the
    // environment asks for it: a downloaded model folder does not choose the code the NPU runs
    if (local_kernels_allowed()) {
        auto local = folder_kernels(model.dir() / "open_kernels");
        if (kernels_usable(*local, layout, &why)) return local;
        *report += " " + local->describe() + ": " + why + ".";
    }
    // keyed on the family, not the model: a fine-tune of the same shape reuses the set
    const std::string family = bundle.at("family").get<std::string>();
    auto embedded = embedded_kernels(family, &why);
    if (embedded && kernels_usable(*embedded, layout, &why)) return embedded;
    *report += " " + (embedded ? embedded->describe() : std::string("StrixFlow.dll")) + ": " + why + ".";
    return nullptr;
}

Engine::Impl::Impl() = default;

Engine::Impl::~Impl() = default;

void Engine::Impl::read_host(std::ifstream& f, const std::string& name) {
    const auto& e = bundle.at("host").at(name);
    const std::string what = "host tensor " + name + " of " + bundle.at("host_file").get<std::string>();
    const uint64_t n = checked_elements(e.at("shape"), what);
    const size_t off = e.at("offset").get<size_t>(), mem = host_index.at(name).at("offset").get<size_t>();
    // init checked the entry against the file; the memory it is read into, again here (a LoRA's restore reads too)
    if (!in_range(mem, checked_mul(n, 4, what), host_tensors.size())) throw std::runtime_error(what + " is outside the host tensors");
    f.clear();
    f.seekg(static_cast<std::streamoff>(off));
    if (!host_bf16) {
        f.read(host_tensors.data() + mem, static_cast<std::streamsize>(n * 4));
        if (!f) throw std::runtime_error("cannot read " + what);
    } else {
        std::vector<uint16_t> b(n);
        f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n * 2));
        if (!f) throw std::runtime_error("cannot read " + what);
        auto* dst = reinterpret_cast<float*>(host_tensors.data() + mem);
        for (size_t i = 0; i < n; ++i) {
            const float v = cpu_text::bf16_to_f32(b[i]);
            std::memcpy(dst + i, &v, 4);
        }
    }
}

void Engine::Impl::init(std::shared_ptr<const ModelFiles> model_files, std::shared_ptr<const KernelStore> kernels,
                        const flm_rt::device* device) {
    Impl& m = *this;
    m.files = std::move(model_files);
    m.kernel_set = std::move(kernels);
    if (!m.kernel_set) throw std::runtime_error("no kernel set");
    const std::string kernels_name = m.kernel_set->describe();
    m.bundle = m.file_json("bundle.json");
    // FLUX.3 klein base's edit entry is "edit_refs": a StrixFlow.dll released before its edits does not know it, and
    // so does not offer edits whose files its folder may not have. Every other model's is "edit".
    if (m.bundle.contains("edit_refs")) {
        m.bundle["edit"] = m.bundle.at("edit_refs");
        m.bundle.erase("edit_refs");
    }
    drop_absent_features(*m.files, &m.bundle, &m.absent_features);
    // a user's transformer without a feature's weights (transformer_pack.cpp): its entry is not in the bundle
    if (m.bundle.contains("features_off") && m.bundle.at("features_off").is_object())
        for (auto& [feature, why] : m.bundle.at("features_off").items())
            if (why.is_string()) m.features_off[feature] = why.get<std::string>();
    check_weight_files(*m.files, m.bundle);
    std::string why;
    if (!read_manifest(*m.kernel_set, m.bundle.at("layout").get<std::string>(), &m.manifest, &why))
        throw std::runtime_error("kernel set " + kernels_name + ": " + why);
    m.buckets_only = m.manifest.is_null();
    // klein's family, or the one the schedules name: one the engine does not know is refused here (families.cpp)
    std::string model;
    if (m.buckets_only) {
        const json& buckets = m.bundle.at("buckets");
        if (!buckets.is_object() || buckets.empty()) throw std::runtime_error("bundle.json has no buckets");
        model = m.file_json(buckets.begin().value().get<std::string>()).value("model", std::string());
    }
    m.family = &find_family(m.buckets_only, model);
    const Family::Id id = m.family->id;
    m.token_px = m.bundle.value("token_px", 16);
    // a model with its own text encoder (Anima) has no embedding table and reads up to its context's rows
    const int context_rows = m.context_rows = m.bundle.contains("context") ? m.bundle.at("context").at("rows").get<int>() : 0;
    const json no_text = json::object();
    const json& text = m.bundle.contains("text") ? m.bundle.at("text") : no_text;
    m.max_tokens = m.bundle.value("max_tokens", context_rows ? context_rows : text.value("te_rows", 0));
    m.pad_id = m.bundle.value("pad_id", text.value("pad_id", 0));
    m.templ = m.bundle.value("prompt_template", std::string("{prompt}"));
    m.embed_dim = m.bundle.contains("embed") ? m.bundle.at("embed").at("dim").get<int>() : 0;
    // every schedule of a bundle is made with one step count (export_bundle.py)
    if (m.buckets_only && !m.bundle.contains("host_file")) {
        // a model whose modulation the bundle holds for its one step count (MiniMax-H3's grid): no host tensors
        m.default_steps = m.bundle.at("scheduler").at("steps").get<int>();
    } else if (m.buckets_only) {
        m.default_steps = m.bundle.at("scheduler").at("steps").get<int>();
        // the fp32 weights of what is computed here; bf16 in the file is made fp32
        const std::string host_file = m.bundle.at("host_file").get<std::string>();
        const fs::path hpath = m.files->path(host_file);
        m.host_index = m.bundle.at("host");
        if (!m.host_index.is_object()) throw std::runtime_error("bundle.json: \"host\" is not an object");
        // one dtype for every entry (the file is read as one), and every entry inside the file
        std::string dtype;
        for (auto& [name, e] : m.host_index.items()) {
            const std::string d = e.value("dtype", std::string("f32"));
            if (d != "f32" && d != "bf16")
                throw std::runtime_error("bundle.json: host tensor " + name + " has the unknown dtype " + d);
            if (!dtype.empty() && d != dtype)
                throw std::runtime_error("bundle.json: the host tensors mix the dtypes " + dtype + " and " + d);
            dtype = d;
        }
        m.host_bf16 = dtype == "bf16";
        const uint64_t host_bytes = fs::file_size(hpath);
        for (auto& [name, e] : m.host_index.items()) {
            const std::string what = "bundle.json: host tensor " + name;
            const uint64_t bytes = checked_mul(checked_elements(e.at("shape"), what), m.host_bf16 ? 2 : 4, what);
            if (!in_range(e.at("offset").get<uint64_t>(), bytes, host_bytes))
                throw std::runtime_error(what + " lies past the end of " + host_file + " (" + std::to_string(host_bytes) +
                                         " bytes)");
        }
        if (!m.host_bf16) {
            m.host_tensors = read_file(hpath);
        } else {
            m.host_tensors.assign(static_cast<size_t>(fs::file_size(hpath)) * 2, 0);
            for (auto& [name, e] : m.host_index.items()) e["offset"] = e.at("offset").get<size_t>() * 2;
            std::ifstream hf(hpath, std::ios::binary);
            for (auto& [name, e] : m.bundle.at("host").items()) m.read_host(hf, name);
        }
        // the layout of the modulation and DT a selection writes (set_steps), checked now: no steps, nothing computed
        if (m.family->mod_params) {
            m.family->mod_params(m.host_weights(), m.bundle, {}, 0);
            const json& mod = m.bundle.at("mod");
            zimage::check_dt_layout(mod.at("element").get<size_t>(), mod.at("dt_slot_bytes").get<size_t>());
            if (m.bundle.contains("edit") && m.bundle.at("edit").contains("mod"))
                flux3::mod_params(m.host_weights(), m.bundle.at("edit").at("mod"), {}, 0);
        }
    } else {
        const json& resolutions = m.bundle.at("resolutions");
        if (resolutions.empty()) throw std::runtime_error("the bundle has no resolutions");
        m.default_steps = m.file_json(resolutions.begin().value().get<std::string>()).at("steps").get<int>();
        // a base checkpoint of the model: its own step count, not its schedules' (the distilled model's)
        if (m.bundle.contains("scheduler")) m.default_steps = m.bundle.at("scheduler").value("steps", m.default_steps);
    }
    // a model card may name more steps than the schedules' buffers hold (Krea 2 Raw: 52)
    m.default_steps = std::min(m.default_steps, kMaxSteps);
    m.dev = device ? *device : xrt::device(0u);

    for (const auto& s : m.buckets_only ? json::array() : m.manifest.at("sets")) {
        std::string name = s.get<std::string>();
        m.set_index[name] = static_cast<int>(m.set_names.size());
        m.set_names.push_back(name);
    }
    // token buckets, when the kernel set has them for the model's family (export_flex_kernels.py)
    json flex_set;
    std::string flex_why;
    const bool has_flex = read_flex_manifest(*m.kernel_set, &flex_set, &flex_why);
    const std::string flex_family = has_flex ? flex_set.value("family", std::string()) : std::string();
    if (has_flex && flex_family == m.bundle.at("family").get<std::string>()) m.flex = std::move(flex_set);
    if (m.buckets_only) {
        if (m.flex.is_null())
            throw std::runtime_error("kernel set " + kernels_name + " is not this model's: " +
                                     (has_flex ? "its token buckets are " + flex_family + "'s" : flex_why));
        m.vl_max = m.max_tokens;
    } else {
        const json& vl = m.manifest.at("valid_len");
        m.vl_stream = vl.at("stream").get<std::string>();
        m.vl_head = vl.at("head").get<std::string>();
        m.vl_max = vl.at("max").get<int>();
        if (m.vl_head.find("{n}") == std::string::npos || m.vl_max < m.max_tokens)
            throw std::runtime_error("kernel set " + kernels_name + ": its valid_len kernels do not cover " +
                                     std::to_string(m.max_tokens) + " tokens");
    }
    // every weight file is there (and is the one model.config records): weight_file throws otherwise
    for (const auto& [name, w] : m.bundle.at("weights").items()) m.weight_file(m.bundle, w);
    if (!m.low_memory) m.load_weights();

    if (m.bundle.contains("embed")) {
        const json& e = m.bundle.at("embed");
        const std::string name = e.at("file").get<std::string>();
        const fs::path file = m.files->path(name);
        // set_tokens reads a token's row of embed_dim at id x dim: every row of the table is in the file
        const std::string what = "bundle.json: the embedding table " + name;
        const int64_t rows = e.at("rows").get<int64_t>();
        if (rows < 1 || m.embed_dim < 1 ||
            checked_mul(checked_mul(static_cast<uint64_t>(rows), static_cast<uint64_t>(m.embed_dim), what), 2, what) >
                fs::file_size(file))
            throw std::runtime_error(what + " is shorter than its " + std::to_string(rows) + " rows of " +
                                     std::to_string(m.embed_dim));
        m.embed.open(file, std::ios::binary);
        if (!m.embed) throw std::runtime_error("cannot open the embedding table " + file.string());
    }
    // a model distilled to a fixed grid runs its bundle's sigmas, steps + 1 of them (set_steps)
    if (m.family->fixed_grid) {
        const json& sch = m.bundle.at("scheduler");
        if (sch.at("sigmas").size() != sch.at("steps").get<size_t>() + 1)
            throw std::runtime_error("bundle.json: the scheduler's sigmas are not its steps + 1");
    }
    if (id == Family::kAnima) {
        if (!m.bundle.contains("text")) throw std::runtime_error("the model has no text encoder (export_anima_text.py)");
        m.part(m.parts.anima_text, "text");
    } else if (id == Family::kMoss) {
        if (!m.bundle.contains("text")) throw std::runtime_error("the model has no text encoder (export_moss_text.py)");
        m.part(m.parts.moss_text, "text");
    } else if (id == Family::kIdeogram) {
        if (!m.bundle.contains("text") || !m.bundle.at("text").contains("file"))
            throw std::runtime_error("the model has no text encoder (export_ideogram_text.py)");
        m.part(m.parts.ideogram_text, "text");
    } else if (id == Family::kH3) {
        if (!m.bundle.contains("text") || !m.bundle.at("text").contains("file"))
            throw std::runtime_error("the model has no text encoder (export_h3_text.py)");
        m.part(m.parts.h3_text, "text");
        if (!m.bundle.contains("vae_image")) throw std::runtime_error("the model has no image decoder (export_h3_vae.py)");
        m.part(m.parts.h3_vae, "vae_image");
    } else if (id == Family::kQwen21) {
        // edits: the vision tower of the GGUF the edit entry names (the stable-diffusion.cpp entry's mmproj file),
        // made with the first edit; without the file (optional in model.config) the edit entry is gone and with it the
        // edits
        if (m.bundle.contains("edit") && m.bundle.at("edit").contains("vision")) {
            const fs::path vision = m.files->path(m.bundle.at("edit").at("vision").at("file").get<std::string>());
            m.parts.qwen_vision.set([vision] { return std::make_unique<qwen21::VisionEncoder>(vision); });
        }
    } else if (id == Family::kAceStep) {
        if (!m.bundle.contains("text") || !m.bundle.at("text").contains("file"))
            throw std::runtime_error("the model has no text encoder (export_acestep_text.py)");
        if (!m.bundle.contains("vae_audio")) throw std::runtime_error("the model has no audio decoder (export_oobleck.py)");
        m.part(m.parts.acestep_text, "text");
        m.part(m.parts.audio_vae, "vae_audio");
        // the audio tasks' parts are made by the first request with audio
        if (m.bundle.contains("vae_audio_encoder"))
            m.parts.audio_encoder.set([&m] { return std::make_unique<oobleck::Encoder>(*m.files, m.bundle.at("vae_audio_encoder")); });
        if (m.bundle.contains("audio_codes"))
            m.parts.audio_codes.set([&m] { return std::make_unique<acestep::AudioCodes>(*m.files, m.bundle.at("audio_codes")); });
        m.audio = true;
        if (m.bundle.at("text").contains("null_condition")) {
            const std::vector<char> row = m.file_bytes(m.bundle.at("text").at("null_condition").get<std::string>());
            m.null_condition.resize(row.size() / 4);
            std::memcpy(m.null_condition.data(), row.data(), m.null_condition.size() * 4);
        }
    } else if (id == Family::kStableAudio) {
        // Stable Audio 3: its condition and autoencoder on the CPU, read from the GGUF itself (no files of their own)
        const std::shared_ptr<const gguf::File> g = m.files->gguf();
        if (!g) throw std::runtime_error("Stable Audio 3 loads from its GGUF file");
        const size_t hidden = m.bundle.at("gguf").at("hidden").get<size_t>();
        const size_t depth = m.bundle.at("gguf").at("depth").get<size_t>();
        m.parts.sa3_text.set([g, hidden, depth] { return std::make_unique<sa3::Conditioner>(g, hidden, depth); });
        m.parts.sa3_vae.set([g] { return std::make_unique<sa3::Autoencoder>(g); });
        if (!m.low_memory) {
            m.parts.sa3_text.operator->();
            m.parts.sa3_vae.operator->();
        }
        m.audio = true;
        m.sa3 = true;
    } else if (id == Family::kMossSfx) {
        // MOSS-SoundEffect v2: its text path from the cache's text_encoder.bin, its DAC decoder from the GGUF itself
        const std::shared_ptr<const gguf::File> g = m.files->gguf();
        if (!g) throw std::runtime_error("MOSS-SoundEffect v2 loads from its GGUF file");
        m.part(m.parts.sfx_text, "text");
        const std::string prefix = m.bundle.at("vae_audio").value("prefix", std::string("vae/"));
        m.parts.sfx_dac.set([g, prefix] { return std::make_unique<mosssfx::Dac>(*g, prefix); });
        if (!m.low_memory) m.parts.sfx_dac.operator->();
        m.audio = true;
        m.sfx = true;
    } else if (id == Family::kLtx25) {
        if (!m.bundle.contains("text") || !m.bundle.at("text").contains("file"))
            throw std::runtime_error("the model has no text encoder (export_ltx25_text.py)");
        if (!m.bundle.contains("vae_video")) throw std::runtime_error("the model has no video decoder (export_ltx25_vae.py)");
        m.part(m.parts.ltx_text, "text");
        m.part(m.parts.ltx_vae, "vae_video");
        m.video = true;
    } else if (id == Family::kH3Video) {
        // MiniMax-H3-Video: H3's text path (its "lm" part may be another bundle's text encoder file) and the video
        // ViT decoder
        if (!m.bundle.contains("text") || !m.bundle.at("text").contains("file"))
            throw std::runtime_error("the model has no text encoder (export_h3_text.py)");
        if (!m.bundle.contains("vae_video")) throw std::runtime_error("the model has no video decoder (export_h3v_vae.py)");
        m.part(m.parts.h3_text, "text");
        m.part(m.parts.h3v_vae, "vae_video");
        m.video = true;
        // its sound, where the folder has the audio decoder (export_h3_audio.py); without it the audio rows are made
        // and not decoded
        if (m.bundle.contains("vae_audio") && m.bundle.at("vae_audio").value("kind", std::string()) == "bigvgan")
            m.part(m.parts.h3v_audio, "vae_audio");
        // the decoder's blocks on the NPU: a configuration of the kernel set and the bundle's files for it, of one
        // layout (STRIXFLOW_H3V_VAE_CPU=1 keeps them on the CPU, to compare the two)
        if (m.flex.contains("vae") && m.bundle.contains("vae") && !m.debug.h3v_vae_cpu) {
            const json s = m.file_json(m.bundle.at("vae").get<std::string>());
            m.h3v_blocks = s.contains("decoder") && !s.value("layout", std::string()).empty() &&
                           s.value("layout", std::string()) == m.flex.at("vae").value("layout", std::string());
        }
    }
    if (m.files->exists("preview.json")) {
        const json p = m.file_json("preview.json");
        m.preview_values = p.at("values").get<int>();
        for (const auto& row : p.at("matrix"))
            for (const auto& v : row) m.preview_matrix.push_back(v.get<float>());
        if (m.preview_matrix.size() != static_cast<size_t>(m.preview_values + 1) * 12)
            throw std::runtime_error("preview.json: the matrix is not (values + 1) x 12");
    }
}

void Engine::Impl::load_weights() {
    const Probe probe("weights");
    std::map<fs::path, size_t> sizes;
    for (auto& [name, w] : bundle.at("weights").items()) {
        const fs::path wpath = weight_file(bundle, w);
        auto known = sizes.find(wpath);
        if (known == sizes.end()) known = sizes.emplace(wpath, static_cast<size_t>(fs::file_size(wpath))).first;
        size_t off = w.at("offset").get<size_t>(), bytes = w.at("bytes").get<size_t>();
        if (!in_range(off, bytes, known->second)) throw std::runtime_error(wpath.string() + " is shorter than " + name + " needs");
        Buf b = alloc(bytes, true);
        // in large unbuffered reads: an ifstream's 4 KB ones crawl when anything else uses the disk
        cpu_text::read_file(wpath, off, bytes, b.bo.map<char*>(), 4);
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        weights.emplace(name, std::move(b));
    }
}

void Engine::Impl::ensure_weights() {
    if (!weights.empty()) return;
    load_weights();
    lora_weights.clear();                                // the file's weights: no LoRA in them
    if (!lora_files.empty()) set_loras(lora_files, nullptr);
}

std::unique_ptr<Engine::Impl::Res> Engine::Impl::release_npu(Res* keep) {
    std::unique_ptr<Res> kept;
    if (keep) {
        kept = std::move(res.at(keep->key));
        kept->free_device();
    }
    cur = nullptr;
    vae = nullptr;
    res.clear();
    weights.clear();
    edit_loaded = false;
    return kept;
}

void Engine::Impl::CpuParts::release_text() {
    anima_text.release();
    moss_text.release();
    ideogram_text.release();
    h3_text.release();
    ltx_text.release();
    sa3_text.release();
    sfx_text.release();
}

void Engine::Impl::CpuParts::release_all() {
    release_text();
    acestep_text.release();
    h3_vae.release();
    audio_vae.release();
    audio_encoder.release();
    audio_codes.release();
    ltx_vae.release();
    h3v_vae.release();
    h3v_audio.release();
    sa3_vae.release();
    sfx_dac.release();
    qwen_vision.release();
}

void Engine::Impl::release_parts() {
    parts.release_all();
    encoder.reset();
}

void Engine::Impl::load_edit() {
    if (edit_loaded) return;
    const Probe probe("edit weights");
    ensure_weights();
    const json& e = bundle.at("edit");
    // an edit's own GEMM weights (FLUX.3's image_cond blocks; Ideogram 4.6 has none: its references run through the
    // image's blocks)
    if (e.contains("weights_file")) {
        for (auto& [name, w] : e.at("weights").items()) {
            const fs::path wpath = weight_file(e, w);
            const size_t off = w.at("offset").get<size_t>(), bytes = w.at("bytes").get<size_t>();
            if (!in_range(off, bytes, static_cast<size_t>(fs::file_size(wpath))))
                throw std::runtime_error(wpath.string() + " is shorter than " + name + " needs");
            Buf b = alloc(bytes, true);
            cpu_text::read_file(wpath, off, bytes, b.bo.map<char*>(), 4);
            b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            weights.emplace(name, std::move(b));
        }
    }
    // an edit's host tensors (bf16: FLUX.3's reference modulation heads, Ideogram 4.6's reference embedding): after
    // the host tensors (bundle.json "host_file"), as fp32. MOSS-Image's edits have none: the model's own blocks and
    // modulation
    if (!e.contains("host_file")) {
        edit_loaded = true;
        return;
    }
    const fs::path hpath = files->path(e.at("host_file").get<std::string>());
    std::ifstream hf(hpath, std::ios::binary);
    for (auto& [name, h] : e.at("host").items()) {
        if (host_index.contains(name)) continue;         // read before a release: the host's tensors stay
        const uint64_t n = checked_elements(h.at("shape"), "bundle.json: edit host tensor " + name);
        std::vector<uint16_t> bits(n);
        hf.seekg(h.at("offset").get<std::streamoff>());
        hf.read(reinterpret_cast<char*>(bits.data()), static_cast<std::streamsize>(n * 2));
        if (!hf) throw std::runtime_error("cannot read host tensor " + name + " from " + hpath.string());
        const size_t at = host_tensors.size();
        host_tensors.resize(at + n * 4);
        for (size_t i = 0; i < n; ++i) {
            const float v = cpu_text::bf16_to_f32(bits[i]);
            std::memcpy(host_tensors.data() + at + i * 4, &v, 4);
        }
        host_index[name] = {{"offset", at}, {"shape", h.at("shape")}};
    }
    edit_loaded = true;
}

}  // namespace open_diffusion

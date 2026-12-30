// A model's transformer packed from a user's checkpoint. See transformer_pack.hpp.
#include "transformer_pack.hpp"

#include "gguf.hpp"
#include "kernel_store.hpp"
#include "model_files.hpp"
#include "npu_cache.hpp"
#include "tensor_source.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <thread>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "../third_party/miniz/miniz.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion {

std::shared_ptr<const KernelStore> find_kernels(const ModelFiles& model, const std::string& kernels_dir,
                                                std::string* report);

namespace transformer_pack {

namespace {

constexpr const char* kParams = "params.bin";
// The image families whose kernel sets the library may hold, for a check without a base (the families with a pack
// map are packed, the others named)
const char* const kImageFamilies[] = {
    "Z-Image-Turbo-NPU2", "FLUX.2-klein-4B-NPU2", "Qwen-Image-2.1-Turbo-NPU2", "Krea-2-Turbo-NPU2",
    "FLUX.3-image-klein-NPU2", "Anima-Turbo-NPU2", "MOSS-Image-Turbo-NPU2", "Ideogram-4.6-TurboTime-NPU2",
    "MiniMax-H3-Image-NPU2"};

// Tensors that tell the families without a pack map (diffusers' names and ComfyUI's), so a check names what a file
// is: {family, {any of these names}}
struct Signature {
    const char* family;
    const char* name;
    std::vector<const char*> tensors;
};
const std::vector<Signature>& signatures() {
    static const std::vector<Signature> s = {
        {"Z-Image-Turbo-NPU2", "Z-Image", {"cap_embedder.1.weight", "x_pad_token"}},
        {"FLUX.2-klein-4B-NPU2", "FLUX.2 [klein]", {"double_stream_modulation_img.linear.weight",
                                                    "double_stream_modulation_img.lin.weight"}},
        {"FLUX.3-image-klein-NPU2", "FLUX.3 [klein]", {"early_stream_modulations.image.linear.weight",
                                                       "target_timestep_embedder.linear_1.weight"}},
        {"Krea-2-Turbo-NPU2", "Krea 2", {"text_fusion.projector.weight", "txtfusion.projector.weight"}},
        {"Qwen-Image-2.1-Turbo-NPU2", "Qwen Image 2.1", {"txt_in.text_norm.weight"}},
        {"Anima-Turbo-NPU2", "Anima", {"llm_adapter.embed.weight", "t_embedding_norm.weight"}},
        {"MOSS-Image-Turbo-NPU2", "MOSS-Image", {"shared_block_modulation.weight", "video_head_modulation.weight"}},
        {"Ideogram-4.6-TurboTime-NPU2", "Ideogram 4.6", {"embed_image_indicator.weight", "llm_cond_proj.weight"}},
        {"MiniMax-H3-Image-NPU2", "MiniMax-H3", {"token_refiner.final_norm.weight"}},
    };
    return s;
}

std::vector<Run> runs_of(const json& a) {
    std::vector<Run> out;
    for (const auto& r : a) {
        if (!r.is_array() || r.size() != 4) throw std::runtime_error("a run is not [src, dst, count, step]");
        out.push_back({r[0].get<int64_t>(), r[1].get<int64_t>(), r[2].get<int64_t>(), r[3].get<int64_t>()});
        if (out.back().src < 0 || out.back().dst < 0 || out.back().count < 0)
            throw std::runtime_error("a run has a negative index");
    }
    return out;
}

std::string expand_n(std::string s, int64_t n) {
    for (size_t at; (at = s.find("{n}")) != std::string::npos;) s.replace(at, 3, std::to_string(n));
    return s;
}

uint16_t bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return static_cast<uint16_t>((u >> 16) | 0x40);   // a NaN stays one
    return static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

uint64_t product(const std::vector<int64_t>& s) {
    uint64_t n = 1;
    for (int64_t d : s) n *= static_cast<uint64_t>(d);
    return n;
}

// a shape without its dimensions of 1 ([1, 3840] is [3840])
std::vector<int64_t> squeezed(const std::vector<int64_t>& s) {
    std::vector<int64_t> out;
    for (int64_t d : s)
        if (d != 1) out.push_back(d);
    return out;
}

std::string shape_text(const std::vector<int64_t>& s) {
    std::string t = "[";
    for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
    return t + "]";
}

// A rename pattern (with "{n}" for a block number) matched at the start of a name or after a '.': the name with it
// replaced, "" when it does not match.
std::string rename(const std::string& name, const std::string& from, const std::string& to) {
    if (from.find("{n}") == std::string::npos) {
        for (size_t at = name.find(from); at != std::string::npos; at = name.find(from, at + 1))
            if (at == 0 || from[0] == '.' || name[at - 1] == '.')
                return name.substr(0, at) + to + name.substr(at + from.size());
        return "";
    }
    std::string pat;
    for (size_t i = 0; i < from.size(); ++i) {
        if (from.compare(i, 3, "{n}") == 0) {
            pat += "([0-9]+)";
            i += 2;
            continue;
        }
        const char c = from[i];
        if (std::strchr(".^$|()[]{}*+?\\", c)) pat += '\\';
        pat += c;
    }
    const std::regex re(pat);
    for (std::sregex_iterator it(name.begin(), name.end(), re), end; it != end; ++it) {
        const size_t at = static_cast<size_t>(it->position(0));
        if (at != 0 && from[0] != '.' && name[at - 1] != '.') continue;
        return name.substr(0, at) + expand_n(to, std::stoll((*it)[1].str())) + name.substr(at + it->length(0));
    }
    return "";
}

// Whether name is the part pattern (with "{n}", or a suffix when it starts with '.'): *base is the name less the
// suffix, *n the block number.
bool match_part(const std::string& name, const std::string& part, std::string* base, int64_t* n) {
    if (!part.empty() && part[0] == '.') {
        if (name.size() <= part.size() || name.compare(name.size() - part.size(), part.size(), part) != 0) return false;
        *base = name.substr(0, name.size() - part.size());
        *n = -1;
        return true;
    }
    std::string pat;
    for (size_t i = 0; i < part.size(); ++i) {
        if (part.compare(i, 3, "{n}") == 0) {
            pat += "([0-9]+)";
            i += 2;
            continue;
        }
        if (std::strchr(".^$|()[]{}*+?\\", part[i])) pat += '\\';
        pat += part[i];
    }
    std::smatch m;
    if (!std::regex_match(name, m, std::regex(pat))) return false;
    *base = "";
    *n = m.size() > 1 ? std::stoll(m[1].str()) : -1;
    return true;
}

std::string instantiate(const std::string& pattern, const std::string& base, int64_t n) {
    if (!pattern.empty() && pattern[0] == '.') return base + pattern;
    return n >= 0 ? expand_n(pattern, n) : pattern;
}

std::string sha256_of(const std::vector<char>& d) {
    return npu_cache::hex_sha256(reinterpret_cast<const uint8_t*>(d.data()), d.size());
}

std::string sha256_file_range(const fs::path& file, uint64_t offset, uint64_t n) {
    std::ifstream f(file, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path_utf8(file));
    std::vector<char> data(static_cast<size_t>(n));
    f.seekg(static_cast<std::streamoff>(offset));
    if (!f.read(data.data(), static_cast<std::streamsize>(n))) throw std::runtime_error("cannot read " + path_utf8(file));
    return sha256_of(data);
}

std::mutex& root_mutex() {
    static std::mutex m;
    return m;
}

// fn(i) for i in [0, n) on the machine's threads (npu_cache::parallel_for, at most 16)
void parallel(size_t n, const std::function<void(size_t)>& fn) { npu_cache::parallel_for(n, fn); }

}  // namespace

void set_cache_root(const std::string& root) { npu_cache::set_root(root); }

std::string cache_root() { return npu_cache::root(); }

// ---- the map

PackMap PackMap::parse(const std::vector<char>& text, const std::string& what) {
    PackMap m;
    try {
        const json j = json::parse(text.begin(), text.end());
        if (j.value("format", std::string()) != kMapFormat)
            throw std::runtime_error("it is not format " + std::string(kMapFormat));
        m.hash = sha256_of(text);
        m.family = j.at("family").get<std::string>();
        for (auto& [name, shape] : j.at("tensors").items()) m.tensors[name] = shape.get<std::vector<int64_t>>();
        // a table's weights, host tensors and params slots: the bundle's own (the map's top level), then each section's
        const auto table = [&](const json& t, Section& s) {
            std::set<std::string> reads;
            for (const auto& e : t.at("weights")) {
                const bool blocks = e.contains("n");
                const int64_t first = blocks ? e.at("n")[0].get<int64_t>() : 0, last = blocks ? e.at("n")[1].get<int64_t>() : 0;
                if (last < first || last - first > 10000) throw std::runtime_error("a weight's block range is not one");
                for (int64_t n = first; n <= last; ++n) {
                    Weight w;
                    w.name = blocks ? expand_n(e.at("name").get<std::string>(), n) : e.at("name").get<std::string>();
                    w.K = e.at("K").get<int64_t>();
                    w.N = e.at("N").get<int64_t>();
                    if (w.K <= 0 || w.N <= 0 || w.K % 64 || w.N % 128 || w.K > (1 << 20) || w.N > (1 << 22))
                        throw std::runtime_error("the weight " + w.name + " is not whole GEMM tiles");
                    for (const auto& p : e.at("place")) {
                        Place pl;
                        pl.tensor = blocks ? expand_n(p.at("tensor").get<std::string>(), n) : p.at("tensor").get<std::string>();
                        pl.coef = p.at("coef").get<float>();
                        if (p.contains("flat")) {
                            pl.flat = true;
                            pl.runs = runs_of(p.at("flat"));
                        } else {
                            pl.rows = runs_of(p.at("rows"));
                            pl.cols = runs_of(p.at("cols"));
                        }
                        if (!m.tensors.count(pl.tensor)) throw std::runtime_error("the weight " + w.name + " reads " + pl.tensor +
                                                                                 ", which it does not list");
                        reads.insert(pl.tensor);
                        w.place.push_back(std::move(pl));
                    }
                    s.weights.push_back(std::move(w));
                }
            }
            for (const auto& h : t.at("host")) {
                s.host.push_back({h.at("name").get<std::string>(), h.at("tensor").get<std::string>(),
                                  h.value("dtype", std::string("f32")), h.value("variant", false)});
                if (!m.tensors.count(s.host.back().tensor)) throw std::runtime_error("the host tensor " + s.host.back().name + " is not listed");
                reads.insert(s.host.back().tensor);
            }
            for (const auto& p : t.at("params")) {
                ParamTensor pt{p.at("tensor").get<std::string>(), runs_of(p.at("runs")), p.value("add", 0.f), {}};
                for (const auto& f : p.value("f32", json::array())) {
                    if (!f.is_array() || f.size() != 3) throw std::runtime_error("a float32 slot is not [src, dst, add]");
                    pt.f32.push_back({f[0].get<int64_t>(), f[1].get<int64_t>(), f[2].get<float>()});
                }
                if (!m.tensors.count(pt.tensor)) throw std::runtime_error("the params tensor " + pt.tensor + " is not listed");
                reads.insert(pt.tensor);
                s.params.push_back(std::move(pt));
            }
            s.tensors.assign(reads.begin(), reads.end());
        };
        m.sections.emplace_back();
        table(j, m.sections[0]);
        // the text path's tensors: needed as the bundle's own table's are
        if (j.contains("text")) {
            const json& t = j.at("text");
            m.text.entry = t.value("entry", std::string("text"));
            m.text.file = t.value("file", std::string("transformer_text.bin"));
            if (!ModelFiles::is_weight_name(m.text.file)) throw std::runtime_error("the text file is not a weight file's name");
            std::set<std::string> reads(m.sections[0].tensors.begin(), m.sections[0].tensors.end());
            for (const auto& e : t.at("tensors")) {
                m.text.tensors.push_back({e.at("name").get<std::string>(), e.at("tensor").get<std::string>()});
                if (!m.tensors.count(m.text.tensors.back().tensor))
                    throw std::runtime_error("the text tensor " + m.text.tensors.back().tensor + " is not listed");
                reads.insert(m.text.tensors.back().tensor);
            }
            m.sections[0].tensors.assign(reads.begin(), reads.end());
        }
        for (const auto& g : j.value("groups", json::array()))
            m.groups.push_back({g.at("name").get<std::string>(), g.at("parts").get<std::vector<std::string>>()});
        // a family's computed file: its tensors are needed as the bundle's own table's are
        if (j.contains("mod")) {
            const json& t = j.at("mod");
            m.mod.kind = t.at("kind").get<std::string>();
            if (m.mod.kind != "h3") throw std::runtime_error("its mod kind " + m.mod.kind + " is not one this library computes");
            m.mod.tensors = t.at("tensors").get<std::vector<std::string>>();
            for (const auto& f : t.value("free", json::array())) m.mod.free.insert(f.get<std::string>());
            std::set<std::string> reads(m.sections[0].tensors.begin(), m.sections[0].tensors.end());
            for (const std::string& n : m.mod.tensors) {
                if (!m.tensors.count(n)) throw std::runtime_error("the mod tensor " + n + " is not listed");
                reads.insert(n);
            }
            m.sections[0].tensors.assign(reads.begin(), reads.end());
        }
        for (const auto& t : j.value("sections", json::array())) {
            Section s;
            s.entry = t.at("entry").get<std::string>();
            s.entries = t.value("entries", std::vector<std::string>{s.entry});
            s.feature = t.value("feature", s.entry);
            s.params_file = t.at("params_file").get<std::string>();
            if (s.entry.empty() || !ModelFiles::is_bare_name(s.params_file) || s.params_file.find('.') == std::string::npos)
                throw std::runtime_error("a section has no entry or no params file");
            table(t, s);
            // a section's own tensors: those the bundle's own table does not read
            std::vector<std::string> own;
            for (const std::string& n : s.tensors)
                if (!std::binary_search(m.sections[0].tensors.begin(), m.sections[0].tensors.end(), n)) own.push_back(n);
            s.tensors = std::move(own);
            m.sections.push_back(std::move(s));
        }
        for (const auto& l : j.value("aliases", json::array())) {
            Layout lay;
            lay.name = l.at("name").get<std::string>();
            for (const auto& r : l.value("renames", json::array()))
                lay.renames.emplace_back(r.at(0).get<std::string>(), r.at(1).get<std::string>());
            for (const auto& f : l.value("fused", json::array())) {
                Fused fu;
                fu.into = f.at("into").get<std::string>();
                fu.parts = f.at("parts").get<std::vector<std::string>>();
                if (f.contains("rows")) fu.rows = f.at("rows").get<std::vector<std::vector<int64_t>>>();
                lay.fused.push_back(std::move(fu));
            }
            m.layouts.push_back(std::move(lay));
        }
        m.detect = j.value("detect", std::vector<std::string>());
    } catch (const std::exception& e) {
        throw std::runtime_error(what + " is not a pack map this library reads: " + e.what());
    }
    return m;
}

std::shared_ptr<const PackMap> find_map(const std::string& family, const KernelStore* kernels, std::string* why) {
    // the kernel set the load uses, else the library's set of the family
    if (kernels && kernels->exists(kMapFile)) {
        return std::make_shared<const PackMap>(PackMap::parse(kernels->bytes(kMapFile), kernels->describe() + "'s " + kMapFile));
    }
    std::string w;
    auto embedded = embedded_kernels(family, &w);
    if (!embedded) {
        *why = w;
        return nullptr;
    }
    if (!embedded->exists(kMapFile)) {
        *why = "its kernel set has no pack map";
        return nullptr;
    }
    return std::make_shared<const PackMap>(PackMap::parse(embedded->bytes(kMapFile), embedded->describe() + "'s " + kMapFile));
}

// ---- the view

View::View(std::shared_ptr<const tensors::Source> source, const PackMap& map) : source_(std::move(source)), map_(map) {
    // the prefix under which the most of the family's telling tensors are found
    static const char* const prefixes[] = {"", "model.diffusion_model.", "diffusion_model.", "transformer.", "model.",
                                           "unet.", "net."};
    int best = -1;
    for (const char* p : prefixes) {
        prefix_ = p;
        int found = 0;
        for (const std::string& d : map.detect) {
            std::vector<Segment> s;
            std::string why, lay;
            if (resolve(d, &s, &why, &lay) || !why.empty()) ++found;   // found, if perhaps of another shape
        }
        if (found > best) {
            best = found;
            detected_ = found;
            layout_ = p;
        }
    }
    prefix_ = layout_;
    layout_.clear();
    std::map<std::string, int> layouts;
    std::vector<std::string> problems, missing;
    std::set<std::string> seen;
    // the tensors a file must have: the bundle's own table's, but the host tensors only some bases read
    std::set<std::string> required(map.root().tensors.begin(), map.root().tensors.end());
    for (const HostTensor& h : map.root().host)
        if (h.variant) required.erase(h.tensor);
    for (const auto& [name, shape] : map.tensors) {
        std::vector<Segment> segs;
        std::string why, lay;
        const bool needed = required.count(name) != 0;
        if (!resolve(name, &segs, &why, &lay)) {
            status_[name] = why.empty() ? "missing" : why;
            if (!needed) continue;
            if (why.empty()) missing.push_back(name);
            else problems.push_back(why);
            continue;
        }
        ++layouts[lay];
        std::string bad;
        for (const Segment& s : segs) {
            const tensors::Info& i = source_->info(s.source);
            if (!i.problem.empty() && bad.empty()) bad = "its tensor " + s.source + ": " + i.problem;
            if (seen.insert(s.source).second) ++types_[i.type];
        }
        status_[name] = bad;
        if (!bad.empty() && needed) problems.push_back(bad);
        where_[name] = std::move(segs);
    }
    // the layout of the names that differ from the planner's (most of a model's names are the same in every layout)
    int most = 0;
    for (const auto& [l, c] : layouts)
        if (l != "diffusers" && c > most) {
            most = c;
            layout_ = l;
        }
    if (layout_.empty()) layout_ = "diffusers";
    // what is there but not as the model has it (a shape, a type) first, then what is missing
    if (!problems.empty()) {
        problem_ = problems[0];
        for (size_t i = 1; i < std::min<size_t>(problems.size(), 3); ++i) problem_ += "; " + problems[i];
        if (problems.size() > 3) problem_ += "; and " + std::to_string(problems.size() - 3) + " more of the kind";
    }
    if (!missing.empty())
        problem_ += (problem_.empty() ? "" : "; ") + std::string("it lacks ") + std::to_string(missing.size()) + " of the model's " +
                    std::to_string(required.size()) + " tensors (" + missing[0] +
                    (missing.size() > 1 ? ", " + missing[1] : "") + (missing.size() > 2 ? ", ..." : "") + ")";
}

std::string View::status(const std::string& canonical) const {
    auto it = status_.find(canonical);
    return it == status_.end() ? "missing" : it->second;
}

bool View::has(const Section& section, std::string* why) const {
    std::vector<std::string> missing;
    for (const std::string& t : section.tensors) {
        const std::string s = status(t);
        if (s == "missing") {
            missing.push_back(t);
        } else if (!s.empty()) {
            *why = s;
            return false;
        }
    }
    if (missing.empty()) return true;
    *why = missing.size() == section.tensors.size()
               ? "the file has none of its " + std::to_string(section.tensors.size()) + " tensors (" + missing[0] + ", ...)"
               : "the file lacks " + std::to_string(missing.size()) + " of its " + std::to_string(section.tensors.size()) +
                     " tensors (" + missing[0] + (missing.size() > 1 ? ", ..." : "") + ")";
    return false;
}

bool View::resolve(const std::string& canonical, std::vector<Segment>* out, std::string* why, std::string* layout) const {
    const std::vector<int64_t>& want = map_.tensors.at(canonical);
    const int64_t rows = want.empty() ? 1 : want[0];
    const uint64_t inner = want.empty() ? 1 : product(want) / static_cast<uint64_t>(std::max<int64_t>(rows, 1));
    const auto whole = [&](const std::string& src, const std::string& lay) {
        const tensors::Info& i = source_->info(src);
        // a tensor of any shape (a family's computed file reads it as it is: read_free)
        if (map_.mod.free.count(canonical)) {
            *out = {{src, 0, 0, i.shape.empty() ? 1 : i.shape[0]}};
            *layout = lay;
            return true;
        }
        // another layout may keep a tensor flat (ComfyUI's Krea 2 modulation table: [36864] for [6, 6144])
        const bool flat_alias = lay != "diffusers" && i.count == product(want) && (i.shape.size() == 1 || want.size() == 1);
        if (squeezed(i.shape) != squeezed(want) && !flat_alias) {
            *why = "its tensor " + src + " is " + shape_text(i.shape) + " where the model's " + canonical + " is " +
                   shape_text(want) + " (another size of the model?)";
            return false;
        }
        *out = {{src, 0, 0, rows}};
        *layout = lay;
        return true;
    };
    if (source_->has(prefix_ + canonical)) return whole(prefix_ + canonical, "diffusers");
    for (const Layout& l : map_.layouts) {
        std::string name = canonical;
        bool renamed = false;
        for (const auto& [from, to] : l.renames) {
            const std::string r = rename(name, from, to);
            if (!r.empty()) {
                name = r;
                renamed = true;
            }
        }
        if (renamed && source_->has(prefix_ + name)) return whole(prefix_ + name, l.name);
        for (const Fused& f : l.fused) {
            for (size_t j = 0; j < f.parts.size(); ++j) {
                std::string base;
                int64_t n = -1;
                if (!match_part(canonical, f.parts[j], &base, &n)) continue;
                const std::string into = prefix_ + instantiate(f.into, base, n);
                if (!source_->has(into)) continue;
                const tensors::Info& i = source_->info(into);
                const uint64_t src_rows = i.shape.empty() ? 1 : static_cast<uint64_t>(i.shape[0]);
                const uint64_t src_inner = i.shape.empty() ? 1 : i.count / std::max<uint64_t>(src_rows, 1);
                if (src_inner != inner) {
                    *why = "its tensor " + into + " is " + shape_text(i.shape) + ": rows of " + std::to_string(src_inner) +
                           " values, the model's " + canonical + " has rows of " + std::to_string(inner) +
                           " (another size of the model?)";
                    return false;
                }
                std::vector<Segment> segs;
                if (!f.rows.empty()) {
                    for (const auto& r : f.rows) {
                        if (r.size() != 3) throw std::runtime_error("a fused row run is not [src, dst, rows]");
                        segs.push_back({into, r[0], r[1], r[2]});
                    }
                } else {
                    int64_t at = 0;
                    for (size_t k = 0; k < j; ++k) {
                        const std::string part = instantiate(f.parts[k], base, n);
                        auto it = map_.tensors.find(part);
                        if (it == map_.tensors.end() || it->second.empty()) {
                            *why = "the pack map's fused " + f.into + " names " + part + ", which it does not list";
                            return false;
                        }
                        at += it->second[0];
                    }
                    segs.push_back({into, at, 0, rows});
                }
                for (const Segment& s : segs)
                    if (s.src_row < 0 || s.dst_row < 0 || s.rows < 0 || static_cast<uint64_t>(s.src_row + s.rows) > src_rows ||
                        s.dst_row + s.rows > rows) {
                        *why = "its tensor " + into + " is " + shape_text(i.shape) + ", too few rows for the model's " +
                               canonical + " " + shape_text(want) + " (another size of the model?)";
                        return false;
                    }
                *out = std::move(segs);
                *layout = l.name;
                return true;
            }
        }
    }
    return false;
}

std::vector<float> View::read(const std::string& canonical) const {
    auto it = where_.find(canonical);
    if (it == where_.end()) throw std::runtime_error("the checkpoint has no " + canonical + (problem_.empty() ? "" : ": " + problem_));
    const std::vector<int64_t>& want = map_.tensors.at(canonical);
    const uint64_t count = product(want);
    const int64_t rows = want.empty() ? 1 : want[0];
    const uint64_t inner = count / static_cast<uint64_t>(std::max<int64_t>(rows, 1));
    std::vector<float> out(static_cast<size_t>(count));
    for (const Segment& s : it->second) {
        const tensors::Info& i = source_->info(s.source);
        const uint64_t first = static_cast<uint64_t>(s.src_row) * inner, n = static_cast<uint64_t>(s.rows) * inner;
        float* dst = out.data() + static_cast<uint64_t>(s.dst_row) * inner;
        if (inner % i.block == 0 && n >= (uint64_t(1) << 20)) {
            // rows in parallel, each part whole blocks
            const uint64_t rows_per = std::max<uint64_t>(1, (uint64_t(1) << 18) / inner);
            const uint64_t parts = (static_cast<uint64_t>(s.rows) + rows_per - 1) / rows_per;
            parallel(static_cast<size_t>(parts), [&](size_t p) {
                const uint64_t r0 = p * rows_per, r1 = std::min<uint64_t>(static_cast<uint64_t>(s.rows), r0 + rows_per);
                source_->read(s.source, first + r0 * inner, (r1 - r0) * inner, dst + r0 * inner);
            });
        } else if (first % i.block == 0 && n % i.block == 0) {
            source_->read(s.source, first, n, dst);
        } else {
            // a slice that cuts a block: the whole tensor, then the rows
            const std::vector<float> all = source_->floats(s.source);
            std::memcpy(dst, all.data() + first, static_cast<size_t>(n) * 4);
        }
    }
    return out;
}

std::vector<float> View::read_free(const std::string& canonical, std::vector<int64_t>* shape) const {
    auto it = where_.find(canonical);
    if (it == where_.end() || it->second.size() != 1)
        throw std::runtime_error("the checkpoint has no " + canonical + (problem_.empty() ? "" : ": " + problem_));
    *shape = source_->info(it->second[0].source).shape;
    return source_->floats(it->second[0].source);
}

// ---- the files

namespace {

// The offset of each packed weight of a section in its table's weights file: an entry "w:<name>" of the table is a
// weight of the section at its packed size, or a group of the map's (its parts back to back: MiniMax-H3's w:pdd).
// *end: the file's size.
std::map<std::string, uint64_t> weight_offsets(const Section& s, const json& table, const PackMap& map, uint64_t* end) {
    const std::string wfile = table.at("weights_file").get<std::string>();
    std::map<std::string, const Weight*> by_name;
    for (const Weight& w : s.weights) by_name[w.name] = &w;
    const auto bytes_of = [](const Weight& w) { return static_cast<uint64_t>(w.K * w.N * 9 / 8); };
    std::map<std::string, uint64_t> out;
    *end = 0;
    for (auto& [key, e] : table.at("weights").items()) {
        if (e.value("file", wfile) != wfile) continue;
        const std::string name = key.rfind("w:", 0) == 0 ? key.substr(2) : key;
        const uint64_t at = e.at("offset").get<uint64_t>(), bytes = e.at("bytes").get<uint64_t>();
        *end = std::max(*end, at + bytes);
        auto it = by_name.find(name);
        if (it != by_name.end()) {
            if (bytes != bytes_of(*it->second))
                throw std::runtime_error("the model's " + key + " is " + std::to_string(bytes) + " bytes, the pack map's " +
                                         std::to_string(bytes_of(*it->second)));
            out[name] = at;
            continue;
        }
        const PackMap::Group* g = nullptr;
        for (const PackMap::Group& c : map.groups)
            if (c.name == name) g = &c;
        if (!g) throw std::runtime_error("the model's " + wfile + " holds " + key + ", which the pack map does not pack");
        uint64_t p = at;
        for (const std::string& part : g->parts) {
            auto pi = by_name.find(part);
            if (pi == by_name.end()) throw std::runtime_error("the pack map's group " + name + " names " + part + ", which it does not pack");
            out[part] = p;
            p += bytes_of(*pi->second);
        }
        if (p != at + bytes)
            throw std::runtime_error("the model's " + key + " is " + std::to_string(bytes) + " bytes, the pack map's parts " +
                                     std::to_string(p - at));
    }
    if (out.size() != s.weights.size())
        throw std::runtime_error("the pack map packs " + std::to_string(s.weights.size()) + " weights, the model's " +
                                 wfile + " holds " + std::to_string(out.size()));
    return out;
}

float bf_round(float v) { return gguf::bf16_to_float(bf16_rne(v)); }

// x sigmoid(x) in float32 (flex_plan.silu32: exp overflows to inf for large negative x, which gives -0)
float silu32(float x) { return x / (1.f + std::exp(-x)); }

// MiniMax-H3's MOD (h3_pipeline.h3_mod_params, the bundle's "mod" layout and formulas) from the checkpoint's time
// embedder, AdaLN projections and norms at the bundle's timesteps (scheduler "timesteps"): bf16 words. The time
// embedder and the projections are read at their own input width: the pruned checkpoint's one-hot code of the grid's
// timesteps (8) or the official one's (2688).
std::vector<uint16_t> h3_mod(const View& v, const json& bundle) {
    const json& mod = bundle.at("mod");
    const size_t EL = mod.at("element").get<size_t>(), H = mod.at("hidden").get<size_t>(), L = mod.at("layers").get<size_t>();
    const size_t step_bytes = mod.at("step_bytes").get<size_t>(), block_bytes = mod.at("block_bytes").get<size_t>();
    const size_t modality_bytes = mod.at("modality_bytes").get<size_t>(), final_offset = mod.at("final_offset").get<size_t>();
    const json& ro = mod.at("run_offsets");
    const std::vector<float> ts = bundle.at("scheduler").at("timesteps").get<std::vector<float>>();
    const size_t S = ts.size(), chunks = mod.at("chunks").size();
    if (chunks != 6 || mod.at("modalities").size() != 2 || EL * 2 != H) throw std::runtime_error("the base model's mod layout is not MiniMax-H3's");
    // Timesteps(256, flip_sin_to_cos): [cos | sin] of t f_i, f_i = exp(float32(-ln 1e4) i / 128), all in float32
    const size_t half = 128;
    std::vector<float> feat(S * 2 * half);
    const float c = static_cast<float>(-std::log(10000.0));
    for (size_t i = 0; i < half; ++i) {
        const float f = std::exp((c * static_cast<float>(i)) / static_cast<float>(half));
        for (size_t s = 0; s < S; ++s) {
            const float a = ts[s] * f;
            feat[s * 2 * half + i] = std::cos(a);
            feat[s * 2 * half + half + i] = std::sin(a);
        }
    }
    // a linear layer y = x W^T + b in float32 (x [S, in], W [out, in]), the sum in order
    const auto linear = [&](const std::vector<float>& x, size_t in, const std::vector<float>& w, const std::vector<int64_t>& ws,
                            const std::vector<float>& b, const std::string& what) {
        if (ws.size() != 2 || static_cast<size_t>(ws[1]) != in || b.size() != static_cast<size_t>(ws[0]))
            throw std::runtime_error("the checkpoint's " + what + " does not take " + std::to_string(in) + " inputs");
        const size_t out = static_cast<size_t>(ws[0]);
        std::vector<float> y(S * out);
        parallel(out, [&](size_t o) {
            for (size_t s = 0; s < S; ++s) {
                float acc = 0.f;
                for (size_t k = 0; k < in; ++k) acc += x[s * in + k] * w[o * in + k];
                y[s * out + o] = acc + b[o];
            }
        });
        return y;
    };
    std::vector<int64_t> sw, sb;
    std::vector<float> w1 = v.read_free("time_embedder.linear_1.weight", &sw), b1 = v.read_free("time_embedder.linear_1.bias", &sb);
    std::vector<float> h = linear(feat, 2 * half, w1, sw, b1, "time_embedder.linear_1");
    for (float& x : h) x = silu32(x);
    const size_t hid = static_cast<size_t>(sw[0]);
    std::vector<float> w2 = v.read_free("time_embedder.linear_2.weight", &sw), b2 = v.read_free("time_embedder.linear_2.bias", &sb);
    std::vector<float> a = linear(h, hid, w2, sw, b2, "time_embedder.linear_2");
    const size_t D = static_cast<size_t>(sw[0]);
    for (float& x : a) x = bf_round(silu32(x));           // the projections' input: bf16(silu(temb))
    // a projection in bf16 as the pipeline loads it: bf16(a bf16(W)^T + bf16(b)) (one rounding)
    const auto project = [&](const std::string& name, size_t rows) {
        std::vector<int64_t> ws, bs;
        std::vector<float> w = v.read_free(name + ".weight", &ws), b = v.read_free(name + ".bias", &bs);
        if (ws.size() != 2 || static_cast<size_t>(ws[0]) != rows)
            throw std::runtime_error("the checkpoint's " + name + " has not " + std::to_string(rows) + " outputs");
        for (float& x : w) x = bf_round(x);
        for (float& x : b) x = bf_round(x);
        std::vector<float> m = linear(a, D, w, ws, b, name);
        for (float& x : m) x = bf_round(x);
        return m;
    };
    const auto norm_weight = [&](const std::string& name) {
        std::vector<float> w = v.read(name);
        if (w.size() != H) throw std::runtime_error("the checkpoint's " + name + " is not " + std::to_string(H) + " wide");
        for (float& x : w) x = bf_round(x);
        return w;
    };
    std::vector<uint16_t> out(S * step_bytes / 2, 0);
    // rms2's run: [slack | bf16(w (1 + scale)) folded in float32 | shift | slack]; gadd's: the gate
    const auto norm_run = [&](size_t word, const std::vector<float>& w, const float* scale, const float* shift) {
        for (size_t i = 0; i < H; ++i) out[word + i] = bf16_rne(w[i] * (1.f + scale[i]));
        for (size_t i = 0; i < H; ++i) out[word + H + i] = bf16_rne(shift[i]);
    };
    const size_t rows = 3 * chunks * H;                  // 3 modalities x 6 chunks
    for (size_t j = 0; j < L; ++j) {
        const std::string p = "transformer_blocks." + std::to_string(j) + ".";
        const std::vector<float> m = project(p + "adaln_proj.linear", rows);
        const std::vector<float> n1 = norm_weight(p + "norm1.weight"), n2 = norm_weight(p + "norm2.weight");
        for (size_t s = 0; s < S; ++s)
            for (size_t tag = 0; tag < 2; ++tag) {
                const float* row = m.data() + s * rows + tag * chunks * H;   // shift_msa, scale_msa, gate_msa, ..._mlp
                const size_t base = s * step_bytes + j * block_bytes + tag * modality_bytes;
                norm_run((base + ro.at("n1").get<size_t>()) / 2 + EL, n1, row + 1 * H, row + 0 * H);
                for (size_t i = 0; i < H; ++i) out[(base + ro.at("g1").get<size_t>()) / 2 + i] = bf16_rne(row[2 * H + i]);
                norm_run((base + ro.at("n2").get<size_t>()) / 2 + EL, n2, row + 4 * H, row + 3 * H);
                for (size_t i = 0; i < H; ++i) out[(base + ro.at("g2").get<size_t>()) / 2 + i] = bf16_rne(row[5 * H + i]);
            }
    }
    // the final run: norm_out.linear is [shift | scale]
    const std::vector<float> f = project("norm_out.linear", 2 * H);
    const std::vector<float> wf = norm_weight("norm_out.norm.weight");
    for (size_t s = 0; s < S; ++s) norm_run((s * step_bytes + final_offset) / 2 + EL, wf, f.data() + s * 2 * H + H, f.data() + s * 2 * H);
    return out;
}

// The files of a section for its bundle table: its weights file (each entry a weight of the section at its packed
// size), its host file (the table's host tensors, each one of the section's) and its params file.
void section_files(const Section& s, const json& table, const PackMap& map, const ModelFiles& base,
                   std::map<std::string, uint64_t>* files) {
    // an entry with no packed weights of its own (Ideogram 4.6's edit: host tensors and params only)
    if (table.contains("weights_file") || !s.weights.empty()) {
        uint64_t end = 0;
        weight_offsets(s, table, map, &end);
        (*files)[table.at("weights_file").get<std::string>()] = end;
    }
    if (table.contains("host_file")) {
        const std::string hfile = table.at("host_file").get<std::string>();
        const json& host = table.at("host");
        std::set<std::string> have;
        for (const HostTensor& h : s.host) have.insert(h.name);
        // the file ends with its last tensor (bundle_io.write_host); the base's own file is not read
        uint64_t host_end = 0;
        for (auto& [name, e] : host.items()) {
            if (!have.count(name))
                throw std::runtime_error("the model's host tensor " + name + " is not one the pack map packs");
            uint64_t count = 1;
            for (const auto& d : e.at("shape")) count *= d.get<uint64_t>();
            host_end = std::max(host_end, e.at("offset").get<uint64_t>() + count * (e.value("dtype", std::string("f32")) == "f32" ? 4 : 2));
        }
        // every one but a variant's (FLUX.3 Turbo's target embedder, which the base model has not) is in the table
        for (const HostTensor& h : s.host)
            if (!h.variant && !host.contains(h.name))
                throw std::runtime_error("the model's host tensors lack " + h.name + ", which the pack map packs");
        (*files)[hfile] = host_end;
    } else if (!s.host.empty()) {
        throw std::runtime_error("the pack map has host tensors and the model none");
    }
    if (!s.params.empty()) (*files)[s.params_file] = base.bytes(s.params_file).size();
}

// The bundle entry of a section in the base's bundle ("" when the base has none of its entries).
std::string entry_of(const Section& s, const json& bundle) {
    for (const std::string& e : s.entries)
        if (bundle.contains(e)) return e;
    return "";
}

}  // namespace

// One section's files into dir as "<name>.part" (table: its bundle entry); *done counts the weights of every section.
void pack_section(const View& view, const PackMap& map, const ModelFiles& base, const json& table, const Section& sec,
                  const std::map<std::string, uint64_t>& files, const fs::path& dir, const Progress& progress, int* done,
                  int total);

Fit fit(const View& view, const PackMap& map, const ModelFiles& base, const json& bundle) {
    const std::string family = bundle.value("family", std::string());
    if (family != map.family)
        throw std::runtime_error("the model " + path_utf8(base.dir()) + " is " + family + ", the pack map " + map.family + "'s");
    Fit f;
    // the bundle's own table; a variant host tensor is packed where the base reads it, and a file of another variant
    // (one it does not read, or lacks one it does) is refused
    const Section& root = map.root();
    for (const HostTensor& h : root.host) {
        if (!h.variant) continue;
        const bool reads = bundle.contains("host") && bundle.at("host").contains(h.name);
        const std::string st = view.status(h.tensor);
        if (reads && !st.empty())
            throw std::runtime_error(st == "missing" ? "it lacks " + h.tensor + ", which the base model " + path_utf8(base.dir()) +
                                                          " reads: the file is another variant of the family (a base, not distilled, "
                                                          "checkpoint?); take the base model folder of its variant"
                                                    : st);
        if (!reads && st.empty())
            throw std::runtime_error("it has " + h.tensor + ", which the base model " + path_utf8(base.dir()) +
                                     " does not read: the file is another variant of the family (a distilled checkpoint?); "
                                     "take the base model folder of its variant");
    }
    section_files(root, bundle, map, base, &f.files);
    f.packed.emplace_back(&root, "");
    json out = bundle;
    bool changed = false;
    for (size_t i = 1; i < map.sections.size(); ++i) {
        const Section& s = map.sections[i];
        const std::string entry = entry_of(s, bundle);
        if (entry.empty()) continue;                       // the base has not the feature
        std::string why;
        if (view.has(s, &why)) {
            section_files(s, bundle.at(entry), map, base, &f.files);
            f.packed.emplace_back(&s, entry);
            continue;
        }
        // the file has not the feature's weights: the base's are not the file's, so the feature is off
        f.off[s.feature] = why;
        for (const char* k : {"weights_file", "host_file"})
            if (bundle.at(entry).contains(k)) f.dropped.insert(bundle.at(entry).at(k).get<std::string>());
        f.dropped.insert(s.params_file);
        out.erase(entry);
        out["features_off"][s.feature] = "the transformer file has no " + s.feature + " weights: " + why;
        changed = true;
    }
    // the text path's tensors of the transformer: in the map's text file, each in the base's encoding, at offsets of
    // the base's alignment in the base's order; the bundle's text entry reads them from there ("overlay") and the
    // rest from its own file
    if (!map.text.tensors.empty()) {
        if (!bundle.contains(map.text.entry) || !bundle.at(map.text.entry).contains("tensors"))
            throw std::runtime_error("the base model has no " + map.text.entry + " entry with tensors, which the pack map's text tensors are in");
        json& text = out.at(map.text.entry);
        const json& index = bundle.at(map.text.entry).at("tensors");
        const uint64_t align = std::max<uint64_t>(1, bundle.at(map.text.entry).value("align", uint64_t(64)));
        std::vector<std::pair<uint64_t, const TextTensor*>> order;
        for (const TextTensor& t : map.text.tensors) {
            if (!index.contains(t.name))
                throw std::runtime_error("the base model's text tensors lack " + t.name + ", which the pack map packs");
            order.emplace_back(index.at(t.name).at("offset").get<uint64_t>(), &t);
        }
        std::sort(order.begin(), order.end());
        json tensors = json::object();
        uint64_t at = 0;
        for (const auto& [offset, tp] : order) {
            const json& e = index.at(tp->name);
            if (e.value("dtype", std::string("bf16")) != "bf16")
                throw std::runtime_error("the base model's text tensor " + tp->name + " is not bf16");
            uint64_t count = 1;
            for (const auto& d : e.at("shape")) count *= d.get<uint64_t>();
            if (count != product(map.tensors.at(tp->tensor)))
                throw std::runtime_error("the base model's text tensor " + tp->name + " has " + std::to_string(count) +
                                         " values, the pack map's " + tp->tensor + " " + std::to_string(product(map.tensors.at(tp->tensor))));
            at = (at + align - 1) / align * align;
            json ne = e;
            ne["offset"] = at;
            tensors[tp->name] = ne;
            f.overlay.push_back({tp->name, tp->tensor, e, ne});
            at += count * 2;
            text.at("tensors").erase(tp->name);
        }
        text["overlay"] = {{"file", map.text.file}, {"tensors", tensors}};
        f.files[map.text.file] = at;
        changed = true;
    }
    // a family's computed file (MiniMax-H3's mod_<steps>.bin), at the base's size of it
    if (!map.mod.kind.empty()) {
        const int steps = bundle.contains("steps") ? bundle.at("steps").get<int>() : bundle.at("scheduler").at("steps").get<int>();
        const std::string name = "mod_" + std::to_string(steps) + ".bin";
        const uint64_t want = static_cast<uint64_t>(steps) * bundle.at("mod").at("step_bytes").get<uint64_t>();
        if (!base.exists(name) || base.bytes(name).size() != want)
            throw std::runtime_error("the base model's " + name + " is not its " + std::to_string(steps) + " steps of modulation");
        f.files[name] = want;
        f.mod_file = name;
    }
    if (changed) {
        const std::string text = out.dump(1);
        f.bundle.assign(text.begin(), text.end());
        f.files["bundle.json"] = f.bundle.size();
    }
    return f;
}

void pack(const View& view, const PackMap& map, const ModelFiles& base, const json& bundle, const Fit& fit,
          const fs::path& dir, const Progress& progress) {
    // every section's weights, then their host tensors and params slots
    int total = 2, done = 0;
    for (const auto& [sp, entry] : fit.packed) total += static_cast<int>(sp->weights.size());
    for (const auto& [sp, entry] : fit.packed) {
        const Section& sec = *sp;
        const json& table = entry.empty() ? bundle : bundle.at(entry);
        pack_section(view, map, base, table, sec, fit.files, dir, progress, &done, total);
    }
    if (!fit.overlay.empty()) {
        // transformer_text.bin: each tensor as the base's text_encoder.bin holds it (export_*_text.py write_text): bf16
        // (rounded to nearest even), a Linear's weight [out, in] transposed to [in, out] ("transposed") or packed for
        // cpu_text's GEMM ("panel64": W[o, i] at (o / 64) 64 in + (i / 2) width 2 + (o % 64) 2 + i % 2, width the
        // group's outputs), anything else as it is ("plain", "rows")
        const std::string name = map.text.file;
        std::ofstream o(dir / (name + ".part"), std::ios::binary | std::ios::trunc);
        if (!o) throw std::runtime_error("cannot write " + path_utf8(dir / (name + ".part")));
        uint64_t at = 0;
        const std::vector<char> zeros(4096, 0);
        for (const Fit::Overlay& ov : fit.overlay) {
            const uint64_t offset = ov.entry.at("offset").get<uint64_t>();
            while (at < offset) {
                const uint64_t n = std::min<uint64_t>(zeros.size(), offset - at);
                o.write(zeros.data(), static_cast<std::streamsize>(n));
                at += n;
            }
            const std::vector<float> v = view.read(ov.tensor);
            const std::vector<int64_t>& shape = map.tensors.at(ov.tensor);
            const std::vector<uint64_t> stored = ov.base.at("shape").get<std::vector<uint64_t>>();
            const std::string layout = ov.base.value("layout", std::string("plain"));
            std::vector<uint16_t> b(v.size());
            if (ov.base.value("transposed", false)) {
                if (shape.size() != 2 || stored.size() != 2 || stored[0] != static_cast<uint64_t>(shape[1]) ||
                    stored[1] != static_cast<uint64_t>(shape[0]))
                    throw std::runtime_error("the base model's text tensor " + ov.name + " is not " + ov.tensor + " transposed");
                const size_t rows = static_cast<size_t>(shape[0]), cols = static_cast<size_t>(shape[1]);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t c = 0; c < cols; ++c) b[c * rows + r] = bf16_rne(v[r * cols + c]);
            } else if (layout == "panel64") {
                if (stored.size() != 2 || stored[0] % 16 || stored[1] % 2)
                    throw std::runtime_error("the base model's text tensor " + ov.name + " is not a packed Linear");
                const size_t out = static_cast<size_t>(stored[0]), in = static_cast<size_t>(stored[1]);
                for (size_t r = 0; r < out; ++r) {
                    const size_t g = r / 64, width = std::min<size_t>(64, out - g * 64);
                    for (size_t c = 0; c < in; ++c)
                        b[g * 64 * in + (c / 2) * width * 2 + (r % 64) * 2 + c % 2] = bf16_rne(v[r * in + c]);
                }
            } else {
                for (size_t i = 0; i < v.size(); ++i) b[i] = bf16_rne(v[i]);
            }
            o.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size() * 2));
            at += b.size() * 2;
        }
        if (at != fit.files.at(name) || !o) throw std::runtime_error("cannot write " + path_utf8(dir / (name + ".part")));
    }
    if (!fit.mod_file.empty()) {
        const std::vector<uint16_t> words = h3_mod(view, bundle);
        if (words.size() * 2 != fit.files.at(fit.mod_file)) throw std::runtime_error(fit.mod_file + " was not made to its size");
        npu_cache::write_all(dir / (fit.mod_file + ".part"), words.data(), words.size() * 2);
    }
    if (!fit.bundle.empty()) npu_cache::write_all(dir / "bundle.json.part", fit.bundle.data(), fit.bundle.size());
    if (progress && progress(total, total)) throw Cancelled();
}

void pack_section(const View& view, const PackMap& map, const ModelFiles& base, const json& bundle, const Section& sec,
                  const std::map<std::string, uint64_t>& files, const fs::path& dir, const Progress& progress, int* done_count,
                  int total) {
    // ---- transformer.bin, the weights in the order of their offsets (none for an entry without a weights file)
    if (bundle.contains("weights_file")) {
    const std::string wfile = bundle.at("weights_file").get<std::string>();
    std::vector<std::pair<uint64_t, const Weight*>> order;
    uint64_t file_end = 0;
    const std::map<std::string, uint64_t> offsets = weight_offsets(sec, bundle, map, &file_end);
    for (const Weight& w : sec.weights) order.emplace_back(offsets.at(w.name), &w);
    std::sort(order.begin(), order.end());
    {
        std::ofstream f(dir / (wfile + ".part"), std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + path_utf8(dir / (wfile + ".part")));
        uint64_t at = 0;
        std::vector<char> zeros(1 << 16, 0);
        int& done = *done_count;
        for (const auto& [offset, wp] : order) {
            const Weight& w = *wp;
            if (offset < at) throw std::runtime_error("the model's weights overlap at " + w.name);
            while (at < offset) {
                const uint64_t n = std::min<uint64_t>(zeros.size(), offset - at);
                f.write(zeros.data(), static_cast<std::streamsize>(n));
                at += n;
            }
            // the tensors it reads, once each
            std::map<std::string, std::vector<float>> values;
            for (const Place& p : w.place)
                if (!values.count(p.tensor)) values[p.tensor] = view.read(p.tensor);
            // column chunks of whole tiles, at most 64 M floats
            const int64_t K = w.K, N = w.N;
            int64_t cw = std::max<int64_t>(128, ((int64_t(64) << 20) / K) / 128 * 128);
            cw = std::min(cw, N);
            std::vector<float> chunk(static_cast<size_t>(K * cw));
            std::vector<uint8_t> packed(static_cast<size_t>(K * cw * 9 / 8));
            for (int64_t c0 = 0; c0 < N; c0 += cw) {
                const int64_t c1 = std::min(N, c0 + cw), width = c1 - c0;
                std::fill(chunk.begin(), chunk.begin() + K * width, 0.f);
                for (const Place& p : w.place) {
                    const std::vector<float>& t = values.at(p.tensor);
                    const std::vector<int64_t>& shape = map.tensors.at(p.tensor);
                    const int64_t out_n = shape.empty() ? 1 : shape[0];
                    const int64_t inner = static_cast<int64_t>(t.size()) / std::max<int64_t>(out_n, 1);
                    const float c = p.coef;
                    const auto value = [c](float v) { return c == 1.f ? v : c == -1.f ? -v : v * c; };
                    if (p.flat) {
                        for (const Run& r : p.runs)
                            for (int64_t j = 0; j < r.count; ++j) {
                                const int64_t d = r.dst + j * r.step, k = d / N, n = d % N;
                                if (n < c0 || n >= c1) continue;
                                const int64_t s = r.src + j;
                                if (s >= static_cast<int64_t>(t.size()) || k >= K)
                                    throw std::runtime_error("the pack map places " + p.tensor + " outside it or the weight");
                                chunk[static_cast<size_t>(k * width + (n - c0))] += value(t[static_cast<size_t>(s)]);
                            }
                        continue;
                    }
                    // separable: (o -> n) of the chunk's columns, (i -> k)
                    std::vector<std::pair<int64_t, int64_t>> cols, rows;
                    for (const Run& r : p.cols)
                        for (int64_t j = 0; j < r.count; ++j) {
                            const int64_t n = r.dst + j * r.step;
                            if (n >= c0 && n < c1) cols.emplace_back(r.src + j, n - c0);
                        }
                    for (const Run& r : p.rows)
                        for (int64_t j = 0; j < r.count; ++j) rows.emplace_back(r.src + j, r.dst + j * r.step);
                    for (const auto& [o, n] : cols)
                        if (o >= out_n) throw std::runtime_error("the pack map places " + p.tensor + " outside it");
                    for (const auto& [i, k] : rows)
                        if (i >= inner || k >= K) throw std::runtime_error("the pack map places " + p.tensor + " outside it or the weight");
                    const size_t parts = std::min<size_t>(cols.size(), 64);
                    parallel(parts, [&](size_t part) {
                        for (size_t q = part; q < cols.size(); q += parts) {
                            const int64_t o = cols[q].first, n = cols[q].second;
                            const float* src = t.data() + o * inner;
                            for (const auto& [i, k] : rows) chunk[static_cast<size_t>(k * width + n)] += value(src[i]);
                        }
                    });
                }
                // packed, by N tiles across the threads
                const size_t tiles = static_cast<size_t>(width / 128);
                const size_t tile_bytes = static_cast<size_t>(K) * 128 * 9 / 8;
                parallel(tiles, [&](size_t tile) {
                    npu_cache::pack_b_tiles(chunk.data(), static_cast<size_t>(K), static_cast<size_t>(width), tile, 1,
                                            packed.data() + tile * tile_bytes);
                });
                f.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(tiles * tile_bytes));
                at += tiles * tile_bytes;
            }
            if (!f) throw std::runtime_error("cannot write " + path_utf8(dir / (wfile + ".part")));
            if (progress && progress(++done, total)) throw Cancelled();
        }
        if (at != files.at(wfile)) throw std::runtime_error(wfile + " was not packed to its size");
    }
    }
    // ---- transformer_host.bin, at the base's offsets in the base's dtype (the tensors its table has)
    if (bundle.contains("host_file")) {
        const std::string hfile = bundle.at("host_file").get<std::string>();
        const uint64_t size = files.at(hfile);
        const json& table = bundle.at("host");
        std::vector<std::pair<uint64_t, const HostTensor*>> hosts;
        for (const HostTensor& h : sec.host)
            if (table.contains(h.name)) hosts.emplace_back(table.at(h.name).at("offset").get<uint64_t>(), &h);
        std::sort(hosts.begin(), hosts.end());
        std::ofstream f(dir / (hfile + ".part"), std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + path_utf8(dir / (hfile + ".part")));
        uint64_t at = 0;
        const std::vector<char> zeros(1 << 16, 0);
        for (const auto& [offset, hp] : hosts) {
            const HostTensor& h = *hp;
            const json& e = table.at(h.name);
            const std::string dtype = e.value("dtype", std::string("f32"));
            if (dtype != h.dtype)
                throw std::runtime_error("the model's host tensor " + h.name + " is " + dtype + ", the pack map's " + h.dtype);
            uint64_t count = 1;
            for (const auto& d : e.at("shape")) count *= d.get<uint64_t>();
            const std::vector<float> v = view.read(h.tensor);
            if (v.size() != count) throw std::runtime_error("the host tensor " + h.name + " has " + std::to_string(v.size()) +
                                                            " values, the model's " + std::to_string(count));
            if (offset < at) throw std::runtime_error("the model's host tensors overlap at " + h.name);
            while (at < offset) {
                const uint64_t n = std::min<uint64_t>(zeros.size(), offset - at);
                f.write(zeros.data(), static_cast<std::streamsize>(n));
                at += n;
            }
            if (dtype == "f32") {
                f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
                at += v.size() * 4;
            } else {
                std::vector<uint16_t> b(v.size());
                for (size_t i = 0; i < v.size(); ++i) b[i] = bf16_rne(v[i]);
                f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size() * 2));
                at += b.size() * 2;
            }
        }
        if (at > size) throw std::runtime_error("the host tensors run past the model's " + hfile);
        while (at < size) {
            const uint64_t n = std::min<uint64_t>(zeros.size(), size - at);
            f.write(zeros.data(), static_cast<std::streamsize>(n));
            at += n;
        }
        if (!f) throw std::runtime_error("cannot write " + path_utf8(dir / (hfile + ".part")));
    }
    // ---- params.bin: the base's, the transformer's slots written
    if (!sec.params.empty()) {
        const std::vector<char> raw = base.bytes(sec.params_file);
        std::vector<uint16_t> words(raw.size() / 2);
        std::memcpy(words.data(), raw.data(), words.size() * 2);
        for (const ParamTensor& p : sec.params) {
            const std::vector<float> v = view.read(p.tensor);
            for (const Run& r : p.runs)
                for (int64_t j = 0; j < r.count; ++j) {
                    const int64_t s = r.src + j, d = r.dst + j * r.step;
                    if (s >= static_cast<int64_t>(v.size()) || d >= static_cast<int64_t>(words.size()))
                        throw std::runtime_error("the pack map places " + p.tensor + " outside it or params.bin");
                    const float x = v[static_cast<size_t>(s)];
                    words[static_cast<size_t>(d)] = bf16_rne(p.add == 0.f ? x : p.add + x);
                }
            for (const ParamTensor::F32& f : p.f32) {
                if (f.src < 0 || f.dst < 0 || f.src >= static_cast<int64_t>(v.size()) || f.dst + 2 > static_cast<int64_t>(words.size()))
                    throw std::runtime_error("the pack map places " + p.tensor + " outside it or params.bin");
                float x = gguf::bf16_to_float(bf16_rne(v[static_cast<size_t>(f.src)]));
                if (f.add != 0.f) x = x + f.add;
                uint32_t bits;
                std::memcpy(&bits, &x, 4);
                words[static_cast<size_t>(f.dst)] = static_cast<uint16_t>(bits & 0xFFFF);
                words[static_cast<size_t>(f.dst) + 1] = static_cast<uint16_t>(bits >> 16);
            }
        }
        npu_cache::write_all(dir / (sec.params_file + ".part"), words.data(), words.size() * 2);
    }
    if (progress && progress(*done_count, total)) throw Cancelled();
}

// ---- the cache

namespace {

json base_key(const ModelFiles& base, const json& bundle, const PackMap& map) {
    const std::string b = bundle.dump();
    json k = {{"bundle", npu_cache::hex_sha256(reinterpret_cast<const uint8_t*>(b.data()), b.size())}};
    if (base.exists(kParams)) k["params"] = sha256_of(base.bytes(kParams));
    // a section's params file (params_edit.bin), where the base has it
    for (size_t i = 1; i < map.sections.size(); ++i) {
        const std::string& p = map.sections[i].params_file;
        if (p != kParams && base.exists(p)) k[p] = sha256_of(base.bytes(p));
    }
    return k;
}

}  // namespace

json cache_key(const tensors::Source& source, const PackMap& map, const ModelFiles& base, const json& bundle,
               const Fit& fit) {
    const std::map<std::string, uint64_t>& files = fit.files;
    json src = json::array();
    for (const fs::path& f : source.files()) {
        std::error_code ec;
        const auto time = fs::last_write_time(f, ec);
        const uint64_t size = fs::file_size(f);
        src.push_back({{"name", path_utf8(f.filename())}, {"bytes", size},
                       {"time", ec ? 0 : static_cast<long long>(time.time_since_epoch().count())},
                       {"head_sha256", sha256_file_range(f, 0, std::min<uint64_t>(size, 1u << 20))}});
    }
    json fj = json::object();
    for (const auto& [n, b] : files) fj[n] = b;
    return {{"format", kFormat}, {"family", map.family}, {"layout", bundle.value("layout", std::string())},
            {"map", map.hash}, {"base", base_key(base, bundle, map)}, {"source", src}, {"files", fj}};
}

fs::path cache_folder(const tensors::Source& source, const PackMap& map, const json& key, const std::string& root,
                      bool* beside) {
    const std::string b = key.at("base").dump();
    const std::string sub = map.family + "-" + npu_cache::hex_sha256(reinterpret_cast<const uint8_t*>(b.data()), b.size()).substr(0, 12);
    std::wstring p = fs::absolute(source.path()).wstring();
    CharLowerBuffW(p.data(), static_cast<DWORD>(p.size()));
    const std::string u = path_utf8(fs::path(p));
    const std::string id = npu_cache::hex_sha256(reinterpret_cast<const uint8_t*>(u.data()), u.size()).substr(0, 16);
    const std::string stem = path_utf8(source.path().stem());
    if (!root.empty()) {
        *beside = false;
        return fs::u8path(root) / (stem + "-" + id) / sub;
    }
    *beside = true;
    fs::path dir = fs::absolute(source.path());
    dir += ".npu-cache";
    return dir / sub;
}

std::map<std::string, fs::path> ensure(const View& view, const PackMap& map, const ModelFiles& base, const json& bundle,
                                       const std::string& root_given, const Progress& progress, fs::path* folder) {
    const Fit f = fit(view, map, base, bundle);
    const std::map<std::string, uint64_t>& files = f.files;
    const json key = cache_key(view.source(), map, base, bundle, f);
    const std::string root = !root_given.empty() ? root_given : cache_root();
    bool beside = false;
    const fs::path first = cache_folder(view.source(), map, key, root, &beside);
    std::vector<fs::path> dirs = {first};
    if (beside) {
        // beside the checkpoint, else the user's local application data
        const char* local = std::getenv("LOCALAPPDATA");
        if (local) {
            bool b2 = false;
            dirs.push_back(cache_folder(view.source(), map, key, path_utf8(fs::u8path(local) / "StrixFlow" / "npu-cache"), &b2));
        }
    }
    const fs::path dir = npu_cache::ensure_in(dirs, key, [&](const fs::path& d) { pack(view, map, base, bundle, f, d, progress); });
    if (folder) *folder = dir;
    std::map<std::string, fs::path> out;
    for (const auto& [name, bytes] : files) out[name] = dir / name;
    return out;
}

// ---- the check

json Report::to_json() const {
    json j = {{"ok", ok}, {"family", family}, {"base_family", base_family}, {"format", format}, {"layout", layout},
              {"prefix", prefix}, {"types", types}, {"notes", notes}, {"cache", cache}, {"cache_ready", cache_ready}};
    if (!ok) j["problem"] = problem;
    if (!features.empty()) j["features"] = features;
    if (!features_off.empty()) j["features_off"] = features_off;
    return j;
}

namespace {

// What family a source is, by the library's pack maps, then by the signatures of the others: its name, or "".
std::string what_family(const std::shared_ptr<const tensors::Source>& src, std::string* fam_id, bool* has_map) {
    for (const char* family : kImageFamilies) {
        std::string why;
        std::shared_ptr<const PackMap> map;
        try {
            map = find_map(family, nullptr, &why);
        } catch (const std::exception&) {
            map = nullptr;
        }
        if (!map || map->detect.empty()) continue;
        const View v(src, *map);
        if (v.detected() * 2 > static_cast<int>(map->detect.size())) {
            *fam_id = family;
            *has_map = true;
            for (const Signature& s : signatures())
                if (family == std::string(s.family)) return s.name;
            return family;
        }
    }
    static const char* const prefixes[] = {"", "model.diffusion_model.", "diffusion_model.", "transformer.", "net."};
    for (const Signature& s : signatures())
        for (const char* t : s.tensors)
            for (const char* p : prefixes)
                if (src->has(std::string(p) + t)) {
                    *fam_id = s.family;
                    *has_map = false;
                    return s.name;
                }
    return "";
}

std::string schedule_note(const json& bundle) {
    if (!bundle.contains("scheduler")) return "";
    const json& s = bundle.at("scheduler");
    std::string t = "the base model's sampling applies: ";
    if (s.contains("steps") && s.at("steps").is_number()) t += std::to_string(s.at("steps").get<int>()) + " steps";
    if (s.contains("guidance") && s.at("guidance").is_number())
        t += ", guidance " + std::to_string(s.at("guidance").get<double>()).substr(0, 4);
    else
        t += ", no guidance (a distilled model's); a base (not distilled) checkpoint wants the family's base model "
             "folder as its base, or steps and guidance set per request";
    return t;
}

}  // namespace

Report check(const fs::path& file, const fs::path& base_dir, const std::vector<fs::path>& components,
             const std::string& kernels_dir, const std::string& root) {
    Report r;
    std::shared_ptr<const tensors::Source> src;
    try {
        src = std::make_shared<const tensors::Source>(file);
    } catch (const std::exception& e) {
        r.problem = e.what();
        return r;
    }
    r.format = src->format();
    if (base_dir.empty()) {
        std::string fam_id;
        bool has_map = false;
        const std::string name = what_family(src, &fam_id, &has_map);
        r.family = fam_id;
        if (name.empty()) {
            r.problem = "the file is not an image model of a family that runs on the NPU";
            return r;
        }
        if (!has_map) {
            r.problem = name + " (" + fam_id + "): family not supported yet";
            return r;
        }
        std::string why;
        const auto map = find_map(fam_id, nullptr, &why);
        const View v(src, *map);
        r.layout = v.layout();
        r.prefix = v.prefix();
        r.types = v.types();
        r.ok = v.problem().empty();
        if (!r.ok) r.problem = v.problem();
        return r;
    }
    const ModelFiles base(base_dir, components);
    if (!base.exists("bundle.json")) {
        r.problem = "the base " + path_utf8(base_dir) + " is not a model folder (no model.config or bundle.json)";
        return r;
    }
    const json bundle = base.json("bundle.json");
    r.base_family = bundle.value("family", std::string());
    std::string report;
    const auto kernels = find_kernels(base, kernels_dir, &report);
    std::string why;
    const auto map = find_map(r.base_family, kernels.get(), &why);
    if (!map) {
        std::string fam_id;
        bool has_map = false;
        const std::string name = what_family(src, &fam_id, &has_map);
        r.family = fam_id;
        r.problem = r.base_family + ": family not supported yet (" + why + ")";
        if (!name.empty() && fam_id != r.base_family) r.problem += "; the file is " + name + " (" + fam_id + ")";
        return r;
    }
    const View v(src, *map);
    r.layout = v.layout();
    r.prefix = v.prefix();
    r.types = v.types();
    if (v.detected() == 0) {
        std::string fam_id;
        bool has_map = false;
        const std::string name = what_family(src, &fam_id, &has_map);
        r.family = fam_id;
        r.problem = name.empty() ? "the file is not a " + r.base_family + " model (none of its weights is there)"
                                 : "the file is " + name + " (" + fam_id + "), the base model is " + r.base_family;
        return r;
    }
    r.family = map->family;
    if (!v.problem().empty()) {
        r.problem = v.problem();
        return r;
    }
    try {
        const Fit f = fit(v, *map, base, bundle);
        for (const auto& [sp, entry] : f.packed)
            if (!entry.empty()) r.features[sp->feature] = true;
        for (const auto& [feature, why] : f.off) {
            r.features[feature] = false;
            r.features_off[feature] = why;
            r.notes.push_back("the base model's " + feature + " is off with this file: it has no " + feature + " weights (" +
                              why + ")");
        }
        const json key = cache_key(*src, *map, base, bundle, f);
        bool beside = false;
        fs::path dir = cache_folder(*src, *map, key, !root.empty() ? root : cache_root(), &beside);
        r.cache_ready = npu_cache::ready(dir, key);
        if (!r.cache_ready && beside) {
            const char* local = std::getenv("LOCALAPPDATA");
            if (local) {
                bool b2 = false;
                const fs::path alt = cache_folder(*src, *map, key, path_utf8(fs::u8path(local) / "StrixFlow" / "npu-cache"), &b2);
                if (npu_cache::ready(alt, key)) {
                    dir = alt;
                    r.cache_ready = true;
                }
            }
        }
        r.cache = path_utf8(dir);
    } catch (const std::exception& e) {
        r.problem = e.what();
        return r;
    }
    const std::string note = schedule_note(bundle);
    if (!note.empty()) r.notes.push_back(note);
    r.ok = true;
    return r;
}

// ---- a standalone folder

namespace {

// A zip of stored entries (no compression), which ZipArchive (miniz) and Python's zipfile read.
void write_zip(const fs::path& path, const std::vector<std::pair<std::string, std::vector<char>>>& entries) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path_utf8(path));
    auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    struct Central {
        std::string name;
        uint32_t crc, size, offset;
    };
    std::vector<Central> central;
    uint64_t at = 0;
    for (const auto& [name, data] : entries) {
        if (data.size() >= 0xFFFFFFFFu || at >= 0xFFFFFFFFu) throw std::runtime_error("model.config would need zip64");
        const uint32_t crc = static_cast<uint32_t>(mz_crc32(MZ_CRC32_INIT, reinterpret_cast<const unsigned char*>(data.data()), data.size()));
        central.push_back({name, crc, static_cast<uint32_t>(data.size()), static_cast<uint32_t>(at)});
        u32(0x04034b50); u16(20); u16(0); u16(0); u16(0); u16(0x21);   // stored, 1980-01-01
        u32(crc); u32(static_cast<uint32_t>(data.size())); u32(static_cast<uint32_t>(data.size()));
        u16(static_cast<uint16_t>(name.size())); u16(0);
        f.write(name.data(), static_cast<std::streamsize>(name.size()));
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
        at += 30 + name.size() + data.size();
    }
    const uint64_t dir_at = at;
    for (const Central& c : central) {
        u32(0x02014b50); u16(20); u16(20); u16(0); u16(0); u16(0); u16(0x21);
        u32(c.crc); u32(c.size); u32(c.size);
        u16(static_cast<uint16_t>(c.name.size())); u16(0); u16(0); u16(0); u16(0); u32(0); u32(c.offset);
        f.write(c.name.data(), static_cast<std::streamsize>(c.name.size()));
        at += 46 + c.name.size();
    }
    u32(0x06054b50); u16(0); u16(0); u16(static_cast<uint16_t>(central.size())); u16(static_cast<uint16_t>(central.size()));
    u32(static_cast<uint32_t>(at - dir_at)); u32(static_cast<uint32_t>(dir_at)); u16(0);
    if (!f) throw std::runtime_error("cannot write " + path_utf8(path));
}

json file_record(const fs::path& file) {
    const uint64_t size = fs::file_size(file);
    const uint64_t n = std::min<uint64_t>(ModelFiles::kFingerprintBytes, size);
    return {{"bytes", size}, {"head", sha256_file_range(file, 0, n)}, {"tail", sha256_file_range(file, size - n, n)}};
}

void link_or_copy(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    fs::remove(to, ec);
    if (CreateHardLinkW(to.c_str(), from.c_str(), nullptr)) return;
    fs::copy_file(from, to, fs::copy_options::overwrite_existing);
}

}  // namespace

void pack_folder(const fs::path& file, const fs::path& base_dir, const std::vector<fs::path>& components,
                 const std::string& kernels_dir, const fs::path& out_dir, bool copy_shared, const Progress& progress) {
    auto src = std::make_shared<const tensors::Source>(file);
    const ModelFiles base(base_dir, components);
    if (!base.exists("bundle.json")) throw std::runtime_error("the base " + path_utf8(base_dir) + " is not a model folder");
    const json bundle = base.json("bundle.json");
    const std::string family = bundle.value("family", std::string());
    std::string report, why;
    const auto kernels = find_kernels(base, kernels_dir, &report);
    const auto map = find_map(family, kernels.get(), &why);
    if (!map) throw std::runtime_error(family + ": family not supported yet (" + why + ")");
    const View view(src, *map);
    if (view.detected() == 0) throw std::runtime_error("the file is not a " + family + " model");
    if (!view.problem().empty()) throw std::runtime_error(view.problem());
    std::error_code ec;
    if (fs::equivalent(out_dir, base_dir, ec)) throw std::runtime_error("the folder to write is the base model's");
    fs::create_directories(out_dir);
    const Fit f = fit(view, *map, base, bundle);
    const std::map<std::string, uint64_t>& files = f.files;
    pack(view, *map, base, bundle, f, out_dir, progress);
    // the packed weight files are files of the folder; its small ones (params.bin, a section's params, bundle.json)
    // entries of its model.config when the base has one
    const auto small = [&](const std::string& name) { return !ModelFiles::is_weight_name(name); };
    for (const auto& [name, bytes] : files) {
        if (small(name) && base.packed()) continue;
        fs::rename(out_dir / (name + ".part"), out_dir / name);
    }
    if (base.packed()) {
        // model.config: the base's entries (but a feature's that is off), the packed small files, files.json with the
        // packed files' records and without the files of a feature that is off
        ZipArchive zip;
        const fs::path config = base_dir / ModelFiles::kConfigFile;
        const std::string zwhy = zip.open_file(config);
        if (!zwhy.empty()) throw std::runtime_error(path_utf8(config) + ": " + zwhy);
        std::vector<std::pair<std::string, std::vector<char>>> entries;
        json record = {{"format", ModelFiles::kRecordFormat}, {"files", json::object()}};
        const auto read_part = [&](const std::string& name) {
            std::ifstream in(out_dir / (name + ".part"), std::ios::binary);
            return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        };
        std::set<std::string> written;
        for (const std::string& name : zip.names()) {
            if (name == ModelFiles::kRecordEntry) {
                const std::vector<char> t = zip.bytes(name, path_utf8(config), ModelFiles::kMaxEntryBytes);
                record = json::parse(t.begin(), t.end());
                continue;
            }
            if (f.dropped.count(name)) continue;
            if (files.count(name) && small(name)) {
                entries.emplace_back(name, read_part(name));
                written.insert(name);
                continue;
            }
            entries.emplace_back(name, zip.bytes(name, path_utf8(config), ModelFiles::kMaxEntryBytes));
        }
        for (const auto& [name, bytes] : files)
            if (small(name) && !written.count(name)) entries.emplace_back(name, read_part(name));
        for (const std::string& name : f.dropped)
            for (const char* key : {ModelFiles::kRecordFiles, ModelFiles::kRecordOptional})
                if (record.contains(key)) record[key].erase(name);
        for (const auto& [name, bytes] : files) {
            if (small(name)) continue;
            for (const char* key : {ModelFiles::kRecordFiles, ModelFiles::kRecordOptional})
                if (record.contains(key)) record[key].erase(name);
            record[ModelFiles::kRecordFiles][name] = file_record(out_dir / name);
        }
        const std::string rt = record.dump(1);
        entries.emplace_back(ModelFiles::kRecordEntry, std::vector<char>(rt.begin(), rt.end()));
        write_zip(out_dir / ModelFiles::kConfigFile, entries);
        for (const auto& [name, bytes] : files)
            if (small(name)) fs::remove(out_dir / (name + ".part"), ec);
    } else {
        // a loose base: its small files beside the packed ones
        for (const auto& e : fs::directory_iterator(base_dir)) {
            const std::string name = path_utf8(e.path().filename());
            if (!e.is_regular_file() || ModelFiles::is_weight_name(name) || files.count(name) || f.dropped.count(name)) continue;
            if (e.path().extension() == ".md" || e.path().extension() == ".json" || e.path().extension() == ".bin")
                fs::copy_file(e.path(), out_dir / e.path().filename(), fs::copy_options::overwrite_existing);
        }
    }
    if (copy_shared) {
        std::vector<std::string> names = base.recorded();
        for (const std::string& n : base.recorded_optional())
            if (base.exists(n)) names.push_back(n);
        if (names.empty())
            for (const auto& e : fs::directory_iterator(base_dir)) {
                const std::string name = path_utf8(e.path().filename());
                if (e.is_regular_file() && ModelFiles::is_weight_name(name)) names.push_back(name);
            }
        for (const std::string& n : names)
            if (!files.count(n) && !f.dropped.count(n)) link_or_copy(base.path(n), out_dir / n);
    }
    for (const char* legal : {"LICENSE.md", "LICENSE", "LICENSE.txt"})
        if (fs::is_regular_file(base_dir / legal, ec)) fs::copy_file(base_dir / legal, out_dir / legal, fs::copy_options::overwrite_existing);
}

}  // namespace transformer_pack
}  // namespace open_diffusion

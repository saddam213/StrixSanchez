// A model's transformer from a user's checkpoint (a safetensors or GGUF file of the transformer alone: a fine-tune, a
// quantization, another layout of the same weights), packed here into the files a bundle has for it, so a model folder
// (the "base": its text encoder, VAE, tokenizer, schedules) runs it in place of its own.
//
// What is packed and how is the family's pack map (pack_map.json in its kernel set, written by
// kernels/utilities/dit-chain/pack_map.py from the planner): every packed GEMM weight of transformer.bin as placements
// of the checkpoint's tensors (runs of rows and columns, a coefficient, added in order), the host tensors of
// transformer_host.bin, and the transformer's slots of params.bin (the base's params.bin with those slots written).
// Nothing here knows a model; a family is added by writing its map. The checkpoint's names may be the planner's
// (diffusers') or another layout's the map names (its "aliases": ComfyUI's, BFL's, the GGUF converters'), under any of
// the usual prefixes (model.diffusion_model. ...).
//
// The packed files are kept in a cache folder (npu_cache): beside the checkpoint as "<file>.npu-cache\<family>-<base>",
// else (or under a cache root the caller sets) "<root>\<name>-<hash of the path>\<family>-<base>", keyed on the
// checkpoint's files (name, size, write time, the SHA-256 of their first MiB), the family, the kernel layout, the pack
// map's and the base's description (bundle.json, params.bin) and the packing's format: any change packs again.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace open_diffusion {

class KernelStore;
class ModelFiles;
namespace tensors { class Source; }

namespace transformer_pack {

constexpr const char* kFormat = "transformer-pack-1";
constexpr const char* kMapFile = "pack_map.json";
constexpr const char* kMapFormat = "pack-map-1";

// [src, dst, count, step]: element src + j is at dst + j * step
struct Run {
    int64_t src = 0, dst = 0, count = 0, step = 1;
};

struct Place {
    std::string tensor;
    float coef = 1.f;
    bool flat = false;
    std::vector<Run> rows, cols;   // separable: inputs -> packed rows, outputs -> packed columns
    std::vector<Run> runs;         // flat: the tensor's flat index -> the packed flat index
};

struct Weight {
    std::string name;
    int64_t K = 0, N = 0;
    std::vector<Place> place;
};

struct HostTensor {
    std::string name, tensor, dtype;
    // a tensor only some of the family's bases read (FLUX.3 Turbo's target timestep embedder): packed where the base's
    // table has it; a file that has one its base does not read is refused (another variant of the family)
    bool variant = false;
};

struct ParamTensor {
    std::string tensor;
    std::vector<Run> runs;
    float add = 0.f;               // a slot is bf16(add + the value) (Qwen Image 2.1's txt_in norm: 1 + w)
    // float32 slots: the value at src as bf16, plus add, as a float32 in the two words at dst (Krea 2's projector)
    struct F32 {
        int64_t src = 0, dst = 0;
        float add = 0.f;
    };
    std::vector<F32> f32;
};

// One fused tensor of a layout: rows of `into` are the canonical `parts` (in order, each its own rows; or "rows":
// [[src row, dst row, rows], ...] for a single part).
struct Fused {
    std::string into;
    std::vector<std::string> parts;
    std::vector<std::vector<int64_t>> rows;
};

struct Layout {
    std::string name;
    std::vector<std::pair<std::string, std::string>> renames;
    std::vector<Fused> fused;
};

// The packed files of one table of bundle.json: the bundle's own (transformer.bin, transformer_host.bin, params.bin) or
// an entry's (FLUX.3's edit: transformer_edit.bin, transformer_edit_host.bin, params_edit.bin), from the same
// checkpoint. An entry's section is a feature: a file without its tensors runs with the feature off.
struct Section {
    std::string entry;                  // "" for bundle.json's own table
    std::vector<std::string> entries;   // the bundle entries it may be ("edit", and FLUX.3 klein base's "edit_refs")
    std::string feature;                // the feature it is ("edit")
    std::vector<Weight> weights;        // every packed weight ("{n}" expanded)
    std::vector<HostTensor> host;
    std::vector<ParamTensor> params;
    std::string params_file = "params.bin";
    std::vector<std::string> tensors;   // the canonical tensors it reads (a section's: those the bundle's own does not)
};

// Tensors of the transformer's checkpoint that the model's CPU text path reads from its text_encoder.bin (bundle.json
// "text": Anima's LLM adapter, MOSS-Image's text embedder ...): packed into a file of their own, transformer_text.bin,
// each in the base's encoding of it (its index entry: "transposed", "layout" "plain" / "panel64" / "rows"), which the
// text path reads in place of the base's (the bundle's "text" "overlay"). name: the text index's, tensor: canonical.
struct TextTensor {
    std::string name, tensor;
};

struct TextSection {
    std::string entry = "text", file = "transformer_text.bin";
    std::vector<TextTensor> tensors;
};

class PackMap {
public:
    // The map in text (its sha256 is part of the cache key); what names where it is from.
    static PackMap parse(const std::vector<char>& text, const std::string& what);

    std::string family, hash;
    std::map<std::string, std::vector<int64_t>> tensors;   // the canonical (planner's) tensors and their shapes
    std::vector<Section> sections;                         // [0] the bundle's own table, then its entries' ("sections")
    TextSection text;                                      // none: no tensors
    // A bundle weight that is several packed weights back to back (MiniMax-H3's w:pdd: its six heads).
    struct Group {
        std::string name;
        std::vector<std::string> parts;
    };
    std::vector<Group> groups;
    // A family's own computed file ("kind" "h3": MiniMax-H3's mod_<steps>.bin, from its time embedder, AdaLN projections
    // and norms at the bundle's timesteps), its tensors (needed), and those of any shape ("free": the AdaLN input width
    // differs between the pruned checkpoint and the official one).
    struct Mod {
        std::string kind;
        std::vector<std::string> tensors;
        std::set<std::string> free;
    } mod;
    std::vector<Layout> layouts;
    std::vector<std::string> detect;

    const Section& root() const { return sections.at(0); }
};

// A canonical tensor in a source: rows of source tensors.
struct Segment {
    std::string source;
    int64_t src_row = 0, dst_row = 0, rows = 0;
};

// A source seen under a map's canonical names.
class View {
public:
    View(std::shared_ptr<const tensors::Source> source, const PackMap& map);

    const tensors::Source& source() const { return *source_; }
    // "" when every tensor of the bundle's own table is found (but the variant host tensors), has its shape and a type
    // that is read; else what is not.
    const std::string& problem() const { return problem_; }
    // A canonical tensor's state: "" found and read, "missing", or what is wrong with it.
    std::string status(const std::string& canonical) const;
    // Whether every tensor of the section is there and read; else *why (the first problem, or how many are missing).
    bool has(const Section& section, std::string* why) const;
    // The layout the names are in ("diffusers", or the map's layout name), and the prefix taken off them.
    const std::string& layout() const { return layout_; }
    const std::string& prefix() const { return prefix_; }
    // How many of the map's detect tensors were found (the family test).
    int detected() const { return detected_; }
    // The source tensors' types, counted over the tensors the map reads.
    const std::map<std::string, int>& types() const { return types_; }
    // A canonical tensor's values as float32 (its shape's element count).
    std::vector<float> read(const std::string& canonical) const;
    // A tensor of any shape (the map's "mod" "free" ones): its values and the source's shape.
    std::vector<float> read_free(const std::string& canonical, std::vector<int64_t>* shape) const;

private:
    bool resolve(const std::string& canonical, std::vector<Segment>* out, std::string* why, std::string* layout) const;
    std::shared_ptr<const tensors::Source> source_;
    const PackMap& map_;
    std::map<std::string, std::vector<Segment>> where_;
    std::map<std::string, std::string> status_;
    std::string problem_, layout_, prefix_;
    int detected_ = 0;
    std::map<std::string, int> types_;
};

// Progress: done of total weights packed; return true to stop (the pack throws Cancelled).
using Progress = std::function<bool(int done, int total)>;
struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("the packing was cancelled") {}
};

// How a checkpoint fits a base: the files the pack writes (transformer.bin, transformer_host.bin when the base has host
// tensors, params.bin, and those of each entry's section the file has: transformer_edit.bin ...) and their sizes from
// the base's bundle, the sections packed, the features off (a section whose tensors the file lacks) and then the
// bundle.json written with the packed files (the base's without those entries, "features_off" saying why).
struct Fit {
    std::map<std::string, uint64_t> files;
    std::vector<std::pair<const Section*, std::string>> packed;   // a section and its bundle entry ("" the bundle's own)
    std::map<std::string, std::string> off;                       // feature -> why it is off
    std::set<std::string> dropped;                                // the base's files only a feature off reads
    std::vector<char> bundle;                                     // the bundle.json written, else empty
    // the text tensors packed into the map's text file: name, canonical tensor, the base's index entry, the overlay's
    struct Overlay {
        std::string name, tensor;
        nlohmann::json base, entry;
    };
    std::vector<Overlay> overlay;
    std::string mod_file;                                         // the map's computed file (mod_6.bin), else ""
};

// Throws when the base is not of the map's family, its tables do not match the map, or the file is of another
// variant of the family (it has a variant host tensor the base does not read, or lacks one it does).
Fit fit(const View& view, const PackMap& map, const ModelFiles& base, const nlohmann::json& bundle);

// Writes the files of the fit into dir as "<name>.part". Peak memory is one packed weight in float32 (a column chunk
// of it), the tensors it reads and its packed bytes; the source stays mapped.
void pack(const View& view, const PackMap& map, const ModelFiles& base, const nlohmann::json& bundle, const Fit& fit,
          const std::filesystem::path& dir, const Progress& progress);

// The pack map of a family: its kernel set's (kernels, else the library's), or null with *why.
std::shared_ptr<const PackMap> find_map(const std::string& family, const KernelStore* kernels, std::string* why);

// The cache key of a source for a base, and the folder of its cache (cache_root "" for the default places).
nlohmann::json cache_key(const tensors::Source& source, const PackMap& map, const ModelFiles& base,
                         const nlohmann::json& bundle, const Fit& fit);
std::filesystem::path cache_folder(const tensors::Source& source, const PackMap& map, const nlohmann::json& key,
                                   const std::string& cache_root, bool* beside);

// The packed files of the source for the base, from the cache or packed into it now: name -> file.
std::map<std::string, std::filesystem::path> ensure(const View& view, const PackMap& map, const ModelFiles& base,
                                                    const nlohmann::json& bundle, const std::string& cache_root,
                                                    const Progress& progress, std::filesystem::path* folder);

// What a check of a checkpoint says (sf_transformer_check's report).
struct Report {
    bool ok = false;
    std::string problem;            // why not, when not ok
    std::string family;            // the family the file is (the base's when it matches it)
    std::string base_family;       // the base model's ("" without a base)
    std::string format, layout, prefix;
    std::map<std::string, int> types;
    std::vector<std::string> notes;
    std::string cache;             // the cache folder of this file and base, and whether it is ready
    bool cache_ready = false;
    // the base's features a section of the map packs ("edit"): on (the file has its weights) or off, and why
    std::map<std::string, bool> features;
    std::map<std::string, std::string> features_off;
    nlohmann::json to_json() const;
};

// Checks a checkpoint against a base model folder (or, with no base, finds its family among the library's maps), and
// reads nothing but its header and the base's small files.
Report check(const std::filesystem::path& file, const std::filesystem::path& base_dir,
             const std::vector<std::filesystem::path>& components, const std::string& kernels_dir,
             const std::string& cache_root);

// sf_transformer_pack: a standalone model folder in out_dir from the checkpoint and the base: the packed transformer
// files, its own model.config (the base's entries, its params.bin, files.json recording its files and the base's
// shared ones) and, with copy_shared, the base's other weight files (hard links where the volume allows, else
// copies); without, the folder loads with the base's folder (and its component folders) as component folders.
void pack_folder(const std::filesystem::path& file, const std::filesystem::path& base_dir,
                 const std::vector<std::filesystem::path>& components, const std::string& kernels_dir,
                 const std::filesystem::path& out_dir, bool copy_shared, const Progress& progress);

// The cache root of the process (sf_set_cache_dir; "" for the default places).
void set_cache_root(const std::string& root);
std::string cache_root();

}  // namespace transformer_pack
}  // namespace open_diffusion

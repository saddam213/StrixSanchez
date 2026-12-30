// Diffusion engine: Engine::Impl, the engine's state, and what its files share. Internal: only the engine's files
// include it. See engine.hpp, also for where this code comes from (OpenFlowLM-Next's src/open_diffusion/engine.cpp,
// MIT).
//
//   engine.cpp             the public API: the select* methods, what they check and the configuration they pick, run()
//   engine_bundle.cpp      find_kernels and the manifests, init, the weights, an edit's and the host's tensors, release
//   engine_replay.cpp      configurations (open_res / load_res), kernels, views, binding, heads, execute, host ops
//   engine_conditions.cpp  the prompt: token ids, the CPU text encoders, the condition swap, the head cache
//   engine_steps.cpp       steps and sigmas, the starting latents, sampling on the host, capture and preview
//   engine_images.cpp      the VAE encoder and its cache, masks, references, the VAE's tiles
//   engine_media.cpp       songs and videos: the audio context and padding, RoPE requests, the CPU decoders;
//                          decode_result
//   engine_lora.cpp        set_loras
#pragma once

#include "engine.hpp"
#include "bounds.hpp"
#include "cpu_text.hpp"
#include "families.hpp"
#include "zimage.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <future>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>

#include "nlohmann/json.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_elf.h"
#include "xrt/experimental/xrt_ext.h"
#include "xrt/experimental/xrt_kernel.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion {

// The model's parts on the CPU (Impl's Part members): the files that make or use one include its header.
namespace acestep { class TextEncoder; class AudioCodes; }
namespace anima { class TextEncoder; }
namespace h3 { class TextEncoder; class Decoder; }
namespace h3v { class VideoDecoder; class AudioDecoder; }
namespace ideogram { class TextEncoder; }
namespace lora { class Map; }
namespace ltx25 { class TextEncoder; class VideoDecoder; }
namespace moss { class TextEncoder; }
namespace oobleck { class Decoder; class Encoder; }
namespace sa3 { class Conditioner; class Autoencoder; }
namespace mosssfx { class TextEncoder; class Dac; }
namespace qwen21 { class VisionEncoder; }
namespace vae { class Encoder; }

// Stretches (runlists) in flight on the context at most: the host blocks on the oldest
// beyond this.
constexpr size_t kMaxStretchesInFlight = 32;

// Sets of step runs a selection keeps (Res::step_ops): one, rebound at every step boundary, where nothing is in flight.
constexpr int kStepSets = 1;

// Threads that make a configuration's kernels (Impl::make_kernels).
constexpr size_t kKernelThreads = 16;

// The context's QoS priority (amdxdna's "high"; normal is 0x200). A set configured by
// register writes is not one the firmware can restore: at normal priority, another
// process's context preempting ours mid-image hangs both (ERT_CMD_STATE_TIMEOUT, 8 of 8
// trials over four variants). At high priority the other context runs only between our
// stretches, and each stretch starts from a reset (6 of 6 trials, both sizes, the images
// byte-identical and the other process unharmed).
constexpr uint32_t kPriority = 0x180;

inline std::vector<char> read_file(const fs::path& p) {
    if (!fs::is_regular_file(p)) throw std::runtime_error("cannot open " + p.string());
    std::vector<char> d(static_cast<size_t>(fs::file_size(p)) + 4096);
    cpu_text::read_file(p, 0, d.size() - 4096, d.data(), 1);
    d.resize(d.size() - 4096);
    return d;
}

// STRIXFLOW_PROFILE=1 runs every NPU op as a stretch of its own and waits for it (Engine::run's profile), and writes
// to stderr after the run where the time went: per kernel set and per stream (its block number left out) the count
// and the total, the host's work between ops, and how often the run changes kernel set in its normal order. An op's
// time includes its configure (0.3-0.7 ms), so the run is slower than a normal one and its sums are an upper bound.
struct OpProfile {
    static bool on() {
        static const bool enabled = std::getenv("STRIXFLOW_PROFILE") != nullptr;
        return enabled;
    }
    static std::map<std::string, std::pair<int, double>>& sums() {
        static std::map<std::string, std::pair<int, double>> s;
        return s;
    }
    static void add(const std::string& set, std::string stream, double seconds) {
        std::string kind;
        for (const char c : stream)
            if (c < '0' || c > '9') kind += c;
        for (const std::string& key : {"set " + set, "op  " + set + " " + kind}) {
            auto& sum = sums()[key];
            ++sum.first;
            sum.second += seconds;
        }
    }
    static void report() {
        if (!on()) return;
        for (const auto& [name, sum] : sums())
            std::fprintf(stderr, "  profile %-44s x %6d  %9.3f s\n", name.c_str(), sum.first, sum.second);
        sums().clear();
    }
};

// STRIXFLOW_TIMING=1 writes where a load and a prepare spend their time to stderr: a line per stage as it ends, and
// for a stage entered many times (Probe::add) its count and total when asked (Probe::report).
struct Probe {
    using clock = std::chrono::steady_clock;
    static bool on() {
        static const bool enabled = std::getenv("STRIXFLOW_TIMING") != nullptr;
        return enabled;
    }
    static std::map<std::string, std::pair<int, double>>& sums() {
        static std::map<std::string, std::pair<int, double>> s;
        return s;
    }
    // The stages added up since the last report, under `what`.
    static void report(const char* what) {
        if (!on()) return;
        for (const auto& [name, sum] : sums())
            std::fprintf(stderr, "  timing %s: %s x %d, %.2f s\n", what, name.c_str(), sum.first, sum.second);
        sums().clear();
    }
    Probe(const char* stage, bool add = false) : stage_(stage), add_(add), t0_(clock::now()) {}
    ~Probe() {
        if (!on()) return;
        const double s = std::chrono::duration<double>(clock::now() - t0_).count();
        if (add_) {
            static std::mutex guard;
            const std::lock_guard<std::mutex> lock(guard);
            auto& sum = sums()[stage_];
            ++sum.first;
            sum.second += s;
        } else {
            std::fprintf(stderr, "  timing %s: %.2f s\n", stage_, s);
        }
    }

private:
    const char* stage_;
    bool add_;
    clock::time_point t0_;
};

// A part of the model that runs on the CPU (a text encoder, a decoder), made when it is first used. In low memory
// mode the engine lets go of it after each use (release) and the next use makes it again.
template <class T>
class Part {
public:
    void set(std::function<std::unique_ptr<T>()> make) { make_ = std::move(make); }
    explicit operator bool() const { return static_cast<bool>(make_); }   // whether the model has the part
    T* operator->() {
        if (!part_) {
            const Probe probe("load a CPU part");
            part_ = make_();
        }
        return part_.get();
    }
    void release() { part_.reset(); }

private:
    std::function<std::unique_ptr<T>()> make_;
    std::unique_ptr<T> part_;
};

// The schedule's buffers whose contents depend on the step count (klein_pipeline.py):
// the timestep features the conditioning GEMMs read, and each step's Euler dt.
constexpr const char* kTfBuf = "TF";
constexpr const char* kDtBuf = "DT";

// A row of a step's velocity, in elements: the output layer's width (dit_gemm's N), whatever the latent's is.
constexpr size_t kVelocityRow = 1024;

// Debugging aids, from environment variables read once when the engine is made (Engine's constructor); none is set
// in normal use. A variable not set is an empty optional. STRIXFLOW_TIMING is Probe's, read once per process.
struct DebugOptions {
    bool h3v_vae_cpu = false;                   // STRIXFLOW_H3V_VAE_CPU: MiniMax-H3-Video's decoder blocks on the CPU
    bool no_canvas = false;                     // STRIXFLOW_NO_CANVAS: MiniMax-H3 makes the size asked for, no canvas
    std::optional<std::string> canvas_area;     // STRIXFLOW_CANVAS_AREA: or on a canvas of this many pixels (atof)
    std::optional<std::string> load_noise;      // STRIXFLOW_LOAD_NOISE: the starting noise from this file (set_noise)
    std::optional<std::string> dump_noise;      // STRIXFLOW_DUMP_NOISE: and to this file
    std::optional<std::string> dump_steps;      // STRIXFLOW_DUMP_STEPS: latents after each host step, <prefix>NN.f32
    std::optional<std::string> dump_latents;    // STRIXFLOW_DUMP_LATENTS: a bucket's final latents to this file
    std::optional<std::string> ref_latents;     // STRIXFLOW_REF_LATENTS: an edit's references' latents from this file
    std::optional<std::string> dump_ref_latents;   // STRIXFLOW_DUMP_REF_LATENTS: Ideogram 4.6's reference tokens to it
    std::optional<std::string> debug_ops;       // STRIXFLOW_DEBUG_OPS: run() runs this many ops only (atoi; see run())
    std::optional<std::string> debug_dir;       // STRIXFLOW_DEBUG_DIR: where it writes the activations (else ".")

    static DebugOptions from_environment() {
        const auto text = [](const char* name) {
            const char* v = std::getenv(name);
            return v ? std::optional<std::string>(v) : std::nullopt;
        };
        DebugOptions o;
        o.h3v_vae_cpu = std::getenv("STRIXFLOW_H3V_VAE_CPU") != nullptr;
        o.no_canvas = std::getenv("STRIXFLOW_NO_CANVAS") != nullptr;
        o.canvas_area = text("STRIXFLOW_CANVAS_AREA");
        o.load_noise = text("STRIXFLOW_LOAD_NOISE");
        o.dump_noise = text("STRIXFLOW_DUMP_NOISE");
        o.dump_steps = text("STRIXFLOW_DUMP_STEPS");
        o.dump_latents = text("STRIXFLOW_DUMP_LATENTS");
        o.ref_latents = text("STRIXFLOW_REF_LATENTS");
        o.dump_ref_latents = text("STRIXFLOW_DUMP_REF_LATENTS");
        o.debug_ops = text("STRIXFLOW_DEBUG_OPS");
        o.debug_dir = text("STRIXFLOW_DEBUG_DIR");
        return o;
    }
};

struct Engine::Impl {
    struct Buf {
        xrt::bo bo;
        size_t bytes = 0;
        std::map<std::pair<size_t, size_t>, xrt::bo> views;
    };
    // An op's argument as the schedule names it; in step k of the step template it is at
    // off + k * stride.
    struct Arg {
        std::string buf;
        size_t off = 0, n = 0, stride = 0;
    };
    struct Op {
        int set;
        std::string stream, phase;
        std::vector<Arg> args;
        size_t k = 0;
        xrt::run run;
        // The heads that set the op's runtime parameters, run first (bind_heads): te_attn's valid_len for
        // the prompt's length; in a token bucket also the attention's for the image and dit_ew qk's grid.
        std::vector<xrt::run> pre;
        // A schedule can name what each head of the op is set to ({"vl": "image_rows+caption"}), where one
        // stream serves ops with different values; and what the host does before the op (kHost...).
        json heads;
        int host = 0;
        int host_arg = -1;                      // kHostLayerwise, kHostQwenPrefix: its entry in the schedule's "host_ops"
    };
    struct StepOp {
        int set;
        std::string stream;
        std::vector<Arg> args;
        json heads;
        int host = 0;
    };
    enum { kHostCaptionPad = 1, kHostCaptionCopy = 2, kHostLayerwise = 3, kHostQwenPrefix = 4 };
    // One configuration (a square size, an edit at one, a token bucket, an edit configuration or a decoder's): its
    // schedule, activations and runs.
    struct Res {
        json sched;
        std::string key;                        // its key in res: "512", "512e512" (an edit at 512), "t<rows>" (a
                                                // bucket), "e<rows>" (an edit configuration)
        bool edit = false;
        // R: a square configuration's side in px (0 in a bucket); T: its image tokens, a bucket's most; C: a latent
        // row's elements; token_row: a prompt token's row's elements in the tokens buffer
        int R = 0, T = 0, C = 0, token_row = 0, schedule_steps = 0;
        std::map<std::string, Buf> bufs;
        std::vector<Op> head, tail;             // conditioning + text encoder; the VAE
        std::vector<StepOp> step_tmpl;          // step 0
        // kStepSets sets of step runs, bound to step k and reused for step k + kStepSets: the driver gives every live
        // run its own copy of its control code from a bounded heap ("Cannot extend beyond 8 banks"), which one set
        // per step filled at 9 steps (8 for an edit) and two sets at MiniMax-H3-Video's 9728-row bucket. run()
        // rebinds a set's moving arguments at the phase boundary, after the step that last used it has drained.
        std::vector<std::vector<Op>> step_ops;
        std::vector<char> tf0, dt0;             // the bundle's TF / DT (its step count)
        int evals = 0;                          // the evaluations the step tables (TF / DT, or MOD / DT) hold now
        // The configuration's ELF as its one hardware context, and its kernels.
        xrt::elf elf;
        xrt::hw_context ctx;
        std::map<std::string, xrt::ext::kernel> kernels;   // "<set>:<stream>", made on first use
        // Per set, its two configure-only kernels (main:cfg_<set>_a / _b) and, per variant, a pool
        // of their runs that execute() reuses once a stretch completes. They differ only in the empty
        // device they reset the array with; alternating them keeps the firmware from skipping that reset.
        std::vector<std::array<xrt::ext::kernel, 2>> cfg_kernel;
        std::vector<std::array<std::deque<xrt::run>, 2>> cfg_runs;
        int flip = 0;                                      // the variant the next configure uses
        // The kernel sets of the configuration's ELF. A token bucket (flex) has its own, and holds an image
        // of any grid of up to T tokens: the rows past it are masked out of the attention.
        std::vector<std::string> set_names;
        std::map<std::string, int> set_index;
        bool flex = false;
        int grid_w = 0, grid_h = 0;             // a bucket's image, in tokens
        // What the ops' heads are bound to (bind_heads): the valid_len of the te_attn heads (the prompt's length)
        // and in a bucket its image, references and a video's frames (MiniMax-H3-Video's audio rows); and the request
        // the RoPE was written for (write_rope: LTX-2.5's video, an Ideogram 4.6 edit's prompt length). Per
        // condition: use_pass swaps it whole.
        struct Binding {
            int vl = -1, tokens = -1, w = -1, refs = -1, frames = -1;
            std::string rope_key;
        };
        Binding bound;
        // A bucket's edit: the references' tokens follow the image's, [text | image | references | padding].
        int refs = 0;                           // the references of a bucket's edit, each of the image's size
        std::vector<uint16_t> ref;              // their latents, refs x tokens() rows of C (Ideogram 4.6: refs x
                                                // ref_tokens() reference tokens)
        int sig_tokens = 0;                     // the image tokens the step tables were made for (1: not size
                                                // dependent; 0: make them again)
        int host_version = -1;                  // Impl::host_version the step tables were made with
        std::vector<float> cached_eval_sigmas;  // and the evaluation sigmas (Impl::eval_sigmas)

        // Guidance (use_pass): what the prompt left in the activations, kept twice. `other` holds the buffers of the
        // condition that is not bound (by name), other_heads its runs' heads.
        int pass = 0;
        std::map<std::string, Buf> other;
        // What the head (the conditioning and the text encoder) last ran on, per condition (Impl::head_key): a run
        // on the same finds its results in the activations and does not run it again. "": not run, or not kept.
        std::string head_done[2];
        struct Heads {
            Binding bound;
            std::vector<std::vector<xrt::run>> pre;   // per op, in each_op order
        } other_heads;

        int tokens() const { return flex ? grid_w * grid_h : T; }
        // Let go of everything the NPU holds for the configuration: its runs, buffers, kernels and context. What
        // describes it stays.
        void free_device() {
            other_heads = {};
            other.clear();
            cfg_runs.clear();
            head.clear();
            tail.clear();
            step_ops.clear();
            kernels.clear();
            cfg_kernel.clear();
            bufs.clear();
            ctx = {};
            elf = {};
        }
        // An edit configuration's reference rows, the references' tokens at their end (FLUX.3, Ideogram 4.6); 0 where
        // the references follow the image (klein).
        int ref_rows() const { return sched.at("inputs").value("reference_rows", 0); }
        // A reference's tokens: the image's, or the tokens of its own patch (Ideogram 4.6: "reference_embed", tokens
        // of ref_scale image tokens a side over the image's size floored to them)
        int ref_scale = 1;
        int ref_grid_w() const { return grid_w / ref_scale; }
        int ref_tokens() const { return flex ? (grid_w / ref_scale) * (grid_h / ref_scale) : T; }
        template <typename Fn>
        void each_op(Fn&& fn) {
            for (auto& op : head) fn(op);
            for (auto& ops : step_ops)
                for (auto& op : ops) fn(op);
            for (auto& op : tail) fn(op);
        }
    };

    // Made and destroyed where every CPU part's class is complete (engine_bundle.cpp).
    Impl();
    ~Impl();

    DebugOptions debug;
    std::shared_ptr<const ModelFiles> files;    // the model's files: model.config or loose, its component folders
    std::shared_ptr<const KernelStore> kernel_set;  // find_kernels
    // A model file's bytes: model.config's entry, else the file on disk (in large unbuffered reads).
    std::vector<char> file_bytes(const std::string& name) const {
        return files->in_config(name) ? files->bytes(name) : read_file(files->path(name));
    }
    json file_json(const std::string& name) const { return files->parse(name, file_bytes(name)); }
    json bundle, manifest;
    int max_tokens = 0, pad_id = 0, embed_dim = 0, default_steps = 0;
    std::string templ;
    xrt::device dev;
    std::vector<std::string> set_names;
    std::map<std::string, int> set_index;
    std::map<std::string, Buf> weights;         // shared by every configuration
    // Low memory mode (Engine's constructor): the weights are loaded when a configuration needs them, and a run lets
    // go of each part of the model once it is past it (release_npu, release_parts).
    bool low_memory = false;
    // The file a packed weight of `table` (bundle.json, or its "edit" entry) is in: the entry's own "file" (a model whose
    // NPU text encoder is a file of its own: text_encoder.bin), else the table's "weights_file".
    fs::path weight_file(const json& table, const json& entry) const {
        return files->path(entry.value("file", table.at("weights_file").get<std::string>()));
    }
    void load_weights();
    // The weights, if a release let go of them: read again, with the LoRAs of the last set_loras merged again.
    void ensure_weights();
    // Let go of the weights and every configuration; `keep` is taken out first and returned without anything of the
    // NPU's (Res::free_device), for a run that still reads what describes its selection.
    std::unique_ptr<Res> release_npu(Res* keep = nullptr);
    void release_parts();
    // A part of the model on the CPU, made from the bundle's `entry`: now, or in low memory mode when it is used.
    template <class T>
    void part(Part<T>& p, const char* entry) {
        p.set([this, entry] { return std::make_unique<T>(*files, bundle.at(entry)); });
        if (!low_memory) p.operator->();
    }
    int set_loras(const std::vector<std::pair<std::string, float>>& files, int* skipped);
    std::vector<std::pair<std::string, float>> lora_files;   // the last set_loras
    int context_rows = 0;                       // bundle.json "context" rows (Anima's text encoder fills them)
    std::map<std::string, std::unique_ptr<Res>> res;
    Res* cur = nullptr;
    int cur_steps = 0;
    std::string vl_stream, vl_head;             // te_attn, and its per-length head ("{n}")
    int vl_max = 0, vl = 0;                     // vl: the prompt's length (set_tokens)
    json flex;                                  // the token bucket manifest; null when the set has none
    Res* vae = nullptr;                         // the configuration whose VAE decodes a bucket's image
    std::vector<uint8_t> flex_rgb;              // a bucket's image, decoded
    std::ifstream embed;

    // Creating a kernel walks all of the ELF's control code (~2 ms per MB): hence one ELF per
    // configuration, and te_attn's per-length heads split off small (compose_elf.py).
    xrt::ext::kernel& kernel(Res& r, const std::string& name);

    // The kernels of `names` that the configuration does not have yet, made on several threads: XRT spends 0.2 to
    // 0.6 s of one core on every kernel of a bucket's ELF, and a configuration has 60 to 90 of them.
    void make_kernels(Res& r, const std::vector<std::string>& names);

    // The heads an op runs first, as kernel names: a square configuration's te_attn has one for the
    // prompt's length; a bucket's manifest names the streams that need one and what each sets.
    std::vector<std::string> head_names(const Res& r, const Op& op) const;

    Buf& buf(Res& r, const std::string& name);

    // XRT sub-buffers are views of the ROOT allocation (views of views would put the
    // host pointer and the device address at different offsets).
    xrt::bo& view(Res& r, const std::string& name, size_t off, size_t n);

    // A buffer of `bytes` (Buf::bytes), zeroed; direct_read: rounded up to whole pages, for cpu_text::read_file to read
    // straight into (an unbuffered read writes whole pages).
    Buf alloc(size_t bytes, bool direct_read = false);

    // A run of the op's kernel with its arguments bound (step k of the template).
    void bind(Res& r, Op& op);

    Op make_op(Res& r, int set, const std::string& name, const std::string& phase,
               const std::vector<Arg>& args, size_t k, const json& heads = json(), int host = 0);

    // Make every op's heads for the prompt's length and, in a bucket, the image, if either changed.
    void bind_heads(Res& r);

    // bucket: the rows of a token bucket, or with edit of an edit configuration (size is not used then); 0 for a
    // square configuration.
    std::unique_ptr<Res> open_res(int size, bool edit, int bucket = 0);
    Res& load_res(int size, bool edit, int bucket = 0);
    // Throws unless the configuration's buffers hold what the host writes into them and reads from them (the prompt's
    // tokens, the latents, the caption, the picture), as the bundle's sizes say: once per configuration (load_res).
    void check_schedule(Res& r);
    static std::string bucket_key(int bucket) { return "t" + std::to_string(bucket); }
    // An edit configuration's (flex_kernels.json "edits", bundle.json "edit"): N image rows, N reference rows.
    static std::string edit_key(int bucket) { return "e" + std::to_string(bucket); }
    // Edits run in configurations of their own (FLUX.3, Ideogram 4.6), not in the image's bucket (klein).
    bool has_edit_configs() const { return bundle.contains("edit") && flex.is_object() && flex.contains("edits"); }
    // The smallest edit configuration for a grid_w x grid_h image and `refs` references of its size, 0 when none.
    int smallest_edit_config(int grid_w, int grid_h, int refs) const;
    // An edit configuration's reference rows (flex_kernels.json "edits": "ref_rows", else its image rows), a
    // reference token's side in image tokens ("ref_token_px": Ideogram 4.6's 32 px) and the references of one edit.
    int edit_ref_rows(const std::string& key) const {
        return flex.at("edits").at(key).value("ref_rows", std::stoi(key));
    }
    // An edit configuration's image rows ("image_rows", else its key's: FLUX.3's past the largest image hold more
    // references, not a larger image).
    int edit_image_rows(const std::string& key) const {
        return flex.at("edits").at(key).value("image_rows", std::stoi(key));
    }
    int edit_ref_scale(const std::string& key) const {
        return std::max(1, flex.at("edits").at(key).value("ref_token_px", token_px) / token_px);
    }
    int edit_max_refs() const {
        int most = 0;
        for (auto& [k, e] : flex.at("edits").items()) most = std::max(most, e.value("max_refs", 4));
        return most;
    }
    bool edit_loaded = false;
    // The bundle's feature entries turned off at load because the folder has not the optional weight file one of
    // them reads (engine_bundle.cpp kFeatureEntries): entry -> that file.
    std::map<std::string, std::string> absent_features;
    // The features a user's transformer turned off (bundle.json "features_off", which transformer_pack.cpp writes into
    // its cache without their entries): feature -> why.
    std::map<std::string, std::string> features_off;
    // An edit's own weights (bundle.json "edit": transformer_edit.bin) and host tensors (transformer_edit_host.bin), at the first edit.
    void load_edit();
    // The references' latents (Res::ref) from the CPU VAE encoder: refs x tokens() rows of the latents' format
    // (Ideogram 4.6: its reference tokens).
    void encode_references(Res& r);
    // Ideogram 4.6: the references' rows from their latents (the schedule's "reference_embed"), and their MRoPE
    // base for the bound prompt's length ("reference_rope").
    void write_reference_rows(Res& r);
    void write_reference_rope(Res& r);
    // The smallest token bucket of the kernel set that holds `rows` rows, 0 when none does.
    int smallest_bucket(int rows) const;
    int video_bucket(int frames, int tokens) const;
    // Free every configuration but `key` and `keep`: one size is held at a time.
    void keep_only(const std::string& key, const std::string& keep = "");
    // Make a bucket the current selection: grid_w x grid_h tokens with `refs` references, at `steps` steps.
    Res& enter_bucket(int bucket, int grid_w, int grid_h, int refs, int steps, bool edit_cfg = false);
    // One pass over ops: stretches, phase callbacks, timing.
    void execute(Res& r, const std::vector<std::pair<Op*, int>>& order, const PhaseCallback& on_phase,
                 bool profile, Timing& t, const std::function<void(int)>& before_step = {});
    // A bucket's reference through the VAE encoder of `vae`, tile by tile, into its latents (Res::ref).
    void encode_tiles(Res& r, const PhaseCallback& on_phase, Timing& t);
    // Write the references' latents after the image's (klein: every step embeds them again, its Euler update runs
    // over all rows), or at the end of an edit configuration's reference rows.
    void write_reference(Res& r);
    std::vector<uint8_t> ref_rgb;               // a bucket's reference, width x height x 3
    std::set<std::string> lora_weights;         // the weights that hold a LoRA now
    std::set<std::string> lora_host;            // the host tensors that hold a LoRA now
    std::unique_ptr<lora::Map> lora_map;        // lora_map.json, read at the first LoRA
    // A model of token buckets only (Z-Image, Anima): no square sets, a VAE configuration of its own, its
    // AdaLN computed here per step (zimage.hpp, anima.hpp) from the fp32 host tensors ("host_file"). `family`:
    // klein's, or the one the schedules' "model" names ("z-image", "anima", ...: families.cpp).
    bool buckets_only = false;
    const Family* family = nullptr;
    // An image token's side in pixels (bundle.json "token_px"): 16 (VAE x8, patch 2), MiniMax-H3's 32 (x16, patch 2)
    int token_px = 16;
    // The model's parts on the CPU, made from the bundle's entries (init: part), each listed here only.
    struct CpuParts {
        // Its text encoder. Anima reads its prompt through one (anima_text.hpp) once per image; MOSS-Image and
        // Ideogram through their own (moss_text.hpp, ideogram_text.hpp), whose context is kept for the next image of
        // the same prompt (seconds of CPU): cpu_ids / cpu_ctx. MiniMax-H3-Image: Qwen3-VL-4B's first 24 layers,
        // ClipProj and the model's refiner (h3_text.hpp: the text rows the blocks read; MiniMax-H3-Video's too).
        // ACE-Step: its caption and lyrics (acestep_text.hpp). LTX-2.5: Gemma 4 and the video connector, streamed
        // from its file (ltx25_text.hpp: the context of the ids in cpu_ids, bf16 [rows][dim], always every row: the
        // connector's registers fill the rest).
        Part<anima::TextEncoder> anima_text;
        Part<moss::TextEncoder> moss_text;
        Part<ideogram::TextEncoder> ideogram_text;
        Part<h3::TextEncoder> h3_text;
        Part<acestep::TextEncoder> acestep_text;
        Part<ltx25::TextEncoder> ltx_text;
        // Its decoder where it is not a VAE configuration on the NPU. MiniMax-H3-Image: a ViT in 256 px tiles
        // (h3_vae.hpp). ACE-Step: a song's latents to samples (oobleck.hpp). LTX-2.5: the conv VAE's decoder, from the
        // tokens' 128 latent values (ltx25_vae.hpp). MiniMax-H3-Video: a ViT over tiles and clips, from the video rows'
        // 96 latent values (h3v_vae.hpp).
        Part<h3::Decoder> h3_vae;
        Part<oobleck::Decoder> audio_vae;
        Part<ltx25::VideoDecoder> ltx_vae;
        Part<h3v::VideoDecoder> h3v_vae;
        // MiniMax-H3-Video's sound: its audio rows to stereo samples (h3v_audio.hpp), where the bundle has the audio
        // decoder ("vae_audio" of kind "bigvgan": export_h3_audio.py)
        Part<h3v::AudioDecoder> h3v_audio;
        // ACE-Step's audio tasks: source and reference audio to latents (oobleck.hpp) and a cover's semantic tokens
        // (acestep_codes.hpp). Made when a request first has audio, in either memory mode.
        Part<oobleck::Encoder> audio_encoder;
        Part<acestep::AudioCodes> audio_codes;
        // Stable Audio 3 (sa3.hpp, sa3_vae.hpp), read from the GGUF itself: its condition (T5Gemma, the seconds, the
        // condition and local embedders) and its autoencoder (the decoder, and the encoder of start and inpaint audio)
        Part<sa3::Conditioner> sa3_text;
        Part<sa3::Autoencoder> sa3_vae;
        // MOSS-SoundEffect v2 (mosssfx_text.hpp, mosssfx_dac.hpp): its text path (Qwen3-1.7B and text_embedding, from
        // the cache's text_encoder.bin) and its DAC decoder (from the GGUF itself)
        Part<mosssfx::TextEncoder> sfx_text;
        Part<mosssfx::Dac> sfx_dac;
        // Qwen-Image 2.1's edits: Qwen3-VL-8B's vision tower (qwen21_vision.hpp), from the GGUF bundle.json's "edit"
        // "vision" names; made with the first edit, released with the run's parts
        Part<qwen21::VisionEncoder> qwen_vision;

        bool any_text() const {
            return anima_text || moss_text || ideogram_text || h3_text || acestep_text || ltx_text || sa3_text || sfx_text;
        }
        // Let go of the text encoders once the prompt's context is made, but ACE-Step's: it stays for the song's
        // silence latent (write_audio_context), 0.6B, and goes with the run's parts (release_all).
        void release_text();
        void release_all();
    } parts;
    void write_h3_rope(Res& r);
    void write_ltx_rope(Res& r);
    // MiniMax-H3's canvas (bundle.json "canvas", select_size): a smaller image is made on a larger canvas and resized
    // to the size asked for (out_w x out_h; 0: the canvas itself)
    int out_w = 0, out_h = 0;
    // A video model (LTX-2.5, MiniMax-H3-Video): the current video's frames, latent frames and frame rate
    // (select_video; the selection's grid_h counts the rows of every latent frame), and the last run's frames
    bool video = false;
    int video_frames = 0, video_lat_frames = 0;
    float video_rate = 0.f;
    std::vector<uint8_t> video_out;
    // and its sound (MiniMax-H3-Video with parts.h3v_audio): samples interleaved, empty for none
    std::vector<float> video_audio_out;
    // MiniMax-H3-Video: its rows' RoPE is a per-request element (h3v.hpp)
    void write_h3v_rope(Res& r);
    // Its 36 blocks on the NPU instead, where the kernel set has the decoder's configuration ("vae") and the bundle
    // its schedule and packed weights ("vae": h3v_vae_pipeline.py, export_h3v_vae_npu.py) of the same layout; the
    // decoder's ends stay h3v_vae's, and so does all of it otherwise. h3v_blocks_key: the configuration's key in res.
    bool h3v_blocks = false;
    std::string h3v_blocks_key() const { return config_key(flex.at("vae").at("R").get<int>(), false); }
    bool decode_h3v_blocks(Res& v, float* x, size_t n, const std::function<bool()>& block_done);
    // LTX-2.5's context (parts.ltx_text), bf16
    std::vector<uint16_t> ltx_ctx;
    // A model distilled to a fixed step grid (MiniMax-H3, LTX-2.5): its bundle's scheduler sigmas, and MOD / DT from
    // the schedule's init files, nothing computed on the host
    bool fixed_grid() const { return family->fixed_grid; }
    // The ids the CPU text encoder last made a context of, and the context (encode_text)
    std::vector<int32_t> cpu_ids;
    std::vector<float> cpu_ctx;
    // and the second tokenizer's ids (Anima's T5, ACE-Step's lyrics)
    std::vector<int32_t> cpu_second_ids;
    // An audio model (ACE-Step) reads its caption and lyrics through acestep_text.hpp, a song's tokens are two latent
    // frames each (audio_frames of them in use), and its latents become samples on the CPU (oobleck.hpp) instead of
    // through a VAE configuration.
    bool audio = false;
    std::vector<float> null_condition;           // bundle.json "text" "null_condition": the empty condition's row
    int audio_frames = 0;
    std::vector<float> audio_out;
    // A song from audio (set_audio_source, set_audio_reference). audio_src: the context's source latents
    // [frames, channels] (empty: the silence latent), audio_mask: a frame's chunk mask, 1 where the song is made anew
    // (empty: all ones), audio_timbre: the reference's timbre row (empty: the silence's) and the hash of its samples.
    // Kept of the last source: its latents and its cover latents, by the hash of its samples.
    std::vector<float> audio_src;
    std::vector<uint8_t> audio_mask;
    std::vector<float> audio_timbre;
    uint64_t audio_timbre_key = 0;
    std::vector<float> audio_encoded, audio_cover;
    uint64_t audio_encoded_key = 0;
    void write_audio_context(Res& r);
    void zero_audio_pad(Res& r);
    // Stable Audio 3 (sa3): a song of sa3_seconds (its seconds condition and its length), made at sa3_sigma_max (an
    // init audio's noise level: the steps from it to 0), from sa3_init (an init audio's latents, [frames][256]; empty:
    // noise) with the local condition sa3_local ([frames][257]: an inpaint's mask and masked latents; empty: zeros).
    // host_version counts the changes of the host tensor the modulation reads per request (the seconds' global).
    bool sa3 = false;
    // MOSS-SoundEffect v2 (sfx): its fixed 30 s canvas of latent frames (bundle.json "audio" "frames") is made, then
    // decoded to sfx_seconds (set_audio_seconds)
    bool sfx = false;
    float sfx_seconds = 0.f;
    float sa3_seconds = 0.f, sa3_sigma_max = 1.f;
    std::vector<float> sa3_init, sa3_local;
    std::string sa3_local_key;                   // what the blocks' local embedding buffers hold
    int host_version = 0;
    // The seconds' global vector into the host tensors (a new seconds: host_version moves on)
    void write_sa3_global();
    // Every block's to_local_embed of the local condition into its buffer (the frames' rows; 0 elsewhere)
    void write_sa3_local(Res& r);
    // The memory tokens' one-hot rows of LAT (the schedule's inputs "memory")
    void write_memory_rows(Res& r);
    // The step preview's linear map from a token's latent values to its 2 x 2 preview pixels, fitted on images of
    // the model: preview.json beside bundle.json ({"values": n, "matrix": [n + 1][12]}, the last row the
    // constant); FLUX.2 klein's is preview.inc. Empty: no preview.
    int preview_values = 0;
    std::vector<float> preview_matrix;
    std::vector<char> host_tensors;
    // The host tensors ("host_file") as fp32 in memory, by host_index (offsets into `host_tensors`); the file may hold
    // bf16 (FLUX.3), whose offsets are then half the memory's
    json host_index;
    bool host_bf16 = false;
    zimage::HostTensors host_weights() const {
        return {reinterpret_cast<const float*>(host_tensors.data()), host_tensors.size() / 4, &host_index};
    }
    // Read host tensor `name` from the file into memory (at load, and to take a LoRA out again).
    void read_host(std::ifstream& f, const std::string& name);
    // The prompt's rows: its length once set, else max_tokens.
    int prompt_rows() const { return vl ? vl : max_tokens; }
    // Krea 2: the encoder's tokens are a fixed prefix, the prompt and a fixed suffix; the prefix is dropped after it
    int prefix_tokens() const { return bundle.contains("text") ? bundle.at("text").value("prefix_tokens", 0) : 0; }
    // FLUX.3: the rows the text takes before the image in its sequence
    int text_rows() const { return bundle.value("text_rows", max_tokens); }
    // FLUX.3: the text rows a block attends to: the prompt's tokens padded to the model's multiple, up to text_rows()
    int text_window(int P) const {
        const int k = bundle.value("window_multiple", 1);
        return std::min((P + k - 1) / k * k, text_rows());
    }
    // The caption: the prompt's tokens padded to a multiple of 32 with the model's pad token.
    int caption_rows() const { return (prompt_rows() + 31) / 32 * 32; }
    static int image_rows(const Res& r) { return (r.tokens() + 31) / 32 * 32; }
    void apply_ones(Res& r, const std::string& only = {});
    void write_pad_rows(Res& r);
    void host_action(Res& r, int action, int arg);
    std::vector<Op>& vae_ops(Res& v) { return v.tail.empty() ? v.head : v.tail; }
    // The latents as the last two steps began (image tokens x C), for the preview of a step.
    std::vector<float> lat_prev, lat_now;
    int lat_step = -1;                          // the step lat_now is the input of
    std::vector<float> sig;                     // the sigmas of the current image, steps + 1
    // The sigmas the model is evaluated at, every step's in order (sampling::eval_sigmas), then 0: sig itself for a
    // sampler of one evaluation a step. The modulation, TF and DT tables hold one slot per evaluation.
    std::vector<float> eval_sigmas;
    // Z-Image and Ideogram predict the negated velocity (their DT is too)
    bool negated_velocity() const { return family->negated_velocity; }
    // How the current image is sampled (set_sampling, set_start); on_host: not by the NPU's Euler op (run_on_host)
    Sampling sampling;
    float guidance = 1.f;
    // The VAE encoder of a start image, on the CPU (vae_encoder.hpp), loaded with the first one
    std::unique_ptr<vae::Encoder> encoder;
    vae::Encoder& image_encoder();
    // The encoder's latents of a picture (a start image, an edit's reference), kept for the last pictures: the same
    // picture at the same size again is not encoded again, and in low memory mode the encoder is not loaded for it.
    struct Encoded {
        int w = 0, h = 0;
        std::vector<uint8_t> rgb;
        std::vector<float> latents;
    };
    static constexpr size_t kEncodings = 8;              // a start image and an edit's seven references
    std::deque<Encoded> encodings;
    const std::vector<float>& encoded(const uint8_t* rgb, int w, int h);

    // Qwen-Image 2.1's edits (qwen21_pipeline.py EDIT_NOTES): the selection's schedule has "edit_text". The prompt's
    // ids alone become the text pass's (the template, each picture's vision rows, the suffix: qwen_edit_ids); the
    // pictures' vision and deepstack rows are the vision tower's (write_qwen_vision); the host assembles the prefix
    // (kHostQwenPrefix). The vision tower's rows of the last references are kept: the same pictures again (another
    // seed, prompt or guidance pass) are not encoded again.
    bool qwen_edit(const Res& r) const;
    std::vector<int64_t> qwen_edit_ids(const Res& r, const std::vector<int64_t>& prompt) const;
    void write_qwen_vision(Res& r, const PhaseCallback& on_phase, Timing& t);
    int qwen_edit_prefix(const Res& r) const;        // Lp: the prefix's rows in use
    int qwen_edit_frame(const Res& r) const;         // the image's frame position after the prefix
    std::string qwen_position_problem(const Res& r) const;   // "" unless a position passes the tables' reach
    struct QwenVisionRows {
        uint64_t key = 0;                             // the pictures' (Impl::hash_bytes), 0: none yet
        std::vector<float> embeds;                    // [refs x V, 4096], the merger's
        std::vector<float> deep[3];                   // [refs x V, 4096], each deepstack merger's
    } qwen_rows;
    std::vector<float> start;                   // a start image's latents, image tokens x latent values
    std::vector<float> repaint;                 // an inpainting mask per value of them, 1 where the image is made anew
    int first_step = 0;                         // the step it starts at
    std::vector<float> host_x0;                 // the last step's x0 on the host, rows of C, for denoised()
    bool on_host() const;
    // What set_text keeps of a prompt beside the activations, swapped with the buffers: [the condition not in use]
    struct Prompt {
        int vl = 0;
        uint64_t key = 0;
        std::vector<int32_t> ids, second_ids;
        std::vector<float> ctx;
        std::vector<uint16_t> ltx;
    } other_prompt;
    int pass = 0;
    // The prompt the current condition was given (a hash of its ids), and a count of the changes to the weights
    uint64_t prompt_key = 0;
    int weights_version = 0;
    static uint64_t hash_bytes(const void* ids, size_t bytes, uint64_t key = 1469598103934665603ULL) {
        const auto* b = static_cast<const uint8_t*>(ids);
        for (size_t i = 0; i < bytes; ++i) key = (key ^ b[i]) * 1099511628211ULL;
        return key ? key : 1;
    }
    // Everything the head's results depend on, or "" where they do not outlast a run: a configuration whose VAE
    // shares its activations (a square size), an edit (its head reads the references), a head that reads the latents.
    std::string head_key(const Res& r) const;
    // Run the head for the current condition, unless its results of the same prompt and steps are still there.
    void run_head(Res& r, const PhaseCallback& on_phase, bool profile, Timing& t);
    void use_prompt(int p);
    void use_pass(Res& r, int p);
    std::vector<std::string> prompt_buffers(const Res& r) const;
    void write_rope(Res& r);
    // The rows an euler op of a step moves, and where their velocity and dt are.
    struct Segment {
        std::string lat, v, dt;
        size_t lat_at = 0, v_at = 0, v_ld = 0, dt_at = 0, dt_stride = 0;   // in elements, dt in bytes
        size_t rows = 0, values = 0;
    };
    std::vector<Segment> segments(Res& r);
    // The op that ends a step: LAT += dt V (a *_euler stream whose first argument is the latents; some models also
    // run that stream inside a block).
    static bool moves_latents(const Res& r, const std::string& stream, const std::vector<Arg>& args) {
        return stream.find("_euler") != std::string::npos && args.size() > 2 &&
               args[0].buf == r.sched.at("inputs").at("latents").get<std::string>();
    }
    void run_on_host(Res& r, const PhaseCallback& on_phase, bool profile, Timing& t);
    std::vector<float> model_sigmas(const Res& r, int steps, bool dense) const;
    std::vector<float> scheduled_sigmas(const Res& r, int steps) const;
    void capture(Res& r, int k);
    // A bucket's latents through the VAE of `vae`, tile by tile, into flex_rgb.
    void decode_tiles(Res& r, const PhaseCallback& on_phase, Timing& t);
    std::vector<uint8_t> read_rgb(Res& r);
    // The end of run() for a bucket: its latents to the image, the song or the video (engine_media.cpp).
    void decode_result(Res& r, const PhaseCallback& on_phase, Timing& t, std::unique_ptr<Res>& held);
    // A configuration's name (klein_pipeline.config_key) and its schedule file, or "".
    static std::string config_key(int size, bool edit) {
        return edit ? std::to_string(size) + "e" + std::to_string(size) : std::to_string(size);
    }
    std::string schedule_file(int size, bool edit) const {
        const char* map = edit ? "edits" : "resolutions";
        if (!bundle.contains(map) || !bundle.at(map).contains(std::to_string(size))) return {};
        return bundle.at(map).at(std::to_string(size)).get<std::string>();
    }
    void set_steps(Res& r, int steps);
    void write_steps(Buf& b, const std::vector<uint16_t>& words, const char* what);
    void init(std::shared_ptr<const ModelFiles> model_files, std::shared_ptr<const KernelStore> kernels,
              const flm_rt::device* device);
    static std::vector<Arg> op_args(const json& o);
    static Res& selected(Res* r);
    // A selection's runs in order, each with the step it runs as (-1: head or tail).
    static std::vector<std::pair<Op*, int>> op_order(Res& r, int steps, bool with_head = true);
    // Point a step set's runs at step k (only the arguments that move per step).
    void rebind(Res& r, std::vector<Op>& set, int k);
};

}  // namespace open_diffusion

// Diffusion engine: makes a model's images, songs or videos on the NPU by replaying its bundle's schedule. It runs
// FLUX.2 [klein] and the families of families.cpp; the parts of a model that run on the CPU (text encoders, some
// decoders, sampling other than the schedule's own Euler steps) are the engine's too. The code is engine.cpp and the
// engine_*.cpp beside it (engine_impl.hpp says what each holds).
//
// Adapted from OpenFlowLM-Next (https://github.com/Atomic-Germ/OpenFlowLM-Next), src/open_diffusion at commit
// 4fabaf3, MIT, Copyright (c) OpenFlowLM Community: see LICENSE in this folder. Changed here: the engine takes
// FastFlowLM's device, run() reports each phase and can be stopped between phases, one configuration is held at a
// time, any size runs in token buckets, and the PNG / JPEG encoding and the reference file decoding are left to the
// caller.
//
// The engine replays a bundle (OpenFlowLM-Next's utilities/dit-chain/export_bundle.py, and our exporters of each
// family): the schedule a planner made (kernels/open_kernels/*_pipeline.py) -- conditioning, text encoder, the
// denoising steps, VAE -- as XRT runs built once. Per image the host writes the prompt (its embedding rows, or the
// context of a CPU text encoder) and the noise, binds the heads that set the kernels' runtime parameters for the
// prompt's length and the image's size, and reads the result back.
//
// A configuration's kernel sets are devices of one full ELF (open_kernels/compose_elf.py), loaded as ONE hardware
// context. Where the schedule changes set, the engine first runs that set's configure-only kernel
// (main:cfg_<set>: register writes, 0.3-0.7 ms, where switching between six xclbin contexts cost ~2.1 ms). A set
// and the ops after it on that set go to the NPU as one xrt::runlist (a stretch). The context runs at high QoS
// priority and each stretch starts from a reset, so another process's context can take the NPU only between
// stretches and cannot leave ours half-configured (engine_impl.hpp, kPriority). The host blocks (XRT's wait sleeps)
// only at phase boundaries, when its window of stretches in flight is full, and on the last one.
//
// A configuration is a square size, an edit at one, or a token bucket, which runs an image of any grid up to its
// tokens. Its context, kernels and activations are made when it is selected and kept until another configuration
// is: select*() releases the others. The weights are loaded once (in low memory mode, when a run needs them). The
// step count is free up to kMaxSteps, except for a model distilled to a fixed grid: a step is the schedule's step
// template with its modulation and dt views moved on.
//
// Two parts: the model's files (bundle.json, the schedules and tables, in model.config or loose; the weights and the
// files of its CPU parts, in its folder or its component folders: ModelFiles, model_files.hpp) and a kernel set
// (diffusion_kernels.json and an ELF per square size, and / or flex_kernels.json and its token buckets), a folder or
// the family's set built into the library (kernel_store.hpp). They must
// carry the same layout hash: the packed weights and the schedule are only valid against the streams they were made
// for.
//
// Tokenizing is the caller's: the engine takes token ids.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "device_runtime.hpp"
#include "kernel_store.hpp"
#include "model_files.hpp"

namespace open_diffusion {

struct Timing {
    double total_s = 0;                                  // first start to last completion
    std::vector<std::pair<std::string, double>> phases;  // e.g. cond, text, encode, step0..stepN-1, vae
    std::vector<double> op_ms;                           // per op, with profile only
};

// Thrown by Engine::run when its phase callback stopped the image.
struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("The image was cancelled") {}
};

// Called as each phase of an image starts, nothing of the image is in flight then: phase is "cond", "text",
// "encode" (an edit's reference), "step", "pass" (a further evaluation of a step: a guided step's second pass, a
// sampler's second evaluation) or "vae"; for "step" and "pass", index is the step and count the number of steps; for
// a video's "vae", the decoder's progress in thousandths, reported repeatedly; else both are 0. Return false to stop
// the image, run() then throws Cancelled.
using PhaseCallback = std::function<bool(const std::string& phase, int index, int count)>;

// The manifest format of a kernel set of whole sizes (diffusion_kernels.json, export_dit_kernels.py's MANIFEST_FORMAT).
constexpr const char* kKernelsFormat = "oflm-open-diffusion-kernels-v2";

// The manifest format of a kernel set's token buckets (flex_kernels.json), which run an image of any size:
// the transformer is built per bucket of image tokens, the grid and the rows in use are set at run time.
constexpr const char* kFlexFormat = "tensorstack-flex-kernels-v1";
constexpr int kSizeStep = 64;        // a bucket's image is a multiple of this many pixels each way, unless its kernel set says (size_step)
constexpr int kMinPixels = 256;      // a bucket's image has this many pixels or more each way
constexpr int kTilePixels = 512;     // the square configuration whose VAE decodes a bucket's image, in tiles
constexpr int kTileOverlap = 8;      // tokens two neighbouring tiles share, or more
constexpr float kTileRamp = 128.f;   // pixels over which a tile fades into its neighbour

// Whether the store holds a complete kernel set of this format and layout; *why says why not.
bool kernels_usable(const KernelStore& kernels, const std::string& layout, std::string* why);

// Whether <model folder>/open_kernels may be used: environment variable STRIXFLOW_LOCAL_KERNELS is set, not empty and
// not "0" (a kernel set under test; a downloaded model folder does not choose the code the NPU runs).
bool local_kernels_allowed();

// The model's kernel set: the folder kernels_dir (UTF-8) if given (used as named, the engine then refuses it if wrong),
// else <model folder>/open_kernels if local_kernels_allowed() and usable, else the set built into the library for the
// bundle's family if usable. Null when none is; *report then says, for each place tried, why its set cannot be used.
std::shared_ptr<const KernelStore> find_kernels(const ModelFiles& model, const std::string& kernels_dir,
                                                std::string* report);

class Engine {
public:
    static constexpr int kMaxSteps = 50;

    // model: the model's files (its folder, model.config or loose, and its component folders); kernels: its kernel
    // set (find_kernels). dev: the device to open the contexts on; null opens device 0. Nothing is selected yet.
    // low_memory: nothing is loaded yet either; a part of the model (its text encoder, its weights and
    // configurations, its decoder) is loaded when a run comes to it and let go of when the run is past it, the rest
    // by release().
    Engine(std::shared_ptr<const ModelFiles> model, std::shared_ptr<const KernelStore> kernels,
           const flm_rt::device* dev = nullptr, bool low_memory = false);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    std::vector<int> sizes() const;          // the bundle's resolutions, ascending
    std::vector<int> edit_sizes() const;     // the sizes it can edit at, ascending (maybe none)
    int default_steps() const;               // the bundle's step count
    int max_steps() const;                   // kMaxSteps, or the grid's steps of a model distilled to a fixed grid
    // Why the model cannot run `steps` denoising steps (0: default_steps()), or "" when it can. Every selection
    // throws this reason; a caller can ask before it takes the NPU.
    std::string steps_problem(int steps) const;
    // How the next selection is sampled: the guidance scale (0: default_guidance(), up to 1: none), the sampler and the
    // scheduler (sampling.hpp). Set before select*(), which makes the steps of it. With guidance() above 1 every
    // step runs twice: condition(1) makes the calls that follow (encode_text, set_text, set_tokens) the negative
    // prompt's, condition(0) the prompt's, and both are needed before run().
    // Anything but the model's own sampling, or a start image, updates the latents on the host (Impl::run_on_host).
    struct Sampling {
        float guidance = 0.f;
        int sampler = 0, scheduler = 0;
    };
    void set_sampling(const Sampling& sampling);
    std::string sampling_problem(const Sampling& sampling) const;   // "" when the model can be sampled that way
    float default_guidance() const;          // the bundle's, 1 for a distilled model
    std::string default_negative() const;    // the bundle's negative prompt when the caller gives none
    float guidance() const;                  // the one set_sampling chose
    void condition(int pass);
    bool guides() const;                     // whether it can be guided: a song model needs its empty condition
    bool fixed_grid() const;                 // distilled to a fixed step grid: no other step count or scheduler
    // Make size x size at `steps` denoising steps (0: default_steps()) the current image;
    // edit: an edit of a size x size reference (set_reference). The first selection of a
    // configuration allocates its activations; an unknown size or a step count outside
    // 1..kMaxSteps throws, naming what is supported.
    void select(int size, int steps = 0, bool edit = false);
    // Whether the kernel set has token buckets, and the most image tokens (width / token_px x height / token_px) an
    // image has: the largest bucket's, or less where the kernel set says so (flex_kernels.json "image_tokens": klein's
    // larger buckets hold an edit's references, not a larger image).
    bool flexible() const;
    int size_step() const;          // the pixels a bucket's image is a multiple of each way
    int max_image_tokens() const;
    int max_bucket_rows() const;    // the largest bucket's rows: an image's tokens and its references'
    // The most image tokens an edit with `refs` references runs: its references take as many each, in the bucket
    // (klein) or in an edit configuration's reference rows (FLUX.3, Ideogram 4.6).
    int max_edit_tokens(int refs) const;
    int token_px() const;           // an image token's side in pixels: 16, MiniMax-H3's 32
    // Why the model cannot make an image of width x height (refs 0) or edit one from `refs` references of that size,
    // or "" when it can: a square size of whole kernels (sizes(), edit_sizes(), one reference at most), else a size of
    // the token buckets. The one size rule: select_size throws it, a caller can ask before it takes the NPU.
    std::string size_problem(int width, int height, int refs) const;
    // Make width x height the current image: multiples of size_step(), kMinPixels or more each way, of up to
    // max_image_tokens(); refs: the references of an edit (set_reference). The transformer runs in the smallest bucket
    // that holds it (with its references) and the VAE decodes it in overlapping tiles (MiniMax-H3: its CPU decoder).
    void select_size(int width, int height, int steps = 0, int refs = 0);
    // An audio model (ACE-Step): a song of `seconds` (25 latent frames a second, two to a token), up to
    // audio_max_seconds(); its caption's and lyrics' ids go to set_text (the lyrics as second_ids), its noise is
    // image_tokens() x latent values; after run(), audio() holds the samples (audio_channels() interleaved at
    // audio_sample_rate()).
    bool is_audio() const;
    int audio_sample_rate() const;
    int audio_channels() const;
    float audio_max_seconds() const;
    void select_audio(float seconds, int steps = 0);
    const std::vector<float>& audio() const;
    // The floats audio() holds for a song of `seconds`.
    size_t audio_floats(float seconds) const;
    // The same by latent frames: a song's frames (seconds x 25, rounded up), the floats of a song of `frames`, and
    // select_audio for them (a song made from audio has its source's frames, which a length in seconds rounds).
    int audio_frames(float seconds) const;
    size_t audio_frame_floats(int frames) const;
    void select_audio_frames(int frames, int steps = 0);
    // A song from audio (ACE-Step's tasks; what each gives the model is in engine_media.cpp). Repaint: the source is
    // kept but for the window and the frames past its end, which are made anew. Cover: the source's semantic tokens
    // lead the whole song. The base model's (audio_base_tasks): Extract, a track of the source made from all of it;
    // Lego, a track made in the window over the whole source as its context; Complete, the source with tracks added
    // (or, without a source, a song).
    enum class AudioTask { Text, Repaint, Cover, Extract, Lego, Complete };
    // Whether the model has its audio encoder (repaint, reference audio: bundle.json "vae_audio_encoder") and its
    // audio tokenizer too (cover: "audio_codes").
    bool audio_encodes() const;
    bool audio_covers() const;
    // Whether the model was trained for the base model's tasks (extract, lego, complete: bundle.json "audio_tasks").
    bool audio_base_tasks() const;
    // The latent frames of `samples` samples a channel of source audio (1920 samples a frame, the rest is cut).
    int audio_source_frames(size_t samples) const;
    // Stable Audio 3 (a model of one GGUF file: sa3_pack.hpp): a song's length is also its condition. set_audio_seconds
    // before set_audio_source, encode_text and select_audio_frames; audio_frames(seconds) are then the frames it makes
    // (the seconds' and the pipeline's 6 s of headroom, up to its 120 s), audio_samples(seconds) the samples a channel
    // the song is cut to. AudioTask::Cover is its init audio: the source's latents noised to set_audio_strength's level
    // and the steps from there; AudioTask::Repaint its inpaint (the window made anew, the rest a condition).
    bool audio_seconds() const;
    // MOSS-SoundEffect v2 (a model of one GGUF file: mosssfx_pack.hpp): its steps always make the trained 30 s canvas
    // (audio_frames() of any seconds); set_audio_seconds before the run says how much of it the decoder makes,
    // audio_samples(seconds) the samples (mono). Its prompt's context: set_text with the prompt's ids (no ids: the
    // empty prompt).
    bool sound_effects() const;
    void set_audio_seconds(float seconds);
    size_t audio_samples(float seconds) const;
    void set_audio_strength(float strength);
    // The source of the next songs: audio [samples, audio_channels()] float32 interleaved at audio_sample_rate(),
    // for a song of `frames` (select_audio_frames; a cover's are the source's). Repaint: the window [start, end)
    // seconds, end <= 0 for the song's end; frames past the source are always made anew, so start = the source's
    // length extends it. null audio or AudioTask::Text: no source. Runs the encoder on the CPU and needs nothing of
    // the NPU: call it before the NPU is taken. The last source's latents are kept.
    void set_audio_source(const float* audio, size_t samples, AudioTask task, float start, float end, int frames);
    // The reference whose timbre the next songs take (the same layout; null: none). As the pipeline: tiled to 30 s
    // if shorter, then 10 s from its start, 10 s from a third in and its last 10 s, through the encoder and the
    // model's timbre encoder. Before the NPU is taken, and before set_text.
    void set_audio_reference(const float* audio, size_t samples);
    // bundle.json's "text" entry: templates, end and empty ids of the CPU text path.
    const nlohmann::json& text_entry() const;
    // A video model (LTX-2.5, MiniMax-H3-Video): `frames` = video_first_frames() + video_frame_step() k frames of
    // width x height (multiples of token_px()), timed at frame_rate (0: video_frame_rate()); its latent tokens
    // video_latent_frames(frames) x (height / token_px()) x (width / token_px()) run in the smallest bucket that
    // holds them, up to max_image_tokens(). Its prompt's ids go to set_text, its noise is image_tokens() x latent
    // values; after run(), video() holds the frames: frames x height x width x 3, RGB8.
    bool is_video() const;
    int video_first_frames() const;
    int video_frame_step() const;
    float video_frame_rate() const;
    int video_latent_frames(int frames) const;   // 0: not a frame count of the model
    int video_tokens(int width, int height, int frames) const;
    // Why the model cannot make `frames` frames of width x height, or "" when it can (select_video throws it).
    std::string video_problem(int width, int height, int frames) const;
    void select_video(int width, int height, int frames, float frame_rate = 0.f, int steps = 0);
    const std::vector<uint8_t>& video() const;
    // A video's sound (MiniMax-H3-Video whose folder has its audio decoder, bundle.json "vae_audio" of kind
    // "bigvgan"): its sample rate and channels, the samples a channel of a video of `frames` frames (its audio
    // latents, round(frames x 40 / 24), times the decoder's hop), and after run() the video's sound: those samples,
    // the channels interleaved, float32 in [-1, 1]. Empty without sound and before the run.
    bool video_has_audio() const;
    int video_audio_rate() const;
    int video_audio_channels() const;
    size_t video_audio_samples(int frames) const;
    const std::vector<float>& video_audio() const;
    // The image the model is heading for, as latents (image tokens x latent channels), from the second step on:
    // call it from the phase callback. False before that.
    bool denoised(std::vector<float>& out) const;
    // Merge LoRA files into the transformer's weights, each at its strength; an empty list takes them out again.
    // The weights of the last call are read from the model again first, so the call replaces what was merged.
    // Returns the pairs merged, *skipped the modules of the files that have no place in the model.
    int set_loras(const std::vector<std::pair<std::string, float>>& files, int* skipped = nullptr);
    // denoised() as a picture, two pixels per image token each way: [h, w, 3] RGB8.
    bool preview(std::vector<uint8_t>& rgb, int& w, int& h) const;
    int width() const;              // the current selection's, in pixels
    int height() const;

    int size() const;               // the current square size; 0 before select() and for a bucket (select_size)
    bool editing() const;           // whether the current selection is an edit
    // The selection is an edit whose text pass is built from the prompt's ids alone (Qwen-Image 2.1: set_tokens puts
    // them in the edit's template, after the pictures' vision rows); the caller tokenizes the prompt without the
    // model's prefix and suffix.
    bool edit_prompt_alone() const;
    int steps() const;
    int image_tokens() const;       // the current selection's tokens (grid_w x grid_h; a video's latent frames stacked)
    int latent_channels() const;    // a latent row's width in the schedule (klein: 128)
    int max_tokens() const;         // the prompt's most tokens (bundle.json "max_tokens", else its context rows)
    int pad_id() const;
    const std::string& prompt_template() const;   // "{prompt}" marks the user text

    // For the current selection:
    // ids: the chat-templated prompt's tokens, unpadded, 1..max_tokens(); padded here.
    void set_tokens(const std::vector<int64_t>& ids);
    // A model that reads its prompt through its own text encoder on the CPU (Anima, MOSS-Image, Ideogram, MiniMax-H3 /
    // H3-Video, LTX-2.5, ACE-Step)
    // takes the prompt's ids of each of its tokenizers instead ("qwen", and "t5" when reads_t5(): Anima): tokenized
    // from text_template(which), with text_eos(which) appended when it is not -1. The context is made here, and kept
    // while the ids stay the same (encode_text). text_trim(): whether the pipeline's template
    // strips the text's surrounding white space (MOSS-Image's jinja |trim; Ideogram's does not).
    bool reads_text() const;
    bool reads_t5() const;
    bool text_trim() const;
    // The CPU part of set_text for a model that reads_text(): the context of the ids (set_text's), kept for set_text
    // and for the next run of the same prompt, per condition. It uses no NPU and no selection, so a caller runs it
    // before taking the NPU; in low memory mode it must, the weights are not loaded then. Nothing for a model whose
    // text encoder is the NPU's.
    void encode_text(const std::vector<int32_t>& ids, const std::vector<int32_t>& second_ids = {});
    // Low memory mode: let go of everything a run loaded (after its result is read); the next run loads it again,
    // and no selection is current. Nothing otherwise.
    bool low_memory() const;
    void release();
    // A model whose prompt is a fixed prefix, the user's text and fixed suffix tokens (Krea 2): the prefix is
    // tokenized together with the text, the suffix ids are appended after the text is cut to fit. edit: the request has
    // references (Ideogram 4.6's edits end the prompt with the user turn: the bundle's edit_suffix_ids).
    std::string prompt_prefix() const;
    std::vector<int> prompt_suffix_ids(bool edit) const;
    std::string text_template(const std::string& which) const;
    int text_eos(const std::string& which) const;
    void set_text(const std::vector<int32_t>& ids, const std::vector<int32_t>& second_ids);
    // The initial latents in seeded_noise()'s layout, bf16 bits: image_tokens() x the schedule's latent values
    // (MiniMax-H3-Video: then its audio rows).
    void set_noise(const std::vector<uint16_t>& bf16_bits);
    // Image to image: the latents set_noise wrote become the start image's (image_tokens() x latent values, sigma 0)
    // noised to the step `strength` starts at; the steps before it are not run. After set_noise().
    void set_start(const std::vector<float>& latents, float strength);
    // Whether the model has a VAE encoder for a start image, and the latents set_start takes of one (width x height
    // of the current selection); whether it edits (set_reference).
    bool encodes() const;
    std::vector<float> encode_image(const uint8_t* rgb, int width, int height);
    // Inpainting, after set_start(): mask ([height][width] bytes, of the selection's size) is where the picture is
    // made anew (255) and where the start image stays (0); between them both are mixed. Every step puts the start
    // image back at that step's noise where the mask keeps it.
    void set_mask(const uint8_t* mask, int width, int height);
    bool edits() const;
    // An edit's references, RGB8: size x size x 3 for a square size; for a bucket, width x height x 3 each, one after
    // the other.
    void set_reference(const uint8_t* rgb, size_t bytes);
    // bf16 bits of N(0, 1) samples from a seed (the engine's own generator).
    std::vector<uint16_t> seeded_noise(uint64_t seed) const;

    // Every op in order. on_phase: see PhaseCallback. profile: a blocking wait after each op (per-op times;
    // every op is then its own stretch, so each op's time includes a configure, 0.3-0.7 ms).
    Timing run(const PhaseCallback& on_phase = nullptr, bool profile = false);
    // The image, [height, width, 3] RGB8.
    std::vector<uint8_t> rgb();
    // Per-op description for a profile: (kernel set, stream, phase).
    std::vector<std::tuple<std::string, std::string, std::string>> ops() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace open_diffusion

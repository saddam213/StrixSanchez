// Diffusion engine: the public API (the select* methods, what they check, run()). See engine_impl.hpp for the other
// files, engine.hpp for where the code comes from (OpenFlowLM-Next's src/open_diffusion/engine.cpp, MIT) and what was
// changed.
#include "engine_impl.hpp"
#include "h3v.hpp"
#include "sampling.hpp"

namespace open_diffusion {

Engine::Engine(std::shared_ptr<const ModelFiles> model, std::shared_ptr<const KernelStore> kernels,
               const flm_rt::device* dev, bool low_memory)
    : impl_(std::make_unique<Impl>()) {
    impl_->low_memory = low_memory;
    impl_->debug = DebugOptions::from_environment();
    impl_->init(std::move(model), std::move(kernels), dev);
}

bool Engine::low_memory() const { return impl_->low_memory; }

void Engine::release() {
    if (!impl_->low_memory) return;
    impl_->release_npu();
    impl_->release_parts();
}

Engine::~Engine() = default;

std::vector<int> Engine::sizes() const {
    std::vector<int> out;
    if (impl_->bundle.contains("resolutions"))
        for (auto& [r, _] : impl_->bundle.at("resolutions").items()) out.push_back(std::stoi(r));
    std::sort(out.begin(), out.end());
    return out;
}

int Engine::default_steps() const { return impl_->default_steps; }

int Engine::max_steps() const {
    // a model distilled to a fixed grid (MiniMax-H3, LTX-2.5) runs that grid's steps only
    const Impl& m = *impl_;
    return m.fixed_grid() ? m.bundle.at("scheduler").at("steps").get<int>() : kMaxSteps;
}

std::string Engine::steps_problem(int steps) const {
    if (steps == 0) return "";
    if (impl_->fixed_grid())
        return steps == max_steps() ? "" : "The model runs " + std::to_string(max_steps()) + " steps only";
    if (steps < 1 || steps > kMaxSteps)
        return "Unsupported step count " + std::to_string(steps) + " (1 to " + std::to_string(kMaxSteps) +
               ", or 0 for the model's own)";
    return "";
}

namespace {
// The steps a selection runs: `steps`, 0 the bundle's own. Throws steps_problem()'s reason for a count it cannot run.
int checked_steps(const Engine& engine, int steps) {
    const std::string problem = engine.steps_problem(steps);
    if (!problem.empty()) throw std::runtime_error(problem);
    return steps == 0 ? engine.default_steps() : steps;
}
} // namespace

bool Engine::fixed_grid() const { return impl_->fixed_grid(); }

float Engine::guidance() const { return impl_->guidance; }

float Engine::default_guidance() const {
    const json& b = impl_->bundle;
    return b.contains("scheduler") ? b.at("scheduler").value("guidance", 1.f) : 1.f;
}

std::string Engine::default_negative() const {
    const json& b = impl_->bundle;
    return b.contains("scheduler") ? b.at("scheduler").value("negative", std::string()) : std::string();
}

std::string Engine::sampling_problem(const Sampling& s) const {
    if (!(s.guidance >= 0.f) || s.guidance > 100.f) return "Unsupported guidance " + std::to_string(s.guidance) + " (0 to 100)";
    // the guidance the request runs with: 0 is the model's default, which a bundle may set above 1 too
    if ((s.guidance == 0.f ? default_guidance() : s.guidance) > 1.f && !guides())
        return "The model has no empty condition: no guidance";
    if (s.sampler < 0 || s.sampler >= sampling::kSamplers) return "Unknown sampler " + std::to_string(s.sampler);
    if (s.scheduler < 0 || s.scheduler >= sampling::kSchedulers) return "Unknown scheduler " + std::to_string(s.scheduler);
    if (s.scheduler != sampling::kDefaultScheduler && fixed_grid())
        return "The model runs its own " + std::to_string(max_steps()) + " steps only, no other scheduler";
    // its modulation exists at its grid's sigmas only: one evaluation a step, at those
    if (sampling::multi_eval(s.sampler) && fixed_grid())
        return "The model runs its own " + std::to_string(max_steps()) +
               " sigmas only: no sampler that evaluates the model between them (Heun, DPM2, DPM++ 2S a, Res 2S)";
    return "";
}

bool Engine::guides() const { return !impl_->audio || impl_->sfx || !impl_->null_condition.empty(); }

void Engine::set_sampling(const Sampling& s) {
    const std::string problem = sampling_problem(s);
    if (!problem.empty()) throw std::runtime_error(problem);
    impl_->sampling = s;
    // Stable Audio 3's own sampler is stable-audio-tools' ping-pong: the denoised latents renoised to the next sigma
    // (sampling.hpp's LCM, on the host)
    if (impl_->sa3 && s.sampler == sampling::kDefaultSampler) impl_->sampling.sampler = sampling::kLcm;
    // up to 1 is no guidance: one pass a step
    impl_->guidance = std::max(1.f, s.guidance == 0.f ? default_guidance() : s.guidance);
}

void Engine::condition(int pass) { impl_->use_prompt(pass); }

bool Engine::encodes() const { return impl_->bundle.contains("vae_encoder"); }

bool Engine::edits() const { return impl_->has_edit_configs() || !edit_sizes().empty(); }

std::vector<int> Engine::edit_sizes() const {
    std::vector<int> out;
    if (impl_->bundle.contains("edits"))
        for (auto& [r, _] : impl_->bundle.at("edits").items()) out.push_back(std::stoi(r));
    std::sort(out.begin(), out.end());
    return out;
}

void Engine::select(int size, int steps, bool edit) {
    Impl& m = *impl_;
    if (m.schedule_file(size, edit).empty()) {
        std::string have;
        for (int r : edit ? edit_sizes() : sizes()) have += (have.empty() ? "" : ", ") + std::to_string(r);
        if (edit)
            throw std::runtime_error("edits are not supported at " + std::to_string(size) + " (supported: " +
                                     (have.empty() ? std::string("none in this model") : have) +
                                     "; the output is the reference's size)");
        throw std::runtime_error("unsupported size " + std::to_string(size) + " (supported: " + have + ")");
    }
    steps = checked_steps(*this, steps);
    if (steps != m.default_steps && m.default_steps < 2)
        throw std::runtime_error("this bundle has a single step; no other count can be derived from it");
    // One configuration at a time: its context and activations are 2.4 GiB (512) to 9.9 GiB (an edit
    // at 1024) beside the weights, and a caller that changes size seldom goes straight back.
    if (m.res.find(Impl::config_key(size, edit)) == m.res.end()) {
        m.cur = nullptr;
        m.vae = nullptr;
        m.res.clear();
    }
    Impl::Res& r = m.load_res(size, edit);
    m.use_pass(r, 0);
    m.start.clear();
    m.repaint.clear();
    m.first_step = 0;
    m.set_steps(r, steps);
    m.cur = &r;
    m.cur_steps = steps;
}

bool Engine::flexible() const { return !impl_->flex.is_null(); }

int Engine::size_step() const { return flexible() ? impl_->flex.value("size_step", kSizeStep) : kSizeStep; }

int Engine::token_px() const { return impl_->token_px; }

int Engine::max_edit_tokens(int refs) const {
    const Impl& m = *impl_;
    if (!m.has_edit_configs()) return std::min(max_image_tokens(), max_bucket_rows() / (1 + std::max(refs, 1)));
    int most = 0;
    if (refs > m.edit_max_refs()) return 0;
    for (auto& [k, _] : m.flex.at("edits").items()) {
        const int scale = m.edit_ref_scale(k);
        most = std::max(most, std::min(m.edit_image_rows(k), m.edit_ref_rows(k) * scale * scale / std::max(refs, 1)));
    }
    return std::min(most, max_image_tokens());
}

int Engine::max_image_tokens() const {
    // a video model whose buckets count more rows than its video's (MiniMax-H3-Video's text and audio rows) says how
    // many video tokens it holds
    const json& b = impl_->bundle;
    if (b.contains("video") && b.at("video").contains("max_video_tokens"))
        return b.at("video").at("max_video_tokens").get<int>();
    // a kernel set whose buckets go past an image's size (klein's larger ones hold an edit's references) says how
    // many tokens an image has at most
    const int rows = max_bucket_rows();
    return impl_->flex.is_null() || !impl_->flex.contains("image_tokens")
               ? rows : std::min(rows, impl_->flex.at("image_tokens").get<int>());
}

int Engine::max_bucket_rows() const {
    int most = 0;
    if (flexible())
        for (auto& [k, _] : impl_->flex.at("buckets").items()) most = std::max(most, std::stoi(k));
    return most;
}

std::string Engine::size_problem(int width, int height, int refs) const {
    const Impl& m = *impl_;
    if (refs < 0) return "Unsupported reference count " + std::to_string(refs);
    const bool edit = refs > 0;
    // an edit whose weights the folder has not (an optional weight file, engine_bundle.cpp drop_absent_features)
    if (edit && m.absent_features.count("edit"))
        return "The model's folder has no " + m.absent_features.at("edit") +
               ": it does not edit images from reference images";
    if (edit && m.features_off.count("edit"))
        return "The model does not edit images from reference images: " + m.features_off.at("edit");
    const std::vector<int> squares = edit ? edit_sizes() : sizes();
    // a square size of whole kernels, with one reference at most
    if (refs <= 1 && width == height && std::find(squares.begin(), squares.end(), width) != squares.end()) return "";
    const std::string size = std::to_string(width) + " x " + std::to_string(height);
    if (!flexible()) {
        std::string have;
        for (int s : squares) have += (have.empty() ? "" : ", ") + std::to_string(s);
        return "Unsupported size " + size + " (square: " + (have.empty() ? std::string("none") : have) + ")";
    }
    const int step = size_step();
    if (width < kMinPixels || height < kMinPixels || width % step != 0 || height % step != 0)
        return "Unsupported size " + size + " (multiples of " + std::to_string(step) + ", " + std::to_string(kMinPixels) +
               " or more)";
    // an edit runs in an edit configuration (FLUX.3, Ideogram 4.6), or in the image's bucket with the references
    // encoded by the VAE of the square edit configuration (klein)
    const bool configs = edit && m.has_edit_configs();
    if (edit && !configs && (m.buckets_only || m.schedule_file(kTilePixels, true).empty()))
        return "The model does not edit images from reference images";
    if (configs && refs > m.edit_max_refs())
        return "The model edits from " + std::to_string(m.edit_max_refs()) + " reference image(s) at most";
    // in tokens, in 64 bits: no side is large enough to wrap them
    const int64_t px = m.token_px, w = width / px, h = height / px, tokens = w * h;
    const auto too_large = [&](int64_t most) {
        return "Unsupported size " + size +
               (edit ? " with " + std::to_string(refs) + (refs == 1 ? " reference image" : " reference images") : "") +
               ": more than " + std::to_string(most * px * px) + " pixels";
    };
    const int64_t most = configs || edit ? max_edit_tokens(refs) : max_image_tokens();
    if (w > m.flex.value("grid_max", 0))
        return "Unsupported size " + size + ": wider than " + std::to_string(m.flex.value("grid_max", 0) * px) + " pixels";
    if (tokens > max_image_tokens()) return too_large(most);
    if (configs) return m.smallest_edit_config(static_cast<int>(w), static_cast<int>(h), refs) == 0 ? too_large(most) : "";
    const int64_t rows = tokens * (1 + static_cast<int64_t>(refs));
    return rows > std::numeric_limits<int>::max() || m.smallest_bucket(static_cast<int>(rows)) == 0 ? too_large(most) : "";
}

void Engine::select_size(int width, int height, int steps, int refs) {
    Impl& m = *impl_;
    // the size rule callers ask with (size_problem); the canvas below is checked again as it is run
    const std::string problem = size_problem(width, height, refs);
    if (!problem.empty()) throw std::runtime_error(problem);
    if (!flexible())
        throw std::runtime_error("the kernel set has no token buckets: only its square sizes run");
    if (width < kMinPixels || height < kMinPixels || width % size_step() || height % size_step())
        throw std::runtime_error("unsupported size " + std::to_string(width) + " x " + std::to_string(height) +
                                 " (multiples of " + std::to_string(size_step()) + ", " +
                                 std::to_string(kMinPixels) + " or more)");
    const bool edit = refs > 0;
    // MiniMax-H3 makes a smaller image on a larger canvas (sides floor(side scale / step) step), then resizes it
    // (LANCZOS) to the size asked for. MiniMax's pipeline makes every image on 4 MP or more (bundle.json "canvas"
    // min_generation_area), which costs 3.5 times the steps of 1 MP; here the canvas is the smallest bucket's, which
    // a smaller image runs in anyway, and STRIXFLOW_CANVAS_AREA (pixels) asks for another, STRIXFLOW_NO_CANVAS for none
    m.out_w = m.out_h = 0;
    if (m.bundle.contains("canvas") && !m.debug.no_canvas) {
        const json& cv = m.bundle.at("canvas");
        double area = std::min(cv.value("min_generation_area", 0.0),
                               static_cast<double>(m.smallest_bucket(0)) * m.token_px * m.token_px);
        if (m.debug.canvas_area) area = std::atof(m.debug.canvas_area->c_str());
        const double scale = std::max(1.0, std::sqrt(area / (static_cast<double>(width) * height)));
        const int step = cv.value("size_step", size_step());
        const int canvas_w = static_cast<int>(std::floor(width * scale / step)) * step;
        const int canvas_h = static_cast<int>(std::floor(height * scale / step)) * step;
        if (canvas_w > width || canvas_h > height) {
            m.out_w = width;
            m.out_h = height;
            width = std::max(width, canvas_w);
            height = std::max(height, canvas_h);
        }
    }
    const int w = width / m.token_px, h = height / m.token_px, tokens = w * h, rows = tokens * (1 + refs);
    if (edit && m.has_edit_configs()) {
        // the references have blocks and rows of their own: an edit configuration, not a bucket
        if (refs > m.edit_max_refs())
            throw std::runtime_error("the model edits from " + std::to_string(m.edit_max_refs()) +
                                     " reference image(s) at most");
        const int cfg = m.smallest_edit_config(w, h, refs);
        if (cfg == 0 || w > m.flex.value("grid_max", 0)) {
            const int most = max_edit_tokens(refs);
            throw std::runtime_error("unsupported size " + std::to_string(width) + " x " + std::to_string(height) +
                                     " with " + std::to_string(refs) + " reference image(s): " +
                                     std::to_string(tokens) + " image tokens, edits run up to " + std::to_string(most));
        }
        steps = checked_steps(*this, steps);
        m.load_edit();
        m.keep_only(Impl::edit_key(cfg), Impl::config_key(kTilePixels, false));
        m.vae = &m.load_res(kTilePixels, false);
        m.ref_rgb.clear();
        m.enter_bucket(cfg, w, h, refs, steps, true);
        return;
    }
    if (edit && (m.buckets_only || m.schedule_file(kTilePixels, true).empty()))
        throw std::runtime_error("the model has no VAE encoder for edits");
    const int bucket = m.smallest_bucket(rows);
    if (bucket == 0 || w > m.flex.value("grid_max", 0))
        throw std::runtime_error("unsupported size " + std::to_string(width) + " x " + std::to_string(height) +
                                 (edit ? " with " + std::to_string(refs) + " reference image(s): " : ": ") +
                                 std::to_string(tokens) + " image tokens, the kernel set runs up to " +
                                 std::to_string(edit ? max_edit_tokens(refs) : max_image_tokens()));
    steps = checked_steps(*this, steps);
    // the bucket and the configuration whose VAE decodes it, nothing else (MiniMax-H3 decodes on the CPU)
    m.keep_only(Impl::bucket_key(bucket), m.parts.h3_vae ? "" : Impl::config_key(kTilePixels, edit));
    m.vae = m.parts.h3_vae ? nullptr : &m.load_res(kTilePixels, edit);
    m.ref_rgb.clear();
    m.enter_bucket(bucket, w, h, refs, steps);
}

int Engine::Impl::smallest_bucket(int rows) const {
    int bucket = 0;
    for (auto& [k, _] : flex.at("buckets").items()) {
        const int b = std::stoi(k);
        if (b >= rows && (bucket == 0 || b < bucket)) bucket = b;
    }
    return bucket;
}

void Engine::Impl::keep_only(const std::string& key, const std::string& keep) {
    for (auto it = res.begin(); it != res.end();) {
        if (it->first == key || (!keep.empty() && it->first == keep)) { ++it; continue; }
        if (cur == it->second.get()) cur = nullptr;
        if (vae == it->second.get()) vae = nullptr;
        it = res.erase(it);
    }
}

int Engine::Impl::smallest_edit_config(int grid_w, int grid_h, int refs) const {
    int cfg = 0;
    for (auto& [k, _] : flex.at("edits").items()) {
        const int n = std::stoi(k), scale = edit_ref_scale(k);
        const int ref_tokens = (grid_w / scale) * (grid_h / scale);
        if (edit_image_rows(k) >= grid_w * grid_h && ref_tokens > 0 && edit_ref_rows(k) >= ref_tokens * refs &&
            (cfg == 0 || n < cfg))
            cfg = n;
    }
    return cfg;
}

Engine::Impl::Res& Engine::Impl::enter_bucket(int bucket, int grid_w, int grid_h, int refs, int steps, bool edit_cfg) {
    Res& r = load_res(0, edit_cfg, bucket);
    const Probe probe("steps");
    r.grid_w = grid_w;
    r.grid_h = grid_h;
    r.edit = refs > 0;
    r.refs = refs;
    r.ref_scale = edit_cfg ? edit_ref_scale(std::to_string(bucket)) : 1;
    use_pass(r, 0);
    start.clear();
    repaint.clear();
    first_step = 0;
    set_steps(r, steps);
    cur = &r;
    cur_steps = steps;
    return r;
}

bool Engine::is_audio() const { return impl_->audio; }

float Engine::audio_max_seconds() const {
    const Impl& m = *impl_;
    if (!m.audio) return 0.f;
    const json& a = m.bundle.at("audio");
    if (m.sfx) return a.at("max_seconds").get<float>();
    // Stable Audio 3: the training's longest song (sample_size), whose frames the largest bucket holds
    if (m.sa3)
        return static_cast<float>(std::min(a.at("max_frames").get<int>(), max_image_tokens() - a.at("memory_tokens").get<int>()) *
                                  a.at("hop").get<int>()) / a.at("sample_rate").get<float>();
    return static_cast<float>(max_image_tokens()) * a.at("frames_per_token").get<float>() /
           a.at("latents_per_second").get<float>();
}

void Engine::select_audio(float seconds, int steps) {
    if (!impl_->audio) throw std::runtime_error("the model makes images (select_size)");
    select_audio_frames(audio_frames(seconds), steps);
}

void Engine::select_audio_frames(int frames, int steps) {
    Impl& m = *impl_;
    if (!m.audio) throw std::runtime_error("the model makes images (select_size)");
    const json& a = m.bundle.at("audio");
    if (m.sfx) {
        // MOSS-SoundEffect v2: the canvas's frames, a frame a row, in its one bucket
        const int canvas = a.at("frames").get<int>();
        if (frames != canvas) throw std::runtime_error("MOSS-SoundEffect v2 makes its " + std::to_string(canvas) + " frames");
        const int bucket = m.smallest_bucket(frames);
        if (bucket == 0) throw std::runtime_error("no bucket holds the canvas's frames");
        steps = checked_steps(*this, steps);
        m.keep_only(Impl::bucket_key(bucket));
        m.vae = nullptr;
        m.audio_frames = frames;
        m.enter_bucket(bucket, frames, 1, 0, steps);
        return;
    }
    if (m.sa3) {
        // Stable Audio 3: a frame a row, then the bucket's padding rows and its 64 memory tokens; the seconds' global
        // vector before the steps' modulation is made (enter_bucket)
        const int rows = frames + a.at("memory_tokens").get<int>();
        const int bucket = frames < 1 || frames > a.at("max_frames").get<int>() ? 0 : m.smallest_bucket(rows);
        if (bucket == 0)
            throw std::runtime_error("unsupported duration: " + std::to_string(frames) + " latent frames (up to " +
                                     std::to_string(audio_max_seconds()) + " s)");
        steps = checked_steps(*this, steps);
        m.write_sa3_global();
        m.keep_only(Impl::bucket_key(bucket));
        m.vae = nullptr;
        m.audio_frames = frames;
        m.enter_bucket(bucket, frames, 1, 0, steps);
        return;
    }
    // the frames go two to a token
    const int per = a.at("frames_per_token").get<int>(), tokens = (frames + per - 1) / per;
    const float seconds = static_cast<float>(frames) / a.at("latents_per_second").get<float>();
    if (frames < per || tokens > max_image_tokens())
        throw std::runtime_error("unsupported duration " + std::to_string(seconds) + " s (up to " +
                                 std::to_string(audio_max_seconds()) + " s)");
    const int bucket = m.smallest_bucket(tokens);
    if (bucket == 0) throw std::runtime_error("no bucket holds " + std::to_string(tokens) + " tokens");
    steps = checked_steps(*this, steps);
    m.keep_only(Impl::bucket_key(bucket));
    m.vae = nullptr;
    m.audio_frames = frames;
    m.enter_bucket(bucket, tokens, 1, 0, steps);
}

const std::vector<float>& Engine::audio() const { return impl_->audio_out; }

bool Engine::is_video() const { return impl_->video; }

int Engine::video_frame_step() const {
    const Impl& m = *impl_;
    return m.video ? m.bundle.at("video").value("frame_step", 8) : 0;
}

int Engine::video_first_frames() const {
    const Impl& m = *impl_;
    return m.video ? m.bundle.at("video").value("first_frames", 1) : 0;
}

float Engine::video_frame_rate() const {
    const Impl& m = *impl_;
    return m.video ? m.bundle.at("video").value("frame_rate", 24.f) : 0.f;
}

int Engine::video_latent_frames(int frames) const {
    // the VAE's frame rule (bundle.json "video"): first_frames + frame_step k frames are latent_first + latent_step k
    // latent frames (LTX-2.5: 1 + 8 k -> 1 + k; MiniMax-H3: 5 + 17 k -> 2 + 5 k); 0 for any other count
    const Impl& m = *impl_;
    if (!m.video) return 0;
    const json& v = m.bundle.at("video");
    const int first = video_first_frames(), step = video_frame_step();
    if (frames < first || (frames - first) % step) return 0;
    return v.value("latent_first", 1) + (frames - first) / step * v.value("latent_step", 1);
}

int Engine::video_tokens(int width, int height, int frames) const {
    const Impl& m = *impl_;
    return video_latent_frames(frames) * (height / m.token_px) * (width / m.token_px);
}

std::string Engine::video_problem(int width, int height, int frames) const {
    const Impl& m = *impl_;
    if (!m.video) return "The model is not a video model";
    if (width < m.token_px || height < m.token_px || width % m.token_px || height % m.token_px)
        return "Unsupported size " + std::to_string(width) + " x " + std::to_string(height) + " (multiples of " +
               std::to_string(m.token_px) + ")";
    if (video_latent_frames(frames) == 0)
        return "Unsupported frame count " + std::to_string(frames) + " (" + std::to_string(video_first_frames()) +
               " + " + std::to_string(video_frame_step()) + " k)";
    const int tokens = video_tokens(width, height, frames);
    if (tokens > max_image_tokens())
        return "The video is " + std::to_string(tokens) + " latent tokens, the model runs up to " +
               std::to_string(max_image_tokens()) + ": fewer frames or a smaller size";
    if (m.video_bucket(frames, tokens) == 0)
        return "No bucket of the model makes " + std::to_string(frames) + " frames of " + std::to_string(width) +
               " x " + std::to_string(height) + (m.bundle.at("video").contains("max_frames")
                   ? " (up to " + std::to_string(m.bundle.at("video").at("max_frames").get<int>()) + " frames)" : "");
    return "";
}

// The bucket of a video of `frames` and `tokens` video tokens, 0 for none. MiniMax-H3-Video: a bucket is a preset of an
// audio segment and video rows, the one of the fewest rows that holds the video's 2 A audio rows and its tokens (the
// audio rows, the key gap's end and the RoPE are the request's); a preset that names its frames ("frames") is for that
// count only, its segment and key gap built in. Else the smallest bucket that holds the tokens.
int Engine::Impl::video_bucket(int frames, int tokens) const {
    if (!bundle.contains("presets")) return smallest_bucket(tokens);
    const int audio_rows = 2 * h3v::audio_latents(frames);
    int bucket = 0;
    for (auto& [k, p] : bundle.at("presets").items()) {
        if (p.at("video_rows").get<int>() < tokens) continue;
        if (p.contains("frames") ? p.at("frames").get<int>() != frames
                                 : p.at("audio_segment").get<int>() < audio_rows) continue;
        const int b = std::stoi(k);
        if (bucket == 0 || b < bucket) bucket = b;
    }
    return bucket;
}

void Engine::select_video(int width, int height, int frames, float frame_rate, int steps) {
    Impl& m = *impl_;
    const std::string problem = video_problem(width, height, frames);
    if (!problem.empty()) throw std::runtime_error(problem);
    // the latent's frames, rows and columns: a token per latent pixel of a latent frame, (f, y, x) row-major
    const int lat_frames = video_latent_frames(frames), gh = height / m.token_px, gw = width / m.token_px;
    const int tokens = lat_frames * gh * gw;
    const int bucket = m.video_bucket(frames, tokens);
    steps = checked_steps(*this, steps);
    // (MiniMax-H3-Video's decoder configuration stays: its weights are read once)
    m.keep_only(Impl::bucket_key(bucket), m.h3v_blocks ? m.h3v_blocks_key() : std::string());
    m.vae = nullptr;
    m.video_audio_out.clear();
    m.video_frames = frames;
    m.video_lat_frames = lat_frames;
    m.video_rate = frame_rate > 0.f ? frame_rate : video_frame_rate();
    // the frames stacked: grid_h counts every latent frame's rows, so tokens() is the video's tokens
    Impl::Res& r = m.enter_bucket(bucket, gw, lat_frames * gh, 0, steps);
    // MiniMax-H3-Video: the audio rows are the segment's last 2 A; the schedule gives the segment's end and the noise,
    // capture and decoders read the rows of this video from it
    if (r.sched.contains("preset") && !r.sched.at("preset").contains("frames")) {
        const int audio_rows = 2 * h3v::audio_latents(frames);
        for (json* a : {&r.sched["inputs"]["latent_rows"]["audio"], &r.sched["outputs"]["audio"]}) {
            (*a)["row"] = a->at("end").get<int>() - audio_rows;
            (*a)["rows"] = audio_rows;
        }
    }
}

const std::vector<uint8_t>& Engine::video() const { return impl_->video_out; }

const nlohmann::json& Engine::text_entry() const { return impl_->bundle.at("text"); }

int Engine::width() const {
    if (impl_->cur && impl_->cur->flex && impl_->out_w > 0) return impl_->out_w;
    return impl_->cur ? (impl_->cur->flex ? impl_->cur->grid_w * impl_->token_px : impl_->cur->R) : 0;
}
int Engine::height() const {
    if (impl_->cur && impl_->cur->flex && impl_->out_h > 0) return impl_->out_h;
    return impl_->cur ? (impl_->cur->flex ? impl_->cur->grid_h * impl_->token_px : impl_->cur->R) : 0;
}
int Engine::size() const { return impl_->cur ? impl_->cur->R : 0; }
bool Engine::editing() const { return impl_->cur && impl_->cur->edit; }
bool Engine::edit_prompt_alone() const { return impl_->cur && impl_->qwen_edit(*impl_->cur); }
int Engine::steps() const { return impl_->cur_steps; }
int Engine::image_tokens() const { return Impl::selected(impl_->cur).tokens(); }
int Engine::latent_channels() const { return Impl::selected(impl_->cur).C; }
int Engine::max_tokens() const { return impl_->max_tokens; }
int Engine::pad_id() const { return impl_->pad_id; }
const std::string& Engine::prompt_template() const { return impl_->templ; }

bool Engine::text_trim() const {
    const json& b = impl_->bundle;
    return !b.contains("text") || b.at("text").value("trim", true);
}

bool Engine::reads_t5() const { return static_cast<bool>(impl_->parts.anima_text); }

std::string Engine::prompt_prefix() const {
    const json& b = impl_->bundle;
    return b.contains("text") ? b.at("text").value("prompt_prefix", std::string()) : std::string();
}

std::vector<int> Engine::prompt_suffix_ids(bool edit) const {
    const json& b = impl_->bundle;
    std::vector<int> out;
    if (!b.contains("text")) return out;
    // Ideogram 4.6 with references: the user turn alone (the references continue it), no assistant turn
    const json& t = b.at("text");
    const char* key = edit && t.contains("edit_suffix_ids") ? "edit_suffix_ids" : "suffix_ids";
    if (t.contains(key))
        for (const auto& id : t.at(key)) out.push_back(id.get<int>());
    return out;
}

std::string Engine::text_template(const std::string& which) const {
    const json& t = impl_->bundle.at("text");
    return t.value(which + "_template", std::string("{prompt}"));
}

int Engine::text_eos(const std::string& which) const {
    return impl_->bundle.at("text").value(which + "_eos", -1);
}

Timing Engine::run(const PhaseCallback& on_phase, bool profile) {
    Impl& m = *impl_;
    Impl::Res& r = Impl::selected(m.cur);
    m.lat_step = -1;
    m.use_pass(r, 0);
    m.bind_heads(r);
    Probe::report("before the run");
    m.write_rope(r);
    Timing t;
    std::unique_ptr<Impl::Res> held;                     // low memory: the selection, once the NPU's part is let go of
    // a head run other than by run_head (an edit, a square size, STRIXFLOW_DEBUG_OPS) leaves activations no cached
    // prompt describes (klein's edits share their bucket's configuration with its images)
    auto forget_head_cache = [&r] {
        r.head_done[0].clear();
        r.head_done[1].clear();
    };
    if (r.flex && r.edit && r.ref_rows()) {
        // references with a part of their own: from the CPU encoder into LATR (no Euler step moves them; writing them
        // again before each step, as klein's, is harmless)
        if (m.ref_rgb.empty()) throw std::runtime_error("an edit needs its reference (set_reference)");
        if (on_phase && !on_phase("encode", 0, 0)) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        m.encode_references(r);
        if (r.sched.at("inputs").contains("reference_embed")) m.write_reference_rows(r);
        else m.write_reference(r);
        t.phases.emplace_back("encode", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        // Qwen-Image 2.1: the pictures through the vision tower into the text pass's rows, every pass's
        if (m.qwen_edit(r)) {
            m.write_qwen_vision(r, on_phase, t);
            m.use_pass(r, 0);
        }
    }
    if (m.sa3) {
        // Stable Audio 3: the blocks' local embedding of the request's condition, and an init audio's latents to start
        // from (at sigma_max, the first of its sigmas: set_steps made them so)
        m.write_sa3_local(r);
        if (!m.sa3_init.empty()) {
            if (m.sa3_init.size() != static_cast<size_t>(r.tokens()) * r.sched.value("latent_values", r.C))
                throw std::runtime_error("the init audio was set for a song of another length");
            m.start = m.sa3_init;
            m.first_step = 0;
        }
    }
    // A debugging aid: STRIXFLOW_DEBUG_OPS=n runs the image's first n ops only and writes every activation buffer to
    // STRIXFLOW_DEBUG_DIR as a_<buffer>.bin before op n and b_<buffer>.bin after it, so that one op can be replayed
    // from the NPU's own state by a planner's emulator and compared (the image is not decoded).
    if (m.debug.debug_ops) {
        const size_t n = static_cast<size_t>(std::atoi(m.debug.debug_ops->c_str()));
        const std::string dir = m.debug.debug_dir ? *m.debug.debug_dir : ".";
        auto order = Impl::op_order(r, m.cur_steps);
        forget_head_cache();
        auto dump = [&](const std::string& tag) {
            for (auto& [name, b] : r.bufs) {
                b.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                FILE* f = std::fopen((dir + "/" + tag + "_" + name + ".bin").c_str(), "wb");
                if (f) { std::fwrite(b.bo.map<const char*>(), 1, b.bytes, f); std::fclose(f); }
            }
        };
        const size_t k = std::min(n, order.size());
        m.execute(r, std::vector<std::pair<Impl::Op*, int>>(order.begin(), order.begin() + (k ? k - 1 : 0)), PhaseCallback(), false, t);
        dump("a");
        if (k) m.execute(r, std::vector<std::pair<Impl::Op*, int>>(order.begin() + (k - 1), order.begin() + k), PhaseCallback(), false, t);
        dump("b");
        return t;
    }
    if (r.flex && r.edit && !r.ref_rows()) {
        if (m.ref_rgb.empty()) throw std::runtime_error("an edit needs its reference (set_reference)");
        m.encode_tiles(r, on_phase, t);
    }
    if (m.on_host()) {
        m.run_on_host(r, on_phase, profile, t);
    } else if (r.flex && r.edit) {
        // the references' latents again before each step (klein's follow the image's in LAT; rows the host made
        // once, Ideogram 4.6's, are read by every step as they are)
        forget_head_cache();
        m.execute(r, Impl::op_order(r, m.cur_steps), on_phase, profile, t, [&](int) {
            if (!r.sched.at("inputs").contains("reference_embed")) m.write_reference(r);
        });
    } else if (m.buckets_only) {
        // Euler moves every row: the rows that pad the image (Z-Image) and a song's padding frame are written again
        // before each step
        m.run_head(r, on_phase, profile, t);
        m.execute(r, Impl::op_order(r, m.cur_steps, false), on_phase, profile, t, [&](int k) {
            if (k > 0) m.write_pad_rows(r);
            if (k > 0 && m.audio && !m.sfx) m.zero_audio_pad(r);
        });
    } else if (r.flex) {
        m.run_head(r, on_phase, profile, t);
        m.execute(r, Impl::op_order(r, m.cur_steps, false), on_phase, profile, t);
    } else {
        forget_head_cache();
        m.execute(r, Impl::op_order(r, m.cur_steps), on_phase, profile, t);
    }
    if (r.flex) m.decode_result(r, on_phase, t, held);
    OpProfile::report();
    return t;
}

std::vector<std::tuple<std::string, std::string, std::string>> Engine::ops() const {
    std::vector<std::tuple<std::string, std::string, std::string>> out;
    for (auto [op, k] : Impl::op_order(Impl::selected(impl_->cur), impl_->cur_steps))
        out.emplace_back(Impl::selected(impl_->cur).set_names[op->set], op->stream, k < 0 ? op->phase : "step" + std::to_string(k));
    return out;
}

}  // namespace open_diffusion

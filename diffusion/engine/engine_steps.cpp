// Diffusion engine: the steps and their sigmas, the starting latents, sampling on the host, capture and preview. See
// engine_impl.hpp.
#include "engine_impl.hpp"
#include "anima.hpp"
#include "flux3.hpp"
#include "sampling.hpp"
#include "schedule.hpp"
#include "schedulers.hpp"
#include "sa3.hpp"

namespace open_diffusion {

void Engine::Impl::set_steps(Res& r, int steps) {
    // the step sigmas, and the evaluations the sampler makes of them: the tables below are per evaluation
    sig = fixed_grid() ? bundle.at("scheduler").at("sigmas").get<std::vector<float>>() : scheduled_sigmas(r, steps);
    eval_sigmas = sampling::eval_sigmas(sampling.sampler, sig);
    const int evals = static_cast<int>(eval_sigmas.size()) - 1;
    if (evals > kMaxSteps) {
        // the schedules' buffers hold kMaxSteps slots: name the most steps this sampler fits in them
        int most = steps - 1;
        while (most > 1 && static_cast<int>(sampling::eval_sigmas(sampling.sampler, scheduled_sigmas(r, most)).size()) - 1 > kMaxSteps)
            --most;
        throw std::runtime_error("The sampler evaluates the model " + std::to_string(evals) + " times in " +
                                 std::to_string(steps) + " steps, at most " + std::to_string(kMaxSteps) +
                                 " are supported: up to " + std::to_string(most) + " steps");
    }
    while (static_cast<int>(r.step_ops.size()) < std::min(evals, kStepSets)) {
        const Probe probe("step ops");
        size_t k = r.step_ops.size();
        std::vector<Op> ops;
        for (const auto& sp : r.step_tmpl)
            ops.push_back(make_op(r, sp.set, sp.stream, "step" + std::to_string(k), sp.args, k, sp.heads, sp.host));
        r.step_ops.push_back(std::move(ops));
        r.other_heads = {};                              // made per op: again for the new ones
    }
    if (fixed_grid()) {
        // MiniMax-H3-Image is distilled to its 6-step grid, with one output head per step, LTX-2.5 to its 8 sigmas:
        // the schedule's init files hold the modulation and DT of that grid (steps_problem() allows no other count,
        // sampling_problem() no sampler of more than one evaluation a step)
        r.evals = steps;
        return;
    }
    // the modulation and DT follow the evaluations, and so the step count, the scheduler, the sampler and for some
    // models the image's token count (not the bucket's)
    const bool by_size =
        !buckets_only || family->sigmas_follow_tokens || bundle.at("scheduler").contains("dynamic_shift");
    const int sig_key = by_size ? r.tokens() : 1;
    if (r.evals == evals && r.sig_tokens == sig_key && r.cached_eval_sigmas == eval_sigmas && r.host_version == host_version)
        return;
    if (buckets_only) {
        const Probe probe("modulation");
        const json& in = r.sched.at("inputs");
        const json& mod = bundle.at("mod");
        const size_t el = mod.at("element").get<size_t>(), dt_slot = mod.at("dt_slot_bytes").get<size_t>();
        const auto mv = family->mod_params(host_weights(), bundle, eval_sigmas, evals);
        const auto dv = negated_velocity() ? zimage::dt_params(eval_sigmas, evals, el, dt_slot)
                                           : anima::dt_params(eval_sigmas, evals, el, dt_slot);
        write_steps(buf(r, in.at("mod").get<std::string>()), mv, "MOD");
        write_steps(buf(r, in.at("dt").get<std::string>()), dv, "DT");
        // an edit's references: their own modulation heads on the text's activation (FLUX.3: bundle.json "edit"), or
        // the model's own modulation at a fixed timestep, one slot every step reads (MOSS-Image: "mod_ref_timestep")
        if (in.contains("mod_ref_timestep")) {
            const float t = in.at("mod_ref_timestep").get<float>();
            write_steps(buf(r, in.at("mod_ref").get<std::string>()),
                        family->mod_params(host_weights(), bundle, {t / 1000.f, 0.f}, 1), "MODR");
        } else if (in.contains("mod_ref")) {
            write_steps(buf(r, in.at("mod_ref").get<std::string>()),
                        flux3::mod_params(host_weights(), bundle.at("edit").at("mod"), eval_sigmas, evals), "MODR");
        }
    } else if (!r.flex && steps == r.schedule_steps && sampling.scheduler == sampling::kDefaultScheduler &&
               eval_sigmas == sig) {
        // the bundle's own bytes: its default image stays exactly what it was
        auto words = [](const std::vector<char>& b) {
            std::vector<uint16_t> w(b.size() / 2);
            std::memcpy(w.data(), b.data(), w.size() * 2);
            return w;
        };
        write_steps(buf(r, kTfBuf), words(r.tf0), kTfBuf);
        write_steps(buf(r, kDtBuf), words(r.dt0), kDtBuf);
    } else {
        write_steps(buf(r, kTfBuf), schedule::timestep_features(eval_sigmas, evals), kTfBuf);
        write_steps(buf(r, kDtBuf), schedule::dt_params(eval_sigmas, evals), kDtBuf);
    }
    r.evals = evals;
    r.sig_tokens = sig_key;
    r.cached_eval_sigmas = eval_sigmas;
    r.host_version = host_version;
}

// What depends on the steps, at the start of its buffer, the rest zero.
void Engine::Impl::write_steps(Buf& b, const std::vector<uint16_t>& words, const char* what) {
    if (words.size() * 2 > b.bytes)
        throw std::runtime_error(std::string("the step count does not fit the schedule's ") + what + " buffer");
    std::memset(b.bo.map<void*>(), 0, b.bytes);
    std::memcpy(b.bo.map<void*>(), words.data(), words.size() * 2);
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

// The model's own sigmas, steps + 1 of them; dense: its time to sigma map at 1000 times instead, for a scheduler.
std::vector<float> Engine::Impl::model_sigmas(const Res& r, int steps, bool dense) const {
    const int n = dense ? 1000 : steps;
    // a model distilled to a fixed grid has its bundle's sigmas only (set_steps)
    if (!family->sigmas) throw std::runtime_error("the model runs its bundle's sigmas only");
    // Stable Audio 3 with an init audio: its sigmas from the init's noise level (build_schedule's sigma_max)
    if (sa3) return sa3::sigmas(n, sa3_sigma_max);
    return family->sigmas(bundle, n, steps, r.tokens(), dense);
}

// The step sigmas of the scheduler asked for: the model's own, or a scheduler's on the model's dense map
// (schedulers.hpp), steps + 1 of them.
std::vector<float> Engine::Impl::scheduled_sigmas(const Res& r, int steps) const {
    if (sampling.scheduler == sampling::kDefaultScheduler) return model_sigmas(r, steps, false);
    return sampling::scheduler_sigmas(sampling.scheduler, model_sigmas(r, steps, true), steps);
}

bool Engine::Impl::on_host() const { return guidance != 1.f || sampling.sampler > sampling::kEuler || !start.empty(); }

void Engine::set_start(const std::vector<float>& latents, float strength) {
    Impl& m = *impl_;
    const Impl::Res& r = Impl::selected(m.cur);
    if (latents.size() != static_cast<size_t>(r.tokens()) * r.sched.value("latent_values", r.C))
        throw std::runtime_error("the start image must be image_tokens x latent values");
    if (!(strength > 0.f) || strength > 1.f) throw std::runtime_error("the strength must be above 0, up to 1");
    m.start = latents;
    m.first_step = sampling::first_step(m.cur_steps, strength);
}

void Engine::set_noise(const std::vector<uint16_t>& bf16_bits) {
    Impl& m = *impl_;
    // a debugging aid: STRIXFLOW_LOAD_NOISE=<file> starts from a reference pipeline's noise instead, bf16 bits in the
    // layout STRIXFLOW_DUMP_NOISE writes
    std::vector<uint16_t> loaded;
    if (m.debug.load_noise) {
        const std::vector<char> d = read_file(*m.debug.load_noise);
        if (d.size() != bf16_bits.size() * 2) throw std::runtime_error("STRIXFLOW_LOAD_NOISE is another size's noise");
        loaded.resize(bf16_bits.size());
        std::memcpy(loaded.data(), d.data(), d.size());
    }
    const std::vector<uint16_t>& bits = loaded.empty() ? bf16_bits : loaded;
    Impl::Res& r = Impl::selected(m.cur);
    size_t n = static_cast<size_t>(r.tokens()) * r.C;
    // a debugging aid: STRIXFLOW_DUMP_NOISE=<file> writes the starting noise, bf16 bits [tokens, latent values], so
    // that a reference pipeline can start from the same latents
    if (m.debug.dump_noise) {
        if (FILE* f = std::fopen(m.debug.dump_noise->c_str(), "wb")) {
            std::fwrite(bits.data(), 2, bits.size(), f);
            std::fclose(f);
        }
    }
    Impl::Buf& lat = m.buf(r, r.sched.at("inputs").at("latents").get<std::string>());
    const json& in = r.sched.at("inputs");
    if (in.contains("latent_rows")) {
        // MiniMax-H3-Video: the video's tokens from their row (values 0..95 of each), then the audio rows from theirs
        // (values 0..31, channel-major); every other word zero but the ones columns
        const json& v = in.at("latent_rows").at("video");
        const json& a = in.at("latent_rows").at("audio");
        const size_t v_row = v.at("row").get<size_t>(), v_values = v.at("values").get<size_t>();
        const size_t a_row = a.at("row").get<size_t>(), a_rows = a.at("rows").get<size_t>();
        const size_t a_values = a.at("values").get<size_t>(), tokens = static_cast<size_t>(r.tokens());
        if (bits.size() != tokens * v_values + a_rows * a_values)
            throw std::runtime_error("noise must be the video's tokens x their values, then the audio rows'");
        if ((v_row + tokens) * r.C * 2 > lat.bytes || (a_row + a_rows) * r.C * 2 > lat.bytes)
            throw std::runtime_error("the video does not fit the schedule's latents");
        auto* x = lat.bo.map<uint16_t*>();
        std::memset(x, 0, lat.bytes);
        for (size_t t = 0; t < tokens; ++t)
            std::memcpy(x + (v_row + t) * r.C, bits.data() + t * v_values, v_values * 2);
        const uint16_t* audio = bits.data() + tokens * v_values;
        for (size_t t = 0; t < a_rows; ++t)
            std::memcpy(x + (a_row + t) * r.C, audio + t * a_values, a_values * 2);
        m.apply_ones(r, in.at("latents").get<std::string>());
        lat.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return;
    }
    if (m.buckets_only) {
        // a row holds the token's values, then the constant columns its embedder's bias and pad token ride on
        const size_t values = r.sched.at("latent_values").get<size_t>();
        if (bits.size() != static_cast<size_t>(r.tokens()) * values)
            throw std::runtime_error("noise must be image_tokens x latent values");
        auto* x = lat.bo.map<uint16_t*>();
        std::memset(x, 0, lat.bytes);
        for (int t = 0; t < r.tokens(); ++t)
            std::memcpy(x + static_cast<size_t>(t) * r.C, bits.data() + static_cast<size_t>(t) * values, values * 2);
        m.apply_ones(r, r.sched.at("inputs").at("latents").get<std::string>());
        if (m.sa3) m.write_memory_rows(r);
        else if (m.audio && !m.sfx) m.write_audio_context(r);
        m.write_pad_rows(r);
        lat.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return;
    }
    if (bits.size() != n) throw std::runtime_error("noise must be image_tokens x 128 values");
    if (r.flex) {
        // the rows past the image stay zero: they are stepped like the image's but never read
        std::memset(lat.bo.map<void*>(), 0, lat.bytes);
        std::memcpy(lat.bo.map<void*>(), bits.data(), n * 2);
        lat.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return;
    }
    std::memcpy(lat.bo.map<void*>(), bits.data(), n * 2);
    lat.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, n * 2, 0);
}

std::vector<uint16_t> Engine::seeded_noise(uint64_t seed) const {
    const Impl::Res& r = Impl::selected(impl_->cur);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    // MiniMax-H3-Video's noise is the video's values, then its audio rows' (set_noise)
    const json& in = r.sched.at("inputs");
    const size_t audio = in.contains("latent_rows") && in.at("latent_rows").contains("audio")
                             ? in.at("latent_rows").at("audio").at("rows").get<size_t>() *
                                   in.at("latent_rows").at("audio").at("values").get<size_t>()
                             : 0;
    std::vector<uint16_t> out(static_cast<size_t>(r.tokens()) * r.sched.value("latent_values", r.C) + audio);
    for (auto& v : out) v = schedule::bf16_bits(nd(rng));
    return out;
}

void Engine::Impl::capture(Res& r, int k) {
    if (k == lat_step) return;
    Buf& lat = buf(r, r.sched.at("inputs").at("latents").get<std::string>());
    // MiniMax-H3-Video's video rows follow a pad and its audio rows: every row up to the video's last, as LAT has them
    const size_t rows = static_cast<size_t>(r.tokens()) +
                        (r.sched.contains("preset") ? r.sched.at("preset").at("lat_video_row").get<size_t>() : 0);
    const size_t n = rows * r.C;
    if (n * 2 > lat.bytes) throw std::runtime_error("the schedule's latents are fewer than the image's");
    lat.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, n * 2, 0);
    const auto* src = lat.bo.map<const uint16_t*>();
    lat_prev.swap(lat_now);
    lat_now.resize(n);
    for (size_t i = 0; i < n; ++i) lat_now[i] = cpu_text::bf16_to_f32(src[i]);
    if (k == 0) lat_prev.clear();
    lat_step = k;
}

bool Engine::denoised(std::vector<float>& out) const {
    const Impl& m = *impl_;
    if (m.on_host()) {
        out = m.host_x0;
        return !out.empty();
    }
    const int k = m.lat_step;
    if (k < 1 || k >= static_cast<int>(m.sig.size()) || m.lat_prev.size() != m.lat_now.size()) return false;
    // the step went from sigma k - 1 to sigma k along the model's velocity: follow it on to sigma 0
    const float gain = m.sig[k] == m.sig[k - 1] ? 0.f : m.sig[k] / (m.sig[k] - m.sig[k - 1]);
    out.resize(m.lat_now.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = m.lat_now[i] - gain * (m.lat_now[i] - m.lat_prev[i]);
    return true;
}

#include "preview.inc"

bool Engine::preview(std::vector<uint8_t>& rgb, int& w, int& h) const {
    const Impl& m = *impl_;
    std::vector<float> lat;
    // a token's values and the map: the model's own (preview.json), else klein's 128 channels (preview.inc)
    const bool own = !m.preview_matrix.empty();
    if (m.cur == nullptr || (!own && m.buckets_only) || !denoised(lat)) return false;
    const Impl::Res& r = *m.cur;
    const int gw = r.flex ? r.grid_w : r.R / 16, gh = r.flex ? r.grid_h : r.R / 16, C = r.C;
    const int values = own ? m.preview_values : C;
    const float* proj = own ? m.preview_matrix.data() : &kPreviewProjection[0][0];
    if ((!own && C != 128) || values > C || lat.size() != static_cast<size_t>(gw) * gh * C) return false;
    w = gw * 2;
    h = gh * 2;
    rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int ty = 0; ty < gh; ++ty)
        for (int tx = 0; tx < gw; ++tx) {
            const float* x = lat.data() + (static_cast<size_t>(ty) * gw + tx) * C;
            float out[12];
            for (int j = 0; j < 12; ++j) out[j] = proj[static_cast<size_t>(values) * 12 + j];
            for (int c = 0; c < values; ++c)
                for (int j = 0; j < 12; ++j) out[j] += x[c] * proj[static_cast<size_t>(c) * 12 + j];
            for (int p = 0; p < 4; ++p) {
                uint8_t* d = rgb.data() + (static_cast<size_t>(ty * 2 + p / 2) * w + tx * 2 + p % 2) * 3;
                for (int c = 0; c < 3; ++c) d[c] = static_cast<uint8_t>(std::clamp(out[p * 3 + c], 0.f, 255.f));
            }
        }
    return true;
}

std::vector<Engine::Impl::Segment> Engine::Impl::segments(Res& r) {
    const json& in = r.sched.at("inputs");
    const size_t C = static_cast<size_t>(r.C);
    std::vector<Segment> out;
    for (const auto& op : r.step_tmpl) {
        if (!moves_latents(r, op.stream, op.args)) continue;
        const Arg &lat = op.args.at(0), &v = op.args.at(1), &dt = op.args.at(2);
        const auto size = [&](const Arg& a) { return (a.n ? a.n : buf(r, a.buf).bytes - a.off) / 2; };
        Segment s;
        s.lat = lat.buf;
        s.v = v.buf;
        s.dt = dt.buf;
        s.rows = size(lat) / C;
        s.v_ld = kVelocityRow;
        if (s.v_ld * static_cast<size_t>(out.empty() ? r.tokens() : s.rows) > size(v))
            throw std::runtime_error("the schedule's velocity is smaller than its latents");
        s.lat_at = lat.off / 2;
        s.v_at = v.off / 2;
        s.dt_at = dt.off + size(dt) * 2 / 3;             // [slack, dt, slack]: an fp32 at the second element
        s.dt_stride = dt.stride;
        if (out.empty()) {
            // the image's tokens; the rows after them (padding, references) keep what they hold
            s.rows = static_cast<size_t>(r.tokens());
            s.values = r.sched.value("latent_values", C);
        } else {
            s.values = in.at("latent_rows").at("audio").at("values").get<size_t>();
        }
        // what the host reads and writes of the segment lies in its buffer
        if (s.values > C || (s.rows > 0 && !in_range(s.lat_at, (s.rows - 1) * C + s.values, buf(r, s.lat).bytes / 2)) ||
            (s.rows > 0 && !in_range(s.v_at, (s.rows - 1) * s.v_ld + s.values, buf(r, s.v).bytes / 2)))
            throw std::runtime_error("the schedule's euler op moves fewer latents than the image has");
        out.push_back(std::move(s));
    }
    if (out.empty()) throw std::runtime_error("the schedule's steps have no euler op");
    return out;
}

// The steps without their euler op: the NPU makes the velocity (twice with guidance, the negative prompt's too) and
// the host moves the latents in fp32, with the sampler asked for and from the step an image to image starts at.
void Engine::Impl::run_on_host(Res& r, const PhaseCallback& on_phase, bool profile, Timing& t) {
    using Order = std::vector<std::pair<Op*, int>>;
    const bool guided = guidance != 1.f;
    const std::vector<Segment> segs = segments(r);
    const size_t C = static_cast<size_t>(r.C);
    host_x0.clear();

    // The prompts, the negative one first
    for (int p = guided ? 1 : 0; p >= 0; --p) {
        use_pass(r, p);
        bind_heads(r);
        write_rope(r);
        run_head(r, on_phase, profile, t);
    }

    // The latents, a segment's values without the constant columns of its rows
    std::vector<std::vector<float>> x(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) {
        const Segment& s = segs[i];
        const uint16_t* lat = buf(r, s.lat).bo.map<const uint16_t*>() + s.lat_at;
        x[i].resize(s.rows * s.values);
        for (size_t row = 0; row < s.rows; ++row)
            for (size_t c = 0; c < s.values; ++c) x[i][row * s.values + c] = cpu_text::bf16_to_f32(lat[row * C + c]);
    }
    const auto write = [&](size_t i) {
        const Segment& s = segs[i];
        Buf& b = buf(r, s.lat);
        uint16_t* lat = b.bo.map<uint16_t*>() + s.lat_at;
        for (size_t row = 0; row < s.rows; ++row)
            for (size_t c = 0; c < s.values; ++c) lat[row * C + c] = schedule::bf16_bits(x[i][row * s.values + c]);
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, s.rows * C * 2, s.lat_at * 2);
        if (audio && !sa3 && !sfx) zero_audio_pad(r);
    };
    // Image to image: the start image at the first step's noise. With a mask, the same at every step's noise is what
    // the kept parts of the picture are set back to after the step.
    const std::vector<float> noise = start.empty() ? std::vector<float>() : x[0];
    const auto noised = [&](size_t i, float level) { return (1.f - level) * start[i] + level * noise[i]; };
    // The stochastic samplers' noise: keyed by the starting noise (the request's seed), its own generator
    uint64_t seed = 1469598103934665603ULL;
    for (float f : x[0]) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        seed = (seed ^ u) * 1099511628211ULL;
    }
    // A debugging aid: STRIXFLOW_DUMP_NOISES=<prefix> writes the starting latents (<prefix>init.f32, before an init
    // image's mix) and every stochastic step's noise (<prefix>NN.f32: the renoising's n of x = (1 - t) x0 + t n), float
    // [tokens, values], so that a reference can run on the same noise
    static const char* dump_noises = std::getenv("STRIXFLOW_DUMP_NOISES");
    const auto dump = [&](const std::string& name, const std::vector<float>& v) {
        if (FILE* f = std::fopen((std::string(dump_noises) + name).c_str(), "wb")) {
            std::fwrite(v.data(), 4, v.size(), f);
            std::fclose(f);
        }
    };
    if (dump_noises) dump("init.f32", x[0]);
    if (!start.empty()) {
        if (start.size() != x[0].size() || (!repaint.empty() && repaint.size() != start.size()))
            throw std::runtime_error("the start image's latents are another size's");
        const float level = sig.at(static_cast<size_t>(first_step));
        for (size_t i = 0; i < start.size(); ++i) x[0][i] = noised(i, level);
        write(0);
    }

    // A sampler per segment over the steps from first_step; evaluation e uses the tables' slot e (eval_sigmas), so e
    // starts past the evaluations of the steps skipped
    const std::vector<float> run_sig(sig.begin() + first_step, sig.end());
    std::vector<sampling::Stepper> steppers;
    for (size_t i = 0; i < segs.size(); ++i) steppers.emplace_back(sampling.sampler, run_sig, seed + i);
    int e = static_cast<int>(sampling::eval_sigmas(sampling.sampler, std::vector<float>(sig.begin(), sig.begin() + first_step + 1)).size()) - 1;
    sampling::Apg apg;
    const json scheduler = bundle.contains("scheduler") ? bundle.at("scheduler") : json::object();
    const bool projected = scheduler.value("guidance_type", std::string()) == "apg";
    // MOSS-Image's negative pass leaves a block out: the ops [first, last] of a step, and the op before them reads the
    // modulation that leads into the block after them ("negative_mod_copy": the slot at "from" in place of "to")
    // (its indices are a bucket schedule's: an edit configuration's negative pass runs every block, as the edit LoRA's
    // reference, stable-diffusion.cpp's moss-image-edit-chinoll template, has it)
    const bool edit_cfg = r.edit && r.ref_rows() > 0;
    const std::vector<size_t> skip = edit_cfg ? std::vector<size_t>() : scheduler.value("negative_skip", std::vector<size_t>());
    const json mod_copy = edit_cfg ? json::object() : scheduler.value("negative_mod_copy", json::object());
    const auto use_negative_mod = [&](std::vector<Op>& ops, bool negative) {
        if (mod_copy.empty()) return;
        const std::string mod = r.sched.at("inputs").at("mod").get<std::string>();
        for (auto& op : ops)
            for (size_t a = 0; a < op.args.size(); ++a)
                if (op.args[a].buf == mod && op.args[a].off == mod_copy.at("to").get<size_t>()) {
                    const size_t from = negative ? mod_copy.at("from").get<size_t>() : op.args[a].off;
                    op.run.set_arg(static_cast<int>(a), view(r, mod, from + op.k * op.args[a].stride, op.args[a].n));
                }
    };
    std::vector<std::vector<float>> velocity[2];         // per condition, per segment
    for (; !steppers[0].done(); ++e) {
        // Progress is per step: an evaluation after a step's first is reported like a guided step's second pass
        const int k = first_step + steppers[0].step(), done = k - first_step, total = cur_steps - first_step;
        const bool first = steppers[0].first();
        const float at = steppers[0].sigma(), next = eval_sigmas.at(static_cast<size_t>(e) + 1);
        const PhaseCallback per_step = on_phase ? PhaseCallback([&](const std::string& p, int, int) {
            return on_phase(p, done, total);
        }) : PhaseCallback();

        // Velocity: of the condition that is bound already, then of the other one
        for (int n = 0; n < (guided ? 2 : 1); ++n) {
            if ((n > 0 || !first) && on_phase && !on_phase("pass", done, total)) throw Cancelled();
            if (n > 0) use_pass(r, 1 - r.pass);
            Order order;
            std::vector<Op>& ops = r.step_ops[e % kStepSets];
            for (size_t i = 0; i < ops.size(); ++i) {
                const bool left_out = r.pass == 1 && skip.size() == 2 && i >= skip[0] && i <= skip[1];
                if (!left_out && !moves_latents(r, ops[i].stream, ops[i].args)) order.emplace_back(&ops[i], e);
            }
            // execute() moves the runs on to evaluation e: done here already, so that the negative's slot stays
            rebind(r, ops, e);
            use_negative_mod(ops, r.pass == 1);
            try {
                execute(r, order, n == 0 && first ? per_step : PhaseCallback(), profile, t);
            } catch (...) {
                use_negative_mod(ops, false);            // cancelled: the next image starts from the prompt's slots
                throw;
            }
            use_negative_mod(ops, false);
            velocity[r.pass].resize(segs.size());
            for (size_t i = 0; i < segs.size(); ++i) {
                const Segment& s = segs[i];
                Buf& b = buf(r, s.v);
                b.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, s.rows * s.v_ld * 2, s.v_at * 2);
                const uint16_t* src = b.bo.map<const uint16_t*>() + s.v_at;
                std::vector<float>& to = velocity[r.pass][i];
                to.resize(s.rows * s.values);
                for (size_t row = 0; row < s.rows; ++row)
                    for (size_t c = 0; c < s.values; ++c)
                        to[row * s.values + c] = cpu_text::bf16_to_f32(src[row * s.v_ld + c]);
            }
        }
        std::vector<std::vector<float>>& v = velocity[0];
        std::vector<std::vector<float>>& negative = velocity[1];
        for (size_t i = 0; guided && i < segs.size(); ++i) {
            if (projected)
                apg.guide(v[i], negative[i], guidance, static_cast<size_t>(audio_frames),
                          r.sched.at("inputs").at("audio").at("channels").get<size_t>());
            else
                sampling::guide(v[i], negative[i], guidance);
        }

        // The sampler's update of each segment
        for (size_t i = 0; i < segs.size(); ++i) {
            const Segment& s = segs[i];
            float dt;
            const size_t dt_at = s.dt_at + static_cast<size_t>(e) * s.dt_stride;
            if (!in_range(dt_at, 4, buf(r, s.dt).bytes)) throw std::runtime_error("the schedule's dt is past its buffer");
            std::memcpy(&dt, buf(r, s.dt).bo.map<const char*>() + dt_at, 4);
            if (std::abs(std::abs(dt) - std::abs(at - next)) > 1e-4f) {
                // rows with sigmas of their own (MiniMax-H3-Video's audio, a fixed grid: one evaluation a step): the
                // model's Euler
                for (size_t j = 0; j < x[i].size(); ++j) x[i][j] += dt * v[i][j];
            } else {
                // a model of the negated velocity: its dt is positive (an evaluation at the sigma of the next one has
                // dt 0: the model says)
                // (Stable Audio 3's velocity is never negated: an init audio's first step goes up, from sigma_max to
                // the shifted schedule's second sigma, as stable-audio-tools' build_schedule makes it)
                if (!sa3 && (dt != 0.f ? dt > 0.f : negated_velocity())) {
                    for (float& f : v[i]) f = -f;
                    if (guided)
                        for (float& f : negative[i]) f = -f;
                }
                if (i == 0) {
                    host_x0.assign(s.rows * C, 0.f);
                    for (size_t row = 0; row < s.rows; ++row)
                        for (size_t c = 0; c < s.values; ++c) {
                            const size_t j = row * s.values + c;
                            host_x0[row * C + c] = x[i][j] - at * v[i][j];
                        }
                }
                std::vector<float> x0;
                if (dump_noises && i == 0) {
                    x0.resize(x[i].size());
                    for (size_t j = 0; j < x0.size(); ++j) x0[j] = x[i][j] - at * v[i][j];
                }
                steppers[i].advance(x[i], v[i], guided ? &negative[i] : nullptr);
                if (dump_noises && i == 0 && next > 0.f) {
                    std::vector<float> n(x0.size());
                    for (size_t j = 0; j < n.size(); ++j) n[j] = (x[i][j] - (1.f - next) * x0[j]) / next;
                    char name[16];
                    std::snprintf(name, sizeof(name), "%02d.f32", e);
                    dump(name, n);
                }
            }
        }
        const bool step_done = steppers[0].done() || steppers[0].first();
        if (step_done) {
            // After a step completed. A blend with what the image keeps belongs here, before the latents are written:
            // at sig[k + 1], the sigma the sampler is at now (a stochastic sampler's step ends there too).
            if (!repaint.empty()) {
                const float level = sig.at(static_cast<size_t>(k) + 1);
                for (size_t j = 0; j < x[0].size(); ++j) x[0][j] = repaint[j] * x[0][j] + (1.f - repaint[j]) * noised(j, level);
            }
            // A debugging aid: STRIXFLOW_DUMP_STEPS=<prefix> writes the latents after each step, float [tokens, values]
            if (debug.dump_steps) {
                char name[16];
                std::snprintf(name, sizeof(name), "%02d.f32", k);
                if (FILE* f = std::fopen((*debug.dump_steps + name).c_str(), "wb")) {
                    std::fwrite(x[0].data(), 4, x[0].size(), f);
                    std::fclose(f);
                }
            }
        }
        for (size_t i = 0; i < segs.size(); ++i) write(i);
    }

    // What the steps are followed by: a square size's VAE, the prompt's condition bound again
    use_pass(r, 0);
    Order order;
    for (auto& op : r.tail) order.emplace_back(&op, -1);
    if (!order.empty()) execute(r, order, on_phase, profile, t);
}

}  // namespace open_diffusion

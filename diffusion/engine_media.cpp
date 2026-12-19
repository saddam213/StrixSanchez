// Diffusion engine: songs and videos (the audio context and padding, the RoPE requests, the CPU decoders) and
// decode_result, the end of a bucket's run. See engine_impl.hpp.
#include "engine_impl.hpp"
#include "acestep_text.hpp"
#include "h3.hpp"
#include "h3_vae.hpp"
#include "h3v.hpp"
#include "h3v_vae.hpp"
#include "ltx25.hpp"
#include "ltx25_vae.hpp"
#include "oobleck.hpp"
#include "schedule.hpp"

namespace open_diffusion {

int Engine::audio_sample_rate() const {
    return impl_->audio ? static_cast<int>(impl_->parts.audio_vae->sample_rate()) : 0;
}

int Engine::audio_channels() const {
    return impl_->audio ? static_cast<int>(impl_->parts.audio_vae->audio_channels()) : 0;
}

size_t Engine::audio_floats(float seconds) const {
    Impl& m = *impl_;
    if (!m.audio) return 0;
    const double lps = m.bundle.at("audio").at("latents_per_second").get<double>();
    const size_t frames = static_cast<size_t>(std::ceil(static_cast<double>(seconds) * lps));
    return frames * m.parts.audio_vae->hop() * m.parts.audio_vae->audio_channels();
}

// A song's tokens: each LAT row is [noisy frame 2t | noisy frame 2t + 1 | context frame 2t | context frame 2t + 1 |
// 1.0 | ..] (acestep_pipeline.py), a frame's context [silence latent frame (the text2music source) | ones (the chunk
// mask)]; a frame past the song's (an odd count) is the pipeline's zero padding: all of it zero.
void Engine::Impl::write_audio_context(Res& r) {
    const json& au = r.sched.at("inputs").at("audio");
    const size_t per = au.at("frames_per_token").get<size_t>(), ch = au.at("channels").get<size_t>();
    const size_t ctx0 = au.at("context").at(0).get<size_t>();
    Buf& lat = buf(r, r.sched.at("inputs").at("latents").get<std::string>());
    auto* x = lat.bo.map<uint16_t*>();
    const std::vector<float> silence = parts.acestep_text->silence(static_cast<size_t>(audio_frames));
    const uint16_t one = schedule::bf16_bits(1.f);
    for (int t = 0; t < r.tokens(); ++t)
        for (size_t k = 0; k < per; ++k) {
            const size_t f = static_cast<size_t>(t) * per + k;
            uint16_t* row = x + static_cast<size_t>(t) * r.C;
            uint16_t* c = row + ctx0 + k * 2 * ch;
            if (f < static_cast<size_t>(audio_frames)) {
                for (size_t i = 0; i < ch; ++i) c[i] = schedule::bf16_bits(silence[f * ch + i]);
                for (size_t i = 0; i < ch; ++i) c[ch + i] = one;
            } else {
                std::memset(row + k * ch, 0, ch * 2);             // the padding frame's noisy values
                std::memset(c, 0, 2 * ch * 2);
            }
        }
}

// MiniMax-H3: the qk runs' request element (h3.hpp) for this prompt's length and this image's grid, written into
// every block's run (the schedule's inputs "rope": buffer, offset, stride, count, bytes) before the image.
void Engine::Impl::write_h3_rope(Res& r) {
    const json& in = r.sched.at("inputs");
    if (!in.contains("rope")) throw std::runtime_error("the schedule has no inputs.rope (export_h3_bundle.py)");
    const json& rp = in.at("rope");
    Buf& b = buf(r, rp.value("buffer", std::string("PARAMS")));
    const size_t off = rp.at("offset").get<size_t>(), stride = rp.at("stride").get<size_t>();
    const size_t count = rp.at("count").get<size_t>(), bytes = rp.value("bytes", static_cast<size_t>(5376));
    if (off + (count - 1) * stride + bytes > b.bytes) throw std::runtime_error("inputs.rope is past its buffer");
    const std::vector<uint16_t> req = h3::rope_request(vl, 2 * r.grid_h, 2 * r.grid_w, bytes / 2);
    auto* x = b.bo.map<uint8_t*>();
    for (size_t i = 0; i < count; ++i) std::memcpy(x + off + i * stride, req.data(), bytes);
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

// MiniMax-H3-Video: the qk runs' request element (h3v.hpp) for this prompt's length, the video's latent frames and
// size and the preset's audio (its latents and segment), written into every block's run (the schedule's inputs "rope":
// buffer, offset, stride, count, bytes) before the video.
void Engine::Impl::write_h3v_rope(Res& r) {
    const json& in = r.sched.at("inputs");
    if (!in.contains("rope")) throw std::runtime_error("the schedule has no inputs.rope (export_h3v_bundle.py)");
    const json& rp = in.at("rope");
    const json& preset = r.sched.at("preset");
    // a preset that names its frames names its audio latents too; else they follow from the video's frames
    const int audio_latents = preset.contains("frames") ? preset.at("audio_latents").get<int>()
                                                        : h3v::audio_latents(video_frames);
    Buf& b = buf(r, rp.value("buffer", std::string("PARAMS")));
    const size_t off = rp.at("offset").get<size_t>(), stride = rp.at("stride").get<size_t>();
    const size_t count = rp.at("count").get<size_t>(), bytes = rp.at("bytes").get<size_t>();
    if (off + (count - 1) * stride + bytes > b.bytes) throw std::runtime_error("inputs.rope is past its buffer");
    const int gh = r.grid_h / video_lat_frames;
    const std::vector<uint16_t> req =
        h3v::rope_request(vl, video_lat_frames, 2 * gh, 2 * r.grid_w, audio_latents, text_rows(),
                          preset.at("audio_segment").get<int>(), bytes / 2);
    auto* x = b.bo.map<uint8_t*>();
    for (size_t i = 0; i < count; ++i) std::memcpy(x + off + i * stride, req.data(), bytes);
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

// LTX-2.5: the video's RoPE table (ltx25.hpp, the schedule's inputs "rope": buffer, offset, rows, freq_bits), every
// row of the bucket, written again when the video's frames, size or frame rate change.
void Engine::Impl::write_ltx_rope(Res& r) {
    const json& in = r.sched.at("inputs");
    if (!in.contains("rope")) throw std::runtime_error("the schedule has no inputs.rope (export_ltx25_bundle.py)");
    const json& rp = in.at("rope");
    const size_t rows = rp.at("rows").get<size_t>(), off = rp.value("offset", static_cast<size_t>(0));
    const int gh = r.grid_h / video_lat_frames;
    const std::string key = std::to_string(video_frames) + "x" + std::to_string(gh * token_px) + "x" +
                            std::to_string(r.grid_w * token_px) + "@" + std::to_string(video_rate) + "/" +
                            std::to_string(rows);
    if (r.bound.rope_key == key) return;
    Buf& b = buf(r, rp.at("buffer").get<std::string>());
    const std::vector<uint16_t> table = ltx25::rope_table(video_frames, gh * token_px, r.grid_w * token_px, video_rate,
                                                          rows, rp.at("freq_bits").get<std::vector<uint32_t>>());
    if (off + table.size() * 2 > b.bytes) throw std::runtime_error("inputs.rope is past its buffer");
    std::memcpy(b.bo.map<uint8_t*>() + off, table.data(), table.size() * 2);
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    r.bound.rope_key = key;
}

// The padding frame of an odd frame count back to zero before a step: the pipeline pads the latents with a zero frame
// every step (euler moves it here).
void Engine::Impl::zero_audio_pad(Res& r) {
    const json& au = r.sched.at("inputs").at("audio");
    const int per = au.at("frames_per_token").get<int>(), ch = au.at("channels").get<int>();
    if (audio_frames % per == 0) return;
    Buf& lat = buf(r, r.sched.at("inputs").at("latents").get<std::string>());
    const size_t at = static_cast<size_t>(r.tokens() - 1) * r.C + static_cast<size_t>(audio_frames % per) * ch;
    const size_t count = static_cast<size_t>(per - audio_frames % per) * ch;
    std::memset(lat.bo.map<uint16_t*>() + at, 0, count * 2);
    lat.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, count * 2, at * 2);
}

// MiniMax-H3-Video's decoder blocks on the NPU (h3v_vae.hpp BlockRunner::run; the schedule's "decoder" describes the
// rows): n tile-clips' rows x [n][rows][dim] fp32, the tokens first, into the configuration's rows (a unit's registers
// and zero token first, bf16), the schedule a block at a time (so that a decode reports its progress and can be
// cancelled between two blocks), and the rows back. The residual stream is bf16 there, fp32 in h3v_vae.hpp's own blocks.
bool Engine::Impl::decode_h3v_blocks(Res& v, float* x, size_t n, const std::function<bool()>& block_done) {
    const json& d = v.sched.at("decoder");
    const size_t ld = d.at("row_elems").get<size_t>(), D = d.at("dim").get<size_t>();
    const size_t units = d.at("units").get<size_t>(), unit_rows = d.at("unit_rows").get<size_t>();
    const size_t special = d.at("special").get<size_t>(), tokens = d.at("tokens").get<size_t>(), rows = special + tokens;
    // the rows hold the residual stream times `scale` (the kernels' norm is over a wider row: h3v_vae_pipeline.py)
    const float scale = d.at("scale").get<float>(), inv_scale = 1.f / scale;
    if (n > units) throw std::runtime_error("the decoder's configuration takes fewer tile-clips a pass");
    Buf& b = buf(v, d.at("buffer").get<std::string>());
    if (units * unit_rows * ld * 2 > b.bytes) throw std::runtime_error("the decoder's rows do not fit its buffer");
    // x's row of a unit's row: the registers and the zero token are x's last rows
    const auto x_row = [&](size_t u, size_t r) { return x + (u * rows + (r < special ? tokens + r : r - special)) * D; };
    auto* dst = b.bo.map<uint16_t*>();
    for (size_t u = 0; u < units; ++u)
        for (size_t r = 0; r < unit_rows; ++r) {
            uint16_t* o = dst + (u * unit_rows + r) * ld;
            if (u >= n || r >= rows) {
                std::memset(o, 0, D * 2);                // a unit not in use, a unit's padding: zero rows again
                continue;
            }
            const float* s = x_row(u, r);
            for (size_t i = 0; i < D; ++i) o[i] = schedule::bf16_bits(s[i] * scale);
        }
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, units * unit_rows * ld * 2, 0);
    std::vector<Op>& ops = vae_ops(v);
    size_t at = 0;
    Timing scratch;                                      // the decode is one "vae" phase of the caller's timing
    for (const auto& count : d.at("block_ops")) {
        std::vector<std::pair<Op*, int>> order;
        for (size_t i = 0; i < count.get<size_t>() && at < ops.size(); ++i) order.emplace_back(&ops[at++], -1);
        execute(v, order, PhaseCallback(), false, scratch);
        if (!block_done()) return false;
    }
    b.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, units * unit_rows * ld * 2, 0);
    const auto* src = b.bo.map<const uint16_t*>();
    for (size_t u = 0; u < n; ++u)
        for (size_t r = 0; r < rows; ++r) {
            const uint16_t* s = src + (u * unit_rows + r) * ld;
            float* o = x_row(u, r);
            for (size_t i = 0; i < D; ++i) o[i] = cpu_text::bf16_to_f32(s[i]) * inv_scale;
        }
    return true;
}

void Engine::Impl::decode_result(Res& r, const PhaseCallback& on_phase, Timing& t, std::unique_ptr<Res>& held) {
    Impl& m = *this;
    m.capture(r, m.cur_steps);
    // a debugging aid: STRIXFLOW_DUMP_LATENTS=<file> writes the final latents, float [tokens, latent row], the data a
    // model's preview.json is fitted on (beside the decoded images)
    if (m.debug.dump_latents) {
        if (FILE* f = std::fopen(m.debug.dump_latents->c_str(), "wb")) {
            std::fwrite(m.lat_now.data(), 4, m.lat_now.size(), f);
            std::fclose(f);
        }
    }
    // low memory: a decoder on the CPU needs nothing of the NPU's, which is let go of first (r stays, as `held`)
    if (m.low_memory && (m.audio || m.video || m.parts.h3_vae)) held = m.release_npu(&r);
    if (m.audio) {
        // a song: the tokens' noisy values are its frames, two to a row; the decoder is the CPU's
        const json& au = r.sched.at("inputs").at("audio");
        const size_t per = au.at("frames_per_token").get<size_t>(), ch = au.at("channels").get<size_t>();
        const size_t frames = static_cast<size_t>(m.audio_frames);
        std::vector<float> lat(frames * ch);
        for (size_t f = 0; f < frames; ++f)
            std::memcpy(lat.data() + f * ch, m.lat_now.data() + (f / per) * r.C + (f % per) * ch, ch * 4);
        if (on_phase && !on_phase("vae", 0, 0)) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        m.audio_out = m.parts.audio_vae->decode(lat.data(), frames);
        t.phases.emplace_back("vae", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else if (m.video) {
        // a video, (f, y, x) row-major; the decoder is the CPU's (MiniMax-H3-Video's blocks may run on the NPU) and
        // reports its progress in thousandths, which the phase callback can cancel
        if (on_phase && !on_phase("vae", 0, 0)) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        const int lat_frames = m.video_lat_frames, gh = r.grid_h / lat_frames;
        const auto progress = [&](int done, int total) { return !on_phase || on_phase("vae", done, total); };
        if (m.parts.h3v_vae) {
            // MiniMax-H3-Video: the video's rows after the pad and the audio rows, 96 latent values each (a token
            // is 2 x 2 latent pixels); its audio rows are not decoded yet
            const size_t row = r.sched.at("preset").at("lat_video_row").get<size_t>();
            // its blocks on the NPU where the kernel set and the bundle have them (in low memory mode the
            // transformer is gone by now, and the decoder's configuration goes after the video)
            Impl::Res* v = m.h3v_blocks ? &m.load_res(m.flex.at("vae").at("R").get<int>(), false) : nullptr;
            h3v::VideoDecoder::BlockRunner blocks;
            if (v) {
                const json& d = v->sched.at("decoder");
                blocks.units = d.at("units").get<size_t>();
                blocks.rows = d.at("special").get<size_t>() + d.at("tokens").get<size_t>();
                blocks.run = [&m, v](float* x, size_t n, const std::function<bool()>& block_done) {
                    return m.decode_h3v_blocks(*v, x, n, block_done);
                };
            }
            m.parts.h3v_vae->set_block_runner(std::move(blocks));
            m.video_out = m.parts.h3v_vae->decode(m.lat_now.data() + row * r.C, lat_frames, 2 * gh, 2 * r.grid_w,
                                                  static_cast<size_t>(r.C), progress);
            m.parts.h3v_vae->set_block_runner({});
            if (v && m.low_memory) m.res.erase(m.h3v_blocks_key());
        } else {
            // LTX-2.5: the tokens' first 128 values are its latent
            m.video_out = m.parts.ltx_vae->decode(m.lat_now.data(), lat_frames, gh, r.grid_w,
                                                  static_cast<size_t>(r.C), progress);
        }
        if (m.video_out.empty()) throw Cancelled();
        t.phases.emplace_back("vae", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else if (m.parts.h3_vae) {
        // MiniMax-H3: the ViT decoder on the CPU, from the tokens' 96 latent values (a token is 2 x 2 latents)
        if (on_phase && !on_phase("vae", 0, 0)) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        m.flex_rgb = m.parts.h3_vae->decode(m.lat_now.data(), 2 * r.grid_h, 2 * r.grid_w, static_cast<size_t>(r.C));
        if (m.out_w > 0)
            m.flex_rgb = h3::resize_lanczos(m.flex_rgb.data(), r.grid_w * m.token_px, r.grid_h * m.token_px,
                                            m.out_w, m.out_h);
        t.phases.emplace_back("vae", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else {
        m.decode_tiles(r, on_phase, t);
    }
}

}  // namespace open_diffusion

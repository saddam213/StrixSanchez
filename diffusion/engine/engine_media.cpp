// Diffusion engine: songs and videos (the audio context and padding, the RoPE requests, the CPU decoders) and
// decode_result, the end of a bucket's run. See engine_impl.hpp.
#include "engine_impl.hpp"
#include "acestep_codes.hpp"
#include "acestep_text.hpp"
#include "h3.hpp"
#include "h3_vae.hpp"
#include "h3v.hpp"
#include "h3v_audio.hpp"
#include "h3v_vae.hpp"
#include "ltx25.hpp"
#include "ltx25_vae.hpp"
#include "mosssfx_dac.hpp"
#include "oobleck.hpp"
#include "sa3.hpp"
#include "sa3_vae.hpp"
#include "schedule.hpp"

namespace open_diffusion {

int Engine::audio_sample_rate() const {
    if (impl_->sa3 || impl_->sfx) return impl_->bundle.at("audio").at("sample_rate").get<int>();
    return impl_->audio ? static_cast<int>(impl_->parts.audio_vae->sample_rate()) : 0;
}

int Engine::audio_channels() const {
    if (impl_->sa3 || impl_->sfx) return impl_->bundle.at("audio").at("channels").get<int>();
    return impl_->audio ? static_cast<int>(impl_->parts.audio_vae->audio_channels()) : 0;
}

bool Engine::audio_seconds() const { return impl_->sa3; }

bool Engine::sound_effects() const { return impl_->sfx; }

void Engine::set_audio_seconds(float seconds) {
    impl_->sa3_seconds = seconds;
    impl_->sfx_seconds = seconds;
}

void Engine::set_audio_strength(float strength) {
    if (!(strength > 0.f) || strength > 1.f) throw std::runtime_error("the init audio's strength must be above 0, up to 1");
    impl_->sa3_sigma_max = strength;
}

// int(seconds x the sample rate): the pipeline's truncate_output_to_duration (MOSS-SoundEffect v2: rounded)
size_t Engine::audio_samples(float seconds) const {
    if (impl_->sfx) return static_cast<size_t>(std::llround(static_cast<double>(seconds) * audio_sample_rate()));
    if (!impl_->sa3) return 0;
    return static_cast<size_t>(static_cast<double>(seconds) * audio_sample_rate());
}

size_t Engine::audio_floats(float seconds) const {
    Impl& m = *impl_;
    if (m.sa3 || m.sfx) return audio_samples(seconds) * static_cast<size_t>(audio_channels());
    if (!m.audio) return 0;
    const double lps = m.bundle.at("audio").at("latents_per_second").get<double>();
    const size_t frames = static_cast<size_t>(std::ceil(static_cast<double>(seconds) * lps));
    return frames * m.parts.audio_vae->hop() * m.parts.audio_vae->audio_channels();
}

int Engine::audio_frames(float seconds) const {
    const Impl& m = *impl_;
    // MOSS-SoundEffect v2: the whole canvas, whatever the seconds
    if (m.sfx) return m.bundle.at("audio").at("frames").get<int>();
    if (m.sa3) {
        // stable-audio-tools' generation: the latents of int(seconds x sr) samples (rounded up) and the 6 s of
        // headroom its padding mask keeps (int(6 sr / 4096) = 64), up to the training's longest song; the padding the
        // pipeline adds past them (up to 3 frames, aligned to two latents) is not made (stableaudio_pipeline.py)
        const json& a = m.bundle.at("audio");
        const int hop = a.at("hop").get<int>(), sr = a.at("sample_rate").get<int>();
        const int64_t samples = static_cast<int64_t>(static_cast<double>(seconds) * sr);
        const int raw = static_cast<int>((samples + hop - 1) / hop);
        const int headroom = static_cast<int>(a.at("padding_seconds").get<double>() * sr / hop);
        // the headroom is cut where the largest bucket ends before it (Medium's buckets end before its longest song;
        // Small's max_frames is below its largest bucket, so its frames are what they were)
        const int cap = std::min(a.at("max_frames").get<int>(), max_image_tokens() - a.at("memory_tokens").get<int>());
        return std::min(cap, raw + headroom);
    }
    if (!m.audio) return 0;
    // prepare_latents: ceil(duration * latents_per_second) frames
    return static_cast<int>(std::ceil(static_cast<double>(seconds) * m.bundle.at("audio").at("latents_per_second").get<double>()));
}

size_t Engine::audio_frame_floats(int frames) const {
    Impl& m = *impl_;
    if (!m.audio || frames <= 0) return 0;
    if (m.sa3) return static_cast<size_t>(frames) * m.bundle.at("audio").at("hop").get<size_t>() * audio_channels();
    return static_cast<size_t>(frames) * m.parts.audio_vae->hop() * m.parts.audio_vae->audio_channels();
}

bool Engine::audio_encodes() const {
    return impl_->sa3 || (impl_->audio && static_cast<bool>(impl_->parts.audio_encoder));
}

// Stable Audio 3's "cover" is its init audio
bool Engine::audio_covers() const { return impl_->sa3 || (audio_encodes() && static_cast<bool>(impl_->parts.audio_codes)); }

bool Engine::audio_base_tasks() const {
    const json& b = impl_->bundle;
    return !impl_->sa3 && audio_encodes() && b.contains("audio_tasks") && b.at("audio_tasks").is_array() &&
           b.at("audio_tasks").size() >= 3;
}

int Engine::audio_source_frames(size_t samples) const {
    Impl& m = *impl_;
    if (m.sa3) return static_cast<int>(samples / m.bundle.at("audio").at("hop").get<size_t>());
    return m.audio ? static_cast<int>(samples / m.parts.audio_vae->hop()) : 0;
}

// MiniMax-H3-Video's sound: its sizes from the bundle's entry (the decoder itself may not be loaded, low memory mode)
bool Engine::video_has_audio() const { return impl_->video && static_cast<bool>(impl_->parts.h3v_audio); }

int Engine::video_audio_rate() const {
    return video_has_audio() ? impl_->bundle.at("vae_audio").at("sample_rate").get<int>() : 0;
}

int Engine::video_audio_channels() const {
    return video_has_audio() ? impl_->bundle.at("vae_audio").at("audio_channels").get<int>() : 0;
}

size_t Engine::video_audio_samples(int frames) const {
    if (!video_has_audio() || frames <= 0) return 0;
    return static_cast<size_t>(h3v::audio_latents(frames)) * impl_->bundle.at("vae_audio").at("hop").get<size_t>();
}

const std::vector<float>& Engine::video_audio() const { return impl_->video_audio_out; }

// What a task gives the model beside text2music's (pipeline_ace_step.py; the caller words the caption's instruction):
//   the context's source latents and chunk mask, a frame each (write_audio_context). Repaint: the source's latents
//     with mask 0 where the source is kept, the silence latent with mask 1 in the window and past the source's end.
//     Cover: the latents of the source's semantic tokens (tokenize, detokenize) with mask 1 everywhere, the silence
//     latent past them. Nothing is pasted back during or after the steps: the kept part is only a condition.
//     The base model's tasks (pipeline_ace_step.py _build_chunk_mask, prepare_src_latents): Extract and Complete,
//     the source's latents with mask 1 everywhere; Lego, the source's latents (not cleared in the window) with mask 1
//     in the window, 0 outside it. Frames past the source: the silence latent, mask 1.
//   the timbre row of the condition (set_text): the reference's, set_audio_reference.
// The pipeline samples the encoder's distribution (a standard deviation of 3e-4 against latents of rms 1) from
// torch's global generator; the mean is taken here, so a source's latents do not depend on the seed and are kept.
void Engine::set_audio_source(const float* audio, size_t samples, AudioTask task, float start, float end, int frames) {
    Impl& m = *impl_;
    if (m.sa3) {
        // Stable Audio 3: the source through the autoencoder's encoder (cut or padded with silence to the song's
        // frames, rounded up to whole chunks of two latents), then an init audio's latents (Cover: noised to the
        // strength's level, the steps from it) or an inpaint's local condition (Repaint: [mask | masked latents] a
        // frame, mask 1 where the source is kept: outside the window and before the song's seconds)
        m.sa3_init.clear();
        m.sa3_local.clear();
        if (task != AudioTask::Cover) m.sa3_sigma_max = 1.f;
        if (audio == nullptr || task == AudioTask::Text) return;
        if (frames <= 0) throw std::runtime_error("the song has no frames");
        const size_t hop = m.bundle.at("audio").at("hop").get<size_t>(), ch = static_cast<size_t>(audio_channels());
        const size_t enc_frames = (static_cast<size_t>(frames) + 1) / 2 * 2, n = enc_frames * hop;
        const uint64_t key = Impl::hash_bytes(audio, samples * ch * sizeof(float), enc_frames);
        if (key != m.audio_encoded_key || m.audio_encoded.empty()) {
            std::vector<float> clip(n * ch, 0.f);
            std::copy_n(audio, std::min(samples, n) * ch, clip.data());
            m.audio_encoded = m.parts.sa3_vae->encode(clip.data(), n);
            m.audio_encoded_key = key;
            sa3::dump("encoded.f32", m.audio_encoded.data(), m.audio_encoded.size());
        }
        if (m.low_memory) m.parts.sa3_vae.release();
        const size_t lc = 256, L = static_cast<size_t>(frames);
        std::vector<float> lat(m.audio_encoded.begin(), m.audio_encoded.begin() + static_cast<std::ptrdiff_t>(L * lc));
        if (task == AudioTask::Cover) {
            m.sa3_init = std::move(lat);
            return;
        }
        const double sr = audio_sample_rate();
        const int64_t s0 = static_cast<int64_t>(std::max(0.0, static_cast<double>(start)) * sr);
        const int64_t s1 = end <= 0.f ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(static_cast<double>(end) * sr);
        const int64_t valid = static_cast<int64_t>(audio_samples(m.sa3_seconds));
        m.sa3_local.assign(L * (lc + 1), 0.f);
        for (size_t f = 0; f < L; ++f) {
            const int64_t at = static_cast<int64_t>(f * hop);          // nearest: the latent's first sample
            const float keep = (at >= s0 && at < s1) || at >= valid ? 0.f : 1.f;
            float* row = m.sa3_local.data() + f * (lc + 1);
            row[0] = keep;
            for (size_t c = 0; c < lc; ++c) row[1 + c] = lat[f * lc + c] * keep;
        }
        return;
    }
    m.audio_src.clear();
    m.audio_mask.clear();
    if (audio == nullptr || task == AudioTask::Text) return;
    if (!audio_encodes()) throw std::runtime_error("the model has no audio encoder (export_oobleck.py --encoder)");
    if (task == AudioTask::Cover && !audio_covers())
        throw std::runtime_error("the model has no audio tokenizer (export_acestep_codes.py)");
    const size_t ch = m.parts.acestep_text->channels(), have = static_cast<size_t>(audio_source_frames(samples));
    if (have == 0 || frames <= 0) throw std::runtime_error("the source audio is shorter than a latent frame");
    const size_t L = static_cast<size_t>(frames);
    // the source's latents, and a cover's, of the last source
    const uint64_t key = Impl::hash_bytes(audio, samples * m.parts.audio_vae->audio_channels() * sizeof(float));
    if (key != m.audio_encoded_key || m.audio_encoded.size() != have * ch) {
        m.audio_encoded = m.parts.audio_encoder->latents(audio, have * m.parts.audio_vae->hop());
        m.audio_encoded_key = key;
        m.audio_cover.clear();
        if (m.audio_encoded.size() != have * ch) throw std::runtime_error("the audio encoder's latents are not the model's");
    }
    if (task == AudioTask::Cover && m.audio_cover.empty()) {
        const std::vector<float>& silence = m.parts.acestep_text->silence_latent();
        m.audio_cover = m.parts.audio_codes->cover(m.audio_encoded.data(), have, silence.data(),
                                                   m.parts.acestep_text->silence_frames());
        if (m.audio_cover.size() != have * ch) throw std::runtime_error("the cover's latents are not the source's");
    }
    if (m.low_memory) {
        m.parts.audio_encoder.release();
        m.parts.audio_codes.release();
    }
    m.audio_src = m.parts.acestep_text->silence(L);
    m.audio_mask.assign(L, 1);
    const size_t held = std::min(have, L);
    if (task == AudioTask::Cover) {
        std::copy_n(m.audio_cover.data(), held * ch, m.audio_src.data());
        return;
    }
    // the base model's: the source's latents as they are, mask 1 everywhere (extract, complete) or outside the window
    // 0 (lego: the window is made anew over the whole source, which is not cleared in it as a repaint's is)
    if (task == AudioTask::Extract || task == AudioTask::Complete || task == AudioTask::Lego) {
        std::copy_n(m.audio_encoded.data(), held * ch, m.audio_src.data());
        if (task != AudioTask::Lego) return;
        const double lps = m.bundle.at("audio").at("latents_per_second").get<double>();
        const size_t s = std::min(static_cast<size_t>(std::max(0.0, static_cast<double>(start) * lps)), L - 1);
        const size_t e = end <= 0.f ? L : std::min(std::max(static_cast<size_t>(static_cast<double>(end) * lps), s + 1), L);
        for (size_t f = 0; f < held; ++f)
            if (f < s || f >= e) m.audio_mask[f] = 0;
        return;
    }
    // the window, as the pipeline clamps it, over the song's frames
    const double lps = m.bundle.at("audio").at("latents_per_second").get<double>();
    const size_t s = std::min(static_cast<size_t>(std::max(0.0, static_cast<double>(start) * lps)), L - 1);
    const size_t e = end <= 0.f ? L : std::min(std::max(static_cast<size_t>(static_cast<double>(end) * lps), s + 1), L);
    for (size_t f = 0; f < held; ++f) {
        if (f >= s && f < e) continue;
        std::copy_n(m.audio_encoded.data() + f * ch, ch, m.audio_src.data() + f * ch);
        m.audio_mask[f] = 0;
    }
}

void Engine::set_audio_reference(const float* audio, size_t samples) {
    Impl& m = *impl_;
    if (audio == nullptr || samples == 0) {
        m.audio_timbre.clear();
        m.audio_timbre_key = 0;
        return;
    }
    if (!audio_encodes()) throw std::runtime_error("the model has no audio encoder (export_oobleck.py --encoder)");
    const size_t ac = m.parts.audio_vae->audio_channels();
    const uint64_t key = Impl::hash_bytes(audio, samples * ac * sizeof(float));
    if (key == m.audio_timbre_key && !m.audio_timbre.empty()) return;
    // prepare_reference_audio_latents: whole copies up to 30 s, then three segments of 10 s
    const size_t seg = 10 * static_cast<size_t>(m.parts.audio_vae->sample_rate()), need = 3 * seg;
    const size_t total = samples < need ? samples * ((need + samples - 1) / samples) : samples;
    const size_t starts[3] = {0, total / 3, total > seg ? total - seg : 0};
    std::vector<float> clip(need * ac);
    for (size_t part = 0; part < 3; ++part)
        for (size_t i = 0; i < seg; ++i)
            std::copy_n(audio + (starts[part] + i) % samples * ac, ac, clip.data() + (part * seg + i) * ac);
    const std::vector<float> latents = m.parts.audio_encoder->latents(clip.data(), need);
    if (m.low_memory) m.parts.audio_encoder.release();
    const size_t ch = m.parts.acestep_text->channels();
    m.audio_timbre = m.parts.acestep_text->timbre(latents, latents.size() / ch);
    m.audio_timbre_key = key;
}

// A song's tokens: each LAT row is [noisy frame 2t | noisy frame 2t + 1 | context frame 2t | context frame 2t + 1 |
// 1.0 | ..] (acestep_pipeline.py), a frame's context [source latent frame | chunk mask]: text2music's are the silence
// latent and ones, a song from audio has its own (set_audio_source); a frame past the song's (an odd count) is the
// pipeline's zero padding: all of it zero.
void Engine::Impl::write_audio_context(Res& r) {
    const json& au = r.sched.at("inputs").at("audio");
    const size_t per = au.at("frames_per_token").get<size_t>(), ch = au.at("channels").get<size_t>();
    const size_t ctx0 = au.at("context").at(0).get<size_t>();
    Buf& lat = buf(r, r.sched.at("inputs").at("latents").get<std::string>());
    auto* x = lat.bo.map<uint16_t*>();
    const size_t frames = static_cast<size_t>(audio_frames);
    if (!audio_src.empty() && (audio_src.size() != frames * ch || audio_mask.size() != frames))
        throw std::runtime_error("the source audio was set for a song of another length");
    const std::vector<float> silence = audio_src.empty() ? parts.acestep_text->silence(frames) : std::vector<float>();
    const std::vector<float>& src = audio_src.empty() ? silence : audio_src;
    const uint16_t one = schedule::bf16_bits(1.f);
    for (int t = 0; t < r.tokens(); ++t)
        for (size_t k = 0; k < per; ++k) {
            const size_t f = static_cast<size_t>(t) * per + k;
            uint16_t* row = x + static_cast<size_t>(t) * r.C;
            uint16_t* c = row + ctx0 + k * 2 * ch;
            if (f < frames) {
                const uint16_t mask = audio_mask.empty() || audio_mask[f] ? one : 0;
                for (size_t i = 0; i < ch; ++i) c[i] = schedule::bf16_bits(src[f * ch + i]);
                for (size_t i = 0; i < ch; ++i) c[ch + i] = mask;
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

// Stable Audio 3: the seconds' global vector (to_global_embed) into the host tensor the modulation reads
void Engine::Impl::write_sa3_global() {
    const json& e = host_index.at(bundle.at("text").at("global").get<std::string>());
    const size_t n = static_cast<size_t>(checked_elements(e.at("shape"), "sa3 global"));
    const size_t at = e.at("offset").get<size_t>();
    if (!in_range(at, n * 4, host_tensors.size())) throw std::runtime_error("the seconds' host tensor is outside the host tensors");
    const std::vector<float> g = parts.sa3_text->global(sa3_seconds);
    sa3::dump("global.f32", g.data(), g.size());
    if (g.size() != n) throw std::runtime_error("the seconds' global vector is not the model's");
    if (std::memcmp(host_tensors.data() + at, g.data(), n * 4) != 0) {
        std::memcpy(host_tensors.data() + at, g.data(), n * 4);
        ++host_version;
    }
}

// Stable Audio 3: block j's to_local_embed of the local condition in its buffer's rows of the frames, zero rows after
// (the padding and the memory tokens: the pipeline left-pads it); text to audio's condition is zeros, one row for all
void Engine::Impl::write_sa3_local(Res& r) {
    const json& lo = r.sched.at("inputs").at("local");
    const size_t T = static_cast<size_t>(r.tokens()), ld = lo.at("ld").get<size_t>();
    const std::string key = r.key + " " + std::to_string(T) + " " +
                            std::to_string(sa3_local.empty() ? 0 : hash_bytes(sa3_local.data(), sa3_local.size() * 4));
    if (key == sa3_local_key) return;
    sa3_local_key.clear();
    if (!sa3_local.empty() && sa3_local.size() != T * 257) throw std::runtime_error("the inpaint was set for a song of another length");
    const std::vector<float> zero(257, 0.f);
    for (size_t j = 0; j < lo.at("buffers").size(); ++j) {
        Buf& b = buf(r, lo.at("buffers")[j].get<std::string>());
        if (T * ld * 2 > b.bytes) throw std::runtime_error("the song's frames do not fit the local embedding's buffer");
        const std::vector<float> le = sa3_local.empty() ? parts.sa3_text->local(j, zero.data(), 1)
                                                        : parts.sa3_text->local(j, sa3_local.data(), T);
        if (le.size() < ld) throw std::runtime_error("the local embedding is not the model's");
        if (j == 0) sa3::dump("local0.f32", le.data(), le.size());
        auto* x = b.bo.map<uint16_t*>();
        std::memset(x, 0, b.bytes);
        for (size_t f = 0; f < T; ++f) {
            const float* src = le.data() + (sa3_local.empty() ? 0 : f * ld);
            for (size_t c = 0; c < ld; ++c) x[f * ld + c] = schedule::bf16_bits(src[c]);
        }
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    sa3_local_key = key;
}

// The memory tokens' rows of LAT: row `row` + i has 1.0 at column `column` + i (x_emb's weight rows of the tokens)
void Engine::Impl::write_memory_rows(Res& r) {
    const json& in = r.sched.at("inputs");
    if (!in.contains("memory")) return;
    const json& mem = in.at("memory");
    const size_t row = mem.at("row").get<size_t>(), rows = mem.at("rows").get<size_t>(), col = mem.at("column").get<size_t>();
    Buf& lat = buf(r, in.at("latents").get<std::string>());
    const size_t C = static_cast<size_t>(r.C);
    if (col + rows > C || (row + rows) * C * 2 > lat.bytes) throw std::runtime_error("the schedule's memory rows are outside its latents");
    auto* x = lat.bo.map<uint16_t*>();
    for (size_t i = 0; i < rows; ++i) {
        std::memset(x + (row + i) * C, 0, C * 2);
        x[(row + i) * C + col + i] = schedule::bf16_bits(1.f);
    }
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
    if (m.sa3) {
        // Stable Audio 3: the last step's latents as the host made them (fp32; the NPU's LAT holds them in bf16), a
        // frame a row, through the autoencoder on the CPU, cut to the song's seconds
        const size_t frames = static_cast<size_t>(m.audio_frames), lc = 256, C = static_cast<size_t>(r.C);
        const bool host = m.on_host() && m.host_x0.size() >= frames * C;
        std::vector<float> lat(frames * lc);
        for (size_t f = 0; f < frames; ++f)
            std::memcpy(lat.data() + f * lc, (host ? m.host_x0.data() : m.lat_now.data()) + f * C, lc * 4);
        if (on_phase && !on_phase("vae", 0, 0)) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        sa3::dump("latents.f32", lat.data(), lat.size());
        m.audio_out = m.parts.sa3_vae->decode(lat.data(), frames, Impl::hash_bytes(lat.data(), lat.size() * 4));
        sa3::dump("audio.f32", m.audio_out.data(), m.audio_out.size());
        const size_t keep = m.sa3_seconds > 0.f ? static_cast<size_t>(static_cast<double>(m.sa3_seconds) *
                                                                      m.bundle.at("audio").at("sample_rate").get<double>()) * 2
                                                : m.audio_out.size();
        if (keep < m.audio_out.size()) m.audio_out.resize(keep);
        // clamped to [-1, 1], not normalized (audio.cpp's Stable Audio output)
        for (float& s : m.audio_out) s = std::clamp(s, -1.f, 1.f);
        t.phases.emplace_back("vae", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else if (m.sfx) {
        // MOSS-SoundEffect v2: the canvas's frames (a frame a row, the host's fp32 latents when it made the steps)
        // through the DAC decoder, its first sfx_seconds (mono; tanh as the decoder's own last op)
        const size_t frames = static_cast<size_t>(m.audio_frames), lc = mosssfx::Dac::kLatent, C = static_cast<size_t>(r.C);
        const bool host = m.on_host() && m.host_x0.size() >= frames * C;
        std::vector<float> lat(frames * lc);
        for (size_t f = 0; f < frames; ++f)
            std::memcpy(lat.data() + f * lc, (host ? m.host_x0.data() : m.lat_now.data()) + f * C, lc * 4);
        if (on_phase && !on_phase("vae", 0, 0)) throw Cancelled();
        const auto t0 = std::chrono::steady_clock::now();
        const double rate = m.bundle.at("audio").at("sample_rate").get<double>();
        const size_t want = static_cast<size_t>(std::llround(static_cast<double>(m.sfx_seconds) * rate));
        const size_t samples = std::min(frames * mosssfx::Dac::kHop, std::max<size_t>(1, want));
        m.audio_out = m.parts.sfx_dac->decode(lat.data(), frames, samples);
        if (m.low_memory) m.parts.sfx_dac.release();
        t.phases.emplace_back("vae", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else if (m.audio) {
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
            // is 2 x 2 latent pixels); its audio rows below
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
        if (m.parts.h3v_audio) {
            // MiniMax-H3-Video's sound: the audio segment's last 2 A rows (outputs "audio": the left channel's A
            // latents, then the right's), 32 latent values each, through the audio decoder on the CPU (the video's
            // decoder let go of first in low memory mode)
            if (m.low_memory) m.parts.h3v_vae.release();
            const json& a = r.sched.at("outputs").at("audio");
            const size_t A = static_cast<size_t>(h3v::audio_latents(m.video_frames));
            const size_t a_row = a.contains("row") ? a.at("row").get<size_t>() : a.at("end").get<size_t>() - 2 * A;
            if ((a.contains("rows") && a.at("rows").get<size_t>() != 2 * A) ||
                (a_row + 2 * A) * static_cast<size_t>(r.C) > m.lat_now.size())
                throw std::runtime_error("the schedule's audio rows are not the video's");
            const auto t1 = std::chrono::steady_clock::now();
            m.video_audio_out = m.parts.h3v_audio->decode(m.lat_now.data() + a_row * r.C, A, static_cast<size_t>(r.C));
            t.phases.emplace_back("vae_audio", std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
        }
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

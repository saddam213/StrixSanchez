// MagpieTTS Multilingual 357M (NVIDIA's; audio.cpp's magpie_tts family) from audio.cpp's GGUF: speech in 5 baked voices
// and 13 languages. Everything on the CPU (the reasons are in the README's "MagpieTTS" section).
//
//   text      magpie_text.hpp (audio.cpp's tokenizer_text.cpp): the text cut in chunks of 300 code points (100 for zh
//             and ko, Default mode), each chunk's token ids, each chunk spoken alone and the audio joined; live
//             (Request::on_audio) a chunk is a sentence
//   encoder   the text embedding plus learned positions, 6 causal layers (LayerNorm without bias, self-attention of 12
//             heads of 64, a causal conv feed-forward of kernel 3 with GELU (tanh)), the final LayerNorm
//   decoder   12 causal layers at 768 over the voice's 217 baked context rows and the audio frames so far (each the mean
//             of its 16 stacked codes' embeddings; 2 frames of 8 codebooks a step), with learned positions: self-attention,
//             cross-attention to the text (one head of 128; the text's keys and values cached per chunk, as fp16 as audio.cpp
//             caches them), a feed-forward of kernel 1. Classifier-free guidance is a batch of two: the second sequence has
//             no text (its cross-attention's memory is one zero row, so it adds nothing). The attention prior: after a
//             step, the cross-attention of layers 4, 5, 8 and 9 (the last row, averaged) picks the text position being
//             read (within 6 ahead of the last), and the next step multiplies the cross-attention of layers 2 to 10 by a
//             prior of 1 around it and 0.1 elsewhere, renormalised. As audio.cpp, every step runs the whole sequence again
//             with that step's prior on every row (no cache across steps for the layers the prior changes)
//   local     per step the 16 codes one by one by a 2-layer causal transformer (kernel-1 feed-forward) from the decoder's
//             last hidden state, then each code's embedding; logits guided (2.5 cond - 1.5 uncond), the special codes but
//             the end masked (the end too in the first 2 steps), top-k 80, temperature 0.6, a draw that is audio.cpp's
//             emulation of torch.multinomial on the CPU generator (the request's seed, the call counted from the chunk's
//             start); the end of speech when any sampled code or any code of the decoder head's guided argmax is the end
//             code after the third step, at most 250 steps (500 frames)
//   codec     NanoCodec (nano_codec.hpp): 8 FSQ codebooks a frame, 1024 samples a frame at 22.05 kHz
#include "speech_magpie.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "magpie_text.hpp"
#include "nano_codec.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using cpu_decoder::DLinear;
using cpu_text::avector;
using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

// ---------------------------------------------------------------------------------------------------- the draw

// audio.cpp's TorchCpuMt19937 (PyTorch's CPU generator) and its exponential draws (hf_sampler.cpp)
class TorchMt {
public:
    explicit TorchMt(uint64_t seed) {
        s_[0] = static_cast<uint32_t>(seed & 0xffffffffU);
        for (int i = 1; i < 624; ++i) s_[i] = 1812433253U * (s_[i - 1] ^ (s_[i - 1] >> 30U)) + static_cast<uint32_t>(i);
        left_ = 1;
        next_ = 0;
    }
    uint32_t random() {
        if (--left_ == 0) twist();
        ++used_;
        uint32_t y = s_[next_++];
        y ^= y >> 11U;
        y ^= (y << 7U) & 0x9d2c5680U;
        y ^= (y << 15U) & 0xefc60000U;
        y ^= y >> 18U;
        return y;
    }
    float exponential() {
        const uint64_t hi = random(), lo = random();
        const uint64_t mask = (uint64_t{1} << 53) - 1U;
        const double u = static_cast<double>(((hi << 32U) | lo) & mask) * (1.0 / static_cast<double>(uint64_t{1} << 53));
        return static_cast<float>(-std::log1p(-u));
    }
    // to the stream position of n 32-bit draws from the seed (only forward)
    void seek(uint64_t n) {
        while (used_ < n) (void)random();
    }
    uint64_t used() const { return used_; }

private:
    static uint32_t tw(uint32_t a, uint32_t b) { return (((a & 0x80000000U) | (b & 0x7fffffffU)) >> 1U) ^ ((b & 1U) ? 0x9908b0dfU : 0U); }
    void twist() {
        uint32_t* p = s_.data();
        left_ = 624;
        next_ = 0;
        for (int i = 624 - 397 + 1; --i != 0; ++p) *p = p[397] ^ tw(p[0], p[1]);
        for (int i = 397; --i != 0; ++p) *p = p[397 - 624] ^ tw(p[0], p[1]);
        *p = p[397 - 624] ^ tw(p[0], s_[0]);
    }
    std::array<uint32_t, 624> s_{};
    int left_ = 1;
    uint32_t next_ = 0;
    uint64_t used_ = 0;
};

// ---------------------------------------------------------------------------------------------------- the prior

struct PriorState {
    int64_t text_len = 0, last = 1;
    std::vector<int64_t> counts;
    std::vector<float> prior;
    bool ended = false;

    void reset(int64_t n) {
        text_len = std::max<int64_t>(0, n);
        last = std::min<int64_t>(1, std::max<int64_t>(0, text_len - 1));
        counts.assign(static_cast<size_t>(text_len), 0);
        prior.clear();
        ended = false;
    }

    // runtime.cpp's AttentionPriorState::update (the finished tracking is ignored by the model's config)
    void update(int64_t step, int64_t start_after, int64_t sink, int64_t window, float eps, const std::vector<float>& scores) {
        if (step < start_after || text_len <= 0 || static_cast<int64_t>(scores.size()) != text_len) return;
        int64_t s0 = std::clamp<int64_t>(last, 0, text_len - 1);
        if (s0 < static_cast<int64_t>(counts.size()) && counts[static_cast<size_t>(s0)] >= sink) s0 = std::min<int64_t>(s0 + 1, text_len - 1);
        int64_t att = text_len - 1;
        const int64_t we = std::min<int64_t>(s0 + std::max<int64_t>(0, window), text_len - 3);
        if (we > s0) {
            att = s0;
            float best = scores[static_cast<size_t>(s0)];
            for (int64_t i = s0 + 1; i < we; ++i)
                if (scores[static_cast<size_t>(i)] > best) {
                    best = scores[static_cast<size_t>(i)];
                    att = i;
                }
        }
        last = std::clamp<int64_t>(att, 0, text_len - 1);
        if (last < static_cast<int64_t>(counts.size())) ++counts[static_cast<size_t>(last)];
        prior.assign(static_cast<size_t>(text_len), eps);
        if (text_len <= 5) {
            std::fill(prior.begin(), prior.end(), 1.0f);
        } else {
            prior[static_cast<size_t>(std::max<int64_t>(1, last - 1))] = 1.0f;
            prior[static_cast<size_t>(last)] = 1.0f;
            for (int64_t o = 1; o <= window; ++o) prior[static_cast<size_t>(std::min<int64_t>(last + o, text_len - 1))] = 1.0f;
        }
        for (int64_t i = 0; i < static_cast<int64_t>(counts.size()); ++i)
            if (counts[static_cast<size_t>(i)] >= sink) std::fill(prior.begin(), prior.begin() + std::min<int64_t>(i + 1, text_len), eps);
    }
};

// ---------------------------------------------------------------------------------------------------- the model

struct Layer {
    std::vector<float> ln_self, ln_xq, ln_xm, ln_ff;
    DLinear qkv, o, xq, xkv, xo, ff1, ff2;
};

struct Stack {
    std::vector<Layer> layers;
    std::vector<float> pos, norm_out;               // pos [max][dim]
    size_t kernel = 1;
};

class MagpieModel final : public NeuTts {
public:
    explicit MagpieModel(std::shared_ptr<const gguf::File> gp)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json c = json::parse(text_of(g, "config.json"));
        D_ = c.at("embedding_dim").get<size_t>();
        const json& dec = c.at("decoder");
        heads_ = dec.at("sa_n_heads").get<size_t>();
        xheads_ = dec.value("xa_n_heads", 1);
        xhd_ = dec.value("xa_d_head", 128);
        ctx_len_ = c.at("baked_context_length").get<size_t>();
        speakers_ = c.at("baked_speakers").get<size_t>();
        codebooks_ = c.at("audio_codebooks").get<size_t>();
        stack_ = c.value("frame_stacking_factor", 1);
        V_ = c.at("audio_vocab_size").get<size_t>();
        codebook_size_ = c.value("codebook_size", static_cast<int>(V_) - 8);
        local_heads_ = c.at("local_transformer_n_heads").get<size_t>();
        if (c.contains("inference_parameters")) {
            const json& p = c.at("inference_parameters");
            max_steps_ = p.value("max_decoder_steps", max_steps_);
            min_frames_ = p.value("min_generated_frames", min_frames_);
            sink_ = p.value("attention_sink_threshold", sink_);
            window_ = p.value("attention_prior_lookahead_window", window_);
            start_prior_ = p.value("start_prior_after_n_audio_steps", start_prior_);
            temperature_ = p.value("temperature", temperature_);
            top_k_ = p.value("topk", top_k_);
            guidance_ = p.value("cfg_scale", guidance_);
            eps_ = p.value("attention_prior_epsilon", eps_);
            apply_prior_ = p.value("apply_attention_prior", apply_prior_);
            if (p.contains("apply_prior_to_layers")) prior_layers_ = p.at("apply_prior_to_layers").get<std::vector<int64_t>>();
            if (p.contains("estimate_alignment_from_layers")) align_layers_ = p.at("estimate_alignment_from_layers").get<std::vector<int64_t>>();
        }
        if (const char* v = std::getenv("STRIXFLOW_MAGPIE_TEMPERATURE"); v && *v) temperature_ = static_cast<float>(std::atof(v));
        if (g.has_file("speakers.json")) {
            const json s = json::parse(text_of(g, "speakers.json"));
            int64_t mx = -1;
            for (const auto& [k, v] : s.items()) mx = std::max<int64_t>(mx, v.get<int64_t>());
            speaker_names_.assign(static_cast<size_t>(mx + 1), "");
            for (const auto& [k, v] : s.items()) speaker_names_[static_cast<size_t>(v.get<int64_t>())] = k;
        }
        if (D_ % heads_ || D_ % local_heads_ || V_ != codebook_size_ + 8 || c.at("baked_context_dim").get<size_t>() != D_)
            throw std::runtime_error("magpie: an unsupported configuration");
        // weights
        text_emb_ = g.floats("model/text_embedding.weight");
        n_text_ = text_emb_.size() / D_;
        enc_ = stack("model/encoder", 6, 3, false);
        dec_ = stack("model/decoder", dec.at("n_layers").get<size_t>(), 1, true);
        local_ = stack("model/local_transformer", c.at("local_transformer_n_layers").get<size_t>(), 1, false);
        final_ = cpu_decoder::make_linear(pool_, g, {{"model/final_proj.weight", codebooks_ * stack_ * V_}}, D_, true, "model/final_proj.bias");
        for (size_t i = 0; i < codebooks_ * stack_; ++i) {
            const std::string n = "model/audio_embeddings." + std::to_string(i) + ".weight";
            audio_emb_.push_back(g.floats(n, V_ * D_));
            const std::string o = "model/local_transformer_out_projections." + std::to_string(i);
            local_out_.push_back(lin_padded(o + ".weight", o + ".bias", V_));
        }
        // the codec
        nano_codec::Config cc;
        const json cj = json::parse(text_of(g, "codec_config.json"));
        cc.sample_rate = cj.value("sample_rate", 22050);
        if (cj.contains("audio_decoder")) {
            const json& ad = cj.at("audio_decoder");
            cc.base_channels = ad.value("base_channels", cc.base_channels);
            cc.input_dim = ad.value("input_dim", cc.input_dim);
            if (ad.contains("up_sample_rates")) cc.rates = ad.at("up_sample_rates").get<std::vector<size_t>>();
        }
        cc.codebooks = codebooks_;
        const auto ints = [&](const std::string& n) {
            const gguf::Tensor& t = g.tensor(n);
            if (t.type != 26) throw std::runtime_error("magpie: " + n + " is not int32");
            std::vector<int32_t> v(t.count());
            std::memcpy(v.data(), g.data(t), v.size() * 4);
            return v;
        };
        cc.levels = ints("codec/vector_quantizer.fsqs.0.num_levels");
        cc.base = ints("codec/vector_quantizer.fsqs.0.dim_base_index");
        codec_ = std::make_unique<nano_codec::Decoder>(cc, [&](const std::string& n, size_t count) { return g.floats("codec/" + n, count); });
        // the text front end
        front_ = std::make_unique<magpie_text::FrontEnd>([this](const std::string& n) { return g_->has_file(n) ? text_of(*g_, n) : std::string(); },
                                                         g.strings("audiocpp.embedded_files.names"));
        info_.model = "magpie_tts";
        info_.sample_rate = codec_->sample_rate();
        info_.flags = kPresets | kLanguage | kGuidance;
        info_.default_guidance = guidance_;
        for (size_t i = 0; i < speakers_; ++i) {
            const std::string n = i < speaker_names_.size() && !speaker_names_[i].empty() ? speaker_names_[i] : std::to_string(i);
            info_.voices += (info_.voices.empty() ? "" : "\n") + n;
        }
        info_.default_voice = speaker_names_.empty() ? "0" : speaker_names_[0];
        for (const auto& l : magpie_text::languages()) info_.languages += (info_.languages.empty() ? "" : "\n") + l;
        if (timing()) std::fprintf(stderr, "  timing magpie: loaded in %.2f s (codec %.2f GB)\n", since(t0), codec_->bytes() / 1e9);
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const size_t n = plan(r).chunks.size();
        return n * static_cast<size_t>(max_steps_ / stack_) * stack_ * codec_->hop() + (r.on_audio ? Output::pauses_bound(n, info_.sample_rate) : 0);
    }

    std::vector<float> generate(const Request& r, const Progress& report) override {
        const Plan p = plan(r);
        Output out(r, info_.sample_rate, live_rate_);
        const Progress progress = out.following(report);
        if (out.live()) {
            std::vector<double> seconds;
            for (const Chunk& c : p.chunks) seconds.push_back(c.seconds);
            out.expect(std::move(seconds), true);
        }
        const int steps = static_cast<int>(max_steps_ / stack_);
        for (size_t i = 0; i < p.chunks.size(); ++i) {
            std::vector<float> a;
            // live: a sentence that does not end, or says nothing, is made again
            for (int attempt = 0; attempt < out.attempts(); ++attempt) {
                const auto t0 = Clock::now();
                out.begin(false);
                const bool last = attempt + 1 == out.attempts();
                bool ended = false;
                const std::vector<int32_t> codes = speak(p.chunks[i].ids, p, Output::seed_of(p.seed, attempt), progress, static_cast<int>(i) * steps,
                                                         static_cast<int>(p.chunks.size()) * steps, out.most(attempt), ended);
                const double lm_s = since(t0);
                const auto t1 = Clock::now();
                const size_t frames = codes.size() / codebooks_;
                if (!last && !ended) {
                    if (timing()) std::fprintf(stderr, "  timing magpie: chunk %zu does not end after %zu frames in %.2f s: made again\n", i, frames, lm_s);
                    continue;
                }
                a = codec_->decode(codes.data(), frames, [&] {
                    return !progress || progress("decode", static_cast<int>(i), static_cast<int>(p.chunks.size()));
                });
                if (a.empty() && frames) throw Cancelled();
                if (timing())
                    std::fprintf(stderr, "  timing magpie: chunk %zu, %zu text tokens, %zu frames in %.2f s, %.2f s of audio decoded in %.2f s\n", i,
                                 p.chunks[i].ids.size(), frames, lm_s, a.size() / static_cast<double>(codec_->sample_rate()), since(t1));
                if (last || out.spoken(a)) break;
            }
            out.add(a);
            out.end(kPauses.after(p.chunks[i].after));
        }
        return out.take();
    }

private:
    static constexpr Pauses kPauses{0.7, 0.2, 0.7};

    struct Chunk {
        std::vector<int32_t> ids;
        text_chunking::Break after = text_chunking::Break::End;
        double seconds = 0;                          // about, live
    };
    struct Plan {
        std::vector<Chunk> chunks;
        size_t speaker = 0;
        float guidance = 2.5f;
        uint64_t seed = 0;
    };

    Plan plan(const Request& r) const {
        if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::invalid_argument("MagpieTTS requires text");
        if (!r.voice_audio.empty()) throw std::invalid_argument("MagpieTTS speaks in its baked voices only (no cloning)");
        if (!r.instruction.empty()) throw std::invalid_argument("MagpieTTS takes no instruction");
        Plan p;
        p.speaker = 0;
        if (!r.voice.empty() && r.voice != "default") {
            bool found = false;
            for (size_t i = 0; i < speaker_names_.size(); ++i)
                if (speaker_names_[i] == r.voice) {
                    p.speaker = i;
                    found = true;
                }
            if (!found) {
                size_t used = 0;
                long long v = -1;
                try {
                    v = std::stoll(r.voice, &used);
                } catch (...) {
                    used = 0;
                }
                if (used != r.voice.size() || v < 0 || static_cast<size_t>(v) >= speakers_)
                    throw std::invalid_argument("Unknown MagpieTTS voice " + r.voice);
                p.speaker = static_cast<size_t>(v);
            }
        }
        const std::string lang = magpie_text::normalize_language(r.language);
        const auto& langs = magpie_text::languages();
        if (std::find(langs.begin(), langs.end(), lang) == langs.end()) throw std::invalid_argument("MagpieTTS does not speak " + r.language);
        p.guidance = r.guidance >= 0.f ? r.guidance : guidance_;
        if (!std::isfinite(p.guidance)) throw std::invalid_argument("MagpieTTS guidance must be finite");
        p.seed = r.seed;
        if (r.on_audio) {
            // a sentence within the budget is one chunk of tokenize()'s
            for (const auto& piece : text_chunking::live_pieces(r.text, magpie_text::FrontEnd::budget(lang), text_chunking::Mode::Default))
                for (auto& ids : front_->tokenize(piece.text, lang)) p.chunks.push_back({std::move(ids), piece.after, text_chunking::piece_seconds_of(piece.text)});
        } else {
            for (auto& ids : front_->tokenize(r.text, lang)) p.chunks.push_back({std::move(ids)});
        }
        for (const Chunk& ch : p.chunks)
            for (const int32_t id : ch.ids)
                if (id < 0 || static_cast<size_t>(id) >= n_text_) throw std::runtime_error("magpie: a text token is out of the vocabulary");
        return p;
    }

    // ---- weights
    DLinear lin(const std::string& name, size_t out, size_t in) {
        const gguf::Tensor& t = g_->tensor(name);
        return cpu_decoder::make_linear(pool_, *g_, {{name, out}}, in, t.type == gguf::kQ8_0);
    }
    // A Linear whose outputs are padded to a multiple of 16 (zero rows) with its bias
    DLinear lin_padded(const std::string& w, const std::string& b, size_t out) {
        const size_t padded = (out + 15) / 16 * 16;
        if (padded == out) return cpu_decoder::make_linear(pool_, *g_, {{w, out}}, D_, g_->tensor(w).type == gguf::kQ8_0, b);
        std::vector<float> f = g_->floats(w, out * D_);
        f.resize(padded * D_, 0.f);
        std::vector<float> bias = g_->floats(b, out);
        bias.resize(padded, 0.f);
        return cpu_decoder::make_linear(pool_, f, padded, D_, std::move(bias));
    }
    // A conv feed-forward weight [out][in][k] as a Linear over the k rows' inputs side by side (oldest first)
    DLinear conv_lin(const std::string& name, size_t out, size_t in, size_t k) {
        if (k == 1) return lin(name, out, in);
        const std::vector<float> w = g_->floats(name, out * in * k);
        std::vector<float> f(out * in * k);
        for (size_t o = 0; o < out; ++o)
            for (size_t i = 0; i < in; ++i)
                for (size_t j = 0; j < k; ++j) f[o * in * k + j * in + i] = w[(o * in + i) * k + j];
        return cpu_decoder::make_linear(pool_, f, out, in * k);
    }
    Stack stack(const std::string& p, size_t layers, size_t kernel, bool cross) {
        Stack s;
        s.kernel = kernel;
        const size_t F = static_cast<size_t>(g_->tensor(p + ".layers.0.pos_ff.proj.conv.weight").shape.at(0));
        for (size_t l = 0; l < layers; ++l) {
            const std::string q = p + ".layers." + std::to_string(l) + ".";
            Layer L;
            L.ln_self = g_->floats(q + "norm_self.weight", D_);
            L.ln_ff = g_->floats(q + "norm_pos_ff.weight", D_);
            L.qkv = lin(q + "self_attention.qkv_net.weight", 3 * D_, D_);
            L.o = lin(q + "self_attention.o_net.weight", D_, D_);
            if (cross) {
                L.ln_xq = g_->floats(q + "norm_xattn_query.weight", D_);
                L.ln_xm = g_->floats(q + "norm_xattn_memory.weight", D_);
                L.xq = lin(q + "cross_attention.q_net.weight", xheads_ * xhd_, D_);
                L.xkv = lin(q + "cross_attention.kv_net.weight", 2 * xheads_ * xhd_, D_);
                L.xo = lin(q + "cross_attention.o_net.weight", D_, xheads_ * xhd_);
            }
            L.ff1 = conv_lin(q + "pos_ff.proj.conv.weight", F, D_, kernel);
            L.ff2 = conv_lin(q + "pos_ff.o_net.conv.weight", D_, F, kernel);
            s.layers.push_back(std::move(L));
        }
        s.pos = g_->floats(p + ".position_embeddings.weight");
        if (g_->has_tensor(p + ".norm_out.weight")) s.norm_out = g_->floats(p + ".norm_out.weight", D_);
        return s;
    }

    // ---- row operations
    // y [rows, L.out] (+)= x [rows, L.in] (row stride ldx) W^T + b, x rounded to bf16 for the GEMM
    void gemm(const DLinear& L, const float* x, size_t rows, size_t ldx, float* y, size_t ldy, bool add = false) {
        xb_.resize(rows * L.in);
        const auto conv = [&](size_t r) { cpu_text::bf16_row(isa_, x + r * ldx, nullptr, 1.f, xb_.data() + r * L.in, L.in); };
        if (rows > 16) pool_.run(rows, conv);
        else
            for (size_t r = 0; r < rows; ++r) conv(r);
        cpu_decoder::gemm(pool_, isa_, rows, {{xb_.data(), L.in, &L, y, ldy, add}});
    }
    template <class Fn>
    void rows(size_t n, const Fn& fn) {
        if (n > 16) pool_.run(n, fn);
        else
            for (size_t r = 0; r < n; ++r) fn(r);
    }
    static void layer_norm(const float* x, const float* w, float* y, size_t n) {
        double s = 0, sq = 0;
        for (size_t i = 0; i < n; ++i) s += x[i];
        const double mean = s / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) sq += (x[i] - mean) * (x[i] - mean);
        const float m = static_cast<float>(mean), inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + 1e-5));
        for (size_t i = 0; i < n; ++i) y[i] = (x[i] - m) * inv * w[i];
    }
    static float gelu_tanh(float v) { return 0.5f * v * (1.f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v))); }

    // Causal self-attention of `seqs` sequences of T rows each: qkv [seqs T][3 D] (q | k | v) into ctx [seqs T][D]
    void self_attention(const float* qkv, size_t seqs, size_t T, size_t heads, float* ctx) {
        const size_t hd = D_ / heads, ld = 3 * D_;
        constexpr size_t QB = 16;
        const size_t qblocks = (T + QB - 1) / QB;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        pool_.run(seqs * heads * qblocks, [&](size_t job) {
            const size_t s = job / (heads * qblocks), h = job / qblocks % heads, qb = job % qblocks;
            thread_local std::vector<float> sc;
            sc.resize(T);
            const float* base = qkv + s * T * ld;
            for (size_t q = qb * QB; q < std::min(T, qb * QB + QB); ++q) {
                const float* qr = base + q * ld + h * hd;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t k = 0; k <= q; ++k) {
                    const float* kr = base + k * ld + D_ + h * hd;
                    float d = 0.f;
                    for (size_t e = 0; e < hd; ++e) d += qr[e] * kr[e];
                    sc[k] = d * scale;
                    mx = std::max(mx, sc[k]);
                }
                float z = 0.f;
                for (size_t k = 0; k <= q; ++k) z += (sc[k] = std::exp(sc[k] - mx));
                const float inv = 1.f / z;
                float* o = ctx + (s * T + q) * D_ + h * hd;
                std::fill(o, o + hd, 0.f);
                for (size_t k = 0; k <= q; ++k) {
                    const float p = sc[k] * inv;
                    const float* vr = base + k * ld + 2 * D_ + h * hd;
                    for (size_t e = 0; e < hd; ++e) o[e] += p * vr[e];
                }
            }
        });
    }

    // The conv feed-forward of a layer onto x [n rows] (sequences of T rows, causal within each)
    void feed_forward(const Stack& st, const Layer& L, float* x, size_t seqs, size_t T) {
        const size_t n = seqs * T, F = L.ff1.out, k = st.kernel;
        std::vector<float> h(n * D_);
        rows(n, [&](size_t r) { layer_norm(x + r * D_, L.ln_ff.data(), h.data() + r * D_, D_); });
        std::vector<float> f(n * F);
        if (k == 1) {
            gemm(L.ff1, h.data(), n, D_, f.data(), F);
            rows(n, [&](size_t r) {
                for (size_t i = 0; i < F; ++i) f[r * F + i] = gelu_tanh(f[r * F + i]);
            });
            gemm(L.ff2, f.data(), n, F, x, D_, true);
            return;
        }
        // causal kernel k: each row's input the k rows up to it (zeros before the sequence)
        std::vector<float> col(n * k * D_, 0.f);
        rows(n, [&](size_t r) {
            const size_t s = r / T, t = r % T;
            for (size_t j = 0; j < k; ++j) {
                const int64_t src = static_cast<int64_t>(t) - static_cast<int64_t>(k - 1 - j);
                if (src >= 0) std::memcpy(col.data() + (r * k + j) * D_, h.data() + (s * T + static_cast<size_t>(src)) * D_, D_ * 4);
            }
        });
        gemm(L.ff1, col.data(), n, k * D_, f.data(), F);
        rows(n, [&](size_t r) {
            for (size_t i = 0; i < F; ++i) f[r * F + i] = gelu_tanh(f[r * F + i]);
        });
        std::vector<float> col2(n * k * F, 0.f);
        rows(n, [&](size_t r) {
            const size_t s = r / T, t = r % T;
            for (size_t j = 0; j < k; ++j) {
                const int64_t src = static_cast<int64_t>(t) - static_cast<int64_t>(k - 1 - j);
                if (src >= 0) std::memcpy(col2.data() + (r * k + j) * F, f.data() + (s * T + static_cast<size_t>(src)) * F, F * 4);
            }
        });
        gemm(L.ff2, col2.data(), n, k * F, x, D_, true);
    }

    // The text encoder: tokens to [T][D]
    std::vector<float> encode(const std::vector<int32_t>& ids) {
        const size_t T = ids.size();
        std::vector<float> x(T * D_);
        for (size_t t = 0; t < T; ++t)
            for (size_t e = 0; e < D_; ++e) x[t * D_ + e] = text_emb_[static_cast<size_t>(ids[t]) * D_ + e] + enc_.pos[t * D_ + e];
        std::vector<float> h(T * D_), qkv(T * 3 * D_), ctx(T * D_);
        for (const Layer& L : enc_.layers) {
            rows(T, [&](size_t r) { layer_norm(x.data() + r * D_, L.ln_self.data(), h.data() + r * D_, D_); });
            gemm(L.qkv, h.data(), T, D_, qkv.data(), 3 * D_);
            self_attention(qkv.data(), 1, T, heads_, ctx.data());
            gemm(L.o, ctx.data(), T, D_, x.data(), D_, true);
            feed_forward(enc_, L, x.data(), 1, T);
        }
        if (!enc_.norm_out.empty()) rows(T, [&](size_t r) { layer_norm(x.data() + r * D_, enc_.norm_out.data(), x.data() + r * D_, D_); });
        return x;
    }

    static float fp16_round(float v) { return gguf::half_to_float(cpu_decoder::to_half(v)); }

    // A sequence's keys and values per decoder layer, [rows][D] each, and the rows they hold
    struct SeqKv {
        std::vector<std::vector<float>> k, v;
        size_t len = 0;
        void init(size_t layers, size_t cap, size_t d) {
            k.assign(layers, std::vector<float>(cap * d));
            v.assign(layers, std::vector<float>(cap * d));
            len = 0;
        }
    };

    // Decoder layer l over R new rows x [R][D] at positions kv.len .. of a sequence (the earlier rows' keys and values
    // in kv, the new rows' written after them): self-attention, the text cross-attention when cross (the prior when
    // given), the feed-forward; the last new row's cross-attention probabilities added into align (when non-null).
    void dec_layer(size_t l, float* x, size_t R, SeqKv& kv, bool cross, const std::vector<std::vector<float>>& keys,
                   const std::vector<std::vector<float>>& values, size_t text, const std::vector<float>* prior, float* align) {
        const Layer& L = dec_.layers[l];
        const size_t p0 = kv.len, hd = D_ / heads_, X = xheads_ * xhd_;
        std::vector<float> h(R * D_), qkv(R * 3 * D_), ctx(R * D_);
        rows(R, [&](size_t r) { layer_norm(x + r * D_, L.ln_self.data(), h.data() + r * D_, D_); });
        gemm(L.qkv, h.data(), R, D_, qkv.data(), 3 * D_);
        for (size_t r = 0; r < R; ++r) {
            std::memcpy(kv.k[l].data() + (p0 + r) * D_, qkv.data() + r * 3 * D_ + D_, D_ * 4);
            std::memcpy(kv.v[l].data() + (p0 + r) * D_, qkv.data() + r * 3 * D_ + 2 * D_, D_ * 4);
        }
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        constexpr size_t QB = 8;
        const size_t qblocks = (R + QB - 1) / QB;
        const auto job = [&](size_t j) {
            const size_t hh = j / qblocks, qb = j % qblocks;
            thread_local std::vector<float> sc;
            sc.resize(p0 + R);
            for (size_t r = qb * QB; r < std::min(R, qb * QB + QB); ++r) {
                const float* qr = qkv.data() + r * 3 * D_ + hh * hd;
                const size_t n = p0 + r + 1;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t k = 0; k < n; ++k) {
                    const float* kr = kv.k[l].data() + k * D_ + hh * hd;
                    float d = 0.f;
                    for (size_t e = 0; e < hd; ++e) d += qr[e] * kr[e];
                    sc[k] = d * scale;
                    mx = std::max(mx, sc[k]);
                }
                float z = 0.f;
                for (size_t k = 0; k < n; ++k) z += (sc[k] = std::exp(sc[k] - mx));
                const float inv = 1.f / z;
                float* o = ctx.data() + r * D_ + hh * hd;
                std::fill(o, o + hd, 0.f);
                for (size_t k = 0; k < n; ++k) {
                    const float pk = sc[k] * inv;
                    const float* vr = kv.v[l].data() + k * D_ + hh * hd;
                    for (size_t e = 0; e < hd; ++e) o[e] += pk * vr[e];
                }
            }
        };
        if (heads_ * qblocks == 1) job(0);
        else pool_.run(heads_ * qblocks, job);
        gemm(L.o, ctx.data(), R, D_, x, D_, true);
        if (cross) {
            std::vector<float> q(R * X), xc(R * X);
            rows(R, [&](size_t r) { layer_norm(x + r * D_, L.ln_xq.data(), h.data() + r * D_, D_); });
            gemm(L.xq, h.data(), R, D_, q.data(), X);
            const float xscale = 1.f / std::sqrt(static_cast<float>(xhd_));
            const auto row = [&](size_t t) {
                thread_local std::vector<float> p;
                p.resize(text);
                for (size_t hh = 0; hh < xheads_; ++hh) {
                    const float* qr = q.data() + t * X + hh * xhd_;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t k = 0; k < text; ++k) {
                        const float* kr = keys[l].data() + k * X + hh * xhd_;
                        float d = 0.f;
                        for (size_t e = 0; e < xhd_; ++e) d += qr[e] * kr[e];
                        p[k] = d * xscale;
                        mx = std::max(mx, p[k]);
                    }
                    float z = 0.f;
                    for (size_t k = 0; k < text; ++k) z += (p[k] = std::exp(p[k] - mx));
                    for (size_t k = 0; k < text; ++k) p[k] /= z;
                    if (prior) {
                        float zs = 0.f;
                        for (size_t k = 0; k < text; ++k) zs += (p[k] *= (*prior)[k]);
                        for (size_t k = 0; k < text; ++k) p[k] /= zs;
                    }
                    if (t == R - 1 && align)
                        for (size_t k = 0; k < text; ++k) align[k] += p[k];
                    float* o = xc.data() + t * X + hh * xhd_;
                    std::fill(o, o + xhd_, 0.f);
                    for (size_t k = 0; k < text; ++k) {
                        const float* vr = values[l].data() + k * X + hh * xhd_;
                        for (size_t e = 0; e < xhd_; ++e) o[e] += p[k] * vr[e];
                    }
                }
            };
            if (R == 1) row(0);
            else pool_.run(R, row);
            gemm(L.xo, xc.data(), R, X, x, D_, true);
        }
        feed_forward(dec_, L, x, 1, R);
    }

    bool in(const std::vector<int64_t>& set, size_t l) const {
        return set.empty() || std::find(set.begin(), set.end(), static_cast<int64_t>(l)) != set.end();
    }

    // The decoder state of a chunk: the unconditional sequence's keys and values (its rows never change: it has no
    // cross-attention, so no prior), the conditional one's for the layers before the first prior layer and its rows'
    // state entering that layer (the layers from it on run over every row each step, with that step's prior)
    struct DecState {
        SeqKv uncond, cond;
        std::vector<float> h0;                      // [rows][D] entering layer first_prior
        size_t first_prior = 0;
        std::vector<float> last;                    // [2][D]: the last step's hidden states of the cached parts
        std::vector<float> cached_align;            // and the cached layers' alignment
        size_t cached_aligned = 0;
    };

    // A decoder step: the R new rows (their inputs before the positions) appended to both sequences; the last rows'
    // hidden states [2][D] and the conditional one's alignment (the mean cross-attention of the alignment layers)
    void decode_step(DecState& st, const float* input, size_t R, const std::vector<std::vector<float>>& keys,
                     const std::vector<std::vector<float>>& values, size_t text, const std::vector<float>* prior, float* hidden,
                     std::vector<float>& alignment) {
        const size_t nl = dec_.layers.size(), p0 = st.uncond.len, L0 = st.first_prior;
        std::vector<float> x(R * D_);
        const auto with_pos = [&]() {
            for (size_t r = 0; r < R; ++r)
                for (size_t e = 0; e < D_; ++e) x[r * D_ + e] = input[r * D_ + e] + dec_.pos[(p0 + r) * D_ + e];
        };
        alignment.assign(text, 0.f);
        size_t aligned = 0;
        const auto out = [&](const float* r, float* dst) {
            if (!dec_.norm_out.empty()) layer_norm(r, dec_.norm_out.data(), dst, D_);
            else std::copy(r, r + D_, dst);
        };
        // (a step without new rows, after an end at a step's first frame early on, reruns the same rows: the
        // unconditional sequence's and the cached layers' results are the last ones)
        if (R > 0) {
            // the unconditional sequence
            with_pos();
            for (size_t l = 0; l < nl; ++l) dec_layer(l, x.data(), R, st.uncond, false, keys, values, text, nullptr, nullptr);
            st.uncond.len += R;
            out(x.data() + (R - 1) * D_, st.last.data() + D_);
            // the conditional one: its cached layers on the new rows
            with_pos();
            st.cached_align.assign(text, 0.f);
            st.cached_aligned = 0;
            for (size_t l = 0; l < L0; ++l) {
                const bool collect = in(align_layers_, l);
                dec_layer(l, x.data(), R, st.cond, true, keys, values, text, nullptr, collect ? st.cached_align.data() : nullptr);
                st.cached_aligned += collect;
            }
            st.cond.len += R;
            st.h0.insert(st.h0.end(), x.begin(), x.end());
            if (L0 >= nl) out(x.data() + (R - 1) * D_, st.last.data());
        }
        std::copy(st.last.data() + D_, st.last.data() + 2 * D_, hidden + D_);
        for (size_t k = 0; k < text && k < st.cached_align.size(); ++k) alignment[k] += st.cached_align[k];
        aligned += st.cached_aligned;
        if (L0 >= nl) {
            std::copy(st.last.data(), st.last.data() + D_, hidden);
        } else {
            // the layers from the first prior layer on, every row
            const size_t T = st.h0.size() / D_;
            std::vector<float> all(st.h0);
            SeqKv tmp;
            tmp.k.resize(nl);
            tmp.v.resize(nl);
            for (size_t l = L0; l < nl; ++l) {
                tmp.k[l].resize(T * D_);
                tmp.v[l].resize(T * D_);
            }
            for (size_t l = L0; l < nl; ++l) {
                tmp.len = 0;
                const bool collect = in(align_layers_, l);
                dec_layer(l, all.data(), T, tmp, true, keys, values, text, prior && apply_prior_ && in(prior_layers_, l) ? prior : nullptr,
                          collect ? alignment.data() : nullptr);
                aligned += collect;
            }
            out(all.data() + (T - 1) * D_, hidden);
        }
        if (aligned) {
            const float sc = 1.f / static_cast<float>(aligned * xheads_);
            for (float& v : alignment) v *= sc;
        } else {
            alignment.clear();
        }
    }

    // The local transformer's step c for the two sequences: input [2][D] into logits [2][V_pad]
    void local_step(size_t c, const float* in, std::vector<std::vector<float>>& kc, std::vector<std::vector<float>>& vc, float* logits) {
        const size_t S = codebooks_ * stack_, hd = D_ / local_heads_;
        std::vector<float> x(2 * D_), h(2 * D_), qkv(2 * 3 * D_), ctx(2 * D_);
        for (size_t s = 0; s < 2; ++s)
            for (size_t e = 0; e < D_; ++e) x[s * D_ + e] = in[s * D_ + e] + local_.pos[c * D_ + e];
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        for (size_t l = 0; l < local_.layers.size(); ++l) {
            const Layer& L = local_.layers[l];
            for (size_t s = 0; s < 2; ++s) layer_norm(x.data() + s * D_, L.ln_self.data(), h.data() + s * D_, D_);
            gemm(L.qkv, h.data(), 2, D_, qkv.data(), 3 * D_);
            for (size_t s = 0; s < 2; ++s) {
                std::memcpy(kc[l].data() + (s * S + c) * D_, qkv.data() + s * 3 * D_ + D_, D_ * 4);
                std::memcpy(vc[l].data() + (s * S + c) * D_, qkv.data() + s * 3 * D_ + 2 * D_, D_ * 4);
                for (size_t hh = 0; hh < local_heads_; ++hh) {
                    const float* qr = qkv.data() + s * 3 * D_ + hh * hd;
                    float sc[64];
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t k = 0; k <= c; ++k) {
                        const float* kr = kc[l].data() + (s * S + k) * D_ + hh * hd;
                        float d = 0.f;
                        for (size_t e = 0; e < hd; ++e) d += qr[e] * kr[e];
                        sc[k] = d * scale;
                        mx = std::max(mx, sc[k]);
                    }
                    float z = 0.f;
                    for (size_t k = 0; k <= c; ++k) z += (sc[k] = std::exp(sc[k] - mx));
                    float* o = ctx.data() + s * D_ + hh * hd;
                    std::fill(o, o + hd, 0.f);
                    for (size_t k = 0; k <= c; ++k) {
                        const float p = sc[k] / z;
                        const float* vr = vc[l].data() + (s * S + k) * D_ + hh * hd;
                        for (size_t e = 0; e < hd; ++e) o[e] += p * vr[e];
                    }
                }
            }
            gemm(L.o, ctx.data(), 2, D_, x.data(), D_, true);
            feed_forward(local_, L, x.data(), 2, 1);
        }
        if (!local_.norm_out.empty())
            for (size_t s = 0; s < 2; ++s) layer_norm(x.data() + s * D_, local_.norm_out.data(), x.data() + s * D_, D_);
        gemm(local_out_[c], x.data(), 2, D_, logits, local_out_[c].out);
    }

    // The audio frames' input row of a stack of codes: the mean of its codes' embeddings
    void stack_embedding(const std::vector<int32_t>& codes, float* out) const {
        const size_t S = codebooks_ * stack_;
        std::fill(out, out + D_, 0.f);
        const float sc = 1.f / static_cast<float>(S);
        for (size_t i = 0; i < S; ++i) {
            const float* e = audio_emb_[i].data() + static_cast<size_t>(codes[i]) * D_;
            for (size_t k = 0; k < D_; ++k) out[k] += e[k] * sc;
        }
    }

    // ---- generation: the codes [frames][codebooks] of a chunk
    // most, ended: the most seconds, and whether it came to its end before.
    std::vector<int32_t> speak(const std::vector<int32_t>& ids, const Plan& p, uint64_t seed, const Progress& progress, int done, int total, double most,
                               bool& ended) {
        const auto t0 = Clock::now();
        const size_t text = ids.size(), S = codebooks_ * stack_, X = xheads_ * xhd_;
        const std::vector<float> enc = encode(ids);
        // the text's keys and values per decoder layer (fp16-rounded as audio.cpp's cache)
        std::vector<std::vector<float>> keys(dec_.layers.size()), values(dec_.layers.size());
        {
            std::vector<float> m(text * D_), kv(text * 2 * X);
            for (size_t l = 0; l < dec_.layers.size(); ++l) {
                const Layer& L = dec_.layers[l];
                rows(text, [&](size_t r) { layer_norm(enc.data() + r * D_, L.ln_xm.data(), m.data() + r * D_, D_); });
                gemm(L.xkv, m.data(), text, D_, kv.data(), 2 * X);
                keys[l].resize(text * X);
                values[l].resize(text * X);
                for (size_t t = 0; t < text; ++t)
                    for (size_t e = 0; e < X; ++e) {
                        keys[l][t * X + e] = fp16_round(kv[t * 2 * X + e]);
                        values[l][t * X + e] = fp16_round(kv[t * 2 * X + X + e]);
                    }
            }
        }
        const double enc_s = since(t0);
        // the decoder's input: the voice's context, then the frames
        std::vector<float> input(ctx_len_ * D_);
        {
            const gguf::Tensor& t = g_->tensor("model/baked_context_embedding.weight");
            cpu_decoder::detail::tensor_row(*g_, t, p.speaker, ctx_len_ * D_, input.data());
        }
        std::vector<int32_t> stack(S, static_cast<int32_t>(codebook_size_)), codes;
        input.resize((ctx_len_ + 1) * D_);
        stack_embedding(stack, input.data() + ctx_len_ * D_);
        DecState st;
        const size_t cap = ctx_len_ + 1 + static_cast<size_t>(max_steps_);
        st.uncond.init(dec_.layers.size(), cap, D_);
        st.first_prior = dec_.layers.size();
        if (apply_prior_) st.first_prior = prior_layers_.empty() ? 0 : static_cast<size_t>(*std::min_element(prior_layers_.begin(), prior_layers_.end()));
        st.first_prior = std::min(st.first_prior, dec_.layers.size());
        st.cond.init(st.first_prior, cap, D_);
        st.last.assign(2 * D_, 0.f);
        PriorState prior;
        prior.reset(static_cast<int64_t>(text));
        TorchMt rng(seed);
        uint64_t calls = 0;
        const int64_t max_steps = std::min(max_steps_ / static_cast<int64_t>(stack_),
                                           static_cast<int64_t>(most * codec_->sample_rate() / static_cast<double>(codec_->hop() * stack_)));
        const int32_t eos = static_cast<int32_t>(codebook_size_ + 1);
        std::vector<float> hidden(2 * D_), alignment, logits(2 * local_out_[0].out), dec_logits(2 * final_.out), scores(V_), step_in(2 * D_);
        std::vector<std::vector<float>> kc(local_.layers.size(), std::vector<float>(2 * S * D_)), vc = kc;
        double dec_s = 0, loc_s = 0;
        for (int64_t step = 0; step < max_steps; ++step) {
            if (progress && !progress("step", done + static_cast<int>(step), total)) throw Cancelled();
            const size_t T = input.size() / D_;
            if (T > dec_.pos.size() / D_) break;
            const auto t1 = Clock::now();
            const std::vector<float>* pr = apply_prior_ && !prior.prior.empty() ? &prior.prior : nullptr;
            const size_t R = T - st.uncond.len;
            decode_step(st, input.data() + st.uncond.len * D_, R, keys, values, text, pr, hidden.data(), alignment);
            if (apply_prior_) prior.update(step, start_prior_, sink_, window_, eps_, alignment);
            gemm(final_, hidden.data(), 2, D_, dec_logits.data(), final_.out);
            dec_s += since(t1);
            const bool forbid = step * static_cast<int64_t>(stack_) < min_frames_;
            // the local transformer: the 16 codes
            const auto t2 = Clock::now();
            std::vector<int32_t> next(S);
            std::copy(hidden.begin(), hidden.end(), step_in.begin());
            for (size_t cb = 0; cb < S; ++cb) {
                local_step(cb, step_in.data(), kc, vc, logits.data());
                const size_t ld = local_out_[cb].out;
                for (size_t v = 0; v < V_; ++v) scores[v] = p.guidance * logits[v] + (1.f - p.guidance) * logits[ld + v];
                for (size_t v = codebook_size_; v < V_; ++v)
                    if (static_cast<int32_t>(v) != eos || forbid) scores[v] = -std::numeric_limits<float>::infinity();
                // top-k (ties at the k-th kept), temperature, the draw
                int32_t tok = 0;
                const size_t k = static_cast<size_t>(top_k_);
                if (k > 0 && k < V_) {
                    std::vector<float> s2(scores);
                    std::nth_element(s2.begin(), s2.begin() + static_cast<std::ptrdiff_t>(k - 1), s2.end(), std::greater<float>());
                    const float th = s2[k - 1];
                    for (float& v : scores)
                        if (v < th) v = -std::numeric_limits<float>::infinity();
                }
                if (temperature_ <= 0.f) {
                    tok = static_cast<int32_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
                } else {
                    if (temperature_ != 1.f)
                        for (float& v : scores) v /= temperature_;
                    rng.seek(calls * 2ULL * V_);
                    float mx = -std::numeric_limits<float>::infinity();
                    for (const float v : scores)
                        if (std::isfinite(v)) mx = std::max(mx, v);
                    double best = -std::numeric_limits<double>::infinity();
                    tok = -1;
                    for (size_t v = 0; v < V_; ++v) {
                        const float e = rng.exponential();
                        if (!std::isfinite(scores[v])) continue;
                        const double rank = std::exp(static_cast<double>(scores[v] - mx)) / static_cast<double>(e);
                        if (rank > best) {
                            best = rank;
                            tok = static_cast<int32_t>(v);
                        }
                    }
                    if (tok < 0) throw std::runtime_error("magpie: no finite logits to sample");
                }
                ++calls;
                next[cb] = tok;
                const float* e = audio_emb_[cb].data() + static_cast<size_t>(tok) * D_;
                std::copy(e, e + D_, step_in.begin());
                std::copy(e, e + D_, step_in.begin() + static_cast<std::ptrdiff_t>(D_));
            }
            loc_s += since(t2);
            // the decoder head's guided argmax (an end there ends the speech too)
            bool hit = false;
            size_t eos_frame = stack_;
            for (size_t i = 0; i < S; ++i) {
                int32_t best = 0;
                float bs = -std::numeric_limits<float>::infinity();
                for (size_t v = 0; v < V_; ++v) {
                    if (v >= codebook_size_ && (static_cast<int32_t>(v) != eos || forbid)) continue;
                    const float s = p.guidance * dec_logits[i * V_ + v] + (1.f - p.guidance) * dec_logits[final_.out + i * V_ + v];
                    if (s > bs) {
                        bs = s;
                        best = static_cast<int32_t>(v);
                    }
                }
                if (next[i] == eos || best == eos) {
                    hit = true;
                    eos_frame = std::min(eos_frame, i / codebooks_);
                }
            }
            std::vector<int32_t> appended;
            for (size_t fs = 0; fs < eos_frame; ++fs)
                for (size_t cb = 0; cb < codebooks_; ++cb) {
                    const int32_t t = std::min<int32_t>(next[fs * codebooks_ + cb], static_cast<int32_t>(codebook_size_ - 1));
                    codes.push_back(t);
                    appended.push_back(t);
                }
            ended = hit && step > 3;
            if (ended) break;
            if (appended.size() == S) {
                const size_t at = input.size();
                input.resize(at + D_);
                stack_embedding(appended, input.data() + at);
            }
        }
        if (timing())
            std::fprintf(stderr, "  timing magpie: text %zu tokens encoded in %.2f s, %zu steps: decoder %.2f s, local %.2f s\n", text, enc_s,
                         codes.size() / S, dec_s, loc_s);
        if (const char* dump = std::getenv("STRIXFLOW_MAGPIE_DUMP"); dump && *dump) {
            if (FILE* fp = std::fopen((std::string(dump) + "/magpie_codes.i32").c_str(), "wb")) {
                std::fwrite(codes.data(), 4, codes.size(), fp);
                std::fclose(fp);
            }
            if (FILE* fp = std::fopen((std::string(dump) + "/magpie_text.i32").c_str(), "wb")) {
                std::fwrite(ids.data(), 4, ids.size(), fp);
                std::fclose(fp);
            }
        }
        if (codes.empty()) throw std::runtime_error("magpie: no audio frames were generated");
        return codes;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Info info_;
    size_t D_ = 768, heads_ = 12, xheads_ = 1, xhd_ = 128, ctx_len_ = 217, speakers_ = 5, codebooks_ = 8, stack_ = 2, V_ = 2024,
           codebook_size_ = 2016, local_heads_ = 12, n_text_ = 0;
    int64_t max_steps_ = 500, min_frames_ = 4, sink_ = 4, window_ = 6, start_prior_ = 0, top_k_ = 80;
    float temperature_ = 0.6f, guidance_ = 2.5f, eps_ = 0.1f;
    bool apply_prior_ = true;
    std::vector<int64_t> prior_layers_, align_layers_;
    std::vector<std::string> speaker_names_;
    std::vector<float> text_emb_;
    Stack enc_, dec_, local_;
    DLinear final_;
    std::vector<std::vector<float>> audio_emb_;
    std::vector<DLinear> local_out_;
    std::unique_ptr<nano_codec::Decoder> codec_;
    std::unique_ptr<magpie_text::FrontEnd> front_;
    LiveRate live_rate_{1.28};
    avector<uint16_t> xb_;
};

}  // namespace

bool is_magpie(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "codec_config.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.value("model_type", std::string()) != "decoder_ce" || !c.contains("decoder") || !c.contains("local_transformer_n_layers"))
            return no("its config.json is not MagpieTTS's");
        if (c.value("local_transformer_type", std::string("autoregressive")) != "autoregressive")
            return no("its local transformer is not the autoregressive one audio.cpp runs");
        for (const char* t : {"model/text_embedding.weight", "model/baked_context_embedding.weight", "model/final_proj.weight",
                              "codec/audio_decoder.pre_conv.conv.parametrizations.weight.original1", "codec/vector_quantizer.fsqs.0.num_levels"})
            if (!g.has_tensor(t)) return no(std::string("it has no ") + t);
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not MagpieTTS's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_magpie(std::shared_ptr<const gguf::File> g) { return std::make_unique<MagpieModel>(std::move(g)); }

}  // namespace open_diffusion::speech

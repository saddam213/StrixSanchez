// VoxMel 0.6B (VoxDance Lab's, Apache-2.0; audio.cpp's voxmel_tts family) from audio.cpp's GGUF: English and Mandarin
// speech, unconditioned or in the voice of a reference recording with its transcript. Everything on the CPU (the
// reasons are in the README's "VoxMel" section).
//
//   text      the text cut in chunks of 400 code points (text_chunking.hpp, Default mode); a chunk after a reference
//             gets a leading space unless it starts with a CJK character; the seed + i for chunk i; Qwen2's tokenizer; live
//             (Request::on_audio) a chunk is a sentence, and without a reference the first one is the others' reference:
//             the voice is the seed's, so each would be another speaker
//   prompt    special_embedding[0], the token embeddings of the reference transcript and the text, special_embedding[1],
//             then the reference's coarse frames through coarse_frame_proj; guidance as a batch of three sequences (all;
//             the text positions replaced by null_text; that and the reference frames zeroed), two without a reference
//   AR        the Qwen2 backbone (24 layers at 896, 14 / 2 heads of 64, q / k / v biases; cpu_decoder.hpp's
//             load_qwen2, Q8_0 kept 8-bit) over the three sequences; per coarse frame (46.9 a second, 50 values, two mel
//             frames averaged over pairs of mel bins) the flow head: 32 Euler steps from Gaussian noise of a velocity MLP
//             (6 residual blocks at 1024 with SiLU, conditioned on the backbone's last hidden state and a sinusoidal
//             step embedding), guided v = v(none) + 3.5 (v(all) - v(no text)) + 3.0 (v(no text) - v(none)); the frame
//             through coarse_frame_proj is the next input; stop when the stop head's logit of the full sequence is above
//             0 after 15 frames (0.3 s), at most 1407 (30 s)
//   tiers     two residual reconstruction tiers: a transformer encoder (6 layers at 1024, 8 heads; the first tier
//             attends over all frames, the second is pointwise) over the frames so far (the reference's first), a flow
//             head (32 Euler steps) for the detail, denormalized; time then frequency doubled as the sum and difference
//             of the coarse value and the detail: 100 mel bins at 93.75 frames a second, then the model's mel mean and
//             standard deviation
//   vocoder   Vocos (charactr's vocos-mel-24khz, MIT): a k7 conv, 8 ConvNeXt blocks at 512, the head to the log
//             magnitude and phase, the ISTFT (n_fft 1024, hop 256, Hann, "same" padding, half a hop trimmed a side)
// The noise is audio.cpp's emulation of PyTorch's CUDA TensorIterator randn (Philox 4x32-10, Box-Muller, the default
// device's one block a call) from the request's seed, so a seed gives audio.cpp's noise.
//
// A reference is mixed to mono, resampled to 24 kHz (torchaudio's Hann sinc), its log mel (the GGUF's window and
// filterbank, n_fft 1024, hop 256, centred with reflection) normalized by the mel mean and standard deviation and
// averaged into coarse frames as the model's prompt; its transcript must be exact.
#include "speech_voxmel.hpp"

#include "audio_frontend.hpp"
#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "oobleck.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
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

// ---------------------------------------------------------------------------------------------------- the noise

// audio.cpp's torch_random.cpp: torch.randn on a CUDA device by TensorIterator (Philox 4x32-10, Box-Muller), the
// default policy's one block of 256 threads; offset advances by the call's blocks of 1024 values
struct Philox {
    uint32_t x, y, z, w;
};

inline Philox philox(Philox c, uint64_t seed) {
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32U);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53U) * c.x, p1 = static_cast<uint64_t>(0xCD9E8D57U) * c.z;
        c = {static_cast<uint32_t>(p1 >> 32U) ^ c.y ^ k0, static_cast<uint32_t>(p1), static_cast<uint32_t>(p0 >> 32U) ^ c.w ^ k1,
             static_cast<uint32_t>(p0)};
        k0 += 0x9E3779B9U;
        k1 += 0xBB67AE85U;
    }
    return c;
}

inline void box_muller(uint32_t u0, uint32_t u1, float& n0, float& n1) {
    constexpr float inv = 2.3283064365386963e-10F, inv2pi = 1.4629180792671596e-09F;
    const float r = std::sqrt(-2.0F * std::log(static_cast<float>(u0) * inv + inv * 0.5F));
    const float a = static_cast<float>(u1) * inv2pi + inv2pi * 0.5F;
    n0 = r * std::sin(a);
    n1 = r * std::cos(a);
}

class Noise {
public:
    explicit Noise(uint64_t seed) : seed_(seed) {}
    std::vector<float> next(size_t count) {
        std::vector<float> out(count);
        constexpr uint64_t unroll = 4;
        const uint64_t total = count, stride = 256 * std::max<uint64_t>(1, std::min<uint64_t>(1, (total + 255) / 256));
        const uint64_t loops = (total + stride * unroll - 1) / (stride * unroll);
        for (uint64_t s = 0; s < stride; ++s)
            for (uint64_t l = 0; l < loops; ++l) {
                const uint64_t i0 = l * unroll * stride + s;
                if (i0 >= total) continue;
                const Philox r = philox({static_cast<uint32_t>(offset_ + l), static_cast<uint32_t>((offset_ + l) >> 32U), static_cast<uint32_t>(s),
                                         static_cast<uint32_t>(s >> 32U)},
                                        seed_);
                float n[4];
                box_muller(r.x, r.y, n[0], n[1]);
                box_muller(r.z, r.w, n[2], n[3]);
                for (uint64_t k = 0; k < 4; ++k)
                    if (i0 + k * stride < total) out[i0 + k * stride] = n[k];
            }
        offset_ += (total - 1) / (stride * unroll) + 1;
        return out;
    }

private:
    uint64_t seed_, offset_ = 0;
};

// ---------------------------------------------------------------------------------------------------- fp32 GEMM

// A Linear or 1-D conv on oobleck.hpp's fp32 GEMM (time-major rows): "conv64" weights, out padded to 64
struct G {
    oobleck::ops::avector<float> w;
    std::vector<float> b;
    std::vector<ptrdiff_t> off;
    size_t cin = 0, n = 0, out = 0;
};

// W [out][in][k] (k centred: taps at j - k / 2)
G pack(const std::vector<float>& W, const std::vector<float>& b, size_t out, size_t in, size_t k) {
    constexpr size_t P = oobleck::ops::PANEL;
    G g;
    g.cin = in;
    g.out = out;
    g.n = (out + P - 1) / P * P;
    g.w.assign(g.n / P * k * in * P, 0.f);
    for (size_t o = 0; o < out; ++o)
        for (size_t j = 0; j < k; ++j)
            for (size_t i = 0; i < in; ++i) g.w[((o / P) * k * in + j * in + i) * P + o % P] = W[(o * in + i) * k + j];
    g.b.assign(g.n, 0.f);
    if (!b.empty()) std::copy(b.begin(), b.end(), g.b.begin());
    for (size_t j = 0; j < k; ++j) g.off.push_back(static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(k / 2));
    return g;
}

// ---------------------------------------------------------------------------------------------------- the model

struct Flow {
    DLinear in, cond, t1, t2, out;
    struct Block {
        std::vector<float> nw, nb;
        DLinear fc1, fc2;
    };
    std::vector<Block> blocks;
    std::vector<float> onw, onb;
    size_t hidden = 1024, channels = 50;
};

struct TierBlock {
    std::vector<float> n1w, n1b, n2w, n2b;
    DLinear qkv, v, o, fc1, fc2;
};

struct Tier {
    DLinear in;
    std::vector<TierBlock> blocks;
    std::vector<float> nw, nb, mean, scale;
    bool pointwise = false;
    Flow flow;
};

class VoxMelModel final : public NeuTts {
public:
    VoxMelModel(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()), fisa_(oobleck::ops::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json c = json::parse(text_of(g, "config.json"));
        const json& b = c.at("backbone");
        const json& m = c.at("model");
        cpu_decoder::Dims d;
        d.layers = b.at("num_hidden_layers").get<size_t>();
        d.dim = b.at("hidden_size").get<size_t>();
        d.heads = b.at("num_attention_heads").get<size_t>();
        d.kv_heads = b.at("num_key_value_heads").get<size_t>();
        d.head_dim = d.dim / d.heads;
        d.ffn = b.at("intermediate_size").get<size_t>();
        d.eps = b.at("rms_norm_eps").get<float>();
        d.theta = b.at("rope_theta").get<double>();
        max_positions_ = b.at("max_position_embeddings").get<size_t>();
        mels_ = m.at("n_mels").get<size_t>();
        hop_ = m.at("hop_length").get<size_t>();
        rate_ = m.at("sample_rate").get<int>();
        tier_hidden_ = m.at("dim").get<size_t>();
        tier_heads_ = m.at("num_heads").get<size_t>();
        detail_norm_ = m.at("detail_norm").get<bool>();
        steps_ = m.value("num_sampling_steps", 32);
        text_guidance_ = m.value("cfg_text_strength", 3.5f);
        speaker_guidance_ = m.value("cfg_spk_strength", 3.0f);
        D_ = d.dim;
        const std::string p = "model/llm.model.model.";
        lm_ = cpu_decoder::load_qwen2(pool_, g, d, p + "layers.", p + "norm.weight", p + "embed_tokens.weight", true);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        C_ = mels_ / 2;
        proj_ = lin("model/coarse_frame_proj", D_, C_);
        stop_ = g.floats("model/stop_token_head.weight", D_);
        special_ = g.floats("model/special_embedding.weight");
        null_text_ = g.floats("model/null_text", D_);
        mel_mean_ = g.floats("model/mel_mean", mels_);
        mel_std_ = g.floats("model/mel_std", mels_);
        filterbank_ = g.floats("model/frontend.mel_filterbank", mels_ * 513);
        window_ = g.floats("model/frontend.window", 1024);
        coarse_ = flow("model/coarse_flow", D_);
        for (size_t t = 0; t < 2; ++t) {
            const std::string q = "model/up_tiers." + std::to_string(t);
            Tier T;
            T.in = lin(q + ".in_proj", tier_hidden_, C_);
            for (size_t i = 0; g.has_tensor(q + ".blocks." + std::to_string(i) + ".norm1.weight"); ++i) {
                const std::string n = q + ".blocks." + std::to_string(i);
                TierBlock B;
                B.n1w = g.floats(n + ".norm1.weight", tier_hidden_);
                B.n1b = g.floats(n + ".norm1.bias", tier_hidden_);
                B.n2w = g.floats(n + ".norm2.weight", tier_hidden_);
                B.n2b = g.floats(n + ".norm2.bias", tier_hidden_);
                const std::vector<float> w = g.floats(n + ".attn.in_proj_weight", 3 * tier_hidden_ * tier_hidden_), bb = g.floats(n + ".attn.in_proj_bias", 3 * tier_hidden_);
                if (t == 0) {
                    B.qkv = cpu_decoder::make_linear(pool_, w, 3 * tier_hidden_, tier_hidden_, bb);
                } else {
                    // a window of 0: the attention of a row is its own value (audio.cpp's pointwise block)
                    std::vector<float> vw(w.begin() + static_cast<std::ptrdiff_t>(2 * tier_hidden_ * tier_hidden_), w.end());
                    B.v = cpu_decoder::make_linear(pool_, vw, tier_hidden_, tier_hidden_, std::vector<float>(bb.begin() + static_cast<std::ptrdiff_t>(2 * tier_hidden_), bb.end()));
                }
                B.o = lin(n + ".attn.out_proj", tier_hidden_, tier_hidden_);
                B.fc1 = lin(n + ".mlp.0", 4 * tier_hidden_, tier_hidden_);
                B.fc2 = lin(n + ".mlp.2", tier_hidden_, 4 * tier_hidden_);
                T.blocks.push_back(std::move(B));
            }
            T.nw = g.floats(q + ".norm.weight", tier_hidden_);
            T.nb = g.floats(q + ".norm.bias", tier_hidden_);
            T.mean = g.floats(q + ".detail_mean", C_);
            T.scale = g.floats(q + ".detail_var", C_);
            for (float& v : T.scale) v = std::sqrt(std::max(v, 1e-8f));
            T.pointwise = t == 1;
            T.flow = flow(q + ".flow", tier_hidden_);
            tiers_.push_back(std::move(T));
        }
        load_vocos(g);
        tok_ = make_tokenizer(text_of(g, "tokenizer.json"));
        info_.model = "voxmel_tts";
        info_.sample_rate = rate_;
        info_.flags = kClone | kReferenceText | kGuidance;
        info_.default_steps = steps_;
        info_.max_steps = 256;
        info_.default_guidance = text_guidance_;
        info_.languages = "en\nzh";
        if (timing()) std::fprintf(stderr, "  timing voxmel: loaded in %.2f s (backbone %.2f GB)\n", since(t0), lm_.bytes() / 1e9);
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const size_t n = check(r).size();
        return n * static_cast<size_t>(max_frames()) * 2 * hop_ + (r.on_audio ? Output::pauses_bound(n, info_.sample_rate) : 0);
    }

    std::vector<float> generate(const Request& r, const Progress& report) override {
        const auto chunks = check(r);
        // the reference: its coarse and frequency-tier prompt frames and its transcript's tokens
        std::vector<float> prompt_freq, prompt_coarse;
        std::vector<int32_t> ref_ids;
        if (!r.voice_audio.empty()) {
            std::vector<float> mono = audio::resample_hann(r.voice_audio, r.voice_rate, rate_);
            if (mono.size() <= 512) throw std::invalid_argument("VoxMel's reference must be longer than 512 samples at 24 kHz");
            const std::vector<float> mel = reference_mel(mono);
            const size_t frames = mel.size() / mels_, even = frames / 2 * 2;
            if (even < 2) throw std::invalid_argument("VoxMel's reference is too short");
            prompt_freq.resize(even * C_);
            for (size_t t = 0; t < even; ++t)
                for (size_t i = 0; i < C_; ++i) {
                    const size_t j = t * mels_ + 2 * i;
                    const float x = (mel[j] - mel_mean_[2 * i]) / mel_std_[2 * i], y = (mel[j + 1] - mel_mean_[2 * i + 1]) / mel_std_[2 * i + 1];
                    prompt_freq[t * C_ + i] = (x + y) / 2.0f;
                }
            prompt_coarse.resize(even / 2 * C_);
            for (size_t t = 0; t < even / 2; ++t)
                for (size_t i = 0; i < C_; ++i) prompt_coarse[t * C_ + i] = (prompt_freq[2 * t * C_ + i] + prompt_freq[(2 * t + 1) * C_ + i]) / 2.0f;
            ref_ids = tok_(text_chunking::one_line(r.reference_text));
        }
        Output out(r, info_.sample_rate, live_rate_);
        const Progress progress = out.following(report);
        if (out.live()) out.sentences(chunks);
        for (size_t i = 0; i < chunks.size(); ++i) {
            std::string text = chunks[i].text;
            if (!prompt_coarse.empty()) {
                const auto cp = text_chunking::code_points_of(text);
                const bool cjk = !cp.empty() && cp[0] >= 0x4E00 && cp[0] <= 0x9FFF;
                if (!cjk) text = " " + text;
            }
            const auto t0 = Clock::now();
            // live: the first sentence is the voice of the others
            const bool voice = out.live() && prompt_coarse.empty() && chunks.size() > 1;
            std::vector<float> coarse, freq, a;
            const std::vector<int32_t> ids = tok_(text);
            // live: a sentence ends at the pause after it, and one that has no end, or says nothing, is made again. Without a
            // reference one in four that stands alone is said twice or goes on with something else, and none pauses inside: less
            // time, a shorter and earlier pause
            const bool alone = prompt_coarse.empty();
            const Output::End end = alone ? Output::End{0.35, 0.5, false} : Output::kEnd;
            for (int attempt = 0; attempt < out.attempts(); ++attempt) {
                const bool last = attempt + 1 == out.attempts();
                out.begin(false);
                a = synthesize(ids, ref_ids, prompt_coarse, prompt_freq, r, Output::seed_of(r.seed + i, attempt), progress, i, chunks.size(), voice ? &coarse : nullptr, &freq,
                               {alone ? out.most(attempt, 1.4, 1.0) : out.most(attempt), out.ends_from(end), end.pause, out.breaks(), last});
                if (last || out.spoken(a)) break;
            }
            if (timing()) std::fprintf(stderr, "  timing voxmel: chunk %zu, %.2f s of audio in %.2f s\n", i, a.size() / static_cast<double>(rate_), since(t0));
            out.add(a);
            out.end(kPauses.after(chunks[i].after));
            if (voice) {
                ref_ids = ids;
                prompt_coarse = std::move(coarse);
                prompt_freq = std::move(freq);
            }
        }
        return out.take();
    }

private:
    static constexpr Pauses kPauses{0.35, 0.12, 0.45};

    // Where a live sentence ends: the most seconds of it (what is not at its end by then is nothing, unless it is the last
    // attempt), the second from which a pause ends it, how long a pause and after how many inside it
    struct Ends {
        double most, from, pause;
        size_t breaks;
        bool last;
    };

    int64_t max_frames() const {
        const double fps = static_cast<double>(rate_) / static_cast<double>(hop_) / 2;
        return std::max<int64_t>(1, static_cast<int64_t>(std::ceil(30.0 * fps)));
    }
    int64_t min_frames() const {
        const double fps = static_cast<double>(rate_) / static_cast<double>(hop_) / 2;
        return std::max<int64_t>(1, static_cast<int64_t>(std::ceil(0.3f * fps)));
    }

    // The request's chunks; live, its sentences
    std::vector<text_chunking::Piece> check(const Request& r) const {
        if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::invalid_argument("VoxMel requires nonempty text");
        if (r.voice_audio.empty() != r.reference_text.empty())
            throw std::invalid_argument("VoxMel's reference audio and its exact transcript must be given together");
        if (!r.voice.empty() && r.voice != "default") throw std::invalid_argument("VoxMel has no preset voices (clone one with a reference)");
        if (!r.instruction.empty()) throw std::invalid_argument("VoxMel takes no instruction");
        if (r.steps < 0 || r.steps > 256) throw std::invalid_argument("VoxMel's steps are 1 to 256");
        auto chunks = r.on_audio ? text_chunking::live_pieces(r.text, 400, text_chunking::Mode::Default)
                                 : text_chunking::whole_pieces(text_chunking::split_chunks(r.text, 400, text_chunking::Mode::Default));
        if (chunks.empty()) throw std::invalid_argument("VoxMel requires nonempty text");
        // on one line: VoxMel says a word of its own at every line break
        for (auto& c : chunks) c.text = text_chunking::one_line(c.text);
        // live: after a sentence that ends in a colon it goes on with a list of its own
        if (r.on_audio)
            for (auto& c : chunks)
                if (c.text.size() > 1 && c.text.back() == ':') c.text.back() = '.';
        return chunks;
    }

    // ---- weights
    DLinear lin(const std::string& n, size_t out, size_t in) {
        const gguf::Tensor& t = g_->tensor(n + ".weight");
        const std::string bias = g_->has_tensor(n + ".bias") ? n + ".bias" : "";
        if (out % 16 == 0) return cpu_decoder::make_linear(pool_, *g_, {{n + ".weight", out}}, in, t.type == gguf::kQ8_0, bias);
        // outputs padded to 16 (zero rows)
        const size_t padded = (out + 15) / 16 * 16;
        std::vector<float> w = g_->floats(n + ".weight", out * in);
        w.resize(padded * in, 0.f);
        std::vector<float> b = bias.empty() ? std::vector<float>(out, 0.f) : g_->floats(bias, out);
        b.resize(padded, 0.f);
        return cpu_decoder::make_linear(pool_, w, padded, in, std::move(b));
    }
    Flow flow(const std::string& p, size_t cond) {
        Flow f;
        f.hidden = static_cast<size_t>(g_->tensor(p + ".in_proj.weight").shape.at(0));
        f.channels = C_;
        f.in = lin(p + ".in_proj", f.hidden, C_);
        f.cond = lin(p + ".cond_proj", f.hidden, cond);
        f.t1 = lin(p + ".time_mlp.0", f.hidden, 128);
        f.t2 = lin(p + ".time_mlp.2", f.hidden, f.hidden);
        for (size_t i = 0; g_->has_tensor(p + ".blocks." + std::to_string(i) + ".0.weight"); ++i) {
            const std::string n = p + ".blocks." + std::to_string(i);
            Flow::Block b;
            b.nw = g_->floats(n + ".0.weight", f.hidden);
            b.nb = g_->floats(n + ".0.bias", f.hidden);
            b.fc1 = lin(n + ".1", f.hidden, f.hidden);
            b.fc2 = lin(n + ".3", f.hidden, f.hidden);
            f.blocks.push_back(std::move(b));
        }
        f.onw = g_->floats(p + ".out.0.weight", f.hidden);
        f.onb = g_->floats(p + ".out.0.bias", f.hidden);
        f.out = lin(p + ".out.1", C_, f.hidden);
        return f;
    }

    // ---- row operations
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
    static void layer_norm(const float* x, const float* w, const float* b, float eps, float* y, size_t n) {
        double s = 0, sq = 0;
        for (size_t i = 0; i < n; ++i) s += x[i];
        const double mean = s / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) sq += (x[i] - mean) * (x[i] - mean);
        const float mu = static_cast<float>(mean), inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps));
        for (size_t i = 0; i < n; ++i) y[i] = (x[i] - mu) * inv * w[i] + b[i];
    }
    static float gelu(float v) { return 0.5f * v * (1.f + std::erf(v * 0.70710678118654752f)); }

    // ---- the flow head: rows latents [rows][C] for conditioning [branches rows][cond], 1 or 3 branches
    std::vector<float> sample_flow(const Flow& f, const std::vector<float>& conditioning, size_t nrows, size_t branches, std::vector<float> latent, int steps,
                                   float text, float speaker, const std::function<void()>& tick = {}) {
        const size_t H = f.hidden, C = C_, n = branches * nrows, ld = f.out.out;
        std::vector<float> projected(n * H), tb(static_cast<size_t>(steps) * H);
        gemm(f.cond, conditioning.data(), n, f.cond.in, projected.data(), H);
        {
            // the step embeddings: t = i / steps, (cos, sin) of t e^(-ln(10000) k / 64), the MLP
            std::vector<float> e(static_cast<size_t>(steps) * 128), h(static_cast<size_t>(steps) * H);
            for (int i = 0; i < steps; ++i) {
                const float t = static_cast<float>(static_cast<double>(i) / static_cast<double>(steps));
                for (size_t k = 0; k < 64; ++k) {
                    const float fr = std::exp(static_cast<float>(-std::log(10000.0)) * static_cast<float>(k) / 64.0f);
                    e[static_cast<size_t>(i) * 128 + k] = std::cos(t * fr);
                    e[static_cast<size_t>(i) * 128 + 64 + k] = std::sin(t * fr);
                }
            }
            gemm(f.t1, e.data(), static_cast<size_t>(steps), 128, h.data(), H);
            for (float& v : h) v = cpu_text::silu(v);
            gemm(f.t2, h.data(), static_cast<size_t>(steps), H, tb.data(), H);
        }
        const float dt = 1.0f / static_cast<float>(steps);
        std::vector<float> batch(n * C), x(n * H), y(n * H), z(n * H), v(n * ld);
        for (int s = 0; s < steps; ++s) {
            if (tick) tick();
            for (size_t b = 0; b < branches; ++b) std::copy(latent.begin(), latent.end(), batch.begin() + static_cast<std::ptrdiff_t>(b * nrows * C));
            gemm(f.in, batch.data(), n, C, x.data(), H);
            rows(n, [&](size_t r) {
                for (size_t k = 0; k < H; ++k) x[r * H + k] += projected[r * H + k] + tb[static_cast<size_t>(s) * H + k];
            });
            for (const auto& B : f.blocks) {
                rows(n, [&](size_t r) { layer_norm(x.data() + r * H, B.nw.data(), B.nb.data(), 1e-5f, y.data() + r * H, H); });
                gemm(B.fc1, y.data(), n, H, z.data(), H);
                rows(n, [&](size_t r) {
                    for (size_t k = 0; k < H; ++k) z[r * H + k] = cpu_text::silu(z[r * H + k]);
                });
                gemm(B.fc2, z.data(), n, H, x.data(), H, true);
            }
            rows(n, [&](size_t r) { layer_norm(x.data() + r * H, f.onw.data(), f.onb.data(), 1e-5f, y.data() + r * H, H); });
            gemm(f.out, y.data(), n, H, v.data(), ld);
            for (size_t r = 0; r < nrows; ++r)
                for (size_t k = 0; k < C; ++k) {
                    float vel = v[r * ld + k];
                    if (branches == 3) {
                        const float full = v[r * ld + k], drop_text = v[(nrows + r) * ld + k], drop_both = v[(2 * nrows + r) * ld + k];
                        vel = drop_both + (full - drop_text) * text + (drop_text - drop_both) * speaker;
                    }
                    latent[r * C + k] += vel * dt;
                }
        }
        return latent;
    }

    // ---- a residual tier's condition: [rows][hidden]
    std::vector<float> tier_condition(const Tier& T, const std::vector<float>& known) {
        const size_t rows_n = known.size() / C_, H = tier_hidden_, heads = tier_heads_, hd = H / heads;
        std::vector<float> x(rows_n * H), y(rows_n * H), qkv, f(rows_n * 4 * H), ctx(rows_n * H);
        gemm(T.in, known.data(), rows_n, C_, x.data(), H);
        const size_t half = H / 2;
        rows(rows_n, [&](size_t t) {
            for (size_t i = 0; i < half; ++i) {
                const float fr = std::exp(static_cast<float>(-std::log(10000.0)) * static_cast<float>(i) / static_cast<float>(half));
                const float v = static_cast<float>(t) * fr;
                x[t * H + i] += std::sin(v);
                x[t * H + half + i] += std::cos(v);
            }
        });
        for (const TierBlock& B : T.blocks) {
            rows(rows_n, [&](size_t r) { layer_norm(x.data() + r * H, B.n1w.data(), B.n1b.data(), 1e-5f, y.data() + r * H, H); });
            if (T.pointwise) {
                gemm(B.v, y.data(), rows_n, H, ctx.data(), H);
            } else {
                qkv.resize(rows_n * 3 * H);
                gemm(B.qkv, y.data(), rows_n, H, qkv.data(), 3 * H);
                const float scale = 1.f / std::sqrt(static_cast<float>(hd));
                pool_.run(rows_n * heads, [&](size_t job) {
                    const size_t q = job / heads, h = job % heads;
                    thread_local std::vector<float> sc;
                    sc.resize(rows_n);
                    const float* qr = qkv.data() + q * 3 * H + h * hd;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t k = 0; k < rows_n; ++k) {
                        const float* kr = qkv.data() + k * 3 * H + H + h * hd;
                        float d = 0.f;
                        for (size_t e = 0; e < hd; ++e) d += qr[e] * kr[e];
                        sc[k] = d * scale;
                        mx = std::max(mx, sc[k]);
                    }
                    float z = 0.f;
                    for (size_t k = 0; k < rows_n; ++k) z += (sc[k] = std::exp(sc[k] - mx));
                    float* o = ctx.data() + q * H + h * hd;
                    std::fill(o, o + hd, 0.f);
                    for (size_t k = 0; k < rows_n; ++k) {
                        const float pk = sc[k] / z;
                        const float* vr = qkv.data() + k * 3 * H + 2 * H + h * hd;
                        for (size_t e = 0; e < hd; ++e) o[e] += pk * vr[e];
                    }
                });
            }
            gemm(B.o, ctx.data(), rows_n, H, x.data(), H, true);
            rows(rows_n, [&](size_t r) { layer_norm(x.data() + r * H, B.n2w.data(), B.n2b.data(), 1e-5f, y.data() + r * H, H); });
            gemm(B.fc1, y.data(), rows_n, H, f.data(), 4 * H);
            rows(rows_n, [&](size_t r) {
                for (size_t k = 0; k < 4 * H; ++k) f[r * 4 * H + k] = gelu(f[r * 4 * H + k]);
            });
            gemm(B.fc2, f.data(), rows_n, 4 * H, x.data(), H, true);
        }
        rows(rows_n, [&](size_t r) { layer_norm(x.data() + r * H, T.nw.data(), T.nb.data(), 1e-5f, y.data() + r * H, H); });
        return y;
    }

    // ---- the backbone over the branches: the last rows' hidden states after the final norm
    void last_hidden(cpu_decoder::KvCache& cache, std::vector<float>& rows_x, size_t R, float* hidden) {
        decoder_->forward(cache, rows_x.data(), R, nullptr);
        cpu_text::rms_row(rows_x.data() + (R - 1) * D_, hidden, D_, lm_.norm.data(), lm_.d.eps);
    }

    // The level of a coarse frame, the magnitudes of its bands: about 1 is silence, 50 to 100 loud speech
    float frame_level(const float* v) const {
        float s = 0.f;
        for (size_t c = 0; c < C_; ++c)
            s += std::exp(v[c] * (mel_std_[2 * c] + mel_std_[2 * c + 1]) + mel_mean_[2 * c] + mel_mean_[2 * c + 1]);
        return std::sqrt(s);
    }

    // made_coarse, made_freq (made_coarse null: not wanted): this speech's own prompt_coarse and prompt_freq.
    std::vector<float> synthesize(const std::vector<int32_t>& target, const std::vector<int32_t>& ref_ids, const std::vector<float>& prompt_coarse,
                                  const std::vector<float>& prompt_freq, const Request& r, uint64_t seed, const Progress& progress, size_t chunk,
                                  size_t chunks, std::vector<float>* made_coarse, std::vector<float>* made_freq, const Ends& ends) {
        const auto t0 = Clock::now();
        const bool cloning = !prompt_coarse.empty();
        std::vector<int32_t> ids = ref_ids;
        ids.insert(ids.end(), target.begin(), target.end());
        const float text_g = r.guidance >= 0.f ? r.guidance : text_guidance_;
        const int steps = r.steps > 0 ? r.steps : steps_;
        const bool use_text = std::abs(text_g) > 1e-6f, use_speaker = cloning && std::abs(speaker_guidance_) > 1e-6f;
        const bool guided = use_text || use_speaker;
        const size_t branches = guided ? (use_speaker ? 3 : 2) : 1;
        // the prefixes
        std::vector<float> words(ids.size() * D_);
        decoder_->embed(ids.data(), ids.size(), words.data());
        std::vector<float> prime(special_.begin(), special_.begin() + static_cast<std::ptrdiff_t>(D_));
        prime.insert(prime.end(), words.begin(), words.end());
        prime.insert(prime.end(), special_.begin() + static_cast<std::ptrdiff_t>(D_), special_.begin() + static_cast<std::ptrdiff_t>(2 * D_));
        std::vector<std::vector<float>> prefixes(branches, prime);
        for (size_t b = 1; b < branches; ++b)
            for (size_t i = 0; i < ids.size(); ++i) std::copy(null_text_.begin(), null_text_.end(), prefixes[b].begin() + static_cast<std::ptrdiff_t>((i + 1) * D_));
        if (cloning) {
            const size_t pf = prompt_coarse.size() / C_;
            std::vector<float> pe(pf * D_);
            gemm(proj_, prompt_coarse.data(), pf, C_, pe.data(), D_);
            for (size_t b = 0; b < branches; ++b) {
                if (b == 2) prefixes[b].insert(prefixes[b].end(), pe.size(), 0.0f);
                else prefixes[b].insert(prefixes[b].end(), pe.begin(), pe.end());
            }
        }
        const double fps = static_cast<double>(rate_) / static_cast<double>(hop_) / 2;
        const int64_t maxf = std::min(max_frames(), static_cast<int64_t>(ends.most * fps)), minf = min_frames();
        const size_t P = prefixes[0].size() / D_;
        if (P + static_cast<size_t>(maxf) > max_positions_) throw std::invalid_argument("VoxMel's input and generation exceed its context");
        std::vector<cpu_decoder::KvCache> caches;
        std::vector<float> hidden(branches * D_);
        for (size_t b = 0; b < branches; ++b) {
            caches.emplace_back(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + 64);
            last_hidden(caches[b], prefixes[b], P, hidden.data() + b * D_);
        }
        const auto stop_logit = [&] {
            float s = 0.f;
            for (size_t k = 0; k < D_; ++k) s += hidden[k] * stop_[k];
            return s;
        };
        float stop = stop_logit();
        Noise noise(seed);
        std::vector<float> coarse, emb(D_), row(D_);
        double flow_s = 0, lm_s = 0;
        float loudest = 0.f;
        int64_t first_sound = -1, last_sound = -1;
        size_t breaks = ends.breaks;
        bool paused = false;
        for (int64_t frame = 0; frame < maxf; ++frame) {
            if (progress && frame % 8 == 0 && !progress("step", static_cast<int>(chunk * static_cast<size_t>(maxf) + static_cast<size_t>(frame)), static_cast<int>(chunks * static_cast<size_t>(maxf))))
                throw Cancelled();
            if ((stop > 0 && frame > minf && !coarse.empty()) || paused) break;
            std::vector<float> conditioning = hidden;
            if (guided && branches == 2) conditioning.insert(conditioning.end(), hidden.begin() + static_cast<std::ptrdiff_t>(D_), hidden.begin() + static_cast<std::ptrdiff_t>(2 * D_));
            const auto t1 = Clock::now();
            const std::vector<float> values = sample_flow(coarse_, conditioning, 1, guided ? 3 : 1, noise.next(C_), steps, text_g, use_speaker ? speaker_guidance_ : 0.0f);
            flow_s += since(t1);
            coarse.insert(coarse.end(), values.begin(), values.end());
            const float level = frame_level(values.data());
            loudest = std::max(loudest, level);
            if (level > std::max(1.f, 0.02f * loudest)) {
                if (first_sound < 0) first_sound = frame;
                else if (breaks && static_cast<double>(frame - last_sound - 1) >= Output::kInner * fps) --breaks;
                last_sound = frame;
            }
            paused = first_sound >= 0 && !breaks && static_cast<double>(last_sound + 1 - first_sound) >= ends.from * fps && static_cast<double>(frame - last_sound) >= ends.pause * fps;
            if (frame + 1 < maxf && !paused) {
                const auto t2 = Clock::now();
                gemm(proj_, values.data(), 1, C_, emb.data(), D_);
                // the branches' next rows in one step (the weights read once)
                std::vector<float> xs(branches * D_);
                std::vector<cpu_decoder::KvCache*> cs;
                for (size_t b = 0; b < branches; ++b) {
                    std::copy(emb.begin(), emb.end(), xs.begin() + static_cast<std::ptrdiff_t>(b * D_));
                    cs.push_back(&caches[b]);
                }
                decoder_->forward_rows(cs, xs.data());
                for (size_t b = 0; b < branches; ++b) cpu_text::rms_row(xs.data() + b * D_, hidden.data() + b * D_, D_, lm_.norm.data(), lm_.d.eps);
                stop = stop_logit();
                lm_s += since(t2);
            }
        }
        const size_t frames = coarse.size() / C_;
        if (timing() && paused) std::fprintf(stderr, "  timing voxmel: ended at a pause after %.2f s\n", static_cast<double>(last_sound + 1) / fps);
        if (!ends.last && !(stop > 0) && !paused) {
            if (timing()) std::fprintf(stderr, "  timing voxmel: %zu coarse frames in %.2f s and no end: made again\n", frames, since(t0));
            return {};
        }
        const auto t3 = Clock::now();
        if (progress && !progress("decode", static_cast<int>(chunk), static_cast<int>(chunks))) throw Cancelled();
        // the residual tiers
        if (made_coarse) *made_coarse = coarse;
        std::vector<float> x = std::move(coarse);
        for (size_t t = 0; t < tiers_.size(); ++t) {
            const std::vector<float>& prompt = t == 0 ? prompt_coarse : prompt_freq;
            std::vector<float> known = prompt;
            known.insert(known.end(), x.begin(), x.end());
            if (t > 0 && progress && !progress("decode", static_cast<int>(chunk), static_cast<int>(chunks))) throw Cancelled();
            const std::vector<float> cond = tier_condition(tiers_[t], known);
            const size_t rows_n = known.size() / C_;
            std::vector<float> detail = sample_flow(tiers_[t].flow, cond, rows_n, 1, noise.next(known.size()), steps, 0.f, 0.f, [&] {
                if (progress && !progress("decode", static_cast<int>(chunk), static_cast<int>(chunks))) throw Cancelled();
            });
            if (detail_norm_)
                for (size_t i = 0; i < detail.size(); ++i) detail[i] = detail[i] * tiers_[t].scale[i % C_] + tiers_[t].mean[i % C_];
            std::vector<float> rec(x.size() * 2);
            const size_t pv = prompt.size();
            for (size_t i = 0; i < x.size(); ++i) {
                const float sum = x[i] + detail[pv + i], diff = x[i] - detail[pv + i];
                if (t == 0) {
                    const size_t tt = i / C_, c = i % C_;
                    rec[(2 * tt) * C_ + c] = sum;
                    rec[(2 * tt + 1) * C_ + c] = diff;
                } else {
                    rec[2 * i] = sum;
                    rec[2 * i + 1] = diff;
                }
            }
            x = std::move(rec);
            if (made_coarse && t == 0) *made_freq = x;
        }
        for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * mel_std_[i % mels_] + mel_mean_[i % mels_];
        const double tier_s = since(t3);
        const auto t4 = Clock::now();
        std::vector<float> audio = vocos(x);
        if (timing())
            std::fprintf(stderr, "  timing voxmel: %zu coarse frames: flow %.2f s, backbone %.2f s (%.1f ms a frame); tiers %.2f s; vocoder %.2f s; total %.2f s\n",
                         frames, flow_s, lm_s, frames ? (flow_s + lm_s) * 1000.0 / static_cast<double>(frames) : 0.0, tier_s, since(t4), since(t0));
        if (const char* dump = std::getenv("STRIXFLOW_VOXMEL_DUMP"); dump && *dump)
            if (FILE* fp = std::fopen((std::string(dump) + "/voxmel_mel.f32").c_str(), "wb")) {
                std::fwrite(x.data(), 4, x.size(), fp);
                std::fclose(fp);
            }
        return audio;
    }

    // ---- the reference's log mel [frames][mels]
    std::vector<float> reference_mel(const std::vector<float>& mono) const {
        constexpr size_t n_fft = 1024;
        const size_t pad = n_fft / 2, n = mono.size(), bins = n_fft / 2 + 1;
        std::vector<double> padded(n + 2 * pad);
        for (size_t i = 0; i < padded.size(); ++i) {
            ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
            if (s < 0) s = -s;
            if (s >= static_cast<ptrdiff_t>(n)) s = 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
            padded[i] = mono[static_cast<size_t>(std::clamp<ptrdiff_t>(s, 0, static_cast<ptrdiff_t>(n) - 1))];
        }
        const size_t F = 1 + (padded.size() - n_fft) / hop_;
        std::vector<float> mel(F * mels_);
        std::vector<std::complex<double>> a(n_fft);
        std::vector<double> mag(bins);
        for (size_t f = 0; f < F; ++f) {
            for (size_t i = 0; i < n_fft; ++i) a[i] = padded[f * hop_ + i] * static_cast<double>(window_[i]);
            audio::fft(a);
            for (size_t k = 0; k < bins; ++k) mag[k] = std::abs(a[k]);
            for (size_t m = 0; m < mels_; ++m) {
                double s = 0;
                for (size_t k = 0; k < bins; ++k) s += static_cast<double>(filterbank_[m * bins + k]) * mag[k];
                mel[f * mels_ + m] = std::log(std::max(static_cast<float>(s), 1e-5f));
            }
        }
        return mel;
    }

    // ---- Vocos
    void load_vocos(const gguf::File& g) {
        const auto f = [&](const std::string& n) { return g.floats("vocos/" + n); };
        const auto shape = [&](const std::string& n) { return g.tensor("vocos/" + n).shape; };
        vch_ = static_cast<size_t>(shape("backbone.embed.weight").at(0));
        embed_ = pack(f("backbone.embed.weight"), f("backbone.embed.bias"), vch_, mels_, 7);
        vnorm_w_ = f("backbone.norm.weight");
        vnorm_b_ = f("backbone.norm.bias");
        vfinal_w_ = f("backbone.final_layer_norm.weight");
        vfinal_b_ = f("backbone.final_layer_norm.bias");
        for (size_t i = 0; g.has_tensor("vocos/backbone.convnext." + std::to_string(i) + ".dwconv.weight"); ++i) {
            const std::string p = "backbone.convnext." + std::to_string(i) + ".";
            VBlock b;
            b.dw = f(p + "dwconv.weight");
            b.dw_b = f(p + "dwconv.bias");
            b.nw = f(p + "norm.weight");
            b.nb = f(p + "norm.bias");
            const size_t inter = static_cast<size_t>(shape(p + "pwconv1.weight").at(0));
            b.pw1 = pack(f(p + "pwconv1.weight"), f(p + "pwconv1.bias"), inter, vch_, 1);
            // gamma (W x + b) as the GEMM's scale and bias
            b.gamma = f(p + "gamma");
            std::vector<float> b2 = f(p + "pwconv2.bias");
            for (size_t k = 0; k < vch_; ++k) b2[k] *= b.gamma[k];
            b.pw2 = pack(f(p + "pwconv2.weight"), b2, vch_, inter, 1);
            vblocks_.push_back(std::move(b));
        }
        head_ = pack(f("head.out.weight"), f("head.out.bias"), static_cast<size_t>(shape("head.out.weight").at(0)), vch_, 1);
        istft_window_.resize(1024);
        for (size_t i = 0; i < 1024; ++i) istft_window_[i] = 0.5f * (1 - std::cos(2.0f * 3.14159265358979323846f * static_cast<float>(i) / 1024.0f));
    }

    void fgemm(oobleck::ops::Pool& pool, const G& g, const float* x, size_t ldx, size_t rows_n, float* y, size_t ldy, bool add = false,
               const float* scale = nullptr) const {
        oobleck::ops::Conv c{};
        c.x = x;
        c.ldx = ldx;
        for (size_t j = 0; j < g.off.size(); ++j) c.off[j] = g.off[j];
        c.taps = g.off.size();
        c.cin = g.cin;
        c.w32 = g.w.data();
        c.scale = scale;
        c.bias = g.b.data();
        c.n = g.n;
        c.rows = rows_n;
        c.y = y;
        c.ystep = ldy;
        c.add = add;
        oobleck::ops::run(pool, fisa_, {c});
    }

    std::vector<float> vocos(const std::vector<float>& mel) {
        const size_t T = mel.size() / mels_, Cv = vch_, M = 4;
        oobleck::ops::Pool pool(std::max(1u, std::thread::hardware_concurrency()));
        // the embedding conv (kernel 7, zeros outside): the input with 3 zero rows a side
        std::vector<float> in((T + 2 * M) * mels_, 0.f);
        std::memcpy(in.data() + M * mels_, mel.data(), mel.size() * 4);
        const size_t Cp = embed_.n;
        std::vector<float> x((T + 2 * M) * Cp, 0.f), y(T * Cp), h(T * vblocks_[0].pw1.n);
        fgemm(pool, embed_, in.data() + M * mels_, mels_, T, x.data() + M * Cp, Cp);
        for (size_t t = 0; t < T; ++t) layer_norm(x.data() + (M + t) * Cp, vnorm_w_.data(), vnorm_b_.data(), 1e-6f, x.data() + (M + t) * Cp, Cv);
        for (const VBlock& b : vblocks_) {
            const size_t I = b.pw1.n;
            // the depthwise conv (kernel 7, centred) and LayerNorm into y
            pool.run(T, [&](size_t t) {
                float* d = y.data() + t * Cp;
                for (size_t c = 0; c < Cv; ++c) {
                    float s = b.dw_b[c];
                    for (size_t j = 0; j < 7; ++j) s += b.dw[c * 7 + j] * x[(M + t + j - 3) * Cp + c];
                    d[c] = s;
                }
                layer_norm(d, b.nw.data(), b.nb.data(), 1e-6f, d, Cv);
            });
            fgemm(pool, b.pw1, y.data(), Cp, T, h.data(), I);
            pool.run(T, [&](size_t t) {
                for (size_t k = 0; k < I; ++k) h[t * I + k] = gelu(h[t * I + k]);
            });
            fgemm(pool, b.pw2, h.data(), I, T, x.data() + M * Cp, Cp, true, b.gamma.data());
        }
        for (size_t t = 0; t < T; ++t) layer_norm(x.data() + (M + t) * Cp, vfinal_w_.data(), vfinal_b_.data(), 1e-6f, y.data() + t * Cp, Cv);
        const size_t O = head_.n, bins = 513;
        std::vector<float> spec(T * O);
        fgemm(pool, head_, y.data(), Cp, T, spec.data(), O);
        // the ISTFT: "same" padding, then half a hop a side
        constexpr size_t n_fft = 1024;
        const size_t hop = hop_, out_size = (T - 1) * hop + n_fft, pad = (n_fft - hop) / 2;
        std::vector<float> framed(T * n_fft), folded(out_size, 0.f), env(out_size, 0.f);
        pool.run(T, [&](size_t t) {
            std::vector<std::complex<double>> a(n_fft);
            const float* r = spec.data() + t * O;
            for (size_t k = 0; k < bins; ++k) {
                const float mag = std::min(std::exp(r[k]), 100.0F), ph = r[bins + k];
                a[k] = std::complex<double>(mag * std::cos(ph), mag * std::sin(ph));
            }
            for (size_t k = 1; k < n_fft / 2; ++k) a[n_fft - k] = std::conj(a[k]);
            a[0] = std::complex<double>(a[0].real(), 0.0);
            a[n_fft / 2] = std::complex<double>(a[n_fft / 2].real(), 0.0);
            for (auto& v : a) v = std::conj(v);
            audio::fft(a);
            for (size_t i = 0; i < n_fft; ++i) framed[t * n_fft + i] = static_cast<float>(a[i].real() / static_cast<double>(n_fft));
        });
        for (size_t t = 0; t < T; ++t)
            for (size_t i = 0; i < n_fft; ++i) {
                folded[t * hop + i] += framed[t * n_fft + i] * istft_window_[i];
                env[t * hop + i] += istft_window_[i] * istft_window_[i];
            }
        const size_t samples = out_size - 2 * pad;
        std::vector<float> audio(samples);
        for (size_t i = 0; i < samples; ++i) {
            const float den = env[i + pad];
            if (den <= 1e-11f) throw std::runtime_error("voxmel: the ISTFT window envelope underflows");
            audio[i] = folded[i + pad] / den;
        }
        if (audio.size() <= hop) return {};
        return std::vector<float>(audio.begin() + static_cast<std::ptrdiff_t>(hop / 2), audio.end() - static_cast<std::ptrdiff_t>(hop / 2));
    }

    struct VBlock {
        std::vector<float> dw, dw_b, nw, nb, gamma;
        G pw1, pw2;
    };

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    oobleck::ops::Isa fisa_;
    Info info_;
    Tokenize tok_;
    LiveRate live_rate_{1.27, 1.0, 1.0};
    size_t D_ = 896, C_ = 50, mels_ = 100, hop_ = 256, tier_hidden_ = 1024, tier_heads_ = 8, max_positions_ = 32768, vch_ = 512;
    int rate_ = 24000, steps_ = 32;
    float text_guidance_ = 3.5f, speaker_guidance_ = 3.0f;
    bool detail_norm_ = true;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    DLinear proj_;
    std::vector<float> stop_, special_, null_text_, mel_mean_, mel_std_, filterbank_, window_;
    Flow coarse_;
    std::vector<Tier> tiers_;
    G embed_, head_;
    std::vector<float> vnorm_w_, vnorm_b_, vfinal_w_, vfinal_b_, istft_window_;
    std::vector<VBlock> vblocks_;
    avector<uint16_t> xb_;
};

}  // namespace

bool is_voxmel(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "tokenizer.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        const json& m = c.at("model");
        const auto axes = m.at("split_axes").get<std::vector<std::string>>();
        if (axes != std::vector<std::string>{"t", "f"} || m.at("tier_attn_window").at("t").get<int>() != -1 ||
            m.at("tier_attn_window").at("f").get<int>() != 0 || m.at("sample_rate").get<int>() != 24000 || m.at("hop_length").get<int>() != 256 ||
            m.at("n_mels").get<int>() != 100)
            return no("its architecture is not the one audio.cpp runs");
        if (c.at("backbone").value("model_type", std::string()) != "qwen2") return no("its backbone is not Qwen2");
        for (const char* t : {"model/coarse_flow.in_proj.weight", "model/up_tiers.1.flow.in_proj.weight", "vocos/head.out.weight", "model/stop_token_head.weight"})
            if (!g.has_tensor(t)) return no(std::string("it has no ") + t);
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not VoxMel's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_voxmel(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer) {
    return std::make_unique<VoxMelModel>(std::move(g), make_tokenizer);
}

}  // namespace open_diffusion::speech

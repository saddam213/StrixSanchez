// Microsoft's VibeVoice ASR (audio.cpp's vibevoice_asr) from its GGUF: a transcript in turns, each with its speaker,
// its start and its end, written by a language model as JSON.
//
//   front end   24 kHz mono, scaled to -25 dB FS (and under 1.0)
//   tokenizers  two causal convolution encoders over the samples, acoustic (64 values a frame) and semantic (128),
//               each 7 stages of 32 to 2048 channels: a strided convolution (kernel 7, then twice the stride: 2, 2, 4,
//               5, 5, 8, so 7.5 frames a second) and 3 blocks (8 in the last stage) of RMSNorm, a depthwise
//               convolution of 7, a scale, and RMSNorm, a GELU feed forward of 4 times the width, a scale; a head
//               convolution of 7. Every convolution sees the past only (its padding is on the left), so audio is
//               encoded in segments of 60 s that hand their last frames on, as audio.cpp's streaming encoder does
//   noise       the acoustic frames are the encoder's means plus Gaussian noise of one random scale for the clip
//               (fix_std 0.5 / 0.8 times a normal value), audio.cpp's emulation of torch.randn on a CUDA device in
//               bf16 (Philox 4x32-10, Box-Muller) with its seed 1234
//   connectors  Linear, RMSNorm, Linear to the language model's width for each, the two added
//   prompt      ChatML: the system turn "You are a helpful assistant that transcribes audio input into text output in
//               JSON format.", the user turn <|object_ref_start|>, a <|box_start|> per frame (their embeddings
//               replaced by the audio rows), <|object_ref_end|>, a line break and "This is a 12.34 seconds audio,
//               please transcribe it with these keys: Start time, End time, Speaker ID, Content" (with a request's
//               prompt: "..., with extra info: {prompt}\n\nPlease transcribe it with these keys: ..."); no assistant
//               header, the model writes it
//   decoding    Qwen2.5 7B (cpu_decoder.hpp's load_qwen2, Q8_0 weights kept 8-bit), greedy to <|endoftext|>
//   text        the first JSON array (or object) of the text: an entry's "Start time", "End time", "Speaker ID" and
//               "Content" are a segment (the speaker's label "S01" for the model's speaker 0); the transcript is the
//               contents joined by spaces. Text that is not JSON is one segment as written
//   long audio  one pass up to 20 minutes (audio.cpp's), longer audio in pieces cut at a pause in the 30 s before
//               that (audio.cpp: fixed cuts); a piece numbers its speakers on its own
//               (STRIXFLOW_VIBEVOICE_SECONDS: another length, 30 at the least)
//
// The language model's token steps and its head run on the NPU where the library has a program of its shape
// (npu_lm_set.hpp, README "Token steps on the NPU") and not in low memory mode. The rest runs on the CPU: the tokenizers are
// convolutions over samples, which no kernel set holds.

#include "asr_chunks.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"
#include "cpu_decoder.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "npu_lm_set.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

using cpu_text::avector;

double since_v(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

bool space_v(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

std::string trim_v(std::string s) {
    while (!s.empty() && space_v(s.back())) s.pop_back();
    size_t a = 0;
    while (a < s.size() && space_v(s[a])) ++a;
    return s.substr(a);
}

// audio.cpp's torch_cuda_randn_element in bf16: element `index` of torch.randn on a CUDA device
float randn_bf16(uint64_t seed, uint64_t index) {
    uint32_t x = 0, y = 0, z = static_cast<uint32_t>(index), w = static_cast<uint32_t>(index >> 32U);
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32U);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53U) * x, p1 = static_cast<uint64_t>(0xCD9E8D57U) * z;
        const uint32_t nx = static_cast<uint32_t>(p1 >> 32U) ^ y ^ k0, ny = static_cast<uint32_t>(p1);
        const uint32_t nz = static_cast<uint32_t>(p0 >> 32U) ^ w ^ k1, nw = static_cast<uint32_t>(p0);
        x = nx, y = ny, z = nz, w = nw;
        k0 += 0x9E3779B9U;
        k1 += 0xBB67AE85U;
    }
    constexpr float inv = 2.3283064365386963e-10F, inv2pi = 1.4629180792671596e-09F;
    const float radius = std::sqrt(-2.0F * std::log(static_cast<float>(x) * inv + inv * 0.5F));
    const float v = radius * std::sin(static_cast<float>(y) * inv2pi + inv2pi * 0.5F);
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    bits &= 0xFFFF0000U;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

// audio.cpp's extra_padding_for_conv1d: the zero frames after the last one so that no input frame is left over
size_t extra_padding(size_t length, size_t kernel, size_t stride, size_t padding_total) {
    const double frames = static_cast<double>(static_cast<ptrdiff_t>(length) - static_cast<ptrdiff_t>(kernel) + static_cast<ptrdiff_t>(padding_total)) /
                              static_cast<double>(stride) + 1.0;
    const ptrdiff_t n = static_cast<ptrdiff_t>(std::ceil(frames));
    if (n <= 0) throw std::runtime_error("vibevoice asr: the audio is too short");
    const ptrdiff_t ideal = (n - 1) * static_cast<ptrdiff_t>(stride) + static_cast<ptrdiff_t>(kernel) - static_cast<ptrdiff_t>(padding_total);
    return ideal > static_cast<ptrdiff_t>(length) ? static_cast<size_t>(ideal - static_cast<ptrdiff_t>(length)) : 0;
}

// A causal convolution as a Linear over rows of K frames: W[o][k cin + c] = w[o][c][k]
struct TConv {
    cpu_decoder::DLinear L;
    size_t K = 0, stride = 1, cin = 0, cout = 0;
    size_t context() const { return K - stride; }
};

struct TBlock {
    std::vector<float> norm, gamma, ffn_norm, ffn_gamma, mix_w, mix_b;   // mix_w [K][C]
    size_t K = 0;
    cpu_decoder::DLinear l1, l2;
};

struct TEncoder {
    std::vector<TConv> down;
    std::vector<std::vector<TBlock>> stages;
    TConv head;
    float eps = 1e-5f;
    size_t dim = 0, hop = 1;
};

// The frames every convolution hands to the next segment, in the order they run
struct TState {
    std::vector<std::vector<float>> cache;
    size_t next = 0;
};

struct Connector {
    cpu_decoder::DLinear fc1, fc2;
    std::vector<float> norm;
};

class VibeVoice final : public Engine {
public:
    VibeVoice(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, const Options& options)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const json cfg = json::parse(model_text(g, "config.json"));
        const json& t = cfg.at("decoder_config");
        acoustic_ = load_encoder(cfg.at("acoustic_tokenizer_config"), "model.acoustic_tokenizer.encoder.");
        semantic_ = load_encoder(cfg.at("semantic_tokenizer_config"), "model.semantic_tokenizer.encoder.");
        fix_std_ = cfg.at("acoustic_tokenizer_config").value("fix_std", 0.5f);
        if (acoustic_.hop != semantic_.hop || cfg.at("acoustic_tokenizer_config").value("std_dist_type", std::string("gaussian")) != "gaussian" ||
            !(fix_std_ > 0.f))
            throw std::runtime_error("vibevoice asr: an unsupported tokenizer configuration");
        cpu_decoder::Dims d;
        d.layers = t.at("num_hidden_layers").get<size_t>();
        d.dim = t.at("hidden_size").get<size_t>();
        d.ffn = t.at("intermediate_size").get<size_t>();
        d.heads = t.at("num_attention_heads").get<size_t>();
        d.kv_heads = t.at("num_key_value_heads").get<size_t>();
        d.head_dim = d.dim / d.heads;
        d.eps = t.value("rms_norm_eps", 1e-6f);
        d.theta = t.value("rope_theta", 1e6);
        max_positions_ = t.value("max_position_embeddings", 131072);
        const auto connector = [&](const std::string& p, size_t in) {
            Connector c;
            c.fc1 = cpu_decoder::make_linear(pool_, g, {{p + "fc1.weight", d.dim}}, in, true, p + "fc1.bias");
            c.norm = g.floats(p + "norm.weight", d.dim);
            c.fc2 = cpu_decoder::make_linear(pool_, g, {{p + "fc2.weight", d.dim}}, d.dim, true, p + "fc2.bias");
            return c;
        };
        acoustic_c_ = connector("model.acoustic_connector.", acoustic_.dim);
        semantic_c_ = connector("model.semantic_connector.", semantic_.dim);
        const std::string tj = model_text(g, "tokenizer.json");
        tok_ = make_tokenizer(tj);
        const json tokens = json::parse(tj);
        for (const auto& at : tokens.at("added_tokens"))
            if (at.value("special", false)) {
                special_.insert(at.at("id").get<int32_t>());
                markers_.push_back(at.at("content").get<std::string>());
            }
        pad_ = tok_.id("<|box_start|>");
        eos_ = tok_.id("<|endoftext|>");
        if (pad_ < 0 || eos_ < 0 || tok_.id("<|object_ref_start|>") < 0 || tok_.id("<|object_ref_end|>") < 0)
            throw std::runtime_error("vibevoice asr: the tokenizer does not have the model's audio tokens");
        const std::string lp = "model.language_model.";
        lm_ = cpu_decoder::load_qwen2(pool_, g, d, lp + "layers.", lp + "norm.weight", lp + "embed_tokens.weight", true);
        lm_.head = cpu_decoder::make_linear(pool_, g, {{"lm_head.weight", lm_.d.vocab}}, d.dim, true);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        // the language model's token steps and its head on the NPU where the library has a program of its shape
        // (npu_lm_set.hpp; Qwen2's q, k and v biases are the program's); the tokenizers, the connectors and the prompt
        // stay on the CPU
        if (!options.cpu && !options.low_memory) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, true, "vibevoice");
        piece_seconds_ = 1200.0;
        if (const char* s = std::getenv("STRIXFLOW_VIBEVOICE_SECONDS")) piece_seconds_ = std::min(3600.0, std::max(30.0, std::atof(s)));
        info_.model = "vibevoice";
        info_.max_tokens = static_cast<int>(kMaxTokens);
        info_.sample_rate = kRate;
        info_.window_seconds = static_cast<int>(piece_seconds_);
        info_.flags = kSpeakers | kDetect | kPrompt;
        info_.default_language = "";
        if (const char* dump = std::getenv("STRIXFLOW_ASR_DUMP")) dump_ = dump;
        if (timing())
            std::fprintf(stderr, "  timing vibevoice: loaded in %.2f s (tokenizers of %zu and %zu values a frame, LM %zu layers at %zu, %.2f GB of LM weights)\n",
                         since_v(t0), acoustic_.dim, semantic_.dim, d.layers, d.dim, lm_.bytes() / 1e9);
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return false; }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        const std::string context = trim_v(request.prompt);
        for (const std::string& m : markers_)
            if (!m.empty() && context.find(m) != std::string::npos) throw std::invalid_argument("the prompt holds the model's marker '" + m + "'");
        Result result;
        if (audio.empty()) return result;
        const size_t limit = static_cast<size_t>(piece_seconds_ * kRate);
        std::vector<std::pair<size_t, size_t>> pieces =
            audio.size() > limit ? pause_pieces(audio, limit, std::min<size_t>(30 * kRate, limit / 4), kRate / 10) : std::vector<std::pair<size_t, size_t>>{{0, audio.size()}};
        pad_last_piece<size_t>(pieces, kRate / 10);
        const size_t chunks = pieces.size();
        for (size_t c = 0; c < chunks; ++c) {
            const auto check = [&]() {
                if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks))) throw Cancelled();
            };
            check();
            const size_t a = pieces[c].first, b = pieces[c].second;
            std::vector<float> clip(audio.begin() + static_cast<std::ptrdiff_t>(a), audio.begin() + static_cast<std::ptrdiff_t>(b));
            const double offset = static_cast<double>(a) / kRate, length = static_cast<double>(b - a) / kRate;
            const size_t max_tokens = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens) : kMaxTokens;
            const std::string raw = transcribe_piece(clip, context, max_tokens, result, c, check);
            const size_t first = result.segments.size();
            parse(raw, offset, length, result);
            for (size_t i = first; i < result.segments.size(); ++i)
                if (!result.segments[i].text.empty()) result.text += (result.text.empty() ? "" : " ") + result.segments[i].text;
            ++result.windows;
        }
        return result;
    }

private:
    static constexpr int kRate = 24000;
    static constexpr size_t kSegmentSamples = 60 * kRate, kMaxTokens = 32768, kPrefillRows = 256, kCheckTokens = 8;
    static constexpr uint64_t kSeed = 1234;

    TEncoder load_encoder(const json& c, const std::string& p) {
        const gguf::File& g = *g_;
        if (!c.value("causal", true) || c.value("mixer_layer", std::string("depthwise_conv")) != "depthwise_conv" ||
            c.value("layernorm", std::string("RMSNorm")) != "RMSNorm" || !c.value("disable_last_norm", true) || c.value("channels", 1) != 1 ||
            c.value("pad_mode", std::string("constant")) != "constant" || c.value("conv_norm", std::string("none")) != "none")
            throw std::runtime_error("vibevoice asr: an unsupported tokenizer configuration");
        TEncoder e;
        e.eps = c.value("layernorm_eps", 1e-5f);
        e.dim = c.at("vae_dim").get<size_t>();
        std::vector<size_t> depths;
        const std::string ds = c.at("encoder_depths").get<std::string>();
        for (size_t i = 0; i < ds.size();) {
            const size_t j = std::min(ds.find('-', i), ds.size());
            depths.push_back(static_cast<size_t>(std::stoul(ds.substr(i, j - i))));
            i = j + 1;
        }
        const std::vector<size_t> ratios = c.at("encoder_ratios").get<std::vector<size_t>>();
        if (depths.size() != ratios.size() + 1) throw std::runtime_error("vibevoice asr: the tokenizer's stages and ratios do not match");
        const auto conv = [&](const std::string& n, size_t stride) {
            const gguf::Tensor& w = g.tensor(n + ".weight");
            if (w.shape.size() != 3) throw std::runtime_error("vibevoice asr: " + n + " is not a convolution");
            TConv k;
            k.cout = static_cast<size_t>(w.shape[0]);
            k.cin = static_cast<size_t>(w.shape[1]);
            k.K = static_cast<size_t>(w.shape[2]);
            k.stride = stride;
            if (k.K < stride || k.cout % 16 != 0) throw std::runtime_error("vibevoice asr: " + n + " has an unsupported shape");
            const std::vector<float> v = g.floats(n + ".weight", k.cout * k.cin * k.K);
            const size_t in = (k.K * k.cin + 1) / 2 * 2;
            std::vector<float> f(k.cout * in, 0.f);
            for (size_t o = 0; o < k.cout; ++o)
                for (size_t ch = 0; ch < k.cin; ++ch)
                    for (size_t j = 0; j < k.K; ++j) f[o * in + j * k.cin + ch] = v[(o * k.cin + ch) * k.K + j];
            k.L = cpu_decoder::make_linear(pool_, f, k.cout, in, g.floats(n + ".bias", k.cout));
            return k;
        };
        e.stages.resize(depths.size());
        for (size_t s = 0; s < depths.size(); ++s) {
            const size_t stride = s == 0 ? 1 : ratios[ratios.size() - s];
            e.hop *= stride;
            e.down.push_back(conv(p + "downsample_layers." + std::to_string(s) + ".0.conv.conv", stride));
            const size_t C = e.down.back().cout;
            for (size_t b = 0; b < depths[s]; ++b) {
                const std::string q = p + "stages." + std::to_string(s) + "." + std::to_string(b) + ".";
                TBlock B;
                B.norm = g.floats(q + "norm.weight", C);
                B.gamma = g.floats(q + "gamma", C);
                B.ffn_norm = g.floats(q + "ffn_norm.weight", C);
                B.ffn_gamma = g.floats(q + "ffn_gamma", C);
                const gguf::Tensor& mw = g.tensor(q + "mixer.conv.conv.conv.weight");
                if (mw.shape.size() != 3 || static_cast<size_t>(mw.shape[0]) != C || mw.shape[1] != 1)
                    throw std::runtime_error("vibevoice asr: " + q + "mixer is not a depthwise convolution");
                B.K = static_cast<size_t>(mw.shape[2]);
                const std::vector<float> v = g.floats(q + "mixer.conv.conv.conv.weight", C * B.K);
                B.mix_w.resize(B.K * C);
                for (size_t ch = 0; ch < C; ++ch)
                    for (size_t j = 0; j < B.K; ++j) B.mix_w[j * C + ch] = v[ch * B.K + j];
                B.mix_b = g.floats(q + "mixer.conv.conv.conv.bias", C);
                const size_t F = static_cast<size_t>(g.tensor(q + "ffn.linear1.weight").shape[0]);
                B.l1 = cpu_decoder::make_linear(pool_, g, {{q + "ffn.linear1.weight", F}}, C, true, q + "ffn.linear1.bias");
                B.l2 = cpu_decoder::make_linear(pool_, g, {{q + "ffn.linear2.weight", C}}, F, true, q + "ffn.linear2.bias");
                e.stages[s].push_back(std::move(B));
            }
        }
        e.head = conv(p + "head.conv.conv", 1);
        if (e.head.cout != e.dim) throw std::runtime_error("vibevoice asr: the tokenizer's head is not its vae_dim wide");
        return e;
    }

    // fn(first, last) over [0, n) in blocks of `block` on the pool
    template <typename Fn>
    void blocks(size_t n, size_t block, const Fn& fn) {
        pool_.run((n + block - 1) / block, [&](size_t i) { fn(i * block, std::min(n, (i + 1) * block)); });
    }

    // y [rows][L.out] = x W^T + b over fp32 rows, a batch of rows at a time
    void lin(const cpu_decoder::DLinear& L, const float* x, size_t rows, float* y) {
        const size_t in = L.in, ldx = in + 32, batch = std::max<size_t>(64, (size_t(16) << 20) / ldx);
        xb_.resize(std::max(xb_.size(), std::min(rows, batch) * ldx));
        for (size_t r0 = 0; r0 < rows; r0 += batch) {
            const size_t n = std::min(batch, rows - r0);
            blocks(n, 64, [&](size_t a, size_t b) {
                for (size_t r = a; r < b; ++r) cpu_text::bf16_row(isa_, x + (r0 + r) * in, nullptr, 1.f, xb_.data() + r * ldx, in);
            });
            cpu_decoder::gemm(pool_, isa_, n, {{xb_.data(), ldx, &L, y + r0 * L.out, L.out, false}});
        }
    }

    // A convolution over this segment's frames x [T][cin] after the frames the segment before left; last: the clip
    // ends here (zero frames are added so that every frame is read)
    std::vector<float> conv(const TConv& c, TState& st, const std::vector<float>& x, size_t T, bool last, size_t* out_frames) {
        const size_t ctx = c.context(), cin = c.cin, K = c.K, in = c.L.in, ldx = in + 32;
        if (st.next == st.cache.size()) st.cache.emplace_back(ctx * cin, 0.f);
        std::vector<float>& cache = st.cache[st.next++];
        const size_t full = ctx + T, extra = last ? extra_padding(full, K, c.stride, ctx) : 0;
        if (full + extra < K) throw std::runtime_error("vibevoice asr: the audio is too short");
        const size_t n_out = (full + extra - K) / c.stride + 1;
        std::vector<float> y(n_out * c.cout);
        const size_t batch = std::max<size_t>(64, (size_t(32) << 20) / (ldx * 2));
        xb_.resize(std::max(xb_.size(), std::min(n_out, batch) * ldx));
        for (size_t r0 = 0; r0 < n_out; r0 += batch) {
            const size_t n = std::min(batch, n_out - r0);
            blocks(n, 64, [&](size_t a, size_t b) {
                std::vector<float> row(in, 0.f);
                for (size_t r = a; r < b; ++r) {
                    const size_t f0 = (r0 + r) * c.stride;
                    for (size_t k = 0; k < K; ++k) {
                        const size_t f = f0 + k;
                        float* dst = row.data() + k * cin;
                        if (f < ctx) std::memcpy(dst, cache.data() + f * cin, cin * 4);
                        else if (f < full) std::memcpy(dst, x.data() + (f - ctx) * cin, cin * 4);
                        else std::memset(dst, 0, cin * 4);
                    }
                    cpu_text::bf16_row(isa_, row.data(), nullptr, 1.f, xb_.data() + r * ldx, in);
                }
            });
            cpu_decoder::gemm(pool_, isa_, n, {{xb_.data(), ldx, &c.L, y.data() + r0 * c.cout, c.cout, false}});
        }
        keep(cache, x, T, ctx, cin);
        *out_frames = n_out;
        return y;
    }

    // cache: the last ctx frames of cache followed by x
    static void keep(std::vector<float>& cache, const std::vector<float>& x, size_t T, size_t ctx, size_t C) {
        if (ctx == 0) return;
        if (T >= ctx) {
            std::memcpy(cache.data(), x.data() + (T - ctx) * C, ctx * C * 4);
        } else {
            std::memmove(cache.data(), cache.data() + T * C, (ctx - T) * C * 4);
            std::memcpy(cache.data() + (ctx - T) * C, x.data(), T * C * 4);
        }
    }

    void rms_rows(const float* x, const std::vector<float>& w, float eps, size_t T, size_t C, float* y) {
        blocks(T, 256, [&](size_t a, size_t b) {
            for (size_t r = a; r < b; ++r) {
                const float* s = x + r * C;
                float* d = y + r * C;
                float ss = 0.f;
                for (size_t i = 0; i < C; ++i) ss += s[i] * s[i];
                const float inv = 1.f / std::sqrt(ss / static_cast<float>(C) + eps);
                for (size_t i = 0; i < C; ++i) d[i] = s[i] * inv * w[i];
            }
        });
    }

    // A block over x [T][C] in place
    void block(const TBlock& B, TState& st, float eps, std::vector<float>& x, size_t T, size_t C) {
        const size_t ctx = B.K - 1;
        if (st.next == st.cache.size()) st.cache.emplace_back(ctx * C, 0.f);
        std::vector<float>& cache = st.cache[st.next++];
        // the mixer: a depthwise convolution over the normed frames and the frames before them
        h_.resize((ctx + T) * C);
        std::memcpy(h_.data(), cache.data(), ctx * C * 4);
        rms_rows(x.data(), B.norm, eps, T, C, h_.data() + ctx * C);
        if (T >= ctx) std::memcpy(cache.data(), h_.data() + T * C, ctx * C * 4);
        else std::memmove(cache.data(), h_.data() + T * C, ctx * C * 4);
        blocks(T, 256, [&](size_t a, size_t b) {
            std::vector<float> acc(C);
            for (size_t r = a; r < b; ++r) {
                std::memcpy(acc.data(), B.mix_b.data(), C * 4);
                for (size_t k = 0; k < B.K; ++k) {
                    const float* s = h_.data() + (r + k) * C;
                    const float* w = B.mix_w.data() + k * C;
                    for (size_t i = 0; i < C; ++i) acc[i] += w[i] * s[i];
                }
                float* d = x.data() + r * C;
                for (size_t i = 0; i < C; ++i) d[i] += B.gamma[i] * acc[i];
            }
        });
        // the feed forward, a batch of rows at a time
        const size_t F = B.l1.out, batch = std::max<size_t>(256, (size_t(32) << 20) / (F * 4));
        n_.resize(std::min(T, batch) * C);
        f_.resize(std::min(T, batch) * F);
        o_.resize(std::min(T, batch) * C);
        for (size_t r0 = 0; r0 < T; r0 += batch) {
            const size_t n = std::min(batch, T - r0);
            rms_rows(x.data() + r0 * C, B.ffn_norm, eps, n, C, n_.data());
            lin(B.l1, n_.data(), n, f_.data());
            blocks(n * F, 4096, [&](size_t a, size_t b) {
                for (size_t i = a; i < b; ++i) f_[i] = 0.5f * f_[i] * (1.f + std::erf(f_[i] * 0.70710678118654752f));
            });
            lin(B.l2, f_.data(), n, o_.data());
            blocks(n, 256, [&](size_t a, size_t b) {
                for (size_t r = a; r < b; ++r) {
                    float* d = x.data() + (r0 + r) * C;
                    const float* s = o_.data() + r * C;
                    for (size_t i = 0; i < C; ++i) d[i] += B.ffn_gamma[i] * s[i];
                }
            });
        }
    }

    // The frames [*frames][e.dim] of a segment of samples
    std::vector<float> encode_segment(const TEncoder& e, TState& st, const float* pcm, size_t count, bool last, size_t* frames,
                                      const std::function<void()>& check) {
        st.next = 0;
        std::vector<float> x(pcm, pcm + count);
        size_t T = count;
        for (size_t s = 0; s < e.stages.size(); ++s) {
            x = conv(e.down[s], st, x, T, last, &T);
            for (const TBlock& B : e.stages[s]) {
                block(B, st, e.eps, x, T, e.down[s].cout);
                check();
            }
        }
        x = conv(e.head, st, x, T, last, &T);
        *frames = T;
        return x;
    }

    std::vector<float> encode_tokens(const TEncoder& e, const std::vector<float>& pcm, size_t* frames, const std::function<void()>& check) {
        TState st;
        std::vector<float> out;
        size_t total = 0;
        for (size_t a = 0; a < pcm.size(); a += kSegmentSamples) {
            const size_t n = std::min(kSegmentSamples, pcm.size() - a);
            size_t f = 0;
            const std::vector<float> seg = encode_segment(e, st, pcm.data() + a, n, a + n == pcm.size(), &f, check);
            out.insert(out.end(), seg.begin(), seg.end());
            total += f;
        }
        *frames = total;
        return out;
    }

    std::vector<float> connect(const Connector& c, const std::vector<float>& x, size_t T) {
        const size_t D = lm_.d.dim;
        std::vector<float> h(T * D), n(T * D), y(T * D);
        lin(c.fc1, x.data(), T, h.data());
        rms_rows(h.data(), c.norm, 1e-6f, T, D, n.data());
        lin(c.fc2, n.data(), T, y.data());
        return y;
    }

    // The audio rows [*rows][text width] of a piece (pcm is scaled in place)
    std::vector<float> encode(std::vector<float>& pcm, size_t* rows, const std::function<void()>& check) {
        double sum = 0.0;
        for (const float v : pcm) sum += static_cast<double>(v) * v;
        const float rms = std::sqrt(static_cast<float>(sum / static_cast<double>(std::max<size_t>(pcm.size(), 1))));
        const float gain = std::pow(10.0f, -25.0f / 20.0f) / (rms + 1e-6f);
        float peak = 0.f;
        for (float& v : pcm) {
            v *= gain;
            peak = std::max(peak, std::fabs(v));
        }
        if (peak > 1.f)
            for (float& v : pcm) v /= peak + 1e-6f;
        const auto t0 = std::chrono::steady_clock::now();
        size_t Ta = 0, Ts = 0;
        std::vector<float> ac = encode_tokens(acoustic_, pcm, &Ta, check);
        const double ta = since_v(t0);
        std::vector<float> se = encode_tokens(semantic_, pcm, &Ts, check);
        const size_t T = std::min(Ta, Ts), da = acoustic_.dim;
        if (timing()) std::fprintf(stderr, "  timing vibevoice: %.2f s -> %zu frames: acoustic %.3f s, semantic %.3f s\n", pcm.size() / double(kRate), T, ta, since_v(t0) - ta);
        if (T == 0) throw std::runtime_error("vibevoice asr: the audio is too short");
        ac.resize(T * da);
        se.resize(T * semantic_.dim);
        const float scale = randn_bf16(kSeed, 0) * (fix_std_ / 0.8f);
        blocks(T * da, 4096, [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) ac[i] += scale * randn_bf16(kSeed, 1 + i);
        });
        std::vector<float> y = connect(acoustic_c_, ac, T);
        const std::vector<float> z = connect(semantic_c_, se, T);
        for (size_t i = 0; i < y.size(); ++i) y[i] += z[i];
        *rows = T;
        return y;
    }

    std::string transcribe_piece(std::vector<float>& pcm, const std::string& context, size_t max_tokens, Result& result, size_t index,
                                 const std::function<void()>& check) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t audio_rows = 0;
        const std::vector<float> emb = encode(pcm, &audio_rows, check);
        result.encode_seconds += since_v(t0);
        check();
        const auto t1 = std::chrono::steady_clock::now();
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        char secs[64];
        std::snprintf(secs, sizeof secs, "%.2f", static_cast<double>(pcm.size()) / kRate);
        const std::string suffix = context.empty()
            ? "This is a " + std::string(secs) + " seconds audio, please transcribe it with these keys: Start time, End time, Speaker ID, Content"
            : "This is a " + std::string(secs) + " seconds audio, with extra info: " + context +
                  "\n\nPlease transcribe it with these keys: Start time, End time, Speaker ID, Content";
        std::vector<int32_t> ids = tok_.encode("<|im_start|>system\nYou are a helpful assistant that transcribes audio input into text output in JSON format.<|im_end|>\n");
        std::vector<size_t> audio_at;
        for (const int32_t id : tok_.encode("<|im_start|>user\n<|object_ref_start|><|box_start|><|object_ref_end|>\n" + suffix + "<|im_end|>\n")) {
            if (id == pad_) {
                for (size_t i = 0; i < audio_rows; ++i) {
                    audio_at.push_back(ids.size());
                    ids.push_back(id);
                }
            } else {
                ids.push_back(id);
            }
        }
        if (audio_at.size() != audio_rows) throw std::runtime_error("vibevoice asr: the prompt does not have one audio marker");
        const size_t P = ids.size(), Dm = lm_.d.dim, V = lm_.d.vocab;
        max_tokens = std::min(max_tokens, max_positions_ > P + 1 ? max_positions_ - P - 1 : 0);
        if (max_tokens == 0) throw std::runtime_error("vibevoice asr: the audio is over the model's positions");
        std::vector<float> x(P * Dm);
        decoder_->embed(ids.data(), P, x.data());
        for (size_t i = 0; i < audio_rows; ++i) std::memcpy(x.data() + audio_at[i] * Dm, emb.data() + i * Dm, Dm * 4);
        cpu_decoder::KvCache cache(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + std::min<size_t>(max_tokens, 1024) + 1);
        std::vector<float> logits(lm_.head.out);
        for (size_t p = 0; p < P; p += kPrefillRows) {
            if (p > 0) check();
            const size_t n = std::min(kPrefillRows, P - p);
            decoder_->forward(cache, x.data() + p * Dm, n, p + n == P ? logits.data() : nullptr);
        }
        const double prefill_s = since_v(t1);
        if (!dump_.empty()) {
            dump(index, "_enc.f32", emb.data(), emb.size() * 4);
            dump(index, "_ids.i32", ids.data(), ids.size() * 4);
            dump(index, "_logits0.f32", logits.data(), V * 4);
        }
        std::vector<int32_t> out;
        for (size_t step = 0; step < max_tokens; ++step) {
            if (step % kCheckTokens == kCheckTokens - 1) check();
            const int32_t tok = cpu_decoder::argmax(logits.data(), V);
            if (tok == eos_) break;
            out.push_back(tok);
            if (step + 1 == max_tokens) break;
            cache.reserve(cache.len + 2);
            decoder_->embed(&tok, 1, x.data());
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        result.decode_seconds += since_v(t1);
        if (!dump_.empty()) dump(index, "_out.i32", out.data(), out.size() * 4);
        if (timing())
            std::fprintf(stderr, "  timing vibevoice: prompt of %zu rows (%zu audio) prefilled in %.3f s, %zu tokens in %.3f s (%.1f ms a token)\n", P, audio_rows,
                         prefill_s, out.size(), since_v(t1) - prefill_s, out.empty() ? 0.0 : 1000.0 * (since_v(t1) - prefill_s) / out.size());
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing vibevoice: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        std::vector<int32_t> kept;
        for (const int32_t id : out)
            if (!special_.count(id)) kept.push_back(id);
        return kept.empty() ? std::string() : tok_.decode(kept);
    }

    // audio.cpp's extract_json_payload: the first array or object of the text, to its closing bracket
    static std::string json_payload(const std::string& text) {
        const size_t start = text.find('[') != std::string::npos ? text.find('[') : text.find('{');
        if (start == std::string::npos) return {};
        int depth = 0;
        for (size_t i = start; i < text.size(); ++i) {
            if (text[i] == '[' || text[i] == '{') {
                ++depth;
            } else if (text[i] == ']' || text[i] == '}') {
                if (--depth == 0) return text.substr(start, i - start + 1);
            }
        }
        return {};
    }

    static bool value_of(const json& item, std::initializer_list<const char*> keys, std::string& text, double& number) {
        for (const char* k : keys) {
            const auto it = item.find(k);
            if (it == item.end()) continue;
            if (it->is_string()) {
                text = it->get<std::string>();
                number = std::atof(text.c_str());
                return true;
            }
            if (it->is_number()) {
                number = it->get<double>();
                text = std::floor(number) == number ? std::to_string(static_cast<long long>(number)) : std::to_string(number);
                return true;
            }
        }
        return false;
    }

    // The segments of a piece's text (offset: the piece's start, length: its seconds)
    static void parse(const std::string& raw, double offset, double length, Result& result) {
        const size_t first = result.segments.size();
        const std::string payload = json_payload(raw);
        if (!payload.empty()) {
            const json root = json::parse(payload, nullptr, false);
            const auto item = [&](const json& it) {
                if (!it.is_object()) return;
                Segment s;
                std::string t;
                double v = 0;
                if (value_of(it, {"Start time", "Start", "start_time"}, t, v)) s.start = v;
                v = 0;
                if (value_of(it, {"End time", "End", "end_time"}, t, v)) s.end = v;
                if (value_of(it, {"Speaker ID", "Speaker", "speaker_id"}, t, v)) {
                    // the model numbers its speakers from 0: S01 is its speaker 0
                    const bool digits = !t.empty() && t.find_first_not_of("0123456789") == std::string::npos && t.size() < 6;
                    char label[16];
                    if (digits) std::snprintf(label, sizeof label, "S%02d", std::atoi(t.c_str()) + 1);
                    s.speaker = digits ? std::string(label) : t;
                }
                if (value_of(it, {"Content", "text"}, t, v)) s.text = trim_v(t);
                if (s.text.empty()) return;
                s.start = std::min(std::max(s.start, 0.0), length) + offset;
                s.end = std::min(std::max(s.end, s.start - offset), length) + offset;
                result.segments.push_back(std::move(s));
            };
            if (root.is_array())
                for (const json& it : root) item(it);
            else if (root.is_object()) item(root);
        }
        if (result.segments.size() == first) {
            const std::string text = trim_v(raw);
            if (!text.empty()) result.segments.push_back({text, offset, offset + length, ""});
        }
    }

    void dump(size_t index, const char* name, const void* p, size_t bytes) const {
        const std::string path = (std::filesystem::u8path(dump_) / ("vibevoice_c" + std::to_string(index) + name)).string();
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(p, 1, bytes, f);
            std::fclose(f);
        }
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Tokenizer tok_;
    Info info_;
    TEncoder acoustic_, semantic_;
    Connector acoustic_c_, semantic_c_;
    float fix_std_ = 0.5f;
    double piece_seconds_ = 1200.0;
    size_t max_positions_ = 131072;
    int32_t pad_ = -1, eos_ = -1;
    std::set<int32_t> special_;
    std::vector<std::string> markers_;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the token steps' model on the NPU (null: they run on the CPU)
    avector<uint16_t> xb_;
    std::vector<float> h_, n_, f_, o_;
    std::string dump_;
};

}  // namespace

std::unique_ptr<Engine> make_vibevoice_asr_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore>, const flm_rt::device*,
                                                  const MakeTokenizer& make_tokenizer, const Options& options) {
    return std::make_unique<VibeVoice>(std::move(g), make_tokenizer, options);
}

}  // namespace open_diffusion::asr

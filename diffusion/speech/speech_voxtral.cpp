// Voxtral TTS (Mistral AI's Voxtral-4B-TTS-2603, CC BY-NC 4.0; audio.cpp's voxtral_tts family) from audio.cpp's GGUF:
// 20 preset voices in nine languages, no cloning (the released checkpoint has no voice encoder: audio.cpp refuses a
// reference too). The language model is a token-by-token generator with its Q8_0 weights kept 8-bit (cpu_decoder.hpp):
// its frame steps run on the NPU where the library has a program of its shape (npu_lm_set.hpp, README "Token steps on
// the NPU"), the prompt and all else on the CPU; the acoustic flow is three layers over six rows a step, the codec a
// small causal transformer stack (no kernel program of ours has its ALiBi windows).
//
//   text      audio.cpp's session.cpp: chunks of at most 300 code points (text_chunking.hpp, Default mode), each spoken
//             on its own with the seed + i and appended; the text's tokens are the GGUF's tokenizer.json (Tekken, no BOS)
//   prompt    <s> [BEGIN_AUDIO], the voice's prompt embeddings (one row each, in place of [AUDIO] tokens),
//             [NEXT_AUDIO_TEXT], the text, [REPEAT_AUDIO_TEXT] [BEGIN_AUDIO]
//   AR        Ministral (26 layers at 3072, 32 / 8 heads of 128, RoPE over adjacent pairs at theta 1e6, SwiGLU 9216);
//             a frame's semantic code is the argmax of the semantic head over the final-normed last row (index 0 and
//             the ids past the 8192 codes masked; 1 is the end of the audio), at most 2048 frames (80 ms each)
//   acoustic  a flow transformer (3 bidirectional layers at 3072, no positions) over three tokens [input_projection(x),
//             time_projection(t), llm_projection(hidden)] and an unconditional copy whose hidden token is 0; 7 Euler steps
//             from Gaussian noise (t = i / steps, sinusoidal: cos then sin, 10000^(-i / 1536)), the velocity of the first
//             token's final-normed row through acoustic_codebook_output, v = 1.2 v(cond) + (1 - 1.2) v(uncond); x clamped
//             to [-1, 1] and rounded to 21 levels: the frame's 36 acoustic codes
//   next      the sum of the 37 codes' audio embeddings (the semantic id as drawn, acoustic code c + 2 + 8194 + 23 k)
//   codec     the codec's causal decoder: the semantic code's 256-wide embedding beside the acoustic levels in [-1, 1],
//             a conv of 3 (the first frame repeated twice before it), then per stage 2 transformer layers at 1024 (8
//             heads of 128, q and k RMSNorm over the whole projection, ALiBi slopes 2^-h within a causal window of 2,
//             4, 8, 16 positions, layer scales), a transposed conv of 4 and stride 2 between stages (12.5 to 100 Hz),
//             and the output conv of 7 (reflection-padded) to patches of 240 samples at 24 kHz; decoded as audio.cpp
//             decodes it while it generates: the first 5 frames, then every 25 with the 25 before as context
// The noise is audio.cpp's emulation of PyTorch's CUDA TensorIterator randn in bf16 (Philox 4x32-10, Box-Muller) from
// the chunk's seed, so a seed gives audio.cpp's noise; the AR's choice is an argmax, so a seed gives audio.cpp's codes
// up to the arithmetic (bf16 GEMM inputs here, Q8_0 activations there).
#include "speech_voxtral.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "npu_lm_set.hpp"
#include "oobleck.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace open_diffusion::speech {

namespace {

using cpu_decoder::DLinear;
using cpu_text::avector;
using Clock = std::chrono::steady_clock;
namespace tc = text_chunking;

constexpr int32_t kOffset = 2;                       // the audio ids' offset (0: none, 1: the end of the audio)
constexpr int32_t kEnd = 1;
constexpr int64_t kInitialFrames = 5, kChunkFrames = 25, kContextFrames = 25;   // codec.h
constexpr size_t kTextChunk = 300;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::vector<int> int_list(const std::string& s) {
    std::vector<int> v;
    size_t at = 0;
    while (at < s.size()) {
        size_t e = s.find(',', at);
        if (e == std::string::npos) e = s.size();
        v.push_back(std::stoi(s.substr(at, e - at)));
        at = e + 1;
    }
    return v;
}

float round_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    bits &= 0xFFFF0000U;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

// ---------------------------------------------------------------------------------------------------- the noise

// audio.cpp's torch_random.cpp: torch.randn on a CUDA device by TensorIterator (Philox 4x32-10, Box-Muller), the
// default policy's one block of 256 threads a call, rounded to bf16; the offset advances by the call's blocks
struct Philox {
    uint32_t x, y, z, w;
};

Philox philox(Philox c, uint64_t seed) {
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

std::vector<float> randn_bf16(size_t count, uint64_t seed, uint64_t& offset) {
    std::vector<float> out(count);
    constexpr uint64_t unroll = 4;
    const uint64_t total = count, stride = 256;
    const uint64_t loops = (total + stride * unroll - 1) / (stride * unroll);
    for (uint64_t s = 0; s < stride; ++s)
        for (uint64_t l = 0; l < loops; ++l) {
            const uint64_t i0 = l * unroll * stride + s;
            if (i0 >= total) continue;
            const Philox r = philox({static_cast<uint32_t>(offset + l), static_cast<uint32_t>((offset + l) >> 32U), static_cast<uint32_t>(s),
                                     static_cast<uint32_t>(s >> 32U)},
                                    seed);
            constexpr float inv = 2.3283064365386963e-10F, inv2pi = 1.4629180792671596e-09F;
            float n[4];
            for (int h = 0; h < 2; ++h) {
                const uint32_t u0 = h ? r.z : r.x, u1 = h ? r.w : r.y;
                const float rad = std::sqrt(-2.0F * std::log(static_cast<float>(u0) * inv + inv * 0.5F));
                const float a = static_cast<float>(u1) * inv2pi + inv2pi * 0.5F;
                n[2 * h] = rad * std::sin(a);
                n[2 * h + 1] = rad * std::cos(a);
            }
            for (uint64_t k = 0; k < 4; ++k)
                if (i0 + k * stride < total) out[i0 + k * stride] = round_bf16(n[k]);
        }
    offset += (total - 1) / (stride * unroll) + 1;
    return out;
}

// ---------------------------------------------------------------------------------------------------- fp32 convs

// A 1-D conv over time-major rows on oobleck.hpp's fp32 GEMM: "conv64" weights, outputs padded to 64; taps at offs
struct G {
    oobleck::ops::avector<float> w;
    std::vector<float> b;
    std::vector<ptrdiff_t> off;
    size_t cin = 0, n = 0, out = 0;
};

// W(o, i, j) for out x in x k taps at offsets off
template <class F>
G pack(const F& W, size_t out, size_t in, const std::vector<ptrdiff_t>& off) {
    constexpr size_t P = oobleck::ops::PANEL;
    const size_t k = off.size();
    G g;
    g.cin = in;
    g.out = out;
    g.n = (out + P - 1) / P * P;
    g.w.assign(g.n / P * k * in * P, 0.f);
    for (size_t o = 0; o < out; ++o)
        for (size_t j = 0; j < k; ++j)
            for (size_t i = 0; i < in; ++i) g.w[((o / P) * k * in + j * in + i) * P + o % P] = W(o, i, j);
    g.b.assign(g.n, 0.f);
    g.off = off;
    return g;
}

void run_conv(oobleck::ops::Pool& pool, oobleck::ops::Isa isa, const G& g, const float* x, size_t ldx, size_t rows, float* y, size_t ldy) {
    oobleck::ops::Conv c{};
    c.x = x;
    c.ldx = ldx;
    for (size_t j = 0; j < g.off.size(); ++j) c.off[j] = g.off[j];
    c.taps = g.off.size();
    c.cin = g.cin;
    c.w32 = g.w.data();
    c.bias = g.b.data();
    c.n = g.n;
    c.rows = rows;
    c.y = y;
    c.ystep = ldy;
    c.add = false;
    oobleck::ops::run(pool, isa, {c});
}

// ---------------------------------------------------------------------------------------------------- the model

struct TLayer {                                      // a Mistral layer (the acoustic flow's and the codec's)
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm, attn_scale, ffn_scale;
    DLinear qkv, o, gate_up, down;
};

struct TDims {
    size_t dim = 0, ffn = 0, heads = 0, kv_heads = 0, head_dim = 0, layers = 0;
    float eps = 1e-5f;
};

TDims tdims_of(const ojson& j) {
    TDims d;
    d.dim = j.at("dim").get<size_t>();
    d.ffn = j.at("hidden_dim").get<size_t>();
    d.heads = j.at("n_heads").get<size_t>();
    d.kv_heads = j.at("n_kv_heads").get<size_t>();
    d.head_dim = j.at("head_dim").get<size_t>();
    d.layers = j.value("n_layers", size_t{0});
    d.eps = j.value("norm_eps", 1e-5f);
    return d;
}

class VoxtralTtsModel final : public NeuTts {
public:
    VoxtralTtsModel(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, bool npu)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()),
          oisa_(oobleck::ops::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const ojson root = ojson::parse(text_of(g, "params.json"));
        const ojson& mm = root.at("multimodal");
        const ojson& am = mm.at("audio_model_args");
        const ojson& tk = mm.at("audio_tokenizer_args");
        semantic_vocab_ = am.at("semantic_codebook_size").get<int32_t>();
        acoustic_dim_ = am.at("n_acoustic_codebook").get<size_t>();
        levels_ = am.at("acoustic_codebook_size").get<int32_t>();
        // the language model
        cpu_decoder::Dims d;
        d.layers = root.at("n_layers").get<size_t>();
        d.dim = root.at("dim").get<size_t>();
        d.ffn = root.at("hidden_dim").get<size_t>();
        d.heads = root.at("n_heads").get<size_t>();
        d.kv_heads = root.at("n_kv_heads").get<size_t>();
        d.head_dim = root.at("head_dim").get<size_t>();
        d.eps = root.value("norm_eps", 1e-5f);
        d.theta = root.value("rope_theta", 1e6);
        d.rope_pairs = true;
        lm_.d = d;
        lm_.layers.resize(d.layers);
        for (size_t l = 0; l < d.layers; ++l) load_layer("layers." + std::to_string(l) + ".", d.dim, d.ffn, d.qd(), d.kvd(), lm_.layers[l]);
        lm_.norm = g.floats("norm.weight", d.dim);
        lm_.embed = cpu_decoder::Embedding(g, "mm_audio_embeddings.tok_embeddings.weight", d.dim);
        lm_.d.vocab = lm_.embed.vocab;
        {
            const std::string h = "acoustic_transformer.semantic_codebook_output.weight";
            const size_t rows = static_cast<size_t>(g.tensor(h).shape.at(0));
            if (rows % 16 != 0 || rows < static_cast<size_t>(semantic_vocab_ + kOffset)) throw std::runtime_error("voxtral tts: the semantic head's shape");
            lm_.head = cpu_decoder::make_linear(pool_, g, {{h, rows}}, d.dim, true);
        }
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        // the language model's frame steps on the NPU where the library has a program of its shape (npu_lm_set.hpp); the
        // prompt, the semantic head, the acoustic flow and the codec stay on the CPU
        if (npu) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, false, "voxtral_tts");
        if (npu_lm_) live_rate_.speed = 1.5;          // the first live request goes by it
        audio_emb_ = cpu_decoder::Embedding(g, "mm_audio_embeddings.audio_codebook_embeddings.embeddings.weight", d.dim);
        if (audio_emb_.vocab < static_cast<size_t>(semantic_vocab_ + kOffset) + acoustic_dim_ * static_cast<size_t>(levels_ + kOffset))
            throw std::runtime_error("voxtral tts: the audio embedding table is short");
        // the acoustic flow
        ac_ = tdims_of(am.at("acoustic_transformer_args"));
        if (ac_.dim != d.dim) throw std::runtime_error("voxtral tts: the acoustic transformer's width is not the model's");
        const std::string A = "acoustic_transformer.";
        for (size_t l = 0;; ++l) {
            const std::string p = A + "layers." + std::to_string(l) + ".";
            if (!g.has_tensor(p + "attention.wq.weight")) break;
            ac_layers_.emplace_back();
            load_layer(p, ac_.dim, ac_.ffn, ac_.heads * ac_.head_dim, ac_.kv_heads * ac_.head_dim, ac_layers_.back());
        }
        ac_.layers = ac_layers_.size();
        if (ac_.layers == 0) throw std::runtime_error("voxtral tts: the acoustic transformer has no layers");
        ac_norm_ = g.floats(A + "norm.weight", ac_.dim);
        {
            std::vector<float> w = g.floats(A + "input_projection.weight", ac_.dim * acoustic_dim_);
            const size_t in = (acoustic_dim_ + 1) / 2 * 2;
            std::vector<float> p(ac_.dim * in, 0.f);
            for (size_t o = 0; o < ac_.dim; ++o) std::copy(w.begin() + static_cast<std::ptrdiff_t>(o * acoustic_dim_),
                                                           w.begin() + static_cast<std::ptrdiff_t>((o + 1) * acoustic_dim_), p.begin() + static_cast<std::ptrdiff_t>(o * in));
            in_proj_ = cpu_decoder::make_linear(pool_, p, ac_.dim, in);
            std::vector<float> h = g.floats(A + "acoustic_codebook_output.weight", acoustic_dim_ * ac_.dim);
            const size_t rows = (acoustic_dim_ + 15) / 16 * 16;
            h.resize(rows * ac_.dim, 0.f);
            out_proj_ = cpu_decoder::make_linear(pool_, h, rows, ac_.dim);
        }
        time_proj_ = cpu_decoder::make_linear(pool_, g, {{A + "time_projection.weight", ac_.dim}}, ac_.dim, true);
        llm_proj_ = cpu_decoder::make_linear(pool_, g, {{A + "llm_projection.weight", ac_.dim}}, d.dim, true);
        // the codec
        load_codec(tk);
        // the voices, in the file's order
        for (const auto& [name, id] : tk.at("voice").items()) {
            (void)id;
            const std::string n = "voices." + name + ".prompt_embedding";
            const gguf::Tensor& t = g.tensor(n);
            if (t.shape.size() != 2 || static_cast<size_t>(t.shape[1]) != d.dim) throw std::runtime_error("voxtral tts: voice " + name + " has a bad shape");
            voices_[name] = g.floats(n, static_cast<size_t>(t.shape[0]) * d.dim);
            info_.voices += (info_.voices.empty() ? "" : "\n") + name;
        }
        if (voices_.empty()) throw std::runtime_error("voxtral tts: the file has no voices");
        tok_ = make_tokenizer(text_of(g, "tokenizer.json"));
        info_.model = "voxtral_tts";
        info_.sample_rate = sample_rate_;
        info_.flags = kPresets | kGuidance | kLanguage;
        info_.default_steps = 7;
        info_.max_steps = 64;
        info_.default_guidance = 1.2f;
        info_.default_voice = voices_.count("casual_male") ? "casual_male" : voices_.begin()->first;
        info_.languages = "en\nde\nes\nfr\nit\nnl\npt\nar\nhi";
        if (timing())
            std::fprintf(stderr, "  timing voxtral tts: loaded in %.2f s (LM %zu layers at %zu, %.2f GB; acoustic %zu layers; codec %zu stages)\n", since(t0),
                         d.layers, d.dim, lm_.bytes() / 1e9, ac_.layers, stages_.size());
    }

    const Info& info() const override { return info_; }

    bool npu_steps() const override { return npu_lm_ != nullptr; }

    size_t bound(const Request& r) override {
        const Plan p = plan(r);
        return p.pieces.size() * static_cast<size_t>(kMaxFrames) * hop_ + (r.on_audio ? Output::pauses_bound(p.pieces.size(), sample_rate_) : 0);
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        const Plan p = plan(r);
        Output out(r, sample_rate_, live_rate_);
        if (out.live()) out.sentences(p.pieces);
        int total = 0, done = 0;
        for (const auto& c : p.pieces) total += static_cast<int>(std::min<size_t>(tc::code_points_of(c.text).size(), kMaxFrames));
        uint64_t seed = r.seed;
        for (const auto& c : p.pieces) {
            // live: a sentence that stays silent is begun again
            for (int attempt = 0; attempt < Output::kAttempts; ++attempt) {
                out.begin(true);
                if (speak(p, c.text, Output::seed_of(seed, attempt), progress, done, total, out)) break;
            }
            out.end(kPauses.after(c.after));
            ++seed;
        }
        if (out.empty()) throw std::runtime_error("voxtral tts: no speech was generated");
        return out.take();
    }

private:
    static constexpr int64_t kMaxFrames = 2048;     // audio.cpp's max_tokens default
    static constexpr Pauses kPauses{0.45, 0.15, 0.5};

    struct Plan {
        std::vector<tc::Piece> pieces;              // audio.cpp's chunks; live, the sentences
        const std::vector<float>* voice = nullptr;
        int steps = 7;
        float guidance = 1.2f;
    };

    Plan plan(const Request& r) {
        if (trim(r.text).empty()) throw std::invalid_argument("Voxtral TTS requires text");
        if (!r.voice_audio.empty() || !trim(r.reference_text).empty())
            throw std::invalid_argument("Voxtral TTS does not clone voices: the released checkpoint has no voice encoder (use a preset voice)");
        if (!trim(r.instruction).empty()) throw std::invalid_argument("Voxtral TTS does not take an instruction");
        if (r.speed > 0.f && r.speed != 1.f) throw std::invalid_argument("Voxtral TTS does not take a speed");
        if (r.duration > 0.f) throw std::invalid_argument("Voxtral TTS does not take a duration");
        Plan p;
        std::string lang = lower(trim(r.language));
        if (lang == "auto") lang.clear();
        if (lang.size() > 2 && lang[2] == '-') lang = lang.substr(0, 2);
        static const char* kLangs[] = {"en", "de", "es", "fr", "it", "nl", "pt", "ar", "hi"};
        if (!lang.empty() && std::none_of(std::begin(kLangs), std::end(kLangs), [&](const char* l) { return lang == l; }))
            throw std::invalid_argument("Voxtral TTS does not speak " + r.language + " (en, de, es, fr, it, nl, pt, ar, hi)");
        std::string voice = trim(r.voice);
        if (voice.empty()) voice = lang.empty() || lang == "en" ? info_.default_voice : lang + "_male";
        const auto v = voices_.find(voice);
        if (v == voices_.end()) throw std::invalid_argument("Voxtral TTS has no voice " + voice + " (sf_speech_info lists them)");
        p.voice = &v->second;
        if (r.steps < 0 || r.steps > info_.max_steps) throw std::invalid_argument("Voxtral TTS steps: 0 (the model's 7) to 64");
        p.steps = r.steps > 0 ? r.steps : 7;
        p.guidance = r.guidance >= 0.f ? r.guidance : 1.2f;
        if (r.on_audio) p.pieces = tc::live_pieces(r.text, static_cast<int64_t>(kTextChunk), tc::Mode::Default);
        else p.pieces = tc::whole_pieces(tc::split_chunks(r.text, static_cast<int64_t>(kTextChunk), tc::Mode::Default));
        if (p.pieces.empty()) throw std::invalid_argument("Voxtral TTS requires text");
        return p;
    }

    void load_layer(const std::string& p, size_t D, size_t F, size_t qd, size_t kvd, TLayer& L) {
        const gguf::File& g = *g_;
        L.attn_norm = g.floats(p + "attention_norm.weight", D);
        L.ffn_norm = g.floats(p + "ffn_norm.weight", D);
        L.qkv = cpu_decoder::make_linear(pool_, g, {{p + "attention.wq.weight", qd}, {p + "attention.wk.weight", kvd}, {p + "attention.wv.weight", kvd}}, D, true);
        L.o = cpu_decoder::make_linear(pool_, g, {{p + "attention.wo.weight", D}}, qd, true);
        L.gate_up = cpu_decoder::make_linear(pool_, g, {{p + "feed_forward.w1.weight", F}, {p + "feed_forward.w3.weight", F}}, D, true);
        L.down = cpu_decoder::make_linear(pool_, g, {{p + "feed_forward.w2.weight", D}}, F, true);
    }

    void load_layer(const std::string& p, size_t D, size_t F, size_t qd, size_t kvd, cpu_decoder::Layer& L) {
        TLayer t;
        load_layer(p, D, F, qd, kvd, t);
        L.in_norm = std::move(t.attn_norm);
        L.post_norm = std::move(t.ffn_norm);
        L.qkv = std::move(t.qkv);
        L.o = std::move(t.o);
        L.gate_up = std::move(t.gate_up);
        L.down = std::move(t.down);
    }

    // y [rows, L.out] (ldy) = L(x [rows, L.in]) with x rounded to bf16
    void linear(const DLinear& L, const float* x, size_t ldx, size_t rows, float* y, size_t ldy, bool add = false) {
        const size_t ld = (L.in + 31) / 32 * 32;
        xb_.resize(rows * ld);
        for (size_t r = 0; r < rows; ++r) cpu_text::bf16_row(isa_, x + r * ldx, nullptr, 1.f, xb_.data() + r * ld, L.in);
        cpu_decoder::gemm(pool_, isa_, rows, {{xb_.data(), ld, &L, y, ldy, add}});
    }

    // One pre-norm Mistral layer over x [rows, D] in place. attend(q, k, v, o): the attention of the rows.
    template <class Attend>
    void layer(const TLayer& L, const TDims& d, float* x, size_t rows, bool qk_norm, const Attend& attend) {
        const size_t D = d.dim, F = d.ffn, qd = d.heads * d.head_dim, kvd = d.kv_heads * d.head_dim, qkvd = qd + 2 * kvd;
        std::vector<float> h(rows * D), qkv(rows * qkvd), att(rows * qd), gu(rows * 2 * F), t(rows * D);
        for (size_t r = 0; r < rows; ++r) cpu_text::rms_row(x + r * D, h.data() + r * D, D, L.attn_norm.data(), d.eps);
        linear(L.qkv, h.data(), D, rows, qkv.data(), qkvd);
        if (qk_norm)
            for (size_t r = 0; r < rows; ++r) {
                cpu_text::rms_row(qkv.data() + r * qkvd, qkv.data() + r * qkvd, qd, L.q_norm.data(), codec_qk_eps_);
                cpu_text::rms_row(qkv.data() + r * qkvd + qd, qkv.data() + r * qkvd + qd, kvd, L.k_norm.data(), codec_qk_eps_);
            }
        attend(qkv.data(), qkvd, att.data());
        if (L.attn_scale.empty()) {
            linear(L.o, att.data(), qd, rows, x, D, true);
        } else {
            linear(L.o, att.data(), qd, rows, t.data(), D);
            for (size_t r = 0; r < rows; ++r)
                for (size_t e = 0; e < D; ++e) x[r * D + e] += L.attn_scale[e] * t[r * D + e];
        }
        for (size_t r = 0; r < rows; ++r) cpu_text::rms_row(x + r * D, h.data() + r * D, D, L.ffn_norm.data(), d.eps);
        linear(L.gate_up, h.data(), D, rows, gu.data(), 2 * F);
        for (size_t r = 0; r < rows; ++r) {
            float* gr = gu.data() + r * 2 * F;
            for (size_t e = 0; e < F; ++e) gr[e] = cpu_text::silu(gr[e]) * gr[F + e];
        }
        if (L.ffn_scale.empty()) {
            for (size_t r = 0; r < rows; ++r) std::copy(gu.data() + r * 2 * F, gu.data() + r * 2 * F + F, gu.data() + r * F);
            linear(L.down, gu.data(), F, rows, x, D, true);
        } else {
            for (size_t r = 0; r < rows; ++r) std::copy(gu.data() + r * 2 * F, gu.data() + r * 2 * F + F, gu.data() + r * F);
            linear(L.down, gu.data(), F, rows, t.data(), D);
            for (size_t r = 0; r < rows; ++r)
                for (size_t e = 0; e < D; ++e) x[r * D + e] += L.ffn_scale[e] * t[r * D + e];
        }
    }

    // Attention of query i over keys allowed(i, j) with a bias(h, i, j), heads of hd (grouped), fp32
    template <class Allowed, class Bias>
    void attention(const float* qkv, size_t ld, size_t rows, size_t H, size_t KV, size_t hd, float* out, const Allowed& allowed, const Bias& bias) {
        const size_t qd = H * hd, kvd = KV * hd, grp = H / KV;
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        pool_.run(rows * H, [&](size_t job) {
            const size_t i = job / H, h = job % H, kh = h / grp;
            const float* q = qkv + i * ld + h * hd;
            std::vector<float> s(rows, -std::numeric_limits<float>::infinity());
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < rows; ++j) {
                if (!allowed(i, j)) continue;
                const float* k = qkv + j * ld + qd + kh * hd;
                float dot = 0.f;
                for (size_t e = 0; e < hd; ++e) dot += q[e] * k[e];
                s[j] = dot * scale + bias(h, i, j);
                mx = std::max(mx, s[j]);
            }
            float sum = 0.f;
            for (size_t j = 0; j < rows; ++j) {
                s[j] = std::isfinite(s[j]) ? std::exp(s[j] - mx) : 0.f;
                sum += s[j];
            }
            float* o = out + i * qd + h * hd;
            std::fill(o, o + hd, 0.f);
            for (size_t j = 0; j < rows; ++j) {
                if (s[j] == 0.f) continue;
                const float* v = qkv + j * ld + qd + kvd + kh * hd;
                const float w = s[j] / sum;
                for (size_t e = 0; e < hd; ++e) o[e] += w * v[e];
            }
        });
    }

    // ---- the acoustic flow: the frame's 36 acoustic codes (each + 2) from the LM's final-normed hidden row
    std::vector<int32_t> acoustic(const std::vector<float>& hidden, const std::vector<float>& noise, int steps, float scale) {
        const size_t W = ac_.dim, A = acoustic_dim_, in = in_proj_.in;
        // the step embeddings: time_projection(cos | sin), the hidden token: llm_projection(hidden) and 0
        if (steps != time_steps_) {
            std::vector<float> tf(static_cast<size_t>(steps) * W);
            const int64_t half = static_cast<int64_t>(W / 2);
            for (int step = 0; step < steps; ++step)
                for (int64_t i = 0; i < half; ++i) {
                    const float frequency = std::exp(-std::log(10000.0F) * static_cast<float>(i) / static_cast<float>(half));
                    const float phase = static_cast<float>(step) / static_cast<float>(steps) * frequency;
                    tf[static_cast<size_t>(step) * W + static_cast<size_t>(i)] = std::cos(phase);
                    tf[static_cast<size_t>(step) * W + static_cast<size_t>(half + i)] = std::sin(phase);
                }
            time_rows_.assign(static_cast<size_t>(steps) * W, 0.f);
            linear(time_proj_, tf.data(), W, static_cast<size_t>(steps), time_rows_.data(), W);
            time_steps_ = steps;
        }
        std::vector<float> hp(W);
        linear(llm_proj_, hidden.data(), hidden.size(), 1, hp.data(), W);
        std::vector<float> x = noise, xin(2 * in, 0.f), tokens(6 * W), v(2 * out_proj_.out);
        const float delta = 1.0F / static_cast<float>(steps);
        for (int step = 0; step < steps; ++step) {
            // [acoustic, time, hidden] for the conditional (rows 0-2) and unconditional (rows 3-5) sequences
            std::copy(x.begin(), x.end(), xin.begin());
            std::copy(x.begin(), x.end(), xin.begin() + static_cast<std::ptrdiff_t>(in));
            linear(in_proj_, xin.data(), in, 2, tokens.data(), 3 * W);
            for (size_t b = 0; b < 2; ++b) {
                std::copy(time_rows_.begin() + static_cast<std::ptrdiff_t>(step * W), time_rows_.begin() + static_cast<std::ptrdiff_t>((step + 1) * W),
                          tokens.begin() + static_cast<std::ptrdiff_t>((3 * b + 1) * W));
                if (b == 0) std::copy(hp.begin(), hp.end(), tokens.begin() + static_cast<std::ptrdiff_t>(2 * W));
                else std::fill(tokens.begin() + static_cast<std::ptrdiff_t>(5 * W), tokens.begin() + static_cast<std::ptrdiff_t>(6 * W), 0.f);
            }
            for (const TLayer& L : ac_layers_)
                layer(L, ac_, tokens.data(), 6, false, [&](const float* qkv, size_t ld, float* o) {
                    attention(qkv, ld, 6, ac_.heads, ac_.kv_heads, ac_.head_dim, o, [](size_t i, size_t j) { return i / 3 == j / 3; },
                              [](size_t, size_t, size_t) { return 0.f; });
                });
            std::vector<float> first(2 * W);
            for (size_t b = 0; b < 2; ++b) cpu_text::rms_row(tokens.data() + 3 * b * W, first.data() + b * W, W, ac_norm_.data(), ac_.eps);
            linear(out_proj_, first.data(), W, 2, v.data(), out_proj_.out);
            for (size_t e = 0; e < A; ++e) {
                const float c = v[e] * scale, u = v[out_proj_.out + e] * (1.0F - scale);
                x[e] += (c + u) * delta;
            }
        }
        std::vector<int32_t> codes(A);
        for (size_t e = 0; e < A; ++e) {
            const float value = (std::clamp(x[e], -1.0F, 1.0F) + 1.0F) * 0.5F * static_cast<float>(levels_ - 1);
            codes[e] = static_cast<int32_t>(std::nearbyint(value)) + kOffset;
        }
        return codes;
    }

    // ---- the codec
    struct Stage {
        G conv;                                      // stage 0: a conv of k taps; later: the transposed conv as a Linear [k][out]
        size_t kernel = 0, stride = 1, window = 0;
        std::vector<TLayer> layers;
    };

    void load_codec(const ojson& tk) {
        const gguf::File& g = *g_;
        cd_ = tdims_of(tk);
        codec_qk_eps_ = tk.value("qk_norm_eps", 1e-6f);
        semantic_dim_ = tk.at("semantic_dim").get<size_t>();
        sample_rate_ = tk.at("sampling_rate").get<int>();
        patch_ = tk.at("pretransform_patch_size").get<size_t>();
        patch_kernel_ = tk.at("patch_proj_kernel_size").get<size_t>();
        const std::vector<int> lens = int_list(tk.at("decoder_transformer_lengths_str").get<std::string>());
        const std::vector<int> kernels = int_list(tk.at("decoder_convs_kernels_str").get<std::string>());
        const std::vector<int> strides = int_list(tk.at("decoder_convs_strides_str").get<std::string>());
        if (lens.size() != kernels.size() || lens.size() != strides.size() || lens.empty() || strides[0] != 1)
            throw std::runtime_error("voxtral tts: an unsupported codec configuration");
        int window = tk.at("attn_sliding_window_size").get<int>();
        for (int s : strides)
            if (s > 1) window /= s;
        semantic_emb_ = g.floats("audio_tokenizer.quantizer.semantic_codebook.embedding", static_cast<size_t>(semantic_vocab_) * semantic_dim_);
        const size_t Wd = cd_.dim, qd = cd_.heads * cd_.head_dim, kvd = cd_.kv_heads * cd_.head_dim;
        hop_ = patch_;
        for (size_t s = 0; s < lens.size(); ++s) {
            Stage st;
            st.kernel = static_cast<size_t>(kernels[s]);
            st.stride = static_cast<size_t>(strides[s]);
            window *= strides[s];
            st.window = static_cast<size_t>(window);
            hop_ *= st.stride;
            const std::string p = "audio_tokenizer.decoder_blocks." + std::to_string(2 * s);
            if (s == 0) {
                const size_t in = semantic_dim_ + acoustic_dim_, k = st.kernel;
                const std::vector<float> w = g.floats(p + ".conv.weight", Wd * in * k);
                std::vector<ptrdiff_t> off;
                for (size_t j = 0; j < k; ++j) off.push_back(static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(k - 1));
                st.conv = pack([&](size_t o, size_t i, size_t j) { return w[(o * in + i) * k + j]; }, Wd, in, off);
            } else {
                // torch ConvTranspose1d weight [in][out][k]: as a Linear with outputs (t, o)
                const size_t k = st.kernel;
                const std::vector<float> w = g.floats(p + ".conv.weight", Wd * Wd * k);
                st.conv = pack([&](size_t ot, size_t i, size_t) { return w[(i * Wd + ot % Wd) * k + ot / Wd]; }, k * Wd, Wd, {0});
            }
            for (int l = 0; l < lens[s]; ++l) {
                const std::string q = "audio_tokenizer.decoder_blocks." + std::to_string(2 * s + 1) + ".layers." + std::to_string(l) + ".";
                TLayer L;
                load_layer(q, Wd, cd_.ffn, qd, kvd, L);
                L.q_norm = g.floats(q + "attention.q_norm.weight", qd);
                L.k_norm = g.floats(q + "attention.k_norm.weight", kvd);
                L.attn_scale = g.floats(q + "attention_scale", Wd);
                L.ffn_scale = g.floats(q + "ffn_scale", Wd);
                st.layers.push_back(std::move(L));
            }
            stages_.push_back(std::move(st));
        }
        {
            const size_t k = patch_kernel_;
            const std::vector<float> w = g.floats("audio_tokenizer.output_proj.conv.weight", patch_ * Wd * k);
            std::vector<ptrdiff_t> off;
            for (size_t j = 0; j < k; ++j) off.push_back(static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(k - 1));
            out_conv_ = pack([&](size_t o, size_t i, size_t j) { return w[(o * Wd + i) * k + j]; }, patch_, Wd, off);
        }
    }

    // codes [frames][37] (each + 2) -> frames * hop samples
    std::vector<float> decode(const int32_t* codes, size_t frames) {
        const size_t books = acoustic_dim_ + 1, in = semantic_dim_ + acoustic_dim_, Wd = cd_.dim;
        // stage 0's input: the first frame twice before the frames (its kernel less its stride)
        const size_t pad = stages_[0].kernel - stages_[0].stride;
        std::vector<float> x0((frames + pad) * in);
        for (size_t f = 0; f < frames; ++f) {
            float* row = x0.data() + (pad + f) * in;
            const int32_t sem = codes[f * books] - kOffset;
            if (sem < 0 || sem >= semantic_vocab_) throw std::runtime_error("voxtral tts: a semantic code is out of range");
            std::copy(semantic_emb_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(sem) * semantic_dim_),
                      semantic_emb_.begin() + static_cast<std::ptrdiff_t>((static_cast<size_t>(sem) + 1) * semantic_dim_), row);
            for (size_t b = 0; b < acoustic_dim_; ++b)
                row[semantic_dim_ + b] = 2.0F * static_cast<float>(codes[f * books + 1 + b] - kOffset) / static_cast<float>(levels_ - 1) - 1.0F;
        }
        for (size_t p = 0; p < pad; ++p) std::copy(x0.begin() + static_cast<std::ptrdiff_t>(pad * in), x0.begin() + static_cast<std::ptrdiff_t>((pad + 1) * in),
                                                   x0.begin() + static_cast<std::ptrdiff_t>(p * in));
        size_t n = frames;
        std::vector<float> x(n * Wd);
        run_conv(pool_, oisa_, stages_[0].conv, x0.data() + pad * in, in, n, x.data(), Wd);
        for (size_t s = 0; s < stages_.size(); ++s) {
            const Stage& st = stages_[s];
            if (s > 0) {
                // the transposed conv: y[j] = W^T x[j] as (t, o), added at output row stride j + t, cut to stride n rows
                std::vector<float> y(n * st.kernel * Wd);
                run_conv(pool_, oisa_, st.conv, x.data(), Wd, n, y.data(), st.kernel * Wd);
                const size_t m = n * st.stride;
                std::vector<float> z(m * Wd, 0.f);
                for (size_t j = 0; j < n; ++j)
                    for (size_t t = 0; t < st.kernel; ++t) {
                        const size_t r = j * st.stride + t;
                        if (r >= m) continue;
                        const float* src = y.data() + j * st.kernel * Wd + t * Wd;
                        float* dst = z.data() + r * Wd;
                        for (size_t e = 0; e < Wd; ++e) dst[e] += src[e];
                    }
                x.swap(z);
                n = m;
            }
            const size_t window = st.window;
            for (const TLayer& L : st.layers)
                layer(L, cd_, x.data(), n, true, [&](const float* qkv, size_t ld, float* o) {
                    attention(qkv, ld, n, cd_.heads, cd_.kv_heads, cd_.head_dim, o, [&](size_t i, size_t j) { return j <= i && j + window >= i; },
                              [&](size_t h, size_t i, size_t j) {
                                  const float slope = std::pow(2.0F, -8.0F * static_cast<float>(h) / static_cast<float>(cd_.heads));
                                  return slope * (static_cast<float>(j) - static_cast<float>(i));
                              });
                });
        }
        // the output conv: reflection padding before (k - 1 rows: x[k - 1] .. x[1])
        const size_t k = patch_kernel_;
        if (n < k) throw std::runtime_error("voxtral tts: too few codec frames to decode");
        std::vector<float> xp((n + k - 1) * Wd);
        for (size_t p = 0; p < k - 1; ++p) std::copy(x.begin() + static_cast<std::ptrdiff_t>((k - 1 - p) * Wd), x.begin() + static_cast<std::ptrdiff_t>((k - p) * Wd),
                                                     xp.begin() + static_cast<std::ptrdiff_t>(p * Wd));
        std::copy(x.begin(), x.end(), xp.begin() + static_cast<std::ptrdiff_t>((k - 1) * Wd));
        std::vector<float> y(n * out_conv_.n);
        run_conv(pool_, oisa_, out_conv_, xp.data() + (k - 1) * Wd, Wd, n, y.data(), out_conv_.n);
        std::vector<float> audio(n * patch_);
        for (size_t t = 0; t < n; ++t) std::copy(y.begin() + static_cast<std::ptrdiff_t>(t * out_conv_.n), y.begin() + static_cast<std::ptrdiff_t>(t * out_conv_.n + patch_),
                                                 audio.begin() + static_cast<std::ptrdiff_t>(t * patch_));
        return audio;
    }

    // ---- one chunk: generation and the codec as audio.cpp's session.cpp runs them (the codec's windows as they are made;
    // live, windows of the length Output asks for). False: live, it stays silent.
    bool speak(const Plan& p, const std::string& text, uint64_t seed, const Progress& progress, int& done, int& total, Output& out) {
        const auto t0 = Clock::now();
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        const size_t D = lm_.d.dim, books = acoustic_dim_ + 1;
        const std::vector<float>& voice = *p.voice;
        const size_t nv = voice.size() / D;
        std::vector<int32_t> prompt{1, 25};
        prompt.insert(prompt.end(), nv, 24);
        prompt.push_back(36);
        const std::vector<int32_t> ids = tok_(text);
        prompt.insert(prompt.end(), ids.begin(), ids.end());
        prompt.insert(prompt.end(), {35, 25});
        const size_t P = prompt.size();
        std::vector<float> x(P * D);
        for (size_t i = 0; i < P; ++i) lm_.embed.row(prompt[i], x.data() + i * D);
        std::copy(voice.begin(), voice.end(), x.begin() + static_cast<std::ptrdiff_t>(2 * D));
        cpu_decoder::KvCache whole;
        std::vector<float> logits(lm_.head.out), hidden(D), row(D), t(D);
        if (!out.live()) {
            whole.init(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + 256);
            decoder_->forward(whole, x.data(), P, logits.data());
        }
        cpu_decoder::KvCache& cache = out.live() ? live_prompt_.forward(*decoder_, lm_.d, x.data(), P, logits.data()) : whole;
        std::copy(x.end() - static_cast<std::ptrdiff_t>(D), x.end(), hidden.begin());
        const double prefill_s = since(t0);
        const char* dump = std::getenv("STRIXFLOW_VOXTRAL_DUMP");
        if (dump && *dump) {
            if (FILE* fp = std::fopen((std::string(dump) + "/voxtral_prompt.i32").c_str(), "wb")) {
                std::fwrite(prompt.data(), 4, prompt.size(), fp);
                std::fclose(fp);
            }
            if (FILE* fp = std::fopen((std::string(dump) + "/voxtral_first_logits.f32").c_str(), "wb")) {
                std::fwrite(logits.data(), 4, logits.size(), fp);
                std::fwrite(hidden.data(), 4, hidden.size(), fp);
                std::fclose(fp);
            }
        }
        std::vector<int32_t> codes;
        int64_t emitted = 0;
        uint64_t noise_offset = 0;
        double ar_s = 0, ac_s = 0, codec_s = 0;
        const auto flush = [&] {
            const int64_t frames = static_cast<int64_t>(codes.size() / books), count = frames - emitted;
            if (count == 0) return;
            if (progress && !progress("decode", done, total)) throw Cancelled();
            const auto tc0 = Clock::now();
            const int64_t context = std::min(emitted, kContextFrames);
            const int64_t first = emitted - context;
            std::vector<float> a = decode(codes.data() + static_cast<size_t>(first) * books, static_cast<size_t>(frames - first));
            a.erase(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(context) * hop_));
            emitted = frames;
            codec_s += since(tc0);
            out.add(a);
        };
        const float ninf = -std::numeric_limits<float>::infinity();
        int64_t frame = 0;
        bool stopped = false;
        for (; frame < kMaxFrames; ++frame) {
            stopped = out.live() && (out.silent() || out.over());
            if (stopped) break;
            if (progress && frame % 4 == 0) {
                total = std::max(total, done + 1);
                if (!progress("step", done, total)) throw Cancelled();
            }
            logits[0] = ninf;
            for (size_t i = static_cast<size_t>(semantic_vocab_ + kOffset); i < logits.size(); ++i) logits[i] = ninf;
            const int32_t semantic = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (semantic == kEnd) break;
            auto ta = Clock::now();
            const std::vector<float> noise = randn_bf16(acoustic_dim_, seed, noise_offset);
            std::vector<int32_t> fc = acoustic(hidden, noise, p.steps, p.guidance);
            ac_s += since(ta);
            fc.insert(fc.begin(), semantic);
            codes.insert(codes.end(), fc.begin(), fc.end());
            ++done;
            const int64_t target = emitted == 0 ? kInitialFrames : kChunkFrames;
            if (out.live() ? out.frame(static_cast<double>(hop_) / sample_rate_, kInitialFrames) : frame + 1 - emitted == target) flush();
            if (frame + 1 < kMaxFrames) {
                ta = Clock::now();
                // the next row: the sum of the frame's 37 audio embeddings
                std::fill(row.begin(), row.end(), 0.f);
                int32_t offset = semantic_vocab_ + kOffset;
                for (size_t b = 0; b < books; ++b) {
                    const int32_t id = b == 0 ? fc[0] : fc[b] + offset;
                    if (b > 0) offset += levels_ + kOffset;
                    audio_emb_.row(id, t.data());
                    for (size_t e = 0; e < D; ++e) row[e] += t[e];
                }
                decoder_->forward(cache, row.data(), 1, logits.data());
                std::copy(row.begin(), row.end(), hidden.begin());
                ar_s += since(ta);
            }
        }
        if (!stopped) flush();
        if (dump && *dump) {
            if (FILE* fp = std::fopen((std::string(dump) + "/voxtral_codes.i32").c_str(), "wb")) {
                std::fwrite(codes.data(), 4, codes.size(), fp);
                std::fclose(fp);
            }
        }
        if (timing())
            std::fprintf(stderr, "  timing voxtral tts: chunk of %zu prompt rows, %lld frames%s: prefill %.2f s, AR %.2f s, acoustic %.2f s, codec %.2f s (%.1f ms a frame)\n", P,
                         static_cast<long long>(frame), !stopped ? "" : out.silent() ? " (silent: made again)" : " (stopped: it does not end)", prefill_s, ar_s, ac_s, codec_s,
                         frame ? 1000.0 * since(t0) / static_cast<double>(frame) : 0.0);
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing voxtral tts: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        return !stopped || !out.silent();
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    oobleck::ops::Isa oisa_;
    Info info_;
    Tokenize tok_;
    int32_t semantic_vocab_ = 8192, levels_ = 21;
    size_t acoustic_dim_ = 36, semantic_dim_ = 256, patch_ = 240, patch_kernel_ = 7, hop_ = 1920;
    int sample_rate_ = 24000;
    float codec_qk_eps_ = 1e-6f;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the frame steps on the NPU (null: they run on the CPU)
    cpu_decoder::Embedding audio_emb_;
    TDims ac_, cd_;
    std::vector<TLayer> ac_layers_;
    std::vector<float> ac_norm_, time_rows_;
    int time_steps_ = 0;
    DLinear in_proj_, out_proj_, time_proj_, llm_proj_;
    std::vector<float> semantic_emb_;
    std::vector<Stage> stages_;
    G out_conv_;
    std::map<std::string, std::vector<float>> voices_;
    LiveRate live_rate_{1.3};
    LivePrompt<cpu_decoder::KvCache> live_prompt_;
    avector<uint16_t> xb_;
};

}  // namespace

bool is_voxtral_tts(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"params.json", "tokenizer.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("params.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.value("model_type", std::string()) != "voxtral_tts") return no("its params.json is not Voxtral TTS's");
        const json& am = c.at("multimodal").at("audio_model_args");
        if (am.at("audio_encoding_args").value("codebook_pattern", std::string()) != "parallel") return no("its codebook pattern is not parallel");
        for (const char* n : {"layers.0.attention.wq.weight", "acoustic_transformer.semantic_codebook_output.weight", "acoustic_transformer.layers.0.attention.wq.weight",
                              "audio_tokenizer.output_proj.conv.weight", "audio_tokenizer.quantizer.semantic_codebook.embedding",
                              "mm_audio_embeddings.audio_codebook_embeddings.embeddings.weight"})
            if (!g.has_tensor(n)) return no(std::string("it has no ") + n);
    } catch (const std::exception& e) {
        return no(std::string("its params.json is not Voxtral TTS's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_voxtral_tts(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, bool npu) {
    return std::make_unique<VoxtralTtsModel>(std::move(g), make_tokenizer, npu);
}

}  // namespace open_diffusion::speech

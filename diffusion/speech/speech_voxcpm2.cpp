// VoxCPM2 (OpenBMB's, Apache-2.0; audio.cpp's voxcpm2 family) from audio.cpp's GGUF: 48 kHz speech in 30 languages,
// a voice of its own for a seed, a voice designed by a description in parentheses before the text, or a clone of a
// reference clip (with its transcript: audio.cpp's ultimate clone; without: the reference alone). The two language
// models step one patch (160 ms) at a time: those steps run on the NPU where the library has a program of their shape
// (npu_lm_set.hpp, README "Token steps on the NPU"), their prefill and all else on the CPU: the local encoder and the
// DiT are transformers of 5 and 2 x 11 rows, and the AudioVAE is causal convolutions.
//
//   text      audio.cpp's session.cpp: a leading "(...)" voice tag split off, the rest in chunks of 2048 code points
//             (text_chunking.hpp, TagAware), the tag and a space before the first; each chunk after the first continues
//             the one before it (its text before the chunk's text, its patches as the prompt); whitespace runs as one
//             space; the GGUF's tokenizer.json (SentencePiece BPE with byte fallback, no BOS), multi-character CJK tokens
//             split into their characters (tokenization_voxcpm2.py)
//   live      (Request::on_audio) a chunk is a sentence, whole: one may be made again. Without a clip it continues the first
//             sentence and the one before it, so that the voice (and its description) is the first one's to the end
//   prefill   [103, the reference's patches, 104] (a clone), the text's tokens, 101, [the prompt's patches]; a text row is
//             its token's embedding, an audio row the local encoder's embedding of its patch. base_lm (MiniCPM: 28 layers
//             at 2048, 16 / 2 heads of 128, LongRoPE's factors over rotate-half RoPE at theta 10000) over the rows; the
//             LM sequence is its final-normed rows, FSQ'd for audio rows; residual_lm (8 layers, no RoPE) over
//             fusion_concat_proj([lm, the audio rows' embeddings])
//   a patch   mu = [lm_to_dit_proj(lm), res_to_dit_proj(residual)], the stop logits stop_head(SiLU(stop_proj(lm))); the
//             CFM: noise (Philox 4x32-10, Box-Muller, index start + 256 j for patch j of the chunk), 10 Euler steps of
//             the sway schedule t = b + cos(pi b / 2) - 1 + b from 1 to 0 (the first step's velocity 0), the DiT (12
//             layers at 1024, non-causal, rows [mu_lm, mu_res, time, the previous patch's 4 frames, x's 4 frames], its
//             last 4 rows to out_proj) for the conditional and the unconditional (mu 0) item, combined by audio.cpp's
//             optimized scale: v = neg s + cfg (pos - neg s), s = <pos, neg> / (|neg|^2 + 1e-8); stop after the patch
//             when stop[1] > stop[0] past the third; else the patch's embedding (feat_encoder: [special_token, its 4
//             frames], row 0, enc_to_lm_proj) steps base_lm, its output FSQ'd (tanh, x 9, rounded, / 9) is the next lm,
//             residual_lm steps on fusion_concat_proj([lm, the embedding]). At most 6 x the text's tokens + 10 patches;
//             a chunk that reaches 6 x its tokens is made again (up to 3 times, the noise continuing)
//   AudioVAE  the patches' 64 latents a frame (25 a second; with a prompt, its last 3 patches before them, their
//             audio cut off) through the causal decoder: a depthwise conv of 7, a pointwise conv to 2048, six blocks
//             (the 48 kHz sample-rate embedding's scale and bias, Snake, a transposed conv of 2 s and stride s = 8, 6,
//             5, 2, 2, 2, three residual units of dilation 1, 3, 9), Snake, a conv of 7 to one channel, tanh: 1920
//             samples a frame at 48 kHz. Its encoder (16 kHz input, strides 2, 5, 8, 8, the mean latent) makes a
//             reference's patches; weight norm folded at load, all fp32
// The noise is audio.cpp's (the same seed, the same noise); the matrices' activations are bf16 here (Q8_0 in audio.cpp),
// so FSQ levels and the stop decision can differ after the first patches: the same model, not the same draws.
#include "speech_voxcpm2.hpp"

#include "audio_frontend.hpp"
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
#include <unordered_map>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using cpu_decoder::DLinear;
using cpu_text::avector;
using Clock = std::chrono::steady_clock;
namespace tc = text_chunking;

constexpr size_t kP = 4, kD = 64, kPE = 256;        // patch frames, latent channels, values a patch
constexpr int32_t kAudioStart = 101, kRefStart = 103, kRefEnd = 104;
constexpr size_t kTextChunk = 2048;
constexpr int kRate = 48000, kInRate = 16000;
constexpr size_t kHop = 1920, kEncHop = 640;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// generator.cpp's normalize_wrapper_text: every run of whitespace one space
std::string normalize(const std::string& text) {
    std::string out;
    bool sp = false;
    for (const unsigned char ch : text) {
        if (std::isspace(ch)) {
            if (!sp) out.push_back(' ');
            sp = true;
            continue;
        }
        out.push_back(static_cast<char>(ch));
        sp = false;
    }
    return out;
}

std::string utf8(char32_t c) {
    std::string s;
    if (c < 0x80) s.push_back(static_cast<char>(c));
    else if (c < 0x800) s += {static_cast<char>(0xC0 | (c >> 6)), static_cast<char>(0x80 | (c & 0x3F))};
    else if (c < 0x10000)
        s += {static_cast<char>(0xE0 | (c >> 12)), static_cast<char>(0x80 | ((c >> 6) & 0x3F)), static_cast<char>(0x80 | (c & 0x3F))};
    else
        s += {static_cast<char>(0xF0 | (c >> 18)), static_cast<char>(0x80 | ((c >> 12) & 0x3F)), static_cast<char>(0x80 | ((c >> 6) & 0x3F)),
              static_cast<char>(0x80 | (c & 0x3F))};
    return s;
}

bool cjk(char32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x20000 && c <= 0x2A6DF);
}

// audio.cpp's torch_cuda_randn_element: Philox 4x32-10 of the index, Box-Muller's sine
float randn(uint64_t seed, uint64_t index) {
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
    return radius * std::sin(static_cast<float>(y) * inv2pi + inv2pi * 0.5F);
}

// ---------------------------------------------------------------------------------------------------- fp32 convs

struct G {                                           // a conv over time-major rows on oobleck.hpp's fp32 GEMM
    oobleck::ops::avector<float> w;
    std::vector<float> b;
    std::vector<ptrdiff_t> off;
    size_t cin = 0, n = 0, out = 0;
};

template <class F>
G pack(const F& W, size_t out, size_t in, const std::vector<ptrdiff_t>& off, const std::vector<float>& bias) {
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
    std::copy(bias.begin(), bias.end(), g.b.begin());
    g.off = off;
    return g;
}

// ---------------------------------------------------------------------------------------------------- the model

struct LocalT {                                      // a non-causal MiniCPM stack (feat_encoder, the DiT)
    std::vector<cpu_decoder::Layer> layers;
    std::vector<float> norm;
    size_t dim = 1024, ffn = 4096, heads = 16, kv = 2, hd = 128;
};

class VoxCpm2Model final : public NeuTts {
public:
    VoxCpm2Model(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, bool npu)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))), isa_(cpu_text::best_isa()),
          oisa_(oobleck::ops::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json c = json::parse(text_of(g, "config.json"));
        const json& l = c.at("lm_config");
        if (c.value("patch_size", 4) != 4 || c.value("feat_dim", 64) != 64 || c.value("scalar_quantization_scale", 9) != 9 ||
            l.value("use_mup", false) || c.at("audio_vae_config").value("out_sample_rate", 48000) != kRate)
            throw std::runtime_error("voxcpm2: an unsupported configuration");
        // RoPE: LongRoPE's short factors (max_position_embeddings is not past the original: attention factor 1)
        const std::vector<double> factors = l.at("rope_scaling").at("short_factor").get<std::vector<double>>();
        const size_t hd = l.value("kv_channels", size_t{128});
        if (factors.size() != hd / 2) throw std::runtime_error("voxcpm2: the RoPE factors are not head_dim / 2");
        const float theta_scale = std::pow(static_cast<float>(l.value("rope_theta", 10000.0)), -2.0f / static_cast<float>(hd));
        rope_inv_.resize(hd / 2);
        float th = 1.f;
        for (size_t i = 0; i < hd / 2; ++i) {
            rope_inv_[i] = th / static_cast<float>(factors[i]);
            th *= theta_scale;
        }
        cpu_decoder::Dims d;
        d.layers = l.at("num_hidden_layers").get<size_t>();
        d.dim = l.at("hidden_size").get<size_t>();
        d.ffn = l.at("intermediate_size").get<size_t>();
        d.heads = l.at("num_attention_heads").get<size_t>();
        d.kv_heads = l.at("num_key_value_heads").get<size_t>();
        d.head_dim = hd;
        d.eps = l.value("rms_norm_eps", 1e-5f);
        d.rope_inv = rope_inv_;
        eps_ = d.eps;
        base_ = load_lm("weights/base_lm.", d);
        base_.embed = cpu_decoder::Embedding(g, "weights/base_lm.embed_tokens.weight", d.dim);
        cpu_decoder::Dims rd = d;
        rd.layers = c.value("residual_lm_num_layers", size_t{8});
        rd.rope_inv.assign(hd / 2, 0.f);              // no RoPE: angle 0
        res_ = load_lm("weights/residual_lm.", rd);
        base_dec_ = std::make_unique<cpu_decoder::Decoder>(base_, pool_);
        res_dec_ = std::make_unique<cpu_decoder::Decoder>(res_, pool_);
        // the two language models' patch steps on the NPU where the library has a program of their shape (npu_lm_set.hpp:
        // each of their two K/V heads is two of the program's four); the prompts, the local encoder, the DiT and the
        // AudioVAE stay on the CPU
        if (npu) base_npu_ = npu_lm::attach_set(*base_dec_, pool_, false, "voxcpm2 base");
        if (base_npu_) res_npu_ = npu_lm::attach_set(*res_dec_, pool_, false, "voxcpm2 residual");
        if (base_npu_) live_rate_.speed = 1.4;        // the first live request goes by it
        // the local transformers
        enc_ = load_local("weights/feat_encoder.encoder.", c.at("encoder_config"), d.kv_heads);
        dit_ = load_local("weights/feat_decoder.estimator.decoder.", c.at("dit_config"), d.kv_heads);
        const auto lin = [&](const std::string& n, size_t out, size_t in) {
            return cpu_decoder::make_linear(pool_, g, {{n + ".weight", out}}, in, true, g.has_tensor(n + ".bias") ? n + ".bias" : "");
        };
        const size_t H = d.dim, W = enc_.dim;
        special_ = g.floats("weights/feat_encoder.special_token", W);
        enc_in_ = lin("weights/feat_encoder.in_proj", W, kD);
        enc_to_lm_ = lin("weights/enc_to_lm_proj", H, W);
        const std::string E = "weights/feat_decoder.estimator.";
        dit_in_ = lin(E + "in_proj", dit_.dim, kD);
        dit_cond_ = lin(E + "cond_proj", dit_.dim, kD);
        dit_out_ = lin(E + "out_proj", kD, dit_.dim);
        t1_ = lin(E + "time_mlp.linear_1", dit_.dim, dit_.dim);
        t2_ = lin(E + "time_mlp.linear_2", dit_.dim, dit_.dim);
        dt1_ = lin(E + "delta_time_mlp.linear_1", dit_.dim, dit_.dim);
        dt2_ = lin(E + "delta_time_mlp.linear_2", dit_.dim, dit_.dim);
        fsq_in_ = lin("weights/fsq_layer.in_proj", c.value("scalar_quantization_latent_dim", size_t{512}), H);
        fsq_out_ = lin("weights/fsq_layer.out_proj", H, fsq_in_.out);
        fusion_ = lin("weights/fusion_concat_proj", H, 2 * H);
        lm_dit_ = lin("weights/lm_to_dit_proj", dit_.dim, H);
        res_dit_ = lin("weights/res_to_dit_proj", dit_.dim, H);
        stop_proj_ = lin("weights/stop_proj", H, H);
        {
            std::vector<float> w = g.floats("weights/stop_head.weight", 2 * H);
            w.resize(16 * H, 0.f);
            stop_head_ = cpu_decoder::make_linear(pool_, w, 16, H);
        }
        // the tokenizer and its CJK split (tokenization_voxcpm2.py's mask_multichar_chinese_tokens)
        const std::string tj = text_of(g, "tokenizer.json");
        tok_ = make_tokenizer(tj);
        {
            const json t = json::parse(tj);
            std::unordered_map<std::string, int32_t> vocab;
            for (const auto& [piece, id] : t.at("model").at("vocab").items()) vocab[piece] = id.get<int32_t>();
            const std::string mark = "\xE2\x96\x81";
            for (const auto& [piece, id] : vocab) {
                std::string s = piece;
                for (size_t at; (at = s.find(mark)) != std::string::npos;) s.erase(at, mark.size());
                std::u32string cps;
                try {
                    const auto v = tc::code_points_of(s);
                    cps.assign(v.begin(), v.end());
                } catch (...) {
                    continue;
                }
                if (cps.size() < 2 || !std::all_of(cps.begin(), cps.end(), cjk)) continue;
                std::vector<int32_t> ids;
                for (const char32_t ch : cps) {
                    const auto it = vocab.find(utf8(ch));
                    if (it == vocab.end()) break;
                    ids.push_back(it->second);
                }
                if (ids.size() == cps.size()) cjk_split_[id] = std::move(ids);
            }
        }
        load_vae(c.at("audio_vae_config"));
        info_.model = "voxcpm2";
        info_.sample_rate = kRate;
        info_.flags = kClone | kInstruction | kGuidance;
        info_.default_steps = 10;
        info_.max_steps = 64;
        info_.default_guidance = 2.f;
        if (timing())
            std::fprintf(stderr, "  timing voxcpm2: loaded in %.2f s (base %zu + residual %zu layers at %zu, %.2f GB)\n", since(t0), d.layers, rd.layers, d.dim,
                         (base_.bytes() + res_.bytes()) / 1e9);
    }

    const Info& info() const override { return info_; }

    bool npu_steps() const override { return base_npu_ != nullptr || res_npu_ != nullptr; }

    size_t bound(const Request& r) override {
        const Plan p = plan(r);
        size_t n = r.on_audio ? Output::pauses_bound(p.pieces.size(), kRate) : 0;
        for (const auto& c : p.pieces) n += static_cast<size_t>(max_patches(static_cast<int64_t>(encode(normalize(c.text)).size()))) * kP * kHop;
        return n;
    }

    std::vector<float> generate(const Request& r, const Progress& report) override {
        const Plan p = plan(r);
        Prompt base;
        if (!r.voice_audio.empty()) {
            if (report && !report("encode", 0, 1)) throw Cancelled();
            reference(r, base);
        }
        Output out(r, kRate, live_rate_);
        const Progress progress = out.following(report);
        if (out.live()) out.sentences(p.said);
        int done = 0, total = 0;
        for (const auto& c : p.pieces) total += static_cast<int>(tc::code_points_of(c.text).size() / 3 + 8);
        Prompt prompt = base, first;
        for (size_t i = 0; i < p.pieces.size(); ++i) {
            const auto t0 = Clock::now();
            const std::string& text = p.pieces[i].text;
            std::vector<float> features;
            const std::vector<float> a = speak(text, prompt, r, progress, done, total, features, out);
            if (timing())
                std::fprintf(stderr, "  timing voxcpm2: chunk %zu: %.2f s of audio in %.2f s\n", i, a.size() / static_cast<double>(kRate), since(t0));
            out.add(a);
            out.end(kPauses.after(p.pieces[i].after));
            if (features.empty()) continue;
            // continuation: the next chunk follows this one's text and patches (the reference stays)
            prompt.reference = base.reference;
            prompt.prompt_text = out.live() ? text + tc::space_after(text) : text;
            prompt.prompt = std::move(features);
            if (!out.live() || !base.reference.empty()) continue;
            if (i == 0) {
                first = prompt;
            } else {
                prompt.prompt_text = first.prompt_text + prompt.prompt_text;
                prompt.prompt.insert(prompt.prompt.begin(), first.prompt.begin(), first.prompt.end());
            }
        }
        if (out.empty()) throw std::runtime_error("voxcpm2: no speech was generated");
        return out.take();
    }

private:
    static constexpr Pauses kPauses{0.45, 0.15, 0.55};

    struct Plan {
        std::vector<tc::Piece> pieces;               // audio.cpp's chunks; live, the sentences
        std::vector<tc::Piece> said;                 // live, without the instruction before the first
    };
    struct Prompt {
        std::vector<float> reference, prompt;        // patches [n][256]
        std::string prompt_text;
    };

    Plan plan(const Request& r) {
        if (trim(r.text).empty()) throw std::invalid_argument("VoxCPM2 requires text");
        if (!trim(r.voice).empty()) throw std::invalid_argument("VoxCPM2 has no preset voices: describe one in the instruction, or clone voice_audio");
        if (r.speed > 0.f && r.speed != 1.f) throw std::invalid_argument("VoxCPM2 does not take a speed (describe the pace in the instruction)");
        if (r.duration > 0.f) throw std::invalid_argument("VoxCPM2 does not take a duration");
        if (r.voice_audio.empty() && !trim(r.reference_text).empty()) throw std::invalid_argument("VoxCPM2: a reference text without voice_audio");
        if (!r.voice_audio.empty() && r.voice_rate <= 0) throw std::invalid_argument("the reference voice has no sample rate");
        if (r.steps < 0 || r.steps > info_.max_steps) throw std::invalid_argument("VoxCPM2 steps: 0 (the model's 10) to 64");
        std::string text = trim(r.text);
        const std::string ins = trim(r.instruction);
        if (!ins.empty()) {
            if (ins.find(')') != std::string::npos) throw std::invalid_argument("VoxCPM2: the instruction cannot hold a ')'");
            text = "(" + ins + ")" + text;
        }
        Plan p;
        // session.cpp's split_leading_voice_tag
        std::string tag, body = text;
        if (!text.empty() && text.front() == '(') {
            const size_t close = text.find(')');
            if (close != std::string::npos && close + 1 < text.size()) {
                const std::string t = trim(text.substr(0, close + 1)), b = trim(text.substr(close + 1));
                if (!t.empty() && !b.empty()) tag = t, body = b;
            }
        }
        if (r.on_audio) p.pieces = tc::live_pieces(body, static_cast<int64_t>(kTextChunk), tc::Mode::TagAware);
        else p.pieces = tc::whole_pieces(tc::split_chunks(body, static_cast<int64_t>(kTextChunk), tc::Mode::TagAware));
        if (p.pieces.empty()) throw std::invalid_argument("VoxCPM2 requires text");
        if (r.on_audio) p.said = p.pieces;
        if (!tag.empty()) p.pieces[0].text = tag + " " + p.pieces[0].text;
        for (const auto& c : p.pieces)
            if (encode(normalize(c.text)).empty()) throw std::invalid_argument("VoxCPM2: a chunk has no tokens");
        return p;
    }

    static int64_t max_patches(int64_t tokens) { return std::min<int64_t>(static_cast<int64_t>(static_cast<float>(tokens) * 6.0f + 10.0f), 4096); }

    std::vector<int32_t> encode(const std::string& text) {
        std::vector<int32_t> ids = tok_(text);
        if (!ids.empty() && ids.front() == 1) ids.erase(ids.begin());     // the template's <s>: audio.cpp adds none
        std::vector<int32_t> out;
        for (const int32_t id : ids) {
            const auto it = cjk_split_.find(id);
            if (it == cjk_split_.end()) out.push_back(id);
            else out.insert(out.end(), it->second.begin(), it->second.end());
        }
        return out;
    }

    cpu_decoder::Weights load_lm(const std::string& p, const cpu_decoder::Dims& d) {
        const gguf::File& g = *g_;
        cpu_decoder::Weights w;
        w.d = d;
        w.layers.resize(d.layers);
        for (size_t l = 0; l < d.layers; ++l) load_layer(p + "layers." + std::to_string(l) + ".", d.dim, d.ffn, d.qd(), d.kvd(), w.layers[l]);
        w.norm = g.floats(p + "norm.weight", d.dim);
        return w;
    }

    void load_layer(const std::string& p, size_t D, size_t F, size_t qd, size_t kvd, cpu_decoder::Layer& L, bool q8 = true) {
        const gguf::File& g = *g_;
        L.in_norm = g.floats(p + "input_layernorm.weight", D);
        L.post_norm = g.floats(p + "post_attention_layernorm.weight", D);
        L.qkv = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.q_proj.weight", qd}, {p + "self_attn.k_proj.weight", kvd}, {p + "self_attn.v_proj.weight", kvd}}, D, q8);
        L.o = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.o_proj.weight", D}}, qd, q8);
        L.gate_up = cpu_decoder::make_linear(pool_, g, {{p + "mlp.gate_proj.weight", F}, {p + "mlp.up_proj.weight", F}}, D, q8);
        L.down = cpu_decoder::make_linear(pool_, g, {{p + "mlp.down_proj.weight", D}}, F, q8);
    }

    LocalT load_local(const std::string& p, const json& cfg, size_t kv) {
        LocalT t;
        t.dim = cfg.at("hidden_dim").get<size_t>();
        t.ffn = cfg.at("ffn_dim").get<size_t>();
        t.heads = cfg.at("num_heads").get<size_t>();
        t.hd = cfg.value("kv_channels", size_t{128});
        t.kv = kv;
        const size_t n = cfg.at("num_layers").get<size_t>();
        t.layers.resize(n);
        for (size_t l = 0; l < n; ++l) load_layer(p + "layers." + std::to_string(l) + ".", t.dim, t.ffn, t.heads * t.hd, t.kv * t.hd, t.layers[l], false);
        t.norm = g_->floats(p + "norm.weight", t.dim);
        return t;
    }

    // y [rows, L.out] (ldy) = L(x [rows, L.in] (ldx)), x rounded to bf16
    void linear(const DLinear& L, const float* x, size_t ldx, size_t rows, float* y, size_t ldy, bool add = false) {
        const size_t ld = (L.in + 31) / 32 * 32;
        xb_.resize(rows * ld);
        for (size_t r = 0; r < rows; ++r) cpu_text::bf16_row(isa_, x + r * ldx, nullptr, 1.f, xb_.data() + r * ld, L.in);
        cpu_decoder::gemm(pool_, isa_, rows, {{xb_.data(), ld, &L, y, ldy, add}});
    }

    std::vector<float> lin1(const DLinear& L, const std::vector<float>& x) {
        std::vector<float> y(L.out);
        linear(L, x.data(), L.in, 1, y.data(), L.out);
        return y;
    }

    // A non-causal stack over rows x [rows][dim] in sequences of `seq` rows (positions 0..seq-1, attention within a
    // sequence), the final norm applied
    void local(const LocalT& T, float* x, size_t rows, size_t seq) {
        const size_t D = T.dim, F = T.ffn, H = T.heads, KV = T.kv, hd = T.hd, qd = H * hd, kvd = KV * hd, ld = qd + 2 * kvd, half = hd / 2;
        std::vector<float> h(rows * D), qkv(rows * ld), att(rows * qd), gu(rows * 2 * F);
        std::vector<float> cs(seq * half), sn(seq * half);
        for (size_t p = 0; p < seq; ++p)
            for (size_t i = 0; i < half; ++i) {
                const float a = static_cast<float>(p) * rope_inv_[i];
                cs[p * half + i] = std::cos(a);
                sn[p * half + i] = std::sin(a);
            }
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (const cpu_decoder::Layer& L : T.layers) {
            for (size_t r = 0; r < rows; ++r) cpu_text::rms_row(x + r * D, h.data() + r * D, D, L.in_norm.data(), eps_);
            linear(L.qkv, h.data(), D, rows, qkv.data(), ld);
            for (size_t r = 0; r < rows; ++r)
                for (size_t hh = 0; hh < H + KV; ++hh)
                    cpu_text::rotate(qkv.data() + r * ld + hh * hd, half, 0, half, cs.data() + (r % seq) * half, sn.data() + (r % seq) * half);
            pool_.run(rows * H, [&](size_t job) {
                const size_t i = job / H, hh = job % H, kh = hh / (H / KV), s0 = i / seq * seq;
                const float* q = qkv.data() + i * ld + hh * hd;
                float sc[16];
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < seq; ++j) {
                    const float* k = qkv.data() + (s0 + j) * ld + qd + kh * hd;
                    float dot = 0.f;
                    for (size_t e = 0; e < hd; ++e) dot += q[e] * k[e];
                    sc[j] = dot * scale;
                    mx = std::max(mx, sc[j]);
                }
                float sum = 0.f;
                for (size_t j = 0; j < seq; ++j) sum += (sc[j] = std::exp(sc[j] - mx));
                float* o = att.data() + i * qd + hh * hd;
                std::fill(o, o + hd, 0.f);
                for (size_t j = 0; j < seq; ++j) {
                    const float* v = qkv.data() + (s0 + j) * ld + qd + kvd + kh * hd;
                    const float wgt = sc[j] / sum;
                    for (size_t e = 0; e < hd; ++e) o[e] += wgt * v[e];
                }
            });
            linear(L.o, att.data(), qd, rows, x, D, true);
            for (size_t r = 0; r < rows; ++r) cpu_text::rms_row(x + r * D, h.data() + r * D, D, L.post_norm.data(), eps_);
            linear(L.gate_up, h.data(), D, rows, gu.data(), 2 * F);
            for (size_t r = 0; r < rows; ++r) {
                float* gr = gu.data() + r * 2 * F;
                float* dst = gu.data() + r * F;
                for (size_t e = 0; e < F; ++e) dst[e] = cpu_text::silu(gr[e]) * gr[F + e];
            }
            linear(L.down, gu.data(), F, rows, x, D, true);
        }
        for (size_t r = 0; r < rows; ++r) cpu_text::rms_row(x + r * D, x + r * D, D, T.norm.data(), eps_);
    }

    // feat_encoder: a patch (patch-major [4][64]) -> its embedding [2048]
    std::vector<float> embed_patch(const float* patch) {
        const size_t W = enc_.dim;
        std::vector<float> x(5 * W);
        std::copy(special_.begin(), special_.end(), x.begin());
        linear(enc_in_, patch, kD, kP, x.data() + W, W);
        local(enc_, x.data(), 5, 5);
        std::vector<float> row(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(W));
        return lin1(enc_to_lm_, row);
    }

    std::vector<float> fsq(const std::vector<float>& h) {
        std::vector<float> z = lin1(fsq_in_, h);
        for (float& v : z) v = std::round(std::tanh(v) * 9.0f) * (1.0f / 9.0f);
        return lin1(fsq_out_, z);
    }

    std::vector<float> fusion(const std::vector<float>& a, const float* b) {
        const size_t H = base_.d.dim;
        std::vector<float> x(2 * H);
        std::copy(a.begin(), a.end(), x.begin());
        if (b) std::copy(b, b + H, x.begin() + static_cast<std::ptrdiff_t>(H));
        else std::fill(x.begin() + static_cast<std::ptrdiff_t>(H), x.end(), 0.f);
        return lin1(fusion_, x);
    }

    static std::vector<float> time_embedding(float t, size_t hidden) {
        const size_t half = hidden / 2;
        const double s = std::log(10000.0) / static_cast<double>(half - 1);
        std::vector<float> out(hidden);
        for (size_t i = 0; i < half; ++i) {
            const double arg = 1000.0 * static_cast<double>(t) * std::exp(static_cast<double>(i) * -s);
            out[i] = static_cast<float>(std::sin(arg));
            out[half + i] = static_cast<float>(std::cos(arg));
        }
        return out;
    }

    // The CFM: a patch (patch-major) from mu [2][1024] and the previous patch
    std::vector<float> cfm(const std::vector<float>& mu, const std::vector<float>& cond, int T, float cfg, uint64_t seed, uint64_t noise) {
        const size_t W = dit_.dim;
        // channel-major x [64][4]: element k = channel k / 4, frame k % 4
        std::vector<float> x(kPE);
        for (size_t k = 0; k < kPE; ++k) x[k] = randn(seed, noise + k);
        std::vector<float> span(static_cast<size_t>(T) + 1);
        for (int i = 0; i <= T; ++i) {
            const double b = 1.0 - static_cast<double>(i) / static_cast<double>(T);
            span[static_cast<size_t>(i)] = static_cast<float>(b + (std::cos(1.5707963267948966 * b) - 1.0 + b));
        }
        float t = span[0], dt = span[0] - span[1];
        const int zero_init = std::max(1, static_cast<int>(static_cast<double>(span.size()) * 0.04));
        // the rows that do not change with the step: mu (conditional and zero), the condition's 4 frames
        std::vector<float> seq(22 * W), base(22 * W, 0.f);
        std::copy(mu.begin(), mu.end(), base.begin());
        {
            std::vector<float> c4(kP * W);
            linear(dit_cond_, cond.data(), kD, kP, c4.data(), W);
            for (size_t b = 0; b < 2; ++b) std::copy(c4.begin(), c4.end(), base.begin() + static_cast<std::ptrdiff_t>((b * 11 + 3) * W));
        }
        const std::vector<float> dtemb = [&] {
            std::vector<float> h = lin1(dt1_, time_embedding(0.0f, W));
            for (float& v : h) v = cpu_text::silu(v);
            return lin1(dt2_, h);
        }();
        std::vector<float> xp(kPE), y(2 * kP * kD), rows(2 * kP * W);
        for (int step = 1; step < T + 1; ++step) {
            std::vector<float> dphi(kPE, 0.f);
            if (step > zero_init) {
                seq = base;
                std::vector<float> th = lin1(t1_, time_embedding(t, W));
                for (float& v : th) v = cpu_text::silu(v);
                th = lin1(t2_, th);
                for (size_t e = 0; e < W; ++e) th[e] += dtemb[e];
                for (size_t p = 0; p < kP; ++p)
                    for (size_t d = 0; d < kD; ++d) xp[p * kD + d] = x[d * kP + p];
                std::vector<float> xi(kP * W);
                linear(dit_in_, xp.data(), kD, kP, xi.data(), W);
                for (size_t b = 0; b < 2; ++b) {
                    std::copy(th.begin(), th.end(), seq.begin() + static_cast<std::ptrdiff_t>((b * 11 + 2) * W));
                    std::copy(xi.begin(), xi.end(), seq.begin() + static_cast<std::ptrdiff_t>((b * 11 + 7) * W));
                }
                local(dit_, seq.data(), 22, 11);
                for (size_t b = 0; b < 2; ++b)
                    std::copy(seq.begin() + static_cast<std::ptrdiff_t>((b * 11 + 7) * W), seq.begin() + static_cast<std::ptrdiff_t>((b * 11 + 11) * W),
                              rows.begin() + static_cast<std::ptrdiff_t>(b * kP * W));
                linear(dit_out_, rows.data(), W, 2 * kP, y.data(), kD);
                // back to channel-major: pos, neg
                std::vector<float> pos(kPE), neg(kPE);
                for (size_t p = 0; p < kP; ++p)
                    for (size_t d = 0; d < kD; ++d) {
                        pos[d * kP + p] = y[p * kD + d];
                        neg[d * kP + p] = y[(kP + p) * kD + d];
                    }
                double dot = 0, norm = 1e-8;
                for (size_t i = 0; i < kPE; ++i) {
                    dot += static_cast<double>(pos[i]) * neg[i];
                    norm += static_cast<double>(neg[i]) * neg[i];
                }
                const float st = static_cast<float>(dot / norm);
                for (size_t i = 0; i < kPE; ++i) dphi[i] = neg[i] * st + cfg * (pos[i] - neg[i] * st);
            }
            for (size_t i = 0; i < kPE; ++i) x[i] -= dt * dphi[i];
            t -= dt;
            if (step < T) dt = t - span[static_cast<size_t>(step) + 1];
        }
        std::vector<float> patch(kPE);
        for (size_t p = 0; p < kP; ++p)
            for (size_t d = 0; d < kD; ++d) patch[p * kD + d] = x[d * kP + p];
        return patch;
    }

    // ---- one chunk (generator.cpp's generate with its retries; live, a sentence ends at the pause after it, and one without an
    // end in the time Output gives it is the bad case): its audio; its generated patches into features
    std::vector<float> speak(const std::string& chunk, const Prompt& pr, const Request& r, const Progress& progress, int& done, int& total,
                             std::vector<float>& features, Output& out) {
        const size_t H = base_.d.dim;
        const std::string target = normalize(chunk);
        const bool use_prompt = !pr.prompt.empty(), use_ref = !pr.reference.empty();
        const std::vector<int32_t> ids = encode(use_prompt ? pr.prompt_text + target : target);
        const int64_t target_tokens = static_cast<int64_t>(encode(target).size());
        const int64_t maxp = max_patches(target_tokens);
        // the prefill rows: token (-1: audio), the audio rows' patches and embeddings
        struct Row {
            int32_t token = -1;
            const float* patch = nullptr;
        };
        std::vector<Row> rows;
        if (use_ref) {
            rows.push_back({kRefStart, nullptr});
            for (size_t i = 0; i < pr.reference.size() / kPE; ++i) rows.push_back({-1, pr.reference.data() + i * kPE});
            rows.push_back({kRefEnd, nullptr});
        }
        for (const int32_t id : ids) rows.push_back({id, nullptr});
        rows.push_back({kAudioStart, nullptr});
        if (use_prompt)
            for (size_t i = 0; i < pr.prompt.size() / kPE; ++i) rows.push_back({-1, pr.prompt.data() + i * kPE});
        const size_t S = rows.size();
        if (S + static_cast<size_t>(maxp) > 8192) throw std::invalid_argument("VoxCPM2: the text and reference are too long for the model's 8192 rows");
        // the audio rows' embeddings (kept for the next request of the same prompt)
        std::vector<float> emb(S * H, 0.f);
        for (size_t i = 0; i < S; ++i)
            if (rows[i].token < 0) {
                const std::vector<float> e = embed_patch(rows[i].patch);
                std::copy(e.begin(), e.end(), emb.begin() + static_cast<std::ptrdiff_t>(i * H));
            }
        // context rows for the decoder: the trailing prompt patches, at most 3
        size_t context = 0;
        for (size_t i = S; i-- > 0 && rows[i].token < 0 && context < 3;) ++context;
        // the decoder: the prompt's context patches first, their audio cut off
        const auto decode = [&] {
            if (progress && !progress("decode", done, std::max(total, done + 1))) throw Cancelled();
            std::vector<float> lat(pr.prompt.end() - static_cast<std::ptrdiff_t>(context * kPE), pr.prompt.end());
            lat.insert(lat.end(), features.begin(), features.end());
            std::vector<float> a = vae_decode(lat, lat.size() / kD);
            a.erase(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(std::min(a.size(), context * kP * kHop)));
            return a;
        };
        std::vector<float> audio;
        uint64_t noise = 0;
        const int steps = r.steps > 0 ? r.steps : 10;
        const float cfg = r.guidance >= 0.f ? r.guidance : 2.f;
        const uint64_t seed = static_cast<uint32_t>(r.seed);
        for (int attempt = 0; attempt < 3; ++attempt) {
            const auto t0 = Clock::now();
            out.begin(false);
            const npu_lm::Times b0 = base_npu_ ? base_npu_->times : npu_lm::Times{}, r0t = res_npu_ ? res_npu_->times : npu_lm::Times{};
            // the prefill
            std::vector<float> x(S * H);
            for (size_t i = 0; i < S; ++i)
                if (rows[i].token >= 0) base_.embed.row(rows[i].token, x.data() + i * H);
                else std::copy(emb.begin() + static_cast<std::ptrdiff_t>(i * H), emb.begin() + static_cast<std::ptrdiff_t>((i + 1) * H), x.begin() + static_cast<std::ptrdiff_t>(i * H));
            cpu_decoder::KvCache bc(base_.d.layers, base_.d.kv_heads, base_.d.head_dim, S + static_cast<size_t>(maxp) + 1);
            cpu_decoder::KvCache rc(res_.d.layers, res_.d.kv_heads, res_.d.head_dim, S + static_cast<size_t>(maxp) + 1);
            for (size_t r0 = 0; r0 < S; r0 += 1024) {
                const size_t n = std::min<size_t>(1024, S - r0);
                base_dec_->forward(bc, x.data() + r0 * H, n, nullptr);
            }
            std::vector<float> rin(S * H), lm(H);
            for (size_t i = 0; i < S; ++i) {
                float* h = x.data() + i * H;
                cpu_text::rms_row(h, h, H, base_.norm.data(), eps_);
                std::vector<float> seq(h, h + H);
                if (rows[i].token < 0) seq = fsq(seq);
                if (i + 1 == S) lm = seq;
                const std::vector<float> f = fusion(seq, rows[i].token < 0 ? emb.data() + i * H : nullptr);
                std::copy(f.begin(), f.end(), rin.begin() + static_cast<std::ptrdiff_t>(i * H));
            }
            for (size_t r0 = 0; r0 < S; r0 += 1024) {
                const size_t n = std::min<size_t>(1024, S - r0);
                res_dec_->forward(rc, rin.data() + r0 * H, n, nullptr);
            }
            std::vector<float> res(rin.end() - static_cast<std::ptrdiff_t>(H), rin.end());
            cpu_text::rms_row(res.data(), res.data(), H, res_.norm.data(), eps_);
            const double prefill_s = since(t0);
            std::vector<float> cond(kPE, 0.f);
            if (rows.back().token < 0) std::copy(rows.back().patch, rows.back().patch + kPE, cond.begin());
            features.clear();
            int64_t made = 0;
            double cfm_s = 0;
            bool ended = false;
            const int64_t most = std::min(maxp, static_cast<int64_t>(out.most(attempt) * kRate / static_cast<double>(kP * kHop)));
            for (int64_t index = 0; index < most; ++index) {
                if (progress && !progress("step", done, std::max(total, done + 1))) throw Cancelled();
                std::vector<float> mu = lin1(lm_dit_, lm);
                const std::vector<float> mr = lin1(res_dit_, res);
                mu.insert(mu.end(), mr.begin(), mr.end());
                std::vector<float> sp = lin1(stop_proj_, lm);
                for (float& v : sp) v = cpu_text::silu(v);
                const std::vector<float> stop = lin1(stop_head_, sp);
                const auto tc0 = Clock::now();
                const std::vector<float> patch = cfm(mu, cond, steps, cfg, seed, noise + static_cast<uint64_t>(index) * kPE);
                cfm_s += since(tc0);
                features.insert(features.end(), patch.begin(), patch.end());
                ++made;
                ++done;
                cond = patch;
                ended = index > 2 && stop[1] > stop[0];
                if (ended) break;
                std::vector<float> e = embed_patch(patch.data());
                std::vector<float> h = e;
                base_dec_->forward(bc, h.data(), 1, nullptr);
                cpu_text::rms_row(h.data(), h.data(), H, base_.norm.data(), eps_);
                lm = fsq(h);
                res = fusion(lm, e.data());
                res_dec_->forward(rc, res.data(), 1, nullptr);
                cpu_text::rms_row(res.data(), res.data(), H, res_.norm.data(), eps_);
            }
            noise += static_cast<uint64_t>(made) * kPE;
            bool good = false;
            if (out.live()) {
                audio = decode();
                good = ended && out.spoken(audio);
                // not a voice designed by an instruction: it may well speak slowly and with pauses
                if (const size_t end = chunk.front() == '(' ? audio.size() : out.sentence_end(audio); end < audio.size()) {
                    if (timing()) std::fprintf(stderr, "  timing voxcpm2: ended at a pause after %.2f of %.2f s\n", end / static_cast<double>(kRate), audio.size() / static_cast<double>(kRate));
                    audio.resize(end);
                    features.resize(std::min(features.size(), (end + kP * kHop - 1) / (kP * kHop) * kPE));
                    good = true;
                }
            } else {
                good = static_cast<float>(made) < static_cast<float>(target_tokens) * 6.0f;
            }
            if (timing())
                std::fprintf(stderr, "  timing voxcpm2: %zu prefill rows in %.2f s, %lld patches in %.2f s (%.0f ms a patch, the CFM %.2f s)%s\n", S, prefill_s, static_cast<long long>(made),
                             since(t0) - prefill_s, 1000.0 * (since(t0) - prefill_s) / static_cast<double>(std::max<int64_t>(1, made)), cfm_s,
                             good ? "" : " (a bad case: made again)");
            if (timing() && base_npu_) std::fprintf(stderr, "  timing voxcpm2: base %s\n", npu_lm::describe(base_npu_->times, b0).c_str());
            if (timing() && res_npu_) std::fprintf(stderr, "  timing voxcpm2: residual %s\n", npu_lm::describe(res_npu_->times, r0t).c_str());
            if (good) break;
        }
        if (const char* dump = std::getenv("STRIXFLOW_VOXCPM2_DUMP"); dump && *dump)
            if (FILE* fp = std::fopen((std::string(dump) + "/voxcpm2_features.f32").c_str(), "wb")) {
                std::fwrite(features.data(), 4, features.size(), fp);
                std::fclose(fp);
            }
        return out.live() ? audio : decode();
    }

    // ---- the AudioVAE
    struct Res {                                     // a residual unit: Snake, depthwise k7 (dilation), Snake, k1
        std::vector<float> a1, a2, dw, dwb;
        G pw;
        size_t dil = 1;
    };
    struct DecBlock {
        std::vector<float> scale, bias, alpha, tb;
        G up;                                        // the transposed conv as a Linear to (k, out)
        size_t in = 0, out = 0, stride = 1;
        Res units[3];
    };
    struct EncBlock {
        Res units[3];
        std::vector<float> alpha;
        G down;                                      // k = 2 s over rows of s samples: taps -1, 0
        size_t in = 0, out = 0, stride = 1;
    };

    // weight norm: g [dim0] / ||v[dim0]|| v, dim0 the first axis
    std::vector<float> wn(const std::string& p, size_t d0, size_t rest) {
        const gguf::File& g = *g_;
        const std::vector<float> gg = g.floats(p + ".weight_g", d0);
        std::vector<float> v = g.floats(p + ".weight_v", d0 * rest);
        for (size_t o = 0; o < d0; ++o) {
            double s = 0;
            for (size_t e = 0; e < rest; ++e) s += static_cast<double>(v[o * rest + e]) * v[o * rest + e];
            const float sc = gg[o] / static_cast<float>(std::sqrt(s));
            for (size_t e = 0; e < rest; ++e) v[o * rest + e] *= sc;
        }
        return v;
    }

    Res res_unit(const std::string& p, size_t C, size_t dil) {
        Res u;
        u.dil = dil;
        u.a1 = g_->floats(p + ".block.0.alpha", C);
        u.dw = wn(p + ".block.1", C, 7);
        u.dwb = g_->floats(p + ".block.1.bias", C);
        u.a2 = g_->floats(p + ".block.2.alpha", C);
        const std::vector<float> w = wn(p + ".block.3", C, C);
        u.pw = pack([&](size_t o, size_t i, size_t) { return w[o * C + i]; }, C, C, {0}, g_->floats(p + ".block.3.bias", C));
        return u;
    }

    void load_vae(const json& vc) {
        const gguf::File& g = *g_;
        const std::string A = "audiovae_weights/";
        const std::vector<size_t> dr = vc.at("decoder_rates").get<std::vector<size_t>>(), er = vc.at("encoder_rates").get<std::vector<size_t>>();
        const std::vector<double> bounds = vc.at("sr_bin_boundaries").get<std::vector<double>>();
        size_t bucket = 0;
        for (const double b : bounds)
            if (kRate > b) ++bucket;
        const size_t DD = vc.at("decoder_dim").get<size_t>(), ED = vc.at("encoder_dim").get<size_t>();
        // decoder
        d0w_ = wn(A + "decoder.model.0", kD, 7);
        d0b_ = g.floats(A + "decoder.model.0.bias", kD);
        {
            const std::vector<float> w = wn(A + "decoder.model.1", DD, kD);
            d1_ = pack([&](size_t o, size_t i, size_t) { return w[o * kD + i]; }, DD, kD, {0}, g.floats(A + "decoder.model.1.bias", DD));
        }
        size_t C = DD;
        for (size_t i = 0; i < dr.size(); ++i) {
            DecBlock B;
            B.in = C;
            B.out = C / 2;
            B.stride = dr[i];
            const std::string p = A + "decoder.model." + std::to_string(2 + i);
            const std::string s = A + "decoder.sr_cond_model." + std::to_string(2 + i);
            const std::vector<float> sc = g.floats(s + ".scale_embed.weight", 4 * C), bi = g.floats(s + ".bias_embed.weight", 4 * C);
            B.scale.assign(sc.begin() + static_cast<std::ptrdiff_t>(bucket * C), sc.begin() + static_cast<std::ptrdiff_t>((bucket + 1) * C));
            B.bias.assign(bi.begin() + static_cast<std::ptrdiff_t>(bucket * C), bi.begin() + static_cast<std::ptrdiff_t>((bucket + 1) * C));
            B.alpha = g.floats(p + ".block.0.alpha", C);
            const size_t k = 2 * B.stride, out = B.out;
            const std::vector<float> w = wn(p + ".block.1", C, out * k);          // [in][out][k], norm over in
            B.up = pack([&](size_t ot, size_t ci, size_t) { return w[(ci * out + ot % out) * k + ot / out]; }, k * out, C, {0}, {});
            B.tb = g.floats(p + ".block.1.bias", out);
            const size_t dil[3] = {1, 3, 9};
            for (size_t u = 0; u < 3; ++u) B.units[u] = res_unit(p + ".block." + std::to_string(2 + u), out, dil[u]);
            C = out;
            dblocks_.push_back(std::move(B));
        }
        d8a_ = g.floats(A + "decoder.model." + std::to_string(2 + dr.size()) + ".alpha", C);
        {
            const std::string p = A + "decoder.model." + std::to_string(3 + dr.size());
            const std::vector<float> w = wn(p, 1, C * 7);
            std::vector<ptrdiff_t> off;
            for (ptrdiff_t j = 0; j < 7; ++j) off.push_back(j - 6);
            d9_ = pack([&](size_t, size_t i, size_t j) { return w[i * 7 + j]; }, 1, C, off, g.floats(p + ".bias", 1));
        }
        // encoder
        {
            const std::vector<float> w = wn(A + "encoder.block.0", ED, 7);
            std::vector<ptrdiff_t> off;
            for (ptrdiff_t j = 0; j < 7; ++j) off.push_back(j - 6);
            e0_ = pack([&](size_t o, size_t, size_t j) { return w[o * 7 + j]; }, ED, 1, off, g.floats(A + "encoder.block.0.bias", ED));
        }
        C = ED;
        for (size_t i = 0; i < er.size(); ++i) {
            EncBlock B;
            B.in = C;
            B.out = 2 * C;
            B.stride = er[i];
            const std::string p = A + "encoder.block." + std::to_string(1 + i);
            const size_t dil[3] = {1, 3, 9};
            for (size_t u = 0; u < 3; ++u) B.units[u] = res_unit(p + ".block." + std::to_string(u), C, dil[u]);
            B.alpha = g.floats(p + ".block.3.alpha", C);
            const size_t s = B.stride, k = 2 * s, out = B.out, in = C;
            const std::vector<float> w = wn(p + ".block.4", out, in * k);
            // rows of s samples x C: tap -1 holds kernel 0..s-1, tap 0 kernel s..2s-1
            B.down = pack([&](size_t o, size_t ii, size_t tap) { return w[(o * in + ii % in) * k + tap * s + ii / in]; }, out, s * in, {-1, 0},
                          g.floats(p + ".block.4.bias", out));
            C = out;
            eblocks_.push_back(std::move(B));
        }
        {
            const std::vector<float> w = wn(A + "encoder.fc_mu", kD, C * 3);
            fc_mu_ = pack([&](size_t o, size_t i, size_t j) { return w[(o * C + i) * 3 + j]; }, kD, C, {-2, -1, 0}, g.floats(A + "encoder.fc_mu.bias", kD));
        }
    }

    // rows of x [T][ld] (pad zero rows before row 0 available) through a G
    void conv(const G& g, const float* x, size_t ldx, size_t rows, float* y, size_t ldy) {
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
        oobleck::ops::run(pool_, oisa_, {c});
    }

    void snake(const float* x, float* y, size_t T, size_t C, const std::vector<float>& a) {
        pool_.run((T + 63) / 64, [&](size_t blk) {
            for (size_t t = blk * 64; t < std::min(T, blk * 64 + 64); ++t)
                for (size_t c = 0; c < C; ++c) {
                    const float v = x[t * C + c], s = std::sin(v * a[c]);
                    y[t * C + c] = v + (s * s) / (a[c] * 1.0f + 1e-9f);
                }
        });
    }

    // x [T][C] += unit(x); scratch buffers with `pad` zero rows before
    void unit(const Res& u, std::vector<float>& x, size_t T, size_t C) {
        const size_t pad = 6 * u.dil;
        const size_t n = u.pw.n;
        std::vector<float> h((T + pad) * C, 0.f), d(T * C), e(T * C), f(T * n);
        snake(x.data(), h.data() + pad * C, T, C, u.a1);
        pool_.run((T + 63) / 64, [&](size_t blk) {
            for (size_t t = blk * 64; t < std::min(T, blk * 64 + 64); ++t)
                for (size_t c = 0; c < C; ++c) {
                    float s = u.dwb[c];
                    for (size_t j = 0; j < 7; ++j) s += u.dw[c * 7 + j] * h[(t + j * u.dil) * C + c];
                    d[t * C + c] = s;
                }
        });
        snake(d.data(), e.data(), T, C, u.a2);
        conv(u.pw, e.data(), C, T, f.data(), n);
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < C; ++c) x[t * C + c] += f[t * n + c];
    }

    std::vector<float> vae_decode(const std::vector<float>& lat, size_t F) {
        // model.0: depthwise k7 causal, model.1: pointwise to 2048
        std::vector<float> h0((F + 6) * kD, 0.f), x0(F * kD);
        std::copy(lat.begin(), lat.end(), h0.begin() + 6 * kD);
        for (size_t t = 0; t < F; ++t)
            for (size_t c = 0; c < kD; ++c) {
                float s = d0b_[c];
                for (size_t j = 0; j < 7; ++j) s += d0w_[c * 7 + j] * h0[(t + j) * kD + c];
                x0[t * kD + c] = s;
            }
        size_t T = F, C = d1_.n;
        std::vector<float> x(T * C);
        conv(d1_, x0.data(), kD, T, x.data(), C);
        for (const DecBlock& B : dblocks_) {
            for (size_t t = 0; t < T; ++t)
                for (size_t c = 0; c < C; ++c) x[t * C + c] = x[t * C + c] * B.scale[c] + B.bias[c];
            std::vector<float> s(T * C), y(T * B.up.n);
            snake(x.data(), s.data(), T, C, B.alpha);
            conv(B.up, s.data(), C, T, y.data(), B.up.n);
            const size_t k = 2 * B.stride, O = B.out, M = T * B.stride;
            std::vector<float> z(M * O);
            for (size_t r = 0; r < M; ++r) std::copy(B.tb.begin(), B.tb.end(), z.begin() + static_cast<std::ptrdiff_t>(r * O));
            for (size_t j = 0; j < T; ++j)
                for (size_t tap = 0; tap < k; ++tap) {
                    const size_t r = j * B.stride + tap;
                    if (r >= M) continue;
                    const float* src = y.data() + j * B.up.n + tap * O;
                    float* dst = z.data() + r * O;
                    for (size_t e = 0; e < O; ++e) dst[e] += src[e];
                }
            x.swap(z);
            T = M;
            C = O;
            for (const Res& u : B.units) unit(u, x, T, C);
        }
        std::vector<float> s((T + 6) * C, 0.f), y(T * d9_.n);
        snake(x.data(), s.data() + 6 * C, T, C, d8a_);
        conv(d9_, s.data() + 6 * C, C, T, y.data(), d9_.n);
        std::vector<float> audio(T);
        for (size_t t = 0; t < T; ++t) audio[t] = std::tanh(y[t * d9_.n]);
        return audio;
    }

    // 16 kHz samples (a multiple of 2560) -> patches [n][256]
    std::vector<float> vae_encode(const std::vector<float>& a) {
        size_t T = a.size(), C = eblocks_.front().in;
        std::vector<float> in(T + 6, 0.f);
        std::copy(a.begin(), a.end(), in.begin() + 6);
        std::vector<float> x(T * e0_.n);
        conv(e0_, in.data() + 6, 1, T, x.data(), e0_.n);
        for (const EncBlock& B : eblocks_) {
            for (const Res& u : B.units) unit(u, x, T, C);
            const size_t s = B.stride, M = T / s;
            std::vector<float> h((T + s) * C, 0.f);
            snake(x.data(), h.data() + s * C, T, C, B.alpha);
            std::vector<float> y(M * B.down.n);
            conv(B.down, h.data() + s * C, s * C, M, y.data(), B.down.n);
            x.swap(y);
            T = M;
            C = B.out;
        }
        std::vector<float> h((T + 2) * C, 0.f), y(T * fc_mu_.n);
        std::copy(x.begin(), x.end(), h.begin() + 2 * static_cast<std::ptrdiff_t>(C));
        conv(fc_mu_, h.data() + 2 * C, C, T, y.data(), fc_mu_.n);
        std::vector<float> out(T * kD);
        for (size_t t = 0; t < T; ++t) std::copy(y.begin() + static_cast<std::ptrdiff_t>(t * fc_mu_.n), y.begin() + static_cast<std::ptrdiff_t>(t * fc_mu_.n + kD),
                                                 out.begin() + static_cast<std::ptrdiff_t>(t * kD));
        return out;
    }

    // The reference: right-padded as reference patches; with its transcript also left-padded as the continuation
    // prompt (audio.cpp's ultimate clone). Kept for the next request of the same clip and transcript.
    void reference(const Request& r, Prompt& p) {
        uint64_t h = 1469598103934665603ull;
        const auto mix = [&](const void* d, size_t n) {
            const auto* b = static_cast<const unsigned char*>(d);
            for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        };
        mix(r.voice_audio.data(), r.voice_audio.size() * sizeof(float));
        mix(&r.voice_rate, sizeof r.voice_rate);
        const std::string text = trim(r.reference_text);
        mix(text.data(), text.size());
        if (h != ref_key_) {
            const auto t0 = Clock::now();
            const std::vector<float> a = r.voice_rate == kInRate ? r.voice_audio : audio::resample_hann(r.voice_audio, r.voice_rate, kInRate);
            const size_t ps = kP * kEncHop, padded = (a.size() + ps - 1) / ps * ps;
            if (padded > 240000) throw std::invalid_argument("VoxCPM2: the reference is longer than 15 s");
            std::vector<float> right(padded, 0.f), left(padded, 0.f);
            std::copy(a.begin(), a.end(), right.begin());
            std::copy(a.begin(), a.end(), left.begin() + static_cast<std::ptrdiff_t>(padded - a.size()));
            ref_key_ = 0;                                // a clip that fails here leaves none, not the last one's key
            ref_.reference = vae_encode(right);
            ref_.prompt.clear();
            ref_.prompt_text.clear();
            if (!text.empty()) {
                ref_.prompt = vae_encode(left);
                ref_.prompt_text = text;
            }
            ref_key_ = h;
            if (timing()) std::fprintf(stderr, "  timing voxcpm2: reference %.2f s encoded in %.2f s\n", a.size() / 16000.0, since(t0));
        }
        p = ref_;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    oobleck::ops::Isa oisa_;
    Info info_;
    Tokenize tok_;
    LiveRate live_rate_{1.3};
    std::unordered_map<int32_t, std::vector<int32_t>> cjk_split_;
    std::vector<float> rope_inv_;
    float eps_ = 1e-5f;
    cpu_decoder::Weights base_, res_;
    std::unique_ptr<cpu_decoder::Decoder> base_dec_, res_dec_;
    std::shared_ptr<npu_lm::Model> base_npu_, res_npu_;   // the patch steps on the NPU (null: they run on the CPU)
    LocalT enc_, dit_;
    std::vector<float> special_;
    DLinear enc_in_, enc_to_lm_, dit_in_, dit_cond_, dit_out_, t1_, t2_, dt1_, dt2_, fsq_in_, fsq_out_, fusion_, lm_dit_, res_dit_, stop_proj_, stop_head_;
    std::vector<float> d0w_, d0b_, d8a_;
    G d1_, d9_, e0_, fc_mu_;
    std::vector<DecBlock> dblocks_;
    std::vector<EncBlock> eblocks_;
    Prompt ref_;
    uint64_t ref_key_ = 0;
    avector<uint16_t> xb_;
};

}  // namespace

bool is_voxcpm2(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "tokenizer.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.value("architecture", std::string()) != "voxcpm2") return no("its config.json is not VoxCPM2's");
        for (const char* n : {"weights/base_lm.layers.0.self_attn.q_proj.weight", "weights/residual_lm.layers.0.self_attn.q_proj.weight",
                              "weights/feat_decoder.estimator.out_proj.weight", "weights/fsq_layer.in_proj.weight", "audiovae_weights/decoder.model.0.weight_v",
                              "audiovae_weights/encoder.fc_mu.weight_v"})
            if (!g.has_tensor(n)) return no(std::string("it has no ") + n);
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not VoxCPM2's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_voxcpm2(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, bool npu) {
    return std::make_unique<VoxCpm2Model>(std::move(g), make_tokenizer, npu);
}

}  // namespace open_diffusion::speech

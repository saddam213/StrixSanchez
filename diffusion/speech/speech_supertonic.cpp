// Supertonic 3 (Supertone's, BigScience OpenRAIL-M; audio.cpp's supertonic family) from audio.cpp's GGUF: speech in 31
// languages and ten preset voices from a 66M-parameter flow-matching model, all on the CPU in fp32 (the GGUF's weights
// are F32; a sentence is a few GFLOP). The port follows audio.cpp's models/supertonic (session.cpp, tokenizer_text.cpp,
// runtime.cpp, itself the graph of Supertone's ONNX files) step for step:
//
//   text        the framework's chunks (300 code points, 120 for ko and ja; text_chunking.hpp's Default mode), each
//               spoken on its own and appended; per chunk: NFKD, ASCII quotes, emoji ranges dropped, the tokenizer's
//               symbol replacements, repeated quotes made one, whitespace collapsed and trimmed, a full stop added
//               when it ends without a mark, then "<lang>" text "</lang>": one token a code point (unicode_indexer)
//   style       the voice's style_ttl [50][256] and style_dp [8][16] (voice_styles/<voice>.json in the GGUF)
//   duration    the sentence encoder (a learned sentence token before the characters, 6 ConvNeXt blocks of kernel 5,
//               2 relative-position attention layers of a VITS encoder) at its first row, with style_dp, through a
//               2-layer MLP with PReLU: exp() seconds, divided by the speed
//   text        6 ConvNeXt blocks (dilations 1 1 2 2 4 4), 4 relative-position attention layers (4 heads), then two
//               attentions to the voice (keys the model's 50 style tokens, values style_ttl; tanh keys, scores / 16)
//   flow        latents of 144 channels (24 x 6 compressed frames) at 44100 / 3072 a second, Gaussian noise of
//               numpy's legacy normal over mt19937(seed) (audio.cpp's NumpyMt19937Normal); `steps` Euler steps of the
//               vector field (proj_in, 4 groups of [ConvNeXt x4 with dilations 1 2 4 8, the time condition, ConvNeXt,
//               attention to the text with RoPE over relative positions, ConvNeXt, attention to the style], 4 more
//               ConvNeXt blocks, proj_out) over the conditional and the unconditional rows (the model's special
//               tokens): x += (4 v_cond - 3 v_uncond) / steps
//   vocoder     the latents de-normalized to 24 channels at 86 frames a second, a causal conv of 7, 10 causal
//               ConvNeXt blocks (kernel 7, dilations 1 2 4 1 2 4 1 1 1 1), BatchNorm, a causal conv of 3, PReLU and a
//               1x1 conv to 512 samples a frame; the speech cut to its duration
// Every chunk starts its noise from the same seed (as audio.cpp). Edge padding repeats the edge rows (the ONNX
// graph's), not zeros. The GEMMs are oobleck.hpp's fp32 ones; activations [rows][channels].
// Live (Request::on_audio) a chunk is a sentence, a long first one cut at a clause: the flow runs over a whole chunk, so
// the first sound comes after the first chunk's.
#include "speech_supertonic.hpp"

#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "oobleck.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include "dizione/text.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using Clock = std::chrono::steady_clock;
namespace ops = oobleck::ops;

constexpr float kLnEps = 1.0e-6f;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

const char* const kLanguages[] = {"en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
                                  "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na"};
struct LanguageName {
    const char* name;
    const char* code;
};
const LanguageName kLanguageNames[] = {
    {"english", "en"}, {"korean", "ko"}, {"japanese", "ja"}, {"arabic", "ar"}, {"bulgarian", "bg"}, {"czech", "cs"},
    {"danish", "da"}, {"german", "de"}, {"greek", "el"}, {"spanish", "es"}, {"estonian", "et"}, {"finnish", "fi"},
    {"french", "fr"}, {"hindi", "hi"}, {"croatian", "hr"}, {"hungarian", "hu"}, {"indonesian", "id"}, {"italian", "it"},
    {"lithuanian", "lt"}, {"latvian", "lv"}, {"dutch", "nl"}, {"polish", "pl"}, {"portuguese", "pt"}, {"romanian", "ro"},
    {"russian", "ru"}, {"slovak", "sk"}, {"slovenian", "sl"}, {"swedish", "sv"}, {"turkish", "tr"}, {"ukrainian", "uk"},
    {"vietnamese", "vi"},
};
const char* const kVoices[] = {"M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"};

// The language's code: an ISO code of the list or an English name; empty: en
std::string language_code(const std::string& language) {
    std::string name;
    for (const char c : language)
        if (c != ' ') name.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : (c == '_' ? '-' : c));
    if (name.empty()) return "en";
    if (name.size() > 3 && name[2] == '-') name = name.substr(0, 2);  // en-us, pt-br
    for (const char* c : kLanguages)
        if (name == c) return name;
    for (const LanguageName& l : kLanguageNames)
        if (name == l.name) return l.code;
    std::string list;
    for (const char* c : kLanguages)
        if (std::strcmp(c, "na") != 0) list += (list.empty() ? "" : " ") + std::string(c);
    throw std::invalid_argument("Supertonic does not speak '" + language + "' (it speaks " + list + ")");
}

// ---------------------------------------------------------------------------------------------------- the text (tokenizer_text.cpp)

bool extended_space(char32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000 || (c >= 0x1C && c <= 0x1F);
}

std::string replace_all(std::string text, const std::string& from, const std::string& to) {
    for (size_t pos = text.find(from); pos != std::string::npos; pos = text.find(from, pos + to.size())) text.replace(pos, from.size(), to);
    return text;
}

std::string preprocess(const std::string& text, const std::string& language) {
    // NFKD (ASCII is left as it is), the quotes ASCII, the emoji and symbol ranges dropped
    dizione::Str s = dizione::decode(text);
    if (std::any_of(text.begin(), text.end(), [](char c) { return static_cast<unsigned char>(c) >= 0x80; })) s = dizione::uni::nfkd(s);
    dizione::Str kept;
    for (char32_t c : s) {
        if (c == 0x2018 || c == 0x2019) c = U'\'';
        else if (c == 0x201C || c == 0x201D) c = U'"';
        if ((c >= 0x2600 && c <= 0x27BF) || (c >= 0x1F1E6 && c <= 0x1F1FF) || (c >= 0x1F300 && c <= 0x1F64F) || (c >= 0x1F680 && c <= 0x1FAFF))
            continue;
        kept.push_back(c);
    }
    std::string r = dizione::encode(kept);
    // the tokenizer's symbol and expression substitutions
    static const std::pair<const char*, const char*> replacements[] = {
        {"\xe2\x80\x93", "-"}, {"\xe2\x80\x94", "-"}, {"_", " "}, {"`", "'"}, {"[", " "}, {"]", " "}, {"|", " "}, {"/", " "},
        {"#", " "}, {"\xe2\x86\x92", " "}, {"\xe2\x86\x90", " "}, {"\xc2\xa9", ""}, {"\\", ""}, {"@", " at "},
        {"e.g.,", "for example, "}, {"i.e.,", "that is, "}, {" ,", ","}, {" .", "."}, {" !", "!"}, {" ?", "?"}, {" ;", ";"},
        {" :", ":"}, {" '", "'"},
    };
    for (const auto& [from, to] : replacements) r = replace_all(std::move(r), from, to);
    r.erase(std::unique(r.begin(), r.end(), [](char a, char b) { return a == b && (a == '"' || a == '\''); }), r.end());
    // whitespace collapsed to one space, the edges trimmed
    std::string out;
    bool pending = false;
    for (const char32_t c : dizione::decode(r)) {
        if (extended_space(c)) {
            pending = !out.empty();
            continue;
        }
        if (pending) out += ' ';
        pending = false;
        dizione::append_utf8(out, c);
    }
    // a full stop when it ends without a mark
    if (!out.empty()) {
        static const char* const accepted[] = {".", "!", "?", ";", ":", ",", "'", "\"", ")", "]", "}", "\xe2\x80\xa6", "\xe3\x80\x82", "\xe3\x80\x8d",
                                               "\xe3\x80\x8f", "\xe3\x80\x91", "\xe3\x80\x89", "\xe3\x80\x8b", "\xe2\x80\xba", "\xc2\xbb"};
        bool marked = false;
        for (const char* a : accepted) {
            const size_t n = std::strlen(a);
            marked = marked || (out.size() >= n && out.compare(out.size() - n, n, a) == 0);
        }
        if (!marked) out += ".";
    }
    if (out.empty()) out = ".";
    return "<" + language + ">" + out + "</" + language + ">";
}

// ---------------------------------------------------------------------------------------------------- the weights

// A conv as oobleck.hpp's fp32 GEMM: W [out][in][taps] packed in groups of 64 outputs, a tap j reading the input row
// m + off[j]; the outputs padded to a multiple of 64 (the GEMM writes all of them).
struct G {
    ops::avector<float> w;
    std::vector<float> b;
    std::vector<ptrdiff_t> off;
    size_t cin = 0, n = 0, out = 0;
};

G pack(const std::vector<float>& W, const std::vector<float>& b, size_t out, size_t in, size_t k, std::vector<ptrdiff_t> off) {
    constexpr size_t P = ops::PANEL;
    if (W.size() != out * in * k || off.size() != k) throw std::runtime_error("Supertonic: a weight's shape is not the model's");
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
    g.off = std::move(off);
    return g;
}

// W stored [in][out] (the ONNX MatMul's)
G pack_t(const std::vector<float>& W, const std::vector<float>& b, size_t out, size_t in) {
    std::vector<float> t(W.size());
    for (size_t i = 0; i < in; ++i)
        for (size_t o = 0; o < out; ++o) t[o * in + i] = W[i * out + o];
    return pack(t, b, out, in, 1, {0});
}

struct ConvNext {
    std::vector<float> dw, dwb, nw, nb, gamma;      // dw [C][k]
    G pw1, pw2;
    size_t k = 5, dil = 1;
    bool causal = false;
};

struct RelAttention {                                // a VITS encoder layer: relative-position attention and FFN
    G q, k, v, o, f1, f2;
    std::vector<float> rk, rv, n1w, n1b, n2w, n2b;   // rk, rv [9][head]
};

struct Cross {
    G q, k, v, o;
    size_t heads = 0;
};

struct Block {                                      // a ConvNeXt group, a time condition or an attention block of the vector field
    std::vector<ConvNext> convs;
    std::vector<float> time_w, time_b;               // [64][512] stored [in][out]
    Cross attn;
    std::vector<float> nw, nb;
    int kind = 0;                                    // 0 ConvNeXt, 1 time, 2 text attention, 3 style attention
};

class SupertonicModel final : public NeuTts {
public:
    explicit SupertonicModel(std::shared_ptr<const gguf::File> gp)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))), isa_(ops::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json tts = json::parse(text_of(g, "config/tts.json"));
        sample_rate_ = tts.at("ae").at("sample_rate").get<int>();
        base_chunk_ = tts.at("ae").at("base_chunk_size").get<size_t>();
        compress_ = tts.at("ttl").at("chunk_compress_factor").get<size_t>();
        latent_dim_ = tts.at("ttl").at("latent_dim").get<size_t>();
        if (compress_ != 6 || latent_dim_ != 24 || base_chunk_ != 512) throw std::runtime_error("Supertonic: an unsupported autoencoder configuration");
        // the unicode indexer: an array (index: code point) or an object
        const json ix = json::parse(text_of(g, "config/unicode_indexer.json"));
        if (ix.is_array()) {
            for (size_t i = 0; i < ix.size(); ++i)
                if (const int64_t t = ix[i].get<int64_t>(); t >= 0) indexer_.emplace(static_cast<uint32_t>(i), static_cast<int32_t>(t));
        } else {
            for (const auto& [key, value] : ix.items())
                if (const int64_t t = value.get<int64_t>(); t >= 0) indexer_.emplace(static_cast<uint32_t>(std::stoul(key)), static_cast<int32_t>(t));
        }
        if (indexer_.empty()) throw std::runtime_error("Supertonic: the unicode indexer is empty");

        // the duration predictor
        const std::string dp = "duration_predictor.tts.dp.";
        dp_embed_ = f(dp + "sentence_encoder.text_embedder.char_embedder.weight");
        vocab_ = dp_embed_.size() / 64;
        dp_token_ = f(dp + "sentence_encoder.sentence_token", 64);
        for (size_t i = 0; i < 6; ++i) dp_convs_.push_back(convnext(dp + "sentence_encoder.convnext.convnext." + std::to_string(i), 64, 5, 1, false, false));
        for (size_t i = 0; i < 2; ++i) dp_layers_.push_back(rel_layer(dp + "sentence_encoder.attn_encoder.", i, 64, 256));
        dp_proj_ = f(dp + "sentence_encoder.proj_out.net.weight", 64 * 64);
        dp_w0_ = f(dp + "predictor.layers.0.weight", 128 * 192);
        dp_b0_ = f(dp + "predictor.layers.0.bias", 128);
        dp_slope_ = f(dp + "predictor.activation.weight", 1)[0];
        dp_w1_ = f(dp + "predictor.layers.1.weight", 128);
        dp_b1_ = f(dp + "predictor.layers.1.bias", 1)[0];

        // the text encoder
        const std::string te = "text_encoder.tts.ttl.";
        te_embed_ = f(te + "text_encoder.text_embedder.char_embedder.weight", vocab_ * 256);
        const size_t te_dil[] = {1, 1, 2, 2, 4, 4};
        for (size_t i = 0; i < 6; ++i) te_convs_.push_back(convnext(te + "text_encoder.convnext.convnext." + std::to_string(i), 256, 5, te_dil[i], false, false));
        for (size_t i = 0; i < 4; ++i) te_layers_.push_back(rel_layer(te + "text_encoder.attn_encoder.", i, 256, 1024));
        te_style_key_ = f(te + "style_encoder.style_token_layer.style_key", 50 * 256);
        te_att1_ = cross(te + "speech_prompted_text_encoder.attention1", 256, 256, 256, 256, 2);
        te_att2_ = cross(te + "speech_prompted_text_encoder.attention2", 256, 256, 256, 256, 2);
        te_nw_ = f(te + "speech_prompted_text_encoder.norm.norm.weight", 256);
        te_nb_ = f(te + "speech_prompted_text_encoder.norm.norm.bias", 256);

        // the vector field
        const std::string ve = "vector_estimator.vector_estimator.";
        const std::string vf = ve + "tts.ttl.vector_field.";
        ve_text_token_ = f(ve + "tts.ttl.uncond_masker.text_special_token", 256);
        ve_style_key_ = f(ve + "Expand_output_0", 50 * 256);
        ve_key_token_ = f(ve + "tts.ttl.uncond_masker.style_key_special_token", 50 * 256);
        ve_value_token_ = f(ve + "tts.ttl.uncond_masker.style_value_special_token", 50 * 256);
        proj_in_ = pack(f(vf + "proj_in.net.weight", 512 * 144), {}, 512, 144, 1, {0});
        proj_out_ = pack(f(vf + "proj_out.net.weight", 144 * 512), {}, 144, 512, 1, {0});
        theta_ = f(vf + "main_blocks.3.attn.theta", 32);
        t0w_ = f(vf + "time_encoder.mlp.0.linear.weight", 256 * 64);
        t0b_ = f(vf + "time_encoder.mlp.0.linear.bias", 256);
        t2w_ = f(vf + "time_encoder.mlp.2.linear.weight", 64 * 256);
        t2b_ = f(vf + "time_encoder.mlp.2.linear.bias", 64);
        for (int group = 0; group < 4; ++group) {
            const int base = group * 6;
            const auto blk = [&](int i) { return vf + "main_blocks." + std::to_string(base + i); };
            Block c0;
            for (const size_t d : {1, 2, 4, 8}) c0.convs.push_back(convnext(blk(0) + ".convnext." + std::to_string(c0.convs.size()), 512, 5, d, false, false));
            blocks_.push_back(std::move(c0));
            Block t;
            t.kind = 1;
            t.time_w = f(blk(1) + ".linear.linear.weight", 64 * 512);
            t.time_b = f(blk(1) + ".linear.linear.bias", 512);
            blocks_.push_back(std::move(t));
            Block c2;
            c2.convs.push_back(convnext(blk(2) + ".convnext.0", 512, 5, 1, false, false));
            blocks_.push_back(std::move(c2));
            Block a;
            a.kind = 2;
            a.attn = cross(blk(3) + ".attn", 512, 256, 256, 512, 8);
            a.nw = f(blk(3) + ".norm.norm.weight", 512);
            a.nb = f(blk(3) + ".norm.norm.bias", 512);
            blocks_.push_back(std::move(a));
            Block c4;
            c4.convs.push_back(convnext(blk(4) + ".convnext.0", 512, 5, 1, false, false));
            blocks_.push_back(std::move(c4));
            Block s;
            s.kind = 3;
            s.attn = cross(blk(5) + ".attention", 512, 256, 256, 256, 2);
            s.nw = f(blk(5) + ".norm.norm.weight", 512);
            s.nb = f(blk(5) + ".norm.norm.bias", 512);
            blocks_.push_back(std::move(s));
        }
        Block last;
        for (size_t i = 0; i < 4; ++i) last.convs.push_back(convnext(vf + "last_convnext.convnext." + std::to_string(i), 512, 5, 1, false, false));
        blocks_.push_back(std::move(last));

        // the vocoder
        const std::string vo = "vocoder.tts.";
        scale_ = f(vo + "ttl.normalizer.scale", 1)[0];
        latent_mean_ = f(vo + "ae.latent_mean", 24);
        latent_std_ = f(vo + "ae.latent_std", 24);
        embed_ = pack(f(vo + "ae.decoder.embed.net.weight", 512 * 24 * 7), f(vo + "ae.decoder.embed.net.bias", 512), 512, 24, 7, {-6, -5, -4, -3, -2, -1, 0});
        const size_t voc_dil[] = {1, 2, 4, 1, 2, 4, 1, 1, 1, 1};
        for (size_t i = 0; i < 10; ++i) voc_convs_.push_back(convnext(vo + "ae.decoder.convnext." + std::to_string(i), 512, 7, voc_dil[i], true, true));
        {
            const std::vector<float> w = f(vo + "ae.decoder.final_norm.norm.weight", 512), b = f(vo + "ae.decoder.final_norm.norm.bias", 512),
                                     mean = f(vo + "ae.decoder.final_norm.norm.running_mean", 512), var = f(vo + "ae.decoder.final_norm.norm.running_var", 512);
            bn_scale_.resize(512);
            bn_bias_.resize(512);
            for (size_t c = 0; c < 512; ++c) {
                bn_scale_[c] = w[c] / std::sqrt(var[c] + 1.0e-5f);
                bn_bias_[c] = b[c] - mean[c] * bn_scale_[c];
            }
        }
        head1_ = pack(f(vo + "ae.decoder.head.layer1.net.weight", 2048 * 512 * 3), f(vo + "ae.decoder.head.layer1.net.bias", 2048), 2048, 512, 3, {-2, -1, 0});
        head_slope_ = f(vo + "ae.decoder.head.act.weight", 1)[0];
        head2_ = pack(f(vo + "ae.decoder.head.layer2.weight", 512 * 2048), {}, 512, 2048, 1, {0});

        info_.model = "supertonic";
        info_.sample_rate = sample_rate_;
        info_.flags = kPresets | kSpeed | kLanguage;
        info_.default_steps = 8;
        info_.max_steps = 128;
        for (const char* v : kVoices)
            if (g.has_file(std::string("voice_styles/") + v + ".json")) info_.voices += (info_.voices.empty() ? "" : "\n") + std::string(v);
        for (const char* c : kLanguages)
            if (std::strcmp(c, "na") != 0) info_.languages += (info_.languages.empty() ? "" : "\n") + std::string(c);
        info_.default_voice = "M1";
        if (timing()) std::fprintf(stderr, "  timing supertonic: loaded in %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const Plan& p = plan(r);
        size_t n = r.on_audio ? Output::pauses_bound(p.chunks.size(), sample_rate_) : 0;
        for (const Chunk& c : p.chunks) n += c.samples;
        return n;
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        // live, a chunk's duration is predicted when it is its turn
        Plan p = plan(r, !r.on_audio);
        const auto t0 = Clock::now();
        const Style& style = load_style(p.voice);
        Output out(r, sample_rate_, live_rate_);
        if (out.live()) {
            std::vector<double> seconds;
            for (const Chunk& c : p.chunks) seconds.push_back(c.expected);
            out.expect(std::move(seconds), true);
        }
        double t_text = 0, t_flow = 0, t_voc = 0;
        for (size_t ci = 0; ci < p.chunks.size(); ++ci) {
            Chunk& c = p.chunks[ci];
            out.begin(false);
            if (!c.latents) time(c, style, p.speed);
            const size_t T = c.ids.size();
            // the text
            auto t = Clock::now();
            std::vector<float> text = text_encoder(c.ids, style);
            t_text += since(t);
            // the flow, from numpy's normal over mt19937(seed) in [channel][frame] order
            t = Clock::now();
            const size_t L = c.latents, Cl = latent_dim_ * compress_;
            std::vector<float> x(Cl * L);
            NumpyNormal rng(p.seed);
            for (float& v : x) v = rng.next();
            Memory mem = memory(text, T, style);
            for (int step = 0; step < p.steps; ++step) {
                if (progress && !progress("step", static_cast<int>(ci) * p.steps + step, static_cast<int>(p.chunks.size()) * p.steps)) throw Cancelled();
                flow_step(x, L, mem, step, p.steps);
            }
            t_flow += since(t);
            // the vocoder, the speech cut to its duration
            t = Clock::now();
            if (progress && !progress("decode", static_cast<int>(ci), static_cast<int>(p.chunks.size()))) throw Cancelled();
            std::vector<float> wav = vocoder(x, L);
            t_voc += since(t);
            wav.resize(std::min(wav.size(), c.samples));
            for (const float s : wav)
                if (!std::isfinite(s)) throw std::runtime_error("Supertonic produced non-finite audio");
            out.add(wav);
            out.end(kPauses.after(c.after));
            if (const char* dir = std::getenv("STRIXFLOW_SUPERTONIC_DUMP"); dir && *dir) {
                const std::string name = std::string(dir) + "/latents_" + std::to_string(ci) + ".f32";
                if (FILE* fp = std::fopen(name.c_str(), "wb")) {
                    std::fwrite(x.data(), 4, x.size(), fp);
                    std::fclose(fp);
                }
            }
        }
        if (timing())
            std::fprintf(stderr, "  timing supertonic: %zu chunks, %.2f s of speech in %.2f s (text %.3f, flow %.3f, vocoder %.3f)\n", p.chunks.size(),
                         static_cast<double>(out.size()) / sample_rate_, since(t0), t_text, t_flow, t_voc);
        return out.take();
    }

private:
    static constexpr Pauses kPauses{0.42, 0.3, 0.45};
    static constexpr double kFirst = 60;             // live: about the most code points of the first chunk, 4 s of speech

    // Live: the least code points of a chunk. Far from its own pace the model leaves words out of a short one or says them
    // twice (at speed 2, words wrong of 252: 134 a sentence at a time, 60 with 250 code points, 70 as a whole clip)
    static double least_of(float speed) { return speed > 1.4f ? 250 : speed > 1.25f ? 60 : speed < 0.68f ? 120 : 20; }

    struct Chunk {
        std::vector<int32_t> ids;
        text_chunking::Break after = text_chunking::Break::End;
        double expected = 0;                         // seconds, from the text alone
        float seconds = 0.f;                         // the model's; 0 with the two below until time()
        size_t samples = 0, latents = 0;
    };
    struct Plan {
        std::string key, voice;
        float speed = 1.05f;
        uint32_t seed = 0;
        int steps = 8;
        std::vector<Chunk> chunks;
    };
    struct Style {
        std::vector<float> ttl, dp;                   // [50][256], [128]
    };
    // The vector field's memories, constant over the steps: per text block the keys (RoPE applied) and values of the
    // conditional (the text) and unconditional (the special token) rows; per style block those of the voice and of the
    // special tokens (tanh keys)
    struct Memory {
        size_t T = 0;
        std::vector<std::vector<float>> tk[2], tv[2], sk[2], sv[2];
    };

    // numpy's legacy normal (polar Box-Muller) over mt19937 (audio.cpp's NumpyMt19937Normal)
    class NumpyNormal {
    public:
        explicit NumpyNormal(uint32_t seed) : rng_(seed) {}
        float next() {
            if (has_) {
                has_ = false;
                return static_cast<float>(cached_);
            }
            double x = 0, y = 0, r = 0;
            do {
                x = 2.0 * uniform() - 1.0;
                y = 2.0 * uniform() - 1.0;
                r = x * x + y * y;
            } while (r >= 1.0 || r == 0.0);
            const double s = std::sqrt(-2.0 * std::log(r) / r);
            cached_ = x * s;
            has_ = true;
            return static_cast<float>(y * s);
        }

    private:
        double uniform() {
            const uint32_t a = rng_() >> 5U, b = rng_() >> 6U;
            return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) / 9007199254740992.0;
        }
        std::mt19937 rng_;
        bool has_ = false;
        double cached_ = 0;
    };

    // ---- weights
    std::vector<float> f(const std::string& n) const { return g_->floats("weights/" + n); }
    std::vector<float> f(const std::string& n, size_t count) const { return g_->floats("weights/" + n, count); }

    ConvNext convnext(const std::string& p, size_t C, size_t k, size_t dil, bool causal, bool net) {
        ConvNext c;
        c.k = k;
        c.dil = dil;
        c.causal = causal;
        const std::string dw = net ? ".dwconv.net." : ".dwconv.";
        c.dw = f(p + dw + "weight", C * k);
        c.dwb = f(p + dw + "bias", C);
        c.nw = f(p + ".norm.norm.weight", C);
        c.nb = f(p + ".norm.norm.bias", C);
        c.gamma = f(p + ".gamma", C);
        c.pw1 = pack(f(p + ".pwconv1.weight", 4 * C * C), f(p + ".pwconv1.bias", 4 * C), 4 * C, C, 1, {0});
        c.pw2 = pack(f(p + ".pwconv2.weight", 4 * C * C), f(p + ".pwconv2.bias", C), C, 4 * C, 1, {0});
        return c;
    }

    RelAttention rel_layer(const std::string& p, size_t i, size_t C, size_t F) {
        const std::string a = p + "attn_layers." + std::to_string(i) + ".", n = std::to_string(i);
        RelAttention r;
        r.q = pack(f(a + "conv_q.weight", C * C), f(a + "conv_q.bias", C), C, C, 1, {0});
        r.k = pack(f(a + "conv_k.weight", C * C), f(a + "conv_k.bias", C), C, C, 1, {0});
        r.v = pack(f(a + "conv_v.weight", C * C), f(a + "conv_v.bias", C), C, C, 1, {0});
        r.o = pack(f(a + "conv_o.weight", C * C), f(a + "conv_o.bias", C), C, C, 1, {0});
        r.rk = f(a + "emb_rel_k");
        r.rv = f(a + "emb_rel_v");
        r.n1w = f(p + "norm_layers_1." + n + ".norm.weight", C);
        r.n1b = f(p + "norm_layers_1." + n + ".norm.bias", C);
        r.n2w = f(p + "norm_layers_2." + n + ".norm.weight", C);
        r.n2b = f(p + "norm_layers_2." + n + ".norm.bias", C);
        r.f1 = pack(f(p + "ffn_layers." + n + ".conv_1.weight", F * C), f(p + "ffn_layers." + n + ".conv_1.bias", F), F, C, 1, {0});
        r.f2 = pack(f(p + "ffn_layers." + n + ".conv_2.weight", C * F), f(p + "ffn_layers." + n + ".conv_2.bias", C), C, F, 1, {0});
        return r;
    }

    // W_query [cq][d], W_key [ck][d], W_value [cv][d], out_fc [d][cq] (stored [in][out])
    Cross cross(const std::string& p, size_t cq, size_t ck, size_t cv, size_t d, size_t heads) {
        Cross c;
        c.heads = heads;
        c.q = pack_t(f(p + ".W_query.linear.weight", cq * d), f(p + ".W_query.linear.bias", d), d, cq);
        c.k = pack_t(f(p + ".W_key.linear.weight", ck * d), f(p + ".W_key.linear.bias", d), d, ck);
        c.v = pack_t(f(p + ".W_value.linear.weight", cv * d), f(p + ".W_value.linear.bias", d), d, cv);
        c.o = pack_t(f(p + ".out_fc.linear.weight", d * cq), f(p + ".out_fc.linear.bias", cq), cq, d);
        return c;
    }

    const Style& load_style(const std::string& voice) {
        auto it = styles_.find(voice);
        if (it != styles_.end()) return it->second;
        const json root = json::parse(text_of(*g_, "voice_styles/" + voice + ".json"));
        Style s;
        const auto flatten = [](const json& v, std::vector<float>& out, const auto& self) -> void {
            if (v.is_number()) {
                out.push_back(v.get<float>());
                return;
            }
            for (const json& c : v) self(c, out, self);
        };
        flatten(root.at("style_ttl").at("data"), s.ttl, flatten);
        flatten(root.at("style_dp").at("data"), s.dp, flatten);
        if (s.ttl.size() != 50 * 256 || s.dp.size() != 128) throw std::runtime_error("Supertonic: the voice " + voice + "'s style is not the model's shape");
        return styles_.emplace(voice, std::move(s)).first->second;
    }

    // ---- the request

    // The chunk's duration: its samples and its latent frames
    void time(Chunk& c, const Style& style, float speed) {
        c.seconds = duration(c.ids, style) / speed;
        if (!(c.seconds > 0.f) || !std::isfinite(c.seconds) || c.seconds > 600.f) throw std::runtime_error("Supertonic's duration predictor returned an invalid duration");
        const int64_t wav = static_cast<int64_t>(c.seconds * static_cast<float>(sample_rate_));
        const int64_t chunk = static_cast<int64_t>(base_chunk_ * compress_);
        c.latents = static_cast<size_t>(std::max<int64_t>(1, (wav + chunk - 1) / chunk));
        c.samples = static_cast<size_t>(c.seconds * static_cast<float>(sample_rate_));
    }

    // The request's chunks, kept for the next call with the same text and voice; timed: with their durations
    const Plan& plan(const Request& r, bool timed = true) {
        if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::invalid_argument("Supertonic requires text");
        if (!r.voice_audio.empty()) throw std::invalid_argument("Supertonic speaks in its preset voices only (no cloning)");
        if (!r.instruction.empty()) throw std::invalid_argument("Supertonic takes no instruction (write <laugh>, <breath> or <sigh> in the text)");
        std::string voice = r.voice.empty() ? std::string("M1") : r.voice;
        for (char& c : voice) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (!g_->has_file("voice_styles/" + voice + ".json"))
            throw std::invalid_argument("Supertonic has no voice named " + r.voice + " (voices: M1 to M5, F1 to F5)");
        const std::string language = language_code(r.language);
        const float speed = r.speed > 0.f ? r.speed : 1.05f;
        if (!(speed >= 0.25f && speed <= 4.0f)) throw std::invalid_argument("Supertonic's speed must be between 0.25 and 4");
        const int steps = r.steps > 0 ? r.steps : 8;
        if (steps > info_.max_steps) throw std::invalid_argument("Supertonic's steps are 1 to 128");
        const uint32_t seed = static_cast<uint32_t>(r.seed);
        char head[160];
        std::snprintf(head, sizeof(head), "%s|%s|%.9g|%s", voice.c_str(), language.c_str(), static_cast<double>(speed), r.on_audio ? "live|" : "");
        const std::string key = std::string(head) + r.text;
        if (cache_.key != key || cache_.key.empty()) {
            Plan p;
            p.voice = voice;
            p.speed = speed;
            const int64_t budget = language == "ko" || language == "ja" ? 120 : 300;
            constexpr auto mode = text_chunking::Mode::Default;
            const double least = least_of(speed);
            for (const text_chunking::Piece& piece : r.on_audio ? text_chunking::live_pieces(r.text, budget, mode, least > 20 ? 0 : kFirst * speed / 1.05, least)
                                                                : text_chunking::whole_pieces(text_chunking::split_chunks(r.text, budget, mode))) {
                Chunk c;
                c.after = piece.after;
                c.expected = text_chunking::piece_seconds_of(piece.text) * 1.05 / speed;
                for (const char32_t cp : dizione::decode(preprocess(piece.text, language))) {
                    const auto f = indexer_.find(static_cast<uint32_t>(cp));
                    if (f == indexer_.end() || f->second >= static_cast<int32_t>(vocab_)) {
                        char u[16];
                        std::snprintf(u, sizeof(u), "U+%04X", static_cast<unsigned>(cp));
                        throw std::invalid_argument(std::string("Supertonic cannot read the character ") + u + " of the text");
                    }
                    c.ids.push_back(f->second);
                }
                p.chunks.push_back(std::move(c));
            }
            if (p.chunks.empty()) throw std::invalid_argument("Supertonic requires text");
            cache_ = std::move(p);
            cache_.key = key;
        }
        if (timed) {
            const Style& style = load_style(voice);
            for (Chunk& c : cache_.chunks)
                if (!c.latents) time(c, style, speed);
        }
        cache_.seed = seed;
        cache_.steps = steps;
        return cache_;
    }

    // ---- layers

    // y [rows][g.n] = the conv of x (row stride ldx; the rows a tap reads around it readable)
    void gemm(const G& g, const float* x, size_t ldx, size_t rows, float* y, size_t ldy) {
        ops::Conv c{};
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
        ops::run(pool_, isa_, {c});
    }

    // the linear's outputs [rows][g.out] (packed rows)
    std::vector<float> linear(const G& g, const float* x, size_t ldx, size_t rows) {
        std::vector<float> y(rows * g.n);
        gemm(g, x, ldx, rows, y.data(), g.n);
        if (g.n != g.out) {
            for (size_t m = 0; m < rows; ++m) std::memmove(y.data() + m * g.out, y.data() + m * g.n, g.out * 4);
            y.resize(rows * g.out);
        }
        return y;
    }

    static void layer_norm(float* x, size_t n, const float* w, const float* b) {
        double mean = 0;
        for (size_t i = 0; i < n; ++i) mean += x[i];
        mean /= static_cast<double>(n);
        double var = 0;
        for (size_t i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
        var /= static_cast<double>(n);
        const float m = static_cast<float>(mean), s = 1.0f / std::sqrt(static_cast<float>(var) + kLnEps);
        for (size_t i = 0; i < n; ++i) x[i] = (x[i] - m) * s * w[i] + b[i];
    }

    void norm_rows(float* x, size_t rows, size_t C, const std::vector<float>& w, const std::vector<float>& b) {
        pool_.run(rows, [&](size_t t) { layer_norm(x + t * C, C, w.data(), b.data()); });
    }

    static float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }

    // ConvNeXt blocks over `seqs` sequences of T rows each, x [seqs T][C] in place
    void run_convnext(const ConvNext& c, std::vector<float>& x, size_t T, size_t seqs, size_t C) {
        const size_t rows = T * seqs;
        const int64_t left = c.causal ? static_cast<int64_t>(c.dil * (c.k - 1)) : static_cast<int64_t>(c.dil * (c.k / 2));
        std::vector<float> y(rows * C);
        pool_.run(rows, [&](size_t m) {
            const size_t s = m / T;
            const int64_t t = static_cast<int64_t>(m % T);
            const float* base = x.data() + s * T * C;
            float* d = y.data() + m * C;
            for (size_t ch = 0; ch < C; ++ch) d[ch] = c.dwb[ch];
            for (size_t j = 0; j < c.k; ++j) {
                const int64_t at = std::clamp<int64_t>(t + static_cast<int64_t>(j * c.dil) - left, 0, static_cast<int64_t>(T) - 1);
                const float* xr = base + at * C;
                for (size_t ch = 0; ch < C; ++ch) d[ch] += c.dw[ch * c.k + j] * xr[ch];
            }
            layer_norm(d, C, c.nw.data(), c.nb.data());
        });
        std::vector<float> h(rows * c.pw1.n);
        gemm(c.pw1, y.data(), C, rows, h.data(), c.pw1.n);
        pool_.run(rows, [&](size_t m) {
            float* r = h.data() + m * c.pw1.n;
            for (size_t i = 0; i < c.pw1.out; ++i) r[i] = gelu(r[i]);
        });
        gemm(c.pw2, h.data(), c.pw1.n, rows, y.data(), C);
        pool_.run(rows, [&](size_t m) {
            float* xr = x.data() + m * C;
            const float* yr = y.data() + m * C;
            for (size_t ch = 0; ch < C; ++ch) xr[ch] += c.gamma[ch] * yr[ch];
        });
    }

    // A VITS encoder layer (attentions.py's Encoder): relative-position self attention (window 4), LayerNorm, the
    // 1x1 conv FFN with ReLU, LayerNorm
    void run_rel_layer(const RelAttention& l, std::vector<float>& x, size_t T, size_t C, size_t heads) {
        const size_t hd = C / heads;
        std::vector<float> q = linear(l.q, x.data(), C, T), k = linear(l.k, x.data(), C, T), v = linear(l.v, x.data(), C, T);
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (float& e : q) e *= scale;
        std::vector<float> ctx(T * C, 0.f);
        pool_.run(T * heads, [&](size_t job) {
            const size_t i = job / heads, h = job % heads;
            const float* qi = q.data() + i * C + h * hd;
            thread_local std::vector<float> sc;
            sc.assign(T, 0.f);
            float mx = -INFINITY;
            for (size_t j = 0; j < T; ++j) {
                const float* kj = k.data() + j * C + h * hd;
                float s = 0.f;
                for (size_t e = 0; e < hd; ++e) s += qi[e] * kj[e];
                const int64_t o = static_cast<int64_t>(j) - static_cast<int64_t>(i);
                if (o >= -4 && o <= 4) {
                    const float* rk = l.rk.data() + static_cast<size_t>(o + 4) * hd;
                    float r = 0.f;
                    for (size_t e = 0; e < hd; ++e) r += qi[e] * rk[e];
                    s += r;
                }
                sc[j] = s;
                mx = std::max(mx, s);
            }
            double z = 0;
            for (size_t j = 0; j < T; ++j) z += (sc[j] = std::exp(sc[j] - mx));
            const float inv = static_cast<float>(1.0 / z);
            float* o = ctx.data() + i * C + h * hd;
            for (size_t j = 0; j < T; ++j) {
                const float p = sc[j] * inv;
                const float* vj = v.data() + j * C + h * hd;
                for (size_t e = 0; e < hd; ++e) o[e] += p * vj[e];
                const int64_t off = static_cast<int64_t>(j) - static_cast<int64_t>(i);
                if (off >= -4 && off <= 4) {
                    const float* rv = l.rv.data() + static_cast<size_t>(off + 4) * hd;
                    for (size_t e = 0; e < hd; ++e) o[e] += p * rv[e];
                }
            }
        });
        const std::vector<float> a = linear(l.o, ctx.data(), C, T);
        for (size_t i = 0; i < T * C; ++i) x[i] += a[i];
        norm_rows(x.data(), T, C, l.n1w, l.n1b);
        std::vector<float> h = linear(l.f1, x.data(), C, T);
        for (float& e : h) e = std::max(e, 0.f);
        const std::vector<float> y = linear(l.f2, h.data(), l.f1.out, T);
        for (size_t i = 0; i < T * C; ++i) x[i] += y[i];
        norm_rows(x.data(), T, C, l.n2w, l.n2b);
    }

    // Attention of queries q [Tq][d] (projected) to keys k [M][d] and values v [M][d] (projected), scores / 16, into
    // ctx [Tq][d]
    void attend(const float* q, size_t Tq, const float* k, const float* v, size_t M, size_t d, size_t heads, float* ctx) {
        const size_t hd = d / heads;
        pool_.run(Tq * heads, [&](size_t job) {
            const size_t i = job / heads, h = job % heads;
            const float* qi = q + i * d + h * hd;
            thread_local std::vector<float> sc;
            sc.assign(M, 0.f);
            float mx = -INFINITY;
            for (size_t j = 0; j < M; ++j) {
                const float* kj = k + j * d + h * hd;
                float s = 0.f;
                for (size_t e = 0; e < hd; ++e) s += qi[e] * kj[e];
                sc[j] = s * (1.0f / 16.0f);
                mx = std::max(mx, sc[j]);
            }
            double z = 0;
            for (size_t j = 0; j < M; ++j) z += (sc[j] = std::exp(sc[j] - mx));
            const float inv = static_cast<float>(1.0 / z);
            float* o = ctx + i * d + h * hd;
            std::fill(o, o + hd, 0.f);
            for (size_t j = 0; j < M; ++j) {
                const float p = sc[j] * inv;
                const float* vj = v + j * d + h * hd;
                for (size_t e = 0; e < hd; ++e) o[e] += p * vj[e];
            }
        });
    }

    // RoPE of the vector field's text attention: per head of 64, the halves [0, 32) and [32, 64) rotated by
    // (position / length) theta[i]
    void rotate(std::vector<float>& x, size_t T, size_t d) const {
        const size_t heads = d / 64;
        for (size_t t = 0; t < T; ++t) {
            const float rel = static_cast<float>(t) / static_cast<float>(T);
            for (size_t i = 0; i < 32; ++i) {
                const float a = rel * theta_[i], c = std::cos(a), s = std::sin(a);
                for (size_t h = 0; h < heads; ++h) {
                    float* p = x.data() + t * d + h * 64;
                    const float l = p[i], r = p[32 + i];
                    p[i] = l * c - r * s;
                    p[32 + i] = l * s + r * c;
                }
            }
        }
    }

    // ---- the models

    float duration(const std::vector<int32_t>& ids, const Style& style) {
        const size_t T = ids.size() + 1, C = 64;
        std::vector<float> x(T * C);
        std::copy(dp_token_.begin(), dp_token_.end(), x.begin());
        for (size_t t = 1; t < T; ++t) std::copy_n(dp_embed_.begin() + static_cast<std::ptrdiff_t>(ids[t - 1]) * 64, 64, x.begin() + static_cast<std::ptrdiff_t>(t * C));
        for (const ConvNext& c : dp_convs_) run_convnext(c, x, T, 1, C);
        const std::vector<float> convnext_out = x;
        for (const RelAttention& l : dp_layers_) run_rel_layer(l, x, T, C, 2);
        float joined[192];
        for (size_t o = 0; o < 64; ++o) {
            float s = 0.f;
            for (size_t i = 0; i < 64; ++i) s += dp_proj_[o * 64 + i] * (x[i] + convnext_out[i]);
            joined[o] = s;
        }
        std::copy(style.dp.begin(), style.dp.end(), joined + 64);
        float h[128];
        for (size_t o = 0; o < 128; ++o) {
            float s = 0.f;
            for (size_t i = 0; i < 192; ++i) s += dp_w0_[o * 192 + i] * joined[i];
            s += dp_b0_[o];
            h[o] = s > 0.f ? s : dp_slope_ * s;
        }
        float d = 0.f;
        for (size_t i = 0; i < 128; ++i) d += dp_w1_[i] * h[i];
        return std::exp(d + dp_b1_);
    }

    std::vector<float> text_encoder(const std::vector<int32_t>& ids, const Style& style) {
        const size_t T = ids.size(), C = 256;
        std::vector<float> x(T * C);
        for (size_t t = 0; t < T; ++t) std::copy_n(te_embed_.begin() + static_cast<std::ptrdiff_t>(ids[t]) * 256, 256, x.begin() + static_cast<std::ptrdiff_t>(t * C));
        for (const ConvNext& c : te_convs_) run_convnext(c, x, T, 1, C);
        const std::vector<float> convnext_out = x;
        for (const RelAttention& l : te_layers_) run_rel_layer(l, x, T, C, 4);
        for (size_t i = 0; i < T * C; ++i) x[i] += convnext_out[i];
        // the two attentions to the voice: keys the style tokens, values style_ttl
        const auto attention = [&](const Cross& a, const std::vector<float>& query) {
            const std::vector<float> q = linear(a.q, query.data(), C, T);
            std::vector<float> k = linear(a.k, te_style_key_.data(), 256, 50);
            for (float& e : k) e = std::tanh(e);
            const std::vector<float> v = linear(a.v, style.ttl.data(), 256, 50);
            std::vector<float> ctx(T * a.q.out);
            attend(q.data(), T, k.data(), v.data(), 50, a.q.out, a.heads, ctx.data());
            return linear(a.o, ctx.data(), a.q.out, T);
        };
        const std::vector<float> prompted = x;
        const std::vector<float> a1 = attention(te_att1_, prompted);
        std::vector<float> x1(T * C);
        for (size_t i = 0; i < T * C; ++i) x1[i] = prompted[i] + a1[i];
        const std::vector<float> a2 = attention(te_att2_, x1);
        for (size_t i = 0; i < T * C; ++i) x[i] = prompted[i] + a2[i];
        norm_rows(x.data(), T, C, te_nw_, te_nb_);
        return x;
    }

    Memory memory(const std::vector<float>& text, size_t T, const Style& style) {
        Memory m;
        m.T = T;
        std::vector<float> uncond(T * 256);
        for (size_t t = 0; t < T; ++t) std::copy(ve_text_token_.begin(), ve_text_token_.end(), uncond.begin() + static_cast<std::ptrdiff_t>(t * 256));
        for (const Block& b : blocks_) {
            if (b.kind == 2) {
                for (int s = 0; s < 2; ++s) {
                    const std::vector<float>& src = s == 0 ? text : uncond;
                    std::vector<float> k = linear(b.attn.k, src.data(), 256, T);
                    rotate(k, T, b.attn.k.out);
                    m.tk[s].push_back(std::move(k));
                    m.tv[s].push_back(linear(b.attn.v, src.data(), 256, T));
                }
            } else if (b.kind == 3) {
                for (int s = 0; s < 2; ++s) {
                    std::vector<float> k = linear(b.attn.k, (s == 0 ? ve_style_key_ : ve_key_token_).data(), 256, 50);
                    for (float& e : k) e = std::tanh(e);
                    m.sk[s].push_back(std::move(k));
                    m.sv[s].push_back(linear(b.attn.v, (s == 0 ? style.ttl : ve_value_token_).data(), 256, 50));
                }
            }
        }
        return m;
    }

    // One Euler step of the vector field over the conditional and unconditional rows; x [144][L] in place
    void flow_step(std::vector<float>& x, size_t L, const Memory& mem, int step, int steps) {
        const size_t C = 512, Cl = latent_dim_ * compress_, rows = 2 * L;
        // the time embedding
        float te[64], hidden[256], tvec[64];
        {
            static const float freq[32] = {1.0F, 0.7429639F, 0.55199546F, 0.4101127F, 0.30469894F, 0.22638035F, 0.16819243F, 0.12496091F,
                                           0.092841454F, 0.068977855F, 0.051248062F, 0.038075458F, 0.028288694F, 0.021017481F, 0.015615228F,
                                           0.011601552F, 0.008619536F, 0.006404005F, 0.004757944F, 0.003534982F, 0.002626364F, 0.001951293F,
                                           0.001449740F, 0.001077105F, 0.0008002502F, 0.0005945571F, 0.0004417345F, 0.00032819266F,
                                           0.00024383534F, 0.00018116087F, 0.000134596F, 0.0001F};
            const float ratio = static_cast<float>(step) / static_cast<float>(steps) * 1000.0f;
            for (size_t i = 0; i < 32; ++i) {
                const float a = ratio * freq[i];
                te[i] = std::sin(a);
                te[32 + i] = std::cos(a);
            }
            for (size_t o = 0; o < 256; ++o) {
                float s = 0.f;
                for (size_t i = 0; i < 64; ++i) s += t0w_[o * 64 + i] * te[i];
                s += t0b_[o];
                const float sp = s > 20.f ? s : std::log1p(std::exp(s));
                hidden[o] = s * std::tanh(sp);
            }
            for (size_t o = 0; o < 64; ++o) {
                float s = 0.f;
                for (size_t i = 0; i < 256; ++i) s += t2w_[o * 256 + i] * hidden[i];
                tvec[o] = s + t2b_[o];
            }
        }
        // proj_in of the latents [L][144], twice
        std::vector<float> in(L * Cl);
        for (size_t c = 0; c < Cl; ++c)
            for (size_t t = 0; t < L; ++t) in[t * Cl + c] = x[c * L + t];
        std::vector<float> h(rows * C);
        gemm(proj_in_, in.data(), Cl, L, h.data(), C);
        std::copy_n(h.begin(), L * C, h.begin() + static_cast<std::ptrdiff_t>(L * C));
        size_t ti = 0, si = 0;
        for (const Block& b : blocks_) {
            if (b.kind == 0) {
                for (const ConvNext& c : b.convs) run_convnext(c, h, L, 2, C);
            } else if (b.kind == 1) {
                float cond[512];
                for (size_t o = 0; o < 512; ++o) {
                    float s = 0.f;
                    for (size_t i = 0; i < 64; ++i) s += b.time_w[i * 512 + o] * tvec[i];
                    cond[o] = s + b.time_b[o];
                }
                pool_.run(rows, [&](size_t m) {
                    float* r = h.data() + m * C;
                    for (size_t o = 0; o < C; ++o) r[o] += cond[o];
                });
            } else {
                const size_t d = b.attn.q.out;
                std::vector<float> q = linear(b.attn.q, h.data(), C, rows);
                std::vector<float> ctx(rows * d);
                if (b.kind == 2) {
                    rotate(q, L, d);
                    std::vector<float> q2(q.begin() + static_cast<std::ptrdiff_t>(L * d), q.end());
                    rotate(q2, L, d);
                    std::copy(q2.begin(), q2.end(), q.begin() + static_cast<std::ptrdiff_t>(L * d));
                    for (int s = 0; s < 2; ++s)
                        attend(q.data() + s * L * d, L, mem.tk[s][ti].data(), mem.tv[s][ti].data(), mem.T, d, b.attn.heads, ctx.data() + s * L * d);
                    ++ti;
                } else {
                    for (int s = 0; s < 2; ++s)
                        attend(q.data() + s * L * d, L, mem.sk[s][si].data(), mem.sv[s][si].data(), 50, d, b.attn.heads, ctx.data() + s * L * d);
                    ++si;
                }
                const std::vector<float> o = linear(b.attn.o, ctx.data(), d, rows);
                for (size_t i = 0; i < rows * C; ++i) h[i] += o[i];
                norm_rows(h.data(), rows, C, b.nw, b.nb);
            }
        }
        // proj_out, the guided velocity, the step
        const std::vector<float> v = linear(proj_out_, h.data(), C, rows);
        const float n = static_cast<float>(steps);
        for (size_t t = 0; t < L; ++t)
            for (size_t c = 0; c < Cl; ++c) {
                const float guided = v[t * Cl + c] * 4.0f - v[(L + t) * Cl + c] * 3.0f;
                x[c * L + t] = x[c * L + t] + guided / n;
            }
    }

    std::vector<float> vocoder(const std::vector<float>& latent, size_t L) {
        const size_t F = L * compress_, C = 512, D = latent_dim_;
        // the latents de-normalized: channel d, frame t * 6 + k from latent channel d * 6 + k; 6 edge rows before
        std::vector<float> in((F + 6) * D);
        for (size_t d = 0; d < D; ++d)
            for (size_t t = 0; t < L; ++t)
                for (size_t k = 0; k < compress_; ++k) {
                    const float v = latent[(d * compress_ + k) * L + t] / scale_;
                    in[(6 + t * compress_ + k) * D + d] = v * latent_std_[d] + latent_mean_[d];
                }
        for (size_t r = 0; r < 6; ++r) std::copy_n(in.begin() + static_cast<std::ptrdiff_t>(6 * D), D, in.begin() + static_cast<std::ptrdiff_t>(r * D));
        std::vector<float> x(F * C);
        gemm(embed_, in.data() + 6 * D, D, F, x.data(), C);
        std::vector<float>().swap(in);
        for (const ConvNext& c : voc_convs_) run_convnext(c, x, F, 1, C);
        // BatchNorm, then the head (2 edge rows before its conv of 3)
        std::vector<float> y((F + 2) * C);
        pool_.run(F, [&](size_t t) {
            const float* xr = x.data() + t * C;
            float* yr = y.data() + (t + 2) * C;
            for (size_t c = 0; c < C; ++c) yr[c] = xr[c] * bn_scale_[c] + bn_bias_[c];
        });
        for (size_t r = 0; r < 2; ++r) std::copy_n(y.begin() + static_cast<std::ptrdiff_t>(2 * C), C, y.begin() + static_cast<std::ptrdiff_t>(r * C));
        std::vector<float>().swap(x);
        std::vector<float> hh(F * head1_.n);
        gemm(head1_, y.data() + 2 * C, C, F, hh.data(), head1_.n);
        for (float& e : hh) e = e > 0.f ? e : head_slope_ * e;
        std::vector<float> wav(F * base_chunk_);
        gemm(head2_, hh.data(), head1_.n, F, wav.data(), base_chunk_);
        return wav;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    ops::Isa isa_;
    Info info_;
    int sample_rate_ = 44100;
    size_t base_chunk_ = 512, compress_ = 6, latent_dim_ = 24, vocab_ = 0;
    std::unordered_map<uint32_t, int32_t> indexer_;
    std::map<std::string, Style> styles_;
    Plan cache_;
    LiveRate live_rate_{0.1};
    // the duration predictor
    std::vector<float> dp_embed_, dp_token_, dp_proj_, dp_w0_, dp_b0_, dp_w1_;
    float dp_slope_ = 0.f, dp_b1_ = 0.f;
    std::vector<ConvNext> dp_convs_;
    std::vector<RelAttention> dp_layers_;
    // the text encoder
    std::vector<float> te_embed_, te_style_key_, te_nw_, te_nb_;
    std::vector<ConvNext> te_convs_;
    std::vector<RelAttention> te_layers_;
    Cross te_att1_, te_att2_;
    // the vector field
    std::vector<float> ve_text_token_, ve_style_key_, ve_key_token_, ve_value_token_, theta_, t0w_, t0b_, t2w_, t2b_;
    G proj_in_, proj_out_;
    std::vector<Block> blocks_;
    // the vocoder
    float scale_ = 1.f, head_slope_ = 0.f;
    std::vector<float> latent_mean_, latent_std_, bn_scale_, bn_bias_;
    G embed_, head1_, head2_;
    std::vector<ConvNext> voc_convs_;
};

}  // namespace

bool is_supertonic(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config/tts.json", "config/unicode_indexer.json", "voice_styles/M1.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    for (const char* t : {"weights/duration_predictor.tts.dp.predictor.layers.0.weight", "weights/text_encoder.tts.ttl.text_encoder.text_embedder.char_embedder.weight",
                          "weights/vector_estimator.vector_estimator.tts.ttl.vector_field.proj_in.net.weight", "weights/vocoder.tts.ae.decoder.head.layer2.weight"})
        if (!g.has_tensor(t)) return no(std::string("it has no ") + t);
    for (const std::string& n : g.tensor_names()) {
        const gguf::Tensor& t = g.tensor(n);
        if (t.bytes == 0 || (t.type >= 24 && t.type <= 28)) continue;   // the ONNX graph's int64 constants, not read
        if (t.type != gguf::kF32 && t.type != gguf::kF16 && t.type != gguf::kBF16 && t.type != gguf::kQ8_0)
            return no("its tensor " + n + " is of type " + t.type_name);
    }
    return true;
}

std::unique_ptr<NeuTts> make_supertonic(std::shared_ptr<const gguf::File> g) { return std::make_unique<SupertonicModel>(std::move(g)); }

}  // namespace open_diffusion::speech

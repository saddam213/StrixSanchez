// IBM Granite Speech 5.0 2B (audio.cpp's granite_speech5) from its GGUF: a Conformer encoder, a Q-Former projector and
// the Granite 4.0 1B language model that writes the transcript.
//
//   front end   the model's feature extractor: a log-mel of 80 HTK bins from a centred 512-point STFT of 400-sample
//               periodic Hann windows (hop 160, reflect padding), floored at the clip's maximum less 8, / 4 + 1; two
//               frames stacked (160 values at 50 a second, an odd last frame dropped)
//   encoder     transformers' GraniteSpeechCTCEncoder (audio.cpp's encoder.cpp): 16 layers at 1024, each a half-step
//               feed forward (SiLU), attention within blocks of 200 frames with Shaw relative positions (8 heads of
//               128), the convolution module (pointwise to 4096, GLU, a depthwise convolution of 15, batch norm, SiLU,
//               pointwise back), a second half-step feed forward and a LayerNorm; after layer 8 the CTC head's softmax
//               goes back in through out_mid
//   projector   a BLIP-2 Q-Former over windows of 15 encoder rows (the last padded with zero rows, which take part):
//               3 learned queries a window, 2 layers of self attention, cross attention to the window and a GELU feed
//               forward (post-LN, eps 1e-12), then a Linear to the language model's width: 10 rows a second
//   prompt      "USER: {hint}<|audio|>{instruction}\n ASSISTANT:", the audio token once per projector row (their
//               embeddings replaced by the rows); the hint "The speech is in {Language}. Transcribe it exactly; do not
//               translate. " when the request names a language; the instruction "transcribe the speech with proper
//               punctuation and capitalization.", with keywords (the request's prompt, comma separated) "transcribe
//               the speech to text. Keywords: a, b", for the translate task "translate the speech to English with
//               proper punctuation and capitalization." (and " Keywords: a, b")
//   decoding    Granite's decoder (cpu_decoder.hpp: Qwen3's layer without q / k norms, the embeddings times 12,
//               scores times 1 / 128, residual branches times 0.22, YaRN RoPE), Q8_0 weights kept 8-bit, greedy to
//               <|end_of_text|> or max_tokens (512): the prompt on the CPU, the token steps on the NPU where the
//               library has a program of its shape (npu_lm_set.hpp, README "Token steps on the NPU"), else on the CPU
//   long audio  one pass up to 60 s, longer audio in pieces cut at a pause near it (asr_chunks.hpp), the texts joined
//               with a space (none next to a non-ASCII character). audio.cpp's chunks are a fixed 120 s, where the
//               model leaves sentences out and drops its punctuation (7.9 % WER on the long clips, 1.1 % at 60 s);
//               STRIXFLOW_GRANITE2B_SECONDS: another single pass length (15 to 120), STRIXFLOW_GRANITE2B_CHUNKS=fixed:
//               fixed cuts at it (with 120: audio.cpp's)
//
// The rest runs on the CPU: the encoder is a Conformer of a few thousand rows whose GEMMs gain nothing on the NPU
// (README), and its block attention has the relative term dit_fa has no input for.
#include "asr.hpp"
#include "asr_chunks.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"

#include "audio_frontend.hpp"
#include "cpu_decoder.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "npu_lm_set.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

using cpu_text::avector;

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    const auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
    while (a < b && ws(s[a])) ++a;
    while (b > a && ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// The source languages of the model's hint (audio.cpp's granite_speech5_language_name)
const std::pair<const char*, const char*> kLanguages[] = {{"en", "English"},    {"fr", "French"},   {"de", "German"},
                                                          {"es", "Spanish"},    {"pt", "Portuguese"}, {"ja", "Japanese"}};

struct Norm {
    std::vector<float> w, b;
};

struct Ffn {
    Norm norm;
    PackedLinear up, down;
};

struct CLayer {
    Ffn ff1, ff2;
    Norm attn, conv, post;
    PackedLinear q, kv, out, up, down;
    std::vector<float> rel_t;                     // the Shaw table transposed: [head_dim][2 max_pos + 1]
    std::vector<float> dw, bn_scale, bn_shift;    // [channels][kernel], the batch norm's affine
};

struct QAttention {
    PackedLinear q, k, v, dense;
    Norm norm;
};

struct QLayer {
    QAttention self, cross;
    PackedLinear inter, output;
    Norm out_norm;
};

class Granite2B final : public Engine {
public:
    Granite2B(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, const Options& options)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const json cfg = json::parse(model_text(g, "config.json"));
        const json& e = cfg.at("encoder_config");
        const json& pj = cfg.at("projector_config");
        const json& t = cfg.at("text_config");
        // the encoder
        D_ = e.at("hidden_dim").get<size_t>();
        in_dim_ = e.at("input_dim").get<size_t>();
        H_ = e.at("num_heads").get<size_t>();
        hd_ = e.at("dim_head").get<size_t>();
        ctx_ = e.at("context_size").get<size_t>();
        maxpos_ = e.at("max_pos_emb").get<size_t>();
        kernel_ = e.at("conv_kernel_size").get<size_t>();
        C_ = D_ * e.at("conv_expansion_factor").get<size_t>();
        F_ = D_ * e.at("feedforward_mult").get<size_t>();
        ctc_ = e.at("output_dim").get<size_t>();
        const size_t layers = e.at("num_layers").get<size_t>();
        window_ = cfg.at("window_size").get<size_t>();
        const size_t down = cfg.at("downsample_rate").get<size_t>();
        if (H_ * hd_ != D_ || kernel_ % 2 == 0 || in_dim_ != 160 || ctx_ > maxpos_ || hd_ > 256 || window_ % down != 0 || layers < 2)
            throw std::runtime_error("granite speech: an unsupported encoder configuration");
        queries_ = window_ / down;
        in_ = linear(g, "encoder.input_linear.weight", D_, in_dim_, "encoder.input_linear.bias");
        const auto norm = [&](const std::string& n, size_t d) { return Norm{g.floats(n + ".weight", d), g.floats(n + ".bias", d)}; };
        for (size_t l = 0; l < layers; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            CLayer L;
            const auto ffn = [&](const std::string& n) {
                Ffn f;
                f.norm = norm(p + n + ".pre_norm", D_);
                f.up = linear(g, p + n + ".up_proj.weight", F_, D_, p + n + ".up_proj.bias");
                f.down = linear(g, p + n + ".down_proj.weight", D_, F_, p + n + ".down_proj.bias");
                return f;
            };
            L.ff1 = ffn("ff1");
            L.ff2 = ffn("ff2");
            L.attn = norm(p + "attn.pre_norm", D_);
            L.q = linear(g, p + "attn.to_q.weight", D_, D_);
            L.kv = linear(g, p + "attn.to_kv.weight", 2 * D_, D_);
            L.out = linear(g, p + "attn.to_out.weight", D_, D_, p + "attn.to_out.bias");
            const size_t R = 2 * maxpos_ + 1;
            const std::vector<float> rel = g.floats(p + "attn.rel_pos_emb.weight", R * hd_);
            L.rel_t.resize(hd_ * R);
            for (size_t r = 0; r < R; ++r)
                for (size_t d = 0; d < hd_; ++d) L.rel_t[d * R + r] = rel[r * hd_ + d];
            L.conv = norm(p + "conv.norm", D_);
            L.up = linear(g, p + "conv.up_conv.weight", 2 * C_, D_, p + "conv.up_conv.bias");
            L.down = linear(g, p + "conv.down_conv.weight", D_, C_, p + "conv.down_conv.bias");
            L.dw = g.floats(p + "conv.depth_conv.conv.weight", C_ * kernel_);
            const std::vector<float> gam = g.floats(p + "conv.batch_norm.weight", C_), bet = g.floats(p + "conv.batch_norm.bias", C_);
            const std::vector<float> mean = g.floats(p + "conv.batch_norm.running_mean", C_), var = g.floats(p + "conv.batch_norm.running_var", C_);
            L.bn_scale.resize(C_);
            L.bn_shift.resize(C_);
            for (size_t c = 0; c < C_; ++c) {
                const float inv = gam[c] / std::sqrt(var[c] + 1e-5f);
                L.bn_scale[c] = inv;
                L.bn_shift[c] = bet[c] - mean[c] * inv;
            }
            L.post = norm(p + "post_norm", D_);
            enc_.push_back(std::move(L));
        }
        out_ = linear(g, "encoder.out.weight", ctc_, D_, "encoder.out.bias");
        out_mid_ = linear(g, "encoder.out_mid.weight", D_, ctc_, "encoder.out_mid.bias");
        // the projector
        P_ = pj.at("hidden_size").get<size_t>();
        PH_ = pj.at("num_attention_heads").get<size_t>();
        PF_ = pj.at("intermediate_size").get<size_t>();
        peps_ = pj.value("layer_norm_eps", 1e-12f);
        const size_t qlayers = pj.at("num_hidden_layers").get<size_t>();
        if (P_ != D_ || pj.at("encoder_hidden_size").get<size_t>() != D_ || P_ % PH_ != 0 || pj.value("cross_attention_frequency", 1) != 1 ||
            pj.value("hidden_act", std::string("gelu")) != "gelu")
            throw std::runtime_error("granite speech: an unsupported projector configuration");
        query_ = g.floats("projector.query", queries_ * P_);
        qnorm_ = norm("projector.qformer.layernorm", P_);
        for (size_t l = 0; l < qlayers; ++l) {
            const std::string p = "projector.qformer.encoder.layer." + std::to_string(l) + ".";
            const auto att = [&](const std::string& n) {
                QAttention a;
                a.q = linear(g, p + n + ".attention.query.weight", P_, P_, p + n + ".attention.query.bias");
                a.k = linear(g, p + n + ".attention.key.weight", P_, P_, p + n + ".attention.key.bias");
                a.v = linear(g, p + n + ".attention.value.weight", P_, P_, p + n + ".attention.value.bias");
                a.dense = linear(g, p + n + ".output.dense.weight", P_, P_, p + n + ".output.dense.bias");
                a.norm = norm(p + n + ".output.LayerNorm", P_);
                return a;
            };
            QLayer L;
            L.self = att("attention");
            L.cross = att("crossattention");
            L.inter = linear(g, p + "intermediate_query.dense.weight", PF_, P_, p + "intermediate_query.dense.bias");
            L.output = linear(g, p + "output_query.dense.weight", P_, PF_, p + "output_query.dense.bias");
            L.out_norm = norm(p + "output_query.LayerNorm", P_);
            qf_.push_back(std::move(L));
        }
        // the language model
        cpu_decoder::Dims d;
        d.layers = t.at("num_hidden_layers").get<size_t>();
        d.dim = t.at("hidden_size").get<size_t>();
        d.ffn = t.at("intermediate_size").get<size_t>();
        d.heads = t.at("num_attention_heads").get<size_t>();
        d.kv_heads = t.at("num_key_value_heads").get<size_t>();
        d.head_dim = d.dim / d.heads;
        d.eps = t.value("rms_norm_eps", 1e-5f);
        d.theta = t.value("rope_theta", 10000.0);
        d.attn_scale = t.value("attention_multiplier", 0.f);
        d.residual = t.value("residual_multiplier", 1.f);
        embed_scale_ = t.value("embedding_multiplier", 1.f);
        max_positions_ = t.value("max_position_embeddings", 16384);
        if (t.value("attention_bias", false) || t.value("mlp_bias", false) || t.value("hidden_act", std::string("silu")) != "silu")
            throw std::runtime_error("granite speech: an unsupported text configuration");
        if (t.contains("rope_scaling") && t.at("rope_scaling").is_object()) {
            // YaRN (ggml's rope_yarn, transformers' _compute_yarn_parameters): the low frequencies interpolated by 1 / factor,
            // the high ones kept, a ramp between the pairs whose wavelength beta_fast and beta_slow turns fit the
            // original context; every cos and sin times 0.1 ln(factor) + 1
            const json& rs = t.at("rope_scaling");
            if (rs.value("rope_type", std::string()) != "yarn") throw std::runtime_error("granite speech: an unsupported rope_scaling");
            const double factor = rs.at("factor").get<double>(), orig = rs.value("original_max_position_embeddings", 4096.0);
            const double beta_fast = rs.value("beta_fast", 32.0), beta_slow = rs.value("beta_slow", 1.0);
            const double n = static_cast<double>(d.head_dim);
            const auto corr = [&](double rot) { return n * std::log(orig / (rot * 2.0 * audio::kPi)) / (2.0 * std::log(d.theta)); };
            const float lo = static_cast<float>(std::max(0.0, std::floor(corr(beta_fast))));
            const float hi = static_cast<float>(std::min(n - 1.0, std::ceil(corr(beta_slow))));
            const float freq_scale = static_cast<float>(1.0 / factor);
            d.rope_inv.resize(d.head_dim / 2);
            for (size_t i = 0; i < d.rope_inv.size(); ++i) {
                const float inv = static_cast<float>(std::pow(d.theta, -2.0 * static_cast<double>(i) / n));
                const float y = (static_cast<float>(i) - lo) / std::max(0.001f, hi - lo);
                const float ramp = 1.f - std::min(1.f, std::max(0.f, y));
                d.rope_inv[i] = inv * (freq_scale * (1.f - ramp) + ramp);
            }
            d.rope_mscale = rs.contains("attention_factor") && rs.at("attention_factor").is_number()
                                ? rs.at("attention_factor").get<float>()
                                : 1.f + 0.1f * std::log(static_cast<float>(factor));
        }
        if (d.dim != static_cast<size_t>(g.tensor("projector.linear.weight").shape.at(0)))
            throw std::runtime_error("granite speech: the projector's width is not the language model's");
        proj_ = linear(g, "projector.linear.weight", d.dim, P_, "projector.linear.bias");
        audio_token_ = cfg.at("audio_token_index").get<int32_t>();
        const json gen = json::parse(model_text(g, "generation_config.json"));
        eos_ = gen.value("eos_token_id", t.value("eos_token_id", -1));
        const std::string tj = model_text(g, "tokenizer.json");
        tok_ = make_tokenizer(tj);
        const json tokens = json::parse(tj);
        for (const auto& at : tokens.at("added_tokens"))
            if (at.value("special", false)) {
                special_.insert(at.at("id").get<int32_t>());
                markers_.push_back(at.at("content").get<std::string>());
            }
        if (tok_.id("<|audio|>") != audio_token_ || eos_ < 0) throw std::runtime_error("granite speech: the tokenizer does not have the model's audio token");
        const std::string lp = "language_model.model.";
        lm_ = cpu_decoder::load_qwen3(pool_, g, d, lp + "layers.", lp + "norm.weight", lp + "embed_tokens.weight", "language_model.lm_head.weight", true, true);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        // the language model's token steps on the NPU where the library has a program of its shape (npu_lm_set.hpp):
        // its attention and residual factors go into the program's matrices; the encoder, the projector and the prompt
        // stay on the CPU
        if (!options.cpu && !options.low_memory) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, true, "granitespeech");
        gemms_ = make_cpu_gemms(pool_);
        info_.model = "granitespeech";
        info_.max_tokens = static_cast<int>(kMaxTokens);
        info_.sample_rate = 16000;
        info_.window_seconds = 60;
        info_.flags = kLanguage | kDetect | kPrompt | kTranslate;
        for (const auto& [code, name] : kLanguages) info_.languages += (info_.languages.empty() ? "" : "\n") + std::string(code);
        info_.default_language = "";
        if (const char* dump = std::getenv("STRIXFLOW_ASR_DUMP")) dump_ = dump;
        if (timing())
            std::fprintf(stderr, "  timing granitespeech: loaded in %.2f s (encoder %zu layers at %zu, LM %zu layers at %zu, %.2f GB of LM weights)\n",
                         since(t0), enc_.size(), D_, d.layers, d.dim, lm_.bytes() / 1e9);
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return false; }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        // the language: an ISO code or a name, "" or "auto" for none (the model recognizes it)
        std::string language;
        const std::string want = lower(trim(request.language));
        if (!want.empty() && want != "auto") {
            for (const auto& [code, name] : kLanguages)
                if (want == code || want == lower(name)) language = name;
            if (language.empty()) throw std::invalid_argument("the model has no language '" + request.language + "'");
        }
        // the keywords: the request's prompt split at commas, each trimmed, empty ones dropped
        std::vector<std::string> keywords;
        for (size_t at = 0; at <= request.prompt.size();) {
            size_t comma = request.prompt.find(',', at);
            if (comma == std::string::npos) comma = request.prompt.size();
            const std::string term = trim(request.prompt.substr(at, comma - at));
            if (!term.empty()) keywords.push_back(term);
            at = comma + 1;
        }
        for (const std::string& k : keywords)
            for (const std::string& m : markers_)
                if (!m.empty() && k.find(m) != std::string::npos) throw std::invalid_argument("the prompt holds the model's marker '" + m + "'");
        const std::string content = user_content(language, keywords, request.translate);
        Result result;
        for (const auto& [code, name] : kLanguages)
            if (language == name) result.language = code;
        if (request.translate) result.language = "en";
        if (audio.empty()) return result;
        std::vector<std::pair<size_t, size_t>> pieces = plan(audio);
        pad_last_piece<size_t>(pieces, 1600);
        const size_t chunks = pieces.size();
        for (size_t c = 0; c < chunks; ++c) {
            const auto check = [&]() {
                if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks))) throw Cancelled();
            };
            check();
            const size_t a = pieces[c].first, b = pieces[c].second;
            const std::vector<float> clip(audio.begin() + static_cast<std::ptrdiff_t>(a), audio.begin() + static_cast<std::ptrdiff_t>(b));
            const size_t max_tokens = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens) : kMaxTokens;
            const std::string text = trim(transcribe_chunk(clip, content, max_tokens, result, c, check));
            // audio.cpp's granite_speech5_append_chunk_text: a space between two ASCII characters only
            if (!text.empty()) {
                if (!result.text.empty() && static_cast<unsigned char>(result.text.back()) < 0x80 && static_cast<unsigned char>(text.front()) < 0x80)
                    result.text += ' ';
                result.text += text;
            }
            result.segments.push_back({text, static_cast<double>(a) / 16000, static_cast<double>(b) / 16000});
            ++result.windows;
        }
        return result;
    }

private:
    static constexpr size_t kMaxTokens = 512;
    static constexpr double kSinglePassSeconds = 60.0;
    static constexpr size_t kPrefillRows = 1024;
    static constexpr size_t kCheckTokens = 8;

    std::vector<std::pair<size_t, size_t>> plan(const std::vector<float>& audio) const {
        double seconds = kSinglePassSeconds;
        if (const char* s = std::getenv("STRIXFLOW_GRANITE2B_SECONDS"); s && std::atof(s) >= 15.0) seconds = std::min(120.0, std::atof(s));
        if (fixed_chunks_wanted("STRIXFLOW_GRANITE2B_CHUNKS")) return fixed_chunks<size_t>(audio.size(), static_cast<size_t>(seconds * 16000));
        return pause_pieces(audio, seconds);
    }

    // audio.cpp's prompt.cpp composers: the user's turn
    static std::string user_content(const std::string& language, const std::vector<std::string>& keywords, bool translate) {
        std::string joined;
        for (const std::string& k : keywords) joined += (joined.empty() ? "" : ", ") + k;
        std::string c;
        if (!language.empty()) c = "The speech is in " + language + (translate ? ". " : ". Transcribe it exactly; do not translate. ");
        c += "<|audio|>";
        if (translate) {
            c += "translate the speech to English with proper punctuation and capitalization.";
            if (!joined.empty()) c += " Keywords: " + joined;
        } else if (!joined.empty()) {
            c += "transcribe the speech to text. Keywords: " + joined;
        } else {
            c += "transcribe the speech with proper punctuation and capitalization.";
        }
        return c;
    }

    // ---- the feature extractor: [steps][160]
    std::vector<float> features(const std::vector<float>& x, size_t* steps) {
        constexpr size_t n_fft = 512, win = 400, hop = 160, bins = n_fft / 2 + 1, M = 80;
        if (fb_.empty()) {
            // torchaudio melscale_fbanks(257, 0, 8000, 80, 16000, norm None, htk): [bins][mels]
            const auto mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
            const auto hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
            std::vector<double> f_pts(M + 2);
            const double m0 = mel(0.0), m1 = mel(8000.0);
            for (size_t i = 0; i < M + 2; ++i) f_pts[i] = hz(m0 + (m1 - m0) * static_cast<double>(i) / static_cast<double>(M + 1));
            fb_.assign(bins * M, 0.f);
            for (size_t k = 0; k < bins; ++k) {
                const double f = 8000.0 * static_cast<double>(k) / static_cast<double>(bins - 1);
                for (size_t m = 0; m < M; ++m) {
                    const double down = (f - f_pts[m]) / (f_pts[m + 1] - f_pts[m]), up = (f_pts[m + 2] - f) / (f_pts[m + 2] - f_pts[m + 1]);
                    fb_[k * M + m] = static_cast<float>(std::max(0.0, std::min(down, up)));
                }
            }
            hann_.assign(n_fft, 0.0);
            for (size_t i = 0; i < win; ++i) hann_[(n_fft - win) / 2 + i] = 0.5 - 0.5 * std::cos(2.0 * audio::kPi * static_cast<double>(i) / static_cast<double>(win));
        }
        const size_t n = x.size(), frames = n / hop + 1, T = frames / 2;
        *steps = T;
        if (T == 0 || n <= n_fft / 2) {
            *steps = 0;
            return {};
        }
        const size_t pad = n_fft / 2;
        std::vector<double> padded(n + 2 * pad);
        for (size_t i = 0; i < padded.size(); ++i) {
            ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
            if (s < 0) s = -s;
            if (s >= static_cast<ptrdiff_t>(n)) s = 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
            padded[i] = x[static_cast<size_t>(std::max<ptrdiff_t>(0, std::min<ptrdiff_t>(s, static_cast<ptrdiff_t>(n) - 1)))];
        }
        std::vector<float> logmel(frames * M), mx(frames, -1e30f);
        pool_.run(frames, [&](size_t f) {
            std::vector<std::complex<double>> a(n_fft);
            for (size_t i = 0; i < n_fft; ++i) a[i] = padded[f * hop + i] * hann_[i];
            audio::fft(a);
            float p[bins];
            for (size_t k = 0; k < bins; ++k) p[k] = static_cast<float>(std::norm(a[k]));
            for (size_t m = 0; m < M; ++m) {
                float s = 0.f;
                for (size_t k = 0; k < bins; ++k) s += p[k] * fb_[k * M + m];
                const float v = std::log10(std::max(s, 1e-10f));
                logmel[f * M + m] = v;
                mx[f] = std::max(mx[f], v);
            }
        });
        // the floor is the maximum over every frame, an odd last one included
        const float top = *std::max_element(mx.begin(), mx.end()) - 8.f;
        std::vector<float> out(T * 2 * M);
        for (size_t f = 0; f < 2 * T; ++f)
            for (size_t m = 0; m < M; ++m) out[(f / 2) * 2 * M + (f % 2) * M + m] = std::max(logmel[f * M + m], top) / 4.f + 1.f;
        return out;
    }

    // y = x L^T + b for rows of x (fp32 [rows][in], stride ldx_in): bf16 inputs, the GEMM, the bias in fp32
    void lin(const PackedLinear& L, const float* x, size_t rows, size_t in, float* y, size_t ldy, size_t stride = 0) {
        if (stride == 0) stride = in;
        const size_t ldx = in + 32;
        xb_.resize(std::max(xb_.size(), rows * ldx));
        pool_.run(rows, [&](size_t t) { cpu_text::bf16_row(isa_, x + t * stride, nullptr, 1.f, xb_.data() + t * ldx, in); });
        gemms_->run("", L.L, rows, xb_.data(), ldx, y, ldy);
        if (L.L.b) pool_.run(rows, [&](size_t t) {
            float* r = y + t * ldy;
            for (size_t i = 0; i < L.L.out; ++i) r[i] += L.L.b[i];
        });
    }

    void norm(const Norm& n, const float* x, float* y, size_t rows, size_t d, float eps) {
        pool_.run(rows, [&](size_t t) { layer_norm(x + t * d, y + t * d, d, n.w.data(), n.b.data(), eps); });
    }

    // x += 0.5 ff(LN(x))
    void feed_forward(const Ffn& f, float* x, size_t T) {
        avector<float> h(T * D_), u(T * F_), y(T * D_);
        norm(f.norm, x, h.data(), T, D_, 1e-5f);
        lin(f.up, h.data(), T, D_, u.data(), F_);
        pool_.run(T, [&](size_t t) { cpu_text::sigmoid_row(isa_, u.data() + t * F_, F_, true); });
        lin(f.down, u.data(), T, F_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += 0.5f * y[t * D_ + i];
        });
    }

    // x += out(block attention(LN(x))): blocks of ctx_ frames, scores (q k + q r(i - j)) / sqrt(head_dim)
    void attention(const CLayer& L, float* x, size_t T) {
        avector<float> h(T * D_), q(T * D_), kv(T * 2 * D_), core(T * D_), y(T * D_);
        norm(L.attn, x, h.data(), T, D_, 1e-5f);
        lin(L.q, h.data(), T, D_, q.data(), D_);
        lin(L.kv, h.data(), T, D_, kv.data(), 2 * D_);
        const size_t blocks = (T + ctx_ - 1) / ctx_, RT = 2 * maxpos_ + 1;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd_));
        pool_.run(blocks * H_, [&](size_t job) {
            const size_t b = job / H_, hh = job % H_, s = b * ctx_, N = std::min(ctx_, T - s), HD = hd_;
            // the block's keys transposed [head_dim][N], so that a query's scores are one pass over them
            std::vector<float> kt(HD * N), sc(N), ps(N), acc(HD);
            for (size_t j = 0; j < N; ++j) {
                const float* k = kv.data() + (s + j) * 2 * D_ + hh * HD;
                for (size_t d = 0; d < HD; ++d) kt[d * N + j] = k[d];
            }
            float* scp = sc.data();
            float* psp = ps.data();
            float* accp = acc.data();
            for (size_t i = 0; i < N; ++i) {
                const float* qi = q.data() + (s + i) * D_ + hh * HD;
                // ps[m] = q r(i - j) for j = N - 1 - m: the table's entries maxpos + i - (N - 1) + m
                const size_t r0 = maxpos_ + i - (N - 1);
                for (size_t j = 0; j < N; ++j) scp[j] = 0.f, psp[j] = 0.f;
                for (size_t d = 0; d < HD; ++d) {
                    const float qd = qi[d];
                    const float* kr = kt.data() + d * N;
                    const float* rr = L.rel_t.data() + d * RT + r0;
                    for (size_t j = 0; j < N; ++j) scp[j] += qd * kr[j];
                    for (size_t j = 0; j < N; ++j) psp[j] += qd * rr[j];
                }
                float mxv = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < N; ++j) {
                    scp[j] = (scp[j] + psp[N - 1 - j]) * scale;
                    mxv = std::max(mxv, scp[j]);
                }
                double z = 0;
                for (size_t j = 0; j < N; ++j) scp[j] = std::exp(scp[j] - mxv), z += scp[j];
                for (size_t d = 0; d < HD; ++d) accp[d] = 0.f;
                for (size_t j = 0; j < N; ++j) {
                    const float w = scp[j];
                    const float* v = kv.data() + (s + j) * 2 * D_ + D_ + hh * HD;
                    for (size_t d = 0; d < HD; ++d) accp[d] += w * v[d];
                }
                const float inv = static_cast<float>(1.0 / z);
                float* o = core.data() + (s + i) * D_ + hh * HD;
                for (size_t d = 0; d < HD; ++d) o[d] = accp[d] * inv;
            }
        });
        lin(L.out, core.data(), T, D_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
        });
    }

    // x += down(SiLU(BN(depthwise(GLU(up(LN(x)))))))
    void convolution(const CLayer& L, float* x, size_t T) {
        avector<float> h(T * D_), u(T * 2 * C_), gl(T * C_), cv(T * C_), y(T * D_);
        norm(L.conv, x, h.data(), T, D_, 1e-5f);
        lin(L.up, h.data(), T, D_, u.data(), 2 * C_);
        pool_.run(T, [&](size_t t) {
            const float* a = u.data() + t * 2 * C_;
            float* o = gl.data() + t * C_;
            for (size_t c = 0; c < C_; ++c) o[c] = a[c] * cpu_text::sigmoid(a[C_ + c]);
        });
        const ptrdiff_t half = static_cast<ptrdiff_t>(kernel_ / 2);
        pool_.run(T, [&](size_t t) {
            float* o = cv.data() + t * C_;
            const size_t CC = C_, K = kernel_;
            for (size_t c = 0; c < CC; ++c) o[c] = 0.f;
            for (size_t k = 0; k < K; ++k) {
                const ptrdiff_t src = static_cast<ptrdiff_t>(t + k) - half;
                if (src < 0 || src >= static_cast<ptrdiff_t>(T)) continue;
                const float* in = gl.data() + static_cast<size_t>(src) * CC;
                const float* w = dwt_.data() + (&L - enc_.data()) * CC * K + k * CC;
                for (size_t c = 0; c < CC; ++c) o[c] += w[c] * in[c];
            }
            for (size_t c = 0; c < CC; ++c) o[c] = cpu_text::silu(o[c] * L.bn_scale[c] + L.bn_shift[c]);
        });
        lin(L.down, cv.data(), T, C_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
        });
    }

    // the encoder's last states [T][D] of the stacked features [T][160]; check: called between two layers (it throws to cancel)
    avector<float> encode(const std::vector<float>& feats, size_t T, const std::function<void()>& check) {
        if (dwt_.empty()) {
            // the depthwise kernels tap-major [layer][kernel][channels]
            dwt_.resize(enc_.size() * kernel_ * C_);
            for (size_t l = 0; l < enc_.size(); ++l)
                for (size_t c = 0; c < C_; ++c)
                    for (size_t k = 0; k < kernel_; ++k) dwt_[(l * kernel_ + k) * C_ + c] = enc_[l].dw[c * kernel_ + k];
        }
        avector<float> x(T * D_);
        lin(in_, feats.data(), T, in_dim_, x.data(), D_);
        for (size_t l = 0; l < enc_.size(); ++l) {
            const CLayer& L = enc_[l];
            if (l > 0) check();
            feed_forward(L.ff1, x.data(), T);
            attention(L, x.data(), T);
            convolution(L, x.data(), T);
            feed_forward(L.ff2, x.data(), T);
            norm(L.post, x.data(), x.data(), T, D_, 1e-5f);
            if (l + 1 == enc_.size() / 2) {
                // self-conditioning: x += out_mid(softmax(out(x)))
                const size_t V = out_.L.out;
                avector<float> m(T * V), y(T * D_);
                lin(out_, x.data(), T, D_, m.data(), V);
                pool_.run(T, [&](size_t t) {
                    float* r = m.data() + t * V;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t i = 0; i < ctc_; ++i) mx = std::max(mx, r[i]);
                    double z = 0;
                    for (size_t i = 0; i < ctc_; ++i) z += r[i] = std::exp(r[i] - mx);
                    const float inv = static_cast<float>(1.0 / z);
                    for (size_t i = 0; i < ctc_; ++i) r[i] *= inv;
                    for (size_t i = ctc_; i < V; ++i) r[i] = 0.f;
                });
                lin(out_mid_, m.data(), T, ctc_, y.data(), D_, V);
                pool_.run(T, [&](size_t t) {
                    for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
                });
            }
        }
        return x;
    }

    // BERT's attention block: LN(dense(softmax(q(x) k(ctx)^T / sqrt(head_dim)) v(ctx)) + x); x [W][nq][P], ctx [W][nc][P]
    void qformer_attention(const QAttention& a, avector<float>& x, size_t nq, const float* ctx, size_t nc, size_t W) {
        const size_t P = P_, hd = P / PH_;
        avector<float> q(W * nq * P), k(W * nc * P), v(W * nc * P), core(W * nq * P), y(W * nq * P);
        lin(a.q, x.data(), W * nq, P, q.data(), P);
        lin(a.k, ctx, W * nc, P, k.data(), P);
        lin(a.v, ctx, W * nc, P, v.data(), P);
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        pool_.run(W, [&](size_t w) {
            float sc[64];
            for (size_t h = 0; h < PH_; ++h)
                for (size_t i = 0; i < nq; ++i) {
                    const float* qi = q.data() + (w * nq + i) * P + h * hd;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t j = 0; j < nc; ++j) {
                        const float* kj = k.data() + (w * nc + j) * P + h * hd;
                        float dot = 0.f;
                        for (size_t d = 0; d < hd; ++d) dot += qi[d] * kj[d];
                        sc[j] = dot * scale;
                        mx = std::max(mx, sc[j]);
                    }
                    double z = 0;
                    for (size_t j = 0; j < nc; ++j) sc[j] = std::exp(sc[j] - mx), z += sc[j];
                    float* o = core.data() + (w * nq + i) * P + h * hd;
                    for (size_t d = 0; d < hd; ++d) o[d] = 0.f;
                    for (size_t j = 0; j < nc; ++j) {
                        const float wt = static_cast<float>(sc[j] / z);
                        const float* vj = v.data() + (w * nc + j) * P + h * hd;
                        for (size_t d = 0; d < hd; ++d) o[d] += wt * vj[d];
                    }
                }
        });
        lin(a.dense, core.data(), W * nq, P, y.data(), P);
        pool_.run(W * nq, [&](size_t r) {
            float* yr = y.data() + r * P;
            const float* xr = x.data() + r * P;
            for (size_t i = 0; i < P; ++i) yr[i] += xr[i];
            layer_norm(yr, x.data() + r * P, P, a.norm.w.data(), a.norm.b.data(), peps_);
        });
    }

    // the projector: [3 windows][text width] of the encoder's states [T][D]
    std::vector<float> project(const avector<float>& enc, size_t T, size_t* rows) {
        const size_t W = (T + window_ - 1) / window_, P = P_, nq = queries_;
        if (window_ > 64) throw std::runtime_error("granite speech: the projector's window is too long");
        avector<float> ctx(W * window_ * P, 0.f);
        std::memcpy(ctx.data(), enc.data(), T * P * 4);
        avector<float> x(W * nq * P);
        std::vector<float> qn(nq * P);
        for (size_t i = 0; i < nq; ++i) layer_norm(query_.data() + i * P, qn.data() + i * P, P, qnorm_.w.data(), qnorm_.b.data(), peps_);
        for (size_t w = 0; w < W; ++w) std::memcpy(x.data() + w * nq * P, qn.data(), nq * P * 4);
        avector<float> u(W * nq * PF_), y(W * nq * P);
        for (const QLayer& L : qf_) {
            const avector<float> self = x;
            qformer_attention(L.self, x, nq, self.data(), nq, W);
            qformer_attention(L.cross, x, nq, ctx.data(), window_, W);
            lin(L.inter, x.data(), W * nq, P, u.data(), PF_);
            pool_.run(W * nq, [&](size_t r) {
                float* o = u.data() + r * PF_;
                for (size_t i = 0; i < PF_; ++i) o[i] = gelu(o[i]);
            });
            lin(L.output, u.data(), W * nq, PF_, y.data(), P);
            pool_.run(W * nq, [&](size_t r) {
                float* yr = y.data() + r * P;
                const float* xr = x.data() + r * P;
                for (size_t i = 0; i < P; ++i) yr[i] += xr[i];
                layer_norm(yr, x.data() + r * P, P, L.out_norm.w.data(), L.out_norm.b.data(), peps_);
            });
        }
        const size_t Dm = lm_.d.dim;
        std::vector<float> out(W * nq * Dm);
        lin(proj_, x.data(), W * nq, P, out.data(), Dm);
        *rows = W * nq;
        return out;
    }

    std::string transcribe_chunk(const std::vector<float>& pcm, const std::string& content, size_t max_tokens, Result& result, size_t index,
                                 const std::function<void()>& check) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t T = 0;
        const std::vector<float> feats = features(pcm, &T);
        if (T == 0) return "";
        const double feat_s = since(t0);
        const avector<float> enc = encode(feats, T, check);
        const double enc_s = since(t0) - feat_s;
        size_t audio_rows = 0;
        const std::vector<float> emb = project(enc, T, &audio_rows);
        result.encode_seconds += since(t0);
        if (timing())
            std::fprintf(stderr, "  timing granitespeech: %zu steps -> %zu rows: features %.3f s, encoder %.3f s, projector %.3f s\n", T, audio_rows, feat_s,
                         enc_s, since(t0) - feat_s - enc_s);
        check();
        // the prompt
        const auto t1 = std::chrono::steady_clock::now();
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        std::vector<int32_t> ids;
        std::vector<size_t> audio_at;
        for (const int32_t id : tok_.encode("USER: " + content + "\n ASSISTANT:")) {
            if (id == audio_token_) {
                for (size_t i = 0; i < audio_rows; ++i) {
                    audio_at.push_back(ids.size());
                    ids.push_back(id);
                }
            } else {
                ids.push_back(id);
            }
        }
        if (audio_at.size() != audio_rows) throw std::runtime_error("granite speech: the prompt does not have one audio marker");
        const size_t P = ids.size(), Dm = lm_.d.dim, V = lm_.d.vocab;
        if (P + max_tokens > max_positions_) throw std::runtime_error("granite speech: the prompt and its tokens are over the model's positions");
        std::vector<float> x(P * Dm);
        decoder_->embed(ids.data(), P, x.data());
        for (size_t i = 0; i < audio_rows; ++i) std::memcpy(x.data() + audio_at[i] * Dm, emb.data() + i * Dm, Dm * 4);
        for (float& v : x) v *= embed_scale_;
        cpu_decoder::KvCache cache(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + max_tokens + 1);
        std::vector<float> logits(lm_.head.out);
        for (size_t p = 0; p < P; p += kPrefillRows) {
            if (p > 0) check();
            const size_t n = std::min(kPrefillRows, P - p);
            decoder_->forward(cache, x.data() + p * Dm, n, p + n == P ? logits.data() : nullptr);
        }
        const double prefill_s = since(t1);
        if (!dump_.empty()) dump(index, feats, emb, ids, logits);
        std::vector<int32_t> out;
        for (size_t step = 0; step < max_tokens; ++step) {
            if (step % kCheckTokens == kCheckTokens - 1) check();
            const int32_t tok = cpu_decoder::argmax(logits.data(), V);
            if (tok == eos_) break;
            out.push_back(tok);
            if (step + 1 == max_tokens) break;
            decoder_->embed(&tok, 1, x.data());
            for (size_t i = 0; i < Dm; ++i) x[i] *= embed_scale_;
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        result.decode_seconds += since(t1);
        if (!dump_.empty()) {
            const std::string base = (std::filesystem::u8path(dump_) / ("granitespeech_c" + std::to_string(index))).string();
            if (FILE* f = std::fopen((base + "_out.i32").c_str(), "wb")) {
                std::fwrite(out.data(), 4, out.size(), f);
                std::fclose(f);
            }
        }
        if (timing())
            std::fprintf(stderr, "  timing granitespeech: prompt of %zu rows (%zu audio) prefilled in %.3f s, %zu tokens in %.3f s (%.1f ms a token)\n", P,
                         audio_rows, prefill_s, out.size(), since(t1) - prefill_s, out.empty() ? 0.0 : 1000.0 * (since(t1) - prefill_s) / out.size());
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing granitespeech: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        std::vector<int32_t> kept;
        for (const int32_t id : out)
            if (!special_.count(id)) kept.push_back(id);
        return kept.empty() ? std::string() : tok_.decode(kept);
    }

    // STRIXFLOW_ASR_DUMP: a chunk's stacked features, projector rows, prompt ids and first logits
    void dump(size_t index, const std::vector<float>& feats, const std::vector<float>& emb, const std::vector<int32_t>& ids,
              const std::vector<float>& logits) const {
        const std::string base = (std::filesystem::u8path(dump_) / ("granitespeech_c" + std::to_string(index))).string();
        const auto write = [&](const std::string& n, const void* p, size_t bytes) {
            if (FILE* f = std::fopen((base + n).c_str(), "wb")) {
                std::fwrite(p, 1, bytes, f);
                std::fclose(f);
            }
        };
        write("_feat.f32", feats.data(), feats.size() * 4);
        write("_enc.f32", emb.data(), emb.size() * 4);
        write("_ids.i32", ids.data(), ids.size() * 4);
        write("_logits0.f32", logits.data(), logits.size() * 4);
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Tokenizer tok_;
    Info info_;
    size_t D_ = 0, in_dim_ = 0, H_ = 0, hd_ = 0, ctx_ = 0, maxpos_ = 0, kernel_ = 0, C_ = 0, F_ = 0, ctc_ = 0, window_ = 0, queries_ = 0;
    size_t P_ = 0, PH_ = 0, PF_ = 0, max_positions_ = 16384;
    float peps_ = 1e-12f, embed_scale_ = 1.f;
    int32_t audio_token_ = 0, eos_ = -1;
    std::set<int32_t> special_;
    std::vector<std::string> markers_;
    PackedLinear in_, out_, out_mid_, proj_;
    std::vector<CLayer> enc_;
    std::vector<float> dwt_;
    std::vector<float> query_;
    Norm qnorm_;
    std::vector<QLayer> qf_;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the token steps' model on the NPU (null: they run on the CPU)
    std::unique_ptr<GraniteGemms> gemms_;
    std::vector<float> fb_;
    std::vector<double> hann_;
    avector<uint16_t> xb_;
    std::string dump_;
};

}  // namespace

std::unique_ptr<Engine> make_granite_speech_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore>, const flm_rt::device*,
                                                   const MakeTokenizer& make_tokenizer, const Options& options) {
    return std::make_unique<Granite2B>(std::move(g), make_tokenizer, options);
}

}  // namespace open_diffusion::asr

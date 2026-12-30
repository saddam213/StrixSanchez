// Qwen3-ASR (audio.cpp's qwen3_asr: Qwen3 ASR 0.6B and 1.7B) and its fine-tune Confucius4 R2T2 (audio.cpp's
// confucius4_r2t2, NetEase Youdao's) from their GGUF: an audio encoder and a Qwen3 language model that writes the
// transcript.
//
//   front end   audio.cpp's (frontend_whisper.cpp): the 16 kHz audio's peak brought to 1 when over it and clamped, at
//               least 8000 samples (zeros after), Whisper's log-mel of 128 bins (n_fft 400, hop 160, the last frame
//               dropped, the clip's maximum less 8, (x + 4) / 4)
//   encoder     transformers' Qwen3ASREncoder (qwen3_audio_encoder_runtime.cpp): the mel in chunks of 100 frames (the
//               last padded with zeros to the longest chunk), three 3 x 3 convolutions of stride 2 with GELU (480
//               channels), conv_out to the width, the sinusoidal positions 0 .. 12 of each chunk, the valid rows only,
//               then pre-LN layers (q / k / v / out with biases, attention within windows of 104 rows: 13 a chunk times
//               n_window_infer / 100, GELU MLP), ln_post and the projector (Linear, GELU, Linear) to the text width
//   prompt      "<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>
//               <|im_end|>\n<|im_start|>assistant\n", then "language {Name}<asr_text>" when the language is given; the
//               audio_pad token stands for the encoder's rows (their embeddings replace it)
//   decoding    the Qwen3 decoder (cpu_decoder.hpp, Q8_0 weights kept 8-bit): the prompt on the CPU, the token steps
//               on the NPU where the library has a program of the model's shape (npu_lm_set.hpp: the 1.7B models),
//               else on the CPU; greedy to an end token or max_new_tokens (generation_config.json's, else 512)
//   text        the tokens less the pad, end and special ones; with no language asked "language X<asr_text>text" is
//               split into the language and the text (Qwen3: postprocess.cpp; Confucius: text_postprocess.cpp with its
//               repetition repair and the text cut at a '|')
//   long audio  one pass up to 120 s (the 0.6B: 60 s), longer audio in pieces cut at the quietest 100 ms of the 10 s
//               before that length (qwen_asr's split_audio_into_chunks, its target 5 s early so no piece is longer), the texts joined with a space;
//               a long prompt prefilled in parts of 1024 rows. STRIXFLOW_QWEN3ASR_CHUNKS=fixed: audio.cpp's fixed 30 s
//               chunks; STRIXFLOW_QWEN3ASR_SECONDS: another single pass length
//
// No word times: audio.cpp gives them only through a separate forced aligner model.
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// The models' languages: ISO codes and the names the prompt and the transcript use (Confucius' resolve_language)
const std::pair<const char*, const char*> kLanguages[] = {
    {"zh", "Chinese"},  {"en", "English"},   {"yue", "Cantonese"}, {"ar", "Arabic"},     {"de", "German"},  {"fr", "French"},
    {"es", "Spanish"},  {"pt", "Portuguese"}, {"id", "Indonesian"}, {"it", "Italian"},   {"ko", "Korean"},  {"ru", "Russian"},
    {"th", "Thai"},     {"vi", "Vietnamese"}, {"ja", "Japanese"},   {"tr", "Turkish"},   {"hi", "Hindi"},   {"ms", "Malay"},
    {"nl", "Dutch"},    {"sv", "Swedish"},   {"da", "Danish"},     {"fi", "Finnish"},   {"pl", "Polish"},  {"cs", "Czech"},
    {"fil", "Filipino"}, {"fa", "Persian"},  {"el", "Greek"},      {"ro", "Romanian"},  {"hu", "Hungarian"}, {"mk", "Macedonian"}};

std::string iso_of(const std::string& name) {
    for (const auto& [code, n] : kLanguages)
        if (lower(name) == lower(n)) return code;
    return lower(name);
}

// ---------------------------------------------------------------------------------------------------- text

// UTF-8 code points (an invalid byte as U+FFFD) and back
std::vector<uint32_t> codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        uint32_t cp = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
        bool ok = true;
        for (int k = 1; k < n; ++k) {
            const unsigned char d = static_cast<unsigned char>(s[i + k]);
            if ((d >> 6) != 2) ok = false;
            cp = (cp << 6) | (d & 0x3F);
        }
        if (!ok) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::string utf8(const std::vector<uint32_t>& cps) {
    std::string o;
    for (uint32_t c : cps) {
        if (c < 0x80) o += static_cast<char>(c);
        else if (c < 0x800) o += static_cast<char>(0xC0 | (c >> 6)), o += static_cast<char>(0x80 | (c & 0x3F));
        else if (c < 0x10000)
            o += static_cast<char>(0xE0 | (c >> 12)), o += static_cast<char>(0x80 | ((c >> 6) & 0x3F)), o += static_cast<char>(0x80 | (c & 0x3F));
        else
            o += static_cast<char>(0xF0 | (c >> 18)), o += static_cast<char>(0x80 | ((c >> 12) & 0x3F)),
                o += static_cast<char>(0x80 | ((c >> 6) & 0x3F)), o += static_cast<char>(0x80 | (c & 0x3F));
    }
    return o;
}

// qwen_asr's detect_and_fix_repetitions (Confucius' text_postprocess.cpp): a character repeated more than `threshold`
// times kept once, then a pattern of up to 20 characters repeated `threshold` times or more kept once
std::vector<uint32_t> fix_char_repeats(const std::vector<uint32_t>& s, int threshold) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        size_t count = 1;
        while (i + count < s.size() && s[i + count] == s[i]) ++count;
        if (static_cast<int>(count) > threshold) out.push_back(s[i]);
        else out.insert(out.end(), s.begin() + static_cast<std::ptrdiff_t>(i), s.begin() + static_cast<std::ptrdiff_t>(i + count));
        i += count;
    }
    return out;
}

std::vector<uint32_t> fix_pattern_repeats(const std::vector<uint32_t>& s, int threshold, int max_len) {
    const size_t n = s.size(), min_chars = static_cast<size_t>(threshold) * 2;
    if (n < min_chars) return s;
    std::vector<uint32_t> result;
    size_t i = 0;
    bool exhausted = false;
    while (i + min_chars <= n) {
        bool found = false;
        for (int k = 1; k <= max_len; ++k) {
            const size_t len = static_cast<size_t>(k);
            if (i + len * static_cast<size_t>(threshold) > n) break;
            bool valid = true;
            for (int rep = 1; rep < threshold && valid; ++rep)
                for (size_t e = 0; e < len; ++e)
                    if (s[i + static_cast<size_t>(rep) * len + e] != s[i + e]) {
                        valid = false;
                        break;
                    }
            if (valid) {
                size_t end = i + len * static_cast<size_t>(threshold);
                while (end + len <= n && std::equal(s.begin() + static_cast<std::ptrdiff_t>(end), s.begin() + static_cast<std::ptrdiff_t>(end + len),
                                                    s.begin() + static_cast<std::ptrdiff_t>(i)))
                    end += len;
                result.insert(result.end(), s.begin() + static_cast<std::ptrdiff_t>(i), s.begin() + static_cast<std::ptrdiff_t>(i + len));
                const auto rest = fix_pattern_repeats(std::vector<uint32_t>(s.begin() + static_cast<std::ptrdiff_t>(end), s.end()), threshold, max_len);
                result.insert(result.end(), rest.begin(), rest.end());
                i = n;
                found = true;
                break;
            }
        }
        if (found) {
            exhausted = true;
            break;
        }
        result.push_back(s[i]);
        ++i;
    }
    if (!exhausted && i <= n) result.insert(result.end(), s.begin() + static_cast<std::ptrdiff_t>(std::min(i, n)), s.end());
    return result;
}

std::string fix_repetitions(const std::string& text) {
    return utf8(fix_pattern_repeats(fix_char_repeats(codepoints(text), 20), 20, 20));
}

// A tokenizer.json of Qwen2's byte-level BPE (the one transformers' Qwen2Tokenizer makes) from vocab.json, merges.txt
// and tokenizer_config.json's added tokens: the 0.6B GGUF has no tokenizer.json.
std::string qwen2_tokenizer_json(const gguf::File& g) {
    json vocab = json::parse(model_text(g, "vocab.json"));
    const std::string merges_txt = model_text(g, "merges.txt");
    const json cfg = json::parse(model_text(g, "tokenizer_config.json"));
    json merges = json::array();
    size_t at = 0;
    while (at < merges_txt.size()) {
        size_t end = merges_txt.find('\n', at);
        if (end == std::string::npos) end = merges_txt.size();
        std::string line = merges_txt.substr(at, end - at);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line.rfind("#version", 0) != 0) merges.push_back(line);
        at = end + 1;
    }
    json added = json::array();
    std::vector<std::pair<int64_t, json>> tokens;
    for (const auto& [id, t] : cfg.at("added_tokens_decoder").items())
        tokens.emplace_back(std::stoll(id), json{{"id", std::stoll(id)}, {"content", t.at("content")}, {"single_word", t.value("single_word", false)},
                                                  {"lstrip", t.value("lstrip", false)}, {"rstrip", t.value("rstrip", false)},
                                                  {"normalized", t.value("normalized", false)}, {"special", t.value("special", false)}});
    std::sort(tokens.begin(), tokens.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (auto& [id, t] : tokens) added.push_back(std::move(t));
    const char* split = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    json t = {{"version", "1.0"},
              {"truncation", nullptr},
              {"padding", nullptr},
              {"added_tokens", added},
              {"normalizer", {{"type", "NFC"}}},
              {"pre_tokenizer",
               {{"type", "Sequence"},
                {"pretokenizers",
                 json::array({{{"type", "Split"}, {"pattern", {{"Regex", split}}}, {"behavior", "Isolated"}, {"invert", false}},
                              {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}}})}}},
              {"post_processor", nullptr},
              {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
              {"model",
               {{"type", "BPE"},
                {"dropout", nullptr},
                {"unk_token", nullptr},
                {"continuing_subword_prefix", ""},
                {"end_of_word_suffix", ""},
                {"fuse_unk", false},
                {"byte_fallback", false},
                {"ignore_merges", false},
                {"vocab", std::move(vocab)},
                {"merges", std::move(merges)}}}};
    return t.dump();
}

// ---------------------------------------------------------------------------------------------------- the model

struct ELayer {
    std::vector<float> ln1w, ln1b, ln2w, ln2b;
    cpu_decoder::DLinear qkv, out, fc1, fc2;
};

class Qwen3Asr final : public Engine {
public:
    Qwen3Asr(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, const Options& options, bool confucius)
        : g_(std::move(gp)), confucius_(confucius), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const json root = json::parse(model_text(g, "config.json"));
        const bool legacy = root.contains("thinker_config");
        const json& th = legacy ? root.at("thinker_config") : root;
        const json& a = th.at("audio_config");
        const json& t = th.at("text_config");
        // the encoder
        mels_ = a.at("num_mel_bins").get<size_t>();
        E_ = a.at("d_model").get<size_t>();
        EL_ = a.at("encoder_layers").get<size_t>();
        EH_ = a.at("encoder_attention_heads").get<size_t>();
        EF_ = a.at("encoder_ffn_dim").get<size_t>();
        C_ = a.at("downsample_hidden_size").get<size_t>();
        n_window_ = a.at("n_window").get<size_t>();
        n_window_infer_ = a.at("n_window_infer").get<size_t>();
        out_dim_ = a.at("output_dim").get<size_t>();
        if (a.value("activation_function", std::string("gelu")) != "gelu" || mels_ != 128 || E_ % EH_ != 0 || (E_ / EH_) % 16 != 0 ||
            n_window_infer_ % (2 * n_window_) != 0 || C_ % 16 != 0)
            throw std::runtime_error("qwen3 asr: an unsupported audio encoder configuration");
        freq_ = ((((mels_ + 1) / 2 + 1) / 2 + 1) / 2);
        // the language model
        cpu_decoder::Dims d;
        d.layers = t.at("num_hidden_layers").get<size_t>();
        d.dim = t.at("hidden_size").get<size_t>();
        d.ffn = t.at("intermediate_size").get<size_t>();
        d.heads = t.at("num_attention_heads").get<size_t>();
        d.kv_heads = t.at("num_key_value_heads").get<size_t>();
        d.head_dim = t.value("head_dim", d.dim / d.heads);
        d.eps = t.value("rms_norm_eps", 1e-6f);
        d.theta = t.contains("rope_parameters") ? t.at("rope_parameters").value("rope_theta", 1e6) : t.value("rope_theta", 1e6);
        if (out_dim_ != d.dim || t.value("attention_bias", false)) throw std::runtime_error("qwen3 asr: an unsupported text configuration");
        audio_token_ = th.at("audio_token_id").get<int32_t>();
        const json gen = json::parse(model_text(g, "generation_config.json"));
        max_new_ = gen.value("max_new_tokens", 512);
        const json& eos = gen.at("eos_token_id");
        if (eos.is_array())
            for (const auto& e : eos) eos_.insert(e.get<int32_t>());
        else
            eos_.insert(eos.get<int32_t>());
        pad_ = gen.value("pad_token_id", th.value("pad_token_id", -1));
        if (root.contains("support_languages"))
            for (const auto& l : root.at("support_languages")) supported_.insert(lower(l.get<std::string>()));
        else
            for (const auto& [code, name] : kLanguages) supported_.insert(lower(name));
        // the tokenizer (its own tokenizer.json, else one made from vocab.json and merges.txt)
        const std::string tj = g.has_file("tokenizer.json") ? model_text(g, "tokenizer.json") : qwen2_tokenizer_json(g);
        tok_ = make_tokenizer(tj);
        const json tokens = json::parse(tj);
        for (const auto& at : tokens.at("added_tokens"))
            if (at.value("special", false)) special_.insert(at.at("id").get<int32_t>());
        // the weights: transformers' names (model.audio_tower, model.multi_modal_projector, model.language_model) or
        // the original checkpoint's (thinker.audio_tower with its proj1 / proj2, thinker.model, thinker.lm_head)
        const bool hf = g.has_tensor("model.language_model.norm.weight");
        const std::string at = hf ? "model.audio_tower." : "thinker.audio_tower.";
        conv1w_ = g.floats(at + "conv2d1.weight", C_ * 9);
        conv1b_ = g.floats(at + "conv2d1.bias", C_);
        for (int c = 0; c < 2; ++c) {
            // [out][in][3][3] as [out][(kh 3 + kw) in + in]: an im2col row is the 9 taps' channels in turn
            const std::string n = at + "conv2d" + std::to_string(c + 2) + ".";
            const std::vector<float> w = g.floats(n + "weight", C_ * C_ * 9);
            std::vector<float> p(w.size());
            for (size_t o = 0; o < C_; ++o)
                for (size_t i = 0; i < C_; ++i)
                    for (size_t k = 0; k < 9; ++k) p[o * C_ * 9 + k * C_ + i] = w[(o * C_ + i) * 9 + k];
            conv_[c] = cpu_decoder::make_linear(pool_, p, C_, C_ * 9, g.floats(n + "bias", C_));
        }
        {
            // conv_out [E][C freq] (c-major) as [E][freq C] (the stem's rows are frequency-major)
            const std::vector<float> w = g.floats(at + "conv_out.weight", E_ * C_ * freq_);
            std::vector<float> p(w.size());
            for (size_t o = 0; o < E_; ++o)
                for (size_t c = 0; c < C_; ++c)
                    for (size_t f = 0; f < freq_; ++f) p[o * C_ * freq_ + f * C_ + c] = w[o * C_ * freq_ + c * freq_ + f];
            conv_out_ = cpu_decoder::make_linear(pool_, p, E_, C_ * freq_);
        }
        for (size_t l = 0; l < EL_; ++l) {
            const std::string p = at + "layers." + std::to_string(l) + ".";
            ELayer L;
            L.ln1w = g.floats(p + "self_attn_layer_norm.weight", E_);
            L.ln1b = g.floats(p + "self_attn_layer_norm.bias", E_);
            L.ln2w = g.floats(p + "final_layer_norm.weight", E_);
            L.ln2b = g.floats(p + "final_layer_norm.bias", E_);
            L.qkv = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.q_proj.weight", E_}, {p + "self_attn.k_proj.weight", E_}, {p + "self_attn.v_proj.weight", E_}}, E_, true);
            std::vector<float> b = g.floats(p + "self_attn.q_proj.bias", E_);
            for (const char* n : {"self_attn.k_proj.bias", "self_attn.v_proj.bias"}) {
                const std::vector<float> x = g.floats(p + n, E_);
                b.insert(b.end(), x.begin(), x.end());
            }
            L.qkv.bias = std::move(b);
            L.qkv.fix();
            L.out = cpu_decoder::make_linear(pool_, g, {{p + "self_attn.out_proj.weight", E_}}, E_, true, p + "self_attn.out_proj.bias");
            L.fc1 = cpu_decoder::make_linear(pool_, g, {{p + "fc1.weight", EF_}}, E_, true, p + "fc1.bias");
            L.fc2 = cpu_decoder::make_linear(pool_, g, {{p + "fc2.weight", E_}}, EF_, true, p + "fc2.bias");
            enc_.push_back(std::move(L));
        }
        ln_post_w_ = g.floats(at + "ln_post.weight", E_);
        ln_post_b_ = g.floats(at + "ln_post.bias", E_);
        const std::string p1 = hf ? "model.multi_modal_projector.linear_1." : at + "proj1.";
        const std::string p2 = hf ? "model.multi_modal_projector.linear_2." : at + "proj2.";
        proj1_ = cpu_decoder::make_linear(pool_, g, {{p1 + "weight", E_}}, E_, true, p1 + "bias");
        proj2_ = cpu_decoder::make_linear(pool_, g, {{p2 + "weight", out_dim_}}, E_, true, p2 + "bias");
        // the sinusoidal positions of a chunk's rows (audio.cpp's table)
        const size_t rows = token_count(2 * n_window_);
        pos_.assign(rows * E_, 0.f);
        const double inc = std::log(10000.0) / static_cast<double>(E_ / 2 - 1);
        for (size_t p = 0; p < rows; ++p)
            for (size_t i = 0; i < E_ / 2; ++i) {
                const double s = static_cast<double>(p) * std::exp(-inc * static_cast<double>(i));
                pos_[p * E_ + i] = static_cast<float>(std::sin(s));
                pos_[p * E_ + E_ / 2 + i] = static_cast<float>(std::cos(s));
            }
        const std::string lp = hf ? "model.language_model." : "thinker.model.";
        lm_ = cpu_decoder::load_qwen3(pool_, g, d, lp + "layers.", lp + "norm.weight", lp + "embed_tokens.weight",
                                      hf ? "lm_head.weight" : "thinker.lm_head.weight", true, true);
        // STRIXFLOW_LM_HEAD_Q8=1: a head the GGUF keeps in F16 (the tied embedding) quantized to Q8 (an experiment)
        if (const char* hq = std::getenv("STRIXFLOW_LM_HEAD_Q8"); hq && *hq && std::strcmp(hq, "0") != 0 && !lm_.head.is_q8)
            lm_.head = cpu_decoder::quantize_linear(pool_, g, g.has_tensor(hf ? "lm_head.weight" : "thinker.lm_head.weight") ? (hf ? "lm_head.weight" : "thinker.lm_head.weight") : lp + "embed_tokens.weight",
                                                    lm_.d.vocab, lm_.d.dim);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        if (tok_.id("<|audio_pad|>") != audio_token_ || tok_.id("<asr_text>") < 0)
            throw std::runtime_error("qwen3 asr: the tokenizer does not have the model's audio and text tokens");
        info_.model = confucius_ ? "confucius" : "qwen3asr";
        info_.max_tokens = static_cast<int>(std::max<size_t>(448, std::min<size_t>(max_new_, 32768)));
        info_.sample_rate = 16000;
        info_.window_seconds = 30;
        info_.flags = kLanguage | kDetect | kPrompt;
        for (const auto& [code, name] : kLanguages)
            if (supported_.count(lower(name))) info_.languages += (info_.languages.empty() ? "" : "\n") + std::string(code);
        info_.default_language = "";
        if (const char* dump = std::getenv("STRIXFLOW_ASR_DUMP")) dump_ = dump;
        // the language model's token steps on the NPU where the library has a program of its shape (npu_lm_set.hpp);
        // the prompt stays on the CPU. Not in low memory mode: the NPU holds a second copy of the layers' weights.
        if (!options.cpu && !options.low_memory) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, true, info_.model);
        if (timing())
            std::fprintf(stderr, "  timing qwen3asr: loaded in %.2f s (encoder %zu layers at %zu, LM %zu layers at %zu, %.2f GB of LM weights)\n",
                         since(t0), EL_, E_, d.layers, d.dim, lm_.bytes() / 1e9);
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return false; }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        // the language: an ISO code or a name, "" or "auto" to detect
        std::string language;
        const std::string want = lower(trim(request.language));
        if (!want.empty() && want != "auto") {
            for (const auto& [code, name] : kLanguages)
                if (want == code || want == lower(name)) language = name;
            if (language.empty() || !supported_.count(lower(language)))
                throw std::invalid_argument("the model has no language '" + request.language + "'");
        }
        Result result;
        result.language = language.empty() ? "" : iso_of(language);
        if (audio.empty()) return result;
        // the pieces: one pass up to the single pass length, else pieces cut at a pause near it (or audio.cpp's fixed
        // 30 s chunks with STRIXFLOW_QWEN3ASR_CHUNKS=fixed), the texts joined with a space
        const std::vector<std::pair<size_t, size_t>> pieces = plan(audio);
        const size_t chunks = pieces.size();
        for (size_t c = 0; c < chunks; ++c) {
            if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks))) throw Cancelled();
            const size_t a = pieces[c].first, b = pieces[c].second;
            const std::vector<float> clip(audio.begin() + static_cast<std::ptrdiff_t>(a), audio.begin() + static_cast<std::ptrdiff_t>(b));
            // the token limit: generation_config's for every 30 s of the piece unless the request sets one
            const size_t max_tokens = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens)
                                                             : max_new_ * std::max<size_t>(1, (b - a + 30 * 16000 - 1) / (30 * 16000));
            std::string lang;
            // a cancel is seen between the encoder and the prefill, between prefill blocks and every few tokens
            const auto check = [&]() {
                if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks))) throw Cancelled();
            };
            const std::string text = transcribe_chunk(clip, request.prompt, language, max_tokens, lang, result, c, check);
            if (!lang.empty() && result.language.empty()) result.language = iso_of(lang);
            if (!text.empty()) {
                // no space between the pieces of a language written without spaces (the piece's language, else the
                // request's or the first detected)
                const std::string iso = !lang.empty() ? iso_of(lang) : result.language;
                const bool unspaced = iso == "zh" || iso == "ja" || iso == "th" || iso == "lo" || iso == "my" || iso == "yue";
                if (!result.text.empty() && !unspaced) result.text += ' ';
                result.text += text;
            }
            result.segments.push_back({text, static_cast<double>(a) / 16000, static_cast<double>(b) / 16000});
            ++result.windows;
        }
        return result;
    }

private:
    // The pieces [first, second) of the 16 kHz audio. Audio up to the single pass length is one piece; longer audio is
    // cut at pauses as qwen_asr.inference.utils.split_audio_into_chunks cuts it (asr_chunks.hpp's pause_pieces).
    // STRIXFLOW_QWEN3ASR_SECONDS sets the single pass length, STRIXFLOW_QWEN3ASR_CHUNKS=fixed restores audio.cpp's
    // fixed 30 s chunks (for comparisons).
    std::vector<std::pair<size_t, size_t>> plan(const std::vector<float>& audio) const {
        if (fixed_chunks_wanted("STRIXFLOW_QWEN3ASR_CHUNKS")) return fixed_chunks<size_t>(audio.size(), 30 * 16000);
        double seconds = lm_.d.dim >= 2048 ? kSinglePassSeconds : kSinglePassSecondsSmall;
        if (const char* s = std::getenv("STRIXFLOW_QWEN3ASR_SECONDS"); s && std::atof(s) >= 15.0) seconds = std::atof(s);
        return pause_pieces(audio, seconds);
    }

    // the encoder's rows of a chunk of `frames` mel frames (_get_feat_extract_output_lengths)
    static size_t token_count(size_t frames) {
        const auto conv = [](size_t n) { return (n - 1) / 2 + 1; };
        const size_t leave = frames % 100;
        return (leave ? conv(conv(conv(leave))) : 0) + frames / 100 * 13;
    }

    // y (+)= x W^T + b of an encoder Linear
    void lin(const cpu_decoder::DLinear& L, size_t rows, const uint16_t* x, size_t ldx, float* y, size_t ldy, bool add) {
        cpu_decoder::gemm(pool_, isa_, rows, {{x, ldx, &L, y, ldy, add}});
    }

    // ---- the front end: Whisper's log-mel [mels][frames] (the threads computing the DFT from a table)
    std::vector<float> log_mel(const std::vector<float>& x, size_t* frames) {
        constexpr size_t n_fft = 400, hop = 160, bins = n_fft / 2 + 1;
        if (dft_cos_.empty()) {
            dft_cos_.resize(bins * n_fft);
            dft_sin_.resize(bins * n_fft);
            for (size_t k = 0; k < bins; ++k)
                for (size_t i = 0; i < n_fft; ++i) {
                    const double ang = -2.0 * audio::kPi * static_cast<double>(k * i % n_fft) / static_cast<double>(n_fft);
                    const double w = 0.5 - 0.5 * std::cos(2.0 * audio::kPi * static_cast<double>(i) / static_cast<double>(n_fft));
                    dft_cos_[k * n_fft + i] = std::cos(ang) * w;
                    dft_sin_[k * n_fft + i] = std::sin(ang) * w;
                }
            filters_ = audio::mel_filters(16000, n_fft, mels_);
        }
        const size_t pad = n_fft / 2, n = x.size(), M = mels_;
        std::vector<double> padded(n + 2 * pad);
        for (size_t i = 0; i < padded.size(); ++i) {
            ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
            if (s < 0) s = -s;
            if (s >= static_cast<ptrdiff_t>(n)) s = 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
            padded[i] = x[static_cast<size_t>(s)];
        }
        const size_t F = 1 + (padded.size() - n_fft) / hop, T = F - 1;
        std::vector<float> out(M * T);
        std::vector<float> mx_part(T, -1e30f);
        pool_.run(T, [&](size_t f) {
            double p[bins];
            const double* fr = padded.data() + f * hop;
            for (size_t k = 0; k < bins; ++k) {
                double re = 0, im = 0;
                const double* c = dft_cos_.data() + k * n_fft;
                const double* s = dft_sin_.data() + k * n_fft;
                for (size_t i = 0; i < n_fft; ++i) re += fr[i] * c[i], im += fr[i] * s[i];
                p[k] = static_cast<double>(static_cast<float>(re * re + im * im));
            }
            float mx = -1e30f;
            for (size_t m = 0; m < M; ++m) {
                double s = 0;
                for (size_t k = 0; k < bins; ++k) s += static_cast<double>(filters_[m * bins + k]) * p[k];
                const float v = static_cast<float>(std::log10(std::max(s, 1e-10)));
                out[m * T + f] = v;
                mx = std::max(mx, v);
            }
            mx_part[f] = mx;
        });
        const float mx = *std::max_element(mx_part.begin(), mx_part.end());
        for (float& v : out) v = (std::max(v, mx - 8.f) + 4.f) / 4.f;
        *frames = T;
        return out;
    }

    // ---- the encoder: the audio embeddings [rows][text width] of a chunk's mel [mels][frames]
    std::vector<float> encode(const std::vector<float>& mel, size_t frames) {
        using namespace cpu_text;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t cf = 2 * n_window_, nc = (frames + cf - 1) / cf;
        std::vector<size_t> len(nc), valid(nc);
        size_t chunk_frames = 0, rows = 0, max_tokens = 0;
        for (size_t c = 0; c < nc; ++c) {
            len[c] = std::min(cf, frames - c * cf);
            valid[c] = token_count(len[c]);
            chunk_frames = std::max(chunk_frames, len[c]);
            rows += valid[c];
            max_tokens = std::max(max_tokens, valid[c]);
        }
        // the stem's sizes: frequency 128 -> 64 -> 32 -> 16, time chunk_frames -> ... -> its tokens
        const auto conv = [](size_t n) { return (n - 1) / 2 + 1; };
        const size_t F1 = conv(mels_), F2 = conv(F1), F3 = conv(F2);
        const size_t T1 = conv(chunk_frames), T2 = conv(T1), T3 = conv(T2);
        if (F3 != freq_ || T3 < max_tokens) throw std::runtime_error("qwen3 asr: the stem's sizes");
        const size_t C = C_, D = E_;
        avector<float> x(rows * D);
        // the stem, a few chunks at a time
        {
            const size_t group = 8;
            avector<float> s1, s2, s3;
            avector<uint16_t> col;
            for (size_t c0 = 0, r0 = 0; c0 < nc; c0 += group) {
                const size_t n = std::min(group, nc - c0);
                // conv1 (one input channel) + GELU, fp32: s1 [chunk][F1][T1][C]
                s1.assign(n * F1 * T1 * C, 0.f);
                pool_.run(n * F1, [&](size_t job) {
                    const size_t k = job / F1, f = job % F1, c = c0 + k;
                    for (size_t t = 0; t < T1; ++t) {
                        float* o = s1.data() + ((k * F1 + f) * T1 + t) * C;
                        for (size_t ch = 0; ch < C; ++ch) o[ch] = conv1b_[ch];
                        for (size_t kh = 0; kh < 3; ++kh)
                            for (size_t kw = 0; kw < 3; ++kw) {
                                const ptrdiff_t ff = static_cast<ptrdiff_t>(2 * f + kh) - 1, tt = static_cast<ptrdiff_t>(2 * t + kw) - 1;
                                if (ff < 0 || ff >= static_cast<ptrdiff_t>(mels_) || tt < 0 || tt >= static_cast<ptrdiff_t>(len[c])) continue;
                                const float v = mel[static_cast<size_t>(ff) * frames + c * cf + static_cast<size_t>(tt)];
                                const float* w = conv1w_.data() + kh * 3 + kw;
                                for (size_t ch = 0; ch < C; ++ch) o[ch] += v * w[ch * 9];
                            }
                        for (size_t ch = 0; ch < C; ++ch) o[ch] = gelu(o[ch]);
                    }
                });
                // conv2 and conv3 as GEMMs over im2col rows (the 9 taps' channels), + GELU
                const auto conv_gemm = [&](const avector<float>& in, size_t Fi, size_t Ti, size_t Fo, size_t To,
                                           const cpu_decoder::DLinear& L, avector<float>& out) {
                    const size_t R = n * Fo * To, K = 9 * C;
                    col.assign(R * K, 0);
                    pool_.run(R, [&](size_t r) {
                        const size_t k = r / (Fo * To), f = r / To % Fo, t = r % To;
                        uint16_t* dst = col.data() + r * K;
                        for (size_t kh = 0; kh < 3; ++kh)
                            for (size_t kw = 0; kw < 3; ++kw) {
                                const ptrdiff_t ff = static_cast<ptrdiff_t>(2 * f + kh) - 1, tt = static_cast<ptrdiff_t>(2 * t + kw) - 1;
                                if (ff < 0 || ff >= static_cast<ptrdiff_t>(Fi) || tt < 0 || tt >= static_cast<ptrdiff_t>(Ti)) continue;
                                bf16_row(isa_, in.data() + ((k * Fi + static_cast<size_t>(ff)) * Ti + static_cast<size_t>(tt)) * C, nullptr, 1.f,
                                         dst + (kh * 3 + kw) * C, C);
                            }
                    });
                    out.resize(R * C);
                    cpu_decoder::gemm(pool_, isa_, R, {{col.data(), K, &L, out.data(), C, false}});
                    pool_.run(R, [&](size_t r) {
                        float* o = out.data() + r * C;
                        for (size_t ch = 0; ch < C; ++ch) o[ch] = gelu(o[ch]);
                    });
                };
                conv_gemm(s1, F1, T1, F2, T2, conv_[0], s2);
                conv_gemm(s2, F2, T2, F3, T3, conv_[1], s3);
                // conv_out over each chunk's valid rows (frequency-major: [freq][C]) + the chunk's positions
                size_t nr = 0;
                for (size_t k = 0; k < n; ++k) nr += valid[c0 + k];
                col.assign(nr * F3 * C, 0);
                std::vector<std::pair<size_t, size_t>> at(nr);
                for (size_t k = 0, r = 0; k < n; ++k)
                    for (size_t t = 0; t < valid[c0 + k]; ++t) at[r++] = {k, t};
                pool_.run(nr, [&](size_t r) {
                    const auto [k, t] = at[r];
                    for (size_t f = 0; f < F3; ++f) bf16_row(isa_, s3.data() + ((k * F3 + f) * T3 + t) * C, nullptr, 1.f, col.data() + (r * F3 + f) * C, C);
                });
                lin(conv_out_, nr, col.data(), F3 * C, x.data() + r0 * D, D, false);
                pool_.run(nr, [&](size_t r) {
                    float* o = x.data() + (r0 + r) * D;
                    const float* p = pos_.data() + at[r].second * D;
                    for (size_t e = 0; e < D; ++e) o[e] += p[e];
                });
                r0 += nr;
            }
        }
        const double stem_s = since(t0);
        // the layers: attention within windows of `win` rows
        const size_t win = max_tokens * (n_window_infer_ / cf), hd = D / EH_;
        avector<uint16_t> xb(rows * std::max(D, EF_));
        avector<float> qkv(rows * 3 * D), core(rows * D), h(rows * EF_), tmp(rows * D);
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (size_t li = 0; li < enc_.size(); ++li) {
            const ELayer& L = enc_[li];
            pool_.run(rows, [&](size_t r) {
                layer_norm(x.data() + r * D, tmp.data() + r * D, D, L.ln1w.data(), L.ln1b.data(), 1e-5f);
                bf16_row(isa_, tmp.data() + r * D, nullptr, 1.f, xb.data() + r * D, D);
            });
            lin(L.qkv, rows, xb.data(), D, qkv.data(), 3 * D, false);
            for (size_t w0 = 0; w0 < rows; w0 += win) {
                const size_t n = std::min(win, rows - w0);
                const float* q = qkv.data() + w0 * 3 * D;
                attention(pool_, q, 3 * D, q + D, 3 * D, q + 2 * D, 3 * D, core.data() + w0 * D, D, n, EH_, EH_, hd, scale, false);
            }
            pool_.run(rows, [&](size_t r) { bf16_row(isa_, core.data() + r * D, nullptr, 1.f, xb.data() + r * D, D); });
            lin(L.out, rows, xb.data(), D, x.data(), D, true);
            pool_.run(rows, [&](size_t r) {
                layer_norm(x.data() + r * D, tmp.data() + r * D, D, L.ln2w.data(), L.ln2b.data(), 1e-5f);
                bf16_row(isa_, tmp.data() + r * D, nullptr, 1.f, xb.data() + r * D, D);
            });
            lin(L.fc1, rows, xb.data(), D, h.data(), EF_, false);
            pool_.run(rows, [&](size_t r) {
                float* o = h.data() + r * EF_;
                for (size_t e = 0; e < EF_; ++e) o[e] = gelu(o[e]);
                bf16_row(isa_, o, nullptr, 1.f, xb.data() + r * EF_, EF_);
            });
            lin(L.fc2, rows, xb.data(), EF_, x.data(), D, true);
        }
        // ln_post and the projector
        pool_.run(rows, [&](size_t r) {
            layer_norm(x.data() + r * D, tmp.data() + r * D, D, ln_post_w_.data(), ln_post_b_.data(), 1e-5f);
            bf16_row(isa_, tmp.data() + r * D, nullptr, 1.f, xb.data() + r * D, D);
        });
        lin(proj1_, rows, xb.data(), D, tmp.data(), D, false);
        pool_.run(rows, [&](size_t r) {
            float* o = tmp.data() + r * D;
            for (size_t e = 0; e < D; ++e) o[e] = gelu(o[e]);
            bf16_row(isa_, o, nullptr, 1.f, xb.data() + r * D, D);
        });
        std::vector<float> emb(rows * out_dim_);
        lin(proj2_, rows, xb.data(), D, emb.data(), out_dim_, false);
        if (timing())
            std::fprintf(stderr, "  timing qwen3asr: %zu frames -> %zu rows encoded in %.3f s (stem %.3f s, %zu chunks, windows of %zu)\n", frames,
                         rows, since(t0), stem_s, nc, win);
        return emb;
    }

    std::string transcribe_chunk(std::vector<float> pcm, const std::string& context, const std::string& language, size_t max_tokens,
                                 std::string& lang_out, Result& result, size_t index, const std::function<void()>& check) {
        // the front end: the peak brought to 1 when over it, clamped, at least 0.5 s
        const auto t0 = std::chrono::steady_clock::now();
        float peak = 0.f;
        for (const float v : pcm) peak = std::max(peak, std::fabs(v));
        if (peak > 1.f)
            for (float& v : pcm) v /= peak;
        for (float& v : pcm) v = std::clamp(v, -1.f, 1.f);
        if (pcm.size() < 8000) pcm.resize(8000, 0.f);
        size_t frames = 0;
        const std::vector<float> mel = log_mel(pcm, &frames);
        const std::vector<float> emb = encode(mel, frames);
        const size_t audio_rows = emb.size() / out_dim_;
        result.encode_seconds += since(t0);
        check();
        // the prompt
        const auto t1 = std::chrono::steady_clock::now();
        std::string text = "<|im_start|>system\n" + context +
                           "<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n";
        if (!language.empty()) text += "language " + language + "<asr_text>";
        std::vector<int32_t> ids;
        std::vector<size_t> audio_at;
        for (const int32_t id : tok_.encode(text)) {
            if (id == audio_token_) {
                for (size_t i = 0; i < audio_rows; ++i) {
                    audio_at.push_back(ids.size());
                    ids.push_back(id);
                }
            } else {
                ids.push_back(id);
            }
        }
        if (audio_at.size() != audio_rows) throw std::runtime_error("qwen3 asr: the prompt has no audio placeholder");
        const size_t P = ids.size(), Dm = lm_.d.dim, V = lm_.d.vocab;
        std::vector<float> x(P * Dm);
        decoder_->embed(ids.data(), P, x.data());
        for (size_t i = 0; i < audio_rows; ++i) std::memcpy(x.data() + audio_at[i] * Dm, emb.data() + i * Dm, Dm * 4);
        // prefill, then greedy steps
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        cpu_decoder::KvCache cache(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + max_tokens + 1);
        std::vector<float> logits(V);
        for (size_t p = 0; p < P; p += kPrefillRows) {
            if (p > 0) check();
            const size_t n = std::min(kPrefillRows, P - p);
            decoder_->forward(cache, x.data() + p * Dm, n, p + n == P ? logits.data() : nullptr);
        }
        const double prefill_s = since(t1);
        if (!dump_.empty()) dump(index, mel, frames, emb, ids, logits);
        std::vector<int32_t> out;
        for (size_t step = 0; step < max_tokens; ++step) {
            if (step % kCheckTokens == kCheckTokens - 1) check();
            const int32_t tok = cpu_decoder::argmax(logits.data(), V);
            if (eos_.count(tok)) break;
            out.push_back(tok);
            if (step + 1 == max_tokens) break;
            decoder_->embed(&tok, 1, x.data());
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        result.decode_seconds += since(t1);
        if (!dump_.empty()) {
            const std::string base = (std::filesystem::u8path(dump_) / ("qwen3asr_c" + std::to_string(index))).string();
            if (FILE* f = std::fopen((base + "_out.i32").c_str(), "wb")) {
                std::fwrite(out.data(), 4, out.size(), f);
                std::fclose(f);
            }
        }
        if (timing())
            std::fprintf(stderr, "  timing qwen3asr: prompt of %zu rows (%zu audio) prefilled in %.3f s, %zu tokens in %.3f s (%.1f ms a token)\n", P,
                         audio_rows, prefill_s, out.size(), since(t1) - prefill_s, out.empty() ? 0.0 : 1000.0 * (since(t1) - prefill_s) / out.size());
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing qwen3asr: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        // the text
        std::vector<int32_t> kept;
        for (const int32_t id : out)
            if (id != pad_ && !eos_.count(id) && !special_.count(id)) kept.push_back(id);
        const std::string raw = tok_.decode(kept);
        return confucius_ ? parse_confucius(raw, language, lang_out) : parse_qwen3(raw, language, lang_out);
    }

    // audio.cpp's qwen3_asr postprocess.cpp
    static std::string parse_qwen3(const std::string& decoded, const std::string& language, std::string& lang) {
        const std::string raw = trim(decoded);
        lang = language;
        if (!language.empty()) return raw;
        const size_t tag = raw.find("<asr_text>");
        if (tag == std::string::npos) return raw;
        const std::string meta = trim(raw.substr(0, tag)), text = trim(raw.substr(tag + 10));
        if (lower(meta.substr(0, 9)) == "language ") {
            lang = trim(meta.substr(9));
            if (lang == "None") lang.clear();
        }
        return text;
    }

    // audio.cpp's confucius4_r2t2 parse_asr_output and truncate_at_pipe
    static std::string parse_confucius(const std::string& decoded, const std::string& language, std::string& lang) {
        std::string s = trim(utf8(codepoints(decoded)));
        if (!s.empty()) s = fix_repetitions(s);
        std::string text;
        lang.clear();
        if (!language.empty()) {
            lang = language;
            text = s;
        } else if (s.find("<asr_text>") == std::string::npos) {
            text = trim(s);
        } else {
            const size_t tag = s.find("<asr_text>");
            const std::string meta = s.substr(0, tag);
            text = trim(s.substr(tag + 10));
            if (lower(meta).find("language none") == std::string::npos) {
                size_t at = 0;
                while (at <= meta.size()) {
                    size_t end = meta.find('\n', at);
                    if (end == std::string::npos) end = meta.size();
                    const std::string line = trim(meta.substr(at, end - at));
                    if (line.rfind("language ", 0) == 0) {
                        std::string n = lower(trim(line.substr(9)));
                        if (!n.empty()) n[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(n[0])));
                        lang = n;
                        break;
                    }
                    at = end + 1;
                }
            }
        }
        const size_t pipe = text.find('|');
        return pipe == std::string::npos ? text : text.substr(0, pipe);
    }

    // STRIXFLOW_ASR_DUMP: a chunk's mel [mels][frames], audio embeddings [rows][dim], prompt ids and first logits
    void dump(size_t index, const std::vector<float>& mel, size_t frames, const std::vector<float>& emb, const std::vector<int32_t>& ids,
              const std::vector<float>& logits) const {
        const std::string base = (std::filesystem::u8path(dump_) / ("qwen3asr_c" + std::to_string(index))).string();
        const auto write = [&](const std::string& n, const void* p, size_t bytes) {
            if (FILE* f = std::fopen((base + n).c_str(), "wb")) {
                std::fwrite(p, 1, bytes, f);
                std::fclose(f);
            }
        };
        write("_mel.f32", mel.data(), mel.size() * 4);
        write("_enc.f32", emb.data(), emb.size() * 4);
        write("_ids.i32", ids.data(), ids.size() * 4);
        write("_logits0.f32", logits.data(), logits.size() * 4);
        (void)frames;
    }

    // The longest audio transcribed in one pass (see plan): 120 s for the 1.7B models (Qwen3 ASR 1.7B, Confucius4
    // R2T2), 60 s for the 0.6B. qwen_asr's own limit is 1200 s, but measured on joined clips of 205 s and 297 s with
    // long quiet stretches, the 0.6B repeated a sentence and lost the next one in a pass of 112 s (60 errors in 1382
    // words, against 15 with 30 s chunks and 15 with 60 s pieces); the 1.7B models made no more errors than with
    // shorter pieces at 120 s (Confucius fewer: 15 against 23 with 30 s chunks), and a pass of 300 s cost 30 % more
    // time and 1 GB more memory for nothing more.
    static constexpr double kSinglePassSeconds = 120.0;
    static constexpr double kSinglePassSecondsSmall = 60.0;
    // the rows of one prefill call: a long prompt is prefilled in parts of this many rows (the same result, bounded memory)
    static constexpr size_t kPrefillRows = 1024;
    static constexpr size_t kCheckTokens = 8;

    std::shared_ptr<const gguf::File> g_;
    bool confucius_ = false;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Tokenizer tok_;
    Info info_;
    size_t mels_ = 0, E_ = 0, EL_ = 0, EH_ = 0, EF_ = 0, C_ = 0, n_window_ = 0, n_window_infer_ = 0, out_dim_ = 0, freq_ = 0, max_new_ = 512;
    int32_t audio_token_ = 0, pad_ = -1;
    std::set<int32_t> eos_, special_;
    std::set<std::string> supported_;
    std::vector<float> conv1w_, conv1b_, ln_post_w_, ln_post_b_, pos_;
    cpu_decoder::DLinear conv_[2], conv_out_, proj1_, proj2_;
    std::vector<ELayer> enc_;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the token steps' model on the NPU (null: they run on the CPU)
    std::vector<double> dft_cos_, dft_sin_;
    std::vector<float> filters_;
    std::string dump_;
};

}  // namespace

std::unique_ptr<Engine> make_qwen3_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore>, const flm_rt::device*,
                                          const MakeTokenizer& make_tokenizer, const Options& options, bool confucius) {
    return std::make_unique<Qwen3Asr>(std::move(g), make_tokenizer, options, confucius);
}

}  // namespace open_diffusion::asr

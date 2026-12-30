// MOSS Transcribe Diarize (audio.cpp's moss_transcribe_diarize, OpenMOSS's) from its GGUF: a transcript in speaker
// turns, each with its speaker's label and its start and end in seconds.
//
//   front end   Whisper's log-mel of 80 bins per 30 s chunk (the chunk padded with zeros to 30 s; the periodic Hann
//               window of 400, hop 160, the last frame dropped, the chunk's maximum less 8, (x + 4) / 4)
//   encoder     Whisper medium's (OpenAI's names: encoder.blocks.<j>): the convolution stem, the positions, 24 layers at
//               1024 and ln_post, 1500 rows a chunk; its layers on the NPU with the Whisper-Medium-NPU2 kernel set (the
//               same full-layer program as Whisper medium), else on the CPU
//   adaptor     four rows merged into one of 4096 (375 a chunk), Linear 4096 -> 1024, SiLU, Linear, LayerNorm (eps 1e-6);
//               the chunk's first ceil(samples / 1280) rows are kept
//   prompt      "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|audio_start|>", the
//               audio rows with a time marker (the seconds as text) after every 62nd row (processor_config.json's
//               audio_tokens_per_second 12.5 times time_marker_every_seconds 5, truncated), "<|audio_end|>\n", the
//               model's instruction (transcribe with "[start][Sxx]text[end]" turns), "<|im_end|>\n<|im_start|>assistant\n"
//   decoding    the Qwen3-0.6B decoder on the CPU (cpu_decoder.hpp, Q8_0 weights kept 8-bit, the tied F16 head as
//               bf16), greedy to <|im_end|> or max_new_tokens (generation_config.json's), the whole clip in one pass
//   text        "[start][Sxx]words[end]" turns (audio.cpp's session.cpp pattern) as segments with their speaker;
//               the result's text is the turns' words joined (no space between Chinese characters); a reply without
//               turns is the text as it is
#include "asr.hpp"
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
#include <set>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

using cpu_text::avector;

constexpr const char* kInstruction =
    "\xe8\xaf\xb7\xe5\xb0\x86\xe9\x9f\xb3\xe9\xa2\x91\xe8\xbd\xac\xe5\x86\x99\xe4\xb8\xba\xe6\x96\x87\xe6\x9c\xac\xef\xbc\x8c"
    "\xe6\xaf\x8f\xe4\xb8\x80\xe6\xae\xb5\xe9\x9c\x80\xe4\xbb\xa5\xe8\xb5\xb7\xe5\xa7\x8b\xe6\x97\xb6\xe9\x97\xb4\xe6\x88\xb3"
    "\xe5\x92\x8c\xe8\xaf\xb4\xe8\xaf\x9d\xe4\xba\xba\xe7\xbc\x96\xe5\x8f\xb7\xef\xbc\x88[S01]\xe3\x80\x81[S02]\xe3\x80\x81"
    "[S03]\xe2\x80\xa6\xef\xbc\x89\xe5\xbc\x80\xe5\xa4\xb4\xef\xbc\x8c\xe6\xad\xa3\xe6\x96\x87\xe4\xb8\xba\xe5\xaf\xb9\xe5\xba\x94"
    "\xe7\x9a\x84\xe8\xaf\xad\xe9\x9f\xb3\xe5\x86\x85\xe5\xae\xb9\xef\xbc\x8c\xe5\xb9\xb6\xe5\x9c\xa8\xe6\xae\xb5\xe6\x9c\xab"
    "\xe6\xa0\x87\xe6\xb3\xa8\xe7\xbb\x93\xe6\x9d\x9f\xe6\x97\xb6\xe9\x97\xb4\xe6\x88\xb3\xef\xbc\x8c\xe4\xbb\xa5\xe6\xb8\x85"
    "\xe6\x99\xb0\xe6\xa0\x87\xe6\x98\x8e\xe8\xaf\xa5\xe6\xae\xb5\xe8\xaf\xad\xe9\x9f\xb3\xe8\x8c\x83\xe5\x9b\xb4\xe3\x80\x82";

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) ++a;
    while (b > a && is_space(s[b - 1])) --b;
    return s.substr(a, b - a);
}

// "[" number "]" at i (number: digits with an optional fraction, or a fraction): its value and the index past it
bool number_tag(const std::string& s, size_t i, double& value, size_t& end) {
    if (i >= s.size() || s[i] != '[') return false;
    size_t j = i + 1, digits = 0, frac = 0;
    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j, ++digits;
    if (j < s.size() && s[j] == '.') {
        ++j;
        while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j, ++frac;
        if (digits == 0 && frac == 0) return false;
    } else if (digits == 0) {
        return false;
    }
    if (j >= s.size() || s[j] != ']') return false;
    value = std::atof(s.substr(i + 1, j - i - 1).c_str());
    end = j + 1;
    return true;
}

// "[S" digits "]" at i: the label ("S01") and the index past it
bool speaker_tag(const std::string& s, size_t i, std::string& label, size_t& end) {
    if (i + 3 >= s.size() || s[i] != '[' || s[i + 1] != 'S') return false;
    size_t j = i + 2;
    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
    if (j == i + 2 || j >= s.size() || s[j] != ']') return false;
    label = s.substr(i + 1, j - i - 1);
    end = j + 1;
    return true;
}

// The first code point of s at i (UTF-8), 0 at the end
uint32_t code_at(const std::string& s, size_t i) {
    if (i >= s.size()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (n == 1 || i + n > s.size()) return c;
    uint32_t v = c & (0xFF >> (n + 1));
    for (size_t k = 1; k < n; ++k) v = (v << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    return v;
}

// The last code point of s
uint32_t last_code(const std::string& s) {
    if (s.empty()) return 0;
    size_t i = s.size() - 1;
    while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) --i;
    return code_at(s, i);
}

// Han, kana, Hangul and the CJK punctuation: written without spaces between words
bool cjk(uint32_t c) {
    return (c >= 0x2E80 && c <= 0x9FFF) || (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0xFF00 && c <= 0xFFEF) || (c >= 0x20000 && c <= 0x2FA1F);
}

class MossDiarize final : public Engine {
public:
    MossDiarize(std::shared_ptr<const gguf::File> gp, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
                const MakeTokenizer& make_tokenizer, const Options& options)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const std::string W = "weights/";   // audio.cpp's tensor source of the checkpoint
        const json cfg = json::parse(model_text(g, "config.json"));
        const json& a = cfg.at("audio_config");
        const json& t = cfg.at("text_config");
        // the encoder: Whisper medium's shape with OpenAI's names
        d_.layers = a.at("encoder_layers").get<size_t>();
        d_.dim = a.at("d_model").get<size_t>();
        d_.heads = a.at("encoder_attention_heads").get<size_t>();
        d_.ffn = a.at("encoder_ffn_dim").get<size_t>();
        d_.mels = a.at("num_mel_bins").get<size_t>();
        d_.positions = a.value("max_source_positions", 1500);
        d_.openai = true;
        d_.prefix = W;
        merge_ = cfg.at("audio_merge_size").get<size_t>();
        audio_token_ = cfg.at("audio_token_id").get<int32_t>();
        if (d_.positions != 1500 || d_.dim % d_.heads != 0 || merge_ == 0 || d_.positions % merge_ != 0 ||
            d_.positions * 2 * 160 != 480000 || static_cast<size_t>(g.tensor(W + "encoder.conv1.weight").shape[1]) != d_.mels)
            throw std::runtime_error("moss diarize: an unsupported audio encoder configuration");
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
        if (t.value("attention_bias", false)) throw std::runtime_error("moss diarize: an unsupported text configuration");
        max_context_ = t.value("max_position_embeddings", 40960);
        const json proc = json::parse(model_text(g, "processor_config.json"));
        rate_ = proc.value("audio_tokens_per_second", 12.5);
        marker_seconds_ = proc.value("time_marker_every_seconds", 0);
        markers_ = proc.value("enable_time_marker", false);
        const json gen = json::parse(model_text(g, "generation_config.json"));
        max_new_ = gen.value("max_new_tokens", 4096);
        const json& eos = gen.contains("eos_token_id") ? gen.at("eos_token_id") : json(151645);
        if (eos.is_array())
            for (const auto& e : eos) eos_.insert(e.get<int32_t>());
        else
            eos_.insert(eos.get<int32_t>());
        // the tokenizer
        const std::string tj = model_text(g, "tokenizer.json");
        tok_ = make_tokenizer(tj);
        const json tokens = json::parse(tj);
        for (const auto& at : tokens.at("added_tokens"))
            if (at.value("special", false)) special_.insert(at.at("id").get<int32_t>());
        if (tok_.id("<|audio_start|>") < 0 || tok_.id("<|audio_end|>") < 0)
            throw std::runtime_error("moss diarize: the tokenizer has no audio tokens");
        // the stem, the positions and the adaptor
        const size_t D = d_.dim;
        conv1_ = linear(g, W + "encoder.conv1.weight", D, d_.mels * 3, W + "encoder.conv1.bias");
        conv2_ = linear(g, W + "encoder.conv2.weight", D, D * 3, W + "encoder.conv2.bias");
        pos_ = g.floats(W + "encoder.positional_embedding", d_.positions * D);
        ad1_ = cpu_decoder::make_linear(pool_, g, {{W + "model.vq_adaptor.layers.0.weight", d.dim}}, D * merge_, true, W + "model.vq_adaptor.layers.0.bias");
        ad2_ = cpu_decoder::make_linear(pool_, g, {{W + "model.vq_adaptor.layers.2.weight", d.dim}}, d.dim, true, W + "model.vq_adaptor.layers.2.bias");
        ad_nw_ = g.floats(W + "model.vq_adaptor.layers.3.weight", d.dim);
        ad_nb_ = g.floats(W + "model.vq_adaptor.layers.3.bias", d.dim);
        lm_ = cpu_decoder::load_qwen3(pool_, g, d, W + "model.language_model.layers.", W + "model.language_model.norm.weight",
                                      W + "model.language_model.embed_tokens.weight", W + "lm_head.weight", true, true);
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        // the encoder's layers
        encoder_ = kernels ? make_whisper_npu(g, d_, std::move(kernels), device) : make_whisper_cpu(g, d_, pool_);
        info_.model = "mossdiarize";
        info_.max_tokens = static_cast<int>(std::max<size_t>(448, std::min<size_t>(max_new_, 32768)));
        info_.sample_rate = 16000;
        info_.window_seconds = 30;
        info_.flags = kSpeakers;
        info_.default_language = "";
        // the language model's token steps on the NPU where the library has a program of its shape (npu_lm_set.hpp);
        // the prompt stays on the CPU. Not in low memory mode: the NPU holds a second copy of the layers' weights.
        if (!options.cpu && !options.low_memory) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, true, info_.model);
        if (timing())
            std::fprintf(stderr, "  timing moss: loaded in %.2f s (encoder %zu layers at %zu on the %s, LM %zu layers at %zu, %.2f GB of LM weights)\n",
                         since(t0), d_.layers, d_.dim, encoder_->npu() ? "NPU" : "CPU", d.layers, d.dim, lm_.bytes() / 1e9);
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return encoder_->npu(); }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        Result result;
        if (audio.empty()) return result;
        const auto t0 = std::chrono::steady_clock::now();
        // the prompt: the audio rows with the time markers
        const size_t chunk = 480000, Dm = lm_.d.dim;
        const size_t audio_rows = (audio.size() + 1279) / 1280;
        std::vector<int32_t> ids = tok_.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|audio_start|>");
        std::vector<size_t> audio_at;
        const size_t stride = static_cast<size_t>(rate_ * static_cast<double>(marker_seconds_));
        const size_t markers = markers_ && marker_seconds_ > 0 && stride > 0
                                   ? static_cast<size_t>(static_cast<double>(audio_rows) / rate_) / static_cast<size_t>(marker_seconds_) : 0;
        for (size_t r = 0; r < audio_rows; ++r) {
            audio_at.push_back(ids.size());
            ids.push_back(audio_token_);
            if (markers > 0 && (r + 1) % stride == 0 && (r + 1) / stride <= markers) {
                const std::vector<int32_t> m = tok_.encode(std::to_string((r + 1) / stride * static_cast<size_t>(marker_seconds_)));
                ids.insert(ids.end(), m.begin(), m.end());
            }
        }
        {
            const std::vector<int32_t> s = tok_.encode(std::string("<|audio_end|>\n") + kInstruction + "<|im_end|>\n<|im_start|>assistant\n");
            ids.insert(ids.end(), s.begin(), s.end());
        }
        const size_t P = ids.size();
        size_t max_tokens = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens) : max_new_;
        if (P + max_tokens > max_context_) {
            if (P >= max_context_) throw std::invalid_argument("moss diarize: the audio is longer than the model's context");
            max_tokens = max_context_ - P;
        }
        std::vector<float> x(P * Dm);
        decoder_->embed(ids.data(), P, x.data());
        // the audio rows: chunks of 30 s through the encoder and the adaptor
        const size_t chunks = (audio.size() + chunk - 1) / chunk;
        size_t row = 0;
        for (size_t c = 0; c < chunks; ++c) {
            if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks) + 1)) throw Cancelled();
            const size_t a = c * chunk, n = std::min(chunk, audio.size() - a);
            std::vector<float> pcm(audio.begin() + static_cast<std::ptrdiff_t>(a), audio.begin() + static_cast<std::ptrdiff_t>(a + n));
            pcm.resize(chunk, 0.f);
            const std::vector<float> emb = encode(pcm);
            const size_t rows = (n + 1279) / 1280;
            for (size_t r = 0; r < rows; ++r) std::memcpy(x.data() + audio_at.at(row++) * Dm, emb.data() + r * Dm, Dm * 4);
            ++result.windows;
        }
        result.encode_seconds = since(t0);
        if (progress && !progress("window", static_cast<int>(chunks), static_cast<int>(chunks) + 1)) throw Cancelled();
        // prefill in parts, then greedy steps
        const auto t1 = std::chrono::steady_clock::now();
        cpu_decoder::KvCache cache(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + 256);
        const size_t V = lm_.d.vocab;
        std::vector<float> logits(V);
        // a cancel is seen between prefill blocks and every few tokens
        const auto check = [&]() {
            if (progress && !progress("window", static_cast<int>(chunks), static_cast<int>(chunks) + 1)) throw Cancelled();
        };
        for (size_t p = 0; p < P; p += 1024) {
            if (p > 0) check();
            const size_t n = std::min<size_t>(1024, P - p);
            decoder_->forward(cache, x.data() + p * Dm, n, p + n == P ? logits.data() : nullptr);
        }
        const double prefill_s = since(t1);
        std::vector<int32_t> out;
        bool ended = false;
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        for (size_t step = 0; step < max_tokens; ++step) {
            if (step % 8 == 7) check();
            const int32_t tok = cpu_decoder::argmax(logits.data(), V);
            if (eos_.count(tok)) {
                ended = true;
                break;
            }
            out.push_back(tok);
            if (step + 1 == max_tokens) break;
            decoder_->embed(&tok, 1, x.data());
            decoder_->forward(cache, x.data(), 1, logits.data());
        }
        result.decode_seconds = since(t1);
        if (timing())
            std::fprintf(stderr, "  timing moss: %.2f s of audio, prompt of %zu rows (%zu audio) prefilled in %.3f s, %zu tokens in %.3f s (%.1f ms a token)%s, KV %.2f GB\n",
                         audio.size() / 16000.0, P, audio_rows, prefill_s, out.size(), since(t1) - prefill_s,
                         out.empty() ? 0.0 : 1000.0 * (since(t1) - prefill_s) / out.size(), ended ? "" : " (the token limit)", cache.bytes() / 1e9);
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing moss: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        // the turns
        std::vector<int32_t> kept;
        for (const int32_t id : out)
            if (!special_.count(id)) kept.push_back(id);
        const std::string raw = trim(tok_.decode(kept));
        if (const char* dump = std::getenv("STRIXFLOW_ASR_DUMP"); dump && *dump) {
            if (FILE* f = std::fopen((std::string(dump) + "/moss_raw.txt").c_str(), "wb")) {
                std::fwrite(raw.data(), 1, raw.size(), f);
                std::fclose(f);
            }
        }
        parse(raw, result);
        return result;
    }

private:
    // audio.cpp's session.cpp: \[(num)\]\s*\[(S\d+)\]([\s\S]*?)\[(num)\](?=\s*(?:\[|$)), turns with end < start or no
    // words skipped
    static void parse(const std::string& s, Result& result) {
        size_t i = 0;
        while ((i = s.find('[', i)) != std::string::npos) {
            double start = 0;
            size_t e1 = 0, e2 = 0;
            std::string label;
            if (!number_tag(s, i, start, e1)) {
                ++i;
                continue;
            }
            size_t j = e1;
            while (j < s.size() && is_space(s[j])) ++j;
            if (!speaker_tag(s, j, label, e2)) {
                ++i;
                continue;
            }
            // the first "[num]" followed by spaces and then "[" or the end
            size_t k = e2, found = std::string::npos, past = 0;
            double end = 0;
            while ((k = s.find('[', k)) != std::string::npos) {
                size_t e3 = 0;
                if (number_tag(s, k, end, e3)) {
                    size_t m = e3;
                    while (m < s.size() && is_space(s[m])) ++m;
                    if (m == s.size() || s[m] == '[') {
                        found = k;
                        past = e3;
                        break;
                    }
                }
                ++k;
            }
            if (found == std::string::npos) {
                ++i;
                continue;
            }
            const std::string words = trim(s.substr(e2, found - e2));
            if (end >= start && !words.empty()) result.segments.push_back({words, start, end, label});
            i = past;
        }
        if (result.segments.empty()) {
            result.text = s;
            return;
        }
        for (const Segment& seg : result.segments) {
            if (!result.text.empty() && !(cjk(last_code(result.text)) || cjk(code_at(seg.text, 0)))) result.text += ' ';
            result.text += seg.text;
        }
    }

    // Whisper's log-mel features of a 30 s chunk (asr_whisper.cpp's), [mels][3000]
    std::vector<float> log_mel(const std::vector<float>& x, size_t* frames) {
        constexpr size_t n_fft = 400, hop = 160, bins = n_fft / 2 + 1;
        if (dft_cos_.empty()) {
            dft_cos_.resize(bins * n_fft);
            dft_sin_.resize(bins * n_fft);
            for (size_t k = 0; k < bins; ++k)
                for (size_t i = 0; i < n_fft; ++i) {
                    const double a = -2.0 * audio::kPi * static_cast<double>(k * i % n_fft) / static_cast<double>(n_fft);
                    const double w = 0.5 - 0.5 * std::cos(2.0 * audio::kPi * static_cast<double>(i) / static_cast<double>(n_fft));
                    dft_cos_[k * n_fft + i] = std::cos(a) * w;
                    dft_sin_[k * n_fft + i] = std::sin(a) * w;
                }
            filters_ = audio::mel_filters(16000, n_fft, d_.mels);
        }
        const size_t pad = n_fft / 2, n = x.size(), M = d_.mels;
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

    // A 30 s chunk's adaptor rows [positions / merge][text width]
    std::vector<float> encode(const std::vector<float>& pcm) {
        using namespace cpu_text;
        size_t T1 = 0;
        const std::vector<float> mel = log_mel(pcm, &T1);
        const size_t T = d_.positions, D = d_.dim, M = d_.mels;
        if (T1 != 2 * T) throw std::runtime_error("moss diarize: the mel has " + std::to_string(T1) + " frames");
        // conv1 (k 3, pad 1) + GELU, conv2 (k 3, stride 2, pad 1) + GELU, + the positions (asr_whisper.cpp's stem)
        const size_t ld1 = M * 3 + 32, ld2 = D * 3 + 32;
        avector<uint16_t> col(std::max(T1 * ld1, T * ld2));
        avector<float> h1(T1 * D), x(T * D);
        pool_.run(T1, [&](size_t t) {
            std::vector<float> r(M * 3);
            for (size_t c = 0; c < M; ++c)
                for (size_t k = 0; k < 3; ++k) {
                    const ptrdiff_t s = static_cast<ptrdiff_t>(t + k) - 1;
                    r[c * 3 + k] = s < 0 || s >= static_cast<ptrdiff_t>(T1) ? 0.f : mel[c * T1 + static_cast<size_t>(s)];
                }
            bf16_row(isa_, r.data(), nullptr, 1.f, col.data() + t * ld1, M * 3);
        });
        gemm(pool_, isa_, T1, {{col.data(), ld1, &conv1_.L, h1.data(), D, false}});
        pool_.run(T, [&](size_t t) {
            std::vector<float> r(D * 3);
            for (size_t k = 0; k < 3; ++k) {
                const ptrdiff_t s = static_cast<ptrdiff_t>(2 * t + k) - 1;
                for (size_t c = 0; c < D; ++c)
                    r[c * 3 + k] = s < 0 || s >= static_cast<ptrdiff_t>(T1) ? 0.f : gelu(h1[static_cast<size_t>(s) * D + c]);
            }
            bf16_row(isa_, r.data(), nullptr, 1.f, col.data() + t * ld2, D * 3);
        });
        gemm(pool_, isa_, T, {{col.data(), ld2, &conv2_.L, x.data(), D, false}});
        pool_.run(T, [&](size_t t) {
            for (size_t c = 0; c < D; ++c) x[t * D + c] = gelu(x[t * D + c]) + pos_[t * D + c];
        });
        // the layers
        encoder_->run(x.data());
        // the adaptor: rows of `merge` frames, Linear, SiLU, Linear, LayerNorm
        const size_t R = T / merge_, K = D * merge_, Dm = lm_.d.dim;
        avector<uint16_t> xb(R * K);
        pool_.run(R, [&](size_t r) { bf16_row(isa_, x.data() + r * K, nullptr, 1.f, xb.data() + r * K, K); });
        std::vector<float> h(R * Dm), y(R * Dm);
        cpu_decoder::gemm(pool_, isa_, R, {{xb.data(), K, &ad1_, h.data(), Dm, false}});
        avector<uint16_t> hb(R * Dm);
        pool_.run(R, [&](size_t r) {
            float* v = h.data() + r * Dm;
            for (size_t e = 0; e < Dm; ++e) v[e] = v[e] / (1.f + std::exp(-v[e]));
            bf16_row(isa_, v, nullptr, 1.f, hb.data() + r * Dm, Dm);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{hb.data(), Dm, &ad2_, y.data(), Dm, false}});
        pool_.run(R, [&](size_t r) { layer_norm(y.data() + r * Dm, y.data() + r * Dm, Dm, ad_nw_.data(), ad_nb_.data(), 1e-6f); });
        return y;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Tokenizer tok_;
    Info info_;
    WhisperDims d_;
    size_t merge_ = 4, max_new_ = 4096, max_context_ = 40960;
    int32_t audio_token_ = 0;
    double rate_ = 12.5;
    int marker_seconds_ = 0;
    bool markers_ = false;
    std::set<int32_t> eos_, special_;
    PackedLinear conv1_, conv2_;
    std::vector<float> pos_, ad_nw_, ad_nb_;
    cpu_decoder::DLinear ad1_, ad2_;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the token steps' model on the NPU (null: they run on the CPU)
    std::unique_ptr<WhisperEncoder> encoder_;
    std::vector<double> dft_cos_, dft_sin_;
    std::vector<float> filters_;
};

}  // namespace

std::unique_ptr<Engine> make_moss_diarize_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                                 const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                                 const Options& options) {
    return std::make_unique<MossDiarize>(std::move(g), std::move(kernels), device, make_tokenizer, options);
}

}  // namespace open_diffusion::asr

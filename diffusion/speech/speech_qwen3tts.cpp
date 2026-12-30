// Qwen3 TTS (Qwen's Qwen3-TTS-12Hz, Apache-2.0; audio.cpp's qwen3_tts family) from audio.cpp's GGUF files: the
// CustomVoice checkpoints (1.7B and 0.6B: nine built-in speakers, an optional instruction for the style) and VoiceDesign
// (a voice made from the instruction). The talker and its code predictor are token-by-token generators with their
// Q8_0 weights kept 8-bit (cpu_decoder.hpp): the talker's steps run on the NPU where the library has a program of its
// shape (npu_lm_set.hpp, README "Token steps on the NPU"), else on the CPU as the rest: the prompt, the code predictor
// and the speech tokenizer's decoder, the convolution stack of qwen3_speech_decoder.hpp.
// The Base checkpoints (1.7B, 0.6B) clone a voice from a reference clip (qwen3_speech_encoder.hpp: the speech
// tokenizer's encoder for the reference's codes and the ECAPA-TDNN speaker encoder for its x-vector, both on the CPU):
//   in context (ICL; with the reference's transcript) talker.cpp's voice clone prompt: the codec prefix with the
//               x-vector in the speaker's place, then [reference text | text | tts_eos] beside [codec_bos | the
//               reference's frames (the sum of a frame's 16 codes' embeddings)], the shorter padded with tts_pad, the
//               text rows past the reference's frames fed one a step after the prompt (then tts_pad); the reference's
//               codes lead the generated ones through the codec and its 1920 samples a frame are cut off the audio
//   x-vector only (no transcript): CustomVoice's prompt with the x-vector as the speaker's codec row (prefill)
// The reference: mixed to mono, resampled to 24 kHz (librosa's soxr in the reference; torchaudio's Kaiser sinc
// here), kept until another reference comes.
//
//   text        audio.cpp's session.cpp: chunks of at most 8192 code points (text_chunking.hpp's Default mode), each
//               voiced on its own and appended (no pause); the text's tokens are Qwen2's byte-level BPE (vocab.json,
//               merges.txt, the special tokens of tokenizer_config.json; no normalization, as audio.cpp's llama_bpe)
//   prompt      talker.cpp's build_prompt_state: [the instruction as "<|im_start|>user\n<instruction><|im_end|>\n",
//               text-projected], "<|im_start|>assistant\n" (3 rows), then tts_pad beside each codec id of the prefix
//               (nothink, think_bos, think_eos for "auto"; think, think_bos, the language, think_eos otherwise) and, for
//               CustomVoice, the speaker's codec row; tts_bos beside codec_pad; the text's tokens and tts_eos beside
//               codec_pad; tts_pad beside codec_bos. A text row is fc2(SiLU(fc1(text_embedding))), a codec row the
//               talker's codec embedding. A CustomVoice speaker with a dialect speaks it when the language is Chinese or
//               auto (eric: Sichuan, dylan: Beijing)
//   talker      a Qwen3 (1.7B: 28 layers at 2048; its M-RoPE sections see one position, so plain RoPE 1e6), the codec
//               head (3072); per frame the first code: codec_eos masked for the first 2 frames, the last 1024 ids masked
//               but codec_eos, a repetition penalty of 1.05 over the first codes drawn, temperature 0.9, top-k 50, then
//               audio.cpp's CPU draw (hf_sampler.cpp: std::discrete_distribution over the kept scores' exp with the
//               request's std::mt19937 of the seed); codec_eos ends the utterance, and so does the frame budget (2048,
//               generation_config.json's max_new_tokens: 8192 in these files; the last step's frame is not kept)
//   predictor   a Qwen3 of 5 layers at 1024 over [proj(the talker's last hidden state), proj(codec embedding of the
//               first code)], proj the small_to_mtp projection (none when the widths agree), then per group g = 1..15 its
//               head (lm_head.g-1) on the final-normed last row, the same draw (temperature 0.9, top-k 50, the same
//               std::mt19937), and proj(the predictor's embedding g-1 of the code) as the next row
//   next frame  the text row (tts_pad here: the text is all in the prompt) plus the codec embedding of the first code
//               plus the 15 groups' embeddings
//   codec       the 16 codes a frame through the Qwen3 speech tokenizer's decoder in audio.cpp's offline windows (300
//               frames, 25 before each as context, qwen3_speech_decoder.hpp's decode_windows): 1920 samples a frame at
//               24 kHz
// The activations of every Linear are rounded to bf16 for the GEMMs (audio.cpp's CPU path quantizes them to Q8_0 for
// its Q8_0 weights), so the codes drawn follow audio.cpp's for the first frames of a seed and then go their own way.
#include "speech_qwen3tts.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "npu_lm_set.hpp"
#include "qwen3_speech_decoder.hpp"
#include "qwen3_speech_encoder.hpp"
#include "audio_frontend.hpp"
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
#include <random>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using cpu_decoder::DLinear;
using cpu_text::avector;
using Clock = std::chrono::steady_clock;
namespace tc = text_chunking;

constexpr int kRate = 24000;
constexpr size_t kChunk = 8192;                     // session.cpp's kDefaultTextChunkSize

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

// Qwen2's tokenizer.json from vocab.json, merges.txt and tokenizer_config.json's added tokens (audio.cpp's llama_bpe
// with the Qwen2 pre-tokenizer: the split regex, byte-level, no normalizer; special tokens matched in the text)
std::string qwen2_tokenizer_json(const gguf::File& g) {
    json vocab = json::parse(text_of(g, "vocab.json"));
    const std::string merges_txt = text_of(g, "merges.txt");
    const json cfg = json::parse(text_of(g, "tokenizer_config.json"));
    json merges = json::array();
    for (size_t at = 0; at < merges_txt.size();) {
        size_t end = merges_txt.find('\n', at);
        if (end == std::string::npos) end = merges_txt.size();
        std::string line = merges_txt.substr(at, end - at);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line.rfind("#version", 0) != 0) merges.push_back(line);
        at = end + 1;
    }
    std::vector<std::pair<int64_t, json>> tokens;
    for (const auto& [id, t] : cfg.at("added_tokens_decoder").items())
        tokens.emplace_back(std::stoll(id), json{{"id", std::stoll(id)}, {"content", t.at("content")}, {"single_word", false}, {"lstrip", false},
                                                 {"rstrip", false}, {"normalized", false}, {"special", true}});
    std::sort(tokens.begin(), tokens.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    json added = json::array();
    for (auto& [id, t] : tokens) added.push_back(std::move(t));
    const char* split = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    json t = {{"version", "1.0"},
              {"truncation", nullptr},
              {"padding", nullptr},
              {"added_tokens", added},
              {"normalizer", nullptr},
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

// ---------------------------------------------------------------------------------------------------- the draw

// audio.cpp's HfSampler on the CPU (hf_sampler.cpp, no CUDA policy): scores / temperature, top-k (the k-th score's ties
// kept), top-p, then std::discrete_distribution over exp(score - max) (double) of the finite scores in index order.
int32_t hf_sample(std::vector<float>& s, int64_t top_k, float top_p, float temperature, std::mt19937& rng, std::vector<int32_t>& order,
                  std::vector<double>& weights) {
    const float ninf = -std::numeric_limits<float>::infinity();
    if (temperature != 1.f)
        for (float& v : s) v /= temperature;
    if (top_k > 0) {
        const int64_t keep = std::min<int64_t>(static_cast<int64_t>(s.size()), std::max<int64_t>(top_k, 1));
        if (keep < static_cast<int64_t>(s.size())) {
            order.resize(s.size());
            for (size_t i = 0; i < s.size(); ++i) order[i] = static_cast<int32_t>(i);
            const auto kth = order.begin() + static_cast<std::ptrdiff_t>(keep - 1);
            std::nth_element(order.begin(), kth, order.end(), [&](int32_t a, int32_t b) { return s[static_cast<size_t>(a)] > s[static_cast<size_t>(b)]; });
            const float threshold = s[static_cast<size_t>(*kth)];
            for (float& v : s)
                if (v < threshold) v = ninf;
        }
    }
    if (top_p < 1.f) {
        order.clear();
        for (size_t i = 0; i < s.size(); ++i)
            if (std::isfinite(s[i])) order.push_back(static_cast<int32_t>(i));
        if (!order.empty()) {
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                const float x = s[static_cast<size_t>(a)], y = s[static_cast<size_t>(b)];
                return x == y ? a < b : x < y;
            });
            const float mx = s[static_cast<size_t>(order.back())];
            weights.resize(order.size());
            double total = 0;
            for (size_t i = 0; i < order.size(); ++i) total += (weights[i] = std::exp(static_cast<double>(s[static_cast<size_t>(order[i])] - mx)));
            double cum = 0;
            const double remove = 1.0 - static_cast<double>(top_p);
            for (size_t i = 0; i + 1 < order.size(); ++i) {
                cum += weights[i] / total;
                if (cum <= remove) s[static_cast<size_t>(order[i])] = ninf;
            }
        }
    }
    order.clear();
    weights.clear();
    float mx = ninf;
    for (size_t i = 0; i < s.size(); ++i)
        if (std::isfinite(s[i])) {
            order.push_back(static_cast<int32_t>(i));
            mx = std::max(mx, s[i]);
        }
    if (order.empty()) throw std::runtime_error("qwen3 tts: no finite logits");
    for (const int32_t t : order) weights.push_back(std::exp(static_cast<double>(s[static_cast<size_t>(t)] - mx)));
    std::discrete_distribution<size_t> d(weights.begin(), weights.end());
    return order[d(rng)];
}

// ---------------------------------------------------------------------------------------------------- the model

enum class Variant { CustomVoice, VoiceDesign, Base };

struct Sampling {
    float temperature = 0.9f, top_p = 1.f, repetition = 1.05f, sub_temperature = 0.9f, sub_top_p = 1.f;
    int64_t top_k = 50, sub_top_k = 50;
};

cpu_decoder::Dims dims_of(const json& j) {
    cpu_decoder::Dims d;
    d.layers = j.at("num_hidden_layers").get<size_t>();
    d.dim = j.at("hidden_size").get<size_t>();
    d.heads = j.at("num_attention_heads").get<size_t>();
    d.kv_heads = j.at("num_key_value_heads").get<size_t>();
    d.head_dim = j.value("head_dim", d.dim / d.heads);
    d.ffn = j.at("intermediate_size").get<size_t>();
    d.eps = j.value("rms_norm_eps", 1e-6f);
    d.theta = j.value("rope_theta", 1e6);
    return d;
}

class Qwen3TtsModel final : public NeuTts {
public:
    Qwen3TtsModel(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, bool npu)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json c = json::parse(text_of(g, "config.json"));
        const nlohmann::ordered_json oc = nlohmann::ordered_json::parse(text_of(g, "config.json"));
        const std::string type = c.at("tts_model_type").get<std::string>();
        variant_ = type == "custom_voice" ? Variant::CustomVoice : type == "base" ? Variant::Base : Variant::VoiceDesign;
        tts_bos_ = c.at("tts_bos_token_id").get<int32_t>();
        tts_eos_ = c.at("tts_eos_token_id").get<int32_t>();
        tts_pad_ = c.at("tts_pad_token_id").get<int32_t>();
        const json& t = c.at("talker_config");
        const cpu_decoder::Dims td = dims_of(t), pd = dims_of(t.at("code_predictor_config"));
        vocab_ = t.at("vocab_size").get<size_t>();
        groups_ = t.at("num_code_groups").get<size_t>();
        text_width_ = t.at("text_hidden_size").get<size_t>();
        max_positions_ = t.value("max_position_embeddings", 32768);
        codebook_ = t.at("code_predictor_config").at("vocab_size").get<size_t>();
        codec_bos_ = t.at("codec_bos_id").get<int32_t>();
        codec_eos_ = t.at("codec_eos_token_id").get<int32_t>();
        codec_pad_ = t.at("codec_pad_id").get<int32_t>();
        think_ = t.at("codec_think_id").get<int32_t>();
        nothink_ = t.at("codec_nothink_id").get<int32_t>();
        think_bos_ = t.at("codec_think_bos_id").get<int32_t>();
        think_eos_ = t.at("codec_think_eos_id").get<int32_t>();
        if (t.contains("codec_language_id"))
            for (const auto& [name, id] : oc.at("talker_config").at("codec_language_id").items()) {
                languages_[name] = id.get<int32_t>();
                language_order_.push_back(name);
            }
        if (t.contains("spk_id"))
            for (const auto& [name, id] : oc.at("talker_config").at("spk_id").items()) {
                speakers_[name] = id.get<int32_t>();
                speaker_order_.push_back(name);
            }
        if (t.contains("spk_is_dialect"))
            for (const auto& [name, d] : t.at("spk_is_dialect").items())
                if (d.is_string()) dialects_[name] = d.get<std::string>();
        max_new_ = json::parse(text_of(g, "generation_config.json")).value("max_new_tokens", int64_t{2048});
        if (variant_ == Variant::CustomVoice && speakers_.empty()) throw std::runtime_error("qwen3 tts: a CustomVoice model has no speakers");
        // the tokenizer
        tok_ = make_tokenizer(qwen2_tokenizer_json(g));

        // the talker (its codec embedding and head), the predictor (its first head stands in for the stack's)
        const std::string W = "model_weights/talker.";
        talker_w_ = cpu_decoder::load_qwen3(pool_, g, td, W + "model.layers.", W + "model.norm.weight", W + "model.codec_embedding.weight",
                                            W + "codec_head.weight", true, true);
        if (talker_w_.head.out != vocab_ || talker_w_.d.vocab != vocab_) throw std::runtime_error("qwen3 tts: the codec head is not the vocabulary");
        talker_ = std::make_unique<cpu_decoder::Decoder>(talker_w_, pool_);
        // the talker's frame steps on the NPU where the library has a program of its shape (npu_lm_set.hpp); the prompt,
        // the codec head, the code predictor and the codec stay on the CPU
        if (npu) npu_lm_ = npu_lm::attach_set(*talker_, pool_, false, "qwen3_tts");
        if (npu_lm_ && td.dim > 1024) live_rate_.speed = 0.8;   // the 1.7B's: the first live request goes by it
        const std::string P = W + "code_predictor.";
        pred_w_ = cpu_decoder::load_qwen3(pool_, g, pd, P + "model.layers.", P + "model.norm.weight", P + "lm_head.0.weight", P + "lm_head.0.weight",
                                          true, true);
        predictor_ = std::make_unique<cpu_decoder::Decoder>(pred_w_, pool_);
        for (size_t i = 0; i + 1 < groups_; ++i) {
            pred_head_.push_back(cpu_decoder::make_linear(pool_, g, {{P + "lm_head." + std::to_string(i) + ".weight", codebook_}}, pd.dim, true));
            pred_emb_.emplace_back(g, P + "model.codec_embedding." + std::to_string(i) + ".weight", td.dim);
        }
        if (g.has_tensor(P + "small_to_mtp_projection.weight"))
            mtp_ = cpu_decoder::make_linear(pool_, g, {{P + "small_to_mtp_projection.weight", pd.dim}}, td.dim, true,
                                            g.has_tensor(P + "small_to_mtp_projection.bias") ? P + "small_to_mtp_projection.bias" : "");
        else if (td.dim != pd.dim)
            throw std::runtime_error("qwen3 tts: the code predictor's input projection is missing");
        text_emb_ = cpu_decoder::Embedding(g, W + "model.text_embedding.weight", text_width_);
        fc1_ = cpu_decoder::make_linear(pool_, g, {{W + "text_projection.linear_fc1.weight", text_width_}}, text_width_, true,
                                        W + "text_projection.linear_fc1.bias");
        fc2_ = cpu_decoder::make_linear(pool_, g, {{W + "text_projection.linear_fc2.weight", td.dim}}, text_width_, true,
                                        W + "text_projection.linear_fc2.bias");
        const std::vector<float> special = text_rows({tts_bos_, tts_eos_, tts_pad_});
        bos_row_.assign(special.begin(), special.begin() + static_cast<std::ptrdiff_t>(td.dim));
        eos_row_.assign(special.begin() + static_cast<std::ptrdiff_t>(td.dim), special.begin() + static_cast<std::ptrdiff_t>(2 * td.dim));
        pad_row_.assign(special.begin() + static_cast<std::ptrdiff_t>(2 * td.dim), special.end());
        const double lm_s = since(t0);

        // the codec
        const json sc = json::parse(text_of(g, "speech_tokenizer/config.json"));
        load_codec(g, sc);
        // Base: the reference's encoders
        if (variant_ == Variant::Base) {
            speech_enc_ = std::make_unique<qwen3_speech::SpeechEncoder>(g, sc.at("encoder_config"));
            speaker_enc_ = std::make_unique<qwen3_speech::SpeakerEncoder>(g, td.dim);
        }
        info_.model = "qwen3_tts";
        info_.sample_rate = kRate;
        info_.flags = variant_ == Variant::Base ? kClone | kReferenceText | kLanguage
                                                : kInstruction | kLanguage | (variant_ == Variant::CustomVoice ? kPresets : 0);
        for (const auto& v : speaker_order_) info_.voices += (info_.voices.empty() ? "" : "\n") + v;
        info_.languages = "auto";
        for (const auto& l : language_order_) info_.languages += "\n" + l;
        info_.default_voice = speaker_order_.empty() ? std::string() : speakers_.count("vivian") ? "vivian" : speaker_order_.front();
        if (timing())
            std::fprintf(stderr, "  timing qwen3 tts: loaded in %.2f s (talker %zu + predictor %zu layers, %.2f GB in %.2f s; codec %.2f GB)\n",
                         since(t0), td.layers, pd.layers, (talker_w_.bytes() + pred_w_.bytes()) / 1e9, lm_s, codec_->bytes() / 1e9);
    }

    const Info& info() const override { return info_; }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    size_t bound(const Request& r) override {
        const Plan p = plan(r);
        return p.chunks.size() * static_cast<size_t>(std::max<int64_t>(0, max_new_ - 1)) * codec_->hop();
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        const Plan p = plan(r);
        Output out(r, kRate, live_rate_, 0.12);
        if (out.live()) {
            std::vector<double> seconds;
            for (const auto& ch : p.chunks) seconds.push_back(tc::seconds_of(ch));
            out.expect(std::move(seconds));
        }
        // the progress' count: an estimate of the frames (about one a character, three a CJK one), grown as needed
        int total = 0;
        for (const auto& ch : p.chunks) {
            int64_t n = 12;
            for (const char32_t c : tc::code_points_of(ch)) n += (c >= 0x3040 && c <= 0x9fff) || (c >= 0xac00 && c <= 0xd7af) ? 3 : 1;
            total += static_cast<int>(std::min<int64_t>(n, max_new_ - 1));
        }
        int done = 0;
        for (size_t i = 0; i < p.chunks.size(); ++i) {
            const auto t0 = Clock::now();
            // an in-context clone: the reference's codes lead, and their audio is cut off (session.cpp decode_speech)
            const size_t lead = p.icl ? ref_codes_.size() / groups_ : 0;
            // live: the codec follows the generator, some frames at a time (the samples of its pass over all of them)
            out.begin(true);
            qwen3_speech::Decoder::Windows windows;
            size_t decoded = 0;
            const auto decode_next = [&](const std::vector<int32_t>& codes) {
                const size_t n = codes.size() / groups_;
                out.add(codec_->decode_windows_next(windows, codes.data() + decoded * groups_, n - decoded));
                decoded = n;
            };
            OnFrame on_frame;
            if (out.live()) {
                if (lead) windows = reference_windows();
                on_frame = [&](const std::vector<int32_t>& codes) {
                    if (out.frame(static_cast<double>(codec_->hop()) / kRate)) decode_next(codes);
                };
            }
            const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
            std::vector<float> trailing;
            std::vector<int32_t> codes = speak(prompt(p.chunks[i], p, trailing), trailing, static_cast<uint32_t>(r.seed), progress, done, total, on_frame);
            const double lm_s = since(t0);
            if (timing() && npu_lm_) std::fprintf(stderr, "  timing qwen3 tts: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
            const auto t1 = Clock::now();
            n_out_frames_ = codes.size() / groups_;
            if (out.live()) {
                decode_next(codes);
            } else {
                if (lead) codes.insert(codes.begin(), ref_codes_.begin(), ref_codes_.end());
                const size_t n = codes.size() / groups_;
                std::vector<float> a = codec_->decode_windows(codes.data(), n, 300, 25, [&] {
                    return !progress || progress("decode", static_cast<int>(i), static_cast<int>(p.chunks.size()));
                });
                if (a.empty() && n) throw Cancelled();
                if (lead) a.erase(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(std::min(a.size(), lead * codec_->hop())));
                out.add(a);
            }
            out.end();
            if (timing())
                std::fprintf(stderr, "  timing qwen3 tts: chunk %zu, %zu frames in %.2f s (%.1f ms a frame), %.2f s of audio decoded in %.2f s\n", i,
                             n_out_frames_, lm_s, n_out_frames_ ? lm_s * 1000.0 / static_cast<double>(n_out_frames_) : 0.0,
                             n_out_frames_ * codec_->hop() / 24000.0, since(t1));
        }
        if (out.empty()) throw std::runtime_error("qwen3 tts: no speech was generated");
        return out.take();
    }

private:
    struct Plan {
        std::vector<std::string> chunks;
        int32_t speaker = -1;
        std::string language;                       // "auto" or a codec_language_id key
        std::vector<int32_t> instruct;              // the instruction's tokens (empty: none)
        bool clone = false, icl = false;            // Base: a clone, in context (with the reference's transcript)
    };

    // The request's checks and chunks (session.cpp's synthesize and make_request, the prompt builders' checks)
    Plan plan(const Request& r) {
        if (trim(r.text).empty()) throw std::invalid_argument("Qwen3 TTS requires text");
        if (variant_ != Variant::Base && (!r.voice_audio.empty() || !trim(r.reference_text).empty()))
            throw std::invalid_argument("This Qwen3 TTS model does not clone voices (its Base checkpoints do)");
        if (r.speed > 0.f && r.speed != 1.f) throw std::invalid_argument("Qwen3 TTS does not take a speed");
        Plan p;
        std::string lang = lower(trim(r.language));
        if (lang.empty()) lang = "auto";
        static const std::pair<const char*, const char*> aliases[] = {{"zh", "chinese"}, {"en", "english"}, {"ja", "japanese"}, {"ko", "korean"},
                                                                      {"de", "german"},  {"fr", "french"},  {"ru", "russian"},  {"pt", "portuguese"},
                                                                      {"es", "spanish"}, {"it", "italian"}};
        for (const auto& [code, name] : aliases)
            if (lang == code) {
                lang = name;
                break;
            }
        if (variant_ == Variant::Base) {
            if (r.voice_audio.empty() || r.voice_rate <= 0)
                throw std::invalid_argument("Qwen3 TTS Base clones a voice: it requires voice_audio (and its reference_text for the in-context clone)");
            if (!trim(r.voice).empty()) throw std::invalid_argument("Qwen3 TTS Base has no preset voices: it clones voice_audio");
            if (!trim(r.instruction).empty()) throw std::invalid_argument("Qwen3 TTS Base does not take an instruction");
            p.clone = true;
            p.icl = !trim(r.reference_text).empty();
        } else if (variant_ == Variant::CustomVoice) {
            const std::string speaker = lower(trim(r.voice));
            if (speaker.empty()) throw std::invalid_argument("Qwen3 TTS CustomVoice requires a speaker (sf_speech_info lists them)");
            const auto s = speakers_.find(speaker);
            if (s == speakers_.end()) throw std::invalid_argument("Qwen3 TTS has no speaker " + r.voice);
            p.speaker = s->second;
            const auto d = dialects_.find(speaker);
            if ((lang == "chinese" || lang == "auto") && d != dialects_.end()) lang = d->second;
        } else if (!trim(r.voice).empty()) {
            throw std::invalid_argument("Qwen3 TTS VoiceDesign makes its voice from the instruction (no preset voices)");
        }
        if (lang != "auto" && !languages_.count(lang)) throw std::invalid_argument("Qwen3 TTS does not speak " + r.language);
        p.language = lang;
        if (!r.instruction.empty()) {
            p.instruct = tok_("<|im_start|>user\n" + r.instruction + "<|im_end|>\n");
            if (static_cast<int64_t>(p.instruct.size()) > max_positions_) throw std::invalid_argument("Qwen3 TTS: the instruction is too long");
        }
        p.chunks = tc::split_chunks(r.text, static_cast<int64_t>(kChunk), tc::Mode::Default);
        if (p.chunks.empty()) p.chunks.push_back(r.text);
        if (p.clone) reference(r, p.icl);
        return p;
    }

    // Base: the reference's x-vector, and for an in-context clone its codes and transcript's tokens; kept for the next
    // request of the same clip and transcript
    void reference(const Request& r, bool icl) {
        uint64_t h = 1469598103934665603ull;
        const auto mix = [&](const void* p, size_t n) {
            const auto* b = static_cast<const unsigned char*>(p);
            for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        };
        mix(r.voice_audio.data(), r.voice_audio.size() * sizeof(float));
        mix(&r.voice_rate, sizeof r.voice_rate);
        const std::string text = icl ? r.reference_text : std::string();
        mix(text.data(), text.size());
        if (h == ref_key_) return;
        const auto t0 = Clock::now();
        const std::vector<float> a24 = audio::resample_kaiser(r.voice_audio, r.voice_rate, kRate);
        ref_key_ = 0;                                    // a clip that fails here leaves none, not the last one's key
        xvec_ = speaker_enc_->embed(a24);
        ref_codes_.clear();
        ref_ids_.clear();
        if (icl) {
            size_t frames = 0;
            ref_codes_ = speech_enc_->encode(a24, &frames);
            ref_ids_ = tok_("<|im_start|>assistant\n" + r.reference_text + "<|im_end|>\n");
            if (ref_ids_.size() < 6) throw std::runtime_error("qwen3 tts: the reference text's tokens are too few");
            if (static_cast<int64_t>(ref_ids_.size()) > max_positions_) throw std::invalid_argument("Qwen3 TTS: the reference text is too long");
        }
        ref_key_ = h;
        if (const char* dump = std::getenv("STRIXFLOW_QWEN3TTS_DUMP"); dump && *dump) {
            if (FILE* fp = std::fopen((std::string(dump) + "/qwen3tts_xvector.f32").c_str(), "wb")) {
                std::fwrite(xvec_.data(), 4, xvec_.size(), fp);
                std::fclose(fp);
            }
            if (FILE* fp = std::fopen((std::string(dump) + "/qwen3tts_ref_codes.i32").c_str(), "wb")) {
                std::fwrite(ref_codes_.data(), 4, ref_codes_.size(), fp);
                std::fclose(fp);
            }
        }
        if (timing())
            std::fprintf(stderr, "  timing qwen3 tts: reference %.2f s (%zu frames) encoded in %.2f s\n", a24.size() / 24000.0,
                         ref_codes_.size() / groups_, since(t0));
    }

    // The codec after an in-context clone's reference frames, kept with the reference (live speech goes on from a copy)
    const qwen3_speech::Decoder::Windows& reference_windows() {
        if (ref_windows_key_ != ref_key_ || !ref_windows_.frames) {
            ref_windows_ = {};
            codec_->decode_windows_next(ref_windows_, ref_codes_.data(), ref_codes_.size() / groups_);
            ref_windows_key_ = ref_key_;
        }
        return ref_windows_;
    }

    // build_prompt_state: the prompt's rows [P][dim]; trailing: the text rows fed one a step after it (empty: tts_pad)
    std::vector<float> prompt(const std::string& text, const Plan& p, std::vector<float>& trailing) {
        trailing.clear();
        const size_t D = talker_w_.d.dim;
        const std::vector<int32_t> ids = tok_("<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n");
        if (static_cast<int64_t>(ids.size()) > max_positions_) throw std::invalid_argument("Qwen3 TTS: a text chunk is too long");
        if (ids.size() < 8) throw std::runtime_error("qwen3 tts: the prompt's tokens are too few");
        if (const char* dump = std::getenv("STRIXFLOW_QWEN3TTS_DUMP"); dump && *dump) {
            // the checks' inputs: [n ids, ids, n instruct, instruct, speaker, language id (-1: auto)]
            if (FILE* fp = std::fopen((std::string(dump) + "/qwen3tts_prompt.i32").c_str(), "wb")) {
                std::vector<int32_t> v{static_cast<int32_t>(ids.size())};
                v.insert(v.end(), ids.begin(), ids.end());
                v.push_back(static_cast<int32_t>(p.instruct.size()));
                v.insert(v.end(), p.instruct.begin(), p.instruct.end());
                v.push_back(p.speaker);
                v.push_back(p.language == "auto" ? -1 : languages_.at(p.language));
                std::fwrite(v.data(), 4, v.size(), fp);
                std::fclose(fp);
            }
        }
        std::vector<float> rows;
        const auto append = [&](const std::vector<float>& v) { rows.insert(rows.end(), v.begin(), v.end()); };
        if (!p.instruct.empty()) append(text_rows(p.instruct));
        append(text_rows({ids[0], ids[1], ids[2]}));
        std::vector<int32_t> codec = p.language == "auto" ? std::vector<int32_t>{nothink_, think_bos_, think_eos_}
                                                           : std::vector<int32_t>{think_, think_bos_, languages_.at(p.language), think_eos_};
        if (p.speaker >= 0) codec.push_back(p.speaker);
        constexpr int32_t kXvec = -2;                       // the clone's x-vector in the speaker's place
        if (p.clone) codec.push_back(kXvec);
        codec.push_back(codec_pad_);
        codec.push_back(codec_bos_);
        std::vector<float> row(D);
        const auto codec_row = [&](int32_t id, const std::vector<float>& text_row) {
            if (id == kXvec) std::copy(xvec_.begin(), xvec_.end(), row.begin());
            else talker_w_.embed.row(id, row.data());
            for (size_t e = 0; e < D; ++e) row[e] += text_row[e];
            append(row);
        };
        for (size_t i = 0; i + 2 < codec.size(); ++i) codec_row(codec[i], pad_row_);
        codec_row(codec[codec.size() - 2], bos_row_);
        const std::vector<int32_t> text_ids(ids.begin() + 3, ids.end() - 5);
        if (p.icl) {
            // [reference text | text | tts_eos] beside [codec_bos | the reference's frames]
            std::vector<int32_t> both(ref_ids_.begin() + 3, ref_ids_.end() - 2);
            both.insert(both.end(), text_ids.begin(), text_ids.end());
            std::vector<float> te = text_rows(both);
            te.insert(te.end(), eos_row_.begin(), eos_row_.end());
            const size_t F = ref_codes_.size() / groups_, R = F + 1, Tn = te.size() / D;
            std::vector<float> rc(R * D, 0.f), t(D);
            talker_w_.embed.row(codec_bos_, rc.data());
            for (size_t f = 0; f < F; ++f) {
                float* dst = rc.data() + (f + 1) * D;
                talker_w_.embed.row(ref_codes_[f * groups_], dst);
                for (size_t gi = 1; gi < groups_; ++gi) {
                    pred_emb_[gi - 1].row(ref_codes_[f * groups_ + gi], t.data());
                    for (size_t e = 0; e < D; ++e) dst[e] += t[e];
                }
            }
            for (size_t i = 0; i < R; ++i) {
                const float* tx = i < Tn ? te.data() + i * D : pad_row_.data();
                for (size_t e = 0; e < D; ++e) rc[i * D + e] += tx[e];
            }
            append(rc);
            if (Tn > R) trailing.assign(te.begin() + static_cast<std::ptrdiff_t>(R * D), te.end());
            return rows;
        }
        std::vector<float> tr = text_rows(text_ids);
        tr.insert(tr.end(), eos_row_.begin(), eos_row_.end());
        std::vector<float> pad(D);
        talker_w_.embed.row(codec_pad_, pad.data());
        for (size_t i = 0; i < text_ids.size() + 1; ++i)
            for (size_t e = 0; e < D; ++e) tr[i * D + e] += pad[e];
        append(tr);
        codec_row(codec.back(), pad_row_);
        return rows;
    }

    // y [rows, L.out] = L(x [rows, L.in]), x rounded to bf16
    void linear(const DLinear& L, const float* x, size_t rows, float* y) {
        xb_.resize(rows * L.in);
        for (size_t r = 0; r < rows; ++r) cpu_text::bf16_row(isa_, x + r * L.in, nullptr, 1.f, xb_.data() + r * L.in, L.in);
        cpu_decoder::gemm(pool_, isa_, rows, {{xb_.data(), L.in, &L, y, L.out, false}});
    }

    // The text projection of tokens: fc2(SiLU(fc1(text_embedding(ids)))) [n][dim]
    std::vector<float> text_rows(const std::vector<int32_t>& ids) {
        const size_t n = ids.size();
        std::vector<float> e(n * text_width_), h(n * fc1_.out), out(n * fc2_.out);
        for (size_t i = 0; i < n; ++i) text_emb_.row(ids[i], e.data() + i * text_width_);
        linear(fc1_, e.data(), n, h.data());
        for (float& v : h) v = cpu_text::silu(v);
        linear(fc2_, h.data(), n, out.data());
        return out;
    }

    void load_codec(const gguf::File& g, const json& cj) {
        const json& d = cj.at("decoder_config");
        qwen3_speech::Config c;
        c.codebook_size = d.at("codebook_size").get<size_t>();
        c.dim = d.at("codebook_dim").get<size_t>() / 2;
        c.quantizers = d.at("num_quantizers").get<size_t>();
        c.semantic = d.value("num_semantic_quantizers", size_t{1});
        c.hidden = d.at("hidden_size").get<size_t>();
        c.latent = d.at("latent_dim").get<size_t>();
        c.inter = d.at("intermediate_size").get<size_t>();
        c.decoder_dim = d.at("decoder_dim").get<size_t>();
        c.layers = d.at("num_hidden_layers").get<size_t>();
        c.heads = d.at("num_attention_heads").get<size_t>();
        c.kv_heads = d.value("num_key_value_heads", c.heads);
        c.head_dim = d.at("head_dim").get<size_t>();
        c.window = d.at("sliding_window").get<size_t>();
        c.eps = d.value("rms_norm_eps", 1e-5f);
        c.theta = d.value("rope_theta", 10000.f);
        c.upsample_rates = d.at("upsample_rates").get<std::vector<size_t>>();
        c.upsampling_ratios = d.at("upsampling_ratios").get<std::vector<size_t>>();
        if (c.quantizers != groups_ || c.codebook_size != codebook_ || c.semantic != 1 || c.upsample_rates.size() != 4)
            throw std::runtime_error("qwen3 tts: an unsupported speech tokenizer configuration");
        const std::string T = "speech_tokenizer_weights/decoder.";
        const size_t S = c.codebook_size, Dm = c.dim, H = c.hidden, L = c.latent, A = c.heads * c.head_dim, KV = c.kv_heads * c.head_dim,
                     I = c.inter;
        const auto f = [&](const std::string& n, size_t count) { return g.floats(T + n, count); };
        // a codebook: embedding_sum / max(cluster_usage, 1e-5)
        const auto book = [&](const std::string& n, std::vector<float>& dst) {
            const std::vector<float> usage = f(n + "cluster_usage", S), sum = f(n + "embedding_sum", S * Dm);
            for (size_t k = 0; k < S; ++k) {
                const float den = std::max(usage[k], 1.0e-5f);
                for (size_t e = 0; e < Dm; ++e) dst.push_back(sum[k * Dm + e] / den);
            }
        };
        const auto snake = [&](const std::string& n, size_t ch, std::vector<float>& a, std::vector<float>& ib) {
            a = f(n + "alpha", ch);
            ib = f(n + "beta", ch);
            for (float& v : a) v = std::exp(v);
            for (float& v : ib) v = 1.0f / (std::exp(v) + 1.0e-9f);
        };
        qwen3_speech::Weights w;
        book("quantizer.rvq_first.vq.layers.0._codebook.", w.cb_first);
        for (size_t q = 0; q + 1 < c.quantizers; ++q) book("quantizer.rvq_rest.vq.layers." + std::to_string(q) + "._codebook.", w.cb_rest);
        w.proj_first = f("quantizer.rvq_first.output_proj.weight", H * Dm);
        w.proj_rest = f("quantizer.rvq_rest.output_proj.weight", H * Dm);
        w.pre_w = f("pre_conv.conv.weight", L * H * 3);
        w.pre_b = f("pre_conv.conv.bias", L);
        w.in_w = f("pre_transformer.input_proj.weight", H * L);
        w.in_b = f("pre_transformer.input_proj.bias", H);
        for (size_t i = 0; i < c.layers; ++i) {
            const std::string p = "pre_transformer.layers." + std::to_string(i) + ".";
            qwen3_speech::Weights::Layer l;
            l.ln1 = f(p + "input_layernorm.weight", H);
            l.ln2 = f(p + "post_attention_layernorm.weight", H);
            l.ls1 = f(p + "self_attn_layer_scale.scale", H);
            l.ls2 = f(p + "mlp_layer_scale.scale", H);
            l.wq = f(p + "self_attn.q_proj.weight", A * H);
            l.wk = f(p + "self_attn.k_proj.weight", KV * H);
            l.wv = f(p + "self_attn.v_proj.weight", KV * H);
            l.wo = f(p + "self_attn.o_proj.weight", H * A);
            l.wg = f(p + "mlp.gate_proj.weight", I * H);
            l.wu = f(p + "mlp.up_proj.weight", I * H);
            l.wd = f(p + "mlp.down_proj.weight", H * I);
            w.layers.push_back(std::move(l));
        }
        w.norm = f("pre_transformer.norm.weight", H);
        w.out_w = f("pre_transformer.output_proj.weight", L * H);
        w.out_b = f("pre_transformer.output_proj.bias", L);
        for (size_t i = 0; i < c.upsampling_ratios.size(); ++i) {
            const std::string p = "upsample." + std::to_string(i) + ".";
            const size_t s = c.upsampling_ratios[i];
            qwen3_speech::Weights::Up u;
            u.tw = f(p + "0.conv.weight", L * L * s);
            u.tb = f(p + "0.conv.bias", L);
            u.dw = f(p + "1.dwconv.conv.weight", L * 7);
            u.dw_b = f(p + "1.dwconv.conv.bias", L);
            u.ln_w = f(p + "1.norm.weight", L);
            u.ln_b = f(p + "1.norm.bias", L);
            u.gamma = f(p + "1.gamma", L);
            u.w1 = f(p + "1.pwconv1.weight", 4 * L * L);
            u.b1 = f(p + "1.pwconv1.bias", 4 * L);
            u.w2 = f(p + "1.pwconv2.weight", L * 4 * L);
            u.b2 = f(p + "1.pwconv2.bias", L);
            w.ups.push_back(std::move(u));
        }
        w.conv0_w = f("decoder.0.conv.weight", c.decoder_dim * L * 7);
        w.conv0_b = f("decoder.0.conv.bias", c.decoder_dim);
        size_t in = c.decoder_dim;
        for (size_t i = 0; i < c.upsample_rates.size(); ++i) {
            const std::string p = "decoder." + std::to_string(i + 1) + ".block.";
            const size_t r = c.upsample_rates[i], ch = in / 2;
            qwen3_speech::Weights::Block b;
            snake(p + "0.", in, b.a, b.ib);
            b.up_w = f(p + "1.conv.weight", in * ch * 2 * r);
            b.up_b = f(p + "1.conv.bias", ch);
            for (size_t u = 0; u < 3; ++u) {
                const std::string q = p + std::to_string(u + 2) + ".";
                auto& U = b.units[u];
                snake(q + "act1.", ch, U.a1, U.ib1);
                snake(q + "act2.", ch, U.a2, U.ib2);
                U.w1 = f(q + "conv1.conv.weight", ch * ch * 7);
                U.b1 = f(q + "conv1.conv.bias", ch);
                U.w2 = f(q + "conv2.conv.weight", ch * ch);
                U.b2 = f(q + "conv2.conv.bias", ch);
            }
            w.blocks.push_back(std::move(b));
            in = ch;
        }
        snake("decoder." + std::to_string(c.upsample_rates.size() + 1) + ".", in, w.out_a, w.out_ib);
        w.conv_out_w = f("decoder." + std::to_string(c.upsample_rates.size() + 2) + ".conv.weight", in * 7);
        w.conv_out_b = f("decoder." + std::to_string(c.upsample_rates.size() + 2) + ".conv.bias", 1);
        codec_ = std::make_unique<qwen3_speech::Decoder>(c, std::move(w));
    }

    // ---- generation (Qwen3TalkerStepRuntime::generate): the codes [frames][groups] of a prompt; on_frame (may be empty)
    // gets the codes so far after each frame
    std::vector<int32_t> speak(std::vector<float> x, const std::vector<float>& trailing, uint32_t seed, const Progress& progress, int& done,
                               int& total, const OnFrame& on_frame) {
        const size_t D = talker_w_.d.dim, Dp = pred_w_.d.dim, P = x.size() / D;
        std::mt19937 rng(seed);
        cpu_decoder::KvCache cache(talker_w_.d.layers, talker_w_.d.kv_heads, talker_w_.d.head_dim, P + 256);
        std::vector<float> logits(vocab_), scores, sub(codebook_), hidden(D), frame(D), t(D), pin(2 * Dp), state(Dp);
        talker_->forward(cache, x.data(), P, logits.data());
        std::copy(x.end() - static_cast<std::ptrdiff_t>(D), x.end(), hidden.begin());
        std::vector<char> seen(vocab_, 0);
        std::vector<int32_t> codes, fc(groups_), order;
        std::vector<double> weights;
        cpu_decoder::KvCache pc(pred_w_.d.layers, pred_w_.d.kv_heads, pred_w_.d.head_dim, groups_ + 1);
        const float ninf = -std::numeric_limits<float>::infinity();
        // rows of the talker's width into the predictor's
        const auto to_pred = [&](const float* in, size_t rows, float* out) {
            if (mtp_.out) linear(mtp_, in, rows, out);
            else std::copy(in, in + rows * D, out);
        };
        // the predictor's head g on its final-normed last row (in place)
        const auto head = [&](size_t gi, float* row) {
            cpu_text::rms_row(row, row, Dp, pred_w_.norm.data(), pred_w_.d.eps);
            linear(pred_head_[gi], row, 1, sub.data());
        };
        // the checks: every draw's logits (the talker's raw, the predictor's) into qwen3tts_logits.f32
        FILE* dump_logits = nullptr;
        if (const char* dump = std::getenv("STRIXFLOW_QWEN3TTS_DUMP"); dump && *dump) dump_logits = std::fopen((std::string(dump) + "/qwen3tts_logits.f32").c_str(), "wb");
        struct Closer {
            FILE*& f;
            ~Closer() {
                if (f) std::fclose(f);
            }
        } closer{dump_logits};
        for (int64_t step = 0; step < max_new_; ++step) {
            if (progress && step % 8 == 0) {
                total = std::max(total, done + 1);
                if (!progress("step", done, total)) throw Cancelled();
            }
            // the first code
            if (dump_logits) std::fwrite(logits.data(), 4, logits.size(), dump_logits);
            scores = logits;
            if (step < 2) scores[static_cast<size_t>(codec_eos_)] = ninf;
            for (size_t i = vocab_ > 1024 ? vocab_ - 1024 : 0; i < vocab_; ++i)
                if (static_cast<int32_t>(i) != codec_eos_) scores[i] = ninf;
            for (size_t i = 0; i < vocab_; ++i)
                if (seen[i]) scores[i] = scores[i] < 0.f ? scores[i] * sampling_.repetition : scores[i] / sampling_.repetition;
            fc[0] = hf_sample(scores, sampling_.top_k, sampling_.top_p, sampling_.temperature, rng, order, weights);
            if (fc[0] == codec_eos_ || step + 1 >= max_new_) break;
            seen[static_cast<size_t>(fc[0])] = 1;
            // the predictor: [hidden, codec_emb(code 0)], then a row per group
            std::vector<float> two(2 * D);
            std::copy(hidden.begin(), hidden.end(), two.begin());
            talker_w_.embed.row(fc[0], two.data() + D);
            to_pred(two.data(), 2, pin.data());
            pc.len = 0;
            predictor_->forward(pc, pin.data(), 2, nullptr);
            std::copy(pin.begin() + static_cast<std::ptrdiff_t>(Dp), pin.begin() + static_cast<std::ptrdiff_t>(2 * Dp), state.begin());
            for (size_t gi = 1; gi < groups_; ++gi) {
                head(gi - 1, state.data());
                if (dump_logits) std::fwrite(sub.data(), 4, sub.size(), dump_logits);
                fc[gi] = hf_sample(sub, sampling_.sub_top_k, sampling_.sub_top_p, sampling_.sub_temperature, rng, order, weights);
                if (gi + 1 < groups_) {
                    pred_emb_[gi - 1].row(fc[gi], t.data());
                    to_pred(t.data(), 1, state.data());
                    predictor_->forward(pc, state.data(), 1, nullptr);
                }
            }
            codes.insert(codes.end(), fc.begin(), fc.end());
            ++done;
            if (on_frame) on_frame(codes);
            // the next frame: the text row (the prompt's trailing text, then tts_pad) plus the frame's codec rows
            talker_w_.embed.row(fc[0], frame.data());
            for (size_t gi = 1; gi < groups_; ++gi) {
                pred_emb_[gi - 1].row(fc[gi], t.data());
                for (size_t e = 0; e < D; ++e) frame[e] += t[e];
            }
            const size_t tstep = static_cast<size_t>(step);
            const float* text_row = (tstep + 1) * D <= trailing.size() ? trailing.data() + tstep * D : pad_row_.data();
            for (size_t e = 0; e < D; ++e) frame[e] += text_row[e];
            talker_->forward(cache, frame.data(), 1, logits.data());
            std::copy(frame.begin(), frame.end(), hidden.begin());
        }
        if (const char* dump = std::getenv("STRIXFLOW_QWEN3TTS_DUMP"); dump && *dump) {
            if (FILE* fp = std::fopen((std::string(dump) + "/qwen3tts_codes.i32").c_str(), "wb")) {
                std::fwrite(codes.data(), 4, codes.size(), fp);
                std::fclose(fp);
            }
        }
        if (codes.empty()) throw std::runtime_error("qwen3 tts: no codec frames were generated");
        return codes;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Info info_;
    Tokenize tok_;
    Variant variant_ = Variant::CustomVoice;
    size_t vocab_ = 0, groups_ = 16, codebook_ = 2048, text_width_ = 0;
    int64_t max_new_ = 2048, max_positions_ = 32768;
    int32_t tts_bos_ = 0, tts_eos_ = 0, tts_pad_ = 0;
    int32_t codec_bos_ = 0, codec_eos_ = 0, codec_pad_ = 0, think_ = 0, nothink_ = 0, think_bos_ = 0, think_eos_ = 0;
    std::map<std::string, int32_t> languages_, speakers_;
    std::map<std::string, std::string> dialects_;
    std::vector<std::string> language_order_, speaker_order_;
    Sampling sampling_;
    cpu_decoder::Weights talker_w_, pred_w_;
    std::unique_ptr<cpu_decoder::Decoder> talker_, predictor_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the talker's frame steps on the NPU (null: they run on the CPU)
    cpu_decoder::Embedding text_emb_;
    std::vector<cpu_decoder::Embedding> pred_emb_;
    std::vector<DLinear> pred_head_;
    DLinear fc1_, fc2_, mtp_;
    std::vector<float> bos_row_, eos_row_, pad_row_;
    std::unique_ptr<qwen3_speech::Decoder> codec_;
    std::unique_ptr<qwen3_speech::SpeechEncoder> speech_enc_;
    std::unique_ptr<qwen3_speech::SpeakerEncoder> speaker_enc_;
    std::vector<float> xvec_;                       // Base: the reference's x-vector, its codes and transcript's tokens
    std::vector<int32_t> ref_codes_, ref_ids_;
    uint64_t ref_key_ = 0, ref_windows_key_ = 0;
    qwen3_speech::Decoder::Windows ref_windows_;
    size_t n_out_frames_ = 0;
    LiveRate live_rate_{0.5};
    avector<uint16_t> xb_;
};

}  // namespace

bool is_qwen3tts(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "generation_config.json", "vocab.json", "merges.txt", "tokenizer_config.json", "speech_tokenizer/config.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        const std::string type = c.value("tts_model_type", std::string());
        if (type != "custom_voice" && type != "voice_design" && type != "base") return no("its config.json is not Qwen3 TTS's");
        if (type == "base")
            for (const char* n : {"model_weights/speaker_encoder.fc.weight", "model_weights/speaker_encoder.blocks.3.tdnn2.conv.weight",
                                  "speech_tokenizer_weights/encoder.encoder.layers.0.conv.weight",
                                  "speech_tokenizer_weights/encoder.quantizer.acoustic_residual_vector_quantizer.layers.14.codebook.embed_sum"})
                if (!g.has_tensor(n)) return no(std::string("it is a Qwen3 TTS Base checkpoint without ") + n);
        if (c.value("tokenizer_type", std::string()) != "qwen3_tts_tokenizer_12hz") return no("its speech tokenizer is not qwen3_tts_tokenizer_12hz");
        const json& t = c.at("talker_config");
        if (t.at("num_code_groups").get<int>() != 16) return no("its talker does not make 16 code groups");
        for (const char* n : {"model_weights/talker.model.layers.0.self_attn.q_proj.weight", "model_weights/talker.codec_head.weight",
                              "model_weights/talker.code_predictor.lm_head.14.weight", "model_weights/talker.text_projection.linear_fc1.weight",
                              "speech_tokenizer_weights/decoder.decoder.6.conv.weight"})
            if (!g.has_tensor(n)) return no(std::string("it has no ") + n);
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not Qwen3 TTS's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_qwen3tts(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, bool npu) {
    return std::make_unique<Qwen3TtsModel>(std::move(g), make_tokenizer, npu);
}

}  // namespace open_diffusion::speech

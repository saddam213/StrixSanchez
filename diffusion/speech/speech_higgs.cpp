// Higgs Audio v3 TTS (Boson AI's higgs-tts-3-4b, Boson Higgs Audio v3 Research and Non-Commercial License; audio.cpp's
// higgs_audio_tts family) from audio.cpp's GGUF: speech in the model's own voice for a seed, or a clone of a reference
// clip (with or without its transcript), with the model's inline control tags (emotion, style, prosody, sound effects)
// written in the text. The language model is a token-by-token generator with its Q8_0 weights kept 8-bit
// (cpu_decoder.hpp): its token steps run on the NPU where the library has a program of its shape (npu_lm_set.hpp,
// README "Token steps on the NPU"), else on the CPU as the rest: the prompt and the codec, the Higgs Audio v2
// tokenizer of higgs_codec.hpp (its weights under Boson's own names in this file).
//
//   text      chunks of at most 300 code points (text_chunking.hpp, Default mode; audio.cpp's session.cpp cuts 1024, where the
//             model can run to its 2048 steps without ending and lose the text: a 588-character paragraph, seed 1, in
//             both; STRIXFLOW_HIGGS_CHUNK=<n> sets another budget); without a
//             reference, every chunk after the first is anchored to the first's voice (its codes and text as the
//             reference), with the seed + i (audio.cpp: the same seed, with which a chunk can say its reference again);
//             the tokens are the GGUF's tokenizer.json (Qwen2's byte-level BPE, the tags special tokens)
//   prompt    <|tts|> [<|ref_text|> the reference's transcript] [<|ref_audio|> the reference's codes in the delay
//             pattern, one row a frame] <|text|> the text <|audio|>; a text row is its token's embedding, a reference
//             row the sum of its 8 codes' embeddings (code + 1026 k of the modality table)
//   AR        Qwen3 4B (36 layers at 2560, 32 / 8 heads of 128, RoPE 1e6); the logits of 8 codebooks of 1026 (1024
//             codes, BOC, EOC) are the final-normed row times the modality table; per step the 8 codebooks are drawn
//             (temperature 0.8, top-k 30 over the scores, top-p 0.8 over the probabilities) by audio.cpp's seeded draw:
//             the maximum of log p plus a Gumbel value hashed from the seed, the call (step x 8 + codebook) and the code
//             (sglang's murmur hash), so there is no random state; the delay pattern: codebook k waits k steps (BOC),
//             EOC on the first codebook ends the speech 6 steps later; the next row is the sum of the step's 8 codes'
//             embeddings; at most 2048 steps a chunk (the audio made so far is kept when it runs out)
//   codec     the delay pattern undone, codes past 1023 as 0; 8 copies of the last frame after the end (the decoder is
//             not causal), the whole at once up to 512 frames, else windows of 128 with 32 frames of context a side;
//             25 frames a second at 24 kHz
//   live      (Request::on_audio) a sentence at a time, the later ones anchored to the first; decoded while it is made, in
//             windows with 12 frames of context a side: more than the decoder reaches (10.5), so the samples are the same
//   clone     the reference mixed to mono, resampled to 24 kHz (torchaudio's Hann sinc), at least 1 s, zeros to a whole
//             frame; the codec's encoder (HuBERT on it at 16 kHz and DAC's encoder): its codes, kept for the next request
//             of the same clip
// instruction_utf8 (an addition of ours; audio.cpp reads tags in the text only): comma separated tag names of the model's
// catalog put before each chunk, as the model card's sentence-level tags are (elation, whispering, speed_slow, ...).
#include "speech_higgs.hpp"

#include "audio_frontend.hpp"
#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "higgs_codec.hpp"
#include "npu_lm_set.hpp"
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
#include <numeric>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using Clock = std::chrono::steady_clock;
namespace tc = text_chunking;

constexpr int32_t kBoc = 1024, kEoc = 1025;
constexpr size_t kTextChunk = 300;                  // audio.cpp: 1024 (STRIXFLOW_HIGGS_CHUNK=1024)
constexpr int64_t kMaxTokens = 2048;
constexpr int64_t kTailFrames = 8, kFullDecode = 512, kWindow = 128, kContext = 32;
constexpr size_t kLiveContext = 12, kLiveFrames = 10;                     // frames a side; the fewest decoded at once
constexpr const char* kCodecPrefix = "tied.embedding.modality_embeddings.0.model.";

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

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// ---------------------------------------------------------------------------------------------------- the draw

uint32_t rotl32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }

uint32_t fmix32(uint32_t v) {
    v ^= v >> 16;
    v *= 0x85EBCA6Bu;
    v ^= v >> 13;
    v *= 0xC2B2AE35u;
    v ^= v >> 16;
    return v;
}

uint32_t murmur3_mix(uint32_t h, uint32_t k) {
    k *= 0xCC9E2D51u;
    k = rotl32(k, 15);
    k *= 0x1B873593u;
    h ^= k;
    h = rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

// audio.cpp's sglang_murmur_hash32 and the Gumbel value from it
double gumbel(uint64_t seed, uint32_t position, uint32_t column) {
    uint32_t h = 0;
    h = murmur3_mix(h, static_cast<uint32_t>(seed & 0xFFFFFFFFull));
    h = murmur3_mix(h, static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFull));
    h = murmur3_mix(h, position);
    h = murmur3_mix(h, column);
    h ^= 16u;
    const uint32_t hashed = fmix32(h);
    const double x = static_cast<double>(hashed) / static_cast<double>(std::numeric_limits<uint32_t>::max());
    const double log_x = std::max(std::log(x), std::numeric_limits<double>::lowest());
    return -std::log(-log_x);
}

// audio.cpp's sample_codebook_row with a seed: scores / temperature, top-k over the scores (the k-th's ties kept), the
// probabilities of the kept (float, normalized in double), top-p (a stable sort, the prefix to top_p, ties of its last
// kept), renormalized, then the maximum of log p + Gumbel
struct Draw {
    std::vector<float> scores, probs;
    std::vector<int64_t> order, kept;

    int32_t operator()(const float* logits, int64_t V, float temperature, int64_t top_k, float top_p, uint64_t seed, uint64_t call) {
        kept.clear();
        scores.resize(static_cast<size_t>(V));
        for (int64_t i = 0; i < V; ++i) scores[static_cast<size_t>(i)] = logits[i] / temperature;
        const int64_t k = std::min<int64_t>(top_k, V);
        if (k > 0 && k < V) {
            order.resize(static_cast<size_t>(V));
            std::iota(order.begin(), order.end(), 0);
            const auto kth = order.begin() + static_cast<std::ptrdiff_t>(k - 1);
            std::nth_element(order.begin(), kth, order.end(), [&](int64_t a, int64_t b) {
                return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
            });
            const float threshold = scores[static_cast<size_t>(*kth)];
            for (int64_t i = 0; i < V; ++i)
                if (scores[static_cast<size_t>(i)] >= threshold) kept.push_back(i);
        }
        // the probabilities
        float mx = -std::numeric_limits<float>::infinity();
        if (kept.empty()) {
            for (const float s : scores)
                if (std::isfinite(s)) mx = std::max(mx, s);
        } else {
            for (const int64_t i : kept)
                if (std::isfinite(scores[static_cast<size_t>(i)])) mx = std::max(mx, scores[static_cast<size_t>(i)]);
        }
        if (!std::isfinite(mx)) throw std::runtime_error("higgs tts: no finite logits");
        probs.assign(static_cast<size_t>(V), 0.f);
        double total = 0;
        const auto put = [&](int64_t i) {
            const float s = scores[static_cast<size_t>(i)];
            if (!std::isfinite(s) && kept.empty()) return;
            const float v = static_cast<float>(std::exp(static_cast<double>(s - mx)));
            probs[static_cast<size_t>(i)] = v;
            total += static_cast<double>(v);
        };
        if (kept.empty())
            for (int64_t i = 0; i < V; ++i) put(i);
        else
            for (const int64_t i : kept) put(i);
        if (!(total > 0.0)) throw std::runtime_error("higgs tts: the probability mass is invalid");
        float inv = static_cast<float>(1.0 / total);
        for (float& p : probs) p *= inv;
        // top-p
        if (top_p < 1.0F) {
            if (kept.empty())
                for (int64_t i = 0; i < V; ++i)
                    if (probs[static_cast<size_t>(i)] > 0.0F) kept.push_back(i);
            std::stable_sort(kept.begin(), kept.end(), [&](int64_t a, int64_t b) { return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)]; });
            float cumulative = 0.0F, threshold = probs[static_cast<size_t>(kept.front())];
            for (const int64_t i : kept) {
                threshold = probs[static_cast<size_t>(i)];
                cumulative += threshold;
                if (cumulative >= top_p) break;
            }
            size_t n = 0;
            for (const int64_t i : kept) {
                float& p = probs[static_cast<size_t>(i)];
                if (p < threshold) p = 0.0F;
                else kept[n++] = i;
            }
            kept.resize(n);
            double t2 = 0;
            for (const int64_t i : kept) t2 += static_cast<double>(probs[static_cast<size_t>(i)]);
            inv = static_cast<float>(1.0 / t2);
            for (const int64_t i : kept) probs[static_cast<size_t>(i)] *= inv;
        }
        // the seeded Gumbel draw
        double best_rank = -std::numeric_limits<double>::infinity();
        int32_t best = -1;
        const auto one = [&](int64_t i) {
            const float p = probs[static_cast<size_t>(i)];
            if (!(p > 0.0F)) return;
            const double rank = std::log(static_cast<double>(p)) + gumbel(seed, static_cast<uint32_t>(call & 0xFFFFFFFFull), static_cast<uint32_t>(i));
            if (rank > best_rank) {
                best_rank = rank;
                best = static_cast<int32_t>(i);
            }
        };
        if (kept.empty())
            for (int64_t i = 0; i < V; ++i) one(i);
        else
            for (const int64_t i : kept) one(i);
        if (best < 0) throw std::runtime_error("higgs tts: the draw kept no code");
        return best;
    }
};

// The tags of the model card's catalog (PROMPTING.md), by name
const std::map<std::string, std::string>& tag_catalog() {
    static const std::map<std::string, std::string> tags = [] {
        std::map<std::string, std::string> m;
        for (const char* t : {"affection", "amusement", "anger", "arousal", "awe", "bitterness", "confusion", "contemplation", "contentment",
                              "determination", "disgust", "elation", "enthusiasm", "fear", "helplessness", "longing", "pride", "relief", "sadness",
                              "shame", "surprise"})
            m[t] = std::string("<|emotion:") + t + "|>";
        for (const char* t : {"speed_very_slow", "speed_slow", "speed_fast", "speed_very_fast", "pitch_low", "pitch_high", "expressive_high",
                              "expressive_low", "pause", "long_pause"})
            m[t] = std::string("<|prosody:") + t + "|>";
        for (const char* t : {"singing", "shouting", "whispering"}) m[t] = std::string("<|style:") + t + "|>";
        for (const char* t : {"cough", "laughter", "crying", "screaming", "burping", "humming", "sigh", "sniff", "sneeze"})
            m[t] = std::string("<|sfx:") + t + "|>";
        return m;
    }();
    return tags;
}

// ---------------------------------------------------------------------------------------------------- the model

class HiggsTtsModel final : public NeuTts {
public:
    HiggsTtsModel(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, bool npu)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json c = json::parse(text_of(g, "config.json"));
        const json& t = c.at("text_config");
        const json& a = c.at("audio_encoder_config");
        books_ = a.at("num_codebooks").get<size_t>();
        V_ = a.at("vocab_size").get<int64_t>();
        if (books_ != 8 || V_ != 1026 || !a.value("use_delay_pattern", true)) throw std::runtime_error("higgs tts: an unsupported audio configuration");
        cpu_decoder::Dims d;
        d.layers = t.at("num_hidden_layers").get<size_t>();
        d.dim = t.at("hidden_size").get<size_t>();
        d.ffn = t.at("intermediate_size").get<size_t>();
        d.heads = t.at("num_attention_heads").get<size_t>();
        d.kv_heads = t.at("num_key_value_heads").get<size_t>();
        d.head_dim = t.value("head_dim", d.dim / d.heads);
        d.eps = t.value("rms_norm_eps", 1e-6f);
        d.theta = t.contains("rope_parameters") ? t.at("rope_parameters").value("rope_theta", 1e6) : t.value("rope_theta", 1e6);
        max_positions_ = t.value("max_position_embeddings", int64_t{32768});
        lm_ = cpu_decoder::load_qwen3(pool_, g, d, "body.layers.", "body.norm.weight", "tied.embedding.text_embedding.weight",
                                      "tied.embedding.modality_embeddings.0.embedding.weight", true, false);
        if (lm_.head.out != books_ * static_cast<size_t>(V_)) throw std::runtime_error("higgs tts: the modality table is not 8 x 1026 rows");
        decoder_ = std::make_unique<cpu_decoder::Decoder>(lm_, pool_);
        // the language model's frame steps on the NPU where the library has a program of its shape (npu_lm_set.hpp); the
        // prompt, the eight codebooks' head and the codec stay on the CPU
        if (npu) npu_lm_ = npu_lm::attach_set(*decoder_, pool_, false, "higgs_tts");
        if (npu_lm_) {
            npu_lm_->head_groups = books_;
            live_rate_.speed = 1.9;                   // the first live request goes by it
        }
        codes_emb_ = cpu_decoder::Embedding(g, "tied.embedding.modality_embeddings.0.embedding.weight", d.dim);
        const double lm_s = since(t0);
        // the codec: the Higgs Audio v2 tokenizer's shapes (audio.cpp's codec.cpp constants)
        higgs::Config cc;
        cc.conv_dim = {512, 512, 512, 512, 512, 512, 512};
        cc.conv_kernel = {10, 3, 3, 3, 3, 2, 2};
        cc.conv_stride = {5, 2, 2, 2, 2, 2, 2};
        cc.block_dilations = {1, 1};
        cc.sem_blocks = 2;
        cc.sem_kernel = 3;
        codec_ = std::make_unique<higgs::Codec>(g, false, cc, kCodecPrefix);
        // the tokenizer and its special tokens
        const std::string tj = text_of(g, "tokenizer.json");
        tok_ = make_tokenizer(tj);
        {
            const json tjson = json::parse(tj);
            std::map<std::string, int32_t> added;
            for (const auto& e : tjson.at("added_tokens")) added[e.at("content").get<std::string>()] = e.at("id").get<int32_t>();
            const auto id = [&](const char* n) {
                const auto it = added.find(n);
                if (it == added.end()) throw std::runtime_error(std::string("higgs tts: the tokenizer has no ") + n);
                return it->second;
            };
            tts_ = id("<|tts|>");
            ref_audio_ = id("<|ref_audio|>");
            ref_text_ = id("<|ref_text|>");
            text_ = id("<|text|>");
            audio_ = id("<|audio|>");
        }
        info_.model = "higgs_tts";
        info_.sample_rate = static_cast<int>(codec_->config().sample_rate);
        info_.flags = kClone | kInstruction;
        if (timing())
            std::fprintf(stderr, "  timing higgs tts: loaded in %.2f s (LM %zu layers at %zu, %.2f GB in %.2f s)\n", since(t0), d.layers, d.dim,
                         lm_.bytes() / 1e9, lm_s);
    }

    const Info& info() const override { return info_; }
    bool npu_steps() const override { return npu_lm_ != nullptr; }

    size_t bound(const Request& r) override {
        const Plan p = plan(r);
        return p.pieces.size() * static_cast<size_t>(kMaxTokens - static_cast<int64_t>(books_) + 1) * codec_->config().hop +
               (r.on_audio ? Output::pauses_bound(p.pieces.size(), info_.sample_rate) : 0);
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        const Plan p = plan(r);
        // the reference's codes (a clone)
        const std::vector<int32_t>* ref = nullptr;
        std::string ref_text;
        if (!r.voice_audio.empty()) {
            if (progress && !progress("encode", 0, 1)) throw Cancelled();
            reference(r);
            ref = &ref_codes_;
            ref_text = trim(r.reference_text);
        }
        Output out(r, info_.sample_rate, live_rate_);
        if (out.live()) out.sentences(p.pieces);
        std::vector<int32_t> anchor;
        int done = 0, total = 0;
        for (const auto& c : p.pieces) total += static_cast<int>(std::min<size_t>(tc::code_points_of(c.text).size() * 2 + 16, kMaxTokens));
        for (size_t i = 0; i < p.pieces.size(); ++i) {
            std::vector<int32_t> raw;
            const std::string text = p.prefix + p.pieces[i].text;
            // live: a sentence that stays silent is begun again. A seed of its own for each chunk: with the first one's, whose
            // codes are its reference, the draws can be the same again and the chunk says the first one's words
            bool spoken = false;
            for (int attempt = 0; !spoken && attempt < Output::kAttempts; ++attempt) {
                out.begin(true);
                spoken = speak(text, ref, ref ? ref_text : std::string(), Output::seed_of(r.seed + i, attempt), progress, done, total, raw, out);
            }
            if (out.live()) out.end(p.pauses[i]);
            // anchor later chunks to the first one's voice (no reference given)
            if (r.voice_audio.empty() && p.pieces.size() > 1 && anchor.empty() && spoken) {
                anchor = std::move(raw);
                ref = &anchor;
                ref_text = text;
            }
        }
        if (out.empty()) throw std::runtime_error("higgs tts: no speech was generated");
        return out.take();
    }

private:
    static constexpr Pauses kPauses{0.6, 0.35, 0.7};

    struct Plan {
        std::vector<tc::Piece> pieces;               // audio.cpp's chunks; live, the sentences
        std::vector<double> pauses;                  // live: the seconds after each
        std::string prefix;                          // the instruction's tags
    };

    // The sentences of a live request. A pause tag before or after one lengthens the pause there, which is made here, and does
    // not go to the model: it stays silent up to its limit when a sentence begins with one.
    static void live_plan(Plan& p, const std::string& text, int64_t budget) {
        static const std::pair<std::string, double> kTags[] = {{"<|prosody:long_pause|>", 1.0}, {"<|prosody:pause|>", 0.5}};
        for (tc::Piece& piece : tc::live_pieces(text, budget, tc::Mode::Default)) {
            double before = 0, after = kPauses.after(piece.after);
            for (bool again = true; again;) {
                again = false;
                for (const auto& [tag, seconds] : kTags) {
                    if (piece.text.rfind(tag, 0) == 0) piece.text.erase(0, tag.size()), before += seconds, again = true;
                    else if (piece.text.size() >= tag.size() && piece.text.compare(piece.text.size() - tag.size(), tag.size(), tag) == 0)
                        piece.text.resize(piece.text.size() - tag.size()), after += seconds, again = true;
                }
                piece.text = trim(piece.text);
            }
            if (!p.pauses.empty()) p.pauses.back() += before;                         // none before any speech
            if (piece.text.empty()) continue;
            p.pieces.push_back(std::move(piece));
            p.pauses.push_back(after);
        }
    }

    Plan plan(const Request& r) {
        if (trim(r.text).empty()) throw std::invalid_argument("Higgs Audio v3 TTS requires text");
        if (!trim(r.voice).empty()) throw std::invalid_argument("Higgs Audio v3 TTS has no preset voices: clone voice_audio, or leave the voice to the seed");
        if (r.speed > 0.f && r.speed != 1.f)
            throw std::invalid_argument("Higgs Audio v3 TTS does not take a speed (use the instruction speed_slow, speed_fast, ...)");
        if (r.duration > 0.f) throw std::invalid_argument("Higgs Audio v3 TTS does not take a duration");
        if (!r.voice_audio.empty() && r.voice_rate <= 0) throw std::invalid_argument("the reference voice has no sample rate");
        if (r.voice_audio.empty() && !trim(r.reference_text).empty()) throw std::invalid_argument("Higgs Audio v3 TTS: a reference text without voice_audio");
        Plan p;
        const std::string ins = trim(r.instruction);
        for (size_t at = 0; at < ins.size();) {
            size_t e = ins.find(',', at);
            if (e == std::string::npos) e = ins.size();
            std::string item = lower(trim(ins.substr(at, e - at)));
            at = e + 1;
            if (item.empty()) continue;
            if (item.size() > 4 && item.rfind("<|", 0) == 0) {
                p.prefix += item;
                continue;
            }
            const size_t colon = item.find(':');
            if (colon != std::string::npos) item = item.substr(colon + 1);
            const auto it = tag_catalog().find(item);
            if (it == tag_catalog().end())
                throw std::invalid_argument("Higgs Audio v3 TTS has no tag '" + item +
                                            "' (an emotion such as elation or sadness, a style: singing, shouting, whispering, prosody: speed_slow, "
                                            "speed_fast, pitch_low, pitch_high, expressive_high, ..., or a sound: cough, laughter, sigh, ...)");
            p.prefix += it->second;
        }
        int64_t budget = static_cast<int64_t>(kTextChunk);
        if (const char* v = std::getenv("STRIXFLOW_HIGGS_CHUNK"); v && std::atoi(v) > 0) budget = std::atoi(v);
        if (r.on_audio) live_plan(p, r.text, budget);
        else p.pieces = tc::whole_pieces(tc::split_chunks(r.text, budget, tc::Mode::Default));
        if (p.pieces.empty()) throw std::invalid_argument("Higgs Audio v3 TTS requires text");
        return p;
    }

    // The reference's codes [frames][8], kept for the next request of the same clip
    void reference(const Request& r) {
        uint64_t h = 1469598103934665603ull;
        const auto mix = [&](const void* p, size_t n) {
            const auto* b = static_cast<const unsigned char*>(p);
            for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        };
        mix(r.voice_audio.data(), r.voice_audio.size() * sizeof(float));
        mix(&r.voice_rate, sizeof r.voice_rate);
        if (h == ref_key_ && !ref_codes_.empty()) return;
        const auto t0 = Clock::now();
        const int rate = static_cast<int>(codec_->config().sample_rate);
        std::vector<float> a = r.voice_rate == rate ? r.voice_audio : audio::resample_hann(r.voice_audio, r.voice_rate, rate);
        if (a.size() < static_cast<size_t>(rate)) a.resize(static_cast<size_t>(rate), 0.f);
        const size_t hop = codec_->config().hop;
        a.resize((a.size() + hop - 1) / hop * hop, 0.f);
        if (!codec_->has_encoder()) codec_->load_encoder(*g_);
        size_t frames = 0;
        ref_codes_ = codec_->encode(a, &frames);
        ref_key_ = h;
        if (timing()) std::fprintf(stderr, "  timing higgs tts: reference %.2f s (%zu frames) encoded in %.2f s\n", a.size() / static_cast<double>(rate), frames, since(t0));
        if (const char* dump = std::getenv("STRIXFLOW_HIGGS_DUMP"); dump && *dump)
            if (FILE* fp = std::fopen((std::string(dump) + "/higgs_ref_codes.i32").c_str(), "wb")) {
                std::fwrite(ref_codes_.data(), 4, ref_codes_.size(), fp);
                std::fclose(fp);
            }
    }

    // One chunk: its audio into out, its raw codes [frames][8] into raw. False: live, it stays silent, nothing is made of it.
    bool speak(const std::string& text, const std::vector<int32_t>* ref, const std::string& ref_text, uint64_t seed, const Progress& progress,
               int& done, int& total, std::vector<int32_t>& raw, Output& out) {
        const auto t0 = Clock::now();
        const size_t D = lm_.d.dim, B = books_;
        // the prompt
        std::vector<int32_t> ids{tts_};
        size_t ref_rows = 0;
        std::vector<int32_t> delayed;
        if (ref && !ref->empty()) {
            const size_t F = ref->size() / B;
            ref_rows = F + B - 1;
            delayed.assign(ref_rows * B, kEoc);
            for (size_t k = 0; k < B; ++k) {
                for (size_t f = 0; f < k; ++f) delayed[f * B + k] = kBoc;
                for (size_t f = 0; f < F; ++f) delayed[(k + f) * B + k] = (*ref)[f * B + k];
            }
            if (!ref_text.empty()) {
                ids.push_back(ref_text_);
                const std::vector<int32_t> rt = tok_(ref_text);
                ids.insert(ids.end(), rt.begin(), rt.end());
            }
            ids.push_back(ref_audio_);
        }
        const size_t ref_at = ids.size();
        ids.insert(ids.end(), ref_rows, 0);
        ids.push_back(text_);
        const std::vector<int32_t> tt = tok_(text);
        ids.insert(ids.end(), tt.begin(), tt.end());
        ids.push_back(audio_);
        const size_t P = ids.size();
        if (static_cast<int64_t>(P) + kMaxTokens > max_positions_) throw std::invalid_argument("Higgs Audio v3 TTS: the text or reference is too long");
        std::vector<float> x(P * D), t(D);
        for (size_t i = 0; i < P; ++i) {
            float* row = x.data() + i * D;
            if (i >= ref_at && i < ref_at + ref_rows) {
                std::fill(row, row + D, 0.f);
                for (size_t k = 0; k < B; ++k) {
                    const int32_t code = delayed[(i - ref_at) * B + k];
                    if (code < 0 || code >= V_) throw std::runtime_error("higgs tts: a reference code is out of range");
                    codes_emb_.row(code + static_cast<int32_t>(k * static_cast<size_t>(V_)), t.data());
                    for (size_t e = 0; e < D; ++e) row[e] += t[e];
                }
            } else {
                lm_.embed.row(ids[i], row);
            }
        }
        const char* dump = std::getenv("STRIXFLOW_HIGGS_DUMP");
        if (dump && *dump)
            if (FILE* fp = std::fopen((std::string(dump) + "/higgs_prompt.i32").c_str(), "wb")) {
                std::fwrite(ids.data(), 4, ids.size(), fp);
                std::fclose(fp);
            }
        cpu_decoder::KvCache whole;
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        std::vector<float> logits(lm_.head.out), row(D);
        if (!out.live()) {
            whole.init(lm_.d.layers, lm_.d.kv_heads, lm_.d.head_dim, P + 512);
            decoder_->forward(whole, x.data(), P, logits.data());
        }
        cpu_decoder::KvCache& cache = out.live() ? live_prompt_.forward(*decoder_, lm_.d, x.data(), P, logits.data()) : whole;
        const double prefill_s = since(t0);
        FILE* dump_logits = dump && *dump ? std::fopen((std::string(dump) + "/higgs_logits.f32").c_str(), "wb") : nullptr;
        // the delay pattern's state (sampler.cpp)
        const uint64_t s = seed & 0x7FFFFFFFull;
        int64_t delay = 0, step = 0, delayed_frames = 0, countdown = -1;
        bool finished = false, stopped = false;
        std::vector<int32_t> codes(B), last(B, 0), all;
        // the delay pattern undone: frame f0 up to f1's codes
        const auto codes_of = [&](size_t f0, size_t f1) {
            std::vector<int32_t> c((f1 - f0) * B);
            for (size_t f = f0; f < f1; ++f)
                for (size_t k = 0; k < B; ++k) {
                    const int32_t v = all[(k + f) * B + k];
                    c[(f - f0) * B + k] = v >= V_ - 2 ? 0 : v;
                }
            return c;
        };
        // live: the frames decoded so far, the next ones up to f1
        const double frame_seconds = static_cast<double>(codec_->config().hop) / info_.sample_rate;
        size_t decoded = 0;
        double decode_s = 0;
        const auto decode_until = [&](size_t f1) {
            const auto t1 = Clock::now();
            const size_t f0 = decoded, w0 = f0 > kLiveContext ? f0 - kLiveContext : 0, hop = codec_->config().hop;
            const std::vector<float> a = codec_->decode(codes_of(w0, f1 + kLiveContext), f1 + kLiveContext - w0);
            decoded = f1;
            decode_s += since(t1);
            out.add(a.data() + (f0 - w0) * hop, (f1 - f0) * hop);
        };
        const auto sample = [&] {
            if (dump_logits && step < 64) std::fwrite(logits.data(), 4, logits.size(), dump_logits);
            for (size_t k = 0; k < B; ++k)
                codes[k] = draw_(logits.data() + k * static_cast<size_t>(V_), V_, 0.8f, 30, 0.8f, s, static_cast<uint64_t>(step) * B + k);
            if (delay < static_cast<int64_t>(B)) {
                for (size_t k = static_cast<size_t>(delay) + 1; k < B; ++k) codes[k] = kBoc;
                ++delay;
            } else if (countdown >= 0) {
                if (--countdown <= 0) finished = true;
            } else if (codes[0] == kEoc) {
                countdown = static_cast<int64_t>(B) - 2;
            }
            ++step;
            if (!finished) last = codes;
            all.insert(all.end(), codes.begin(), codes.end());
            ++delayed_frames;
            // live: the frame that kLiveContext complete ones follow now
            if (out.live() && static_cast<size_t>(delayed_frames) >= B + kLiveContext && out.frame(frame_seconds, kLiveFrames))
                decode_until(static_cast<size_t>(delayed_frames) - (B - 1) - kLiveContext);
        };
        sample();
        while (!finished && delayed_frames < kMaxTokens) {
            stopped = out.live() && (out.silent() || out.over());
            if (stopped) break;
            if (progress && step % 8 == 0) {
                total = std::max(total, done + 1);
                if (!progress("step", done, total)) {
                    if (dump_logits) std::fclose(dump_logits);
                    throw Cancelled();
                }
            }
            std::fill(row.begin(), row.end(), 0.f);
            for (size_t k = 0; k < B; ++k) {
                codes_emb_.row(last[k] + static_cast<int32_t>(k * static_cast<size_t>(V_)), t.data());
                for (size_t e = 0; e < D; ++e) row[e] += t[e];
            }
            decoder_->forward(cache, row.data(), 1, logits.data());
            sample();
            ++done;
        }
        if (dump_logits) std::fclose(dump_logits);
        const double ar_s = since(t0) - prefill_s;
        // the delay pattern undone
        if (delayed_frames < static_cast<int64_t>(B)) throw std::runtime_error("higgs tts: too few frames were generated");
        size_t F = static_cast<size_t>(delayed_frames) - (B - 1);
        // live, and it does not come to its end: the frames up to its last sound, and no more than its text has
        if (stopped) F = std::clamp<size_t>(static_cast<size_t>(std::min(static_cast<double>(decoded) * frame_seconds - out.quiet(), 1.2 * out.expected()) / frame_seconds) + 3, 1, decoded);
        raw = codes_of(0, F);
        if (dump && *dump)
            if (FILE* fp = std::fopen((std::string(dump) + "/higgs_codes.i32").c_str(), "wb")) {
                std::fwrite(raw.data(), 4, raw.size(), fp);
                std::fclose(fp);
            }
        const auto t1 = Clock::now();
        if (stopped) {
            // what was decoded is all
        } else if (out.live()) {
            // the rest, with the copies of the last frame after the end
            const size_t w0 = decoded > kLiveContext ? decoded - kLiveContext : 0;
            const std::vector<float> a = decode({raw.begin() + static_cast<std::ptrdiff_t>(w0 * B), raw.end()}, F - w0);
            const size_t skip = (decoded - w0) * codec_->config().hop;
            out.add(a.data() + skip, a.size() - skip);
        } else {
            if (progress && !progress("decode", done, total)) throw Cancelled();
            out.add(decode(raw, F));
        }
        if (timing())
            std::fprintf(stderr, "  timing higgs tts: %zu prompt rows in %.2f s, %lld steps in %.2f s (%.1f ms a step)%s, %zu frames decoded in %.2f s\n", P, prefill_s,
                         static_cast<long long>(delayed_frames), ar_s - decode_s, 1000.0 * (ar_s - decode_s) / std::max<int64_t>(1, delayed_frames - 1),
                         finished ? "" : !stopped ? " (the budget ran out)" : out.silent() ? " (silent: made again)" : " (stopped: it does not end)", F, decode_s + since(t1));
        if (timing() && npu_lm_) std::fprintf(stderr, "  timing higgs tts: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        return !stopped || !out.silent();
    }

    // codec.cpp's decode_codes: 8 copies of the last frame after the end, whole up to 512 frames, else windows of 128
    // with 32 of context a side; cut back to the frames' samples
    std::vector<float> decode(const std::vector<int32_t>& raw, size_t F) {
        const size_t B = books_, hop = codec_->config().hop;
        std::vector<int32_t> codes(raw);
        for (int64_t i = 0; i < kTailFrames; ++i) codes.insert(codes.end(), raw.end() - static_cast<std::ptrdiff_t>(B), raw.end());
        const size_t N = F + static_cast<size_t>(kTailFrames);
        std::vector<float> out;
        if (N <= static_cast<size_t>(kFullDecode)) {
            out = codec_->decode(codes, N);
        } else {
            for (size_t e0 = 0; e0 < N;) {
                const size_t e1 = std::min(N, e0 + static_cast<size_t>(kWindow));
                const size_t w0 = e0 > static_cast<size_t>(kContext) ? e0 - static_cast<size_t>(kContext) : 0, w1 = std::min(N, e1 + static_cast<size_t>(kContext));
                const std::vector<int32_t> w(codes.begin() + static_cast<std::ptrdiff_t>(w0 * B), codes.begin() + static_cast<std::ptrdiff_t>(w1 * B));
                const std::vector<float> a = codec_->decode(w, w1 - w0);
                out.insert(out.end(), a.begin() + static_cast<std::ptrdiff_t>((e0 - w0) * hop), a.begin() + static_cast<std::ptrdiff_t>((e1 - w0) * hop));
                e0 = e1;
            }
        }
        out.resize(F * hop);
        return out;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    Info info_;
    Tokenize tok_;
    size_t books_ = 8;
    int64_t V_ = 1026, max_positions_ = 32768;
    int32_t tts_ = 0, ref_audio_ = 0, ref_text_ = 0, text_ = 0, audio_ = 0;
    cpu_decoder::Weights lm_;
    std::unique_ptr<cpu_decoder::Decoder> decoder_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the frame steps on the NPU (null: they run on the CPU)
    cpu_decoder::Embedding codes_emb_;
    std::unique_ptr<higgs::Codec> codec_;
    Draw draw_;
    std::vector<int32_t> ref_codes_;
    uint64_t ref_key_ = 0;
    LiveRate live_rate_{1.4};
    LivePrompt<cpu_decoder::KvCache> live_prompt_;
};

}  // namespace

bool is_higgs_tts(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "tokenizer.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.value("model_type", std::string()) != "higgs_multimodal_qwen3") return no("its config.json is not Higgs Audio v3 TTS's");
        for (const char* n : {"body.layers.0.self_attn.q_proj.weight", "tied.embedding.text_embedding.weight", "tied.embedding.modality_embeddings.0.embedding.weight",
                              "tied.embedding.modality_embeddings.0.model.acoustic_decoder.conv2.weight",
                              "tied.embedding.modality_embeddings.0.model.quantizer.quantizers.7.codebook.embed"})
            if (!g.has_tensor(n)) return no(std::string("it has no ") + n);
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not Higgs Audio v3 TTS's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_higgs_tts(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, bool npu) {
    return std::make_unique<HiggsTtsModel>(std::move(g), make_tokenizer, npu);
}

}  // namespace open_diffusion::speech

// tiny-voca (n4ze3m's, Apache-2.0; audio.cpp's tiny_voca family) from audio.cpp's GGUF: English speech in two voices
// from a 4.5M-parameter model, all on the CPU in fp32 (the model is far too small for the NPU to pay: a whole sentence is
// a few hundred megaflops). The port follows audio.cpp's community_models/tiny_voca step for step:
//
//   text        the framework's chunks (400 code points, text_chunking.hpp's Default mode); the last one ends with a
//               full stop when it has no mark (frontend.cpp's finished); each chunk spoken a sentence at a time
//               (tiny-voca's speak_text patterns, frontend.cpp's sentences); a sentence over 500 phoneme tokens or 3000
//               frames is cut after its commas, else in two halves of its words (shorter), again until it fits
//   phonemes    dizione, the model's phonemizer (audio.cpp's C++ port, vendored in dizione/: numbers, dates, money,
//               units, CMUdict lexicon, homographs, a GRU for unknown words), its data from the GGUF
//   encoder     phoneme + stress + voice embeddings through 4 blocks (LayerNorm, attention with interleaved RoPE over
//               the whole sentence, a depthwise conv of kernel 7, an erf-GELU feed-forward) and a LayerNorm
//   durations   two convs (GELU, LayerNorm) and a linear: frames expm1(clamp(d)) / speed rounded (at least 1); a token
//               that is not a phoneme lasts only when its second value is above 0
//   prosody     each token's state repeated over its frames with the frame's place and the frame voice, 2 blocks, a head
//               of log pitch, voicing (vowels voiced) and energy; projected back onto the frames
//   acoustic    5 blocks, then the source-filter head: per frame a minimum / maximum phase cepstrum shapes a band-limited
//               pulse train at the pitch and a cepstrum the noise (STFTs of 512 / 256, hops of 128 / 64), overlap-added
//   noise       std::normal_distribution over std::mt19937 of the seed plus the utterance's index (as audio.cpp)
// The utterances are joined and the whole scaled down when its peak is over 0.99. bound() phonemizes, encodes and
// predicts the durations (the cheap part, kept for generate()), so the length is exact.
#include "speech_tinyvoca.hpp"

#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include "dizione/dizione.h"
#include "dizione/pyre.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using Clock = std::chrono::steady_clock;
namespace tc = text_chunking;
using dizione::Str;
using dizione::StrView;
namespace py = dizione::py;
namespace pyre = dizione::pyre;

constexpr float kNormEps = 1.0e-5f;
constexpr float kPeak = 0.99f;
constexpr const char* kUnread = "tiny-voca: nothing in the text could be read. tiny-voca only reads English for now.";
constexpr int64_t kChunk = 400;
constexpr double kPi = 3.14159265358979323846;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

// ---------------------------------------------------------------------------------------------------- the text (frontend.cpp)

const pyre::Regex& space_re() {
    static const pyre::Regex value(R"re([\s\U0000FEFF]+)re");
    return value;
}

const pyre::Regex& sentence_end_re() {
    static const pyre::Regex value(R"re((?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9]))re");
    return value;
}

const pyre::Regex& not_an_end_re() {
    static const pyre::Regex value(R"re((?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$)re",
                                   pyre::IGNORECASE | pyre::ASCII);
    return value;
}

bool has_alnum(StrView text) {
    for (const char32_t c : text)
        if (dizione::uni::is_alnum(c)) return true;
    return false;
}

std::vector<std::string> sentences(const std::string& text) {
    const Str flat = py::strip(space_re().sub(U" ", dizione::decode(text)));
    std::vector<std::string> parts;
    Str current;
    const auto keep = [&](const Str& part) {
        if (has_alnum(part)) parts.push_back(dizione::encode(part));
    };
    for (const Str& piece : sentence_end_re().split(flat)) {
        current = current.empty() ? piece : current + U" " + piece;
        if (!not_an_end_re().search(current)) {
            keep(current);
            current.clear();
        }
    }
    if (!current.empty()) keep(current);
    return parts;
}

std::string finished(const std::string& text) {
    static const pyre::Regex text_end(R"re([\s\U0000FEFF]+$)re");
    const Str body = text_end.sub(U"", dizione::decode(text));
    if (body.empty()) return text;
    const Str last = space_re().split(body).back();
    const Str closing = {U'"', U'\'', 0x201D, 0x2019, U')', U']', 0xBB};
    bool marked = false;
    if (has_alnum(last)) {
        const Str core = py::rstrip(last, closing);
        const char32_t end = core.empty() ? U'\0' : core.back();
        marked = end == U'.' || end == U'!' || end == U'?' || end == 0x2026 || end == U',' || end == U';' || end == U':';
    } else {
        for (const char32_t c : last) marked = marked || c == U'.' || c == U'!' || c == U'?' || c == 0x2026;
        marked = marked || last == U"," || last == U";" || last == U":";
    }
    return marked ? text : dizione::encode(body) + ".";
}

std::vector<std::string> shorter(const std::string& text) {
    static const pyre::Regex clause_end(R"re((?<=[,;:—])\s+)re");
    const Str whole = dizione::decode(text);
    std::vector<std::string> out;
    const std::vector<Str> pieces = clause_end.split(whole);
    if (pieces.size() > 1) {
        for (const Str& piece : pieces) out.push_back(dizione::encode(piece));
        return out;
    }
    const std::vector<Str> words = py::split(whole, U" ");
    if (words.size() < 2) return out;
    const size_t half = (words.size() + 1) / 2;
    out.push_back(dizione::encode(py::join(U" ", std::vector<Str>(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(half)))));
    out.push_back(dizione::encode(py::join(U" ", std::vector<Str>(words.begin() + static_cast<std::ptrdiff_t>(half), words.end()))));
    return out;
}

bool is_english(const std::string& language) {
    std::string name;
    for (const char c : language) name.push_back(c == '_' ? '-' : (c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c));
    return name.empty() || name == "en" || name == "en-us" || name == "english";
}

// ---------------------------------------------------------------------------------------------------- the FFT

// A real FFT of n (a power of two) samples: in double, the n / 2 + 1 bins as float.
class RealFft {
public:
    explicit RealFft(size_t n) : n_(n), a_(n) {
        if (n < 2 || (n & (n - 1))) throw std::runtime_error("tiny-voca: an FFT size is not a power of two");
        tw_.resize(n / 2);
        for (size_t i = 0; i < n / 2; ++i) tw_[i] = std::polar(1.0, -2.0 * kPi * static_cast<double>(i) / static_cast<double>(n));
    }
    void forward(const float* x, std::complex<float>* y) {
        for (size_t i = 0; i < n_; ++i) a_[i] = {static_cast<double>(x[i]), 0.0};
        run(false);
        for (size_t k = 0; k <= n_ / 2; ++k) y[k] = {static_cast<float>(a_[k].real()), static_cast<float>(a_[k].imag())};
    }
    // x = scale * the inverse of the Hermitian spectrum y (the imaginary parts of bins 0 and n / 2 ignored)
    void inverse(const std::complex<float>* y, float* x, float scale) {
        const size_t h = n_ / 2;
        a_[0] = {static_cast<double>(y[0].real()), 0.0};
        a_[h] = {static_cast<double>(y[h].real()), 0.0};
        for (size_t k = 1; k < h; ++k) {
            a_[k] = {static_cast<double>(y[k].real()), static_cast<double>(y[k].imag())};
            a_[n_ - k] = std::conj(a_[k]);
        }
        run(true);
        for (size_t i = 0; i < n_; ++i) x[i] = static_cast<float>(a_[i].real() * static_cast<double>(scale));
    }

private:
    void run(bool inv) {
        const size_t n = n_;
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a_[i], a_[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            const size_t step = n / len;
            for (size_t i = 0; i < n; i += len)
                for (size_t k = 0; k < len / 2; ++k) {
                    const std::complex<double> w = inv ? std::conj(tw_[k * step]) : tw_[k * step];
                    const std::complex<double> u = a_[i + k], v = a_[i + k + len / 2] * w;
                    a_[i + k] = u + v;
                    a_[i + k + len / 2] = u - v;
                }
        }
    }
    size_t n_;
    std::vector<std::complex<double>> a_, tw_;
};

// ---------------------------------------------------------------------------------------------------- the model

struct Config {
    int64_t sample_rate = 24000, hop = 256, vocab = 0, channels = 0, heads = 0, ffn = 0, kernel = 0, enc_layers = 0, pros_layers = 0,
            ac_layers = 0, pred_ch = 0, synth_fft = 0, synth_hop = 0, noise_fft = 0, noise_hop = 0, cep_causal = 0, cep_anti = 0,
            noise_cep = 0, max_tokens = 0, max_frames = 0;
    float f0_min = 0, f0_max = 0, harmonic_limit = 0, pitch_ref = 0;
    std::vector<std::string> voices, symbols;
};

// A Linear kept [in][out] (the loops run along the outputs) with its bias
struct Lin {
    int64_t in = 0, out = 0;
    std::vector<float> wt, b;
    void apply(const float* x, float* y) const {
        std::copy(b.begin(), b.end(), y);
        for (int64_t i = 0; i < in; ++i) {
            const float v = x[i];
            const float* w = wt.data() + i * out;
            for (int64_t o = 0; o < out; ++o) y[o] += w[o] * v;
        }
    }
};

struct Block {
    std::vector<float> n1w, n1b, n2w, n2b, dw, dwb;   // dw [channels][kernel]
    Lin qkv, out, expand, project;
};

struct Stack {
    std::vector<Block> blocks;
    std::vector<float> nw, nb;
};

struct TooLong {};

class TinyVocaModel final : public NeuTts {
public:
    explicit TinyVocaModel(std::shared_ptr<const gguf::File> gp)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json root = json::parse(text_of(g, "config.json"));
        const json& m = root.at("model");
        Config& c = c_;
        c.sample_rate = m.at("sample_rate").get<int64_t>();
        c.hop = m.at("hop").get<int64_t>();
        c.f0_min = m.at("f0_min").get<float>();
        c.f0_max = m.at("f0_max").get<float>();
        for (const auto& v : m.at("speakers")) c.voices.push_back(v.get<std::string>());
        c.vocab = m.at("vocab_size").get<int64_t>();
        c.channels = m.at("channels").get<int64_t>();
        c.heads = m.at("heads").get<int64_t>();
        c.ffn = m.at("feedforward").get<int64_t>();
        c.kernel = m.at("kernel").get<int64_t>();
        c.enc_layers = m.at("encoder_layers").get<int64_t>();
        c.pros_layers = m.at("prosody_layers").get<int64_t>();
        c.ac_layers = m.at("acoustic_layers").get<int64_t>();
        c.pred_ch = m.at("predictor_channels").get<int64_t>();
        c.synth_fft = m.at("synth_fft").get<int64_t>();
        c.synth_hop = m.at("synth_hop").get<int64_t>();
        c.noise_fft = m.at("noise_fft").get<int64_t>();
        c.noise_hop = m.at("noise_hop").get<int64_t>();
        c.cep_causal = m.at("cep_causal").get<int64_t>();
        c.cep_anti = m.at("cep_anti").get<int64_t>();
        c.noise_cep = m.at("noise_cep").get<int64_t>();
        c.harmonic_limit = m.at("harmonic_limit").get<float>();
        c.max_tokens = m.at("max_tokens").get<int64_t>();
        c.max_frames = m.at("max_frames").get<int64_t>();
        c.pitch_ref = m.at("pitch_reference_hz").get<float>();
        const int phon_version = root.at("phonemizer").at("version").get<int>();
        c.symbols.assign(static_cast<size_t>(c.vocab), std::string());
        for (const auto& [symbol, id] : root.at("vocab").items()) {
            const int64_t i = id.get<int64_t>();
            if (i < 0 || i >= c.vocab) throw std::runtime_error("tiny-voca: a phoneme id is outside the vocabulary");
            c.symbols[static_cast<size_t>(i)] = symbol;
        }
        if (c.channels % c.heads || (c.channels / c.heads) % 2 || c.kernel % 2 == 0 || c.voices.empty() || c.synth_fft != 4 * c.synth_hop ||
            c.noise_fft != 4 * c.noise_hop || c.hop % c.synth_hop || c.hop % c.noise_hop || c.cep_causal + c.cep_anti >= c.synth_fft / 2 ||
            c.noise_cep >= c.noise_fft / 2 || !(c.harmonic_limit > 0.f && c.harmonic_limit < 0.5f))
            throw std::runtime_error("tiny-voca: an unsupported architecture");
        if (phon_version != dizione::kVersion) throw std::runtime_error("tiny-voca: the model was trained with another version of the phonemizer's tokens");
        if (c.symbols != dizione::symbols()) throw std::runtime_error("tiny-voca: the phoneme inventory of the model is not the phonemizer's");

        // the phonemizer
        dizione::Data data;
        data.lexicon = text_of(g, "phonemizer/lexicon.tsv");
        data.align = text_of(g, "phonemizer/align.json");
        data.g2p = g.has_file("phonemizer/g2p.json") ? text_of(g, "phonemizer/g2p.json") : std::string();
        data.homographs = g.has_file("phonemizer/homographs.json") ? text_of(g, "phonemizer/homographs.json") : std::string();
        for (const std::string& n : g.tensor_names()) {
            if (n.rfind("g2p/", 0) != 0) continue;
            dizione::Tensor t;
            for (const int64_t s : g.tensor(n).shape) t.shape.push_back(static_cast<size_t>(s));
            t.values = g.floats(n);
            data.g2p_weights.emplace(n.substr(4), std::move(t));
        }
        try {
            phonemizer_ = std::make_unique<dizione::Phonemizer>(std::move(data));
        } catch (const dizione::Error& e) {
            throw std::runtime_error(std::string("tiny-voca: cannot load the phonemizer data: ") + e.what());
        }

        // the weights
        const int64_t C = c.channels, V = static_cast<int64_t>(c.voices.size());
        tokens_ = f("tokens.weight", c.vocab * C);
        stress_ = f("stress.weight", 3 * C);
        voice_ = f("voices.weight", V * C);
        frame_voice_ = f("frame_voices.weight", V * C);
        frame_position_ = lin("frame_position", C, 3);
        prosody_head_ = lin("prosody_head", 3, C);
        prosody_projection_ = lin("prosody_projection", C, 3);
        d_conv1_ = f("duration.conv1.weight", c.pred_ch * C * 3);
        d_conv1b_ = f("duration.conv1.bias", c.pred_ch);
        d_conv2_ = f("duration.conv2.weight", c.pred_ch * c.pred_ch * 3);
        d_conv2b_ = f("duration.conv2.bias", c.pred_ch);
        d_n1w_ = f("duration.norm1.weight", c.pred_ch);
        d_n1b_ = f("duration.norm1.bias", c.pred_ch);
        d_n2w_ = f("duration.norm2.weight", c.pred_ch);
        d_n2b_ = f("duration.norm2.bias", c.pred_ch);
        d_out_ = lin("duration.out", 2, c.pred_ch);
        encoder_ = stack("encoder", c.enc_layers);
        prosody_ = stack("prosody_stack", c.pros_layers);
        acoustic_ = stack("acoustic_stack", c.ac_layers);
        harm_ = branch("vocoder.harmonic", c.cep_causal + c.cep_anti, c.hop / c.synth_hop, c.synth_fft, c.synth_hop);
        noise_ = branch("vocoder.noise", c.noise_cep, c.hop / c.noise_hop, c.noise_fft, c.noise_hop);
        // the lifters, positions and windows of the two branches
        harm_.lifter = lifter(c.cep_causal, 0);
        const std::vector<float> anti = lifter(c.cep_anti, 1);
        harm_.lifter.insert(harm_.lifter.end(), anti.begin(), anti.end());
        for (int64_t i = 0; i < c.cep_causal; ++i) harm_.positions.push_back(i);
        for (int64_t i = 0; i < c.cep_anti; ++i) harm_.positions.push_back(c.synth_fft - 1 - i);
        noise_.lifter = lifter(c.noise_cep, 0);
        for (int64_t i = 0; i < c.noise_cep; ++i) noise_.positions.push_back(i);

        // phonemes and vowels by id
        phone_.assign(static_cast<size_t>(c.vocab), false);
        vowel_.assign(static_cast<size_t>(c.vocab), false);
        static const char* const vowels[] = {
            "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː", "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
            "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n\xCC\xA9",
        };
        for (size_t id = 17; id < c.symbols.size(); ++id) {
            phone_[id] = true;
            for (const char* s : vowels)
                if (c.symbols[id] == s) vowel_[id] = true;
        }

        info_.model = "tiny_voca";
        info_.sample_rate = static_cast<int>(c.sample_rate);
        info_.flags = kPresets | kSpeed | kLanguage;
        for (const auto& v : c.voices) info_.voices += (info_.voices.empty() ? "" : "\n") + v;
        info_.languages = "en";
        info_.default_voice = "M2";
        if (timing()) std::fprintf(stderr, "  timing tiny-voca: loaded in %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const Plan& p = plan(r);
        size_t n = 0;
        for (const auto& u : p.utterances) n += static_cast<size_t>(u.frames * c_.hop);
        return n;
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        if (r.on_audio) return generate_live(r, progress);
        const Plan p = plan(r);
        std::vector<std::vector<float>> waves;
        for (size_t i = 0; i < p.utterances.size(); ++i) {
            if (progress && !progress("step", static_cast<int>(i), static_cast<int>(p.utterances.size()))) throw Cancelled();
            waves.push_back(synthesize(p.utterances[i], p));
        }
        size_t total = 0;
        for (const auto& w : waves) total += w.size();
        std::vector<float> out;
        out.reserve(total);
        for (auto& w : waves) {
            out.insert(out.end(), w.begin(), w.end());
            std::vector<float>().swap(w);
        }
        float loudest = 0.f;
        for (const float s : out) loudest = std::max(loudest, std::fabs(s));
        if (loudest > kPeak) {
            const float scale = kPeak / loudest;
            for (float& s : out) s *= scale;
        }
        return out;
    }

private:
    struct Utterance {
        std::vector<int32_t> ids;
        std::vector<float> hidden;                  // the encoder's output [tokens][channels]
        std::vector<int64_t> durations;
        int64_t frames = 0;
        uint32_t seed = 0;
    };
    struct Plan {
        std::string key;
        int64_t voice = 0;
        float speed = 1.f;
        std::vector<Utterance> utterances;
    };

    // Live speech: a sentence read and spoken after the other, the same utterances as the whole clip's. That is scaled as
    // a whole when its peak is above kPeak; here everything from the first utterance above it is, by the loudest so far.
    std::vector<float> generate_live(const Request& r, const Progress& progress) {
        Plan p = checked(r);
        const std::vector<std::string> texts = all_sentences(r.text);
        Output out(r, info_.sample_rate, live_rate_);
        std::vector<double> seconds;
        for (const std::string& t : texts) seconds.push_back(tc::seconds_of(t) / p.speed);
        out.expect(std::move(seconds));
        float loudest = 0.f;
        for (size_t i = 0; i < texts.size(); ++i) {
            if (progress && !progress("step", static_cast<int>(i), static_cast<int>(texts.size()))) throw Cancelled();
            out.begin(false);
            const size_t from = p.utterances.size();
            speak(texts[i], p, static_cast<uint32_t>(r.seed));
            for (size_t u = from; u < p.utterances.size(); ++u) {
                std::vector<float> a = synthesize(p.utterances[u], p);
                for (const float s : a) loudest = std::max(loudest, std::fabs(s));
                if (loudest > kPeak)
                    for (float& s : a) s *= kPeak / loudest;
                out.add(a);
            }
            out.end();
        }
        if (p.utterances.empty()) throw std::invalid_argument(kUnread);
        return out.take();
    }

    struct Branch {
        int64_t fft = 0, hop = 0, steps = 0, coefficients = 0;
        std::vector<float> lifter, window, wt, bias;   // wt [channels][outputs]
        std::vector<int64_t> positions;
    };

    std::vector<float> f(const std::string& n, int64_t count) const { return g_->floats("model/" + n, static_cast<uint64_t>(count)); }

    Lin lin(const std::string& n, int64_t out, int64_t in) const {
        Lin l;
        l.in = in;
        l.out = out;
        const std::vector<float> w = f(n + ".weight", out * in);
        l.wt.resize(w.size());
        for (int64_t o = 0; o < out; ++o)
            for (int64_t i = 0; i < in; ++i) l.wt[static_cast<size_t>(i * out + o)] = w[static_cast<size_t>(o * in + i)];
        l.b = f(n + ".bias", out);
        return l;
    }

    Stack stack(const std::string& prefix, int64_t layers) const {
        const int64_t C = c_.channels;
        Stack s;
        for (int64_t l = 0; l < layers; ++l) {
            const std::string p = prefix + ".blocks." + std::to_string(l) + ".";
            Block b;
            b.n1w = f(p + "norm1.weight", C);
            b.n1b = f(p + "norm1.bias", C);
            b.n2w = f(p + "norm2.weight", C);
            b.n2b = f(p + "norm2.bias", C);
            b.qkv = lin(p + "attention.qkv", 3 * C, C);
            b.out = lin(p + "attention.out", C, C);
            b.dw = f(p + "depthwise.weight", C * c_.kernel);
            b.dwb = f(p + "depthwise.bias", C);
            b.expand = lin(p + "expand", c_.ffn, C);
            b.project = lin(p + "project", C, c_.ffn);
            s.blocks.push_back(std::move(b));
        }
        s.nw = f(prefix + ".norm.weight", C);
        s.nb = f(prefix + ".norm.bias", C);
        return s;
    }

    Branch branch(const std::string& n, int64_t coefficients, int64_t steps, int64_t fft, int64_t hop) const {
        Branch b;
        b.fft = fft;
        b.hop = hop;
        b.steps = steps;
        b.coefficients = coefficients;
        const int64_t outputs = coefficients + steps, C = c_.channels;
        const std::vector<float> w = f(n + ".weight", outputs * C);
        b.bias = f(n + ".bias", outputs);
        b.wt.resize(w.size());
        for (int64_t o = 0; o < outputs; ++o)
            for (int64_t ch = 0; ch < C; ++ch) b.wt[static_cast<size_t>(ch * outputs + o)] = w[static_cast<size_t>(o * C + ch)];
        b.window.resize(static_cast<size_t>(fft));
        for (int64_t i = 0; i < fft; ++i)
            b.window[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(fft)));
        return b;
    }

    static std::vector<float> lifter(int64_t size, int64_t first) {
        std::vector<float> out(static_cast<size_t>(size));
        for (int64_t i = 0; i < size; ++i) out[static_cast<size_t>(i)] = 1.0f / (1.0f + static_cast<float>(first + i) / 4.0f);
        if (first == 0 && size > 0) out[0] = 2.0f;
        return out;
    }

    // ---- layers

    static void layer_norm(const float* x, float* y, int64_t n, const float* w, const float* b) {
        float mean = 0.f;
        for (int64_t i = 0; i < n; ++i) mean += x[i];
        mean /= static_cast<float>(n);
        float var = 0.f;
        for (int64_t i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
        var /= static_cast<float>(n);
        const float inv = 1.f / std::sqrt(var + kNormEps);
        for (int64_t i = 0; i < n; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }

    static float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x / 1.41421356237309504880f)); }

    // One stack over x [T][channels], in place (runtime.cpp's block, build_stack_graph)
    void run_stack(const Stack& s, std::vector<float>& x, int64_t T) {
        const int64_t C = c_.channels, H = c_.heads, W = C / H, K = c_.kernel, F = c_.ffn;
        std::vector<float> h(static_cast<size_t>(T * C)), qkv(static_cast<size_t>(T * 3 * C)), att(static_cast<size_t>(T * C)),
            e(static_cast<size_t>(T * F));
        // the rotary angles (ggml's NORMAL rope: pairs of neighbours, theta 10000)
        std::vector<float> cs(static_cast<size_t>(T * W / 2)), sn(static_cast<size_t>(T * W / 2));
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < W / 2; ++i) {
                const float a = static_cast<float>(t) * std::pow(10000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(W));
                cs[static_cast<size_t>(t * W / 2 + i)] = std::cos(a);
                sn[static_cast<size_t>(t * W / 2 + i)] = std::sin(a);
            }
        const float scale = 1.0f / std::sqrt(static_cast<float>(W));
        for (const Block& b : s.blocks) {
            pool_.run(static_cast<size_t>(T), [&](size_t t) {
                float* hr = h.data() + t * C;
                layer_norm(x.data() + t * C, hr, C, b.n1w.data(), b.n1b.data());
                float* q = qkv.data() + t * 3 * C;
                b.qkv.apply(hr, q);
                for (int64_t part = 0; part < 2; ++part)
                    for (int64_t hd = 0; hd < H; ++hd) {
                        float* v = q + part * C + hd * W;
                        for (int64_t i = 0; i < W / 2; ++i) {
                            const float c0 = cs[t * W / 2 + i], s0 = sn[t * W / 2 + i], a0 = v[2 * i], a1 = v[2 * i + 1];
                            v[2 * i] = a0 * c0 - a1 * s0;
                            v[2 * i + 1] = a0 * s0 + a1 * c0;
                        }
                    }
            });
            pool_.run(static_cast<size_t>(T * H), [&](size_t job) {
                const int64_t t = static_cast<int64_t>(job) / H, hd = static_cast<int64_t>(job) % H;
                const float* q = qkv.data() + t * 3 * C + hd * W;
                thread_local std::vector<float> sc;
                sc.resize(static_cast<size_t>(T));
                float mx = -INFINITY;
                for (int64_t k = 0; k < T; ++k) {
                    const float* kr = qkv.data() + k * 3 * C + C + hd * W;
                    float d = 0.f;
                    for (int64_t i = 0; i < W; ++i) d += q[i] * kr[i];
                    sc[static_cast<size_t>(k)] = d * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(k)]);
                }
                float z = 0.f;
                for (int64_t k = 0; k < T; ++k) z += (sc[static_cast<size_t>(k)] = std::exp(sc[static_cast<size_t>(k)] - mx));
                float* o = att.data() + t * C + hd * W;
                std::fill(o, o + W, 0.f);
                for (int64_t k = 0; k < T; ++k) {
                    const float p = sc[static_cast<size_t>(k)] / z;
                    const float* vr = qkv.data() + k * 3 * C + 2 * C + hd * W;
                    for (int64_t i = 0; i < W; ++i) o[i] += p * vr[i];
                }
            });
            pool_.run(static_cast<size_t>(T), [&](size_t t) {
                thread_local std::vector<float> y;
                y.resize(static_cast<size_t>(C));
                b.out.apply(att.data() + t * C, y.data());
                float* xr = x.data() + t * C;
                for (int64_t i = 0; i < C; ++i) xr[i] += y[static_cast<size_t>(i)];
                layer_norm(xr, h.data() + t * C, C, b.n2w.data(), b.n2b.data());
            });
            pool_.run(static_cast<size_t>(T), [&](size_t t) {
                thread_local std::vector<float> d, y;
                d.resize(static_cast<size_t>(C));
                y.resize(static_cast<size_t>(C));
                for (int64_t ch = 0; ch < C; ++ch) {
                    float acc = b.dwb[static_cast<size_t>(ch)];
                    for (int64_t j = 0; j < K; ++j) {
                        const int64_t at = static_cast<int64_t>(t) + j - K / 2;
                        if (at >= 0 && at < T) acc += b.dw[static_cast<size_t>(ch * K + j)] * h[static_cast<size_t>(at * C + ch)];
                    }
                    d[static_cast<size_t>(ch)] = acc;
                }
                float* er = e.data() + t * F;
                b.expand.apply(d.data(), er);
                for (int64_t i = 0; i < F; ++i) er[i] = gelu(er[i]);
                b.project.apply(er, y.data());
                float* xr = x.data() + t * C;
                for (int64_t i = 0; i < C; ++i) xr[i] += y[static_cast<size_t>(i)];
            });
        }
        pool_.run(static_cast<size_t>(T), [&](size_t t) {
            std::vector<float> tmp(x.begin() + static_cast<std::ptrdiff_t>(t * C), x.begin() + static_cast<std::ptrdiff_t>((t + 1) * C));
            layer_norm(tmp.data(), x.data() + t * C, C, s.nw.data(), s.nb.data());
        });
    }

    // The duration predictor (runtime.cpp's Predictor): [T][2]
    std::vector<float> durations(const std::vector<float>& x, int64_t T) const {
        const int64_t C = c_.channels, Hd = c_.pred_ch;
        const auto conv = [&](const std::vector<float>& in, int64_t inputs, const std::vector<float>& w, const std::vector<float>& bias) {
            std::vector<float> y(static_cast<size_t>(T * Hd), 0.f);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t o = 0; o < Hd; ++o) {
                    float sum = bias[static_cast<size_t>(o)];
                    for (int64_t k = 0; k < 3; ++k) {
                        const int64_t at = t + k - 1;
                        if (at < 0 || at >= T) continue;
                        const float* xi = &in[static_cast<size_t>(at * inputs)];
                        const float* wk = &w[static_cast<size_t>((o * inputs) * 3 + k)];
                        for (int64_t i = 0; i < inputs; ++i) sum += wk[i * 3] * xi[i];
                    }
                    y[static_cast<size_t>(t * Hd + o)] = sum;
                }
            return y;
        };
        const auto gelu_norm = [&](std::vector<float>& v, const std::vector<float>& w, const std::vector<float>& b) {
            for (int64_t t = 0; t < T; ++t) {
                float* row = &v[static_cast<size_t>(t * Hd)];
                double mean = 0.0;
                for (int64_t ch = 0; ch < Hd; ++ch) {
                    row[ch] = gelu(row[ch]);
                    mean += row[ch];
                }
                mean /= static_cast<double>(Hd);
                double variance = 0.0;
                for (int64_t ch = 0; ch < Hd; ++ch) variance += (row[ch] - mean) * (row[ch] - mean);
                const double s = 1.0 / std::sqrt(variance / static_cast<double>(Hd) + static_cast<double>(kNormEps));
                for (int64_t ch = 0; ch < Hd; ++ch)
                    row[ch] = static_cast<float>((row[ch] - mean) * s) * w[static_cast<size_t>(ch)] + b[static_cast<size_t>(ch)];
            }
        };
        std::vector<float> a = conv(x, C, d_conv1_, d_conv1b_);
        gelu_norm(a, d_n1w_, d_n1b_);
        std::vector<float> b = conv(a, Hd, d_conv2_, d_conv2b_);
        gelu_norm(b, d_n2w_, d_n2b_);
        std::vector<float> out(static_cast<size_t>(T * 2));
        for (int64_t t = 0; t < T; ++t) {
            // runtime.cpp's Linear::apply: a dot product per output, then the bias
            for (int64_t o = 0; o < 2; ++o) {
                float sum = 0.f;
                for (int64_t i = 0; i < Hd; ++i) sum += d_out_.wt[static_cast<size_t>(i * 2 + o)] * b[static_cast<size_t>(t * Hd + i)];
                out[static_cast<size_t>(t * 2 + o)] = sum + d_out_.b[static_cast<size_t>(o)];
            }
        }
        return out;
    }

    // ---- the request

    // The request's checks: its voice and speed, no utterances yet
    Plan checked(const Request& r) const {
        if (r.text.empty()) throw std::invalid_argument("tiny-voca requires text");
        if (!r.voice_audio.empty()) throw std::invalid_argument("tiny-voca speaks in its built-in voices only (no cloning)");
        if (!is_english(r.language))
            throw std::invalid_argument("tiny-voca reads English only: language '" + r.language +
                                        "' is not supported. Use en, en-us or English, or leave the language out.");
        std::string voice = r.voice.empty() ? std::string("M2") : r.voice;
        int64_t vi = -1;
        for (size_t i = 0; i < c_.voices.size(); ++i)
            if (c_.voices[i] == voice || (voice.size() == c_.voices[i].size() &&
                                          std::equal(voice.begin(), voice.end(), c_.voices[i].begin(),
                                                     [](char a, char b) { return std::toupper(static_cast<unsigned char>(a)) == b; })))
                vi = static_cast<int64_t>(i);
        if (vi < 0) throw std::invalid_argument("tiny-voca has no voice named " + voice + " (voices: M2, F2)");
        const float speed = r.speed > 0.f ? r.speed : 1.f;
        if (speed < 0.25f || speed > 4.0f) throw std::invalid_argument("tiny-voca speed must be between 0.25 and 4");
        Plan p;
        p.voice = vi;
        p.speed = speed;
        return p;
    }

    // The sentences of a text's chunks
    static std::vector<std::string> all_sentences(const std::string& text) {
        std::vector<std::string> out;
        const std::vector<std::string> chunks = tc::split_chunks(text, kChunk, tc::Mode::Default);
        for (size_t index = 0; index < chunks.size(); ++index)
            for (std::string& s : sentences(index + 1 == chunks.size() ? finished(chunks[index]) : chunks[index])) out.push_back(std::move(s));
        return out;
    }

    // The sentences and utterances of a request with their encoder states and durations (cached for generate)
    const Plan& plan(const Request& r) {
        Plan p = checked(r);
        const uint32_t seed = static_cast<uint32_t>(r.seed);
        char head[96];
        std::snprintf(head, sizeof(head), "%lld|%.9g|%u|", static_cast<long long>(p.voice), static_cast<double>(p.speed), seed);
        const std::string key = std::string(head) + r.text;
        if (cache_.key == key && !cache_.key.empty()) return cache_;
        for (const std::string& s : all_sentences(r.text)) speak(s, p, seed);
        if (p.utterances.empty()) throw std::invalid_argument(kUnread);
        cache_ = std::move(p);
        cache_.key = key;
        return cache_;
    }

    // session.cpp's speak: phonemize, encode and time a sentence; cut it smaller when it is too long
    void speak(const std::string& text, Plan& p, uint32_t seed) {
        std::optional<dizione::Phonemized> phones;
        try {
            phones = phonemizer_->phonemize(text);
        } catch (const dizione::ValueError&) {
            return;                                  // nothing to pronounce
        } catch (const dizione::Error& e) {
            throw std::runtime_error(std::string("tiny-voca: the phonemizer could not read the text: ") + e.what());
        }
        if (static_cast<int64_t>(phones->ids.size()) <= c_.max_tokens - 12) {
            Utterance u;
            u.ids.assign(phones->ids.begin(), phones->ids.end());
            const std::vector<int32_t> stress(phones->stress.begin(), phones->stress.end());
            if (encode(u, stress, p)) {
                u.seed = seed + static_cast<uint32_t>(p.utterances.size());
                p.utterances.push_back(std::move(u));
                return;
            }
        }
        const std::vector<std::string> pieces = shorter(text);
        if (pieces.empty()) throw std::invalid_argument("tiny-voca: one word is too long to speak: " + text.substr(0, 40));
        for (const std::string& piece : pieces) speak(piece, p, seed);
    }

    // The encoder and the durations of an utterance; false when it is longer than max_frames
    bool encode(Utterance& u, const std::vector<int32_t>& stress, const Plan& p) {
        const int64_t T = static_cast<int64_t>(u.ids.size()), C = c_.channels;
        if (T < 1 || T > c_.max_tokens || stress.size() != u.ids.size())
            throw std::runtime_error("tiny-voca: an utterance needs between 1 and " + std::to_string(c_.max_tokens) + " phoneme tokens");
        u.hidden.assign(static_cast<size_t>(T * C), 0.f);
        const float* voice = &voice_[static_cast<size_t>(p.voice * C)];
        for (int64_t n = 0; n < T; ++n) {
            const int64_t id = u.ids[static_cast<size_t>(n)], level = stress[static_cast<size_t>(n)];
            if (id < 0 || id >= c_.vocab || level < 0 || level > 2) throw std::runtime_error("tiny-voca: a phoneme id or stress value is out of range");
            for (int64_t k = 0; k < C; ++k)
                u.hidden[static_cast<size_t>(n * C + k)] = tokens_[static_cast<size_t>(id * C + k)] + stress_[static_cast<size_t>(level * C + k)] + voice[k];
        }
        run_stack(encoder_, u.hidden, T);
        const std::vector<float> predicted = durations(u.hidden, T);
        u.durations.assign(static_cast<size_t>(T), 0);
        u.frames = 0;
        const float longest = std::log1p(400.0f);
        for (int64_t n = 0; n < T; ++n) {
            const float value = std::min(std::max(predicted[static_cast<size_t>(2 * n)], 0.0f), longest);
            const auto length = std::max<int64_t>(static_cast<int64_t>(std::nearbyint(std::expm1(value) / p.speed)), 1);
            const bool present = phone_[static_cast<size_t>(u.ids[static_cast<size_t>(n)])] || predicted[static_cast<size_t>(2 * n + 1)] > 0.0f;
            u.durations[static_cast<size_t>(n)] = present ? length : 0;
            u.frames += u.durations[static_cast<size_t>(n)];
        }
        if (u.frames < 1) throw std::runtime_error("tiny-voca: the utterance has no frames");
        return u.frames <= c_.max_frames;
    }

    // runtime.cpp's synthesize after the durations: the prosody, the acoustic stack and the waveform
    std::vector<float> synthesize(const Utterance& u, const Plan& p) {
        const int64_t C = c_.channels, T = static_cast<int64_t>(u.ids.size()), frames = u.frames;
        std::vector<float> expanded(static_cast<size_t>(frames * C));
        std::vector<char> vowel_frame(static_cast<size_t>(frames), 0);
        const float* frame_voice = &frame_voice_[static_cast<size_t>(p.voice * C)];
        std::vector<float> place(static_cast<size_t>(C));
        int64_t frame = 0;
        for (int64_t n = 0; n < T; ++n) {
            const int64_t owned = u.durations[static_cast<size_t>(n)];
            for (int64_t offset = 0; offset < owned; ++offset, ++frame) {
                const float relative = (static_cast<float>(offset) + 0.5f) / static_cast<float>(owned);
                const float features[3] = {relative, 1.0f - relative, std::log1p(static_cast<float>(owned)) / 4.0f};
                dot_apply(frame_position_, features, place.data());
                for (int64_t k = 0; k < C; ++k)
                    expanded[static_cast<size_t>(frame * C + k)] = u.hidden[static_cast<size_t>(n * C + k)] + place[static_cast<size_t>(k)] + frame_voice[k];
                vowel_frame[static_cast<size_t>(frame)] = vowel_[static_cast<size_t>(u.ids[static_cast<size_t>(n)])];
            }
        }
        run_stack(prosody_, expanded, frames);
        std::vector<float> prosody(static_cast<size_t>(frames * 3));
        for (int64_t t = 0; t < frames; ++t) {
            dot_apply(prosody_head_, &expanded[static_cast<size_t>(t * C)], &prosody[static_cast<size_t>(t * 3)]);
            if (vowel_frame[static_cast<size_t>(t)]) prosody[static_cast<size_t>(t * 3 + 1)] = std::max(prosody[static_cast<size_t>(t * 3 + 1)], 2.0f);
        }
        std::vector<float> f0(static_cast<size_t>(frames));
        for (int64_t t = 0; t < frames; ++t) {
            const float pitch = prosody[static_cast<size_t>(t * 3)];
            const float condition[3] = {std::min(std::max(pitch, -2.0f), 1.5f), prosody[static_cast<size_t>(t * 3 + 1)] > 0.0f ? 1.0f : 0.0f,
                                        std::min(std::max(prosody[static_cast<size_t>(t * 3 + 2)], -4.5f), 3.0f)};
            dot_apply(prosody_projection_, condition, place.data());
            for (int64_t k = 0; k < C; ++k) expanded[static_cast<size_t>(t * C + k)] += place[static_cast<size_t>(k)];
            f0[static_cast<size_t>(t)] = std::min(std::max(c_.pitch_ref * std::exp(pitch), c_.f0_min), c_.f0_max);
        }
        run_stack(acoustic_, expanded, frames);
        // the noise (sampling::generate_normal_noise), then the waveform (source_filter.cpp's synthesize)
        const int64_t samples = frames * c_.hop;
        std::vector<float> noise(static_cast<size_t>(samples));
        {
            std::mt19937 rng(u.seed);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float& v : noise) v = dist(rng);
        }
        std::vector<float> out(static_cast<size_t>(samples), 0.0f);
        shape(noise_, expanded, noise, frames, false, out);
        std::vector<float>().swap(noise);
        const std::vector<float> pulses = pulse_train(f0);
        shape(harm_, expanded, pulses, frames, true, out);
        for (const float s : out)
            if (!std::isfinite(s)) throw std::runtime_error("tiny-voca produced non-finite audio");
        return out;
    }

    // runtime.cpp's Linear::apply (a dot product per output, then the bias)
    static void dot_apply(const Lin& l, const float* x, float* y) {
        for (int64_t o = 0; o < l.out; ++o) {
            float sum = 0.f;
            for (int64_t i = 0; i < l.in; ++i) sum += l.wt[static_cast<size_t>(i * l.out + o)] * x[i];
            y[o] = sum + l.b[static_cast<size_t>(o)];
        }
    }

    std::vector<float> pulse_train(const std::vector<float>& f0) const {
        const auto frames = static_cast<int64_t>(f0.size());
        const int64_t hop = c_.hop;
        const auto rate = static_cast<double>(c_.sample_rate);
        const auto limit = static_cast<double>(c_.harmonic_limit);
        std::vector<double> knots(static_cast<size_t>(frames + 1));
        for (int64_t i = 0; i < frames; ++i) knots[static_cast<size_t>(i)] = std::log(std::max(static_cast<double>(f0[static_cast<size_t>(i)]), 1.0));
        knots[static_cast<size_t>(frames)] = frames > 0 ? knots[static_cast<size_t>(frames - 1)] : 0.0;
        std::vector<float> out(static_cast<size_t>(frames * hop));
        double total = 0.0;
        for (int64_t i = 0; i < frames; ++i) {
            double frequency = std::exp(knots[static_cast<size_t>(i)]);
            const double ratio = std::exp((knots[static_cast<size_t>(i + 1)] - knots[static_cast<size_t>(i)]) / static_cast<double>(hop));
            for (int64_t m = 0; m < hop; ++m, frequency *= ratio) {
                total += frequency / rate;
                total -= std::floor(total);
                const double theta = 2.0 * kPi * total;
                const double harmonics = std::max(limit * rate / frequency, 1.0);
                const double whole = std::floor(harmonics);
                const double half = 0.5 * theta, top = (whole + 0.5) * theta;
                const double sh = std::sin(half), ch = std::cos(half), st = std::sin(top), ct = std::cos(top);
                const double denominator = 2.0 * sh;
                const double core = std::fabs(denominator) < 1e-7 ? whole : st / denominator - 0.5;
                const double wave = core + (harmonics - whole) * (ct * ch - st * sh);
                out[static_cast<size_t>(i * hop + m)] = static_cast<float>(wave * std::sqrt(2.0 / harmonics));
            }
        }
        return out;
    }

    // source_filter.cpp's shape: the source's STFT times each filter frame's response, overlap-added into out
    void shape(const Branch& br, const std::vector<float>& hidden, const std::vector<float>& source, int64_t frames, bool interpolate,
               std::vector<float>& out) {
        const int64_t C = c_.channels, fft = br.fft, hop = br.hop, bins = fft / 2 + 1, steps = br.steps, coefficients = br.coefficients;
        const int64_t outputs = coefficients + steps, samples = frames * c_.hop, filter_frames = steps * frames + 3;
        std::vector<float> head(static_cast<size_t>(frames * outputs), 0.f);
        pool_.run(static_cast<size_t>(frames), [&](size_t t) {
            const float* row = &hidden[t * C];
            float* sum = &head[t * outputs];
            for (int64_t ch = 0; ch < C; ++ch) {
                const float* w = &br.wt[static_cast<size_t>(ch * outputs)];
                const float x = row[ch];
                for (int64_t o = 0; o < outputs; ++o) sum[o] += w[o] * x;
            }
            for (int64_t o = 0; o < outputs; ++o) sum[o] += br.bias[static_cast<size_t>(o)];
        });
        // every filter frame on its own: windowed source frame, its spectrum times exp(FFT(cepstrum)), back (in parallel)
        std::vector<float> framesout(static_cast<size_t>(filter_frames * fft));
        pool_.run(static_cast<size_t>(filter_frames), [&](size_t fi) {
            thread_local std::unique_ptr<RealFft> plan;
            thread_local int64_t plan_n = 0;
            if (plan_n != fft) {
                plan = std::make_unique<RealFft>(static_cast<size_t>(fft));
                plan_n = fft;
            }
            thread_local std::vector<float> framed, cep;
            thread_local std::vector<std::complex<float>> spec, resp;
            framed.assign(static_cast<size_t>(fft), 0.f);
            cep.assign(static_cast<size_t>(fft), 0.f);
            spec.resize(static_cast<size_t>(bins));
            resp.resize(static_cast<size_t>(bins));
            const int64_t f = static_cast<int64_t>(fi);
            const int64_t start = f * hop - fft / 2;
            for (int64_t n = 0; n < fft; ++n) {
                const int64_t at = start + n;
                if (at >= 0 && at < samples) framed[static_cast<size_t>(n)] = source[static_cast<size_t>(at)] * br.window[static_cast<size_t>(n)];
            }
            plan->forward(framed.data(), spec.data());
            const int64_t sub = std::min(f, steps * frames - 1);
            const int64_t here = sub / steps, following = std::min((sub + 1) / steps, frames - 1);
            const float* a = &head[static_cast<size_t>(here * outputs)];
            const float* b = &head[static_cast<size_t>(following * outputs)];
            for (int64_t ci = 0; ci < coefficients; ++ci) {
                const float value = interpolate ? 0.5f * (a[ci] + b[ci]) : a[ci];
                cep[static_cast<size_t>(br.positions[static_cast<size_t>(ci)])] = value * br.lifter[static_cast<size_t>(ci)];
            }
            cep[0] += head[static_cast<size_t>(here * outputs + coefficients + sub % steps)];
            plan->forward(cep.data(), resp.data());
            for (int64_t k = 0; k < bins; ++k) {
                const float magnitude = std::exp(std::min(std::max(resp[static_cast<size_t>(k)].real(), -14.0f), 6.0f));
                const float angle = resp[static_cast<size_t>(k)].imag();
                spec[static_cast<size_t>(k)] *= std::complex<float>(magnitude * std::cos(angle), magnitude * std::sin(angle));
            }
            plan->inverse(spec.data(), framesout.data() + fi * fft, 1.0f / static_cast<float>(fft));
        });
        // overlap-add over the sum of squared windows, in frame order
        const int64_t padded = samples + fft / 2;
        std::vector<float> sum(static_cast<size_t>(padded + fft), 0.f), env(static_cast<size_t>(padded + fft), 0.f);
        for (int64_t f = 0; f < filter_frames; ++f)
            for (int64_t n = 0; n < fft; ++n) {
                const int64_t at = f * hop + n;
                if (at >= static_cast<int64_t>(sum.size())) break;
                const float w = br.window[static_cast<size_t>(n)];
                sum[static_cast<size_t>(at)] += framesout[static_cast<size_t>(f * fft + n)] * w;
                env[static_cast<size_t>(at)] += w * w;
            }
        for (int64_t at = fft / 2; at < padded; ++at) {
            const float e = env[static_cast<size_t>(at)], s = sum[static_cast<size_t>(at)];
            out[static_cast<size_t>(at - fft / 2)] += e > 1e-11f ? s / e : s;
        }
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    Info info_;
    Config c_;
    std::unique_ptr<dizione::Phonemizer> phonemizer_;
    std::vector<float> tokens_, stress_, voice_, frame_voice_;
    Lin frame_position_, prosody_head_, prosody_projection_, d_out_;
    std::vector<float> d_conv1_, d_conv1b_, d_conv2_, d_conv2b_, d_n1w_, d_n1b_, d_n2w_, d_n2b_;
    Stack encoder_, prosody_, acoustic_;
    Branch harm_, noise_;
    std::vector<bool> phone_, vowel_;
    Plan cache_;
    LiveRate live_rate_{0.05};
};

}  // namespace

bool is_tinyvoca(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "phonemizer/lexicon.tsv", "phonemizer/align.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.at("phonemizer").value("name", std::string()) != "dizione") return no("its phonemizer is not dizione");
        for (const char* t : {"model/tokens.weight", "model/encoder.norm.weight", "model/vocoder.harmonic.weight", "model/duration.out.weight"})
            if (!g.has_tensor(t)) return no(std::string("it has no ") + t);
        for (const std::string& n : g.tensor_names())
            if (n.rfind("model/", 0) == 0 && g.tensor(n).type != gguf::kF32) return no("tiny-voca runs FP32 weights only (" + n + ")");
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not tiny-voca's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_tinyvoca(std::shared_ptr<const gguf::File> g) { return std::make_unique<TinyVocaModel>(std::move(g)); }

}  // namespace open_diffusion::speech

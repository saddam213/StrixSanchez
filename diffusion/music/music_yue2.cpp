// YuE2 3B (m-a-p's, audio.cpp's yue2 family) from audio.cpp's GGUF files, its NAR on the NPU with the YuE2-NPU2 kernel
// set (music_yue2_npu.hpp; without it, or with STRIXFLOW_YUE2_CPU=1, wholly on the CPU) and the rest on the CPU: a port of audio.cpp's
// models/yue2 (pipeline.cpp, ar_runtime.cpp, nar_runtime.cpp, tokenizer_text.cpp) and its Oobleck audio VAE
// (framework/codecs/oobleck_audio_vae_runtime.cpp). A model folder holds the model GGUF (yue2-3b-*.gguf: the AR and NAR
// weights of the mixture-of-transformers), the VAE GGUF (yue2-vae-*.gguf), the tiktoken vocabulary yue2-qwen.tiktoken
// and the sidecar configs (yue2-*-config.json), beside the GGUF or in its sidecars\ folder.
//
//   prompt     [EOD] + the text "<instruction>\n[Tags]\n<style>\n[Lyrics]\n<lyrics>\n" + <abc> (route full / melody), or
//              + <abc></abc><music> (route off); the instruction is the route's (types.cpp's cot_instruction). The
//              text in Qwen's tiktoken BPE (Qwen2's pre-tokenizer, its specials matched in the text): a tokenizer.json
//              built here from the .tiktoken file (merges by rank, as transformers' TikTokenConverter writes them)
//   ABC        (routes full and melody) the AR (28 Qwen3 layers at 2048: input_layernorm, self_attn with q / k norms,
//              rotate-half RoPE theta 1e6, SwiGLU 6144; Q8_0 kept 8-bit, cpu_decoder.hpp) samples a score token by
//              token over its first 151849 logits (bf16-rounded, as audio.cpp reads them back): ids below 151643 and,
//              after min_tokens, </abc>; repetition penalty over a window, top-k, top-p, temperature, the draw
//              std::discrete_distribution over mt19937(seed) (ar_runtime.cpp's sampler, generation config's "abc")
//   semantic   then </abc><music> and the codec tokens (32768 at 25 a second) over the logits of </music> and the
//              codes, the generation config's "semantic" sampling, mt19937(seed) anew; with guidance g != 1 a second
//              sequence (EOD, the instruction, <abc> score </abc> <music>) and neg + g (pos - neg). The song's length
//              is the model's (it ends with </music>) up to `seconds` (25 tokens a second; 0: its max_tokens, 360 s)
//   NAR        </music> fed too, the AR's keys and values of the whole sequence are the context of the acoustic
//              rows: frames + 2 rows (zero rows around the latents) of vae2llm(latent) + the time embedding (256
//              sinusoids of t, MLP with SiLU) + latent_pos_embed, through the 28 NAR layers (the nar_ weights, the
//              rows bidirectional over [AR keys; their own], RoPE at positions after the sequence), model.norm and
//              llm2vae; `steps` midpoint steps of the flow from t = 1 to 0 (t as logit(t) clamped, its sigmoid in the
//              features), from std::normal_distribution<float> over mt19937(seed) [frames][64]. The 28 layers and
//              model.norm on the NPU when a bucket of the kernel set holds the song (music_yue2_npu.hpp), else here
//   VAE        Oobleck's decoder (64 -> 2048 channels, blocks of stride 6 5 4 4 2 2: snake, a transposed conv of
//              kernel 2s cut to L s + s - 2 ceil(s / 2), three residual units of dilation 1 3 9; snake, a conv to 2
//              channels; snake x + sin(e^a x)^2 / (e^b + 1e-9)), in tiles of 1024 latent frames with 16 frames of
//              halo a side (frames x 1920 - 64 samples, stereo at 48 kHz, as decoded: no limiter)
// audio.cpp's CPU path quantizes the activations of its Q8_0 products to Q8_0; here they are bf16 (cpu_decoder.hpp),
// so a seed gives the same first tokens and then a song of its own (see README).
#include "music.hpp"
#include "music_yue2_npu.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "npu_lm_set.hpp"
#include "oobleck.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>

#include "nlohmann/json.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace open_diffusion::music {

namespace {

using Clock = std::chrono::steady_clock;
using cpu_text::Pool;
namespace ops = oobleck::ops;

constexpr int32_t kEod = 151643, kAbcStart = 151847, kAbcEnd = 151848, kMusicStart = 151851, kMusicEnd = 151852;
constexpr int32_t kCodecOffset = 151853, kCodecSize = 32768;
constexpr size_t kD = 2048, kLatent = 64;
constexpr float kFrameRate = 25.0f;
constexpr int kDefaultSteps = 8, kMaxSteps = 64;
constexpr int64_t kContext = 24576;
constexpr const char* kModel = "model_weights/";
constexpr const char* kVae = "vae_weights/";

std::string u8(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

bool blank(const std::string& s) { return s.find_first_not_of(" \t\r\n") == std::string::npos; }

std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("yue2: cannot read " + u8(p));
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// A sidecar of the model: beside the GGUF, or in its sidecars\ folder ("" when neither)
fs::path sidecar(const fs::path& dir, const std::string& name) {
    std::error_code ec;
    for (const fs::path& p : {dir / name, dir / "sidecars" / name})
        if (fs::is_regular_file(p, ec)) return p;
    return {};
}

// ---------------------------------------------------------------------------------------------------- the tokenizer

// GPT-2's byte to unicode table
std::array<std::string, 256> byte_strings() {
    std::array<std::string, 256> out;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const uint32_t cp = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        std::string s;
        if (cp < 0x80) s.push_back(static_cast<char>(cp));
        else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        out[static_cast<size_t>(b)] = s;
    }
    return out;
}

std::string base64(const std::string& in) {
    std::string out;
    int bits = 0, value = 0;
    for (const unsigned char c : in) {
        if (c == '=') break;
        int d = -1;
        if (c >= 'A' && c <= 'Z') d = c - 'A';
        else if (c >= 'a' && c <= 'z') d = 26 + c - 'a';
        else if (c >= '0' && c <= '9') d = 52 + c - '0';
        else if (c == '+') d = 62;
        else if (c == '/') d = 63;
        if (d < 0) throw std::runtime_error("yue2: the tiktoken vocabulary has invalid base64");
        value = (value << 6) | d;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((value >> bits) & 0xFF));
        }
    }
    return out;
}

// A tokenizer.json (Hugging Face's BPE) of the tiktoken vocabulary: byte-level, Qwen2's pre-tokenizer regex (as
// audio.cpp's llama_bpe Qwen2 type), no normalizer, the merges of every split of a token into two tokens ordered by
// its rank (transformers' TikTokenConverter), the specials audio.cpp registers as added tokens
std::string tokenizer_json(const std::string& tiktoken) {
    std::vector<std::string> tokens;                 // bytes by rank
    std::map<std::string, int32_t> rank;
    std::istringstream in(tiktoken);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream parts(line);
        std::string b64;
        long long r = -1;
        if (!(parts >> b64 >> r) || r < 0 || r > INT_MAX || r != static_cast<long long>(tokens.size()))
            throw std::runtime_error("yue2: the tiktoken vocabulary has an invalid line");
        tokens.push_back(base64(b64));
        rank.emplace(tokens.back(), static_cast<int32_t>(r));
    }
    if (tokens.size() != static_cast<size_t>(kEod)) throw std::runtime_error("yue2: the tiktoken vocabulary must hold 151643 ranks");
    const auto bs = byte_strings();
    const auto mapped = [&](const std::string& bytes) {
        std::string s;
        for (const unsigned char b : bytes) s += bs[b];
        return s;
    };
    json vocab = json::object();
    for (size_t i = 0; i < tokens.size(); ++i) vocab[mapped(tokens[i])] = static_cast<int32_t>(i);
    struct Merge {
        int32_t l, r, rank;
    };
    std::vector<Merge> merges;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string& t = tokens[i];
        std::vector<Merge> local;
        for (size_t k = 1; k < t.size(); ++k) {
            const auto a = rank.find(t.substr(0, k)), b = rank.find(t.substr(k));
            if (a != rank.end() && b != rank.end()) local.push_back({a->second, b->second, static_cast<int32_t>(i)});
        }
        std::stable_sort(local.begin(), local.end(), [](const Merge& x, const Merge& y) { return x.l != y.l ? x.l < y.l : x.r < y.r; });
        merges.insert(merges.end(), local.begin(), local.end());
    }
    json m = json::array();
    for (const Merge& x : merges) m.push_back(mapped(tokens[static_cast<size_t>(x.l)]) + " " + mapped(tokens[static_cast<size_t>(x.r)]));
    json added = json::array();
    const auto add = [&](const std::string& content, int32_t id) {
        added.push_back({{"id", id}, {"content", content}, {"single_word", false}, {"lstrip", false}, {"rstrip", false},
                         {"normalized", false}, {"special", true}});
    };
    const char* base[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<R>", "<S>", "<X>", "<mask>", "<sep>"};
    int32_t id = kEod;
    for (const char* s : base) add(s, id++);
    for (int i = 0; i < 200; ++i, ++id)
        if (id != kAbcStart && id != kAbcEnd && id != kMusicStart && id != kMusicEnd) add("<extra_" + std::to_string(i) + ">", id);
    add("<abc>", kAbcStart);
    add("</abc>", kAbcEnd);
    add("<music>", kMusicStart);
    add("</music>", kMusicEnd);
    const std::string regex =
        "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    json root = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", added},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           json::array({{{"type", "Split"}, {"pattern", {{"Regex", regex}}}, {"behavior", "Isolated"}, {"invert", false}},
                        {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", false}, {"use_regex", false}}})}}},
        {"post_processor", nullptr},
        {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", false}, {"use_regex", false}}},
        {"model",
         {{"type", "BPE"}, {"dropout", nullptr}, {"unk_token", nullptr}, {"continuing_subword_prefix", ""}, {"end_of_word_suffix", ""},
          {"fuse_unk", false}, {"byte_fallback", false}, {"ignore_merges", false}, {"vocab", vocab}, {"merges", m}}},
    };
    return root.dump();
}

// ---------------------------------------------------------------------------------------------------- the sampler

struct Sampling {
    float temperature = 1.0f, top_p = 0.95f, repetition_penalty = 1.2f;
    int64_t top_k = 100, penalty_window = 50, min_tokens = 200, max_tokens = 9000;
};

Sampling parse_sampling(const json& j, Sampling s) {
    s.temperature = j.value("temperature", s.temperature);
    s.top_p = j.value("top_p", s.top_p);
    s.top_k = j.value("top_k", s.top_k);
    s.repetition_penalty = j.value("repetition_penalty", s.repetition_penalty);
    s.penalty_window = j.value("penalty_window", s.penalty_window);
    s.min_tokens = j.value("min_tokens", s.min_tokens);
    s.max_tokens = j.value("max_tokens", s.max_tokens);
    return s;
}

struct Range {
    int64_t begin = 0, end = 0;
};

// ar_runtime.cpp's sample_from_allowed_ranges: top-k over the ranges (ties to the lower id), top-p over the kept
// sorted ascending, the draw std::discrete_distribution over the weights exp(score / T - max) in double
int32_t sample_ranges(const std::vector<float>& logits, const std::array<Range, 2>& ranges, const Sampling& s, std::mt19937& rng) {
    std::vector<int32_t> kept, cand;
    const bool bounded = s.top_k > 0;
    if (bounded) {
        const size_t keep = static_cast<size_t>(std::max<int64_t>(s.top_k, 1));
        const auto worse = [&](int32_t a, int32_t b) {
            const float x = logits[static_cast<size_t>(a)], y = logits[static_cast<size_t>(b)];
            return x == y ? a > b : x > y;
        };
        for (const Range& r : ranges) {
            const int64_t b = std::max<int64_t>(0, r.begin), e = std::min<int64_t>(r.end, static_cast<int64_t>(logits.size()));
            for (int64_t t = b; t < e; ++t) {
                const float score = logits[static_cast<size_t>(t)];
                if (!std::isfinite(score)) continue;
                const auto id = static_cast<int32_t>(t);
                if (cand.size() < keep) {
                    cand.push_back(id);
                    std::push_heap(cand.begin(), cand.end(), worse);
                } else {
                    const int32_t w = cand.front();
                    const float ws = logits[static_cast<size_t>(w)];
                    if (score > ws || (score == ws && id < w)) {
                        std::pop_heap(cand.begin(), cand.end(), worse);
                        cand.back() = id;
                        std::push_heap(cand.begin(), cand.end(), worse);
                    }
                }
            }
        }
        kept = cand;
    } else {
        for (const Range& r : ranges) {
            const int64_t b = std::max<int64_t>(0, r.begin), e = std::min<int64_t>(r.end, static_cast<int64_t>(logits.size()));
            for (int64_t t = b; t < e; ++t)
                if (std::isfinite(logits[static_cast<size_t>(t)])) kept.push_back(static_cast<int32_t>(t));
        }
    }
    if (kept.empty()) throw std::runtime_error("yue2: the sampler has no finite logits");
    const auto score = [&](int32_t t) { return logits[static_cast<size_t>(t)] / s.temperature; };
    if (s.top_p < 1.0f) {
        std::sort(kept.begin(), kept.end(), [&](int32_t a, int32_t b) {
            const float x = score(a), y = score(b);
            return x == y ? a < b : x < y;
        });
    } else if (bounded) {
        std::sort(kept.begin(), kept.end());
    }
    float mx = -std::numeric_limits<float>::infinity();
    for (const int32_t t : kept) mx = std::max(mx, score(t));
    std::vector<double> w(kept.size());
    double total = 0.0;
    for (size_t i = 0; i < kept.size(); ++i) total += (w[i] = std::exp(static_cast<double>(score(kept[i]) - mx)));
    if (s.top_p < 1.0f) {
        double cum = 0.0;
        size_t n = 0;
        const double remove = 1.0 - static_cast<double>(s.top_p);
        const size_t protect = kept.size() - 1;
        for (size_t i = 0; i < kept.size(); ++i) {
            cum += w[i] / total;
            if (i < protect && cum <= remove) continue;
            kept[n] = kept[i];
            w[n] = w[i];
            ++n;
        }
        kept.resize(n);
        w.resize(n);
    }
    std::discrete_distribution<size_t> dist(w.begin(), w.end());
    return kept[dist(rng)];
}

void penalize(std::vector<float>& logits, const std::vector<int32_t>& emitted, const Sampling& s, int32_t (*index)(int32_t)) {
    if (s.repetition_penalty == 1.0f || emitted.empty()) return;
    const int64_t b = std::max<int64_t>(0, static_cast<int64_t>(emitted.size()) - s.penalty_window);
    for (int64_t i = b; i < static_cast<int64_t>(emitted.size()); ++i) {
        const int32_t k = index(emitted[static_cast<size_t>(i)]);
        if (k < 0 || k >= static_cast<int32_t>(logits.size())) continue;
        float& v = logits[static_cast<size_t>(k)];
        v = v < 0.0f ? v * s.repetition_penalty : v / s.repetition_penalty;
    }
}

int32_t abc_index(int32_t t) { return t; }
int32_t semantic_index(int32_t t) { return t == kMusicEnd ? 0 : (t >= kCodecOffset && t < kCodecOffset + kCodecSize ? t - kCodecOffset + 1 : -1); }

// ---------------------------------------------------------------------------------------------------- weights

// Rows [row0, row0 + rows) of a Q8_0 or Q4_0 [*, in] tensor as a Q8 Linear (Q4_0 converted exactly), its outputs padded
// with zero rows to 16
cpu_decoder::DLinear q8_rows(Pool& pool, const gguf::File& g, const std::string& name, size_t row0, size_t rows, size_t in) {
    const gguf::Tensor& t = g.tensor(name);
    if ((t.type != gguf::kQ8_0 && t.type != gguf::kQ4_0) || in % 32 != 0 || t.shape.size() != 2 || static_cast<size_t>(t.shape[1]) != in ||
        row0 + rows > static_cast<size_t>(t.shape[0]))
        throw std::runtime_error("yue2: " + name + " is not a Q8_0 or Q4_0 head of the model's shape");
    const bool q4 = t.type == gguf::kQ4_0;
    cpu_decoder::DLinear L;
    L.is_q8 = true;
    L.in = in;
    L.out = (rows + 15) / 16 * 16;
    const size_t blocks = in / 32, panels = L.out / 16, stride = blocks * 34;
    L.q.resize(panels * blocks * 512);
    L.s.resize(panels * blocks * 16);
    const size_t src_stride = q4 ? blocks * 18 : stride;
    const uint8_t* data = g.data(t) + row0 * src_stride;
    pool.run(panels, [&](size_t pp) {
        std::vector<uint8_t> tmp;
        const uint8_t* src = data + pp * 16 * src_stride;
        const size_t have = std::min<size_t>(16, rows - pp * 16);
        if (q4 || have < 16) {
            // the panel's rows as Q8_0 blocks, zero rows past the end
            tmp.assign(16 * stride, 0);
            for (size_t o = 0; o < have; ++o) {
                if (q4)
                    for (size_t b = 0; b < blocks; ++b) gguf::q4_0_to_q8_0(src + o * src_stride + b * 18, tmp.data() + o * stride + b * 34);
                else
                    std::memcpy(tmp.data() + o * stride, src + o * stride, stride);
            }
            src = tmp.data();
        }
        for (size_t b = 0; b < blocks; ++b)
            cpu_decoder::detail::q8_panel_block(src, stride, b, L.q.data() + (pp * blocks + b) * 512, L.s.data() + (pp * blocks + b) * 16);
    });
    L.bf.out = L.q8.out = L.out;
    L.bf.in = L.q8.in = in;
    L.fix();
    return L;
}

// A conv as oobleck.hpp's fp32 GEMM: W [out][in][taps] packed in groups of 64 outputs, tap j reading input row m + off[j]
struct G {
    ops::avector<float> w;
    std::vector<float> b;
    std::vector<ptrdiff_t> off;
    size_t cin = 0, n = 0, out = 0;
};

G pack(const std::vector<float>& W, const std::vector<float>& b, size_t out, size_t in, size_t k, std::vector<ptrdiff_t> off) {
    constexpr size_t P = ops::PANEL;
    if (W.size() != out * in * k || off.size() != k) throw std::runtime_error("yue2: a VAE weight's shape is not the model's");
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

// ---------------------------------------------------------------------------------------------------- the VAE

class Vae {
public:
    Vae(Pool& pool, const gguf::File& g, const json& config) : pool_(pool), isa_(ops::best_isa()) {
        const json& dc = config.contains("decoder_config") ? config.at("decoder_config") : json::object();
        const size_t channels = dc.value("channels", 64);
        std::vector<size_t> mult = dc.value("c_mults", std::vector<size_t>{1, 2, 4, 8, 16, 32});
        strides_ = dc.value("strides", std::vector<size_t>{2, 2, 4, 4, 5, 6});
        if (dc.value("final_tanh", false) || mult.size() != strides_.size() || config.value("audio_channels", 2) != 2)
            throw std::runtime_error("yue2: an unsupported VAE configuration");
        std::vector<size_t> ch{channels};
        for (const size_t m : mult) ch.push_back(channels * m);
        const auto f = [&](const std::string& n) { return g.floats(std::string(kVae) + "decoder." + n); };
        const auto conv = [&](const std::string& n, size_t out, size_t in, size_t k, size_t dil, bool bias) {
            std::vector<ptrdiff_t> off;
            for (size_t j = 0; j < k; ++j) off.push_back((static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(k / 2)) * static_cast<ptrdiff_t>(dil));
            return pack(f(n + ".weight"), bias ? f(n + ".bias") : std::vector<float>(), out, in, k, off);
        };
        const auto snake = [&](const std::string& n) {
            std::vector<float> a = f(n + ".alpha"), b = f(n + ".beta");
            for (size_t i = 0; i < a.size(); ++i) {
                a[i] = std::exp(a[i]);
                b[i] = 1.0f / (std::exp(b[i]) + 1.0e-9f);
            }
            a.insert(a.end(), b.begin(), b.end());
            return a;
        };
        const size_t n = strides_.size();
        conv_in_ = conv("layers.0", ch.back(), 64, 7, 1, true);
        for (size_t i = 0; i < n; ++i) {
            const size_t block = n - i, s = strides_[block - 1];
            Block B;
            B.stride = s;
            B.in = ch[block];
            B.out = ch[block - 1];
            const std::string p = "layers." + std::to_string(i + 1) + ".layers.";
            B.snake = snake(p + "0");
            // the transposed conv [in][out][2s] per output phase r: taps m at kernel r + m s, reading input row q0 - m
            const std::vector<float> w = f(p + "1.weight");
            B.bias = f(p + "1.bias");
            const size_t K = 2 * s;
            if (w.size() != B.in * B.out * K) throw std::runtime_error("yue2: the VAE's transposed conv is not its shape");
            for (size_t r = 0; r < s; ++r) {
                const size_t taps = (K - r + s - 1) / s;
                std::vector<float> W(B.out * B.in * taps);
                std::vector<ptrdiff_t> off;
                for (size_t m = 0; m < taps; ++m) {
                    off.push_back(-static_cast<ptrdiff_t>(m));
                    for (size_t o = 0; o < B.out; ++o)
                        for (size_t c = 0; c < B.in; ++c) W[(o * B.in + c) * taps + m] = w[(c * B.out + o) * K + r + m * s];
                }
                B.phase.push_back(pack(W, {}, B.out, B.in, taps, off));
            }
            const size_t dil[3] = {1, 3, 9};
            for (size_t u = 0; u < 3; ++u) {
                const std::string q = p + std::to_string(2 + u) + ".layers.";
                Unit U;
                U.snake1 = snake(q + "0");
                U.conv1 = conv(q + "1", B.out, B.out, 7, dil[u], true);
                U.snake2 = snake(q + "2");
                U.conv2 = conv(q + "3", B.out, B.out, 1, 1, true);
                U.dilation = dil[u];
                B.units.push_back(std::move(U));
            }
            blocks_.push_back(std::move(B));
        }
        snake_out_ = snake("layers." + std::to_string(n + 1));
        conv_out_ = conv("layers." + std::to_string(n + 2), 2, ch.front(), 7, 1, false);
    }

    // latents [frames][64] -> stereo [samples][2], frames x 1920 - 64 samples (a whole tile: the decoder's own output)
    std::vector<float> decode(const float* lat, size_t frames) {
        // conv_in over [frames][64] with 3 zero rows a side
        size_t L = frames, C = 64;
        std::vector<float> x = conv_zero(conv_in_, std::vector<float>(lat, lat + frames * 64), L, 3);
        C = conv_in_.out;
        for (const Block& B : blocks_) {
            // snake, then the transposed conv: full output f = r + s j reads input rows j - m (zero outside)
            snake_rows(x, L, C, B.snake.data());
            const size_t s = B.stride, K = 2 * s, lead = (K + s - 1) / s, full = (L - 1) * s + K;
            const size_t crop = (s + 1) / 2, len = L * s + s - 2 * crop;
            std::vector<float> in((lead + L + lead) * C, 0.f);
            std::copy(x.begin(), x.end(), in.begin() + static_cast<std::ptrdiff_t>(lead * C));
            std::vector<float>().swap(x);
            const size_t Co = B.out;
            std::vector<float> up(len * Co);
            for (size_t r = 0; r < s; ++r) {
                const size_t rows = (full - r + s - 1) / s;
                const G& g = B.phase[r];
                std::vector<float> ph(rows * g.n);
                gemm(g, in.data() + lead * C, C, rows, ph.data(), g.n);
                pool_.run(rows, [&](size_t j) {
                    const size_t f = r + s * j;
                    if (f < crop || f >= crop + len) return;
                    float* d = up.data() + (f - crop) * Co;
                    const float* p = ph.data() + j * g.n;
                    for (size_t o = 0; o < Co; ++o) d[o] = p[o] + B.bias[o];
                });
            }
            std::vector<float>().swap(in);
            x = std::move(up);
            L = len;
            C = Co;
            for (const Unit& U : B.units) {
                std::vector<float> h = x;
                snake_rows(h, L, C, U.snake1.data());
                h = conv_zero(U.conv1, h, L, 3 * U.dilation);
                snake_rows(h, L, C, U.snake2.data());
                const std::vector<float> y = conv_zero(U.conv2, h, L, 0);
                pool_.run(L, [&](size_t t) {
                    float* xr = x.data() + t * C;
                    const float* yr = y.data() + t * C;
                    for (size_t c = 0; c < C; ++c) xr[c] += yr[c];
                });
            }
        }
        snake_rows(x, L, C, snake_out_.data());
        return conv_zero(conv_out_, x, L, 3);
    }

private:
    struct Unit {
        std::vector<float> snake1, snake2;
        G conv1, conv2;
        size_t dilation = 1;
    };
    struct Block {
        size_t stride = 1, in = 0, out = 0;
        std::vector<float> snake, bias;
        std::vector<G> phase;
        std::vector<Unit> units;
    };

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

    // the conv of x [L][cin] with `pad` zero rows a side: [L][out]
    std::vector<float> conv_zero(const G& g, const std::vector<float>& x, size_t L, size_t pad) {
        std::vector<float> in((pad + L + pad) * g.cin, 0.f);
        std::copy(x.begin(), x.end(), in.begin() + static_cast<std::ptrdiff_t>(pad * g.cin));
        std::vector<float> y(L * g.n);
        gemm(g, in.data() + pad * g.cin, g.cin, L, y.data(), g.n);
        if (g.n != g.out) {
            for (size_t m = 0; m < L; ++m) std::memmove(y.data() + m * g.out, y.data() + m * g.n, g.out * 4);
            y.resize(L * g.out);
        }
        return y;
    }

    // snake in place: x + sin(a x)^2 / b, a and 1 / b per channel ([2][C])
    void snake_rows(std::vector<float>& x, size_t L, size_t C, const float* p) {
        const size_t block = 4096;
        pool_.run((L + block - 1) / block, [&](size_t bi) {
            for (size_t t = bi * block; t < std::min(L, bi * block + block); ++t) {
                float* r = x.data() + t * C;
                for (size_t c = 0; c < C; ++c) {
                    const float s = std::sin(p[c] * r[c]);
                    r[c] = r[c] + p[C + c] * (s * s);
                }
            }
        });
    }

    Pool& pool_;
    ops::Isa isa_;
    std::vector<size_t> strides_;
    G conv_in_, conv_out_;
    std::vector<Block> blocks_;
    std::vector<float> snake_out_;
};

// ---------------------------------------------------------------------------------------------------- the model

class Yue2 final : public Generator {
public:
    Yue2(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, Options options)
        : g_(std::move(gp)), options_(options), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))) {
        const auto t0 = Clock::now();
        const fs::path dir = g_->path().parent_path();
        // the VAE beside the model, the vocabulary and the configs
        for (const auto& e : fs::directory_iterator(dir)) {
            const std::string n = u8(e.path().filename());
            if (e.is_regular_file() && e.path().extension() == ".gguf" && n.rfind("yue2-vae", 0) == 0) {
                if (!vae_file_.empty() && u8(vae_file_.filename()).find("f16") != std::string::npos) continue;
                vae_file_ = e.path();
            }
        }
        if (vae_file_.empty()) throw std::runtime_error("yue2: the model's VAE (yue2-vae-f16.gguf) is not beside " + u8(g_->path()));
        const fs::path tiktoken = sidecar(dir, "yue2-qwen.tiktoken");
        if (tiktoken.empty()) throw std::runtime_error("yue2: the model's vocabulary (yue2-qwen.tiktoken) is not beside " + u8(g_->path()));
        if (const fs::path p = sidecar(dir, "yue2-generation-config.json"); !p.empty()) {
            const json gc = json::parse(read_file(p));
            if (gc.contains("abc")) abc_ = parse_sampling(gc.at("abc"), abc_);
            if (gc.contains("semantic")) semantic_ = parse_sampling(gc.at("semantic"), semantic_);
            context_ = gc.value("context", context_);
        }
        if (const fs::path p = sidecar(dir, "yue2-vae-config.json"); !p.empty()) vae_config_ = json::parse(read_file(p));
        if (const fs::path p = sidecar(dir, "yue2-model-config.json"); !p.empty()) {
            const json mc = json::parse(read_file(p));
            if (mc.value("hidden_size", 0) != static_cast<int>(kD) || mc.value("latent_dim", 0) != static_cast<int>(kLatent) ||
                mc.value("timestep_shift", 1.0) != 1.0)
                throw std::runtime_error("yue2: an unsupported model configuration");
        }
        tok_ = make_tokenizer(tokenizer_json(read_file(tiktoken)));
        if (!options_.low_memory) load();
        info_.model = "yue2";
        info_.sample_rate = vae_config_.value("sample_rate", 48000);
        info_.channels = 2;
        info_.max_seconds = static_cast<float>(semantic_.max_tokens) / kFrameRate;
        info_.default_seconds = 0.f;
        info_.default_steps = kDefaultSteps;
        info_.max_steps = kMaxSteps;
        info_.default_guidance = 1.0f;
        info_.tasks = 0;
        info_.sampling = 1;                                        // SF_SAMPLING_GUIDANCE
        if (timing()) std::fprintf(stderr, "  timing yue2: loaded in %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const Plan p = plan(r);
        return (static_cast<size_t>(p.semantic.max_tokens) * 1920 + 1920) * 2;
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        const Plan p = plan(r);
        const auto t0 = Clock::now();
        // in low memory mode nothing stays loaded, however the song ends, or its load
        struct Release {
            Yue2* model;
            ~Release() {
                if (model) model->release();
            }
        } const loaded{options_.low_memory ? this : nullptr};
        if (!ar_) load();
        Song song;
        // the score and the codes: a test hook forces audio.cpp's (STRIXFLOW_YUE2_CODES: a JSON array of codec
        // indices; STRIXFLOW_YUE2_ABC: the score's text), else sampled
        std::vector<int32_t> forced_codes;
        if (const char* f = std::getenv("STRIXFLOW_YUE2_CODES"); f && *f) {
            for (const auto& v : json::parse(read_file(f))) forced_codes.push_back(v.get<int32_t>());
            if (const char* a = std::getenv("STRIXFLOW_YUE2_ABC"); a && *a && p.cot != Cot::Off) song.abc = tok_.encode(read_file(a));
        }
        cpu_decoder::KvCache cache;
        double t_abc = 0, t_sem = 0;
        const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
        if (forced_codes.empty()) {
            generate_tokens(p, r.seed, cache, song, progress, t_abc, t_sem);
        } else {
            song.codes = forced_codes;
            std::vector<int32_t> ids = p.prefix;
            if (p.cot != Cot::Off) {
                ids.insert(ids.end(), song.abc.begin(), song.abc.end());
                ids.push_back(kAbcEnd);
                ids.push_back(kMusicStart);
            }
            for (const int32_t c : song.codes) ids.push_back(c + kCodecOffset);
            ids.push_back(kMusicEnd);
            prefill(*ar_, cache, ids, nullptr, nullptr);
        }
        if (song.codes.empty()) throw std::runtime_error("yue2: the model wrote no music tokens");
        const std::string lm_steps = npu_lm_ ? npu_lm::describe(npu_lm_->times, lm0) : std::string();
        dump("yue2_codes.json", song.codes);
        // the acoustic flow over the AR's context, then the VAE
        const auto t1 = Clock::now();
        std::vector<float> latents = nar(cache, song.codes, p.steps, r.seed, progress);
        cache = cpu_decoder::KvCache();
        const double t_nar = since(t1);
        if (options_.low_memory) release();
        const auto t2 = Clock::now();
        std::vector<float> audio = decode(latents, song.codes.size(), progress);
        if (timing())
            std::fprintf(stderr,
                         "  timing yue2: %zu ABC tokens in %.2f s, %zu codes (%.1f s) in %.2f s (%.1f ms a token), NAR %d steps %.2f s, VAE %.2f s, total %.2f s\n",
                         song.abc.size(), t_abc, song.codes.size(), song.codes.size() / kFrameRate, t_sem,
                         1000.0 * t_sem / std::max<size_t>(1, song.codes.size()), p.steps, t_nar, since(t2), since(t0));
        if (timing())
            std::fprintf(stderr, "  timing yue2: AR %s, NAR on the %s (%.2f s on the NPU, bucket %d)\n",
                         lm_steps.empty() ? "on the CPU" : ("with " + lm_steps).c_str(), nar_on_npu_ ? "NPU" : "CPU", nar_npu_s_, nar_bucket_);
        return audio;
    }

private:
    enum class Cot { Off, Melody, Full };
    struct Plan {
        Cot cot = Cot::Full;
        std::vector<int32_t> prefix;                         // [EOD] text <abc> (off: <abc></abc><music>)
        Sampling semantic;
        float guidance = 1.0f;
        int steps = kDefaultSteps;
    };
    struct Song {
        std::vector<int32_t> abc, codes;
    };

    static const char* instruction(Cot c) {
        switch (c) {
        case Cot::Off: return "Generate music with codec tokens from the given conditions.";
        case Cot::Melody: return "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
        default: return "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
        }
    }

    Plan plan(const Request& r) {
        if (r.task != 0) throw std::invalid_argument("YuE2 makes songs from a style and lyrics only (no source audio tasks)");
        if (blank(r.caption)) throw std::invalid_argument("YuE2 requires a style (the caption: genre, instruments, mood, voice)");
        if (r.steps < 0 || r.steps > kMaxSteps) throw std::invalid_argument("YuE2's flow takes 1 to " + std::to_string(kMaxSteps) + " steps");
        if (!(r.guidance >= 0.f) || r.guidance > 20.f) throw std::invalid_argument("YuE2's guidance is 0 to 20");
        if (!(r.seconds >= 0.f) || r.seconds > info_.max_seconds)
            throw std::invalid_argument("YuE2 makes songs of up to " + std::to_string(static_cast<int>(info_.max_seconds)) + " s");
        Plan p;
        std::string route;
        for (const char c : r.route) route.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        if (route.empty() || route == "full") p.cot = Cot::Full;
        else if (route == "melody") p.cot = Cot::Melody;
        else if (route == "off") p.cot = Cot::Off;
        else throw std::invalid_argument("YuE2's route is full, melody or off, not '" + r.route + "'");
        const std::string text = std::string(instruction(p.cot)) + "\n[Tags]\n" + r.caption + "\n[Lyrics]\n" + r.lyrics + "\n";
        p.prefix.push_back(kEod);
        const std::vector<int32_t> ids = tok_.encode(text);
        p.prefix.insert(p.prefix.end(), ids.begin(), ids.end());
        p.prefix.push_back(kAbcStart);
        if (p.cot == Cot::Off) {
            p.prefix.push_back(kAbcEnd);
            p.prefix.push_back(kMusicStart);
        }
        p.semantic = semantic_;
        if (r.seconds > 0.f) {
            p.semantic.max_tokens = std::max<int64_t>(1, static_cast<int64_t>(std::lround(r.seconds * kFrameRate)));
            p.semantic.min_tokens = std::min(p.semantic.min_tokens, p.semantic.max_tokens);
        }
        p.guidance = r.guidance > 0.f ? r.guidance : (p.cot == Cot::Off ? 1.01f : 1.0f);
        p.steps = r.steps > 0 ? r.steps : kDefaultSteps;
        const int64_t abc_max = p.cot == Cot::Off ? 0 : abc_.max_tokens;
        if (static_cast<int64_t>(p.prefix.size()) + abc_max + 2 + 2 * p.semantic.max_tokens + 3 > context_)
            throw std::invalid_argument("YuE2's style, lyrics and song do not fit its " + std::to_string(context_) +
                                        " positions: shorten the lyrics or the song");
        return p;
    }

    // ---- the networks

    // Whether the NAR runs on the NPU: a kernel set was given and STRIXFLOW_YUE2_CPU is not set.
    bool npu() const { return options_.kernels != nullptr && !env_on("STRIXFLOW_YUE2_CPU"); }

    static bool env_on(const char* name) {
        const char* v = std::getenv(name);
        return v && *v && std::strcmp(v, "0") != 0;
    }

    static cpu_decoder::Dims dims() {
        cpu_decoder::Dims d;
        d.layers = 28;
        d.dim = kD;
        d.ffn = 6144;
        d.heads = 16;
        d.kv_heads = 8;
        d.head_dim = 128;
        d.theta = 1000000.0;
        d.eps = 1e-6f;
        return d;
    }

    // The AR's (nar: the NAR's) layers into w
    void load_layers(cpu_decoder::Weights& w, bool nar) {
        const gguf::File& g = *g_;
        const cpu_decoder::Dims d = dims();
        const std::string m = std::string(kModel) + "model.";
        w.d = d;
        w.d.bidirectional = nar;
        w.layers.resize(d.layers);
        const std::string a = nar ? "nar_" : "";
        for (size_t l = 0; l < d.layers; ++l) {
            const std::string q = m + "layers." + std::to_string(l) + ".";
            cpu_decoder::Layer& L = w.layers[l];
            L.in_norm = g.floats(q + a + "input_layernorm.weight", kD);
            L.post_norm = g.floats(q + (nar ? "nar_pre_mlp_layernorm.weight" : "post_attention_layernorm.weight"), kD);
            L.q_norm = g.floats(q + a + "self_attn.q_norm.weight", d.head_dim);
            L.k_norm = g.floats(q + a + "self_attn.k_norm.weight", d.head_dim);
            L.qkv = cpu_decoder::make_linear(pool_, g, {{q + a + "self_attn.q_proj.weight", d.qd()}, {q + a + "self_attn.k_proj.weight", d.kvd()},
                                                        {q + a + "self_attn.v_proj.weight", d.kvd()}}, kD, true);
            L.o = cpu_decoder::make_linear(pool_, g, {{q + a + "self_attn.o_proj.weight", kD}}, d.qd(), true);
            L.gate_up = cpu_decoder::make_linear(pool_, g, {{q + a + "mlp.gate_proj.weight", d.ffn}, {q + a + "mlp.up_proj.weight", d.ffn}}, kD, true);
            L.down = cpu_decoder::make_linear(pool_, g, {{q + a + "mlp.down_proj.weight", kD}}, d.ffn, true);
        }
        w.norm = g.floats(m + "norm.weight", kD);
    }

    // The NAR's layers on the CPU (a song no bucket of the kernel set holds, or STRIXFLOW_YUE2_NAR_COMPARE)
    void ensure_cpu_nar() {
        if (nar_) return;
        load_layers(narw_, true);
        nar_ = std::make_unique<cpu_decoder::Decoder>(narw_, pool_);
    }

    void load() {
        const gguf::File& g = *g_;
        const auto t0 = Clock::now();
        // the NPU's packed weights (the first load packs them into the cache beside the file)
        if (npu()) pack_ = yue2npu::ensure_pack(g, *options_.kernels);
        const bool compare_nar = npu() && env_on("STRIXFLOW_YUE2_NAR_COMPARE");
        const std::string m = std::string(kModel) + "model.";
        load_layers(arw_, false);
        arw_.embed = cpu_decoder::Embedding(g, m + "embed_tokens.weight", kD);
        arw_.d.vocab = arw_.embed.vocab;
        abc_head_ = q8_rows(pool_, g, std::string(kModel) + "lm_head.weight", 0, static_cast<size_t>(kAbcEnd) + 1, kD);
        sem_head_ = q8_rows(pool_, g, std::string(kModel) + "lm_head.weight", static_cast<size_t>(kMusicEnd), static_cast<size_t>(kCodecSize) + 1, kD);
        ar_ = std::make_unique<cpu_decoder::Decoder>(arw_, pool_);
        // the AR's token steps on the NPU where the library has a program of its shape (npu_lm_set.hpp), with the head of
        // the whole vocabulary for the score's tokens: it goes there once and is not kept here (the two heads above stay
        // for the prompts' last rows, the music tokens and a head that failed there). The prompts stay on the CPU. Not in
        // low memory mode: the NPU holds a second copy of the layers' weights.
        npu_head_ = false;
        if (!env_on("STRIXFLOW_YUE2_CPU") && !options_.low_memory && npu_lm::enabled()) {
            arw_.head = q8_rows(pool_, g, std::string(kModel) + "lm_head.weight", 0, arw_.embed.vocab, kD);
            npu_lm_ = npu_lm::attach_set(*ar_, pool_, true, "yue2", options_.device);
            // a check's steps compare the first tokens with it, and its sequence is the CPU path's: no head on the NPU
            if (!npu_lm::checking()) arw_.head = cpu_decoder::DLinear();
            npu_head_ = npu_lm_ && npu_lm_->has_head() && !npu_lm::checking();
        }
        if (npu()) nar_npu_ = std::make_unique<yue2npu::Nar>(g, options_.kernels, pack_, options_.device, pool_);
        if (!npu() || compare_nar) ensure_cpu_nar();
        // the NAR's input and output projections, the time MLP, the positions (read per song)
        vae2llm_ = g.floats(std::string(kModel) + "vae2llm.weight", kD * kLatent);
        vae2llm_b_ = g.floats(std::string(kModel) + "vae2llm.bias", kD);
        llm2vae_ = cpu_decoder::make_linear(pool_, g.floats(std::string(kModel) + "llm2vae.weight", kLatent * kD), kLatent, kD,
                                            g.floats(std::string(kModel) + "llm2vae.bias", kLatent));
        t0w_ = g.floats(std::string(kModel) + "time_embedder.mlp.0.weight", kD * 256);
        t0b_ = g.floats(std::string(kModel) + "time_embedder.mlp.0.bias", kD);
        t2w_ = g.floats(std::string(kModel) + "time_embedder.mlp.2.weight", kD * kD);
        t2b_ = g.floats(std::string(kModel) + "time_embedder.mlp.2.bias", kD);
        pos_ = cpu_decoder::Embedding(g, std::string(kModel) + "latent_pos_embed.pe", kD);
        if (timing())
            std::fprintf(stderr, "  timing yue2: AR %.2f GB, NAR %.2f GB, heads %.2f GB in %.2f s\n", arw_.bytes() / 1e9, narw_.bytes() / 1e9,
                         (abc_head_.bytes() + sem_head_.bytes()) / 1e9, since(t0));
    }

    void release() {
        npu_lm_.reset();
        ar_.reset();
        nar_.reset();
        nar_npu_.reset();
        arw_ = cpu_decoder::Weights();
        narw_ = cpu_decoder::Weights();
        abc_head_ = cpu_decoder::DLinear();
        sem_head_ = cpu_decoder::DLinear();
        llm2vae_ = cpu_decoder::DLinear();
        for (auto* v : {&vae2llm_, &vae2llm_b_, &t0w_, &t0b_, &t2w_, &t2b_}) std::vector<float>().swap(*v);
    }

    // The rows of ids through the AR into the cache; the logits of the last row through `head` (bf16-rounded, the
    // head's padding cut) into *logits
    void prefill(cpu_decoder::Decoder& dec, cpu_decoder::KvCache& c, const std::vector<int32_t>& ids, const cpu_decoder::DLinear* head,
                 std::vector<float>* logits) {
        if (c.cap == 0) c.init(28, 8, 128, ids.size() + 64);
        const size_t chunk = 512;
        std::vector<float> x;
        for (size_t at = 0; at < ids.size(); at += chunk) {
            const size_t n = std::min(chunk, ids.size() - at);
            x.resize(n * kD);
            dec.embed(ids.data() + at, n, x.data());
            dec.forward(c, x.data(), n, nullptr);
        }
        if (head) head_logits(x.data() + (x.size() / kD - 1) * kD, 1, *head, logits);
    }

    // rows of hidden states [n][2048] (overwritten) through the final norm and a head: logits [n][rows of the head
    // that are real], bf16-rounded
    void head_logits(float* x, size_t n, const cpu_decoder::DLinear& head, std::vector<float>* out) {
        const size_t ldx = kD + 32;
        cpu_text::avector<uint16_t> xb(n * ldx);
        for (size_t i = 0; i < n; ++i) {
            float* r = x + i * kD;
            cpu_text::rms_row(r, r, kD, arw_.norm.data(), 1e-6f);
            cpu_text::bf16_row(ar_->isa(), r, nullptr, 1.f, xb.data() + i * ldx, kD);
        }
        std::vector<float> y(n * head.out);
        cpu_decoder::gemm(pool_, ar_->isa(), n, {{xb.data(), ldx, &head, y.data(), head.out, false}});
        const size_t real = &head == &abc_head_ ? static_cast<size_t>(kAbcEnd) + 1 : static_cast<size_t>(kCodecSize) + 1;
        out->assign(n * real, 0.f);
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k < real; ++k) (*out)[i * real + k] = cpu_text::bf16_to_f32(cpu_text::to_bf16(y[i * head.out + k]));
    }

    // One token into a cache, its logits through `head`
    void step(cpu_decoder::KvCache& c, int32_t id, const cpu_decoder::DLinear& head, std::vector<float>* logits) {
        std::vector<float> x(kD);
        ar_->embed(&id, 1, x.data());
        ar_->forward(c, x.data(), 1, nullptr);
        if (!logits) return;
        if (&head == &abc_head_ && npu_head_logits(x.data(), logits)) return;
        head_logits(x.data(), 1, head, logits);
    }

    // The score's logits of a hidden row from the head on the NPU (the whole vocabulary's, of which they are the first
    // rows; bf16 as head_logits'); false when the head is not there, and from then on when it fails
    bool npu_head_logits(const float* x, std::vector<float>* out) {
        if (!npu_head_) return false;
        const size_t real = static_cast<size_t>(kAbcEnd) + 1;
        try {
            std::vector<uint16_t> xb(kD);
            for (size_t i = 0; i < kD; ++i) xb[i] = cpu_text::to_bf16(x[i]);
            all_logits_.resize(std::max(npu_lm_->shape().vocab, real));
            npu_lm_->run_head(xb.data(), all_logits_.data());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "StrixFlow: yue2: the head failed on the NPU (%s); it runs on the CPU from here\n", e.what());
            npu_head_ = false;
            return false;
        }
        out->assign(all_logits_.begin(), all_logits_.begin() + static_cast<std::ptrdiff_t>(real));
        return true;
    }

    // The score (routes full and melody) and the music tokens, audio.cpp's generate / generate_cfg; on return the
    // cache holds the whole sequence to </music> (the NAR's context)
    void generate_tokens(const Plan& p, uint64_t seed, cpu_decoder::KvCache& cache, Song& song, const Progress& progress, double& t_abc,
                         double& t_sem) {
        std::vector<float> logits;
        auto t = Clock::now();
        if (p.cot != Cot::Off) {
            prefill(*ar_, cache, p.prefix, &abc_head_, &logits);
            dump("yue2_abc_logits0.f32", logits);
            std::mt19937 rng(static_cast<uint32_t>(seed));
            const Sampling& s = abc_;
            bool stopped = false;
            for (int64_t i = 0; i < s.max_tokens; ++i) {
                if (progress && i % 8 == 0 && !progress("text", static_cast<int>(i), static_cast<int>(s.max_tokens))) throw Cancelled();
                penalize(logits, song.abc, s, abc_index);
                const bool may_stop = static_cast<int64_t>(song.abc.size()) >= s.min_tokens;
                const int32_t tok = sample_ranges(logits, {Range{0, kEod}, Range{may_stop ? kAbcEnd : 0, may_stop ? kAbcEnd + 1 : 0}}, s, rng);
                if (tok == kAbcEnd) {
                    stopped = true;
                    break;
                }
                song.abc.push_back(tok);
                if (static_cast<int64_t>(song.abc.size()) >= s.max_tokens) break;
                step(cache, tok, abc_head_, &logits);
            }
            if (!stopped && !song.abc.empty()) step(cache, song.abc.back(), abc_head_, nullptr);   // the last token, not fed
            step(cache, kAbcEnd, abc_head_, nullptr);
            step(cache, kMusicStart, sem_head_, &logits);
        } else {
            prefill(*ar_, cache, p.prefix, &sem_head_, &logits);
        }
        dump("yue2_sem_logits0.f32", logits);
        dump("yue2_abc_ids.json", song.abc);
        t_abc = since(t);
        t = Clock::now();
        dump("yue2_prefix.json", p.prefix);
        if (const char* dir = std::getenv("STRIXFLOW_YUE2_DUMP"); dir && *dir && !song.abc.empty())
            std::ofstream(std::string(dir) + "/yue2_abc.txt", std::ios::binary) << tok_.decode(song.abc);
        // the music tokens, with guidance a second sequence stepped beside (neg + g (pos - neg))
        const bool cfg = p.guidance != 1.0f;
        cpu_decoder::KvCache neg;
        std::vector<float> neg_logits;
        if (cfg) {
            std::vector<int32_t> ids{kEod};
            const std::vector<int32_t> instr = tok_.encode(instruction(p.cot));
            ids.insert(ids.end(), instr.begin(), instr.end());
            if (p.cot != Cot::Off) {
                ids.push_back(kAbcStart);
                ids.insert(ids.end(), song.abc.begin(), song.abc.end());
                ids.push_back(kAbcEnd);
            }
            ids.push_back(kMusicStart);
            prefill(*ar_, neg, ids, &sem_head_, &neg_logits);
        }
        std::mt19937 rng(static_cast<uint32_t>(seed));
        const Sampling& s = p.semantic;
        std::vector<int32_t> emitted;
        std::vector<float> mixed(logits.size());
        bool stopped = false;
        for (int64_t i = 0; i < s.max_tokens; ++i) {
            if (progress && i % 8 == 0 && !progress("step", static_cast<int>(i), static_cast<int>(s.max_tokens))) throw Cancelled();
            for (size_t k = 0; k < logits.size(); ++k) mixed[k] = cfg ? neg_logits[k] + (logits[k] - neg_logits[k]) * p.guidance : logits[k];
            penalize(mixed, emitted, s, semantic_index);
            const bool may_stop = static_cast<int64_t>(emitted.size()) >= s.min_tokens;
            const int32_t idx = sample_ranges(mixed, {Range{1, static_cast<int64_t>(mixed.size())}, Range{0, may_stop ? 1 : 0}}, s, rng);
            const int32_t tok = idx == 0 ? kMusicEnd : kCodecOffset + idx - 1;
            if (tok == kMusicEnd) {
                stopped = true;
                break;
            }
            emitted.push_back(tok);
            if (static_cast<int64_t>(emitted.size()) >= s.max_tokens) break;
            if (cfg) {
                std::vector<float> x(2 * kD);
                ar_->embed(&tok, 1, x.data());
                std::copy_n(x.begin(), kD, x.begin() + kD);
                ar_->forward_rows({&cache, &neg}, x.data());
                std::vector<float> both;
                head_logits(x.data(), 2, sem_head_, &both);
                logits.assign(both.begin(), both.begin() + static_cast<std::ptrdiff_t>(both.size() / 2));
                neg_logits.assign(both.begin() + static_cast<std::ptrdiff_t>(both.size() / 2), both.end());
            } else {
                step(cache, tok, sem_head_, &logits);
            }
        }
        if (!stopped && !emitted.empty()) step(cache, emitted.back(), sem_head_, nullptr);
        step(cache, kMusicEnd, sem_head_, nullptr);
        for (const int32_t tok : emitted) song.codes.push_back(tok - kCodecOffset);
        t_sem = since(t);
    }

    // The acoustic flow: `steps` midpoint steps from t = 1, the NAR's velocity over [the AR's context; its rows]
    std::vector<float> nar(cpu_decoder::KvCache& cache, const std::vector<int32_t>& codes, int steps, uint64_t seed, const Progress& progress) {
        const size_t F = codes.size(), R = F + 2, ar_len = cache.len;
        if (static_cast<int64_t>(ar_len + R) > context_) throw std::invalid_argument("YuE2's song is longer than its context");
        // the context's rows that the AR's steps made on the NPU, into the cache's arrays: the NAR reads them there
        cache.sync();
        std::vector<float> state(F * kLatent);
        {
            std::mt19937 rng(static_cast<uint32_t>(seed));
            std::normal_distribution<float> normal(0.0f, 1.0f);
            for (float& v : state) v = normal(rng);
        }
        if (const char* f = std::getenv("STRIXFLOW_YUE2_NOISE"); f && *f) {
            const std::string b = read_file(f);
            if (b.size() != state.size() * 4) throw std::runtime_error("yue2: the noise file is not [frames][64] float32");
            std::memcpy(state.data(), b.data(), b.size());
        }
        cache.reserve(ar_len + R);
        // the NPU's layers when a bucket of the kernel set holds the song, else the CPU's
        const bool on_npu = nar_npu_ && nar_npu_->fits(ar_len, R);
        const bool compare = on_npu && env_on("STRIXFLOW_YUE2_NAR_COMPARE");
        if (!on_npu || compare) ensure_cpu_nar();
        // the bucket's buffers are let go of after the song (or a cancel): its KV buffers are large
        struct Close {
            yue2npu::Nar* nar;
            ~Close() {
                if (nar) nar->end();
            }
        } close{on_npu ? nar_npu_.get() : nullptr};
        const double nar_s0 = nar_npu_ ? nar_npu_->npu_seconds() : 0.0;
        if (on_npu) nar_npu_->begin(cache, R);
        nar_on_npu_ = on_npu;
        nar_bucket_ = on_npu ? nar_npu_->bucket() : 0;
        nar_cmp_.clear();
        nar_vcmp_.clear();
        nar_cmp_worst_ = 1;
        size_t evals = 0;
        if (const char* dir = std::getenv("STRIXFLOW_YUE2_DUMP"); dir && *dir && env_on("STRIXFLOW_YUE2_DUMP_CONTEXT")) {
            // the context: per layer its keys then its values, [kv heads][rows][128] bf16
            if (FILE* f = std::fopen((std::string(dir) + "/yue2_nar_ctx.bin").c_str(), "wb")) {
                for (size_t l = 0; l < cache.k.size(); ++l)
                    for (const auto* set : {&cache.k, &cache.v})
                        for (size_t h = 0; h < cache.heads; ++h)
                            std::fwrite((*set)[l].data() + h * cache.cap * cache.hd, 2, ar_len * cache.hd, f);
                std::fclose(f);
            }
        }
        // the positions' rows and the velocity of a state at raw time t
        std::vector<float> pos(R * kD);
        for (size_t r = 0; r < R; ++r) pos_.row(static_cast<int32_t>(r), pos.data() + r * kD);
        const auto velocity = [&](const std::vector<float>& s, float raw_t) {
            // the time embedding: features [cos(t f), sin(t f)] of t = sigmoid(raw) (shift 1), MLP with SiLU
            const float t = 1.0f / (1.0f + std::exp(-raw_t));
            float feat[256];
            for (int i = 0; i < 128; ++i) {
                const float freq = std::exp(-std::log(10000.0f) * static_cast<float>(i) / 128.0f), v = t * freq;
                feat[i] = std::cos(v);
                feat[128 + i] = std::sin(v);
            }
            std::vector<float> h(kD), te(kD);
            pool_.run(kD / 64, [&](size_t b) {
                for (size_t o = b * 64; o < b * 64 + 64; ++o) {
                    float acc = 0.f;
                    const float* w = t0w_.data() + o * 256;
                    for (size_t i = 0; i < 256; ++i) acc += w[i] * feat[i];
                    acc += t0b_[o];
                    h[o] = acc / (1.0f + std::exp(-acc));
                }
            });
            pool_.run(kD / 64, [&](size_t b) {
                for (size_t o = b * 64; o < b * 64 + 64; ++o) {
                    float acc = 0.f;
                    const float* w = t2w_.data() + o * kD;
                    for (size_t i = 0; i < kD; ++i) acc += w[i] * h[i];
                    te[o] = acc + t2b_[o];
                }
            });
            // the rows: vae2llm(state) (zero rows around it) + time + position
            std::vector<float> x(R * kD);
            pool_.run(R, [&](size_t r) {
                float* xr = x.data() + r * kD;
                const float* lat = r >= 1 && r <= F ? s.data() + (r - 1) * kLatent : nullptr;
                for (size_t o = 0; o < kD; ++o) {
                    float acc = vae2llm_b_[o];
                    if (lat) {
                        const float* w = vae2llm_.data() + o * kLatent;
                        float sum = 0.f;
                        for (size_t i = 0; i < kLatent; ++i) sum += w[i] * lat[i];
                        acc += sum;
                    }
                    xr[o] = (acc + te[o]) + pos[r * kD + o];
                }
            });
            if (evals == 0) dump("yue2_nar_x0.f32", x);
            // the layers and model.norm: the NPU's (its Zn rows are normed), or the CPU's
            std::vector<float> cpu_x;
            if (on_npu && nar_ && compare) cpu_x = x;
            if (on_npu) {
                std::vector<float> h(R * kD);
                nar_npu_->run(x.data(), h.data());
                x.swap(h);
            }
            const auto cpu_layers = [&](std::vector<float>& rows) {
                cache.len = ar_len;
                nar_->forward(cache, rows.data(), R, nullptr);
                cache.len = ar_len;
                pool_.run(R, [&](size_t i) {
                    float* r = rows.data() + i * kD;
                    cpu_text::rms_row(r, r, kD, narw_.norm.data(), 1e-6f);
                });
            };
            if (!on_npu) cpu_layers(x);
            if (!cpu_x.empty()) {
                // STRIXFLOW_YUE2_NAR_COMPARE: the CPU's layers on the same rows, the frames' hidden states compared
                cpu_layers(cpu_x);
                double ab = 0, aa = 0, bb = 0, worst = 1;
                for (size_t r = 1; r <= F; ++r) {
                    double rab = 0, raa = 0, rbb = 0;
                    for (size_t e = 0; e < kD; ++e) {
                        const double a = x[r * kD + e], b = cpu_x[r * kD + e];
                        rab += a * b, raa += a * a, rbb += b * b;
                    }
                    ab += rab, aa += raa, bb += rbb;
                    worst = std::min(worst, rab / std::sqrt(raa * rbb));
                }
                nar_cmp_.push_back(ab / std::sqrt(aa * bb));
                nar_cmp_worst_ = std::min(nar_cmp_worst_, worst);
            }
            if (evals == 0) {
                std::vector<float> h0(x.begin() + kD, x.begin() + (F + 1) * kD);
                dump("yue2_nar_h0.f32", h0);
            }
            ++evals;
            // llm2vae, the rows of the latents
            const size_t ldx = kD + 32;
            cpu_text::avector<uint16_t> xb(F * ldx);
            pool_.run(F, [&](size_t i) {
                cpu_text::bf16_row(ar_->isa(), x.data() + (i + 1) * kD, nullptr, 1.f, xb.data() + i * ldx, kD);
            });
            std::vector<float> out(F * llm2vae_.out);
            cpu_decoder::gemm(pool_, ar_->isa(), F, {{xb.data(), ldx, &llm2vae_, out.data(), llm2vae_.out, false}});
            if (!cpu_x.empty()) {
                // the velocities of the CPU's hidden states too
                pool_.run(F, [&](size_t i) {
                    cpu_text::bf16_row(ar_->isa(), cpu_x.data() + (i + 1) * kD, nullptr, 1.f, xb.data() + i * ldx, kD);
                });
                std::vector<float> ref(F * llm2vae_.out);
                cpu_decoder::gemm(pool_, ar_->isa(), F, {{xb.data(), ldx, &llm2vae_, ref.data(), llm2vae_.out, false}});
                double ab = 0, aa = 0, bb = 0;
                for (size_t i = 0; i < F; ++i)
                    for (size_t e = 0; e < kLatent; ++e) {
                        const double a = out[i * llm2vae_.out + e], b = ref[i * llm2vae_.out + e];
                        ab += a * b, aa += a * a, bb += b * b;
                    }
                nar_vcmp_.push_back(ab / std::sqrt(aa * bb));
            }
            if (evals == 1) {
                std::vector<float> v0(F * kLatent);
                for (size_t i = 0; i < F; ++i)
                    for (size_t e = 0; e < kLatent; ++e) v0[i * kLatent + e] = out[i * llm2vae_.out + e];
                dump("yue2_nar_v0.f32", v0);
            }
            return out;
        };
        const float dt = 1.0f / static_cast<float>(steps);
        const auto logit = [](float t) {
            const float safe = std::min(std::max(t, 1.0e-7f), 1.0f - 1.0e-7f);
            return std::min(std::max(std::log(safe / (1.0f - safe)), -20.0f), 20.0f);
        };
        std::vector<float> mid(state.size());
        for (int k = 0; k < steps; ++k) {
            if (progress && !progress("step", k, steps)) throw Cancelled();
            const float t = 1.0f - static_cast<float>(k) * dt;
            const std::vector<float> v1 = velocity(state, logit(t));
            for (size_t i = 0; i < state.size(); ++i) mid[i] = state[i] - v1[i] * (dt / 2.0f);
            const std::vector<float> v2 = velocity(mid, logit(t - dt / 2.0f));
            for (size_t i = 0; i < state.size(); ++i) state[i] -= v2[i] * dt;
        }
        nar_npu_s_ = nar_npu_ ? nar_npu_->npu_seconds() - nar_s0 : 0.0;
        if (!nar_cmp_.empty()) {
            std::string s, v;
            for (const double c : nar_cmp_) s += " " + std::to_string(c).substr(0, 8);
            for (const double c : nar_vcmp_) v += " " + std::to_string(c).substr(0, 8);
            std::fprintf(stderr, "  yue2 NAR compare (NPU against the CPU on the same rows), per evaluation, hidden cosine:%s; worst frame %.6f\n"
                                 "  yue2 NAR compare, velocity cosine:%s\n", s.c_str(), nar_cmp_worst_, v.c_str());
        }
        dump("yue2_latents.f32", state);
        return state;
    }

    // The VAE in tiles of 1024 latent frames with 16 of halo a side: stereo [samples][2]
    std::vector<float> decode(const std::vector<float>& latents, size_t frames, const Progress& progress) {
        Vae vae(pool_, vae_file(), vae_config_);
        const size_t core = static_cast<size_t>(vae_config_.value("decode_core_frames", 1024)), halo = static_cast<size_t>(vae_config_.value("decode_halo_frames", 16));
        const size_t ratio = 1920, total = frames * ratio - 64;
        if (frames <= core) {
            if (progress && !progress("decode", 0, 1)) throw Cancelled();
            return vae.decode(latents.data(), frames);
        }
        std::vector<float> audio(total * 2, 0.f);
        const size_t tiles = (frames + core - 1) / core;
        for (size_t start = 0, k = 0; start < frames; start += core, ++k) {
            if (progress && !progress("decode", static_cast<int>(k), static_cast<int>(tiles))) throw Cancelled();
            const size_t end = std::min(frames, start + core), left = start >= halo ? start - halo : 0, right = std::min(frames, end + halo);
            const std::vector<float> tile = vae.decode(latents.data() + left * kLatent, right - left);
            const size_t out0 = start * ratio, out1 = std::min(end * ratio, total), crop = (start - left) * ratio;
            if (crop + (out1 - out0) > tile.size() / 2) throw std::runtime_error("yue2: a VAE tile did not cover its core");
            std::copy_n(tile.begin() + static_cast<std::ptrdiff_t>(crop * 2), (out1 - out0) * 2, audio.begin() + static_cast<std::ptrdiff_t>(out0 * 2));
        }
        return audio;
    }

    const gguf::File& vae_file() {
        if (!vae_) vae_ = std::make_unique<gguf::File>(vae_file_);
        return *vae_;
    }

    template <class T>
    static void dump(const char* name, const std::vector<T>& v) {
        const char* dir = std::getenv("STRIXFLOW_YUE2_DUMP");
        if (!dir || !*dir) return;
        const std::string path = std::string(dir) + "/" + name;
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            if (std::is_same<T, int32_t>::value && std::strstr(name, ".json")) {
                std::string s = "[";
                for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(static_cast<long long>(v[i]));
                s += "]";
                std::fwrite(s.data(), 1, s.size(), f);
            } else {
                std::fwrite(v.data(), sizeof(T), v.size(), f);
            }
            std::fclose(f);
        }
    }

    std::shared_ptr<const gguf::File> g_;
    Options options_;
    Pool pool_;
    Info info_;
    Tokenizer tok_;
    fs::path vae_file_;
    std::unique_ptr<gguf::File> vae_;
    json vae_config_ = json::object();
    Sampling abc_{0.7f, 0.9f, 1.005f, 30, 100, 32, 4096};
    Sampling semantic_;
    int64_t context_ = kContext;
    cpu_decoder::Weights arw_, narw_;
    cpu_decoder::DLinear abc_head_, sem_head_, llm2vae_;
    std::unique_ptr<cpu_decoder::Decoder> ar_, nar_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the AR's token steps on the NPU (null: they run on the CPU)
    bool npu_head_ = false;                       // the score's head runs there too
    std::vector<float> all_logits_;
    // the NPU's parts: the packed weights, the NAR's runner (music_yue2_npu.hpp)
    yue2npu::Pack pack_;
    std::unique_ptr<yue2npu::Nar> nar_npu_;
    bool nar_on_npu_ = false;
    int nar_bucket_ = 0;
    double nar_npu_s_ = 0;
    // the comparison of STRIXFLOW_YUE2_NAR_COMPARE
    std::vector<double> nar_cmp_, nar_vcmp_;
    double nar_cmp_worst_ = 1;
    std::vector<float> vae2llm_, vae2llm_b_, t0w_, t0b_, t2w_, t2b_;
    cpu_decoder::Embedding pos_;
};

}  // namespace

bool is_yue2(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* t : {"model_weights/model.embed_tokens.weight", "model_weights/lm_head.weight", "model_weights/model.layers.0.nar_self_attn.q_proj.weight",
                          "model_weights/vae2llm.weight", "model_weights/llm2vae.weight", "model_weights/latent_pos_embed.pe"})
        if (!g.has_tensor(t)) return no(std::string("it is YuE2's VAE or another part, not its model (it has no ") + t + ")");
    const gguf::Tensor& head = g.tensor("model_weights/lm_head.weight");
    if (head.type != gguf::kQ8_0 && head.type != gguf::kQ4_0)
        return no("YuE2's model runs from its Q8_0 or Q4_0 file (yue2-3b-q8_0.gguf, yue2-3b-q4_0.gguf), not " + head.type_name);
    if (head.shape.size() != 2 || head.shape[0] != 184704 || head.shape[1] != static_cast<int64_t>(kD)) return no("its head is not YuE2 3B's");
    return true;
}

std::unique_ptr<Generator> make_yue2(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, Options options) {
    return std::make_unique<Yue2>(std::move(g), make_tokenizer, options);
}

}  // namespace open_diffusion::music

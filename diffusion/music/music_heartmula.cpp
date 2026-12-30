// HeartMuLa 3B (HeartMuLa's HeartMuLa-oss-3B and HeartCodec-oss, Apache 2.0; audio.cpp's heartmula family) from
// audio.cpp's GGUF: a song from music tags and lyrics, stereo at 48 kHz. On the NPU: the backbone's frame steps
// (npu_lm_set.hpp) and the codec's flow blocks (music_heartmula_npu.hpp; without its kernel set or an NPU, or with
// STRIXFLOW_HEARTMULA_CPU=1, here); the rest on the CPU. A port of audio.cpp's heartmula model (tokenizer_text.cpp,
// generator.cpp, mula.cpp, session.cpp) and its HeartCodec runtime (framework/codecs/heartcodec_runtime.cpp), with its
// rules and constants:
//
//   prompt    the tags lowercased and wrapped in <tag>...</tag>, the lyrics lowercased, each in the Llama 3 tokenizer of
//             the GGUF's tokenizer.json with <|begin_of_text|> before and <|end_of_text|> after; the rows are the tags,
//             one row for the MuQ embedding (muq_linear of a zero reference: its bias), the lyrics. With guidance other
//             than 1 a second, unconditional row of the batch: every prompt row the learned unconditional embedding
//   backbone  Llama 3.2 3B (28 layers at 3072, 24 / 8 heads of 128, RoPE 500000 over adjacent pairs with Llama 3's
//             frequency scaling (factor 32, 8192 positions)), its Q8_0 weights kept 8-bit (cpu_decoder.hpp); a step's
//             row is the sum of the last frame's 8 codes' embeddings (code + 8197 k); its final-normed row gives
//             codebook 0's 8197 logits (codebook0_head) and is the local decoder's first row
//   decoder   Llama 300M (3 layers at 3072, 8 / 4 heads of 384) over [backbone row, codebook 0's embedding] after a
//             projection, then one row a codebook: codebook k + 1's logits are its final-normed row times audio_head[k]
//   sampling  classifier-free guidance on the logits (uncond + g (cond - uncond)), top-k 50 at temperature 1, the draw
//             torch's on a CUDA device: argmax of p / Exp(1), the exponential values from Philox 4x32-10 at the
//             TensorIterator layout of audio.cpp's default policy (one multiprocessor of 256 threads), one call a code;
//             a frame with a code >= 8193 (end of audio) ends the song; at most duration x 12.5 + 1 frames
//   codec     HeartCodec's flow matching in chunks of 29.76 s (372 frames of codes, 744 latent frames; hops of 320
//             frames of codes, so 52 frames overlap and are carried in context into the next chunk): the 8 codebooks'
//             embeddings summed, projected and repeated to 25 Hz; Euler over 10 steps (codec guidance 1.25 with the
//             condition zeroed for the unconditional pass) of a transformer of 24 blocks at 1536 and 6 at 3072 (AdaLN
//             single, RMSNorm, RoPE 10000, SwiGLU), starting from torch's CUDA randn (the same Philox stream, offset
//             past the language model's draws); the latents [744][256] are two streams of 128, each through the
//             scalar decoder (round(9 x) / 9, convs of kernel 5, five causal blocks of a transposed conv and five
//             residual units with PReLU, sample repeat x2, two causal convs) to 48 kHz; the chunks are cross-faded
//             over their overlap and the song is cut to its frames' length (3840 samples a frame)
//
// Not ported: audio.cpp's infinite mode (lyrics in chunks; our request has no such option) and a MuQ reference (audio.cpp
// always feeds zeros). Guidance below 1 runs as 1 (audio.cpp samples two unrelated rows then).
#include "music.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "music_heartmula_npu.hpp"
#include "npu_lm_set.hpp"
#include "oobleck.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwctype>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::music {

namespace {

using Clock = std::chrono::steady_clock;
using cpu_decoder::DLinear;
using cpu_text::avector;
using cpu_text::Pool;

constexpr const char* kMula = "mula_weights/";
constexpr const char* kCodec = "codec_weights/";
constexpr float kDefaultSeconds = 120.f, kMaxSeconds = 600.f, kDefaultGuidance = 1.5f, kCodecGuidance = 1.25f;
constexpr float kChunkSeconds = 29.76f, kTemperature = 1.f;
constexpr int kDefaultSteps = 10, kMaxSteps = 100;
constexpr int64_t kTopK = 50, kMaxSeq = 8192;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

bool timing() { return env_on("STRIXFLOW_TIMING"); }

std::string dump_dir() {
    const char* v = std::getenv("STRIXFLOW_HEARTMULA_DUMP");
    return v && *v ? std::string(v) : std::string();
}

template <class T>
void dump(const std::string& name, const T* p, size_t n) {
    const std::string dir = dump_dir();
    if (dir.empty()) return;
    if (FILE* f = std::fopen((dir + "/" + name).c_str(), "wb")) {
        std::fwrite(p, sizeof(T), n, f);
        std::fclose(f);
    }
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

// ---------------------------------------------------------------------------------------------------- text

// UTF-8 to code points and back; invalid bytes are kept as they are (Latin-1).
std::vector<uint32_t> code_points(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) {
            out.push_back(c);
            ++i;
            continue;
        }
        uint32_t cp = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
        bool ok = true;
        for (int k = 1; k < n; ++k) {
            const auto d = static_cast<unsigned char>(s[i + k]);
            if ((d >> 6) != 2) ok = false;
            cp = (cp << 6) | (d & 0x3F);
        }
        if (!ok) {
            out.push_back(c);
            ++i;
            continue;
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

void append_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) {
        s += static_cast<char>(cp);
    } else if (cp < 0x800) {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += static_cast<char>(0xE0 | (cp >> 12));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        s += static_cast<char>(0xF0 | (cp >> 18));
        s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// audio.cpp's unicode_lowercase (llama.cpp's unicode_tolower per code point; towlower for the BMP here)
std::string lowercase(const std::string& s) {
    std::string out;
    for (uint32_t cp : code_points(s)) {
        if (cp < 0x10000) cp = static_cast<uint32_t>(std::towlower(static_cast<wint_t>(cp)));
        append_utf8(out, cp);
    }
    return out;
}

bool blank(const std::string& s) {
    for (const char c : s)
        if (!std::isspace(static_cast<unsigned char>(c))) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------------- torch's CUDA RNG

// audio.cpp's torch_random.cpp: Philox 4x32-10 and the TensorIterator layout of its default policy (one
// multiprocessor, 256 threads a multiprocessor: one block of 256, unroll 4)
struct P4 {
    uint32_t x, y, z, w;
};

P4 philox(P4 c, uint64_t seed) {
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c.x, p1 = static_cast<uint64_t>(0xCD9E8D57u) * c.z;
        c = P4{static_cast<uint32_t>(p1 >> 32) ^ c.y ^ k0, static_cast<uint32_t>(p1), static_cast<uint32_t>(p0 >> 32) ^ c.w ^ k1,
               static_cast<uint32_t>(p0)};
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}

constexpr uint64_t kStride = 256, kUnroll = 4;
constexpr float kInv32 = 2.3283064365386963e-10F, kInv32TwoPi = 1.4629180792671596e-09F;

uint64_t offset_blocks(uint64_t total) { return (total - 1) / (kStride * kUnroll) + 1; }

P4 philox_at(uint64_t seed, uint64_t offset, uint64_t sequence) {
    return philox(P4{static_cast<uint32_t>(offset), static_cast<uint32_t>(offset >> 32), static_cast<uint32_t>(sequence),
                     static_cast<uint32_t>(sequence >> 32)},
                  seed);
}

// torch_cuda_tensor_iterator_exponential_element: element i of an exponential_() of `total` values, the call'th call
float exponential(uint64_t seed, uint64_t total, uint64_t i, uint64_t call) {
    const uint64_t chunk = i / kStride, loop = chunk / kUnroll, sequence = i % kStride;
    const P4 r = philox_at(seed, call * offset_blocks(total) + loop, sequence);
    const int comp = static_cast<int>(chunk % kUnroll);
    const uint32_t v = comp == 0 ? r.x : comp == 1 ? r.y : comp == 2 ? r.z : r.w;
    const float u = static_cast<float>(v) * kInv32 + (kInv32 * 0.5F);
    return -std::log(u);
}

void box_muller(uint32_t a, uint32_t b, float& n0, float& n1) {
    const float radius_input = static_cast<float>(a) * kInv32 + (kInv32 * 0.5F);
    const float angle = static_cast<float>(b) * kInv32TwoPi + (kInv32TwoPi * 0.5F);
    const float radius = std::sqrt(-2.0F * std::log(radius_input));
    n0 = radius * std::sin(angle);
    n1 = radius * std::cos(angle);
}

// generate_torch_cuda_tensor_iterator_randn (float precision)
std::vector<float> randn(size_t count, uint64_t seed, uint64_t offset) {
    std::vector<float> out(count);
    const uint64_t total = count, loops = (total + kStride * kUnroll - 1) / (kStride * kUnroll);
    for (uint64_t seq = 0; seq < kStride; ++seq)
        for (uint64_t loop = 0; loop < loops; ++loop) {
            const uint64_t first = loop * kUnroll * kStride + seq;
            if (first >= total) continue;
            const P4 r = philox_at(seed, offset + loop, seq);
            float n[4];
            box_muller(r.x, r.y, n[0], n[1]);
            box_muller(r.z, r.w, n[2], n[3]);
            for (int k = 0; k < 4; ++k)
                if (first + k * kStride < total) out[static_cast<size_t>(first + k * kStride)] = n[k];
        }
    return out;
}

// generator.cpp's sample_topk_row: scores / temperature, those under the k-th largest to -inf, the probabilities in
// double, the index of the largest p / Exp(1)
int32_t sample_topk(const float* logits, int64_t V, int64_t k, float temperature, uint64_t seed, uint64_t call,
                    std::vector<float>& scores, std::vector<float>& sorted) {
    scores.resize(static_cast<size_t>(V));
    for (int64_t i = 0; i < V; ++i) scores[static_cast<size_t>(i)] = logits[i] / temperature;
    if (k < V) {
        sorted = scores;
        auto nth = sorted.begin() + static_cast<std::ptrdiff_t>(k - 1);
        std::nth_element(sorted.begin(), nth, sorted.end(), std::greater<float>());
        const float threshold = *nth;
        for (float& s : scores)
            if (s < threshold) s = -std::numeric_limits<float>::infinity();
    }
    float mx = -std::numeric_limits<float>::infinity();
    for (const float s : scores)
        if (std::isfinite(s)) mx = std::max(mx, s);
    if (!std::isfinite(mx)) throw std::runtime_error("heartmula: the sampler kept no finite logits");
    double total = 0.0;
    for (const float s : scores)
        if (std::isfinite(s)) total += std::exp(static_cast<double>(s - mx));
    double best_rank = -std::numeric_limits<double>::infinity();
    int32_t best = -1;
    for (int64_t i = 0; i < V; ++i) {
        const float s = scores[static_cast<size_t>(i)];
        if (!std::isfinite(s)) continue;
        const double prob = std::exp(static_cast<double>(s - mx)) / total;
        const double rank = prob / static_cast<double>(exponential(seed, static_cast<uint64_t>(V), static_cast<uint64_t>(i), call));
        if (rank > best_rank) {
            best_rank = rank;
            best = static_cast<int32_t>(i);
        }
    }
    if (best < 0) throw std::runtime_error("heartmula: the sampler selected no token");
    return best;
}

// Llama 3's scaled RoPE frequencies (mula.cpp llama3_scaled_rope_factors, then ggml's theta / factor)
std::vector<float> llama3_inv(size_t head_dim, float base, float factor) {
    const float low = 8192.0F / 1.0F, high = 8192.0F / 4.0F, pi = 3.14159265358979323846F;
    std::vector<float> inv;
    for (size_t index = 0; index < head_dim; index += 2) {
        const float freq = std::pow(base, -static_cast<float>(index) / static_cast<float>(head_dim));
        const float wavelen = 2.0F * pi / freq;
        float scaled = freq;
        if (wavelen > low) {
            scaled = freq / factor;
        } else if (wavelen >= high) {
            const float smooth = (8192.0F / wavelen - 1.0F) / (4.0F - 1.0F);
            scaled = (1.0F - smooth) * freq / factor + smooth * freq;
        }
        const float ff = freq / scaled;
        inv.push_back(static_cast<float>(std::pow(static_cast<double>(base), -static_cast<double>(index) / static_cast<double>(head_dim))) / ff);
    }
    return inv;
}

// Adjacent-pair RoPE (ggml's NORMAL) of one head of n values at an angle a position: (2i, 2i + 1)
void rope_pairs(float* v, size_t n, float pos, const std::vector<float>& inv) {
    for (size_t i = 0; i < n / 2; ++i) {
        const double a = static_cast<double>(pos * inv[i]);
        const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
        const float x0 = v[2 * i], x1 = v[2 * i + 1];
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x1 * c + x0 * s;
    }
}

// ---------------------------------------------------------------------------------------------------- weights

std::vector<float> floats(const gguf::File& g, const std::string& name, size_t n) { return g.floats(name, n); }

// A [out, in] Linear of floats whose rows past `rows` are zero (a head padded to a multiple of 16)
DLinear padded_linear(Pool& pool, std::vector<float> w, size_t rows, size_t in) {
    const size_t out = (rows + 15) / 16 * 16;
    w.resize(out * in, 0.f);
    return cpu_decoder::make_linear(pool, w, out, in);
}

// The weight-normed tensor g v / ||v|| (the norm over all but dim 0: per row of dim 0), audio.cpp's
// effective_weight_norm_dim0
std::vector<float> weight_norm(const gguf::File& g, const std::string& prefix, size_t rows, size_t inner) {
    const std::vector<float> gs = g.floats(prefix + ".parametrizations.weight.original0", rows);
    std::vector<float> v = g.floats(prefix + ".parametrizations.weight.original1", rows * inner);
    for (size_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (size_t i = 0; i < inner; ++i) sum += static_cast<double>(v[r * inner + i]) * v[r * inner + i];
        const double norm = std::sqrt(sum);
        if (norm == 0.0) throw std::runtime_error("heartmula: a weight-normed tensor has zero norm: " + prefix);
        const float scale = static_cast<float>(static_cast<double>(gs[r]) / norm);
        for (size_t i = 0; i < inner; ++i) v[r * inner + i] *= scale;
    }
    return v;
}

// A conv W [out][cin][taps] (PyTorch's layout) as oobleck's "conv64" in fp32: [out / 64][taps cin][64], tap j's inputs at
// j cin. tap(j): the kernel index of tap j.
template <class Tap>
avector<float> pack_conv64(const std::vector<float>& W, size_t out, size_t cin, size_t kernel, size_t taps, Tap tap) {
    avector<float> p(out * taps * cin);
    for (size_t o = 0; o < out; ++o)
        for (size_t j = 0; j < taps; ++j)
            for (size_t c = 0; c < cin; ++c) p[((o / 64) * taps * cin + j * cin + c) * 64 + o % 64] = W[(o * cin + c) * kernel + tap(j)];
    return p;
}

// ---------------------------------------------------------------------------------------------------- the local decoder

// HeartMuLa's decoder (llama-300M): a Llama 3 stack whose heads (384) are too wide for cpu_decoder's attention, over a
// few rows: its own small attention over an fp32 cache.
struct LocalLayer {
    std::vector<float> in_norm, post_norm;
    DLinear qkv, o, gate_up, down;
};

struct LocalCache {
    std::vector<std::vector<float>> k, v;     // [layer][pos][kvd]
};

class LocalDecoder {
public:
    static constexpr size_t D = 3072, F = 8192, H = 8, KV = 4, HD = 384, L = 3;

    LocalDecoder(Pool& pool, const gguf::File& g) : pool_(pool), isa_(cpu_text::best_isa()) {
        const std::string p = std::string(kMula) + "decoder.layers.";
        proj_ = cpu_decoder::make_linear(pool, g, {{std::string(kMula) + "projection.weight", D}}, D, true);
        layers_.resize(L);
        for (size_t l = 0; l < L; ++l) {
            const std::string q = p + std::to_string(l) + ".";
            LocalLayer& y = layers_[l];
            y.in_norm = floats(g, q + "sa_norm.scale", D);
            y.post_norm = floats(g, q + "mlp_norm.scale", D);
            y.qkv = cpu_decoder::make_linear(pool, g, {{q + "attn.q_proj.weight", H * HD}, {q + "attn.k_proj.weight", KV * HD}, {q + "attn.v_proj.weight", KV * HD}}, D, true);
            y.o = cpu_decoder::make_linear(pool, g, {{q + "attn.output_proj.weight", D}}, H * HD, true);
            y.gate_up = cpu_decoder::make_linear(pool, g, {{q + "mlp.w1.weight", F}, {q + "mlp.w3.weight", F}}, D, true);
            y.down = cpu_decoder::make_linear(pool, g, {{q + "mlp.w2.weight", D}}, F, true);
        }
        norm_ = floats(g, std::string(kMula) + "decoder.norm.scale", D);
        inv_ = llama3_inv(HD, 500000.0F, 32.0F);
        // audio_head [7][3072][8197]: codebook k's head is its slice transposed
        const gguf::Tensor& t = g.tensor(std::string(kMula) + "audio_head");
        if (t.shape.size() != 3 || t.shape[1] != static_cast<int64_t>(D)) throw std::runtime_error("heartmula: audio_head is not [7, 3072, V]");
        books_ = static_cast<size_t>(t.shape[0]);
        V_ = static_cast<size_t>(t.shape[2]);
        if (t.type != gguf::kF32) throw std::runtime_error("heartmula: audio_head is not F32");
        const float* a = reinterpret_cast<const float*>(g.data(t));
        for (size_t k = 0; k < books_; ++k) {
            std::vector<float> w(V_ * D);
            pool.run(V_ / 64 + 1, [&](size_t blk) {
                for (size_t o = blk * 64; o < std::min(V_, blk * 64 + 64); ++o)
                    for (size_t i = 0; i < D; ++i) w[o * D + i] = a[(k * D + i) * V_ + o];
            });
            heads_.push_back(padded_linear(pool, std::move(w), V_, D));
        }
    }

    size_t vocab() const { return V_; }
    size_t head_out() const { return heads_.empty() ? 0 : heads_[0].out; }
    size_t bytes() const {
        size_t n = proj_.bytes();
        for (const auto& y : layers_) n += y.qkv.bytes() + y.o.bytes() + y.gate_up.bytes() + y.down.bytes();
        for (const auto& h : heads_) n += h.bytes();
        return n;
    }

    // B rows in (backbone space [B][3072]) at position pos of each batch row's cache: their final-normed rows into
    // hidden [B][3072]
    void step(size_t B, const float* in, size_t pos, std::vector<LocalCache>& caches, float* hidden) {
        using namespace cpu_text;
        const size_t qkvd = (H + 2 * KV) * HD, ldx = F + 32;
        xb_.resize(B * ldx);
        x_.resize(B * D);
        qkv_.resize(B * qkvd);
        core_.resize(B * H * HD);
        gu_.resize(B * 2 * F);
        for (size_t b = 0; b < B; ++b) bf16_row(isa_, in + b * D, nullptr, 1.f, xb_.data() + b * ldx, D);
        cpu_decoder::gemm(pool_, isa_, B, {{xb_.data(), ldx, &proj_, x_.data(), D, false}});
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(HD)));
        for (size_t l = 0; l < L; ++l) {
            const LocalLayer& y = layers_[l];
            for (size_t b = 0; b < B; ++b) bf16_row(isa_, x_.data() + b * D, y.in_norm.data(), rms_scale(x_.data() + b * D, D, 1e-5f), xb_.data() + b * ldx, D);
            cpu_decoder::gemm(pool_, isa_, B, {{xb_.data(), ldx, &y.qkv, qkv_.data(), qkvd, false}});
            for (size_t b = 0; b < B; ++b) {
                float* row = qkv_.data() + b * qkvd;
                for (size_t h = 0; h < H + KV; ++h) rope_pairs(row + h * HD, HD, static_cast<float>(pos), inv_);
                LocalCache& c = caches[b];
                if (c.k.size() != L) c.k.assign(L, {}), c.v.assign(L, {});
                c.k[l].resize((pos + 1) * KV * HD);
                c.v[l].resize((pos + 1) * KV * HD);
                std::memcpy(c.k[l].data() + pos * KV * HD, row + H * HD, KV * HD * sizeof(float));
                std::memcpy(c.v[l].data() + pos * KV * HD, row + (H + KV) * HD, KV * HD * sizeof(float));
                // attention over positions 0..pos
                for (size_t h = 0; h < H; ++h) {
                    const size_t g = h / (H / KV);
                    const float* q = row + h * HD;
                    std::vector<float> s(pos + 1);
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t j = 0; j <= pos; ++j) {
                        const float* kj = c.k[l].data() + (j * KV + g) * HD;
                        float acc = 0.f;
                        for (size_t e = 0; e < HD; ++e) acc += q[e] * kj[e];
                        s[j] = acc * scale;
                        mx = std::max(mx, s[j]);
                    }
                    double sum = 0;
                    for (size_t j = 0; j <= pos; ++j) sum += s[j] = std::exp(s[j] - mx);
                    float* o = core_.data() + b * H * HD + h * HD;
                    std::fill(o, o + HD, 0.f);
                    for (size_t j = 0; j <= pos; ++j) {
                        const float p = static_cast<float>(s[j] / sum);
                        const float* vj = c.v[l].data() + (j * KV + g) * HD;
                        for (size_t e = 0; e < HD; ++e) o[e] += p * vj[e];
                    }
                }
            }
            for (size_t b = 0; b < B; ++b) bf16_row(isa_, core_.data() + b * H * HD, nullptr, 1.f, xb_.data() + b * ldx, H * HD);
            cpu_decoder::gemm(pool_, isa_, B, {{xb_.data(), ldx, &y.o, x_.data(), D, true}});
            for (size_t b = 0; b < B; ++b) bf16_row(isa_, x_.data() + b * D, y.post_norm.data(), rms_scale(x_.data() + b * D, D, 1e-5f), xb_.data() + b * ldx, D);
            cpu_decoder::gemm(pool_, isa_, B, {{xb_.data(), ldx, &y.gate_up, gu_.data(), 2 * F, false}});
            for (size_t b = 0; b < B; ++b) {
                float* gg = gu_.data() + b * 2 * F;
                sigmoid_row(isa_, gg, F, true);
                bf16_row(isa_, gg, gg + F, 1.f, xb_.data() + b * ldx, F);
            }
            cpu_decoder::gemm(pool_, isa_, B, {{xb_.data(), ldx, &y.down, x_.data(), D, true}});
        }
        for (size_t b = 0; b < B; ++b) rms_row(x_.data() + b * D, hidden + b * D, D, norm_.data(), 1e-5f);
    }

    // The logits [B][head_out()] of codebook k + 1 from the decoder's final-normed rows
    void logits(size_t B, const float* hidden, size_t k, float* out) {
        const size_t ldx = D + 32;
        xb_.resize(std::max(xb_.size(), B * ldx));
        for (size_t b = 0; b < B; ++b) cpu_text::bf16_row(isa_, hidden + b * D, nullptr, 1.f, xb_.data() + b * ldx, D);
        cpu_decoder::gemm(pool_, isa_, B, {{xb_.data(), ldx, &heads_.at(k), out, heads_[k].out, false}});
    }

private:
    Pool& pool_;
    cpu_text::Isa isa_;
    DLinear proj_;
    std::vector<LocalLayer> layers_;
    std::vector<float> norm_, inv_;
    std::vector<DLinear> heads_;
    size_t books_ = 0, V_ = 0;
    avector<uint16_t> xb_;
    avector<float> x_, qkv_, core_, gu_;
};

// ---------------------------------------------------------------------------------------------------- the codec

struct CodecConfig {
    size_t dim = 512, codebook_size = 8192, codebook_dim = 32, quantizers = 8, head_dim = 64, in_channels = 1024, heads = 24;
    size_t layers = 24, layers_2 = 6, out_channels = 256, latent_hidden = 128, init_channel = 64, num_samples = 2;
    size_t default_kernel = 7, delay_kernel = 5, res_kernel = 7, bands = 1;
    int sample_rate = 48000;
    std::vector<size_t> up_factors, up_kernels;
};

struct FlowBlock {
    std::vector<float> attn_norm, mlp_norm, table;   // table [6][D]
    DLinear qkv, o, gate_up, down;
};

struct Project {                                     // project_layer: conv k3 (im2col) x 1/sqrt 3, then a Linear
    DLinear conv, lin;
    size_t in = 0, out = 0;
};

struct AdaLn {
    DLinear l1, l2, lin;
};

struct FlowWeights {
    std::vector<float> codebooks;                    // [q][8192][32]
    std::vector<float> project_out, project_out_b;   // [512][32], [512]
    std::vector<float> cond_emb, cond_emb_b;         // [512][512], [512]
    std::vector<float> zero_cond;                    // [512]
    Project proj_in, connection, proj_out;
    AdaLn ada, ada2;
    std::vector<FlowBlock> blocks, blocks2;
    std::vector<float> table, table2;                // [2][D], [2][2D]
};

struct ConvW {
    avector<float> w;                                // conv64 fp32
    std::vector<float> b;
};

struct Unit {
    ConvW c1, c2;
    float s1 = 0.f, s2 = 0.f;
    size_t dilation = 1;
};

struct UpBlock {
    std::vector<avector<float>> phases;              // per output phase: conv64 of the two taps
    std::vector<float> b;
    size_t s = 0, cin = 0, cout = 0;
    std::vector<Unit> units;
};

struct ScalarDecoder {
    ConvW in_conv;
    std::vector<UpBlock> blocks;
    ConvW post;
    float post_slope = 0.f;
    std::vector<float> out_w;                        // [taps][64]
    float out_b = 0.f;
};

double cosine(const float* a, const float* b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        ab += x * y, aa += x * x, bb += y * y;
    }
    return ab / std::sqrt(aa * bb);
}

// STRIXFLOW_HEARTMULA_COMPARE: the NPU's velocities against the CPU's from the same rows, a song's estimates in order
struct FlowCheck {
    std::vector<std::array<double, 3>> cosines;      // unconditional, conditional, guided (without guidance three times the same)
    double worst = 1;                                // of a frame, guided

    // npu, cpu [B][T][C]: an estimate's velocities
    void add(const std::vector<float>& npu, const std::vector<float>& cpu, size_t B, size_t T, size_t C, float guidance) {
        std::vector<float> g[2] = {npu, cpu};
        if (B == 2)
            for (std::vector<float>& v : g)
                for (size_t i = 0; i < T * C; ++i) v[i] = v[i] + guidance * (v[T * C + i] - v[i]);
        for (size_t t = 0; t < T; ++t) worst = std::min(worst, cosine(g[0].data() + t * C, g[1].data() + t * C, C));
        const size_t last = (B - 1) * T * C;
        cosines.push_back({cosine(npu.data(), cpu.data(), T * C), cosine(npu.data() + last, cpu.data() + last, T * C), cosine(g[0].data(), g[1].data(), T * C)});
    }

    void print() const {
        if (cosines.empty()) return;
        const char* names[3] = {"unconditional", "conditional", "guided"};
        std::fprintf(stderr, "  heartmula flow compare (NPU against the CPU from the same rows), velocity cosine per estimate; worst frame %.6f\n", worst);
        for (size_t k = 0; k < 3; ++k) {
            std::fprintf(stderr, "    %s:", names[k]);
            for (const auto& c : cosines) std::fprintf(stderr, " %.6f", c[k]);
            std::fprintf(stderr, "\n");
        }
    }
};

class Codec {
public:
    // options.kernels: the flow's blocks on the NPU, with pack's weights (a failure is said on stderr, the CPU runs them
    // then). g outlives the codec.
    Codec(Pool& pool, const gguf::File& g, const CodecConfig& c, const Options& options, const heartmulanpu::Pack& pack)
        : pool_(pool), g_(g), c_(c), isa_(cpu_text::best_isa()), cisa_(oobleck::ops::best_isa()) {
        const std::string f = std::string(kCodec) + "flow_matching.";
        const size_t D = c.heads * c.head_dim, D2 = 2 * D;
        // the conditioning
        for (size_t q = 0; q < c.quantizers; ++q) {
            const std::vector<float> cb = g.floats(f + "vq_embed.layers." + std::to_string(q) + "._codebook.embed", c.codebook_size * c.codebook_dim);
            w_.codebooks.insert(w_.codebooks.end(), cb.begin(), cb.end());
        }
        w_.project_out = g.floats(f + "vq_embed.project_out.weight", c.dim * c.codebook_dim);
        w_.project_out_b = g.floats(f + "vq_embed.project_out.bias", c.dim);
        w_.cond_emb = g.floats(f + "cond_feature_emb.weight", c.dim * c.dim);
        w_.cond_emb_b = g.floats(f + "cond_feature_emb.bias", c.dim);
        w_.zero_cond = g.floats(f + "zero_cond_embedding1", c.dim);
        // the estimator
        const std::string e = f + "estimator.";
        w_.proj_in = project(g, e + "proj_in", c.in_channels, D);
        w_.connection = project(g, e + "connection_proj", c.in_channels + D, D2);
        w_.proj_out = project(g, e + "proj_out", D2, c.out_channels);
        w_.ada = adaln(g, e + "adaln_single", D);
        w_.ada2 = adaln(g, e + "adaln_single_2", D2);
        if (options.kernels) {
            try {
                flow_ = std::make_unique<heartmulanpu::Flow>(g, options.kernels, pack, options.device, pool_);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "StrixFlow: heartmula: the codec's flow could not be put on the NPU (%s); it runs on the CPU\n", error.what());
            }
        }
        if (!flow_) load_blocks();
        w_.table = g.floats(e + "scale_shift_table", 2 * D);
        w_.table2 = g.floats(e + "scale_shift_table_2", 2 * D2);
        // the scalar decoder
        const std::string s = std::string(kCodec) + "scalar_model.decoder.";
        const size_t ups = c.up_factors.size();
        size_t ch = c.init_channel << ups;
        {
            const std::vector<float> w = weight_norm(g, s + "0", ch, c.latent_hidden * c.delay_kernel);
            dec_.in_conv.w = pack_conv64(w, ch, c.latent_hidden, c.delay_kernel, c.delay_kernel, [](size_t j) { return j; });
            dec_.in_conv.b = g.floats(s + "0.bias", ch);
        }
        const size_t dil[5] = {1, 3, 5, 7, 9};
        for (size_t i = 0; i < ups; ++i) {
            UpBlock B;
            B.s = c.up_factors[i];
            B.cin = ch;
            B.cout = ch / 2;
            const size_t k = c.up_kernels[i];
            if (k != 2 * B.s) throw std::runtime_error("heartmula: a transposed conv's kernel is not twice its stride");
            const std::string p = s + std::to_string(i + 1) + ".";
            // [cin][cout][k] weight-normed per input channel, as [cout][cin][k] for the packing
            const std::vector<float> wt = weight_norm(g, p + "up_conv.layer", B.cin, B.cout * k);
            std::vector<float> w(B.cout * B.cin * k);
            for (size_t ci = 0; ci < B.cin; ++ci)
                for (size_t co = 0; co < B.cout; ++co)
                    for (size_t j = 0; j < k; ++j) w[(co * B.cin + ci) * k + j] = wt[(ci * B.cout + co) * k + j];
            for (size_t ph = 0; ph < B.s; ++ph)
                B.phases.push_back(pack_conv64(w, B.cout, B.cin, k, 2, [&](size_t j) { return ph + j * B.s; }));
            B.b = g.floats(p + "up_conv.layer.bias", B.cout);
            for (size_t u = 0; u < 5; ++u) {
                const std::string q = p + "convs." + std::to_string(u) + ".";
                Unit U;
                U.dilation = dil[u];
                const std::vector<float> w1 = weight_norm(g, q + "conv1", B.cout, B.cout * c.res_kernel);
                U.c1.w = pack_conv64(w1, B.cout, B.cout, c.res_kernel, c.res_kernel, [](size_t j) { return j; });
                U.c1.b = g.floats(q + "conv1.bias", B.cout);
                const std::vector<float> w2 = weight_norm(g, q + "conv2", B.cout, B.cout);
                U.c2.w = pack_conv64(w2, B.cout, B.cout, 1, 1, [](size_t) { return size_t{0}; });
                U.c2.b = g.floats(q + "conv2.bias", B.cout);
                U.s1 = g.floats(q + "activation1.weight", 1)[0];
                U.s2 = g.floats(q + "activation2.weight", 1)[0];
                B.units.push_back(std::move(U));
            }
            dec_.blocks.push_back(std::move(B));
            ch /= 2;
        }
        if (ch != c.init_channel) throw std::runtime_error("heartmula: the scalar decoder's channels do not end at init_channel");
        const std::string post = s + std::to_string(ups + 1) + ".";
        const std::vector<float> pw = g.floats(post + "conv.weight", ch * ch * c.default_kernel);
        dec_.post.w = pack_conv64(pw, ch, ch, c.default_kernel, c.default_kernel, [](size_t j) { return j; });
        dec_.post.b = g.floats(post + "conv.bias", ch);
        dec_.post_slope = g.floats(post + "activation.weight", 1)[0];
        const std::string out = s + std::to_string(ups + 2);
        const std::vector<float> ow = weight_norm(g, out, c.bands, ch * c.default_kernel);
        if (c.bands != 1) throw std::runtime_error("heartmula: the scalar decoder has more than one band");
        dec_.out_w.resize(c.default_kernel * ch);
        for (size_t j = 0; j < c.default_kernel; ++j)
            for (size_t cc = 0; cc < ch; ++cc) dec_.out_w[j * ch + cc] = ow[cc * c.default_kernel + j];
        dec_.out_b = g.floats(out + ".bias", 1)[0];
        // RoPE of the flow's heads
        for (size_t hd : {c.head_dim, 2 * c.head_dim}) {
            std::vector<float> inv(hd / 2);
            for (size_t i = 0; i < hd / 2; ++i) inv[i] = static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(hd)));
            inv_.push_back(inv);
        }
    }

    // codes [frames][8] (frame-major) to stereo interleaved at 48 kHz: audio.cpp's detokenize_codes
    std::vector<float> detokenize(const std::vector<int32_t>& codes, int64_t frames, int steps, float guidance, uint64_t seed,
                                  uint64_t philox_offset, const Progress& progress, double* flow_s, double* dec_s) {
        const int64_t Q = static_cast<int64_t>(c_.quantizers);
        std::vector<int32_t> work(static_cast<size_t>(Q * frames));       // [q][t]
        for (int64_t t = 0; t < frames; ++t)
            for (int64_t q = 0; q < Q; ++q) work[static_cast<size_t>(q * frames + t)] = codes[static_cast<size_t>(t * Q + q)];
        const int64_t min_code = static_cast<int64_t>(kChunkSeconds * 12.5F);
        const int64_t hop_code = (min_code / 93) * 80, ovlp_code = min_code - hop_code, ovlp_frames = ovlp_code * 2;
        const int64_t original = frames;
        const int64_t target = static_cast<int64_t>((static_cast<float>(original) / 12.5F) * static_cast<float>(c_.sample_rate));
        const auto repeat = [&](int64_t to) {
            std::vector<int32_t> r(static_cast<size_t>(Q * to));
            for (int64_t q = 0; q < Q; ++q)
                for (int64_t t = 0; t < to; ++t) r[static_cast<size_t>(q * to + t)] = work[static_cast<size_t>(q * frames + t % frames)];
            work.swap(r);
            frames = to;
        };
        if (frames < min_code) repeat(min_code);
        if ((frames - ovlp_frames) % hop_code > 0)
            repeat(static_cast<int64_t>(std::ceil(static_cast<double>(frames - ovlp_code) / static_cast<double>(hop_code))) * hop_code + ovlp_code);
        const int64_t latent_len = static_cast<int64_t>(kChunkSeconds * 25.0F);
        const size_t C = c_.out_channels;
        const uint64_t call_blocks = offset_blocks(static_cast<uint64_t>(latent_len) * C);
        std::vector<std::vector<float>> latents;
        estimates_ = 0;
        check_ = FlowCheck{};
        int chunks = 0;
        for (int64_t at = 0; at < frames - hop_code + 1; at += hop_code) ++chunks;
        int chunk = 0;
        for (int64_t at = 0; at < frames - hop_code + 1; at += hop_code, ++chunk) {
            std::vector<int32_t> part(static_cast<size_t>(Q * min_code));
            for (int64_t q = 0; q < Q; ++q)
                std::copy(work.begin() + q * frames + at, work.begin() + q * frames + at + min_code, part.begin() + q * min_code);
            int64_t incontext = 0;
            std::vector<float> truth(static_cast<size_t>(latent_len) * C, 0.f);
            if (at != 0 && ovlp_frames != 0) {
                incontext = ovlp_frames;
                const auto& prev = latents.back();
                std::copy(prev.end() - static_cast<std::ptrdiff_t>(ovlp_frames * C), prev.end(), truth.begin());
            }
            const auto t0 = Clock::now();
            const char* given = std::getenv("STRIXFLOW_HEARTMULA_LATENTS");
            if (given && *given) {
                // a test hook: the latents of another run's dumps (audio.cpp's hc_latent_<chunk>.f32) instead of the flow
                std::vector<float> l(static_cast<size_t>(latent_len) * C);
                FILE* f = std::fopen((std::string(given) + "/hc_latent_" + std::to_string(chunk) + ".f32").c_str(), "rb");
                if (!f || std::fread(l.data(), 4, l.size(), f) != l.size()) throw std::runtime_error("heartmula: cannot read the given latents");
                std::fclose(f);
                latents.push_back(std::move(l));
            } else {
                latents.push_back(flow_chunk(part, min_code, latent_len, incontext, truth, steps, guidance, seed, philox_offset, chunk, chunks, progress));
            }
            philox_offset += call_blocks;
            if (flow_s) *flow_s += since(t0);
        }
        check_.print();
        // decode and cross-fade
        const int64_t chunk_samples = static_cast<int64_t>(kChunkSeconds * static_cast<float>(c_.sample_rate));
        const int64_t hop_samples = (chunk_samples / 93) * 80, ovlp_samples = chunk_samples - hop_samples;
        std::vector<float> out[2];
        int64_t have = 0;
        for (size_t k = 0; k < latents.size(); ++k) {
            if (progress && !progress("decode", static_cast<int>(k), static_cast<int>(latents.size()))) throw Cancelled();
            const auto t0 = Clock::now();
            const int64_t T = static_cast<int64_t>(latents[k].size() / C);
            std::vector<float> cur[2];
            for (int s = 0; s < 2; ++s) {
                cur[s] = decode_stream(latents[k], static_cast<size_t>(T), s);
                cur[s].resize(static_cast<size_t>(chunk_samples), 0.f);
            }
            dump("hm_audio_" + std::to_string(k) + ".f32", cur[0].data(), cur[0].size());
            if (dec_s) *dec_s += since(t0);
            if (have == 0) {
                for (int s = 0; s < 2; ++s) out[s] = std::move(cur[s]);
                have = chunk_samples;
            } else {
                for (int s = 0; s < 2; ++s) {
                    std::vector<float>& o = out[s];
                    o.resize(static_cast<size_t>(have + chunk_samples - ovlp_samples));
                    for (int64_t t = 0; t < ovlp_samples; ++t) {
                        const float left = static_cast<float>(t) / static_cast<float>(ovlp_samples - 1), right = 1.0F - left;
                        const size_t d = static_cast<size_t>(have - ovlp_samples + t);
                        o[d] = o[d] * right + cur[s][static_cast<size_t>(t)] * left;
                    }
                    std::copy(cur[s].begin() + ovlp_samples, cur[s].end(), o.begin() + have);
                }
                have += chunk_samples - ovlp_samples;
            }
        }
        const int64_t n = std::min(target, have);
        std::vector<float> stereo(static_cast<size_t>(2 * n));
        for (int64_t t = 0; t < n; ++t) {
            stereo[static_cast<size_t>(2 * t)] = out[0][static_cast<size_t>(t)];
            stereo[static_cast<size_t>(2 * t + 1)] = out[1][static_cast<size_t>(t)];
        }
        return stereo;
    }

    // The latents [T][256] of decoder stream s (channels [128 s, 128 s + 128)) as one channel of samples
    std::vector<float> decode_stream(const std::vector<float>& lat, size_t T, int stream);

    // The time the NPU has worked on the flow's two stacks of blocks so far
    std::array<double, 2> npu_seconds() const {
        std::array<double, 2> s = flow_npu_s_;
        if (flow_)
            for (size_t i = 0; i < s.size(); ++i) s[i] += flow_->npu_seconds()[i];
        return s;
    }

private:
    // The flow's blocks for the CPU: loaded when it runs them, or checks the NPU's
    void load_blocks() {
        if (!w_.blocks.empty()) return;
        const std::string e = std::string(kCodec) + "flow_matching.estimator.";
        const size_t D = c_.heads * c_.head_dim;
        decltype(w_.blocks) blocks;                      // all of them or none
        decltype(w_.blocks2) blocks2;
        for (size_t l = 0; l < c_.layers; ++l) blocks.push_back(block(g_, e + "transformer_blocks." + std::to_string(l), D));
        for (size_t l = 0; l < c_.layers_2; ++l) blocks2.push_back(block(g_, e + "transformer_blocks_2." + std::to_string(l), 2 * D));
        w_.blocks = std::move(blocks);
        w_.blocks2 = std::move(blocks2);
    }

    Project project(const gguf::File& g, const std::string& p, size_t in, size_t out) {
        Project P;
        P.in = in;
        P.out = out;
        const std::vector<float> w = g.floats(p + ".ffn_1.weight", out * in * 3);
        std::vector<float> r(out * 3 * in);
        for (size_t o = 0; o < out; ++o)
            for (size_t i = 0; i < in; ++i)
                for (size_t j = 0; j < 3; ++j) r[o * 3 * in + j * in + i] = w[(o * in + i) * 3 + j];
        P.conv = cpu_decoder::make_linear(pool_, r, out, 3 * in, g.floats(p + ".ffn_1.bias", out));
        P.lin = cpu_decoder::make_linear(pool_, g, {{p + ".ffn_2.weight", out}}, out, true, p + ".ffn_2.bias");
        return P;
    }

    AdaLn adaln(const gguf::File& g, const std::string& p, size_t D) {
        AdaLn A;
        A.l1 = cpu_decoder::make_linear(pool_, g, {{p + ".emb.timestep_embedder.linear_1.weight", D}}, 512, false, p + ".emb.timestep_embedder.linear_1.bias");
        A.l2 = cpu_decoder::make_linear(pool_, g, {{p + ".emb.timestep_embedder.linear_2.weight", D}}, D, false, p + ".emb.timestep_embedder.linear_2.bias");
        A.lin = cpu_decoder::make_linear(pool_, g, {{p + ".linear.weight", 6 * D}}, D, true, p + ".linear.bias");
        return A;
    }

    FlowBlock block(const gguf::File& g, const std::string& p, size_t D) {
        FlowBlock b;
        b.attn_norm = g.floats(p + ".attn_norm.weight", D);
        b.mlp_norm = g.floats(p + ".mlp_norm.weight", D);
        b.table = g.floats(p + ".scale_shift_table", 6 * D);
        b.qkv = cpu_decoder::make_linear(pool_, g, {{p + ".attn.q_proj.weight", D}, {p + ".attn.k_proj.weight", D}, {p + ".attn.v_proj.weight", D}}, D, true);
        b.o = cpu_decoder::make_linear(pool_, g, {{p + ".attn.o_proj.weight", D}}, D, true);
        const size_t F = static_cast<size_t>(g.tensor(p + ".mlp.gate.weight").shape[0]);
        b.gate_up = cpu_decoder::make_linear(pool_, g, {{p + ".mlp.gate.weight", F}, {p + ".mlp.up.weight", F}}, D, true);
        b.down = cpu_decoder::make_linear(pool_, g, {{p + ".mlp.down.weight", D}}, F, true);
        return b;
    }

    // y [rows][out] = project_layer(x [B][T][in]): conv k3 pad 1 per row of the batch, x 1/sqrt 3, Linear
    void run_project(const Project& P, const float* x, size_t B, size_t T, float* y);
    // The AdaLN single's embedded timestep E [D] and its modulation [6 D]
    void ada_embed(const AdaLn& A, size_t D, float t, std::vector<float>& E, std::vector<float>& mod);
    // The flow's transformer blocks over x [B T][D]; after (or null): called with the rows after every block
    void blocks(const std::vector<FlowBlock>& bl, const std::vector<float>& mod, size_t B, size_t T, size_t D, size_t hd, const std::vector<float>& inv,
                std::vector<float>& x, const heartmulanpu::Flow::After& after);
    // One velocity estimate for B rows of [T][1024] at time t into v [B][T][256], its blocks on the NPU or here. after (or
    // null, the checks'): called with (stack, block, rows [B T][the stack's width]) after every block
    using After = std::function<void(size_t stack, size_t block, const float* x)>;
    void estimate(const std::vector<float>& input, size_t B, size_t T, float t, std::vector<float>& v, bool npu, const After& after);
    // The estimate of a step: on the NPU where the flow is there (from a failure there on the CPU), with the checks the
    // environment asks for
    void velocity(const std::vector<float>& input, size_t B, size_t T, float t, float guidance, std::vector<float>& v);
    std::vector<float> flow_chunk(const std::vector<int32_t>& codes, int64_t code_frames, int64_t latent_len, int64_t incontext,
                                  const std::vector<float>& truth, int steps, float guidance, uint64_t seed, uint64_t offset, int chunk, int chunks,
                                  const Progress& progress);

    Pool& pool_;
    const gguf::File& g_;
    CodecConfig c_;
    cpu_text::Isa isa_;
    oobleck::ops::Isa cisa_;
    FlowWeights w_;                                  // blocks, blocks2: empty while only the NPU runs them
    std::unique_ptr<heartmulanpu::Flow> flow_;       // the blocks on the NPU (null: they run on the CPU)
    std::array<double, 2> flow_npu_s_{};             // the NPU's time of a flow_ that failed
    size_t estimates_ = 0;                           // the song's so far
    FlowCheck check_;
    ScalarDecoder dec_;
    std::vector<std::vector<float>> inv_;
    avector<uint16_t> xb_;
    avector<float> qkv_, att_, gu_, tmp_;
};

void Codec::run_project(const Project& P, const float* x, size_t B, size_t T, float* y) {
    const size_t K = 3 * P.in, ldx = K + 32;
    xb_.resize(std::max(xb_.size(), B * T * ldx));
    pool_.run(B * T, [&](size_t r) {
        const size_t b = r / T, t = r % T;
        uint16_t* dst = xb_.data() + r * ldx;
        for (size_t j = 0; j < 3; ++j) {
            const int64_t s = static_cast<int64_t>(t) + static_cast<int64_t>(j) - 1;
            if (s < 0 || s >= static_cast<int64_t>(T)) std::fill(dst + j * P.in, dst + (j + 1) * P.in, uint16_t{0});
            else cpu_text::bf16_row(isa_, x + (b * T + static_cast<size_t>(s)) * P.in, nullptr, 1.f, dst + j * P.in, P.in);
        }
    });
    tmp_.resize(std::max(tmp_.size(), B * T * P.out));
    cpu_decoder::gemm(pool_, isa_, B * T, {{xb_.data(), ldx, &P.conv, tmp_.data(), P.out, false}});
    const float k = 0.5773502691896257F;
    const size_t ld2 = P.out + 32;
    pool_.run(B * T, [&](size_t r) { cpu_text::bf16_row(isa_, tmp_.data() + r * P.out, nullptr, k, xb_.data() + r * ld2, P.out); });
    cpu_decoder::gemm(pool_, isa_, B * T, {{xb_.data(), ld2, &P.lin, y, P.out, false}});
}

void Codec::ada_embed(const AdaLn& A, size_t D, float t, std::vector<float>& E, std::vector<float>& mod) {
    // [cos | sin] of t 1000 freqs, freqs exp(-ln(10000) i / 256)
    std::vector<float> te(512);
    const float lmp = std::log(10000.0F);
    for (size_t i = 0; i < 256; ++i) {
        const float f = std::exp(-lmp * static_cast<float>(i) / 256.0F);
        const float a = (t * f) * 1000.0F;
        te[i] = std::cos(a);
        te[256 + i] = std::sin(a);
    }
    avector<uint16_t> xb(std::max<size_t>(512, D) + 32);
    std::vector<float> h(D);
    cpu_text::bf16_row(isa_, te.data(), nullptr, 1.f, xb.data(), 512);
    cpu_decoder::gemm(pool_, isa_, 1, {{xb.data(), 0, &A.l1, h.data(), D, false}});
    cpu_text::sigmoid_row(isa_, h.data(), D, true);
    cpu_text::bf16_row(isa_, h.data(), nullptr, 1.f, xb.data(), D);
    E.assign(D, 0.f);
    cpu_decoder::gemm(pool_, isa_, 1, {{xb.data(), 0, &A.l2, E.data(), D, false}});
    std::vector<float> s = E;
    cpu_text::sigmoid_row(isa_, s.data(), D, true);
    cpu_text::bf16_row(isa_, s.data(), nullptr, 1.f, xb.data(), D);
    mod.assign(6 * D, 0.f);
    cpu_decoder::gemm(pool_, isa_, 1, {{xb.data(), 0, &A.lin, mod.data(), 6 * D, false}});
}

void Codec::blocks(const std::vector<FlowBlock>& bl, const std::vector<float>& mod, size_t B, size_t T, size_t D, size_t hd,
                   const std::vector<float>& inv, std::vector<float>& x, const heartmulanpu::Flow::After& after) {
    using namespace cpu_text;
    const size_t R = B * T, H = D / hd, F = bl.empty() ? 0 : bl[0].gate_up.out / 2, ldx = std::max(D, F) + 32;
    xb_.resize(std::max(xb_.size(), R * ldx));
    qkv_.resize(R * 3 * D);
    att_.resize(R * D);
    gu_.resize(R * 2 * F);
    tmp_.resize(std::max(tmp_.size(), R * D));
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    std::vector<float> parts(6 * D);
    // cos / sin of the positions 0..T-1
    std::vector<float> cs(T * hd / 2), sn(T * hd / 2);
    for (size_t t = 0; t < T; ++t)
        for (size_t i = 0; i < hd / 2; ++i) {
            const double a = static_cast<double>(static_cast<float>(t) * inv[i]);
            cs[t * hd / 2 + i] = static_cast<float>(std::cos(a));
            sn[t * hd / 2 + i] = static_cast<float>(std::sin(a));
        }
    for (const FlowBlock& b : bl) {
        for (size_t i = 0; i < 6 * D; ++i) parts[i] = mod[i] + b.table[i];
        const float* shift_msa = parts.data();
        const float* scale_msa = parts.data() + D;
        const float* gate_msa = parts.data() + 2 * D;
        const float* shift_mlp = parts.data() + 3 * D;
        const float* scale_mlp = parts.data() + 4 * D;
        const float* gate_mlp = parts.data() + 5 * D;
        // attention
        pool_.run(R, [&](size_t r) {
            const float* xr = x.data() + r * D;
            const float s = rms_scale(xr, D, 1e-6f);
            float* tr = tmp_.data() + r * D;
            for (size_t i = 0; i < D; ++i) tr[i] = xr[i] * s * b.attn_norm[i] * (1.f + scale_msa[i]) + shift_msa[i];
            bf16_row(isa_, tr, nullptr, 1.f, xb_.data() + r * ldx, D);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &b.qkv, qkv_.data(), 3 * D, false}});
        pool_.run(R, [&](size_t r) {
            const size_t t = r % T;
            float* row = qkv_.data() + r * 3 * D;
            for (size_t h = 0; h < 2 * H; ++h) {
                float* v = row + h * hd;
                const float* c = cs.data() + t * hd / 2;
                const float* s = sn.data() + t * hd / 2;
                for (size_t i = 0; i < hd / 2; ++i) {
                    const float a0 = v[2 * i], a1 = v[2 * i + 1];
                    v[2 * i] = a0 * c[i] - a1 * s[i];
                    v[2 * i + 1] = a1 * c[i] + a0 * s[i];
                }
            }
        });
        for (size_t bb = 0; bb < B; ++bb) {
            const float* q = qkv_.data() + bb * T * 3 * D;
            attention(pool_, q, 3 * D, q + D, 3 * D, q + 2 * D, 3 * D, att_.data() + bb * T * D, D, T, H, H, hd, scale, false);
        }
        pool_.run(R, [&](size_t r) { bf16_row(isa_, att_.data() + r * D, nullptr, 1.f, xb_.data() + r * ldx, D); });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &b.o, tmp_.data(), D, false}});
        pool_.run(R, [&](size_t r) {
            float* xr = x.data() + r * D;
            const float* y = tmp_.data() + r * D;
            for (size_t i = 0; i < D; ++i) xr[i] += gate_msa[i] * y[i];
            // the MLP's input
            const float s = rms_scale(xr, D, 1e-6f);
            float* tr = att_.data() + r * D;
            for (size_t i = 0; i < D; ++i) tr[i] = xr[i] * s * b.mlp_norm[i] * (1.f + scale_mlp[i]) + shift_mlp[i];
            bf16_row(isa_, tr, nullptr, 1.f, xb_.data() + r * ldx, D);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &b.gate_up, gu_.data(), 2 * F, false}});
        pool_.run(R, [&](size_t r) {
            float* g = gu_.data() + r * 2 * F;
            sigmoid_row(isa_, g, F, true);
            bf16_row(isa_, g, g + F, 1.f, xb_.data() + r * ldx, F);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &b.down, tmp_.data(), D, false}});
        pool_.run(R, [&](size_t r) {
            float* xr = x.data() + r * D;
            const float* y = tmp_.data() + r * D;
            for (size_t i = 0; i < D; ++i) xr[i] += gate_mlp[i] * y[i];
        });
        if (after) after(static_cast<size_t>(&b - bl.data()), x.data());
    }
}

void Codec::estimate(const std::vector<float>& input, size_t B, size_t T, float t, std::vector<float>& v, bool npu, const After& after) {
    const size_t D = c_.heads * c_.head_dim, D2 = 2 * D, R = B * T, NIN = c_.in_channels;
    std::vector<float> E, mod, E2, mod2;
    ada_embed(w_.ada, D, t, E, mod);
    ada_embed(w_.ada2, D2, t, E2, mod2);
    // stack i's blocks (width W) over rows
    const auto stack = [&](size_t i, const std::vector<FlowBlock>& bl, const std::vector<float>& m, size_t W, std::vector<float>& rows) {
        heartmulanpu::Flow::After each;
        if (after) each = [&](size_t j, const float* p) { after(i, j, p); };
        if (npu) flow_->run(i, m.data(), B, rows.data(), each);
        else blocks(bl, m, B, T, W, W / c_.heads, inv_[i], rows, each);
    };
    std::vector<float> s(R * D);
    run_project(w_.proj_in, input.data(), B, T, s.data());
    stack(0, w_.blocks, mod, D, s);
    // the final modulation: LayerNorm (no affine) x (1 + scale) + shift, shift / scale = E + table rows 0 / 1
    const auto final_norm = [&](std::vector<float>& x, size_t W, const std::vector<float>& e, const std::vector<float>& table) {
        pool_.run(R, [&](size_t r) {
            float* xr = x.data() + r * W;
            double sum = 0, sq = 0;
            for (size_t i = 0; i < W; ++i) sum += xr[i];
            const float mean = static_cast<float>(sum / static_cast<double>(W));
            for (size_t i = 0; i < W; ++i) {
                const double d = xr[i] - mean;
                sq += d * d;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(W) + 1e-6));
            for (size_t i = 0; i < W; ++i) {
                const float shift = e[i] + table[i], sc = e[i] + table[W + i];
                xr[i] = (xr[i] - mean) * inv * (1.f + sc) + shift;
            }
        });
    };
    final_norm(s, D, E, w_.table);
    // [input | s] through the connection
    std::vector<float> cat(R * (NIN + D));
    pool_.run(R, [&](size_t r) {
        std::memcpy(cat.data() + r * (NIN + D), input.data() + r * NIN, NIN * sizeof(float));
        std::memcpy(cat.data() + r * (NIN + D) + NIN, s.data() + r * D, D * sizeof(float));
    });
    std::vector<float> x(R * D2);
    run_project(w_.connection, cat.data(), B, T, x.data());
    cat = {};
    stack(1, w_.blocks2, mod2, D2, x);
    final_norm(x, D2, E2, w_.table2);
    v.assign(R * c_.out_channels, 0.f);
    run_project(w_.proj_out, x.data(), B, T, v.data());
}

void Codec::velocity(const std::vector<float>& input, size_t B, size_t T, float t, float guidance, std::vector<float>& v) {
    const size_t at = estimates_++, D = c_.heads * c_.head_dim;
    const auto count = [&](size_t stack) { return B * T * (stack == 0 ? D : 2 * D); };
    // STRIXFLOW_HEARTMULA_DUMP_BLOCKS: the first estimate's rows after every block (hm_a<j>.f32, hm_b<j>.f32)
    After dump_rows;
    if (at == 0 && env_on("STRIXFLOW_HEARTMULA_DUMP_BLOCKS"))
        dump_rows = [&](size_t i, size_t j, const float* x) { dump(std::string(i == 0 ? "hm_a" : "hm_b") + std::to_string(j) + ".f32", x, count(i)); };
    if (flow_ && flow_->fits(B, T)) {
        // STRIXFLOW_HEARTMULA_COMPARE: every estimate on the CPU too, from the same rows, the song going on with the NPU's;
        // "blocks": the rows after every block of the first one as well
        const char* compare = std::getenv("STRIXFLOW_HEARTMULA_COMPARE");
        const bool each = at == 0 && compare && std::strcmp(compare, "blocks") == 0;
        std::vector<std::vector<float>> rows;
        try {
            // STRIXFLOW_HEARTMULA_FAIL=<n> (a test): estimate n of a song fails there
            const char* fail = std::getenv("STRIXFLOW_HEARTMULA_FAIL");
            if (fail && *fail && static_cast<size_t>(std::atoi(fail)) == at) throw std::runtime_error("a failure the test asked for");
            After keep = dump_rows;
            if (each) keep = [&](size_t i, size_t, const float* x) { rows.emplace_back(x, x + count(i)); };
            estimate(input, B, T, t, v, true, keep);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "StrixFlow: heartmula: the codec's flow failed on the NPU (%s); it runs on the CPU from here\n", e.what());
            flow_npu_s_ = npu_seconds();
            flow_.reset();
        }
        if (flow_) {
            if (!env_on("STRIXFLOW_HEARTMULA_COMPARE")) return;
            load_blocks();
            size_t k = 0;
            After against;
            if (each)
                against = [&](size_t i, size_t j, const float* x) {
                    std::fprintf(stderr, "  heartmula flow compare: the rows after block %s%zu: cosine %.6f\n", i == 0 ? "a" : "b", j,
                                 cosine(rows[k].data(), x, count(i)));
                    rows[k++] = {};
                };
            std::vector<float> cpu;
            estimate(input, B, T, t, cpu, false, against);
            check_.add(v, cpu, B, T, c_.out_channels, guidance);
            return;
        }
    }
    load_blocks();
    estimate(input, B, T, t, v, false, dump_rows);
}

std::vector<float> Codec::flow_chunk(const std::vector<int32_t>& codes, int64_t code_frames, int64_t latent_len, int64_t incontext,
                                     const std::vector<float>& truth, int steps, float guidance, uint64_t seed, uint64_t offset, int chunk,
                                     int chunks, const Progress& progress) {
    const size_t dim = c_.dim, cbd = c_.codebook_dim, Q = c_.quantizers, C = c_.out_channels, T2 = static_cast<size_t>(code_frames) * 2;
    // the conditioning: the codebooks' embeddings summed, project_out, cond_feature_emb, each frame twice
    std::vector<float> mu(T2 * dim);
    pool_.run(static_cast<size_t>(code_frames), [&](size_t t) {
        std::vector<float> e(cbd, 0.f), p(dim);
        for (size_t q = 0; q < Q; ++q) {
            int32_t code = codes[q * static_cast<size_t>(code_frames) + t];
            code = std::clamp<int32_t>(code, 0, static_cast<int32_t>(c_.codebook_size) - 1);
            const float* row = w_.codebooks.data() + (q * c_.codebook_size + static_cast<size_t>(code)) * cbd;
            for (size_t i = 0; i < cbd; ++i) e[i] += row[i];
        }
        for (size_t o = 0; o < dim; ++o) {
            float acc = w_.project_out_b[o];
            for (size_t i = 0; i < cbd; ++i) acc += w_.project_out[o * cbd + i] * e[i];
            p[o] = acc;
        }
        for (size_t o = 0; o < dim; ++o) {
            float acc = w_.cond_emb_b[o];
            const float* wr = w_.cond_emb.data() + o * dim;
            for (size_t i = 0; i < dim; ++i) acc += wr[i] * p[i];
            mu[(2 * t) * dim + o] = acc;
            mu[(2 * t + 1) * dim + o] = acc;
        }
    });
    for (size_t t = static_cast<size_t>(latent_len); t < T2; ++t) std::copy(w_.zero_cond.begin(), w_.zero_cond.end(), mu.begin() + t * dim);
    const size_t T = T2;
    if (chunk == 0) dump("hm_cond_0.f32", mu.data(), mu.size());
    std::vector<float> x = randn(T * C, seed, offset);
    if (chunk == 0) dump("hm_noise_0.f32", x.data(), x.size());
    std::vector<float> incon(T * C, 0.f);
    for (int64_t t = 0; t < incontext; ++t)
        std::copy(truth.begin() + t * static_cast<int64_t>(C), truth.begin() + (t + 1) * static_cast<int64_t>(C), incon.begin() + t * static_cast<int64_t>(C));
    const std::vector<float> noise = x;
    const bool cfg = guidance > 1.0F;
    const size_t B = cfg ? 2 : 1, NIN = c_.in_channels;
    std::vector<float> input(B * T * NIN), v;
    float t = 0.0F, dt = 1.0F / static_cast<float>(steps);
    for (int step = 1; step <= steps; ++step) {
        if (progress && !progress("decode", chunk * steps + step - 1, chunks * steps)) throw Cancelled();
        for (int64_t f = 0; f < incontext; ++f)
            for (size_t ch = 0; ch < C; ++ch) {
                const size_t i = static_cast<size_t>(f) * C + ch;
                x[i] = (1.0F - (1.0F - 1.0e-6F) * t) * noise[i] + t * incon[i];
            }
        // rows: [x | incontext | mu] (the unconditional row first, its mu zero)
        for (size_t b = 0; b < B; ++b) {
            const bool cond = !cfg || b == 1;
            pool_.run(T, [&](size_t r) {
                float* dst = input.data() + (b * T + r) * NIN;
                std::memcpy(dst, x.data() + r * C, C * sizeof(float));
                std::memcpy(dst + C, incon.data() + r * C, C * sizeof(float));
                if (cond) std::memcpy(dst + 2 * C, mu.data() + r * dim, dim * sizeof(float));
                else std::fill(dst + 2 * C, dst + 2 * C + dim, 0.f);
            });
        }
        velocity(input, B, T, t, guidance, v);
        if (cfg)
            for (size_t i = 0; i < T * C; ++i) v[i] = v[i] + guidance * (v[T * C + i] - v[i]);
        if (chunk == 0) dump("hm_step_" + std::to_string(step - 1) + ".f32", v.data(), T * C);
        for (size_t i = 0; i < x.size(); ++i) x[i] += dt * v[i];
        t += dt;
        if (step < steps) dt = static_cast<float>(step + 1) / static_cast<float>(steps) - t;
    }
    for (int64_t f = 0; f < incontext; ++f)
        std::copy(incon.begin() + f * static_cast<int64_t>(C), incon.begin() + (f + 1) * static_cast<int64_t>(C), x.begin() + f * static_cast<int64_t>(C));
    dump("hm_latent_" + std::to_string(chunk) + ".f32", x.data(), x.size());
    return x;
}

std::vector<float> Codec::decode_stream(const std::vector<float>& lat, size_t T, int stream) {
    using namespace oobleck::ops;
    const size_t LH = c_.latent_hidden, C = c_.out_channels;
    // the stages' lengths and channels
    size_t maxf = T * LH, L = T, ch = c_.init_channel << c_.up_factors.size();
    maxf = std::max(maxf, L * ch);
    for (const UpBlock& b : dec_.blocks) {
        L *= b.s;
        maxf = std::max(maxf, L * b.cout);
    }
    const size_t M = 64;                                                   // zero rows before a stage (the causal convs')
    const size_t cap = maxf + (M + 8) * (c_.init_channel << c_.up_factors.size());
    avector<float> buf[4] = {avector<float>(cap), avector<float>(cap), avector<float>(cap), avector<float>(cap)};
    // a stage's row 0 in buffer i with ch channels, its margins zeroed
    const auto at = [&](int i, size_t rows, size_t c) {
        float* base = buf[i].data() + M * c;
        std::fill(buf[i].data(), base, 0.f);
        std::fill(base + rows * c, base + (rows + 8) * c, 0.f);
        return base;
    };
    const auto leaky = [&](float* p, size_t n, float slope) {
        pool_.run((n + 65535) / 65536, [&](size_t k) {
            for (size_t i = k * 65536; i < std::min(n, k * 65536 + 65536); ++i) p[i] = p[i] >= 0.f ? p[i] : p[i] * slope;
        });
    };
    // the latents, quantized: round(9 x) / 9
    int xi = 0;
    float* X = at(xi, T, LH);
    for (size_t t = 0; t < T; ++t)
        for (size_t d = 0; d < LH; ++d) X[t * LH + d] = std::round(lat[t * C + static_cast<size_t>(stream) * LH + d] * 9.0F) * (1.0F / 9.0F);
    // the input conv (kernel 5, padding 2)
    ch = c_.init_channel << c_.up_factors.size();
    L = T;
    {
        float* Y = at(1, L, ch);
        Conv c{};
        c.x = X;
        c.ldx = LH;
        for (size_t j = 0; j < c_.delay_kernel; ++j) c.off[j] = static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(c_.delay_kernel / 2);
        c.taps = c_.delay_kernel;
        c.cin = LH;
        c.w32 = dec_.in_conv.w.data();
        c.bias = dec_.in_conv.b.data();
        c.n = ch;
        c.rows = L;
        c.y = Y;
        c.ystep = ch;
        run(pool_, cisa_, {c});
        xi = 1;
    }
    for (const UpBlock& B : dec_.blocks) {
        // the transposed conv: a GEMM per output phase, input rows q and q - 1
        const int yi = (xi + 1) % 4, hi = (xi + 2) % 4, ti = (xi + 3) % 4;
        float* Xin = buf[xi].data() + M * B.cin;
        std::fill(buf[xi].data(), Xin, 0.f);
        const size_t L2 = L * B.s;
        float* Y = at(yi, L2, B.cout);
        std::vector<Conv> phases;
        for (size_t p = 0; p < B.s; ++p) {
            Conv c{};
            c.x = Xin;
            c.ldx = B.cin;
            c.off[0] = 0;
            c.off[1] = -1;
            c.taps = 2;
            c.cin = B.cin;
            c.w32 = B.phases[p].data();
            c.bias = B.b.data();
            c.n = B.cout;
            c.rows = L;
            c.y = Y + p * B.cout;
            c.ystep = B.s * B.cout;
            phases.push_back(c);
        }
        run(pool_, cisa_, phases);
        L = L2;
        ch = B.cout;
        // the residual units: x += leaky(conv2(leaky(conv1(x))))
        for (const Unit& U : B.units) {
            float* Hb = at(hi, L, ch);
            Conv c1{};
            c1.x = Y;
            c1.ldx = ch;
            for (size_t j = 0; j < c_.res_kernel; ++j)
                c1.off[j] = (static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(c_.res_kernel - 1)) * static_cast<ptrdiff_t>(U.dilation);
            c1.taps = c_.res_kernel;
            c1.cin = ch;
            c1.w32 = U.c1.w.data();
            c1.bias = U.c1.b.data();
            c1.n = ch;
            c1.rows = L;
            c1.y = Hb;
            c1.ystep = ch;
            run(pool_, cisa_, {c1});
            leaky(Hb, L * ch, U.s1);
            float* Tb = at(ti, L, ch);
            Conv c2{};
            c2.x = Hb;
            c2.ldx = ch;
            c2.off[0] = 0;
            c2.taps = 1;
            c2.cin = ch;
            c2.w32 = U.c2.w.data();
            c2.bias = U.c2.b.data();
            c2.n = ch;
            c2.rows = L;
            c2.y = Tb;
            c2.ystep = ch;
            run(pool_, cisa_, {c2});
            const float s2 = U.s2;
            pool_.run((L * ch + 65535) / 65536, [&](size_t k) {
                for (size_t i = k * 65536; i < std::min(L * ch, k * 65536 + 65536); ++i) {
                    const float v = Tb[i];
                    Y[i] += v >= 0.f ? v : v * s2;
                }
            });
        }
        xi = yi;
    }
    // each sample twice, the post conv (causal, kernel 7) and PReLU, the output conv (causal, kernel 7, one band), in
    // pieces of rows
    const float* Xf = buf[xi].data() + M * ch;
    std::fill(buf[xi].data(), buf[xi].data() + M * ch, 0.f);
    const size_t N = L * c_.num_samples, K = c_.default_kernel, piece = 65536;
    std::vector<float> out(N);
    avector<float> R((piece + 2 * K + 8) * ch), P((piece + K + 8) * ch);
    for (size_t a = 0; a < N; a += piece) {
        const size_t b = std::min(N, a + piece);
        // post-conv rows [a - (K - 1), b), repeat rows [a - 2 (K - 1), b)
        const int64_t p0 = static_cast<int64_t>(a) - static_cast<int64_t>(K - 1), r0 = p0 - static_cast<int64_t>(K - 1);
        const size_t rrows = static_cast<size_t>(static_cast<int64_t>(b) - r0);
        for (size_t i = 0; i < rrows; ++i) {
            const int64_t g = r0 + static_cast<int64_t>(i);
            float* dst = R.data() + i * ch;
            if (g < 0) std::fill(dst, dst + ch, 0.f);
            else std::memcpy(dst, Xf + static_cast<size_t>(g) / c_.num_samples * ch, ch * sizeof(float));
        }
        const size_t prows = static_cast<size_t>(static_cast<int64_t>(b) - p0);
        Conv c{};
        c.x = R.data() + (K - 1) * ch;                                    // post row p0 reads repeat rows p0 - 6 .. p0
        c.ldx = ch;
        for (size_t j = 0; j < K; ++j) c.off[j] = static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(K - 1);
        c.taps = K;
        c.cin = ch;
        c.w32 = dec_.post.w.data();
        c.bias = dec_.post.b.data();
        c.n = ch;
        c.rows = prows;
        c.y = P.data();
        c.ystep = ch;
        run(pool_, cisa_, {c});
        const float slope = dec_.post_slope;
        for (size_t i = 0; i < prows; ++i) {
            float* row = P.data() + i * ch;
            const int64_t g = p0 + static_cast<int64_t>(i);
            for (size_t k = 0; k < ch; ++k) row[k] = g < 0 ? 0.f : (row[k] >= 0.f ? row[k] : row[k] * slope);
        }
        // output row t reads post rows t - 6 .. t: P index t - p0 - 6 + j
        pool_.run((b - a + 4095) / 4096, [&](size_t k) {
            for (size_t t = a + k * 4096; t < std::min(b, a + k * 4096 + 4096); ++t) {
                float acc = dec_.out_b;
                for (size_t j = 0; j < K; ++j) {
                    const int64_t pi = static_cast<int64_t>(t) - p0 - static_cast<int64_t>(K - 1) + static_cast<int64_t>(j);
                    const float* row = P.data() + static_cast<size_t>(pi) * ch;
                    const float* w = dec_.out_w.data() + j * ch;
                    for (size_t cc = 0; cc < ch; ++cc) acc += row[cc] * w[cc];
                }
                out[t] = acc;
            }
        });
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------- the model

class HeartMuLa final : public Generator {
public:
    HeartMuLa(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, Options options)
        : g_(std::move(gp)), options_(options), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json mc = json::parse(text_of(g, "HeartMuLa-oss-3B/config.json"));
        const json gc = json::parse(text_of(g, "gen_config.json"));
        const json cc = json::parse(text_of(g, "HeartCodec-oss/config.json"));
        V_ = mc.at("audio_vocab_size").get<int64_t>();
        books_ = mc.at("audio_num_codebooks").get<size_t>();
        bos_ = gc.at("text_bos_id").get<int32_t>();
        eos_ = gc.at("text_eos_id").get<int32_t>();
        audio_eos_ = gc.at("audio_eos_id").get<int32_t>();
        empty_ = gc.at("empty_id").get<int32_t>();
        load_lm();
        const double lm_s = since(t0);
        // the codec
        codec_config_.dim = cc.at("dim").get<size_t>();
        codec_config_.codebook_size = cc.at("codebook_size").get<size_t>();
        codec_config_.codebook_dim = cc.at("codebook_dim").get<size_t>();
        codec_config_.quantizers = cc.at("num_quantizers").get<size_t>();
        codec_config_.head_dim = cc.at("attention_head_dim").get<size_t>();
        codec_config_.in_channels = cc.at("in_channels").get<size_t>();
        codec_config_.heads = cc.at("num_attention_heads").get<size_t>();
        codec_config_.layers = cc.at("num_layers").get<size_t>();
        codec_config_.layers_2 = cc.at("num_layers_2").get<size_t>();
        codec_config_.out_channels = cc.at("out_channels").get<size_t>();
        codec_config_.latent_hidden = cc.at("latent_hidden_dim").get<size_t>();
        codec_config_.init_channel = cc.at("init_channel").get<size_t>();
        codec_config_.num_samples = cc.at("num_samples").get<size_t>();
        codec_config_.default_kernel = cc.at("default_kernel_size").get<size_t>();
        codec_config_.delay_kernel = cc.at("delay_kernel_size").get<size_t>();
        codec_config_.res_kernel = cc.at("res_kernel_size").get<size_t>();
        codec_config_.bands = cc.at("num_bands").get<size_t>();
        codec_config_.sample_rate = cc.at("sample_rate").get<int>();
        codec_config_.up_factors = cc.at("upsample_factors").get<std::vector<size_t>>();
        codec_config_.up_kernels = cc.at("upsample_kernel_sizes").get<std::vector<size_t>>();
        if (codec_config_.quantizers != books_ || codec_config_.out_channels != 2 * codec_config_.latent_hidden || codec_config_.bands != 1)
            throw std::runtime_error("heartmula: an unsupported codec configuration");
        // the flow's blocks for the NPU: packed into the cache beside the file at the first load, in low memory mode too (a
        // song does not wait for it)
        if (options_.kernels) {
            try {
                flow_pack_ = heartmulanpu::ensure_pack(g, *options_.kernels);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "StrixFlow: heartmula: the codec's flow could not be packed for the NPU (%s); it runs on the CPU\n", e.what());
                options_.kernels = nullptr;
            }
        }
        if (!options_.low_memory) codec_ = std::make_unique<Codec>(pool_, g, codec_config_, options_, flow_pack_);
        else release_lm();
        tok_ = make_tokenizer(text_of(g, "tokenizer.json"));
        info_.model = "heartmula";
        info_.sample_rate = codec_config_.sample_rate;
        info_.channels = 2;
        info_.max_seconds = kMaxSeconds;
        info_.default_seconds = kDefaultSeconds;
        info_.default_steps = kDefaultSteps;
        info_.max_steps = kMaxSteps;
        info_.default_guidance = kDefaultGuidance;
        info_.tasks = 0;
        info_.sampling = 1 | 2;                                    // SF_SAMPLING_GUIDANCE | SF_SAMPLING_SCHEDULER
        if (timing())
            std::fprintf(stderr, "  timing heartmula: loaded in %.2f s (LM %.2f GB + decoder %.2f GB in %.2f s)\n", since(t0),
                         bb_.bytes() / 1e9, local_ ? local_->bytes() / 1e9 : 0.0, lm_s);
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const Plan p = plan(r);
        return static_cast<size_t>(p.max_frames + 1) * 3840 * 2;
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        const Plan p = plan(r);
        const auto t0 = Clock::now();
        if (progress && !progress("text", 0, 0)) throw Cancelled();
        uint64_t calls = 0;
        std::vector<int32_t> codes;
        double prefill_s = 0;
        const char* forced = std::getenv("STRIXFLOW_HEARTMULA_CODES");
        if (forced && *forced) {
            // a test hook: decode these codes ([frames][8] int32) instead of generating
            FILE* f = std::fopen(forced, "rb");
            if (!f) throw std::runtime_error(std::string("heartmula: cannot open ") + forced);
            int32_t v;
            while (std::fread(&v, 4, 1, f) == 1) codes.push_back(v);
            std::fclose(f);
            const char* c = std::getenv("STRIXFLOW_HEARTMULA_CALLS");
            calls = c ? std::strtoull(c, nullptr, 10) : 0;
        } else {
            // in low memory mode nothing stays loaded, however the frames end, or the load
            struct Release {
                HeartMuLa* model;
                ~Release() {
                    if (model) model->release_lm();
                }
            } const loaded{options_.low_memory ? this : nullptr};
            if (!backbone_) load_lm();
            const npu_lm::Times lm0 = npu_lm_ ? npu_lm_->times : npu_lm::Times{};
            codes = frames(p, r.seed, progress, calls, prefill_s);
            if (timing() && npu_lm_) std::fprintf(stderr, "  timing heartmula: %s\n", npu_lm::describe(npu_lm_->times, lm0).c_str());
        }
        const double ar_s = since(t0);
        const int64_t F = static_cast<int64_t>(codes.size() / books_);
        if (F < 1) throw std::runtime_error("heartmula: no frames were generated");
        dump("hm_codes.i32", codes.data(), codes.size());
        // the codec (loaded for the song in low memory)
        std::unique_ptr<Codec> owned;
        Codec* codec = codec_.get();
        if (!codec) {
            owned = std::make_unique<Codec>(pool_, *g_, codec_config_, options_, flow_pack_);
            codec = owned.get();
        }
        const auto t1 = Clock::now();
        double flow_s = 0, dec_s = 0;
        const std::array<double, 2> before = codec->npu_seconds();
        std::vector<float> audio = codec->detokenize(codes, F, p.steps, kCodecGuidance, r.seed, calls * offset_blocks(static_cast<uint64_t>(V_)), progress,
                                                     &flow_s, &dec_s);
        if (timing())
            std::fprintf(stderr, "  timing heartmula: %lld frames (%.1f s), prefill %.2f s, LM %.2f s (%.1f ms a frame), codec %.2f s (flow %.2f s, decode %.2f s)\n",
                         static_cast<long long>(F), F / 12.5, prefill_s, ar_s, 1000.0 * (ar_s - prefill_s) / std::max<int64_t>(1, F), since(t1), flow_s, dec_s);
        const std::array<double, 2> npu = codec->npu_seconds();
        if (timing() && npu[0] > before[0])
            std::fprintf(stderr, "  timing heartmula: of the flow's %.2f s its blocks at 1536 took the NPU %.2f s, those at 3072 %.2f s\n", flow_s,
                         npu[0] - before[0], npu[1] - before[1]);
        return audio;
    }

private:
    static constexpr size_t D = 3072;

    struct Plan {
        std::vector<int32_t> tags, lyrics;
        int64_t max_frames = 0;
        int steps = kDefaultSteps;
        float guidance = kDefaultGuidance;
    };

    std::vector<int32_t> encode(const std::string& text) {
        std::vector<int32_t> ids = tok_.encode(text);
        if (ids.empty() || ids.front() != bos_) ids.insert(ids.begin(), bos_);
        if (ids.back() != eos_) ids.push_back(eos_);
        return ids;
    }

    Plan plan(const Request& r) {
        if (r.task != 0) throw std::invalid_argument("HeartMuLa makes songs from tags and lyrics only (no source audio tasks)");
        if (blank(r.caption)) throw std::invalid_argument("HeartMuLa requires tags (the caption: comma-separated music tags)");
        if (blank(r.lyrics)) throw std::invalid_argument("HeartMuLa requires lyrics");
        if (r.steps < 0 || r.steps > kMaxSteps) throw std::invalid_argument("HeartMuLa's codec takes 1 to " + std::to_string(kMaxSteps) + " steps");
        if (!(r.seconds >= 0.f) || r.seconds > kMaxSeconds)
            throw std::invalid_argument("HeartMuLa makes songs of up to " + std::to_string(static_cast<int>(kMaxSeconds)) + " s");
        if (!(r.guidance >= 0.f)) throw std::invalid_argument("a negative guidance");
        Plan p;
        std::string tags = lowercase(r.caption);
        if (tags.size() < 5 || tags.compare(0, 5, "<tag>") != 0) tags = "<tag>" + tags;
        if (tags.size() < 6 || tags.compare(tags.size() - 6, 6, "</tag>") != 0) tags += "</tag>";
        p.tags = encode(tags);
        p.lyrics = encode(lowercase(r.lyrics));
        const float seconds = r.seconds > 0.f ? r.seconds : kDefaultSeconds;
        p.max_frames = static_cast<int64_t>(seconds * 1000.0F) / 80;
        p.steps = r.steps > 0 ? r.steps : kDefaultSteps;
        p.guidance = r.guidance > 0.f ? r.guidance : kDefaultGuidance;
        const int64_t prompt = static_cast<int64_t>(p.tags.size() + 1 + p.lyrics.size());
        if (prompt + p.max_frames + 1 > kMaxSeq)
            throw std::invalid_argument("HeartMuLa's tags, lyrics and song (" + std::to_string(prompt) + " tokens and " + std::to_string(p.max_frames) +
                                        " frames) do not fit its 8192 positions: shorten the lyrics or the song");
        return p;
    }

    // The language model: the backbone, the local decoder and their tables (held while kept; in low memory loaded for a
    // song's frames and released before the codec)
    void load_lm() {
        const gguf::File& g = *g_;
        // the backbone (llama-3B)
        cpu_decoder::Dims d;
        d.layers = 28;
        d.dim = D;
        d.ffn = 8192;
        d.heads = 24;
        d.kv_heads = 8;
        d.head_dim = 128;
        d.theta = 500000.0;
        d.eps = 1e-5f;
        d.rope_pairs = true;
        d.rope_inv = llama3_inv(d.head_dim, 500000.0F, 32.0F);
        bb_.d = d;
        bb_.layers.resize(d.layers);
        const std::string p = std::string(kMula) + "backbone.layers.";
        for (size_t l = 0; l < d.layers; ++l) {
            const std::string q = p + std::to_string(l) + ".";
            cpu_decoder::Layer& L = bb_.layers[l];
            L.in_norm = g.floats(q + "sa_norm.scale", D);
            L.post_norm = g.floats(q + "mlp_norm.scale", D);
            L.qkv = cpu_decoder::make_linear(pool_, g, {{q + "attn.q_proj.weight", d.qd()}, {q + "attn.k_proj.weight", d.kvd()}, {q + "attn.v_proj.weight", d.kvd()}}, D, true);
            L.o = cpu_decoder::make_linear(pool_, g, {{q + "attn.output_proj.weight", D}}, d.qd(), true);
            L.gate_up = cpu_decoder::make_linear(pool_, g, {{q + "mlp.w1.weight", d.ffn}, {q + "mlp.w3.weight", d.ffn}}, D, true);
            L.down = cpu_decoder::make_linear(pool_, g, {{q + "mlp.w2.weight", D}}, d.ffn, true);
        }
        bb_.norm = g.floats(std::string(kMula) + "backbone.norm.scale", D);
        bb_.embed = cpu_decoder::Embedding(g, std::string(kMula) + "text_embeddings.weight", D);
        bb_.d.vocab = bb_.embed.vocab;
        bb_.head = padded_linear(pool_, g.floats(std::string(kMula) + "codebook0_head.weight", static_cast<size_t>(V_) * D), static_cast<size_t>(V_), D);
        backbone_ = std::make_unique<cpu_decoder::Decoder>(bb_, pool_);
        // the backbone's frame steps on the NPU where the library has a program of its shape (npu_lm_set.hpp), a cache there
        // per sequence (two with guidance); the prompt, the head, the local decoder and the codec stay on the CPU. Not in
        // low memory mode: the NPU holds a second copy of the layers' weights.
        if (!options_.low_memory) npu_lm_ = npu_lm::attach_set(*backbone_, pool_, false, "heartmula");
        audio_emb_ = cpu_decoder::Embedding(g, std::string(kMula) + "audio_embeddings.weight", D);
        uncond_ = g.floats(std::string(kMula) + "unconditional_text_embedding.weight", D);
        muq_ = g.floats(std::string(kMula) + "muq_linear.bias", D);           // muq_linear of the zero reference
        local_ = std::make_unique<LocalDecoder>(pool_, g);
        if (local_->vocab() != static_cast<size_t>(V_)) throw std::runtime_error("heartmula: the decoder's heads are not the audio vocabulary");
    }

    void release_lm() {
        npu_lm_.reset();
        backbone_.reset();
        local_.reset();
        bb_ = cpu_decoder::Weights();
    }

    // The song's frames [frames][8]: audio.cpp's generate_heartmula_frames; *calls the sampler's draws
    std::vector<int32_t> frames(const Plan& p, uint64_t seed, const Progress& progress, uint64_t& calls, double& prefill_s) {
        const auto t0 = Clock::now();
        const bool cfg = p.guidance > 1.0F;
        const size_t B = cfg ? 2 : 1, P = p.tags.size() + 1 + p.lyrics.size(), Vp = bb_.head.out;
        const size_t muq_row = p.tags.size();
        // the prompt rows: cond (the text, the MuQ row) and uncond (the unconditional embedding)
        std::vector<cpu_decoder::KvCache> caches(B);
        std::vector<float> logits(B * Vp), hidden(B * D);
        {
            std::vector<float> x(P * D);
            for (size_t b = 0; b < B; ++b) {
                const bool uncond = cfg && b == 1;
                for (size_t i = 0; i < P; ++i) {
                    float* row = x.data() + i * D;
                    if (i == muq_row) std::copy(uncond ? uncond_.begin() : muq_.begin(), uncond ? uncond_.end() : muq_.end(), row);
                    else if (uncond) std::copy(uncond_.begin(), uncond_.end(), row);
                    else bb_.embed.row(i < muq_row ? p.tags[i] : p.lyrics[i - muq_row - 1], row);
                }
                if (b == 0) dump("hm_prompt_emb.f32", x.data(), x.size());
                caches[b].init(bb_.d.layers, bb_.d.kv_heads, bb_.d.head_dim, P + static_cast<size_t>(p.max_frames) + 2);
                backbone_->forward(caches[b], x.data(), P, logits.data() + b * Vp);
                std::memcpy(hidden.data() + b * D, x.data() + (P - 1) * D, D * sizeof(float));
            }
        }
        prefill_s = since(t0);
        dump("hm_logits0.f32", logits.data(), logits.size());
        dump("hm_hidden0.f32", hidden.data(), hidden.size());
        std::vector<int32_t> out, frame(books_);
        std::vector<float> row(B * D), emb(D), dl(B * local_->head_out());
        std::vector<LocalCache> lc(B);
        std::vector<float> scores, sorted, guided(static_cast<size_t>(V_));
        const auto sample = [&](const float* lg, size_t stride) {
            const float* src = lg;
            if (cfg) {
                for (int64_t v = 0; v < V_; ++v) guided[static_cast<size_t>(v)] = lg[stride + static_cast<size_t>(v)] + (lg[v] - lg[stride + static_cast<size_t>(v)]) * p.guidance;
                src = guided.data();
            }
            return sample_topk(src, V_, kTopK, kTemperature, seed, calls++, scores, sorted);
        };
        // one frame from the backbone's logits and final-normed rows
        const auto make_frame = [&] {
            frame[0] = sample(logits.data(), Vp);
            audio_emb_.row(frame[0], emb.data());
            for (size_t b = 0; b < B; ++b) {
                lc[b] = LocalCache{};
                std::memcpy(row.data() + b * D, hidden.data() + b * D, D * sizeof(float));
            }
            std::vector<float> dh(B * D);
            local_->step(B, row.data(), 0, lc, dh.data());
            for (size_t b = 0; b < B; ++b) std::memcpy(row.data() + b * D, emb.data(), D * sizeof(float));
            local_->step(B, row.data(), 1, lc, dh.data());
            local_->logits(B, dh.data(), 0, dl.data());
            for (size_t k = 1; k < books_; ++k) {
                frame[k] = sample(dl.data(), local_->head_out());
                if (k + 1 >= books_) break;
                audio_emb_.row(frame[k] + static_cast<int32_t>(k * static_cast<size_t>(V_)), emb.data());
                for (size_t b = 0; b < B; ++b) std::memcpy(row.data() + b * D, emb.data(), D * sizeof(float));
                local_->step(B, row.data(), k + 1, lc, dh.data());
                local_->logits(B, dh.data(), k, dl.data());
            }
        };
        const auto eos = [&] {
            for (const int32_t c : frame)
                if (c >= audio_eos_) return true;
            return false;
        };
        make_frame();
        out.insert(out.end(), frame.begin(), frame.end());
        std::vector<cpu_decoder::KvCache*> cp;
        for (auto& c : caches) cp.push_back(&c);
        avector<uint16_t> xb(B * (D + 32));
        for (int64_t f = 0; f < p.max_frames; ++f) {
            if (progress && f % 4 == 0 && !progress("step", static_cast<int>(f), static_cast<int>(p.max_frames))) throw Cancelled();
            // the next row: the sum of the frame's codes' embeddings, the same in both rows
            std::fill(row.begin(), row.end(), 0.f);
            for (size_t k = 0; k < books_; ++k) {
                audio_emb_.row(frame[k] + static_cast<int32_t>(k * static_cast<size_t>(V_)), emb.data());
                for (size_t e = 0; e < D; ++e) row[e] += emb[e];
            }
            for (size_t b = 1; b < B; ++b) std::memcpy(row.data() + b * D, row.data(), D * sizeof(float));
            backbone_->forward_rows(cp, row.data());
            for (size_t b = 0; b < B; ++b) {
                cpu_text::rms_row(row.data() + b * D, hidden.data() + b * D, D, bb_.norm.data(), bb_.d.eps);
                cpu_text::bf16_row(backbone_->isa(), hidden.data() + b * D, nullptr, 1.f, xb.data() + b * (D + 32), D);
            }
            cpu_decoder::gemm(pool_, backbone_->isa(), B, {{xb.data(), D + 32, &bb_.head, logits.data(), Vp, false}});
            make_frame();
            if (eos()) break;
            out.insert(out.end(), frame.begin(), frame.end());
        }
        return out;
    }

    std::shared_ptr<const gguf::File> g_;
    Options options_;
    Pool pool_;
    Info info_;
    cpu_decoder::Weights bb_;
    std::unique_ptr<cpu_decoder::Decoder> backbone_;
    std::shared_ptr<npu_lm::Model> npu_lm_;       // the backbone's frame steps on the NPU (null: they run on the CPU)
    cpu_decoder::Embedding audio_emb_;
    std::vector<float> uncond_, muq_;
    std::unique_ptr<LocalDecoder> local_;
    CodecConfig codec_config_;
    heartmulanpu::Pack flow_pack_;                // the flow's packed blocks (with options_.kernels)
    std::unique_ptr<Codec> codec_;
    Tokenizer tok_;
    int64_t V_ = 0;
    size_t books_ = 8;
    int32_t bos_ = 0, eos_ = 0, audio_eos_ = 0, empty_ = 0;
};

}  // namespace

bool is_heartmula(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"HeartMuLa-oss-3B/config.json", "HeartCodec-oss/config.json", "gen_config.json", "tokenizer.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("HeartMuLa-oss-3B/config.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.value("backbone_flavor", std::string()) != "llama-3B" || c.value("decoder_flavor", std::string()) != "llama-300M" ||
            c.value("audio_num_codebooks", 0) != 8)
            return no("its HeartMuLa configuration (" + c.value("backbone_flavor", std::string("?")) + " / " + c.value("decoder_flavor", std::string("?")) +
                      ") is not the 3B one this library runs");
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not HeartMuLa's: ") + e.what());
    }
    if (!g.has_tensor(std::string(kMula) + "backbone.layers.0.attn.q_proj.weight") || !g.has_tensor(std::string(kMula) + "audio_head"))
        return no("it has no HeartMuLa weights");
    return true;
}

std::unique_ptr<Generator> make_heartmula(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, Options options) {
    return std::make_unique<HeartMuLa>(std::move(g), make_tokenizer, options);
}

}  // namespace open_diffusion::music

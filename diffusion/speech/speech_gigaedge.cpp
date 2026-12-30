// GigaEdge TTS (ai-sage's GigaEdge models, MIT; audio.cpp's community gigaedge_tts family) from audio.cpp's GGUF:
// Russian speech in two voices from a VITS with a BERT front, all on the CPU in fp32 (the GGUF's weights are F32; a
// sentence is a few GFLOP). The port follows audio.cpp's community_models/gigaedge_tts (session.cpp, frontend.cpp,
// acoustic.cpp, text_models.cpp, the graphs of GigaEdge's ONNX files) step for step:
//
//   text        GigaEdge SDK's text stage, audio.cpp's copy in gigaedge/ (MIT): sentences of up to 400 characters at
//               speed 1 (fewer when slower), numbers, dates, units, abbreviations and Latin words read out, stress and
//               'ё' from its dictionaries and three small models (RoFormer for unknown words, DistilBERT and a
//               palette-coded BERT for homographs; here on the CPU), both spellings of a sentence: plain for BERT,
//               marked (the voice's alphabet, stressed vowels in upper case, '^' pauses) for the acoustic model
//   BERT        the WordPiece tokens through the embeddings and one encoder layer (the voice's layer_num), in windows
//               of 511; a pause model (3 convs with BatchNorm, a bidirectional LSTM) adds '^' after a word whose last
//               token gets a pause with probability above 0.7, before a letter
//   text        the marked symbols (blanks between them) through 5 relative-position attention layers (VITS) and the
//               speaker; a prosody head (the tokens query the text: 4 heads of 16) gives 5 features of 6 classes a
//               token, made into labels per symbol (the SDK's MakeProsodyLabels, question rules)
//   prior       the labels' embeddings beside the text, one more attention layer, a sentence vector (two GRUs over the
//               text and BERT); m and log s; the stochastic duration predictor in reverse (DDSConv, three rational-
//               quadratic spline flows, the affine flow) from noise * 0.4 of std::normal_distribution over
//               mt19937(seed); ceil(exp(w) * length scale) frames a symbol
//   flow        z = m + noise * exp(log s) * 0.2 (mt19937(seed + 1)), the reverse of 4 coupling layers (WaveNet of 4
//               layers, kernel 5) in windows of 32 frames, then 19, with 23 frames of look-ahead and the kernels'
//               left context carried from window to window (audio.cpp's streaming synthesis, whose result it is)
//   decoder     HiFi-GAN (upsampling 8 8 2 2, resblocks of kernels 3 7 11 and dilations 1 3 5) in windows of 32
//               frames that overlap by 13, every conv's left context carried: 256 samples a frame at 24 kHz, times
//               the voice's gain (17 - 20 dB), clamped to [-1, 1]; 0.5 s of silence between sentences (the
//               normalizer's)
// The seed counts up by two a sentence (its durations, its latents). Activations are [rows][channels]; the GEMMs are
// oobleck.hpp's fp32 ones, the recurrent layers double-accumulated as audio.cpp's.
#include "speech_gigaedge.hpp"

#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "oobleck.hpp"
#include "speech_stream.hpp"

#include "diffusion/speech/gigaedge/acoustic/prosody.h"
#include "diffusion/speech/gigaedge/acoustic/question_rules.h"
#include "diffusion/speech/gigaedge/acoustic/voice_config.h"
#include "diffusion/speech/gigaedge/acoustic/wordpiece.h"
#include "diffusion/speech/gigaedge/shim.h"
#include "diffusion/speech/gigaedge/text/english.h"
#include "diffusion/speech/gigaedge/text/latin.h"
#include "diffusion/speech/gigaedge/text/morph_dict.h"
#include "diffusion/speech/gigaedge/text/normalizer.h"
#include "diffusion/speech/gigaedge/text/sentence_splitter.h"
#include "diffusion/speech/gigaedge/text/stress.h"
#include "diffusion/speech/gigaedge/utf8.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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
namespace ops = oobleck::ops;
namespace sdk = gigaedge::sdk;
namespace vits = gigaedge::sdk::vits;

constexpr size_t kBertWindow = 511, kBert = 768, kChannels = 192, kPrior = 212, kFlowLayers = 4, kFlowState = 2;
constexpr size_t kMaxSymbols = 800;
constexpr int kSplineBins = 10;
constexpr int64_t kMaxFramesPerSymbol = 100;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }

// ---------------------------------------------------------------------------------------------------- the GEMM

// A conv as oobleck.hpp's fp32 GEMM: W [out][in][taps] packed in groups of 64 outputs, tap j reading input row m + off[j];
// the outputs padded to a multiple of 64 (the GEMM writes all of them).
struct G {
    ops::avector<float> w;
    std::vector<float> b;
    std::vector<ptrdiff_t> off;
    size_t cin = 0, n = 0, out = 0, taps = 1;
};

G pack(const std::vector<float>& W, const std::vector<float>& b, size_t out, size_t in, size_t k, std::vector<ptrdiff_t> off) {
    constexpr size_t P = ops::PANEL;
    if (W.size() != out * in * k || off.size() != k) throw std::runtime_error("GigaEdge TTS: a weight's shape is not the model's");
    G g;
    g.cin = in;
    g.out = out;
    g.taps = k;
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

// The layer normalization of ggml_norm (double sums) with a weight and a bias
void layer_norm(float* x, size_t n, const float* w, const float* b, float eps) {
    double mean = 0;
    for (size_t i = 0; i < n; ++i) mean += x[i];
    mean /= static_cast<double>(n);
    double var = 0;
    for (size_t i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    var /= static_cast<double>(n);
    const float m = static_cast<float>(mean), s = 1.0f / std::sqrt(static_cast<float>(var) + eps);
    for (size_t i = 0; i < n; ++i) x[i] = (x[i] - m) * s * w[i] + b[i];
}

// ONNX GRU (gates z, r, h; linear_before_reset = 1) over `steps` rows of `input` [steps, size]; the last hidden state.
std::vector<float> gru_last(const std::vector<float>& W, const std::vector<float>& R, const std::vector<float>& B, const float* input,
                            size_t steps, size_t size, size_t hidden) {
    std::vector<float> h(hidden, 0.f), xg(3 * hidden), hg(3 * hidden);
    for (size_t t = 0; t < steps; ++t) {
        const float* x = input + t * size;
        for (size_t row = 0; row < 3 * hidden; ++row) {
            const float* w = W.data() + row * size;
            double sum = B[row];
            for (size_t k = 0; k < size; ++k) sum += static_cast<double>(w[k]) * x[k];
            xg[row] = static_cast<float>(sum);
            const float* r = R.data() + row * hidden;
            double hs = B[3 * hidden + row];
            for (size_t k = 0; k < hidden; ++k) hs += static_cast<double>(r[k]) * h[k];
            hg[row] = static_cast<float>(hs);
        }
        for (size_t i = 0; i < hidden; ++i) {
            const float z = sigmoid(xg[i] + hg[i]);
            const float r = sigmoid(xg[hidden + i] + hg[hidden + i]);
            const float n = std::tanh(xg[2 * hidden + i] + r * hg[2 * hidden + i]);
            h[i] = (1.0f - z) * n + z * h[i];
        }
    }
    return h;
}

// ONNX LSTM (gates i, o, f, c) in one direction over [steps, size]; the hidden state of every step.
void lstm(const float* W, const float* R, const float* B, const float* input, size_t steps, size_t size, size_t hidden, bool reverse,
          float* out, size_t stride) {
    std::vector<float> h(hidden, 0.f), c(hidden, 0.f), gates(4 * hidden);
    for (size_t step = 0; step < steps; ++step) {
        const size_t t = reverse ? steps - 1 - step : step;
        const float* x = input + t * size;
        for (size_t row = 0; row < 4 * hidden; ++row) {
            double sum = static_cast<double>(B[row]) + B[4 * hidden + row];
            const float* w = W + row * size;
            for (size_t k = 0; k < size; ++k) sum += static_cast<double>(w[k]) * x[k];
            const float* r = R + row * hidden;
            for (size_t k = 0; k < hidden; ++k) sum += static_cast<double>(r[k]) * h[k];
            gates[row] = static_cast<float>(sum);
        }
        for (size_t k = 0; k < hidden; ++k) {
            const float in = sigmoid(gates[k]), o = sigmoid(gates[hidden + k]), f = sigmoid(gates[2 * hidden + k]);
            const float g = std::tanh(gates[3 * hidden + k]);
            c[k] = f * c[k] + in * g;
            h[k] = o * std::tanh(c[k]);
            out[t * stride + k] = h[k];
        }
    }
}

// The inverse rational-quadratic spline of the VITS stochastic duration predictor (10 bins, tail bound 5, linear tails)
float inverse_rational_quadratic(float input, const float* raw_widths, const float* raw_heights, const float* raw_derivatives) {
    constexpr int bins = kSplineBins;
    constexpr float bound = 5.0f, min_bin = 1.0e-3f, min_derivative = 1.0e-3f;
    if (input < -bound || input > bound) return input;
    const auto cumulative = [](const float* raw, float* edges) {
        float maximum = raw[0];
        for (int i = 1; i < bins; ++i) maximum = std::max(maximum, raw[i]);
        float values[bins];
        float sum = 0.0f;
        for (int i = 0; i < bins; ++i) {
            values[i] = std::exp(raw[i] - maximum);
            sum += values[i];
        }
        float running = 0.0f;
        edges[0] = -bound;
        for (int i = 0; i < bins; ++i) {
            running += min_bin + (1.0f - min_bin * bins) * values[i] / sum;
            edges[i + 1] = i + 1 == bins ? bound : 2.0f * bound * running - bound;
        }
    };
    float xe[bins + 1], ye[bins + 1], d[bins + 1];
    cumulative(raw_widths, xe);
    cumulative(raw_heights, ye);
    d[0] = 1.0f;
    d[bins] = 1.0f;
    for (int i = 1; i < bins; ++i) d[i] = min_derivative + std::log1p(std::exp(raw_derivatives[i - 1]));
    int bin = 0;
    for (int i = 0; i < bins; ++i) {
        const float edge = i + 1 == bins ? ye[bins] + 1.0e-6f : ye[i + 1];
        if (input >= edge) bin = i + 1;
    }
    bin = std::min(bin, bins - 1);
    const float width = xe[bin + 1] - xe[bin], height = ye[bin + 1] - ye[bin], delta = height / width;
    const float d0 = d[bin], d1 = d[bin + 1], shifted = input - ye[bin];
    const float a = shifted * (d0 + d1 - 2.0f * delta) + height * (delta - d0);
    const float b = height * d0 - shifted * (d0 + d1 - 2.0f * delta);
    const float c = -delta * shifted;
    const float disc = std::max(0.0f, b * b - 4.0f * a * c);
    const float root = (2.0f * c) / (-b - std::sqrt(disc));
    return root * width + xe[bin];
}

// ---------------------------------------------------------------------------------------------------- the networks

class Net {
public:
    Net(const gguf::File& g, cpu_text::Pool& pool) : g_(g), pool_(pool), isa_(ops::best_isa()) {}

    std::vector<float> f(const std::string& n) const { return g_.floats(n); }
    std::vector<float> f(const std::string& n, size_t count) const { return g_.floats(n, count); }
    std::vector<int64_t> shape(const std::string& n) const { return g_.tensor(n).shape; }
    bool has(const std::string& n) const { return g_.has_tensor(n); }

    // A Linear (W [out][in]) or a conv of kernel k (W [out][in][k]) with taps at offsets off
    G linear(const std::string& p, bool bias = true) const {
        const auto s = shape(p + ".weight");
        const size_t out = static_cast<size_t>(s.at(0));
        size_t in = 1;
        for (size_t i = 1; i < s.size(); ++i) in *= static_cast<size_t>(s[i]);
        return pack(f(p + ".weight"), bias ? f(p + ".bias", out) : std::vector<float>(), out, in, 1, {0});
    }
    G conv(const std::string& p, std::vector<ptrdiff_t> off, bool bias = true) const {
        const auto s = shape(p + ".weight");
        const size_t out = static_cast<size_t>(s.at(0)), in = static_cast<size_t>(s.at(1)), k = static_cast<size_t>(s.at(2));
        return pack(f(p + ".weight"), bias ? f(p + ".bias", out) : std::vector<float>(), out, in, k, std::move(off));
    }

    // y [rows][g.n] of x (row stride ldx; the rows its taps read readable)
    void gemm(const G& g, const float* x, size_t ldx, size_t rows, float* y, size_t ldy) const {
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
    // [rows][g.out], packed rows
    std::vector<float> apply(const G& g, const float* x, size_t ldx, size_t rows) const {
        std::vector<float> y(rows * g.n);
        gemm(g, x, ldx, rows, y.data(), g.n);
        if (g.n != g.out) {
            for (size_t m = 0; m < rows; ++m) std::memmove(y.data() + m * g.out, y.data() + m * g.n, g.out * 4);
            y.resize(rows * g.out);
        }
        return y;
    }
    // A conv of kernel k (offsets -k/2 .. k/2 times dil) over x [T][cin] with zeros outside
    std::vector<float> conv_zero(const G& g, const std::vector<float>& x, size_t T) const {
        ptrdiff_t lo = 0, hi = 0;
        for (const ptrdiff_t o : g.off) lo = std::min(lo, o), hi = std::max(hi, o);
        std::vector<float> in((T + static_cast<size_t>(hi - lo)) * g.cin, 0.f);
        std::copy(x.begin(), x.end(), in.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(-lo) * g.cin));
        return apply(g, in.data() + static_cast<size_t>(-lo) * g.cin, g.cin, T);
    }

    void norm_rows(float* x, size_t rows, size_t C, const std::vector<float>& w, const std::vector<float>& b, float eps) const {
        pool_.run(rows, [&](size_t t) { layer_norm(x + t * C, C, w.data(), b.data(), eps); });
    }

    // Softmax attention of q [Tq][ldq] to k [Tk][ldk], v [Tk][ldv], heads of d, scores times scale, into o [Tq][ldo];
    // rel (VITS): the relative keys and values [9][d] within 4 positions
    void attention(const float* q, size_t ldq, const float* k, size_t ldk, const float* v, size_t ldv, size_t Tq, size_t Tk, size_t heads,
                   size_t d, float scale, float* o, size_t ldo, const float* rk = nullptr, const float* rv = nullptr) const {
        pool_.run(Tq * heads, [&](size_t job) {
            const size_t i = job / heads, h = job % heads;
            const float* qi = q + i * ldq + h * d;
            thread_local std::vector<float> sc;
            sc.assign(Tk, 0.f);
            float mx = -INFINITY;
            for (size_t j = 0; j < Tk; ++j) {
                const float* kj = k + j * ldk + h * d;
                float s = 0.f;
                for (size_t e = 0; e < d; ++e) s += qi[e] * kj[e];
                s *= scale;
                if (rk) {
                    const int64_t off = static_cast<int64_t>(j) - static_cast<int64_t>(i);
                    if (off >= -4 && off <= 4) {
                        const float* r = rk + static_cast<size_t>(off + 4) * d;
                        float a = 0.f;
                        for (size_t e = 0; e < d; ++e) a += qi[e] * r[e];
                        s += a * scale;
                    }
                }
                sc[j] = s;
                mx = std::max(mx, s);
            }
            double z = 0;
            for (size_t j = 0; j < Tk; ++j) z += (sc[j] = std::exp(sc[j] - mx));
            const float inv = static_cast<float>(1.0 / z);
            float* out = o + i * ldo + h * d;
            std::fill(out, out + d, 0.f);
            for (size_t j = 0; j < Tk; ++j) {
                const float p = sc[j] * inv;
                const float* vj = v + j * ldv + h * d;
                for (size_t e = 0; e < d; ++e) out[e] += p * vj[e];
                if (rv) {
                    const int64_t off = static_cast<int64_t>(j) - static_cast<int64_t>(i);
                    if (off >= -4 && off <= 4) {
                        const float* r = rv + static_cast<size_t>(off + 4) * d;
                        for (size_t e = 0; e < d; ++e) out[e] += p * r[e];
                    }
                }
            }
        });
    }

    cpu_text::Pool& pool() const { return pool_; }

private:
    const gguf::File& g_;
    cpu_text::Pool& pool_;
    ops::Isa isa_;
};

// A post-LN BERT encoder layer (BERT, RoFormer, DistilBERT, Silero's BERT)
struct BertLayer {
    G q, k, v, o, f1, f2;
    std::vector<float> n1w, n1b, n2w, n2b;
};

BertLayer bert_layer(const Net& n, const std::string& q, const std::string& k, const std::string& v, const std::string& o, const std::string& n1,
                     const std::string& f1, const std::string& f2, const std::string& n2) {
    BertLayer l;
    l.q = n.linear(q);
    l.k = n.linear(k);
    l.v = n.linear(v);
    l.o = n.linear(o);
    l.f1 = n.linear(f1);
    l.f2 = n.linear(f2);
    l.n1w = n.f(n1 + ".weight");
    l.n1b = n.f(n1 + ".bias");
    l.n2w = n.f(n2 + ".weight");
    l.n2b = n.f(n2 + ".bias");
    return l;
}

// x [T][H] in place; rope (RoFormer): q and k turned per head of 16 by cos / sin [T][16] (pairs share an angle)
void run_bert(const Net& n, const BertLayer& l, std::vector<float>& x, size_t T, size_t H, size_t heads, float scale,
              const std::vector<float>* cos = nullptr, const std::vector<float>* sin = nullptr) {
    std::vector<float> q = n.apply(l.q, x.data(), H, T), k = n.apply(l.k, x.data(), H, T), v = n.apply(l.v, x.data(), H, T);
    const size_t d = H / heads;
    if (cos) {
        for (std::vector<float>* t : {&q, &k})
            for (size_t r = 0; r < T; ++r)
                for (size_t h = 0; h < heads; ++h) {
                    float* p = t->data() + r * H + h * d;
                    const float* c = cos->data() + r * d;
                    const float* s = sin->data() + r * d;
                    for (size_t i = 0; i < d; i += 2) {
                        const float a = p[i], b = p[i + 1];
                        p[i] = a * c[i] + (-b) * s[i];
                        p[i + 1] = b * c[i + 1] + a * s[i + 1];
                    }
                }
    }
    std::vector<float> ctx(T * H);
    n.attention(q.data(), H, k.data(), H, v.data(), H, T, T, heads, d, scale, ctx.data(), H);
    const std::vector<float> a = n.apply(l.o, ctx.data(), H, T);
    for (size_t i = 0; i < T * H; ++i) x[i] += a[i];
    n.norm_rows(x.data(), T, H, l.n1w, l.n1b, 1.0e-12f);
    std::vector<float> h = n.apply(l.f1, x.data(), H, T);
    for (float& e : h) e = gelu(e);
    const std::vector<float> y = n.apply(l.f2, h.data(), l.f1.out, T);
    for (size_t i = 0; i < T * H; ++i) x[i] += y[i];
    n.norm_rows(x.data(), T, H, l.n2w, l.n2b, 1.0e-12f);
}

// A VITS text encoder layer: relative-position self attention (window 4), LayerNorm, the FFN of two kernel-3 convs with
// ReLU, LayerNorm (eps 1e-5)
struct VitsLayer {
    G q, k, v, o, f1, f2;
    std::vector<float> rk, rv, n1g, n1b, n2g, n2b;
    size_t heads = 2;
};

VitsLayer vits_layer(const Net& n, const std::string& p, int layer, size_t heads) {
    const std::string l = std::to_string(layer);
    VitsLayer v;
    v.heads = heads;
    const std::string a = p + ".attn_layers." + l;
    v.q = n.linear(a + ".conv_q");
    v.k = n.linear(a + ".conv_k");
    v.v = n.linear(a + ".conv_v");
    v.o = n.linear(a + ".conv_o");
    v.rk = n.f(a + ".emb_rel_k");
    v.rv = n.f(a + ".emb_rel_v");
    v.f1 = n.conv(p + ".ffn_layers." + l + ".conv_1", {-1, 0, 1});
    v.f2 = n.conv(p + ".ffn_layers." + l + ".conv_2", {-1, 0, 1});
    v.n1g = n.f(p + ".norm_layers_1." + l + ".gamma");
    v.n1b = n.f(p + ".norm_layers_1." + l + ".beta");
    v.n2g = n.f(p + ".norm_layers_2." + l + ".gamma");
    v.n2b = n.f(p + ".norm_layers_2." + l + ".beta");
    return v;
}

void run_vits(const Net& n, const VitsLayer& l, std::vector<float>& x, size_t T, size_t C) {
    const size_t d = C / l.heads;
    const std::vector<float> q = n.apply(l.q, x.data(), C, T), k = n.apply(l.k, x.data(), C, T), v = n.apply(l.v, x.data(), C, T);
    std::vector<float> ctx(T * C);
    n.attention(q.data(), C, k.data(), C, v.data(), C, T, T, l.heads, d, 1.0f / std::sqrt(static_cast<float>(d)), ctx.data(), C,
                l.rk.data(), l.rv.data());
    const std::vector<float> a = n.apply(l.o, ctx.data(), C, T);
    for (size_t i = 0; i < T * C; ++i) x[i] += a[i];
    n.norm_rows(x.data(), T, C, l.n1g, l.n1b, 1.0e-5f);
    std::vector<float> h = n.conv_zero(l.f1, x, T);
    for (float& e : h) e = std::max(e, 0.f);
    const std::vector<float> y = n.conv_zero(l.f2, h, T);
    for (size_t i = 0; i < T * C; ++i) x[i] += y[i];
    n.norm_rows(x.data(), T, C, l.n2g, l.n2b, 1.0e-5f);
}

// The DDSConv of the duration predictor: 3 layers of a depthwise kernel-3 conv (dilations 1, 3, 9), LayerNorm, GELU,
// a 1x1 conv, LayerNorm, GELU, the residual
struct Dds {
    std::vector<float> sep[3], sepb[3], n1g[3], n1b[3], n2g[3], n2b[3];
    G pw[3];
};

Dds dds(const Net& n, const std::string& p) {
    Dds d;
    for (int l = 0; l < 3; ++l) {
        const std::string s = std::to_string(l);
        d.sep[l] = n.f(p + ".convs_sep." + s + ".weight");
        d.sepb[l] = n.f(p + ".convs_sep." + s + ".bias");
        d.n1g[l] = n.f(p + ".norms_1." + s + ".gamma");
        d.n1b[l] = n.f(p + ".norms_1." + s + ".beta");
        d.n2g[l] = n.f(p + ".norms_2." + s + ".gamma");
        d.n2b[l] = n.f(p + ".norms_2." + s + ".beta");
        d.pw[l] = n.linear(p + ".convs_1x1." + s);
    }
    return d;
}

void run_dds(const Net& n, const Dds& d, std::vector<float>& x, size_t T, size_t C) {
    for (int l = 0; l < 3; ++l) {
        const int64_t dil = l == 0 ? 1 : (l == 1 ? 3 : 9);
        std::vector<float> y(T * C);
        n.pool().run(T, [&](size_t t) {
            float* r = y.data() + t * C;
            for (size_t c = 0; c < C; ++c) {
                float s = 0.f;
                for (int64_t j = 0; j < 3; ++j) {
                    const int64_t at = static_cast<int64_t>(t) + (j - 1) * dil;
                    if (at >= 0 && at < static_cast<int64_t>(T)) s += d.sep[l][c * 3 + static_cast<size_t>(j)] * x[static_cast<size_t>(at) * C + c];
                }
                r[c] = s + d.sepb[l][c];
            }
            layer_norm(r, C, d.n1g[l].data(), d.n1b[l].data(), 1.0e-5f);
            for (size_t c = 0; c < C; ++c) r[c] = gelu(r[c]);
        });
        std::vector<float> z = n.apply(d.pw[l], y.data(), C, T);
        n.pool().run(T, [&](size_t t) {
            float* r = z.data() + t * C;
            layer_norm(r, C, d.n2g[l].data(), d.n2b[l].data(), 1.0e-5f);
            for (size_t c = 0; c < C; ++c) x[t * C + c] += gelu(r[c]);
        });
    }
}

// ---------------------------------------------------------------------------------------------------- the text models

// The neural models of the text stage behind the SDK's model interface (text_models.cpp): the stress of unknown
// words (stress.onnx, RoFormer), the homographs (homographs.onnx, Silero's palette-coded BERT; homographs2.onnx,
// DistilBERT)
class TextModels {
public:
    explicit TextModels(const Net& n) : n_(n) {
        if (n.has("ts.classifier.weight")) {
            stress_.emb = n.f("ts.roformer.embeddings.word_embeddings.weight");
            stress_.type = n.f("ts.roformer.embeddings.token_type_embeddings.weight");
            stress_.lnw = n.f("ts.roformer.embeddings.LayerNorm.weight");
            stress_.lnb = n.f("ts.roformer.embeddings.LayerNorm.bias");
            for (int l = 0; l < 4; ++l) {
                const std::string p = "ts.roformer.encoder.layer." + std::to_string(l) + ".";
                stress_.layers.push_back(bert_layer(n, p + "attention.self.query", p + "attention.self.key", p + "attention.self.value",
                                                    p + "attention.output.dense", p + "attention.output.LayerNorm", p + "intermediate.dense",
                                                    p + "output.dense", p + "output.LayerNorm"));
            }
            stress_.head = n.linear("ts.classifier");
            stress_.positions = n.f("ts.roformer.encoder.embed_positions.weight");
            files_.push_back("stress.onnx");
        }
        if (n.has("th2.classifier.weight")) {
            const std::string p = "th2.distilbert.";
            pairs_.emb = n.f(p + "embeddings.word_embeddings.weight");
            pairs_.pos = n.f(p + "embeddings.position_embeddings.weight");
            pairs_.lnw = n.f(p + "embeddings.LayerNorm.weight");
            pairs_.lnb = n.f(p + "embeddings.LayerNorm.bias");
            for (int l = 0; l < 3; ++l) {
                const std::string q = p + "transformer.layer." + std::to_string(l) + ".";
                pairs_.layers.push_back(bert_layer(n, q + "attention.q_lin", q + "attention.k_lin", q + "attention.v_lin", q + "attention.out_lin",
                                                   q + "sa_layer_norm", q + "ffn.lin1", q + "ffn.lin2", q + "output_layer_norm"));
            }
            pairs_.pre = n.linear("th2.pre_classifier");
            pairs_.head = n.linear("th2.classifier");
            files_.push_back("homographs2.onnx");
        }
        if (n.has("th.embedding_codes")) {
            const std::string p = "th.bert.";
            marked_.pos = n.f(p + "embeddings.position_embeddings.weight");
            marked_.type = n.f(p + "embeddings.token_type_embeddings.weight");
            marked_.lnw = n.f(p + "embeddings.LayerNorm.weight");
            marked_.lnb = n.f(p + "embeddings.LayerNorm.bias");
            for (int l = 0; l < 3; ++l) {
                const std::string q = p + "encoder.layer." + std::to_string(l) + ".";
                marked_.layers.push_back(bert_layer(n, q + "attention.self.query", q + "attention.self.key", q + "attention.self.value",
                                                    q + "attention.output.dense", q + "attention.output.LayerNorm", q + "intermediate.dense",
                                                    q + "output.dense", q + "output.LayerNorm"));
            }
            marked_.palette = n.f("th.embedding_palette");
            marked_.clf0w = n.f("th.homo_clf.0.weight");
            marked_.clf0b = n.f("th.homo_clf.0.bias");
            marked_.clf3w = n.f("th.homo_clf.3.weight");
            marked_.clf3b = n.f("th.homo_clf.3.bias");
            files_.push_back("homographs.onnx");
        }
    }

    void set_codes(const int8_t* codes, size_t count) { codes_.assign(codes, codes + count); }
    const std::vector<std::string>& files() const { return files_; }

    sdk::InterpreterPtr make(const std::string& file) {
        using DT = sdk::Tensor::DataType;
        const auto i64 = [](const char* name, std::vector<int> shape) { return std::make_shared<sdk::Tensor>(name, DT::INT64, std::move(shape)); };
        const auto f32 = [](const char* name, std::vector<int> shape) { return std::make_shared<sdk::Tensor>(name, DT::FLOAT32, std::move(shape)); };
        if (file == "stress.onnx" && !stress_.layers.empty())
            return std::make_shared<sdk::Interpreter>(
                std::vector<sdk::TensorPtr>{i64("input_ids", {1, 1}), i64("attention_mask", {1, 1}), i64("token_type_ids", {1, 1})},
                std::vector<sdk::TensorPtr>{f32("logits", {1, 1, 3})}, [this](sdk::Interpreter& m) { run_stress(m); });
        if (file == "homographs2.onnx" && !pairs_.layers.empty())
            return std::make_shared<sdk::Interpreter>(std::vector<sdk::TensorPtr>{i64("input_ids", {1, 1}), i64("attention_mask", {1, 1})},
                                                      std::vector<sdk::TensorPtr>{f32("logits", {1, 2})}, [this](sdk::Interpreter& m) { run_pairs(m); });
        if (file == "homographs.onnx" && !marked_.layers.empty())
            return std::make_shared<sdk::Interpreter>(
                std::vector<sdk::TensorPtr>{i64("input_ids", {1, 1}), i64("homo_start_ids", {1}), i64("homo_end_ids", {1})},
                std::vector<sdk::TensorPtr>{f32("logits", {1, 1})}, [this](sdk::Interpreter& m) { run_marked(m); });
        return nullptr;
    }

private:
    struct Stress {
        std::vector<float> emb, type, lnw, lnb, positions;
        std::vector<BertLayer> layers;
        G head;
    };
    struct Pairs {
        std::vector<float> emb, pos, lnw, lnb;
        std::vector<BertLayer> layers;
        G pre, head;
    };
    struct Marked {
        std::vector<float> pos, type, lnw, lnb, palette, clf0w, clf0b, clf3w, clf3b;
        std::vector<BertLayer> layers;
    };

    void run_stress(sdk::Interpreter& model) {
        const auto ids = model.Input("input_ids");
        const int64_t rows = ids->GetShape().at(0), T = ids->GetShape().at(1);
        const size_t H = 128;
        if (static_cast<size_t>(T) * 16 > stress_.positions.size()) throw std::runtime_error("GigaEdge TTS stress model: the word is longer than the positions");
        auto logits = model.Output("logits");
        logits->Resize({static_cast<int>(rows), static_cast<int>(T), 3});
        std::vector<float> cos(static_cast<size_t>(16 * T)), sin(static_cast<size_t>(16 * T));
        for (int64_t t = 0; t < T; ++t) {
            const float* row = stress_.positions.data() + t * 16;
            for (int64_t i = 0; i < 8; ++i) {
                sin[static_cast<size_t>(t * 16 + 2 * i)] = sin[static_cast<size_t>(t * 16 + 2 * i + 1)] = row[i];
                cos[static_cast<size_t>(t * 16 + 2 * i)] = cos[static_cast<size_t>(t * 16 + 2 * i + 1)] = row[8 + i];
            }
        }
        for (int64_t r = 0; r < rows; ++r) {
            std::vector<float> x(static_cast<size_t>(T) * H);
            for (int64_t t = 0; t < T; ++t) {
                const int64_t id = ids->Int64Data()[r * T + t];
                if (id < 0 || static_cast<size_t>(id) * H >= stress_.emb.size()) throw std::runtime_error("GigaEdge TTS stress model: a token id is out of the table");
                for (size_t c = 0; c < H; ++c) x[static_cast<size_t>(t) * H + c] = stress_.emb[static_cast<size_t>(id) * H + c] + stress_.type[c];
            }
            n_.norm_rows(x.data(), static_cast<size_t>(T), H, stress_.lnw, stress_.lnb, 1.0e-12f);
            for (const BertLayer& l : stress_.layers) run_bert(n_, l, x, static_cast<size_t>(T), H, 8, 0.25f, &cos, &sin);
            const std::vector<float> out = n_.apply(stress_.head, x.data(), H, static_cast<size_t>(T));
            std::copy(out.begin(), out.end(), logits->FloatData() + r * T * 3);
        }
    }

    void run_pairs(sdk::Interpreter& model) {
        const auto ids = model.Input("input_ids");
        const auto mask = model.Input("attention_mask");
        const int64_t rows = ids->GetShape().at(0), T = ids->GetShape().at(1);
        const size_t H = 264;
        auto logits = model.Output("logits");
        logits->Resize({static_cast<int>(rows), 2});
        for (int64_t r = 0; r < rows; ++r) {
            int64_t length = 0;
            for (int64_t t = 0; t < T; ++t) length = mask->Int64Data()[r * T + t] != 0 ? t + 1 : length;
            length = std::max<int64_t>(length, 1);
            if (static_cast<size_t>(length) * H > pairs_.pos.size()) throw std::runtime_error("GigaEdge TTS homograph model: the row is longer than the positions");
            std::vector<float> x(static_cast<size_t>(length) * H);
            for (int64_t t = 0; t < length; ++t) {
                const int64_t id = ids->Int64Data()[r * T + t];
                if (id < 0 || static_cast<size_t>(id) * H >= pairs_.emb.size()) throw std::runtime_error("GigaEdge TTS homograph model: a token id is out of the table");
                for (size_t c = 0; c < H; ++c)
                    x[static_cast<size_t>(t) * H + c] = pairs_.emb[static_cast<size_t>(id) * H + c] + pairs_.pos[static_cast<size_t>(t) * H + c];
            }
            n_.norm_rows(x.data(), static_cast<size_t>(length), H, pairs_.lnw, pairs_.lnb, 1.0e-12f);
            for (const BertLayer& l : pairs_.layers)
                run_bert(n_, l, x, static_cast<size_t>(length), H, 12, 1.0f / std::sqrt(static_cast<float>(H / 12)));
            std::vector<float> h = n_.apply(pairs_.pre, x.data(), H, 1);
            for (float& e : h) e = std::max(e, 0.f);
            const std::vector<float> out = n_.apply(pairs_.head, h.data(), H, 1);
            logits->FloatData()[r * 2] = out[0];
            logits->FloatData()[r * 2 + 1] = out[1];
        }
    }

    void run_marked(sdk::Interpreter& model) {
        const auto ids = model.Input("input_ids");
        const auto starts = model.Input("homo_start_ids");
        const auto ends = model.Input("homo_end_ids");
        const int64_t rows = ids->GetShape().at(0), T = ids->GetShape().at(1);
        const size_t H = 312;
        auto logits = model.Output("logits");
        logits->Resize({static_cast<int>(rows), 1});
        const int64_t table_rows = static_cast<int64_t>(codes_.size() / H);
        if (static_cast<size_t>(T) * H > marked_.pos.size()) throw std::runtime_error("GigaEdge TTS homograph model: the row is longer than the positions");
        for (int64_t r = 0; r < rows; ++r) {
            std::vector<float> x(static_cast<size_t>(T) * H);
            for (int64_t t = 0; t < T; ++t) {
                const int64_t id = ids->Int64Data()[r * T + t];
                if (id < 0 || id >= table_rows) throw std::runtime_error("GigaEdge TTS homograph model: token id out of the table");
                for (size_t c = 0; c < H; ++c) {
                    const int code = static_cast<int>(codes_[static_cast<size_t>(id) * H + c]) + 128;
                    x[static_cast<size_t>(t) * H + c] = (marked_.palette.at(static_cast<size_t>(code)) + marked_.type[c]) + marked_.pos[static_cast<size_t>(t) * H + c];
                }
            }
            n_.norm_rows(x.data(), static_cast<size_t>(T), H, marked_.lnw, marked_.lnb, 1.0e-12f);
            for (const BertLayer& l : marked_.layers) run_bert(n_, l, x, static_cast<size_t>(T), H, 12, 1.0f / std::sqrt(static_cast<float>(H / 12)));
            const int64_t start = starts->Int64Data()[r], end = ends->Int64Data()[r];
            if (start < 0 || start >= T || end > T) throw std::runtime_error("GigaEdge TTS homograph model: marker out of the row");
            std::vector<float> features(2 * H, 0.f);
            std::copy_n(x.data() + start * static_cast<int64_t>(H), H, features.data());
            const int64_t count = end - (start + 1);
            for (int64_t t = start + 1; t < end; ++t)
                for (size_t c = 0; c < H; ++c) features[H + c] += x[static_cast<size_t>(t) * H + c];
            for (size_t c = 0; c < H; ++c) features[H + c] = count > 0 ? features[H + c] / static_cast<float>(count) : std::nanf("");
            const size_t hidden = marked_.clf0b.size();
            double logit = marked_.clf3b.at(0);
            for (size_t o = 0; o < hidden; ++o) {
                double sum = marked_.clf0b[o];
                for (size_t k = 0; k < 2 * H; ++k) sum += static_cast<double>(marked_.clf0w[o * 2 * H + k]) * features[k];
                logit += static_cast<double>(marked_.clf3w[o]) * std::max(0.0, sum);
            }
            logits->FloatData()[r] = static_cast<float>(logit);
        }
    }

    const Net& n_;
    Stress stress_;
    Pairs pairs_;
    Marked marked_;
    std::vector<int8_t> codes_;
    std::vector<std::string> files_;
};

// ---------------------------------------------------------------------------------------------------- the model

constexpr const char* kTextFiles[] = {
    "abbreviations.tsv", "e_to_eh.tsv", "english.dict", "government.tsv", "homographs.dict", "homographs.tsv", "homographs2_vocab.txt",
    "homographs_priors.tsv", "homographs_variants.tsv", "homographs_vocab.txt", "hyphen.tsv", "no_pause_words.txt", "nouns.tsv",
    "readings.tsv", "stress.dict", "stress_overrides.tsv", "stress_vocab.txt", "units.tsv", "words.tsv", "yo_extra.tsv",
};

class GigaEdgeModel final : public NeuTts {
public:
    explicit GigaEdgeModel(std::shared_ptr<const gguf::File> gp)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))), n_(*g_, pool_), text_(n_) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        // the package: voices, the voice's constants, the BERT vocabulary, the question rules, the text stage's files
        const json config = json::parse(text_of(g, "config.json"));
        if (config.value("format", std::string()) != "gigaedge_tts_v1") throw std::runtime_error("GigaEdge TTS requires a gigaedge_tts_v1 config");
        for (const auto& [name, row] : config.at("voices").items()) voices_.emplace_back(name, row.get<int64_t>());
        std::sort(voices_.begin(), voices_.end());
        default_voice_ = config.value("default_voice", std::string("voice_1"));
        voice_json_ = text_of(g, "voice.json");
        voice_ = vits::ParseVoiceConfig(voice_json_, "voice.json");
        // the streaming windows (voice.json's cpu_vits_configuration; audio.cpp's defaults otherwise)
        {
            const json vj = json::parse(voice_json_);
            if (vj.contains("cpu_vits_configuration")) {
                const json& s = vj.at("cpu_vits_configuration");
                num_frames_ = s.at("num_frames").get<int64_t>();
                flow_overlap_ = s.at("flow_overlap").get<int64_t>();
                decoder_overlap_ = s.at("decoder_overlap").get<int64_t>();
            }
            if (num_frames_ <= decoder_overlap_ || decoder_overlap_ < 0 || flow_overlap_ < 0 || voice_.sample_rate <= 0)
                throw std::runtime_error("GigaEdge TTS voice.json does not describe a supported voice");
        }
        wordpiece_.emplace(text_of(g, "bert_vocab.txt"));
        if (voice_.use_question_rules) {
            if (!g.has_file("question_rules.json")) throw std::runtime_error("GigaEdge TTS: the voice uses question rules, the package has none");
            question_rules_.emplace(text_of(g, "question_rules.json"), "question_rules.json");
        }
        if (g.has_tensor("th.embedding_codes")) {
            const gguf::Tensor& t = g.tensor("th.embedding_codes");
            if (t.type != 24) throw std::runtime_error("GigaEdge TTS: th.embedding_codes is not int8");   // GGML_TYPE_I8
            text_.set_codes(reinterpret_cast<const int8_t*>(g.data(t)), static_cast<size_t>(t.count()));
        }
        reader_ = std::make_shared<sdk::FileMapReader>();
        for (const char* name : kTextFiles) {
            const std::string id = std::string("text/") + name;
            if (g.has_file(id)) reader_->add(id, g.file(id));
        }
        for (const std::string& model : text_.files()) reader_->add_model("text/" + model);
        reader_->set_model_factory([this](const std::string& path) { return text_.make(path.substr(path.rfind('/') + 1)); });

        // BERT (the voice's layer_num: one layer) and the pause model
        bert_emb_ = n_.f("bert.embeddings.word_embeddings.weight");
        bert_pos_ = n_.f("bert.embeddings.position_embeddings.weight");
        bert_type_ = n_.f("bert.embeddings.token_type_embeddings.weight");
        bert_lnw_ = n_.f("bert.embeddings.LayerNorm.weight");
        bert_lnb_ = n_.f("bert.embeddings.LayerNorm.bias");
        {
            const std::string p = "bert.encoder.layer.0.";
            bert_ = bert_layer(n_, p + "attention.self.query", p + "attention.self.key", p + "attention.self.value", p + "attention.output.dense",
                               p + "attention.output.LayerNorm", p + "intermediate.dense", p + "output.dense", p + "output.LayerNorm");
        }
        for (int l = 1; l <= 3; ++l) {
            const std::string s = std::to_string(l);
            pp_conv_[l - 1] = n_.conv("pp.conv" + s, {-1, 0, 1});
            const std::vector<float> var = n_.f("pp.bn" + s + ".running_var"), w = n_.f("pp.bn" + s + ".weight");
            pp_mean_[l - 1] = n_.f("pp.bn" + s + ".running_mean");
            pp_bias_[l - 1] = n_.f("pp.bn" + s + ".bias");
            pp_scale_[l - 1].resize(var.size());
            for (size_t c = 0; c < var.size(); ++c) pp_scale_[l - 1][c] = w[c] / std::sqrt(var[c] + 1.0e-5f);
        }
        lstm_w_ = n_.f("pp.LSTM_18.W");
        lstm_r_ = n_.f("pp.LSTM_18.R");
        lstm_b_ = n_.f("pp.LSTM_18.B");
        pause_w_ = n_.f("pp.linear.weight");
        pause_b_ = n_.f("pp.linear.bias");

        // the text encoder and the prosody head
        tq_emb_ = n_.f("tq.emb.weight");
        for (int l = 0; l < 5; ++l) tq_layers_.push_back(vits_layer(n_, "tq.encoder", l, 2));
        tq_spk_ = n_.f("tq.emb_g.weight");
        tq_cond_ = n_.linear("tq.cond");
        qf_bert_ = n_.linear("tq.qf0.bert_to_hidden.0");
        qf_text_ = n_.linear("tq.qf0.text_to_hidden.0");
        {
            const std::vector<float> w = n_.f("tq.qf0.cross_attn.in_proj_weight", 192 * 64), b = n_.f("tq.qf0.cross_attn.in_proj_bias", 192);
            for (int part = 0; part < 3; ++part)
                qf_in_[part] = pack(std::vector<float>(w.begin() + part * 64 * 64, w.begin() + (part + 1) * 64 * 64),
                                    std::vector<float>(b.begin() + part * 64, b.begin() + (part + 1) * 64), 64, 64, 1, {0});
        }
        qf_out_ = n_.linear("tq.qf0.cross_attn.out_proj");
        for (int f = 0; f < 5; ++f) qf_lin_[f] = n_.linear("tq.qf0.linears." + std::to_string(f));

        // the prior, the duration predictor
        for (int f = 0; f < 5; ++f) q_emb_[f] = n_.f("ft.enc_p.qf0.q_embeddings." + std::to_string(f) + ".weight");
        q_block_ = vits_layer(n_, "ft.enc_p.q_conditional_block", 0, 2);
        gru_text_w_ = n_.f("ft.enc_p.bert_tp.gru.GRU.W");
        gru_text_r_ = n_.f("ft.enc_p.bert_tp.gru.GRU.R");
        gru_text_b_ = n_.f("ft.enc_p.bert_tp.gru.GRU.B");
        gru_bert_w_ = n_.f("ft.enc_p.bert_tp.bert_gru.GRU.W");
        gru_bert_r_ = n_.f("ft.enc_p.bert_tp.bert_gru.GRU.R");
        gru_bert_b_ = n_.f("ft.enc_p.bert_tp.bert_gru.GRU.B");
        tp_w_ = n_.f("ft.enc_p.bert_tp.linear.weight");
        tp_b_ = n_.f("ft.enc_p.bert_tp.linear.bias");
        enc_proj_ = n_.linear("ft.enc_p.proj");
        ft_spk_ = n_.f("ft.emb_g.weight");
        dp_pre_ = n_.linear("ft.dp.pre");
        dp_cond_ = n_.linear("ft.dp.cond");
        dp_convs_ = dds(n_, "ft.dp.convs");
        dp_proj_ = n_.linear("ft.dp.proj");
        for (const int flow : {7, 5, 3}) {
            const std::string p = "ft.dp.flows." + std::to_string(flow);
            DpFlow d;
            d.pre_w = n_.f(p + ".pre.weight", kPrior);
            d.pre_b = n_.f(p + ".pre.bias", kPrior);
            d.convs = dds(n_, p + ".convs");
            d.proj = n_.linear(p + ".proj");
            dp_flows_.push_back(std::move(d));
        }
        {
            const std::vector<float> mean = n_.f("ft.dp.flows.0.m"), log_scale = n_.f("ft.dp.flows.0.Exp.0");
            affine_mean_ = mean.at(0);
            affine_scale_ = std::exp(log_scale.at(0));
        }

        // the flow
        fl_spk_ = n_.f("fl.emb_g.weight");
        for (const int flow : {6, 4, 2, 0}) {
            const std::string p = "fl.flow.flows." + std::to_string(flow);
            Coupling c;
            c.pre = n_.linear(p + ".pre");
            c.post = n_.linear(p + ".post");
            const std::vector<float> cw = n_.f(p + ".enc.cond_layer.weight"), cb = n_.f(p + ".enc.cond_layer.bias");
            c.cond_w = cw;
            c.cond_b = cb;
            for (size_t l = 0; l < kFlowLayers; ++l) {
                c.in[l] = n_.conv(p + ".enc.in_layers." + std::to_string(l), {0, 1, 2, 3, 4});
                c.res[l] = n_.linear(p + ".enc.res_skip_layers." + std::to_string(l));
            }
            couplings_.push_back(std::move(c));
        }

        // the decoder
        dc_spk_ = n_.f("dc.emb_g.weight");
        dc_cond_ = n_.linear("dc.dec.cond");
        dc_pre_ = streaming(n_, "dc.dec.conv_pre", 1, true);
        const int strides[4] = {8, 8, 2, 2};
        for (int s = 0; s < 4; ++s) {
            Up u;
            const std::string p = "dc.dec.ups." + std::to_string(s);
            const auto sh = n_.shape(p + ".weight");
            u.cin = static_cast<size_t>(sh.at(0));
            u.cout = static_cast<size_t>(sh.at(1));
            u.k = static_cast<size_t>(sh.at(2));
            u.stride = static_cast<size_t>(strides[s]);
            const std::vector<float> w = n_.f(p + ".weight");
            u.bias = n_.f(p + ".bias");
            // per output phase r: taps m with kernel index r + m * stride, reading input row q0 - m
            for (size_t r = 0; r < u.stride; ++r) {
                const size_t taps = (u.k - r + u.stride - 1) / u.stride;
                std::vector<float> W(u.cout * u.cin * taps);
                std::vector<ptrdiff_t> off;
                for (size_t m = 0; m < taps; ++m) {
                    off.push_back(-static_cast<ptrdiff_t>(m));
                    for (size_t o = 0; o < u.cout; ++o)
                        for (size_t i = 0; i < u.cin; ++i) W[(o * u.cin + i) * taps + m] = w[(i * u.cout + o) * u.k + r + m * u.stride];
                }
                u.phase.push_back(pack(W, {}, u.cout, u.cin, taps, off));
            }
            ups_.push_back(std::move(u));
            for (int b = 0; b < 3; ++b) {
                const std::string rb = "dc.dec.resblocks." + std::to_string(s * 3 + b);
                const int dil[3] = {1, 3, 5};
                Res r;
                for (int c = 0; c < 3; ++c) {
                    r.c1[c] = streaming(n_, rb + ".convs1." + std::to_string(c), dil[c], true);
                    r.c2[c] = streaming(n_, rb + ".convs2." + std::to_string(c), 1, true);
                }
                res_.push_back(std::move(r));
            }
        }
        dc_post_ = streaming(n_, "dc.dec.conv_post", 1, false);

        info_.model = "gigaedge_tts";
        info_.sample_rate = static_cast<int>(voice_.sample_rate);
        info_.flags = kPresets | kSpeed | kLanguage;
        for (const auto& v : voices_) info_.voices += (info_.voices.empty() ? "" : "\n") + v.first;
        info_.languages = "ru";
        info_.default_voice = default_voice_;
        if (timing()) std::fprintf(stderr, "  timing gigaedge: loaded in %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const Plan& p = plan(r);
        // the sentences' frames are known only after their durations: the most the text can take
        size_t symbols = 0;
        for (const auto& s : p.sentences) symbols += s.text.size();
        return (symbols * 2 + 1) * static_cast<size_t>(kMaxFramesPerSymbol) * 256 + p.sentences.size() * static_cast<size_t>(voice_.sample_rate) * 5;
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        const Plan& p = plan(r);
        const auto t0 = Clock::now();
        const float gain = std::pow(10.0f, (voice_.gain_db - 20.0f) / 20.0f);
        const float letter_scale = voice_.length_scale / p.speed, other_scale = 1.0f / p.speed;
        Output out(r, static_cast<int>(voice_.sample_rate), live_rate_, 0.1);
        int pause_ms = 0;
        uint32_t seed = p.seed;
        double t_front = 0, t_bert = 0, t_text = 0, t_prior = 0, t_wave = 0;
        const auto sentences = p.sentences;
        for (size_t si = 0; si < sentences.size(); ++si) {
            if (progress && !progress("step", static_cast<int>(si), static_cast<int>(sentences.size()))) throw Cancelled();
            auto at = Clock::now();
            const auto lap = [&at]() {
                const double s = since(at);
                at = Clock::now();
                return s;
            };
            const FrontendPrepared prepared = prepare(sentences[si].text);
            auto symbols = vits::EncodeText(prepared.sentence.marked, voice_, kMaxSymbols);
            bool letters = false;
            for (size_t i = voice_.blank_intersperse ? 1 : 0; i < symbols.size(); i += voice_.blank_intersperse ? 2 : 1)
                letters = letters || vits::IsLetter(voice_.alphabet[static_cast<size_t>(symbols[i])]);
            if (!letters) continue;
            const auto tokens = wordpiece_->Tokenize(prepared.sentence.plain);
            if (tokens.empty()) continue;
            std::vector<int32_t> ids;
            for (const auto& token : tokens) ids.push_back(static_cast<int32_t>(token.id));
            const size_t T = ids.size();
            t_front += lap();
            const std::vector<float> bert_out = bert(ids);
            const vits::PreparedSentence paused =
                prepared.sentence.words.size() < 2 ? prepared.sentence : add_pauses(prepared.sentence, tokens, pause_logits(bert_out, T));
            t_bert += lap();
            symbols = vits::EncodeText(paused.marked, voice_, kMaxSymbols);
            const std::vector<int32_t> symbol_ids(symbols.begin(), symbols.end());
            const TextOutput text = text_qf0(symbol_ids, bert_out, T, p.speaker);
            const auto labels64 = vits::MakeProsodyLabels(paused, tokens, text.qf0.data(), {1, static_cast<int>(T), 6, 5}, voice_,
                                                          question_rules_ ? &*question_rules_ : nullptr);
            const std::vector<int32_t> labels(labels64.begin(), labels64.end());
            t_text += lap();
            std::vector<float> length_scale;
            for (const auto id : symbols) length_scale.push_back(vits::IsLetter(voice_.alphabet[static_cast<size_t>(id)]) ? letter_scale : other_scale);
            const Prior prior = full_text(text.text_emb, labels, bert_out, T, p.speaker, length_scale, voice_.noise_scale_w, seed++);
            t_prior += lap();
            Synthesis s = start(prior, p.speaker, voice_.noise_scale, seed++, gain);
            if (s.audio_frames_left <= 0) continue;
            const std::vector<float> first = next_chunk(s);
            out.begin(true);
            out.add_silence(static_cast<size_t>(pause_ms) * static_cast<size_t>(voice_.sample_rate) / 1000);
            pause_ms = sentences[si].pause_after_ms;
            out.add(first);
            while (s.audio_frames_left > 0) {
                if (progress && !progress("decode", static_cast<int>(si), static_cast<int>(sentences.size()))) throw Cancelled();
                out.add(next_chunk(s));
            }
            out.end();
            t_wave += lap();
        }
        if (out.empty()) throw std::invalid_argument("GigaEdge TTS: the text has nothing to speak");
        if (timing())
            std::fprintf(stderr,
                         "  timing gigaedge: %zu sentences, %.2f s of speech in %.2f s (front %.3f, bert+pause %.3f, text %.3f, prior %.3f, flow+decoder %.3f)\n",
                         sentences.size(), static_cast<double>(out.size()) / static_cast<double>(voice_.sample_rate), since(t0), t_front, t_bert,
                         t_text, t_prior, t_wave);
        return out.take();
    }

private:
    struct Plan {
        std::string key;
        int64_t speaker = 0;
        float speed = 1.f;
        uint32_t seed = 0;
        std::vector<vits::NormalizedSentence> sentences;
    };
    struct FrontendPrepared {
        vits::PreparedSentence sentence;
    };
    struct TextOutput {
        std::vector<float> text_emb;     // [L][192]
        std::vector<float> qf0;          // [T][6][5]
    };
    struct Prior {
        std::vector<float> m_p, logs_p;  // [192][L]
        std::vector<float> w_ceil;       // [L]
        int64_t spec_frames = 0;
    };
    struct DpFlow {
        std::vector<float> pre_w, pre_b;
        Dds convs;
        G proj;
    };
    struct Coupling {
        G pre, post;
        std::vector<float> cond_w, cond_b;   // [1536][256]
        G in[kFlowLayers], res[kFlowLayers];
    };
    // A conv of kernel k with its left context carried from window to window and as many zero frames on the right
    struct Stream {
        G g;
        size_t half = 0, cin = 0;
    };
    struct Up {
        size_t cin = 0, cout = 0, k = 0, stride = 1;
        std::vector<G> phase;
        std::vector<float> bias;
    };
    struct Res {
        Stream c1[3], c2[3];
    };
    // A sentence in synthesis (acoustic.cpp's State)
    struct Synthesis {
        std::vector<float> z_p;              // [192][frames]
        int64_t frames = 0, audio_frames_left = 0, step = 0, speaker = 0;
        float gain = 1.f;
        std::vector<std::vector<float>> flow_state;     // [16][2][192]
        std::vector<std::vector<float>> decoder_state;  // per streaming conv, [half][C]
        std::vector<float> decoder_frames;              // [N][192]
        int64_t decoder_count = 0;
        std::vector<float> spk_cond;                    // the decoder's speaker condition [128]
        std::vector<std::vector<float>> flow_cond;      // per coupling [1536]
    };

    static Stream streaming(const Net& n, const std::string& p, int dil, bool bias) {
        auto sh = n.shape(p + ".weight");
        if (sh.size() == 2) sh.insert(sh.begin(), 1);  // conv_post [1][C][k] stored [C][k]
        const size_t k = static_cast<size_t>(sh.at(2));
        Stream s;
        std::vector<ptrdiff_t> off;
        for (size_t j = 0; j < k; ++j) off.push_back(static_cast<ptrdiff_t>(j) * dil);
        s.half = (k - 1) * static_cast<size_t>(dil) / 2;
        s.cin = static_cast<size_t>(sh.at(1));
        const size_t out = static_cast<size_t>(sh.at(0));
        s.g = pack(n.f(p + ".weight"), bias ? n.f(p + ".bias", out) : std::vector<float>(), out, s.cin, k, off);
        return s;
    }

    // ---- the request

    const Plan& plan(const Request& r) {
        if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::invalid_argument("GigaEdge TTS requires text");
        if (!r.voice_audio.empty()) throw std::invalid_argument("GigaEdge TTS speaks in its two voices only (no cloning)");
        if (!r.instruction.empty()) throw std::invalid_argument("GigaEdge TTS takes no instruction");
        std::string language;
        for (const char c : r.language) language.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        if (!language.empty() && language != "ru" && language != "ru-ru" && language != "russian" && language != "auto")
            throw std::invalid_argument("GigaEdge TTS speaks Russian only (language ru), not '" + r.language + "'");
        const std::string voice = r.voice.empty() ? default_voice_ : r.voice;
        int64_t speaker = -1;
        for (const auto& v : voices_)
            if (v.first == voice) speaker = v.second;
        if (speaker < 0) throw std::invalid_argument("GigaEdge TTS has no voice " + voice + " (voice_1, voice_2)");
        const float speed = r.speed > 0.f ? r.speed : 1.0f;
        if (speed < 0.25f || speed > 4.0f) throw std::invalid_argument("GigaEdge TTS speed must be in [0.25, 4]");
        char head[96];
        std::snprintf(head, sizeof(head), "%lld|%.9g|", static_cast<long long>(speaker), static_cast<double>(speed));
        const std::string key = std::string(head) + r.text;
        if (plan_.key != key || plan_.key.empty()) {
            Plan p;
            p.speaker = speaker;
            p.speed = speed;
            p.sentences = normalizer(speed).Normalize(r.text);
            if (p.sentences.empty()) throw std::invalid_argument("GigaEdge TTS: the text has nothing to speak (it reads Russian)");
            plan_ = std::move(p);
            plan_.key = key;
        }
        plan_.seed = static_cast<uint32_t>(r.seed);
        return plan_;
    }

    // The text stage (frontend.cpp): the stresser once, the normalizer per speed (a slower speech, shorter sentences)
    const vits::TextNormalizer& normalizer(float speed) {
        if (!stresser_) {
            vits::StressParams stress;
            stress.homographs = vits::HomographMode::RULES_THEN_MODEL;
            stresser_.emplace(stress, "text", reader_, nullptr);
            english_ = vits::EnglishReader::Open(*reader_, "text/english.dict", false);
        }
        if (!normalizer_ || normalizer_speed_ != speed) {
            vits::LatinWordReading read_word;
            if (english_) {
                read_word = [english = english_.get()](std::string_view word) {
                    auto reading = english->Read(word);
                    return reading.empty() ? vits::Transliterate(word) : reading;
                };
            }
            auto is_word = [stresser = &*stresser_](std::string_view word) { return stresser->KnowsWord(word); };
            auto word_info = vits::LoadMorphWordInfo(*reader_, "text", false);
            vits::SentenceParams sentences;
            sentences.sentence_pause_ms = 500;
            const float pace = std::min(speed / std::max(voice_.length_scale, 1.0f), 1.0f);
            sentences.max_sentence_chars = std::clamp(static_cast<int>(400 * std::sqrt(pace)), vits::kMinSentenceChars, sentences.max_sentence_chars);
            vits::CheckSentenceParams(sentences);
            normalizer_.reset();
            normalizer_.emplace(*reader_, "text", sentences, std::move(read_word), std::move(is_word), std::move(word_info));
            normalizer_speed_ = speed;
        }
        return *normalizer_;
    }

    FrontendPrepared prepare(const std::string& normalized) {
        FrontendPrepared out;
        const auto items = stresser_->Stress(normalized);
        std::string dropped;
        out.sentence = stresser_->Prepare(items, voice_.alphabet, &dropped);
        return out;
    }

    // As AcousticModel::AddPauses (frontend.cpp's add_pauses)
    vits::PreparedSentence add_pauses(const vits::PreparedSentence& sentence, const std::vector<vits::WordPieceToken>& tokens,
                                      const std::vector<float>& logits) const {
        if (sentence.words.size() < 2) return sentence;
        vits::CheckWords(sentence);
        vits::PreparedSentence result;
        result.plain = sentence.plain;
        result.words = sentence.words;
        const auto& marked = sentence.marked;
        size_t copied = 0, token = 0;
        for (size_t i = 0; i < sentence.words.size(); ++i) {
            const auto& word = sentence.words[i];
            result.words[i].marked.begin += result.marked.size() - copied;
            const size_t plain_end = word.plain.begin + word.plain.size;
            std::optional<size_t> last;
            for (; token < tokens.size() && tokens[token].range.begin < plain_end; ++token)
                if (tokens[token].range.begin >= word.plain.begin) last = token;
            if (!last || !(1.0f / (1.0f + std::exp(logits[2 * *last] - logits[2 * *last + 1])) > voice_.pause_threshold)) continue;
            size_t next = word.marked.begin + word.marked.size;
            while (next < marked.size() && marked[next] == ' ') ++next;
            if (next == marked.size() || !vits::IsLetter(vits::DecodeUtf8(marked, next).value)) continue;
            const size_t end = word.marked.begin + word.marked.size;
            result.marked.append(marked, copied, end - copied);
            result.marked += '^';
            copied = end;
        }
        result.marked.append(marked, copied, std::string::npos);
        return result;
    }

    // ---- BERT and the pause model

    std::vector<float> bert(const std::vector<int32_t>& ids) {
        std::vector<float> out;
        out.reserve(ids.size() * kBert);
        for (size_t begin = 0; begin < ids.size(); begin += kBertWindow) {
            const size_t T = std::min(kBertWindow, ids.size() - begin);
            std::vector<float> x(T * kBert);
            for (size_t t = 0; t < T; ++t) {
                const int32_t id = ids[begin + t];
                if (id < 0 || static_cast<size_t>(id) * kBert >= bert_emb_.size()) throw std::runtime_error("GigaEdge TTS: a BERT token is out of the table");
                for (size_t c = 0; c < kBert; ++c) x[t * kBert + c] = (bert_emb_[static_cast<size_t>(id) * kBert + c] + bert_pos_[t * kBert + c]) + bert_type_[c];
            }
            n_.norm_rows(x.data(), T, kBert, bert_lnw_, bert_lnb_, 1.0e-12f);
            run_bert(n_, bert_, x, T, kBert, 12, 1.0f / 8.0f);
            out.insert(out.end(), x.begin(), x.end());
        }
        return out;
    }

    std::vector<float> pause_logits(const std::vector<float>& bert_out, size_t T) {
        std::vector<float> y = bert_out;
        for (int l = 0; l < 3; ++l) {
            std::vector<float> z = n_.conv_zero(pp_conv_[l], y, T);
            const size_t C = pp_conv_[l].out;
            for (size_t t = 0; t < T; ++t)
                for (size_t c = 0; c < C; ++c) {
                    float& v = z[t * C + c];
                    v = ((v - pp_mean_[l][c]) * pp_scale_[l][c]) + pp_bias_[l][c];
                    v = std::max(v, 0.f);
                }
            y = std::move(z);
        }
        constexpr size_t H = 128;
        std::vector<float> both(T * 2 * H);
        lstm(lstm_w_.data(), lstm_r_.data(), lstm_b_.data(), y.data(), T, H, H, false, both.data(), 2 * H);
        lstm(lstm_w_.data() + 4 * H * H, lstm_r_.data() + 4 * H * H, lstm_b_.data() + 8 * H, y.data(), T, H, H, true, both.data() + H, 2 * H);
        std::vector<float> out(T * 2);
        for (size_t t = 0; t < T; ++t)
            for (size_t c = 0; c < 2; ++c) {
                double sum = pause_b_[c];
                for (size_t k = 0; k < 2 * H; ++k) sum += static_cast<double>(pause_w_[c * 2 * H + k]) * both[t * 2 * H + k];
                out[t * 2 + c] = static_cast<float>(sum);
            }
        return out;
    }

    // ---- the text encoder and its prosody head

    std::vector<float> speaker_cond(const G& g, const std::vector<float>& table, int64_t speaker) const {
        return n_.apply(g, table.data() + speaker * 256, 256, 1);
    }

    TextOutput text_qf0(const std::vector<int32_t>& symbols, const std::vector<float>& bert_out, size_t T, int64_t speaker) {
        const size_t L = symbols.size(), C = kChannels;
        std::vector<float> x(L * C);
        const float sq = std::sqrt(static_cast<float>(C));
        for (size_t i = 0; i < L; ++i) {
            if (symbols[i] < 0 || static_cast<size_t>(symbols[i]) * C >= tq_emb_.size()) throw std::runtime_error("GigaEdge TTS: a symbol is out of the table");
            for (size_t c = 0; c < C; ++c) x[i * C + c] = tq_emb_[static_cast<size_t>(symbols[i]) * C + c] * sq;
        }
        for (const VitsLayer& l : tq_layers_) run_vits(n_, l, x, L, C);
        const std::vector<float> cond = speaker_cond(tq_cond_, tq_spk_, speaker);
        for (size_t i = 0; i < L; ++i)
            for (size_t c = 0; c < C; ++c) x[i * C + c] += cond[c];
        TextOutput out;
        out.text_emb = x;
        // the prosody head: the BERT tokens query the text (4 heads of 16)
        std::vector<float> bh = n_.apply(qf_bert_, bert_out.data(), kBert, T), th = n_.apply(qf_text_, x.data(), C, L);
        for (float& e : bh) e = std::max(e, 0.f);
        for (float& e : th) e = std::max(e, 0.f);
        const std::vector<float> q = n_.apply(qf_in_[0], bh.data(), 64, T), k = n_.apply(qf_in_[1], th.data(), 64, L),
                                 v = n_.apply(qf_in_[2], th.data(), 64, L);
        std::vector<float> o(T * 64);
        n_.attention(q.data(), 64, k.data(), 64, v.data(), 64, T, L, 4, 16, 0.25f, o.data(), 64);
        std::vector<float> a = n_.apply(qf_out_, o.data(), 64, T);
        for (float& e : a) e = std::max(e, 0.f);
        out.qf0.assign(T * 6 * 5, 0.f);
        for (int f = 0; f < 5; ++f) {
            const std::vector<float> l = n_.apply(qf_lin_[f], a.data(), 64, T);
            for (size_t t = 0; t < T; ++t)
                for (size_t c = 0; c < 6; ++c) out.qf0[(t * 6 + c) * 5 + static_cast<size_t>(f)] = l[t * 6 + c];
        }
        return out;
    }

    // ---- the prior and the durations

    Prior full_text(const std::vector<float>& text_emb, const std::vector<int32_t>& labels, const std::vector<float>& bert_out, size_t T,
                    int64_t speaker, const std::vector<float>& length_scale, float noise_scale_w, uint32_t seed) {
        const size_t L = text_emb.size() / kChannels, features = 5;
        if (labels.size() != L * features || length_scale.size() != L) throw std::runtime_error("GigaEdge TTS prior inputs do not match the symbols");
        // the labels' embeddings beside the text, the conditional block
        std::vector<float> h(L * kPrior);
        for (size_t i = 0; i < L; ++i) {
            std::copy_n(text_emb.begin() + static_cast<std::ptrdiff_t>(i * kChannels), kChannels, h.begin() + static_cast<std::ptrdiff_t>(i * kPrior));
            for (size_t f = 0; f < features; ++f) {
                const int32_t label = labels[i * features + f];
                if (label < 0 || static_cast<size_t>(label) * 4 >= q_emb_[f].size()) throw std::runtime_error("GigaEdge TTS: a prosody label is out of the table");
                std::copy_n(q_emb_[f].begin() + label * 4, 4, h.begin() + static_cast<std::ptrdiff_t>(i * kPrior + kChannels + f * 4));
            }
        }
        run_vits(n_, q_block_, h, L, kPrior);
        // the sentence vector: the last states of the two GRUs, through the linear layer
        constexpr size_t H = 64;
        const std::vector<float> text_state = gru_last(gru_text_w_, gru_text_r_, gru_text_b_, h.data(), L, kPrior, H);
        const std::vector<float> bert_state = gru_last(gru_bert_w_, gru_bert_r_, gru_bert_b_, bert_out.data(), T, kBert, H);
        std::vector<float> sentence(kPrior);
        for (size_t o = 0; o < kPrior; ++o) {
            double sum = tp_b_[o];
            const float* row = tp_w_.data() + o * 2 * H;
            for (size_t k = 0; k < H; ++k) {
                sum += static_cast<double>(row[k]) * text_state[k];
                sum += static_cast<double>(row[H + k]) * bert_state[k];
            }
            sentence[o] = static_cast<float>(sum);
        }
        std::vector<float> x(L * kPrior);
        for (size_t i = 0; i < L; ++i)
            for (size_t c = 0; c < kPrior; ++c) x[i * kPrior + c] = h[i * kPrior + c] + sentence[c];
        const std::vector<float> stats = n_.apply(enc_proj_, x.data(), kPrior, L);   // [L][384]
        std::vector<float> d = n_.apply(dp_pre_, x.data(), kPrior, L);
        const std::vector<float> dcond = speaker_cond(dp_cond_, ft_spk_, speaker);
        for (size_t i = 0; i < L; ++i)
            for (size_t c = 0; c < kPrior; ++c) d[i * kPrior + c] += dcond[c];
        run_dds(n_, dp_convs_, d, L, kPrior);
        const std::vector<float> conditioning = n_.apply(dp_proj_, d.data(), kPrior, L);   // [L][212]

        Prior out;
        out.m_p.resize(kChannels * L);
        out.logs_p.resize(kChannels * L);
        for (size_t i = 0; i < L; ++i)
            for (size_t c = 0; c < kChannels; ++c) {
                out.m_p[c * L + i] = stats[i * 2 * kChannels + c];
                out.logs_p[c * L + i] = stats[i * 2 * kChannels + kChannels + c];
            }
        // the stochastic duration predictor in reverse: flip, the spline flows 7, 5, 3 with flips, the affine flow
        std::vector<float> z(2 * L);
        {
            std::mt19937 rng(seed);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float& v : z) v = dist(rng);
        }
        for (float& v : z) v *= noise_scale_w;
        const auto flip = [&]() {
            for (size_t i = 0; i < L; ++i) std::swap(z[i], z[L + i]);
        };
        flip();
        const float scale = 1.0f / std::sqrt(static_cast<float>(kPrior));
        for (const DpFlow& fl : dp_flows_) {
            std::vector<float> hh(L * kPrior);
            for (size_t i = 0; i < L; ++i)
                for (size_t c = 0; c < kPrior; ++c) hh[i * kPrior + c] = (fl.pre_w[c] * z[i] + fl.pre_b[c]) + conditioning[i * kPrior + c];
            run_dds(n_, fl.convs, hh, L, kPrior);
            const std::vector<float> params = n_.apply(fl.proj, hh.data(), kPrior, L);   // [L][29]
            const size_t np = fl.proj.out;
            for (size_t i = 0; i < L; ++i) {
                float widths[kSplineBins], heights[kSplineBins], derivatives[kSplineBins - 1];
                for (int k = 0; k < kSplineBins; ++k) {
                    widths[k] = params[i * np + static_cast<size_t>(k)] * scale;
                    heights[k] = params[i * np + static_cast<size_t>(kSplineBins + k)] * scale;
                }
                for (int k = 0; k < kSplineBins - 1; ++k) derivatives[k] = params[i * np + static_cast<size_t>(2 * kSplineBins + k)];
                z[L + i] = inverse_rational_quadratic(z[L + i], widths, heights, derivatives);
            }
            flip();
        }
        out.w_ceil.resize(L);
        double total = 0.0;
        for (size_t i = 0; i < L; ++i) {
            const float log_w = (z[i] - affine_mean_) * affine_scale_;
            float value = std::ceil(std::exp(log_w) * length_scale[i]);
            if (!std::isfinite(value)) value = 1.0f;
            out.w_ceil[i] = value;
            total += value;
        }
        out.spec_frames = std::max<int64_t>(1, static_cast<int64_t>(std::max(1.0, total)));
        return out;
    }

    // ---- the synthesis of a sentence (acoustic.cpp's start / next_chunk)

    Synthesis start(const Prior& prior, int64_t speaker, float noise_scale, uint32_t seed, float gain) {
        Synthesis s;
        const size_t L = prior.w_ceil.size();
        double total = 0.0;
        for (const float v : prior.w_ceil) {
            if (!std::isfinite(v) || v < 0.0f) throw std::runtime_error("GigaEdge TTS duration predictor gave a broken duration");
            total += v;
        }
        const int64_t spec = prior.spec_frames;
        const double max_frames = static_cast<double>(kMaxFramesPerSymbol) * static_cast<double>(L);
        if (total > max_frames || static_cast<double>(spec) > max_frames) throw std::runtime_error("GigaEdge TTS duration predictor gave too many frames");
        const int64_t audio_frames = std::min<int64_t>(std::llround(total), spec);
        if (audio_frames <= 0) return s;
        // the length regulator: frame f takes the prior of the symbol whose cumulative duration first exceeds f
        std::vector<float> noise(kChannels * static_cast<size_t>(spec));
        {
            std::mt19937 rng(seed);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float& v : noise) v = dist(rng);
        }
        s.z_p.assign(kChannels * static_cast<size_t>(spec), 0.f);
        std::vector<int64_t> symbol_of(static_cast<size_t>(spec), -1);
        double cumulative = 0.0;
        int64_t frame = 0;
        for (size_t i = 0; i < L && frame < spec; ++i) {
            cumulative += prior.w_ceil[i];
            while (frame < spec && static_cast<double>(frame) < cumulative) symbol_of[static_cast<size_t>(frame++)] = static_cast<int64_t>(i);
        }
        for (size_t c = 0; c < kChannels; ++c)
            for (int64_t f = 0; f < spec; ++f) {
                const int64_t i = symbol_of[static_cast<size_t>(f)];
                float mean = 0.f, log_scale = 0.f;
                if (i >= 0) {
                    mean = prior.m_p[c * L + static_cast<size_t>(i)];
                    log_scale = prior.logs_p[c * L + static_cast<size_t>(i)];
                }
                const size_t at = c * static_cast<size_t>(spec) + static_cast<size_t>(f);
                s.z_p[at] = mean + noise[at] * std::exp(log_scale) * noise_scale;
            }
        s.frames = spec;
        s.audio_frames_left = audio_frames;
        s.speaker = speaker;
        s.gain = gain;
        s.flow_state.assign(4 * kFlowLayers, std::vector<float>(kFlowState * kChannels, 0.f));
        s.decoder_frames.assign(static_cast<size_t>(num_frames_) * kChannels, 0.f);
        s.spk_cond = speaker_cond(dc_cond_, dc_spk_, speaker);
        for (const Coupling& c : couplings_) {
            std::vector<float> cond(c.cond_b.size());
            const float* gvec = fl_spk_.data() + speaker * 256;
            for (size_t o = 0; o < cond.size(); ++o) {
                float sum = 0.f;
                for (size_t k = 0; k < 256; ++k) sum += c.cond_w[o * 256 + k] * gvec[k];
                cond[o] = sum + c.cond_b[o];
            }
            s.flow_cond.push_back(std::move(cond));
        }
        return s;
    }

    // The flow over a window of W frames: x [W][192] in place, the mask's valid frames, the states of its convs
    void flow_window(Synthesis& s, std::vector<float>& x, size_t W, size_t valid, size_t take) {
        const size_t C = kChannels, half = C / 2;
        size_t index = 0;
        for (size_t ci = 0; ci < couplings_.size(); ++ci) {
            const Coupling& cp = couplings_[ci];
            // the channels reversed (the flip before the coupling)
            for (size_t t = 0; t < W; ++t) std::reverse(x.begin() + static_cast<std::ptrdiff_t>(t * C), x.begin() + static_cast<std::ptrdiff_t>((t + 1) * C));
            std::vector<float> h = n_.apply(cp.pre, x.data(), C, W);   // x0 = channels [0, 96)
            for (size_t t = valid; t < W; ++t) std::fill_n(h.begin() + static_cast<std::ptrdiff_t>(t * C), C, 0.f);
            std::vector<float> out(W * C, 0.f);
            for (size_t l = 0; l < kFlowLayers; ++l) {
                std::vector<float>& state = s.flow_state[index++];
                // [state (2 frames) | h (W frames) | 2 zero frames]
                std::vector<float> in((kFlowState + W + kFlowState) * C, 0.f);
                std::copy(state.begin(), state.end(), in.begin());
                std::copy(h.begin(), h.end(), in.begin() + static_cast<std::ptrdiff_t>(kFlowState * C));
                const size_t from = take - kFlowState;
                std::copy_n(h.begin() + static_cast<std::ptrdiff_t>(from * C), kFlowState * C, state.begin());
                std::vector<float> y = n_.apply(cp.in[l], in.data(), C, W);   // [W][384]
                const float* cond = s.flow_cond[ci].data() + l * 2 * C;
                std::vector<float> acts(W * C);
                n_.pool().run(W, [&](size_t t) {
                    const float* yr = y.data() + t * 2 * C;
                    for (size_t c = 0; c < C; ++c) acts[t * C + c] = std::tanh(yr[c] + cond[c]) * sigmoid(yr[C + c] + cond[C + c]);
                });
                const std::vector<float> rs = n_.apply(cp.res[l], acts.data(), C, W);
                if (l + 1 < kFlowLayers) {
                    for (size_t t = 0; t < W; ++t) {
                        const float m = t < valid ? 1.f : 0.f;
                        for (size_t c = 0; c < C; ++c) {
                            h[t * C + c] = (h[t * C + c] + rs[t * 2 * C + c]) * m;
                            out[t * C + c] += rs[t * 2 * C + C + c];
                        }
                    }
                } else {
                    for (size_t i = 0; i < W * C; ++i) out[i] += rs[i];
                }
            }
            for (size_t t = valid; t < W; ++t) std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(t * C), C, 0.f);
            const std::vector<float> m = n_.apply(cp.post, out.data(), C, W);   // [W][96]
            for (size_t t = 0; t < W; ++t) {
                const float mk = t < valid ? 1.f : 0.f;
                for (size_t c = 0; c < half; ++c) x[t * C + half + c] = (x[t * C + half + c] - m[t * half + c] * mk) * mk;
            }
        }
    }

    // A streaming conv of x [length][cin] (activated): its left context from the state, zeros on the right; the
    // state the frames before the window's overlap
    std::vector<float> stream(const Stream& st, const std::vector<float>& x, size_t length, size_t scale, std::vector<float>& state) {
        const size_t C = st.cin, half = st.half;
        std::vector<float> in((half + length + half) * C, 0.f);
        std::copy(state.begin(), state.end(), in.begin());
        std::copy(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(length * C), in.begin() + static_cast<std::ptrdiff_t>(half * C));
        const size_t from = length - half - static_cast<size_t>(decoder_overlap_) * scale;
        std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(from * C), half * C, state.begin());
        return n_.apply(st.g, in.data(), C, length);
    }

    std::vector<float> decoder_window(Synthesis& s) {
        const size_t N = static_cast<size_t>(num_frames_);
        if (s.decoder_state.empty()) {
            // the states in the order of the convs: conv_pre, then per stage the upsampling's and its resblocks', conv_post
            s.decoder_state.push_back(std::vector<float>(dc_pre_.half * dc_pre_.cin, 0.f));
            for (size_t st = 0; st < 4; ++st) {
                s.decoder_state.push_back(std::vector<float>(ups_[st].cin, 0.f));
                for (size_t b = 0; b < 3; ++b)
                    for (int c = 0; c < 3; ++c) {
                        const Res& r = res_[st * 3 + b];
                        s.decoder_state.push_back(std::vector<float>(r.c1[c].half * r.c1[c].cin, 0.f));
                        s.decoder_state.push_back(std::vector<float>(r.c2[c].half * r.c2[c].cin, 0.f));
                    }
            }
            s.decoder_state.push_back(std::vector<float>(dc_post_.half * dc_post_.cin, 0.f));
        }
        size_t si = 0;
        std::vector<float> y = stream(dc_pre_, s.decoder_frames, N, 1, s.decoder_state[si++]);
        size_t C = dc_pre_.g.out, length = N, scale = 1;
        for (size_t t = 0; t < length; ++t)
            for (size_t c = 0; c < C; ++c) y[t * C + c] += s.spk_cond[c];
        const auto leaky = [](std::vector<float>& v, float slope) {
            for (float& e : v) e = e > 0.f ? e : e * slope;
        };
        for (size_t stage = 0; stage < 4; ++stage) {
            const Up& u = ups_[stage];
            leaky(y, 0.1f);
            // [state (1 frame) | y | 1 zero frame], with taps - 1 more zero frames before for the phases' first rows, and as
            // many after for their last ones
            std::vector<float>& state = s.decoder_state[si++];
            const size_t lead = (u.k + u.stride - 1) / u.stride;
            const size_t in_len = length + 2;
            std::vector<float> cat((lead + in_len + lead) * C, 0.f);
            std::copy(state.begin(), state.end(), cat.begin() + static_cast<std::ptrdiff_t>(lead * C));
            std::copy(y.begin(), y.end(), cat.begin() + static_cast<std::ptrdiff_t>((lead + 1) * C));
            std::copy_n(y.begin() + static_cast<std::ptrdiff_t>((length - 1 - static_cast<size_t>(decoder_overlap_) * scale) * C), C, state.begin());
            // the transposed conv: output f = r + stride j reads input rows j - m (zero below 0); the window
            // [crop, crop + length stride) of it
            const size_t full = (in_len - 1) * u.stride + u.k, crop = (u.k - u.stride + 2 * u.stride) / 2, Co = u.cout;
            const size_t len2 = length * u.stride;
            std::vector<float> up(len2 * Co);
            for (size_t r = 0; r < u.stride; ++r) {
                const size_t rows = (full - r + u.stride - 1) / u.stride;
                const std::vector<float> ph = n_.apply(u.phase[r], cat.data() + lead * C, C, std::min(rows, in_len + lead));
                const size_t have = ph.size() / Co;
                for (size_t j = 0; j < have; ++j) {
                    const size_t f = r + u.stride * j;
                    if (f < crop || f >= crop + len2) continue;
                    for (size_t o = 0; o < Co; ++o) up[(f - crop) * Co + o] = ph[j * Co + o] + u.bias[o];
                }
            }
            scale *= u.stride;
            length = len2;
            C = Co;
            std::vector<float> sum(length * C, 0.f);
            for (size_t b = 0; b < 3; ++b) {
                const Res& rb = res_[stage * 3 + b];
                std::vector<float> xr = up;
                for (int c = 0; c < 3; ++c) {
                    std::vector<float> t = xr;
                    leaky(t, 0.1f);
                    t = stream(rb.c1[c], t, length, scale, s.decoder_state[si++]);
                    leaky(t, 0.1f);
                    t = stream(rb.c2[c], t, length, scale, s.decoder_state[si++]);
                    for (size_t i = 0; i < xr.size(); ++i) xr[i] = t[i] + xr[i];
                }
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += xr[i];
            }
            for (float& e : sum) e *= 1.0f / 3.0f;
            y = std::move(sum);
        }
        leaky(y, 0.01f);
        return stream(dc_post_, y, length, scale, s.decoder_state[si++]);
    }

    std::vector<float> next_chunk(Synthesis& s) {
        std::vector<float> chunk;
        if (s.audio_frames_left <= 0) return chunk;
        const int64_t N = num_frames_, decoder_step = N - decoder_overlap_;
        const bool first = s.step == 0;
        const int64_t take = first ? N : decoder_step;
        const int64_t begin = first ? 0 : N + (s.step - 1) * decoder_step;
        const int64_t window = take + flow_overlap_;
        if (begin < s.frames) {
            const size_t W = static_cast<size_t>(window), C = kChannels;
            std::vector<float> x(W * C, 0.f);
            const int64_t valid = std::min(window, s.frames - begin);
            for (size_t c = 0; c < C; ++c)
                for (int64_t t = 0; t < valid; ++t) x[static_cast<size_t>(t) * C + c] = s.z_p[c * static_cast<size_t>(s.frames) + static_cast<size_t>(begin + t)];
            flow_window(s, x, W, static_cast<size_t>(valid), static_cast<size_t>(take));
            if (s.decoder_count + take > N) throw std::runtime_error("GigaEdge TTS flow window overflows the decoder window");
            std::copy_n(x.begin(), static_cast<size_t>(take) * C, s.decoder_frames.begin() + static_cast<std::ptrdiff_t>(s.decoder_count) * static_cast<std::ptrdiff_t>(C));
            s.decoder_count += take;
        }
        const std::vector<float> wav = decoder_window(s);
        const int64_t per_frame = static_cast<int64_t>(wav.size()) / N;
        const int64_t ready = std::min(decoder_step, s.audio_frames_left);
        chunk.resize(static_cast<size_t>(ready * per_frame));
        for (size_t i = 0; i < chunk.size(); ++i) {
            const float v = wav[i] * s.gain;
            chunk[i] = std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
        }
        s.audio_frames_left -= ready;
        const int64_t kept = s.decoder_count > decoder_step ? s.decoder_count - decoder_step : 0;
        const size_t C = kChannels;
        std::copy(s.decoder_frames.begin() + static_cast<std::ptrdiff_t>((s.decoder_count - kept) * static_cast<int64_t>(C)),
                  s.decoder_frames.begin() + static_cast<std::ptrdiff_t>(s.decoder_count * static_cast<int64_t>(C)), s.decoder_frames.begin());
        std::fill(s.decoder_frames.begin() + static_cast<std::ptrdiff_t>(kept * static_cast<int64_t>(C)), s.decoder_frames.end(), 0.f);
        s.decoder_count = kept;
        ++s.step;
        return chunk;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    Net n_;
    TextModels text_;
    Info info_;
    std::vector<std::pair<std::string, int64_t>> voices_;
    std::string default_voice_, voice_json_;
    vits::VoiceConfig voice_;
    int64_t num_frames_ = 32, flow_overlap_ = 23, decoder_overlap_ = 13;
    std::optional<vits::WordPiece> wordpiece_;
    std::optional<vits::QuestionRules> question_rules_;
    std::shared_ptr<sdk::FileMapReader> reader_;
    std::optional<vits::Stresser> stresser_;
    std::unique_ptr<vits::EnglishReader> english_;
    std::optional<vits::TextNormalizer> normalizer_;
    float normalizer_speed_ = 0.f;
    LiveRate live_rate_{0.15};
    Plan plan_;
    // BERT, the pause model
    std::vector<float> bert_emb_, bert_pos_, bert_type_, bert_lnw_, bert_lnb_;
    BertLayer bert_;
    G pp_conv_[3];
    std::vector<float> pp_mean_[3], pp_scale_[3], pp_bias_[3], lstm_w_, lstm_r_, lstm_b_, pause_w_, pause_b_;
    // the text encoder, the prosody head
    std::vector<float> tq_emb_, tq_spk_;
    std::vector<VitsLayer> tq_layers_;
    G tq_cond_, qf_bert_, qf_text_, qf_in_[3], qf_out_, qf_lin_[5];
    // the prior, the duration predictor
    std::vector<float> q_emb_[5], gru_text_w_, gru_text_r_, gru_text_b_, gru_bert_w_, gru_bert_r_, gru_bert_b_, tp_w_, tp_b_, ft_spk_;
    VitsLayer q_block_;
    G enc_proj_, dp_pre_, dp_cond_, dp_proj_;
    Dds dp_convs_;
    std::vector<DpFlow> dp_flows_;
    float affine_mean_ = 0.f, affine_scale_ = 1.f;
    // the flow, the decoder
    std::vector<float> fl_spk_, dc_spk_;
    std::vector<Coupling> couplings_;
    G dc_cond_;
    Stream dc_pre_, dc_post_;
    std::vector<Up> ups_;
    std::vector<Res> res_;
};

}  // namespace

bool is_gigaedge(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "voice.json", "bert_vocab.txt", "text/stress.dict"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.value("format", std::string()) != "gigaedge_tts_v1") return no("its config.json is not gigaedge_tts_v1");
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not GigaEdge TTS's: ") + e.what());
    }
    for (const char* t : {"bert.embeddings.word_embeddings.weight", "tq.emb.weight", "fl.flow.flows.0.pre.weight",
                          "dc.dec.conv_pre.weight", "pp.LSTM_18.W"})
        if (!g.has_tensor(t)) return no(std::string("it has no ") + t);
    for (const std::string& n : g.tensor_names()) {
        const gguf::Tensor& t = g.tensor(n);
        if (n == "th.embedding_codes") continue;          // int8 palette codes, read as they are
        if (t.type != gguf::kF32 && t.type != gguf::kF16 && t.type != gguf::kBF16 && t.type != gguf::kQ8_0)
            return no("its tensor " + n + " is of type " + t.type_name);
    }
    return true;
}

std::unique_ptr<NeuTts> make_gigaedge(std::shared_ptr<const gguf::File> g) { return std::make_unique<GigaEdgeModel>(std::move(g)); }

}  // namespace open_diffusion::speech

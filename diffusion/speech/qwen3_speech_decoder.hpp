// The Qwen3 TTS speech tokenizer's decoder (Qwen3-TTS-Tokenizer-12Hz, audio.cpp's
// framework/codecs/qwen3_audio_tokenizer_decoder.cpp) on the CPU: codes of 16 codebooks at 12.5 frames a second to
// 24 kHz mono audio, 1920 samples a frame. Libra TTS maps its packed codec into it (speech_libra.cpp); Qwen3 TTS's own
// tokenizer is the same network under its Hugging Face names.
//
//   quantizer    the first codebook (semantic) and the 15 others (acoustic), each a table [codebook_size][dim]; the
//                semantic lookup and the sum of the acoustic lookups each through its 1x1 projection to hidden_size,
//                added
//   pre_conv     a causal conv, kernel 3, hidden -> latent
//   transformer  input_proj (latent -> hidden), layers of Qwen3 / Mimi form (RMSNorm, q / k / v without biases, NeoX
//                RoPE, attention over the last sliding_window frames, o, a layer scale, RMSNorm, SwiGLU, a layer
//                scale), the final RMSNorm, output_proj (hidden -> latent)
//   upsample     per ratio a transposed conv (kernel = stride) and a ConvNeXt block (a causal depthwise conv of kernel
//                7, LayerNorm, Linear x4, GELU (erf), Linear, gamma, the residual)
//   decoder      a causal conv of kernel 7 (latent -> decoder_dim), per rate a block: SnakeBeta, a causal transposed conv
//                (kernel 2r, stride r, the last r samples of the full output trimmed) that halves the channels, three
//                residual units (SnakeBeta, a causal conv of kernel 7 and dilation 1, 3, 9, SnakeBeta, a 1x1 conv);
//                SnakeBeta, a causal conv of kernel 7 to one channel, clamped to [-1, 1]
// Every convolution is causal (left padding only), so the audio of a frame depends on that frame and those before it.
//
// decode() is one causal pass over an utterance, which is what audio.cpp's stateful stream decoder computes (its
// convolution and attention state carried from chunk to chunk, positions counted from the utterance's start): the
// transformer runs over all the frames at once (the attention masked to the window), the convolutions in chunks of
// 64 frames, the last input rows of each kept for the next (State), so the result is that of one pass over the whole
// utterance bit for bit. decode_next() goes on with a pass where it was left, for an utterance whose frames come one
// after the other: its pieces joined are decode()'s samples, however it is cut. decode_windows() is audio.cpp's offline
// decode (decode()): windows of 300 frames, each with up to 25 frames before it, decoded independently and the
// context's samples dropped; decode_windows_next() the same for frames that come one after the other.
//
// The activations are time-major ([rows][channels]); every Linear and convolution is oobleck.hpp's fp32 GEMM over the
// rows with the fp32 weights (the codec's own precision: F32 / F16 in audio.cpp's GGUF files), SnakeBeta in its
// epilogue. A stage of fewer than a multiple of 64 channels is computed at the next multiple (zero weights).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "oobleck.hpp"

namespace open_diffusion::qwen3_speech {

struct Config {
    size_t codebook_size = 2048, dim = 256;          // a codebook's entries and their width (codebook_dim / 2)
    size_t quantizers = 16, semantic = 1;
    size_t hidden = 512, latent = 1024, inter = 1024, decoder_dim = 1536;
    size_t layers = 8, heads = 16, kv_heads = 16, head_dim = 64, window = 72;
    float eps = 1e-5f, theta = 10000.f;
    std::vector<size_t> upsampling_ratios{2, 2}, upsample_rates{8, 5, 4, 3};
};

// The weights in PyTorch's layouts (Conv1d [out][in][k], ConvTranspose1d [in][out][k], Linear [out][in]), the snakes
// as a = exp(alpha) and ib = 1 / (exp(beta) + 1e-9).
struct Weights {
    std::vector<float> cb_first, cb_rest;           // [semantic][size][dim], [quantizers - semantic][size][dim]
    std::vector<float> proj_first, proj_rest;       // [hidden][dim]
    std::vector<float> pre_w, pre_b;                // [latent][hidden][3]
    std::vector<float> in_w, in_b;                  // [hidden][latent]
    struct Layer {
        std::vector<float> ln1, ln2, wq, wk, wv, wo, ls1, ls2, wg, wu, wd;
    };
    std::vector<Layer> layers;
    std::vector<float> norm, out_w, out_b;          // out_w [latent][hidden]
    struct Up {
        std::vector<float> tw, tb, dw, dw_b, ln_w, ln_b, w1, b1, w2, b2, gamma;   // tw [latent][latent][ratio], dw [latent][7]
    };
    std::vector<Up> ups;
    std::vector<float> conv0_w, conv0_b;            // [decoder_dim][latent][7]
    struct Unit {
        std::vector<float> a1, ib1, w1, b1, a2, ib2, w2, b2;   // w1 [C][C][7], w2 [C][C][1]
    };
    struct Block {
        std::vector<float> a, ib, up_w, up_b;       // up_w [in][out][2r]
        std::array<Unit, 3> units;
    };
    std::vector<Block> blocks;
    std::vector<float> out_a, out_ib, conv_out_w, conv_out_b;   // conv_out_w [1][C][7]
};

class Decoder {
public:
    static constexpr int kSampleRate = 24000;

    Decoder(const Config& c, Weights w, size_t threads = 0) : c_(c) {
        threads_ = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
        isa_ = oobleck::ops::best_isa();
        hop_ = 1;
        for (size_t r : c_.upsampling_ratios) hop_ *= r;
        for (size_t r : c_.upsample_rates) hop_ *= r;
        if (c_.hidden % 64 || c_.latent % 64 || c_.inter % 64 || c_.heads * c_.head_dim % 64 || c_.decoder_dim % 64 ||
            c_.head_dim % 2 || c_.heads % c_.kv_heads || c_.semantic == 0 || c_.semantic >= c_.quantizers)
            throw std::runtime_error("qwen3_speech: unsupported decoder configuration");
        pack(std::move(w));
    }

    const Config& config() const { return c_; }
    size_t hop() const { return hop_; }
    size_t bytes() const { return bytes_; }

    // What a pass leaves for the frames after it. A new one is the start of an utterance, a copy the utterance there.
    struct State {
        size_t frames = 0;                          // passed so far: the next frame's position
        std::vector<std::vector<float>> rows;       // the last input rows of each causal conv, in the pass's order
        std::vector<std::vector<float>> kv;         // per layer the rotated keys and values of the last window - 1 frames
    };

    // The audio of codes [frames][quantizers] (row-major), one causal pass (see the header). keep_going (may be empty)
    // is asked between chunks; false stops the decode (an empty result).
    std::vector<float> decode(const int32_t* codes, size_t frames, const std::function<bool()>& keep_going = {}) const {
        State s;
        return decode_next(s, codes, frames, keep_going);
    }

    // The audio of the next frames of the utterance s is at.
    std::vector<float> decode_next(State& s, const int32_t* codes, size_t frames, const std::function<bool()>& keep_going = {}) const {
        std::vector<float> audio(frames * hop_);
        if (frames == 0) return audio;
        oobleck::ops::Pool pool(threads_);
        const std::vector<float> lat = head(pool, codes, frames, s);
        constexpr size_t kChunk = 64;
        for (size_t f0 = 0; f0 < frames; f0 += kChunk) {
            if (keep_going && !keep_going()) return {};
            const size_t n = std::min(frames - f0, kChunk);
            const std::vector<float> a = body(pool, lat.data() + f0 * c_.latent, n, s);
            std::memcpy(audio.data() + f0 * hop_, a.data(), n * hop_ * sizeof(float));
        }
        return audio;
    }

    // audio.cpp's offline decode: windows of `window` frames, each with up to `context` frames before it.
    std::vector<float> decode_windows(const int32_t* codes, size_t frames, size_t window = 300, size_t context = 25,
                                      const std::function<bool()>& keep_going = {}) const {
        std::vector<float> audio;
        audio.reserve(frames * hop_);
        for (size_t s = 0; s < frames; s += window) {
            const size_t e = std::min(frames, s + window), ctx = std::min(s, context);
            const std::vector<float> a = decode(codes + (s - ctx) * c_.quantizers, e - s + ctx, keep_going);
            if (a.empty()) return {};
            audio.insert(audio.end(), a.begin() + static_cast<std::ptrdiff_t>(ctx * hop_), a.end());
        }
        return audio;
    }

    // decode_windows() for frames that come one after the other: where it is (a copy is the utterance there).
    struct Windows {
        State state;
        size_t frames = 0;
        std::vector<int32_t> last;                  // the codes of the last `context` frames
    };
    std::vector<float> decode_windows_next(Windows& w, const int32_t* codes, size_t frames, size_t window = 300, size_t context = 25) const {
        const size_t Q = c_.quantizers;
        std::vector<float> audio;
        audio.reserve(frames * hop_);
        while (frames) {
            if (w.frames && w.frames % window == 0) {
                // a window begins: a pass of its own from the context before it, whose samples are dropped
                w.state = State();
                decode_next(w.state, w.last.data(), w.last.size() / Q);
            }
            const size_t n = std::min(frames, window - w.frames % window);
            const std::vector<float> a = decode_next(w.state, codes, n);
            audio.insert(audio.end(), a.begin(), a.end());
            w.last.insert(w.last.end(), codes, codes + n * Q);
            if (w.last.size() > context * Q) w.last.erase(w.last.begin(), w.last.end() - static_cast<std::ptrdiff_t>(context * Q));
            w.frames += n;
            codes += n * Q;
            frames -= n;
        }
        return audio;
    }

private:
    using Conv = oobleck::ops::Conv;
    static constexpr size_t P = oobleck::ops::PANEL;
    static size_t up64(size_t n) { return (n + P - 1) / P * P; }

    // A packed GEMM: weights "conv64" [n / 64][taps cin][64] for taps at the given offsets (in rows of the input).
    struct G {
        oobleck::ops::avector<float> w;
        std::vector<float> b;                       // n (zero past the real outputs)
        std::vector<ptrdiff_t> off;
        size_t cin = 0, n = 0;
    };

    // W [out][in][k] of a conv (dilation d, causal) or a Linear (k = 1), out padded to a multiple of 64
    G pack_conv(const std::vector<float>& W, const std::vector<float>& b, size_t out, size_t in, size_t k, size_t d) {
        if (W.size() != out * in * k || (!b.empty() && b.size() != out)) throw std::runtime_error("qwen3_speech: a weight has the wrong size");
        G g;
        g.cin = in;
        g.n = up64(out);
        g.w.assign(g.n / P * k * in * P, 0.f);
        for (size_t o = 0; o < out; ++o)
            for (size_t j = 0; j < k; ++j)
                for (size_t i = 0; i < in; ++i) g.w[((o / P) * k * in + j * in + i) * P + o % P] = W[(o * in + i) * k + j];
        g.b.assign(g.n, 0.f);
        if (!b.empty()) std::copy(b.begin(), b.end(), g.b.begin());
        for (size_t j = 0; j < k; ++j) g.off.push_back((static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(k - 1)) * static_cast<ptrdiff_t>(d));
        bytes_ += g.w.size() * 4;
        return g;
    }

    // A causal transposed conv W [in][out][K] of stride s (K <= 2 s): per output phase ph a GEMM of the input rows q
    // (tap ph) and q - 1 (tap ph + s), output row q s + ph
    std::vector<G> pack_transposed(const std::vector<float>& W, const std::vector<float>& b, size_t in, size_t out, size_t K, size_t s) {
        if (W.size() != in * out * K || b.size() != out || K > 2 * s || K < s) throw std::runtime_error("qwen3_speech: a transposed conv has the wrong size");
        std::vector<G> phases(s);
        const size_t taps = K > s ? 2 : 1;
        for (size_t ph = 0; ph < s; ++ph) {
            G& g = phases[ph];
            g.cin = in;
            g.n = up64(out);
            g.w.assign(g.n / P * taps * in * P, 0.f);
            for (size_t t = 0; t < taps; ++t) {
                const size_t k = ph + t * s;
                if (k >= K) continue;
                for (size_t o = 0; o < out; ++o)
                    for (size_t i = 0; i < in; ++i) g.w[((o / P) * taps * in + t * in + i) * P + o % P] = W[(i * out + o) * K + k];
            }
            g.b.assign(g.n, 0.f);
            std::copy(b.begin(), b.end(), g.b.begin());
            g.off = taps == 2 ? std::vector<ptrdiff_t>{0, -1} : std::vector<ptrdiff_t>{0};
            bytes_ += g.w.size() * 4;
        }
        return phases;
    }

    static std::vector<float> snake(const std::vector<float>& a, const std::vector<float>& ib, size_t n) {
        std::vector<float> s(2 * up64(n), 0.f);
        std::copy(a.begin(), a.end(), s.begin());
        std::copy(ib.begin(), ib.end(), s.begin() + static_cast<std::ptrdiff_t>(up64(n)));
        return s;
    }

    static void check(const std::vector<float>& v, size_t n, const char* what) {
        if (v.size() != n) throw std::runtime_error(std::string("qwen3_speech: ") + what + " has the wrong size");
    }

    void pack(Weights w) {
        const size_t S = c_.codebook_size, D = c_.dim, H = c_.hidden, L = c_.latent, A = c_.heads * c_.head_dim,
                     KV = c_.kv_heads * c_.head_dim;
        check(w.cb_first, c_.semantic * S * D, "the first codebook");
        check(w.cb_rest, (c_.quantizers - c_.semantic) * S * D, "the codebooks");
        check(w.proj_first, H * D, "proj_first");
        check(w.proj_rest, H * D, "proj_rest");
        cb_first_ = std::move(w.cb_first);
        cb_rest_ = std::move(w.cb_rest);
        proj_first_ = pack_conv(w.proj_first, {}, H, D, 1, 1);
        proj_rest_ = pack_conv(w.proj_rest, {}, H, D, 1, 1);
        pre_ = pack_conv(w.pre_w, w.pre_b, L, H, 3, 1);
        in_ = pack_conv(w.in_w, w.in_b, H, L, 1, 1);
        if (w.layers.size() != c_.layers) throw std::runtime_error("qwen3_speech: the transformer's layers");
        for (auto& l : w.layers) {
            Layer y;
            check(l.ln1, H, "ln1");
            check(l.ln2, H, "ln2");
            check(l.ls1, H, "ls1");
            check(l.ls2, H, "ls2");
            y.ln1 = std::move(l.ln1);
            y.ln2 = std::move(l.ln2);
            y.ls1 = std::move(l.ls1);
            y.ls2 = std::move(l.ls2);
            std::vector<float> qkv = std::move(l.wq);
            qkv.insert(qkv.end(), l.wk.begin(), l.wk.end());
            qkv.insert(qkv.end(), l.wv.begin(), l.wv.end());
            y.qkv = pack_conv(qkv, {}, A + 2 * KV, H, 1, 1);
            y.o = pack_conv(l.wo, {}, H, A, 1, 1);
            std::vector<float> gu = std::move(l.wg);
            gu.insert(gu.end(), l.wu.begin(), l.wu.end());
            y.gu = pack_conv(gu, {}, 2 * c_.inter, H, 1, 1);
            y.down = pack_conv(l.wd, {}, H, c_.inter, 1, 1);
            layers_.push_back(std::move(y));
        }
        check(w.norm, H, "norm");
        norm_ = std::move(w.norm);
        out_ = pack_conv(w.out_w, w.out_b, L, H, 1, 1);
        if (w.ups.size() != c_.upsampling_ratios.size()) throw std::runtime_error("qwen3_speech: the upsampling stages");
        for (size_t i = 0; i < w.ups.size(); ++i) {
            auto& u = w.ups[i];
            Up y;
            y.up = pack_transposed(u.tw, u.tb, L, L, c_.upsampling_ratios[i], c_.upsampling_ratios[i]);
            check(u.dw, L * 7, "dwconv");
            check(u.dw_b, L, "dwconv bias");
            y.dw = std::move(u.dw);
            y.dw_b = std::move(u.dw_b);
            y.ln_w = std::move(u.ln_w);
            y.ln_b = std::move(u.ln_b);
            check(y.ln_w, L, "norm");
            check(y.ln_b, L, "norm");
            y.w1 = pack_conv(u.w1, u.b1, 4 * L, L, 1, 1);
            // gamma (W x + b2) = (W x) gamma + b2 gamma: the GEMM's scale and bias
            check(u.gamma, L, "gamma");
            check(u.b2, L, "pwconv2 bias");
            std::vector<float> b2(L);
            for (size_t c = 0; c < L; ++c) b2[c] = u.b2[c] * u.gamma[c];
            y.w2 = pack_conv(u.w2, b2, L, 4 * L, 1, 1);
            y.gamma = std::move(u.gamma);
            ups_.push_back(std::move(y));
        }
        conv0_ = pack_conv(w.conv0_w, w.conv0_b, c_.decoder_dim, L, 7, 1);
        if (w.blocks.size() != c_.upsample_rates.size()) throw std::runtime_error("qwen3_speech: the decoder blocks");
        size_t C = c_.decoder_dim;
        for (size_t i = 0; i < w.blocks.size(); ++i) {
            auto& b = w.blocks[i];
            const size_t r = c_.upsample_rates[i], out = C / 2;
            Block y;
            y.in = C;
            y.out = out;
            y.rate = r;
            check(b.a, C, "snake");
            check(b.ib, C, "snake");
            y.snake = snake(b.a, b.ib, C);
            y.up = pack_transposed(b.up_w, b.up_b, C, out, 2 * r, r);
            for (size_t u = 0; u < 3; ++u) {
                auto& U = b.units[u];
                Unit z;
                z.dilation = u == 0 ? 1 : u == 1 ? 3 : 9;
                check(U.a1, out, "snake");
                check(U.a2, out, "snake");
                z.snake1 = snake(U.a1, U.ib1, out);
                z.snake2 = snake(U.a2, U.ib2, out);
                z.c1 = pack_conv(U.w1, U.b1, out, out, 7, z.dilation);
                z.c2 = pack_conv(U.w2, U.b2, out, out, 1, 1);
                y.units[u] = std::move(z);
            }
            blocks_.push_back(std::move(y));
            C = out;
        }
        check(w.out_a, C, "snake");
        out_snake_ = snake(w.out_a, w.out_ib, C);
        check(w.conv_out_w, C * 7, "the last conv");
        check(w.conv_out_b, 1, "the last conv's bias");
        // "taps" [7][1][Cp] for conv_out
        conv_out_.assign(7 * up64(C), 0.f);
        for (size_t c = 0; c < C; ++c)
            for (size_t j = 0; j < 7; ++j) conv_out_[j * up64(C) + c] = w.conv_out_w[c * 7 + j];
        conv_out_b_ = w.conv_out_b[0];
        bytes_ += (cb_first_.size() + cb_rest_.size() + conv_out_.size()) * 4;
    }

    // One GEMM of g over rows [0, rows) of x (row stride ldx) into y (stride ystep): plus y with add; scale per output;
    // s = snake(v) (stride sstep) when snake is given.
    void gemm(oobleck::ops::Pool& pool, const G& g, const float* x, size_t ldx, size_t rows, float* y, size_t ystep, bool add = false,
              const float* scale = nullptr, float* s = nullptr, size_t sstep = 0, const float* sn = nullptr, const float* bias = nullptr) const {
        Conv c{};
        c.x = x;
        c.ldx = ldx;
        for (size_t j = 0; j < g.off.size(); ++j) c.off[j] = g.off[j];
        c.taps = g.off.size();
        c.cin = g.cin;
        c.w32 = g.w.data();
        c.scale = scale;
        c.bias = bias ? bias : g.b.data();
        c.n = g.n;
        c.rows = rows;
        c.y = y;
        c.ystep = ystep;
        c.add = add;
        c.s = s;
        c.sstep = sstep;
        c.snake = sn;
        oobleck::ops::run(pool, isa_, {c});
    }

    static void rms(const float* x, const float* w, float eps, size_t n, float* y) {
        double sq = 0;
        for (size_t i = 0; i < n; ++i) sq += static_cast<double>(x[i]) * x[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps));
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    // The quantizer and the transformer over the next T frames after s: the latents [T][latent]
    std::vector<float> head(oobleck::ops::Pool& pool, const int32_t* codes, size_t T, State& st) const {
        const size_t S = c_.codebook_size, D = c_.dim, H = c_.hidden, L = c_.latent, Q = c_.quantizers, A = c_.heads * c_.head_dim,
                     KV = c_.kv_heads * c_.head_dim, hd = c_.head_dim, F = c_.inter;
        st.rows.resize(3 + ups_.size() + 4 * blocks_.size());   // pre_conv's input here, the rest body()'s
        st.kv.resize(layers_.size());
        std::vector<float> sem(T * D, 0.f), ac(T * D, 0.f);
        for (size_t t = 0; t < T; ++t)
            for (size_t q = 0; q < Q; ++q) {
                const int32_t id = codes[t * Q + q];
                if (id < 0 || static_cast<size_t>(id) >= S) throw std::runtime_error("qwen3_speech: a code is out of the codebook");
                const float* e = q < c_.semantic ? cb_first_.data() + (q * S + static_cast<size_t>(id)) * D
                                                 : cb_rest_.data() + ((q - c_.semantic) * S + static_cast<size_t>(id)) * D;
                float* dst = (q < c_.semantic ? sem.data() : ac.data()) + t * D;
                for (size_t e2 = 0; e2 < D; ++e2) dst[e2] += e[e2];
            }
        // the two projections, added; pre_conv (causal, two rows before)
        std::vector<float> h((T + 2) * H, 0.f);
        gemm(pool, proj_first_, sem.data(), D, T, h.data() + 2 * H, H);
        gemm(pool, proj_rest_, ac.data(), D, T, h.data() + 2 * H, H, true);
        carry(st.rows[0], h, 2, H, 2);
        std::vector<float> lat(T * L);
        gemm(pool, pre_, h.data() + 2 * H, H, T, lat.data(), L);
        std::vector<float> x(T * H), n(T * std::max(H, A)), qkv(T * (A + 2 * KV)), core(T * A), gu(T * 2 * F);
        gemm(pool, in_, lat.data(), L, T, x.data(), H);
        // RoPE tables (NeoX: halves), positions from the utterance's start
        const size_t half = hd / 2;
        std::vector<float> cs(T * half), sn(T * half);
        for (size_t t = 0; t < T; ++t)
            for (size_t i = 0; i < half; ++i) {
                const double inv = 1.0 / std::pow(static_cast<double>(c_.theta), static_cast<double>(2 * i) / static_cast<double>(hd));
                const float a = static_cast<float>(static_cast<double>(st.frames + t) * inv);
                cs[t * half + i] = std::cos(a);
                sn[t * half + i] = std::sin(a);
            }
        const size_t G = c_.heads / c_.kv_heads, W = c_.window, ld = A + 2 * KV, lk = 2 * KV;
        const size_t before = std::min(st.frames, W - 1);   // the frames of the window before these
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
        for (size_t li = 0; li < layers_.size(); ++li) {
            const Layer& l = layers_[li];
            pool.run(T, [&](size_t t) { rms(x.data() + t * H, l.ln1.data(), c_.eps, H, n.data() + t * H); });
            gemm(pool, l.qkv, n.data(), H, T, qkv.data(), ld);
            pool.run(T, [&](size_t t) {
                for (size_t h2 = 0; h2 < c_.heads + c_.kv_heads; ++h2) {
                    float* v = qkv.data() + t * ld + h2 * hd;
                    for (size_t i = 0; i < half; ++i) {
                        const float a = v[i], b = v[i + half], co = cs[t * half + i], si = sn[t * half + i];
                        v[i] = a * co - b * si;
                        v[i + half] = b * co + a * si;
                    }
                }
            });
            // the window's keys and values: the frames before, then these
            std::vector<float>& kv = st.kv[li];
            kv.resize((before + T) * lk);
            pool.run(T, [&](size_t t) { std::memcpy(kv.data() + (before + t) * lk, qkv.data() + t * ld + A, lk * sizeof(float)); });
            pool.run(T * c_.heads, [&](size_t job) {
                const size_t t = job / c_.heads, at = before + t, h2 = job % c_.heads, g = h2 / G;
                const float* q = qkv.data() + t * ld + h2 * hd;
                const size_t k0 = at + 1 > W ? at + 1 - W : 0;
                float sc[512];
                std::vector<float> big;
                float* s = sc;
                if (at + 1 - k0 > 512) {
                    big.resize(at + 1 - k0);
                    s = big.data();
                }
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t k = k0; k <= at; ++k) {
                    const float* kr = kv.data() + k * lk + g * hd;
                    float d = 0.f;
                    for (size_t e = 0; e < hd; ++e) d += q[e] * kr[e];
                    s[k - k0] = d * scale;
                    mx = std::max(mx, s[k - k0]);
                }
                double z = 0;
                for (size_t k = k0; k <= at; ++k) z += (s[k - k0] = std::exp(s[k - k0] - mx));
                float* o = core.data() + t * A + h2 * hd;
                std::fill(o, o + hd, 0.f);
                for (size_t k = k0; k <= at; ++k) {
                    const float p = static_cast<float>(s[k - k0] / z);
                    const float* vr = kv.data() + k * lk + KV + g * hd;
                    for (size_t e = 0; e < hd; ++e) o[e] += p * vr[e];
                }
            });
            if (before + T > W - 1) kv.erase(kv.begin(), kv.end() - static_cast<std::ptrdiff_t>((W - 1) * lk));
            gemm(pool, l.o, core.data(), A, T, x.data(), H, true, l.ls1.data());
            pool.run(T, [&](size_t t) { rms(x.data() + t * H, l.ln2.data(), c_.eps, H, n.data() + t * H); });
            gemm(pool, l.gu, n.data(), H, T, gu.data(), 2 * F);
            pool.run(T, [&](size_t t) {
                float* g = gu.data() + t * 2 * F;
                for (size_t i = 0; i < F; ++i) g[i] = g[i] / (1.f + std::exp(-g[i])) * g[F + i];
            });
            gemm(pool, l.down, gu.data(), 2 * F, T, x.data(), H, true, l.ls2.data());
        }
        pool.run(T, [&](size_t t) { rms(x.data() + t * H, norm_.data(), c_.eps, H, n.data() + t * H); });
        gemm(pool, out_, n.data(), H, T, lat.data(), L);
        st.frames += T;
        return lat;
    }

    // The rows a causal conv reads before a buffer's first (x [first + rows][cols], zeros at the start of an utterance):
    // the last `keep` of the pass before, held in h, go in, and this pass's take their place
    static void carry(std::vector<float>& h, std::vector<float>& x, size_t first, size_t cols, size_t keep) {
        if (!h.empty()) std::memcpy(x.data() + (first - keep) * cols, h.data(), keep * cols * sizeof(float));
        h.assign(x.end() - static_cast<std::ptrdiff_t>(keep * cols), x.end());
    }

    // The convolutions over the next latents [frames][latent] after s: frames hop() samples
    std::vector<float> body(oobleck::ops::Pool& pool, const float* latents, size_t frames, State& st) const {
        const size_t L = c_.latent;
        constexpr size_t M = 64;                     // rows before a stage's first (a causal conv reads up to 54 back)
        size_t at = 1;                               // the next buffer's rows in st (0 is pre_conv's)
        size_t rows = frames;
        // the upsampling stages, [M + rows][L] each
        std::vector<float> x((M + rows) * L, 0.f);
        std::memcpy(x.data() + M * L, latents, rows * L * sizeof(float));
        for (const Up& u : ups_) {
            const size_t s = u.up.size(), R = rows * s;
            std::vector<float> y((M + R) * L, 0.f);
            for (size_t ph = 0; ph < s; ++ph) gemm(pool, u.up[ph], x.data() + M * L, L, rows, y.data() + (M + ph) * L, s * L);
            carry(st.rows[at++], y, M, L, 6);
            // ConvNeXt: the depthwise conv (causal, kernel 7) and LayerNorm into n, then the MLP onto y
            std::vector<float> n(R * L), h(R * 4 * L);
            pool.run(R, [&](size_t t) {
                float* d = n.data() + t * L;
                const float* yr = y.data() + (M + t) * L;
                for (size_t c = 0; c < L; ++c) d[c] = u.dw_b[c];
                for (size_t j = 0; j < 7; ++j) {
                    const float* xr = yr - (6 - j) * L;
                    for (size_t c = 0; c < L; ++c) d[c] += u.dw[c * 7 + j] * xr[c];
                }
                double sm = 0, sq = 0;
                for (size_t c = 0; c < L; ++c) sm += d[c];
                const double mean = sm / static_cast<double>(L);
                for (size_t c = 0; c < L; ++c) sq += (d[c] - mean) * (d[c] - mean);
                const float m = static_cast<float>(mean), inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(L) + 1e-6));
                for (size_t c = 0; c < L; ++c) d[c] = (d[c] - m) * inv * u.ln_w[c] + u.ln_b[c];
            });
            gemm(pool, u.w1, n.data(), L, R, h.data(), 4 * L);
            pool.run(R, [&](size_t t) {
                float* hr = h.data() + t * 4 * L;
                for (size_t i = 0; i < 4 * L; ++i) hr[i] = 0.5f * hr[i] * (1.f + std::erf(hr[i] * 0.70710678118654752f));
            });
            gemm(pool, u.w2, h.data(), 4 * L, R, y.data() + M * L, L, true, u.gamma.data());
            x.swap(y);
            rows = R;
        }
        // conv0 with the first block's snake: S
        size_t C = c_.decoder_dim, Cp = up64(C);
        std::vector<float> S((M + rows) * Cp, 0.f);
        carry(st.rows[at++], x, M, L, 6);
        gemm(pool, conv0_, x.data() + M * L, L, rows, nullptr, 0, false, nullptr, S.data() + M * Cp, Cp, blocks_[0].snake.data());
        std::vector<float>().swap(x);
        for (size_t i = 0; i < blocks_.size(); ++i) {
            const Block& B = blocks_[i];
            const size_t r = B.rate, R = rows * r, Op = up64(B.out);
            std::vector<float> X((M + R) * Op, 0.f), S2((M + R) * Op, 0.f), Hb((M + R) * Op, 0.f);
            carry(st.rows[at++], S, M, Cp, 1);
            for (size_t ph = 0; ph < r; ++ph)
                gemm(pool, B.up[ph], S.data() + M * Cp, Cp, rows, X.data() + (M + ph) * Op, r * Op, false, nullptr,
                     S2.data() + (M + ph) * Op, r * Op, B.units[0].snake1.data());
            std::vector<float>().swap(S);
            for (size_t u = 0; u < 3; ++u) {
                const Unit& U = B.units[u];
                carry(st.rows[at++], S2, M, Op, 6 * U.dilation);
                gemm(pool, U.c1, S2.data() + M * Op, Op, R, nullptr, 0, false, nullptr, Hb.data() + M * Op, Op, U.snake2.data());
                const float* next = u + 1 < 3 ? B.units[u + 1].snake1.data() : i + 1 < blocks_.size() ? blocks_[i + 1].snake.data() : out_snake_.data();
                gemm(pool, U.c2, Hb.data() + M * Op, Op, R, X.data() + M * Op, Op, true, nullptr, S2.data() + M * Op, Op, next);
            }
            S.swap(S2);
            C = B.out;
            Cp = Op;
            rows = R;
        }
        // the last conv (causal, kernel 7): conv_out's taps sit around the row, so its rows start 3 earlier
        std::vector<float> audio(rows);
        carry(st.rows[at++], S, M, Cp, 6);
        oobleck::ops::conv_out(pool, isa_, S.data() + (M - 3) * Cp, Cp, conv_out_.data(), 7, 1, rows, audio.data());
        for (float& v : audio) v = std::min(1.f, std::max(-1.f, v + conv_out_b_));
        (void)C;
        return audio;
    }

    struct Layer {
        std::vector<float> ln1, ln2, ls1, ls2;
        G qkv, o, gu, down;
    };
    struct Up {
        std::vector<G> up;
        std::vector<float> dw, dw_b, ln_w, ln_b, gamma;
        G w1, w2;
    };
    struct Unit {
        std::vector<float> snake1, snake2;
        G c1, c2;
        size_t dilation = 1;
    };
    struct Block {
        size_t in = 0, out = 0, rate = 1;
        std::vector<float> snake;
        std::vector<G> up;
        std::array<Unit, 3> units;
    };

    Config c_;
    size_t threads_ = 1, hop_ = 1920, bytes_ = 0;
    oobleck::ops::Isa isa_ = oobleck::ops::Isa::scalar;
    std::vector<float> cb_first_, cb_rest_, norm_, conv_out_, out_snake_;
    float conv_out_b_ = 0.f;
    G proj_first_, proj_rest_, pre_, in_, out_, conv0_;
    std::vector<Layer> layers_;
    std::vector<Up> ups_;
    std::vector<Block> blocks_;
};

}  // namespace open_diffusion::qwen3_speech

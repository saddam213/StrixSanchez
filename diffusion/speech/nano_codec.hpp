// NVIDIA's NeMo NanoCodec decoder (nemo-nano-codec-22khz-1.89kbps-21.5fps; audio.cpp's
// framework/codecs/nemo_nano_codec_runtime.cpp, NeMo's CausalHiFiGANDecoder) on the CPU: 8 FSQ codebooks a frame at
// 21.5 frames a second to 22.05 kHz mono audio, 1024 samples a frame. MagpieTTS's codec (speech_magpie.cpp).
//
//   FSQ        each code's 4 digits (dim_base_index, num_levels) as (digit - levels / 2) / (levels / 2): 32 channels
//   pre_conv   a causal conv of kernel 7 (32 -> 864)
//   stages     per rate (8, 8, 4, 2, 2): half-snake (the first half of the channels x + sin(a x)^2 / a, the rest
//              LeakyReLU 0.01), a causal grouped transposed conv (kernel 2r, stride r, each output channel from two inputs,
//              the last r samples of the full output trimmed) that halves the channels, then the residual layer: for
//              each kernel 3, 7, 11 a chain of three blocks of dilation 1, 3, 5 (x + conv_k(half-snake(conv_k,d(
//              half-snake(x))))), the three chains' mean
//   post       half-snake, a causal conv of kernel 3 to one channel, clamped to [-1, 1]
// Every convolution is weight-normed (the GGUF's g and v folded at load as torch's weight_norm: g v / ||v|| per output,
// per input channel for the grouped transposed convs) and causal, so a frame's audio depends on the 24 frames before it:
// the decode runs in chunks of 64 frames with 32 frames before each recomputed, the result that of one pass bit for bit.
// The convolutions are oobleck.hpp's fp32 GEMM over time-major rows (channels padded to multiples of 64 with zero
// weights), the activations and the transposed convs direct loops.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "oobleck.hpp"

namespace open_diffusion::nano_codec {

struct Config {
    size_t input_dim = 32, base_channels = 864, codebooks = 8;
    std::vector<size_t> rates{8, 8, 4, 2, 2}, kernels{3, 7, 11}, dilations{1, 3, 5};
    std::vector<int32_t> levels, base;         // the FSQ's, per digit
    int sample_rate = 22050;
};

// A tensor's values by name (float32), and whether it exists
using Read = std::function<std::vector<float>(const std::string& name, size_t count)>;

class Decoder {
public:
    Decoder(const Config& c, const Read& read, size_t threads = 0) : c_(c) {
        threads_ = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
        isa_ = oobleck::ops::best_isa();
        if (c_.levels.empty() || c_.levels.size() != c_.base.size() || c_.input_dim != c_.codebooks * c_.levels.size())
            throw std::runtime_error("nano_codec: an unsupported FSQ");
        hop_ = 1;
        for (size_t r : c_.rates) hop_ *= r;
        const std::string d = "audio_decoder.";
        pre_ = conv(read, d + "pre_conv.conv", c_.base_channels, c_.input_dim, 7, 1);
        size_t C = c_.base_channels;
        for (size_t s = 0; s < c_.rates.size(); ++s) {
            Stage st;
            const size_t r = c_.rates[s], out = C / 2;
            st.in = C;
            st.out = out;
            st.rate = r;
            st.alpha = read(d + "activations." + std::to_string(s) + ".activation.snake_act.alpha", C / 2);
            // the grouped transposed conv: g [C], v [C][1][2r] folded per input channel
            const std::string p = d + "up_sample_conv_layers." + std::to_string(s) + ".conv";
            const std::vector<float> g = read(p + ".parametrizations.weight.original0", C), v = read(p + ".parametrizations.weight.original1", C * 2 * r);
            st.up.resize(C * 2 * r);
            for (size_t i = 0; i < C; ++i) {
                double n = 0;
                for (size_t k = 0; k < 2 * r; ++k) n += static_cast<double>(v[i * 2 * r + k]) * v[i * 2 * r + k];
                const float sc = g[i] / static_cast<float>(std::sqrt(n));
                for (size_t k = 0; k < 2 * r; ++k) st.up[i * 2 * r + k] = v[i * 2 * r + k] * sc;
            }
            st.up_b = read(p + ".bias", out);
            for (size_t ki = 0; ki < c_.kernels.size(); ++ki)
                for (size_t di = 0; di < c_.dilations.size(); ++di) {
                    const std::string q = d + "res_layers." + std::to_string(s) + ".res_blocks." + std::to_string(ki) + ".res_blocks." + std::to_string(di) + ".";
                    Block b;
                    b.a1 = read(q + "input_activation.activation.snake_act.alpha", out / 2);
                    b.c1 = conv(read, q + "input_conv.conv", out, out, c_.kernels[ki], c_.dilations[di]);
                    b.a2 = read(q + "skip_activation.activation.snake_act.alpha", out / 2);
                    b.c2 = conv(read, q + "skip_conv.conv", out, out, c_.kernels[ki], 1);
                    st.blocks.push_back(std::move(b));
                }
            stages_.push_back(std::move(st));
            C = out;
        }
        post_alpha_ = read(d + "post_activation.activation.snake_act.alpha", C / 2);
        // the last conv: "taps" [3][1][Cp] for conv_out
        {
            const std::string p = d + "post_conv.conv";
            const std::vector<float> g = read(p + ".parametrizations.weight.original0", 1), v = read(p + ".parametrizations.weight.original1", C * 3);
            double n = 0;
            for (float x : v) n += static_cast<double>(x) * x;
            const float sc = g[0] / static_cast<float>(std::sqrt(n));
            post_.assign(3 * up64(C), 0.f);
            for (size_t i = 0; i < C; ++i)
                for (size_t k = 0; k < 3; ++k) post_[k * up64(C) + i] = v[i * 3 + k] * sc;
            post_b_ = read(p + ".bias", 1)[0];
        }
        last_ = C;
    }

    size_t hop() const { return hop_; }
    int sample_rate() const { return c_.sample_rate; }
    size_t bytes() const { return bytes_; }

    // The audio of codes [frames][codebooks]; keep_going (may be empty) is asked between chunks, false stops (empty)
    std::vector<float> decode(const int32_t* codes, size_t frames, const std::function<bool()>& keep_going = {}) const {
        std::vector<float> audio(frames * hop_);
        if (frames == 0) return audio;
        // FSQ
        const size_t D = c_.input_dim, dims = c_.levels.size();
        std::vector<float> x(frames * D);
        for (size_t f = 0; f < frames; ++f)
            for (size_t g = 0; g < c_.codebooks; ++g) {
                const int32_t idx = codes[f * c_.codebooks + g];
                for (size_t d = 0; d < dims; ++d) {
                    const int32_t digit = (idx / c_.base[d]) % c_.levels[d], half = c_.levels[d] / 2;
                    x[f * D + g * dims + d] = static_cast<float>(digit - half) / static_cast<float>(half);
                }
            }
        oobleck::ops::Pool pool(threads_);
        constexpr size_t kChunk = 64, kContext = 32;
        for (size_t f0 = 0; f0 < frames; f0 += kChunk) {
            if (keep_going && !keep_going()) return {};
            const size_t f1 = std::min(frames, f0 + kChunk), ctx = std::min(f0, kContext);
            const std::vector<float> a = run(pool, x.data() + (f0 - ctx) * D, f1 - f0 + ctx);
            std::memcpy(audio.data() + f0 * hop_, a.data() + ctx * hop_, (f1 - f0) * hop_ * sizeof(float));
        }
        return audio;
    }

private:
    static constexpr size_t P = oobleck::ops::PANEL;
    static size_t up64(size_t n) { return (n + P - 1) / P * P; }

    struct G {
        oobleck::ops::avector<float> w;             // "conv64" [n / 64][taps cin][64]
        std::vector<float> b;
        std::vector<ptrdiff_t> off;
        size_t cin = 0, n = 0;
    };
    struct Block {
        std::vector<float> a1, a2;
        G c1, c2;
    };
    struct Stage {
        size_t in = 0, out = 0, rate = 1;
        std::vector<float> alpha, up, up_b;         // up [in][2r]
        std::vector<Block> blocks;
    };

    // A weight-normed causal conv (g [out], v [out][in][k]) packed for the GEMM
    G conv(const Read& read, const std::string& p, size_t out, size_t in, size_t k, size_t d) {
        const std::vector<float> g = read(p + ".parametrizations.weight.original0", out), v = read(p + ".parametrizations.weight.original1", out * in * k);
        G c;
        c.cin = in;
        c.n = up64(out);
        c.w.assign(c.n / P * k * in * P, 0.f);
        for (size_t o = 0; o < out; ++o) {
            double n = 0;
            for (size_t e = 0; e < in * k; ++e) n += static_cast<double>(v[o * in * k + e]) * v[o * in * k + e];
            const float sc = g[o] / static_cast<float>(std::sqrt(n));
            for (size_t i = 0; i < in; ++i)
                for (size_t j = 0; j < k; ++j) c.w[((o / P) * k * in + j * in + i) * P + o % P] = v[(o * in + i) * k + j] * sc;
        }
        c.b.assign(c.n, 0.f);
        const std::vector<float> b = read(p + ".bias", out);
        std::copy(b.begin(), b.end(), c.b.begin());
        for (size_t j = 0; j < k; ++j) c.off.push_back((static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(k - 1)) * static_cast<ptrdiff_t>(d));
        bytes_ += c.w.size() * 4;
        return c;
    }

    void gemm(oobleck::ops::Pool& pool, const G& g, const float* x, size_t ldx, size_t rows, float* y, size_t ldy, bool add) const {
        oobleck::ops::Conv c{};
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
        c.add = add;
        oobleck::ops::run(pool, isa_, {c});
    }

    // y = half-snake(x) over rows of C channels (stride ld)
    static void half_snake(oobleck::ops::Pool& pool, const float* x, float* y, size_t rows, size_t C, size_t ld, const std::vector<float>& a) {
        const size_t h = C / 2;
        pool.run((rows + 255) / 256, [&](size_t blk) {
            for (size_t t = blk * 256; t < std::min(rows, blk * 256 + 256); ++t) {
                const float* xr = x + t * ld;
                float* yr = y + t * ld;
                for (size_t c = 0; c < h; ++c) {
                    const float s = std::sin(a[c] * xr[c]);
                    yr[c] = xr[c] + s * s / a[c];
                }
                for (size_t c = h; c < C; ++c) yr[c] = xr[c] >= 0.f ? xr[c] : 0.01f * xr[c];
            }
        });
    }

    // The decoder over input frames [frames][input_dim] (zeros before them): frames hop() samples
    std::vector<float> run(oobleck::ops::Pool& pool, const float* in, size_t frames) const {
        constexpr size_t M = 128;                    // zero rows before a stage's first (a conv reads up to 50 back)
        const size_t D = c_.input_dim;
        std::vector<float> xin((M + frames) * D, 0.f);
        std::memcpy(xin.data() + M * D, in, frames * D * sizeof(float));
        size_t C = c_.base_channels, Cp = up64(C), rows = frames;
        std::vector<float> x((M + rows) * Cp, 0.f);
        gemm(pool, pre_, xin.data() + M * D, D, rows, x.data() + M * Cp, Cp, false);
        for (const Stage& st : stages_) {
            // half-snake, the grouped transposed conv
            std::vector<float> s((M + rows) * Cp, 0.f);
            half_snake(pool, x.data() + M * Cp, s.data() + M * Cp, rows, C, Cp, st.alpha);
            const size_t r = st.rate, O = st.out, Op = up64(O), R = rows * r, K = 2 * r;
            std::vector<float> y((M + R) * Op, 0.f);
            pool.run((R + 255) / 256, [&](size_t blk) {
                for (size_t t = blk * 256; t < std::min(R, blk * 256 + 256); ++t) {
                    const size_t q = t / r, ph = t % r;
                    const float* s0 = s.data() + (M + q) * Cp;
                    const float* s1 = s.data() + (M + q - 1) * Cp;    // the zero rows before the first
                    float* yr = y.data() + (M + t) * Op;
                    for (size_t o = 0; o < O; ++o) {
                        float v = st.up_b[o];
                        for (size_t j = 2 * o; j < 2 * o + 2; ++j) v += s0[j] * st.up[j * K + ph] + s1[j] * st.up[j * K + ph + r];
                        yr[o] = v;
                    }
                }
            });
            std::vector<float>().swap(s);
            C = O;
            Cp = Op;
            rows = R;
            // the residual layer: three chains, their mean
            std::vector<float> acc((M + rows) * Cp, 0.f), br((M + rows) * Cp, 0.f), h((M + rows) * Cp, 0.f), h2((M + rows) * Cp, 0.f);
            const size_t nd = c_.dilations.size();
            for (size_t ki = 0; ki < c_.kernels.size(); ++ki) {
                std::memcpy(br.data() + M * Cp, y.data() + M * Cp, rows * Cp * sizeof(float));
                for (size_t di = 0; di < nd; ++di) {
                    const Block& b = st.blocks[ki * nd + di];
                    half_snake(pool, br.data() + M * Cp, h.data() + M * Cp, rows, C, Cp, b.a1);
                    gemm(pool, b.c1, h.data() + M * Cp, Cp, rows, h2.data() + M * Cp, Cp, false);
                    half_snake(pool, h2.data() + M * Cp, h.data() + M * Cp, rows, C, Cp, b.a2);
                    gemm(pool, b.c2, h.data() + M * Cp, Cp, rows, br.data() + M * Cp, Cp, true);
                }
                float* a = acc.data() + M * Cp;
                const float* bb = br.data() + M * Cp;
                const size_t n = rows * Cp;
                pool.run((n + 65535) / 65536, [&](size_t k) {
                    for (size_t e = k * 65536; e < std::min(n, k * 65536 + 65536); ++e) a[e] += bb[e];
                });
            }
            const float inv = 1.f / static_cast<float>(c_.kernels.size());
            {
                float* a = acc.data() + M * Cp;
                const size_t n = rows * Cp;
                pool.run((n + 65535) / 65536, [&](size_t k) {
                    for (size_t e = k * 65536; e < std::min(n, k * 65536 + 65536); ++e) a[e] *= inv;
                });
            }
            x.swap(acc);
        }
        // post: half-snake, the causal conv of kernel 3 (conv_out's taps sit around the row: its rows start 1 earlier)
        std::vector<float> s((M + rows) * Cp, 0.f);
        half_snake(pool, x.data() + M * Cp, s.data() + M * Cp, rows, C, Cp, post_alpha_);
        std::vector<float> audio(rows);
        oobleck::ops::conv_out(pool, isa_, s.data() + (M - 1) * Cp, Cp, post_.data(), 3, 1, rows, audio.data());
        for (float& v : audio) v = std::min(1.f, std::max(-1.f, v + post_b_));
        return audio;
    }

    Config c_;
    size_t threads_ = 1, hop_ = 1024, bytes_ = 0, last_ = 0;
    oobleck::ops::Isa isa_ = oobleck::ops::Isa::scalar;
    G pre_;
    std::vector<Stage> stages_;
    std::vector<float> post_alpha_, post_;
    float post_b_ = 0.f;
};

}  // namespace open_diffusion::nano_codec

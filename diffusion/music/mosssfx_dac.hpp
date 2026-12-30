// MOSS-SoundEffect v2's DAC decoder on the CPU (the upstream diffsynth/models/dac_vae.py DAC.decode of a continuous
// model: post_quant_conv, then Decoder), from the weights of audio.cpp's GGUF ("vae/*": its conversion folded the weight
// norms, float32):
//   post_quant_conv (1 x 1, 128 -> 128), conv (kernel 7, 128 -> 2048), five blocks (Snake, a transposed conv of stride
//   s = 8, 5, 4, 3, 2, kernel 2 s, padding ceil(s / 2), output padding s % 2, halving the channels; three residual units
//   of dilation 1, 3, 9: x += conv(kernel 1)(snake(conv(kernel 7)(snake x)))), Snake, conv (kernel 7, 64 -> 1), tanh.
//   960 samples a latent frame at 48 kHz, mono. Snake is DAC's: x + sin(alpha x)^2 / (alpha + 1e-9).
// Every conv is oobleck.hpp's fp32 GEMM (higgs_codec.hpp's decoder, at these sizes), on the machine's threads. A sound of
// n samples decodes the canvas's first ceil(n / 960) frames and 32 more (the decoder's reach is about 12 frames), so its
// samples are the whole canvas's.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf.hpp"
#include "higgs_codec.hpp"
#include "oobleck.hpp"

namespace open_diffusion::mosssfx {

class Dac {
public:
    explicit Dac(const gguf::File& g, const std::string& prefix = "vae/") {
        using higgs::pack_conv;
        using higgs::snake_of;
        isa_ = higgs::ops::best_isa();
        threads_ = std::max(1u, std::thread::hardware_concurrency());
        const auto f = [&](const std::string& n, size_t count) { return g.floats(prefix + n, count); };
        const auto conv = [&](const std::string& n, size_t out, size_t in, size_t taps) {
            const std::vector<float> w = f(n + ".weight", out * in * taps), b = f(n + ".bias", out);
            return pack_conv(out, in, taps, [&](size_t o, size_t i, size_t j) { return w[(o * in + i) * taps + j]; }, &b);
        };
        post_ = conv("post_quant_conv", kLatent, kLatent, 1);
        conv0_ = conv("decoder.model.0", kDim, kLatent, 7);
        size_t ch = kDim;
        for (size_t i = 0; i < 5; ++i) {
            const std::string p = "decoder.model." + std::to_string(i + 1) + ".block.";
            Block B;
            B.stride = kRates[i];
            B.in = ch;
            B.out = ch / 2;
            const size_t s = B.stride, kt = 2 * s;
            B.snake = snake_of(f(p + "0.alpha", B.in), B.in);
            const std::vector<float> w = f(p + "1.weight", B.in * B.out * kt);       // [in, out, 2 s]
            B.bias = f(p + "1.bias", B.out);
            for (size_t ph = 0; ph < s; ++ph)
                B.phases.push_back(pack_conv(B.out, B.in, 2, [&](size_t o, size_t c, size_t j) {
                    return w[(c * B.out + o) * kt + ph + j * s];
                }, &B.bias));
            const size_t dil[3] = {1, 3, 9};
            for (size_t u = 0; u < 3; ++u) {
                const std::string q = p + std::to_string(u + 2) + ".block.";
                Unit& U = B.units[u];
                U.snake1 = snake_of(f(q + "0.alpha", B.out), B.out);
                U.conv1 = conv(q.substr(0, q.size()) + "1", B.out, B.out, 7);
                U.snake2 = snake_of(f(q + "2.alpha", B.out), B.out);
                U.conv2 = conv(q + "3", B.out, B.out, 1);
                U.dilation = dil[u];
            }
            ch = B.out;
            blocks_.push_back(std::move(B));
        }
        snake_ = snake_of(f("decoder.model.6.alpha", ch), ch);
        last_w_ = f("decoder.model.7.weight", ch * 7);                                // [1, 64, 7]
        last_b_ = f("decoder.model.7.bias", 1)[0];
    }

    static constexpr size_t kLatent = 128, kDim = 2048, kHop = 960, kMargin = 32;

    // latents [frames, 128] (frame-major, the DiT's rows) -> the first `samples` samples (frames x 960 at most).
    std::vector<float> decode(const float* latents, size_t frames, size_t samples) const {
        namespace ops = higgs::ops;
        using higgs::Act;
        if (samples > frames * kHop) throw std::runtime_error("mosssfx: the sound is longer than its latents");
        const size_t F = std::min(frames, (samples + kHop - 1) / kHop + kMargin);
        cpu_text::Pool pool(threads_);
        const size_t M = 27;
        // post_quant_conv into lat (with conv0's margin of 3)
        Act in(F, kLatent, 0), lat(F, post_.n, 3);
        for (size_t t = 0; t < F; ++t) std::memcpy(in.row(static_cast<ptrdiff_t>(t)), latents + t * kLatent, kLatent * sizeof(float));
        {
            ops::Conv c{};
            c.x = in.row(0);
            c.ldx = in.ch;
            c.off[0] = 0;
            c.taps = 1;
            c.cin = kLatent;
            c.w32 = post_.w.data();
            c.bias = post_.b.data();
            c.n = post_.n;
            c.rows = F;
            c.y = lat.row(0);
            c.ystep = lat.ch;
            ops::run(pool, isa_, {c});
        }
        // conv0, then block 0's snake
        size_t ch = kDim;
        Act x(F, ch, M), s(F, ch, M);
        {
            ops::Conv cv{};
            cv.x = lat.row(0);
            cv.ldx = lat.ch;
            for (size_t j = 0; j < 7; ++j) cv.off[j] = static_cast<ptrdiff_t>(j) - 3;
            cv.taps = 7;
            cv.cin = kLatent;
            cv.w32 = conv0_.w.data();
            cv.bias = conv0_.b.data();
            cv.n = conv0_.n;
            cv.rows = F;
            cv.y = x.row(0);
            cv.ystep = ch;
            cv.s = s.row(0);
            cv.sstep = ch;
            cv.snake = blocks_[0].snake.data();
            ops::run(pool, isa_, {cv});
        }
        size_t len = F;
        for (size_t i = 0; i < blocks_.size(); ++i) {
            const Block& B = blocks_[i];
            const size_t st = B.stride, pad = (st + 1) / 2, out_len = len * st, oc = B.out;
            Act nx(out_len, oc, M), ns(out_len, oc, M), h(out_len, oc, M);
            std::vector<ops::Conv> phases;
            for (size_t ph = 0; ph < st; ++ph) {
                const ptrdiff_t q0 = (static_cast<ptrdiff_t>(pad) - static_cast<ptrdiff_t>(ph) + static_cast<ptrdiff_t>(st) - 1) /
                                     static_cast<ptrdiff_t>(st);
                const ptrdiff_t t0 = q0 * static_cast<ptrdiff_t>(st) + static_cast<ptrdiff_t>(ph) - static_cast<ptrdiff_t>(pad);
                if (t0 >= static_cast<ptrdiff_t>(out_len)) continue;
                const size_t count = (out_len - static_cast<size_t>(t0) + st - 1) / st;
                ops::Conv cv{};
                cv.x = s.row(q0);
                cv.ldx = s.ch;
                cv.off[0] = 0;
                cv.off[1] = -1;
                cv.taps = 2;
                cv.cin = B.in;
                cv.w32 = B.phases[ph].w.data();
                cv.bias = B.phases[ph].b.data();
                cv.n = B.phases[ph].n;
                cv.rows = count;
                cv.y = nx.row(t0);
                cv.ystep = st * oc;
                cv.s = ns.row(t0);
                cv.sstep = st * oc;
                cv.snake = B.units[0].snake1.data();
                phases.push_back(cv);
            }
            ops::run(pool, isa_, phases);
            x = std::move(nx);
            s = std::move(ns);
            for (size_t u = 0; u < 3; ++u) {
                const std::vector<float>& next = u < 2 ? B.units[u + 1].snake1 : i + 1 < blocks_.size() ? blocks_[i + 1].snake : snake_;
                unit(pool, B.units[u], x, s, h, next);
            }
            ch = oc;
            len = out_len;
        }
        // the last conv (64 -> 1, kernel 7) over the snake's output, its bias, tanh
        std::vector<float> out(len);
        std::vector<float> w2(7 * ch);
        for (size_t j = 0; j < 7; ++j)
            for (size_t c = 0; c < ch; ++c) w2[j * ch + c] = last_w_[c * 7 + j];
        Act sc(len, ch, 3);
        for (size_t t = 0; t < len; ++t) std::memcpy(sc.row(static_cast<ptrdiff_t>(t)), s.row(static_cast<ptrdiff_t>(t)), ch * sizeof(float));
        ops::conv_out(pool, isa_, sc.row(0), ch, w2.data(), 7, 1, len, out.data());
        out.resize(samples);
        for (float& v : out) v = std::tanh(v + last_b_);
        return out;
    }

private:
    struct Unit {
        std::vector<float> snake1, snake2;
        higgs::ConvW conv1, conv2;
        size_t dilation = 1;
    };
    struct Block {
        size_t stride = 1, in = 0, out = 0;
        std::vector<float> snake, bias;
        std::vector<higgs::ConvW> phases;
        Unit units[3];
    };
    static constexpr size_t kRates[5] = {8, 5, 4, 3, 2};

    // x += conv2(snake2(conv1(s))), s = snake1(x) on entry; s = next_snake(x) on return; h scratch
    void unit(cpu_text::Pool& pool, const Unit& u, higgs::Act& x, higgs::Act& s, higgs::Act& h,
              const std::vector<float>& next_snake) const {
        namespace ops = higgs::ops;
        const size_t n = x.rows, C = x.ch;
        const auto conv = [&](const higgs::ConvW& w, const higgs::Act& in, size_t dilation, float* y, bool add, float* sn,
                              const float* snake) {
            ops::Conv c{};
            c.x = in.row(0);
            c.ldx = in.ch;
            for (size_t j = 0; j < w.taps; ++j)
                c.off[j] = (static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(w.taps / 2)) * static_cast<ptrdiff_t>(dilation);
            c.taps = w.taps;
            c.cin = w.in;
            c.w32 = w.w.data();
            c.bias = w.b.empty() ? nullptr : w.b.data();
            c.n = w.n;
            c.rows = n;
            c.y = y;
            c.ystep = C;
            c.add = add;
            c.s = sn;
            c.sstep = C;
            c.snake = snake;
            ops::run(pool, isa_, {c});
        };
        conv(u.conv1, s, u.dilation, nullptr, false, h.row(0), u.snake2.data());
        conv(u.conv2, h, 1, x.row(0), true, s.row(0), next_snake.data());
    }

    higgs::ops::Isa isa_ = higgs::ops::Isa::scalar;
    size_t threads_ = 1;
    higgs::ConvW post_, conv0_;
    std::vector<Block> blocks_;
    std::vector<float> snake_, last_w_;
    float last_b_ = 0.f;
};

}  // namespace open_diffusion::mosssfx

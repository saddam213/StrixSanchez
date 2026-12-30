// The Higgs Audio v2 tokenizer (Boson AI's; transformers' HiggsAudioV2TokenizerModel) on the CPU, from the weights of
// an audio.cpp GGUF of OmniVoice or Reverb ("audio_tokenizer_weights/*" and its embedded audio_tokenizer/config.json):
// 8 codebooks of 1024 codes at 25 frames a second of 24 kHz mono audio.
//
//   decode   codes [frames][8] -> audio: the RVQ's codebook vectors through each quantizer's project_out, summed;
//            fc2 (1024 -> 256); DAC's decoder (transformers' DacDecoder): conv1 (kernel 7, 256 -> 1024), five blocks
//            (snake, a transposed conv of stride s = 8, 5, 4, 2, 3, kernel 2s, padding ceil(s / 2), output padding
//            s % 2, halving the channels; three residual units of dilation 1, 3, 9: x += conv2(snake(conv1(snake x)))),
//            snake, conv2 (kernel 7, 32 -> 1). No tanh (Higgs removes it). 960 samples a frame.
//   encode   24 kHz audio (a multiple of 960 samples) -> codes: the semantic path (HuBERT base on the audio at 16 kHz
//            padded 160 samples a side, the mean of its 13 hidden states, every second frame, then the semantic
//            encoder: a conv and two blocks of ELU residual units and a conv) beside the acoustic path (DAC's encoder:
//            conv1, five blocks of three residual units, snake and a strided conv doubling the channels, snake,
//            conv2 2048 -> 256; the input padded by 480 samples a side when its frames would not match the semantic
//            path's), concatenated [256 | 768], fc (1024 -> 1024), then the RVQ: per quantizer project_in (-> 64), the
//            nearest codebook vector (Euclidean), project_out, the residual less it.
//
// Every conv and Linear is oobleck.hpp's fp32 GEMM (ops::run with fp32 weights: time-major activations, the taps
// summed into one product, the epilogue's bias, residual add and snake), on the machine's threads. Snake is DAC's: x +
// sin(alpha x)^2 / (alpha + 1e-9). The weights are the GGUF's (Q8_0 and F16 dequantized to fp32 at load). Channel
// counts are padded to whole groups of 64 with zero weights where a layer has fewer (the decoder's last block, 32).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "audio_frontend.hpp"
#include "cpu_text.hpp"
#include "gguf.hpp"
#include "oobleck.hpp"

namespace open_diffusion::higgs {

using cpu_text::avector;
using cpu_text::Pool;
namespace ops = oobleck::ops;

// The codec's shapes (audio_tokenizer/config.json).
struct Config {
    size_t sample_rate = 24000, hop = 960, codebooks = 8, codebook_size = 1024, codebook_dim = 64, hidden = 1024;
    size_t acoustic = 256, enc_hidden = 64, dec_hidden = 1024, semantic = 768, semantic_rate = 16000;
    std::vector<size_t> down = {8, 5, 4, 2, 3}, up = {8, 5, 4, 2, 3};
    size_t hubert_layers = 12, hubert_heads = 12, hubert_ffn = 3072;
    float ln_eps = 1e-5f;
    std::vector<size_t> conv_dim, conv_kernel, conv_stride;
    size_t pos_kernel = 128, pos_groups = 16;
    size_t sem_kernel = 3, sem_blocks = 2;
    std::vector<size_t> block_dilations = {1, 1};
};

inline Config config_of(const nlohmann::json& j) {
    Config c;
    c.sample_rate = j.value("sample_rate", 24000);
    c.codebook_size = j.value("codebook_size", 1024);
    c.codebook_dim = j.value("codebook_dim", 64);
    const auto& a = j.at("acoustic_model_config");
    c.hop = a.value("hop_length", 960);
    c.acoustic = a.value("hidden_size", 256);
    c.enc_hidden = a.value("encoder_hidden_size", 64);
    c.dec_hidden = a.value("decoder_hidden_size", 1024);
    c.down = a.at("downsampling_ratios").get<std::vector<size_t>>();
    c.up = a.at("upsampling_ratios").get<std::vector<size_t>>();
    const auto& s = j.at("semantic_model_config");
    c.semantic = s.value("hidden_size", 768);
    c.hubert_layers = s.value("num_hidden_layers", 12);
    c.hubert_heads = s.value("num_attention_heads", 12);
    c.hubert_ffn = s.value("intermediate_size", 3072);
    c.ln_eps = s.value("layer_norm_eps", 1e-5f);
    c.conv_dim = s.at("conv_dim").get<std::vector<size_t>>();
    c.conv_kernel = s.at("conv_kernel").get<std::vector<size_t>>();
    c.conv_stride = s.at("conv_stride").get<std::vector<size_t>>();
    c.pos_kernel = s.value("num_conv_pos_embeddings", 128);
    c.pos_groups = s.value("num_conv_pos_embedding_groups", 16);
    c.semantic_rate = j.value("semantic_sample_rate", 16000);
    c.sem_kernel = j.value("kernel_size", 3);
    c.sem_blocks = j.at("strides").size();
    c.block_dilations = j.at("block_dilations").get<std::vector<size_t>>();
    c.hidden = c.acoustic + c.semantic;
    size_t hop = 1;
    for (size_t s2 : c.down) hop *= s2;
    if (hop != c.hop || c.up != c.down || c.hidden != 1024 || c.conv_dim.size() != c.conv_kernel.size() ||
        c.conv_dim.size() != c.conv_stride.size() || j.at("strides") != nlohmann::json::array({1, 1}))
        throw std::runtime_error("higgs: the audio tokenizer's config.json is not the Higgs Audio v2 tokenizer's");
    return c;
}

// A conv (or Linear: taps 1) as ops::run's fp32 weights: [n / 64][taps cin][64], n the outputs padded to 64.
struct ConvW {
    avector<float> w;
    std::vector<float> b;                                                     // n (padded), or empty
    size_t out = 0, n = 0, in = 0, taps = 0;
};

// w(o, c, j): the weight of output o, input c, tap j.
template <class W>
inline ConvW pack_conv(size_t out, size_t in, size_t taps, W w, const std::vector<float>* bias) {
    ConvW c;
    c.out = out;
    c.n = (out + ops::PANEL - 1) / ops::PANEL * ops::PANEL;
    c.in = in;
    c.taps = taps;
    c.w.assign(c.n * in * taps, 0.f);
    const size_t K = in * taps;
    for (size_t o = 0; o < out; ++o) {
        float* g = c.w.data() + (o / ops::PANEL) * K * ops::PANEL + o % ops::PANEL;
        for (size_t j = 0; j < taps; ++j)
            for (size_t i = 0; i < in; ++i) g[(j * in + i) * ops::PANEL] = w(o, i, j);
    }
    if (bias) {
        c.b.assign(c.n, 0.f);
        std::copy(bias->begin(), bias->begin() + static_cast<std::ptrdiff_t>(out), c.b.begin());
    }
    return c;
}

// Time-major activations [rows][ch] with `margin` zero rows before row 0 and after the last (a conv's padding).
struct Act {
    avector<float> buf;
    size_t rows = 0, ch = 0, margin = 0;
    Act() = default;
    Act(size_t r, size_t c, size_t m) : buf((r + 2 * m) * c, 0.f), rows(r), ch(c), margin(m) {}
    float* row(ptrdiff_t r) { return buf.data() + (static_cast<ptrdiff_t>(margin) + r) * static_cast<ptrdiff_t>(ch); }
    const float* row(ptrdiff_t r) const { return buf.data() + (static_cast<ptrdiff_t>(margin) + r) * static_cast<ptrdiff_t>(ch); }
};

// A snake's [2][n]: alpha, 1 / (alpha + 1e-9).
inline std::vector<float> snake_of(const std::vector<float>& alpha, size_t n) {
    std::vector<float> s(2 * n, 0.f);
    for (size_t i = 0; i < alpha.size() && i < n; ++i) {
        s[i] = alpha[i];
        s[n + i] = 1.f / (alpha[i] + 1e-9f);
    }
    return s;
}

inline float gelu_erf(float x) { return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f)); }
inline float elu(float x) { return x > 0.f ? x : std::expm1(x); }

class Codec {
public:
    // The tokenizer of g ("audio_tokenizer_weights/" and its config). encoder: also the encoder (HuBERT and the
    // acoustic encoder, about 0.6 GB in fp32), for reference voices.
    Codec(const gguf::File& g, bool encoder);
    // The same tokenizer under other names: tensors at prefix + its names (Boson's own checkpoint: Higgs Audio v3 TTS's
    // "tied.embedding.modality_embeddings.0.model."), its shapes c (a file that embeds no config).
    Codec(const gguf::File& g, bool encoder, const Config& c, std::string prefix);

    const Config& config() const { return c_; }
    bool has_encoder() const { return encoder_; }
    void load_encoder(const gguf::File& g);
    void release_encoder();

    // codes [frames][codebooks] -> frames * hop samples at sample_rate.
    std::vector<float> decode(const std::vector<int32_t>& codes, size_t frames) const;
    // samples (24 kHz mono, a multiple of hop) -> codes [frames][codebooks].
    std::vector<int32_t> encode(const std::vector<float>& audio, size_t* frames) const;

    // HuBERT's mean hidden state at 50 Hz of 16 kHz samples (for the reference checks).
    std::vector<float> hubert_mean(const std::vector<float>& audio16, size_t* rows) const;

private:
    struct Unit {
        std::vector<float> snake1, snake2;
        ConvW conv1, conv2;
        size_t dilation = 1;
    };
    struct DecBlock {
        size_t stride = 1, in = 0, out = 0;
        std::vector<float> snake;
        std::vector<ConvW> phases;                                            // the transposed conv, one per output phase
        std::vector<float> bias;
        Unit units[3];
    };
    struct EncBlock {
        size_t stride = 1, in = 0, out = 0;
        Unit units[3];
        std::vector<float> snake;
        ConvW conv;                                                           // one tap of 2 s in inputs
    };
    struct HubertLayer {
        ConvW q, k, v, o, ff1, ff2;
        std::vector<float> ln_w, ln_b, fln_w, fln_b;
    };
    struct SemUnit {
        ConvW conv1, conv2;
        size_t dilation = 1;
    };
    struct SemBlock {
        std::vector<SemUnit> units;
        ConvW conv;
    };

    std::vector<float> f(const gguf::File& g, const std::string& name, size_t count) const {
        return g.floats(prefix_ + name, count);
    }
    ConvW conv_w(const gguf::File& g, const std::string& name, size_t out, size_t in, size_t taps, bool bias) const {
        const std::vector<float> w = f(g, name + ".weight", out * in * taps);
        std::vector<float> b;
        if (bias) b = f(g, name + ".bias", out);
        return pack_conv(out, in, taps, [&](size_t o, size_t i, size_t j) { return w[(o * in + i) * taps + j]; },
                         bias ? &b : nullptr);
    }
    ConvW linear_w(const gguf::File& g, const std::string& name, size_t out, size_t in, bool bias = true) const {
        return conv_w(g, name, out, in, 1, bias);
    }
    Unit unit_w(const gguf::File& g, const std::string& p, size_t ch, size_t dilation) const {
        Unit u;
        u.snake1 = snake_of(f(g, p + "snake1.alpha", ch), (ch + 63) / 64 * 64);
        u.conv1 = conv_w(g, p + "conv1", ch, ch, 7, true);
        u.snake2 = snake_of(f(g, p + "snake2.alpha", ch), (ch + 63) / 64 * 64);
        u.conv2 = conv_w(g, p + "conv2", ch, ch, 1, true);
        u.dilation = dilation;
        return u;
    }

    // One conv over rows [0, rows) of out from in: out row m = sum_j sum_c in[(m + off_j)][c] w, off_j = (j - taps / 2)
    // dilation; the epilogue as ops::Conv's.
    void conv(Pool& pool, const ConvW& w, const Act& in, size_t dilation, float* y, size_t ystep, bool add, float* s,
              size_t sstep, const float* snake, size_t rows) const {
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
        c.rows = rows;
        c.y = y;
        c.ystep = ystep;
        c.add = add;
        c.s = s;
        c.sstep = sstep;
        c.snake = snake;
        ops::run(pool, isa_, {c});
    }
    // A Linear over rows of x (row stride ldx) into y (row stride ldy, w.n wide written).
    void linear(Pool& pool, const ConvW& w, const float* x, size_t ldx, size_t rows, float* y, size_t ldy,
                bool add = false) const {
        ops::Conv c{};
        c.x = x;
        c.ldx = ldx;
        c.off[0] = 0;
        c.taps = 1;
        c.cin = w.in;
        c.w32 = w.w.data();
        c.bias = w.b.empty() ? nullptr : w.b.data();
        c.n = w.n;
        c.rows = rows;
        c.y = y;
        c.ystep = ldy;
        c.add = add;
        ops::run(pool, isa_, {c});
    }

    void dac_unit(Pool& pool, const Unit& u, Act& x, Act& s, Act& h, const std::vector<float>& next_snake) const;
    void layer_norm(Pool& pool, float* x, size_t rows, size_t n, const std::vector<float>& w, const std::vector<float>& b) const;

    Config c_;
    std::string prefix_ = "audio_tokenizer_weights/";
    ops::Isa isa_ = ops::Isa::scalar;
    size_t threads_ = 1;
    bool encoder_ = false;
    // decoder
    std::vector<avector<float>> codebook_;                                    // [codebooks][size][dim]
    std::vector<ConvW> project_in_, project_out_;
    ConvW fc2_, dconv1_, dconv2_;
    std::vector<float> dsnake_;
    std::vector<DecBlock> dblocks_;
    // encoder
    ConvW fc_, econv1_, econv2_;
    std::vector<float> esnake_;
    std::vector<EncBlock> eblocks_;
    std::vector<ConvW> fe_conv_;                                              // HuBERT's feature extractor
    std::vector<float> fe_gn_w_, fe_gn_b_, fp_ln_w_, fp_ln_b_, enc_ln_w_, enc_ln_b_;
    ConvW fp_;
    std::vector<ConvW> pos_;                                                  // per group
    std::vector<float> pos_b_;
    std::vector<HubertLayer> hubert_;
    ConvW sem_conv_;
    std::vector<SemBlock> sem_blocks_;
};

inline Config file_config(const gguf::File& g) {
    const std::vector<char> cfg = g.file("audio_tokenizer/config.json");
    return config_of(nlohmann::json::parse(cfg.begin(), cfg.end()));
}

inline Codec::Codec(const gguf::File& g, bool encoder) : Codec(g, encoder, file_config(g), "audio_tokenizer_weights/") {}

inline Codec::Codec(const gguf::File& g, bool encoder, const Config& c, std::string prefix) : c_(c), prefix_(std::move(prefix)) {
    isa_ = ops::best_isa();
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    // the quantizers
    for (size_t q = 0; q < c_.codebooks; ++q) {
        const std::string p = "quantizer.quantizers." + std::to_string(q) + ".";
        const std::vector<float> e = f(g, p + "codebook.embed", c_.codebook_size * c_.codebook_dim);
        codebook_.emplace_back(e.begin(), e.end());
        project_out_.push_back(linear_w(g, p + "project_out", c_.hidden, c_.codebook_dim));
        project_in_.push_back(linear_w(g, p + "project_in", c_.codebook_dim, c_.hidden));
    }
    fc2_ = linear_w(g, "fc2", c_.acoustic, c_.hidden);
    // DAC's decoder
    const std::string d = "acoustic_decoder.";
    dconv1_ = conv_w(g, d + "conv1", c_.dec_hidden, c_.acoustic, 7, true);
    size_t ch = c_.dec_hidden;
    for (size_t i = 0; i < c_.up.size(); ++i) {
        const std::string p = d + "block." + std::to_string(i) + ".";
        DecBlock B;
        B.stride = c_.up[i];
        B.in = ch;
        B.out = ch / 2;
        const size_t s = B.stride, kt = 2 * s;
        B.snake = snake_of(f(g, p + "snake1.alpha", B.in), (B.in + 63) / 64 * 64);
        const std::vector<float> w = f(g, p + "conv_t1.weight", B.in * B.out * kt);            // [in, out, 2 s]
        B.bias = f(g, p + "conv_t1.bias", B.out);
        // phase ph (output t with (t + pad) % s == ph): taps input q (kernel ph) and q - 1 (kernel ph + s)
        for (size_t ph = 0; ph < s; ++ph)
            B.phases.push_back(pack_conv(B.out, B.in, 2, [&](size_t o, size_t c, size_t j) {
                return w[(c * B.out + o) * kt + ph + j * s];
            }, &B.bias));
        const size_t dil[3] = {1, 3, 9};
        for (size_t u = 0; u < 3; ++u)
            B.units[u] = unit_w(g, p + "res_unit" + std::to_string(u + 1) + ".", B.out, dil[u]);
        ch = B.out;
        dblocks_.push_back(std::move(B));
    }
    dsnake_ = snake_of(f(g, d + "snake1.alpha", ch), (ch + 63) / 64 * 64);
    dconv2_ = conv_w(g, d + "conv2", 1, ch, 7, true);
    if (encoder) load_encoder(g);
}

inline void Codec::load_encoder(const gguf::File& g) {
    if (encoder_) return;
    fc_ = linear_w(g, "fc", c_.hidden, c_.hidden);
    // DAC's encoder
    const std::string e = "acoustic_encoder.";
    econv1_ = conv_w(g, e + "conv1", c_.enc_hidden, 1, 7, true);
    size_t ch = c_.enc_hidden;
    for (size_t i = 0; i < c_.down.size(); ++i) {
        const std::string p = e + "block." + std::to_string(i) + ".";
        EncBlock B;
        B.stride = c_.down[i];
        B.in = ch;
        B.out = 2 * ch;
        const size_t dil[3] = {1, 3, 9};
        for (size_t u = 0; u < 3; ++u)
            B.units[u] = unit_w(g, p + "res_unit" + std::to_string(u + 1) + ".", B.in, dil[u]);
        B.snake = snake_of(f(g, p + "snake1.alpha", B.in), (B.in + 63) / 64 * 64);
        const size_t kt = 2 * B.stride;
        const std::vector<float> w = f(g, p + "conv1.weight", B.out * B.in * kt);
        const std::vector<float> b = f(g, p + "conv1.bias", B.out);
        // one tap of K = 2 s in: input row j of the window, channel c
        B.conv = pack_conv(B.out, kt * B.in, 1, [&](size_t o, size_t i, size_t) {
            return w[(o * B.in + i % B.in) * kt + i / B.in];
        }, &b);
        ch = B.out;
        eblocks_.push_back(std::move(B));
    }
    esnake_ = snake_of(f(g, e + "snake1.alpha", ch), (ch + 63) / 64 * 64);
    econv2_ = conv_w(g, e + "conv2", c_.acoustic, ch, 3, true);
    // HuBERT
    const std::string h = "semantic_model.";
    size_t cin = 1;
    for (size_t i = 0; i < c_.conv_dim.size(); ++i) {
        const size_t k = c_.conv_kernel[i], out = c_.conv_dim[i];
        const std::vector<float> w = f(g, h + "feature_extractor.conv_layers." + std::to_string(i) + ".conv.weight", out * cin * k);
        fe_conv_.push_back(pack_conv(out, k * cin, 1, [&](size_t o, size_t x, size_t) {
            return w[(o * cin + x % cin) * k + x / cin];
        }, nullptr));
        cin = out;
    }
    fe_gn_w_ = f(g, h + "feature_extractor.conv_layers.0.layer_norm.weight", c_.conv_dim[0]);
    fe_gn_b_ = f(g, h + "feature_extractor.conv_layers.0.layer_norm.bias", c_.conv_dim[0]);
    fp_ln_w_ = f(g, h + "feature_projection.layer_norm.weight", cin);
    fp_ln_b_ = f(g, h + "feature_projection.layer_norm.bias", cin);
    fp_ = linear_w(g, h + "feature_projection.projection", c_.semantic, cin);
    {
        // the positional conv: weight norm over dims 0 and 1 (weight_g [1, 1, K], weight_v [C, C / G, K]), per group
        const size_t C = c_.semantic, G = c_.pos_groups, cg = C / G, K = c_.pos_kernel;
        const std::string p = h + "encoder.pos_conv_embed.conv.";
        std::vector<float> w;
        if (g.has_tensor(prefix_ + p + "weight")) {
            w = f(g, p + "weight", C * cg * K);
        } else {
            const std::vector<float> wg = f(g, p + "parametrizations.weight.original0", K);
            w = f(g, p + "parametrizations.weight.original1", C * cg * K);
            for (size_t k = 0; k < K; ++k) {
                double ss = 0;
                for (size_t i = 0; i < C * cg; ++i) ss += static_cast<double>(w[i * K + k]) * w[i * K + k];
                const float sc = static_cast<float>(wg[k] / std::sqrt(ss));
                for (size_t i = 0; i < C * cg; ++i) w[i * K + k] *= sc;
            }
        }
        pos_b_ = f(g, p + "bias", C);
        for (size_t gi = 0; gi < G; ++gi) {
            std::vector<float> b(pos_b_.begin() + static_cast<std::ptrdiff_t>(gi * cg),
                                 pos_b_.begin() + static_cast<std::ptrdiff_t>((gi + 1) * cg));
            pos_.push_back(pack_conv(cg, cg, K, [&](size_t o, size_t i, size_t j) {
                return w[((gi * cg + o) * cg + i) * K + j];
            }, &b));
        }
    }
    enc_ln_w_ = f(g, h + "encoder.layer_norm.weight", c_.semantic);
    enc_ln_b_ = f(g, h + "encoder.layer_norm.bias", c_.semantic);
    for (size_t l = 0; l < c_.hubert_layers; ++l) {
        const std::string p = h + "encoder.layers." + std::to_string(l) + ".";
        HubertLayer L;
        const size_t D = c_.semantic;
        L.q = linear_w(g, p + "attention.q_proj", D, D);
        L.k = linear_w(g, p + "attention.k_proj", D, D);
        L.v = linear_w(g, p + "attention.v_proj", D, D);
        L.o = linear_w(g, p + "attention.out_proj", D, D);
        L.ff1 = linear_w(g, p + "feed_forward.intermediate_dense", c_.hubert_ffn, D);
        L.ff2 = linear_w(g, p + "feed_forward.output_dense", D, c_.hubert_ffn);
        L.ln_w = f(g, p + "layer_norm.weight", D);
        L.ln_b = f(g, p + "layer_norm.bias", D);
        L.fln_w = f(g, p + "final_layer_norm.weight", D);
        L.fln_b = f(g, p + "final_layer_norm.bias", D);
        hubert_.push_back(std::move(L));
    }
    // the semantic encoder
    const size_t S = c_.semantic;
    sem_conv_ = conv_w(g, "encoder_semantic.conv", S, S, c_.sem_kernel, false);
    for (size_t b = 0; b < c_.sem_blocks; ++b) {
        const std::string p = "encoder_semantic.conv_blocks." + std::to_string(b) + ".";
        SemBlock B;
        for (size_t u = 0; u < c_.block_dilations.size(); ++u) {
            SemUnit U;
            const std::string q = p + "res_units." + std::to_string(u) + ".";
            U.conv1 = conv_w(g, q + "conv1", S, S, c_.sem_kernel, false);
            U.conv2 = conv_w(g, q + "conv2", S, S, 1, false);
            U.dilation = c_.block_dilations[u];
            B.units.push_back(std::move(U));
        }
        B.conv = conv_w(g, p + "conv", S, S, 3, true);
        sem_blocks_.push_back(std::move(B));
    }
    encoder_ = true;
}

inline void Codec::release_encoder() {
    if (!encoder_) return;
    fc_ = {};
    econv1_ = econv2_ = {};
    esnake_.clear();
    eblocks_.clear();
    fe_conv_.clear();
    fp_ = {};
    pos_.clear();
    hubert_.clear();
    sem_conv_ = {};
    sem_blocks_.clear();
    encoder_ = false;
}

// One DAC residual unit: x += conv2(snake2(conv1(s))), s = snake1(x) on entry; s = next_snake(x) on return; h scratch.
inline void Codec::dac_unit(Pool& pool, const Unit& u, Act& x, Act& s, Act& h, const std::vector<float>& next_snake) const {
    const size_t n = x.rows, C = x.ch;
    conv(pool, u.conv1, s, u.dilation, nullptr, 0, false, h.row(0), C, u.snake2.data(), n);
    conv(pool, u.conv2, h, 1, x.row(0), C, true, s.row(0), C, next_snake.data(), n);
}

inline std::vector<float> Codec::decode(const std::vector<int32_t>& codes, size_t frames) const {
    const size_t F = frames, D = c_.hidden, Q = c_.codebooks;
    if (codes.size() != F * Q) throw std::runtime_error("higgs: codes are not frames x codebooks");
    Pool pool(threads_);
    // the RVQ's sum, then fc2
    avector<float> sum(F * D, 0.f);
    {
        avector<float> e(F * c_.codebook_dim);
        for (size_t q = 0; q < Q; ++q) {
            for (size_t t = 0; t < F; ++t) {
                const int32_t id = codes[t * Q + q];
                if (id < 0 || static_cast<size_t>(id) >= c_.codebook_size) throw std::runtime_error("higgs: a code is out of range");
                std::memcpy(e.data() + t * c_.codebook_dim, codebook_[q].data() + static_cast<size_t>(id) * c_.codebook_dim,
                            c_.codebook_dim * sizeof(float));
            }
            linear(pool, project_out_[q], e.data(), c_.codebook_dim, F, sum.data(), D, q > 0);
        }
    }
    const size_t half = 3, M = 9 * half;                                    // margins: a dilation-9 conv's reach
    Act lat(F, fc2_.n, half);
    linear(pool, fc2_, sum.data(), D, F, lat.row(0), lat.ch);
    // conv1, then block 0's snake
    size_t ch = c_.dec_hidden;
    Act x(F, ch, M), s(F, ch, M);
    {
        ops::Conv cv{};
        cv.x = lat.row(0);
        cv.ldx = lat.ch;
        for (size_t j = 0; j < 7; ++j) cv.off[j] = static_cast<ptrdiff_t>(j) - 3;
        cv.taps = 7;
        cv.cin = c_.acoustic;
        cv.w32 = dconv1_.w.data();
        cv.bias = dconv1_.b.data();
        cv.n = dconv1_.n;
        cv.rows = F;
        cv.y = x.row(0);
        cv.ystep = ch;
        cv.s = s.row(0);
        cv.sstep = ch;
        cv.snake = dblocks_[0].snake.data();
        ops::run(pool, isa_, {cv});
    }
    size_t len = F;
    for (size_t i = 0; i < dblocks_.size(); ++i) {
        const DecBlock& B = dblocks_[i];
        const size_t st = B.stride, pad = (st + 1) / 2, out_len = len * st, oc = (B.out + 63) / 64 * 64;
        Act nx(out_len, oc, M), ns(out_len, oc, M), h(out_len, oc, M);
        std::vector<ops::Conv> phases;
        for (size_t ph = 0; ph < st; ++ph) {
            // outputs t = q s + ph - pad in [0, out_len): q from ceil((pad - ph) / s)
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
            const std::vector<float>& next = u < 2 ? B.units[u + 1].snake1 : i + 1 < dblocks_.size() ? dblocks_[i + 1].snake : dsnake_;
            dac_unit(pool, B.units[u], x, s, h, next);
        }
        ch = oc;
        len = out_len;
    }
    // conv2: 32 (padded) channels -> 1, kernel 7, plus its bias
    std::vector<float> out(len);
    const size_t C = dblocks_.back().out;
    std::vector<float> w2(7 * C);                                             // "taps" [7][1][C]
    for (size_t j = 0; j < 7; ++j)
        for (size_t cc = 0; cc < C; ++cc) w2[j * C + cc] = dconv2_.w[(j * C + cc) * ops::PANEL];
    // s holds the snake of the last block's output with x.ch (padded) channels: compact to C
    Act sc(len, C, 3);
    for (size_t t = 0; t < len; ++t) std::memcpy(sc.row(static_cast<ptrdiff_t>(t)), s.row(static_cast<ptrdiff_t>(t)), C * sizeof(float));
    ops::conv_out(pool, isa_, sc.row(0), C, w2.data(), 7, 1, len, out.data());
    const float b = dconv2_.b.empty() ? 0.f : dconv2_.b[0];
    for (float& v : out) v += b;
    return out;
}

inline void Codec::layer_norm(Pool& pool, float* x, size_t rows, size_t n, const std::vector<float>& w,
                              const std::vector<float>& b) const {
    const float eps = c_.ln_eps;
    pool.run(rows, [&](size_t r) {
        float* v = x + r * n;
        double m = 0, q = 0;
        for (size_t i = 0; i < n; ++i) m += v[i];
        m /= static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) q += (v[i] - m) * (v[i] - m);
        const float inv = static_cast<float>(1.0 / std::sqrt(q / static_cast<double>(n) + eps));
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<float>(v[i] - m) * inv * w[i] + b[i];
    });
}

inline std::vector<float> Codec::hubert_mean(const std::vector<float>& audio16, size_t* rows) const {
    if (!encoder_) throw std::runtime_error("higgs: the encoder is not loaded");
    Pool pool(threads_);
    // the feature extractor: conv k s, GroupNorm (one group a channel) and GELU on the first, GELU on the rest
    size_t len = audio16.size(), cin = 1;
    avector<float> x(audio16.begin(), audio16.end());
    x.resize(x.size() + 64, 0.f);
    for (size_t i = 0; i < fe_conv_.size(); ++i) {
        const size_t k = c_.conv_kernel[i], st = c_.conv_stride[i], out = c_.conv_dim[i];
        if (len < k) throw std::runtime_error("higgs: the reference audio is too short");
        const size_t n = (len - k) / st + 1, on = fe_conv_[i].n;
        avector<float> y(n * on + 64 * on, 0.f);
        linear(pool, fe_conv_[i], x.data(), st * cin, n, y.data(), on);
        if (i == 0) {
            // GroupNorm(out, out): per channel over time (biased variance), eps 1e-5, affine
            pool.run(out, [&](size_t ch) {
                double m = 0, q = 0;
                for (size_t t = 0; t < n; ++t) m += y[t * on + ch];
                m /= static_cast<double>(n);
                for (size_t t = 0; t < n; ++t) q += (y[t * on + ch] - m) * (y[t * on + ch] - m);
                const float inv = static_cast<float>(1.0 / std::sqrt(q / static_cast<double>(n) + 1e-5));
                for (size_t t = 0; t < n; ++t)
                    y[t * on + ch] = static_cast<float>(y[t * on + ch] - m) * inv * fe_gn_w_[ch] + fe_gn_b_[ch];
            });
        }
        pool.run(n, [&](size_t t) {
            for (size_t ch = 0; ch < out; ++ch) y[t * on + ch] = gelu_erf(y[t * on + ch]);
        });
        // compact to out channels for the next layer's window reads
        x.assign(n * out + 64 * out, 0.f);
        for (size_t t = 0; t < n; ++t) std::memcpy(x.data() + t * out, y.data() + t * on, out * sizeof(float));
        len = n;
        cin = out;
    }
    const size_t T = len, D = c_.semantic;
    // the feature projection
    layer_norm(pool, x.data(), T, cin, fp_ln_w_, fp_ln_b_);
    avector<float> h(T * D);
    linear(pool, fp_, x.data(), cin, T, h.data(), D);
    // the positional conv (kernel K, padding K / 2, the last output dropped: K even), GELU, added
    {
        const size_t G = c_.pos_groups, cg = D / G, K = c_.pos_kernel, half = K / 2;
        Act in(T, D, half + 1);
        for (size_t t = 0; t < T; ++t) std::memcpy(in.row(static_cast<ptrdiff_t>(t)), h.data() + t * D, D * sizeof(float));
        const size_t gn = pos_[0].n;
        avector<float> pos(T * G * gn);
        std::vector<ops::Conv> convs;
        for (size_t gi = 0; gi < G; ++gi) {
            ops::Conv cv{};
            cv.x = in.row(0) + gi * cg;
            cv.ldx = D;
            for (size_t j = 0; j < std::min(K, ops::MAX_TAPS); ++j) cv.off[j] = static_cast<ptrdiff_t>(j) - static_cast<ptrdiff_t>(half);
            cv.taps = K;
            cv.cin = cg;
            cv.w32 = pos_[gi].w.data();
            cv.bias = pos_[gi].b.data();
            cv.n = gn;
            cv.rows = T;
            cv.y = pos.data() + gi * gn;
            cv.ystep = G * gn;
            convs.push_back(cv);
        }
        if (K > ops::MAX_TAPS) {
            // ops::Conv holds up to MAX_TAPS taps: the kernel in pieces, summed into the output
            for (auto& cv : convs) {
                const float* w = cv.w32;
                const float* bias = cv.bias;
                float* y = cv.y;
                for (size_t j0 = 0; j0 < K; j0 += ops::MAX_TAPS) {
                    const size_t nj = std::min(ops::MAX_TAPS, K - j0);
                    ops::Conv piece = cv;
                    for (size_t j = 0; j < nj; ++j) piece.off[j] = static_cast<ptrdiff_t>(j0 + j) - static_cast<ptrdiff_t>(half);
                    piece.taps = nj;
                    // the weights of taps [j0, j0 + nj) of every group of 64 outputs: [n / 64][K cin][64] sliced
                    thread_local avector<float> part;
                    part.assign(gn / ops::PANEL * nj * cg * ops::PANEL, 0.f);
                    for (size_t grp = 0; grp < gn / ops::PANEL; ++grp)
                        std::memcpy(part.data() + grp * nj * cg * ops::PANEL, w + (grp * K * cg + j0 * cg) * ops::PANEL,
                                    nj * cg * ops::PANEL * sizeof(float));
                    piece.w32 = part.data();
                    piece.bias = j0 == 0 ? bias : nullptr;
                    piece.add = j0 > 0;
                    piece.y = y;
                    ops::run(pool, isa_, {piece});
                }
            }
        } else {
            ops::run(pool, isa_, convs);
        }
        pool.run(T, [&](size_t t) {
            for (size_t gi = 0; gi < G; ++gi)
                for (size_t o = 0; o < cg; ++o) h[t * D + gi * cg + o] += gelu_erf(pos[t * G * gn + gi * gn + o]);
        });
    }
    layer_norm(pool, h.data(), T, D, enc_ln_w_, enc_ln_b_);
    avector<float> sum(h.begin(), h.end());
    // the layers (post-norm): x += attention(x); LN; x += FFN(x); LN
    const size_t H = c_.hubert_heads, hd = D / H, F = c_.hubert_ffn;
    avector<float> q(T * D), k(T * D), v(T * D), o(T * D), ff(T * F);
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    for (const HubertLayer& L : hubert_) {
        linear(pool, L.q, h.data(), D, T, q.data(), D);
        linear(pool, L.k, h.data(), D, T, k.data(), D);
        linear(pool, L.v, h.data(), D, T, v.data(), D);
        pool.run(H * T, [&](size_t job) {
            const size_t hh = job / T, i = job % T;
            thread_local std::vector<float> sc;
            sc.resize(T);
            const float* qi = q.data() + i * D + hh * hd;
            float mx = -1e30f;
            for (size_t j = 0; j < T; ++j) {
                const float* kj = k.data() + j * D + hh * hd;
                float d = 0.f;
                for (size_t e = 0; e < hd; ++e) d += qi[e] * kj[e];
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double z = 0;
            for (size_t j = 0; j < T; ++j) {
                sc[j] = std::exp(sc[j] - mx);
                z += sc[j];
            }
            float acc[128] = {};
            for (size_t j = 0; j < T; ++j) {
                const float p = sc[j];
                const float* vj = v.data() + j * D + hh * hd;
                for (size_t e = 0; e < hd; ++e) acc[e] += p * vj[e];
            }
            const float inv = static_cast<float>(1.0 / z);
            for (size_t e = 0; e < hd; ++e) o[i * D + hh * hd + e] = acc[e] * inv;
        });
        linear(pool, L.o, o.data(), D, T, h.data(), D, true);
        layer_norm(pool, h.data(), T, D, L.ln_w, L.ln_b);
        linear(pool, L.ff1, h.data(), D, T, ff.data(), F);
        pool.run(T, [&](size_t t) {
            for (size_t e = 0; e < F; ++e) ff[t * F + e] = gelu_erf(ff[t * F + e]);
        });
        linear(pool, L.ff2, ff.data(), F, T, h.data(), D, true);
        layer_norm(pool, h.data(), T, D, L.fln_w, L.fln_b);
        for (size_t i = 0; i < T * D; ++i) sum[i] += h[i];
    }
    const float inv = 1.f / static_cast<float>(hubert_.size() + 1);
    std::vector<float> out(T * D);
    for (size_t i = 0; i < T * D; ++i) out[i] = sum[i] * inv;
    *rows = T;
    return out;
}

inline std::vector<int32_t> Codec::encode(const std::vector<float>& audio_in, size_t* frames_out) const {
    if (!encoder_) throw std::runtime_error("higgs: the encoder is not loaded");
    if (audio_in.empty() || audio_in.size() % c_.hop) throw std::runtime_error("higgs: the audio is not whole frames");
    Pool pool(threads_);
    // the semantic path: 16 kHz (torchaudio's resample), 160 zeros a side
    std::vector<float> a16 = audio::resample_hann(audio_in, static_cast<int>(c_.sample_rate), static_cast<int>(c_.semantic_rate));
    a16.insert(a16.begin(), 160, 0.f);
    a16.insert(a16.end(), 160, 0.f);
    size_t hrows = 0;
    const std::vector<float> hm = hubert_mean(a16, &hrows);
    const size_t D = c_.semantic, F = (hrows + 1) / 2;
    // every second frame, then the semantic encoder
    Act sx(F, D, 2), sh(F, D, 2), sa(F, D, 2);
    for (size_t t = 0; t < F; ++t) std::memcpy(sx.row(static_cast<ptrdiff_t>(t)), hm.data() + 2 * t * D, D * sizeof(float));
    Act se(F, D, 2);
    conv(pool, sem_conv_, sx, 1, se.row(0), D, false, nullptr, 0, nullptr, F);
    for (const SemBlock& B : sem_blocks_) {
        for (const SemUnit& U : B.units) {
            // x += conv2(elu(conv1(elu(x))))
            for (size_t i = 0; i < F * D; ++i) sa.row(0)[i] = elu(se.row(0)[i]);
            conv(pool, U.conv1, sa, U.dilation, sh.row(0), D, false, nullptr, 0, nullptr, F);
            for (size_t i = 0; i < F * D; ++i) sa.row(0)[i] = elu(sh.row(0)[i]);
            conv(pool, U.conv2, sa, 1, se.row(0), D, true, nullptr, 0, nullptr, F);
        }
        Act next(F, D, 2);
        conv(pool, B.conv, se, 1, next.row(0), D, false, nullptr, 0, nullptr, F);
        se = std::move(next);
    }
    // the acoustic path: DAC's encoder, the input padded by hop / 2 a side when its frames would not match
    std::vector<float> audio = audio_in;
    {
        size_t L = audio.size();
        for (size_t s : c_.down) L = (L + 2 * ((s + 1) / 2) - 2 * s) / s + 1;
        if (L != F) {
            audio.insert(audio.begin(), c_.hop / 2, 0.f);
            audio.insert(audio.end(), c_.hop / 2, 0.f);
        }
    }
    const size_t M = 9 * 3 + 8;
    size_t len = audio.size(), ch = c_.enc_hidden;
    Act in(len, 1, 3);
    std::memcpy(in.row(0), audio.data(), len * sizeof(float));
    Act x(len, ch, M), s(len, ch, M);
    {
        ops::Conv cv{};
        cv.x = in.row(0);
        cv.ldx = 1;
        for (size_t j = 0; j < 7; ++j) cv.off[j] = static_cast<ptrdiff_t>(j) - 3;
        cv.taps = 7;
        cv.cin = 1;
        cv.w32 = econv1_.w.data();
        cv.bias = econv1_.b.data();
        cv.n = econv1_.n;
        cv.rows = len;
        cv.y = x.row(0);
        cv.ystep = ch;
        cv.s = s.row(0);
        cv.sstep = ch;
        cv.snake = eblocks_[0].units[0].snake1.data();
        ops::run(pool, isa_, {cv});
    }
    for (size_t i = 0; i < eblocks_.size(); ++i) {
        const EncBlock& B = eblocks_[i];
        Act h(len, ch, M);
        for (size_t u = 0; u < 3; ++u) dac_unit(pool, B.units[u], x, s, h, u < 2 ? B.units[u + 1].snake1 : B.snake);
        // the strided conv over the snake: output t reads input rows s t - pad .. s t - pad + 2 s - 1
        const size_t st = B.stride, pad = (st + 1) / 2;
        const size_t n = (len + 2 * pad - 2 * st) / st + 1;
        const size_t oc = B.out;
        Act nx(n, oc, M), ns(n, oc, M);
        ops::Conv cv{};
        cv.x = s.row(-static_cast<ptrdiff_t>(pad));
        cv.ldx = st * ch;
        cv.off[0] = 0;
        cv.taps = 1;
        cv.cin = 2 * st * ch;
        cv.w32 = B.conv.w.data();
        cv.bias = B.conv.b.data();
        cv.n = B.conv.n;
        cv.rows = n;
        cv.y = nx.row(0);
        cv.ystep = oc;
        cv.s = ns.row(0);
        cv.sstep = oc;
        cv.snake = i + 1 < eblocks_.size() ? eblocks_[i + 1].units[0].snake1.data() : esnake_.data();
        ops::run(pool, isa_, {cv});
        x = std::move(nx);
        s = std::move(ns);
        len = n;
        ch = oc;
    }
    if (len != F) throw std::runtime_error("higgs: the acoustic and semantic frames differ (" + std::to_string(len) + " / " +
                                           std::to_string(F) + ")");
    // conv2 (kernel 3) of the snake into [acoustic | semantic], fc
    const size_t Hd = c_.hidden;
    avector<float> cat(F * Hd);
    {
        Act a(F, econv2_.n, 1);
        conv(pool, econv2_, s, 1, a.row(0), a.ch, false, nullptr, 0, nullptr, F);
        for (size_t t = 0; t < F; ++t) {
            std::memcpy(cat.data() + t * Hd, a.row(static_cast<ptrdiff_t>(t)), c_.acoustic * sizeof(float));
            std::memcpy(cat.data() + t * Hd + c_.acoustic, se.row(static_cast<ptrdiff_t>(t)), D * sizeof(float));
        }
    }
    avector<float> res(F * Hd);
    linear(pool, fc_, cat.data(), Hd, F, res.data(), Hd);
    // the RVQ: nearest codebook vector of project_in(residual), residual -= project_out(it)
    const size_t Q = c_.codebooks, cd = c_.codebook_dim, N = c_.codebook_size;
    std::vector<int32_t> codes(F * Q);
    avector<float> z(F * project_in_[0].n), e(F * cd), dec(F * Hd);
    for (size_t qi = 0; qi < Q; ++qi) {
        linear(pool, project_in_[qi], res.data(), Hd, F, z.data(), project_in_[qi].n);
        const avector<float>& cb = codebook_[qi];
        pool.run(F, [&](size_t t) {
            const float* zt = z.data() + t * project_in_[qi].n;
            float zz = 0.f;
            for (size_t d = 0; d < cd; ++d) zz += zt[d] * zt[d];
            float best = -INFINITY;
            size_t bi = 0;
            for (size_t c = 0; c < N; ++c) {
                const float* ec = cb.data() + c * cd;
                float dot = 0.f, ee = 0.f;
                for (size_t d = 0; d < cd; ++d) {
                    dot += zt[d] * ec[d];
                    ee += ec[d] * ec[d];
                }
                const float dist = -(zz - 2.f * dot + ee);
                if (dist > best) best = dist, bi = c;
            }
            codes[t * Q + qi] = static_cast<int32_t>(bi);
            std::memcpy(e.data() + t * cd, cb.data() + bi * cd, cd * sizeof(float));
        });
        linear(pool, project_out_[qi], e.data(), cd, F, dec.data(), Hd);
        for (size_t i = 0; i < F * Hd; ++i) res[i] -= dec[i];
    }
    *frames_out = F;
    return codes;
}

}  // namespace open_diffusion::higgs

// Stable Audio 3's autoencoder on the CPU, from audio.cpp's GGUF file: stable-audio-tools' AutoencoderPretransform of a
// SAME (taae_v2) encoder and decoder around a SoftNorm bottleneck, over a PatchedPretransform (256 samples x 2 channels a
// token), 44.1 kHz stereo, 4096 samples a latent of 256 values.
//
// Decoder: x = Linear(256 -> 768)(z running_std + noise 1e-3 running_std); a TransformerResamplingBlock (decoder):
// every latent is followed by 16 new tokens (new_tokens + 0.01 noise), the sequence of 17-token groups runs through 6
// blocks of 768 (12 heads of 64, differential attention: softmax(q k) v - softmax(q' k') v; DynamicTanh norms
// gamma tanh(alpha x) + beta, also on q and k; RoPE on dims 0..31 at the token's place in its chunk; a GLU MLP of 2304
// with biases) in chunks of 2 latents (34 tokens), the last 3 blocks on chunks shifted by one latent (the ends repeated);
// the new tokens of each group are the output, through the mapping (a weight-normed Conv1d 768 -> 512, kernel 3); a
// token's 512 values are 256 samples of each channel. Decoded in chunks of 128 latents overlapping by 32 (decode_audio
// chunked), as the pipeline does.
//
// Encoder (start and inpaint audio): the patches through the mapping (Conv1d 512 -> 768, kernel 1), each group of 16
// followed by one new token, the same 6 blocks, the new token of each group through Linear(768 -> 256), then SoftNorm's
// encode (x scaling_factor + bias) / running_std. In chunks of 128 latents overlapping by 32 (encode_audio chunked).
//
// Medium's autoencoder (taae_v2 at 256 channels: blocks of 1536, 24 heads, MLP 4608, 12 blocks a side) runs the same
// blocks over the whole chunk with a sliding window instead of chunks: a token sees the tokens within one group (17)
// either way, RoPE at its place in the chunk; the decoder's last 7 blocks gate their MLP with sin(pi x) instead of SiLU
// (sinusoidal_blocks 8: block i where depth - i < 8), its new tokens' noise is 0.1, its mapping kernel 1, and nothing is
// padded to two latents. The encoder's new tokens' noise (0.001) is left out, as Small's (0) is. The dimensions and the
// variant are read from the GGUF's model_config.json and tensors.
//
// The GEMMs take bf16 inputs (cpu_text's), the rest is fp32.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cpu_text.hpp"
#include "gguf.hpp"
#include "sa3.hpp"

namespace open_diffusion::sa3 {

class Autoencoder {
public:
    static constexpr size_t kHd = 64, kStride = 16, kLatent = 256;
    static constexpr size_t kPatch = 256, kChannels = 2, kHop = kPatch * kStride, kChunk = 128, kOverlap = 32;
    static constexpr int kSampleRate = 44100;

    explicit Autoencoder(std::shared_ptr<const gguf::File> g)
        : g_(std::move(g)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const gguf::File& f = *g_;
        const std::string p = "model_weights/pretransform.model.";
        // the variant: Small (768 wide, 6 blocks, chunks of two latents) or Medium (1536, 12, a sliding window)
        {
            const std::vector<char> text = f.file("model_config.json");
            const nlohmann::json c = nlohmann::json::parse(text.begin(), text.end());
            const nlohmann::json& pre = c.at("model").at("pretransform").at("config");
            const nlohmann::json& enc = pre.at("encoder").at("config");
            const nlohmann::json& dec = pre.at("decoder").at("config");
            kD = dec.at("channels").get<size_t>() * dec.at("c_mults").back().get<size_t>();
            kHeads = kD / kHd;
            kMlp = 3 * kD;
            kDepth = dec.at("transformer_depths").back().get<size_t>();
            window_ = dec.contains("sliding_window") && dec.at("sliding_window").is_array()
                          ? dec.at("sliding_window").at(0).get<size_t>() * (kStride + 1) : 0;
            sin_blocks_ = dec.contains("sinusoidal_blocks") ? dec.at("sinusoidal_blocks").back().get<size_t>() : 0;
            dec_noise_ = dec.value("mask_noise", 0.01f);
            dec_k_ = dec.value("conv_mapping", false) ? 3 : 1;
            if (enc.at("channels").get<size_t>() * enc.at("c_mults").back().get<size_t>() != kD ||
                enc.at("transformer_depths").back().get<size_t>() != kDepth || kD % kHd)
                throw std::runtime_error("sa3: the autoencoder's encoder and decoder are not the same width and depth");
        }
        running_std_ = f.floats(p + "bottleneck.running_std", 1)[0];
        scaling_ = f.floats(p + "bottleneck.scaling_factor", kLatent);
        bias_ = f.floats(p + "bottleneck.bias", kLatent);
        dec_in_ = Linear(f, p + "decoder.layers.1", kD, kLatent, true);
        dec_ = block(f, p + "decoder.layers.3.");
        dec_map_ = conv(f, p + "decoder.layers.3.mapping", 512, kD, dec_k_);
        enc_ = block(f, p + "encoder.layers.0.");
        enc_map_ = conv(f, p + "encoder.layers.0.mapping", kD, 512, 1);
        enc_out_ = Linear(f, p + "encoder.layers.2", kLatent, kD, true);
    }

    size_t sample_rate() const { return kSampleRate; }
    size_t audio_channels() const { return kChannels; }
    size_t hop() const { return kHop; }

    // Latents [frames][256] (frame-major) -> samples [frames x 4096][2] interleaved. seed: the bottleneck's and the
    // new tokens' noise (the pipeline draws both from torch's generator).
    std::vector<float> decode(const float* z, size_t frames, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<float> out(frames * kHop * kChannels, 0.f);
        // decode_audio(chunked): chunks of 128 latents every 96, the last one ending at the end; each keeps its middle
        if (frames < kChunk) {
            const std::vector<float> a = decode_part(z, frames, rng);
            std::copy(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(out.size()), out.begin());
            return out;
        }
        std::vector<size_t> starts;
        for (size_t s = 0; s + kChunk <= frames; s += kChunk - kOverlap) starts.push_back(s);
        if (starts.back() != frames - kChunk) starts.push_back(frames - kChunk);
        const size_t half = kOverlap / 2 * kHop;
        for (size_t i = 0; i < starts.size(); ++i) {
            const std::vector<float> a = decode_part(z + starts[i] * kLatent, kChunk, rng);
            const bool first = i == 0, last = i + 1 == starts.size();
            const size_t at = last ? (frames - kChunk) * kHop : starts[i] * kHop;
            const size_t left = first ? 0 : half, right = last ? kChunk * kHop : kChunk * kHop - half;
            for (size_t s = left; s < right; ++s)
                for (size_t c = 0; c < kChannels; ++c) out[(at + s) * kChannels + c] = a[s * kChannels + c];
        }
        return out;
    }

    // Samples [n][2] interleaved (n a multiple of 4096: the caller pads) -> latents [n / 4096][256]
    std::vector<float> encode(const float* audio, size_t n) {
        const size_t frames = n / kHop;
        std::vector<float> out(frames * kLatent, 0.f);
        if (frames < kChunk) return encode_part(audio, frames);
        std::vector<size_t> starts;
        for (size_t s = 0; s + kChunk <= frames; s += kChunk - kOverlap) starts.push_back(s);
        if (starts.back() != frames - kChunk) starts.push_back(frames - kChunk);
        for (size_t i = 0; i < starts.size(); ++i) {
            const std::vector<float> l = encode_part(audio + starts[i] * kHop * kChannels, kChunk);
            const bool first = i == 0, last = i + 1 == starts.size();
            const size_t at = last ? frames - kChunk : starts[i];
            const size_t left = first ? 0 : kOverlap / 2, right = last ? kChunk : kChunk - kOverlap / 2;
            for (size_t f = left; f < right; ++f)
                std::copy_n(l.data() + f * kLatent, kLatent, out.data() + (at + f) * kLatent);
        }
        return out;
    }

private:
    struct Dyt {
        float alpha = 1.f;
        std::vector<float> gamma, beta;
    };
    struct Block {
        Dyt pre, ff, qn, kn;
        std::vector<float> inv_freq;
        Linear qkv, out, ffin, ffout;
    };
    struct Blocks {
        std::vector<Block> b;
        std::vector<float> new_token;
    };
    struct Conv {
        std::vector<float> w;     // [out][in][k], weight-normed
        std::vector<float> b;
        size_t out = 0, in = 0, k = 0;
        cpu_text::Linear lin;     // the kernel's taps as one Linear [out, in k] (k 1: the conv itself)
        cpu_text::avector<uint16_t> packed;
    };

    static Dyt dyt(const gguf::File& f, const std::string& p, size_t n) {
        Dyt d;
        d.alpha = f.floats(p + ".alpha", 1)[0];
        d.gamma = f.floats(p + ".gamma", n);
        d.beta = f.floats(p + ".beta", n);
        return d;
    }

    Blocks block(const gguf::File& f, const std::string& p) const {
        Blocks out;
        out.new_token = f.floats(p + "new_tokens", kD);
        for (size_t i = 0; i < kDepth; ++i) {
            const std::string q = p + "transformers." + std::to_string(i) + ".";
            Block b;
            b.pre = dyt(f, q + "pre_norm", kD);
            b.ff = dyt(f, q + "ff_norm", kD);
            b.qn = dyt(f, q + "self_attn.q_norm", kHd);
            b.kn = dyt(f, q + "self_attn.k_norm", kHd);
            b.inv_freq = f.floats(q + "rope.inv_freq", 16);
            b.qkv = Linear(f, q + "self_attn.to_qkv", 5 * kD, kD, false);
            b.out = Linear(f, q + "self_attn.to_out", kD, kD, false);
            b.ffin = Linear(f, q + "ff.ff.0.proj", 2 * kMlp, kD, true);
            b.ffout = Linear(f, q + "ff.ff.2", kD, kMlp, true);
            out.b.push_back(std::move(b));
        }
        return out;
    }

    // a weight-normed Conv1d (weight_g [out,1,1], weight_v [out,in,k], bias): w = g v / |v| per output
    static Conv conv(const gguf::File& f, const std::string& p, size_t out, size_t in, size_t k) {
        Conv c;
        c.out = out;
        c.in = in;
        c.k = k;
        const std::vector<float> g = f.floats(p + ".weight_g", out), v = f.floats(p + ".weight_v", out * in * k);
        c.b = f.floats(p + ".bias", out);
        c.w.resize(out * in * k);
        for (size_t o = 0; o < out; ++o) {
            double sq = 0;
            for (size_t i = 0; i < in * k; ++i) sq += static_cast<double>(v[o * in * k + i]) * v[o * in * k + i];
            const float s = static_cast<float>(g[o] / std::sqrt(sq));
            for (size_t i = 0; i < in * k; ++i) c.w[o * in * k + i] = v[o * in * k + i] * s;
        }
        // as a Linear over [x(t - 1) | x(t) | x(t + 1)] (k 3) or x(t): W'[o][j in + i] = w[o][i][j]
        const size_t kin = in * k;
        c.packed.resize(out * kin);
        for (size_t o0 = 0; o0 < out; o0 += 64) {
            const size_t width = std::min<size_t>(64, out - o0);
            uint16_t* grp = c.packed.data() + o0 * kin;
            for (size_t o = 0; o < width; ++o)
                for (size_t j = 0; j < k; ++j)
                    for (size_t i = 0; i < in; ++i) {
                        const size_t col = j * in + i;
                        grp[(col / 2) * width * 2 + o * 2 + col % 2] = cpu_text::to_bf16(c.w[((o0 + o) * in + i) * k + j]);
                    }
        }
        c.lin.w = c.packed.data();
        c.lin.b = c.b.data();
        c.lin.out = out;
        c.lin.in = kin;
        return c;
    }

    static void dyt_apply(const Dyt& d, const float* x, float* y, size_t n) {
        for (size_t i = 0; i < n; ++i) y[i] = d.gamma[i] * std::tanh(d.alpha * x[i]) + d.beta[i];
    }

    // One TransformerBlock over chunks of `chunk` tokens: x [tokens][kD] in place (tokens a multiple of chunk). Medium:
    // one chunk of every token with the sliding window (window_), and the sine MLP gate where `sine`
    void run_block(const Block& b, std::vector<float>& x, size_t tokens, size_t chunk, bool sine = false) {
        std::vector<float> h(tokens * kD);
        pool_.run(tokens, [&](size_t t) { dyt_apply(b.pre, x.data() + t * kD, h.data() + t * kD, kD); });
        std::vector<float> qkv = apply(pool_, isa_, b.qkv, h.data(), tokens);   // [q | k | v | q' | k'] 768 each
        const size_t ld = 5 * kD;
        // the q / k norms (on q and q', k and k'), then RoPE on dims 0..31 at the token's place in its chunk
        pool_.run(tokens, [&](size_t t) {
            const size_t pos = t % chunk;
            float cs[16], sn[16];
            for (size_t i = 0; i < 16; ++i) {
                const float a = static_cast<float>(pos) * b.inv_freq[i];
                cs[i] = std::cos(a);
                sn[i] = std::sin(a);
            }
            for (size_t part : {size_t(0), size_t(1), size_t(3), size_t(4)}) {
                const Dyt& d = part == 0 || part == 3 ? b.qn : b.kn;
                for (size_t hd = 0; hd < kHeads; ++hd) {
                    float* v = qkv.data() + t * ld + part * kD + hd * kHd;
                    dyt_apply(d, v, v, kHd);
                    cpu_text::rotate(v, 16, 0, 16, cs, sn);
                }
            }
        });
        // attention within each chunk: softmax(q k / 8) v - softmax(q' k' / 8) v
        std::vector<float> o(tokens * kD);
        const size_t chunks = tokens / chunk;
        if (window_) {
            // Medium: the keys within window_ of the query, both ways; jobs of 64 queries a head
            const size_t qb = 64, blocks = (tokens + qb - 1) / qb;
            pool_.run(blocks * kHeads, [&](size_t job) {
                const size_t i0 = job / kHeads * qb, hd = job % kHeads;
                std::vector<float> s(2 * window_ + 1);
                for (size_t i = i0; i < std::min(tokens, i0 + qb); ++i) {
                    const size_t j0 = i > window_ ? i - window_ : 0, j1 = std::min(tokens, i + window_ + 1);
                    float* oi = o.data() + i * kD + hd * kHd;
                    for (size_t d = 0; d < kHd; ++d) oi[d] = 0.f;
                    for (int pass = 0; pass < 2; ++pass) {
                        const size_t qp = pass ? 3 : 0, kp = pass ? 4 : 1;
                        const float* qi = qkv.data() + i * ld + qp * kD + hd * kHd;
                        float mx = -1e30f;
                        for (size_t j = j0; j < j1; ++j) {
                            const float* kj = qkv.data() + j * ld + kp * kD + hd * kHd;
                            float d = 0.f;
                            for (size_t e = 0; e < kHd; ++e) d += qi[e] * kj[e];
                            s[j - j0] = d * 0.125f;
                            mx = std::max(mx, s[j - j0]);
                        }
                        double sum = 0;
                        for (size_t j = j0; j < j1; ++j) {
                            s[j - j0] = std::exp(s[j - j0] - mx);
                            sum += s[j - j0];
                        }
                        const float sign = pass ? -1.f : 1.f;
                        for (size_t j = j0; j < j1; ++j) {
                            const float pj = sign * static_cast<float>(s[j - j0] / sum);
                            const float* vj = qkv.data() + j * ld + 2 * kD + hd * kHd;
                            for (size_t e = 0; e < kHd; ++e) oi[e] += pj * vj[e];
                        }
                    }
                }
            });
        } else pool_.run(chunks * kHeads, [&](size_t job) {
            const size_t c0 = job / kHeads * chunk, hd = job % kHeads;
            std::vector<float> s(chunk);
            for (size_t i = 0; i < chunk; ++i) {
                float* oi = o.data() + (c0 + i) * kD + hd * kHd;
                for (size_t d = 0; d < kHd; ++d) oi[d] = 0.f;
                for (int pass = 0; pass < 2; ++pass) {
                    const size_t qp = pass ? 3 : 0, kp = pass ? 4 : 1;
                    const float* qi = qkv.data() + (c0 + i) * ld + qp * kD + hd * kHd;
                    float mx = -1e30f;
                    for (size_t j = 0; j < chunk; ++j) {
                        const float* kj = qkv.data() + (c0 + j) * ld + kp * kD + hd * kHd;
                        float d = 0.f;
                        for (size_t e = 0; e < kHd; ++e) d += qi[e] * kj[e];
                        s[j] = d * 0.125f;
                        mx = std::max(mx, s[j]);
                    }
                    double sum = 0;
                    for (size_t j = 0; j < chunk; ++j) {
                        s[j] = std::exp(s[j] - mx);
                        sum += s[j];
                    }
                    const float sign = pass ? -1.f : 1.f;
                    for (size_t j = 0; j < chunk; ++j) {
                        const float pj = sign * static_cast<float>(s[j] / sum);
                        const float* vj = qkv.data() + (c0 + j) * ld + 2 * kD + hd * kHd;
                        for (size_t e = 0; e < kHd; ++e) oi[e] += pj * vj[e];
                    }
                }
            }
        });
        const std::vector<float> a = apply(pool_, isa_, b.out, o.data(), tokens);
        for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
        pool_.run(tokens, [&](size_t t) { dyt_apply(b.ff, x.data() + t * kD, h.data() + t * kD, kD); });
        std::vector<float> m = apply(pool_, isa_, b.ffin, h.data(), tokens);     // [x 2304 | gate 2304]
        std::vector<float> g(tokens * kMlp);
        pool_.run(tokens, [&](size_t t) {
            const float* r = m.data() + t * 2 * kMlp;
            if (sine)
                for (size_t i = 0; i < kMlp; ++i) g[t * kMlp + i] = r[i] * std::sin(3.14159265359f * r[kMlp + i]);
            else
                for (size_t i = 0; i < kMlp; ++i) {
                    const float gt = r[kMlp + i];
                    g[t * kMlp + i] = r[i] * (gt / (1.f + std::exp(-gt)));
                }
        });
        const std::vector<float> d = apply(pool_, isa_, b.ffout, g.data(), tokens);
        for (size_t i = 0; i < x.size(); ++i) x[i] += d[i];
    }

    // The resampling block's transformers over [groups][17][768] (chunk_midpoint_shift: the second half on chunks
    // shifted by one group, the ends repeated)
    void run_blocks(const Blocks& bl, std::vector<float>& x, size_t groups, bool decoder = false) {
        const size_t sub = kStride + 1, chunk = 2 * sub, tokens = groups * sub;
        if (window_) {
            // Medium: every block over the whole chunk (positions 0 ..), the decoder's last blocks with the sine gate
            for (size_t i = 0; i < kDepth; ++i) run_block(bl.b[i], x, tokens, tokens, decoder && kDepth - i < sin_blocks_);
            return;
        }
        for (size_t i = 0; i < kDepth / 2; ++i) run_block(bl.b[i], x, tokens, chunk);
        std::vector<float> y((tokens + 2 * sub) * kD);
        std::copy_n(x.data(), sub * kD, y.data());
        std::copy_n(x.data(), tokens * kD, y.data() + sub * kD);
        std::copy_n(x.data() + (tokens - sub) * kD, sub * kD, y.data() + (tokens + sub) * kD);
        for (size_t i = kDepth / 2; i < kDepth; ++i) run_block(bl.b[i], y, tokens + 2 * sub, chunk);
        std::copy_n(y.data() + sub * kD, tokens * kD, x.data());
    }

    std::vector<float> decode_part(const float* z, size_t frames, std::mt19937_64& rng) {
        std::normal_distribution<float> nd(0.f, 1.f);
        // a debugging aid: STRIXFLOW_SA3_NOISELESS=1 leaves the decoder's noise out (to compare with a reference's)
        static const bool noiseless = std::getenv("STRIXFLOW_SA3_NOISELESS") != nullptr;
        const float bn = noiseless ? 0.f : 1e-3f, mn = noiseless ? 0.f : dec_noise_;
        // SoftNorm decode: z running_std plus its noise (1e-3 running_std)
        const size_t T2 = window_ ? frames : (frames + 1) / 2 * 2;  // padded to whole chunks of 2 latents (Small)
        std::vector<float> zz(frames * kLatent);
        for (size_t i = 0; i < zz.size(); ++i) zz[i] = (z[i] + nd(rng) * bn) * running_std_;
        const std::vector<float> lat = apply(pool_, isa_, dec_in_, zz.data(), frames);   // [frames][768]
        // groups: the latent, then 16 new tokens (+ 0.01 noise)
        const size_t sub = kStride + 1;
        std::vector<float> x(T2 * sub * kD, 0.f);
        for (size_t n = 0; n < T2; ++n) {
            if (n < frames) std::copy_n(lat.data() + n * kD, kD, x.data() + n * sub * kD);
            for (size_t k = 1; k < sub; ++k)
                for (size_t c = 0; c < kD; ++c) x[(n * sub + k) * kD + c] = dec_.new_token[c] + mn * nd(rng);
        }
        run_blocks(dec_, x, T2, true);
        // the new tokens [T2 16][kD] through the mapping (kernel 3, zero padded; Medium's kernel 1)
        const size_t L = T2 * kStride, kk = dec_k_;
        std::vector<float> cols(L * kk * kD, 0.f);
        for (size_t t = 0; t < L; ++t) {
            const size_t n = t / kStride, k = 1 + t % kStride;
            const float* src = x.data() + (n * sub + k) * kD;
            if (kk == 1) {
                std::copy_n(src, kD, cols.data() + t * kD);
                continue;
            }
            for (int j = 0; j < 3; ++j) {
                const long tt = static_cast<long>(t) + 1 - j;   // tap j reads x(t - 1 + j): row t + 1 - j gets it
                if (tt < 0 || tt >= static_cast<long>(L)) continue;
                std::copy_n(src, kD, cols.data() + static_cast<size_t>(tt) * 3 * kD + static_cast<size_t>(j) * kD);
            }
        }
        const std::vector<float> y = apply_lin(dec_map_.lin, cols.data(), L);           // [L][512]
        // a token's 512 values: channel c's samples h at c 256 + h
        std::vector<float> out(T2 * kHop * kChannels);
        for (size_t t = 0; t < L; ++t)
            for (size_t c = 0; c < kChannels; ++c)
                for (size_t h = 0; h < kPatch; ++h) out[(t * kPatch + h) * kChannels + c] = y[t * 512 + c * kPatch + h];
        return out;
    }

    std::vector<float> encode_part(const float* audio, size_t frames) {
        // patches [frames 16][512] (channel-major in a patch), through the mapping (kernel 1)
        const size_t P = frames * kStride, sub = kStride + 1;
        std::vector<float> pt(P * 512);
        for (size_t t = 0; t < P; ++t)
            for (size_t c = 0; c < kChannels; ++c)
                for (size_t h = 0; h < kPatch; ++h) pt[t * 512 + c * kPatch + h] = audio[(t * kPatch + h) * kChannels + c];
        const std::vector<float> m = apply_lin(enc_map_.lin, pt.data(), P);              // [P][768]
        std::vector<float> x(frames * sub * kD);
        for (size_t n = 0; n < frames; ++n) {
            std::copy_n(m.data() + n * kStride * kD, kStride * kD, x.data() + n * sub * kD);
            std::copy_n(enc_.new_token.data(), kD, x.data() + (n * sub + kStride) * kD);
        }
        run_blocks(enc_, x, frames);
        std::vector<float> nt(frames * kD);
        for (size_t n = 0; n < frames; ++n) std::copy_n(x.data() + (n * sub + kStride) * kD, kD, nt.data() + n * kD);
        std::vector<float> l = apply(pool_, isa_, enc_out_, nt.data(), frames);         // [frames][256]
        for (size_t n = 0; n < frames; ++n)
            for (size_t c = 0; c < kLatent; ++c)
                l[n * kLatent + c] = (l[n * kLatent + c] * scaling_[c] + bias_[c]) / running_std_;
        return l;
    }

    std::vector<float> apply_lin(const cpu_text::Linear& L, const float* x, size_t rows) {
        cpu_text::avector<uint16_t> xb(rows * L.in);
        pool_.run(rows, [&](size_t r) { cpu_text::bf16_row(isa_, x + r * L.in, nullptr, 1.f, xb.data() + r * L.in, L.in); });
        std::vector<float> y(rows * L.out);
        cpu_text::gemm(pool_, isa_, rows, {{xb.data(), L.in, &L, y.data(), L.out, false}});
        return y;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    size_t kD = 768, kHeads = 12, kMlp = 2304, kDepth = 6;   // Small's; Medium's from its config
    size_t window_ = 0, sin_blocks_ = 0, dec_k_ = 3;          // Medium: the sliding window, sine blocks, mapping kernel
    float dec_noise_ = 0.01f;
    float running_std_ = 1.f;
    std::vector<float> scaling_, bias_;
    Linear dec_in_, enc_out_;
    Blocks dec_, enc_;
    Conv dec_map_, enc_map_;
};

}  // namespace open_diffusion::sa3

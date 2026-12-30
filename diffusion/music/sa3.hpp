// Stable Audio 3 (stable-audio-tools' DiffusionTransformer, audio.cpp's GGUF files): what the host computes, the
// counterpart of kernels/open_kernels/stableaudio_pipeline.py's sa3_sigmas, mod_vectors / sa3_mod_params, and the CPU
// parts that read the GGUF itself:
//
//   sigmas        LogSNRShift(rate 0): sigmoid(8.2 t - 2) of linspace(sigma_max, 0, steps + 1), the ends kept
//   mod_params    MOD of the evaluations: to_scale_shift_gate + global_cond_embedder(global + to_timestep_embed(expo
//                 fourier(t))), "global" being to_global_embed(the seconds' embedding): a host tensor the engine writes
//                 per request (bundle.json "text" "global")
//   Linear        a GGUF Linear as cpu_text's packed bf16 ("panel64") and its fp32 bias
//   Conditioner   the prompt through T5Gemma b-b-ul2's encoder (12 layers of 768, Gemma 2's attention: RoPE, logits
//                 soft-capped at 50, scale 1 / 8; RMSNorm (1 + w), GELU-tanh MLP), the learned padding to 256 rows,
//                 the seconds' row (NumberConditioner: ExpoFourierFeatures and a Linear), to_cond_embed (768 -> 1024 ->
//                 1024, SiLU) of both; to_global_embed of the seconds; every block's to_local_embed of a local condition
//                 (257 values a frame: the inpaint mask, the masked latents)
//
// Numerics: the encoder's GEMMs take bf16 inputs (cpu_text's), everything else fp32, as the reference's float32 model
// rounded at the NPU's bf16 buffers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "gguf.hpp"
#include "schedule.hpp"
#include "zimage.hpp"

namespace open_diffusion::sa3 {

constexpr float kPi = 3.14159265358979323846f;

// A debugging aid: STRIXFLOW_SA3_DUMP=<folder> writes what the CPU parts make (the condition rows, the global vector,
// block 0's local embedding, the final latents, the decoded audio) as float32 files there, for the reference to compare.
inline void dump(const char* name, const float* v, size_t n) {
    static const char* dir = std::getenv("STRIXFLOW_SA3_DUMP");
    if (!dir) return;
    if (FILE* f = std::fopen((std::string(dir) + "/" + name).c_str(), "wb")) {
        std::fwrite(v, 4, n, f);
        std::fclose(f);
    }
}

// torch.linspace(start, end, steps) in float32 (ATen: the first half from start, the second back from end)
inline std::vector<float> linspace32(float start, float end, int steps) {
    std::vector<float> out(static_cast<size_t>(steps));
    if (steps == 1) {
        out[0] = start;
        return out;
    }
    const float step = (end - start) / static_cast<float>(steps - 1);
    for (int i = 0; i < steps; ++i)
        out[static_cast<size_t>(i)] = i < steps / 2 ? start + step * static_cast<float>(i)
                                                    : end - step * static_cast<float>(steps - 1 - i);
    return out;
}

// build_schedule with LogSNRShift(rate 0, anchor -6.2, end 2.0): steps + 1 sigmas from sigma_max to 0
inline std::vector<float> sigmas(int steps, float sigma_max = 1.f) {
    std::vector<float> t = linspace32(sigma_max, 0.f, steps + 1);
    std::vector<float> out(t.size());
    for (size_t i = 0; i < t.size(); ++i) {
        const float logsnr = 2.0f - t[i] * 8.2f;
        float s = 1.f / (1.f + std::exp(logsnr));
        if (t[i] <= 0.f) s = 0.f;
        if (t[i] >= 1.f) s = 1.f;
        out[i] = s;
    }
    out[0] = sigma_max;
    return out;
}

// ExpoFourierFeatures(dim, 0.5, 10000) of t: cos | sin of t f 2 pi
inline std::vector<float> expo_features(float t, size_t dim = 256) {
    const size_t half = dim / 2;
    const std::vector<float> ramp = linspace32(0.f, 1.f, static_cast<int>(half));
    const float lmin = static_cast<float>(std::log(0.5)), lmax = static_cast<float>(std::log(10000.0));
    std::vector<float> out(dim);
    for (size_t i = 0; i < half; ++i) {
        const float f = std::exp(ramp[i] * (lmax - lmin) + lmin);
        const float a = t * f * 2.f * kPi;
        out[i] = std::cos(a);
        out[half + i] = std::sin(a);
    }
    return out;
}

inline void silu(std::vector<float>& x) {
    for (float& v : x) v = v / (1.f + std::exp(-v));
}

// y = W x + b for a row x, W [out, in] fp32 row-major (b null: none), summed in double
inline std::vector<float> linear(const std::vector<float>& x, const float* w, const float* b, size_t out) {
    const size_t in = x.size();
    std::vector<float> y(out);
    for (size_t n = 0; n < out; ++n) {
        const float* row = w + n * in;
        double acc = 0;
        for (size_t k = 0; k < in; ++k) acc += static_cast<double>(x[k]) * row[k];
        y[n] = static_cast<float>(acc + (b ? b[n] : 0.f));
    }
    return y;
}

// MOD for the evaluations at sig (bundle.json "mod": element, slot_bytes, step_bytes, layers, runs), bf16 bits.
inline std::vector<uint16_t> mod_params(const zimage::HostTensors& host, const nlohmann::json& bundle,
                                        const std::vector<float>& sig, int evals) {
    const nlohmann::json& mod = bundle.at("mod");
    const size_t el = mod.at("element").get<size_t>(), slot = mod.at("slot_bytes").get<size_t>() / 2;
    const size_t step_el = mod.at("step_bytes").get<size_t>() / 2, layers = mod.at("layers").get<size_t>();
    const size_t H = el;
    const size_t runs = 1 + 3 * layers;
    zimage::check_mod_layout(checked_add(checked_mul(runs - 1, slot, "sa3 mod"), checked_mul(4, el, "sa3 mod"), "sa3 mod"),
                             step_el, "stableaudio");
    if (evals == 0) return {};
    const std::string p = "model.model.";
    const float* global = host.get(bundle.at("text").at("global").get<std::string>(), H);
    std::vector<uint16_t> out(static_cast<size_t>(evals) * step_el, 0);
    for (int s = 0; s < evals; ++s) {
        // to_timestep_embed(expo(t)) + the request's global
        std::vector<float> te = linear(expo_features(sig[static_cast<size_t>(s)]), host.get(p + "to_timestep_embed.0.weight", H * 256),
                                       host.get(p + "to_timestep_embed.0.bias", H), H);
        silu(te);
        te = linear(te, host.get(p + "to_timestep_embed.2.weight", H * H), host.get(p + "to_timestep_embed.2.bias", H), H);
        for (size_t i = 0; i < H; ++i) te[i] += global[i];
        const std::string q = p + "transformer.global_cond_embedder.";
        std::vector<float> gc = linear(te, host.get(q + "0.weight", H * H), host.get(q + "0.bias", H), H);
        silu(gc);
        gc = linear(gc, host.get(q + "2.weight", 6 * H * H), host.get(q + "2.bias", 6 * H), 6 * H);
        uint16_t* base = out.data() + static_cast<size_t>(s) * step_el;
        size_t run = 0;
        const auto put = [&](const std::vector<std::vector<float>>& vecs) {
            for (size_t k = 0; k < vecs.size(); ++k) {
                uint16_t* dst = base + run * slot + (1 + k) * el;
                for (size_t i = 0; i < H; ++i) dst[i] = schedule::bf16_bits(vecs[k][i]);
            }
            ++run;
        };
        // block j's six vectors: scale_a, shift_a, gate_a, scale_f, shift_f, gate_f
        const auto chunk = [&](size_t j, size_t c) {
            const float* tab = host.get(p + "transformer.layers." + std::to_string(j) + ".to_scale_shift_gate", 6 * H);
            std::vector<float> v(H);
            for (size_t i = 0; i < H; ++i) v[i] = tab[c * H + i] + gc[c * H + i];
            return v;
        };
        const auto m = [&](size_t j, const char* norm, size_t c) {        // the norm's weight times (1 + scale)
            const float* w = host.get(p + "transformer.layers." + std::to_string(j) + "." + norm + ".gamma", H);
            std::vector<float> v = chunk(j, c);
            for (size_t i = 0; i < H; ++i) v[i] = w[i] * (1.f + v[i]);
            return v;
        };
        const auto gate = [&](size_t j, size_t c) {                       // sigmoid(1 - gate)
            std::vector<float> v = chunk(j, c);
            for (size_t i = 0; i < H; ++i) v[i] = static_cast<float>(1.0 / (1.0 + std::exp(-(1.0 - static_cast<double>(v[i])))));
            return v;
        };
        const std::vector<float> zero(H, 0.f), one(H, 1.f);
        put({chunk(0, 1), m(0, "pre_norm", 0)});                                                 // a0
        for (size_t j = 0; j < layers; ++j) {
            const float* wc = host.get(p + "transformer.layers." + std::to_string(j) + ".cross_attend_norm.gamma", H);
            put({gate(j, 2), zero, std::vector<float>(wc, wc + H)});                             // r<j>
            put({chunk(j, 4), m(j, "ff_norm", 3)});                                              // c<j>
            if (j + 1 < layers) put({gate(j, 5), chunk(j + 1, 1), m(j + 1, "pre_norm", 0)});     // f<j>
            else put({gate(j, 5), zero, one});
        }
    }
    return out;
}

// ---- the CPU parts

// A Linear of the GGUF ("model_weights/<name>.weight" [out, in], ".bias" or none) as cpu_text's packed bf16.
struct Linear {
    cpu_text::avector<uint16_t> w;
    std::vector<float> b;
    cpu_text::Linear L;

    Linear() = default;
    Linear(const gguf::File& g, const std::string& name, size_t out, size_t in, bool bias) {
        const std::vector<float> f = g.floats(name + ".weight", static_cast<uint64_t>(out) * in);
        if (out % 16 || in % 2) throw std::runtime_error("sa3: " + name + " cannot be packed");
        w.resize(out * in);
        // panel64: W[o, i] at (o / 64) 64 in + (i / 2) width 2 + (o % 64) 2 + i % 2, width the group's outputs
        for (size_t o0 = 0; o0 < out; o0 += 64) {
            const size_t width = std::min<size_t>(64, out - o0);
            uint16_t* grp = w.data() + o0 * in;
            for (size_t o = 0; o < width; ++o)
                for (size_t i = 0; i < in; ++i)
                    grp[(i / 2) * width * 2 + o * 2 + i % 2] = cpu_text::to_bf16(f[(o0 + o) * in + i]);
        }
        if (bias) b = g.floats(name + ".bias", out);
        L.w = w.data();
        L.b = bias ? b.data() : nullptr;
        L.out = out;
        L.in = in;
    }
};

// y [rows, L.out] = x [rows, L.in] W^T + b, x rounded to bf16
inline std::vector<float> apply(cpu_text::Pool& pool, cpu_text::Isa isa, const Linear& lin, const float* x, size_t rows) {
    cpu_text::avector<uint16_t> xb(rows * lin.L.in);
    pool.run(rows, [&](size_t r) { cpu_text::bf16_row(isa, x + r * lin.L.in, nullptr, 1.f, xb.data() + r * lin.L.in, lin.L.in); });
    std::vector<float> y(rows * lin.L.out);
    cpu_text::gemm(pool, isa, rows, {{xb.data(), lin.L.in, &lin.L, y.data(), lin.L.out, false}});
    return y;
}

// x *= rsqrt(mean(x^2) + eps) (1 + w), per row of n (Gemma's RMSNorm)
inline void gemma_norm(float* x, size_t rows, size_t n, const std::vector<float>& w, float eps = 1e-6f) {
    for (size_t r = 0; r < rows; ++r) {
        float* v = x + r * n;
        double sq = 0;
        for (size_t i = 0; i < n; ++i) sq += static_cast<double>(v[i]) * v[i];
        const float s = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps));
        for (size_t i = 0; i < n; ++i) v[i] = v[i] * s * (1.f + w[i]);
    }
}

inline float gelu_tanh(float x) {
    return 0.5f * x * (1.f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

class Conditioner {
public:
    static constexpr size_t kD = 768, kHeads = 12, kHd = 64, kMlp = 2048, kLayers = 12, kRows = 256;

    Conditioner(std::shared_ptr<const gguf::File> g, size_t hidden, size_t layers)
        : g_(std::move(g)), H_(hidden), blocks_(layers),
          pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))), isa_(cpu_text::best_isa()) {
        const gguf::File& g_ref = *g_;
        const std::string t = "t5_weights/model.encoder.";
        for (size_t l = 0; l < kLayers; ++l) {
            const std::string p = t + "layers." + std::to_string(l) + ".";
            Layer L;
            L.q = Linear(g_ref, p + "self_attn.q_proj", kD, kD, false);
            L.k = Linear(g_ref, p + "self_attn.k_proj", kD, kD, false);
            L.v = Linear(g_ref, p + "self_attn.v_proj", kD, kD, false);
            L.o = Linear(g_ref, p + "self_attn.o_proj", kD, kD, false);
            L.gate = Linear(g_ref, p + "mlp.gate_proj", kMlp, kD, false);
            L.up = Linear(g_ref, p + "mlp.up_proj", kMlp, kD, false);
            L.down = Linear(g_ref, p + "mlp.down_proj", kD, kMlp, false);
            L.n_pre_attn = g_ref.floats(p + "pre_self_attn_layernorm.weight", kD);
            L.n_post_attn = g_ref.floats(p + "post_self_attn_layernorm.weight", kD);
            L.n_pre_ff = g_ref.floats(p + "pre_feedforward_layernorm.weight", kD);
            L.n_post_ff = g_ref.floats(p + "post_feedforward_layernorm.weight", kD);
            layers_.push_back(std::move(L));
        }
        norm_ = g_ref.floats(t + "norm.weight", kD);
        const gguf::Tensor& e = g_ref.tensor(t + "embed_tokens.weight");
        if (e.shape.size() != 2 || static_cast<size_t>(e.shape[1]) != kD) throw std::runtime_error("sa3: the T5Gemma embedding is not 768 wide");
        vocab_ = static_cast<size_t>(e.shape[0]);
        const std::string w = "model_weights/";
        padding_ = g_ref.floats(w + "conditioner.conditioners.prompt.padding_embedding", kD);
        sec_w_ = g_ref.floats(w + "conditioner.conditioners.seconds_total.embedder.embedding.1.weight", kD * 256);
        sec_b_ = g_ref.floats(w + "conditioner.conditioners.seconds_total.embedder.embedding.1.bias", kD);
        cond0_ = g_ref.floats(w + "model.model.to_cond_embed.0.weight", H_ * kD);
        cond2_ = g_ref.floats(w + "model.model.to_cond_embed.2.weight", H_ * H_);
        glob0_ = g_ref.floats(w + "model.model.to_global_embed.0.weight", H_ * kD);
        glob2_ = g_ref.floats(w + "model.model.to_global_embed.2.weight", H_ * H_);
        cond0p_ = Linear(g_ref, w + "model.model.to_cond_embed.0", H_, kD, false);
        cond2p_ = Linear(g_ref, w + "model.model.to_cond_embed.2", H_, H_, false);
    }

    // The prompt's condition rows: T5Gemma of the ids (cut at 256), the learned padding after them, to_cond_embed of
    // all 256: [256, hidden] fp32.
    std::vector<float> prompt(const std::vector<int32_t>& ids_in) {
        std::vector<int32_t> ids = ids_in;
        if (ids.size() > kRows) ids.resize(kRows);
        const size_t n = ids.size();
        std::vector<float> h(kRows * kD);
        if (n > 0) {
            const std::vector<float> enc = encode(ids);
            std::copy(enc.begin(), enc.end(), h.begin());
        }
        for (size_t r = n; r < kRows; ++r) std::copy(padding_.begin(), padding_.end(), h.begin() + static_cast<std::ptrdiff_t>(r * kD));
        return cond_embed(h, kRows);
    }

    // NumberConditioner of the seconds: [768]
    std::vector<float> seconds_embedding(float seconds) const {
        const float s = (std::min(std::max(seconds, 0.f), 384.f) - 0.f) / 384.f;
        return linear(expo_features(s), sec_w_.data(), sec_b_.data(), kD);
    }

    // The seconds' condition row: to_cond_embed of its embedding, [hidden]
    std::vector<float> seconds_row(float seconds) {
        return cond_embed(seconds_embedding(seconds), 1);
    }

    // to_global_embed of the seconds' embedding: [hidden]
    std::vector<float> global(float seconds) const {
        std::vector<float> x = linear(seconds_embedding(seconds), glob0_.data(), nullptr, H_);
        silu(x);
        return linear(x, glob2_.data(), nullptr, H_);
    }

    // Block j's to_local_embed of a local condition [frames, 257] (frames 1 with all zeros: text to audio's), [frames, hidden]
    std::vector<float> local(size_t j, const float* cond, size_t frames) {
        const std::string p = "model_weights/model.model.transformer.layers." + std::to_string(j) + ".to_local_embed.";
        const std::vector<float> w0 = g_->floats(p + "0.weight", H_ * 257), b0 = g_->floats(p + "0.bias", H_);
        const std::vector<float> w2 = g_->floats(p + "2.weight", H_ * H_), b2 = g_->floats(p + "2.bias", H_);
        std::vector<float> out(frames * H_);
        pool_.run(frames, [&](size_t f) {
            std::vector<float> h(H_);
            const float* c = cond + f * 257;
            for (size_t o = 0; o < H_; ++o) {
                const float* wr = w0.data() + o * 257;
                float s = 0.f;
                for (size_t i = 0; i < 257; ++i) s += wr[i] * c[i];
                const float v = s + b0[o];
                h[o] = v / (1.f + std::exp(-v));
            }
            for (size_t o = 0; o < H_; ++o) {
                const float* wr = w2.data() + o * H_;
                float s = 0.f;
                for (size_t i = 0; i < H_; ++i) s += wr[i] * h[i];
                out[f * H_ + o] = s + b2[o];
            }
        });
        return out;
    }

private:
    struct Layer {
        Linear q, k, v, o, gate, up, down;
        std::vector<float> n_pre_attn, n_post_attn, n_pre_ff, n_post_ff;
    };

    // to_cond_embed (768 -> hidden -> hidden, SiLU, no biases) of rows of 768
    std::vector<float> cond_embed(const std::vector<float>& x, size_t rows) {
        std::vector<float> h = apply(pool_, isa_, cond0p_, x.data(), rows);
        silu(h);
        return apply(pool_, isa_, cond2p_, h.data(), rows);
    }

    // T5Gemma's encoder over the n tokens (the padding keys are masked: only the tokens run), its final norm: [n, 768]
    std::vector<float> encode(const std::vector<int32_t>& ids) {
        const size_t n = ids.size();
        std::vector<float> x(n * kD);
        const gguf::Tensor& e = g_->tensor("t5_weights/model.encoder.embed_tokens.weight");
        std::vector<float> row(kD);
        const float normalizer = std::sqrt(static_cast<float>(kD));
        for (size_t t = 0; t < n; ++t) {
            if (ids[t] < 0 || static_cast<size_t>(ids[t]) >= vocab_) throw std::runtime_error("sa3: a token id is past the vocabulary");
            embedding_row(e, static_cast<size_t>(ids[t]), row.data());
            for (size_t c = 0; c < kD; ++c) x[t * kD + c] = row[c] * normalizer;
        }
        // RoPE: inv_freq = 1 / 10000^(2 i / 64), cos / sin of p inv_freq (fp32)
        std::vector<float> cs(n * 32), sn(n * 32);
        for (size_t p = 0; p < n; ++p)
            for (size_t i = 0; i < 32; ++i) {
                const float inv = 1.f / std::pow(10000.f, static_cast<float>(2 * i) / 64.f);
                const float a = static_cast<float>(p) * inv;
                cs[p * 32 + i] = std::cos(a);
                sn[p * 32 + i] = std::sin(a);
            }
        std::vector<float> h(n * kD);
        for (const Layer& L : layers_) {
            h = x;
            gemma_norm(h.data(), n, kD, L.n_pre_attn);
            std::vector<float> q = apply(pool_, isa_, L.q, h.data(), n), k = apply(pool_, isa_, L.k, h.data(), n);
            const std::vector<float> v = apply(pool_, isa_, L.v, h.data(), n);
            for (size_t t = 0; t < n; ++t)
                for (size_t hd = 0; hd < kHeads; ++hd) {
                    cpu_text::rotate(q.data() + t * kD + hd * kHd, 32, 0, 32, cs.data() + t * 32, sn.data() + t * 32);
                    cpu_text::rotate(k.data() + t * kD + hd * kHd, 32, 0, 32, cs.data() + t * 32, sn.data() + t * 32);
                }
            std::vector<float> o(n * kD);
            pool_.run(kHeads * n, [&](size_t job) {
                const size_t hd = job / n, i = job % n;
                std::vector<float> s(n);
                float mx = -1e30f;
                const float* qi = q.data() + i * kD + hd * kHd;
                for (size_t j = 0; j < n; ++j) {
                    const float* kj = k.data() + j * kD + hd * kHd;
                    float d = 0.f;
                    for (size_t c = 0; c < kHd; ++c) d += qi[c] * kj[c];
                    d = std::tanh(d * 0.125f / 50.f) * 50.f;         // scale 1 / sqrt(64), soft cap 50
                    s[j] = d;
                    mx = std::max(mx, d);
                }
                double sum = 0;
                for (size_t j = 0; j < n; ++j) {
                    s[j] = std::exp(s[j] - mx);
                    sum += s[j];
                }
                float* oi = o.data() + i * kD + hd * kHd;
                for (size_t c = 0; c < kHd; ++c) oi[c] = 0.f;
                for (size_t j = 0; j < n; ++j) {
                    const float pj = static_cast<float>(s[j] / sum);
                    const float* vj = v.data() + j * kD + hd * kHd;
                    for (size_t c = 0; c < kHd; ++c) oi[c] += pj * vj[c];
                }
            });
            std::vector<float> a = apply(pool_, isa_, L.o, o.data(), n);
            gemma_norm(a.data(), n, kD, L.n_post_attn);
            for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
            h = x;
            gemma_norm(h.data(), n, kD, L.n_pre_ff);
            std::vector<float> gt = apply(pool_, isa_, L.gate, h.data(), n);
            const std::vector<float> up = apply(pool_, isa_, L.up, h.data(), n);
            for (size_t i = 0; i < gt.size(); ++i) gt[i] = gelu_tanh(gt[i]) * up[i];
            std::vector<float> d = apply(pool_, isa_, L.down, gt.data(), n);
            gemma_norm(d.data(), n, kD, L.n_post_ff);
            for (size_t i = 0; i < x.size(); ++i) x[i] += d[i];
        }
        gemma_norm(x.data(), n, kD, norm_);
        return x;
    }

    void embedding_row(const gguf::Tensor& e, size_t id, float* out) const {
        // F16 (or F32 / BF16) rows, read from the mapped file
        if (e.type == gguf::kF16 || e.type == gguf::kBF16 || e.type == gguf::kF32) {
            const size_t width = e.type == gguf::kF32 ? 4 : 2;
            const uint8_t* p = g_->data(e) + id * kD * width;
            for (size_t c = 0; c < kD; ++c) {
                if (width == 4) {
                    std::memcpy(out + c, p + 4 * c, 4);
                } else {
                    uint16_t v;
                    std::memcpy(&v, p + 2 * c, 2);
                    out[c] = e.type == gguf::kF16 ? gguf::half_to_float(v) : gguf::bf16_to_float(v);
                }
            }
            return;
        }
        throw std::runtime_error("sa3: the T5Gemma embedding is of type " + e.type_name + " (F16, BF16 or F32 read)");
    }

    std::shared_ptr<const gguf::File> g_;
    size_t H_, blocks_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    std::vector<Layer> layers_;
    std::vector<float> norm_, padding_, sec_w_, sec_b_, cond0_, cond2_, glob0_, glob2_;
    Linear cond0p_, cond2p_;
    size_t vocab_ = 0;
};

}  // namespace open_diffusion::sa3

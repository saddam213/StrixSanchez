// ACE-Step 1.5's audio tokenizer and detokenizer on the CPU: the cover task's source latents (the "LM hints") from the
// VAE latents of the source audio (kernels/utilities/dit-chain/export_acestep_codes.py writes transformer_codes.bin and
// the bundle's "audio_codes" entry; the sizes below are that entry's).
//
//   The pipeline (pipeline_ace_step.py prepare_src_latents, task "cover" with source audio; the checkpoint's
//     modeling_acestep_v15_turbo.py prepare_condition with is_covers = 1 does the same): quantized, _ =
//     audio_tokenizer.tokenize(src_latents, silence_latent); src_latents = audio_token_detokenizer(quantized), cut
//     to the source's frames. A request with the 5 Hz LM's audio codes instead (audio_codes) takes quantized =
//     quantizer.get_output_from_indices(codes) and detokenizes it the same way (quantized(indices) here).
//   tokenize (diffusers AceStepAudioTokenizer): the latents [T, 64] padded with the silence latent's first frames to a
//     multiple of 5 (pool_window), a patch of 5 frames a token (5 Hz): audio_acoustic_proj (64 -> 2048, bias), the
//     attention pooler's embed_tokens (2048 -> 2048, bias), its special_token row put before the patch's 5, two
//     encoder layers over the patch's 6 rows, the final norm, row 0. Then the FSQ quantizer (one quantizer, levels
//     8 8 8 5 5 5): project_in (2048 -> 6, fp32), per dim z = tanh(z / c) c with c = 1 + 1 / (level - 1), q = 2 /
//     (level - 1) floor((level - 1) (clamp(z, -1, 1) + 1) / 2 + 0.5) - 1, project_out (6 -> 2048, fp32): quantized
//     [tokens, 2048]; a token's index is round(sum_d (q_d + 1) (level_d - 1) / 2 basis_d), basis 1, 8, 64, 512,
//     2560, 12800 (64000 codes).
//   detokenize (AceStepAudioTokenDetokenizer): embed_tokens (2048 -> 2048, bias) of a token, its row repeated 5 times
//     plus special_tokens [5, 2048], two encoder layers over those 5 rows, the final norm, proj_out (2048 -> 64,
//     bias): 5 frames a token, [5 tokens, 64].
//   The encoder layers are ACE-Step's (acestep_text.hpp's, qwen3_layers.hpp): Qwen3's layer at 2048, 16 query heads on
//   8 key / value heads of 128, bidirectional, RoPE at the row's index in its patch; a sliding_attention layer's
//   window (128) is wider than a patch, so every row sees its whole patch.
//
// Patches are independent: the layers' GEMMs run over many patches' rows at once and the attention per patch. The
// conventions are acestep_text.hpp's: bf16 weights (the checkpoint's own values, 0.39 GiB, one read at load), fp32
// activations, a Linear's input rounded to bf16 and its products summed in fp32, RoPE tables rounded to bf16. The
// quantizer runs in fp32 on the pooler's fp32 output (the bf16 pipeline gives it bf16 values); its floor makes a
// token flip to a neighbouring code where the input is near a level's edge, as the fp32 and bf16 pipelines differ
// from each other. A call runs on the machine's hardware threads (set_threads), up to 256 tokens' rows at a time.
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

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "cpu_weights.hpp"
#include "model_files.hpp"
#include "qwen3_layers.hpp"

namespace open_diffusion::acestep {

class AudioCodes {
public:
    // Reads entry["file"] through entry (bundle.json's "audio_codes" entry): the weights, 0.39 GiB, in one read.
    AudioCodes(const ModelFiles& files, const nlohmann::json& entry);

    // The quantized tokens [tokens(frames), dim()] float32 of latents [frames, channels()] (the VAE encoder's, the
    // DiT's [T, C]); silence: the silence latent [silence_frames, channels()] (TextEncoder::silence_latent()), whose
    // first frames pad the latents to a multiple of pool_window(). With indices, each token's code.
    std::vector<float> tokenize(const float* latents, size_t frames, const float* silence, size_t silence_frames,
                                std::vector<int32_t>* indices = nullptr) const;

    // The quantized tokens of codes (quantizer.get_output_from_indices: the 5 Hz LM's audio codes, each in
    // [0, codebook_size()), clamped as the pipeline clamps them).
    std::vector<float> quantized(const std::vector<int32_t>& codes) const;

    // The latents [tokens pool_window(), channels()] float32 of quantized tokens [tokens, dim()].
    std::vector<float> detokenize(const float* quantized, size_t tokens) const;

    // The cover task's source latents: detokenize(tokenize(latents)) cut to frames, [frames, channels()].
    std::vector<float> cover(const float* latents, size_t frames, const float* silence, size_t silence_frames) const;

    size_t tokens(size_t frames) const { return (frames + pool_ - 1) / pool_; }
    size_t pool_window() const { return pool_; }
    size_t channels() const { return acoustic_; }
    size_t dim() const { return d_.dim; }
    size_t codebook_size() const { return codebook_; }

    // Threads (default: the machine's) and the GEMM's instruction set (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(cpu_text::Isa isa);
    cpu_text::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }

private:
    static constexpr size_t BLOCK = 256;                                       // tokens a pass

    // The layers over x [patches seg, dim] in place: patch p is rows [p seg, (p + 1) seg), row r at position r.
    void layers(cpu_text::Pool& pool, const std::vector<cpu_text::Qwen3Layer>& L, float* x, size_t patches, size_t seg) const;
    // project_out of FSQ codes [n][levels] into out [n, dim].
    void project_out(cpu_text::Pool& pool, const float* codes, size_t n, float* out) const;

    cpu_text::Qwen3Dims d_{};
    size_t acoustic_ = 64, pool_ = 5, codebook_ = 1, threads_ = 1;
    std::vector<int> levels_;
    std::vector<int64_t> basis_;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
    cpu_text::TextWeights weights_;
    cpu_text::Linear acoustic_proj_, pool_embed_, det_embed_, det_proj_;
    std::vector<cpu_text::Qwen3Layer> pool_layers_, det_layers_;
    const float *special_ = nullptr, *pool_norm_ = nullptr, *special5_ = nullptr, *det_norm_ = nullptr;
    const float *in_w_ = nullptr, *in_b_ = nullptr, *out_w_ = nullptr, *out_b_ = nullptr;
};

inline AudioCodes::AudioCodes(const ModelFiles& files, const nlohmann::json& e) {
    // Sizes
    d_ = cpu_text::qwen3_dims(e, false);
    acoustic_ = e.at("acoustic_dim").get<size_t>();
    pool_ = e.at("pool_window").get<size_t>();
    levels_ = e.at("fsq_levels").get<std::vector<int>>();
    const auto tw = e.at("tokenizer_windows").get<std::vector<size_t>>();
    const auto dw = e.at("detokenizer_windows").get<std::vector<size_t>>();
    bool known = d_.attention_ok() && pool_ > 0 && !levels_.empty() && !tw.empty() && !dw.empty() &&
                 e.at("dtype").get<std::string>() == "bf16";
    for (size_t w : tw) known = known && (w == 0 || w >= pool_);              // every row sees its patch
    for (size_t w : dw) known = known && (w == 0 || w + 1 >= pool_);
    for (int l : levels_) known = known && l >= 2;
    if (!known) throw std::runtime_error("acestep: unknown audio_codes entry");
    int64_t b = 1;
    for (int l : levels_) {
        basis_.push_back(b);
        b *= l;
    }
    codebook_ = static_cast<size_t>(b);
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = cpu_text::best_isa();

    // Weights
    weights_ = cpu_text::TextWeights("acestep codes", {{&e.at("tensors"), files.path(e.at("file").get<std::string>())}},
                                     std::min<size_t>(8, threads_));
    cpu_text::TextWeights& w = weights_;
    const size_t D = d_.dim, A = acoustic_, Q = levels_.size();
    const std::string t = "tokenizer.", p = "tokenizer.attention_pooler.", k = "detokenizer.";
    acoustic_proj_ = w.linear(t + "audio_acoustic_proj.weight", D, A, w.f32(t + "audio_acoustic_proj.bias", {D}));
    pool_embed_ = w.linear(p + "embed_tokens.weight", D, D, w.f32(p + "embed_tokens.bias", {D}));
    special_ = w.f32(p + "special_token", {1, 1, D});
    for (size_t l = 0; l < tw.size(); ++l)
        pool_layers_.push_back(cpu_text::qwen3_layer(w, p + "layers." + std::to_string(l) + ".", d_, 0));
    pool_norm_ = w.f32(p + "norm.weight", {D});
    in_w_ = w.f32(t + "quantizer.project_in.weight", {Q, D});
    in_b_ = w.f32(t + "quantizer.project_in.bias", {Q});
    out_w_ = w.f32(t + "quantizer.project_out.weight", {D, Q});
    out_b_ = w.f32(t + "quantizer.project_out.bias", {D});
    det_embed_ = w.linear(k + "embed_tokens.weight", D, D, w.f32(k + "embed_tokens.bias", {D}));
    special5_ = w.f32(k + "special_tokens", {1, pool_, D});
    for (size_t l = 0; l < dw.size(); ++l)
        det_layers_.push_back(cpu_text::qwen3_layer(w, k + "layers." + std::to_string(l) + ".", d_, 0));
    det_norm_ = w.f32(k + "norm.weight", {D});
    det_proj_ = w.linear(k + "proj_out.weight", A, D, w.f32(k + "proj_out.bias", {A}));
}

inline void AudioCodes::set_isa(cpu_text::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(cpu_text::best_isa()))
        throw std::runtime_error(std::string("acestep: this CPU has no ") + cpu_text::isa_name(isa));
    isa_ = isa;
}

inline void AudioCodes::layers(cpu_text::Pool& pool, const std::vector<cpu_text::Qwen3Layer>& layers, float* x,
                               size_t patches, size_t seg) const {
    using namespace cpu_text;
    const Qwen3Dims& d = d_;
    const size_t T = patches * seg, D = d.dim, F = d.ffn, hd = d.head_dim, H = d.heads, KV = d.kv_heads;
    const size_t qd = H * hd, kvd = KV * hd, half = hd / 2, group = H / KV;
    const size_t ldx = std::max({D, F, qd}) + 32;
    avector<float> qkv(T * (qd + 2 * kvd)), core(T * qd), gate(T * F), up(T * F);
    avector<uint16_t> xb(T * ldx);
    std::vector<float> cs, sn;
    rope_table(seg, rope_inv(d.theta, half, hd), cs, sn);
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    for (const Qwen3Layer& L : layers) {
        // Attention: projections
        float* q = qkv.data();
        float* k = q + T * qd;
        float* v = k + T * kvd;
        rms_norm_bf16(pool, isa_, x, T, D, L.in_norm, d.eps, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &L.q, q, qd, false}, {xb.data(), ldx, &L.k, k, kvd, false},
                             {xb.data(), ldx, &L.v, v, kvd, false}});
        // q / k RMSNorm per head, RoPE at the row's index in its patch
        pool.run(T, [&](size_t t) {
            const size_t r = t % seg;
            for (size_t h = 0; h < H; ++h) {
                float* qh = q + t * qd + h * hd;
                rms_row(qh, qh, hd, L.q_norm, d.eps);
                rotate(qh, half, 0, half, cs.data() + r * half, sn.data() + r * half);
            }
            for (size_t h = 0; h < KV; ++h) {
                float* kh = k + t * kvd + h * hd;
                rms_row(kh, kh, hd, L.k_norm, d.eps);
                rotate(kh, half, 0, half, cs.data() + r * half, sn.data() + r * half);
            }
        });
        // Attention within each patch (all its rows), per patch and head
        pool.run(patches * H, [&](size_t job) {
            const size_t P = job / H, h = job % H, g = h / group, r0 = P * seg, S = seg, Dh = hd;
            std::vector<float> s(S);
            for (size_t i = 0; i < S; ++i) {
                const float* qi = q + (r0 + i) * qd + h * Dh;
                float mx = -INFINITY;
                for (size_t j = 0; j < S; ++j) {
                    const float* kj = k + (r0 + j) * kvd + g * Dh;
                    float a = 0.f;
                    for (size_t e = 0; e < Dh; ++e) a += qi[e] * kj[e];
                    s[j] = a * scale;
                    mx = std::max(mx, s[j]);
                }
                double sum = 0;
                for (size_t j = 0; j < S; ++j) {
                    s[j] = std::exp(s[j] - mx);
                    sum += s[j];
                }
                const float inv = static_cast<float>(1.0 / sum);
                float* oi = core.data() + (r0 + i) * qd + h * Dh;
                for (size_t e = 0; e < Dh; ++e) oi[e] = 0.f;
                for (size_t j = 0; j < S; ++j) {
                    const float pj = s[j] * inv;
                    const float* vj = v + (r0 + j) * kvd + g * Dh;
                    for (size_t e = 0; e < Dh; ++e) oi[e] += pj * vj[e];
                }
            }
        });
        pool.run(T, [&](size_t t) { bf16_row(isa_, core.data() + t * qd, nullptr, 1.f, xb.data() + t * ldx, qd); });
        gemm(pool, isa_, T, {{xb.data(), ldx, &L.o, x, D, true}});
        // SwiGLU
        rms_norm_bf16(pool, isa_, x, T, D, L.post_norm, d.eps, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &L.gate, gate.data(), F, false}, {xb.data(), ldx, &L.up, up.data(), F, false}});
        swiglu_bf16(pool, isa_, gate.data(), up.data(), F, T, F, xb.data(), ldx);
        gemm(pool, isa_, T, {{xb.data(), ldx, &L.down, x, D, true}});
    }
}

inline void AudioCodes::project_out(cpu_text::Pool& pool, const float* codes, size_t n, float* out) const {
    // F.linear in fp32: out = W [dim, levels] codes + b
    const size_t D = d_.dim, Q = levels_.size();
    pool.run(n, [&](size_t i) {
        for (size_t o = 0; o < D; ++o) {
            float a = 0.f;
            for (size_t j = 0; j < Q; ++j) a += out_w_[o * Q + j] * codes[i * Q + j];
            out[i * D + o] = a + out_b_[o];
        }
    });
}

inline std::vector<float> AudioCodes::tokenize(const float* latents, size_t frames, const float* silence,
                                               size_t silence_frames, std::vector<int32_t>* indices) const {
    using namespace cpu_text;
    const size_t N = tokens(frames), D = d_.dim, A = acoustic_, Q = levels_.size(), S = pool_ + 1;
    if (frames == 0) throw std::runtime_error("acestep: no latents to tokenize");
    if (N * pool_ > frames && (!silence || silence_frames < N * pool_ - frames))
        throw std::runtime_error("acestep: the silence latent is too short to pad the latents");
    std::vector<float> out(N * D);
    if (indices) indices->assign(N, 0);
    Pool pool(threads_);
    for (size_t n0 = 0; n0 < N; n0 += BLOCK) {
        const size_t nb = std::min(BLOCK, N - n0), F = nb * pool_, ldx = A + 32;
        // The block's frames (the silence latent's first frames past the end), audio_acoustic_proj
        avector<uint16_t> xb(F * ldx);
        pool.run(F, [&](size_t f) {
            const size_t g = n0 * pool_ + f;
            const float* src = g < frames ? latents + g * A : silence + (g - frames) * A;
            bf16_row(isa_, src, nullptr, 1.f, xb.data() + f * ldx, A);
        });
        avector<float> h(F * D);
        gemm(pool, isa_, F, {{xb.data(), ldx, &acoustic_proj_, h.data(), D, false}});
        // The pooler: embed_tokens of the frames, a patch's rows special_token and its 5 frames' rows
        const size_t ldh = D + 32;
        avector<uint16_t> hb(F * ldh);
        pool.run(F, [&](size_t f) { bf16_row(isa_, h.data() + f * D, nullptr, 1.f, hb.data() + f * ldh, D); });
        gemm(pool, isa_, F, {{hb.data(), ldh, &pool_embed_, h.data(), D, false}});
        avector<float> x(nb * S * D);
        pool.run(nb * S, [&](size_t r) {
            const size_t p = r / S, i = r % S;
            std::memcpy(x.data() + r * D, i == 0 ? special_ : h.data() + (p * pool_ + i - 1) * D, D * sizeof(float));
        });
        layers(pool, pool_layers_, x.data(), nb, S);
        // Row 0's final norm, the quantizer (project_in, the FSQ levels, project_out)
        std::vector<float> codes(nb * Q);
        pool.run(nb, [&](size_t p) {
            std::vector<float> r(D), c(Q);
            rms_row(x.data() + p * S * D, r.data(), D, pool_norm_, d_.eps);
            double index = 0;
            for (size_t j = 0; j < Q; ++j) {
                float a = 0.f;
                for (size_t i = 0; i < D; ++i) a += in_w_[j * D + i] * r[i];
                a += in_b_[j];
                const float lm1 = static_cast<float>(levels_[j]) - 1.f;
                const float soft = 1.f + 1.f / lm1;
                const float zz = std::tanh(a / soft) * soft;
                const float bracket = lm1 * (std::clamp(zz, -1.f, 1.f) + 1.f) / 2.f + 0.5f;
                const float step = 2.f / lm1;
                c[j] = step * std::floor(bracket) - 1.f;
                index += static_cast<double>((c[j] + 1.f) / step) * static_cast<double>(basis_[j]);
            }
            if (indices) (*indices)[n0 + p] = static_cast<int32_t>(std::llround(index));
            std::memcpy(codes.data() + p * Q, c.data(), Q * sizeof(float));
        });
        project_out(pool, codes.data(), nb, out.data() + n0 * D);
    }
    return out;
}

inline std::vector<float> AudioCodes::quantized(const std::vector<int32_t>& codes) const {
    // get_output_from_indices: per dim (index / basis) % level, times 2 / (level - 1), minus 1; project_out
    const size_t Q = levels_.size();
    std::vector<float> c(codes.size() * Q), out(codes.size() * d_.dim);
    for (size_t i = 0; i < codes.size(); ++i) {
        const int64_t id = std::clamp<int64_t>(codes[i], 0, static_cast<int64_t>(codebook_) - 1);
        for (size_t j = 0; j < Q; ++j)
            c[i * Q + j] = static_cast<float>(id / basis_[j] % levels_[j]) * (2.f / (static_cast<float>(levels_[j]) - 1.f)) - 1.f;
    }
    cpu_text::Pool pool(threads_);
    project_out(pool, c.data(), codes.size(), out.data());
    return out;
}

inline std::vector<float> AudioCodes::detokenize(const float* quantized, size_t N) const {
    using namespace cpu_text;
    const size_t D = d_.dim, A = acoustic_, P = pool_, ldq = D + 32;
    std::vector<float> out(N * P * A);
    Pool pool(threads_);
    for (size_t n0 = 0; n0 < N; n0 += BLOCK) {
        const size_t nb = std::min(BLOCK, N - n0);
        // embed_tokens, each token's row repeated pool_window times plus special_tokens
        avector<uint16_t> qb(nb * ldq);
        pool.run(nb, [&](size_t i) { bf16_row(isa_, quantized + (n0 + i) * D, nullptr, 1.f, qb.data() + i * ldq, D); });
        avector<float> e(nb * D);
        gemm(pool, isa_, nb, {{qb.data(), ldq, &det_embed_, e.data(), D, false}});
        avector<float> x(nb * P * D);
        pool.run(nb * P, [&](size_t r) {
            const float* a = e.data() + r / P * D;
            const float* s = special5_ + r % P * D;
            float* y = x.data() + r * D;
            for (size_t i = 0; i < D; ++i) y[i] = a[i] + s[i];
        });
        layers(pool, det_layers_, x.data(), nb, P);
        // The final norm, proj_out
        const size_t R = nb * P, ldx = D + 32;
        avector<uint16_t> xb(R * ldx);
        rms_norm_bf16(pool, isa_, x.data(), R, D, det_norm_, d_.eps, xb.data(), ldx);
        gemm(pool, isa_, R, {{xb.data(), ldx, &det_proj_, out.data() + n0 * P * A, A, false}});
    }
    return out;
}

inline std::vector<float> AudioCodes::cover(const float* latents, size_t frames, const float* silence,
                                            size_t silence_frames) const {
    const std::vector<float> q = tokenize(latents, frames, silence, silence_frames);
    std::vector<float> src = detokenize(q.data(), tokens(frames));
    src.resize(frames * acoustic_);
    return src;
}

}  // namespace open_diffusion::acestep

// The image models' VAE encoders on the CPU: a picture to the values the DiT's LAT rows hold for it at sigma 0 (an
// image to image request's start, an edit's references). One network for all of them, driven by the bundle's
// "vae_encoder" entry (kernels/utilities/dit-chain/export_vae_encoder.py writes it and vae_encoder.bin; its docstring
// lists the models and what is folded where).
//
//   The network: conv_in (3 x 3), then the entry's ops in order: resnet (x = shortcut(x) + conv2(SiLU(norm2(conv1(
//     SiLU(norm1(x))))))), down (a 3 x 3 conv of stride 2 after a pad of the right column and the bottom row), save /
//     avg_add (Wan 2.2's residual down blocks: x += the block input averaged over 2 x 2 positions and channel groups),
//     attention (one head over all positions: x += out(softmax(q k^T) v), q k v from norm(x)), and out (SiLU(norm(x)),
//     then conv_out with quant_conv's mean half folded in: the posterior's mean). The norm is GroupNorm or the
//     per-position RMS norm (F.normalize(x) sqrt(C) gamma); the convs' padding zeros or reflected. A 3D causal conv
//     on one frame is its last temporal slice, so every conv here is 2D.
//   The output: a token is patch x patch latents ((y, x) row-major), its value k is latent channel c of latent pixel
//     (p ty + dy, p tx + dx) with k = c p^2 + dy p + dx ("c_dy_dx") or (dy p + dx) z + c ("dy_dx_c"), times
//     out_scale[k] plus out_shift[k] (the pipeline's normalisation: FLUX.2's BatchNorm over the packed values, the
//     others' per channel).
//   MiniMax-H3's pipeline encodes in tiles (the entry's "tile"): 256 px tiles, overlaps of at least 64 px widened in
//     steps of 16 px, each tile encoded alone (its own reflect padding and GroupNorm statistics), the latents blended
//     linearly rows then columns as AutoencoderKLMiniMaxH3Image._stitch_tiles does. The other models encode whole.
//
// The activations are channel-last fp32, a row of channels a position. A 3 x 3 conv reads a padded bf16 copy of its
// input ((H + 2) x (W + 2) positions, the borders zero or reflected), made by a pass that applies the norm and the
// SiLU, and is a GEMM over the positions with cpu_text.hpp's tiles: a job is a run of positions of one output row by
// a group of 64 outputs, the inputs a tap and up to 512 channels at a time (the group's weights for them stay in L2),
// each tile's positions read with the row stride of the conv's stride. Each output's sum runs over its inputs in
// order (the bias, then the taps and channels), so the result depends neither on the threads nor on the jobs.
// conv_in runs in fp32 (its input is the picture, 3 or 4 channels); the 1 x 1 convs, the attention's projections
// and its two products (scores and values, keys and values packed at run time as Linears) are cpu_text's gemm. The
// inputs of every GEMM are rounded to bf16, the weights are the checkpoint's bf16 (the fp32 ones rounded), the sums
// fp32: the latents are within the bf16 pipelines' own error of the fp32 reference (export_vae_encoder.py's numbers).
//
// The memory is the weights (39-155 MB, one read) and an encode's buffers, sized at its start for its largest stage:
// two fp32 activations and the padded input, about 1.3 GB at 1024 x 1024 and 2.6 GB at 2048 x 1024 for the FLUX
// VAEs at full resolution (the Wan VAEs have 96 channels there: 2 GB at 2048 x 1024; MiniMax-H3's tiles are 256 px).
// An encode runs on the machine's hardware threads (set_threads), started for the call and joined before it
// returns, with denormals flushed to zero on them. Without AVX-512 BF16 the GEMMs take cpu_text's AVX2 or plain C++
// path: the same sums in another order of a few roundings.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "cpu_weights.hpp"
#include "model_files.hpp"

namespace open_diffusion::vae {

namespace encoder_ops {

using cpu_text::avector;
using cpu_text::Gemm;
using cpu_text::Isa;
using cpu_text::Linear;
using cpu_text::Pool;

constexpr size_t GROUP = cpu_text::GROUP;                                     // a weight group's outputs (64)
constexpr size_t KC = 2 * cpu_text::KP;                                       // a chunk's channels at most (512)
constexpr size_t SEG = 256;                                                   // a job's positions at most

// 64-byte aligned storage of n values, not initialized (every pass writes what the next one reads).
template <class T>
class Buffer {
public:
    explicit Buffer(size_t n)
        : p_(static_cast<T*>(::operator new(std::max<size_t>(1, n) * sizeof(T), std::align_val_t(64)))) {}
    ~Buffer() { ::operator delete(p_, std::align_val_t(64)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* get() const { return p_; }

private:
    T* p_;
};

// A 3 x 3 conv: its Linear over [out, 9 in] (column (3 ky + kx) in + c) and its input channels.
struct Conv {
    Linear w;
    size_t in = 0;
};

// The norm of a pass: none (the conv input is x itself), GroupNorm with `groups` groups, or the RMS norm.
struct Norm {
    enum Kind { none, group, rms } kind = none;
    const float* w = nullptr;
    const float* b = nullptr;
};

// The borders of a padded copy ((H + 2) x (W + 2) positions of C values): zero, or reflected (x[-1] = x[1],
// x[W] = x[W - 2], the corners too, as F.pad's "reflect" over both axes).
template <class T>
inline void fill_borders(Pool& pool, T* a, size_t H, size_t W, size_t C, bool reflect) {
    const size_t Wp = W + 2, row = Wp * C;
    pool.run(H, [&](size_t y) {
        T* r = a + (y + 1) * row;
        if (reflect) {
            std::memcpy(r, r + 2 * C, C * sizeof(T));
            std::memcpy(r + (W + 1) * C, r + (W - 1) * C, C * sizeof(T));
        } else {
            std::memset(r, 0, C * sizeof(T));
            std::memset(r + (W + 1) * C, 0, C * sizeof(T));
        }
    });
    if (reflect) {
        std::memcpy(a, a + 2 * row, row * sizeof(T));
        std::memcpy(a + (H + 1) * row, a + (H - 1) * row, row * sizeof(T));
    } else {
        std::memset(a, 0, row * sizeof(T));
        std::memset(a + (H + 1) * row, 0, row * sizeof(T));
    }
}

// GroupNorm's per-channel scale and shift over x [N][C] (groups of C / G channels over all positions): s = w rstd,
// t = b - mean s, the sums in float64.
inline void group_affine(Pool& pool, const float* x, size_t N, size_t C, size_t G, float eps, const float* w,
                         const float* b, std::vector<float>& s, std::vector<float>& t) {
    const size_t jobs = std::min<size_t>(N, 256), per = (N + jobs - 1) / jobs, cg = C / G;
    std::vector<double> part(jobs * 2 * G, 0.0);
    pool.run(jobs, [&](size_t j) {
        double* p = part.data() + j * 2 * G;
        for (size_t i = j * per; i < std::min(N, (j + 1) * per); ++i) {
            const float* r = x + i * C;
            for (size_t g = 0; g < G; ++g) {
                double a = 0, q = 0;
                for (size_t c = g * cg; c < (g + 1) * cg; ++c) {
                    a += r[c];
                    q += static_cast<double>(r[c]) * r[c];
                }
                p[2 * g] += a;
                p[2 * g + 1] += q;
            }
        }
    });
    s.resize(C);
    t.resize(C);
    const double n = static_cast<double>(N) * static_cast<double>(cg);
    for (size_t g = 0; g < G; ++g) {
        double a = 0, q = 0;
        for (size_t j = 0; j < jobs; ++j) {
            a += part[j * 2 * G + 2 * g];
            q += part[j * 2 * G + 2 * g + 1];
        }
        const double mean = a / n, var = std::max(0.0, q / n - mean * mean);
        const double r = 1.0 / std::sqrt(var + static_cast<double>(eps));
        for (size_t c = g * cg; c < (g + 1) * cg; ++c) {
            s[c] = static_cast<float>(w[c] * r);
            t[c] = static_cast<float>(b[c] - mean * w[c] * r);
        }
    }
}

// A conv input from x [H][W][C]: bf16 of x, of norm(x), or of SiLU(norm(x)), into the padded copy a (padded: rows
// of W + 2 positions, the borders filled) or, with padded false, into a [H W][C] (a 1 x 1 conv's or the attention's).
inline void to_input(Pool& pool, Isa isa, const float* x, size_t H, size_t W, size_t C, const Norm& norm, size_t groups,
                     float eps, bool silu, bool padded, bool reflect, uint16_t* a) {
    std::vector<float> s, t;
    if (norm.kind == Norm::group) group_affine(pool, x, H * W, C, groups, eps, norm.w, norm.b, s, t);
    pool.run(H, [&](size_t y) {
        thread_local std::vector<float> v;
        v.resize(C);
        float* tmp = v.data();
        const float* sc = s.data();
        const float* sh = t.data();
        const float* gw = norm.w;
        const size_t n = C;
        for (size_t x0 = 0; x0 < W; ++x0) {
            const float* r = x + (y * W + x0) * C;
            uint16_t* dst = a + (padded ? ((y + 1) * (W + 2) + x0 + 1) : (y * W + x0)) * C;
            if (norm.kind == Norm::group) {
                for (size_t c = 0; c < n; ++c) tmp[c] = r[c] * sc[c] + sh[c];
            } else if (norm.kind == Norm::rms) {
                // F.normalize: x / max(||x||, 1e-12), sqrt(C) is in the weight
                double q = 0;
                for (size_t c = 0; c < n; ++c) q += static_cast<double>(r[c]) * r[c];
                const float k = static_cast<float>(1.0 / std::max(std::sqrt(q), 1e-12));
                for (size_t c = 0; c < n; ++c) tmp[c] = r[c] * k * gw[c];
            } else {
                std::memcpy(tmp, r, n * sizeof(float));
            }
            if (silu) cpu_text::sigmoid_row(isa, tmp, n, true);
            cpu_text::bf16_row(isa, tmp, nullptr, 1.f, dst, n);
        }
    });
    if (padded) fill_borders(pool, a, H, W, C, reflect);
}

// A tile of the GEMM: m positions (x, rows ldx apart) by the group's width at its pair k0, kn pairs; acc = c (or 0)
// + b (or 0) first. cpu_text's tiles: AVX-512 BF16 up to 6 positions by 4 panels, AVX2 / plain C++ up to 4 by one.
inline void tile(Isa isa, size_t m, size_t width, const uint16_t* x, size_t ldx, const uint16_t* w, size_t kn,
                 float* y, size_t ldy, const float* c, const float* b, const uint16_t* pf) {
    const size_t wstep = width * 2, panels = width / 16;
#if CPU_TEXT_X86
    if (isa == Isa::avx512bf16) return cpu_text::avx512bf16_tile(m, panels)(x, ldx, w, wstep, kn, y, ldy, c, b, pf);
    if (isa == Isa::avx2) {
        for (size_t p = 0; p < panels; ++p)
            cpu_text::avx2_panel(m)(x, ldx, w + p * 32, wstep, kn, y + p * 16, ldy, c ? c + p * 16 : nullptr,
                                    b ? b + p * 16 : nullptr, pf ? pf + p * 32 : nullptr);
        return;
    }
#endif
    for (size_t p = 0; p < panels; ++p)
        cpu_text::panel_scalar(m, x, ldx, w + p * 32, wstep, kn, y + p * 16, ldy, c ? c + p * 16 : nullptr,
                               b ? b + p * 16 : nullptr);
}

// y [Ho][Wo][out] = (or +=, add) the conv L of the padded input a ((H + 2) x (W + 2) x L.in), stride 1 (Ho, Wo = H,
// W) or 2 (H / 2, W / 2: output (i, j) reads input rows 2 i + ky, columns 2 j + kx, the bottom / right pad at H, W).
// A job's positions: with stride 1 a run of the padded grid's (output (y, x) at y (W + 2) + x, a tap's input at a
// fixed offset from it), so runs go on across rows and small grids still fill the tiles, the 2 border positions a
// row computed and dropped; with stride 2 a run of one output row.
inline void conv3x3(Pool& pool, Isa isa, const Conv& L, const uint16_t* a, size_t H, size_t W, size_t stride, float* y,
                    bool add) {
    const size_t C = L.in, K = 9 * C, out = L.w.out, Wp = W + 2;
    const size_t Ho = H / stride, Wo = W / stride, o = stride - 1;            // padded offset of the taps' origin
    const size_t Q = stride == 1 ? (H - 1) * Wp + W : 0;                       // stride 1: padded positions computed
    const size_t segs = stride == 1 ? (Q + SEG - 1) / SEG : (Wo + SEG - 1) / SEG, rows = stride == 1 ? segs : Ho * segs;
    const size_t groups = (out + GROUP - 1) / GROUP;
    const size_t mr = isa == Isa::avx512bf16 ? cpu_text::MR_AVX512 : cpu_text::MR_PANEL;
    struct Chunk {
        size_t tap, c0, n;
    };
    std::vector<Chunk> chunks;
    for (size_t t = 0; t < 9; ++t)
        for (size_t c = 0; c < C; c += KC) chunks.push_back({t, c, std::min(KC, C - c)});
    // Jobs: a group's runs together, so a thread's next job mostly reads the weights it has
    pool.run(groups * rows, [&](size_t j) {
        const size_t g = j / rows, oy = stride == 1 ? 0 : j % rows / segs, p0 = j % segs * SEG;
        const size_t m = std::min(SEG, (stride == 1 ? Q : Wo) - p0);
        const size_t n0 = g * GROUP, width = std::min(GROUP, out - n0);
        const uint16_t* wg = L.w.w + n0 * K;
        thread_local avector<float> strip;
        if (strip.size() < SEG * GROUP) strip.resize(SEG * GROUP);
        float* sp = strip.data();
        for (size_t q = 0; q < chunks.size(); ++q) {
            const Chunk& ch = chunks[q];
            const size_t ky = ch.tap / 3, kx = ch.tap % 3;
            const uint16_t* w = wg + (ch.tap * C + ch.c0) * width;
            const uint16_t* next = q + 1 < chunks.size() ? wg + (chunks[q + 1].tap * C + chunks[q + 1].c0) * width : nullptr;
            const uint16_t* run = a + ((stride * oy + o + ky) * Wp + o + kx + stride * p0) * C + ch.c0;
            for (size_t r = 0; r < m; r += mr) {
                const size_t n = std::min(mr, m - r);
                tile(isa, n, width, run + stride * r * C, stride * C, w, ch.n / 2, sp + r * GROUP, GROUP,
                     q > 0 ? sp + r * GROUP : nullptr, q == 0 ? L.w.b + n0 : nullptr, r == 0 ? next : nullptr);
            }
        }
        for (size_t i = 0; i < m; ++i) {
            size_t at = oy * Wo + p0 + i;
            if (stride == 1) {
                const size_t py = (p0 + i) / Wp, px = (p0 + i) % Wp;
                if (px >= W) continue;
                at = py * W + px;
            }
            float* d = y + at * out + n0;
            const float* v = sp + i * GROUP;
            if (add) {
                for (size_t c = 0; c < width; ++c) d[c] += v[c];
            } else {
                std::memcpy(d, v, width * sizeof(float));
            }
        }
    });
}

#if CPU_TEXT_X86
// One position of conv3x3_f32 with AVX2: s[out] = b + the taps' input rows src[t] times w.
CPU_TEXT_AVX2 inline void conv_f32_avx2(const float* const* src, size_t in, const float* w, const float* b, size_t out,
                                        float* s) {
    for (size_t o0 = 0; o0 < out; o0 += 64) {
        const size_t n = std::min<size_t>(64, out - o0) / 8;
        __m256 acc[8];
        for (size_t k = 0; k < n; ++k) acc[k] = _mm256_loadu_ps(b + o0 + 8 * k);
        for (size_t t = 0; t < 9; ++t)
            for (size_t c = 0; c < in; ++c) {
                const __m256 v = _mm256_set1_ps(src[t][c]);
                const float* wr = w + (t * in + c) * out + o0;
                for (size_t k = 0; k < n; ++k) acc[k] = _mm256_fmadd_ps(v, _mm256_loadu_ps(wr + 8 * k), acc[k]);
            }
        for (size_t k = 0; k < n; ++k) _mm256_storeu_ps(s + o0 + 8 * k, acc[k]);
    }
}
#endif

// y [H][W][out] = the 3 x 3 conv of the padded fp32 input p ((H + 2) x (W + 2) x in), weights [9 in][out], in fp32.
inline void conv3x3_f32(Pool& pool, Isa isa, const float* p, size_t H, size_t W, size_t in, const float* w, const float* b,
                        size_t out, float* y) {
    const bool avx2 = isa != Isa::scalar && out % 8 == 0;
    pool.run(H, [&](size_t oy) {
        thread_local std::vector<float> acc;
        acc.resize(out);
        float* s = acc.data();
        const size_t n = out, Wp = W + 2;
        for (size_t ox = 0; ox < W; ++ox) {
#if CPU_TEXT_X86
            if (avx2) {
                const float* src[9];
                for (size_t t = 0; t < 9; ++t) src[t] = p + ((oy + t / 3) * Wp + ox + t % 3) * in;
                conv_f32_avx2(src, in, w, b, n, y + (oy * W + ox) * out);
                continue;
            }
#endif
            for (size_t c = 0; c < n; ++c) s[c] = b[c];
            for (size_t t = 0; t < 9; ++t) {
                const float* src = p + ((oy + t / 3) * Wp + ox + t % 3) * in;
                for (size_t c = 0; c < in; ++c) {
                    const float v = src[c];
                    const float* wr = w + (t * in + c) * n;
                    for (size_t k = 0; k < n; ++k) s[k] += v * wr[k];
                }
            }
            std::memcpy(y + (oy * W + ox) * out, s, n * sizeof(float));
        }
    });
}

// A Linear [out, in] (out % 16 == 0, in % 2 == 0) packed from the values get(o, i).
template <class F>
inline void pack_linear(Pool& pool, size_t out, size_t in, const F& get, uint16_t* dst) {
    const size_t groups = (out + GROUP - 1) / GROUP;
    pool.run(groups, [&](size_t g) {
        const size_t n0 = g * GROUP, width = std::min(GROUP, out - n0);
        uint16_t* d = dst + n0 * in;
        for (size_t i = 0; i < in; ++i)
            for (size_t k = 0; k < width; ++k) d[(i / 2) * width * 2 + k * 2 + i % 2] = get(n0 + k, i);
    });
}

#if CPU_TEXT_X86
// The max of v[0, n - n % 8) (or -inf); then e^(v - mx) over that part, in place, and its sum.
CPU_TEXT_AVX2 inline float max_avx2(const float* v, size_t n) {
    __m256 m = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    for (size_t i = 0; i + 8 <= n; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(v + i));
    float r[8];
    _mm256_storeu_ps(r, m);
    return *std::max_element(r, r + 8);
}
CPU_TEXT_AVX2 inline double exp_sum_avx2(float* v, size_t n, float mx) {
    const __m256 m = _mm256_set1_ps(mx);
    __m256 s = _mm256_setzero_ps();
    for (size_t i = 0; i + 8 <= n; i += 8) {
        const __m256 e = cpu_text::exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(v + i), m));
        _mm256_storeu_ps(v + i, e);
        s = _mm256_add_ps(s, e);
    }
    float r[8];
    _mm256_storeu_ps(r, s);
    double sum = 0;
    for (float x : r) sum += x;
    return sum;
}
#endif

// A row of scores s [n] to probabilities, bf16 into p (p[n, np) zero): the AVX2 exp where the CPU has it.
inline void softmax_row(Isa isa, float* s, size_t n, size_t np, uint16_t* p) {
    size_t v = 0;
    float mx = -std::numeric_limits<float>::infinity();
#if CPU_TEXT_X86
    if (isa != Isa::scalar) {
        v = n - n % 8;
        mx = max_avx2(s, n);
    }
#endif
    for (size_t j = v; j < n; ++j) mx = std::max(mx, s[j]);
    double sum = 0;
#if CPU_TEXT_X86
    if (v) sum = exp_sum_avx2(s, n, mx);
#endif
    for (size_t j = v; j < n; ++j) {
        s[j] = std::exp(s[j] - mx);
        sum += s[j];
    }
    cpu_text::bf16_row(isa, s, nullptr, static_cast<float>(1.0 / sum), p, n);
    std::fill(p + n, p + np, uint16_t(0));
}
}  // namespace encoder_ops

class Encoder {
public:
    // Reads bundle["vae_encoder"]["file"]: the weights in one read.
    Encoder(const ModelFiles& files, const nlohmann::json& bundle);

    // The LAT values of the picture rgb (RGB8, [height][width][3]; width and height multiples of pixels()):
    // [tokens][values()], tokens (y, x) row-major over height / pixels() x width / pixels().
    // patch: the tokens' patch when not the entry's (0), a multiple of it: Ideogram packs its references by 4. The
    // normalisation of a latent pixel is its slot's in the entry's patch (the statistics tiled over the larger one).
    std::vector<float> encode(const uint8_t* rgb, int width, int height, int patch = 0) const;

    // How much of each value an inpainting mask repaints (mask: [height][width] bytes, 255 all of it, 0 none): the
    // mean over the value's latent pixel, laid out as encode()'s values are.
    std::vector<float> mask(const uint8_t* mask, int width, int height) const;

    int values(int patch = 0) const { return patch ? static_cast<int>(latent_) * patch * patch : static_cast<int>(values_); }
    int pixels() const { return static_cast<int>(scale_ * patch_); }      // a token's pixels a side

    // Threads of an encode (default: the machine's) and the GEMMs' instruction set (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(cpu_text::Isa isa) {
        if (static_cast<int>(isa) > static_cast<int>(cpu_text::best_isa()))
            throw std::runtime_error(std::string("vae encoder: this CPU has no ") + cpu_text::isa_name(isa));
        isa_ = isa;
    }

    // The bytes an encode allocates at most besides the weights (for tests).
    size_t work_bytes(int width, int height) const;

private:
    struct Op {
        enum Kind { conv_in, resnet, down, save, avg_add, attention, latent_out } kind;
        size_t in = 0, out = 0, frames = 1, factor = 1;
        encoder_ops::Norm norm1, norm2;
        encoder_ops::Conv conv1, conv2;
        encoder_ops::Linear shortcut, qkv, proj;
    };
    // An encode's buffer sizes (elements) for an H x W picture: x and h (fp32 activations), the saved block input,
    // the padded input (bf16) and the attention's.
    struct Plan {
        size_t x = 0, in = 0, saved = 0, keys = 0, scores = 0, attn = 0;
    };
    // An encode's threads and buffers (for its largest picture or tile).
    struct Work {
        encoder_ops::Pool pool;
        encoder_ops::Buffer<float> x, h, saved, scores, attn;
        encoder_ops::Buffer<uint16_t> in, keys, probs;
        Work(size_t threads, const Plan& p)
            : pool(threads), x(p.x), h(p.x), saved(p.saved), scores(p.scores), attn(p.attn), in(p.in), keys(p.keys),
              probs(p.scores) {}
    };

    Plan plan(size_t H, size_t W) const;
    // The latents of one picture (or tile) [H / scale][W / scale][out_], before the packing.
    void run(Work& work, const uint8_t* rgb, size_t ld, size_t H, size_t W, float* lat) const;

    size_t in_ = 3, scale_ = 8, patch_ = 2, latent_ = 0, out_ = 0, values_ = 0, groups_ = 32, tile_ = 0, overlap_ = 0;
    float eps_ = 1e-6f;
    bool reflect_ = false, dy_dx_c_ = false;
    float pixel_scale_[4] = {}, pixel_shift_[4] = {};
    std::vector<Op> ops_;
    const float *in_w_ = nullptr, *in_b_ = nullptr, *out_scale_ = nullptr, *out_shift_ = nullptr;
    size_t threads_ = 1;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
    cpu_text::WeightBlock weights_;                                           // the file, which the pointers point into
};

inline Encoder::Encoder(const ModelFiles& files, const nlohmann::json& bundle) {
    using namespace encoder_ops;
    const nlohmann::json& e = bundle.at("vae_encoder");
    if (e.value("kind", std::string()) != "conv_vae_encoder") throw std::runtime_error("vae encoder: unknown entry");
    in_ = e.at("in_channels").get<size_t>();
    scale_ = e.at("scale").get<size_t>();
    patch_ = e.at("patch").get<size_t>();
    latent_ = e.at("latent_channels").get<size_t>();
    values_ = e.at("values").get<size_t>();
    reflect_ = e.at("padding").get<std::string>() == "reflect";
    dy_dx_c_ = e.at("order").get<std::string>() == "dy_dx_c";
    const std::string norm = e.at("norm").at("kind").get<std::string>();
    if (norm == "group") {
        groups_ = e.at("norm").at("groups").get<size_t>();
        eps_ = e.at("norm").at("eps").get<float>();
    }
    if (e.contains("tile")) {
        tile_ = e.at("tile").at("size").get<size_t>();
        overlap_ = e.at("tile").at("min_overlap").get<size_t>();
    }
    const auto ps = e.at("pixel_scale").get<std::vector<float>>(), pt = e.at("pixel_shift").get<std::vector<float>>();
    if (in_ < 3 || in_ > 4 || ps.size() != in_ || pt.size() != in_ || values_ != latent_ * patch_ * patch_ ||
        (norm != "group" && norm != "rms") || (patch_ != 1 && patch_ != 2) ||
        (tile_ && (tile_ % scale_ || overlap_ % scale_ || overlap_ >= tile_)))
        throw std::runtime_error("vae encoder: unknown entry");
    for (size_t c = 0; c < in_; ++c) {
        pixel_scale_[c] = ps[c];
        pixel_shift_[c] = pt[c];
    }
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = cpu_text::best_isa();

    // Weights: the whole file in one read; tensors checked against their stored shape, type and layout
    cpu_text::FileWeights wf(files.path(e.at("file").get<std::string>()), e.at("tensors"),
                             "vae encoder: weight ", std::min<size_t>(8, threads_));
    const auto f32 = [&](const std::string& name, size_t n) {
        return static_cast<const float*>(wf.tensor(name, {n}, "plain", false));
    };
    const auto linear = [&](const std::string& name, size_t out, size_t in) {
        Linear L;
        L.w = static_cast<const uint16_t*>(wf.tensor(name + ".weight", {out, in}, "panel64", true));
        L.b = f32(name + ".bias", out);
        L.out = out;
        L.in = in;
        return L;
    };
    const auto conv = [&](const std::string& name, size_t out, size_t in) {
        if (out % 16 || in % 32) throw std::runtime_error("vae encoder: " + name + " cannot be run");
        return Conv{linear(name, out, 9 * in), in};
    };
    const auto norm_of = [&](const std::string& name, size_t C) {
        Norm n;
        n.kind = norm == "group" ? Norm::group : Norm::rms;
        n.w = f32(name + ".weight", C);
        if (n.kind == Norm::group) {
            if (C % groups_) throw std::runtime_error("vae encoder: " + name + " has channels outside its groups");
            n.b = f32(name + ".bias", C);
        }
        return n;
    };
    size_t C = 0;
    const nlohmann::json& ops = e.at("ops");
    for (size_t i = 0; i < ops.size(); ++i) {
        const nlohmann::json& j = ops[i];
        const std::string kind = j.at("op").get<std::string>(), p = "ops." + std::to_string(i) + ".";
        Op op{};
        if (kind == "conv_in") {
            if (i != 0 || j.at("in").get<size_t>() != in_) throw std::runtime_error("vae encoder: unknown entry");
            op.kind = Op::conv_in;
            op.in = in_;
            op.out = C = j.at("out").get<size_t>();
            in_w_ = static_cast<const float*>(wf.tensor("conv_in.weight", {9 * in_, C}, "taps_out", false));
            in_b_ = f32("conv_in.bias", C);
        } else if (kind == "resnet") {
            op.kind = Op::resnet;
            op.in = j.at("in").get<size_t>();
            op.out = j.at("out").get<size_t>();
            if (op.in != C) throw std::runtime_error("vae encoder: unknown entry");
            op.norm1 = norm_of(p + "norm1", op.in);
            op.conv1 = conv(p + "conv1", op.out, op.in);
            op.norm2 = norm_of(p + "norm2", op.out);
            op.conv2 = conv(p + "conv2", op.out, op.out);
            if (op.in != op.out) op.shortcut = linear(p + "shortcut", op.out, op.in);
            C = op.out;
        } else if (kind == "down") {
            op.kind = Op::down;
            op.in = op.out = j.at("channels").get<size_t>();
            if (op.in != C) throw std::runtime_error("vae encoder: unknown entry");
            op.conv1 = conv(p + "conv", C, C);
        } else if (kind == "save") {
            op.kind = Op::save;
            op.in = op.out = C;
        } else if (kind == "avg_add") {
            op.kind = Op::avg_add;
            op.in = j.at("in").get<size_t>();
            op.out = j.at("out").get<size_t>();
            op.frames = j.at("frames").get<size_t>();
            op.factor = j.at("factor").get<size_t>();
            if (op.out != C || op.in * op.frames * op.factor * op.factor % op.out)
                throw std::runtime_error("vae encoder: unknown entry");
        } else if (kind == "attention") {
            op.kind = Op::attention;
            op.in = op.out = j.at("channels").get<size_t>();
            if (op.in != C || C % GROUP) throw std::runtime_error("vae encoder: unknown entry");
            op.norm1 = norm_of(p + "norm", C);
            op.qkv = linear(p + "qkv", 3 * C, C);
            op.proj = linear(p + "out", C, C);
        } else if (kind == "out") {
            op.kind = Op::latent_out;
            op.in = j.at("in").get<size_t>();
            op.out = out_ = j.at("out").get<size_t>();
            if (op.in != C || j.at("latent").get<size_t>() != latent_ || out_ < latent_ || i + 1 != ops.size())
                throw std::runtime_error("vae encoder: unknown entry");
            op.norm1 = norm_of(p + "norm", C);
            op.conv1 = conv(p + "conv", out_, C);
        } else {
            throw std::runtime_error("vae encoder: unknown op " + kind);
        }
        ops_.push_back(op);
    }
    if (ops_.empty() || ops_[0].kind != Op::conv_in || ops_.back().kind != Op::latent_out)
        throw std::runtime_error("vae encoder: unknown entry");
    out_scale_ = f32("out_scale", values_);
    out_shift_ = f32("out_shift", values_);
    weights_ = wf.release();
}

inline Encoder::Plan Encoder::plan(size_t H, size_t W) const {
    using encoder_ops::GROUP;
    Plan p;
    size_t C = in_;
    for (const Op& op : ops_) {
        const size_t N = H * W;
        switch (op.kind) {
        case Op::conv_in:
            p.x = std::max(p.x, N * op.out);
            break;
        case Op::resnet:
            p.x = std::max(p.x, N * std::max(op.in, op.out));
            p.in = std::max(p.in, (H + 2) * (W + 2) * std::max(op.in, op.out));
            break;
        case Op::down:
            p.in = std::max(p.in, (H + 2) * (W + 2) * C);
            H /= 2;
            W /= 2;
            break;
        case Op::save:
            p.saved = std::max(p.saved, N * C);
            break;
        case Op::attention: {
            const size_t Np = (N + GROUP - 1) / GROUP * GROUP, qb = std::min(N, std::max<size_t>(64, (16u << 20) / Np));
            p.x = std::max(p.x, N * 3 * C);                                   // q | k | v, in h
            p.in = std::max(p.in, N * C);
            p.attn = std::max(p.attn, N * C);
            p.keys = std::max(p.keys, 2 * Np * C);
            p.scores = std::max(p.scores, qb * Np);
            break;
        }
        case Op::latent_out:
            p.in = std::max(p.in, (H + 2) * (W + 2) * C);
            p.x = std::max(p.x, N * op.out);
            break;
        default:
            break;
        }
        C = op.out;
    }
    return p;
}

inline size_t Encoder::work_bytes(int width, int height) const {
    size_t H = static_cast<size_t>(height), W = static_cast<size_t>(width);
    if (tile_) {
        H = std::min(H, tile_);
        W = std::min(W, tile_);
    }
    const Plan p = plan(H, W);
    const size_t pad = (H + 2) * (W + 2) * in_;
    return (2 * p.x + p.saved + p.scores + p.attn + pad) * sizeof(float) + (p.in + p.keys + p.scores) * sizeof(uint16_t);
}

inline void Encoder::run(Work& work, const uint8_t* rgb, size_t ld, size_t H, size_t W, float* lat) const {
    using namespace encoder_ops;
    Pool& pool = work.pool;
    float* x = work.x.get();
    float* h = work.h.get();
    float* sb = work.saved.get();
    uint16_t* a = work.in.get();
    size_t C = in_, sH = 0, sW = 0;

    for (const Op& op : ops_) {
        const size_t N = H * W;
        switch (op.kind) {
        case Op::conv_in: {
            // The picture normalized as the pipeline does (u8 scale + shift; alpha 255), padded, fp32
            std::vector<float> px((H + 2) * (W + 2) * in_);
            pool.run(H, [&](size_t y) {
                for (size_t i = 0; i < W; ++i) {
                    const uint8_t* s = rgb + (y * ld + i) * 3;
                    float* d = px.data() + ((y + 1) * (W + 2) + i + 1) * in_;
                    for (size_t c = 0; c < in_; ++c)
                        d[c] = static_cast<float>(c < 3 ? s[c] : 255) * pixel_scale_[c] + pixel_shift_[c];
                }
            });
            fill_borders(pool, px.data(), H, W, in_, reflect_);
            conv3x3_f32(pool, isa_, px.data(), H, W, in_, in_w_, in_b_, op.out, x);
            break;
        }
        case Op::resnet:
            if (op.in != op.out) {
                // h = shortcut(x), then x = conv1(...) (x's channels are read before), h += conv2(...)
                to_input(pool, isa_, x, H, W, op.in, Norm{}, groups_, eps_, false, false, false, a);
                cpu_text::gemm(pool, isa_, N, {Gemm{a, op.in, &op.shortcut, h, op.out, false}});
                to_input(pool, isa_, x, H, W, op.in, op.norm1, groups_, eps_, true, true, reflect_, a);
                conv3x3(pool, isa_, op.conv1, a, H, W, 1, x, false);
                to_input(pool, isa_, x, H, W, op.out, op.norm2, groups_, eps_, true, true, reflect_, a);
                conv3x3(pool, isa_, op.conv2, a, H, W, 1, h, true);
                std::swap(x, h);
            } else {
                to_input(pool, isa_, x, H, W, op.in, op.norm1, groups_, eps_, true, true, reflect_, a);
                conv3x3(pool, isa_, op.conv1, a, H, W, 1, h, false);
                to_input(pool, isa_, h, H, W, op.out, op.norm2, groups_, eps_, true, true, reflect_, a);
                conv3x3(pool, isa_, op.conv2, a, H, W, 1, x, true);
            }
            break;
        case Op::down:
            to_input(pool, isa_, x, H, W, C, Norm{}, groups_, eps_, false, true, reflect_, a);
            conv3x3(pool, isa_, op.conv1, a, H, W, 2, h, false);
            std::swap(x, h);
            H /= 2;
            W /= 2;
            break;
        case Op::save:
            std::memcpy(sb, x, N * C * sizeof(float));
            sH = H;
            sW = W;
            break;
        case Op::avg_add: {
            // QwenImage21AvgDown3D: channel o averages values o g .. o g + g - 1 of the block input's (c, frame,
            // dy, dx) order, the frames a zero one in front of the picture (frames 2) or the picture alone
            const size_t f = op.factor, F = op.frames * f * f, g = op.in * F / op.out;
            if (sH != H * f || sW != W * f) throw std::runtime_error("vae encoder: avg_add after another size");
            const float inv = 1.f / static_cast<float>(g);
            pool.run(H, [&](size_t y) {
                for (size_t i = 0; i < W; ++i) {
                    float* d = x + (y * W + i) * op.out;
                    for (size_t o = 0; o < op.out; ++o) {
                        float s = 0;
                        for (size_t k = o * g; k < (o + 1) * g; ++k) {
                            const size_t c = k / F, r = k % F, t = r / (f * f), dy = r / f % f, dx = r % f;
                            if (t + 1 == op.frames) s += sb[((y * f + dy) * sW + i * f + dx) * op.in + c];
                        }
                        d[o] += s * inv;
                    }
                }
            });
            break;
        }
        case Op::attention: {
            // q | k | v = qkv(norm(x)) into h (q carries 1 / sqrt(C)); keys and values packed as Linears; per block
            // of queries the scores, softmax (fp32), P bf16, P V; then x += out(o)
            const size_t Np = (N + GROUP - 1) / GROUP * GROUP, qb = std::min(N, std::max<size_t>(64, (16u << 20) / Np));
            to_input(pool, isa_, x, H, W, C, op.norm1, groups_, eps_, false, false, false, a);
            cpu_text::gemm(pool, isa_, N, {Gemm{a, C, &op.qkv, h, 3 * C, false}});
            uint16_t* kv = work.keys.get();
            uint16_t* pb = work.probs.get();
            float* sc = work.scores.get();
            float* ob = work.attn.get();
            const float* qkv = h;
            pack_linear(pool, Np, C, [&](size_t j, size_t i) {
                return j < N ? cpu_text::to_bf16(qkv[j * 3 * C + C + i]) : uint16_t(0);
            }, kv);
            pack_linear(pool, C, Np, [&](size_t c, size_t j) {
                return j < N ? cpu_text::to_bf16(qkv[j * 3 * C + 2 * C + c]) : uint16_t(0);
            }, kv + Np * C);
            Linear K{kv, nullptr, Np, C}, V{kv + Np * C, nullptr, C, Np};
            pool.run(N, [&](size_t i) { cpu_text::bf16_row(isa_, qkv + i * 3 * C, nullptr, 1.f, a + i * C, C); });

            for (size_t r0 = 0; r0 < N; r0 += qb) {
                const size_t m = std::min(qb, N - r0);
                cpu_text::gemm(pool, isa_, m, {Gemm{a + r0 * C, C, &K, sc, Np, false}});
                pool.run(m, [&](size_t i) { softmax_row(isa_, sc + i * Np, N, Np, pb + i * Np); });
                cpu_text::gemm(pool, isa_, m, {Gemm{pb, Np, &V, ob + r0 * C, C, false}});
            }
            pool.run(N, [&](size_t i) { cpu_text::bf16_row(isa_, ob + i * C, nullptr, 1.f, a + i * C, C); });
            cpu_text::gemm(pool, isa_, N, {Gemm{a, C, &op.proj, x, C, true}});
            break;
        }
        case Op::latent_out:
            to_input(pool, isa_, x, H, W, C, op.norm1, groups_, eps_, true, true, reflect_, a);
            conv3x3(pool, isa_, op.conv1, a, H, W, 1, lat, false);
            break;
        }
        C = op.out;
    }
}

inline std::vector<float> Encoder::mask(const uint8_t* mask, int width, int height) const {
    const size_t W = static_cast<size_t>(width), H = static_cast<size_t>(height), px = scale_ * patch_, p = patch_;
    if (width <= 0 || height <= 0 || W % px || H % px)
        throw std::runtime_error("vae encoder: the mask is not a multiple of " + std::to_string(px) + " pixels");
    const size_t gw = W / px;
    std::vector<float> out(H / px * gw * values_);
    for (size_t y = 0; y < H / scale_; ++y)
        for (size_t x = 0; x < W / scale_; ++x) {
            unsigned sum = 0;
            for (size_t j = 0; j < scale_; ++j)
                for (size_t i = 0; i < scale_; ++i) sum += mask[(y * scale_ + j) * W + x * scale_ + i];
            const float part = static_cast<float>(sum) / static_cast<float>(255 * scale_ * scale_);
            // the latent pixel's values in its token: k = c p^2 + dy p + dx, or (dy p + dx) z + c
            float* token = out.data() + ((y / p) * gw + x / p) * values_;
            const size_t at = (y % p) * p + x % p;
            for (size_t ch = 0; ch < latent_; ++ch) token[dy_dx_c_ ? at * latent_ + ch : ch * p * p + at] = part;
        }
    return out;
}

inline std::vector<float> Encoder::encode(const uint8_t* rgb, int width, int height, int patch) const {
    const size_t q = patch > 0 ? static_cast<size_t>(patch) : patch_;
    if (q % patch_) throw std::runtime_error("vae encoder: a patch of " + std::to_string(q) + " is not a multiple of " +
                                             std::to_string(patch_));
    const size_t W = static_cast<size_t>(width), H = static_cast<size_t>(height), px = scale_ * q;
    if (width <= 0 || height <= 0 || W % px || H % px)
        throw std::runtime_error("vae encoder: the picture is not a multiple of " + std::to_string(px) + " pixels");
    const size_t h = H / scale_, w = W / scale_;
    std::vector<float> lat(h * w * out_);
    if (!tile_ || (H <= tile_ && W <= tile_)) {
        Work work(threads_, plan(H, W));
        run(work, rgb, W, H, W, lat.data());
    } else {
        // AutoencoderKLMiniMaxH3Image._split_tiles: as few tiles of tile_ as cover the side with overlaps of at least
        // overlap_, the rest spread over the overlaps a latent at a time (round robin); in latents
        const auto split = [&](size_t n, std::vector<size_t>& at, std::vector<size_t>& len, std::vector<size_t>& ov) {
            if (tile_ >= n) {
                at = {0};
                len = {n / scale_};
                return;
            }
            size_t k = (n + tile_ - 1) / tile_;
            while (tile_ * k < overlap_ * (k - 1) + n) ++k;
            ov.assign(k - 1, overlap_);
            const size_t rest = tile_ * k - overlap_ * (k - 1) - n;
            for (size_t i = 0; i < rest / scale_; ++i) ov[i % (k - 1)] += scale_;
            at = {0};
            for (size_t i = 0; i + 1 < k; ++i) at.push_back(at.back() + tile_ - ov[i]);
            len.assign(k, tile_ / scale_);
            for (size_t& a : at) a /= scale_;
            for (size_t& o : ov) o /= scale_;
        };
        std::vector<size_t> ya, yl, yo, xa, xl, xo;
        split(H, ya, yl, yo);
        split(W, xa, xl, xo);
        // The tiles' latents (rows of tiles), then _stitch_tiles: a tile blends its top with the tile above and its
        // left with the tile to its left (both as encoded), linear weights (1 - p / e, p / e), then loses the
        // overlaps it shares with the tiles below and right
        Work work(threads_, plan(std::min(H, tile_), std::min(W, tile_)));
        std::vector<std::vector<float>> tiles(ya.size() * xa.size());
        for (size_t i = 0; i < ya.size(); ++i)
            for (size_t j = 0; j < xa.size(); ++j) {
                std::vector<float>& t = tiles[i * xa.size() + j];
                t.resize(yl[i] * xl[j] * out_);
                run(work, rgb + (ya[i] * W + xa[j]) * scale_ * 3, W, yl[i] * scale_, xl[j] * scale_, t.data());
            }
        for (size_t i = 0; i < ya.size(); ++i)
            for (size_t j = 0; j < xa.size(); ++j) {
                const size_t th = yl[i], tw = xl[j];
                std::vector<float> t = tiles[i * xa.size() + j];
                if (i > 0) {
                    const std::vector<float>& u = tiles[(i - 1) * xa.size() + j];
                    const size_t e = std::min({yl[i - 1], th, yo[i - 1]});
                    for (size_t r = 0; r < e; ++r) {
                        const float wb = static_cast<float>(r) / static_cast<float>(e), wa = 1.f - wb;
                        for (size_t q = 0; q < tw * out_; ++q)
                            t[r * tw * out_ + q] = u[(yl[i - 1] - e + r) * tw * out_ + q] * wa + t[r * tw * out_ + q] * wb;
                    }
                }
                if (j > 0) {
                    const std::vector<float>& u = tiles[i * xa.size() + j - 1];
                    const size_t uw = xl[j - 1], e = std::min({uw, tw, xo[j - 1]});
                    for (size_t r = 0; r < th; ++r)
                        for (size_t s = 0; s < e; ++s) {
                            const float wb = static_cast<float>(s) / static_cast<float>(e), wa = 1.f - wb;
                            for (size_t c = 0; c < out_; ++c)
                                t[(r * tw + s) * out_ + c] = u[(r * uw + uw - e + s) * out_ + c] * wa + t[(r * tw + s) * out_ + c] * wb;
                        }
                }
                const size_t kh = i + 1 < ya.size() ? th - yo[i] : th, kw = j + 1 < xa.size() ? tw - xo[j] : tw;
                for (size_t r = 0; r < kh; ++r)
                    std::memcpy(lat.data() + ((ya[i] + r) * w + xa[j]) * out_, t.data() + r * tw * out_, kw * out_ * sizeof(float));
            }
    }

    // The packing (patch q) and the pipeline's normalisation (by the latent pixel's slot in the entry's patch p)
    const size_t p = patch_, th = h / q, tw = w / q, z = latent_, n = z * q * q;
    std::vector<float> v(th * tw * n);
    for (size_t ty = 0; ty < th; ++ty)
        for (size_t tx = 0; tx < tw; ++tx) {
            float* d = v.data() + (ty * tw + tx) * n;
            for (size_t k = 0; k < n; ++k) {
                const size_t c = dy_dx_c_ ? k % z : k / (q * q), sub = dy_dx_c_ ? k / z : k % (q * q);
                const size_t dy = sub / q, dx = sub % q, slot = (dy % p) * p + dx % p;
                const size_t s = dy_dx_c_ ? slot * z + c : c * p * p + slot;
                const float u = lat[((ty * q + dy) * w + tx * q + dx) * out_ + c];
                d[k] = u * out_scale_[s] + out_shift_[s];
            }
        }
    return v;
}

}  // namespace open_diffusion::vae

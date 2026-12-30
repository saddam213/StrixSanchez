// Qwen-Image 2.1's reference pictures through Qwen3-VL-8B's vision tower, on the CPU: the rows its text encoder reads
// in place of a picture's <|image_pad|> tokens (the merger's) and the three it adds after its first three layers (the
// deepstack mergers'), for an edit. The weights are the mmproj GGUF llama.cpp's converter writes, which the
// stable-diffusion.cpp entry of the model downloads (Qwen/Qwen3-VL-8B-Instruct-GGUF's mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf):
// its tensors are Qwen-Image 2.1's text_encoder visual.* exactly, Q8_0 of the Linears (every block equal to a Q8_0 of
// the checkpoint's bf16), fc2 of the blocks F16, the rest F32. transformers 5.27 models/qwen3_vl/modeling_qwen3_vl.py,
// Qwen3VLVisionModel, and the processor (Qwen2VLImageProcessor) are the reference:
//
//   The picture (sides multiples of 32, 65536 to 16777216 pixels, so the processor keeps its size) as the processor
//     gives it: (x / 255 - 0.5) / 0.5 per channel, patches of 16 x 16 px in 2 x 2 merge blocks (block row, block
//     column, row, column), a patch [channel 3][time 2: the picture twice][16][16] = 1536 values.
//   patch_embed (the Conv3d as a Linear 1536 -> 1152 with a bias; the GGUF holds its two time slices apart) plus the
//     learned positions: the 48 x 48 table resampled to the patch grid (bilinear, align_corners, the edges clamped),
//     the four taps' sum rounded to bf16.
//   27 blocks: x += proj(attention(rope(qkv(LN1(x))))), x += fc2(gelu_tanh(fc1(LN2(x)))); LayerNorm eps 1e-6 with a
//     weight and a bias, 16 heads of 72, every patch sees every patch of its picture, rotate-half RoPE over the 72
//     dims (theta 1e4, 18 frequencies; dims 0-17 turn by the patch's row, 18-35 by its column, 36-71 are their pairs).
//   After blocks 8, 16 and 24 a deepstack merger: a merge block's four patches as one row of 4608, LayerNorm(4608),
//     fc1 (4608), exact GELU, fc2 (4096).
//   The merger: LayerNorm(1152) per patch, a merge block as one row, fc1, exact GELU, fc2 -> [V, 4096], V = patches / 4.
//
// Activations are fp32 and every Linear's input is rounded to bf16 (cpu_text.hpp's GEMM, as the bf16 model's are); the
// weights are bf16 (the GGUF's values, dequantized, rounded). The attention's products run on the same GEMM: S = q k^T
// in fp32, P = softmax(S / sqrt(72)) rounded to bf16, then P v. The weights take about 1.2 GB; the GGUF is closed once
// they are read.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cpu_text.hpp"
#include "gguf.hpp"

namespace open_diffusion::qwen21 {

class VisionEncoder {
public:
    static constexpr size_t kPatch = 16, kMerge = 2, kDim = 1152, kHeads = 16, kHeadDim = 72, kFfn = 4304, kBlocks = 27,
                            kOut = 4096, kPatchValues = 3 * 2 * kPatch * kPatch, kTable = 48;
    static constexpr std::array<size_t, 3> kDeepstack = {8, 16, 24};

    // A picture's rows: grid_h x grid_w patches, tokens = patches / 4; embeds [tokens, 4096] (the merger's) and deep[k]
    // [tokens, 4096] (deepstack merger k's), float32 row-major, tokens in the merge blocks' row-major order.
    struct Result {
        size_t grid_h = 0, grid_w = 0, tokens = 0;
        std::vector<float> embeds;
        std::array<std::vector<float>, 3> deep;
    };

    // Reads and checks the mmproj GGUF (a Qwen3-VL merger of this shape), then closes it.
    explicit VisionEncoder(const std::filesystem::path& gguf_file);

    // RGB bytes (width x height x 3, row-major; a picture with alpha composited over white first, as the pipeline gives
    // the vision encoder) of a picture whose sides are multiples of 32, 65536 to 16777216 pixels.
    Result encode(const uint8_t* rgb, int width, int height) const;
    // The processor's patches [grid_h * grid_w, 1536] (patches()'s layout), for tests.
    Result encode_patches(const float* patches, size_t grid_h, size_t grid_w) const;
    // The processor's pixel_values of a picture, as encode() makes them.
    static std::vector<float> patches(const uint8_t* rgb, int width, int height);
    // Why a picture of this size is not taken ("" when it is).
    static std::string size_problem(int width, int height);

    // Threads of an encode (default: the machine's) and the GEMM's instruction set (default: the best the CPU has).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(cpu_text::Isa isa) {
        if (static_cast<int>(isa) > static_cast<int>(cpu_text::best_isa()))
            throw std::runtime_error(std::string("qwen21 vision: this CPU has no ") + cpu_text::isa_name(isa));
        isa_ = isa;
    }

private:
    // A Linear as cpu_text's packed bf16 (panel64), its outputs padded to a multiple of 16, the bias fp32 (or none).
    struct Lin {
        cpu_text::avector<uint16_t> w;
        std::vector<float> b;
        cpu_text::Linear L;
        void set(const float* f, size_t out, size_t in, const float* bias);
    };
    struct Norm {
        std::vector<float> w, b;
    };
    struct Block {
        Norm ln1, ln2;
        Lin qkv, proj, fc1, fc2;
    };
    struct Merger {
        Norm norm;
        Lin fc1, fc2;
    };

    void attention(cpu_text::Pool& pool, const float* qkv, size_t n, const size_t* row, const size_t* col,
                   float* out) const;
    void merge(cpu_text::Pool& pool, const Merger& m, const float* x, size_t n, bool post_norm, float* out) const;

    Lin patch_embed_;
    std::vector<float> table_;                                                 // [48 * 48, 1152]
    std::vector<Block> blocks_;
    Merger merger_;
    std::array<Merger, 3> deep_;
    std::array<float, kHeadDim / 4> inv_freq_{};
    size_t threads_ = 1;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
};

// ------------------------------------------------------------------------------------------------ helpers

namespace vision_detail {

// LayerNorm of a row of n values (mean and variance in double), times w plus b, into y as bf16.
inline void layer_norm_bf16(const float* x, size_t n, const float* w, const float* b, float eps, uint16_t* y) {
    double s = 0, q = 0;
    for (size_t i = 0; i < n; ++i) s += x[i];
    const double mean = s / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) q += (x[i] - mean) * (x[i] - mean);
    const float rstd = static_cast<float>(1.0 / std::sqrt(q / static_cast<double>(n) + static_cast<double>(eps)));
    const float m = static_cast<float>(mean);
    for (size_t i = 0; i < n; ++i) y[i] = cpu_text::to_bf16((x[i] - m) * rstd * w[i] + b[i]);
}

inline float gelu_erf(float x) { return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f)); }

#if CPU_TEXT_X86
// gelu_tanh_bf16's 16 values at a time (cpu_text's exp); returns how many it did.
CPU_TEXT_AVX2 inline size_t gelu_tanh_avx2(const float* x, size_t n, uint16_t* y) {
    const __m256 k = _mm256_set1_ps(-1.5957691216057308f), c = _mm256_set1_ps(0.044715f), one = _mm256_set1_ps(1.f);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 r[2];
        for (int h = 0; h < 2; ++h) {
            const __m256 v = _mm256_loadu_ps(x + i + 8 * h);
            const __m256 z = _mm256_mul_ps(k, _mm256_fmadd_ps(_mm256_mul_ps(c, v), _mm256_mul_ps(v, v), v));
            r[h] = _mm256_div_ps(v, _mm256_add_ps(one, cpu_text::exp_avx2(z)));
        }
        const __m256i p = _mm256_packus_epi32(cpu_text::round_bf16_avx2(r[0]), cpu_text::round_bf16_avx2(r[1]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_permute4x64_epi64(p, 0xD8));
    }
    return i;
}

// y[j] = bf16(exp(s[j] scale - m) / sum) for j < n (the softmax of a row of scores whose max is m / scale), zeros to
// padded; the sum in fp32 lanes, then double.
CPU_TEXT_AVX2 inline void softmax_avx2(const float* s, size_t n, size_t padded, float scale, uint16_t* y, float* tmp) {
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < n; ++j) mx = std::max(mx, s[j]);
    const __m256 sc = _mm256_set1_ps(scale), sub = _mm256_set1_ps(mx * scale);
    __m256 acc = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256 e = cpu_text::exp_avx2(_mm256_fmsub_ps(_mm256_loadu_ps(s + j), sc, sub));
        _mm256_storeu_ps(tmp + j, e);
        acc = _mm256_add_ps(acc, e);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    double sum = 0;
    for (float l : lanes) sum += l;
    for (; j < n; ++j) {
        tmp[j] = std::exp(s[j] * scale - mx * scale);
        sum += tmp[j];
    }
    cpu_text::bf16_avx2(tmp, nullptr, static_cast<float>(1.0 / sum), y, n);
    for (size_t t = n; t < padded; ++t) y[t] = 0;
}
#endif

// gelu_pytorch_tanh: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) = x sigmoid(2 sqrt(2 / pi) (x + 0.044715 x^3)),
// into y as bf16.
inline void gelu_tanh_bf16(cpu_text::Isa isa, const float* x, size_t n, uint16_t* y) {
    constexpr float k = 1.5957691216057308f;                                  // 2 sqrt(2 / pi)
    size_t i = 0;
#if CPU_TEXT_X86
    if (isa != cpu_text::Isa::scalar) i = gelu_tanh_avx2(x, n, y);
#endif
    for (; i < n; ++i) {
        const float v = x[i];
        y[i] = cpu_text::to_bf16(v / (1.f + std::exp(-k * (v + 0.044715f * v * v * v))));
    }
}

inline void softmax_scalar(const float* s, size_t n, size_t padded, float scale, uint16_t* y, float* tmp) {
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < n; ++j) mx = std::max(mx, s[j]);
    double sum = 0;
    for (size_t j = 0; j < n; ++j) {
        tmp[j] = std::exp(s[j] * scale - mx * scale);
        sum += tmp[j];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (size_t j = 0; j < n; ++j) y[j] = cpu_text::to_bf16(tmp[j] * inv);
    for (size_t t = n; t < padded; ++t) y[t] = 0;
}

// The patch at merge-block order index p of a grid gw patches wide: its row and column.
inline void patch_place(size_t p, size_t gw, size_t* row, size_t* col) {
    const size_t block = p / 4, in = p % 4, bw = gw / 2;
    *row = block / bw * 2 + in / 2;
    *col = block % bw * 2 + in % 2;
}

// Packs W [out, in] (rows of `in` floats at f, row stride ldf) into panel64 groups at dst (out a multiple of 16).
inline void pack_panel64(const float* f, size_t ldf, size_t out, size_t rows, size_t in, uint16_t* dst) {
    for (size_t o0 = 0; o0 < out; o0 += 64) {
        const size_t width = std::min<size_t>(64, out - o0);
        uint16_t* grp = dst + o0 * in;
        for (size_t o = 0; o < width; ++o) {
            const float* src = o0 + o < rows ? f + (o0 + o) * ldf : nullptr;
            for (size_t i = 0; i < in; ++i)
                grp[(i / 2) * width * 2 + o * 2 + i % 2] = src ? cpu_text::to_bf16(src[i]) : 0;
        }
    }
}

}  // namespace vision_detail

inline void VisionEncoder::Lin::set(const float* f, size_t out, size_t in, const float* bias) {
    const size_t padded = (out + 15) / 16 * 16;
    w.assign(padded * in, 0);
    vision_detail::pack_panel64(f, in, padded, out, in, w.data());
    b.clear();
    if (bias) {
        b.assign(padded, 0.f);
        std::copy(bias, bias + out, b.begin());
    }
    L.w = w.data();
    L.b = b.empty() ? nullptr : b.data();
    L.out = padded;
    L.in = in;
}

// ------------------------------------------------------------------------------------------------ load

inline VisionEncoder::VisionEncoder(const std::filesystem::path& gguf_file) {
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = cpu_text::best_isa();
    gguf::File g(gguf_file);
    const auto need = [&](const char* key, int64_t value) {
        if (!g.has(key) || g.integer(key) != value)
            throw std::runtime_error("qwen21 vision: " + gguf_file.filename().string() +
                                     " is not Qwen3-VL-8B's vision tower (" + key + ")");
    };
    if (g.string_or("clip.projector_type", "") != "qwen3vl_merger")
        throw std::runtime_error("qwen21 vision: " + gguf_file.filename().string() + " is not a Qwen3-VL mmproj");
    need("clip.vision.embedding_length", kDim);
    need("clip.vision.block_count", kBlocks);
    need("clip.vision.attention.head_count", kHeads);
    need("clip.vision.feed_forward_length", kFfn);
    need("clip.vision.patch_size", kPatch);
    need("clip.vision.spatial_merge_size", kMerge);
    need("clip.vision.projection_dim", kOut);

    // A tensor's floats, its shape checked (PyTorch order)
    const auto read = [&](const std::string& name, std::vector<int64_t> shape) {
        const gguf::Tensor& t = g.tensor(name);
        if (t.shape != shape) throw std::runtime_error("qwen21 vision: " + name + " has another shape");
        return g.floats(name);
    };
    const auto norm = [&](const std::string& p, size_t n) {
        return Norm{read(p + ".weight", {static_cast<int64_t>(n)}), read(p + ".bias", {static_cast<int64_t>(n)})};
    };
    const auto lin = [&](Lin& L, const std::string& p, size_t out, size_t in) {
        const std::vector<float> w = read(p + ".weight", {static_cast<int64_t>(out), static_cast<int64_t>(in)});
        const std::vector<float> b = read(p + ".bias", {static_cast<int64_t>(out)});
        L.set(w.data(), out, in, b.data());
    };

    // The patch embedding: the two time slices as one Linear over [channel][time][16][16]
    {
        const int64_t D = kDim, P = kPatch;
        const std::vector<float> t0 = read("v.patch_embd.weight", {D, 3, P, P});
        const std::vector<float> t1 = read("v.patch_embd.weight.1", {D, 3, P, P});
        std::vector<float> w(kDim * kPatchValues);
        const size_t plane = kPatch * kPatch;
        for (size_t o = 0; o < kDim; ++o)
            for (size_t c = 0; c < 3; ++c)
                for (size_t t = 0; t < 2; ++t)
                    std::copy_n((t ? t1 : t0).data() + (o * 3 + c) * plane, plane,
                                w.data() + o * kPatchValues + (c * 2 + t) * plane);
        const std::vector<float> b = read("v.patch_embd.bias", {D});
        patch_embed_.set(w.data(), kDim, kPatchValues, b.data());
    }
    table_ = read("v.position_embd.weight", {static_cast<int64_t>(kTable * kTable), static_cast<int64_t>(kDim)});
    for (float& v : table_) v = cpu_text::bf16_to_f32(cpu_text::to_bf16(v));   // the checkpoint's bf16 table

    // The blocks and the mergers, a tensor group per thread
    blocks_.resize(kBlocks);
    {
        cpu_text::Pool pool(std::min<size_t>(threads_, 16));
        pool.run(kBlocks + 4, [&](size_t i) {
            if (i < kBlocks) {
                Block& b = blocks_[i];
                const std::string p = "v.blk." + std::to_string(i) + ".";
                b.ln1 = norm(p + "ln1", kDim);
                b.ln2 = norm(p + "ln2", kDim);
                lin(b.qkv, p + "attn_qkv", 3 * kDim, kDim);
                lin(b.proj, p + "attn_out", kDim, kDim);
                lin(b.fc1, p + "ffn_up", kFfn, kDim);
                lin(b.fc2, p + "ffn_down", kDim, kFfn);
                return;
            }
            const size_t k = i - kBlocks;
            Merger& m = k < 3 ? deep_[k] : merger_;
            const std::string p = k < 3 ? "v.deepstack." + std::to_string(kDeepstack[k]) + "." : std::string();
            const size_t wide = kDim * kMerge * kMerge;
            m.norm = k < 3 ? norm(p + "norm", wide) : norm("v.post_ln", kDim);
            lin(m.fc1, k < 3 ? p + "fc1" : "mm.0", wide, wide);
            lin(m.fc2, k < 3 ? p + "fc2" : "mm.2", kOut, wide);
        });
    }

    // RoPE frequencies: 1 / 1e4^(2i / 36), float32 as the model computes them
    for (size_t i = 0; i < inv_freq_.size(); ++i)
        inv_freq_[i] = 1.f / std::pow(10000.f, static_cast<float>(2 * i) / static_cast<float>(kHeadDim / 2));
}

// ------------------------------------------------------------------------------------------------ the picture

inline std::string VisionEncoder::size_problem(int width, int height) {
    const int64_t px = static_cast<int64_t>(width) * height;
    if (width <= 0 || height <= 0 || width % 32 || height % 32)
        return "a reference's sides must be multiples of 32 px for the vision encoder";
    if (px < 65536 || px > 16777216) return "a reference must have 65536 to 16777216 pixels for the vision encoder";
    return "";
}

inline std::vector<float> VisionEncoder::patches(const uint8_t* rgb, int width, int height) {
    const std::string problem = size_problem(width, height);
    if (!problem.empty()) throw std::runtime_error("qwen21 vision: " + problem);
    const size_t gh = static_cast<size_t>(height) / kPatch, gw = static_cast<size_t>(width) / kPatch, n = gh * gw;
    std::vector<float> out(n * kPatchValues);
    // (x / 255 - 0.5) / 0.5 in float32, as the processor's rescale and normalize
    float lut[256];
    for (int v = 0; v < 256; ++v) lut[v] = (static_cast<float>(v) * 0.00392156862745098f - 0.5f) / 0.5f;
    for (size_t p = 0; p < n; ++p) {
        size_t row, col;
        vision_detail::patch_place(p, gw, &row, &col);
        float* dst = out.data() + p * kPatchValues;
        for (size_t c = 0; c < 3; ++c)
            for (size_t y = 0; y < kPatch; ++y) {
                const uint8_t* src = rgb + ((row * kPatch + y) * static_cast<size_t>(width) + col * kPatch) * 3 + c;
                float* d0 = dst + (c * 2) * kPatch * kPatch + y * kPatch;
                for (size_t x = 0; x < kPatch; ++x) d0[x] = d0[x + kPatch * kPatch] = lut[src[x * 3]];
            }
    }
    return out;
}

inline VisionEncoder::Result VisionEncoder::encode(const uint8_t* rgb, int width, int height) const {
    const std::vector<float> p = patches(rgb, width, height);
    return encode_patches(p.data(), static_cast<size_t>(height) / kPatch, static_cast<size_t>(width) / kPatch);
}

// ------------------------------------------------------------------------------------------------ attention

// out [n, 1152] = softmax(q k^T / sqrt(72)) v per head, q and k turned by RoPE; qkv [n, 3456] float32.
inline void VisionEncoder::attention(cpu_text::Pool& pool, const float* qkv, size_t n, const size_t* row,
                                     const size_t* col, float* out) const {
    using namespace cpu_text;
    const size_t D = kDim, HD = kHeadDim, half = HD / 2, nf = inv_freq_.size();
    const size_t npad = (n + 15) / 16 * 16, vout = (HD + 15) / 16 * 16;
    // RoPE: q and k turned, as bf16 (q the GEMM's input, k packed as its weight)
    avector<uint16_t> q(n * D), k(n * D);
    pool.run(n, [&](size_t t) {
        float cs[kHeadDim / 2], sn[kHeadDim / 2];
        for (size_t i = 0; i < half; ++i) {
            const float a = static_cast<float>(i < nf ? row[t] : col[t]) * inv_freq_[i % nf];
            cs[i] = std::cos(a);
            sn[i] = std::sin(a);
        }
        for (size_t part = 0; part < 2; ++part) {
            const float* src = qkv + t * 3 * D + part * D;
            uint16_t* dst = (part ? k.data() : q.data()) + t * D;
            for (size_t h = 0; h < kHeads; ++h)
                for (size_t i = 0; i < half; ++i) {
                    const float a = src[h * HD + i], b = src[h * HD + i + half];
                    dst[h * HD + i] = to_bf16(a * cs[i] - b * sn[i]);
                    dst[h * HD + i + half] = to_bf16(b * cs[i] + a * sn[i]);
                }
        }
    });
    // Heads a group at a time: S = q k^T [n, npad], P = softmax, O = P v
    const size_t group = 4;
    const float scale = 1.f / std::sqrt(static_cast<float>(HD));
    std::vector<avector<uint16_t>> kw(group), vw(group), p(group);
    std::vector<avector<float>> s(group), o(group);
    std::vector<Linear> kl(group), vl(group);
    for (size_t h0 = 0; h0 < kHeads; h0 += group) {
        const size_t g = std::min(group, kHeads - h0);
        // Pack k [n, 72] as a Linear of npad outputs over 72 inputs, v^T [72, n] as one of 80 outputs over npad
        pool.run(g * 2, [&](size_t job) {
            const size_t i = job / 2, h = h0 + i;
            if (job % 2 == 0) {
                kw[i].assign(npad * HD, 0);
                for (size_t o0 = 0; o0 < npad; o0 += 64) {
                    const size_t width = std::min<size_t>(64, npad - o0);
                    uint16_t* grp = kw[i].data() + o0 * HD;
                    for (size_t r = 0; r < width && o0 + r < n; ++r) {
                        const uint16_t* src = k.data() + (o0 + r) * D + h * HD;
                        for (size_t d = 0; d < HD; ++d) grp[(d / 2) * width * 2 + r * 2 + d % 2] = src[d];
                    }
                }
                kl[i] = Linear{kw[i].data(), nullptr, npad, HD};
            } else {
                vw[i].assign(vout * npad, 0);
                for (size_t o0 = 0; o0 < vout; o0 += 64) {
                    const size_t width = std::min<size_t>(64, vout - o0);
                    uint16_t* grp = vw[i].data() + o0 * npad;
                    for (size_t j = 0; j < n; ++j) {
                        const float* src = qkv + j * 3 * D + 2 * D + h * HD + o0;
                        for (size_t r = 0; r < width && o0 + r < HD; ++r)
                            grp[(j / 2) * width * 2 + r * 2 + j % 2] = to_bf16(src[r]);
                    }
                }
                vl[i] = Linear{vw[i].data(), nullptr, vout, npad};
            }
        });
        std::vector<Gemm> scores, values;
        for (size_t i = 0; i < g; ++i) {
            s[i].resize(n * npad);
            p[i].resize(n * npad);
            o[i].resize(n * vout);
            scores.push_back({q.data() + (h0 + i) * HD, D, &kl[i], s[i].data(), npad, false});
            values.push_back({p[i].data(), npad, &vl[i], o[i].data(), vout, false});
        }
        gemm(pool, isa_, n, scores);
        pool.run(g * n, [&](size_t job) {
            const size_t i = job / n, t = job % n;
            thread_local std::vector<float> tmp;
            tmp.resize(n);
#if CPU_TEXT_X86
            if (isa_ != Isa::scalar) {
                vision_detail::softmax_avx2(s[i].data() + t * npad, n, npad, scale, p[i].data() + t * npad, tmp.data());
                return;
            }
#endif
            vision_detail::softmax_scalar(s[i].data() + t * npad, n, npad, scale, p[i].data() + t * npad, tmp.data());
        });
        gemm(pool, isa_, n, values);
        pool.run(n, [&](size_t t) {
            for (size_t i = 0; i < g; ++i) std::copy_n(o[i].data() + t * vout, HD, out + t * D + (h0 + i) * HD);
        });
    }
}

// ------------------------------------------------------------------------------------------------ the tower

// A merger over x [n, 1152]: post_norm (the deepstack's) norms the merge block's row of 4608, else each patch's 1152.
inline void VisionEncoder::merge(cpu_text::Pool& pool, const Merger& m, const float* x, size_t n, bool post_norm,
                                 float* out) const {
    using namespace cpu_text;
    const size_t V = n / 4, wide = kDim * 4;
    avector<uint16_t> xb(n * kDim);
    if (post_norm)
        pool.run(V, [&](size_t r) {
            vision_detail::layer_norm_bf16(x + r * wide, wide, m.norm.w.data(), m.norm.b.data(), 1e-6f, xb.data() + r * wide);
        });
    else
        pool.run(n, [&](size_t r) {
            vision_detail::layer_norm_bf16(x + r * kDim, kDim, m.norm.w.data(), m.norm.b.data(), 1e-6f, xb.data() + r * kDim);
        });
    avector<float> h(V * wide);
    gemm(pool, isa_, V, {{xb.data(), wide, &m.fc1.L, h.data(), wide, false}});
    pool.run(V, [&](size_t r) {
        float* row = h.data() + r * wide;
        uint16_t* dst = xb.data() + r * wide;
        for (size_t i = 0; i < wide; ++i) dst[i] = to_bf16(vision_detail::gelu_erf(row[i]));
    });
    gemm(pool, isa_, V, {{xb.data(), wide, &m.fc2.L, out, kOut, false}});
}

inline VisionEncoder::Result VisionEncoder::encode_patches(const float* pixels, size_t grid_h, size_t grid_w) const {
    using namespace cpu_text;
    if (grid_h == 0 || grid_w == 0 || grid_h % 2 || grid_w % 2)
        throw std::runtime_error("qwen21 vision: the patch grid must be even both ways");
    const size_t n = grid_h * grid_w, D = kDim;
    Pool pool(threads_);
    Result r;
    r.grid_h = grid_h;
    r.grid_w = grid_w;
    r.tokens = n / 4;

    // Each patch's place in the grid (merge-block order)
    std::vector<size_t> row(n), col(n);
    for (size_t p = 0; p < n; ++p) vision_detail::patch_place(p, grid_w, &row[p], &col[p]);

    // The patch embedding plus the positions
    avector<uint16_t> pb(n * kPatchValues);
    pool.run(n, [&](size_t t) { bf16_row(isa_, pixels + t * kPatchValues, nullptr, 1.f, pb.data() + t * kPatchValues, kPatchValues); });
    avector<float> x(n * D);
    gemm(pool, isa_, n, {{pb.data(), kPatchValues, &patch_embed_.L, x.data(), D, false}});
    pb = avector<uint16_t>();
    pool.run(n, [&](size_t t) {
        // bilinear, align_corners: src = index (side - 1) / (size - 1), taps floor and floor + 1 (clamped)
        const auto taps = [&](size_t index, size_t size, int64_t* i0, int64_t* i1, float* w0, float* w1) {
            const float src = static_cast<float>(index) * static_cast<float>(kTable - 1) /
                              static_cast<float>(std::max<size_t>(size - 1, 1));
            const float f = std::floor(src);
            *i0 = std::clamp<int64_t>(static_cast<int64_t>(f), 0, kTable - 1);
            *i1 = std::clamp<int64_t>(static_cast<int64_t>(f) + 1, 0, kTable - 1);
            *w0 = std::max(0.f, 1.f - std::fabs(src - f));
            *w1 = std::max(0.f, 1.f - std::fabs(src - f - 1.f));
        };
        int64_t h0, h1, w0, w1;
        float a0, a1, b0, b1;
        taps(row[t], grid_h, &h0, &h1, &a0, &a1);
        taps(col[t], grid_w, &w0, &w1, &b0, &b1);
        const float* e[4] = {table_.data() + (h0 * kTable + w0) * D, table_.data() + (h0 * kTable + w1) * D,
                             table_.data() + (h1 * kTable + w0) * D, table_.data() + (h1 * kTable + w1) * D};
        const float wt[4] = {a0 * b0, a0 * b1, a1 * b0, a1 * b1};
        float* xr = x.data() + t * D;
        for (size_t d = 0; d < D; ++d) {
            const float pos = e[0][d] * wt[0] + e[1][d] * wt[1] + e[2][d] * wt[2] + e[3][d] * wt[3];
            xr[d] += bf16_to_f32(to_bf16(pos));
        }
    });

    // The blocks, the deepstack mergers after 8, 16 and 24
    avector<uint16_t> hb(n * kFfn);
    avector<float> qkv(n * 3 * D), o(n * D), ff(n * kFfn);
    size_t deep = 0;
    for (size_t j = 0; j < kBlocks; ++j) {
        const Block& b = blocks_[j];
        pool.run(n, [&](size_t t) {
            vision_detail::layer_norm_bf16(x.data() + t * D, D, b.ln1.w.data(), b.ln1.b.data(), 1e-6f, hb.data() + t * D);
        });
        gemm(pool, isa_, n, {{hb.data(), D, &b.qkv.L, qkv.data(), 3 * D, false}});
        attention(pool, qkv.data(), n, row.data(), col.data(), o.data());
        pool.run(n, [&](size_t t) { bf16_row(isa_, o.data() + t * D, nullptr, 1.f, hb.data() + t * D, D); });
        gemm(pool, isa_, n, {{hb.data(), D, &b.proj.L, x.data(), D, true}});
        pool.run(n, [&](size_t t) {
            vision_detail::layer_norm_bf16(x.data() + t * D, D, b.ln2.w.data(), b.ln2.b.data(), 1e-6f, hb.data() + t * D);
        });
        gemm(pool, isa_, n, {{hb.data(), D, &b.fc1.L, ff.data(), kFfn, false}});
        pool.run(n, [&](size_t t) { vision_detail::gelu_tanh_bf16(isa_, ff.data() + t * kFfn, kFfn, hb.data() + t * kFfn); });
        gemm(pool, isa_, n, {{hb.data(), kFfn, &b.fc2.L, x.data(), D, true}});
        if (deep < 3 && j == kDeepstack[deep]) {
            r.deep[deep].resize(r.tokens * kOut);
            merge(pool, deep_[deep], x.data(), n, true, r.deep[deep].data());
            ++deep;
        }
    }

    // The merger
    r.embeds.resize(r.tokens * kOut);
    merge(pool, merger_, x.data(), n, false, r.embeds.data());
    return r;
}

}  // namespace open_diffusion::qwen21

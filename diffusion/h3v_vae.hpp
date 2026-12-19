// MiniMax-H3's video VAE decoder on the CPU: the DiT's denoised video latents to the RGB8 frames the pipeline makes
// of them (kernels/utilities/dit-chain/export_h3v_vae.py writes the weights and the bundle's "vae_video" entry; the
// sizes below are that entry's). H3-Image's decoder (h3_vae.hpp) with a third axis: its AVX-512 rows, attention
// tiles, fused ff_in / SwiGLU and tiling are used as they are.
//
//   The network (diffusers models/autoencoders/autoencoder_kl_minimax_h3.py, MiniMaxH3VideoViTDecoder3d as
//     AutoencoderKLMiniMaxH3._decode_clip runs it on a tile of a clip): a token per latent of the clip's 7 latent
//     frames x the tile's rows x columns, proj_in (24 -> 2048), then 4 learned register tokens and a zero token; 36
//     pre-norm blocks, x += out(attention(qkv(rms(x)))) and x += ff_out(value silu(gate)) with [value | gate] =
//     ff_in(rms(x)) (SwiGLU 8192); attention over the tile-clip's tokens, 32 heads of 64, q and k RMSNorm per head
//     (no weight) and rotate-half RoPE on each head's first 48 dims (pairs i, i + 24): dims 0-7 turn with the
//     token's frame, 8-15 with its row, 16-23 with its column, by 2 pi pos 100^(-j / 8) with pos = 2 (k + 1/2) / n -
//     1 over the tile-clip's n frames, rows or columns (the registers and the zero token at 0); then LayerNorm and
//     proj_out (2048 -> 3072: 3 channels x 4 frames x 16 x 16 pixels of the latent). The norms' eps is 1e-5. The
//     export folds the pipeline's z std + mean and post_quant_conv into proj_in, the RMSNorm weights into the Linears
//     after them, the LayerScale into out and ff_out, and norm_out's affine and the ImageNet de-normalization (x std
//     + mean per RGB channel) into proj_out: a tile-clip's output is the pipeline's RGB in [0, 1], before its clamp.
//   The pipeline (modular_pipelines/minimax_h3/decoders.py): the DiT's rows to latents [24, F, h, w]
//     (MiniMaxH3AfterDenoiseStep), z std + mean, vae.decode. _decode: clips of 7 latents, clip i the latents [5 i,
//     5 i + 7), the last latent repeated where they run past F (F + 3 rounded up to a multiple of 5 gives the clips:
//     that over 5, less one); _decode_clip: a clip's tiles (on by default; _split_tiles: tiles of 256 pixels,
//     overlaps of at least 64 widened in steps of 16 until the tiles end at the frame's edge, one tile of the whole
//     side where that is not longer; each decoded on its own into 28 frames; _stitch_tiles: tile by tile in rows, a
//     linear blend with the upper neighbour over the overlap rows, then with the left neighbour as decoded (not
//     blended) over the overlap columns, the overlap the next tile covers cut off); of a clip's 28 frames 3-19 are
//     kept and 23-27 held, the next clip's first 5 kept frames blended linearly with the held ones (frame p of 5:
//     held p (1 - p / 5) + new p / 5), the last clip's held frames appended: 17 n + 5 frames for F = 5 n + 2 (where F
//     was padded, the frames of the repeated latents are cut off the end). Then x std + mean, clamp to [0, 1], and
//     the video processor's x 255 rounded (to even) to uint8.
//
// The block Linears run on cpu_text.hpp's GEMM: weights bf16 (the export rounds the folded float32), inputs rounded to
// bf16, sums in fp32; ff_in with the SwiGLU after it in one pass (h3_vae.hpp's ff_in_swiglu). proj_out runs as three
// such GEMMs over hi + lo parts of its weights and inputs, about fp32. The rest is fp32: proj_in, the residual stream,
// the norms, RoPE, attention (a job a tile-clip and head: q / k norm and RoPE, then h3_vae.hpp's AVX-512 tiles of 6
// queries by 64 keys, blocked: 48 queries' scores a block of 64 keys at a time, the softmax of each row, their values
// a block of keys at a time), the blends. Where the GEMM is not AVX-512 BF16 the rows and the attention are cpu_text's
// (slower; the same arithmetic up to the order of a few sums). The tile-clips (a clip's tiles in raster order, clip
// after clip) run through the blocks a chunk at a time (set_chunk, default 2: about 3600 rows, whose GEMM inputs stay
// in the L3 cache), the GEMMs over all its rows and attention per tile-clip; after a chunk, each tile row of a clip
// whose tiles are all decoded is stitched and its frames routed: kept frames blended with the held ones and written,
// held frames kept for the next clip. No row's result depends on the chunk or the threads, so the frames do not
// either. The memory is the weights (4.86 GB, read at load in one unbuffered read), a chunk's activations (96 MB a
// tile-clip), the decoded tiles of up to two tile rows and a chunk (17 MB a tile-clip: the 22 of its 28 frames that
// are used) and the held frames (5 frames, fp32), besides the frames: 5.1-5.3 GB in all up to 960 x 544 x 124. A
// decode runs on the machine's hardware threads (set_threads), started for the call and joined before it returns, with
// denormals flushed to zero on them; the calling thread's MXCSR is restored.
//   Against the module in float32 (real clips through the model's own encoder, 39 frames): 62.4 dB at 512 x 288 and
// 63.0 dB at 736 x 416 (PSNR of the uint8 frames; the bytes at most a few levels apart). The 36 blocks may run
// elsewhere (set_block_runner: the engine runs them on the NPU, kernels/open_kernels/h3v_vae_pipeline.py, four
// tile-clips a pass, where the kernel set and the bundle have the decoder's configuration and every tile is whole);
// the rest of a decode is the same code either way. A tile-clip is 9.7 TFLOP; 16
// Zen 5 cores (32 threads) run the GEMMs at about 4.5 TFLOP/s and the fp32 attention at about 1.7: 512 x 288 x 39 (12
// tile-clips) in about 29 s, 512 x 288 x 124 in 118 s, 736 x 416 x 124 in 149 s, 960 x 544 x 124 in 288 s.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpu_text.hpp"
#include "cpu_weights.hpp"
#include "h3_vae.hpp"
#include "model_files.hpp"

// The AVX-512 kernels' instruction set: MSVC compiles any intrinsic as it is, GCC and Clang need the function's target.
#if CPU_TEXT_X86 && (defined(__GNUC__) || defined(__clang__))
#define H3V_VAE_AVX512 __attribute__((target("avx512f,avx2,fma")))
#else
#define H3V_VAE_AVX512
#endif

namespace open_diffusion::h3v {

namespace video_ops {

// The threads, the GEMM and the row operations are cpu_text.hpp's; the AVX-512 rows, the attention tiles, ff_in with
// its SwiGLU and the tiling are h3_vae.hpp's.
using namespace cpu_text;
using namespace h3::vae_ops;

#if CPU_TEXT_X86
// A head of 64 in place: RMSNorm (no weight), then with cs / sn (24 each) rotate-half RoPE on dims 0-47, pairs (i,
// i + 24): (a, b) -> (a cos - b sin, b cos + a sin), the products rounded before the sum as the module's are.
H3V_VAE_AVX512 inline void qk_head48_avx512(float* v, float eps, const float* cs, const float* sn) {
    const double sq = square_sum_avx512(v, 64);
    const __m512 s = _mm512_set1_ps(static_cast<float>(1.0 / std::sqrt(sq / 64.0 + static_cast<double>(eps))));
    alignas(64) float t[64];
    for (size_t i = 0; i < 64; i += 16) _mm512_store_ps(t + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), s));
    if (!cs) {
        std::memcpy(v, t, sizeof(t));
        return;
    }
    // a = dims 0-23 (16 + 8), b = dims 24-47 (16 + 8)
    const __m512 a0 = _mm512_load_ps(t), b0 = _mm512_loadu_ps(t + 24);
    const __m256 a1 = _mm256_load_ps(t + 16), b1 = _mm256_loadu_ps(t + 40);
    const __m512 c0 = _mm512_loadu_ps(cs), n0 = _mm512_loadu_ps(sn);
    const __m256 c1 = _mm256_loadu_ps(cs + 16), n1 = _mm256_loadu_ps(sn + 16);
    _mm512_storeu_ps(v, _mm512_sub_ps(_mm512_mul_ps(a0, c0), _mm512_mul_ps(b0, n0)));
    _mm256_storeu_ps(v + 16, _mm256_sub_ps(_mm256_mul_ps(a1, c1), _mm256_mul_ps(b1, n1)));
    _mm512_storeu_ps(v + 24, _mm512_add_ps(_mm512_mul_ps(b0, c0), _mm512_mul_ps(a0, n0)));
    _mm256_storeu_ps(v + 40, _mm256_add_ps(_mm256_mul_ps(b1, c1), _mm256_mul_ps(a1, n1)));
    _mm512_storeu_ps(v + 48, _mm512_load_ps(t + 48));
}

// The values of R query rows (up to 6) over keys [j0, j1): acc[r][0, 64) (rows 64 apart) = (first ? 0 : acc[r]) +
// sum_j p[r][j] v[j][0, 64), one FMA a key in order (p's rows ldp apart, v's ldv), the sums in named registers
// a<row><vector> as h3_vae.hpp's values_avx512 (which runs all keys at once and ends in bf16(acc inv): the same
// operations, so the same bits).
#define H3V_VAE_ROW(f, r) f(r, 0) f(r, 1) f(r, 2) f(r, 3)
#define H3V_VAE_TILE(f) H3V_VAE_ROW(f, 0) H3V_VAE_ROW(f, 1) H3V_VAE_ROW(f, 2) H3V_VAE_ROW(f, 3) H3V_VAE_ROW(f, 4) H3V_VAE_ROW(f, 5)
#define H3V_VAE_ROWS(f) f(0) f(1) f(2) f(3) f(4) f(5)
template <int R>
H3V_VAE_AVX512 inline void values_acc_avx512(const float* p, size_t ldp, const float* v, size_t ldv, size_t j0,
                                              size_t j1, float* acc, bool first) {
#define H3V_VAE_DECLARE(r, c) __m512 a##r##c = _mm512_setzero_ps();
#define H3V_VAE_LOAD(r, c) \
    if constexpr (R > r) a##r##c = _mm512_load_ps(acc + r * 64 + c * 16);
#define H3V_VAE_DOT(r)                                                               \
    if constexpr (R > r) {                                                           \
        const __m512 x = _mm512_set1_ps(p[r * ldp + j]);                             \
        a##r##0 = _mm512_fmadd_ps(x, w0, a##r##0);                                   \
        a##r##1 = _mm512_fmadd_ps(x, w1, a##r##1);                                   \
        a##r##2 = _mm512_fmadd_ps(x, w2, a##r##2);                                   \
        a##r##3 = _mm512_fmadd_ps(x, w3, a##r##3);                                   \
    }
#define H3V_VAE_STORE(r, c) \
    if constexpr (R > r) _mm512_store_ps(acc + r * 64 + c * 16, a##r##c);
    H3V_VAE_TILE(H3V_VAE_DECLARE)
    if (!first) {
        H3V_VAE_TILE(H3V_VAE_LOAD)
    }
    for (size_t j = j0; j < j1; ++j) {
        const float* vj = v + j * ldv;
        const __m512 w0 = _mm512_loadu_ps(vj), w1 = _mm512_loadu_ps(vj + 16), w2 = _mm512_loadu_ps(vj + 32),
                     w3 = _mm512_loadu_ps(vj + 48);
        H3V_VAE_ROWS(H3V_VAE_DOT)
    }
    H3V_VAE_TILE(H3V_VAE_STORE)
#undef H3V_VAE_DECLARE
#undef H3V_VAE_LOAD
#undef H3V_VAE_DOT
#undef H3V_VAE_STORE
}
#undef H3V_VAE_ROW
#undef H3V_VAE_TILE
#undef H3V_VAE_ROWS

using ValueAcc = void (*)(const float*, size_t, const float*, size_t, size_t, size_t, float*, bool);

inline ValueAcc value_acc(size_t rows) {
    static const ValueAcc table[6] = {values_acc_avx512<1>, values_acc_avx512<2>, values_acc_avx512<3>,
                                      values_acc_avx512<4>, values_acc_avx512<5>, values_acc_avx512<6>};
    return table[rows - 1];
}

// One head of 64 of a tile-clip's n tokens: q and k RMSNorm (no weight) and RoPE (cs / sn: [turned][24], the first
// `turned` tokens; the rest stay as they are), then o = softmax(q k^T scale) v, bf16 into y (rows ldy apart); q, k
// and v rows ld apart. h3_vae.hpp's head_avx512 with the RoPE on 48 dims and its loops blocked for the longer
// tile-clips: the queries, the keys transposed (zero past n) and the values go to the thread's buffers first (q and
// k normed and turned on the way); then per block of 48 queries the scores (h3's 6 x 64 tiles, a block of 64 keys,
// 16 KB, for all the block's 8 query tiles at once), the softmax of each row, and the values (a block of 64 keys for
// all 8 tiles, the sums kept in acc between blocks): the keys and values pass through the caches once a block, not
// once a 6-query tile, and each output's sums run in the same order as h3's.
H3V_VAE_AVX512 inline void head48_avx512(const float* q, const float* k, const float* v, size_t ld, size_t n,
                                         size_t turned, const float* cs, const float* sn, float eps, float scale,
                                         uint16_t* y, size_t ldy) {
    constexpr size_t HALF = 24, QB = 48, KB = 64;
    const size_t n16 = (n + 15) / 16 * 16;
    thread_local avector<float> qq, kt, vv, s, acc;
    if (qq.size() < 64 * n) qq.resize(64 * n);
    if (kt.size() < 64 * n16) kt.resize(64 * n16);
    if (vv.size() < 64 * n) vv.resize(64 * n);
    if (s.size() < QB * n16) s.resize(QB * n16);
    if (acc.size() < QB * 64) acc.resize(QB * 64);
    for (size_t d = 0; d < 64; ++d) std::fill(kt.data() + d * n16 + n, kt.data() + (d + 1) * n16, 0.f);
    alignas(64) float kj[64];
    for (size_t j = 0; j < n; ++j) {
        const float* c = j < turned ? cs + j * HALF : nullptr;
        const float* t = j < turned ? sn + j * HALF : nullptr;
        std::memcpy(qq.data() + j * 64, q + j * ld, 64 * sizeof(float));
        qk_head48_avx512(qq.data() + j * 64, eps, c, t);
        std::memcpy(kj, k + j * ld, 64 * sizeof(float));
        qk_head48_avx512(kj, eps, c, t);
        for (size_t d = 0; d < 64; ++d) kt[d * n16 + j] = kj[d];
        std::memcpy(vv.data() + j * 64, v + j * ld, 64 * sizeof(float));
    }
    float inv[QB];
    for (size_t q0 = 0; q0 < n; q0 += QB) {
        const size_t nq = std::min(QB, n - q0);
        // Scores, a block of keys at a time for all the query tiles
        for (size_t j = 0; j < n16; j += 64) {
            const size_t vectors = std::min<size_t>(4, (n16 - j) / 16);
            for (size_t r0 = 0; r0 < nq; r0 += 6)
                score_tile(std::min<size_t>(6, nq - r0), vectors)(qq.data() + (q0 + r0) * 64, 64, kt.data() + j, n16, 64,
                                                                  s.data() + r0 * n16 + j, n16, scale);
        }
        for (size_t r = 0; r < nq; ++r) inv[r] = softmax_avx512(s.data() + r * n16, n);
        // Values, a block of keys at a time for all the query tiles, then bf16(sums / the softmax's sum)
        for (size_t j = 0; j < n; j += KB)
            for (size_t r0 = 0; r0 < nq; r0 += 6)
                value_acc(std::min<size_t>(6, nq - r0))(s.data() + r0 * n16, n16, vv.data(), 64, j, std::min(n, j + KB),
                                                        acc.data() + r0 * 64, j == 0);
        for (size_t r = 0; r < nq; ++r) {
            const __m512 iv = _mm512_set1_ps(inv[r]);
            for (size_t c = 0; c < 64; c += 16)
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + (q0 + r) * ldy + c),
                                    bf16_avx512(_mm512_mul_ps(_mm512_load_ps(acc.data() + r * 64 + c), iv)));
        }
    }
}

#endif

// A value in [0, 1] times 255 in float32, rounded half to even (numpy's round, as the video processor's numpy_to_pil).
inline uint8_t round8(float v) {
#if CPU_TEXT_X86
    return static_cast<uint8_t>(_mm_cvtss_si32(_mm_set_ss(v * 255.f)));
#else
    return static_cast<uint8_t>(std::nearbyint(v * 255.f));
#endif
}

}  // namespace video_ops

class VideoDecoder {
public:
    // Called after each block of each chunk with the work done so far, in thousandths of the decode's rows x blocks;
    // returning false stops the decode (decode then returns no frames).
    using Progress = std::function<bool(int done, int total)>;

    // Reads entry["file"] through entry (bundle.json's "vae_video" entry): the weights, 4.86 GB, in one read.
    VideoDecoder(const ModelFiles& files, const nlohmann::json& entry);

    // The frames for the DiT's video latents in its own layout: tokens (f, r, c) row-major over latent_frames x
    // latent_h / 2 x latent_w / 2 (the token grid; latent_h, latent_w the latents' rows and columns, both even), a
    // token's 96 values at the start of its row (row stride ld >= 96 floats), value ch * 4 + dy * 2 + dx = channel ch
    // of the 24 at latent (2 r + dy, 2 c + dx), normalized as the DiT leaves them (before z std + mean). Returns RGB8
    // [out_frames(latent_frames)][16 latent_h][16 latent_w][3] row-major, the pipeline's frames; empty if progress
    // returned false. latent_frames >= 3 (the pipeline's are 5 n + 2).
    std::vector<uint8_t> decode(const float* lat, int latent_frames, int latent_h, int latent_w, size_t ld,
                                const Progress& progress = {}) const;

    // For tests: the frames before the uint8 rounding, float32 clamped to [0, 1] (the same layout). With stage_ms, the
    // milliseconds of 11 stages: proj_in (with the setup), then over the blocks the qkv GEMM, q / k norm and RoPE,
    // attention, the out GEMM, the ff_in GEMM, SwiGLU, the ff_out GEMM and the RMSNorms, then LayerNorm and proj_out,
    // the stitch (with the AVX-512 rows the q / k norm is in the attention's time and the SwiGLU in ff_in's).
    std::vector<float> decode_float(const float* lat, int latent_frames, int latent_h, int latent_w, size_t ld,
                                    std::vector<double>* stage_ms = nullptr, const Progress& progress = {}) const;

    // Frames of a video of `latent_frames` latent frames, as _decode cuts them: 17 n + 5 for 5 n + 2; 0 below 3.
    int out_frames(int latent_frames) const;
    int scale() const { return static_cast<int>(scale_); }
    int temporal_scale() const { return static_cast<int>(temporal_); }
    int latent_channels() const { return static_cast<int>(latent_); }
    int dit_patch() const { return static_cast<int>(dit_patch_); }

    // Threads of a decode (default: the machine's), the GEMM's instruction set (default: the best the CPU has) and
    // the tile-clips a chunk runs at once (default 2; 96 MB of activations a tile-clip, more without AVX-512 BF16).
    void set_threads(size_t threads) { threads_ = std::max<size_t>(1, threads); }
    void set_isa(cpu_text::Isa isa);
    void set_chunk(size_t units) { chunk_ = std::max<size_t>(1, units); }
    cpu_text::Isa isa() const { return isa_; }
    size_t threads() const { return threads_; }
    size_t chunk() const { return chunk_; }

    // The 36 blocks run elsewhere (the NPU: engine_media.cpp, kernels/open_kernels/h3v_vae_pipeline.py), for
    // tile-clips of `rows` rows (tokens, registers and the zero token), up to `units` of them a pass; everything else
    // of a decode (the tiles and clips, proj_in, LayerNorm and proj_out, the stitch) stays as it is. run takes n <= units
    // tile-clips' rows x [n][rows][dim] fp32 (as the blocks here take them: the tokens, then the registers and the
    // zero token) and leaves the rows after the last block in their place; it calls block_done after each block and
    // stops (returning false, as it does then) when that returns false. A video whose tile-clips have other rows (a
    // side under a tile) runs the blocks here.
    struct BlockRunner {
        size_t units = 0, rows = 0;
        std::function<bool(float* x, size_t n, const std::function<bool()>& block_done)> run;
    };
    void set_block_runner(BlockRunner blocks) { block_runner_ = std::move(blocks); }

    // The clips of `latent_frames`, the tiles of a frame of latent_h x latent_w latents, the bytes a decode allocates
    // at most besides the weights and the frames, and its floating-point operations (2 a multiply-add; for tests).
    size_t clips(int latent_frames) const;
    size_t tiles(int latent_h, int latent_w) const;
    size_t work_bytes(int latent_frames, int latent_h, int latent_w) const;
    double flops(int latent_frames, int latent_h, int latent_w) const;

private:
    struct Block {
        cpu_text::Linear qkv, out, ff_in, ff_out;
    };
    // The DiT's tokens: channel c of latent (f, y, x); frames past the last repeat it (_decode's padding)
    struct Source {
        const float* p;
        size_t ld, frames, lh, lw;
        float at(size_t c, size_t f, size_t y, size_t x) const {
            f = std::min(f, frames - 1);
            return p[((f * (lh / 2) + y / 2) * (lw / 2) + x / 2) * ld + c * 4 + (y % 2) * 2 + x % 2];
        }
    };
    // The temporal geometry of a video (_decode): `clips` clips, clip i the latents [step i, step i + span), decoded
    // to span x temporal frames: frames [pre, step temporal) kept, [step temporal + pre, span temporal) held, the
    // others dropped; the first `blend` kept frames blended with the last `blend` held ones of the clip before, the
    // last clip's held frames appended; `out` frames in all (those of the padding cut off).
    struct Clips {
        size_t clips = 0, out = 0, keep = 0, held = 0, blend = 0, pre = 0, step = 0, span = 0;
        // A clip's frame k: its slot (the kept frames, then the held ones) or -1 (dropped)
        std::ptrdiff_t slot(size_t k, size_t temporal) const {
            const size_t mid = step * temporal;
            if (k >= pre && k < mid) return static_cast<std::ptrdiff_t>(k - pre);
            if (k >= mid + pre && k < span * temporal) return static_cast<std::ptrdiff_t>(keep + k - mid - pre);
            return -1;
        }
    };

    Clips clips_of(size_t frames) const;
    void check(int frames, int h, int w, size_t ld) const;
    bool run(const Source& src, uint8_t* u8, float* f32, std::vector<double>* stage_ms, const Progress& progress) const;
    size_t unit_rows_max(size_t latent_h, size_t latent_w) const;
    // The AVX-512 rows and attention (heads of 64, RoPE on 48 dims) where the GEMM is AVX-512 BF16
    bool fast() const {
        return CPU_TEXT_X86 && isa_ == cpu_text::Isa::avx512bf16 && head_dim_ == 64 && rope_ == 48 && dim_ % 16 == 0 &&
               ffn_ % 64 == 0;
    }

    size_t latent_ = 0, out_ = 0, scale_ = 0, temporal_ = 0, dim_ = 0, layers_ = 0, heads_ = 0, head_dim_ = 0,
           ffn_ = 0, registers_ = 0, rope_ = 0, axes_ = 0, dit_patch_ = 0, tile_ = 0, min_overlap_ = 0,
           clip_length_ = 0, token_drop_ = 0;
    double theta_ = 100.0;
    float eps_ = 1e-5f;
    size_t threads_ = 1, chunk_ = 2;
    cpu_text::Isa isa_ = cpu_text::Isa::scalar;
    cpu_text::WeightBlock weights_;                                           // the file, which the pointers point into
    const float *proj_in_w_ = nullptr, *proj_in_b_ = nullptr, *registers_w_ = nullptr;
    std::vector<Block> blocks_;
    BlockRunner block_runner_;                                               // set_block_runner: the blocks elsewhere
    cpu_text::Linear out_hi_, out_hi_add_, out_lo_;                           // proj_out: bias with the first only
};

inline VideoDecoder::VideoDecoder(const ModelFiles& files, const nlohmann::json& e) {
    // Sizes
    latent_ = e.at("latent_channels").get<size_t>();
    out_ = e.at("out_channels").get<size_t>();
    scale_ = e.at("scale").get<size_t>();
    temporal_ = e.at("temporal_scale").get<size_t>();
    dim_ = e.at("dim").get<size_t>();
    layers_ = e.at("layers").get<size_t>();
    heads_ = e.at("heads").get<size_t>();
    head_dim_ = e.at("head_dim").get<size_t>();
    ffn_ = e.at("ffn").get<size_t>();
    registers_ = e.at("registers").get<size_t>();
    rope_ = e.at("rope_dims").get<size_t>();
    axes_ = e.at("rope_axes").get<size_t>();
    theta_ = e.at("rope_theta").get<double>();
    eps_ = e.at("eps").get<float>();
    dit_patch_ = e.at("dit_patch").get<size_t>();
    tile_ = e.at("tile").get<size_t>();
    min_overlap_ = e.at("min_overlap").get<size_t>();
    clip_length_ = e.at("clip_length").get<size_t>();
    token_drop_ = e.at("token_drop").get<size_t>();
    const size_t step = temporal_ > 0 ? (clip_length_ + temporal_ - 1) / temporal_ : 0;
    const bool known = e.value("kind", std::string()) == "h3_vit_video" && latent_ > 0 && latent_ <= 64 && out_ == 3 &&
                       scale_ > 0 && temporal_ > 0 && layers_ > 0 && heads_ * head_dim_ == dim_ && dim_ % 64 == 0 &&
                       ffn_ % 64 == 0 && axes_ == 3 && rope_ % (2 * axes_) == 0 && rope_ <= head_dim_ &&
                       dit_patch_ == 2 && tile_ % scale_ == 0 && min_overlap_ % scale_ == 0 && min_overlap_ > 0 &&
                       min_overlap_ < tile_ && (out_ * temporal_ * scale_ * scale_) % 64 == 0 && clip_length_ > 0 &&
                       token_drop_ > 0 && token_drop_ < step;
    if (!known) throw std::runtime_error("h3v: unknown vae_video entry");
    threads_ = std::max(1u, std::thread::hardware_concurrency());
    isa_ = cpu_text::best_isa();

    // Weights: the whole file in one read; tensors checked against their stored shape, type and layout
    cpu_text::FileWeights w(files.path(e.at("file").get<std::string>()), e.at("tensors"), "h3v: vae weight ",
                            std::min<size_t>(8, threads_));
    const auto tensor = [&](const std::string& name, const std::vector<size_t>& shape, const char* layout) {
        return w.tensor(name, shape, layout, std::strcmp(layout, "panel64") == 0);
    };
    const auto f32 = [&](const std::string& name, const std::vector<size_t>& shape) {
        return static_cast<const float*>(tensor(name, shape, "plain"));
    };
    const auto linear = [&](const std::string& name, size_t out, size_t in, const float* bias) {
        cpu_text::Linear L;
        L.w = static_cast<const uint16_t*>(tensor(name, {out, in}, "panel64"));
        L.b = bias;
        L.out = out;
        L.in = in;
        return L;
    };
    const size_t D = dim_, F = ffn_, P = out_ * temporal_ * scale_ * scale_;
    proj_in_w_ = f32("proj_in.weight", {D, latent_});
    proj_in_b_ = f32("proj_in.bias", {D});
    registers_w_ = f32("register_tokens", {registers_, D});
    for (size_t i = 0; i < layers_; ++i) {
        const std::string p = "blocks." + std::to_string(i) + ".";
        Block B;
        B.qkv = linear(p + "qkv.weight", 3 * D, D, f32(p + "qkv.bias", {3 * D}));
        B.out = linear(p + "out.weight", D, D, f32(p + "out.bias", {D}));
        B.ff_in = linear(p + "ff_in.weight", 2 * F, D, f32(p + "ff_in.bias", {2 * F}));
        B.ff_out = linear(p + "ff_out.weight", D, F, f32(p + "ff_out.bias", {D}));
        blocks_.push_back(B);
    }
    out_hi_ = linear("proj_out.weight", P, D, f32("proj_out.bias", {P}));
    out_hi_add_ = out_hi_;
    out_hi_add_.b = nullptr;
    out_lo_ = linear("proj_out.weight_lo", P, D, nullptr);
    weights_ = w.release();
}

inline void VideoDecoder::set_isa(cpu_text::Isa isa) {
    if (static_cast<int>(isa) > static_cast<int>(cpu_text::best_isa()))
        throw std::runtime_error(std::string("h3v: this CPU has no ") + cpu_text::isa_name(isa));
    isa_ = isa;
}

// _decode's arithmetic (17, 3, 4: pre 3, step 5, span 7, keep 17, held 5, blend 5): the encoder took clip_length
// frames at a time (a frame padding them to whole latents is the first `pre`), its last token_drop latents dropped,
// so clips overlap by span - step latents; F + token_drop latents are padded to whole steps with the last one.
inline VideoDecoder::Clips VideoDecoder::clips_of(size_t frames) const {
    Clips g;
    const size_t ts = temporal_;
    g.pre = (ts - clip_length_ % ts) % ts;                                    // frame_pre_padding
    g.step = (clip_length_ + ts - 1) / ts;                                    // tokens_chunk_size
    const size_t overlap = (g.step - token_drop_ % g.step) % g.step;          // token_overlap
    g.span = g.step + overlap;
    const size_t frame_overlap = overlap * ts > g.pre ? overlap * ts - g.pre : 0;
    g.keep = g.step * ts - g.pre;
    g.held = g.span * ts > g.step * ts + g.pre ? g.span * ts - g.step * ts - g.pre : 0;
    g.blend = std::min({g.held, g.keep, frame_overlap});
    const size_t tokens = frames + token_drop_, pad = (g.step - tokens % g.step) % g.step;
    g.clips = (tokens + pad) / g.step - 1;
    if (g.clips == 0) return g;
    // The frames of the pad latents, cut off the end: a step's first latent covers clip_length % ts frames, the
    // others ts
    const size_t tail = clip_length_ % ts;
    size_t cut = 0;
    for (size_t k = 0; k < pad; ++k) cut += tail && (frames + k) % g.step == 0 ? tail : ts;
    const size_t all = g.keep * g.clips + g.held;
    g.out = all > cut ? all - cut : 0;
    return g;
}

inline int VideoDecoder::out_frames(int latent_frames) const {
    return latent_frames >= 3 ? static_cast<int>(clips_of(static_cast<size_t>(latent_frames)).out) : 0;
}

inline size_t VideoDecoder::clips(int latent_frames) const {
    return latent_frames >= 3 ? clips_of(static_cast<size_t>(latent_frames)).clips : 0;
}

inline size_t VideoDecoder::tiles(int latent_h, int latent_w) const {
    using h3::vae_ops::split;
    return split(static_cast<size_t>(latent_h) * scale_, tile_, min_overlap_, scale_).count() *
           split(static_cast<size_t>(latent_w) * scale_, tile_, min_overlap_, scale_).count();
}

// The rows of a tile-clip at most: its tokens.
inline size_t VideoDecoder::unit_rows_max(size_t latent_h, size_t latent_w) const {
    const size_t th = std::min(latent_h, tile_ / scale_), tw = std::min(latent_w, tile_ / scale_);
    return clips_of(3).span * th * tw + registers_ + 1;
}

inline size_t VideoDecoder::work_bytes(int latent_frames, int latent_h, int latent_w) const {
    using h3::vae_ops::split;
    const size_t lh = static_cast<size_t>(latent_h), lw = static_cast<size_t>(latent_w);
    const Clips g = clips_of(static_cast<size_t>(std::max(3, latent_frames)));
    const size_t units = g.clips * tiles(latent_h, latent_w), n = unit_rows_max(lh, lw);
    const size_t M = std::min(chunk_, units) * n, D = dim_, F = ffn_, P = out_ * temporal_ * scale_ * scale_;
    const size_t ldx = std::max(D, F) + 32, ldn = D + 32;
    const size_t wide = fast() ? std::max(3 * D, P) : std::max({2 * F, 4 * D, P});
    const size_t nx = split(lw * scale_, tile_, min_overlap_, scale_).count();
    const size_t th = std::min(lh * scale_, tile_), tw = std::min(lw * scale_, tile_);
    const size_t kept = std::min(units, 2 * nx + chunk_);
    const size_t held = g.clips > 1 ? g.held * lh * scale_ * lw * scale_ * out_ : 0;
    const size_t n16 = (n + 15) / 16 * 16, attention = threads_ * (3 * 64 * n16 + 6 * n16);
    return M * (D * 4 + ldn * 2 + ldx * 2 + wide * 4) + (kept * (g.keep + g.held) * th * tw * out_ + held + attention) * 4;
}

inline double VideoDecoder::flops(int latent_frames, int latent_h, int latent_w) const {
    using h3::vae_ops::split;
    const Clips g = clips_of(static_cast<size_t>(std::max(3, latent_frames)));
    const h3::vae_ops::Axis ay = split(static_cast<size_t>(latent_h) * scale_, tile_, min_overlap_, scale_);
    const h3::vae_ops::Axis ax = split(static_cast<size_t>(latent_w) * scale_, tile_, min_overlap_, scale_);
    const double D = static_cast<double>(dim_), F = static_cast<double>(ffn_);
    const double P = static_cast<double>(out_ * temporal_ * scale_ * scale_);
    double sum = 0;
    for (size_t i = 0; i < ay.count(); ++i)
        for (size_t j = 0; j < ax.count(); ++j) {
            const double patches = static_cast<double>(g.span * (ay.size[i] / scale_) * (ax.size[j] / scale_));
            const double n = patches + static_cast<double>(registers_ + 1);
            const double block = 2 * n * (3 * D * D + D * D + 2 * F * D + F * D) + 4 * n * n * D;
            sum += static_cast<double>(layers_) * block + 2 * patches * static_cast<double>(latent_) * D +
                   6 * patches * D * P;
        }
    return sum * static_cast<double>(g.clips);
}

inline void VideoDecoder::check(int frames, int h, int w, size_t ld) const {
    if (frames < 3 || h <= 0 || w <= 0 || h % static_cast<int>(dit_patch_) || w % static_cast<int>(dit_patch_) ||
        ld < latent_ * dit_patch_ * dit_patch_)
        throw std::runtime_error("h3v: the latents are not whole tokens of 96 values over at least 3 frames");
}

inline std::vector<uint8_t> VideoDecoder::decode(const float* lat, int latent_frames, int latent_h, int latent_w,
                                                 size_t ld, const Progress& progress) const {
    check(latent_frames, latent_h, latent_w, ld);
    const size_t frame = static_cast<size_t>(latent_h) * scale_ * static_cast<size_t>(latent_w) * scale_ * out_;
    std::vector<uint8_t> video(static_cast<size_t>(out_frames(latent_frames)) * frame);
    const Source src{lat, ld, static_cast<size_t>(latent_frames), static_cast<size_t>(latent_h),
                     static_cast<size_t>(latent_w)};
    if (!run(src, video.data(), nullptr, nullptr, progress)) return {};
    return video;
}

inline std::vector<float> VideoDecoder::decode_float(const float* lat, int latent_frames, int latent_h, int latent_w,
                                                     size_t ld, std::vector<double>* stage_ms,
                                                     const Progress& progress) const {
    check(latent_frames, latent_h, latent_w, ld);
    const size_t frame = static_cast<size_t>(latent_h) * scale_ * static_cast<size_t>(latent_w) * scale_ * out_;
    std::vector<float> video(static_cast<size_t>(out_frames(latent_frames)) * frame);
    const Source src{lat, ld, static_cast<size_t>(latent_frames), static_cast<size_t>(latent_h),
                     static_cast<size_t>(latent_w)};
    if (!run(src, nullptr, video.data(), stage_ms, progress)) return {};
    return video;
}

inline bool VideoDecoder::run(const Source& src, uint8_t* u8, float* f32, std::vector<double>* stage_ms,
                              const Progress& progress) const {
    using namespace video_ops;
    const size_t S = scale_, TS = temporal_, D = dim_, F = ffn_, H = heads_, hd = head_dim_, R = registers_;
    const size_t P = out_ * TS * S * S, half = rope_ / 2, nf = rope_ / (2 * axes_);
    const Clips g = clips_of(src.frames);
    const size_t Hp = src.lh * S, W = src.lw * S, slots = g.keep + g.held, T = g.span;
    const Axis ay = split(Hp, tile_, min_overlap_, S), ax = split(W, tile_, min_overlap_, S);
    const size_t ny = ay.count(), nx = ax.count(), per_clip = ny * nx, n_units = g.clips * per_clip;

    // The stages' times (decode_float's stage_ms)
    // (ATTN_OUT: windows.h defines OUT as an empty macro)
    enum Stage : size_t { EMBED, QKV, QK, ATTN, ATTN_OUT, FF_IN, SWIGLU, FF_OUT, NORMS, PROJ_OUT, STITCH, STAGES };
    if (stage_ms) stage_ms->assign(STAGES, 0.0);
    auto clock = std::chrono::steady_clock::now();
    const auto mark = [&](Stage stage) {
        if (!stage_ms) return;
        const auto now = std::chrono::steady_clock::now();
        (*stage_ms)[stage] += std::chrono::duration<double, std::milli>(now - clock).count();
        clock = now;
    };

    Pool pool(threads_);

    // RoPE of a tile-clip shape (frames, rows, columns), as the module computes it in fp32: inv_freq = 1 /
    // theta^(j / nf), pos = 2 (k + 1/2) / n - 1, angle = (2 pi pos) inv_freq; [tokens][3 nf] (frames' nf, rows',
    // columns')
    std::vector<float> inv(nf);
    for (size_t j = 0; j < nf; ++j) {
        const float t = static_cast<float>(j) * (static_cast<float>(2 * axes_) / static_cast<float>(rope_));
        inv[j] = 1.f / static_cast<float>(std::pow(theta_, static_cast<double>(t)));
    }
    using Table = std::pair<std::vector<float>, std::vector<float>>;
    std::map<std::array<size_t, 3>, Table> ropes;
    const auto rope_of = [&](size_t t, size_t h, size_t w) -> const Table& {
        Table& tab = ropes[{t, h, w}];
        if (!tab.first.empty()) return tab;
        const size_t n = t * h * w;
        tab.first.resize(n * half);
        tab.second.resize(n * half);
        const float two_pi = static_cast<float>(2.0 * 3.14159265358979323846);
        for (size_t r = 0; r < n; ++r) {
            const size_t at[3] = {r / (h * w), r / w % h, r % w}, len[3] = {t, h, w};
            for (size_t a = 0; a < 3; ++a) {
                const float pos = 2.f * ((static_cast<float>(at[a]) + 0.5f) / static_cast<float>(len[a])) - 1.f;
                for (size_t j = 0; j < nf; ++j) {
                    const float ang = two_pi * pos * inv[j];
                    tab.first[r * half + a * nf + j] = static_cast<float>(std::cos(static_cast<double>(ang)));
                    tab.second[r * half + a * nf + j] = static_cast<float>(std::sin(static_cast<double>(ang)));
                }
            }
        }
        return tab;
    };

    // The AVX-512 rows and attention where the GEMM is AVX-512 BF16, else cpu_text's
    const bool fast = this->fast();

    // A chunk's buffers: x [M, D] fp32 (the residual stream); bf16 GEMM inputs xn [M, ldn] (the RMSNorms' rows) and xb
    // [M, ldx] (the attention's output, then the SwiGLU's); wide fp32: qkv [M, 3D] (and cpu_text's attention output
    // [M, D] and ff_in's [M, 2F] where the rows are not fast), then proj_out's [patches, P]
    // The blocks elsewhere (set_block_runner) where every tile-clip has the rows they are made for: all tiles whole
    bool whole = block_runner_.run && block_runner_.units > 0 &&
                 block_runner_.rows == T * (tile_ / S) * (tile_ / S) + R + 1;
    for (size_t i = 0; i < ny; ++i) whole = whole && ay.size[i] == tile_;
    for (size_t j = 0; j < nx; ++j) whole = whole && ax.size[j] == tile_;
    const size_t chunk_units = whole ? block_runner_.units : chunk_;
    const size_t M = std::min(chunk_units, n_units) * unit_rows_max(src.lh, src.lw);
    const size_t ldx = std::max(D, F) + 32, ldn = D + 32, ldo = D + 32;
    const size_t wide_w = fast ? std::max(3 * D, P) : std::max({2 * F, 4 * D, P});
    avector<float> x(M * D), wide(M * wide_w);
    avector<uint16_t> xn(M * ldn), xb(M * ldx);
    float* qkv = wide.data();
    float* att = wide.data() + M * 3 * D;
    const float att_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    constexpr size_t ROWS = 4;                                                // rows a job of the row passes

    // The decoded tile-clips, [slots][size_y][size_x][3] each (the clip's kept frames, then its held ones), kept until
    // the tile row below them is stitched; the held frames of the clip before, [held][Hp][W][3]
    std::vector<std::vector<float>> decoded(n_units);
    std::vector<float> held(g.clips > 1 ? g.held * Hp * W * 3 : 0);
    size_t next_row = 0;                                                      // the next (clip, tile row) to stitch

    // Stitch tile row i of clip c: each pixel of its rows [start, start + kept) from the tile whose kept part holds
    // it, blended over the first overlap rows with the upper tile (as decoded) and then over the first overlap
    // columns with the left tile (as decoded), in the pipeline's fp32 operations; each frame then to where it goes: a
    // kept frame (the first `blend` blended with the clip before's held ones) clamped into the video as uint8 or
    // float, a held frame into `held` (or, of the last clip, into the video). The frames of a pixel row run in
    // order, so that the clip before's held frames are read before this clip's replace them.
    const auto stitch = [&](size_t c, size_t i) {
        constexpr size_t NONE = std::numeric_limits<size_t>::max();
        const size_t base = c * per_clip + i * nx, th = ay.size[i];
        const size_t ev = i > 0 ? std::min({ay.size[i - 1], th, ay.overlap[i - 1]}) : 0;
        const bool last = c + 1 == g.clips;
        pool.run(ay.kept(i), [&](size_t ly) {
            const size_t Y = ay.start[i] + ly;
            const bool vb = ly < ev;
            const float pv = vb ? static_cast<float>(ly) / static_cast<float>(ev) : 0.f, wav = 1.f - pv, wbv = pv;
            for (size_t s = 0; s < slots; ++s) {
                size_t o = NONE;
                float* hold = nullptr;
                const float* prev = nullptr;
                float wat = 1.f, wbt = 0.f;
                if (s < g.keep) {
                    o = g.keep * c + s;
                    if (c > 0 && s < g.blend) {
                        prev = held.data() + ((g.held - g.blend + s) * Hp + Y) * W * 3;
                        const float pt = static_cast<float>(s) / static_cast<float>(g.blend);
                        wat = 1.f - pt;
                        wbt = pt;
                    }
                } else if (!last) {
                    hold = held.data() + ((s - g.keep) * Hp + Y) * W * 3;
                } else {
                    o = g.keep * g.clips + s - g.keep;
                }
                if (o != NONE && o >= g.out) o = NONE;
                if (o == NONE && !hold) continue;
                for (size_t j = 0; j < nx; ++j) {
                    const size_t tw = ax.size[j], eh = j > 0 ? std::min({ax.size[j - 1], tw, ax.overlap[j - 1]}) : 0;
                    const float* t = decoded[base + j].data() + (s * th + ly) * tw * 3;
                    const size_t uh = i > 0 ? ay.size[i - 1] : 0, lw = j > 0 ? ax.size[j - 1] : 0;
                    const float* up = vb ? decoded[base - nx + j].data() + (s * uh + uh - ev + ly) * tw * 3 : nullptr;
                    const float* left = eh ? decoded[base + j - 1].data() + ((s * th + ly) * lw + lw - eh) * 3 : nullptr;
                    const size_t kept = ax.kept(j);
                    for (size_t lx = 0; lx < kept; ++lx) {
                        const bool hb = lx < eh;
                        const float ph = hb ? static_cast<float>(lx) / static_cast<float>(eh) : 0.f, wah = 1.f - ph, wbh = ph;
                        const size_t X = ax.start[j] + lx;
                        for (size_t ch = 0; ch < 3; ++ch) {
                            float v = t[lx * 3 + ch];
                            if (vb) v = up[lx * 3 + ch] * wav + v * wbv;
                            if (hb) v = left[lx * 3 + ch] * wah + v * wbh;
                            if (prev) v = prev[X * 3 + ch] * wat + v * wbt;
                            if (hold) {
                                hold[X * 3 + ch] = v;
                                continue;
                            }
                            v = std::min(1.f, std::max(0.f, v));
                            const size_t at = ((o * Hp + Y) * W + X) * 3 + ch;
                            if (u8) u8[at] = round8(v);
                            if (f32) f32[at] = v;
                        }
                    }
                }
            }
        });
    };

    // The work, for the progress: rows x blocks
    double total = 0, work = 0;
    for (size_t u = 0; u < n_units; ++u) {
        const size_t t = u % per_clip;
        total += static_cast<double>((T * (ay.size[t / nx] / S) * (ax.size[t % nx] / S) + R + 1) * layers_);
    }

    // The tile-clips in order, in chunks of at most chunk_ (the blocks elsewhere: their units) as even as they go
    const size_t chunks = (n_units + chunk_units - 1) / chunk_units;
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        const size_t u0 = chunk * n_units / chunks, u1 = (chunk + 1) * n_units / chunks;
        // The chunk's tile-clips: clip, latent window, rows of x
        struct Unit {
            size_t clip, y0, x0, h, w, row, n, patch;                         // patch: its first row of proj_out
        };
        std::vector<Unit> ul;
        size_t rows = 0, patches = 0;
        for (size_t u = u0; u < u1; ++u) {
            const size_t c = u / per_clip, t = u % per_clip, i = t / nx, j = t % nx;
            Unit U{c, ay.start[i] / S, ax.start[j] / S, ay.size[i] / S, ax.size[j] / S, rows, 0, patches};
            U.n = T * U.h * U.w + R + 1;
            rows += U.n;
            patches += T * U.h * U.w;
            ul.push_back(U);
        }
        std::vector<std::pair<size_t, size_t>> row_unit(rows);                // row -> (unit, index in it)
        for (size_t k = 0; k < ul.size(); ++k)
            for (size_t r = 0; r < ul[k].n; ++r) row_unit[ul[k].row + r] = {k, r};
        std::vector<const Table*> rope(ul.size());
        for (size_t k = 0; k < ul.size(); ++k) rope[k] = &rope_of(T, ul[k].h, ul[k].w);

        // proj_in (fp32) of each latent, the registers, the zero token
        pool.run(rows, [&](size_t row) {
            const auto [k, r] = row_unit[row];
            const Unit& U = ul[k];
            float* o = x.data() + row * D;
            const size_t hw = U.h * U.w;
            if (r < T * hw) {
                float z[64];
                const size_t C = latent_, f = U.clip * g.step + r / hw, y = U.y0 + r / U.w % U.h, xx = U.x0 + r % U.w;
                for (size_t c = 0; c < C; ++c) z[c] = src.at(c, f, y, xx);
                for (size_t o_ = 0; o_ < D; ++o_) {
                    const float* w = proj_in_w_ + o_ * C;
                    float s = 0.f;
                    for (size_t c = 0; c < C; ++c) s += w[c] * z[c];
                    o[o_] = s + proj_in_b_[o_];
                }
            } else if (r < T * hw + R) {
                std::memcpy(o, registers_w_ + (r - T * hw) * D, D * sizeof(float));
            } else {
                std::fill(o, o + D, 0.f);
            }
        });
        mark(EMBED);

        // RMSNorm (its weight is in the next Linear) of the rows into xn
        const auto norm = [&] {
            pool.run((rows + ROWS - 1) / ROWS, [&](size_t job) {
                for (size_t row = job * ROWS; row < std::min(rows, job * ROWS + ROWS); ++row) {
#if CPU_TEXT_X86
                    if (fast) {
                        rms_bf16_avx512(x.data() + row * D, D, eps_, xn.data() + row * ldn);
                        continue;
                    }
#endif
                    const float* v = x.data() + row * D;
                    bf16_row(isa_, v, nullptr, rms_scale(v, D, eps_), xn.data() + row * ldn, D);
                }
            });
        };

        if (whole) {
            // The blocks elsewhere: the chunk's rows in, the rows after the last block out
            const auto block_done = [&] {
                work += static_cast<double>(rows);
                return !progress || progress(static_cast<int>(std::min(1000.0, std::floor(1000.0 * work / total))), 1000);
            };
            if (!block_runner_.run(x.data(), ul.size(), block_done)) return false;
            mark(ATTN);
        }
        for (const Block& B : blocks_) {
            if (whole) break;
            // Attention: qkv, q / k RMSNorm per head and RoPE, attention per tile-clip, out (x +=)
            norm();
            mark(NORMS);
            gemm(pool, isa_, rows, {{xn.data(), ldn, &B.qkv, qkv, 3 * D, false}});
            mark(QKV);
            if (fast) {
#if CPU_TEXT_X86
                // A job per tile-clip and head (q / k norm and RoPE in it), its output bf16 into xb
                pool.run(ul.size() * H, [&](size_t job) {
                    const size_t k = job / H, h = job % H;
                    const Unit& U = ul[k];
                    const float* q = qkv + U.row * 3 * D + h * hd;
                    head48_avx512(q, q + D, q + 2 * D, 3 * D, U.n, T * U.h * U.w, rope[k]->first.data(),
                                  rope[k]->second.data(), eps_, att_scale, xb.data() + U.row * ldx + h * hd, ldx);
                });
#endif
            } else {
                // q / k RMSNorm per head and RoPE, attention per tile-clip, its output bf16 into xb
                pool.run(rows, [&](size_t row) {
                    const auto [k, r] = row_unit[row];
                    const bool turn = r < T * ul[k].h * ul[k].w;
                    const float* cs = turn ? rope[k]->first.data() + r * half : nullptr;
                    const float* sn = turn ? rope[k]->second.data() + r * half : nullptr;
                    for (size_t h = 0; h < 2 * H; ++h) {                      // q heads, then k heads
                        float* v = qkv + row * 3 * D + h * hd;
                        const float s = rms_scale(v, hd, eps_);
                        for (size_t d = 0; d < hd; ++d) v[d] *= s;
                        if (turn) rotate(v, half, 0, half, cs, sn);
                    }
                });
                mark(QK);
                for (const Unit& U : ul) {
                    const float* q = qkv + U.row * 3 * D;
                    attention(pool, q, 3 * D, q + D, 3 * D, q + 2 * D, 3 * D, att + U.row * D, D, U.n, H, H, hd, att_scale,
                              false);
                }
                pool.run(rows, [&](size_t row) { bf16_row(isa_, att + row * D, nullptr, 1.f, xb.data() + row * ldx, D); });
            }
            mark(ATTN);
            gemm(pool, isa_, rows, {{xb.data(), ldx, &B.out, x.data(), D, true}});
            mark(ATTN_OUT);
            // SwiGLU: ff_in, value silu(gate), ff_out (x +=)
            norm();
            mark(NORMS);
            if (fast) {
#if CPU_TEXT_X86
                ff_in_swiglu(pool, rows, xn.data(), ldn, B.ff_in, xb.data(), ldx);
#endif
                mark(FF_IN);
            } else {
                gemm(pool, isa_, rows, {{xn.data(), ldn, &B.ff_in, wide.data(), 2 * F, false}});
                mark(FF_IN);
                pool.run((rows + ROWS - 1) / ROWS, [&](size_t job) {
                    for (size_t row = job * ROWS; row < std::min(rows, job * ROWS + ROWS); ++row) {
                        float* value = wide.data() + row * 2 * F;
                        sigmoid_row(isa_, value + F, F, true);
                        bf16_row(isa_, value, value + F, 1.f, xb.data() + row * ldx, F);
                    }
                });
                mark(SWIGLU);
            }
            gemm(pool, isa_, rows, {{xb.data(), ldx, &B.ff_out, x.data(), D, true}});
            mark(FF_OUT);
            work += static_cast<double>(rows);
            if (progress && !progress(static_cast<int>(std::min(1000.0, std::floor(1000.0 * work / total))), 1000))
                return false;
        }

        // LayerNorm of the latents' rows (its affine is in proj_out) as hi + lo bf16, proj_out in three GEMMs
        uint16_t* hi = xb.data();
        uint16_t* lo = xb.data() + patches * ldo;
        pool.run(patches, [&](size_t p) {
            size_t k = 0;
            while (k + 1 < ul.size() && ul[k + 1].patch <= p) ++k;
            const float* v = x.data() + (ul[k].row + p - ul[k].patch) * D;
            double sum = 0.0;
            for (size_t d = 0; d < D; ++d) sum += v[d];
            const double mean = sum / static_cast<double>(D);
            double sq = 0.0;
            for (size_t d = 0; d < D; ++d) sq += (v[d] - mean) * (v[d] - mean);
            const float m = static_cast<float>(mean);
            const float rstd = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps_)));
            for (size_t d = 0; d < D; ++d) {
                const float y = (v[d] - m) * rstd;
                const uint16_t b = to_bf16(y);
                hi[p * ldo + d] = b;
                lo[p * ldo + d] = to_bf16(y - bf16_to_f32(b));
            }
        });
        float* pix = wide.data();
        gemm(pool, isa_, patches, {{hi, ldo, &out_hi_, pix, P, false}});
        gemm(pool, isa_, patches, {{lo, ldo, &out_hi_add_, pix, P, true}});
        gemm(pool, isa_, patches, {{hi, ldo, &out_lo_, pix, P, true}});

        // Each latent's 3 x 4 x 16 x 16 values into its tile-clip's frames [slots][size_y][size_x][3] (the frames the
        // clips keep or hold; the others are dropped)
        for (size_t k = 0; k < ul.size(); ++k) decoded[u0 + k].resize(slots * ul[k].h * S * ul[k].w * S * 3);
        pool.run(patches, [&](size_t p) {
            size_t k = 0;
            while (k + 1 < ul.size() && ul[k + 1].patch <= p) ++k;
            const Unit& U = ul[k];
            const size_t pp = p - U.patch, f = pp / (U.h * U.w), r = pp / U.w % U.h, c = pp % U.w;
            const size_t sy = U.h * S, sx = U.w * S;
            float* dst = decoded[u0 + k].data();
            const float* v = pix + p * P;
            for (size_t ft = 0; ft < TS; ++ft) {
                const ptrdiff_t s = g.slot(f * TS + ft, TS);
                if (s < 0) continue;
                for (size_t ch = 0; ch < out_; ++ch)
                    for (size_t py = 0; py < S; ++py) {
                        float* d = dst + ((static_cast<size_t>(s) * sy + r * S + py) * sx + c * S) * 3 + ch;
                        const float* e = v + ((ch * TS + ft) * S + py) * S;
                        for (size_t px = 0; px < S; ++px) d[px * 3] = e[px];
                    }
            }
        });
        mark(PROJ_OUT);

        // Stitch the tile rows this chunk completed; a row's upper neighbours are not needed after it, nor a clip's
        // last row after it
        while (next_row < g.clips * ny) {
            const size_t c = next_row / ny, i = next_row % ny;
            if (c * per_clip + (i + 1) * nx > u1) break;
            stitch(c, i);
            const auto release = [&](size_t row) {
                for (size_t j = 0; j < nx; ++j) std::vector<float>().swap(decoded[c * per_clip + row * nx + j]);
            };
            if (i > 0) release(i - 1);
            if (i + 1 == ny) release(i);
            ++next_row;
        }
        mark(STITCH);
    }
    return true;
}

}  // namespace open_diffusion::h3v

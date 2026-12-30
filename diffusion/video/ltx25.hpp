// LTX-2.5's per-request inputs on the host: the video's RoPE table (ltx25_pipeline.rope_table), written into the
// schedule's ROPE buffer once per request. Everything else LTX-2.5 needs per step (MOD, DT) comes from the schedule's
// init files: the model is distilled to a fixed grid of 8 sigmas.
#pragma once

#include "schedule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace open_diffusion::ltx25 {

constexpr int kRopeRow = 4096;   // bf16 values a token's row holds: two elements of [cos 1024 | sin 1024]
constexpr int kRopePairs = 2048; // rotated pairs a row: 2 identity pairs, then 682 per axis (t, h, w) interleaved
constexpr int kRopeK = 682;
constexpr int kRopePad = kRopePairs - 3 * kRopeK;
constexpr int kVaeTime = 8;      // frames a latent frame holds (the first holds one: the VAE's causal first frame)
constexpr int kVaeSpace = 32;    // pixels a latent pixel spans
constexpr double kBaseSeconds = 20.0, kBasePixels = 2048.0;

// The table of a video of `frames` frames (1 + 8 k) at width x height (multiples of 32) and `fps`, as bf16 bits
// [rows][4096], rows past the video's tokens zero; freq_bits: the model's 682 frequencies F_k as float32 bits (the
// schedule's inputs "rope" "freq_bits"). Token r = (f, y, x) row-major; its position along each axis is the midpoint of
// its span as a fraction of the base size, u_t = (max(0, 8 f - 7) + 8 f + 1) / (40 fps), u_h = (32 y + 16) / 2048,
// u_w = (32 x + 16) / 2048 (float64); pair 2 + 3 k + a turns by (2 u_a - 1) F_k (float64), pairs 0 and 1 not at all.
// Element e of a row holds cos of pairs 1024 e .. 1024 e + 1023, then their sin: float64 cos / sin rounded to float32,
// then to bf16 (round to nearest even both times), as ltx25_pipeline.rope_table writes them bit for bit.
inline std::vector<uint16_t> rope_table(int frames, int height, int width, double fps, size_t rows,
                                        const std::vector<uint32_t>& freq_bits) {
    if (freq_bits.size() != static_cast<size_t>(kRopeK)) throw std::runtime_error("the RoPE needs 682 frequencies");
    if (frames < 1 || (frames - 1) % kVaeTime || height % kVaeSpace || width % kVaeSpace || !(fps > 0.0))
        throw std::runtime_error("unsupported video for the RoPE table");
    const int lat_frames = (frames - 1) / kVaeTime + 1, gh = height / kVaeSpace, gw = width / kVaeSpace;
    const size_t tokens = static_cast<size_t>(lat_frames) * gh * gw;
    if (rows < tokens) throw std::runtime_error("the video's tokens do not fit the RoPE table's rows");
    std::vector<double> freq(kRopeK);
    for (int k = 0; k < kRopeK; ++k) {
        float f;
        std::memcpy(&f, &freq_bits[static_cast<size_t>(k)], 4);
        freq[static_cast<size_t>(k)] = f;
    }

    // Each axis's turns depend on that axis's index alone: cos and sin of an index's 682 angles, bf16 bits
    const auto axis = [&](int count, const auto& fraction) {
        std::vector<uint16_t> cs(static_cast<size_t>(count) * kRopeK * 2);
        for (int i = 0; i < count; ++i) {
            const double scale = 2.0 * fraction(i) - 1.0;
            for (int k = 0; k < kRopeK; ++k) {
                const double angle = scale * freq[static_cast<size_t>(k)];
                cs[(static_cast<size_t>(i) * kRopeK + k) * 2] = schedule::bf16_bits(static_cast<float>(std::cos(angle)));
                cs[(static_cast<size_t>(i) * kRopeK + k) * 2 + 1] = schedule::bf16_bits(static_cast<float>(std::sin(angle)));
            }
        }
        return cs;
    };
    const double denominator = 2.0 * kBaseSeconds * fps;
    const auto ct = axis(lat_frames, [&](int f) {
        const long long start = std::max(0LL, static_cast<long long>(kVaeTime) * f + 1 - kVaeTime);
        const long long end = static_cast<long long>(kVaeTime) * f + 1;
        return static_cast<double>(start + end) / denominator;
    });
    const auto ch = axis(gh, [&](int y) { return (kVaeSpace * static_cast<double>(y) + kVaeSpace / 2.0) / kBasePixels; });
    const auto cw = axis(gw, [&](int x) { return (kVaeSpace * static_cast<double>(x) + kVaeSpace / 2.0) / kBasePixels; });

    // Rows: pair p of element e = p / 1024 at column 2048 e + p % 1024 (cos) and 2048 e + 1024 + p % 1024 (sin)
    const uint16_t one = schedule::bf16_bits(1.f);
    std::vector<uint16_t> out(rows * kRopeRow, 0);
    for (int f = 0; f < lat_frames; ++f)
        for (int y = 0; y < gh; ++y)
            for (int x = 0; x < gw; ++x) {
                uint16_t* row = out.data() + ((static_cast<size_t>(f) * gh + y) * gw + x) * kRopeRow;
                const uint16_t* by[3] = {ct.data() + static_cast<size_t>(f) * kRopeK * 2,
                                         ch.data() + static_cast<size_t>(y) * kRopeK * 2,
                                         cw.data() + static_cast<size_t>(x) * kRopeK * 2};
                for (int p = 0; p < kRopePairs; ++p) {
                    uint16_t c = one, s = 0;
                    if (p >= kRopePad) {
                        const int k = (p - kRopePad) / 3, a = (p - kRopePad) % 3;
                        c = by[a][static_cast<size_t>(k) * 2];
                        s = by[a][static_cast<size_t>(k) * 2 + 1];
                    }
                    const size_t e = static_cast<size_t>(p) / 1024, j = static_cast<size_t>(p) % 1024;
                    row[e * 2048 + j] = c;
                    row[e * 2048 + 1024 + j] = s;
                }
            }
    return out;
}

} // namespace open_diffusion::ltx25

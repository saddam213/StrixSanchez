// MiniMax-H3-Image: the per-request element of dit_ew's qk run (EW_ROPE=h3), the counterpart of
// kernels/open_kernels/designs/dit_ew/make_test.py's h3_rope_request. The host writes it into every block's qk run
// before an image (the schedule's inputs "rope"): the image's grid width and its RoPE angles depend on the prompt's
// length L and the image's latent size Hl x Wl (px / 16).
//
// Layout (fp32 words, zeros after): 0 grid_w = Wl / 2 (an int32), 1-15 spare; then cos[16], sin[16] of L f (the image
// rows' time), of o_h f and of o_w f (the image axes' first token), and of 2^k D f for k < 9 (the BIT tables of the
// token step D). f are the model's float32 inv_freq bit for bit; s = sqrt(Hl Wl), D = 64 / s,
// o_h = 16 (1 - Hl / s), o_w = 16 (1 - Wl / s); angles in double, rounded to float once.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace open_diffusion::h3 {

// torch's float32 1 / 10000 ** (arange(0, 32, 2) / 32) (the model's rope.inv_freq), bit for bit
inline constexpr uint32_t kInvFreqBits[16] = {
    0x3f800000, 0x3f0ff59a, 0x3ea1e89b, 0x3e361887, 0x3dcccccd, 0x3d6655c2, 0x3d0186e3, 0x3c91ad39,
    0x3c23d70a, 0x3bb8449c, 0x3b4f3e38, 0x3ae91528, 0x3a83126f, 0x3a136a16, 0x39a5cb60, 0x393a7753,
};
inline constexpr int kStepBitTables = 9;                       // BIT tables of 2^k D f, k < 9
inline constexpr size_t kRequestWords = 16 + 3 * 32 + 32 * kStepBitTables;

// The request element as `slots` bf16 slots (the fp32 words as raw bits, zeros after).
inline std::vector<uint16_t> rope_request(int prompt_tokens, int latent_h, int latent_w, size_t slots) {
    double f[16];
    for (int j = 0; j < 16; ++j) {
        float v;
        std::memcpy(&v, &kInvFreqBits[j], 4);
        f[j] = static_cast<double>(v);
    }
    const double s = std::sqrt(static_cast<double>(latent_h) * static_cast<double>(latent_w));
    const double o_h = 16.0 * (1.0 - latent_h / s), o_w = 16.0 * (1.0 - latent_w / s), d = 64.0 / s;
    std::vector<float> tab(kRequestWords, 0.f);
    size_t at = 16;
    const auto put = [&](double p) {
        for (int j = 0; j < 16; ++j) tab[at + j] = static_cast<float>(std::cos(p * f[j]));
        for (int j = 0; j < 16; ++j) tab[at + 16 + j] = static_cast<float>(std::sin(p * f[j]));
        at += 32;
    };
    put(static_cast<double>(prompt_tokens));
    put(o_h);
    put(o_w);
    for (int k = 0; k < kStepBitTables; ++k) put(std::ldexp(d, k));
    const int32_t grid_w = latent_w / 2;
    std::memcpy(tab.data(), &grid_w, 4);
    std::vector<uint16_t> out(slots, 0);
    std::memcpy(out.data(), tab.data(), std::min(tab.size() * 4, slots * 2));
    return out;
}

}  // namespace open_diffusion::h3

// MiniMax-H3-Video: the per-request element of dit_ew's qk run (EW_ROPE=h3v), the counterpart of
// kernels/open_kernels/designs/dit_ew/make_test.py's h3v_rope_request. The host writes it into every block's qk run
// before a video (the schedule's inputs "rope"): the rows' RoPE positions depend on the prompt's length L, the video's
// latent frames F and latent size Hl x Wl (px / 16), and its audio latents A. One dispatch turns all three row ranges
// [text n_txt | audio segment seg (its 2 A rows at the end) | video].
//
// Layout (752 words, zeros after): int32 words 0-15 = grid_w = Wl / 2, grid_h = Hl / 2, tokens per frame, F, A,
// P = seg - 2 A (the segment's padding rows, before its audio rows), n_txt, a0 = n_txt + P (the first audio row),
// v0 = n_txt + seg (the first video row), N = F tokens per frame, L, then zeros; from word 16 fp32 cos[16], sin[16] of
// p f for p = L (LT), o_h (BH), o_w (BW), o_w + (grid_w - 1) D (BWR: the right channel's w), 2^k D (DBIT, k < 9),
// 2^k 85 / 3 (FBIT, k < 5: five-latent chunks of 17 frames at 5 / 3 a frame), 5 S5[m] / 3 (FS5, S5 = 0, 1, 5, 9, 13:
// the pixel frames before latent frame m of a chunk). f are the model's float32 inv_freq bit for bit (h3.hpp's);
// s = sqrt(Hl Wl), D = 64 / s, o_h = 16 (1 - Hl / s), o_w = 16 (1 - Wl / s); angles in double, rounded to float once.
#pragma once

#include "h3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace open_diffusion::h3v {

inline constexpr size_t kRequestWords = 752;

// A: the audio latents of a video of `frames` frames, round(frames 40 / 24) = round(5 frames / 3) (17 n + 5 frames
// never tie).
inline int audio_latents(int frames) { return (5 * frames + 1) / 3; }

// The audio segment's rows: the 2 A audio rows rounded up to 512 (the planner's default; a schedule may give its own).
inline int audio_segment(int audio_latents) { return std::max(512, (2 * audio_latents + 511) / 512 * 512); }

// The request element as `slots` bf16 slots (the fp32 / int32 words as raw bits, zeros after); seg 0: audio_segment.
inline std::vector<uint16_t> rope_request(int prompt_tokens, int latent_frames, int latent_h, int latent_w,
                                          int audio_latents, int n_txt, int seg, size_t slots) {
    double f[16];
    for (int j = 0; j < 16; ++j) {
        float v;
        std::memcpy(&v, &h3::kInvFreqBits[j], 4);
        f[j] = static_cast<double>(v);
    }
    const int gw = latent_w / 2, gh = latent_h / 2, tpf = gw * gh;
    if (seg <= 0) seg = audio_segment(audio_latents);
    const int padding = seg - 2 * audio_latents;
    const double s = std::sqrt(static_cast<double>(latent_h) * static_cast<double>(latent_w));
    const double o_h = 16.0 * (1.0 - latent_h / s), o_w = 16.0 * (1.0 - latent_w / s), d = 64.0 / s;
    std::vector<float> tab(kRequestWords, 0.f);
    const int32_t head[16] = {gw, gh, tpf, latent_frames, audio_latents, padding, n_txt, n_txt + padding, n_txt + seg,
                              latent_frames * tpf, prompt_tokens, 0, 0, 0, 0, 0};
    std::memcpy(tab.data(), head, sizeof(head));
    size_t at = 16;
    const auto put = [&](double p) {
        for (int j = 0; j < 16; ++j) tab[at + j] = static_cast<float>(std::cos(p * f[j]));
        for (int j = 0; j < 16; ++j) tab[at + 16 + j] = static_cast<float>(std::sin(p * f[j]));
        at += 32;
    };
    put(static_cast<double>(prompt_tokens));
    put(o_h);
    put(o_w);
    put(o_w + (gw - 1) * d);
    for (int k = 0; k < 9; ++k) put(std::ldexp(d, k));
    for (int k = 0; k < 5; ++k) put(std::ldexp(85.0, k) / 3.0);
    const int s5[5] = {0, 1, 5, 9, 13};
    for (int m = 0; m < 5; ++m) put(5.0 * s5[m] / 3.0);
    std::vector<uint16_t> out(slots, 0);
    std::memcpy(out.data(), tab.data(), std::min(tab.size() * 4, slots * 2));
    return out;
}

}  // namespace open_diffusion::h3v

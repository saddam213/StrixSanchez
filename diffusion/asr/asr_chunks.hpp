// The pieces of long audio for the speech recognizers that take it a piece at a time: every plan cuts at a pause (a
// stretch of low energy near the longest piece a model takes), never at a fixed position, so no word is cut in two.
// A piece is [first, second) in samples; the pieces follow each other with no gap and no overlap, so a piece's start
// is the offset of its words' and segments' times.
//   pause_pieces   qwen_asr's split_audio_into_chunks: Qwen3 ASR, Granite, Canary
//   quiet_chunks   audio.cpp's plan_quiet_energy_audio_chunks: Cohere Transcribe (both), GigaAM (as audio.cpp cuts them)
//   fixed_chunks   audio.cpp's plan_audio_chunks, what Granite, Canary and Qwen3 ASR had: with STRIXFLOW_<MODEL>_CHUNKS=fixed
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace open_diffusion::asr {

// Audio of up to `limit` samples is one piece. Longer audio is cut as qwen_asr.inference.utils.split_audio_into_chunks
// cuts it: the target is `limit` less the search span `expand`, the cut is at the quietest sample of the quietest
// `win` samples (the smallest sum of |x|, the first on ties) within `expand` of the target. No piece is longer than
// `limit` or shorter than `limit - 2 expand` but the last.
inline std::vector<std::pair<size_t, size_t>> pause_pieces(const std::vector<float>& audio, size_t limit, size_t expand, size_t win) {
    const size_t total = audio.size(), target = limit - expand;
    std::vector<std::pair<size_t, size_t>> pieces;
    size_t start = 0;
    while (total - start > limit) {
        const size_t cut = start + target, left = cut - expand, right = std::min(total, cut + expand);
        double sum = 0.0;
        for (size_t i = left; i < left + win; ++i) sum += std::fabs(audio[i]);
        double best = sum;
        size_t at = left;
        for (size_t i = left + 1; i + win <= right; ++i) {
            sum += std::fabs(audio[i + win - 1]) - std::fabs(audio[i - 1]);
            if (sum < best) {
                best = sum;
                at = i;
            }
        }
        size_t boundary = at;
        for (size_t i = at; i < at + win; ++i)
            if (std::fabs(audio[i]) < std::fabs(audio[boundary])) boundary = i;
        boundary = std::min(std::max(boundary, start + 1), total);
        pieces.emplace_back(start, boundary);
        start = boundary;
    }
    pieces.emplace_back(start, total);
    return pieces;
}

// pause_pieces at 16 kHz with qwen_asr's search: 5 s each side of the target, windows of 100 ms
inline std::vector<std::pair<size_t, size_t>> pause_pieces(const std::vector<float>& audio, double limit_seconds) {
    return pause_pieces(audio, static_cast<size_t>(limit_seconds * 16000), 5 * 16000, 1600);
}

// plan_quiet_energy_audio_chunks (audio.cpp chunking.cpp): spans of at most `chunk` samples, each cut at the quietest
// window of `window` samples (RMS, windows a `window` apart, the first on ties) in the last `context` of the chunk
inline std::vector<std::pair<int64_t, int64_t>> quiet_chunks(const std::vector<float>& x, int64_t chunk, int64_t context, int64_t window) {
    const int64_t total = static_cast<int64_t>(x.size());
    std::vector<std::pair<int64_t, int64_t>> out;
    int64_t index = 0;
    while (index < total) {
        if (index + chunk >= total) {
            out.emplace_back(index, total);
            break;
        }
        const int64_t s0 = std::max(index, index + chunk - context), s1 = std::min(index + chunk, total);
        int64_t split = index + chunk;
        if (s1 > s0) {
            if (s1 - s0 <= window) {
                split = (s0 + s1) / 2;
            } else {
                float best = std::numeric_limits<float>::infinity();
                const int64_t upper = s1 - s0 - window;
                for (int64_t i = 0; i < upper; i += window) {
                    double sum = 0.0;
                    for (int64_t j = 0; j < window; ++j) {
                        const float v = x[static_cast<size_t>(s0 + i + j)];
                        sum += static_cast<double>(v) * static_cast<double>(v);
                    }
                    const float e = std::sqrt(static_cast<float>(sum / static_cast<double>(window)));
                    if (e < best) {
                        best = e;
                        split = s0 + i;
                    }
                }
            }
        }
        split = std::max<int64_t>(index + 1, std::min<int64_t>(split, total));
        out.emplace_back(index, split);
        index = split;
    }
    return out;
}

// plan_audio_chunks: spans of `chunk` samples from the start, whatever is spoken at the cuts
template <typename T>
std::vector<std::pair<T, T>> fixed_chunks(T total, T chunk) {
    std::vector<std::pair<T, T>> out;
    for (T s = 0; s < total; s += chunk) out.emplace_back(s, std::min(total, s + chunk));
    return out;
}

// A last piece shorter than `least` samples takes what it lacks from the piece before it (the front end needs a frame).
template <typename T>
void pad_last_piece(std::vector<std::pair<T, T>>& pieces, T least) {
    if (pieces.size() > 1 && pieces.back().second - pieces.back().first < least) {
        const T transfer = least - (pieces.back().second - pieces.back().first);
        pieces.back().first -= transfer;
        pieces[pieces.size() - 2].second -= transfer;
    }
}

// STRIXFLOW_<MODEL>_CHUNKS=fixed (`variable` is the whole name): the fixed cuts a model had, for comparisons
inline bool fixed_chunks_wanted(const char* variable) {
    const char* v = std::getenv(variable);
    return v && std::strcmp(v, "fixed") == 0;
}

}  // namespace open_diffusion::asr

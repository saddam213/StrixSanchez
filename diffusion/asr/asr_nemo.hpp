// What the NeMo-style speech recognizers share (Cohere Transcribe, the FastConformer models): NeMo's log-mel front end
// (audio.cpp's NemoMelFrontend: dither, pre-emphasis, a centred STFT of a symmetric Hann window with zero padding, Slaney
// mel filters, log(x + 2^-24), each feature normalized over the valid frames) and the depthwise-striding convolution
// subsampling (dw_striding: a 3 x 3 convolution of stride 2 from one channel, then twice a depthwise 3 x 3 of stride 2
// and a pointwise convolution, each with its activation; the channels and frequencies flattened into one Linear), which
// divides the frames by 8.
//
// The encoders run on a window's valid frames only: everything past them is masked to zero in audio.cpp's graphs (the
// features, each subsampling stage, the convolution module's input) or masked out of the attention, so their rows never
// reach a valid one.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "asr_impl.hpp"
#include "cpu_text.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace asr {

struct NemoMel {
    size_t mels = 128, n_fft = 512, win = 400, hop = 160;
    float preemphasis = 0.97f;
    float dither = 0.f;
    enum Dither { kNone, kBoxMuller16, kNormal } dither_mode = kNone;
    int sample_rate = 16000;
    bool precise_window = false;      // the Hann window's cosine in long double (audio.cpp's SymmetricPrecise), else float
    bool norm_f64 = false;            // the per-feature moments in double (PerBinF64), else float sums (PerBinF32)
    std::vector<float> window;        // the checkpoint's window [win] (else computed)
    std::vector<float> bank;          // the checkpoint's filter bank [mels][n_fft / 2 + 1] (else Slaney's, computed)
};

// NeMo's normalized log-mel features of 16 kHz audio, time-major [valid][mels]; *valid = samples / hop (the frames past
// them are zero in audio.cpp's tensors and are not returned).
std::vector<float> nemo_log_mel(const std::vector<float>& audio, const NemoMel& c, cpu_text::Pool& pool, size_t* valid);

// The dw_striding subsampling with its weights from the GGUF.
struct DwStriding {
    size_t C = 256, mels = 128, out = 0;
    bool silu = true;                 // the activation: SiLU (Cohere) or ReLU (NeMo's FastConformer)
    std::vector<float> w0, b0;        // [C][3][3], [C]
    struct Stage {
        std::vector<float> dw, db;    // [C][3][3], [C]
        PackedLinear pw;              // [C, C]
    } stage[2];
    PackedLinear linear;              // [out, C mels / 8]
    // names: the five convolutions' prefixes (".weight", ".bias") in order, and the Linear's
    void load(const gguf::File& g, const std::vector<std::string>& convs, const std::string& linear, size_t channels,
              size_t mel_bins, size_t width, bool silu_act);
    // features [frames][mels] -> [ceil(frames / 8)][out] (*rows)
    std::vector<float> run(const std::vector<float>& features, size_t frames, cpu_text::Pool& pool, cpu_text::Isa isa,
                           size_t* rows) const;
};

}  // namespace asr
}  // namespace open_diffusion

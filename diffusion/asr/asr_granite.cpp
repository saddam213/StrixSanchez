// IBM Granite Speech 5.0 470M TurboCTC (audio.cpp's granite5asr) from its GGUF: the model's processor (a log-mel of 80
// HTK bins from a 512-point STFT of 400-sample Hann windows, floored at its maximum less 8, / 4 + 1, with first-order
// deltas, two frames stacked: 320 values at 50 a second), the Conformer encoder of granite_encoder.py (16 layers at
// 1024: a half-step feed forward, block-local self attention over blocks of 128 frames with Shaw relative positions,
// the convolution module (GLU, depthwise convolution of 7 with its batch norm folded, SiLU), a second half-step feed
// forward and a LayerNorm; layers 0 and 1 halve the frames with a stride-2 convolution and a mean-pooled residual;
// after layer 8 the CTC head's softmax goes back in through out_mid), the CTC head and greedy CTC with audio.cpp's
// word rules (ctc_timestamps.h): words on the 80 ms grid, a punctuation piece written onto its word, the greedy
// probability's geometric mean as its confidence. Audio longer than 30 s in pieces of up to 30 s cut at a pause (asr_chunks.hpp).
//
// Where it runs: the GEMMs (every Linear of the layers, the input projection, the CTC head and out_mid) on the NPU when
// the Granite-NPU2 kernel set is there (asr_npu.cpp), else the CPU's; the front end, the LayerNorms, the
// activations, the attention (its relative-position term is a per-query bias of the scores that dit_fa has no input
// for: asr.hpp / README) and the depthwise convolution on the CPU, in fp32.
#include "asr.hpp"
#include "asr_chunks.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"

#include "audio_frontend.hpp"
#include "engine.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

using cpu_text::avector;

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// ctc_timestamps.h leading_symbol / punctuation_only_piece
bool leading_symbol(uint32_t code) {
    if (code == '"' || code == '$' || code == '(' || code == '[' || code == '{') return true;
    if (code == 0x00A3 || code == 0x00A5 || code == 0x00AB || code == 0x00BB || code == 0x2039 || code == 0x203A) return true;
    return (code >= 0x2018 && code <= 0x201F) || (code >= 0x20A0 && code <= 0x20CF) || (code >= 0x300C && code <= 0x300F);
}

bool punctuation_only_piece(const std::string& text) {
    bool saw_mark = false, saw_leading = false;
    size_t index = 0;
    while (index < text.size()) {
        const auto lead = static_cast<unsigned char>(text[index]);
        uint32_t code = 0;
        size_t width = 1;
        if (lead < 0x80) code = lead;
        else if ((lead & 0xE0) == 0xC0 && index + 1 < text.size()) code = (lead & 0x1F) << 6 | (static_cast<unsigned char>(text[index + 1]) & 0x3F), width = 2;
        else if ((lead & 0xF0) == 0xE0 && index + 2 < text.size())
            code = (lead & 0x0F) << 12 | (static_cast<unsigned char>(text[index + 1]) & 0x3F) << 6 | (static_cast<unsigned char>(text[index + 2]) & 0x3F), width = 3;
        else if ((lead & 0xF8) == 0xF0 && index + 3 < text.size())
            code = (lead & 0x07) << 18 | (static_cast<unsigned char>(text[index + 1]) & 0x3F) << 12 |
                   (static_cast<unsigned char>(text[index + 2]) & 0x3F) << 6 | (static_cast<unsigned char>(text[index + 3]) & 0x3F), width = 4;
        else return false;
        index += width;
        if (code == ' ' || code == '\t') continue;
        const bool ascii_word = code < 128 && (std::isalnum(static_cast<int>(code)) || code == '\'');
        const bool letter = (code >= 0x00C0 && code <= 0x024F) || (code >= 0x3040 && code <= 0x30FF) || (code >= 0x3400 && code <= 0x9FFF) ||
                            (code >= 0xAC00 && code <= 0xD7AF) || (code >= 0xFF10 && code <= 0xFF19) || (code >= 0xFF21 && code <= 0xFF3A) ||
                            (code >= 0xFF41 && code <= 0xFF5A);
        if (ascii_word || letter) return false;
        if (leading_symbol(code)) {
            saw_leading = true;
            continue;
        }
        saw_mark = true;
    }
    return saw_mark && !saw_leading;
}

}  // namespace

namespace {

class CpuGemms final : public GraniteGemms {
public:
    CpuGemms(cpu_text::Pool& pool) : pool_(pool), isa_(cpu_text::best_isa()) {}
    void run(const std::string&, const cpu_text::Linear& L, size_t rows, const uint16_t* x, size_t ldx, float* y, size_t ldy) override {
        cpu_text::Linear nb = L;
        nb.b = nullptr;
        cpu_text::gemm(pool_, isa_, rows, {{x, ldx, &nb, y, ldy, false}});
    }
    bool npu() const override { return false; }

private:
    cpu_text::Pool& pool_;
    cpu_text::Isa isa_;
};

struct Norm {
    std::vector<float> w, b;
};

struct GLayer {
    Norm ff1n, attn, conv, ff2n, out;
    PackedLinear ff1a, ff1b, qkv, o, pw1, pw2, ff2a, ff2b;
    std::vector<float> rel;                       // [2 max + 1][head_dim]
    std::vector<float> dw, dwb;                   // [channels][kernel] with the batch norm folded, [channels]
    bool sub = false;
};

class Granite final : public Engine {
public:
    Granite(std::shared_ptr<const gguf::File> gp, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
            const MakeTokenizer& make_tokenizer, const Options&)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const auto text = [&](const char* name) {
            const std::vector<char> b = g.file(name);
            return std::string(b.begin(), b.end());
        };
        const json cfg = json::parse(text("config.json"));
        const json& e = cfg.at("encoder_config");
        D_ = e.at("hidden_size").get<size_t>();
        F_ = e.at("intermediate_size").get<size_t>();
        H_ = e.at("num_attention_heads").get<size_t>();
        hd_ = e.at("head_dim").get<size_t>();
        ctx_ = e.at("context_size").get<size_t>();
        maxpos_ = e.at("max_position_embeddings").get<size_t>();
        kernel_ = e.at("conv_kernel_size").get<size_t>();
        C_ = D_ * e.at("conv_expansion_factor").get<size_t>();
        layers_n_ = e.at("num_hidden_layers").get<size_t>();
        mels_ = e.at("num_mel_bins").get<size_t>();
        vocab_ = cfg.at("vocab_size").get<size_t>();
        if (H_ * hd_ != D_ || kernel_ % 2 == 0 || mels_ != 80)
            throw std::runtime_error("granite: an unsupported configuration");
        std::vector<size_t> sub = {0, 1};
        if (e.contains("subsample_layers")) sub = e.at("subsample_layers").get<std::vector<size_t>>();
        if (sub.size() > 3) throw std::runtime_error("granite: too many subsampling layers");
        tok_ = make_tokenizer(text("tokenizer.json"));
        // the input projection, the layers, the heads
        in_ = linear(g, "encoder.input_linear.weight", D_, 2 * 2 * mels_, "encoder.input_linear.bias");
        for (size_t l = 0; l < layers_n_; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            GLayer L;
            const auto norm = [&](const std::string& n) { return Norm{g.floats(p + n + ".weight", D_), g.floats(p + n + ".bias", D_)}; };
            L.ff1n = norm("norm_feed_forward1");
            L.attn = norm("norm_self_att");
            L.conv = norm("norm_conv");
            L.ff2n = norm("norm_feed_forward2");
            L.out = norm("norm_out");
            L.ff1a = linear(g, p + "feed_forward1.linear1.weight", F_, D_, p + "feed_forward1.linear1.bias");
            L.ff1b = linear(g, p + "feed_forward1.linear2.weight", D_, F_, p + "feed_forward1.linear2.bias");
            L.ff2a = linear(g, p + "feed_forward2.linear1.weight", F_, D_, p + "feed_forward2.linear1.bias");
            L.ff2b = linear(g, p + "feed_forward2.linear2.weight", D_, F_, p + "feed_forward2.linear2.bias");
            std::vector<float> w = g.floats(p + "self_attn.q_proj.weight", D_ * D_);
            const std::vector<float> k = g.floats(p + "self_attn.k_proj.weight", D_ * D_), v = g.floats(p + "self_attn.v_proj.weight", D_ * D_);
            w.insert(w.end(), k.begin(), k.end());
            w.insert(w.end(), v.begin(), v.end());
            L.qkv = PackedLinear(w, 3 * D_, D_);
            L.o = linear(g, p + "self_attn.o_proj.weight", D_, D_, p + "self_attn.o_proj.bias");
            L.rel = g.floats(p + "self_attn.rel_pos_emb.weight", (2 * maxpos_ + 1) * hd_);
            L.pw1 = linear(g, p + "conv.pointwise_lin1.weight", 2 * C_, D_, p + "conv.pointwise_lin1.bias");
            L.pw2 = linear(g, p + "conv.pointwise_lin2.weight", D_, C_, p + "conv.pointwise_lin2.bias");
            const std::vector<float> dw = g.floats(p + "conv.depthwise_conv.weight", C_ * kernel_);
            const std::vector<float> gam = g.floats(p + "conv.norm.weight", C_), bet = g.floats(p + "conv.norm.bias", C_);
            const std::vector<float> mean = g.floats(p + "conv.norm.running_mean", C_), var = g.floats(p + "conv.norm.running_var", C_);
            L.dw.resize(C_ * kernel_);
            L.dwb.resize(C_);
            for (size_t c = 0; c < C_; ++c) {
                const float s = gam[c] / std::sqrt(var[c] + 1e-5f);
                L.dwb[c] = bet[c] - mean[c] * s;
                for (size_t t = 0; t < kernel_; ++t) L.dw[c * kernel_ + t] = dw[c * kernel_ + t] * s;
            }
            L.sub = std::find(sub.begin(), sub.end(), l) != sub.end();
            layers_.push_back(std::move(L));
        }
        out_ = linear(g, "encoder.out.weight", vocab_, D_, "encoder.out.bias");
        out_mid_ = linear(g, "encoder.out_mid.weight", D_, vocab_, "encoder.out_mid.bias");
        frame_samples_ = 160 * 2;
        for (size_t i = 0; i < sub.size(); ++i) frame_samples_ *= 2;
        // the text of each piece and the special pieces
        piece_.resize(vocab_);
        special_.assign(vocab_, 0);
        for (size_t id = 0; id < vocab_; ++id) {
            const std::string t = tok_.token(static_cast<int32_t>(id));
            special_[id] = t.size() >= 4 && t.compare(0, 2, "<|") == 0 && t.compare(t.size() - 2, 2, "|>") == 0;
            piece_[id] = special_[id] ? std::string() : tok_.decode({static_cast<int32_t>(id)});
        }
        const int32_t blank = tok_.id("<|blank|>");
        blank_ = blank >= 0 ? blank : 0;
        info_.model = "granite";
        info_.sample_rate = 16000;
        info_.window_seconds = 30;
        info_.flags = kTimestamps;
        info_.languages = "en";
        info_.default_language = "en";
        if (timing()) std::fprintf(stderr, "  timing granite: the CPU parts loaded, %.2f s\n", since(t0));
        if (kernels) gemms_ = make_granite_npu(g, std::move(kernels), device, pool_);
        else gemms_ = std::make_unique<CpuGemms>(pool_);
        if (timing()) std::fprintf(stderr, "  timing granite: loaded, %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return gemms_->npu(); }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        Result result;
        result.language = "en";
        // pieces of up to 30 s cut at a pause (STRIXFLOW_GRANITE_CHUNKS=fixed: audio.cpp's fixed 30 s chunks); a
        // piece's start is the offset of its words' times
        const size_t total = audio.size();
        std::vector<std::pair<size_t, size_t>> pieces;
        if (fixed_chunks_wanted("STRIXFLOW_GRANITE_CHUNKS")) pieces = fixed_chunks<size_t>(total, 30 * 16000);
        else if (total > 0) pieces = pause_pieces(audio, 30.0);
        const size_t count = pieces.size();
        for (size_t c = 0; c < count; ++c) {
            if (progress && !progress("window", static_cast<int>(c), static_cast<int>(count))) throw Cancelled();
            const size_t start = pieces[c].first, n = pieces[c].second - start;
            const std::vector<float> clip(audio.begin() + static_cast<std::ptrdiff_t>(start), audio.begin() + static_cast<std::ptrdiff_t>(start + n));
            std::string text;
            std::vector<Word> words;
            transcribe_clip(clip, start, total, text, words, result);
            text = trim(text);
            if (!text.empty()) {
                if (!result.text.empty() && result.text.back() != ' ' && text.front() != ' ') result.text += ' ';
                result.text += text;
            }
            double seg_end = static_cast<double>(start + n) / 16000;
            result.segments.push_back({text, static_cast<double>(start) / 16000, seg_end});
            result.words.insert(result.words.end(), words.begin(), words.end());
            ++result.windows;
        }
        if (!request.timestamps) result.words.clear();
        return result;
    }

private:
    // ---- the processor (processing_ctc_conformer.py _frontend)
    std::vector<float> features(std::vector<float> x, size_t* rows) {
        constexpr size_t n_fft = 512, win = 400, hop = 160, bins = n_fft / 2 + 1;
        const size_t M = mels_;
        if (fb_.empty()) {
            // torchaudio melscale_fbanks(257, 0, 8000, 80, 16000, norm None, htk): [bins][mels]
            const auto mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
            const auto hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
            std::vector<double> f_pts(M + 2);
            const double m0 = mel(0.0), m1 = mel(8000.0);
            for (size_t i = 0; i < M + 2; ++i) f_pts[i] = hz(m0 + (m1 - m0) * static_cast<double>(i) / static_cast<double>(M + 1));
            fb_.assign(bins * M, 0.f);
            for (size_t k = 0; k < bins; ++k) {
                const double f = 8000.0 * static_cast<double>(k) / static_cast<double>(bins - 1);
                for (size_t m = 0; m < M; ++m) {
                    const double down = (f - f_pts[m]) / (f_pts[m + 1] - f_pts[m]), up = (f_pts[m + 2] - f) / (f_pts[m + 2] - f_pts[m + 1]);
                    fb_[k * M + m] = static_cast<float>(std::max(0.0, std::min(down, up)));
                }
            }
            hann_.assign(n_fft, 0.0);
            for (size_t i = 0; i < win; ++i) hann_[(n_fft - win) / 2 + i] = 0.5 - 0.5 * std::cos(2.0 * audio::kPi * static_cast<double>(i) / static_cast<double>(win));
        }
        const size_t mel_frames = x.size() / hop, n_frames = 2 * ((mel_frames + 1) / 2);
        if (n_frames == 0) {
            *rows = 0;
            return {};
        }
        const size_t need = (n_frames - 1) * hop + 1;
        if (x.size() < need) x.resize(need, 0.f);
        const size_t pad = n_fft / 2, n = x.size();
        std::vector<double> padded(n + 2 * pad);
        for (size_t i = 0; i < padded.size(); ++i) {
            ptrdiff_t s = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(pad);
            if (s < 0) s = -s;
            if (s >= static_cast<ptrdiff_t>(n)) s = 2 * (static_cast<ptrdiff_t>(n) - 1) - s;
            padded[i] = x[static_cast<size_t>(std::max<ptrdiff_t>(0, std::min<ptrdiff_t>(s, static_cast<ptrdiff_t>(n) - 1)))];
        }
        std::vector<float> logmel(n_frames * M);
        std::vector<float> mx(n_frames, -1e30f);
        pool_.run(n_frames, [&](size_t f) {
            std::vector<std::complex<double>> a(n_fft);
            for (size_t i = 0; i < n_fft; ++i) a[i] = padded[f * hop + i] * hann_[i];
            audio::fft(a);
            float p[bins];
            for (size_t k = 0; k < bins; ++k) p[k] = static_cast<float>(std::norm(a[k]));
            for (size_t m = 0; m < M; ++m) {
                float s = 0.f;
                for (size_t k = 0; k < bins; ++k) s += p[k] * fb_[k * M + m];
                const float v = std::log10(std::max(s, 1e-10f));
                logmel[f * M + m] = v;
                mx[f] = std::max(mx[f], v);
            }
        });
        const float top = *std::max_element(mx.begin(), mx.end()) - 8.f;
        for (float& v : logmel) v = std::max(v, top) / 4.f + 1.f;
        // deltas (torchaudio compute_deltas, win 3: (x[t + 1] - x[t - 1]) / 2, replicate padding), two frames stacked
        const size_t R = n_frames / 2, W = 4 * M;
        std::vector<float> out(R * W);
        for (size_t f = 0; f < n_frames; ++f) {
            float* dst = out.data() + (f / 2) * W + (f % 2) * 2 * M;
            const float* cur = logmel.data() + f * M;
            const float* nx = logmel.data() + std::min(f + 1, n_frames - 1) * M;
            const float* pv = logmel.data() + (f == 0 ? 0 : f - 1) * M;
            for (size_t m = 0; m < M; ++m) {
                dst[m] = cur[m];
                dst[M + m] = (nx[m] - pv[m]) / 2.f;
            }
        }
        *rows = R;
        return out;
    }

    // y = x L^T + b for rows of x (fp32 [rows][L.in]): bf16 inputs, the GEMM (NPU or CPU), the bias in fp32
    void lin(const std::string& slot, const PackedLinear& L, const float* x, size_t rows, size_t in, float* y, size_t ldy) {
        const size_t ldx = in + 32;
        xb_.resize(std::max(xb_.size(), rows * ldx));
        pool_.run(rows, [&](size_t t) { cpu_text::bf16_row(isa_, x + t * in, nullptr, 1.f, xb_.data() + t * ldx, in); });
        const auto tg = std::chrono::steady_clock::now();
        gemms_->run(slot, L.L, rows, xb_.data(), ldx, y, ldy);
        gemm_s_ += since(tg);
        ++gemm_calls_;
        if (L.L.b) pool_.run(rows, [&](size_t t) {
            float* r = y + t * ldy;
            for (size_t i = 0; i < L.L.out; ++i) r[i] += L.L.b[i];
        });
    }

    void norm(const Norm& n, const float* x, float* y, size_t rows) {
        pool_.run(rows, [&](size_t t) { layer_norm(x + t * D_, y + t * D_, D_, n.w.data(), n.b.data(), 1e-5f); });
    }

    // x += 0.5 ff(LN(x))
    void feed_forward(const std::string& slot, const Norm& n, const PackedLinear& a, const PackedLinear& b, float* x, size_t T) {
        avector<float> h(T * D_), u(T * F_), y(T * D_);
        norm(n, x, h.data(), T);
        lin(slot + "a", a, h.data(), T, D_, u.data(), F_);
        pool_.run(T, [&](size_t t) { cpu_text::sigmoid_row(isa_, u.data() + t * F_, F_, true); });
        lin(slot + "b", b, u.data(), T, F_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += 0.5f * y[t * D_ + i];
        });
    }

    // x += o(block attention(LN(x))): blocks of ctx_ frames, scores (q k + q r(i - j)) / sqrt(head_dim)
    void attention(const std::string& slot, const GLayer& L, float* x, size_t T) {
        avector<float> h(T * D_), qkv(T * 3 * D_), core(T * D_), y(T * D_);
        norm(L.attn, x, h.data(), T);
        lin(slot + "qkv", L.qkv, h.data(), T, D_, qkv.data(), 3 * D_);
        const size_t blocks = (T + ctx_ - 1) / ctx_, ld = 3 * D_;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd_));
        pool_.run(blocks * H_, [&](size_t job) {
            const size_t b = job / H_, hh = job % H_, s = b * ctx_, blk = std::min(ctx_, T - s);
            std::vector<float> sc(blk), qr(2 * blk - 1);
            for (size_t i = 0; i < blk; ++i) {
                const float* q = qkv.data() + (s + i) * ld + hh * hd_;
                // q r(d) for the distances d = i - j of this row
                float mxv = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < blk; ++j) {
                    const float* k = qkv.data() + (s + j) * ld + D_ + hh * hd_;
                    const ptrdiff_t dist = std::clamp<ptrdiff_t>(static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(j),
                                                                 -static_cast<ptrdiff_t>(maxpos_), static_cast<ptrdiff_t>(maxpos_)) +
                                           static_cast<ptrdiff_t>(maxpos_);
                    const float* r = L.rel.data() + static_cast<size_t>(dist) * hd_;
                    float dot = 0.f;
                    for (size_t e = 0; e < hd_; ++e) dot += q[e] * (k[e] + r[e]);
                    sc[j] = dot * scale;
                    mxv = std::max(mxv, sc[j]);
                }
                double z = 0;
                for (size_t j = 0; j < blk; ++j) sc[j] = std::exp(sc[j] - mxv), z += sc[j];
                float acc[256] = {};
                for (size_t j = 0; j < blk; ++j) {
                    const float* v = qkv.data() + (s + j) * ld + 2 * D_ + hh * hd_;
                    for (size_t e = 0; e < hd_; ++e) acc[e] += sc[j] * v[e];
                }
                const float inv = static_cast<float>(1.0 / z);
                for (size_t e = 0; e < hd_; ++e) core[(s + i) * D_ + hh * hd_ + e] = acc[e] * inv;
            }
        });
        lin(slot + "o", L.o, core.data(), T, D_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
        });
    }

    // the convolution module; a subsampling layer halves the frames (the residual mean-pooled): the new T
    size_t convolution(const std::string& slot, const GLayer& L, avector<float>& xv, size_t T) {
        float* x = xv.data();
        avector<float> h(T * D_), u(T * 2 * C_), gl(T * C_);
        norm(L.conv, x, h.data(), T);
        lin(slot + "pw1", L.pw1, h.data(), T, D_, u.data(), 2 * C_);
        pool_.run(T, [&](size_t t) {
            const float* a = u.data() + t * 2 * C_;
            float* o = gl.data() + t * C_;
            for (size_t c = 0; c < C_; ++c) o[c] = a[c] * cpu_text::sigmoid(a[C_ + c]);
        });
        const size_t stride = L.sub ? 2 : 1, half = static_cast<ptrdiff_t>(kernel_ / 2);
        const size_t To = L.sub ? T / 2 : T;
        avector<float> cv(To * C_), y(To * D_);
        pool_.run(To, [&](size_t t) {
            float* o = cv.data() + t * C_;
            for (size_t c = 0; c < C_; ++c) {
                float s = L.dwb[c];
                for (size_t k = 0; k < kernel_; ++k) {
                    const ptrdiff_t src = static_cast<ptrdiff_t>(t * stride + k) - static_cast<ptrdiff_t>(half);
                    if (src >= 0 && src < static_cast<ptrdiff_t>(T)) s += L.dw[c * kernel_ + k] * gl[static_cast<size_t>(src) * C_ + c];
                }
                o[c] = s / (1.f + std::exp(-s));
            }
        });
        lin(slot + "pw2", L.pw2, cv.data(), To, C_, y.data(), D_);
        if (L.sub) {
            avector<float> nx(To * D_);
            pool_.run(To, [&](size_t t) {
                for (size_t i = 0; i < D_; ++i) nx[t * D_ + i] = y[t * D_ + i] + 0.5f * (x[2 * t * D_ + i] + x[(2 * t + 1) * D_ + i]);
            });
            xv = std::move(nx);
        } else {
            pool_.run(T, [&](size_t t) {
                for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
            });
        }
        return To;
    }

    // a clip's CTC logits [frames][vocab] (the encoder)
    std::vector<float> encode(const std::vector<float>& feats, size_t rows, size_t* frames) {
        avector<float> x(rows * D_);
        lin("in", in_, feats.data(), rows, 4 * mels_, x.data(), D_);
        size_t T = rows;
        for (size_t l = 0; l < layers_.size(); ++l) {
            const GLayer& L = layers_[l];
            const std::string s = "l" + std::to_string(l) + ".";
            feed_forward(s + "ff1", L.ff1n, L.ff1a, L.ff1b, x.data(), T);
            attention(s, L, x.data(), T);
            T = convolution(s, L, x, T);
            feed_forward(s + "ff2", L.ff2n, L.ff2a, L.ff2b, x.data(), T);
            norm(L.out, x.data(), x.data(), T);
            if (l + 1 == layers_.size() / 2) {
                // self-conditioning: x += out_mid(softmax(out(x)))
                avector<float> m(T * out_.L.out), y(T * D_);
                lin("out", out_, x.data(), T, D_, m.data(), out_.L.out);
                pool_.run(T, [&](size_t t) {
                    float* r = m.data() + t * out_.L.out;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t i = 0; i < vocab_; ++i) mx = std::max(mx, r[i]);
                    double z = 0;
                    for (size_t i = 0; i < vocab_; ++i) z += r[i] = std::exp(r[i] - mx);
                    const float inv = static_cast<float>(1.0 / z);
                    for (size_t i = 0; i < vocab_; ++i) r[i] *= inv;
                    for (size_t i = vocab_; i < out_.L.out; ++i) r[i] = 0.f;
                });
                lin("out_mid", out_mid_, m.data(), T, out_.L.out, y.data(), D_);
                pool_.run(T, [&](size_t t) {
                    for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
                });
            }
        }
        std::vector<float> logits(T * out_.L.out);
        lin("out", out_, x.data(), T, D_, logits.data(), out_.L.out);
        *frames = T;
        return logits;
    }

    void transcribe_clip(const std::vector<float>& clip, size_t offset, size_t total, std::string& text, std::vector<Word>& words,
                         Result& result) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t rows = 0;
        const std::vector<float> feats = features(clip, &rows);
        if (rows == 0) return;
        size_t frames = 0;
        const std::vector<float> logits = encode(feats, rows, &frames);
        result.encode_seconds += since(t0);
        const auto t1 = std::chrono::steady_clock::now();
        const size_t V = out_.L.out;
        // greedy: the best id and its probability per frame
        std::vector<int32_t> ids(frames);
        std::vector<float> prob(frames);
        pool_.run(frames, [&](size_t f) {
            const float* r = logits.data() + f * V;
            size_t best = 0;
            for (size_t i = 1; i < vocab_; ++i)
                if (r[i] > r[best]) best = i;
            double z = 0;
            for (size_t i = 0; i < vocab_; ++i) z += std::exp(static_cast<double>(r[i]) - r[best]);
            ids[f] = static_cast<int32_t>(best);
            prob[f] = static_cast<float>(std::clamp(1.0 / z, 0.0, 1.0));
        });
        // the pieces: a label's frames up to the next different label (blank included), its log probability
        struct Piece {
            int32_t id;
            size_t start, end;
            double logp;
            size_t frames;
        };
        std::vector<Piece> pieces;
        for (size_t f = 0; f < frames;) {
            size_t e = f + 1;
            while (e < frames && ids[e] == ids[f]) ++e;
            if (ids[f] != blank_) {
                Piece p{ids[f], f, e, 0.0, 0};
                for (size_t k = f; k < e; ++k) {
                    if (!(prob[k] > 0.f)) {
                        p.frames = 0;
                        p.logp = -std::numeric_limits<double>::infinity();
                        break;
                    }
                    p.logp += std::log(static_cast<double>(std::min(prob[k], 1.f)));
                    ++p.frames;
                }
                if (!special_[static_cast<size_t>(p.id)]) pieces.push_back(p);
            }
            f = e;
        }
        std::vector<int32_t> spoken;
        for (const Piece& p : pieces) spoken.push_back(p.id);
        text = spoken.empty() ? std::string() : tok_.decode(spoken);
        // words (words_from_decoded_ctc_pieces), in seconds of the request's audio
        const int64_t max_end = static_cast<int64_t>(std::min(total, offset + clip.size()));
        struct Acc {
            std::string text;
            int64_t start = 0, end = 0;
            double logp = 0;
            size_t frames = 0;
            bool open = false;
        } cur;
        const auto flush = [&]() {
            const std::string t = trim(cur.text);
            if (!cur.open || t.empty()) {
                cur.open = false;
                return;
            }
            Word w;
            w.text = t;
            int64_t end = std::max(cur.end, cur.start + 1);
            if (max_end > 0 && end > max_end) end = max_end;
            if (end <= cur.start) end = cur.start + 1;
            w.start = static_cast<double>(cur.start) / 16000;
            w.end = static_cast<double>(end) / 16000;
            w.confidence = cur.frames > 0 && std::isfinite(cur.logp)
                               ? static_cast<float>(std::clamp(std::exp(cur.logp / static_cast<double>(cur.frames)), 0.0, 1.0))
                               : 0.f;
            words.push_back(w);
            cur.open = false;
        };
        for (const Piece& p : pieces) {
            std::string d = piece_[static_cast<size_t>(p.id)];
            if (!d.empty() && d.front() == ' ') {
                flush();
                size_t i = 0;
                while (i < d.size() && d[i] == ' ') ++i;
                d.erase(0, i);
            }
            if (d.empty()) continue;
            if (punctuation_only_piece(d)) {
                if (cur.open) cur.text += d;
                else if (!words.empty()) words.back().text += d;
                continue;
            }
            const int64_t a = static_cast<int64_t>(offset) + static_cast<int64_t>(p.start * frame_samples_);
            const int64_t b = static_cast<int64_t>(offset) + static_cast<int64_t>(p.end * frame_samples_);
            if (!cur.open) cur = Acc{d, a, b, p.logp, p.frames, true};
            else {
                cur.text += d;
                cur.end = b;
                cur.logp += p.logp;
                cur.frames += p.frames;
            }
        }
        flush();
        result.decode_seconds += since(t1);
        if (timing())
            std::fprintf(stderr, "  timing granite: %zu frames encoded in %.3f s (%zu GEMMs %.3f s), decoded in %.3f s\n", frames,
                         since(t0) - since(t1), gemm_calls_, gemm_s_, since(t1));
        gemm_s_ = 0;
        gemm_calls_ = 0;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    size_t D_ = 0, F_ = 0, H_ = 0, hd_ = 0, ctx_ = 0, maxpos_ = 0, kernel_ = 0, C_ = 0, layers_n_ = 0, mels_ = 0, vocab_ = 0;
    size_t frame_samples_ = 1280;
    int32_t blank_ = 0;
    Tokenizer tok_;
    std::vector<std::string> piece_;
    std::vector<uint8_t> special_;
    Info info_;
    PackedLinear in_, out_, out_mid_;
    std::vector<GLayer> layers_;
    std::unique_ptr<GraniteGemms> gemms_;
    std::vector<float> fb_;
    std::vector<double> hann_;
    avector<uint16_t> xb_;
    double gemm_s_ = 0;
    size_t gemm_calls_ = 0;
};

}  // namespace

std::unique_ptr<Engine> make_granite_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                            const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                            const Options& options) {
    return std::make_unique<Granite>(std::move(g), std::move(kernels), device, make_tokenizer, options);
}

}  // namespace open_diffusion::asr

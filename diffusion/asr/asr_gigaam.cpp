// GigaAM Multilingual v2 (ai-sage's, audio.cpp's gigaam_asr family with the Zapformer encoder) from its GGUF: an RNN-T
// speech recognizer for 21 languages (Russian first), wholly on the CPU (the encoder is a few hundred frames a chunk:
// GEMM-only NPU offload did not pay for its dispatches at these sizes, README).
//
//   front end   the checkpoint's torchaudio MelSpectrogram (the GGUF's window of 320 and HTK filter bank of 64 bins,
//               n_fft 320, hop 160, not centred, the power spectrum), log of the value clamped to [1e-9, 1e9]
//   frontend    audio.cpp's zapformer.cpp: the mel as an image (time x mel), padded by 1 mel bin each side and 2 past
//               frames, conv1 3x3 (16), conv2 and conv3 3x3 of stride 2 (64, 128; time padded by 1), a ConvNeXt block
//               (the same padding, a depthwise 3x3, 1x1 to 384, 1x1 back, residual), the channels x 15 bins through
//               "out" to 1024 at 25 frames a second; the shifted swish everywhere (SwishR, SwishL in the ConvNeXt)
//   encoder     three stacks (1024 x 7, 1280 x 12 at half the frame rate, 1024 x 6): a stack's input frames merged by
//               its downsampling, the orthogonal projection (scaled 1 / (0.3 sqrt in)), layers whose outputs are summed
//               with residual_scales into a bypass projected back by the transposed weight and added to the input;
//               a layer: x + FF1(x0); queries and keys from RMSNorm(x0) with RoPE (adjacent pairs, theta 10000), values
//               gated by a sigmoid, the attention's output gated again; the convolution module (a GLU, a depthwise
//               convolution plus the weighted mean of the valid frames, gated, the shifted swish); FF2; the output
//               RMSNorm(x0 + 0.25 (x - x0)); a FiLM of the language embedding after every 4th layer; then RMSNorm
//               (eps out_eps^2) times out_scale and the late fusion MLP of [encoded, language]
//   decoding    the e2e head (punctuation and capitals): greedy RNN-T, an LSTM of 320 over the last token's
//               embedding, the joint (ReLU of the encoder's and the prediction's projections, 4027 classes, blank last),
//               at most 3 symbols a frame; the SentencePiece pieces joined
//   language    the request's ISO code (or "auto", the default: the model's automatic slot) as the embedding of its slot
//   long audio  audio.cpp's quiet-energy chunks of 25 s (the quietest 0.1 s of a chunk's last 5 s), texts joined
#include "asr.hpp"
#include "asr_chunks.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"

#include "cpu_decoder.hpp"
#include "engine.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// ---- SentencePiece (asr_fastconformer.cpp's)
const std::string kMeta = "\xE2\x96\x81";

struct Piece {
    std::string text;
    int type = 1;
};

std::vector<Piece> sentencepiece_pieces(const std::string& model) {
    const auto* p = reinterpret_cast<const uint8_t*>(model.data());
    const size_t n = model.size();
    const auto varint = [&](size_t& i) {
        uint64_t v = 0;
        for (int s = 0; i < n && s < 64; s += 7) {
            const uint8_t b = p[i++];
            v |= static_cast<uint64_t>(b & 0x7F) << s;
            if (!(b & 0x80)) return v;
        }
        throw std::runtime_error("sentencepiece: a truncated model");
    };
    const auto skip = [&](size_t& i, uint64_t key) {
        switch (key & 7) {
            case 0: varint(i); break;
            case 1: i += 8; break;
            case 2: i += static_cast<size_t>(varint(i)); break;
            case 5: i += 4; break;
            default: throw std::runtime_error("sentencepiece: an unknown wire type");
        }
        if (i > n) throw std::runtime_error("sentencepiece: a truncated model");
    };
    std::vector<Piece> out;
    for (size_t i = 0; i < n;) {
        const uint64_t key = varint(i);
        if (key != ((1 << 3) | 2)) {
            skip(i, key);
            continue;
        }
        const size_t len = static_cast<size_t>(varint(i)), end = i + len;
        if (end > n) throw std::runtime_error("sentencepiece: a truncated piece");
        Piece pc;
        while (i < end) {
            const uint64_t k = varint(i);
            if (k == ((1 << 3) | 2)) {
                const size_t l = static_cast<size_t>(varint(i));
                if (i + l > end) throw std::runtime_error("sentencepiece: a truncated piece");
                pc.text.assign(reinterpret_cast<const char*>(p + i), l);
                i += l;
            } else if (k == ((3 << 3) | 0)) {
                pc.type = static_cast<int>(varint(i));
            } else {
                skip(i, k);
            }
        }
        out.push_back(std::move(pc));
    }
    return out;
}

std::string sentencepiece_text(const std::vector<Piece>& vocab, const std::vector<int32_t>& ids) {
    std::string s;
    for (const int32_t id : ids) {
        const Piece& pc = vocab.at(static_cast<size_t>(id));
        if (pc.type == 6 && pc.text.size() == 6 && pc.text.compare(0, 3, "<0x") == 0) {
            s.push_back(static_cast<char>(std::stoi(pc.text.substr(3, 2), nullptr, 16)));
            continue;
        }
        if (pc.type == 3) continue;
        s += pc.text;
    }
    std::string o;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 3, kMeta) == 0) {
            o.push_back(' ');
            i += 3;
        } else {
            o.push_back(s[i++]);
        }
    }
    const size_t a = o.find_first_not_of(' ');
    return a == std::string::npos ? std::string() : o.substr(a);
}

// the shifted swish: SwishR (convnext false) or SwishL
inline float swish(float x, bool convnext) {
    const float a = convnext ? 0.639521598815918f : 0.683202862739563f, b = convnext ? -2.087040662765503f : -0.31602001190185547f;
    const float c = convnext ? -0.021007252857089043f : -0.012898006476461887f, d = convnext ? 0.2303316444158554f : 0.133248575988922f;
    const float y = a * x + b;
    return y / (1.f + std::exp(-y)) + (c * x + d);
}

struct Lin {
    cpu_decoder::DLinear L;
    size_t in = 0, out = 0;
};

struct Layer {
    Lin ff1_in, ff1_out, ff2_in, ff2_out, qk, vg, att_out, conv_in, conv_out, film;
    std::vector<float> att_norm, out_norm, dw, dwb, mean_w;
    bool conv = false, has_film = false;
};

struct Stack {
    size_t dim = 0, layers = 0, heads = 0, qd = 0, vd = 0, mult = 0, kernel = 0, ds = 1;
    Lin proj, proj_t;
    float proj_scale = 1.f, input_scale = 1.f;
    std::vector<float> residual;
    std::vector<Layer> L;
};

class GigaAM final : public Engine {
public:
    GigaAM(std::shared_ptr<const gguf::File> gp, const Options&)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const json cfg = json::parse(model_text(g, "config.json"));
        const json& e = cfg.at("encoder");
        if (e.value("_target_", std::string()).find("ZapformerEncoder") == std::string::npos || e.value("causal", false) ||
            !e.value("causal_frontend", false))
            throw std::runtime_error("gigaam: only the full-context Zapformer checkpoints are run here");
        shifted_ = e.value("activation", std::string("swish")) == "swish";
        mels_ = e.value("in_channels", 64);
        for (int i = 0; i < 3; ++i) fc_[i] = e.at("frontend_channels")[i].get<size_t>();
        const size_t n = e.at("downsampling_factor").size();
        for (size_t s = 0; s < n; ++s) {
            Stack st;
            st.dim = e.at("encoder_dim")[s].get<size_t>();
            st.layers = e.at("num_encoder_layers")[s].get<size_t>();
            st.heads = e.at("num_heads")[s].get<size_t>();
            st.qd = e.at("query_head_dim")[s].get<size_t>();
            st.vd = e.at("value_head_dim")[s].get<size_t>();
            st.mult = e.at("feedforward_multiple")[s].get<size_t>();
            st.kernel = e.at("conv_params")[s].get<size_t>();
            st.ds = e.at("downsampling_factor")[s].get<size_t>();
            stacks_.push_back(std::move(st));
        }
        embed_ = stacks_.at(0).dim;
        for (const Stack& s : stacks_) max_ds_ = std::max(max_ds_, s.ds);
        // the language conditioning
        const json& lc = cfg.at("language_conditioning");
        lang_dim_ = lc.at("embedding_dim").get<size_t>();
        film_every_ = lc.at("film").value("enabled", false) ? lc.at("film").value("every_n", 4) : 0;
        fusion_ = lc.at("late_fusion").value("enabled", false) ? lc.at("late_fusion").value("hidden", 2048) : 0;
        for (const auto& l : lc.at("languages")) languages_.push_back(l.get<std::string>());
        lang_emb_ = g.floats("language_embedding.weight");
        if (lang_emb_.size() % lang_dim_ != 0 || lang_emb_.size() / lang_dim_ <= languages_.size())
            throw std::runtime_error("gigaam: the language embedding is not its configuration's");
        // the front end
        const json& pre = cfg.at("preprocessor");
        n_fft_ = pre.at("n_fft").get<size_t>();
        hop_ = pre.at("hop_length").get<size_t>();
        if (pre.at("sample_rate").get<int>() != 16000 || pre.value("center", true) || pre.at("features").get<size_t>() != mels_ ||
            pre.at("win_length").get<size_t>() != n_fft_)
            throw std::runtime_error("gigaam: an unsupported front end");
        window_ = g.floats("preprocessor.featurizer.0.spectrogram.window", n_fft_);
        fb_ = g.floats("preprocessor.featurizer.0.mel_scale.fb", (n_fft_ / 2 + 1) * mels_);   // [bins][mels]
        // the frontend's convolutions
        const std::string fe = "encoder.encoder_embed.";
        c1w_ = g.floats(fe + "conv1.weight");
        c1b_ = g.floats(fe + "conv1.bias");
        c2w_ = g.floats(fe + "conv2.weight");
        c2b_ = g.floats(fe + "conv2.bias");
        c3w_ = g.floats(fe + "conv3.weight");
        c3b_ = g.floats(fe + "conv3.bias");
        dww_ = g.floats(fe + "convnext.depthwise_conv.weight");
        dwb_ = g.floats(fe + "convnext.depthwise_conv.bias");
        pw1_ = lin(fe + "convnext.pointwise_conv1.weight", 3 * fc_[2], fc_[2], fe + "convnext.pointwise_conv1.bias");
        pw2_ = lin(fe + "convnext.pointwise_conv2.weight", fc_[2], 3 * fc_[2], fe + "convnext.pointwise_conv2.bias");
        bins_ = ((mels_ - 1) / 2 - 1) / 2;
        out_ = lin(fe + "out.weight", embed_, fc_[2] * bins_, fe + "out.bias");
        // the stacks
        size_t index = 0;
        for (size_t s = 0; s < stacks_.size(); ++s) {
            Stack& st = stacks_[s];
            const std::string p = "encoder.encoder.encoders." + std::to_string(s) + ".";
            const size_t input = embed_ * st.ds, d = st.dim, hid = d * st.mult;
            st.proj = lin(p + "proj.weight", d, input);
            st.proj_t = lin(p + "proj.weight_t", input, d);
            st.proj_scale = 1.f / (std::sqrt(static_cast<float>(input)) * 0.3f);
            st.input_scale = g.floats(p + "input_scale", 1)[0];
            st.residual = g.floats(p + "residual_scales", st.layers + 1);
            for (size_t i = 0; i < st.layers; ++i, ++index) {
                const std::string l = p + "layers." + std::to_string(i) + ".";
                Layer L;
                L.ff1_in = lin(l + "feed_forward1.in_proj.weight", hid, d, l + "feed_forward1.in_proj.bias");
                L.ff1_out = lin(l + "feed_forward1.out_proj.weight", d, hid, l + "feed_forward1.out_proj.bias");
                L.att_norm = g.floats(l + "self_attn.in_norm.weight", d);
                L.qk = lin(l + "self_attn.qk_in_proj.weight", 2 * st.heads * st.qd, d, l + "self_attn.qk_in_proj.bias");
                L.vg = lin(l + "self_attn.vg_in_proj.weight", 3 * st.heads * st.vd, d, l + "self_attn.vg_in_proj.bias");
                L.att_out = lin(l + "self_attn.out_proj.weight", d, st.heads * st.vd, l + "self_attn.out_proj.bias");
                L.out_norm = g.floats(l + "norm.weight", d);
                L.conv = st.kernel > 0;
                if (L.conv) {
                    L.ff2_in = lin(l + "feed_forward2.in_proj.weight", hid, d, l + "feed_forward2.in_proj.bias");
                    L.ff2_out = lin(l + "feed_forward2.out_proj.weight", d, hid, l + "feed_forward2.out_proj.bias");
                    L.conv_in = lin(l + "conv_module.in_proj.weight", 2 * d, d, l + "conv_module.in_proj.bias");
                    L.conv_out = lin(l + "conv_module.out_proj.weight", d, d, l + "conv_module.out_proj.bias");
                    L.dw = g.floats(l + "conv_module.depthwise_conv.weight", d * st.kernel);
                    L.dwb = g.floats(l + "conv_module.depthwise_conv.bias", d);
                    L.mean_w = g.floats(l + "conv_module.weighted_mean.weights", d);
                }
                if (film_every_ > 0 && (index + 1) % film_every_ == 0) {
                    const std::string f = "encoder.language_film.projections." + std::to_string(index) + ".";
                    L.film = lin_f32(f + "weight", 2 * d, lang_dim_, f + "bias");
                    L.has_film = true;
                }
                st.L.push_back(std::move(L));
            }
        }
        out_scale_ = g.floats("encoder.encoder.out_norm.scale", 1)[0];
        out_eps_ = g.floats("encoder.encoder.out_norm.eps", 1)[0];
        if (fusion_) {
            fuse_in_ = lin_f32("language_fusion.kernel.0.weight", fusion_, embed_ + lang_dim_, "language_fusion.kernel.0.bias");
            fuse_out_ = lin_f32("language_fusion.kernel.3.weight", embed_, fusion_, "language_fusion.kernel.3.bias");
        }
        // the e2e head
        const std::string h = "heads.e2e.";
        const json& hc = cfg.at("heads").at("e2e");
        classes_ = hc.at("joint").at("num_classes").get<size_t>();
        ph_ = hc.at("decoder").at("pred_hidden").get<size_t>();
        jh_ = hc.at("joint").at("joint_hidden").get<size_t>();
        max_symbols_ = cfg.at("decodings").at("e2e").value("max_symbols_per_step", 10);
        emb_ = g.floats(h + "decoder.embed.weight", classes_ * ph_);
        wih_ = g.floats(h + "decoder.lstm.weight_ih_l0", 4 * ph_ * ph_);
        whh_ = g.floats(h + "decoder.lstm.weight_hh_l0", 4 * ph_ * ph_);
        bih_ = g.floats(h + "decoder.lstm.bias_ih_l0", 4 * ph_);
        bhh_ = g.floats(h + "decoder.lstm.bias_hh_l0", 4 * ph_);
        jenc_ = lin(h + "joint.enc.weight", jh_, embed_, h + "joint.enc.bias");
        jpw_ = g.floats(h + "joint.pred.weight", jh_ * ph_);
        jpb_ = g.floats(h + "joint.pred.bias", jh_);
        jow_ = g.floats(h + "joint.joint_net.1.weight", classes_ * jh_);
        job_ = g.floats(h + "joint.joint_net.1.bias", classes_);
        pieces_ = sentencepiece_pieces(model_text(g, cfg.at("decodings").at("e2e").at("model_path").get<std::string>()));
        if (pieces_.size() + 1 != classes_) throw std::runtime_error("gigaam: the tokenizer is not the head's");
        info_.model = "gigaam";
        info_.sample_rate = 16000;
        info_.window_seconds = 25;
        info_.flags = kLanguage | kDetect;
        for (const std::string& l : languages_) info_.languages += (info_.languages.empty() ? "" : "\n") + l;
        info_.default_language = "";
        if (timing()) std::fprintf(stderr, "  timing gigaam: loaded in %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return false; }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        // the language's embedding: slot 0 is the automatic one
        std::string want = request.language;
        for (char& c : want) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        size_t slot = 0;
        if (!want.empty() && want != "auto") {
            const auto it = std::find(languages_.begin(), languages_.end(), want == "kz" ? "kk" : want);
            if (it == languages_.end()) throw std::invalid_argument("the model has no language '" + request.language + "'");
            slot = 1 + static_cast<size_t>(it - languages_.begin());
        }
        const std::vector<float> lang(lang_emb_.begin() + static_cast<std::ptrdiff_t>(slot * lang_dim_),
                                      lang_emb_.begin() + static_cast<std::ptrdiff_t>((slot + 1) * lang_dim_));
        Result result;
        result.language = slot == 0 ? "" : languages_[slot - 1];
        if (audio.empty()) return result;
        auto chunks = quiet_chunks(audio, 25 * 16000, 80000, 1600);
        if (chunks.size() > 1 && chunks.back().second - chunks.back().first < 320 && chunks[chunks.size() - 2].second == chunks.back().first) {
            chunks[chunks.size() - 2].second = chunks.back().second;
            chunks.pop_back();
        }
        for (size_t c = 0; c < chunks.size(); ++c) {
            if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks.size()))) throw Cancelled();
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> pcm(audio.begin() + chunks[c].first, audio.begin() + chunks[c].second);
            if (pcm.size() < n_fft_) pcm.resize(n_fft_, 0.f);
            size_t frames = 0;
            const std::vector<float> mel = log_mel(pcm, frames);
            size_t steps = 0;
            const std::vector<float> enc = encode(mel, frames, lang, steps);
            result.encode_seconds += since(t0);
            // a cancel is seen between the encoder and the decoder too
            if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks.size()))) throw Cancelled();
            const auto t1 = std::chrono::steady_clock::now();
            const std::string text = decode(enc, steps);
            result.decode_seconds += since(t1);
            if (!text.empty()) {
                if (!result.text.empty()) result.text += ' ';
                result.text += text;
            }
            result.segments.push_back({text, chunks[c].first / 16000.0, chunks[c].second / 16000.0, ""});
            ++result.windows;
            if (timing())
                std::fprintf(stderr, "  timing gigaam: chunk %zu, %zu mel frames -> %zu steps, encoder %.3f s, decoder %.3f s\n", c, frames, steps,
                             since(t0) - since(t1), since(t1));
        }
        return result;
    }

private:
    Lin lin(const std::string& w, size_t out, size_t in, const std::string& b = "") {
        Lin L;
        L.L = cpu_decoder::make_linear(pool_, *g_, {{w, out}}, in, true, b);
        L.in = in;
        L.out = out;
        return L;
    }
    // a small fp32 Linear (bf16 GEMM all the same; the language rows are one vector)
    Lin lin_f32(const std::string& w, size_t out, size_t in, const std::string& b) { return lin(w, out, in, b); }

    // y [rows][L.out] = x [rows][L.in] W^T + b (x fp32, rounded to bf16 for the GEMM)
    void gemm(const Lin& L, size_t rows, const float* x, size_t ldx, float* y, size_t ldy, bool add = false) {
        avector<uint16_t> xb(rows * L.in);
        pool_.run(rows, [&](size_t r) { cpu_text::bf16_row(isa_, x + r * ldx, nullptr, 1.f, xb.data() + r * L.in, L.in); });
        cpu_decoder::gemm(pool_, isa_, rows, {{xb.data(), L.in, &L.L, y, ldy, add}});
    }

    // ---- the front end: [frames][mels]
    std::vector<float> log_mel(const std::vector<float>& x, size_t& frames) {
        const size_t N = n_fft_, B = N / 2 + 1, M = mels_;
        frames = 1 + (x.size() - N) / hop_;
        if (dft_cos_.empty()) {
            dft_cos_.resize(B * N);
            dft_sin_.resize(B * N);
            for (size_t k = 0; k < B; ++k)
                for (size_t i = 0; i < N; ++i) {
                    const double a = -2.0 * 3.14159265358979323846 * static_cast<double>(k * i % N) / static_cast<double>(N);
                    dft_cos_[k * N + i] = std::cos(a);
                    dft_sin_[k * N + i] = std::sin(a);
                }
        }
        std::vector<float> out(frames * M);
        pool_.run(frames, [&](size_t f) {
            std::vector<double> fr(N), p(B);
            for (size_t i = 0; i < N; ++i) fr[i] = static_cast<double>(x[f * hop_ + i] * window_[i]);
            for (size_t k = 0; k < B; ++k) {
                double re = 0, im = 0;
                const double* c = dft_cos_.data() + k * N;
                const double* s = dft_sin_.data() + k * N;
                for (size_t i = 0; i < N; ++i) re += fr[i] * c[i], im += fr[i] * s[i];
                const float mag = static_cast<float>(std::sqrt(re * re + im * im));
                p[k] = static_cast<double>(mag * mag);
            }
            for (size_t m = 0; m < M; ++m) {
                double s = 0;
                for (size_t k = 0; k < B; ++k) s += p[k] * static_cast<double>(fb_[k * M + m]);
                out[f * M + m] = std::log(std::clamp(static_cast<float>(s), 1e-9f, 1e9f));
            }
        });
        return out;
    }

    // a 3x3 convolution of x [C][T][W] (time padded `pt` each side, or `causal` 2 before; width padded `pw` each side)
    // with stride s into [O][T'][W'], + bias, then the shifted swish (act)
    std::vector<float> conv3(const std::vector<float>& x, size_t C, size_t T, size_t W, const std::vector<float>& w,
                             const std::vector<float>& b, size_t O, size_t s, size_t pt_before, size_t pt_after, size_t pw, bool depthwise,
                             size_t& To, size_t& Wo, bool act) {
        To = (T + pt_before + pt_after - 3) / s + 1;
        Wo = (W + 2 * pw - 3) / s + 1;
        std::vector<float> y(O * To * Wo);
        pool_.run(O * To, [&](size_t job) {
            const size_t o = job / To, t = job % To;
            for (size_t v = 0; v < Wo; ++v) {
                float acc = b[o];
                const size_t c0 = depthwise ? o : 0, c1 = depthwise ? o + 1 : C;
                for (size_t c = c0; c < c1; ++c)
                    for (size_t kh = 0; kh < 3; ++kh) {
                        const ptrdiff_t tt = static_cast<ptrdiff_t>(t * s + kh) - static_cast<ptrdiff_t>(pt_before);
                        if (tt < 0 || tt >= static_cast<ptrdiff_t>(T)) continue;
                        for (size_t kw = 0; kw < 3; ++kw) {
                            const ptrdiff_t ww = static_cast<ptrdiff_t>(v * s + kw) - static_cast<ptrdiff_t>(pw);
                            if (ww < 0 || ww >= static_cast<ptrdiff_t>(W)) continue;
                            const float wt = depthwise ? w[(o * 3 + kh) * 3 + kw] : w[((o * C + c) * 3 + kh) * 3 + kw];
                            acc += wt * x[(c * T + static_cast<size_t>(tt)) * W + static_cast<size_t>(ww)];
                        }
                    }
                y[(o * To + t) * Wo + v] = act ? (shifted_ ? swish(acc, false) : cpu_text::silu(acc)) : acc;
            }
        });
        return y;
    }

    // ---- the encoder: [steps][joint hidden] (the joint's encoder projection)
    std::vector<float> encode(const std::vector<float>& mel, size_t T0, const std::vector<float>& lang, size_t& steps) {
        // the mel as an image [1][T][mels]
        std::vector<float> img(T0 * mels_);
        std::copy(mel.begin(), mel.end(), img.begin());
        size_t T1, W1, T2, W2, T3, W3, T4, W4;
        const std::vector<float> h1 = conv3(img, 1, T0, mels_, c1w_, c1b_, fc_[0], 1, 2, 0, 1, false, T1, W1, true);
        const std::vector<float> h2 = conv3(h1, fc_[0], T1, W1, c2w_, c2b_, fc_[1], 2, 1, 1, 0, false, T2, W2, true);
        std::vector<float> h3 = conv3(h2, fc_[1], T2, W2, c3w_, c3b_, fc_[2], 2, 1, 1, 0, false, T3, W3, true);
        // ConvNeXt: depthwise 3x3 (time 2 before, width 1 each side), 1x1 to 384 with SwishL, 1x1 back, residual
        const std::vector<float> dw = conv3(h3, fc_[2], T3, W3, dww_, dwb_, fc_[2], 1, 2, 0, 1, true, T4, W4, false);
        if (T4 != T3 || W4 != W3 || W3 != bins_) throw std::runtime_error("gigaam: the frontend's sizes");
        const size_t C = fc_[2], P = T3 * W3;
        {
            std::vector<float> rows(P * C), mid(P * 3 * C), back(P * C);
            for (size_t c = 0; c < C; ++c)
                for (size_t pp = 0; pp < P; ++pp) rows[pp * C + c] = dw[c * P + pp];
            gemm(pw1_, P, rows.data(), C, mid.data(), 3 * C);
            pool_.run(P, [&](size_t pp) {
                for (size_t i = 0; i < 3 * C; ++i) mid[pp * 3 * C + i] = shifted_ ? swish(mid[pp * 3 * C + i], true) : cpu_text::silu(mid[pp * 3 * C + i]);
            });
            gemm(pw2_, P, mid.data(), 3 * C, back.data(), C);
            for (size_t c = 0; c < C; ++c)
                for (size_t pp = 0; pp < P; ++pp) h3[c * P + pp] += back[pp * C + c];
        }
        // [frames][C * bins] through "out"
        const size_t frames = T3, E = embed_;
        steps = frames;
        std::vector<float> feat(frames * C * bins_);
        for (size_t t = 0; t < frames; ++t)
            for (size_t c = 0; c < C; ++c)
                for (size_t b = 0; b < bins_; ++b) feat[(t * C + c) * bins_ + b] = h3[(c * T3 + t) * W3 + b];
        const size_t padded = (frames + max_ds_ - 1) / max_ds_ * max_ds_;
        std::vector<float> x(padded * E, 0.f);
        gemm(out_, frames, feat.data(), C * bins_, x.data(), E);
        // the stacks
        for (size_t s = 0; s < stacks_.size(); ++s) {
            const Stack& st = stacks_[s];
            const size_t ds = st.ds, nf = padded / ds, D = st.dim, K = E * ds;
            if (ds > 1)
                for (size_t t = frames; t < padded; ++t) std::fill(x.begin() + static_cast<std::ptrdiff_t>(t * E), x.begin() + static_cast<std::ptrdiff_t>((t + 1) * E), 0.f);
            const size_t valid = ds > 1 ? nf : frames;
            std::vector<float> h(nf * D), bypass(nf * D), cur(nf * D);
            gemm(st.proj, nf, x.data(), K, h.data(), D);
            for (size_t i = 0; i < nf * D; ++i) {
                h[i] *= st.proj_scale;
                bypass[i] = h[i] * st.residual[0];
                cur[i] = h[i] * st.input_scale;
            }
            for (size_t i = 0; i < st.L.size(); ++i) {
                layer(st, st.L[i], cur, nf, valid);
                if (st.L[i].has_film) {
                    std::vector<float> gb(2 * D);
                    gemm(st.L[i].film, 1, lang.data(), lang_dim_, gb.data(), 2 * D);
                    pool_.run(nf, [&](size_t t) {
                        for (size_t e = 0; e < D; ++e) cur[t * D + e] = cur[t * D + e] * (gb[e] + 1.f) + gb[D + e];
                    });
                }
                const float r = st.residual[i + 1];
                for (size_t k = 0; k < nf * D; ++k) bypass[k] += r * cur[k];
            }
            std::vector<float> back(nf * K);
            gemm(st.proj_t, nf, bypass.data(), D, back.data(), K);
            for (size_t k = 0; k < nf * K; ++k) x[k] += st.proj_scale * back[k];
        }
        // the output norm (no weight, eps out_eps^2, times out_scale), the late fusion
        const float eps = out_eps_ * out_eps_;
        pool_.run(padded, [&](size_t t) {
            float* r = x.data() + t * E;
            const float sc = cpu_text::rms_scale(r, E, eps) * out_scale_;
            for (size_t e = 0; e < E; ++e) r[e] *= sc;
        });
        if (fusion_) {
            std::vector<float> cat(frames * (E + lang_dim_)), mid(frames * fusion_);
            for (size_t t = 0; t < frames; ++t) {
                std::copy(x.begin() + static_cast<std::ptrdiff_t>(t * E), x.begin() + static_cast<std::ptrdiff_t>((t + 1) * E), cat.begin() + static_cast<std::ptrdiff_t>(t * (E + lang_dim_)));
                std::copy(lang.begin(), lang.end(), cat.begin() + static_cast<std::ptrdiff_t>(t * (E + lang_dim_) + E));
            }
            gemm(fuse_in_, frames, cat.data(), E + lang_dim_, mid.data(), fusion_);
            for (float& v : mid) v = std::max(v, 0.f);
            gemm(fuse_out_, frames, mid.data(), fusion_, x.data(), E, true);
        }
        std::vector<float> enc(frames * jh_);
        gemm(jenc_, frames, x.data(), E, enc.data(), jh_);
        return enc;
    }

    // one Zapformer layer over x [n][D] in place (keys, values and the mean over the first `valid` frames)
    void layer(const Stack& st, const Layer& L, std::vector<float>& x, size_t n, size_t valid) {
        const size_t D = st.dim, H = st.heads, qd = st.qd, vd = st.vd, hid = D * st.mult;
        const std::vector<float> x0 = x;
        const auto act = [&](float v) { return shifted_ ? swish(v, false) : cpu_text::silu(v); };
        const auto ff = [&](const Lin& in, const Lin& out, const std::vector<float>& src, std::vector<float>& dst) {
            std::vector<float> m(n * hid);
            gemm(in, n, src.data(), D, m.data(), hid);
            pool_.run(n, [&](size_t t) {
                for (size_t i = 0; i < hid; ++i) m[t * hid + i] = act(m[t * hid + i]);
            });
            gemm(out, n, m.data(), hid, dst.data(), D, true);
        };
        ff(L.ff1_in, L.ff1_out, x0, x);
        // attention: q, k from RMSNorm(x0) with RoPE; v gated, from x
        std::vector<float> nrm(n * D), qk(n * 2 * H * qd), vg(n * 3 * H * vd);
        pool_.run(n, [&](size_t t) { cpu_text::rms_row(x0.data() + t * D, nrm.data() + t * D, D, L.att_norm.data(), 1e-6f); });
        gemm(L.qk, n, nrm.data(), D, qk.data(), 2 * H * qd);
        gemm(L.vg, n, x.data(), D, vg.data(), 3 * H * vd);
        const size_t half = qd / 2;
        pool_.run(n, [&](size_t t) {
            float* r = qk.data() + t * 2 * H * qd;
            for (size_t hh = 0; hh < 2 * H; ++hh)
                for (size_t i = 0; i < half; ++i) {
                    const float inv = static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(2 * i) / static_cast<double>(qd)));
                    const double a = static_cast<double>(static_cast<float>(t) * inv);
                    const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
                    float* v = r + hh * qd + 2 * i;
                    const float a0 = v[0], a1 = v[1];
                    v[0] = a0 * c - a1 * s;
                    v[1] = a0 * s + a1 * c;
                }
            float* g = vg.data() + t * 3 * H * vd;
            for (size_t i = 0; i < H * vd; ++i) {
                g[i] *= cpu_text::sigmoid(g[H * vd + i]);
                g[2 * H * vd + i] = cpu_text::sigmoid(g[2 * H * vd + i]);
            }
        });
        std::vector<float> att(n * H * vd, 0.f);
        // queries of the valid frames against the valid keys (a padded frame's output is never read by a valid one)
        cpu_text::attention(pool_, qk.data(), 2 * H * qd, qk.data() + H * qd, 2 * H * qd, vg.data(), 3 * H * vd, att.data(), H * vd, valid, H, H,
                            qd, 1.f / std::sqrt(static_cast<float>(qd)), false);
        pool_.run(n, [&](size_t t) {
            for (size_t i = 0; i < H * vd; ++i) att[t * H * vd + i] *= vg[t * 3 * H * vd + 2 * H * vd + i];
        });
        gemm(L.att_out, n, att.data(), H * vd, x.data(), D, true);
        if (L.conv) {
            std::vector<float> ug(n * 2 * D);
            gemm(L.conv_in, n, x.data(), D, ug.data(), 2 * D);
            std::vector<float> u(n * D, 0.f), mean(D, 0.f), y(n * D);
            for (size_t t = 0; t < valid; ++t)
                for (size_t e = 0; e < D; ++e) u[t * D + e] = ug[t * 2 * D + e];
            for (size_t t = 0; t < valid; ++t)
                for (size_t e = 0; e < D; ++e) mean[e] += u[t * D + e];
            for (size_t e = 0; e < D; ++e) mean[e] = mean[e] / static_cast<float>(valid) * L.mean_w[e];
            const size_t k = st.kernel, pad = (k - 1) / 2;
            pool_.run(n, [&](size_t t) {
                for (size_t e = 0; e < D; ++e) {
                    float acc = L.dwb[e];
                    for (size_t j = 0; j < k; ++j) {
                        const ptrdiff_t s = static_cast<ptrdiff_t>(t + j) - static_cast<ptrdiff_t>(pad);
                        if (s >= 0 && s < static_cast<ptrdiff_t>(n)) acc += L.dw[e * k + j] * u[static_cast<size_t>(s) * D + e];
                    }
                    y[t * D + e] = act((acc + mean[e]) * cpu_text::sigmoid(ug[t * 2 * D + D + e]));
                }
            });
            gemm(L.conv_out, n, y.data(), D, x.data(), D, true);
            const std::vector<float> xc = x;
            ff(L.ff2_in, L.ff2_out, xc, x);
        }
        // norm(x0 + 0.25 (x - x0))
        pool_.run(n, [&](size_t t) {
            float* r = x.data() + t * D;
            const float* r0 = x0.data() + t * D;
            for (size_t e = 0; e < D; ++e) r[e] = r0[e] + 0.25f * (r[e] - r0[e]);
            cpu_text::rms_row(r, r, D, L.out_norm.data(), 1e-6f);
        });
    }

    // ---- greedy RNN-T over the projected frames
    void lstm(int32_t token, bool has, std::vector<float>& h, std::vector<float>& c) const {
        const size_t Hd = ph_;
        std::vector<float> in(Hd, 0.f), gates(4 * Hd);
        if (has) std::copy(emb_.begin() + static_cast<std::ptrdiff_t>(token * Hd), emb_.begin() + static_cast<std::ptrdiff_t>((token + 1) * Hd), in.begin());
        for (size_t r = 0; r < 4 * Hd; ++r) {
            float s = bih_[r] + bhh_[r];
            const float* wi = wih_.data() + r * Hd;
            const float* wh = whh_.data() + r * Hd;
            for (size_t i = 0; i < Hd; ++i) s += wi[i] * in[i] + wh[i] * h[i];
            gates[r] = s;
        }
        for (size_t i = 0; i < Hd; ++i) {
            const float ig = cpu_text::sigmoid(gates[i]), fg = cpu_text::sigmoid(gates[Hd + i]);
            const float gg = std::tanh(gates[2 * Hd + i]), og = cpu_text::sigmoid(gates[3 * Hd + i]);
            c[i] = fg * c[i] + ig * gg;
            h[i] = og * std::tanh(c[i]);
        }
    }

    std::vector<float> predict(const std::vector<float>& h) const {
        std::vector<float> p(jh_);
        for (size_t o = 0; o < jh_; ++o) {
            float s = jpb_[o];
            for (size_t i = 0; i < ph_; ++i) s += jpw_[o * ph_ + i] * h[i];
            p[o] = s;
        }
        return p;
    }

    std::string decode(const std::vector<float>& enc, size_t steps) {
        const int32_t blank = static_cast<int32_t>(classes_ - 1);
        std::vector<float> h(ph_, 0.f), c(ph_, 0.f);
        // the state for "no label yet": the LSTM over a zero input from zero states
        std::vector<float> hn = h, cn = c;
        lstm(blank, false, hn, cn);
        std::vector<float> pred = predict(hn);
        std::vector<int32_t> ids;
        std::vector<float> z(jh_), logits(classes_);
        for (size_t t = 0; t < steps; ++t) {
            for (size_t sym = 0; sym < max_symbols_; ++sym) {
                for (size_t i = 0; i < jh_; ++i) z[i] = std::max(enc[t * jh_ + i] + pred[i], 0.f);
                pool_.run((classes_ + 255) / 256, [&](size_t blk) {
                    for (size_t o = blk * 256; o < std::min(classes_, (blk + 1) * 256); ++o) {
                        float s = job_[o];
                        const float* w = jow_.data() + o * jh_;
                        for (size_t i = 0; i < jh_; ++i) s += w[i] * z[i];
                        logits[o] = s;
                    }
                });
                const int32_t tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
                if (tok == blank) break;
                ids.push_back(tok);
                // the predictor's state moves on with the label (hn / cn: its state after the last label)
                h = hn;
                c = cn;
                lstm(tok, true, h, c);
                hn = h;
                cn = c;
                pred = predict(hn);
            }
        }
        return sentencepiece_text(pieces_, ids);
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Info info_;
    bool shifted_ = true;
    size_t mels_ = 64, fc_[3] = {16, 64, 128}, bins_ = 15, embed_ = 1024, max_ds_ = 1, lang_dim_ = 128, film_every_ = 0, fusion_ = 0;
    size_t n_fft_ = 320, hop_ = 160, classes_ = 0, ph_ = 0, jh_ = 0, max_symbols_ = 10;
    std::vector<std::string> languages_;
    std::vector<float> lang_emb_, window_, fb_, c1w_, c1b_, c2w_, c2b_, c3w_, c3b_, dww_, dwb_;
    Lin pw1_, pw2_, out_, fuse_in_, fuse_out_, jenc_;
    std::vector<Stack> stacks_;
    float out_scale_ = 1.f, out_eps_ = 0.1f;
    std::vector<float> emb_, wih_, whh_, bih_, bhh_, jpw_, jpb_, jow_, job_;
    std::vector<Piece> pieces_;
    std::vector<double> dft_cos_, dft_sin_;
};

}  // namespace

std::unique_ptr<Engine> make_gigaam_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore>, const flm_rt::device*,
                                           const MakeTokenizer&, const Options& options) {
    return std::make_unique<GigaAM>(std::move(g), options);
}

}  // namespace open_diffusion::asr

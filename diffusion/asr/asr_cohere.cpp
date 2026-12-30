// Cohere Transcribe 2.0 (audio.cpp's cohere_asr2: Nano, 2B) from its GGUF: NeMo's log-mel front end (128 bins, dither and
// pre-emphasis; asr_nemo.hpp), the dw_striding subsampling with SiLU, a Conformer of RMSNorms (each feed forward a
// half-step SwiGLU with biases, self attention with per-head q / k RMSNorms and NeoX RoPE over the frames, the
// convolution module: GLU, a depthwise convolution of 9 with its batch norm folded, SiLU), the bridge to the decoder and
// a Transformer decoder (RMSNorm, grouped self attention with q / k norms and RoPE, cross attention with q / k norms, a
// SwiGLU MLP, the logits through the tied embedding). audio.cpp's rules (pipeline.cpp, session.cpp): the prompt
// "▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|lang|>" (<|unklang|> to detect, the language
// then the first language token generated), greedy decoding to <|endoftext|> or 512 tokens, the special tokens dropped
// from the text, audio over 35 s in chunks cut at the quietest 0.1 s of the last 5 s (plan_quiet_energy_audio_chunks),
// the chunks' texts joined with a space (none for Chinese and Japanese).
//
// Where it runs: the encoder's GEMMs on the NPU when its kernel set is there (asr_npu.cpp's slot GEMMs), else the CPU's;
// the front end, the subsampling, the norms, the attention, the convolution and the decoder on the CPU.
#include "asr.hpp"
#include "asr_chunks.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"
#include "asr_nemo.hpp"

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

const char* const kLanguages[] = {"en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko"};

// A Linear's weight w [out][in] as dit_gemm's B [K][N] (zeros past in and out).
std::vector<float> as_b(const std::vector<float>& w, size_t out, size_t in, size_t K, size_t N) {
    if (w.size() != out * in || in > K || out > N) throw std::runtime_error("cohere: a weight is larger than its NPU slot");
    std::vector<float> b(K * N, 0.f);
    for (size_t o = 0; o < out; ++o)
        for (size_t i = 0; i < in; ++i) b[i * N + o] = w[o * in + i];
    return b;
}

std::vector<float> cat(std::vector<float> a, const std::vector<float>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct ELayer {
    std::vector<float> n_ff1, n_att, n_conv, n_ff2, qn, kn, dw, dwb;
    PackedLinear ff1gu, ff1d, ff2gu, ff2d, qkv, o, pw1, pw2;
};

struct DLayer {
    std::vector<float> n_self, n_cross, n_ffn, sqn, skn, cqn, ckn;
    PackedLinear sqkv, so, cq, ckv, co, gu, down;
};

class Cohere final : public Engine {
public:
    Cohere(std::shared_ptr<const gguf::File> gp, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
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
        if (cfg.value("model_type", std::string()) != "cohere_asr_v2") throw std::runtime_error("cohere: not a Cohere Transcribe 2.0 checkpoint");
        const json& e = cfg.at("encoder_config");
        const json& d = cfg.at("decoder_config");
        D_ = e.at("hidden_size").get<size_t>();
        L_ = e.at("num_hidden_layers").get<size_t>();
        H_ = e.at("num_attention_heads").get<size_t>();
        F_ = e.at("intermediate_size").get<size_t>();
        K_ = e.at("conv_kernel_size").get<size_t>();
        eps_ = e.at("rms_norm_eps").get<float>();
        etheta_ = e.at("rope_parameters").at("rope_theta").get<float>();
        DD_ = d.at("hidden_size").get<size_t>();
        DL_ = d.at("num_hidden_layers").get<size_t>();
        DH_ = d.at("num_attention_heads").get<size_t>();
        DKV_ = d.at("num_key_value_heads").get<size_t>();
        dhd_ = d.at("head_dim").get<size_t>();
        DF_ = d.at("intermediate_size").get<size_t>();
        V_ = d.at("vocab_size").get<size_t>();
        ctx_ = d.at("max_position_embeddings").get<size_t>();
        dtheta_ = d.at("rope_parameters").at("rope_theta").get<float>();
        deps_ = d.at("rms_norm_eps").get<float>();
        eos_ = cfg.at("eos_token_id").get<int32_t>();
        hd_ = D_ / H_;
        if (H_ * hd_ != D_ || hd_ % 2 || dhd_ % 2 || DH_ % DKV_ || K_ % 2 == 0 || e.at("num_mel_bins").get<size_t>() != 128 ||
            e.at("subsampling_factor").get<size_t>() != 8 || e.at("subsampling_conv_channels").get<size_t>() != 256)
            throw std::runtime_error("cohere: an unsupported configuration");
        tok_ = make_tokenizer(text("tokenizer.json"));
        // the front end and the subsampling
        mel_.mels = 128;
        mel_.preemphasis = 0.97f;
        mel_.dither = 1e-5f;
        mel_.dither_mode = NemoMel::kBoxMuller16;
        const std::string sp = "encoder.subsampler.layers.";
        sub_.load(g, {sp + "0", sp + "2", sp + "3", sp + "5", sp + "6"}, "encoder.subsampler.linear", 256, 128, D_, true);
        // the encoder
        for (size_t l = 0; l < L_; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            ELayer L;
            L.n_ff1 = g.floats(p + "norm_feed_forward1.weight", D_);
            L.n_att = g.floats(p + "norm_self_att.weight", D_);
            L.n_conv = g.floats(p + "norm_conv.weight", D_);
            L.n_ff2 = g.floats(p + "norm_feed_forward2.weight", D_);
            for (int f = 1; f <= 2; ++f) {
                const std::string q = p + "feed_forward" + std::to_string(f) + ".";
                PackedLinear gu(cat(g.floats(q + "gate_proj.weight", F_ * D_), g.floats(q + "up_proj.weight", F_ * D_)), 2 * F_, D_,
                                cat(g.floats(q + "gate_proj.bias", F_), g.floats(q + "up_proj.bias", F_)));
                PackedLinear dn = linear(g, q + "down_proj.weight", D_, F_, q + "down_proj.bias");
                (f == 1 ? L.ff1gu : L.ff2gu) = std::move(gu);
                (f == 1 ? L.ff1d : L.ff2d) = std::move(dn);
            }
            L.qkv = PackedLinear(cat(cat(g.floats(p + "self_attn.q_proj.weight", D_ * D_), g.floats(p + "self_attn.k_proj.weight", D_ * D_)),
                                     g.floats(p + "self_attn.v_proj.weight", D_ * D_)),
                                 3 * D_, D_);
            L.o = linear(g, p + "self_attn.o_proj.weight", D_, D_, p + "self_attn.o_proj.bias");
            L.qn = g.floats(p + "self_attn.q_norm.weight", hd_);
            L.kn = g.floats(p + "self_attn.k_norm.weight", hd_);
            L.pw1 = linear(g, p + "conv.pointwise_conv1.weight", 2 * D_, D_, p + "conv.pointwise_conv1.bias");
            L.pw2 = linear(g, p + "conv.pointwise_conv2.weight", D_, D_, p + "conv.pointwise_conv2.bias");
            const std::vector<float> dw = g.floats(p + "conv.depthwise_conv.weight", D_ * K_), db = g.floats(p + "conv.depthwise_conv.bias", D_);
            const std::vector<float> gam = g.floats(p + "conv.norm.weight", D_), bet = g.floats(p + "conv.norm.bias", D_);
            const std::vector<float> mean = g.floats(p + "conv.norm.running_mean", D_), var = g.floats(p + "conv.norm.running_var", D_);
            L.dw.resize(D_ * K_);
            L.dwb.resize(D_);
            for (size_t c = 0; c < D_; ++c) {
                const float s = gam[c] / std::sqrt(var[c] + 1e-5f);
                L.dwb[c] = (db[c] - mean[c]) * s + bet[c];
                for (size_t t = 0; t < K_; ++t) L.dw[t * D_ + c] = dw[c * K_ + t] * s;
            }
            enc_.push_back(std::move(L));
        }
        out_norm_ = g.floats("encoder.out_norm.weight", D_);
        // the decoder
        bridge_ = linear(g, "multi_modal_projector.linear.weight", DD_, D_);
        for (size_t l = 0; l < DL_; ++l) {
            const std::string p = "decoder.layers." + std::to_string(l) + ".";
            DLayer L;
            L.n_self = g.floats(p + "input_layernorm.weight", DD_);
            L.n_cross = g.floats(p + "post_attention_layernorm.weight", DD_);
            L.n_ffn = g.floats(p + "final_layernorm.weight", DD_);
            const size_t q = DH_ * dhd_, kv = DKV_ * dhd_;
            L.sqkv = PackedLinear(cat(cat(g.floats(p + "self_attn.q_proj.weight", q * DD_), g.floats(p + "self_attn.k_proj.weight", kv * DD_)),
                                      g.floats(p + "self_attn.v_proj.weight", kv * DD_)),
                                  q + 2 * kv, DD_);
            L.so = linear(g, p + "self_attn.o_proj.weight", DD_, q);
            L.sqn = g.floats(p + "self_attn.q_norm.weight", dhd_);
            L.skn = g.floats(p + "self_attn.k_norm.weight", dhd_);
            L.cq = linear(g, p + "encoder_attn.q_proj.weight", q, DD_);
            L.ckv = PackedLinear(cat(g.floats(p + "encoder_attn.k_proj.weight", q * DD_), g.floats(p + "encoder_attn.v_proj.weight", q * DD_)),
                                 2 * q, DD_);
            L.co = linear(g, p + "encoder_attn.o_proj.weight", DD_, q);
            L.cqn = g.floats(p + "encoder_attn.q_norm.weight", dhd_);
            L.ckn = g.floats(p + "encoder_attn.k_norm.weight", dhd_);
            L.gu = PackedLinear(cat(g.floats(p + "mlp.gate_proj.weight", DF_ * DD_), g.floats(p + "mlp.up_proj.weight", DF_ * DD_)), 2 * DF_, DD_);
            L.down = linear(g, p + "mlp.down_proj.weight", DD_, DF_);
            dec_.push_back(std::move(L));
        }
        dec_norm_ = g.floats("decoder.norm.weight", DD_);
        embed_ = g.floats("decoder.embed_tokens.weight", V_ * DD_);
        logits_ = PackedLinear(embed_, V_, DD_);
        // RoPE tables' inverse frequencies (NeoX: pairs i, i + dim / 2)
        for (size_t i = 0; i < hd_ / 2; ++i) einv_.push_back(static_cast<float>(std::pow(static_cast<double>(etheta_), -2.0 * i / hd_)));
        for (size_t i = 0; i < dhd_ / 2; ++i) dinv_.push_back(static_cast<float>(std::pow(static_cast<double>(dtheta_), -2.0 * i / dhd_)));
        // the tokens
        special_.assign(V_, 0);
        for (size_t id = 0; id < V_; ++id) {
            const std::string t = tok_.token(static_cast<int32_t>(id));
            special_[id] = t.size() >= 4 && t.compare(0, 2, "<|") == 0 && t.compare(t.size() - 2, 2, "|>") == 0;
        }
        for (const char* t : {"\xE2\x96\x81", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|unklang|>"})
            if (tok_.id(t) < 0) throw std::runtime_error(std::string("cohere: the tokenizer has no ") + t);
        info_.model = "cohere";
        info_.max_tokens = 512;                                   // its default a chunk
        info_.sample_rate = 16000;
        info_.window_seconds = 35;
        info_.flags = kLanguage | kDetect;
        for (const char* c : kLanguages) {
            if (tok_.id(std::string("<|") + c + "|>") < 0) continue;
            info_.languages += (info_.languages.empty() ? "" : "\n") + std::string(c);
            lang_ids_.emplace_back(c, tok_.id(std::string("<|") + c + "|>"));
        }
        info_.default_language = "";
        if (timing()) std::fprintf(stderr, "  timing cohere: the CPU parts loaded, %.2f s\n", since(t0));
        if (kernels) {
            gemms_ = make_slot_npu(g, std::move(kernels), device, pool_, kCohereNanoKernels, "strixflow-cohere2-pack-v1", "cohere",
                                   [this](const std::string& s, size_t K, size_t N) { return slot_weight(s, K, N); });
            // the NPU holds these GEMMs: their CPU copies go (the biases and sizes stay)
            const auto drop = [](PackedLinear& p) {
                cpu_text::avector<uint16_t>().swap(p.w);
                p.L.w = nullptr;
            };
            for (ELayer& L : enc_)
                for (PackedLinear* p : {&L.ff1gu, &L.ff1d, &L.ff2gu, &L.ff2d, &L.qkv, &L.o, &L.pw1, &L.pw2}) drop(*p);
            drop(bridge_);
            for (DLayer& L : dec_) drop(L.ckv);
        } else {
            gemms_ = make_cpu_gemms(pool_);
        }
        if (timing()) std::fprintf(stderr, "  timing cohere: loaded, %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return gemms_->npu(); }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        std::string language = request.language;
        for (char& c : language) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (language == "auto") language.clear();
        if (!language.empty() && std::none_of(lang_ids_.begin(), lang_ids_.end(), [&](const auto& p) { return p.first == language; }))
            throw std::invalid_argument("the model has no language '" + request.language + "'");
        const std::vector<int32_t> prompt = {tok_.id("\xE2\x96\x81"), tok_.id("<|startofcontext|>"), tok_.id("<|startoftranscript|>"),
                                             tok_.id("<|pnc|>"), tok_.id("<|verbatim|>"),
                                             tok_.id("<|" + (language.empty() ? std::string("unklang") : language) + "|>")};
        const size_t max_tokens = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens) : 512;
        Result result;
        result.language = language;
        if (audio.size() < 320) return result;
        auto chunks = quiet_chunks(audio, 35 * 16000, 80000, 1600);
        pad_last_piece<int64_t>(chunks, 320);
        for (size_t c = 0; c < chunks.size(); ++c) {
            if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks.size()))) throw Cancelled();
            const auto [a, b] = chunks[c];
            const std::vector<float> clip(audio.begin() + a, audio.begin() + b);
            std::string lang = language;
            const std::string text = trim(transcribe_chunk(clip, prompt, max_tokens, lang, result));
            if (result.language.empty() && !lang.empty()) result.language = lang;
            if (!text.empty()) {
                if (!result.text.empty() && lang != "zh" && lang != "ja") result.text += ' ';
                result.text += text;
            }
            result.segments.push_back({text, static_cast<double>(a) / 16000, static_cast<double>(b) / 16000});
            ++result.windows;
        }
        return result;
    }

private:
    // an NPU slot's weight from the GGUF ("l<j>.<name>" of the encoder, "bridge", "d<j>.ckv" of the decoder)
    std::vector<float> slot_weight(const std::string& slot, size_t K, size_t N) const {
        const gguf::File& g = *g_;
        if (slot == "bridge") return as_b(g.floats("multi_modal_projector.linear.weight", DD_ * D_), DD_, D_, K, N);
        const size_t dot = slot.find('.');
        if (dot == std::string::npos) throw std::runtime_error("cohere: an unknown NPU slot " + slot);
        const std::string n = slot.substr(dot + 1), j = slot.substr(1, dot - 1);
        if (slot[0] == 'd' && n == "ckv") {
            const std::string p = "decoder.layers." + j + ".encoder_attn.";
            const size_t q = DH_ * dhd_;
            return as_b(cat(g.floats(p + "k_proj.weight", q * DD_), g.floats(p + "v_proj.weight", q * DD_)), 2 * q, DD_, K, N);
        }
        const std::string p = "encoder.layers." + j + ".";
        if (n == "ff1gu" || n == "ff2gu") {
            const std::string q = p + "feed_forward" + n.substr(2, 1) + ".";
            return as_b(cat(g.floats(q + "gate_proj.weight", F_ * D_), g.floats(q + "up_proj.weight", F_ * D_)), 2 * F_, D_, K, N);
        }
        if (n == "ff1d" || n == "ff2d") return as_b(g.floats(p + "feed_forward" + n.substr(2, 1) + ".down_proj.weight", D_ * F_), D_, F_, K, N);
        if (n == "qkv")
            return as_b(cat(cat(g.floats(p + "self_attn.q_proj.weight", D_ * D_), g.floats(p + "self_attn.k_proj.weight", D_ * D_)),
                            g.floats(p + "self_attn.v_proj.weight", D_ * D_)),
                        3 * D_, D_, K, N);
        if (n == "o") return as_b(g.floats(p + "self_attn.o_proj.weight", D_ * D_), D_, D_, K, N);
        if (n == "pw1") return as_b(g.floats(p + "conv.pointwise_conv1.weight", 2 * D_ * D_), 2 * D_, D_, K, N);
        if (n == "pw2") return as_b(g.floats(p + "conv.pointwise_conv2.weight", D_ * D_), D_, D_, K, N);
        throw std::runtime_error("cohere: an unknown NPU slot " + slot);
    }

    // y = x L^T + b (fp32 rows of `in` values): bf16 inputs, the GEMM (NPU or CPU), the bias in fp32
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

    void rms(const std::vector<float>& w, const float* x, float* y, size_t rows, size_t n, float eps) {
        pool_.run(rows, [&](size_t t) { cpu_text::rms_row(x + t * n, y + t * n, n, w.data(), eps); });
    }

    // x += 0.5 down(silu(gate(h)) up(h)), h = RMSNorm(x)
    void ffn(const std::string& slot, const std::vector<float>& n, const PackedLinear& gu, const PackedLinear& dn, float* x, size_t T) {
        avector<float> h(T * D_), u(T * 2 * F_), m(T * F_), y(T * D_);
        rms(n, x, h.data(), T, D_, eps_);
        lin(slot + "gu", gu, h.data(), T, D_, u.data(), 2 * F_);
        pool_.run(T, [&](size_t t) {
            const float* r = u.data() + t * 2 * F_;
            float* o = m.data() + t * F_;
            for (size_t i = 0; i < F_; ++i) o[i] = cpu_text::silu(r[i]) * r[F_ + i];
        });
        lin(slot + "d", dn, m.data(), T, F_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += 0.5f * y[t * D_ + i];
        });
    }

    // per-head RMSNorm with weight w and NeoX RoPE at position pos (inv: the inverse frequencies), one head of dim values
    static void norm_rope(float* v, size_t dim, const float* w, float eps, const std::vector<float>& inv, size_t pos) {
        cpu_text::rms_row(v, v, dim, w, eps);
        const size_t half = dim / 2;
        for (size_t i = 0; i < half; ++i) {
            const double ang = static_cast<double>(static_cast<float>(pos) * inv[i]);
            const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
            const float a = v[i], b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }

    void attention(const std::string& slot, const ELayer& L, float* x, size_t T) {
        avector<float> h(T * D_), qkv(T * 3 * D_), core(T * D_), y(T * D_);
        rms(L.n_att, x, h.data(), T, D_, eps_);
        lin(slot + "qkv", L.qkv, h.data(), T, D_, qkv.data(), 3 * D_);
        pool_.run(T, [&](size_t t) {
            float* r = qkv.data() + t * 3 * D_;
            for (size_t hh = 0; hh < H_; ++hh) {
                norm_rope(r + hh * hd_, hd_, L.qn.data(), eps_, einv_, t);
                norm_rope(r + D_ + hh * hd_, hd_, L.kn.data(), eps_, einv_, t);
            }
        });
        const auto ta = std::chrono::steady_clock::now();
        cpu_text::attention(pool_, qkv.data(), 3 * D_, qkv.data() + D_, 3 * D_, qkv.data() + 2 * D_, 3 * D_, core.data(), D_, T, H_, H_,
                            hd_, 1.f / std::sqrt(static_cast<float>(hd_)), false);
        att_s_ += since(ta);
        lin(slot + "o", L.o, core.data(), T, D_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
        });
    }

    void convolution(const std::string& slot, const ELayer& L, float* x, size_t T) {
        avector<float> h(T * D_), u(T * 2 * D_), gl(T * D_), cv(T * D_), y(T * D_);
        rms(L.n_conv, x, h.data(), T, D_, eps_);
        lin(slot + "pw1", L.pw1, h.data(), T, D_, u.data(), 2 * D_);
        pool_.run(T, [&](size_t t) {
            const float* a = u.data() + t * 2 * D_;
            float* o = gl.data() + t * D_;
            for (size_t c = 0; c < D_; ++c) o[c] = a[c] * cpu_text::sigmoid(a[D_ + c]);
        });
        const ptrdiff_t half = static_cast<ptrdiff_t>(K_ / 2);
        pool_.run(T, [&](size_t t) {
            float* o = cv.data() + t * D_;
            for (size_t c = 0; c < D_; ++c) o[c] = L.dwb[c];
            for (size_t k = 0; k < K_; ++k) {
                const ptrdiff_t s = static_cast<ptrdiff_t>(t + k) - half;
                if (s < 0 || s >= static_cast<ptrdiff_t>(T)) continue;
                const float* in = gl.data() + static_cast<size_t>(s) * D_;
                const float* w = L.dw.data() + k * D_;
                for (size_t c = 0; c < D_; ++c) o[c] += w[c] * in[c];
            }
            for (size_t c = 0; c < D_; ++c) o[c] = cpu_text::silu(o[c]);
        });
        lin(slot + "pw2", L.pw2, cv.data(), T, D_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
        });
    }

    // the encoder's output [T][D] of a chunk's features
    avector<float> encode(const std::vector<float>& feats, size_t frames, size_t* rows) {
        size_t T = 0;
        const auto ts = std::chrono::steady_clock::now();
        const std::vector<float> s = sub_.run(feats, frames, pool_, isa_, &T);
        sub_s_ = since(ts);
        avector<float> x(s.begin(), s.end());
        for (size_t l = 0; l < L_; ++l) {
            const ELayer& L = enc_[l];
            const std::string p = "l" + std::to_string(l) + ".";
            ffn(p + "ff1", L.n_ff1, L.ff1gu, L.ff1d, x.data(), T);
            attention(p, L, x.data(), T);
            convolution(p, L, x.data(), T);
            ffn(p + "ff2", L.n_ff2, L.ff2gu, L.ff2d, x.data(), T);
        }
        rms(out_norm_, x.data(), x.data(), T, D_, eps_);
        *rows = T;
        return x;
    }

    // one decoder step: the logits' best token after `token` at `pos`
    int32_t step(int32_t token, size_t pos, size_t T) {
        const size_t q = DH_ * dhd_, kv = DKV_ * dhd_, group = DH_ / DKV_;
        avector<float> x(DD_), h(DD_), qkv(q + 2 * kv), att(q), y(std::max(DD_, 2 * DF_)), m(DF_);
        std::copy(embed_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(token) * DD_),
                  embed_.begin() + static_cast<ptrdiff_t>((static_cast<size_t>(token) + 1) * DD_), x.begin());
        const float scale = 1.f / std::sqrt(static_cast<float>(dhd_));
        const auto one = [&](const PackedLinear& L, const float* in, size_t n, float* out) {
            xb1_.resize(n + 32);
            cpu_text::bf16_row(isa_, in, nullptr, 1.f, xb1_.data(), n);
            cpu_text::gemm(pool_, isa_, 1, {{xb1_.data(), n + 32, &L.L, out, L.L.out, false}});
        };
        for (size_t l = 0; l < DL_; ++l) {
            const DLayer& L = dec_[l];
            // self attention
            cpu_text::rms_row(x.data(), h.data(), DD_, L.n_self.data(), deps_);
            one(L.sqkv, h.data(), DD_, qkv.data());
            for (size_t hh = 0; hh < DH_; ++hh) norm_rope(qkv.data() + hh * dhd_, dhd_, L.sqn.data(), deps_, dinv_, pos);
            for (size_t hh = 0; hh < DKV_; ++hh) norm_rope(qkv.data() + q + hh * dhd_, dhd_, L.skn.data(), deps_, dinv_, pos);
            std::copy(qkv.begin() + q, qkv.begin() + q + kv, kc_[l].begin() + pos * kv);
            std::copy(qkv.begin() + q + kv, qkv.begin() + q + 2 * kv, vc_[l].begin() + pos * kv);
            const size_t n = pos + 1;
            pool_.run(DH_, [&](size_t hh) {
                const float* qh = qkv.data() + hh * dhd_;
                const size_t gk = hh / group;
                std::vector<float> s(n);
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < n; ++j) {
                    const float* k = kc_[l].data() + j * kv + gk * dhd_;
                    float d = 0.f;
                    for (size_t e = 0; e < dhd_; ++e) d += qh[e] * k[e];
                    s[j] = d * scale;
                    mx = std::max(mx, s[j]);
                }
                double z = 0;
                for (size_t j = 0; j < n; ++j) z += s[j] = std::exp(s[j] - mx);
                float* o = att.data() + hh * dhd_;
                std::fill(o, o + dhd_, 0.f);
                for (size_t j = 0; j < n; ++j) {
                    const float* v = vc_[l].data() + j * kv + gk * dhd_;
                    for (size_t e = 0; e < dhd_; ++e) o[e] += s[j] * v[e];
                }
                const float inv = static_cast<float>(1.0 / z);
                for (size_t e = 0; e < dhd_; ++e) o[e] *= inv;
            });
            one(L.so, att.data(), q, y.data());
            for (size_t i = 0; i < DD_; ++i) x[i] += y[i];
            // cross attention
            cpu_text::rms_row(x.data(), h.data(), DD_, L.n_cross.data(), deps_);
            one(L.cq, h.data(), DD_, att.data());
            for (size_t hh = 0; hh < DH_; ++hh) cpu_text::rms_row(att.data() + hh * dhd_, att.data() + hh * dhd_, dhd_, L.cqn.data(), deps_);
            avector<float> co(q);
            pool_.run(DH_, [&](size_t hh) {
                const float* qh = att.data() + hh * dhd_;
                std::vector<float> s(T);
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < T; ++j) {
                    const float* k = ck_[l].data() + j * q + hh * dhd_;
                    float d = 0.f;
                    for (size_t e = 0; e < dhd_; ++e) d += qh[e] * k[e];
                    s[j] = d * scale;
                    mx = std::max(mx, s[j]);
                }
                double z = 0;
                for (size_t j = 0; j < T; ++j) z += s[j] = std::exp(s[j] - mx);
                float* o = co.data() + hh * dhd_;
                std::fill(o, o + dhd_, 0.f);
                for (size_t j = 0; j < T; ++j) {
                    const float* v = cv_[l].data() + j * q + hh * dhd_;
                    for (size_t e = 0; e < dhd_; ++e) o[e] += s[j] * v[e];
                }
                const float inv = static_cast<float>(1.0 / z);
                for (size_t e = 0; e < dhd_; ++e) o[e] *= inv;
            });
            one(L.co, co.data(), q, y.data());
            for (size_t i = 0; i < DD_; ++i) x[i] += y[i];
            // the MLP
            cpu_text::rms_row(x.data(), h.data(), DD_, L.n_ffn.data(), deps_);
            one(L.gu, h.data(), DD_, y.data());
            for (size_t i = 0; i < DF_; ++i) m[i] = cpu_text::silu(y[i]) * y[DF_ + i];
            one(L.down, m.data(), DF_, y.data());
            for (size_t i = 0; i < DD_; ++i) x[i] += y[i];
        }
        cpu_text::rms_row(x.data(), h.data(), DD_, dec_norm_.data(), deps_);
        logit_.resize(logits_.L.out);
        one(logits_, h.data(), DD_, logit_.data());
        size_t best = 0;
        for (size_t i = 1; i < V_; ++i)
            if (logit_[i] > logit_[best]) best = i;
        return static_cast<int32_t>(best);
    }

    std::string transcribe_chunk(const std::vector<float>& clip, const std::vector<int32_t>& prompt, size_t max_tokens, std::string& lang,
                                 Result& result) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t frames = 0;
        const std::vector<float> feats = nemo_log_mel(clip, mel_, pool_, &frames);
        const double mel_s = since(t0);
        size_t T = 0;
        const avector<float> enc = encode(feats, frames, &T);
        // the decoder's memory: the bridge, each layer's cross keys (k_norm per head) and values
        const size_t q = DH_ * dhd_, kv = DKV_ * dhd_;
        {
            avector<float> br(T * DD_), kvb(T * 2 * q);
            lin("bridge", bridge_, enc.data(), T, D_, br.data(), DD_);
            ck_.assign(DL_, {});
            cv_.assign(DL_, {});
            for (size_t l = 0; l < DL_; ++l) {
                lin("d" + std::to_string(l) + ".ckv", dec_[l].ckv, br.data(), T, DD_, kvb.data(), 2 * q);
                ck_[l].resize(T * q);
                cv_[l].resize(T * q);
                pool_.run(T, [&](size_t t) {
                    const float* r = kvb.data() + t * 2 * q;
                    float* k = ck_[l].data() + t * q;
                    for (size_t hh = 0; hh < DH_; ++hh) cpu_text::rms_row(r + hh * dhd_, k + hh * dhd_, dhd_, dec_[l].ckn.data(), deps_);
                    std::copy(r + q, r + 2 * q, cv_[l].data() + t * q);
                });
            }
        }
        result.encode_seconds += since(t0);
        if (timing())
            std::fprintf(stderr, "  timing cohere: %zu frames: mel %.3f s, encoder %.3f s (subsampling %.3f s, %zu GEMMs %.3f s, attention %.3f s)\n",
                         T, mel_s, since(t0) - mel_s, sub_s_, gemm_calls_, gemm_s_, att_s_);
        att_s_ = 0;
        gemm_s_ = 0;
        gemm_calls_ = 0;
        const auto t1 = std::chrono::steady_clock::now();
        const size_t cap = std::min(ctx_, prompt.size() + max_tokens);
        kc_.assign(DL_, std::vector<float>(cap * kv, 0.f));
        vc_.assign(DL_, std::vector<float>(cap * kv, 0.f));
        std::vector<int32_t> out;
        int32_t next = 0;
        for (size_t s = 0; s + 1 < prompt.size() + max_tokens && s < cap; ++s) {
            const int32_t tok = s < prompt.size() ? prompt[s] : next;
            const int32_t best = step(tok, s, T);
            if (s + 1 < prompt.size()) continue;
            next = best;
            if (next == eos_) break;
            out.push_back(next);
        }
        std::vector<int32_t> spoken;
        for (const int32_t id : out) {
            if (!special_[static_cast<size_t>(id)]) {
                spoken.push_back(id);
                continue;
            }
            if (lang.empty())
                for (const auto& [code, lid] : lang_ids_)
                    if (lid == id) lang = code;
        }
        result.decode_seconds += since(t1);
        if (timing()) std::fprintf(stderr, "  timing cohere: %zu tokens decoded in %.3f s\n", out.size(), since(t1));
        return spoken.empty() ? std::string() : tok_.decode(spoken);
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    size_t D_ = 0, L_ = 0, H_ = 0, hd_ = 0, F_ = 0, K_ = 0, DD_ = 0, DL_ = 0, DH_ = 0, DKV_ = 0, dhd_ = 0, DF_ = 0, V_ = 0, ctx_ = 0;
    float eps_ = 1e-5f, deps_ = 1e-5f, etheta_ = 10000.f, dtheta_ = 10000.f;
    int32_t eos_ = 3;
    Tokenizer tok_;
    std::vector<uint8_t> special_;
    std::vector<std::pair<std::string, int32_t>> lang_ids_;
    Info info_;
    NemoMel mel_;
    DwStriding sub_;
    std::vector<ELayer> enc_;
    std::vector<float> out_norm_, dec_norm_, embed_, einv_, dinv_;
    PackedLinear bridge_, logits_;
    std::vector<DLayer> dec_;
    std::vector<std::vector<float>> ck_, cv_, kc_, vc_;
    std::unique_ptr<GraniteGemms> gemms_;
    avector<uint16_t> xb_, xb1_;
    std::vector<float> logit_;
    double gemm_s_ = 0, sub_s_ = 0, att_s_ = 0;
    size_t gemm_calls_ = 0;
};

}  // namespace

std::unique_ptr<Engine> make_cohere_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                           const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                           const Options& options) {
    return std::make_unique<Cohere>(std::move(g), std::move(kernels), device, make_tokenizer, options);
}

}  // namespace open_diffusion::asr

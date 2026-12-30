// NVIDIA's FastConformer speech recognizers from audio.cpp's GGUF files (see asr.hpp):
//
//   parakeet   Parakeet TDT 0.6B v3 (audio.cpp's parakeet_tdt): 24 layers at 1024 (Hugging Face's names), a TDT decoder
//              (an LSTM prediction network of two layers at 640, the joint, five durations), greedy TDT decoding with
//              word times from the tokens' frames and durations; 25 languages, detected by the model.
//   canary     Canary 180M Flash (canary_asr): 17 layers at 512 (NeMo's names), NeMo's Transformer decoder (4 layers at
//              1024, pre-LN, fixed sinusoidal positions) with the canary2 prompt; en, de, es, fr.
//   cohere0326 Cohere Transcribe 03-2026 (cohere_asr): 48 layers at 1280, the same decoder at 8 layers with Cohere's
//              prompt; 14 languages.
//
// The encoder (NeMo's ConformerEncoder, rel_pos): the dw_striding subsampling with ReLU (asr_nemo.hpp), then per layer
// a half-step feed forward (SiLU), Transformer-XL relative-position self attention (q + u against the keys, q + v against
// the projected sinusoidal positions shifted by i - j), the convolution module (GLU, a depthwise convolution of 9 with
// its batch norm folded, SiLU), a second half-step feed forward and a LayerNorm. Its GEMMs (every Linear, the position
// projection included) run on the NPU where the model's kernel set serves them (conformer_pipeline.py, asr_npu.cpp's
// slot GEMMs), the rest on the CPU in fp32; the decoders on the CPU.
//
// Why the attention is the host's: the position term (q + v) P(i - j) is a bias of every score that depends on the
// query and on i - j. dit_fa has no score-bias input, and the exact rewrite as extra key columns (Granite's finding,
// README) needs one column per relative position: the attention here is over the whole window (1500 frames), not
// Granite's blocks of 128, so a head would grow from 64 or 128 to well over 1000 values. The attention is a few percent
// of the encoder's arithmetic.
#include "asr.hpp"
#include "asr_chunks.hpp"
#include "asr_family.hpp"
#include "asr_impl.hpp"
#include "asr_nemo.hpp"

#include "engine.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <array>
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

const std::string kMeta = "\xE2\x96\x81";   // SentencePiece's word marker

// ---------------------------------------------------------------------------------------------------- SentencePiece
// A SentencePiece model's pieces (ModelProto: field 1 repeated SentencePiece {1: piece, 2: score, 3: type}).
struct Piece {
    std::string text;
    int type = 1;                                   // 1 normal, 2 unknown, 3 control, 4 user defined, 6 byte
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

// pieces -> text: byte pieces as bytes, the word marker as a space, the leading space dropped
std::string sentencepiece_text(const std::vector<Piece>& vocab, const std::vector<int32_t>& ids) {
    std::string s;
    for (const int32_t id : ids) {
        const Piece& pc = vocab.at(static_cast<size_t>(id));
        if (pc.type == 6 && pc.text.size() == 6 && pc.text.compare(0, 3, "<0x") == 0) {
            s.push_back(static_cast<char>(std::stoi(pc.text.substr(3, 2), nullptr, 16)));
            continue;
        }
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

// ---------------------------------------------------------------------------------------------------- helpers

// The attention's rows (AVX2 where the CPU has it, as cpu_text's elementwise rows: MSVC vectorizes neither exp nor
// these loops by itself). s[j] += a k[j] + b p[j]
#if CPU_TEXT_X86
CPU_TEXT_AVX2 inline void rel_row_avx2(float* s, const float* k, const float* p, float a, float b, size_t n) {
    const __m256 va = _mm256_set1_ps(a), vb = _mm256_set1_ps(b);
    size_t j = 0;
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(s + j, _mm256_fmadd_ps(vb, _mm256_loadu_ps(p + j), _mm256_fmadd_ps(va, _mm256_loadu_ps(k + j), _mm256_loadu_ps(s + j))));
    for (; j < n; ++j) s[j] += a * k[j] + b * p[j];
}

CPU_TEXT_AVX2 inline void axpy_avx2(float* y, const float* x, float a, size_t n) {
    const __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}

// s = exp(s scale - max) for n values: the sum
CPU_TEXT_AVX2 inline double softmax_avx2(float* s, size_t n, float scale) {
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < n; ++j) mx = std::max(mx, s[j] *= scale);
    const __m256 m = _mm256_set1_ps(mx);
    double z = 0;
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256 e = cpu_text::exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(s + j), m));
        _mm256_storeu_ps(s + j, e);
        alignas(32) float t[8];
        _mm256_store_ps(t, e);
        for (float v : t) z += v;
    }
    for (; j < n; ++j) z += s[j] = std::exp(s[j] - mx);
    return z;
}
#endif

const bool kAvx2 = cpu_text::best_isa() != cpu_text::Isa::scalar;

inline void rel_row(float* s, const float* k, const float* p, float a, float b, size_t n) {
#if CPU_TEXT_X86
    if (kAvx2) return rel_row_avx2(s, k, p, a, b, n);
#endif
    for (size_t j = 0; j < n; ++j) s[j] += a * k[j] + b * p[j];
}

inline void axpy(float* y, const float* x, float a, size_t n) {
#if CPU_TEXT_X86
    if (kAvx2) return axpy_avx2(y, x, a, n);
#endif
    for (size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

inline double softmax_row(float* s, size_t n, float scale) {
#if CPU_TEXT_X86
    if (kAvx2) return softmax_avx2(s, n, scale);
#endif
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < n; ++j) mx = std::max(mx, s[j] *= scale);
    double z = 0;
    for (size_t j = 0; j < n; ++j) z += s[j] = std::exp(s[j] - mx);
    return z;
}

// A Linear's weight w [out][in] as dit_gemm's B [K][N] (zeros past in and out).
std::vector<float> as_b(const std::vector<float>& w, size_t out, size_t in, size_t K, size_t N) {
    if (w.size() != out * in || in > K || out > N) throw std::runtime_error("fastconformer: a weight is larger than its NPU slot");
    std::vector<float> b(K * N, 0.f);
    for (size_t o = 0; o < out; ++o)
        for (size_t i = 0; i < in; ++i) b[i * N + o] = w[o * in + i];
    return b;
}

std::vector<float> cat(std::vector<float> a, const std::vector<float>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Norm {
    std::vector<float> w, b;
};

struct Layer {
    Norm ff1n, attn, conv, ff2n, out;
    PackedLinear ff1a, ff1b, ff2a, ff2b, qkv, o, pos, pw1, pw2;
    std::vector<float> bu, bv;                      // [heads][head_dim]
    std::vector<float> dw, dwb;                     // [kernel][channels] with the batch norm folded, [channels]
};

// NeMo's Transformer decoder layer (pre-LN)
struct DLayer {
    Norm n1, n2, n3;
    PackedLinear sqkv, so, cq, ckv, co, fin, fout;
};

enum class Kind { kParakeet, kCanary, kCohere0326 };

class FastConformer final : public Engine {
public:
    FastConformer(std::shared_ptr<const gguf::File> gp, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
                  const MakeTokenizer& make_tokenizer, const Options&, Kind kind)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()), kind_(kind) {
        const auto t0 = std::chrono::steady_clock::now();
        const gguf::File& g = *g_;
        const json cfg = json::parse(model_text(g, "config.json"));
        hf_ = kind_ == Kind::kParakeet;
        if (hf_) {
            const json& e = cfg.at("encoder_config");
            D_ = e.at("hidden_size").get<size_t>();
            L_ = e.at("num_hidden_layers").get<size_t>();
            H_ = e.at("num_attention_heads").get<size_t>();
            F_ = e.at("intermediate_size").get<size_t>();
            K_ = e.at("conv_kernel_size").get<size_t>();
            mels_ = e.at("num_mel_bins").get<size_t>();
            xscale_ = e.value("scale_input", true) || e.value("subsampling_scale_mode", std::string("legacy")) != "config"
                          ? std::sqrt(static_cast<float>(D_)) : 1.f;
            if (e.at("subsampling_factor").get<size_t>() != 8 || e.at("subsampling_conv_channels").get<size_t>() != 256)
                throw std::runtime_error("parakeet: an unsupported subsampling");
        } else {
            const json& e = cfg.at("encoder");
            D_ = e.at("d_model").get<size_t>();
            L_ = e.at("n_layers").get<size_t>();
            H_ = e.at("n_heads").get<size_t>();
            F_ = D_ * e.at("ff_expansion_factor").get<size_t>();
            K_ = e.at("conv_kernel_size").get<size_t>();
            mels_ = e.at("feat_in").get<size_t>();
            xscale_ = e.value("xscaling", true) ? std::sqrt(static_cast<float>(D_)) : 1.f;
            if (e.at("subsampling").get<std::string>() != "dw_striding" || e.at("subsampling_factor").get<size_t>() != 8 ||
                e.at("self_attention_model").get<std::string>() != "rel_pos" || e.at("subsampling_conv_channels").get<size_t>() != 256)
                throw std::runtime_error("fastconformer: an unsupported encoder");
        }
        hd_ = D_ / H_;
        if (hd_ * H_ != D_ || K_ % 2 == 0 || mels_ != 128) throw std::runtime_error("fastconformer: an unsupported configuration");
        npu_ = kernels != nullptr;
        load_frontend();
        load_encoder();
        if (kind_ == Kind::kParakeet) load_tdt(cfg, make_tokenizer);
        else load_transformer(cfg);
        if (timing()) std::fprintf(stderr, "  timing %s: the CPU parts loaded, %.2f s\n", info_.model.c_str(), since(t0));
        if (kernels) {
            const std::string fam = kernels_for(g, info_.model);
            gemms_ = make_slot_npu(g, std::move(kernels), device, pool_, fam, "strixflow-conformer-pack-v1", info_.model,
                                   [this](const std::string& s, size_t K, size_t N) { return slot_weight(s, K, N); });
            // the NPU holds the projection to the decoder too: its CPU copy goes (its bias and sizes stay)
            drop(kind_ == Kind::kParakeet ? eproj_ : bridge_);
        } else {
            gemms_ = make_cpu_gemms(pool_);
        }
        if (timing()) std::fprintf(stderr, "  timing %s: loaded, %.2f s\n", info_.model.c_str(), since(t0));
    }

    const Info& info() const override { return info_; }
    bool npu() const override { return gemms_->npu(); }

    static void drop(PackedLinear& p) {
        cpu_text::avector<uint16_t>().swap(p.w);
        p.L.w = nullptr;
    }

    Result transcribe(const std::vector<float>& audio, const Request& request, const Progress& progress) override {
        std::string language = request.language;
        for (char& c : language) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (language == "auto") language.clear();
        if (!language.empty() && kind_ != Kind::kParakeet && !(std::find(langs_.begin(), langs_.end(), language) != langs_.end()))
            throw std::invalid_argument("the model has no language '" + request.language + "'");
        if (kind_ == Kind::kParakeet) language.clear();     // Parakeet detects it and takes none
        else if (language.empty()) language = "en";
        Result result;
        result.language = language;
        if (audio.size() < 320) return result;
        if (kind_ == Kind::kParakeet) transcribe_tdt(audio, request, progress, result);
        else transcribe_seq2seq(audio, language, request, progress, result);
        if (!request.timestamps) result.words.clear();
        return result;
    }

private:
    // ---- names: Hugging Face's (Parakeet) or NeMo's (Canary, Cohere 03-2026)
    std::string pick(const std::string& p, std::initializer_list<const char*> names) const {
        for (const char* n : names)
            if (g_->has_tensor(p + n)) return p + n;
        throw std::runtime_error("fastconformer: no " + p + *names.begin());
    }
    std::vector<float> bias(const std::string& weight, size_t n) const {
        const std::string b = weight.substr(0, weight.size() - 6) + "bias";
        return g_->has_tensor(b) ? g_->floats(b, n) : std::vector<float>();
    }
    std::vector<float> w(const std::string& name, size_t n) const { return g_->floats(name, n); }

    void load_frontend() {
        mel_.mels = 128;
        mel_.preemphasis = 0.97f;
        if (kind_ == Kind::kParakeet) {
            mel_.precise_window = true;
            mel_.norm_f64 = true;
        } else if (kind_ == Kind::kCanary) {
            mel_.window = w("preprocessor.featurizer.window", 400);
            mel_.bank = w("preprocessor.featurizer.fb", 128 * 257);
        } else {
            mel_.dither = 1e-5f;
            mel_.dither_mode = NemoMel::kBoxMuller16;
        }
        const std::string sp = hf_ ? "encoder.subsampling.layers." : "encoder.pre_encode.conv.";
        sub_.load(*g_, {sp + "0", sp + "2", sp + "3", sp + "5", sp + "6"}, hf_ ? "encoder.subsampling.linear" : "encoder.pre_encode.out",
                  256, 128, D_, false);
        if (xscale_ != 1.f) {
            // xscaling folded into the subsampling's Linear (weight and bias)
            const std::string ln = hf_ ? "encoder.subsampling.linear" : "encoder.pre_encode.out";
            std::vector<float> lw = w(ln + ".weight", D_ * 256 * 16), lb = w(ln + ".bias", D_);
            for (float& v : lw) v *= xscale_;
            for (float& v : lb) v *= xscale_;
            sub_.linear = PackedLinear(lw, D_, 256 * 16, lb);
        }
    }

    // a Linear of the encoder (or the projection to the decoder): packed for the CPU, or its sizes and bias only where
    // the NPU holds its weight
    static PackedLinear shape_only(size_t out, size_t in, const std::vector<float>& b) {
        PackedLinear p;
        const size_t padded = (out + 15) / 16 * 16;
        if (!b.empty()) {
            p.b.assign(padded, 0.f);
            std::copy(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(std::min(out, b.size())), p.b.begin());
        }
        p.L.w = nullptr;
        p.L.b = p.b.empty() ? nullptr : p.b.data();
        p.L.out = padded;
        p.L.in = in;
        return p;
    }
    PackedLinear enc_linear(const std::string& name, size_t out, size_t in, const std::vector<float>& b) const {
        return npu_ ? shape_only(out, in, b) : PackedLinear(w(name, out * in), out, in, b);
    }

    void load_encoder() {
        for (size_t l = 0; l < L_; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            Layer L;
            const auto norm = [&](const char* n) { return Norm{w(p + n + ".weight", D_), w(p + n + ".bias", D_)}; };
            L.ff1n = norm("norm_feed_forward1");
            L.attn = norm("norm_self_att");
            L.conv = norm("norm_conv");
            L.ff2n = norm("norm_feed_forward2");
            L.out = norm("norm_out");
            for (int f = 1; f <= 2; ++f) {
                const std::string q = p + "feed_forward" + std::to_string(f) + ".";
                const std::string a = q + "linear1.weight", b = q + "linear2.weight";
                (f == 1 ? L.ff1a : L.ff2a) = enc_linear(a, F_, D_, bias(a, F_));
                (f == 1 ? L.ff1b : L.ff2b) = enc_linear(b, D_, F_, bias(b, D_));
            }
            const std::string q = pick(p + "self_attn.", {"q_proj.weight", "linear_q.weight"});
            const std::string k = pick(p + "self_attn.", {"k_proj.weight", "linear_k.weight"});
            const std::string v = pick(p + "self_attn.", {"v_proj.weight", "linear_v.weight"});
            const std::string o = pick(p + "self_attn.", {"o_proj.weight", "linear_out.weight"});
            std::vector<float> qb = bias(q, D_), kb = bias(k, D_), vb = bias(v, D_), b3;
            if (!qb.empty() || !kb.empty() || !vb.empty()) {
                qb.resize(D_, 0.f);
                kb.resize(D_, 0.f);
                vb.resize(D_, 0.f);
                b3 = cat(cat(qb, kb), vb);
            }
            L.qkv = npu_ ? shape_only(3 * D_, D_, b3) : PackedLinear(cat(cat(w(q, D_ * D_), w(k, D_ * D_)), w(v, D_ * D_)), 3 * D_, D_, b3);
            L.o = enc_linear(o, D_, D_, bias(o, D_));
            L.pos = enc_linear(pick(p + "self_attn.", {"relative_k_proj.weight", "linear_pos.weight"}), D_, D_, {});
            L.bu = w(pick(p + "self_attn.", {"bias_u", "pos_bias_u"}), D_);
            L.bv = w(pick(p + "self_attn.", {"bias_v", "pos_bias_v"}), D_);
            const std::string c1 = p + "conv.pointwise_conv1.weight", c2 = p + "conv.pointwise_conv2.weight";
            L.pw1 = enc_linear(c1, 2 * D_, D_, bias(c1, 2 * D_));
            L.pw2 = enc_linear(c2, D_, D_, bias(c2, D_));
            const std::string dwn = p + "conv.depthwise_conv.weight";
            const std::vector<float> dw = w(dwn, D_ * K_);
            std::vector<float> db = bias(dwn, D_);
            db.resize(D_, 0.f);
            const std::string bn = g_->has_tensor(p + "conv.batch_norm.weight") ? p + "conv.batch_norm." : p + "conv.norm.";
            const std::vector<float> gam = w(bn + "weight", D_), bet = w(bn + "bias", D_), mean = w(bn + "running_mean", D_),
                                     var = w(bn + "running_var", D_);
            L.dw.resize(D_ * K_);
            L.dwb.resize(D_);
            for (size_t c = 0; c < D_; ++c) {
                const float s = gam[c] / std::sqrt(var[c] + 1e-5f);
                L.dwb[c] = (db[c] - mean[c]) * s + bet[c];
                for (size_t t = 0; t < K_; ++t) L.dw[t * D_ + c] = dw[c * K_ + t] * s;
            }
            layers_.push_back(std::move(L));
        }
    }

    // ---- Parakeet's TDT decoder
    void load_tdt(const json& cfg, const MakeTokenizer& make_tokenizer) {
        const gguf::File& g = *g_;
        PH_ = cfg.at("decoder_hidden_size").get<size_t>();
        V_ = cfg.at("vocab_size").get<size_t>();
        blank_ = cfg.at("blank_token_id").get<int32_t>();
        pad_ = cfg.value("pad_token_id", -1);
        max_symbols_ = cfg.value("max_symbols_per_step", 10);
        for (const auto& d : cfg.at("durations")) durations_.push_back(d.get<int32_t>());
        if (cfg.at("num_decoder_layers").get<size_t>() != 2 || durations_.empty()) throw std::runtime_error("parakeet: an unsupported decoder");
        embed_ = g.floats("decoder.embedding.weight", V_ * PH_);
        for (int l = 0; l < 2; ++l) {
            const std::string s = std::to_string(l);
            lstm_ih_[l] = PackedLinear(g.floats("decoder.lstm.weight_ih_l" + s, 4 * PH_ * PH_), 4 * PH_, PH_);
            lstm_hh_[l] = PackedLinear(g.floats("decoder.lstm.weight_hh_l" + s, 4 * PH_ * PH_), 4 * PH_, PH_);
            lstm_b_[l] = g.floats("decoder.lstm.bias_ih_l" + s, 4 * PH_);
            const std::vector<float> bh = g.floats("decoder.lstm.bias_hh_l" + s, 4 * PH_);
            for (size_t i = 0; i < 4 * PH_; ++i) lstm_b_[l][i] += bh[i];
        }
        dproj_ = linear(g, "decoder.decoder_projector.weight", PH_, PH_, "decoder.decoder_projector.bias");
        eproj_ = linear(g, "encoder_projector.weight", PH_, D_, "encoder_projector.bias");
        head_ = linear(g, "joint.head.weight", V_ + durations_.size(), PH_, "joint.head.bias");
        // the tokenizer and its special tokens (tokenizer.json's added tokens marked special)
        const std::string tj = model_text(g, "tokenizer.json");
        tok_ = make_tokenizer(tj);
        special_.assign(V_, 0);
        const json t = json::parse(tj);
        for (const auto& a : t.value("added_tokens", json::array()))
            if (a.value("special", false) && a.at("id").get<int64_t>() >= 0 && a.at("id").get<size_t>() < V_) special_[a.at("id").get<size_t>()] = 1;
        piece_.resize(V_);
        for (size_t id = 0; id < V_; ++id) piece_[id] = tok_.token(static_cast<int32_t>(id));
        info_.model = "parakeet";
        info_.sample_rate = 16000;
        info_.window_seconds = 120;
        info_.flags = kTimestamps;
        for (const char* c : {"bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl",
                              "pt", "ro", "ru", "sk", "sl", "sv", "uk"})
            info_.languages += (info_.languages.empty() ? "" : "\n") + std::string(c);
        info_.default_language = "";
    }

    // ---- NeMo's Transformer decoder (Canary, Cohere 03-2026)
    void load_transformer(const json& cfg) {
        const gguf::File& g = *g_;
        const json& dc = cfg.at("transf_decoder").at("config_dict");
        DD_ = dc.at("hidden_size").get<size_t>();
        DL_ = dc.at("num_layers").get<size_t>();
        DH_ = dc.at("num_attention_heads").get<size_t>();
        DF_ = dc.at("inner_size").get<size_t>();
        if (!dc.value("pre_ln", false) || dc.value("hidden_act", std::string("relu")) != "relu" || DD_ % DH_)
            throw std::runtime_error("fastconformer: an unsupported Transformer decoder");
        V_ = cfg.at("head").at("num_classes").get<size_t>();
        const std::string p = "transf_decoder._decoder.layers.";
        for (size_t l = 0; l < DL_; ++l) {
            const std::string q = p + std::to_string(l) + ".";
            DLayer L;
            const auto norm = [&](const std::string& n) { return Norm{w(q + n + ".weight", DD_), w(q + n + ".bias", DD_)}; };
            L.n1 = norm("layer_norm_1");
            L.n2 = norm("layer_norm_2");
            L.n3 = norm("layer_norm_3");
            const auto qkv = [&](const std::string& s, std::initializer_list<const char*> nets) {
                std::vector<float> W, B;
                for (const char* n : nets) {
                    W = cat(W, w(q + s + n + ".weight", DD_ * DD_));
                    B = cat(B, w(q + s + n + ".bias", DD_));
                }
                return PackedLinear(W, DD_ * nets.size(), DD_, B);
            };
            L.sqkv = qkv("first_sub_layer.", {"query_net", "key_net", "value_net"});
            L.so = linear(g, q + "first_sub_layer.out_projection.weight", DD_, DD_, q + "first_sub_layer.out_projection.bias");
            L.cq = linear(g, q + "second_sub_layer.query_net.weight", DD_, DD_, q + "second_sub_layer.query_net.bias");
            L.ckv = qkv("second_sub_layer.", {"key_net", "value_net"});
            L.co = linear(g, q + "second_sub_layer.out_projection.weight", DD_, DD_, q + "second_sub_layer.out_projection.bias");
            L.fin = linear(g, q + "third_sub_layer.dense_in.weight", DF_, DD_, q + "third_sub_layer.dense_in.bias");
            L.fout = linear(g, q + "third_sub_layer.dense_out.weight", DD_, DF_, q + "third_sub_layer.dense_out.bias");
            dec_.push_back(std::move(L));
        }
        dnorm_ = Norm{w("transf_decoder._decoder.final_layer_norm.weight", DD_), w("transf_decoder._decoder.final_layer_norm.bias", DD_)};
        enorm_ = Norm{w("transf_decoder._embedding.layer_norm.weight", DD_), w("transf_decoder._embedding.layer_norm.bias", DD_)};
        tembed_ = w("transf_decoder._embedding.token_embedding.weight", V_ * DD_);
        const gguf::Tensor& pe = g.tensor("transf_decoder._embedding.position_embedding.pos_enc");
        max_pos_ = static_cast<size_t>(pe.count() / DD_);
        pembed_ = w("transf_decoder._embedding.position_embedding.pos_enc", max_pos_ * DD_);
        bridge_ = linear(g, "encoder_decoder_proj.weight", DD_, D_, "encoder_decoder_proj.bias");
        head_ = linear(g, "log_softmax.mlp.layer0.weight", V_, DD_, "log_softmax.mlp.layer0.bias");
        // the vocabulary: SentencePiece models (Canary: per language, at the offsets audio.cpp records)
        if (kind_ == Kind::kCanary) {
            for (const auto& it : cfg.at("audio_cpp_tokenizers")) {
                const std::string lang = it.at("language").get<std::string>();
                const size_t off = it.at("offset").get<size_t>(), size = it.at("size").get<size_t>();
                std::vector<Piece> pcs = sentencepiece_pieces(model_text(g, "tokenizer_" + lang + ".model"));
                if (off != vocab_.size() || pcs.size() != size) throw std::runtime_error("canary: the tokenizers do not match their offsets");
                vocab_.insert(vocab_.end(), pcs.begin(), pcs.end());
            }
            langs_ = {"en", "de", "es", "fr"};
            info_.model = "canary";
            info_.window_seconds = 40;
        } else {
            vocab_ = sentencepiece_pieces(model_text(g, "tokenizer.model"));
            langs_ = {"en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko"};
            info_.model = "cohere0326";
            info_.window_seconds = 35;
        }
        if (vocab_.size() != V_) throw std::runtime_error(info_.model + ": the vocabulary is not the head's size");
        eos_ = token("<|endoftext|>");
        info_.sample_rate = 16000;
        info_.flags = kLanguage;
        for (const auto& c : langs_) info_.languages += (info_.languages.empty() ? "" : "\n") + c;
        info_.default_language = "en";
    }

    int32_t token(const std::string& text) const {
        for (size_t i = 0; i < vocab_.size(); ++i)
            if (vocab_[i].text == text) return static_cast<int32_t>(i);
        throw std::runtime_error(info_.model + ": the vocabulary has no " + text);
    }

    // an NPU slot's weight from the GGUF ("l<j>.<name>" of the encoder; "proj": the encoder's projection to the decoder)
    std::vector<float> slot_weight(const std::string& slot, size_t K, size_t N) const {
        if (slot == "proj") {
            if (kind_ == Kind::kParakeet) return as_b(w("encoder_projector.weight", PH_ * D_), PH_, D_, K, N);
            return as_b(w("encoder_decoder_proj.weight", DD_ * D_), DD_, D_, K, N);
        }
        if (slot == "sub") {
            const std::string ln = hf_ ? "encoder.subsampling.linear.weight" : "encoder.pre_encode.out.weight";
            std::vector<float> lw = w(ln, D_ * 4096);
            for (float& v : lw) v *= xscale_;
            return as_b(lw, D_, 4096, K, N);
        }
        const size_t dot = slot.find('.');
        if (slot[0] != 'l' || dot == std::string::npos) throw std::runtime_error("fastconformer: an unknown NPU slot " + slot);
        const std::string p = "encoder.layers." + slot.substr(1, dot - 1) + ".", n = slot.substr(dot + 1);
        if (n == "ff1a" || n == "ff2a") return as_b(w(p + "feed_forward" + n.substr(2, 1) + ".linear1.weight", F_ * D_), F_, D_, K, N);
        if (n == "ff1b" || n == "ff2b") return as_b(w(p + "feed_forward" + n.substr(2, 1) + ".linear2.weight", D_ * F_), D_, F_, K, N);
        if (n == "qkv")
            return as_b(cat(cat(w(pick(p + "self_attn.", {"q_proj.weight", "linear_q.weight"}), D_ * D_),
                                w(pick(p + "self_attn.", {"k_proj.weight", "linear_k.weight"}), D_ * D_)),
                            w(pick(p + "self_attn.", {"v_proj.weight", "linear_v.weight"}), D_ * D_)),
                        3 * D_, D_, K, N);
        if (n == "o") return as_b(w(pick(p + "self_attn.", {"o_proj.weight", "linear_out.weight"}), D_ * D_), D_, D_, K, N);
        if (n == "pos") return as_b(w(pick(p + "self_attn.", {"relative_k_proj.weight", "linear_pos.weight"}), D_ * D_), D_, D_, K, N);
        if (n == "pw1") return as_b(w(p + "conv.pointwise_conv1.weight", 2 * D_ * D_), 2 * D_, D_, K, N);
        if (n == "pw2") return as_b(w(p + "conv.pointwise_conv2.weight", D_ * D_), D_, D_, K, N);
        throw std::runtime_error("fastconformer: an unknown NPU slot " + slot);
    }

    // ---------------------------------------------------------------------------------------------- the encoder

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

    void norm(const Norm& n, const float* x, float* y, size_t rows) {
        pool_.run(rows, [&](size_t t) { layer_norm(x + t * D_, y + t * D_, D_, n.w.data(), n.b.data(), 1e-5f); });
    }

    // x += 0.5 linear2(silu(linear1(LN(x))))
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

    // x += out(softmax(((q + u) k^T + shift((q + v) P^T)) / sqrt(head_dim)) v), P the projected positions (T - 1 .. 1 - T)
    void attention(const std::string& slot, const Layer& L, float* x, size_t T) {
        avector<float> h(T * D_), qkv(T * 3 * D_), core(T * D_), y(T * D_), P((2 * T - 1) * D_);
        norm(L.attn, x, h.data(), T);
        lin(slot + "qkv", L.qkv, h.data(), T, D_, qkv.data(), 3 * D_);
        lin(slot + "pos", L.pos, pe_.data(), 2 * T - 1, D_, P.data(), D_);
        const auto ta = std::chrono::steady_clock::now();
        const size_t R = 2 * T - 1, hd = hd_;
        // per head: k and P transposed [hd][T] / [hd][R]
        avector<float> kt(H_ * hd * T), pt(H_ * hd * R);
        pool_.run(H_, [&](size_t hh) {
            float* k = kt.data() + hh * hd * T;
            float* p = pt.data() + hh * hd * R;
            for (size_t j = 0; j < T; ++j)
                for (size_t d = 0; d < hd; ++d) k[d * T + j] = qkv[j * 3 * D_ + D_ + hh * hd + d];
            for (size_t r = 0; r < R; ++r)
                for (size_t d = 0; d < hd; ++d) p[d * R + r] = P[r * D_ + hh * hd + d];
        });
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        const size_t QB = 8, blocks = (T + QB - 1) / QB;
        pool_.run(H_ * blocks, [&](size_t job) {
            const size_t hh = job / blocks, i0 = job % blocks * QB, n = std::min(T, i0 + QB) - i0;
            const float* k = kt.data() + hh * hd * T;
            const float* p = pt.data() + hh * hd * R;
            std::vector<float> s(QB * T), qu(QB * hd), qv(QB * hd), acc(QB * hd, 0.f);
            double z[QB] = {};
            for (size_t a = 0; a < n; ++a) {
                const float* q = qkv.data() + (i0 + a) * 3 * D_ + hh * hd;
                for (size_t d = 0; d < hd; ++d) {
                    qu[a * hd + d] = q[d] + L.bu[hh * hd + d];
                    qv[a * hd + d] = q[d] + L.bv[hh * hd + d];
                }
            }
            // scores: each key row (and the positions' rows) read once for the block's queries
            for (size_t d = 0; d < hd; ++d) {
                const float* kd = k + d * T;
                for (size_t a = 0; a < n; ++a)
                    rel_row(s.data() + a * T, kd, p + d * R + (T - 1 - (i0 + a)), qu[a * hd + d], qv[a * hd + d], T);
            }
            for (size_t a = 0; a < n; ++a) z[a] = softmax_row(s.data() + a * T, T, scale);
            // the values: each value row read once for the block's queries
            for (size_t j = 0; j < T; ++j) {
                const float* v = qkv.data() + j * 3 * D_ + 2 * D_ + hh * hd;
                for (size_t a = 0; a < n; ++a) axpy(acc.data() + a * hd, v, s[a * T + j], hd);
            }
            for (size_t a = 0; a < n; ++a) {
                const float inv = static_cast<float>(1.0 / z[a]);
                for (size_t d = 0; d < hd; ++d) core[(i0 + a) * D_ + hh * hd + d] = acc[a * hd + d] * inv;
            }
        });
        att_s_ += since(ta);
        lin(slot + "o", L.o, core.data(), T, D_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
        });
    }

    void convolution(const std::string& slot, const Layer& L, float* x, size_t T) {
        avector<float> h(T * D_), u(T * 2 * D_), gl(T * D_), cv(T * D_), y(T * D_);
        norm(L.conv, x, h.data(), T);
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
                const float* wk = L.dw.data() + k * D_;
                for (size_t c = 0; c < D_; ++c) o[c] += wk[c] * in[c];
            }
            for (size_t c = 0; c < D_; ++c) o[c] = cpu_text::silu(o[c]);
        });
        lin(slot + "pw2", L.pw2, cv.data(), T, D_, y.data(), D_);
        pool_.run(T, [&](size_t t) {
            for (size_t i = 0; i < D_; ++i) x[t * D_ + i] += y[t * D_ + i];
        });
    }

    // the sinusoidal positions T - 1 .. 1 - T [2T - 1][D] (RelPositionalEncoding)
    void positions(size_t T) {
        if (pe_t_ == T) return;
        const size_t R = 2 * T - 1;
        pe_.assign(R * D_, 0.f);
        pool_.run(R, [&](size_t r) {
            const double pos = static_cast<double>(T - 1) - static_cast<double>(r);
            for (size_t i = 0; i < D_ / 2; ++i) {
                const double ph = pos * std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(D_));
                pe_[r * D_ + 2 * i] = static_cast<float>(std::sin(ph));
                pe_[r * D_ + 2 * i + 1] = static_cast<float>(std::cos(ph));
            }
        });
        pe_t_ = T;
    }

    // the encoder's output [T][D] of 16 kHz samples
    avector<float> encode(const std::vector<float>& clip, size_t* rows, Result& result) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t frames = 0;
        const std::vector<float> feats = nemo_log_mel(clip, mel_, pool_, &frames);
        const double mel_s = since(t0);
        size_t T = 0;
        const std::vector<float> s = sub_.run(feats, frames, pool_, isa_, &T);
        const double sub_s = since(t0) - mel_s;
        avector<float> x(s.begin(), s.end());
        positions(T);
        for (size_t l = 0; l < L_; ++l) {
            const Layer& L = layers_[l];
            const std::string p = "l" + std::to_string(l) + ".";
            feed_forward(p + "ff1", L.ff1n, L.ff1a, L.ff1b, x.data(), T);
            attention(p, L, x.data(), T);
            convolution(p, L, x.data(), T);
            feed_forward(p + "ff2", L.ff2n, L.ff2a, L.ff2b, x.data(), T);
            norm(L.out, x.data(), x.data(), T);
        }
        result.encode_seconds += since(t0);
        if (timing())
            std::fprintf(stderr, "  timing %s: %zu frames: mel %.3f s, subsampling %.3f s, encoder %.3f s (%zu GEMMs %.3f s, attention %.3f s)\n",
                         info_.model.c_str(), T, mel_s, sub_s, since(t0) - mel_s - sub_s, gemm_calls_, gemm_s_, att_s_);
        gemm_s_ = att_s_ = 0;
        gemm_calls_ = 0;
        *rows = T;
        return x;
    }

    // ---------------------------------------------------------------------------------------------- Parakeet's TDT

    struct Tdt {
        std::vector<float> h[2], c[2], pred;       // the prediction network's state and its last output
        int32_t input = 0;
        bool valid = false;
    };

    // y = x L^T for one row (no bias: the callers add it)
    void one(const PackedLinear& L, const float* in, size_t n, float* out) {
        xb1_.resize(n + 32);
        cpu_text::bf16_row(isa_, in, nullptr, 1.f, xb1_.data(), n);
        cpu_text::Linear nb = L.L;
        nb.b = nullptr;
        cpu_text::gemm(pool_, isa_, 1, {{xb1_.data(), n + 32, &nb, out, L.L.out, false}});
    }

    // the prediction network on `token` (the embedding, two LSTM layers, the projector) into st.pred
    void predict(Tdt& st, int32_t token) {
        std::vector<float> x(embed_.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(token) * PH_),
                             embed_.begin() + static_cast<ptrdiff_t>((static_cast<size_t>(token) + 1) * PH_));
        std::vector<float> gi(4 * PH_), gh(4 * PH_);
        for (int l = 0; l < 2; ++l) {
            one(lstm_ih_[l], x.data(), PH_, gi.data());
            one(lstm_hh_[l], st.h[l].data(), PH_, gh.data());
            for (size_t k = 0; k < PH_; ++k) {
                const float i = cpu_text::sigmoid(gi[k] + gh[k] + lstm_b_[l][k]);
                const float f = cpu_text::sigmoid(gi[PH_ + k] + gh[PH_ + k] + lstm_b_[l][PH_ + k]);
                const float g = std::tanh(gi[2 * PH_ + k] + gh[2 * PH_ + k] + lstm_b_[l][2 * PH_ + k]);
                const float o = cpu_text::sigmoid(gi[3 * PH_ + k] + gh[3 * PH_ + k] + lstm_b_[l][3 * PH_ + k]);
                st.c[l][k] = f * st.c[l][k] + i * g;
                st.h[l][k] = o * std::tanh(st.c[l][k]);
            }
            x = st.h[l];
        }
        st.pred.assign(dproj_.L.out, 0.f);
        one(dproj_, x.data(), PH_, st.pred.data());
        for (size_t k = 0; k < PH_; ++k) st.pred[k] += dproj_.L.b[k];
    }

    // greedy TDT over the encoder frames [T][PH] (already through the joint's encoder projection), audio.cpp's
    // decode_incremental: tokens, their frames (offset added) and durations
    void tdt_decode(Tdt& st, const float* enc, size_t T, int64_t frame_offset, std::vector<int32_t>& ids, std::vector<int32_t>& frames,
                    std::vector<int32_t>& durs) {
        const size_t V = V_, ND = durations_.size();
        std::vector<float> j(PH_), logits(head_.L.out);
        int64_t fi = 0, last_label = -1, at_frame = 0;
        const int64_t max_tok = static_cast<int64_t>(T) * max_symbols_;
        int64_t emitted = 0;
        while (fi < static_cast<int64_t>(T) && emitted < max_tok) {
            if (!st.valid || st.input != blank_) predict(st, st.input);
            st.valid = true;
            const float* e = enc + static_cast<size_t>(fi) * PH_;
            for (size_t k = 0; k < PH_; ++k) j[k] = std::max(0.f, e[k] + st.pred[k]);
            one(head_, j.data(), PH_, logits.data());
            for (size_t k = 0; k < V + ND; ++k) logits[k] += head_.L.b[k];
            const int32_t tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.begin() + static_cast<ptrdiff_t>(V)) - logits.begin());
            const int32_t dur = durations_[static_cast<size_t>(
                std::max_element(logits.begin() + static_cast<ptrdiff_t>(V), logits.begin() + static_cast<ptrdiff_t>(V + ND)) -
                (logits.begin() + static_cast<ptrdiff_t>(V)))];
            st.input = tok;
            if (tok == blank_) {
                fi += dur == 0 ? 1 : dur;
                continue;
            }
            ids.push_back(tok);
            frames.push_back(static_cast<int32_t>(frame_offset + fi));
            durs.push_back(dur);
            ++emitted;
            if (fi == last_label) ++at_frame;
            else last_label = fi, at_frame = 1;
            fi += dur;
            if (at_frame >= max_symbols_ && fi == last_label) ++fi;
        }
    }

    bool spoken(int32_t id) const {
        return id != blank_ && id != pad_ && id >= 0 && static_cast<size_t>(id) < V_ && !special_[static_cast<size_t>(id)];
    }

    void transcribe_tdt(const std::vector<float>& audio, const Request& request, const Progress& progress, Result& result) {
        const int64_t spf = 160 * 8, total = static_cast<int64_t>(audio.size());
        // full context (audio.cpp's default) up to 300 s (3750 frames: the attention grows with their square); longer
        // audio in windows of 240 s with 30 s of context each side, the prediction network's state carried across them
        // (audio.cpp's long_form, with larger windows)
        std::vector<std::array<int64_t, 4>> windows;   // window start, end, centre start, centre end
        if (total <= 300 * 16000) windows.push_back({0, total, 0, total});
        else
            for (int64_t c = 0; c < total; c += 240 * 16000) {
                const int64_t ce = std::min(total, c + 240 * 16000);
                windows.push_back({std::max<int64_t>(0, c - 30 * 16000), std::min(total, ce + 30 * 16000), c, ce});
            }
        Tdt st;
        for (int l = 0; l < 2; ++l) st.h[l].assign(PH_, 0.f), st.c[l].assign(PH_, 0.f);
        st.input = blank_;
        std::vector<int32_t> ids, frames, durs;
        size_t last_T = 0;
        for (size_t wdx = 0; wdx < windows.size(); ++wdx) {
            if (progress && !progress("window", static_cast<int>(wdx), static_cast<int>(windows.size()))) throw Cancelled();
            const auto [ws, we, cs, ce] = windows[wdx];
            const std::vector<float> clip(audio.begin() + ws, audio.begin() + we);
            size_t T = 0;
            const avector<float> enc = encode(clip, &T, result);
            last_T = T;
            const auto t1 = std::chrono::steady_clock::now();
            const int64_t f0 = (cs - ws) / spf, f1 = std::min<int64_t>(static_cast<int64_t>(T), (ce - ws + spf - 1) / spf);
            if (f1 > f0) {
                const size_t n = static_cast<size_t>(f1 - f0);
                avector<float> ep(n * PH_);
                lin("proj", eproj_, enc.data() + static_cast<size_t>(f0) * D_, n, D_, ep.data(), PH_);
                const size_t before = ids.size();
                tdt_decode(st, ep.data(), n, ws / spf + f0, ids, frames, durs);
                std::vector<int32_t> seg;
                for (size_t i = before; i < ids.size(); ++i)
                    if (spoken(ids[i])) seg.push_back(ids[i]);
                result.segments.push_back({trim(seg.empty() ? std::string() : tok_.decode(seg)), static_cast<double>(cs) / 16000,
                                           static_cast<double>(ce) / 16000});
            }
            result.decode_seconds += since(t1);
            ++result.windows;
            if (timing()) std::fprintf(stderr, "  timing parakeet: %zu tokens decoded in %.3f s\n", ids.size(), since(t1));
        }
        std::vector<int32_t> text_ids;
        for (const int32_t id : ids)
            if (spoken(id)) text_ids.push_back(id);
        result.text = trim(text_ids.empty() ? std::string() : tok_.decode(text_ids));
        // words (build_word_timestamps' default rule): a word from a piece with the word marker, ending where the next
        // word's first token starts (or its own last token's end)
        // the words' last frame: the encoder's frames in one window (decode()), the audio's in windows (run_long_form)
        const int64_t end_frame = windows.size() == 1 ? static_cast<int64_t>(last_T) : (total + spf - 1) / spf;
        std::vector<int32_t> cur;
        int64_t start = 0, natural = 0;
        bool pending = false;
        const auto flush = [&](int64_t boundary) {
            if (cur.empty()) return;
            const int64_t e = std::clamp(boundary, start, end_frame);
            Word wd;
            wd.text = trim(tok_.decode(cur));
            wd.start = static_cast<double>(start * spf) / 16000;
            wd.end = static_cast<double>(e * spf) / 16000;
            wd.confidence = -1.f;
            if (!wd.text.empty()) result.words.push_back(wd);
            cur.clear();
        };
        for (size_t i = 0; i < ids.size(); ++i) {
            if (!spoken(ids[i])) continue;
            std::string piece = piece_[static_cast<size_t>(ids[i])];
            bool starts = piece.compare(0, 3, kMeta) == 0;
            if (starts) piece.erase(0, 3);
            if (piece.empty()) {
                pending = pending || starts;
                continue;
            }
            starts = starts || pending;
            pending = false;
            const int64_t ts = std::clamp<int64_t>(frames[i], 0, end_frame);
            const int64_t te = std::clamp<int64_t>(frames[i] + std::max<int32_t>(durs[i], 1), ts, end_frame);
            if (starts && !cur.empty()) flush(ts);
            if (cur.empty()) start = ts, natural = te;
            else natural = std::max(natural, te);
            cur.push_back(ids[i]);
        }
        flush(std::max(natural, start));
        (void)request;
    }

    // ---------------------------------------------------------------------------------------------- the seq2seq decoder

    // one step of NeMo's Transformer decoder at `pos`: the logits' best token
    int32_t dstep(int32_t token, size_t pos, size_t T) {
        const size_t hd = DD_ / DH_;
        avector<float> x(DD_), h(DD_), qkv(3 * DD_), att(DD_), y(std::max(DD_, DF_));
        for (size_t i = 0; i < DD_; ++i)
            x[i] = tembed_[static_cast<size_t>(token) * DD_ + i] + pembed_[std::min(pos, max_pos_ - 1) * DD_ + i];
        layer_norm(x.data(), x.data(), DD_, enorm_.w.data(), enorm_.b.data(), 1e-5f);
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        const auto attend = [&](const float* q, const float* K, const float* Vv, size_t ld, size_t n, float* o) {
            pool_.run(DH_, [&](size_t hh) {
                std::vector<float> s(n);
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < n; ++j) {
                    const float* k = K + j * ld + hh * hd;
                    float d = 0.f;
                    for (size_t e = 0; e < hd; ++e) d += q[hh * hd + e] * k[e];
                    s[j] = d * scale;
                    mx = std::max(mx, s[j]);
                }
                double z = 0;
                for (size_t j = 0; j < n; ++j) z += s[j] = std::exp(s[j] - mx);
                float* oh = o + hh * hd;
                std::fill(oh, oh + hd, 0.f);
                for (size_t j = 0; j < n; ++j) {
                    const float* v = Vv + j * ld + hh * hd;
                    for (size_t e = 0; e < hd; ++e) oh[e] += s[j] * v[e];
                }
                const float inv = static_cast<float>(1.0 / z);
                for (size_t e = 0; e < hd; ++e) oh[e] *= inv;
            });
        };
        const auto bias = [](const PackedLinear& L, float* v, size_t n) {
            for (size_t i = 0; i < n; ++i) v[i] += L.L.b[i];
        };
        for (size_t l = 0; l < DL_; ++l) {
            const DLayer& L = dec_[l];
            // self attention
            layer_norm(x.data(), h.data(), DD_, L.n1.w.data(), L.n1.b.data(), 1e-5f);
            one(L.sqkv, h.data(), DD_, qkv.data());
            bias(L.sqkv, qkv.data(), 3 * DD_);
            std::copy(qkv.begin() + DD_, qkv.begin() + 2 * DD_, kc_[l].begin() + pos * DD_);
            std::copy(qkv.begin() + 2 * DD_, qkv.begin() + 3 * DD_, vc_[l].begin() + pos * DD_);
            attend(qkv.data(), kc_[l].data(), vc_[l].data(), DD_, pos + 1, att.data());
            one(L.so, att.data(), DD_, y.data());
            bias(L.so, y.data(), DD_);
            for (size_t i = 0; i < DD_; ++i) x[i] += y[i];
            // cross attention
            layer_norm(x.data(), h.data(), DD_, L.n2.w.data(), L.n2.b.data(), 1e-5f);
            one(L.cq, h.data(), DD_, qkv.data());
            bias(L.cq, qkv.data(), DD_);
            attend(qkv.data(), ckv_[l].data(), ckv_[l].data() + DD_, 2 * DD_, T, att.data());
            one(L.co, att.data(), DD_, y.data());
            bias(L.co, y.data(), DD_);
            for (size_t i = 0; i < DD_; ++i) x[i] += y[i];
            // the feed forward (ReLU)
            layer_norm(x.data(), h.data(), DD_, L.n3.w.data(), L.n3.b.data(), 1e-5f);
            one(L.fin, h.data(), DD_, y.data());
            for (size_t i = 0; i < DF_; ++i) y[i] = std::max(0.f, y[i] + L.fin.L.b[i]);
            avector<float> f(DD_);
            one(L.fout, y.data(), DF_, f.data());
            bias(L.fout, f.data(), DD_);
            for (size_t i = 0; i < DD_; ++i) x[i] += f[i];
        }
        layer_norm(x.data(), h.data(), DD_, dnorm_.w.data(), dnorm_.b.data(), 1e-5f);
        logit_.resize(head_.L.out);
        one(head_, h.data(), DD_, logit_.data());
        size_t best = 0;
        for (size_t i = 0; i < V_; ++i) {
            logit_[i] += head_.L.b[i];
            if (logit_[i] > logit_[best]) best = i;
        }
        return static_cast<int32_t>(best);
    }

    void transcribe_seq2seq(const std::vector<float>& audio, const std::string& language, const Request& request,
                            const Progress& progress, Result& result) {
        std::vector<int32_t> prompt;
        for (const std::string& t : {std::string("<|startofcontext|>"), std::string("<|startoftranscript|>"), std::string("<|emo:undefined|>"),
                                     "<|" + language + "|>", "<|" + language + "|>", std::string("<|pnc|>"), std::string("<|noitn|>"),
                                     std::string("<|notimestamp|>"), std::string("<|nodiarize|>")})
            prompt.push_back(token(t));
        const int32_t pad = kind_ == Kind::kCanary ? token("<pad>") : -1;
        // Canary: pieces of up to 40 s cut at a pause (STRIXFLOW_CANARY_CHUNKS=fixed: audio.cpp's fixed 40 s chunks);
        // Cohere: audio.cpp's quiet-energy chunks of up to 35 s. The last piece is at least 320 samples.
        std::vector<std::pair<int64_t, int64_t>> chunks;
        if (kind_ != Kind::kCanary) chunks = quiet_chunks(audio, 35 * 16000, 80000, 1600);
        else if (fixed_chunks_wanted("STRIXFLOW_CANARY_CHUNKS")) chunks = fixed_chunks<int64_t>(static_cast<int64_t>(audio.size()), 40 * 16000);
        else if (!audio.empty())
            for (const auto& [a, b] : pause_pieces(audio, 40.0)) chunks.emplace_back(static_cast<int64_t>(a), static_cast<int64_t>(b));
        pad_last_piece<int64_t>(chunks, 320);
        for (size_t c = 0; c < chunks.size(); ++c) {
            if (progress && !progress("window", static_cast<int>(c), static_cast<int>(chunks.size()))) throw Cancelled();
            const auto [a, b] = chunks[c];
            const std::vector<float> clip(audio.begin() + a, audio.begin() + b);
            size_t T = 0;
            const avector<float> enc = encode(clip, &T, result);
            const auto t1 = std::chrono::steady_clock::now();
            // the decoder's memory: the projection, each layer's cross keys | values
            {
                avector<float> br(T * DD_);
                lin("proj", bridge_, enc.data(), T, D_, br.data(), DD_);
                ckv_.assign(DL_, {});
                for (size_t l = 0; l < DL_; ++l) {
                    ckv_[l].resize(T * 2 * DD_);
                    xb_.resize(std::max(xb_.size(), T * (DD_ + 32)));
                    pool_.run(T, [&](size_t t) { cpu_text::bf16_row(isa_, br.data() + t * DD_, nullptr, 1.f, xb_.data() + t * (DD_ + 32), DD_); });
                    cpu_text::gemm(pool_, isa_, T, {{xb_.data(), DD_ + 32, &dec_[l].ckv.L, ckv_[l].data(), 2 * DD_, false}});
                }
            }
            const size_t limit = request.max_tokens > 0 ? static_cast<size_t>(request.max_tokens)
                                 : kind_ == Kind::kCanary ? T + 50 : 256;
            const size_t cap = std::min(max_pos_, prompt.size() + limit);
            kc_.assign(DL_, std::vector<float>(cap * DD_, 0.f));
            vc_.assign(DL_, std::vector<float>(cap * DD_, 0.f));
            std::vector<int32_t> out;
            int32_t next = 0;
            for (size_t s = 0; s + 1 < prompt.size() + limit && s < cap; ++s) {
                const int32_t tok = s < prompt.size() ? prompt[s] : next;
                const int32_t best = dstep(tok, s, T);
                if (s + 1 < prompt.size()) continue;
                next = best;
                if (next == eos_ || next == pad) break;
                out.push_back(next);
            }
            std::string text;
            if (kind_ == Kind::kCanary) {
                // NeMo's AggregateTokenizer: the pieces joined, the word marker a space
                std::vector<int32_t> all(out.begin(), out.end());
                text = sentencepiece_text(vocab_, all);
            } else {
                std::vector<int32_t> keep;
                for (const int32_t id : out) {
                    const Piece& pc = vocab_[static_cast<size_t>(id)];
                    if (pc.type == 3 || pc.type == 2 || pc.text == "<pad>" || (pc.text.size() >= 4 && pc.text.compare(0, 2, "<|") == 0)) continue;
                    keep.push_back(id);
                }
                text = sentencepiece_text(vocab_, keep);
            }
            text = trim(text);
            if (!text.empty()) {
                if (!result.text.empty() && language != "ja" && language != "zh") result.text += ' ';
                result.text += text;
            }
            result.segments.push_back({text, static_cast<double>(a) / 16000, static_cast<double>(b) / 16000});
            result.decode_seconds += since(t1);
            ++result.windows;
            if (timing()) std::fprintf(stderr, "  timing %s: %zu tokens decoded in %.3f s\n", info_.model.c_str(), out.size(), since(t1));
        }
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Kind kind_;
    bool hf_ = false, npu_ = false;
    size_t D_ = 0, L_ = 0, H_ = 0, hd_ = 0, F_ = 0, K_ = 0, mels_ = 0;
    float xscale_ = 1.f;
    NemoMel mel_;
    DwStriding sub_;
    std::vector<Layer> layers_;
    std::vector<float> pe_;
    size_t pe_t_ = 0;
    std::unique_ptr<GraniteGemms> gemms_;
    Info info_;
    // Parakeet
    size_t PH_ = 0, V_ = 0;
    int32_t blank_ = 0, pad_ = -1;
    int64_t max_symbols_ = 10;
    std::vector<int32_t> durations_;
    std::vector<float> embed_;
    PackedLinear lstm_ih_[2], lstm_hh_[2], dproj_, eproj_, head_;
    std::vector<float> lstm_b_[2];
    Tokenizer tok_;
    std::vector<uint8_t> special_;
    std::vector<std::string> piece_;
    // Canary, Cohere 03-2026
    size_t DD_ = 0, DL_ = 0, DH_ = 0, DF_ = 0, max_pos_ = 0;
    std::vector<DLayer> dec_;
    Norm dnorm_, enorm_;
    std::vector<float> tembed_, pembed_;
    PackedLinear bridge_;
    std::vector<Piece> vocab_;
    std::vector<std::string> langs_;
    int32_t eos_ = -1;
    std::vector<std::vector<float>> kc_, vc_, ckv_;
    std::vector<float> logit_;
    avector<uint16_t> xb_, xb1_;
    double gemm_s_ = 0, att_s_ = 0;
    size_t gemm_calls_ = 0;
};

}  // namespace

std::unique_ptr<Engine> make_fastconformer_engine(std::shared_ptr<const gguf::File> g, std::shared_ptr<const KernelStore> kernels,
                                                  const flm_rt::device* device, const MakeTokenizer& make_tokenizer,
                                                  const Options& options, const std::string& family) {
    const Kind kind = family == "parakeet" ? Kind::kParakeet : family == "canary" ? Kind::kCanary : Kind::kCohere0326;
    return std::make_unique<FastConformer>(std::move(g), std::move(kernels), device, make_tokenizer, options, kind);
}

}  // namespace open_diffusion::asr

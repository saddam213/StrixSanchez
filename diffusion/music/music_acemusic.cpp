// ACE Music V1 Flash (TimeDomain's ACE-Music-V1-Flash, the ACE Music v1 Flash Community License; audio.cpp's ace_music
// family) from audio.cpp's GGUF: a song from a description and lyrics, stereo at 48 kHz. The language model's token steps
// (npu_q35.hpp, but in low memory mode), the matrix products of the DiT (music_acemusic_dit_npu.hpp) and the blocks of the
// decoder (music_acemusic_npu.hpp) run on the NPU; the prompts, the two encoders, what lies between the DiT's products and
// the inverse STFT on the CPU. A port of audio.cpp's ace_music model (session.cpp, language_model.cpp, hybrid_stack.cpp,
// text_encoders.cpp, denoiser.cpp, render.cpp, decoder.cpp, lyric_language.cpp), with its rules and constants:
//
//   Qwen3.5   every network is a Qwen3.5 stack: three Gated DeltaNet layers (16 heads of 128, a causal conv of 4, the
//             gated delta rule over an fp32 state, a gated RMSNorm) then one gated attention layer (8 / 2 heads of 256,
//             q / k Gemma RMSNorm, NEOX RoPE on 64 of the 256 dims at theta 1e7, a sigmoid gate), Gemma RMSNorms, SwiGLU
//   plan      the language model (24 layers at 2048, a looped core: layers 0-7, then 8-15 twice with an orthogonal
//             injection of the projected prelude state into a learned per-position state, then 16-23; its tied
//             embedding the head) writes its plan in <think> ... </think> (a YAML of caption, bpm, key, time signature,
//             language, duration): top-k 30, top-p 0.9 at temperature 1, the draw std::discrete_distribution over a
//             std::mt19937 seeded with the seed; a plan whose duration line is not the request's is cut there, the
//             request's line written and the plan sampled on from it (5 tries)
//   tokens    the plan, then the music tokens (25 a second, 32768 of them; top-k 100, top-p 0.95, the repetition penalty
//             1.2 once per occurrence over the last 50, the seed + 1), up to duration x 25
//   text      the caption and metas, and the lyrics with their language (the plan's, else py3langid's byte n-gram
//             Naive Bayes), through two Qwen3.5 encoders (24 layers at 1024)
//   DiT       a bidirectional Qwen3.5 stack (24 layers at 2048; odd Gated DeltaNet layers scan backwards; layers 18-23
//             attend their audio rows to 16 learned refiner rows) over [prompt, lyrics, null vocal, time, audio]; the
//             audio rows are the music tokens' embeddings, a time mark every 5 frames and the latent; 15 steps of a
//             third-order Adams-Bashforth solver (a midpoint first step) from Threefry noise, in windows of 768 frames
//             each re-making 16 frames of the last one's 256 frames of context
//   decoder   a 2-D conv decoder of the latents to a spectrogram (snake per frequency bin, phase-packed upsampling) and
//             an inverse STFT (4096, hop 480) per stereo side, in tiles of 128 frames overlapping by 32
//
// Not ported: the ABC score stage (generate_score; our request has no such option) and audio.cpp's streaming output.
#include "music.hpp"
#include "music_acemusic_dit_npu.hpp"
#include "music_acemusic_npu.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "npu_lm_set.hpp"
#include "npu_lock.hpp"
#include "oobleck.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::music {

namespace {

using Clock = std::chrono::steady_clock;
using cpu_decoder::DLinear;
using cpu_text::avector;
using cpu_text::Pool;

constexpr float kDefaultSeconds = 30.f, kMaxSeconds = 600.f;
constexpr int kDefaultSteps = 15, kMaxSteps = 100, kContext = 24576;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string dump_dir() {
    const char* v = std::getenv("STRIXFLOW_ACEMUSIC_DUMP");
    return v && *v ? std::string(v) : std::string();
}

template <class T>
void dump(const std::string& name, const T* p, size_t n) {
    const std::string dir = dump_dir();
    if (dir.empty()) return;
    if (FILE* f = std::fopen((dir + "/" + name).c_str(), "wb")) {
        std::fwrite(p, sizeof(T), n, f);
        std::fclose(f);
    }
}

// STRIXFLOW_ACEMUSIC_DUMP_BLOCKS=1 (with the folder above): the DiT's rows before every layer and after the last one, in the
// first window's first and last evaluation (am_e<evaluation>_x<layer>.f32), the planner's replay reads them
bool dump_blocks() {
    const char* v = std::getenv("STRIXFLOW_ACEMUSIC_DUMP_BLOCKS");
    return v && *v == '1' && !dump_dir().empty();
}

// STRIXFLOW_ACEMUSIC_COMPARE=1: what the NPU makes is made on the CPU too, and how the two agree is said on stderr
bool compares() {
    const char* v = std::getenv("STRIXFLOW_ACEMUSIC_COMPARE");
    return v && *v && std::strcmp(v, "0") != 0;
}

// The cosine of two vectors, the error in dB under the level of `cpu`, and for samples its worst over pieces of 0.2 s
struct Agreement {
    double cosine = 0, db = 0, worst_db = 0;
    size_t worst = 0;                                           // the piece

    Agreement(const std::vector<float>& npu, const std::vector<float>& cpu) {
        const size_t piece = 9600 * 2, n = cpu.size();
        double ab = 0, aa = 0, bb = 0, ee = 0;
        worst_db = std::numeric_limits<double>::infinity();
        for (size_t at = 0; at < n; at += piece) {
            double pb = 0, pe = 0;
            for (size_t i = at; i < std::min(n, at + piece); ++i) {
                const double x = npu[i], y = cpu[i];
                ab += x * y, aa += x * x, pb += y * y, pe += (x - y) * (x - y);
            }
            const double d = 10 * std::log10(pb / pe);
            if (d < worst_db) worst_db = d, worst = at / piece;
            bb += pb, ee += pe;
        }
        cosine = ab / std::sqrt(aa * bb);
        db = 10 * std::log10(bb / ee);
    }
};

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

bool blank(const std::string& s) {
    for (const char c : s)
        if (!std::isspace(static_cast<unsigned char>(c))) return false;
    return true;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// ---------------------------------------------------------------------------------------------------- weights

// Rows [row0, row0 + rows) of a 2-D tensor [*, in] of g as a bf16 Linear of `out` (>= rows, a multiple of 16) outputs:
// the rows past `rows` zero (a tied head's slice of the vocabulary)
DLinear rows_linear(Pool& pool, const gguf::File& g, const std::string& name, size_t row0, size_t rows, size_t in) {
    const gguf::Tensor& t = g.tensor(name);
    const size_t out = (rows + 15) / 16 * 16;
    DLinear L;
    L.out = out;
    L.in = in;
    L.wbf.assign(out * in, 0);
    pool.run((rows + 15) / 16, [&](size_t blk) {
        std::vector<float> f(in);
        for (size_t r = blk * 16; r < std::min(rows, blk * 16 + 16); ++r) {
            cpu_decoder::detail::tensor_row(g, t, row0 + r, in, f.data());
            const size_t o0 = r / 64 * 64, width = std::min<size_t>(64, out - o0);
            uint16_t* grp = L.wbf.data() + o0 * in;
            for (size_t i = 0; i < in; ++i) grp[(i / 2) * width * 2 + (r - o0) * 2 + i % 2] = cpu_text::to_bf16(f[i]);
        }
    });
    L.bf.out = L.q8.out = out;
    L.bf.in = L.q8.in = in;
    L.fix();
    return L;
}

std::vector<float> one_plus(std::vector<float> w) {
    for (float& v : w) v += 1.f;
    return w;
}

// ---------------------------------------------------------------------------------------------------- Qwen3.5 stack

struct Q35 {
    size_t D = 0, F = 0, layers = 0, H = 8, KV = 2, HD = 256, KH = 16, VH = 16, KD = 128, VD = 128, conv = 4, interval = 4, rot = 64;
    float eps = 1e-6f;
    double theta = 1e7;
    bool full(size_t l) const { return (l + 1) % interval == 0; }
    size_t qdim() const { return H * HD; }
    size_t channels() const { return 2 * KH * KD + VH * VD; }
};

Q35 q35_of(const json& c) {
    Q35 d;
    d.D = c.at("hidden_size").get<size_t>();
    d.F = c.at("intermediate_size").get<size_t>();
    d.layers = c.at("num_hidden_layers").get<size_t>();
    d.H = c.at("num_attention_heads").get<size_t>();
    d.KV = c.at("num_key_value_heads").get<size_t>();
    d.HD = c.at("head_dim").get<size_t>();
    d.KH = c.at("linear_num_key_heads").get<size_t>();
    d.VH = c.at("linear_num_value_heads").get<size_t>();
    d.KD = c.at("linear_key_head_dim").get<size_t>();
    d.VD = c.at("linear_value_head_dim").get<size_t>();
    d.conv = c.at("linear_conv_kernel_dim").get<size_t>();
    d.eps = c.at("rms_norm_eps").get<float>();
    d.interval = c.value("full_attention_interval", size_t{4});
    const json& r = c.at("rope_parameters");
    d.theta = r.at("rope_theta").get<double>();
    d.rot = static_cast<size_t>(std::llround(static_cast<double>(d.HD) * r.at("partial_rotary_factor").get<double>()));
    if (d.KH != d.VH || d.KD != d.VD || d.rot % 2 || d.rot > d.HD || d.H % d.KV) throw std::runtime_error("acemusic: an unsupported Qwen3.5 configuration");
    return d;
}

struct Q35Layer {
    std::vector<float> in_norm, post_norm;           // 1 + w
    DLinear gate_up, down;
    bool full = false;
    DLinear qkv, o;                                  // q | gate per head, then k, v
    std::vector<float> q_norm, k_norm;               // 1 + w
    DLinear qkvz, ab;                                // in_proj_qkv | in_proj_z; in_proj_a | in_proj_b
    std::vector<float> conv, dt_bias, a_exp, norm;   // conv [channels][kernel]
    DLinear out;
    bool refiner = false;
    std::vector<float> rk, rv;                       // [16][D]
    float rscale = 0.f;
};

// A layer's state: a full layer's keys and values (fp32 [rows][KV HD]) or a DeltaNet's recurrent state ([VH][VD][KD],
// as ggml keeps it: S[i][j] at j KD + i) and its conv's last kernel - 1 rows
struct Q35State {
    std::vector<float> k, v, S, tail;
    size_t len = 0;
};

struct Q35Stack {
    Q35 d;
    std::vector<Q35Layer> layers;
    std::vector<float> final_norm;                   // 1 + w
    std::vector<float> inv;                          // RoPE: the angle a position per pair of the rotated dims
    size_t bytes() const {
        size_t n = 0;
        for (const auto& L : layers)
            for (const DLinear* p : {&L.gate_up, &L.down, &L.qkv, &L.o, &L.qkvz, &L.ab, &L.out}) n += p->bytes();
        return n;
    }
};

Q35Stack load_q35(Pool& pool, const gguf::File& g, const Q35& d, const std::string& prefix, const std::string& norm, bool refiners) {
    Q35Stack s;
    s.d = d;
    s.layers.resize(d.layers);
    const size_t D = d.D, C = d.channels();
    for (size_t l = 0; l < d.layers; ++l) {
        const std::string p = prefix + std::to_string(l) + ".";
        Q35Layer& L = s.layers[l];
        L.in_norm = one_plus(g.floats(p + "input_layernorm.weight", D));
        L.post_norm = one_plus(g.floats(p + "post_attention_layernorm.weight", D));
        L.gate_up = cpu_decoder::make_linear(pool, g, {{p + "mlp.gate_proj.weight", d.F}, {p + "mlp.up_proj.weight", d.F}}, D, true);
        L.down = cpu_decoder::make_linear(pool, g, {{p + "mlp.down_proj.weight", D}}, d.F, true);
        L.full = d.full(l);
        if (L.full) {
            const std::string a = p + "self_attn.";
            L.qkv = cpu_decoder::make_linear(pool, g, {{a + "q_proj.weight", 2 * d.qdim()}, {a + "k_proj.weight", d.KV * d.HD}, {a + "v_proj.weight", d.KV * d.HD}}, D, true);
            L.o = cpu_decoder::make_linear(pool, g, {{a + "o_proj.weight", D}}, d.qdim(), true);
            L.q_norm = one_plus(g.floats(a + "q_norm.weight", d.HD));
            L.k_norm = one_plus(g.floats(a + "k_norm.weight", d.HD));
        } else {
            const std::string a = p + "linear_attn.";
            L.qkvz = cpu_decoder::make_linear(pool, g, {{a + "in_proj_qkv.weight", C}, {a + "in_proj_z.weight", d.VH * d.VD}}, D, true);
            L.ab = cpu_decoder::make_linear(pool, g, {{a + "in_proj_a.weight", d.VH}, {a + "in_proj_b.weight", d.VH}}, D, true);
            L.conv = g.floats(a + "conv1d.weight", C * d.conv);
            L.dt_bias = g.floats(a + "dt_bias", d.VH);
            L.a_exp = g.floats(a + "A_log", d.VH);
            for (float& v : L.a_exp) v = std::exp(v);
            L.norm = g.floats(a + "norm.weight", d.VD);
            L.out = cpu_decoder::make_linear(pool, g, {{a + "out_proj.weight", D}}, d.VH * d.VD, true);
        }
        if (refiners && g.has_tensor(p + "refiner_key")) {
            L.refiner = true;
            L.rk = g.floats(p + "refiner_key", 16 * D);
            L.rv = g.floats(p + "refiner_value", 16 * D);
            L.rscale = g.floats(p + "refiner_scale", 1)[0];
        }
    }
    s.final_norm = one_plus(g.floats(norm, D));
    s.inv.resize(d.rot / 2);
    for (size_t i = 0; i < d.rot / 2; ++i)
        s.inv[i] = static_cast<float>(std::pow(d.theta, -2.0 * static_cast<double>(i) / static_cast<double>(d.rot)));
    return s;
}

// One pass of R rows through a layer.
struct Pass {
    size_t R = 0;
    size_t pos0 = 0;                                 // RoPE position of row 0
    bool causal = true;
    bool cached = false;                             // full layers keep their keys / values in the state and see them
    bool backwards = false;                          // a DeltaNet layer scans the rows in reverse
    size_t audio_start = 0;                          // the refiner's rows: [audio_start, R)
};

class Q35Runner {
public:
    Q35Runner(Pool& pool) : pool_(pool), isa_(cpu_text::best_isa()) {}

    static float gemma_scale(const float* x, size_t n, float eps) { return cpu_text::rms_scale(x, n, eps); }

    // x [R][D] through layer l of s (state st: null for a stateless pass)
    void layer(const Q35Stack& s, size_t l, float* x, const Pass& p, Q35State* st) {
        using namespace cpu_text;
        const Q35& d = s.d;
        const Q35Layer& L = s.layers[l];
        const size_t R = p.R, D = d.D, ldx = std::max({D, d.F, d.qdim(), d.VH * d.VD}) + 32;
        xb_.resize(std::max(xb_.size(), R * ldx));
        mixed_.resize(std::max(mixed_.size(), R * D));
        pool_.run(R, [&](size_t r) { bf16_row(isa_, x + r * D, L.in_norm.data(), gemma_scale(x + r * D, D, d.eps), xb_.data() + r * ldx, D); });
        const bool refine = L.refiner && p.audio_start < R;
        refq_.clear();
        size_t rheads = 0, rwidth = 0;
        if (L.full) {
            full(s, L, p, st, ldx, refine);
            rheads = d.H;
            rwidth = d.HD;
        } else {
            delta(s, L, p, st, ldx, refine);
            rheads = d.KH;
            rwidth = d.KD;
        }
        // the refiner: the audio rows' queries against 16 learned rows, added to the mixer's output
        if (refine) {
            const size_t n = R - p.audio_start;
            const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(rwidth)));
            pool_.run(n, [&](size_t i) {
                const size_t r = p.audio_start + i;
                const float* q = refq_.data() + r * rheads * rwidth;
                float* out = mixed_.data() + r * D;
                for (size_t h = 0; h < rheads; ++h) {
                    float sc[16], mx = -std::numeric_limits<float>::infinity();
                    for (size_t j = 0; j < 16; ++j) {
                        const float* k = L.rk.data() + j * D + h * rwidth;
                        float a = 0.f;
                        for (size_t e = 0; e < rwidth; ++e) a += q[h * rwidth + e] * k[e];
                        sc[j] = a * scale;
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0;
                    for (size_t j = 0; j < 16; ++j) sum += sc[j] = std::exp(sc[j] - mx);
                    for (size_t e = 0; e < rwidth; ++e) {
                        float acc = 0.f;
                        for (size_t j = 0; j < 16; ++j) acc += sc[j] * L.rv[j * D + h * rwidth + e];
                        out[h * rwidth + e] += static_cast<float>(acc / sum) * L.rscale;
                    }
                }
            });
        }
        // the residual, the MLP
        gu_.resize(std::max(gu_.size(), R * 2 * d.F));
        pool_.run(R, [&](size_t r) {
            float* xr = x + r * D;
            const float* m = mixed_.data() + r * D;
            for (size_t i = 0; i < D; ++i) xr[i] += m[i];
            bf16_row(isa_, xr, L.post_norm.data(), gemma_scale(xr, D, d.eps), xb_.data() + r * ldx, D);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.gate_up, gu_.data(), 2 * d.F, false}});
        pool_.run(R, [&](size_t r) {
            float* g = gu_.data() + r * 2 * d.F;
            sigmoid_row(isa_, g, d.F, true);
            bf16_row(isa_, g, g + d.F, 1.f, xb_.data() + r * ldx, d.F);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.down, x, D, true}});
    }

    // The final Gemma RMSNorm of rows [r0, r1) of x into out (row stride D)
    void final_norm(const Q35Stack& s, const float* x, size_t r0, size_t r1, float* out) {
        const size_t D = s.d.D;
        pool_.run(r1 - r0, [&](size_t i) {
            const float* xr = x + (r0 + i) * D;
            const float sc = gemma_scale(xr, D, s.d.eps);
            for (size_t e = 0; e < D; ++e) out[i * D + e] = xr[e] * sc * s.final_norm[e];
        });
    }

    Pool& pool() { return pool_; }
    cpu_text::Isa isa() const { return isa_; }

private:
    // the gated attention layer
    void full(const Q35Stack& s, const Q35Layer& L, const Pass& p, Q35State* st, size_t ldx, bool refine) {
        using namespace cpu_text;
        const Q35& d = s.d;
        const size_t R = p.R, HD = d.HD, H = d.H, KV = d.KV, qd = d.qdim(), kvd = KV * HD, row = 2 * qd + 2 * kvd;
        qkv_.resize(std::max(qkv_.size(), R * row));
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.qkv, qkv_.data(), row, false}});
        // q / k Gemma RMSNorm per head, RoPE on the first rot dims (NEOX: i, i + rot / 2), queries [R][H HD] apart
        q_.resize(std::max(q_.size(), R * qd));
        const size_t half = d.rot / 2;
        pool_.run(R, [&](size_t r) {
            float* rw = qkv_.data() + r * row;
            const float pos = static_cast<float>(p.pos0 + r);
            const auto rope = [&](float* v) {
                for (size_t i = 0; i < half; ++i) {
                    const double a = static_cast<double>(pos * s.inv[i]);
                    const float c = static_cast<float>(std::cos(a)), sn = static_cast<float>(std::sin(a));
                    const float x0 = v[i], x1 = v[i + half];
                    v[i] = x0 * c - x1 * sn;
                    v[i + half] = x1 * c + x0 * sn;
                }
            };
            for (size_t h = 0; h < H; ++h) {
                float* q = q_.data() + r * qd + h * HD;
                const float* src = rw + h * 2 * HD;
                const float sc = rms_scale(src, HD, d.eps);
                for (size_t e = 0; e < HD; ++e) q[e] = src[e] * sc * L.q_norm[e];
                rope(q);
            }
            for (size_t h = 0; h < KV; ++h) {
                float* k = rw + 2 * qd + h * HD;
                const float sc = rms_scale(k, HD, d.eps);
                for (size_t e = 0; e < HD; ++e) k[e] *= sc * L.k_norm[e];
                rope(k);
            }
        });
        if (refine) refq_.assign(q_.begin(), q_.begin() + R * qd);
        core_.resize(std::max(core_.size(), R * qd));
        const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(HD)));
        if (p.cached) {
            // keys and values appended to the state, every row sees the cache up to itself
            st->k.resize((st->len + R) * kvd);
            st->v.resize((st->len + R) * kvd);
            for (size_t r = 0; r < R; ++r) {
                std::memcpy(st->k.data() + (st->len + r) * kvd, qkv_.data() + r * row + 2 * qd, kvd * sizeof(float));
                std::memcpy(st->v.data() + (st->len + r) * kvd, qkv_.data() + r * row + 2 * qd + kvd, kvd * sizeof(float));
            }
            const size_t base = st->len;
            st->len += R;
            if (R > 1 && base == 0) {
                attention(pool_, q_.data(), qd, st->k.data(), kvd, st->v.data(), kvd, core_.data(), qd, R, H, KV, HD, scale, true);
            } else {
                const size_t n = st->len;
                pool_.run(R * H, [&](size_t job) {
                    const size_t r = job / H, h = job % H, g = h / (H / KV), m = base + r + 1;
                    const float* q = q_.data() + r * qd + h * HD;
                    std::vector<float> sc(m);
                    float mx = -std::numeric_limits<float>::infinity();
                    for (size_t j = 0; j < m; ++j) {
                        const float* k = st->k.data() + j * kvd + g * HD;
                        float a = 0.f;
                        for (size_t e = 0; e < HD; ++e) a += q[e] * k[e];
                        sc[j] = a * scale;
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0;
                    for (size_t j = 0; j < m; ++j) sum += sc[j] = std::exp(sc[j] - mx);
                    float* o = core_.data() + r * qd + h * HD;
                    std::fill(o, o + HD, 0.f);
                    for (size_t j = 0; j < m; ++j) {
                        const float w = sc[j];
                        const float* v = st->v.data() + j * kvd + g * HD;
                        for (size_t e = 0; e < HD; ++e) o[e] += w * v[e];
                    }
                    const float inv = static_cast<float>(1.0 / sum);
                    for (size_t e = 0; e < HD; ++e) o[e] *= inv;
                    (void)n;
                });
            }
        } else {
            attention(pool_, q_.data(), qd, qkv_.data() + 2 * qd, row, qkv_.data() + 2 * qd + kvd, row, core_.data(), qd, R, H, KV, HD, scale, p.causal);
        }
        // the gate, o
        pool_.run(R, [&](size_t r) {
            float* c = core_.data() + r * qd;
            const float* rw = qkv_.data() + r * row;
            for (size_t h = 0; h < H; ++h)
                for (size_t e = 0; e < HD; ++e) c[h * HD + e] *= sigmoid(rw[h * 2 * HD + HD + e]);
            bf16_row(isa_, c, nullptr, 1.f, xb_.data() + r * ldx, qd);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.o, mixed_.data(), d.D, false}});
    }

    // the Gated DeltaNet layer
    void delta(const Q35Stack& s, const Q35Layer& L, const Pass& p, Q35State* st, size_t ldx, bool refine) {
        using namespace cpu_text;
        const Q35& d = s.d;
        const size_t R = p.R, C = d.channels(), KH = d.KH, KD = d.KD, VH = d.VH, VD = d.VD, kd = KH * KD, vd = VH * VD;
        const size_t row = C + vd, K = d.conv;
        qkv_.resize(std::max(qkv_.size(), R * row));
        ab_.resize(R * 2 * VH);
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.qkvz, qkv_.data(), row, false}, {xb_.data(), ldx, &L.ab, ab_.data(), 2 * VH, false}});
        // the causal conv over the rows in scan order (its tail the state's, else zeros) and SiLU: conv_ [R][C]
        conv_.resize(std::max(conv_.size(), R * C));
        std::vector<float> zero_tail;
        const float* tail = nullptr;
        if (st && !st->tail.empty()) tail = st->tail.data();
        else {
            zero_tail.assign((K - 1) * C, 0.f);
            tail = zero_tail.data();
        }
        const auto row_at = [&](size_t s_idx) { return p.backwards ? R - 1 - s_idx : s_idx; };
        const size_t CB = 256;
        pool_.run((C + CB - 1) / CB, [&](size_t blk) {
            const size_t c0 = blk * CB, c1 = std::min(C, c0 + CB);
            for (size_t si = 0; si < R; ++si) {
                float* out = conv_.data() + row_at(si) * C;
                for (size_t c = c0; c < c1; ++c) {
                    float acc = 0.f;
                    for (size_t j = 0; j < K; ++j) {
                        // window index si + j: the tail's for si + j < K - 1
                        const size_t w = si + j;
                        const float v = w < K - 1 ? tail[w * C + c] : qkv_[row_at(w - (K - 1)) * row + c];
                        acc += v * L.conv[c * K + j];
                    }
                    out[c] = silu(acc);
                }
            }
        });
        if (st) {
            // the next tail: the last K - 1 rows of the window in scan order
            std::vector<float> nt((K - 1) * C);
            for (size_t w = 0; w < K - 1; ++w) {
                const size_t idx = R + w;                                // window index R + w = rows R - (K - 1) + w
                const float* src = idx < K - 1 ? tail + idx * C : qkv_.data() + row_at(idx - (K - 1)) * row;
                std::memcpy(nt.data() + w * C, src, C * sizeof(float));
            }
            st->tail = std::move(nt);
        }
        if (refine) {
            refq_.resize(R * kd);
            for (size_t r = 0; r < R; ++r) std::memcpy(refq_.data() + r * kd, conv_.data() + r * C, kd * sizeof(float));
        }
        // q, k L2-normalized (ggml_l2_norm, eps 1e-6), beta, the decay
        pool_.run(R, [&](size_t r) {
            float* cr = conv_.data() + r * C;
            for (size_t h = 0; h < 2 * KH; ++h) {
                float* v = cr + h * KD;
                double sq = 0;
                for (size_t e = 0; e < KD; ++e) sq += static_cast<double>(v[e]) * v[e];
                const float inv = 1.0f / std::max(static_cast<float>(std::sqrt(sq)), 1e-6f);
                for (size_t e = 0; e < KD; ++e) v[e] *= inv;
            }
            float* abr = ab_.data() + r * 2 * VH;
            for (size_t h = 0; h < VH; ++h) {
                const float a = abr[h] + L.dt_bias[h];
                const float sp = a > 20.f ? a : std::log1p(std::exp(a));
                abr[h] = -(sp * L.a_exp[h]);                             // the log decay g
                abr[VH + h] = sigmoid(abr[VH + h]);                      // beta
            }
        });
        // the delta rule per head over the rows in scan order
        core_.resize(std::max(core_.size(), R * vd));
        if (st && st->S.empty()) st->S.assign(VH * VD * KD, 0.f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(VD));
        pool_.run(VH, [&](size_t h) {
            std::vector<float> local;
            float* S;
            if (st) S = st->S.data() + h * VD * KD;
            else {
                local.assign(VD * KD, 0.f);
                S = local.data();
            }
            std::vector<float> dl(VD);
            for (size_t si = 0; si < R; ++si) {
                const size_t r = row_at(si);
                const float* cr = conv_.data() + r * C;
                const float* q = cr + h * KD;
                const float* k = cr + kd + h * KD;
                const float* v = cr + 2 * kd + h * VD;
                const float g = std::exp(ab_[r * 2 * VH + h]), beta = ab_[r * 2 * VH + VH + h];
                for (size_t i = 0; i < VD * KD; ++i) S[i] *= g;
                for (size_t j = 0; j < VD; ++j) {
                    const float* sj = S + j * KD;
                    float sum = 0.f;
                    for (size_t i = 0; i < KD; ++i) sum += sj[i] * k[i];
                    dl[j] = (v[j] - sum) * beta;
                }
                for (size_t j = 0; j < VD; ++j) {
                    float* sj = S + j * KD;
                    const float dj = dl[j];
                    for (size_t i = 0; i < KD; ++i) sj[i] += k[i] * dj;
                }
                float* o = core_.data() + r * vd + h * VD;
                for (size_t j = 0; j < VD; ++j) {
                    const float* sj = S + j * KD;
                    float sum = 0.f;
                    for (size_t i = 0; i < KD; ++i) sum += sj[i] * q[i];
                    o[j] = sum * scale;
                }
            }
        });
        // the gated RMSNorm (norm(o) w silu(z)), out
        pool_.run(R, [&](size_t r) {
            float* o = core_.data() + r * vd;
            const float* z = qkv_.data() + r * row + C;
            for (size_t h = 0; h < VH; ++h) {
                float* oh = o + h * VD;
                const float sc = rms_scale(oh, VD, d.eps);
                for (size_t e = 0; e < VD; ++e) oh[e] = oh[e] * sc * L.norm[e] * silu(z[h * VD + e]);
            }
            bf16_row(isa_, o, nullptr, 1.f, xb_.data() + r * ldx, vd);
        });
        cpu_decoder::gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.out, mixed_.data(), d.D, false}});
    }

    Pool& pool_;
    cpu_text::Isa isa_;
    avector<uint16_t> xb_;
    avector<float> mixed_, qkv_, q_, core_, gu_, conv_, ab_, refq_;
};

// ---------------------------------------------------------------------------------------------------- the language model

// A sequence's first rows stay on the CPU (npu_lm.hpp's rule: every later row reads them)
constexpr size_t kHostRows = 16;

class LanguageModel {
public:
    // npu: the token steps on the NPU where the library has the Qwen3.5 program of this shape (npu_q35.hpp)
    LanguageModel(Pool& pool, const gguf::File& g, const Q35& d, int64_t prelude, int64_t core, int64_t coda, float ortho_eps, bool npu)
        : g_(g), run_(pool), prelude_(static_cast<size_t>(prelude)), core_(static_cast<size_t>(core)), coda_(static_cast<size_t>(coda)), eps_(ortho_eps) {
        stack_ = load_q35(pool, g, d, "lm/model.language_model.layers.", "lm/model.language_model.norm.weight", false);
        embed_ = cpu_decoder::Embedding(g, "lm/model.language_model.embed_tokens.weight", d.D);
        initial_ = cpu_decoder::Embedding(g, "loop/initial_state", d.D);
        proj_ = cpu_decoder::make_linear(pool, g, {{"loop/projection.weight", d.D}}, d.D, false);
        scale_ = g.floats("loop/scale", d.D);
        decay_ = g.floats("loop/decay", d.D);
        if (npu) attach(pool);
    }
    ~LanguageModel() { report(); }

    size_t vocab() const { return embed_.vocab; }
    size_t bytes() const {
        size_t n = stack_.bytes() + proj_.bytes();
        for (const auto& h : heads_) n += h.second.bytes();
        return n;
    }

    // The steps on the NPU since the last call, for a timing line (empty: none); a request ends with it, so a check's
    // or a test's lines of its last sequence are written here
    std::string npu_steps() {
        report();
        if (!npu_) return std::string();
        const npu_q35::Model::Times now = npu_->times();
        const size_t steps = npu_steps_ - npu_steps0_;
        std::string s;
        if (steps != 0) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%zu steps on the NPU: the layers %.2f ms a step, the rest %.2f ms", steps, (now.run - times0_.run) / steps,
                          (now.prepare - times0_.prepare) / steps);
            s = buf;
        }
        times0_ = now;
        npu_steps0_ = npu_steps_;
        return s;
    }

    // A prompt's logits of the vocabulary's [offset, offset + count) after its last token
    std::vector<float> prefill(const std::vector<int32_t>& ids, int depth, size_t offset, size_t count) {
        report();
        physical_.clear();
        for (size_t i = 0; i < prelude_; ++i) physical_.push_back(i);
        for (int v = 0; v < depth; ++v)
            for (size_t i = 0; i < core_; ++i) physical_.push_back(prelude_ + i);
        for (size_t i = 0; i < coda_; ++i) physical_.push_back(prelude_ + core_ + i);
        states_.assign(physical_.size(), Q35State{});
        valid_ = 0;
        nstate_.reset();
        stepped_.clear();
        // the tied head's slice, kept per slice (the plan's whole vocabulary, the music tokens')
        auto& h = heads_[{offset, count}];
        if (h.out == 0) h = rows_linear(run_.pool(), g_, "lm/model.language_model.embed_tokens.weight", offset, count, stack_.d.D);
        head_ = &h;
        head_count_ = count;
        return forward(ids);
    }

    // going: throws when the request was cancelled
    std::vector<float> step(int32_t token, const std::function<void()>& going) {
        if (npu_ && !broken_ && valid_ >= kHostRows) {
            if (test_left_ > 0) return step_test(token);
            if (!test_) {
                if (npu_lm::checking()) return step_check(token);
                try {
                    return step_npu(token);
                } catch (const std::exception& e) {
                    // the tokens stepped there since the states went run again here, from the states of then
                    std::fprintf(stderr, "StrixFlow: ace_music: a token step failed on the NPU (%s); the steps run on the CPU\n", e.what());
                    broken_ = true;
                    nstate_.reset();
                    const std::vector<int32_t> again = std::move(stepped_);
                    stepped_.clear();
                    valid_ -= again.size();
                    for (size_t i = 0; i < again.size(); ++i) {
                        if (i % 8 == 0) going();
                        forward({again[i]});
                    }
                }
            }
        }
        return forward({token});
    }

private:
    // The model's layers as the NPU's program takes them
    void attach(Pool& pool) {
        const Q35& d = stack_.d;
        if (d.interval == 0 || prelude_ % d.interval || core_ % d.interval || coda_ % d.interval || d.KH != d.VH || d.KD != d.VD) return;
        npu_q35::Dims nd;
        nd.D = d.D;
        nd.F = d.F;
        nd.H = d.H;
        nd.KV = d.KV;
        nd.HD = d.HD;
        nd.KH = d.KH;
        nd.KD = d.KD;
        nd.VH = d.VH;
        nd.VD = d.VD;
        nd.conv = d.conv;
        nd.rot = d.rot;
        nd.period = d.interval;
        nd.eps = d.eps;
        std::vector<npu_q35::Layer> layers(stack_.layers.size());
        for (size_t l = 0; l < layers.size(); ++l) {
            const Q35Layer& L = stack_.layers[l];
            npu_q35::Layer& n = layers[l];
            n.full = L.full;
            n.in_norm = &L.in_norm;
            n.post_norm = &L.post_norm;
            n.gate_up = &L.gate_up;
            n.down = &L.down;
            if (L.full) {
                n.qkv = &L.qkv;
                n.o = &L.o;
                n.q_norm = &L.q_norm;
                n.k_norm = &L.k_norm;
            } else {
                n.qkvz = &L.qkvz;
                n.ab = &L.ab;
                n.out = &L.out;
                n.conv = &L.conv;
                n.dt_bias = &L.dt_bias;
                n.a_exp = &L.a_exp;
                n.norm = &L.norm;
            }
        }
        npu_ = npu_lm::attach_q35(nd, layers, stack_.inv, pool, "ace_music");
        if (const char* v = std::getenv("STRIXFLOW_Q35_TEST"); npu_ && v && *v && std::atoi(v) > 0) {
            test_ = true;
            test_left_ = static_cast<size_t>(std::atoi(v));
        }
        if (const char* v = std::getenv("STRIXFLOW_Q35_FAIL"); npu_ && v && *v && std::atoi(v) >= 0) fail_at_ = static_cast<size_t>(std::atoi(v));
    }

    // The orthogonal injection at a visit of the core, over R rows of x: the first visit makes the write rows from x
    // and starts from the learned state of each position, a later one from x
    void inject(std::vector<float>& x, std::vector<float>& write, std::vector<float>& state, size_t R) {
        const size_t D = stack_.d.D;
        if (write.empty()) {
            write.resize(R * D);
            avector<uint16_t> xb(R * (D + 32));
            for (size_t r = 0; r < R; ++r) cpu_text::bf16_row(run_.isa(), x.data() + r * D, nullptr, 1.f, xb.data() + r * (D + 32), D);
            cpu_decoder::gemm(run_.pool(), run_.isa(), R, {{xb.data(), D + 32, &proj_, write.data(), D, false}});
            for (size_t r = 0; r < R; ++r)
                for (size_t e = 0; e < D; ++e) write[r * D + e] *= scale_[e];
            for (size_t r = 0; r < R; ++r) initial_.row(static_cast<int32_t>(valid_ + r), state.data() + r * D);
        } else {
            state = x;
        }
        for (size_t r = 0; r < R; ++r) {
            float* sr = state.data() + r * D;
            const float* w = write.data() + r * D;
            double num = 0, den = 0;
            for (size_t e = 0; e < D; ++e) {
                sr[e] *= decay_[e];
                num += static_cast<double>(sr[e]) * w[e];
                den += static_cast<double>(w[e]) * w[e];
            }
            const float coef = static_cast<float>(num / (den + eps_));
            float* xr = x.data() + r * D;
            for (size_t e = 0; e < D; ++e) xr[e] = sr[e] - w[e] * coef + w[e];
        }
    }

    // The logits of the head's slice after row R - 1 of x; hidden: its final-normed row
    std::vector<float> logits_of(const float* x, size_t R, std::vector<float>* hidden = nullptr) {
        const size_t D = stack_.d.D;
        std::vector<float> last(D);
        run_.final_norm(stack_, x, R - 1, R, last.data());
        avector<uint16_t> xb(D + 32);
        cpu_text::bf16_row(run_.isa(), last.data(), nullptr, 1.f, xb.data(), D);
        std::vector<float> logits(head_->out);
        cpu_decoder::gemm(run_.pool(), run_.isa(), 1, {{xb.data(), 0, head_, logits.data(), head_->out, false}});
        logits.resize(head_count_);
        if (hidden) *hidden = std::move(last);
        return logits;
    }

    std::vector<float> forward(const std::vector<int32_t>& ids, std::vector<float>* hidden = nullptr) {
        const size_t R = ids.size(), D = stack_.d.D;
        std::vector<float> x(R * D), write, state(R * D);
        for (size_t r = 0; r < R; ++r) embed_.row(ids[r], x.data() + r * D);
        Pass p;
        p.R = R;
        p.pos0 = valid_;
        p.causal = true;
        p.cached = true;
        for (size_t slot = 0; slot < physical_.size(); ++slot) {
            const size_t index = physical_[slot];
            if (index == prelude_) inject(x, write, state, R);       // at each visit of the core
            run_.layer(stack_, index, x.data(), p, &states_[slot]);
        }
        valid_ += R;
        return logits_of(x.data(), R, hidden);
    }

    // ------------------------------------------------------------------------------------------------ on the NPU

    // The CPU's states of the sequence into the NPU's memory
    void upload() {
        nstate_ = npu_->make_state(std::vector<uint32_t>(physical_.begin(), physical_.end()), valid_ + 1);
        for (size_t slot = 0; slot < physical_.size(); ++slot) {
            const Q35State& st = states_[slot];
            if (stack_.d.full(physical_[slot])) npu_->put_full(*nstate_, slot, st.k.data(), st.v.data(), st.len);
            else npu_->put_delta(*nstate_, slot, st.S.empty() ? nullptr : st.S.data(), st.tail.empty() ? nullptr : st.tail.data());
        }
        stepped_.clear();
    }

    // The row x of position valid_ through the layers there: a runlist from one visit of the core to the next, the
    // injection between them here. The NPU lock is held for the token (the runs take it too, a thread can take it more
    // than once): another process's job runs between two tokens, not between two runlists of one.
    void rows_npu(std::vector<float>& x) {
        const size_t D = stack_.d.D;
        npu_lock lock;
        if (!nstate_) upload();
        std::vector<float> write, state(D), y(D);
        size_t slot = 0;
        while (slot < physical_.size()) {
            if (physical_[slot] == prelude_) inject(x, write, state, 1);
            size_t end = slot + 1;
            while (end < physical_.size() && physical_[end] != prelude_) ++end;
            npu_->run(*nstate_, slot, end - slot, valid_, x.data(), y.data());
            // STRIXFLOW_Q35_FAIL=<n> (a test): step n there fails after its first layers
            if (slot == 0 && npu_steps_ == fail_at_) throw std::runtime_error("a failure the test asked for");
            x.swap(y);
            slot = end;
        }
        ++npu_steps_;
    }

    std::vector<float> step_npu(int32_t token) {
        std::vector<float> x(stack_.d.D);
        embed_.row(token, x.data());
        rows_npu(x);
        std::vector<float> logits = logits_of(x.data(), 1);
        stepped_.push_back(token);
        valid_ += 1;
        return logits;
    }

    static double cosine(const float* a, const float* b, size_t n) {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < n; ++i) {
            ab += static_cast<double>(a[i]) * b[i];
            aa += static_cast<double>(a[i]) * a[i];
            bb += static_cast<double>(b[i]) * b[i];
        }
        return aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : 0.0;
    }

    // |a - b| / |b|, in percent
    static double off(const float* a, const float* b, size_t n) {
        double dd = 0, bb = 0;
        for (size_t i = 0; i < n; ++i) {
            const double e = static_cast<double>(a[i]) - b[i];
            dd += e * e;
            bb += static_cast<double>(b[i]) * b[i];
        }
        return bb > 0 ? 100.0 * std::sqrt(dd / bb) : (dd > 0 ? 100.0 : 0.0);
    }

    // STRIXFLOW_NPU_LM_CHECK: the token on the NPU, on its own states there, beside the CPU's step, which is the result
    std::vector<float> step_check(int32_t token) {
        const size_t D = stack_.d.D;
        std::vector<float> xn(D), hn, hc;
        embed_.row(token, xn.data());
        bool ran = false;
        try {
            rows_npu(xn);
            ran = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "StrixFlow: ace_music: a token step failed on the NPU (%s); the check ends\n", e.what());
            broken_ = true;
            nstate_.reset();
        }
        std::vector<float> logits = forward({token}, &hc);
        if (ran) {
            const std::vector<float> ln = logits_of(xn.data(), 1, &hn);
            const double c = cosine(hn.data(), hc.data(), D);
            check_.steps += 1;
            check_.cos += c;
            check_.low = std::min(check_.low, c);
            const size_t n = logits.size();
            size_t an = 0, ac = 0;
            float mn = -std::numeric_limits<float>::infinity(), mc = mn;
            for (size_t i = 0; i < n; ++i) {
                if (ln[i] > mn) mn = ln[i], an = i;
                if (logits[i] > mc) mc = logits[i], ac = i;
            }
            check_.same += an == ac ? 1 : 0;
            check_.lcos += cosine(ln.data(), logits.data(), n);
            // KL(CPU's | NPU's) of the slice's distributions
            double zc = 0, zn = 0;
            for (size_t i = 0; i < n; ++i) {
                zc += std::exp(static_cast<double>(logits[i]) - mc);
                zn += std::exp(static_cast<double>(ln[i]) - mn);
            }
            double kl = 0;
            for (size_t i = 0; i < n; ++i) {
                const double lc = static_cast<double>(logits[i]) - mc - std::log(zc), lp = static_cast<double>(ln[i]) - mn - std::log(zn);
                kl += std::exp(lc) * (lc - lp);
            }
            check_.kl += kl;
            // a line every 250 steps too: whether the rows there drift from the CPU's as a sequence grows
            part_.steps += 1;
            part_.cos += c;
            part_.low = std::min(part_.low, c);
            part_.same += an == ac ? 1 : 0;
            part_.kl += kl;
            if (part_.steps == 250) {
                std::fprintf(stderr, "  check npu_q35: ace_music: steps %zu to %zu: rows' cosine %.5f (lowest %.5f); the same first token in %zu of %zu; KL %.4f nats\n",
                             check_.steps - part_.steps + 1, check_.steps, part_.cos / part_.steps, part_.low, part_.same, part_.steps, part_.kl / part_.steps);
                part_ = Check{};
            }
        }
        return logits;
    }

    // STRIXFLOW_Q35_TEST=<steps>: every period of a token on the NPU with the CPU's input row of it, beside the CPU's
    // layers, which are the result: the period's output row and what each of its layers left in its state, against
    // the CPU's. The states there go on from their own.
    std::vector<float> step_test(int32_t token) {
        const Q35& d = stack_.d;
        const size_t D = d.D, period = d.interval, C = d.channels(), kvd = d.KV * d.HD;
        if (!nstate_) upload();
        if (tests_.size() != physical_.size()) tests_.assign(physical_.size(), Test{});
        std::vector<float> x(D), write, state(D), xin(D), yn(D), S(d.VH * d.VD * d.KD), tail((d.conv - 1) * C), k(kvd), v(kvd);
        embed_.row(token, x.data());
        Pass p;
        p.R = 1;
        p.pos0 = valid_;
        p.causal = true;
        p.cached = true;
        for (size_t slot = 0; slot < physical_.size(); ++slot) {
            if (physical_[slot] == prelude_) inject(x, write, state, 1);
            if (slot % period == 0) xin = x;
            run_.layer(stack_, physical_[slot], x.data(), p, &states_[slot]);
            if (slot % period != period - 1) continue;
            const size_t first = slot + 1 - period;
            npu_->run(*nstate_, first, period, valid_, xin.data(), yn.data());
            for (size_t s = first; s <= slot; ++s) {
                Test& t = tests_[s];
                const Q35State& st = states_[s];
                double a = 0, b = 0;
                if (d.full(physical_[s])) {
                    npu_->get_full(*nstate_, s, valid_, 1, k.data(), v.data());
                    a = off(k.data(), st.k.data() + valid_ * kvd, kvd);
                    b = off(v.data(), st.v.data() + valid_ * kvd, kvd);
                    const double y = off(yn.data(), x.data(), D);
                    t.y += y;
                    t.y_most = std::max(t.y_most, y);
                    t.cos += cosine(yn.data(), x.data(), D);
                } else {
                    npu_->get_delta(*nstate_, s, S.data(), tail.data());
                    a = off(S.data(), st.S.data(), S.size());
                    b = off(tail.data() + (d.conv - 2) * C, st.tail.data() + (d.conv - 2) * C, C);
                }
                t.a += a;
                t.a_most = std::max(t.a_most, a);
                t.b += b;
                t.b_most = std::max(t.b_most, b);
                t.n += 1;
            }
        }
        valid_ += 1;
        --test_left_;
        return logits_of(x.data(), 1);
    }

    // The check's or the test's lines of the sequence that ends
    void report() {
        if (check_.steps != 0) {
            std::fprintf(stderr,
                         "  check npu_q35: ace_music on %s: %zu steps beside the CPU's: rows' cosine %.5f (lowest %.5f); the same first token in %zu of %zu; "
                         "logits' cosine %.5f, KL %.4f nats\n",
                         npu_ ? npu_->name().c_str() : "?", check_.steps, check_.cos / check_.steps, check_.low, check_.same, check_.steps,
                         check_.lcos / check_.steps, check_.kl / check_.steps);
            check_ = Check{};
            part_ = Check{};
        }
        if (!tests_.empty()) {
            const Q35& d = stack_.d;
            for (size_t s = 0; s < tests_.size(); ++s) {
                const Test& t = tests_[s];
                if (t.n == 0) continue;
                if (d.full(physical_[s]))
                    std::fprintf(stderr,
                                 "  test npu_q35: slot %2zu (layer %2zu, attention): %zu rows: k %.2f %% (most %.2f), v %.2f %% (most %.2f); the period's "
                                 "output %.2f %% (most %.2f), cosine %.5f\n",
                                 s, physical_[s], t.n, t.a / t.n, t.a_most, t.b / t.n, t.b_most, t.y / t.n, t.y_most, t.cos / t.n);
                else
                    std::fprintf(stderr, "  test npu_q35: slot %2zu (layer %2zu, DeltaNet): %zu rows: state %.2f %% (most %.2f), q | k | v row %.2f %% (most %.2f)\n",
                                 s, physical_[s], t.n, t.a / t.n, t.a_most, t.b / t.n, t.b_most);
            }
            tests_.clear();
        }
    }

    struct Check {
        size_t steps = 0, same = 0;
        double cos = 0, low = 1, lcos = 0, kl = 0;
    };
    struct Test {
        size_t n = 0;
        double a = 0, a_most = 0, b = 0, b_most = 0, y = 0, y_most = 0, cos = 0;
    };

    const gguf::File& g_;
    Q35Runner run_;
    Q35Stack stack_;
    cpu_decoder::Embedding embed_, initial_;
    DLinear proj_;
    std::map<std::pair<size_t, size_t>, DLinear> heads_;
    const DLinear* head_ = nullptr;
    std::vector<float> scale_, decay_;
    size_t prelude_, core_, coda_;
    float eps_;
    std::vector<size_t> physical_;
    std::vector<Q35State> states_;
    size_t valid_ = 0, head_count_ = 0;
    // the token steps on the NPU (null: on the CPU): the sequence's states there, the tokens stepped there since the
    // CPU's states went (the CPU's stay as they were then)
    std::shared_ptr<npu_q35::Model> npu_;
    std::shared_ptr<npu_q35::Model::State> nstate_;
    std::vector<int32_t> stepped_;
    size_t npu_steps_ = 0, npu_steps0_ = 0;
    npu_q35::Model::Times times0_;
    bool broken_ = false, test_ = false;
    size_t test_left_ = 0, fail_at_ = SIZE_MAX;
    Check check_, part_;                          // a sequence's check, and its last steps' (a line every 250)
    std::vector<Test> tests_;
};

// ---------------------------------------------------------------------------------------------------- sampling

// HfSampler's sample() as the session calls it on a CPU backend: temperature, top-k, top-p (HF's processors), then
// std::discrete_distribution over the kept tokens' exp(score - max) with the stage's std::mt19937
int32_t hf_sample(std::vector<float>& scores, float temperature, int64_t top_k, float top_p, std::mt19937& rng) {
    const size_t V = scores.size();
    if (temperature != 1.0f)
        for (float& s : scores) s /= temperature;
    if (top_k > 0 && static_cast<size_t>(top_k) < V) {
        std::vector<int32_t> order(V);
        std::iota(order.begin(), order.end(), 0);
        auto kth = order.begin() + (top_k - 1);
        std::nth_element(order.begin(), kth, order.end(), [&](int32_t a, int32_t b) { return scores[a] > scores[b]; });
        const float threshold = scores[*kth];
        for (float& s : scores)
            if (s < threshold) s = -std::numeric_limits<float>::infinity();
    }
    if (top_p < 1.0f) {
        std::vector<int32_t> sorted;
        for (size_t i = 0; i < V; ++i)
            if (std::isfinite(scores[i])) sorted.push_back(static_cast<int32_t>(i));
        std::sort(sorted.begin(), sorted.end(), [&](int32_t a, int32_t b) { return scores[a] == scores[b] ? a < b : scores[a] < scores[b]; });
        const float mx = scores[sorted.back()];
        std::vector<double> w(sorted.size());
        double total = 0;
        for (size_t i = 0; i < sorted.size(); ++i) total += w[i] = std::exp(static_cast<double>(scores[sorted[i]] - mx));
        double cum = 0;
        const double remove = 1.0 - static_cast<double>(top_p);
        const size_t protected_from = sorted.size() - std::min<size_t>(1, sorted.size());
        for (size_t i = 0; i < sorted.size(); ++i) {
            cum += w[i] / total;
            if (i < protected_from && cum <= remove) scores[sorted[i]] = -std::numeric_limits<float>::infinity();
        }
    }
    std::vector<int32_t> cand;
    std::vector<double> weights;
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < V; ++i)
        if (std::isfinite(scores[i])) {
            cand.push_back(static_cast<int32_t>(i));
            mx = std::max(mx, scores[i]);
        }
    if (cand.empty()) throw std::runtime_error("acemusic: the sampler has no finite logits");
    for (const int32_t c : cand) weights.push_back(std::exp(static_cast<double>(scores[c] - mx)));
    std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
    return cand[dist(rng)];
}

// ---------------------------------------------------------------------------------------------------- the language classifier

class LyricLanguage {
public:
    LyricLanguage(const gguf::File& g, const json& config) {
        for (const auto& l : config.at("languages")) languages_.push_back(l.get<std::string>());
        const auto ints = [&](const std::string& name) {
            // I32 (GGML type 26): the reader maps it but does not decode it; its count of 4-byte values, checked against the file
            const gguf::Tensor& t = g.tensor(name);
            if (t.type != 26) throw std::runtime_error("acemusic: " + name + " is not I32");
            std::vector<int32_t> v(static_cast<size_t>(t.count()));
            if (t.offset + v.size() * 4 > g.size()) throw std::runtime_error("acemusic: " + name + " is outside the file");
            std::memcpy(v.data(), g.data(t), v.size() * 4);
            return v;
        };
        transitions_ = ints("language/transitions");
        offsets_ = ints("language/offsets");
        features_ = ints("language/features");
        const gguf::Tensor& w = g.tensor("language/weights");
        features_count_ = static_cast<size_t>(w.shape[0]);
        weights_ = g.floats("language/weights", features_count_ * languages_.size());
        prior_ = g.floats("language/prior", languages_.size());
        const size_t states = transitions_.size() / 256;
        if (states == 0 || offsets_.size() != states + 1) throw std::runtime_error("acemusic: an invalid language classifier");
        for (const int32_t t : transitions_)
            if (t < 0 || static_cast<size_t>(t) >= states) throw std::runtime_error("acemusic: an invalid language classifier");
        for (const int32_t f : features_)
            if (f < 0 || static_cast<size_t>(f) >= features_count_) throw std::runtime_error("acemusic: an invalid language classifier");
    }

    std::string classify(const std::string& text) const {
        std::vector<uint32_t> counts(features_count_, 0);
        int32_t state = 0;
        for (const unsigned char b : text) {
            state = transitions_[static_cast<size_t>(state) * 256 + b];
            for (int32_t i = offsets_[state]; i < offsets_[state + 1]; ++i) ++counts[static_cast<size_t>(features_[i])];
        }
        std::vector<double> scores(prior_.begin(), prior_.end());
        for (size_t f = 0; f < counts.size(); ++f)
            if (counts[f])
                for (size_t l = 0; l < scores.size(); ++l) scores[l] += double(counts[f]) * weights_[f * scores.size() + l];
        return languages_[static_cast<size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin())];
    }

    std::string resolve(const std::string& planned, const std::string& lyrics) const {
        static const std::regex tags(R"(\[[^\]]*\])");
        static const std::regex outer(R"(^\s+|\s+$)");
        const std::string words = std::regex_replace(std::regex_replace(lyrics, tags, " "), outer, "");
        if (words.empty()) return "zxx";
        const std::string first = std::regex_replace(planned.substr(0, planned.find(',')), outer, "");
        if (!first.empty() && first != "unknown" && first != "und" && first != "zxx" && first != "None" && first != "none" && first != "null" &&
            first != "N/A")
            return first;
        return classify(words);
    }

private:
    std::vector<std::string> languages_;
    std::vector<int32_t> transitions_, offsets_, features_;
    std::vector<float> weights_, prior_;
    size_t features_count_ = 0;
};

// ---------------------------------------------------------------------------------------------------- the DiT

struct TextCondition {
    std::vector<float> prompt, lyrics;               // the encoders' hidden states [n][1024]
    size_t prompt_rows = 0, lyric_rows = 0;
};

class Denoiser {
public:
    // options.dit_kernels: the layers' matrix products on the NPU (music_acemusic_dit_npu.hpp) with the weights of `cache`; a
    // failure is said on stderr, the CPU runs the layers then. g outlives the denoiser.
    Denoiser(Pool& pool, const gguf::File& g, const Q35& d, const Q35& text, const Options& options, const acemusicnpu::Pack& cache)
        : run_(pool), g_(g), td_(text) {
        stack_.d = d;
        if (options.dit_kernels) {
            try {
                stack_.final_norm = one_plus(g.floats(kFinalNorm, d.D));
                const acemusicnpu::DitShape shape{d.D, d.F, d.layers, d.interval, {d.H, d.KV, d.HD, d.KH, d.KD, d.rot, d.theta, d.eps}};
                npu_ = std::make_unique<acemusicnpu::Dit>(g, options.dit_kernels, cache, options.device, pool, shape);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "StrixFlow: acemusic: the flow transformer could not be put on the NPU (%s); it runs on the CPU\n", e.what());
            }
        }
        if (!npu_) load_layers();
        const auto lin = [&](const std::string& n, bool bias = true) {
            const gguf::Tensor& t = g.tensor(n + ".weight");
            const size_t out = static_cast<size_t>(t.shape[0]), in = static_cast<size_t>(t.shape[1]);
            return cpu_decoder::make_linear(pool, g, {{n + ".weight", out}}, in, true, bias ? n + ".bias" : "");
        };
        target_ = lin("dit/model.target_proj");
        source_ = lin("dit/model.src_proj");
        proj_in_ = lin("dit/model.proj_in");
        proj_out_ = lin("dit/model.proj_out");
        prompt_proj_ = lin("dit/model.prompt_proj");
        lyric_proj_ = lin("dit/model.lyric_proj");
        flow_ = lin("dit/model.flow_head");
        music_proj_ = lin("dit/model.embeddings.ace_music_token_proj", false);
        t1_ = lin("dit/model.t_embed.mlp.0");
        t2_ = lin("dit/model.t_embed.mlp.2");
        mask_ = cpu_decoder::Embedding(g, "dit/model.embeddings.mask_embed.weight", d.D);
        marks_ = cpu_decoder::Embedding(g, "dit/model.embeddings.time_embed.weight", d.D);
        music_ = cpu_decoder::Embedding(g, "dit/model.embeddings.ace_music_token_embed.weight", 512);
        null_vocal_ = g.floats("dit/model.vocal_ref_encoder.null_token", d.D);
        freqs_.resize(128);
        for (size_t i = 0; i < 128; ++i) freqs_[i] = std::exp(-std::log(10000.0F) * static_cast<float>(i) / 128.0F);
    }

    // What the evaluations on the NPU took so far (none: zeros)
    acemusicnpu::Dit::Times npu_times() const { return npu_ ? npu_->times() : npu_times_; }

    // A window: the text, the music tokens, the source latents [frames][128], the mask
    void prepare(const TextCondition& text, const std::vector<int32_t>& codes, const std::vector<float>& source, const std::vector<int32_t>& mask) {
        const size_t D = stack_.d.D, F = codes.size();
        Pool& pool = run_.pool();
        const auto isa = run_.isa();
        frames_ = F;
        prefix_rows_ = text.prompt_rows + text.lyric_rows + 2;
        // the prefix: prompt_proj, lyric_proj, the null vocal row (the time row is set per evaluation)
        prefix_.assign(prefix_rows_ * D, 0.f);
        const auto project = [&](const std::vector<float>& in, size_t rows, size_t width, const DLinear& L, float* out) {
            avector<uint16_t> xb(rows * (width + 32));
            pool.run(rows, [&](size_t r) { cpu_text::bf16_row(isa, in.data() + r * width, nullptr, 1.f, xb.data() + r * (width + 32), width); });
            cpu_decoder::gemm(pool, isa, rows, {{xb.data(), width + 32, &L, out, L.out, false}});
        };
        project(text.prompt, text.prompt_rows, td_.D, prompt_proj_, prefix_.data());
        project(text.lyrics, text.lyric_rows, td_.D, lyric_proj_, prefix_.data() + text.prompt_rows * D);
        std::copy(null_vocal_.begin(), null_vocal_.end(), prefix_.begin() + (text.prompt_rows + text.lyric_rows) * D);
        // the audio rows' fixed part: [_, src_proj(source), mask_embed, time mark] and the music tokens
        cond_.assign(F * 4 * D, 0.f);
        std::vector<float> src(F * D);
        project(source, F, 128, source_, src.data());
        std::vector<float> m(512), mp(F * 512);
        for (size_t f = 0; f < F; ++f) {
            std::memcpy(cond_.data() + f * 4 * D + D, src.data() + f * D, D * sizeof(float));
            mask_.row(mask[f], cond_.data() + f * 4 * D + 2 * D);
            const int32_t mark = f % 5 == 0 ? static_cast<int32_t>(std::min<size_t>(f / 5 + 1, 4095)) : 0;
            marks_.row(mark, cond_.data() + f * 4 * D + 3 * D);
            music_.row(codes[f], mp.data() + f * 512);
        }
        music_rows_.assign(F * D, 0.f);
        project(mp, F, 512, music_proj_, music_rows_.data());
    }

    // The velocity [frames][128] of the latent value [frames][128] at time t. rows: the name its layers' rows are dumped
    // under, "" for none.
    std::vector<float> predict(const std::vector<float>& value, float t, const std::string& rows = "") {
        const size_t evaluation = evaluations_++, total = prefix_rows_ + frames_;
        std::vector<float> x = first_rows(value, t);
        if (!rows.empty()) dump(rows + "_x0.f32", x.data(), x.size());
        if (npu_ && total <= npu_->max_rows()) {
            // STRIXFLOW_ACEMUSIC_DIT_FAIL=<n> (a test): evaluation n fails there, half way through the layers
            const char* fail = std::getenv("STRIXFLOW_ACEMUSIC_DIT_FAIL");
            const bool fails = fail && *fail && static_cast<size_t>(std::atoi(fail)) == evaluation;
            try {
                npu_->run(x.data(), total, prefix_rows_, [&](size_t l) {
                    if (!rows.empty()) dump(rows + "_x" + std::to_string(l + 1) + ".f32", x.data(), x.size());
                    if (fails && l == stack_.d.layers / 2) throw std::runtime_error("a failure the test asked for");
                });
            } catch (const std::exception& e) {
                std::fprintf(stderr, "StrixFlow: acemusic: the flow transformer failed on the NPU (%s); it runs on the CPU from here\n", e.what());
                npu_times_ = npu_->times();
                npu_.reset();
                x = first_rows(value, t);
            }
            if (npu_) {
                std::vector<float> v = velocity(x);
                if (!compares()) return v;
                // every evaluation on the CPU too, the song going on with the NPU's
                x = first_rows(value, t);
                run_layers(x, "");
                const Agreement a(v, velocity(x));
                std::fprintf(stderr, "  acemusic DiT compare, evaluation %zu (%zu rows, t %.3f): velocity to the CPU's cosine %.6f, %.1f dB\n", evaluation, total, t, a.cosine, a.db);
                return v;
            }
        }
        run_layers(x, rows);
        return velocity(x);
    }

private:
    static constexpr const char* kFinalNorm = "dit/model.final_norm.weight";

    // The CPU's layers, made when they are first needed
    void load_layers() {
        if (stack_.layers.empty()) stack_ = load_q35(run_.pool(), g_, Q35(stack_.d), "dit/model.transformer.layers.", kFinalNorm, true);
    }

    // The rows the layers begin with: the prefix with the time's row, and the audio rows of the latent
    std::vector<float> first_rows(const std::vector<float>& value, float t) {
        const size_t D = stack_.d.D, F = frames_, P = prefix_rows_, total = P + F;
        Pool& pool = run_.pool();
        const auto isa = run_.isa();
        std::vector<float> x(total * D);
        std::memcpy(x.data(), prefix_.data(), P * D * sizeof(float));
        // the time row: [cos | sin](t freqs), mlp.0, SiLU, mlp.2
        {
            std::vector<float> e(256), h(D), out(D);
            for (size_t i = 0; i < 128; ++i) {
                const float a = t * freqs_[i];
                e[i] = std::cos(a);
                e[128 + i] = std::sin(a);
            }
            avector<uint16_t> xb(D + 32);
            cpu_text::bf16_row(isa, e.data(), nullptr, 1.f, xb.data(), 256);
            cpu_decoder::gemm(pool, isa, 1, {{xb.data(), 0, &t1_, h.data(), D, false}});
            cpu_text::sigmoid_row(isa, h.data(), D, true);
            cpu_text::bf16_row(isa, h.data(), nullptr, 1.f, xb.data(), D);
            cpu_decoder::gemm(pool, isa, 1, {{xb.data(), 0, &t2_, out.data(), D, false}});
            std::memcpy(x.data() + (P - 1) * D, out.data(), D * sizeof(float));
        }
        // the audio rows: proj_in([target_proj(value), src, mask, mark]) + the music tokens
        {
            std::vector<float> tgt(F * D);
            avector<uint16_t> xb(F * (4 * D + 32));
            pool.run(F, [&](size_t r) { cpu_text::bf16_row(isa, value.data() + r * 128, nullptr, 1.f, xb.data() + r * (128 + 32), 128); });
            cpu_decoder::gemm(pool, isa, F, {{xb.data(), 128 + 32, &target_, tgt.data(), D, false}});
            pool.run(F, [&](size_t r) {
                std::vector<float> row(4 * D);
                std::memcpy(row.data(), tgt.data() + r * D, D * sizeof(float));
                std::memcpy(row.data() + D, cond_.data() + r * 4 * D + D, 3 * D * sizeof(float));
                cpu_text::bf16_row(isa, row.data(), nullptr, 1.f, xb.data() + r * (4 * D + 32), 4 * D);
            });
            float* audio = x.data() + P * D;
            std::memcpy(audio, music_rows_.data(), F * D * sizeof(float));
            cpu_decoder::gemm(pool, isa, F, {{xb.data(), 4 * D + 32, &proj_in_, audio, D, true}});
        }
        return x;
    }

    // The layers on the CPU
    void run_layers(std::vector<float>& x, const std::string& rows) {
        load_layers();
        Pass p;
        p.R = prefix_rows_ + frames_;
        p.pos0 = 0;
        p.causal = false;
        p.cached = false;
        p.audio_start = prefix_rows_;
        for (size_t l = 0; l < stack_.d.layers; ++l) {
            p.backwards = !stack_.layers[l].full && l % 2 == 1;
            run_.layer(stack_, l, x.data(), p, nullptr);
            if (!rows.empty()) dump(rows + "_x" + std::to_string(l + 1) + ".f32", x.data(), x.size());
        }
    }

    // What follows the layers: the final norm of the audio rows, the two projections
    std::vector<float> velocity(const std::vector<float>& x) {
        const size_t D = stack_.d.D, F = frames_, P = prefix_rows_;
        Pool& pool = run_.pool();
        const auto isa = run_.isa();
        std::vector<float> a(F * D);
        run_.final_norm(stack_, x.data(), P, P + F, a.data());
        avector<uint16_t> xb(F * (D + 32));
        pool.run(F, [&](size_t r) { cpu_text::bf16_row(isa, a.data() + r * D, nullptr, 1.f, xb.data() + r * (D + 32), D); });
        std::vector<float> h(F * D);
        cpu_decoder::gemm(pool, isa, F, {{xb.data(), D + 32, &proj_out_, h.data(), D, false}});
        pool.run(F, [&](size_t r) { cpu_text::bf16_row(isa, h.data() + r * D, nullptr, 1.f, xb.data() + r * (D + 32), D); });
        std::vector<float> v(F * flow_.out);
        cpu_decoder::gemm(pool, isa, F, {{xb.data(), D + 32, &flow_, v.data(), flow_.out, false}});
        return v;
    }

    Q35Runner run_;
    const gguf::File& g_;
    Q35 td_;
    Q35Stack stack_;                                            // its layers only where the CPU runs them
    std::unique_ptr<acemusicnpu::Dit> npu_;                     // null: the CPU
    acemusicnpu::Dit::Times npu_times_;                         // of an NPU part that failed
    size_t evaluations_ = 0;
    DLinear target_, source_, proj_in_, proj_out_, prompt_proj_, lyric_proj_, flow_, music_proj_, t1_, t2_;
    cpu_decoder::Embedding mask_, marks_, music_;
    std::vector<float> null_vocal_, freqs_, prefix_, cond_, music_rows_;
    size_t frames_ = 0, prefix_rows_ = 0;
};

// ---------------------------------------------------------------------------------------------------- the noise and the solver

float inverse_erf(float input) {
    const double x = input;
    const double logarithm = std::log1p(-x * x);
    const double first = 2 / (3.14159265358979323846 * .147) + logarithm / 2;
    double value = std::copysign(std::sqrt(std::sqrt(first * first - logarithm / .147) - first), x);
    for (int i = 0; i < 6; ++i) value -= (std::erf(value) - x) / (1.1283791670955125739 * std::exp(-value * value));
    return static_cast<float>(value);
}

// render.cpp's Threefry 2x32-20 noise of frames x 128 values
std::vector<float> threefry_noise(int64_t frames, uint64_t seed) {
    const auto half = static_cast<size_t>(frames * 128 / 2);
    const auto high = static_cast<uint32_t>(seed >> 32), low = static_cast<uint32_t>(seed);
    const std::array<uint32_t, 3> keys{high, low, high ^ low ^ 0x1BD11BDAU};
    constexpr std::array<std::array<int, 4>, 2> rotations{{{13, 15, 26, 6}, {17, 29, 16, 24}}};
    const auto upper = std::nextafter(1.0F, 0.0F);
    std::vector<float> result(2 * half);
    for (size_t i = 0; i < half; ++i) {
        auto left = static_cast<uint32_t>(i) + high;
        auto right = static_cast<uint32_t>(i + half) + low;
        for (size_t block = 0; block < 5; ++block) {
            for (const auto shift : rotations[block % 2]) {
                left += right;
                right = left ^ ((right << shift) | (right >> (32 - shift)));
            }
            left += keys[(block + 1) % 3];
            right += keys[(block + 2) % 3] + static_cast<uint32_t>(block + 1);
        }
        for (size_t side = 0; side < 2; ++side) {
            float uniform = static_cast<float>(side ? right : left) * 0x1p-32F;
            uniform = std::min(uniform, upper);
            uniform *= 2;
            uniform -= upper;
            result[i + side * half] = inverse_erf(uniform) * std::sqrt(2.0F);
        }
    }
    return result;
}

std::vector<float> adams_weights(const std::vector<float>& nodes, float start, float end) {
    const double middle = (double(start) + end) / 2, half = (double(start) - end) / 2;
    const std::array<double, 2> points{middle - half / std::sqrt(3.0), middle + half / std::sqrt(3.0)};
    std::vector<float> weights(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        double sum = 0;
        for (const auto point : points) {
            double basis = 1;
            for (size_t j = 0; j < nodes.size(); ++j)
                if (j != i) basis *= (point - nodes[j]) / (double(nodes[i]) - nodes[j]);
            sum += basis;
        }
        weights[i] = static_cast<float>(sum / 2);
    }
    return weights;
}

struct Window {
    std::vector<int32_t> tokens;
    std::vector<float> reference;
    uint64_t seed = 42;
    int steps = 15;
    int64_t redo = 0;
};

// render.cpp's render_latents (no full context: the noise of 768 frames, its first ones)
std::vector<float> render(Denoiser& dit, const TextCondition& text, const std::vector<float>& silence, const Window& w,
                          const std::function<void(int, int)>& tick, int window_index) {
    const auto frames = static_cast<int64_t>(w.tokens.size());
    const auto reference_frames = static_cast<int64_t>(w.reference.size() / 128);
    if (frames < 1 || frames > 768 || w.redo < 0 || w.redo > reference_frames || reference_frames >= frames)
        throw std::runtime_error("acemusic: an invalid flow window");
    std::vector<float> source(static_cast<size_t>(frames * 128));
    for (size_t i = 0; i < source.size(); ++i) source[i] = silence[i % silence.size()];
    auto random = threefry_noise(768, w.seed);
    random.resize(static_cast<size_t>(frames * 128));
    if (window_index == 0) dump("am_w0_noise.f32", random.data(), random.size());
    std::vector<int32_t> mask(static_cast<size_t>(frames), 1);
    dit.prepare(text, w.tokens, source, mask);
    const auto locked = (reference_frames - w.redo) * 128;
    int evals = 0;
    const auto evaluate = [&](const std::vector<float>& x0, const std::vector<float>& eps, float t) {
        std::vector<float> value(source.size());
        for (size_t i = 0; i < value.size(); ++i) {
            value[i] = (1 - t) * x0[i] + t * eps[i];
            if (static_cast<int64_t>(i) < locked) value[i] = (1 - t) * w.reference[i] + t * random[i];
        }
        if (tick) tick(evals, w.steps + 1);
        const bool rows = window_index == 0 && (evals == 0 || evals == w.steps) && dump_blocks();
        const std::string name = "am_e" + std::to_string(evals++);
        return dit.predict(value, t, rows ? name : std::string());
    };
    std::vector<float> x0(random.size(), 0), eps = random;
    std::vector<std::vector<float>> history;
    std::vector<float> nodes;
    for (int step = 0; step < w.steps; ++step) {
        const auto t = static_cast<float>(1.0 - double(step) / w.steps);
        const auto next = static_cast<float>(1.0 - double(step + 1) / w.steps);
        std::vector<float> state(x0.size());
        for (size_t i = 0; i < state.size(); ++i) state[i] = (1 - t) * x0[i] + t * eps[i];
        auto velocity = evaluate(x0, eps, t);
        if (window_index == 0) dump("am_w0_v" + std::to_string(step) + ".f32", velocity.data(), velocity.size());
        history.insert(history.begin(), velocity);
        nodes.insert(nodes.begin(), t);
        if (history.size() > 3) {
            history.pop_back();
            nodes.pop_back();
        }
        if (step == 0) {
            std::vector<float> mx0(state.size()), meps(state.size());
            for (size_t i = 0; i < state.size(); ++i) {
                mx0[i] = state[i] - t * velocity[i];
                meps[i] = state[i] + (1 - t) * velocity[i];
            }
            velocity = evaluate(mx0, meps, t - (t - next) / 2);
        } else {
            const auto weights = adams_weights(nodes, t, t - (t - next));
            std::fill(velocity.begin(), velocity.end(), 0.f);
            for (size_t j = 0; j < history.size(); ++j)
                for (size_t i = 0; i < velocity.size(); ++i) velocity[i] += weights[j] * history[j][i];
        }
        for (size_t i = 0; i < state.size(); ++i) {
            x0[i] = state[i] - t * velocity[i];
            eps[i] = state[i] + (1 - t) * velocity[i];
        }
    }
    x0.resize(static_cast<size_t>(frames * 128));
    std::copy_n(w.reference.begin(), locked, x0.begin());
    for (int64_t row = 0; row < w.redo; ++row) {
        const auto blend = w.redo == 1 ? 0.0F : static_cast<float>(row) / static_cast<float>(w.redo - 1);
        for (int64_t c = 0; c < 128; ++c) {
            const auto index = static_cast<size_t>(locked + row * 128 + c);
            x0[index] = w.reference[index] + blend * (x0[index] - w.reference[index]);
        }
    }
    for (const float v : x0)
        if (!std::isfinite(v)) throw std::runtime_error("acemusic: the flow solver produced nonfinite latents");
    dump("am_w" + std::to_string(window_index) + "_latent.f32", x0.data(), x0.size());
    return x0;
}

// ---------------------------------------------------------------------------------------------------- the decoder

// An FFT of n (a power of two) complex values in place, sign +1 for the inverse's direction (no scaling)
void fft(std::vector<std::complex<double>>& a, int sign) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2 * 3.14159265358979323846 / static_cast<double>(len) * sign;
        const std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

class SpectralDecoder {
public:
    static constexpr int kStrides[8][2] = {{1, 1}, {2, 2}, {2, 2}, {1, 2}, {1, 2}, {1, 4}, {1, 2}, {1, 2}};

    // options.kernels: the blocks on the NPU (music_acemusic_npu.hpp) with the weights of `cache`; a failure is said on
    // stderr, the CPU runs them then. g outlives the decoder.
    SpectralDecoder(Pool& pool, const gguf::File& g, const Options& options, const acemusicnpu::Pack& cache)
        : pool_(pool), g_(g), isa_(oobleck::ops::best_isa()) {
        const auto lin = [&](const std::string& n) {
            const gguf::Tensor& t = g.tensor(n + ".weight");
            const size_t out = static_cast<size_t>(t.shape[0]), in = static_cast<size_t>(t.shape[1]);
            Lin L;
            L.out = out;
            L.in = in;
            L.w = pack(g.floats(n + ".weight", out * in), out, in, 1, 1, 1, 1, [](size_t, size_t) { return size_t{0}; });
            L.b = g.floats(n + ".bias", out);
            return L;
        };
        bn_alpha_ = g.floats("decoder/bottleneck.act.alpha", 128);
        bn_ib_ = g.floats("decoder/bottleneck.act.inverse_beta", 128);
        bn_alpha2_ = g.floats("decoder/bottleneck.act2.alpha", 8192);
        bn_ib2_ = g.floats("decoder/bottleneck.act2.inverse_beta", 8192);
        bn1_ = lin("decoder/bottleneck.conv1");
        bn2_ = lin("decoder/bottleneck.conv2");
        bns_ = lin("decoder/bottleneck.shortcut");
        if (options.kernels) {
            try {
                npu_ = std::make_unique<acemusicnpu::Decoder>(g, options.kernels, cache, options.device, pool_);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "StrixFlow: acemusic: the decoder could not be put on the NPU (%s); it runs on the CPU\n", error.what());
            }
        }
        if (!npu_) load_blocks();
        window_.resize(4096);
        const float step = static_cast<float>(2.0 * static_cast<double>(3.14159265358979323846F) / 4096);
        for (size_t i = 0; i < 4096; ++i) window_[i] = 0.5f - 0.5f * std::cos(step * static_cast<float>(i));
    }

    // latents [frames][128] (a tile) to stereo interleaved, frames x 1920 samples
    std::vector<float> decode_chunk(const float* latent, size_t frames, const std::function<void()>& check);

    // What the tiles on the NPU took so far (none: zeros)
    acemusicnpu::Decoder::Times npu_times() const { return npu_ ? npu_->times() : npu_times_; }

private:
    struct Lin {
        avector<float> w;
        std::vector<float> b;
        size_t out = 0, in = 0;
    };
    struct Conv2 {
        avector<float> w;                                       // conv64 [out / 64][taps cin][64], taps (dy, dx) row-major
        std::vector<float> b;
        size_t out = 0, in = 0, kh = 0, kw = 0;
    };
    struct Block {
        int ts = 1, fs = 1;
        size_t cin = 0, cout = 0;
        std::vector<float> alpha, ib, bias;
        Conv2 conv1, up, shortcut;
    };

    template <class Tap>
    static avector<float> pack(const std::vector<float>& W, size_t out, size_t in, size_t kh, size_t kw, size_t, size_t, Tap) {
        const size_t taps = kh * kw, n = (out + 63) / 64 * 64;
        avector<float> p(n * taps * in, 0.f);
        for (size_t o = 0; o < out; ++o)
            for (size_t t = 0; t < taps; ++t)
                for (size_t c = 0; c < in; ++c) p[((o / 64) * taps * in + t * in + c) * 64 + o % 64] = W[(o * in + c) * taps + t];
        return p;
    }

    Conv2 conv(const gguf::File& g, const std::string& n, bool bias) {
        const gguf::Tensor& t = g.tensor(n + ".weight");
        Conv2 c;
        c.out = static_cast<size_t>(t.shape[0]);
        c.in = static_cast<size_t>(t.shape[1]);
        c.kh = static_cast<size_t>(t.shape[2]);
        c.kw = static_cast<size_t>(t.shape[3]);
        c.w = pack(g.floats(n + ".weight", c.out * c.in * c.kh * c.kw), c.out, c.in, c.kh, c.kw, 0, 0, 0);
        if (bias) c.b = g.floats(n + ".bias", c.out);
        return c;
    }

    // y [rows][out] = x [rows][in] W^T + b (a 1x1 conv / Linear) on oobleck's fp32 GEMM
    void linear(const Lin& L, const float* x, size_t rows, float* y) {
        oobleck::ops::Conv c{};
        c.x = x;
        c.ldx = L.in;
        c.off[0] = 0;
        c.taps = 1;
        c.cin = L.in;
        c.w32 = L.w.data();
        c.bias = L.b.data();
        c.n = L.out;
        c.rows = rows;
        c.y = y;
        c.ystep = L.out;
        oobleck::ops::run(pool_, isa_, {c});
    }

    // A conv over a zero-padded grid [Hp][Wp][in] (row-major pixels): out[a] for anchors a = y Wp + x, y < oh, x < ow
    // (an anchor's taps at a + dy Wp + dx), into y [oh][Wp][out] (columns past ow junk)
    void conv_grid(const Conv2& C, const float* grid, size_t Wp, size_t oh, float* y, size_t n_out) {
        oobleck::ops::Conv c{};
        c.x = grid;
        c.ldx = C.in;
        for (size_t dy = 0; dy < C.kh; ++dy)
            for (size_t dx = 0; dx < C.kw; ++dx) c.off[dy * C.kw + dx] = static_cast<ptrdiff_t>(dy * Wp + dx);
        c.taps = C.kh * C.kw;
        c.cin = C.in;
        c.w32 = C.w.data();
        c.bias = C.b.empty() ? nullptr : C.b.data();
        c.n = n_out;
        c.rows = oh * Wp;
        c.y = y;
        c.ystep = n_out;
        oobleck::ops::run(pool_, isa_, {c});
    }

    static float snake(float x, float a, float b) {
        const float s = std::sin(x * a);
        return x + s * s * b;
    }

    // The CPU's blocks and output convolution (what the NPU runs otherwise), loaded when a tile needs them
    void load_blocks() {
        if (!out_w_.empty()) return;
        const gguf::File& g = g_;
        for (int i = 0; i < 8; ++i) {
            const std::string p = "decoder/block." + std::to_string(i) + ".";
            Block& B = blocks_[i];
            B.ts = kStrides[i][0];
            B.fs = kStrides[i][1];
            const gguf::Tensor& c1 = g.tensor(p + "conv1.weight");
            B.cout = static_cast<size_t>(c1.shape[0]);
            B.cin = static_cast<size_t>(c1.shape[1]);
            B.alpha = g.floats(p + "alpha");
            B.ib = g.floats(p + "inverse_beta");
            B.bias = g.floats(p + "bias", B.cout);
            B.conv1 = conv(g, p + "conv1", true);
            B.up = conv(g, p + "upsample", false);
            B.shortcut = conv(g, p + "shortcut", false);
        }
        const gguf::Tensor& o = g.tensor("decoder/output.weight");
        out_cin_ = static_cast<size_t>(o.shape[1]);
        const std::vector<float> ow = g.floats("decoder/output.weight", 2 * out_cin_ * 49);
        out_w_.resize(49 * 2 * out_cin_);                       // [tap][out][c]
        for (size_t oo = 0; oo < 2; ++oo)
            for (size_t c = 0; c < out_cin_; ++c)
                for (size_t t = 0; t < 49; ++t) out_w_[(t * 2 + oo) * out_cin_ + c] = ow[(oo * out_cin_ + c) * 49 + t];
        out_b_ = g.floats("decoder/output.bias", 2);
    }

    // One block over x [T][W][cin] (unpadded) into the next [T ts][W fs][cout]
    std::vector<float> block(const Block& B, const std::vector<float>& x, size_t T, size_t W);
    // The bottleneck: latents [frames][128] to x [frames][8][1024]
    std::vector<float> bottleneck(const float* latent, size_t frames);
    // The blocks and the output convolution on the CPU and the inverse STFT: x to stereo
    void decode_blocks(const std::vector<float>& x, size_t frames, const std::function<void()>& check, std::vector<float>& stereo);
    // A side's samples from its spectrum [T][W]
    void inverse_stft(const std::vector<float>& re, const std::vector<float>& im, size_t T, size_t W, size_t frames, size_t side, std::vector<float>& stereo);

    Pool& pool_;
    const gguf::File& g_;
    oobleck::ops::Isa isa_;
    std::unique_ptr<acemusicnpu::Decoder> npu_;                 // null: the CPU
    acemusicnpu::Decoder::Times npu_times_;                     // of an NPU decoder that failed
    size_t tiles_ = 0;
    std::vector<float> bn_alpha_, bn_ib_, bn_alpha2_, bn_ib2_;
    Lin bn1_, bn2_, bns_;
    std::array<Block, 8> blocks_;
    std::vector<float> out_w_, out_b_, window_;
    size_t out_cin_ = 0;
};

constexpr int SpectralDecoder::kStrides[8][2];

std::vector<float> SpectralDecoder::block(const Block& B, const std::vector<float>& x, size_t T, size_t W) {
    const size_t cin = B.cin, cout = B.cout, ts = static_cast<size_t>(B.ts), fs = static_cast<size_t>(B.fs);
    const size_t Hp = T + 2, Wp = W + 2;
    const size_t T2 = T * ts, W2 = W * fs;
    // the shortcut: a 1x1 conv, then nearest upsampling
    std::vector<float> sc(T * W * cout);
    {
        oobleck::ops::Conv c{};
        c.x = x.data();
        c.ldx = cin;
        c.off[0] = 0;
        c.taps = 1;
        c.cin = cin;
        c.w32 = B.shortcut.w.data();
        c.n = (cout + 63) / 64 * 64;
        if (c.n != cout) throw std::runtime_error("acemusic: a decoder conv's outputs are not a multiple of 64");
        c.rows = T * W;
        c.y = sc.data();
        c.ystep = cout;
        oobleck::ops::run(pool_, isa_, {c});
    }
    // snake, conv1 (3x3, padding 1)
    std::vector<float> grid(Hp * Wp * cin + 64 * cin, 0.f);
    pool_.run(T, [&](size_t t) {
        for (size_t f = 0; f < W; ++f) {
            const float* src = x.data() + (t * W + f) * cin;
            float* dst = grid.data() + ((t + 1) * Wp + f + 1) * cin;
            const float a = B.alpha[f], b = B.ib[f];
            for (size_t c = 0; c < cin; ++c) dst[c] = snake(src[c], a, b);
        }
    });
    std::vector<float> h(T * Wp * cout + 64 * cout);
    conv_grid(B.conv1, grid.data(), Wp, T, h.data(), cout);
    // snake again (the same factors), into a fresh padded grid
    std::vector<float> grid2(Hp * Wp * cout + 64 * cout, 0.f);
    pool_.run(T, [&](size_t t) {
        for (size_t f = 0; f < W; ++f) {
            const float* src = h.data() + (t * Wp + f) * cout;
            float* dst = grid2.data() + ((t + 1) * Wp + f + 1) * cout;
            const float a = B.alpha[f], b = B.ib[f];
            for (size_t c = 0; c < cout; ++c) dst[c] = snake(src[c], a, b);
        }
    });
    h = {};
    grid = {};
    // the phase-packed upsampling conv (padding 1): outputs oh x ow of cout ts fs channels
    const size_t oh = Hp - B.up.kh + 1, ow = Wp - B.up.kw + 1, nup = B.up.out;
    std::vector<float> u(oh * Wp * nup + 64 * nup);
    conv_grid(B.up, grid2.data(), Wp, oh, u.data(), nup);
    grid2 = {};
    // interleave: channel o = (c ts + q) fs + p is output (y ts + q, x fs + p), cropped at (ts / 2, fs / 2); plus the
    // shortcut (nearest) and the bias
    const size_t toff = ts > 1 ? ts / 2 : 0, foff = fs > 1 ? fs / 2 : 0;
    std::vector<float> out(T2 * W2 * cout);
    pool_.run(T2, [&](size_t to) {
        for (size_t fo = 0; fo < W2; ++fo) {
            const size_t ti = to + toff, fi = fo + foff;
            const size_t y = ti / ts, q = ti % ts, xx = fi / fs, pp = fi % fs;
            const float* srcp = u.data() + (y * Wp + xx) * nup;
            const float* s = sc.data() + ((to / ts) * W + fo / fs) * cout;
            float* dst = out.data() + (to * W2 + fo) * cout;
            for (size_t c = 0; c < cout; ++c) dst[c] = srcp[(c * ts + q) * fs + pp] + s[c] + B.bias[c];
        }
    });
    (void)ow;
    return out;
}

std::vector<float> SpectralDecoder::bottleneck(const float* latent, size_t frames) {
    // shortcut + conv2(snake2(conv1(snake(x)))), as [frames][1024 channels][8 bins]
    std::vector<float> s1(frames * 128), a(frames * 8192), b(frames * 8192), z(frames * 8192);
    for (size_t t = 0; t < frames; ++t)
        for (size_t c = 0; c < 128; ++c) s1[t * 128 + c] = snake(latent[t * 128 + c], bn_alpha_[c], bn_ib_[c]);
    linear(bns_, latent, frames, z.data());
    linear(bn1_, s1.data(), frames, a.data());
    pool_.run(frames, [&](size_t t) {
        for (size_t c = 0; c < 8192; ++c) a[t * 8192 + c] = snake(a[t * 8192 + c], bn_alpha2_[c], bn_ib2_[c]);
    });
    linear(bn2_, a.data(), frames, b.data());
    // z[t][c 8 + f] as the grid [t][f][c]
    std::vector<float> x(frames * 8 * 1024);
    pool_.run(frames, [&](size_t t) {
        for (size_t c = 0; c < 1024; ++c)
            for (size_t f = 0; f < 8; ++f) x[(t * 8 + f) * 1024 + c] = z[t * 8192 + c * 8 + f] + b[t * 8192 + c * 8 + f];
    });
    return x;
}

std::vector<float> SpectralDecoder::decode_chunk(const float* latent, size_t frames, const std::function<void()>& check) {
    const size_t tile = tiles_++;
    const std::vector<float> x = bottleneck(latent, frames);
    std::vector<float> stereo(frames * 1920 * 2);
    // a tile is as long as the kernel set's grid but for songs under 5.12 s
    if (npu_ && frames == acemusicnpu::Decoder::kFrames) {
        try {
            // STRIXFLOW_ACEMUSIC_FAIL=<n> (a test): the decoder's tile n fails there
            const char* fail = std::getenv("STRIXFLOW_ACEMUSIC_FAIL");
            if (fail && *fail && static_cast<size_t>(std::atoi(fail)) == tile) throw std::runtime_error("a failure the test asked for");
            npu_->run(x.data(), check, [&](size_t side, const std::vector<float>& re, const std::vector<float>& im) {
                inverse_stft(re, im, frames * 4, 2048, frames, side, stereo);
            });
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "StrixFlow: acemusic: the decoder failed on the NPU (%s); it runs on the CPU from here\n", e.what());
            npu_times_ = npu_->times();
            npu_.reset();
        }
        if (npu_) {
            if (!compares()) return stereo;
            // every tile on the CPU too, the song going on with the NPU's
            load_blocks();
            std::vector<float> cpu(stereo.size());
            decode_blocks(x, frames, check, cpu);
            const Agreement a(stereo, cpu);
            std::fprintf(stderr, "  acemusic decoder compare, tile %zu: samples to the CPU's cosine %.6f, %.1f dB, worst 0.2 s %.1f dB (at %.1f s of it)\n", tile, a.cosine, a.db,
                         a.worst_db, 0.2 * static_cast<double>(a.worst));
            return stereo;
        }
    }
    load_blocks();
    decode_blocks(x, frames, check, stereo);
    return stereo;
}

void SpectralDecoder::decode_blocks(const std::vector<float>& x, size_t frames, const std::function<void()>& check, std::vector<float>& stereo) {
    std::vector<float> y = block(blocks_[0], x, frames, 8);
    const size_t half = blocks_[0].cout / 2;
    for (size_t side = 0; side < 2; ++side) {
        size_t T = frames, W = 8;
        std::vector<float> s(T * W * half);
        for (size_t i = 0; i < T * W; ++i) std::memcpy(s.data() + i * half, y.data() + i * 2 * half + side * half, half * sizeof(float));
        for (int i = 1; i < 8; ++i) {
            if (check) check();
            s = block(blocks_[i], s, T, W);
            T *= static_cast<size_t>(blocks_[i].ts);
            W *= static_cast<size_t>(blocks_[i].fs);
        }
        // the output conv (7x7, padding 3) to real and imaginary parts [T][W]
        const size_t C = out_cin_, Wp = W + 6;
        std::vector<float> grid((T + 6) * Wp * C, 0.f);
        pool_.run(T, [&](size_t t) { std::memcpy(grid.data() + ((t + 3) * Wp + 3) * C, s.data() + t * W * C, W * C * sizeof(float)); });
        s = {};
        std::vector<float> re(T * W), im(T * W);
        pool_.run(T, [&](size_t t) {
            for (size_t f = 0; f < W; ++f) {
                float acc0 = out_b_[0], acc1 = out_b_[1];
                for (size_t dy = 0; dy < 7; ++dy)
                    for (size_t dx = 0; dx < 7; ++dx) {
                        const float* px = grid.data() + ((t + dy) * Wp + f + dx) * C;
                        const float* w0 = out_w_.data() + ((dy * 7 + dx) * 2) * C;
                        const float* w1 = w0 + C;
                        float s0 = 0.f, s1v = 0.f;
                        for (size_t c = 0; c < C; ++c) {
                            s0 += px[c] * w0[c];
                            s1v += px[c] * w1[c];
                        }
                        acc0 += s0;
                        acc1 += s1v;
                    }
                re[t * W + f] = acc0;
                im[t * W + f] = acc1;
            }
        });
        inverse_stft(re, im, T, W, frames, side, stereo);
    }
}

void SpectralDecoder::inverse_stft(const std::vector<float>& re, const std::vector<float>& im, size_t T, size_t W, size_t frames, size_t side,
                                   std::vector<float>& stereo) {
    // the inverse STFT (4096, hop 480, periodic Hann, centered): steps T frames of W + 1 bins (Nyquist zero)
    const size_t N = 4096, hop = 480, pad = N / 2, samples = frames * 1920, length = samples + hop / 2;
    std::vector<float> framed(T * N);
    pool_.run(T, [&](size_t t) {
        std::vector<std::complex<double>> buf(N);
        for (size_t k = 0; k < W; ++k) buf[k] = {re[t * W + k], k == 0 ? 0.0 : im[t * W + k]};
        buf[W] = 0;
        for (size_t k = 1; k < W; ++k) buf[N - k] = std::conj(buf[k]);
        fft(buf, 1);
        for (size_t n = 0; n < N; ++n) framed[t * N + n] = static_cast<float>(buf[n].real() / static_cast<double>(N));
    });
    const size_t padded = length + 2 * pad;
    std::vector<float> acc(padded, 0.f), wsum(padded, 0.f);
    for (size_t t = 0; t < T; ++t) {
        const size_t st = t * hop;
        for (size_t n = 0; n < N && st + n < padded; ++n) {
            acc[st + n] += framed[t * N + n] * window_[n];
            wsum[st + n] += window_[n] * window_[n];
        }
    }
    for (size_t i = 0; i < samples; ++i) {
        const float den = wsum[i + pad] > 1e-8f ? wsum[i + pad] : 1.0f;
        stereo[2 * i + side] = acc[i + pad] / den;
    }
}

// ---------------------------------------------------------------------------------------------------- the model

std::string number_text(double v) {
    char b[64];
    if (std::floor(v) == v && std::fabs(v) < 1e15) {
        std::snprintf(b, sizeof(b), "%lld", static_cast<long long>(v));
        return b;
    }
    std::snprintf(b, sizeof(b), "%1.15g", v);
    if (std::strtod(b, nullptr) != v) std::snprintf(b, sizeof(b), "%1.17g", v);
    return b;
}

// libyaml's scalar mapping of the plan's body: key: value lines, a plain value folded over its indented continuation
// lines (joined by one space), quotes taken off a quoted value
std::map<std::string, std::string> scalar_mapping(const std::string& body) {
    std::map<std::string, std::string> m;
    std::string key;
    const auto finish = [&] {
        if (key.empty()) return;
        std::string& v = m[key];
        if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) v = v.substr(1, v.size() - 2);
    };
    size_t at = 0;
    while (at < body.size()) {
        size_t e = body.find('\n', at);
        if (e == std::string::npos) e = body.size();
        const std::string line = body.substr(at, e - at);
        at = e + 1;
        if (blank(line)) continue;
        if (!key.empty() && (line[0] == ' ' || line[0] == '\t')) {
            std::string& v = m[key];
            v += (v.empty() ? "" : " ") + trim(line);
            continue;
        }
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        finish();
        key = trim(line.substr(0, colon));
        if (!key.empty()) m[key] = trim(line.substr(colon + 1));
    }
    finish();
    return m;
}

class AceMusic final : public Generator {
public:
    AceMusic(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer, Options options)
        : g_(std::move(gp)), options_(options), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json lm = json::parse(text_of(g, "lm/config.json"));
        const json dit = json::parse(text_of(g, "dit/config.json"));
        const json loop = json::parse(text_of(g, "lm/loop/config.json"));
        const json dec = json::parse(text_of(g, "decoder/config.json"));
        lmd_ = q35_of(lm.at("text_config"));
        textd_ = q35_of(dit.at("text_tower"));
        ditd_ = q35_of(dit.at("tower"));
        const auto& layout = loop.at("layout");
        if (layout.size() != 3 || loop.at("injection").get<std::string>() != "orthoinj")
            throw std::runtime_error("acemusic: the language model's loop is not the released prelude / core / coda");
        prelude_ = layout[0].get<int64_t>();
        core_ = layout[1].get<int64_t>();
        coda_ = layout[2].get<int64_t>();
        depth_ = loop.at("depth").get<int>();
        ortho_eps_ = loop.at("ortho_eps").get<float>();
        if (dec.at("latent_channels").get<int>() != 128 || dec.at("fft_size").get<int>() != 4096 || dec.at("hop_size").get<int>() != 480 ||
            dec.at("samples_per_latent").get<int>() != 1920)
            throw std::runtime_error("acemusic: an unsupported decoder configuration");
        tile_ = dec.at("chunk_frames").get<int64_t>();
        overlap_ = dec.at("chunk_overlap").get<int64_t>();
        lm_tok_ = make_tokenizer(text_of(g, "lm/tokenizer.json"));
        dit_tok_ = make_tokenizer(text_of(g, "dit/tokenizer/tokenizer.json"));
        const auto token = [&](const char* name) {
            const int32_t id = lm_tok_.id(name);
            if (id < 0) throw std::runtime_error(std::string("acemusic: the tokenizer has no ") + name);
            return id;
        };
        music_first_ = token("<|00000|>");
        music_last_ = token("<|32767|>");
        if (music_last_ - music_first_ + 1 != 32768) throw std::runtime_error("acemusic: the music tokens are not 32768 contiguous ids");
        think_end_ = token("</think>");
        eos_ = token("<|endoftext|>");
        im_end_ = token("<|im_end|>");
        language_ = std::make_unique<LyricLanguage>(g, json::parse(text_of(g, "lyric_language.json")));
        silence_ = g.floats("dit/silence_latents", 10000 * 128);
        // the DiT's products and the decoder's blocks for the NPU: packed into the cache beside the file at the first load, in low
        // memory mode too (a song does not wait for it)
        const auto pack = [&](const char* what, std::shared_ptr<const KernelStore>& kernels, acemusicnpu::Pack (*ensure)(const gguf::File&, const KernelStore&)) {
            acemusicnpu::Pack p;
            if (!kernels) return p;
            try {
                p = ensure(g, *kernels);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "StrixFlow: acemusic: the %s could not be packed for the NPU (%s); it runs on the CPU\n", what, e.what());
                kernels = nullptr;
            }
            return p;
        };
        dit_pack_ = pack("flow transformer", options_.dit_kernels, acemusicnpu::ensure_dit_pack);
        decoder_pack_ = pack("decoder", options_.kernels, acemusicnpu::ensure_pack);
        if (!options_.low_memory) load_all();
        info_.model = "ace_music";
        info_.sample_rate = 48000;
        info_.channels = 2;
        info_.max_seconds = kMaxSeconds;
        info_.default_seconds = kDefaultSeconds;
        info_.default_steps = kDefaultSteps;
        info_.max_steps = kMaxSteps;
        info_.default_guidance = 1.f;
        info_.tasks = 0;
        info_.sampling = 2;                                        // SF_SAMPLING_SCHEDULER: its step count
        if (timing())
            std::fprintf(stderr, "  timing ace_music: loaded in %.2f s\n", since(t0));
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const float seconds = check(r);
        return static_cast<size_t>(std::floor(seconds * 25)) * 1920 * 2;
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override;

private:
    float check(const Request& r) const {
        if (r.task != 0) throw std::invalid_argument("ACE Music V1 Flash makes songs from a caption and lyrics only (no source audio tasks)");
        if (blank(r.caption)) throw std::invalid_argument("ACE Music V1 Flash requires a caption");
        if (r.steps < 0 || r.steps > kMaxSteps) throw std::invalid_argument("ACE Music V1 Flash takes 1 to " + std::to_string(kMaxSteps) + " steps");
        const float seconds = r.seconds > 0.f ? r.seconds : kDefaultSeconds;
        if (!(seconds >= 0.08f) || seconds > kMaxSeconds) throw std::invalid_argument("ACE Music V1 Flash makes songs of 0.08 to 600 s");
        if (r.guidance > 0.f && r.guidance != 1.f) throw std::invalid_argument("ACE Music V1 Flash takes no guidance (its sampler runs without it)");
        return seconds;
    }

    void load_all() {
        const gguf::File& g = *g_;
        const auto t0 = Clock::now();
        if (!lm_) lm_ = std::make_unique<LanguageModel>(pool_, g, lmd_, prelude_, core_, coda_, ortho_eps_, !options_.low_memory);
        const auto t1 = Clock::now();
        if (!prompt_enc_) {
            prompt_enc_ = std::make_unique<Q35Stack>(load_q35(pool_, g, textd_, "dit/prompt_encoder.layers.", "dit/prompt_encoder.norm.weight", false));
            lyric_enc_ = std::make_unique<Q35Stack>(load_q35(pool_, g, textd_, "dit/lyrics_encoder.layers.", "dit/lyrics_encoder.norm.weight", false));
            prompt_emb_ = cpu_decoder::Embedding(g, "dit/prompt_encoder.embed_tokens.weight", textd_.D);
            lyric_emb_ = cpu_decoder::Embedding(g, "dit/lyrics_encoder.embed_tokens.weight", textd_.D);
        }
        if (!dit_) dit_ = std::make_unique<Denoiser>(pool_, g, ditd_, textd_, options_, dit_pack_);
        if (!decoder_) decoder_ = std::make_unique<SpectralDecoder>(pool_, g, options_, decoder_pack_);
        if (timing()) std::fprintf(stderr, "  timing ace_music: weights in %.2f s (language model %.2f s)\n", since(t0), std::chrono::duration<double>(t1 - t0).count());
    }

    void release_all() {
        lm_.reset();
        prompt_enc_.reset();
        lyric_enc_.reset();
        dit_.reset();
        decoder_.reset();
    }

    // session.cpp's sample_stage: plan (offset 0, all logits) or music (the music tokens, end of text and im_end)
    std::vector<int32_t> sample_stage(const std::string& prefix, bool music, uint64_t seed, int64_t maximum, const Progress& progress,
                                      const std::function<void(int32_t, bool)>& consume) {
        std::vector<int32_t> ids = lm_tok_.encode(prefix);
        if (static_cast<int64_t>(ids.size()) + maximum > kContext) throw std::invalid_argument("ACE Music V1 Flash: the prompt and song exceed its 24576-token context");
        const int32_t offset = music ? std::min({music_first_, eos_, im_end_}) : 0;
        const int32_t count = music ? std::max({music_last_, eos_, im_end_}) - offset + 1 : static_cast<int32_t>(lm_->vocab());
        std::vector<float> scores = lm_->prefill(ids, depth_, static_cast<size_t>(offset), static_cast<size_t>(count));
        static int calls = 0;
        dump("am_" + std::string(music ? "music" : "plan") + "_" + std::to_string(calls) + "_ids.i32", ids.data(), ids.size());
        dump("am_" + std::string(music ? "music" : "plan") + "_" + std::to_string(calls++) + "_logits0.f32", scores.data(), scores.size());
        std::vector<int32_t> generated;
        std::mt19937 rng(static_cast<uint32_t>(seed));
        const float penalty = music ? 1.2f : 1.0f;
        const size_t window = music ? 50 : 0;
        const auto report = [&](int64_t i) {
            if (progress && !(music ? progress("step", static_cast<int>(i), static_cast<int>(maximum)) : progress("text", 0, 0))) throw Cancelled();
        };
        for (int64_t i = 0; i < maximum; ++i) {
            if (i % 8 == 0) report(i);
            if (music)
                for (size_t id = 0; id < scores.size(); ++id) {
                    const int32_t original = static_cast<int32_t>(id) + offset;
                    if ((original < music_first_ || original > music_last_) && original != eos_ && original != im_end_)
                        scores[id] = -std::numeric_limits<float>::infinity();
                }
            for (size_t j = generated.size() > window ? generated.size() - window : 0; window && j < generated.size(); ++j) {
                float& v = scores[static_cast<size_t>(generated[j] - offset)];
                v = v < 0 ? v * penalty : v / penalty;
            }
            const int32_t selected = hf_sample(scores, 1.0f, music ? 100 : 30, music ? 0.95f : 0.9f, rng) + offset;
            generated.push_back(selected);
            const bool finished = selected == eos_ || selected == im_end_ || (!music && selected == think_end_) || i + 1 == maximum;
            if (consume) consume(selected, finished);
            if (finished) break;
            if (i + 1 < maximum) scores = lm_->step(selected, [&] { report(i); });
        }
        return generated;
    }

    std::shared_ptr<const gguf::File> g_;
    Options options_;
    Pool pool_;
    Info info_;
    Q35 lmd_, textd_, ditd_;
    int64_t prelude_ = 0, core_ = 0, coda_ = 0, tile_ = 128, overlap_ = 32;
    int depth_ = 2;
    float ortho_eps_ = 1e-6f;
    Tokenizer lm_tok_, dit_tok_;
    int32_t music_first_ = 0, music_last_ = 0, think_end_ = 0, eos_ = 0, im_end_ = 0;
    std::unique_ptr<LyricLanguage> language_;
    std::vector<float> silence_;
    std::unique_ptr<LanguageModel> lm_;
    std::unique_ptr<Q35Stack> prompt_enc_, lyric_enc_;
    cpu_decoder::Embedding prompt_emb_, lyric_emb_;
    acemusicnpu::Pack dit_pack_, decoder_pack_;
    std::unique_ptr<Denoiser> dit_;
    std::unique_ptr<SpectralDecoder> decoder_;
};

std::vector<float> AceMusic::generate(const Request& r, const Progress& progress) {
    const float duration = check(r);
    const auto t0 = Clock::now();
    if (progress && !progress("text", 0, 0)) throw Cancelled();
    // in low memory mode nothing stays loaded, however the song ends
    struct Release {
        AceMusic* model;
        ~Release() {
            if (model) model->release_all();
        }
    } release{options_.low_memory ? this : nullptr};
    load_all();
    const acemusicnpu::Decoder::Times before = decoder_->npu_times();
    const acemusicnpu::Dit::Times dit_before = dit_->npu_times();
    const uint64_t seed = r.seed & 0xFFFFFFFFull;
    std::string lyrics = r.lyrics;
    if (lyrics.empty()) lyrics = "[Instrumental]";
    const std::string user = "# Caption\n" + r.caption + "\n\n# Lyric\n" + lyrics + "\n";
    const std::string chat = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
                             "<|im_start|>user\n" + user + "\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n";
    // the plan, its duration the request's
    std::string plan;
    std::map<std::string, std::string> metadata;
    const std::string duration_text = number_text(duration);
    for (int attempt = 0; attempt < 5; ++attempt) {
        const std::vector<int32_t> tokens = sample_stage(chat + plan, false, seed, 1024, progress, {});
        plan += lm_tok_.decode(tokens);
        const size_t end = plan.find("</think>");
        if (end == std::string::npos) throw std::runtime_error("acemusic: the language model did not close its plan");
        plan.resize(end + 8);
        const std::regex duration_line(R"((^|\n)duration:[^\n]*)");
        std::smatch match;
        if (!std::regex_search(plan, match, duration_line) ||
            std::regex_replace(match.str(), std::regex(R"(^\s*duration:\s*)"), "") != duration_text) {
            size_t cut = match.empty() ? plan.find("</think>") : static_cast<size_t>(match.position());
            if (!match.empty() && plan[cut] == '\n') ++cut;
            plan = plan.substr(0, cut) + "duration: " + duration_text + "\n";
            continue;
        }
        std::string body = plan.substr(0, plan.size() - 8);
        if (body.rfind("<think>", 0) == 0) body.erase(0, 7);
        metadata = scalar_mapping(body);
        break;
    }
    if (metadata.empty()) throw std::runtime_error("acemusic: the language model did not make a plan of the song's duration");
    const auto field = [&](const std::string& key) -> std::string {
        const auto f = metadata.find(key);
        return f == metadata.end() || f->second.empty() || f->second == "unknown" ? "N/A" : f->second;
    };
    const double plan_s = since(t0);
    const std::string caption = field("caption") == "N/A" ? r.caption : field("caption");
    std::string language = blank(r.language) ? "auto" : r.language;
    if (language == "auto") language = field("language");
    language = language_->resolve(language, lyrics);
    const std::string prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n" + caption +
                               "\n\n# Metas\n- bpm: " + field("bpm") + "\n- timesignature: " + field("timesignature") + "\n- keyscale: " +
                               field("keyscale") + "\n- duration: " + std::to_string(static_cast<int64_t>(std::ceil(duration))) +
                               " seconds\n<|endoftext|>\n";
    const std::string lyric = "# Languages\n" + language + "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n";
    dump("am_plan.txt", plan.data(), plan.size());
    dump("am_prompt.txt", prompt.data(), prompt.size());
    dump("am_lyric.txt", lyric.data(), lyric.size());
    const std::string prefix = chat + plan + "\n\n";
    const auto maximum = static_cast<int64_t>(std::floor(duration * 25));
    // the text encoders
    const auto t1 = Clock::now();
    TextCondition text;
    {
        Q35Runner run(pool_);
        const auto encode = [&](const Q35Stack& s, const cpu_decoder::Embedding& emb, const std::string& t, size_t limit, std::vector<float>& out) {
            std::vector<int32_t> ids = dit_tok_.encode(t);
            if (ids.size() > limit) ids.resize(limit);
            if (ids.empty()) throw std::runtime_error("acemusic: an empty text condition");
            const size_t R = ids.size(), D = s.d.D;
            std::vector<float> x(R * D);
            for (size_t i = 0; i < R; ++i) emb.row(ids[i], x.data() + i * D);
            Pass p;
            p.R = R;
            p.causal = true;
            for (size_t l = 0; l < s.d.layers; ++l) run.layer(s, l, x.data(), p, nullptr);
            out.resize(R * D);
            run.final_norm(s, x.data(), 0, R, out.data());
            return R;
        };
        text.prompt_rows = encode(*prompt_enc_, prompt_emb_, prompt, 512, text.prompt);
        text.lyric_rows = encode(*lyric_enc_, lyric_emb_, lyric, 2048, text.lyrics);
    }
    dump("am_prompt_hidden.f32", text.prompt.data(), text.prompt.size());
    dump("am_lyric_hidden.f32", text.lyrics.data(), text.lyrics.size());
    const double text_s = since(t1);
    // the music tokens, rendered and decoded in windows as they come (session.cpp's consume)
    std::vector<int32_t> codes;
    std::vector<float> retained, pending, out;
    int64_t committed = 0;
    double lm_s = 0, dit_s = 0, dec_s = 0;
    int windows = 0, tiles = 0;
    auto tl = Clock::now();
    const int64_t steps = r.steps > 0 ? r.steps : kDefaultSteps;
    // "decode" progress: the DiT's evaluations and the decoder's tiles, against their count for the most frames
    const int64_t est_windows = maximum <= 768 ? 1 : 1 + (maximum - 768 + 511) / 512;
    const int est_units = static_cast<int>(est_windows * (steps + 1) + (maximum + 95) / 96 + est_windows);
    int units = 0;
    const auto unit = [&] {
        if (progress && !progress("decode", std::min(units, est_units - 1), est_units)) throw Cancelled();
        ++units;
    };
    const auto consume = [&](int32_t id, bool final) {
        if (id >= music_first_ && id <= music_last_) codes.push_back(id - music_first_);
        if (final && codes.size() < 2) throw std::runtime_error("acemusic: the language model made fewer than two music frames");
        const auto previous = static_cast<int64_t>(retained.size() / 128);
        const auto overlap = std::min<int64_t>(previous, 256);
        const auto start = previous - overlap;
        if (!final && static_cast<int64_t>(codes.size()) < start + 768) return;
        if (static_cast<int64_t>(codes.size()) == previous) {
            if (final) {
                out.insert(out.end(), pending.begin(), pending.end());
                pending.clear();
            }
            return;
        }
        lm_s += since(tl);
        const auto end = std::min<int64_t>(static_cast<int64_t>(codes.size()), start + 768);
        Window w;
        w.tokens.assign(codes.begin() + start, codes.begin() + end);
        w.reference.assign(retained.begin() + start * 128, retained.end());
        w.redo = std::min<int64_t>(overlap, 16);
        w.seed = seed;
        w.steps = static_cast<int>(steps);
        const auto td = Clock::now();
        const int wi = windows++;
        std::vector<float> latent;
        if (const char* given = std::getenv("STRIXFLOW_ACEMUSIC_LATENTS"); given && *given) {
            // a test hook: another run's window latents (am_w<k>_latent.f32) instead of the DiT's
            FILE* f = std::fopen((std::string(given) + "/am_w" + std::to_string(wi) + "_latent.f32").c_str(), "rb");
            latent.resize(static_cast<size_t>(end - start) * 128);
            if (!f || std::fread(latent.data(), 4, latent.size(), f) != latent.size()) throw std::runtime_error("acemusic: cannot read the given latents");
            std::fclose(f);
        } else {
            latent = render(*dit_, text, silence_, w, [&](int, int) { unit(); }, wi);
        }
        dit_s += since(td);
        const auto tdec = Clock::now();
        const auto stable_end = final ? end : end - 256;
        const auto stable_samples = static_cast<size_t>((stable_end * 1920 - committed) * 2);
        const auto fade = pending.size() / 2;
        size_t offset = 0;
        std::vector<float> next_pending;
        // the decoder's tiles (decoder.cpp decode) from the committed sample on
        const auto total = static_cast<int64_t>(latent.size() / 128);
        const int64_t spl = 1920;
        int64_t position = committed - start * spl;
        if (position < total * spl) {
            const auto last = std::max<int64_t>(0, total - tile_);
            const auto stride = tile_ - overlap_;
            for (int64_t s = 0;; s = std::min(last, s + stride)) {
                const auto e = std::min(total, s + tile_);
                const auto stable = s == last ? e : e - overlap_ / 2;
                if (stable * spl > position) {
                    unit();
                    const std::vector<float> pcm_all = decoder_->decode_chunk(latent.data() + s * 128, static_cast<size_t>(e - s), [&] {
                        if (progress && !progress("decode", std::min(units - 1, est_units - 1), est_units)) throw Cancelled();
                    });
                    dump("am_tile" + std::to_string(tiles++) + "_pcm.f32", pcm_all.data(), pcm_all.size());
                    std::vector<float> pcm(pcm_all.begin() + 2 * (position - s * spl), pcm_all.begin() + 2 * (stable - s) * spl);
                    position = stable * spl;
                    // the session's publish: cross-fade into the pending tail, keep the stable part
                    for (size_t i = 0; i < pcm.size() / 2 && offset / 2 + i < fade; ++i) {
                        const auto frame = offset / 2 + i;
                        const auto weight = fade == 1 ? 0.0F : static_cast<float>(frame) / static_cast<float>(fade - 1);
                        for (size_t c = 0; c < 2; ++c) pcm[2 * i + c] = (1 - weight) * pending[2 * frame + c] + weight * pcm[2 * i + c];
                    }
                    const auto n = std::min(pcm.size(), offset < stable_samples ? stable_samples - offset : size_t{0});
                    out.insert(out.end(), pcm.begin(), pcm.begin() + static_cast<std::ptrdiff_t>(n));
                    next_pending.insert(next_pending.end(), pcm.begin() + static_cast<std::ptrdiff_t>(n), pcm.end());
                    offset += pcm.size();
                }
                if (s == last) break;
            }
        }
        pending = std::move(next_pending);
        committed = stable_end * spl;
        retained.resize(static_cast<size_t>(start * 128));
        retained.insert(retained.end(), latent.begin(), latent.end());
        dec_s += since(tdec);
        tl = Clock::now();
    };
    if (const char* forced = std::getenv("STRIXFLOW_ACEMUSIC_TOKENS"); forced && *forced) {
        // a test hook: these music tokens (another run's ids, int32) instead of the language model's
        std::vector<int32_t> ids;
        if (FILE* f = std::fopen(forced, "rb")) {
            int32_t v;
            while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v);
            std::fclose(f);
        }
        if (ids.empty()) throw std::runtime_error("acemusic: cannot read the given tokens");
        for (size_t i = 0; i < ids.size(); ++i) consume(ids[i], i + 1 == ids.size() || static_cast<int64_t>(i + 1) == maximum);
    } else {
        sample_stage(prefix, true, seed + 1, maximum, progress, consume);
    }
    dump("am_codes.i32", codes.data(), codes.size());
    const std::string npu_steps = lm_ ? lm_->npu_steps() : std::string();
    if (timing()) {
        std::fprintf(stderr, "  timing ace_music: %zu frames (%.1f s): plan %.2f s, text %.2f s, music tokens %.2f s (%.1f ms a token), DiT %.2f s (%d windows), decoder %.2f s\n",
                     codes.size(), codes.size() / 25.0, plan_s, text_s, lm_s, 1000.0 * lm_s / std::max<size_t>(1, codes.size()), dit_s, windows, dec_s);
        if (!npu_steps.empty()) std::fprintf(stderr, "  timing ace_music: %s\n", npu_steps.c_str());
        const acemusicnpu::Dit::Times dit = dit_->npu_times();
        if (dit.evaluations > dit_before.evaluations)
            std::fprintf(stderr, "  timing ace_music: the DiT's %zu evaluations with the NPU: its products %.2f s (%.2f s of waits for the NPU beside them), the rows to and from it %.2f s, "
                                 "the token mixers on the CPU %.2f s, the residual stream and its norms %.2f s\n",
                         dit.evaluations - dit_before.evaluations, dit.npu - dit_before.npu, dit.waits - dit_before.waits, dit.copies - dit_before.copies, dit.mixers - dit_before.mixers,
                         dit.residual - dit_before.residual);
        const acemusicnpu::Decoder::Times npu = decoder_->npu_times();
        if (npu.tiles > before.tiles)
            std::fprintf(stderr, "  timing ace_music: the decoder's %zu tiles on the NPU: its blocks %.2f s, the rows to and from it %.2f s, the output convolution on the CPU %.2f s\n",
                         npu.tiles - before.tiles, npu.npu - before.npu, npu.copies - before.copies, npu.convolution - before.convolution);
    }
    return out;
}

}  // namespace

bool is_acemusic(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"lm/config.json", "dit/config.json", "lm/loop/config.json", "decoder/config.json", "lm/tokenizer.json",
                          "dit/tokenizer/tokenizer.json", "lyric_language.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    for (const char* t : {"lm/model.language_model.embed_tokens.weight", "dit/model.flow_head.weight", "decoder/output.weight", "loop/projection.weight"})
        if (!g.has_tensor(t)) return no(std::string("it has no ") + t);
    return true;
}

std::unique_ptr<Generator> make_acemusic(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, Options options) {
    return std::make_unique<AceMusic>(std::move(g), make_tokenizer, options);
}

}  // namespace open_diffusion::music

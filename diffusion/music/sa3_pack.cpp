// Stable Audio 3 from audio.cpp's GGUF file: the family check and the packed cache. See sa3_pack.hpp.
#include "sa3_pack.hpp"

#include "bounds.hpp"
#include "full_speed.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "npu_cache.hpp"
#include "schedule.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>


namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::sa3 {

namespace {

constexpr const char* kPackFormat = "strixflow-sa3-pack-v1";
constexpr const char* kTokenizer = "t5gemma-b-b-ul2/tokenizer.json";
constexpr const char* kW = "model_weights/";

// ---- the planner's weights (stableaudio_pipeline.py dit_weight_specs)

struct Shape {
    size_t H, L, heads, Q, mlp, mlp_ld, zn_ld, lat_ld = 512, v_ld = 1024, mem = 64;
    bool diff = false;        // Medium's differential attention (stableaudio_pipeline.py DIFF)
    size_t x_ld = 0;          // the GEMMs' H-wide outputs in rows of X_LD (dit_gemm's N % 1024: Medium's 1536 in 2048)
};

// slot (0..127) of a q / k head -> the model's dim, -1 a zero slot (QK_SLOT)
int qk_slot(size_t s) {
    if (s < 16) return static_cast<int>(s);
    if (s >= 64 && s < 80) return static_cast<int>(s - 64 + 16);
    if (s >= 16 && s < 48) return static_cast<int>(s - 16 + 32);
    return -1;
}

class Builder {
public:
    Builder(const gguf::File& g, const Shape& s) : g_(g), s_(s) {}

    std::vector<float> get(const std::string& name) const { return g_.floats(kW + name); }

    // w [rows, K] (outputs x inputs) -> out[K][col0 + h 128 + slot] (each head's 64 outputs in its slot)
    void head_cols(const std::vector<float>& w, size_t row0, size_t K, bool qk, std::vector<float>& out, size_t N,
                   size_t col0) const {
        for (size_t h = 0; h < s_.heads; ++h)
            for (size_t sl = 0; sl < 128; ++sl) {
                const int d = qk ? qk_slot(sl) : (sl < 64 ? static_cast<int>(sl) : -1);
                if (d < 0) continue;
                const float* src = w.data() + (row0 + h * 64 + static_cast<size_t>(d)) * K;
                for (size_t k = 0; k < K; ++k) out[k * N + col0 + h * 128 + sl] = src[k];
            }
    }

    // to_out [H, H] -> [Q, H]: head h's 64 inputs at rows h 128 .. + 64; Medium's [2 Q, H]: [W; -W] over [o | o']
    // (rows x_ld wide, zero past H)
    std::vector<float> head_rows(const std::vector<float>& w) const {
        const size_t H = s_.H, N = s_.x_ld, parts = s_.diff ? 2 : 1;
        std::vector<float> out(parts * s_.Q * N, 0.f);
        for (size_t part = 0; part < parts; ++part) {
            const float sign = part ? -1.f : 1.f;
            for (size_t h = 0; h < s_.heads; ++h)
                for (size_t d = 0; d < 64; ++d)
                    for (size_t o = 0; o < H; ++o) out[(part * s_.Q + h * 128 + d) * N + o] = sign * w[o * H + h * 64 + d];
        }
        return out;
    }

    // name -> (K, N, the weight [K, N])
    std::vector<float> build(const std::string& name, size_t& K, size_t& N) const {
        const size_t H = s_.H;
        const std::string p = "model.model.";
        if (name == "x_emb") {
            K = s_.lat_ld;
            N = s_.x_ld;
            const std::vector<float> pre = get(p + "preprocess_conv.weight"), in = get(p + "transformer.project_in.weight");
            const std::vector<float> mem = get(p + "transformer.memory_tokens");
            if (pre.size() != 256 * 256 || in.size() != H * 256 || mem.size() != s_.mem * H)
                throw std::runtime_error("sa3: the GGUF's project_in, preprocess_conv or memory tokens are not the model's");
            std::vector<float> out(K * N, 0.f);
            // (W_in (I + W_pre))^T, in double
            for (size_t o = 0; o < H; ++o)
                for (size_t c = 0; c < 256; ++c) {
                    double sum = in[o * 256 + c];
                    for (size_t k = 0; k < 256; ++k) sum += static_cast<double>(in[o * 256 + k]) * pre[k * 256 + c];
                    out[c * N + o] = static_cast<float>(sum);
                }
            for (size_t i = 0; i < s_.mem; ++i)
                for (size_t o = 0; o < H; ++o) out[(256 + i) * N + o] = mem[i * H + o];
            return out;
        }
        if (name == "final") {
            K = H;
            N = s_.v_ld;
            const std::vector<float> post = get(p + "postprocess_conv.weight"), wo = get(p + "transformer.project_out.weight");
            if (post.size() != 256 * 256 || wo.size() != 256 * H)
                throw std::runtime_error("sa3: the GGUF's project_out or postprocess_conv are not the model's");
            std::vector<float> out(K * N, 0.f);
            // ((I + W_post) W_out)^T
            for (size_t c = 0; c < 256; ++c)
                for (size_t k = 0; k < H; ++k) {
                    double sum = wo[c * H + k];
                    for (size_t j = 0; j < 256; ++j) sum += static_cast<double>(post[c * 256 + j]) * wo[j * H + k];
                    out[k * N + c] = static_cast<float>(sum);
                }
            return out;
        }
        // l<j>.<part>
        const size_t dot = name.find('.');
        const std::string q = p + "transformer.layers." + name.substr(1, dot - 1) + ".", part = name.substr(dot + 1);
        // Medium (differential attention): to_qkv chunk(5) q k v q' k' -> [q | k | v | q' | k'], to_q q q' -> [q | q'],
        // to_kv k k' v -> [k | k' | v]
        const size_t d = s_.diff ? 1 : 0;
        if (part == "qkv") {
            K = H;
            N = (3 + 2 * d) * s_.Q;
            const std::vector<float> w = get(q + "self_attn.to_qkv.weight");
            if (w.size() != (3 + 2 * d) * H * H) throw std::runtime_error("sa3: " + q + "self_attn.to_qkv is not the model's");
            std::vector<float> out(K * N, 0.f);
            head_cols(w, 0, H, true, out, N, 0);
            head_cols(w, H, H, true, out, N, s_.Q);
            head_cols(w, 2 * H, H, false, out, N, 2 * s_.Q);
            if (d) {
                head_cols(w, 3 * H, H, true, out, N, 3 * s_.Q);
                head_cols(w, 4 * H, H, true, out, N, 4 * s_.Q);
            }
            return out;
        }
        if (part == "o" || part == "oc") {
            K = (1 + d) * s_.Q;
            N = s_.x_ld;
            const std::vector<float> w = get(q + (part == "o" ? "self_attn.to_out.weight" : "cross_attn.to_out.weight"));
            if (w.size() != H * H) throw std::runtime_error("sa3: " + q + " to_out is not the model's");
            return head_rows(w);
        }
        if (part == "qc") {
            K = H;
            N = (1 + d) * s_.Q;
            const std::vector<float> w = get(q + "cross_attn.to_q.weight");
            if (w.size() != (1 + d) * H * H) throw std::runtime_error("sa3: " + q + "cross_attn.to_q is not the model's");
            std::vector<float> out(K * N, 0.f);
            for (size_t i = 0; i <= d; ++i) head_cols(w, i * H, H, false, out, N, i * s_.Q);
            return out;
        }
        if (part == "kvc") {
            K = H;
            N = (2 + d) * s_.Q;
            const std::vector<float> w = get(q + "cross_attn.to_kv.weight");
            if (w.size() != (2 + d) * H * H) throw std::runtime_error("sa3: " + q + "cross_attn.to_kv is not the model's");
            std::vector<float> out(K * N, 0.f);
            for (size_t i = 0; i < 2 + d; ++i) head_cols(w, i * H, H, false, out, N, i * s_.Q);
            return out;
        }
        if (part == "ffin") {
            K = s_.zn_ld;
            N = 2 * s_.mlp_ld;
            const std::vector<float> w = get(q + "ff.ff.0.proj.weight"), b = get(q + "ff.ff.0.proj.bias");
            const size_t M = s_.mlp;
            if (w.size() != 2 * M * H || b.size() != 2 * M) throw std::runtime_error("sa3: " + q + "ff.ff.0 is not the model's");
            // gate | up, each mlp_ld wide (the ones pair at M), interleaved 64 gate | 64 up per 128 columns
            const auto col = [&](bool up, size_t m) { return (m / 64) * 128 + (up ? 64 : 0) + m % 64; };
            std::vector<float> out(K * N, 0.f);
            for (size_t m = 0; m < M; ++m) {
                const size_t cu = col(true, m), cg = col(false, m);
                for (size_t k = 0; k < H; ++k) {
                    out[k * N + cu] = w[m * H + k];                       // the GLU's x half: up
                    out[k * N + cg] = w[(M + m) * H + k];                 // its gate half
                }
                out[H * N + cu] = b[m];
                out[H * N + cg] = b[M + m];
            }
            out[H * N + col(false, M)] = 64.f;                            // the ones pair: silu(64) / 64 = 1
            out[H * N + col(true, M)] = 1.f / 64.f;
            return out;
        }
        if (part == "ffout") {
            K = s_.mlp_ld;
            N = s_.x_ld;
            const std::vector<float> w = get(q + "ff.ff.2.weight"), b = get(q + "ff.ff.2.bias");
            const size_t M = s_.mlp;
            if (w.size() != H * M || b.size() != H) throw std::runtime_error("sa3: " + q + "ff.ff.2 is not the model's");
            std::vector<float> out(K * N, 0.f);
            for (size_t m = 0; m < M; ++m)
                for (size_t o = 0; o < H; ++o) out[m * N + o] = w[o * M + m];
            for (size_t o = 0; o < H; ++o) out[M * N + o] = b[o];
            return out;
        }
        throw std::runtime_error("sa3: the bundle names a weight the packer does not know: " + name);
    }

private:
    const gguf::File& g_;
    Shape s_;
};

Shape shape_of(const json& bundle) {
    const json& gg = bundle.at("gguf");
    Shape s;
    s.H = gg.at("hidden").get<size_t>();
    s.L = gg.at("depth").get<size_t>();
    s.heads = gg.at("heads").get<size_t>();
    s.Q = s.heads * 128;
    s.mlp = 4 * s.H;
    s.mlp_ld = s.mlp + 512;
    s.zn_ld = s.H + 512;
    s.diff = gg.value("differential", false);
    s.x_ld = (s.H + 1023) / 1024 * 1024;
    return s;
}

// The fp32 of a bf16 bit pattern written as two bf16 slots (a float's bits, low half first)
void put_f32(std::vector<uint16_t>& v, size_t at, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    v[at] = static_cast<uint16_t>(u & 0xFFFF);
    v[at + 1] = static_cast<uint16_t>(u >> 16);
}

// PARAMS (stableaudio_pipeline.fill_params) as bf16 bits
std::vector<uint16_t> fill_params(const gguf::File& g, const json& bundle, const Shape& s) {
    const size_t el = s.H, total = bundle.at("params_bytes").get<size_t>();
    std::vector<uint16_t> out(total / 2, 0);
    const json& table = bundle.at("params");
    const auto run = [&](const std::string& name, const std::vector<uint16_t>& vec) {
        const size_t off = table.at(name).at(0).get<size_t>() / 2, nb = table.at(name).at(1).get<size_t>() / 2;
        if (vec.size() + 2 * el != nb || off + nb > out.size()) throw std::runtime_error("sa3: PARAMS' run " + name + " does not fit");
        std::copy(vec.begin(), vec.end(), out.begin() + static_cast<std::ptrdiff_t>(off + el));   // [slack | vec | slack]
    };
    std::vector<uint16_t> one(el, 0);
    put_f32(one, 0, 1.f);
    run("one", one);
    // the RoPE tables: BIT[k] = cos[64], sin[64] of 2^k f_i, f_i the checkpoint's for pairs i < 16, 0 after
    const std::vector<float> inv = g.floats(std::string(kW) + "model.model.transformer.rotary_pos_emb.inv_freq", 16);
    std::vector<float> tab(13 * 128);
    for (int k = 0; k < 13; ++k)
        for (int i = 0; i < 64; ++i) {
            const double f = i < 16 ? static_cast<double>(inv[static_cast<size_t>(i)]) : 0.0;
            tab[static_cast<size_t>(k) * 128 + i] = static_cast<float>(std::cos(std::ldexp(1.0, k) * f));
            tab[static_cast<size_t>(k) * 128 + 64 + i] = static_cast<float>(std::sin(std::ldexp(1.0, k) * f));
        }
    const auto qk_block = [&](const std::vector<float>& wq, const std::vector<float>& wk, size_t elems) {
        std::vector<uint16_t> v(4 * el, 0);
        for (size_t i = 0; i < 128; ++i) {
            v[i] = schedule::bf16_bits(wq[i]);
            v[128 + i] = schedule::bf16_bits(wk[i]);
        }
        std::memcpy(v.data() + 256, tab.data(), tab.size() * 4);
        v.resize(elems * el);
        return v;
    };
    const float r2 = static_cast<float>(1.0 / std::sqrt(2.0));
    // the qk run's elements: the RoPE tables end at 3584 bf16 slots (Small 4 elements of 1024, Medium 3 of 1536)
    const size_t qk_elems = table.at("qk_l0").at(1).get<size_t>() / 2 / el - 2;
    if (qk_elems * el < 3584 || qk_elems > 4) throw std::runtime_error("sa3: PARAMS' qk run does not hold the RoPE tables");
    const auto slot_weight = [](const std::vector<float>& w) {
        std::vector<float> out(128, 0.f);
        for (size_t sl = 0; sl < 128; ++sl)
            if (qk_slot(sl) >= 0) out[sl] = w[static_cast<size_t>(qk_slot(sl))];
        return out;
    };
    for (size_t j = 0; j < s.L; ++j) {
        const std::string p = std::string(kW) + "model.model.transformer.layers." + std::to_string(j) + ".";
        const std::vector<float> wq = slot_weight(g.floats(p + "self_attn.q_norm.gamma", 64));
        std::vector<float> wk = slot_weight(g.floats(p + "self_attn.k_norm.gamma", 64));
        for (float& f : wk) f *= r2;
        run("qk_l" + std::to_string(j), qk_block(wq, wk, qk_elems));
        std::vector<float> cq(128, 0.f), ck(128, 0.f);
        const std::vector<float> q = g.floats(p + "cross_attn.q_norm.gamma", 64), k = g.floats(p + "cross_attn.k_norm.gamma", 64);
        for (size_t i = 0; i < 64; ++i) {
            cq[i] = q[i];
            ck[i] = k[i] * r2;
        }
        run("qc_l" + std::to_string(j), qk_block(cq, cq, 1));
        run("kc_l" + std::to_string(j), qk_block(ck, ck, 1));
    }
    return out;
}

void pack_into(const gguf::File& g, const json& bundle, const fs::path& dir) {
    const Shape s = shape_of(bundle);
    // transformer.bin: every weight at its table's offset, on threads
    {
        const size_t total = bundle.at("weights_bytes").get<size_t>();
        std::vector<uint8_t> file(total, 0);
        std::vector<std::pair<std::string, json>> list;
        for (const auto& [name, e] : bundle.at("weights").items()) list.emplace_back(name, e);
        const Builder b(g, s);
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::string error;
        std::mutex error_mutex;
        const auto work = [&] {
            full_speed();
            for (size_t i = next++; i < list.size() && !failed; i = next++) {
                try {
                    const std::string name = list[i].first.substr(2);       // "w:<name>"
                    size_t K = 0, N = 0;
                    const std::vector<float> w = b.build(name, K, N);
                    const size_t off = list[i].second.at("offset").get<size_t>(), nb = list[i].second.at("bytes").get<size_t>();
                    if (K * N * 9 / 8 != nb || !in_range(off, nb, total))
                        throw std::runtime_error("sa3: the bundle's table of " + name + " is not its packing's");
                    npu_cache::pack_b(w.data(), K, N, file.data() + off);
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!failed) error = e.what();
                    failed = true;
                }
            }
        };
        std::vector<std::thread> threads;
        const size_t n = std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()));
        for (size_t t = 0; t < n; ++t) threads.emplace_back(work);
        for (auto& t : threads) t.join();
        if (failed) throw std::runtime_error(error);
        npu_cache::write_all(dir / "transformer.bin.part", file.data(), file.size());
    }
    // transformer_host.bin: fp32 at the table's offsets (the per-request global vector zero)
    {
        std::vector<char> host(bundle.at("host_bytes").get<size_t>(), 0);
        for (auto& [name, e] : bundle.at("host").items()) {
            if (name == bundle.at("text").at("global").get<std::string>()) continue;
            const uint64_t n = checked_elements(e.at("shape"), "sa3 host tensor " + name);
            const std::vector<float> v = g.floats(kW + name, n);
            const size_t off = e.at("offset").get<size_t>();
            if (!in_range(off, n * 4, host.size())) throw std::runtime_error("sa3: host tensor " + name + " does not fit");
            std::memcpy(host.data() + off, v.data(), n * 4);
        }
        npu_cache::write_all(dir / "transformer_host.bin.part", host.data(), host.size());
    }
    {
        const std::vector<uint16_t> p = fill_params(g, bundle, s);
        npu_cache::write_all(dir / "params.bin.part", p.data(), p.size() * 2);
    }
    {
        const std::vector<char> tok = g.file(kTokenizer);
        npu_cache::write_all(dir / "tokenizer.json.part", tok.data(), tok.size());
    }
}

}  // namespace

std::string family_of(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& reason) {
        if (why) *why = reason;
        return std::string();
    };
    if (g.string_or("general.architecture", "") != "audiocpp" || g.string_or("audiocpp.model_spec.family", "") != "stable_audio")
        return no("it is not an audio.cpp Stable Audio file");
    if (!g.has_file("model_config.json")) return no("it has no model_config.json");
    const std::vector<char> text = g.file("model_config.json");
    const json c = json::parse(text.begin(), text.end(), nullptr, false);
    if (!c.is_object()) return no("its model_config.json does not parse");
    try {
        const json& m = c.at("model");
        const json& d = m.at("diffusion").at("config");
        const json& pre = m.at("pretransform").at("config");
        const bool differential = d.contains("attn_kwargs") && d.at("attn_kwargs").value("differential", false);
        const bool common = c.at("sample_rate").get<int>() == 44100 && c.at("audio_channels").get<int>() == 2 &&
                            d.at("io_channels").get<int>() == 256 && d.at("cond_token_dim").get<int>() == 768 &&
                            d.at("global_cond_dim").get<int>() == 768 && d.value("local_add_cond_dim", 0) == 257 &&
                            d.value("num_memory_tokens", 0) == 64 && pre.at("downsampling_ratio").get<int>() == 4096 &&
                            pre.at("latent_dim").get<int>() == 256 && m.at("conditioning").at("cond_dim").get<int>() == 768 &&
                            d.at("ff_kwargs").value("mult", 4.0) == 4.0 && g.has_file(kTokenizer);
        if (!common) return no("its shape is not Stable Audio 3's");
        const int H = d.at("embed_dim").get<int>(), L = d.at("depth").get<int>(), heads = d.at("num_heads").get<int>();
        const json& enc = pre.at("encoder").at("config");
        const json& dec = pre.at("decoder").at("config");
        const bool same = enc.at("channels").get<int>() == 128 && dec.at("channels").get<int>() == 128 &&
                          enc.at("c_mults") == json::array({6}) && enc.at("strides") == json::array({16}) &&
                          enc.at("transformer_depths") == json::array({6}) && dec.at("transformer_depths") == json::array({6}) &&
                          enc.value("dim_heads", 64) == 64 && enc.value("chunk_size", 32) == 32 &&
                          enc.value("differential", true) && enc.value("dyt", true) && dec.value("dyt", true) &&
                          dec.value("conv_mapping", false) && !enc.value("conv_mapping", false) &&
                          pre.at("pretransform").at("config").at("patch_size").get<int>() == 256;
        if (H == 1024 && L == 20 && heads == 16 && !differential && same) return "StableAudio-3-Small-NPU2";
        // Medium's autoencoder: 256 channels (1536 wide), 12 blocks a side over the whole chunk with a sliding window of
        // one latent's group each way (no chunks of 32), the decoder's last 7 blocks with a sine MLP gate, kernel 1
        // mappings (sa3_vae.hpp)
        const json win = json::array({1, 1});
        const bool medium_vae = enc.at("channels").get<int>() == 256 && dec.at("channels").get<int>() == 256 &&
                                enc.at("c_mults") == json::array({6}) && enc.at("strides") == json::array({16}) &&
                                dec.at("c_mults") == json::array({6}) && dec.at("strides") == json::array({16}) &&
                                enc.at("transformer_depths") == json::array({12}) &&
                                dec.at("transformer_depths") == json::array({12}) &&
                                enc.value("dim_heads", 64) == 64 && dec.value("dim_heads", 64) == 64 &&
                                enc.value("sliding_window", json()) == win && dec.value("sliding_window", json()) == win &&
                                enc.value("differential", true) && dec.value("differential", true) &&
                                enc.value("dyt", true) && dec.value("dyt", true) &&
                                !enc.value("conv_mapping", false) && !dec.value("conv_mapping", false) &&
                                dec.value("sinusoidal_blocks", json::array({0})) == json::array({8}) &&
                                pre.at("pretransform").at("config").at("patch_size").get<int>() == 256;
        if (H == 1536 && L == 24 && heads == 24 && differential && medium_vae) return "StableAudio-3-Medium-NPU2";
        if (H == 1536 && L == 24 && heads == 24 && differential)
            return no("Stable Audio 3 Medium's autoencoder is not the one this library runs");
        return no("its transformer (" + std::to_string(H) + " wide, " + std::to_string(L) + " blocks) has no kernel set");
    } catch (const std::exception& e) {
        return no(std::string("its model_config.json is not Stable Audio 3's: ") + e.what());
    }
}

bool is_model(const fs::path& path, fs::path* file, std::string* why) {
    std::error_code ec;
    fs::path f = path;
    if (fs::is_directory(path, ec)) {
        // a folder of exactly one GGUF (and no bundle of its own)
        if (fs::exists(path / ModelFiles::kConfigFile, ec) || fs::exists(path / "bundle.json", ec)) return false;
        int n = 0;
        for (const auto& e : fs::directory_iterator(path, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".gguf") {
                f = e.path();
                ++n;
            }
        }
        if (n != 1) {
            if (why) *why = n == 0 ? "the folder has no GGUF file" : "the folder has more than one GGUF file";
            return false;
        }
    } else if (!fs::is_regular_file(path, ec)) {
        return false;
    }
    char magic[4] = {};
    {
        std::ifstream s(f, std::ios::binary);
        s.read(magic, 4);
        if (!s || std::memcmp(magic, "GGUF", 4) != 0) return false;
    }
    const gguf::File g(f, true);
    if (family_of(g, why).empty()) return false;
    if (file) *file = f;
    return true;
}

fs::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const json& bundle) {
    const std::map<std::string, uint64_t> files = {
        {"transformer.bin", bundle.at("weights_bytes").get<uint64_t>()},
        {"transformer_host.bin", bundle.at("host_bytes").get<uint64_t>()},
        {"params.bin", bundle.at("params_bytes").get<uint64_t>()}};
    const json key = npu_cache::key_of(*g, kPackFormat, bundle.at("family").get<std::string>(),
                                       bundle.at("layout").get<std::string>(), files);
    return npu_cache::ensure(*g, key, [&](const fs::path& dir) { pack_into(*g, bundle, dir); }, {"tokenizer.json"});
}

}  // namespace open_diffusion::sa3

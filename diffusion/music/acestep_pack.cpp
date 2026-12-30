// ACE-Step 1.5 from audio.cpp's GGUF file: the family check and the packed cache. See acestep_pack.hpp.
#include "acestep_pack.hpp"

#include "acestep.hpp"
#include "bounds.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "npu_cache.hpp"
#include "schedule.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::acestep_pack {

namespace {

constexpr const char* kPackFormat = "strixflow-acestep-pack-v1";

// The model's float32 inv_freq (make_test.py ACESTEP_INV_FREQ_BITS): get_1d_rotary_pos_embed's, bit for bit.
constexpr uint32_t kInvFreqBits[64] = {
    0x3f800000, 0x3f4e4bad, 0x3f263de0, 0x3f05f6ef, 0x3ed7e89b, 0x3eadfcff, 0x3e8c3504, 0x3e61f835,
    0x3e361887, 0x3e12bd91, 0x3dec7fd6, 0x3dbe94c6, 0x3d99940d, 0x3d778513, 0x3d47763f, 0x3d20bc1d,
    0x3d0186e3, 0x3cd0c1a8, 0x3ca8398b, 0x3c879008, 0x3c5a7bf2, 0x3c301052, 0x3c0de12d, 0x3be4aa46,
    0x3bb8449c, 0x3b947dae, 0x3b6f520e, 0x3b40dac5, 0x3b1b690d, 0x3afa78f0, 0x3ac9d75c, 0x3aa2a6f7,
    0x3a83126f, 0x3a533f28, 0x3a2a3b44, 0x3a092e02, 0x39dd1725, 0x39b229fb, 0x398f9272, 0x39676492,
    0x393a7753, 0x39164324, 0x38f22ce2, 0x38c327b5, 0x389d43a4, 0x387d75d4, 0x384c3fbe, 0x382497ab,
    0x3804a2b2, 0x37d5c441, 0x37ac431d, 0x378ad0ed, 0x375fba4f, 0x37344a0e, 0x371148e3, 0x36ea2732,
    0x36bcb0c1, 0x36980e02, 0x36751070, 0x36457bab, 0x361f23e4, 0x36003dec, 0x35ceaf79, 0x35a68e4c,
};

// A file written at offsets from several threads: each part in one locked write.
class OffsetFile {
public:
    OffsetFile(const fs::path& path, uint64_t size) : path_(path) {
        f_.open(path, std::ios::binary | std::ios::trunc | std::ios::out);
        if (!f_) throw std::runtime_error("cannot write " + path_utf8(path));
        if (size) {
            f_.seekp(static_cast<std::streamoff>(size - 1));
            f_.put('\0');
        }
        size_ = size;
    }
    void write(uint64_t offset, const void* data, uint64_t bytes) {
        if (!in_range(offset, bytes, size_)) throw std::runtime_error(path_utf8(path_) + ": a part is past its end");
        const std::lock_guard<std::mutex> lock(mutex_);
        f_.seekp(static_cast<std::streamoff>(offset));
        f_.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!f_) throw std::runtime_error("cannot write " + path_utf8(path_));
    }
    void close() {
        f_.close();
        if (!f_) throw std::runtime_error("cannot write " + path_utf8(path_));
    }

private:
    fs::path path_;
    std::ofstream f_;
    uint64_t size_ = 0;
    std::mutex mutex_;
};

// What the packing reads: the GGUF's namespaces and the shapes the model bundle was exported with.
class Source {
public:
    Source(const gguf::File& g, const json& names) : g_(g), names_(names) {}

    std::string dit(const std::string& name) const { return names_.at("dit").get<std::string>() + name; }
    std::string text(const std::string& name) const { return names_.at("text").get<std::string>() + name; }
    std::string vae(const std::string& name) const { return names_.at("vae").get<std::string>() + name; }

    std::vector<float> floats(const std::string& name, uint64_t count) const { return g_.floats(name, count); }

    // The tensor as bf16 bits: a BF16 tensor's own, any other type's values rounded to nearest even (export_moss_text
    // raw: what the exporters store of an F16 or quantized tensor).
    std::vector<uint16_t> bf16(const std::string& name, uint64_t count) const {
        const gguf::Tensor& t = g_.tensor(name);
        if (t.count() != count) throw std::runtime_error("acestep: " + name + " has another shape");
        std::vector<uint16_t> out(count);
        if (t.type == gguf::kBF16) {
            std::memcpy(out.data(), g_.data(t), count * 2);
            return out;
        }
        const std::vector<float> f = g_.floats(name, count);
        for (uint64_t i = 0; i < count; ++i) out[i] = schedule::bf16_bits(f[i]);
        return out;
    }

    const gguf::File& file() const { return g_; }

private:
    const gguf::File& g_;
    const json& names_;
};

uint64_t elements(const json& shape, const std::string& what) { return checked_elements(shape, what); }

// ---- transformer.bin (acestep_pipeline.py dit_weight_specs)

struct DitShape {
    size_t H = 2048, Q = 2048, KV = 1024, MLP = 6144, mlp_ld = 6144, ctx_ld = 2560, one_ld = 2560, v_ld = 1024;
};

// W [rows, K] (outputs x inputs) transposed into out[k][col0 + r] of an [?, N] matrix
void put_t(const std::vector<float>& w, size_t rows, size_t K, std::vector<float>& out, size_t N, size_t col0) {
    for (size_t r = 0; r < rows; ++r)
        for (size_t k = 0; k < K; ++k) out[k * N + col0 + r] = w[r * K + k];
}

std::vector<float> build_dit(const Source& s, const DitShape& d, const std::string& name, size_t K, size_t N) {
    std::vector<float> out(K * N, 0.f);
    const size_t H = d.H;
    if (name == "x_emb") {
        // proj_in (Conv1d 192 -> H, kernel = stride = 2) over [noisy f0 64 | noisy f1 64 | context f0 128 | context f1
        // 128 | 1 at 384]: a frame's channels are [context 128 | noisy 64]
        const std::vector<float> w = s.floats(s.dit("decoder.proj_in.1.weight"), H * 192 * 2);
        const std::vector<float> b = s.floats(s.dit("decoder.proj_in.1.bias"), H);
        for (size_t o = 0; o < H; ++o) {
            for (size_t k = 0; k < 2; ++k) {
                for (size_t c = 0; c < 64; ++c) out[(k * 64 + c) * N + o] = w[(o * 192 + 128 + c) * 2 + k];
                for (size_t c = 0; c < 128; ++c) out[(128 + k * 128 + c) * N + o] = w[(o * 192 + c) * 2 + k];
            }
            out[384 * N + o] = b[o];
        }
        return out;
    }
    if (name == "final") {
        // proj_out (ConvTranspose1d H -> 64, kernel = stride = 2): column k 64 + c is channel c of frame 2 t + k
        const std::vector<float> w = s.floats(s.dit("decoder.proj_out.1.weight"), H * 64 * 2);
        const std::vector<float> b = s.floats(s.dit("decoder.proj_out.1.bias"), 64);
        for (size_t k = 0; k < 2; ++k)
            for (size_t c = 0; c < 64; ++c) {
                for (size_t i = 0; i < H; ++i) out[i * N + k * 64 + c] = w[(i * 64 + c) * 2 + k];
                out[H * N + k * 64 + c] = b[c];
            }
        return out;
    }
    if (name == "cond_emb") {
        const std::vector<float> w = s.floats(s.dit("decoder.condition_embedder.weight"), H * 2048);
        const std::vector<float> b = s.floats(s.dit("decoder.condition_embedder.bias"), H);
        put_t(w, H, 2048, out, N, 0);
        for (size_t o = 0; o < H; ++o) out[2048 * N + o] = b[o];
        return out;
    }
    // l<j>.<part>
    const size_t dot = name.find('.');
    if (name[0] != 'l' || dot == std::string::npos) throw std::runtime_error("acestep: the bundle names a weight the packer does not know: " + name);
    const std::string p = "decoder.layers." + name.substr(1, dot - 1) + ".", part = name.substr(dot + 1);
    const auto w = [&](const std::string& n, size_t rows, size_t cols) { return s.floats(s.dit(p + n), rows * cols); };
    if (part == "qkv") {
        put_t(w("self_attn.q_proj.weight", d.Q, H), d.Q, H, out, N, 0);
        put_t(w("self_attn.k_proj.weight", d.KV, H), d.KV, H, out, N, d.Q);
        put_t(w("self_attn.v_proj.weight", d.KV, H), d.KV, H, out, N, d.Q + d.KV);
    } else if (part == "o" || part == "oc") {
        put_t(w(part == "o" ? "self_attn.o_proj.weight" : "cross_attn.o_proj.weight", H, d.Q), H, d.Q, out, N, 0);
    } else if (part == "qc") {
        put_t(w("cross_attn.q_proj.weight", d.Q, H), d.Q, H, out, N, 0);
    } else if (part == "kvc") {
        put_t(w("cross_attn.k_proj.weight", d.KV, H), d.KV, H, out, N, 0);
        put_t(w("cross_attn.v_proj.weight", d.KV, H), d.KV, H, out, N, d.KV);
    } else if (part == "ffin") {
        // gate | up, each mlp_ld wide, interleaved for dit_gemm's SwiGLU epilogue: 64 gate | 64 up per 128 columns
        const std::vector<float> gate = w("mlp.gate_proj.weight", d.MLP, H), up = w("mlp.up_proj.weight", d.MLP, H);
        for (size_t m = 0; m < d.MLP; ++m) {
            const size_t cg = (m / 64) * 128 + m % 64, cu = cg + 64;
            for (size_t k = 0; k < H; ++k) {
                out[k * N + cg] = gate[m * H + k];
                out[k * N + cu] = up[m * H + k];
            }
        }
    } else if (part == "ffout") {
        put_t(w("mlp.down_proj.weight", H, d.MLP), H, d.MLP, out, N, 0);
    } else {
        throw std::runtime_error("acestep: the bundle names a weight the packer does not know: " + name);
    }
    return out;
}

// K, N of a packed weight from its bytes and the planner's shapes
std::pair<size_t, size_t> dit_kn(const DitShape& d, const std::string& name) {
    if (name == "x_emb") return {512, d.H};
    if (name == "final") return {d.one_ld, d.v_ld};
    if (name == "cond_emb") return {d.ctx_ld, d.H};
    const std::string part = name.substr(name.find('.') + 1);
    if (part == "qkv") return {d.H, d.Q + 2 * d.KV};
    if (part == "o" || part == "oc") return {d.Q, d.H};
    if (part == "qc") return {d.H, d.Q};
    if (part == "kvc") return {d.H, 2 * d.KV};
    if (part == "ffin") return {d.H, 2 * d.mlp_ld};
    if (part == "ffout") return {d.mlp_ld, d.H};
    throw std::runtime_error("acestep: the bundle names a weight the packer does not know: " + name);
}

void write_dit(const Source& s, const json& bundle, const fs::path& path) {
    const DitShape d;
    std::vector<std::pair<std::string, json>> list;
    for (const auto& [name, e] : bundle.at("weights").items()) list.emplace_back(name, e);
    OffsetFile f(path, bundle.at("gguf").at("files").at("transformer.bin").get<uint64_t>());
    npu_cache::parallel_for(list.size(), [&](size_t i) {
        const std::string name = list[i].first.substr(2);                // "w:<name>"
        const auto [K, N] = dit_kn(d, name);
        const size_t off = list[i].second.at("offset").get<size_t>(), nb = list[i].second.at("bytes").get<size_t>();
        if (K * N * 9 / 8 != nb) throw std::runtime_error("acestep: the bundle's table of " + name + " is not its packing's");
        const std::vector<float> w = build_dit(s, d, name, K, N);
        std::vector<uint8_t> packed(nb);
        npu_cache::pack_b(w.data(), K, N, packed.data());
        f.write(off, packed.data(), nb);
    });
    f.close();
}

// ---- transformer_host.bin: the modulation's tensors as bf16, at the bundle's offsets

std::vector<uint16_t> host_bits(const Source& s, const json& bundle) {
    std::vector<uint16_t> out(bundle.at("gguf").at("files").at("transformer_host.bin").get<uint64_t>() / 2, 0);
    for (const auto& [name, e] : bundle.at("host").items()) {
        const uint64_t n = elements(e.at("shape"), "acestep host tensor " + name);
        const size_t off = e.at("offset").get<size_t>() / 2;
        if (!in_range(off, n, out.size())) throw std::runtime_error("acestep: host tensor " + name + " does not fit");
        const std::vector<uint16_t> b = s.bf16(s.dit(name), n);
        std::copy(b.begin(), b.end(), out.begin() + static_cast<std::ptrdiff_t>(off));
    }
    return out;
}

// ---- params.bin (acestep_pipeline.fill_params)

std::vector<uint16_t> fill_params(const Source& s, const json& bundle) {
    const size_t el = bundle.at("mod").at("element").get<size_t>(), total = bundle.at("params_bytes").get<size_t>();
    const size_t layers = bundle.at("mod").at("layers").get<size_t>();
    std::vector<uint16_t> out(total / 2, 0);
    const json& table = bundle.at("params");
    const auto run = [&](const std::string& name, const std::vector<uint16_t>& vec) {
        const size_t off = table.at(name).at(0).get<size_t>() / 2, nb = table.at(name).at(1).get<size_t>() / 2;
        if (vec.size() + 2 * el != nb || off + nb > out.size()) throw std::runtime_error("acestep: PARAMS' run " + name + " does not fit");
        std::copy(vec.begin(), vec.end(), out.begin() + static_cast<std::ptrdiff_t>(off + el));   // [slack | vec | slack]
    };
    // the RoPE tables: BIT[k] = cos[64], sin[64] of 2^k f_i (float64, rounded to float32), k < 13, as raw bits
    std::vector<float> tab(13 * 128);
    for (int k = 0; k < 13; ++k)
        for (int i = 0; i < 64; ++i) {
            float f;
            std::memcpy(&f, &kInvFreqBits[i], 4);
            const double a = std::ldexp(1.0, k) * static_cast<double>(f);
            tab[static_cast<size_t>(k) * 128 + i] = static_cast<float>(std::cos(a));
            tab[static_cast<size_t>(k) * 128 + 64 + i] = static_cast<float>(std::sin(a));
        }
    // acestep_qk_params(wq, wk): wq, wk in slots 0-127 and 128-255, the tables from 256
    const auto qk = [&](const std::vector<uint16_t>& wq, const std::vector<uint16_t>& wk, size_t elems) {
        std::vector<uint16_t> v(2 * el, 0);
        std::copy(wq.begin(), wq.end(), v.begin());
        std::copy(wk.begin(), wk.end(), v.begin() + 128);
        std::memcpy(v.data() + 256, tab.data(), tab.size() * 4);
        v.resize(elems * el);
        return v;
    };
    for (size_t j = 0; j < layers; ++j) {
        const std::string p = "decoder.layers." + std::to_string(j) + ".", n = std::to_string(j);
        run("qk_l" + n, qk(s.bf16(s.dit(p + "self_attn.q_norm.weight"), 128), s.bf16(s.dit(p + "self_attn.k_norm.weight"), 128), 2));
        const std::vector<uint16_t> wq = s.bf16(s.dit(p + "cross_attn.q_norm.weight"), 128);
        const std::vector<uint16_t> wk = s.bf16(s.dit(p + "cross_attn.k_norm.weight"), 128);
        run("qc_l" + n, qk(wq, wq, 1));
        run("kc_l" + n, qk(wk, wk, 1));
    }
    return out;
}

// ---- text_encoder.bin, transformer_codes.bin: bf16 tensors in the "rows", "plain" and "panel64" layouts
// (export_acestep_text.py write_text; export_moss_text.pack for panel64)

std::vector<uint16_t> panel64(const std::vector<uint16_t>& w, size_t out, size_t in) {
    std::vector<uint16_t> p(w.size());
    const size_t full = out / 64 * 64, half = in / 2;
    size_t o = 0;
    for (size_t g = 0; g < full / 64; ++g)
        for (size_t i2 = 0; i2 < half; ++i2)
            for (size_t r = 0; r < 64; ++r) {
                p[o++] = w[(g * 64 + r) * in + 2 * i2];
                p[o++] = w[(g * 64 + r) * in + 2 * i2 + 1];
            }
    const size_t rem = out - full;
    for (size_t i2 = 0; i2 < half; ++i2)
        for (size_t r = 0; r < rem; ++r) {
            p[o++] = w[(full + r) * in + 2 * i2];
            p[o++] = w[(full + r) * in + 2 * i2 + 1];
        }
    return p;
}

// name of the index -> the GGUF's: (index prefix, GGUF prefix) pairs, the first that matches
void write_bf16_table(const Source& s, const json& entry, const std::vector<std::pair<std::string, std::string>>& prefixes,
                      const fs::path& path, uint64_t size) {
    std::vector<std::pair<std::string, json>> list;
    for (const auto& [name, e] : entry.at("tensors").items()) list.emplace_back(name, e);
    OffsetFile f(path, size);
    npu_cache::parallel_for(list.size(), [&](size_t i) {
        const auto& [name, e] = list[i];
        std::string real;
        for (const auto& [from, to] : prefixes)
            if (name.rfind(from, 0) == 0) {
                real = to + name.substr(from.size());
                break;
            }
        if (real.empty()) throw std::runtime_error("acestep: the bundle's tensor " + name + " has no place in the GGUF");
        const json& shape = e.at("shape");
        const uint64_t n = elements(shape, "acestep tensor " + name);
        std::vector<uint16_t> w = s.bf16(real, n);
        const std::string layout = e.at("layout").get<std::string>();
        if (layout == "panel64") {
            if (shape.size() != 2) throw std::runtime_error("acestep: " + name + " is not a Linear's weight");
            w = panel64(w, shape.at(0).get<size_t>(), shape.at(1).get<size_t>());
        } else if (layout != "rows" && layout != "plain") {
            throw std::runtime_error("acestep: " + name + " has the unknown layout " + layout);
        }
        f.write(e.at("offset").get<uint64_t>(), w.data(), n * 2);
    });
    f.close();
}

// ---- vae_decoder.bin, vae_encoder.bin (export_oobleck.py): the weight-normed convolutions as v (bf16) and g / ||v||

std::vector<float> to_float(const std::vector<uint16_t>& b) {
    std::vector<float> f(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        const uint32_t u = static_cast<uint32_t>(b[i]) << 16;
        std::memcpy(&f[i], &u, 4);
    }
    return f;
}

// [out, in, k] as [out / 64][k * in][64]
std::vector<uint16_t> conv64(const std::vector<uint16_t>& v, size_t out, size_t in, size_t k) {
    std::vector<uint16_t> p(v.size());
    size_t o = 0;
    for (size_t g = 0; g < out / 64; ++g)
        for (size_t tap = 0; tap < k; ++tap)
            for (size_t c = 0; c < in; ++c)
                for (size_t r = 0; r < 64; ++r) p[o++] = v[((g * 64 + r) * in + c) * k + tap];
    return p;
}

void write_vae(const Source& s, const json& entry, const std::string& part, const fs::path& path, uint64_t size) {
    std::vector<std::pair<std::string, json>> list;
    for (const auto& [name, e] : entry.at("tensors").items()) list.emplace_back(name, e);
    OffsetFile f(path, size);
    const std::string p = s.vae(part + ".");
    npu_cache::parallel_for(list.size(), [&](size_t i) {
        const auto& [name, e] = list[i];
        const std::string layout = e.at("layout").get<std::string>();
        const json& shape = e.at("shape");
        const uint64_t off = e.at("offset").get<uint64_t>();
        const auto stem = [&](const char* suffix) { return name.substr(0, name.size() - std::strlen(suffix)); };
        // a weight-normed conv's v and its shape [a0, a1, k]
        const auto v_of = [&](const std::string& conv, std::vector<size_t>& dims) {
            const gguf::Tensor& t = s.file().tensor(p + conv + ".weight_v");
            dims.assign(t.shape.begin(), t.shape.end());
            if (dims.size() != 3) throw std::runtime_error("acestep: " + conv + " is not a Conv1d's weight");
            return s.bf16(p + conv + ".weight_v", t.count());
        };
        if (layout == "conv64" || layout == "convt64") {
            std::vector<size_t> dm;
            const std::vector<uint16_t> v = v_of(stem(".weight"), dm);
            std::vector<uint16_t> packed;
            if (layout == "conv64") {
                if (dm[0] % 64) throw std::runtime_error("acestep: a conv of " + std::to_string(dm[0]) + " outputs");
                packed = conv64(v, dm[0], dm[1], dm[2]);
            } else {
                // [in, out, 2s] as s GEMMs of 2 taps: phase p reads v[:, :, p] and v[:, :, p + s]
                const size_t in = dm[0], out = dm[1], s2 = dm[2], st = s2 / 2;
                if (s2 % 2 || out % 64) throw std::runtime_error("acestep: a transposed conv of kernel " + std::to_string(s2));
                for (size_t ph = 0; ph < st; ++ph) {
                    std::vector<uint16_t> m(out * in * 2);
                    for (size_t o = 0; o < out; ++o)
                        for (size_t c = 0; c < in; ++c) {
                            m[(o * in + c) * 2 + 0] = v[(c * out + o) * s2 + ph];
                            m[(o * in + c) * 2 + 1] = v[(c * out + o) * s2 + ph + st];
                        }
                    const std::vector<uint16_t> c64 = conv64(m, out, in, 2);
                    packed.insert(packed.end(), c64.begin(), c64.end());
                }
            }
            f.write(off, packed.data(), packed.size() * 2);
        } else if (layout == "scale" || layout == "taps") {
            const std::string conv = stem(layout == "scale" ? ".scale" : ".weight");
            std::vector<size_t> dm;
            const std::vector<float> v = to_float(v_of(conv, dm));
            const std::vector<float> g = s.floats(p + conv + ".weight_g", dm[0]);
            const size_t inner = dm[1] * dm[2];
            std::vector<double> factor(dm[0]);
            for (size_t a = 0; a < dm[0]; ++a) {
                double sum = 0;
                for (size_t i2 = 0; i2 < inner; ++i2) sum += static_cast<double>(v[a * inner + i2]) * v[a * inner + i2];
                factor[a] = static_cast<double>(g[a]) / std::sqrt(sum);
            }
            if (layout == "scale") {
                std::vector<float> out(dm[0]);
                for (size_t a = 0; a < dm[0]; ++a) out[a] = static_cast<float>(factor[a]);
                f.write(off, out.data(), out.size() * 4);
            } else {
                // conv2 folded, float32, as [k][out][in]
                std::vector<float> out(v.size());
                for (size_t o = 0; o < dm[0]; ++o)
                    for (size_t c = 0; c < dm[1]; ++c)
                        for (size_t t = 0; t < dm[2]; ++t)
                            out[(t * dm[0] + o) * dm[1] + c] =
                                static_cast<float>(static_cast<double>(v[(o * dm[1] + c) * dm[2] + t]) * factor[o]);
                f.write(off, out.data(), out.size() * 4);
            }
        } else if (layout == "plain") {
            const uint64_t n = elements(shape, "acestep vae tensor " + name);
            const std::vector<float> b = s.floats(p + name, n);
            f.write(off, b.data(), n * 4);
        } else if (layout == "snake") {
            // exp(alpha), then 1 / (exp(beta) + 1e-9), float32 as the forward computes them; exp correctly rounded
            // (in double: numpy's float32 exp, which the exporter uses, is off by an ulp in a third of the values)
            const size_t c = shape.at(1).get<size_t>();
            const std::vector<float> a = s.floats(p + name + ".alpha", c), b = s.floats(p + name + ".beta", c);
            std::vector<float> out(2 * c);
            for (size_t i2 = 0; i2 < c; ++i2) {
                out[i2] = static_cast<float>(std::exp(static_cast<double>(a[i2])));
                out[c + i2] = 1.f / (static_cast<float>(std::exp(static_cast<double>(b[i2]))) + 1e-9f);
            }
            f.write(off, out.data(), out.size() * 4);
        } else {
            throw std::runtime_error("acestep: the VAE tensor " + name + " has the unknown layout " + layout);
        }
    });
    f.close();
}

void pack_into(const gguf::File& g, const json& bundle, const fs::path& dir) {
    const json& names = bundle.at("gguf");
    const Source s(g, names);
    const json& files = names.at("files");
    const auto size = [&](const char* name) { return files.at(name).get<uint64_t>(); };
    write_dit(s, bundle, dir / "transformer.bin.part");
    const std::vector<uint16_t> host = host_bits(s, bundle);
    npu_cache::write_all(dir / "transformer_host.bin.part", host.data(), host.size() * 2);
    {
        const std::vector<uint16_t> p = fill_params(s, bundle);
        npu_cache::write_all(dir / "params.bin.part", p.data(), p.size() * 2);
    }
    const json& text = bundle.at("text");
    write_bf16_table(s, text, {{"text_encoder.", s.text("")}, {"encoder.", s.dit("encoder.")}},
                     dir / "text_encoder.bin.part", size("text_encoder.bin"));
    write_bf16_table(s, bundle.at("audio_codes"), {{"", s.dit("")}}, dir / "transformer_codes.bin.part",
                     size("transformer_codes.bin"));
    write_vae(s, bundle.at("vae_audio"), "decoder", dir / "vae_decoder.bin.part", size("vae_decoder.bin"));
    write_vae(s, bundle.at("vae_audio_encoder"), "encoder", dir / "vae_encoder.bin.part", size("vae_encoder.bin"));
    {
        // the silence latent [1, channels, frames] as [frames, channels]
        const json& shape = text.at("silence_latent").at("shape");
        const size_t frames = shape.at(0).get<size_t>(), ch = shape.at(1).get<size_t>();
        const std::vector<float> sil = g.floats(names.at("silence").get<std::string>(), frames * ch);
        std::vector<float> t(frames * ch);
        for (size_t c = 0; c < ch; ++c)
            for (size_t i = 0; i < frames; ++i) t[i * ch + c] = sil[c * frames + i];
        npu_cache::write_all(dir / "silence_latent.bin.part", t.data(), t.size() * 4);
    }
    {
        const size_t dim = text.at("dim").get<size_t>();
        const std::vector<float> null = g.floats(s.dit("null_condition_emb"), dim);
        npu_cache::write_all(dir / "null_condition.bin.part", null.data(), null.size() * 4);
    }
    {
        // MOD and DT of the schedules' step count (the engine writes them again for a request's own)
        const json& mod = bundle.at("mod");
        const int steps = names.at("schedule_steps").get<int>();
        const std::vector<float> sig = acestep::sigmas(steps, names.at("schedule_shift").get<double>());
        std::vector<float> hf(host.size());
        for (size_t i = 0; i < host.size(); ++i) {
            const uint32_t u = static_cast<uint32_t>(host[i]) << 16;
            std::memcpy(&hf[i], &u, 4);
        }
        json index = bundle.at("host");
        for (auto& [name, e] : index.items()) e["offset"] = e.at("offset").get<size_t>() * 2;
        zimage::HostTensors ht{hf.data(), hf.size(), &index};
        const std::vector<uint16_t> m = acestep::mod_params(ht, mod, sig, steps);
        std::vector<uint16_t> mb(size(("mod_" + std::to_string(steps) + ".bin").c_str()) / 2, 0);
        if (m.size() > mb.size()) throw std::runtime_error("acestep: MOD is larger than its file");
        std::copy(m.begin(), m.end(), mb.begin());
        npu_cache::write_all(dir / ("mod_" + std::to_string(steps) + ".bin.part"), mb.data(), mb.size() * 2);
        const size_t el = mod.at("element").get<size_t>(), slot = mod.at("dt_slot_bytes").get<size_t>() / 2;
        std::vector<uint16_t> dt(static_cast<size_t>(steps) * slot, 0);
        for (int st = 0; st < steps; ++st) {
            const float d = sig[st + 1] - sig[st];
            std::memcpy(dt.data() + st * slot + el, &d, 4);
        }
        npu_cache::write_all(dir / ("dt_" + std::to_string(steps) + ".bin.part"), dt.data(), dt.size() * 2);
    }
    {
        const std::vector<char> tok = g.file(names.at("tokenizer").get<std::string>());
        npu_cache::write_all(dir / "tokenizer.json.part", tok.data(), tok.size());
    }
}

}  // namespace

std::string family_of(const gguf::File& g, std::string* bundle_name, std::string* why) {
    const auto no = [&](const std::string& reason) {
        if (why) *why = reason;
        return std::string();
    };
    if (g.string_or("general.architecture", "") != "audiocpp" || g.string_or("audiocpp.model_spec.family", "") != "ace_step")
        return no("it is not an audio.cpp ACE-Step file");
    // the variant is the DiT's namespace: one DiT a file
    const bool base = g.has_tensor("dit_base_weights/decoder.proj_in.1.weight");
    if (!base) {
        for (const char* v : {"turbo", "sft", "xl_turbo", "xl_sft"})
            if (g.has_tensor(std::string("dit_") + v + "_weights/decoder.proj_in.1.weight"))
                return no(std::string("ACE-Step 1.5 ") + v + " runs from its own model folder (model.config), not its GGUF");
        return no("its DiT is not one this library knows");
    }
    if (!g.has_tensor("dit_base_silence_latent/silence_latent") || !g.has_tensor("vae_weights/decoder.conv1.weight_v") ||
        !g.has_tensor("text_encoder_weights/embed_tokens.weight") || !g.has_file("Qwen3-Embedding-0.6B/tokenizer.json"))
        return no("it is not a whole ACE-Step 1.5 base file (DiT, text encoder, VAE, silence latent, tokenizer)");
    // the turbo's shapes (2048 wide, 24 blocks): the kernel set's
    const gguf::Tensor& qkv = g.tensor("dit_base_weights/decoder.layers.0.self_attn.q_proj.weight");
    if (qkv.shape != std::vector<int64_t>{2048, 2048} || !g.has_tensor("dit_base_weights/decoder.layers.23.mlp.down_proj.weight") ||
        g.has_tensor("dit_base_weights/decoder.layers.24.mlp.down_proj.weight"))
        return no("its DiT is not the 2048-wide, 24-block one of the kernel set");
    if (bundle_name) *bundle_name = "model_bundle_base.json";
    return "ACE-Step-1.5-Turbo-NPU2";
}

fs::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const json& bundle) {
    std::map<std::string, uint64_t> files;
    for (const auto& [name, bytes] : bundle.at("gguf").at("files").items()) files[name] = bytes.get<uint64_t>();
    const json key = npu_cache::key_of(*g, kPackFormat, bundle.at("family").get<std::string>() + "/" +
                                                            bundle.at("gguf").at("variant").get<std::string>(),
                                       bundle.at("layout").get<std::string>(), files);
    return npu_cache::ensure(*g, key, [&](const fs::path& dir) { pack_into(*g, bundle, dir); }, {"tokenizer.json"});
}

}  // namespace open_diffusion::acestep_pack

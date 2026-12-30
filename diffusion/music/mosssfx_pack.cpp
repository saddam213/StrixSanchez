// MOSS-SoundEffect v2 from audio.cpp's GGUF file: the family check and the packed cache. See mosssfx_pack.hpp.
#include "mosssfx_pack.hpp"

#include "bounds.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "mosssfx.hpp"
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

namespace open_diffusion::mosssfx_pack {

namespace {

constexpr const char* kPackFormat = "strixflow-mosssfx-pack-v1";
constexpr size_t H = 1536, HD = 128, HEADS = 12, MLP = 8960, X_LD = 2048, QKV_LD = 5120, TKV_LD = 3072,
                 MLP_LD = 9216, LAT_LD = 512, LAT_CH = 128, V_LD = 1024;

// A file written at offsets from several threads, each part in one locked write.
class OffsetFile {
public:
    OffsetFile(const fs::path& path, uint64_t size) : path_(path), size_(size) {
        f_.open(path, std::ios::binary | std::ios::trunc | std::ios::out);
        if (!f_) throw std::runtime_error("cannot write " + path_utf8(path));
        if (size) {
            f_.seekp(static_cast<std::streamoff>(size - 1));
            f_.put('\0');
        }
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
    uint64_t size_;
    std::ofstream f_;
    std::mutex mutex_;
};

// the permutation of a q or k row: column c of head h <- the model's dim (interleaved pairs to halves)
size_t qk_src(size_t c) {
    const size_t h = c / HD, i = c % HD;
    return h * HD + (i < HD / 2 ? 2 * i : 2 * (i - HD / 2) + 1);
}

class Source {
public:
    explicit Source(const gguf::File& g) : g_(g) {}
    std::vector<float> dit(const std::string& name, uint64_t count) const { return g_.floats("dit/" + name, count); }
    // b_o + W_o b_v of an attention (float64 sums)
    std::vector<float> folded_o_bias(const std::string& p, const std::string& attn) const {
        const std::vector<float> wo = dit(p + attn + ".o.weight", H * H), bo = dit(p + attn + ".o.bias", H),
                                 bv = dit(p + attn + ".v.bias", H);
        std::vector<float> out(H);
        for (size_t o = 0; o < H; ++o) {
            double s = bo[o];
            for (size_t i = 0; i < H; ++i) s += static_cast<double>(wo[o * H + i]) * bv[i];
            out[o] = static_cast<float>(s);
        }
        return out;
    }
    std::vector<uint16_t> bf16(const std::string& name, uint64_t count) const {
        const gguf::Tensor& t = g_.tensor(name);
        if (t.count() != count) throw std::runtime_error("mosssfx: " + name + " has another shape");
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
};

// W [rows, K] (outputs x inputs) transposed into out[k][col0 + r] of an [?, N] matrix; perm: the output row of column r
void put_t(const std::vector<float>& w, size_t rows, size_t K, std::vector<float>& out, size_t N, size_t col0,
           bool perm = false) {
    for (size_t r = 0; r < rows; ++r) {
        const size_t src = perm ? qk_src(r) : r;
        for (size_t k = 0; k < K; ++k) out[k * N + col0 + r] = w[src * K + k];
    }
}

std::pair<size_t, size_t> dit_kn(const std::string& name) {
    if (name == "x_emb") return {LAT_LD, X_LD};
    if (name == "final") return {X_LD, V_LD};
    const std::string part = name.substr(name.find('.') + 1);
    if (part == "qkv") return {H, QKV_LD};
    if (part == "o" || part == "qc" || part == "oc") return {H, X_LD};
    if (part == "kvc") return {H, TKV_LD};
    if (part == "ffin") return {X_LD, MLP_LD};
    if (part == "ffout") return {MLP_LD, X_LD};
    throw std::runtime_error("mosssfx: the bundle names a weight the packer does not know: " + name);
}

std::vector<float> build_dit(const Source& s, const std::string& name, size_t K, size_t N) {
    std::vector<float> out(K * N, 0.f);
    if (name == "x_emb") {
        const std::vector<float> w = s.dit("patch_embedding.weight", H * LAT_CH), b = s.dit("patch_embedding.bias", H);
        put_t(w, H, LAT_CH, out, N, 0);
        for (size_t o = 0; o < H; ++o) out[LAT_CH * N + o] = b[o];
        return out;
    }
    if (name == "final") {
        const std::vector<float> w = s.dit("head.head.weight", LAT_CH * H), b = s.dit("head.head.bias", LAT_CH);
        put_t(w, LAT_CH, H, out, N, 0);
        for (size_t c = 0; c < LAT_CH; ++c) out[H * N + c] = b[c];
        return out;
    }
    const size_t dot = name.find('.');
    const std::string p = "blocks." + name.substr(1, dot - 1) + ".", part = name.substr(dot + 1);
    const auto w = [&](const std::string& n, size_t rows, size_t cols) { return s.dit(p + n, rows * cols); };
    if (part == "qkv") {
        put_t(w("self_attn.q.weight", H, H), H, H, out, N, 0, true);
        put_t(w("self_attn.k.weight", H, H), H, H, out, N, H, true);
        put_t(w("self_attn.v.weight", H, H), H, H, out, N, 2 * H);
    } else if (part == "o") {
        put_t(w("self_attn.o.weight", H, H), H, H, out, N, 0);
    } else if (part == "qc") {
        put_t(w("cross_attn.q.weight", H, H), H, H, out, N, 0);
    } else if (part == "kvc") {
        put_t(w("cross_attn.k.weight", H, H), H, H, out, N, 0);
        put_t(w("cross_attn.v.weight", H, H), H, H, out, N, H);
    } else if (part == "oc") {
        put_t(w("cross_attn.o.weight", H, H), H, H, out, N, 0);
    } else if (part == "ffin") {
        put_t(w("ffn.0.weight", MLP, H), MLP, H, out, N, 0);
        const std::vector<float> b = s.dit(p + "ffn.0.bias", MLP);
        for (size_t m = 0; m < MLP; ++m) out[H * N + m] = b[m];
    } else if (part == "ffout") {
        put_t(w("ffn.2.weight", H, MLP), H, MLP, out, N, 0);
    } else {
        throw std::runtime_error("mosssfx: the bundle names a weight the packer does not know: " + name);
    }
    return out;
}

void write_dit(const Source& s, const json& bundle, const fs::path& path) {
    std::vector<std::pair<std::string, json>> list;
    for (const auto& [name, e] : bundle.at("weights").items()) list.emplace_back(name, e);
    OffsetFile f(path, bundle.at("weights_bytes").get<uint64_t>());
    npu_cache::parallel_for(list.size(), [&](size_t i) {
        const std::string name = list[i].first.substr(2);
        const auto [K, N] = dit_kn(name);
        const size_t off = list[i].second.at("offset").get<size_t>(), nb = list[i].second.at("bytes").get<size_t>();
        if (K * N * 9 / 8 != nb) throw std::runtime_error("mosssfx: the bundle's table of " + name + " is not its packing's");
        const std::vector<float> wt = build_dit(s, name, K, N);
        std::vector<uint8_t> packed(nb);
        npu_cache::pack_b(wt.data(), K, N, packed.data());
        f.write(off, packed.data(), nb);
    });
    f.close();
}

// transformer_host.bin, fp32 at the table's offsets
std::vector<float> host_floats(const Source& s, const json& bundle) {
    std::vector<float> out(bundle.at("host_bytes").get<size_t>() / 4, 0.f);
    const std::string folded = "self_attn.o_bias_folded";
    for (const auto& [name, e] : bundle.at("host").items()) {
        const uint64_t n = checked_elements(e.at("shape"), "mosssfx host tensor " + name);
        const size_t off = e.at("offset").get<size_t>() / 4;
        if (!in_range(off, n, out.size())) throw std::runtime_error("mosssfx: host tensor " + name + " does not fit");
        std::vector<float> v;
        if (name.size() > folded.size() && name.compare(name.size() - folded.size(), folded.size(), folded) == 0)
            v = s.folded_o_bias(name.substr(0, name.size() - folded.size()), "self_attn");
        else
            v = s.dit(name, n);
        if (v.size() != n) throw std::runtime_error("mosssfx: host tensor " + name + " has another size");
        std::copy(v.begin(), v.end(), out.begin() + static_cast<std::ptrdiff_t>(off));
    }
    return out;
}

// PARAMS (mosssfx_pipeline.fill_params)
std::vector<uint16_t> fill_params(const Source& s, const json& bundle) {
    const size_t el = bundle.at("mod").at("element").get<size_t>(), layers = bundle.at("mod").at("layers").get<size_t>();
    std::vector<uint16_t> out(bundle.at("params_bytes").get<size_t>() / 2, 0);
    const json& table = bundle.at("params");
    // a run's elements from `first` on: the vectors' values, one after the other (each two elements of 1536)
    const auto put = [&](const std::string& name, size_t first, const std::vector<const std::vector<float>*>& vecs) {
        const size_t off = table.at(name).at(0).get<size_t>() / 2, nb = table.at(name).at(1).get<size_t>() / 2;
        if (off + nb > out.size() || (first + 2 * vecs.size()) * el > nb) throw std::runtime_error("mosssfx: PARAMS' run " + name + " does not fit");
        for (size_t v = 0; v < vecs.size(); ++v)
            for (size_t i = 0; i < H; ++i) out[off + first * el + v * H + i] = schedule::bf16_bits((*vecs[v])[i]);
    };
    const auto permuted = [](const std::vector<float>& v) {
        std::vector<float> o(H);
        for (size_t c = 0; c < H; ++c) o[c] = v[qk_src(c)];
        return o;
    };
    const std::vector<float> ones(H, 1.f);
    for (size_t j = 0; j < layers; ++j) {
        const std::string p = "blocks." + std::to_string(j) + ".", n = std::to_string(j);
        const std::vector<float> qw = permuted(s.dit(p + "self_attn.norm_q.weight", H)), qb = permuted(s.dit(p + "self_attn.q.bias", H));
        const std::vector<float> kw = permuted(s.dit(p + "self_attn.norm_k.weight", H)), kb = permuted(s.dit(p + "self_attn.k.bias", H));
        put("qn" + n, 1, {&qw, &qb});
        put("kn" + n, 1, {&kw, &kb});
        const std::vector<float> cqw = s.dit(p + "cross_attn.norm_q.weight", H), cqb = s.dit(p + "cross_attn.q.bias", H);
        const std::vector<float> ckw = s.dit(p + "cross_attn.norm_k.weight", H), ckb = s.dit(p + "cross_attn.k.bias", H);
        put("tqn" + n, 1, {&cqw, &cqb});
        put("tkn" + n, 1, {&ckw, &ckb});
        const std::vector<float> w3 = s.dit(p + "norm3.weight", H), b3 = s.dit(p + "norm3.bias", H);
        put("n3_" + n, 1, {&w3, &b3});
        const std::vector<float> bo = s.folded_o_bias(p, "cross_attn");
        put("gc" + n, 0, {&ones, &bo});
    }
    return out;
}

// text_encoder.bin: bf16 tensors in the "rows", "plain" and "panel64" layouts (export_moss_text.pack)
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

void write_text(const Source& s, const json& text, const fs::path& path, uint64_t size) {
    std::vector<std::pair<std::string, json>> list;
    for (const auto& [name, e] : text.at("tensors").items()) list.emplace_back(name, e);
    OffsetFile f(path, size);
    const std::string te = "text_encoder.";
    npu_cache::parallel_for(list.size(), [&](size_t i) {
        const auto& [name, e] = list[i];
        const std::string real = name.rfind(te, 0) == 0 ? "text_encoder/model." + name.substr(te.size()) : "dit/" + name;
        const json& shape = e.at("shape");
        const uint64_t n = checked_elements(shape, "mosssfx tensor " + name);
        std::vector<uint16_t> w = s.bf16(real, n);
        const std::string layout = e.at("layout").get<std::string>();
        if (layout == "panel64") w = panel64(w, shape.at(0).get<size_t>(), shape.at(1).get<size_t>());
        else if (layout != "rows" && layout != "plain") throw std::runtime_error("mosssfx: " + name + " has the unknown layout " + layout);
        f.write(e.at("offset").get<uint64_t>(), w.data(), n * 2);
    });
    f.close();
}

void pack_into(const gguf::File& g, const json& bundle, const fs::path& dir) {
    const Source s(g);
    const json& files = bundle.at("gguf").at("files");
    write_dit(s, bundle, dir / "transformer.bin.part");
    const std::vector<float> host = host_floats(s, bundle);
    npu_cache::write_all(dir / "transformer_host.bin.part", host.data(), host.size() * 4);
    {
        const std::vector<uint16_t> p = fill_params(s, bundle);
        npu_cache::write_all(dir / "params.bin.part", p.data(), p.size() * 2);
    }
    write_text(s, bundle.at("text"), dir / "text_encoder.bin.part", files.at("text_encoder.bin").get<uint64_t>());
    {
        const size_t rows = files.at("rope.bin").get<size_t>() / (H * 2);
        const std::vector<uint16_t> r = mosssfx::rope_table(rows);
        npu_cache::write_all(dir / "rope.bin.part", r.data(), r.size() * 2);
    }
    {
        // MOD and DT of the schedules' step count (the engine writes them again for a request's)
        const json& mod = bundle.at("mod");
        const int steps = bundle.at("gguf").at("schedule_steps").get<int>();
        const std::vector<float> sig = mosssfx::sigmas(steps, bundle.at("scheduler").at("shift").get<float>());
        const json& index = bundle.at("host");
        zimage::HostTensors ht{host.data(), host.size(), &index};
        const std::vector<uint16_t> m = mosssfx::mod_params(ht, mod, sig, steps);
        const std::string mname = "mod_" + std::to_string(steps) + ".bin", dname = "dt_" + std::to_string(steps) + ".bin";
        if (m.size() * 2 != files.at(mname).get<size_t>()) throw std::runtime_error("mosssfx: MOD is not its file's size");
        npu_cache::write_all(dir / (mname + ".part"), m.data(), m.size() * 2);
        const size_t el = mod.at("element").get<size_t>(), slot = mod.at("dt_slot_bytes").get<size_t>() / 2;
        std::vector<uint16_t> dt(static_cast<size_t>(steps) * slot, 0);
        for (int st = 0; st < steps; ++st) {
            const float d = sig[st + 1] - sig[st];
            std::memcpy(dt.data() + st * slot + el, &d, 4);
        }
        npu_cache::write_all(dir / (dname + ".part"), dt.data(), dt.size() * 2);
    }
    {
        const std::vector<char> tok = g.file("tokenizer.json");
        npu_cache::write_all(dir / "tokenizer.json.part", tok.data(), tok.size());
    }
}

}  // namespace

std::string family_of(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& reason) {
        if (why) *why = reason;
        return std::string();
    };
    if (g.string_or("general.architecture", "") != "audiocpp" ||
        g.string_or("audiocpp.model_spec.family", "") != "moss_soundeffect")
        return no("it is not an audio.cpp MOSS-SoundEffect file");
    if (!g.has_file("config.json") || !g.has_file("tokenizer.json")) return no("it has no config.json or tokenizer.json");
    const std::vector<char> text = g.file("config.json");
    const json c = json::parse(text.begin(), text.end(), nullptr, false);
    if (!c.is_object()) return no("its config.json does not parse");
    try {
        const json& d = c.at("transformer");
        const json& t = c.at("text_encoder");
        const json& v = c.at("vae");
        const bool ok = c.at("sample_rate").get<int>() == 48000 && c.at("max_duration_sec").get<int>() == 30 &&
                        d.at("dim").get<int>() == 1536 && d.at("num_layers").get<int>() == 30 &&
                        d.at("num_heads").get<int>() == 12 && d.at("ffn_dim").get<int>() == 8960 &&
                        d.at("in_dim").get<int>() == 128 && d.at("out_dim").get<int>() == 128 &&
                        d.at("text_dim").get<int>() == 2048 && d.at("freq_dim").get<int>() == 256 &&
                        d.at("patch_size") == json::array({1}) && !d.at("has_image_input").get<bool>() &&
                        t.at("hidden_size").get<int>() == 2048 && t.at("num_hidden_layers").get<int>() == 28 &&
                        t.at("num_attention_heads").get<int>() == 16 && t.at("num_key_value_heads").get<int>() == 8 &&
                        t.at("head_dim").get<int>() == 128 && t.at("intermediate_size").get<int>() == 6144 &&
                        v.at("latent_dim").get<int>() == 128 && v.at("decoder_dim").get<int>() == 2048 &&
                        v.at("decoder_rates") == json::array({8, 5, 4, 3, 2});
        if (!ok) return no("its shape is not MOSS-SoundEffect v2's (the kernel set's)");
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not MOSS-SoundEffect v2's: ") + e.what());
    }
    if (!g.has_tensor("dit/blocks.29.ffn.2.weight") || !g.has_tensor("text_encoder/model.layers.27.mlp.down_proj.weight") ||
        !g.has_tensor("vae/decoder.model.7.weight"))
        return no("it is not a whole MOSS-SoundEffect v2 file (DiT, text encoder, DAC decoder)");
    return "MOSS-SoundEffect-v2-NPU2";
}

fs::path ensure_cache(const std::shared_ptr<const gguf::File>& g, const json& bundle) {
    std::map<std::string, uint64_t> files;
    for (const auto& [name, bytes] : bundle.at("gguf").at("files").items()) files[name] = bytes.get<uint64_t>();
    const json key = npu_cache::key_of(*g, kPackFormat, bundle.at("family").get<std::string>(),
                                       bundle.at("layout").get<std::string>(), files);
    return npu_cache::ensure(*g, key, [&](const fs::path& dir) { pack_into(*g, bundle, dir); }, {"tokenizer.json"});
}

}  // namespace open_diffusion::mosssfx_pack

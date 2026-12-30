// The speech generators' layers on the NPU: the OmniVoice-NPU2 kernel set (kernels/open_kernels/speech_pipeline.py),
// its weights packed from audio.cpp's GGUF into the cache beside the file at the first load. See speech_impl.hpp.
//
// The kernel set has a configuration per bucket of rows (512 to 2560): its ELF (one hardware context) and its schedule,
// whose programs are "first" (layer 0's input norm) and "layer" (one layer's ops: q|k|v, the q and k norms with RoPE,
// attention op 1 and op 2, o, the residual and post norm, gate|up, down, the residual and the next norm). A pass binds
// the layer program once per layer, with that layer's weights ("w:<name>" at layer j's offset in transformer.bin) and
// parameter runs ("p:in" / "post" / "qk" / "kk" of layer j, "p:next" the next layer's input norm or the final norm).
// Attention op 2's views are shifted per request (its queries from row a, its keys from row ka) and both ops' valid key
// counts are heads ("fa:vl<n>") run before them. The host writes X (the embeddings, bf16) and reads Zn (the hidden
// states after the final norm, bf16) of the rows it asked for. One configuration is open at a time.
//
// The packing is speech_pipeline.py's layer_weights and fill_params: Reverb's 12 q / 6 kv heads and MLP 2048 padded
// with zero weights to OmniVoice's 16 / 8 and 3072, dit_gemm's bfp16 (npu_cache::pack_b).
#include "speech_impl.hpp"
#include "speech.hpp"

#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "npu_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_elf.h"
#include "xrt/experimental/xrt_ext.h"
#include "xrt/experimental/xrt_kernel.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

constexpr const char* kPackFormat = "strixflow-speech-pack-v1";
constexpr const char* kFlexFormat = "tensorstack-flex-kernels-v1";
constexpr size_t kKernelThreads = 16;
constexpr size_t kMaxStretchesInFlight = 32;
constexpr uint32_t kPriority = 0x180;

bool timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRIXFLOW_TIMING");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// ---- the packing (speech_pipeline.py layer_weights, fill_params)

struct Plan {
    size_t H = 1024, heads = 16, kv_heads = 8, hd = 128, q = 2048, qkv_ld = 4096, k_col = 2048, v_col = 3072, mlp = 3072;
    size_t el = 1024, norm_par = 2, qk_par = 4, layer_bytes = 0, params_bytes = 0, max_layers = 28;
    json weights, params;
};

Plan plan_of(const json& b) {
    Plan p;
    p.H = b.at("hidden").get<size_t>();
    p.heads = b.at("heads").get<size_t>();
    p.kv_heads = b.at("kv_heads").get<size_t>();
    p.hd = b.at("head_dim").get<size_t>();
    p.q = p.heads * p.hd;
    p.qkv_ld = b.at("qkv_ld").get<size_t>();
    p.k_col = b.at("k_col").get<size_t>();
    p.v_col = b.at("v_col").get<size_t>();
    p.mlp = b.at("mlp").get<size_t>();
    p.el = b.at("element").get<size_t>();
    p.norm_par = b.at("norm_par").get<size_t>();
    p.qk_par = b.at("qk_par").get<size_t>();
    p.layer_bytes = b.at("layer_bytes").get<size_t>();
    p.params_bytes = b.at("params_bytes").get<size_t>();
    p.max_layers = b.at("max_layers").get<size_t>();
    p.weights = b.at("layer_weights");
    p.params = b.at("params");
    if (p.H != 1024 || p.hd != 128 || p.el != p.H || p.qkv_ld != p.q + 2 * p.kv_heads * p.hd)
        throw std::runtime_error("speech: the kernel set's model_bundle.json is not this library's plan");
    return p;
}

// Layer j's weight `name` [K, N] float32 from the GGUF, in the plan's slots.
std::vector<float> layer_weight(const gguf::File& g, const Dims& d, const Plan& p, size_t j, const std::string& name,
                                size_t K, size_t N) {
    const std::string pre = "weights/llm.layers." + std::to_string(j) + ".";
    const size_t D = d.dim, hd = d.head_dim, qd = d.heads * hd, kvd = d.kv_heads * hd, F = d.ffn;
    std::vector<float> out(K * N, 0.f);
    if (name == "qkv") {
        const std::vector<float> q = g.floats(pre + "self_attn.q_proj.weight", qd * D);
        const std::vector<float> k = g.floats(pre + "self_attn.k_proj.weight", kvd * D);
        const std::vector<float> v = g.floats(pre + "self_attn.v_proj.weight", kvd * D);
        for (size_t kk = 0; kk < D; ++kk) {
            float* row = out.data() + kk * N;
            for (size_t n = 0; n < qd; ++n) row[n] = q[n * D + kk];
            for (size_t n = 0; n < kvd; ++n) row[p.k_col + n] = k[n * D + kk], row[p.v_col + n] = v[n * D + kk];
        }
    } else if (name == "o") {
        const std::vector<float> o = g.floats(pre + "self_attn.o_proj.weight", D * qd);
        for (size_t kk = 0; kk < qd; ++kk)
            for (size_t n = 0; n < D; ++n) out[kk * N + n] = o[n * qd + kk];
    } else if (name == "ffin") {
        // gate | up interleaved 64 | 64 per 128 columns (dit_gemm's SwiGLU epilogue)
        const std::vector<float> gate = g.floats(pre + "mlp.gate_proj.weight", F * D), up = g.floats(pre + "mlp.up_proj.weight", F * D);
        for (size_t m = 0; m < F; ++m) {
            const size_t cg = (m / 64) * 128 + m % 64, cu = cg + 64;
            for (size_t kk = 0; kk < D; ++kk) {
                out[kk * N + cg] = gate[m * D + kk];
                out[kk * N + cu] = up[m * D + kk];
            }
        }
    } else if (name == "ffout") {
        const std::vector<float> down = g.floats(pre + "mlp.down_proj.weight", D * F);
        for (size_t m = 0; m < F; ++m)
            for (size_t n = 0; n < D; ++n) out[m * N + n] = down[n * F + m];
    } else {
        throw std::runtime_error("speech: the bundle names a weight the packer does not know: " + name);
    }
    return out;
}

void put_f32(std::vector<uint16_t>& v, size_t at, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    v[at] = static_cast<uint16_t>(u & 0xFFFF);
    v[at + 1] = static_cast<uint16_t>(u >> 16);
}

std::vector<uint16_t> fill_params(const gguf::File& g, const Dims& d, const Plan& p) {
    std::vector<uint16_t> out(p.params_bytes / 2, 0);
    const size_t el = p.el;
    const auto run = [&](const std::string& name, const std::vector<uint16_t>& vec) {
        const size_t off = p.params.at(name).at(0).get<size_t>() / 2, nb = p.params.at(name).at(1).get<size_t>() / 2;
        if (vec.size() + 2 * el != nb || off + nb > out.size()) throw std::runtime_error("speech: PARAMS' run " + name + " does not fit");
        std::copy(vec.begin(), vec.end(), out.begin() + static_cast<std::ptrdiff_t>(off + el));
    };
    const auto norm = [&](const std::vector<float>& w) {
        std::vector<uint16_t> v(p.norm_par * el, 0);
        for (size_t i = 0; i < w.size(); ++i) v[el + i] = cpu_text::to_bf16(w[i]);
        return v;
    };
    // the RoPE tables: BIT[k] = cos[64], sin[64] of 2^k f_i, f_i Qwen3's float32 inv_freq
    std::vector<float> tab(13 * 128);
    for (int k = 0; k < 13; ++k)
        for (size_t i = 0; i < 64; ++i) {
            const float f = 1.0f / std::pow(static_cast<float>(d.theta), static_cast<float>(2 * i) / 128.0f);
            tab[static_cast<size_t>(k) * 128 + i] = static_cast<float>(std::cos(std::ldexp(1.0, k) * static_cast<double>(f)));
            tab[static_cast<size_t>(k) * 128 + 64 + i] = static_cast<float>(std::sin(std::ldexp(1.0, k) * static_cast<double>(f)));
        }
    const auto qk = [&](const std::vector<float>& w) {
        std::vector<uint16_t> v(p.qk_par * el, 0);
        for (size_t i = 0; i < 128; ++i) v[i] = v[128 + i] = cpu_text::to_bf16(w[i]);
        for (size_t i = 0; i < tab.size(); ++i) put_f32(v, 256 + 2 * i, tab[i]);
        return v;
    };
    const std::string w = "weights/llm.";
    for (size_t j = 0; j < d.layers; ++j) {
        const std::string pre = w + "layers." + std::to_string(j) + ".";
        const std::string s = std::to_string(j);
        run("in" + s, norm(g.floats(pre + "input_layernorm.weight", d.dim)));
        run("post" + s, norm(g.floats(pre + "post_attention_layernorm.weight", d.dim)));
        run("qk" + s, qk(g.floats(pre + "self_attn.q_norm.weight", d.head_dim)));
        run("kk" + s, qk(g.floats(pre + "self_attn.k_norm.weight", d.head_dim)));
    }
    run("fin", norm(g.floats(w + "norm.weight", d.dim)));
    return out;
}

void pack_into(const gguf::File& g, const Dims& d, const Plan& p, const fs::path& dir) {
    // transformer.bin: layer by layer, each weight at its table's offset
    {
        std::vector<uint8_t> file(d.layers * p.layer_bytes, 0);
        std::vector<std::pair<size_t, std::string>> jobs;
        for (size_t j = 0; j < d.layers; ++j)
            for (auto& [name, e] : p.weights.items()) jobs.emplace_back(j, name);
        npu_cache::parallel_for(jobs.size(), [&](size_t i) {
            const auto& [j, name] = jobs[i];
            const json& e = p.weights.at(name);
            const size_t K = e.at("K").get<size_t>(), N = e.at("N").get<size_t>(), off = e.at("offset").get<size_t>();
            if (K * N * 9 / 8 != e.at("bytes").get<size_t>() || off + K * N * 9 / 8 > p.layer_bytes)
                throw std::runtime_error("speech: the bundle's table of " + name + " is not its packing's");
            const std::vector<float> w = layer_weight(g, d, p, j, name, K, N);
            npu_cache::pack_b(w.data(), K, N, file.data() + j * p.layer_bytes + off);
        });
        npu_cache::write_all(dir / "transformer.bin.part", file.data(), file.size());
    }
    const std::vector<uint16_t> params = fill_params(g, d, p);
    npu_cache::write_all(dir / "params.bin.part", params.data(), params.size() * 2);
}

// ---- the runner

class NpuBackend final : public Backend {
public:
    NpuBackend(const gguf::File& g, const Dims& d, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device)
        : d_(d), kernels_(std::move(kernels)) {
        const auto t0 = std::chrono::steady_clock::now();
        manifest_ = kernels_->json("flex_kernels.json");
        bundle_ = kernels_->json("model_bundle.json");
        plan_ = plan_of(bundle_);
        if (bundle_.at("layout") != manifest_.at("layout"))
            throw std::runtime_error("speech: " + kernels_->describe() + "'s model_bundle.json is not its kernels' layout");
        if (d.layers > plan_.max_layers || d.heads > plan_.heads || d.kv_heads > plan_.kv_heads || d.ffn > plan_.mlp)
            throw std::runtime_error("speech: the generator does not fit the kernel set");
        for (auto& [k, v] : manifest_.at("buckets").items()) buckets_.push_back(std::stoi(k));
        std::sort(buckets_.begin(), buckets_.end());
        // the cache: packed at the first load
        const std::map<std::string, uint64_t> files = {{"transformer.bin", d.layers * plan_.layer_bytes},
                                                       {"params.bin", plan_.params_bytes}};
        const json key = npu_cache::key_of(g, kPackFormat, std::string(kKernelFamily) + "/" + d.model,
                                           bundle_.at("layout").get<std::string>(), files);
        const fs::path dir = npu_cache::ensure(g, key, [&](const fs::path& out) { pack_into(g, d, plan_, out); });
        if (timing()) std::fprintf(stderr, "  timing speech: the cache %s, %.2f s\n", path_utf8(dir).c_str(), since(t0));
        // the device's buffers: the weights and PARAMS, shared by the configurations
        const auto t1 = std::chrono::steady_clock::now();
        dev_ = device ? *device : xrt::device(0u);
        weights_ = alloc(d.layers * plan_.layer_bytes, true);
        read(dir / "transformer.bin", weights_);
        params_ = alloc(plan_.params_bytes, true);
        read(dir / "params.bin", params_);
        if (timing()) std::fprintf(stderr, "  timing speech: weights on the device, %.2f s\n", since(t1));
    }

    size_t max_rows() const override { return buckets_.empty() ? 0 : static_cast<size_t>(buckets_.back()); }
    bool npu() const override { return true; }

    void run(const Pass& p) override {
        const size_t rows = p.a + p.b;
        int M = 0;
        for (int b : buckets_)
            if (static_cast<size_t>(b) >= rows) {
                M = b;
                break;
            }
        if (!M) throw std::runtime_error("speech: " + std::to_string(rows) + " rows are more than the kernel set's buckets hold");
        if (p.bias != 0.f) throw std::runtime_error("speech: the NPU's attention has no key bias");
        if (p.va > static_cast<size_t>(M) || p.vb > static_cast<size_t>(M) || p.ka + p.vb > 2 * static_cast<size_t>(M) || p.a > static_cast<size_t>(M))
            throw std::runtime_error("speech: a pass's attention does not fit its bucket");
        Config& c = open(M);
        bind(c, p);
        // X: the embeddings in bf16, zero past them
        {
            Buf& x = c.bufs.at("X");
            auto* dst = x.bo.map<uint16_t*>();
            const size_t D = d_.dim;
            for (size_t i = 0; i < rows * D; ++i) dst[i] = cpu_text::to_bf16(p.x[i]);
            std::memset(dst + rows * D, 0, (static_cast<size_t>(M) - rows) * D * 2);
            x.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        const auto t0 = std::chrono::steady_clock::now();
        execute(c);
        npu_s_ += since(t0);
        Buf& zn = c.bufs.at("Zn");
        zn.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        const uint16_t* src = zn.bo.map<const uint16_t*>();
        const std::vector<size_t>& want = *p.rows;
        for (size_t i = 0; i < want.size(); ++i)
            for (size_t e = 0; e < d_.dim; ++e) p.out[i * d_.dim + e] = cpu_text::bf16_to_f32(src[want[i] * d_.dim + e]);
    }

private:
    struct Buf {
        xrt::bo bo;
        size_t bytes = 0;
        std::map<std::pair<size_t, size_t>, xrt::bo> views;
    };
    struct Arg {
        std::string buf;                    // a buffer, "W" (the weights) or "PARAMS"
        size_t off = 0, n = 0;
        char shift = 0;                     // 'q': + a rows, 'k': + ka rows
        size_t row_bytes = 0;
    };
    struct Op {
        int set = 0;
        std::string stream;
        std::vector<Arg> args;
        xrt::run run;
        int head = 0;                       // 1: valid keys va, 2: vb
        int head_value = -1;
        std::optional<xrt::run> pre;
    };
    struct Config {
        int M = 0;
        json sched;
        xrt::elf elf;
        xrt::hw_context ctx;
        std::map<std::string, xrt::ext::kernel> kern;
        std::vector<std::string> set_names;
        std::map<std::string, int> set_index;
        std::vector<std::array<xrt::ext::kernel*, 2>> cfg_kernel;
        std::vector<std::array<std::deque<xrt::run>, 2>> cfg_runs;
        int flip = 0;
        std::map<std::string, Buf> bufs;
        std::vector<Op> ops;
        size_t bound_a = SIZE_MAX, bound_ka = SIZE_MAX;
    };

    // direct_read: whole pages, for read()
    Buf alloc(size_t bytes, bool direct_read = false) {
        const size_t held = direct_read ? (bytes + 4095) / 4096 * 4096 : bytes;
        Buf b;
        b.bo = xrt::ext::bo(dev_, held);
        b.bytes = bytes;
        std::memset(b.bo.map<void*>(), 0, held);
        // written back at once: a zero that leaves the CPU's cache later lands on what the NPU has put there meanwhile
        if (!direct_read) b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return b;
    }

    static void read(const fs::path& f, Buf& b) {
        std::error_code ec;
        const auto size = fs::file_size(f, ec);
        if (ec || size < b.bytes) throw std::runtime_error("speech: cannot read " + path_utf8(f));
        cpu_text::read_file(f, 0, b.bytes, b.bo.map<char*>(), 4);
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    static xrt::bo& view(Buf& b, size_t off, size_t n, const std::string& what) {
        if (off == 0 && (n == 0 || n == b.bytes)) return b.bo;
        if (n == 0) n = b.bytes - off;
        if (off > b.bytes || n > b.bytes - off) throw std::runtime_error("speech: a view past the end of " + what);
        const auto key = std::make_pair(off, n);
        auto it = b.views.find(key);
        if (it == b.views.end()) it = b.views.emplace(key, xrt::bo(b.bo, n, off)).first;
        return it->second;
    }

    Buf& buffer(Config& c, const std::string& name) {
        if (name == "W") return weights_;
        if (name == "PARAMS") return params_;
        return c.bufs.at(name);
    }

    void make_kernels(Config& c, const std::vector<std::string>& names) {
        std::vector<std::string> todo;
        for (const auto& n : names)
            if (!c.kern.count(n) && std::find(todo.begin(), todo.end(), n) == todo.end()) todo.push_back(n);
        std::vector<std::optional<xrt::ext::kernel>> made(todo.size());
        std::atomic<size_t> next{0};
        const auto work = [&]() {
            for (size_t i = next++; i < todo.size(); i = next++) made[i].emplace(c.ctx, todo[i]);
        };
        std::vector<std::future<void>> workers;
        for (size_t i = 0; i < std::min(kKernelThreads, todo.size()); ++i) workers.push_back(std::async(std::launch::async, work));
        for (auto& w : workers) w.wait();
        for (auto& w : workers) w.get();
        for (size_t i = 0; i < todo.size(); ++i) c.kern.emplace(todo[i], std::move(*made[i]));
    }

    xrt::ext::kernel& kernel(Config& c, const std::string& name) {
        auto it = c.kern.find(name);
        if (it == c.kern.end()) it = c.kern.emplace(name, xrt::ext::kernel(c.ctx, name)).first;
        return it->second;
    }

    Config& open(int M) {
        if (config_ && config_->M == M) return *config_;
        const auto t0 = std::chrono::steady_clock::now();
        config_.reset();
        auto cp = std::make_unique<Config>();
        Config& c = *cp;
        c.M = M;
        const json& b = manifest_.at("buckets").at(std::to_string(M));
        c.sched = kernels_->json(b.at("schedule").get<std::string>());
        if (c.sched.value("model", std::string()) != "speech" || c.sched.value("rows", 0) != M)
            throw std::runtime_error("speech: the schedule of bucket " + std::to_string(M) + " is not a speech schedule");
        {
            const std::vector<char> bytes = kernels_->bytes(b.at("elf").get<std::string>());
            c.elf = xrt::elf(bytes.data(), bytes.size());
        }
        c.ctx = xrt::hw_context(dev_, c.elf, {{"priority", kPriority}}, xrt::hw_context::access_mode::shared);
        for (const auto& s : manifest_.at("sets")) {
            c.set_index[s.get<std::string>()] = static_cast<int>(c.set_names.size());
            c.set_names.push_back(s.get<std::string>());
        }
        std::vector<std::string> names;
        for (const auto& s : c.set_names) {
            const json& cf = manifest_.at("cfg").at(s);
            names.push_back(cf.at(0).get<std::string>());
            names.push_back(cf.at(1).get<std::string>());
        }
        const json& progs = c.sched.at("programs");
        for (const char* pn : {"first", "layer"})
            for (const auto& o : progs.at(pn)) names.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
        make_kernels(c, names);
        for (size_t i = 0; i < c.set_names.size(); ++i) c.cfg_kernel.push_back({&c.kern.at(names[2 * i]), &c.kern.at(names[2 * i + 1])});
        c.cfg_runs.resize(c.set_names.size());
        for (auto& [name, bytes] : c.sched.at("buffers").items())
            if (name != "PARAMS") c.bufs.emplace(name, alloc(bytes.get<size_t>()));
        if (c.sched.at("buffers").at("PARAMS").get<size_t>() != params_.bytes)
            throw std::runtime_error("speech: the schedule's PARAMS is not the bundle's");
        const json& rb = c.sched.at("row_bytes");
        // the ops: first, then the layer program per layer
        const auto make = [&](const json& o, size_t layer) {
            Op op;
            op.set = c.set_index.at(o.at(0).get<std::string>());
            op.stream = o.at(1).get<std::string>();
            const json& extra = o.at(3);
            const json shift = extra.value("shift", json::array());
            if (extra.contains("heads")) op.head = extra.at("heads").at("vl").get<std::string>() == "a" ? 1 : 2;
            size_t i = 0;
            for (const auto& a : o.at(2)) {
                Arg arg;
                const std::string name = a.at(0).get<std::string>();
                if (name.rfind("w:", 0) == 0) {
                    const json& e = plan_.weights.at(name.substr(2));
                    arg.buf = "W";
                    arg.off = layer * plan_.layer_bytes + e.at("offset").get<size_t>();
                    arg.n = e.at("bytes").get<size_t>();
                } else if (name.rfind("p:", 0) == 0) {
                    std::string run = name.substr(2);
                    run = run == "next" ? (layer + 1 < d_.layers ? "in" + std::to_string(layer + 1) : std::string("fin"))
                                        : run + std::to_string(layer);
                    arg.buf = "PARAMS";
                    arg.off = plan_.params.at(run).at(0).get<size_t>();
                    arg.n = plan_.params.at(run).at(1).get<size_t>();
                } else {
                    arg.buf = name;
                    arg.off = a.at(1).get<size_t>();
                    arg.n = a.at(2).get<size_t>();
                    if (i < shift.size()) {
                        const std::string sh = shift.at(i).get<std::string>();
                        if (!sh.empty()) {
                            arg.shift = sh[0];
                            arg.row_bytes = rb.at(name).get<size_t>();
                        }
                    }
                }
                op.args.push_back(arg);
                ++i;
            }
            op.run = xrt::run(kernel(c, c.set_names[static_cast<size_t>(op.set)] + ":" + op.stream));
            int k = 0;
            for (const Arg& a : op.args) op.run.set_arg(k++, view(buffer(c, a.buf), a.off, a.n, a.buf));
            c.ops.push_back(std::move(op));
        };
        for (const auto& o : progs.at("first")) make(o, 0);
        for (size_t j = 0; j < d_.layers; ++j)
            for (const auto& o : progs.at("layer")) make(o, j);
        if (timing())
            std::fprintf(stderr, "  timing speech: bucket %d opened (%zu ops), %.2f s\n", M, c.ops.size(), since(t0));
        config_ = std::move(cp);
        return *config_;
    }

    // op 2's views at rows a and ka, the heads of both ops' valid keys
    void bind(Config& c, const Pass& p) {
        const bool views = c.bound_a != p.a || c.bound_ka != p.ka;
        const std::string pattern = manifest_.at("heads").at("vl").get<std::string>();
        const auto head_name = [&](int v) {
            std::string name = pattern;
            name.replace(name.find("{n}"), 3, std::to_string(v));
            return name;
        };
        std::vector<std::string> heads;
        for (Op& op : c.ops) {
            if (op.head == 0) continue;
            const int v = static_cast<int>(op.head == 1 ? p.va : p.vb);
            if (v != op.head_value && v >= 1) heads.push_back(head_name(v));
        }
        if (!heads.empty()) make_kernels(c, heads);
        for (Op& op : c.ops) {
            if (op.head != 0) {
                const int v = static_cast<int>(op.head == 1 ? p.va : p.vb);
                if (v < 1) throw std::runtime_error("speech: an attention op with no keys");
                if (v != op.head_value) {
                    op.pre.emplace(xrt::run(c.kern.at(head_name(v))));
                    op.head_value = v;
                }
            }
            if (!views) continue;
            int k = 0;
            for (const Arg& a : op.args) {
                if (a.shift) {
                    const size_t rows = a.shift == 'q' ? p.a : p.ka;
                    op.run.set_arg(k, view(buffer(c, a.buf), a.off + rows * a.row_bytes, a.n, a.buf));
                }
                ++k;
            }
        }
        c.bound_a = p.a;
        c.bound_ka = p.ka;
    }

    // Every op in order: a stretch is a set's configure run and the ops after it on that set, as one runlist.
    void execute(Config& c) {
        struct Stretch {
            xrt::runlist list;
            int set = -1, v = 0;
            size_t cfg = 0;
        };
        std::vector<std::array<std::vector<size_t>, 2>> free(c.set_names.size());
        for (size_t s = 0; s < free.size(); ++s)
            for (int v = 0; v < 2; ++v)
                for (size_t i = c.cfg_runs[s][v].size(); i-- > 0;) free[s][v].push_back(i);
        std::deque<Stretch> inflight;
        std::optional<Stretch> open;
        auto wait_oldest = [&] {
            Stretch s = std::move(inflight.front());
            inflight.pop_front();
            try {
                s.list.wait();
            } catch (const xrt::runlist::command_error& e) {
                throw std::runtime_error("speech: an op failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
            }
            free[s.set][s.v].push_back(s.cfg);
        };
        auto close = [&] {
            if (!open) return;
            if (inflight.size() >= kMaxStretchesInFlight) wait_oldest();
            open->list.execute();
            inflight.push_back(std::move(*open));
            open.reset();
        };
        try {
            for (auto& op : c.ops) {
                if (!open || op.set != open->set) {
                    close();
                    open = Stretch{xrt::runlist(c.ctx)};
                    const int v = c.flip;
                    c.flip ^= 1;
                    auto& pool = c.cfg_runs[static_cast<size_t>(op.set)][v];
                    auto& fr = free[static_cast<size_t>(op.set)][v];
                    size_t i = pool.size();
                    if (fr.empty()) pool.emplace_back(*c.cfg_kernel[static_cast<size_t>(op.set)][v]);
                    else i = fr.back(), fr.pop_back();
                    open->list.add(pool[i]);
                    open->set = op.set;
                    open->v = v;
                    open->cfg = i;
                }
                if (op.pre) open->list.add(*op.pre);
                open->list.add(op.run);
            }
            close();
            while (!inflight.empty()) wait_oldest();
        } catch (...) {
            for (auto& s : inflight) {
                try {
                    s.list.wait();
                } catch (...) {
                }
            }
            throw;
        }
    }

    Dims d_;
    std::shared_ptr<const KernelStore> kernels_;
    json manifest_, bundle_;
    Plan plan_;
    std::vector<int> buckets_;
    xrt::device dev_;
    Buf weights_, params_;
    std::unique_ptr<Config> config_;
    double npu_s_ = 0;
};

}  // namespace

std::shared_ptr<const KernelStore> find_kernels(const std::string& kernels_dir, std::string* why) {
    std::shared_ptr<const KernelStore> k;
    if (!kernels_dir.empty()) {
        k = folder_kernels(fs::u8path(kernels_dir));
    } else {
        k = embedded_kernels(kKernelFamily, why);
        if (!k) return nullptr;
    }
    if (!k->exists("flex_kernels.json") || !k->exists("model_bundle.json")) {
        *why = k->describe() + " has no flex_kernels.json or model_bundle.json";
        return nullptr;
    }
    const json m = k->json("flex_kernels.json");
    if (m.value("format", std::string()) != kFlexFormat || m.value("family", std::string()) != kKernelFamily ||
        !m.value("complete", false)) {
        *why = k->describe() + " is not a complete " + kKernelFamily + " kernel set";
        return nullptr;
    }
    return k;
}

std::unique_ptr<Backend> make_npu_backend(const gguf::File& g, const Dims& d, std::shared_ptr<const KernelStore> kernels,
                                          const flm_rt::device* device) {
    return std::make_unique<NpuBackend>(g, d, std::move(kernels), device);
}

}  // namespace open_diffusion::speech

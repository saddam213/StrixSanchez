// YuE2's NPU parts (music_yue2_npu.hpp): the packing of the GGUF's layers for the YuE2-NPU2 kernel set
// (yue2_pipeline.py's layer_weights and fill_params) and the NAR's runner.
//
// A configuration per bucket of M rows (512 to 8192): its ELF (one hardware context) and schedule, whose programs are
// "first" (layer 0's input norm) and "layer" (q; k|v into the layer's KV at row P; the q / k norms with RoPE; the
// attention over KV's rows [0, P + R); o; the residual and post norm; gate|up; down; the residual and the next norm). A
// layer binds the program with its weights ("w:<name>" at layer j's offset in nar.bin), its parameter runs ("p:in" /
// "post" / "qk" of layer j, "p:next" the next layer's input norm or model.norm) and its own KV buffer (the schedule's
// "per_layer"). Per song the host writes the context's keys and values into every layer's KV rows [0, P), shifts the
// views marked "p" by P rows and runs the attention's valid-keys head ("fa:vl<P + R>") before it. The host writes X (bf16)
// and reads Zn (the rows after model.norm, bf16). One configuration is open at a time.
//
// RoPE: the rows are at positions r on the NPU (dit_ew's tok0 0), P + r on the CPU; the context's keys come from the
// AR's cache rotated at their positions j, and are turned back by P here (in double), so a score sees P + r - j as on
// the CPU.
//
// The NPU lock (npu_lock.hpp) is taken here, for as long as the device works: the weights' way to the device, a song's
// bucket and context (begin), each evaluation (run), and what lets go of buffers or of the hardware context (end, the
// destructor). The request holds none, so a chat in another process gets its tokens between two evaluations.
#include "music_yue2_npu.hpp"

#include "cpu_text.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "npu_cache.hpp"
#include "npu_lock.hpp"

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

namespace open_diffusion::music::yue2npu {

namespace {

constexpr const char* kPackFormat = "strixflow-yue2-pack-v1";
constexpr const char* kBundleFormat = "strixflow-yue2-bundle-v1";
constexpr const char* kFlexFormat = "tensorstack-flex-kernels-v1";
constexpr size_t kKernelThreads = 16;
constexpr size_t kMaxStretchesInFlight = 32;
constexpr uint32_t kPriority = 0x180;
constexpr size_t kD = 2048, kHeads = 16, kKvHeads = 8, kHd = 128, kFfn = 6144, kLayers = 28;
constexpr double kTheta = 1000000.0;
const std::string kLayerPrefix = "model_weights/model.layers.";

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

// Layer j's weight `name` [K, N] float32 from the GGUF (the NAR's nar_* or the AR's), yue2_pipeline.layer_weights
std::vector<float> layer_weight(const gguf::File& g, size_t j, bool nar, const std::string& name, size_t K, size_t N) {
    const std::string pre = kLayerPrefix + std::to_string(j) + ".";
    const std::string a = nar ? "nar_self_attn." : "self_attn.", m = nar ? "nar_mlp." : "mlp.";
    const size_t D = kD, qd = kHeads * kHd, kvd = kKvHeads * kHd, F = kFfn;
    std::vector<float> out(K * N, 0.f);
    if (name == "q") {
        const std::vector<float> q = g.floats(pre + a + "q_proj.weight", qd * D);
        for (size_t kk = 0; kk < D; ++kk)
            for (size_t n = 0; n < qd; ++n) out[kk * N + n] = q[n * D + kk];
    } else if (name == "kv") {
        const std::vector<float> k = g.floats(pre + a + "k_proj.weight", kvd * D), v = g.floats(pre + a + "v_proj.weight", kvd * D);
        for (size_t kk = 0; kk < D; ++kk)
            for (size_t n = 0; n < kvd; ++n) out[kk * N + n] = k[n * D + kk], out[kk * N + kvd + n] = v[n * D + kk];
    } else if (name == "o") {
        const std::vector<float> o = g.floats(pre + a + "o_proj.weight", D * qd);
        for (size_t kk = 0; kk < qd; ++kk)
            for (size_t n = 0; n < D; ++n) out[kk * N + n] = o[n * qd + kk];
    } else if (name == "ffin") {
        // gate | up interleaved 64 | 64 per 128 columns (dit_gemm's SwiGLU epilogue)
        const std::vector<float> gate = g.floats(pre + m + "gate_proj.weight", F * D), up = g.floats(pre + m + "up_proj.weight", F * D);
        for (size_t mm = 0; mm < F; ++mm) {
            const size_t cg = (mm / 64) * 128 + mm % 64, cu = cg + 64;
            for (size_t kk = 0; kk < D; ++kk) {
                out[kk * N + cg] = gate[mm * D + kk];
                out[kk * N + cu] = up[mm * D + kk];
            }
        }
    } else if (name == "ffout") {
        const std::vector<float> down = g.floats(pre + m + "down_proj.weight", D * F);
        for (size_t mm = 0; mm < F; ++mm)
            for (size_t n = 0; n < D; ++n) out[mm * N + n] = down[n * F + mm];
    } else {
        throw std::runtime_error("yue2: the bundle names a weight the packer does not know: " + name);
    }
    return out;
}

void put_f32(std::vector<uint16_t>& v, size_t at, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    v[at] = static_cast<uint16_t>(u & 0xFFFF);
    v[at + 1] = static_cast<uint16_t>(u >> 16);
}

// The angle a position per pair: cpu_decoder.hpp's (Qwen3's float32 inv_freq of theta 1e6)
std::vector<float> inv_freq() {
    std::vector<float> f(kHd / 2);
    for (size_t i = 0; i < f.size(); ++i)
        f[i] = static_cast<float>(1.0 / std::pow(kTheta, static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(kHd))));
    return f;
}

// PARAMS (yue2_pipeline.fill_params): per layer the input and post norms (shift 0, scale w), the qk run (wq, wk and the
// RoPE tables BIT[k] = cos[64], sin[64] of 2^k f_i), then model.norm
std::vector<uint16_t> fill_params(const gguf::File& g, const json& params, size_t total, size_t el) {
    std::vector<uint16_t> out(total / 2, 0);
    const auto run = [&](const std::string& name, const std::vector<uint16_t>& vec) {
        const size_t off = params.at(name).at(0).get<size_t>() / 2, nb = params.at(name).at(1).get<size_t>() / 2;
        if (vec.size() + 2 * el != nb || off + nb > out.size()) throw std::runtime_error("yue2: PARAMS' run " + name + " does not fit");
        std::copy(vec.begin(), vec.end(), out.begin() + static_cast<std::ptrdiff_t>(off + el));
    };
    const auto norm = [&](const std::vector<float>& w) {
        std::vector<uint16_t> v(2 * el, 0);
        for (size_t i = 0; i < w.size(); ++i) v[el + i] = cpu_text::to_bf16(w[i]);
        return v;
    };
    const std::vector<float> f = inv_freq();
    std::vector<float> tab(13 * 128);
    for (int k = 0; k < 13; ++k)
        for (size_t i = 0; i < 64; ++i) {
            tab[static_cast<size_t>(k) * 128 + i] = static_cast<float>(std::cos(std::ldexp(1.0, k) * static_cast<double>(f[i])));
            tab[static_cast<size_t>(k) * 128 + 64 + i] = static_cast<float>(std::sin(std::ldexp(1.0, k) * static_cast<double>(f[i])));
        }
    for (size_t j = 0; j < kLayers; ++j) {
        const std::string pre = kLayerPrefix + std::to_string(j) + ".", s = std::to_string(j);
        run("in" + s, norm(g.floats(pre + "nar_input_layernorm.weight", kD)));
        run("post" + s, norm(g.floats(pre + "nar_pre_mlp_layernorm.weight", kD)));
        const std::vector<float> wq = g.floats(pre + "nar_self_attn.q_norm.weight", kHd), wk = g.floats(pre + "nar_self_attn.k_norm.weight", kHd);
        std::vector<uint16_t> v(2 * el, 0);
        for (size_t i = 0; i < kHd; ++i) v[i] = cpu_text::to_bf16(wq[i]), v[kHd + i] = cpu_text::to_bf16(wk[i]);
        for (size_t i = 0; i < tab.size(); ++i) put_f32(v, 2 * kHd + 2 * i, tab[i]);
        run("qk" + s, v);
    }
    run("fin", norm(g.floats("model_weights/model.norm.weight", kD)));
    return out;
}

json bundle_of(const KernelStore& kernels) {
    const json manifest = kernels.json("flex_kernels.json");
    json b = kernels.json("model_bundle.json");
    if (b.value("format", std::string()) != kBundleFormat || b.at("layout") != manifest.at("layout"))
        throw std::runtime_error("yue2: " + kernels.describe() + "'s model_bundle.json is not this library's or not its kernels' layout");
    if (b.at("hidden").get<size_t>() != kD || b.at("heads").get<size_t>() != kHeads || b.at("kv_heads").get<size_t>() != kKvHeads ||
        b.at("head_dim").get<size_t>() != kHd || b.at("mlp").get<size_t>() != kFfn || b.at("layers").get<size_t>() != kLayers)
        throw std::runtime_error("yue2: the kernel set's model_bundle.json is not YuE2's shape");
    return b;
}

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
    if (m.value("format", std::string()) != kFlexFormat || m.value("family", std::string()) != kKernelFamily || !m.value("complete", false)) {
        *why = k->describe() + " is not a complete " + kKernelFamily + " kernel set";
        return nullptr;
    }
    return k;
}

Pack ensure_pack(const gguf::File& g, const KernelStore& kernels) {
    const auto t0 = std::chrono::steady_clock::now();
    const json b = bundle_of(kernels);
    Pack p;
    p.table.layer_bytes = b.at("layer_bytes").get<size_t>();
    for (auto& [name, e] : b.at("layer_weights").items()) p.table.weights[name] = {e.at("offset").get<size_t>(), e.at("bytes").get<size_t>()};
    for (const auto& m : b.at("buckets")) p.buckets.push_back(m.get<int>());
    const size_t layers_bytes = kLayers * p.table.layer_bytes, params_bytes = b.at("params_bytes").get<size_t>();
    std::map<std::string, uint64_t> files = {{"nar.bin", layers_bytes}, {"params.bin", params_bytes}};
    const json key = npu_cache::key_of(g, kPackFormat, kKernelFamily, b.at("layout").get<std::string>(), files);
    p.dir = npu_cache::ensure(g, key, [&](const fs::path& out) {
        p.packed = true;
        {
            std::vector<uint8_t> file(layers_bytes, 0);
            std::vector<std::pair<size_t, std::string>> jobs;
            for (size_t j = 0; j < kLayers; ++j)
                for (auto& [name, e] : b.at("layer_weights").items()) jobs.emplace_back(j, name);
            npu_cache::parallel_for(jobs.size(), [&](size_t i) {
                const auto& [j, name] = jobs[i];
                const json& e = b.at("layer_weights").at(name);
                const size_t K = e.at("K").get<size_t>(), N = e.at("N").get<size_t>(), off = e.at("offset").get<size_t>();
                if (K * N * 9 / 8 != e.at("bytes").get<size_t>() || off + K * N * 9 / 8 > p.table.layer_bytes)
                    throw std::runtime_error("yue2: the bundle's table of " + name + " is not its packing's");
                const std::vector<float> w = layer_weight(g, j, true, name, K, N);
                npu_cache::pack_b(w.data(), K, N, file.data() + j * p.table.layer_bytes + off);
            });
            npu_cache::write_all(out / "nar.bin.part", file.data(), file.size());
        }
        const std::vector<uint16_t> params = fill_params(g, b.at("params"), params_bytes, b.at("element").get<size_t>());
        npu_cache::write_all(out / "params.bin.part", params.data(), params.size() * 2);
    });
    p.seconds = since(t0);
    if (timing()) std::fprintf(stderr, "  timing yue2: the NPU cache %s (%s), %.2f s\n", path_utf8(p.dir).c_str(), p.packed ? "packed" : "found", p.seconds);
    return p;
}

// ---- the NAR's runner

struct Nar::Impl {
    struct Buf {
        xrt::bo bo;
        size_t bytes = 0;
        std::map<std::pair<size_t, size_t>, xrt::bo> views;
    };
    struct Arg {
        std::string buf;                    // a buffer, "W" (the weights), "PARAMS" or a per-layer buffer
        size_t layer = 0;
        size_t off = 0, n = 0;
        bool shift = false;                 // + P rows
        size_t row_bytes = 0;
    };
    struct Op {
        int set = 0;
        std::vector<Arg> args;
        xrt::run run;
        bool head = false;                  // the attention: its valid keys a head
        int head_value = -1;
        std::optional<xrt::run> pre;
    };
    struct Config {
        int M = 0;
        size_t keys = 0;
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
        std::vector<Buf> kv;                // per layer
        std::vector<Op> ops;
        size_t bound_p = SIZE_MAX;
    };

    std::shared_ptr<const KernelStore> kernels;
    cpu_text::Pool& pool;
    json manifest, bundle;
    std::vector<int> buckets;
    std::map<int, size_t> keys;
    std::map<int, std::pair<size_t, size_t>> valid;
    size_t layer_bytes = 0;
    json weights_table, params_table;
    xrt::device dev;
    Buf weights, params;
    std::unique_ptr<Config> config;
    size_t P = 0, R = 0;
    double npu_s = 0;

    Impl(std::shared_ptr<const KernelStore> k, const Pack& pack, const flm_rt::device* device, cpu_text::Pool& p)
        : kernels(std::move(k)), pool(p) {
        const auto t0 = std::chrono::steady_clock::now();
        manifest = kernels->json("flex_kernels.json");
        bundle = bundle_of(*kernels);
        for (auto& [m, lk] : bundle.at("keys").items()) keys[std::stoi(m)] = lk.get<size_t>();
        for (auto& [m, r] : bundle.at("valid").items()) valid[std::stoi(m)] = {r.at(0).get<size_t>(), r.at(1).get<size_t>()};
        for (auto& [m, v] : manifest.at("buckets").items()) buckets.push_back(std::stoi(m));
        std::sort(buckets.begin(), buckets.end());
        layer_bytes = bundle.at("layer_bytes").get<size_t>();
        weights_table = bundle.at("layer_weights");
        params_table = bundle.at("params");
        dev = device ? *device : xrt::device(0u);
        weights = alloc(kLayers * layer_bytes, true);
        read(pack.dir / "nar.bin", weights);
        params = alloc(bundle.at("params_bytes").get<size_t>(), true);
        read(pack.dir / "params.bin", params);
        if (timing()) std::fprintf(stderr, "  timing yue2: the NAR's weights on the device, %.2f s\n", since(t0));
    }

    // direct_read: whole pages, for read()
    Buf alloc(size_t bytes, bool direct_read = false) {
        const size_t held = direct_read ? (bytes + 4095) / 4096 * 4096 : bytes;
        Buf b;
        b.bo = xrt::ext::bo(dev, held);
        b.bytes = bytes;
        std::memset(b.bo.map<void*>(), 0, held);
        // written back at once: a zero that leaves the CPU's cache later lands on what the NPU has put there meanwhile
        if (!direct_read) b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return b;
    }

    static void read(const fs::path& f, Buf& b) {
        std::error_code ec;
        const auto size = fs::file_size(f, ec);
        if (ec || size < b.bytes) throw std::runtime_error("yue2: cannot read " + path_utf8(f));
        cpu_text::read_file(f, 0, b.bytes, b.bo.map<char*>(), 4);
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    static xrt::bo& view(Buf& b, size_t off, size_t n, const std::string& what) {
        if (off == 0 && (n == 0 || n == b.bytes)) return b.bo;
        if (n == 0) n = b.bytes - off;
        if (off > b.bytes || n > b.bytes - off) throw std::runtime_error("yue2: a view past the end of " + what);
        const auto key = std::make_pair(off, n);
        auto it = b.views.find(key);
        if (it == b.views.end()) it = b.views.emplace(key, xrt::bo(b.bo, n, off)).first;
        return it->second;
    }

    Buf& buffer(Config& c, const Arg& a) {
        if (a.buf == "W") return weights;
        if (a.buf == "PARAMS") return params;
        if (a.buf == "KV") return c.kv[a.layer];
        return c.bufs.at(a.buf);
    }

    // The smallest bucket that holds the rows, their keys and the context's own (P + M <= its keys), whose valid-length
    // heads include P + R (yue2_pipeline.valid_range)
    int bucket_for(size_t p, size_t r) const {
        for (const int m : buckets) {
            const auto it = keys.find(m);
            const auto vt = valid.find(m);
            if (it == keys.end() || vt == valid.end()) continue;
            if (r <= static_cast<size_t>(m) && p + static_cast<size_t>(m) <= it->second && p + r >= vt->second.first && p + r <= vt->second.second)
                return m;
        }
        return 0;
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

    // Bucket M's configuration: its hardware context and kernels (kept between songs: an ELF with thousands of heads takes
    // seconds to open), its buffers and ops (made per song, let go of by release())
    Config& open(int M) {
        if (config && config->M == M) {
            if (config->ops.empty()) build(*config);
            return *config;
        }
        const auto t0 = std::chrono::steady_clock::now();
        config.reset();
        auto cp = std::make_unique<Config>();
        Config& c = *cp;
        c.M = M;
        c.keys = keys.at(M);
        const json& b = manifest.at("buckets").at(std::to_string(M));
        c.sched = kernels->json(b.at("schedule").get<std::string>());
        if (c.sched.value("model", std::string()) != "yue2" || c.sched.value("rows", 0) != M || c.sched.value("keys", size_t(0)) != c.keys)
            throw std::runtime_error("yue2: the schedule of bucket " + std::to_string(M) + " is not this library's");
        {
            const std::vector<char> bytes = kernels->bytes(b.at("elf").get<std::string>());
            c.elf = xrt::elf(bytes.data(), bytes.size());
        }
        c.ctx = xrt::hw_context(dev, c.elf, {{"priority", kPriority}}, xrt::hw_context::access_mode::shared);
        const double t_ctx = since(t0);
        for (const auto& s : manifest.at("sets")) {
            c.set_index[s.get<std::string>()] = static_cast<int>(c.set_names.size());
            c.set_names.push_back(s.get<std::string>());
        }
        std::vector<std::string> names;
        for (const auto& s : c.set_names) {
            const json& cf = manifest.at("cfg").at(s);
            names.push_back(cf.at(0).get<std::string>());
            names.push_back(cf.at(1).get<std::string>());
        }
        const json& progs = c.sched.at("programs");
        for (const char* pn : {"first", "layer"})
            for (const auto& o : progs.at(pn)) names.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
        make_kernels(c, names);
        const double t_kernels = since(t0);
        for (size_t i = 0; i < c.set_names.size(); ++i) c.cfg_kernel.push_back({&c.kern.at(names[2 * i]), &c.kern.at(names[2 * i + 1])});
        c.cfg_runs.resize(c.set_names.size());
        build(c);
        if (timing())
            std::fprintf(stderr, "  timing yue2: NAR bucket %d opened (%zu ops, %zu keys), %.2f s (context %.2f, kernels %.2f)\n", M, c.ops.size(),
                         c.keys, since(t0), t_ctx, t_kernels - t_ctx);
        config = std::move(cp);
        return *config;
    }

    // The configuration's buffers (the per-layer ones a buffer a layer) and its ops: "first", then "layer" per layer
    void build(Config& c) {
        const json& progs = c.sched.at("programs");
        std::vector<std::string> per_layer;
        for (const auto& n : c.sched.at("per_layer")) per_layer.push_back(n.get<std::string>());
        for (auto& [name, bytes] : c.sched.at("buffers").items()) {
            if (name == "PARAMS") continue;
            if (std::find(per_layer.begin(), per_layer.end(), name) != per_layer.end()) {
                for (size_t l = 0; l < kLayers; ++l) c.kv.push_back(alloc(bytes.get<size_t>()));
                continue;
            }
            c.bufs.emplace(name, alloc(bytes.get<size_t>()));
        }
        if (c.sched.at("buffers").at("PARAMS").get<size_t>() != params.bytes) throw std::runtime_error("yue2: the schedule's PARAMS is not the bundle's");
        const json& rb = c.sched.at("row_bytes");
        const auto make = [&](const json& o, size_t layer) {
            Op op;
            op.set = c.set_index.at(o.at(0).get<std::string>());
            const std::string stream = o.at(1).get<std::string>();
            const json& extra = o.at(3);
            const json shift = extra.value("shift", json::array());
            op.head = extra.contains("heads");
            size_t i = 0;
            for (const auto& a : o.at(2)) {
                Arg arg;
                const std::string name = a.at(0).get<std::string>();
                if (name.rfind("w:", 0) == 0) {
                    const json& e = weights_table.at(name.substr(2));
                    arg.buf = "W";
                    arg.off = layer * layer_bytes + e.at("offset").get<size_t>();
                    arg.n = e.at("bytes").get<size_t>();
                } else if (name.rfind("p:", 0) == 0) {
                    std::string run = name.substr(2);
                    run = run == "next" ? (layer + 1 < kLayers ? "in" + std::to_string(layer + 1) : std::string("fin")) : run + std::to_string(layer);
                    arg.buf = "PARAMS";
                    arg.off = params_table.at(run).at(0).get<size_t>();
                    arg.n = params_table.at(run).at(1).get<size_t>();
                } else {
                    arg.buf = name;
                    arg.layer = layer;
                    arg.off = a.at(1).get<size_t>();
                    arg.n = a.at(2).get<size_t>();
                    if (i < shift.size() && shift.at(i).get<std::string>() == "p") {
                        arg.shift = true;
                        arg.row_bytes = rb.at(name).get<size_t>();
                    }
                }
                op.args.push_back(arg);
                ++i;
            }
            op.run = xrt::run(c.kern.at(c.set_names[static_cast<size_t>(op.set)] + ":" + stream));
            int k = 0;
            for (const Arg& a : op.args) op.run.set_arg(k++, view(buffer(c, a), a.off, a.n, a.buf));
            c.ops.push_back(std::move(op));
        };
        for (const auto& o : progs.at("first")) make(o, 0);
        for (size_t j = 0; j < kLayers; ++j)
            for (const auto& o : progs.at("layer")) make(o, j);
        c.bound_p = SIZE_MAX;
    }

    // The song's buffers and ops let go of; the context and kernels kept for the next song in the bucket
    void release() {
        if (!config) return;
        config->ops.clear();
        config->bufs.clear();
        config->kv.clear();
        config->bound_p = SIZE_MAX;
    }

    void bind(Config& c, size_t p, size_t valid) {
        const std::string pattern = manifest.at("heads").at("vl").get<std::string>();
        std::string head = pattern;
        head.replace(head.find("{n}"), 3, std::to_string(valid));
        make_kernels(c, {head});
        const bool views = c.bound_p != p;
        for (Op& op : c.ops) {
            if (op.head && op.head_value != static_cast<int>(valid)) {
                op.pre.emplace(xrt::run(c.kern.at(head)));
                op.head_value = static_cast<int>(valid);
            }
            if (!views) continue;
            int k = 0;
            for (const Arg& a : op.args) {
                if (a.shift) op.run.set_arg(k, view(buffer(c, a), a.off + p * a.row_bytes, a.n, a.buf));
                ++k;
            }
        }
        c.bound_p = p;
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
                throw std::runtime_error("yue2: an op failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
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
                    auto& pool_ = c.cfg_runs[static_cast<size_t>(op.set)][v];
                    auto& fr = free[static_cast<size_t>(op.set)][v];
                    size_t i = pool_.size();
                    if (fr.empty()) pool_.emplace_back(*c.cfg_kernel[static_cast<size_t>(op.set)][v]);
                    else i = fr.back(), fr.pop_back();
                    open->list.add(pool_[i]);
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

    void begin(const cpu_decoder::KvCache& cache, size_t rows) {
        const size_t p = cache.len;
        const int M = bucket_for(p, rows);
        if (!M) throw std::runtime_error("yue2: the song's rows do not fit a bucket of the kernel set");
        if (cache.heads != kKvHeads || cache.hd != kHd || cache.k.size() != kLayers || cache.base != 0)
            throw std::runtime_error("yue2: the AR's cache is not the NAR's context shape");
        const auto t0 = std::chrono::steady_clock::now();
        Config& c = open(M);
        P = p;
        R = rows;
        // the context: [k | v] rows, the keys turned by -P positions (rotate-half pairs i, i + 64)
        const std::vector<float> f = inv_freq();
        std::vector<float> cs(64), sn(64);
        for (size_t i = 0; i < 64; ++i) {
            const double a = -static_cast<double>(p) * static_cast<double>(f[i]);
            cs[i] = static_cast<float>(std::cos(a));
            sn[i] = static_cast<float>(std::sin(a));
        }
        const size_t ld = 2 * kKvHeads * kHd;
        pool.run(kLayers, [&](size_t l) {
            uint16_t* dst = c.kv[l].bo.map<uint16_t*>();
            const uint16_t* kc = cache.k[l].data();
            const uint16_t* vc = cache.v[l].data();
            for (size_t j = 0; j < p; ++j) {
                uint16_t* row = dst + j * ld;
                for (size_t h = 0; h < kKvHeads; ++h) {
                    const uint16_t* k = kc + (h * cache.cap + j) * kHd;
                    const uint16_t* v = vc + (h * cache.cap + j) * kHd;
                    uint16_t* kd = row + h * kHd;
                    for (size_t i = 0; i < 64; ++i) {
                        const double a = cpu_text::bf16_to_f32(k[i]), b = cpu_text::bf16_to_f32(k[i + 64]);
                        kd[i] = cpu_text::to_bf16(static_cast<float>(a * cs[i] - b * sn[i]));
                        kd[i + 64] = cpu_text::to_bf16(static_cast<float>(b * cs[i] + a * sn[i]));
                    }
                    std::memcpy(row + kKvHeads * kHd + h * kHd, v, kHd * 2);
                }
            }
            c.kv[l].bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, p * ld * 2, 0);
        });
        const double t_write = since(t0);
        bind(c, p, p + rows);
        if (timing())
            std::fprintf(stderr, "  timing yue2: NAR context of %zu rows on the device (bucket %d), %.2f s (written by %.2f s)\n", p, M, since(t0), t_write);
    }

    void run(const float* x, float* out) {
        if (!config || config->ops.empty()) throw std::runtime_error("yue2: the NAR's song was not begun");
        Config& c = *config;
        {
            Buf& b = c.bufs.at("X");
            uint16_t* dst = b.bo.map<uint16_t*>();
            pool.run(R, [&](size_t r) {
                for (size_t e = 0; e < kD; ++e) dst[r * kD + e] = cpu_text::to_bf16(x[r * kD + e]);
            });
            std::memset(dst + R * kD, 0, (static_cast<size_t>(c.M) - R) * kD * 2);
            b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        Buf& zn = c.bufs.at("Zn");
        {
            // the lock for the evaluation alone
            npu_lock lock;
            const auto t0 = std::chrono::steady_clock::now();
            execute(c);
            npu_s += since(t0);
            zn.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, R * kD * 2, 0);
        }
        const uint16_t* src = zn.bo.map<const uint16_t*>();
        pool.run(R, [&](size_t r) {
            for (size_t e = 0; e < kD; ++e) out[r * kD + e] = cpu_text::bf16_to_f32(src[r * kD + e]);
        });
    }
};

Nar::Nar(const gguf::File&, std::shared_ptr<const KernelStore> kernels, const Pack& pack, const flm_rt::device* device, cpu_text::Pool& pool) {
    npu_lock lock;
    impl_ = std::make_unique<Impl>(std::move(kernels), pack, device, pool);
}

Nar::~Nar() {
    npu_lock lock;
    impl_.reset();
}

bool Nar::fits(size_t P, size_t R) const { return impl_->bucket_for(P, R) != 0; }
void Nar::begin(const cpu_decoder::KvCache& c, size_t R) {
    npu_lock lock;
    impl_->begin(c, R);
}
void Nar::run(const float* x, float* out) { impl_->run(x, out); }
void Nar::end() {
    npu_lock lock;
    impl_->release();
}
double Nar::npu_seconds() const { return impl_->npu_s; }
int Nar::bucket() const { return impl_->config ? impl_->config->M : 0; }

}  // namespace open_diffusion::music::yue2npu

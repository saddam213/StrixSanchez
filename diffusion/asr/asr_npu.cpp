// The Whisper encoder's layers on the NPU: the Whisper-NPU2 kernel set (kernels/open_kernels/whisper_pipeline.py), its
// weights packed from audio.cpp's GGUF into the cache beside the file at the first load. See asr_impl.hpp.
//
// The kernel set has one configuration, the bucket of 1536 rows (a 30 s window is 1500 positions): its ELF (one
// hardware context) and its schedule, whose programs are "first" (layer 0's self_attn_layer_norm) and "layer" (one
// layer's ops: q|k|v, attention, out, the residual and final_layer_norm, fc1, GELU, fc2, the residual and the next
// layer's norm). A pass binds the layer program once per layer, with that layer's weights ("w:<name>" at layer j's
// offset in transformer.bin) and parameter runs ("p:ln1" / "ln2" of layer j, "p:next" the next layer's ln1 or the
// encoder's layer_norm). The host writes X (the stem's output plus the positions, bf16) and the ones columns once,
// and reads Zn's rows (the encoder's output after its layer_norm, bf16).
//
// The packing is whisper_pipeline.py's layer_weights and fill_params: heads of 64 in slots of 128 (q times sqrt 2),
// the biases on the ones columns of Zn, O and FF, dit_gemm's bfp16 (npu_cache::pack_b).
#include "asr_impl.hpp"
#include "asr.hpp"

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

namespace open_diffusion::asr {

namespace {

constexpr const char* kPackFormat = "strixflow-whisper-pack-v1";
constexpr size_t kKernelThreads = 16;
constexpr size_t kMaxStretchesInFlight = 32;
constexpr uint32_t kPriority = 0x180;

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

struct Plan {
    size_t H = 1280, heads = 20, hd = 64, slot = 128, mlp = 5120, qkv_ld = 8192, k_col = 2560, v_col = 5120;
    size_t zn_ld = 1536, zn_one = 1280, o_ld = 3072, o_one = 2560, o_k = 1536, ao_ld = 2048, ff_ld = 6144, ff_one = 5120,
           ff_k = 5632, el = 1280, norm_par = 3, layer_bytes = 0, params_bytes = 0, max_layers = 32, positions = 1500;
    float ones_ff = 16.f, q_scale = 1.41421356f;
    json weights, params;
};

Plan plan_of(const json& b) {
    Plan p;
#define READ(f, k) p.f = b.at(k).get<decltype(p.f)>()
    READ(H, "hidden"); READ(heads, "heads"); READ(hd, "head_dim"); READ(slot, "slot"); READ(mlp, "mlp");
    READ(qkv_ld, "qkv_ld"); READ(k_col, "k_col"); READ(v_col, "v_col"); READ(zn_ld, "zn_ld"); READ(zn_one, "zn_one");
    READ(o_ld, "o_ld"); READ(o_one, "o_one"); READ(o_k, "o_k"); READ(ao_ld, "ao_ld"); READ(ff_ld, "ff_ld");
    READ(ff_one, "ff_one"); READ(ff_k, "ff_k"); READ(ones_ff, "ones_ff"); READ(q_scale, "q_scale"); READ(el, "element");
    READ(norm_par, "norm_par"); READ(layer_bytes, "layer_bytes"); READ(params_bytes, "params_bytes");
    READ(max_layers, "max_layers"); READ(positions, "positions");
#undef READ
    p.weights = b.at("layer_weights");
    p.params = b.at("params");
    if (p.el != p.H || p.heads * p.slot != p.k_col || p.v_col != 2 * p.k_col || p.o_one != p.k_col || p.zn_one != p.H ||
        p.ff_one != p.mlp || p.o_k != 2 * p.o_ld / 4 || p.heads * p.hd != p.H)
        throw std::runtime_error("whisper: the kernel set's model_bundle.json is not this library's plan");
    return p;
}

// Layer j's weight `name` [K, N] float32 from the GGUF, in the plan's slots (whisper_pipeline.layer_weights).
std::vector<float> layer_weight(const gguf::File& g, const WhisperDims& d, const Plan& p, size_t j, const std::string& name,
                                size_t K, size_t N) {
    const std::string layer = "model.encoder.layers." + std::to_string(j) + ".";
    const size_t D = d.dim, F = d.ffn, hd = p.hd, S = p.slot;
    std::vector<float> out(K * N, 0.f);
    // a weight's GGUF name by its Hugging Face name within the layer
    struct Name {
        const WhisperDims& d;
        const std::string& layer;
        std::string operator+(const char* part) const { return whisper_name(d, layer + part); }
    } const pre{d, layer};
    // a [D out, D in] projection's head h output dim e at column col0 + S h + e, input i at row i
    const auto slots = [&](const std::vector<float>& w, size_t col0, float s) {
        for (size_t o = 0; o < D; ++o) {
            const size_t c = col0 + (o / hd) * S + o % hd;
            for (size_t i = 0; i < D; ++i) out[i * N + c] = w[o * D + i] * s;
        }
    };
    const auto bias_slots = [&](const std::vector<float>& b, size_t col0, float s) {
        for (size_t o = 0; o < D; ++o) out[p.zn_one * N + col0 + (o / hd) * S + o % hd] = b[o] * s;
    };
    if (name == "qkv") {
        slots(g.floats(pre + "self_attn.q_proj.weight", D * D), 0, p.q_scale);
        bias_slots(g.floats(pre + "self_attn.q_proj.bias", D), 0, p.q_scale);
        slots(g.floats(pre + "self_attn.k_proj.weight", D * D), p.k_col, 1.f);
        slots(g.floats(pre + "self_attn.v_proj.weight", D * D), p.v_col, 1.f);
        bias_slots(g.floats(pre + "self_attn.v_proj.bias", D), p.v_col, 1.f);
    } else if (name == "o") {
        const std::vector<float> w = g.floats(pre + "self_attn.out_proj.weight", D * D), b = g.floats(pre + "self_attn.out_proj.bias", D);
        for (size_t i = 0; i < D; ++i)
            for (size_t n = 0; n < D; ++n) out[i * N + n] = w[n * D + i];
        for (size_t n = 0; n < D; ++n) out[D * N + n] = b[n];
    } else if (name == "fc1") {
        const std::vector<float> w = g.floats(pre + "fc1.weight", F * D), b = g.floats(pre + "fc1.bias", F);
        for (size_t i = 0; i < D; ++i)
            for (size_t n = 0; n < F; ++n) out[i * N + n] = w[n * D + i];
        for (size_t n = 0; n < F; ++n) out[p.zn_one * N + n] = b[n];
        out[p.zn_one * N + p.ff_one] = p.ones_ff;
    } else if (name == "fc2") {
        const std::vector<float> w = g.floats(pre + "fc2.weight", D * F), b = g.floats(pre + "fc2.bias", D);
        for (size_t m = 0; m < F; ++m)
            for (size_t n = 0; n < D; ++n) out[m * N + n] = w[n * F + m];
        for (size_t n = 0; n < D; ++n) out[p.ff_one * N + n] = b[n] / p.ones_ff;
    } else {
        throw std::runtime_error("whisper: the bundle names a weight the packer does not know: " + name);
    }
    return out;
}

std::vector<uint16_t> fill_params(const gguf::File& g, const WhisperDims& d, const Plan& p) {
    std::vector<uint16_t> out(p.params_bytes / 2, 0);
    const size_t el = p.el;
    const auto run = [&](const std::string& name, const std::vector<float>& w, const std::vector<float>& b) {
        const size_t off = p.params.at(name).at(0).get<size_t>() / 2, nb = p.params.at(name).at(1).get<size_t>() / 2;
        if ((p.norm_par + 2) * el != nb || off + nb > out.size()) throw std::runtime_error("whisper: PARAMS' run " + name + " does not fit");
        // [slack | gate 0 | shift b | scale w | slack]
        for (size_t i = 0; i < w.size(); ++i) {
            out[off + 2 * el + i] = cpu_text::to_bf16(b[i]);
            out[off + 3 * el + i] = cpu_text::to_bf16(w[i]);
        }
    };
    const auto n = [&](const std::string& hf) { return whisper_name(d, hf); };
    for (size_t j = 0; j < d.layers; ++j) {
        const std::string pre = "model.encoder.layers." + std::to_string(j) + ".", s = std::to_string(j);
        run("ln1" + s, g.floats(n(pre + "self_attn_layer_norm.weight"), d.dim), g.floats(n(pre + "self_attn_layer_norm.bias"), d.dim));
        run("ln2" + s, g.floats(n(pre + "final_layer_norm.weight"), d.dim), g.floats(n(pre + "final_layer_norm.bias"), d.dim));
    }
    run("fin", g.floats(n("model.encoder.layer_norm.weight"), d.dim), g.floats(n("model.encoder.layer_norm.bias"), d.dim));
    return out;
}

void pack_into(const gguf::File& g, const WhisperDims& d, const Plan& p, const fs::path& dir) {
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
                throw std::runtime_error("whisper: the bundle's table of " + name + " is not its packing's");
            const std::vector<float> w = layer_weight(g, d, p, j, name, K, N);
            npu_cache::pack_b(w.data(), K, N, file.data() + j * p.layer_bytes + off);
        });
        npu_cache::write_all(dir / "transformer.bin.part", file.data(), file.size());
    }
    const std::vector<uint16_t> params = fill_params(g, d, p);
    npu_cache::write_all(dir / "params.bin.part", params.data(), params.size() * 2);
}

class NpuEncoder final : public WhisperEncoder {
public:
    NpuEncoder(const gguf::File& g, const WhisperDims& d, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device)
        : d_(d), kernels_(std::move(kernels)) {
        const auto t0 = std::chrono::steady_clock::now();
        manifest_ = kernels_->json("flex_kernels.json");
        bundle_ = kernels_->json("model_bundle.json");
        plan_ = plan_of(bundle_);
        if (bundle_.at("layout") != manifest_.at("layout"))
            throw std::runtime_error("whisper: " + kernels_->describe() + "'s model_bundle.json is not its kernels' layout");
        if (d.layers > plan_.max_layers || d.dim != plan_.H || d.heads != plan_.heads || d.ffn != plan_.mlp ||
            d.positions != plan_.positions)
            throw std::runtime_error("whisper: the encoder does not fit the kernel set");
        for (auto& [k, v] : manifest_.at("buckets").items()) M_ = std::max(M_, std::stoi(k));
        const std::map<std::string, uint64_t> files = {{"transformer.bin", d.layers * plan_.layer_bytes},
                                                       {"params.bin", plan_.params_bytes}};
        const json key = npu_cache::key_of(g, kPackFormat, manifest_.at("family").get<std::string>(),
                                           bundle_.at("layout").get<std::string>(), files);
        const fs::path dir = npu_cache::ensure(g, key, [&](const fs::path& out) { pack_into(g, d, plan_, out); });
        if (timing()) std::fprintf(stderr, "  timing whisper: the cache %s, %.2f s\n", path_utf8(dir).c_str(), since(t0));
        const auto t1 = std::chrono::steady_clock::now();
        dev_ = device ? *device : xrt::device(0u);
        weights_ = alloc(d.layers * plan_.layer_bytes, true);
        read(dir / "transformer.bin", weights_);
        params_ = alloc(plan_.params_bytes, true);
        read(dir / "params.bin", params_);
        if (timing()) std::fprintf(stderr, "  timing whisper: weights on the device, %.2f s\n", since(t1));
        open();
        if (timing()) std::fprintf(stderr, "  timing whisper: the NPU encoder ready, %.2f s\n", since(t0));
    }

    bool npu() const override { return true; }

    void run(float* x) override {
        Config& c = *config_;
        const size_t T = d_.positions, D = d_.dim, M = static_cast<size_t>(M_);
        {
            Buf& b = c.bufs.at("X");
            // each row less its mean, as the layers keep the residual stream (ew.cc EW_ASR: only LayerNorms read it)
            auto* dst = b.bo.map<uint16_t*>();
            for (size_t t = 0; t < T; ++t) {
                double m = 0;
                for (size_t e = 0; e < D; ++e) m += x[t * D + e];
                const float mean = static_cast<float>(m / static_cast<double>(D));
                for (size_t e = 0; e < D; ++e) dst[t * D + e] = cpu_text::to_bf16(x[t * D + e] - mean);
            }
            std::memset(dst + T * D, 0, (M - T) * D * 2);
            b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        const auto t0 = std::chrono::steady_clock::now();
        execute(c);
        if (timing()) std::fprintf(stderr, "  timing whisper: NPU encoder %.3f s\n", since(t0));
        Buf& zn = c.bufs.at("Zn");
        zn.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        const uint16_t* src = zn.bo.map<const uint16_t*>();
        for (size_t t = 0; t < T; ++t)
            for (size_t e = 0; e < D; ++e) x[t * D + e] = cpu_text::bf16_to_f32(src[t * plan_.zn_ld + e]);
    }

private:
    struct Buf {
        xrt::bo bo;
        size_t bytes = 0;
        std::map<std::pair<size_t, size_t>, xrt::bo> views;
    };
    struct Op {
        int set = 0;
        xrt::run run;
    };
    struct Config {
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
        if (ec || size < b.bytes) throw std::runtime_error("whisper: cannot read " + path_utf8(f));
        cpu_text::read_file(f, 0, b.bytes, b.bo.map<char*>(), 4);
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    static xrt::bo& view(Buf& b, size_t off, size_t n, const std::string& what) {
        if (off == 0 && (n == 0 || n == b.bytes)) return b.bo;
        if (n == 0) n = b.bytes - off;
        if (off > b.bytes || n > b.bytes - off) throw std::runtime_error("whisper: a view past the end of " + what);
        const auto key = std::make_pair(off, n);
        auto it = b.views.find(key);
        if (it == b.views.end()) it = b.views.emplace(key, xrt::bo(b.bo, n, off)).first;
        return it->second;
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

    void open() {
        const auto t0 = std::chrono::steady_clock::now();
        auto cp = std::make_unique<Config>();
        Config& c = *cp;
        const json& b = manifest_.at("buckets").at(std::to_string(M_));
        c.sched = kernels_->json(b.at("schedule").get<std::string>());
        if (c.sched.value("model", std::string()) != "whisper" || c.sched.value("rows", 0) != M_)
            throw std::runtime_error("whisper: the schedule of bucket " + std::to_string(M_) + " is not a Whisper schedule");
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
            throw std::runtime_error("whisper: the schedule's PARAMS is not the bundle's");
        // the ones columns (written once: no op writes them)
        for (const auto& one : c.sched.at("ones")) {
            Buf& buf = c.bufs.at(one.at(0).get<std::string>());
            const size_t col = one.at(1).get<size_t>(), rb = c.sched.at("row_bytes").at(one.at(0).get<std::string>()).get<size_t>();
            auto* p = buf.bo.map<uint16_t*>();
            for (size_t r = 0; r < static_cast<size_t>(M_); ++r) p[r * rb / 2 + col] = 0x3F80;   // bf16 1.0
            buf.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        const auto make = [&](const json& o, size_t layer) {
            Op op;
            op.set = c.set_index.at(o.at(0).get<std::string>());
            const std::string stream = o.at(1).get<std::string>();
            op.run = xrt::run(c.kern.at(c.set_names[static_cast<size_t>(op.set)] + ":" + stream));
            int k = 0;
            for (const auto& a : o.at(2)) {
                const std::string name = a.at(0).get<std::string>();
                if (name.rfind("w:", 0) == 0) {
                    const json& e = plan_.weights.at(name.substr(2));
                    op.run.set_arg(k++, view(weights_, layer * plan_.layer_bytes + e.at("offset").get<size_t>(),
                                             e.at("bytes").get<size_t>(), "W"));
                } else if (name.rfind("p:", 0) == 0) {
                    std::string run = name.substr(2);
                    run = run == "next" ? (layer + 1 < d_.layers ? "ln1" + std::to_string(layer + 1) : std::string("fin"))
                                        : run + std::to_string(layer);
                    op.run.set_arg(k++, view(params_, plan_.params.at(run).at(0).get<size_t>(),
                                             plan_.params.at(run).at(1).get<size_t>(), "PARAMS"));
                } else {
                    op.run.set_arg(k++, view(c.bufs.at(name), a.at(1).get<size_t>(), a.at(2).get<size_t>(), name));
                }
            }
            c.ops.push_back(std::move(op));
        };
        for (const auto& o : progs.at("first")) make(o, 0);
        for (size_t j = 0; j < d_.layers; ++j)
            for (const auto& o : progs.at("layer")) make(o, j);
        if (timing()) std::fprintf(stderr, "  timing whisper: bucket %d opened (%zu ops), %.2f s\n", M_, c.ops.size(), since(t0));
        config_ = std::move(cp);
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
                throw std::runtime_error("whisper: an op failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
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

    WhisperDims d_;
    std::shared_ptr<const KernelStore> kernels_;
    json manifest_, bundle_;
    Plan plan_;
    int M_ = 0;
    xrt::device dev_;
    Buf weights_, params_;
    std::unique_ptr<Config> config_;
};

}  // namespace

std::unique_ptr<WhisperEncoder> make_whisper_npu(const gguf::File& g, const WhisperDims& d,
                                                 std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device) {
    return std::make_unique<NpuEncoder>(g, d, std::move(kernels), device);
}

namespace {

// ---------------------------------------------------------------------------------------------------- Granite's GEMMs
//
// The Granite-NPU2 kernel set (kernels/open_kernels/granite_pipeline.py): one configuration whose programs are one
// GEMM each, every shape at 512, 1024 and 1536 rows. A call writes its rows of A (bf16, K values a row, K the shape's:
// the input projection's 320 padded to 512), binds the slot's weight view and the program of the smallest M that holds
// its rows, and reads its rows of C. The rows past them are whatever the last call left: a GEMM's rows are independent.

constexpr const char* kGranitePack = "strixflow-granite-pack-v1";

std::vector<float> granite_weight(const gguf::File& g, const std::string& slot, size_t K, size_t N) {
    // the slot's [out N, in] weight, transposed into B [K, N] (K past in zero)
    std::vector<float> w;
    size_t in = 0;
    const auto take = [&](const std::string& name, size_t out, size_t i) {
        const std::vector<float> v = g.floats(name, out * i);
        w.insert(w.end(), v.begin(), v.end());
        in = i;
    };
    if (slot == "in") take("encoder.input_linear.weight", N, 320);
    else if (slot == "out") take("encoder.out.weight", N, K);
    else if (slot == "out_mid") take("encoder.out_mid.weight", N, K);
    else {
        const size_t dot = slot.find('.');
        const std::string p = "encoder.layers." + slot.substr(1, dot - 1) + ".", n = slot.substr(dot + 1);
        if (n == "qkv") {
            take(p + "self_attn.q_proj.weight", N / 3, K);
            take(p + "self_attn.k_proj.weight", N / 3, K);
            take(p + "self_attn.v_proj.weight", N / 3, K);
        } else if (n == "o") take(p + "self_attn.o_proj.weight", N, K);
        else if (n == "ff1a") take(p + "feed_forward1.linear1.weight", N, K);
        else if (n == "ff1b") take(p + "feed_forward1.linear2.weight", N, K);
        else if (n == "ff2a") take(p + "feed_forward2.linear1.weight", N, K);
        else if (n == "ff2b") take(p + "feed_forward2.linear2.weight", N, K);
        else if (n == "pw1") take(p + "conv.pointwise_lin1.weight", N, K);
        else if (n == "pw2") take(p + "conv.pointwise_lin2.weight", N, K);
        else throw std::runtime_error("granite: the bundle names a weight the packer does not know: " + slot);
    }
    if (w.size() != N * in || in > K) throw std::runtime_error("granite: the weight of " + slot + " is not its shape");
    std::vector<float> b(K * N, 0.f);
    for (size_t o = 0; o < N; ++o)
        for (size_t i = 0; i < in; ++i) b[i * N + o] = w[o * in + i];
    return b;
}

class SlotNpu final : public GraniteGemms {
public:
    SlotNpu(const gguf::File& g, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device, cpu_text::Pool& pool,
            const std::string& family, const std::string& pack_format, const std::string& model, const SlotWeight& weight)
        : kernels_(std::move(kernels)), pool_(pool), model_(model) {
        const auto t0 = std::chrono::steady_clock::now();
        manifest_ = kernels_->json("flex_kernels.json");
        bundle_ = kernels_->json("model_bundle.json");
        if (bundle_.at("layout") != manifest_.at("layout"))
            throw std::runtime_error(model_ + ": " + kernels_->describe() + "'s model_bundle.json is not its kernels' layout");
        const size_t bytes = bundle_.at("weight_bytes").get<size_t>();
        const json key = npu_cache::key_of(g, pack_format, family, bundle_.at("layout").get<std::string>(), {{"weights.bin", bytes}});
        const json slots = bundle_.at("slots");
        const fs::path dir = npu_cache::ensure(g, key, [&](const fs::path& out) {
            std::vector<uint8_t> file(bytes, 0);
            std::vector<std::string> names;
            for (auto& [name, e] : slots.items()) names.push_back(name);
            npu_cache::parallel_for(names.size(), [&](size_t i) {
                const json& e = slots.at(names[i]);
                const size_t K = e.at("K").get<size_t>(), N = e.at("N").get<size_t>(), off = e.at("offset").get<size_t>();
                if (K * N * 9 / 8 != e.at("bytes").get<size_t>() || off + K * N * 9 / 8 > bytes)
                    throw std::runtime_error(model_ + ": the bundle's table of " + names[i] + " is not its packing's");
                const std::vector<float> w = weight(names[i], K, N);
                if (w.size() != K * N) throw std::runtime_error(model_ + ": the weight of " + names[i] + " is not its shape");
                npu_cache::pack_b(w.data(), K, N, file.data() + off);
            });
            npu_cache::write_all(out / "weights.bin.part", file.data(), file.size());
        });
        if (timing()) std::fprintf(stderr, "  timing %s: the cache %s, %.2f s\n", model_.c_str(), path_utf8(dir).c_str(), since(t0));
        dev_ = device ? *device : xrt::device(0u);
        w_bo_ = xrt::ext::bo(dev_, (bytes + 4095) / 4096 * 4096);       // whole pages: read_file's unbuffered reads fill them
        {
            const fs::path f = dir / "weights.bin";
            std::error_code ec;
            const auto size = fs::file_size(f, ec);
            if (ec || size < bytes) throw std::runtime_error(model_ + ": cannot read " + path_utf8(f));
            cpu_text::read_file(f, 0, bytes, w_bo_.map<char*>(), 4);
            w_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        // the configuration
        const json& b = manifest_.at("buckets").begin().value();
        sched_ = kernels_->json(b.at("schedule").get<std::string>());
        if (sched_.value("model", std::string()) != model_) throw std::runtime_error(model_ + ": the kernel set's schedule is not this model's");
        {
            const std::vector<char> elfb = kernels_->bytes(b.at("elf").get<std::string>());
            elf_ = xrt::elf(elfb.data(), elfb.size());
        }
        ctx_ = xrt::hw_context(dev_, elf_, {{"priority", kPriority}}, xrt::hw_context::access_mode::shared);
        const json& cf = manifest_.at("cfg").at("gemm");
        cfg_[0].emplace(ctx_, cf.at(0).get<std::string>());
        cfg_[1].emplace(ctx_, cf.at(1).get<std::string>());
        a_bo_ = xrt::ext::bo(dev_, sched_.at("buffers").at("A").get<size_t>());
        c_bo_ = xrt::ext::bo(dev_, sched_.at("buffers").at("C").get<size_t>());
        std::memset(a_bo_.map<void*>(), 0, sched_.at("buffers").at("A").get<size_t>());
        a_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        c_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        for (auto& [name, prog] : sched_.at("programs").items()) {
            const json& o = prog.at(0);
            Prog p;
            p.kernel.emplace(ctx_, "gemm:" + o.at(1).get<std::string>());
            p.a = xrt::bo(a_bo_, o.at(2).at(0).at(2).get<size_t>(), 0);
            p.c = xrt::bo(c_bo_, o.at(2).at(2).at(2).get<size_t>(), 0);
            progs_.emplace(name, std::move(p));
        }
        for (auto& [name, e] : slots.items())
            views_.emplace(name, xrt::bo(w_bo_, e.at("bytes").get<size_t>(), e.at("offset").get<size_t>()));
        if (timing()) std::fprintf(stderr, "  timing %s: NPU GEMMs ready (%zu programs), %.2f s\n", model_.c_str(), progs_.size(), since(t0));
    }

    bool npu() const override { return true; }

    void run(const std::string& slot, const cpu_text::Linear& L, size_t rows, const uint16_t* x, size_t ldx, float* y,
             size_t ldy) override {
        const json& e = bundle_.at("slots").at(slot);
        const std::string shape = e.at("shape").get<std::string>();
        const size_t K = e.at("K").get<size_t>(), N = e.at("N").get<size_t>();
        if (N < L.out || L.in > K) throw std::runtime_error(model_ + ": " + slot + " is not its NPU shape");
        size_t M = 0, largest = 0;
        for (const auto& m : bundle_.at("shapes").at(shape).at("M")) {
            largest = std::max(largest, m.get<size_t>());
            if (M == 0 && m.get<size_t>() >= rows) M = m.get<size_t>();
        }
        if (M == 0) {
            // more rows than the largest program holds: in blocks of it (a GEMM's rows are independent)
            if (largest == 0) throw std::runtime_error(model_ + ": the shape " + shape + " has no programs");
            for (size_t r = 0; r < rows; r += largest)
                run(slot, L, std::min(largest, rows - r), x + r * ldx, ldx, y + r * ldy, ldy);
            return;
        }
        Prog& p = progs_.at(shape + "_m" + std::to_string(M));
        // A: the rows, K values each (the input's L.in, zeros past it)
        uint16_t* a = a_bo_.map<uint16_t*>();
        pool_.run(rows, [&](size_t r) {
            std::memcpy(a + r * K, x + r * ldx, L.in * 2);
            if (K > L.in) std::memset(a + r * K + L.in, 0, (K - L.in) * 2);
        });
        a_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * K * 2, 0);
        xrt::run cfg(*cfg_[flip_]);
        flip_ ^= 1;
        xrt::run op(*p.kernel);
        op.set_arg(0, p.a);
        op.set_arg(1, views_.at(slot));
        op.set_arg(2, p.c);
        xrt::runlist list(ctx_);
        list.add(cfg);
        list.add(op);
        list.execute();
        try {
            list.wait();
        } catch (const xrt::runlist::command_error& err) {
            throw std::runtime_error(model_ + ": a GEMM failed on the NPU: state " + std::to_string(static_cast<int>(err.get_command_state())));
        }
        c_bo_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, rows * N * 2, 0);
        const uint16_t* c = c_bo_.map<const uint16_t*>();
        const size_t out = L.out;
        pool_.run(rows, [&](size_t r) {
            for (size_t n = 0; n < out; ++n) y[r * ldy + n] = cpu_text::bf16_to_f32(c[r * N + n]);
        });
    }

private:
    struct Prog {
        std::optional<xrt::ext::kernel> kernel;
        xrt::bo a, c;
    };
    std::shared_ptr<const KernelStore> kernels_;
    cpu_text::Pool& pool_;
    std::string model_;
    json manifest_, bundle_, sched_;
    xrt::device dev_;
    xrt::elf elf_;
    xrt::hw_context ctx_;
    std::optional<xrt::ext::kernel> cfg_[2];
    int flip_ = 0;
    xrt::bo w_bo_, a_bo_, c_bo_;
    std::map<std::string, Prog> progs_;
    std::map<std::string, xrt::bo> views_;
};

}  // namespace

std::unique_ptr<GraniteGemms> make_slot_npu(const gguf::File& g, std::shared_ptr<const KernelStore> kernels,
                                            const flm_rt::device* device, cpu_text::Pool& pool, const std::string& family,
                                            const std::string& pack_format, const std::string& model, const SlotWeight& weight) {
    return std::make_unique<SlotNpu>(g, std::move(kernels), device, pool, family, pack_format, model, weight);
}

std::unique_ptr<GraniteGemms> make_granite_npu(const gguf::File& g, std::shared_ptr<const KernelStore> kernels,
                                               const flm_rt::device* device, cpu_text::Pool& pool) {
    return make_slot_npu(g, std::move(kernels), device, pool, "Granite-NPU2", kGranitePack, "granite",
                         [&g](const std::string& slot, size_t K, size_t N) { return granite_weight(g, slot, K, N); });
}

namespace {

class CpuGemms final : public GraniteGemms {
public:
    explicit CpuGemms(cpu_text::Pool& pool) : pool_(pool), isa_(cpu_text::best_isa()) {}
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

}  // namespace

std::unique_ptr<GraniteGemms> make_cpu_gemms(cpu_text::Pool& pool) {
    return std::make_unique<CpuGemms>(pool);
}

}  // namespace open_diffusion::asr

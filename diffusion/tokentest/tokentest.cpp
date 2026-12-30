// tokentest: sprint 6's token-step trial. Can our NPU engine run a Qwen3-0.6B-class causal decoder token by token
// (a KV cache, 1 to 32 new rows a step) fast enough for the audio models' language models? Not part of the library:
// a test program over XRT, gguf.cpp, npu_cache.cpp and cpu_text.hpp.
//
//   tokentest dispatch <granite set>              the fixed cost of an NPU dispatch: a configure run alone, one GEMM,
//                                                 n GEMMs in one runlist, every GEMM shape of the set at 512 rows, the
//                                                 buffer syncs
//   tokentest decode <gguf> <granite set> [opts]  the decoder step on the CPU (variant c) and with its GEMMs on the NPU
//                                                 and the attention over the cache on the CPU (variant b): numerics
//                                                 (logits against the CPU's, greedy generation) and speed per L and rows
//
// The weights are OmniVoice's Qwen3 (28 layers at 1024, 16 / 8 heads of 128, MLP 3072, tied text head of 151 k)
// from audio.cpp's GGUF, run as a causal decoder. The NPU's GEMMs are the Granite-NPU2 set's dit_gemm programs (M 512,
// 1024, 1536; K % 512, N % 1024): q|k|v on "ffa" (1024 x 4096), o on "pw2" (2048 x 1024), gate and up on "qkv"
// (1024 x 3072 each), down on "ffb" (4096 x 1024, K 3072 padded with zero rows).
#include "gguf.hpp"
#include "npu_cache.hpp"
#include "cpu_text.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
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
using namespace open_diffusion;
using clk = std::chrono::steady_clock;

namespace {

double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

json read_json(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    return json::parse(f);
}

std::vector<char> read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::vector<char> b(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(b.data(), static_cast<std::streamsize>(b.size()));
    return b;
}

// ---------------------------------------------------------------------------------------------------- the NPU side

struct Npu {
    xrt::device dev;
    xrt::elf elf;
    xrt::hw_context ctx;
    std::optional<xrt::ext::kernel> cfg[2];
    std::map<std::string, xrt::ext::kernel> prog;          // "<shape>_m<M>"
    json sched;
    xrt::bo a, c, w;
    size_t a_bytes = 0, c_bytes = 0;
    int flip = 0;

    explicit Npu(const fs::path& set) {
        const json man = read_json(set / "flex_kernels.json");
        const json& b = man.at("buckets").begin().value();
        sched = read_json(set / b.at("schedule").get<std::string>());
        dev = xrt::device(0u);
        const std::vector<char> eb = read_bytes(set / b.at("elf").get<std::string>());
        elf = xrt::elf(eb.data(), eb.size());
        ctx = xrt::hw_context(dev, elf, {{"priority", 0x180}}, xrt::hw_context::access_mode::shared);
        cfg[0].emplace(ctx, man.at("cfg").at("gemm").at(0).get<std::string>());
        cfg[1].emplace(ctx, man.at("cfg").at("gemm").at(1).get<std::string>());
        for (auto& [name, p] : sched.at("programs").items()) prog.emplace(name, xrt::ext::kernel(ctx, "gemm:" + p.at(0).at(1).get<std::string>()));
        a_bytes = sched.at("buffers").at("A").get<size_t>();
        c_bytes = sched.at("buffers").at("C").get<size_t>();
        a = xrt::ext::bo(dev, a_bytes);
        c = xrt::ext::bo(dev, c_bytes);
        std::memset(a.map<void*>(), 0, a_bytes);
        a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    void weights(size_t bytes) {
        w = xrt::ext::bo(dev, bytes);
        std::memset(w.map<void*>(), 0, bytes);
    }

    xrt::run cfg_run() {
        xrt::run r(*cfg[flip]);
        flip ^= 1;
        return r;
    }

    // a run of program p: A at a_off, weights view, C at c_off
    xrt::run op(const std::string& p, xrt::bo& av, xrt::bo& wv, xrt::bo& cv) {
        xrt::run r(prog.at(p));
        r.set_arg(0, av);
        r.set_arg(1, wv);
        r.set_arg(2, cv);
        return r;
    }

    static void run_list(xrt::runlist& l) {
        l.execute();
        l.wait();
    }
};

struct Shape {
    size_t K, N;
};

Shape shape_of(const json& sched, const std::string& s) {
    const json& e = sched.at("shapes").at(s);
    return {e.at("K").get<size_t>(), e.at("N").get<size_t>()};
}

// ---------------------------------------------------------------------------------------------------- dispatch

int dispatch(const fs::path& set) {
    Npu n(set);
    std::printf("dispatch: Granite-NPU2 set, %zu programs\n", n.prog.size());
    size_t wmax = 0;
    for (auto& [s, e] : n.sched.at("shapes").items()) wmax = std::max(wmax, e.at("K").get<size_t>() * e.at("N").get<size_t>() * 9 / 8);
    n.weights(wmax);
    n.w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const auto view_a = [&](size_t bytes) { return xrt::bo(n.a, bytes, 0); };
    const auto view_c = [&](size_t bytes) { return xrt::bo(n.c, bytes, 0); };
    const int iters = 200;
    const auto bench = [&](const char* what, auto&& fn, int it) {
        for (int i = 0; i < 5; ++i) fn();
        std::vector<double> t;
        for (int i = 0; i < it; ++i) {
            const auto t0 = clk::now();
            fn();
            t.push_back(ms_since(t0));
        }
        std::sort(t.begin(), t.end());
        double mean = 0;
        for (double v : t) mean += v;
        mean /= static_cast<double>(t.size());
        std::printf("  %-58s median %8.3f ms  mean %8.3f  p10 %8.3f  p90 %8.3f\n", what, t[t.size() / 2], mean, t[t.size() / 10],
                    t[t.size() * 9 / 10]);
        return t[t.size() / 2];
    };

    // 1. a configure run alone, in a runlist and on its own
    bench("runlist [cfg]", [&] {
        xrt::runlist l(n.ctx);
        xrt::run c = n.cfg_run();
        l.add(c);
        Npu::run_list(l);
    }, iters);
    bench("run cfg start / wait (no runlist)", [&] {
        xrt::run c = n.cfg_run();
        c.start();
        c.wait();
    }, iters);

    // 2. the smallest GEMM (in_m512: 512 x 512 x 1024) after a cfg, and alone after one cfg
    const Shape in = shape_of(n.sched, "in");
    xrt::bo ain = view_a(512 * in.K * 2), cin = view_c(512 * in.N * 2), wv(n.w, in.K * in.N * 9 / 8, 0);
    bench("runlist [cfg, in_m512]  (512x512x1024)", [&] {
        xrt::runlist l(n.ctx);
        xrt::run c = n.cfg_run();
        xrt::run o = n.op("in_m512", ain, wv, cin);
        l.add(c);
        l.add(o);
        Npu::run_list(l);
    }, iters);
    {
        xrt::run o = n.op("in_m512", ain, wv, cin);
        bench("same, the runs made once and reused", [&] {
            xrt::runlist l(n.ctx);
            static std::optional<xrt::run> c0, c1;
            if (!c0) c0.emplace(*n.cfg[0]), c1.emplace(*n.cfg[1]);
            l.add(n.flip ? *c1 : *c0);
            n.flip ^= 1;
            l.add(o);
            Npu::run_list(l);
        }, iters);
        bench("in_m512 start / wait alone (after a cfg)", [&] {
            o.start();
            o.wait();
        }, iters);
    }

    // 3. k GEMMs in one runlist after one cfg: the slope is the cost of an op inside a list
    for (int k : {1, 2, 4, 8, 16, 32, 64, 112}) {
        std::vector<xrt::run> ops;
        for (int i = 0; i < k; ++i) ops.push_back(n.op("in_m512", ain, wv, cin));
        char what[96];
        std::snprintf(what, sizeof what, "runlist [cfg, %d x in_m512]", k);
        const double t = bench(what, [&] {
            xrt::runlist l(n.ctx);
            xrt::run c = n.cfg_run();
            l.add(c);
            for (auto& o : ops) l.add(o);
            Npu::run_list(l);
        }, k >= 32 ? 40 : 100);
        std::printf("      -> %.3f ms an op\n", t / k);
    }
    // k lists of [cfg, in_m512] in flight at once (the engine's stretches)
    for (int k : {4, 16}) {
        std::vector<xrt::run> ops;
        for (int i = 0; i < k; ++i) ops.push_back(n.op("in_m512", ain, wv, cin));
        std::vector<xrt::run> cfgs;
        for (int i = 0; i < k; ++i) cfgs.emplace_back(*n.cfg[i & 1]);
        char what[96];
        std::snprintf(what, sizeof what, "%d runlists [cfg, in_m512] in flight", k);
        const double t = bench(what, [&] {
            std::vector<xrt::runlist> ls;
            for (int i = 0; i < k; ++i) {
                ls.emplace_back(n.ctx);
                ls.back().add(cfgs[static_cast<size_t>(i)]);
                ls.back().add(ops[static_cast<size_t>(i)]);
            }
            for (auto& l : ls) l.execute();
            for (auto& l : ls) l.wait();
        }, 60);
        std::printf("      -> %.3f ms a list\n", t / k);
    }

    // 4. every shape at every M, after a cfg
    std::printf("  GEMMs (cfg + op, one runlist), GFLOP/s of the full M:\n");
    for (auto& [name, p] : n.sched.at("programs").items()) {
        const std::string s = name.substr(0, name.find("_m"));
        const size_t M = std::stoul(name.substr(name.find("_m") + 2));
        const Shape sh = shape_of(n.sched, s);
        xrt::bo av = view_a(M * sh.K * 2), cv = view_c(M * sh.N * 2), wv2(n.w, sh.K * sh.N * 9 / 8, 0);
        char what[96];
        std::snprintf(what, sizeof what, "%-10s M %4zu K %5zu N %5zu  (B %5.1f MB)", name.c_str(), M, sh.K, sh.N, sh.K * sh.N * 9.0 / 8 / 1e6);
        const double t = bench(what, [&] {
            xrt::runlist l(n.ctx);
            xrt::run c = n.cfg_run();
            xrt::run o = n.op(name, av, wv2, cv);
            l.add(c);
            l.add(o);
            Npu::run_list(l);
        }, 40);
        std::printf("      -> %.0f GFLOP/s\n", 2.0 * M * sh.K * sh.N / (t * 1e6));
    }

    // 4b. every shape at M 512, the op alone after one cfg (no configure run), and its C against the same op after a
    // cfg (random A and B: the result must be the same bytes)
    std::printf("  GEMMs at M 512, the op alone (start / wait, no cfg):\n");
    {
        std::mt19937 rng(3);
        std::uniform_int_distribution<int> byte(0, 255);
        uint16_t* a = n.a.map<uint16_t*>();
        for (size_t i = 0; i < n.a_bytes / 2; ++i) a[i] = cpu_text::to_bf16(std::normal_distribution<float>(0.f, 1.f)(rng));
        n.a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        std::vector<float> B(16384 * 1024);
        for (float& v : B) v = std::normal_distribution<float>(0.f, 0.05f)(rng);
        for (const char* s : {"in", "o", "pw2", "qkv", "ffa", "ffb", "out", "mid"}) {
            const Shape sh = shape_of(n.sched, s);
            npu_cache::pack_b(B.data(), sh.K, sh.N, n.w.map<uint8_t*>());
            n.w.sync(XCL_BO_SYNC_BO_TO_DEVICE, sh.K * sh.N * 9 / 8, 0);
            const std::string name = std::string(s) + "_m512";
            xrt::bo av = view_a(512 * sh.K * 2), cv = view_c(512 * sh.N * 2), wv2(n.w, sh.K * sh.N * 9 / 8, 0);
            // with a cfg
            std::memset(n.c.map<void*>(), 0, 512 * sh.N * 2);
            n.c.sync(XCL_BO_SYNC_BO_TO_DEVICE, 512 * sh.N * 2, 0);
            {
                xrt::runlist l(n.ctx);
                xrt::run c = n.cfg_run();
                xrt::run o = n.op(name, av, wv2, cv);
                l.add(c);
                l.add(o);
                Npu::run_list(l);
            }
            n.c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 512 * sh.N * 2, 0);
            std::vector<uint16_t> ref(n.c.map<uint16_t*>(), n.c.map<uint16_t*>() + 512 * sh.N);
            // CPU check of row 0 and row 511 (bf16 A, B as given: bfp16 is lossy, so a cosine)
            double cmin = 1;
            for (size_t r : {size_t(0), size_t(511)}) {
                std::vector<float> y(sh.N, 0.f), yn(sh.N);
                for (size_t k = 0; k < sh.K; ++k) {
                    const float av_ = cpu_text::bf16_to_f32(a[r * sh.K + k]);
                    for (size_t j = 0; j < sh.N; ++j) y[j] += av_ * B[k * sh.N + j];
                }
                for (size_t j = 0; j < sh.N; ++j) yn[j] = cpu_text::bf16_to_f32(ref[r * sh.N + j]);
                double ab = 0, aa = 0, bb = 0;
                for (size_t j = 0; j < sh.N; ++j) ab += y[j] * yn[j], aa += y[j] * y[j], bb += yn[j] * yn[j];
                cmin = std::min(cmin, ab / std::sqrt(aa * bb));
            }
            // alone, after an op of another shape ran last
            std::memset(n.c.map<void*>(), 0, 512 * sh.N * 2);
            n.c.sync(XCL_BO_SYNC_BO_TO_DEVICE, 512 * sh.N * 2, 0);
            xrt::run o = n.op(name, av, wv2, cv);
            o.start();
            o.wait();
            n.c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 512 * sh.N * 2, 0);
            const bool same = std::memcmp(ref.data(), n.c.map<uint16_t*>(), ref.size() * 2) == 0;
            char what[96];
            std::snprintf(what, sizeof what, "%-10s alone (C %s the cfg run's; cos to CPU %.5f)", name.c_str(),
                          same ? "==" : "!=", cmin);
            bench(what, [&] {
                o.start();
                o.wait();
            }, 60);
        }
        // two ops in one runlist without a cfg
        const Shape sh = shape_of(n.sched, "qkv");
        xrt::bo av = view_a(512 * sh.K * 2), c0(n.c, 512 * sh.N * 2, 0), c1(n.c, 512 * sh.N * 2, 512 * sh.N * 2), wv2(n.w, sh.K * sh.N * 9 / 8, 0);
        xrt::run o0 = n.op("qkv_m512", av, wv2, c0), o1 = n.op("qkv_m512", av, wv2, c1);
        bench("runlist [qkv_m512, qkv_m512], no cfg", [&] {
            xrt::runlist l(n.ctx);
            l.add(o0);
            l.add(o1);
            Npu::run_list(l);
        }, 60);
    }

    // 5. the syncs
    for (size_t bytes : {size_t(2048), size_t(65536), size_t(2) << 20, size_t(8) << 20}) {
        char what[96];
        std::snprintf(what, sizeof what, "A sync to the device, %zu bytes", bytes);
        bench(what, [&] { n.a.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0); }, iters);
        std::snprintf(what, sizeof what, "C sync from the device, %zu bytes", bytes);
        bench(what, [&] { n.c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0); }, iters);
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------- the decoder

constexpr size_t L_ = 28, D_ = 1024, H_ = 16, KV_ = 8, HD_ = 128, F_ = 3072, QD_ = H_ * HD_, KVD_ = KV_ * HD_;
constexpr size_t QKV_ = QD_ + 2 * KVD_;
constexpr double THETA = 1e6;
constexpr float EPS = 1e-6f;

struct PackedLinear {
    cpu_text::avector<uint16_t> w;
    cpu_text::Linear L;
    PackedLinear() = default;
    PackedLinear(const std::vector<float>& f, size_t out, size_t in) {
        w.resize(out * in);
        for (size_t o0 = 0; o0 < out; o0 += 64) {
            const size_t width = std::min<size_t>(64, out - o0);
            uint16_t* grp = w.data() + o0 * in;
            for (size_t o = 0; o < width; ++o)
                for (size_t i = 0; i < in; ++i) grp[(i / 2) * width * 2 + o * 2 + i % 2] = cpu_text::to_bf16(f[(o0 + o) * in + i]);
        }
        L.w = w.data();
        L.b = nullptr;
        L.out = out;
        L.in = in;
    }
};

struct Layer {
    std::vector<float> in, post, qn, kn;
    PackedLinear qkv, o, gu, down;
};

// NPU slots of a layer: (program shape, K, N, offset in the weight buffer)
struct Slot {
    std::string shape;
    size_t K, N, off, bytes;
};
enum { S_QKV, S_O, S_GATE, S_UP, S_DOWN, S_COUNT };
const char* kSlotShape[S_COUNT] = {"ffa", "pw2", "qkv", "qkv", "ffb"};

// B [K, N] of W [out, in] (rows of the inputs past in zero)
std::vector<float> transpose_into(const float* w, size_t out, size_t in, size_t K, size_t N) {
    std::vector<float> b(K * N, 0.f);
    for (size_t o = 0; o < out && o < N; ++o)
        for (size_t i = 0; i < in; ++i) b[i * N + o] = w[o * in + i];
    return b;
}

struct Model {
    std::unique_ptr<gguf::File> g;
    std::vector<Layer> layers;
    std::vector<float> norm;
    PackedLinear head;                      // tied embedding, [vocab, D]
    std::vector<float> embed;               // [vocab, D]
    size_t vocab = 0;
    std::vector<float> inv;                 // RoPE

    explicit Model(const fs::path& file) {
        const auto t0 = clk::now();
        g = std::make_unique<gguf::File>(file);
        const std::string w = "weights/llm.";
        layers.resize(L_);
        for (size_t l = 0; l < L_; ++l) {
            const std::string p = w + "layers." + std::to_string(l) + ".";
            Layer& L = layers[l];
            L.in = g->floats(p + "input_layernorm.weight", D_);
            L.post = g->floats(p + "post_attention_layernorm.weight", D_);
            L.qn = g->floats(p + "self_attn.q_norm.weight", HD_);
            L.kn = g->floats(p + "self_attn.k_norm.weight", HD_);
        }
        norm = g->floats(w + "norm.weight", D_);
        const gguf::Tensor& e = g->tensor(w + "embed_tokens.weight");
        vocab = static_cast<size_t>(e.shape.front());      // PyTorch order: [vocab, dim]
        embed = g->floats(w + "embed_tokens.weight", vocab * D_);
        inv.resize(HD_ / 2);
        for (size_t i = 0; i < HD_ / 2; ++i)
            inv[i] = static_cast<float>(1.0 / std::pow(THETA, static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(HD_))));
        std::printf("model: vocab %zu, read in %.0f ms\n", vocab, ms_since(t0));
    }

    std::vector<float> f(const std::string& n, size_t count) const { return g->floats(n, count); }

    void pack_cpu() {
        const auto t0 = clk::now();
        const std::string w = "weights/llm.";
        npu_cache::parallel_for(L_, [&](size_t l) {
            const std::string p = w + "layers." + std::to_string(l) + ".";
            Layer& L = layers[l];
            std::vector<float> qkv = f(p + "self_attn.q_proj.weight", QD_ * D_);
            const std::vector<float> k = f(p + "self_attn.k_proj.weight", KVD_ * D_), v = f(p + "self_attn.v_proj.weight", KVD_ * D_);
            qkv.insert(qkv.end(), k.begin(), k.end());
            qkv.insert(qkv.end(), v.begin(), v.end());
            L.qkv = PackedLinear(qkv, QKV_, D_);
            L.o = PackedLinear(f(p + "self_attn.o_proj.weight", D_ * QD_), D_, QD_);
            std::vector<float> gu = f(p + "mlp.gate_proj.weight", F_ * D_);
            const std::vector<float> up = f(p + "mlp.up_proj.weight", F_ * D_);
            gu.insert(gu.end(), up.begin(), up.end());
            L.gu = PackedLinear(gu, 2 * F_, D_);
            L.down = PackedLinear(f(p + "mlp.down_proj.weight", D_ * F_), D_, F_);
        });
        head = PackedLinear(embed, vocab, D_);
        std::printf("model: CPU weights packed (bf16) in %.0f ms\n", ms_since(t0));
    }

    // the NPU's weight buffer: S_COUNT slots a layer
    std::vector<Slot> slots;
    size_t npu_bytes = 0;
    void plan_npu(const json& sched) {
        size_t off = 0;
        for (size_t l = 0; l < L_; ++l)
            for (int s = 0; s < S_COUNT; ++s) {
                const Shape sh = shape_of(sched, kSlotShape[s]);
                const size_t b = sh.K * sh.N * 9 / 8;
                slots.push_back({kSlotShape[s], sh.K, sh.N, off, b});
                off += (b + 4095) / 4096 * 4096;
            }
        npu_bytes = off;
    }

    void pack_npu(uint8_t* out) {
        const auto t0 = clk::now();
        const std::string w = "weights/llm.";
        npu_cache::parallel_for(L_ * S_COUNT, [&](size_t i) {
            const size_t l = i / S_COUNT;
            const int s = static_cast<int>(i % S_COUNT);
            const Slot& sl = slots[i];
            const std::string p = w + "layers." + std::to_string(l) + ".";
            std::vector<float> W;
            size_t out_n = 0, in_n = 0;
            if (s == S_QKV) {
                W = f(p + "self_attn.q_proj.weight", QD_ * D_);
                const std::vector<float> k = f(p + "self_attn.k_proj.weight", KVD_ * D_), v = f(p + "self_attn.v_proj.weight", KVD_ * D_);
                W.insert(W.end(), k.begin(), k.end());
                W.insert(W.end(), v.begin(), v.end());
                out_n = QKV_, in_n = D_;
            } else if (s == S_O) {
                W = f(p + "self_attn.o_proj.weight", D_ * QD_), out_n = D_, in_n = QD_;
            } else if (s == S_GATE) {
                W = f(p + "mlp.gate_proj.weight", F_ * D_), out_n = F_, in_n = D_;
            } else if (s == S_UP) {
                W = f(p + "mlp.up_proj.weight", F_ * D_), out_n = F_, in_n = D_;
            } else {
                W = f(p + "mlp.down_proj.weight", D_ * F_), out_n = D_, in_n = F_;
            }
            if (out_n != sl.N || in_n > sl.K) throw std::runtime_error("a slot is not its shape");
            const std::vector<float> B = transpose_into(W.data(), out_n, in_n, sl.K, sl.N);
            npu_cache::pack_b(B.data(), sl.K, sl.N, out + sl.off);
        });
        std::printf("model: NPU weights packed (bfp16, %.0f MB) in %.0f ms\n", npu_bytes / 1e6, ms_since(t0));
    }
};

// The KV cache of every layer: fp32 [cap][KVD] for keys and values (as Whisper's decoder keeps it).
struct Cache {
    size_t cap = 0, len = 0;
    std::vector<cpu_text::avector<float>> k, v;
    explicit Cache(size_t c) : cap(c) {
        k.assign(L_, cpu_text::avector<float>(c * KVD_, 0.f));
        v.assign(L_, cpu_text::avector<float>(c * KVD_, 0.f));
    }
    // len rows of small random keys and values (the speed runs: the scores' values do not change the time)
    void fill_random(size_t n, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, 0.5f);
        for (size_t l = 0; l < L_; ++l)
            for (size_t i = 0; i < n * KVD_; ++i) k[l][i] = nd(rng), v[l][i] = nd(rng);
        len = n;
    }
};

// Times of a step, ms
struct StepTime {
    double total = 0, npu_exec = 0, npu_sync = 0, host_io = 0, attn = 0, cpu_gemm = 0, other = 0, head = 0;
    void add(const StepTime& o) {
        total += o.total, npu_exec += o.npu_exec, npu_sync += o.npu_sync, host_io += o.host_io, attn += o.attn;
        cpu_gemm += o.cpu_gemm, other += o.other, head += o.head;
    }
};

class Decoder {
public:
    // nocfg: the GEMM set's configure run once here, the ops alone after it (the context runs nothing else)
    Decoder(Model& m, Npu* npu, bool nocfg = false)
        : m_(m), npu_(npu), nocfg_(nocfg), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        if (npu_)
            for (const Slot& sl : m_.slots) wviews_.emplace_back(npu_->w, sl.bytes, sl.off);
        if (npu_ && nocfg_) {
            xrt::run c = npu_->cfg_run();
            c.start();
            c.wait();
        }
    }

    // fn(r) for the rows: on this thread when they are few (the pool's threads sleep during the NPU's waits, and waking
    // them costs more than a few rows' work)
    template <class F>
    void rows(size_t R, const F& fn) {
        if (R <= 64) {
            for (size_t r = 0; r < R; ++r) fn(r);
        } else {
            pool_.run(R, fn);
        }
    }

    // R new rows (tokens ids) at positions cache.len.., with the cache; logits of every row into logits (null: no
    // head). Returns the times.
    StepTime step(Cache& c, const int32_t* ids, size_t R, std::vector<float>* logits, bool head_all_rows = false) {
        using namespace cpu_text;
        StepTime st;
        const auto t_step = clk::now();
        const size_t ldx = std::max({D_, F_, QD_}) + 32, p0 = c.len;
        if (p0 + R > c.cap) throw std::runtime_error("the cache is full");
        x_.resize(R * D_);
        for (size_t r = 0; r < R; ++r) std::memcpy(x_.data() + r * D_, m_.embed.data() + static_cast<size_t>(ids[r]) * D_, D_ * 4);
        qkv_.resize(R * QKV_), core_.resize(R * QD_), gu_.resize(R * 2 * F_), xb_.resize(R * ldx), tmp_.resize(R * D_);
        // RoPE of the rows' positions (fp32 angles)
        cs_.resize(R * HD_ / 2), sn_.resize(R * HD_ / 2);
        for (size_t r = 0; r < R; ++r)
            for (size_t i = 0; i < HD_ / 2; ++i) {
                const float a = static_cast<float>(p0 + r) * m_.inv[i];
                cs_[r * HD_ / 2 + i] = std::cos(a);
                sn_[r * HD_ / 2 + i] = std::sin(a);
            }
        const float scale = 1.f / std::sqrt(static_cast<float>(HD_));
        if (npu_ && nocfg_ && cfg_per_step) {
            // the GEMM set's configure run once a step: the context may have lost its cores' state while idle
            const auto t = clk::now();
            xrt::run cr = npu_->cfg_run();
            cr.start();
            cr.wait();
            st.npu_exec += ms_since(t);
        }
        for (size_t l = 0; l < layers_used; ++l) {
            const Layer& L = m_.layers[l];
            auto t = clk::now();
            rows(R, [&](size_t r) { bf16_row(isa_, x_.data() + r * D_, L.in.data(), rms_scale(x_.data() + r * D_, D_, EPS), xb_.data() + r * ldx, D_); });
            st.other += ms_since(t);
            linear(st, l, S_QKV, &L.qkv.L, R, ldx, qkv_.data(), QKV_, false);
            t = clk::now();
            rows(R,[&](size_t r) {
                for (size_t h = 0; h < H_ + KV_; ++h) {
                    float* v = qkv_.data() + r * QKV_ + h * HD_;
                    rms_row(v, v, HD_, h < H_ ? L.qn.data() : L.kn.data(), EPS);
                    rotate(v, HD_ / 2, 0, HD_ / 2, cs_.data() + r * HD_ / 2, sn_.data() + r * HD_ / 2);
                }
                std::memcpy(c.k[l].data() + (p0 + r) * KVD_, qkv_.data() + r * QKV_ + QD_, KVD_ * 4);
                std::memcpy(c.v[l].data() + (p0 + r) * KVD_, qkv_.data() + r * QKV_ + QD_ + KVD_, KVD_ * 4);
            });
            st.other += ms_since(t);
            t = clk::now();
            attend(c, l, p0, R, scale);
            st.attn += ms_since(t);
            t = clk::now();
            rows(R,[&](size_t r) { bf16_row(isa_, core_.data() + r * QD_, nullptr, 1.f, xb_.data() + r * ldx, QD_); });
            st.other += ms_since(t);
            linear(st, l, S_O, &L.o.L, R, ldx, x_.data(), D_, true);
            t = clk::now();
            rows(R, [&](size_t r) { bf16_row(isa_, x_.data() + r * D_, L.post.data(), rms_scale(x_.data() + r * D_, D_, EPS), xb_.data() + r * ldx, D_); });
            st.other += ms_since(t);
            if (npu_) {
                gate_up_npu(st, l, R, ldx);
            } else {
                t = clk::now();
                gemm(pool_, isa_, R, {{xb_.data(), ldx, &L.gu.L, gu_.data(), 2 * F_, false}});
                st.cpu_gemm += ms_since(t);
            }
            t = clk::now();
            rows(R,[&](size_t r) {
                float* gg = gu_.data() + r * 2 * F_;
                sigmoid_row(isa_, gg, F_, true);
                bf16_row(isa_, gg, gg + F_, 1.f, xb_.data() + r * ldx, F_);
            });
            st.other += ms_since(t);
            linear(st, l, S_DOWN, &L.down.L, R, ldx, x_.data(), D_, true);
        }
        c.len += R;
        if (logits) {
            const auto t = clk::now();
            const size_t r0 = head_all_rows ? 0 : R - 1, n = R - r0;
            pool_.run(n, [&](size_t i) {
                rms_row(x_.data() + (r0 + i) * D_, tmp_.data() + i * D_, D_, m_.norm.data(), EPS);
                bf16_row(isa_, tmp_.data() + i * D_, nullptr, 1.f, xb_.data() + i * ldx, D_);
            });
            logits->resize(n * m_.vocab);
            gemm(pool_, isa_, n, {{xb_.data(), ldx, &m_.head.L, logits->data(), m_.vocab, false}});
            st.head = ms_since(t);
        }
        st.total = ms_since(t_step);
        return st;
    }

private:
    // y (+)= xb W^T for a layer's slot: the CPU's GEMM, or the NPU's (rows of A from xb, C read back)
    void linear(StepTime& st, size_t l, int s, const cpu_text::Linear* L, size_t R, size_t ldx, float* y, size_t ldy, bool add) {
        if (!npu_) {
            const auto t = clk::now();
            cpu_text::gemm(pool_, isa_, R, {{xb_.data(), ldx, L, y, ldy, add}});
            st.cpu_gemm += ms_since(t);
            return;
        }
        const Slot& sl = m_.slots[l * S_COUNT + s];
        const std::string prog = sl.shape + "_m" + std::to_string(m_for(R));
        auto t = clk::now();
        write_a(R, ldx, L->in, sl.K, 0);
        st.host_io += ms_since(t);
        t = clk::now();
        npu_->a.sync(XCL_BO_SYNC_BO_TO_DEVICE, R * sl.K * 2, 0);
        st.npu_sync += ms_since(t);
        t = clk::now();
        {
            const size_t M = m_for(R);
            xrt::bo av(npu_->a, M * sl.K * 2, 0), cv(npu_->c, M * sl.N * 2, 0);
            xrt::run op = npu_->op(prog, av, wviews_[l * S_COUNT + s], cv);
            if (nocfg_) {
                op.start();
                op.wait();
            } else {
                xrt::runlist list(npu_->ctx);
                xrt::run cf = npu_->cfg_run();
                list.add(cf);
                list.add(op);
                Npu::run_list(list);
            }
        }
        st.npu_exec += ms_since(t);
        t = clk::now();
        npu_->c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, R * sl.N * 2, 0);
        st.npu_sync += ms_since(t);
        t = clk::now();
        const uint16_t* c = npu_->c.map<const uint16_t*>();
        const size_t N = sl.N;
        rows(R,[&](size_t r) {
            float* yr = y + r * ldy;
            const uint16_t* cr = c + r * N;
            if (add)
                for (size_t n = 0; n < N; ++n) yr[n] += cpu_text::bf16_to_f32(cr[n]);
            else
                for (size_t n = 0; n < N; ++n) yr[n] = cpu_text::bf16_to_f32(cr[n]);
        });
        st.host_io += ms_since(t);
    }

    // gate and up: two ops of one runlist, C at two offsets; gu_ [R, gate F | up F]
    void gate_up_npu(StepTime& st, size_t l, size_t R, size_t ldx) {
        const Slot& sg = m_.slots[l * S_COUNT + S_GATE];
        const size_t M = m_for(R), cup = M * sg.N * 2;
        auto t = clk::now();
        write_a(R, ldx, D_, sg.K, 0);
        st.host_io += ms_since(t);
        t = clk::now();
        npu_->a.sync(XCL_BO_SYNC_BO_TO_DEVICE, R * sg.K * 2, 0);
        st.npu_sync += ms_since(t);
        t = clk::now();
        {
            const std::string prog = sg.shape + "_m" + std::to_string(M);
            xrt::bo av(npu_->a, M * sg.K * 2, 0), cg(npu_->c, M * sg.N * 2, 0), cu(npu_->c, M * sg.N * 2, cup);
            xrt::runlist list(npu_->ctx);
            xrt::run og = npu_->op(prog, av, wviews_[l * S_COUNT + S_GATE], cg);
            xrt::run ou = npu_->op(prog, av, wviews_[l * S_COUNT + S_UP], cu);
            std::optional<xrt::run> cf;
            if (!nocfg_) {
                cf.emplace(npu_->cfg_run());
                list.add(*cf);
            }
            list.add(og);
            list.add(ou);
            Npu::run_list(list);
        }
        st.npu_exec += ms_since(t);
        t = clk::now();
        npu_->c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, R * sg.N * 2, 0);
        npu_->c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, R * sg.N * 2, cup);
        st.npu_sync += ms_since(t);
        t = clk::now();
        const uint16_t* c = npu_->c.map<const uint16_t*>();
        const uint16_t* u = c + cup / 2;
        rows(R,[&](size_t r) {
            float* g = gu_.data() + r * 2 * F_;
            for (size_t n = 0; n < F_; ++n) g[n] = cpu_text::bf16_to_f32(c[r * F_ + n]), g[F_ + n] = cpu_text::bf16_to_f32(u[r * F_ + n]);
        });
        st.host_io += ms_since(t);
    }

    static size_t m_for(size_t R) {
        if (R <= 512) return 512;
        if (R <= 1024) return 1024;
        if (R <= 1536) return 1536;
        throw std::runtime_error("more rows than the GEMMs hold");
    }

    void write_a(size_t R, size_t ldx, size_t in, size_t K, size_t off) {
        uint16_t* a = npu_->a.map<uint16_t*>() + off;
        for (size_t r = 0; r < R; ++r) {
            std::memcpy(a + r * K, xb_.data() + r * ldx, in * 2);
            if (K > in) std::memset(a + r * K + in, 0, (K - in) * 2);
        }
    }

    // Attention of the R new rows over the cache (row r sees keys 0 .. p0 + r), the keys split in chunks of CH across
    // the threads (split-K, merged by their maxima). A job is one key / value head and one chunk: each key and value
    // row is read once for all R rows and both query heads of the group (AVX-512, fp32).
    void attend(const Cache& c, size_t l, size_t p0, size_t R, float scale) {
        constexpr size_t G = H_ / KV_, CH = 256;
        const size_t n_all = p0 + R, chunks = (n_all + CH - 1) / CH, Q = R * G;
        part_m_.assign(KV_ * chunks * Q, -INFINITY);
        part_z_.assign(KV_ * chunks * Q, 0.f);
        part_o_.resize(KV_ * chunks * Q * HD_);
        const auto job_fn = [&](size_t job) {
            const size_t g = job / chunks, ch = job % chunks, j0 = ch * CH, j1 = std::min(n_all, j0 + CH), nj = j1 - j0;
            const float* kc = c.k[l].data();
            const float* vc = c.v[l].data();
            thread_local std::vector<float> sbuf, abuf;
            sbuf.resize(Q * CH);
            abuf.assign(Q * HD_, 0.f);
            float* s = sbuf.data();
            // scores
            for (size_t j = j0; j < j1; ++j) {
                const float* kj = kc + j * KVD_ + g * HD_;
                __m512 k[8];
                for (int e = 0; e < 8; ++e) k[e] = _mm512_loadu_ps(kj + 16 * e);
                for (size_t r = 0; r < R; ++r)
                    for (size_t h = 0; h < G; ++h) {
                        float* sq = s + (r * G + h) * CH + (j - j0);
                        if (j > p0 + r) {
                            *sq = -INFINITY;
                            continue;
                        }
                        const float* q = qkv_.data() + r * QKV_ + (g * G + h) * HD_;
                        __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(q), k[0]);
                        for (int e = 1; e < 8; ++e) acc = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * e), k[e], acc);
                        *sq = _mm512_reduce_add_ps(acc) * scale;
                    }
            }
            // softmax within the chunk
            for (size_t qi = 0; qi < Q; ++qi) {
                float* sq = s + qi * CH;
                float mx = -INFINITY;
                for (size_t j = 0; j < nj; ++j) mx = std::max(mx, sq[j]);
                float z = 0.f;
                if (mx != -INFINITY)
                    for (size_t j = 0; j < nj; ++j) {
                        sq[j] = sq[j] == -INFINITY ? 0.f : std::exp(sq[j] - mx);
                        z += sq[j];
                    }
                part_m_[job * Q + qi] = mx;
                part_z_[job * Q + qi] = z;
            }
            // values
            for (size_t j = j0; j < j1; ++j) {
                const float* vj = vc + j * KVD_ + g * HD_;
                __m512 v[8];
                for (int e = 0; e < 8; ++e) v[e] = _mm512_loadu_ps(vj + 16 * e);
                for (size_t qi = 0; qi < Q; ++qi) {
                    const float p = s[qi * CH + (j - j0)];
                    if (p == 0.f || part_m_[job * Q + qi] == -INFINITY) continue;
                    const __m512 pp = _mm512_set1_ps(p);
                    float* a = abuf.data() + qi * HD_;
                    for (int e = 0; e < 8; ++e) _mm512_storeu_ps(a + 16 * e, _mm512_fmadd_ps(pp, v[e], _mm512_loadu_ps(a + 16 * e)));
                }
            }
            std::memcpy(part_o_.data() + job * Q * HD_, abuf.data(), Q * HD_ * sizeof(float));
        };
        if (KV_ * chunks == 1) job_fn(0);
        else pool_.run(KV_ * chunks, job_fn);
        // merge the chunks
        rows(KV_ * Q, [&](size_t gq) {
            const size_t g = gq / Q, qi = gq % Q, r = qi / G, h = qi % G;
            float M = -INFINITY;
            for (size_t ch = 0; ch < chunks; ++ch) M = std::max(M, part_m_[(g * chunks + ch) * Q + qi]);
            double z = 0;
            float acc[HD_] = {};
            for (size_t ch = 0; ch < chunks; ++ch) {
                const size_t idx = (g * chunks + ch) * Q + qi;
                if (part_m_[idx] == -INFINITY) continue;
                const float w = std::exp(part_m_[idx] - M);
                z += static_cast<double>(part_z_[idx]) * w;
                const float* o = part_o_.data() + idx * HD_;
                for (size_t e = 0; e < HD_; ++e) acc[e] += w * o[e];
            }
            float* out = core_.data() + r * QD_ + (g * G + h) * HD_;
            const float inv = static_cast<float>(1.0 / z);
            for (size_t e = 0; e < HD_; ++e) out[e] = acc[e] * inv;
        });
    }

public:
    bool cfg_per_step = true;
    size_t layers_used = L_;          // fewer: a depth transformer's cost (the first n layers)

private:
    Model& m_;
    Npu* npu_;
    bool nocfg_ = false;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    std::vector<xrt::bo> wviews_;
    cpu_text::avector<float> x_, qkv_, core_, gu_, tmp_;
    cpu_text::avector<uint16_t> xb_;
    std::vector<float> cs_, sn_, part_m_, part_z_, part_o_;
};

double cosine(const float* a, const float* b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) ab += static_cast<double>(a[i]) * b[i], aa += static_cast<double>(a[i]) * a[i], bb += static_cast<double>(b[i]) * b[i];
    return ab / std::sqrt(aa * bb);
}

size_t argmax(const float* a, size_t n) { return static_cast<size_t>(std::max_element(a, a + n) - a); }

int decode(const fs::path& file, const fs::path& set, const std::vector<std::string>& opts) {
    bool npu_on = true, cpu_on = true, nocfg = false, numerics = true, cfg_once = false;
    int gen = 32, reps = 12;
    size_t layers = L_;
    std::vector<size_t> Ls = {256, 1024, 2048, 4096}, Rs = {1, 8, 32};
    for (const auto& o : opts) {
        if (o == "--cpu-only") npu_on = false;
        if (o == "--npu-only") cpu_on = false;
        if (o == "--nocfg") nocfg = true;                      // a configure run once a step, the ops alone
        if (o == "--cfg-once") nocfg = true, cfg_once = true;  // one configure run at the start (unsafe after idle)
        if (o == "--no-numerics") numerics = false;
        if (o.rfind("--L=", 0) == 0) Ls = {std::stoul(o.substr(4))};
        if (o.rfind("--layers=", 0) == 0) layers = std::stoul(o.substr(9));
        if (o.rfind("--rows=", 0) == 0) Rs = {std::stoul(o.substr(7))};
        if (o.rfind("--gen=", 0) == 0) gen = std::stoi(o.substr(6));
        if (o.rfind("--reps=", 0) == 0) reps = std::stoi(o.substr(7));
    }
    Model m(file);
    m.pack_cpu();
    std::unique_ptr<Npu> npu;
    if (npu_on) {
        const auto t0 = clk::now();
        npu = std::make_unique<Npu>(set);
        m.plan_npu(npu->sched);
        npu->weights(m.npu_bytes);
        m.pack_npu(npu->w.map<uint8_t*>());
        npu->w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        std::printf("npu: context, kernels and weights in %.0f ms\n", ms_since(t0));
    }
    Decoder cpu(m, nullptr);
    std::unique_ptr<Decoder> hyb;
    if (npu) hyb = std::make_unique<Decoder>(m, npu.get(), nocfg);
    if (hyb) hyb->cfg_per_step = !cfg_once;
    cpu.layers_used = layers;
    if (hyb) hyb->layers_used = layers;

    // ---- numerics: a prompt, then greedy generation on the CPU; the NPU path teacher-forced on the CPU's tokens
    // (logits compared each step) and free-running (its own greedy tokens)
    const std::vector<int32_t> prompt = {785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 576, 6722, 315, 9625, 374, 12095};
    if (hyb && numerics) {
        Cache cc(4096), cn(4096), cf(4096);
        std::vector<float> lc, ln, lf;
        cpu.step(cc, prompt.data(), prompt.size(), &lc, true);
        hyb->step(cn, prompt.data(), prompt.size(), &ln, true);
        hyb->step(cf, prompt.data(), prompt.size(), &lf, false);
        double cmin = 1, csum = 0;
        size_t agree = 0;
        for (size_t r = 0; r < prompt.size(); ++r) {
            const double cs = cosine(lc.data() + r * m.vocab, ln.data() + r * m.vocab, m.vocab);
            cmin = std::min(cmin, cs), csum += cs;
            agree += argmax(lc.data() + r * m.vocab, m.vocab) == argmax(ln.data() + r * m.vocab, m.vocab);
        }
        std::printf("numerics: prefill of %zu rows (one step): logits cosine mean %.5f min %.5f, top-1 %zu / %zu\n", prompt.size(),
                    csum / prompt.size(), cmin, agree, prompt.size());
        std::vector<int32_t> tc, tf;
        int32_t next_c = static_cast<int32_t>(argmax(lc.data() + (prompt.size() - 1) * m.vocab, m.vocab));
        int32_t next_f = static_cast<int32_t>(argmax(lf.data(), m.vocab));
        cmin = 1, csum = 0, agree = 0;
        for (int i = 0; i < gen; ++i) {
            tc.push_back(next_c), tf.push_back(next_f);
            cpu.step(cc, &next_c, 1, &lc);
            hyb->step(cn, &next_c, 1, &ln);          // teacher-forced
            hyb->step(cf, &next_f, 1, &lf);          // free
            const double cs = cosine(lc.data(), ln.data(), m.vocab);
            cmin = std::min(cmin, cs), csum += cs;
            agree += argmax(lc.data(), m.vocab) == argmax(ln.data(), m.vocab);
            next_c = static_cast<int32_t>(argmax(lc.data(), m.vocab));
            next_f = static_cast<int32_t>(argmax(lf.data(), m.vocab));
        }
        size_t same = 0;
        while (same < tc.size() && tc[same] == tf[same]) ++same;
        std::printf("numerics: %d greedy steps, teacher-forced logits cosine mean %.5f min %.5f, top-1 %zu / %d; free-running greedy "
                    "identical for the first %zu of %d tokens\n", gen, csum / gen, cmin, agree, gen, same, gen);
        std::printf("  CPU tokens:");
        for (int32_t t : tc) std::printf(" %d", t);
        std::printf("\n  NPU tokens:");
        for (int32_t t : tf) std::printf(" %d", t);
        std::printf("\n");
        // varied tokens (the greedy run of a model that is not a text LM repeats itself): 96 steps of one row each,
        // then 4 steps of 8 rows, teacher-forced, from a cache of the prompt
        std::mt19937 rng(11);
        std::uniform_int_distribution<int32_t> tok(100, 150000);
        Cache c2(4096), n2(4096);
        cpu.step(c2, prompt.data(), prompt.size(), nullptr);
        hyb->step(n2, prompt.data(), prompt.size(), nullptr);
        cmin = 1, csum = 0, agree = 0;
        size_t count = 0, top5 = 0;
        for (int i = 0; i < 128; ++i) {
            const size_t R = i < 96 ? 1 : 8;
            if (i >= 96 + 4) break;
            std::vector<int32_t> ids(R);
            for (auto& t : ids) t = tok(rng);
            cpu.step(c2, ids.data(), R, &lc, true);
            hyb->step(n2, ids.data(), R, &ln, true);
            for (size_t r = 0; r < R; ++r) {
                const float* a = lc.data() + r * m.vocab;
                const float* b = ln.data() + r * m.vocab;
                const double cs = cosine(a, b, m.vocab);
                cmin = std::min(cmin, cs), csum += cs, ++count;
                const size_t ta = argmax(a, m.vocab), tb = argmax(b, m.vocab);
                agree += ta == tb;
                // the NPU's best among the CPU's 5 best
                std::vector<size_t> idx(m.vocab);
                for (size_t v = 0; v < m.vocab; ++v) idx[v] = v;
                std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](size_t x, size_t y) { return a[x] > a[y]; });
                top5 += std::find(idx.begin(), idx.begin() + 5, tb) != idx.begin() + 5;
            }
        }
        std::printf("numerics: %zu teacher-forced rows of random tokens (96 steps of 1 row, 4 of 8): logits cosine mean %.5f min %.5f, "
                    "top-1 %zu / %zu, NPU's top-1 in the CPU's top-5 %zu / %zu\n", count, csum / count, cmin, agree, count, top5, count);
    }

    // ---- speed: per L (the cache filled with random rows) and rows a step
    const auto run_speed = [&](Decoder& d, const char* name) {
        std::printf("speed %s (median of %d steps; the head separately, rows' last only):\n", name, reps);
        std::printf("  %5s %4s | %9s %8s | %8s %8s %8s %8s %8s %8s | %8s\n", "L", "rows", "ms/step", "steps/s", "npu_exec", "npu_sync",
                    "host_io", "cpu_gemm", "attn", "other", "head");
        for (size_t L : Ls)
            for (size_t R : Rs) {
                Cache c(L + R + 8);
                c.fill_random(L, 7);
                std::vector<int32_t> ids(R, 1000);
                std::vector<float> lg;
                std::vector<StepTime> ts;
                for (int i = 0; i < reps + 2; ++i) {
                    c.len = L;
                    const StepTime t = d.step(c, ids.data(), R, &lg);
                    if (i >= 2) ts.push_back(t);
                }
                std::sort(ts.begin(), ts.end(), [](const StepTime& a, const StepTime& b) { return a.total < b.total; });
                const StepTime& t = ts[ts.size() / 2];
                std::printf("  %5zu %4zu | %9.2f %8.1f | %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f | %8.2f\n", L, R, t.total - t.head,
                            1000.0 / (t.total - t.head), t.npu_exec, t.npu_sync, t.host_io, t.cpu_gemm, t.attn, t.other, t.head);
                std::fflush(stdout);
            }
    };
    if (cpu_on) run_speed(cpu, "CPU (variant c: bf16 GEMMs on 16 threads, fp32 attention over an fp32 cache)");
    if (hyb) run_speed(*hyb, nocfg ? (cfg_once ? "hybrid (variant b: GEMMs on the NPU at M 512, one configure run at the start, attention on the CPU)"
                                               : "hybrid (variant b: GEMMs on the NPU at M 512, a configure run a step, attention on the CPU)")
                                   : "hybrid (variant b: GEMMs on the NPU at M 512, a configure run each dispatch, attention on the CPU)");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc >= 3 && std::string(argv[1]) == "dispatch") return dispatch(fs::u8path(argv[2]));
        if (argc >= 4 && std::string(argv[1]) == "decode") {
            std::vector<std::string> opts(argv + 4, argv + argc);
            return decode(fs::u8path(argv[2]), fs::u8path(argv[3]), opts);
        }
        std::fprintf(stderr, "usage: tokentest dispatch <set> | decode <gguf> <set> [--cpu-only|--npu-only] [--gen=N] [--reps=N]\n");
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

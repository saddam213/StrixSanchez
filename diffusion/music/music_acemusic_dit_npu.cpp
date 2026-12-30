// ACE Music's flow transformer on the NPU (music_acemusic_dit_npu.hpp): the packing of its layers for the ACEMusic-DiT-NPU2
// kernel set (acemusic_dit_pipeline.py's layer_weights) and their runner.
//
// A layer is three programs: from the normed rows Zn to the mixer's wide rows W, from the mixer's rows MIX to its output AO, and
// from Zn to the MLP's AO. The host's part between two of them reads the rows as the device leaves them (bf16) and writes the
// next ones; the residual stream stays with the host in fp32. The kernel set has the programs for every 512 rows: an evaluation
// takes the smallest count that holds its rows, and what the rows past them give is not read.
//
// The NPU lock (npu_lock.hpp) is taken here: while buffers, kernels and the hardware context are made and let go of, and for a
// program's run. The request holds none, so a chat in another process gets its tokens during the host's parts. Beside a process
// with longer turns (an image's steps) a turn is as long as the wait for it, over the host's parts too: an evaluation has 72
// programs, and each would be a wait.
#include "music_acemusic_dit_npu.hpp"

#include "flex_runner.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "npu_cache.hpp"
#include "npu_lock.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::music::acemusicnpu {

namespace {

constexpr const char* kPackFormat = "strixflow-acemusic-dit-pack-v1";
constexpr const char* kBundleFormat = "strixflow-acemusic-dit-bundle-v1";
constexpr const char* kPackFolder = "dit";                   // of the GGUF's cache folder, whose own files are the decoder's
constexpr const char* kLayersFile = "layers.bin";
constexpr const char* kLayers = "dit/model.transformer.layers.";
constexpr size_t kTile = 128;                                // dit_gemm's N tile

bool timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRIXFLOW_TIMING");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::string layer_of(size_t l) { return kLayers + std::to_string(l) + "."; }

// ---- the kernel set's plan (model_bundle.json)

struct Weight {
    std::string name;                             // in, out, ffin, ffout
    size_t K = 0, N = 0, offset = 0, bytes = 0;   // packed [K, N], its place in the layer
};

struct Kind {
    size_t wide = 0, bytes = 0;                   // the values of a wide row, a layer's bytes
    std::vector<Weight> weights;
};

struct Layer {
    bool full = false;                            // an attention, else a DeltaNet
    size_t offset = 0;                            // of its weights
};

struct Plan {
    std::string layout;
    size_t hidden = 0, mlp = 0, weight_bytes = 0;
    std::vector<size_t> rows;                     // the row counts there are programs for
    std::array<Kind, 2> kinds;                    // a DeltaNet's, an attention's
    std::vector<Layer> layers;

    const Kind& kind(size_t l) const { return kinds[layers[l].full ? 1 : 0]; }
};

Plan plan_of(const KernelStore& kernels) {
    const json manifest = kernels.json("flex_kernels.json"), b = kernels.json("model_bundle.json");
    if (b.value("format", std::string()) != kBundleFormat || b.at("layout") != manifest.at("layout"))
        throw std::runtime_error("acemusic: " + kernels.describe() + "'s model_bundle.json is not this library's or not its kernels' layout");
    Plan p;
    p.layout = b.at("layout").get<std::string>();
    p.hidden = b.at("hidden").get<size_t>();
    p.mlp = b.at("mlp").get<size_t>();
    p.weight_bytes = b.at("weight_bytes").get<size_t>();
    p.rows = b.at("rows").get<std::vector<size_t>>();
    for (size_t i = 0; i < p.kinds.size(); ++i) {
        const json& e = b.at("kinds").at(i == 0 ? "delta" : "full");
        Kind& k = p.kinds[i];
        k.wide = e.at("wide").get<size_t>();
        k.bytes = e.at("bytes").get<size_t>();
        for (auto& [name, t] : e.at("weights").items()) {
            const Weight w{name, t.at("K").get<size_t>(), t.at("N").get<size_t>(), t.at("offset").get<size_t>(), t.at("bytes").get<size_t>()};
            if (w.N % kTile != 0 || w.bytes != w.K * w.N * 9 / 8 || w.offset + w.bytes > k.bytes)
                throw std::runtime_error("acemusic: the bundle's table of " + name + " is not its packing's");
            k.weights.push_back(w);
        }
    }
    size_t end = 0;
    for (const json& e : b.at("layers")) {
        p.layers.push_back({e.at("kind").get<std::string>() == "full", e.at("offset").get<size_t>()});
        if (p.layers.back().offset != end) throw std::runtime_error("acemusic: the bundle's layers do not follow each other");
        end += p.kind(p.layers.size() - 1).bytes;
    }
    if (end != p.weight_bytes || p.rows.empty() || !std::is_sorted(p.rows.begin(), p.rows.end()))
        throw std::runtime_error("acemusic: the kernel set's model_bundle.json is not this library's plan");
    return p;
}

// ---- the packing (acemusic_dit_pipeline.py layer_weights)

// The GGUF's tensors [out, in] a weight's columns are the rows of, one after the other
std::vector<std::string> sources_of(bool full, const std::string& weight) {
    if (weight == "in")
        return full ? std::vector<std::string>{"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"}
                    : std::vector<std::string>{"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"};
    if (weight == "out") return {full ? "self_attn.o_proj.weight" : "linear_attn.out_proj.weight"};
    if (weight == "ffin") return {"mlp.gate_proj.weight", "mlp.up_proj.weight"};
    if (weight == "ffout") return {"mlp.down_proj.weight"};
    throw std::runtime_error("acemusic: the bundle names a weight the packer does not know: " + weight);
}

// layers.bin: the layers one after the other, a layer written when it is packed
void pack_layers(const gguf::File& g, const Plan& plan, const fs::path& file) {
    if (g.has_tensor(layer_of(plan.layers.size()) + "input_layernorm.weight"))
        throw std::runtime_error("acemusic: the flow transformer has more layers than the kernel set's " + std::to_string(plan.layers.size()));
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> out;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const Kind& kind = plan.kind(l);
        struct Part {
            const Weight* weight;
            std::vector<const gguf::Tensor*> tensors;
            size_t tile;
        };
        std::vector<Part> parts;
        for (const Weight& w : kind.weights) {
            std::vector<const gguf::Tensor*> tensors;
            size_t columns = 0;
            for (const std::string& name : sources_of(plan.layers[l].full, w.name)) {
                const gguf::Tensor& t = g.tensor(layer_of(l) + name);
                uint64_t values = 0, bytes = 0;
                if (t.shape.size() != 2 || static_cast<size_t>(t.shape[1]) != w.K || !gguf::block_of(t.type, &values, &bytes) || w.K % values != 0)
                    throw std::runtime_error("acemusic: " + layer_of(l) + name + " has not the shape the kernel set is for");
                columns += static_cast<size_t>(t.shape[0]);
                tensors.push_back(&t);
            }
            if (columns != w.N) throw std::runtime_error("acemusic: " + layer_of(l) + "'s " + w.name + " has not the size the kernel set is for");
            for (size_t t = 0; t < w.N / kTile; ++t) parts.push_back({&w, tensors, t});
        }
        out.assign(kind.bytes, 0);
        npu_cache::parallel_for(parts.size(), [&](size_t i) {
            const Weight& w = *parts[i].weight;
            std::vector<float> tile(w.K * kTile), row(w.K);
            for (size_t n = 0; n < kTile; ++n) {
                // dit_gemm's SwiGLU epilogue: a tile is 64 columns of the gate and the 64 of the values it opens
                size_t from = parts[i].tile * kTile + n;
                if (w.name == "ffin") from = (n < kTile / 2 ? 0 : w.N / 2) + parts[i].tile * kTile / 2 + n % (kTile / 2);
                size_t s = 0;
                while (from >= static_cast<size_t>(parts[i].tensors[s]->shape[0])) from -= static_cast<size_t>(parts[i].tensors[s++]->shape[0]);
                const gguf::Tensor& t = *parts[i].tensors[s];
                uint64_t values = 0, bytes = 0;
                gguf::block_of(t.type, &values, &bytes);
                gguf::dequantize(t.type, g.data(t) + from * (w.K / values) * bytes, w.K, row.data());
                for (size_t k = 0; k < w.K; ++k) tile[k * kTile + n] = row[k];
            }
            // pack_b's order is N tile by N tile: a tile's bytes are where its own packing puts them
            npu_cache::pack_b(tile.data(), w.K, kTile, out.data() + w.offset + parts[i].tile * w.K * kTile * 9 / 8);
        });
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }
    f.close();
    if (!f) throw std::runtime_error("acemusic: cannot write " + path_utf8(file));
}

std::vector<float> one_plus(std::vector<float> w) {
    for (float& v : w) v += 1.f;
    return w;
}

// The lock for the programs of an evaluation: taken for one, and kept over the host's part after it while the turn is shorter
// than the wait for it was
class Turn {
public:
    explicit Turn(double& waits) : waits_(waits) {}
    void begin() {
        if (lock_) return;
        const auto t = Clock::now();
        lock_.emplace();
        from_ = Clock::now();
        waited_ = std::chrono::duration<double>(from_ - t).count();
        waits_ += waited_;
    }
    void end() {
        if (since(from_) >= waited_) lock_.reset();
    }

private:
    double& waits_;
    std::optional<npu_lock> lock_;
    Clock::time_point from_;
    double waited_ = 0;
};

}  // namespace

Pack ensure_dit_pack(const gguf::File& g, const KernelStore& kernels) {
    const auto t0 = Clock::now();
    const Plan plan = plan_of(kernels);
    Pack p;
    const json key = npu_cache::key_of(g, kPackFormat, kDitKernelFamily, plan.layout, {{kLayersFile, plan.weight_bytes}});
    p.dir = npu_cache::ensure(g, key, [&](const fs::path& out) {
        p.packed = true;
        pack_layers(g, plan, out / (std::string(kLayersFile) + ".part"));
    }, {}, kPackFolder);
    p.seconds = since(t0);
    if (timing()) std::fprintf(stderr, "  timing ace_music: the NPU cache %s (%s), %.2f s\n", path_utf8(p.dir).c_str(), p.packed ? "packed" : "found", p.seconds);
    return p;
}

// ---- the runner

struct Dit::Impl {
    // The programs of a row count: layer l's three begin at at[3 l], at[3 l + 1], at[3 l + 2]
    struct Programs {
        std::vector<flex::Op> ops;
        std::vector<size_t> at;
    };

    const DitShape shape;
    const Plan plan;
    std::vector<Mixer> mixer;                                // by layer
    std::vector<std::vector<float>> in_norm, post_norm;      // by layer: 1 + w
    Mixers host;
    xrt::device device;
    flex::Buffer weights;
    std::map<std::string, flex::Buffer> buffers;
    std::unique_ptr<flex::Runner> runner;
    std::map<size_t, Programs> programs;                     // by row count, made when a window first has it
    size_t turned = 0;                                       // the rows the host's RoPE tables are for
    Times times;

    Impl(const gguf::File& g, const KernelStore& kernels, cpu_text::Pool& pool, const DitShape& s) : shape(s), plan(plan_of(kernels)), host(pool, s.mixers) {
        const Mixers::Shape& m = shape.mixers;
        bool fits = plan.hidden == shape.hidden && plan.mlp == shape.mlp && plan.layers.size() == shape.layers &&
                    plan.kinds[0].wide == 4 * m.delta_heads * m.delta_width && plan.kinds[1].wide == 2 * (m.heads + m.kv_heads) * m.width &&
                    m.delta_heads * m.delta_width == shape.hidden && m.heads * m.width == shape.hidden;
        for (size_t l = 0; fits && l < shape.layers; ++l) fits = plan.layers[l].full == ((l + 1) % shape.interval == 0);
        if (!fits) throw std::runtime_error("acemusic: the kernel set is not for a flow transformer of this shape");
        for (size_t l = 0; l < shape.layers; ++l) {
            mixer.push_back(mixer_of(g, l));
            in_norm.push_back(one_plus(g.floats(layer_of(l) + "input_layernorm.weight", shape.hidden)));
            post_norm.push_back(one_plus(g.floats(layer_of(l) + "post_attention_layernorm.weight", shape.hidden)));
        }
    }

    Mixer mixer_of(const gguf::File& g, size_t l) const {
        const Mixers::Shape& s = shape.mixers;
        const std::string p = layer_of(l);
        Mixer m;
        m.full = plan.layers[l].full;
        if (m.full) {
            m.q_norm = one_plus(g.floats(p + "self_attn.q_norm.weight", s.width));
            m.k_norm = one_plus(g.floats(p + "self_attn.k_norm.weight", s.width));
        } else {
            const std::string a = p + "linear_attn.";
            const size_t channels = 3 * s.delta_heads * s.delta_width;
            m.backwards = l % 2 == 1;
            const std::vector<float> conv = g.floats(a + "conv1d.weight", channels * mixers::kTaps);
            m.taps.resize(conv.size());
            for (size_t c = 0; c < channels; ++c)
                for (size_t t = 0; t < mixers::kTaps; ++t) m.taps[t * channels + c] = conv[c * mixers::kTaps + t];
            m.shift = g.floats(a + "dt_bias", s.delta_heads);
            m.rate = g.floats(a + "A_log", s.delta_heads);
            for (float& v : m.rate) v = std::exp(v);
            m.norm = g.floats(a + "norm.weight", s.delta_width);
            std::vector<float> ab = g.floats(a + "in_proj_a.weight", s.delta_heads * shape.hidden);
            const std::vector<float> b = g.floats(a + "in_proj_b.weight", s.delta_heads * shape.hidden);
            ab.insert(ab.end(), b.begin(), b.end());
            set_rates(m, ab, shape.hidden);
        }
        if (g.has_tensor(p + "refiner_key"))
            set_refiner(m, g.floats(p + "refiner_key", mixers::kLearned * shape.hidden), g.floats(p + "refiner_value", mixers::kLearned * shape.hidden),
                        g.floats(p + "refiner_scale", 1)[0], m.full ? s.heads : s.delta_heads, m.full ? s.width : s.delta_width);
        return m;
    }

    // The weights on the device, the buffers and the context. Whoever lets go of this, or of what a failure here left of it,
    // holds the lock.
    void open(const KernelStore& kernels, const Pack& pack, const flm_rt::device* dev) {
        const auto t0 = Clock::now();
        {
            npu_lock lock;
            device = dev ? *dev : xrt::device(0u);
            weights = flex::Buffer(device, plan.weight_bytes, false);
        }
        cpu_text::read_file(pack.dir / kLayersFile, 0, plan.weight_bytes, weights.map<char>(), 4);
        const double t_weights = since(t0);
        npu_lock lock;
        weights.to_device();
        runner = std::make_unique<flex::Runner>(device, kernels, static_cast<int>(plan.rows.back()), "acemusic");
        const json& sched = runner->schedule();
        if (sched.value("model", std::string()) != "acemusic_dit" || sched.at("rows").get<std::vector<size_t>>() != plan.rows)
            throw std::runtime_error("acemusic: the kernel set's schedule is not this library's");
        size_t held = 0;
        for (auto& [name, values] : sched.at("row_elements").items()) {
            const size_t bytes = plan.rows.back() * values.get<size_t>() * 2;
            buffers.emplace(name, flex::Buffer(device, bytes));
            held += bytes;
        }
        const size_t D = plan.hidden * plan.rows.back() * 2;
        if (buffers.at("Zn").bytes() != D || buffers.at("MIX").bytes() != D || buffers.at("AO").bytes() != D ||
            buffers.at("W").bytes() < plan.rows.back() * std::max(plan.kinds[0].wide, plan.kinds[1].wide) * 2)
            throw std::runtime_error("acemusic: the schedule's buffers are not this library's");
        if (timing())
            std::fprintf(stderr, "  timing ace_music: the flow transformer on the NPU: %.2f GB of weights in %.2f s, its context and %.2f GB of buffers in %.2f s\n",
                         plan.weight_bytes / 1e9, t_weights, held / 1e9, since(t0) - t_weights);
    }

    Programs& programs_of(size_t R) {
        const auto m = std::lower_bound(plan.rows.begin(), plan.rows.end(), R);
        if (R == 0 || m == plan.rows.end()) throw std::runtime_error("acemusic: " + std::to_string(R) + " rows are more than the kernel set's");
        const auto found = programs.find(*m);
        if (found != programs.end()) return found->second;
        const json& all = runner->schedule().at("programs");
        const auto part = [&](const char* name) -> const json& { return all.at("m" + std::to_string(*m) + "_" + name); };
        std::vector<std::string> streams;
        for (const char* name : {"delta", "full", "out", "mlp"})
            for (const json& o : part(name)) streams.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
        npu_lock lock;
        runner->prepare(streams);
        Programs p;
        for (size_t l = 0; l < plan.layers.size(); ++l)
            for (const char* name : {plan.layers[l].full ? "full" : "delta", "out", "mlp"}) {
                p.at.push_back(p.ops.size());
                for (const json& o : part(name)) p.ops.push_back(op(l, o));
            }
        p.at.push_back(p.ops.size());
        return programs.emplace(*m, std::move(p)).first->second;
    }

    // An op of the schedule, [set, stream, [args]], with layer l's weights
    flex::Op op(size_t l, const json& o) {
        std::vector<xrt::bo*> args;
        for (const json& a : o.at(2)) {
            const std::string name = a.at(0).get<std::string>();
            if (name.rfind("w:", 0) == 0) {
                const std::vector<Weight>& all = plan.kind(l).weights;
                const auto w = std::find_if(all.begin(), all.end(), [&](const Weight& e) { return e.name == name.substr(2); });
                if (w == all.end()) throw std::runtime_error("acemusic: the schedule names a weight the bundle has not: " + name);
                args.push_back(&weights.view(plan.layers[l].offset + w->offset, w->bytes));
            } else {
                args.push_back(&buffers.at(name).view(a.at(1).get<size_t>(), a.at(2).get<size_t>()));
            }
        }
        return runner->op(o.at(0).get<std::string>(), o.at(1).get<std::string>(), args);
    }

    void run(float* x, size_t R, size_t audio, const After& after) {
        const size_t D = plan.hidden, last = plan.layers.size() - 1;
        Programs& p = programs_of(R);
        if (R != turned) host.rows(turned = R);
        flex::Buffer &Zn = buffers.at("Zn"), &W = buffers.at("W"), &MIX = buffers.at("MIX"), &AO = buffers.at("AO");
        uint16_t* const zn = Zn.map<uint16_t>();
        const uint16_t* const ao = AO.map<uint16_t>();
        auto t = Clock::now();
        const auto lap = [&](double& into) {
            into += since(t);
            t = Clock::now();
        };
        Turn turn(times.waits);
        // program i from the rows of `from` to the ones of `to`, `width` values each
        const auto program = [&](size_t i, flex::Buffer& from, flex::Buffer& to, size_t width) {
            from.to_device(0, R * D * 2);
            lap(times.copies);
            turn.begin();
            t = Clock::now();
            runner->execute(p.ops, p.at[i], p.at[i + 1]);
            lap(times.npu);
            turn.end();
            to.from_device(0, R * width * 2);
            lap(times.copies);
        };
        host.residual(R, D, nullptr, in_norm[0].data(), x, zn, &mixer[0]);
        lap(times.residual);
        for (size_t l = 0; l <= last; ++l) {
            const Mixer& m = mixer[l];
            const size_t wide = plan.kind(l).wide;
            program(3 * l, Zn, W, wide);
            if (m.full) host.attention(m, W.map<uint16_t>(), wide, R, audio, MIX.map<uint16_t>(), x, D);
            else host.delta(m, W.map<uint16_t>(), wide, R, audio, MIX.map<uint16_t>(), x, D);
            lap(times.mixers);
            program(3 * l + 1, MIX, AO, D);
            host.residual(R, D, ao, post_norm[l].data(), x, zn, nullptr);
            lap(times.residual);
            program(3 * l + 2, Zn, AO, D);
            if (l < last) host.residual(R, D, ao, in_norm[l + 1].data(), x, zn, &mixer[l + 1]);
            else host.residual(R, D, ao, nullptr, x, nullptr, nullptr);
            lap(times.residual);
            if (after) after(l);
        }
        ++times.evaluations;
    }
};

Dit::Dit(const gguf::File& g, const std::shared_ptr<const KernelStore>& kernels, const Pack& pack, const flm_rt::device* device, cpu_text::Pool& pool,
         const DitShape& shape)
    : impl_(std::make_unique<Impl>(g, *kernels, pool, shape)) {
    try {
        impl_->open(*kernels, pack, device);
    } catch (...) {
        npu_lock lock;
        impl_.reset();
        throw;
    }
}

Dit::~Dit() {
    npu_lock lock;
    impl_.reset();
}

size_t Dit::max_rows() const { return impl_->plan.rows.back(); }
void Dit::run(float* x, size_t rows, size_t audio, const After& after) { impl_->run(x, rows, audio, after); }
const Dit::Times& Dit::times() const { return impl_->times; }

}  // namespace open_diffusion::music::acemusicnpu

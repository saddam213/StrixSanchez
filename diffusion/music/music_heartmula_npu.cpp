// HeartMuLa's NPU part (music_heartmula_npu.hpp): the packing of the flow's blocks for the HeartMuLa-NPU2 kernel set
// (heartmula_pipeline.py's block_weights and fill_params) and their runner.
//
// The kernel set has one bucket of 1536 rows of 3072: sequence b at rows [768 b, 768 b + 744), the rows between zero, a
// stack of 1536 in the first 1536 columns. A stack's program is "<stack>_first" (block 0's attention norm) and
// "<stack>_block" once per block, with that block's weights ("w:<name>" at its offset in flow.bin) and parameter runs
// ("p:mid" / "p:end" of the block, "p:qk" / "p:first" of the stack). An estimate's modulation is in the runs, so the host
// writes them before a stack runs, with X (bf16), and reads X after it.
//
// The NPU lock (npu_lock.hpp) is taken here, for as long as the device works: the buffers and the hardware context made
// and let go of, and each stack's run. The request holds none, so a chat in another process gets its tokens between two
// stacks.
#include "music_heartmula_npu.hpp"

#include "flex_runner.hpp"
#include "gguf.hpp"
#include "model_files.hpp"
#include "npu_cache.hpp"
#include "npu_lock.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::music::heartmulanpu {

namespace {

constexpr const char* kPackFormat = "strixflow-heartmula-pack-v1";
constexpr const char* kBundleFormat = "strixflow-heartmula-bundle-v1";
constexpr const char* kFlexFormat = "tensorstack-flex-kernels-v1";
constexpr const char* kFlowFile = "flow.bin";
constexpr const char* kEstimator = "codec_weights/flow_matching.estimator.";
constexpr size_t kHeads = 24, kSlot = 128, kHalf = 64;       // both stacks' heads in dit_fa's slots, a slot's RoPE pairs
constexpr size_t kTile = 128;                                // dit_gemm's N tile
constexpr size_t kQkTable = 256, kQkBits = 13;               // the RoPE tables of a qk run: their place, positions < 2^13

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

// ---- the kernel set's plan (model_bundle.json)

struct Weight {
    std::string name;                             // qkv, o, ffin, ffout
    size_t K = 0, N = 0, offset = 0, bytes = 0;   // packed [K, N], its place in the block
};

struct Stack {
    std::string name, prefix;                     // "a": transformer_blocks., "b": transformer_blocks_2.
    size_t width = 0, head_dim = 0, mlp = 0, blocks = 0;
    size_t offset = 0, block_bytes = 0;           // its blocks in flow.bin, one after the other
    std::vector<Weight> weights;

    std::string block(size_t j) const { return kEstimator + prefix + std::to_string(j) + "."; }
};

struct Plan {
    std::string layout;
    size_t rows = 0, frames = 0, sequences = 0, sequence_rows = 0, element = 0, weight_bytes = 0, params_bytes = 0;
    double theta = 0;
    std::vector<Stack> stacks;
    std::map<std::string, std::pair<size_t, size_t>> runs;   // PARAMS' runs: (byte offset, bytes)
};

Plan plan_of(const KernelStore& kernels) {
    const json manifest = kernels.json("flex_kernels.json"), b = kernels.json("model_bundle.json");
    if (b.value("format", std::string()) != kBundleFormat || b.at("layout") != manifest.at("layout"))
        throw std::runtime_error("heartmula: " + kernels.describe() + "'s model_bundle.json is not this library's or not its kernels' layout");
    Plan p;
    p.layout = b.at("layout").get<std::string>();
    p.rows = b.at("bucket").get<size_t>();
    p.frames = b.at("frames").get<size_t>();
    p.sequences = b.at("sequences").get<size_t>();
    p.sequence_rows = b.at("sequence_rows").get<size_t>();
    p.element = b.at("element").get<size_t>();
    p.theta = b.at("theta").get<double>();
    p.weight_bytes = b.at("weight_bytes").get<size_t>();
    p.params_bytes = b.at("params_bytes").get<size_t>();
    for (const json& s : b.at("stacks")) {
        Stack k;
        k.name = s.at("name").get<std::string>();
        k.prefix = s.at("prefix").get<std::string>();
        k.width = s.at("width").get<size_t>();
        k.head_dim = s.at("head_dim").get<size_t>();
        k.mlp = s.at("mlp").get<size_t>();
        k.blocks = s.at("blocks").get<size_t>();
        k.offset = s.at("offset").get<size_t>();
        k.block_bytes = s.at("block_bytes").get<size_t>();
        for (auto& [name, e] : s.at("weights").items()) {
            const Weight w{name, e.at("K").get<size_t>(), e.at("N").get<size_t>(), e.at("offset").get<size_t>(), e.at("bytes").get<size_t>()};
            if (w.N % kTile != 0 || w.bytes != w.K * w.N * 9 / 8 || w.offset + w.bytes > k.block_bytes)
                throw std::runtime_error("heartmula: the bundle's table of " + name + " is not its packing's");
            k.weights.push_back(w);
        }
        if (k.width > p.element || k.head_dim > kSlot || k.head_dim * kHeads != k.width || k.offset + k.blocks * k.block_bytes > p.weight_bytes)
            throw std::runtime_error("heartmula: the bundle's stack " + k.name + " is not this library's plan");
        p.stacks.push_back(std::move(k));
    }
    for (auto& [name, r] : b.at("params").items()) {
        p.runs[name] = {r.at(0).get<size_t>(), r.at(1).get<size_t>()};
        if (p.runs[name].first + p.runs[name].second > p.params_bytes) throw std::runtime_error("heartmula: the bundle's run " + name + " is past PARAMS' end");
    }
    if (p.stacks.size() != 2 || b.at("heads").get<size_t>() != kHeads || b.at("slot").get<size_t>() != kSlot || p.sequences * p.sequence_rows != p.rows ||
        p.frames > p.sequence_rows)
        throw std::runtime_error("heartmula: the kernel set's model_bundle.json is not this library's plan");
    return p;
}

// ---- the packing (heartmula_pipeline.py block_weights)

// Where a packed weight's column comes from: a row of a GGUF tensor [out, in] times scale; no tensor: a zero column.
struct Column {
    const char* tensor = nullptr;
    size_t row = 0;
    float scale = 1.f;
};

Column column_of(const Stack& s, const std::string& weight, size_t n) {
    const size_t hd = s.head_dim, half = hd / 2;
    if (weight == "qkv") {
        // q | k | v, a head a slot of 128: q and k the model's dim 2 i at slot dim i and 2 i + 1 at 64 + i (dit_ew's
        // pairs), v its dims in order. dit_fa scales the scores by 1 / sqrt(128): q times sqrt(128 / hd)
        const size_t part = n / (kHeads * kSlot), h = n % (kHeads * kSlot) / kSlot, d = n % kSlot;
        if (part == 2) return d < hd ? Column{"attn.v_proj.weight", h * hd + d} : Column{};
        if (d % kHalf >= half) return Column{};
        const float scale = part == 0 ? static_cast<float>(std::sqrt(static_cast<double>(kSlot) / static_cast<double>(hd))) : 1.f;
        return Column{part == 0 ? "attn.q_proj.weight" : "attn.k_proj.weight", h * hd + 2 * (d % kHalf) + d / kHalf, scale};
    }
    if (weight == "o") return n < s.width ? Column{"attn.o_proj.weight", n} : Column{};
    if (weight == "ffin") return Column{n % 128 < 64 ? "mlp.gate.weight" : "mlp.up.weight", n / 128 * 64 + n % 64};   // dit_gemm's SwiGLU epilogue
    if (weight == "ffout") return n < s.width ? Column{"mlp.down.weight", n} : Column{};
    throw std::runtime_error("heartmula: the bundle names a weight the packer does not know: " + weight);
}

// Row `row` of a tensor [out, in] as float32
void read_row(const gguf::File& g, const gguf::Tensor& t, const std::string& name, size_t in, size_t row, float* dst) {
    uint64_t values = 0, bytes = 0;
    if (!gguf::block_of(t.type, &values, &bytes) || in % values != 0 || t.shape.size() != 2 || static_cast<size_t>(t.shape[1]) != in ||
        row >= static_cast<size_t>(t.shape[0]))
        throw std::runtime_error("heartmula: " + name + " is not a weight of the flow's shape");
    gguf::dequantize(t.type, g.data(t) + row * (in / values) * bytes, in, dst);
}

// flow.bin: each stack's blocks, one after the other, a block written when it is packed
void pack_blocks(const gguf::File& g, const Plan& plan, const fs::path& file) {
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    uint64_t at = 0;
    for (const Stack& s : plan.stacks) {
        if (at != s.offset) throw std::runtime_error("heartmula: the bundle's stacks do not follow each other");
        if (g.has_tensor(s.block(s.blocks) + "attn_norm.weight"))
            throw std::runtime_error("heartmula: the flow has more blocks than the kernel set's " + std::to_string(s.blocks) + " at " + std::to_string(s.width));
        std::vector<std::pair<const Weight*, size_t>> tiles;
        for (const Weight& w : s.weights)
            for (size_t t = 0; t < w.N / kTile; ++t) tiles.emplace_back(&w, t);
        std::vector<uint8_t> block(s.block_bytes, 0);
        for (size_t j = 0; j < s.blocks; ++j) {
            const std::string pre = s.block(j);
            npu_cache::parallel_for(tiles.size(), [&](size_t i) {
                const Weight& w = *tiles[i].first;
                const size_t nt = tiles[i].second;
                std::vector<float> tile(w.K * kTile, 0.f), row(w.K);
                for (size_t n = 0; n < kTile; ++n) {
                    const Column c = column_of(s, w.name, nt * kTile + n);
                    if (!c.tensor) continue;
                    read_row(g, g.tensor(pre + c.tensor), pre + c.tensor, w.K, c.row, row.data());
                    for (size_t k = 0; k < w.K; ++k) tile[k * kTile + n] = row[k] * c.scale;
                }
                // pack_b's order is N tile by N tile: a tile's bytes are where its own packing puts them
                npu_cache::pack_b(tile.data(), w.K, kTile, block.data() + w.offset + nt * w.K * kTile * 9 / 8);
            });
            f.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(block.size()));
            at += block.size();
        }
    }
    f.close();
    if (!f || at != plan.weight_bytes) throw std::runtime_error("heartmula: cannot write " + path_utf8(file));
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
    const Plan plan = plan_of(kernels);
    Pack p;
    const json key = npu_cache::key_of(g, kPackFormat, kKernelFamily, plan.layout, {{kFlowFile, plan.weight_bytes}});
    p.dir = npu_cache::ensure(g, key, [&](const fs::path& out) {
        p.packed = true;
        pack_blocks(g, plan, out / (std::string(kFlowFile) + ".part"));
    });
    p.seconds = since(t0);
    if (timing()) std::fprintf(stderr, "  timing heartmula: the NPU cache %s (%s), %.2f s\n", path_utf8(p.dir).c_str(), p.packed ? "packed" : "found", p.seconds);
    return p;
}

// ---- the runner

struct Flow::Impl {
    struct Block {
        std::vector<float> attn_norm, mlp_norm, table;       // [D], [D], [6][D]: shift, scale, gate of the attention, of the MLP
    };
    struct Program {
        std::vector<flex::Op> ops;                           // the first ops, then `block` ops a block
        size_t first = 0, block = 0;
    };

    cpu_text::Pool& pool;
    const cpu_text::Isa isa = cpu_text::best_isa();
    Plan plan;
    std::vector<std::vector<Block>> blocks;                  // per stack
    xrt::device device;
    flex::Buffer weights, params;
    std::map<std::string, flex::Buffer> buffers;
    std::unique_ptr<flex::Runner> runner;
    std::vector<Program> programs;                           // per stack
    std::array<double, 2> npu_s{};

    Impl(const gguf::File& g, const KernelStore& kernels, cpu_text::Pool& p) : pool(p), plan(plan_of(kernels)) {
        for (const Stack& s : plan.stacks) {
            blocks.emplace_back();
            for (size_t j = 0; j < s.blocks; ++j)
                blocks.back().push_back({g.floats(s.block(j) + "attn_norm.weight", s.width), g.floats(s.block(j) + "mlp_norm.weight", s.width),
                                         g.floats(s.block(j) + "scale_shift_table", 6 * s.width)});
        }
    }

    // The weights on the device and the stacks' programs. Whoever lets go of this, or of what a failure here left of it,
    // holds the lock.
    void open(const KernelStore& kernels, const Pack& pack, const flm_rt::device* dev) {
        const auto t0 = std::chrono::steady_clock::now();
        {
            npu_lock lock;
            device = dev ? *dev : xrt::device(0u);
            weights = flex::Buffer(device, plan.weight_bytes, false);
        }
        cpu_text::read_file(pack.dir / kFlowFile, 0, plan.weight_bytes, weights.map<char>(), 4);
        const double t_weights = since(t0);
        npu_lock lock;
        weights.to_device();
        params = flex::Buffer(device, plan.params_bytes);
        for (const Stack& s : plan.stacks) fill_qk(s);
        runner = std::make_unique<flex::Runner>(device, kernels, static_cast<int>(plan.rows), "heartmula");
        build();
        if (timing())
            std::fprintf(stderr, "  timing heartmula: the flow's %.2f GB on the device in %.2f s, its programs in %.2f s\n", plan.weight_bytes / 1e9,
                         t_weights, since(t0) - t_weights);
    }

    // Vector i of a run (its first and last element are slack)
    uint16_t* vector(const std::string& run, size_t i) {
        const auto [offset, bytes] = plan.runs.at(run);
        if ((i + 3) * plan.element * 2 > bytes) throw std::runtime_error("heartmula: PARAMS' run " + run + " has no vector " + std::to_string(i));
        return params.map<uint16_t>() + offset / 2 + (i + 1) * plan.element;
    }

    // A stack's RoPE tables: BIT[k] = cos[64] | sin[64] of 2^k f_i (fp32), f_i the angle a position of a slot's pair i (0 past
    // the head's half: zero dims)
    void fill_qk(const Stack& s) {
        std::vector<float> tab(kQkBits * 2 * kHalf);
        for (size_t i = 0; i < kHalf; ++i) {
            const double f = i < s.head_dim / 2
                ? static_cast<double>(static_cast<float>(std::pow(plan.theta, -2.0 * static_cast<double>(i) / static_cast<double>(s.head_dim))))
                : 0.0;
            for (size_t k = 0; k < kQkBits; ++k) {
                tab[(2 * k) * kHalf + i] = static_cast<float>(std::cos(std::ldexp(f, static_cast<int>(k))));
                tab[(2 * k + 1) * kHalf + i] = static_cast<float>(std::sin(std::ldexp(f, static_cast<int>(k))));
            }
        }
        std::memcpy(vector(s.name + "_qk", 0) + kQkTable, tab.data(), tab.size() * sizeof(float));
    }

    // The buffers and the stacks' ops with their arguments (the schedule's: [set, stream, [args]])
    void build() {
        const json& sched = runner->schedule();
        if (sched.value("model", std::string()) != "heartmula" || sched.value("rows", size_t(0)) != plan.rows ||
            sched.value("row_bytes", size_t(0)) != plan.element * 2 || sched.at("stacks").size() != plan.stacks.size())
            throw std::runtime_error("heartmula: the kernel set's schedule is not this library's");
        for (auto& [name, bytes] : sched.at("buffers").items()) {
            if (name != "PARAMS") buffers.emplace(name, flex::Buffer(device, bytes.get<size_t>()));
            else if (bytes.get<size_t>() != plan.params_bytes) throw std::runtime_error("heartmula: the schedule's PARAMS is not the bundle's");
        }
        const json& progs = sched.at("programs");
        std::vector<std::string> streams;
        for (auto& [phase, ops] : progs.items())
            for (const json& o : ops) streams.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
        runner->prepare(streams);
        for (size_t i = 0; i < plan.stacks.size(); ++i) {
            const Stack& s = plan.stacks[i];
            const json& e = sched.at("stacks").at(i);
            if (e.at("name").get<std::string>() != s.name || e.at("blocks").get<size_t>() != s.blocks)
                throw std::runtime_error("heartmula: the schedule's stacks are not the bundle's");
            const json& first = progs.at(e.at("first").get<std::string>());
            const json& block = progs.at(e.at("block").get<std::string>());
            Program p;
            p.first = first.size();
            p.block = block.size();
            for (const json& o : first) p.ops.push_back(op(s, 0, o));
            for (size_t j = 0; j < s.blocks; ++j)
                for (const json& o : block) p.ops.push_back(op(s, j, o));
            programs.push_back(std::move(p));
        }
    }

    flex::Op op(const Stack& s, size_t j, const json& o) {
        std::vector<xrt::bo*> args;
        for (const json& a : o.at(2)) {
            const std::string name = a.at(0).get<std::string>();
            if (name.rfind("w:", 0) == 0) {
                const auto w = std::find_if(s.weights.begin(), s.weights.end(), [&](const Weight& e) { return e.name == name.substr(2); });
                if (w == s.weights.end()) throw std::runtime_error("heartmula: the schedule names a weight the bundle has not: " + name);
                args.push_back(&weights.view(s.offset + j * s.block_bytes + w->offset, w->bytes));
            } else if (name.rfind("p:", 0) == 0) {
                const std::string run = name.substr(2);
                const auto [offset, bytes] = plan.runs.at(s.name + "_" + run + (run == "mid" || run == "end" ? std::to_string(j) : std::string()));
                args.push_back(&params.view(offset, bytes));
            } else {
                args.push_back(&buffers.at(name).view(a.at(1).get<size_t>(), a.at(2).get<size_t>()));
            }
        }
        return runner->op(o.at(0).get<std::string>(), o.at(1).get<std::string>(), args);
    }

    // The stack's runs of a step (heartmula_pipeline.py fill_params): a block's six vectors are mod plus its table; the
    // norms' scales are the norm weights times 1 + scale
    void modulate(size_t stack, const float* mod) {
        const Stack& s = plan.stacks[stack];
        const std::vector<Block>& bl = blocks[stack];
        const size_t D = s.width;
        enum { shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp };
        const auto part = [&](const Block& b, size_t v, uint16_t* dst) {
            for (size_t i = 0; i < D; ++i) dst[i] = cpu_text::to_bf16(mod[v * D + i] + b.table[v * D + i]);
        };
        const auto scale = [&](const Block& b, const std::vector<float>& norm, size_t v, uint16_t* dst) {
            for (size_t i = 0; i < D; ++i) dst[i] = cpu_text::to_bf16(norm[i] * (1.f + (mod[v * D + i] + b.table[v * D + i])));
        };
        part(bl[0], shift_msa, vector(s.name + "_first", 0));
        scale(bl[0], bl[0].attn_norm, scale_msa, vector(s.name + "_first", 1));
        for (size_t j = 0; j < s.blocks; ++j) {
            const std::string mid = s.name + "_mid" + std::to_string(j), end = s.name + "_end" + std::to_string(j);
            part(bl[j], gate_msa, vector(mid, 0));
            part(bl[j], shift_mlp, vector(mid, 1));
            scale(bl[j], bl[j].mlp_norm, scale_mlp, vector(mid, 2));
            part(bl[j], gate_mlp, vector(end, 0));
            if (j + 1 < s.blocks) {
                part(bl[j + 1], shift_msa, vector(end, 1));
                scale(bl[j + 1], bl[j + 1].attn_norm, scale_msa, vector(end, 2));
            } else {
                // the norm after the last block is not read: shift 0, scale 1
                std::fill_n(vector(end, 1), D, uint16_t{0});
                std::fill_n(vector(end, 2), D, cpu_text::to_bf16(1.f));
            }
        }
    }

    void run(size_t stack, const float* mod, size_t B, float* x, const After& after) {
        const Stack& s = plan.stacks.at(stack);
        const size_t D = s.width, EL = plan.element, T = plan.frames;
        modulate(stack, mod);
        flex::Buffer& X = buffers.at("X");
        uint16_t* rows = X.map<uint16_t>();
        pool.run(plan.rows, [&](size_t r) {
            const size_t b = r / plan.sequence_rows, t = r % plan.sequence_rows;
            const bool used = b < B && t < T;
            if (used) cpu_text::bf16_row(isa, x + (b * T + t) * D, nullptr, 1.f, rows + r * EL, D);
            std::fill(rows + r * EL + (used ? D : 0), rows + (r + 1) * EL, uint16_t{0});
        });
        Program& p = programs[stack];
        const size_t step = after ? 1 : s.blocks;
        for (size_t j = 0; j < s.blocks; j += step) {
            {
                npu_lock lock;
                const auto t0 = std::chrono::steady_clock::now();
                if (j == 0) params.to_device(), X.to_device();
                runner->execute(p.ops, j == 0 ? 0 : p.first + j * p.block, p.first + (j + step) * p.block);
                X.from_device();
                npu_s[stack] += since(t0);
            }
            pool.run(B * T, [&](size_t i) {
                const uint16_t* src = rows + (i / T * plan.sequence_rows + i % T) * EL;
                for (size_t e = 0; e < D; ++e) x[i * D + e] = cpu_text::bf16_to_f32(src[e]);
            });
            if (after) after(j, x);
        }
    }
};

Flow::Flow(const gguf::File& g, const std::shared_ptr<const KernelStore>& kernels, const Pack& pack, const flm_rt::device* device,
           cpu_text::Pool& pool)
    : impl_(std::make_unique<Impl>(g, *kernels, pool)) {
    try {
        impl_->open(*kernels, pack, device);
    } catch (...) {
        npu_lock lock;
        impl_.reset();
        throw;
    }
}

Flow::~Flow() {
    npu_lock lock;
    impl_.reset();
}

bool Flow::fits(size_t B, size_t T) const { return B >= 1 && B <= impl_->plan.sequences && T == impl_->plan.frames; }
void Flow::run(size_t stack, const float* mod, size_t B, float* x, const After& after) { impl_->run(stack, mod, B, x, after); }
size_t Flow::bytes() const { return impl_->plan.weight_bytes; }
std::array<double, 2> Flow::npu_seconds() const { return impl_->npu_s; }

}  // namespace open_diffusion::music::heartmulanpu

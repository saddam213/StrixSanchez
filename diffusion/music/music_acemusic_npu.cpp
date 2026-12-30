// ACE Music's NPU part (music_acemusic_npu.hpp): the packing of the decoder's convolutions for the ACEMusic-NPU2 kernel
// set (acemusic_pipeline.py's pack_model and snake_rows), the runner of its blocks and the output convolution.
//
// A tile's program is "both" (block 0 up to its hidden rows, both sides') and one list for each side. The host writes
// block 0's input x and snake(x) (X0 and Z0, bf16; rows are frequency bins, a row's pixels the time steps, each grid with a
// border of zeros) and reads a side's last rows from the start of A, whose border holds an earlier block's rows: the output
// convolution's taps outside the image are left out.
//
// The NPU lock (npu_lock.hpp) is taken here, for as long as the device works: the buffers and the hardware context made
// and let go of, and the blocks' runs. The request holds none, so a chat in another process gets its tokens between two
// blocks. Beside a process with longer turns (an image's steps) a turn is as long as the wait for it, a side of a tile at
// most: a turn for each of a tile's 16 blocks would be a wait for each.
#include "music_acemusic_npu.hpp"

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
#include <stdexcept>
#include <utility>

#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::music::acemusicnpu {

namespace {

constexpr const char* kPackFormat = "strixflow-acemusic-pack-v1";
constexpr const char* kBundleFormat = "strixflow-acemusic-bundle-v1";
constexpr const char* kFlexFormat = "strixflow-acemusic-kernels-v1";
constexpr const char* kDitFlexFormat = "tensorstack-flex-kernels-v1";       // export_flex_kernels.py's
constexpr const char* kDecoderFile = "decoder.bin";
constexpr size_t kSides = 2;
constexpr size_t kTile = 32, kInputs = 64;                   // dit_conv's output tile and a weight object's inputs
constexpr size_t kObject = kTile * kInputs * 9 / 8 * 2;      // a weight object: two bfp16 terms
constexpr size_t kTaps = 7;                                  // the output convolution's rows and pixels

bool timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRIXFLOW_TIMING");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// ---- the kernel set's plan (model_bundle.json)

struct Conv {
    std::string name, tensor, bias;                          // bias "": none
    size_t fr = 1, fp = 1;                                   // the upsampling's factors: a convolution for each output phase
    size_t cin = 0, cout = 0, rows = 0, pixels = 0;          // channels, taps by frequency and time
    size_t first = 0;                                        // the first of the tensor's outputs
    size_t offset = 0, bytes = 0;                            // its place in decoder.bin

    size_t tiles() const { return fr * fp * (cout / kTile); }
    size_t tile_bytes() const { return (1 + cin / kInputs * rows * pixels) * kObject; }      // the biases' object first
};

struct Plan {
    std::string layout;
    size_t weight_bytes = 0;
    std::vector<Conv> convs;
    std::array<double, 4> sine{};
};

Plan plan_of(const KernelStore& kernels) {
    const json manifest = kernels.json("flex_kernels.json"), b = kernels.json("model_bundle.json");
    if (b.value("format", std::string()) != kBundleFormat || b.at("layout") != manifest.at("layout"))
        throw std::runtime_error("acemusic: " + kernels.describe() + "'s model_bundle.json is not this library's or not its kernels' layout");
    Plan p;
    p.layout = b.at("layout").get<std::string>();
    p.weight_bytes = b.at("weight_bytes").get<size_t>();
    p.sine = b.at("sine").get<std::array<double, 4>>();
    if (b.at("tile_channels").get<size_t>() != kTile) throw std::runtime_error("acemusic: the kernel set's output tile is not this library's");
    size_t end = 0;
    for (const json& e : b.at("convs")) {
        Conv c;
        c.name = e.at("name").get<std::string>();
        c.tensor = e.at("tensor").get<std::string>();
        c.bias = e.at("bias").get<std::string>();
        c.fr = e.at("up").at(0).get<size_t>();
        c.fp = e.at("up").at(1).get<size_t>();
        c.cin = e.at("cin").get<size_t>();
        c.cout = e.at("cout").get<size_t>();
        c.rows = e.at("taps").at(0).get<size_t>();
        c.pixels = e.at("taps").at(1).get<size_t>();
        c.first = e.at("first").get<size_t>();
        c.offset = e.at("offset").get<size_t>();
        c.bytes = e.at("bytes").get<size_t>();
        if (c.fr == 0 || c.fp == 0 || c.cin % kInputs != 0 || c.cout % kTile != 0 || c.bytes != c.tiles() * c.tile_bytes() || c.offset < end ||
            c.offset + c.bytes > p.weight_bytes)
            throw std::runtime_error("acemusic: the bundle's table of " + c.name + " is not its packing's");
        end = c.offset + c.bytes;
        p.convs.push_back(std::move(c));
    }
    return p;
}

// ---- the packing (acemusic_pipeline.py conv_weights, conv_pack.py pack_conv_two)

// Tile v of a convolution: the 32 outputs from v % (cout / 32) on in phase v / (cout / 32), their biases and their weights by
// 64 inputs, row (frequency) and pixel (time) of the taps. w: the GGUF's tensor [outputs][cin][kt][kf], outputs cout fr fp for
// an upsampling: output c of phase (jf, jp) is the tensor's (c fp + q) fr + p and reads its taps from pixel y on
// (music_acemusic.cpp's interleaving, cropped at half a stride).
void pack_tile(const Conv& c, const std::vector<float>& w, size_t kt, size_t kf, const std::vector<float>& bias, size_t v, uint8_t* out) {
    const size_t phase = v / (c.cout / kTile), at = c.first + v % (c.cout / kTile) * kTile;
    const size_t jf = phase / c.fp, jp = phase % c.fp;
    const size_t y = (jp + c.fp / 2) / c.fp, q = (jp + c.fp / 2) % c.fp, p = (jf + c.fr / 2) % c.fr;
    std::memset(out, 0, c.tile_bytes());
    if (!bias.empty()) std::memcpy(out, bias.data() + at, kTile * sizeof(float));
    uint8_t* const objects = out + kObject;
    for (size_t n = 0; n < kTile; ++n) {
        const float* from = w.data() + (((at + n) * c.fp + q) * c.fr + p) * c.cin * kt * kf;
        const size_t pair = n / 16, column = n % 16 / 8, row = n % 8;
        for (size_t i = 0; i < c.cin / kInputs; ++i)
            for (size_t f = 0; f < kf; ++f)
                for (size_t t = 0; t < kt; ++t) {
                    uint8_t* const object = objects + ((i * c.rows + f) * c.pixels + y + t) * kObject;
                    for (size_t b = 0; b < kInputs / 8; ++b) {
                        float x[8];
                        for (size_t k = 0; k < 8; ++k) x[k] = from[((i * kInputs + b * 8 + k) * kt + t) * kf + f];
                        uint8_t* const terms = object + ((pair * 8 + b) * 2 + column) * 144 + row * 9;
                        npu_cache::encode_two(x, terms, terms + 72);
                    }
                }
    }
}

// decoder.bin, a convolution written when it is packed
void pack_convs(const gguf::File& g, const Plan& plan, const fs::path& file) {
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < plan.convs.size(); ++i) {
        const Conv& c = plan.convs[i];
        const gguf::Tensor& t = g.tensor(c.tensor);
        const auto dim = [&](size_t d) { return static_cast<size_t>(t.shape[d]); };
        if (t.shape.size() != 4 || dim(1) != c.cin || dim(0) % (c.fr * c.fp) != 0 || dim(0) / (c.fr * c.fp) < c.first + c.cout || dim(3) != c.rows ||
            dim(2) + (c.fp > 1 ? 1 : 0) != c.pixels)
            throw std::runtime_error("acemusic: " + c.tensor + " has not the shape the kernel set is for");
        const std::vector<float> w = g.floats(c.tensor);
        const std::vector<float> bias = c.bias.empty() ? std::vector<float>() : g.floats(c.bias);
        if (!bias.empty() && bias.size() < c.first + c.cout) throw std::runtime_error("acemusic: " + c.bias + " has not the size the kernel set is for");
        const size_t end = i + 1 < plan.convs.size() ? plan.convs[i + 1].offset : plan.weight_bytes;
        out.assign(end - c.offset, 0);
        npu_cache::parallel_for(c.tiles(), [&](size_t v) { pack_tile(c, w, dim(2), dim(3), bias, v, out.data() + v * c.tile_bytes()); });
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }
    f.close();
    if (!f) throw std::runtime_error("acemusic: cannot write " + path_utf8(file));
}

// ---- the output convolution

// A window of the output convolution: the sums of its values with the weights of the two outputs. x: the window's first value,
// `step` values from one of its rows to the next; `values` of a row (a multiple of 128); w: [2 outputs][2 terms] of `set`
// values each, a row's weights `wstep` after the ones before.
#if CPU_TEXT_X86
CPU_TEXT_AVX512BF16 void window_avx512bf16(const uint16_t* x, size_t step, size_t rows, size_t values, const uint16_t* w, size_t wstep, size_t set,
                                           float* sums) {
#define ACEMUSIC_ZERO(u) __m512 a##u = _mm512_setzero_ps(), b##u = a##u, c##u = a##u, d##u = a##u;
#define ACEMUSIC_DOT(u)                                                                            \
    {                                                                                              \
        const __m512bh v = (__m512bh)_mm512_loadu_si512(xr + k + 32 * u);                          \
        const uint16_t* const at = wr + k + 32 * u;                                                \
        a##u = _mm512_dpbf16_ps(a##u, v, (__m512bh)_mm512_loadu_si512(at));                        \
        b##u = _mm512_dpbf16_ps(b##u, v, (__m512bh)_mm512_loadu_si512(at + set));                  \
        c##u = _mm512_dpbf16_ps(c##u, v, (__m512bh)_mm512_loadu_si512(at + 2 * set));              \
        d##u = _mm512_dpbf16_ps(d##u, v, (__m512bh)_mm512_loadu_si512(at + 3 * set));              \
    }
    ACEMUSIC_ZERO(0)
    ACEMUSIC_ZERO(1)
    ACEMUSIC_ZERO(2)
    ACEMUSIC_ZERO(3)
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* const xr = x + r * step;
        const uint16_t* const wr = w + r * wstep;
        for (size_t k = 0; k < values; k += 128) {
            ACEMUSIC_DOT(0)
            ACEMUSIC_DOT(1)
            ACEMUSIC_DOT(2)
            ACEMUSIC_DOT(3)
        }
    }
#undef ACEMUSIC_DOT
#undef ACEMUSIC_ZERO
    const __m512 first = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)), _mm512_add_ps(_mm512_add_ps(b0, b1), _mm512_add_ps(b2, b3)));
    const __m512 second = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c0, c1), _mm512_add_ps(c2, c3)), _mm512_add_ps(_mm512_add_ps(d0, d1), _mm512_add_ps(d2, d3)));
    sums[0] = _mm512_reduce_add_ps(first);
    sums[1] = _mm512_reduce_add_ps(second);
}
#endif

void window_scalar(const uint16_t* x, size_t step, size_t rows, size_t values, const uint16_t* w, size_t wstep, size_t set, float* sums) {
    for (size_t o = 0; o < 2; ++o) {
        float sum = 0.f;
        for (size_t r = 0; r < rows; ++r)
            for (size_t k = 0; k < values; ++k) {
                const uint16_t* const at = w + 2 * o * set + r * wstep + k;
                sum += cpu_text::bf16_to_f32(x[r * step + k]) * (cpu_text::bf16_to_f32(at[0]) + cpu_text::bf16_to_f32(at[set]));
            }
        sums[o] = sum;
    }
}

float snake(float x, float a, float b) {
    const float s = std::sin(x * a);
    return x + s * s * b;
}

}  // namespace

std::shared_ptr<const KernelStore> find_kernels(const char* family, const std::string& kernels_dir, std::string* why) {
    const bool decoder = std::strcmp(family, kKernelFamily) == 0;
    std::shared_ptr<const KernelStore> k;
    if (!kernels_dir.empty()) {
        k = folder_kernels(fs::u8path(kernels_dir));
        if (k->exists("flex_kernels.json") && k->json("flex_kernels.json").value("family", std::string()) == (decoder ? kDitKernelFamily : kKernelFamily))
            k = nullptr;                                     // the model's other set
    }
    if (!k) k = embedded_kernels(family, why);
    if (!k) return nullptr;
    if (!k->exists("flex_kernels.json") || !k->exists("model_bundle.json")) {
        *why = k->describe() + " has no flex_kernels.json or model_bundle.json";
        return nullptr;
    }
    const json m = k->json("flex_kernels.json");
    if (m.value("format", std::string()) != (decoder ? kFlexFormat : kDitFlexFormat) || m.value("family", std::string()) != family || !m.value("complete", false)) {
        *why = k->describe() + " is not a complete " + family + " kernel set";
        return nullptr;
    }
    return k;
}

Pack ensure_pack(const gguf::File& g, const KernelStore& kernels) {
    const auto t0 = Clock::now();
    const Plan plan = plan_of(kernels);
    Pack p;
    const json key = npu_cache::key_of(g, kPackFormat, kKernelFamily, plan.layout, {{kDecoderFile, plan.weight_bytes}});
    p.dir = npu_cache::ensure(g, key, [&](const fs::path& out) {
        p.packed = true;
        pack_convs(g, plan, out / (std::string(kDecoderFile) + ".part"));
    });
    p.seconds = since(t0);
    if (timing()) std::fprintf(stderr, "  timing ace_music: the NPU cache %s (%s), %.2f s\n", path_utf8(p.dir).c_str(), p.packed ? "packed" : "found", p.seconds);
    return p;
}

// ---- the runner

struct Decoder::Impl {
    // An image in a buffer: rows of `pixels` pixels, a border of one pixel around it
    struct Grid {
        size_t rows = 0, pixels = 0, channels = 0, pitch = 0;

        Grid() = default;
        explicit Grid(const json& g)
            : rows(g.at("rows").get<size_t>()), pixels(g.at("pixels").get<size_t>()), channels(g.at("channels").get<size_t>()), pitch(g.at("pitch").get<size_t>()) {}
        size_t at(size_t row, size_t pixel) const { return ((row + 1) * pitch + pixel + 1) * channels; }
        size_t bytes() const { return (rows + 2) * pitch * channels * 2; }
    };
    struct Program {
        std::vector<flex::Op> ops;
        std::vector<size_t> blocks;                          // where each block's ops begin, and their end
    };

    cpu_text::Pool& pool;
    const cpu_text::Isa isa = cpu_text::best_isa();
    Plan plan;
    std::vector<std::vector<float>> alpha, beta;             // each block's snake by bin: alpha, 1 / beta
    std::vector<float> bias;                                 // the output convolution's
    cpu_text::avector<uint16_t> taps;                        // its weights [2 outputs][2 bf16 terms][7 rows][7 pixels][channels]
    xrt::device device;
    flex::Buffer weights;
    std::map<std::string, flex::Buffer> buffers;
    std::unique_ptr<flex::Runner> runner;
    Program both;
    std::array<Program, kSides> sides;
    Grid in, out;
    size_t out_offset = 0;                                   // of the last rows in A
    Times times;

    Impl(const gguf::File& g, const KernelStore& kernels, cpu_text::Pool& p) : pool(p), plan(plan_of(kernels)) {
        for (size_t i = 0; g.has_tensor("decoder/block." + std::to_string(i) + ".alpha"); ++i) {
            alpha.push_back(g.floats("decoder/block." + std::to_string(i) + ".alpha"));
            beta.push_back(g.floats("decoder/block." + std::to_string(i) + ".inverse_beta"));
            if (alpha.back().size() != beta.back().size()) throw std::runtime_error("acemusic: block " + std::to_string(i) + "'s snake is not a pair by bin");
        }
        // [output][channel][time][frequency] -> [output][term][frequency][time][channel]
        const gguf::Tensor& t = g.tensor("decoder/output.weight");
        if (t.shape.size() != 4 || t.shape[0] != 2 || t.shape[2] != static_cast<int64_t>(kTaps) || t.shape[3] != static_cast<int64_t>(kTaps))
            throw std::runtime_error("acemusic: the output convolution is not 7 x 7 taps to 2 outputs");
        const size_t C = static_cast<size_t>(t.shape[1]), set = kTaps * kTaps * C;
        const std::vector<float> w = g.floats("decoder/output.weight");
        bias = g.floats("decoder/output.bias", 2);
        taps.resize(4 * set);
        for (size_t o = 0; o < 2; ++o)
            for (size_t f = 0; f < kTaps; ++f)
                for (size_t s = 0; s < kTaps; ++s)
                    for (size_t c = 0; c < C; ++c) {
                        const float v = w[((o * C + c) * kTaps + s) * kTaps + f];
                        uint16_t* const to = taps.data() + 2 * o * set + (f * kTaps + s) * C + c;
                        to[0] = cpu_text::to_bf16(v);
                        to[set] = cpu_text::to_bf16(v - cpu_text::bf16_to_f32(to[0]));
                    }
    }

    // The weights on the device, the buffers and the programs. Whoever lets go of this, or of what a failure here left of it,
    // holds the lock.
    void open(const KernelStore& kernels, const Pack& pack, const flm_rt::device* dev) {
        const auto t0 = Clock::now();
        {
            npu_lock lock;
            device = dev ? *dev : xrt::device(0u);
            weights = flex::Buffer(device, plan.weight_bytes, false);
        }
        cpu_text::read_file(pack.dir / kDecoderFile, 0, plan.weight_bytes, weights.map<char>(), 4);
        const double t_weights = since(t0);
        npu_lock lock;
        weights.to_device();
        runner = std::make_unique<flex::Runner>(device, kernels, static_cast<int>(kFrames), "acemusic");
        const double t_runner = since(t0);
        const size_t held = build();
        if (timing())
            std::fprintf(stderr, "  timing ace_music: the decoder on the NPU: %.2f GB of weights in %.2f s, its context in %.2f s, %.2f GB of buffers and its programs in %.2f s\n",
                         plan.weight_bytes / 1e9, t_weights, t_runner - t_weights, held / 1e9, since(t0) - t_runner);
    }

    // A buffer of zeros
    flex::Buffer zeros(size_t bytes) {
        flex::Buffer b(device, bytes, false);
        char* const p = b.map<char>();
        constexpr size_t part = size_t{1} << 22;
        pool.run((bytes + part - 1) / part, [&](size_t i) { std::memset(p + i * part, 0, std::min(part, bytes - i * part)); });
        b.to_device();
        return b;
    }

    // The buffers and the programs' ops with their arguments (the schedule's: [set, stream, [args]]); the buffers' bytes
    size_t build() {
        const json& sched = runner->schedule();
        if (sched.value("model", std::string()) != "acemusic" || sched.value("frames", size_t(0)) != kFrames || sched.value("sides", size_t(0)) != kSides)
            throw std::runtime_error("acemusic: the kernel set's schedule is not this library's");
        size_t held = 0;
        for (auto& [name, bytes] : sched.at("buffers").items()) {
            buffers.emplace(name, zeros(bytes.get<size_t>()));
            held += bytes.get<size_t>();
        }
        in = Grid(sched.at("input").at("grid"));
        out = Grid(sched.at("output").at("grid"));
        out_offset = sched.at("output").at("offset").get<size_t>();
        if (sched.at("input").at("x") != "X0" || sched.at("input").at("snake") != "Z0" || sched.at("output").at("buffer") != "A" || in.pixels != kFrames ||
            in.bytes() > buffers.at("X0").bytes() || in.bytes() > buffers.at("Z0").bytes() || out_offset + out.bytes() > buffers.at("A").bytes() ||
            out.channels * kTaps * kTaps * 4 != taps.size() || out.channels % 128 != 0 || alpha.empty() || alpha[0].size() != in.rows)
            throw std::runtime_error("acemusic: the schedule's grids are not this library's");
        fill_rows(sched.at("rows"));
        const json& progs = sched.at("programs");
        std::vector<std::string> streams;
        for (auto& [name, ops] : progs.items())
            for (const json& o : ops) streams.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
        runner->prepare(streams);
        both = program(progs.at("both"));
        for (size_t s = 0; s < kSides; ++s) sides[s] = program(progs.at("side" + std::to_string(s)));
        return held;
    }

    // S: a block's snake constants (designs/snake_ew/snake_pack.py row_records): for each column of the array the records of its
    // rows, once for each of its cores; a record is bf16 alpha / pi in two terms and c3, 0, then fp32 c0, c1, c2, with c the
    // sine's coefficients times the root of 1 / beta
    void fill_rows(const json& r) {
        const size_t bytes = r.at("bytes").get<size_t>(), columns = r.at("columns").get<size_t>(), cores = r.at("cores").get<size_t>(), record = r.at("record").get<size_t>();
        const std::vector<size_t> bins = r.at("bins").get<std::vector<size_t>>();
        flex::Buffer& S = buffers.at(r.at("buffer").get<std::string>());
        const size_t part = bytes / (columns * cores);
        if (bins.size() != alpha.size() || bins.size() * bytes > S.bytes() || record < 24) throw std::runtime_error("acemusic: the schedule's snake rows are not the model's");
        for (size_t i = 0; i < bins.size(); ++i) {
            const size_t rows = bins[i] / columns;
            if (alpha[i].size() != bins[i] || bins[i] % columns != 0 || rows * record > part)
                throw std::runtime_error("acemusic: block " + std::to_string(i) + "'s bins are not the kernel set's");
            for (size_t f = 0; f < bins[i]; ++f) {
                if (!(beta[i][f] > 0.f)) throw std::runtime_error("acemusic: a snake whose 1 / beta is not positive");
                const double a = static_cast<double>(alpha[i][f]) / 3.14159265358979323846, root = std::sqrt(static_cast<double>(beta[i][f]));
                const uint16_t hi = cpu_text::to_bf16(static_cast<float>(a));
                const uint16_t b[4] = {hi, cpu_text::to_bf16(static_cast<float>(a - static_cast<double>(cpu_text::bf16_to_f32(hi)))),
                                       cpu_text::to_bf16(static_cast<float>(root * plan.sine[3])), 0};
                const float c[4] = {static_cast<float>(root * plan.sine[0]), static_cast<float>(root * plan.sine[1]), static_cast<float>(root * plan.sine[2]), 0.f};
                for (size_t core = 0; core < cores; ++core) {
                    char* const to = S.map<char>() + i * bytes + (f / rows * cores + core) * part + f % rows * record;
                    std::memcpy(to, b, sizeof(b));
                    std::memcpy(to + sizeof(b), c, sizeof(c));
                }
            }
        }
        S.to_device();
    }

    Program program(const json& ops) {
        Program p;
        for (const json& o : ops) {
            // a block's first op is its shortcut
            if (p.ops.empty() || o.at(0) == "conv1") p.blocks.push_back(p.ops.size());
            std::vector<xrt::bo*> args;
            for (const json& a : o.at(2)) {
                const std::string name = a.at(0).get<std::string>();
                if (name.rfind("w:", 0) == 0) {
                    const auto c = std::find_if(plan.convs.begin(), plan.convs.end(), [&](const Conv& e) { return e.name == name.substr(2); });
                    if (c == plan.convs.end()) throw std::runtime_error("acemusic: the schedule names a convolution the bundle has not: " + name);
                    args.push_back(&weights.view(c->offset, c->bytes));
                } else {
                    args.push_back(&buffers.at(name).view(a.at(1).get<size_t>(), a.at(2).get<size_t>()));
                }
            }
            p.ops.push_back(runner->op(o.at(0).get<std::string>(), o.at(1).get<std::string>(), args));
        }
        p.blocks.push_back(p.ops.size());
        return p;
    }

    // x [steps][bins][channels] and its snake as block 0's inputs
    void write_input(const float* x) {
        uint16_t* const X = buffers.at("X0").map<uint16_t>();
        uint16_t* const Z = buffers.at("Z0").map<uint16_t>();
        pool.run(in.rows * in.pixels, [&](size_t i) {
            const size_t f = i / in.pixels, t = i % in.pixels, to = in.at(f, t);
            const float* const from = x + (t * in.rows + f) * in.channels;
            const float a = alpha[0][f], b = beta[0][f];
            for (size_t c = 0; c < in.channels; ++c) {
                X[to + c] = cpu_text::to_bf16(from[c]);
                Z[to + c] = cpu_text::to_bf16(snake(from[c], a, b));
            }
        });
    }

    // The output convolution over the last block's rows: re, im [steps][bins]
    void convolve(std::vector<float>& re, std::vector<float>& im) {
        const uint16_t* const P = buffers.at("A").map<uint16_t>() + out_offset / 2;
        const size_t F = out.rows, T = out.pixels, C = out.channels, set = kTaps * kTaps * C, half = kTaps / 2;
        constexpr size_t rows = 32, pixels = 64;             // of a job, and of a stretch of it: its windows stay in a core's cache
        pool.run((F + rows - 1) / rows, [&](size_t job) {
            for (size_t t0 = 0; t0 < T; t0 += pixels)
                for (size_t f = job * rows; f < std::min(F, (job + 1) * rows); ++f) {
                    // the taps inside the image
                    const size_t r0 = f < half ? half - f : 0, r1 = std::min(kTaps, F + half - f);
                    for (size_t t = t0; t < std::min(T, t0 + pixels); ++t) {
                        const size_t p0 = t < half ? half - t : 0, p1 = std::min(kTaps, T + half - t);
                        const uint16_t* const x = P + out.at(f + r0 - half, t + p0 - half);
                        const uint16_t* const w = taps.data() + (r0 * kTaps + p0) * C;
                        float sums[2];
#if CPU_TEXT_X86
                        if (isa == cpu_text::Isa::avx512bf16) window_avx512bf16(x, out.pitch * C, r1 - r0, (p1 - p0) * C, w, kTaps * C, set, sums);
                        else
#endif
                            window_scalar(x, out.pitch * C, r1 - r0, (p1 - p0) * C, w, kTaps * C, set, sums);
                        re[t * F + f] = sums[0] + bias[0];
                        im[t * F + f] = sums[1] + bias[1];
                    }
                }
        });
    }

    void run(const float* x, const std::function<void()>& check, const Side& side) {
        auto t = Clock::now();
        const auto lap = [&](double& into) {
            into += since(t);
            t = Clock::now();
        };
        write_input(x);
        lap(times.copies);
        flex::Buffer& A = buffers.at("A");
        std::vector<float> re(out.rows * out.pixels), im(out.rows * out.pixels);
        for (size_t s = 0; s < kSides; ++s) {
            Program& p = sides[s];
            for (size_t b = 0; b + 1 < p.blocks.size();) {
                if (check && s + b > 0) check();
                t = Clock::now();
                npu_lock lock;
                const double waited = since(t);
                const auto turn = t = Clock::now();
                if (s + b == 0) {
                    buffers.at("X0").to_device();
                    buffers.at("Z0").to_device();
                    lap(times.copies);
                    runner->execute(both.ops, 0, both.ops.size());
                }
                do {
                    runner->execute(p.ops, p.blocks[b], p.blocks[b + 1]);
                    ++b;
                } while (b + 1 < p.blocks.size() && since(turn) < waited);
                lap(times.npu);
                if (b + 1 == p.blocks.size()) {
                    A.from_device(out_offset, out.bytes());
                    lap(times.copies);
                }
            }
            convolve(re, im);
            lap(times.convolution);
            side(s, re, im);
        }
        ++times.tiles;
    }
};

Decoder::Decoder(const gguf::File& g, const std::shared_ptr<const KernelStore>& kernels, const Pack& pack, const flm_rt::device* device,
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

Decoder::~Decoder() {
    npu_lock lock;
    impl_.reset();
}

void Decoder::run(const float* x, const std::function<void()>& check, const Side& side) { impl_->run(x, check, side); }
const Decoder::Times& Decoder::times() const { return impl_->times; }

}  // namespace open_diffusion::music::acemusicnpu

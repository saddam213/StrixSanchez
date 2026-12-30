// Image upscaling on the NPU: see upscaler.hpp. The kernel set's schedule of a tile (esrgan_pipeline.schedule) names
// the buffers and the programs; this file reads the model's file, packs its weights as esrgan_pipeline.pack_model does
// (conv_pack.pack_conv, dit_gemm's pack_b), binds every op once and replays the programs per tile.
#include "upscaler.hpp"

#include "engine.hpp"
#include "gguf.hpp"
#include "lora.hpp"
#include "model_files.hpp"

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
#include <regex>
#include <set>
#include <stdexcept>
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

namespace open_diffusion {

namespace {

constexpr int kNf = 64, kGc = 32, kInPx = 64;
constexpr size_t kAlign = 4096;
constexpr uint32_t kPriority = 0x180;           // engine_impl.hpp's: high, so a stretch is not preempted half-configured
constexpr size_t kMaxStretchesInFlight = 32;
constexpr size_t kKernelThreads = 16;
constexpr int kMaxSide = 8192;

bool timing() {
    static const bool on = std::getenv("STRIXFLOW_TIMING") != nullptr;
    return on;
}

double since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

float bf16_to_float(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

uint16_t float_to_bf16(float f) {                // round to nearest even, as ml_dtypes' astype(bfloat16)
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7FFFFFFF) > 0x7F800000) return static_cast<uint16_t>((b >> 16) | 0x40);
    b += 0x7FFF + ((b >> 16) & 1);
    return static_cast<uint16_t>(b >> 16);
}

// ---------------------------------------------------------------------------------------------------- model files

// A model file's float tensors by name, shapes in PyTorch order: GGUF (gguf.hpp: F32, F16, BF16; Q8_0 is read too, the
// layout check refuses it) or safetensors.
class Tensors {
public:
    explicit Tensors(const fs::path& path, bool header_only = false) : path_(path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path_utf8(path));
        char magic[4] = {};
        f.read(magic, 4);
        if (f && std::memcmp(magic, "GGUF", 4) == 0) {
            f.close();
            gguf_ = std::make_unique<gguf::File>(path, header_only);
            for (const auto& n : gguf_->tensor_names()) {
                const gguf::Tensor& t = gguf_->tensor(n);
                infos_[n] = Info{t.shape, t.type_name};
            }
        } else {
            safetensors_header(f);
            if (!header_only) st_ = std::make_unique<lora::File>(path_utf8(path));   // checks every entry, holds the data
        }
    }

    bool has(const std::string& n) const { return infos_.count(n) != 0; }
    std::vector<std::string> names() const {
        std::vector<std::string> out;
        for (const auto& [n, i] : infos_) out.push_back(n);
        return out;
    }
    const std::vector<int64_t>& shape(const std::string& n) const { return infos_.at(n).shape; }
    const std::string& type(const std::string& n) const { return infos_.at(n).type; }

    std::vector<float> floats(const std::string& n) const {
        if (st_) return st_->floats(n);
        return gguf_->floats(n);
    }

private:
    struct Info {
        std::vector<int64_t> shape;
        std::string type;
    };

    template <class T>
    static T get(std::istream& f) {
        T v{};
        if (!f.read(reinterpret_cast<char*>(&v), sizeof(T))) throw std::runtime_error("truncated");
        return v;
    }

    void safetensors_header(std::ifstream& f) {
        f.clear();
        f.seekg(0, std::ios::end);
        const uint64_t size = static_cast<uint64_t>(f.tellg());
        f.seekg(0);
        const uint64_t header = get<uint64_t>(f);
        if (size < 8 || header > size - 8 || header > (64u << 20))
            throw std::runtime_error(path_utf8(path_) + " is neither a GGUF nor a safetensors file");
        std::string text(static_cast<size_t>(header), '\0');
        f.read(text.data(), static_cast<std::streamsize>(header));
        const json h = json::parse(text, nullptr, false);
        if (!h.is_object()) throw std::runtime_error(path_utf8(path_) + " is neither a GGUF nor a safetensors file");
        for (auto& [name, t] : h.items()) {
            if (name == "__metadata__" || !t.is_object() || !t.contains("shape") || !t.at("shape").is_array()) continue;
            Info i;
            for (const auto& d : t.at("shape"))
                if (d.is_number_unsigned()) i.shape.push_back(d.get<int64_t>());
            i.type = t.value("dtype", std::string());
            infos_[name] = i;
        }
    }

    fs::path path_;
    std::map<std::string, Info> infos_;
    std::unique_ptr<gguf::File> gguf_;
    std::unique_ptr<lora::File> st_;
};

// The model's convs under BasicSR's names (conv_first, body.<i>.rdb<r>.conv<k>, conv_body, conv_up1, conv_up2, conv_hr,
// conv_last), whatever the file calls them: BasicSR's (with params_ema. / params. / module. in front or not) or old
// ESRGAN's (model.0, model.1.sub.<i>.RDB<r>.conv<k>.0, model.1.sub.<blocks>, then the tail's model.N in order).
struct Layout {
    std::map<std::string, std::string> name;     // ours -> the file's, without .weight / .bias
    int blocks = 0, scale = 0;
};

Layout read_layout(const Tensors& t) {
    Layout l;
    std::string prefix;
    for (const char* p : {"", "params_ema.", "params.", "module."})
        if (t.has(std::string(p) + "conv_first.weight")) {
            prefix = p;
            l.name["conv_first"] = prefix + "conv_first";
            break;
        }
    if (!l.name.empty()) {
        const std::regex body("^" + std::regex_replace(prefix, std::regex("\\."), "\\.") + "body\\.(\\d+)\\.");
        for (const auto& n : t.names()) {
            std::smatch m;
            if (std::regex_search(n, m, body)) l.blocks = std::max(l.blocks, std::stoi(m[1].str()) + 1);
        }
        for (int i = 0; i < l.blocks; ++i)
            for (int r = 1; r <= 3; ++r)
                for (int k = 1; k <= 5; ++k) {
                    const std::string n = "body." + std::to_string(i) + ".rdb" + std::to_string(r) + ".conv" + std::to_string(k);
                    l.name[n] = prefix + n;
                }
        for (const char* n : {"conv_body", "conv_up1", "conv_up2", "conv_hr", "conv_last"})
            if (t.has(prefix + n + ".weight")) l.name[n] = prefix + n;
        l.scale = l.name.count("conv_up2") ? 4 : l.name.count("conv_up1") ? 2 : 1;
        return l;
    }
    if (!t.has("model.0.weight")) return l;
    // old ESRGAN: model.0 conv_first, model.1.sub.<i> the blocks and <blocks> conv_body, then the tail
    const std::regex body("^model\\.1\\.sub\\.(\\d+)\\.RDB([123])\\.conv([1-5])\\.0\\.weight$");
    std::set<int> tail;
    for (const auto& n : t.names()) {
        std::smatch m;
        if (std::regex_match(n, m, body)) l.blocks = std::max(l.blocks, std::stoi(m[1].str()) + 1);
        if (std::regex_match(n, m, std::regex("^model\\.(\\d+)\\.weight$")) && std::stoi(m[1].str()) >= 2 &&
            t.shape(n).size() == 4)
            tail.insert(std::stoi(m[1].str()));
    }
    l.name["conv_first"] = "model.0";
    for (int i = 0; i < l.blocks; ++i)
        for (int r = 1; r <= 3; ++r)
            for (int k = 1; k <= 5; ++k)
                l.name["body." + std::to_string(i) + ".rdb" + std::to_string(r) + ".conv" + std::to_string(k)] =
                    "model.1.sub." + std::to_string(i) + ".RDB" + std::to_string(r) + ".conv" + std::to_string(k) + ".0";
    l.name["conv_body"] = "model.1.sub." + std::to_string(l.blocks);
    const std::vector<int> idx(tail.begin(), tail.end());
    const char* const x4[] = {"conv_up1", "conv_up2", "conv_hr", "conv_last"};
    const char* const x2[] = {"conv_up1", "conv_hr", "conv_last"};
    if (idx.size() == 4)
        for (size_t i = 0; i < 4; ++i) l.name[x4[i]] = "model." + std::to_string(idx[i]);
    else if (idx.size() == 3)
        for (size_t i = 0; i < 3; ++i) l.name[x2[i]] = "model." + std::to_string(idx[i]);
    l.scale = idx.size() == 4 ? 4 : idx.size() == 3 ? 2 : 0;
    return l;
}

std::vector<std::string> conv_order(int blocks, int scale) {
    std::vector<std::string> out = {"conv_first"};
    for (int i = 0; i < blocks; ++i)
        for (int r = 1; r <= 3; ++r)
            for (int k = 1; k <= 5; ++k)
                out.push_back("body." + std::to_string(i) + ".rdb" + std::to_string(r) + ".conv" + std::to_string(k));
    out.push_back("conv_body");
    out.push_back("conv_up1");
    if (scale == 4) out.push_back("conv_up2");
    out.push_back("conv_hr");
    out.push_back("conv_last");
    return out;
}

// The shape a conv of ours has: [Cout, Cin, 3, 3].
std::array<int64_t, 4> conv_shape(const std::string& n) {
    if (n == "conv_first") return {kNf, 3, 3, 3};
    if (n == "conv_last") return {3, kNf, 3, 3};
    if (n.rfind("body.", 0) == 0) {
        const int k = n.back() - '0';
        return {k == 5 ? kNf : kGc, kNf + kGc * (k - 1), 3, 3};
    }
    return {kNf, kNf, 3, 3};
}

std::string check_layout(const Tensors& t, const Layout& l) {
    if (l.name.empty()) return "it has no conv_first (not an RRDBNet: ESRGAN / Real-ESRGAN)";
    if (l.blocks < 1) return "it has no RRDB blocks";
    if (l.scale != 4 && l.scale != 2) return "it is a x" + std::to_string(l.scale) + " model; x4 and x2 run";
    for (const auto& n : conv_order(l.blocks, l.scale)) {
        auto it = l.name.find(n);
        if (it == l.name.end() || !t.has(it->second + ".weight") || !t.has(it->second + ".bias"))
            return "it has no " + n;
        const auto want = conv_shape(n);
        const auto& s = t.shape(it->second + ".weight");
        if (s.size() != 4 || s[0] != want[0] || s[1] != want[1] || s[2] != 3 || s[3] != 3) {
            if (n == "conv_first" && s.size() == 4 && s[1] != 3)
                return "its conv_first reads " + std::to_string(s[1]) + " channels (3 run)";
            return "its " + n + " is not the RRDBNet of 64 features and 32 growth channels (shape)";
        }
        for (const char* suffix : {".weight", ".bias"}) {
            const std::string& ty = t.type(it->second + suffix);
            if (ty != "F32" && ty != "F16" && ty != "BF16") return "its " + n + " is of type " + ty + " (F32, F16 and BF16 run)";
        }
        const auto& b = t.shape(it->second + ".bias");
        if (b.size() != 1 || b[0] != want[0]) return "its " + n + ".bias has the wrong shape";
    }
    return {};
}

// ---------------------------------------------------------------------------------------------------- packing

// esrgan_pipeline.conv_weights: (w [Cout][Cin][3][3], b, the input tensor's channels, up).
struct ConvW {
    std::vector<float> w, b;
    int cout = 0, cin = 0, cin_tensor = 0;
    bool up = false;
};

ConvW conv_weights(const Tensors& t, const Layout& l, const std::string& n) {
    ConvW c;
    const auto s = conv_shape(n);
    c.cout = static_cast<int>(s[0]);
    c.cin = static_cast<int>(s[1]);
    std::vector<float> w = t.floats(l.name.at(n) + ".weight");
    c.b = t.floats(l.name.at(n) + ".bias");
    if (n == "conv_first") {
        // IN's layout: colour ch, part p at 16 ch + 8 p, 0..255 (1 / 255 here)
        c.cin = kInPx;
        c.cin_tensor = kInPx;
        c.w.assign(static_cast<size_t>(c.cout) * kInPx * 9, 0.f);
        for (int o = 0; o < c.cout; ++o)
            for (int ch = 0; ch < 3; ++ch)
                for (int p = 0; p < 2; ++p)
                    for (int k = 0; k < 9; ++k)
                        c.w[(static_cast<size_t>(o) * kInPx + 16 * ch + 8 * p) * 9 + k] =
                            w[(static_cast<size_t>(o) * 3 + ch) * 9 + k] / 255.f;
        return c;
    }
    c.w = std::move(w);
    if (n.rfind("body.", 0) == 0) {
        const int k = n.back() - '0';
        static const int read[] = {64, 128, 128, 192, 192};
        c.cin_tensor = read[k - 1];
        if (k == 5) {                             // the RDB's 0.2 folded in
            for (float& v : c.w) v *= 0.2f;
            for (float& v : c.b) v *= 0.2f;
        }
        return c;
    }
    c.cin_tensor = kNf;
    c.up = n == "conv_up1" || n == "conv_up2";
    return c;
}

// conv_pack.pack_conv into out: per phase and output tile of n_t channels (128, or an F32 set's 32), the bias object (a
// B object's bytes, the tile's biases first as bf16, or f32_bias fp32) and pack_b of its [K, n_t] slice, K = (cin chunk
// of 64, ky, kx, channel).
void pack_conv(const ConvW& c, std::vector<uint8_t>& out, int n_t, bool f32_bias) {
    const int cop = (c.cout + n_t - 1) / n_t * n_t;
    const int cip = std::max((c.cin + 63) / 64 * 64, c.cin_tensor);
    const int K = cip * 9;
    const int phases = c.up ? 4 : 1;
    std::vector<float> m(static_cast<size_t>(K) * cop);       // [K][cop] of one phase
    for (int ph = 0; ph < phases; ++ph) {
        std::fill(m.begin(), m.end(), 0.f);
        const int py = ph / 2, px = ph % 2;
        for (int o = 0; o < c.cout; ++o)
            for (int i = 0; i < c.cin; ++i) {
                double tap[3][3] = {};
                for (int ky = 0; ky < 3; ++ky)
                    for (int kx = 0; kx < 3; ++kx) {
                        const double v = c.w[((static_cast<size_t>(o) * c.cin + i) * 3 + ky) * 3 + kx];
                        if (c.up)                    // conv_pack.phase_weights: the taps that land on (sy, sx), in fp64
                            tap[(py + ky + 1) / 2][(px + kx + 1) / 2] += v;
                        else
                            tap[ky][kx] = v;
                    }
                for (int sy = 0; sy < 3; ++sy)
                    for (int sx = 0; sx < 3; ++sx) {
                        const int k = (((i / 64) * 3 + sy) * 3 + sx) * 64 + i % 64;
                        m[static_cast<size_t>(k) * cop + o] = static_cast<float>(tap[sy][sx]);
                    }
            }
        const size_t b_obj = static_cast<size_t>(64) * n_t * 9 / 8;      // a B object, and the bias object
        for (int ct = 0; ct < cop / n_t; ++ct) {
            const size_t at = out.size();
            out.resize(at + b_obj + static_cast<size_t>(K) * n_t * 9 / 8, 0);
            uint8_t* bias = out.data() + at;
            for (int j = 0; j < n_t; ++j) {
                const int o = ct * n_t + j;
                const float v = o < c.cout ? c.b[o] : 0.f;
                if (f32_bias) {
                    std::memcpy(bias + 4 * j, &v, 4);
                } else {
                    const uint16_t h = float_to_bf16(v);
                    std::memcpy(bias + 2 * j, &h, 2);
                }
            }
            uint8_t* p = out.data() + at + b_obj;
            // pack_b: [k tile][n block][k block 8][8 n][8 k], a block the 8 k values of one output column
            for (int kt = 0; kt < K / 64; ++kt)
                for (int nb = 0; nb < n_t / 8; ++nb)
                    for (int kb = 0; kb < 8; ++kb)
                        for (int nin = 0; nin < 8; ++nin) {
                            float v[8];
                            const int col = ct * n_t + nb * 8 + nin;
                            for (int kin = 0; kin < 8; ++kin)
                                v[kin] = m[static_cast<size_t>(kt * 64 + kb * 8 + kin) * cop + col];
                            lora::encode_block(v, p);
                            p += 9;
                        }
        }
    }
}

}  // namespace

std::string upscaler_problem(const fs::path& file) {
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) return "no such file";
    try {
        const Tensors t(file, true);
        return check_layout(t, read_layout(t));
    } catch (const std::exception& e) {
        return e.what();
    }
}

std::shared_ptr<const KernelStore> find_upscale_kernels(const std::string& kernels_dir, std::string* why) {
    std::shared_ptr<const KernelStore> k;
    if (!kernels_dir.empty()) {
        k = folder_kernels(fs::u8path(kernels_dir));
    } else {
        k = embedded_kernels(kUpscaleFamily, why);
        if (!k) return nullptr;
    }
    if (!k->exists("flex_kernels.json")) {
        *why = k->describe() + " has no flex_kernels.json";
        return nullptr;
    }
    const json m = k->json("flex_kernels.json");
    if (m.value("format", std::string()) != kUpscaleFormat || !m.value("complete", false) || !m.contains("tiles")) {
        *why = k->describe() + " is not a complete " + kUpscaleFormat + " kernel set";
        return nullptr;
    }
    return k;
}

// ---------------------------------------------------------------------------------------------------- the NPU side

struct Upscaler::Impl {
    struct Buf {
        xrt::bo bo;
        size_t bytes = 0;
        std::map<std::pair<size_t, size_t>, xrt::bo> views;
    };
    struct Op {
        int set = 0;
        std::string stream;
        json args;
        xrt::run run;
    };

    std::shared_ptr<const KernelStore> kernels;
    xrt::device dev;
    json manifest, sched;
    int T = 0, halo = 0, scale = 0, blocks = 0;
    xrt::elf elf;
    xrt::hw_context ctx;
    std::map<std::string, xrt::ext::kernel> kern;
    std::vector<std::string> set_names;
    std::map<std::string, int> set_index;
    std::vector<std::array<xrt::ext::kernel*, 2>> cfg_kernel;
    std::vector<std::array<std::deque<xrt::run>, 2>> cfg_runs;
    int flip = 0;
    std::map<std::string, Buf> bufs;
    Buf weights;
    std::map<std::string, std::pair<size_t, size_t>> table;     // conv -> (byte offset, bytes) in weights
    std::vector<Op> ops;                                         // every op of a tile, bound, in order
    std::string out_buf;
    int out_grid = 0, out_pitch = 0, out_px = 0;

    xrt::bo& view(Buf& b, size_t off, size_t n, const std::string& what) {
        if (off == 0 && (n == 0 || n == b.bytes)) return b.bo;
        if (n == 0) n = b.bytes - off;
        if (off > b.bytes || n > b.bytes - off) throw std::runtime_error("a view past the end of " + what);
        auto key = std::make_pair(off, n);
        auto it = b.views.find(key);
        if (it == b.views.end()) it = b.views.emplace(key, xrt::bo(b.bo, n, off)).first;
        return it->second;
    }

    Buf alloc(size_t bytes) {
        Buf b;
        b.bo = xrt::ext::bo(dev, bytes);
        b.bytes = bytes;
        std::memset(b.bo.map<void*>(), 0, bytes);
        return b;
    }

    void make_kernels(const std::vector<std::string>& names) {
        std::vector<std::string> todo;
        for (const auto& n : names)
            if (!kern.count(n) && std::find(todo.begin(), todo.end(), n) == todo.end()) todo.push_back(n);
        std::vector<std::optional<xrt::ext::kernel>> made(todo.size());
        std::atomic<size_t> next{0};
        const auto work = [&]() {
            for (size_t i = next++; i < todo.size(); i = next++) made[i].emplace(ctx, todo[i]);
        };
        std::vector<std::future<void>> workers;
        for (size_t i = 0; i < std::min(kKernelThreads, todo.size()); ++i) workers.push_back(std::async(std::launch::async, work));
        for (auto& w : workers) w.wait();
        for (auto& w : workers) w.get();
        for (size_t i = 0; i < todo.size(); ++i) kern.emplace(todo[i], std::move(*made[i]));
    }

    // The op of a program entry, its weights those of `prefix` + its weight name.
    Op make_op(const json& o, const std::string& prefix) {
        Op op;
        const std::string set = o.at(0).get<std::string>();
        op.set = set_index.at(set);
        op.stream = o.at(1).get<std::string>();
        op.args = o.at(2);
        op.run = xrt::run(kern.at(set + ":" + op.stream));
        int i = 0;
        for (const auto& a : op.args) {
            const std::string name = a.at(0).get<std::string>();
            if (name.rfind("w:", 0) == 0) {
                const auto& [off, n] = table.at(prefix + name.substr(2));
                op.run.set_arg(i++, view(weights, off, n, "the weights"));
            } else {
                auto it = bufs.find(name);
                if (it == bufs.end()) throw std::runtime_error("the schedule names an unknown buffer " + name);
                op.run.set_arg(i++, view(it->second, a.at(1).get<size_t>(), a.at(2).get<size_t>(), name));
            }
        }
        return op;
    }

    // Every op of a tile, in order: a stretch is a set's configure run and the ops after it on that set, as one
    // runlist (engine_replay.cpp's execute: a context preempted between our commands would lose its configuration).
    void run_tile() {
        struct Stretch {
            xrt::runlist list;
            int set = -1, v = 0;
            size_t cfg = 0;
        };
        std::vector<std::array<std::vector<size_t>, 2>> free(set_names.size());
        for (size_t s = 0; s < free.size(); ++s)
            for (int v = 0; v < 2; ++v)
                for (size_t i = cfg_runs[s][v].size(); i-- > 0;) free[s][v].push_back(i);
        std::deque<Stretch> inflight;
        std::optional<Stretch> open;
        auto wait_oldest = [&] {
            Stretch s = std::move(inflight.front());
            inflight.pop_front();
            try {
                s.list.wait();
            } catch (const xrt::runlist::command_error& e) {
                throw std::runtime_error("an upscale op failed on the NPU: state " +
                                         std::to_string(static_cast<int>(e.get_command_state())));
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
            for (auto& op : ops) {
                if (!open || op.set != open->set) {
                    close();
                    open = Stretch{xrt::runlist(ctx)};
                    const int v = flip;
                    flip ^= 1;
                    auto& pool = cfg_runs[op.set][v];
                    auto& fr = free[op.set][v];
                    size_t i = pool.size();
                    if (fr.empty()) pool.emplace_back(*cfg_kernel[op.set][v]);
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
                try { s.list.wait(); } catch (...) {}
            }
            throw;
        }
    }
};

Upscaler::Upscaler(const fs::path& weights_file, std::shared_ptr<const KernelStore> kernel_set, const flm_rt::device* device,
                   Options options)
    : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    m.kernels = std::move(kernel_set);
    if (!m.kernels) throw std::runtime_error("no kernel set");
    // the model
    const Tensors t(weights_file);
    const Layout l = read_layout(t);
    if (const std::string why = check_layout(t, l); !why.empty())
        throw std::runtime_error(path_utf8(weights_file) + " is not an upscaler this engine runs: " + why);
    m.scale = l.scale;
    m.blocks = l.blocks;
    // the kernel set and the tile
    m.manifest = m.kernels->json("flex_kernels.json");
    if (m.manifest.value("format", std::string()) != kUpscaleFormat || !m.manifest.value("complete", false))
        throw std::runtime_error(m.kernels->describe() + " is not a complete " + kUpscaleFormat + " kernel set");
    const json& tiles = m.manifest.at("tiles");
    if (!tiles.is_object() || tiles.empty()) throw std::runtime_error(m.kernels->describe() + " has no tiles");
    // the tile asked for, else the largest (the fewest seams: esrgan_pipeline.DEFAULT_TILES)
    std::string key = options.tile > 0 ? std::to_string(options.tile) : std::string();
    if (key.empty())
        for (auto& [k, v] : tiles.items())
            if (key.empty() || std::stoi(k) > std::stoi(key)) key = k;
    if (!tiles.contains(key)) throw std::runtime_error(m.kernels->describe() + " has no tile of " + key + " pixels");
    const json& entry = tiles.at(key);
    m.T = std::stoi(key);
    m.halo = options.halo >= 0 ? options.halo : m.manifest.value("halo", 16);
    if (m.halo < 0 || 2 * m.halo >= m.T) throw std::runtime_error("a halo of " + std::to_string(m.halo) + " does not fit a tile of " + key);
    m.sched = m.kernels->json(entry.at("schedule").get<std::string>());
    if (m.sched.value("tile", 0) != m.T) throw std::runtime_error("the schedule of tile " + key + " is not that tile's");
    // the weights, packed (esrgan_pipeline.pack_model's order and alignment) for the tiles of the set's convs: 128
    // output channels and bf16 biases (the first set), or 32 and fp32 (an F32 set)
    const int n_t = m.sched.value("cout_tile", 128);
    const bool f32_bias = m.sched.value("bias", std::string("bf16")) == "f32";
    if (n_t != 128 && n_t != 32) throw std::runtime_error("the schedule's convs have tiles of " + std::to_string(n_t) + " channels");
    std::vector<uint8_t> packed;
    for (const auto& n : conv_order(m.blocks, m.scale)) {
        const size_t at = packed.size();
        pack_conv(conv_weights(t, l, n), packed, n_t, f32_bias);
        m.table[n] = {at, packed.size() - at};
        packed.resize((packed.size() + kAlign - 1) / kAlign * kAlign, 0);
    }
    if (timing()) std::fprintf(stderr, "  timing upscale: read and pack the weights: %.2f s (%.1f MB)\n", since(t0), packed.size() / 1e6);
    // the context
    const auto t1 = std::chrono::steady_clock::now();
    m.dev = device ? *device : xrt::device(0u);
    {
        const std::vector<char> bytes = m.kernels->bytes(entry.at("elf").get<std::string>());
        m.elf = xrt::elf(bytes.data(), bytes.size());
    }
    m.ctx = xrt::hw_context(m.dev, m.elf, {{"priority", kPriority}}, xrt::hw_context::access_mode::shared);
    for (const auto& s : entry.at("sets")) {
        m.set_index[s.get<std::string>()] = static_cast<int>(m.set_names.size());
        m.set_names.push_back(s.get<std::string>());
    }
    std::vector<std::string> names;
    for (const auto& s : m.set_names) {
        const json& c = entry.at("cfg").at(s);
        names.push_back(c.at(0).get<std::string>());
        names.push_back(c.at(1).get<std::string>());
    }
    const json& progs = m.sched.at("programs");
    const std::string tail = m.scale == 4 ? "x4" : "x2";
    for (const char* p : {"first", "block", "trunk"})
        for (const auto& o : progs.at(p)) names.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
    for (const auto& o : progs.at(tail)) names.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
    m.make_kernels(names);
    for (size_t i = 0; i < m.set_names.size(); ++i)
        m.cfg_kernel.push_back({&m.kern.at(names[2 * i]), &m.kern.at(names[2 * i + 1])});
    m.cfg_runs.resize(m.set_names.size());
    // buffers and ops
    for (auto& [name, bytes] : m.sched.at("buffers").items()) m.bufs.emplace(name, m.alloc(bytes.get<size_t>()));
    m.weights = m.alloc(packed.size());
    std::memcpy(m.weights.bo.map<void*>(), packed.data(), packed.size());
    packed = {};
    m.weights.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (auto& [name, b] : m.bufs) b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (const auto& o : progs.at("first")) m.ops.push_back(m.make_op(o, ""));
    for (int i = 0; i < m.blocks; ++i)
        for (const auto& o : progs.at("block")) m.ops.push_back(m.make_op(o, "body." + std::to_string(i) + "."));
    for (const auto& o : progs.at("trunk")) m.ops.push_back(m.make_op(o, ""));
    for (const auto& o : progs.at(tail)) m.ops.push_back(m.make_op(o, ""));
    const json& out = m.sched.at("outputs").at(tail);
    m.out_buf = out.at("buffer").get<std::string>();
    m.out_grid = out.at("grid").get<int>();
    m.out_pitch = out.at("pitch").get<int>();
    m.out_px = out.at("px_stride").get<int>();
    if (m.out_grid != m.scale * m.T) throw std::runtime_error("the schedule's output is not the tile's at x" + std::to_string(m.scale));
    if (timing())
        std::fprintf(stderr, "  timing upscale: context, kernels, buffers and %zu ops: %.2f s\n", m.ops.size(), since(t1));
}

Upscaler::~Upscaler() = default;

int Upscaler::scale() const { return impl_->scale; }
int Upscaler::blocks() const { return impl_->blocks; }
int Upscaler::tile() const { return impl_->T; }
int Upscaler::halo() const { return impl_->halo; }
int Upscaler::max_side() { return kMaxSide; }

std::string Upscaler::size_problem(int width, int height) const {
    if (width <= 0 || height <= 0) return "an image needs a width and a height";
    if (width > kMaxSide || height > kMaxSide)
        return "an image of up to " + std::to_string(kMaxSide) + " pixels a side is upscaled";
    const uint64_t bytes = static_cast<uint64_t>(width) * height * 3 * impl_->scale * impl_->scale;
    if (bytes >= (1ull << 31)) return "the upscaled image would be 2 GB or more";
    return {};
}

namespace {

// esrgan_pipeline.tile_starts: every T - 2 halo, the last ending at n (one tile at 0 when n <= T).
std::vector<int> tile_starts(int n, int T, int halo) {
    if (n <= T) return {0};
    std::vector<int> s;
    for (int x = 0; x < n - T; x += T - 2 * halo) s.push_back(x);
    if (s.empty() || s.back() != n - T) s.push_back(n - T);
    return s;
}

// esrgan_pipeline.ramp_weights: a tile's weight per output pixel along an axis.
std::vector<float> ramp(int i, int count, int T, int halo, int scale) {
    const double m = halo / 2, r = halo;
    std::vector<float> w(static_cast<size_t>(T) * scale);
    for (size_t k = 0; k < w.size(); ++k) {
        const double x = (k + 0.5) / scale;
        double v = 1.0;
        if (i > 0) v *= std::clamp((x - m) / r, 0.0, 1.0);
        if (i + 1 < count) v *= std::clamp((T - m - x) / r, 0.0, 1.0);
        w[k] = static_cast<float>(v);
    }
    return w;
}

// The source pixel of padded coordinate x of an axis of n pixels: reflection past the end (n >= 2), else the edge.
int reflect(int x, int n) {
    if (x < n) return x;
    if (n < 2) return n - 1;
    const int period = 2 * (n - 1);
    int k = x % period;
    return k < n ? k : period - k;
}

}  // namespace

int Upscaler::tiles(int width, int height) const {
    return static_cast<int>(tile_starts(width, impl_->T, impl_->halo).size() *
                            tile_starts(height, impl_->T, impl_->halo).size());
}

void Upscaler::upscale(const uint8_t* rgb, int width, int height, uint8_t* out,
                       const std::function<bool(int, int)>& progress) {
    Impl& m = *impl_;
    if (const std::string why = size_problem(width, height); !why.empty()) throw std::runtime_error(why);
    const int T = m.T, S = m.scale, ow = width * S, oh = height * S;
    const std::vector<int> xs = tile_starts(width, T, m.halo), ys = tile_starts(height, T, m.halo);
    const int total = static_cast<int>(xs.size() * ys.size());
    std::vector<float> acc(static_cast<size_t>(ow) * oh * 3, 0.f), wsum(static_cast<size_t>(ow) * oh, 0.f);
    Impl::Buf& in = m.bufs.at("IN");
    Impl::Buf& ob = m.bufs.at(m.out_buf);
    const int in_pitch = T + 2;
    const auto t0 = std::chrono::steady_clock::now();
    double npu_s = 0;
    int done = 0;
    for (size_t yi = 0; yi < ys.size(); ++yi) {
        const std::vector<float> wy = ramp(static_cast<int>(yi), static_cast<int>(ys.size()), T, m.halo, S);
        for (size_t xi = 0; xi < xs.size(); ++xi) {
            if (progress && !progress(done, total)) throw Cancelled();
            const int x0 = xs[xi], y0 = ys[yi];
            // the tile's input: colour c as 0..255 in two parts at 16 c and 16 c + 8 (esrgan_pipeline.split_input)
            auto* px = in.bo.map<uint16_t*>();
            for (int y = 0; y < T; ++y) {
                const int sy = reflect(y0 + y, height);
                for (int x = 0; x < T; ++x) {
                    const int sx = reflect(x0 + x, width);
                    const uint8_t* p = rgb + (static_cast<size_t>(sy) * width + sx) * 3;
                    uint16_t* q = px + (static_cast<size_t>(y + 1) * in_pitch + x + 1) * kInPx;
                    for (int c = 0; c < 3; ++c) {
                        const int v = p[c], hi = v >= 128 ? (v & ~1) : v;
                        q[16 * c] = float_to_bf16(static_cast<float>(hi));
                        q[16 * c + 8] = float_to_bf16(static_cast<float>(v - hi));
                    }
                }
            }
            in.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            const auto tn = std::chrono::steady_clock::now();
            m.run_tile();
            npu_s += since(tn);
            ob.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            const uint16_t* o = ob.bo.map<const uint16_t*>();
            const std::vector<float> wx = ramp(static_cast<int>(xi), static_cast<int>(xs.size()), T, m.halo, S);
            const int ty1 = std::min(T * S, oh - y0 * S), tx1 = std::min(T * S, ow - x0 * S);
            for (int y = 0; y < ty1; ++y) {
                const size_t row = static_cast<size_t>(y0 * S + y) * ow;
                for (int x = 0; x < tx1; ++x) {
                    const float w = wy[y] * wx[x];
                    if (w <= 0.f) continue;
                    const uint16_t* q = o + (static_cast<size_t>(y + 1) * m.out_pitch + x + 1) * m.out_px;
                    const size_t at = row + x0 * S + x;
                    for (int c = 0; c < 3; ++c) acc[at * 3 + c] += w * bf16_to_float(q[c]);
                    wsum[at] += w;
                }
            }
            ++done;
        }
    }
    for (size_t i = 0; i < wsum.size(); ++i)
        for (int c = 0; c < 3; ++c) {
            const float v = wsum[i] > 0.f ? acc[i * 3 + c] / wsum[i] : 0.f;
            out[i * 3 + c] = static_cast<uint8_t>(std::lrint(std::clamp(v, 0.f, 1.f) * 255.f));
        }
    if (timing())
        std::fprintf(stderr, "  timing upscale: %dx%d -> %dx%d in %d tiles: %.2f s (NPU %.2f s)\n", width, height, ow, oh,
                     total, since(t0), npu_s);
    if (progress) progress(done, total);
}

}  // namespace open_diffusion

// The language model programs as a kernel set, and attach() with it (npu_lm_set.hpp).
#include "npu_lm_set.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>

#include "kernel_store.hpp"
#include "nlohmann/json.hpp"

namespace open_diffusion::npu_lm {

namespace {

using json = nlohmann::json;

std::function<const flm_rt::device*()>& opener() {
    static std::function<const flm_rt::device*()> open;
    return open;
}

bool timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRIXFLOW_TIMING");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

// The set: the folder a test names, else the library's own
std::shared_ptr<const KernelStore> the_set(std::string* why) {
    const char* dir = std::getenv("STRIXFLOW_LM_KERNELS");
    if (dir && *dir) return folder_kernels(std::filesystem::u8path(dir));
    return embedded_kernels(kSetFamily, why);
}

}  // namespace

void set_device(std::function<const flm_rt::device*()> open) { opener() = std::move(open); }

bool find_program(const cpu_decoder::Decoder& dec, bool head, Program* out, std::string* why) {
    const cpu_decoder::Weights& w = dec.weights();
    const cpu_decoder::Dims& d = w.d;
    std::string reason;
    const std::shared_ptr<const KernelStore> set = the_set(&reason);
    if (!set) {
        *why = "no " + std::string(kSetFamily) + " kernel set: " + reason;
        return false;
    }
    if (!set->exists("flex_kernels.json")) {
        *why = set->describe() + " has no flex_kernels.json";
        return false;
    }
    const json m = set->json("flex_kernels.json");
    if (m.value("format", std::string()) != kSetFormat || !m.value("complete", false) || !m.contains("programs")) {
        *why = set->describe() + " is not a complete set of language model programs";
        return false;
    }
    const bool qk_norm = !w.layers.empty() && !w.layers[0].q_norm.empty();
    const bool bias = !w.layers.empty() && !w.layers[0].qkv.bias.empty();
    const json* best = nullptr;
    bool best_holds = false;
    size_t best_vocab = 0, best_kv = 0;
    for (const json& p : m.at("programs")) {
        if (p.contains("unit")) continue;         // a program of another unit (attach_q35's)
        const size_t kv = p.value("kv_heads", size_t{0});
        if (p.value("dim", size_t{0}) != d.dim || p.value("heads", size_t{0}) != d.heads || p.value("head_dim", size_t{0}) != d.head_dim ||
            p.value("ffn", size_t{0}) != d.ffn || d.kv_heads == 0 || kv % d.kv_heads != 0 || p.value("qk_norm", false) != qk_norm ||
            p.value("bias", false) != bias || static_cast<float>(p.value("eps", 0.0)) != d.eps)
            continue;
        // with a head: the smallest that holds the vocabulary; a program without one for it still runs the layers, and
        // of those the one with the fewest K/V heads
        const size_t vocab = p.value("vocab", size_t{0});
        const bool holds = head && vocab != 0 && vocab >= d.vocab;
        bool better = true;
        if (best && holds != best_holds) better = holds;
        else if (best && holds) better = vocab < best_vocab;
        else if (best) better = kv < best_kv;
        if (!better) continue;
        best = &p;
        best_holds = holds;
        best_vocab = vocab;
        best_kv = kv;
    }
    if (!best) {
        *why = "no program of " + std::to_string(d.dim) + ", " + std::to_string(d.heads) + " / " + std::to_string(d.kv_heads) + " heads of " +
               std::to_string(d.head_dim) + ", FFN " + std::to_string(d.ffn) + (qk_norm ? " with" : " without") + " q / k norms" +
               (bias ? " and with q / k / v biases" : "");
        return false;
    }
    const json& p = *best;
    const std::string file = p.value("file", std::string());
    const std::string weights = p.value("weights", std::string("q8_0"));
    if (file.empty() || !set->exists(file) || weights != "q8_0") {
        *why = set->describe() + ": the program " + p.value("name", std::string("?")) + " is not there or not one of 8-bit weights";
        return false;
    }
    Program g;
    g.name = p.value("name", file);
    g.xclbin = set->bytes(file);
    g.dim = d.dim;
    g.heads = d.heads;
    g.kv_heads = p.value("kv_heads", size_t{0});
    g.head_dim = d.head_dim;
    g.ffn = d.ffn;
    g.vocab = p.value("vocab", size_t{0});
    g.qk_norm = qk_norm;
    g.qkv_bias = bias;
    g.eps = static_cast<float>(p.value("eps", 0.0));
    g.rtp_rms = p.value("rtp_rms", uint32_t{0});
    g.rtp_proj = p.value("rtp_proj", uint32_t{0});
    g.rtp_qk = p.value("rtp_qk", uint32_t{0});
    g.rtp_kv = p.value("rtp_kv", uint32_t{0});
    for (Format& f : g.format) f = Format::q8_0;
    g.unit = 0;
    *out = std::move(g);
    return true;
}

std::shared_ptr<Model> attach_set(cpu_decoder::Decoder& dec, cpu_text::Pool& pool, bool head, const std::string& what,
                                  const flm_rt::device* device) {
    if (!enabled()) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    Program program;
    std::string why;
    try {
        if (!find_program(dec, head, &program, &why)) {
            if (timing()) std::fprintf(stderr, "  timing npu_lm: %s: %s; its token steps run on the CPU\n", what.c_str(), why.c_str());
            return nullptr;
        }
        const cpu_decoder::Weights& w = dec.weights();
        // the head on the NPU only where the program has one for the model's vocabulary
        const bool npu_head = head && w.d.vocab != 0 && program.vocab >= w.d.vocab && w.head.out >= w.d.vocab;
        if (!device && opener()) device = opener()();
        std::shared_ptr<Model> model = attach(dec, program, device, pool, npu_head);
        model->label = what;
        model->warm();
        if (timing())
            std::fprintf(stderr, "  timing npu_lm: %s: the token steps on the NPU (%s, the head on the %s), %.2f GB there, in %.2f s\n", what.c_str(),
                         program.name.c_str(), npu_head ? "NPU" : "CPU", model->bytes() / 1e9,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return model;
    } catch (const std::exception& e) {
        dec.step = nullptr;
        std::fprintf(stderr, "StrixFlow: %s: the language model could not be put on the NPU (%s); its token steps run on the CPU\n", what.c_str(),
                     e.what());
        return nullptr;
    }
}

namespace {

// The Qwen3.5 unit's program of this width: the file a test names, else the set's
bool find_q35_program(const npu_q35::Dims& dims, npu_q35::Program* out, std::string* why) {
    npu_q35::Program g;
    if (const char* file = std::getenv("STRIXFLOW_Q35_PROGRAM"); file && *file) {
        // the addresses of the build this unit's sources make (its rtp_addresses.txt)
        g.name = std::filesystem::u8path(file).stem().string();
        FILE* f = nullptr;
#ifdef _WIN32
        f = _wfopen(std::filesystem::u8path(file).wstring().c_str(), L"rb");
#else
        f = std::fopen(file, "rb");
#endif
        if (!f) {
            *why = std::string("the program file ") + file + " cannot be read";
            return false;
        }
        char buf[65536];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) g.xclbin.insert(g.xclbin.end(), buf, buf + n);
        std::fclose(f);
        g.rtp_qk = 53248;
        g.rtp_kv = 53536;
        *out = std::move(g);
        return true;
    }
    std::string reason;
    const std::shared_ptr<const KernelStore> set = the_set(&reason);
    if (!set) {
        *why = "no " + std::string(kSetFamily) + " kernel set: " + reason;
        return false;
    }
    if (!set->exists("flex_kernels.json")) {
        *why = set->describe() + " has no flex_kernels.json";
        return false;
    }
    const json m = set->json("flex_kernels.json");
    if (m.value("format", std::string()) != kSetFormat || !m.value("complete", false) || !m.contains("programs")) {
        *why = set->describe() + " is not a complete set of language model programs";
        return false;
    }
    for (const json& p : m.at("programs")) {
        if (p.value("unit", std::string()) != "qwen3_5" || p.value("dim", size_t{0}) != dims.D || p.value("ffn", size_t{0}) != dims.F) continue;
        const std::string file = p.value("file", std::string());
        if (file.empty() || !set->exists(file) || p.value("weights", std::string("q8_0")) != "q8_0") {
            *why = set->describe() + ": the program " + p.value("name", std::string("?")) + " is not there or not one of 8-bit weights";
            return false;
        }
        g.name = p.value("name", file);
        g.xclbin = set->bytes(file);
        g.rtp_qk = p.value("rtp_qk", uint32_t{0});
        g.rtp_kv = p.value("rtp_kv", uint32_t{0});
        *out = std::move(g);
        return true;
    }
    *why = "no Qwen3.5 program of " + std::to_string(dims.D) + ", FFN " + std::to_string(dims.F);
    return false;
}

}  // namespace

std::shared_ptr<npu_q35::Model> attach_q35(const npu_q35::Dims& dims, const std::vector<npu_q35::Layer>& layers, std::vector<float> rope_inv,
                                           cpu_text::Pool& pool, const std::string& what, const flm_rt::device* device) {
    if (!enabled()) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    npu_q35::Program program;
    std::string why;
    try {
        if (!find_q35_program(dims, &program, &why)) {
            if (timing()) std::fprintf(stderr, "  timing npu_lm: %s: %s; its token steps run on the CPU\n", what.c_str(), why.c_str());
            return nullptr;
        }
        if (!device && opener()) device = opener()();
        auto model = std::make_shared<npu_q35::Model>(program, dims, layers, std::move(rope_inv), device, pool);
        model->label = what;
        if (timing())
            std::fprintf(stderr, "  timing npu_lm: %s: the token steps on the NPU (%s, the head on the CPU), %.2f GB there, in %.2f s\n", what.c_str(),
                         program.name.c_str(), model->bytes() / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return model;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "StrixFlow: %s: the language model could not be put on the NPU (%s); its token steps run on the CPU\n", what.c_str(),
                     e.what());
        return nullptr;
    }
}

}  // namespace open_diffusion::npu_lm

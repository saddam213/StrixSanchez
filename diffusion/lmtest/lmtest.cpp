// lmtest - the checks of cpu_decoder.hpp (not part of the library): logits against a reference, the Q8 path against
// the bf16 path, and the speed of a token step and of a prefill.
//
//   lmtest numerics <gguf> <ids.bin> <out.bin> [--bf16] [--prefill N] [--chunk M]
//       the text decoder of a Qwen3-ASR GGUF over the int32 token ids: a prefill of N rows (default 32), a second
//       prefill of M rows at the cache's end (default 8), then one row a step; the logits of every row as float32
//       [rows][vocab] into out.bin
//   lmtest same <gguf> <ids.bin>
//       the same rows with Q8 and with bf16 weights: whether every logit is bit-identical
//   lmtest speed <gguf> [--bf16] [--steps N] [--head-q8]
//       ms a token step at cache lengths 256 to 4096 (the cache filled with random bf16 rows), 8 rows a step, and
//       prefills of 128 / 512 rows
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "../common/cpu_decoder.hpp"
#include "../common/gguf.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace open_diffusion;
using clk = std::chrono::steady_clock;

namespace {

double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

std::string arg(int argc, char** argv, const char* name, const char* fallback = "") {
    for (int i = 0; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], name)) return argv[i + 1];
    return fallback;
}
bool flag(int argc, char** argv, const char* name) {
    for (int i = 0; i < argc; ++i)
        if (!std::strcmp(argv[i], name)) return true;
    return false;
}

struct Model {
    std::unique_ptr<gguf::File> g;
    cpu_decoder::Weights w;
};

// The text decoder of a Qwen3-ASR GGUF (the original layout thinker.* or transformers' model.*)
Model load(const std::string& path, bool q8, bool head_q8, cpu_text::Pool& pool) {
    Model m;
    m.g = std::make_unique<gguf::File>(path);
    const std::vector<char> b = m.g->file("config.json");
    const json root = json::parse(b.begin(), b.end());
    const json& thinker = root.contains("thinker_config") ? root["thinker_config"] : root;
    const json& t = thinker["text_config"];
    cpu_decoder::Dims d;
    d.layers = t["num_hidden_layers"];
    d.dim = t["hidden_size"];
    d.ffn = t["intermediate_size"];
    d.heads = t["num_attention_heads"];
    d.kv_heads = t["num_key_value_heads"];
    d.head_dim = t.value("head_dim", d.dim / d.heads);
    d.eps = t.value("rms_norm_eps", 1e-6f);
    d.theta = t.contains("rope_parameters") ? t["rope_parameters"].value("rope_theta", 1e6) : t.value("rope_theta", 1e6);
    const bool hf = m.g->has_tensor("model.language_model.norm.weight");
    const std::string p = hf ? "model.language_model." : "thinker.model.";
    const auto t0 = clk::now();
    m.w = cpu_decoder::load_qwen3(pool, *m.g, d, p + "layers.", p + "norm.weight", p + "embed_tokens.weight",
                                  hf ? "lm_head.weight" : "thinker.lm_head.weight", q8, head_q8);
    std::printf("model: %zu layers at %zu, ffn %zu, %zu / %zu heads of %zu, vocab %zu, theta %.0f; %s weights %.2f GB, head %s, loaded in %.0f ms\n",
                d.layers, d.dim, d.ffn, d.heads, d.kv_heads, d.head_dim, m.w.d.vocab, d.theta, q8 ? "Q8" : "bf16",
                m.w.bytes() / 1e9, m.w.head.is_q8 ? "Q8" : "bf16", ms_since(t0));
    return m;
}

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<int32_t> ids(b.size() / 4);
    std::memcpy(ids.data(), b.data(), ids.size() * 4);
    return ids;
}

// The logits of every row: a prefill of n_pre rows, a second of n_chunk, then single steps
std::vector<float> run_rows(cpu_decoder::Decoder& dec, const std::vector<int32_t>& ids, size_t n_pre, size_t n_chunk) {
    const size_t V = dec.weights().d.vocab, D = dec.weights().d.dim, N = ids.size();
    cpu_decoder::KvCache c(dec.weights().d.layers, dec.weights().d.kv_heads, dec.weights().d.head_dim, N);
    std::vector<float> logits(N * V);
    std::vector<float> x;
    size_t at = 0;
    const auto step = [&](size_t R) {
        x.resize(R * D);
        dec.embed(ids.data() + at, R, x.data());
        dec.forward(c, x.data(), R, logits.data() + at * V, true);
        at += R;
    };
    step(std::min(n_pre, N));
    if (at < N) step(std::min(n_chunk, N - at));
    while (at < N) step(1);
    return logits;
}

int numerics(int argc, char** argv) {
    cpu_text::Pool pool(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency())));
    const bool bf = flag(argc, argv, "--bf16");
    Model m = load(argv[0], !bf, !bf && flag(argc, argv, "--head-q8"), pool);
    const std::vector<int32_t> ids = read_ids(argv[1]);
    cpu_decoder::Decoder dec(m.w, pool);
    const size_t pre = std::stoul(arg(argc, argv, "--prefill", "32")), chunk = std::stoul(arg(argc, argv, "--chunk", "8"));
    const auto t0 = clk::now();
    const std::vector<float> logits = run_rows(dec, ids, pre, chunk);
    std::printf("%zu rows in %.0f ms (prefill %zu, chunk %zu)\n", ids.size(), ms_since(t0), pre, chunk);
    std::ofstream o(argv[2], std::ios::binary);
    o.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * 4));
    return 0;
}

int same(int argc, char** argv) {
    cpu_text::Pool pool(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency())));
    const std::vector<int32_t> ids = read_ids(argv[1]);
    std::vector<float> a, b;
    {
        Model m = load(argv[0], true, true, pool);
        cpu_decoder::Decoder dec(m.w, pool);
        a = run_rows(dec, ids, 32, 8);
    }
    {
        Model m = load(argv[0], false, false, pool);
        cpu_decoder::Decoder dec(m.w, pool);
        b = run_rows(dec, ids, 32, 8);
    }
    size_t diff = 0;
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) ++diff, worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
    std::printf("Q8 vs bf16: %zu of %zu logits differ (largest difference %g)\n", diff, a.size(), worst);
    return diff == 0 ? 0 : 1;
}

int speed(int argc, char** argv) {
    const size_t threads = std::stoul(arg(argc, argv, "--threads", "16"));
    cpu_text::Pool pool(threads);
    const bool bf = flag(argc, argv, "--bf16");
    Model m = load(argv[0], !bf, !bf && flag(argc, argv, "--head-q8"), pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const cpu_decoder::Dims& d = m.w.d;
    const int steps = std::atoi(arg(argc, argv, "--steps", "32").c_str());
    std::printf("isa %s, %zu threads\n", cpu_text::isa_name(dec.isa()), pool.size());
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> logits(8 * d.vocab), x(512 * d.dim);
    for (size_t R : {size_t(1), size_t(8)}) {
        std::printf("%zu row(s) a step:\n", R);
        for (size_t L : {size_t(256), size_t(1024), size_t(2048), size_t(4096)}) {
            cpu_decoder::KvCache c(d.layers, d.kv_heads, d.head_dim, L + steps * R + 8);
            for (size_t l = 0; l < d.layers; ++l)
                for (size_t i = 0; i < c.k[l].size(); ++i) c.k[l][i] = cpu_text::to_bf16(nd(rng)), c.v[l][i] = cpu_text::to_bf16(nd(rng));
            c.len = L;
            std::vector<int32_t> ids(R, 1000);
            // warm up
            dec.embed(ids.data(), R, x.data());
            dec.forward(c, x.data(), R, logits.data());
            c.len = L;
            dec.times = {};
            const auto t0 = clk::now();
            for (int s = 0; s < steps; ++s) {
                dec.embed(ids.data(), R, x.data());
                dec.forward(c, x.data(), R, logits.data());
            }
            const double per = ms_since(t0) / steps;
            const auto& t = dec.times;
            std::printf("  L %5zu: %6.2f ms a step (%5.1f steps/s): GEMMs %.2f, attention %.2f, head %.2f, other %.2f ms\n", L, per,
                        1000.0 / per, t.gemm / steps, t.attention / steps, t.head / steps, t.other / steps);
        }
    }
    for (size_t R : {size_t(128), size_t(512)}) {
        cpu_decoder::KvCache c(d.layers, d.kv_heads, d.head_dim, R);
        std::vector<int32_t> ids(R);
        for (size_t i = 0; i < R; ++i) ids[i] = static_cast<int32_t>(1000 + i);
        dec.embed(ids.data(), R, x.data());
        dec.forward(c, x.data(), R, logits.data());
        c.len = 0;
        dec.times = {};
        const auto t0 = clk::now();
        dec.embed(ids.data(), R, x.data());
        dec.forward(c, x.data(), R, logits.data());
        const auto& t = dec.times;
        std::printf("prefill %zu rows: %.1f ms (GEMMs %.1f, attention %.1f, head %.1f, other %.1f)\n", R, ms_since(t0), t.gemm,
                    t.attention, t.head, t.other);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: lmtest numerics|same|speed <gguf> ...\n");
        return 2;
    }
    try {
        const std::string cmd = argv[1];
        if (cmd == "numerics" && argc >= 5) return numerics(argc - 2, argv + 2);
        if (cmd == "same" && argc >= 4) return same(argc - 2, argv + 2);
        if (cmd == "speed") return speed(argc - 2, argv + 2);
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
    std::printf("unknown command\n");
    return 2;
}

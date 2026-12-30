// npulmtest - the checks of npu_lm.hpp on the NPU (not part of the library): a decoding-layer program's numbers against
// a float32 reference computed here from the very weights the program is given.
//
//   npulmtest blocks <gguf> <q4nx dir>
//       our 8-bit blocks of the GGUF against FastFlowLM's of the same matrices (v and down): no NPU
//   npulmtest layer <gguf> <ids.bin> <program> [--layers 0,1,13,27] [--at 0,1,2,15,16,17,31,32,45] [--rows 48]
//       one layer at a time: the hidden row of the reference in, the cache holding the reference's keys and values;
//       the row out and the key and value the program wrote against the reference
//   npulmtest stack <gguf> <ids.bin> <program> [--at 0,1,17,40] [--rows 48]
//       all layers and the head for one row over the reference's cache
//   npulmtest run <gguf> <ids.bin> <program> [--rows N] [--out logits.bin] [--no-ref]
//       every row a token step from an empty cache; the logits of every row [rows][vocab] into --out, and against
//       the reference
//   npulmtest hook <gguf> <ids.bin> <program> [--out logits.bin] [--prefill 32] [--chunk 8] [--cpu-head]
//       the decoder with its hook (the GGUF's weights only): prefills on the CPU, token steps on the NPU (the hook
//       leaves the first 16 rows to the CPU, so a shorter prefill is 16 rows); against the CPU's own steps, with the
//       time of both
//   npulmtest speed <gguf> <program> [--steps 32] [--cpu-head]
//       ms a token step at several cache lengths, NPU and CPU
//
// The attention alone (the program multiplies bf16 as block floating point, eight values of a sum at the exponent of
// the largest: these show what that costs and where):
//   npulmtest trace <gguf> <ids.bin> <program>, probe <gguf> <ids.bin> <program>
//       a row's parts against the reference; the layer's error with every cached value the row's own
//   npulmtest attn <gguf> <ids.bin> <program> [--layers 0,13] [--at 1,2,15,17,45] [--detail]
//       the attention's weights as the program has them (the layer with o an identity and down zero, least squares
//       over the cached values) against the reference's, head by head
//   npulmtest scores <gguf> <ids.bin> <program> [--layers 0,13] [--factors 0.7,...,1.3] [--detail]
//                    [--cross <kv head> --from f0 --to f1]
//       a row with one row before it, that row's key times a factor: the program's scores from the weights' ratio
//   npulmtest qread <gguf> <ids.bin> <program> [--layers 0] [--step 4] [--detail --head h]
//       the program's query, element by element
//   npulmtest kstep <gguf> <ids.bin> <program> [--layer 0] [--kv 7] [--elem 50] [--values a,b,...]
//       one element of that key set to a list of values: the score moves with its power of two only
//   npulmtest norms <gguf> -
//       the q and k norms' weights of every layer, how far apart they are (no NPU): what Shape::balance evens out;
//       STRIXFLOW_NPU_LM_BALANCE=0 runs any command without it
//
// <program>: --xclbin <file> [--rtp rms,proj,qk,kv] [--vocab n] [--kv-heads n] [--mix] [--q4nx <dir>]
//       --rtp: the addresses of the build's rtp_addresses.txt (Qwen3 1.7B's by default); --vocab: the program's head
//       (the model's by default); --kv-heads: the program's K/V heads where the model has fewer
//       --mix: FastFlowLM's mixed build (q, k, o, up, gate and the head 4-bit, v and down 8-bit, units of 10240 bytes)
//       --q4nx: the weights from FastFlowLM's package (model.q4nx, npu_q41.q4nx) instead of the GGUF: a test of the
//       program with the weights it is known to work with
// <gguf>: Qwen3-ASR's by default; --stack higgsstt | moss | yue2 | qwen3tts | higgstts | heartmula | voxtraltts | granite2b |
// voxcpm2 | voxcpm2res | vibevoice reads that model's
//       language model as its engine does. <ids.bin>: int32 token ids of a text; for a table they are not of, any rows
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <immintrin.h>
#include <nlohmann/json.hpp>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "../common/cpu_decoder.hpp"
#include "../common/gguf.hpp"
#include "../common/npu_lm.hpp"

using json = nlohmann::json;
using namespace open_diffusion;
using clk = std::chrono::steady_clock;
using npu_lm::Format;
using npu_lm::Matrix;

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
std::vector<size_t> list(const std::string& s) {
    std::vector<size_t> v;
    size_t at = 0;
    while (at < s.size()) {
        size_t end = s.find(',', at);
        if (end == std::string::npos) end = s.size();
        v.push_back(std::stoul(s.substr(at, end - at)));
        at = end + 1;
    }
    return v;
}

std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// The ids of a file (int32), folded into a table of `vocab` rows (a text's ids as the rows of another model's table: any
// rows do for a check of the arithmetic)
std::vector<int32_t> read_ids(const std::string& path, size_t vocab) {
    const std::vector<char> b = read_file(path);
    std::vector<int32_t> ids(b.size() / 4);
    std::memcpy(ids.data(), b.data(), ids.size() * 4);
    for (int32_t& id : ids)
        if (id < 0 || static_cast<size_t>(id) >= vocab) id = static_cast<int32_t>(static_cast<uint32_t>(id) % vocab);
    return ids;
}

// ---------------------------------------------------------------------------------------------------- the GGUF model

struct Lm {
    std::unique_ptr<gguf::File> g;
    cpu_decoder::Weights w;
};

// A Hugging Face text configuration's sizes
cpu_decoder::Dims dims_of(const json& t) {
    cpu_decoder::Dims d;
    d.layers = t.at("num_hidden_layers");
    d.dim = t.at("hidden_size");
    d.ffn = t.at("intermediate_size");
    d.heads = t.at("num_attention_heads");
    d.kv_heads = t.at("num_key_value_heads");
    d.head_dim = t.value("head_dim", d.dim / d.heads);
    d.eps = t.value("rms_norm_eps", 1e-6f);
    d.theta = t.contains("rope_parameters") ? t["rope_parameters"].value("rope_theta", 1e6) : t.value("rope_theta", 1e6);
    return d;
}

// Llama 3's angles (HeartMuLa's backbone: music_heartmula.cpp)
std::vector<float> llama3_inv(size_t head_dim, float base, float factor) {
    const float low = 8192.0F / 1.0F, high = 8192.0F / 4.0F, pi = 3.14159265358979323846F;
    std::vector<float> inv;
    for (size_t index = 0; index < head_dim; index += 2) {
        const float freq = std::pow(base, -static_cast<float>(index) / static_cast<float>(head_dim));
        const float wavelen = 2.0F * pi / freq;
        float scaled = freq;
        if (wavelen > low) {
            scaled = freq / factor;
        } else if (wavelen >= high) {
            const float smooth = (8192.0F / wavelen - 1.0F) / (4.0F - 1.0F);
            scaled = (1.0F - smooth) * freq / factor + smooth * freq;
        }
        const float ff = freq / scaled;
        inv.push_back(static_cast<float>(std::pow(static_cast<double>(base), -static_cast<double>(index) / static_cast<double>(head_dim))) / ff);
    }
    return inv;
}

// The language model of a GGUF as its engine loads it. --stack says whose:
//   qwen3asr   (default) Qwen3-ASR's text decoder (the original layout thinker.* or transformers' model.*)
//   higgsstt   Higgs Audio v3 STT's          moss       MOSS Transcribe Diarize's
//   yue2       YuE2's token stage            qwen3tts   Qwen3 TTS's talker (its codec head)
//   higgstts   Higgs Audio v3 TTS's body     heartmula  HeartMuLa's backbone (its first codebook's head)
//   voxtraltts Voxtral TTS's (semantic head) granite2b  Granite Speech 5.0 2B's (its factors, YaRN's angles)
//   voxcpm2    VoxCPM2's base stack          voxcpm2res its residual stack (neither has a head)
//   vibevoice  VibeVoice ASR's (Qwen2.5 7B: q, k and v with biases)
Lm load(int argc, char** argv, cpu_text::Pool& pool) {
    const std::string path = argv[0], stack = arg(argc, argv, "--stack", "qwen3asr");
    Lm m;
    m.g = std::make_unique<gguf::File>(path);
    const gguf::File& g = *m.g;
    const auto config = [&] {
        const std::vector<char> b = g.file("config.json");
        return json::parse(b.begin(), b.end());
    };
    const auto t0 = clk::now();
    cpu_decoder::Dims d;
    if (stack == "qwen3asr") {
        const json root = config();
        d = dims_of((root.contains("thinker_config") ? root["thinker_config"] : root)["text_config"]);
        const bool hf = g.has_tensor("model.language_model.norm.weight");
        const std::string p = hf ? "model.language_model." : "thinker.model.";
        m.w = cpu_decoder::load_qwen3(pool, g, d, p + "layers.", p + "norm.weight", p + "embed_tokens.weight",
                                      hf ? "lm_head.weight" : "thinker.lm_head.weight", true, true);
    } else if (stack == "higgsstt") {
        d = dims_of(config().at("text_config"));
        m.w = cpu_decoder::load_qwen3(pool, g, d, "layers.", "norm.weight", "embed_tokens.weight", "audio_decoder_proj.text_lm_head.weight", true, true);
    } else if (stack == "moss") {
        d = dims_of(config().at("text_config"));
        const std::string W = "weights/";
        m.w = cpu_decoder::load_qwen3(pool, g, d, W + "model.language_model.layers.", W + "model.language_model.norm.weight",
                                      W + "model.language_model.embed_tokens.weight", W + "lm_head.weight", true, true);
    } else if (stack == "yue2") {
        d.layers = 28, d.dim = 2048, d.ffn = 6144, d.heads = 16, d.kv_heads = 8, d.head_dim = 128, d.theta = 1000000.0, d.eps = 1e-6f;
        const std::string W = "model_weights/";
        m.w = cpu_decoder::load_qwen3(pool, g, d, W + "model.layers.", W + "model.norm.weight", W + "model.embed_tokens.weight", W + "lm_head.weight",
                                      true, true);
    } else if (stack == "qwen3tts") {
        d = dims_of(config().at("talker_config"));
        const std::string W = "model_weights/talker.";
        m.w = cpu_decoder::load_qwen3(pool, g, d, W + "model.layers.", W + "model.norm.weight", W + "model.codec_embedding.weight",
                                      W + "codec_head.weight", true, true);
    } else if (stack == "higgstts") {
        d = dims_of(config().at("text_config"));
        m.w = cpu_decoder::load_qwen3(pool, g, d, "body.layers.", "body.norm.weight", "tied.embedding.text_embedding.weight",
                                      "tied.embedding.modality_embeddings.0.embedding.weight", true, false);
    } else if (stack == "heartmula") {
        d.layers = 28, d.dim = 3072, d.ffn = 8192, d.heads = 24, d.kv_heads = 8, d.head_dim = 128, d.theta = 500000.0, d.eps = 1e-5f;
        d.rope_pairs = true;
        d.rope_inv = llama3_inv(d.head_dim, 500000.0F, 32.0F);
        const size_t D = d.dim;
        m.w.d = d;
        m.w.layers.resize(d.layers);
        const std::string W = "mula_weights/", p = W + "backbone.layers.";
        for (size_t l = 0; l < d.layers; ++l) {
            const std::string q = p + std::to_string(l) + ".";
            cpu_decoder::Layer& L = m.w.layers[l];
            L.in_norm = g.floats(q + "sa_norm.scale", D);
            L.post_norm = g.floats(q + "mlp_norm.scale", D);
            L.qkv = cpu_decoder::make_linear(pool, g, {{q + "attn.q_proj.weight", d.qd()}, {q + "attn.k_proj.weight", d.kvd()}, {q + "attn.v_proj.weight", d.kvd()}}, D, true);
            L.o = cpu_decoder::make_linear(pool, g, {{q + "attn.output_proj.weight", D}}, d.qd(), true);
            L.gate_up = cpu_decoder::make_linear(pool, g, {{q + "mlp.w1.weight", d.ffn}, {q + "mlp.w3.weight", d.ffn}}, D, true);
            L.down = cpu_decoder::make_linear(pool, g, {{q + "mlp.w2.weight", D}}, d.ffn, true);
        }
        m.w.norm = g.floats(W + "backbone.norm.scale", D);
        m.w.embed = cpu_decoder::Embedding(g, W + "text_embeddings.weight", D);
        m.w.d.vocab = m.w.embed.vocab;
        // the head's rows padded to a multiple of 16, as the engine's
        const size_t V = static_cast<size_t>(g.tensor(W + "codebook0_head.weight").shape[0]);
        std::vector<float> f = g.floats(W + "codebook0_head.weight", V * D);
        f.resize((V + 15) / 16 * 16 * D, 0.f);
        m.w.head = cpu_decoder::make_linear(pool, f, (V + 15) / 16 * 16, D);
    } else if (stack == "voxtraltts") {
        const std::vector<char> b = g.file("params.json");
        const json root = json::parse(b.begin(), b.end());
        d.layers = root.at("n_layers"), d.dim = root.at("dim"), d.ffn = root.at("hidden_dim"), d.heads = root.at("n_heads");
        d.kv_heads = root.at("n_kv_heads"), d.head_dim = root.at("head_dim");
        d.eps = root.value("norm_eps", 1e-5f);
        d.theta = root.value("rope_theta", 1e6);
        d.rope_pairs = true;
        const size_t D = d.dim;
        m.w.d = d;
        m.w.layers.resize(d.layers);
        for (size_t l = 0; l < d.layers; ++l) {
            const std::string q = "layers." + std::to_string(l) + ".";
            cpu_decoder::Layer& L = m.w.layers[l];
            L.in_norm = g.floats(q + "attention_norm.weight", D);
            L.post_norm = g.floats(q + "ffn_norm.weight", D);
            L.qkv = cpu_decoder::make_linear(pool, g, {{q + "attention.wq.weight", d.qd()}, {q + "attention.wk.weight", d.kvd()}, {q + "attention.wv.weight", d.kvd()}}, D, true);
            L.o = cpu_decoder::make_linear(pool, g, {{q + "attention.wo.weight", D}}, d.qd(), true);
            L.gate_up = cpu_decoder::make_linear(pool, g, {{q + "feed_forward.w1.weight", d.ffn}, {q + "feed_forward.w3.weight", d.ffn}}, D, true);
            L.down = cpu_decoder::make_linear(pool, g, {{q + "feed_forward.w2.weight", D}}, d.ffn, true);
        }
        m.w.norm = g.floats("norm.weight", D);
        m.w.embed = cpu_decoder::Embedding(g, "mm_audio_embeddings.tok_embeddings.weight", D);
        m.w.d.vocab = m.w.embed.vocab;
        const std::string h = "acoustic_transformer.semantic_codebook_output.weight";
        m.w.head = cpu_decoder::make_linear(pool, g, {{h, static_cast<size_t>(g.tensor(h).shape.at(0))}}, D, true);
    } else if (stack == "granite2b") {
        // asr_granite2b.cpp: Granite 4.0's attention and residual factors, YaRN's angles and its factor of cos and sin
        const json t = config().at("text_config");
        d.layers = t.at("num_hidden_layers"), d.dim = t.at("hidden_size"), d.ffn = t.at("intermediate_size"), d.heads = t.at("num_attention_heads");
        d.kv_heads = t.at("num_key_value_heads");
        d.head_dim = d.dim / d.heads;
        d.eps = t.value("rms_norm_eps", 1e-5f);
        d.theta = t.value("rope_theta", 10000.0);
        d.attn_scale = t.value("attention_multiplier", 0.f);
        d.residual = t.value("residual_multiplier", 1.f);
        if (t.contains("rope_scaling") && t.at("rope_scaling").is_object()) {
            const json& rs = t.at("rope_scaling");
            const double factor = rs.at("factor").get<double>(), orig = rs.value("original_max_position_embeddings", 4096.0);
            const double beta_fast = rs.value("beta_fast", 32.0), beta_slow = rs.value("beta_slow", 1.0), pi = 3.14159265358979323846;
            const double n = static_cast<double>(d.head_dim);
            const auto corr = [&](double rot) { return n * std::log(orig / (rot * 2.0 * pi)) / (2.0 * std::log(d.theta)); };
            const float lo = static_cast<float>(std::max(0.0, std::floor(corr(beta_fast))));
            const float hi = static_cast<float>(std::min(n - 1.0, std::ceil(corr(beta_slow))));
            const float freq_scale = static_cast<float>(1.0 / factor);
            d.rope_inv.resize(d.head_dim / 2);
            for (size_t i = 0; i < d.rope_inv.size(); ++i) {
                const float inv = static_cast<float>(std::pow(d.theta, -2.0 * static_cast<double>(i) / n));
                const float y = (static_cast<float>(i) - lo) / std::max(0.001f, hi - lo);
                const float ramp = 1.f - std::min(1.f, std::max(0.f, y));
                d.rope_inv[i] = inv * (freq_scale * (1.f - ramp) + ramp);
            }
            d.rope_mscale = rs.contains("attention_factor") && rs.at("attention_factor").is_number() ? rs.at("attention_factor").get<float>()
                                                                                                     : 1.f + 0.1f * std::log(static_cast<float>(factor));
        }
        const std::string lp = "language_model.model.";
        m.w = cpu_decoder::load_qwen3(pool, g, d, lp + "layers.", lp + "norm.weight", lp + "embed_tokens.weight", "language_model.lm_head.weight", true, true);
    } else if (stack == "voxcpm2" || stack == "voxcpm2res") {
        // speech_voxcpm2.cpp: the base stack (LongRoPE's short factors) or the residual one (8 layers, no rotation), 2 K/V
        // heads; neither has a head, and the residual's rows here are rows of the base's table
        const json c = config();
        const json& l = c.at("lm_config");
        const std::vector<double> factors = l.at("rope_scaling").at("short_factor").get<std::vector<double>>();
        const size_t hd = l.value("kv_channels", size_t{128});
        const float theta_scale = std::pow(static_cast<float>(l.value("rope_theta", 10000.0)), -2.0f / static_cast<float>(hd));
        d.layers = l.at("num_hidden_layers"), d.dim = l.at("hidden_size"), d.ffn = l.at("intermediate_size"), d.heads = l.at("num_attention_heads");
        d.kv_heads = l.at("num_key_value_heads");
        d.head_dim = hd;
        d.eps = l.value("rms_norm_eps", 1e-5f);
        d.rope_inv.resize(hd / 2);
        float th = 1.f;
        for (size_t i = 0; i < hd / 2; ++i) {
            d.rope_inv[i] = th / static_cast<float>(factors.at(i));
            th *= theta_scale;
        }
        const bool res = stack == "voxcpm2res";
        if (res) {
            d.layers = c.value("residual_lm_num_layers", size_t{8});
            d.rope_inv.assign(hd / 2, 0.f);
        }
        const size_t D = d.dim;
        m.w.d = d;
        m.w.layers.resize(d.layers);
        const std::string p = res ? "weights/residual_lm." : "weights/base_lm.";
        for (size_t i = 0; i < d.layers; ++i) {
            const std::string q = p + "layers." + std::to_string(i) + ".";
            cpu_decoder::Layer& L = m.w.layers[i];
            L.in_norm = g.floats(q + "input_layernorm.weight", D);
            L.post_norm = g.floats(q + "post_attention_layernorm.weight", D);
            L.qkv = cpu_decoder::make_linear(pool, g, {{q + "self_attn.q_proj.weight", d.qd()}, {q + "self_attn.k_proj.weight", d.kvd()}, {q + "self_attn.v_proj.weight", d.kvd()}}, D, true);
            L.o = cpu_decoder::make_linear(pool, g, {{q + "self_attn.o_proj.weight", D}}, d.qd(), true);
            L.gate_up = cpu_decoder::make_linear(pool, g, {{q + "mlp.gate_proj.weight", d.ffn}, {q + "mlp.up_proj.weight", d.ffn}}, D, true);
            L.down = cpu_decoder::make_linear(pool, g, {{q + "mlp.down_proj.weight", D}}, d.ffn, true);
        }
        m.w.norm = g.floats(p + "norm.weight", D);
        m.w.embed = cpu_decoder::Embedding(g, "weights/base_lm.embed_tokens.weight", D);
        m.w.d.vocab = m.w.embed.vocab;
    } else if (stack == "vibevoice") {
        // asr_vibevoice.cpp: Qwen2.5 7B, whose q, k and v have biases
        d = dims_of(config().at("decoder_config"));
        const std::string lp = "model.language_model.";
        m.w = cpu_decoder::load_qwen2(pool, g, d, lp + "layers.", lp + "norm.weight", lp + "embed_tokens.weight", true);
        m.w.head = cpu_decoder::make_linear(pool, g, {{"lm_head.weight", m.w.d.vocab}}, d.dim, true);
    } else {
        throw std::runtime_error("no stack " + stack);
    }
    std::printf("model (%s): %zu layers at %zu, ffn %zu, %zu / %zu heads of %zu, vocab %zu, head %zu rows, theta %.0f, eps %g%s; %.2f GB, head %s, loaded in %.0f ms\n",
                stack.c_str(), d.layers, d.dim, d.ffn, d.heads, d.kv_heads, d.head_dim, m.w.d.vocab, m.w.head.out, d.theta, d.eps,
                d.rope_pairs ? ", rotation over pairs" : "", m.w.bytes() / 1e9, m.w.head.is_q8 ? "Q8" : "bf16", ms_since(t0));
    return m;
}

// ---------------------------------------------------------------------------------------------------- FastFlowLM's package

// A file mapped for reading
struct Mapped {
    const uint8_t* data = nullptr;
    size_t size = 0;
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    explicit Mapped(const std::string& path) {
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
        LARGE_INTEGER n;
        GetFileSizeEx(file, &n);
        size = static_cast<size_t>(n.QuadPart);
        map = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        data = map ? static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0)) : nullptr;
        if (!data) throw std::runtime_error("cannot map " + path);
    }
    ~Mapped() {
        if (data) UnmapViewOfFile(data);
        if (map) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
    Mapped(const Mapped&) = delete;
};

// A .q4nx file: safetensors' container (a JSON header of names, types, shapes and offsets, then the data)
struct Q4nx {
    struct Tensor {
        std::string dtype;
        std::vector<size_t> shape;
        const uint8_t* data = nullptr;
        size_t bytes = 0;
    };
    Mapped file;
    std::map<std::string, Tensor> tensors;
    explicit Q4nx(const std::string& path) : file(path) {
        uint64_t n = 0;
        std::memcpy(&n, file.data, 8);
        const json header = json::parse(file.data + 8, file.data + 8 + n);
        for (const auto& [name, t] : header.items()) {
            if (name == "__metadata__") continue;
            Tensor x;
            x.dtype = t.at("dtype").get<std::string>();
            x.shape = t.at("shape").get<std::vector<size_t>>();
            const size_t a = t.at("data_offsets")[0], b = t.at("data_offsets")[1];
            x.data = file.data + 8 + n + a;
            x.bytes = b - a;
            tensors[name] = x;
        }
    }
    const Tensor& tensor(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("the package has no " + name);
        return it->second;
    }
};

// FastFlowLM's weights as they are: blocks [bands][column blocks][block bytes], 4-bit ones in npu_q41.q4nx, 8-bit ones
// and the norms in model.q4nx
class Q4nxSource final : public npu_lm::Source {
public:
    explicit Q4nxSource(const std::string& dir) : q8_(dir + "\\model.q4nx"), q4_(dir + "\\npu_q41.q4nx") {}

    void block(size_t layer, Matrix m, Format format, size_t R, size_t C, uint8_t* dst) const override {
        static const char* const names[] = {"self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
                                            "mlp.up_proj",      "mlp.gate_proj",    "mlp.down_proj"};
        const std::string name = m == npu_lm::kHead ? "lm_head.weight" : "model.layers." + std::to_string(layer) + "." + names[m] + ".weight";
        const Q4nx::Tensor& t = (format == Format::q4_1 ? q4_ : q8_).tensor(name);
        const size_t bb = npu_lm::block_bytes(format);
        if (t.shape.size() != 3 || t.shape[2] != bb || C >= t.shape[1]) throw std::runtime_error(name + " is not blocks of this format");
        if (R >= t.shape[0]) {
            std::memset(dst, 0, bb);
            return;
        }
        std::memcpy(dst, t.data + (R * t.shape[1] + C) * bb, bb);
    }

    void norm(size_t layer, Norm n, uint16_t* dst) const override {
        static const char* const names[] = {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"};
        const std::string name = n == kFinal ? "model.norm.weight" : "model.layers." + std::to_string(layer) + "." + names[n] + ".weight";
        const Q4nx::Tensor& t = q8_.tensor(name);
        if (t.dtype != "BF16") throw std::runtime_error(name + " is not bf16");
        std::memcpy(dst, t.data, t.bytes);
    }

    const Q4nx& q8() const { return q8_; }

private:
    Q4nx q8_, q4_;
};

// A source whose output projection passes the attention's result through and whose MLP adds nothing: the row out minus
// the row in is then what the attention mixed of the values, head by head
class PickSource final : public npu_lm::Source {
public:
    explicit PickSource(const npu_lm::Source& real) : real_(real) {}

    void block(size_t layer, Matrix m, Format format, size_t R, size_t C, uint8_t* dst) const override {
        if (m != npu_lm::kO && m != npu_lm::kDown) {
            real_.block(layer, m, format, R, C, dst);
            return;
        }
        std::memset(dst, 0, npu_lm::block_bytes(format));
        if (m == npu_lm::kDown) return;
        uint16_t* scales = reinterpret_cast<uint16_t*>(dst);
        for (size_t r = 0; r < 32; ++r) {
            const size_t out = 32 * R + r;
            if (out / 256 != C) continue;
            const size_t c = out % 256, n = c * 32 + r;
            if (format == Format::q8_0) {
                scales[c / 32 * 32 + r] = cpu_text::to_bf16(1.f / 64);
                reinterpret_cast<int8_t*>(dst + 512)[n] = 64;
            } else {
                scales[c / 32 * 32 + r] = cpu_text::to_bf16(1.f);
                dst[1024 + n / 2] |= static_cast<uint8_t>(n % 2 == 0 ? 1 : 16);
            }
        }
    }

    void norm(size_t layer, Norm n, uint16_t* dst) const override { real_.norm(layer, n, dst); }

private:
    const npu_lm::Source& real_;
};

// ---------------------------------------------------------------------------------------------------- the program

struct Setup {
    npu_lm::Program program;
    npu_lm::Shape shape;
    std::unique_ptr<npu_lm::Source> source;
    bool q4nx = false;
};

Setup setup(int argc, char** argv, const cpu_decoder::Decoder& dec) {
    Setup s;
    const cpu_decoder::Dims& d = dec.weights().d;
    npu_lm::Program& p = s.program;
    const std::string xclbin = arg(argc, argv, "--xclbin");
    if (xclbin.empty()) throw std::runtime_error("no --xclbin");
    p.name = xclbin.substr(xclbin.find_last_of("\\/") + 1);
    p.xclbin = read_file(xclbin);
    p.dim = d.dim, p.heads = d.heads, p.head_dim = d.head_dim, p.ffn = d.ffn;
    p.kv_heads = std::stoul(arg(argc, argv, "--kv-heads", std::to_string(d.kv_heads).c_str()));
    p.vocab = std::stoul(arg(argc, argv, "--vocab", std::to_string(d.vocab).c_str()));
    p.qk_norm = !dec.weights().layers.empty() && !dec.weights().layers[0].q_norm.empty();
    p.qkv_bias = !dec.weights().layers.empty() && !dec.weights().layers[0].qkv.bias.empty();
    p.eps = d.eps;
    const std::vector<size_t> rtp = list(arg(argc, argv, "--rtp", "53248,49664,9216,33792"));
    p.rtp_rms = static_cast<uint32_t>(rtp.at(0)), p.rtp_proj = static_cast<uint32_t>(rtp.at(1));
    p.rtp_qk = static_cast<uint32_t>(rtp.at(2)), p.rtp_kv = static_cast<uint32_t>(rtp.at(3));
    if (flag(argc, argv, "--mix")) {
        p.unit = 10240;
        for (Matrix m : {npu_lm::kK, npu_lm::kQ, npu_lm::kO, npu_lm::kUp, npu_lm::kGate, npu_lm::kHead}) p.format[m] = Format::q4_1;
    }
    s.shape = npu_lm::shape_of(dec, p);
    const std::string dir = arg(argc, argv, "--q4nx");
    s.q4nx = !dir.empty();
    if (s.q4nx) s.source = std::make_unique<Q4nxSource>(dir);
    else s.source = npu_lm::weights_source(dec.weights(), s.shape);
    std::printf("program %s (%zu bytes): %s%s, rtp %u %u %u %u; weights from %s\n", p.name.c_str(), p.xclbin.size(),
                p.unit ? "mixed 4 / 8 bit" : "8 bit", p.qkv_bias ? ", q / k / v biases" : "", p.rtp_rms, p.rtp_proj, p.rtp_qk, p.rtp_kv,
                s.q4nx ? dir.c_str() : "the GGUF");
    return s;
}

// ---------------------------------------------------------------------------------------------------- the reference

float dot(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    float t[8];
    _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    double s = 0;
    for (float v : t) s += v;
    for (; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

// A matrix [out][in] in fp32 from a source's blocks, as the program reads them
std::vector<float> dequant(cpu_text::Pool& pool, const npu_lm::Source& s, size_t layer, Matrix m, Format f, size_t out, size_t in) {
    std::vector<float> w(out * in);
    const size_t bb = npu_lm::block_bytes(f);
    pool.run((out + 31) / 32, [&](size_t R) {
        std::vector<uint8_t> blk(bb);
        for (size_t C = 0; C < in / 256; ++C) {
            s.block(layer, m, f, R, C, blk.data());
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(blk.data());
            for (size_t r = 0; r < 32 && 32 * R + r < out; ++r) {
                float* row = w.data() + (32 * R + r) * in + 256 * C;
                if (f == Format::q8_0) {
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk.data() + 512);
                    for (size_t c = 0; c < 256; ++c) row[c] = cpu_text::bf16_to_f32(scales[c / 32 * 32 + r]) * static_cast<float>(qs[c * 32 + r]);
                } else {
                    const uint16_t* mins = scales + 256;
                    const uint8_t* qs = blk.data() + 1024;
                    for (size_t c = 0; c < 256; ++c) {
                        const size_t n = c * 32 + r;
                        const int q = n % 2 == 0 ? qs[n / 2] & 15 : qs[n / 2] >> 4;
                        row[c] = cpu_text::bf16_to_f32(scales[c / 32 * 32 + r]) * static_cast<float>(q) + cpu_text::bf16_to_f32(mins[c / 32 * 32 + r]);
                    }
                }
            }
        }
    });
    return w;
}

std::vector<float> norm_of(const npu_lm::Source& s, size_t layer, npu_lm::Source::Norm n, size_t size) {
    std::vector<uint16_t> b(size);
    s.norm(layer, n, b.data());
    std::vector<float> f(size);
    for (size_t i = 0; i < size; ++i) f[i] = cpu_text::bf16_to_f32(b[i]);
    return f;
}

void rms(const float* x, const float* w, float eps, float* y, size_t n) {
    double ss = 0;
    for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

// The model in fp32 over R rows, layer by layer: the hidden rows before every layer and after the last, the keys
// (after their norm and rotation) and values of every layer, and the logits of every row. Kb: with biases the k bias
// of every layer [layers][DK], which the keys in the NPU's memory are without.
struct Ref {
    size_t R = 0, D = 0, layers = 0, DK = 0, vocab = 0;
    std::vector<float> H, K, V, logits, Kb;
    const float* h(size_t l, size_t r) const { return H.data() + (l * R + r) * D; }
    const float* k(size_t l, size_t r) const { return K.data() + (l * R + r) * DK; }
    const float* v(size_t l, size_t r) const { return V.data() + (l * R + r) * DK; }
};

Ref reference(cpu_text::Pool& pool, const npu_lm::Program& p, const npu_lm::Shape& s, const npu_lm::Source& src, const float* x0, size_t R,
              bool with_logits) {
    const auto t0 = clk::now();
    const size_t D = s.dim, hd = s.head_dim, H = s.heads, KV = s.kv_heads, DQ = H * hd, DK = KV * hd, I = s.ffn, half = hd / 2;
    Ref ref;
    ref.R = R, ref.D = D, ref.layers = s.layers, ref.DK = DK, ref.vocab = s.vocab;
    ref.H.resize((s.layers + 1) * R * D);
    ref.K.resize(s.layers * R * DK);
    ref.V.resize(s.layers * R * DK);
    if (s.qkv_bias) ref.Kb.resize(s.layers * DK);
    std::memcpy(ref.H.data(), x0, R * D * 4);
    std::vector<float> q(R * DQ);
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    for (size_t l = 0; l < s.layers; ++l) {
        const std::vector<float> Wk = dequant(pool, src, l, npu_lm::kK, p.format[npu_lm::kK], DK, D);
        const std::vector<float> Wv = dequant(pool, src, l, npu_lm::kV, p.format[npu_lm::kV], DK, D);
        const std::vector<float> Wq = dequant(pool, src, l, npu_lm::kQ, p.format[npu_lm::kQ], DQ, D);
        const std::vector<float> Wo = dequant(pool, src, l, npu_lm::kO, p.format[npu_lm::kO], D, DQ);
        const std::vector<float> Wu = dequant(pool, src, l, npu_lm::kUp, p.format[npu_lm::kUp], I, D);
        const std::vector<float> Wg = dequant(pool, src, l, npu_lm::kGate, p.format[npu_lm::kGate], I, D);
        const std::vector<float> Wd = dequant(pool, src, l, npu_lm::kDown, p.format[npu_lm::kDown], D, I);
        const std::vector<float> in_norm = norm_of(src, l, npu_lm::Source::kIn, D), post_norm = norm_of(src, l, npu_lm::Source::kPost, D);
        std::vector<float> q_norm, k_norm;
        if (s.qk_norm) q_norm = norm_of(src, l, npu_lm::Source::kQNorm, hd), k_norm = norm_of(src, l, npu_lm::Source::kKNorm, hd);
        // the biases of q, k and v (zeros without)
        std::vector<float> bq(DQ, 0.f), bk(DK, 0.f), bv(DK, 0.f);
        if (s.qkv_bias) {
            if (!src.bias(l, npu_lm::kQ, bq.data()) || !src.bias(l, npu_lm::kK, bk.data()) || !src.bias(l, npu_lm::kV, bv.data()))
                throw std::runtime_error("the weights have no biases");
            std::copy(bk.begin(), bk.end(), ref.Kb.begin() + static_cast<std::ptrdiff_t>(l * DK));
        }
        float* Kl = ref.K.data() + l * R * DK;
        float* Vl = ref.V.data() + l * R * DK;
        // q, k and v of every row
        pool.run(R, [&](size_t r) {
            std::vector<float> xn(D);
            rms(ref.h(l, r), in_norm.data(), s.eps, xn.data(), D);
            float* qr = q.data() + r * DQ;
            float* kr = Kl + r * DK;
            float* vr = Vl + r * DK;
            for (size_t o = 0; o < DQ; ++o) qr[o] = dot(Wq.data() + o * D, xn.data(), D) + bq[o];
            for (size_t o = 0; o < DK; ++o) kr[o] = dot(Wk.data() + o * D, xn.data(), D) + bk[o], vr[o] = dot(Wv.data() + o * D, xn.data(), D) + bv[o];
            float cs[128], sn[128];
            for (size_t i = 0; i < half; ++i) {
                const float a = static_cast<float>(r) * s.rope_inv[i];
                cs[i] = static_cast<float>(std::cos(static_cast<double>(a))) * s.rope_mscale;
                sn[i] = static_cast<float>(std::sin(static_cast<double>(a))) * s.rope_mscale;
            }
            for (size_t h = 0; h < H + KV; ++h) {
                float* v = h < H ? qr + h * hd : kr + (h - H) * hd;
                if (s.qk_norm) rms(v, h < H ? q_norm.data() : k_norm.data(), 1e-6f, v, hd);   // the kernel's constant (rope.cc)
                for (size_t i = 0; i < half; ++i) {
                    const float a = v[i], b = v[i + half];
                    v[i] = a * cs[i] - b * sn[i];
                    v[i + half] = b * cs[i] + a * sn[i];
                }
            }
        });
        // the attention, the output projection and the MLP
        pool.run(R, [&](size_t r) {
            std::vector<float> o(DQ, 0.f), xn(D), g(I), u(I);
            std::vector<double> pr(r + 1);
            const size_t G = H / KV;
            for (size_t h = 0; h < H; ++h) {
                const size_t kv = h / G;
                const float* qh = q.data() + r * DQ + h * hd;
                double mx = -1e300;
                for (size_t j = 0; j <= r; ++j) {
                    pr[j] = static_cast<double>(dot(qh, Kl + j * DK + kv * hd, hd)) * scale;
                    mx = std::max(mx, pr[j]);
                }
                double z = 0;
                for (size_t j = 0; j <= r; ++j) z += (pr[j] = std::exp(pr[j] - mx));
                float* oh = o.data() + h * hd;
                for (size_t j = 0; j <= r; ++j) {
                    const float w = static_cast<float>(pr[j] / z);
                    const float* vj = Vl + j * DK + kv * hd;
                    for (size_t e = 0; e < hd; ++e) oh[e] += w * vj[e];
                }
            }
            float* y = ref.H.data() + ((l + 1) * R + r) * D;
            const float* x = ref.h(l, r);
            for (size_t n = 0; n < D; ++n) y[n] = x[n] + dot(Wo.data() + n * DQ, o.data(), DQ);
            rms(y, post_norm.data(), s.eps, xn.data(), D);
            for (size_t n = 0; n < I; ++n) {
                const float gate = dot(Wg.data() + n * D, xn.data(), D), up = dot(Wu.data() + n * D, xn.data(), D);
                g[n] = gate / (1.f + std::exp(-gate)) * up;
            }
            for (size_t n = 0; n < D; ++n) y[n] += dot(Wd.data() + n * I, g.data(), I);
        });
    }
    if (with_logits) {
        const std::vector<float> Wh = dequant(pool, src, 0, npu_lm::kHead, p.format[npu_lm::kHead], s.vocab, D);
        const std::vector<float> fin = norm_of(src, 0, npu_lm::Source::kFinal, D);
        ref.logits.resize(R * s.vocab);
        std::vector<float> xn(R * D);
        for (size_t r = 0; r < R; ++r) rms(ref.h(s.layers, r), fin.data(), s.eps, xn.data() + r * D, D);
        pool.run(s.vocab, [&](size_t o) {
            for (size_t r = 0; r < R; ++r) ref.logits[r * s.vocab + o] = dot(Wh.data() + o * D, xn.data() + r * D, D);
        });
    }
    std::printf("reference: %zu rows through %zu layers%s in %.1f s\n", R, s.layers, with_logits ? " and the head" : "", ms_since(t0) / 1000);
    return ref;
}

// a against the reference b: the relative L2 error, the cosine, the largest difference
struct Cmp {
    double rel = 0, cos = 0, max = 0;
};
Cmp compare(const float* a, const float* b, size_t n) {
    double d2 = 0, a2 = 0, b2 = 0, ab = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        d2 += d * d, a2 += static_cast<double>(a[i]) * a[i], b2 += static_cast<double>(b[i]) * b[i], ab += static_cast<double>(a[i]) * b[i];
        mx = std::max(mx, std::fabs(d));
    }
    return {std::sqrt(d2 / std::max(b2, 1e-300)), ab / std::max(std::sqrt(a2 * b2), 1e-300), mx};
}
std::vector<float> floats(const uint16_t* b, size_t n) {
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = cpu_text::bf16_to_f32(b[i]);
    return f;
}
size_t argmax(const float* v, size_t n) { return static_cast<size_t>(std::max_element(v, v + n) - v); }

// The reference's keys and values as a host cache's arrays ([heads][cap][head_dim] bf16): the host's heads (the first
// of a head's copies in the program) and the host's order of a key's elements (the program's halves are the host's
// adjacent pairs where the model rotates pairs), which Model::load turns back into the program's
void host_rows(const Ref& ref, const npu_lm::Shape& s, std::vector<cpu_text::avector<uint16_t>>& k, std::vector<cpu_text::avector<uint16_t>>& v) {
    const size_t rep = s.kv_repeat, KV = s.kv_heads / rep, hd = s.head_dim, R = ref.R, hh = hd / 2;
    k.assign(s.layers, cpu_text::avector<uint16_t>(KV * R * hd));
    v.assign(s.layers, cpu_text::avector<uint16_t>(KV * R * hd));
    for (size_t l = 0; l < s.layers; ++l)
        for (size_t r = 0; r < R; ++r)
            for (size_t h = 0; h < KV; ++h)
                for (size_t e = 0; e < hd; ++e) {
                    const size_t from = s.rope_pairs ? (e % 2 == 0 ? e / 2 : hh + e / 2) : e;
                    k[l][(h * R + r) * hd + e] = cpu_text::to_bf16(ref.k(l, r)[h * rep * hd + from]);
                    v[l][(h * R + r) * hd + e] = cpu_text::to_bf16(ref.v(l, r)[h * rep * hd + e]);
                }
}

std::vector<float> embeddings(const cpu_decoder::Decoder& dec, const std::vector<int32_t>& ids, size_t R) {
    std::vector<float> x(R * dec.weights().d.dim);
    dec.embed(ids.data(), R, x.data());
    return x;
}

size_t threads() { return std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency())); }

// ---------------------------------------------------------------------------------------------------- the checks

int blocks(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    npu_lm::Program p;
    p.kv_heads = m.w.d.kv_heads;
    const npu_lm::Shape shape = npu_lm::shape_of(dec, p);
    const std::unique_ptr<npu_lm::Source> ours = npu_lm::weights_source(m.w, shape);
    const Q4nxSource theirs(argv[1]);
    const cpu_decoder::Dims& d = m.w.d;
    std::vector<uint8_t> a(8704), b(8704);
    for (size_t l : {size_t(0), size_t(13), d.layers - 1})
        for (Matrix x : {npu_lm::kV, npu_lm::kDown}) {
            const size_t out = x == npu_lm::kV ? d.kvd() : d.dim, in = x == npu_lm::kV ? d.dim : d.ffn;
            size_t same_q = 0, all_q = 0, same_s = 0, all_s = 0, near_s = 0;
            double worst = 0;
            for (size_t R = 0; R < out / 32; ++R)
                for (size_t C = 0; C < in / 256; ++C) {
                    ours->block(l, x, Format::q8_0, R, C, a.data());
                    theirs.block(l, x, Format::q8_0, R, C, b.data());
                    for (size_t i = 512; i < 8704; ++i) same_q += a[i] == b[i], ++all_q;
                    for (size_t i = 0; i < 256; ++i) {
                        uint16_t sa, sb;
                        std::memcpy(&sa, a.data() + 2 * i, 2);
                        std::memcpy(&sb, b.data() + 2 * i, 2);
                        same_s += sa == sb, ++all_s;
                        near_s += std::abs(static_cast<int>(sa) - static_cast<int>(sb)) <= 1;
                        const double fa = cpu_text::bf16_to_f32(sa), fb = cpu_text::bf16_to_f32(sb);
                        if (fb != 0) worst = std::max(worst, std::fabs(fa - fb) / std::fabs(fb));
                    }
                }
            std::printf("layer %2zu %s: values %zu of %zu the same (%.4f %%), scales %zu of %zu the same, %zu within one step, largest relative difference %.3g\n",
                        l, x == npu_lm::kV ? "v   " : "down", same_q, all_q, 100.0 * same_q / all_q, same_s, all_s, near_s, worst);
        }
    return 0;
}

int layer(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, false);
    auto t0 = clk::now();
    npu_lm::Model model(s.program, s.shape, *s.source, nullptr, pool, false);
    std::printf("model on the NPU in %.1f s, %.2f GB\n", ms_since(t0) / 1000, model.bytes() / 1e9);
    std::fflush(stdout);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim, DK = ref.DK;
    std::vector<uint16_t> xb(D), yb(D), kb(DK), vb(DK);
    std::vector<float> kref(DK);
    double worst = 0;
    for (size_t l : list(arg(argc, argv, "--layers", "0,1,13,27"))) {
        if (l < s.shape.layers && s.shape.qkv_bias) {
            // how large the k bias is beside the keys that the NPU holds (the keys without it)
            double b2 = 0, bmax = 0, k2 = 0, kmax = 0, h2 = 0;
            for (size_t i = 0; i < DK; ++i) b2 += static_cast<double>(ref.Kb[l * DK + i]) * ref.Kb[l * DK + i], bmax = std::max(bmax, std::fabs(static_cast<double>(ref.Kb[l * DK + i])));
            for (size_t r = 0; r < R; ++r)
                for (size_t i = 0; i < DK; ++i) {
                    const double k = static_cast<double>(ref.k(l, r)[i]) - ref.Kb[l * DK + i];
                    k2 += k * k, kmax = std::max(kmax, std::fabs(k)), h2 += static_cast<double>(ref.k(l, r)[i]) * ref.k(l, r)[i];
                }
            std::printf("layer %2zu: k bias rms %.3f, largest %.2f; keys without it rms %.3f, largest %.2f; keys with it rms %.3f\n", l, std::sqrt(b2 / DK), bmax,
                        std::sqrt(k2 / (R * DK)), kmax, std::sqrt(h2 / (R * DK)));
        }
        for (size_t P : list(arg(argc, argv, "--at", "0,1,2,15,16,17,31,32,45"))) {
            if (l >= s.shape.layers || P >= R) continue;
            model.truncate(*cache, 0);
            model.load(*cache, hk, hv, R, 0, P);
            for (size_t i = 0; i < D; ++i) xb[i] = cpu_text::to_bf16(ref.h(l, P)[i]);
            std::printf("layer %2zu row %2zu: ", l, P);
            std::fflush(stdout);
            t0 = clk::now();
            model.run_layers(*cache, xb.data(), yb.data(), l, 1);
            const double took = ms_since(t0);
            model.read_row(*cache, l, P, kb.data(), vb.data());
            const Cmp y = compare(floats(yb.data(), D).data(), ref.h(l + 1, P), D);
            // the NPU's keys are without the k bias
            for (size_t i = 0; i < DK; ++i) kref[i] = ref.k(l, P)[i] - (s.shape.qkv_bias ? ref.Kb[l * DK + i] : 0.f);
            const Cmp k = compare(floats(kb.data(), DK).data(), kref.data(), DK);
            const Cmp v = compare(floats(vb.data(), DK).data(), ref.v(l, P), DK);
            // what the layer adds to the row, apart from the row it passes on
            std::vector<float> dy(D), dr(D);
            for (size_t i = 0; i < D; ++i) dy[i] = cpu_text::bf16_to_f32(yb[i]) - cpu_text::bf16_to_f32(xb[i]), dr[i] = ref.h(l + 1, P)[i] - ref.h(l, P)[i];
            const Cmp u = compare(dy.data(), dr.data(), D);
            std::printf("y rel %.5f cos %.6f max %.4f | update rel %.4f cos %.5f | k rel %.5f cos %.6f | v rel %.5f cos %.6f | %.1f ms\n", y.rel, y.cos,
                        y.max, u.rel, u.cos, k.rel, k.cos, v.rel, v.cos, took);
            worst = std::max({worst, y.rel, k.rel, v.rel});
        }
    }
    std::printf("largest relative error %.5f\n", worst);
    return 0;
}

int stack(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, true);
    auto t0 = clk::now();
    npu_lm::Model model(s.program, s.shape, *s.source, nullptr, pool, true);
    std::printf("model on the NPU in %.1f s, %.2f GB\n", ms_since(t0) / 1000, model.bytes() / 1e9);
    std::fflush(stdout);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim, V = s.shape.vocab;
    std::vector<float> logits(V), xo(D);
    for (size_t P : list(arg(argc, argv, "--at", "0,1,17,40"))) {
        if (P >= R) continue;
        model.truncate(*cache, 0);
        model.load(*cache, hk, hv, R, 0, P);
        std::printf("row %2zu: ", P);
        std::fflush(stdout);
        t0 = clk::now();
        model.step(*cache, ref.h(0, P), logits.data(), xo.data());
        const double took = ms_since(t0);
        const Cmp h = compare(xo.data(), ref.h(s.shape.layers, P), D);
        const float* rl = ref.logits.data() + P * V;
        const Cmp lg = compare(logits.data(), rl, V);
        const size_t a = argmax(logits.data(), V), b = argmax(rl, V);
        std::printf("last hidden rel %.5f cos %.6f | logits rel %.5f cos %.6f max %.3f | top %zu, reference %zu%s | %.1f ms\n", h.rel, h.cos, lg.rel,
                    lg.cos, lg.max, a, b, a == b ? "" : "  DIFFERENT", took);
    }
    return 0;
}

// One layer's weights in fp32
struct LayerW {
    std::vector<float> Wk, Wv, Wq, Wo, Wu, Wg, Wd, in_norm, post_norm, q_norm, k_norm;
};

LayerW layer_weights(cpu_text::Pool& pool, const npu_lm::Program& p, const npu_lm::Shape& s, const npu_lm::Source& src, size_t l) {
    if (s.qkv_bias) throw std::runtime_error("this check does not know q / k / v biases");
    const size_t D = s.dim, hd = s.head_dim, DQ = s.heads * hd, DK = s.kv_heads * hd, I = s.ffn;
    LayerW w;
    w.Wk = dequant(pool, src, l, npu_lm::kK, p.format[npu_lm::kK], DK, D);
    w.Wv = dequant(pool, src, l, npu_lm::kV, p.format[npu_lm::kV], DK, D);
    w.Wq = dequant(pool, src, l, npu_lm::kQ, p.format[npu_lm::kQ], DQ, D);
    w.Wo = dequant(pool, src, l, npu_lm::kO, p.format[npu_lm::kO], D, DQ);
    w.Wu = dequant(pool, src, l, npu_lm::kUp, p.format[npu_lm::kUp], I, D);
    w.Wg = dequant(pool, src, l, npu_lm::kGate, p.format[npu_lm::kGate], I, D);
    w.Wd = dequant(pool, src, l, npu_lm::kDown, p.format[npu_lm::kDown], D, I);
    w.in_norm = norm_of(src, l, npu_lm::Source::kIn, D);
    w.post_norm = norm_of(src, l, npu_lm::Source::kPost, D);
    if (s.qk_norm) w.q_norm = norm_of(src, l, npu_lm::Source::kQNorm, hd), w.k_norm = norm_of(src, l, npu_lm::Source::kKNorm, hd);
    return w;
}

// What a layer might do other than what it should: the questions of the probe
struct Variant {
    const char* name;
    double scale = 1;                             // times the attention's scale
    bool no_self = false;                         // the row itself is not among the keys
    size_t extra = 0;                             // rows of zero keys and values after the row take part (SIZE_MAX: to the chunk's end)
    double q_noise = 0, x_noise = 0;              // relative noise on the row's query, on the row after the first norm
    bool bf16 = false;                            // the row's query, key, value and the attention's output rounded to bf16
    bool bf16_scores = false;                     // the scores rounded to bf16 as the program's score kernel rounds them
    const float* mixed = nullptr;                 // what the attention mixes of the values, given ([K/V heads][head size]): no scores
};

// What a check wants to see of a row besides its result
struct Seen {
    std::vector<double> scores, weights;          // [heads][P + 1]
    std::vector<float> mixed;                     // what the attention mixed of the values [heads][head size]
    std::vector<float> q, k;                      // the row's queries and keys after their norm and rotation
};

// Row P of layer l out of the reference's rows, under a variant: the row out, what the attention adds, and the
// largest score of a head by magnitude
void row_out(cpu_text::Pool& pool, const LayerW& w, const npu_lm::Shape& s, const Ref& ref, size_t l, size_t P, const Variant& var, std::mt19937& rng,
             float* y, float* attn, double* top, Seen* seen = nullptr) {
    *top = 0;
    const size_t D = s.dim, hd = s.head_dim, H = s.heads, KV = s.kv_heads, DQ = H * hd, DK = KV * hd, I = s.ffn, half = hd / 2;
    std::normal_distribution<double> nd(0.0, 1.0);
    const auto rb = [&](float f) { return var.bf16 ? cpu_text::bf16_to_f32(cpu_text::to_bf16(f)) : f; };
    std::vector<float> xn(D), q(DQ), k(DK), v(DK), o(DQ, 0.f), g(I);
    rms(ref.h(l, P), w.in_norm.data(), s.eps, xn.data(), D);
    if (var.x_noise > 0)
        for (float& f : xn) f *= static_cast<float>(1.0 + var.x_noise * nd(rng));
    pool.run(DQ, [&](size_t i) { q[i] = dot(w.Wq.data() + i * D, xn.data(), D); });
    pool.run(DK, [&](size_t i) { k[i] = dot(w.Wk.data() + i * D, xn.data(), D), v[i] = dot(w.Wv.data() + i * D, xn.data(), D); });
    float cs[128], sn[128];
    for (size_t i = 0; i < half; ++i) {
        const float a = static_cast<float>(P) * s.rope_inv[i];
        cs[i] = static_cast<float>(std::cos(static_cast<double>(a))) * s.rope_mscale;
        sn[i] = static_cast<float>(std::sin(static_cast<double>(a))) * s.rope_mscale;
    }
    for (size_t h = 0; h < H + KV; ++h) {
        float* t = h < H ? q.data() + h * hd : k.data() + (h - H) * hd;
        if (s.qk_norm) rms(t, h < H ? w.q_norm.data() : w.k_norm.data(), 1e-6f, t, hd);
        for (size_t i = 0; i < half; ++i) {
            const float a = t[i], b = t[i + half];
            t[i] = a * cs[i] - b * sn[i];
            t[i + half] = b * cs[i] + a * sn[i];
        }
    }
    if (var.q_noise > 0)
        for (float& f : q) f *= static_cast<float>(1.0 + var.q_noise * nd(rng));
    for (float& f : q) f = rb(f);
    for (float& f : k) f = rb(f);
    for (float& f : v) f = rb(f);
    const double scale = var.scale / std::sqrt(static_cast<double>(hd));
    size_t extra = var.extra == SIZE_MAX ? (P + 1 + 15) / 16 * 16 - (P + 1) : var.extra;
    const size_t G = H / KV;
    std::vector<double> pr(P + 1);
    if (seen) seen->scores.assign(H * (P + 1), 0.0), seen->weights.assign(H * (P + 1), 0.0), seen->q = q, seen->k = k;
    for (size_t h = 0; h < H; ++h) {
        const size_t kv = h / G;
        const float* qh = q.data() + h * hd;
        if (var.mixed) {
            std::memcpy(o.data() + h * hd, var.mixed + kv * hd, hd * 4);
            continue;
        }
        double mx = extra ? 0.0 : -1e300;
        const size_t n = var.no_self ? P : P + 1;
        for (size_t j = 0; j < n; ++j) {
            const float* kj = j < P ? ref.k(l, j) + kv * hd : k.data() + kv * hd;
            pr[j] = static_cast<double>(dot(qh, kj, hd)) * scale;
            if (var.bf16_scores) {
                // q.k to bf16, times the scale in bf16, to bf16
                const float d = cpu_text::bf16_to_f32(cpu_text::to_bf16(dot(qh, kj, hd)));
                const float sc = cpu_text::bf16_to_f32(cpu_text::to_bf16(static_cast<float>(scale)));
                pr[j] = cpu_text::bf16_to_f32(cpu_text::to_bf16(d * sc));
            }
            if (seen) seen->scores[h * (P + 1) + j] = pr[j];
            mx = std::max(mx, pr[j]);
            *top = std::max(*top, std::fabs(pr[j]));
        }
        double z = static_cast<double>(extra) * std::exp(0.0 - mx);
        for (size_t j = 0; j < n; ++j) z += (pr[j] = std::exp(pr[j] - mx));
        float* oh = o.data() + h * hd;
        for (size_t j = 0; j < n; ++j) {
            const float wj = static_cast<float>(pr[j] / z);
            if (seen) seen->weights[h * (P + 1) + j] = pr[j] / z;
            const float* vj = j < P ? ref.v(l, j) + kv * hd : v.data() + kv * hd;
            for (size_t e = 0; e < hd; ++e) oh[e] += wj * vj[e];
        }
    }
    if (seen) seen->mixed = o;
    for (float& f : o) f = rb(f);
    const float* x = ref.h(l, P);
    pool.run(D, [&](size_t n) { attn[n] = dot(w.Wo.data() + n * DQ, o.data(), DQ); });
    for (size_t n = 0; n < D; ++n) y[n] = x[n] + attn[n];
    rms(y, w.post_norm.data(), s.eps, xn.data(), D);
    pool.run(I, [&](size_t n) {
        const float gate = dot(w.Wg.data() + n * D, xn.data(), D), up = dot(w.Wu.data() + n * D, xn.data(), D);
        g[n] = gate / (1.f + std::exp(-gate)) * up;
    });
    std::vector<float> mlp(D);
    pool.run(D, [&](size_t n) { mlp[n] = dot(w.Wd.data() + n * I, g.data(), I); });
    for (size_t n = 0; n < D; ++n) y[n] += mlp[n];
}

// What the NPU's layer is nearest to: the layer as it should be, or one of the mistakes a port can make; and how far
// noise of the size of the program's own moves the layer's result
int probe(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, false);
    npu_lm::Model model(s.program, s.shape, *s.source, nullptr, pool, false);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim;
    std::vector<uint16_t> xb(D), yb(D);
    std::mt19937 rng(7);
    const Variant variants[] = {{"as it should be"},
                                {"rows in bf16", 1, false, 0, 0, 0, true},
                                {"scores in bf16", 1, false, 0, 0, 0, false, true},
                                {"rows and scores in bf16", 1, false, 0, 0, 0, true, true},
                                {"scale x 0.71", 0.70710678},
                                {"scale x 1.41", 1.41421356},
                                {"without itself", 1, true},
                                {"zeros to the chunk's end", 1, false, SIZE_MAX},
                                {"query noise 1 %", 1, false, 0, 0.01},
                                {"normed row noise 1 %", 1, false, 0, 0, 0.01}};
    for (size_t l : list(arg(argc, argv, "--layers", "0,13"))) {
        if (l >= s.shape.layers) continue;
        const LayerW w = layer_weights(pool, s.program, s.shape, *s.source, l);
        for (size_t P : list(arg(argc, argv, "--at", "1,2,15,17,45"))) {
            if (P >= R || P == 0) continue;
            model.truncate(*cache, 0);
            model.load(*cache, hk, hv, R, 0, P);
            for (size_t i = 0; i < D; ++i) xb[i] = cpu_text::to_bf16(ref.h(l, P)[i]);
            model.run_layers(*cache, xb.data(), yb.data(), l, 1);
            std::vector<float> npu(D), std_y(D), std_attn(D), y(D), attn(D), d(D), e(D);
            for (size_t i = 0; i < D; ++i) npu[i] = cpu_text::bf16_to_f32(yb[i]) - cpu_text::bf16_to_f32(xb[i]);
            std::printf("layer %zu row %zu\n", l, P);
            for (const Variant& v : variants) {
                double top = 0;
                row_out(pool, w, s.shape, ref, l, P, v, rng, y.data(), attn.data(), &top);
                for (size_t i = 0; i < D; ++i) d[i] = y[i] - ref.h(l, P)[i];
                if (&v == &variants[0]) {
                    std_y = d, std_attn = attn;
                    double a2 = 0, u2 = 0;
                    for (size_t i = 0; i < D; ++i) a2 += static_cast<double>(attn[i]) * attn[i], u2 += static_cast<double>(d[i]) * d[i];
                    const Cmp self = compare(y.data(), ref.h(l + 1, P), D);
                    std::printf("  the layer adds a row of norm %.3f, the attention's part of it %.3f, the largest score %.1f (the probe against the reference: rel %.2g)\n",
                                std::sqrt(u2), std::sqrt(a2), top, self.rel);
                }
                const Cmp c = compare(npu.data(), d.data(), D), away = compare(d.data(), std_y.data(), D);
                std::printf("  %-26s the NPU's update against it: rel %.4f cos %.5f | it against the layer as it should be: rel %.4f\n", v.name, c.rel, c.cos,
                            away.rel);
            }
            // Every value of the cache the row's own, as the NPU made it: the attention's result is that value whatever
            // the scores are, so what is left is the mixing and the rest of the layer
            const size_t KV = s.shape.kv_heads, hd = s.shape.head_dim, DK = KV * hd;
            std::vector<uint16_t> kb(DK), vb(DK);
            model.read_row(*cache, l, P, kb.data(), vb.data());
            std::vector<cpu_text::avector<uint16_t>> hv2 = hv;
            for (size_t h = 0; h < KV; ++h)
                for (size_t r = 0; r < P; ++r) std::memcpy(&hv2[l][(h * R + r) * hd], &vb[h * hd], hd * 2);
            model.truncate(*cache, 0);
            model.load(*cache, hk, hv2, R, 0, P);
            model.run_layers(*cache, xb.data(), yb.data(), l, 1);
            for (size_t i = 0; i < D; ++i) npu[i] = cpu_text::bf16_to_f32(yb[i]) - cpu_text::bf16_to_f32(xb[i]);
            const std::vector<float> own = floats(vb.data(), DK);
            Variant fixed{"values all the row's own"};
            fixed.mixed = own.data();
            double top = 0;
            row_out(pool, w, s.shape, ref, l, P, fixed, rng, y.data(), attn.data(), &top);
            for (size_t i = 0; i < D; ++i) d[i] = y[i] - ref.h(l, P)[i];
            const Cmp c = compare(npu.data(), d.data(), D);
            std::printf("  %-26s the NPU's update against it: rel %.4f cos %.5f\n", fixed.name, c.rel, c.cos);
        }
    }
    return 0;
}

// The x of the least squares problem A x = b (A: [rows][n], column by column in `cols`)
std::vector<double> least_squares(const std::vector<std::vector<double>>& cols, const std::vector<double>& b) {
    const size_t n = cols.size(), rows = b.size();
    std::vector<double> N(n * n), r(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i; j < n; ++j) {
            double s = 0;
            for (size_t e = 0; e < rows; ++e) s += cols[i][e] * cols[j][e];
            N[i * n + j] = N[j * n + i] = s;
        }
        double s = 0;
        for (size_t e = 0; e < rows; ++e) s += cols[i][e] * b[e];
        r[i] = s;
    }
    for (size_t i = 0; i < n; ++i) {
        size_t p = i;
        for (size_t j = i + 1; j < n; ++j)
            if (std::fabs(N[j * n + i]) > std::fabs(N[p * n + i])) p = j;
        if (p != i) {
            for (size_t c = 0; c < n; ++c) std::swap(N[i * n + c], N[p * n + c]);
            std::swap(r[i], r[p]);
        }
        const double d = N[i * n + i];
        if (d == 0) continue;
        for (size_t j = i + 1; j < n; ++j) {
            const double f = N[j * n + i] / d;
            if (f == 0) continue;
            for (size_t c = i; c < n; ++c) N[j * n + c] -= f * N[i * n + c];
            r[j] -= f * r[i];
        }
    }
    std::vector<double> x(n, 0.0);
    for (size_t i = n; i-- > 0;) {
        double s = r[i];
        for (size_t c = i + 1; c < n; ++c) s -= N[i * n + c] * x[c];
        x[i] = N[i * n + i] != 0 ? s / N[i * n + i] : 0.0;
    }
    return x;
}

// The attention's weights as the NPU has them. With an output projection that passes the mixed values through and no
// MLP, the row out minus the row in is the weighted sum of the cache's values of every head, and the weights follow
// by least squares: against the float layer's weights, beside what the program's rounding of rows and scores does to
// them and what the fit itself gets wrong (the float layer's sum through the same rounding of the row and the same fit).
int attn(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, false);
    const PickSource pick(*s.source);
    npu_lm::Model model(s.program, s.shape, pick, nullptr, pool, false);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim, H = s.shape.heads, KV = s.shape.kv_heads, hd = s.shape.head_dim, DK = KV * hd, G = H / KV;
    if (H * hd != D) throw std::runtime_error("the check needs heads x head size = width");
    std::vector<uint16_t> xb(D), yb(D), kb(DK), vb(DK);
    std::mt19937 rng(7);
    const bool detail = flag(argc, argv, "--detail");
    for (size_t l : list(arg(argc, argv, "--layers", "0,13"))) {
        if (l >= s.shape.layers) continue;
        const LayerW w = layer_weights(pool, s.program, s.shape, *s.source, l);
        for (size_t P : list(arg(argc, argv, "--at", "1,2,15,17,45"))) {
            if (P >= R || P == 0 || P + 1 > hd) continue;
            const size_t n = P + 1;
            model.truncate(*cache, 0);
            model.load(*cache, hk, hv, R, 0, P);
            for (size_t i = 0; i < D; ++i) xb[i] = cpu_text::to_bf16(ref.h(l, P)[i]);
            model.run_layers(*cache, xb.data(), yb.data(), l, 1);
            model.read_row(*cache, l, P, kb.data(), vb.data());
            std::vector<float> y(D), a(D);
            double top = 0;
            Seen exact, rounded;
            row_out(pool, w, s.shape, ref, l, P, Variant{"as it should be"}, rng, y.data(), a.data(), &top, &exact);
            const Variant rv{"rows and scores in bf16", 1, false, 0, 0, 0, true, true};
            row_out(pool, w, s.shape, ref, l, P, rv, rng, y.data(), a.data(), &top, &rounded);
            std::printf("layer %zu row %zu: the weights of %zu rows; the sum of |differences| to the float layer's weights, head by head\n", l, P, n);
            std::printf("  head  largest (row, weight)   the NPU's   rounded as the program rounds   the fit alone   the fit's residual\n");
            double sum_npu = 0, sum_rounded = 0, sum_fit = 0, worst = -1;
            size_t worst_h = 0;
            std::vector<std::vector<double>> all_w(H);
            for (size_t h = 0; h < H; ++h) {
                const size_t kv = h / G;
                std::vector<std::vector<double>> cols(n, std::vector<double>(hd));
                for (size_t j = 0; j < n; ++j)
                    for (size_t e = 0; e < hd; ++e)
                        cols[j][e] = cpu_text::bf16_to_f32(j < P ? hv[l][(kv * R + j) * hd + e] : vb[kv * hd + e]);
                std::vector<double> b(hd), bc(hd);
                for (size_t e = 0; e < hd; ++e) {
                    const float x = cpu_text::bf16_to_f32(xb[h * hd + e]);
                    b[e] = static_cast<double>(cpu_text::bf16_to_f32(yb[h * hd + e])) - x;
                    bc[e] = static_cast<double>(cpu_text::bf16_to_f32(cpu_text::to_bf16(x + exact.mixed[h * hd + e]))) - x;
                }
                const std::vector<double> wn = least_squares(cols, b), wc = least_squares(cols, bc);
                double d_npu = 0, d_rounded = 0, d_fit = 0, res = 0, b2 = 0, big = 0;
                size_t big_j = 0;
                for (size_t j = 0; j < n; ++j) {
                    const double we = exact.weights[h * n + j];
                    d_npu += std::fabs(wn[j] - we), d_rounded += std::fabs(rounded.weights[h * n + j] - we), d_fit += std::fabs(wc[j] - we);
                    if (we > big) big = we, big_j = j;
                }
                for (size_t e = 0; e < hd; ++e) {
                    double f = -b[e];
                    for (size_t j = 0; j < n; ++j) f += cols[j][e] * wn[j];
                    res += f * f, b2 += b[e] * b[e];
                }
                std::printf("  %4zu  %3zu  %.4f              %.4f      %.4f                          %.4f          %.4f\n", h, big_j, big, d_npu, d_rounded, d_fit,
                            std::sqrt(res / std::max(b2, 1e-300)));
                sum_npu += d_npu, sum_rounded += d_rounded, sum_fit += d_fit;
                if (d_npu > worst) worst = d_npu, worst_h = h;
                all_w[h] = wn;
            }
            std::printf("  mean over the heads: the NPU's %.4f, rounded as the program rounds %.4f, the fit alone %.4f\n", sum_npu / H, sum_rounded / H, sum_fit / H);
            if (detail) {
                // every head of a row with few rows to attend to, else the head that is farthest off
                for (size_t h = 0; h < H; ++h) {
                    if (n > 3 && h != worst_h) continue;
                    std::printf("  head %zu, its rows of weight 0.01 and more: row, score, the float layer's weight, rounded, the NPU's\n", h);
                    for (size_t j = 0; j < n; ++j) {
                        const double we = exact.weights[h * n + j];
                        if (we < 0.01 && std::fabs(all_w[h][j]) < 0.01) continue;
                        std::printf("    %3zu  %9.4f  %.4f  %.4f  %.4f\n", j, exact.scores[h * n + j], we, rounded.weights[h * n + j], all_w[h][j]);
                    }
                }
            }
        }
    }
    return 0;
}

// The scores the NPU's attention has, for a row with one row before it: the key of that row is loaded times a factor,
// so the logarithm of the two weights' ratio is (the row's score with its own key) - factor x (its score with the
// loaded key), a line over the factors whose two numbers are the NPU's own scores. Against the float layer's scores,
// and against the float query with the key the NPU wrote: which of query and key is off.
int scores(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, false);
    const PickSource pick(*s.source);
    npu_lm::Model model(s.program, s.shape, pick, nullptr, pool, false);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim, H = s.shape.heads, KV = s.shape.kv_heads, hd = s.shape.head_dim, DK = KV * hd, G = H / KV, P = 1;
    if (H * hd != D) throw std::runtime_error("the check needs heads x head size = width");
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<uint16_t> xb(D), yb(D), kb(DK), vb(DK);
    std::mt19937 rng(7);
    std::vector<double> factors;
    {
        const std::string text = arg(argc, argv, "--factors", "0.7,0.8,0.9,1.0,1.1,1.2,1.3");
        for (size_t at = 0; at < text.size();) {
            const size_t end = std::min(text.find(',', at), text.size());
            factors.push_back(std::stod(text.substr(at, end - at)));
            at = end + 1;
        }
    }
    for (size_t l : list(arg(argc, argv, "--layers", "0,13"))) {
        if (l >= s.shape.layers) continue;
        const LayerW w = layer_weights(pool, s.program, s.shape, *s.source, l);
        std::vector<float> y(D), a(D);
        double top = 0;
        Seen exact;
        row_out(pool, w, s.shape, ref, l, P, Variant{"as it should be"}, rng, y.data(), a.data(), &top, &exact);
        for (size_t i = 0; i < D; ++i) xb[i] = cpu_text::to_bf16(ref.h(l, P)[i]);
        std::vector<std::vector<double>> xs(H), ys(H);
        for (double f : factors) {
            std::vector<cpu_text::avector<uint16_t>> k2 = hk;
            for (size_t h = 0; h < KV; ++h)
                for (size_t e = 0; e < hd; ++e) k2[l][(h * R) * hd + e] = cpu_text::to_bf16(static_cast<float>(f) * ref.k(l, 0)[h * hd + e]);
            model.truncate(*cache, 0);
            model.load(*cache, k2, hv, R, 0, P);
            model.run_layers(*cache, xb.data(), yb.data(), l, 1);
            model.read_row(*cache, l, P, kb.data(), vb.data());
            for (size_t h = 0; h < H; ++h) {
                const size_t kv = h / G;
                std::vector<std::vector<double>> cols(2, std::vector<double>(hd));
                std::vector<double> b(hd);
                for (size_t e = 0; e < hd; ++e) {
                    cols[0][e] = cpu_text::bf16_to_f32(hv[l][(kv * R) * hd + e]);
                    cols[1][e] = cpu_text::bf16_to_f32(vb[kv * hd + e]);
                    b[e] = static_cast<double>(cpu_text::bf16_to_f32(yb[h * hd + e])) - cpu_text::bf16_to_f32(xb[h * hd + e]);
                }
                const std::vector<double> wn = least_squares(cols, b);
                if (wn[0] > 0.01 && wn[1] > 0.01) xs[h].push_back(f), ys[h].push_back(std::log(wn[1] / wn[0]));
            }
        }
        std::printf("layer %zu row %zu: the scores of every head with the row before (the key loaded) and with itself (the key the NPU makes)\n", l, P);
        std::printf("  head  before: float   NPU     | itself: float   float query x the NPU's key   NPU     | points\n");
        const std::vector<float> own = floats(kb.data(), DK);
        for (size_t h = 0; h < H; ++h) {
            const size_t kv = h / G, n = xs[h].size();
            const float* qh = exact.q.data() + h * hd;
            std::vector<float> k0(hd);
            for (size_t e = 0; e < hd; ++e) k0[e] = cpu_text::bf16_to_f32(hk[l][(kv * R) * hd + e]);
            const double s0 = dot(qh, k0.data(), hd) * scale, s1 = dot(qh, exact.k.data() + kv * hd, hd) * scale;
            const double s1n = dot(qh, own.data() + kv * hd, hd) * scale;
            if (n < 3) {
                std::printf("  %4zu  %14.3f  -       | %14.3f  %12.3f                  -       | %zu\n", h, s0, s1, s1n, n);
                continue;
            }
            double sx = 0, sy = 0, sxx = 0, sxy = 0;
            for (size_t i = 0; i < n; ++i) sx += xs[h][i], sy += ys[h][i], sxx += xs[h][i] * xs[h][i], sxy += xs[h][i] * ys[h][i];
            const double slope = (n * sxy - sx * sy) / (n * sxx - sx * sx), icept = (sy - slope * sx) / n;
            std::printf("  %4zu  %14.3f  %7.3f | %14.3f  %12.3f                  %7.3f | %zu", h, s0, -slope, s1, s1n, icept, n);
            if (flag(argc, argv, "--detail"))
                for (size_t i = 0; i < n; ++i) std::printf("  %.2f: %.3f (%.3f)", xs[h][i], ys[h][i], s1 - xs[h][i] * s0);
            std::printf("\n");
        }
        // the elements of a K/V head's loaded key whose exponent changes between two factors, with the queries of its heads
        const std::string cross = arg(argc, argv, "--cross");
        if (!cross.empty()) {
            const size_t kv = std::stoul(cross);
            const double f0 = std::stod(arg(argc, argv, "--from", "1.0")), f1 = std::stod(arg(argc, argv, "--to", "1.02"));
            std::printf("  K/V head %zu, the key's elements whose exponent changes from factor %g to %g: element, key, the queries of its heads\n", kv, f0, f1);
            for (size_t e = 0; e < hd; ++e) {
                const float k = ref.k(l, 0)[kv * hd + e];
                const uint16_t a = cpu_text::to_bf16(static_cast<float>(f0) * k), b = cpu_text::to_bf16(static_cast<float>(f1) * k);
                if ((a >> 7) == (b >> 7)) continue;
                std::printf("    %3zu  %9.4f (%04x -> %04x)", e, k, a, b);
                for (size_t g = 0; g < G; ++g) std::printf("  %8.4f", exact.q[(kv * G + g) * hd + e]);
                std::printf("\n");
            }
        }
    }
    return 0;
}

// The q and k norms' weights of every layer: how far apart the two are, element by element (no NPU)
int norms(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    npu_lm::Program p;
    p.kv_heads = m.w.d.kv_heads;
    const npu_lm::Shape shape = npu_lm::shape_of(dec, p);
    const std::unique_ptr<npu_lm::Source> src = npu_lm::weights_source(m.w, shape);
    const size_t hd = shape.head_dim;
    std::printf("layer: the largest |k weight|, |q weight|; the largest and smallest |k| / |q| of an element, and where\n");
    for (size_t l = 0; l < shape.layers; ++l) {
        const std::vector<float> q = norm_of(*src, l, npu_lm::Source::kQNorm, hd), k = norm_of(*src, l, npu_lm::Source::kKNorm, hd);
        double kmax = 0, qmax = 0, rmax = 0, rmin = 1e300;
        size_t emax = 0, emin = 0;
        for (size_t e = 0; e < hd; ++e) {
            kmax = std::max<double>(kmax, std::fabs(k[e])), qmax = std::max<double>(qmax, std::fabs(q[e]));
            const double r = std::fabs(k[e]) / std::max<double>(std::fabs(q[e]), 1e-30);
            if (r > rmax) rmax = r, emax = e;
            if (r < rmin) rmin = r, emin = e;
        }
        std::printf("  %2zu: %9.3f %9.3f   %10.3g at %3zu (k %.4g q %.4g)   %10.3g at %3zu (k %.4g q %.4g)\n", l, kmax, qmax, rmax, emax, k[emax], q[emax], rmin,
                    emin, k[emin], q[emin]);
        // g = sqrt |q k|, an element's size on both sides once balanced: how far apart the 8 elements of a block are
        // (they share an exponent), and the sum over the blocks of largest x sum against the sum of squares, as stored
        // and with the rotated pairs sorted by g
        const size_t hh = hd / 2;
        std::vector<double> g(hd);
        for (size_t e = 0; e < hd; ++e) g[e] = std::sqrt(std::fabs(static_cast<double>(q[e]) * k[e]));
        std::vector<size_t> order(hh);
        for (size_t i = 0; i < hh; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return std::max(g[a], g[a + hh]) > std::max(g[b], g[b + hh]); });
        std::vector<double> gs(hd);
        for (size_t i = 0; i < hh; ++i) gs[i] = g[order[i]], gs[i + hh] = g[order[i] + hh];
        const auto cost = [&](const std::vector<double>& v, double* spread) {
            double c = 0, sq = 0;
            std::vector<double> sp;
            for (size_t b = 0; b < hd; b += 8) {
                double mx = 0, mn = 1e300, sum = 0;
                for (size_t e = b; e < b + 8; ++e) mx = std::max(mx, v[e]), mn = std::min(mn, v[e]), sum += v[e], sq += v[e] * v[e];
                c += mx * sum;
                sp.push_back(mx / std::max(mn, 1e-30));
            }
            std::sort(sp.begin(), sp.end());
            spread[0] = sp[sp.size() / 2], spread[1] = sp.back();
            return c / sq;
        };
        double s0[2], s1[2];
        const double c0 = cost(g, s0), c1 = cost(gs, s1);
        const double gmin = *std::min_element(g.begin(), g.end()), gmax = *std::max_element(g.begin(), g.end());
        std::printf("      g %.3g to %.3g; a block's largest / smallest: median %.1f, most %.0f; measure %.2f as stored, %.2f sorted (median %.1f, most %.0f)\n", gmin,
                    gmax, s0[0], s0[1], c0, c1, s1[0], s1[1]);
    }
    return 0;
}

// One element of the loaded key of a K/V head set to a list of values (a row with one row before it): the logarithm of
// the weights' ratio of the head's queries, which moves by -(scale x the query's element) a unit of the key's.
int kstep(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, false);
    const PickSource pick(*s.source);
    npu_lm::Model model(s.program, s.shape, pick, nullptr, pool, false);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim, H = s.shape.heads, KV = s.shape.kv_heads, hd = s.shape.head_dim, DK = KV * hd, G = H / KV, P = 1;
    if (H * hd != D) throw std::runtime_error("the check needs heads x head size = width");
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    const size_t l = std::stoul(arg(argc, argv, "--layer", "0")), kv = std::stoul(arg(argc, argv, "--kv", "7"));
    const size_t elem = std::stoul(arg(argc, argv, "--elem", "50"));
    std::vector<double> values;
    {
        const std::string text = arg(argc, argv, "--values", "240,248,251,252,254,255,256,258,260,264,272");
        for (size_t at = 0; at < text.size();) {
            const size_t end = std::min(text.find(',', at), text.size());
            values.push_back(std::stod(text.substr(at, end - at)));
            at = end + 1;
        }
    }
    std::vector<uint16_t> xb(D), yb(D), kb(DK), vb(DK);
    std::mt19937 rng(7);
    const LayerW w = layer_weights(pool, s.program, s.shape, *s.source, l);
    std::vector<float> y(D), a(D);
    double top = 0;
    Seen exact;
    row_out(pool, w, s.shape, ref, l, P, Variant{"as it should be"}, rng, y.data(), a.data(), &top, &exact);
    for (size_t i = 0; i < D; ++i) xb[i] = cpu_text::to_bf16(ref.h(l, P)[i]);
    std::printf("layer %zu row %zu, K/V head %zu: element %zu of the loaded key is %.4f, the queries' element", l, P, kv, elem, ref.k(l, 0)[kv * hd + elem]);
    for (size_t g = 0; g < G; ++g) std::printf(" %.4f", exact.q[(kv * G + g) * hd + elem]);
    std::printf("\n  the element set to: the logarithm of the weights' ratio of each head (what the float layer has)\n");
    for (double value : values) {
        std::vector<cpu_text::avector<uint16_t>> k2 = hk;
        k2[l][(kv * R) * hd + elem] = cpu_text::to_bf16(static_cast<float>(value));
        model.truncate(*cache, 0);
        model.load(*cache, k2, hv, R, 0, P);
        model.run_layers(*cache, xb.data(), yb.data(), l, 1);
        model.read_row(*cache, l, P, kb.data(), vb.data());
        std::printf("  %10.4f (%04x):", value, cpu_text::to_bf16(static_cast<float>(value)));
        for (size_t g = 0; g < G; ++g) {
            const size_t h = kv * G + g;
            std::vector<std::vector<double>> cols(2, std::vector<double>(hd));
            std::vector<double> b(hd);
            for (size_t e = 0; e < hd; ++e) {
                cols[0][e] = cpu_text::bf16_to_f32(hv[l][(kv * R) * hd + e]);
                cols[1][e] = cpu_text::bf16_to_f32(vb[kv * hd + e]);
                b[e] = static_cast<double>(cpu_text::bf16_to_f32(yb[h * hd + e])) - cpu_text::bf16_to_f32(xb[h * hd + e]);
            }
            const std::vector<double> wn = least_squares(cols, b);
            const float* qh = exact.q.data() + h * hd;
            double s0 = 0;
            for (size_t e = 0; e < hd; ++e)
                s0 += static_cast<double>(qh[e]) * (e == elem ? cpu_text::bf16_to_f32(cpu_text::to_bf16(static_cast<float>(value))) : cpu_text::bf16_to_f32(hk[l][(kv * R) * hd + e]));
            const double s1 = dot(qh, exact.k.data() + kv * hd, hd) * scale;
            std::printf("  %8.3f (%.3f)", wn[0] > 0 && wn[1] > 0 ? std::log(wn[1] / wn[0]) : 99.0, s1 - s0 * scale);
        }
        std::printf("\n");
    }
    return 0;
}

// The query the NPU's attention has, element by element, for a row with one row before it. That row's key is loaded
// as the float layer's key of the row itself (so both weights are of one size) plus a step on one element: the
// logarithm of the weights' ratio then moves by -(scale x step x that element of the query) against the run without
// a step. Against the float layer's query: the factor between them, what is left after it, and where.
int qread(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, false);
    const PickSource pick(*s.source);
    npu_lm::Model model(s.program, s.shape, pick, nullptr, pool, false);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim, H = s.shape.heads, KV = s.shape.kv_heads, hd = s.shape.head_dim, DK = KV * hd, G = H / KV, P = 1;
    if (H * hd != D) throw std::runtime_error("the check needs heads x head size = width");
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    const double step = std::stod(arg(argc, argv, "--step", "4"));
    std::vector<uint16_t> xb(D), yb(D), kb(DK), vb(DK);
    std::mt19937 rng(7);
    for (size_t l : list(arg(argc, argv, "--layers", "0,13"))) {
        if (l >= s.shape.layers) continue;
        const LayerW w = layer_weights(pool, s.program, s.shape, *s.source, l);
        std::vector<float> y(D), a(D);
        double top = 0;
        Seen exact;
        row_out(pool, w, s.shape, ref, l, P, Variant{"as it should be"}, rng, y.data(), a.data(), &top, &exact);
        for (size_t i = 0; i < D; ++i) xb[i] = cpu_text::to_bf16(ref.h(l, P)[i]);
        // the logarithm of the weights' ratio of every head: no step (j = hd), then a step on element j
        std::vector<double> base(H, 0.0), q(H * hd, 0.0);
        std::vector<char> known(H * hd, 0), based(H, 0);
        for (size_t jj = 0; jj <= hd; ++jj) {
            const size_t j = jj == 0 ? hd : jj - 1;
            std::vector<cpu_text::avector<uint16_t>> k2 = hk;
            for (size_t h = 0; h < KV; ++h)
                for (size_t e = 0; e < hd; ++e)
                    k2[l][(h * R) * hd + e] = cpu_text::to_bf16(exact.k[h * hd + e] + (e == j ? static_cast<float>(step) : 0.f));
            model.truncate(*cache, 0);
            model.load(*cache, k2, hv, R, 0, P);
            model.run_layers(*cache, xb.data(), yb.data(), l, 1);
            model.read_row(*cache, l, P, kb.data(), vb.data());
            for (size_t h = 0; h < H; ++h) {
                const size_t kv = h / G;
                std::vector<std::vector<double>> cols(2, std::vector<double>(hd));
                std::vector<double> b(hd);
                for (size_t e = 0; e < hd; ++e) {
                    cols[0][e] = cpu_text::bf16_to_f32(hv[l][(kv * R) * hd + e]);
                    cols[1][e] = cpu_text::bf16_to_f32(vb[kv * hd + e]);
                    b[e] = static_cast<double>(cpu_text::bf16_to_f32(yb[h * hd + e])) - cpu_text::bf16_to_f32(xb[h * hd + e]);
                }
                const std::vector<double> wn = least_squares(cols, b);
                if (wn[0] < 0.003 || wn[1] < 0.003) continue;
                const double lr = std::log(wn[1] / wn[0]);
                if (j == hd) base[h] = lr, based[h] = 1;
                else if (based[h]) q[h * hd + j] = (base[h] - lr) / (scale * step), known[h * hd + j] = 1;
            }
        }
        std::printf("layer %zu row %zu: the query the NPU has against the float layer's, head by head (a step of %g on a key's element)\n", l, P, step);
        std::printf("  head  elements read  |float query|  factor   left after the factor   of it in elements 0-31, 32-63, 64-95, 96-127\n");
        for (size_t h = 0; h < H; ++h) {
            const float* qf = exact.q.data() + h * hd;
            double nf = 0, fn = 0, f2 = 0;
            size_t n = 0;
            for (size_t e = 0; e < hd; ++e) {
                if (!known[h * hd + e]) continue;
                ++n, fn += q[h * hd + e] * qf[e], f2 += static_cast<double>(qf[e]) * qf[e];
            }
            for (size_t e = 0; e < hd; ++e) nf += static_cast<double>(qf[e]) * qf[e];
            if (n < 16 || f2 == 0) {
                std::printf("  %4zu  %4zu           %8.3f     -\n", h, n, std::sqrt(nf));
                continue;
            }
            const double factor = fn / f2;
            double left = 0, part[4] = {0, 0, 0, 0}, ref2[4] = {0, 0, 0, 0};
            for (size_t e = 0; e < hd; ++e) {
                if (!known[h * hd + e]) continue;
                const double d = q[h * hd + e] - factor * qf[e];
                left += d * d, part[e * 4 / hd] += d * d, ref2[e * 4 / hd] += static_cast<double>(qf[e]) * qf[e];
            }
            std::printf("  %4zu  %4zu           %8.3f     %6.3f   %.4f                   %.3f %.3f %.3f %.3f\n", h, n, std::sqrt(nf), factor,
                        std::sqrt(left / f2), std::sqrt(part[0] / std::max(ref2[0], 1e-30)), std::sqrt(part[1] / std::max(ref2[1], 1e-30)),
                        std::sqrt(part[2] / std::max(ref2[2], 1e-30)), std::sqrt(part[3] / std::max(ref2[3], 1e-30)));
        }
        if (flag(argc, argv, "--detail")) {
            const size_t h = std::stoul(arg(argc, argv, "--head", "0"));
            std::printf("  head %zu, element: float, NPU\n", h);
            for (size_t e = 0; e < hd; ++e)
                std::printf("    %3zu  %8.3f  %s\n", e, exact.q[h * hd + e], known[h * hd + e] ? std::to_string(q[h * hd + e]).c_str() : "-");
        }
    }
    return 0;
}

// A row through the layers one at a time, each fed the NPU's own row of the layer before: where the difference to the
// reference grows
int trace(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "48")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const Ref ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, false);
    npu_lm::Model model(s.program, s.shape, *s.source, nullptr, pool, false);
    std::vector<cpu_text::avector<uint16_t>> hk, hv;
    host_rows(ref, s.shape, hk, hv);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(R);
    const size_t D = s.shape.dim;
    std::vector<uint16_t> xb(D), yb(D);
    for (size_t P : list(arg(argc, argv, "--at", "0,1,2,17"))) {
        if (P >= R) continue;
        model.truncate(*cache, 0);
        model.load(*cache, hk, hv, R, 0, P);
        for (size_t i = 0; i < D; ++i) xb[i] = cpu_text::to_bf16(ref.h(0, P)[i]);
        std::printf("row %zu (id %d)\n", P, ids[P]);
        for (size_t l = 0; l < s.shape.layers; ++l) {
            model.run_layers(*cache, xb.data(), yb.data(), l, 1);
            const float* r = ref.h(l + 1, P);
            const Cmp y = compare(floats(yb.data(), D).data(), r, D);
            double n2 = 0, big = 0;
            for (size_t i = 0; i < D; ++i) n2 += static_cast<double>(r[i]) * r[i], big = std::max(big, static_cast<double>(std::fabs(r[i])));
            std::printf("  after layer %2zu: rel %.5f cos %.6f max %.4f | reference's norm %.2f, largest %.2f\n", l, y.rel, y.cos, y.max, std::sqrt(n2), big);
            xb = yb;
        }
    }
    return 0;
}

int run(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    const size_t R = std::min<size_t>(ids.size(), std::stoul(arg(argc, argv, "--rows", "100000")));
    const std::vector<float> x0 = embeddings(dec, ids, R);
    const bool with_ref = !flag(argc, argv, "--no-ref");
    Ref ref;
    if (with_ref) ref = reference(pool, s.program, s.shape, *s.source, x0.data(), R, true);
    auto t0 = clk::now();
    npu_lm::Model model(s.program, s.shape, *s.source, nullptr, pool, true);
    std::printf("model on the NPU in %.1f s, %.2f GB\n", ms_since(t0) / 1000, model.bytes() / 1e9);
    std::fflush(stdout);
    const std::shared_ptr<npu_lm::Model::Cache> cache = model.make_cache(1);
    const size_t D = s.shape.dim, V = s.shape.vocab;
    std::vector<float> logits(R * V);
    t0 = clk::now();
    for (size_t r = 0; r < R; ++r) model.step(*cache, x0.data() + r * D, logits.data() + r * V, nullptr);
    const double took = ms_since(t0);
    const npu_lm::Times& t = model.times;
    std::printf("%zu token steps in %.0f ms: %.2f ms a token (prepare %.2f, layers %.2f, head %.2f)\n", R, took, took / R, t.prepare / R, t.layers / R,
                t.head / R);
    if (with_ref) {
        size_t same = 0;
        double cos = 0, low = 1;
        for (size_t r = 0; r < R; ++r) {
            const Cmp c = compare(logits.data() + r * V, ref.logits.data() + r * V, V);
            const bool eq = argmax(logits.data() + r * V, V) == argmax(ref.logits.data() + r * V, V);
            same += eq;
            cos += c.cos;
            low = std::min(low, c.cos);
            if (!eq) std::printf("  row %zu: top %zu, reference %zu (cos %.5f)\n", r, argmax(logits.data() + r * V, V), argmax(ref.logits.data() + r * V, V), c.cos);
        }
        std::printf("against the reference of the same weights: top-1 the same in %zu of %zu rows (%.1f %%), logits cos mean %.6f, lowest %.6f\n", same, R,
                    100.0 * same / R, cos / R, low);
    }
    const std::string out = arg(argc, argv, "--out");
    if (!out.empty()) {
        std::ofstream o(out, std::ios::binary);
        o.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * 4));
    }
    return 0;
}

// The logits of every row as lmtest's numerics makes them: a prefill of n_pre rows, a second of n_chunk, then single steps
std::vector<float> run_rows(cpu_decoder::Decoder& dec, const std::vector<int32_t>& ids, size_t n_pre, size_t n_chunk, double* step_ms) {
    const size_t V = dec.weights().head.out, D = dec.weights().d.dim, N = ids.size();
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
    const size_t first = at;
    const auto t0 = clk::now();
    while (at < N) step(1);
    if (step_ms) *step_ms = N > first ? ms_since(t0) / static_cast<double>(N - first) : 0;
    return logits;
}

int hook(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const std::vector<int32_t> ids = read_ids(argv[1], m.w.embed.vocab);
    const Setup s = setup(argc, argv, dec);
    if (s.q4nx) throw std::runtime_error("the hook runs the GGUF's weights");
    const size_t pre = std::stoul(arg(argc, argv, "--prefill", "32")), chunk = std::stoul(arg(argc, argv, "--chunk", "8"));
    const size_t V = m.w.head.out, N = ids.size();
    double cpu_ms = 0, npu_ms = 0;
    const std::vector<float> cpu = run_rows(dec, ids, pre, chunk, &cpu_ms);
    auto t0 = clk::now();
    const std::shared_ptr<npu_lm::Model> model = npu_lm::attach(dec, s.program, nullptr, pool, !flag(argc, argv, "--cpu-head"));
    std::printf("model on the NPU in %.1f s, %.2f GB, head on the %s\n", ms_since(t0) / 1000, model->bytes() / 1e9, model->has_head() ? "NPU" : "CPU");
    std::fflush(stdout);
    const std::vector<float> npu = run_rows(dec, ids, pre, chunk, &npu_ms);
    const std::vector<float> again = run_rows(dec, ids, pre, chunk, nullptr);
    size_t same = 0, steps = 0;
    for (size_t r = pre + chunk; r < N; ++r, ++steps) same += argmax(cpu.data() + r * V, V) == argmax(npu.data() + r * V, V);
    const npu_lm::Times& t = model->times;
    std::printf("%zu token steps: CPU %.2f ms a token, NPU %.2f ms (prepare %.2f, layers %.2f, head %.2f; rows copied %.1f ms in all)\n", steps, cpu_ms,
                npu_ms, t.prepare / t.steps, t.layers / t.steps, t.head / t.steps, t.rows);
    std::printf("NPU against CPU steps: top-1 the same in %zu of %zu rows\n", same, steps);
    std::printf("the same request again: %s\n", std::memcmp(npu.data(), again.data(), npu.size() * 4) == 0 ? "the same logits to the bit" : "DIFFERENT logits");
    const std::string out = arg(argc, argv, "--out");
    if (!out.empty()) {
        std::ofstream o(out, std::ios::binary);
        o.write(reinterpret_cast<const char*>(npu.data()), static_cast<std::streamsize>(npu.size() * 4));
    }
    return 0;
}

int speed(int argc, char** argv) {
    cpu_text::Pool pool(threads());
    Lm m = load(argc, argv, pool);
    cpu_decoder::Decoder dec(m.w, pool);
    const Setup s = setup(argc, argv, dec);
    if (s.q4nx) throw std::runtime_error("the hook runs the GGUF's weights");
    const cpu_decoder::Dims& d = m.w.d;
    const int steps = std::atoi(arg(argc, argv, "--steps", "32").c_str());
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> logits(std::max(d.vocab, m.w.head.out)), x(d.dim);
    const std::vector<size_t> lengths = {64, 256, 512, 1024, 2048};
    std::vector<double> cpu_ms;
    const auto timed = [&](size_t L) {
        cpu_decoder::KvCache c(d.layers, d.kv_heads, d.head_dim, L + steps + 8);
        for (size_t l = 0; l < d.layers; ++l)
            for (size_t i = 0; i < c.k[l].size(); ++i) c.k[l][i] = cpu_text::to_bf16(nd(rng)), c.v[l][i] = cpu_text::to_bf16(nd(rng));
        c.len = L;
        const int32_t id = 1000;
        dec.embed(&id, 1, x.data());
        dec.forward(c, x.data(), 1, logits.data());
        const auto t0 = clk::now();
        for (int i = 0; i < steps; ++i) {
            dec.embed(&id, 1, x.data());
            dec.forward(c, x.data(), 1, logits.data());
        }
        return ms_since(t0) / steps;
    };
    for (size_t L : lengths) cpu_ms.push_back(timed(L));
    const std::shared_ptr<npu_lm::Model> model = npu_lm::attach(dec, s.program, nullptr, pool, !flag(argc, argv, "--cpu-head"));
    for (size_t i = 0; i < lengths.size(); ++i) {
        model->times = {};
        const double ms = timed(lengths[i]);
        const npu_lm::Times& t = model->times;
        std::printf("L %5zu: CPU %6.2f ms a token, NPU %6.2f ms (prepare %.2f, layers %.2f, head %.2f)\n", lengths[i], cpu_ms[i], ms, t.prepare / t.steps,
                    t.layers / t.steps, t.head / t.steps);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: npulmtest blocks|layer|stack|run|hook|speed <gguf> ...\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const std::string cmd = argv[1];
        if (cmd == "blocks") return blocks(argc - 2, argv + 2);
        if (cmd == "layer") return layer(argc - 2, argv + 2);
        if (cmd == "stack") return stack(argc - 2, argv + 2);
        if (cmd == "trace") return trace(argc - 2, argv + 2);
        if (cmd == "probe") return probe(argc - 2, argv + 2);
        if (cmd == "attn") return attn(argc - 2, argv + 2);
        if (cmd == "scores") return scores(argc - 2, argv + 2);
        if (cmd == "qread") return qread(argc - 2, argv + 2);
        if (cmd == "kstep") return kstep(argc - 2, argv + 2);
        if (cmd == "norms") return norms(argc - 2, argv + 2);
        if (cmd == "run") return run(argc - 2, argv + 2);
        if (cmd == "hook") return hook(argc - 2, argv + 2);
        if (cmd == "speed") return speed(argc - 2, argv + 2);
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        std::fflush(stdout);
        std::_Exit(1);
    }
    std::printf("unknown command\n");
    return 2;
}

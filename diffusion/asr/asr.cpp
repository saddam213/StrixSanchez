// The speech recognizers' common part: what a GGUF is, the kernel set, the request's audio at 16 kHz and the dispatch
// to the families (asr_whisper.cpp, asr_granite.cpp). See asr.hpp.
#include "asr.hpp"
#include "asr_impl.hpp"
#include "asr_family.hpp"

#include "audio_frontend.hpp"
#include "gguf.hpp"
#include "model_files.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::asr {

namespace {

constexpr const char* kFlexFormat = "tensorstack-flex-kernels-v1";

}  // namespace

bool timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRIXFLOW_TIMING");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

// ---------------------------------------------------------------------------------------------------- helpers

PackedLinear::PackedLinear(const std::vector<float>& f, size_t out, size_t in, const std::vector<float>& bias) {
    const size_t padded = (out + 15) / 16 * 16;
    w.resize(padded * in);
    std::fill(w.begin(), w.end(), static_cast<uint16_t>(0));
    for (size_t o0 = 0; o0 < padded; o0 += 64) {
        const size_t width = std::min<size_t>(64, padded - o0);
        uint16_t* grp = w.data() + o0 * in;
        for (size_t o = 0; o < width && o0 + o < out; ++o)
            for (size_t i = 0; i < in; ++i) grp[(i / 2) * width * 2 + o * 2 + i % 2] = cpu_text::to_bf16(f[(o0 + o) * in + i]);
    }
    if (!bias.empty()) {
        b.assign(padded, 0.f);
        std::copy(bias.begin(), bias.begin() + static_cast<std::ptrdiff_t>(std::min(out, bias.size())), b.begin());
    }
    L.w = w.data();
    L.b = b.empty() ? nullptr : b.data();
    L.out = padded;
    L.in = in;
}

PackedLinear::PackedLinear(PackedLinear&& o) noexcept : w(std::move(o.w)), b(std::move(o.b)), L(o.L) {
    L.w = w.data();
    L.b = b.empty() ? nullptr : b.data();
}

PackedLinear& PackedLinear::operator=(PackedLinear&& o) noexcept {
    w = std::move(o.w);
    b = std::move(o.b);
    L = o.L;
    L.w = w.data();
    L.b = b.empty() ? nullptr : b.data();
    return *this;
}

PackedLinear linear(const gguf::File& g, const std::string& name, size_t out, size_t in, const std::string& bias) {
    const std::vector<float> w = g.floats(name, out * in);
    return PackedLinear(w, out, in, bias.empty() ? std::vector<float>() : g.floats(bias, out));
}

void layer_norm(const float* x, float* y, size_t n, const float* w, const float* b, float eps) {
    double s = 0, q = 0;
    for (size_t i = 0; i < n; ++i) s += x[i];
    const double mean = s / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) q += (x[i] - mean) * (x[i] - mean);
    const float rstd = static_cast<float>(1.0 / std::sqrt(q / static_cast<double>(n) + eps));
    const float m = static_cast<float>(mean);
    for (size_t i = 0; i < n; ++i) y[i] = (x[i] - m) * rstd * (w ? w[i] : 1.f) + (b ? b[i] : 0.f);
}

std::string whisper_name(const WhisperDims& d, const std::string& hf) {
    if (!d.openai) return d.prefix + hf;
    static const std::pair<const char*, const char*> prefixes[] = {
        {"model.encoder.layers.", "encoder.blocks."}, {"model.encoder.layer_norm.", "encoder.ln_post."},
        {"model.encoder.embed_positions.weight", "encoder.positional_embedding"}, {"model.encoder.", "encoder."}};
    static const std::pair<const char*, const char*> parts[] = {
        {"self_attn.q_proj.", "attn.query."}, {"self_attn.k_proj.", "attn.key."},   {"self_attn.v_proj.", "attn.value."},
        {"self_attn.out_proj.", "attn.out."}, {"self_attn_layer_norm.", "attn_ln."}, {"final_layer_norm.", "mlp_ln."},
        {"fc1.", "mlp.0."},                   {"fc2.", "mlp.2."}};
    std::string s = hf;
    for (const auto& [from, to] : prefixes)
        if (s.rfind(from, 0) == 0) {
            s = to + s.substr(std::strlen(from));
            break;
        }
    for (const auto& [from, to] : parts)
        if (const size_t at = s.find(from); at != std::string::npos) {
            s.replace(at, std::strlen(from), to);
            break;
        }
    return d.prefix + s;
}

float gelu(float x) {
    return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f));
}

// ---------------------------------------------------------------------------------------------------- families

std::string model_text(const gguf::File& g, const std::string& name) {
    if (g.has_file(name)) {
        const std::vector<char> b = g.file(name);
        return std::string(b.begin(), b.end());
    }
    const fs::path f = g.path().parent_path() / fs::u8path(name);
    std::ifstream s(f, std::ios::binary);
    if (!s) throw std::runtime_error("speech recognition: no " + name + " in the GGUF or beside it");
    return std::string((std::istreambuf_iterator<char>(s)), std::istreambuf_iterator<char>());
}

std::string family_of(const gguf::File& g, std::string* why) {
    const std::string fam = g.string_or("audiocpp.model_spec.family", "");
    // A Whisper GGUF with Hugging Face's tensor names (model.encoder.*, model.decoder.*) and the checkpoint's
    // config.json, tokenizer.json and generation_config.json beside it (Whisper medium: no audio.cpp file exists)
    if (fam.empty() && g.string_or("general.architecture", "") == "whisper") {
        std::error_code ec;
        const fs::path dir = g.path().parent_path();
        for (const char* n : {"config.json", "tokenizer.json", "generation_config.json"})
            if (!fs::is_regular_file(dir / n, ec)) {
                if (why) *why = std::string("a Whisper GGUF needs the checkpoint's ") + n + " beside it";
                return "";
            }
        if (!g.has_tensor("model.encoder.layers.0.self_attn.q_proj.weight") || !g.has_tensor("model.decoder.embed_tokens.weight")) {
            if (why) *why = "the Whisper GGUF does not have Hugging Face's tensor names";
            return "";
        }
        return "whisper";
    }
    if (fam == "crisperwhisper") {
        if (!g.has_file("config.json") || !g.has_file("tokenizer.json") || !g.has_file("generation_config.json")) {
            if (why) *why = "the GGUF has no config.json, tokenizer.json or generation_config.json";
            return "";
        }
        return "whisper";
    }
    if (fam == "granite5asr") {
        if (!g.has_file("config.json") || !g.has_file("tokenizer.json")) {
            if (why) *why = "the GGUF has no config.json or tokenizer.json";
            return "";
        }
        return "granite";
    }
    if (fam == "cohere_asr2") {
        if (!g.has_file("config.json") || !g.has_file("tokenizer.json")) {
            if (why) *why = "the GGUF has no config.json or tokenizer.json";
            return "";
        }
        return "cohere";
    }
    // the FastConformer models (asr_fastconformer.cpp)
    if (fam == "parakeet_tdt") {
        if (!g.has_file("config.json") || !g.has_file("tokenizer.json") || !g.has_tensor("decoder.lstm.weight_ih_l0")) {
            if (why) *why = "the GGUF has no config.json, tokenizer.json or LSTM prediction network";
            return "";
        }
        return "parakeet";
    }
    if (fam == "canary_asr" || fam == "cohere_asr") {
        if (!g.has_file("config.json") || (fam == "cohere_asr" && !g.has_file("tokenizer.model"))) {
            if (why) *why = "the GGUF has no config.json or tokenizer";
            return "";
        }
        return fam == "canary_asr" ? "canary" : "cohere0326";
    }
    // Qwen3-ASR and Confucius4 R2T2 (asr_qwen3.cpp): a tokenizer.json, or vocab.json and merges.txt
    if (fam == "qwen3_asr" || fam == "confucius4_r2t2") {
        if (!g.has_file("config.json") || !g.has_file("generation_config.json") ||
            !(g.has_file("tokenizer.json") || (g.has_file("vocab.json") && g.has_file("merges.txt") && g.has_file("tokenizer_config.json")))) {
            if (why) *why = "the GGUF has no config.json, generation_config.json or tokenizer";
            return "";
        }
        return fam == "qwen3_asr" ? "qwen3asr" : "confucius";
    }
    // MOSS Transcribe Diarize (asr_moss.cpp): a Whisper encoder with OpenAI's names, an adaptor and a Qwen3 decoder
    if (fam == "moss_transcribe_diarize") {
        if (!g.has_file("config.json") || !g.has_file("generation_config.json") || !g.has_file("processor_config.json") ||
            !g.has_file("tokenizer.json")) {
            if (why) *why = "the GGUF has no config.json, generation_config.json, processor_config.json or tokenizer.json";
            return "";
        }
        return "mossdiarize";
    }
    // GigaAM's Zapformer checkpoints (asr_gigaam.cpp)
    if (fam == "gigaam_asr") {
        if (!g.has_file("config.json") || !g.has_tensor("encoder.encoder.out_norm.scale") || !g.has_tensor("heads.e2e.joint.enc.weight")) {
            if (why) *why = "the GGUF is not a GigaAM Zapformer checkpoint with an e2e head (config.json, its tensors)";
            return "";
        }
        return "gigaam";
    }
    // IBM Granite Speech 5.0 2B (asr_granite2b.cpp)
    if (fam == "granite_speech5") {
        if (!g.has_file("config.json") || !g.has_file("generation_config.json") || !g.has_file("tokenizer.json") ||
            !g.has_tensor("projector.query") || !g.has_tensor("language_model.model.norm.weight")) {
            if (why) *why = "the GGUF has no config.json, generation_config.json, tokenizer.json or the Granite Speech tensors";
            return "";
        }
        return "granitespeech";
    }
    // Mistral Voxtral Mini 4B Realtime (asr_voxtral.cpp)
    if (fam == "voxtral_realtime") {
        if (!g.has_file("config.json") || !g.has_file("processor_config.json") || !g.has_file("tekken.json") ||
            !g.has_tensor("audio_tower.embedder.conv1.weight") || !g.has_tensor("language_model.model.layers.0.ada_rms_norm.linear1.weight")) {
            if (why) *why = "the GGUF has no config.json, processor_config.json, tekken.json or the Voxtral Realtime tensors";
            return "";
        }
        return "voxtral";
    }
    // Boson AI Higgs Audio v3 STT (asr_higgs.cpp)
    if (fam == "higgs_audio_stt") {
        if (!g.has_file("config.json") || !g.has_file("generation_config.json") || !g.has_file("tokenizer.json") ||
            !g.has_tensor("audio_tower.embed_positions.weight") || !g.has_tensor("audio_encoder_proj.temporal.weight") ||
            !g.has_tensor("audio_decoder_proj.text_lm_head.weight")) {
            if (why) *why = "the GGUF has no config.json, generation_config.json, tokenizer.json or the Higgs Audio STT tensors";
            return "";
        }
        return "higgs";
    }
    // Microsoft VibeVoice ASR (asr_vibevoice.cpp)
    if (fam == "vibevoice_asr") {
        if (!g.has_file("config.json") || !g.has_file("tokenizer.json") || !g.has_tensor("model.acoustic_tokenizer.encoder.head.conv.conv.weight") ||
            !g.has_tensor("model.semantic_tokenizer.encoder.head.conv.conv.weight") || !g.has_tensor("model.acoustic_connector.fc1.weight") ||
            !g.has_tensor("lm_head.weight")) {
            if (why) *why = "the GGUF has no config.json, tokenizer.json or the VibeVoice ASR tensors";
            return "";
        }
        return "vibevoice";
    }
    if (why) *why = fam.empty() ? "not an audio.cpp GGUF" : "audio.cpp family " + fam + " is not a speech recognizer run here";
    return "";
}

std::string kernels_for(const gguf::File& g, const std::string& family) {
    const auto dims = [&](const std::string& name) {
        return g.has_tensor(name) ? g.tensor(name).shape : std::vector<int64_t>();
    };
    if (family == "whisper") {
        // the encoder's width picks the set: large (1280, up to 32 layers) or medium (1024, 24 layers)
        const std::vector<int64_t> q = dims("model.encoder.layers.0.self_attn.q_proj.weight");
        if (q == std::vector<int64_t>{1280, 1280}) return kWhisperKernels;
        if (q == std::vector<int64_t>{1024, 1024} && !g.has_tensor("model.encoder.layers.24.fc1.weight")) return kWhisperMediumKernels;
        return "";
    }
    if (family == "mossdiarize") {
        // its encoder is Whisper medium's shape (24 layers at 1024, MLP 4096): the medium set's full-layer program
        const bool medium = dims("weights/encoder.blocks.0.attn.query.weight") == std::vector<int64_t>{1024, 1024} &&
                            dims("weights/encoder.blocks.0.mlp.0.weight") == std::vector<int64_t>{4096, 1024} &&
                            g.has_tensor("weights/encoder.blocks.23.mlp.0.weight") && !g.has_tensor("weights/encoder.blocks.24.mlp.0.weight");
        return medium ? kWhisperMediumKernels : "";
    }
    if (family == "granite") return kGraniteKernels;
    // Qwen3 ASR and Confucius4 R2T2: the audio encoder runs on the CPU and the language model's token steps on a program
    // of the language models' own set, which the engine finds by the decoder's shape (npu_lm_set.hpp): no set of the family
    if (family == "qwen3asr" || family == "confucius") return "";
    if (family == "cohere") {
        // Cohere Transcribe 2.0 Nano: 24 encoder layers at 768 (MLP 2304), a decoder at 1024
        const bool nano = dims("encoder.layers.0.self_attn.q_proj.weight") == std::vector<int64_t>{768, 768} &&
                          dims("encoder.layers.0.feed_forward1.gate_proj.weight") == std::vector<int64_t>{2304, 768} &&
                          dims("encoder.layers.23.norm_conv.weight").size() == 1 && !g.has_tensor("encoder.layers.24.norm_conv.weight") &&
                          dims("multi_modal_projector.linear.weight") == std::vector<int64_t>{1024, 768};
        return nano ? kCohereNanoKernels : "";
    }
    // the FastConformer models: each set is built for its model's sizes
    const auto layers = [&](size_t n) {
        return g.has_tensor("encoder.layers." + std::to_string(n - 1) + ".norm_out.weight") &&
               !g.has_tensor("encoder.layers." + std::to_string(n) + ".norm_out.weight");
    };
    if (family == "parakeet")
        return dims("encoder.layers.0.self_attn.q_proj.weight") == std::vector<int64_t>{1024, 1024} &&
                       dims("encoder.layers.0.feed_forward1.linear1.weight") == std::vector<int64_t>{4096, 1024} && layers(24) &&
                       dims("encoder_projector.weight") == std::vector<int64_t>{640, 1024}
                   ? kParakeetKernels : "";
    if (family == "canary")
        return dims("encoder.layers.0.self_attn.linear_q.weight") == std::vector<int64_t>{512, 512} &&
                       dims("encoder.layers.0.feed_forward1.linear1.weight") == std::vector<int64_t>{2048, 512} && layers(17) &&
                       dims("encoder_decoder_proj.weight") == std::vector<int64_t>{1024, 512}
                   ? kCanaryKernels : "";
    if (family == "cohere0326")
        return dims("encoder.layers.0.self_attn.linear_q.weight") == std::vector<int64_t>{1280, 1280} &&
                       dims("encoder.layers.0.feed_forward1.linear1.weight") == std::vector<int64_t>{5120, 1280} && layers(48) &&
                       dims("encoder_decoder_proj.weight") == std::vector<int64_t>{1024, 1280}
                   ? kCohere0326Kernels : "";
    return "";
}

bool is_model(const fs::path& path, fs::path* file, std::string* why) {
    std::error_code ec;
    fs::path f = path;
    if (fs::is_directory(path, ec)) {
        if (fs::exists(path / ModelFiles::kConfigFile, ec) || fs::exists(path / "bundle.json", ec)) return false;
        size_t n = 0;
        for (const auto& e : fs::directory_iterator(path, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".gguf") {
                f = e.path();
                ++n;
            }
        }
        if (n != 1) {
            if (why) *why = n == 0 ? "the folder has no GGUF file" : "the folder has more than one GGUF file";
            return false;
        }
    } else if (!fs::is_regular_file(path, ec)) {
        return false;
    }
    char magic[4] = {};
    {
        std::ifstream s(f, std::ios::binary);
        s.read(magic, 4);
        if (!s || std::memcmp(magic, "GGUF", 4) != 0) return false;
    }
    const gguf::File g(f, true);
    if (family_of(g, why).empty()) return false;
    if (file) *file = f;
    return true;
}

std::shared_ptr<const KernelStore> find_kernels(const std::string& family, const std::string& kernels_dir,
                                                std::string* why) {
    std::shared_ptr<const KernelStore> k;
    if (!kernels_dir.empty()) {
        k = folder_kernels(fs::u8path(kernels_dir));
    } else {
        k = embedded_kernels(family, why);
        if (!k) return nullptr;
    }
    if (!k->exists("flex_kernels.json") || !k->exists("model_bundle.json")) {
        *why = k->describe() + " has no flex_kernels.json or model_bundle.json";
        return nullptr;
    }
    const json m = k->json("flex_kernels.json");
    if (m.value("format", std::string()) != kFlexFormat || m.value("family", std::string()) != family ||
        !m.value("complete", false)) {
        *why = k->describe() + " is not a complete " + family + " kernel set";
        return nullptr;
    }
    return k;
}

// ---------------------------------------------------------------------------------------------------- Model

struct Model::Impl {
    std::unique_ptr<Engine> engine;
};

Model::Model(const fs::path& file, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
             const MakeTokenizer& make_tokenizer, Options options)
    : impl_(std::make_unique<Impl>()) {
    auto g = std::make_shared<const gguf::File>(file);
    std::string why;
    const std::string fam = family_of(*g, &why);
    if (fam.empty()) throw std::runtime_error("speech recognition: " + why);
    const char* cpu = std::getenv("STRIXFLOW_ASR_CPU");
    if (cpu && *cpu && std::strcmp(cpu, "0") != 0) options.cpu = true;
    if (options.cpu) kernels.reset();
    if (fam == "whisper") impl_->engine = make_whisper_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "granite") impl_->engine = make_granite_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "cohere") impl_->engine = make_cohere_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "qwen3asr" || fam == "confucius")
        impl_->engine = make_qwen3_engine(g, std::move(kernels), device, make_tokenizer, options, fam == "confucius");
    else if (fam == "mossdiarize") impl_->engine = make_moss_diarize_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "gigaam") impl_->engine = make_gigaam_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "granitespeech") impl_->engine = make_granite_speech_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "voxtral") impl_->engine = make_voxtral_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "higgs") impl_->engine = make_higgs_engine(g, std::move(kernels), device, make_tokenizer, options);
    else if (fam == "vibevoice") impl_->engine = make_vibevoice_asr_engine(g, std::move(kernels), device, make_tokenizer, options);
    else impl_->engine = make_fastconformer_engine(g, std::move(kernels), device, make_tokenizer, options, fam);
}

Model::~Model() = default;

const Info& Model::info() const { return impl_->engine->info(); }

bool Model::on_npu() const { return impl_->engine->npu() || impl_->engine->npu_steps(); }

bool Model::holds_npu() const { return impl_->engine->npu(); }

Result Model::transcribe(const Request& request, const Progress& progress) {
    if (request.samples == nullptr && request.count != 0) throw std::invalid_argument("no samples");
    if (request.rate <= 0) throw std::invalid_argument("the sample rate must be positive");
    const Info& in = info();
    if (request.translate && !(in.flags & kTranslate)) throw std::invalid_argument("the model does not translate");
    std::vector<float> audio(request.samples, request.samples + request.count);
    if (request.rate != in.sample_rate) audio = audio::resample_hann(audio, request.rate, in.sample_rate);
    Result r = impl_->engine->transcribe(audio, request, progress);
    return r;
}

}  // namespace open_diffusion::asr

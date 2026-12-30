// StrixFlow.cpp - the sf_* surface (StrixFlow.h).
// Built as a second target of FastFlowLM's own CMake project (see inject.cmake): flm's sources without main.cpp,
// server\, runner\ and pull\, plus this file and diffusion\. The checkout is our `strixflow` branch of FastFlowLM: a
// release tag and a small patch set (README, Build).
#include "StrixFlow.h"

#include "AutoModel/all_models.hpp"
#include "AutoModel/automodel.hpp"
#include "AutoModel/gemma4_12b_thought.hpp"
#include "AutoModel/model_backend.hpp"
#include "AutoModel/model_frontend.hpp"
#include "AutoModel/modeling_gemma4_12b.hpp"
#include "AutoModel/modeling_gemma4_moe.hpp"
#include "AutoModel/modeling_qwen3_asr.hpp"
#include "base64.hpp"
#include "lodepng/lodepng.h"
#include "cohere_asr/modeling_cohere_asr.hpp"
#include "whisper/modeling_whisper.hpp"
#include "diffusion/engine/engine.hpp"
#include "diffusion/engine/gguf_models.hpp"
#include "diffusion/engine/tensor_source.hpp"
#include "diffusion/engine/transformer_pack.hpp"
#include "diffusion/asr/asr.hpp"
#include "diffusion/common/gguf.hpp"
#include "diffusion/common/npu_lm_set.hpp"
#include "diffusion/common/npu_lock.hpp"
#include "diffusion/music/music.hpp"
#include "diffusion/music/music_acemusic_npu.hpp"
#include "diffusion/music/music_heartmula_npu.hpp"
#include "diffusion/music/music_yue2_npu.hpp"
#include "diffusion/speech/speech.hpp"
#include "diffusion/speech/speech_impl.hpp"
#include "diffusion/image/upscaler.hpp"
#include "flm_state_api.h"
#include "model_list.hpp"
#include "tokenizer/tokenizer.hpp"
#include "utils/npu_platform.hpp"
#include "utils/utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <windows.h>

#include "diffusion/common/read_ahead.hpp"

// The saved-state table each engine library exports (flm_state_api.h); an engine without one is not listed.
#define SF_STATE_LOOKUP(name) extern "C" const flm_state_api* name(void* engine)
SF_STATE_LOOKUP(gemma_npu_state_api);
SF_STATE_LOOKUP(gemma_text_npu_state_api);
SF_STATE_LOOKUP(gemma4_12b_npu_state_api);
SF_STATE_LOOKUP(gemma4_moe_npu_state_api);
SF_STATE_LOOKUP(gemma4e_npu_state_api);
SF_STATE_LOOKUP(gemma4e_dflash_state_api);
SF_STATE_LOOKUP(gemma4e_dflash_flash_state_api);
SF_STATE_LOOKUP(flint_npu_state_api);
SF_STATE_LOOKUP(gpt_oss_npu_state_api);
SF_STATE_LOOKUP(hy_mem_npu_state_api);
SF_STATE_LOOKUP(inkling2_npu_state_api);
SF_STATE_LOOKUP(lfm2_npu_state_api);
SF_STATE_LOOKUP(lfm3_npu_state_api);
SF_STATE_LOOKUP(llama_npu_state_api);
SF_STATE_LOOKUP(minicpm5_moe_npu_state_api);
SF_STATE_LOOKUP(minicpm_ocr_state_api);
SF_STATE_LOOKUP(minicpm_v_4_7_state_api);
SF_STATE_LOOKUP(minicpm_v_4_7_bf16_state_api);
SF_STATE_LOOKUP(minicpm_v_4_7_moe_state_api);
SF_STATE_LOOKUP(muse_glimmer_npu_state_api);
SF_STATE_LOOKUP(nanbeige_npu_state_api);
SF_STATE_LOOKUP(phi4_npu_state_api);
SF_STATE_LOOKUP(qwen2_npu_state_api);
SF_STATE_LOOKUP(qwen2vl_npu_state_api);
SF_STATE_LOOKUP(qwen3_npu_state_api);
SF_STATE_LOOKUP(qwen3vl_npu_state_api);
SF_STATE_LOOKUP(qwen3_5vl_state_api);
SF_STATE_LOOKUP(qwen3_6_moe_state_api);
SF_STATE_LOOKUP(qwen3_8mtp_state_api);
SF_STATE_LOOKUP(qwen4_moe_state_api);
SF_STATE_LOOKUP(sweep_next_edit_npu_state_api);
#undef SF_STATE_LOOKUP

namespace {

thread_local std::string g_last_error;

// The tokenizers library ends the process for a text that is not UTF-8: every text of a caller is checked before.
bool is_utf8(const std::string& text) {
    return text.empty() || MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0) != 0;
}

// A text's tokens for the models in one GGUF file (speech, speech recognition, music).
std::vector<int32_t> tokens_of(tokenizers::Tokenizer& tokenizer, const std::string& text) {
    if (!is_utf8(text)) throw std::invalid_argument("the text contains invalid UTF-8");
    const std::vector<int> ids = tokenizer.Encode(text);
    return {ids.begin(), ids.end()};
}

// Why no loader of this library takes a GGUF file (or a folder of exactly one and no bundle), "" when the path is not
// one: the reason of the reader whose model family the file is (speech, speech recognition, or the generation models:
// Stable Audio 3, ACE-Step 1.5 base, MOSS-SoundEffect v2), else what the file's header says it is. A file every
// reader turns away as "not mine" gets its architecture and family named.
// The GGUF file a path is (the file, or the one GGUF of a folder without a bundle), else empty
std::filesystem::path gguf_file_of(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path file = path;
    if (fs::is_directory(path, ec)) {
        if (fs::exists(path / open_diffusion::ModelFiles::kConfigFile, ec) || fs::exists(path / "bundle.json", ec)) return {};
        int n = 0;
        for (const auto& e : fs::directory_iterator(path, ec))
            if (e.is_regular_file(ec) && e.path().extension() == ".gguf") {
                file = e.path();
                ++n;
            }
        if (n != 1) return {};
    } else if (!fs::is_regular_file(path, ec)) {
        return {};
    }
    char magic[4] = {};
    std::ifstream s(file, std::ios::binary);
    s.read(magic, 4);
    return s && std::memcmp(magic, "GGUF", 4) == 0 ? file : fs::path();
}

// Why a GGUF file a reader takes cannot be loaded all the same, "" when it can: tensors quantized in a type gguf.hpp
// does not read (Q4_K and the other block quantizations but Q8_0). Integer and float64 tensors are let through (a
// model's index tables; the readers name a tensor they cannot use when they load it).
std::string gguf_unread(const std::filesystem::path& path) {
    const std::filesystem::path file = gguf_file_of(path);
    if (file.empty()) return "";
    static const std::map<uint32_t, const char*> names = {
        {2, "Q4_0"}, {3, "Q4_1"}, {6, "Q5_0"}, {7, "Q5_1"}, {9, "Q8_1"}, {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"},
        {14, "Q6_K"}, {15, "Q8_K"}, {16, "IQ2_XXS"}, {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {19, "IQ1_S"}, {20, "IQ4_NL"}, {21, "IQ3_S"},
        {22, "IQ2_S"}, {23, "IQ4_XS"}, {29, "IQ1_M"}, {34, "TQ1_0"}, {35, "TQ2_0"}, {39, "MXFP4"}};
    const open_diffusion::gguf::File g(file, true);
    std::map<uint32_t, size_t> count;
    std::string first;
    for (const std::string& n : g.tensor_names()) {
        const uint32_t t = g.tensor(n).type;
        const bool read = t == 0 || t == 1 || t == 2 || t == 8 || t == 30 || (t >= 24 && t <= 28);
        if (read) continue;
        if (count.empty()) first = n;
        ++count[t];
    }
    if (count.empty()) return "";
    std::string kinds;
    for (const auto& [t, c] : count) {
        const auto it = names.find(t);
        kinds += (kinds.empty() ? "" : ", ") + std::to_string(c) + " of " +
                 (it != names.end() ? std::string(it->second) + " (GGML type " + std::to_string(t) + ")" : "GGML type " + std::to_string(t));
    }
    return "its tensors are quantized in a type this library does not read (" + kinds + "; " + first +
           " the first): F32, F16, BF16, Q8_0 and Q4_0 are read, so take the model's Q8_0 (or F16 / BF16) file";
}

std::string gguf_refusal(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path file = path;
    if (fs::is_directory(path, ec)) {
        if (fs::exists(path / open_diffusion::ModelFiles::kConfigFile, ec) || fs::exists(path / "bundle.json", ec)) return "";
        int n = 0;
        for (const auto& e : fs::directory_iterator(path, ec))
            if (e.is_regular_file(ec) && e.path().extension() == ".gguf") {
                file = e.path();
                ++n;
            }
        if (n != 1) return "";
    } else if (!fs::is_regular_file(path, ec)) {
        return "";
    }
    {
        char magic[4] = {};
        std::ifstream s(file, std::ios::binary);
        s.read(magic, 4);
        if (!s || std::memcmp(magic, "GGUF", 4) != 0) return "";
    }
    std::string arch, fam;
    try {
        const open_diffusion::gguf::File g(file, true);
        arch = g.string_or("general.architecture", "");
        fam = g.string_or("audiocpp.model_spec.family", "");
    } catch (const std::exception& e) {
        return e.what();
    }
    // a reader's "not mine" (its family is another's): passed over for the reader whose family it is
    const auto not_mine = [](const std::string& w) {
        return w.empty() || w.rfind("it is not an", 0) == 0 || w.rfind("not an audio.cpp", 0) == 0 ||
               w.rfind("audio.cpp family ", 0) == 0 || w.rfind("the folder has", 0) == 0;
    };
    std::string why;
    const auto ask = [&](auto&& is_model) {
        std::string w;
        try {
            is_model(w);
        } catch (const std::exception& e) {
            w = e.what();
        }
        if (why.empty() && !not_mine(w)) why = w;
    };
    ask([&](std::string& w) { open_diffusion::speech::is_model(path, nullptr, &w); });
    ask([&](std::string& w) { open_diffusion::asr::is_model(path, nullptr, &w); });
    ask([&](std::string& w) { open_diffusion::music::is_model(path, nullptr, &w); });
    ask([&](std::string& w) { open_diffusion::gguf_models::is_model(path, nullptr, nullptr, &w); });
    if (why.empty()) {
        if (arch == "audiocpp")
            why = "it is audio.cpp's " + (fam.empty() ? std::string("GGUF file of no model family") : "\"" + fam + "\" model") +
                  ", which this library does not run";
        else
            why = "it is a GGUF file of " + (arch.empty() ? std::string("no named architecture") : "\"" + arch + "\"") +
                  ", not one of the models this library runs from a GGUF file";
    }
    return why;
}


int fail(int code, const std::string& message) {
    g_last_error = message;
    return code;
}

// One NPU job at a time across the processes that use this library: the lock of npu_lock.hpp, which the engines that
// run the NPU by token steps take themselves.
using open_diffusion::npu_lock;

// The language models that step on the NPU (npu_lm_set.hpp) open it as every model's load here does.
const bool g_lm_device = (open_diffusion::npu_lm::set_device([]() -> const flm_rt::device* {
                              return utils::require_npu_device(nullptr, "performance");
                          }),
                          true);

} // namespace

// The context at the end of a chat prompt, kept for the next turn to go back to (sf_chat_prefill): the length and
// sliding-window rings of the engine as a saved state without rows (the rows before it stay in the engine), and what
// FastFlowLM tracked of the conversation there.
struct turn_point_t {
    const flm_state_api* api = nullptr;
    flm_state* state = nullptr;
    std::vector<int> history;
    std::optional<std::vector<prompt_media_t>> media;

    turn_point_t() = default;
    turn_point_t(const turn_point_t&) = delete;
    turn_point_t& operator=(const turn_point_t&) = delete;
    ~turn_point_t() { drop(); }

    bool valid() const { return state != nullptr; }

    void drop() {
        if (state != nullptr) api->state_free(state);
        state = nullptr;
        history.clear();
        media.reset();
    }
};

// AutoModel keeps tokenizer, engine and sizes protected; the host_* accessors are the patch our FastFlowLM branch
// adds to it (README, Build).
struct sf_model {
    flm::frontend::FrontendPtr frontend;
    std::string model_path;
    nlohmann::json model_info;
    int max_prefill_len = 0;
    const flm_state_api* state_api = nullptr;
    buffer<bf16> logits; // the row the last prefill / decode returned
    std::vector<int32_t> preamble; // the tokens sf_chat_prefill ran after the prompt
    bool chat_mode = false;        // FastFlowLM tracks the conversation: sf_decode keeps its history in step
    bool restore_valid = false;    // the engine checkpoint belongs to the conversation FastFlowLM tracks
    turn_point_t turn;             // where the next chat turn goes back to (Gemma 4 12B and 26B A4B); freed before the frontend

    AutoModel& model() { return *frontend; }
    causal_lm* engine() { return model().host_engine(); }
    Tokenizer* tokenizer() { return model().host_tokenizer(); }
    uint32_t& capacity() { return model().host_max_length(); }
    flm::backend::ModelBackend* backend() { return model().host_backend(); }
};

struct sf_saved_state {
    const flm_state_api* api = nullptr;
    flm_state* state = nullptr;
    // What FastFlowLM tracked of the conversation when the state was read, put back with it
    std::vector<int> history;
    std::optional<std::vector<prompt_media_t>> media;
    uint32_t total_tokens = 0;
    bool chat_mode = false;
};

// A speech recognition model with an engine of its own: Whisper, or Cohere Transcribe (the family of its
// model_list.json entry says which).
struct sf_whisper {
    std::unique_ptr<Whisper> engine;
    std::unique_ptr<CohereASR> cohere;
};

// A tokenizer read from a file of any name: FastFlowLM's Tokenizer opens <folder>\tokenizer.json only. It encodes as
// Tokenizer::encode does, through the library under it (tokenizers-cpp, from the file's bytes).
struct NamedTokenizer {
    explicit NamedTokenizer(const std::filesystem::path& file) {
        std::ifstream f(file, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + file.string());
        const std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        impl = tokenizers::Tokenizer::FromBlobJSON(json);
    }
    std::vector<int> encode(const std::string& text) { return impl->Encode(text); }
    std::unique_ptr<tokenizers::Tokenizer> impl;
};

struct sf_image {
    std::unique_ptr<Tokenizer> tokenizer;
    std::unique_ptr<NamedTokenizer> t5;     // a model with its own text encoder (Anima): its second tokenizer
    std::unique_ptr<open_diffusion::Engine> engine;
    std::unique_ptr<open_diffusion::speech::Model> speech;   // a speech model (no engine): interface 14
    std::unique_ptr<open_diffusion::asr::Model> asr;         // a speech recognizer of our own: interface 14
    std::unique_ptr<open_diffusion::music::Model> music;     // a music model with a language model, on the CPU: interface 14
};

namespace {

// The refusal of an engine call for a handle without an engine: its kind and the functions it takes.
std::string no_engine(const sf_image& h) {
    if (h.asr) return "The model is a speech recognizer: sf_asr_*";
    if (h.music) return "The model is a music model: sf_audio_*";
    return "The model is a speech model: sf_speech_*";
}

}  // namespace

// An image upscaler (RRDBNet) on the NPU: diffusion\image\upscaler.hpp.
struct sf_upscaler {
    std::unique_ptr<open_diffusion::Upscaler> upscaler;
};

namespace {

// What is known of a family: the saved-state lookup of the engine it is registered with (FastFlowLM's
// builtin_backends.cpp) and whether that engine keeps its rows through update_max_length.
// The state lookup is chosen by family, never by trying each: a lookup is only handed an engine of its own library.
// In place is true only for a family whose engine was run and kept its rows (harness `survey`, FastFlowLM 1.0.15).
// It is false for:
//   gemma4e, gemma4e-dflash, minicpm5, hy-memory         crash in update_max_length
//   gpt-oss, gemma3-text                                 clear the context
//   the flash and single-turn families (sweep-next-edit) fixed context
//   draft variants (qwen3.5-dflash2, lfm3-dspark, ...), minicpm-v-4.7-moe   not run
//   FastFlowLM 1.0.17's gemma4-moe, flint1.1, muse-glimmer1.5   not run (18 to 24 GB each)
// Bonsai's engine exports no state table: it is not listed, so its context neither grows nor is saved.
struct llm_family_t {
    const char* family;
    const flm_state_api* (*state_api)(void*);
    bool resize_in_place;
};

const llm_family_t* find_llm_family(const nlohmann::json& model_info) {
    static const llm_family_t families[] = {
        {"llama3", llama_npu_state_api, true},
        {"deepseek-r1", llama_npu_state_api, true},
        {"deepseek-r1-0528", qwen3_npu_state_api, true},
        {"qwen2", qwen2_npu_state_api, true},
        {"qwen2vl", qwen2vl_npu_state_api, true},
        {"qwen3", qwen3_npu_state_api, true},
        {"qwen3-it", qwen3_npu_state_api, true},
        {"qwen3-tk", qwen3_npu_state_api, true},
        {"qwen3vl", qwen3vl_npu_state_api, true},
        {"qwen3.5", qwen3_5vl_state_api, true},
        {"qwen3.5-dflash2", qwen3_5vl_state_api, false},
        {"ornith1.5", qwen3_5vl_state_api, true},   // survey, FastFlowLM 1.0.17
        {"ornith1.5-dflash", qwen3_5vl_state_api, false},
        {"minicpm-v-4.7", minicpm_v_4_7_state_api, true},
        {"minicpm-ocr", minicpm_ocr_state_api, true},
        {"minicpm-v-4.7-moe", minicpm_v_4_7_moe_state_api, false},
        {"minicpm-v-4.7-bf16", minicpm_v_4_7_bf16_state_api, true},
        {"qwen3.6-moe", qwen3_6_moe_state_api, true},
        {"qwen3.8-mtp", qwen3_8mtp_state_api, true},
        {"qwen3.8-dflash2", qwen3_8mtp_state_api, false},
        {"gemma3", gemma_npu_state_api, true},
        {"gemma3-text", gemma_text_npu_state_api, false},
        {"gemma4e", gemma4e_npu_state_api, false},
        {"gemma4e-dflash", gemma4e_dflash_state_api, false},
        {"gemma4e-dflash-flash", gemma4e_dflash_flash_state_api, false},
        {"gemma4-12b", gemma4_12b_npu_state_api, true},
        {"gemma4-moe", gemma4_moe_npu_state_api, false},
        {"hy-memory", hy_mem_npu_state_api, false},
        {"inkling-2", inkling2_npu_state_api, true},
        {"inkling-2-dflash2", inkling2_npu_state_api, false},
        {"gpt-oss", gpt_oss_npu_state_api, false},
        {"lfm2", lfm2_npu_state_api, true},
        {"lfm2.5-tk", lfm2_npu_state_api, true},
        {"lfm3", lfm3_npu_state_api, true},
        {"lfm3-dspark", lfm3_npu_state_api, false},
        {"minicpm5", minicpm5_moe_npu_state_api, false},
        {"flint1.1", flint_npu_state_api, false},
        {"muse-glimmer1.5", muse_glimmer_npu_state_api, false},
        {"muse-glimmer1.5-dflash2", muse_glimmer_npu_state_api, false},
        {"qwen4", qwen4_moe_state_api, true},
        {"qwen4-dflash2", qwen4_moe_state_api, false},
        {"nanbeige", nanbeige_npu_state_api, true},
        {"phi4", phi4_npu_state_api, true},
        {"sweep-next-edit", sweep_next_edit_npu_state_api, false},
    };
    std::string family;
    try {
        family = model_info.at("details").at("family").get<std::string>();
    } catch (...) {
        return nullptr;
    }
    for (const llm_family_t& entry : families) {
        if (family == entry.family) return &entry;
    }
    return nullptr;
}

const flm_state_api* find_state_api(const nlohmann::json& model_info, causal_lm* engine) {
    const llm_family_t* family = find_llm_family(model_info);
    return family != nullptr ? family->state_api(engine) : nullptr;
}

// Names the first of the files that is missing from a model folder. flm calls exit(1) for a missing file while
// loading; checked first so the caller gets an error instead.
bool find_missing_file(const std::string& model_path, std::initializer_list<const char*> names, std::string& problem) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(model_path, ec)) {
        problem = "Model folder not found: " + model_path;
        return true;
    }
    for (const char* name : names) {
        if (!fs::is_regular_file(fs::path(model_path) / name, ec)) {
            problem = "Missing " + (fs::path(model_path) / name).string();
            return true;
        }
    }
    return false;
}

// The files and tokenizer settings a language model needs, flm exits without them.
bool check_model_files(const std::string& model_path, std::string& problem) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (find_missing_file(model_path, {"tokenizer_config.json", "tokenizer.json", "config.json"}, problem)) return false;
    const fs::path root(model_path);
    const fs::path config = root / "tokenizer_config.json";
    try {
        std::ifstream stream(config, std::ios::in | std::ios::binary);
        const nlohmann::json parsed = nlohmann::json::parse(stream);
        if (!fs::is_regular_file(root / "chat_template.jinja", ec) && !parsed.contains("chat_template")) {
            problem = "No chat_template.jinja and no chat_template in tokenizer_config.json";
            return false;
        }
        if (!parsed.contains("eos_token") || parsed["eos_token"].is_null()) {
            problem = "eos_token is null in tokenizer_config.json";
            return false;
        }
        // Not checked: a bos_token without bos_token_id. Gemma 4 packages omit it (the backend supplies the id),
        // so only the load itself can tell; for any other family flm still exits there.
        if (!parsed.contains("eos_token_id") || !parsed["eos_token_id"].is_array()) {
            problem = "eos_token_id is missing or not an array in tokenizer_config.json";
            return false;
        }
    } catch (const std::exception& e) {
        problem = std::string("tokenizer_config.json: ") + e.what();
        return false;
    }
    return true;
}

int finish_load(std::unique_ptr<sf_model> handle, int context_length, sf_model** out) {
    std::string problem;
    if (!check_model_files(handle->model_path, problem)) return fail(SF_ERR_LOAD, problem);
    const std::string family = handle->model_info.at("details").at("family").get<std::string>();
    const auto selection = flm::backend::resolve_model_backend(handle->model_info, "");
    const auto traits = flm::backend::BackendRegistry::instance().traits(family, selection.backend, selection.provider);
    flm_rt::device* device = prepare_backend_device(traits, [] { return utils::require_npu_device(nullptr, "performance"); });
    handle->frontend = flm::frontend::FrontendRegistry::instance().create(
        family, device, handle->model_info.value("frontend_provider", ""));
    // No prefix slots: they keep copies of whole contexts in host memory. The conversation is resumed from the
    // engine's own checkpoint, and the caller moves it with sf_state_save / sf_state_load.
    handle->frontend->set_prefix_limits(-1, 0);
    const open_diffusion::ReadAhead ahead(handle->model_path, ".q4nx", "model.q4nx");
    handle->frontend->load_model(handle->model_path, handle->model_info, context_length > 0 ? context_length : -1, false, "");
    if (handle->engine() == nullptr) return fail(SF_ERR_LOAD, "The model loaded without an engine");
    try {
        handle->max_prefill_len = handle->model_info.at("max_prefill_len").get<int>();
    } catch (...) {
        handle->max_prefill_len = 4096;
    }
    handle->state_api = find_state_api(handle->model_info, handle->engine());
    *out = handle.release();
    return SF_OK;
}

// An error with the code its call returns, whatever code guarded() was given.
struct api_error : std::runtime_error {
    int code;
    api_error(int error_code, const std::string& message) : std::runtime_error(message), code(error_code) {}
};

// Throws SF_ERR_ARGUMENT with `problem` unless it is empty.
void check_argument(const std::string& problem) {
    if (!problem.empty()) throw api_error(SF_ERR_ARGUMENT, problem);
}

// Throws SF_ERR_ARGUMENT for a caller's text (or NULL) that is not UTF-8.
void check_text(const char* text) {
    if (text != nullptr && !is_utf8(text)) throw api_error(SF_ERR_ARGUMENT, "The text contains invalid UTF-8");
}

// The model's engine; SF_ERR_LOAD when it has none (an sf_engine_recreate that failed left the handle without one).
causal_lm* live_engine(sf_model* model) {
    causal_lm* engine = model->engine();
    if (engine == nullptr) throw api_error(SF_ERR_LOAD, "The model has no engine (sf_engine_recreate failed): load it again");
    return engine;
}

template <typename Fn>
int guarded(int error_code, Fn&& fn) {
    try {
        return fn();
    } catch (const api_error& e) {
        return fail(e.code, e.what());
    } catch (const std::exception& e) {
        return fail(error_code, e.what());
    } catch (...) {
        return fail(error_code, "Unknown C++ exception");
    }
}

// The size of a result goes to *count (in elements); SF_ERR_BUFFER when the caller's buffer holds fewer, else SF_OK.
int check_buffer(size_t needed, const void* buffer, int* count) {
    if (count == nullptr) return fail(SF_ERR_ARGUMENT, "count is null");
    // a count is an int: a larger result is not one call's
    if (needed > static_cast<size_t>(std::numeric_limits<int>::max()))
        return fail(SF_ERR_ARGUMENT, "The result is too large for one call");
    const int capacity = *count;
    *count = static_cast<int>(needed);
    // an empty result needs no buffer (C#'s fixed on an empty array gives NULL)
    if (capacity < static_cast<int>(needed) || (needed > 0 && buffer == nullptr)) return fail(SF_ERR_BUFFER, "Buffer too small");
    return SF_OK;
}

int copy_out(const std::string& text, char* buffer, int* count) {
    if (const int rc = check_buffer(text.size(), buffer, count)) return rc;
    std::memcpy(buffer, text.data(), text.size());
    return SF_OK;
}

template <typename T>
int copy_out(const std::vector<T>& values, int32_t* buffer, int* count) {
    if (const int rc = check_buffer(values.size(), buffer, count)) return rc;
    for (size_t i = 0; i < values.size(); i++) buffer[i] = static_cast<int32_t>(values[i]);
    return SF_OK;
}

int publish_logits(sf_model* model, buffer<bf16>&& row, const uint16_t** logits, int* n_logits) {
    model->logits = std::move(row);
    if (logits != nullptr) *logits = reinterpret_cast<const uint16_t*>(model->logits.data());
    if (n_logits != nullptr) *n_logits = static_cast<int>(model->logits.size());
    return SF_OK;
}

// Some frontends leave the last tokens of the rendered prompt out of the prefill and feed them when generation
// starts (a thinking preamble). Returns how many: the rendered prompt minus that many tokens ends as the history does.
int find_trimmed_tail(const std::vector<int>& history, const std::vector<int>& rendered) {
    const int rendered_size = static_cast<int>(rendered.size());
    const int history_size = static_cast<int>(history.size());
    for (int trimmed = 0; trimmed <= 8; trimmed++) {
        const int window = std::min({6, rendered_size - trimmed, history_size});
        if (window <= 0) break;
        if (std::equal(rendered.end() - trimmed - window, rendered.end() - trimmed, history.end() - window)) return trimmed;
    }
    return 0;
}

// Gemma 4 12B and 26B A4B: their generate() opens every reply with the thought channel when thinking is off (empty, as
// the template writes it), after a tool result too, where the prompt does not end with it. The next turn's prompt
// leaves it out, and a reply's thought as well, so the context after a reply is never a prefix of the next prompt.
bool opens_thought_channel(AutoModel& frontend) {
    return dynamic_cast<Gemma4_12B*>(&frontend) != nullptr || dynamic_cast<Gemma4_Moe*>(&frontend) != nullptr;
}

// The media of a history that lie within its first `length` tokens.
std::vector<prompt_media_t> media_within(const std::optional<std::vector<prompt_media_t>>& media, size_t length) {
    std::vector<prompt_media_t> within;
    if (media) {
        for (const prompt_media_t& m : *media) {
            if (m.end <= length) within.push_back(m);
        }
    }
    return within;
}

bool same_media(const std::vector<prompt_media_t>& a, const std::vector<prompt_media_t>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const prompt_media_t& x, const prompt_media_t& y) {
        return x.kind == y.kind && x.begin == y.begin && x.end == y.end && x.hash == y.hash;
    });
}

// Keeps the context as it is at the end of a prompt (model->turn), before the reply is generated. No point without a
// state table: the next turn then prefills as the frontend decides.
void take_turn_point(sf_model* model) {
    turn_point_t& point = model->turn;
    point.drop();
    const flm_state_api* api = model->state_api;
    if (api == nullptr) return;
    causal_lm* engine = model->engine();
    const int length = engine->get_current_context_length();
    flm_state* state = api->state_new(engine);
    if (state == nullptr) return;
    // No rows: the ones before the point stay in the engine as long as the conversation runs on from it
    if (api->state_read(engine, state, length) != length) {
        api->state_free(state);
        return;
    }
    point.api = api;
    point.state = state;
    point.history = model->model().host_token_history();
    point.media = model->model().host_history_media();
}

// Puts the context back to the end of the last prompt (model->turn) when the engine still holds that conversation up
// to there, its reply after it. Returns whether it did; the point is used once.
bool return_to_turn_point(sf_model* model) {
    turn_point_t& point = model->turn;
    if (!point.valid()) return false;
    AutoModel& frontend = model->model();
    causal_lm* engine = model->engine();
    std::vector<int>& history = frontend.host_token_history();
    const size_t length = point.history.size();
    // The same conversation: a state loaded or a context grown since keeps it, anything else does not
    const bool held = history.size() >= length && std::equal(point.history.begin(), point.history.end(), history.begin()) &&
                      static_cast<size_t>(engine->get_current_context_length()) >= length &&
                      same_media(media_within(point.media, length), media_within(frontend.host_history_media(), length));
    if (!held) {
        point.drop();
        return false;
    }
    const int written = point.api->state_write(engine, point.state);
    if (written != static_cast<int>(length)) {
        // The engine's rows are not known now
        point.drop();
        frontend.clear_context();
        return false;
    }
    history = point.history;
    frontend.host_history_media() = point.media;
    frontend.host_total_tokens() = static_cast<uint32_t>(written);
    model->logits = buffer<bf16>();
    point.drop();
    return true;
}

// The prompt of an image as its model reads it: the bundle's template around the text, tokenized as written (the
// template has its own special tokens). Not cut at the model's limit. Tok: Tokenizer or NamedTokenizer.
template <typename Tok>
std::vector<int> templated_ids(Tok& tokenizer, const std::string& prompt_template, const std::string& prompt) {
    static const std::string slot = "{prompt}";
    const size_t at = prompt_template.find(slot);
    if (at == std::string::npos) throw std::runtime_error("The model's prompt template has no {prompt}");
    return tokenizer.encode(prompt_template.substr(0, at) + prompt + prompt_template.substr(at + slot.size()));
}

// A prompt's ids for one of the two tokenizers ("qwen" or "t5") of a model that reads_t5() (Anima): its template,
// its empty-prompt token for an empty prompt, then its end token.
template <typename Tok>
std::vector<int32_t> dual_tokenizer_ids(Tok& tokenizer, open_diffusion::Engine& engine, const std::string& which,
                              const std::string& prompt) {
    const std::vector<int> ids = templated_ids(tokenizer, engine.text_template(which), prompt);
    std::vector<int32_t> out(ids.begin(), ids.end());
    // an empty prompt (a negative one mostly): the model's own token for it
    if (const int empty = engine.text_entry().value(which + "_empty", -1); out.empty() && empty >= 0) out.push_back(empty);
    const int eos = engine.text_eos(which);
    if (eos >= 0) out.push_back(eos);
    return out;
}

std::string join_sizes(const std::vector<int>& sizes) {
    std::string text;
    for (int size : sizes) text += (text.empty() ? "" : ", ") + std::to_string(size);
    return text.empty() ? "none" : text;
}

// The image calls take an image model's handle only: SF_ERR_UNSUPPORTED for a song's or a video's.
void check_image_model(const open_diffusion::Engine& engine) {
    if (engine.is_audio()) throw api_error(SF_ERR_UNSUPPORTED, "The model makes songs (sf_audio_generate)");
    if (engine.is_video()) throw api_error(SF_ERR_UNSUPPORTED, "The model makes videos (sf_video_generate)");
}

// Makes width x height the engine's current image: a square size with whole kernels as it is, any other size
// in a token bucket. Throws with what the model supports.
void select_image(open_diffusion::Engine& engine, int width, int height, int steps, int refs) {
    const bool edit = refs > 0;
    const std::vector<int> sizes = edit ? engine.edit_sizes() : engine.sizes();
    if (refs <= 1 && width == height && std::find(sizes.begin(), sizes.end(), width) != sizes.end()) {
        engine.select(width, steps, edit);
        return;
    }
    if (!engine.flexible())
        throw std::runtime_error("Unsupported size " + std::to_string(width) + " x " + std::to_string(height) +
                                 " (square: " + join_sizes(sizes) + ")");
    engine.select_size(width, height, steps, refs);
}

// The stage a phase of the engine is reported as; conditioning is part of reading the prompt.
const char* image_stage(const std::string& phase) {
    if (phase == "cond" || phase == "text") return "text";
    if (phase == "encode") return "encode";
    if (phase == "step") return "step";
    if (phase == "vae") return "decode";
    return nullptr;
}

// A template's {name} placeholders replaced in one pass, as Python's str.format does it: the values are put in as
// they are, never scanned again; a name without a value stays as it was.
std::string fill_template(const std::string& templ, const std::vector<std::pair<std::string, std::string>>& values) {
    std::string out;
    for (size_t i = 0; i < templ.size();) {
        bool done = false;
        if (templ[i] == '{') {
            for (const auto& [name, value] : values)
                if (templ.compare(i, name.size() + 2, "{" + name + "}") == 0) {
                    out += value;
                    i += name.size() + 2;
                    done = true;
                    break;
                }
        }
        if (!done) out += templ[i++];
    }
    return out;
}

bool blank(const char* s) {
    if (s == nullptr) return true;
    for (; *s; ++s)
        if (!std::isspace(static_cast<unsigned char>(*s))) return false;
    return true;
}

// An ACE-Step task's instruction (pipeline_ace_step.py TASK_INSTRUCTIONS and _get_task_instruction): the track names
// upper case, a complete's classes joined by " | " (track: '|' or ',' separated). text2music's is the bundle's.
std::string acestep_instruction(int task, const char* track, const std::string& text2music) {
    std::vector<std::string> names;
    std::string cur;
    const std::string t = track != nullptr ? track : "";
    for (size_t i = 0; i <= t.size(); ++i) {
        const char c = i < t.size() ? t[i] : '|';
        if (c == '|' || c == ',') {
            const size_t a = cur.find_first_not_of(" \t"), b = cur.find_last_not_of(" \t");
            if (a != std::string::npos) names.push_back(cur.substr(a, b - a + 1));
            cur.clear();
        } else {
            cur += static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
        }
    }
    std::string joined;
    for (size_t i = 0; i < names.size(); ++i) joined += (i ? " | " : "") + names[i];
    switch (task) {
    case SF_AUDIO_REPAINT: return "Repaint the mask area based on the given conditions:";
    case SF_AUDIO_COVER: return "Generate audio semantic tokens based on the given conditions:";
    case SF_AUDIO_EXTRACT:
        return names.empty() ? "Extract the track from the audio:" : "Extract the " + names.front() + " track from the audio:";
    case SF_AUDIO_LEGO:
        return names.empty() ? "Generate the track based on the audio context:"
                             : "Generate the " + names.front() + " track based on the audio context:";
    case SF_AUDIO_COMPLETE:
        return names.empty() ? "Complete the input track:" : "Complete the input track with " + joined + ":";
    default: return text2music;
    }
}

// An ACE-Step string's ids as the pipeline's tokenizer(text, truncation=True, max_length) gives them: the text's
// tokens (its <|endoftext|> is the special token) cut to max_tokens - 1, then the post-processor's eos_id.
std::vector<int32_t> acestep_text_ids(Tokenizer& tokenizer, const std::string& text, size_t max_tokens, int eos_id) {
    std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() > max_tokens - 1) ids.resize(max_tokens - 1);
    ids.push_back(eos_id);
    return std::vector<int32_t>(ids.begin(), ids.end());
}

// The ids of a model with one tokenizer and its own text path (MOSS-Image, Ideogram, MiniMax-H3 and H3-Video,
// LTX-2.5): the template's head and the text, cut to leave room for the template's tail. MOSS-Image's chat template
// trims the text (jinja's |trim), Ideogram's f-string does not; LTX-2.5's head is its <bos>. False: the template has
// no {prompt}.
// cut false: the text whole, as sf_image_tokenize counts it. edit: the request has references, whose model may end
// the prompt otherwise (Ideogram 4.6: the user turn alone, the bundle's edit_suffix_ids).
bool single_tokenizer_ids(Tokenizer& tokenizer, open_diffusion::Engine& engine, const char* prompt,
                          std::vector<int32_t>& out, bool cut, bool edit) {
    const std::string templ = engine.text_template("qwen");
    const size_t at = templ.find("{prompt}");
    if (at == std::string::npos) return false;
    std::string text = prompt;
    if (engine.text_trim()) {
        const char* space = " \t\n\r\f\v";
        text.erase(0, std::min(text.size(), text.find_first_not_of(space)));
        text.erase(text.find_last_not_of(space) + 1);
    }
    std::vector<int> ids = tokenizer.encode(templ.substr(0, at) + text);
    // a prompt with no tokens (MiniMax-H3's raw text): the model's own ids for it
    if (ids.empty() && engine.text_entry().contains("empty_ids"))
        ids = engine.text_entry().at("empty_ids").get<std::vector<int>>();
    const std::vector<int> tail = edit && engine.text_entry().contains("edit_suffix_ids")
                                      ? engine.prompt_suffix_ids(true)
                                      : tokenizer.encode(templ.substr(at + 8));
    const size_t keep = static_cast<size_t>(engine.max_tokens()) - tail.size();
    if (cut && ids.size() > keep) ids.resize(keep);
    ids.insert(ids.end(), tail.begin(), tail.end());
    out.assign(ids.begin(), ids.end());
    return true;
}

// The ids an image model reads a prompt as: with a CPU text encoder of one tokenizer, single_tokenizer_ids(); of two
// (Anima), the T5 tokenizer's (the Qwen ids: encoder_id_pair()); else the tokens of its template. cut: at the model's
// limit, as generation reads them; else whole, as sf_image_tokenize counts them. One rule for both, so the count shown
// is the count run. edit: the request has references (a function of the request, not of the engine's selection).
std::vector<int32_t> prompt_ids(sf_image& image, const char* prompt, bool cut, bool edit) {
    open_diffusion::Engine& engine = *image.engine;
    const size_t most = static_cast<size_t>(engine.max_tokens());
    if (engine.reads_text() && !engine.reads_t5()) {
        std::vector<int32_t> ids;
        if (!single_tokenizer_ids(*image.tokenizer, engine, prompt, ids, cut, edit))
            throw api_error(SF_ERR_LOAD, "The model's prompt template has no {prompt}");
        return ids;
    }
    if (engine.reads_text()) {
        if (!image.t5) throw api_error(SF_ERR_LOAD, "The model has no tokenizer_t5.json");
        // the context has max_tokens rows: a longer prompt is cut there
        std::vector<int32_t> ids = dual_tokenizer_ids(*image.t5, engine, "t5", prompt);
        if (cut && ids.size() > most) ids.resize(most);
        return ids;
    }
    std::vector<int> ids;
    if (edit && engine.edit_prompt_alone()) {
        // Qwen-Image 2.1's edit: the prompt alone (" " for none, as the pipeline has it), which the engine puts after
        // the pictures in its template (and cuts to the room it leaves)
        ids = image.tokenizer->encode(blank(prompt) ? std::string(" ") : std::string(prompt));
        if (cut && ids.size() > most) ids.resize(most);
        return std::vector<int32_t>(ids.begin(), ids.end());
    }
    const std::vector<int> suffix = engine.prompt_suffix_ids(edit);
    if (!suffix.empty()) {
        // the prefix tokenized with the text, cut to leave room for the suffix ids
        ids = image.tokenizer->encode(engine.prompt_prefix() + prompt);
        if (cut && ids.size() > most - suffix.size()) ids.resize(most - suffix.size());
        ids.insert(ids.end(), suffix.begin(), suffix.end());
    } else {
        ids = templated_ids(*image.tokenizer, engine.prompt_template(), prompt);
        if (cut && ids.size() > most) ids.resize(most);
    }
    return std::vector<int32_t>(ids.begin(), ids.end());
}

// A request's sampling for the engine's next selection. Throws SF_ERR_ARGUMENT for what the model cannot do.
void set_sampling(open_diffusion::Engine& engine, const sf_sampling& s) {
    const open_diffusion::Engine::Sampling sampling{s.guidance, s.sampler, s.scheduler};
    check_argument(engine.sampling_problem(sampling));
    engine.set_sampling(sampling);
}

// The negative prompt of a guided request: the caller's, else the model's own.
std::string negative_prompt(open_diffusion::Engine& engine, const sf_sampling& s) {
    return blank(s.negative_utf8) ? engine.default_negative() : std::string(s.negative_utf8);
}

// Runs set_prompt for every condition of the request: the negative prompt's when it is guided, then the prompt's.
template <typename Fn>
void set_conditions(open_diffusion::Engine& engine, const char* prompt, const sf_sampling& s, Fn&& set_prompt) {
    check_text(prompt);
    check_text(s.negative_utf8);
    if (engine.guidance() != 1.f) {
        engine.condition(1);
        set_prompt(negative_prompt(engine, s).c_str());
    }
    engine.condition(0);
    set_prompt(prompt);
}

// A prompt's ids for a model that reads it through a text encoder of its own (Engine::reads_text), cut at its limit:
// the encoder's, and with them the ids of Anima's second tokenizer.
std::pair<std::vector<int32_t>, std::vector<int32_t>> encoder_id_pair(sf_image& image, const char* prompt, bool edit) {
    open_diffusion::Engine& engine = *image.engine;
    std::vector<int32_t> ids = prompt_ids(image, prompt, true, edit);
    if (engine.reads_t5()) return {dual_tokenizer_ids(*image.tokenizer, engine, "qwen", prompt), std::move(ids)};
    return {std::move(ids), {}};
}

// Makes the engine's current condition an image model's reading of `prompt`, cut at its limit (the engine pads it).
// edit: the request has references.
void set_prompt_condition(sf_image& image, const char* prompt, bool edit) {
    open_diffusion::Engine& engine = *image.engine;
    if (engine.reads_text()) {
        const auto ids = encoder_id_pair(image, prompt, edit);
        engine.set_text(ids.first, ids.second);
        return;
    }
    const std::vector<int32_t> ids = prompt_ids(image, prompt, true, edit);
    engine.set_tokens(std::vector<int64_t>(ids.begin(), ids.end()));
}

// Reads a request's prompts through a text encoder on the CPU, before the NPU is taken (seconds of CPU, during
// which other models' calls run) and, in low memory mode, before the model's weights are loaded. A prompt the
// model read last time is not read again. False: the callback cancelled the run. Nothing for a model whose text
// encoder is the NPU's. edit: the request has references.
bool encode_prompts(sf_image& image, const char* prompt, const sf_sampling& s, bool edit,
                    sf_image_progress_callback on_progress, void* user) {
    open_diffusion::Engine& engine = *image.engine;
    if (!engine.reads_text()) return true;
    if (on_progress != nullptr && on_progress("text", 0, 0, user) != 0) return false;
    set_conditions(engine, prompt, s, [&](const char* text) {
        const auto ids = encoder_id_pair(image, text, edit);
        engine.encode_text(ids.first, ids.second);
    });
    return true;
}

// Low memory mode: lets go of what a call loaded when the call ends, however it ends.
struct release_after {
    open_diffusion::Engine& engine;
    ~release_after() {
        try {
            engine.release();
        } catch (...) {
        }
    }
};

// Runs the engine's selection, the NPU yielded between phases (nothing is in flight then: a call of another process
// runs there). Every step is reported, the decoder's progress too when decoder_progress (thousandths: a video's
// decoder takes most of a minute, and the callback can cancel it), any other stage once. False: the callback
// cancelled the run.
bool run_engine(open_diffusion::Engine& engine, npu_lock& lock, sf_image_progress_callback on_progress, void* user,
                bool decoder_progress = false);

// A music model with a language model (HeartMuLa: diffusion\music\music.hpp); its parts on the NPU take the NPU lock
// themselves. The caption is its tags, lyrics_utf8 its lyrics, seconds the most it makes (0: the model's default; the
// song ends earlier when the model ends it), steps its codec's flow steps, sampling.guidance its language model's
// guidance (0: the model's). The buffer rule's count is the most the request makes; on SF_OK *count is the floats made.
// Language, bpm, key, time signature, the negative prompt and the tasks from audio are not read (SF_AUDIO_TEXT only).
int music_generate(open_diffusion::music::Model& model, const sf_audio_request& request, sf_image_progress_callback on_progress,
                   void* user, float* samples, int* count) {
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::music::Request r;
        r.caption = request.caption_utf8 != nullptr ? request.caption_utf8 : "";
        r.lyrics = request.lyrics_utf8 != nullptr ? request.lyrics_utf8 : "";
        r.language = request.language != nullptr ? request.language : "";
        r.seconds = request.seconds;
        r.steps = request.steps;
        r.seed = request.seed;
        r.guidance = request.sampling.guidance;
        r.task = request.task;
        // YuE2 (new in interface 14) reads track_utf8 as its planning route; no other music model reads it
        if (model.info().model == "yue2" && request.track_utf8 != nullptr) r.route = request.track_utf8;
        size_t bound = 0;
        try {
            bound = model.bound(r);
        } catch (const std::invalid_argument& e) {
            return fail(SF_ERR_ARGUMENT, e.what());
        }
        const int capacity = *count;
        if (const int rc = check_buffer(bound, samples, count)) return rc;
        std::vector<float> pcm;
        try {
            // no lock here: a model with parts on the NPU (the token steps, YuE2's acoustic stage, HeartMuLa's flow) takes it
            // for each step and each evaluation itself, so a chat in another process gets its tokens beside a song
            pcm = model.generate(r, [&](const char* stage, int index, int total) {
                return on_progress == nullptr || on_progress(stage, index, total, user) == 0;
            });
        } catch (const open_diffusion::Cancelled&) {
            return fail(SF_ERR_CANCELLED, "The song was cancelled");
        } catch (const std::invalid_argument& e) {
            return fail(SF_ERR_ARGUMENT, e.what());
        }
        if (pcm.size() > static_cast<size_t>(capacity))
            return fail(SF_ERR_ENGINE, "The song is longer than its bound (" + std::to_string(pcm.size()) + " floats)");
        std::memcpy(samples, pcm.data(), pcm.size() * sizeof(float));
        *count = static_cast<int>(pcm.size());
        return SF_OK;
    });
}

// Stable Audio 3 (sf_audio_generate): the caption is the prompt (T5Gemma's tokens, no template; up to 256), the song's
// seconds its seconds condition and its length (a source's length when seconds is 0). SF_AUDIO_COVER is its init audio:
// the source's latents noised to cover_strength (0: 1) and the steps from there; SF_AUDIO_REPAINT its inpaint: the
// window [repaint_start, repaint_end) made anew, the rest of the source a condition. Lyrics, language, bpm, key,
// time signature and reference audio are not read.
int stable_audio_generate(sf_image& model, const sf_audio_request& request, sf_image_progress_callback on_progress,
                          void* user, float* samples, int* count) {
    open_diffusion::Engine& engine = *model.engine;
    using Task = open_diffusion::Engine::AudioTask;
    if (request.task != SF_AUDIO_TEXT && request.task != SF_AUDIO_REPAINT && request.task != SF_AUDIO_COVER)
        return fail(SF_ERR_ARGUMENT, "Unknown task " + std::to_string(request.task));
    const bool sourced = request.task != SF_AUDIO_TEXT;
    const Task task = request.task == SF_AUDIO_COVER ? Task::Cover : sourced ? Task::Repaint : Task::Text;
    if (sourced && (request.source == nullptr || request.source_samples <= 0))
        return fail(SF_ERR_ARGUMENT, "The task needs source audio");
    if (task == Task::Cover && (request.cover_strength < 0.f || request.cover_strength > 1.f))
        return fail(SF_ERR_ARGUMENT, "The init audio's strength is 0 to 1");
    float seconds = request.seconds;
    if (sourced && seconds <= 0.f)
        seconds = static_cast<float>(request.source_samples) / static_cast<float>(engine.audio_sample_rate());
    if (!(seconds > 0.f) || seconds > engine.audio_max_seconds() + 1e-3f)
        return fail(SF_ERR_ARGUMENT, "Unsupported length " + std::to_string(seconds) + " s (up to " +
                                      std::to_string(engine.audio_max_seconds()) + " s)");
    check_argument(engine.steps_problem(request.steps));
    set_sampling(engine, request.sampling);
    const int frames = engine.audio_frames(seconds);
    const size_t needed = engine.audio_floats(seconds);
    if (const int rc = check_buffer(needed, samples, count)) return rc;
    engine.set_audio_seconds(seconds);
    if (task == Task::Cover) engine.set_audio_strength(request.cover_strength > 0.f ? request.cover_strength : 1.f);
    // the source's latents and the condition, on the CPU before the NPU is taken; kept for the next song of them
    if (sourced && on_progress != nullptr && on_progress("encode", 0, 0, user) != 0)
        return fail(SF_ERR_CANCELLED, "The song was cancelled");
    engine.set_audio_source(sourced ? request.source : nullptr, static_cast<size_t>(std::max(request.source_samples, 0)),
                            task, request.repaint_start, request.repaint_end, frames);
    const std::vector<int> tokens = model.tokenizer->encode(request.caption_utf8);
    const std::vector<int32_t> ids(tokens.begin(), tokens.end());
    if (on_progress != nullptr && on_progress("text", 0, 0, user) != 0) return fail(SF_ERR_CANCELLED, "The song was cancelled");
    engine.condition(0);
    engine.encode_text(ids, {});

    npu_lock lock;
    const release_after release{engine};
    engine.select_audio_frames(frames, request.steps);
    engine.condition(0);
    engine.set_text(ids, {});
    engine.set_noise(engine.seeded_noise(request.seed));

    if (!run_engine(engine, lock, on_progress, user)) return fail(SF_ERR_CANCELLED, "The song was cancelled");
    const std::vector<float>& audio = engine.audio();
    if (audio.size() < needed) return fail(SF_ERR_ENGINE, "The engine returned a song of another length");
    std::memcpy(samples, audio.data(), needed * sizeof(float));
    return SF_OK;
}

// MOSS-SoundEffect v2 (sf_audio_generate): text to a sound effect. The caption is the prompt, with the trained duration
// suffix " duration: <seconds, one decimal>s" (the upstream pipeline's append_duration_suffix), whitespace runs made one
// space; sampling.negative_utf8 the negative prompt (NULL or "": the empty prompt, the pipeline's default). The steps
// make the model's whole 30 s canvas; seconds (0.1 to 30, rounded to one decimal; 0: 10) is how much of it the decoder
// makes: mono at 48 kHz, round(seconds x 48000) samples. Lyrics, language, bpm, key, time signature, the tasks from
// audio and reference audio are not read (SF_AUDIO_TEXT only).
int sound_effect_generate(sf_image& model, const sf_audio_request& request, sf_image_progress_callback on_progress,
                          void* user, float* samples, int* count) {
    open_diffusion::Engine& engine = *model.engine;
    if (request.task != SF_AUDIO_TEXT) return fail(SF_ERR_ARGUMENT, "MOSS-SoundEffect v2 makes sounds from text only");
    float seconds = request.seconds > 0.f ? request.seconds : 10.f;
    seconds = std::round(seconds * 10.f) / 10.f;
    if (seconds < 0.1f || seconds > engine.audio_max_seconds() + 1e-3f)
        return fail(SF_ERR_ARGUMENT, "Unsupported length " + std::to_string(request.seconds) + " s (0.1 to " +
                                      std::to_string(engine.audio_max_seconds()) + " s)");
    check_argument(engine.steps_problem(request.steps));
    set_sampling(engine, request.sampling);
    const size_t needed = engine.audio_floats(seconds);
    if (const int rc = check_buffer(needed, samples, count)) return rc;
    engine.set_audio_seconds(seconds);
    // the prompt as the pipeline's prompter cleans it (whitespace), with its duration suffix
    const auto clean = [](const char* text) {
        std::string out;
        bool space = false;
        for (const char* p = text != nullptr ? text : ""; *p; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
                space = !out.empty();
                continue;
            }
            if (space) out += ' ';
            space = false;
            out += static_cast<char>(c);
        }
        return out;
    };
    char suffix[48];
    std::snprintf(suffix, sizeof(suffix), " duration: %.1fs", static_cast<double>(seconds));
    const std::string prompt = clean(request.caption_utf8) + suffix;
    const std::string negative = clean(request.sampling.negative_utf8);
    const size_t rows = static_cast<size_t>(engine.max_tokens());
    const auto ids_of = [&](const std::string& text) {
        std::vector<int32_t> ids;
        if (text.empty()) return ids;
        const std::vector<int> t = model.tokenizer->encode(text);
        ids.assign(t.begin(), t.begin() + static_cast<std::ptrdiff_t>(std::min(t.size(), rows)));
        return ids;
    };
    const std::vector<int32_t> ids = ids_of(prompt), negative_ids = ids_of(negative);
    if (on_progress != nullptr && on_progress("text", 0, 0, user) != 0) return fail(SF_ERR_CANCELLED, "The sound was cancelled");
    const int passes = engine.guidance() != 1.f ? 2 : 1;
    for (int pass = passes - 1; pass >= 0; --pass) {
        engine.condition(pass);
        engine.encode_text(pass ? negative_ids : ids, {});
    }

    npu_lock lock;
    const release_after release{engine};
    engine.select_audio_frames(engine.audio_frames(seconds), request.steps);
    for (int pass = passes - 1; pass >= 0; --pass) {
        engine.condition(pass);
        engine.set_text(pass ? negative_ids : ids, {});
    }
    engine.set_noise(engine.seeded_noise(request.seed));
    if (!run_engine(engine, lock, on_progress, user)) return fail(SF_ERR_CANCELLED, "The sound was cancelled");
    const std::vector<float>& audio = engine.audio();
    if (audio.size() < needed) return fail(SF_ERR_ENGINE, "The engine returned a sound of another length");
    std::memcpy(samples, audio.data(), needed * sizeof(float));
    return SF_OK;
}

bool run_engine(open_diffusion::Engine& engine, npu_lock& lock, sf_image_progress_callback on_progress, void* user,
                bool decoder_progress) {
    try {
        const char* reported = nullptr;
        engine.run([&](const std::string& phase, int index, int steps) {
            lock.yield();
            const char* stage = image_stage(phase);
            if (on_progress == nullptr || stage == nullptr) return true;
            if (stage == reported && phase != "step" && !(decoder_progress && phase == "vae")) return true;
            reported = stage;
            return on_progress(stage, index, steps, user) == 0;
        });
        return true;
    } catch (const open_diffusion::Cancelled&) {
        return false;
    }
}

} // namespace

extern "C" {

const char* sf_last_error(void) {
    return g_last_error.c_str();
}

int sf_api_version(void) {
    return SF_API_VERSION;
}

const char* sf_upstream_version(void) {
    return __FLM_VERSION__;
}

int sf_set_runtime_directory(const char* directory_utf8) {
    if (directory_utf8 == nullptr || *directory_utf8 == '\0') return fail(SF_ERR_ARGUMENT, "directory is null or empty");
    return guarded(SF_ERR_ARGUMENT, [&]() -> int {
        namespace fs = std::filesystem;
        const fs::path root = fs::u8path(directory_utf8);
        std::error_code ec;
        if (!fs::is_directory(root / "xclbins", ec)) return fail(SF_ERR_ARGUMENT, "No xclbins folder in " + root.string());
        if (!fs::is_regular_file(root / "model_info.json", ec)) return fail(SF_ERR_ARGUMENT, "No model_info.json in " + root.string());
        // FastFlowLM reads these where it would otherwise look beside the host executable (utils.cpp).
        if (_putenv_s("FLM_XCLBIN_PATH", root.string().c_str()) != 0 ||
            _putenv_s("FLM_MODELINFO_PATH", (root / "model_info.json").string().c_str()) != 0 ||
            _putenv_s("FLM_CONFIG_PATH", (root / "model_list.json").string().c_str()) != 0)
            return fail(SF_ERR_ARGUMENT, "Could not set the runtime paths");
        return SF_OK;
    });
}

int sf_model_load_tag(const char* tag, int context_length, sf_model** out) {
    if (tag == nullptr || out == nullptr) return fail(SF_ERR_ARGUMENT, "tag or out is null");
    *out = nullptr;
    return guarded(SF_ERR_LOAD, [&]() -> int {
        npu_lock lock;
        std::string config_path = utils::find_model_list(true);
        if (!std::filesystem::is_regular_file(config_path)) return fail(SF_ERR_LOAD, "model_list.json not found: " + config_path);
        std::string models_dir = utils::get_models_directory();
        const utils::npu_platform platform = utils::get_device();
        auto& frontends = flm::frontend::FrontendRegistry::instance();
        auto& backends = flm::backend::BackendRegistry::instance();
        model_list models(config_path, models_dir, std::string(utils::platform_id(platform)), backends.backend_ids(),
                          frontends.catalog_overlays(), frontends.available(), backends.provider_inventory());
        if (!models.is_model_supported(tag)) return fail(SF_ERR_LOAD, std::string("Unknown model tag: ") + tag);
        auto [resolved, info] = models.get_model_info(tag);
        auto handle = std::make_unique<sf_model>();
        handle->model_path = models.get_load_path(resolved);
        handle->model_info = info;
        return finish_load(std::move(handle), context_length, out);
    });
}

int sf_model_load(const char* model_path, const char* model_info_json, int context_length, sf_model** out) {
    if (model_path == nullptr || model_info_json == nullptr || out == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    return guarded(SF_ERR_LOAD, [&]() -> int {
        npu_lock lock;
        auto handle = std::make_unique<sf_model>();
        handle->model_path = model_path;
        handle->model_info = nlohmann::json::parse(model_info_json);
        return finish_load(std::move(handle), context_length, out);
    });
}

void sf_model_free(sf_model* model) {
    try {
        npu_lock lock;
        delete model;
    } catch (...) {
    }
}

int sf_tokenize(sf_model* model, const char* text_utf8, int32_t* ids, int* count) {
    if (model == nullptr || text_utf8 == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        check_text(text_utf8);
        return copy_out(model->tokenizer()->encode(text_utf8), ids, count);
    });
}

int sf_detokenize(sf_model* model, const int32_t* ids, int n, char* text_utf8, int* count) {
    if (model == nullptr || (ids == nullptr && n > 0) || n < 0) return fail(SF_ERR_ARGUMENT, "bad argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        std::vector<int> tokens(ids, ids + n);
        return copy_out(model->tokenizer()->decode(tokens), text_utf8, count);
    });
}

int sf_token_text(sf_model* model, int32_t id, char* text, int* count) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int { return copy_out(model->model().token_text(id), text, count); });
}

int sf_vocab_size(sf_model* model) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int { return static_cast<int>(model->tokenizer()->vocab_size()); });
}

int sf_bos_id(sf_model* model) {
    if (model == nullptr) return -1;
    return model->model().host_bos_token_id();
}

int sf_eos_ids(sf_model* model, int32_t* ids, int* count) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return copy_out(model->model().host_eos_token_ids(), ids, count);
}

int sf_chat_template(sf_model* model, char* text, int* count) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        minja::chat_template* tmpl = model->model().host_chat_template();
        if (!tmpl) return fail(SF_ERR_UNSUPPORTED, "The model has no chat template");
        return copy_out(tmpl->source(), text, count);
    });
}

int sf_chat_render(sf_model* model, const char* messages_json, const char* tools_json, int enable_thinking, char* text, int* count) {
    if (model == nullptr || messages_json == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        nlohmann::ordered_json messages = nlohmann::ordered_json::parse(messages_json);
        nlohmann::ordered_json tools = tools_json != nullptr && *tools_json != '\0' ? nlohmann::ordered_json::parse(tools_json)
                                                                                 : nlohmann::ordered_json::object();
        if (enable_thinking >= 0) model->model().configure_parameter(std::string("enable_think"), std::any(enable_thinking != 0));
        return copy_out(model->model().apply_chat_template(messages, tools, false), text, count);
    });
}

int sf_prefill(sf_model* model, const int32_t* ids, int n, const uint16_t** logits, int* n_logits) {
    if (model == nullptr || ids == nullptr || n <= 0) return fail(SF_ERR_ARGUMENT, "bad argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        causal_lm* engine = live_engine(model);
        const int held = engine->get_current_context_length();
        if (static_cast<uint32_t>(held + n) >= model->capacity())
            return fail(SF_ERR_CONTEXT_FULL, "Prefill of " + std::to_string(n) + " tokens on top of " + std::to_string(held) +
                                                  " does not fit in " + std::to_string(model->capacity()));
        // Chunked as AutoModel::_chunked_insert does it: the limit rounded up to a power of two, none below 512.
        int chunk_len = model->max_prefill_len;
        if (chunk_len > 0) chunk_len = 1 << static_cast<int>(std::ceil(std::log2(chunk_len)));
        std::vector<int> tokens(ids, ids + n);
        buffer<bf16> row;
        if (chunk_len < 512) {
            row = engine->prefill(tokens, nullptr);
        } else {
            flm::backend::ModelBackend* backend = model->backend();
            const bool aligned = backend != nullptr && backend->aligns_prefill_chunks();
            const int lead = aligned ? held % chunk_len : 0;
            const int chunks = (lead + n + chunk_len - 1) / chunk_len;
            if (chunks > 1 && backend != nullptr) backend->expect_prefill(tokens);
            for (int i = 0; i < chunks; i++) {
                const int start = std::max(0, i * chunk_len - lead);
                const int end = std::min(n, (i + 1) * chunk_len - lead);
                std::vector<int> chunk(tokens.begin() + start, tokens.begin() + end);
                if (i + 1 < chunks && backend != nullptr) backend->skip_next_logits();
                buffer<bf16> chunk_row = engine->prefill(chunk, nullptr);
                if (i == chunks - 1) row = std::move(chunk_row);
            }
        }
        model->chat_mode = false;
        model->restore_valid = false;
        model->turn.drop();
        return publish_logits(model, std::move(row), logits, n_logits);
    });
}

int sf_decode(sf_model* model, int32_t id, const uint16_t** logits, int* n_logits) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        causal_lm* engine = live_engine(model);
        const int held = engine->get_current_context_length();
        if (static_cast<uint32_t>(held) >= model->capacity())
            return fail(SF_ERR_CONTEXT_FULL, "The context is full at " + std::to_string(held) + " tokens");
        buffer<bf16> row = engine->forward(id);
        if (model->chat_mode) {
            model->model().host_token_history().push_back(id);
            model->model().host_total_tokens()++;
        }
        return publish_logits(model, std::move(row), logits, n_logits);
    });
}

int sf_context_length(sf_model* model) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int { return live_engine(model)->get_current_context_length(); });
}

int sf_context_capacity(sf_model* model) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return static_cast<int>(model->capacity());
}

int sf_context_clear(sf_model* model) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        live_engine(model);
        // AutoModel::clear_context: the engine, the tracked history and the sampler penalties
        model->model().clear_context();
        model->logits = buffer<bf16>();
        model->chat_mode = false;
        model->restore_valid = false;
        model->turn.drop();
        return SF_OK;
    });
}

int sf_context_truncate(sf_model* model, int length) {
    if (model == nullptr || length < 0) return fail(SF_ERR_ARGUMENT, "bad argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        causal_lm* engine = live_engine(model);
        const int held = engine->get_current_context_length();
        if (length > held)
            return fail(SF_ERR_ARGUMENT, "Cannot truncate to " + std::to_string(length) + ": the context holds " + std::to_string(held));
        if (length == 0) {
            engine->clear_context();
        } else if (length < held) {
            engine->set_context_length(length);
        }
        model->logits = buffer<bf16>();
        model->turn.drop();
        return engine->get_current_context_length();
    });
}

int sf_context_resize_supported(sf_model* model) {
    if (model == nullptr) return 0;
    return guarded(0, [&]() -> int {
        const llm_family_t* family = find_llm_family(model->model_info);
        return family != nullptr && family->resize_in_place ? 1 : 0;
    });
}

int sf_context_resize_unchecked(sf_model* model, int capacity) {
    if (model == nullptr || capacity <= 0) return fail(SF_ERR_ARGUMENT, "bad argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        // Every engine returns at once for a length that is not larger; the capacity then stays what it was.
        if (static_cast<uint32_t>(capacity) <= model->capacity())
            return fail(SF_ERR_ARGUMENT, "The context only grows in place: " + std::to_string(capacity) + " is not larger than " +
                                              std::to_string(model->capacity()));
        npu_lock lock;
        live_engine(model)->update_max_length(static_cast<uint32_t>(capacity));
        model->capacity() = static_cast<uint32_t>(capacity);
        // Whether an engine checkpoint survives the resize is not known: the next prompt does not go back to it
        model->restore_valid = false;
        return SF_OK;
    });
}

int sf_context_resize(sf_model* model, int capacity) {
    if (model == nullptr || capacity <= 0) return fail(SF_ERR_ARGUMENT, "bad argument");
    if (sf_context_resize_supported(model) != 1)
        return fail(SF_ERR_UNSUPPORTED, "This model's engine is not on the in place resize allow list; save the state, "
                                         "recreate the engine and load the state");
    return sf_context_resize_unchecked(model, capacity);
}

int sf_engine_recreate(sf_model* model, int capacity) {
    if (model == nullptr || capacity <= 0) return fail(SF_ERR_ARGUMENT, "bad argument");
    return guarded(SF_ERR_LOAD, [&]() -> int {
        // load_model returns early for the model it already holds; unmark it so the backend is torn down and built again.
        npu_lock lock;
        model->logits = buffer<bf16>();
        model->chat_mode = false;
        model->restore_valid = false;
        model->model().host_model_loaded() = false;
        model->frontend->load_model(model->model_path, model->model_info, capacity, false, "");
        if (model->engine() == nullptr) return fail(SF_ERR_LOAD, "The model reloaded without an engine");
        model->state_api = find_state_api(model->model_info, model->engine());
        return SF_OK;
    });
}

int sf_checkpoint(sf_model* model) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        return live_engine(model)->checkpoint();
    });
}

int sf_restore(sf_model* model) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "model is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        return live_engine(model)->restore();
    });
}

int sf_state_supported(sf_model* model) {
    return model != nullptr && model->state_api != nullptr ? 1 : 0;
}

int sf_state_size(sf_model* model, int from, uint64_t* bytes) {
    if (model == nullptr || bytes == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (model->state_api == nullptr) return fail(SF_ERR_UNSUPPORTED, "The engine library exports no state table");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        causal_lm* engine = live_engine(model);
        const flm_state_api* api = model->state_api;
        flm_state* probe = api->state_new(engine);
        if (probe == nullptr) return fail(SF_ERR_ENGINE, "state_new returned null");
        *bytes = api->state_estimate_bytes(probe, engine->get_current_context_length(), from);
        api->state_free(probe);
        return SF_OK;
    });
}

int sf_state_save(sf_model* model, int from, sf_saved_state** out) {
    if (model == nullptr || out == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    if (model->state_api == nullptr) return fail(SF_ERR_UNSUPPORTED, "The engine library exports no state table");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        causal_lm* engine = live_engine(model);
        const flm_state_api* api = model->state_api;
        flm_state* state = api->state_new(engine);
        if (state == nullptr) return fail(SF_ERR_ENGINE, "state_new returned null");
        const int length = api->state_read(engine, state, from);
        if (length < 0) {
            api->state_free(state);
            return fail(SF_ERR_ENGINE, "state_read failed");
        }
        sf_saved_state* saved = new sf_saved_state();
        saved->api = api;
        saved->state = state;
        saved->history = model->model().host_token_history();
        saved->media = model->model().host_history_media();
        saved->total_tokens = model->model().host_total_tokens();
        saved->chat_mode = model->chat_mode;
        *out = saved;
        return length;
    });
}

int sf_state_load(sf_model* model, const sf_saved_state* state) {
    if (model == nullptr || state == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (model->state_api == nullptr) return fail(SF_ERR_UNSUPPORTED, "The engine library exports no state table");
    if (state->api != model->state_api) return fail(SF_ERR_ARGUMENT, "The state was saved from a model of another engine library");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        const int length = model->state_api->state_write(live_engine(model), state->state);
        if (length < 0) return fail(SF_ERR_ENGINE, "state_write refused the state");
        // The conversation FastFlowLM tracked goes back with the rows, its checkpoint does not
        model->model().host_token_history() = state->history;
        model->model().host_history_media() = state->media;
        model->model().host_total_tokens() = state->total_tokens;
        model->model().host_checkpoint_history().clear();
        model->chat_mode = state->chat_mode;
        model->restore_valid = false;
        model->logits = buffer<bf16>();
        return length;
    });
}

int sf_state_load_kv(sf_model* model, const sf_saved_state* state) {
    if (model == nullptr || state == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (model->state_api == nullptr) return fail(SF_ERR_UNSUPPORTED, "The engine library exports no state table");
    if (state->api != model->state_api) return fail(SF_ERR_ARGUMENT, "The state was saved from a model of another engine library");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        npu_lock lock;
        const int length = model->state_api->state_write_kv(live_engine(model), state->state);
        if (length < 0) return fail(SF_ERR_ENGINE, "state_write_kv refused the state");
        return length;
    });
}

int sf_state_length(const sf_saved_state* state) {
    if (state == nullptr) return -1;
    return state->api->state_context_length(state->state);
}

void sf_state_free(sf_saved_state* state) {
    if (state == nullptr) return;
    try {
        state->api->state_free(state->state);
    } catch (...) {
    }
    delete state;
}

// These throw, which the compiler takes functions of C linkage not to do (/EHsc)
extern "C++" {
namespace {

// A refused buffer, the caller's error.
api_error media_error(const std::string& message) {
    return api_error(SF_ERR_ARGUMENT, message);
}

// An image as a PNG file. The model frontends read encoded files only; stored blocks and no filter make the
// file at the speed of a copy, and the same pixels always give the same bytes (the context reuse compares them).
std::string encode_png(const sf_media& media) {
    if (media.width <= 0 || media.height <= 0 || media.width > 16384 || media.height > 16384)
        throw media_error("An image buffer is " + std::to_string(media.width) + " x " + std::to_string(media.height) + " pixels");
    lodepng::State state;
    state.info_raw.colortype = LCT_RGB;
    state.info_raw.bitdepth = 8;
    state.info_png.color.colortype = LCT_RGB;
    state.info_png.color.bitdepth = 8;
    state.encoder.auto_convert = 0;
    state.encoder.filter_strategy = LFS_ZERO;
    state.encoder.zlibsettings.btype = 0;
    std::vector<unsigned char> png;
    const unsigned error = lodepng::encode(png, static_cast<const unsigned char*>(media.data),
                                           static_cast<unsigned>(media.width), static_cast<unsigned>(media.height), state);
    if (error != 0) throw std::runtime_error(std::string("The image could not be encoded: ") + lodepng_error_text(error));
    return std::string(png.begin(), png.end());
}

// Audio as a 32-bit float WAV file, which the speech and audio frontends read without a conversion.
std::string encode_wav(const sf_media& media) {
    if (media.frames <= 0 || media.channels <= 0 || media.channels > 16 || media.sample_rate <= 0)
        throw media_error("An audio buffer has " + std::to_string(media.frames) + " frames of " + std::to_string(media.channels) +
                          " channels at " + std::to_string(media.sample_rate) + " Hz");
    const uint64_t data_bytes = static_cast<uint64_t>(media.frames) * static_cast<uint64_t>(media.channels) * sizeof(float);
    if (data_bytes > 0xFFFFFF00ull) throw media_error("An audio buffer is too long for a WAV file");
    std::string wav;
    wav.reserve(static_cast<size_t>(data_bytes) + 58);
    const auto put16 = [&](uint16_t value) { wav.append(reinterpret_cast<const char*>(&value), 2); };
    const auto put32 = [&](uint32_t value) { wav.append(reinterpret_cast<const char*>(&value), 4); };
    const uint16_t channels = static_cast<uint16_t>(media.channels);
    const uint32_t rate = static_cast<uint32_t>(media.sample_rate);
    wav += "RIFF";
    put32(static_cast<uint32_t>(data_bytes) + 50);
    wav += "WAVEfmt ";
    put32(18);
    put16(3); // WAVE_FORMAT_IEEE_FLOAT
    put16(channels);
    put32(rate);
    put32(rate * channels * sizeof(float));
    put16(static_cast<uint16_t>(channels * sizeof(float)));
    put16(32);
    put16(0);
    wav += "fact";
    put32(4);
    put32(static_cast<uint32_t>(media.frames));
    wav += "data";
    put32(static_cast<uint32_t>(data_bytes));
    wav.append(static_cast<const char*>(media.data), static_cast<size_t>(data_bytes));
    return wav;
}

// The encoded file of one buffer: an image (RGB8 or FILE) or audio (PCM or FILE).
std::string encode_media(const sf_media& media, bool image) {
    if (media.data == nullptr) throw media_error("A media buffer has no data");
    if (media.kind == SF_MEDIA_FILE) {
        if (media.bytes <= 0) throw media_error("A media file has no bytes");
        return std::string(static_cast<const char*>(media.data), static_cast<size_t>(media.bytes));
    }
    if (image && media.kind == SF_MEDIA_RGB8) return encode_png(media);
    if (!image && media.kind == SF_MEDIA_PCM) return encode_wav(media);
    throw media_error(std::string("A media buffer of kind ") + std::to_string(media.kind) + " is not " + (image ? "an image" : "audio"));
}

// Replaces the "images" and "audios" entries that are buffer indexes with the base64 files the frontends read.
void resolve_media(nlohmann::ordered_json& messages, const sf_media* media, int media_count) {
    for (auto& message : messages) {
        if (!message.is_object()) continue;
        for (const char* key : {"images", "audios"}) {
            if (!message.contains(key) || !message[key].is_array()) continue;
            for (auto& entry : message[key]) {
                if (!entry.is_number_integer()) continue;
                const long long index = entry.get<long long>();
                if (media == nullptr || index < 0 || index >= media_count)
                    throw media_error("A message refers to media " + std::to_string(index) + ", " + std::to_string(media_count) + " were given");
                entry = base64::to_base64(encode_media(media[index], std::strcmp(key, "images") == 0));
            }
        }
    }
}

// An audio buffer as the encoded file the speech engines read.
std::vector<uint8_t> audio_bytes(const sf_media* audio) {
    if (audio == nullptr) throw media_error("No audio was given");
    const std::string file = encode_media(*audio, false);
    return std::vector<uint8_t>(file.begin(), file.end());
}

} // namespace
} // extern "C++"

int sf_chat_prefill(sf_model* model, const char* request_json, const sf_media* media, int media_count,
                     sf_cancel_callback is_cancelled, void* user, sf_chat_result* result) {
    if (model == nullptr || request_json == nullptr || result == nullptr || media_count < 0) return fail(SF_ERR_ARGUMENT, "null argument");
    *result = sf_chat_result{};
    result->first_token = -1;
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        nlohmann::ordered_json request = nlohmann::ordered_json::parse(request_json);
        if (!request.contains("messages") || !request["messages"].is_array() || request["messages"].empty())
            return fail(SF_ERR_ARGUMENT, "The request has no messages");

        // Media buffers become the files the frontends read, before the NPU is taken
        resolve_media(request["messages"], media, media_count);

        npu_lock lock;
        live_engine(model);
        AutoModel& frontend = model->model();
        const nlohmann::ordered_json tools = request.contains("tools") && request["tools"].is_array() && !request["tools"].empty()
                                                 ? request["tools"]
                                                 : nlohmann::ordered_json::object();

        // Settings of the model
        if (request.contains("thinking") && request["thinking"].is_boolean())
            frontend.configure_parameter(std::string("enable_think"), std::any(request["thinking"].get<bool>()));
        if (request.contains("parameters") && request["parameters"].is_object()) {
            for (const auto& [name, value] : request["parameters"].items()) {
                if (value.is_boolean()) frontend.configure_parameter(name, std::any(value.get<bool>()));
                else if (value.is_number_integer()) frontend.configure_parameter(name, std::any(value.get<int>()));
                else if (value.is_number_float()) frontend.configure_parameter(name, std::any(value.get<float>()));
                else if (value.is_string()) frontend.configure_parameter(name, std::any(value.get<std::string>()));
            }
        }

        // The sampler, FastFlowLM draws the first response token when it feeds no preamble
        if (request.contains("sampler") && request["sampler"].is_object()) {
            const auto& sampler = request["sampler"];
            const float temperature = sampler.value("temperature", 0.7f);
            if (temperature <= 0.0f) {
                frontend.set_topk(1);
            } else {
                frontend.set_topk(sampler.value("top_k", 20));
                frontend.set_topp(sampler.value("top_p", 0.95f));
                frontend.set_minp(sampler.value("min_p", 0.0f));
                frontend.set_temperature(temperature);
            }
            const long long seed = sampler.value("seed", -1LL);
            if (seed > 0) frontend.set_seed(static_cast<uint64_t>(seed));
        }

        // A model whose reply the next prompt writes otherwise than it ran (Gemma 4 12B and 26B A4B) goes back to the end
        // of the last prompt, which the new one starts with: only the reply and the new turn are prefilled
        const bool thought_channel = opens_thought_channel(frontend);
        const bool returned = thought_channel && return_to_turn_point(model);
        model->turn.drop();

        // Prompt: template, media and prefill are the frontend's own
        chat_meta_info_t meta;
        meta.max_prefill_len = model->max_prefill_len;
        meta.restore_allowed = model->restore_valid && !returned;
        lm_uniform_input_t input;
        input.messages = request["messages"];
        input.tools = tools;
        model->logits = buffer<bf16>();
        model->preamble.clear();
        bool accepted = false;
        try {
            accepted = frontend.insert(meta, input, [&] { return is_cancelled != nullptr && is_cancelled(user) != 0; });
        } catch (...) {
            sf_context_clear(model);
            throw;
        }
        if (!accepted) {
            model->restore_valid = false;
            const bool cancelled = meta.stop_reason == CANCEL_DETECTED;
            const std::string message = meta.error_message.empty() ? std::string("The prompt was not accepted") : meta.error_message;
            if (!cancelled && message.find("does not fit") != std::string::npos) {
                // Refused before anything ran: the context is as it was. The size of the rendered prompt, without
                // what its images and audio add, tells the caller how far to grow.
                result->prompt_tokens = static_cast<int>(model->tokenizer()->encode(frontend.apply_chat_template(request["messages"], tools, false)).size());
                return fail(SF_ERR_CONTEXT_FULL, message);
            }
            // Stopped part way: the engine holds part of a prompt its history does not describe
            sf_context_clear(model);
            return cancelled ? fail(SF_ERR_CANCELLED, "The prompt was cancelled") : fail(SF_ERR_ENGINE, message);
        }
        model->chat_mode = true;
        model->restore_valid = true;

        // The tokens the frontend left for the start of generation are run here. The prompt has run: a failure from
        // here on but the context being full leaves a context the history does not describe, so it is cleared.
        try {
            causal_lm* engine = live_engine(model);
            std::vector<int>& history = frontend.host_token_history();
            const std::vector<int> rendered = model->tokenizer()->encode(frontend.apply_chat_template(request["messages"], tools, false));
            const int trimmed = find_trimmed_tail(history, rendered);
            std::vector<int> preamble(rendered.end() - trimmed, rendered.end());
            // Thinking off, the reply opens with the empty thought channel, after a tool result too (as generate() does)
            if (thought_channel && !frontend.thinking_enabled() && !flm::gemma4_ends_with_empty_thought(preamble)) {
                preamble.insert(preamble.end(), {flm::kGemma4ChannelBegin, flm::kGemma4ThoughtToken, flm::kGemma4NewlineToken, flm::kGemma4ChannelEnd});
            }
            if (thought_channel) take_turn_point(model);
            if (!preamble.empty()) {
                const int count = static_cast<int>(preamble.size());
                if (static_cast<uint32_t>(engine->get_current_context_length() + count) >= model->capacity()) {
                    // The prompt ran and is in the history; what follows it does not fit. The context is consistent:
                    // grow it and call again, the prompt is then found in the context.
                    result->prompt_tokens = static_cast<int>(rendered.size());
                    return fail(SF_ERR_CONTEXT_FULL, "The prompt does not fit in the context length of " + std::to_string(model->capacity()) + " tokens");
                }
                buffer<bf16> row = engine->prefill(preamble, nullptr);
                history.insert(history.end(), preamble.begin(), preamble.end());
                frontend.host_total_tokens() += static_cast<uint32_t>(count);
                model->preamble.assign(preamble.begin(), preamble.end());
                publish_logits(model, std::move(row), &result->logits, &result->logit_count);
                result->preamble = model->preamble.data();
                result->preamble_count = count;
            } else {
                result->first_token = frontend.host_last_token();
                // A template that opens the thinking block itself leaves the response to start inside it
                const size_t tail = std::min<size_t>(rendered.size(), 8);
                const std::string text = model->tokenizer()->decode(std::vector<int>(rendered.end() - tail, rendered.end()));
                const size_t opened = text.rfind("<think>");
                const size_t closed = text.rfind("</think>");
                result->thinking_open = opened != std::string::npos && (closed == std::string::npos || closed < opened) ? 1 : 0;
            }

            result->prompt_tokens = meta.prompt_tokens;
            result->cached_tokens = meta.cached_prompt_tokens;
            result->context_length = engine->get_current_context_length();
            return SF_OK;
        } catch (...) {
            sf_context_clear(model);
            throw;
        }
    });
}

int sf_transcribe_supported(sf_model* model) {
    return model != nullptr && dynamic_cast<Qwen3_ASR*>(model->frontend.get()) != nullptr ? 1 : 0;
}

int sf_transcribe(sf_model* model, const sf_media* audio, const char* language, const char* context,
                   int chunk_ms, sf_text_callback on_text, sf_cancel_callback is_cancelled, void* user,
                   char* text, int* count) {
    if (model == nullptr || audio == nullptr) return fail(SF_ERR_ARGUMENT, "bad argument");
    Qwen3_ASR* recognizer = dynamic_cast<Qwen3_ASR*>(model->frontend.get());
    if (recognizer == nullptr) return fail(SF_ERR_UNSUPPORTED, "The model does not transcribe speech");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        for (const char* text : {language, context}) check_text(text);
        const std::vector<uint8_t> bytes = audio_bytes(audio);
        npu_lock lock;
        const std::string language_name = language != nullptr ? language : "";
        const std::string hot_words = context != nullptr ? context : "";
        const auto cancelled = [&] { return is_cancelled != nullptr && is_cancelled(user) != 0; };
        chat_meta_info_t meta;
        meta.max_prefill_len = model->max_prefill_len;
        std::string detected_language;
        double duration = 0;
        std::string transcript;
        model->chat_mode = false;
        model->restore_valid = false;
        if (chunk_ms > 0) {
            // The look-ahead and the number of tokens that may still change are FastFlowLM's own defaults
            transcript = recognizer->transcribe_streaming(meta, bytes, language_name, hot_words, chunk_ms, 160, 1,
                [&](const std::string& piece) { if (on_text != nullptr) on_text(piece.c_str(), user); },
                detected_language, duration, cancelled);
        } else {
            std::ostringstream sink;
            transcript = recognizer->transcribe(meta, bytes, language_name, hot_words, 8192, sink, detected_language, duration, cancelled);
            if (on_text != nullptr) on_text(transcript.c_str(), user);
        }
        return copy_out(transcript, text, count);
    });
}

int sf_whisper_load(const char* model_path, const char* model_info_json, sf_whisper** out) {
    if (model_path == nullptr || model_info_json == nullptr || out == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    return guarded(SF_ERR_LOAD, [&]() -> int {
        std::string problem;
        const auto info = nlohmann::ordered_json::parse(model_info_json);
        const std::string family = info.contains("details") ? info.at("details").value("family", std::string()) : std::string();
        // FastFlowLM 1.0.17's Parakeet-TDT engine (parakeet-tdt-v2, -v3) is not wrapped here: Parakeet TDT runs from its
        // GGUF file (sf_image_load, sf_asr_transcribe)
        if (flm::is_engine_asr_family(family) && family != "cohere-transcribe2")
            return fail(SF_ERR_UNSUPPORTED, "FastFlowLM's " + family + " engine is not run by this library: load the model's GGUF "
                                            "file with sf_image_load and transcribe with sf_asr_transcribe");
        if (family == "cohere-transcribe2") {
            // Cohere Transcribe: the checkpoint as Cohere publishes it, its kernels in the model's xclbin folder
            if (find_missing_file(model_path, {"config.json", "tokenizer.json", "model.safetensors", "alignment_tokenizer/tokenizer.json"}, problem)) return fail(SF_ERR_LOAD, problem);
            const std::string folder = info.value("xclbin_folder", info.value("name", std::string()));
            npu_lock lock;
            auto handle = std::make_unique<sf_whisper>();
            handle->cohere = std::make_unique<CohereASR>(utils::require_npu_device(nullptr, "performance"), false);
            handle->cohere->load_model(model_path, utils::path_join(utils::find_xclbin_path(), "xclbins", folder));
            *out = handle.release();
            return SF_OK;
        }
        if (find_missing_file(model_path, {"config.json", "tokenizer.json", "tokenizer_config.json", "model.q4nx"}, problem)) return fail(SF_ERR_LOAD, problem);
        npu_lock lock;
        auto handle = std::make_unique<sf_whisper>();
        handle->engine = std::make_unique<Whisper>(utils::require_npu_device(nullptr, "performance"));
        handle->engine->load_model(model_path, nlohmann::ordered_json::parse(model_info_json), false);
        *out = handle.release();
        return SF_OK;
    });
}

void sf_whisper_free(sf_whisper* whisper) {
    try {
        npu_lock lock;
        delete whisper;
    } catch (...) {
    }
}

int sf_whisper_transcribe(sf_whisper* whisper, const sf_media* audio, const char* language,
                           const char* prompt, int timestamps, char* text, int* count) {
    if (whisper == nullptr || audio == nullptr) return fail(SF_ERR_ARGUMENT, "bad argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        for (const char* text : {language, prompt}) check_text(text);
        std::vector<uint8_t> bytes = audio_bytes(audio);
        npu_lock lock;
        if (whisper->cohere) {
            // no prompt and no time marks in the text: the model takes a language (or detects it) and nothing else
            const std::string code = language != nullptr ? language : "";
            if (!code.empty() && !whisper->cohere->has_language(code)) return fail(SF_ERR_ARGUMENT, "The model has no language '" + code + "'");
            try {
                return copy_out(whisper->cohere->transcribe(bytes, code, false).text, text, count);
            } catch (const CohereASR::undecodable_audio&) {
                return fail(SF_ERR_ARGUMENT, "The audio could not be read");
            }
        }
        if (!whisper->engine->load_audio(bytes)) return fail(SF_ERR_ARGUMENT, "The audio could not be read");
        std::ostringstream sink;
        const auto transcript = whisper->engine->generate(Whisper::e_transcribe, true, timestamps != 0, sink,
                                                          language != nullptr ? language : "", prompt != nullptr ? prompt : "");
        return copy_out(transcript.first, text, count);
    });
}

int sf_image_load(const char* model_path, const char* kernels_path, sf_image** out) {
    return sf_image_load_memory(model_path, kernels_path, SF_MEMORY_KEEP, out);
}

int sf_image_load_memory(const char* model_path, const char* kernels_path, int memory, sf_image** out) {
    return sf_image_load_paths(model_path, kernels_path, nullptr, 0, memory, out);
}

// The image, audio or video model of a model folder's files (its kernel set, its tokenizers, the engine on the NPU).
// It throws (a missing file, a fingerprint that differs), which the compiler takes functions of C linkage not to do
// (/EHsc): its caller would be unwound with the wrong clean-up, so it has C++ linkage, here and where it is defined
extern "C++" {
static int load_model_files(const std::shared_ptr<const open_diffusion::ModelFiles>& files, const char* model_path,
                            const char* kernels_path, int memory, sf_image** out);
}  // extern "C++"

int sf_image_load_paths(const char* model_path, const char* kernels_path, const char* const* component_dirs, int count,
                        int memory, sf_image** out) {
    if (model_path == nullptr || out == nullptr || count < 0 || (count > 0 && component_dirs == nullptr))
        return fail(SF_ERR_ARGUMENT, "null argument");
    if (memory != SF_MEMORY_KEEP && memory != SF_MEMORY_LOW) return fail(SF_ERR_ARGUMENT, "unknown memory mode");
    *out = nullptr;
    return guarded(SF_ERR_LOAD, [&]() -> int {
        namespace fs = std::filesystem;
        std::error_code ec;
        // a music model with a language model in one GGUF file (HeartMuLa: the file, or a folder of it alone)
        fs::path music_file;
        if (open_diffusion::music::is_model(fs::u8path(model_path), &music_file)) {
            open_diffusion::music::Options options;
            options.low_memory = memory == SF_MEMORY_LOW;
            const auto make_tokenizer = [](const std::string& json) -> open_diffusion::music::Tokenizer {
                std::shared_ptr<tokenizers::Tokenizer> t(tokenizers::Tokenizer::FromBlobJSON(json).release());
                open_diffusion::music::Tokenizer out;
                out.encode = [t](const std::string& text) { return tokens_of(*t, text); };
                out.decode = [t](const std::vector<int32_t>& ids) { return t->Decode(std::vector<int>(ids.begin(), ids.end())); };
                out.id = [t](const std::string& token) { return static_cast<int32_t>(t->TokenToId(token)); };
                return out;
            };
            // YuE2's NAR, HeartMuLa's flow blocks, ACE Music's DiT and its decoder's blocks on the NPU when their kernel set
            // (kernels_path's or the library's) and an NPU are there; without them, or with STRIXFLOW_YUE2_CPU=1 /
            // STRIXFLOW_HEARTMULA_CPU=1 / STRIXFLOW_ACEMUSIC_CPU=1, on the CPU (the models' token steps go to the NPU by
            // themselves: npu_lm_set.hpp)
            std::optional<npu_lock> lock;
            {
                const auto asked_cpu = [](const char* name) {
                    const char* cpu = std::getenv(name);
                    return cpu != nullptr && *cpu != '\0' && std::strcmp(cpu, "0") != 0;
                };
                const open_diffusion::gguf::File head(music_file, true);
                const std::string family = open_diffusion::music::family_of(head);
                const bool heartmula = family == "heartmula" && !asked_cpu("STRIXFLOW_HEARTMULA_CPU");
                const bool acemusic = family == "ace_music" && !asked_cpu("STRIXFLOW_ACEMUSIC_CPU");
                // the kernel set of a part of the model and the device, or a line that says why the part runs on the CPU
                const auto on_npu = [&](const char* part, std::shared_ptr<const open_diffusion::KernelStore>& kernels, const auto& find) {
                    std::string why;
                    try {
                        kernels = find(kernels_path != nullptr ? std::string(kernels_path) : std::string(), &why);
                        if (kernels && options.device == nullptr) {
                            npu_lock open;
                            options.device = utils::require_npu_device(nullptr, "performance");
                        }
                    } catch (const std::exception& e) {
                        why = e.what();
                        kernels = nullptr;
                    }
                    if (!kernels) std::fprintf(stderr, "StrixFlow: %s runs on the CPU (%s)\n", part, why.c_str());
                };
                if (heartmula) on_npu("heartmula: the codec's flow", options.kernels, open_diffusion::music::heartmulanpu::find_kernels);
                if (acemusic) {
                    namespace am = open_diffusion::music::acemusicnpu;
                    on_npu("acemusic: the flow transformer", options.dit_kernels,
                           [](const std::string& dir, std::string* why) { return am::find_kernels(am::kDitKernelFamily, dir, why); });
                    on_npu("acemusic: the decoder", options.kernels,
                           [](const std::string& dir, std::string* why) { return am::find_kernels(am::kKernelFamily, dir, why); });
                }
                if (family == "yue2" && !asked_cpu("STRIXFLOW_YUE2_CPU")) {
                    std::string why;
                    auto kernels = open_diffusion::music::yue2npu::find_kernels(kernels_path != nullptr ? kernels_path : "", &why);
                    if (kernels) {
                        try {
                            options.device = utils::require_npu_device(nullptr, "performance");
                            options.kernels = std::move(kernels);
                            lock.emplace();
                        } catch (const std::exception&) {
                            options.device = nullptr;
                        }
                    }
                }
            }
            auto handle = std::make_unique<sf_image>();
            handle->music = std::make_unique<open_diffusion::music::Model>(music_file, make_tokenizer, options);
            *out = handle.release();
            return SF_OK;
        }
        // a speech model in one GGUF file (OmniVoice, Reverb: the file, or a folder of it alone)
        fs::path speech_file;
        if (open_diffusion::speech::is_model(fs::u8path(model_path), &speech_file)) {
            // the family first, as the recognizers': only OmniVoice and Reverb have a generator on the NPU (a kernel set,
            // the device, the lock); the others have theirs on the CPU whatever kernels_path names and whether there is
            // an NPU, and a language model among them puts its token steps on the NPU itself (npu_lm_set.hpp) unless
            // the CPU was asked for
            const char* cpu = std::getenv("STRIXFLOW_SPEECH_CPU");
            const bool asked_cpu = cpu != nullptr && *cpu != '\0' && std::strcmp(cpu, "0") != 0;
            bool on_cpu = asked_cpu;
            {
                const open_diffusion::gguf::File head(speech_file, true);
                if (!open_diffusion::speech::uses_npu(open_diffusion::speech::family_of(head))) on_cpu = true;
            }
            std::string why;
            std::shared_ptr<const open_diffusion::KernelStore> kernels;
            if (!on_cpu) kernels = open_diffusion::speech::find_kernels(kernels_path != nullptr ? kernels_path : "", &why);
            if (!kernels && !on_cpu) return fail(SF_ERR_LOAD, "No speech kernel set: " + why);
            open_diffusion::speech::Options options;
            options.low_memory = memory == SF_MEMORY_LOW;
            options.cpu = asked_cpu;
            const auto make_tokenizer = [](const std::string& json) -> open_diffusion::speech::Tokenize {
                std::shared_ptr<tokenizers::Tokenizer> t(tokenizers::Tokenizer::FromBlobJSON(json).release());
                return [t](const std::string& text) { return tokens_of(*t, text); };
            };
            std::optional<npu_lock> lock;
            if (!on_cpu) lock.emplace();
            auto handle = std::make_unique<sf_image>();
            handle->speech = std::make_unique<open_diffusion::speech::Model>(
                speech_file, std::move(kernels), on_cpu ? nullptr : utils::require_npu_device(nullptr, "performance"),
                make_tokenizer, options);
            *out = handle.release();
            return SF_OK;
        }
        // a speech recognizer in one GGUF file (Whisper-architecture models, Granite Speech 5.0 TurboCTC)
        fs::path asr_file;
        if (open_diffusion::asr::is_model(fs::u8path(model_path), &asr_file)) {
            const open_diffusion::gguf::File head(asr_file, true);
            const std::string fam = open_diffusion::asr::family_of(head);
            const char* cpu = std::getenv("STRIXFLOW_ASR_CPU");
            const bool on_cpu = cpu != nullptr && *cpu != '\0' && std::strcmp(cpu, "0") != 0;
            std::shared_ptr<const open_diffusion::KernelStore> kernels;
            // the family's kernel set, where one serves the model (else its NPU part runs on the CPU)
            const std::string family = open_diffusion::asr::kernels_for(head, fam);
            if (!on_cpu && !family.empty()) {
                std::string why;
                kernels = open_diffusion::asr::find_kernels(family, kernels_path != nullptr ? kernels_path : "", &why);
                if (!kernels) return fail(SF_ERR_LOAD, "No " + family + " kernel set: " + why);
            }
            open_diffusion::asr::Options options;
            options.low_memory = memory == SF_MEMORY_LOW;
            options.cpu = on_cpu;
            const auto make_tokenizer = [](const std::string& json) -> open_diffusion::asr::Tokenizer {
                std::shared_ptr<tokenizers::Tokenizer> t(tokenizers::Tokenizer::FromBlobJSON(json).release());
                open_diffusion::asr::Tokenizer out;
                out.encode = [t](const std::string& text) { return tokens_of(*t, text); };
                out.decode = [t](const std::vector<int32_t>& ids) { return t->Decode(std::vector<int>(ids.begin(), ids.end())); };
                out.id = [t](const std::string& token) { return static_cast<int32_t>(t->TokenToId(token)); };
                out.token = [t](int32_t id) { return t->IdToToken(id); };
                return out;
            };
            const bool npu = kernels != nullptr;
            std::optional<npu_lock> lock;   // only for an encoder on the NPU, as the transcription's
            if (npu) lock.emplace();
            auto handle = std::make_unique<sf_image>();
            handle->asr = std::make_unique<open_diffusion::asr::Model>(
                asr_file, std::move(kernels), npu ? utils::require_npu_device(nullptr, "performance") : nullptr,
                make_tokenizer, options);
            *out = handle.release();
            return SF_OK;
        }
        // a model folder, or a model in one GGUF file (Stable Audio 3, ACE-Step 1.5 base: the file, or a folder of it
        // alone)
        if (!fs::is_directory(fs::u8path(model_path), ec) && !open_diffusion::gguf_models::is_model(fs::u8path(model_path))) {
            // a GGUF file no reader takes: why (gguf_refusal), else the folder is not there
            if (const std::string why = gguf_refusal(fs::u8path(model_path)); !why.empty())
                return fail(SF_ERR_LOAD, std::string(model_path) + ": " + why);
            return fail(SF_ERR_LOAD, std::string("Model folder not found: ") + model_path);
        }
        std::vector<fs::path> components;
        for (int i = 0; i < count; ++i) {
            if (component_dirs[i] == nullptr || *component_dirs[i] == '\0') return fail(SF_ERR_ARGUMENT, "empty component folder");
            components.push_back(fs::u8path(component_dirs[i]));
        }
        // the model's files: model.config (or loose files) in the model folder, weight files there or in the
        // component folders, checked against model.config's record
        // a GGUF model's small files are its kernel set's and its weights are packed into a cache at the first load
        const auto files = std::make_shared<const open_diffusion::ModelFiles>(fs::u8path(model_path), std::move(components),
                                                                              kernels_path != nullptr ? kernels_path : "");
        return load_model_files(files, model_path, kernels_path, memory, out);
    });
}

extern "C++" {
namespace {

// The component folders of a call, or an error status.
int component_list(const char* const* component_dirs, int count, std::vector<std::filesystem::path>* out) {
    if (count < 0 || (count > 0 && component_dirs == nullptr)) return fail(SF_ERR_ARGUMENT, "null argument");
    for (int i = 0; i < count; ++i) {
        if (component_dirs[i] == nullptr || *component_dirs[i] == '\0') return fail(SF_ERR_ARGUMENT, "empty component folder");
        out->push_back(std::filesystem::u8path(component_dirs[i]));
    }
    return SF_OK;
}

}  // namespace

static int load_model_files(const std::shared_ptr<const open_diffusion::ModelFiles>& files, const char* model_path,
                            const char* kernels_path, int memory, sf_image** out) {
    namespace fs = std::filesystem;
    if (!files->exists("bundle.json"))
        return fail(SF_ERR_LOAD, std::string("Missing ") + open_diffusion::ModelFiles::kConfigFile + " or bundle.json in " +
                                     model_path);
    // FastFlowLM's tokenizer opens <folder>\tokenizer.json: the folder it was found in
    const fs::path tokenizer = files->path("tokenizer.json");
    std::string report;
    const auto kernels = open_diffusion::find_kernels(*files, kernels_path != nullptr ? kernels_path : "", &report);
    if (!kernels) return fail(SF_ERR_LOAD, report);
    npu_lock lock;
    auto handle = std::make_unique<sf_image>();
    handle->tokenizer = std::make_unique<Tokenizer>(tokenizer.parent_path().string());
    if (files->exists("tokenizer_t5.json")) handle->t5 = std::make_unique<NamedTokenizer>(files->path("tokenizer_t5.json"));
    handle->engine = std::make_unique<open_diffusion::Engine>(files, kernels, utils::require_npu_device(nullptr, "performance"),
                                                              memory == SF_MEMORY_LOW);
    *out = handle.release();
    return SF_OK;
}
}  // extern "C++"

int sf_set_cache_dir(const char* directory_utf8) {
    return guarded(SF_ERR_ARGUMENT, [&]() -> int {
        open_diffusion::transformer_pack::set_cache_root(directory_utf8 != nullptr ? directory_utf8 : "");
        return SF_OK;
    });
}

int sf_image_load_override(const char* base_model_path, const char* kernels_path, const char* const* component_dirs,
                           int count, const char* transformer_file, const char* cache_dir, int memory,
                           sf_pack_progress_callback progress, void* user, sf_image** out) {
    if (base_model_path == nullptr || transformer_file == nullptr || out == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (memory != SF_MEMORY_KEEP && memory != SF_MEMORY_LOW) return fail(SF_ERR_ARGUMENT, "unknown memory mode");
    *out = nullptr;
    std::vector<std::filesystem::path> components;
    if (const int s = component_list(component_dirs, count, &components); s != SF_OK) return s;
    bool cancelled = false;
    const int status = guarded(SF_ERR_LOAD, [&]() -> int {
        namespace fs = std::filesystem;
        namespace tp = open_diffusion::transformer_pack;
        std::error_code ec;
        if (!fs::is_directory(fs::u8path(base_model_path), ec))
            return fail(SF_ERR_LOAD, std::string("Model folder not found: ") + base_model_path);
        const open_diffusion::ModelFiles base(fs::u8path(base_model_path), components);
        if (!base.exists("bundle.json"))
            return fail(SF_ERR_LOAD, std::string("Missing ") + open_diffusion::ModelFiles::kConfigFile + " or bundle.json in " +
                                         base_model_path);
        const nlohmann::json bundle = base.json("bundle.json");
        const std::string family = bundle.value("family", std::string());
        std::string report, why;
        const auto kernels = open_diffusion::find_kernels(base, kernels_path != nullptr ? kernels_path : "", &report);
        const auto map = tp::find_map(family, kernels.get(), &why);
        if (!map) return fail(SF_ERR_LOAD, family + ": family not supported yet (" + why + ")");
        const auto source = std::make_shared<const open_diffusion::tensors::Source>(fs::u8path(transformer_file));
        const tp::View view(source, *map);
        if (view.detected() == 0) {
            const tp::Report r = tp::check(fs::u8path(transformer_file), fs::u8path(base_model_path), components,
                                           kernels_path != nullptr ? kernels_path : "", cache_dir != nullptr ? cache_dir : "");
            return fail(SF_ERR_LOAD, std::string(transformer_file) + ": " + r.problem);
        }
        if (!view.problem().empty()) return fail(SF_ERR_LOAD, std::string(transformer_file) + ": " + view.problem());
        // the packed files, from the cache or packed now (before the NPU lock: packing does not use the NPU)
        fs::path folder;
        const auto packed = tp::ensure(view, *map, base, bundle, cache_dir != nullptr ? cache_dir : "",
                                       [&](int done, int total) {
                                           cancelled = progress != nullptr && progress(done, total, user) != 0;
                                           return cancelled;
                                       },
                                       &folder);
        const auto files = std::make_shared<const open_diffusion::ModelFiles>(fs::u8path(base_model_path), components, packed);
        return load_model_files(files, base_model_path, kernels_path, memory, out);
    });
    return cancelled && status != SF_OK ? fail(SF_ERR_CANCELLED, "the packing was cancelled") : status;
}

int sf_transformer_check(const char* transformer_file, const char* base_model_path, const char* const* component_dirs,
                         int count, const char* cache_dir, char* report, int* report_count) {
    if (transformer_file == nullptr || report_count == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    std::vector<std::filesystem::path> components;
    if (const int s = component_list(component_dirs, count, &components); s != SF_OK) return s;
    return guarded(SF_ERR_LOAD, [&]() -> int {
        namespace fs = std::filesystem;
        const auto r = open_diffusion::transformer_pack::check(
            fs::u8path(transformer_file), base_model_path != nullptr && *base_model_path ? fs::u8path(base_model_path) : fs::path(),
            components, "", cache_dir != nullptr ? cache_dir : "");
        const int s = copy_out(r.to_json().dump(), report, report_count);
        if (s != SF_OK) return s;
        if (!r.ok) return fail(SF_ERR_LOAD, std::string(transformer_file) + ": " + r.problem);
        g_last_error.clear();
        return SF_OK;
    });
}

int sf_transformer_pack(const char* transformer_file, const char* base_model_path, const char* const* component_dirs,
                        int count, const char* out_dir, int flags, sf_pack_progress_callback progress, void* user) {
    if (transformer_file == nullptr || base_model_path == nullptr || out_dir == nullptr)
        return fail(SF_ERR_ARGUMENT, "null argument");
    std::vector<std::filesystem::path> components;
    if (const int s = component_list(component_dirs, count, &components); s != SF_OK) return s;
    bool cancelled = false;
    const int status = guarded(SF_ERR_LOAD, [&]() -> int {
        namespace fs = std::filesystem;
        open_diffusion::transformer_pack::pack_folder(
            fs::u8path(transformer_file), fs::u8path(base_model_path), components, "", fs::u8path(out_dir),
            (flags & SF_PACK_COPY_SHARED) != 0, [&](int done, int total) {
                cancelled = progress != nullptr && progress(done, total, user) != 0;
                return cancelled;
            });
        return SF_OK;
    });
    return cancelled && status != SF_OK ? fail(SF_ERR_CANCELLED, "the packing was cancelled") : status;
}

int sf_model_kind(const char* model_path) {
    if (model_path == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    return guarded(SF_ERR_LOAD, [&]() -> int {
        const std::filesystem::path path = std::filesystem::u8path(model_path);
        std::error_code ec;
        g_last_error.clear();
        // a GGUF file (or a folder of one) no reader takes: SF_MODEL_NONE as before, and sf_last_error says why
        const auto none = [&]() -> int {
            if (const std::string why = gguf_refusal(path); !why.empty()) g_last_error = std::string(model_path) + ": " + why;
            return SF_MODEL_NONE;
        };
        // a GGUF a reader takes whose tensors are quantized in a type none reads (a Q4_K file): SF_MODEL_NONE and why
        const auto readable = [&](int kind) -> int {
            if (const std::string why = gguf_unread(path); !why.empty()) {
                g_last_error = std::string(model_path) + ": " + why;
                return SF_MODEL_NONE;
            }
            return kind;
        };
        // a file is a GGUF model (Stable Audio 3: a song's), an upscaler or nothing (interface 13); a folder what its
        // bundle says, or what its one GGUF file is
        if (open_diffusion::music::is_model(path)) return readable(SF_MODEL_AUDIO);
        if (open_diffusion::speech::is_model(path)) return readable(SF_MODEL_SPEECH);
        if (open_diffusion::asr::is_model(path)) return readable(SF_MODEL_ASR);
        if (std::filesystem::is_regular_file(path, ec)) {
            open_diffusion::gguf_models::Model model;
            if (open_diffusion::gguf_models::is_model(path, nullptr, &model)) return readable(model.kind);
            return open_diffusion::upscaler_problem(path).empty() ? SF_MODEL_UPSCALE : none();
        }
        const int kind = open_diffusion::model_kind(path);
        if (kind == SF_MODEL_NONE) return none();
        return gguf_file_of(path).empty() ? kind : readable(kind);
    });
}

int sf_upscale_check(const char* model_path) {
    if (model_path == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    return guarded(SF_ERR_LOAD, [&]() -> int {
        const std::string why = open_diffusion::upscaler_problem(std::filesystem::u8path(model_path));
        return why.empty() ? SF_OK : fail(SF_ERR_LOAD, std::string(model_path) + ": " + why);
    });
}

int sf_upscale_load(const char* model_path, const char* kernels_path, const sf_upscale_options* options,
                    sf_upscaler** out) {
    if (model_path == nullptr || out == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    return guarded(SF_ERR_LOAD, [&]() -> int {
        const std::filesystem::path path = std::filesystem::u8path(model_path);
        if (const std::string why = open_diffusion::upscaler_problem(path); !why.empty())
            return fail(SF_ERR_LOAD, std::string(model_path) + ": " + why);
        std::string why;
        const auto kernels = open_diffusion::find_upscale_kernels(kernels_path != nullptr ? kernels_path : "", &why);
        if (!kernels) return fail(SF_ERR_LOAD, "No upscaler kernel set: " + why);
        open_diffusion::Upscaler::Options o;
        if (options != nullptr) {
            if (options->tile < 0 || options->overlap < 0) return fail(SF_ERR_ARGUMENT, "a negative tile or overlap");
            o.tile = options->tile;
            if (options->overlap > 0) o.halo = options->overlap;
        }
        npu_lock lock;
        auto handle = std::make_unique<sf_upscaler>();
        handle->upscaler = std::make_unique<open_diffusion::Upscaler>(path, kernels, utils::require_npu_device(nullptr, "performance"), o);
        *out = handle.release();
        return SF_OK;
    });
}

void sf_upscale_free(sf_upscaler* upscaler) {
    try {
        npu_lock lock;
        delete upscaler;
    } catch (...) {
    }
}

int sf_upscale_info(sf_upscaler* upscaler, int32_t* scale, int32_t* blocks, int32_t* tile, int32_t* overlap,
                    int32_t* max_side) {
    if (upscaler == nullptr) return fail(SF_ERR_ARGUMENT, "upscaler is null");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        const open_diffusion::Upscaler& u = *upscaler->upscaler;
        if (scale != nullptr) *scale = u.scale();
        if (blocks != nullptr) *blocks = u.blocks();
        if (tile != nullptr) *tile = u.tile();
        if (overlap != nullptr) *overlap = u.halo();
        if (max_side != nullptr) *max_side = open_diffusion::Upscaler::max_side();
        return SF_OK;
    });
}

int sf_upscale_image(sf_upscaler* upscaler, const uint8_t* rgb, int32_t width, int32_t height,
                     sf_image_progress_callback on_progress, void* user, uint8_t* out, int* count) {
    if (upscaler == nullptr || rgb == nullptr || count == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Upscaler& u = *upscaler->upscaler;
        if (const std::string why = u.size_problem(width, height); !why.empty()) return fail(SF_ERR_ARGUMENT, why);
        const size_t bytes = static_cast<size_t>(width) * height * 3 * u.scale() * u.scale();
        if (const int rc = check_buffer(bytes, out, count)) return rc;
        // the lock per tile: another process's call runs between two tiles, where nothing of ours is in flight
        std::optional<npu_lock> lock;
        lock.emplace();
        try {
            u.upscale(rgb, width, height, out, [&](int done, int total) {
                lock.reset();
                lock.emplace();
                return on_progress == nullptr || on_progress("tile", done, total, user) == 0;
            });
        } catch (const open_diffusion::Cancelled&) {
            return fail(SF_ERR_CANCELLED, "The upscale was cancelled");
        }
        return SF_OK;
    });
}

void sf_image_free(sf_image* image) {
    try {
        npu_lock lock;
        delete image;
    } catch (...) {
    }
}

int sf_image_sizes(sf_image* image, int edit, int32_t* sizes, int* count) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        return copy_out(edit != 0 ? image->engine->edit_sizes() : image->engine->sizes(), sizes, count);
    });
}

int sf_image_default_steps(sf_image* image) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (image->music) return image->music->info().default_steps;
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int { return image->engine->default_steps(); });
}

int sf_image_max_steps(sf_image* image) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (image->music) return image->music->info().max_steps;
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int { return image->engine->max_steps(); });
}

int sf_image_max_prompt_tokens(sf_image* image) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int { return image->engine->max_tokens(); });
}

int sf_image_sampling_info(sf_image* image, float* guidance, int32_t* flags) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (image->music) {
        // a music model with a language model: its language model's guidance, its codec's step count
        if (guidance != nullptr) *guidance = image->music->info().default_guidance;
        if (flags != nullptr) *flags = image->music->info().sampling;
        return SF_OK;
    }
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        const open_diffusion::Engine& engine = *image->engine;
        if (guidance != nullptr) *guidance = engine.default_guidance();
        if (flags != nullptr)
            *flags = (engine.guides() ? SF_SAMPLING_GUIDANCE : 0) |
                     (engine.fixed_grid() ? 0 : SF_SAMPLING_SCHEDULER) |
                     (engine.encodes() ? SF_SAMPLING_IMAGE : 0) | (engine.edits() ? SF_SAMPLING_REFERENCE : 0);
        return SF_OK;
    });
}

int sf_image_tokenize(sf_image* image, const char* prompt_utf8, int32_t* ids, int* count) {
    if (image == nullptr || prompt_utf8 == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        check_image_model(*image->engine);
        check_text(prompt_utf8);
        return copy_out(prompt_ids(*image, prompt_utf8, false, false), ids, count);   // text to image's count
    });
}

int sf_image_limits(sf_image* image, int32_t* step, int32_t* min_side, int32_t* max_tokens) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        if (step != nullptr) *step = image->engine->size_step();
        if (min_side != nullptr) *min_side = open_diffusion::kMinPixels;
        // in tokens of 16 x 16 pixels, whatever the model's own token is (MiniMax-H3's are 32 x 32)
        const int scale = image->engine->token_px() / 16;
        if (max_tokens != nullptr) *max_tokens = image->engine->max_image_tokens() * scale * scale;
        return SF_OK;
    });
}

int sf_image_size_supported(sf_image* image, int width, int height, int references) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        check_image_model(*image->engine);
        const std::string problem = image->engine->size_problem(width, height, std::max(0, references));
        return problem.empty() ? SF_OK : fail(SF_ERR_ARGUMENT, problem);
    });
}

int sf_image_set_loras(sf_image* image, const char* const* paths, const float* strengths, int count, int* merged,
                        int* skipped) {
    if (image == nullptr || count < 0 || (count > 0 && (paths == nullptr || strengths == nullptr)))
        return fail(SF_ERR_ARGUMENT, "bad argument");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_LOAD, [&]() -> int {
        std::vector<std::pair<std::string, float>> files;
        for (int i = 0; i < count; i++) {
            if (paths[i] == nullptr) return fail(SF_ERR_ARGUMENT, "null path");
            files.emplace_back(paths[i], strengths[i]);
        }
        // the weights are the NPU's: no image may be running while they change
        npu_lock lock;
        const release_after release{*image->engine};
        int unplaced = 0;
        const int pairs = image->engine->set_loras(files, &unplaced);
        if (merged != nullptr) *merged = pairs;
        if (skipped != nullptr) *skipped = unplaced;
        return SF_OK;
    });
}

int sf_image_preview(sf_image* image, uint8_t* rgb, int* count, int32_t* width, int32_t* height) {
    if (image == nullptr || count == nullptr || width == nullptr || height == nullptr)
        return fail(SF_ERR_ARGUMENT, "null argument");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        std::vector<uint8_t> pixels;
        int w = 0, h = 0;
        if (!image->engine->preview(pixels, w, h)) return fail(SF_ERR_UNSUPPORTED, "No preview yet");
        *width = w;
        *height = h;
        if (const int rc = check_buffer(pixels.size(), rgb, count)) return rc;
        std::memcpy(rgb, pixels.data(), pixels.size());
        return SF_OK;
    });
}

int sf_image_prepare(sf_image* image, int width, int height, int references) {
    if (image == nullptr) return fail(SF_ERR_ARGUMENT, "image is null");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        check_image_model(*image->engine);
        const std::string problem = image->engine->size_problem(width, height, std::max(0, references));
        if (!problem.empty()) return fail(SF_ERR_ARGUMENT, problem);
        // low memory: a run loads what it needs when it comes to it, nothing is held for it
        if (image->engine->low_memory()) return SF_OK;
        npu_lock lock;
        select_image(*image->engine, width, height, 0, std::max(0, references));
        return SF_OK;
    });
}

int sf_image_generate(sf_image* image, const sf_image_request* request, sf_image_progress_callback on_progress,
                       void* user, uint8_t* rgb, int* count) {
    if (image == nullptr || request == nullptr || request->prompt_utf8 == nullptr || count == nullptr)
        return fail(SF_ERR_ARGUMENT, "null argument");
    if (!image->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*image));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *image->engine;
        check_image_model(engine);
        const int refs = request->reference == nullptr ? 0 : std::max(1, request->reference_count);
        check_argument(engine.size_problem(request->width, request->height, refs));
        check_argument(engine.steps_problem(request->steps));
        const bool from_image = request->start_image != nullptr;
        if (from_image && !engine.encodes()) return fail(SF_ERR_ARGUMENT, "The model has no VAE encoder: no image to image");
        if (request->mask != nullptr && !from_image) return fail(SF_ERR_ARGUMENT, "A mask needs the picture it masks (start_image)");
        if (from_image && !(request->strength > 0.f && request->strength <= 1.f))
            return fail(SF_ERR_ARGUMENT, "The strength of an image to image must be above 0, up to 1");
        set_sampling(engine, request->sampling);
        const size_t needed = static_cast<size_t>(request->width) * request->height * 3;
        if (const int rc = check_buffer(needed, rgb, count)) return rc;
        if (refs > 0 && needed > std::numeric_limits<size_t>::max() / static_cast<size_t>(refs))
            return fail(SF_ERR_ARGUMENT, "The references are too large for one call");
        if (!encode_prompts(*image, request->prompt_utf8, request->sampling, refs > 0, on_progress, user))
            return fail(SF_ERR_CANCELLED, "The image was cancelled");

        npu_lock lock;
        const release_after release{engine};
        select_image(engine, request->width, request->height, request->steps, refs);
        set_conditions(engine, request->prompt_utf8, request->sampling,
                       [&](const char* prompt) { set_prompt_condition(*image, prompt, refs > 0); });
        engine.set_noise(engine.seeded_noise(request->seed));
        if (refs > 0) engine.set_reference(request->reference, needed * refs);
        if (from_image)
            engine.set_start(engine.encode_image(request->start_image, request->width, request->height), request->strength);
        if (request->mask != nullptr) engine.set_mask(request->mask, request->width, request->height);
        if (!run_engine(engine, lock, on_progress, user)) return fail(SF_ERR_CANCELLED, "The image was cancelled");
        const std::vector<uint8_t> pixels = engine.rgb();
        if (pixels.size() != needed) return fail(SF_ERR_ENGINE, "The engine returned an image of another size");
        std::memcpy(rgb, pixels.data(), needed);
        return SF_OK;
    });
}

int sf_audio_info(sf_image* model, int32_t* sample_rate, int32_t* channels, float* max_seconds) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (model->music) {
        const open_diffusion::music::Info& i = model->music->info();
        if (sample_rate) *sample_rate = i.sample_rate;
        if (channels) *channels = i.channels;
        if (max_seconds) *max_seconds = i.max_seconds;
        return SF_OK;
    }
    if (!model->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*model));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *model->engine;
        if (!engine.is_audio()) return fail(SF_ERR_UNSUPPORTED, "The model makes images (sf_image_generate)");
        if (sample_rate) *sample_rate = engine.audio_sample_rate();
        if (channels) *channels = engine.audio_channels();
        if (max_seconds) *max_seconds = engine.audio_max_seconds();
        return SF_OK;
    });
}

int sf_audio_tasks(sf_image* model, int32_t* flags) {
    if (model == nullptr || flags == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (model->music) {
        *flags = model->music->info().tasks;
        return SF_OK;
    }
    if (!model->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*model));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *model->engine;
        if (!engine.is_audio()) return fail(SF_ERR_UNSUPPORTED, "The model makes images (sf_image_generate)");
        // reference audio is ACE-Step's (its timbre); Stable Audio 3 encodes a source but reads no reference
        const bool reference = engine.audio_encodes() && !engine.audio_seconds() && !engine.sound_effects();
        *flags = (engine.audio_encodes() ? SF_AUDIO_TASK_REPAINT : 0) | (reference ? SF_AUDIO_TASK_REFERENCE : 0) |
                 (engine.audio_covers() ? SF_AUDIO_TASK_COVER : 0) |
                 (engine.audio_base_tasks() ? SF_AUDIO_TASK_EXTRACT | SF_AUDIO_TASK_LEGO | SF_AUDIO_TASK_COMPLETE : 0);
        return SF_OK;
    });
}

int sf_audio_generate(sf_image* model, const sf_audio_request* request, sf_image_progress_callback on_progress,
                       void* user, float* samples, int* count) {
    if (model == nullptr || request == nullptr || request->caption_utf8 == nullptr || count == nullptr)
        return fail(SF_ERR_ARGUMENT, "null argument");
    if (model->music) return music_generate(*model->music, *request, on_progress, user, samples, count);
    if (!model->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*model));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *model->engine;
        if (!engine.is_audio()) return fail(SF_ERR_UNSUPPORTED, "The model makes images (sf_image_generate)");
        for (const char* text : {request->caption_utf8, request->lyrics_utf8, request->sampling.negative_utf8}) check_text(text);
        if (engine.audio_seconds()) return stable_audio_generate(*model, *request, on_progress, user, samples, count);
        if (engine.sound_effects()) return sound_effect_generate(*model, *request, on_progress, user, samples, count);
        // the task and its audio: a song from audio has its source's frames, or more of them where it is extended
        using Task = open_diffusion::Engine::AudioTask;
        if (request->task < SF_AUDIO_TEXT || request->task > SF_AUDIO_COMPLETE)
            return fail(SF_ERR_ARGUMENT, "Unknown task " + std::to_string(request->task));
        const bool base_task = request->task >= SF_AUDIO_EXTRACT;
        if (base_task && !engine.audio_base_tasks())
            return fail(SF_ERR_ARGUMENT, "Extract, lego and complete are tasks of ACE-Step's base model: this model does not have them");
        for (const char* text : {request->language, request->keyscale, request->timesignature, base_task ? request->track_utf8 : nullptr}) check_text(text);
        // complete takes a source or none; every other task but text to music needs one
        const bool has_source = request->source != nullptr && request->source_samples > 0;
        const bool sourced = request->task != SF_AUDIO_TEXT && (request->task != SF_AUDIO_COMPLETE || has_source);
        const Task task = request->task == SF_AUDIO_COVER ? Task::Cover : request->task == SF_AUDIO_REPAINT ? Task::Repaint
                          : request->task == SF_AUDIO_EXTRACT ? Task::Extract : request->task == SF_AUDIO_LEGO ? Task::Lego
                          : request->task == SF_AUDIO_COMPLETE ? Task::Complete : Task::Text;
        if (sourced && !has_source)
            return fail(SF_ERR_ARGUMENT, "The task needs source audio");
        if (sourced && !(task == Task::Cover ? engine.audio_covers() : engine.audio_encodes()))
            return fail(SF_ERR_ARGUMENT, task == Task::Cover ? "The model's folder has no audio tokenizer: it makes no covers"
                                                             : "The model's folder has no audio encoder: it takes no source audio");
        if (task == Task::Cover && request->cover_strength != 0.f && request->cover_strength != 1.f)
            return fail(SF_ERR_ARGUMENT, "A cover strength other than 1 is not supported yet");
        const bool referenced = request->reference != nullptr && request->reference_samples > 0;
        if (referenced && !engine.audio_encodes())
            return fail(SF_ERR_ARGUMENT, "The model's folder has no audio encoder: it takes no reference audio");
        int frames = request->seconds > 0.f ? engine.audio_frames(request->seconds) : 0;
        if (sourced) {
            const int have = engine.audio_source_frames(static_cast<size_t>(request->source_samples));
            if (have == 0) return fail(SF_ERR_ARGUMENT, "The source audio is shorter than a latent frame");
            // a cover, an extract and a complete are as long as the source; a repaint and a lego may extend it
            frames = task == Task::Cover || task == Task::Extract || task == Task::Complete ? have : std::max(frames, have);
        }
        const float seconds = sourced ? static_cast<float>(frames) / static_cast<float>(engine.audio_frames(1.f))
                                      : request->seconds;
        if (frames <= 0 || seconds > engine.audio_max_seconds() + 1e-3f)
            return fail(SF_ERR_ARGUMENT, "Unsupported length " + std::to_string(seconds) + " s (up to " +
                                          std::to_string(engine.audio_max_seconds()) + " s)");
        check_argument(engine.steps_problem(request->steps));
        set_sampling(engine, request->sampling);
        const size_t needed = engine.audio_frame_floats(frames);
        if (const int rc = check_buffer(needed, samples, count)) return rc;

        // the source's and the reference's latents, on the CPU before the NPU is taken; kept for the next song of them
        if ((sourced || referenced) && on_progress != nullptr && on_progress("encode", 0, 0, user) != 0)
            return fail(SF_ERR_CANCELLED, "The song was cancelled");
        engine.set_audio_source(sourced ? request->source : nullptr, static_cast<size_t>(std::max(request->source_samples, 0)),
                                task, request->repaint_start, request->repaint_end, frames);
        engine.set_audio_reference(referenced ? request->reference : nullptr,
                                   static_cast<size_t>(std::max(request->reference_samples, 0)));

        // the pipeline's two strings (export_acestep_text.py): the caption in its SFT template with the metadata,
        // the lyrics in theirs, each cut at its maximum with the end-of-text id appended
        const nlohmann::json& text = engine.text_entry();
        const nlohmann::json& cap = text.at("caption");
        const nlohmann::json& lyr = text.at("lyric");
        const std::string unknown = cap.value("unknown", std::string("N/A"));
        const std::string metas = fill_template(cap.at("metas").get<std::string>(), {
            {"bpm", request->bpm > 0 ? std::to_string(request->bpm) : unknown},
            {"timesignature", blank(request->timesignature) ? unknown : std::string(request->timesignature)},
            {"keyscale", blank(request->keyscale) ? unknown : std::string(request->keyscale)},
            {"duration", std::to_string(static_cast<int>(seconds))}});
        const std::string lyrics = fill_template(lyr.at("template").get<std::string>(), {
            {"language", blank(request->language) ? lyr.value("language", std::string("en")) : std::string(request->language)},
            {"lyrics", request->lyrics_utf8 == nullptr ? std::string() : std::string(request->lyrics_utf8)}});
        const int eos = text.at("eos_id").get<int>();
        const std::string caption = fill_template(cap.at("template").get<std::string>(), {
            // the task's instruction (pipeline_ace_step.py TASK_INSTRUCTIONS); the bundle's is text to music's
            {"instruction", acestep_instruction(request->task, base_task ? request->track_utf8 : nullptr,
                                                cap.at("instruction").get<std::string>())},
            {"caption", request->caption_utf8},
            {"metas", metas}});
        const std::vector<int32_t> caption_ids = acestep_text_ids(*model->tokenizer, caption, cap.at("max_tokens").get<size_t>(), eos);
        const std::vector<int32_t> lyric_ids = acestep_text_ids(*model->tokenizer, lyrics, lyr.at("max_tokens").get<size_t>(), eos);
        // the negative condition is the model's learned empty one, as long as the prompt's: there is no negative
        // text. Read on the CPU before the NPU is taken, and not again for the song that was read last
        if (on_progress != nullptr && on_progress("text", 0, 0, user) != 0)
            return fail(SF_ERR_CANCELLED, "The song was cancelled");
        for (int pass = engine.guidance() != 1.f ? 1 : 0; pass >= 0; --pass) {
            engine.condition(pass);
            engine.encode_text(caption_ids, lyric_ids);
        }

        npu_lock lock;
        const release_after release{engine};
        engine.select_audio_frames(frames, request->steps);
        for (int pass = engine.guidance() != 1.f ? 1 : 0; pass >= 0; --pass) {
            engine.condition(pass);
            engine.set_text(caption_ids, lyric_ids);
        }
        engine.set_noise(engine.seeded_noise(request->seed));
        if (!run_engine(engine, lock, on_progress, user)) return fail(SF_ERR_CANCELLED, "The song was cancelled");
        const std::vector<float>& audio = engine.audio();
        if (audio.size() != needed) return fail(SF_ERR_ENGINE, "The engine returned a song of another length");
        std::memcpy(samples, audio.data(), needed * sizeof(float));
        return SF_OK;
    });
}

int sf_video_info(sf_image* model, int32_t* first_frames, int32_t* frame_step, int32_t* max_tokens, float* frame_rate) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (!model->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*model));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *model->engine;
        if (!engine.is_video()) return fail(SF_ERR_UNSUPPORTED, "The model is not a video model");
        if (first_frames) *first_frames = engine.video_first_frames();
        if (frame_step) *frame_step = engine.video_frame_step();
        if (max_tokens) *max_tokens = engine.max_image_tokens();
        if (frame_rate) *frame_rate = engine.video_frame_rate();
        return SF_OK;
    });
}

int sf_video_generate(sf_image* model, const sf_video_request* request, sf_image_progress_callback on_progress,
                       void* user, uint8_t* rgb, int* count) {
    if (model == nullptr || request == nullptr || request->prompt_utf8 == nullptr || count == nullptr)
        return fail(SF_ERR_ARGUMENT, "null argument");
    if (!model->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*model));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *model->engine;
        if (!engine.is_video()) return fail(SF_ERR_UNSUPPORTED, "The model is not a video model");
        check_argument(engine.video_problem(request->width, request->height, request->frames));
        check_argument(engine.steps_problem(request->steps));
        set_sampling(engine, request->sampling);
        const size_t needed = static_cast<size_t>(request->frames) * request->width * request->height * 3;
        if (needed > static_cast<size_t>(std::numeric_limits<int>::max()))
            return fail(SF_ERR_ARGUMENT, "The video is too large for one call");
        if (const int rc = check_buffer(needed, rgb, count)) return rc;

        // the prompt in the model's template (bundle.json "text": LTX-2.5's <bos> first), cut at the model's limit;
        // its context is made on the CPU before the NPU is taken (seconds of CPU), so other models' calls run then
        if (!encode_prompts(*model, request->prompt_utf8, request->sampling, false, on_progress, user))
            return fail(SF_ERR_CANCELLED, "The video was cancelled");

        npu_lock lock;
        const release_after release{engine};
        engine.select_video(request->width, request->height, request->frames, request->frame_rate, request->steps);
        set_conditions(engine, request->prompt_utf8, request->sampling,
                       [&](const char* prompt) { set_prompt_condition(*model, prompt, false); });
        engine.set_noise(engine.seeded_noise(request->seed));
        if (!run_engine(engine, lock, on_progress, user, true)) return fail(SF_ERR_CANCELLED, "The video was cancelled");
        const std::vector<uint8_t>& frames = engine.video();
        if (frames.size() != needed) return fail(SF_ERR_ENGINE, "The engine returned a video of another size");
        std::memcpy(rgb, frames.data(), needed);
        return SF_OK;
    });
}

int sf_video_audio_info(sf_image* model, int32_t frames, int32_t* sample_rate, int32_t* channels, int32_t* samples) {
    if (model == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (!model->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*model));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *model->engine;
        if (!engine.is_video()) return fail(SF_ERR_UNSUPPORTED, "The model is not a video model");
        if (!engine.video_has_audio()) return fail(SF_ERR_UNSUPPORTED, "The model makes no sound");
        const size_t n = engine.video_audio_samples(frames);
        if (n > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            return fail(SF_ERR_ARGUMENT, "The sound is too long for one call");
        if (sample_rate) *sample_rate = engine.video_audio_rate();
        if (channels) *channels = engine.video_audio_channels();
        if (samples) *samples = static_cast<int32_t>(n);
        return SF_OK;
    });
}

int sf_video_audio(sf_image* model, float* samples, int* count) {
    if (model == nullptr || count == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (!model->engine) return fail(SF_ERR_UNSUPPORTED, no_engine(*model));
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::Engine& engine = *model->engine;
        if (!engine.is_video()) return fail(SF_ERR_UNSUPPORTED, "The model is not a video model");
        if (!engine.video_has_audio()) return fail(SF_ERR_UNSUPPORTED, "The model makes no sound");
        // the last video's, empty after a run that made none (select_video clears it)
        const std::vector<float>& audio = engine.video_audio();
        if (const int rc = check_buffer(audio.size(), samples, count)) return rc;
        if (!audio.empty()) std::memcpy(samples, audio.data(), audio.size() * sizeof(float));
        return SF_OK;
    });
}

} // extern "C"

// ---- speech (interface 14)

int sf_speech_info(sf_image* model, sf_speech_traits* info) {
    if (model == nullptr || info == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (!model->speech) return fail(SF_ERR_UNSUPPORTED, "The model is not a speech model");
    if (info->size < static_cast<int32_t>(offsetof(sf_speech_traits, npu) + sizeof(int32_t)))
        return fail(SF_ERR_ARGUMENT, "sf_speech_info.size is not set");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        const open_diffusion::speech::Info& i = model->speech->info();
        info->sample_rate = i.sample_rate;
        info->flags = i.flags;
        info->default_steps = i.default_steps;
        info->max_steps = i.max_steps;
        info->default_guidance = i.default_guidance;
        info->voices = i.voices.c_str();
        info->languages = i.languages.c_str();
        info->default_voice = i.default_voice.c_str();
        info->model = i.model.c_str();
        info->npu = model->speech->on_npu() ? 1 : 0;
        return SF_OK;
    });
}

// The request grows at its end only: a caller built against an older header sends the smaller size.
static_assert(offsetof(sf_speech_request, on_audio) == 88 && sizeof(sf_speech_request) == 104);

int sf_speech_generate(sf_image* model, const sf_speech_request* request, sf_image_progress_callback on_progress,
                       void* user, float* samples, int* count) {
    if (model == nullptr || request == nullptr || count == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (!model->speech) return fail(SF_ERR_UNSUPPORTED, "The model is not a speech model");
    if (request->size < static_cast<int32_t>(offsetof(sf_speech_request, guidance) + sizeof(float)))
        return fail(SF_ERR_ARGUMENT, "sf_speech_request.size is not set");
    if (request->text_utf8 == nullptr) return fail(SF_ERR_ARGUMENT, "text_utf8 is null");
    if (request->voice_audio != nullptr && (request->voice_samples <= 0 || request->voice_sample_rate <= 0))
        return fail(SF_ERR_ARGUMENT, "voice_audio needs voice_samples and voice_sample_rate");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        open_diffusion::speech::Request r;
        r.text = request->text_utf8;
        r.language = request->language != nullptr ? request->language : "";
        r.voice = request->voice != nullptr ? request->voice : "";
        if (request->voice_audio != nullptr) {
            r.voice_audio.assign(request->voice_audio, request->voice_audio + request->voice_samples);
            r.voice_rate = request->voice_sample_rate;
        }
        r.reference_text = request->reference_text_utf8 != nullptr ? request->reference_text_utf8 : "";
        r.instruction = request->instruction_utf8 != nullptr ? request->instruction_utf8 : "";
        r.speed = request->speed;
        r.duration = request->duration;
        r.seed = request->seed;
        r.steps = request->steps;
        r.guidance = request->guidance;
        if (!(r.speed >= 0.f) || !(r.duration >= 0.f) || r.steps < 0) return fail(SF_ERR_ARGUMENT, "a negative speed, duration or step count");
        // the speech while it is made, for a caller whose request holds the fields
        const bool live = request->size >= static_cast<int32_t>(offsetof(sf_speech_request, audio_user) + sizeof(void*)) && request->on_audio != nullptr;
        size_t handed = 0;
        const auto hand_over = [&](const float* a, size_t n) {
            handed += n;
            return request->on_audio(a, static_cast<int>(n), request->audio_user) == 0;
        };
        if (live) r.on_audio = hand_over;
        // a caller that only listens has no buffer to check: the request runs at once
        const bool buffered = !live || samples != nullptr;
        const int capacity = *count;
        if (buffered) {
            size_t bound = 0;
            try {
                bound = model->speech->bound(r);
            } catch (const std::invalid_argument& e) {
                return fail(SF_ERR_ARGUMENT, e.what());
            }
            if (const int rc = check_buffer(bound, samples, count)) return rc;
        }
        std::vector<float> pcm;
        try {
            // the lock only for a model whose generator runs on the NPU: the CPU models (NeuTTS, Supertonic, ...) neither
            // wait for another process's NPU work nor hold it up, and a language model that steps on the NPU (Qwen3 TTS,
            // Higgs Audio v3) takes it step by step itself
            std::optional<npu_lock> lock;
            if (model->speech->holds_npu()) lock.emplace();
            pcm = model->speech->generate(r, [&](const char* stage, int index, int total) {
                if (lock) lock->yield();
                return on_progress == nullptr || on_progress(stage, index, total, user) == 0;
            });
        } catch (const open_diffusion::Cancelled&) {
            if (live) *count = static_cast<int>(handed);
            return fail(SF_ERR_CANCELLED, "The speech was cancelled");
        } catch (const std::invalid_argument& e) {
            return fail(SF_ERR_ARGUMENT, e.what());
        }
        if (buffered) {
            if (pcm.size() > static_cast<size_t>(capacity))
                return fail(SF_ERR_ENGINE, "The speech is longer than its bound (" + std::to_string(pcm.size()) + " samples)");
            std::memcpy(samples, pcm.data(), pcm.size() * sizeof(float));
        }
        *count = static_cast<int>(pcm.size());
        return SF_OK;
    });
}

// ---- speech recognition of our own (interface 14)

namespace {

// A result and the strings its pointers point at; the registry finds it again in sf_asr_result_free.
struct asr_box {
    sf_asr_result r = {};
    std::string text, language;
    std::vector<std::string> word_texts, segment_texts, speaker_texts;
    std::vector<sf_asr_word> words;
    std::vector<sf_asr_segment> segments;
    std::vector<const char*> speakers;
};
std::mutex asr_boxes_mutex;
std::map<sf_asr_result*, std::unique_ptr<asr_box>> asr_boxes;

}  // namespace

int sf_asr_info(sf_image* model, sf_asr_traits* info) {
    if (model == nullptr || info == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    if (!model->asr) return fail(SF_ERR_UNSUPPORTED, "The model is not a speech recognizer");
    if (info->size < static_cast<int32_t>(offsetof(sf_asr_traits, npu) + sizeof(int32_t)))
        return fail(SF_ERR_ARGUMENT, "sf_asr_info.size is not set");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        const open_diffusion::asr::Info& i = model->asr->info();
        info->sample_rate = i.sample_rate;
        info->flags = i.flags;
        info->window_seconds = i.window_seconds;
        info->languages = i.languages.c_str();
        info->default_language = i.default_language.c_str();
        info->model = i.model.c_str();
        info->npu = model->asr->on_npu() ? 1 : 0;
        return SF_OK;
    });
}

int sf_asr_transcribe(sf_image* model, const sf_asr_request* request, sf_image_progress_callback on_progress, void* user,
                      sf_asr_result** out) {
    if (model == nullptr || request == nullptr || out == nullptr) return fail(SF_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    if (!model->asr) return fail(SF_ERR_UNSUPPORTED, "The model is not a speech recognizer");
    if (request->size < static_cast<int32_t>(offsetof(sf_asr_request, max_tokens) + sizeof(int32_t)))
        return fail(SF_ERR_ARGUMENT, "sf_asr_request.size is not set");
    if (request->count < 0 || (request->count > 0 && request->samples == nullptr) || request->sample_rate <= 0)
        return fail(SF_ERR_ARGUMENT, "samples, count and sample_rate");
    if (request->task != SF_ASR_TASK_TRANSCRIBE && request->task != SF_ASR_TASK_TRANSLATE)
        return fail(SF_ERR_ARGUMENT, "unknown task");
    return guarded(SF_ERR_ENGINE, [&]() -> int {
        // the model's limit (448, or its default where that is more)
        if (request->max_tokens < 0 || request->max_tokens > model->asr->info().max_tokens)
            return fail(SF_ERR_ARGUMENT, "max_tokens out of range (0 to " + std::to_string(model->asr->info().max_tokens) + ")");
        open_diffusion::asr::Request r;
        r.samples = request->samples;
        r.count = static_cast<size_t>(request->count);
        r.rate = request->sample_rate;
        r.language = request->language != nullptr ? request->language : "";
        r.translate = request->task == SF_ASR_TASK_TRANSLATE;
        r.timestamps = request->timestamps != 0;
        r.prompt = request->prompt_utf8 != nullptr ? request->prompt_utf8 : "";
        r.max_tokens = request->max_tokens;
        open_diffusion::asr::Result res;
        try {
            // the lock only for a recognizer whose encoder runs on the NPU, as sf_speech_generate's; a language model
            // that steps on the NPU takes it step by step itself, so another process's chat gets its tokens in between
            std::optional<npu_lock> lock;
            if (model->asr->holds_npu()) lock.emplace();
            res = model->asr->transcribe(r, [&](const char* stage, int index, int total) {
                if (lock) lock->yield();
                return on_progress == nullptr || on_progress(stage, index, total, user) == 0;
            });
        } catch (const open_diffusion::Cancelled&) {
            return fail(SF_ERR_CANCELLED, "The transcription was cancelled");
        } catch (const std::invalid_argument& e) {
            return fail(SF_ERR_ARGUMENT, e.what());
        }
        auto box = std::make_unique<asr_box>();
        box->text = std::move(res.text);
        box->language = std::move(res.language);
        for (const auto& w : res.words) box->word_texts.push_back(w.text);
        for (const auto& s : res.segments) box->segment_texts.push_back(s.text);
        for (size_t i = 0; i < res.words.size(); ++i)
            box->words.push_back({box->word_texts[i].c_str(), static_cast<float>(res.words[i].start),
                                  static_cast<float>(res.words[i].end), res.words[i].confidence});
        for (size_t i = 0; i < res.segments.size(); ++i)
            box->segments.push_back({box->segment_texts[i].c_str(), static_cast<float>(res.segments[i].start),
                                     static_cast<float>(res.segments[i].end)});
        box->r.text = box->text.c_str();
        box->r.language = box->language.c_str();
        box->r.word_count = static_cast<int32_t>(box->words.size());
        box->r.words = box->words.empty() ? nullptr : box->words.data();
        box->r.segment_count = static_cast<int32_t>(box->segments.size());
        box->r.segments = box->segments.empty() ? nullptr : box->segments.data();
        bool any_speaker = false;
        for (const auto& s : res.segments) {
            box->speaker_texts.push_back(s.speaker);
            any_speaker = any_speaker || !s.speaker.empty();
        }
        if (any_speaker) {
            for (const std::string& s : box->speaker_texts) box->speakers.push_back(s.c_str());
            box->r.segment_speakers = box->speakers.data();
        }
        box->r.windows = res.windows;
        box->r.audio_seconds = static_cast<float>(static_cast<double>(request->count) / request->sample_rate);
        box->r.encode_seconds = static_cast<float>(res.encode_seconds);
        box->r.decode_seconds = static_cast<float>(res.decode_seconds);
        sf_asr_result* p = &box->r;
        {
            std::lock_guard<std::mutex> g(asr_boxes_mutex);
            asr_boxes.emplace(p, std::move(box));
        }
        *out = p;
        return SF_OK;
    });
}

void sf_asr_result_free(sf_asr_result* result) {
    if (result == nullptr) return;
    std::lock_guard<std::mutex> g(asr_boxes_mutex);
    asr_boxes.erase(result);
}

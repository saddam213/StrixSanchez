// Music from audio.cpp's GGUF files of the models that write a song with a language model: HeartMuLa 3B
// (music_heartmula.cpp), ACE Music V1 Flash (music_acemusic.cpp) and YuE2 3B (music_yue2.cpp). The language model is a
// token-by-token generator with its Q8_0 weights kept 8-bit (cpu_decoder.hpp; ACE Music's is a Qwen3.5 stack of its
// own); its steps run on the NPU where the LM-NPU2 set has a program of the decoder's shape (npu_lm_set.hpp, README
// "Token steps on the NPU"), else on the CPU. YuE2's NAR, the blocks of HeartMuLa's flow, the matrix products of ACE
// Music's DiT and the blocks of its spectral decoder run on the NPU, each with a kernel set of its own
// (music_yue2_npu.hpp, music_heartmula_npu.hpp, music_acemusic_dit_npu.hpp, music_acemusic_npu.hpp); the other decoders
// run on the CPU. Loaded with sf_image_load_paths like a music bundle (sf_model_kind: SF_MODEL_AUDIO); the songs come
// from sf_audio_generate (StrixFlow.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "device_runtime.hpp"
#include "kernel_store.hpp"

namespace open_diffusion {

namespace gguf { class File; }

namespace music {

// What a request asks for (StrixFlow.h sf_audio_request).
struct Request {
    std::string caption, lyrics, language;
    float seconds = 0.f;                            // 0: the model's default
    int steps = 0;                                  // 0: the model's
    uint64_t seed = 0;
    float guidance = 0.f;                           // 0: the model's
    int task = 0;                                   // SF_AUDIO_*: text to music (0) only
    std::string route;                              // YuE2's planning route: "full" (""), "melody" or "off"
};

struct Info {
    int sample_rate = 48000, channels = 2;
    float max_seconds = 0.f, default_seconds = 0.f;
    int default_steps = 0, max_steps = 0;
    float default_guidance = 0.f;
    int32_t tasks = 0;                              // SF_AUDIO_TASK_*
    int32_t sampling = 0;                           // SF_SAMPLING_* (guidance; a step count of the caller's)
    std::string model;                              // "heartmula" / "ace_music"
};

// A tokenizer.json of the GGUF, made by the caller from its bytes: a text's ids (added tokens written in the text are
// those tokens), ids back to text (special tokens kept), a token's id (-1: none).
struct Tokenizer {
    std::function<std::vector<int32_t>(const std::string& text)> encode;
    std::function<std::string(const std::vector<int32_t>& ids)> decode;
    std::function<int32_t(const std::string& token)> id;
};
using MakeTokenizer = std::function<Tokenizer(const std::string& tokenizer_json)>;
// stage ("text", "step", "decode"), index, count; false cancels (Cancelled is thrown).
using Progress = std::function<bool(const char* stage, int index, int count)>;

// "heartmula" for a GGUF of audio.cpp's heartmula family this library runs, else "" with *why.
std::string family_of(const gguf::File& g, std::string* why = nullptr);
// Whether path is (or is a folder holding exactly one) such GGUF file; the file in *file. Reads its header only.
bool is_model(const std::filesystem::path& path, std::filesystem::path* file = nullptr, std::string* why = nullptr);

struct Options {
    bool low_memory = false;                        // the codec loaded for a song's decode and released after it
    // The model's own kernel set, YuE2's (music_yue2_npu.hpp), HeartMuLa's (music_heartmula_npu.hpp) or that of ACE Music's
    // decoder (music_acemusic_npu.hpp), the one of ACE Music's flow transformer (music_acemusic_dit_npu.hpp), and the device;
    // null: what a set would run stays on the CPU
    std::shared_ptr<const KernelStore> kernels, dit_kernels;
    const flm_rt::device* device = nullptr;
};

// One model's generator (music_heartmula.cpp).
class Generator {
public:
    virtual ~Generator() = default;
    virtual const Info& info() const = 0;
    // The most floats generate() returns for the request (checked: an empty caption, a task the model does not have
    // throw std::invalid_argument here, before anything runs).
    virtual size_t bound(const Request& r) = 0;
    // The song, float32 with the channels interleaved at info().sample_rate; it may end before the request's length
    // (the model's end of song).
    // A model with parts on the NPU takes the NPU lock itself, for as long as the device works (a token step, an
    // evaluation of YuE2's acoustic stage, a stack of HeartMuLa's flow): the caller holds none.
    virtual std::vector<float> generate(const Request& r, const Progress& progress) = 0;
};

class Model {
public:
    // Throws naming what failed.
    Model(const std::filesystem::path& file, const MakeTokenizer& make_tokenizer, Options options);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Info& info() const { return gen_->info(); }
    size_t bound(const Request& r) { return gen_->bound(r); }
    std::vector<float> generate(const Request& r, const Progress& progress) { return gen_->generate(r, progress); }

private:
    std::unique_ptr<Generator> gen_;
};

// HeartMuLa (music_heartmula.cpp)
bool is_heartmula(const gguf::File& g, std::string* why);
std::unique_ptr<Generator> make_heartmula(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, Options options);
// ACE Music V1 Flash (music_acemusic.cpp)
bool is_acemusic(const gguf::File& g, std::string* why);
std::unique_ptr<Generator> make_acemusic(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, Options options);
// YuE2 3B (music_yue2.cpp): the model GGUF of a folder that also holds its VAE GGUF and the tiktoken vocabulary
bool is_yue2(const gguf::File& g, std::string* why);
std::unique_ptr<Generator> make_yue2(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer, Options options);

}  // namespace music
}  // namespace open_diffusion

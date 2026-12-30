// A checkpoint a user gives for a model's transformer, its tensors by name, mapped read-only: a safetensors file, the
// shards of one (a folder with its *.safetensors.index.json, or with *.safetensors only, or one shard of a set
// "<name>-00001-of-00003.safetensors": the whole set), or a GGUF file. transformer_pack.cpp packs the transformer's
// files from it.
//
// Types read: F32, F16, BF16, F8_E4M3 and F8_E5M2 (with ComfyUI's per-tensor scale: "<module>.scale_weight" of a
// "scaled_fp8" file, or "<module>.weight_scale" of its newer quantized files, a single value; and torchao's FP8 of
// unsloth's files, "<module>._weight_qdata" with "<module>._weight_scale" per row or per tensor, seen as
// "<module>.weight"; a block-scaled tensor is refused), and the GGUF block types gguf::dequantize reads (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K .. Q6_K). Any other
// type is named in problem() and refused when read. A tensor's data is decoded where it is read (a weight at a time),
// so the source is never in memory as a whole beyond its mapping.
//
// A source is untrusted input: every offset, size and shape is checked against its file before it is used.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace open_diffusion {

namespace gguf { class File; }

namespace tensors {

struct Info {
    std::vector<int64_t> shape;
    std::string type;                // "F32", "BF16", "F8_E4M3", ..., or a GGML type's name ("Q4_K")
    uint64_t count = 0;              // values
    uint64_t block = 1;              // values per block of its type (a read starts and ends on a block)
    int file = 0;                    // which of files()
    uint64_t offset = 0, bytes = 0;  // its data in that file
    uint32_t ggml = UINT32_MAX;      // a GGUF tensor's GGML type
    std::string scale;               // the tensor of its scale (scaled FP8), "" for none
    bool scale_rows = false;         // one scale per row (torchao's PerRow FP8), else one for the tensor
    std::string problem;             // why read() cannot read it ("" when it can)
};

class Source {
public:
    // Opens path (a file or a folder); throws naming what it is not.
    explicit Source(const std::filesystem::path& path);
    ~Source();
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    const std::filesystem::path& path() const { return path_; }
    // The files it reads: the file, or every shard.
    const std::vector<std::filesystem::path>& files() const { return files_; }
    std::string format() const { return gguf_ ? "gguf" : "safetensors"; }
    // safetensors' __metadata__ entries; a GGUF's string values (general.architecture ...).
    const std::map<std::string, std::string>& metadata() const { return metadata_; }

    const std::map<std::string, Info>& tensors() const { return tensors_; }
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const Info& info(const std::string& name) const;
    // Values [first, first + count) of the flattened tensor as float32 into dst; first and count whole blocks of its
    // type. Throws for a type not read (its problem()).
    void read(const std::string& name, uint64_t first, uint64_t count, float* dst) const;
    // The whole tensor.
    std::vector<float> floats(const std::string& name) const;

private:
    struct Mapped;
    void open_safetensors(const std::filesystem::path& file);
    std::filesystem::path path_;
    std::vector<std::filesystem::path> files_;
    std::vector<std::unique_ptr<Mapped>> maps_;
    std::shared_ptr<const gguf::File> gguf_;
    std::map<std::string, Info> tensors_;
    std::map<std::string, std::string> metadata_;
};

// FP8 values as float32 (exact): E4M3 ("float8_e4m3fn": no infinities, S.1111.111 is NaN) and E5M2.
float e4m3_to_float(uint8_t v);
float e5m2_to_float(uint8_t v);

}  // namespace tensors
}  // namespace open_diffusion

// A GGUF file's metadata and tensors, mapped read-only: what the upscalers (upscaler.cpp) and the models packed from
// audio.cpp's GGUF files (sa3_pack.hpp, Stable Audio 3) read. The tensor data types read are F32, F16, BF16, Q8_0
// (blocks of 32 int8 values and an fp16 scale) and Q4_0 (blocks of 32 4-bit values and an fp16 scale); any other type is
// named ("GGML type <n>") and refused when read.
//
// audio.cpp's files ("general.architecture" "audiocpp") name a tensor whose name is longer than GGUF's 64 bytes
// "_audiocpp.<i>" and give every tensor's real name in "audiocpp.tensor_names" (in the tensors' order) and its PyTorch
// shape in "audiocpp.tensor_shapes" / "audiocpp.tensor_ranks"; those names and shapes are the tensors' here. The model's
// small files (its configs, tokenizer) are "audiocpp.embedded_files.*": names, offsets (count + 1) and the bytes.
//
// A GGUF file is untrusted input: every count, offset and size is checked against the file before it is used.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace open_diffusion::gguf {

// GGML tensor types read here (Q4_0: blocks of 32 4-bit values and an fp16 scale, (q - 8) d; MiniMax Music 3's and
// YuE2's Q4_0 files)
enum Type : uint32_t { kF32 = 0, kF16 = 1, kQ4_0 = 2, kQ8_0 = 8, kBF16 = 30 };

// One Q4_0 block (18 bytes: fp16 d, 16 bytes of nibbles: values 0-15 low, 16-31 high) as the Q8_0 block of the same
// values (34 bytes: the same d, q - 8 as int8): exact.
void q4_0_to_q8_0(const uint8_t* q4, uint8_t* q8);

// The block of a GGML type that dequantize() reads: values per block and bytes per block (F32, F16, BF16: 1 value;
// Q4_0, Q4_1, Q5_0, Q5_1, Q8_0: 32; the K-quants Q2_K, Q3_K, Q4_K, Q5_K, Q6_K: 256). False for any other type.
bool block_of(uint32_t type, uint64_t* values, uint64_t* bytes);
// The name of a GGML type ("Q4_K", "GGML type <n>" for one not known here).
std::string type_label(uint32_t type);
// count values of a tensor of `type` whose blocks start at `data` (count a whole number of blocks) as float32, in
// ggml's own order of operations without fused multiply-adds (gguf-py's dequantize gives the same floats). Throws for
// a type block_of does not take. File::floats reads only F32, F16, BF16, Q8_0 and Q4_0, as before.
void dequantize(uint32_t type, const uint8_t* data, uint64_t count, float* dst);

struct Tensor {
    std::vector<int64_t> shape;          // PyTorch order (GGUF's dimensions reversed, or audiocpp.tensor_shapes)
    uint32_t type = 0;
    std::string type_name;               // "F32", "F16", "BF16", "Q8_0" or "GGML type <n>"
    uint64_t offset = 0;                 // of its data in the file
    uint64_t bytes = 0;
    uint64_t count() const;
};

float half_to_float(uint16_t h);
float bf16_to_float(uint16_t h);

class File {
public:
    // Maps the file and reads and checks its header (every tensor's extent against the file). header_only marks a check
    // of what a file is and changes nothing: the metadata (its arrays, the embedded files) is read from the mapped file
    // too, and a tensor's pages are read only when its data is. A file that does not parse is closed before the
    // constructor throws. Throws naming the file and what is wrong.
    explicit File(const std::filesystem::path& path, bool header_only = false);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    const std::filesystem::path& path() const { return path_; }
    uint64_t size() const { return size_; }

    // metadata
    bool has(const std::string& key) const;
    std::string string(const std::string& key) const;          // a string value; throws when missing or another type
    std::string string_or(const std::string& key, const std::string& fallback) const;
    int64_t integer(const std::string& key) const;             // an integer value of any width
    std::vector<std::string> strings(const std::string& key) const;   // an array of strings

    // the model's embedded files (audiocpp.embedded_files): whether it has one, and its bytes
    bool has_file(const std::string& name) const;
    std::vector<char> file(const std::string& name) const;

    // tensors, by their real name
    bool has_tensor(const std::string& name) const { return tensors_.count(name) != 0; }
    const Tensor& tensor(const std::string& name) const;
    std::vector<std::string> tensor_names() const;
    // A tensor's data in the mapped file (its type's encoding, Tensor::bytes of it).
    const uint8_t* data(const Tensor& t) const { return data_ + t.offset; }
    // The tensor's values as float32 (its type decoded); throws for a type not read here or an unmapped file.
    std::vector<float> floats(const std::string& name) const;
    // The same into dst, which holds count() floats.
    void floats(const std::string& name, float* dst) const;
    // The tensor's values, checked to have `count` of them (its shape may differ by ones: [1, 256, 1] for [256]).
    std::vector<float> floats(const std::string& name, uint64_t count) const;

private:
    struct Value {
        uint32_t type = 0;               // GGUF value type
        uint32_t elem = 0;               // an array's element type
        uint64_t count = 0;              // an array's elements
        uint64_t offset = 0;             // where its data is (a scalar's, or an array's first element)
        std::string text;                // a string
        std::vector<std::string> texts;  // an array of strings (read when it is small)
        int64_t integer = 0;
    };
    const Value& value(const std::string& key) const;
    std::vector<uint64_t> u64s(const std::string& key) const;
    void map();
    void release();                      // unmaps and closes the file

    std::filesystem::path path_;
    uint64_t size_ = 0;
    std::map<std::string, Value> kv_;
    std::map<std::string, Tensor> tensors_;
    std::vector<std::string> order_;     // the tensors' names as stored, in order
    std::map<std::string, std::pair<uint64_t, uint64_t>> files_;   // embedded file -> (offset, bytes) in the file
    void* file_ = nullptr;               // HANDLE
    void* mapping_ = nullptr;            // HANDLE
    const uint8_t* data_ = nullptr;
};

}  // namespace open_diffusion::gguf

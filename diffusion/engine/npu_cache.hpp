// The packed-weight cache of a model read from a GGUF file (audio.cpp's), shared by the families packed at their first
// load (Stable Audio 3: sa3_pack.cpp; the speech generators: speech_pack.cpp), and dit_gemm's weight packing.
//
// A model's packed files are kept in a folder beside the GGUF, "<file>.npu-cache\", or where that cannot be written in
// %LOCALAPPDATA%\StrixFlow\npu-cache\<name>-<hash of the path>\. cache.json holds the key they were made for: the
// packing's format, the family and its kernel layout, the GGUF's name, size, write time and the SHA-256 of its first
// MiB, and the size of every file; a load whose key differs, or that finds a file of another size, packs again. Files
// are written as "<name>.part" and renamed, cache.json last, so a pack that stopped half way is packed again.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace open_diffusion {

namespace gguf { class File; }

namespace npu_cache {

// SHA-256 of n bytes, lower case hex.
std::string hex_sha256(const uint8_t* data, size_t n);

// dit_gemm's B packing (designs/dit_gemm/pack.py pack_b): B [K, N] row-major float32 as bfp16ebs8 in the order the
// kernel's B fill walks, K N 9 / 8 bytes at out. K a multiple of 64, N of 128.
void pack_b(const float* b, size_t K, size_t N, uint8_t* out);

// 8 weights in two bfp16ebs8 terms of 9 bytes each, hi the values' and lo what hi leaves of them: dit_conv's "two" sets
// (designs/dit_conv/conv_pack.py pack_conv_two).
void encode_two(const float* x, uint8_t* hi, uint8_t* lo);

void write_all(const std::filesystem::path& path, const void* data, size_t bytes);

// The cache key of a GGUF: {format, family, layout, gguf {name, bytes, time, head_sha256}, files {name: bytes}}.
nlohmann::json key_of(const gguf::File& g, const std::string& format, const std::string& family, const std::string& layout,
                      const std::map<std::string, uint64_t>& files);

// Writes the cache's files into dir: called with the folder, it writes each file of the key as "<name>.part".
using Packer = std::function<void(const std::filesystem::path& dir)>;

// The cache folder of the GGUF g for key: as it is when cache.json matches the key, every file of it has its size and
// every file of `also` (written by pack, not part of the key) exists, else packed by pack (every .part file it wrote
// renamed, then cache.json). One pack at a time in the process. Throws naming what failed. With a cache root set
// (set_root), the folder is "<root>\<name>-<hash of the path>" instead of beside the file or in local app data.
// part: a folder in it, with a cache.json of its own (ACE Music's second kernel set: each is packed and checked by itself).
std::filesystem::path ensure(const gguf::File& g, const nlohmann::json& key, const Packer& pack,
                             const std::vector<std::string>& also = {}, const std::string& part = {});

// The same for any source: the first folder of dirs that holds the key's cache, else the first that can be written,
// packed. Each folder under the same named mutex across processes.
std::filesystem::path ensure_in(const std::vector<std::filesystem::path>& dirs, const nlohmann::json& key,
                                const Packer& pack);
// Whether dir holds the cache of key (a check only; nothing is written).
bool ready(const std::filesystem::path& dir, const nlohmann::json& key);

// The cache root of the process (sf_set_cache_dir), "" for the default places.
void set_root(const std::string& root);
std::string root();

// dit_gemm's B packing of the N tiles [nt_first, nt_first + nt_count) of B [K, N] (row stride N): their bytes, which
// are where pack_b puts them less nt_first * K * 128 * 9 / 8.
void pack_b_tiles(const float* b, size_t K, size_t N, size_t nt_first, size_t nt_count, uint8_t* out);

// fn(i) for i in [0, n) on up to 16 threads; the first exception is rethrown after all have stopped.
void parallel_for(size_t n, const std::function<void(size_t)>& fn);

}  // namespace npu_cache
}  // namespace open_diffusion

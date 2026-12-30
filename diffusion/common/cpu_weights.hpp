// Loading the CPU components' weights (the *_text.hpp encoders, the *_vae.hpp and oobleck.hpp decoders,
// vae_encoder.hpp) through a bundle entry: its "file" and its "tensors" index (name -> offset, shape, layout and,
// for the decoders, dtype).
//
//   WeightBlock    bytes [lo, hi) of a file in memory, 4096-aligned, read by cpu_text.hpp's read_file.
//   TensorIndex    an entry's index: a tensor's entry, checked against its expected shape, layout and dtype.
//   FileWeights    a decoder's weights while it loads: its whole file in one block; a tensor is checked to lie in it,
//                  64-byte aligned.
//   TextWeights    a text encoder's weights: every tensor but the embedding tables (layout "rows"), one block a file
//                  (a model can read part of them from another bundle's file); bf16 tensors, fp32 copies, Linears.
//   EmbeddingRows  an embedding table left in its file: a prompt's rows are read when it is encoded.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "bounds.hpp"
#include "cpu_text.hpp"

namespace open_diffusion::cpu_text {

// Frees what ::operator new(n, std::align_val_t(4096)) gave.
struct PageFree {
    void operator()(void* p) const { ::operator delete(p, std::align_val_t(4096)); }
};

// The elements of a shape; throws when the product overflows (a shape from a tensor index).
inline uint64_t elements(const std::vector<size_t>& shape) { return checked_elements(shape, "a tensor's shape"); }

// The bytes of a bf16 tensor of `shape`, overflow-checked.
inline uint64_t bf16_bytes(const std::vector<size_t>& shape) { return checked_mul(elements(shape), 2, "a tensor's shape"); }

// Bytes [lo, hi) of file in memory, 4096-aligned (room for the size rounded up to 4096), in one read on `threads`
// threads.
struct WeightBlock {
    std::filesystem::path file;
    uint64_t lo = 0, hi = 0;
    std::unique_ptr<char, PageFree> data;

    WeightBlock() = default;
    WeightBlock(std::filesystem::path f, uint64_t first, uint64_t end, size_t threads)
        : file(std::move(f)), lo(first), hi(end) {
        data.reset(static_cast<char*>(::operator new((hi - lo + 4095) / 4096 * 4096, std::align_val_t(4096))));
        read_file(file, lo, hi - lo, data.get(), threads);
    }

    // The byte at offset of the file
    const char* at(uint64_t offset) const { return data.get() + (offset - lo); }
};

// A bundle entry's "tensors" (a copy, so that it does not depend on the entry's lifetime). Errors start with `what`
// ("h3: vae weight ").
class TensorIndex {
public:
    TensorIndex() = default;
    TensorIndex(const nlohmann::json& tensors, std::string what) : tensors_(tensors), what_(std::move(what)) {}

    const nlohmann::json& tensors() const { return tensors_; }
    const std::string& what() const { return what_; }
    bool contains(const std::string& name) const { return tensors_.contains(name); }

    // name's entry, checked against shape, layout and dtype (null: not checked).
    const nlohmann::json& find(const std::string& name, const std::vector<size_t>& shape, const char* layout,
                               const char* dtype = nullptr) const {
        const nlohmann::json& t = tensors_.at(name);
        if (t.at("shape").get<std::vector<size_t>>() != shape || (layout && t.at("layout").get<std::string>() != layout) ||
            (dtype && t.at("dtype").get<std::string>() != dtype))
            throw std::runtime_error(what_ + name + " has another shape");
        return t;
    }

private:
    nlohmann::json tensors_;
    std::string what_;
};

// A decoder's weights while it loads: its whole file in one read and the entry's index. tensor() checks the stored
// shape, layout and dtype (bf16 or f32) and that the tensor starts at a multiple of 64 bytes inside the file; release()
// hands the memory to the decoder, which keeps the pointers.
class FileWeights {
public:
    FileWeights(const std::filesystem::path& file, const nlohmann::json& tensors, std::string what, size_t threads)
        : block_(file, 0, std::filesystem::file_size(file), threads), index_(tensors, std::move(what)) {}

    const void* tensor(const std::string& name, const std::vector<size_t>& shape, const char* layout, bool bf16) const {
        const nlohmann::json& t = index_.find(name, shape, layout, bf16 ? "bf16" : "f32");
        const uint64_t n = checked_mul(elements(shape), bf16 ? 2 : 4, index_.what() + name), at = t.at("offset").get<uint64_t>();
        if (at % 64 || !in_range(at, n, block_.hi))
            throw std::runtime_error(index_.what() + name + " is outside " + block_.file.string());
        return block_.at(at);
    }

    WeightBlock release() { return std::move(block_); }

private:
    WeightBlock block_;
    TensorIndex index_;
};

// An embedding table left in its file (bf16 [vocab, dim], layout "rows"). Errors start with model ("h3").
struct EmbeddingRows {
    std::filesystem::path file;
    uint64_t offset = 0;
    size_t dim = 0;
    std::string model;

    // The rows of ids, bf16, into rows (row stride ld).
    void read(const std::vector<int32_t>& ids, uint16_t* rows, size_t ld) const {
        std::ifstream f(file, std::ios::binary);
        for (size_t t = 0; t < ids.size(); ++t) {
            f.seekg(static_cast<std::streamoff>(offset + static_cast<uint64_t>(ids[t]) * dim * 2));
            f.read(reinterpret_cast<char*>(rows + t * ld), static_cast<std::streamsize>(dim * 2));
            if (!f) throw std::runtime_error(model + ": cannot read the embedding table in " + file.string());
        }
    }

    // The same in fp32: x [ids.size(), dim].
    void read(const std::vector<int32_t>& ids, float* x) const {
        std::vector<uint16_t> row(dim);
        std::ifstream f(file, std::ios::binary);
        for (size_t t = 0; t < ids.size(); ++t) {
            f.seekg(static_cast<std::streamoff>(offset + static_cast<uint64_t>(ids[t]) * dim * 2));
            f.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(dim * 2));
            if (!f) throw std::runtime_error(model + ": cannot read the embedding table in " + file.string());
            for (size_t i = 0; i < dim; ++i) x[t * dim + i] = bf16_to_f32(row[i]);
        }
    }
};

// A text encoder's weights (bf16): of each part, a file and the index of the tensors read from it (the entry's "file"
// and "tensors" first; then, where a model reads part of its weights from another bundle's file, that file's), every
// tensor but those of layout "rows" (the embedding tables, which stay in their files) in one read. A tensor is in one
// part. f32() makes fp32 copies, kept here with the blocks, so the encoder's pointers stay valid as long as this does.
// Errors start with model ("h3").
class TextWeights {
public:
    struct Part {
        const nlohmann::json* tensors;
        std::filesystem::path file;
    };

    TextWeights() = default;
    TextWeights(const std::string& model, const std::vector<Part>& parts, size_t threads) : model_(model) {
        for (size_t i = 0; i < parts.size(); ++i) {
            const nlohmann::json& index = *parts[i].tensors;
            for (size_t j = 0; j < i; ++j)
                for (const auto& t : index.items())
                    if (parts[j].tensors->contains(t.key()))
                        throw std::runtime_error(model_ + ": text weight " + t.key() + " is in two files");
            uint64_t lo = std::numeric_limits<uint64_t>::max(), hi = 0;
            for (const auto& t : index.items()) {
                if (t.value().at("layout").get<std::string>() == "rows") continue;
                const uint64_t at = t.value().at("offset").get<uint64_t>();
                lo = std::min(lo, at);
                hi = std::max(hi, checked_add(at, bf16_bytes(t.value().at("shape").get<std::vector<size_t>>()),
                                              model_ + ": text weight " + t.key()));
            }
            if (hi <= lo || std::filesystem::file_size(parts[i].file) < hi)
                throw std::runtime_error(model_ + ": " + parts[i].file.string() + " is too short");
            parts_.push_back({TensorIndex(index, model_ + ": text weight "), WeightBlock(parts[i].file, lo, hi, threads)});
        }
    }

    // name's bf16 data, checked against its stored shape and layout and to lie inside its part's block.
    const uint16_t* tensor(const std::string& name, const std::vector<size_t>& shape, const char* layout) const {
        const Block& p = part(name);
        const nlohmann::json& t = p.index.find(name, shape, layout);
        const uint64_t at = t.at("offset").get<uint64_t>();
        if (at < p.block.lo || !in_range(at - p.block.lo, bf16_bytes(shape), p.block.hi - p.block.lo))
            throw std::runtime_error(model_ + ": text weight " + name + " is outside " + p.block.file.string());
        return reinterpret_cast<const uint16_t*>(p.block.at(at));
    }

    // An fp32 copy of a "plain" tensor; with add, bf16 + add for every value (so an add of 0 turns -0.0 into +0.0).
    const float* f32(const std::string& name, const std::vector<size_t>& shape) {
        const uint16_t* w = tensor(name, shape, "plain");
        std::vector<float> v(elements(shape));
        for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_f32(w[i]);
        return keep(std::move(v));
    }
    const float* f32(const std::string& name, const std::vector<size_t>& shape, float add) {
        const uint16_t* w = tensor(name, shape, "plain");
        std::vector<float> v(elements(shape));
        for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_f32(w[i]) + add;
        return keep(std::move(v));
    }

    // Keeps fp32 values made at load (a bias summed from tensors, a reordered table); returns where they are.
    const float* keep(std::vector<float> v) {
        store_.push_back(std::move(v));
        return store_.back().data();
    }

    // A Linear [out, in] of layout "panel64", with bias (or null).
    Linear linear(const std::string& name, size_t out, size_t in, const float* bias = nullptr) const {
        if (out % 16 || in % 2) throw std::runtime_error(model_ + ": text weight " + name + " cannot be packed");
        Linear L;
        L.w = tensor(name, {out, in}, "panel64");
        L.b = bias;
        L.out = out;
        L.in = in;
        return L;
    }

    // The embedding table name, [vocab, dim] of layout "rows", inside its file.
    EmbeddingRows embedding(const std::string& name, size_t vocab, size_t dim) const {
        const Block& p = part(name);
        const nlohmann::json& t = p.index.tensors().at(name);
        const uint64_t offset = t.at("offset").get<uint64_t>();
        if (t.at("shape").get<std::vector<size_t>>() != std::vector<size_t>{vocab, dim} ||
            t.at("layout").get<std::string>() != "rows" ||
            !in_range(offset, bf16_bytes({vocab, dim}), std::filesystem::file_size(p.block.file)))
            throw std::runtime_error(model_ + ": unknown embedding table");
        return EmbeddingRows{p.block.file, offset, dim, model_};
    }

private:
    struct Block {
        TensorIndex index;
        WeightBlock block;
    };

    const Block& part(const std::string& name) const {
        for (const Block& p : parts_)
            if (p.index.contains(name)) return p;
        throw std::runtime_error(model_ + ": the text entry has no tensor " + name);
    }

    std::string model_;
    std::vector<Block> parts_;
    std::vector<std::vector<float>> store_;
};

// A text entry's parts: its "file" and "tensors", then, for a user's transformer (transformer_pack.cpp), its "overlay":
// the tensors of the transformer's checkpoint the text path reads, in a file of their own (none in a model folder's
// own bundle). path(name) finds a weight file.
template <class PathOf>
std::vector<TextWeights::Part> text_parts(const nlohmann::json& text, const PathOf& path) {
    std::vector<TextWeights::Part> parts{{&text.at("tensors"), path(text.at("file").template get<std::string>())}};
    if (text.contains("overlay"))
        parts.push_back({&text.at("overlay").at("tensors"), path(text.at("overlay").at("file").template get<std::string>())});
    return parts;
}

}  // namespace open_diffusion::cpu_text

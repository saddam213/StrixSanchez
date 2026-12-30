// A GGUF file's metadata and tensors. See gguf.hpp.
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace fs = std::filesystem;

namespace open_diffusion::gguf {

namespace {

std::string utf8(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

// GGUF value types
enum : uint32_t { kU8, kI8, kU16, kI16, kU32, kI32, kF32v, kBool, kString, kArray, kU64, kI64, kF64 };

int scalar_size(uint32_t t) {
    switch (t) {
    case kU8: case kI8: case kBool: return 1;
    case kU16: case kI16: return 2;
    case kU32: case kI32: case kF32v: return 4;
    case kU64: case kI64: case kF64: return 8;
    default: return 0;
    }
}

// A bounds-checked reader over the mapped file.
struct Cursor {
    const uint8_t* data;
    uint64_t size, at;
    void need(uint64_t n) const {
        if (n > size || at > size - n) throw std::runtime_error("it ends inside its header");
    }
    template <class T>
    T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, data + at, sizeof(T));
        at += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (n > (uint64_t(1) << 26)) throw std::runtime_error("a string of its header is too long");
        need(n);
        std::string s(reinterpret_cast<const char*>(data + at), static_cast<size_t>(n));
        at += n;
        return s;
    }
    void skip(uint64_t n) {
        need(n);
        at += n;
    }
};

int64_t read_integer(const uint8_t* p, uint32_t t) {
    switch (t) {
    case kU8: return *p;
    case kI8: return static_cast<int8_t>(*p);
    case kBool: return *p != 0;
    case kU16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
    case kI16: { int16_t v; std::memcpy(&v, p, 2); return v; }
    case kU32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
    case kI32: { int32_t v; std::memcpy(&v, p, 4); return v; }
    case kU64: { uint64_t v; std::memcpy(&v, p, 8); return static_cast<int64_t>(v); }
    case kI64: { int64_t v; std::memcpy(&v, p, 8); return v; }
    default: return 0;
    }
}

std::string type_name(uint32_t t) {
    switch (t) {
    case kF32: return "F32";
    case kF16: return "F16";
    case kBF16: return "BF16";
    case kQ8_0: return "Q8_0";
    case kQ4_0: return "Q4_0";
    default: return "GGML type " + std::to_string(t);
    }
}

// The data bytes of `count` values of a type read here or of a plain integer / float64 type (I8, I16, I32, I64, F64:
// GGML types 24-28, a model's index tables read raw); 0 for another type (its size is not known here). count is at most
// 2^40, so no product wraps.
uint64_t data_bytes(uint32_t t, uint64_t count) {
    switch (t) {
    case kF32: return count * 4;
    case kF16: case kBF16: return count * 2;
    case kQ8_0: return count / 32 * 34;
    case kQ4_0: return count / 32 * 18;
    case 24: return count;                                       // I8
    case 25: return count * 2;                                   // I16
    case 26: return count * 4;                                   // I32
    case 27: case 28: return count * 8;                          // I64, F64
    default: {
        // the other block types dequantize() reads (their extent is checked as the others' are)
        uint64_t values = 0, bytes = 0;
        return block_of(t, &values, &bytes) ? count / values * bytes : 0;
    }
    }
}

// The product of a shape's dimensions, UINT64_MAX when it wraps (or a dimension is negative).
template <class It>
uint64_t checked_product(It first, It last) {
    uint64_t n = 1;
    for (; first != last; ++first) {
        if (*first < 0) return UINT64_MAX;
        const uint64_t d = static_cast<uint64_t>(*first);
        if (d != 0 && n > UINT64_MAX / d) return UINT64_MAX;
        n *= d;
    }
    return n;
}

}  // namespace

uint64_t Tensor::count() const { return checked_product(shape.begin(), shape.end()); }

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24)
                  : e == 31 ? (m ? NAN : INFINITY)
                  : std::ldexp(static_cast<float>(m | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

void q4_0_to_q8_0(const uint8_t* q4, uint8_t* q8) {
    q8[0] = q4[0];
    q8[1] = q4[1];
    for (int i = 0; i < 16; ++i) {
        q8[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q4[2 + i] & 0x0F) - 8));
        q8[2 + 16 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q4[2 + i] >> 4) - 8));
    }
}

float bf16_to_float(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

File::File(const fs::path& path, bool) : path_(path) {
    const std::string what = utf8(path);
    try {
        map();
        Cursor c{data_, size_, 0};
        c.need(4);
        if (std::memcmp(data_, "GGUF", 4) != 0) throw std::runtime_error("it is not a GGUF file");
        c.at = 4;
        const uint32_t version = c.get<uint32_t>();
        if (version < 2 || version > 3) throw std::runtime_error("GGUF version " + std::to_string(version));
        const uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
        if (n_t > 1000000 || n_kv > 1000000) throw std::runtime_error("its counts are not a GGUF file's");
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = c.str();
            Value v;
            v.type = c.get<uint32_t>();
            if (v.type == kString) {
                v.text = c.str();
            } else if (v.type == kArray) {
                v.elem = c.get<uint32_t>();
                v.count = c.get<uint64_t>();
                v.offset = c.at;
                if (v.elem == kString) {
                    if (v.count > 1000000) throw std::runtime_error("the array " + key + " is too long");
                    for (uint64_t k = 0; k < v.count; ++k) v.texts.push_back(c.str());
                } else {
                    const int w = scalar_size(v.elem);
                    if (w == 0) throw std::runtime_error("the array " + key + " has elements of an unknown type");
                    if (v.count > size_ / static_cast<uint64_t>(w)) throw std::runtime_error("the array " + key + " is past the end");
                    c.skip(v.count * static_cast<uint64_t>(w));
                }
            } else {
                const int w = scalar_size(v.type);
                if (w == 0) throw std::runtime_error("the value " + key + " is of an unknown type");
                c.need(static_cast<uint64_t>(w));
                v.offset = c.at;
                v.integer = read_integer(data_ + c.at, v.type);
                c.skip(static_cast<uint64_t>(w));
            }
            if (key == "general.alignment" && (v.type == kU32 || v.type == kI32 || v.type == kU64)) {
                align = static_cast<uint64_t>(v.integer);
                if (align == 0 || align > 65536) throw std::runtime_error("its alignment is not a GGUF file's");
            }
            kv_[key] = std::move(v);
        }
        struct Raw {
            std::string name;
            Tensor t;
        };
        std::vector<Raw> list;
        for (uint64_t i = 0; i < n_t; ++i) {
            Raw r;
            r.name = c.str();
            const uint32_t nd = c.get<uint32_t>();
            if (nd > 8) throw std::runtime_error("the tensor " + r.name + " has " + std::to_string(nd) + " dimensions");
            for (uint32_t d = 0; d < nd; ++d) {
                const uint64_t v = c.get<uint64_t>();
                if (v > (uint64_t(1) << 40)) throw std::runtime_error("the tensor " + r.name + " is too large");
                r.t.shape.insert(r.t.shape.begin(), static_cast<int64_t>(v));     // GGUF: innermost first
            }
            r.t.type = c.get<uint32_t>();
            r.t.type_name = type_name(r.t.type);
            r.t.offset = c.get<uint64_t>();
            list.push_back(std::move(r));
        }
        const uint64_t base = (c.at + align - 1) / align * align;
        // audio.cpp's real names and PyTorch shapes, in the tensors' order
        std::vector<std::string> real;
        std::vector<std::vector<int64_t>> shapes;
        if (kv_.count("audiocpp.tensor_names") && kv_.at("audiocpp.tensor_names").texts.size() == list.size()) {
            real = kv_.at("audiocpp.tensor_names").texts;
            if (kv_.count("audiocpp.tensor_ranks") && kv_.count("audiocpp.tensor_shapes")) {
                const auto ranks = u64s("audiocpp.tensor_ranks"), dims = u64s("audiocpp.tensor_shapes");
                size_t at = 0;
                if (ranks.size() == list.size()) {
                    for (uint64_t r : ranks) {
                        // bounded as the header's dimensions are (a larger one is not a shape: none are used)
                        if (r > 8 || at + r > dims.size() ||
                            std::any_of(dims.begin() + static_cast<std::ptrdiff_t>(at), dims.begin() + static_cast<std::ptrdiff_t>(at + r),
                                        [](uint64_t d) { return d > (uint64_t(1) << 40); })) {
                            shapes.clear();
                            break;
                        }
                        shapes.emplace_back(dims.begin() + static_cast<std::ptrdiff_t>(at),
                                            dims.begin() + static_cast<std::ptrdiff_t>(at + r));
                        at += static_cast<size_t>(r);
                    }
                }
            }
        }
        for (size_t i = 0; i < list.size(); ++i) {
            Tensor& t = list[i].t;
            const uint64_t count = t.count();
            if (count > (uint64_t(1) << 40)) throw std::runtime_error("the tensor " + list[i].name + " is too large");
            t.bytes = data_bytes(t.type, count);
            if ((t.type == kQ8_0 || t.type == kQ4_0) && count % 32) throw std::runtime_error("the " + t.type_name + " tensor " + list[i].name + " is not whole blocks");
            uint64_t block_values = 0, block_bytes = 0;
            if (block_of(t.type, &block_values, &block_bytes) && count % block_values)
                throw std::runtime_error("the " + type_label(t.type) + " tensor " + list[i].name + " is not whole blocks");
            if (base > size_ || t.offset > size_ - base || t.bytes > size_ - base - t.offset)
                throw std::runtime_error("the tensor " + list[i].name + " is past the end of the file");
            t.offset += base;
            if (!shapes.empty()) {
                const std::vector<int64_t> s(shapes[i].begin(), shapes[i].end());   // each at most 2^40
                if (checked_product(s.begin(), s.end()) == count) t.shape = s;
            }
            const std::string& name = real.empty() ? list[i].name : real[i];
            order_.push_back(name);
            tensors_[name] = t;
        }
        // the embedded files: names, offsets (count + 1) into the data array
        if (kv_.count("audiocpp.embedded_files.names") && kv_.count("audiocpp.embedded_files.offsets") &&
            kv_.count("audiocpp.embedded_files.data")) {
            const auto& names = kv_.at("audiocpp.embedded_files.names").texts;
            const auto offs = u64s("audiocpp.embedded_files.offsets");
            const Value& d = kv_.at("audiocpp.embedded_files.data");
            if (d.elem != kU8 && d.elem != kI8) throw std::runtime_error("its embedded files are not bytes");
            if (offs.size() != names.size() + 1) throw std::runtime_error("its embedded files' offsets do not match");
            for (size_t i = 0; i < names.size(); ++i) {
                if (offs[i] > offs[i + 1] || offs[i + 1] > d.count)
                    throw std::runtime_error("its embedded file " + names[i] + " is past the end of its data");
                files_[names[i]] = {d.offset + offs[i], offs[i + 1] - offs[i]};
            }
        }
    } catch (const std::exception& e) {
        release();   // the destructor does not run for a constructor that throws
        throw std::runtime_error(what + " is not a GGUF file this engine reads: " + e.what());
    }
}

File::~File() { release(); }

void File::release() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle(mapping_);
    if (file_ && file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    data_ = nullptr;
    mapping_ = nullptr;
    file_ = nullptr;
}

void File::map() {
    file_ = CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("it cannot be opened");
    LARGE_INTEGER s{};
    if (!GetFileSizeEx(file_, &s)) throw std::runtime_error("its size cannot be read");
    size_ = static_cast<uint64_t>(s.QuadPart);
    if (size_ < 24) throw std::runtime_error("it is too short");
    mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping_) throw std::runtime_error("it cannot be mapped");
    data_ = static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
    if (!data_) throw std::runtime_error("it cannot be mapped");
}

const File::Value& File::value(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) throw std::runtime_error(utf8(path_) + " has no " + key);
    return it->second;
}

bool File::has(const std::string& key) const { return kv_.count(key) != 0; }

std::string File::string(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != kString) throw std::runtime_error(utf8(path_) + ": " + key + " is not a string");
    return v.text;
}

std::string File::string_or(const std::string& key, const std::string& fallback) const {
    auto it = kv_.find(key);
    return it != kv_.end() && it->second.type == kString ? it->second.text : fallback;
}

int64_t File::integer(const std::string& key) const {
    const Value& v = value(key);
    if (scalar_size(v.type) == 0 || v.type == kF32v || v.type == kF64)
        throw std::runtime_error(utf8(path_) + ": " + key + " is not an integer");
    return v.integer;
}

std::vector<std::string> File::strings(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != kArray || v.elem != kString) throw std::runtime_error(utf8(path_) + ": " + key + " is not an array of strings");
    return v.texts;
}

std::vector<uint64_t> File::u64s(const std::string& key) const {
    const Value& v = value(key);
    const int w = scalar_size(v.elem);
    if (v.type != kArray || w == 0 || v.elem == kF32v || v.elem == kF64)
        throw std::runtime_error(utf8(path_) + ": " + key + " is not an array of integers");
    std::vector<uint64_t> out(static_cast<size_t>(v.count));
    for (uint64_t i = 0; i < v.count; ++i)
        out[i] = static_cast<uint64_t>(read_integer(data_ + v.offset + i * static_cast<uint64_t>(w), v.elem));
    return out;
}

bool File::has_file(const std::string& name) const { return files_.count(name) != 0; }

std::vector<char> File::file(const std::string& name) const {
    auto it = files_.find(name);
    if (it == files_.end()) throw std::runtime_error(utf8(path_) + " holds no " + name);
    const auto* p = reinterpret_cast<const char*>(data_ + it->second.first);
    return std::vector<char>(p, p + it->second.second);
}

const Tensor& File::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error(utf8(path_) + " has no tensor " + name);
    return it->second;
}

std::vector<std::string> File::tensor_names() const { return order_; }

void File::floats(const std::string& name, float* dst) const {
    const Tensor& t = tensor(name);
    const uint64_t n = t.count();
    const uint8_t* p = data_ + t.offset;
    switch (t.type) {
    case kF32:
        std::memcpy(dst, p, static_cast<size_t>(n) * 4);
        return;
    case kF16:
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, p + 2 * i, 2);
            dst[i] = half_to_float(h);
        }
        return;
    case kBF16:
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, p + 2 * i, 2);
            dst[i] = bf16_to_float(h);
        }
        return;
    case kQ8_0:
        for (uint64_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = p + b * 34;
            uint16_t h;
            std::memcpy(&h, blk, 2);
            const float d = half_to_float(h);
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = static_cast<float>(static_cast<int8_t>(blk[2 + i])) * d;
        }
        return;
    case kQ4_0:
        for (uint64_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = p + b * 18;
            uint16_t h;
            std::memcpy(&h, blk, 2);
            const float d = half_to_float(h);
            for (int i = 0; i < 16; ++i) {
                dst[b * 32 + i] = static_cast<float>(static_cast<int>(blk[2 + i] & 0x0F) - 8) * d;
                dst[b * 32 + 16 + i] = static_cast<float>(static_cast<int>(blk[2 + i] >> 4) - 8) * d;
            }
        }
        return;
    default:
        throw std::runtime_error(utf8(path_) + ": the tensor " + name + " is of type " + t.type_name +
                                 " (F32, F16, BF16, Q8_0 and Q4_0 are read)");
    }
}

std::vector<float> File::floats(const std::string& name) const {
    std::vector<float> out(static_cast<size_t>(tensor(name).count()));
    floats(name, out.data());
    return out;
}

std::vector<float> File::floats(const std::string& name, uint64_t count) const {
    if (tensor(name).count() != count)
        throw std::runtime_error(utf8(path_) + ": the tensor " + name + " has " + std::to_string(tensor(name).count()) +
                                 " values, " + std::to_string(count) + " expected");
    return floats(name);
}

// ---- dequantization of every block type in the community's files (ggml-quants.c's dequantize_row_*)

namespace {

enum : uint32_t { kQ4_1 = 3, kQ5_0 = 6, kQ5_1 = 7, kQ2_K = 10, kQ3_K = 11, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14 };
constexpr int kQK = 256;   // QK_K

float half_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return half_to_float(h);
}

// get_scale_min_k4: the 6-bit scale and min of sub-block j of a Q4_K / Q5_K block's 12 scale bytes
void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void q4_1(const uint8_t* b, float* y) {
    const float d = half_at(b), m = half_at(b + 2);
    const uint8_t* qs = b + 4;
    for (int j = 0; j < 16; ++j) {
        y[j] = static_cast<float>(qs[j] & 0x0F) * d + m;
        y[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
    }
}

void q5_0(const uint8_t* b, float* y) {
    const float d = half_at(b);
    uint32_t qh;
    std::memcpy(&qh, b + 2, 4);
    const uint8_t* qs = b + 6;
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
        const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))) & 0x10);
        const int x0 = ((qs[j] & 0x0F) | xh0) - 16;
        const int x1 = ((qs[j] >> 4) | xh1) - 16;
        y[j] = static_cast<float>(x0) * d;
        y[j + 16] = static_cast<float>(x1) * d;
    }
}

void q5_1(const uint8_t* b, float* y) {
    const float d = half_at(b), m = half_at(b + 2);
    uint32_t qh;
    std::memcpy(&qh, b + 4, 4);
    const uint8_t* qs = b + 8;
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
        const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))) & 0x10);
        const int x0 = (qs[j] & 0x0F) | xh0;
        const int x1 = (qs[j] >> 4) | xh1;
        y[j] = static_cast<float>(x0) * d + m;
        y[j + 16] = static_cast<float>(x1) * d + m;
    }
}

// block_q2_K: scales[16], qs[64], d, dmin (84 bytes)
void q2_k(const uint8_t* b, float* y) {
    const uint8_t* scales = b;
    const uint8_t* q = b + 16;
    const float d = half_at(b + 80), min = half_at(b + 82);
    int is = 0;
    for (int n = 0; n < kQK; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * static_cast<float>(sc & 0xF), ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3)) - ml;
            sc = scales[is++];
            dl = d * static_cast<float>(sc & 0xF);
            ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3)) - ml;
            shift += 2;
        }
        q += 32;
    }
}

// block_q3_K: hmask[32], qs[64], scales[12], d (110 bytes)
void q3_k(const uint8_t* b, float* y) {
    constexpr uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const uint8_t* hm = b;
    const uint8_t* q = b + 32;
    const float d_all = half_at(b + 108);
    uint32_t aux[4];
    std::memcpy(aux, b + 96, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int8_t scales[16];
    std::memcpy(scales, aux, 16);
    int is = 0;
    uint8_t m = 1;
    for (int n = 0; n < kQK; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l)
                *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
            dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l)
                *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
        }
        q += 32;
    }
}

// block_q4_K: d, dmin, scales[12], qs[128] (144 bytes)
void q4_k(const uint8_t* b, float* y) {
    const float d = half_at(b), min = half_at(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* q = b + 16;
    int is = 0;
    for (int j = 0; j < kQK; j += 64) {
        uint8_t sc, m;
        scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * static_cast<float>(sc), m1 = min * static_cast<float>(m);
        scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * static_cast<float>(sc), m2 = min * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

// block_q5_K: d, dmin, scales[12], qh[32], qs[128] (176 bytes)
void q5_k(const uint8_t* b, float* y) {
    const float d = half_at(b), min = half_at(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < kQK; j += 64) {
        uint8_t sc, m;
        scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * static_cast<float>(sc), m1 = min * static_cast<float>(m);
        scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * static_cast<float>(sc), m2 = min * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2);
        u2 = static_cast<uint8_t>(u2 << 2);
    }
}

// block_q6_K: ql[128], qh[64], scales[16] (int8), d (210 bytes)
void q6_k(const uint8_t* b, float* y) {
    const float d = half_at(b + 208);
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    for (int n = 0; n < kQK; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>(((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            const int8_t q3 = static_cast<int8_t>(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

}  // namespace

bool block_of(uint32_t type, uint64_t* values, uint64_t* bytes) {
    switch (type) {
    case kF32: *values = 1; *bytes = 4; return true;
    case kF16: case kBF16: *values = 1; *bytes = 2; return true;
    case kQ4_0: *values = 32; *bytes = 18; return true;
    case kQ4_1: *values = 32; *bytes = 20; return true;
    case kQ5_0: *values = 32; *bytes = 22; return true;
    case kQ5_1: *values = 32; *bytes = 24; return true;
    case kQ8_0: *values = 32; *bytes = 34; return true;
    case kQ2_K: *values = 256; *bytes = 84; return true;
    case kQ3_K: *values = 256; *bytes = 110; return true;
    case kQ4_K: *values = 256; *bytes = 144; return true;
    case kQ5_K: *values = 256; *bytes = 176; return true;
    case kQ6_K: *values = 256; *bytes = 210; return true;
    default: return false;
    }
}

std::string type_label(uint32_t type) {
    static const std::map<uint32_t, const char*> names = {
        {0, "F32"}, {1, "F16"}, {2, "Q4_0"}, {3, "Q4_1"}, {6, "Q5_0"}, {7, "Q5_1"}, {8, "Q8_0"}, {9, "Q8_1"},
        {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {15, "Q8_K"}, {16, "IQ2_XXS"},
        {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {19, "IQ1_S"}, {20, "IQ4_NL"}, {21, "IQ3_S"}, {22, "IQ2_S"}, {23, "IQ4_XS"},
        {24, "I8"}, {25, "I16"}, {26, "I32"}, {27, "I64"}, {28, "F64"}, {29, "IQ1_M"}, {30, "BF16"}, {34, "TQ1_0"},
        {35, "TQ2_0"}, {39, "MXFP4"}};
    auto it = names.find(type);
    return it != names.end() ? it->second : "GGML type " + std::to_string(type);
}

void dequantize(uint32_t type, const uint8_t* p, uint64_t count, float* dst) {
    uint64_t values = 0, bytes = 0;
    if (!block_of(type, &values, &bytes)) throw std::runtime_error("tensors of " + type_label(type) + " are not read");
    if (count % values) throw std::runtime_error("a part of a " + type_label(type) + " tensor that is not whole blocks");
    const uint64_t blocks = count / values;
    switch (type) {
    case kF32:
        std::memcpy(dst, p, static_cast<size_t>(count) * 4);
        return;
    case kF16:
        for (uint64_t i = 0; i < count; ++i) {
            uint16_t h;
            std::memcpy(&h, p + 2 * i, 2);
            dst[i] = half_to_float(h);
        }
        return;
    case kBF16:
        for (uint64_t i = 0; i < count; ++i) {
            uint16_t h;
            std::memcpy(&h, p + 2 * i, 2);
            dst[i] = bf16_to_float(h);
        }
        return;
    case kQ8_0:
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = p + b * 34;
            const float d = half_at(blk);
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = static_cast<float>(static_cast<int8_t>(blk[2 + i])) * d;
        }
        return;
    case kQ4_0:
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = p + b * 18;
            const float d = half_at(blk);
            for (int i = 0; i < 16; ++i) {
                dst[b * 32 + i] = static_cast<float>(static_cast<int>(blk[2 + i] & 0x0F) - 8) * d;
                dst[b * 32 + 16 + i] = static_cast<float>(static_cast<int>(blk[2 + i] >> 4) - 8) * d;
            }
        }
        return;
    default:
        break;
    }
    void (*one)(const uint8_t*, float*) = nullptr;
    switch (type) {
    case kQ4_1: one = q4_1; break;
    case kQ5_0: one = q5_0; break;
    case kQ5_1: one = q5_1; break;
    case kQ2_K: one = q2_k; break;
    case kQ3_K: one = q3_k; break;
    case kQ4_K: one = q4_k; break;
    case kQ5_K: one = q5_k; break;
    case kQ6_K: one = q6_k; break;
    default: throw std::runtime_error("tensors of " + type_label(type) + " are not read");
    }
    for (uint64_t b = 0; b < blocks; ++b) one(p + b * bytes, dst + b * values);
}

}  // namespace open_diffusion::gguf

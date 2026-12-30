// Range checks for what a model's files say: an offset and a size from bundle.json, a schedule or a tensor index are
// untrusted (a model folder is a download), so every place that indexes memory or a file by them checks the range here,
// in arithmetic that cannot wrap.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace open_diffusion {

// Whether [at, at + n) lies inside [0, limit).
inline bool in_range(uint64_t at, uint64_t n, uint64_t limit) { return at <= limit && n <= limit - at; }

// a * b; throws, naming `what`, when it does not fit 64 bits.
inline uint64_t checked_mul(uint64_t a, uint64_t b, const std::string& what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) throw std::runtime_error(what + ": the size overflows");
    return a * b;
}

// a + b; throws, naming `what`, when it does not fit 64 bits.
inline uint64_t checked_add(uint64_t a, uint64_t b, const std::string& what) {
    if (b > std::numeric_limits<uint64_t>::max() - a) throw std::runtime_error(what + ": the size overflows");
    return a + b;
}

// The elements of a shape; throws, naming `what`, when the product overflows.
inline uint64_t checked_elements(const std::vector<size_t>& shape, const std::string& what) {
    uint64_t n = 1;
    for (size_t s : shape) n = checked_mul(n, s, what);
    return n;
}

// The same of a JSON shape ([d0, d1, ...] of unsigned integers).
inline uint64_t checked_elements(const nlohmann::json& shape, const std::string& what) {
    if (!shape.is_array()) throw std::runtime_error(what + ": the shape is not a list");
    return checked_elements(shape.get<std::vector<size_t>>(), what);
}

}  // namespace open_diffusion

// StrixFlow: the one helper dizione took from audio.cpp's framework (engine/framework/text/codepoints.h).
#pragma once

#include <cstdint>

namespace dizione {

constexpr bool is_ascii_alnum(uint32_t cp) noexcept {
    return (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

}  // namespace dizione

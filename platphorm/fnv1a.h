#pragma once

// FNV-1a, 64-bit, over raw bytes.

#include <cstddef>
#include <cstdint>

inline uint64_t fnv1a64(const char* data, size_t length) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < length; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(data[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

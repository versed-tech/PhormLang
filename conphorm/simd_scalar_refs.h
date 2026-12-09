#pragma once

// Scalar reference implementations of the SIMD intrinsics, shared by the correctness tests
// (test_simd_intrinsics) and the benchmarks (test_simd_intrinsics_bench): the bench reports
// against exactly the code the tests check against.

#include <cstddef>
#include <cstdint>
#include <cstring>

inline void scalar_xor_repeating_key(uint8_t* buf, size_t n,
                                     const uint8_t* key, size_t key_len) {
    if (n == 0 || key_len == 0) return;
    size_t ki = 0;
    for (size_t i = 0; i < n; ++i) {
        buf[i] ^= key[ki];
        if (++ki == key_len) ki = 0;
    }
}

inline size_t scalar_memmem(const uint8_t* src, size_t n,
                            const uint8_t* needle, size_t m) {
    if (m == 0) return 0;
    if (m > n) return n;
    for (size_t i = 0; i + m <= n; ++i) {
        if (std::memcmp(src + i, needle, m) == 0) return i;
    }
    return n;
}

// Reference scalar classify : matches the pshufb math exactly.
inline void scalar_classify(const uint8_t* src, size_t n, uint8_t* dst,
                            const uint8_t* lo16, const uint8_t* hi16) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(lo16[src[i] & 0x0F] & hi16[src[i] >> 4]);
    }
}

inline size_t scalar_classify_until(const uint8_t* src, size_t n,
                                    const uint8_t* lo16, const uint8_t* hi16,
                                    uint8_t stop_mask) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = static_cast<uint8_t>(lo16[src[i] & 0x0F] & hi16[src[i] >> 4]);
        if (c & stop_mask) return i;
    }
    return n;
}

// Classifier table design A : JSON structurals + whitespace + quote.
inline constexpr uint8_t kJsonHi[16] = {
    0x02, 0x00, 0x0E, 0x09, 0x00, 0x08, 0x00, 0x08,
    0, 0, 0, 0, 0, 0, 0, 0
};
inline constexpr uint8_t kJsonLo[16] = {
    0x09, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x03, 0x02, 0x08, 0x08, 0x0A, 0x00, 0x00
};

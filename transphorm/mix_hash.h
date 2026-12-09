#pragma once

#include <cstddef>

// A word's hash: the MurmurHash3 finalizer, so consecutive values (symbol indices,
// pointers) spread across a table's buckets.
inline size_t mix_hash(size_t v) noexcept {
    size_t h = v;
    h ^= (h >> 16);
    h *= 0x85ebca6bULL;
    h ^= (h >> 13);
    h *= 0xc2b2ae35ULL;
    h ^= (h >> 16);
    return h;
}

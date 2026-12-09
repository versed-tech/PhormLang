#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>     // _umul128
#endif

// ---------------------------------------------------------------------------
// Hash: length-aware short-key hash (wyhash-style mix). The intern pool's hash
// (ISymbol.cpp), and what the intern benchmark measures.
//
// FNV-1a is byte-at-a-time : N strict-serial multiplies for an N-byte key.
// Phorm identifiers cluster at 3-15 bytes so that's the dominant cost on the
// intern hot path. This variant loads up to 16 bytes as two uint64_t words,
// multiplies them through a 64x64->128 mixer (one cycle on x86-64), and
// returns a 32-bit fold. Roughly 1-3 cycles for typical identifier lengths
// vs ~6-15 cycles for FNV. For long strings (>16 bytes) it processes 16-byte
// blocks with a similar mix, then a partial tail.
//
// Quality: same domain (uint32_t over arbitrary-length byte strings). All
// bytes contribute via either direct loads (<=16) or block-wise xor-mul
// rounds (>16). Length is mixed in for short keys so "abc" and "abc\0"
// don't collide (lengths also disambiguated by the table's separate len
// check during probe, so even a collision is benign).
// ---------------------------------------------------------------------------

// 64x64 -> 128 multiply, returns lo XOR hi. The wyhash workhorse.
inline uint64_t hash_mix64(uint64_t a, uint64_t b) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
    uint64_t hi;
    uint64_t lo = _umul128(a, b, &hi);
    return lo ^ hi;
#elif defined(__SIZEOF_INT128__)
    __uint128_t r = static_cast<__uint128_t>(a) * b;
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#else
    // Portable fallback (rarely taken on this project -- x64-only).
    uint64_t a_lo = a & 0xFFFFFFFFu, a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFu, b_hi = b >> 32;
    uint64_t ll = a_lo * b_lo;
    uint64_t lh = a_lo * b_hi;
    uint64_t hl = a_hi * b_lo;
    uint64_t hh = a_hi * b_hi;
    uint64_t mid = (ll >> 32) + (lh & 0xFFFFFFFFu) + (hl & 0xFFFFFFFFu);
    uint64_t lo = (ll & 0xFFFFFFFFu) | (mid << 32);
    uint64_t hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
    return lo ^ hi;
#endif
}

constexpr uint64_t kHashSeed = 0xa0761d6478bd642full;
constexpr uint64_t kHashP1   = 0xe7037ed1a0b428dbull;

// Constant-size 32/64-bit unaligned loads. Compiler inlines these to one
// MOV ; runtime-length memcpy doesn't inline and shows up as a function call
// on short keys.
inline uint32_t hash_load32(const char* s) {
    uint32_t v;
    std::memcpy(&v, s, 4);
    return v;
}
inline uint64_t hash_load64(const char* s) {
    uint64_t v;
    std::memcpy(&v, s, 8);
    return v;
}

inline uint32_t fast_hash32(const char* s, size_t len) {
    if (len == 0) return 0;

    uint64_t a, b;
    if (len <= 3) {
        // 1-3 bytes : pick three bytes (first/mid/last) -- all bytes
        // contribute. wyhash's small-key trick : no memcpy, plain byte loads.
        a = (static_cast<uint64_t>(static_cast<uint8_t>(s[0])) << 16)
          | (static_cast<uint64_t>(static_cast<uint8_t>(s[len >> 1])) << 8)
          |  static_cast<uint64_t>(static_cast<uint8_t>(s[len - 1]));
        b = len;
    } else if (len <= 8) {
        // 4-8 bytes : two 4-byte loads, first from start, second tail-aligned.
        // Loads overlap for len 4-7, disjoint at 8. All bytes contribute.
        a = static_cast<uint64_t>(hash_load32(s));
        b = static_cast<uint64_t>(hash_load32(s + len - 4)) ^ (static_cast<uint64_t>(len) << 32);
    } else if (len <= 16) {
        // 9-16 bytes : two 8-byte loads, second tail-aligned.
        a = hash_load64(s);
        b = hash_load64(s + len - 8);
    } else {
        // >16 : mix the first 16 bytes + middle 16-byte blocks +
        // tail-aligned final 16. All loads are constant-size 8-byte reads
        // (no runtime-length memcpy). For len in (16, 32) the first and
        // final blocks overlap -- fine for hash quality.
        uint64_t h = kHashSeed ^ len;
        h = hash_mix64(h ^ hash_load64(s), kHashP1 ^ hash_load64(s + 8));
        // Middle blocks : skip the first 16 (just mixed). The final 16 below is
        // tail-aligned and may OVERLAP the last block mixed here -- that overlap
        // is what makes coverage complete, and re-mixing bytes is harmless.
        //
        // The bound is `i + 16 <= len`, NOT `i + 32 <= len`. Blocks advance by
        // 16, so the stricter bound stops one block early and leaves a HOLE:
        // for 33 <= len <= 47 the loop never runs at all and coverage is
        // [0,16) u [len-16,len), with bytes [16, len-16) read by nothing.
        // The intern table memcmps on a hash match, so a hole costs collisions,
        // not wrong answers. The Phorm port (scripts/modules/string.phorm
        // `_hash_bytes`) has a distribution assertion in hash_selftest for it.
        size_t i = 16;
        for (; i + 16 <= len; i += 16) {
            uint64_t lo = hash_load64(s + i);
            uint64_t hi = hash_load64(s + i + 8);
            h = hash_mix64(h ^ lo, kHashP1 ^ hi);
        }
        // Tail-aligned final 16 bytes.
        h = hash_mix64(h ^ hash_load64(s + len - 16), kHashP1 ^ hash_load64(s + len - 8));
        return static_cast<uint32_t>(h ^ (h >> 32));
    }

    // Short-key (<=16 bytes) final mix.
    uint64_t h = hash_mix64(a ^ kHashSeed, b ^ kHashP1);
    return static_cast<uint32_t>(h ^ (h >> 32));
}

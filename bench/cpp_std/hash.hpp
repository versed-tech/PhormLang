// hash.hpp -- a C++ port of scripts/modules/hash.phorm, for compile-time and codegen
// comparison. Dependency of umap/uset; ported first for that reason.
//
// Port of the PHORM SOURCE SHAPE, not an idiomatic-C++ rewrite: free functions, one overload
// per integer type, the same splitmix64 finalizer and the same wyhash-style folded multiply.
// See README.md for the corpus's fidelity rule.
//
// WHAT THE PHORM MODULE'S COMMENTS ESTABLISH, kept here because it explains the shape:
// the mix is splitmix64's finalizer rather than a bare multiply by the golden ratio, because
// the containers mask the LOW bits of the hash and a Fibonacci multiply's low bits do not
// depend on the high bits of the input -- keys differing only above the mask all collide.
// splitmix64 avalanches, so masking low bits is safe. `hash_nonzero` reserves 0 as the
// empty-bucket marker by nudging the single colliding value, rather than `hash(key) | 1`,
// which would force every hash odd and therefore every HOME BUCKET odd, leaving only half
// the table reachable as a home position.

#pragma once

#include <cstddef>
#include <cstdint>

namespace pstd {

inline constexpr uint64_t HASH_GOLDEN = 0x9E3779B97F4A7C15ull;

// splitmix64's finalizer. Exported in its own right so a user-defined hash for a struct can
// finalize its own combination rather than inventing one.
size_t hash_mix(uint64_t v) {
    uint64_t z = v + HASH_GOLDEN;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<size_t>(z ^ (z >> 31));
}

// 64x64 -> 128 multiply folded to lo ^ hi, wyhash's workhorse.
//
// KEPT AS THE 32x32 DECOMPOSITION, matching the Phorm source, even though C++ could spell it
// `__uint128_t` in one line. The Phorm version is written this way because inphorm's encoder
// table has no widening MUL (nothing yielding RDX:RAX), and porting the one-line form here
// would mean the two sides run different code in the function the string hash is built on --
// which is exactly the divergence this corpus exists to avoid. Four independent multiplies
// still pipeline, against DJB2's one strictly serial multiply per byte.
uint64_t mix64(uint64_t a, uint64_t b) {
    uint64_t a_lo = a & 0xFFFFFFFFull;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFull;
    uint64_t b_hi = b >> 32;
    uint64_t ll = a_lo * b_lo;
    uint64_t lh = a_lo * b_hi;
    uint64_t hl = a_hi * b_lo;
    uint64_t hh = a_hi * b_hi;
    uint64_t mid = (ll >> 32) + (lh & 0xFFFFFFFFull) + (hl & 0xFFFFFFFFull);
    uint64_t lo = (ll & 0xFFFFFFFFull) | (mid << 32);
    uint64_t hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
    return lo ^ hi;
}

// One overload per integer type, all forwarding to the same mix, so they all inline to the
// identical code.
//
// DIVERGENCE 11 (README.md): TEN OVERLOADS HERE AGAINST PHORM'S TWELVE, and the two missing
// ones are not an omission. Phorm's `int` and `i32` are distinct types, as are `size_t` and
// `u64`; in C++ on this target `int32_t` IS `int` and `size_t` IS `uint64_t`, so writing all
// twelve is a redefinition error. The set below is the same set of distinct types.
//
// The reason Phorm needs all twelve is its trait system, which has no C++ counterpart:
// HASHABLE is DERIVED from the registration of a `hash` taking that exact type, and widening
// happens at the call site and registers nothing, so without a per-type overload
// `umap<int,V>` fails its own `#assert(hasTrait<K>("HASHABLE"))`. Here the overloads exist
// only to be called, and ordinary overload resolution plus integral promotion would have
// covered most of them; they are kept one-per-type for source fidelity.
size_t hash(uint64_t v) { return hash_mix(v); }
size_t hash(uint32_t v) { return hash_mix(v); }
size_t hash(uint16_t v) { return hash_mix(v); }
size_t hash(uint8_t v) { return hash_mix(v); }
size_t hash(int64_t v) { return hash_mix(static_cast<uint64_t>(v)); }
size_t hash(int32_t v) { return hash_mix(static_cast<uint64_t>(v)); }
size_t hash(int16_t v) { return hash_mix(static_cast<uint64_t>(v)); }
size_t hash(int8_t v) { return hash_mix(static_cast<uint64_t>(v)); }
size_t hash(char v) { return hash_mix(static_cast<uint64_t>(v)); }

// bool needs the ternary in Phorm, which does not widen it implicitly. Kept explicit here so
// the two sources read the same, though C++ would promote it.
size_t hash(bool b) { return hash_mix(b ? 1u : 0u); }

// Deliberately NO hash(float) / hash(double), matching the Phorm module: a float hash has to
// decide what -0.0 and NaN mean before it can be correct, and nothing here does.

// Reserve 0 as the "empty bucket" marker. The open-addressing containers store a bucket's
// hash inline and read 0 as "never occupied", so a real hash of 0 is nudged out of the way.
size_t hash_nonzero(size_t h) {
    if (h == 0) { return 1; }
    return h;
}

}  // namespace pstd

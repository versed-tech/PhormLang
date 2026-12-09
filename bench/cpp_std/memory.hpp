// memory.hpp -- the two range primitives of scripts/modules/memory.phorm that the ported
// containers use, for COMPILE-TIME comparison.
//
// A SEPARATE HEADER because the Phorm split is separate: `deque.phorm` and
// `small_array.phorm` both `import memory`, and neither reimplements these. Two copies of a
// destroy-then-zero primitive is the divergence that ends in a double free.
//
// `alloc_zeroed` deliberately stays in array.hpp rather than moving here: array.phorm reaches
// Phorm's `alloc` directly, so that is where the port's equivalent belongs.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>

namespace pstd {

template <class T>
void destroy_range(T* first, size_t count) {
    if constexpr (!std::is_trivially_destructible_v<T>) {
        for (size_t i = 0; i < count; ++i) first[i].~T();
    } else {
        (void)first;
        (void)count;
    }
}

// Destroy AND zero. The zeroing is load-bearing, not belt-and-braces: a vacated slot stays
// addressable and will be handed back by a later push, and that push's first write runs
// assignment's destroy-the-old-value half over whatever bits are there. Leaving freed bits in
// the slot is a double free. Same reasoning as array.hpp's resize, where gcc deleting a dead
// store at the end of a destructor turned exactly this into heap corruption from -O1.
template <class T>
void destroy_and_clear_range(T* first, size_t count) {
    destroy_range(first, count);
    std::memset(reinterpret_cast<unsigned char*>(first), 0, count * sizeof(T));
}

// swap<T> -- a BIT swap, matching memory.phorm. Added for umap, whose Robin Hood insert is
// built on it: displacement IS a swap, the carried entry and the slot exchange places and
// neither is duplicated.
//
// DELIBERATELY NOT std::swap, and this is a fidelity choice rather than an oversight.
// std::swap is a move-construct plus two move-assigns, which for an owning element runs user
// code three times; the Phorm source moves the bytes and nothing else. That is what lets umap
// relocate an entry without two copy-constructions and two destructions per rehashed entry
// (a by-value relocation measures 24x on insert once keys cross the SSO boundary). Porting this to std::swap would make the C++ column do different work in the
// hottest function the container has.
//
// The Phorm version asserts `is_relocatable<T>()`, rejecting an address-sensitive type. C++
// has no such predicate to assert on, so the requirement is stated rather than enforced: T
// must not hold a pointer into itself. Every type this corpus instantiates satisfies it.
template <class T>
void swap(T* a, T* b) {
    unsigned char tmp[sizeof(T)];
    std::memcpy(tmp, a, sizeof(T));
    std::memcpy(a, b, sizeof(T));
    std::memcpy(b, tmp, sizeof(T));
}

// Relocate `src` into `dst`: move the bytes, then zero the source so its owner's teardown is
// a no-op. Cheaper than a swap (one copy plus one zero against a three-way copy) and valid
// wherever the destination is already EMPTY, which is every insert that does not displace.
// umap.phorm spells this `_um_move`; it lives here because it is the same primitive.
template <class T>
void relocate(T* dst, T* src) {
    std::memcpy(reinterpret_cast<unsigned char*>(dst),
                reinterpret_cast<const unsigned char*>(src), sizeof(T));
    std::memset(reinterpret_cast<unsigned char*>(src), 0, sizeof(T));
}

}  // namespace pstd

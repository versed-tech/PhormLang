// stable_array.hpp -- the C++ port of scripts/modules/stable_array.phorm, for COMPILE-TIME
// and EXECUTION comparison. Append-only storage with PERMANENT element addresses.
//
// SHAPE: an inline segment of PREALLOC elements followed by geometrically doubling heap
// shelves (Zig's SegmentedList). Doubling makes the shelf COUNT logarithmic, so the shelf
// pointer array is a fixed inline buffer that is never reallocated and never re-centred.
// There is no map to maintain, which is the whole reason the Phorm module prefers this over a
// deque's equal blocks plus a map.
//
// WHY THIS ONE IS WORTH PORTING, and it is not the allocator: every other container here
// indexes with a pointer add. This one computes `j / s0`, an `ilog2`, and two shifts on EVERY
// access, so `traverse` is a row about whether a compiler can hoist and strength-reduce that
// address computation out of a loop -- arithmetic, not memory. It is the first module in the
// corpus whose indexing is more than an addition.
//
// NO STD EQUIVALENT IS BEING MIRRORED HERE. Unlike array/deque/umap this is not a std
// container reimplemented; it is the Phorm module translated. The C++ column measures the
// same program, which is the corpus's contract, not std::deque's behaviour.
//
// THREE DIVERGENCES FROM THE PHORM SOURCE, all forced by C++ and all narrowing:
//
//   1. `stable_array<T, 0>` IS LEGAL IN PHORM and is not expressible here: `T inline_seg[0]`
//      is ill-formed in standard C++. Both TUs therefore instantiate PREALLOC >= 1 only. The
//      shelf math is deliberately independent of PREALLOC in the module, so nothing about the
//      measured path changes; what is lost is a spelling, not a code shape.
//
//   2. COPY IS DELETED. The Phorm module exports no copy constructor, so a copy is not part
//      of the type's interface there. C++ would synthesize one -- and a memberwise copy of
//      the shelf pointers would double-free every shelf -- so it is deleted explicitly rather
//      than left to be generated.
//
//   3. `at` returns `T*` and `operator[]` returns `T*` rather than `T&`, matching the module,
//      where the pointer IS the product. Phorm's auto-deref makes `at(sa, i).field` read like
//      a value; C++ needs the arrow, which is why the exercisers differ in that one character
//      and nowhere else.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "bits.hpp"
#include "memory.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace pstd {

// Dynamic shelf 0 targets LLVM BumpPtrAllocator's 4096-byte first slab, floored at one
// element so a type larger than a slab still works.
inline constexpr size_t STABLE_ARRAY_SLAB_BYTES = 4096;

// Dynamic shelf-0 capacity for T: the largest power of two fitting in a slab. ROUNDED DOWN,
// not up -- rounding up overshoots the slab budget for any T whose size is not a power of two
// (a 24-byte T gives 170, and next_pow2 would make that 256 elements = 6144 bytes).
//
// Deliberately independent of PREALLOC, which keeps the shelf math identical for every
// PREALLOC instead of making shelf 0 a function of the inline segment.
template <class T>
size_t stable_shelf0_cap() {
    size_t per_slab = STABLE_ARRAY_SLAB_BYTES / sizeof(T);
    if (per_slab <= 1) return 1;
    return static_cast<size_t>(1) << ilog2(per_slab);
}

template <class T, size_t PREALLOC>
struct stable_array {
    // The inline segment: the first PREALLOC elements live in the container itself, so one
    // that never exceeds them performs ZERO allocations.
    T inline_seg[PREALLOC] = {};
    // Shelf base pointers, null until allocated. A shelf COUNT, not an element count: shelf
    // `s` holds `s0 << s` elements, so 64 exhausts a 64-bit index space no matter how small
    // `s0` is. Fixed and inline precisely so it is never reallocated.
    unsigned char* shelves[64] = {};
    size_t count = 0;

    stable_array() = default;

    // See divergence 2 above.
    stable_array(const stable_array&) = delete;
    stable_array& operator=(const stable_array&) = delete;

    // Phorm spells these as free operators taking the receiver as a pointer; C++ requires a
    // member. Both forward to `at`, which is defined below, so they are defined out-of-line
    // rather than here. Returning `T*` rather than `T&` is divergence 3.
    T* operator[](size_t i);
    const T* operator[](size_t i) const;

    ~stable_array() {
        // Destroy the LIVE PREFIX only. A shelf is allocated whole but is only partly filled
        // at the end, and running cleanup over the unused tail would destroy zeroed slots --
        // harmless for a plain T, a free(null) or worse for a managed one.
        //
        // THE INLINE SEGMENT IS NOT DESTROYED HERE, exactly as in the Phorm destructor and
        // for the same reason: `inline_seg` is an ordinary member, so the language destroys
        // it after this body runs. Doing it here as well would destroy those elements twice.
        // The Phorm module measured that mistake -- 14 destructor calls for 10 elements at
        // PREALLOC 4, then a crash -- and the C++ member-destruction rule reproduces the
        // correct behaviour without restating it.
        size_t remaining = count > PREALLOC ? count - PREALLOC : 0;

        size_t s0 = stable_shelf0_cap<T>();
        for (size_t s = 0; s < 64; ++s) {
            if (shelves[s] == nullptr) break;
            size_t cap = s0 << s;
            size_t live = remaining < cap ? remaining : cap;
            destroy_range(reinterpret_cast<T*>(shelves[s]), live);
            remaining -= live;
            std::free(shelves[s]);
            // A repeat drop must be a NULL-drop: the loop breaks on the first null shelf, so
            // clearing each pointer as it is freed is what makes a second teardown a no-op
            // rather than a double free.
            shelves[s] = nullptr;
        }
        count = 0;
    }
};

// --- queries ---------------------------------------------------------------

template <class T, size_t PREALLOC>
size_t len(const stable_array<T, PREALLOC>* sa) {
    return sa->count;
}

template <class T, size_t PREALLOC>
bool empty(const stable_array<T, PREALLOC>* sa) {
    return sa->count == 0;
}

// How many elements fit before it touches the heap.
template <class T, size_t PREALLOC>
size_t inline_capacity(const stable_array<T, PREALLOC>* sa) {
    (void)sa;
    return PREALLOC;
}

// --- element access --------------------------------------------------------
//
// Element `i` with `i < PREALLOC` is inline. Beyond that, with `j = i - PREALLOC` and dynamic
// shelf `s` holding `s0 << s`, shelves 0..s-1 together hold `s0 * (2^s - 1)`, so `j` sits in
// shelf `floor(log2(j/s0 + 1))`. `s0` is a power of two, so the division is a shift.

template <class T, size_t PREALLOC>
T* at(stable_array<T, PREALLOC>* sa, size_t i) {
    // ALWAYS checked, matching array's `at`: the check being part of the contract is the
    // whole difference between `at` and `operator[]`.
    if (i >= sa->count) {
        std::fprintf(stderr, "stable_array at: index out of range\n");
        std::abort();
    }
    if (i < PREALLOC) return sa->inline_seg + i;
    size_t j = i - PREALLOC;
    size_t s0 = stable_shelf0_cap<T>();
    size_t s = ilog2((j / s0) + 1);
    size_t box = j + s0 - (s0 << s);
    return reinterpret_cast<T*>(sa->shelves[s]) + box;
}

// --- const readers ---------------------------------------------------------
//
// Only the pointer-returning readers need the const/mutable pair; `len`, `empty` and
// `inline_capacity` return values and already take a const receiver in their single
// definition.

template <class T, size_t PREALLOC>
const T* at(const stable_array<T, PREALLOC>* sa, size_t i) {
    if (i >= sa->count) {
        std::fprintf(stderr, "stable_array at: index out of range\n");
        std::abort();
    }
    if (i < PREALLOC) return sa->inline_seg + i;
    size_t j = i - PREALLOC;
    size_t s0 = stable_shelf0_cap<T>();
    size_t s = ilog2((j / s0) + 1);
    size_t box = j + s0 - (s0 << s);
    return reinterpret_cast<const T*>(sa->shelves[s]) + box;
}

// The subscript members, forwarding to `at` exactly as the module's operators do -- so the
// bounds check is present on BOTH spellings here, unlike array/small_array where `[]` is the
// unchecked one. That is the module's choice, not the port's: stable_array exports no
// unchecked accessor, because an index that has to be decomposed into a shelf and a box has
// no meaningful unchecked reading.
template <class T, size_t PREALLOC>
T* stable_array<T, PREALLOC>::operator[](size_t i) {
    return at(this, i);
}

template <class T, size_t PREALLOC>
const T* stable_array<T, PREALLOC>::operator[](size_t i) const {
    return at(this, i);
}

// --- append ----------------------------------------------------------------
//
// CONSTRUCT IN PLACE: `push_empty` returns a `T*` to zeroed storage for the caller to fill,
// rather than taking a `T` to copy. Array<T>'s `push` does copy-construct + destruct-scratch,
// the sequencing double-free and leak bugs come from; there is
// nothing to sequence if the value is never copied. It is also what lets this hold a type
// that cannot be copied at all.
template <class T, size_t PREALLOC>
T* push_empty(stable_array<T, PREALLOC>* sa) {
    size_t i = sa->count;
    ++sa->count;
    if (i < PREALLOC) {
        // Inline storage is already zeroed by the container's own initialization, and nothing
        // ever un-zeroes it: a slot is written once and never vacated.
        return sa->inline_seg + i;
    }
    size_t j = i - PREALLOC;
    size_t s0 = stable_shelf0_cap<T>();
    size_t s = ilog2((j / s0) + 1);
    size_t box = j + s0 - (s0 << s);
    if (sa->shelves[s] == nullptr) {
        size_t cap = s0 << s;
        unsigned char* block = static_cast<unsigned char*>(std::malloc(cap * sizeof(T)));
        if (block == nullptr) {
            std::fprintf(stderr, "stable_array: out of memory\n");
            std::abort();
        }
        std::memset(block, 0, cap * sizeof(T));
        sa->shelves[s] = block;
    }
    return reinterpret_cast<T*>(sa->shelves[s]) + box;
}

// Convenience for the plain-value case. A thin wrapper over `push_empty` rather than a second
// implementation, and NOT the primary API: it takes T by value, so it is unavailable to
// exactly the noncopyable and pinned types the in-place form exists to serve.
template <class T, size_t PREALLOC>
T* push(stable_array<T, PREALLOC>* sa, const T& val) {
    T* slot = push_empty(sa);
    *slot = val;
    return slot;
}

// --- bulk teardown without destroying the container ------------------------
//
// LLVM's SpecificBumpPtrAllocator::DestroyAll behaviour: run element cleanup and reset to
// empty, KEEPING the shelves allocated so it refills without re-allocating. Slots are
// destroyed AND zeroed because they stay addressable and will be written again -- leaving
// freed bits in a slot that `push_empty` later hands back means the caller's first write runs
// assignment's destroy-the-old-value half over an already-freed handle.
//
// Every pointer previously handed out is INVALID after this. That does not weaken the type's
// guarantee, which is about growth; this is an explicit reset the caller asked for.
template <class T, size_t PREALLOC>
void clear(stable_array<T, PREALLOC>* sa) {
    size_t remaining = sa->count;
    size_t inline_live = remaining < PREALLOC ? remaining : PREALLOC;
    if (inline_live > 0) {
        destroy_and_clear_range(sa->inline_seg, inline_live);
        remaining -= inline_live;
    }

    size_t s0 = stable_shelf0_cap<T>();
    for (size_t s = 0; s < 64; ++s) {
        if (sa->shelves[s] == nullptr) break;
        if (remaining == 0) break;
        size_t cap = s0 << s;
        size_t live = remaining < cap ? remaining : cap;
        destroy_and_clear_range(reinterpret_cast<T*>(sa->shelves[s]), live);
        remaining -= live;
    }
    sa->count = 0;
}

}  // namespace pstd

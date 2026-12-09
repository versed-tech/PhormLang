// small_array.hpp -- C++ port of scripts/modules/small_array.phorm, for COMPILE-TIME
// comparison.
//
// Its shape is different from Array and deque in the way that matters to a compiler: the two representations are OVERLAID in a union, and which
// arm is live is known only from a tag bit. That means the destructor cannot be structural --
// it has to branch -- and every accessor funnels through one `data()` that branches too.
// An element-type rung of this costs template work an Array or deque rung does not.
//
// FIDELITY RULE (README): port the PHORM SOURCE SHAPE. So the union is preserved rather than
// replaced by the obvious C++ spelling of a `T* ptr` plus a capacity (which is what LLVM's
// SmallVector does, and is exactly why SmallVector is not trivially relocatable: a byte-copy
// leaves the copy's pointer aimed at the ORIGINAL's inline buffer). Nothing here points into
// itself; the live arm is a tag bit, as in the Phorm source.
//
// The heap arm is a full `ThinArray<T>` rather than a raw pointer, which is the same choice
// the Phorm source makes and for the same payoff: `ThinArray<T>` is a THIN POINTER whose
// length and capacity live in the block header, so the arm costs 8 bytes and brings its own
// growth and destructor. Everything past the spill is delegated, not reimplemented.
// (`Array<T>` keeps them in the struct, 24 bytes.)
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "array.hpp"
#include "memory.hpp"
#include "thin_array.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace pstd {

// Bit 7 of `info` says which arm is live; bits 0-6 hold the inline count. Hence N <= 127,
// asserted in `data()`. Past ~100 elements the inline buffer is larger than the cache line it
// was meant to save, so the bound is not a real restriction.
inline constexpr unsigned char SMALL_ARRAY_SPILLED = 128;
inline constexpr unsigned char SMALL_ARRAY_COUNT_MASK = 127;
inline constexpr size_t SMALL_ARRAY_MAX_INLINE = 127;

template <class T, size_t N>
struct small_array {
    using element_type = T;

    // THE TWO REPRESENTATIONS ARE OVERLAID, because they are never both live. Phorm spells
    // this `union<T, size_t N> small_array_data { small(T<N>), heap(ThinArray<T>) }`; the C++
    // equivalent of a generic union is an anonymous one, and because `ThinArray<T>` has a
    // non-trivial destructor the enclosing struct must manage the arms by hand -- which is
    // what the Phorm side does too, for the same reason stated in its destructor: a union
    // carries no tag, so nothing but the tag bit knows which arm to destroy.
    union data_u {
        T small[N];
        ThinArray<T> heap;
        // Neither arm is started here: `info == 0` means "inline, empty", and the inline
        // buffer is zeroed by the constructor below. An empty union member set is what lets
        // the struct decide.
        data_u() {}
        ~data_u() {}
    } data;
    unsigned char info;

    // Zero-init: inline arm, count 0. The inline buffer is zeroed because every slot a later
    // push hands back must hold the destruction-safe all-zero state -- the same contract
    // array.hpp's `_grow` zero-fill provides.
    small_array() : info(0) {
        std::memset(reinterpret_cast<unsigned char*>(&data.small[0]), 0, N * sizeof(T));
    }

    small_array(const small_array& src);
    ~small_array();

    // small_array.phorm exports `operator []` as a free function over `small_array<T, N>*`;
    // C++ requires operator[] to be a non-static member, so it is translated the way the
    // ctors and dtor are. UNCHECKED, matching the Phorm source, where `[]` goes straight to
    // `data(sa) +@ i` while `at` is the checked one.
    T* operator[](size_t i);
    const T* operator[](size_t i) const;
};

// --- storage ---

template <class T, size_t N>
bool is_inline(const small_array<T, N>* sa) {
    return (sa->info & SMALL_ARRAY_SPILLED) == 0;
}

template <class T, size_t N>
T* data(small_array<T, N>* sa) {
    // The bound exists because the count shares a byte with the arm tag. Checked HERE because
    // `data` is the funnel every other function goes through, the destructor included, so any
    // use of an over-large N reaches it.
    static_assert(N <= 127,
                  "small_array<T, N>: N must be 127 or less (the count shares a byte with the arm tag)");
    if (is_inline(sa)) return &sa->data.small[0];
    return begin(sa->data.heap);
}

template <class T, size_t N>
size_t len(const small_array<T, N>* sa) {
    if (is_inline(sa)) return sa->info & SMALL_ARRAY_COUNT_MASK;
    return len(sa->data.heap);
}

template <class T, size_t N>
bool empty(const small_array<T, N>* sa) { return len(sa) == 0; }

template <class T, size_t N>
size_t capacity(const small_array<T, N>* sa) {
    if (is_inline(sa)) return N;
    return capacity(sa->data.heap);
}

// Records the count in whichever place is authoritative for the live arm. While inline that
// is the tag byte; once spilled the `ThinArray<T>` header owns it and the byte holds nothing but
// the tag, which is why the inline count can never exceed 127 while the spilled one is
// bounded only by memory.
template <class T, size_t N>
void _sa_set_count(small_array<T, N>* sa, size_t n) {
    if (is_inline(sa)) { sa->info = static_cast<unsigned char>(n); return; }
    _set_size(sa->data.heap, n);
}

// --- growth ---

// Move the inline elements into a heap ThinArray<T> and switch arms.
template <class T, size_t N>
void _sa_spill(small_array<T, N>* sa, size_t want) {
    // A PINNED element cannot live here: the spill RELOCATES every element to a new address
    // without calling anything, exactly as ThinArray<T>'s growth does. This is the site that
    // makes that true rather than merely documented.
    static_assert(is_relocatable_v<T>,
                  "small_array element type is PINNED (or contains a pinned value): spilling relocates it");

    size_t n = sa->info & SMALL_ARRAY_COUNT_MASK;

    // Build the block FIRST and only then write the heap arm, because the two arms are the
    // same bytes: storing the handle overwrites the first 8 bytes of the buffer being read
    // from. Order is load-bearing, not stylistic.
    ThinArray<T> moved;
    reserve(moved, want);
    if (n > 0) {
        // A bit-MOVE, not a copy: these elements are being relocated, so no copy constructor
        // runs and no destructor is owed on the source. ThinArray's own `_grow` relies on the
        // same fact, which is why both require relocatable.
        std::memcpy(reinterpret_cast<unsigned char*>(begin(moved)),
                    reinterpret_cast<const unsigned char*>(&sa->data.small[0]), n * sizeof(T));
    }
    _set_size(moved, n);

    sa->data.heap.ptr = moved.ptr;
    sa->info = SMALL_ARRAY_SPILLED;
    // The block belongs to the union arm now, so the local must not free it at scope end. A
    // null `ptr` makes ThinArray's destructor a no-op.
    moved.ptr = nullptr;
}

template <class T, size_t N>
void reserve(small_array<T, N>* sa, size_t want) {
    if (is_inline(sa)) {
        if (want <= N) return;
        _sa_spill(sa, want);
        return;
    }
    reserve(sa->data.heap, want);
}

// --- element access ---

template <class T, size_t N>
void _sa_range_check(const small_array<T, N>* sa, size_t i) {
    if (i >= len(sa)) {
        std::fprintf(stderr, "small_array at: index out of range\n");
        std::abort();
    }
}

template <class T, size_t N>
T* at(small_array<T, N>* sa, size_t i) {
    _sa_range_check(sa, i);   // ALWAYS checked, matching array's `at`
    return data(sa) + i;
}

template <class T, size_t N>
T* front(small_array<T, N>* sa) { return at(sa, 0); }

template <class T, size_t N>
T* back(small_array<T, N>* sa) { return at(sa, len(sa) - 1); }

// --- const readers ---
//
// Only the pointer-returning readers need the const/mutable pair; len / empty / capacity /
// is_inline return values and take a const receiver in their single definition.

template <class T, size_t N>
const T* data(const small_array<T, N>* sa) {
    static_assert(N <= 127,
                  "small_array<T, N>: N must be 127 or less (the count shares a byte with the arm tag)");
    if (is_inline(sa)) return &sa->data.small[0];
    return begin(sa->data.heap);
}

template <class T, size_t N>
const T* at(const small_array<T, N>* sa, size_t i) {
    _sa_range_check(sa, i);
    return data(sa) + i;
}

template <class T, size_t N>
const T* front(const small_array<T, N>* sa) { return at(sa, 0); }

template <class T, size_t N>
const T* back(const small_array<T, N>* sa) { return at(sa, len(sa) - 1); }

// Unchecked, as in the Phorm source: `[]` goes straight to `data`, `at` is the checked one.
//
// `pstd::data(this)`, qualified: the member `data` (the union) and the free function `data`
// share a name, and inside a member function the MEMBER wins lookup, so the unqualified form
// reads as calling the union object. Phorm has no such collision -- `sa.data` and `data(sa)`
// are different syntax there -- so this qualification is a C++ spelling detail, not a
// divergence.
template <class T, size_t N>
T* small_array<T, N>::operator[](size_t i) { return pstd::data(this) + i; }

template <class T, size_t N>
const T* small_array<T, N>::operator[](size_t i) const { return pstd::data(this) + i; }

// --- append ---

template <class T, size_t N>
T* push_empty(small_array<T, N>* sa) {
    if (!is_inline(sa)) return push_empty(&sa->data.heap);
    size_t n = sa->info & SMALL_ARRAY_COUNT_MASK;
    if (n + 1 > N) {
        _sa_spill(sa, n + 1);
        return push_empty(&sa->data.heap);
    }
    // The inline buffer is zero-initialized with the struct and every vacated slot is
    // re-zeroed on removal, so this slot holds all-zero bytes -- the destruction-safe state a
    // copy-assign into it depends on.
    sa->info = static_cast<unsigned char>(n + 1);
    return &sa->data.small[0] + n;
}

// ONE definition where the Phorm source needs a `#if (is_pointer<T>())` split between `=@`
// and `=`. That split is about Phorm's auto-deref -- plain `=` through a `T*` slot would copy
// the POINTEE when T is itself a pointer -- and C++ has no such ambiguity, so this is a
// translated idiom like `#if` becoming `if constexpr`, not a divergence in behaviour.
template <class T, size_t N>
T* push(small_array<T, N>* sa, T val) {
    T* slot = push_empty(sa);
    *slot = val;
    return slot;
}

// --- removal ---
//
// Returns void rather than array's `pop() -> T`: the value-returning shape copies the element
// out and then has to destroy the slot anyway. Read it with `back()` first if you want it.
template <class T, size_t N>
void pop(small_array<T, N>* sa) {
    size_t n = len(sa);
    if (n == 0) return;
    // Destroy AND zero: the slot stays addressable and a later push writes into it, and
    // `*slot = val` runs assignment's destroy-the-old-value half over whatever bits are there.
    destroy_and_clear_range(data(sa) + (n - 1), size_t(1));
    _sa_set_count(sa, n - 1);
}

// Empties the container but keeps the spilled block, matching array's `clear` and deque's --
// shrinking is shrink_to_fit's job, not clear's.
template <class T, size_t N>
void clear(small_array<T, N>* sa) {
    size_t n = len(sa);
    if (n > 0) destroy_and_clear_range(data(sa), n);
    _sa_set_count(sa, 0);
}

// --- lifecycle ---

// Copy constructor. Without one, copying a spilled small_array would duplicate the ThinArray<T>
// handle and free the block twice. A copy that fits inline needs no allocation at all.
template <class T, size_t N>
small_array<T, N>::small_array(const small_array<T, N>& src) : info(0) {
    std::memset(reinterpret_cast<unsigned char*>(&data.small[0]), 0, N * sizeof(T));
    size_t n = len(&src);
    if (n == 0) return;
    reserve(this, n);        // spills only if n > N
    // Element-wise, so a managed T is deep-copied rather than aliased. A bit-copy would share
    // any inner pointers and double-free at scope exit. The destination slots are zero (fresh
    // inline buffer, or _grow's zero-filled capacity), which is what makes assign into them
    // safe.
    T* dst = pstd::data(this);          // qualified: see operator[] above
    const T* srcp = pstd::data(&src);
    for (size_t i = 0; i < n; ++i) dst[i] = srcp[i];
    _sa_set_count(this, n);
}

template <class T, size_t N>
small_array<T, N>::~small_array() {
    // BOTH arms are this destructor's business, which is the one place the union layout costs
    // something rather than saving it. A union carries no tag, so nothing but the tag bit
    // knows which arm is live.
    if ((info & SMALL_ARRAY_SPILLED) == 0) {
        size_t n = info & SMALL_ARRAY_COUNT_MASK;
        if (n > 0) destroy_range(&data.small[0], n);
    } else {
        // ThinArray's own destructor frees the block and nulls its pointer. Called explicitly
        // because the arm lives in a union, so nothing runs it for us.
        data.heap.~ThinArray<T>();
    }
    // A repeat drop must be a NULL-drop: zero reads as "inline, empty".
    info = 0;
}

}  // namespace pstd

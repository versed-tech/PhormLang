// ring_array.hpp -- the C++ port of scripts/modules/ring_array.phorm, for COMPILE-TIME and
// EXECUTION comparison. A FIFO queue over one contiguous power-of-two block.
//
// SHAPE: an `Array<T>` whose LENGTH is the ring's CAPACITY -- every slot exists, and unused
// ones hold all-zero bytes -- plus a head index and a live count. Capacity is always 0 or a
// power of two, so the index wrap is `& (cap - 1)` rather than a modulo.
//
// IT HAS NO DESTRUCTOR, ON EITHER SIDE, AND THAT IS THE DESIGN. `buf` is an ordinary member,
// so the language destroys all `cap` slots and frees the block on its own. Live elements are
// destroyed exactly once; a vacated slot was zeroed on the way out, so visiting it again is a
// null-drop. Every removal path here therefore destroys AND zeroes, and getting that wrong
// would not leak -- it would double-destroy, which is the failure the Phorm module's comments
// call out at each site.
//
// WHY IT EARNS A ROW SEPARATE FROM deque: this is the FIFO that gives up reference stability.
// Growth relocates every element, so a `T*` taken beforehand dangles. `deque` and
// `stable_array` exist for the callers that cannot accept that. Rust's `VecDeque` is a ring
// and offers no stability either, which is the same admission in another language.
//
// TWO DIVERGENCES FROM THE PHORM SOURCE:
//
//   1. THE PINNED-TYPE ASSERT IS STATED, NOT ENFORCED. `_ring_array_relinearize` opens with
//      `#assert(is_relocatable<T>(), ...)` because growth memcpys every element to a new
//      address without calling anything. array.hpp carries an `is_relocatable_v` predicate, so
//      the check is expressible here and IS asserted -- but only as far as that predicate
//      goes, which cannot see a type holding a pointer into itself. Same limit memory.hpp
//      records for `swap`.
//
//   2. NO `is_pointer<T>()` BRANCH in the by-value push. Phorm's `push_back(r, val)` needs
//      `*slot =@ val` for a pointer T, because plain `=` auto-derefs and would copy the
//      pointee; C++ has no auto-deref, so `*slot = val` is already the pointer store and the
//      `#if` has nothing to select between. The branch is absent here because the ambiguity it
//      resolves does not exist, not because the case is unhandled.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "array.hpp"
#include "memory.hpp"
#include "span.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace pstd {

// Growth doubles from a floor of 8, mirroring Odin's `max(min_capacity, 8, len*2)`.
inline constexpr size_t RING_ARRAY_MIN_CAP = 8;

template <class T>
struct ring_array {
    // Storage, whose LENGTH is the CAPACITY. See the header comment for why this type needs
    // no destructor of its own.
    Array<T> buf;
    size_t head = 0;    // slot holding element 0
    size_t count = 0;

    ring_array() = default;

    // UNCHECKED, unlike `at`, and that is the module's split rather than the port's: the
    // subscript does the mask and nothing else. Phorm spells these as free operators taking
    // the receiver as a pointer; C++ requires a member. Defined out-of-line because they need
    // `begin` and `len`, which are declared below.
    T* operator[](size_t i);
    const T* operator[](size_t i) const;
};

// --- size ------------------------------------------------------------------

template <class T>
size_t len(const ring_array<T>* r) {
    return r->count;
}

template <class T>
bool empty(const ring_array<T>* r) {
    return r->count == 0;
}

// Kept as `len(buf)` rather than a `cap` field on purpose -- duplicated state is state that
// can drift, and the two would have to agree after every growth.
template <class T>
size_t capacity(const ring_array<T>* r) {
    return len(r->buf);
}

// --- growth ----------------------------------------------------------------

// Rebuild the storage at `new_cap` with element 0 back at slot 0. Both growth and
// `make_contiguous` route through here, so "unwrap the ring into linear order" has ONE
// implementation.
template <class T>
void _ring_array_relinearize(ring_array<T>* r, size_t new_cap) {
    // A PINNED element cannot live here: this MOVES every element to a new address without
    // calling anything. The concrete difference from `deque`, whose elements never move.
    static_assert(is_relocatable_v<T>,
                  "ring_array element type is PINNED: growth relocates it");

    Array<T> nb;
    reserve(nb, new_cap);
    _set_size(nb, new_cap);   // every slot exists and is zero-filled by _grow

    size_t cap = len(r->buf);
    if (r->count > 0) {
        // The live elements are one or two runs: [head, cap) then [0, rest).
        size_t first = r->count;
        if (cap - r->head < first) first = cap - r->head;
        // THE BYTE MOVE IS THE POINT, so the pointers are cast to `unsigned char*` rather
        // than left typed. This RELOCATES elements without running a move constructor,
        // matching the Phorm source and the `relocate` primitive in memory.hpp; a typed
        // memcpy of a non-trivially-copyable T is the same instruction but reads as an
        // oversight, and clang warns on it (-Wnontrivial-memcall). The static_assert above is
        // what makes the relocation legal.
        std::memcpy(reinterpret_cast<unsigned char*>(begin(nb)),
                    reinterpret_cast<const unsigned char*>(begin(r->buf) + r->head),
                    first * sizeof(T));
        if (first < r->count) {
            std::memcpy(reinterpret_cast<unsigned char*>(begin(nb) + first),
                        reinterpret_cast<const unsigned char*>(begin(r->buf)),
                        (r->count - first) * sizeof(T));
        }
        // The old slots now hold stale COPIES of elements the new block owns. Zero them so
        // the old array's cleanup is a null-drop rather than a second destruction.
        std::memset(reinterpret_cast<unsigned char*>(begin(r->buf)), 0, cap * sizeof(T));
    }

    // `nb` leaves holding the OLD block, all-zero, and frees it at scope end.
    swap(&r->buf, &nb);
    r->head = 0;
}

template <class T>
void reserve(ring_array<T>* r, size_t want) {
    size_t cap = len(r->buf);
    if (want <= cap) return;
    // Doubling from a power of two stays a power of two, which is what keeps the wrap a mask
    // rather than a modulo.
    size_t nc = cap * 2;
    if (nc < RING_ARRAY_MIN_CAP) nc = RING_ARRAY_MIN_CAP;
    while (nc < want) nc *= 2;
    _ring_array_relinearize(r, nc);
}

// --- element access --------------------------------------------------------
//
// Index 0 is the FRONT. The slot is `(head + i) & (cap - 1)`: a power-of-two capacity indexed
// by mask is a choice rather than a consensus. Odin's `queue` uses `% len(data)`, and Rust's
// `VecDeque` moved OFF a power-of-two requirement. The mask costs up to 2x capacity slack and
// buys an `and` instead of a `div` on the hottest path of an actor mailbox.

template <class T>
T* at(ring_array<T>* r, size_t i) {
    // ALWAYS checked, matching array's and deque's `at`.
    if (i >= r->count) {
        std::fprintf(stderr, "ring_array at: index out of range\n");
        std::abort();
    }
    return begin(r->buf) + ((r->head + i) & (len(r->buf) - 1));
}

template <class T>
const T* at(const ring_array<T>* r, size_t i) {
    if (i >= r->count) {
        std::fprintf(stderr, "ring_array at: index out of range\n");
        std::abort();
    }
    return begin(r->buf) + ((r->head + i) & (len(r->buf) - 1));
}

template <class T>
T* ring_array<T>::operator[](size_t i) {
    return begin(buf) + ((head + i) & (len(buf) - 1));
}

template <class T>
const T* ring_array<T>::operator[](size_t i) const {
    return begin(buf) + ((head + i) & (len(buf) - 1));
}

template <class T>
T* front(ring_array<T>* r) { return at(r, 0); }

template <class T>
T* back(ring_array<T>* r) { return at(r, r->count - 1); }

template <class T>
const T* front(const ring_array<T>* r) { return at(r, 0); }

template <class T>
const T* back(const ring_array<T>* r) { return at(r, r->count - 1); }

// --- insertion -------------------------------------------------------------
//
// The `-> T*` forms return zeroed storage to construct into, matching deque's
// push_back/push_front and array's push_empty.

template <class T>
T* push_back(ring_array<T>* r) {
    reserve(r, r->count + 1);
    size_t slot = (r->head + r->count) & (len(r->buf) - 1);
    ++r->count;
    return begin(r->buf) + slot;
}

template <class T>
T* push_front(ring_array<T>* r) {
    reserve(r, r->count + 1);
    size_t cap = len(r->buf);
    // `+ cap - 1` rather than `- 1`: head is size_t, so decrementing from 0 underflows to
    // SIZE_MAX instead of going negative, and the mask would then hand back the wrong slot
    // rather than failing.
    r->head = (r->head + cap - 1) & (cap - 1);
    ++r->count;
    return begin(r->buf) + r->head;
}

template <class T>
T* push_back(ring_array<T>* r, const T& val) {
    T* slot = push_back(r);
    *slot = val;
    return slot;
}

template <class T>
T* push_front(ring_array<T>* r, const T& val) {
    T* slot = push_front(r);
    *slot = val;
    return slot;
}

// --- removal ---------------------------------------------------------------
//
// Destroy AND zero: the slot stays part of the storage array, so cleanup will visit it again
// at scope end. Zeroed, that visit is a null-drop; left stale, it is a second destruction of
// an element this ring no longer owns.

template <class T>
void pop_front(ring_array<T>* r) {
    if (r->count == 0) return;
    size_t cap = len(r->buf);
    destroy_and_clear_range(begin(r->buf) + r->head, 1);
    r->head = (r->head + 1) & (cap - 1);
    --r->count;
}

template <class T>
void pop_back(ring_array<T>* r) {
    if (r->count == 0) return;
    size_t cap = len(r->buf);
    size_t slot = (r->head + r->count - 1) & (cap - 1);
    destroy_and_clear_range(begin(r->buf) + slot, 1);
    --r->count;
}

// Empties the ring but keeps the block. Resets `head` because an empty ring has no reason to
// start anywhere but 0, and doing so keeps the next fill contiguous for free.
template <class T>
void clear(ring_array<T>* r) {
    size_t cap = len(r->buf);
    if (cap > 0 && r->count > 0) {
        size_t first = r->count;
        if (cap - r->head < first) first = cap - r->head;
        destroy_and_clear_range(begin(r->buf) + r->head, first);
        if (first < r->count) {
            destroy_and_clear_range(begin(r->buf), r->count - first);
        }
    }
    r->head = 0;
    r->count = 0;
}

// --- contiguity escape hatch -----------------------------------------------

// Rotate the contents so element 0 sits at slot 0, and return a flat view of them (Rust's
// `make_contiguous`). The returned span is invalidated by any later growth, exactly as a `T*`
// into an Array<T> is.
//
// COST: this rotates by rebuilding, so a wrapped ring pays one allocation. Rust's does it in
// place. The single shared path was preferred over an in-place rotate plus a memmove fast path
// for the already-unwrapped case: the fast path is easy, but it doubles the number of places
// that have to get the "zero the vacated slots" rule right.
template <class T>
span<T> make_contiguous(ring_array<T>* r) {
    if (r->head != 0) {
        _ring_array_relinearize(r, len(r->buf));
    }
    return span<T>(begin(r->buf), r->count);
}

}  // namespace pstd

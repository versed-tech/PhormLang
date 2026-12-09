// deque.hpp -- C++ port of scripts/modules/deque.phorm, for COMPILE-TIME comparison.
//
// It is here because it is a DIFFERENT SHAPE from Array<T>, not more of the same one: a map of block pointers, two
// divisions per element access, and a destructor that walks live elements and then frees
// blocks. An element-type rung of this costs the compiler something an Array rung does not.
//
// FIDELITY RULE (README): port the PHORM SOURCE SHAPE, use C++ idioms only where they carry
// the same meaning. So the struct stays four fields -- `Array<T*> map`, first_block,
// first_slot, count -- and everything but the ctor/dtor stays a FREE function, matching
// Phorm's UFCS API and keeping the overload-resolution load comparable. An idiomatic
// std::deque would be a different data structure and would make this a language-design
// comparison instead of a compiler one.
//
// WHAT THE TYPE IS FOR, preserved from the Phorm source because it dictates the shape:
// C++ [deque.modifiers]/1 -- an insertion at either end invalidates iterators but NOT
// references to elements. Elements never move, which is also why a PINNED type is legal
// here and not in Array<T>: the MAP reallocates, but it holds pointers, not elements.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "array.hpp"
#include "memory.hpp"   // destroy_range / destroy_and_clear_range, as deque.phorm imports memory

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <type_traits>
#include <utility>

namespace pstd {

// Initial map slots, and where the first block sits in it. Centred so the first push_front
// costs no map work, mirroring libstdc++ starting `_M_start` at
// `map + (map_size - num_nodes) / 2`.
inline constexpr size_t DEQUE_INITIAL_MAP = 8;

// Locked decision 1 in the Phorm source: libc++'s block shape. A ~4 KB block with a floor
// of 16 elements. libstdc++'s 512-BYTE block gives a 64-byte element only 8 slots; MSVC caps
// at 16 elements and collapses to ONE element per block above 8 bytes, which is one heap
// allocation per element for a 16-byte pair.
template <class T>
inline constexpr size_t _deque_block_cap() {
    if constexpr (sizeof(T) >= 256) {
        return 16;
    } else {
        size_t per = 4096 / sizeof(T);
        if (per < 16) return 16;
        return per;
    }
}

// =============================================================================
// deque<T> -- equal-size blocks plus a MAP of block pointers
// =============================================================================
template <class T>
struct deque {
    using element_type = T;
    // Block pointers. Slots outside the live range are null. This is a managed FIELD: its
    // own destructor frees the map's storage, and ~deque frees the BLOCKS, which nothing
    // else knows about. Doing both in ~deque would free the map twice.
    Array<T*> map;
    size_t first_block;   // index in `map` of the block holding element 0
    size_t first_slot;    // offset within that block of element 0
    size_t count;         // live elements

    // Zero-initialized: empty map, no elements. Phorm's `deque<T>()` returns a
    // zero-initialized local under the universal initialization model.
    deque() : map(), first_block(0), first_slot(0), count(0) {}

    ~deque();

    // deque.phorm exports `operator []` as a FREE function over `deque<T>*`, which C++
    // cannot spell: operator[] must be a non-static member. So it is translated the same way
    // the ctors and dtor are, for the same reason -- the lowering is a hidden receiver
    // either way. Unchecked in neither language: both forward to `at`, which range-checks.
    T* operator[](size_t i);
    const T* operator[](size_t i) const;

    // COPY AND MOVE ARE LEFT IMPLICIT, and the exerciser does not use them, because
    // deque.phorm declares neither. An implicit field-wise copy would deep-copy the map and
    // leave two deques pointing at one set of blocks, and the Phorm side has exactly the
    // same hazard. Declaring them here -- either way, deleted or defined -- would be this
    // port inventing an API the source does not have.
};

// --- internal addressing ---
//
// Element `i` sits at linear position `first_slot + i` counted from the start of
// `first_block`, so its block is `first_block + linear / B` and its slot is `linear % B`.
// Every block is exactly B elements, which is what makes this two divisions and not a search.

template <class T>
void _deque_init(deque<T>* d) {
    if (len(d->map) > 0) return;
    resize(d->map, DEQUE_INITIAL_MAP);   // zero-filled: all slots null
    d->first_block = DEQUE_INITIAL_MAP / 2;
    d->first_slot = 0;
    d->count = 0;
}

// How many map slots the live elements currently span. At least one, because an empty deque
// still owns the block its next element will go into.
template <class T>
size_t _deque_used_blocks(const deque<T>* d) {
    size_t B = _deque_block_cap<T>();
    size_t linear_end = d->first_slot + d->count;
    if (linear_end == 0) return 1;
    return (linear_end + B - 1) / B;
}

// libstdc++'s `_M_reallocate_map`, both halves.
//
// RE-CENTRING IS THE PART A NAIVE IMPLEMENTATION OMITS, and without it the canonical deque
// workload breaks: a queue that pushes back and pops front walks steadily up the map, so
// with growth alone it reallocates forever while using a bounded number of blocks.
// Re-centring slides the live range back to the middle of a map that already has room, and
// only a map genuinely too small is grown.
template <class T>
void _deque_reallocate_map(deque<T>* d, size_t nodes_to_add, bool add_at_front) {
    size_t map_size = len(d->map);
    size_t old_num = _deque_used_blocks(d);
    size_t new_num = old_num + nodes_to_add;
    size_t new_first = 0;

    if (map_size > 2 * new_num) {
        // Room already: slide the live range back to centre.
        new_first = (map_size - new_num) / 2;
        if (add_at_front) new_first += nodes_to_add;
        if (new_first < d->first_block) {
            for (size_t k = 0; k < old_num; ++k) {
                d->map.ptr[new_first + k] = d->map.ptr[d->first_block + k];
            }
        } else if (new_first > d->first_block) {
            // Backwards, so a forward-overlapping range does not clobber itself.
            for (size_t k = 0; k < old_num; ++k) {
                size_t r = old_num - 1 - k;
                d->map.ptr[new_first + r] = d->map.ptr[d->first_block + r];
            }
        }
        // Null the slots the range no longer occupies, so a stale block pointer is never
        // freed twice by the destructor.
        for (size_t k = 0; k < old_num; ++k) {
            size_t old_i = d->first_block + k;
            if (old_i < new_first || old_i >= new_first + old_num) {
                d->map.ptr[old_i] = nullptr;
            }
        }
        d->first_block = new_first;
        return;
    }

    // Genuinely too small: libstdc++'s growth formula.
    size_t bump = map_size;
    if (nodes_to_add > bump) bump = nodes_to_add;
    size_t new_map_size = map_size + bump + 2;

    Array<T*> nm;
    resize(nm, new_map_size);            // zero-filled
    new_first = (new_map_size - new_num) / 2;
    if (add_at_front) new_first += nodes_to_add;
    for (size_t k = 0; k < old_num; ++k) {
        nm.ptr[new_first + k] = d->map.ptr[d->first_block + k];
    }
    // swap, not assign: assigning would deep-copy the new map and then drop it. After the
    // swap `nm` holds the OLD map and frees it at scope exit, which frees only the pointer
    // array, never the blocks it used to point at.
    swap(&d->map, &nm);
    d->first_block = new_first;
}

// --- teardown ---

template <class T>
deque<T>::~deque() {
    // Destroy the LIVE elements, then free every block. The map is NOT freed here: it is an
    // ordinary managed field, so its own destructor runs after this body.
    size_t B = _deque_block_cap<T>();
    size_t remaining = count;
    size_t linear = first_slot;
    while (remaining > 0) {
        size_t bi = first_block + linear / B;
        size_t slot = linear % B;
        size_t here = B - slot;
        if (here > remaining) here = remaining;
        destroy_range(map.ptr[bi] + slot, here);
        linear += here;
        remaining -= here;
    }

    size_t nslots = len(map);
    for (size_t i = 0; i < nslots; ++i) {
        T* blk = map.ptr[i];
        if (blk != nullptr) {
            std::free(blk);
            // A repeat drop must be a NULL-drop.
            map.ptr[i] = nullptr;
        }
    }
    count = 0;
}

// --- queries ---
//
// A reader returning a VALUE needs only one definition, as in array.hpp: a mutable receiver
// binds to the const one.

template <class T>
size_t len(const deque<T>* d) { return d->count; }

template <class T>
bool empty(const deque<T>* d) { return d->count == 0; }

// --- element access ---
//
// Returns `T*`: the pointer IS the product of this type. Phorm's `panic` has no C++
// equivalent that keeps the contract (no exceptions, and no sensible in-band value -- a null
// T* just moves the crash to the caller's next line), so this is the same fprintf + abort
// array.hpp's `_bounds_check` uses.

template <class T>
void _deque_range_check(const deque<T>* d, size_t i) {
    if (i >= d->count) {
        std::fprintf(stderr, "deque at: index out of range\n");
        std::abort();
    }
}

template <class T>
T* at(deque<T>* d, size_t i) {
    _deque_range_check(d, i);
    size_t B = _deque_block_cap<T>();
    size_t linear = d->first_slot + i;
    return d->map.ptr[d->first_block + linear / B] + (linear % B);
}

template <class T>
T* front(deque<T>* d) { return at(d, 0); }

template <class T>
T* back(deque<T>* d) { return at(d, d->count - 1); }

// --- const readers ---
//
// Only the pointer-returning readers need the const/mutable pair, because only there does
// the return type differ. Same rule as array.hpp and as deque.phorm.

template <class T>
const T* at(const deque<T>* d, size_t i) {
    _deque_range_check(d, i);
    size_t B = _deque_block_cap<T>();
    size_t linear = d->first_slot + i;
    return d->map.ptr[d->first_block + linear / B] + (linear % B);
}

template <class T>
const T* front(const deque<T>* d) { return at(d, 0); }

template <class T>
const T* back(const deque<T>* d) { return at(d, d->count - 1); }

// Defined out of line: both forward to `at`, which is declared above them.
template <class T>
T* deque<T>::operator[](size_t i) { return at(this, i); }

template <class T>
const T* deque<T>::operator[](size_t i) const { return at(this, i); }

// --- internal: make sure a map slot holds a block ---

template <class T>
void _deque_ensure_block(deque<T>* d, size_t bi) {
    if (d->map.ptr[bi] != nullptr) return;
    size_t B = _deque_block_cap<T>();
    unsigned char* raw = alloc_zeroed(B * sizeof(T));
    d->map.ptr[bi] = reinterpret_cast<T*>(raw);
}

// --- append / prepend ---
//
// Both CONSTRUCT IN PLACE, returning a `T*` to zeroed storage the caller fills: Array<T>'s
// push is copy-construct plus destruct-scratch, and there is nothing to sequence if the
// value is never copied. It also lets a deque hold a type that cannot be copied at all.

template <class T>
T* push_back(deque<T>* d) {
    _deque_init(d);
    size_t B = _deque_block_cap<T>();
    size_t linear = d->first_slot + d->count;
    size_t bi = d->first_block + linear / B;
    if (bi >= len(d->map)) {
        _deque_reallocate_map(d, 1, false);
        bi = d->first_block + linear / B;      // first_block moved
    }
    _deque_ensure_block(d, bi);
    ++d->count;
    return d->map.ptr[bi] + (linear % B);
}

template <class T>
T* push_front(deque<T>* d) {
    _deque_init(d);
    size_t B = _deque_block_cap<T>();
    // An empty deque has no element to sit before, so the first push_front is a push_back.
    // Without this the deque would walk one block backwards per empty-then-push_front cycle
    // for no reason.
    if (d->count == 0) return push_back(d);
    if (d->first_slot == 0) {
        if (d->first_block == 0) {
            _deque_reallocate_map(d, 1, true);
        }
        d->first_block -= 1;
        d->first_slot = B - 1;
    } else {
        d->first_slot -= 1;
    }
    _deque_ensure_block(d, d->first_block);
    ++d->count;
    return d->map.ptr[d->first_block] + d->first_slot;
}

// Convenience for plain values. Thin wrappers, NOT the primary API: they take T by value, so
// they are unavailable to exactly the noncopyable and pinned types the in-place forms serve.
template <class T>
T* push_back(deque<T>* d, T val) {
    T* slot = push_back(d);
    *slot = val;
    return slot;
}

template <class T>
T* push_front(deque<T>* d, T val) {
    T* slot = push_front(d);
    *slot = val;
    return slot;
}

// --- removal at the ends ---
//
// NO SHRINK-ON-POP: blocks stay allocated, so a queue that drains and refills does not
// thrash. `compact()` is the explicit opt-in. The block FREED below is a different thing: a
// drained block sits behind `first_block`, outside the live range `_deque_used_blocks`
// reports, so the next map re-centring nulls its slot and leaks it (measured on the Phorm
// side at 248 blocks / 1 MB from an 8000-cycle queue workload).

template <class T>
void pop_front(deque<T>* d) {
    if (d->count == 0) return;
    size_t B = _deque_block_cap<T>();
    destroy_and_clear_range(at(d, 0), size_t(1));
    ++d->first_slot;
    if (d->first_slot == B) {
        std::free(d->map.ptr[d->first_block]);
        d->map.ptr[d->first_block] = nullptr;
        d->first_slot = 0;
        d->first_block += 1;
    }
    --d->count;
}

template <class T>
void pop_back(deque<T>* d) {
    if (d->count == 0) return;
    size_t B = _deque_block_cap<T>();
    size_t linear = d->first_slot + d->count - 1;
    destroy_and_clear_range(at(d, d->count - 1), size_t(1));
    --d->count;
    // Symmetric to pop_front: if the element removed was the FIRST in its block, that block
    // now holds nothing and would otherwise be stranded past the live range the same way.
    if (linear % B == 0) {
        size_t bi = d->first_block + linear / B;
        if (d->map.ptr[bi] != nullptr) {
            std::free(d->map.ptr[bi]);
            d->map.ptr[bi] = nullptr;
        }
    }
}

// --- bulk ---

template <class T>
void clear(deque<T>* d) {
    while (d->count > 0) pop_back(d);
}

// Release blocks the live range no longer covers, and shrink the map around it. Explicit,
// mirroring shrink_to_fit on Array<T>, because a deque used as a queue would otherwise
// thrash on every drain.
template <class T>
void compact(deque<T>* d) {
    size_t nslots = len(d->map);
    if (nslots == 0) return;
    size_t used = _deque_used_blocks(d);

    for (size_t i = 0; i < nslots; ++i) {
        if (i < d->first_block || i >= d->first_block + used) {
            T* blk = d->map.ptr[i];
            if (blk != nullptr) {
                std::free(blk);
                d->map.ptr[i] = nullptr;
            }
        }
    }

    Array<T*> nm;
    resize(nm, used);
    for (size_t k = 0; k < used; ++k) {
        nm.ptr[k] = d->map.ptr[d->first_block + k];
    }
    swap(&d->map, &nm);
    d->first_block = 0;
}

}  // namespace pstd

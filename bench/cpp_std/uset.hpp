// uset.hpp -- a C++ port of scripts/modules/uset.phorm, for compile-time and codegen
// comparison. Robin Hood hash SET: open addressing, backward-shift deletion, storage in an
// Array<USetEntry<T>> so the array port handles all memory.
//
// Port of the PHORM SOURCE SHAPE, not an idiomatic-C++ rewrite: thin struct, free functions,
// the same probe/displacement/deletion algorithms and the same load factor. An idiomatic
// version would be a node-based std::unordered_set, which shares almost nothing with this.
// See README.md for the corpus's fidelity rule.
//
// WHAT IT ADDS TO THE CORPUS, next to umap: the SAME container shape carrying ONE type
// parameter instead of two. That is the point of porting it rather than assuming it behaves
// like the map -- an entry here is `{hash, T}` against the map's `{hash, K, V}`, so the bucket
// is smaller, the probe touches fewer bytes per step, and the type axis is a single element
// type again. It also reuses umap's `_um_dib` rather than redefining it, exactly as the Phorm
// module does.
//
// NOTE THE LOAD FACTOR IS 7/8, NOT umap's 3/4. Not a transcription slip -- uset.phorm grows
// at `count * 8 >= cap * 7`. A set stores less per entry, so it tolerates a denser table
// before probe lengths hurt, and copying the map's 3/4 here would silently change how often
// the thing under measurement rehashes.

#pragma once

#include "array.hpp"
#include "hash.hpp"
#include "memory.hpp"
#include "umap.hpp"     // _um_dib -- shared with the map, as uset.phorm shares it

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace pstd {

template <class T>
struct USetEntry {
    size_t hash;
    T element;
};

inline constexpr size_t _US_MIN_CAP = 16;

template <class T>
struct uset {
    Array<USetEntry<T>> buckets;
    size_t count;

    uset();
    // Deep copy. Preserves the exact bucket LAYOUT rather than re-inserting, because probing
    // depends on slot positions.
    uset(const uset& src);
    uset(uset&& src) noexcept : buckets(static_cast<Array<USetEntry<T>>&&>(src.buckets)),
                                count(src.count) { src.count = 0; }

    // No explicit destructor, matching the Phorm module: field-recursive cleanup destroys the
    // Array<USetEntry<T>> field, whose own destructor destroys each entry's element.
};

// --- internal: find slot for element ----------------------------------------
//
// Found: index of the matching entry. Not found: index of the first empty entry on the probe
// path, which is where an insert would go.
template <class T>
size_t _us_find(const uset<T>& s, const T& elem) {
    size_t cap = len(s.buckets);
    if (cap == 0) { return 0; }
    size_t h = hash_nonzero(hash(elem));
    size_t idx = h & (cap - 1);
    while (true) {
        size_t bh = (s.buckets.ptr + idx)->hash;
        if (bh == 0) { return idx; }
        if (bh == h && (s.buckets.ptr + idx)->element == elem) { return idx; }
        idx = (idx + 1) & (cap - 1);
    }
}

// --- internal: Robin Hood insert (assumes capacity available) ---------------
//
// `elem` is IN-OUT: this takes ownership of what it points at and leaves it ZEROED, so the
// caller's ordinary teardown has nothing left to destroy. `relocate` for the carry-in and the
// empty-slot placement (destination already empty, so one copy plus one zero suffices);
// `swap` for displacement, which genuinely exchanges two live entries.
template <class T>
void _us_insert_entry(uset<T>& s, size_t h, T* elem) {
    size_t cap = len(s.buckets);
    size_t idx = h & (cap - 1);
    size_t cur_dib = 0;
    size_t cur_h = h;
    T cur_e{};
    relocate(&cur_e, elem);
    while (true) {
        USetEntry<T>* slot = s.buckets.ptr + idx;
        if (slot->hash == 0) {
            slot->hash = cur_h;
            relocate(&slot->element, &cur_e);
            s.count = s.count + 1;
            return;
        }
        // Already present: `cur_e` still owns the incoming element and is destroyed at scope
        // exit, which is correct -- the set keeps the copy it already had.
        if (slot->hash == cur_h && slot->element == cur_e) { return; }
        size_t slot_dib = _um_dib(idx, slot->hash, cap);
        if (cur_dib > slot_dib) {
            size_t tmp_h = slot->hash;
            slot->hash = cur_h;
            cur_h = tmp_h;
            swap(&slot->element, &cur_e);
            cur_dib = slot_dib;
        }
        idx = (idx + 1) & (cap - 1);
        ++cur_dib;
    }
}

// --- internal: grow and rehash ----------------------------------------------
// Rehash into `new_cap` entries (a power of two).
template <class T>
void _us_rehash(uset<T>& s, size_t new_cap) {
    Array<USetEntry<T>> old;
    swap(&s.buckets, &old);
    const size_t old_cap = len(old);
    s.count = 0;
    resize(s.buckets, new_cap);
    size_t i = 0;
    while (i < old_cap) {
        size_t bh = (old.ptr + i)->hash;
        if (bh != 0) {
            // Relocates out of the old entry, leaving it zeroed.
            _us_insert_entry(s, bh, &(old.ptr + i)->element);
        }
        ++i;
    }
    // Free the block with no per-entry destruction, CORRECT only because the loop above
    // relocated every element out and zeroed what it left. The Phorm module records that
    // this was once wrong and leaked every managed element at every doubling.
    _free_storage(old);
}

template <class T>
void _us_grow(uset<T>& s) {
    size_t new_cap = len(s.buckets) * 2;
    if (new_cap < _US_MIN_CAP) { new_cap = _US_MIN_CAP; }
    _us_rehash(s, new_cap);
}

// --- ctors ------------------------------------------------------------------
//
// No HASHABLE assert, for the reason given at umap's ctor (divergence 13): C++ has no trait
// registry, so an unhashable T fails inside `_us_find` rather than at the declaration.
template <class T>
uset<T>::uset() : buckets(), count(0) {}

template <class T>
uset<T>::uset(const uset& src) : buckets(), count(src.count) {
    size_t sz = len(src.buckets);
    size_t cap = capacity(src.buckets);
    if (src.buckets.ptr != nullptr) {
        size_t elem_size = sizeof(USetEntry<T>);
        // A zero-filled block of the same capacity, which Array's own primitives make.
        reserve(buckets, cap);
        USetEntry<T>* new_ptr = buckets.ptr;
        if (sz > 0) {
            std::memcpy(new_ptr, src.buckets.ptr, sz * elem_size);
            // The memcpy duplicated the LAYOUT, including any heap pointer a managed element
            // holds. Re-assign those so the copy owns independent data; the memset first is
            // what stops assignment's destroy-the-old-value half from freeing the source's
            // buffer through the duplicated pointer.
            if constexpr (!std::is_trivially_copyable_v<T>) {
                for (size_t i = 0; i < sz; ++i) {
                    if ((new_ptr + i)->hash != 0) {
                        std::memset(&(new_ptr + i)->element, 0, sizeof(T));
                        (new_ptr + i)->element = (src.buckets.ptr + i)->element;
                    }
                }
            }
        }
        _set_size(buckets, sz);
    }
}

// --- public API -------------------------------------------------------------

template <class T>
size_t reserve(uset<T>& s, size_t new_cap) {
    if (new_cap <= len(s.buckets)) { return len(s.buckets); }
    // Round up to a power of 2 -- the home bucket is computed by masking.
    size_t cap = _US_MIN_CAP;
    while (cap < new_cap) { cap *= 2; }
    _us_rehash(s, cap);
    return len(s.buckets);
}

template <class T>
size_t len(const uset<T>& s) { return s.count; }

template <class T>
bool empty(const uset<T>& s) { return s.count == 0; }

template <class T>
bool contains(const uset<T>& s, const T& elem) {
    size_t cap = len(s.buckets);
    if (cap == 0) { return false; }
    size_t idx = _us_find(s, elem);
    return (s.buckets.ptr + idx)->hash != 0;
}

// Grows at 7/8, not umap's 3/4 -- see the header.
template <class T>
bool add(uset<T>& s, T elem) {
    size_t cap = len(s.buckets);
    if (cap == 0 || s.count * 8 >= cap * 7) {
        _us_grow(s);
        cap = len(s.buckets);
    }
    size_t h = hash_nonzero(hash(elem));
    size_t idx = _us_find(s, elem);
    if ((s.buckets.ptr + idx)->hash != 0) { return false; }
    // The set must OWN what it stores, so it copies here, once. Do not relocate out of `elem`
    // directly: in Phorm a by-value struct parameter can ALIAS the caller's storage, and
    // writing through it empties the caller's value.
    T owned = elem;
    _us_insert_entry(s, h, &owned);
    return true;
}

template <class T>
bool remove(uset<T>& s, const T& elem) {
    size_t cap = len(s.buckets);
    if (cap == 0) { return false; }
    size_t idx = _us_find(s, elem);
    if ((s.buckets.ptr + idx)->hash == 0) { return false; }
    // A VACATED SLOT MUST BE DESTROYED AND ZEROED, NOT MERELY MARKED EMPTY -- the same defect
    // and fix as umap's `remove`. Zeroing the hash alone leaves the element live behind a
    // `hash == 0` marker, which the copy ctor's fix-up skips and `_us_insert_entry` relocates
    // over. This was a REAL BUG in scripts/modules/uset.phorm, caught by the same repro shape
    // as umap's; both are fixed.
    destroy_and_clear_range(&(s.buckets.ptr + idx)->element, 1);
    (s.buckets.ptr + idx)->hash = 0;
    s.count = s.count - 1;
    size_t next = (idx + 1) & (cap - 1);
    while (true) {
        USetEntry<T>* slot = s.buckets.ptr + next;
        if (slot->hash == 0) { break; }
        size_t d = _um_dib(next, slot->hash, cap);
        if (d == 0) { break; }
        // RELOCATE, do not copy: the destination is always already zeroed, and `relocate`
        // leaves the source zeroed, so no slot is ever owned twice.
        USetEntry<T>* prev = s.buckets.ptr + idx;
        prev->hash = slot->hash;
        relocate(&prev->element, &slot->element);
        slot->hash = 0;
        idx = next;
        next = (next + 1) & (cap - 1);
    }
    return true;
}

template <class T>
size_t clear(uset<T>& s) {
    size_t old_count = s.count;
    size_t cap = len(s.buckets);
    size_t i = 0;
    while (i < cap) {
        // Same contract as `remove`: destroy and ZERO an occupied slot rather than only
        // marking it empty.
        if ((s.buckets.ptr + i)->hash != 0) {
            destroy_and_clear_range(&(s.buckets.ptr + i)->element, 1);
            (s.buckets.ptr + i)->hash = 0;
        }
        ++i;
    }
    s.count = 0;
    return old_count;
}

// --- iteration --------------------------------------------------------------
template <class T>
struct USetIter {
    USetEntry<T>* cur;
    USetEntry<T>* sentinel;
};

template <class T>
bool operator==(const USetIter<T>& a, const USetIter<T>& b) { return a.cur == b.cur; }

template <class T>
bool operator!=(const USetIter<T>& a, const USetIter<T>& b) { return a.cur != b.cur; }

template <class T>
USetIter<T> begin(uset<T>& s) {
    USetEntry<T>* p = begin(s.buckets);
    USetEntry<T>* e = end(s.buckets);
    while (p != e && p->hash == 0) { ++p; }
    return USetIter<T>{p, e};
}

template <class T>
USetIter<T> end(uset<T>& s) {
    USetEntry<T>* e = end(s.buckets);
    return USetIter<T>{e, e};
}

template <class T>
void advance(USetIter<T>* it) {
    ++it->cur;
    while (it->cur != it->sentinel && it->cur->hash == 0) { ++it->cur; }
}

template <class T>
T elem(const USetIter<T>& it) { return it.cur->element; }

}  // namespace pstd

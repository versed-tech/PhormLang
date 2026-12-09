// umap.hpp -- a C++ port of scripts/modules/umap.phorm, for compile-time and codegen
// comparison. Robin Hood hash map: open addressing, backward-shift deletion, storage in an
// Array<UMapBucket<K,V>> so the array port handles all memory.
//
// Port of the PHORM SOURCE SHAPE, not an idiomatic-C++ rewrite: thin struct, free functions,
// the same probe/displacement/deletion algorithms, the same load factor, the same relocation
// strategy. An idiomatic version would be a node-based std::unordered_map, which shares
// almost nothing with this and would make the comparison meaningless. See README.md.
//
// WHAT THIS CONTAINER ADDS TO THE CORPUS: a KEYED container, so its axis is key/value type
// PAIRS rather than one element type. It is also the first port whose hot path is a probe
// loop rather than a linear walk, and the first whose inner loop moves whole entries around.
//
// THE PHORM MODULE'S HARD-WON INVARIANTS, preserved here because they are the design:
//
//   * Storage is one power-of-two bucket array; the home slot is `h & (cap - 1)`, so the
//     hash's LOW bits select the bucket. That is why hash.hpp is splitmix64 rather than a
//     Fibonacci multiply -- see its header.
//   * Hash 0 means "never occupied", which is why every stored hash goes through
//     `hash_nonzero`.
//   * Insert RELOCATES, never copies. A by-value insert costs two copy-constructions and two
//     destructions per rehashed entry, and growth rehashes every entry at every doubling:
//     building a 50k-entry map runs 925,449 allocations against 101,653 for a pre-sized one,
//     24x on insert once keys cross the SSO boundary.
//   * `set` copies its parameters into locals before relocating out of them. Do NOT relocate
//     out of the by-value parameters directly: in Phorm a by-value struct parameter can ALIAS
//     the caller's storage, so that would empty the caller's key. The copy is deliberate.

#pragma once

#include "array.hpp"
#include "hash.hpp"
#include "memory.hpp"
#include "pair.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace pstd {

template <class K, class V>
struct UMapBucket {
    size_t hash;
    K key;
    V value;
};

// --- constants ---
inline constexpr size_t _UM_MIN_CAP = 16;
inline constexpr size_t _UM_LF_NUM = 3;    // load factor numerator
inline constexpr size_t _UM_LF_DEN = 4;    // denominator: 3/4 = 75%

template <class K, class V>
struct umap {
    Array<UMapBucket<K, V>> buckets;
    size_t count;

    umap();
    // Deep copy. Preserves the exact bucket LAYOUT rather than re-inserting, because probing
    // depends on slot positions.
    umap(const umap& src);
    umap(umap&& src) noexcept : buckets(static_cast<Array<UMapBucket<K, V>>&&>(src.buckets)),
                                count(src.count) { src.count = 0; }

    // DIVERGENCE 4 (README.md), as for deque and small_array: operator[] must be a non-static
    // member in C++, where umap.phorm exports it as a free operator over umap<K,V>.
    V* operator[](const K& key);

    // No explicit destructor, matching the Phorm module: field-recursive cleanup destroys the
    // Array<UMapBucket<K,V>> field, whose own destructor destroys each bucket's K and V.
};

// --- internal: distance to initial bucket -----------------------------------
size_t _um_dib(size_t idx, size_t h, size_t cap) {
    size_t home = h & (cap - 1);
    if (idx >= home) { return idx - home; }
    return cap + idx - home;
}

// --- internal: find slot for key --------------------------------------------
//
// Found: index of the matching bucket. Not found: index of the first empty bucket on the
// probe path, which is where an insert would go.
template <class K, class V>
size_t _um_find(const umap<K, V>& m, const K& key) {
    size_t cap = len(m.buckets);
    if (cap == 0) { return 0; }
    size_t h = hash_nonzero(hash(key));
    size_t idx = h & (cap - 1);
    while (true) {
        size_t bh = (m.buckets.ptr + idx)->hash;
        if (bh == 0) { return idx; }
        if (bh == h && (m.buckets.ptr + idx)->key == key) { return idx; }
        idx = (idx + 1) & (cap - 1);
    }
}

// --- internal: Robin Hood insert (assumes capacity available) ---------------
//
// `key` / `value` are IN-OUT: this takes ownership of what they point at and leaves them
// ZEROED. Callers pass storage they own and are done with. A zeroed managed value destructs
// to nothing, so the caller's ordinary teardown stays correct with nothing to track.
template <class K, class V>
void _um_insert_entry(umap<K, V>& m, size_t h, K* key, V* value) {
    size_t cap = len(m.buckets);
    size_t idx = h & (cap - 1);
    size_t cur_dib = 0;
    size_t cur_h = h;
    // The carried entry. Zero-initialized, then filled by relocation from the caller's
    // storage -- no copy construction anywhere in this function.
    K cur_k{};
    V cur_v{};
    relocate(&cur_k, key);
    relocate(&cur_v, value);
    while (true) {
        UMapBucket<K, V>* slot = m.buckets.ptr + idx;
        if (slot->hash == 0) {
            // Empty slot: relocate the carried entry in. cur_k/cur_v come back holding the
            // slot's old (zeroed) contents, so their teardown at scope exit is a no-op.
            slot->hash = cur_h;
            relocate(&slot->key, &cur_k);
            relocate(&slot->value, &cur_v);
            m.count = m.count + 1;
            return;
        }
        // Existing entry with this key: relocate the new value in. The OLD value lands in
        // cur_v and is destroyed at scope exit, which is exactly who should destroy it.
        if (slot->hash == cur_h && slot->key == cur_k) {
            swap(&slot->value, &cur_v);
            return;
        }
        // Robin Hood: a richer entry gives up its slot to a poorer one, and the two exchange
        // places. A swap, expressed as one.
        size_t slot_dib = _um_dib(idx, slot->hash, cap);
        if (cur_dib > slot_dib) {
            size_t tmp_h = slot->hash;
            slot->hash = cur_h;
            cur_h = tmp_h;
            swap(&slot->key, &cur_k);
            swap(&slot->value, &cur_v);
            cur_dib = slot_dib;
        }
        idx = (idx + 1) & (cap - 1);
        ++cur_dib;
    }
}

// --- internal: grow and rehash ----------------------------------------------
// Rehash into `new_cap` buckets (a power of two).
template <class K, class V>
void _um_rehash(umap<K, V>& m, size_t new_cap) {
    // Pull the old bucket array into a local. `m.buckets` ends up empty, ready to be
    // resized; `old` owns the old K/V allocations and its destructor at scope exit destroys
    // whatever the rehash below did not relocate out. That pairing is why ownership needs no
    // manual tracking -- freeing the block directly, without destroying bucket contents,
    // would leak every managed K/V on every growth.
    Array<UMapBucket<K, V>> old;
    swap(&m.buckets, &old);
    const size_t old_cap = len(old);
    m.count = 0;
    resize(m.buckets, new_cap);

    size_t i = 0;
    while (i < old_cap) {
        size_t bh = (old.ptr + i)->hash;
        if (bh != 0) {
            // Relocates out of `old`, leaving those buckets zeroed, so the teardown has
            // nothing left to destroy. That is the point.
            _um_insert_entry(m, bh, &(old.ptr + i)->key, &(old.ptr + i)->value);
        }
        ++i;
    }
}

template <class K, class V>
void _um_grow(umap<K, V>& m) {
    size_t new_cap = len(m.buckets) * 2;
    if (new_cap < _UM_MIN_CAP) { new_cap = _UM_MIN_CAP; }
    _um_rehash(m, new_cap);
}

// --- ctors ------------------------------------------------------------------

// DIVERGENCE 13 (README.md): NO HASHABLE ASSERT. umap.phorm opens both constructors with
// `#assert(hasTrait<K>("HASHABLE"), ...)`, and that trait is DERIVED from the registration of
// a `hash` taking exactly K (hash.hpp, divergence 11). C++ has no trait registry to query, so
// the nearest equivalent is overload resolution itself: a K with no `pstd::hash` overload
// fails inside `_um_find` rather than at the user's declaration. The error lands in a
// different place; nothing else differs. A C++20 `requires` clause could move it back to the
// declaration, but that is a C++ design the Phorm source does not have.
template <class K, class V>
umap<K, V>::umap() : buckets(), count(0) {}

template <class K, class V>
umap<K, V>::umap(const umap& src) : buckets(), count(src.count) {
    size_t sz = len(src.buckets);
    size_t cap = capacity(src.buckets);
    if (src.buckets.ptr != nullptr) {
        size_t elem_size = sizeof(UMapBucket<K, V>);
        // A zero-filled block of the same capacity, which Array's own primitives make.
        reserve(buckets, cap);
        UMapBucket<K, V>* new_ptr = buckets.ptr;
        if (sz > 0) {
            std::memcpy(new_ptr, src.buckets.ptr, sz * elem_size);
            // The memcpy above duplicated the LAYOUT, including any heap pointers a managed
            // K or V holds. Re-assign those fields so the copy owns independent data; the
            // memset first is what stops assignment's destroy-the-old-value half from
            // freeing the source's buffer through the duplicated pointer.
            // `!is_trivially_copyable_v` is this port's stand-in for Phorm's
            // `needs_cleanup<T>()`, the same substitution array.hpp already makes.
            if constexpr (!std::is_trivially_copyable_v<K> || !std::is_trivially_copyable_v<V>) {
                for (size_t i = 0; i < sz; ++i) {
                    if ((new_ptr + i)->hash != 0) {
                        if constexpr (!std::is_trivially_copyable_v<K>) {
                            std::memset(&(new_ptr + i)->key, 0, sizeof(K));
                            (new_ptr + i)->key = (src.buckets.ptr + i)->key;
                        }
                        if constexpr (!std::is_trivially_copyable_v<V>) {
                            std::memset(&(new_ptr + i)->value, 0, sizeof(V));
                            (new_ptr + i)->value = (src.buckets.ptr + i)->value;
                        }
                    }
                }
            }
        }
        _set_size(buckets, sz);
    }
}

// --- public API -------------------------------------------------------------
//
// Value-returning readers take a const receiver in a single definition, matching the corpus
// rule: only a reader handing back a pointer INTO the map would need the const/mutable pair.

template <class K, class V>
size_t len(const umap<K, V>& m) { return m.count; }

template <class K, class V>
bool empty(const umap<K, V>& m) { return m.count == 0; }

template <class K, class V>
bool contains(const umap<K, V>& m, const K& key) {
    size_t cap = len(m.buckets);
    if (cap == 0) { return false; }
    size_t idx = _um_find(m, key);
    return (m.buckets.ptr + idx)->hash != 0;
}

template <class K, class V>
size_t set(umap<K, V>& m, K key, V value) {
    size_t cap = len(m.buckets);
    if (cap == 0 || m.count * _UM_LF_DEN >= cap * _UM_LF_NUM) {
        _um_grow(m);
    }
    size_t h = hash_nonzero(hash(key));
    // The map must OWN what it stores, so it copies here -- once. See the header: relocating
    // out of the by-value parameters directly is what emptied the caller's key.
    K owned_k = key;
    V owned_v = value;
    _um_insert_entry(m, h, &owned_k, &owned_v);
    return m.count;
}

// STL-like: if the key is absent, insert a default-constructed value and return a pointer to
// it. For query-only access use try_get or contains.
template <class K, class V>
V* get(umap<K, V>& m, const K& key) {
    size_t idx;
    if (len(m.buckets) == 0) {
        V default_val{};
        set(m, key, default_val);
        idx = _um_find(m, key);
    } else {
        idx = _um_find(m, key);
        if ((m.buckets.ptr + idx)->hash == 0) {
            V default_val{};
            set(m, key, default_val);
            idx = _um_find(m, key);
        }
    }
    return &(m.buckets.ptr + idx)->value;
}

template <class K, class V>
bool try_get(const umap<K, V>& m, const K& key, V* out) {
    size_t cap = len(m.buckets);
    if (cap == 0) { return false; }
    size_t idx = _um_find(m, key);
    if ((m.buckets.ptr + idx)->hash != 0) {
        // The Phorm source guards this with `#if (is_pointer<V>())`, choosing `=@` so a
        // pointer V rebinds the out-slot instead of writing through it. C++ assignment to a
        // pointer is already a rebind, so the guard collapses -- the same translated idiom as
        // small_array's push (divergence 7).
        *out = (m.buckets.ptr + idx)->value;
        return true;
    }
    return false;
}

template <class K, class V>
bool remove(umap<K, V>& m, const K& key) {
    size_t cap = len(m.buckets);
    if (cap == 0) { return false; }
    size_t idx = _um_find(m, key);
    if ((m.buckets.ptr + idx)->hash == 0) { return false; }
    // Backward-shift deletion: walk forward while the following entries are displaced, and
    // slide each one back into the hole. Keeps the probe path unbroken without tombstones.
    //
    // A VACATED SLOT MUST BE DESTROYED AND ZEROED, NOT MERELY MARKED EMPTY. Zeroing the hash
    // alone leaves the slot's key and value LIVE behind a `hash == 0` marker, and two readers
    // treat that marker as "nothing here to own": the copy constructor's managed-field fix-up
    // runs only `if (hash != 0)`, so such a slot keeps the memcpy'd pointer and is owned by
    // BOTH maps; and `_um_insert_entry` relocates into an empty slot with `relocate`, which
    // memcpys over the old bytes without destroying them. The same holds in
    // scripts/modules/umap.phorm.
    destroy_and_clear_range(&(m.buckets.ptr + idx)->key, 1);
    destroy_and_clear_range(&(m.buckets.ptr + idx)->value, 1);
    (m.buckets.ptr + idx)->hash = 0;
    m.count = m.count - 1;
    size_t next = (idx + 1) & (cap - 1);
    while (true) {
        UMapBucket<K, V>* slot = m.buckets.ptr + next;
        if (slot->hash == 0) { break; }
        size_t d = _um_dib(next, slot->hash, cap);
        if (d == 0) { break; }
        UMapBucket<K, V>* prev = m.buckets.ptr + idx;
        // RELOCATE the entry back, do not copy it. The destination is always already zeroed
        // -- it is the hole, either the slot cleared above or the one relocated out of on the
        // previous turn -- and `relocate` leaves the SOURCE zeroed, so no slot is ever owned
        // twice and none is left owning anything after its hash is cleared.
        prev->hash = slot->hash;
        relocate(&prev->key, &slot->key);
        relocate(&prev->value, &slot->value);
        slot->hash = 0;
        idx = next;
        next = (next + 1) & (cap - 1);
    }
    return true;
}

template <class K, class V>
size_t clear(umap<K, V>& m) {
    size_t old_count = m.count;
    size_t cap = len(m.buckets);
    size_t i = 0;
    while (i < cap) {
        // Same contract as `remove`: destroy and ZERO an occupied slot rather than only
        // marking it empty. Clearing the hash alone left every value live behind a
        // `hash == 0` marker, so a copy of a cleared map shared its buffers and a re-insert
        // relocated over them. Destruction happened to look correct only because the Array
        // destructor walks every slot regardless of hash.
        if ((m.buckets.ptr + i)->hash != 0) {
            destroy_and_clear_range(&(m.buckets.ptr + i)->key, 1);
            destroy_and_clear_range(&(m.buckets.ptr + i)->value, 1);
            (m.buckets.ptr + i)->hash = 0;
        }
        ++i;
    }
    m.count = 0;
    return old_count;
}

template <class K, class V>
size_t reserve(umap<K, V>& m, size_t new_cap) {
    if (new_cap <= len(m.buckets)) { return len(m.buckets); }
    // Round up to a power of 2.
    size_t cap = _UM_MIN_CAP;
    while (cap < new_cap) { cap *= 2; }
    _um_rehash(m, cap);
    return len(m.buckets);
}

template <class K, class V>
Array<K> keys(const umap<K, V>& m) {
    Array<K> result;
    reserve(result, m.count);
    size_t cap = len(m.buckets);
    size_t i = 0;
    while (i < cap) {
        if ((m.buckets.ptr + i)->hash != 0) { push(result, (m.buckets.ptr + i)->key); }
        ++i;
    }
    return result;
}

template <class K, class V>
Array<V> values(const umap<K, V>& m) {
    Array<V> result;
    reserve(result, m.count);
    size_t cap = len(m.buckets);
    size_t i = 0;
    while (i < cap) {
        if ((m.buckets.ptr + i)->hash != 0) { push(result, (m.buckets.ptr + i)->value); }
        ++i;
    }
    return result;
}

template <class K, class V>
V* umap<K, V>::operator[](const K& key) {
    size_t cap = len(buckets);
    if (cap == 0 || count * _UM_LF_DEN >= cap * _UM_LF_NUM) {
        _um_grow(*this);
    }
    size_t idx = _um_find(*this, key);
    if ((buckets.ptr + idx)->hash == 0) {
        size_t h = hash_nonzero(hash(key));
        V val{};
        // An explicit copy, unlike `set` which relocates out of its own parameter: the map
        // must own a key, and `key` is still needed for the re-find below.
        K owned = key;
        _um_insert_entry(*this, h, &owned, &val);
        // Re-find after insert: Robin Hood may have displaced entries.
        idx = _um_find(*this, key);
    }
    return &(buckets.ptr + idx)->value;
}

// --- iteration --------------------------------------------------------------
template <class K, class V>
struct UMapIter {
    UMapBucket<K, V>* cur;
    UMapBucket<K, V>* sentinel;
};

template <class K, class V>
bool operator==(const UMapIter<K, V>& a, const UMapIter<K, V>& b) {
    return a.cur == b.cur;
}

template <class K, class V>
bool operator!=(const UMapIter<K, V>& a, const UMapIter<K, V>& b) {
    return a.cur != b.cur;
}

template <class K, class V>
UMapIter<K, V> begin(umap<K, V>& m) {
    UMapBucket<K, V>* p = begin(m.buckets);
    UMapBucket<K, V>* e = end(m.buckets);
    while (p != e && p->hash == 0) { ++p; }
    return UMapIter<K, V>{p, e};
}

template <class K, class V>
UMapIter<K, V> end(umap<K, V>& m) {
    UMapBucket<K, V>* e = end(m.buckets);
    return UMapIter<K, V>{e, e};
}

template <class K, class V>
void advance(UMapIter<K, V>* it) {
    ++it->cur;
    while (it->cur != it->sentinel && it->cur->hash == 0) { ++it->cur; }
}

template <class K, class V>
K key(const UMapIter<K, V>& it) { return it.cur->key; }

template <class K, class V>
V* value(const UMapIter<K, V>& it) { return &it.cur->value; }

}  // namespace pstd

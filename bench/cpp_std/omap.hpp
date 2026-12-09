// omap.hpp -- a C++ port of scripts/modules/omap.phorm, for compile-time and codegen
// comparison. B-TREE ordered MAP of order 10: the same tree oset uses, with a parallel value
// array in every node, so each key movement carries its value.
//
// Port of the PHORM SOURCE SHAPE, not an idiomatic-C++ rewrite: raw nodes from malloc, free
// functions, the same search/split/borrow/merge/delete algorithms and the same order. An
// idiomatic version would be a red-black `std::map`, which shares no code path with this.
//
// WHAT IT ADDS NEXT TO oset: keys AND values moving together through every structural
// operation, which roughly doubles the work each split, borrow and merge does and makes the
// node itself much larger -- 9 keys plus 9 values plus 10 child pointers. That is the axis
// worth measuring here: a bigger node means fewer levels but more bytes touched per level.
// It also carries `lower_bound` / `upper_bound`, which oset has no counterpart for and which
// are the operations an ordered map exists for.
//
// NODES ARE RAW, exactly as in oset.hpp and the Phorm source: malloc + memset(0), never new,
// and free rather than delete. THE TREE IS btree.hpp's, shared with oset.hpp; this header
// supplies only what a node of key/value pairs does with its slots, and btree.hpp's retire
// rule applies to BOTH arrays.
//
// The `{k:v}` map-literal converting constructor is NOT ported: it takes a buffer of Pair and
// exists to receive the sigil's output, and the sigil has no C++ equivalent (divergence 12).

#pragma once

#include "array.hpp"     // Array, for keys()/values(), plus the allocation conventions
#include "btree.hpp"     // the tree and its walk, shared with oset
#include "memory.hpp"    // destroy_range / destroy_and_clear_range

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace pstd {

template <class K, class V>
struct OMapNode {
    size_t num_keys;
    size_t is_leaf;
    K keys[_BT_MAX_KEYS];
    V values[_BT_MAX_KEYS];
    OMapNode<K, V>* children[_BT_ORDER];
};

template <class K, class V>
struct omap {
    OMapNode<K, V>* root;
    size_t count;

    omap();
    omap(const omap& src);
    omap(omap&& src) noexcept : root(src.root), count(src.count) {
        src.root = nullptr;
        src.count = 0;
    }
    // DIVERGENCE 4 again: operator[] must be a non-static member in C++.
    V* operator[](const K& key);
    ~omap();
};

// `node` / `pos` are THE CURRENT POSITION held denormalised in front of the stack, mirroring
// `omap.phorm` field for field; the walk and its invariant are in btree.hpp.
template <class K, class V>
struct OMapIter {
    OMapNode<K, V>* node;
    size_t pos;
    OMapNode<K, V>* stack[20];
    size_t indices[20];
    size_t depth;
};

// --- internal helpers -------------------------------------------------------

// The node's slots, for btree.hpp's shared tree code (its header lists the contract): a slot
// is a key and its value, moving together.
template <class K, class V>
OMapNode<K, V>* _bt_new_node(const OMapNode<K, V>*) {
    size_t sz = sizeof(OMapNode<K, V>);
    OMapNode<K, V>* n = reinterpret_cast<OMapNode<K, V>*>(std::malloc(sz));
    std::memset(n, 0, sz);
    return n;
}

template <class K, class V>
void _bt_move_slot(OMapNode<K, V>* dst, size_t di, const OMapNode<K, V>* src, size_t si) {
    dst->keys[di] = src->keys[si];
    dst->values[di] = src->values[si];
}

template <class K, class V>
void _bt_store(OMapNode<K, V>* node, size_t i, const K& key, const V& val) {
    node->keys[i] = key;
    node->values[i] = val;
}

template <class K, class V>
void _bt_update(OMapNode<K, V>* node, size_t i, const V& val) { node->values[i] = val; }

// Destroy and zero BOTH arrays: see btree.hpp's retire rule.
template <class K, class V>
void _bt_retire(OMapNode<K, V>* node, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
        if constexpr (!std::is_trivially_destructible_v<K>) { destroy_and_clear_range(&node->keys[i], 1); }
        if constexpr (!std::is_trivially_destructible_v<V>) { destroy_and_clear_range(&node->values[i], 1); }
    }
    if constexpr (std::is_trivially_destructible_v<K> && std::is_trivially_destructible_v<V>) {
        (void)node; (void)lo; (void)hi;
    }
}

template <class K, class V>
void _bt_release(OMapNode<K, V>* node, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
        if constexpr (!std::is_trivially_destructible_v<K>) { destroy_range(&node->keys[i], 1); }
        if constexpr (!std::is_trivially_destructible_v<V>) { destroy_range(&node->values[i], 1); }
    }
    if constexpr (std::is_trivially_destructible_v<K> && std::is_trivially_destructible_v<V>) {
        (void)node; (void)lo; (void)hi;
    }
}

// --- lifecycle --------------------------------------------------------------
template <class K, class V>
omap<K, V>::omap() : root(nullptr), count(0) {}

template <class K, class V>
omap<K, V>::omap(const omap& src) : root(_bt_clone_subtree(src.root)), count(src.count) {}

template <class K, class V>
omap<K, V>::~omap() { _bt_free_subtree(root); root = nullptr; }

// --- public API -------------------------------------------------------------

template <class K, class V>
size_t len(const omap<K, V>& m) { return m.count; }

template <class K, class V>
bool empty(const omap<K, V>& m) { return m.count == 0; }

template <class K, class V>
bool contains(const omap<K, V>& m, const K& key) {
    size_t pos = 0;
    return _bt_find(m.root, key, &pos) != nullptr;
}

template <class K, class V>
size_t set(omap<K, V>& m, const K& key, const V& val) {
    bool added = false;
    m.root = _bt_insert(m.root, key, val, &added);
    if (added) { m.count = m.count + 1; }
    return m.count;
}

// STL-like: if the key is absent, insert a default-constructed value and return a pointer to
// it. Walks AGAIN after inserting, because the insert may have split and moved things.
template <class K, class V>
V* get(omap<K, V>& m, const K& key) {
    size_t pos = 0;
    OMapNode<K, V>* node = _bt_find(m.root, key, &pos);
    if (node == nullptr) {
        V default_val{};
        set(m, key, default_val);
        node = _bt_find(m.root, key, &pos);
    }
    return &node->values[pos];
}

template <class K, class V>
bool try_get(const omap<K, V>& m, const K& key, V* out) {
    size_t pos = 0;
    OMapNode<K, V>* node = _bt_find(m.root, key, &pos);
    if (node == nullptr) { return false; }
    *out = node->values[pos];
    return true;
}

template <class K, class V>
bool remove(omap<K, V>& m, const K& key) {
    bool removed = false;
    m.root = _bt_remove(m.root, key, &removed);
    if (removed) { m.count = m.count - 1; }
    return removed;
}

template <class K, class V>
size_t clear(omap<K, V>& m) {
    size_t old_count = m.count;
    _bt_free_subtree(m.root);
    m.root = nullptr;
    m.count = 0;
    return old_count;
}

// --- iteration --------------------------------------------------------------

template <class K, class V>
bool operator==(const OMapIter<K, V>& a, const OMapIter<K, V>& b) { return _bt_iter_eq(a, b); }

template <class K, class V>
bool operator!=(const OMapIter<K, V>& a, const OMapIter<K, V>& b) { return !(a == b); }

template <class K, class V>
OMapIter<K, V> begin(omap<K, V>& m) {
    OMapIter<K, V> it{};
    _bt_begin(&it, m.root);
    return it;
}

template <class K, class V>
OMapIter<K, V> end(omap<K, V>&) {
    OMapIter<K, V> it{};
    _bt_end(&it);
    return it;
}

// SPLIT fast/slow in btree.hpp, as in the Phorm module; see oset.hpp's `advance`.
template <class K, class V>
void advance(OMapIter<K, V>* it) { _bt_advance(it); }

template <class K, class V>
K key(const OMapIter<K, V>& it) { return it.node->keys[it.pos]; }

template <class K, class V>
V* value(const OMapIter<K, V>& it) { return &it.node->values[it.pos]; }

template <class K, class V>
Array<K> keys(omap<K, V>& m) {
    Array<K> result;
    reserve(result, m.count);
    for (auto it = begin(m); it != end(m); advance(&it)) { push(result, key(it)); }
    return result;
}

template <class K, class V>
Array<V> values(omap<K, V>& m) {
    Array<V> result;
    reserve(result, m.count);
    for (auto it = begin(m); it != end(m); advance(&it)) { push(result, *value(it)); }
    return result;
}

template <class K, class V>
V* omap<K, V>::operator[](const K& k) { return get(*this, k); }

// --- ordered queries --------------------------------------------------------
//
// The operations an ordered map exists for, and the ones oset has no counterpart to.

// First entry with key >= `search`, or end() if none.
template <class K, class V>
OMapIter<K, V> lower_bound(omap<K, V>& m, const K& search) {
    OMapIter<K, V> it{};
    _bt_lower_bound(&it, m.root, search);
    return it;
}

// First entry with key > `search`, or end() if none.
template <class K, class V>
OMapIter<K, V> upper_bound(omap<K, V>& m, const K& search) {
    OMapIter<K, V> it = lower_bound(m, search);
    _bt_skip_equal(&it, search);
    return it;
}

}  // namespace pstd

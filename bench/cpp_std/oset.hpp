// oset.hpp -- a C++ port of scripts/modules/oset.phorm, for compile-time and codegen
// comparison. B-TREE ordered set of order 10: nodes hold up to 9 keys and 10 children, split
// on overflow, and rebalance on delete by borrowing from a sibling or merging.
//
// Port of the PHORM SOURCE SHAPE, not an idiomatic-C++ rewrite: raw nodes from malloc, free
// functions, the same search/split/borrow/merge/delete algorithms and the same order. An
// idiomatic version would be a red-black `std::set`, which shares no code path with this.
//
// WHAT IT ADDS TO THE CORPUS: the first ORDERED container, and the first that is not a flat
// buffer or a hash table. Its hot path is a binary search inside a node followed by a pointer
// hop to a child, so it prices a fundamentally different access shape -- cache behaviour is
// node-local rather than one scaled load or one masked probe. It also has by far the most
// intricate mutation code in the corpus: deletion alone needs predecessor/successor descent,
// sibling borrowing, and node merging.
//
// NODES ARE RAW, exactly as in the Phorm source: `malloc` + `memset(0)`, never `new`, and
// `free` rather than `delete`. Keys therefore live in storage that was zeroed but never
// constructed, and every key movement is an ASSIGNMENT into that zeroed slot. That is the
// same contract `array.hpp` documents for its own blocks: a zeroed T must be a
// destruction-safe, assignable-over state, which holds for every type this corpus uses.
//
// THE TREE IS btree.hpp's, shared with omap.hpp, as the Phorm modules share btree.phorm; this
// header supplies only what a node of keys alone does with its slots. The retire rule that
// governs those slots -- why a slot `num_keys` stops covering is destroyed and zeroed first --
// is in btree.hpp.

#pragma once

#include "array.hpp"     // alloc_zeroed and the shared allocation conventions
#include "btree.hpp"     // the tree and its walk, shared with omap
#include "memory.hpp"    // destroy_range / destroy_and_clear_range

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace pstd {

template <class T>
struct OSetNode {
    size_t num_keys;
    size_t is_leaf;
    T keys[_BT_MAX_KEYS];
    OSetNode<T>* children[_BT_ORDER];
};

template <class T>
struct oset {
    OSetNode<T>* root;
    size_t count;

    oset();
    oset(const oset& src);
    oset(oset&& src) noexcept : root(src.root), count(src.count) {
        src.root = nullptr;
        src.count = 0;
    }
    ~oset();
};

// Depth 20 is the Phorm struct's fixed stack: an order-10 tree holding anything this corpus
// builds is nowhere near that deep, and a fixed buffer keeps the iterator copyable.
//
// `node` / `pos` are THE CURRENT POSITION held denormalised in front of the stack, mirroring
// `oset.phorm` field for field; the walk and its invariant are in btree.hpp.
//
// MIRRORED DELIBERATELY EVEN THOUGH gcc DOES NOT NEED IT. gcc inlines this header's `advance`
// whole, so the hot pair buys it little -- but a twin that is faster for a STRUCTURAL reason
// rather than a codegen one gives real ratios with a wrong attribution (faithful twin
// KERNELS over divergent CONTAINERS). The pair only answers codegen
// questions while both sides say the same thing.
template <class T>
struct OSetIter {
    OSetNode<T>* node;
    size_t pos;
    OSetNode<T>* stack[20];
    size_t indices[20];
    size_t depth;
};

// --- internal helpers -------------------------------------------------------

// The node's slots, for btree.hpp's shared tree code (its header lists the contract). An oset
// entry is its key alone: `add` passes the key as its own value, and the value hooks ignore
// it.
template <class T>
OSetNode<T>* _bt_new_node(const OSetNode<T>*) {
    size_t sz = sizeof(OSetNode<T>);
    OSetNode<T>* n = reinterpret_cast<OSetNode<T>*>(std::malloc(sz));
    std::memset(n, 0, sz);
    return n;
}

template <class T>
void _bt_move_slot(OSetNode<T>* dst, size_t di, const OSetNode<T>* src, size_t si) {
    dst->keys[di] = src->keys[si];
}

template <class T>
void _bt_store(OSetNode<T>* node, size_t i, const T& key, const T&) { node->keys[i] = key; }

template <class T>
void _bt_update(OSetNode<T>*, size_t, const T&) {}

// Destroy and zero: see btree.hpp's retire rule.
template <class T>
void _bt_retire(OSetNode<T>* node, size_t lo, size_t hi) {
    if constexpr (!std::is_trivially_destructible_v<T>) {
        for (size_t i = lo; i < hi; ++i) { destroy_and_clear_range(&node->keys[i], 1); }
    } else {
        (void)node; (void)lo; (void)hi;
    }
}

template <class T>
void _bt_release(OSetNode<T>* node, size_t lo, size_t hi) {
    if constexpr (!std::is_trivially_destructible_v<T>) {
        for (size_t i = lo; i < hi; ++i) { destroy_range(&node->keys[i], 1); }
    } else {
        (void)node; (void)lo; (void)hi;
    }
}

// --- lifecycle --------------------------------------------------------------
//
// No ORDERED assert: C++ has no trait registry, so a T without `<` / `==` fails inside
// `_bt_search` rather than at the declaration. Same shape as umap's HASHABLE (divergence 13).
template <class T>
oset<T>::oset() : root(nullptr), count(0) {}

template <class T>
oset<T>::oset(const oset& src) : root(_bt_clone_subtree(src.root)), count(src.count) {}

template <class T>
oset<T>::~oset() { _bt_free_subtree(root); root = nullptr; }

// --- public API -------------------------------------------------------------

template <class T>
size_t len(const oset<T>& s) { return s.count; }

template <class T>
bool empty(const oset<T>& s) { return s.count == 0; }

template <class T>
bool contains(const oset<T>& s, const T& key) {
    size_t pos = 0;
    return _bt_find(s.root, key, &pos) != nullptr;
}

template <class T>
bool add(oset<T>& s, const T& key) {
    bool added = false;
    s.root = _bt_insert(s.root, key, key, &added);
    if (added) { s.count = s.count + 1; }
    return added;
}

template <class T>
bool remove(oset<T>& s, const T& key) {
    bool removed = false;
    s.root = _bt_remove(s.root, key, &removed);
    if (removed) { s.count = s.count - 1; }
    return removed;
}

template <class T>
size_t clear(oset<T>& s) {
    size_t old_count = s.count;
    _bt_free_subtree(s.root);
    s.root = nullptr;
    s.count = 0;
    return old_count;
}

// --- iteration --------------------------------------------------------------

template <class T>
bool operator==(const OSetIter<T>& a, const OSetIter<T>& b) { return _bt_iter_eq(a, b); }

template <class T>
bool operator!=(const OSetIter<T>& a, const OSetIter<T>& b) { return !(a == b); }

template <class T>
OSetIter<T> begin(oset<T>& s) {
    OSetIter<T> it{};
    _bt_begin(&it, s.root);
    return it;
}

template <class T>
OSetIter<T> end(oset<T>&) {
    OSetIter<T> it{};
    _bt_end(&it);
    return it;
}

// SPLIT fast/slow, in btree.hpp as in the Phorm module: holding the split on BOTH sides
// is what keeps the pair honest -- gcc inlines the slow half anyway, and that difference
// being invisible here is precisely what a reader must be able to attribute to the COMPILER
// rather than to the source.
template <class T>
void advance(OSetIter<T>* it) { _bt_advance(it); }

// Reads the hot pair: two plain loads, where indexing the stack by a runtime depth cost three.
template <class T>
T elem(const OSetIter<T>& it) {
    return it.node->keys[it.pos];
}

}  // namespace pstd

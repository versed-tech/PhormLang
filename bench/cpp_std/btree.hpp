// btree.hpp -- a C++ port of scripts/modules/btree.phorm: the B-tree of order 10 behind
// oset.hpp and omap.hpp, written ONCE -- search, lookup, insertion with its splits, deletion
// with its borrows and merges, clone and teardown, and the in-order walk. The Phorm module
// carries the reasoning and the measurements; this mirrors it statement for statement,
// because a cross-language row is only a row while the two implementations match.
//
// A node has `num_keys`, `is_leaf`, `keys[_BT_MAX_KEYS]` and `children[_BT_ORDER]`. What a
// slot holds beyond its key is the container's business: each container defines, on its own
// node type in this namespace (found by argument-dependent lookup),
//
//     _bt_new_node(like)               a zeroed node of the same type (like may be nullptr)
//     _bt_move_slot(dst, di, src, si)  copy slot `si` of `src` over slot `di` of `dst`
//     _bt_store(node, i, key, val)     write a new entry into slot `i`
//     _bt_update(node, i, val)         the key is already present: replace its value
//     _bt_retire(node, lo, hi)         destroy and zero slots [lo, hi)
//     _bt_release(node, lo, hi)        destroy slots [lo, hi) of a node about to be freed
//
// The iterator has the hot pair `node` / `pos`, then the ancestor `stack`, `indices` and
// `depth`. THE INVARIANT, with ONE writer (`_bt_iter_sync`): while `depth > 0`,
// `node == stack[depth-1]`; `pos` equals `indices[depth-1]` EXCEPT between a fast-path step
// and the next slow call, because the fast path bumps `pos` alone and `_bt_advance_slow`
// reconciles on entry. `node == nullptr` is end().
#pragma once

#include <cstddef>
#include <cstdlib>

namespace pstd {

inline constexpr size_t _BT_ORDER = 10;
inline constexpr size_t _BT_MAX_KEYS = 9;
inline constexpr size_t _BT_MIN_KEYS = 4;

// --- search and lookup ------------------------------------------------------

// Binary search: index of the first key >= `key`.
template <class N, class K>
size_t _bt_search(const N* node, const K& key) {
    size_t lo = 0;
    size_t hi = node->num_keys;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (node->keys[mid] < key) { lo = mid + 1; } else { hi = mid; }
    }
    return lo;
}

// The node under `root` holding `key`, with the key's index there in `*pos`; nullptr when
// the tree has no such key.
template <class N, class K>
N* _bt_find(N* root, const K& key, size_t* pos) {
    N* node = root;
    while (node != nullptr) {
        size_t p = _bt_search(node, key);
        if (p < node->num_keys && node->keys[p] == key) {
            *pos = p;
            return node;
        }
        if (node->is_leaf != 0) { break; }
        node = node->children[p];
    }
    return nullptr;
}

// --- insertion --------------------------------------------------------------

// Split the full child `ci` of `parent`: slot 4 is promoted into `parent`, [5, 9) go to a new
// sibling, and `child` retires what it no longer covers.
template <class N>
void _bt_split_child(N* parent, size_t ci) {
    N* child = parent->children[ci];
    N* sibling = _bt_new_node(child);
    sibling->is_leaf = child->is_leaf;
    sibling->num_keys = _BT_MIN_KEYS;
    size_t i = 0;
    while (i < _BT_MIN_KEYS) {
        _bt_move_slot(sibling, i, child, i + 5);
        ++i;
    }
    if (child->is_leaf == 0) {
        i = 0;
        while (i <= _BT_MIN_KEYS) {
            sibling->children[i] = child->children[i + 5];
            ++i;
        }
    }
    child->num_keys = _BT_MIN_KEYS;
    size_t j = parent->num_keys;
    while (j > ci) {
        parent->children[j + 1] = parent->children[j];
        --j;
    }
    parent->children[ci + 1] = sibling;
    j = parent->num_keys;
    while (j > ci) {
        _bt_move_slot(parent, j, parent, j - 1);
        --j;
    }
    _bt_move_slot(parent, ci, child, _BT_MIN_KEYS);
    parent->num_keys = parent->num_keys + 1;
    _bt_retire(child, _BT_MIN_KEYS, _BT_MAX_KEYS);
}

// Insert into a node known not to be full. True when the key was new; a present key has its
// value replaced instead.
template <class N, class K, class X>
bool _bt_insert_nonfull(N* node, const K& key, const X& val) {
    size_t pos = _bt_search(node, key);
    if (pos < node->num_keys && node->keys[pos] == key) {
        _bt_update(node, pos, val);
        return false;
    }
    if (node->is_leaf != 0) {
        size_t i = node->num_keys;
        while (i > pos) {
            _bt_move_slot(node, i, node, i - 1);
            --i;
        }
        _bt_store(node, pos, key, val);
        node->num_keys = node->num_keys + 1;
        return true;
    }
    N* child = node->children[pos];
    if (child->num_keys == _BT_MAX_KEYS) {
        _bt_split_child(node, pos);
        if (node->keys[pos] == key) {
            _bt_update(node, pos, val);
            return false;
        }
        // `<` rather than the Phorm source's `>` is the same test for any strict weak
        // ordering, and keeps the key contract to `<` and `==`.
        if (node->keys[pos] < key) { ++pos; }
        child = node->children[pos];
    }
    return _bt_insert_nonfull(child, key, val);
}

// `add` / `set`: insert under `root`, which grows a level when it is full; returns the root,
// with `*added` true when the key was new.
template <class N, class K, class X>
N* _bt_insert(N* root, const K& key, const X& val, bool* added) {
    if (root == nullptr) {
        N* fresh = _bt_new_node(root);
        fresh->is_leaf = 1;
        _bt_store(fresh, 0, key, val);
        fresh->num_keys = 1;
        *added = true;
        return fresh;
    }
    N* top = root;
    if (root->num_keys == _BT_MAX_KEYS) {
        top = _bt_new_node(root);
        top->is_leaf = 0;
        top->children[0] = root;
        _bt_split_child(top, 0);
    }
    *added = _bt_insert_nonfull(top, key, val);
    return top;
}

// --- deletion ---------------------------------------------------------------

template <class N>
void _bt_borrow_prev(N* parent, size_t idx) {
    N* child = parent->children[idx];
    N* left = parent->children[idx - 1];
    size_t i = child->num_keys;
    while (i > 0) {
        _bt_move_slot(child, i, child, i - 1);
        --i;
    }
    if (child->is_leaf == 0) {
        i = child->num_keys + 1;
        while (i > 0) {
            child->children[i] = child->children[i - 1];
            --i;
        }
    }
    _bt_move_slot(child, 0, parent, idx - 1);
    _bt_move_slot(parent, idx - 1, left, left->num_keys - 1);
    if (child->is_leaf == 0) { child->children[0] = left->children[left->num_keys]; }
    child->num_keys = child->num_keys + 1;
    // `left` gave its last entry to the parent by COPY and still owns the original.
    _bt_retire(left, left->num_keys - 1, left->num_keys);
    left->num_keys = left->num_keys - 1;
}

template <class N>
void _bt_borrow_next(N* parent, size_t idx) {
    N* child = parent->children[idx];
    N* right = parent->children[idx + 1];
    _bt_move_slot(child, child->num_keys, parent, idx);
    _bt_move_slot(parent, idx, right, 0);
    size_t i = 0;
    while (i < right->num_keys - 1) {
        _bt_move_slot(right, i, right, i + 1);
        ++i;
    }
    if (child->is_leaf == 0) {
        child->children[child->num_keys + 1] = right->children[0];
        i = 0;
        while (i < right->num_keys) {
            right->children[i] = right->children[i + 1];
            ++i;
        }
    }
    child->num_keys = child->num_keys + 1;
    // The shift-left left a duplicate of the final entry in the slot the count now drops.
    _bt_retire(right, right->num_keys - 1, right->num_keys);
    right->num_keys = right->num_keys - 1;
}

template <class N>
void _bt_merge(N* parent, size_t idx) {
    N* left = parent->children[idx];
    N* right = parent->children[idx + 1];
    _bt_move_slot(left, left->num_keys, parent, idx);
    size_t i = 0;
    while (i < right->num_keys) {
        _bt_move_slot(left, left->num_keys + 1 + i, right, i);
        ++i;
    }
    if (left->is_leaf == 0) {
        i = 0;
        while (i <= right->num_keys) {
            left->children[left->num_keys + 1 + i] = right->children[i];
            ++i;
        }
    }
    left->num_keys = left->num_keys + 1 + right->num_keys;
    i = idx;
    while (i < parent->num_keys - 1) {
        _bt_move_slot(parent, i, parent, i + 1);
        parent->children[i + 1] = parent->children[i + 2];
        ++i;
    }
    // The parent's last slot is stranded past `num_keys`, and `right` still owns every entry
    // that was COPIED into `left`. NOT _bt_free_subtree, which would also recurse into children
    // now owned by `left`.
    _bt_retire(parent, parent->num_keys - 1, parent->num_keys);
    parent->num_keys = parent->num_keys - 1;
    _bt_release(right, 0, right->num_keys);
    std::free(right);
}

template <class N>
void _bt_fill_child(N* parent, size_t idx) {
    if (idx > 0) {
        N* left = parent->children[idx - 1];
        if (left->num_keys > _BT_MIN_KEYS) { _bt_borrow_prev(parent, idx); return; }
    }
    if (idx < parent->num_keys) {
        N* right = parent->children[idx + 1];
        if (right->num_keys > _BT_MIN_KEYS) { _bt_borrow_next(parent, idx); return; }
    }
    if (idx < parent->num_keys) { _bt_merge(parent, idx); }
    else { _bt_merge(parent, idx - 1); }
}

template <class N, class K>
bool _bt_delete_from(N* node, const K& key) {
    size_t pos = _bt_search(node, key);
    if (pos < node->num_keys && node->keys[pos] == key) {
        if (node->is_leaf != 0) {
            size_t i = pos;
            while (i < node->num_keys - 1) {
                _bt_move_slot(node, i, node, i + 1);
                ++i;
            }
            // The shift destroys the removed entry by assigning over it, but strands a
            // duplicate in the last slot -- and strands the entry itself when it WAS the
            // last, because then the loop never runs.
            _bt_retire(node, node->num_keys - 1, node->num_keys);
            node->num_keys = node->num_keys - 1;
            return true;
        }
        N* left_child = node->children[pos];
        N* right_child = node->children[pos + 1];
        if (left_child->num_keys > _BT_MIN_KEYS) {
            N* cur = left_child;
            while (cur->is_leaf == 0) { cur = cur->children[cur->num_keys]; }
            K pred_key = cur->keys[cur->num_keys - 1];
            _bt_move_slot(node, pos, cur, cur->num_keys - 1);
            return _bt_delete_from(left_child, pred_key);
        }
        if (right_child->num_keys > _BT_MIN_KEYS) {
            N* cur = right_child;
            while (cur->is_leaf == 0) { cur = cur->children[0]; }
            K succ_key = cur->keys[0];
            _bt_move_slot(node, pos, cur, 0);
            return _bt_delete_from(right_child, succ_key);
        }
        _bt_merge(node, pos);
        return _bt_delete_from(left_child, key);
    }
    if (node->is_leaf != 0) { return false; }
    N* child = node->children[pos];
    if (child->num_keys <= _BT_MIN_KEYS) {
        _bt_fill_child(node, pos);
        if (pos > node->num_keys) { pos = node->num_keys; }
        child = node->children[pos];
    }
    return _bt_delete_from(child, key);
}

// `remove`: delete `key` under `root`, which loses a level when it empties; returns the root,
// with `*removed` true when the key was found.
template <class N, class K>
N* _bt_remove(N* root, const K& key, bool* removed) {
    *removed = false;
    if (root == nullptr) { return root; }
    if (!_bt_delete_from(root, key)) { return root; }
    *removed = true;
    if (root->num_keys != 0) { return root; }
    N* next = root->is_leaf != 0 ? nullptr : root->children[0];
    std::free(root);
    return next;
}

// --- clone and teardown -----------------------------------------------------

template <class N>
N* _bt_clone_subtree(N* node) {
    if (node == nullptr) { return nullptr; }
    N* copy = _bt_new_node(node);
    copy->is_leaf = node->is_leaf;
    copy->num_keys = node->num_keys;
    size_t i = 0;
    while (i < node->num_keys) {
        _bt_move_slot(copy, i, node, i);
        ++i;
    }
    if (node->is_leaf == 0) {
        i = 0;
        while (i <= node->num_keys) {
            copy->children[i] = _bt_clone_subtree(node->children[i]);
            ++i;
        }
    }
    return copy;
}

template <class N>
void _bt_free_subtree(N* node) {
    if (node == nullptr) { return; }
    if (node->is_leaf == 0) {
        for (size_t i = 0; i <= node->num_keys; ++i) { _bt_free_subtree(node->children[i]); }
    }
    _bt_release(node, 0, node->num_keys);
    std::free(node);
}

// --- the in-order walk ------------------------------------------------------

// Two scalar compares over the hot pair -- a position IS (node, index in node), which is also
// how abseil's btree_iterator compares.
template <class I>
bool _bt_iter_eq(const I& a, const I& b) {
    return a.node == b.node && a.pos == b.pos;
}

template <class I>
void _bt_iter_sync(I* it) {
    if (it->depth == 0) {
        it->node = nullptr;
        it->pos = 0;
        return;
    }
    size_t d = it->depth - 1;
    it->node = it->stack[d];
    it->pos = it->indices[d];
}

// The descent is written in place rather than called: with it behind a helper, clang 22
// (-O2) lays out every walk loop after an inlined `begin` with an extra taken jump per step
// and the oset walk row measures ~35% slower, for identical code.
template <class I, class N>
void _bt_begin(I* it, N* root) {
    it->depth = 0;
    if (root == nullptr) {
        _bt_iter_sync(it);
        return;
    }
    N* node = root;
    while (true) {
        it->stack[it->depth] = node;
        it->indices[it->depth] = 0;
        it->depth = it->depth + 1;
        if (node->is_leaf != 0) { break; }
        node = node->children[0];
    }
    _bt_iter_sync(it);
}

template <class I>
void _bt_end(I* it) {
    it->depth = 0;
    it->node = nullptr;
    it->pos = 0;
}

// RECONCILE, WALK, RE-ESTABLISH, in ONE function; the Phorm module records why it is not a
// wrapper around an untouched walk.
template <class I>
void _bt_advance_slow(I* it) {
    size_t d = it->depth - 1;
    it->indices[d] = it->pos;
    auto* node = it->stack[d];
    size_t idx = it->pos;
    if (node->is_leaf == 0) {
        it->indices[d] = idx + 1;
        auto* child = node->children[idx + 1];
        while (true) {
            it->stack[it->depth] = child;
            it->indices[it->depth] = 0;
            it->depth = it->depth + 1;
            if (child->is_leaf != 0) { break; }
            child = child->children[0];
        }
        it->node = child;
        it->pos = 0;
        return;
    }
    ++idx;
    if (idx < node->num_keys) {
        it->indices[d] = idx;
        it->pos = idx;
        return;
    }
    it->depth = it->depth - 1;
    while (it->depth > 0) {
        d = it->depth - 1;
        node = it->stack[d];
        idx = it->indices[d];
        if (idx < node->num_keys) {
            it->node = node;
            it->pos = idx;
            return;
        }
        it->depth = it->depth - 1;
    }
    it->node = nullptr;
    it->pos = 0;
}

// SPLIT fast/slow, as abseil's `btree_iterator` is (`increment` two statements,
// `increment_slow` out of line). Reads the hot pair and writes `pos` alone, leaving
// `indices[depth-1]` stale for `_bt_advance_slow` to reconcile.
template <class I>
void _bt_advance(I* it) {
    auto* node = it->node;
    size_t idx = it->pos + 1;
    if (node->is_leaf != 0 && idx < node->num_keys) {
        it->pos = idx;
    } else {
        _bt_advance_slow(it);
    }
}

// `lower_bound`'s body: the first position whose key is >= `search`, or end().
template <class I, class N, class K>
void _bt_lower_bound(I* it, N* root, const K& search) {
    it->depth = 0;
    if (root == nullptr) {
        _bt_iter_sync(it);
        return;
    }
    N* node = root;
    while (true) {
        size_t pos = _bt_search(node, search);
        it->stack[it->depth] = node;
        it->indices[it->depth] = pos;
        it->depth = it->depth + 1;
        if (node->is_leaf != 0) { break; }
        if (pos < node->num_keys && node->keys[pos] == search) { break; }
        node = node->children[pos];
    }
    size_t d = it->depth - 1;
    if (it->indices[d] >= it->stack[d]->num_keys && it->stack[d]->is_leaf != 0) {
        it->depth = it->depth - 1;
        while (it->depth > 0 && it->indices[it->depth - 1] >= it->stack[it->depth - 1]->num_keys) {
            it->depth = it->depth - 1;
        }
    }
    _bt_iter_sync(it);
}

// `upper_bound`'s step after `lower_bound`: past an exact match.
template <class I, class K>
void _bt_skip_equal(I* it, const K& search) {
    if (it->node == nullptr) { return; }
    if (it->pos < it->node->num_keys && it->node->keys[it->pos] == search) { _bt_advance(it); }
}

}  // namespace pstd

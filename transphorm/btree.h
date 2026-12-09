#pragma once

#include <transphorm/map_subscript.h>

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <functional>
#include <utility>
#include <stdexcept>
#include <new>

namespace phorm {

/**
 * Templated BTree (B-Tree order 10)
 *
 * Template Parameters:
 *   K - Key type (must support operator<)
 *   V - Value type
 *   Compare - Comparison functor (default: std::less<K>)
 *
 * Features:
 *   - Order 10: up to 9 keys and 10 children per node
 *   - Single-descent insert (no redundant lookups)
 *   - Standard B-Tree delete with borrow/merge rebalancing
 *   - In-order iteration with inline stacks (no heap allocation)
 *   - lower_bound / upper_bound range queries
 *   - Exception-safe operations
 *
 * Performance:
 *   - O(log n) insert, lookup, erase
 *   - Cache-friendly: 9 keys per node, stored inline
 */
template<
    typename K,
    typename V,
    typename Compare = std::less<K>
>
class BTree {
public:
    static constexpr size_t ORDER = 10;
    static constexpr size_t MAX_KEYS = ORDER - 1;   // 9
    static constexpr size_t MIN_KEYS = ORDER / 2 - 1; // 4
    static constexpr size_t MAX_DEPTH = 32;

    struct Node {
        uint8_t numKeys = 0;
        bool isLeaf = true;
        K keys[MAX_KEYS];
        V values[MAX_KEYS];
        Node* children[ORDER] = {};

        Node() = default;
    };

    struct Iterator {
        const BTree* tree = nullptr;
        int depth = 0;
        Node* nodeStack[MAX_DEPTH] = {};
        int indexStack[MAX_DEPTH] = {};

        bool valid() const { return depth > 0; }

        const K& key() const {
            Node* node = nodeStack[depth - 1];
            return node->keys[indexStack[depth - 1]];
        }

        V& value() const {
            Node* node = nodeStack[depth - 1];
            return node->values[indexStack[depth - 1]];
        }

        void next() {
            if (!valid()) return;

            Node* node = nodeStack[depth - 1];
            int idx = indexStack[depth - 1];

            if (node->isLeaf) {
                idx++;
                if (idx < static_cast<int>(node->numKeys)) {
                    indexStack[depth - 1] = idx;
                    return;
                }
                // Pop up until we find a node with more keys
                while (depth > 0) {
                    depth--;
                    if (depth == 0) return;
                    node = nodeStack[depth - 1];
                    idx = indexStack[depth - 1];
                    if (idx < static_cast<int>(node->numKeys)) return;
                }
            } else {
                // Internal node: descend to leftmost of right child
                indexStack[depth - 1] = idx + 1;
                node = node->children[idx + 1];
                while (node) {
                    nodeStack[depth] = node;
                    indexStack[depth] = 0;
                    depth++;
                    if (node->isLeaf) break;
                    node = node->children[0];
                }
            }
        }

        bool operator==(const Iterator& other) const {
            if (!valid() && !other.valid()) return true;
            if (!valid() || !other.valid()) return false;
            return nodeStack[depth - 1] == other.nodeStack[other.depth - 1]
                && indexStack[depth - 1] == other.indexStack[other.depth - 1];
        }

        bool operator!=(const Iterator& other) const { return !(*this == other); }
    };

private:
    Node* root_;
    size_t size_;
    Compare comp_;

    // Binary search: returns index of first key >= searchKey
    size_t lowerBound(Node* node, const K& key) const {
        size_t lo = 0, hi = node->numKeys;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (comp_(node->keys[mid], key))
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    Node* allocNode(bool isLeaf) {
        Node* n = new Node();
        n->isLeaf = isLeaf;
        return n;
    }

    void freeNode(Node* node) {
        if (!node) return;
        if (!node->isLeaf) {
            for (size_t i = 0; i <= node->numKeys; ++i)
                freeNode(node->children[i]);
        }
        delete node;
    }

    void splitChild(Node* parent, size_t childIdx) {
        Node* full = parent->children[childIdx];
        Node* sibling = allocNode(full->isLeaf);
        sibling->numKeys = static_cast<uint8_t>(MIN_KEYS);

        // Copy right half to sibling
        for (size_t i = 0; i < MIN_KEYS; ++i) {
            sibling->keys[i] = std::move(full->keys[MIN_KEYS + 1 + i]);
            sibling->values[i] = std::move(full->values[MIN_KEYS + 1 + i]);
        }
        if (!full->isLeaf) {
            for (size_t i = 0; i <= MIN_KEYS; ++i)
                sibling->children[i] = full->children[MIN_KEYS + 1 + i];
        }

        // Shift parent keys/children right
        for (size_t i = parent->numKeys; i > childIdx; --i) {
            parent->keys[i] = std::move(parent->keys[i - 1]);
            parent->values[i] = std::move(parent->values[i - 1]);
            parent->children[i + 1] = parent->children[i];
        }

        // Promote median
        parent->keys[childIdx] = std::move(full->keys[MIN_KEYS]);
        parent->values[childIdx] = std::move(full->values[MIN_KEYS]);
        parent->children[childIdx + 1] = sibling;
        parent->numKeys++;
        full->numKeys = static_cast<uint8_t>(MIN_KEYS);
    }

    // Returns true if new key inserted, false if existing key updated. One body for the
    // copy and the move forms: each path forwards `key` / `value` at most once, last.
    template <typename KArg, typename VArg>
    bool insertNonFull(Node* node, KArg&& key, VArg&& value) {
        size_t idx = lowerBound(node, key);

        // Exact match — update
        if (idx < node->numKeys && !comp_(key, node->keys[idx]) && !comp_(node->keys[idx], key)) {
            node->values[idx] = std::forward<VArg>(value);
            return false;
        }

        if (node->isLeaf) {
            // Shift right and insert
            for (size_t i = node->numKeys; i > idx; --i) {
                node->keys[i] = std::move(node->keys[i - 1]);
                node->values[i] = std::move(node->values[i - 1]);
            }
            node->keys[idx] = std::forward<KArg>(key);
            node->values[idx] = std::forward<VArg>(value);
            node->numKeys++;
            return true;
        }

        // Internal: split full child if needed, then descend
        if (node->children[idx]->numKeys == MAX_KEYS) {
            splitChild(node, idx);
            if (!comp_(key, node->keys[idx]) && !comp_(node->keys[idx], key)) {
                node->values[idx] = std::forward<VArg>(value);
                return false;
            }
            if (comp_(node->keys[idx], key))
                idx++;
        }
        return insertNonFull(node->children[idx], std::forward<KArg>(key),
                             std::forward<VArg>(value));
    }

    // Insert or update from the root (KArg / VArg exactly as the public overloads pass them).
    template <typename KArg, typename VArg>
    bool insertImpl(KArg&& key, VArg&& value) {
        if (!root_) {
            root_ = allocNode(true);
            root_->keys[0] = std::forward<KArg>(key);
            root_->values[0] = std::forward<VArg>(value);
            root_->numKeys = 1;
            size_ = 1;
            return true;
        }
        if (root_->numKeys == MAX_KEYS) {
            Node* newRoot = allocNode(false);
            newRoot->children[0] = root_;
            root_ = newRoot;
            splitChild(root_, 0);
        }
        bool inserted = insertNonFull(root_, std::forward<KArg>(key), std::forward<VArg>(value));
        if (inserted) size_++;
        return inserted;
    }

    // Get predecessor key/value (rightmost in left subtree)
    void getPredecessor(Node* node, size_t idx, K& keyOut, V& valueOut) {
        Node* cur = node->children[idx];
        while (!cur->isLeaf)
            cur = cur->children[cur->numKeys];
        keyOut = cur->keys[cur->numKeys - 1];
        valueOut = cur->values[cur->numKeys - 1];
    }

    // Get successor key/value (leftmost in right subtree)
    void getSuccessor(Node* node, size_t idx, K& keyOut, V& valueOut) {
        Node* cur = node->children[idx + 1];
        while (!cur->isLeaf)
            cur = cur->children[0];
        keyOut = cur->keys[0];
        valueOut = cur->values[0];
    }

    void deleteFromLeaf(Node* node, size_t idx) {
        for (size_t i = idx + 1; i < node->numKeys; ++i) {
            node->keys[i - 1] = std::move(node->keys[i]);
            node->values[i - 1] = std::move(node->values[i]);
        }
        node->numKeys--;
    }

    void deleteFromInternal(Node* node, size_t idx) {
        if (node->children[idx]->numKeys >= MIN_KEYS + 1) {
            K predKey; V predValue;
            getPredecessor(node, idx, predKey, predValue);
            node->keys[idx] = std::move(predKey);
            node->values[idx] = std::move(predValue);
            deleteFromNode(node->children[idx], node->keys[idx]);
        } else if (node->children[idx + 1]->numKeys >= MIN_KEYS + 1) {
            K succKey; V succValue;
            getSuccessor(node, idx, succKey, succValue);
            node->keys[idx] = std::move(succKey);
            node->values[idx] = std::move(succValue);
            deleteFromNode(node->children[idx + 1], node->keys[idx]);
        } else {
            K keyToDelete = node->keys[idx];
            mergeChildren(node, idx);
            deleteFromNode(node->children[idx], keyToDelete);
        }
    }

    void borrowFromPrev(Node* parent, size_t idx) {
        Node* child = parent->children[idx];
        Node* sibling = parent->children[idx - 1];

        // Shift child keys/children right
        for (int i = static_cast<int>(child->numKeys) - 1; i >= 0; --i) {
            child->keys[i + 1] = std::move(child->keys[i]);
            child->values[i + 1] = std::move(child->values[i]);
        }
        if (!child->isLeaf) {
            for (int i = static_cast<int>(child->numKeys); i >= 0; --i)
                child->children[i + 1] = child->children[i];
            child->children[0] = sibling->children[sibling->numKeys];
        }

        child->keys[0] = std::move(parent->keys[idx - 1]);
        child->values[0] = std::move(parent->values[idx - 1]);
        parent->keys[idx - 1] = std::move(sibling->keys[sibling->numKeys - 1]);
        parent->values[idx - 1] = std::move(sibling->values[sibling->numKeys - 1]);

        child->numKeys++;
        sibling->numKeys--;
    }

    void borrowFromNext(Node* parent, size_t idx) {
        Node* child = parent->children[idx];
        Node* sibling = parent->children[idx + 1];

        child->keys[child->numKeys] = std::move(parent->keys[idx]);
        child->values[child->numKeys] = std::move(parent->values[idx]);
        if (!child->isLeaf)
            child->children[child->numKeys + 1] = sibling->children[0];

        parent->keys[idx] = std::move(sibling->keys[0]);
        parent->values[idx] = std::move(sibling->values[0]);

        for (size_t i = 1; i < sibling->numKeys; ++i) {
            sibling->keys[i - 1] = std::move(sibling->keys[i]);
            sibling->values[i - 1] = std::move(sibling->values[i]);
        }
        if (!sibling->isLeaf) {
            for (size_t i = 1; i <= sibling->numKeys; ++i)
                sibling->children[i - 1] = sibling->children[i];
        }

        child->numKeys++;
        sibling->numKeys--;
    }

    void mergeChildren(Node* parent, size_t idx) {
        Node* child = parent->children[idx];
        Node* sibling = parent->children[idx + 1];

        // Pull parent key down into child
        child->keys[child->numKeys] = std::move(parent->keys[idx]);
        child->values[child->numKeys] = std::move(parent->values[idx]);

        // Copy sibling keys/values into child
        for (size_t i = 0; i < sibling->numKeys; ++i) {
            child->keys[child->numKeys + 1 + i] = std::move(sibling->keys[i]);
            child->values[child->numKeys + 1 + i] = std::move(sibling->values[i]);
        }
        if (!child->isLeaf) {
            for (size_t i = 0; i <= sibling->numKeys; ++i)
                child->children[child->numKeys + 1 + i] = sibling->children[i];
        }

        child->numKeys += sibling->numKeys + 1;

        // Shift parent keys/children left
        for (size_t i = idx + 1; i < parent->numKeys; ++i) {
            parent->keys[i - 1] = std::move(parent->keys[i]);
            parent->values[i - 1] = std::move(parent->values[i]);
            parent->children[i] = parent->children[i + 1];
        }
        parent->numKeys--;

        delete sibling;
    }

    void fillChild(Node* parent, size_t idx) {
        if (idx > 0 && parent->children[idx - 1]->numKeys >= MIN_KEYS + 1)
            borrowFromPrev(parent, idx);
        else if (idx < parent->numKeys && parent->children[idx + 1]->numKeys >= MIN_KEYS + 1)
            borrowFromNext(parent, idx);
        else {
            if (idx < parent->numKeys)
                mergeChildren(parent, idx);
            else
                mergeChildren(parent, idx - 1);
        }
    }

    bool deleteFromNode(Node* node, const K& key) {
        size_t idx = lowerBound(node, key);
        bool keyInNode = (idx < node->numKeys)
            && !comp_(key, node->keys[idx]) && !comp_(node->keys[idx], key);

        if (node->isLeaf) {
            if (keyInNode) {
                deleteFromLeaf(node, idx);
                return true;
            }
            return false;
        }

        if (keyInNode) {
            deleteFromInternal(node, idx);
            return true;
        }

        // Descend to child
        if (node->children[idx]->numKeys == MIN_KEYS)
            fillChild(node, idx);

        if (idx > node->numKeys)
            return deleteFromNode(node->children[idx - 1], key);
        else
            return deleteFromNode(node->children[idx], key);
    }

    void copyTree(Node*& dest, const Node* src) {
        if (!src) { dest = nullptr; return; }
        dest = new Node();
        dest->numKeys = src->numKeys;
        dest->isLeaf = src->isLeaf;
        for (size_t i = 0; i < src->numKeys; ++i) {
            dest->keys[i] = src->keys[i];
            dest->values[i] = src->values[i];
        }
        if (!src->isLeaf) {
            for (size_t i = 0; i <= src->numKeys; ++i)
                copyTree(dest->children[i], src->children[i]);
        }
    }

public:
    BTree() : root_(nullptr), size_(0), comp_() {}

    explicit BTree(Compare comp) : root_(nullptr), size_(0), comp_(std::move(comp)) {}

    ~BTree() { freeNode(root_); }

    // Copy
    BTree(const BTree& other) : root_(nullptr), size_(other.size_), comp_(other.comp_) {
        copyTree(root_, other.root_);
    }

    BTree& operator=(const BTree& other) {
        if (this != &other) {
            BTree temp(other);
            swap(temp);
        }
        return *this;
    }

    // Move
    BTree(BTree&& other) noexcept
        : root_(other.root_), size_(other.size_), comp_(std::move(other.comp_))
    {
        other.root_ = nullptr;
        other.size_ = 0;
    }

    BTree& operator=(BTree&& other) noexcept {
        if (this != &other) {
            freeNode(root_);
            root_ = other.root_;
            size_ = other.size_;
            comp_ = std::move(other.comp_);
            other.root_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void swap(BTree& other) noexcept {
        std::swap(root_, other.root_);
        std::swap(size_, other.size_);
        std::swap(comp_, other.comp_);
    }

    // Insert or update. Returns true if new key was inserted.
    bool insert(const K& key, const V& value) { return insertImpl(key, value); }

    bool insert(K&& key, V&& value) {
        return insertImpl(std::move(key), std::move(value));
    }

    // Lookup — returns pointer to value, or nullptr if not found
    V* find(const K& key) {
        Node* node = root_;
        while (node) {
            size_t idx = lowerBound(node, key);
            if (idx < node->numKeys && !comp_(key, node->keys[idx]) && !comp_(node->keys[idx], key))
                return &node->values[idx];
            if (node->isLeaf) return nullptr;
            node = node->children[idx];
        }
        return nullptr;
    }

    const V* find(const K& key) const {
        return const_cast<BTree*>(this)->find(key);
    }

    bool contains(const K& key) const { return find(key) != nullptr; }

    // Erase — returns true if key was found and removed
    bool erase(const K& key) {
        if (!root_) return false;
        bool deleted = deleteFromNode(root_, key);
        if (deleted) {
            if (root_->numKeys == 0) {
                Node* oldRoot = root_;
                root_ = root_->isLeaf ? nullptr : root_->children[0];
                delete oldRoot;
            }
            size_--;
        }
        return deleted;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

    void clear() {
        freeNode(root_);
        root_ = nullptr;
        size_ = 0;
    }

    // Subscript operator — inserts default V if key not present
    V& operator[](const K& key) { return subscriptOrInsert(*this, key); }

    // In-order iteration
    Iterator begin() const {
        Iterator it;
        it.tree = this;
        if (!root_) return it;
        Node* node = root_;
        while (node) {
            it.nodeStack[it.depth] = node;
            it.indexStack[it.depth] = 0;
            it.depth++;
            if (node->isLeaf) break;
            node = node->children[0];
        }
        return it;
    }

    Iterator end() const {
        Iterator it;
        it.tree = this;
        return it;
    }

    // lower_bound: first element >= key
    Iterator lower_bound(const K& key) const {
        Iterator it;
        it.tree = this;
        if (!root_) return it;

        Node* node = root_;
        while (node) {
            size_t idx = lowerBound(node, key);
            it.nodeStack[it.depth] = node;
            it.indexStack[it.depth] = static_cast<int>(idx);
            it.depth++;

            if (node->isLeaf) break;
            node = node->children[idx];
        }

        // If we landed past the end of the leaf, walk up to next valid position
        if (it.depth > 0) {
            Node* leaf = it.nodeStack[it.depth - 1];
            int idx = it.indexStack[it.depth - 1];
            if (idx >= static_cast<int>(leaf->numKeys)) {
                while (it.depth > 0) {
                    it.depth--;
                    if (it.depth == 0) break;
                    node = it.nodeStack[it.depth - 1];
                    idx = it.indexStack[it.depth - 1];
                    if (idx < static_cast<int>(node->numKeys)) break;
                }
            }
        }
        return it;
    }

    // upper_bound: first element > key
    Iterator upper_bound(const K& key) const {
        Iterator it = lower_bound(key);
        if (it.valid()) {
            const K& k = it.key();
            if (!comp_(key, k) && !comp_(k, key))
                it.next();
        }
        return it;
    }
};

} // namespace phorm

#pragma once

#include <inphorm/vreg.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// A list per register, appended to in any order and read in the order appended: a function's
// readers or definitions of each value. The entries of every list are in ONE buffer, linked by
// position, because nearly all the lists hold one to three entries and a vector each would
// allocate once or twice per register. Indexed by register number, so for a function's
// registers in general, not for a few of many (VRegMap).
template <typename T>
struct VRegLists {
    static constexpr uint32_t kEnd = UINT32_MAX;
    struct Node { T value; uint32_t next; };
    struct List { uint32_t first = kEnd, last = kEnd; };

    std::vector<Node> nodes;
    std::vector<List> lists;   // by register number

    // By position in the buffer, so appending to ANOTHER register's list while walking this
    // one is safe; an entry's address is not.
    struct Iterator {
        const VRegLists* owner;
        uint32_t at;
        const T& operator*() const { return owner->nodes[at].value; }
        Iterator& operator++() { at = owner->nodes[at].next; return *this; }
        bool operator!=(const Iterator& o) const { return at != o.at; }
    };
    struct Range {
        Iterator b, e;
        Iterator begin() const { return b; }
        Iterator end() const { return e; }
    };

    List listOf(VReg v) const { return v.num() < lists.size() ? lists[v.num()] : List{}; }
    bool empty(VReg v) const { return listOf(v).first == kEnd; }
    Range of(VReg v) const { return { { this, listOf(v).first }, { this, kEnd } }; }
    // The entry appended last, null when there is none. Good until the next push.
    const T* last(VReg v) const {
        const List l = listOf(v);
        return l.last == kEnd ? nullptr : &nodes[l.last].value;
    }
    // The entry of a list of exactly one, null for any other. Good until the next push.
    const T* single(VReg v) const {
        const List l = listOf(v);
        return l.first == l.last ? last(v) : nullptr;
    }

    // Every list emptied, the storage kept.
    void clear() {
        nodes.clear();
        lists.clear();
    }

    void push(VReg v, T value) {
        const uint32_t n = v.num();
        // NO_REG and the sentinels, whose numbers are negative.
        if (n >= kVRegIdMask)
            throw std::logic_error("VRegLists: no list for v" + std::to_string(static_cast<int32_t>(n)));
        if (n >= lists.size()) lists.resize(static_cast<size_t>(n) + 1);
        const uint32_t at = static_cast<uint32_t>(nodes.size());
        nodes.push_back({ value, kEnd });
        List& l = lists[n];
        if (l.first == kEnd) l.first = at; else nodes[l.last].next = at;
        l.last = at;
    }
};

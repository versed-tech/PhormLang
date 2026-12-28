#pragma once

#include <inphorm/vreg.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// A pointer per register, null where a register has none: a map from most of a function's
// registers to a definition, a block, a note. Indexed by register number, so it costs its
// highest register, not its entries: for a few registers of many, VRegMap. Read as VRegMap is
// (find / end / count / at), so a map changes to a table by its type; it has no iteration, since
// its order would be the numbers' and not the insertions'.
template <typename T>
struct VRegTable {
    static_assert(std::is_pointer_v<T>, "a null entry is a register without one");

    std::vector<T> entries;   // by register number

    // What `find` returns: the entry's value, null at `end`.
    struct Found {
        T second;
        const Found* operator->() const { return this; }
        bool operator==(const Found& o) const { return second == o.second; }
    };

    VRegTable() = default;
    // The same registers and pointers, as another pointer type (to const).
    template <typename U>
    explicit VRegTable(const VRegTable<U>& o) : entries(o.entries.begin(), o.entries.end()) {}

    Found find(VReg v) const { return { v.num() < entries.size() ? entries[v.num()] : nullptr }; }
    Found end() const { return { nullptr }; }
    size_t count(VReg v) const { return find(v).second ? 1 : 0; }
    T at(VReg v) const {
        const T p = find(v).second;
        if (!p) throw std::out_of_range("VRegTable: no entry for v" + std::to_string(static_cast<int32_t>(v.num())));
        return p;
    }

    // Room for register numbers below `n`.
    void reserve(size_t n) { entries.reserve(n); }
    void set(VReg v, T p) {
        const uint32_t n = v.num();
        // NO_REG and the sentinels, whose numbers are negative.
        if (n >= kVRegIdMask)
            throw std::logic_error("VRegTable: no entry for v" + std::to_string(static_cast<int32_t>(n)));
        if (n >= entries.size()) entries.resize(static_cast<size_t>(n) + 1, nullptr);
        entries[n] = p;
    }
    void erase(VReg v) {
        if (v.num() < entries.size()) entries[v.num()] = nullptr;
    }
    void clear() { entries.clear(); }

    // The same entries, whatever length each table has grown to.
    bool operator==(const VRegTable& o) const {
        const std::vector<T>& a = entries.size() < o.entries.size() ? entries : o.entries;
        const std::vector<T>& b = entries.size() < o.entries.size() ? o.entries : entries;
        const auto rest = b.begin() + static_cast<std::ptrdiff_t>(a.size());
        return std::equal(a.begin(), a.end(), b.begin()) &&
               std::all_of(rest, b.end(), [](T p) { return p == nullptr; });
    }
};

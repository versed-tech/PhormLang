#pragma once

#include <inphorm/vreg.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// An entry per register: a map from most of a function's registers to a definition, a block, a
// note. A default-constructed T is a register with none, and T says so by converting to false: a
// null pointer does, a struct has an `explicit operator bool`. Indexed by register number, so it
// costs its highest register, not its entries: for a few registers of many, VRegMap. Read as
// VRegMap is (find / end / count / at), so a map changes to a table by its type; it has no
// iteration, since its order would be the numbers' and not the insertions'.
template <typename T>
struct VRegTable {
    std::vector<T> entries;   // by register number

    // What `find` returns: a copy of the entry, compared with `end` and read as `->second`.
    struct End {};
    struct Found {
        T second;
        const Found* operator->() const { return this; }
        bool operator==(End) const { return !second; }
    };

    VRegTable() = default;
    // The same registers and entries, as another type (a pointer to const).
    template <typename U>
    explicit VRegTable(const VRegTable<U>& o) : entries(o.entries.begin(), o.entries.end()) {}

    // The entry in place, null for a register with none. Good until the next `slot` or `set`.
    const T* get(VReg v) const {
        const size_t n = v.num();
        return n < entries.size() && entries[n] ? &entries[n] : nullptr;
    }
    Found find(VReg v) const { return { v.num() < entries.size() ? entries[v.num()] : T{} }; }
    End end() const { return {}; }
    size_t count(VReg v) const { return get(v) ? 1 : 0; }
    const T& at(VReg v) const {
        const T* p = get(v);
        if (!p) throw std::out_of_range("VRegTable: no entry for v" + std::to_string(static_cast<int32_t>(v.num())));
        return *p;
    }

    // Room for register numbers below `n`.
    void reserve(size_t n) { entries.reserve(n); }
    // The entry to write, default-constructed for a register with none.
    T& slot(VReg v) {
        const uint32_t n = v.num();
        // NO_REG and the sentinels, whose numbers are negative.
        if (n >= kVRegIdMask)
            throw std::logic_error("VRegTable: no entry for v" + std::to_string(static_cast<int32_t>(n)));
        if (n >= entries.size()) entries.resize(static_cast<size_t>(n) + 1);
        return entries[n];
    }
    void set(VReg v, T value) { slot(v) = value; }
    void erase(VReg v) {
        if (v.num() < entries.size()) entries[v.num()] = T{};
    }
    void clear() { entries.clear(); }

    // The same entries, whatever length each table has grown to.
    bool operator==(const VRegTable& o) const {
        const std::vector<T>& a = entries.size() < o.entries.size() ? entries : o.entries;
        const std::vector<T>& b = entries.size() < o.entries.size() ? o.entries : entries;
        const auto rest = b.begin() + static_cast<std::ptrdiff_t>(a.size());
        return std::equal(a.begin(), a.end(), b.begin()) &&
               std::all_of(rest, b.end(), [](const T& e) { return !e; });
    }
};

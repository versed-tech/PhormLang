#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// A list per group, the groups numbered from 0: a function's live registers by block, its
// definitions by register. Built once from every entry, by a counting sort, into ONE buffer
// with each group's entries side by side in the order given, so it allocates twice however
// many groups there are. For lists appended to while others are read, VRegLists.
template <typename T>
struct GroupedLists {
    struct Entry { uint32_t group; T value; };

    std::vector<uint32_t> start;   // a group's first entry, and one past the last group's end
    std::vector<T> values;

    size_t size() const { return start.empty() ? 0 : start.size() - 1; }

    // Empty for a group past the last.
    std::span<const T> operator[](size_t group) const {
        if (group >= size()) return {};
        return { values.data() + start[group], values.data() + start[group + 1] };
    }
    std::span<T> operator[](size_t group) {
        if (group >= size()) return {};
        return { values.data() + start[group], values.data() + start[group + 1] };
    }

    // `forEachEntry(add)` calls add(group, value) for every entry. It runs TWICE, to count and
    // then to place, and must give the same entries both times.
    template <typename ForEachEntry>
    void build(size_t groups, ForEachEntry forEachEntry) {
        const uint64_t total = count(groups, forEachEntry);
        if (total > UINT32_MAX)
            throw std::length_error("GroupedLists: " + std::to_string(total) + " entries");
        place(forEachEntry);
    }

    // build's two halves, for a caller that gives up when there are too many entries: how many
    // there are, then the lists. Between the two, and after giving up, nothing can be read.
    template <typename ForEachEntry>
    uint64_t count(size_t groups, ForEachEntry& forEachEntry) {
        // Counted two places ahead and placed through one place ahead, which advances each
        // start to its group's end: the next group's start, where it belongs.
        start.assign(groups + 2, 0);
        forEachEntry([&](size_t group, const T&) {
            if (group >= groups)
                throw std::logic_error("GroupedLists: group " + std::to_string(group) + " of " +
                                       std::to_string(groups));
            ++start[group + 2];
        });
        uint64_t total = 0;
        for (size_t i = 2; i < start.size(); ++i) {
            total += start[i];
            start[i] = static_cast<uint32_t>(total);
        }
        return total;
    }
    template <typename ForEachEntry>
    void place(ForEachEntry& forEachEntry) {
        values.resize(start.back());
        forEachEntry([&](size_t group, const T& value) { values[start[group + 1]++] = value; });
        start.pop_back();
    }

    void build(size_t groups, const std::vector<Entry>& entries) {
        build(groups, [&](auto&& add) {
            for (const Entry& e : entries) add(e.group, e.value);
        });
    }
};

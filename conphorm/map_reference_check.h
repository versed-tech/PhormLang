#pragma once

// Conformance checks of a map container (HashMap, BTree) against the std container it
// replaces. Both take the map and its reference by reference; `find` returns a pointer to
// the value, or nullptr.

#include <conphorm/catch.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

// `map` holds exactly `reference`'s entries.
template <typename Map, typename Ref>
void requireMapMatchesReference(Map& map, const Ref& reference) {
    REQUIRE(map.size() == reference.size());
    bool all_match = true;
    for (const auto& [key, value] : reference) {
        auto* map_value = map.find(key);
        if (!map_value || *map_value != value) all_match = false;
    }
    REQUIRE(all_match);
}

// `count` random inserts (key, then value, from `next`), then a new value for the first
// half of the reference's entries and an erase of its first quarter, applied to `map` and
// `reference` alike. They must agree after, and no erased key may remain.
template <typename Map, typename Ref, typename Next>
void requireMixedOpsMatchReference(Map& map, Ref& reference, size_t count, Next next) {
    for (size_t i = 0; i < count; ++i) {
        int64_t key = next();
        int64_t value = next();
        map.insert(key, value);
        reference[key] = value;
    }

    size_t updates = 0;
    for (auto& [key, value] : reference) {
        if (updates++ >= count / 2) break;
        int64_t new_value = next();
        map.insert(key, new_value);
        value = new_value;
    }

    std::vector<int64_t> keys_to_delete;
    size_t deletes = 0;
    for (const auto& [key, value] : reference) {
        if (deletes++ >= count / 4) break;
        keys_to_delete.push_back(key);
    }
    for (int64_t key : keys_to_delete) {
        map.erase(key);
        reference.erase(key);
    }

    requireMapMatchesReference(map, reference);

    bool all_deleted = true;
    for (int64_t key : keys_to_delete)
        if (map.find(key) != nullptr) all_deleted = false;
    REQUIRE(all_deleted);
}

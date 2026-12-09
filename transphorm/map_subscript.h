#pragma once

#include <type_traits>

// `m[key]` for a map whose find(key) gives a V* (nullptr when absent) and whose insert(key, V)
// adds: the value at `key`, a default-constructed one inserted first when there is none.
template <typename Map, typename K>
auto& subscriptOrInsert(Map& m, const K& key) {
    using V = std::remove_pointer_t<decltype(m.find(key))>;
    if (V* val = m.find(key)) return *val;
    m.insert(key, V());
    return *m.find(key);
}

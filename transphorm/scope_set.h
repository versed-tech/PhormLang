#pragma once

// The scope set macro hygiene gives every binding and reference (ast.h, "Macro hygiene"): the
// ids of the lexical scopes it was written in, sorted and unique. Empty is module level.
//
// IMMUTABLE and SHARED. Everything written directly in one scope has the same set, so the
// parser makes one per scope and each node holds a counted pointer to it: a node costs 8
// bytes and no allocation. Adding a scope makes another set (`with`). The count is atomic
// because a tree and its clones can be freed on different threads.

#include <cstddef>

struct ScopeSetRep;   // scope_set.cpp

struct ScopeSet {
    ScopeSet();
    ScopeSet(const ScopeSet& other);
    ScopeSet(ScopeSet&& other) noexcept;
    ScopeSet& operator=(const ScopeSet& other);
    ScopeSet& operator=(ScopeSet&& other) noexcept;
    ~ScopeSet();

    bool empty() const;
    size_t size() const;

    // This set and `id`: the same set when it already holds it.
    ScopeSet with(int id) const;

    // Whether every scope of this set is in `other`.
    bool isSubsetOf(const ScopeSet& other) const;

    bool operator==(const ScopeSet& other) const;

    const ScopeSetRep* rep;   // null: the empty set
};

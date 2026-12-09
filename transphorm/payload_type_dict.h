#pragma once

// The session's shared type table for spec payloads.
//
// Rather than re-serialize every type it references (and their closure) per payload, a spec
// payload names each type by an id in this dictionary -- payload bytes never leave the
// process -- whose entry is written once by the first payload that needs it and immutable
// after. The key is the type's identity in a registry, (name, module).
//
// An entry's type ids are dictionary ids and its string ids are ISymbol indices, so an entry
// is meaningful only in this process and only for this session: the store's lifetime.

#include <transphorm/ISymbol.h>
#include <transphorm/module_format.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

struct PayloadTypeDict {
    struct Entry {
        StoredTypeEntry def;                 // ids as above; def.entry.flags unused, see `flags`
        std::vector<uint32_t> blobTypeIds;   // custom type ids the length-expression blob names
        // The union of every builder's trait flags for this type. Flags are a registry's
        // derived state and grow during a compile (a registry that has instantiated a copy
        // constructor sets HAS_COPY_CTOR), so the first builder's snapshot can lack bits a
        // later payload's builder had; a missing bit is the dangerous direction (a memberwise
        // copy of a type that needs its constructor). Every reuse ORs its builder's flags in.
        std::atomic<uint64_t> flags{0};
        std::atomic<bool> complete{false};
    };

    // The id of the type (name, module), calling `fill` on its entry the first time. `fill`
    // runs the writer's getTypeId, so it may intern other types and may reach this one again
    // through a cycle (a struct holding a pointer to itself), which gets this id back while
    // the entry is still being filled. `filledHere` reports whether this call filled it.
    uint32_t intern(ISymbol name, ISymbol module, const std::function<void(Entry&)>& fill,
                    bool& filledHere);

    // A complete entry. Throws for an id never interned or never completed.
    const Entry& at(uint32_t id) const;
    // The entry if it is complete; null while a fill (on this thread, through a cycle) is still
    // writing it.
    const Entry* completed(uint32_t id) const;

    // OR a reusing builder's trait flags into the entry (Entry::flags).
    void mergeFlags(uint32_t id, uint64_t flags);

    // Moves on every clear, so a consumer's cache of resolved ids can tell it is stale.
    uint64_t generation() const { return generation_.load(std::memory_order_acquire); }

    // Session close: nothing is compiling, so nothing holds an entry.
    void clear();

    static PayloadTypeDict& session();

    ~PayloadTypeDict();

    static constexpr uint32_t kChunkBits = 10;
    static constexpr uint32_t kChunk = 1u << kChunkBits;
    static constexpr uint32_t kMaxChunks = 1u << 14;

    Entry& slot(uint32_t id) const;

    // Entries live in fixed chunks that never move, so `at` reads without a lock while
    // another thread appends.
    std::array<std::atomic<Entry*>, kMaxChunks> chunks_{};
    uint32_t count_ = 0;                                  // under indexMutex_
    std::unordered_map<uint64_t, uint32_t> index_;        // (name, module) -> id
    mutable std::shared_mutex indexMutex_;
    // Held for a whole fill, recursively, so a fill and the fills it triggers are one unit:
    // no other thread sees a half-filled entry as complete, and two threads never fill the
    // two ends of a cycle against each other.
    std::recursive_mutex fillMutex_;
    int fillDepth_ = 0;                                   // under fillMutex_
    std::atomic<uint64_t> generation_{1};
};

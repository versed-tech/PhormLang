#pragma once

// sharded_map.h — concurrent hash map that splits keys across N independent
// shards, each guarded by its own mutex. Turns one wide lock into N narrow
// locks; contention drops ~linearly with N under hash-uniform keys.
//
// Inspired by Java ConcurrentHashMap (pre-8 segment design), Rust DashMap,
// Go orcaman/concurrent-map, and Intel TBB's concurrent_hash_map. The key
// design choices are documented inline.
//
// Usage:
//   ShardedMap<int, std::string> m;
//   m.emplace(1, "hello");
//   m.visit(1, [](std::string& s){ s += "!"; });
//   m.forEach([](int k, const std::string& v){ /* ... */ });
//
// Defaults:
//   NShards = 64 — roughly 2–4× typical core count. Power-of-2, compile-time.
//
// Semantics:
//   - `emplace` / `erase` / `visit` / `size` are atomic per-key under the
//     shard lock.
//   - `forEach` locks one shard at a time — *no cross-shard snapshot.*
//     Concurrent inserts/erases on a shard not currently being walked may
//     or may not be visible; this matches Java CHM's "weakly consistent"
//     iteration semantics and avoids a global lock.
//   - Raw-pointer `find` deliberately not provided — the pointer would be
//     invalid as soon as the lock was released. Use `visit` instead;
//     the callback runs under the shard lock so the reference is stable.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <utility>

// ----------------------------------------------------------------------------
// Shard-index mixers — decouple the bits used for shard selection from the
// bits the inner std::unordered_map uses for bucket selection. Without a
// mix, for integer keys with std::hash (identity on libc++/MSVC) the low
// bits of the hash determine both the shard AND the inner bucket, so every
// key in a given shard lands in the same inner bucket and we get O(N)
// lookups. Choose the mixer at template-parameter time; the default is
// Murmur3's finalizer — 4 ops, proven quality, used by SwissTable / absl.
// ----------------------------------------------------------------------------

// Identity — no mixing. Keep for baselines / measuring how bad it is.
struct ShardMixerIdentity {
    static size_t mix(size_t h) { return h; }
};

// Murmur3 64-bit finalizer. Four ops: xor-shift-xor-multiply-xor-shift.
// Tends to produce the best avalanche on generic integer hashes.
struct ShardMixerMurmur3 {
    static size_t mix(size_t h) {
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return h;
    }
};

// Fibonacci hashing — multiplicative with the golden-ratio constant. One
// op. Works well when you use the HIGH bits of the product (the standard
// recipe), but since our callers mask with `& (NShards-1)` on the low
// bits, we also right-shift so the high-entropy bits come down. Very
// cheap; sometimes outperforms Murmur3 on integer keys.
struct ShardMixerFibonacci {
    static size_t mix(size_t h) {
        // 2^64 / phi — Knuth's magic number.
        return (h * 0x9E3779B97F4A7C15ULL) >> 32;
    }
};

// Fibonacci with an xor-shift pre-mix. The post-multiply shift of plain
// Fibonacci uses the high bits of the product — cheap and usually
// enough. But if the input hash has low entropy in certain bit positions
// (e.g. pointer keys where the low 3–4 bits are alignment zeros and the
// very high bits are mostly the same across allocations), the product's
// distribution inherits that skew. Doing `h ^= h >> 33` first propagates
// high bits into the low half before the multiply, giving the multiplier
// more-uniform input. Costs one extra op (shift + xor). Whether it beats
// plain post-shift Fibonacci depends on the key distribution — the bench
// measures both.
struct ShardMixerFibonacciShifted {
    static size_t mix(size_t h) {
        h ^= h >> 33;
        return h * 0x9E3779B97F4A7C15ULL;
    }
};

// FNV-1a 64-bit — byte-by-byte hash. Overkill for re-mixing an already-
// computed size_t hash (slower than Murmur3) but included for
// comparison; this is what you'd use if you were hashing raw bytes rather
// than mixing a seed.
struct ShardMixerFnv1a {
    static size_t mix(size_t h) {
        constexpr uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
        constexpr uint64_t FNV_PRIME  = 0x100000001b3ULL;
        uint64_t out = FNV_OFFSET;
        for (int i = 0; i < 8; ++i) {
            out ^= (h & 0xFF);
            out *= FNV_PRIME;
            h >>= 8;
        }
        return out;
    }
};

// Middle-bits shift — cheapest possible. Shifts out the low bits that
// the inner map will use for its own bucketing. Works iff the hash has
// reasonable entropy in the middle bits — true for pointer keys from
// most allocators (where the very-low bits are alignment zeros and the
// very-high bits are mostly the same across allocations), often
// marginal for small-integer keys. No guarantees.
struct ShardMixerMiddleShift {
    static size_t mix(size_t h) { return h >> 16; }
};

template <typename K, typename V,
          size_t NShards = 64,
          typename Hash = std::hash<K>,
          typename KeyEq = std::equal_to<K>,
          typename ShardMixer = ShardMixerMurmur3>
class ShardedMap {
    static_assert(NShards > 0 && (NShards & (NShards - 1)) == 0,
                  "NShards must be a power of 2");

    struct Shard {
        mutable std::mutex mtx;
        std::unordered_map<K, V, Hash, KeyEq> map;
    };

    // std::array so shards are contiguous and cache-line-friendly. Each
    // Shard has its own mutex + map; no false sharing in practice because
    // unordered_map's control blocks and mutex are ~heap-indirected.
    std::array<Shard, NShards> shards_;
    Hash hasher_;

    size_t shardIndex(const K& k) const noexcept {
        // Decorrelate our shard-selection bits from the bits the inner
        // std::unordered_map uses for bucket selection. See
        // ShardMixerMurmur3 et al. above for rationale — the default
        // Murmur3 finalizer strikes a good cost/quality balance.
        return ShardMixer::mix(hasher_(k)) & (NShards - 1);
    }

    // visit's body, for both constness: `fn(V&)` (or `fn(const V&)`) under the shard lock
    // iff the key exists.
    template <typename Self, typename Fn>
    static bool visitIn(Self& self, const K& k, Fn& fn) {
        auto& s = self.shards_[self.shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto it = s.map.find(k);
        if (it == s.map.end()) return false;
        fn(it->second);
        return true;
    }

public:
    ShardedMap() = default;
    ShardedMap(const ShardedMap&) = delete;
    ShardedMap& operator=(const ShardedMap&) = delete;
    ShardedMap(ShardedMap&&) = delete;
    ShardedMap& operator=(ShardedMap&&) = delete;

    // Emplace a key-value pair. Returns {inserted, did_insert} where
    // `inserted` is true if a new entry was created (false if the key
    // already existed and was left untouched). The underlying pointer
    // into the shard's map is NOT returned — use `visit` if you need to
    // read/modify the value, since any returned pointer would become
    // invalid the moment the shard lock is released.
    template <typename... Args>
    bool emplace(const K& k, Args&&... args) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto [it, inserted] = s.map.try_emplace(k, std::forward<Args>(args)...);
        (void)it;
        return inserted;
    }

    // Insert-or-overwrite. Returns true if the key was newly inserted,
    // false if an existing entry was overwritten.
    bool insertOrAssign(const K& k, V v) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto [it, inserted] = s.map.insert_or_assign(k, std::move(v));
        (void)it;
        return inserted;
    }

    // Remove by key. Returns true if an entry was removed.
    bool erase(const K& k) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        return s.map.erase(k) > 0;
    }

    // Invoke `fn(V&)` under the shard lock iff the key exists. Returns
    // true if the callback was invoked. The callback MUST NOT call back
    // into the same ShardedMap for the same key (would self-deadlock) and
    // SHOULD NOT hold the reference past its return.
    template <typename Fn>
    bool visit(const K& k, Fn&& fn) { return visitIn(*this, k, fn); }

    template <typename Fn>
    bool visit(const K& k, Fn&& fn) const { return visitIn(*this, k, fn); }

    // Atomic visit + erase: find the entry, run `fn(V&)` under the shard
    // lock, then erase the entry, all in one locked section. Use for the
    // "clean up and remove" pattern where another thread must not observe
    // the entry mid-cleanup. Returns true iff the key was present (fn ran
    // and the entry was erased).
    template <typename Fn>
    bool visitAndErase(const K& k, Fn&& fn) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto it = s.map.find(k);
        if (it == s.map.end()) return false;
        fn(it->second);
        s.map.erase(it);
        return true;
    }

    // Atomic visit + CONDITIONAL erase: like visitAndErase, but `fn(V&)`
    // returns a bool — the entry is erased iff it returns true, all in one
    // locked section. Use when the decision to remove the entry depends on
    // state that another shard-locked caller (e.g. a kill that re-references
    // the value) might change: making the decision and the erase atomic
    // under the same lock prevents that caller from slipping in between.
    // Returns true iff the key was present AND fn requested erasure.
    template <typename Fn>
    bool visitAndMaybeErase(const K& k, Fn&& fn) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto it = s.map.find(k);
        if (it == s.map.end()) return false;
        bool doErase = fn(it->second);
        if (doErase) s.map.erase(it);
        return doErase;
    }

    // Find existing entry or default-insert; return a stable pointer to the
    // value. std::unordered_map guarantees references to values remain
    // valid across insertions (only erase invalidates), so the returned
    // pointer stays valid for the lifetime of the map *if the caller
    // guarantees the key will never be erased*.
    //
    // After return, the shard lock is RELEASED. Any synchronization on the
    // value (concurrent readers/writers) is the caller's problem.
    //
    // WARNING: this primitive is NOT sufficient for a race-free split-
    // lock pattern on its own — between returning and the caller locking
    // the per-entry mutex, another shard-locked caller can observe the
    // entry in a half-populated state. For that use case, prefer
    // `visitOrInsert` with a callback that acquires the per-entry lock
    // while the shard lock is still held.
    //
    // Use findOrInsertStable when you need a stable pointer without
    // immediate per-entry synchronization (e.g., you'll do atomic-only
    // operations on V, or V is fully thread-safe internally).
    V* findOrInsertStable(const K& k) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto it = s.map.try_emplace(k).first;
        return &it->second;
    }

    // Non-inserting variant. Returns nullptr if the key isn't present.
    // Same lifetime rules as findOrInsertStable: only safe when keys are
    // never erased after a successful lookup.
    V* findStable(const K& k) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto it = s.map.find(k);
        if (it == s.map.end()) return nullptr;
        return &it->second;
    }

    // Find-or-insert + invoke `fn(V&)` under the shard lock. If the key is
    // new, V is default-constructed in place. Callback always runs (either
    // on the fresh default or the existing entry). Returns true iff a new
    // entry was inserted.
    //
    // For split-lock designs, the callback can acquire a per-entry lock on
    // V before returning — since the shard lock is still held, no other
    // shard-locked caller can observe the entry between insert and
    // per-entry lock acquisition. This is the standard "lock handoff"
    // idiom for concurrent maps that push the critical section out of the
    // shard lock:
    //
    //     V* v = nullptr;
    //     std::unique_lock<std::mutex> entryLock;
    //     m.visitOrInsert(k, [&](V& x) {
    //         v = &x;
    //         entryLock = std::unique_lock<std::mutex>(x.mtx);
    //     });
    //     // shard released here; entryLock still held.
    //     /* ... mutate *v under entryLock ... */
    template <typename Fn>
    bool visitOrInsert(const K& k, Fn&& fn) {
        Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        auto [it, inserted] = s.map.try_emplace(k);
        fn(it->second);
        return inserted;
    }

    // Test presence without needing the value.
    bool contains(const K& k) const {
        const Shard& s = shards_[shardIndex(k)];
        std::lock_guard<std::mutex> lock(s.mtx);
        return s.map.find(k) != s.map.end();
    }

    // Walk every entry, calling fn(const K&, V&) under each shard's lock.
    // Shards are locked one at a time; concurrent writes to other shards
    // are unblocked while this runs. Weakly consistent — do not use this
    // when you need an atomic cross-shard snapshot.
    template <typename Fn>
    void forEach(Fn&& fn) {
        for (auto& s : shards_) {
            std::lock_guard<std::mutex> lock(s.mtx);
            for (auto& [k, v] : s.map) fn(k, v);
        }
    }

    // Like forEach, but stops as soon as `pred(k, v)` returns true.
    // Returns true iff any entry matched. Use for early-exit queries
    // like "is any entry alive?" rather than walking every shard when
    // one match is enough.
    template <typename Fn>
    bool anyOf(Fn&& pred) {
        for (auto& s : shards_) {
            std::lock_guard<std::mutex> lock(s.mtx);
            for (auto& [k, v] : s.map) {
                if (pred(k, v)) return true;
            }
        }
        return false;
    }

    template <typename Fn>
    void forEach(Fn&& fn) const {
        for (const auto& s : shards_) {
            std::lock_guard<std::mutex> lock(s.mtx);
            for (const auto& [k, v] : s.map) fn(k, v);
        }
    }

    // Sum of per-shard sizes. Under concurrent writes the total is
    // approximate (an insert between two shard counts can be counted or
    // not) — don't rely on this for anything other than diagnostics.
    size_t size() const {
        size_t total = 0;
        for (const auto& s : shards_) {
            std::lock_guard<std::mutex> lock(s.mtx);
            total += s.map.size();
        }
        return total;
    }

    void clear() {
        for (auto& s : shards_) {
            std::lock_guard<std::mutex> lock(s.mtx);
            s.map.clear();
        }
    }

    // For tests / diagnostics: distribution of entries across shards, to
    // check that a given key distribution isn't pathologically skewed.
    std::array<size_t, NShards> shardSizes() const {
        std::array<size_t, NShards> out{};
        for (size_t i = 0; i < NShards; ++i) {
            std::lock_guard<std::mutex> lock(shards_[i].mtx);
            out[i] = shards_[i].map.size();
        }
        return out;
    }

    static constexpr size_t shardCount() { return NShards; }
};

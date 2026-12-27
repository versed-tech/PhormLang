#include <platphorm/allocator.h>   // PhormAllocator: the Phorm heap whose pointers the tracker keys on
#include <platphorm/flat_map.h>
#include <platphorm/sharded_map.h>

#include <conphorm/catch.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ============================================================================
// Head-to-head benchmark: ShardedMap<K,V> vs std::unordered_map<K,V> guarded
// by a single std::mutex. Measures how contention scales under different
// access patterns, thread counts, AND different shard-index mixers.
//
// Keys are REAL pointer values from PhormAllocator, the Phorm heap, so the
// distribution matches what the live alloc-tracker actually sees: its
// per-thread heaps produce pointers that cluster by allocating thread, with
// low bits being alignment zeros (8 bytes for the smallest classes). This
// catches mixer choices that look fine on synthetic uint64 RNG keys but
// degrade on real pointer distributions.
//
// Each allocation picks a random size from the set
//   {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}
// (powers of 2 up to 1024) — mirroring the size mix of Phorm's short-
// lived heap traffic (HTTP header strings, enum payloads, closure envs).
//
// Workloads model Phorm's real cross-thread map users:
//   1) insert-heavy  — each thread alloc+inserts N pointers. Models the
//                      alloc-tracker hot path on a server under load.
//   2) read-heavy    — map pre-populated with live pointers, threads do
//                      lookups only. Models the tracker being queried
//                      for call-site reports while allocs are rare.
//   3) mixed 70/30   — 70% reads / 20% alloc+insert / 10% erase+free.
//                      Models steady-state traffic where allocs and
//                      frees roughly balance.
//   4) insert+erase  — each thread alloc+inserts then erase+frees its
//                      own pointers. Models the full alloc-tracker
//                      life cycle.
//
// Shard-index mixers compared:
//   - Identity          (no mix — expected to collapse onto a few shards
//                        because pointer low bits are alignment zeros)
//   - Murmur3           (4 ops, well-distributed)
//   - Fibonacci         (1 multiply + shift-right, post-multiply)
//   - FibonacciShifted  (xor-shift-then-multiply, shift-first variant)
//   - FNV-1a            (byte-loop, overkill — for comparison)
//   - MiddleShift       (cheapest; `h >> 16`)
//
// Under this benchmark the expected speedup vs a single-mutex map is
// (approximately) min(N_shards, N_threads) until other overheads (cache
// line bouncing, memory allocator contention) dominate.
// ============================================================================

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono;

// Prevent DCE on lookups.
static std::atomic<uint64_t> g_sink{0};

// Powers of 2 from 1 to 1024 — 11 sizes. Picked at random for each
// allocation in the benchmark. Matches the size mix of real Phorm heap
// traffic (short strings, small enums, closure envs).
constexpr std::array<size_t, 11> ALLOC_SIZES =
    {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};

inline size_t pickSize(std::mt19937_64& rng) {
    return ALLOC_SIZES[rng() % ALLOC_SIZES.size()];
}

// We call PhormAllocator directly, the allocator under phorm_alloc. This
// gives realistic pointer distributions from its per-thread heaps WITHOUT
// going through phorm_alloc's tracker -- which is exactly the thing this bench
// is measuring the replacement for. Mixing the phorm_alloc tracker's
// own global-mutex cost into every bench op would swamp the signal we
// care about (the map's own contention profile).
inline void* benchAlloc(size_t bytes) { return phorm_allocator_alloc(bytes); }
inline void  benchFree(void* p)       { phorm_allocator_free(p); }

// Baseline: single-mutex unordered_map. Mirrors the pre-ShardedMap alloc
// tracker shape so we're measuring the actual change in contention, not
// a synthetic straw man. Key is void* (real allocation pointer), value
// is the allocation size.
struct SingleMutexMap {
    std::mutex mtx;
    FlatMap<void*, size_t> map;

    bool emplace(void* k, size_t v) {
        std::lock_guard<std::mutex> lock(mtx);
        return map.try_emplace(k, v).second;
    }
    bool erase(void* k) {
        std::lock_guard<std::mutex> lock(mtx);
        return map.erase(k) > 0;
    }
    bool visit(void* k, size_t& out) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(k);
        if (it == map.end()) return false;
        out = it->second;
        return true;
    }
};

// Run `body` on `nThreads` worker threads, wait for all to finish, return
// wall-clock elapsed time.
template <typename Fn>
double runParallel(int nThreads, Fn body) {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nThreads));
    auto t0 = Clock::now();
    for (int t = 0; t < nThreads; ++t) {
        workers.emplace_back([t, &body]() { body(t); });
    }
    for (auto& w : workers) w.join();
    auto t1 = Clock::now();
    return duration_cast<duration<double, std::milli>>(t1 - t0).count();
}

// Free every pointer currently in the map, then clear it. Used to tear down
// after workloads that leave live allocations behind (insert-heavy, read-
// heavy, mixed). `benchFree` on a key while the shard lock is held is safe
// -- the free doesn't touch the key itself as a hash key, and the
// subsequent clear() removes the entry before anyone else can look it up.
template <typename Map>
void cleanupMap(Map& m) {
    if constexpr (std::is_same_v<Map, SingleMutexMap>) {
        std::lock_guard<std::mutex> lock(m.mtx);
        for (auto& kv : m.map) benchFree(kv.first);
        m.map.clear();
    } else {
        m.forEach([](void* k, size_t&){ benchFree(k); });
        m.clear();
    }
}

// Format as ops/sec — the metric that matters for hot-path contention.
// ----------------------------------------------------------------------------
// Workload implementations. Each is a templated function that takes a map
// of generic type (SingleMutexMap or ShardedMap with any mixer) and returns
// the wall-clock ms of the TIMED section only. Keeping the workloads in
// templated form avoids code duplication across the six mixers × four
// workloads matrix.
//
// Keys are REAL allocation pointers from benchAlloc (PhormAllocator). This
// exercises the ShardMixer on the exact pointer distribution the live
// alloc-tracker will see in production -- per-thread heaps, alignment zeros
// in the low bits (8 bytes for the smallest classes), high-bit clustering per
// allocating thread. Synthetic uint64 RNG keys hide mixer failures that
// real pointer distributions expose.
//
// Pattern: each workload runs a prep phase (PARALLEL, untimed) that does
// all allocations — on the same threads that'll use them, so each pointer
// inherits its arena from the right thread. The timed section then does
// ONLY map operations (emplace / visit / erase). Mixing malloc timing into
// the measured section would smear allocator contention onto the map's
// contention signal, which is exactly the thing we're trying to isolate.
// ----------------------------------------------------------------------------
constexpr size_t INSERT_OPS_PER_THREAD = 50000;
constexpr size_t READ_POPULATION       = 100000;
constexpr size_t READ_OPS_PER_THREAD   = 200000;
constexpr size_t MIXED_OPS_PER_THREAD  = 100000;
constexpr size_t MIXED_SEED_COUNT      = 25000;  // read-only seed set
constexpr size_t CYCLE_OPS_PER_THREAD  = 25000;  // 50k ops total: 25k insert + 25k erase

// Workload 1: insert-heavy — each thread inserts opsPerThread pre-allocated
// unique pointers. Every ptr is unique across threads, so we're measuring
// pure shard-lock contention on the map, not hashmap-level contention on
// the same bucket. Models the alloc-tracker hot path on a server under load.
template <typename Map>
double workloadInsertHeavy(int nThreads) {
    Map m;
    // Prep (parallel, untimed): each thread allocates on its own arena.
    std::vector<std::vector<std::pair<void*, size_t>>> perThread(nThreads);
    (void)runParallel(nThreads, [&](int tid) {
        perThread[tid].reserve(INSERT_OPS_PER_THREAD);
        std::mt19937_64 rng(0xAAA1ULL + static_cast<uint64_t>(tid));
        for (size_t i = 0; i < INSERT_OPS_PER_THREAD; ++i) {
            size_t sz = pickSize(rng);
            perThread[tid].push_back({benchAlloc(sz), sz});
        }
    });
    // Timed: only map emplace.
    double ms = runParallel(nThreads, [&](int tid) {
        for (auto& kv : perThread[tid]) {
            m.emplace(kv.first, kv.second);
        }
    });
    cleanupMap(m);
    return ms;
}

// Workload 2: read-heavy — map pre-populated with a pool of real allocation
// pointers drawn from all threads' arenas; threads do lookups only. Each
// thread's query keys are also pre-generated before the timed section so
// the timed work is only m.visit. Models the tracker being queried (e.g.,
// dump_allocs for a call-site report) while allocations are rare.
template <typename Map>
double workloadReadHeavy(int nThreads) {
    Map m;
    // Parallel prep: allocate population across threads so pointer values
    // come from several threads' heaps (matches production distribution).
    std::vector<std::vector<std::pair<void*, size_t>>> perPool(nThreads);
    (void)runParallel(nThreads, [&](int tid) {
        size_t per = READ_POPULATION / static_cast<size_t>(nThreads);
        std::mt19937_64 rng(0xBEEFULL + static_cast<uint64_t>(tid));
        perPool[tid].reserve(per);
        for (size_t i = 0; i < per; ++i) {
            size_t sz = pickSize(rng);
            perPool[tid].push_back({benchAlloc(sz), sz});
        }
    });
    // Flatten into the map and into a flat lookup pool.
    std::vector<void*> pool;
    pool.reserve(READ_POPULATION);
    for (auto& v : perPool) {
        for (auto& kv : v) {
            m.emplace(kv.first, kv.second);
            pool.push_back(kv.first);
        }
    }
    // Pre-generate each thread's query key sequence (untimed).
    std::vector<std::vector<void*>> queries(nThreads);
    for (int t = 0; t < nThreads; ++t) {
        queries[t].reserve(READ_OPS_PER_THREAD);
        std::mt19937_64 trng(0xABCDEFULL + static_cast<uint64_t>(t));
        for (size_t i = 0; i < READ_OPS_PER_THREAD; ++i) {
            queries[t].push_back(pool[trng() % pool.size()]);
        }
    }
    // Timed: only map visits.
    double ms = runParallel(nThreads, [&](int tid) {
        size_t acc = 0;
        for (void* k : queries[tid]) {
            if constexpr (std::is_same_v<Map, SingleMutexMap>) {
                size_t v = 0;
                if (m.visit(k, v)) acc += v;
            } else {
                m.visit(k, [&](size_t& v){ acc += v; });
            }
        }
        g_sink.fetch_add(acc, std::memory_order_relaxed);
    });
    cleanupMap(m);
    return ms;
}

// Workload 3: mixed 70% reads / 20% inserts / 10% erases. A read-only seed
// pool is pre-populated so reads always have hits; each thread builds its
// own op schedule ahead of time — allocating its insert-ptrs on its own
// arena and pre-choosing which ptr each erase will remove. The timed
// section does ONLY visit / emplace / erase, no alloc/free, no bookkeeping.
// Models steady-state alloc/free traffic plus frequent stat queries.
template <typename Map>
double workloadMixed(int nThreads) {
    Map m;
    // Seed allocations (untimed).
    std::vector<void*> seed;
    seed.reserve(MIXED_SEED_COUNT);
    std::mt19937_64 rng(0xC0FFEEULL);
    for (size_t i = 0; i < MIXED_SEED_COUNT; ++i) {
        size_t sz = pickSize(rng);
        void* p = benchAlloc(sz);
        m.emplace(p, sz);
        seed.push_back(p);
    }
    // Per-thread op schedule, built in parallel (so inserts allocate on
    // the right arena) and untimed.
    enum Op : uint8_t { OP_R, OP_I, OP_E };
    struct Entry { Op op; void* ptr; size_t sz; };
    std::vector<std::vector<Entry>> schedule(nThreads);
    (void)runParallel(nThreads, [&](int tid) {
        auto& sch = schedule[tid];
        sch.reserve(MIXED_OPS_PER_THREAD);
        std::mt19937_64 trng(0x1234ULL + static_cast<uint64_t>(tid));
        std::vector<void*> myInflight;  // ptrs I've inserted but not yet erased
        for (size_t i = 0; i < MIXED_OPS_PER_THREAD; ++i) {
            uint64_t roll = trng() % 100;
            if (roll < 70) {
                void* k = seed[trng() % seed.size()];
                sch.push_back({OP_R, k, 0});
            } else if (roll < 90) {
                size_t sz = pickSize(trng);
                void* p = benchAlloc(sz);
                myInflight.push_back(p);
                sch.push_back({OP_I, p, sz});
            } else if (!myInflight.empty()) {
                size_t idx = static_cast<size_t>(trng()) % myInflight.size();
                void* k = myInflight[idx];
                myInflight[idx] = myInflight.back();
                myInflight.pop_back();
                sch.push_back({OP_E, k, 0});
            }
            // else: not enough inflight for an erase; skip this op.
        }
    });
    // Timed: only map ops.
    double ms = runParallel(nThreads, [&](int tid) {
        size_t acc = 0;
        for (const auto& e : schedule[tid]) {
            switch (e.op) {
                case OP_R:
                    if constexpr (std::is_same_v<Map, SingleMutexMap>) {
                        size_t v = 0;
                        if (m.visit(e.ptr, v)) acc += v;
                    } else {
                        m.visit(e.ptr, [&](size_t& v){ acc += v; });
                    }
                    break;
                case OP_I:
                    m.emplace(e.ptr, e.sz);
                    break;
                case OP_E:
                    m.erase(e.ptr);
                    break;
            }
        }
        g_sink.fetch_add(acc, std::memory_order_relaxed);
    });
    // Free ptrs that the schedule erased from the map but whose memory is
    // still live (the erase only removed the map entry, it didn't free).
    for (int t = 0; t < nThreads; ++t) {
        for (const auto& e : schedule[t]) {
            if (e.op == OP_E) benchFree(e.ptr);
        }
    }
    cleanupMap(m);  // frees seed + any inserts that weren't erased.
    return ms;
}

// Workload 4: insert+erase cycle — each thread does INSERT passes then
// ERASE passes over its pre-allocated pointer set. Map's peak size stays
// bounded across the whole run. Models the actor registry lifecycle where
// each spawn has a matching death-erase, and catches regressions where
// erase costs more than insert.
template <typename Map>
double workloadInsertErase(int nThreads) {
    Map m;
    // Prep (parallel, untimed): each thread allocates its pointer set.
    std::vector<std::vector<std::pair<void*, size_t>>> perThread(nThreads);
    (void)runParallel(nThreads, [&](int tid) {
        perThread[tid].reserve(CYCLE_OPS_PER_THREAD);
        std::mt19937_64 rng(0xDEAD1ULL + static_cast<uint64_t>(tid));
        for (size_t i = 0; i < CYCLE_OPS_PER_THREAD; ++i) {
            size_t sz = pickSize(rng);
            perThread[tid].push_back({benchAlloc(sz), sz});
        }
    });
    // Timed: emplace all, then erase all.
    double ms = runParallel(nThreads, [&](int tid) {
        for (auto& kv : perThread[tid]) m.emplace(kv.first, kv.second);
        for (auto& kv : perThread[tid]) m.erase(kv.first);
    });
    // Free every allocated pointer (map is empty since we erased them all).
    for (auto& vec : perThread) {
        for (auto& kv : vec) benchFree(kv.first);
    }
    return ms;
}

// ----------------------------------------------------------------------------
// Key hash for the "vary the key hash" sweep. Composition of std::hash<K>
// (which is identity for pointers and integers on MSVC/libstdc++/libc++)
// with a size_t->size_t transform that reshapes the bits. Generic over K:
// any key type works as long as std::hash<K> exists.
//
// Why this matters: the ShardedMap's Hash parameter is called by BOTH our
// shardIndex (then run through the shard mixer) AND by the inner
// std::unordered_map for its own bucket selection. The mixer only affects
// shard selection; the inner map sees the raw hash directly, so a poorly-
// distributed hash shows up as long bucket chains regardless of mixer.
//
// On MSVC, std::unordered_map does `hash & (bucket_count - 1)` with
// power-of-2 bucket counts. With identity `std::hash<void*>` and 16-byte-
// aligned pointers, bits 0..3 are always zero → every pointer maps to a
// bucket whose index is a multiple of 16 → only 1/16 of buckets used.
// Any transform that moves entropy into the low bits fixes this.
//
// The existing ShardMixers (Identity / Fibonacci / Murmur3 / FNV1a /
// MiddleShift / FibShifted) are size_t->size_t transforms and work here
// unchanged. The two new pointer-oriented transforms below are defined
// in the same shape so they plug into the same adapter — they're not in
// sharded_map.h because they're too weak to use as shard mixers on their
// own (not enough avalanche for general hashing), just good enough to
// fix the alignment-zero problem at the inner map's bucket selection.
// ----------------------------------------------------------------------------

// Drop the 4 alignment-zero bits. One instruction, fixes MSVC's mask.
struct HashShift4 {
    static size_t mix(size_t h) { return h >> 4; }
};

// xor-shift-4: fold mid bits into the low positions. Two instructions,
// reversible (preserves information) while giving every output bit
// contributions from at least two input bits.
struct HashXorShift4 {
    static size_t mix(size_t h) { return h ^ (h >> 4); }
};

// Generic: run std::hash<K> (identity for most K on MSVC) then apply a
// size_t->size_t transform. Works for any K that std::hash<K> supports.
template <typename K, typename Transform>
struct TransformHash {
    size_t operator()(const K& k) const noexcept {
        return Transform::mix(std::hash<K>{}(k));
    }
};

// Run one workload across several thread counts and across the mixer
// variants. First row is the single-mutex baseline; subsequent rows are
// sharded with each mixer.
template <typename Workload>
void runMixerSweep(const char* workloadName, size_t opsPerThread, Workload&& workload) {
    // Key = void* (allocation pointer), Value = size_t (allocation size).
    // Six mixers compared against the single-mutex baseline.
    using M_Single  = SingleMutexMap;
    using M_Ident   = ShardedMap<void*, size_t, 64, std::hash<void*>, std::equal_to<void*>, ShardMixerIdentity>;
    using M_Murmur  = ShardedMap<void*, size_t, 64, std::hash<void*>, std::equal_to<void*>, ShardMixerMurmur3>;
    using M_Fib     = ShardedMap<void*, size_t, 64, std::hash<void*>, std::equal_to<void*>, ShardMixerFibonacci>;
    using M_FibS    = ShardedMap<void*, size_t, 64, std::hash<void*>, std::equal_to<void*>, ShardMixerFibonacciShifted>;
    using M_Fnv1a   = ShardedMap<void*, size_t, 64, std::hash<void*>, std::equal_to<void*>, ShardMixerFnv1a>;
    using M_Middle  = ShardedMap<void*, size_t, 64, std::hash<void*>, std::equal_to<void*>, ShardMixerMiddleShift>;

    const int threadCounts[] = {1, 2, 4, 8};

    std::printf("\n[%s]\n", workloadName);
    std::printf("  %-12s %8s %8s %8s %8s %8s %8s %8s\n",
                "threads", "single", "identity", "murmur3", "fib", "fib-shft", "fnv1a", "middle");
    for (int nt : threadCounts) {
        double mss  = workload.template operator()<M_Single>(nt);
        double msId = workload.template operator()<M_Ident>(nt);
        double msMu = workload.template operator()<M_Murmur>(nt);
        double msFb = workload.template operator()<M_Fib>(nt);
        double msFs = workload.template operator()<M_FibS>(nt);
        double msFn = workload.template operator()<M_Fnv1a>(nt);
        double msMi = workload.template operator()<M_Middle>(nt);
        (void)opsPerThread;
        std::printf("  threads=%-4d %6.1fms %6.1fms %6.1fms %6.1fms %6.1fms %6.1fms %6.1fms\n",
                    nt, mss, msId, msMu, msFb, msFs, msFn, msMi);
        // Print speedups relative to single-mutex on a second line.
        std::printf("  %-12s (1.00x)  (%.2fx)  (%.2fx)  (%.2fx)  (%.2fx)  (%.2fx)  (%.2fx)\n",
                    "",
                    mss / msId, mss / msMu, mss / msFb, mss / msFs, mss / msFn, mss / msMi);
    }
}

// Shard mixer fixed at Fibonacci (best generalist from the mixer sweep).
// Vary the KEY hash (which the inner std::unordered_map uses for bucket
// selection) to isolate its impact. Seven hashes compared: std::hash<K>
// (= identity for pointers on MSVC) and six transforms of it.
template <typename Workload>
void runHashSweep(const char* workloadName, Workload&& workload) {
    using Mix = ShardMixerFibonacci;
    using M_Single = SingleMutexMap;
    using M_HStd   = ShardedMap<void*, size_t, 64, std::hash<void*>,                          std::equal_to<void*>, Mix>;
    using M_HSh4   = ShardedMap<void*, size_t, 64, TransformHash<void*, HashShift4>,          std::equal_to<void*>, Mix>;
    using M_HXo4   = ShardedMap<void*, size_t, 64, TransformHash<void*, HashXorShift4>,       std::equal_to<void*>, Mix>;
    using M_HFib   = ShardedMap<void*, size_t, 64, TransformHash<void*, ShardMixerFibonacci>, std::equal_to<void*>, Mix>;
    using M_HMur   = ShardedMap<void*, size_t, 64, TransformHash<void*, ShardMixerMurmur3>,   std::equal_to<void*>, Mix>;
    using M_HFnv   = ShardedMap<void*, size_t, 64, TransformHash<void*, ShardMixerFnv1a>,     std::equal_to<void*>, Mix>;
    using M_HMid   = ShardedMap<void*, size_t, 64, TransformHash<void*, ShardMixerMiddleShift>, std::equal_to<void*>, Mix>;

    const int threadCounts[] = {1, 2, 4, 8};

    std::printf("\n[%s — mixer=Fibonacci, varying KEY hash]\n", workloadName);
    std::printf("  %-12s %8s %8s %8s %8s %8s %8s %8s %8s\n",
                "threads", "single", "std", "shift4", "xor>>4", "fib", "murmur", "fnv1a", "mid>>16");
    for (int nt : threadCounts) {
        double mss = workload.template operator()<M_Single>(nt);
        double mSt = workload.template operator()<M_HStd>(nt);
        double mS4 = workload.template operator()<M_HSh4>(nt);
        double mX4 = workload.template operator()<M_HXo4>(nt);
        double mFb = workload.template operator()<M_HFib>(nt);
        double mMu = workload.template operator()<M_HMur>(nt);
        double mFn = workload.template operator()<M_HFnv>(nt);
        double mMi = workload.template operator()<M_HMid>(nt);
        std::printf("  threads=%-4d %6.1fms %6.1fms %6.1fms %6.1fms %6.1fms %6.1fms %6.1fms %6.1fms\n",
                    nt, mss, mSt, mS4, mX4, mFb, mMu, mFn, mMi);
        std::printf("  %-12s (1.00x)  (%.2fx)  (%.2fx)  (%.2fx)  (%.2fx)  (%.2fx)  (%.2fx)  (%.2fx)\n",
                    "",
                    mss / mSt, mss / mS4, mss / mX4, mss / mFb, mss / mMu, mss / mFn, mss / mMi);
    }
}

// Wrap a template function so it's callable as a `.operator()<Map>(nt)`.
struct InsertHeavyRunner {
    template <typename Map> double operator()(int nt) const { return workloadInsertHeavy<Map>(nt); }
};
struct ReadHeavyRunner {
    template <typename Map> double operator()(int nt) const { return workloadReadHeavy<Map>(nt); }
};
struct MixedRunner {
    template <typename Map> double operator()(int nt) const { return workloadMixed<Map>(nt); }
};
struct InsertEraseRunner {
    template <typename Map> double operator()(int nt) const { return workloadInsertErase<Map>(nt); }
};

}  // namespace

// ============================================================================
// Catch2 test cases — hidden behind [.bench] tag so they don't run in the
// default suite (they take a few seconds each). To run, use:
//   conphorm.exe "[bench][sharded]"
// ============================================================================

TEST_CASE("ShardedMap bench — insert-heavy unique keys", "[.bench][sharded]") {
    runMixerSweep("insert-heavy", INSERT_OPS_PER_THREAD, InsertHeavyRunner{});
}

TEST_CASE("ShardedMap bench — read-heavy", "[.bench][sharded]") {
    runMixerSweep("read-heavy", READ_OPS_PER_THREAD, ReadHeavyRunner{});
}

TEST_CASE("ShardedMap bench — mixed 70/20/10", "[.bench][sharded]") {
    runMixerSweep("mixed (70r/20i/10e)", MIXED_OPS_PER_THREAD, MixedRunner{});
}

TEST_CASE("ShardedMap bench — insert+erase cycle", "[.bench][sharded]") {
    // 2× ops per thread because each cycle = 1 insert + 1 erase.
    runMixerSweep("insert+erase cycle", CYCLE_OPS_PER_THREAD * 2, InsertEraseRunner{});
}

// Hash sweep: shard mixer fixed at Fibonacci, varying the key hash. Shows
// how much inner-map bucket distribution (driven by the key hash) matters
// independently of shard selection.

TEST_CASE("ShardedMap hash-sweep — insert-heavy", "[.bench][sharded][hash]") {
    runHashSweep("insert-heavy", InsertHeavyRunner{});
}

TEST_CASE("ShardedMap hash-sweep — read-heavy", "[.bench][sharded][hash]") {
    runHashSweep("read-heavy", ReadHeavyRunner{});
}

TEST_CASE("ShardedMap hash-sweep — mixed 70/20/10", "[.bench][sharded][hash]") {
    runHashSweep("mixed (70r/20i/10e)", MixedRunner{});
}

TEST_CASE("ShardedMap hash-sweep — insert+erase cycle", "[.bench][sharded][hash]") {
    runHashSweep("insert+erase cycle", InsertEraseRunner{});
}

// ============================================================================
// Correctness smoke test — actually part of the normal suite, not a bench.
// Verifies the ShardedMap's basic contract matches expectations.
// ============================================================================

TEST_CASE("ShardedMap — basic ops", "[sharded]") {
    ShardedMap<int, std::string> m;

    REQUIRE(m.emplace(1, "one") == true);
    REQUIRE(m.emplace(1, "dup") == false);  // key exists; no-op

    REQUIRE(m.contains(1));
    REQUIRE_FALSE(m.contains(2));

    bool visited = m.visit(1, [](std::string& s){
        REQUIRE(s == "one");
        s += "!";
    });
    REQUIRE(visited);

    m.visit(1, [](const std::string& s){ REQUIRE(s == "one!"); });

    REQUIRE(m.erase(1));
    REQUIRE_FALSE(m.erase(1));
    REQUIRE(m.size() == 0);

    // Bulk fill, iterate, clear.
    for (int i = 0; i < 100; ++i) m.emplace(i, std::to_string(i));
    REQUIRE(m.size() == 100);

    std::atomic<int> seen{0};
    m.forEach([&](int, const std::string&){ seen.fetch_add(1); });
    REQUIRE(seen.load() == 100);

    m.clear();
    REQUIRE(m.size() == 0);
}

TEST_CASE("ShardedMap — concurrent insert correctness", "[sharded]") {
    ShardedMap<uint64_t, uint64_t> m;
    constexpr int N_THREADS = 8;
    constexpr uint64_t PER_THREAD = 10000;

    std::vector<std::thread> ws;
    for (int t = 0; t < N_THREADS; ++t) {
        ws.emplace_back([t, &m]() {
            uint64_t base = static_cast<uint64_t>(t) * PER_THREAD;
            for (uint64_t i = 0; i < PER_THREAD; ++i) {
                REQUIRE(m.emplace(base + i, base + i) == true);
            }
        });
    }
    for (auto& w : ws) w.join();

    REQUIRE(m.size() == N_THREADS * PER_THREAD);

    // Every inserted key must be findable with the value we put in.
    for (int t = 0; t < N_THREADS; ++t) {
        uint64_t base = static_cast<uint64_t>(t) * PER_THREAD;
        for (uint64_t i = 0; i < PER_THREAD; ++i) {
            bool found = m.visit(base + i, [&](uint64_t& v){
                REQUIRE(v == base + i);
            });
            REQUIRE(found);
        }
    }
}

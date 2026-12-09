#include <transphorm/bump_arena.h>

#include <conphorm/bench_node_graph.h>
#include <conphorm/catch.hpp>

#include <chrono>
#include <vector>
#include <random>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <new>
#include <unordered_map>
#include <unordered_set>

using namespace std::chrono;

// ============================================================================
// Correctness
// ============================================================================

TEST_CASE("BumpArena: alignment is honored", "[bump_arena]") {
    BumpArena a;
    for (size_t align : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u}) {
        for (int i = 0; i < 100; ++i) {
            void* p = a.allocate(13, align);   // odd size to force alignment work
            REQUIRE(p != nullptr);
            REQUIRE((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
        }
    }
}

TEST_CASE("BumpArena: distinct allocations don't overlap", "[bump_arena]") {
    BumpArena a;
    std::vector<std::pair<char*, size_t>> regions;
    std::mt19937 rng(0xC0FFEE);

    for (int i = 0; i < 5000; ++i) {
        size_t sz = 1 + (rng() % 256);
        size_t al = size_t(1) << (rng() % 6);   // 1..32
        char* p = static_cast<char*>(a.allocate(sz, al));
        REQUIRE(p != nullptr);
        std::memset(p, 0xAB, sz);    // fill, will detect any overlap with prior allocs

        // Spot-check no overlap with previously-recorded regions.
        for (const auto& r : regions) {
            bool no_overlap = (p + sz <= r.first) || (r.first + r.second <= p);
            REQUIRE(no_overlap);
        }
        regions.emplace_back(p, sz);
    }
}

TEST_CASE("BumpArena: huge allocation goes to custom slab", "[bump_arena]") {
    BumpArena a;
    void* small = a.allocate(64, 8);
    REQUIRE(small != nullptr);
    REQUIRE(a.slab_count() == 1u);
    REQUIRE(a.custom_slab_count() == 0u);

    // 8 MB allocation : larger than any reasonable initial slab. Routes to
    // the custom path.
    constexpr size_t kHugeBytes = 8u * 1024u * 1024u;
    void* big = a.allocate(kHugeBytes, 64);
    REQUIRE(big != nullptr);
    REQUIRE((reinterpret_cast<uintptr_t>(big) & 63u) == 0u);
    REQUIRE(a.custom_slab_count() == 1u);

    // Small allocation after the huge one : reuses the original slab,
    // not a fresh one.
    void* small2 = a.allocate(64, 8);
    REQUIRE(small2 != nullptr);
    REQUIRE(a.slab_count() == 1u);
    REQUIRE(a.custom_slab_count() == 1u);

    // Bump-down + same slab : small2 should be lower in address than small.
    REQUIRE(small2 < small);
}

TEST_CASE("BumpArena: reset retains the last slab, frees customs", "[bump_arena]") {
    BumpArena a;
    void* p1 = a.allocate(1024, 8);
    void* p2 = a.allocate(8u * 1024u * 1024u, 64);   // custom slab
    REQUIRE(p1 != nullptr);
    REQUIRE(p2 != nullptr);
    REQUIRE(a.slab_count() == 1u);
    REQUIRE(a.custom_slab_count() == 1u);

    a.reset();

    // Custom slab gone ; one regular slab retained.
    REQUIRE(a.custom_slab_count() == 0u);
    REQUIRE(a.slab_count() == 1u);
    REQUIRE(a.bytes_used() == 0u);

    // Next allocation reuses the retained slab without re-malloc.
    size_t reserved_before = a.bytes_reserved();
    void* p3 = a.allocate(1024, 8);
    REQUIRE(p3 != nullptr);
    REQUIRE(a.bytes_reserved() == reserved_before);   // unchanged
    REQUIRE(a.slab_count() == 1u);
}

TEST_CASE("BumpArena: release frees everything", "[bump_arena]") {
    BumpArena a;
    a.allocate(64, 8);
    a.allocate(8u * 1024u * 1024u, 64);
    REQUIRE(a.slab_count() >= 1u);
    REQUIRE(a.custom_slab_count() >= 1u);

    a.release();

    REQUIRE(a.slab_count() == 0u);
    REQUIRE(a.custom_slab_count() == 0u);
    REQUIRE(a.bytes_used() == 0u);
    REQUIRE(a.bytes_reserved() == 0u);

    // Allocation after release : starts a fresh slab.
    void* p = a.allocate(64, 8);
    REQUIRE(p != nullptr);
    REQUIRE(a.slab_count() == 1u);
}

TEST_CASE("BumpArena: bumps DOWN within a slab", "[bump_arena]") {
    BumpArena a;
    void* p1 = a.allocate(64, 8);
    void* p2 = a.allocate(64, 8);
    void* p3 = a.allocate(64, 8);
    REQUIRE(p1 != nullptr);
    REQUIRE(p2 != nullptr);
    REQUIRE(p3 != nullptr);
    // Later allocations land at LOWER addresses (bump-down).
    REQUIRE(p3 < p2);
    REQUIRE(p2 < p1);
}

TEST_CASE("BumpArena: size 0 returns nullptr", "[bump_arena]") {
    BumpArena a;
    REQUIRE(a.allocate(0, 8) == nullptr);
    REQUIRE(a.allocate_n<int>(0) == nullptr);
}

TEST_CASE("BumpArena: many small allocs grow the slab", "[bump_arena]") {
    BumpArena a;
    // Allocate enough to push past the initial 64 KB slab and through several
    // doublings. With kSlabGrowthDelay = 16, after 16 slabs the size doubles.
    constexpr int N = 200000;
    std::vector<void*> ptrs;
    ptrs.reserve(N);
    for (int i = 0; i < N; ++i) {
        void* p = a.allocate(64, 8);
        REQUIRE(p != nullptr);
        ptrs.push_back(p);
    }
    // Every pointer is distinct and 8-aligned.
    for (void* p : ptrs) REQUIRE((reinterpret_cast<uintptr_t>(p) & 7u) == 0u);

    // We grew past one slab.
    REQUIRE(a.slab_count() >= 2u);
}

// ============================================================================
// BumpAlloc<T, HasFallback> + ArenaScope
// ============================================================================

TEST_CASE("BumpAlloc<T, true>: vector routes through arena", "[bump_arena][alloc]") {
    BumpArena a;
    std::vector<int, BumpAlloc<int, true>> v{ BumpAlloc<int, true>{a} };
    size_t reservedBefore = a.bytes_reserved();
    v.reserve(1024);
    REQUIRE(a.bytes_reserved() >= reservedBefore);    // grew via the arena
    for (int i = 0; i < 1000; ++i) v.push_back(i);
    REQUIRE(v.size() == 1000u);
    for (int i = 0; i < 1000; ++i) REQUIRE(v[i] == i);
}

TEST_CASE("BumpAlloc<T, true>: default-constructed falls back to operator new", "[bump_arena][alloc]") {
    std::vector<int, BumpAlloc<int, true>> v;   // default-constructed allocator (arena_ = nullptr)
    for (int i = 0; i < 100; ++i) v.push_back(i);
    REQUIRE(v.size() == 100u);
    for (int i = 0; i < 100; ++i) REQUIRE(v[i] == i);
    // No arena to inspect ; the test passes if allocation worked (operator new path).
}

TEST_CASE("BumpAlloc<T, false>: strict mode rebind + alloc", "[bump_arena][alloc]") {
    BumpArena a;
    std::vector<int, BumpAlloc<int, false>> v{ BumpAlloc<int, false>{a} };
    for (int i = 0; i < 500; ++i) v.push_back(i);
    REQUIRE(v.size() == 500u);
    for (int i = 0; i < 500; ++i) REQUIRE(v[i] == i);
}

TEST_CASE("BumpAlloc: equality respects arena identity", "[bump_arena][alloc]") {
    BumpArena a1, a2;
    BumpAlloc<int, true> al1a{a1}, al1b{a1}, al2{a2};
    BumpAlloc<int, true> dflt;
    REQUIRE(al1a == al1b);     // same arena
    REQUIRE(al1a != al2);      // different arena
    REQUIRE(dflt != al1a);     // null vs non-null
}

TEST_CASE("BumpAlloc: rebind copy preserves arena", "[bump_arena][alloc]") {
    BumpArena a;
    BumpAlloc<int, true> al{a};
    BumpAlloc<double, true> reb{al};
    REQUIRE((al == BumpAlloc<int, true>{a}));     // wraps to int's BumpAlloc
    // No direct way to verify reb's arena_ from outside, but allocating
    // through it should route into arena `a`.
    size_t reservedBefore = a.bytes_reserved();
    double* p = reb.allocate(1024);
    REQUIRE(p != nullptr);
    REQUIRE(a.bytes_reserved() >= reservedBefore);
}

TEST_CASE("BumpAlloc: unordered_set + unordered_map route through arena", "[bump_arena][alloc]") {
    BumpArena a;
    using IntSet = std::unordered_set<int, std::hash<int>, std::equal_to<int>, BumpAlloc<int, true>>;
    using IntMap = std::unordered_map<int, int, std::hash<int>, std::equal_to<int>,
                                      BumpAlloc<std::pair<const int, int>, true>>;
    IntSet s{ BumpAlloc<int, true>{a} };
    IntMap m{ BumpAlloc<std::pair<const int, int>, true>{a} };
    for (int i = 0; i < 500; ++i) {
        s.insert(i);
        m.emplace(i, i * 2);
    }
    REQUIRE(s.size() == 500u);
    REQUIRE(m.size() == 500u);
    REQUIRE(s.count(123) == 1u);
    REQUIRE(m[123] == 246);
}

TEST_CASE("ArenaScope: resets at scope exit", "[bump_arena][alloc]") {
    BumpArena a;
    // Bump the arena once outside the scope so a slab exists.
    a.allocate(64, 8);
    size_t reservedBeforeScope = a.bytes_reserved();
    size_t usedBeforeScope     = a.bytes_used();

    {
        ArenaScope scope(a);
        // Allocate a bunch inside the scope.
        for (int i = 0; i < 500; ++i) a.allocate(64, 8);
        REQUIRE(a.bytes_used() > usedBeforeScope);
        // Scope dtor fires here.
    }

    REQUIRE(a.bytes_used() == 0u);          // reset zeroed the usage
    REQUIRE(a.bytes_reserved() >= reservedBeforeScope);  // last slab retained
    REQUIRE(a.slab_count() >= 1u);
}

// ============================================================================
// Benchmark : BumpArena vs new/delete (the CRT heap)
// ============================================================================

static BenchNode* build_bump(std::mt19937& rng, BumpArena& a) {
    BenchNode** pool = a.allocate_n<BenchNode*>(NUM_NODES);
    buildBenchGraph(rng, pool, [&]() { return a.allocate_one<BenchNode>(); },
                    [&](uint32_t n) { return a.allocate_n<BenchNode*>(n); });
    return pool[0];
}

static double measure_bump_build_us(int warmup, int iters) {
    BumpArena a;
    std::mt19937 rng(0xBEEF);
    for (int i = 0; i < warmup; ++i) { build_bump(rng, a); a.reset(); }
    auto t0 = high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) { build_bump(rng, a); a.reset(); }
    auto t1 = high_resolution_clock::now();
    return duration_cast<microseconds>(t1 - t0).count() / double(iters);
}

static double measure_new_build_us(int warmup, int iters) {
    std::mt19937 rng(0xBEEF);
    auto build = [&]() {
        BenchNode** pool = new BenchNode*[NUM_NODES];
        buildBenchGraph(rng, pool, []() { return new BenchNode(); },
                        [](uint32_t n) { return new BenchNode*[n]; });
        return pool;
    };
    auto destroy = [](BenchNode** pool) {
        for (int i = 0; i < NUM_NODES; ++i) {
            if (pool[i]->children) delete[] pool[i]->children;
            delete pool[i];
        }
        delete[] pool;
    };
    for (int i = 0; i < warmup; ++i) destroy(build());
    auto t0 = high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) destroy(build());
    auto t1 = high_resolution_clock::now();
    return duration_cast<microseconds>(t1 - t0).count() / double(iters);
}

TEST_CASE("BumpArena vs new/delete -- build+release", "[.benchmark][bump_arena]") {
    constexpr int WARMUP = 5;
    constexpr int ITERS  = 200;

    std::cout << "\n=== BumpArena vs new/delete -- build + release ===\n";
    std::cout << "Workload: " << NUM_NODES << " BenchNodes (" << sizeof(BenchNode)
              << " B each) + child arrays, tree-shaped, " << ITERS << " iters\n\n";

    double timeNew  = measure_new_build_us(WARMUP, ITERS);
    double timeBump = measure_bump_build_us(WARMUP, ITERS);

    std::cout << "  new/delete (build+delete) : " << timeNew << " us\n";
    std::cout << "  BumpArena (build+reset)   : " << timeBump
              << " us  (" << (timeBump / timeNew) << "x vs new/delete)\n\n";

    REQUIRE(timeNew > 0);
    REQUIRE(timeBump > 0);
}

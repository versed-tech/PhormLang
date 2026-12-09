#include <platphorm/allocator.h>

#include <conphorm/bench_node_graph.h>
#include <conphorm/catch.hpp>

#include <chrono>
#include <vector>
#include <random>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <memory>

// Arena vs new/delete benchmark.
//
// Isolates the AST-shaped allocation workload from the rest of the compiler:
//   - Many small fixed-size objects (~160 bytes, Node-shaped)
//   - Each object has an attached array of child pointers (0-8 elements)
//   - Tree-shaped destruction (parent frees children)
//
// Three allocators tested:
//   A) ::operator new/delete (the CRT heap, what the compiler's own objects use)
//   B) PhormAllocator slab, non-bump (O(log B) deallocation, individual frees)
//   C) PhormAllocator slab, bump mode (O(1) alloc, no-op free)

using namespace std::chrono;

//==============================================================================
// Allocator A: ::operator new / delete (the CRT heap)
//==============================================================================

static BenchNode* build_new(std::mt19937& rng) {
    // Allocate a flat pool, then wire children randomly.
    BenchNode** pool = new BenchNode*[NUM_NODES];
    buildBenchGraph(rng, pool, []() { return new BenchNode(); },
                    [](uint32_t n) { return new BenchNode*[n]; });
    BenchNode* root = pool[0];
    delete[] pool;
    return root;
}

static void destroy_new(BenchNode* root, std::vector<BenchNode*>& seen) {
    collectBenchNodes(root, seen);
    for (BenchNode* n : seen) {
        delete[] n->children;
        delete n;
    }
}

//==============================================================================
// Allocator B/C: PhormAllocator slab (non-bump or bump)
//==============================================================================

static BenchNode* build_slab(std::mt19937& rng) {
    BenchNode** pool = (BenchNode**)phorm_allocator_alloc(sizeof(BenchNode*) * NUM_NODES);
    buildBenchGraph(rng, pool,
                    []() { return (BenchNode*)phorm_allocator_alloc(sizeof(BenchNode)); },
                    [](uint32_t n) {
                        return (BenchNode**)phorm_allocator_alloc(sizeof(BenchNode*) * n);
                    });
    BenchNode* root = pool[0];
    phorm_allocator_free(pool);
    return root;
}

static void destroy_slab(BenchNode* root, std::vector<BenchNode*>& seen) {
    collectBenchNodes(root, seen);
    for (BenchNode* n : seen) {
        phorm_allocator_free(n->children);
        phorm_allocator_free(n);
    }
}

//==============================================================================
// Timing helper
//==============================================================================

template<typename Build, typename Destroy>
double measure_us(Build build, Destroy destroy, int warmup, int iters) {
    std::vector<BenchNode*> seen;
    for (int i = 0; i < warmup; ++i) {
        std::mt19937 rng(0xC0FFEE + i);
        BenchNode* root = build(rng);
        destroy(root, seen);
    }
    auto t0 = high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        std::mt19937 rng(0xC0FFEE + i);
        BenchNode* root = build(rng);
        destroy(root, seen);
    }
    auto t1 = high_resolution_clock::now();
    return duration_cast<microseconds>(t1 - t0).count() / (double)iters;
}

// Build-only (no destroy) — isolates allocation cost from destruction cost.
template<typename Build, typename Destroy>
double measure_build_us(Build build, Destroy destroy, int warmup, int iters) {
    // Warmup includes destroy to keep memory pressure steady.
    std::vector<BenchNode*> seen;
    for (int i = 0; i < warmup; ++i) {
        std::mt19937 rng(0xC0FFEE + i);
        BenchNode* root = build(rng);
        destroy(root, seen);
    }
    // Build a batch WITHOUT destroying between iters — measures pure build cost.
    // Then destroy all at end (not timed).
    std::vector<BenchNode*> roots;
    roots.reserve(iters);
    auto t0 = high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        std::mt19937 rng(0xC0FFEE + i);
        roots.push_back(build(rng));
    }
    auto t1 = high_resolution_clock::now();
    for (BenchNode* r : roots) destroy(r, seen);
    return duration_cast<microseconds>(t1 - t0).count() / (double)iters;
}

//==============================================================================
// Benchmark
//==============================================================================

// `measure(build, destroy)` for A) new/delete, B) the slab, non-bump, and C) the slab in
// bump mode (no-op free), printed under `heading` with each slab's ratio to A.
template <typename Measure>
static void compareAllocators(const char* heading, Measure measure) {
    double timeA = measure(build_new, destroy_new);

    phorm_allocator_set_bump_mode(false);
    phorm_allocator_reset();
    double timeB = measure(build_slab, destroy_slab);
    phorm_allocator_reset();

    phorm_allocator_set_bump_mode(true);
    phorm_allocator_reset();
    double timeC = measure(build_slab, destroy_slab);
    phorm_allocator_set_bump_mode(false);
    phorm_allocator_reset();

    std::cout << heading << "\n";
    std::cout << "  A) new/delete         : " << timeA << " us\n";
    std::cout << "  B) slab (non-bump)    : " << timeB << " us  ("
              << (timeB / timeA) << "x vs A)\n";
    std::cout << "  C) slab (bump)        : " << timeC << " us  ("
              << (timeC / timeA) << "x vs A)\n\n";

    REQUIRE(timeA > 0);
}

TEST_CASE("Arena vs new/delete -- build+destroy", "[.benchmark][arena]") {
    constexpr int WARMUP = 5;
    constexpr int ITERS = 200;

    std::cout << "\n=== Arena vs new/delete benchmark ===\n";
    std::cout << "Workload: " << NUM_NODES << " BenchNodes (" << sizeof(BenchNode)
              << " B each) + child arrays, tree-shaped, " << ITERS << " iters\n\n";

    compareAllocators("Build + destroy (per iter):", [&](auto build, auto destroy) {
        return measure_us(build, destroy, WARMUP, ITERS);
    });
}

TEST_CASE("Arena vs new/delete -- build only", "[.benchmark][arena]") {
    constexpr int WARMUP = 5;
    constexpr int ITERS = 50;

    std::cout << "\n=== Arena vs new/delete -- build only (no destroy) ===\n";
    std::cout << "Workload: " << NUM_NODES << " BenchNodes, "
              << ITERS << " iters, destroy untimed\n\n";

    compareAllocators("Build only (per iter):", [&](auto build, auto destroy) {
        return measure_build_us(build, destroy, WARMUP, ITERS);
    });
}

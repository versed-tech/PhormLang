// run_umap_tu.cpp -- EXECUTION timing for the ported umap, matched against
// run_umap_tu.phorm. The umap twin of run_tu.cpp, same contract and same protocol.
//
// Separate from umap_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_umap.hpp and nothing else, or its number is mostly fixed
// cost. This one includes <chrono>/<cstdio> freely.
//
// THREE WORKLOADS:
//
//   lifecycle   -- the full exerciser in a loop. Allocation-dominated, and the two sides do
//                  NOT share an allocator, so this is NOT a codegen row.
//
//   lookup      -- probe a prebuilt map for keys that are PRESENT, no allocation in the timed
//                  region. THE codegen row: a hash, a mask, and a probe loop whose trip count
//                  depends on the Robin Hood layout.
//
//   lookup_miss -- the same probe for ABSENT keys, which walks to the first empty slot rather
//                  than stopping at a match, pricing the probe loop's other exit.
//
// Kept in lockstep with run_umap_tu.phorm: same types, same workloads, same order.
#include "exercise_umap.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

// Matches run_tu's TRAVERSE_LEN so the containers' hot-loop rows are comparable.
constexpr size_t MAP_LEN = 4096;
// Far outside the populated range, so every probe here is a genuine miss.
constexpr int MISS_BASE = 1000000;

using pbench::us_since;

}  // namespace

int main(int argc, char** argv) {
    const pbench::TuIters iters = pbench::parse_tu_iters(argc, argv, 200);
    const size_t n_lifecycle   = pbench::iters_for(iters, "lifecycle");
    const size_t n_lookup      = pbench::iters_for(iters, "lookup");
    const size_t n_lookup_miss = pbench::iters_for(iters, "lookup_miss");
    const size_t n_walk        = pbench::iters_for(iters, "walk");

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_umap<int, int>(0, 7, 11);
    double usA = us_since(t0);

    // Built OUTSIDE the timed regions on purpose: the probe rows exist to exclude allocation.
    pstd::umap<int, int> m;
    pstd::reserve(m, MAP_LEN * 2);
    for (size_t i = 0; i < MAP_LEN; ++i) {
        pstd::set(m, static_cast<int>(i), static_cast<int>(i) * 3);
    }

    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lookup; ++it) {
        for (size_t i = 0; i < MAP_LEN; ++i) {
            int out = 0;
            if (pstd::try_get(m, static_cast<int>(i), &out)) sum += static_cast<size_t>(out);
        }
    }
    double usB = us_since(t1);

    size_t misses = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lookup_miss; ++it) {
        for (size_t i = 0; i < MAP_LEN; ++i) {
            int out = 0;
            if (!pstd::try_get(m, MISS_BASE + static_cast<int>(i), &out)) ++misses;
        }
    }
    double usC = us_since(t2);

    // The traversal row, in lockstep with run_umap_tu.phorm: HOISTED sentinel and a `while`
    // with the step in the body, not end() in a for-condition. See run_omap_tu.cpp for why
    // that is load-bearing rather than cosmetic.
    size_t walked = 0;
    auto t3 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk; ++it) {
        auto itr = pstd::begin(m);
        auto stop = pstd::end(m);
        while (itr != stop) {
            walked += static_cast<size_t>(pstd::key(itr))
                    + static_cast<size_t>(*pstd::value(itr));
            pstd::advance(&itr);
        }
    }
    double usD = us_since(t3);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT lookup %.1f\n", usB);
    std::printf("BENCHRESULT lookup_miss %.1f\n", usC);
    std::printf("BENCHRESULT walk %.1f\n", usD);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM lookup %zu\n", sum);
    std::printf("CHECKSUM lookup_miss %zu\n", misses);
    std::printf("CHECKSUM walk %zu\n", walked);
    return 0;
}

// run_uset_tu.cpp -- EXECUTION timing for the ported uset, matched against
// run_uset_tu.phorm. The uset twin of run_tu.cpp, same contract and same protocol.
//
// Separate from uset_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_uset.hpp and nothing else, or its number is mostly fixed
// cost. This one includes <chrono>/<cstdio> freely.
//
// THREE WORKLOADS, the same shape as run_umap_tu because a set is PROBED rather than walked:
//
//   lifecycle   -- the full exerciser in a loop. Allocation-dominated and NOT a codegen row,
//                  the two sides not sharing an allocator.
//
//   lookup      -- probe a prebuilt set for PRESENT elements, no allocation in the timed
//                  region. THE codegen row, and worth measuring separately from umap's
//                  because an entry here is {hash, T} against the map's {hash, K, V}, so the
//                  probe touches fewer bytes per step.
//
//   lookup_miss -- the same probe for ABSENT elements, which walks to the first empty slot
//                  rather than stopping at a match.
//
// Kept in lockstep with run_uset_tu.phorm: same types, same workloads, same order.
#include "exercise_uset.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

// Matches run_tu's TRAVERSE_LEN so the containers' hot-loop rows are comparable.
constexpr size_t SET_LEN = 4096;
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

    pstd::Array<int> elems;
    for (size_t i = 0; i <= pbench::USET_N; ++i) pstd::push(elems, static_cast<int>(i));

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_uset<int>(elems);
    double usA = us_since(t0);

    // Built OUTSIDE the timed regions on purpose: the probe rows exist to exclude allocation.
    pstd::uset<int> s;
    pstd::reserve(s, SET_LEN * 2);
    for (size_t i = 0; i < SET_LEN; ++i) pstd::add(s, static_cast<int>(i));

    size_t hits = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lookup; ++it) {
        for (size_t i = 0; i < SET_LEN; ++i) {
            if (pstd::contains(s, static_cast<int>(i))) ++hits;
        }
    }
    double usB = us_since(t1);

    size_t misses = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lookup_miss; ++it) {
        for (size_t i = 0; i < SET_LEN; ++i) {
            if (!pstd::contains(s, MISS_BASE + static_cast<int>(i))) ++misses;
        }
    }
    double usC = us_since(t2);

    // In lockstep with run_uset_tu.phorm: HOISTED sentinel, `while` with the step in the
    // body. See run_omap_tu.cpp for why that is load-bearing.
    size_t walked = 0;
    auto t3 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk; ++it) {
        auto itr = pstd::begin(s);
        auto stop = pstd::end(s);
        while (itr != stop) {
            walked += static_cast<size_t>(pstd::elem(itr));
            pstd::advance(&itr);
        }
    }
    double usD = us_since(t3);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT lookup %.1f\n", usB);
    std::printf("BENCHRESULT lookup_miss %.1f\n", usC);
    std::printf("BENCHRESULT walk %.1f\n", usD);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM lookup %zu\n", hits);
    std::printf("CHECKSUM lookup_miss %zu\n", misses);
    std::printf("CHECKSUM walk %zu\n", walked);
    return 0;
}

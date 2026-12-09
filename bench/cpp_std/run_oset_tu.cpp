// run_oset_tu.cpp -- EXECUTION timing for the ported oset, matched against
// run_oset_tu.phorm. The oset twin of run_tu.cpp, same contract and same protocol.
//
// Separate from oset_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_oset.hpp and nothing else, or its number is mostly fixed
// cost. This one includes <chrono>/<cstdio> freely.
//
// THREE WORKLOADS, and they are NOT umap's: a tree is descended and walked, not probed.
//
//   lifecycle -- the full exerciser in a loop. Allocation-dominated (a node per split) and
//                NOT a codegen row, the two sides not sharing an allocator.
//
//   lookup    -- `contains` on PRESENT elements over a prebuilt tree, no allocation in the
//                timed region. THE codegen row: a binary search inside a node, then a pointer
//                hop to a child, per level -- a different access shape from a scaled load or
//                a masked probe.
//
//   walk      -- a full in-order traversal through the iterator, which exercises the explicit
//                ancestor stack rather than the descent.
//
// Kept in lockstep with run_oset_tu.phorm: same types, same workloads, same order.
#include "exercise_oset.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

// Matches run_tu's TRAVERSE_LEN so the containers' hot-loop rows are comparable.
constexpr size_t TREE_LEN = 4096;
// Coprime with TREE_LEN, so the build order is scrambled and splits go both ways.
constexpr size_t BUILD_STRIDE = 1237;

using pbench::us_since;

}  // namespace

int main(int argc, char** argv) {
    const pbench::TuIters iters = pbench::parse_tu_iters(argc, argv, 200);
    const size_t n_lifecycle     = pbench::iters_for(iters, "lifecycle");
    const size_t n_lookup        = pbench::iters_for(iters, "lookup");
    const size_t n_walk          = pbench::iters_for(iters, "walk");
    const size_t n_walk_cond     = pbench::iters_for(iters, "walk_cond");
    const size_t n_walk_for      = pbench::iters_for(iters, "walk_for");
    const size_t n_walk_for_cond = pbench::iters_for(iters, "walk_for_cond");

    pstd::Array<int> elems;
    for (size_t i = 0; i <= pbench::OSET_N; ++i) pstd::push(elems, static_cast<int>(i));

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_oset<int>(elems);
    double usA = us_since(t0);

    // Built OUTSIDE the timed regions on purpose: those rows exist to exclude allocation.
    pstd::oset<int> s;
    for (size_t i = 0; i < TREE_LEN; ++i) {
        pstd::add(s, static_cast<int>((i * BUILD_STRIDE) % TREE_LEN));
    }

    size_t hits = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lookup; ++it) {
        for (size_t i = 0; i < TREE_LEN; ++i) {
            if (pstd::contains(s, static_cast<int>(i))) ++hits;
        }
    }
    double usB = us_since(t1);

    // The 2x2, in lockstep with run_oset_tu.phorm. See run_omap_tu.cpp for why the sentinel
    // spelling and the loop form are separate axes and why both languages run all four.
    size_t walked = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk; ++it) {
        auto itr = pstd::begin(s);
        auto stop = pstd::end(s);
        while (itr != stop) {
            walked += static_cast<size_t>(pstd::elem(itr));
            pstd::advance(&itr);
        }
    }
    double usC = us_since(t2);

    size_t walked_c = 0;
    auto t3 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk_cond; ++it) {
        auto itr = pstd::begin(s);
        while (itr != pstd::end(s)) {
            walked_c += static_cast<size_t>(pstd::elem(itr));
            pstd::advance(&itr);
        }
    }
    double usD = us_since(t3);

    size_t walked_f = 0;
    auto t4 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk_for; ++it) {
        auto stop_f = pstd::end(s);
        for (auto itr = pstd::begin(s); itr != stop_f; pstd::advance(&itr)) {
            walked_f += static_cast<size_t>(pstd::elem(itr));
        }
    }
    double usE = us_since(t4);

    size_t walked_fc = 0;
    auto t5 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk_for_cond; ++it) {
        for (auto itr = pstd::begin(s); itr != pstd::end(s); pstd::advance(&itr)) {
            walked_fc += static_cast<size_t>(pstd::elem(itr));
        }
    }
    double usF = us_since(t5);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT lookup %.1f\n", usB);
    std::printf("BENCHRESULT walk %.1f\n", usC);
    std::printf("BENCHRESULT walk_cond %.1f\n", usD);
    std::printf("BENCHRESULT walk_for %.1f\n", usE);
    std::printf("BENCHRESULT walk_for_cond %.1f\n", usF);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM lookup %zu\n", hits);
    std::printf("CHECKSUM walk %zu\n", walked);
    std::printf("CHECKSUM walk_cond %zu\n", walked_c);
    std::printf("CHECKSUM walk_for %zu\n", walked_f);
    std::printf("CHECKSUM walk_for_cond %zu\n", walked_fc);
    return 0;
}

// run_omap_tu.cpp -- EXECUTION timing for the ported omap, matched against
// run_omap_tu.phorm. The omap twin of run_tu.cpp, same contract and same protocol.
//
// Separate from omap_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_omap.hpp and nothing else, or its number is mostly fixed
// cost. This one includes <chrono>/<cstdio> freely.
//
// THREE WORKLOADS, matching run_oset_tu because a tree is descended and walked, not probed:
//
//   lifecycle -- the full exerciser in a loop. Allocation-dominated and NOT a codegen row.
//
//   lookup    -- `try_get` on PRESENT keys over a prebuilt tree, no allocation in the timed
//                region. THE codegen row, and worth measuring against oset's because omap's
//                node carries a parallel VALUE array and so is much larger: fewer levels,
//                more bytes touched per level.
//
//   walk      -- a full in-order traversal reading BOTH key and value per step.
//
// Kept in lockstep with run_omap_tu.phorm: same types, same workloads, same order.
#include "exercise_omap.hpp"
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

    pstd::Array<int> ki;
    for (size_t i = 0; i <= pbench::OMAP_N; ++i) pstd::push(ki, static_cast<int>(i));

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_omap<int, int>(ki, 7, 11);
    double usA = us_since(t0);

    // Built OUTSIDE the timed regions on purpose: those rows exist to exclude allocation.
    pstd::omap<int, int> m;
    for (size_t i = 0; i < TREE_LEN; ++i) {
        int k = static_cast<int>((i * BUILD_STRIDE) % TREE_LEN);
        pstd::set(m, k, k * 3);
    }

    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lookup; ++it) {
        for (size_t i = 0; i < TREE_LEN; ++i) {
            int out = 0;
            if (pstd::try_get(m, static_cast<int>(i), &out)) sum += static_cast<size_t>(out);
        }
    }
    double usB = us_since(t1);

    // TWO WALK SHAPES ON TWO AXES, kept in lockstep with run_omap_tu.phorm, because
    // comparing Phorm's HOISTED sentinel against C++'s IN-CONDITION one would call the
    // difference codegen. They are not the same problem: a hoisted
    // `stop` is a named addressable local the compiler must prove invariant, while end() in
    // the condition is a fresh temporary that dies immediately and folds away. The second
    // axis, `while` with the step in the body against a C-style `for` with it in the latch,
    // is orthogonal and is measured so neither one confounds the other.
    //
    // The interesting number is whether a language's rows MOVE TOGETHER. Rows that differ
    // say the codegen depends on how the sentinel was spelled.
    size_t walked = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk; ++it) {
        auto itr = pstd::begin(m);
        auto stop = pstd::end(m);
        while (itr != stop) {
            walked += static_cast<size_t>(pstd::key(itr))
                    + static_cast<size_t>(*pstd::value(itr));
            pstd::advance(&itr);
        }
    }
    double usC = us_since(t2);

    size_t walked_c = 0;
    auto t3 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk_cond; ++it) {
        auto itr = pstd::begin(m);
        while (itr != pstd::end(m)) {
            walked_c += static_cast<size_t>(pstd::key(itr))
                      + static_cast<size_t>(*pstd::value(itr));
            pstd::advance(&itr);
        }
    }
    double usD = us_since(t3);

    size_t walked_f = 0;
    auto t4 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk_for; ++it) {
        auto stop_f = pstd::end(m);
        for (auto itr = pstd::begin(m); itr != stop_f; pstd::advance(&itr)) {
            walked_f += static_cast<size_t>(pstd::key(itr))
                      + static_cast<size_t>(*pstd::value(itr));
        }
    }
    double usE = us_since(t4);

    size_t walked_fc = 0;
    auto t5 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_walk_for_cond; ++it) {
        for (auto itr = pstd::begin(m); itr != pstd::end(m); pstd::advance(&itr)) {
            walked_fc += static_cast<size_t>(pstd::key(itr))
                       + static_cast<size_t>(*pstd::value(itr));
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
    std::printf("CHECKSUM lookup %zu\n", sum);
    std::printf("CHECKSUM walk %zu\n", walked);
    std::printf("CHECKSUM walk_cond %zu\n", walked_c);
    std::printf("CHECKSUM walk_for %zu\n", walked_f);
    std::printf("CHECKSUM walk_for_cond %zu\n", walked_fc);
    return 0;
}

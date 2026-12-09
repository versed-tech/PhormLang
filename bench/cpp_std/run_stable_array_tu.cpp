// run_stable_array_tu.cpp -- EXECUTION timing for the ported stable_array, matched against
// run_stable_array_tu.phorm. The stable_array twin of run_tu.cpp, same contract and protocol.
//
// Separate from stable_array_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_stable_array.hpp and nothing else, or its number is mostly
// fixed cost. This one includes <chrono>/<cstdio> freely.
//
// TWO WORKLOADS, NOT THREE, AND THE MISSING ONE IS `traverse_checked`:
//
//   lifecycle -- the full exerciser in a loop. Allocation-dominated, and the two sides do NOT
//                share an allocator, so this is NOT a codegen row.
//
//   traverse  -- a prebuilt stable_array walked end to end, no allocation in the timed region.
//                THE codegen row, and a different question from every other module's traverse.
//                Elsewhere indexing is a pointer add and the row asks whether the accessor
//                inlines. Here `at` decomposes the index into a shelf and a box -- a divide by
//                s0, an ilog2 (LZCNT), and two shifts -- so this row asks whether the compiler
//                can hoist and strength-reduce that ARITHMETIC out of a sequential walk.
//
// THERE IS NO UNCHECKED ACCESSOR TO MEASURE. stable_array's `operator[]` forwards to `at`,
// bounds check included, so a `traverse_checked` row would run identical code under a second
// name. Every other module's `operator[]` is the unchecked one, which is what makes the split
// meaningful there.
//
// 4096 ELEMENTS SPANS THREE SHELVES for a 4-byte element (s0 = 1024): the inline segment, then
// shelves 0, 1 and 2. A walk confined to one shelf would let the shelf index fold to a
// constant and measure nothing the array port does not already measure.
//
// Kept in lockstep with run_stable_array_tu.phorm: same element type, same workloads, same
// order.
// array.hpp for `Elem`'s own member, not for the container: stable_array owns raw shelves and
// never mentions Array. See stable_array_tu.cpp for why that differs from small_array.
#include "array.hpp"
#include "exercise_stable_array.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

struct Elem {
    int a;
    pstd::Array<int> tags;
    bool operator==(const Elem& o) const { return a == o.a; }
};

// Matches run_tu's TRAVERSE_LEN so the containers' traverse rows compare to each other.
constexpr size_t TRAVERSE_LEN = 4096;

using pbench::us_since;

}  // namespace

int main(int argc, char** argv) {
    const pbench::TuIters iters = pbench::parse_tu_iters(argc, argv, 200);
    const size_t n_lifecycle = pbench::iters_for(iters, "lifecycle");
    const size_t n_traverse  = pbench::iters_for(iters, "traverse");

    Elem a;
    a.a = 1;
    Elem b;
    b.a = 2;

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_stable_array<Elem, 4>(a, b);
    double usA = us_since(t0);

    // Built OUTSIDE the timed region on purpose: this row exists to exclude allocation.
    pstd::stable_array<Elem, 4> sa;
    for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
        Elem e;
        e.a = static_cast<int>(i);
        pstd::push(&sa, e);
    }
    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sum += static_cast<size_t>(pstd::at(&sa, i)->a);
        }
    }
    double usB = us_since(t1);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT traverse %.1f\n", usB);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM traverse %zu\n", sum);
    return 0;
}

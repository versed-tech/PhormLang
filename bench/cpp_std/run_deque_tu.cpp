// run_deque_tu.cpp -- EXECUTION timing for the ported deque, matched against
// run_deque_tu.phorm. The deque twin of run_tu.cpp, same contract and same protocol.
//
// Separate from deque_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_deque.hpp and nothing else, or its number is mostly
// fixed cost. This one includes <chrono>/<cstdio> freely: nothing here affects the timed
// region.
//
// TWO WORKLOADS:
//
//   lifecycle -- the full exerciser in a loop. Allocation-dominated, and the two sides do
//                NOT share an allocator (this file's deque.hpp calls std::malloc, while
//                deque.phorm reaches PhormAllocator in a Release build), so this row is
//                "container PLUS its allocator" and is NOT evidence about codegen.
//
//   traverse  -- a prebuilt deque walked element-wise, no allocation in the timed region.
//                THE codegen row for this container: every access goes through the two-level
//                map, so the body is an index split into block + offset and two dependent
//                loads rather than one scaled load.
//
// THERE IS NO UNCHECKED ROW, unlike run_tu: a deque has no unchecked accessor in either
// language (`at` range-checks, `operator[]` forwards to it), so the pair would be the same
// code twice.
//
// Kept in lockstep with run_deque_tu.phorm: same element type, same workloads, same order.
#include "exercise_deque.hpp"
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

// Matches run_tu's TRAVERSE_LEN so the two containers' traverse rows compare to each other.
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
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_deque<Elem>(a, b);
    double usA = us_since(t0);

    // Built OUTSIDE the timed region on purpose: this row exists to exclude allocation.
    pstd::deque<Elem> d;
    for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
        Elem e;
        e.a = static_cast<int>(i);
        pstd::push_back(&d, e);
    }
    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sum += static_cast<size_t>(pstd::at(&d, i)->a);
        }
    }
    double usB = us_since(t1);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT traverse %.1f\n", usB);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM traverse %zu\n", sum);
    return 0;
}

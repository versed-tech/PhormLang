// run_small_array_tu.cpp -- EXECUTION timing for the ported small_array, matched against
// run_small_array_tu.phorm. The small_array twin of run_tu.cpp, same contract and protocol.
//
// Separate from small_array_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_small_array.hpp and nothing else, or its number is
// mostly fixed cost. This one includes <chrono>/<cstdio> freely.
//
// THREE WORKLOADS:
//
//   lifecycle        -- the full exerciser in a loop. Allocation-dominated, and the two
//                       sides do NOT share an allocator, so this is NOT a codegen row.
//
//   traverse         -- a prebuilt small_array walked through the UNCHECKED `operator[]`.
//                       THE codegen row: the two representations are overlaid in a union and
//                       the live arm is known only from a tag bit, so every access funnels
//                       through a BRANCHING `data()`, and whether that branch hoists out of
//                       the loop is the whole question.
//
//   traverse_checked -- the same walk through the range-checking `at`, its own row so it
//                       isolates one difference at a time.
//
// N IS DELIBERATELY SMALLER THAN THE ELEMENT COUNT: small_array<Elem, 4> holding 4096
// elements sits on its HEAP arm, so `data()` takes the spilled branch.
//
// Kept in lockstep with run_small_array_tu.phorm: same element type, same workloads, same
// order.
#include "exercise_small_array.hpp"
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
    const size_t n_lifecycle        = pbench::iters_for(iters, "lifecycle");
    const size_t n_traverse         = pbench::iters_for(iters, "traverse");
    const size_t n_traverse_checked = pbench::iters_for(iters, "traverse_checked");

    Elem a;
    a.a = 1;
    Elem b;
    b.a = 2;

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_small_array<Elem, 4>(a, b);
    double usA = us_since(t0);

    // Built OUTSIDE the timed region on purpose: this row exists to exclude allocation.
    pstd::small_array<Elem, 4> sa;
    for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
        Elem e;
        e.a = static_cast<int>(i);
        pstd::push(&sa, e);
    }
    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sum += static_cast<size_t>(sa[i]->a);
        }
    }
    double usB = us_since(t1);

    size_t sumc = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse_checked; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sumc += static_cast<size_t>(pstd::at(&sa, i)->a);
        }
    }
    double usC = us_since(t2);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT traverse %.1f\n", usB);
    std::printf("BENCHRESULT traverse_checked %.1f\n", usC);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM traverse %zu\n", sum);
    std::printf("CHECKSUM traverse_checked %zu\n", sumc);
    return 0;
}

// run_tu.cpp -- EXECUTION timing for the ported container, matched against run_tu.phorm.
//
// Separate from array_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise.hpp and nothing else, or its number is mostly fixed
// cost. This one includes <chrono>/<cstdio> freely: nothing here affects the timed region.
//
// ONE element type, not N -- execution speed does not depend on how many distinct types were
// instantiated, so a type-count axis here would add cost and answer nothing.
//
// TWO WORKLOADS, because one number cannot answer the question:
//
//   lifecycle -- the full exerciser in a loop. Allocation-dominated, and the two sides do
//                NOT share an allocator: this file's array.hpp calls std::malloc/std::realloc
//                while array.phorm's `alloc`/`realloc` reach PhormAllocator in a Release build.
//                That row is "container implementation PLUS its allocator", not codegen.
//
//   traverse  -- a prebuilt array walked element-wise, with NO allocation inside the timed
//                region. That is the row that isolates codegen, and the one to read when
//                asking what an -O2 bought.
//
// Emits the bench's existing BENCHRESULT / CHECKSUM protocol so pipeline's harvesters read it
// unchanged and the checksums cross-check that both languages computed the same thing.
//
// Kept in lockstep with run_tu.phorm: same element type, same workloads, same order.
#include "exercise.hpp"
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

// Long enough to leave L1 (4096 * 16 bytes) so the traverse row is not purely a
// cache-resident register dance, short enough to stay in L2.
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
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise<Elem>(a, b);
    double usA = us_since(t0);

    // Built OUTSIDE the timed region on purpose: this row exists to exclude allocation.
    pstd::Array<Elem> arr;
    for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
        Elem e;
        e.a = static_cast<int>(i);
        pstd::push(arr, e);
    }
    // UNCHECKED indexing, matching run_tu.phorm's `arr[i]`. This port has no operator[], so
    // raw `.ptr[i]` is the like-for-like pair: Phorm's operator[] compiles its bounds check
    // out by default, and this has none either.
    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sum += static_cast<size_t>(arr.ptr[i].a);
        }
    }
    double usB = us_since(t1);

    // CHECKED indexing, its own row. Both languages bounds-check here, so it isolates ONE
    // difference: gcc and clang inline this checked `at` (their cost models discount the
    // cold panic path) and Phorm's inliner declines, paying a call per element.
    size_t sumc = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse_checked; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sumc += static_cast<size_t>(pstd::at(arr, i)->a);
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

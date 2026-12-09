// run_ring_array_tu.cpp -- EXECUTION timing for the ported ring_array, matched against
// run_ring_array_tu.phorm. The ring_array twin of run_tu.cpp, same contract and protocol.
//
// Separate from ring_array_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_ring_array.hpp and nothing else, or its number is mostly
// fixed cost. This one includes <chrono>/<cstdio> freely.
//
// THREE WORKLOADS:
//
//   lifecycle        -- the full exerciser in a loop. Allocation-dominated, and the two sides
//                       do NOT share an allocator, so this is NOT a codegen row.
//
//   traverse         -- a prebuilt ring walked through the UNCHECKED operator[]. THE codegen
//                       row. The access is `begin(buf) + ((head + i) & (cap - 1))`, so the
//                       question is whether the mask and the two loads hoist: `head` and `cap`
//                       are loop-invariant, and an `and` against a loop-invariant mask is the
//                       cheapest possible wrap.
//
//   traverse_checked -- the same walk through the range-checking `at`, its own row so it
//                       isolates one difference at a time.
//
// THE RING IS LEFT WRAPPED FOR THE WALK. It is filled with push_front for the first quarter
// and push_back for the rest, so head is not 0 and the walk crosses the wrap point. A ring
// built only with push_back would sit at head 0, where `(0 + i) & mask` is trivially `i` for
// every i below capacity -- which would measure a plain array and quietly call it a ring.
//
// Kept in lockstep with run_ring_array_tu.phorm: same element type, same workloads, same
// order.
#include "exercise_ring_array.hpp"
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

// How much of the fill goes to the FRONT, leaving the ring wrapped for the walk. Named here
// only to stay parallel with the Phorm twin, where it HAS to be named: a range-for start that
// opens with `(` parses as a C-style loop init there.
constexpr size_t FRONT_FILL = TRAVERSE_LEN / 4;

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
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_ring_array<Elem>(a, b);
    double usA = us_since(t0);

    // Built OUTSIDE the timed region on purpose: this row exists to exclude allocation.
    // A quarter pushed to the FRONT so the ring stays wrapped -- see the header comment.
    pstd::ring_array<Elem> r;
    pstd::reserve(&r, TRAVERSE_LEN);
    for (size_t i = 0; i < FRONT_FILL; ++i) {
        Elem e;
        e.a = static_cast<int>(i);
        pstd::push_front(&r, e);
    }
    for (size_t i = FRONT_FILL; i < TRAVERSE_LEN; ++i) {
        Elem e;
        e.a = static_cast<int>(i);
        pstd::push_back(&r, e);
    }

    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sum += static_cast<size_t>(r[i]->a);
        }
    }
    double usB = us_since(t1);

    size_t sumc = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse_checked; ++it) {
        for (size_t i = 0; i < TRAVERSE_LEN; ++i) {
            sumc += static_cast<size_t>(pstd::at(&r, i)->a);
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

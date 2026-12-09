// run_priority_queue_tu.cpp -- EXECUTION timing for the ported priority_queue, matched against
// run_priority_queue_tu.phorm. Same contract and protocol as run_tu.cpp.
//
// Separate from priority_queue_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_priority_queue.hpp and nothing else, or its number is
// mostly fixed cost. This one includes <chrono>/<cstdio> freely.
//
// THREE WORKLOADS, and none of them is a `traverse`:
//
//   lifecycle -- the full exerciser in a loop. Allocation-dominated, and the two sides do NOT
//                share an allocator, so this is NOT a codegen row.
//
//   push      -- n pushes into a RESERVED queue, so the timed region allocates nothing. Each
//                push is one array append plus a sift-up, and a sift-up is a loop of
//                COMPARISONS, which for this container means a loop of INDIRECT CALLS through
//                the stored closure.
//
//   pop       -- n pops from a prebuilt heap. The sift-down half, and the more comparison-heavy
//                one: _heap_adjust_c walks the hole to the bottom at one comparison per level
//                and then sifts back up.
//
// THERE IS NO `traverse` ROW because a heap has no traversal order worth walking: reading the
// backing array in index order is reading an Array<T>, which run_tu already measures.
//
// THE COMPARATOR IS THE POINT. Both sides store it as a VALUE (a closure with a heap
// environment), not as a template parameter, so every comparison is an indirect call on both
// sides. std::priority_queue takes its comparator as a TYPE and inlines the comparison away;
// porting it that way would have handed this column an inlined integer compare where Phorm
// performs a call. See priority_queue.hpp.
//
// Kept in lockstep with run_priority_queue_tu.phorm: same element type, same workloads, same
// order.
#include "exercise_priority_queue.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

// Matches run_tu's element count so the containers' rows stay comparable.
constexpr size_t HEAP_N = 4096;

using pbench::us_since;

}  // namespace

int main(int argc, char** argv) {
    const pbench::TuIters iters = pbench::parse_tu_iters(argc, argv, 200);
    const size_t n_lifecycle = pbench::iters_for(iters, "lifecycle");
    const size_t n_push      = pbench::iters_for(iters, "push");
    const size_t n_pop       = pbench::iters_for(iters, "pop");

    // The element ladder the exerciser wants: 64 distinct values in increasing order.
    pstd::Array<int> elems;
    for (size_t i = 0; i < pbench::PQ_N; ++i) pstd::push(elems, static_cast<int>(i));

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_priority_queue(elems);
    double usA = us_since(t0);

    // Scrambled input, built OUTSIDE the timed regions: a stride coprime with HEAP_N visits
    // every value once, so the sift paths are driven in both directions rather than pushing an
    // already-sorted run.
    pstd::Array<int> vals;
    for (size_t i = 0; i < HEAP_N; ++i) {
        pstd::push(vals, static_cast<int>((i * 1027) % HEAP_N));
    }

    // PUSH: reserved up front so the timed region allocates nothing.
    size_t pushSum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_push; ++it) {
        pstd::priority_queue<int> pq = pstd::priority_queue<int>();
        pstd::reserve(&pq, HEAP_N);
        for (size_t i = 0; i < HEAP_N; ++i) pstd::push(&pq, vals.ptr[i]);
        pushSum += pstd::len(&pq);
    }
    double usB = us_since(t1);

    // POP: the heap is rebuilt outside the clock each round, and only the draining is timed.
    size_t popSum = 0;
    double rebuildUs = 0.0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_pop; ++it) {
        auto tr = std::chrono::steady_clock::now();
        pstd::priority_queue<int> pq(vals);   // Floyd, O(n), outside the count
        rebuildUs += us_since(tr);
        for (size_t i = 0; i < HEAP_N; ++i) {
            popSum += static_cast<size_t>(*pstd::top(&pq));
            pstd::pop(&pq);
        }
    }
    double usC = us_since(t2) - rebuildUs;

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT push %.1f\n", usB);
    std::printf("BENCHRESULT pop %.1f\n", usC);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM push %zu\n", pushSum);
    std::printf("CHECKSUM pop %zu\n", popSum);
    return 0;
}

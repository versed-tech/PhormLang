// run_span_tu.cpp -- EXECUTION timing for the ported span, matched against
// run_span_tu.phorm. The span twin of run_tu.cpp, same contract and same protocol.
//
// TWO WORKLOADS, because a span has nothing else to measure:
//
//   lifecycle -- the full exerciser in a loop. DO NOT COMPARE THIS ROW ACROSS LANGUAGES: it
//                is the one lifecycle row in the corpus this side can CONSTANT-FOLD. Every
//                other module's allocates, which defeats folding; a span allocates nothing
//                and the exerciser is pure with a loop-invariant argument, so clang computes
//                it at compile time -- 0.3 us for 200 iterations of a 338-step body. The
//                checksums still agree because folding gets the right answer, just early.
//
//   traverse  -- a full walk through `operator[]`, the write path. THE codegen row: with no
//                allocation, no growth policy and no cleanup anywhere, this isolates pure
//                index-and-load codegen more cleanly than any other module can.
//
// Kept in lockstep with run_span_tu.phorm: same types, same workloads, same order.
#include "exercise_span.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

// Matches run_tu's TRAVERSE_LEN so the containers' hot-loop rows are comparable.
constexpr size_t VIEW_LEN = 4096;

using pbench::us_since;

}  // namespace

int main(int argc, char** argv) {
    const pbench::TuIters iters = pbench::parse_tu_iters(argc, argv, 200);
    const size_t n_lifecycle = pbench::iters_for(iters, "lifecycle");
    const size_t n_traverse  = pbench::iters_for(iters, "traverse");

    pstd::Array<int> small;
    for (size_t i = 0; i < pbench::SPAN_N; ++i) pstd::push(small, static_cast<int>(i));

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) acc += pbench::exercise_span<int>(small);
    double usA = us_since(t0);

    // Built OUTSIDE the timed region: the traverse row exists to exclude allocation, and a
    // span cannot allocate anyway.
    pstd::Array<int> backing;
    for (size_t i = 0; i < VIEW_LEN; ++i) pstd::push(backing, static_cast<int>(i));
    pstd::span<int> sp(backing);

    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_traverse; ++it) {
        for (size_t i = 0; i < VIEW_LEN; ++i) sum += static_cast<size_t>(*sp[i]);
    }
    double usB = us_since(t1);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT traverse %.1f\n", usB);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM traverse %zu\n", sum);
    return 0;
}

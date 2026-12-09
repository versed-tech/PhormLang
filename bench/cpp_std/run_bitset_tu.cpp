// run_bitset_tu.cpp -- EXECUTION timing for the ported bitset, matched against
// run_bitset_tu.phorm. The bitset twin of run_tu.cpp, same contract and protocol.
//
// Separate from bitset_tu.cpp because the two measurements want opposite things. The
// compile-time TU includes exercise_bitset.hpp and nothing else, or its number is mostly
// fixed cost. This one includes <chrono>/<cstdio> freely.
//
// THE WORKLOADS DIFFER FROM THE OTHER THREE CONTAINERS, because a bitset has no elements to
// walk. Its characteristic hot loops are the WORD SCAN and the membership probe.
//
//   lifecycle -- the two exercisers in a loop. Allocation-dominated for the growing half,
//                and the two sides do NOT share an allocator, so NOT a codegen row.
//
//   scan      -- walk every member with find_first/find_next. THE codegen row: both sides
//                walk WORDS, so a zero word skips 64 absentees with one compare and a
//                non-zero one resolves to its lowest member with a single TZCNT. A direct
//                test of std::countr_zero here against Phorm's ctz lowering there.
//
//   probe     -- `contains` across the whole index range. The branch-heavy counterpart: one
//                shift, one mask, one test per probe, no scanning.
//
// THE SET IS DELIBERATELY SPARSE (every 7th bit): a dense set never exercises the word-skip
// path, an empty one never exercises the resolve path.
//
// Kept in lockstep with run_bitset_tu.phorm: same shape, same workloads, same order.
#include "exercise_bitset.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

// 4096 bits = 64 words, matching run_tu's TRAVERSE_LEN so the scan covers a comparable span.
constexpr size_t BITS = 4096;
constexpr size_t STRIDE = 7;

using pbench::us_since;

}  // namespace

int main(int argc, char** argv) {
    const pbench::TuIters iters = pbench::parse_tu_iters(argc, argv, 200);
    const size_t n_lifecycle = pbench::iters_for(iters, "lifecycle");
    const size_t n_scan      = pbench::iters_for(iters, "scan");
    const size_t n_probe     = pbench::iters_for(iters, "probe");

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) {
        acc += pbench::exercise_bitset<128>();
        acc += pbench::exercise_bitset_dyn();
    }
    double usA = us_since(t0);

    // Built OUTSIDE the timed region on purpose: these rows exist to exclude allocation.
    pstd::bitset b;
    pstd::reserve_bits(&b, BITS);
    for (size_t k = 0; k < BITS; k += STRIDE) pstd::add(&b, k);

    size_t sum = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_scan; ++it) {
        size_t i = pstd::find_first(&b);
        while (i != pstd::BITSET_NPOS) {
            sum += i;
            i = pstd::find_next(&b, i);
        }
    }
    double usB = us_since(t1);

    size_t hits = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_probe; ++it) {
        for (size_t i = 0; i < BITS; ++i) {
            if (pstd::contains(&b, i)) ++hits;
        }
    }
    double usC = us_since(t2);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT scan %.1f\n", usB);
    std::printf("BENCHRESULT probe %.1f\n", usC);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM scan %zu\n", sum);
    std::printf("CHECKSUM probe %zu\n", hits);
    return 0;
}

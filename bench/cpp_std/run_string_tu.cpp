// run_string_tu.cpp -- EXECUTION timing for the ported string, matched against
// run_string_tu.phorm. Same contract and protocol as run_tu.cpp.
//
// Separate from string_tu.cpp because the two measurements want opposite things. The compile-time
// TU includes exercise_string.hpp and nothing else; this one includes <chrono>/<cstdio> freely.
//
// FOUR WORKLOADS, each isolating ONE thing:
//
//   lifecycle -- both exerciser bodies in a loop. Allocation-dominated, and the two sides do NOT
//                share an allocator, so this is NOT a codegen row.
//   search    -- `find` over a prebuilt heap-backed haystack with a LONG needle, so every call
//                takes the Boyer-Moore-Horspool arm. THE codegen row: a memcmp plus a
//                table-indexed skip per step, no allocation in the timed region.
//   sso       -- construct/destroy SHORT strings in a loop. The SSO arm allocates NOTHING on
//                either side, so this is the one row with no allocator component at all.
//   build     -- append from empty across the SSO boundary into the heap every iteration: the
//                growth path, kept separate so it is not averaged into `lifecycle`.
//
// Kept in lockstep with run_string_tu.phorm: same workloads, same order, same sizes.
#include "exercise_string.hpp"
#include "timer.hpp"
#include "tu_iters.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr size_t HAY_REPS = 64;

using pbench::us_since;

}  // namespace

int main(int argc, char** argv) {
    using namespace pstd;
    const pbench::TuIters iters = pbench::parse_tu_iters(argc, argv, 200);
    const size_t n_lifecycle   = pbench::iters_for(iters, "lifecycle");
    const size_t n_search      = pbench::iters_for(iters, "search");
    const size_t n_sso         = pbench::iters_for(iters, "sso");
    const size_t n_build       = pbench::iters_for(iters, "build");
    const size_t n_sv_traverse = pbench::iters_for(iters, "sv_traverse");

    size_t acc = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_lifecycle; ++it) {
        acc += pbench::exercise_string();
        acc += pbench::exercise_string_view();
    }
    double usA = us_since(t0);

    // Built OUTSIDE the timed region: this row exists to exclude allocation.
    //
    // THE MARKER IS AT THE END, deliberately: a match at offset 35 of 2816 would end BMH almost
    // immediately and the row would measure nothing. Only a match at the very end forces the
    // full skip-loop scan.
    pstring hay("");
    for (size_t i = 0; i < HAY_REPS; ++i) {
        append(&hay, pstring("the quick brown fox jumps over the lazy dog "));
    }
    append(&hay, pstring("ZQX-unique-marker-XQZ"));
    pstring needle("ZQX-unique-marker-XQZ");   // 21 bytes -> the BMH arm, not the memchr arm

    // THE START OFFSET VARIES WITH THE ITERATION so the call is not loop-invariant -- otherwise a
    // compiler that hoists it measures one search and one that does not measures `iters` of them,
    // which is a difference between compilers rather than between codegen for the search.
    size_t hits = 0;
    auto t1 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_search; ++it) {
        size_t at = find(hay, needle, it & 3);
        if (at != NPOS) hits += at;
    }
    double usB = us_since(t1);

    // SSO only: no allocation on either side, so this is pure codegen.
    size_t ssoAcc = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_sso; ++it) {
        pstring a("short");
        pstring b("0123456789abcd");          // exactly SSO_MAX
        ssoAcc += len(a) + len(b);
        ssoAcc += (charAt(b, 13) == 'd') ? 1u : 0u;
    }
    double usC = us_since(t2);

    // Growth: from empty across the SSO boundary into the heap, every iteration.
    size_t buildAcc = 0;
    auto t3 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_build; ++it) {
        pstring acc2("");
        for (size_t k = 0; k < 8; ++k) append(&acc2, pstring("abcdef"));
        buildAcc += len(acc2);
    }
    double usD = us_since(t3);

    // STRING_VIEW ELEMENT WALK, in lockstep with run_string_tu.phorm. The three rows above
    // all take `pstring`, which is a cleanup type and so already passed by reference on both
    // sides; only a 16-byte cleanup-free view can show the receiver-convention difference.
    // View built outside the timed region, `charAt` as the accessor.
    // Bound HOISTED, in lockstep with run_string_tu.phorm: `i < len(sv)` puts a
    // receiver pass in the loop condition, which measures the accessor twice per
    // element and confounds the row with the convention it exists to compare.
    pstd::pstring_view sv = pstd::pstring_view(hay);
    size_t svLen = pstd::len(sv);
    size_t svAcc = 0;
    auto t4 = std::chrono::steady_clock::now();
    for (size_t it = 0; it < n_sv_traverse; ++it) {
        for (size_t i = 0; i < svLen; ++i) {
            svAcc += static_cast<size_t>(pstd::charAt(sv, i));
        }
    }
    double usE = us_since(t4);

    std::printf("BENCHRESULT lifecycle %.1f\n", usA);
    std::printf("BENCHRESULT search %.1f\n", usB);
    std::printf("BENCHRESULT sso %.1f\n", usC);
    std::printf("BENCHRESULT build %.1f\n", usD);
    std::printf("BENCHRESULT sv_traverse %.1f\n", usE);
    std::printf("CHECKSUM lifecycle %zu\n", acc);
    std::printf("CHECKSUM search %zu\n", hits);
    std::printf("CHECKSUM sso %zu\n", ssoAcc);
    std::printf("CHECKSUM build %zu\n", buildAcc);
    std::printf("CHECKSUM sv_traverse %zu\n", svAcc);
    return 0;
}

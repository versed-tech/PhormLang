// Full loop unrolling -- structural regression for the NESTED full-unroll
// fixed point.
//
// recognizeUnrollableLoop only accepts innermost loops, so a nest's outer loop
// is a full-unroll candidate ONLY after its inner loop is unrolled away. The
// fixed-point driver re-analyzes between rounds so the now-innermost outer loop
// re-qualifies; the enabling recognizer step is resolveCopyExtPhi collapsing the
// trivial guard-merge phi the inner unroll leaves on the outer IV (so the outer
// loop is affine-recognizable BEFORE CopyProp cleans it up). This test pins that
// a 2-deep constant-trip nest is FULLY flattened (both loops gone), not just the
// inner loop.
//
// Runs the full O2 pipeline on one function in isolation with `full-unroll`
// on or off and counts surviving loops. The flag is ModuleOutput (toggling
// re-fingerprints pmods), so the sources import nothing -- same safety rule as
// test_loop_deletion.cpp.

#include <platphorm/flag_registry.h>

#include <transphorm/ir_core.h>
#include <transphorm/phorm_runtime.h>    // optLevelToConfig

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>     // runPipeline, PipelineConfig

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

// Compile `fn`, run the full O2 pipeline in isolation with full-unroll forced
// on/off, and report the number of surviving recognized loops.
int loopsAfterFullUnroll(Runtime& rt, const char* src, const char* fn) {
    auto cfg = buildCFGForFunction(rt, src, fn);   // parse + CFG only (no module load)
    if (!cfg || !cfg->function) return -1;
    const PipelineConfig config = optLevelToConfig(OptLevel::O2);
    // NO FlagOverride: `full-unroll` is read into a function-local static, so the
    // value latches on the first read in the process and an override afterwards is
    // inert. The gate supplies it from the environment instead.
    runPipeline(rt.callables, *cfg, config);
    return static_cast<int>(cfg->loops.size());
}

// A 2-deep constant-trip nest with a reduction. `int(i)`/`int(j)` narrow the
// size_t range-for IVs -- the shape whose outer IV threads through the inner
// loop (the case the fixed point + trivial-phi collapse handle).
const char* kNest = R"(
function f() -> int {
    int s = 0;
    for 0..4 : i { for 0..4 : j { s = s + int(i) * 4 + int(j); } }
    return s;
}
function main() -> int { return 0; }
)";

// A loop of a constant trip of ONE is straight-line code: the body once, no back edge. A gate
// refusing every trip under 2 would send the loop to the partial unroller, which keeps it as a
// loop and a remainder loop. A generic over a block operator gives every one-unknown block this loop
// (`(i + 1) - i`), twice a block, in a Gauss-Seidel sweep's dependency chain.
static const char* const kTripOne = R"(
function g(double* x, const double* y, i64 n) -> void {
    for 0..n : i {
        const i64 lo = i;
        for 0..(i + 1) - lo : k { x[lo + k] += y[lo + k]; }
    }
}
function main() -> int { return 0; }
)";

// The trip-one loop is the inner one, so flattened no loop is left inside another. Counting
// loops would not say it: with the inner loop gone the outer one vectorizes, into several.
TEST_CASE("full-unroll: a constant trip of one leaves no loop", "[unroll][full-unroll]") {
    if (g_testOptLevel != OptLevel::O2) return;   // full unroll needs rotation, O2-gated
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kTripOne, "g");
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    size_t nested = 0;
    for (auto& L : cfg->loops)
        if (L->parent) ++nested;
    CHECK(nested == 0);
}

// HIDDEN and SPLIT for the same reason as test_loop_deletion.cpp: an on-vs-off
// comparison made by two calls in one process is, with a latched static flag, a
// comparison of one configuration with itself. Each half asserts only what its own process can see, and the gate supplies the flag from
// the environment. Full unroll is O2-only (it needs rotation, which is O2-gated),
// so the gate passes -O2.
TEST_CASE("full-unroll: without it, both nest loops survive (needs PHORM_FULL_UNROLL=0)",
          "[.full-unroll-off]") {
    requireLegFlag("full-unroll", 0, "full-unroll-off");
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    CHECK(loopsAfterFullUnroll(rt, kNest, "f") >= 2);
}

TEST_CASE("full-unroll: a 2-deep constant-trip nest is fully flattened (needs PHORM_FULL_UNROLL=1)",
          "[.full-unroll-on]") {
    requireLegFlag("full-unroll", 1, "full-unroll-on");
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    CHECK(loopsAfterFullUnroll(rt, kNest, "f") == 0);   // the nested fixed point flattens BOTH
}

// bench nested_ct: the constant nest unrolls and reassociates to 2016, leaving the outer
// accumulator as one `lea acc, [acc + k + 2016]` per iteration. The degree-2 recurrence
// recognizer has to read that LEA as an add chain to close the outer loop to
// 2016*n + n*(n-1)/2 (clang's form); reading only ADD it would keep a 1-cycle-per-k loop.
static const char* const kNestedCtFn = R"(
function f(int iters) -> i64 {
    i64 acc = i64(0);
    int k = 0;
    while (k < iters) {
        int s = 0;
        for 0..8 : i { for 0..8 : j { s = s + int(i) * 8 + int(j); } }
        acc = acc + i64(s) + i64(k);
        ++k;
    }
    return acc;
})";
static const std::string kNestedCt = std::string(kNestedCtFn) + R"(
function main() -> int { return 0; }
)";

TEST_CASE("full-unroll: nested_ct's outer accumulator closes to its formula (needs PHORM_FULL_UNROLL=1)",
          "[.full-unroll-on]") {
    requireLegFlag("full-unroll", 1, "full-unroll-on");
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    CHECK(loopsAfterFullUnroll(rt, kNestedCt.c_str(), "f") == 0);   // inner nest flattened, outer closed
}

TEST_CASE("full-unroll: nested_ct's closed form keeps the value", "[unroll][scev][exec]") {
    Runtime rt;
    const std::string src = std::string(kNestedCtFn) + R"(
        // 2016*1000 + 1000*999/2 = 2515500; 0 iterations is 0. Each result minus its
        // expected value, so a correct run returns 0.
        function main() -> int { return int(f(1000) - i64(2515500)) + int(f(0)); }
    )";
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// Correctness at every opt level (independent of the structural O2 claim): the
// fully-unrolled nest must compute the same value as the rolled loop.
//   sum_{i=0}^{3} sum_{j=0}^{3} (i*4 + j) = sum_i (4*(4i) + 6) = 16*(0+1+2+3) + 24 = 120.
TEST_CASE("full-unroll: nested flatten preserves the result", "[unroll][full-unroll][exec]") {
    Runtime rt;
    const char* src = R"(
        function f() -> int {
            int s = 0;
            for 0..4 : i { for 0..4 : j { s = s + int(i) * 4 + int(j); } }
            return s;
        }
        function main() -> int { return f(); }
    )";
    // No FlagOverride: it would be inert (latched static), and this case does not
    // need one -- 120 is the answer whether the nest is flattened or rolled, which
    // is the whole point of an exec check.
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 120);
}

// A 64-lane float accumulator (blas `reduce`'s shape at eight ymm) is flattened, so its buffer
// becomes registers. A gate charging each copy for the accumulator's load and store and for
// the latch's `cmp iv, trip`, all of which go once the loop is flat (the late SRA takes the
// buffer; the compare folds with its branch), counts 64 x 9 = 576 over a budget of 512: the
// loop stays, `s[k]` keeps a variable index, and every lane lives in memory.
TEST_CASE("full unroll: a lane loop over a local accumulator buffer is flattened, the buffer registers",
          "[unroll][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // full unroll and SRA run at -O2
    const std::string src =
        laneDotSource("dot64f", "float", 64, "", LaneExit::Tree) + laneDotMain("dot64f", "float");
    const std::string fn = functionAsm(asmOfZeroExit(src), "dot64f@");
    INFO(fn);
    REQUIRE(!fn.empty());
    // 64 lanes: eight ymm products, or four zmm at 512 bits.
    CHECK(vectorProductsIn(fn, "ps") >= static_cast<size_t>(64 / targetLanes(4)));
    CHECK(countOf(fn, "movss [") == 0);
}

// The same flattening when each lane's terms pass through a conversion to the accumulator's
// type, as blas `reduce` writes them (`A(x[i])`, here float to float): every one is a register
// copy, four a lane, and charged as instructions they make 64 x 11 = 704 over 512, though
// copy propagation removes them (gcc's estimate_num_insns charges an SSA copy nothing). And the
// buffer's address reaches the loop through a copy made outside it, which the local-buffer
// credit must follow.
TEST_CASE("full unroll: a lane loop whose terms are converted copies is still flattened", "[unroll][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // full unroll and SRA run at -O2
    const std::string src = R"(
        #noinline function dotc(i64 n, const float* x, const float* y) -> float {
            float<64> s;
            const i64 lanes = 64;
            const i64 m = n - n % lanes;
            i64 i = 0;
            while (i < m) {
                for 0..lanes : k { s[k] += float(x[i + k]) * float(y[i + k]); }
                i += lanes;
            }
            float sum = 0.0;
            for 0..lanes : k { sum += s[k]; }
            for m..n : j { sum += x[j] * y[j]; }
            return sum;
        }
    )" + laneDotMain("dotc", "float");
    const std::string fn = functionAsm(asmOfZeroExit(src), "dotc@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(vectorProductsIn(fn, "ps") >= static_cast<size_t>(64 / targetLanes(4)));
}

// A loop partially unrolled because its full unroll was over budget (here a 13-element string
// array's constant conversion loop: 13 copies of the body, 260 over 256) is not fully unrolled
// after all by the nested rounds, though its bound is a constant: the full unroll took the
// copies' loop, entered through the partial unroll's guard and left through its latch into the
// remainder, and the latch kept no exit (json_derive_selftest -O2, an invalid free in
// __phorm_init). The 2-element array's loop, fully unrolled first, is what starts the rounds.
TEST_CASE("full unroll: the nested rounds leave a partially unrolled loop alone", "[unroll][full-unroll][exec]") {
    auto result = Runtime().run(R"(
        import array;
        import string;
        const string[] PAIR = ["a", "s"];
        const string[] KEYS = ["width", "scale", "on", "small", "big", "count", "mode", "cell", "cells", "maybe",
                               "trio", "tally", "extra"];
        function main() -> int {
            if (len(PAIR) != 2 || len(KEYS) != 13) { return 1; }
            return KEYS[0] == "width" && KEYS[6] == "mode" && KEYS[12] == "extra" && PAIR[1] == "s" ? 0 : 2;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

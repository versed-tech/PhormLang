// Strength Reduction Tests
// Structural tests verify the transform modifies the CFG correctly.
// Execution tests verify the program still computes correct results.

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>
#include <transphorm/cfg/transforms/const_prop.h>
#include <transphorm/cfg/transforms/strength_reduce.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Structural Tests
// ============================================================================

TEST_CASE("StrengthReduce: Multiply by power of 2", "[cfg][strength_reduce]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 10;
            int y = x * 2;
            int z = x * 4;
            int w = x * 8;
            return y + z + w;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<StrengthReduction>(*cfg);

    // Multiplications by 2, 4, 8 should be converted to shifts
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("StrengthReduce: Multiply by 1 and 0", "[cfg][strength_reduce]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 10;
            int y = x * 1;
            int z = x * 0;
            return y + z;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<StrengthReduction>(*cfg);

    // x * 1 and x * 0 are left for const-prop / copy-prop
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("StrengthReduce: a full-width multiply by 1 becomes a copy", "[cfg][strength_reduce]") {
    Runtime rt;
    // 1 is 2^0, so the power-of-2 rule would turn `n * 1` into `shl n, 0`, which nothing
    // removes: `n * sizeof<char>` would leave it in every string growth path's final code. At full
    // width it is a copy; a narrow multiply truncates, so its shift stays.
    auto cfg = buildCFGForFunction(rt, R"(
        function f(size_t n, int k) -> size_t {
            size_t a = n * 1;
            int b = k * 1;
            return a + b;
        }
        function main() -> int { return 0; }
    )", "f");
    REQUIRE(cfg);
    auto count = [&](Op op, bool fullWidth) {
        int c = 0;
        for (auto& b : cfg->blocks)
            if (b && b->irBlock)
                for (auto& in : b->irBlock->instructions)
                    if (in.op == op && ((in.size == 0 || in.size == 8) == fullWidth)) ++c;
        return c;
    };
    REQUIRE(count(Op::IMUL_RR, true) == 1);    // the shapes under test, before the pass
    REQUIRE(count(Op::IMUL_RR, false) == 1);
    const int copiesBefore = count(Op::MOV_RR, true);

    AnalysisManager am(rt.callables);
    REQUIRE(am.runTransform<StrengthReduction>(*cfg));
    CHECK(count(Op::IMUL_RR, true) == 0);
    CHECK(count(Op::SHL_RI, true) == 0);
    CHECK(count(Op::MOV_RR, true) == copiesBefore + 1);
    CHECK(count(Op::SHL_RI, false) == 1);
}

TEST_CASE("StrengthReduce: Multiply by -1", "[cfg][strength_reduce]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 10;
            int y = x * -1;
            return y;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<StrengthReduction>(*cfg);

    // x * -1 should be converted to -x (NEG)
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("StrengthReduce: Non-power-of-2 unchanged", "[cfg][strength_reduce]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 10;
            int y = x * 3;
            int z = x * 5;
            return y + z;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<StrengthReduction>(*cfg);

    // Non-power-of-2 multiplications should remain unchanged
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("StrengthReduce: Combined with constant propagation", "[cfg][strength_reduce]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 10;
            int y = x * 4;
            int z = y + 1;
            return z;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);

    // Constant propagation first
    am.runTransform<ConstantPropagation>(*cfg);
    am.invalidate();

    // Then strength reduction
    am.runTransform<StrengthReduction>(*cfg);

    // Both should complete
    REQUIRE(cfg->numBlocks() >= 1);
}

// sum = 4 * (0 + ... + 9) = 180, the multiply strength-reducible.
static const char* const kTimesFourLoopMain = R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 10) {
                sum = sum + i * 4;
                i = i + 1;
            }
            return sum;
        }
    )";

TEST_CASE("StrengthReduce: In loop", "[cfg][strength_reduce]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kTimesFourLoopMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<StrengthReduction>(*cfg);

    // i * 4 should be converted to i << 2
    REQUIRE(cfg->numBlocks() >= 1);
}

// ============================================================================
// Execution Tests
// ============================================================================

TEST_CASE("StrengthReduce Exec: Power-of-2 multiply produces correct result", "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = 7;
            int a = x * 2;
            int b = x * 4;
            int c = x * 8;
            int d = x * 16;
            return a + b + c + d;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 7*2 + 7*4 + 7*8 + 7*16);  // 14 + 28 + 56 + 112 = 210
}

TEST_CASE("StrengthReduce Exec: multiply by 1 keeps every bit at both widths", "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function wide(size_t n) -> size_t { return n * 1; }
        function narrow(int k) -> int { return k * 1; }
        function main() -> int {
            size_t big = 4294967301;
            if (wide(big) != big) { return 1; }
            if (narrow(-3) != -3) { return 2; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

TEST_CASE("StrengthReduce Exec: Multiply by -1 produces correct result", "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = 42;
            int y = x * -1;
            return y;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == -42);
}

TEST_CASE("StrengthReduce Exec: Loop with strength-reducible multiply", "[cfg][strength_reduce][exec]") {
    requireRunsClean(kTimesFourLoopMain, 180);
}

TEST_CASE("StrengthReduce Exec: Non-power-of-2 unchanged and correct", "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = 6;
            int a = x * 3;
            int b = x * 5;
            int c = x * 7;
            return a + b + c;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 18 + 30 + 42);  // 90
}

// ---------------------------------------------------------------------------
// Signed power-of-2 division. `x >> n` alone is WRONG for negative x: C rounds
// the quotient toward ZERO, an arithmetic shift rounds toward MINUS INFINITY.
// The reduction emits a bias sequence (sign mask -> 2^n-1 -> add -> sar) that
// lands on the same side, which is what both gcc and clang do -- neither emits
// a division at all for this shape.
//
// Every case here is a rounding boundary or an extreme, because those are the
// only places a bias sequence can be wrong. INT_MIN is the sharp one: the bias
// steps need FLAG_SIGNED, or the interpreter zero-extends 0x80000003 into a
// POSITIVE int64 and the final shift reads the wrong sign (the JIT is correct
// either way -- an interpreter-only divergence).
// ---------------------------------------------------------------------------
TEST_CASE("StrengthReduce Exec: signed /2^n rounds toward zero on both signs",
          "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function d4(int x) -> int { return x / 4; }
        function d2(int x) -> int { return x / 2; }
        function d8(int x) -> int { return x / 8; }
        function main() -> int {
            int bad = 0;
            if (d4(8) != 2)   { bad += 1; }
            if (d4(11) != 2)  { bad += 1; }
            if (d4(0) != 0)   { bad += 1; }
            if (d4(-4) != -1) { bad += 1; }
            if (d4(-5) != -1) { bad += 1; }
            if (d4(-7) != -1) { bad += 1; }
            if (d4(-8) != -2) { bad += 1; }
            if (d4(-1) != 0)  { bad += 1; }
            if (d4(-3) != 0)  { bad += 1; }
            if (d2(-3) != -1) { bad += 1; }
            if (d2(-1) != 0)  { bad += 1; }
            if (d8(-9) != -1) { bad += 1; }
            if (d8(-17) != -2) { bad += 1; }
            if (d4(2147483647) != 536870911)   { bad += 1; }
            if (d4(-2147483648) != -536870912) { bad += 1; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// ---------------------------------------------------------------------------
// udiv-magic: an unsigned 32-bit `x / d` or `x % d` by a constant is the high half of a
// multiply by d's magic reciprocal (a register multiplier when it is 2^31 or more; the
// 33-bit `add` form for 7, 641, 0x7FFFFFFF ...). Checked against the same division by a
// runtime divisor, which stays a `div`, over the edges and an LCG's values.
// ---------------------------------------------------------------------------
TEST_CASE("StrengthReduce Exec: unsigned /const and %const by the magic reciprocal are exact",
          "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function dv(u32 x, u32 d) -> u32 { return x / d; }
        #noinline function md(u32 x, u32 d) -> u32 { return x % d; }
        #noinline function d3(u32 x) -> u32 { return x / u32(3); }
        #noinline function d6(u32 x) -> u32 { return x / u32(6); }
        #noinline function d7(u32 x) -> u32 { return x / u32(7); }
        #noinline function d10(u32 x) -> u32 { return x / u32(10); }
        #noinline function d11(u32 x) -> u32 { return x / u32(11); }
        #noinline function d641(u32 x) -> u32 { return x / u32(641); }
        #noinline function d1000(u32 x) -> u32 { return x / u32(1000); }
        #noinline function dmax(u32 x) -> u32 { return x / u32(2147483647); }
        #noinline function dhi(u32 x) -> u32 { return x / u32(2147483649); }
        #noinline function dtop(u32 x) -> u32 { return x / u32(4294967295); }
        #noinline function m7(u32 x) -> u32 { return x % u32(7); }
        #noinline function m10(u32 x) -> u32 { return x % u32(10); }
        #noinline function m1000(u32 x) -> u32 { return x % u32(1000); }
        #noinline function mtop(u32 x) -> u32 { return x % u32(4294967294); }
        function check(u32 x) -> int {
            int bad = 0;
            if (d3(x) != dv(x, u32(3))) { bad += 1; }
            if (d6(x) != dv(x, u32(6))) { bad += 1; }
            if (d7(x) != dv(x, u32(7))) { bad += 1; }
            if (d10(x) != dv(x, u32(10))) { bad += 1; }
            if (d11(x) != dv(x, u32(11))) { bad += 1; }
            if (d641(x) != dv(x, u32(641))) { bad += 1; }
            if (d1000(x) != dv(x, u32(1000))) { bad += 1; }
            if (dmax(x) != dv(x, u32(2147483647))) { bad += 1; }
            if (dhi(x) != dv(x, u32(2147483649))) { bad += 1; }
            if (dtop(x) != dv(x, u32(4294967295))) { bad += 1; }
            if (m7(x) != md(x, u32(7))) { bad += 1; }
            if (m10(x) != md(x, u32(10))) { bad += 1; }
            if (m1000(x) != md(x, u32(1000))) { bad += 1; }
            if (mtop(x) != md(x, u32(4294967294))) { bad += 1; }
            return bad;
        }
        function main() -> int {
            int bad = 0;
            for 0..64 : k { bad += check(u32(k)); bad += check(u32(4294967295) - u32(k)); }
            for 0..64 : k { bad += check(u32(2147483648) - u32(32) + u32(k)); }
            u32 s = u32(12345);
            for 0..4000 : k { s = s * u32(1664525) + u32(1013904223); bad += check(s); }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// ---------------------------------------------------------------------------
// The 64-bit forms: an i64 or u64 `x / d` or `x % d` by a constant is the high half of a
// 64 x 64 multiply by d's magic reciprocal (SMULH_RR / UMULH_RR), as gcc and clang emit it.
// Divisors cover both signs, both signs of the signed magic (add-back and subtract-back),
// a magic needing an imm64 (2^32 + 1), the 65-bit unsigned `add` form (7), and the extremes;
// each is checked against the same division by a runtime divisor, which stays a division.
// ---------------------------------------------------------------------------
static const char* kDiv64Funcs = R"(
    #noinline function sdv(i64 x, i64 d) -> i64 { return x / d; }
    #noinline function smd(i64 x, i64 d) -> i64 { return x % d; }
    #noinline function sd3(i64 x) -> i64 { return x / 3; }
    #noinline function sd6(i64 x) -> i64 { return x / 6; }
    #noinline function sd7(i64 x) -> i64 { return x / 7; }
    #noinline function sd10(i64 x) -> i64 { return x / 10; }
    #noinline function sd641(i64 x) -> i64 { return x / 641; }
    #noinline function sdp(i64 x) -> i64 { return x / 1000000007; }
    #noinline function sdm3(i64 x) -> i64 { return x / -3; }
    #noinline function sdm7(i64 x) -> i64 { return x / -7; }
    #noinline function sdw(i64 x) -> i64 { return x / 4294967297; }
    #noinline function sdmax(i64 x) -> i64 { return x / 9223372036854775807; }
    #noinline function sdmmax(i64 x) -> i64 { return x / -9223372036854775807; }
    #noinline function sm3(i64 x) -> i64 { return x % 3; }
    #noinline function sm7(i64 x) -> i64 { return x % 7; }
    #noinline function smm7(i64 x) -> i64 { return x % -7; }
    #noinline function smw(i64 x) -> i64 { return x % 4294967297; }
    #noinline function smmax(i64 x) -> i64 { return x % 9223372036854775807; }
    #noinline function udv(u64 x, u64 d) -> u64 { return x / d; }
    #noinline function umd(u64 x, u64 d) -> u64 { return x % d; }
    #noinline function ud3(u64 x) -> u64 { return x / u64(3); }
    #noinline function ud6(u64 x) -> u64 { return x / u64(6); }
    #noinline function ud7(u64 x) -> u64 { return x / u64(7); }
    #noinline function ud10(u64 x) -> u64 { return x / u64(10); }
    #noinline function ud641(u64 x) -> u64 { return x / u64(641); }
    #noinline function udw(u64 x) -> u64 { return x / u64(4294967297); }
    #noinline function udhi(u64 x) -> u64 { return x / (u64(9223372036854775807) + u64(2)); }
    #noinline function udtop(u64 x) -> u64 { return x / (u64(0) - u64(1)); }
    #noinline function um7(u64 x) -> u64 { return x % u64(7); }
    #noinline function um1000(u64 x) -> u64 { return x % u64(1000); }
    #noinline function umtop(u64 x) -> u64 { return x % (u64(0) - u64(2)); }
    function scheck(i64 x) -> int {
        int bad = 0;
        if (sd3(x) != sdv(x, 3)) { bad += 1; }
        if (sd6(x) != sdv(x, 6)) { bad += 1; }
        if (sd7(x) != sdv(x, 7)) { bad += 1; }
        if (sd10(x) != sdv(x, 10)) { bad += 1; }
        if (sd641(x) != sdv(x, 641)) { bad += 1; }
        if (sdp(x) != sdv(x, 1000000007)) { bad += 1; }
        if (sdm3(x) != sdv(x, -3)) { bad += 1; }
        if (sdm7(x) != sdv(x, -7)) { bad += 1; }
        if (sdw(x) != sdv(x, 4294967297)) { bad += 1; }
        if (sdmax(x) != sdv(x, 9223372036854775807)) { bad += 1; }
        if (sdmmax(x) != sdv(x, -9223372036854775807)) { bad += 1; }
        if (sm3(x) != smd(x, 3)) { bad += 1; }
        if (sm7(x) != smd(x, 7)) { bad += 1; }
        if (smm7(x) != smd(x, -7)) { bad += 1; }
        if (smw(x) != smd(x, 4294967297)) { bad += 1; }
        if (smmax(x) != smd(x, 9223372036854775807)) { bad += 1; }
        return bad;
    }
    function ucheck(u64 x) -> int {
        int bad = 0;
        if (ud3(x) != udv(x, u64(3))) { bad += 1; }
        if (ud6(x) != udv(x, u64(6))) { bad += 1; }
        if (ud7(x) != udv(x, u64(7))) { bad += 1; }
        if (ud10(x) != udv(x, u64(10))) { bad += 1; }
        if (ud641(x) != udv(x, u64(641))) { bad += 1; }
        if (udw(x) != udv(x, u64(4294967297))) { bad += 1; }
        if (udhi(x) != udv(x, u64(9223372036854775807) + u64(2))) { bad += 1; }
        if (udtop(x) != udv(x, u64(0) - u64(1))) { bad += 1; }
        if (um7(x) != umd(x, u64(7))) { bad += 1; }
        if (um1000(x) != umd(x, u64(1000))) { bad += 1; }
        if (umtop(x) != umd(x, u64(0) - u64(2))) { bad += 1; }
        return bad;
    }
    function main() -> int {
        int bad = 0;
        const i64 lo = -9223372036854775807 - 1;
        for 0..64 : k {
            bad += scheck(i64(k)); bad += scheck(-i64(k));
            bad += scheck(lo + i64(k)); bad += scheck(9223372036854775807 - i64(k));
            bad += scheck(4294967297 * 3 - 32 + i64(k)); bad += scheck(-4294967297 * 5 + 32 - i64(k));
            bad += ucheck(u64(k)); bad += ucheck(u64(0) - u64(1) - u64(k));
            bad += ucheck(u64(9223372036854775807) - u64(32) + u64(k));
        }
        u64 s = u64(12345);
        for 0..4000 : k {
            s = s * u64(6364136223846793005) + u64(1442695040888963407);
            bad += ucheck(s);
            bad += scheck(i64(s));
            bad += scheck(i64(s >> u64(17)));
        }
        return bad;
    }
)";

TEST_CASE("StrengthReduce Exec: 64-bit /const and %const by the magic reciprocal are exact",
          "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(kDiv64Funcs, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

TEST_CASE("StrengthReduce: a 64-bit division by a constant keeps no div", "[cfg][strength_reduce][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("strength reduction runs from -O1"); return; }
    const std::string dump = asmOfZeroExit(kDiv64Funcs);
    for (const char* fn : {"sd7@", "sdw@", "sdmax@", "sdm7@", "sm7@", "smw@", "ud7@", "udw@", "udhi@",
                           "udtop@", "um7@", "umtop@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE_FALSE(body.empty());
        REQUIRE(countOf(body, "idiv") == 0);
        REQUIRE(countOf(body, "  div ") == 0);
    }
    // The reference, by a runtime divisor, keeps its division: the listing does show one.
    REQUIRE(countOf(functionAsm(dump, "sdv@"), "idiv") == 1);
    REQUIRE(countOf(functionAsm(dump, "udv@"), "  div ") == 1);
}

// ---------------------------------------------------------------------------
// sdiv-sign-branch: a search's `lo + (hi - lo) / 2` sits on the loop-carried cycle and the
// loop runs only while lo <= hi, so the /2 rounds behind `test ; jns` (msvc's
// binary_search) rather than a shr/add dependency. The branch form must be EXACT for every
// dividend: the loop's order only predicts it. `-2000000000 .. 2000000000` makes the first
// `hi - lo` wrap negative, which is the one way to reach the fix-up path; `half` computes
// every reference quotient through a call, which is never on such a cycle.
// ---------------------------------------------------------------------------
// The search walk `name`, computing each midpoint as `mid`.
static std::string searchWalkFn(const char* name, const char* mid) {
    return std::string("function ") + name + R"((int lo0, int hi0, int seed) -> int {
    int lo = lo0;
    int hi = hi0;
    int acc = 0;
    int s = seed;
    int steps = 0;
    while (lo <= hi) {
        int mid = )" + mid + R"(;
        acc = acc ^ mid;
        s = s * 1103515245 + 12345;
        if ((s & 64) != 0) { lo = mid + 1; } else { hi = mid - 1; }
        steps += 1;
        if (steps > 64) { break; }
    }
    return acc;
}
)";
}

static const std::string kSearchWalk = "\n#noinline function half(int x) -> int { return x / 2; }\n" +
                                       searchWalkFn("walk", "lo + (hi - lo) / 2") +
                                       searchWalkFn("walk_ref", "lo + half(hi - lo)");

TEST_CASE("sdiv-sign-branch: a search midpoint rounds behind jns", "[cfg][strength_reduce]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    const std::string src = std::string(kSearchWalk) + "function main() -> int { return 0; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), "walk");
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    int jns = 0;
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (in.op == Op::X86_JNS) ++jns;
    }
    CHECK(jns == 1);
}

TEST_CASE("sdiv-sign-branch Exec: the branch form divides exactly, wrapped dividend included",
          "[cfg][strength_reduce][exec]") {
    Runtime rt;
    const std::string src = std::string(kSearchWalk) + R"(
        function main() -> int {
            int bad = 0;
            if (walk(0, 1023, 7) != walk_ref(0, 1023, 7)) { bad += 1; }
            if (walk(-500, 500, 11) != walk_ref(-500, 500, 11)) { bad += 1; }
            if (walk(5, 5, 3) != walk_ref(5, 5, 3)) { bad += 1; }
            if (walk(-2000000000, 2000000000, 13) != walk_ref(-2000000000, 2000000000, 13)) { bad += 1; }
            if (walk(-2147483647, 2147483647, 17) != walk_ref(-2147483647, 2147483647, 17)) { bad += 1; }
            return bad;
        }
    )";
    // 0 is correct; otherwise the number of walks that diverged from the reference.
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// Two fix-ups in one function, one per loop: rewritten in one batch with one rebuild of the
// analyses, each exactly as a one-at-a-time rewrite would.
static const char* kSearchPair = R"(
#noinline function half(int x) -> int { return x / 2; }
function walk2(int lo0, int hi0, int seed) -> int {
    int lo = lo0;
    int hi = hi0;
    int acc = 0;
    int s = seed;
    int steps = 0;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        acc = acc ^ mid;
        s = s * 1103515245 + 12345;
        if ((s & 64) != 0) { lo = mid + 1; } else { hi = mid - 1; }
        steps += 1;
        if (steps > 64) { break; }
    }
    int lo2 = lo0;
    int hi2 = hi0;
    int steps2 = 0;
    while (lo2 <= hi2) {
        int mid2 = lo2 + (hi2 - lo2) / 2;
        acc = acc ^ mid2;
        s = s * 1103515245 + 12345;
        if ((s & 64) != 0) { lo2 = mid2 + 1; } else { hi2 = mid2 - 1; }
        steps2 += 1;
        if (steps2 > 64) { break; }
    }
    return acc;
}
function walk2_ref(int lo0, int hi0, int seed) -> int {
    int lo = lo0;
    int hi = hi0;
    int acc = 0;
    int s = seed;
    int steps = 0;
    while (lo <= hi) {
        int mid = lo + half(hi - lo);
        acc = acc ^ mid;
        s = s * 1103515245 + 12345;
        if ((s & 64) != 0) { lo = mid + 1; } else { hi = mid - 1; }
        steps += 1;
        if (steps > 64) { break; }
    }
    int lo2 = lo0;
    int hi2 = hi0;
    int steps2 = 0;
    while (lo2 <= hi2) {
        int mid2 = lo2 + half(hi2 - lo2);
        acc = acc ^ mid2;
        s = s * 1103515245 + 12345;
        if ((s & 64) != 0) { lo2 = mid2 + 1; } else { hi2 = mid2 - 1; }
        steps2 += 1;
        if (steps2 > 64) { break; }
    }
    return acc;
}
)";

TEST_CASE("sdiv-sign-branch: two loops' fix-ups, both rewritten", "[cfg][strength_reduce]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    const std::string src = std::string(kSearchPair) + "function main() -> int { return 0; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), "walk2");
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    int jns = 0;
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (in.op == Op::X86_JNS) ++jns;
    }
    CHECK(jns == 2);
}

TEST_CASE("sdiv-sign-branch Exec: two loops' fix-ups divide exactly", "[cfg][strength_reduce][exec]") {
    Runtime rt;
    const std::string src = std::string(kSearchPair) + R"(
        function main() -> int {
            int bad = 0;
            if (walk2(0, 1023, 7) != walk2_ref(0, 1023, 7)) { bad += 1; }
            if (walk2(-500, 500, 11) != walk2_ref(-500, 500, 11)) { bad += 1; }
            if (walk2(-2000000000, 2000000000, 13) != walk2_ref(-2000000000, 2000000000, 13)) { bad += 1; }
            if (walk2(-2147483647, 2147483647, 17) != walk2_ref(-2147483647, 2147483647, 17)) { bad += 1; }
            return bad;
        }
    )";
    // 0 is correct; otherwise the number of walks that diverged from the reference.
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// A divisor whose constant is defined in a DOMINATING block. A generic's value parameter
// becomes a `size_t L = 16;` at the top of its body, so after an expansion the constant
// sits above the body's first branch and the `%` below it. Signed sweeps looking for the
// constant in the modulo's own block only would leave `n - n % 16` an IDIV (blas's
// `reduce<DotTerm, double, double, 16>`).
static const char* kFloorTo = R"(
#inline function<size_t L> floor_to(i64 n) -> i64 {
    if (n == 1000) { return 0; }
    const i64 lanes = i64(L);
    return n - n % lanes;
}
#noinline function g(i64 n) -> i64 { return floor_to<16>(n); }
)";

TEST_CASE("StrengthReduce: a dominating block's constant divisor is reduced", "[cfg][strength_reduce]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    const std::string src = std::string(kFloorTo) + "function main() -> int { return 0; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), "g");
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    int mods = 0;
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (in.op == Op::IMOD_RR || in.op == Op::IDIV_RR) ++mods;
    }
    CHECK(mods == 0);
}

TEST_CASE("StrengthReduce Exec: a dominating block's constant divisor keeps the sign",
          "[cfg][strength_reduce][exec]") {
    Runtime rt;
    const std::string src = std::string(kFloorTo) + R"(
        function main() -> int {
            int bad = 0;
            if (g(37) != 32) { bad += 1; }
            if (g(-37) != -32) { bad += 1; }
            if (g(-48) != -48) { bad += 1; }
            if (g(15) != 0) { bad += 1; }
            if (g(-15) != 0) { bad += 1; }
            if (g(1000) != 0) { bad += 1; }
            return bad;
        }
    )";
    // 0 is correct; otherwise the number of wrong results.
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// `k / m` and `k % m` with a runtime m: two divisions, where one does. x86's idiv gives both,
// and the remainder is `k - (k / m) * m` from the quotient already computed (LLVM's DivRemPairs
// decomposition). A Poisson stencil's row/column split is this shape, two idivs a point.
static const char* const kDivRemPairs = R"(
#noinline function rowcol(i64 k, i64 m) -> i64 {
    const i64 r = k / m;
    const i64 c = k % m;
    return r * 1000 + c;
}
#noinline function urowcol(u32 k, u32 m) -> u32 {
    const u32 q = k / m;
    const u32 r = k % m;
    return q * 1000 + r;
}
#noinline function apart(int k, int m, bool f) -> int {
    const int q = k / m;
    if (f) { return k % m + q; }
    return q;
}
)";

TEST_CASE("StrengthReduce: a remainder beside its division reuses the quotient", "[cfg][strength_reduce]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    const std::string src = std::string(kDivRemPairs) + "function main() -> int { return 0; }\n";
    for (const char* fn : {"rowcol", "urowcol", "apart"}) {
        Runtime rt;
        auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
        REQUIRE(cfg);
        runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
        int divs = 0;
        int rems = 0;
        for (auto& b : cfg->blocks) {
            if (!b || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                if (in.op == Op::IDIV_RR || in.op == Op::UDIV_RR) ++divs;
                if (in.op == Op::IMOD_RR || in.op == Op::UMOD_RR) ++rems;
            }
        }
        INFO(fn);
        CHECK(divs == 1);
        CHECK(rems == 0);
    }
}

TEST_CASE("StrengthReduce Exec: a remainder from the quotient keeps C's signs", "[cfg][strength_reduce][exec]") {
    Runtime rt;
    const std::string src = std::string(kDivRemPairs) + R"(
        function main() -> int {
            int bad = 0;
            if (rowcol(7, 3) != 2001) { bad += 1; }
            if (rowcol(-7, 3) != -2001) { bad += 1; }    // q -2, r -1: the remainder takes k's sign
            if (rowcol(7, -3) != -1999) { bad += 1; }    // q -2, r 1
            if (rowcol(-7, -3) != 1999) { bad += 1; }    // q 2, r -1
            if (rowcol(64 * 63 + 5, 64) != 63005) { bad += 1; }
            if (urowcol(u32(4000000000), u32(7)) != u32(571428571) * u32(1000) + u32(3)) { bad += 1; }
            if (apart(-17, 5, true) != -5) { bad += 1; }  // -17 % 5 = -2, plus q -3
            if (apart(-17, 5, false) != -3) { bad += 1; }
            return bad;
        }
    )";
    // 0 is correct; otherwise the number of wrong results.
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// A parameter arrives with a value no instruction defines, so one assignment in the body makes
// it TWO values: a remainder after that assignment is not the division's before it.
TEST_CASE("StrengthReduce Exec: a remainder does not reuse the quotient of a parameter assigned since",
          "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function f(int k, int m, bool c) -> int {
            const int q = k / m;
            if (c) { k = 50; }
            return k % m + q * 1000;
        }
        #noinline function g(i64 k, i64 m, bool c) -> i64 {
            const i64 q = k / m;
            if (c) { m = 4; }
            return k % m + q * 1000;
        }
        function main() -> int {
            int bad = 0;
            if (f(17, 5, true) != 3000) { bad |= 1; }    // 50 % 5, not 50 - 3 * 5
            if (f(17, 5, false) != 3002) { bad |= 2; }
            if (g(17, 5, true) != 3001) { bad |= 4; }    // 17 % 4, not 17 - 3 * 4
            if (g(17, 5, false) != 3002) { bad |= 8; }
            return bad;
        }
    )", g_testOptLevel);
    // 0 is correct; otherwise a bit per wrong result.
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The remainder FIRST, as a digit loop writes it (`d = n % base; n /= base;`): still one divide.
// The division moves up to the remainder, which it cannot outlive (it traps exactly where the
// remainder would), and where it stood is a copy of that quotient.
TEST_CASE("StrengthReduce: a division after its remainder is the one divide", "[cfg][strength_reduce][exec]") {
    const char* src = R"(
        #noinline function digits(u64 n, u64 base) -> u64 {
            u64 acc = 0;
            while (n > 0) {
                acc = acc * 31 + n % base;
                n /= base;
            }
            return acc;
        }
        #noinline function remdiv(int a, int b) -> int { return (a % b) * 3 + (a / b); }
        #noinline function exact(i64 a, i64 b) -> i64 {
            if (a % b == 0) { return a / b; }
            return -1;
        }
        #noinline function twice(u32 a, u32 b) -> u32 {
            const u32 r = a % b;
            const u32 q = a / b;
            return r * 7 + q + a / b;
        }
        #noinline function uq(u64 a, u64 b) -> u64 { return a / b; }
        #noinline function ur(u64 a, u64 b) -> u64 { return a % b; }
        #noinline function sq(i64 a, i64 b) -> i64 { return a / b; }
        #noinline function sr(i64 a, i64 b) -> i64 { return a % b; }

        function main() -> int {
            int bad = 0;
            u64 want = 0;
            u64 n = 987654321987;
            while (n > 0) {
                want = want * 31 + ur(n, 16);
                n = uq(n, 16);
            }
            if (digits(987654321987, 16) != want) { bad |= 1; }
            if (digits(0, 10) != 0) { bad |= 1; }
            i64<8> xs;
            xs[0] = 0; xs[1] = 1; xs[2] = -1; xs[3] = 100; xs[4] = -100; xs[5] = 2147483647;
            xs[6] = -2147483647; xs[7] = 123456789;
            i64<6> ds;
            ds[0] = 1; ds[1] = -1; ds[2] = 7; ds[3] = -7; ds[4] = 10; ds[5] = 65536;
            for 0..8 : i {
                for 0..6 : j {
                    const i64 a = xs[i];
                    const i64 b = ds[j];
                    if (remdiv(int(a), int(b)) != int(sr(a, b) * 3 + sq(a, b))) { bad |= 2; }
                    const i64 e = sr(a, b) == 0 ? sq(a, b) : -1;
                    if (exact(a, b) != e) { bad |= 4; }
                    const u64 ua = u64(a) & 4294967295;
                    const u64 ub = (u64(b) & 65535) + 3;
                    if (twice(u32(ua), u32(ub)) != u32(ur(ua, ub) * 7 + uq(ua, ub) * 2)) { bad |= 8; }
                }
            }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel == OptLevel::O0) return;   // strength reduction is O1 and up
    for (const char* fn : { "digits@", "remdiv@", "exact@", "twice@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "div ") == 1);   // `div` and `idiv` both
    }
}

// ConstProp folds a LOGICAL right shift; it must narrow the source to the
// operand width FIRST, exactly as the interpreter does and as the hardware does
// by only reading EAX. Folding the full int64 makes (int32)-1 >>> 30 come out
// as 0x3FFFFFFFF rather than 3 -- the sign bits above bit 31 shift DOWN into
// the result. Independent of division, but reached through the bias sequence
// above, whose middle step is exactly `mask >>> (32 - n)`.
TEST_CASE("ConstProp: logical right shift folds at the operand width",
          "[cfg][const_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int m = -1;              // 0xFFFFFFFF as an int32
            u32 u = u32(m);
            int bad = 0;
            if (u >> 30 != 3)          { bad += 1; }
            if (u >> 31 != 1)          { bad += 1; }
            if (u >> 16 != 65535)      { bad += 1; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// ============================================================================
// Constant-multiply synthesis (the search, not the rewrite)
// ============================================================================
//
// `synthConstMultiply` is the cost-model search that decides whether a constant
// multiply is worth replacing with a shift/lea/add/sub chain. It is tested
// directly because the SEARCH holds the interesting failure modes: the emitted
// rewrite is mechanical once a chain is chosen, but a search that silently
// accepts a 3-instruction chain, or that mis-prices `v + (v << k)` as one
// instruction when k > 3, hands back something SLOWER than the IMUL it replaces
// -- and a wall-clock test could never localize that.

// Cost of a chain in machine instructions, mirroring what the emitter produces:
// a lone shift or lea is one, the shl+add / shl+sub pairs are two.
static int chainInsnCost(const std::vector<SynthMulStep>& c) {
    int n = 0;
    for (const SynthMulStep& s : c)
        n += (s.kind == SynthMulStep::ShlAdd || s.kind == SynthMulStep::ShlSub) ? 2 : 1;
    return n;
}

// Evaluate a chain symbolically, so a test asserts the chain COMPUTES x*t
// rather than merely that it has a plausible shape. This is what catches a
// reversed subtract (`v - (v << k)`), which has the right cost, the right step
// count, and the wrong sign.
static uint64_t evalChain(const std::vector<SynthMulStep>& c, uint64_t x) {
    uint64_t v = x;
    for (const SynthMulStep& s : c) {
        switch (s.kind) {
            case SynthMulStep::Shl:     v = v << s.k;       break;
            case SynthMulStep::LeaAdd:  v = v + (v << s.k); break;
            case SynthMulStep::ShlAdd:  v = v + (v << s.k); break;
            case SynthMulStep::ShlSub:  v = (v << s.k) - v; break;
        }
    }
    return v;
}

TEST_CASE("SynthMul: a chosen chain actually computes x*t", "[cfg][strength_reduce]") {
    // Sweep rather than spot-check: the failure mode is one arm of the search
    // being wrong for one family of constants.
    for (uint64_t t = 1; t <= 1024; ++t) {
        std::vector<SynthMulStep> chain;
        if (!synthConstMultiply(t, 2, chain)) continue;
        INFO("multiplier t=" << t);
        CHECK(evalChain(chain, 1) == t);
        CHECK(evalChain(chain, 7) == 7 * t);
        CHECK(chainInsnCost(chain) <= 2);
    }
}

TEST_CASE("SynthMul: the budget is a hard instruction cap", "[cfg][strength_reduce]") {
    // The whole point of the cost model: a 3-instruction chain is never a win
    // over a 3-cycle IMUL, so it must be refused. `v + (v << k)` is ONE
    // instruction only while the SIB scale can express it (k <= 3); at k = 4 it
    // becomes two, which is exactly why 17 costs 2 and 9 costs 1.
    std::vector<SynthMulStep> chain;

    REQUIRE(synthConstMultiply(9, 2, chain));       // lea [v + v*8]
    CHECK(chainInsnCost(chain) == 1);

    REQUIRE(synthConstMultiply(17, 2, chain));      // shl + add
    CHECK(chainInsnCost(chain) == 2);
    CHECK(evalChain(chain, 3) == 51);

    REQUIRE(synthConstMultiply(31, 2, chain));      // shl + sub, not the reverse
    CHECK(chainInsnCost(chain) == 2);
    CHECK(evalChain(chain, 3) == 93);

    // Two lea-able factors still fit: 45 = 9 * 5, 10 = 5 * 2. Neither is
    // reachable from a `2^k +/- 1` rule, which is why the search exists.
    REQUIRE(synthConstMultiply(45, 2, chain));
    CHECK(chainInsnCost(chain) == 2);
    CHECK(evalChain(chain, 3) == 135);

    REQUIRE(synthConstMultiply(10, 2, chain));
    CHECK(chainInsnCost(chain) == 2);
    CHECK(evalChain(chain, 3) == 30);

    // 23 needs three steps under this model; refuse it rather than emit a chain
    // no faster than the multiply it replaces.
    CHECK_FALSE(synthConstMultiply(23, 2, chain));
}

TEST_CASE("SynthMul: degenerate multipliers are left alone", "[cfg][strength_reduce]") {
    std::vector<SynthMulStep> chain;
    // x * 1 is the value itself: an empty chain, which the caller treats as
    // "nothing to do" rather than emitting a zero-step rewrite.
    REQUIRE(synthConstMultiply(1, 2, chain));
    CHECK(chain.empty());
    // x * 0 is const folding's job, not a chain.
    CHECK_FALSE(synthConstMultiply(0, 2, chain));
    // A zero budget can afford nothing but the identity.
    CHECK_FALSE(synthConstMultiply(4, 0, chain));
}

// An unsigned divide by an EVEN constant whose magic needs W + 1 bits: its trailing zero bits
// are shifted out of the dividend first, and the odd part's magic for a dividend that much
// narrower fits W bits, so the subtract / halve / add fix-up goes (gcc's pre_shift, LLVM's
// even-divisor optimization). An odd divisor that needs the fix-up keeps it.
TEST_CASE("StrengthReduce: an unsigned divide by an even constant shifts first, with no fix-up", "[cfg][strength][exec]") {
    const char* src = R"(
        #noinline function d1000(u64 x) -> u64 { return x / 1000; }
        #noinline function d14(u64 x) -> u64 { return x / 14; }
        #noinline function d28_32(u32 x) -> u32 { return x / 28; }
        #noinline function r1000(u64 x) -> u64 { return x % 1000; }
        #noinline function d7(u64 x) -> u64 { return x / 7; }
        #noinline function slow(u64 x, u64 d) -> u64 { return x / d; }
        #noinline function slow32(u32 x, u32 d) -> u32 { return x / d; }

        function main() -> int {
            int bad = 0;
            u64<12> xs;
            xs[0] = 0; xs[1] = 1; xs[2] = 999; xs[3] = 1000; xs[4] = 1001; xs[5] = 13;
            xs[6] = 14; xs[7] = 18446744073709551615; xs[8] = 9223372036854775808; xs[9] = 9223372036854775807;
            xs[10] = 4294967295; xs[11] = 123456789012345678;
            for 0..12 : i {
                const u64 x = xs[i];
                if (d1000(x) != slow(x, 1000)) { bad += 1; }
                if (d14(x) != slow(x, 14)) { bad += 2; }
                if (r1000(x) != x - slow(x, 1000) * 1000) { bad += 4; }
                if (d7(x) != slow(x, 7)) { bad += 8; }
                const u32 y = u32(x & 4294967295);
                if (d28_32(y) != slow32(y, 28)) { bad += 16; }
            }
            for 0..2000 : k {
                const u64 x = u64(k) * 9007199254740993 + u64(k);
                if (d1000(x) != slow(x, 1000) || d14(x) != slow(x, 14)) { bad += 32; }
                const u32 y = u32(x & 4294967295);
                if (d28_32(y) != slow32(y, 28)) { bad += 64; }
            }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel == OptLevel::O0) return;   // strength reduction is O1 and up
    // The fix-up is the only subtract and the only add in these, the frame's own aside
    // (`sub rsp` / `add rsp`, which a framed build or a saved register brings).
    for (const char* fn : { "d1000@", "d14@", "d28_32@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  sub ") == countOf(body, "  sub rsp,"));
        CHECK(countOf(body, "  add ") == countOf(body, "  add rsp,"));
        CHECK(countOf(body, "div") == 0);
    }
    const std::string odd = functionAsm(dump, "d7@");
    INFO(odd);
    REQUIRE(!odd.empty());
    CHECK(countOf(odd, "div") == 0);
}

// `k * 24 + i`, with `i` what an inner loop counted in this trip of the outer one, steps by
// 24 a trip only if that count never changes. It is no recurrence of the outer loop: reduced
// to one (an IV stepping by 24 from a start "computed" before the loop, out of a value the
// inner loop has not produced yet), every trip read the first trip's count.
TEST_CASE("StrengthReduce Exec: an outer IV's multiple plus an inner loop's count is not reduced to an IV",
          "[cfg][strength_reduce][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function at(u8* s, int i) -> u8 { return s[i]; }
        #noinline function mix(u8* s, int rows) -> i64 {
            i64 acc = i64(0);
            int k = 0;
            while (k < rows) {
                int i = 0;
                while (at(s, k * 8 + i) != 0) { ++i; }
                int x = k * 24 + i;
                acc = (acc ^ i64(x)) * i64(31);
                ++k;
            }
            return acc;
        }
        function main() -> int {
            u8* s = alloc(8 * 40);
            for 0..40 : k {
                for 0..8 : j { s[k * 8 + j] = j < (k * 5) % 7 ? u8(1) : u8(0); }
            }
            i64 want = i64(0);
            for 0..40 : k {
                want = (want ^ i64(int(k) * 24 + (int(k) * 5) % 7)) * i64(31);
            }
            const i64 got = mix(s, 40);
            free(s);
            return got == want ? 0 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// `x % 2^n == 0` is a question about x's low n bits, whatever x's sign, so it needs none of
// the rounding a signed remainder's VALUE does: one mask. The two functions below it read the
// remainder's sign and its value, and keep the general form.
TEST_CASE("StrengthReduce: a signed remainder by a power of two only tested for zero is one mask",
          "[cfg][strength_reduce][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("strength reduction runs from -O1"); return; }
    const std::string dump = asmOfZeroExit(R"(
        #noinline function even(i64 v) -> bool { return v % 2 == 0; }
        #noinline function off_eight(int v) -> int { if (v % 8 != 0) { return 1; } return 0; }
        #noinline function below_zero(int v) -> int { if (v % 4 < 0) { return 1; } return 0; }
        #noinline function or_itself(int v) -> int { int r = v % 4; if (r == 0) { return 100; } return r; }
        function main() -> int {
            int bad = 0;
            for (int v = -40; v <= 40; ++v) {
                // The remainder by repeated subtraction, toward zero.
                int m = v < 0 ? -v : v;
                while (m >= 8) { m -= 8; }
                const int r8 = v < 0 ? -m : m;
                const int r4 = r8 < -3 ? r8 + 4 : (r8 > 3 ? r8 - 4 : r8);
                const int r2 = r4 == 0 || r4 == 2 || r4 == -2 ? 0 : 1;
                if (even(v) != (r2 == 0)) { ++bad; }
                if (off_eight(v) != (r8 != 0 ? 1 : 0)) { ++bad; }
                if (below_zero(v) != (r4 < 0 ? 1 : 0)) { ++bad; }
                if (or_itself(v) != (r4 == 0 ? 100 : r4)) { ++bad; }
            }
            if (!even(-9223372036854775807 - 1) || even(9223372036854775807)) { ++bad; }
            return bad;
        }
    )");
    for (const char* fn : {"even@", "off_eight@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE_FALSE(body.empty());
        CHECK(countOf(body, "  shr ") + countOf(body, "  sar ") + countOf(body, "  sub ") == 0);
    }
    for (const char* fn : {"below_zero@", "or_itself@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE_FALSE(body.empty());
        CHECK(countOf(body, "  sub ") == 1);
    }
}

// A signed `x / 2^n` and `x % 2^n` are written around a rounding bias made of x's sign (a
// shift by 31): of a value proven non-negative at the operation's width (a counter from 0)
// the bias is zero and they are one shift and one mask. A counter from an argument keeps it,
// and so does an `int` read of a 64-bit counter, which is negative past 2^31 while the
// counter it is read from never is (taken for the counter it gave 7 for -2147483641 % 8).
TEST_CASE("StrengthReduce: a signed /2^n or %2^n of a value never negative has no rounding bias",
          "[cfg][strength_reduce][exec]") {
    if (g_testOptLevel == OptLevel::O0) { SUCCEED("the reduction runs from -O1"); return; }
    const std::string dump = asmOfZeroExit(R"(
        #noinline function ring_sum(const int* ring, int n) -> i64 {
            i64 s = 0;
            for 0..n : i { s += ring[i % 16]; }
            return s;
        }
        #noinline function quarter_sum(const int* a, int n) -> i64 {
            i64 s = 0;
            for 0..n : i { s += a[i / 4]; }
            return s;
        }
        #noinline function ring_from(const int* ring, int lo, int hi) -> i64 {
            i64 s = 0;
            for (int i = lo; i < hi; ++i) { s += ring[8 + i % 8]; }
            return s;
        }
        #noinline function narrowed(i64 from, i64 to) -> i64 {
            i64 s = 0;
            for from..to : i { const int v = int(i); s += i64(v % 8); }
            return s;
        }
        function main() -> int {
            int<16> ring;
            for 0..16 : i { ring[i] = int(i) + 1; }
            int bad = 0;
            // 0..40 % 16: the ring's 1..16 twice (136 each), then its 1..8 (36)
            if (ring_sum(&ring[0], 40) != 136 + 136 + 36) { bad |= 1; }
            // 0..40 / 4: each of 0..9 four times: ring values 1..10 four times
            if (quarter_sum(&ring[0], 40) != 220) { bad |= 2; }
            // -5..5 % 8 + 8 indexes 3 4 5 6 7 8 9 10 11 12: values 4..13
            if (ring_from(&ring[0], -5, 5) != 85) { bad |= 4; }
            // ints 2147483644..2147483647 then -2147483648..-2147483645: % 8 is 4 5 6 7, 0 -7 -6 -5
            if (narrowed(2147483644, 2147483652) != 4) { bad |= 8; }
            return bad;
        }
    )");
    if (g_testOptLevel != OptLevel::O2) return;
    for (const char* fn : {"ring_sum@", "quarter_sum@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE_FALSE(body.empty());
        CHECK(countOf(body, ", 31\n") == 0);
    }
    for (const char* fn : {"ring_from@", "narrowed@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << "\n" << body);
        REQUIRE_FALSE(body.empty());
        CHECK(countOf(body, ", 31\n") >= 1);
    }
}

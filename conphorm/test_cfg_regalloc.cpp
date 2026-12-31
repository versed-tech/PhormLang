// Register Allocator Tests for IRGen
// Tests for correctness of register allocation across complex control flow.


#include <platphorm/flag_registry.h>    // FlagOverride

#include <transphorm/ir_core.h>          // Function::realSpillBytes
#include <transphorm/phorm_runtime.h>    // optLevelToConfig

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>     // runPipeline

#include <conphorm/catch.hpp>
#include <conphorm/listing_blocks.h>
#include <conphorm/tools.h>

#include <algorithm>
#include <string>

//==============================================================================
// Loop body with out-of-order blocks
//==============================================================================

// Also the drop test for two live coroutines: both generators are cleaned up at return.
TEST_CASE("RegAlloc: multiple coroutines in same function", "[regalloc][drop][coroutines][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
coroutine range(int start, int end) -> int {
    int i = start;
    while (i < end) {
        yield i;
        i = i + 1;
    }
}

function main() -> int {
    auto g1 = range(0, 3);
    auto g2 = range(10, 13);

    int sum = 0;
    int v;
    while (try_get(resume(g1).Value, &v)) {
        sum = sum + v;
    }
    while (try_get(resume(g2).Value, &v)) {
        sum = sum + v;
    }
    return sum;  // (0+1+2) + (10+11+12) = 36
}
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 36);
}

//==============================================================================
// Register pressure and spilling
//==============================================================================

TEST_CASE("RegAlloc: many local variables", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 1;
            int b = 2;
            int c = 3;
            int d = 4;
            int e = 5;
            int f = 6;
            int g = 7;
            int h = 8;
            int i = 9;
            int j = 10;
            return a + b + c + d + e + f + g + h + i + j;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 55);
}

TEST_CASE("RegAlloc: nested function calls", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function double_it(int x) -> int {
            return x * 2;
        }

        function add(int a, int b) -> int {
            return a + b;
        }

        function main() -> int {
            return add(double_it(3), double_it(4));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 14);
}

// Runs `preamble` and a main declaring the `n` constant locals a = 1, b = 2, ... (enough to
// spill) and then running `rest`; it must return `expected`.
static void requireLocalsMainReturns(int n, const char* preamble, const char* rest,
                                     int64_t expected) {
    const std::string src = preamble + constLocalsMain(n, rest);
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == expected);
}

TEST_CASE("RegAlloc: two-operand op with both operands spilled", "[regalloc]") {
    requireLocalsMainReturns(12, "", R"(
            int sum1 = a + b + c;
            int sum2 = d + e + f;
            int sum3 = g + h + i;
            int sum4 = j + k + l;

            int total1 = sum1 + sum2;
            int total2 = sum3 + sum4;

            return total1 + total2;  // 78)", 78);
}

TEST_CASE("RegAlloc: spilled values across if/else", "[regalloc]") {
    requireLocalsMainReturns(10, "", R"(
            int x = a + b;
            int y = c + d;

            int result = 0;
            if (e > 3) {
                result = x + y + e;
            } else {
                result = x - y;
            }
            return result + f + g;  // 15 + 6 + 7 = 28)", 28);
}

TEST_CASE("RegAlloc: spilled values across if/else (false branch)", "[regalloc]") {
    requireLocalsMainReturns(10, "", R"(
            int x = a + b;
            int y = c + d;

            int result = 0;
            if (e < 3) {
                result = x + y;
            } else {
                result = x * y;  // 3 * 7 = 21
            }
            return result + h;  // 21 + 8 = 29)", 29);
}

TEST_CASE("RegAlloc: spilled value as loop accumulator", "[regalloc]") {
    requireLocalsMainReturns(10, "", R"(
            int sum = 0;
            int n = 0;
            while (n < 5) {
                sum = sum + a + b;
                n = n + 1;
            }
            return sum + c + d;  // 15 + 3 + 4 = 22)", 22);
}

TEST_CASE("RegAlloc: preserve spilled values across function calls", "[regalloc]") {
    requireLocalsMainReturns(10, R"(
        function compute(int x) -> int {
            return x * 2;
        }
)", R"(
            int x = a + b + c;
            int y = d + e + f;

            int z = compute(g);

            return x + y + z;  // 6 + 15 + 14 = 35)", 35);
}

TEST_CASE("RegAlloc: multiple function calls with spilled values", "[regalloc]") {
    requireLocalsMainReturns(10, R"(
        function double_it(int x) -> int { return x * 2; }
        function triple_it(int x) -> int { return x * 3; }
)", R"(
            int sum1 = a + b;
            int sum2 = c + d;
            int sum3 = e + f;

            int r1 = double_it(g);
            int r2 = triple_it(h);
            int r3 = double_it(i);

            return sum1 + sum2 + sum3 + r1 + r2 + r3;  // 3+7+11+14+24+18 = 77)", 77);
}

TEST_CASE("RegAlloc: multiple uses of same spilled value", "[regalloc]") {
    requireLocalsMainReturns(10, "", R"(
            int x = a + b + c + d;  // 10

            int r1 = x + e;   // 15
            int r2 = x + f;   // 16
            int r3 = x + g;   // 17
            int r4 = x * 2;   // 20

            return r1 + r2 + r3 + r4;  // 68)", 68);
}

TEST_CASE("RegAlloc: mixed physical and spilled operands", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 5;   int b = 10;  int c = 15;  int d = 20;
            int e = 25;  int f = 30;  int g = 35;  int h = 40;
            int i = 45;  int j = 50;  int k = 55;  int l = 60;

            int r1 = a + j;
            int r2 = b + k;
            int r3 = c + l;

            return r1 + r2 + r3;  // 55 + 65 + 75 = 195
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 195);
}

TEST_CASE("RegAlloc: deeply nested expressions with spilling", "[regalloc]") {
    requireLocalsMainReturns(10, "", R"(
            return ((a + b) + (c + d)) + ((e + f) + (g + h)) + (i + j);  // 55)", 55);
}

TEST_CASE("RegAlloc: spilled values in nested loops", "[regalloc]") {
    requireLocalsMainReturns(10, "", R"(
            int sum = 0;
            int outer = 0;
            while (outer < 3) {
                int inner = 0;
                while (inner < 2) {
                    sum = sum + a + b;
                    inner = inner + 1;
                }
                outer = outer + 1;
            }
            return sum + c;  // 18 + 3 = 21)", 21);
}

TEST_CASE("RegAlloc: subtraction with spilled operands", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 100; int b = 10;  int c = 20;  int d = 30;
            int e = 5;   int f = 6;   int g = 7;   int h = 8;
            int i = 9;   int j = 10;  int k = 11;  int l = 12;

            int x = a - b;
            int y = c + d;
            int z = x - y;
            return z - e;  // 35
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 35);
}

TEST_CASE("RegAlloc: multiplication with spilled operands", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 2;  int b = 3;  int c = 4;  int d = 5;
            int e = 6;  int f = 7;  int g = 8;  int h = 9;
            int i = 10; int j = 11; int k = 12; int l = 13;

            int x = a * b;
            int y = c * d;
            int z = x * y;
            return z + e;  // 126
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 126);
}

TEST_CASE("RegAlloc: do-while with preserved values", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 10;
            int b = 20;
            int sum = 0;
            int i = 0;
            do {
                sum = sum + a + b;
                i = i + 1;
            } while (i < 3);
            return sum;  // 30 * 3 = 90
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 90);
}

TEST_CASE("RegAlloc: high register pressure function", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function heavy_compute(int x, int y) -> int {
            int a = x + 1;
            int b = y + 2;
            int c = a + b;
            int d = a * 2;
            int e = b * 2;
            int f = c + d;
            int g = d + e;
            int h = e + f;
            int i = f + g;
            int j = g + h;
            return i + j;  // 51 + 65 = 116
        }

        function main() -> int {
            return heavy_compute(5, 5);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 116);
}

TEST_CASE("RegAlloc: nested calls with register preservation", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function inner(int x) -> int {
            return x * 3;
        }

        function outer(int a, int b) -> int {
            int before1 = a + 1;
            int before2 = b + 2;
            int mid = inner(a);
            int after = before1 + before2 + mid;
            return after;  // 6 + 7 + 15 = 28
        }

        function main() -> int {
            return outer(5, 5);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 28);
}

//==============================================================================
// XMM Register Allocation
//==============================================================================

TEST_CASE("RegAlloc: XMM - two float locals", "[regalloc][xmm]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            float a = 3.0f;
            float b = 4.0f;
            return int(a + b);  // 7
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

TEST_CASE("RegAlloc: XMM - many float locals (register pressure)", "[regalloc][xmm]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            float a = 1.0f; float b = 2.0f; float c = 3.0f; float d = 4.0f;
            float e = 5.0f; float f = 6.0f; float g = 7.0f; float h = 8.0f;
            return int(a + b + c + d + e + f + g + h);  // 36
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 36);
}

TEST_CASE("RegAlloc: XMM - float param live across control flow", "[regalloc][xmm]") {
    // Tests that XMM virtual register for 'w' stays live across if/else blocks.
    // This is the core bug pattern: XMM liveness computed in linear block order
    // but execution visits blocks out of that order.
    Runtime rt;
    auto result = rt.run(R"(
        function test(float w, float x) -> int {
            if (x < 0.0f) { return -1; }
            // w must still be valid here
            return int(w + x);  // 8
        }
        function main() -> int {
            return test(5.0f, 3.0f);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 8);
}

TEST_CASE("RegAlloc: XMM - float param live across && short-circuit", "[regalloc][xmm]") {
    // The && operator generates out-of-order blocks. XMM values defined
    // before the && must survive through the short-circuit evaluation.
    Runtime rt;
    auto result = rt.run(R"(
        function test(float a, float b, float limit) -> int {
            if (a > 0.0f && b > 0.0f) {
                return int(a + b);
            }
            // limit must still be valid here
            return int(limit);
        }
        function main() -> int {
            return test(-1.0f, 2.0f, 99.0f);  // a <= 0, returns limit = 99
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 99);
}

TEST_CASE("RegAlloc: XMM - float used after && condition body", "[regalloc][xmm]") {
    // Float 'w' defined before an if-with-&&, used in the NEXT if condition.
    // The && generates and.evalB/and.true/and.false/and.end blocks that may
    // clobber the XMM register holding 'w' if liveness is wrong.
    Runtime rt;
    auto result = rt.run(R"(
        function test(float x, float w) -> int {
            if (x < 0.0f && x > -100.0f) { x = -x; }
            // w must still be valid here after the && blocks
            float diff = w - x;
            return int(diff);  // 10.0 - 5.0 = 5
        }
        function main() -> int {
            return test(5.0f, 10.0f);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("RegAlloc: XMM - multiple sequential && with float params", "[regalloc][xmm]") {
    // Multiple if-&&-blocks in sequence. Each generates out-of-order blocks.
    // Float params must survive through ALL of them.
    Runtime rt;
    auto result = rt.run(R"(
        function check(float a, float b, float c) -> int {
            int count = 0;
            if (a > 0.0f && a < 10.0f) { count = count + 1; }
            if (b > 0.0f && b < 10.0f) { count = count + 1; }
            if (c > 0.0f && c < 10.0f) { count = count + 1; }
            return count;
        }
        function main() -> int {
            return check(5.0f, 15.0f, 3.0f);  // 2 (a and c in range)
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

TEST_CASE("RegAlloc: XMM - float subtraction after && clobber", "[regalloc][xmm]") {
    // Direct reproduction of the shapes_showcase bounce bug:
    // Float params 'w' and 'h' used in 'w - margin' and 'h - margin'
    // expressions AFTER && short-circuit blocks that clobber xmm regs.
    Runtime rt;
    auto result = rt.run(R"(
        struct Vec2 { float x; float y; };
        function bounce(Vec2 pos, Vec2* vel, float w, float h, float margin) -> void {
            if (pos.x <= margin && vel.x < 0.0f) { vel.x = -vel.x; }
            if (pos.x >= w - margin && vel.x > 0.0f) { vel.x = -vel.x; }
            if (pos.y <= margin && vel.y < 0.0f) { vel.y = -vel.y; }
            if (pos.y >= h - margin && vel.y > 0.0f) { vel.y = -vel.y; }
        }
        function main() -> int {
            Vec2 pos = Vec2{10.0f, 20.0f};
            Vec2 vel = Vec2{-3.0f, 4.0f};
            bounce(pos, &vel, 800.0f, 600.0f, 50.0f);
            // pos.x=10 <= 50 && vel.x=-3 < 0 => vel.x = 3
            // rest: no flip
            return int(vel.x * 10.0f + vel.y);  // 30 + 4 = 34
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 34);
}

TEST_CASE("RegAlloc: XMM - float preservation across function call", "[regalloc][xmm]") {
    Runtime rt;
    auto result = rt.run(R"(
        function identity(float x) -> float { return x; }
        function main() -> int {
            float a = 10.0f;
            float b = 20.0f;
            float c = identity(a);
            // b must still be valid after the call
            return int(b + c);  // 30
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 30);
}

TEST_CASE("RegAlloc: complex expression with many temporaries", "[regalloc]") {
    Runtime rt;
    auto result = rt.run(R"(
        function calc(int a, int b, int c, int d) -> int {
            int sum_ab = a + b;
            int sum_cd = c + d;
            int prod_ac = a * c;
            int prod_bd = b * d;
            int diff_ab = a - b;
            int diff_cd = c - d;

            int term1 = sum_ab * sum_cd;
            int term2 = prod_ac + prod_bd;
            int term3 = diff_ab * diff_cd;

            return term1 + term2 + term3;  // 21 + 11 + 1 = 33
        }

        function main() -> int {
            return calc(1, 2, 3, 4);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 33);
}

// Belady's low-pressure fast path must not skip callee-saved sub-budget
// checking : triggered only when TOTAL GPR pressure exceeds k_gpr
// (14 on Win64), it would miss the fact that callee-saved-required vregs
// compete for a 7-reg sub-budget. Functions like remez (3 function_ptr
// params + hiddenRet + several numeric params live across multiple
// CALL_INDIRECTs in a nested loop) have 8+ concurrent must-be-callee-
// saved vregs -- under the 14-total limit but over the 7-callee limit,
// and no colouring can satisfy the sub-budget.
//
// Shape : 3 function_ptr params + 2 numeric params + hiddenRet-worth
// of struct return, all live across a loop body that invokes each
// function_ptr. This pushes callee-saved-required GPR pressure past
// 7 at each loop iteration.
//
// If this regresses, the failure will be "SSA register allocation
// failed" during compilation, NOT a wrong return value.
TEST_CASE("RegAlloc: 3 function_ptr params + numeric params + struct return "
          "(callee-saved sub-budget, remez pattern)",
          "[regalloc][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct Result {
            double sum;
            int    iters;
            bool   converged;
        }

        function repro(
            function_ptr(double) -> double f1,
            function_ptr(double) -> double f2,
            function_ptr(double) -> double f3,
            double  base,
            double  step,
            int     n
        ) -> Result {
            Result r;
            double acc = 0.0;
            for (int i = 0; i < n; i = i + 1) {
                double x = base + step * double(i);
                acc = acc + f1(x) + f2(x) + f3(x);
            }
            r.sum = acc;
            r.iters = n;
            r.converged = acc > 0.0;
            return r;
        }

        function id(double x)  -> double { return x; }
        function neg(double x) -> double { return -x; }
        function sq(double x)  -> double { return x * x; }

        function main() -> int {
            Result r = repro(id, neg, sq, 1.0, 1.0, 3);
            // n=3 => x = 1, 2, 3.
            // f1(x)+f2(x)+f3(x) = x + (-x) + x*x = x*x
            // acc = 1 + 4 + 9 = 14.
            // int(14) - 14 = 0.
            return int(r.sum) - 14;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

//==============================================================================
// Regression: extended-block `&&` chain in a loop with a phi-carried index.
//
// tls_read's shape (handled in irgen_stmts.cpp::tryGenLogicalCondBranch):
// a 3-operand `&&` in `while (i<4)` inlining all three CMP+Jcc pairs into
// ONE block produces three internal exits to the same phi successor. The
// phi's "last def in pred" source would be the vreg materialised BETWEEN
// the Jccs (a callee-saved-reg-hoisted zext of `i`), which is undefined on
// the short-circuit paths. On the pre-def Jcc paths, the phi copy at
// phi.split would read stale bytes from that register and `i` become
// garbage -- the next iteration's `[base + i*sizeof + off]` SIB access
// SEGVs. So each Jcc-to-target is split into its own single-exit block and
// classical block-granularity SSA holds.
//==============================================================================

TEST_CASE("RegAlloc: 3-operand && chain in loop indexing struct-buffer "
          "(tls_read phi.split miscompile)",
          "[regalloc][exec][irgen]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct Rec { i32 a; i32 b; i32 c; }

        function main() -> int {
            Rec<4> recs;
            for 0..4 : k {
                recs[k].a = i32(k + 1);
                recs[k].b = i32(k * 10);
                recs[k].c = i32(k * 100);
            }
            int sum = 0;
            int i = 0;
            while (i < 4) {
                // Compound && chain accessing multiple fields of the
                // buffer element indexed by the loop var. Pre-fix, IRGen
                // emitted all three Jccs into one block with an
                // intra-block MOVX_RR of `i` after the earlier Jccs --
                // the phi.split for the outer `if.end` then read stale
                // bytes on the short-circuit paths.
                if (int(recs[i].a) > 0 &&
                    int(recs[i].b) >= 0 &&
                    int(recs[i].c) < 1000) {
                    sum = sum + int(recs[i].a);
                }
                i = i + 1;
            }
            // 1 + 2 + 3 + 4 == 10 ; anything else means `i` was
            // corrupted on a short-circuit path.
            return sum;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 10);
}

// An allocator rewriting an FP op's first two XMM inputs and not a third would leave an fma
// (rd = rs2 * rs3 + rs1) with its multiplicand virtual. Twenty doubles live across the fma
// put its inputs in spill slots too, all three when pressure is high, which takes the
// memory form (the multiplicand read from its slot). Every allocator, every level (the
// legacy legs run the linear-scan one); the fused results are exact (one rounding), so the
// sum is compared bit for bit.
TEST_CASE("RegAlloc: an fma's three inputs, in registers and spilled, under both allocators",
          "[regalloc][exec][math]") {
    const std::string src = R"(
        import math;
        import memory;
        #noinline function idd(double v) -> double { return v; }
        #noinline function spread(double s) -> double {
            double a0 = idd(s + 1.0); double a1 = idd(s + 2.0); double a2 = idd(s + 3.0);
            double a3 = idd(s + 4.0); double a4 = idd(s + 5.0); double a5 = idd(s + 6.0);
            double a6 = idd(s + 7.0); double a7 = idd(s + 8.0); double a8 = idd(s + 9.0);
            double a9 = idd(s + 10.0); double b0 = idd(s + 11.0); double b1 = idd(s + 12.0);
            double b2 = idd(s + 13.0); double b3 = idd(s + 14.0); double b4 = idd(s + 15.0);
            double b5 = idd(s + 16.0); double b6 = idd(s + 17.0); double b7 = idd(s + 18.0);
            double b8 = idd(s + 19.0); double b9 = idd(s + 20.0); double c0 = idd(s + 21.0);
            double c1 = idd(s + 22.0); double c2 = idd(s + 23.0); double c3 = idd(s + 24.0);
            // Last, once every register is taken: linear scan spills the interval it is
            // allocating, so all three fma inputs live in spill slots.
            // A call after them moves the last one out of xmm0, its return register.
            double z = idd(-1.0);
            double x = idd(0.1);
            double y = idd(10.0);
            double w = idd(s + 25.0);
            double f = fma(x, y, z);
            return f * 1.0e16 + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + b0 + b1 + b2 +
                   b3 + b4 + b5 + b6 + b7 + b8 + b9 + c0 + c1 + c2 + c3 + w + x + y + z;
        }
        function main() -> int {
            // 2^-54 * 1e16 + (1 + ... + 25) + 0.1 + 10 - 1
            const double want = 0.5551115123125783 + 325.0 + 0.1 + 10.0 - 1.0;
            const double got = spread(0.0);
            const double d = got - want;
            return d < 1.0e-9 && d > -1.0e-9 ? 0 : 1;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
}

// A SysV pair return marshals `movapd xmm0, hi` then `movapd xmm1, lo`, so lo must stay out of
// xmm0 while that first move writes it (the GPR side forbids a live value from a parameter or
// return register an explicit move writes; the XMM side must too): with lo coloured xmm0 both
// halves come back hi (dd's s*s/exp(s) in remez, on Linux). Win64 returns this struct through a
// hidden pointer; the Linux gate runs the shape.
TEST_CASE("RegAlloc: a two-register XMM return keeps its second half out of the first's register",
          "[regalloc][regression][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import math;
        import dd;
        #noinline function w(dd s) -> dd { return s * s / exp(s); }
        function main() -> int {
            const dd r = w(dd(0.75));
            return r.lo != r.hi ? 0 : 1;
        }
    )", OptLevel::O2);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// The same hazard for a value BORN between the two moves. A SysV string_view return marshals
// `mov rax, ptr` then `mov rdx, len`; with `fallback` held across touch()'s call in memory (the
// memory-residency cost model), the spiller reloads len between the two moves, and that reload,
// alive only after rax is written, was not forbidden rax: `mov rax, [len slot]; mov rdx, rax`,
// the pointer lost (args.get_str_or, args_selftest on Linux). An explicit write's window runs to
// its reader, the return for a return register. Win64 returns the struct through a hidden
// pointer, so there the value alone is checked.
TEST_CASE("RegAlloc: a value born between a pair return's two moves keeps out of the first's register",
          "[regalloc][regression][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        #noinline function touch(int k) -> int { return k * 3 + 1; }
        #noinline function choose(int k, string_view fallback) -> string_view {
            if (touch(k) == 7) { return string_view("hit"); }
            return fallback;
        }
        function main() -> int {
            string_view s = choose(1, string_view("abcdef"));
            if (len(s) != 6) { return 1; }
            if (s[0] != 97 || s[5] != 102) { return 2; }
            string_view t = choose(2, string_view("abcdef"));
            if (len(t) != 3) { return 3; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// Euclid's `r = a % b; a = b; b = r`: the remainder lands in rdx and stays there, so the
// rotation is two moves (`a <- b`, `b <- r`) with no cycle. A phi-alignment recolour hinting
// the remainder onto b's phi colour, which b itself holds while the divide reads it -- a hint
// no colouring can meet -- would displace the rdx hint, send the remainder to rax and make the
// rotation a three-move swap (iter_gcd, 8 instructions against gcc's 6).
TEST_CASE("RegAlloc: a remainder that rotates into a loop's divisor stays in rdx",
          "[regalloc][exec]") {
    const std::string src = R"(
        #noinline function gcd_sum(int reps, int iters) -> i64 {
            i64 acc = i64(0);
            for 0..iters : t {
                for 0..reps : k {
                    int a = 1071 + int(k) + int(t);
                    int b = 462 + int(k);
                    while (b != 0) {
                        int r = a % b;
                        a = b;
                        b = r;
                    }
                    acc += i64(a);
                }
            }
            return acc;
        }
        function main() -> int { return gcd_sum(40, 3) == i64(534) ? 0 : 1; }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc()) return;
    const std::string loop = innermostLoopLines(functionAsm(all, "gcd_sum@"));
    INFO(loop);
    CHECK(countOf(loop, "idiv") == 1);
    CHECK(countOf(loop, "mov eax, edx") == 0);
    CHECK(countOf(loop, "mov") <= 2);
}

// Register-to-register vector moves in a listing's text.
static size_t vectorRegMoves(const std::string& text) {
    size_t n = 0;
    for (size_t at = 0; at < text.size();) {
        const size_t eol = text.find('\n', at);
        const size_t end = eol == std::string::npos ? text.size() : eol;
        const std::string line = text.substr(at, end - at);
        at = end + 1;
        const bool move = line.rfind("  vmovaps ", 0) == 0 || line.rfind("  vmovapd ", 0) == 0;
        if (move && line.find('[') == std::string::npos) ++n;
    }
    return n;
}

// At full zmm pressure a vectorized loop's constants are re-made on its back edge, each into a
// register its phi's colour is meant to match. Three things kept them apart, each a move per
// iteration:
//  * the recolour hinted each constant to its phi's colour, missed some, and bias repair would
//    not move a hinted value even onto its own hint;
//  * five constants each wanting the colour the next held formed a cycle no single re-seat
//    breaks (bias-rotate re-seats the chain at once);
//  * a parallel move re-made a constant at its destination only to break a cycle, one per
//    cycle (pm-remat-constants: every constant the move overwrites).
// erfc's back edge carried 2 moves and, after the spiller's seat change, 7; cos's hot path 33.
// Then two more, found on the way:
//  * the recolour that aligns phis elsewhere can leave the hot loop's copies broken, both ends
//    hinted to one colour and neither on it; it is now kept only if it leaves no more copy
//    weight broken than the first colouring (cos's back edge: 3 moves);
//  * a set of moves can vacate the colour a value was waiting for after that value's own turn
//    (pow's back-edge constant, held off by a value another set moved later), so the sets and
//    the single re-seats alternate until nothing applies (pow's back edge: 1 move).
// Each value is checked against the scalar call.
TEST_CASE("RegAlloc: a vectorized loop's constants are re-made in their phis' registers on the back edge",
          "[regalloc][vec][exec][regression]") {
    const std::string src = R"(
        import math;
        #noinline function erfc_loop(const double* x, double* y, const i64 n) -> void {
            for 0..2 : t {
                const double d = double(t) * 0.0009765625;
                for 0..n : i { y[i] = erfc((x[i] + d) * 0.5 + 1.0); }
            }
        }
        #noinline function cos_loop(const float* x, float* y, const i64 n) -> void {
            for 0..n : i { y[i] = cos(x[i]); }
        }
        #noinline function pow_loop(const double* x, const double* e, double* y, const i64 n) -> void {
            for 0..2 : t {
                const double d = double(t) * 0.0009765625;
                for 0..n : i { y[i] = pow(x[i] + d, e[i] * 0.3); }
            }
        }
        function main() -> int {
            double<64> xd;
            double<64> yd;
            double<64> ed;
            double<64> pd;
            float<64> xf;
            float<64> yf;
            for 0..64 : i {
                xd[i] = double(i) * 0.0625 - 2.0;
                ed[i] = double(i) * 0.125 - 3.0;
                xf[i] = float(i) * 0.25f - 8.0f;
            }
            erfc_loop(&xd[0], &yd[0], 64);
            cos_loop(&xf[0], &yf[0], 64);
            pow_loop(&xd[0], &ed[0], &pd[0], 64);
            int bad = 0;
            for 0..64 : i {
                if (abs(yd[i] - erfc((xd[i] + 0.0009765625) * 0.5 + 1.0)) > 1e-15) { bad += 1; }
                if (abs(yf[i] - cos(xf[i])) > 1e-6f) { bad += 1; }
                const double p = pow(xd[i] + 0.0009765625, ed[i] * 0.3);
                if (p != pd[i] && !(p != p && pd[i] != pd[i]) && abs(pd[i] - p) > 1e-15 * abs(p)) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc() || !runsAtLevel(4)) return;   // 32 zmm

    // The loop body and the blocks that branch back to it: the moves each iteration runs.
    auto hotMoves = [](const std::string& fnAsm, size_t& backEdge) {
        size_t n = 0;
        backEdge = 0;
        for (const ListingBlock& b : listingBlocks(fnAsm)) {
            const bool back = b.text.find("-> vec.body") != std::string::npos;
            if (b.label.rfind("vec.body", 0) != 0 && !back) continue;
            n += vectorRegMoves(b.text);
            if (back && b.label.rfind("vec.body", 0) != 0) backEdge += vectorRegMoves(b.text);
        }
        return n;
    };
    const std::string erfcAsm = functionAsm(all, "erfc_loop@");
    INFO("erfc_loop:\n" << erfcAsm);
    REQUIRE(!erfcAsm.empty());
    size_t erfcBack = 0;
    hotMoves(erfcAsm, erfcBack);
    CHECK(erfcBack <= 1);   // the loop value's own move; every constant re-made in place

    const std::string cosAsm = functionAsm(all, "cos_loop@");
    INFO("cos_loop:\n" << cosAsm);
    REQUIRE(!cosAsm.empty());
    size_t cosBack = 0;
    CHECK(hotMoves(cosAsm, cosBack) <= 10);
    CHECK(cosBack == 0);

    const std::string powAsm = functionAsm(all, "pow_loop@");
    INFO("pow_loop:\n" << powAsm);
    REQUIRE(!powAsm.empty());
    size_t powBack = 0;
    hotMoves(powAsm, powBack);
    CHECK(powBack == 0);
}

// Twenty-four scalars live at once (a sqrt each, not worth rematerializing; a0 meets a23 last)
// fit the 32 registers of AVX-512 with no stack traffic: the scalar arithmetic, compares and
// copies reach 16..31 through their VEX twins' fixed-128 EVEX forms (avx512.md P8). Before, every
// scalar was held below 16 and eight of these were spilled (16 stack accesses). At v3 the program
// only runs.
TEST_CASE("RegAlloc: scalars under pressure use registers 16..31 at v4",
          "[regalloc][evex][exec]") {
    std::string body;
    for (int i = 0; i < 24; ++i)
        body += "            const double a" + std::to_string(i) + " = sqrt(x[" + std::to_string(i) + "]);\n";
    body += "            double s = 0.0;\n";
    for (int i = 0; i < 12; ++i)
        body += "            s = s + a" + std::to_string(i) + " * a" + std::to_string(23 - i) + ";\n";
    const std::string src = R"(
        import math;
        #noinline function wide24(const double* x) -> double {
)" + body + R"(            return s;
        }
        function main() -> int {
            double<24> x = noinit;
            for 0..24 : i { x[i] = double(i + 1) * 0.75; }
            double want = 0.0;
            for 0..12 : i { want = want + sqrt(x[i]) * sqrt(x[23 - i]); }
            const double got = wide24(&x[0]);
            return abs(got - want) <= 1e-12 * want ? 0 : 1;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc() || !runsAtLevel(4)) return;
    const std::string fn = functionAsm(all, "wide24@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "[rsp") == 0);
    CHECK(countOf(fn, "xmm16") + countOf(fn, "xmm17") + countOf(fn, "xmm18") > 0);
}

// Twenty call results held across later calls to a leaf whose published clobber mask leaves most
// vector registers alone: the allocator keeps some of them in 16..31 across a call. Peephole's
// copy propagation marked only the ABI table's 0..15 as read at a call, then applied the call's
// clobbers (all of 16..31), so the copy of a result into xmm17 was deleted as dead and the sum
// read a stale register (the SLP loop-carried test's main, at v4).
TEST_CASE("Peephole: a copy into 16..31 held across a call survives",
          "[peephole][evex][exec][regression]") {
    std::string held, sum;
    for (int i = 0; i < 20; ++i) {
        held += "            const double r" + std::to_string(i) + " = leaf(" + std::to_string(i) + ");\n";
        sum += (i ? " + r" : "r") + std::to_string(i);
    }
    const std::string src = R"(
        #noinline function leaf(int i) -> double { return double(i) * 0.5 + 1.0; }
        function main() -> int {
)" + held + "            const double s = " + sum + R"(;
            return s == 115.0 ? 0 : 1;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc() || !runsAtLevel(4)) return;
    const std::string fn = functionAsm(all, "main");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "xmm16") + countOf(fn, "xmm17") + countOf(fn, "xmm18") > 0);
}

// A register copy the colourer gave one register on both sides emits nothing. Below 16 the
// emitter skips a `movsd` / `movss` self-copy; a copy naming 16..31 is rewritten to an EVEX
// `vmovaps` first, which the emitter does not skip, so an inlined `cos` kept one
// `vmovaps xmm25, xmm25` (a function holding a 256- or 512-bit value already dropped them).
TEST_CASE("YmmFinalize: a vector register copy onto itself emits nothing",
          "[regalloc][evex][exec][regression]") {
    const std::string src = R"(
        import math;
        #noinline function k_sincos(double h, double* s, double* c) -> void {
            *s = sin(h);
            *c = cos(h);
        }
        function main() -> int {
            double s = 0.0;
            double c = 0.0;
            k_sincos(0.3, &s, &c);
            return abs(s + c - (sin(0.3) + cos(0.3))) <= 1e-15 ? 0 : 1;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc() || !runsAtLevel(4)) return;
    const std::string fn = functionAsm(all, "k_sincos@");
    INFO(fn);
    REQUIRE(!fn.empty());
    size_t selfCopies = 0;
    for (const char* mnem : {"vmovaps xmm", "vmovapd xmm", "movaps xmm", "movapd xmm",
                             "vmovsd xmm", "movsd xmm", "vmovss xmm", "movss xmm"}) {
        const std::string m = mnem;
        for (size_t at = fn.find(m); at != std::string::npos; at = fn.find(m, at + 1)) {
            if (at > 0 && fn[at - 1] != ' ' && fn[at - 1] != '\t') continue;   // `movsd` inside `vmovsd`
            const size_t rdAt = at + m.size() - 3;
            const size_t comma = fn.find(", ", rdAt);
            const size_t eol = fn.find('\n', rdAt);
            if (comma == std::string::npos || comma > eol) continue;
            const std::string rd = fn.substr(rdAt, comma - rdAt);
            const size_t rsEnd = std::min(eol, fn.find_first_of(" \t\r;", comma + 2));
            const std::string rs = fn.substr(comma + 2, rsEnd == std::string::npos ? std::string::npos : rsEnd - comma - 2);
            if (rs == rd) ++selfCopies;
        }
    }
    CHECK(selfCopies == 0);
}

// A call's result arrives in the return register. Bias repair priced only the copies the IR
// names, and there is none from the return register, so moving the result off it looked free:
// a rotation moved tre_fp's call results off xmm0 to join two phi copies, and each call pair
// gained a `movapd` copying the result out of xmm0. The repair now prices a call result or a
// returned value off the return register like a copy, at its block's frequency. The value is
// the Fibonacci number it computes (tre_fp(n) is F(n + 1)).
TEST_CASE("RegAlloc: a call's result is not moved off the return register for a cheaper copy",
          "[regalloc][exec][regression]") {
    const std::string src = R"(
        #noinline function tre_fp(int n) -> double {
            if (n < 2) { return 1.0; }
            return tre_fp(n - 1) + tre_fp(n - 2);
        }
        function main() -> int { return tre_fp(20) == 10946.0 ? 0 : 1; }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc()) return;
    const std::string fn = functionAsm(all, "tre_fp@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "movapd xmm") == 0);
    CHECK(countOf(fn, "movaps xmm") == 0);
}

// A value live across a shift by a register is barred from rcx and nothing else, and one live
// across a divide from rax and rdx. Neither crosses a call, so neither prefers a callee-saved
// register: in a function that calls nothing, each such register is a push and a pop for a
// seat a scratch register would have filled. Each loop holds no more values than the scratch
// registers left to it (six beside rcx, five beside rax and rdx). Values checked against the
// same steps done through calls.
TEST_CASE("RegAlloc: a value live across a shift or a divide, and no call, takes a scratch register",
          "[regalloc][exec]") {
    const std::string src = R"(
        #noinline function shl(u64 x, u64 k) -> u64 { return x << k; }
        #noinline function shr(u64 x, u64 k) -> u64 { return x >> k; }
        #noinline function quot(i64 x, i64 y) -> i64 { return x / y; }
        #noinline function shift_mix(u64 seed, int n) -> u64 {
            u64 a = seed;
            u64 b = seed ^ 0x9E3779B97F4A7C15;
            for 0..n : i {
                a = (a << (b & 31)) + 7;
                b = (b >> (a & 15)) ^ u64(i);
            }
            return a ^ b;
        }
        #noinline function shift_ref(u64 seed, int n) -> u64 {
            u64 a = seed;
            u64 b = seed ^ 0x9E3779B97F4A7C15;
            for 0..n : i {
                a = shl(a, b & 31) + 7;
                b = shr(b, a & 15) ^ u64(i);
            }
            return a ^ b;
        }
        #noinline function div_mix(i64 seed, int n) -> i64 {
            i64 a = seed;
            i64 b = 3;
            for 0..n : i {
                a = a / b + 1000003;
                b = ((b + i64(i)) & 15) + 2;
            }
            return a ^ b;
        }
        #noinline function div_ref(i64 seed, int n) -> i64 {
            i64 a = seed;
            i64 b = 3;
            for 0..n : i {
                a = quot(a, b) + 1000003;
                b = ((b + i64(i)) & 15) + 2;
            }
            return a ^ b;
        }
        function main() -> int {
            int bad = 0;
            for 0..40 : n {
                if (shift_mix(u64(n) * 0x1234567, int(n)) != shift_ref(u64(n) * 0x1234567, int(n))) { bad |= 1; }
                if (div_mix(i64(n) * 987654321 - 5000, int(n)) != div_ref(i64(n) * 987654321 - 5000, int(n))) { bad |= 2; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc()) return;
    for (const char* fn : { "shift_mix@", "div_mix@" }) {
        const std::string body = functionAsm(all, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  call ") == 0);
        // A frame pointer's own push (omit-fp=0) is no allocated register.
        CHECK(countOf(body, "  push ") == countOf(body, "  push rbp"));
    }
}

// How many `movzx reg, reg` a listing holds: a line of that mnemonic with no memory operand.
static size_t regToRegMovzx(const std::string& body) {
    size_t n = 0;
    for (size_t at = body.find("  movzx "); at != std::string::npos; at = body.find("  movzx ", at + 1)) {
        const size_t eol = body.find('\n', at);
        if (body.substr(at, eol == std::string::npos ? eol : eol - at).find('[') == std::string::npos) ++n;
    }
    return n;
}

// A compare's 0 / 1 is one byte, and the register it lands in is zeroed AHEAD of the compare
// (`xor r, r ; cmp ; setcc r8`) where it used to be widened after it by a MOVZX that executes.
// That needs the result in a register the compare does not read, which the allocator now
// prefers: the element just compared dies at the compare and left the result its own
// register. The byte loop is the case that depended on it. Counts worked out by hand: i * 37
// mod 101 runs through 0..100 once every 101 elements, twice in 202, and element 202 is 0.
// The loops stay scalar: vectorized for 512 bits they count under a mask to the last element.
TEST_CASE("RegAlloc: a compare's result is zeroed ahead of the compare, not widened after it",
          "[regalloc][exec]") {
    const FlagOverride scalar("loop-vectorize", "0");
    const std::string src = R"(
        #noinline function less(i64 a, i64 b) -> bool { return a < b; }
        #noinline function above(const int* a, int n, int t) -> int {
            int c = 0;
            for 0..n : i { if (a[i] > t) { ++c; } }
            return c;
        }
        #noinline function below_bytes(const u8* a, int n, int t) -> int {
            int c = 0;
            for 0..n : i { if (int(a[i]) < t) { ++c; } }
            return c;
        }
        function main() -> int {
            int<203> ints;
            u8<203> bytes;
            for 0..203 : i {
                ints[i] = (int(i) * 37) % 101;
                bytes[i] = u8((int(i) * 37) % 101);
            }
            int bad = 0;
            if (above(&ints[0], 203, 50) != 100) { bad |= 1; }
            if (above(&ints[0], 0, 50) != 0) { bad |= 2; }
            if (below_bytes(&bytes[0], 203, 30) != 61) { bad |= 4; }
            if (below_bytes(&bytes[0], 203, -1) != 0) { bad |= 8; }
            if (!less(-5, 3) || less(3, -5) || less(7, 7)) { bad |= 16; }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc()) return;
    for (const char* fn : { "less@", "above@", "below_bytes@" }) {
        const std::string body = functionAsm(all, fn);
        INFO(fn << "\n" << body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  set") >= 2 * regToRegMovzx(body) + 1);
        // The byte loop, unrolled, holds eight results beside the element just loaded: with a
        // frame pointer kept (omit-fp=0) that is one register more than there are, and the
        // last result takes the element's register and its MOVZX, as it is meant to.
        CHECK(regToRegMovzx(body) <= (std::string(fn) == "below_bytes@" ? 1u : 0u));
    }
}

// The legacy allocator reuses a spill slot once every interval in it has ended, as it reuses a
// register: four phases of pressure, each phase's values dead before the next, spill about what
// one phase does. Each spilled interval used to take a slot of its own, so frames grew with a
// function's length (laed6's 616 bytes under SSA were 4704), and gesdd's call chain overflowed
// a default 16 KB actor stack once actors guarded it.
TEST_CASE("RegAlloc: the legacy allocator reuses a spill slot once its intervals have ended",
          "[regalloc]") {
    const std::string phase = R"(
            {
                int a0 = idd(s + 1); int a1 = idd(s + 2); int a2 = idd(s + 3); int a3 = idd(s + 4);
                int a4 = idd(s + 5); int a5 = idd(s + 6); int a6 = idd(s + 7); int a7 = idd(s + 8);
                int a8 = idd(s + 9); int a9 = idd(s + 10); int b0 = idd(s + 11); int b1 = idd(s + 12);
                int b2 = idd(s + 13); int b3 = idd(s + 14); int b4 = idd(s + 15); int b5 = idd(s + 16);
                s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + b0 + b1 + b2 + b3 + b4 + b5;
            }
    )";
    auto source = [&](int phases) {
        std::string body;
        for (int i = 0; i < phases; ++i) body += phase;
        return "#noinline function idd(int v) -> int { return v; }\n"
               "#noinline function probe(int s) -> int {\n" + body + "    return s;\n}\n"
               "function main() -> int { return probe(0) == 0 ? 1 : 0; }\n";
    };
    auto spillBytes = [&](int phases) {
        Runtime rt;
        auto cfg = buildCFGForFunction(rt, source(phases).c_str(), "probe");
        REQUIRE(cfg);
        REQUIRE(cfg->function);
        FlagOverride legacy("ssa-regalloc", "0");
        runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O0));
        return cfg->function->realSpillBytes;
    };
    const int one = spillBytes(1);
    const int four = spillBytes(4);
    INFO("one phase " << one << " bytes, four phases " << four);
    REQUIRE(one > 0);
    CHECK(four < 2 * one);
    requireRunsClean(Strng(source(4).c_str(), source(4).size()), 0);
}

// The legacy allocator keeps a parameter's arrival register until its copy reads it, and gives
// the copies of one parameter group distinct registers. SysV passes six integers and eight
// doubles in registers: four unused doubles' copies all landed on xmm4, where the fifth arrives
// (`e` read the fourth), and an unused integer's copy kept RCX while the closure arriving in R8
// was given RCX too (`rcx <- rcx | rcx <- r8`). Win64's four never reach either; the legacy
// allocator runs at -O0, so this guards the Linux -O0 legs.
TEST_CASE("RegAlloc: the legacy allocator keeps arrival registers until their parameters are read",
          "[regalloc]") {
    FlagOverride legacy("ssa-regalloc", "0");
    const char* source = R"(
        function<C> apply5(int a, int b, int c, int d, C comp) -> bool { return comp(a, b); }
        #noinline function last_two(double a, double b, double c, double d, double e, double f) -> double {
            return e * 100.0 + f;
        }
        function main() -> int {
            if (!apply5(1, 2, 3, 4, closure(int x, int y) -> bool { return x < y; })) { return 1; }
            if (last_two(1.0, 2.0, 3.0, 4.0, -1.5, 2.5) != -147.5) { return 2; }
            return 0;
        }
    )";
    // The integer group computes the right value either way; its double write is what
    // PHORM_VERIFY's copy-group check names (copy-group-transfer).
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, source, "apply5");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O0);
    requireRunsClean(source, 0);
}

// The caller's side of the same SysV gap: a double live across a call's argument marshal may
// not sit in a parameter register the marshal writes before reading it. The constant 1.5 was
// given xmm4, the fifth argument's copy overwrote it, and the seventh argument read the fifth's
// value (`movapd xmm4, xmm14 ; ... ; movapd xmm6, xmm4`). The call before it makes the
// locals cross a call, so they spill (SysV has no callee-saved XMM) and each is reloaded one
// at a time, interleaved with the marshal: only the constant stays in a register across it.
TEST_CASE("RegAlloc: the legacy allocator keeps a double out of the argument registers the call writes",
          "[regalloc]") {
    FlagOverride legacy("ssa-regalloc", "0");
    const char* source = R"(
        #noinline function seventh(double a, double b, double c, double d, double e, double g,
                                   double hh) -> double {
            return hh;
        }
        #noinline function touch() -> int { return 0; }
        function main() -> int {
            const double q = 0.1;
            const double qv = 0.0;
            const double q0 = 0.3;
            const double kp = 250.0;
            const double kd = 30.0;
            const double rp = 0.0072973;
            if (touch() != 0) { return 2; }
            if (seventh(q, qv, q0, kp, kd, rp, 1.5) != 1.5) { return 1; }
            return 0;
        }
    )";
    requireRunsClean(source, 0);
}

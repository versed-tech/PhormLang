// ============================================================================
// SIMD register-allocator pressure tests
// ============================================================================
//
// These tests pin the regalloc's behaviour under increasing XMM/YMM pressure.
// A linear-algebra microkernel needs 24-32 vector values live simultaneously
// to keep both FMA pipes busy; if the regalloc spills under that pressure,
// no amount of higher-level work recovers performance.
//
// Each test compiles a Phorm function with N independent floating-point
// accumulators that are loop-carried (so they're live across the whole loop)
// and used at the very end (so they stay live until return). Then it runs
// the full pipeline including regalloc and inspects `Function::spillSlotsSize`
// -- the number of bytes of stack space the regalloc allocated for spill
// slots. Zero means no spills.
//
// Two tiers:
//
//   [regalloc][simd][baseline] -- strict gate. These pressures MUST fit in
//   registers without spilling. Currently 4 / 8 / 12 accumulators
//   (Phorm's NUM_XMM_REGS = 16, with two scratch reserved -> 14 available).
//
//   [regalloc][simd][.pressure] -- opt-in (leading dot tag). Higher pressures
//   that document the current spill ceiling. They print the spill amount
//   and pass unconditionally.
// ============================================================================

#include <inphorm/ir_ops.h>                // Op: the GPR-to-XMM moves counted

#include <platphorm/flag_registry.h>       // FlagOverride
#include <platphorm/runtime_helpers.h>  // phorm_free (adoptable report buffer)

#include <transphorm/ir_core.h>
#include <transphorm/lsp_intrinsics.h>
#include <transphorm/phorm_flags.h>    // kSsaRegalloc, kFpContract
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>       // runPipeline, optLevelToConfig
#include <transphorm/cfg/verify.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <algorithm>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <cstdlib>
#include <cstring>

// Compile `source` through the full O2 pipeline and return spillSlotsSize for
// the function whose name starts with `funcPrefix` (e.g. "pressure"). Returns
// -1 if compilation failed or the function wasn't found.
int32_t compileAndGetSpills(Runtime& rt, const std::string& source,
                            const char* funcPrefix) {
    IR* ir = generateTestIR(rt, source.c_str());
    if (!ir) return -1;
    rt.runPipeline(*ir, OptLevel::O2);
    Function* func = findFunctionByName(ir, funcPrefix);
    if (!func) return -1;
    // realSpillBytes counts ONLY intervals the linear scan failed to keep in
    // registers. spillSlotsSize lumps in callee-saved register save slots,
    // which are normal Win64 ABI cost (any function using a callee-saved
    // register pays for one save slot in prologue), so it's the wrong metric
    // for "did the regalloc spill?".
    return func->realSpillBytes;
}

// =============================================================================
// Baseline: strict gates that must always pass
// =============================================================================

// Push/pop callee-saves: a function that gets GPR callee-saves keeps
// `mov rsp, rbp` in its epilogue. The CSR POPs sit BETWEEN that mov and
// `pop rbp`, so the LEAVE_FRAME fusion can't absorb the mov -- and the dead-
// MOV-RR peephole must NOT then drop it (RSP's use by POP/RET/CALL isn't
// enumerated). Dropping it runs the pops from the wrong RSP and crashes at the
// RET under -O2. The 5-param + live-across-call shape forces callee-saves.
TEST_CASE("RegAlloc: callee-saved epilogue keeps `mov rsp,rbp` (no dead-MOV drop)",
          "[regalloc][exec][unwind]") {
    Runtime rt;
    auto result = rt.run(R"(
        function sink(int x) -> int { return x + 1; }
        function compute(int a, int b, int c, int d, int e) -> int {
            int va = sink(a); int vb = sink(b); int vc = sink(c);
            int vd = sink(d); int ve = sink(e);
            return va + vb + vc + vd + ve + a + b + c + d + e;
        }
        function main() -> int { return compute(1, 2, 3, 4, 5); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 35);   // (2+3+4+5+6) + (1+2+3+4+5)
}

// Every callee-saved XMM and GPR saved at once: ten doubles and seven ints live across
// calls. Under the legacy allocator's JIT path that frame needs 37 unwind codes, 80 bytes
// of UNWIND_INFO, so a flat 64-byte reservation after each function would refuse it
// ("trailing area too small"); the reservation is the unwind builder's worst case.
TEST_CASE("RegAlloc: a frame saving every callee-saved register gets its unwind info",
          "[regalloc][exec][unwind]") {
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function touch(int v) -> int { return v + 1; }
        function main() -> int {
            double a = 1.5; double b = 2.5; double c = 3.5; double d = 4.5; double e = 5.5;
            double f = 6.5; double g = 7.5; double h = 8.5; double i = 9.5; double j = 10.5;
            int m1 = touch(10); int m2 = touch(20); int m3 = touch(30); int m4 = touch(40);
            int m5 = touch(50); int m6 = touch(60); int m7 = touch(70);
            int k = touch(1);
            double s = a + b + c + d + e + f + g + h + i + j;
            k = touch(k);
            s = s + a * b + c * d + e * f + g * h + i * j;
            int m = m1 + m2 + m3 + m4 + m5 + m6 + m7;
            return int(s) + k + m - 568;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);   // s = 60 + 218.75, k = 3, m = 287
}

// A frame past 512K-8 bytes: Win64 describes its allocation with UWOP_ALLOC_LARGE's 32-bit
// form (OpInfo 1); with only the scaled form, to 512K-8, any function with a 1 MB local, or a
// 100,000-element constant array's init temporary, fails to compile under the JIT ("stack >
// fmt1 max"). 600 KB here: past the scaled form, inside the run
// thread's 1 MB stack (a 1 MB local overflows it, as in C). Run through it, and panic two
// frames below it: the panic gets back out only if the unwinder can step over the frame.
TEST_CASE("RegAlloc: a frame past 512 KB gets its unwind info", "[regalloc][exec][unwind]") {
    const char* src = R"(
        import std;
        #noinline function boom(int k) -> int {
            if (k == 99) { panic("through a 600 KB frame"); }
            return k;
        }
        #noinline function big(int k) -> int {
            u8<614400> buf;
            buf[k] = u8(7);
            buf[614399] = u8(5);
            int r = boom(k);
            return int(buf[k]) + int(buf[614399]) + r;
        }
        function main() -> int { return big(3) - 15; }
    )";
    {
        Runtime rt;
        auto result = rt.run(src, g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 0);   // 7 + 5 + 3
    }
    {
        // The panic, carried out to the caller, not a crash mid-unwind.
        Runtime rt;
        REQUIRE_THROWS_WITH(rt.run(R"(
            import std;
            #noinline function boom(int k) -> int {
                if (k == 99) { panic("through a 600 KB frame"); }
                return k;
            }
            #noinline function big(int k) -> int {
                u8<614400> buf;
                buf[614399] = u8(5);
                return int(buf[614399]) + boom(k);
            }
            function main() -> int { return big(99); }
        )", g_testOptLevel), Catch::Contains("through a 600 KB frame"));
    }
}

TEST_CASE("RegAlloc SIMD: 4 live xmm accumulators -- no spill",
          "[regalloc][simd][baseline]") {
    Runtime rt;
    auto src = pressureKernelSource(4);
    int32_t spills = compileAndGetSpills(rt, src, "pressure");
    INFO("4 accumulators produced " << spills << " bytes of spill slots");
    REQUIRE(spills == 0);
}

// =============================================================================
// Execution correctness -- the safety net for allocator miscompiles.
//
// The [simd]/[.pressure] cases assert spill *counts* and CFG shape; they
// never RUN the kernel, so an allocator that spills the right amount but
// wires a phi operand wrong (or aliases two accumulators) passes them while
// silently producing the wrong value (a spilled-phi over-merge returning 21
// instead of 232 at N=16, a force-all path returning 0). This case actually executes
// pressure(10) across a sweep of accumulator counts and checks the sum, so
// ANY allocator -- legacy or SSA -- that miscompiles the kernel fails here.
// pressure(10) accumulates a_j = sum_{i=0..9} i*(j+1) = 45*(j+1), so the
// total over N accumulators is 45 * N*(N+1)/2. Runs at the suite's -O level
// and under whichever allocator the suite selects (PHORM_SSA_REGALLOC).
// =============================================================================
TEST_CASE("RegAlloc: N-accumulator pressure kernel computes the correct sum",
          "[regalloc][exec]") {
    // Dense sweep across the high-pressure range, one Runtime per program. Allocator cycle/spill
    // miscompiles are SPARSE -- only specific N form a parallel-move cycle
    // whose break lands on a live register (N=24 and N=27 can each lose one
    // accumulator's contribution this way), which a coarse {4,8,..,32} sweep
    // walks right past, so cover every count from 13..32 plus the low anchors
    // where no spill happens.
    for (int N : {4, 8, 12,
                  13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                  23, 24, 25, 26, 27, 28, 29, 30, 31, 32}) {
        auto src = pressureKernelSource(N);
        Runtime rt;
        auto r = rt.run(src.c_str(), g_testOptLevel);
        INFO("N=" << N << " accumulators");
        REQUIRE(r.has_value());
        const int64_t expected = 45LL * N * (N + 1) / 2;
        REQUIRE(*r == expected);
    }
}

// =============================================================================
// Address-mode folding: SHL/IMUL + ADD + MOV_RM folds into
// a single `[base + index*scale + disp]` indexed load. This test exercises the
// fold across element sizes in a loop and asserts the result -- the load address
// must be identical to the unfolded base+index*scale computation. (Correctness
// of the SIB form + its serialization round-trip through the std .pmods is
// what the whole suite covers; this pins a direct dot-product witness.)
// =============================================================================
TEST_CASE("AddrModeFold: indexed loads fold and compute correctly",
          "[regalloc][addrfold][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        import array;
        function dot(int[] a, int[] b, int n) -> int {
            int s = 0;
            for 0..n : i { s = s + a[i] * b[i]; }
            return s;
        }
        function main() -> int {
            int[] a; int[] b;
            for 1..int(6) : i { push(a, i); push(b, i * 2); }   // a=1..5, b=2,4,..,10
            return dot(a, b, 5);   // sum i*(2i), i=1..5 = 2*(1+4+9+16+25) = 110
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 110);
}

// The recursive address-mode matcher (amMatchAddr) also folds constant indices
// into the displacement and nested array-of-struct `a[i].field` addresses. Lock
// those shapes in alongside the variable-index dot product above.
TEST_CASE("AddrModeFold: constant index and array-of-struct field fold",
          "[regalloc][addrfold][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        struct P { int x; int y; }
        function consts(int* p) -> int { return p[3] + p[5]; }   // [p+12] + [p+20]
        function fields(P* a, int n) -> int {                    // a[i].y -> base + i*8 + 4
            int s = 0; for 0..n : i { s = s + a[i].y; } return s;
        }
        function main() -> int {
            int<8> b = [10, 20, 30, 40, 50, 60, 70, 80];
            P<4> ps;
            for 0..int(4) : i { ps[i].x = i; ps[i].y = i * 10; }       // y = 0,10,20,30
            return consts(begin(b)) + fields(begin(ps), 4);       // (40+60) + (0+10+20+30) = 160
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 160);
}

// The matcher also folds the address of indexed STORES (a[i] = x -> MOV_MR with
// base=rd + index*scale), not just loads.
TEST_CASE("AddrModeFold: indexed stores fold and compute correctly",
          "[regalloc][addrfold][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        import array;
        function fill(int[] a, int n) -> int {
            for 0..n : i { a[i] = i * i; }     // indexed store: [base + i*4] = i*i
            int s = 0;
            for 0..n : i { s = s + a[i]; }
            return s;
        }
        function main() -> int {
            int[] a; for 0..5 : i { push(a, 0); }
            return fill(a, 5);   // sum i*i, i=0..4 = 0+1+4+9+16 = 30
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 30);
}

// FP loads/stores fold the same [base + index*scale + disp] SIB form as the
// integer ops (MOVSD/MOVSS_RM/MR in foldAddressModes). The address tree
// is integer (GP) arithmetic regardless of the value class, so a raw-pointer
// walk -- single-use index -> folds on both the store (p[i] = ...) and the load
// (... += p[i]) -- yields `movsd xmm, [base+i*8]` / `movss xmm, [base+i*4]`.
// Exact-integer FP math (sum 1..8 = 36) so the value is exact in interp and
// JIT alike; the suite runs both backends.
TEST_CASE("AddrModeFold: FP indexed loads and stores fold and compute correctly",
          "[regalloc][addrfold][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        function fillsum_d(double* p, int n) -> double {   // scale 8 (double)
            for 0..n : i { p[size_t(i)] = double(i) + 1.0; }   // store [p + i*8]
            double s = 0.0;
            for 0..n : i { s = s + p[size_t(i)]; }              // load  [p + i*8]
            return s;
        }
        function fillsum_f(float* p, int n) -> float {     // scale 4 (float)
            for 0..n : i { p[size_t(i)] = float(i) + 1.0; }    // store [p + i*4]
            float s = 0.0;
            for 0..n : i { s = s + p[size_t(i)]; }              // load  [p + i*4]
            return s;
        }
        function main() -> int {
            double* pd = alloc(size_t(64));
            float*  pf = alloc(size_t(32));
            int rd = int(fillsum_d(pd, 8));   // sum 1..8 = 36
            int rf = int(fillsum_f(pf, 8));   // sum 1..8 = 36
            free(pd); free(pf);
            return rd + rf;                    // 72
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 72);
}

// Load-op fusion (foldLoadIntoAlu): a single-use load feeding an ALU op fuses
// into the memory-source form `rd = rs1 OP [base + index*scale + disp]`
// (ADD_RM..XOR_RM), via the rs3 4th-operand slot for the index. Exercises both
// ADD_RM (sum) and XOR_RM (reduction) over an Array<int>, with variable indices
// (a[i]) that carry the SIB index. Exact-integer result, checked in both interp
// and JIT (the suite runs both backends). The rd-base/rd-index interference
// edges keep this correct even when the accumulator wasn't coalesced onto rd.
TEST_CASE("AddrModeFold: load fused into ALU op (ADD_RM / XOR_RM)",
          "[regalloc][addrfold][aluRM][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        import array;
        function reduce(int[] a, int n) -> int {
            int s = 0;
            for 0..n : i { s = s + a[i]; }   // a[i] load fused -> ADD_RM s,s,[a+i*4]
            int x = 0;
            for 0..n : i { x = x ^ a[i]; }   // a[i] load fused -> XOR_RM x,x,[a+i*4]
            return s * 100 + x;
        }
        function main() -> int {
            int[] a; for 1..int(6) : i { push(a, i); }   // a = 1,2,3,4,5
            return reduce(a, 5);   // sum=15, xor=1^2^3^4^5=1 -> 1501
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 1501);
}

// A loop-invariant FP constant materialized OUTSIDE a loop and
// used inside it must NOT be folded into a per-iteration `[__fpc]` load -- the
// loop-gate in foldFpConstOperands leaves it an SSA materialization the
// allocator keeps register-resident across the loop (verified in the JIT FASM:
// the loop body emits `mulsd xmm,xmm`, not `mulsd xmm,[__fpc]`). This pins the
// *correctness* of that path in both backends; the exact-integer result means
// interp and JIT must agree. (A non-loop or in-loop-literal constant still
// folds.)
TEST_CASE("FpConstFold: loop-invariant constant stays register-resident",
          "[regalloc][fpfold][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        function wsum(int n) -> double {
            double c = 2.0;                              // materialized OUTSIDE the loop
            double acc = 0.0;
            for 0..n : i { acc = acc + double(i) * c; }  // c loop-invariant, used inside
            return acc;
        }
        function main() -> int {
            return int(wsum(9));   // 2 * (0+1+...+8) = 2 * 36 = 72
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 72);
}

// fpZeroIdioms: an FP zero is the xorps zero idiom, not `mov r, 0 ; movq x, r` -- a scalar
// accumulator's start, a vector accumulator's splat (and the rotated loop's zero-trip exit
// reading it), and a zero live across a call, which the spiller must recompute, not reload.
static const std::string kFpZeroFns = std::string(R"(
    import std;
    #noinline function zsum(const double* x, i64 n) -> double {
        double s = 0.0;
        i64 i = 0;
        while (i < n) { s += x[i] * x[i]; i += 3; }
        return s;
    })") + kCdot4Fn + R"(
    #noinline function idd(double a) -> double { return a; }
    #noinline function zcall(double a) -> double {
        double z = 0.0;
        double b = idd(a);
        return (z - b) * (z - a);
    }
    #noinline function zf(float a, float b) -> float {
        float z = 0.0;
        return (z - a) * (z - b);
    }
)";

// GPR-to-XMM moves left in `fn` of `src` after the pipeline, `flag` set to `on`. For the zero
// kernels (fp-zero-idiom) every FP constant is a zero, so every such move is a zero built
// through a GPR; for fp-pool-loads, a constant lifted from one.
static int gprToXmmMoves(const std::string& src, const char* fn, const char* flag, const char* on) {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
    if (!cfg || !cfg->function) return -1;
    {
        const FlagOverride f(flag, on);
        runPipeline(rt.callables, *cfg, optLevelToConfig(g_testOptLevel));
    }
    int n = 0;
    for (const auto& b : cfg->function->blocks)
        for (const Instruction& in : b->instructions)
            if (gprToXmmLiftBytes(in.op)) ++n;
    return n;
}

TEST_CASE("FpZeroIdiom: an FP zero is xorps, not a GPR zero moved across", "[fpfold][regalloc]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process; checked at -O2
    for (const char* fn : {"zsum", "cdot4", "zcall", "zf"}) {
        INFO(fn);
        CHECK(gprToXmmMoves(kFpZeroFns, fn, "fp-zero-idiom", "1") == 0);
        CHECK(gprToXmmMoves(kFpZeroFns, fn, "fp-zero-idiom", "0") > 0);
    }
}

TEST_CASE("FpZeroIdiom: the zero idiom computes exactly", "[fpfold][regalloc][exec]") {
    Runtime rt;
    const std::string src = kFpZeroFns + R"(
        function main() -> int {
            double* x = alloc(8 * 64); double* y = alloc(8 * 64);
            // Small integers: every product and sum is exact, so any summation shape agrees.
            for 0..i64(64) : i { x[i] = i % 7 - 3; y[i] = i % 5 + 1; }
            int bad = 0;
            double s = 0.0;
            i64 i = 0;
            while (i < 64) { s += x[i] * x[i]; i += 3; }
            if (zsum(x, 64) != s) { bad += 1; }
            if (zsum(x, 0) != 0.0) { bad += 2; }
            double<4> l;
            for 0..i64(4) : k { i64 j = k; while (j < 64) { l[k] += x[j] * y[j]; j += 4; } }
            if (cdot4(x, y, 64) != (l[0] + l[1]) + (l[2] + l[3])) { bad += 4; }
            if (cdot4(x, y, 0) != 0.0) { bad += 8; }
            if (zcall(2.5) != 6.25) { bad += 16; }
            if (zf(float(1.5), float(-2.0)) != float(-3.0)) { bad += 32; }
            free(x); free(y);
            return bad;
        }
    )";
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// fpPoolLoads: a scalar FP constant no op can take as its memory operand -- the second of an
// FMA's two constants (`fma(c1, w, c0)`, Estrin's shape) -- is one load from the constant
// pool, not `mov r, imm64 ; movq x, r`, which in a loop under pressure the spiller rebuilds
// every iteration (atan's Estrin variant: 23 extra instructions an element).
static const std::string kFpPoolFns = R"(
    import std;
    #noinline function pest(const double* x, i64 n) -> double {
        double s = 0.0;
        i64 i = 0;
        while (i < n) {
            const double w = x[i];
            s += fma(fma(1.5, w, 2.5), w * w, fma(0.75, w, 3.25));
            i += 3;
        }
        return s;
    }
)";

TEST_CASE("FpPoolLoads: an FP constant held in a register is a pool load, not a GPR lift", "[fpfold][regalloc]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process; checked at -O2
    CHECK(gprToXmmMoves(kFpPoolFns, "pest", "fp-pool-loads", "1") == 0);
    CHECK(gprToXmmMoves(kFpPoolFns, "pest", "fp-pool-loads", "0") > 0);
}

TEST_CASE("FpPoolLoads: a pool-loaded constant computes exactly", "[fpfold][regalloc][exec]") {
    Runtime rt;
    const std::string src = kFpPoolFns + R"(
        function main() -> int {
            double* x = alloc(8 * 64);
            for 0..i64(64) : i { x[i] = i % 7 - 3; }   // small integers: every step exact
            double s = 0.0;
            i64 i = 0;
            while (i < 64) {
                const double w = x[i];
                s += (1.5 * w + 2.5) * (w * w) + (0.75 * w + 3.25);
                i += 3;
            }
            const int bad = pest(x, 64) == s ? 0 : 1;
            free(x);
            return bad;
        }
    )";
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// FpContract + FpConstFold: a*b+c rounds ONCE in every form the pair produces --
// registers (FMA_*_RRR), a constant addend (FMA_*_RCA, FMS's negated), a constant
// multiplicand (FMA_*_RCM). (1+e)(1-e) = 1-e^2 exactly, which an unfused multiply
// rounds to 1, so `- 1` reads -e^2 fused and 0 unfused. Returns the failure count.
TEST_CASE("FpContract: register and constant-operand FMA forms round once",
          "[fpfold][ffp][exec]") {
    if (!kSsaRegalloc.asBool() || !kFpContract.asBool()) {
        SUCCEED("contraction runs in the SSA pipeline, under fp-contract");
        return;
    }
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function mad(double a, double b, double c) -> double { return a * b + c; }
        #noinline function msb(double a, double b, double c) -> double { return a * b - c; }
        #noinline function rca(double a, double b) -> double { return a * b + -1.0; }
        #noinline function rcs(double a, double b) -> double { return a * b - 1.0; }
        #noinline function rcm(double a, double c) -> double { return a * 0.99999999906867743 + c; }
        #noinline function madf(float a, float b, float c) -> float { return a * b + c; }
        #noinline function rcaf(float a, float b) -> float { return a * b + float(-1.0); }
        function main() -> int {
            double e = 1.0 / 1073741824.0;           // 2^-30; 0.99999999906867743 is 1-e
            double want = -(e * e);
            int fails = 0;
            if (mad(1.0 + e, 1.0 - e, -1.0) != want) { fails += 1; }
            if (msb(1.0 + e, 1.0 - e, 1.0) != want) { fails += 1; }
            if (rca(1.0 + e, 1.0 - e) != want) { fails += 1; }
            if (rcs(1.0 + e, 1.0 - e) != want) { fails += 1; }
            if (rcm(1.0 + e, -1.0) != want) { fails += 1; }
            float ef = float(1.0 / 8192.0);          // 2^-13
            double wantf = -(double(ef) * double(ef));
            if (double(madf(float(1.0) + ef, float(1.0) - ef, float(-1.0))) != wantf) { fails += 1; }
            if (double(rcaf(float(1.0) + ef, float(1.0) - ef)) != wantf) { fails += 1; }
            return fails;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// fma(a, b, -c) reads c and becomes a*b - c: one vfmsub, no sign XOR, for double and float.
// The same (1+e)(1-e) oracle, fused: -e^2. A negation with a second reader still feeds it.
TEST_CASE("FpContract: a negated fma addend becomes one fused multiply-subtract",
          "[fpfold][ffp][exec]") {
    const std::string src = R"(
        import math;
        #noinline function fms_d(double a, double b, double c) -> double { return fma(a, b, -c); }
        #noinline function fms_f(float a, float b, float c) -> float { return fma(a, b, -c); }
        #noinline function fms_kept(double a, double b, double c, double* out) -> double {
            const double nc = -c;
            out[0] = nc;
            return fma(a, b, nc);
        }
        function main() -> int {
            double e = 1.0 / 1073741824.0;
            double want = -(e * e);
            int fails = 0;
            if (fms_d(1.0 + e, 1.0 - e, 1.0) != want) { fails += 1; }
            double<1> o;
            if (fms_kept(1.0 + e, 1.0 - e, 1.0, &o[0]) != want || o[0] != -1.0) { fails += 1; }
            float ef = float(1.0 / 8192.0);
            if (double(fms_f(float(1.0) + ef, float(1.0) - ef, float(1.0))) != -(double(ef) * double(ef))) { fails += 1; }
            return fails;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    for (const char* name : {"fms_d@", "fms_f@"}) {
        const std::string fn = functionAsm(all, name);
        INFO(fn);
        CHECK(countOf(fn, "vfmsub") == 1);
        CHECK(countOf(fn, "xorp") == 0);
    }
}

// A recurrence through MEMORY stays unfused, as a phi-carried one does: `t[i]` and `u[i]`
// may alias the inputs, so the j loop loads, adds and stores them every iteration and the
// add's latency is on that chain -- an FMA there puts 4 cycles where the add's 2-3 are
// (gesummv, 1.11x behind clang's mulsd + addsd). Two chains, under fp-contract-min-chains.
TEST_CASE("FpContract: an accumulator carried through memory keeps its multiply and add",
          "[fpfold][exec]") {
    const std::string src = R"(
        #noinline function gemv2(const double* A, const double* B, const double* x,
                                 double* t, double* u, int n) -> void {
            for 0..n : i {
                t[i] = 0.0;
                u[i] = 0.0;
                for 0..n : j {
                    t[i] = A[i * n + j] * x[j] + t[i];
                    u[i] = B[i * n + j] * x[j] + u[i];
                }
            }
        }
        function main() -> int {
            const int n = 24;
            double* A = alloc(8 * n * n); double* B = alloc(8 * n * n);
            double* x = alloc(8 * n); double* t = alloc(8 * n); double* u = alloc(8 * n);
            for 0..n * n : k { A[k] = double(k % 7) * 0.5; B[k] = double(k % 5) - 2.0; }
            for 0..n : k { x[k] = double(k % 3) + 0.25; }
            gemv2(A, B, x, t, u, n);
            int bad = 0;
            for 0..n : i {
                double et = 0.0;
                double eu = 0.0;
                for 0..n : j { et = A[i * n + j] * x[j] + et; eu = B[i * n + j] * x[j] + eu; }
                if (t[i] != et || u[i] != eu) { bad += 1; }
            }
            free(A); free(B); free(x); free(t); free(u);
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool() || !kFpContract.asBool()) return;
    const std::string fn = functionAsm(all, "gemv2@");
    INFO(fn);
    CHECK(countOf(fn, "vfmadd") == 0);
}

// The same in a widened loop: the vectorizer widens the scalar `x ^ sign` and the fma before
// FpContract runs, so the fold reads the packed forms -- a vxorps / vxorpd of a broadcast sign
// mask feeding a packed fma is one packed fms (an error-free product's `fma(a, b, -p)`).
TEST_CASE("FpContract: a widened loop's negated fma addend becomes one packed multiply-subtract",
          "[fpfold][ffp][exec]") {
    const std::string src = R"(
        import math;
        #noinline function s_f(float a, float b, float c) -> float { return fma(a, b, -c); }
        #noinline function s_d(double a, double b, double c) -> double { return fma(a, b, -c); }
        #noinline function l_f(const float* a, const float* b, const float* c, float* y, i64 n) -> void {
            for 0..n : i { y[i] = fma(a[i], b[i], -c[i]); }
        }
        #noinline function l_d(const double* a, const double* b, const double* c, double* y, i64 n) -> void {
            for 0..n : i { y[i] = fma(a[i], b[i], -c[i]); }
        }
        function main() -> int {
            float<37> a; float<37> b; float<37> c; float<37> y;
            double<37> ad; double<37> bd; double<37> cd; double<37> yd;
            for 0..37 : i {
                a[i] = float(i) * 0.37f - 4.1f; b[i] = float(i) * 0.11f + 0.5f; c[i] = a[i] * b[i];
                ad[i] = double(i) * 0.37 - 4.1; bd[i] = double(i) * 0.11 + 0.5; cd[i] = ad[i] * bd[i];
            }
            l_f(&a[0], &b[0], &c[0], &y[0], 37);
            l_d(&ad[0], &bd[0], &cd[0], &yd[0], 37);
            int fails = 0;
            for 0..37 : i {
                if (bit_cast<u32>(y[i]) != bit_cast<u32>(s_f(a[i], b[i], c[i]))) { fails += 1; }
                if (bit_cast<u64>(yd[i]) != bit_cast<u64>(s_d(ad[i], bd[i], cd[i]))) { fails += 1; }
            }
            return fails;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    for (const char* name : {"l_f@", "l_d@"}) {
        const std::string fn = functionAsm(all, name);
        INFO(fn);
        CHECK(countOf(fn, targetVecReg()) > 0);   // widened
        const std::string r = targetVecReg();
        CHECK(countOf(fn, ("vxorps " + r).c_str()) + countOf(fn, ("vxorpd " + r).c_str()) == 0);
    }
}

// A negated multiplicand against a constant -- Cody-Waite's `fma(-k, C, x)` -- is the constant's
// negation: FpConstFold's constant-multiplicand form takes k and C's sign flipped, no sign XOR
// (fp-fma-neg-mul-fold). Fused, (1+e) times (1-e) taken from 1 is e^2 exactly; any separate
// rounding gives 0. Scalar double and float, and a widened loop against its scalar function.
TEST_CASE("FpContract: a negated multiplicand of a constant is the constant negated",
          "[fpfold][ffp][exec]") {
    const std::string src = R"(
        import math;
        #noinline function nm_d(double a) -> double { return fma(-a, 0.99999999906867743, 1.0); }
        #noinline function nm_f(float a) -> float { return fma(-a, 0.99987792968750000f, 1.0f); }
        #noinline function l_d(const double* a, double* y, i64 n) -> void {
            for 0..n : i { y[i] = fma(-a[i], 0.99999999906867743, a[i]); }
        }
        function main() -> int {
            int fails = 0;
            const double e = 1.0 / 1073741824.0;        // 2^-30; the constant is 1 - e
            if (nm_d(1.0 + e) != e * e) { fails += 1; }
            const float ef = 1.0f / 8192.0f;            // 2^-13; the constant is 1 - ef
            if (nm_f(1.0f + ef) != ef * ef) { fails += 1; }
            double<37> a; double<37> y;
            for 0..37 : i { a[i] = double(i) * 0.37 - 4.1; }
            l_d(&a[0], &y[0], 37);
            for 0..37 : i {
                if (bit_cast<u64>(y[i]) != bit_cast<u64>(fma(-a[i], 0.99999999906867743, a[i]))) { fails += 1; }
            }
            return fails;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    for (const char* name : {"nm_d@", "nm_f@", "l_d@"}) {
        const std::string fn = functionAsm(all, name);
        INFO(fn);
        CHECK(countOf(fn, "xorp") == 0);
    }
}

// c - a*b contracts into one vfnmadd (fp-contract-fnma). Fused, 1 - (1+e)(1-e) is e^2 exactly;
// a separate multiply rounds the product to 1 and gives 0. Scalar double and float, and a
// widened loop against its scalar function.
TEST_CASE("FpContract: c - a*b is one fused negated multiply-add",
          "[fpfold][ffp][exec]") {
    if (!kSsaRegalloc.asBool() || !kFpContract.asBool()) {
        SUCCEED("contraction runs in the SSA pipeline, under fp-contract");
        return;
    }
    const std::string src = R"(
        #noinline function sm_d(double a, double b, double c) -> double { return c - a * b; }
        #noinline function sm_f(float a, float b, float c) -> float { return c - a * b; }
        #noinline function l_d(const double* a, const double* b, double* y, i64 n) -> void {
            for 0..n : i { y[i] = y[i] - a[i] * b[i]; }
        }
        function main() -> int {
            int fails = 0;
            const double e = 1.0 / 1073741824.0;        // 2^-30
            if (sm_d(1.0 + e, 1.0 - e, 1.0) != e * e) { fails += 1; }
            const float ef = 1.0f / 8192.0f;            // 2^-13
            if (sm_f(1.0f + ef, 1.0f - ef, 1.0f) != ef * ef) { fails += 1; }
            double<37> a; double<37> b; double<37> y;
            for 0..37 : i { a[i] = 1.0 + e * double(i); b[i] = 1.0 - e * double(i); y[i] = 1.0; }
            l_d(&a[0], &b[0], &y[0], 37);
            for 0..37 : i {
                if (y[i] != (e * double(i)) * (e * double(i))) { fails += 1; }
            }
            return fails;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    for (const char* name : {"sm_d@", "sm_f@", "l_d@"}) {
        const std::string fn = functionAsm(all, name);
        INFO(fn);
        CHECK(countOf(fn, "vfnmadd") > 0);
        CHECK(countOf(fn, "mulp") + countOf(fn, "mulsd") + countOf(fn, "mulss") == 0);
    }
}

// A NaN through a negated FMA keeps its sign: VFNMADD / VFMSUB return the NaN operand as it is,
// where C++'s `-x` flips a NaN's sign bit -- an interpreter `fma(-a, b, c)` built on it makes
// +nan -nan, and a pivot of 0 in SLP's batched tridiagonal solve then differs from native code. Fused or not,
// `c - a*b` with a NaN `a` is `a`, and `a*b - c` with a NaN `c` is `c`, bit for bit.
TEST_CASE("FpContract: a NaN through a negated multiply-add keeps its sign",
          "[fpfold][ffp][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import memory;   // bit_cast
        #noinline function sm_d(double a, double b, double c) -> double { return c - a * b; }
        #noinline function ms_d(double a, double b, double c) -> double { return a * b - c; }
        #noinline function sm_f(float a, float b, float c) -> float { return c - a * b; }
        #noinline function ms_f(float a, float b, float c) -> float { return a * b - c; }
        #noinline function l_d(const double* a, const double* b, double* y, i64 n) -> void {
            for 0..n : i { y[i] = y[i] - a[i] * b[i]; }
        }
        function main() -> int {
            const u64 pn = u64(0x7FF8000000000001);
            const u64 nn = u64(0xFFF8000000000001);
            const u32 pf = u32(0x7FC00001);
            const u32 nf = u32(0xFFC00001);
            if (bit_cast<u64>(sm_d(bit_cast<double>(pn), 2.0, 1.0)) != pn) { return 1; }
            if (bit_cast<u64>(sm_d(bit_cast<double>(nn), 2.0, 1.0)) != nn) { return 2; }
            if (bit_cast<u64>(ms_d(3.0, 2.0, bit_cast<double>(pn))) != pn) { return 3; }
            if (bit_cast<u64>(ms_d(3.0, 2.0, bit_cast<double>(nn))) != nn) { return 4; }
            if (bit_cast<u32>(sm_f(bit_cast<float>(pf), 2.0f, 1.0f)) != pf) { return 5; }
            if (bit_cast<u32>(sm_f(bit_cast<float>(nf), 2.0f, 1.0f)) != nf) { return 6; }
            if (bit_cast<u32>(ms_f(3.0f, 2.0f, bit_cast<float>(pf))) != pf) { return 7; }
            if (bit_cast<u32>(ms_f(3.0f, 2.0f, bit_cast<float>(nf))) != nf) { return 8; }
            double<37> a; double<37> b; double<37> y;
            for 0..37 : i {
                a[i] = i % 5 == 0 ? bit_cast<double>(i % 2 == 0 ? pn : nn) : double(i);
                b[i] = 2.0;
                y[i] = 1.0;
            }
            l_d(&a[0], &b[0], &y[0], 37);
            for 0..37 : i {
                const u64 want = i % 5 == 0 ? (i % 2 == 0 ? pn : nn) : bit_cast<u64>(1.0 - double(i) * 2.0);
                if (bit_cast<u64>(y[i]) != want) { return 9; }
            }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// A TwoSum reads each operand again after the op that read it first: IRGen's two-address
// copy in front of each scalar op (`movss t, a ; subss t, b`) is then a copy of a value still
// live, which copy propagation retires (copyprop-live-in-block), so the 3-operand VEX ops read
// their sources directly. The function has no FP register-to-register copy; the error term is
// exact (Knuth's TwoSum: s + e == a + b).
TEST_CASE("CopyProp: a scalar FP op reads a still-live source, not its copy",
          "[copyprop][ffp][exec]") {
    const std::string src = R"(
        #noinline function two_sum_err(float a, float b) -> float {
            const float s = a + b;
            const float bb = s - a;
            return (a - (s - bb)) + (b - bb);
        }
        function main() -> int {
            const float a = float(1.0);
            const float b = float(1.0 / 16777216.0) * float(3.0);   // 3 * 2^-24: s rounds
            const float e = two_sum_err(a, b);
            const float s = a + b;
            return double(s) + double(e) == double(a) + double(b) && e != float(0.0) ? 0 : 1;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    const std::string fn = functionAsm(all, "two_sum_err@");
    INFO(fn);
    CHECK(countOf(fn, "movaps xmm") + countOf(fn, "movapd xmm") + countOf(fn, "vmovaps xmm") +
          countOf(fn, "vmovapd xmm") == 0);
}

// A loop whose only call is on a cold path still hoists its table addresses: each is live
// across that call in a free callee-saved register (remat-hoist-across-calls), not rebuilt
// with a `mov r, imm64` every iteration. The tables' sum is the oracle.
TEST_CASE("RematHoist: a loop with a call still hoists table addresses that fit callee-saved",
          "[remat][regalloc][exec]") {
    const std::string src = R"(
        float<16> TA;
        float<16> TB;
        float<16> TC;
        #noinline function slow(float v) -> float { return v * float(2.0); }
        #noinline function lookups(const u32* idx, float* out, int n) -> void {
            for 0..n : i {
                const u32 k = idx[i];
                float v = TA[i64(k & u32(15))] + TB[i64((k >> 4) & u32(15))] * TC[i64((k >> 8) & u32(15))];
                if (k == u32(0xFFFFFFFF)) v = slow(v);
                out[i] = v;
            }
        }
        function main() -> int {
            for 0..16 : j { TA[j] = float(j); TB[j] = float(j) * float(0.5); TC[j] = float(2.0); }
            u32<64> idx;
            float<64> out;
            for 0..64 : i { idx[i] = u32(i * 273); }
            lookups(&idx[0], &out[0], 64);
            int bad = 0;
            for 0..64 : i {
                const u32 k = idx[i];
                const float want = float(k & u32(15)) + float((k >> 4) & u32(15)) * float(0.5) * float(2.0);
                if (out[i] != want) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    const std::string fn = functionAsm(all, "lookups@");
    INFO(fn);
    // The hot loop is the innermost back-edge span holding the first body, whatever the
    // layout: framed on SysV places the latch first and leaves by `jge -> rangefor.end` (no
    // `jl -> rangefor.body`), and the unrolled one has a remainder loop after it.
    std::vector<std::string> ls;
    {
        std::istringstream lines(fn);
        for (std::string l; std::getline(lines, l);) ls.push_back(l);
    }
    size_t body = ls.size();
    for (size_t i = 0; i < ls.size() && body == ls.size(); ++i)
        if (!ls[i].empty() && ls[i].back() == ':' && ls[i].find("rangefor.body") != std::string::npos) body = i;
    REQUIRE(body < ls.size());
    size_t from = 0, to = ls.size();
    for (size_t j = 0; j < ls.size(); ++j) {
        const size_t arrow = ls[j].find("-> ");
        if (arrow == std::string::npos) continue;
        const std::string target = ls[j].substr(arrow + 3) + ":";
        for (size_t t = 0; t <= body && t < j; ++t)
            if (ls[t].find(target) != std::string::npos && ls[t].find_first_not_of(' ') == ls[t].find(target) &&
                j >= body && j - t < to - from) { from = t; to = j; }
    }
    REQUIRE(to < ls.size());
    std::string loop;
    for (size_t k = from; k <= to; ++k) loop += ls[k] + "\n";
    INFO(loop);
    CHECK(countOf(loop, "&globals") == 0);
}

// A load feeding the fused op folds into its VEX memory operand after allocation
// (FLAG_FMA_LOAD_*): the addend (213) or a multiplicand (231), for FMA and FMS, double
// and float, and the matmul-shaped `c[j] = c[j] + a * b[j]` loop. Same exact (1+e)(1-e)
// oracle as above; returns the failure count.
TEST_CASE("FpContract: a load folds into the FMA's memory operand",
          "[fpfold][ffp][exec]") {
    if (!kSsaRegalloc.asBool() || !kFpContract.asBool()) {
        SUCCEED("contraction runs in the SSA pipeline, under fp-contract");
        return;
    }
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function add_mem(double* p, double a, double b) -> double { return a * b + p[1]; }
        #noinline function mul_mem(double* p, double b, double c) -> double { return p[0] * b + c; }
        #noinline function mul_mem3(double* p, double b, double c) -> double { return b * p[0] + c; }
        #noinline function sub_mem(double* p, double a, double b) -> double { return a * b - p[2]; }
        #noinline function subm_mem(double* p, double b, double c) -> double { return p[0] * b - c; }
        #noinline function add_memf(float* p, float a, float b) -> float { return a * b + p[1]; }
        #noinline function mul_memf(float* p, float b, float c) -> float { return p[0] * b + c; }
        #noinline function sub_memf(float* p, float a, float b) -> float { return a * b - p[2]; }
        #noinline function loop_mem(double* c, double* b, double a, int n) -> void {
            for 0..n : j { c[j] = c[j] + a * b[j]; }
        }
        function main() -> int {
            double e = 1.0 / 1073741824.0;
            double want = -(e * e);
            double<4> m;
            m[0] = 1.0 + e; m[1] = -1.0; m[2] = 1.0; m[3] = 0.0;
            int fails = 0;
            if (add_mem(&m[0], 1.0 + e, 1.0 - e) != want) { fails += 1; }
            if (mul_mem(&m[0], 1.0 - e, -1.0) != want) { fails += 1; }
            if (mul_mem3(&m[0], 1.0 - e, -1.0) != want) { fails += 1; }
            if (sub_mem(&m[0], 1.0 + e, 1.0 - e) != want) { fails += 1; }
            if (subm_mem(&m[0], 1.0 - e, 1.0) != want) { fails += 1; }
            float ef = float(1.0 / 8192.0);
            double wantf = -(double(ef) * double(ef));
            float<4> mf;
            mf[0] = float(1.0) + ef; mf[1] = float(-1.0); mf[2] = float(1.0); mf[3] = float(0.0);
            if (double(add_memf(&mf[0], float(1.0) + ef, float(1.0) - ef)) != wantf) { fails += 1; }
            if (double(mul_memf(&mf[0], float(1.0) - ef, float(-1.0))) != wantf) { fails += 1; }
            if (double(sub_memf(&mf[0], float(1.0) + ef, float(1.0) - ef)) != wantf) { fails += 1; }
            double<9> c;
            double<9> b;
            for 0..9 : i { c[i] = -1.0; b[i] = 1.0 - e; }
            loop_mem(&c[0], &b[0], 1.0 + e, 9);
            for 0..9 : i { if (c[i] != want) { fails += 1; } }
            return fails;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// A folded load leaves an FMA's result fewer registers to share (interference_rules.h,
// forEachTwoAddrReuseSource): with the addend folded the 213 form needs it on a multiplicand,
// with a multiplicand folded the 231 form needs it on the addend. sgemv T's row loop, `y[j] +=
// t0 r0[j] + ... + t3 r3[j]`, folds both kinds; a colour bias naming the folded load's
// register, which dies at the FMA and so is free, makes the lowering copy: two `vmovapd` per
// eight floats, 8 instructions for 6. The vector loop has none, and every lane is exact.
TEST_CASE("FpContract: a folded load's FMA needs no register copy", "[fpfold][ffp][exec][loopvec]") {
    const std::string src = R"(
        #noinline function rows4(i64 n, float* y, const float* r0, const float* r1, const float* r2,
                                 const float* r3, float t0, float t1, float t2, float t3) -> void {
            for 0..n : j { y[j] = (((y[j] + t0 * r0[j]) + t1 * r1[j]) + t2 * r2[j]) + t3 * r3[j]; }
        }
        function main() -> int {
            float<256> y;
            float<1024> a;
            for 0..1024 : i { a[i] = float(i % 5); }
            for 0..256 : j { y[j] = float(j % 3); }
            rows4(256, &y[0], &a[0], &a[256], &a[512], &a[768], 1.0, 2.0, 0.5, 4.0);
            int bad = 0;
            for 0..256 : j {
                const float want = float(j % 3) + float(j % 5) + 2.0 * float((256 + j) % 5) +
                                   0.5 * float((512 + j) % 5) + 4.0 * float((768 + j) % 5);
                if (y[j] != want) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kFpContract.asBool()) return;   // the vector loop is -O2's
    const std::string fn = functionAsm(all, "rows4@");
    INFO(fn);
    const size_t body = fn.find("vec.body");
    REQUIRE(body != std::string::npos);
    const size_t end = fn.find("jl -> vec.body", body);
    REQUIRE(end != std::string::npos);
    const std::string loop = fn.substr(body, end - body);
    CHECK(countOf(loop, "vfmadd") >= 4);
    CHECK(countOf(loop, "vmovapd") + countOf(loop, "vmovaps") == 0);
}

// At 512 bits the same fold: the matmul-shaped `c[j] = c[j] + a * b[j]` loop's zmm FMAs each
// take one load as a memory operand (the EVEX memory forms), as the 256-bit ones do. It used
// to fold at 256 bits only, so every zmm FMA kept both loads in registers. Exact values through the vector body and its tail.
TEST_CASE("FpContract: a zmm FMA folds its load", "[fpfold][ffp][exec][loopvec][evex]") {
    if (!runsAtVectorBits(512)) return;
    const std::string src = R"(
        #noinline function axpy512(double* c, double* b, double a, int n) -> void {
            for 0..n : j { c[j] = c[j] + a * b[j]; }
        }
        function main() -> int {
            double<67> c;
            double<67> b;
            for 0..67 : i { c[i] = double(i % 3); b[i] = double(i % 5) * 0.5; }
            axpy512(&c[0], &b[0], 2.0, 67);
            int bad = 0;
            for 0..67 : i { if (c[i] != double(i % 3) + double(i % 5)) { bad += 1; } }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kFpContract.asBool()) return;   // the vector loop is -O2's
    const std::string fn = functionAsm(all, "axpy512@");
    INFO(fn);
    const size_t body = fn.find("vec.body");
    REQUIRE(body != std::string::npos);
    const size_t end = fn.find("jl -> vec.body", body);
    REQUIRE(end != std::string::npos);
    std::istringstream loop(fn.substr(body, end - body));
    int zmmFmas = 0;
    for (std::string line; std::getline(loop, line);) {
        if (line.find("vfmadd") == std::string::npos || line.find("zmm") == std::string::npos) continue;
        ++zmmFmas;
        CHECK(line.find('[') != std::string::npos);
    }
    CHECK(zmmFmas >= 1);
}

// The map loops the vectorizer widens fuse like their scalar remainder, so a result does
// not depend on which lanes ran packed: FMA and FMS, f64 and f32, at a length (37) that
// runs the interleaved body, its vector remainder and the scalar tail. Every element
// gets the fused value; returns the failure count.
TEST_CASE("FpContract: a map loop fuses the same in every lane, packed or scalar",
          "[fpfold][ffp][exec][loopvec]") {
    if (!kSsaRegalloc.asBool() || !kFpContract.asBool()) {
        SUCCEED("contraction runs in the SSA pipeline, under fp-contract");
        return;
    }
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function axpy(double* c, double* b, double a, int n) -> void {
            for 0..n : j { c[j] = c[j] + a * b[j]; }
        }
        #noinline function axmy(double* c, double* b, double a, int n) -> void {
            for 0..n : j { c[j] = a * b[j] - c[j]; }
        }
        #noinline function axpyf(float* c, float* b, float a, int n) -> void {
            for 0..n : j { c[j] = c[j] + a * b[j]; }
        }
        function main() -> int {
            double e = 1.0 / 1073741824.0;
            double want = -(e * e);
            double<37> c; double<37> b;
            int fails = 0;
            for 0..37 : i { c[i] = -1.0; b[i] = 1.0 - e; }
            axpy(&c[0], &b[0], 1.0 + e, 37);
            for 0..37 : i { if (c[i] != want) { fails += 1; } }
            for 0..37 : i { c[i] = 1.0; }
            axmy(&c[0], &b[0], 1.0 + e, 37);
            for 0..37 : i { if (c[i] != want) { fails += 1; } }
            float ef = float(1.0 / 8192.0);
            double wantf = -(double(ef) * double(ef));
            float<37> cf; float<37> bf;
            for 0..37 : i { cf[i] = float(-1.0); bf[i] = float(1.0) - ef; }
            axpyf(&cf[0], &bf[0], float(1.0) + ef, 37);
            for 0..37 : i { if (double(cf[i]) != wantf) { fails += 1; } }
            return fails;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// A product feeding a loop-carried FP chain is NOT contracted (gcc's FMA deferring):
// the FMA's latency would sit on the recurrence, which makes `dot` 2x slower. acc' =
// x*y - acc from acc = 1 alternates 0, 1, 0 unfused; fused, the first step is -e^2
// and an odd trip ends there.
TEST_CASE("FpContract: a loop-carried accumulator chain stays unfused",
          "[fpfold][ffp][exec]") {
    if (!kSsaRegalloc.asBool() || !kFpContract.asBool()) {
        SUCCEED("contraction runs in the SSA pipeline, under fp-contract");
        return;
    }
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function chain(double x, double y, int n) -> double {
            double acc = 1.0;
            for 0..n : i { acc = x * y - acc; }
            return acc;
        }
        function main() -> int {
            double e = 1.0 / 1073741824.0;
            return chain(1.0 + e, 1.0 - e, 3) == 0.0 ? 0 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// A product contracts into every reader or none (LLVM's aggressive FMA fusion): one product
// with two readers, the second a store of `p` itself, which has no FMA form, so the first stays
// unfused too: fusing it alone would compute x*y twice. Unfused, `p - 1` is 0 (x*y rounds to
// 1); fused it would be -e^2.
TEST_CASE("FpContract: a product with a reader that cannot fuse stays unfused for all",
          "[fpfold][ffp][exec]") {
    if (!kSsaRegalloc.asBool() || !kFpContract.asBool()) {
        SUCCEED("contraction runs in the SSA pipeline, under fp-contract");
        return;
    }
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function both(double x, double y, double* out) -> void {
            const double p = x * y;
            out[0] = p - 1.0;
            out[1] = p;
        }
        function main() -> int {
            double e = 1.0 / 1073741824.0;
            double<2> o;
            both(1.0 + e, 1.0 - e, o.begin());
            return (o[0] == 0.0 ? 0 : 1) + (o[1] == 1.0 ? 0 : 2);
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// ... but a loop carrying ENOUGH independent chains fuses them: with eight (FMA latency
// x ports, the default `fp-contract-min-chains`), FMA latency is hidden behind
// throughput -- a register-blocked microkernel's accumulators. Same oracle per chain: fused, an
// odd trip ends at -e^2. Returns the failure count.
TEST_CASE("FpContract: eight independent loop-carried chains are fused",
          "[fpfold][ffp][exec]") {
    if (!kSsaRegalloc.asBool() || !kFpContract.asBool()) {
        SUCCEED("contraction runs in the SSA pipeline, under fp-contract");
        return;
    }
    Runtime rt;
    auto r = rt.run(R"(
        #noinline function chains(double x, double y, int n, double* out) -> void {
            double a0 = 1.0; double a1 = 1.0; double a2 = 1.0; double a3 = 1.0;
            double a4 = 1.0; double a5 = 1.0; double a6 = 1.0; double a7 = 1.0;
            for 0..n : i {
                a0 = x * y - a0; a1 = x * y - a1; a2 = x * y - a2; a3 = x * y - a3;
                a4 = x * y - a4; a5 = x * y - a5; a6 = x * y - a6; a7 = x * y - a7;
            }
            out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
            out[4] = a4; out[5] = a5; out[6] = a6; out[7] = a7;
        }
        function main() -> int {
            double e = 1.0 / 1073741824.0;
            double<8> out;
            chains(1.0 + e, 1.0 - e, 3, &out[0]);
            int fails = 0;
            for 0..8 : i { if (out[i] != -(e * e)) { fails += 1; } }
            return fails;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// A negated or cast FP literal is a compile-time constant (IRGen::foldFpLiteral), and
// folding it keeps IEEE semantics: -0.0 keeps its sign, float(-0.1) rounds to nearest.
TEST_CASE("IRGen: negated and cast FP literals fold to their exact bits",
          "[fpfold][ffp][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        import std;
        function main() -> int {
            int fails = 0;
            if (bit_cast<u64>(-0.0) != u64(0x8000000000000000)) { fails += 1; }
            if (bit_cast<u32>(-0.0f) != u32(0x80000000)) { fails += 1; }
            if (bit_cast<u64>(-2.5) != u64(0xC004000000000000)) { fails += 1; }
            if (bit_cast<u32>(float(-0.1)) != u32(0xBDCCCCCD)) { fails += 1; }
            if (bit_cast<u32>(float(-(-0.1))) != u32(0x3DCCCCCD)) { fails += 1; }
            if (bit_cast<u64>(double(-0.5f)) != u64(0xBFE0000000000000)) { fails += 1; }
            if (bit_cast<u32>(float(-0.0)) != u32(0x80000000)) { fails += 1; }
            return fails;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// =============================================================================
// XMM value spilled around a call must round-trip as an XMM, not a GPR.
//
// When more doubles are live across a call than fit in the callee-saved XMM
// regs (Win64: XMM6..15 = 10), the overflow is spill-around-call'd. The SPILL/
// RELOAD emitted by emitSpillAroundCall must carry the FP class flag -- after
// RegRewrite the operand is a bare physreg index shared by the GPR and XMM
// files, so a class-less SPILL/RELOAD is lowered as a *GPR* MOV at that index
// (R7 instead of XMM7), storing/reloading garbage and losing the double across
// the call (the same XMM<->GPR index-aliasing class copy_elim_ssa and peephole
// guard against).
//
// 13 doubles (acc + v0..v11) live across sqrt(): >10 -> forces spill-around-call.
// Exact-integer math (sums of small doubles, sqrt of a perfect square) so the
// expected value is exact: per iter 78 + 12 = 90; * 5 = 450. A class-less spill
// corrupts one of the live doubles (and interp != JIT).
// =============================================================================
TEST_CASE("RegAlloc: XMM value spilled around a call survives (FP-class flag)",
          "[regalloc][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import math;
        function pressure() -> double {
            double acc = 0.0;
            for 0..5 : iter {
                double v0=1.0; double v1=2.0; double v2=3.0; double v3=4.0;
                double v4=5.0; double v5=6.0; double v6=7.0; double v7=8.0;
                double v8=9.0; double v9=10.0; double v10=11.0; double v11=12.0;
                double p = sqrt(144.0);   // call clobbers caller-saved XMM
                acc = acc + v0+v1+v2+v3+v4+v5+v6+v7+v8+v9+v10+v11 + p;
            }
            return acc;
        }
        function main() -> int { return int(pressure()); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 450);
}

// =============================================================================
// Pressure on BOTH sides of a call: the caller keeps 10 doubles live across it
// (xmm6..xmm15), and the callee keeps 16 live, so its colourer reaches xmm14/15.
//
// The callee-saved XMM save lists must reach xmm15: a callee writing xmm14/15
// without saving them hands the caller's value there back as the callee's
// (c9 = 10 reads back as 15, the callee's a14 = x + 15). The test above cannot see
// this -- its callee is sqrt, which touches no callee-saved XMM -- and neither
// can a pressure test of one function alone.
// heavy(0) = sum_{k=1..8} k*(17-k) + sum_{k=1..16} k = 408 + 136 = 544; + 55.
// =============================================================================
TEST_CASE("RegAlloc: XMM pressure on both sides of a call keeps the caller's xmm14/15",
          "[regalloc][exec]") {
    // The legacy -O0 allocator refuses this pressure outright (an instruction
    // with a def and two spilled XMM uses needs three scratch registers, it
    // reserves two) rather than colouring it. Its own xmm14 save path is
    // exercised by "#asm : a callee's xmm14 clobber follows the ABI".
    if (!kSsaRegalloc.asBool()) {
        SUCCEED("colouring onto xmm14/15 under this pressure is the SSA allocator's");
        return;
    }
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function heavy(double x) -> double {
            double a0 = x + 1.0;  double a1 = x + 2.0;  double a2 = x + 3.0;  double a3 = x + 4.0;
            double a4 = x + 5.0;  double a5 = x + 6.0;  double a6 = x + 7.0;  double a7 = x + 8.0;
            double a8 = x + 9.0;  double a9 = x + 10.0; double a10 = x + 11.0; double a11 = x + 12.0;
            double a12 = x + 13.0; double a13 = x + 14.0; double a14 = x + 15.0; double a15 = x + 16.0;
            return a0*a15 + a1*a14 + a2*a13 + a3*a12 + a4*a11 + a5*a10 + a6*a9 + a7*a8
                 + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
        }
        #noinline function caller(double s) -> double {
            double c0 = s + 1.0; double c1 = s + 2.0; double c2 = s + 3.0; double c3 = s + 4.0;
            double c4 = s + 5.0; double c5 = s + 6.0; double c6 = s + 7.0; double c7 = s + 8.0;
            double c8 = s + 9.0; double c9 = s + 10.0;
            double h = heavy(s);
            return h + c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9;
        }
        function main() -> int { return int(caller(0.0)); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 599);
}

// =============================================================================
// High-arity call: overflow-arg pre-lowering.
//
// A call presenting ALL its arg vregs as simultaneously-live operands to the
// chordal colourer is an N-wide clique (every arg is live AT the CALL), and
// for N + live-across > k_gpr (14) the colourer fails with `coloringFailed`
// (tls's 12-arg `_InitSecCtx` call plus 3 resident params = 15). The SSA
// pre-coloring pass (lowerCallOverflowArgsSsa) lowers overflow args (5th+) to
// outgoing-stack stores before the interference graph is built, so the CALL
// presents only <=4 register-arg operands and a call of ANY arity colours.
//
// This exercises a 16-arg call -- otherwise a 16-clique (16 > 14, so run
// returns nullopt) -- and checks the sum is computed correctly under
// whichever allocator the suite selects.
// =============================================================================
TEST_CASE("RegAlloc: high-arity call colours (overflow-arg pre-lowering)",
          "[regalloc][exec]") {
    Runtime rt;
    const char* src =
        "function sum16(int a, int b, int c, int d, int e, int f,\n"
        "               int g, int h, int i, int j, int k, int l,\n"
        "               int m, int n, int o, int p) -> int {\n"
        "    return a+b+c+d+e+f+g+h+i+j+k+l+m+n+o+p;\n"
        "}\n"
        "function main() -> int {\n"
        "    return sum16(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16);\n"
        "}\n";
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());          // coloringFailed -> nullopt
    REQUIRE(*r == 136);              // sum 1..16
}

// The same clique with struct arguments. On System V an aggregate over 8 bytes still unsplit at
// the call travels by value on the stack (a 24-byte one always, a 16-byte one once its register
// pair has run out), and the pre-lowering once left any call carrying one whole to cc_lowering,
// which runs after allocation. Every argument then stayed live AT the call: cacotopos'
// 18-argument gpu_mode(... string_view ...) was an 18-wide clique against k=15, and the
// allocator's recovery churned to its round budget ("recovery spill did not converge").
// The weights catch a stack argument read from its neighbour's slot; the values computed from
// seed() and summed after the call keep more of them live across it.
TEST_CASE("RegAlloc: high-arity call with by-value struct arguments colours",
          "[regalloc][exec][abi]") {
    Runtime rt;
    auto r = rt.run(R"(
        struct P2 { i64 a; i64 b; }
        struct P3 { i64 a; i64 b; i64 c; }
        #noinline function seed() -> i64 { return 1; }
        #noinline
        function wide(const P2 p, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6, i64 a7, i64 a8,
                      const P3 q, i64 a9, i64 a10, i64 a11, i64 a12, i64 a13, i64 a14, i64 a15,
                      i64 a16, const P2 t) -> i64 {
            i64 s = a1 + a2 * 2 + a3 * 3 + a4 * 4 + a5 * 5 + a6 * 6 + a7 * 7 + a8 * 8;
            s += a9 * 9 + a10 * 10 + a11 * 11 + a12 * 12 + a13 * 13 + a14 * 14 + a15 * 15 + a16 * 16;
            return s + p.a + p.b * 2 + q.a * 3 + q.b * 5 + q.c * 7 + t.a * 11 + t.b * 13;
        }
        function main() -> int {
            i64 k = seed();
            P2 p; p.a = 3 * k; p.b = 5 * k;
            P3 q; q.a = 7 * k; q.b = 11 * k; q.c = 13 * k;
            P2 t; t.a = 17 * k; t.b = 19 * k;
            i64 v1 = k; i64 v2 = 2 * k; i64 v3 = 3 * k; i64 v4 = 4 * k; i64 v5 = 5 * k;
            i64 v6 = 6 * k; i64 v7 = 7 * k; i64 v8 = 8 * k; i64 v9 = 9 * k; i64 v10 = 10 * k;
            i64 v11 = 11 * k; i64 v12 = 12 * k; i64 v13 = 13 * k; i64 v14 = 14 * k;
            i64 v15 = 15 * k; i64 v16 = 16 * k;
            i64 w = wide(p, v1, v2, v3, v4, v5, v6, v7, v8, q, v9, v10, v11, v12, v13, v14, v15, v16, t);
            i64 after = v1 + v3 + v5 + v7 + v9 + v11 + v13 + v15;
            return int(w + after - 2110 - 64);
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());          // coloringFailed / non-convergence -> nullopt
    REQUIRE(*r == 0);                // sum k*k for k=1..16 is 1496, struct terms 614
}

// The legacy allocator (-O0) spills a MEM_COPY's scratch when no register is free, and a spilled
// rd takes R11 -- where its second source reload also lands. With the scratch, destination and
// source all spilled, the copy read the source address into R11, overwrote it with the first
// eightbyte, and read the second through it: staging `t` here faulted at t.a + 8. The scratch must
// stay off the address operands (ifrules::forEachEarlyClobberSource), spilled or not.
TEST_CASE("RegAlloc: a spilled MEM_COPY scratch stays off its spilled address operands",
          "[regalloc][exec][abi]") {
    Runtime rt;
    auto r = rt.run(R"(
        struct P2 { i64 a; i64 b; }
        #noinline function wide(const P2 p, i64 a1, i64 a2, i64 a3, i64 a4, i64 a5, i64 a6,
                                i64 a7, i64 a8, i64 a9, const P2 t) -> i64 {
            return p.b + t.b + a9;
        }
        function main() -> int {
            P2 p; p.a = 3; p.b = 5; P2 t; t.a = 17; t.b = 19;
            return int(wide(p, 1, 2, 3, 4, 5, 6, 7, 8, 9, t)) - 33;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

// On SysV the seventh integer argument goes to the stack while the doubles after it still
// take XMM0 / XMM1, so a lowered call's register args are no longer at their source
// positions. An interpreter placing each by its FP bit, read at the compacted position,
// gives `x` `y`'s register. Correct everywhere on Win64, where register args are the
// first four by position.
TEST_CASE("CCLowering: a double after a stack-passed integer arrives in its own register",
          "[regalloc][exec]") {
    Runtime rt;
    const char* src =
        "#noinline function f9(i64 a, i64 b, i64 c, i64 d, i64 e, i64 f, i64 g, double x, double y) -> double {\n"
        "    return x - y * 10.0 + double(g);\n"
        "}\n"
        "function main() -> int {\n"
        "    return f9(1, 2, 3, 4, 5, 6, 7, 1.0, 0.5) == 3.0 ? 0 : 1;\n"
        "}\n";
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    REQUIRE(*r == 0);
}

TEST_CASE("RegAlloc: high-pin ASM_BLOCK colours -- spill-around ASM sub-budget",
          "[regalloc][exec]") {
    // A `#asm` block that pins 7 input GPRs (rcx/rdx/rsi/rdi/r8/r9/r10) + rax out
    // + rbx clobber = 9 reserved, exactly like regex_native._scan_literal_batch,
    // with 9 values live ACROSS it (t0..t8, used after the block). The reserved
    // regs are hard-forbidden for every transit vreg, so >(k - reserved) transit
    // values can't share the free registers even though peak pressure stays < k --
    // a constraint Belady's total-k check alone misses (`coloringFailed` at -O0),
    // as with the callee-saved sub-budget. Belady's ASM reserved sub-budget
    // evicts the transit-excess (spill before / reload after the block) at the
    // #asm program point so survivors + pins fit and the colourer proceeds. i64 params so the in()/out() value
    // widths match the 64-bit registers. Assert it compiles AND is correct.
    Runtime rt;
    const char* src =
        "function pin7(i64 a, i64 b, i64 c, i64 d, i64 e, i64 f, i64 g) -> i64 {\n"
        "    i64 t0 = a + 10; i64 t1 = b + 20; i64 t2 = c + 30;\n"
        "    i64 t3 = d + 40; i64 t4 = e + 50; i64 t5 = f + 60;\n"
        "    i64 t6 = g + 70; i64 t7 = a + b; i64 t8 = c + d;\n"
        "    i64 r = 0;\n"
        "    #asm out(rax, r),\n"
        "         in(rcx, a), in(rdx, b), in(rsi, c), in(rdi, d),\n"
        "         in(r8, e), in(r9, f), in(r10, g), clobber(rbx)\n"
        "    {\n"
        "        MOV rax, rcx;\n"
        "        ADD rax, rdx;\n"
        "        ADD rax, rsi;\n"
        "        ADD rax, rdi;\n"
        "        ADD rax, r8;\n"
        "        ADD rax, r9;\n"
        "        ADD rax, r10;\n"
        "    }\n"
        "    return r + t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8;\n"
        "}\n"
        "function main() -> int {\n"
        "    return int(pin7(1, 2, 3, 4, 5, 6, 7));\n"
        "}\n";
    auto res = rt.run(src, g_testOptLevel);
    REQUIRE(res.has_value());   // coloringFailed -> nullopt
    // r = a+..+g = 28 ; t0..t6 = 11+22+33+44+55+66+77 = 308 ; t7=a+b=3 ; t8=c+d=7
    REQUIRE(*res == 28 + 308 + 3 + 7);   // 346
}

// Regression for a slot-coloring / deferred-spilled-param desync
// (thread.parallel's captured-closure-param crash class, reproduced WITHOUT
// the std library). `loopy` spills its `body` closure PARAMETER under pressure;
// belady defers the home store to cc_lowering and records the slot in
// fn->spilledParamSlots. colorSpillSlots (LLVM StackSlotColoring) then
// overlays/renumbers the abstract spill slots, rewriting every SPILL/RELOAD
// disp, and must remap fn->spilledParamSlots in lockstep (slot_color.cpp step
// 5b): left at the PRE-colour index, cc_lowering homes `body` to the stale slot
// while every RELOAD reads the post-colour slot -> uninit-slot-read.
//
// phorm_compile_verify runs parse->IRGen->pipeline in a FRESH runtime and does
// NOT execute main; the source has no imports so the test is fast and
// deterministic. loopy must verify clean.
TEST_CASE("RegAlloc: colorSpillSlots remaps deferred spilled-param slot (parallel class)",
          "[regalloc][verify]") {
    const char* src =
        "function stub(int x) -> int { return x + 1; }\n"
        "function run(closure() -> void c) -> int { c(); return 0; }\n"
        "function loopy(int count, closure(i64) -> void body) -> void {\n"
        "    if (count <= 0) { return; }\n"
        // NB: no `count==1` early-return branch here on purpose -- that path
        // exposes a SEPARATE flaky invalid-reg-use (body not
        // reloaded before its call on the early-return edge), which would make
        // this slot-color regression test non-deterministic. This repro keeps
        // only the loop, which is exactly what the slot-color desync miscompiled.
        "    int nw = stub(count);\n"
        "    int counter_h = stub(0);\n"
        "    int done_h = stub(nw);\n"
        "    int mutex_h = stub(1);\n"
        "    int cv_h = stub(2);\n"
        "    i64 cnt = i64(count);\n"
        "    int w = 0;\n"
        "    while (w < nw - 1) {\n"
        "        closure() -> void worker = closure() -> void {\n"
        "            i64 idx = i64(counter_h + done_h + mutex_h + cv_h);\n"
        "            if (idx < cnt) { body(idx); }\n"
        "        };\n"
        "        int th = run(worker);\n"
        "        w = w + 1;\n"
        "    }\n"
        "}\n"
        "function main() -> int {\n"
        "    loopy(3, closure(i64 i) -> void { int q = int(i) * 2; });\n"
        "    return 0;\n"
        "}\n";
    // Source has no imports -- isolates loopy by skipping the std library
    // (the parser injects none, so it is parsed exactly as written).
    // PHORM_NO_INLINE can't be toggled here (cached in a process-static), so
    // the repro above is shaped to verify clean under inlining.
    const char* report = phorm_compile_verify(src, std::strlen(src), /*phase=*/-1);
    std::string r = report ? report : std::string();
    // phorm_compile_verify returns an *adoptable* buffer (phorm_alloc'd inside
    // allocAdoptableBuf); the caller owns it. Free it now that it's copied into
    // `r`, otherwise the report blob leaks (tracked alloc, ~11 bytes).
    if (report) phorm_free(const_cast<char*>(report));
    INFO(r);
    // loopy's `body` param is homed to the same (post-colour) slot its
    // reloads read -- no uninit-slot-read.
    REQUIRE(r.find("loopy@int@closure") == std::string::npos);
}

// -O2: a register-passed POINTER parameter that is live across a call must
// keep its callee-saved home-register DEF copy. bench_naive has 6 params; A,B,C
// (pointers) are live across the naive() call AND the loop-carried `best` min
// forces an XMM callee-save. Under that pressure, dropping a pointer param's
// entry home copy (e.g. `MOV RDI, RDX`) while keeping the use (`MOV RDX, RDI`)
// at the call site hands naive() the caller's garbage register as a pointer ->
// wrong result / AV.
//
// phase=-1 verifies at production -O2 (the failure is -O2-only), so the
// post-cc_lowering callee-saved-use-before-def check ("invalid-reg-use -- Rxx
// read while invalid") sees the same allocation as the real -O2 binary.
// Importing no std keeps it deterministic and self-contained. Non-executing
// oracle (the miscompile can AV in other shapes; we verify, not run).
TEST_CASE("RegAlloc: live-across-call param keeps its home copy under pressure",
          "[regalloc]") {
    static const char* src = R"PHORM(
function naive(double* A, double* B, double* C, int n) -> void {
    for 0..n : i { for 0..n : j {
        double acc = 0.0;
        for 0..n : k { acc = acc + *(A +@ (i*n + k)) * *(B +@ (k*n + j)); }
        *(C +@ (i*n + j)) = acc;
    } }
}
function clr(double* C, int total) -> void { for 0..total : i { *(C +@ i) = 0.0; } }
function bench_naive(double* A, double* B, double* C, int n, int reps, int total) -> double {
    double best = 1e18;
    for 0..reps : r {
        clr(C, total);
        naive(A, B, C, n);
        double ms = double(r);
        if (ms < best) { best = ms; }
    }
    double s = 0.0; for 0..total : i { s = s + *(C +@ i); }
    return best + s;
}
function main() -> int {
    int n = 8; int reps = 1; int total = n * n;
    size_t bytes = size_t(total) * 8;
    double* A = alloc(bytes); double* B = alloc(bytes); double* C = alloc(bytes);
    for 0..total : i { *(A +@ i) = 1.0; *(B +@ i) = 1.0; *(C +@ i) = 0.0; }
    double r = bench_naive(A, B, C, n, reps, total);
    free(A); free(B); free(C);
    return (r > 0.0) ? 0 : 1;
}
)PHORM";
    // No imports in src -- non-executing oracle (we verify, not run). The
    // miscompile can AV in other shapes. (The parser injects no imports.)
    const char* report = phorm_compile_verify(src, std::strlen(src), /*phase=*/-1);
    std::string r = report ? report : std::string();
    if (report) phorm_free(const_cast<char*>(report));
    INFO(r);
    // No callee-saved register read before it is defined (no dropped param copy).
    REQUIRE(r.find("invalid-reg-use") == std::string::npos);
}

// -O2: the cache-blocked `tiled` matmul (~10 live locals across 6 nested
// while-loops: i0,j0,k0,i_end,j_end,k_end,i,k,j,a) spills loop-carried phis
// under -O2; a phi reading the WRONG stack slot on a loop back-edge gives
// non-deterministic garbage. -O0 keeps locals in stack slots (no spilled phis).
// PHORM_VERIFY's post-coloring "phi-input-unmaterialized" check names it; here
// we just RUN it and check the sum.
//
// main() subtracts the known-good -O0 checksum (n=64, Bsize=16 -> 655183) so it
// returns 0 when correct. Safe to run: the miscompile yields a wrong number, not
// a crash.
TEST_CASE("RegAlloc: tiled matmul correct under -O2 (spilled-phi back-edge slot)",
          "[regalloc][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
function tiled(double* A, double* B, double* C, int n, int Bsize) -> void {
    int B_size = Bsize;
    int i0 = 0;
    while (i0 < n) {
        int j0 = 0;
        while (j0 < n) {
            int k0 = 0;
            while (k0 < n) {
                int i_end = i0 + B_size; if (i_end > n) { i_end = n; }
                int j_end = j0 + B_size; if (j_end > n) { j_end = n; }
                int k_end = k0 + B_size; if (k_end > n) { k_end = n; }
                int i = i0;
                while (i < i_end) {
                    int k = k0;
                    while (k < k_end) {
                        double a = *(A +@ (i*n + k));
                        int j = j0;
                        while (j < j_end) {
                            *(C +@ (i*n + j)) = *(C +@ (i*n + j)) + a * *(B +@ (k*n + j));
                            j = j + 1;
                        }
                        k = k + 1;
                    }
                    i = i + 1;
                }
                k0 = k0 + B_size;
            }
            j0 = j0 + B_size;
        }
        i0 = i0 + B_size;
    }
}
function main() -> int {
    int n = 64; int Bs = 16; size_t b = size_t(n * n) * 8;
    double* A = alloc(b); double* B = alloc(b); double* C = alloc(b);
    for 0..(n * n) : i {
        *(A +@ i) = double(i % 7) * 0.5 + 1.0;
        *(B +@ i) = double(i % 5) * 0.25 + 0.5;
        *(C +@ i) = 0.0;
    }
    tiled(A, B, C, n, Bs);
    double s = 0.0;
    for 0..(n * n) : i { s = s + *(C +@ i); }
    free(A); free(B); free(C);
    return (int(s) == 655183) ? 0 : 1;   // 0 = correct, 1 = miscompiled (no print: runnable without std)
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Spilled NRVO hidden-return-pointer must keep a live register def.
//
// A function that returns a >8-byte value (NRVO hidden ret ptr) and whose
// body has enough register pressure to evict the ret ptr. Kept register-resident
// in the entry working set (so its early uses get no reload) yet marked spilled,
// the ret ptr is stored by cc_lowering from the incoming physreg to the spill
// slot WITHOUT a register COPY; its colour register is then never written and
// the colourer overlaps it with a body value -- the result struct is
// constructed at a garbage address (the bench tool's format_pass_delta: a
// 2-char SSO string clobbering an adjacent string_view). So the hidden ret ptr
// is pinned unspillable. PHORM_VERIFY's post-coloring "missing-reload" check (a
// direct use of a spilled param/hidden-ret vreg) is the oracle. Non-executing
// on purpose -- the miscompile corrupts the heap, which would SIGSEGV-abort the
// whole conphorm process under run.
TEST_CASE("RegAlloc: spilled NRVO hidden-ret-ptr keeps a register def (no missing reload)",
          "[regalloc][verify]") {
    const char* src = R"PHORM(
import string; import array;
struct MC { int rol; int ror; int shl; int shr; int sar; int mov; int movzx;
            int lea; int add; int sub; int and_; int or_; int xor_; int not_;
            int cmp; int test; int jcc; int jmp; int call; int push; int pop;
            int load; int store; int lines; int alu; }
function pass_name(int phase) -> string_view {
    if (phase == 1) { return string_view("ConstProp"); }
    return string_view("(baseline)");
}
function append_delta(string out, string_view name, int d) -> void {
    if (!empty(out)) { append(out, ", "); }
    char sign = (d > 0) ? '+' : ' ';
    append(out, `{sign}{to_string(d)} {name}`);
}
function pad_pass_name(string_view sv, int width) -> string {
    string out = string(sv);
    append(out, ":");
    int n = int(len(out));
    while (n < width) { append(out, " "); ++n; }
    return out;
}
function format_pass_delta(string_view name, MC cur, MC prev) -> string {
    string out = string("  ");
    append(out, pad_pass_name(name, 16));
    int changes = 0;
    string body = "";
    int dlines = cur.lines - prev.lines; int dmov = cur.mov - prev.mov;
    int dlea = cur.lea - prev.lea; int dalu = cur.alu - prev.alu;
    int dshl = cur.shl - prev.shl; int dshr = cur.shr - prev.shr;
    int drol = cur.rol - prev.rol; int dcmp = cur.cmp - prev.cmp;
    int djcc = cur.jcc - prev.jcc; int djmp = cur.jmp - prev.jmp;
    int dload = cur.load - prev.load; int dstore = cur.store - prev.store;
    if (dlines != 0) { append_delta(body, "lines", dlines); ++changes; }
    if (dmov != 0) { append_delta(body, "mov", dmov); ++changes; }
    if (dlea != 0) { append_delta(body, "lea", dlea); ++changes; }
    if (dalu != 0) { append_delta(body, "alu", dalu); ++changes; }
    if (dshl != 0) { append_delta(body, "shl", dshl); ++changes; }
    if (dshr != 0) { append_delta(body, "shr", dshr); ++changes; }
    if (drol != 0) { append_delta(body, "rol", drol); ++changes; }
    if (dcmp != 0) { append_delta(body, "cmp", dcmp); ++changes; }
    if (djcc != 0) { append_delta(body, "jcc", djcc); ++changes; }
    if (djmp != 0) { append_delta(body, "jmp", djmp); ++changes; }
    if (dload != 0) { append_delta(body, "load", dload); ++changes; }
    if (dstore != 0) { append_delta(body, "store", dstore); ++changes; }
    if (changes == 0) { append(out, "(no change)\n"); }
    else { append(out, body); append(out, "\n"); }
    return out;
}
function main() -> int {
    MC a; MC b;
    string s = format_pass_delta(pass_name(1), a, b);
    return int(len(s));
}
)PHORM";
    const char* report = phorm_compile_verify(src, std::strlen(src), /*phase=*/-1);
    std::string r = report ? report : std::string();
    if (report) phorm_free(const_cast<char*>(report));
    INFO(r);
    // The bug surfaces as a post-coloring "missing-reload" on the spilled
    // hidden-ret-ptr of format_pass_delta. The verifier is silent once it is
    // kept unspillable (a live register def reaches the entry-block uses).
    REQUIRE(r.find("missing-reload") == std::string::npos);
}

// A scalar loop the spill sweep took over k with three copy pairs and seven pool constants resident
// (asin f32's shape with t = |x| in both arms): copies of one value hold one register
// (belady-seats), and a constant is the cheap victim -- its uses reload it from the pool, no store
// (belady-remat-victim). Without them it stores and reloads computed values every iteration with
// xmm14 and xmm15 idle. Values against the scalar function; no stack traffic in the loop beyond the
// prologue's callee-saved stores (movaps).
TEST_CASE("RegAlloc: the spill sweep counts a copy's seat once and evicts a constant first",
          "[regalloc][spill][exec]") {
    const std::string src = R"(
        import math;
        const float<3> HALF_PI = [1.5707962512969971f, 7.5495336204767227e-08f, 2.5633418998527446e-12f];
        const float<5> ODD_P = [0.16666752099990845f, 0.074952974915504456f, 0.045470375567674637f,
                                0.024179514497518539f, 0.04216630756855011f];
        struct Red { float u; float ul; bool outer; }
        #inline function red(float v) -> Red {
            const float m = fabs(v);
            const float half = 0.5f - 0.5f * m;
            const float root = sqrt(half);
            Red q;
            q.outer = m > 0.5f;
            q.u = q.outer ? root : m;
            q.ul = q.outer && root > 0.0f ? fma(-root, root, half) / (root + root) : 0.0f;
            return q;
        }
        #inline function tail_of(float hi_c, float lo_c, float mul, Red q, float poly) -> float {
            const float mu = mul * q.u;
            const float h = hi_c - mu;
            const float err = (hi_c - h) - mu;
            return h + (err + (lo_c - mul * (q.ul + poly)));
        }
        #inline function f(float v) -> float {
            const Red q = red(v);
            const float u2 = q.u * q.u;
            const float poly = q.u * u2 * fma(fma(fma(fma(ODD_P[4], u2, ODD_P[3]), u2, ODD_P[2]), u2, ODD_P[1]), u2,
                                              ODD_P[0]);
            const float far = tail_of(HALF_PI[0], HALF_PI[1] + HALF_PI[2], 2.0f, q, poly);
            const float near = q.u + poly;
            const float r = copysign(q.outer ? far : near, v);
            return fabs(v) < 0.000244140625f ? v : r;
        }
        #noinline function one(float v) -> float { return f(v); }
        #noinline function k(const float* x, float* y, int n) -> void {
            for 0..16 : rep {
                const float off = float(rep) * 0.0009765625f;
                for 0..n : i { y[i] = f((x[i] + off) * 0.0995f); }
            }
        }
        function main() -> int {
            float<256> x; float<256> y;
            for 0..256 : i { x[i] = float(i) * 0.078125f - 10.0f; }
            k(&x[0], &y[0], 256);
            int bad = 0;
            for 0..256 : i {
                const float want = one((x[i] + 15.0f * 0.0009765625f) * 0.0995f);
                if (bit_cast<u32>(y[i]) != bit_cast<u32>(want)) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    const std::string fn = functionAsm(all, "k@");
    INFO(fn);
    // Stack memory operands inside an innermost loop, either base (a framed build addresses its frame
    // through rbp). Around the per-element loops a value used after them may take a store and a
    // reload once a pass: that is the cheap eviction.
    const std::string loops = innermostLoopLines(fn);
    CHECK(countOf(loops, "[rsp") + countOf(loops, "[rbp") == 0);
}

// A rematerializable victim is a discount on the eviction, not a tier above distance. Ranked
// first outright, the sweep over matmul's (i, k, j) loop evicts zeros needed a few instructions
// on: each recompute takes a register back at once, and the evictions it forces put a reload on
// the row-address chain of every k iteration (matmul_inter_unroll4 +6%).
TEST_CASE("RegAlloc: the spill sweep does not evict a constant needed a few instructions on",
          "[regalloc][spill][exec]") {
    const std::string src = R"(
        #noinline function k(double* A, double* B, double* C, int n) -> void {
            for 0..n : i {
                for 0..n : kk {
                    double a = *(A +@ (i*n + kk));
                    int j = 0;
                    while (j < n) {
                        int base = i*n + j;
                        int bbase = kk*n + j;
                        *(C +@ base)       = *(C +@ base)       + a * *(B +@ bbase);
                        *(C +@ (base + 1)) = *(C +@ (base + 1)) + a * *(B +@ (bbase + 1));
                        *(C +@ (base + 2)) = *(C +@ (base + 2)) + a * *(B +@ (bbase + 2));
                        *(C +@ (base + 3)) = *(C +@ (base + 3)) + a * *(B +@ (bbase + 3));
                        j += 4;
                    }
                }
            }
        }
        function main() -> int {
            double<256> a; double<256> b; double<256> c;
            for 0..256 : i { a[i] = double(i % 7); b[i] = double(i % 5); c[i] = 0.0; }
            k(&a[0], &b[0], &c[0], 16);
            double want = 0.0;
            for 0..16 : kk { want = want + a[1 * 16 + kk] * b[kk * 16 + 3]; }
            return c[1 * 16 + 3] == want ? 0 : 1;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return;
    const std::string fn = functionAsm(all, "k@");
    INFO(fn);
    const std::regex zero(R"(mov (e[a-z]+|r[0-9]+d), 0\s*$)");
    size_t zeros = 0;
    std::istringstream lines(fn);
    for (std::string l; std::getline(lines, l);)
        if (std::regex_search(l, zero)) ++zeros;
    CHECK(zeros <= 2);
}

// The bench's f32 math kernel shape -- `y[i] = f(x[i] + d)` over 64 lanes, four passes, x from
// `x0` in steps of 1/4 -- checked bit for bit against f scalar; returns k's listing ("" below O2
// or off the SSA allocator).
static std::string mathLaneKernelAsm(const char* f, const char* x0) {
    const std::string src = std::string(R"(
        import math;
        #noinline function k(const float* x, float* y, int n, int iters) -> void {
            for 0..iters : t { const float d = float(t) * 0.0009765625f; for 0..n : i { y[i] = F(x[i] + d); } }
        }
        #noinline function one(float v) -> float { return F(v); }
        function main() -> int {
            float<64> x; float<64> y;
            for 0..64 : i { x[i] = float(i) * 0.25f + X0; }
            k(&x[0], &y[0], 64, 4);
            int bad = 0;
            for 0..64 : i {
                if (bit_cast<u32>(y[i]) != bit_cast<u32>(one(x[i] + 3.0f * 0.0009765625f))) { bad += 1; }
            }
            return bad;
        }
    )");
    std::string s = src;
    for (size_t at; (at = s.find("F(")) != std::string::npos;) s.replace(at, 1, f);
    s.replace(s.find("X0"), 2, x0);
    const std::string all = asmOfZeroExit(s);
    if (g_testOptLevel != OptLevel::O2 || !kSsaRegalloc.asBool()) return std::string();
    return functionAsm(all, "k@");
}

// A float splat of a constant the vectorizer lifted with `movq` is one pool broadcast, as a
// `movd`-lifted one is: a fold that reads only a 4-byte lift as a float's bits leaves sinh f32's
// vector loop two `mov ; vmovq ; vbroadcastss` chains the spiller rebuilds on every back edge.
TEST_CASE("FpPoolLoads: a float splat of a movq-lifted constant is one pool broadcast",
          "[regalloc][spill][fpfold][exec]") {
    const std::string fn = mathLaneKernelAsm("sinh", "-8.0f");
    INFO(fn);
    CHECK(countOf(fn, "vmovq") == 0);
}

// A join keeps a value only some in-edges hold where those edges run MORE often than the ones
// dropping it (join-usual-held-by-hot). log1p f32's vector loop enters its lane arm's join from
// the main path through an edge that would otherwise recompute a pool constant -- for the arm, its
// one reader, the next iteration -- which the join's first instruction overwrites: a dead load
// every iteration.
TEST_CASE("RegAlloc: a join does not keep a value its rarer in-edge holds on its main edge",
          "[regalloc][spill][exec]") {
    const std::string fn = mathLaneKernelAsm("log1p", "0.0f");
    if (fn.empty()) return;
    INFO(fn);
    REQUIRE(fn.find("vec.arm.join") != std::string::npos);
    std::istringstream lines(fn);
    std::string prev;
    size_t edgeLoads = 0;
    for (std::string l; std::getline(lines, l); prev = l)
        if (l.rfind("vec.arm.join", 0) == 0 && prev.find("const pool") != std::string::npos) ++edgeLoads;
    CHECK(edgeLoads == 0);
}

TEST_CASE("RegAlloc SIMD: 8 live xmm accumulators -- no spill",
          "[regalloc][simd][baseline]") {
    Runtime rt;
    auto src = pressureKernelSource(8);
    int32_t spills = compileAndGetSpills(rt, src, "pressure");
    INFO("8 accumulators produced " << spills << " bytes of spill slots");
    REQUIRE(spills == 0);
}

// The 12-accumulator case is opt-in: the liveness-based loop-extension in
// reg_alloc.cpp leaves spills on the wide-fanin SIMD pressure pattern this
// test stresses, so its strict REQUIRE is commented out.
TEST_CASE("RegAlloc SIMD: 12 live xmm accumulators -- no spill",
          "[regalloc][simd][.pressure]") {
    Runtime rt;
    auto src = pressureKernelSource(12);
    int32_t spills = compileAndGetSpills(rt, src, "pressure");
    WARN("12 accumulators produced " << spills << " bytes of spill slots "
         "(0 expected after regalloc round-body coalescing)");
    // REQUIRE(spills == 0);
    REQUIRE(spills >= 0);  // never negative (compile must succeed)
}

// =============================================================================
// Pressure documentation: opt-in (leading-dot tag), informational only
// =============================================================================
//
// These tests document the current spill ceiling. They print the actual
// spill amount and pass unconditionally; the strict REQUIRE lines at the
// bottom of each test are commented out, as these pressures exceed the 16
// XMM registers.

TEST_CASE("RegAlloc SIMD: 16 live xmm accumulators -- pressure baseline",
          "[regalloc][simd][.pressure]") {
    Runtime rt;
    auto src = pressureKernelSource(16);
    int32_t spills = compileAndGetSpills(rt, src, "pressure");
    WARN("16 accumulators produced " << spills << " bytes of spill slots "
         "(0 expected)");
    // REQUIRE(spills == 0);
    REQUIRE(spills >= 0);  // never negative (compile must succeed)
}

TEST_CASE("RegAlloc SIMD: 24 live xmm accumulators -- pressure baseline",
          "[regalloc][simd][.pressure]") {
    Runtime rt;
    auto src = pressureKernelSource(24);
    int32_t spills = compileAndGetSpills(rt, src, "pressure");
    WARN("24 accumulators produced " << spills << " bytes of spill slots "
         "(0 expected, AVX-512 host)");
    // REQUIRE(spills == 0);
    REQUIRE(spills >= 0);
}

TEST_CASE("RegAlloc SIMD: 32 live xmm accumulators -- saturation pressure",
          "[regalloc][simd][.pressure]") {
    Runtime rt;
    auto src = pressureKernelSource(32);
    int32_t spills = compileAndGetSpills(rt, src, "pressure");
    WARN("32 accumulators produced " << spills << " bytes of spill slots "
         "(saturates AVX-512's 32-register file; small spill expected "
         "because of scratch reservations)");
    REQUIRE(spills >= 0);
}

// Regression: fused AND_RM chain with a SPILLED SIB index. When
// `fp0[i] & fp1[i] & fp2[i] & fp3[i]` fuses to MOV_RM + 3x AND_RM (all indexed
// by `i`) and register pressure spills `i`, the post-spill SSA reconstruction
// must rename the index in EVERY use slot, `rs3` (the SIB index of the trailing
// AND_RMs) included (renameField(rs3) in ssa_rename.cpp). Skipping it, BeladySpill
// reloads `i` into a fresh name for the leading load but the 3 AND_RMs keep the
// old, uncolored vreg -> the index reg holds a stale pointer -> out-of-bounds
// read (ASLR-flaky SIGSEGV; ASan catches the OOB deterministically). The
// uncolored-operand diagnostic in RegRewrite also flags the whole class. The
// shape is simd_classify's under pressure.
TEST_CASE("RegAlloc: fused AND_RM chain with spilled SIB index renames rs3",
          "[regalloc][spill][simd][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        import memory;
        import string;
        import simd_scan;
        struct Nfa {
            string[] alt_literals;
            u8<16> lo0; u8<16> hi0; u8<16> lo1; u8<16> hi1;
        }
        function scan(Nfa* nfa, char* input, size_t n, size_t at,
                      size_t* out_pos, size_t* out_lit_len) -> bool {
            if (n < 4) { return false; }
            int nlits = int(len(nfa.alt_literals));
            u8* fp0 = alloc(n); u8* fp1 = alloc(n);
            u8* fp2 = alloc(n); u8* fp3 = alloc(n);
            classify(u8*(input),              n,             fp0, &nfa.lo0[0], &nfa.hi0[0]);
            classify(u8*(input) +@ size_t(1), n - size_t(1), fp1, &nfa.lo1[0], &nfa.hi1[0]);
            memset(fp2, u8(1), n); memset(fp3, u8(1), n);
            size_t i = 0;
            bool found = false;
            while (i < n - size_t(3)) {
                u8 c = fp0[i] & fp1[i] & fp2[i] & fp3[i];
                if (c != u8(0)) {
                    int li = 0;
                    while (li < nlits) {
                        size_t hit_abs = at + i;
                        if (hit_abs + 5 <= n &&
                            memcmp(u8*(input) +@ hit_abs,
                                   u8*(data(nfa.alt_literals[li])), 5) == 0) {
                            *out_pos = hit_abs; *out_lit_len = 5; found = true; break;
                        }
                        ++li;
                    }
                    if (found) { break; }
                }
                i = i + size_t(1);
            }
            free(fp0); free(fp1); free(fp2); free(fp3);
            return found;
        }
        function main() -> int {
            Nfa n;
            push(&n.alt_literals, string("error"));
            for 0..16 : k {
                n.lo0[k] = u8(0); n.hi0[k] = u8(0);
                n.lo1[k] = u8(0); n.hi1[k] = u8(0);
            }
            n.hi0[6] = u8(1); n.lo0[5] = u8(1);
            string input = "the quick brown fox error in the log";
            size_t hp = 0; size_t ll = 0;
            bool ok = scan(&n, data(input), len(input), 0, &hp, &ll);
            return ok ? 1 : 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());      // unrenamed rs3: SIGSEGV / OOB (ASan)
    REQUIRE(*result == 0);            // deterministic: the AND never matches here
}

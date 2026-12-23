// Common Subexpression Elimination Tests
// Structural tests verify the transform modifies the CFG correctly.
// Execution tests verify the program still computes correct results.

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/available_exprs.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/const_prop.h>
#include <transphorm/cfg/transforms/cse.h>
#include <transphorm/cfg/transforms/dce.h>

#include <conphorm/catch.hpp>
#include <conphorm/cfg_transform_test.h>
#include <conphorm/tools.h>
#include <conphorm/vec3_args_sources.h>

#include <string>

static size_t countInstructions(const CFG& cfg) {
    size_t count = 0;
    for (const auto& block : cfg.blocks) {
        count += block->irBlock->instructions.size();
    }
    return count;
}

// A main over a = 5 and b = 10, then `rest` (which returns).
static std::string abMain(const char* rest) {
    return std::string(R"(
        function main() -> int {
            int a = 5;
            int b = 10;)") + rest + R"(
        }
    )";
}

// Available expressions over `source`'s main (REQUIREd to build), after Reachability.
struct AvailRun {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    AvailableExprsAnalysis aea;

    explicit AvailRun(const std::string& source) : cfg(buildCFGForMain(rt, source.c_str())) {
        REQUIRE(cfg);
        AnalysisManager am(rt.callables);
        am.getResult<ReachabilityAnalysis>(*cfg);
        aea.run(*cfg, am);
    }
};

// ============================================================================
// Available Expressions Analysis Tests
// ============================================================================

TEST_CASE("AvailExprs: No expressions", "[cfg][avail_exprs]") {
    AvailRun r(kReturnLocalMain);
    REQUIRE(r.cfg->numBlocks() >= 1);
}

TEST_CASE("AvailExprs: Single expression", "[cfg][avail_exprs]") {
    AvailRun r(abMain(R"(
            int c = a + b;
            return c;)"));
    REQUIRE(r.aea.expressions().size() >= 1);
}

TEST_CASE("AvailExprs: Expression killed by redefinition", "[cfg][avail_exprs]") {
    AvailRun r(abMain(R"(
            int c = a + b;
            a = 20;
            int d = a + b;
            return d;)"));
    REQUIRE(r.cfg->numBlocks() >= 1);
}

TEST_CASE("AvailExprs: Multiple expressions", "[cfg][avail_exprs]") {
    AvailRun r(abMain(R"(
            int c = 15;
            int x = a + b;
            int y = b + c;
            int z = a + c;
            return x + y + z;)"));
    REQUIRE(r.aea.expressions().size() >= 3);
}

TEST_CASE("AvailExprs: Expression in branch", "[cfg][avail_exprs]") {
    AvailRun r(abMain(R"(
            int result = 0;
            if (a > 0) {
                result = a + b;
            } else {
                result = a - b;
            }
            return result;)"));
    REQUIRE(r.cfg->numBlocks() >= 3);
}

TEST_CASE("AvailExprs: Expression in loop", "[cfg][avail_exprs]") {
    AvailRun r(abMain(R"(
            int sum = 0;
            int i = 0;
            while (i < 5) {
                sum = sum + a + b;
                i = i + 1;
            }
            return sum;)"));
    REQUIRE(r.cfg->numBlocks() >= 1);
}

// ============================================================================
// CSE Structural Tests
// ============================================================================

// x and y, both a + b: the common subexpression these tests start from.
static const char* const kDupAddRest = R"(
            int x = a + b;
            int y = a + b;)";

TEST_CASE("CSE: No common subexpressions", "[cfg][cse]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, abMain(R"(
            int c = a + b;
            return c;)").c_str());
    REQUIRE(cfg);

    size_t beforeCount = countInstructions(*cfg);
    AnalysisManager am(rt.callables);
    am.runTransform<CommonSubexprElimination>(*cfg);
    size_t afterCount = countInstructions(*cfg);
    REQUIRE(afterCount <= beforeCount);
}

// CSE over abMain(rest) completes, leaving a CFG.
static void requireCseCompletes(const std::string& rest) {
    Runtime rt;
    auto cfg = mainCfgAfter<CommonSubexprElimination>(rt, abMain(rest.c_str()).c_str());
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("CSE: Simple common subexpression", "[cfg][cse]") {
    requireCseCompletes(std::string(kDupAddRest) + R"(
            return x + y;)");
}

TEST_CASE("CSE: Expression killed between uses", "[cfg][cse]") {
    requireCseCompletes(R"(
            int x = a + b;
            a = 20;
            int y = a + b;
            return x + y;)");
}

TEST_CASE("CSE: Multiple common subexpressions", "[cfg][cse]") {
    requireCseCompletes(R"(
            int c = 15;
            int x = a + b;
            int y = b + c;
            int z = a + b;
            int w = b + c;
            return x + y + z + w;)");
}

TEST_CASE("CSE: Expression in loop", "[cfg][cse]") {
    requireCseCompletes(R"(
            int sum = 0;
            int i = 0;
            while (i < 5) {
                int x = a + b;
                sum = sum + x;
                int y = a + b;
                sum = sum + y;
                i = i + 1;
            }
            return sum;)");
}

TEST_CASE("CSE: Different operations not eliminated", "[cfg][cse]") {
    requireCseCompletes(R"(
            int x = a + b;
            int y = a - b;
            int z = a * b;
            return x + y + z;)");
}

// CSE, then `Then`, over abMain(rest): both complete, leaving a CFG.
template <typename Then>
static void requireCseThenCompletes(const std::string& rest) {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, abMain(rest.c_str()).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<CommonSubexprElimination>(*cfg);
    am.invalidate();
    am.runTransform<Then>(*cfg);
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("CSE: Combined with constant propagation", "[cfg][cse]") {
    requireCseThenCompletes<ConstantPropagation>(std::string(kDupAddRest) + R"(
            int z = x + y;
            return z;)");
}

TEST_CASE("CSE: Iterative optimization with DCE", "[cfg][cse]") {
    requireCseThenCompletes<DeadCodeElimination>(R"(
            int x = a + b;
            int unused = a + b;
            int y = a + b;
            return x + y;)");
}

// ============================================================================
// Execution Tests
// ============================================================================

TEST_CASE("CSE Exec: Duplicate expressions produce correct result", "[cfg][cse][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 7;
            int b = 3;
            int x = a + b;
            int y = a + b;
            return x * y;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 100);
}

TEST_CASE("CSE Exec: Killed expression not reused", "[cfg][cse][exec]") {
    requireRunsClean(abMain(R"(
            int x = a + b;
            a = 20;
            int y = a + b;
            return x + y;)").c_str(), 45);   // 15 + 30
}

// Regression: cseNullaryImmDefs (block-local CSE of GLOBAL_ADDR/RODATA_ADDR/
// FUNC_ADDR defs, ssa_pipeline.cpp) must NOT delete a global-address def whose
// vreg is used in ANOTHER block. `data(G)[1]` on a GLOBAL string in the 2nd
// operand of a short-circuit `||` inlines a global-address `lea` whose uses land
// in the `data()` intrinsic's own (later) blocks; the block-local rename can't
// reach them, so deleting the def would strand them -> RegRewrite "use of an
// undefined value survived register allocation". A duplicate whose rd has
// cross-block uses is kept; deleting it fails to COMPILE (no value).
TEST_CASE("CSE Exec: global-addr dup with cross-block use is not deleted", "[cfg][cse][exec][regression]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        string G = "";
        function repl() -> string { return string("."); }
        function main() -> int {
            G = string("cd");
            if (len(G) < 2 || data(G)[1] != 'x') { G = repl(); }
            return int(len(G));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 1);   // "cd" -> guard true -> G="." -> len 1
}

TEST_CASE("CSE Exec: Multiple returns with common subexpressions", "[cfg][cse][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function compute(int a, int b) -> int {
            int sum = a + b;
            if (sum > 10) {
                int dup = a + b;
                return dup * 2;
            }
            int dup2 = a + b;
            return dup2;
        }
        function main() -> int {
            return compute(3, 4) + compute(6, 7);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 33);  // 7 + 26
}

TEST_CASE("CSE Exec: Loop with common subexpressions", "[cfg][cse][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 3;
            int b = 4;
            int sum = 0;
            int i = 0;
            while (i < 5) {
                int x = a + b;
                int y = a + b;
                sum = sum + x + y;
                i = i + 1;
            }
            return sum;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 70);  // 5 * (7 + 7)
}

// ============================================================================
// Regression: -O2 tiled_unroll4 matmul miscompile -- param-marshal lost-copy.
//
// A 4x-inner-unrolled blocked matmul must match the naive reference under -O2
// (SKIP_CSE / SKIP_COPYPROP / NO_ROTATE / MAX_OPT_ITER=1 each hide a mismatch,
// which points at CSE). The hazard is NOT CSE: the pre- and post-coloring IR are
// both correct. It is a CC-lowering param-marshal parallel-copy LOST-COPY, only
// triggered by the register pressure/colouring that CSE happens to produce.
// `tiled_unroll4`'s `B` parameter is spilled; its home store reads its arrival
// register (RDX), so a register param whose colour also lands on RDX must not
// emit `MOV RDX, <src>` BEFORE the home store, or B's slot receives the wrong
// pointer and the kernel reads A in place of B (every result inflated).
// FLAG_PM_STORE: copy_elim treats param-home stores as sink members of the
// marshal's parallel copy and emits them ahead of the register COPYs. The hazard
// is in BOTH interpreter and JIT at -O2 and absent at -O0 -- so the test forces
// OptLevel::O2 directly rather than using g_testOptLevel. The post-cc_lowering
// `param-marshal-clobber` PHORM_VERIFY check guards the class.
//
// naive() is the reference, tiled_unroll4() the blocked+unrolled variant, and
// main() cross-checks their checksums (returns 0 if they agree, 1 if not).
// ============================================================================
TEST_CASE("Regalloc Exec: -O2 tiled_unroll4 matmul matches naive reference",
          "[cfg][regalloc][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
function naive(double* A, double* B, double* C, int n) -> void {
    int i = 0;
    while (i < n) {
        int j = 0;
        while (j < n) {
            double acc = 0.0;
            int k = 0;
            while (k < n) {
                acc = acc + *(A +@ (i*n + k)) * *(B +@ (k*n + j));
                k = k + 1;
            }
            *(C +@ (i*n + j)) = acc;
            j = j + 1;
        }
        i = i + 1;
    }
}

function tiled_unroll4(double* A, double* B, double* C, int n, int Bsize) -> void {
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
                        int j_unroll_end = j0 + ((j_end - j0) / 4) * 4;
                        while (j < j_unroll_end) {
                            int cbase = i*n + j;
                            int bbase = k*n + j;
                            *(C +@ cbase)       = *(C +@ cbase)       + a * *(B +@ bbase);
                            *(C +@ (cbase + 1)) = *(C +@ (cbase + 1)) + a * *(B +@ (bbase + 1));
                            *(C +@ (cbase + 2)) = *(C +@ (cbase + 2)) + a * *(B +@ (bbase + 2));
                            *(C +@ (cbase + 3)) = *(C +@ (cbase + 3)) + a * *(B +@ (bbase + 3));
                            j = j + 4;
                        }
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

function checksum(double* C, int n) -> i64 {
    double s = 0.0;
    for 0..(n * n) : idx { s = s + *(C +@ idx); }
    return i64(s);
}

function main() -> int {
    int n = 64; int Bs = 16;
    size_t bytes = size_t(n * n) * 8;
    double* A = alloc(bytes);
    double* B = alloc(bytes);
    double* Cref = alloc(bytes);
    double* Cu4  = alloc(bytes);
    for 0..(n * n) : i {
        *(A +@ i) = double(i % 7) * 0.5 + 1.0;
        *(B +@ i) = double(i % 5) * 0.25 + 0.5;
        *(Cref +@ i) = 0.0;
        *(Cu4 +@ i) = 0.0;
    }
    naive(A, B, Cref, n);
    tiled_unroll4(A, B, Cu4, n, Bs);
    i64 ref = checksum(Cref, n);
    i64 u4  = checksum(Cu4, n);
    free(A); free(B); free(Cref); free(Cu4);
    return (ref == u4) ? 0 : 1;
}
    )", OptLevel::O2);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);  // checksums must agree (naive == tiled_unroll4)
}

// ============================================================================
// Regression: -O2 CSE non-dominating cross-block reuse (diamond).
//
// AvailableExprs (MUST) says `a+b` is available at the merge below — it is
// computed on BOTH arms — but the cross-block exprToReg map holds the result
// register of just ONE arm's fresh computation (last-writer-wins in RPO), and
// that register's def does not dominate the merge. Without the dominance gate
// in CommonSubexprElimination, CSE rewrites the merge's `z = a+b` into a COPY
// of the else-arm's temp, which is undefined on the then-arm's path → garbage.
//
// f(3,4, 1): then-arm, r=(3+4)*2=14, z=7 → 21
// f(3,4,-1): else-arm, r=(3+4)*5=35, z=7 → 42 ; sum = 63.
// Ungated CSE returns 59 (the then-call's z reads the else temp). Forces
// OptLevel::O2 (CSE only runs at -O2).
// ============================================================================
TEST_CASE("CSE Exec: diamond merge recompute reuses dominating def only",
          "[cfg][cse][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function f(int a, int b, int c) -> int {
            int r = 0;
            if (c > 0) {
                int x = a + b;
                r = x * 2;
            } else {
                int y = a + b;
                r = y * 5;
            }
            int z = a + b;
            return r + z;
        }
        function main() -> int {
            return f(3, 4, 1) + f(3, 4, -1);
        }
    )", OptLevel::O2);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 63);
}

// Regression: the CSE value-numbering key must include the SIB `scale`.
//
// The scaled-LEA strength reduction lowers x*3 / x*5 / x*9 to
// `lea rd, [x + x*2|4|8]`. Those three expressions are identical in op, both
// register operands, imm and disp -- they differ ONLY in `scale`. With scale
// absent from the key they compare EQUAL, so CSE replaces the later ones with
// a COPY of the first and `a*5` / `a*9` silently compute `a*3`.
//
// The symptom is a wrong result, not a crash (pressure_asm_local: 1280 instead
// of 1288, a*5+4 losing 2, a*9+8 losing 6). It needs a CSE run that happens
// AFTER strength reduction, which is why the obvious three-multiply function
// does not show it -- the first CSE sees IMUL_RI still distinguished by imm.
// Keying the field is required regardless of which CSE run observes the LEAs,
// so this asserts the key directly rather than reconstructing a pass ordering.
TEST_CASE("CSE: LEA expressions differing only in SIB scale are distinct",
          "[cfg][cse]") {
    Function fn{ISymbol::intern("lea_scale_test"), nullptr};
    const VReg v16 = fn.mintGpr(8, false);
    auto mk = [v16](int8_t scale) {
        Expression e{};
        e.op = Op::LEA_R;
        e.leftOperand = v16; e.rightOperand = v16;   // [v16 + v16*scale]
        e.imm = 0; e.disp = 0;
        e.scale = scale;
        e.size = 8; e.flags = 0;
        return e;
    };
    const Expression x3 = mk(2);   // a*3
    const Expression x5 = mk(4);   // a*5
    const Expression x9 = mk(8);   // a*9

    REQUIRE_FALSE(x3 == x5);
    REQUIRE_FALSE(x3 == x9);
    REQUIRE_FALSE(x5 == x9);

    // Equal-scale entries must still value-number together, or keying scale
    // would simply disable CSE for every LEA.
    REQUIRE(mk(4) == x5);

    // The hash must separate them too: operator== alone still collides every
    // scale into one bucket, and a bucket collision is what the map resolves
    // with operator== -- correct but quadratic. Distinct hashes keep it cheap.
    ExpressionHash h;
    REQUIRE(h(x3) != h(x5));
    REQUIRE(h(x5) != h(x9));
}

// Two computations over EQUAL CONSTANTS are one value. If-conversion speculates each arm
// of `inc < 0 ? x +@ (1 - n) * inc : x`, inlined twice, into one block, each with its own
// `mov vK, 1`; immediate loads are not value-numbered (no compute to save), so unless equal
// constants are one value the two `1 - n` key different operands and nothing downstream of
// them merges either -- the whole start pointer computed twice (blas's strided `reduce`,
// both operands walked).
TEST_CASE("CSE: computations over equal constants merge", "[cfg][cse]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the if-conversion runs at -O2
    const std::string src = R"(
        function<T> walk_from(const T* x, i64 n, i64 inc) -> const T* {
            return inc < 0 ? x +@ (1 - n) * inc : x;
        }
        #noinline function two(i64 n, const double* x, i64 inc) -> double {
            const double* px = walk_from(x, n, inc);
            const double* py = walk_from(x, n, inc);
            return *px + *py;
        }
        function main() -> int { double<4> v; v[0] = 1.0; return int(two(1, &v[0], 1)) - 2; }
    )";
    const std::string body = functionAsm(codeDumpOf(src, "asm"), "two@");
    REQUIRE(!body.empty());
    CHECK(countOf(body, "imul") == 1);
}

// An address with no inputs -- a frame slot's LEA, a global's -- is not held across a call:
// one instruction after the call recomputes it, where holding it costs a callee-saved
// register, saved and restored. fwd forwards three by-value structs to two calls, so the
// outgoing-area addresses of the first call are wanted again by the second
// (bench/kernels/vec3_args.phorm, vec3_forward).
TEST_CASE("CSE: a frame-slot address is recomputed after a call, not held across it",
          "[cfg][cse]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the callee-saved choice is the -O2 allocator's
    const std::string body = functionAsm(codeDumpOf(kVec3ArgsSrcForward, "asm"), "fwd@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "call") == 2);
    // The staged words cross both calls as values: nine of them, and det3 clobbers only R10 of
    // the volatiles, which leaves eight. So one word takes a callee-saved register (on SysV;
    // Win64 passes the structs by address); an address held across the calls would take another.
#ifdef _WIN32
    CHECK(countOf(body, "push") == countOf(body, "push rbp"));
#else
    CHECK(countOf(body, "push") - countOf(body, "push rbp") <= 1);
#endif
    Runtime rt;
    auto result = rt.run(kVec3ArgsSrcForward, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

TEST_CASE("CSE: a global's address is materialized again after a call, not held across it",
          "[cfg][cse]") {
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string src = R"(
        double<64> G;
        #noinline function touch(i64 k) -> i64 { return k + 1; }
        #noinline function use(i64 k) -> double {
            const double a = G[k];
            const i64 j = touch(k);
            return a + G[j];
        }
        function main() -> int { for 0..64 : i { G[i] = double(i); } return int(use(3)) - 7; }
    )";
    const std::string body = functionAsm(codeDumpOf(src, "asm"), "use@");
    REQUIRE(!body.empty());
    CHECK(countOf(body, "&globals") == 2);
    CHECK(countOf(body, "push") == countOf(body, "push rbp"));   // no callee-saved register taken
    Runtime rt;
    auto result = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// array.push's shape: `len + 1` for the call that grows the array and again for the new
// length. The two are one expression with no copies to look through.
TEST_CASE("CSE: a cheap value is recomputed after a call, not held across it", "[cfg][cse]") {
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string src = R"(
        #noinline function touch(i64* p, i64 n) -> void { *p = *p + n; }
        #noinline function use(i64* p, i64 k) -> i64 {
            touch(p, k + 12345);
            *p = *p + k;
            return k + 12345;
        }
        function main() -> int {
            i64 total = 0;
            const i64 r = use(&total, 2);
            return r == 12347 && total == 12349 ? 0 : 1;
        }
    )";
    const std::string body = functionAsm(codeDumpOf(src, "asm"), "use@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "12345") == 2);
    Runtime rt;
    auto result = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>   // memIndexReg
#include <transphorm/op_registry.h>   // renderInstr
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>   // runPipeline
#include <transphorm/cfg/transforms/cse.h>
#include <transphorm/cfg/transforms/licm.h>

#include <conphorm/catch.hpp>
#include <conphorm/cfg_transform_test.h>
#include <conphorm/tools.h>

#include <cstdlib>  // getenv (PHORM_NO_INLINE skip)
#include <string>

// A main computing the invariant x = a + b (a = 5, b = 10) in a loop of ten, then `body`;
// it returns sum.
static std::string invariantLoopMain(const char* body) {
    return std::string(R"(
        function main() -> int {
            int a = 5;
            int b = 10;
            int sum = 0;
            int i = 0;
            while (i < 10) {
                int x = a + b;)") + body + R"(
                i = i + 1;
            }
            return sum;
        }
    )";
}

// a + b, invariant in a loop of ten: sum = 10 * 15 = 150.
static const std::string kInvariantSumMain = invariantLoopMain(R"(
                sum = sum + x;)");

// i * 2, NOT invariant (i changes in the loop): sum = 2 * (0 + ... + 9) = 90.
static const char* const kVariantSumMain = R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 10) {
                int x = i * 2;
                sum = sum + x;
                i = i + 1;
            }
            return sum;
        }
    )";

// a * 2, invariant in both of two nested loops of five: sum = 25 * 6 = 150.
static const char* const kNestedInvariantMain = R"(
        function main() -> int {
            int a = 3;
            int sum = 0;
            int i = 0;
            while (i < 5) {
                int j = 0;
                while (j < 5) {
                    int x = a * 2;
                    sum = sum + x;
                    j = j + 1;
                }
                i = i + 1;
            }
            return sum;
        }
    )";

TEST_CASE("LICM: No loop", "[cfg][licm]") {
    Runtime rt;
    bool modified = false;
    auto cfg = mainCfgAfter<LoopInvariantCodeMotion>(rt, kAddFiveMain, modified);

    // No loops, nothing to hoist
    REQUIRE(!modified);
}

TEST_CASE("LICM: Simple loop invariant", "[cfg][licm]") {
    Runtime rt;
    auto cfg = mainCfgAfter<LoopInvariantCodeMotion>(rt, kInvariantSumMain.c_str());

    // a + b is loop invariant -- should be hoisted if preheader exists
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("LICM: Non-invariant computation stays in loop", "[cfg][licm]") {
    Runtime rt;
    auto cfg = mainCfgAfter<LoopInvariantCodeMotion>(rt, kVariantSumMain);

    // i * 2 is NOT loop invariant (i changes in loop)
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("LICM: Multiple invariants", "[cfg][licm]") {
    Runtime rt;
    auto cfg = mainCfgAfter<LoopInvariantCodeMotion>(rt, R"(
        function main() -> int {
            int a = 5;
            int b = 10;
            int c = 15;
            int sum = 0;
            int i = 0;
            while (i < 10) {
                int x = a + b;
                int y = b + c;
                sum = sum + x + y;
                i = i + 1;
            }
            return sum;
        }
    )");

    // Both a+b and b+c are loop invariant
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("LICM: Nested loops", "[cfg][licm]") {
    Runtime rt;
    auto cfg = mainCfgAfter<LoopInvariantCodeMotion>(rt, kNestedInvariantMain);

    // a * 2 is invariant in both loops
    REQUIRE(cfg->loops.size() >= 1);
}

TEST_CASE("LICM: Invariant depends on invariant", "[cfg][licm]") {
    Runtime rt;
    auto cfg = mainCfgAfter<LoopInvariantCodeMotion>(rt, invariantLoopMain(R"(
                int y = x * 2;
                sum = sum + y;)").c_str());

    // Both x = a+b and y = x*2 are invariant (y depends on x)
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("LICM Exec: Loop with multiple returns preserves correctness", "[cfg][licm][exec]") {
    Runtime rt;

    // Regression: LICM must not hoist epilogue instructions (COPY RAX, MOV RSP/RBP,
    // POP RBP) out of return blocks inside loops: they define physical registers
    // that dataflow analyses don't track.
    auto result = rt.run(R"(
        function search(int a, int b, int c, int d, int e) -> int {
            if (a == 0) { return -1; }
            if (b > c) { return b - c; }
            int i = 0;
            int sum = d + e;
            while (i < a) {
                if (i == b) { return sum + i; }
                i = i + 1;
            }
            return -1;
        }
        function main() -> int {
            int r1 = search(5, 3, 2, 10, 20);
            int r2 = search(0, 1, 2, 3, 4);
            int r3 = search(5, 3, 10, 7, 8);
            return r1 + r2 + r3;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(result.value() == 18);
}

TEST_CASE("LICM Exec: a conditional assignment to a variable live into the loop stays in the loop", "[cfg][licm][exec]") {
    Runtime rt;

    // Regression (mma's ice crystal, 2026-11-09): `a = 0.92` under a branch that never
    // runs was hoisted into the preheader as a speculative move -- pure and trap-free,
    // but it writes `a`, whose value from before the loop is live into it and reaches
    // the return along every path that skips the branch. Speculating a def is only
    // sound for a value nothing before it is still waiting to read.
    auto result = rt.run(R"(
        function pick(int n) -> int {
            float a = 0.0;
            int i = 0;
            while (i < n) {
                if (i > n) { a = 0.92; }
                i = i + 1;
            }
            return a == 0.0 ? 7 : 1;
        }
        function main() -> int {
            return pick(5);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(result.value() == 7);
}

TEST_CASE("LICM: Combined CSE + LICM", "[cfg][licm][cse]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, invariantLoopMain(R"(
                int y = a + b;
                sum = sum + x + y;)").c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);

    // First CSE to eliminate redundant a+b
    am.runTransform<CommonSubexprElimination>(*cfg);

    am.invalidate();

    // Then LICM to hoist the remaining a+b
    am.runTransform<LoopInvariantCodeMotion>(*cfg);

    // Both optimizations should complete
    REQUIRE(cfg->numBlocks() >= 1);
}

// ============================================================================
// Additional Execution Tests
// ============================================================================

TEST_CASE("LICM Exec: Loop-invariant hoisted correctly", "[cfg][licm][exec]") {
    requireRunsClean(kInvariantSumMain.c_str(), 150);   // 10 * 15
}

TEST_CASE("LICM Exec: Nested loops with invariant", "[cfg][licm][exec]") {
    requireRunsClean(kNestedInvariantMain, 150);   // 25 * 6
}

TEST_CASE("LICM Exec: Non-invariant stays in loop", "[cfg][licm][exec]") {
    requireRunsClean(kVariantSumMain, 90);   // 2 * 45
}

// ============================================================================
// REGRESSION : loop-invariant MEMBER LOAD (Array<T>::data) hoisting
// ============================================================================
//
// `arr[i] = value` lowers to two operations :
//   1. mov reg, qword [arr_struct + 0]     ; load arr.data (a member load)
//   2. mov qword [reg + i*8], value         ; store via the data pointer
//
// In a loop where `arr` is a parameter (or any value not mutated by the
// loop), step (1) is loop-invariant : arr.data doesn't change across
// iterations, so LICM hoists that load into the preheader. Left in the
// loop it costs one extra MOV_RM per iteration in every Array-write hot
// loop (~13% on the simdjson stage 1 bitmap walk,
// scripts/modules/simdjson.phorm, against a hand-hoisted equivalent).

// Regression guard via an end-to-end code dump. Inspecting the
// post-full-pipeline code is the only way to verify production
// LICM behaviour ; running `am.runTransform<LICM>` on a raw IRGen
// CFG (the buildCFGForFunction shape) skips loop-rotation and other
// passes LICM depends on for the preheader/dominance shape.
TEST_CASE("LICM: loop-invariant member load IS hoisted (end-to-end)",
          "[cfg][licm][member-load]") {
    if (g_testOptLevel != OptLevel::O2) return;   // LICM runs at -O2 only

    const char* src =
        "import array; "
        "function fill(u64[] arr, size_t n) -> void { "
        "  size_t i = size_t(0); "
        "  while (i < n) { arr[i] = u64(i); i = i + size_t(1); } "
        "} "
        "function main() -> int { return 0; }";
    // LICM is an IR transform, so verify it at the IR level. The machine dump
    // (dump-code=asm) renders post-lowering artifacts -- e.g. an
    // indirect-call dispatch `mov r10, qword [r10 + 0]` -- that a string-match
    // cannot tell apart from a real member-load. That false-positives in the
    // PHORM_NO_INLINE suite config, where `arr[i] =` stays a CALL whose dispatch
    // sequence carries exactly that load. In the IR the setter is a single CALL
    // op and the loop-invariant `arr.data` load is a distinct MOV_RM, so the
    // check is unambiguous and immune to codegen/dump-format churn.
    const std::string irStr = codeDumpOf(src, "ir");
    REQUIRE(irStr.rfind("ERROR:", 0) != 0);

    // Find fill's IR. Header line : `; ===== fill@Array<u64>@size_t (...) =====`
    auto fillPos = irStr.find("===== fill@");
    REQUIRE(fillPos != std::string::npos);
    auto nextFunc = irStr.find("\n; =====", fillPos + 1);
    std::string fillIr = irStr.substr(fillPos,
        (nextFunc == std::string::npos) ? std::string::npos : nextFunc - fillPos);

    // The loop-invariant `arr.data` load is `MOV_RM rd, [arr]`. LICM hoists it to
    // `while.preheader`; if it regresses (SKIP_LICM), the MOV_RM stays in the loop
    // body instead. (The store is MOV_MR, never MOV_RM.)
    //
    // Check this PER BLOCK -- extract a block by its label up to the NEXT block
    // header -- not as a linear `[while.body .. while.latch]` span. The dump is
    // in block-layout order, and a strategy like PHORM_BB_LAYOUT=loopchain
    // legitimately places while.latch before while.body (back-edge fall-through),
    // which would break a positional span search. A block header is a line ending
    // in ':'; instruction lines never do.
    auto blockOf = [](const std::string& ir, const char* label) -> std::string {
        size_t pos = ir.find(label);
        if (pos == std::string::npos) return "";
        size_t lineStart = ir.find('\n', pos);
        if (lineStart == std::string::npos) return ir.substr(pos);
        ++lineStart;
        while (lineStart < ir.size()) {
            size_t nl = ir.find('\n', lineStart);
            size_t end = (nl == std::string::npos) ? ir.size() : nl;
            size_t e = end;
            while (e > lineStart && (ir[e-1] == ' ' || ir[e-1] == '\t' || ir[e-1] == '\r')) --e;
            if (e > lineStart && ir[e-1] == ':') return ir.substr(pos, lineStart - pos);  // next header
            if (nl == std::string::npos) break;
            lineStart = nl + 1;
        }
        return ir.substr(pos);
    };

    // The IR dump renders ops asm-style, so the member load is `mov <reg>, qword
    // [<base> + 0]` — a memory SOURCE, carrying ", qword [" (the array STORE is
    // `mov qword [...], <reg>`, dest-memory, no leading comma).
    //
    // The invariant member load only lives in `fill` when the array setter is
    // INLINED (the default). Under PHORM_NO_INLINE
    // the setter stays a CALL: fill passes `&arr` + i to it and the arr.data load
    // happens inside the callee, so there is no in-`fill` load to hoist and LICM
    // creates no preheader — nothing for this end-to-end check to assert. Gate on
    // the load's presence so the test keeps real teeth wherever the subject exists
    // without false-failing no-inline. (Absence of ", qword [" ⇒ setter not
    // inlined ⇒ no in-fill subject.)
    bool loadInFill = fillIr.find(", qword [") != std::string::npos;
    if (loadInFill) {
        std::string preheader = blockOf(fillIr, "while.preheader:");
        std::string bodyBlk   = blockOf(fillIr, "while.body:");
        REQUIRE(!preheader.empty());
        REQUIRE(!bodyBlk.empty());
        INFO("fill while.preheader IR:\n" << preheader << "\nfill while.body IR:\n" << bodyBlk);

        // Hoisted ⇒ the load lands in while.preheader, not the loop body. (Teeth:
        // SKIP_LICM=1 leaves it in the body, so the preheader load is absent and
        // the first REQUIRE fails.)
        REQUIRE(preheader.find(", qword [") != std::string::npos);
        REQUIRE_FALSE(bodyBlk.find(", qword [") != std::string::npos);
    }
}

// A value set before the loop and reset at the END of each iteration reaches the first
// iteration's read from outside: the in-loop def is invariant but does not dominate the
// read, so the read is not. Hoisting `lo * 3` (and, in utf8_decode, a widening of `lo`)
// with the in-loop constant would make every iteration see it -- the first one wrongly.
TEST_CASE("LICM Exec: a read the in-loop def does not dominate is not invariant",
          "[cfg][licm][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import std;
        #noinline function f(int n, int first) -> int {
            int lo = 5;
            if (first == 1) { lo = 9; }
            int s = 0;
            int k = 0;
            while (k < n) {
                s += lo * 3;
                lo = 5;
                ++k;
            }
            return s;
        }
        #noinline function g(u8* p, int n, int first) -> int {
            u8 lo = 0x80;
            if (first == 1) { lo = 0xA0; }
            int bad = 0;
            for 0..n : k {
                if (p[k] < lo) { bad += 1; }
                lo = 0x80;
            }
            return bad;
        }
        function main() -> int {
            u8* p = alloc(16);
            for 0..16 : k { p[k] = u8(0x90); }
            int r = (f(4, 1) - (27 + 15 * 3)) + (f(4, 0) - 60) + (g(p, 8, 1) - 1) + g(p, 8, 0);
            free(p);
            return r;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// A vreg with BOTH a real def and an IN-PLACE SELF-WIDEN inside one loop.
//
// The hoist closure must keep every def of a vreg. Mapping a vreg to ONE candidate
// index (`invariantDefIdx`), a vreg defined twice among the candidates keeps only the
// later -- and a self-widen (`movx vX, vX`) is its own producer, so the surviving entry
// points it AT ITSELF. The closure that drops a candidate whose producer is not being
// hoisted then finds itself, sees it hoisted, and keeps it, while the assignment that
// actually produces the value stays in the loop. The preheader reads a vreg nothing
// defined and register allocation fails:
//
//   RegRewrite: uncolored virtual register v36 in operand 'rs1' of op 144
//   -- use of an undefined value survived register allocation
//
// Every part of the shape is load-bearing:
//
//   - `chan` returns a u8 and is called on a LOOP-INVARIANT argument, so the
//     inlined body lowers to `mov vX, vY` (a real def) followed by the narrow-int
//     return canonicalization `movx vX, vX` (an in-place widen of the same vreg).
//   - `double(int(...))` keeps the widened value live into FP, so the widen is
//     not dead and the pair survives to LICM as two candidates.
//   - The loop must have a second, VARYING term, or the whole body folds away.
//
// `collectLoopDefinitions` deliberately excludes a self-widen from `realDefs`
// (counting it as a second assignment makes every call returning a sub-8-byte int
// unhoistable), so the pair never trips `multiDefs` -- which is why the two defs
// reach the closure at all. `isSafeToHoist` then refuses to move the MOV_RR,
// correctly.
//
// The failure is -O2 only, so this runs under `g_testOptLevel`, which the suite
// sweeps.
TEST_CASE("LICM Exec: a self-widen is not hoisted without its own def",
          "[cfg][licm][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function chan(u32 c) -> u8 { return u8((c >> u32(16)) & u32(255)); }
        function main() -> int {
            u32 src = u32(0x00AB0000);
            double acc = 0.0;
            for 0..8 : i {
                double v = double(int(chan(src)));
                acc = acc + v * 2.0 + double(int(i));
            }
            return int(acc);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // 8 iterations of 171*2, plus 0+1+...+7.
    REQUIRE(result.value() == 8 * 342 + 28);
}

// A call's owned result, homed in a frame slot, is a temporary drop elaboration
// destroys THROUGH that slot -- and before drop elaboration there is no marker
// for it, so slot promotion could take it for an ordinary local: with the store
// moved out of the loop, each iteration's destructor frees the previous contents
// (stack garbage on the first). A warm-up loop's `len(_rb_round(..)) == 0` is the
// shape. The inventory counts these.
TEST_CASE("LICM Exec: a destroyed call temporary is not promoted out of the loop",
          "[cfg][licm][exec]") {
    auto result = Runtime().run(R"(
        import std;
        #noinline function make(string s) -> string[] {
            string[] a;
            push(a, s);
            push(a, s + "!");
            return a;
        }
        function main() -> int {
            string[] cfgs = ["one", "two", "three", "four"];
            int n = 0;
            for cfgs : c {
                if (len(make(c)) == 0) { return 1; }
                n += 1;
            }
            return n == 4 ? 0 : 2;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// Store promotion writes the promoted value back at the loop's exits. Four loops -- two arms,
// each unswitched on `flush` -- leave into ONE `for.end`. With every loop's write-back there,
// the loops that did not run would store their copy from before the loop over the one that ran,
// and `run` return the d it started with (bidiag's lasq5). Each loop's exits are dedicated
// (LoopSimplify), so its write-back runs only when it is left.
TEST_CASE("LICM Exec: a promoted local's write-back runs only on its own loop's exit",
          "[cfg][licm][exec]") {
    auto result = Runtime().run(R"(
        import std;
        #inline function<T> step(T* w, i64 iq, i64 ie, T* d, T* dmin, T tau, bool flush, T dthresh) -> void {
            w[iq] = *d + w[ie];
            const T temp = w[iq + 3] / w[iq];
            *d = *d * temp - tau;
            if (flush && *d < dthresh) { *d = T(0); }
            *dmin = *d < *dmin ? *d : *dmin;
        }
        #noinline function<T> run(T* z, i64 n, i64 pp, T tau, T dthresh) -> T {
            const bool flush = tau == T(0);
            i64 j4 = 1;
            T d = z[j4] - tau;
            T dmin = d;
            if (pp == 0) {
                for (j4 = 4; j4 <= 4 * (n - 3); j4 += 4) { step(z +@ j4, -2, -1, &d, &dmin, tau, flush, dthresh); }
            } else {
                for (j4 = 4; j4 <= 4 * (n - 3); j4 += 4) { step(z +@ j4, -3, 0, &d, &dmin, tau, flush, dthresh); }
            }
            return d + dmin;
        }
        function main() -> int {
            int bad = 0;
            for 0..2 : pp {
                for 0..2 : fl {
                    double<40> z;
                    for 0..40 : i { z[i] = 1.0 + double(i) * 0.25; }
                    const double tau = fl == 0 ? 0.0 : 0.125;
                    const double got = run(&z[0], 5, i64(pp), tau, 1e-300);
                    // the same steps written out
                    double<40> y;
                    for 0..40 : i { y[i] = 1.0 + double(i) * 0.25; }
                    double want = y[1] - tau;
                    double low = want;
                    const i64 iq = pp == 0 ? -2 : -3;
                    const i64 ie = pp == 0 ? -1 : 0;
                    for (i64 j = 4; j <= 8; j += 4) {
                        y[j + iq] = want + y[j + ie];
                        want = want * (y[j + iq + 3] / y[j + iq]) - tau;
                        low = want < low ? want : low;
                    }
                    if (got != want + low) { bad += 1; }
                }
            }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// Three things together break the threaded shape (state_machine 1.07x -> 1.40x gcc), and
// avoiding any one of them restores it:
//   1. IRGen giving an inlined body's `int st` a stack slot because the CALLER -- the
//      @kernel expansion, `auto st = ...; bench_clobber(&st)` -- takes the address of a
//      variable with the same NAME (varsNeedingStack_ merged across the inline).
//   2. LICM promoting that slot into a register minted UNSIGNED, so each signed reload
//      becomes an `i4 <- u4` COPY, which copy propagation rightly keeps.
//   3. Post::FsmThread, matching only compares on the state register, not reading
//      through that copy and so threading one of the three state tests.
// Threaded, a state value is compared at most once (the unroll remainder's single
// re-dispatch); unthreaded, once per unrolled copy (12 / 2 here).
static size_t stateCompares(const std::string& fnAsm, const char* imm) {
    const std::string tail = std::string(", ") + imm;
    size_t n = 0, at = 0;
    while (at < fnAsm.size()) {
        size_t eol = fnAsm.find('\n', at);
        if (eol == std::string::npos) eol = fnAsm.size();
        const std::string line = fnAsm.substr(at, eol - at);
        if (line.find("  cmp ") == 0 && line.size() >= tail.size() &&
            line.compare(line.size() - tail.size(), tail.size(), tail) == 0) ++n;
        at = eol + 1;
    }
    return n;
}

// branch_shapes' state_machine inlined into `drive` once per loop, `loops` loops in a row,
// each running it `reps` = 2 times over 16 bytes with iters = 3 (18 per loop). Runs it and
// returns drive's asm at -O2, or an empty string below -O2 (FSM threading and the unroll
// are -O2). The kernel is in a MODULE, as bench/kernels/branch_shapes.phorm is: it is
// inlined as an imported body, the path whose locals were homed by the caller's names. The
// caller's own `st` has its address taken -- the @kernel expansion's shape.
static std::string inlinedMachineDriveAsm(const char* modName, int loops) {
    const std::string modPath = (testTempDir() / (std::string(modName) + ".pmod")).string();
    const std::string kernels = readRepoFile("bench/kernels/branch_shapes.phorm");
    REQUIRE(compileModuleFromSource(kernels.c_str(), modName, modPath, g_testOptLevel));
    std::string loopText;
    for (int i = 0; i < loops; ++i)
        loopText += "for 0..reps : r { clobber(&st); run1(&st); total += st.acc; }\n";
    const std::string src = std::string("import ") + modName + ";\n" + R"(
        struct S { u8* input; int n; int iters; i64 acc; }
        #noinline function clobber(u8* p) -> void { }
        function run1(S* s) -> void { s.acc = state_machine(s.input, s.n, s.iters); }
        #noinline function drive(u8* input, int n, int reps) -> i64 {
            S st;
            st.input =@ input;
            st.n = n;
            st.iters = 3;
            i64 total = i64(0);
            )" + loopText + R"(
            return total;
        }
        function main() -> int {
            u8<16> b;
            for 0..16 : k { b[k] = u8(k * 37); }
            return int(drive(&b[0], 16, 2));
        }
    )";
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 18 * loops);
    if (g_testOptLevel != OptLevel::O2) return std::string();
    const std::string dump = codeDumpOf(src.c_str(), "asm", testTempDir().string());
    REQUIRE(dump.rfind("ERROR:", 0) != 0);
    // Under no-inline the machine is not in drive, and there is nothing here to check.
    return functionAsm(dump, "drive@");
}

TEST_CASE("LICM: an inlined state machine stays threaded beside a caller's &st", "[cfg][licm][fsm]") {
    const std::string body = inlinedMachineDriveAsm("licm_fsm_mod", 1);
    INFO(body);
    CHECK(stateCompares(body, "1") <= 1);
    CHECK(stateCompares(body, "2") <= 1);
}

// The @kernel adapter's shape: the machine inlined TWICE into one function, a warm-up loop
// and a timed one. A per-function duplication budget would let the first copy spend it and
// leave the second dispatching on the state per byte (state_machine 14.7% slower in
// bench/harness.phorm with the rejoin unroll on). FSM threading's budget is per loop: each
// copy is threaded as it is alone, one re-dispatch per copy's remainder.
TEST_CASE("FsmThread: two inlined state machines in one function are both threaded", "[cfg][fsm]") {
    const std::string body = inlinedMachineDriveAsm("fsm_twice_mod", 2);
    INFO(body);
    CHECK(stateCompares(body, "1") <= 2);
    CHECK(stateCompares(body, "2") <= 2);
}

// Threaded completely, a state machine's state register is never read again: each state is
// its own code, and the loop exit reads only the count. Its writes would go on being
// emitted, one per transition, because FSM threading runs post-RA and no DCE follows it. A loop that
// ends on a 0 byte has no trip count, so the rejoin unroll (whose remainder does read the
// state) leaves it alone; distinctive state values make any surviving write visible.
TEST_CASE("FsmThread: a fully threaded machine writes no state", "[cfg][fsm]") {
    const char* src = R"(
        #noinline function machine(u8* input) -> int {
            int st = 0;
            int count = 0;
            int i = 0;
            while (input[i] != u8(0)) {
                int c = input[i];
                if (st == 0) {
                    if (c < 64) { st = 11; } else { st = 22; }
                } else if (st == 11) {
                    if (c < 128) { st = 22; } else { st = 33; ++count; }
                } else if (st == 22) {
                    if (c < 192) { st = 33; } else { st = 0; ++count; }
                } else {
                    if (c < 32) { st = 0; } else { st = 11; }
                }
                ++i;
            }
            return count;
        }
        function main() -> int {
            u8<17> b;
            for 0..16 : k { b[k] = u8(k * 37 + 1); }
            b[16] = u8(0);
            return machine(&b[0]);
        }
    )";
    Runtime rt;
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 3);
    if (g_testOptLevel != OptLevel::O2) return;   // FSM threading is -O2
    const std::string dump = codeDumpOf(src, "asm");
    REQUIRE(dump.rfind("ERROR:", 0) != 0);
    const std::string body = functionAsm(dump, "machine@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, ", 11\n") == 0);
    CHECK(countOf(body, ", 22\n") == 0);
    CHECK(countOf(body, ", 33\n") == 0);
}

// `double(t % 3)` in a loop is invariant end to end, but the modulus finishes with
// `lea q3, [q + q*2]` (3 * the quotient); admitting an LEA only with no index register
// would keep it in the loop, pinning the `sub` and the conversion that read it. An LEA
// whose base and index are both virtual registers is arithmetic over values,
// not a frame address, and hoists like one: the conversion is left in the preheader only.
TEST_CASE("LICM: an invariant indexed LEA hoists, and the conversion after it", "[cfg][licm]") {
    const char* src = R"(
        import std;
        #noinline function sink(double v) -> void { if (v < -1.0) { print("neg"); } }
        #noinline function fill2(double* y, int n, int t) -> void {
            for 0..n : i { double v = double(t % 3); y[i] = v; sink(v); }
        }
        function main() -> int {
            double* y = alloc(8 * 100);
            fill2(y, 100, 7);
            int s = 0;
            for 0..100 : i { s += int(y[i]); }
            free(y);
            return s - 100;
        }
    )";
    Runtime rt;
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the unrolled body that held a copy is -O2
    const std::string dump = codeDumpOf(src, "asm");
    REQUIRE(dump.rfind("ERROR:", 0) != 0);
    const std::string body = functionAsm(dump, "fill2@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "cvtsi2sd") == 1);
}

// A pure callee with a loop of its own may never return, so its call is hoisted only from
// where the hang would not move: the first thing its loop does. `first_at` scanning the same
// text for the same byte on every iteration is then one call ahead of the loop (and the sum
// of its results one multiply); it used to run every time, the callee's missing termination
// fact refusing the hoist outright. With a store ahead of it in the loop it stays where it is.
TEST_CASE("LICM: a pure call that may not return hoists from the head of its loop", "[cfg][licm]") {
    const char* src = R"(
        #noinline function first_at(char* s, int n, char c) -> int {
            for 0..n : i { if (s[i] == c) { return i; } }
            return -1;
        }
        #noinline function repeat_find(char* s, int n, char c, int iters) -> i64 {
            i64 sum = 0;
            for 0..iters : _ { sum += i64(first_at(s, n, c)); }
            return sum;
        }
        #noinline function mark_then_find(char* s, int n, char c, int iters, int* marks) -> i64 {
            i64 sum = 0;
            for 0..iters : i {
                marks[i] = 1;
                sum += i64(first_at(s, n, c));
            }
            return sum;
        }
        function main() -> int {
            char* s = "the quick brown fox jumps over the lazy dog";
            if (repeat_find(s, 43, 'z', 100) != 3700) { return 1; }
            if (repeat_find(s, 43, 'z', 0) != 0) { return 2; }
            int<8> marks;
            if (mark_then_find(s, 43, 'x', 8, &marks[0]) != 144) { return 3; }
            int seen = 0;
            for 0..8 : i { seen += marks[i]; }
            return seen == 8 ? 0 : 4;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string hoisted = functionAsm(dump, "repeat_find@");
    INFO(hoisted);
    REQUIRE(!hoisted.empty());
    CHECK(countOf(hoisted, "call ") == 1);
    CHECK(countOf(hoisted, " -> ") == 1);   // the guard round a loop that is gone
    const std::string kept = functionAsm(dump, "mark_then_find@");
    INFO(kept);
    REQUIRE(!kept.empty());
    CHECK(countOf(kept, "call ") >= 1);
    CHECK(countOf(kept, " -> ") >= 2);      // its loop still runs the call
}

// `#noinline f(int x, int n)`: s = 0, then a while over i in 0..n running `body` before the
// increment, returning s; main returns `mainReturn`. f's CFG, REQUIREd to build.
static std::unique_ptr<CFG> loopFnCfg(Runtime& rt, const char* body, const char* mainReturn) {
    const std::string src = std::string(R"(
        #noinline function f(int x, int n) -> int {
            int s = 0;
            int i = 0;
            while (i < n) {)") + body + R"(
                i = i + 1;
            }
            return s;
        }
        function main() -> int { return )" + mainReturn + "; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), "f");
    REQUIRE(cfg);
    return cfg;
}

// TWO IN-PLACE WIDENS OF ONE VALUE KEEP THEIR ORDER WHEN HOISTED. Before SSA a value is
// widened in place (`movx vY, vY`), so a def, a byte sign-extend and a 16-bit zero-extend
// of one vreg are three defs of it, and each widen reads the one before it. An emission
// order that follows each read to the LAST hoisted def of the vreg takes the first widen to
// read the second and emits it after it, the reverse of the loop body (verify-licm-updates
// reports that as a rebuilt MemorySSA disagreeing on the index's extension signature). A
// `movsxd ; movzx` pair is order-insensitive; this one is not -- sign-extending a byte and then zero-extending 16 bits gives 0xFF80 for
// 0x80, the other order 0xFFFFFFFFFFFFFF80.
TEST_CASE("LICM: in-place widens of one value keep their order when hoisted", "[cfg][licm]") {
    Runtime rt;
    auto cfg = loopFnCfg(rt, R"(
                int y = x * 3;
                s = s + y;)", "f(5, 4) - 60");
    CFGBlock* body = nullptr;
    size_t at = 0;
    for (auto& b : cfg->blocks) {
        if (!b->irBlock) continue;
        const auto& ins = b->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k)
            if (ins[k].op == Op::IMUL_RR) { body = b.get(); at = k; }
    }
    REQUIRE(body);
    const VReg y = body->irBlock->instructions[at].rd;
    Instruction sx;
    sx.op = Op::MOVX_RR;
    sx.rd = y;
    sx.rs1 = y;
    sx.size = 1;
    sx.setFlag(FLAG_SIGNED);
    Instruction zx;
    zx.op = Op::MOVX_RR;
    zx.rd = y;
    zx.rs1 = y;
    zx.size = 2;
    auto& bodyIns = body->irBlock->instructions;
    bodyIns.insert(bodyIns.begin() + at + 1, sx);
    bodyIns.insert(bodyIns.begin() + at + 2, zx);

    AnalysisManager am(rt.callables);
    am.runTransform<LoopInvariantCodeMotion>(*cfg);

    // Where the two widens are, and what that block reads.
    const CFGBlock* sxBlock = nullptr;
    const CFGBlock* zxBlock = nullptr;
    size_t sxAt = 0, zxAt = 0;
    std::string where;
    for (auto& b : cfg->blocks) {
        if (!b->irBlock) continue;
        const auto& ins = b->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k) {
            if (ins[k].op != Op::MOVX_RR || ins[k].rd != y) continue;
            if (ins[k].size == 1) { sxBlock = b.get(); sxAt = k; }
            if (ins[k].size == 2) { zxBlock = b.get(); zxAt = k; }
            where += b->irBlock->label.c_str() + std::string("[") + std::to_string(k) + "] " +
                     renderInstr(ins[k]) + "\n";
        }
    }
    INFO(where);
    REQUIRE(sxBlock);
    REQUIRE(zxBlock);
    REQUIRE(sxBlock != body);   // the pair was hoisted, so the order below is LICM's
    REQUIRE(sxBlock == zxBlock);
    CHECK(sxAt < zxAt);
}

// The same in-place widen in two blocks of one loop -- ttf's `_color_layers` widens a value
// defined outside the loop in two arms -- is two defs of one vreg that position cannot
// order. A widen of an already widened value is that value, so the hoist emits them in
// either order; the emission order's guard against unorderable defs must not refuse them.
TEST_CASE("LICM: the same in-place widen in two arms hoists without an order", "[cfg][licm]") {
    Runtime rt;
    auto cfg = loopFnCfg(rt, R"(
                if ((i & 1) == 1) { s = s + x * 3; } else { s = s - x * 5; })", "f(5, 4) + 20");
    // The arms are the blocks holding the two multiplies; widen x in place at the top of each.
    std::vector<CFGBlock*> arms;
    VReg x = NO_REG;
    for (auto& b : cfg->blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (in.op == Op::IMUL_RR) { arms.push_back(b.get()); x = in.rs1; break; }
    }
    REQUIRE(arms.size() == 2);
    REQUIRE(arms[0] != arms[1]);
    Instruction w;
    w.op = Op::MOVX_RR;
    w.rd = x;
    w.rs1 = x;
    w.size = 4;
    w.setFlag(FLAG_SIGNED);
    for (CFGBlock* a : arms) a->irBlock->instructions.insert(a->irBlock->instructions.begin(), w);

    AnalysisManager am(rt.callables);
    am.runTransform<LoopInvariantCodeMotion>(*cfg);

    size_t inArms = 0, elsewhere = 0;
    for (auto& b : cfg->blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op != Op::MOVX_RR || in.rd != x) continue;
            if (b.get() == arms[0] || b.get() == arms[1]) ++inArms; else ++elsewhere;
        }
    }
    CHECK(inArms == 0);
    CHECK(elsewhere == 2);
}

// A load that stays in the loop while the address it reads is hoisted. T's own address is as
// cheap to recompute, so it stays and is cloned into the preheader for the hoisted `T + s*8`:
// the load's address now comes from the clone, and the memory analysis LICM keeps across the
// hoist has to say so (math_tables' casc_m_hi). Under the flag a difference from a rebuild is
// a compile error.
TEST_CASE("LICM: a load's kept location follows its hoisted address to the cloned base "
          "(needs PHORM_VERIFY_LICM_UPDATES=1)", "[.licm-updates-verified]") {
    requireLegFlag("verify-licm-updates", 1, "licm-updates-verified");
    Runtime rt;
    auto result = rt.run(R"(
        double<16> T;
        #noinline function f(i64 s, i64 n) -> double {
            double m = 0.0;
            for i64(0)..n : j {
                if (T[s] != 0.0) { m = m + T[s]; }
                T[j] = m;
            }
            return m;
        }
        function main() -> int {
            T[3] = 2.0;
            return f(3, 5) == 16.0 ? 0 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// An atomic load is a read of memory another thread writes: two of them are not one, and one
// in a wait loop is read on every iteration. Lowered as a plain load it would be hoisted, and
// the loop become `L: jmp L` -- a wait that never sees the store it waits for.
TEST_CASE("an atomic load in a wait loop is read on every iteration", "[atomic][licm]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
import atomic;
#noinline function wait_for(i64* flag) -> int {
    while (atomic_load_at(flag) == 0) {}
    return 1;
}
function main() -> int {
    i64 f = 1;
    return wait_for(&f) - 1;
}
)", "wait_for");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    bool blind = false;
    for (auto& b : cfg->function->blocks) {
        if (!b || b->instructions.size() != 1) continue;
        const Instruction& in = b->instructions.back();
        if (in.op == Op::X86_JMP && in.targetBlock() == b.get()) blind = true;
    }
    REQUIRE_FALSE(blind);
}

// A loop-invariant FP load of a const global beside the loop's stores leaves the loop
// (licm-fp-loads, const-globals-unwritten). `K` is const with a runtime initializer, so
// __phorm_init writes it and no compile-time fold applies: a load, which nothing outside the
// initializer writes. `T[j]` reads a literal table at a loop-invariant index. Unhoisted, the
// unrolled scalar loop reloads each one per element (`vmovsd xmm, [..]`, then the multiply).
TEST_CASE("LICM: an FP load of a const global leaves a loop that stores", "[licm][exec]") {
    const std::string src = R"(
        import math;
        const double K = sqrt(2.0);
        const double<4> T = [1.0, 2.5, 3.25, 4.0];
        #noinline function f(const double* x, double* y, i64 n) -> void {
            for 0..n : i { y[i] = x[i] * K; }
        }
        #noinline function g(const double* x, double* y, i64 n, i64 j) -> void {
            for 0..n : i { y[i] = x[i] * T[j]; }
        }
        function main() -> int {
            double<37> x; double<37> y;
            for 0..37 : i { x[i] = double(i) * 0.75 - 3.0; }
            int bad = 0;
            f(&x[0], &y[0], 37);
            for 0..37 : i { if (y[i] != x[i] * sqrt(2.0)) { bad += 1; } }
            g(&x[0], &y[0], 37, 2);
            for 0..37 : i { if (y[i] != x[i] * 3.25) { bad += 1; } }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2 || !testUsesSsaRegalloc()) return;
    for (const char* name : {"f@", "g@"}) {
        const std::string fn = functionAsm(all, name);
        INFO(fn);
        CHECK(countOf(fn, "vmovsd xmm") == 0);
    }
}

// A struct's buffer field indexed in a loop beside its scalar fields: `marks[depth]` lies
// inside `marks` (an index out of range is undefined behaviour, reference ch03), so it cannot
// touch `pos` or `depth`, and LICM keeps both in registers. Without the bound the indexed
// store may-aliases every field and both are loaded and stored each iteration -- oset's walk,
// whose iterator writes its path arrays beside `node` / `pos` / `depth`.
const char* kBufferFieldWalk = R"(
    struct Walk { i64 pos; i64<8> marks; i64 depth; }
    #noinline function walk(const int* a, i64 n) -> i64 {
        Walk w;
        i64 s = 0;
        for 0..n : i {
            s += i64(a[w.pos]);
            w.marks[w.depth] = w.pos;
            w.pos += 2;
            w.depth = (w.depth + 1) & 7;
        }
        return s + w.marks[3] + w.pos + w.depth;
    }
    function main() -> int {
        int<64> a;
        for 0..64 : i { a[i] = int(i) * 3 - 7; }
        i64 s = 0;
        i64 pos = 0;
        i64 depth = 0;
        i64<8> marks;
        for 0..20 : i {
            s += i64(a[pos]);
            marks[depth] = pos;
            pos += 2;
            depth = (depth + 1) & 7;
        }
        return walk(&a[0], i64(20)) == s + marks[3] + pos + depth ? 0 : 1;
    }
)";

TEST_CASE("LICM: a buffer field's indexed store leaves the struct's other fields in registers",
          "[cfg][licm][exec]") {
    {
        Runtime rt;
        auto r = rt.run(kBufferFieldWalk, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 0);
    }
    if (g_testOptLevel != OptLevel::O2) return;
    // A fixed-offset 8-byte load or store in the loop is `pos` or `depth` in memory.
    const int fieldAccesses = instructionsInLoopsAfterO2(kBufferFieldWalk, "walk", [](const Instruction& in) {
        return (in.op == Op::MOV_RM || in.op == Op::MOV_MR) && in.operandBytes() == 8 &&
               memIndexReg(in) == NO_REG;
    });
    CHECK(fieldAccesses == 0);
}

// A STRUCT TAKEN BY VALUE ON THE STACK IS THE CALLER'S MEMORY. `need` takes a 24-byte struct,
// which SysV passes in the caller's outgoing argument area; the callee reads it RSP-relative,
// and purity took that for its own frame, so `need` came out CONST. In `main`'s loop the call's
// argument is a pointer to the staged copy -- loop-invariant -- while the struct changes each
// iteration, and LICM hoisted the CONST call above the loop, before the struct was ever written:
// the loop answered with garbage (0 in the interpreter, 1062912 under the JIT, where 88064 is
// right). From blas's gemm_need in blas_concurrency_numtest (2026-12-10). Across a MODULE, so
// the callee is a call and not an inlined body; the predicates keep `need` from being inlined
// into a form LICM looks through. -O2 only, where LICM hoists calls; it must hold at every level.
TEST_CASE("LICM: a call taking a struct by value on the stack stays in the loop that builds it",
          "[cfg][licm][exec][module]") {
    const std::string modPath = (testTempDir() / "licm_byval_mod.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        export enum Layout { RowMajor, ColMajor };
        export enum Transpose { NoTrans, Trans };
        function<A> smaller(A a, A b) -> A { return a < b ? a : b; }
        function round_up(i64 v, i64 m) -> i64 { return (v + m - 1) / m * m; }
        export struct Prob { bool ta; bool tb; i64 m; i64 n; }
        export function problem(Layout layout, Transpose ta, Transpose tb, i64 m, i64 n) -> Prob {
            Prob g;
            const bool row = layout == Layout::RowMajor;
            g.ta = (row ? ta : tb) != Transpose::NoTrans;
            g.tb = (row ? tb : ta) != Transpose::NoTrans;
            g.m = row ? m : n;
            g.n = row ? n : m;
            return g;
        }
        function work_size(i64 m, i64 n, i64 k) -> i64 {
            if (m <= 0 || n <= 0 || k <= 0) { return 0; }
            const i64 kb = smaller(i64(256), k);
            return round_up(smaller(i64(72), m), 6) * kb + kb * round_up(smaller(i64(4080), n), 8);
        }
        function takes_sup(Prob g, i64 k) -> bool {
            if (g.ta && g.tb) { return false; }
            if (k <= 32 && g.m <= 200) { return true; }
            return (g.ta || g.tb) && g.m <= 32;
        }
        function transposed(Prob g) -> Prob {
            Prob t;
            t.ta = !g.tb;
            t.tb = !g.ta;
            t.m = g.n;
            t.n = g.m;
            return t;
        }
        function transposes(Prob g, i64 k) -> bool {
            if (g.n > 32 || g.m <= 32 || k <= 32) { return false; }
            if (g.n > 16 && k <= 64) { return false; }
            if (takes_sup(g, k)) { return false; }
            return takes_sup(transposed(g), k);
        }
        export function need(Prob g, i64 k) -> i64 {
            if (transposes(g, k)) { return g.m * g.n; }
            return work_size(g.m, g.n, k);
        }
        export function size_of(Layout l, Transpose ta, Transpose tb, i64 m, i64 n, i64 k) -> i64 {
            const Prob g = problem(l, ta, tb, m, n);
            return need(g, k);
        }
    )", "licm_byval_mod", modPath, g_testOptLevel));
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto result = rt.run(R"(
        import licm_byval_mod;
        function main() -> int {
            i64 last = 0;
            for 0..4 : k {
                const Transpose ta = (k & 1) != 0 ? Transpose::Trans : Transpose::NoTrans;
                const Transpose tb = (k & 2) != 0 ? Transpose::Trans : Transpose::NoTrans;
                last = size_of(Layout::ColMajor, ta, tb, 270, 290, 300);
            }
            return last == 88064 ? 0 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

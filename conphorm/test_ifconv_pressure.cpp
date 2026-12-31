// If-conversion's pressure gate.
//
// A CMOV holds BOTH arm values live where the branch it replaces held only the
// one on the taken path, so every conversion costs one more simultaneously-live
// GPR. The gate declines when that does not fit.
//
// It exists because admitting LOAD-FUSED compares needs it: foldLoadIntoAlu runs
// first and folds the load into the compare, so `if (a[i] < b[i])` reaches the
// diamond classifier as CMP_RM / CMP_MR / CMP_MI. Admitting those without a
// pressure gate spills 8 bytes into test_shallow_fold_pressure's memmem-verify
// loop (see there; that test is the DECLINE half of this one).
//
// The two halves must both hold, and each one alone is satisfiable by a broken
// gate: "always decline" passes the pressure test, "always admit" passes this
// one. Together they pin the behaviour.
//
// Three rules, each recoverable from these assertions if the gate regresses:
//   * REGION is the diamond, not the enclosing loop. A CMOV's extra liveness is
//     local to the select; gating on the loop's peak asks whether the loop's
//     WORST point has room for a value that is not live there, which declines
//     all six of matmul's conversions.
//   * BUDGET is 16 - RSP - (RBP when framed), with NO extra margin. CSE takes a
//     margin because it pins a value for a whole loop; here a margin costs
//     conversions outright.
//   * DECLINE ONLY WHEN THE CONVERSION IS THE STRAW (fits now, not after). A
//     region already over budget spills whatever we do -- the CMOV is not the
//     cause, and refusing it prevents nothing.

#include <inphorm/ir_ops.h>

#include <platphorm/flag_registry.h>

#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>   // isCondJumpOp
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <cctype>
#include <string>

namespace {


// Compile `fn`, run the full O2 pipeline on it in isolation, count CMOVs.
// Same safety rules as test_shallow_fold_pressure's measure(): only one CFG is
// live at a time.
int cmovCount(Runtime& rt, const char* src, const char* fn) {
    auto cfg = buildCFGForFunction(rt, src, fn);
    if (!cfg || !cfg->function) return -1;
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    int n = 0;
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (isCmovccRR(in.op)) ++n;
    }
    return n;
}

// Both arms update the SAME accumulator, so the merge is a phi on one value --
// the shape int_alu_mix already if-converts. Low pressure: a handful of live
// values, well inside the budget.
//
// sel_reg compares register-resident values; sel_mem compares two LOADS, so
// foldLoadIntoAlu folds one into the compare and it becomes a memory-operand
// compare. sel_reg is the CONTROL: if it ever stops emitting a CMOV, this file
// is measuring the wrong thing and the sel_mem assertion means nothing.
const char* kSelect = R"(
function sel_reg(u64 seed, int n) -> i64 {
    i64 acc = i64(0);
    u64 s = seed;
    int i = 0;
    while (i < n) {
        s = s * u64(6364136223846793005) + u64(1442695040888963407);
        if ((s & u64(1)) == u64(0)) { acc += i64(11); } else { acc -= i64(23); }
        i = i + 1;
    }
    return acc;
}
function sel_mem(int* a, int* b, int n) -> i64 {
    i64 acc = i64(0);
    int i = 0;
    while (i < n) {
        if (a[i] < b[i]) { acc += i64(11); } else { acc -= i64(23); }
        i = i + 1;
    }
    return acc;
}
function main() -> int { return 0; }
)";

} // namespace

TEST_CASE("if-conversion converts a register-compare diamond", "[ifconv][regalloc]") {
    Runtime rt;
    // CONTROL. Establishes that if-conversion fires on this shape at all, so a
    // zero from sel_mem below means "the memory compare was refused" rather than
    // "this shape never converts". AT LEAST one: since selects form before the unroller
    // (`ifconv-before-unroll`), the converted body unrolls at -O2 and every copy carries
    // its own cmov.
    CHECK(cmovCount(rt, kSelect, "sel_reg") >= 1);
}

TEST_CASE("if-conversion converts a load-fused compare when pressure allows",
          "[ifconv][regalloc]") {
    Runtime rt;
    // The capability the pressure gate makes safe. `a[i] < b[i]` reaches
    // if-conversion as a memory-operand compare because foldLoadIntoAlu ran
    // first; with only four or so values live, +1 fits and it converts (at least once:
    // unrolled at -O2, each copy has its cmov).
    CHECK(cmovCount(rt, kSelect, "sel_mem") >= 1);
}

// heapsort's child pick. The && adds a third edge into the merge (the `c + 1 < n` false
// path), so the merge phi has three inputs; only the two from the triangle fold into the
// select (ifconv-multi-pred-merge). As a branch it is a coin flip on random data,
// while msvc emits a cmov.
const char* kChildPick = R"(
function pick(int* a, int child, int n) -> int {
    int c = child;
    if (c + 1 < n && a[c + 1] > a[c]) { ++c; }
    return c;
}
function main() -> int { return 0; }
)";

TEST_CASE("if-conversion converts a triangle whose merge has other predecessors",
          "[ifconv][regalloc]") {
    Runtime rt;
    CHECK(cmovCount(rt, kChildPick, "pick") == 1);
}

TEST_CASE("if-conversion into a multi-predecessor merge keeps the values",
          "[ifconv][exec]") {
    Runtime rt;
    const char* src = R"(
        function sift(int* a, int root, int n) -> void {
            int r = root;
            while (true) {
                int child = r * 2 + 1;
                if (child >= n) { return; }
                if (child + 1 < n && a[child + 1] > a[child]) { ++child; }
                if (a[r] >= a[child]) { return; }
                int t = a[r]; a[r] = a[child]; a[child] = t;
                r = child;
            }
        }
        function main() -> int {
            int<64> a;
            int x = 12345;
            for 0..64 : i { x = (x * 1103515245 + 12345) & 32767; a[i] = x % 1000; }
            int before = 0;
            for 0..64 : i { before += a[i]; }
            int start = 31;
            while (start >= 0) { sift(&a[0], start, 64); --start; }
            int end = 63;
            while (end > 0) { int t = a[0]; a[0] = a[end]; a[end] = t; sift(&a[0], 0, end); --end; }
            int after = a[0];
            int outOfOrder = 0;
            for 1..64 : i {
                after += a[i];
                if (a[i - 1] > a[i]) { ++outOfOrder; }
            }
            return outOfOrder + (after - before);
        }
    )";
    // 0 is correct: sorted (no adjacent pair out of order) and the same values (sum unchanged).
    auto r = rt.run(src, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// abs as gcc and LLVM emit it: `neg t, x ; cmovs` -- the NEG's sign flag selects, so no
// compare survives (abs_diff_sum's `d < 0 ? -d : d`). `neg_abs` is the NEGATED form,
// `x < 0 ? x : -x`, which must keep its compare: it is -abs, and the rewrite would
// return abs.
namespace {
const char* kAbs = R"(
function abs_lt(int x) -> int { return x < 0 ? -x : x; }
function abs_ge(int x) -> int { return x >= 0 ? x : -x; }
function abs_gt(int x) -> int { return x > 0 ? x : -x; }
function abs_le(int x) -> int { return x <= 0 ? -x : x; }
function neg_abs(int x) -> int { return x < 0 ? x : -x; }
)";

struct AbsShape { int negs = 0, signCmovs = 0, compares = 0; };
AbsShape absShapeAfterO2(const char* fn) {
    Runtime rt;
    const std::string src = std::string(kAbs) + "function main() -> int { return 0; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    AbsShape s;
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == Op::NEG_R) ++s.negs;
            if (in.op == Op::CMOVS_RR || in.op == Op::CMOVNS_RR) ++s.signCmovs;
            if (in.op == Op::TEST_RR || (in.op == Op::CMP_RI && in.imm == 0)) ++s.compares;
        }
    }
    return s;
}
} // namespace

TEST_CASE("if-conversion lowers abs to neg and a sign cmov", "[ifconv]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    for (const char* fn : {"abs_lt", "abs_ge", "abs_gt", "abs_le"}) {
        INFO(fn);
        const AbsShape s = absShapeAfterO2(fn);
        CHECK(s.negs == 1);
        CHECK(s.signCmovs == 1);
        CHECK(s.compares == 0);
    }
    CHECK(absShapeAfterO2("neg_abs").compares == 1);
}

TEST_CASE("if-conversion Exec: abs and -abs keep their values", "[ifconv][exec]") {
    Runtime rt;
    const std::string src = std::string(kAbs) + R"(
        function main() -> int {
            int<7> xs;
            xs[0] = 0; xs[1] = 1; xs[2] = -1; xs[3] = 2147483647; xs[4] = -2147483647;
            xs[5] = -2147483647 - 1; xs[6] = 12345;
            int bad = 0;
            for 0..7 : k {
                int x = xs[k];
                int want = x < 0 ? 0 - x : x;     // wraps at INT_MIN, as the branch does
                if (abs_lt(x) != want) { ++bad; }
                if (abs_ge(x) != want) { ++bad; }
                if (abs_gt(x) != want) { ++bad; }
                if (abs_le(x) != want) { ++bad; }
                if (neg_abs(x) != 0 - want) { ++bad; }
            }
            // CONSTANT arguments: inlined, the NEG folds to a constant while the cmovs
            // still reads its flags -- ConstProp must keep the NEG (got 0 want 84).
            bad += abs_lt(-42) + abs_lt(42) - 84;
            bad += abs_ge(-7) + abs_gt(-7) + abs_le(7) - 21;
            return bad;
        }
    )";
    // 0 is correct; otherwise the number of disagreeing results.
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// binary_search's step: the arms write DIFFERENT variables, so the merge carries two phis
// (`lo`, `hi`). Each becomes its own select (ifconv-multi-phi, LLVM foldTwoEntryPHINode),
// as msvc emits it (`cmovge` twice); kept as a branch it is a coin flip on random keys.
namespace {
const char* kTwoPhiSearch = R"(
function bsearch(int* a, int n, int key) -> int {
    int lo = 0;
    int hi = n - 1;
    int found = -1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] == key) { found = mid; break; }
        if (a[mid] < key) { lo = mid + 1; } else { hi = mid - 1; }
    }
    return found;
}
)";
} // namespace

TEST_CASE("if-conversion turns a two-phi merge into two selects", "[ifconv][regalloc]") {
    Runtime rt;
    const std::string src = std::string(kTwoPhiSearch) + "function main() -> int { return 0; }\n";
    CHECK(cmovCount(rt, src.c_str(), "bsearch") >= 2);
}

TEST_CASE("if-conversion Exec: a two-phi search finds what a scan finds", "[ifconv][exec]") {
    Runtime rt;
    const std::string src = std::string(kTwoPhiSearch) + R"(
        function main() -> int {
            int<200> a;
            for 0..200 : i { a[i] = int(i) * 3; }
            int bad = 0;
            for 0..650 : key {
                int want = -1;
                for 0..200 : i { if (a[i] == int(key)) { want = int(i); } }
                if (bsearch(&a[0], 200, int(key)) != want) { ++bad; }
            }
            return bad;
        }
    )";
    // 0 is correct; otherwise the number of keys found at the wrong place (or not at all).
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The FP ops a function keeps after the O2 pipeline, by kind: what the tests below assert on.
struct IfConvFpShape { int blends = 0; int mins = 0; int adds = 0; int divs = 0; int branches = 0; int muls = 0; int ands = 0; };
IfConvFpShape ifConvFpShapeAfterO2(Runtime& rt, const char* src, const char* fn) {
    IfConvFpShape s;
    auto cfg = buildCFGForFunction(rt, src, fn);
    if (!cfg || !cfg->function) {
        s.blends = -1;
        return s;
    }
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            switch (in.op) {
                case Op::VBLENDVPD_RR: ++s.blends; break;
                case Op::ANDPD_RR: case Op::VANDPD_RR: ++s.ands; break;
                case Op::MINSD_RR: case Op::VMINSD_RRR: ++s.mins; break;
                case Op::ADDSD_RR: case Op::ADDSD_RM: case Op::ADDSD_RM_MEM:
                case Op::VADDSD_RRR: case Op::VADDSD_RC: case Op::VADDSD_RM_MEM: ++s.adds; break;
                case Op::DIVSD_RR: case Op::DIVSD_RM: case Op::DIVSD_RM_MEM:
                case Op::VDIVSD_RRR: case Op::VDIVSD_RM_MEM: ++s.divs; break;
                default: {
                    if (isCondJumpOp(in.op)) ++s.branches;
                    // A multiply in any form, fused or folded: the mnemonic says it.
                    std::string name = opToString(in.op);
                    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (name.find("mul") != std::string::npos || name.find("fma") != std::string::npos ||
                        name.find("fnma") != std::string::npos) ++s.muls;
                    break;
                }
            }
    }
    return s;
}

// A divide in an arm stays behind its branch (ifconv-keep-div-arm): selecting it runs the
// unpipelined divide on every call, where the predicted branch skips it. sinh's `ax < 1 ?
// .. / (t + 1) : ..` converted costs +24%. Values against a reference that cannot convert.
const char* kIfConvDivArm = R"(
#noinline function div_arm(double t) -> double { return t < 1.0 ? t / (t + 3.0) : t * 0.5; }
#noinline function div_ref(double t) -> double {
    if (t < 1.0) { return t / (t + 3.0); }
    return t * 0.5;
}
function main() -> int {
    int bad = 0;
    for 0..40 : k {
        const double t = double(k) * 0.125 - 1.5;
        if (div_arm(t) != div_ref(t)) { ++bad; }
    }
    return bad;
}
)";

TEST_CASE("if-conversion leaves a divide in an arm behind its branch", "[ifconv]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;   // one program a Runtime
    const IfConvFpShape s = ifConvFpShapeAfterO2(rt, kIfConvDivArm, "div_arm");
    CHECK(s.blends == 0);
    CHECK(s.branches >= 1);
    CHECK(s.divs == 1);
}

TEST_CASE("if-conversion Exec: a divide kept in its arm keeps its values", "[ifconv][exec]") {
    Runtime rt;
    auto r = rt.run(kIfConvDivArm, g_testOptLevel);   // 0 is correct, else the count that differ
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// A select against +0.0 is the compare's mask ANDed with the other value (andpd), not a blend:
// one cycle on the value's chain where vblendvpd takes two or three -- gcc's `cmpnltsd ;
// andpd` for DLASQ5's `if (d < t) d = 0`. With the zero where the mask is set, the compare
// takes the negated predicate. Bits against a reference whose zero arm is a call, which
// nothing converts: NaNs, signed zeros and ties included.
const char* kIfConvAndZero = R"(
import memory;
#noinline function zero() -> double { return 0.0; }
#noinline function flush_lo(double d, double t) -> double { return d < t ? 0.0 : d; }
#noinline function keep_lo(double d, double t) -> double { return d < t ? d : 0.0; }
function main() -> int {
    double<7> v;
    v[0] = 1.5;
    v[1] = -2.0;
    v[2] = 0.0;
    v[3] = -0.0;
    v[4] = 0.0 / 0.0;
    v[5] = 1e-300;
    v[6] = 1.5;
    int bad = 0;
    for 0..7 : i {
        for 0..7 : j {
            const double d = v[i];
            const double t = v[j];
            const double f = d < t ? zero() : d;
            const double k = d < t ? d : zero();
            if (bit_cast<u64>(flush_lo(d, t)) != bit_cast<u64>(f)) { ++bad; }
            if (bit_cast<u64>(keep_lo(d, t)) != bit_cast<u64>(k)) { ++bad; }
        }
    }
    return bad;
}
)";

TEST_CASE("if-conversion selects against +0.0 with an AND of the mask", "[ifconv]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    for (const char* fn : {"flush_lo", "keep_lo"}) {
        Runtime rt;   // one program a Runtime
        const IfConvFpShape s = ifConvFpShapeAfterO2(rt, kIfConvAndZero, fn);
        INFO(fn);
        CHECK(s.blends == 0);
        CHECK(s.ands == 1);
        CHECK(s.branches == 0);
    }
}

TEST_CASE("if-conversion Exec: an AND against +0.0 keeps the select's bits", "[ifconv][exec]") {
    Runtime rt;
    auto r = rt.run(kIfConvAndZero, g_testOptLevel);   // 0 is correct, else the count that differ
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// SelectSink's tree sinking (arm_tree_match.h): two arms computing one tree on different
// constants -- acos's tails' shape, `(c - k x) 3 + x` -- are one tree after the merge on
// selected constants, so the function multiplies twice where each arm did. Values against a
// reference whose arms are calls, which nothing merges.
const char* kSelectSinkTree = R"(
import memory;
#noinline function tree_arms(double x) -> double {
    double v = 0.0;
    if (x > 1.0) { v = (3.25 - 1.75 * x) * 3.0 + x; } else { v = (0.25 - -1.25 * x) * 3.0 + x; }
    return v;
}
#noinline function arm_a(double x) -> double { return (3.25 - 1.75 * x) * 3.0 + x; }
#noinline function arm_b(double x) -> double { return (0.25 - -1.25 * x) * 3.0 + x; }
function main() -> int {
    int bad = 0;
    for 0..64 : k {
        const double x = double(k) * 0.0625 - 1.5;
        const double want = x > 1.0 ? arm_a(x) : arm_b(x);
        if (bit_cast<u64>(tree_arms(x)) != bit_cast<u64>(want)) { ++bad; }
    }
    return bad;
}
)";

TEST_CASE("SelectSink sinks two arms of one tree into one", "[ifconv]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    const IfConvFpShape s = ifConvFpShapeAfterO2(rt, kSelectSinkTree, "tree_arms");
    CHECK(s.muls == 2);
}

// Diamonds in a chain, each one's arm trees reading values the merge before it defines.
// SelectSink rebuilding each merge block's instruction vector while its def index still points
// into the old one would let the next diamond's tree match read freed memory (a heap
// use-after-free under Release+ASan; at random an access violation in constantBits). 0 is
// correct.
const char* kSelectSinkChain = R"(
#noinline function f(double a, double b, int c, int d) -> double {
    double t = 0.0;
    if (c > 0) { t = a * 2.0; } else { t = b * 2.0; }
    double u = 0.0;
    if (d > 0) { u = t * 3.0 + 1.0; } else { u = t * 5.0 + 1.0; }
    double v = 0.0;
    if (c > d) { v = u * 7.0 + t; } else { v = u * 9.0 + t; }
    return v;
}
function main() -> int {
    double s = 0.0;
    for (int i = 0; i < 8; ++i) { s = s + f(1.0, 2.0, i - 3, 4 - i); }
    return int(s) - 800;   // 4 * 121 + 4 * 79
}
)";

TEST_CASE("SelectSink reads the defs of a merge it already rebuilt", "[ifconv]") {
    Runtime rt;
    auto r = rt.run(kSelectSinkChain, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

TEST_CASE("SelectSink Exec: an arms' tree sunk keeps its values", "[ifconv][exec]") {
    Runtime rt;
    auto r = rt.run(kSelectSinkTree, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// The if-conversion slot ahead of the early jump threading (ifconv-before-thread), which runs
// before CSE and CFG simplify. Each case is a shape the later slot gets right and the early
// one must too:
//   * a range test `c >= 48 && c <= 57`: no && arm is cloned there, so foldRangeCheckBranches
//     still sees two tests sharing their false arm and makes one unsigned compare -- a clone
//     would part them and leave atoi_loop two branches a byte (+159%);
//   * a clamp `x > 22 ? 22 : x` compares one materialized 22 and selects another (no CSE
//     yet): the same constant is one value, a MINSD, not a compare and a blend;
//   * `x > t ? x + x : x + 1` is `x + (x > t ? x : 1)`, SelectSink running first: one add.
const char* kIfConvEarly = R"(
import math;
#noinline function digits(u8* s, int n) -> i64 {
    i64 sum = i64(0);
    int v = 0;
    for 0..n : i {
        const int c = int(s[i]);
        if (c >= 48 && c <= 57) { v = v * 10 + (c - 48); } else { sum += i64(v); v = 0; }
    }
    return sum + i64(v);
}
#noinline function clamp22(double x) -> double {
    const double ax = fabs(x);
    return ax > 22.0 ? 22.0 : ax;
}
#noinline function sunk(double x, double t) -> double { return x > t ? x + x : x + 1.0; }
#noinline function digits_ref(u8* s, int n) -> i64 {
    i64 sum = i64(0);
    int v = 0;
    int i = 0;
    while (i < n) {
        const int c = int(s[i]);
        if (c < 48) { sum += i64(v); v = 0; }
        else if (c > 57) { sum += i64(v); v = 0; }
        else { v = v * 10 + (c - 48); }
        ++i;
    }
    return sum + i64(v);
}
function main() -> int {
    u8<40> s;
    for 0..40 : k { s[k] = u8(k % 7 == 3 ? 32 : 48 + (k * 7) % 10); }
    int bad = 0;
    if (digits(&s[0], 40) != digits_ref(&s[0], 40)) { ++bad; }
    for 0..60 : k {
        const double x = double(k) - 30.5;
        const double ax = fabs(x);
        if (clamp22(x) != (ax > 22.0 ? 22.0 : ax)) { ++bad; }
        if (sunk(x, 3.0) != (x > 3.0 ? x * 2.0 : x + 1.0)) { ++bad; }
    }
    if (clamp22(0.0 / 0.0) == clamp22(0.0 / 0.0)) { ++bad; }   // a NaN passes the clamp
    return bad;
}
)";

TEST_CASE("if-conversion before the jump threading keeps the later slot's shapes (needs PHORM_IFCONV_BEFORE_THREAD=1)",
          "[.ifconv-early]") {
    requireLegFlag("ifconv-before-thread", 1, "ifconv-early");
    if (g_testOptLevel != OptLevel::O2) return;
    {
        Runtime rt;   // one program a Runtime
        CHECK(cmovCount(rt, kIfConvEarly, "digits") >= 1);
    }
    {
        Runtime rt;
        const IfConvFpShape clamp = ifConvFpShapeAfterO2(rt, kIfConvEarly, "clamp22");
        CHECK(clamp.mins == 1);
        CHECK(clamp.blends == 0);
    }
    {
        Runtime rt;
        CHECK(ifConvFpShapeAfterO2(rt, kIfConvEarly, "sunk").adds == 1);
    }
    Runtime rt;
    auto r = rt.run(kIfConvEarly, g_testOptLevel);   // 0 is correct, else the count that differ
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// An && / ||'s shared arm is cloned only when its values are read nowhere but the arm and the
// merge's phis. A hash probe's `if (bh == h && b[idx].key == key) return idx;` shares its
// return arm, whose `idx` the loop's next iteration also reads: cloned, the merge would get a
// second way in and that reader no phi (umap's _um_find, strict SSA broken at the if-conversion).
const char* kIfConvProbe = R"(
struct Bucket { u64 hash; u32 key; int v; }
#noinline function probe(Bucket* b, u64 cap, u64 h, u32 key) -> u64 {
    u64 idx = h & (cap - u64(1));
    while (true) {
        const u64 bh = (b +@ idx).hash;
        if (bh == u64(0)) { return idx; }
        if (bh == h && (b +@ idx).key == key) { return idx; }
        idx = (idx + u64(1)) & (cap - u64(1));
    }
    return idx;
}
function main() -> int { return 0; }
)";

TEST_CASE("if-conversion clones a shared arm only when its values stay in the arm", "[ifconv]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kIfConvProbe, "probe");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);
}

// A max / min reads the compare's own operands, and an arm's value equal to one (a copy, or a
// second load of the same field) defined above the diamond is read no more: what is live into
// the entry SHRINKS, which the liveness update allows, as for the adc form, rather than
// throwing "a conversion must preserve what is live". Through raster's own fill (an edge's
// `lo` / `hi` beside a half-open test, the edge's fields read again after): a square covers
// its inside and nothing outside. Kernels cut down from it do not reach the shrink; the
// module does.
TEST_CASE("if-conversion Exec: raster's fill compiles and covers a square", "[ifconv][exec]") {
    Runtime rt;
    auto r = rt.run(R"(
        import std;
        import raster;
        function main() -> int {
            Contour c;
            push(c.pts, Pt(2.0, 2.0)); push(c.pts, Pt(10.0, 2.0));
            push(c.pts, Pt(10.0, 10.0)); push(c.pts, Pt(2.0, 10.0));
            Contour[] cs;
            push(cs, move(c));
            Bitmap b = raster_fill(cs, 12, 12);
            int bad = 0;
            if (bitmap_at(&b, 5, 5) != u8(255)) { ++bad; }
            if (bitmap_at(&b, 0, 0) != u8(0)) { ++bad; }
            if (bitmap_at(&b, 11, 6) != u8(0)) { ++bad; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(r.has_value());   // a throwing if-conversion is a compile error here
    CHECK(r.value() == 0);
}

// A select whose arms are 1 and 0, or x and x +- 1, is the compare's own bit: `setcc` for the
// first, `x +- setcc` for the second. On a conditional count that takes the select off the
// carried chain (`lea ; cmov` per element becomes one `add`; count_if ran at twice gcc's time).
// A select between unrelated values, or arms two apart, stays a cmov. The counts stay scalar:
// vectorized for 512 bits they count lanes under a mask to the last element, and hold no select.
TEST_CASE("SelectSetcc: a select of 1 / 0 or of x and x + 1 is the compare's bit", "[cfg][ifconv][selectsetcc][exec]") {
    const FlagOverride scalar("loop-vectorize", "0");
    const char* src = R"(
        #noinline function count_gt(int* p, int n, int thr) -> int {
            int k = 0;
            for 0..n : i {
                if (p[i] > thr) { ++k; }
            }
            return k;
        }
        #noinline function count_down(int* p, int n, int thr) -> int {
            int k = 1000;
            for 0..n : i {
                if (p[i] > thr) { --k; }
            }
            return k;
        }
        #noinline function b2i(bool a, bool b) -> int { return (a ? 1 : 0) + (b ? 1 : 0); }
        #noinline function not2i(int a) -> int { return a > 5 ? 0 : 1; }
        #noinline function in_range(int c) -> bool { return c >= 48 && c <= 57; }
        #noinline function gt_i64(i64 a, i64 b) -> i64 { return a > b ? 1 : 0; }
        #noinline function ult(u32 a, u32 b) -> int { return a < b ? 1 : 0; }
        #noinline function bump(i64 x, int c) -> i64 { return c == 7 ? x + 1 : x; }
        #noinline function drop(i64 x, int c) -> i64 { return c != 7 ? x : x - 1; }
        #noinline function bump32(u32 x, int c) -> u32 { return c == 7 ? x + 1 : x; }
        #noinline function two(i64 x, int c) -> i64 { return c == 7 ? x + 2 : x; }
        #noinline function pick(int c, int a, int b) -> int { return c > 0 ? a : b; }

        function main() -> int {
            int bad = 0;
            int<16> xs;
            for 0..16 : i { xs[i] = int(i) * 37 % 23; }
            int want = 0;
            for 0..16 : i { if (xs[i] > 11) { ++want; } }
            if (want == 0 || want == 16) { bad |= 1; }
            for 0..=16 : n {
                int upto = 0;
                for 0..n : i { if (xs[i] > 11) { ++upto; } }
                if (count_gt(&xs[0], int(n), 11) != upto) { bad |= 1; }
                if (count_down(&xs[0], int(n), 11) != 1000 - upto) { bad |= 1; }
            }
            if (b2i(true, true) != 2 || b2i(true, false) != 1 || b2i(false, true) != 1 || b2i(false, false) != 0) { bad |= 2; }
            if (not2i(6) != 0 || not2i(5) != 1 || not2i(-9) != 1) { bad |= 4; }
            if (!in_range(48) || !in_range(57) || in_range(47) || in_range(58) || in_range(-1)) { bad |= 8; }
            if (gt_i64(5, 4) != 1 || gt_i64(4, 5) != 0 || gt_i64(-1, 1) != 0 || gt_i64(9223372036854775807, -1) != 1) { bad |= 16; }
            const u32 top = 4294967295;
            if (ult(1, 2) != 1 || ult(2, 1) != 0 || ult(top, 1) != 0 || ult(1, top) != 1) { bad |= 32; }
            if (bump(10, 7) != 11 || bump(10, 6) != 10 || bump(-1, 7) != 0) { bad |= 64; }
            if (drop(10, 7) != 9 || drop(10, 6) != 10 || drop(0, 7) != -1) { bad |= 128; }
            if (bump32(top, 7) != 0 || bump32(top, 6) != top || bump32(41, 7) != 42) { bad |= 256; }
            if (two(10, 7) != 12 || two(10, 6) != 10 || pick(1, 3, 4) != 3 || pick(0, 3, 4) != 4) { bad |= 512; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the selects are -O2's if-conversion
    for (const char* fn : { "count_gt@", "count_down@", "b2i@", "not2i@", "in_range@", "gt_i64@", "ult@", "bump@",
                            "drop@", "bump32@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  cmov") == 0);
        CHECK(countOf(body, "  set") > 0);
    }
    for (const char* fn : { "two@", "pick@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "  cmov") == 1);
    }
}

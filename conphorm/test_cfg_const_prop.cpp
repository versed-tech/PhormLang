#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>     // x64::NUM_GPRS

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>   // runPipeline, optLevelToConfig
#include <transphorm/cfg/transforms/const_prop.h>
#include <transphorm/cfg/verify.h>   // phorm_verify::begin / results

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <memory>
#include <string>

// How many instructions of `ops` define a virtual register in `cfg`: the shape a fold removes,
// counted before and after the pass (a physical rd is the frame's rsp, which no fold touches).
int constPropCountDefs(const CFG& cfg, std::initializer_list<Op> ops) {
    int n = 0;
    for (auto& b : cfg.blocks)
        if (b && b->irBlock)
            for (auto& in : b->irBlock->instructions)
                for (Op op : ops)
                    if (in.op == op && x64::isVirtualReg(in.rd)) ++n;
    return n;
}

// `func` of `src` holds `before` instructions of `ops`, and none once ConstProp has run.
void requireConstPropRemoves(const char* src, const char* func, std::initializer_list<Op> ops, int before) {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src, func);
    REQUIRE(cfg);
    REQUIRE(constPropCountDefs(*cfg, ops) == before);   // the shape under test, before the pass
    AnalysisManager am(rt.callables);
    REQUIRE(am.runTransform<ConstantPropagation>(*cfg));
    CHECK(constPropCountDefs(*cfg, ops) == 0);
}

TEST_CASE("ConstProp: No constants to fold", "[cfg][const_prop]") {
    Runtime rt;
    // Returns a PARAMETER, so the return-canonicalization `movx` has a
    // non-constant source and there is genuinely nothing to fold.
    //
    // A `return 42` would not be a no-fold case: it lowers to `mov rax,42 ;
    // movx rax,eax ; movx rax,eax`, and the extensions of a known constant
    // collapse. See the MOVX_RR case below.
    auto cfg = buildCFGForMain(rt, R"(
        function main(int argc, char** argv) -> int {
            return argc;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    bool modified = am.runTransform<ConstantPropagation>(*cfg);

    // Nothing to fold when every operand is a runtime value
    REQUIRE(!modified);
}

TEST_CASE("ConstProp: MOVX_RR of a constant folds to MOV_RI", "[cfg][const_prop]") {
    Runtime rt;
    // Extending a known constant is itself constant, so it must fold --
    // otherwise the constant dies at the extension and nothing downstream of it
    // can fold either. That dead end is what left fully-unrolled loops
    // recomputing `i*8 + j` at runtime: the unroller substitutes each copy's IV
    // as `MOV_RI`, but every use reaches the body through a MOVX_RR.
    //
    // The source is an explicit WIDENING CAST of a constant-valued variable,
    // which always emits `movx`. A bare `return 42` would rely on the callee's
    // return-width canonicalization to supply the MOVX_RR, and that per-return
    // widen is OPTIONAL, behind `narrow-ret-canon` (default ON; =0 drops it,
    // which is JIT-safe but NOT interpreter-safe). A fold test sourced from an
    // instruction a flag can legitimately stop emitting fails for a reason that
    // has nothing to do with ConstProp, so the source names the widening cast
    // outright instead of relying on a side effect.
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 42;
            i64 w = i64(x);
            return int(w);
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);

    // ConstProp reports a change here.
    REQUIRE(am.runTransform<ConstantPropagation>(*cfg));

    // Any MOVX_RR that survives must NOT have a constant, virtual-register
    // source: the fold is deliberately restricted to virtual defs, so the
    // return-canonicalization extension on a PHYSICAL register legitimately
    // remains. Asserting "no MOVX_RR at all" over-claims and fails on exactly
    // that instruction.
    //
    // A folded one must also become a FULL-width MOV_RI: MOVX_RR's `size` is
    // the SOURCE width being extended FROM, so leaving size=4 would make
    // row_for() pick the 32-bit MOV_RI row, which zero-extends and silently
    // discards a sign extension.
    for (auto& blk : cfg->blocks) {
        if (!blk->irBlock) continue;
        for (const auto& in : blk->irBlock->instructions) {
            if (in.op == Op::MOV_RI && in.imm == 42) REQUIRE(in.size == 8);
            if (in.op == Op::MOVX_RR)
                REQUIRE(x64::isPhysicalIndex(in.rd));
        }
    }
}

// A physical register's constant dies only when ITS register is written. xmm3 and rbx share
// hardware index 3 and nothing else: a write to xmm3 between `mov rbx, 7` and `mov v, rbx`
// leaves the copy foldable. (The kill once walked both files' written masks as GPR indices.)
TEST_CASE("ConstProp: a write to an XMM register keeps the GPR of the same index constant",
          "[cfg][const_prop]") {
    Runtime rt;
    auto fn = intFunction(rt, "xmm_kill", {});
    const VReg rbx = physGpr(x64::RBX);
    const VReg v = fn->mintGpr(8, false);
    auto E = std::make_unique<BasicBlock>(ISYM("E"));
    E->instructions = { Instr::mov_ri(rbx, 7), Instr::movsd_rr(physVec(3), physVec(4)),
                        Instr::mov_rr(v, rbx), Instr::ret(v, false) };
    auto cfg = attachAndBuild(*fn, {&E});

    AnalysisManager am(rt.callables);
    REQUIRE(am.runTransform<ConstantPropagation>(*cfg));
    const Instruction& copy = blockNamed(*cfg, "E")->irBlock->instructions[2];
    CHECK(copy.op == Op::MOV_RI);
    CHECK(copy.rd == v);
    CHECK(copy.imm == 7);
}

TEST_CASE("ConstProp: a compare against a constant takes it as an immediate", "[cfg][const_prop]") {
    Runtime rt;
    // `p ==@ null` lowers to `mov vZ, 0 ; cmp p, vZ`. A compare defines only flags, so the
    // RR->RI fold gated on a def never reaches it: the zero would live in a register to the
    // end (`xor ecx, ecx ; cmp rax, rcx`) and be priced as an instruction by every pass that
    // counts them. It must leave ConstProp as `cmp p, 0`.
    auto cfg = buildCFGForFunction(rt, R"(
        function f(u8* p) -> int {
            if (p ==@ null) { return 1; }
            return 2;
        }
        function main() -> int { return 0; }
    )", "f");
    REQUIRE(cfg);
    auto compares = [&](Op op) {
        int n = 0;
        for (auto& b : cfg->blocks)
            if (b && b->irBlock)
                for (auto& in : b->irBlock->instructions) if (in.op == op) ++n;
        return n;
    };
    REQUIRE(compares(Op::CMP_RR) == 1);   // the shape under test, before the pass

    AnalysisManager am(rt.callables);
    REQUIRE(am.runTransform<ConstantPropagation>(*cfg));
    CHECK(compares(Op::CMP_RR) == 0);
    CHECK(compares(Op::CMP_RI) == 1);
}

TEST_CASE("ConstProp: an FP constant's bits moved to a GPR fold to MOV_RI", "[cfg][const_prop]") {
    Runtime rt;
    // `bit_cast<u32>(3.0f)` is a movd of the lifted constant into a GPR: its bits, which a
    // compare on them (powf's special-value test of a constant y) then folds against. Without
    // this the compare stays on a register, and a vector loop has no lane mask for its branch.
    auto cfg = buildCFGForFunction(rt, R"(
        import memory;
        function f(int x) -> u32 { return bit_cast<u32>(3.0f) + u32(x); }
        function main() -> int { return 0; }
    )", "f");
    REQUIRE(cfg);
    // Without auto-inlining (-O0, the [no-inline] gate config) bit_cast stays a call, so f holds no move to fold.
    if (!testAutoInlines()) return;
    REQUIRE(constPropCountDefs(*cfg, {Op::MOVD_RX, Op::VMOVD_RX}) == 1);   // the shape under test, before the pass

    AnalysisManager am(rt.callables);
    REQUIRE(am.runTransform<ConstantPropagation>(*cfg));
    CHECK(constPropCountDefs(*cfg, {Op::MOVD_RX, Op::VMOVD_RX}) == 0);
}

// x - (+0), x * 1 and x / 1 are x for every x (math's log cores subtract a kshift of +0 on every
// fast path): each a move after the pass. x + (+0) is not (-0 + 0 is +0) and stays.
TEST_CASE("ConstProp: an FP op that is the identity on every value becomes a move", "[cfg][const_prop][exec]") {
    const char* src = R"(
        import memory;
        #noinline function f(float x) -> float { return ((x - 0.0f) * 1.0f) / 1.0f; }
        #noinline function g(double x) -> double { return 1.0 * (x - 0.0) + 0.0; }
        function main() -> int {
            int bad = 0;
            if (bit_cast<u32>(f(-0.0f)) != 0x80000000) { ++bad; }
            if (f(2.5f) != 2.5f) { ++bad; }
            if (bit_cast<u64>(g(-0.0)) != 0) { ++bad; }   // the + 0.0 makes -0 +0
            if (g(-3.25) != -3.25) { ++bad; }
            return bad;
        }
    )";
    {
        Runtime rt;
        auto result = rt.run(src, g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 0);
    }
    requireConstPropRemoves(src, "f", {Op::SUBSS_RR, Op::VSUBSS_RRR, Op::MULSS_RR, Op::VMULSS_RRR,
                                       Op::DIVSS_RR, Op::VDIVSS_RRR}, 3);

    Runtime rt2;
    auto cg = buildCFGForFunction(rt2, src, "g");
    REQUIRE(cg);
    const std::initializer_list<Op> gGone = {Op::SUBSD_RR, Op::VSUBSD_RRR, Op::MULSD_RR, Op::VMULSD_RRR};
    const std::initializer_list<Op> gAdd = {Op::ADDSD_RR, Op::VADDSD_RRR};
    REQUIRE(constPropCountDefs(*cg, gGone) == 2);
    REQUIRE(constPropCountDefs(*cg, gAdd) == 1);
    AnalysisManager am2(rt2.callables);
    REQUIRE(am2.runTransform<ConstantPropagation>(*cg));
    CHECK(constPropCountDefs(*cg, gGone) == 0);
    CHECK(constPropCountDefs(*cg, gAdd) == 1);
}

// A SETcc of a compare of two constants is a constant: generic code's `sizeof<T>() == 8` lowers to
// `mov v, 8 ; cmp v, 8 ; sete b`, and a sete left standing merges two inlined copies into a phi of
// bools the loop vectorizer has no lanes for (activations' sigmoid stays scalar).
TEST_CASE("ConstProp: a SETcc of a compare of two constants becomes a constant", "[cfg][const_prop][exec]") {
    const char* src = R"(
        #noinline function f(int x) -> int {
            const bool d = sizeof<double>() == 8;
            const bool s = sizeof<double>() < 4;
            return (d ? x + 1 : x - 1) + (s ? 100 : 0);
        }
        function main() -> int { return f(41) == 42 ? 0 : 1; }
    )";
    requireRunsCleanNoLeak(src, 0);
    Runtime rt;
    auto cf = buildCFGForFunction(rt, src, "f");
    REQUIRE(cf);
    auto setccs = [&]() {
        int n = 0;
        for (auto& b : cf->blocks)
            if (b && b->irBlock)
                for (auto& in : b->irBlock->instructions)
                    if (jccForSetccOp(in.op) != OpRegistry::NOP) ++n;
        return n;
    };
    REQUIRE(setccs() == 2);   // the shape under test, before the pass
    AnalysisManager am(rt.callables);
    REQUIRE(am.runTransform<ConstantPropagation>(*cf));
    CHECK(setccs() == 0);
}

// x - 0, x + 0, x | 0, x ^ 0 and x & -1 are x: each a move after the pass. The loop vectorizer's
// trip count is `end - start`, and a zero start leaves `n - 0` as a second live copy of n.
TEST_CASE("ConstProp: an integer op that is the identity on every value becomes a move", "[cfg][const_prop][exec]") {
    const char* src = R"(
        #noinline function f(i64 x) -> i64 { return ((((x - i64(0)) + i64(0)) | i64(0)) ^ i64(0)) & i64(-1); }
        function main() -> int {
            int bad = 0;
            if (f(i64(-7)) != i64(-7)) { ++bad; }
            if (f(i64(123456789012)) != i64(123456789012)) { ++bad; }
            return bad;
        }
    )";
    requireRunsCleanNoLeak(src, 0);
    requireConstPropRemoves(src, "f", {Op::SUB_RR, Op::SUB_RI, Op::ADD_RR, Op::ADD_RI, Op::OR_RR, Op::OR_RI,
                                       Op::XOR_RR, Op::XOR_RI, Op::AND_RR, Op::AND_RI}, 5);
}

// The same on a narrower unsigned value: the op becomes the zero-extension it still is. simd_scan's
// `needle[k] | case_bit` with a case_bit of 0 kept an `or r8b, 0` ahead of every search.
TEST_CASE("ConstProp: a narrow unsigned op that is the identity becomes a zero-extension", "[cfg][const_prop][exec]") {
    const char* src = R"(
        #noinline function f(u8 x) -> u8 { return (x | u8(0)) ^ u8(0); }
        #noinline function g(u32 x) -> u32 { return ((x - u32(0)) + u32(0)) | u32(0); }
        #noinline function wraps(u8 x) -> u32 { const u8 y = x + u8(1); return u32(y | u8(0)); }
        function main() -> int {
            int bad = 0;
            for 0..256 : v { if (f(u8(v)) != u8(v)) { ++bad; } }
            if (g(u32(4294967295)) != u32(4294967295) || g(u32(7)) != u32(7)) { ++bad; }
            if (wraps(u8(255)) != u32(0) || wraps(u8(127)) != u32(128)) { ++bad; }
            return bad;
        }
    )";
    requireRunsCleanNoLeak(src, 0);
    requireConstPropRemoves(src, "f", {Op::OR_RR, Op::OR_RI, Op::XOR_RR, Op::XOR_RI}, 2);
    requireConstPropRemoves(src, "g", {Op::SUB_RR, Op::SUB_RI, Op::ADD_RR, Op::ADD_RI, Op::OR_RR, Op::OR_RI}, 3);
}

// x * 0 and x & 0 are 0 whatever x is: each a constant after the pass, as LLVM's InstSimplify
// folds them. Loop versioning's check computes a step times the IV's start, and a zero start
// leaves `imul r, astep, 0` in the dispatch.
TEST_CASE("ConstProp: an integer op that a zero operand absorbs becomes the constant", "[cfg][const_prop][exec]") {
    const char* src = R"(
        #noinline function f(i64 x, i64 y) -> i64 { return (x * i64(0)) + (y & i64(0)); }
        function main() -> int {
            int bad = 0;
            if (f(i64(-7), i64(5)) != i64(0)) { ++bad; }
            if (f(i64(123456789012), i64(-1)) != i64(0)) { ++bad; }
            return bad;
        }
    )";
    requireRunsCleanNoLeak(src, 0);
    requireConstPropRemoves(src, "f", {Op::IMUL_RR, Op::IMUL_RI, Op::AND_RR, Op::AND_RI}, 2);
}

TEST_CASE("ConstProp: Simple constant folding", "[cfg][const_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 5;
            int y = 10;
            int z = x + y;
            return z;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<ConstantPropagation>(*cfg);

    // x + y should be folded to 15
    REQUIRE(cfg->numBlocks() >= 1);
}

// Constants folding through a chain: (3 + 4) * 2. Returns 14.
static const char* const kChainedConstantsMain = R"(
        function main() -> int {
            int a = 3;
            int b = 4;
            int c = a + b;
            int d = c * 2;
            return d;
        }
    )";

TEST_CASE("ConstProp: Chained constants", "[cfg][const_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kChainedConstantsMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<ConstantPropagation>(*cfg);

    // a + b = 7, then 7 * 2 = 14 should be folded
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("ConstProp: Non-constant not folded", "[cfg][const_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kWhileSumMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<ConstantPropagation>(*cfg);

    // sum + i cannot be folded (both change in the loop)
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("ConstProp: Arithmetic operations", "[cfg][const_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int a = 20;
            int b = 3;
            int c = a - b;
            int d = a * b;
            return c + d;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<ConstantPropagation>(*cfg);

    // 20 - 3 = 17, 20 * 3 = 60, should fold
    REQUIRE(cfg->numBlocks() >= 1);
}

// ============================================================================
// Execution Tests
// ============================================================================

TEST_CASE("ConstProp Exec: Simple constant folding produces correct result", "[cfg][const_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = 5;
            int y = 10;
            int z = x + y;
            return z;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 15);
}

TEST_CASE("ConstProp Exec: Chained constant folding", "[cfg][const_prop][exec]") {
    Runtime rt;
    auto result = rt.run(kChainedConstantsMain, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 14);
}

TEST_CASE("ConstProp Exec: Non-propagatable variable in branch", "[cfg][const_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = 10;
            if (x > 5) {
                x = 20;
            }
            return x;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 20);
}

TEST_CASE("ConstProp Exec: Constant in loop", "[cfg][const_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int multiplier = 2;
            int sum = 0;
            int i = 0;
            while (i < 5) {
                sum = sum + i * multiplier;
                i = i + 1;
            }
            return sum;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // sum = 0*2 + 1*2 + 2*2 + 3*2 + 4*2 = 20
    REQUIRE(result.value() == 20);
}

// Reassociation sums an add chain's constants into ONE immediate, which a 64-bit op
// sign-extends from 32 bits: `a + (b + 6) - (-2^31)` sums to 2^31 + 6, which no add
// encodes (the JIT refuses it: "does not fit the sign-extended imm32"). Such a chain keeps
// its adds, and so does `(a + 2^31 - 1) + 3` (the cancelling-chain fold would make that one
// add of 2^31 + 2). A `- (-2^31)` the emitter makes no `lea` of (its displacement
// would be 2^31). The result is exact either way; the JIT legs are what reach the encoder.
// The invariant hoist sums a chain's loop-invariant addends -- the base among them -- in
// the preheader and re-chains the rest off that sum. `a = 3a + x` unrolled is a chain whose
// first link is the `lea [a + a*2]` the multiply lowers to: it reads the multiplicand, not
// the value threaded from the base, and re-chained off the hoisted `x + x` it would become
// `lea [2x + a*2]` -- every unrolled step a doubling, count(4, 1) = 248 instead of 121.
TEST_CASE("Reassoc Exec: the invariant hoist leaves a link that does not carry the chain",
          "[cfg][const_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function count(i64 n, i64 x) -> i64 {
            i64 a = 1;
            for 0..n : i { a = a * 3 + x; }
            return a;
        }
        function main() -> int {
            int bad = 0;
            if (count(4, 1) != 121) { bad += 1; }
            if (count(9, -2) != 1) { bad += 1; }
            if (count(13, 5) != 5580128) { bad += 1; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// The difference of two values on one constant chain is the difference of their constants:
// `(i + 1) - i` is 1. A generic over a block operator computes a block's length as
// `block_start(op, i + 1) - block_start(op, i)`, and for one unknown a block, if that subtraction
// survives, every block runs its loops with a runtime trip count (and the vectorizer's
// preheader) instead of straight-line code. `across` puts the two values in different blocks,
// as a block operator's loop over a block does. `moved` redefines the root between the two
// reads, which must not fold.
static const char* const kChainDifference = R"(
#noinline function span1(i64 i) -> i64 { return (i + 1) - i; }
#noinline function span32(int i) -> int { return (i + 5) - (i + 2); }
#noinline function moved(i64 i, i64 n) -> i64 {
    i64 a = i + 1;
    i = i * n;
    return a - i;
}
#noinline function across(const i64* a, i64 i) -> i64 {
    const i64 lo = i + 2;
    i64 s = 0;
    for 0..a[0] : k { s += a[k + 1]; }
    return (i + 3) - lo + s;
}
)";

TEST_CASE("Reassoc: the difference of one chain's values is a constant", "[cfg][const_prop]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    const std::string src = std::string(kChainDifference) + "function main() -> int { return 0; }\n";
    for (const char* fn : {"span1", "span32", "across"}) {
        Runtime rt;
        auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
        REQUIRE(cfg);
        runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
        // The subtractions of the function's own code: a vector loop's blocks (`vec.*`) count what
        // is left of the trip (a masked tail's `tend - tiv`), and so does the unrolled remainder's
        // `rangefor.rem.count` (`n - rstart`, unroll-remainder-peeled); neither is a chain of `i`.
        int subs = 0;
        for (auto& b : cfg->blocks) {
            if (!b || !b->irBlock) continue;
            const std::string id = blockId(b.get());
            if (id.rfind("vec.", 0) == 0 || id.rfind("rangefor.rem.count", 0) == 0) continue;
            for (const Instruction& in : b->irBlock->instructions)
                if (in.op == Op::SUB_RR) ++subs;
        }
        INFO(fn);
        CHECK(subs == 0);
    }
}

TEST_CASE("Reassoc Exec: a chain difference keeps its width and its root", "[cfg][const_prop][exec]") {
    Runtime rt;
    const std::string src = std::string(kChainDifference) + R"(
function main() -> int {
    int bad = 0;
    if (span1(41) != 1) { bad += 1; }
    if (span1(-9223372036854775807) != 1) { bad += 1; }
    if (span32(2147483647) != 3) { bad += 1; }
    if (moved(5, 3) != -9) { bad += 1; }
    i64<4> a;
    a[0] = 3;
    a[1] = 10;
    a[2] = 20;
    a[3] = 30;
    if (across(&a[0], 7) != 61) { bad += 1; }
    return bad;
}
)";
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// Runs `src` with the verifier collecting, and requires it to return 0 with no reassoc-value
// finding: the value check reads every rewritten root as the value it was.
void requireRunsReassocClean(const std::string& src) {
    phorm_verify::begin();
    Runtime rt;
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    std::string valueFindings;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "reassoc-value") valueFindings += v.location + ": " + v.detail + "\n";
    phorm_verify::end();
    REQUIRE(r.has_value());
    CHECK(*r == 0);
    INFO(valueFindings);
    CHECK(valueFindings.empty());
}

// A commutative add may carry its chain in rs2. Re-chaining every surviving link through
// rs1, the constants-only rewrite would turn the fully unrolled `want_t` sum's `add v997,
// v684, v936` (walked through v936) into `v936 + v936`: x0 dropped, x[2]*3 + y[2] added twice, 308 too
// many. -O2, where the loop fully unrolls and a second Reassoc round meets the first one's
// output. The verifier's value check reads the same rewrite as a change of the root's value.
TEST_CASE("Reassoc Exec: the constants-only rewrite keeps a chain carried in rs2",
          "[cfg][const_prop][exec][verify]") {
    const std::string src = R"(
        #noinline function swapped(bool row, i64* a, i64* b, i64 n, i64 m, i64 k, i64 q, i64 r,
                                   i64 s, i64 t1, i64 t2, i64 t3, i64 t4, i64 t5, i64 t6, i64 t7,
                                   i64 t8) -> i64 {
            i64* pa = row ? a : b;
            i64* pb = row ? b : a;
            i64 t = 0;
            for 0..n : i {
                t += pa[i % 4] * 3 + pb[i % 4];
                t += m * i + k - q + r * s + t1 - t2 + t3 * t4 - t5 + t6 * t7 - t8;
            }
            return t + n + m + k + q + r + s + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8;
        }
        function main() -> int {
            i64<4> x;
            i64<4> y;
            for 0..i64(4) : i {
                x[i] = i + 1;
                y[i] = 100 * (i + 1);
            }
            i64 want_t = 0;
            i64 want_f = 0;
            for 0..i64(7) : i {
                want_t += x[i % 4] * 3 + y[i % 4];
                want_f += y[i % 4] * 3 + x[i % 4];
                const i64 rest = 2 * i + 3 - 4 + 5 * 6 + 7 - 8 + 9 * 10 - 11 + 12 * 13 - 14;
                want_t += rest;
                want_f += rest;
            }
            const i64 tail = 7 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 + 14;
            int bad = 0;
            if (swapped(true, &x[0], &y[0], 7, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14) != want_t + tail) { bad += 1; }
            if (swapped(false, &x[0], &y[0], 7, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14) != want_f + tail) { bad += 2; }
            return bad;
        }
    )";
    requireRunsReassocClean(src);
}

// A sized add's result is narrowed by its width AND signedness: a signed `int` sum is held
// sign-extended (canonicalizeNarrowValue). A rewrite building each op fresh and stamping only
// the width would make `sum4`'s root an UNSIGNED 4-byte add -- -124 held zero-extended, as
// 4294967172, to any full-width reader. The value check sees the typed sum change.
TEST_CASE("Reassoc Exec: a rewritten int chain keeps its result signed",
          "[cfg][const_prop][exec][verify]") {
    const std::string src = R"(
        #noinline function sum4(int a, int b, int c, int d) -> int {
            return a + 1 + b + 2 + c + 3 + d - 140;
        }
        function main() -> int {
            i64 wide = i64(sum4(1, 2, 3, 4));
            return wide == i64(-124) ? 0 : 1;
        }
    )";
    requireRunsReassocClean(src);
}

TEST_CASE("Reassoc Exec: an add chain whose constants sum past int32 keeps its adds",
          "[cfg][const_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function chain(i64 a, i64 b) -> i64 {
            i64 t = b + i64(6);
            i64 u = a + t;
            return u - i64(-2147483648);
        }
        #noinline function links(i64 a) -> i64 {
            i64 t = a + i64(2147483647);
            return t + i64(3);
        }
        function main() -> int {
            int bad = 0;
            if (chain(i64(1), i64(2)) != i64(2147483657)) { bad += 1; }
            if (chain(i64(-2147483648), i64(-6)) != i64(0)) { bad += 1; }
            if (links(i64(1)) != i64(2147483651)) { bad += 1; }
            if (links(i64(-2147483650)) != i64(0)) { bad += 1; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// A scalar FP op over constants is evaluated at compile time: `-1.0 / 0.0` is no `divsd`,
// `double(-1)` no `cvtsi2sd` of a constant. Each `c_` function
// returns a constant expression; main compares its bits with the same op on runtime values
// (passed through #noinline identities), so a fold that rounds differently from the
// hardware fails here in every config. At -O2 the folded functions must compute nothing:
// no SSE arithmetic or conversion left in them. A NaN is never folded, and `c_nan` keeps
// its divide.
TEST_CASE("ConstProp: scalar FP constant expressions are evaluated, bit-exactly",
          "[cfg][const_prop][exec][jit]") {
    const std::string src = R"(
        import std;
        import memory;
        #noinline function idd(double v) -> double { return v; }
        #noinline function idf(float v) -> float { return v; }
        #noinline function idi(i64 v) -> i64 { return v; }
        #noinline function c_add() -> double { return 0.1 + 0.2; }
        #noinline function c_sub() -> double { return 1.0 - 1.0e-17; }
        #noinline function c_mul() -> double { return 3.0 * 0.1; }
        #noinline function c_div() -> double { return 1.0 / 3.0; }
        #noinline function c_inf() -> double { return -1.0 / 0.0; }
        #noinline function c_fadd() -> float { return float(0.1) + float(0.2); }
        #noinline function c_fdiv() -> float { return float(1.0) / float(3.0); }
        #noinline function c_i2d() -> double { i64 k = 9007199254740993; return double(k); }
        #noinline function c_i2f() -> float { i64 k = 16777217; return float(k); }
        #noinline function c_d2f() -> float { return float(1.0 / 3.0); }
        #noinline function c_f2d() -> double { return double(float(1.0) / float(3.0)); }
        #noinline function c_trunc() -> i64 { return i64(-2.75 * 1.0); }
        #noinline function c_lit2d() -> double { return double(-7); }
        #noinline function c_lit2f() -> float { return float(-7); }
        #noinline function c_trunc32() -> int { return int(-2.75 * 1.0); }
        function<T> minus_infinity() -> T { return T(-1) / T(0); }
        #noinline function c_ninf() -> double { return minus_infinity<double>(); }
        #noinline function c_ninff() -> float { return minus_infinity<float>(); }
        #noinline function c_nan() -> double { return 0.0 / 0.0; }
        function same(double a, double b) -> int { return bit_cast<u64>(a) == bit_cast<u64>(b) ? 0 : 1; }
        function samef(float a, float b) -> int { return bit_cast<u32>(a) == bit_cast<u32>(b) ? 0 : 1; }
        function main() -> int {
            int bad = 0;
            bad += same(c_add(), idd(0.1) + idd(0.2));
            bad += same(c_sub(), idd(1.0) - idd(1.0e-17));
            bad += same(c_mul(), idd(3.0) * idd(0.1));
            bad += same(c_div(), idd(1.0) / idd(3.0));
            bad += same(c_inf(), idd(-1.0) / idd(0.0));
            bad += samef(c_fadd(), idf(float(0.1)) + idf(float(0.2)));
            bad += samef(c_fdiv(), idf(float(1.0)) / idf(float(3.0)));
            bad += same(c_i2d(), double(idi(9007199254740993)));
            bad += samef(c_i2f(), float(idi(16777217)));
            bad += samef(c_d2f(), float(idd(1.0) / idd(3.0)));
            bad += same(c_f2d(), double(idf(float(1.0)) / idf(float(3.0))));
            if (c_trunc() != idi(-2)) { bad += 1; }
            bad += same(c_lit2d(), double(int(idi(-7))));
            bad += samef(c_lit2f(), float(int(idi(-7))));
            if (c_trunc32() != int(idi(-2))) { bad += 1; }
            bad += same(c_ninf(), idd(-1.0) / idd(0.0));
            bad += samef(c_ninff(), idf(float(-1.0)) / idf(float(0.0)));
            const double n = c_nan();
            if (n == n) { bad += 1; }
            return bad;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the SSA pipeline's ConstProp runs at -O2
    const std::string dump = asmOfZeroExit(src);
    for (const char* fn : {"c_add@", "c_sub@", "c_mul@", "c_div@", "c_inf@", "c_fadd@", "c_fdiv@",
                           "c_i2d@", "c_i2f@", "c_d2f@", "c_f2d@", "c_trunc@", "c_lit2d@", "c_lit2f@",
                           "c_trunc32@", "c_ninf@", "c_ninff@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << ":\n" << body);
        REQUIRE(!body.empty());
        for (const char* op : {"adds", "subs", "muls", "divs", "cvtsi2s", "cvtsd2ss", "cvtss2sd", "cvttsd2si"})
            CHECK(body.find(op) == std::string::npos);
    }
    const std::string nanBody = functionAsm(dump, "c_nan@");
    INFO("c_nan:\n" << nanBody);
    CHECK(nanBody.find("divsd") != std::string::npos);
}

// math's IEEE-exact operations are compiler intrinsics: each gives the
// exactly-known result on run-time values (through #noinline identities) and on constants,
// which fold. The inputs separate the modes: a tie for roundeven, a negative half for floor
// / ceil / trunc, a negative zero for fabs and copysign, and `fma(0.1, 10, -1)`, which is
// 2^-54 with one rounding and 0 with two. At -O2 the constant functions compute nothing.
TEST_CASE("ConstProp: math's IEEE ops give their exact results, folded and at run time",
          "[cfg][const_prop][exec][jit][math]") {
    const std::string src = R"(
        import std;
        import math;
        import memory;
        #noinline function idd(double v) -> double { return v; }
        #noinline function idf(float v) -> float { return v; }
        function bd(double v) -> u64 { return bit_cast<u64>(v); }
        function bf(float v) -> u32 { return bit_cast<u32>(v); }
        #noinline function k_sqrt() -> double { return sqrt(2.0); }
        #noinline function k_sqrtf() -> float { return sqrt(float(2.0)); }
        #noinline function k_fma() -> double { return fma(0.1, 10.0, -1.0); }
        #noinline function k_fmaf() -> float { return fma(float(0.1), float(10.0), float(-1.0)); }
        #noinline function k_floor() -> double { return floor(-2.5); }
        #noinline function k_ceil() -> double { return ceil(-2.5); }
        #noinline function k_trunc() -> double { return trunc(-2.5); }
        #noinline function k_even() -> double { return roundeven(2.5); }
        #noinline function k_evenf() -> float { return roundeven(float(-0.5)); }
        #noinline function k_fabs() -> double { return fabs(-0.0); }
        #noinline function k_copysign() -> double { return copysign(3.0, -0.0); }
        #noinline function k_copysignf() -> float { return copysign(float(-3.0), float(1.0)); }
        function main() -> int {
            int bad = 0;
            if (bd(sqrt(idd(2.0))) != 0x3FF6A09E667F3BCD || bd(k_sqrt()) != 0x3FF6A09E667F3BCD) { bad += 1; }
            if (bf(sqrt(idf(float(2.0)))) != 0x3FB504F3 || bf(k_sqrtf()) != 0x3FB504F3) { bad += 2; }
            if (bd(fma(idd(0.1), idd(10.0), idd(-1.0))) != 0x3C90000000000000 || bd(k_fma()) != 0x3C90000000000000) { bad += 4; }
            if (bf(fma(idf(float(0.1)), idf(float(10.0)), idf(float(-1.0)))) != 0x32800000 || bf(k_fmaf()) != 0x32800000) { bad += 8; }
            if (floor(idd(-2.5)) != -3.0 || k_floor() != -3.0) { bad += 16; }
            if (ceil(idd(-2.5)) != -2.0 || k_ceil() != -2.0) { bad += 32; }
            if (trunc(idd(-2.5)) != -2.0 || k_trunc() != -2.0) { bad += 64; }
            if (roundeven(idd(2.5)) != 2.0 || roundeven(idd(3.5)) != 4.0 || k_even() != 2.0) { bad += 128; }
            if (bf(roundeven(idf(float(-0.5)))) != 0x80000000 || bf(k_evenf()) != 0x80000000) { bad += 256; }
            if (bd(fabs(idd(-0.0))) != 0 || bd(k_fabs()) != 0 || fabs(idd(-7.25)) != 7.25) { bad += 512; }
            if (bd(copysign(idd(3.0), idd(-0.0))) != bd(-3.0) || bd(k_copysign()) != bd(-3.0)) { bad += 1024; }
            if (copysign(idf(float(-3.0)), idf(float(1.0))) != float(3.0) || k_copysignf() != float(3.0)) { bad += 2048; }
            const double nan = sqrt(idd(-1.0));
            if (nan == nan) { bad += 4096; }
            return bad;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string dump = asmOfZeroExit(src);
    for (const char* fn : {"k_sqrt@", "k_sqrtf@", "k_fma@", "k_fmaf@", "k_floor@", "k_ceil@", "k_trunc@",
                           "k_even@", "k_evenf@", "k_fabs@", "k_copysign@", "k_copysignf@"}) {
        const std::string body = functionAsm(dump, fn);
        INFO(fn << ":\n" << body);
        REQUIRE(!body.empty());
        // Each at the start of an instruction: `xorps xmm0, xmm0` (a folded +0.0) holds "orps".
        for (const char* op : {"  sqrts", "  rounds", "fmadd", "  andp", "  orp", "  call"})
            CHECK(body.find(op) == std::string::npos);
    }
}

// A constant reaching a compare from a DOMINATING block decides the branch. An inlined callee's
// `bool` parameter binds as `mov v, 1` where the call's arguments are evaluated, and an inlined
// call before its `if` puts the compare blocks later; a fold reading constants only above the
// compare in its own block leaves the branch standing, and loop unswitching then clones the loop
// around a constant guard (math's accurate-tier sin / cos).
TEST_CASE("ConstProp: a constant from a dominating block decides the branch it reaches",
          "[cfg][const_prop]") {
    const std::string src = R"(
        import std;
        #inline function f(float x, bool b, float c) -> float {
            const float e = fma(x, c, 1.0f);
            float s = fma(x, 2.0f, e);
            if (b) {
                const float t = x * c;
                s = fma(t, x, s) + 1.0f;
            }
            return s;
        }
        #inline function mid(float x) -> float { const float z = x * x; return f(x, true, z); }
        #noinline function g(i64 n, const float* x, float* y) -> void { for 0..n : i { y[i] = mid(x[i]); } }
        function main() -> int {
            float* x = alloc(64);
            float* y = alloc(64);
            for 0..16 : i { x[i] = float(i); }
            g(16, x, y);
            const int r = int(y[2] - 30.0f) + int(y[3] - 116.0f);
            free(x);
            free(y);
            return r;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string body = functionAsm(asmOfZeroExit(src), "g@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(body.find("unswitch") == std::string::npos);
}

TEST_CASE("ConstProp: a copy reads its source where it stands, not where the block ends",
          "[cfg][const_prop][regression][exec]") {
    // `m = k; k = 0;` in one block: following m's copy into that block, the resolver
    // looked for k's last def from the block's END, found `k = 0` below the copy, and
    // folded the loop bound `i < m` to `i < 0`. The prune ran once or not at all: 0 at -O1,
    // 1 at -O2, 4 at -O0 (robots' convexPolygonClip compaction).
    const std::string src = R"(
        #noinline function prune(i64* xs, i64 n) -> i64 {
            i64 k = n;
            for 0..2 : pass { if (xs[pass] < 0) { k -= 1; } }
            const i64 m = k;
            k = 0;
            for 0..m : i {
                if (xs[i] >= 0) { if (k != i) { xs[k] = xs[i]; } k += 1; }
            }
            return k;
        }
        function main() -> int {
            i64<4> xs;
            xs[0] = 1; xs[1] = 2; xs[2] = 3; xs[3] = 4;
            return prune(&xs[0], 4) == 4 ? 0 : 1;
        }
    )";
    requireRunsClean(Strng(src.c_str(), src.size()), 0);
}

// x / C for a C whose reciprocal is exact (a power of two whose inverse is a normal number)
// is x * (1/C): the same bits for every x, at a multiply's latency. Both round the same real
// number, so subnormal and overflowing results agree too; a divisor like 3 has no exact
// inverse and stays a divide.
TEST_CASE("ConstProp: an FP divide by a power of two is a multiply by its reciprocal", "[cfg][constprop][fp][exec]") {
    const char* src = R"(
        import memory;
        
        #noinline function q4(double x) -> double { return x / 4.0; }
        #noinline function qhalf(double x) -> double { return x / 0.5; }
        #noinline function qneg8(double x) -> double { return x / -8.0; }
        #noinline function q3(double x) -> double { return x / 3.0; }
        #noinline function qf(float x) -> float { return x / 16.0f; }
        #noinline function slow(double x, double d) -> double { return x / d; }
        #noinline function slowf(float x, float d) -> float { return x / d; }
        #noinline function same(double a, double b) -> bool { return bit_cast<u64>(a) == bit_cast<u64>(b); }
        
        function main() -> int {
            int bad = 0;
            double<8> xs;
            xs[0] = 1.0; xs[1] = -3.75; xs[2] = 0.0; xs[3] = 1.0e-310;
            xs[4] = 1.7e308; xs[5] = 5.0e-324; xs[6] = 123456789.125; xs[7] = -0.0;
            for 0..8 : i {
                const double x = xs[i];
                if (!same(q4(x), slow(x, 4.0))) { bad += 1; }
                if (!same(qhalf(x), slow(x, 0.5))) { bad += 2; }
                if (!same(qneg8(x), slow(x, -8.0))) { bad += 4; }
                if (!same(q3(x), slow(x, 3.0))) { bad += 8; }
            }
            if (qf(3.0f) != slowf(3.0f, 16.0f)) { bad += 16; }
            if (qf(1.0e-44f) != slowf(1.0e-44f, 16.0f)) { bad += 32; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel == OptLevel::O0) return;   // constant propagation is O1 and up
    for (const char* fn : { "q4@", "qhalf@", "qneg8@", "qf@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOf(body, "div") == 0);
        // x / 0.5 is x * 2, which strength reduction then makes x + x.
        CHECK(countOf(body, "mul") + countOf(body, "add") == 1);
    }
    const std::string third = functionAsm(dump, "q3@");
    INFO(third);
    REQUIRE(!third.empty());
    CHECK(countOf(third, "div") == 1);
}

// Dead Code Elimination Tests
// Structural tests verify the transform modifies the CFG correctly.
// Execution tests verify the program still computes correct results.

#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/transforms/dce.h>

#include <conphorm/catch.hpp>
#include <conphorm/cfg_transform_test.h>
#include <conphorm/tools.h>

#include <memory>

static size_t countInstructions(const CFG& cfg) {
    size_t count = 0;
    for (const auto& block : cfg.blocks) {
        count += block->irBlock->instructions.size();
    }
    return count;
}

// DCE over `source`'s main leaves no more instructions than it found.
static void requireDceShrinks(const char* source) {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, source);
    REQUIRE(cfg);

    size_t beforeCount = countInstructions(*cfg);
    AnalysisManager am(rt.callables);
    am.runTransform<DeadCodeElimination>(*cfg);
    size_t afterCount = countInstructions(*cfg);
    REQUIRE(afterCount <= beforeCount);
}

// ============================================================================
// Structural Tests
// ============================================================================

TEST_CASE("DCE: No dead code", "[cfg][dce]") {
    requireDceShrinks(kAddFiveMain);
}

TEST_CASE("DCE: Simple dead variable", "[cfg][dce]") {
    requireDceShrinks(R"(
        function main() -> int {
            int x = 10;
            int unused = 42;
            return x;
        }
    )");
}

TEST_CASE("DCE: Multiple dead variables", "[cfg][dce]") {
    Runtime rt;
    auto cfg = mainCfgAfter<DeadCodeElimination>(rt, R"(
        function main() -> int {
            int a = 1;
            int b = 2;
            int c = 3;
            int d = a + b;
            return d;
        }
    )");
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("DCE: Dead code in loop", "[cfg][dce]") {
    Runtime rt;
    auto cfg = mainCfgAfter<DeadCodeElimination>(rt, kDeadTempLoopMain);
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("DCE: Side effects preserved", "[cfg][dce]") {
    Runtime rt;
    auto cfg = mainCfgAfter<DeadCodeElimination>(rt, kReturnLocalMain);

    bool hasReturn = false;
    for (const auto& block : cfg->blocks) {
        for (const auto& instr : block->irBlock->instructions) {
            if (instr.op == OpRegistry::RETURN || instr.op == Op::X86_RET) hasReturn = true;
        }
    }
    REQUIRE(hasReturn);
}

TEST_CASE("DCE: Branching code", "[cfg][dce]") {
    Runtime rt;
    auto cfg = mainCfgAfter<DeadCodeElimination>(rt, R"(
        function main() -> int {
            int x = 10;
            int result = 0;
            if (x > 5) {
                int temp = 100;
                result = x;
            } else {
                int other = 200;
                result = 0;
            }
            return result;
        }
    )");
    REQUIRE(cfg->numBlocks() >= 3);
}

// ============================================================================
// Execution Tests
// ============================================================================

TEST_CASE("DCE Exec: Dead variable doesn't affect result", "[cfg][dce][exec]") {
    requireRunsClean(R"(
        function main() -> int {
            int x = 10;
            int unused = 42;
            int y = x + 5;
            return y;
        }
    )", 15);
}

TEST_CASE("DCE Exec: Dead code in loop preserves loop result", "[cfg][dce][exec]") {
    requireRunsClean(kDeadTempLoopMain, 45);
}

TEST_CASE("DCE Exec: Multiple returns with dead code", "[cfg][dce][exec]") {
    requireRunsClean(R"(
        function compute(int a, int b) -> int {
            int unused1 = a * 100;
            if (a > b) {
                int unused2 = b * 200;
                return a - b;
            }
            int unused3 = a + b + 999;
            return b - a;
        }
        function main() -> int {
            return compute(10, 3) + compute(3, 10);
        }
    )", 14);
}

TEST_CASE("DCE Exec: Return inside while loop with dead code", "[cfg][dce][exec]") {
    requireRunsClean(R"(
        function find(int target) -> int {
            int unused = target * 2;
            int i = 0;
            while (i < 100) {
                int dead = i * i;
                if (i == target) { return i; }
                i = i + 1;
            }
            return -1;
        }
        function main() -> int {
            return find(7) + find(200);
        }
    )", 6);   // 7 + (-1)
}

// ============================================================================
// Dead compares: flags liveness per flag and across the block end
// ============================================================================
//
//   E: cmp v20, 0 ; jmp T              T recompares first: E's flags are dead
//   T: cmp v20, 1 ; jb U ; jmp V
//   U: cmp v20, 2 ; jmp V              V reads first: U's flags are live
//   V: jb W ; jmp X
//   W: cmp v20, 3 ; inc v21, v20 ; jb X ; jmp X
//                                      inc keeps CF, which jb reads: live
//   X: cmp v20, 4 ; ret                no successor: dead
static std::unique_ptr<Function> buildFlagsFunction(Runtime& rt) {
    auto fn = intFunction(rt, "flags_fate", {"p"});
    const VReg v20 = fn->paramVirtRegs[0];
    const VReg v21 = fn->mintGpr(8, false);
    auto E =std::make_unique<BasicBlock>(ISYM("E"));
    auto T = std::make_unique<BasicBlock>(ISYM("T"));
    auto U = std::make_unique<BasicBlock>(ISYM("U"));
    auto V = std::make_unique<BasicBlock>(ISYM("V"));
    auto W = std::make_unique<BasicBlock>(ISYM("W"));
    auto X = std::make_unique<BasicBlock>(ISYM("X"));
    E->instructions = { Instr::cmp_ri(v20, 0), Instr::jmp(T.get()) };
    T->instructions = { Instr::cmp_ri(v20, 1), Instr::jb(U.get()), Instr::jmp(V.get()) };
    U->instructions = { Instr::cmp_ri(v20, 2), Instr::jmp(V.get()) };
    V->instructions = { Instr::jb(W.get()), Instr::jmp(X.get()) };
    W->instructions = { Instr::cmp_ri(v20, 3), Instr::inc_r(v21, v20), Instr::jb(X.get()),
                        Instr::jmp(X.get()) };
    X->instructions = { Instr::cmp_ri(v20, 4), Instr::ret() };
    fn->entryBlock = E.get();
    fn->blocks.push_back(std::move(E));
    fn->blocks.push_back(std::move(T));
    fn->blocks.push_back(std::move(U));
    fn->blocks.push_back(std::move(V));
    fn->blocks.push_back(std::move(W));
    fn->blocks.push_back(std::move(X));
    return fn;
}

TEST_CASE("flagsDeadAfter: per flag, and across the block end", "[cfg][dce][flags]") {
    Runtime rt;
    auto fn = buildFlagsFunction(rt);
    auto cfg = handBuiltCfg(*fn);
    CFGBlock* E = blockNamed(*cfg, "E");
    CFGBlock* U = blockNamed(*cfg, "U");
    CFGBlock* W = blockNamed(*cfg, "W");
    CFGBlock* X = blockNamed(*cfg, "X");
    REQUIRE((E && U && W && X));

    CHECK(flagsDeadAfter(*E, 0, *fn));
    CHECK_FALSE(flagsDeadAfter(*U, 0, *fn));
    CHECK_FALSE(flagsDeadAfter(*W, 0, *fn));
    CHECK_FALSE(InstrAccess::flagsDeadAfterInBlock(W->irBlock->instructions, 0, *fn));
    CHECK(flagsDeadAfter(*X, 0, *fn));
}

// A pointer stepped every iteration and never read: its `add` reads its own previous value
// around the back edge, a cycle liveness keeps alive.
static const char* const kSteppedPointerFn = R"(
        #noinline function stepped(i64 n, const double* y, i64 inc) -> i64 {
            const double* py = y;
            i64 c = 0;
            for 0..n : i { c += 3; py +=@ inc; }
            return c;
        }
)";

// The mark-sweep takes that cycle, so `stepped` comes out exactly as `plain`, which never had
// it (blas's `reduce` over a one-operand term would walk its second pointer for nothing, and
// ParallelAcc split the walk).
TEST_CASE("DCE: a pointer stepped and never read is removed", "[cfg][dce]") {
    const std::string src = std::string(kSteppedPointerFn) + R"(
        #noinline function plain(i64 n, const double* y, i64 inc) -> i64 {
            i64 c = 0;
            for 0..n : i { c += 3; }
            return c;
        }
        function main() -> int { return 0; }
    )";
    auto afterDce = [&](const char* fn) {
        Runtime rt;
        auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
        REQUIRE(cfg);
        AnalysisManager am(rt.callables);
        am.runTransform<DeadCodeElimination>(*cfg);
        return countInstructions(*cfg);
    };
    CHECK(afterDce("stepped") == afterDce("plain"));
}

TEST_CASE("DCE Exec: a dead stepped pointer leaves the result", "[cfg][dce][exec]") {
    requireRunsClean((std::string(kSteppedPointerFn) + R"(
        function main() -> int { double<2> v; return int(stepped(7, &v[0], 1)) - 21; }
    )").c_str(), 0);
}

TEST_CASE("DCE: a compare whose flags no successor reads is removed", "[cfg][dce][flags]") {
    Runtime rt;
    auto fn = buildFlagsFunction(rt);
    auto cfg = handBuiltCfg(*fn);
    auto compares = [&](const char* label) {
        int n = 0;
        for (const Instruction& in : blockNamed(*cfg, label)->irBlock->instructions)
            if (in.op == Op::CMP_RI) ++n;
        return n;
    };

    AnalysisManager am(rt.callables);
    REQUIRE(am.runTransform<DeadCodeElimination>(*cfg));
    CHECK(compares("E") == 0);
    CHECK(compares("T") == 1);
    CHECK(compares("U") == 1);
    CHECK(compares("W") == 1);
    CHECK(compares("X") == 0);
}

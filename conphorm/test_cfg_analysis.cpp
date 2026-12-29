#include <transphorm/phorm_flags.h>   // kVerify
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/unreachable.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

// `source`'s main CFG (REQUIREd to build) with LoopAnalysis run.
static std::unique_ptr<CFG> loopsOf(Runtime& rt, const char* source) {
    auto cfg = buildCFGForMain(rt, source);
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    am.getResult<LoopAnalysis>(*cfg);
    return cfg;
}

// The unreachable-code diagnostics on `source`'s main (REQUIREd to build).
static size_t unreachableCount(const char* source) {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, source);
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    return am.getResult<UnreachableCodeAnalysis>(*cfg).size();
}

// A main doing nothing but returning a constant.
static const char* const kReturn42Main = R"(
        function main() -> int {
            return 42;
        }
    )";

// The post-order walk on a chain deeper than any thread stack. Recursing one frame per
// block of depth, it would overflow on a function of ~11,000 blocks (a generated chain of
// 1,000 statements); a chain also makes the expected order unambiguous: last block
// first, entry last. A diamond checks that a block shared by two paths is visited once,
// after both of its successors' subtrees, in successor order.
TEST_CASE("CFG: post-order walks a chain deeper than the stack", "[cfg]") {
    constexpr size_t n = 500000;
    CFG cfg{};
    for (size_t i = 0; i < n; ++i) cfg.blocks.push_back(std::make_unique<CFGBlock>(nullptr, i));
    for (size_t i = 0; i + 1 < n; ++i) {
        cfg.blocks[i]->successors.push_back(cfg.blocks[i + 1].get());
        cfg.blocks[i + 1]->predecessors.push_back(cfg.blocks[i].get());
    }
    cfg.entry = cfg.blocks[0].get();
    const std::vector<CFGBlock*> po = cfg.postOrder();
    REQUIRE(po.size() == n);
    bool ordered = true;
    for (size_t i = 0; i < n; ++i) ordered = ordered && po[i]->id == n - 1 - i;
    CHECK(ordered);

    // entry -> {a, b}, a -> join, b -> join: post-order join, a, b, entry.
    CFG d{};
    for (size_t i = 0; i < 4; ++i) d.blocks.push_back(std::make_unique<CFGBlock>(nullptr, i));
    CFGBlock* entry = d.blocks[0].get();
    CFGBlock* a = d.blocks[1].get();
    CFGBlock* b = d.blocks[2].get();
    CFGBlock* join = d.blocks[3].get();
    entry->successors = {a, b};
    a->successors = {join};
    b->successors = {join};
    d.entry = entry;
    const std::vector<CFGBlock*> dpo = d.postOrder();
    REQUIRE(dpo.size() == 4);
    CHECK(dpo[0] == join);
    CHECK(dpo[1] == a);
    CHECK(dpo[2] == b);
    CHECK(dpo[3] == entry);
}

// ============================================================================
// Analysis Manager Tests
// ============================================================================

TEST_CASE("CFG: Analysis caching", "[cfg][analysis]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kReturn42Main);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);

    REQUIRE_FALSE(am.isCached<ReachabilityAnalysis>());
    am.getResult<ReachabilityAnalysis>(*cfg);
    REQUIRE(am.isCached<ReachabilityAnalysis>());

    am.invalidate();
    REQUIRE_FALSE(am.isCached<ReachabilityAnalysis>());
}

// Two transforms that count their runs. The first never has anything to do; the second changes
// the function until `left` is used up.
struct IdleTestTransform : TransformBase {
    static inline int runs = 0;
    static std::vector<DependencyRunner> dependencies() { return {}; }
    const char* name() const override { return "IdleTest"; }
    bool run(CFG&, AnalysisManager&) override { ++runs; return false; }
};
struct BusyTestTransform : TransformBase {
    static inline int runs = 0;
    static inline int left = 0;
    static std::vector<DependencyRunner> dependencies() { return {}; }
    const char* name() const override { return "BusyTest"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }
    bool run(CFG&, AnalysisManager&) override {
        ++runs;
        if (left == 0) return false;
        --left;
        return true;
    }
};

// A small function and a manager for it, and whether a skipped step runs all the same.
struct SkippedStepFixture {
    Runtime rt;
    std::unique_ptr<CFG> cfg = buildCFGForMain(rt, kReturn42Main);
    AnalysisManager am{rt.callables};
    const bool verifying = kVerify.asBool();
    SkippedStepFixture() { REQUIRE(cfg); }
};

// A transform that left the function alone has nothing to do until something changes it, so the
// next call is skipped. Under PHORM_VERIFY it runs all the same, and a change is an error.
TEST_CASE_METHOD(SkippedStepFixture, "CFG: a transform that changed nothing is skipped until the function changes",
                 "[cfg][analysis]") {
    IdleTestTransform::runs = BusyTestTransform::runs = 0;
    BusyTestTransform::left = 1;

    CHECK_FALSE(am.runTransform<IdleTestTransform>(*cfg));
    CHECK_FALSE(am.runTransform<IdleTestTransform>(*cfg));
    CHECK(IdleTestTransform::runs == (verifying ? 2 : 1));

    // Another transform's change, however narrow, makes it due again; one that changed
    // something is itself due again.
    IdleTestTransform::runs = 0;
    CHECK(am.runTransform<BusyTestTransform>(*cfg));
    CHECK_FALSE(am.runTransform<IdleTestTransform>(*cfg));
    CHECK(IdleTestTransform::runs == 1);
    CHECK_FALSE(am.runTransform<BusyTestTransform>(*cfg));
    CHECK(BusyTestTransform::runs == 2);

    // So does each way of telling the manager about an edit made outside a transform.
    am.invalidate();
    CHECK_FALSE(am.runTransform<IdleTestTransform>(*cfg));
    am.invalidate(ChangeKind::Instrs);
    CHECK_FALSE(am.runTransform<IdleTestTransform>(*cfg));
    am.invalidate<ReachabilityAnalysis>();
    CHECK_FALSE(am.runTransform<IdleTestTransform>(*cfg));
    CHECK(IdleTestTransform::runs == 4);

    // A change with nothing edited since the transform left the function alone.
    if (verifying) {
        CHECK_FALSE(am.runTransform<BusyTestTransform>(*cfg));
        BusyTestTransform::left = 1;
        CHECK_THROWS_AS(am.runTransform<BusyTestTransform>(*cfg), std::logic_error);
    }
}

// runStep skips by the same rule, a step at a time: one that changed nothing waits for an edit,
// one that changed something is due again, and another step's call settles neither.
TEST_CASE_METHOD(SkippedStepFixture, "CFG: a step that changed nothing is skipped until the function changes",
                 "[cfg][analysis]") {
    const char* const idle = "IdleStep";
    const char* const busy = "BusyStep";
    int idleRuns = 0, busyRuns = 0, left = 1;
    auto runIdle = [&] { return am.runStep(idle, *cfg, [&] { ++idleRuns; return false; }); };
    auto runBusy = [&] { return am.runStep(busy, *cfg, [&] { ++busyRuns; return left-- > 0; }); };

    CHECK_FALSE(runIdle());
    CHECK_FALSE(runIdle());
    CHECK(idleRuns == (verifying ? 2 : 1));

    CHECK(runBusy());
    am.invalidate(ChangeKind::Instrs);
    CHECK_FALSE(runBusy());
    CHECK(busyRuns == 2);
    idleRuns = 0;
    CHECK_FALSE(runIdle());
    CHECK(idleRuns == 1);

    // A change with nothing edited since the step left the function alone.
    if (verifying) {
        left = 1;
        CHECK_THROWS_AS(runBusy(), std::logic_error);
    }
}

TEST_CASE("CFG: Analysis dependencies", "[cfg][analysis]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kCountToTenMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);

    REQUIRE_FALSE(am.isCached<ReachabilityAnalysis>());
    REQUIRE_FALSE(am.isCached<DominanceAnalysis>());

    // LoopAnalysis depends on DominanceAnalysis which depends on ReachabilityAnalysis
    am.getResult<LoopAnalysis>(*cfg);

    REQUIRE(am.isCached<ReachabilityAnalysis>());
    REQUIRE(am.isCached<DominanceAnalysis>());
    REQUIRE(am.isCached<LoopAnalysis>());
}

// ============================================================================
// Loop Analysis Tests
// ============================================================================

TEST_CASE("Loops: No loops in straight-line code", "[cfg][loops]") {
    Runtime rt;
    auto cfg = loopsOf(rt, kAddFiveMain);
    REQUIRE(cfg->loops.empty());
}

TEST_CASE("Loops: Simple while loop", "[cfg][loops]") {
    Runtime rt;
    auto cfg = loopsOf(rt, kCountToTenMain);
    REQUIRE(cfg->loops.size() == 1);
    REQUIRE(cfg->loops[0]->header != nullptr);
    REQUIRE(cfg->loops[0]->header->isLoopHeader);
    REQUIRE(cfg->loops[0]->blocks.size() >= 2);
    REQUIRE(cfg->loops[0]->exitBlocks.size() >= 1);
}

TEST_CASE("Loops: Loop with if inside", "[cfg][loops]") {
    Runtime rt;
    auto cfg = loopsOf(rt, R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 10) {
                if (i > 5) {
                    sum = sum + i;
                }
                i = i + 1;
            }
            return sum;
        }
    )");
    REQUIRE(cfg->loops.size() >= 1);
    // All if-blocks inside the while should be part of the loop
    REQUIRE(cfg->loops[0]->blocks.size() >= 3);
}

TEST_CASE("Loops: Block loop membership", "[cfg][loops]") {
    Runtime rt;
    auto cfg = loopsOf(rt, kCountToTenMain);
    REQUIRE(cfg->loops.size() == 1);

    // Entry block should not be in a loop
    REQUIRE_FALSE(LoopAnalysis::isInLoop(cfg->entry));

    // Loop header should be in a loop
    REQUIRE(LoopAnalysis::isInLoop(cfg->loops[0]->header));
    REQUIRE(LoopAnalysis::loopDepth(cfg->loops[0]->header) == 1);
}

// ============================================================================
// Unreachable Code Analysis Tests
// ============================================================================

TEST_CASE("UnreachableCode: Simple function has no unreachable code", "[cfg][unreachable]") {
    REQUIRE(unreachableCount(kReturn42Main) == 0);
}

TEST_CASE("UnreachableCode: If-else has no unreachable code", "[cfg][unreachable]") {
    REQUIRE(unreachableCount(R"(
        function main() -> int {
            int x = 10;
            if (x > 5) {
                return 1;
            } else {
                return 0;
            }
        }
    )") == 0);
}

TEST_CASE("UnreachableCode: Loop has no unreachable code", "[cfg][unreachable]") {
    REQUIRE(unreachableCount(kCountToTenMain) == 0);
}

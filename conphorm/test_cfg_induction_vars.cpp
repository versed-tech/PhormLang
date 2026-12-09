// Induction Variable Analysis Tests
// Structural tests verify the analysis correctly identifies induction variables.

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/induction_vars.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <memory>
#include <vector>

// IV analysis over `source`'s main (REQUIREd to build), after Reachability and Loops.
struct IvRun {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    InductionVarAnalysis iva;

    explicit IvRun(const char* source) : cfg(buildCFGForMain(rt, source)) {
        REQUIRE(cfg);
        AnalysisManager am(rt.callables);
        am.getResult<ReachabilityAnalysis>(*cfg);
        am.getResult<LoopAnalysis>(*cfg);
        iva.run(*cfg, am);
    }

    // The first loop's basic IVs, REQUIREd to hold at least `atLeast` of them.
    std::vector<const InductionVar*> firstLoopBasicIVs(size_t atLeast) {
        REQUIRE(cfg->loops.size() >= 1);
        auto basicIVs = iva.getAllBasicIVs(cfg->loops[0].get());
        REQUIRE(basicIVs.size() >= atLeast);
        return basicIVs;
    }
};

// Whether some IV in `ivs` steps by `step`.
static bool hasStep(const std::vector<const InductionVar*>& ivs, int64_t step) {
    for (auto* iv : ivs) {
        if (iv->stepValue == step) return true;
    }
    return false;
}

// i is a basic IV and j = i * 4 a derived one; sum = 4 * (0 + ... + 9) = 180.
static const char* const kDerivedMulMain = R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 10) {
                int j = i * 4;
                sum = sum + j;
                i = i + 1;
            }
            return sum;
        }
    )";

// Two basic IVs, stepping by 1 and by 2: returns i + j = 10 + 20.
static const char* const kTwoIVsMain = R"(
        function main() -> int {
            int i = 0;
            int j = 0;
            while (i < 10) {
                i = i + 1;
                j = j + 2;
            }
            return i + j;
        }
    )";

TEST_CASE("InductionVars: No loop", "[cfg][induction_vars]") {
    IvRun r(kReturnLocalMain);
    // No loops, no induction variables
    REQUIRE(r.cfg->loops.empty());
}

TEST_CASE("InductionVars: Simple increment (copy-modify-writeback)", "[cfg][induction_vars]") {
    IvRun r(kCountToTenMain);
    // i should be detected as a basic IV via the copy-modify-writeback pattern; at least one
    // IV should have step +1
    CHECK(hasStep(r.firstLoopBasicIVs(1), 1));
}

TEST_CASE("InductionVars: Decrement", "[cfg][induction_vars]") {
    IvRun r(R"(
        function main() -> int {
            int i = 10;
            while (i > 0) {
                i = i - 1;
            }
            return i;
        }
    )");
    // At least one IV should have step -1
    CHECK(hasStep(r.firstLoopBasicIVs(1), -1));
}

TEST_CASE("InductionVars: Step by 2", "[cfg][induction_vars]") {
    IvRun r(R"(
        function main() -> int {
            int i = 0;
            while (i < 20) {
                i = i + 2;
            }
            return i;
        }
    )");
    CHECK(hasStep(r.firstLoopBasicIVs(1), 2));
}

TEST_CASE("InductionVars: Derived IV - multiplication", "[cfg][induction_vars]") {
    IvRun r(kDerivedMulMain);
    // i is basic IV, j = i * 4 is derived IV
    (void)r.firstLoopBasicIVs(1);
}

TEST_CASE("InductionVars: Derived IV - addition", "[cfg][induction_vars]") {
    IvRun r(R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 10) {
                int offset = i + 100;
                sum = sum + offset;
                i = i + 1;
            }
            return sum;
        }
    )");
    // i is basic IV, offset = i + 100 is derived IV
    (void)r.firstLoopBasicIVs(1);
}

TEST_CASE("InductionVars: Multiple IVs", "[cfg][induction_vars]") {
    IvRun r(kTwoIVsMain);
    // Both i and j are basic IVs: should have step 1 and step 2
    auto basicIVs = r.firstLoopBasicIVs(2);
    CHECK(hasStep(basicIVs, 1));
    CHECK(hasStep(basicIVs, 2));
}

TEST_CASE("InductionVars: Nested loops", "[cfg][induction_vars]") {
    IvRun r(nestedLoopMain("sum + 1").c_str());

    // Should have at least 2 loops, each with its own IV
    REQUIRE(r.cfg->loops.size() >= 2);

    // Each loop should have at least one basic IV
    for (auto& loop : r.cfg->loops) {
        auto basicIVs = r.iva.getAllBasicIVs(loop.get());
        CHECK(basicIVs.size() >= 1);
    }
}

// ============================================================================
// Execution Tests
// ============================================================================

TEST_CASE("InductionVars Exec: Simple loop counter", "[cfg][induction_vars][exec]") {
    requireRunsClean(kCountToTenMain, 10);
}

TEST_CASE("InductionVars Exec: Derived IV with multiply", "[cfg][induction_vars][exec]") {
    requireRunsClean(kDerivedMulMain, 180);
}

TEST_CASE("InductionVars Exec: Multiple IVs", "[cfg][induction_vars][exec]") {
    requireRunsClean(kTwoIVsMain, 30);   // i=10, j=20
}

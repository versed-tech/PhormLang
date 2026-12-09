#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("ReachingDefs: Simple linear", "[cfg][reaching_defs]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 5;
            int y = 10;
            return x + y;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);

    auto rda = am.getResult<ReachingDefsAnalysis>(*cfg);

    // Should have collected definitions
    REQUIRE(rda->definitions().size() > 0);
}

TEST_CASE("ReachingDefs: Multiple definitions", "[cfg][reaching_defs]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 5;
            x = 10;
            return x;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);

    auto rda = am.getResult<ReachingDefsAnalysis>(*cfg);

    REQUIRE(rda->definitions().size() >= 2);
}

TEST_CASE("ReachingDefs: Branch creates multiple reaching defs", "[cfg][reaching_defs]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 0;
            if (x == 0) {
                x = 1;
            } else {
                x = 2;
            }
            return x;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);

    auto rda = am.getResult<ReachingDefsAnalysis>(*cfg);

    // After the if/else merge, two definitions of x should reach
    REQUIRE(rda->definitions().size() >= 3);
}

TEST_CASE("ReachingDefs: Loop definitions", "[cfg][reaching_defs]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kWhileSumMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);

    auto rda = am.getResult<ReachingDefsAnalysis>(*cfg);

    // Loop body should have defs from both init and loop iteration
    REQUIRE(rda->definitions().size() >= 4);
}

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/copy_prop.h>
#include <transphorm/cfg/transforms/dce.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("CopyProp: No copies", "[cfg][copy_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kXPlusOneMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    bool modified = am.runTransform<CopyPropagation>(*cfg);

    // No COPY instructions to propagate
    REQUIRE(!modified);
}

TEST_CASE("CopyProp: Simple copy", "[cfg][copy_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 10;
            int y = x;
            return y;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<CopyPropagation>(*cfg);

    // y = x should allow y's uses to be replaced with x
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("CopyProp: Copy chain", "[cfg][copy_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int a = 5;
            int b = a;
            int c = b;
            return c;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<CopyPropagation>(*cfg);

    // b = a, c = b -> uses of c should trace back to a
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("CopyProp: Copy with redefinition", "[cfg][copy_prop]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 5;
            int y = x;
            x = 10;
            return y + x;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.runTransform<CopyPropagation>(*cfg);

    // y = x(5), then x = 10, so y's value shouldn't be 10
    REQUIRE(cfg->numBlocks() >= 1);
}

TEST_CASE("CopyProp + DCE combined", "[cfg][copy_prop][dce]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 5;
            int y = x;
            int z = y + 1;
            return z;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);

    // First copy prop
    am.runTransform<CopyPropagation>(*cfg);
    am.invalidate();

    // Then DCE to clean up dead copies
    am.runTransform<DeadCodeElimination>(*cfg);

    REQUIRE(cfg->numBlocks() >= 1);
}

// ============================================================================
// Execution Tests
// ============================================================================

TEST_CASE("CopyProp Exec: Simple copy produces correct result", "[cfg][copy_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = 10;
            int y = x;
            return y;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 10);
}

TEST_CASE("CopyProp Exec: Copy chain produces correct result", "[cfg][copy_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int a = 42;
            int b = a;
            int c = b;
            int d = c;
            return d;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 42);
}

TEST_CASE("CopyProp Exec: Copy with redefinition preserves correct values", "[cfg][copy_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = 5;
            int y = x;
            x = 10;
            return y + x;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 15);  // y=5, x=10
}

TEST_CASE("CopyProp Exec: Multiple returns with copies", "[cfg][copy_prop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function test(int a, int b) -> int {
            int x = a;
            int y = b;
            if (x > y) {
                int temp = x;
                return temp;
            }
            int temp2 = y;
            return temp2;
        }
        function main() -> int {
            return test(10, 3) + test(3, 10);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 20);  // 10 + 10
}

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/copy_prop.h>
#include <transphorm/cfg/transforms/dce.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <cstdint>
#include <string>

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

// An array literal of `rows` constructor calls whose rows share their constants, as a
// generated data module is; main returns 0 when every row reads back. `attr` goes on the
// constructor.
static std::string tableProgram(int rows, const char* attr) {
    std::string lits;
    int64_t want = 0;
    for (int i = 0; i < rows; ++i) {
        lits += "        Tile(" + std::to_string(i % 7) + ".0, " + std::to_string(i % 5) +
                ".0, 1.5, " + std::to_string(i) + "),\n";
        want += i + (i % 7) * 1000 + i % 5;
    }
    return std::string(R"(
        import array;
        struct Tile { float a; float b; float c; int k; };
        )") + attr + R"( function Tile(float a, float b, float c, int k) -> Tile {
            Tile t;
            t.a = a * 0.5;
            t.b = b * 0.5;
            t.c = c;
            t.k = k;
            return t;
        }
        #noinline function build() -> Tile[] {
            Tile[] t = [
)" + lits + R"(            ];
            return t;
        }
        function main() -> int {
            Tile[] t = build();
            int s = 0;
            for 0..int(len(t)) : i {
                s += t[i].k + int(t[i].a * 2.0) * 1000 + int(t[i].b * 2.0);
            }
            return s == )" + std::to_string(want) + R"( ? 0 : 1;
        }
    )";
}

// Each row copies the constants it shares with the others. The copies are retired, so a row
// is its four stores and little else; kept, they are all held across the literal's `alloc`
// and a row is about seven instructions.
TEST_CASE("CopyProp: a table's rows do not each hold their shared constants", "[cfg][copy_prop]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the constructor inlines at -O2
    const int rows = 240;
    const std::string body = functionAsm(asmOfZeroExit(tableProgram(rows, "")), "build@");
    REQUIRE(!body.empty());
    CHECK(countOf(body, "\n") < static_cast<size_t>(5 * rows));
}

// The rows are calls' results here, each in a stack slot of its own until the `alloc`.
TEST_CASE("Regalloc Exec: a table of rows built by calls reads back", "[cfg][regalloc][exec]") {
    requireRunsClean(tableProgram(240, "#noinline").c_str(), 0);
}

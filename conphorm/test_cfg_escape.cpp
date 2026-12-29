#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/escape.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// Escape analysis over function `fn` of `source` (main when null), after Reachability;
// `check` reads the result. The analyses here assert only that it runs.
template <typename Check>
static void runEscape(const char* source, const char* fn, Check&& check) {
    Runtime rt;
    auto cfg = fn ? buildCFGForFunction(rt, source, fn) : buildCFGForMain(rt, source);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);

    EscapeAnalysis ea;
    auto info = ea.runAnalysis(*cfg, am);
    check(info);
}

static void runEscape(const char* source, const char* fn) {
    runEscape(source, fn, [](const EscapeInfo&) {});
}

// ============================================================================
// Escape Analysis Tests
// ============================================================================

TEST_CASE("Escape: Simple non-escaping variable", "[cfg][escape]") {
    runEscape(kAddFiveMain, nullptr);
}

TEST_CASE("Escape: Variable returned from function", "[cfg][escape]") {
    runEscape(R"(
        function main() -> int {
            int x = 42;
            return x;
        }
    )", nullptr);
}

TEST_CASE("Escape: Address taken", "[cfg][escape]") {
    runEscape(R"(
        function main() -> int {
            int x = 10;
            int* p = &x;
            return *p;
        }
    )", nullptr);
}

TEST_CASE("Escape: Passed to function call", "[cfg][escape]") {
    runEscape(R"(
        function helper(int x) -> int {
            return x * 2;
        }

        function main() -> int {
            int y = 5;
            return helper(y);
        }
    )", nullptr);
}

TEST_CASE("Escape: Loop variable", "[cfg][escape]") {
    runEscape(kWhileSumMain, nullptr);
}

TEST_CASE("Escape: Variable in branch", "[cfg][escape]") {
    runEscape(R"(
        function main() -> int {
            int x = 10;
            int y = 0;
            if (x > 5) {
                y = x + 10;
            } else {
                y = x - 5;
            }
            return y;
        }
    )", nullptr);
}

TEST_CASE("Escape: Pointer stored to array", "[cfg][escape]") {
    runEscape(R"(
        import array;
        function main() -> int {
            int x = 42;
            int[] arr = [1, 2, 3];
            arr[0] = x;
            return arr[0];
        }
    )", nullptr);
}

TEST_CASE("Escape: Query methods", "[cfg][escape]") {
    runEscape(R"(
        function main() -> int {
            int a = 1;
            int b = 2;
            int* p = &a;
            return *p + b;
        }
    )", nullptr, [](const EscapeInfo& info) {
        // Test escape queries work without crash
        for (const VarEscapeInfo& varInfo : info.varInfo.entries) {
            if (!varInfo) continue;
            const VReg varId = varInfo.virtReg;
            EscapeState state = info.getState(varId);
            bool escapes = info.escapes(varId);
            bool addrTaken = info.isAddressTaken(varId);
            const VarEscapeInfo* vinfo = info.getVarInfo(varId);
            bool mustStack = info.mustBeOnStack(varId);
            (void)state;
            (void)escapes;
            (void)addrTaken;
            (void)vinfo;
            (void)mustStack;
        }
    });
}

TEST_CASE("Escape: Complex control flow", "[cfg][escape]") {
    runEscape(R"(
        function main() -> int {
            int result = 0;
            int i = 0;
            while (i < 5) {
                int temp = i * 2;
                if (temp > 4) {
                    result = result + temp;
                }
                i = i + 1;
            }
            return result;
        }
    )", nullptr);
}

TEST_CASE("Escape: Multiple functions", "[cfg][escape]") {
    runEscape(R"(
        function square(int x) -> int {
            return x * x;
        }

        function main() -> int {
            int a = 3;
            int b = square(a);
            return a + b;
        }
    )", nullptr);
}

// ============================================================================
// Parameter Escape Tests (using main function's perspective)
// ============================================================================

TEST_CASE("Escape: Parameter read-only detection", "[cfg][escape][params]") {
    // Analysis runs successfully on function with struct param
    runEscape(R"(
        struct Point { int x; int y; };

        function readOnly(Point p) -> int {
            return p.x + p.y;
        }

        function main() -> int {
            Point pt = Point{10, 20};
            return readOnly(pt);
        }
    )", "readOnly");
}

TEST_CASE("Escape: Parameter modification detection", "[cfg][escape][params]") {
    runEscape(R"(
        struct Point { int x; int y; };

        function modify(Point p) -> int {
            p.x = 100;
            return p.x + p.y;
        }

        function main() -> int {
            Point pt = Point{10, 20};
            return modify(pt);
        }
    )", "modify");
}

TEST_CASE("Escape: Parameter passed to call detection", "[cfg][escape][params]") {
    runEscape(R"(
        struct Point { int x; int y; };

        function helper(Point p) -> int {
            return p.x;
        }

        function passToCall(Point p) -> int {
            return helper(p);
        }

        function main() -> int {
            Point pt = Point{10, 20};
            return passToCall(pt);
        }
    )", "passToCall");
}

TEST_CASE("Escape: Multiple parameters tracking", "[cfg][escape][params]") {
    runEscape(R"(
        struct Point { int x; int y; };

        function mixed(Point a, Point b) -> int {
            a.x = 50;
            return a.x + b.y;
        }

        function main() -> int {
            Point p1 = Point{10, 20};
            Point p2 = Point{30, 40};
            return mixed(p1, p2);
        }
    )", "mixed");
}

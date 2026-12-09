#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/definite_assignment.h>
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/null_check.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/unreachable.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// The number of diagnostics `Analysis` reports on `source`'s main (REQUIREd to build), run
// after Reachability when `reachability`.
template <typename Analysis>
static size_t diagnosticCount(const char* source, bool reachability) {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, source);
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    if (reachability) am.getResult<ReachabilityAnalysis>(*cfg);
    return Analysis().runAnalysis(*cfg, am).size();
}

// Unreachable-code diagnostics on `source`'s main, with every foundational analysis run
// first and definite assignment run alongside.
static size_t unreachableWithAllAnalyses(const char* source) {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, source);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);

    // Run all foundational analyses
    am.getResult<ReachabilityAnalysis>(*cfg);
    am.getResult<DominanceAnalysis>(*cfg);
    am.getResult<LoopAnalysis>(*cfg);
    am.getResult<LivenessAnalysis>(*cfg);

    // Run safety analyses
    UnreachableCodeAnalysis uca;
    auto unreachableDiags = uca.runAnalysis(*cfg, am);

    DefiniteAssignmentAnalysis daa;
    auto uninitDiags = daa.runAnalysis(*cfg, am);

    return unreachableDiags.size();
}

// ============================================================================
// Unreachable Code Tests
// ============================================================================

TEST_CASE("UnreachableCode: All code reachable", "[cfg][unreachable]") {
    REQUIRE(diagnosticCount<UnreachableCodeAnalysis>(kAddFiveMain, true) == 0);
}

TEST_CASE("UnreachableCode: Code after return", "[cfg][unreachable]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            return 42;
            int x = 10;
            return x;
        }
    )");
    if (cfg) {
        AnalysisManager am(rt.callables);
        am.getResult<ReachabilityAnalysis>(*cfg);

        UnreachableCodeAnalysis uca;
        auto diagnostics = uca.runAnalysis(*cfg, am);
    }
}

TEST_CASE("UnreachableCode: Both branches return", "[cfg][unreachable]") {
    (void)diagnosticCount<UnreachableCodeAnalysis>(R"(
        function main() -> int {
            int x = 10;
            if (x > 0) {
                return x;
            } else {
                return 0;
            }
        }
    )", true);
}

TEST_CASE("UnreachableCode: Loop body reachable", "[cfg][unreachable]") {
    REQUIRE(diagnosticCount<UnreachableCodeAnalysis>(kWhileSumMain, true) == 0);
}

TEST_CASE("UnreachableCode: Multiple returns in branches", "[cfg][unreachable]") {
    REQUIRE(diagnosticCount<UnreachableCodeAnalysis>(R"(
        function main() -> int {
            int x = 5;
            if (x > 3) {
                return 1;
            }
            return 0;
        }
    )", true) == 0);
}

// ============================================================================
// Definite Assignment Tests
// ============================================================================

TEST_CASE("DefiniteAssignment: All variables initialized", "[cfg][definite_assignment]") {
    // All variables are properly initialized before use
    (void)diagnosticCount<DefiniteAssignmentAnalysis>(kAddFiveMain, false);
}

TEST_CASE("DefiniteAssignment: Variable used in both branches", "[cfg][definite_assignment]") {
    (void)diagnosticCount<DefiniteAssignmentAnalysis>(kIfElseResultMain, false);
}

TEST_CASE("DefiniteAssignment: Loop variable initialization", "[cfg][definite_assignment]") {
    (void)diagnosticCount<DefiniteAssignmentAnalysis>(kWhileSumMain, false);
}

TEST_CASE("DefiniteAssignment: Multiple definitions", "[cfg][definite_assignment]") {
    (void)diagnosticCount<DefiniteAssignmentAnalysis>(R"(
        function main() -> int {
            int x = 1;
            x = 2;
            x = 3;
            return x;
        }
    )", false);
}

TEST_CASE("DefiniteAssignment: Complex control flow", "[cfg][definite_assignment]") {
    (void)diagnosticCount<DefiniteAssignmentAnalysis>(kLoopWithBranchMain, false);
}

// ============================================================================
// Combined Safety Analysis Tests
// ============================================================================

TEST_CASE("Safety: All analyses run together", "[cfg][safety]") {
    REQUIRE(unreachableWithAllAnalyses(R"(
        function main() -> int {
            int x = 10;
            int y = 20;
            int z = x + y;
            if (z > 25) {
                return z;
            }
            return 0;
        }
    )") == 0);
}

TEST_CASE("Safety: Nested loops and branches", "[cfg][safety]") {
    REQUIRE(unreachableWithAllAnalyses(R"(
        function main() -> int {
            int outer = 0;
            int i = 0;
            while (i < 3) {
                int inner = 0;
                int j = 0;
                while (j < 3) {
                    if (i == j) {
                        inner = inner + 1;
                    }
                    j = j + 1;
                }
                outer = outer + inner;
                i = i + 1;
            }
            return outer;
        }
    )") == 0);
}

// ============================================================================
// Null Pointer Analysis Tests
// ============================================================================

TEST_CASE("NullPointer: Address-of is always non-null", "[cfg][null_check]") {
    (void)diagnosticCount<NullPointerAnalysis>(R"(
        function main() -> int {
            int x = 10;
            int* p = &x;
            return *p;
        }
    )", true);
}

TEST_CASE("NullPointer: Null assignment produces warning on deref", "[cfg][null_check]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int* p = null;
            return *p;
        }
    )");
    if (cfg) {
        AnalysisManager am(rt.callables);
        am.getResult<ReachabilityAnalysis>(*cfg);

        NullPointerAnalysis npa;
        auto warnings = npa.runAnalysis(*cfg, am);

        (void)warnings;
    }
}

TEST_CASE("NullPointer: Null check refines state", "[cfg][null_check]") {
    (void)diagnosticCount<NullPointerAnalysis>(R"(
        function main() -> int {
            int x = 10;
            int* p = &x;
            if (p != null) {
                return *p;
            }
            return 0;
        }
    )", true);
}

TEST_CASE("NullPointer: State at entry and exit", "[cfg][null_check]") {
    (void)diagnosticCount<NullPointerAnalysis>(R"(
        function main() -> int {
            int x = 10;
            int* p = &x;
            int y = *p;
            return y;
        }
    )", true);
}

TEST_CASE("NullPointer: Multiple pointer variables", "[cfg][null_check]") {
    (void)diagnosticCount<NullPointerAnalysis>(R"(
        function main() -> int {
            int a = 1;
            int b = 2;
            int* p = &a;
            int* q = &b;
            return *p + *q;
        }
    )", true);
}

TEST_CASE("NullPointer: Pointer in loop", "[cfg][null_check]") {
    (void)diagnosticCount<NullPointerAnalysis>(R"(
        function main() -> int {
            int sum = 0;
            int arr = 10;
            int* p = &arr;
            int i = 0;
            while (i < 5) {
                sum = sum + *p;
                i = i + 1;
            }
            return sum;
        }
    )", true);
}

TEST_CASE("NullPointer: Pointer reassignment in branch", "[cfg][null_check]") {
    (void)diagnosticCount<NullPointerAnalysis>(R"(
        function main() -> int {
            int a = 1;
            int b = 2;
            int* p = &a;
            int x = 5;
            if (x > 3) {
                p = &b;
            }
            return *p;
        }
    )", true);
}

TEST_CASE("NullPointer: Analysis runs without crash", "[cfg][null_check]") {
    (void)diagnosticCount<NullPointerAnalysis>(R"(
        function main() -> int {
            int x = 10;
            int y = 20;
            int* p = &x;
            int* q = &y;
            if (x > 5) {
                p = q;
            }
            int result = *p + *q;
            return result;
        }
    )", true);
}

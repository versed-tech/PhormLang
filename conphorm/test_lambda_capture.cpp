// Type-checker: a lambda captures nothing. A lambda body that names a local of an enclosing
// scope is refused there, naming the variable and the remedy (a closure), rather than passing
// the checker and dying in IRGen with "unresolved variable".
//
// Compile-artifact cases only -- a program that is rejected cannot run.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

static bool refusesCapture(const TypeCheckResult& r, const char* name) {
    const std::string want = std::string("a lambda cannot capture '") + name + "'";
    return !r.success && r.errorMessage.find(want) != std::string::npos &&
           r.errorMessage.find("use a closure") != std::string::npos;
}

TEST_CASE("Lambda capture - a lambda naming an enclosing local is refused", "[lambda][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function apply(lambda(int) -> int f, int x) -> int { return f(x); }
        function main() -> int {
            int offset = 3;
            return apply(lambda(int v) -> int { return v + offset; }, 4);
        }
    )");
    REQUIRE(refusesCapture(result, "offset"));
}

TEST_CASE("Lambda capture - a closure's parameter is enclosing too", "[lambda][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function apply(lambda(int) -> int f, int x) -> int { return f(x); }
        function main() -> int {
            closure(int) -> int outer = closure(int k) -> int {
                return apply(lambda(int v) -> int { return v * k; }, 2);
            };
            return outer(5);
        }
    )");
    REQUIRE(refusesCapture(result, "k"));
}

// The negative control: its own parameters, its own locals and a global are not captures.
TEST_CASE("Lambda capture - parameters, the body's own locals and globals are accepted",
          "[lambda][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        int scale = 10;
        function apply(lambda(int) -> int f, int x) -> int { return f(x); }
        function main() -> int {
            int unused = 1;
            return apply(lambda(int v) -> int { int w = v + 1; return w * scale; }, 4) == 50 ? 0 : 1;
        }
    )");
    INFO(result.errorMessage);
    REQUIRE(result.success);
}

// A lambda-typed variable: `lambda(int, int) -> int f = lambda ...;` was parsed as a lambda
// literal statement ("Expected parameter name"), locally and at top level, where `closure`'s
// form worked. A statement that IS a lambda literal still parses, with no diagnostic left over
// from trying it as a type.
TEST_CASE("Lambda - a lambda-typed variable is declared like any other", "[lambda][parser]") {
    Runtime rt;
    auto result = rt.run(R"(
        lambda(int, int) -> int g_add = lambda(int a, int b) -> int { return a + b; };
        function main() -> int {
            lambda(int, int) -> int mul = lambda(int a, int b) -> int { return a * b; };
            lambda(int x) -> int { return x; };
            return mul(6, 7) + g_add(1, 2);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 45);
    CHECK(rt.diag.count() == 0);
}

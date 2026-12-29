// Variable declarations and their scopes, a file's globals included -- compile-artifact cases only.
//
// A name is declared once in a scope: a second declaration in the same scope is refused
// (the user's, 2026-11-09: there is no use for it, and it hides a slip, two copies of one
// declaration in one test). A nested scope may still declare a name an enclosing one has
// (shadowing), and sibling scopes each have their own.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("Scopes: a name declared twice in one scope is refused", "[scopes][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function main() -> int {
            int a = 1;
            int a = 2;
            return a;
        }
    )");
    REQUIRE(rt.diag.hasError("'a' is already declared in this scope"));
}

TEST_CASE("Scopes: twice in one scope is refused whatever the second one's type", "[scopes][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function main() -> int {
            int a = 1;
            double a = 2.0;
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasError("'a' is already declared in this scope"));
}

// A file's globals are one scope. Accepted, the last value reached every reader, those between
// the two declarations included.
TEST_CASE("Scopes: a global declared twice is refused", "[scopes][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        const double LOW = 0.7;
        function between() -> double { return LOW; }
        const double LOW = 0.3;
        function main() -> int { return between() > 0.5 ? 0 : 1; }
    )");
    REQUIRE(rt.diag.hasError("'LOW' is already declared in this scope (line 2)"));
}

TEST_CASE("Scopes: a global declared twice is refused in every form of declaration", "[scopes][typecheck]") {
    const auto refused = [](const char* source) {
        Runtime rt;
        typeCheckProgram(rt, source);
        return rt.diag.hasError("'g' is already declared in this scope");
    };
    REQUIRE(refused("int g = 1; double g = 2.0; function main() -> int { return 0; }"));
    REQUIRE(refused("int f = 1, g = 2, g = 3; function main() -> int { return 0; }"));
    REQUIRE(refused("const auto g = [1, 2]; const auto g = [3]; function main() -> int { return 0; }"));
    REQUIRE(refused("export const int g = 1; const int g = 2; function main() -> int { return 0; }"));
}

TEST_CASE("Scopes: a local may have a global's name", "[scopes][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        int g = 1;
        function other() -> int { int g = 2; return g; }
        function main() -> int { return g + other() - 3; }
    )");
    REQUIRE(!rt.diag.hasErrors());
}

// The negative controls: shadowing in a nested scope, the same name in sibling scopes, and
// one interpolation after another in a block (each expansion declares its own temporaries).
TEST_CASE("Scopes: a nested scope may shadow, sibling scopes each declare their own", "[scopes][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import string;
        function main() -> int {
            int a = 1;
            {
                int a = 2;
                if (a != 2) { return 1; }
            }
            for 0..3 : i { size_t b = i; }
            for 0..3 : i { size_t b = i * 2; }
            string s = `x{a}`;
            string t = `y{a}`;
            return a == 1 ? 0 : 1;
        }
    )");
    REQUIRE(!rt.diag.hasErrors());
}

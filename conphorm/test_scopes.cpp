// Local declarations and their scopes -- compile-artifact cases only.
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

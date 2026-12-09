// A built-in type name is reserved (reference ch. 2, the keyword table's Types column): no
// declaration may take one. Accepted, `int u8 = 300;` turned every later `u8 x = ...;` in its
// scope into an expression, and the declaration it was meant to be silently vanished.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

// The diagnostics of compiling `source`; the run's own error (a throw or no result) is expected.
static bool refusedWith(const char* source, const char* message) {
    Runtime rt;
    try {
        (void)rt.run(source, g_testOptLevel);
    } catch (const std::exception&) {
    }
    return rt.diag.hasError(message);
}

TEST_CASE("Reserved names: a built-in type name is refused as a declared name", "[parser][names]") {
    CHECK(refusedWith("function main() -> int { int u8 = 300; return 0; }",
                      "'u8' is a built-in type name, so a variable cannot take it"));
    CHECK(refusedWith("function f(int long) -> int { return 1; }\nfunction main() -> int { return f(1); }",
                      "'long' is a built-in type name, so a parameter cannot take it"));
    CHECK(refusedWith("struct S { bool short; }\nfunction main() -> int { return 0; }",
                      "'short' is a built-in type name, so a field cannot take it"));
    CHECK(refusedWith("function main() -> int { for 0..3 : int { } return 0; }",
                      "'int' is a built-in type name, so a loop variable cannot take it"));
    CHECK(refusedWith("function double() -> int { return 1; }\nfunction main() -> int { return 0; }",
                      "'double' is a built-in type name, so a function cannot take it"));
    CHECK(refusedWith("struct uint { int v; }\nfunction main() -> int { return 0; }",
                      "'uint' is a built-in type name, so a struct cannot take it"));
    CHECK(refusedWith("using char = int;\nfunction main() -> int { return 0; }",
                      "'char' is a built-in type name, so a type alias cannot take it"));
}

TEST_CASE("Reserved names: the same declarations with ordinary names compile", "[parser][names]") {
    auto result = Runtime().run(R"(
        struct S { bool overrun; }
        using small = u8;
        function f(int width) -> int { return width + 1; }
        function main() -> int {
            int count = 300;
            S s;
            small b = 5;
            int total = 0;
            for 0..3 : i { total += int(i); }
            return f(count) - 301 + total - 3 + (s.overrun ? 1 : 0) + int(b) - 5;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

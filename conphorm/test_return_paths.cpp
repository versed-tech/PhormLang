// Type-checker: a function with a return type must return on every path.
//
// Compile-artifact cases only -- a program that is rejected cannot run, so these cannot
// be self-tests. Each rejected case also names the diagnostic, so a failure for some
// other reason does not pass for this one.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

static bool missingReturn(const TypeCheckResult& r) {
    return !r.success &&
           r.errorMessage.find("can reach the end of its body without returning") != std::string::npos;
}

TEST_CASE("Return paths - if without else rejected", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int x) -> int {
            if (x > 0) { return 1; }
        }
        function main() -> int { return f(1); }
    )");
    REQUIRE(missingReturn(result));
}

TEST_CASE("Return paths - if/else both returning accepted", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int x) -> int {
            if (x > 0) { return 1; } else { return 2; }
        }
        function main() -> int { return f(1); }
    )");
    REQUIRE(result.success);
}

// An int switch with no default: a value no case takes goes past the switch.
TEST_CASE("Return paths - int switch without default rejected", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int x) -> int {
            switch (x) {
                case 1: return 10;
                case 2: return 20;
            }
        }
        function main() -> int { return f(1); }
    )");
    REQUIRE(missingReturn(result));
}

TEST_CASE("Return paths - int switch with default accepted", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int x) -> int {
            switch (x) {
                case 1: return 10;
                default: return 0;
            }
        }
        function main() -> int { return f(1); }
    )");
    REQUIRE(result.success);
}

TEST_CASE("Return paths - while(true) left only by return accepted", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int x) -> int {
            while (true) {
                if (x > 3) { return x; }
                x += 1;
            }
        }
        function g(int x) -> int {
            for (;;) {
                if (x > 3) { return x; }
                x += 1;
            }
        }
        function main() -> int { return f(0) + g(0); }
    )");
    REQUIRE(result.success);
}

TEST_CASE("Return paths - while(true) with break rejected", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int x) -> int {
            while (true) {
                if (x > 3) { break; }
                x += 1;
            }
        }
        function main() -> int { return f(0); }
    )");
    REQUIRE(missingReturn(result));
}

// A `break` inside a switch leaves the enclosing LOOP, so it is a way out of while(true).
TEST_CASE("Return paths - break in a switch leaves the loop", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int x) -> int {
            while (true) {
                switch (x) {
                    case 1: break;
                    default: return 2;
                }
            }
        }
        function main() -> int { return f(0); }
    )");
    REQUIRE(missingReturn(result));
}

TEST_CASE("Return paths - a call that cannot return ends a path", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import std;
        function f(int x) -> int {
            if (x > 0) { return 1; }
            panic(`negative: {x}`);
        }
        function main() -> int { return f(1); }
    )");
    REQUIRE(result.success);
}

// The interface carries CallableInfo::noReturn, but serving a body from a module image
// re-registers its callable; with flags read off the decoded Function, whose callable is not
// bound yet, every fact would read 0. A warm compile would then call the string's destructor
// after panic(string) and a cold one not -- one program, two codegens, by module-cache state.
// The second compile is served from the first's images.
TEST_CASE("Return paths - a function served from a module image still cannot return",
          "[return_paths][modules]") {
    const char* src = R"(
        import std;
        #noinline function check(int x) -> int {
            if (x == 7) {
                string m = "bad ";
                m += to_string(x);
                panic(m);
            }
            return x + 1;
        }
        function main() -> int { return check(3) - 4; }
    )";
    for (int compile = 0; compile < 2; ++compile) {
        INFO("compile " << compile);
        const std::string fn = functionAsm(codeDumpOf(src, "asm"), "check@");
        REQUIRE(!fn.empty());
        const size_t at = fn.find("name=panic");
        REQUIRE(at != std::string::npos);
        // From the call to the end of its block: nothing may run after it.
        size_t end = fn.find(":\n", at);
        if (end == std::string::npos) end = fn.size();
        const std::string after = fn.substr(fn.find('\n', at), end - fn.find('\n', at));
        INFO("after the call:\n" << after);
        CHECK(after.find("call ") == std::string::npos);
    }
}

TEST_CASE("Return paths - closure missing a return rejected", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function main() -> int {
            auto f = closure (int x) -> int { if (x > 0) { return 1; } };
            return 0;
        }
    )");
    REQUIRE(missingReturn(result));
}

// An `auto` initializer checked twice (once to deduce the type, once against it) would
// report every diagnostic inside it twice.
TEST_CASE("Return paths - auto initializer diagnostic reported once", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function main() -> int {
            auto f = closure (int x) -> int { if (x > 0) { return 1; } };
            return 0;
        }
    )");
    const std::string needle = "can reach the end of its body";
    const size_t first = result.errorMessage.find(needle);
    REQUIRE(first != std::string::npos);
    REQUIRE(result.errorMessage.find(needle, first + 1) == std::string::npos);
}

TEST_CASE("Return paths - void function needs no return", "[return_paths][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        function f(int* x) -> void {
            if (*x > 0) { *x = 1; }
        }
        function main() -> int { int v = 0; f(&v); return v; }
    )");
    REQUIRE(result.success);
}

// A function that calls itself on every path before it can return never returns: an error,
// not a stack overflow at run time (gcc / clang -Winfinite-recursion). The sharp shape is a
// CONVERSION routing a call back to its caller: `print(const string s)` calling
// `print(data(&s))`, whose `const char*` misses the `char*` intrinsic and converts back into
// a string.
static bool infiniteRecursion(const TypeCheckResult& r) {
    return !r.success &&
           r.errorMessage.find("unconditional infinite recursion") != std::string::npos;
}

TEST_CASE("Return paths - unconditional self-recursion rejected", "[return_paths][typechecker]") {
    const char* bodies[] = {
        "function f(int x) -> int { return f(x); }",
        "function f(int x) -> int { int y = f(x - 1); return y; }",
        "function f(int x) -> int { int y = x + 1; return f(y) + 1; }",
        "function f(int x) -> void { f(x); }",
        "function f(int x) -> int { if (x > 0) { return f(x); } else { return f(-x); } }",
        "function f(int x) -> int { return g(f(x)); } function g(int v) -> int { return v; }",
        // reached through a conversion: the string overload is the one `f("x")` resolves to
        "import std; function f(const string s) -> int { return f(\"x\"); }",
    };
    for (const char* body : bodies) {
        Runtime rt;
        auto result = rt.tryTypeCheck(Strng(body) + " function main() -> int { return 0; }");
        INFO(body);
        REQUIRE(infiniteRecursion(result));
    }
}

TEST_CASE("Return paths - guarded recursion accepted", "[return_paths][typechecker]") {
    requireTypeChecks({
        "function f(int x) -> int { if (x <= 0) { return 0; } return f(x - 1); }",
        "function f(int x) -> int { if (x > 0) { return f(x - 1); } return 0; }",
        "function f(int x) -> bool { return x > 0 && f(x - 1); }",
        "function f(int x) -> int { while (x > 0) { return f(x - 1); } return 0; }",
        // a different overload is not the same function
        "function f(int x) -> int { return x; } function f(double x) -> int { return f(1); }",
    }, "", false);
}

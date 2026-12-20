// Auto-& Parameter Coercion Tests -- compile-error cases only.
//
// The runtime behavior of auto-ref (auto-& insertion when a fn expects T* but
// the caller passes an lvalue T: basic/multiple/mixed calls, value-vs-pointer
// overload preference, generics, no spurious ref on numeric pointer ops, member
// access as lvalue, struct-with-array field) is in
// scripts/selftests/autoref_selftest.phorm.
//
// What stays here can't be expressed by a running program: auto-ref must be
// REJECTED for a non-lvalue -- passing a call temporary or a struct literal to a
// T* param must FAIL TO COMPILE (there is no address to take) -- and for the
// operand of a built-in pointer operator, which is the pointer itself.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("Auto-ref - reject temporary expression", "[autoref]") {
    Runtime rt;

    auto result = rt.run(R"(
        struct Obj { int x; };
        function getObj() -> Obj { return Obj{5}; }
        function modify(Obj* o) -> void { o.x = 10; }
        function main() -> int {
            modify(getObj());
            return 0;
        }
    )", g_testOptLevel);

    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Auto-ref - reject literal", "[autoref]") {
    Runtime rt;

    // Struct literal is a temporary, not an lvalue
    auto result = rt.run(R"(
        struct Obj { int x; };
        function modify(Obj* o) -> void { o.x = 10; }
        function main() -> int {
            modify(Obj{5});
            return 0;
        }
    )", g_testOptLevel);

    REQUIRE_FALSE(result.has_value());
}

// A built-in pointer operator (`*`, `+@`, `++@`, `=@`, ...) works on the pointer value itself,
// so a value is no operand for it: auto-ref would make `*b` the identity `*(&b)` and `++@x`
// advance a temporary address. Those operators are registered when a pointer type is first
// looked up, so before the fix a value was refused or accepted depending on whether an earlier
// function had used a pointer to its type (robots' wbb_sense, 2026-12-18).
TEST_CASE("Auto-ref - a built-in pointer operator takes a pointer, never a value's address", "[autoref][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function first(double<4>* p) -> double { return (*p)[0]; }
        function deref(double<4> b) -> double { return (*b)[1]; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasError("Cannot dereference non-pointer"));
}

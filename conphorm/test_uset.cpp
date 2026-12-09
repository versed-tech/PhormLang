// uset<T> element-type-validation tests.
//
// These are the COMPILE-TIME element-constraint checks (non-hashable struct
// key, array element) -- a running program can't express "this must fail to
// type-check", so they stay here. The runtime behavior (add/contains/remove/
// len/empty/clear, iteration, set literals, string elements, cleanup) is in
// scripts/selftests/uset_selftest.phorm.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Element Type Validation Tests
// ============================================================================

TEST_CASE("HSet - Rejects struct element without hash/==", "[uset][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import uset;
        struct Point { int x; int y; };
        function main() -> int {
            uset<Point> s;
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point has no hash() or operator==
}

TEST_CASE("HSet - Accepts struct element with hash and ==", "[uset][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(Strng("\n        import uset;") + kHashedPointDecls +
                                  kPointEqualsDecl + R"(
        function main() -> int {
            uset<Point> s;
            Point p = Point{1, 2};
            add(s, p);
            return 0;
        }
    )");

    REQUIRE(result.success);
}

TEST_CASE("HSet - Rejects array as element type", "[uset][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import array;
        import uset;
        function main() -> int {
            uset<int[]> s;
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Arrays are not hashable
}

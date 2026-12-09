// oset<T> (ordered B-tree set) type-checking tests.
//
// These are the COMPILE-TIME element-constraint checks (element needs
// operator<; arrays/hmaps aren't ordered elements) -- a running program can't
// express "this must fail to type-check", so they stay here. The runtime
// behavior (add/contains/remove/len/empty/clear, in-order iteration, set
// literals, string elements, cleanup, lower/upper_bound) is in
// scripts/selftests/oset_selftest.phorm.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Type Checker Tests
// ============================================================================

TEST_CASE("Set - Type checker rejects wrong element type", "[set][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import oset;
        function main() -> int {
            oset<int> s;
            add(s, 3.14);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("Set - Type checker accepts correct element type", "[set][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import oset;
        function main() -> int {
            oset<int> s;
            add(s, 42);
            if (contains(s, 42)) {
                return 1;
            }
            return 0;
        }
    )");

    REQUIRE(result.success);
}

// ============================================================================
// Container Element Type Validation Tests (requires operator< and operator==:
// the ORDERED and EQUATABLE traits)
// ============================================================================

TEST_CASE("Set - Rejects struct element without operator<", "[set][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import oset;
        struct Point { int x; int y; };
        function main() -> int {
            oset<Point> s;
            Point p = Point{1, 2};
            add(s, p);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point has no operator<
}

TEST_CASE("Set - Rejects struct element with operator< but no operator==", "[set][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(Strng("\n        import oset;") + kOrderedPointDecls + R"(
        function main() -> int {
            oset<Point> s;
            add(s, Point{1, 2});
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point is ORDERED but not EQUATABLE
}

TEST_CASE("Set - Accepts struct element with operator< and operator==", "[set][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(Strng("\n        import oset;") + kOrderedPointDecls +
                                  kPointEqualsDecl + R"(
        function main() -> int {
            oset<Point> s;
            Point p1 = Point{1, 2};
            Point p2 = Point{3, 4};
            add(s, p1);
            add(s, p2);
            if (contains(s, p1)) {
                return 1;
            }
            return 0;
        }
    )");

    REQUIRE(result.success);
}

TEST_CASE("Set - Rejects array as element type", "[set][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import array;
        import oset;
        function main() -> int {
            oset<int[]> s;
            int[] arr = [1, 2];
            add(s, arr);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Arrays are not ordered
}

TEST_CASE("Set - Rejects hmap as element type", "[set][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import oset;
        import umap;
        function main() -> int {
            oset<umap<int, int>> s;
            umap<int, int> m = {1: 10};
            add(s, m);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Nested containers are not ordered
}

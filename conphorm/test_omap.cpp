// omap<K, V> (ordered B-tree map) type-checking tests.
//
// These are the COMPILE-TIME key/value-constraint checks (a key needs
// operator<; arrays/hmaps aren't ordered keys) -- a running program can't
// express "this must fail to type-check", so they stay here. The runtime
// behavior (literals, set/get/contains/remove/len/empty/clear, index syntax,
// in-order iteration, try_get, keys, lower/upper_bound, string keys) is in
// scripts/selftests/omap_selftest.phorm.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Type Checker Tests
// ============================================================================

TEST_CASE("Map - Type checker rejects wrong key type", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import omap;
        function main() -> int {
            omap<int, int> m = {1: 100};
            set(m, 3.14, 200);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("Map - Type checker rejects wrong value type", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import omap;
        function main() -> int {
            omap<int, int> m = {1: 100};
            set(m, 2, 3.14);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("Map - Type checker rejects wrong get key type", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import omap;
        function main() -> int {
            omap<int, int> m = {1: 100};
            return get(m, 3.14);
        }
    )");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("Map - Type checker accepts correct types", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import omap;
        function main() -> int {
            omap<int, int> m = {1: 100, 2: 200};
            set(m, 3, 300);
            return get(m, 1);
        }
    )");

    REQUIRE(result.success);
}

// ============================================================================
// Container Key Type Validation Tests (requires operator< and operator==: the
// ORDERED and EQUATABLE traits)
// ============================================================================

TEST_CASE("Map - Rejects struct key without operator<", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import omap;
        struct Point { int x; int y; };
        function main() -> int {
            Point p = Point{1, 2};
            omap<Point, int> m;
            set(m, p, 100);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point has no operator<
}

TEST_CASE("Map - Accepts plain enum key (ORDERED and EQUATABLE by registration)", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.run(R"(
        import omap;
        enum Color { Red, Green, Blue }
        function main() -> int {
            omap<Color, int> m;
            set(m, Color::Blue(), 3);
            set(m, Color::Red(), 1);
            return get(m, Color::Blue()) * 10 + get(m, Color::Red());
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 31);
}

TEST_CASE("Map - Rejects payload enum key", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import omap;
        enum Shape { Circle(int), Square(int) }
        function main() -> int {
            omap<Shape, int> m;
            set(m, Shape::Circle(1), 1);
            return 0;
        }
    )");
    REQUIRE_FALSE(result.success);
    // A payload enum has no built-in comparison, so it is neither ORDERED nor EQUATABLE
}

TEST_CASE("Map - Rejects struct key with operator< but no operator==", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(Strng("\n        import omap;") + kOrderedPointDecls + R"(
        function main() -> int {
            omap<Point, int> m;
            set(m, Point{1, 2}, 100);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point is ORDERED but not EQUATABLE
}

TEST_CASE("Map - Accepts struct key with operator< and operator==", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(Strng("\n        import omap;") + kOrderedPointDecls +
                                  kPointEqualsDecl + R"(
        function main() -> int {
            Point p1 = Point{1, 2};
            Point p2 = Point{3, 4};
            omap<Point, int> m;
            set(m, p1, 100);
            set(m, p2, 200);
            return get(m, p1);
        }
    )");

    REQUIRE(result.success);
}

TEST_CASE("Map - Rejects array as key type", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import array;
        import omap;
        function main() -> int {
            int[] arr = [1, 2];
            omap<int[], int> m;
            set(m, arr, 100);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Arrays are not ordered
}

TEST_CASE("Map - Rejects hmap as key type", "[omap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import omap;
        import umap;
        function main() -> int {
            umap<int, int> inner = {1: 10};
            omap<umap<int, int>, int> m;
            set(m, inner, 100);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Nested containers are not ordered
}

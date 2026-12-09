// umap<K, V> type-checking tests.
//
// These are the COMPILE-TIME key/value-constraint checks -- a running program
// can't express "this must fail to type-check", so they stay here. The runtime
// behavior (literals, set/get/contains/remove/len/empty/clear, index syntax,
// iteration, try_get, keys/values, capacity growth, Robin Hood pointer-V) is in
// scripts/selftests/umap_selftest.phorm.

#include <platphorm/jit_debug.h>

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Type Checker Tests
// ============================================================================

TEST_CASE("HMap - Type checker rejects wrong key type", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        function main() -> int {
            umap<int, int> m = {1: 100};
            set(m, 3.14, 200);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("HMap - Type checker rejects wrong value type", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        function main() -> int {
            umap<int, int> m = {1: 100};
            set(m, 2, 3.14);
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("HMap - Type checker rejects wrong get key type", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        function main() -> int {
            umap<int, int> m = {1: 100};
            return get(m, 3.14);
        }
    )");

    REQUIRE_FALSE(result.success);
}

TEST_CASE("HMap - Type checker accepts correct types", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        function main() -> int {
            umap<int, int> m = {1: 100, 2: 200};
            set(m, 3, 300);
            return get(m, 1);
        }
    )");

    REQUIRE(result.success);
}

TEST_CASE("HMap - Type inference from literal", "[umap][typechecker]") {
    Runtime rt;
    // `auto m = {...}` infers a buffer of Pairs, not a map (the container is
    // chosen by the expected type via the converting ctor) — so map ops like
    // set/get don't apply and an explicit umap/omap type is required.
    auto result = rt.tryTypeCheck(R"(
        import umap;
        function main() -> int {
            auto m = {1: 100, 2: 200};
            set(m, 3, 300);
            return get(m, 1);
        }
    )");
    REQUIRE_FALSE(result.success);

    // Explicit type works
    Runtime rt2;
    auto result2 = rt2.run(R"(
        import umap;
        function main() -> int {
            umap<int, int> m = {1: 100, 2: 200};
            set(m, 3, 300);
            return get(m, 1);
        }
    )", g_testOptLevel);
    REQUIRE(result2 == 100);
}

// ============================================================================
// Container Key Type Validation Tests
// ============================================================================

TEST_CASE("HMap - Rejects struct key without hash/==", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        struct Point { int x; int y; };
        function main() -> int {
            Point p = Point{1, 2};
            umap<Point, int> m = {p: 100};
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point has no hash() or operator==
}

TEST_CASE("HMap - Rejects struct key with only hash", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        struct Point { int x; int y; };
        function hash(Point p) -> size_t {
            return p.x * 31 + p.y;
        }
        function main() -> int {
            Point p = Point{1, 2};
            umap<Point, int> m = {p: 100};
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point has hash() but no operator==
}

TEST_CASE("HMap - Rejects struct key with only ==", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        struct Point { int x; int y; };
        operator == (Point a, Point b) -> bool {
            return a.x == b.x && a.y == b.y;
        }
        function main() -> int {
            Point p = Point{1, 2};
            umap<Point, int> m = {p: 100};
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Should fail because Point has operator== but no hash()
}

TEST_CASE("HMap - Accepts struct key with hash and ==", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(Strng("\n        import umap;") + kHashedPointDecls +
                                  kPointEqualsDecl + R"(
        function main() -> int {
            Point p = Point{1, 2};
            umap<Point, int> m = {p: 100};
            return get(m, p);
        }
    )");

    REQUIRE(result.success);
}

TEST_CASE("HMap - Rejects array as key type", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import array;
        import umap;
        function main() -> int {
            int[] arr = [1, 2];
            umap<int[], int> m = {arr: 100};
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Arrays are not hashable
}

TEST_CASE("HMap - Rejects hmap as key type", "[umap][typechecker]") {
    Runtime rt;
    auto result = rt.tryTypeCheck(R"(
        import umap;
        function main() -> int {
            umap<int, int> inner = {1: 10};
            umap<umap<int, int>, int> m = {inner: 100};
            return 0;
        }
    )");

    REQUIRE_FALSE(result.success);
    // Nested hmaps are not hashable
}

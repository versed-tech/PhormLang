#include <transphorm/cfg/bit_matrix.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/block_queue.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>

#include <cstddef>
#include <vector>

// ============================================================================
// BitVector Basic Operations
// ============================================================================

TEST_CASE("BitVector: Construction and sizing", "[cfg][bitvector]") {
    SECTION("Default construction") {
        BitVector bv;
        REQUIRE(bv.size() == 0);
        REQUIRE(bv.empty());
        REQUIRE(bv.none());
    }

    SECTION("Sized construction") {
        BitVector bv(100);
        REQUIRE(bv.size() == 100);
        REQUIRE_FALSE(bv.empty());
        REQUIRE(bv.none());  // All bits initially zero
    }

    SECTION("Resize") {
        BitVector bv(50);
        bv.set(10);
        bv.set(40);

        bv.resize(100);
        REQUIRE(bv.size() == 100);
        REQUIRE(bv.test(10));
        REQUIRE(bv.test(40));
        REQUIRE_FALSE(bv.test(60));

        bv.resize(30);
        REQUIRE(bv.size() == 30);
        REQUIRE(bv.test(10));
        REQUIRE_FALSE(bv.test(40));  // Truncated
    }
}

TEST_CASE("BitVector: Single bit operations", "[cfg][bitvector]") {
    BitVector bv(100);

    SECTION("Set and test") {
        REQUIRE_FALSE(bv.test(42));
        bv.set(42);
        REQUIRE(bv.test(42));
        REQUIRE(bv[42]);
    }

    SECTION("Clear") {
        bv.set(42);
        REQUIRE(bv.test(42));
        bv.clear(42);
        REQUIRE_FALSE(bv.test(42));
    }

    SECTION("Flip") {
        REQUIRE_FALSE(bv.test(42));
        bv.flip(42);
        REQUIRE(bv.test(42));
        bv.flip(42);
        REQUIRE_FALSE(bv.test(42));
    }

    SECTION("Boundary bits") {
        // Test bits at word boundaries
        bv.set(0);
        bv.set(63);
        bv.set(64);
        bv.set(99);

        REQUIRE(bv.test(0));
        REQUIRE(bv.test(63));
        REQUIRE(bv.test(64));
        REQUIRE(bv.test(99));
    }
}

TEST_CASE("BitVector: Bulk operations", "[cfg][bitvector]") {
    BitVector bv(100);

    SECTION("Set all") {
        bv.setAll();
        REQUIRE(bv.any());
        REQUIRE(bv.test(0));
        REQUIRE(bv.test(50));
        REQUIRE(bv.test(99));
        REQUIRE_FALSE(bv.none());
    }

    SECTION("Clear all") {
        bv.setAll();
        bv.clearAll();
        REQUIRE(bv.none());
        REQUIRE_FALSE(bv.any());
    }
}

TEST_CASE("BitVector: Set operations", "[cfg][bitvector]") {
    BitVector a(100);
    BitVector b(100);

    a.set(10);
    a.set(20);
    a.set(30);

    b.set(20);
    b.set(30);
    b.set(40);

    SECTION("Union (|=)") {
        BitVector result = a;
        result |= b;

        REQUIRE(result.test(10));
        REQUIRE(result.test(20));
        REQUIRE(result.test(30));
        REQUIRE(result.test(40));
        REQUIRE(result.count() == 4);
    }

    SECTION("Intersection (&=)") {
        BitVector result = a;
        result &= b;

        REQUIRE_FALSE(result.test(10));
        REQUIRE(result.test(20));
        REQUIRE(result.test(30));
        REQUIRE_FALSE(result.test(40));
        REQUIRE(result.count() == 2);
    }

    SECTION("Difference (-=)") {
        BitVector result = a;
        result -= b;

        REQUIRE(result.test(10));
        REQUIRE_FALSE(result.test(20));
        REQUIRE_FALSE(result.test(30));
        REQUIRE_FALSE(result.test(40));
        REQUIRE(result.count() == 1);
    }

    SECTION("XOR (^=)") {
        BitVector result = a;
        result ^= b;

        REQUIRE(result.test(10));
        REQUIRE_FALSE(result.test(20));
        REQUIRE_FALSE(result.test(30));
        REQUIRE(result.test(40));
        REQUIRE(result.count() == 2);
    }

    SECTION("Non-member operators") {
        BitVector unionResult = a | b;
        REQUIRE(unionResult.count() == 4);

        BitVector interResult = a & b;
        REQUIRE(interResult.count() == 2);

        BitVector diffResult = a - b;
        REQUIRE(diffResult.count() == 1);
    }
}

TEST_CASE("BitVector: Comparison", "[cfg][bitvector]") {
    BitVector a(100);
    BitVector b(100);

    SECTION("Empty vectors equal") {
        REQUIRE(a == b);
        REQUIRE_FALSE(a != b);
    }

    SECTION("Same bits set") {
        a.set(10);
        a.set(50);
        b.set(10);
        b.set(50);

        REQUIRE(a == b);
    }

    SECTION("Different bits set") {
        a.set(10);
        b.set(20);

        REQUIRE(a != b);
    }

    SECTION("Different sizes") {
        BitVector c(50);
        REQUIRE(a != c);
    }
}

TEST_CASE("BitVector: Count and find", "[cfg][bitvector]") {
    BitVector bv(100);

    SECTION("Count zero") {
        REQUIRE(bv.count() == 0);
    }

    SECTION("Count multiple") {
        bv.set(5);
        bv.set(10);
        bv.set(64);
        bv.set(99);
        REQUIRE(bv.count() == 4);
    }

    SECTION("Find first - empty") {
        REQUIRE(bv.findFirst() == -1);
    }

    SECTION("Find first - single") {
        bv.set(42);
        REQUIRE(bv.findFirst() == 42);
    }

    SECTION("Find first - multiple") {
        bv.set(42);
        bv.set(10);
        bv.set(99);
        REQUIRE(bv.findFirst() == 10);
    }
}

TEST_CASE("BitVector: Iterator", "[cfg][bitvector]") {
    BitVector bv(100);
    bv.set(5);
    bv.set(10);
    bv.set(64);
    bv.set(99);

    SECTION("Range-based for") {
        std::vector<size_t> bits;
        for (size_t bit : bv) {
            bits.push_back(bit);
        }

        REQUIRE(bits.size() == 4);
        REQUIRE(bits[0] == 5);
        REQUIRE(bits[1] == 10);
        REQUIRE(bits[2] == 64);
        REQUIRE(bits[3] == 99);
    }

    SECTION("Empty iterator") {
        BitVector empty(100);
        std::vector<size_t> bits;
        for (size_t bit : empty) {
            bits.push_back(bit);
        }
        REQUIRE(bits.empty());
    }
}

TEST_CASE("BitVector: Cross-word operations", "[cfg][bitvector]") {
    // Test with sizes that span multiple 64-bit words
    BitVector bv(200);

    SECTION("Set bits across words") {
        bv.set(0);
        bv.set(63);
        bv.set(64);
        bv.set(127);
        bv.set(128);
        bv.set(199);

        REQUIRE(bv.count() == 6);
        REQUIRE(bv.test(0));
        REQUIRE(bv.test(63));
        REQUIRE(bv.test(64));
        REQUIRE(bv.test(127));
        REQUIRE(bv.test(128));
        REQUIRE(bv.test(199));
    }

    SECTION("Set operations across words") {
        BitVector a(200);
        BitVector b(200);

        a.set(63);
        a.set(64);
        a.set(128);

        b.set(64);
        b.set(128);
        b.set(192);

        BitVector result = a & b;
        REQUIRE(result.count() == 2);
        REQUIRE(result.test(64));
        REQUIRE(result.test(128));
    }
}

TEST_CASE("BitMatrix: rows are independent sets in one buffer", "[cfg][bitvector]") {
    BitMatrix m;
    m.reset(3, 130);
    m.set(0, 129);
    m.setRange(1, 60, 129);
    REQUIRE(m.view(0).count() == 1);
    REQUIRE(m.test(0, 129));
    REQUIRE(m.view(1).count() == 69);
    REQUIRE_FALSE(m.test(1, 59));
    REQUIRE(m.test(1, 60));
    REQUIRE(m.test(1, 128));
    REQUIRE_FALSE(m.test(1, 129));
    REQUIRE_FALSE(m.view(2).any());

    std::vector<size_t> seen;
    m.view(1).forEachSetBitIn(62, 66, [&](size_t b) { seen.push_back(b); });
    REQUIRE(seen == std::vector<size_t>{62, 63, 64, 65});

    BitVector all(130);
    all |= m.view(0);
    all |= m.view(1);
    REQUIRE(all.count() == 70);

    // A bit outside the row would land in the next row's words.
    REQUIRE_THROWS(m.set(0, 130));
    REQUIRE_THROWS(m.set(3, 0));
    REQUIRE_THROWS(m.setRange(0, 0, 131));

    m.reset(2, 64);
    REQUIRE_FALSE(m.view(0).any());
    REQUIRE_FALSE(m.view(1).any());
}

TEST_CASE("BlockQueue: first in, first out, a block waiting once", "[cfg][bitvector]") {
    CFGBlock a(nullptr, 0), b(nullptr, 1), c(nullptr, 2);
    BlockQueue q(3);
    REQUIRE(q.empty());
    q.push(&a);
    q.push(&b);
    q.push(&a);   // waits already
    REQUIRE(q.pop() == &a);
    q.push(&c);
    q.push(&a);   // popped, so it may wait again; the ring wraps here
    REQUIRE(q.pop() == &b);
    REQUIRE(q.pop() == &c);
    REQUIRE(q.pop() == &a);
    REQUIRE(q.empty());
    REQUIRE_THROWS(q.pop());
}

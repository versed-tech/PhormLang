#pragma once

// ============================================================================
// Boolean functions of a few tests, and the vector operations that compute them.
// ============================================================================
//
// A loop's branches say, for each iteration, on which outcomes of its tests something
// happens. With an iteration a lane, that is a boolean function of the tests' lane masks:
// LaneFn holds it as a truth table, whatever the control flow it was read from, and
// LaneLogic turns it into few ANDs and ORs of the tests and their complements.

#include <cstddef>
#include <cstdint>
#include <vector>

// The most tests a function may have.
constexpr int kMaxLaneTests = 8;

// A boolean function of tests 0 .. kMaxLaneTests-1: bit k of the table is its value where test i
// holds exactly when bit i of k is set.
struct LaneFn {
    uint64_t w[4] = {0, 0, 0, 0};   // the constant false

    static LaneFn always();
    static LaneFn test(int i);
    LaneFn operator&(const LaneFn& o) const;
    LaneFn operator|(const LaneFn& o) const;
    LaneFn operator~() const;
    bool operator==(const LaneFn& o) const;
    bool never() const;                          // the constant false
    LaneFn where(int i, bool holds) const;       // with test i fixed; no function of it any more
    bool dependsOn(int i) const;
};

// Tests that all have to hold and tests that all have not to, a bit each.
struct LaneProduct {
    uint8_t yes = 0;
    uint8_t no = 0;
    bool operator==(const LaneProduct& o) const { return yes == o.yes && no == o.no; }
};
using LaneSum = std::vector<LaneProduct>;

// One operation: a test's lanes or their complement, or two earlier nodes joined.
struct LaneNode {
    enum class Kind : uint8_t { Test, And, Or };
    Kind kind = Kind::Test;
    bool negated = false;   // a Test: the lanes where it does NOT hold
    int a = 0;              // the test, or the first node
    int b = 0;              // the second node
    bool operator==(const LaneNode& o) const {
        return kind == o.kind && negated == o.negated && a == o.a && b == o.b;
    }
};

// The operations for several functions of the same tests, what they share computed once.
struct LaneLogic {
    std::vector<LaneNode> nodes;   // operands before users

    // Add `f`, which may answer anything where `cannotHappen` is true, and return the node that
    // computes it; -1 for a constant, or one that takes more than `mostProducts` ANDs.
    int add(const LaneFn& f, const LaneFn& cannotHappen, size_t mostProducts);

    int addNode(const LaneNode& n);          // an equal one that is there already is returned
    int addProduct(const LaneProduct& p);
    int addSum(const LaneSum& sum);
};

// An irredundant sum of products that is true wherever `atLeast` is and false wherever `atMost` is
// false (Minato's and Morreale's recursion), appended to `out`; the sum's own table.
LaneFn irredundantSum(const LaneFn& atLeast, const LaneFn& atMost, LaneSum& out);

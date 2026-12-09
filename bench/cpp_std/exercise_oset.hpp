// exercise_oset.hpp -- the ONE C++ oset exerciser body, the twin of exercise_oset.phorm.
// Same contract as the other exercisers in this directory.
//
// TAKES THE ELEMENTS AS AN ARRAY, as exercise_uset does and for the same reason: an ordered
// element type need not support arithmetic, and the managed struct that matters most here
// does not. The caller supplies 65 elements in INCREASING order; members are elems[0..63] and
// elems[64] is the ABSENT one.
//
// IT COUNTS THE IN-ORDER ADJACENT PAIRS rather than setting a sorted flag. A count is an
// ordinary oracle term and a flag is not much of one -- and for a B-tree the ordered walk IS
// the correctness property, so it is worth a real number. A fully sorted walk of 64 members
// contributes 63.
//
// THE ADDS GO IN SCRAMBLED, which matters for what this measures: inserting in increasing
// order splits every node to the right and never exercises the other direction, so the
// elements are visited by a stride that is coprime with the count.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term is a length, a flag or a
// count -- never a node count or a tree depth, which are shape artifacts. With 64 members the
// body must return
//
//     exercise_oset(elems) == 484
//
// for EVERY element type, derived in README.md.
//
// Kept in lockstep with exercise_oset.phorm: same operations, same order.

#pragma once

#include "oset.hpp"

#include <cstddef>

namespace pbench {

// 64 members against an order-10 B-tree (9 keys per node) is several levels deep, so splits
// happen and the delete pass below drives borrowing and merging rather than just leaf shifts.
inline constexpr size_t OSET_N = 64;
// Coprime with 64 so the scrambled insert order visits every element exactly once.
inline constexpr size_t OSET_STRIDE = 23;

template <class T>
size_t exercise_oset(const pstd::Array<T>& elems) {
    size_t acc = 0;

    pstd::oset<T> s;
    acc += pstd::len(s);                                   // 0
    if (pstd::empty(s)) { acc += 1; }                      // +1

    for (size_t i = 0; i < OSET_N; ++i) {
        pstd::add(s, elems.ptr[(i * OSET_STRIDE) % OSET_N]);
    }
    acc += pstd::len(s);                                   // +64

    // A duplicate add reports false and must NOT change the count.
    if (!pstd::add(s, elems.ptr[0])) { acc += 1; }         // +1
    acc += pstd::len(s);                                   // +64

    if (pstd::contains(s, elems.ptr[0])) { acc += 1; }             // +1
    if (!pstd::contains(s, elems.ptr[OSET_N])) { acc += 1; }       // +1

    // The ordered walk IS the B-tree's correctness property, so both its length and its
    // orderedness are folded in.
    size_t seen = 0;
    size_t in_order = 0;
    bool have_prev = false;
    T prev{};
    // `stop` HOISTED, matching exercise_oset.phorm -- see exercise_omap.hpp for why the two
    // loop shapes are not interchangeable to an optimizer.
    auto it = pstd::begin(s);
    auto stop = pstd::end(s);
    while (it != stop) {
        T v = pstd::elem(it);
        if (have_prev && prev < v) { in_order += 1; }
        prev = v;
        have_prev = true;
        seen += 1;
        pstd::advance(&it);
    }
    acc += seen;                                           // +64
    acc += in_order;                                       // +63

    pstd::oset<T> cp = s;                                  // deep copy of the whole tree
    acc += pstd::len(cp);                                  // +64

    // Remove every even-indexed member. At this size that drives borrowing from siblings and
    // merging nodes, not just leaf shifts.
    size_t removed = 0;
    for (size_t i = 0; i < OSET_N; i += 2) {
        if (pstd::remove(s, elems.ptr[i])) { removed += 1; }
    }
    acc += removed;                                        // +32
    acc += pstd::len(s);                                   // +32

    size_t found = 0;
    for (size_t i = 1; i < OSET_N; i += 2) {
        if (pstd::contains(s, elems.ptr[i])) { found += 1; }
    }
    acc += found;                                          // +32

    // The copy must be untouched by the removals -- the whole point of cloning the tree.
    acc += pstd::len(cp);                                  // +64

    pstd::clear(s);
    if (pstd::empty(s)) { acc += 1; }                      // +1
    acc += pstd::len(s);                                   // +0

    return acc;                                            // 484
}

}  // namespace pbench

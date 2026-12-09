// exercise_uset.hpp -- the ONE C++ uset exerciser body, the twin of exercise_uset.phorm.
// Same contract as the other exercisers in this directory.
//
// TAKES THE ELEMENTS AS AN ARRAY rather than generating them, which is the difference from
// exercise_umap's key exemplar. A set's element type is not required to support arithmetic --
// a managed, user-hashable struct is a perfectly good element and the one on the
// vacated-slot path -- so the caller supplies 65 distinct elements and the body stays
// generic over anything hashable. Members are elems[0..63]; elems[64] is the ABSENT one.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term folded into `acc` is a
// length, a flag or a count -- never a bucket-array capacity, which is a growth-policy
// artifact (and uset grows at 7/8 where umap grows at 3/4), and never anything
// address-derived. With 64 members the body must return
//
//     exercise_uset(elems) == 293
//
// for EVERY element type, derived in README.md. Two runs agreeing proves the two ports match
// each other; only the predicted value proves either is right.
//
// Kept in lockstep with exercise_uset.phorm: same operations, same order.

#pragma once

#include "uset.hpp"

#include <cstddef>

namespace pbench {

// 64 members forces several growths off the 16-slot minimum at a 7/8 load factor, so rehash
// and Robin Hood displacement both run, while staying small enough to count by hand.
inline constexpr size_t USET_N = 64;

template <class T>
size_t exercise_uset(const pstd::Array<T>& elems) {
    size_t acc = 0;

    pstd::uset<T> s;
    acc += pstd::len(s);                                   // 0
    if (pstd::empty(s)) { acc += 1; }                      // +1

    for (size_t i = 0; i < USET_N; ++i) { pstd::add(s, elems.ptr[i]); }
    acc += pstd::len(s);                                   // +64

    // A duplicate add reports false and must NOT change the count.
    if (!pstd::add(s, elems.ptr[0])) { acc += 1; }         // +1
    acc += pstd::len(s);                                   // +64

    if (pstd::contains(s, elems.ptr[0])) { acc += 1; }             // +1
    if (!pstd::contains(s, elems.ptr[USET_N])) { acc += 1; }       // +1

    // Remove every even-indexed member. Backward-shift deletion has to keep every surviving
    // probe path intact, which the reads after this depend on.
    size_t removed = 0;
    for (size_t i = 0; i < USET_N; i += 2) {
        if (pstd::remove(s, elems.ptr[i])) { removed += 1; }
    }
    acc += removed;                                        // +32
    acc += pstd::len(s);                                   // +32

    // Every survivor still findable is the check that the shift did not break a probe path.
    size_t found = 0;
    for (size_t i = 1; i < USET_N; i += 2) {
        if (pstd::contains(s, elems.ptr[i])) { found += 1; }
    }
    acc += found;                                          // +32

    pstd::uset<T> cp = s;                                  // deep copy, layout preserved
    acc += pstd::len(cp);                                  // +32

    size_t seen = 0;
    // `stop` HOISTED, matching exercise_uset.phorm -- see exercise_omap.hpp for why the two
    // loop shapes are not interchangeable to an optimizer.
    auto it = pstd::begin(s);
    auto stop = pstd::end(s);
    while (it != stop) { seen += 1; pstd::advance(&it); }
    acc += seen;                                           // +32

    pstd::clear(s);
    if (pstd::empty(s)) { acc += 1; }                      // +1
    acc += pstd::len(s);                                   // +0

    return acc;                                            // 293
}

}  // namespace pbench

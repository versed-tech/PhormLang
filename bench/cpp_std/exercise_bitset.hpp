// exercise_bitset.hpp -- the ONE C++ bitset exerciser body, the twin of
// exercise_bitset.phorm. Same contract as exercise.hpp, exercise_deque.hpp and
// exercise_small_array.hpp.
//
// TWO BODIES, because the module has two types. `exercise_bitset<N>` is the RUNG: it
// instantiates over N, and in the fixed-size set N selects the storage width, so each rung
// instantiates a structurally different struct rather than the same struct over a different T.
// `exercise_bitset_dyn` is the growing set, which is not a template and so is called once.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term folded into `acc` is a
// length, a flag, a bit index or a capacity that is fixed by N -- never a heap capacity after
// growth, and never anything address-derived. With that rule the two bodies must return
//
//     exercise_bitset<N>()   == 2N + 33
//     exercise_bitset_dyn()  == 352
//
// derived in README.md. Two runs agreeing proves the two ports match each other; only the
// predicted value proves either is right.
//
// NOTE the name: Phorm's fixed-size type is `bitset<N>`, which C++ cannot spell alongside a
// non-template `bitset`, so the port calls it `bitset_n<N>` (bitset.hpp, divergence 1).
//
// Kept in lockstep with exercise_bitset.phorm: same operations, same order.

#pragma once

#include "bitset.hpp"

#include <cstddef>

namespace pbench {

// --- the rung: the fixed-size set, instantiated per N -----------------------------------

// The const readers, reached through a const receiver. Called for the calls, not the value.
template <size_t N>
size_t bitset_const_reads(const pstd::bitset_n<N>* b) {
    size_t cap = pstd::capacity_bits(b);
    bool e = pstd::empty(b);
    (void)cap;
    (void)e;
    return pstd::len(b);
}

template <size_t N>
size_t exercise_bitset() {
    size_t acc = 0;

    pstd::bitset_n<N> b;                          // zero-init: no members
    acc += pstd::len(&b);                         // 0
    if (pstd::empty(&b)) { acc += 1; }            // +1
    acc += pstd::capacity_bits(&b);               // +N, fixed by the type

    // Membership. Bits 0..3 are valid at every rung, since the smallest N is 8.
    if (pstd::add(&b, 0)) { acc += 1; }           // +1, changed
    if (pstd::add(&b, 1)) { acc += 1; }           // +1
    if (pstd::add(&b, 2)) { acc += 1; }           // +1
    if (!pstd::add(&b, 2)) { acc += 1; }          // +1, already a member
    acc += pstd::len(&b);                         // +3

    if (pstd::contains(&b, 1)) { acc += 1; }      // +1
    if (!pstd::contains(&b, 5)) { acc += 1; }     // +1

    // Scanning and rank.
    acc += pstd::find_first(&b);                  // +0, the lowest member is bit 0
    acc += pstd::find_next(&b, 0);                // +1, the next is bit 1
    acc += pstd::rank(&b, 2);                     // +2, bits 0 and 1 are below 2

    if (pstd::remove(&b, 1)) { acc += 1; }        // +1, changed
    acc += pstd::len(&b);                         // +2
    if (pstd::flip(&b, 1)) { acc += 1; }          // +1, flip returns the NEW state
    acc += pstd::len(&b);                         // +3

    // Set algebra against a second set of the same width.
    pstd::bitset_n<N> o;
    pstd::add(&o, 2);
    pstd::add(&o, 3);
    if (pstd::union_with(&b, &o)) { acc += 1; }   // +1, bit 3 is new
    acc += pstd::len(&b);                         // +4, bits 0..3
    if (pstd::intersects(&b, &o)) { acc += 1; }   // +1
    if (pstd::subtract(&b, &o)) { acc += 1; }     // +1, bits 2 and 3 removed
    acc += pstd::len(&b);                         // +2, bits 0 and 1

    // Copy, then compare: equality is word-wise over the whole fixed width.
    pstd::bitset_n<N> cp = b;
    if (cp == b) { acc += 1; }                    // +1
    acc += bitset_const_reads(&cp);               // +2

    pstd::clear(&b);
    if (pstd::empty(&b)) { acc += 1; }            // +1
    acc += pstd::len(&b);                         // +0
    acc += pstd::capacity_bits(&b);               // +N, a fixed width clear cannot change

    return acc;                                   // 2N + 33
}

// --- the growing set, called once ------------------------------------------------------

size_t exercise_bitset_dyn() {
    size_t acc = 0;

    pstd::bitset b;                               // bias 0, no words
    acc += pstd::len(&b);                         // 0
    if (pstd::empty(&b)) { acc += 1; }            // +1

    // Two words up front, so the adds below do not also measure growth.
    pstd::reserve_bits(&b, 128);
    acc += pstd::capacity_bits(&b);               // +128

    // Straddle the word boundary: bit 0 is word 0, bits 64..66 are word 1.
    if (pstd::add(&b, 0)) { acc += 1; }           // +1
    if (pstd::add(&b, 64)) { acc += 1; }          // +1
    if (pstd::add(&b, 65)) { acc += 1; }          // +1
    if (!pstd::add(&b, 65)) { acc += 1; }         // +1, already a member
    acc += pstd::len(&b);                         // +3

    if (pstd::contains(&b, 64)) { acc += 1; }     // +1
    if (!pstd::contains(&b, 1)) { acc += 1; }     // +1

    acc += pstd::find_first(&b);                  // +0
    acc += pstd::find_next(&b, 0);                // +64, the scan crosses into word 1
    acc += pstd::rank(&b, 65);                    // +2, bits 0 and 64 are below 65

    if (pstd::remove(&b, 64)) { acc += 1; }       // +1
    acc += pstd::len(&b);                         // +2
    if (pstd::flip(&b, 64)) { acc += 1; }         // +1, back on
    acc += pstd::len(&b);                         // +3

    pstd::bitset o;
    pstd::add(&o, 65);
    pstd::add(&o, 66);
    if (pstd::union_with(&b, &o)) { acc += 1; }   // +1, bit 66 is new
    acc += pstd::len(&b);                         // +4, bits 0, 64, 65, 66
    if (pstd::intersects(&b, &o)) { acc += 1; }   // +1
    if (pstd::subtract(&b, &o)) { acc += 1; }     // +1, bits 65 and 66 removed
    acc += pstd::len(&b);                         // +2, bits 0 and 64

    pstd::bitset cp = b;                          // deep copy: the words are a managed field
    if (cp == b) { acc += 1; }                    // +1
    acc += pstd::len(&cp);                        // +2

    pstd::clear(&b);
    if (pstd::empty(&b)) { acc += 1; }            // +1
    acc += pstd::len(&b);                         // +0
    acc += pstd::capacity_bits(&b);               // +128, clear keeps the block

    return acc;                                   // 352
}

}  // namespace pbench

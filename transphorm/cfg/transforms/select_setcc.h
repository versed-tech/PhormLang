#pragma once

// ============================================================================
// Select to setcc -- a select whose arms differ by the compare's own bit.
// ============================================================================
//
//     c ? 1 : 0        ->  setcc(c)              c ? 0 : 1        ->  setcc(!c)
//     c ? x + 1 : x    ->  x + setcc(c)          c ? x : x + 1    ->  x + setcc(!c)
//     c ? x - 1 : x    ->  x - setcc(c)          c ? x : x - 1    ->  x - setcc(!c)
//
// The first rows of LLVM's InstCombineSelect. If-conversion turns `if (c) { ++k; }` into
// a select of k + 1 against k, which puts `lea ; cmov` on k's chain every element; as
// `k + setcc(c)` the chain is one add and the compare is off it (count_if: 292 us against
// gcc's 146, whose code is this). A constant select is `mov 1 ; xor ; cmp ; cmov`, four
// instructions and two registers for a bit the flags already hold.
//
// Over the CMOVcc an if-conversion left. Twice: ahead of the unroller and the loop
// vectorizer only the carried count (`countsOnly`: the select is the next value of the phi
// its unchanged arm comes from), which the reduction passes then see as `k += bit`; after
// the vectorizers, every select. A select that is a LANE must still be one when the loop
// vectorizer reads the loop: it widens a select of two constants or of x and x + 1 as a
// blend, and declines a setcc feeding arithmetic. Declined:
//   * arms that are not the constants 0 and 1, nor a value and that value plus or minus
//     one (through plain copies);
//   * a stepped arm something else reads too (LLVM's one-use test), but for a carried count:
//     the step stays in its register either way, so the cmov is one instruction and the bit
//     form three. heapsort's `if (a[c + 1] > a[c]) ++c`, whose c + 1 is the index;
//   * a stepped arm narrower than 64 bits whose select is not typed at that width: the
//     add canonicalizes its result to its width, which is the select's value only then;
//   * the add form when a later instruction reads the flags the select read: the add
//     writes them.
//
// Off-switch: `select-setcc=0`.

#include <cstddef>

struct CFG;

// Returns the number of selects rewritten. Strict-SSA input.
size_t foldSelectsToSetcc(CFG& cfg, bool countsOnly);

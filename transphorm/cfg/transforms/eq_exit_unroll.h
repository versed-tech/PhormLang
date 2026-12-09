#pragma once

#include <cstddef>

// ============================================================================
// Runtime unroll of an equality-exit loop -- gcc's unroll_loop_runtime_iterations
// (loop-unroll.cc) over loop-iv.cc's "simple exit".
// ============================================================================
//
// A loop with an exit `iv == c` (on the phi, or on iv' = iv + s; s a power of two, c a
// constant) in a block every iteration runs -- one dominating the latch. gcc counts that
// exit: it fires after N = (c - init) / s iterations when s divides c - init, and never when
// it does not -- loop-iv.cc records the second case as `infinite`, "this exit is never
// used". It then unrolls U ways WITHOUT ever stopping on the count: the copies keep every
// other exit, only the last one keeps `iv == c`, and the count only decides WHERE the copies
// start, after N mod U leading iterations. Correct either way: with the exit counted it
// fires exactly in the last copy; with it never used, dropping its test changes nothing and
// the start is arbitrary.
//
// mutual_even_odd is the measured case. After TRE, is_even/is_odd is `x == 1 -> 0;
// x -= 2; x == 0 -> 1`: gcc runs it 8 ways with one `cmp $1` and seven `cmp $2k` per
// sixteen steps. The prologue here is a copy of the loop counting its own iterations, not
// gcc's computed entry into the copies: the same work, and every copy stays straight-line.
//
// Shape built, U a power of two:
//   guard   r = ((init - c) >>u log2|s|) & (U-1) (c - init for s > 0; + 1 for a test of
//           the phi); r == 0 -> ring.pre
//   P       a copy of the loop, every test kept, counting k; after r iterations -> ring.pre
//   ring.pre  phis merging the header's values from the guard and from P
//   ring    the original loop doubled log2(U) times on its back edge, `iv == c` folded to
//           a fall-through in every copy but the last

struct CFG;
class AnalysisManager;

// Unroll every loop of that shape; returns how many were unrolled. The factor is the
// unroller's own cost model's (computeUnrollFactor), capped by eq-exit-unroll-factor and the
// budget: kGpr/kXmm are the allocator's register counts it weighs pressure against.
size_t unrollEqualityExitLoops(CFG& cfg, AnalysisManager& am, int kGpr, int kXmm);

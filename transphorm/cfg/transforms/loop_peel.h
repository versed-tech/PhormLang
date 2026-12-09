#pragma once

#include <cstddef>

// ============================================================================
// Loop peeling to eliminate compares -- LLVM LoopPeel's countToEliminateCompares.
// ============================================================================
//
// `for (i = 0; i < n; ++i) { if (i > 0) ... }` tests something that is false for the
// first iteration and true for every other one. Run that first iteration as its own copy
// in front of the loop, and the loop that remains knows the answer: the branch folds, and
// what was a guarded body becomes straight-line code the unroller and the if-converter can
// take whole. triangular_nest's inner-loop guard `0 < i` is the case: clang peels one
// iteration and unrolls what remains; unpeeled, the guard stays in every iteration, as a
// branch or a cmov on the accumulator's chain.
//
// LLVM's rule, adopted with its limits (LoopPeel.cpp): an innermost loop; a compare of the
// loop's affine IV against an invariant whose outcome becomes fixed after k iterations;
// peel the largest such k, at most min(unroll-peel-max-count, Threshold / LoopSize - 1),
// and not at all when 2 * LoopSize > Threshold.
//
// NARROWER than LLVM in one place, for soundness under wrap semantics: the IV must step by
// exactly +1 (-1) and the loop continue while it is below (above) its bound. LLVM asks SCEV
// for no-self-wrap; here that is what proves the IV monotonic, since a unit step that only
// continues below a bound cannot wrap, where a larger step can wrap between two checks.

struct CFG;
class AnalysisManager;

// Peel every loop it can; returns how many iterations were peeled in total.
size_t peelLoopsToEliminateCompares(CFG& cfg, AnalysisManager& am);

#pragma once

// ============================================================================
// Loop versioning on a no-wrap predicate.
// ============================================================================
//
// An `int` index into memory costs a sign extension per address under Phorm's defined
// wrap, and its `+k` neighbours cannot fold into the displacement: `sext32(e + k)` is not
// `sext32(e) + k` when `e + k` wraps. This pass clones an innermost counted loop behind one
// preheader check that none of its widened 32-bit index sums wraps, and computes those sums
// at 64 bits in the copy the check selects; the other copy is the original, unchanged.
//
// WHY IT IS SOUND. 32-bit `+ - *` and `shl` agree with exact integer arithmetic modulo
// 2^32, so when an index's EXACT value fits in int32, `sext32` of the 32-bit result IS that
// exact value, which the 64-bit computation produces. The index is affine in the loop's IV,
// and so is every node of its expression; an affine function of the IV takes its extremes
// at the ends of the IV's range, and the IV's values lie in the hull of its first value and
// the last value its latch test admits (bound - 1 for `<`, ...) -- given an IV SCEV proves
// does not wrap. Checking every node at both ends therefore proves every node fits for
// every iteration, which also keeps the 64-bit evaluation of the check itself exact.
//
// LLVM's SCEVWrapPredicate + LoopVersioning, with gcc's "simplify the new loop" order: the
// fast copy is rewritten here, so no later pass has to trust a predicate it cannot see.

#include <cstddef>

struct CFG;
class AnalysisManager;

// Version every innermost loop that qualifies. Returns how many were versioned.
size_t versionLoopsOnNoWrap(CFG& cfg, AnalysisManager& am);

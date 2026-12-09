#pragma once

// ============================================================================
// select_sink.h -- move an operation both arms of a select share past the merge.
// ============================================================================
//
//     c ? a OP b : a OP d      ->      a OP (c ? b : d)
//
// When both arms of a diamond end in the SAME scalar FP operation with a COMMON
// operand defined outside the arms (same position, or either one for a commutative
// op), the arms pass their differing operands to the merge and the operation runs once
// there. Exact, not a fast-math licence: the result is the very same operation on the
// very same operands, only the choice of operand moves. LLVM's InstCombine does it for
// selects (foldSelectOpOp); MSVC's select_f64 relies on it, after `x * 2.0` became
// `x + x` (StrengthReduction), to select an addend and add once.
//
// Ahead of IfConvertSsa, so a converted select blends the operands instead of two
// computed results; a branch that stays gets one operation instead of two. SSE scalar
// arithmetic only: those ops write no flags, so moving one into the merge cannot clobber
// a flag read there. Strict-SSA input. Returns the number of operations sunk.
//
// First, the code both arms share at their ends: leading computations both make alike
// hoisted into the branching block, then a store both arms end with, to one address, sunk
// into the merge over a phi of the two values (LLVM's SimplifyCFG hoist / sink). What is
// left of `if (c) a[i] = x; else a[i] = y;` is then a select the vectorizer widens.

#include <cstddef>

struct CFG;

size_t sinkSelectArmOps(CFG& cfg);

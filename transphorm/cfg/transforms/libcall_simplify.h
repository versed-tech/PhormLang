#pragma once

// Library-call simplification: fold a call whose arguments make its result, or its
// work, known at compile time.
//
//   strlen(p)            p the address of a string literal  -> the constant length
//   memcpy(dst, src, n)  n a compile-time constant           -> MEM_COPY (inline tiers),
//                                                               or nothing when n is 0
//
// The references: LLVM's LibCallSimplifier::optimizeStringLength (SimplifyLibCalls.cpp)
// and SROA's visitMemTransferInst / InstCombine's SimplifyAnyMemTransfer for the copy; gcc's
// gimple_fold_builtin_strlen and gimple_fold_builtin_memory_op (gimple-fold.cc). IRGen
// already folds a memcpy whose size is a constant EXPRESSION; this one sees the size
// after inlining has turned it into a constant VALUE -- a constructor's `n = strlen(src)`
// once `src` is a literal.
//
// Runs pre-SSA, beside constant propagation, so a fold's constant feeds the
// constant-branch fold in the same iteration. A value counts as known only when its name
// has exactly ONE def in the function (followed through full-width copies): a use reached
// before that def would read an undefined value, so the constant is a valid refinement.

#include <cstddef>

struct CFG;
struct RodataSegment;
class CallableRegistry;

// Returns how many calls were folded. `rodata` may be null (a CFG with no IR behind it);
// strlen folding then declines.
size_t simplifyLibCalls(CFG& cfg, const CallableRegistry& callables, const RodataSegment* rodata);

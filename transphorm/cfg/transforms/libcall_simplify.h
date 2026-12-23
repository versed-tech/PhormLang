#pragma once

// Library-call simplification: fold a call whose arguments make its result, or its
// work, known at compile time.
//
//   strlen(p)            p the address of a string literal  -> the constant length
//   memcpy(dst, src, n)  n a compile-time constant           -> MEM_COPY (any size: the
//                                                               large tier is a call again
//                                                               only in largeCopiesToCalls),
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

// A constant-size copy is a MEM_COPY whatever its size, through every optimization: a
// `memcpy` call takes its operands' addresses as values, so a frame buffer copied by one
// counts as escaped, and no alias proof, promotion or copy split sees it (a 512-byte
// partial-sum buffer passed by value to an inlined tree stayed in memory, its loop behind
// an overlap check against the input). Only the emitted code wants the call: above the
// inline tiers (classifyCopyTier's Memcpy) a MEM_COPY becomes `memcpy(dst, src, n)` here,
// after the last optimization and before anything that places calls (CallSplits, CC
// lowering). A zero fill is the same: above the inline tiers (classifyZeroTier's Memzero) a
// MEM_ZERO becomes `memset(dst, 0, n)` here, never earlier (a zeroed 5 KB local whose address
// went to memset read as escaped, so no call could return into it in place). A MEM_COPY_N
// (a copy loop's runtime-length copy, loop_idiom.h) is always `memcpy(dst, src, n)` here.
// Returns how many calls it made.
size_t largeCopiesToCalls(CFG& cfg, const CallableRegistry& callables);

// The inline tiers move 16 bytes at a time, whatever the target: a 32- or 64-byte move dirties the
// upper halves, and a vzeroupper for one copy costs more than it saves (inline_copy_tiers.md). A
// function that holds wide vectors pays that already, and reads what was copied or zeroed with wide
// loads, which cannot be forwarded from narrower stores still in the store buffer. There a MEM_COPY
// or MEM_ZERO of the 16-byte tier takes a scratch as wide as the function's vectors (`size`, 32 or
// 64), and the lowering moves that much at a time. After the vectorizers. Returns how many it
// widened; none under `wide-block-moves=0`.
size_t widenBlockMoves(CFG& cfg);

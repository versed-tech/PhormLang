#pragma once

// ============================================================================
// Reassociation of straight-line integer add chains.
// ============================================================================
//
// Both production compilers we measure against carry a dedicated pass for
// this, and this one deliberately implements the same two transformations:
//
//   LLVM  llvm/lib/Transforms/Scalar/Reassociate.cpp -- "This pass
//         reassociates commutative expressions in an order that is designed to
//         promote better constant propagation, GCSE, LICM, PRE, etc."
//         OptimizeExpression folds the constants ("Start by folding any
//         constants that we found"); OptimizeAdd counts repeated operands and
//         emits CreateMul(TheOp, C, "factor").
//   GCC   gcc/tree-ssa-reassoc.cc -- "This is a simple global reassociation
//         pass. It is, in part, based on the LLVM pass of the same name."
//         optimize_ops_list folds adjacent constants;
//         transform_add_to_multiply -- "Convert repeated operand addition to
//         multiplication."
//
// So: fold the constant addends into one, and turn N repeated additions of the
// same register into one multiply.
//
// WHY IT MATTERS HERE: full unroll is what creates these chains. An 8x8 const-
// trip nest unrolls to 64 copies of `s += (i*8 + j) + k`; once ConstProp folds
// each copy's IV the body is 64 `add s, <imm>` interleaved with 64 `add s, k`
// -- 127 adds computing what is one constant plus one shift. Unrolling without
// reassociation leaves the work it was supposed to remove.
//
// SOUNDNESS: Phorm's integer add is defined two's-complement wrap at the
// operand width (unsigned_overflow_selftest), so add is associative and
// commutative modulo 2^(8*size) and regrouping cannot change the result. That
// is exactly the property the tail-recursion accumulator transform relies on.
// FP is excluded -- IEEE addition is NOT associative, and reassociating it
// changes the value (the nested_fp kernel exists to catch precisely that).
//
// Chains are required to be single-use: if an intermediate is read by anything
// other than the next link, that value is observed and the chain cannot be
// collapsed.

#include <transphorm/cfg/cfg.h>

// Rewrite maximal single-use integer add chains in `cfg` as
// `base + sum(constants) + sum(count_r * r)`. Returns the number of chains
// rewritten.
size_t reassociateAddChains(CFG& cfg);

// `(x + c) - c` -> `x`: rewrite an ADD_RI/SUB_RI whose constants cancel back to
// a copy of the value they started from. Returns the number rewritten.
//
// SEPARATE FROM THE PASS ABOVE, and not a special case of it, because it does
// not need the single-use rule. That rule exists because COLLAPSING a chain
// DELETES its intermediates, which is sound only if nothing else reads them.
// This fold deletes nothing -- it rewrites one instruction's result and leaves
// every link in place for its other readers -- so it may read THROUGH a
// multi-use link, which is exactly the case that matters:
//
//     add  v86, v58, 1      ; v86 also feeds an address, so it must survive
//     sub  v88, v86, 1      ; ... but this is just v58
//
// An unrolled `dst[i] = dst[i-1] + src[i]` emits that at every element (the
// copy's index is `i+k`, the read is `(i+k)-1`), and until it folds, the load of
// dst[i] and the store that just wrote dst[i] name DIFFERENT index vregs, so
// nothing can prove they are the same address. Measured on
// bench/kernels/array1d.phorm:prefix_sum.
size_t foldCancellingAddChains(CFG& cfg);

// These folds stay block-local. A cross-block version -- rewriting every
// constant-addend chain onto its root, which is the state gcc is in before its
// PRE runs -- keeps the root live across the whole function, which fails the
// colourer on `cp_run`. It would need to be constrained to chains that do not
// extend a live range, or paired with rematerialization.

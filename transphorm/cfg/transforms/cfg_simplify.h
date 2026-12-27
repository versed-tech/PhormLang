#pragma once

// ============================================================================
// CFGSimplify (machine-level)
// ----------------------------------------------------------------------------
// A fixpoint driver over the structural CFG simplifications, run post-
// PhiDestruct / post-RA, pre-BlockLayout (where blocks are lowered machine code
// with explicit terminators, so merges are trivially sound): hoistIdenticalEdgeCopies,
// foldEmptyJumpBlocks, tailMergeBlocks, and the LLVM SimplifyCFG / BranchFolding and
// GCC cleanup_cfg transforms mergeBlockIntoPredecessor (single-pred/succ
// straight-line fusion) + foldBranchToCommonDest.
//
// Off-switch PHORM_NO_CFG_SIMPLIFY: single-shot, no fixpoint driver.
// ============================================================================

struct CFG;
struct CFGBlock;
struct ConstOperandResolver;   // cfg/analyses/const_operand.h -- taken by reference
class AnalysisManager;

// Iterate the machine-level structural simplifications to a fixpoint. Returns
// true if anything changed. The caller invalidates its analysis cache.
bool simplifyCfgMachine(CFG& cfg, AnalysisManager& am);

// Delete the blocks no path from entry reaches (machine level, post-allocation). Also part of
// simplifyCfgMachine, and REQUIRED on its own at every level: the allocator rewrites only
// reachable blocks, so an unreachable one keeps its virtual registers, and the spec publisher
// and the pmod writer read every block (opt_level_policy.md). The caller invalidates.
bool removeUnreachable(CFG& cfg);

// Fuse every straight-line chain (a block whose only predecessor has it as only successor) into
// its first block. No phis: before SSA construction or after its destruction. Returns true if
// it changed anything, in which case the caller must invalidate: blocks are gone.
bool mergeBlockIntoPredecessor(CFG& cfg);

// SSA-level CFGSimplify. The same structural transforms run PRE-phi_destruct, where
// PHI nodes are still live, so they MAINTAIN phis (snapshot pred->arg, realign after
// rebuildEdges). merge-into-pred + fold-branch-to-common-dest + remove-unreachable,
// iterated to a fixpoint. Gated PHORM_CFG_SIMPLIFY_SSA (default off).
bool simplifyCfgSSA(CFG& cfg, AnalysisManager& am);

// Decide every conditional branch whose CMP compares two known constants: keep the edge
// the condition selects, drop the other. Exported on its own rather than only through
// the drivers above, because its consumer is the PRE-SSA scalar worklist -- the fold's
// whole value is that ConstProp then sees ONE reaching def where a merge of an inlined
// body's return paths would be, and both drivers run too late for that
// (simplifyCfgMachine is post-copy-elim, i.e. after strength reduction). Returns true if
// it changed anything, in which case the caller must invalidate: edges moved.
// Declines a branch that ENTERS A LOOP, however decidable it is: that branch is the loop
// GUARD, the unroller reads it, and `Ssa::LoopGuardElim` owns removing it -- deliberately
// after Ssa::Unroll. Takes the AnalysisManager to request LoopAnalysis, because a stale
// loop set would read as "no loops" and let that folding back in.
bool foldConstantCondBranch(CFG& cfg, AnalysisManager& am);

// The decision foldConstantCondBranch makes, for one block: it ends `cmp ; jcc T ;
// jmp F` (two distinct targets) and `consts` resolves the compare's operands to
// constants (above the compare through copies, then a dominating unique def; an unbuilt
// resolver answers from the block alone), so the jump is decided. Fills `taken` and
// returns true; false when undecidable or not that shape. No loop-entry check -- the
// caller owns that (the mask-build idiom asks it of a guard whose loop it has deleted).
bool decideConstantBranch(const CFGBlock& cb, const ConstOperandResolver& consts, bool& taken);

// `setCC v ; cmp v, 0 ; je/jne` -> the one conditional jump on the flags the SETcc
// read, when that re-test is v's only use. A bool returned through an inlined call
// arrives in exactly this shape. LLVM never has it in IR (a branch takes the i1
// compare directly, and InstCombine folds `icmp ne (zext i1 %c), 0` back to %c);
// here it also hides the guard's invariance from loop unswitching, whose test reads
// the guard's own def -- small_array's per-element inline/heap check stays in the
// loop while the branch reads an in-loop `sete` of a hoisted value.
bool foldSetccBranch(CFG& cfg);

// Rewrite a phi that chooses nothing -- every input one value, the phi itself aside, or a
// re-widening of the phi that leaves an already-widened entering value unchanged -- as a
// copy of that value. Also part of simplifyCfgSSA; exported for the slot right after SSA
// construction, where the in-place index widen has just made every indexing variable such
// a phi in each loop that indexes with it, ahead of the passes that compare values by name.
bool foldTrivialPhisSSA(CFG& cfg);

// Splice each block with one predecessor, which ends `jmp` to it alone, onto that
// predecessor, keeping phis aligned. Also part of simplifyCfgSSA; exported for TRE,
// which folds a return block into a self call's block and needs the two fused.
bool mergeBlockIntoPredecessorSSA(CFG& cfg);

// Delete the blocks no path from entry reaches, keeping the surviving phis aligned. Also part
// of simplifyCfgSSA; exported for a pass that folds a branch and leaves an arm dead, whose
// edges into live blocks otherwise count as their predecessors.
bool removeUnreachableSSA(CFG& cfg);

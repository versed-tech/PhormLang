#pragma once

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

// Loop tail duplication -- post-RA / pre-BlockLayout.
//
// When an innermost loop's body has a merge-tail (a block with 2+ in-loop
// predecessors that's only reachable through the loop's diamond) that pays a
// forward `jmp tail` on the arm BlockLayout can't make a fall-through, this
// pass clones the tail into ONE arm's path. The OTHER arm keeps the original
// chain. Each arm now flows naturally to its own copy → no forward jmp inside
// the loop body. After this pass runs, BlockLayout's greedy / ext-TSP strategy
// lays the chains out contiguously.
//
// Why post-RA and pre-BlockLayout (NOT pre-RA at the SSA stage) :
//
//   At the SSA stage the reconstruction's fresh names perturb the colorer's
//   pressure heuristic, which can then refuse to keep a loop's constants
//   register-resident (int_alu_mix's PRNG constants, reloaded every iter:
//   +9.1%). Running post-RA means coloring
//   + LICM have already done their work ; the clone can only ever REDUCE
//   work (eliminate the forward jmp) -- it can't perturb upstream
//   pressure decisions.
//
// At this stage : PHIs are gone (post-phi-destruct, post-copy-elim), all
// regs are physregs (post-coloring), frame slots are resolved
// (post-FrameFinalize). Cloning a block is a verbatim memcpy of its
// `instructions` vector + retargeting of intra-chain terminators -- no SSA
// work, no rename, no fresh names. The clone references the same physregs
// as the original, so values flow naturally on each arm.
//
// Safe-to-dup predicates :
//   - Loop is innermost (no child loops).
//   - The chain consists of a merge-head with exactly 2 in-loop preds (the
//     arms), followed by a single-pred chain down to the latch.
//   - Both arms are dominated by the loop header (rules out
//     inlined-dead / exception arms that bypass the header).
//   - The latch's exit-edge successor(s) (the loop exit) have only the
//     latch as their in-loop pred -- preserves dominance for other
//     pred-callArgs (would matter if PHIs were still present, but here it's
//     a defensive guard against subtle multi-pred exit interactions).
//   - Chain blocks contain no DROP (would double-free) and no non-pure
//     CALL (would double-trigger side effects).
//   - Total chain instruction count <= LLVM's -O3 threshold (4).
//
// Off-switch : PHORM_NO_LOOP_TAIL_DUP. Returns the number of duplications
// applied.
size_t duplicateLoopTails(CFG& cfg, AnalysisManager& am);

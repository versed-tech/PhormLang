#pragma once

// ============================================================================
// Exit-value replacement + dead-loop deletion.
// ============================================================================
//
// Two SCEV consumers that together remove counted loops the program no longer
// needs, running at the post-foldAddressModes SSA-pipeline slot (phis + SCEV
// both live), gated on PHORM_SCEV && PHORM_LOOP_DELETE.
//
//   rewriteLoopExitValues -- replace a post-loop use of a counted loop's
//     induction variable with its closed-form exit value (ScalarEvolution::
//     getExitValue). A CONSTANT exit value (getTripCount Exact) is materialized
//     unconditionally; a SYMBOLIC one (unit-step signed loop) only when the loop
//     is provably entered (isProvablyEntered) and the exit block has a single
//     predecessor, so the value is uniform and dominates. This makes the IV DEAD
//     outside the loop, which is what lets the next pass delete it.
//
//   deleteDeadLoops -- delete a loop that (a) is a recognized single-exit counted
//     loop (so it provably TERMINATES -- an ordered-compare affine IV stepping
//     toward its bound cannot run forever), (b) is SIDE-EFFECT-FREE (no store /
//     call / DROP / trapping op in the body), and (c) has NO live-out (every vreg
//     it defines is dead outside the loop -- true after exit-value replacement
//     for an otherwise-empty counted loop). Rewires the preheader straight to the
//     exit block and lets the standard reachability sweep drop the now-orphaned
//     loop blocks (the eliminateLoopGuards CFG-surgery pattern).
//
// Each returns the number of loops it transformed; a nonzero result means the
// caller must invalidate the analysis manager (Cfg for deletion, Instrs for
// replacement) before the next pass.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <unordered_set>

struct Instruction;
struct MentionIndex;
struct Scev;
class ScalarEvolution;

// The closed form the exit-value rewrites take for accumulator header phi `hin` of L where
// the loop leaves from `E`, and in `carried` the register that edge holds it in. Null where
// they take none: SCEV has no form (`why` null, its own trace says which), the form is of a
// register the edge does not carry, or the loop reads the accumulator itself and would keep
// computing it (`why` names it). The ONE statement of what the rewrites close, for them and
// for a pass that must not undo an accumulator they will take (parallel accumulators).
const Scev* closedAccumulatorOnExit(ScalarEvolution& sev, LoopInfo* L, const Instruction& hin,
                                    const CFGBlock* E, bool enteredOnly, VReg& carried,
                                    const char*& why);

// Every vreg a block of L defines (GPR and XMM).
void collectLoopDefs(LoopInfo* L, std::unordered_set<VReg>& defs);

// True if any vreg in `defs` (defined inside L) is USED outside L -- a live-out the
// loop must keep computing. A phi outside L counts on every incoming edge (the IR is
// not LCSSA: a loop value can reach a phi through a block outside the loop). Shared
// with the loop-idiom pass, which replaces a loop's work and so has the same question
// to answer before it may. It reads only the blocks `mentions` has naming one of
// `defs`, so a pass asking it per loop builds the index once.
bool anyDefUsedOutsideLoop(const MentionIndex& mentions, LoopInfo* L, const std::unordered_set<VReg>& defs);

// Replace post-loop uses of counted-IV values with their closed-form exit value.
// Instruction-level mutation only (inserts into the preheader, rewrites uses in
// blocks outside the loop); CFG structure is unchanged.
size_t rewriteLoopExitValues(CFG& cfg, AnalysisManager& am);

// Per-edge exit-value rewrite for a MULTI-exit
// counted loop -- rewrite the completion-edge merge-phi arg from the loop-carried
// IV to its closed-form exit value (value-preserving). Gated PHORM_MULTIEXIT_EXITVALS.
size_t rewriteCountedExitValues(CFG& cfg, AnalysisManager& am);

// Delete provably-terminating, side-effect-free, dead-output counted loops.
// Mutates CFG STRUCTURE (rewires the preheader, orphans the loop blocks); the
// caller invalidates ChangeKind::Cfg on a nonzero return.
// The accumulator closed form on a MERGE exit -- a per-edge phi-arg
// rewrite on the loop-EXIT edge, where the loop provably ran (so the
// assuming-entered count is valid and no entry proof is needed).
size_t rewriteAccumulatorExitValuesOnEdge(CFG& cfg, AnalysisManager& am);

size_t deleteDeadLoops(CFG& cfg, AnalysisManager& am);

// Drop the back edge of a loop whose latch test, read on the FIRST iteration, leaves: the
// loop runs its body once, so the body is straight-line code. The unroller reaches the
// innermost loops of that kind only; this takes one with loops or other exits inside it too
// (LLVM LoopDeletion's breakBackedgeIfNotTaken). Mutates CFG STRUCTURE; the caller invalidates
// ChangeKind::Cfg on a nonzero return.
size_t breakUntakenBackEdges(CFG& cfg, AnalysisManager& am);

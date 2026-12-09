#pragma once

// ============================================================================
// Jump threading -- route an edge past a test its predecessor already decided
// ============================================================================
//
// A merge block B of the shape `[PHI v ; ... ; CMP v,C ; Jcc ; JMP]` re-tests a
// value that each incoming edge already determined. strfind's `while.end` tests
// `j == nlen`, but the mismatch edges reach it with `j < nlen` (the loop guard)
// and the normal exit with `j == nlen`. When the branch outcome is PROVABLE for
// an incoming edge, that edge can go straight to the proven successor.
//
// Two independent sources of proof, and the second is what makes this pay:
//
//   SCEV        the phi's per-edge value plus that value's range decides the
//               compare outright.
//   DOMINATORS  SCEV cannot bound a multi-exit loop's IV by a symbolic limit
//               (strfind's `&&` early-break leaves the trip count Unknown, so
//               the range is [0,INT_MAX]). The per-edge fact `j<nlen` /
//               `j>=nlen` is CONTROL FLOW rather than a value range, so it is
//               recovered by walking the predecessor's dominators for a guard on
//               the same value and combining its predicate with B's.
//
// Runs PRE-SSA-destruction, so a threaded edge never gets a `phi.split` copy
// block -- those pads are what inflate the block set.
//
// WHAT THIS PASS DOES NOT DO: it BYPASSES B, it never DUPLICATES it. That forces two restrictions which
// together decline most real candidates:
//
//   * the retarget destination must be phi-free (adding a predecessor to a
//     block with phis would need an incoming value), and
//   * B must define nothing the bypassed path still needs (`bypassLosesDef`) --
//     so a dispatch block that merely LOADS something the successors read is
//     immediately out.
//
// Both dissolve if the block is cloned onto the threaded edge instead, which is
// what LLVM's JumpThreading and GCC's tree-ssa-threadedge do. A state machine's
// dispatch is exactly this shape, and gcc removes the state variable entirely
// (fsm_thread.h).

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

// Returns the number of edges threaded. Gated on PHORM_SCEV + PHORM_JUMP_THREAD
// (both default ON). CFG-STRUCTURE change: the caller must invalidate.
//
// Pre: Loop + Dominance + ScalarEvolution are obtainable from `am`; the function
// pulls them itself. Strict SSA must hold (it reads phis directly).
size_t threadCorrelatedMerges(CFG& cfg, AnalysisManager& am);

// PATH threading, the bypass without the restrictions above. From an edge P->B it
// evaluates forward through a chain of blocks with what P's edge knows -- constants
// through copies, phis resolved on the entry edge, CMP/TEST/SETcc/Jcc, and
// NON-NULL for a pointer dereferenced in P or a block dominating it -- and routes
// P straight to the first block the chain cannot decide. The target may have phis
// (they take the path's translated values) and the chain may define values, as long
// as no use of one is reachable from the target around its def.
//
// The rotated `while (itr != stop)` walk is the motivating shape: the end test
// runs on back edges whose node was just dereferenced, and gcc tests it only on
// the edge that can end the walk.
// PHORM_JUMP_THREAD_PATHS, default ON. CFG-STRUCTURE change: invalidates as it goes.
// `splitMerges`: a merge EVERY predecessor decides may be copied up to jump-thread-dup-max-split
// (the late slot only: earlier, such a diamond is still if-conversion's and the vectorizers' --
// copied, an SLP tree over its select becomes control flow).
size_t threadKnownPaths(CFG& cfg, AnalysisManager& am, bool splitMerges);

// Both threaders, in order, invalidating between them: the one entry point for a
// pipeline slot.
size_t threadJumps(CFG& cfg, AnalysisManager& am, bool splitMerges);

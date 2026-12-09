#pragma once

// ============================================================================
// Loop unswitching -- hoist a LOOP-INVARIANT branch out of its loop.
// ============================================================================
//
//   while (c) { if (INV) A else B }   ->   if (INV) while (c) A else while (c) B
//
// WHY IT EXISTS HERE. A bounds-checked container read runs at 1.6x the unchecked one,
// and what is left in the loop is `len()`'s NULL TEST plus the header load it guards.
// The load is
// loop-invariant but sits in a block reached only when `ptr != null`, so it does not
// dominate every loop exit and LICM correctly refuses to speculate it -- a load can
// fault. Unswitching is the transform that fixes that class: move the invariant TEST
// out, and the load it guards becomes unconditional inside the true-side loop, where
// ordinary LICM can then hoist it.
//
// THE WALK IS QUERY-ONLY AND THE SURGERY RUNS AFTER IT -- not a stylistic choice: the
// scan stands on the loop and dominance results, and the first edit invalidates them. So
// ONE candidate is chosen per invocation, and INNERMOST wins: per-iteration cost lives in
// the innermost loop, while cloning an outer one doubles the code and hoists nothing per
// element (3496 -> 4057 us when an outer candidate is taken first). The pipeline re-runs the pass, so a
// second guard is taken on the next round against fresh analyses.
//
// The clone reuses `cloneBodyRegionCopy` (cfg_edit.h) rather than growing a second loop
// cloner -- it duplicates a region, gives every def a fresh name, retargets intra-region
// branches and deliberately leaves region-exit edges to its caller. It also SKIPS the
// header's phis, because unroll copies are straight-line, so this pass builds the clone
// header's phis itself with incomings from the dispatch block and the clone's latch.
//
// Duplicating a loop gives every value defined inside it TWO definitions, so a use after
// the loop must read a phi merging them. LLVM gets that for free from LCSSA, where such
// a value already has a single-operand exit phi and unswitching just adds an incoming
// (formLCSSA, SimpleLoopUnswitch.cpp:525). Nothing here maintains LCSSA, so the merge
// phi is built and the outside uses rewritten in one step.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

// Unswitch at most ONE invariant guard per call. Returns 1 when the CFG was rewritten,
// which the caller must treat as an analysis invalidation, and 0 when nothing matched.
size_t unswitchInvariantGuards(CFG& cfg, AnalysisManager& am);

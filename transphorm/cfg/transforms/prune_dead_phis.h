#pragma once

// ============================================================================
// Prune dead phis.
// ============================================================================
//
// Cytron's basic SSA construction places a phi at every IDF block of a
// variable's def-set, including paths along which the variable is
// never used downstream. Those "dead" phis are correct (their inputs
// flow through and the merge is consistent) but they bloat the IR and
// inflate the interference graph. This pass removes them.
//
// Algorithm: iterative DCE specialized to PHI instructions.
//   1. Compute use-count[v] for every vreg.
//   2. For each PHI, if use-count[rd] == 0, mark the phi for removal.
//      Decrement use-count for each of the phi's inputs (the phi
//      "consumed" them; without the phi, the inputs no longer count
//      this as a use).
//   3. Repeat until no more phis are removed.
//
// Cascading: removing a phi P may drop the use-count of another phi Q
// that fed into P. If Q's def now has zero uses, Q becomes dead too.
//
// After this pass:
//   - Every remaining PHI has its def used by at least one
//     downstream instruction (or another live PHI).
//   - validateSsa(cfg) still passes — pruning preserves the SSA shape.
//   - Re-running SsaConstructor on pruned IR is a NO-OP at the phi
//     count level.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class PruneDeadPhis {
public:
    bool run(CFG& cfg, AnalysisManager& am);

    uint32_t numRemoved() const { return numRemoved_; }

private:
    uint32_t numRemoved_ = 0;
};


#pragma once

// ============================================================================
// CSSA (Conventional SSA) isolation — runs BEFORE register allocation.
// ============================================================================
//
// Transforms every phi into "conventional" form: for `a = phi(s1, ..., sn)`
// with `callArgs[i]` flowing from `block->predecessors[i]`, allocate a fresh
// vreg `ci`, insert `ci = si` at the end of predecessor i (before its
// terminator), and rewrite the phi to `a = phi(c1, ..., cn)`.
//
// Why: the chordal register colorer is sound only on a chordal interference
// graph, which holds for STRICT SSA. Doing phi destruction *before* coloring
// (to fix the naive-destruction lost-copy hazard) breaks that — the destroyed
// IR has multiple defs per name and the IG is no longer chordal. CSSA
// isolation gives us the best of both: the IR stays strictly SSA (each `ci`
// has one def; `a` keeps its single def via the phi), so coloring is sound,
// while making the *post-coloring* phi destruction trivial.
//
// How it makes destruction trivial: each `ci` is live only between its
// def at the predecessor's exit and the phi at the successor's head — it
// can't interfere with `a` (which is defined by the phi and live after it)
// or with another phi's `cj` on the same edge (those are fresh, distinct,
// never sources). So the phi's congruence class `{a, c1, ..., cn}` is
// interference-free; the biased colorer assigns the whole class one
// register; and after phi destruction the per-edge moves are self-copies
// that copy elimination drops. The remaining `ci = si` copies likewise
// fold away when `si` doesn't interfere with `a` (the common case); when
// it does, exactly one `ci = si` copy survives — which is precisely the
// copy that breaks the `si`/`a` interference. (By default the isolation is
// minimal instead of maximal: Boissinot's interference-driven rule copies
// only an operand that needs it; see cssa_isolate.cpp.)
//
// Critical edges: a fresh-vreg copy placed on a critical edge runs for all
// of the predecessor's successors, but `ci` is dead on the others -- just a
// wasted MOV that copy elimination / peephole removes.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>


// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class CssaIsolate {
public:
    bool run(CFG& cfg, AnalysisManager& am);

    uint32_t numCopiesInserted() const { return numCopiesInserted_; }
    // Per-(phi,pred) isolations the interference-driven rule elided
    // (vs. the maximal "always copy"). 0 when that rule is off
    // (maximal path).
    uint32_t numCopiesSkipped() const { return numCopiesSkipped_; }
    // Whether some isolation copy went on a split edge: the CFG changed, not only
    // instructions.
    bool splitEdges() const { return splitEdges_; }

private:
    uint32_t numCopiesInserted_ = 0;
    uint32_t numCopiesSkipped_ = 0;
    bool splitEdges_ = false;
};


#pragma once

// ============================================================================
// Dominance Analysis for IRGen CFG
// ============================================================================
//
// Computes dominator tree and dominance frontier.
// A block D dominates block B if every path from entry to B goes through D.
//
// Key queries provided:
// - dominates(A, B): does block A dominate block B?
// - strictlyDominates(A, B): A dominates B and A != B
// - nearestCommonDominator(A, B): find NCD in dominator tree

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


class DominanceAnalysis : public Analysis<void> {
public:
    // Depends only on CFG edges → survives instruction-only mutations.
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg;
    const char* name() const override { return "Dominance"; }

    static std::vector<DependencyRunner> dependencies() {
        return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
    }

    void run(CFG& cfg, AnalysisManager& am) override;

    // Query: does A dominate B?
    //
    // Dom-tree interval containment: O(1), allocation-free, two ints per block instead
    // of a per-block n-bit set. See the `domPre` / `domPost` comment in cfg.h for the
    // numbering and for the two sentinel states this must keep honouring (unreachable,
    // and reachable-without-an-idom).
    static bool dominates(const CFGBlock* a, const CFGBlock* b) {
        if (!a || !b) return false;
        return a->domPre <= b->domPre && b->domPost <= a->domPost;
    }

    // Query: does A strictly dominate B? (A dominates B and A != B)
    static bool strictlyDominates(const CFGBlock* a, const CFGBlock* b) {
        return a != b && dominates(a, b);
    }

    // Query: nearest common dominator of A and B
    static CFGBlock* nearestCommonDominator(CFG& cfg, CFGBlock* a, CFGBlock* b) {
        if (!a || !b) return nullptr;

        // Walk up dominator tree from a, marking visited
        BitVector visited(cfg.numBlocks());
        CFGBlock* curr = a;
        while (curr) {
            visited.set(curr->id);
            curr = curr->idom;
        }

        // Walk up from b until we hit a visited block
        curr = b;
        while (curr) {
            if (visited.test(curr->id)) {
                return curr;
            }
            curr = curr->idom;
        }

        return cfg.entry;  // Should always find something
    }

    // Compute the iterated dominance frontier of a set of blocks.
    //
    // Given `defBlocks` (the set of blocks where some variable is defined),
    // returns the set of blocks where phi nodes must be placed for that
    // variable in SSA form. Algorithm: Cytron-Ferrante-Rosen-Wegman-Zadeck
    // (TOPLAS 1991), §5.1 — worklist-based closure of dominanceFrontier
    // over defBlocks.
    //
    // Per-block `dominanceFrontier` must already be populated (i.e.
    // DominanceAnalysis::run has executed). The CFG argument is used only
    // to size bitvectors and look up block-id ↔ block-pointer; the
    // analysis itself reads off per-block state.
    //
    // The result includes any defBlock that is in another defBlock's
    // iterated DF — the phi-placement variant of IDF (often written
    // IDF+(S)). Standard for Cytron-style SSA construction.
    static BitVector iteratedDominanceFrontier(const CFG& cfg,
                                               const BitVector& defBlocks);

private:
    void computeDominanceFrontier(CFG& cfg);
};


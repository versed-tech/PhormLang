#pragma once

// ============================================================================
// Post-Dominance Analysis -- the dual of DominanceAnalysis
// ============================================================================
//
// A post-dominates B iff every path from B to a function exit (a return /
// no-successor block) passes through A. This is exactly dominance computed on
// the REVERSED CFG (forward edge u->v becomes v->u) rooted at a synthetic exit
// V that all real exit blocks flow into -- V handles multiple returns (a block
// whose paths diverge to two different returns is post-dominated only by V, i.e.
// by no real block).
//
// Same Cooper-Harvey-Kennedy immediate-dominator algorithm as DominanceAnalysis,
// but the meet runs over a block's forward SUCCESSORS (its reversed
// predecessors) instead of its predecessors. Results land in
// CFGBlock::postDomPre / postDomPost / postIdom (see cfg.h).
//
// Consumer: cross-block DSE -- a store is dead if a MustAlias store
// post-dominates it with no may-aliasing read on any intervening path.

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

class PostDominanceAnalysis : public Analysis<void> {
public:
    // Depends only on CFG edges -> survives instruction-only mutations.
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg;
    const char* name() const override { return "PostDominance"; }

    static std::vector<DependencyRunner> dependencies() {
        return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
    }

    void run(CFG& cfg, AnalysisManager& am) override;

    // Does A post-dominate B? (every path from B to an exit passes through A)
    // Post-dom tree interval containment -- O(1), allocation-free, two ints per block
    // instead of a per-block n-bit set. See cfg.h for the numbering and sentinels.
    static bool postDominates(const CFGBlock* a, const CFGBlock* b) {
        if (!a || !b) return false;
        return a->postDomPre <= b->postDomPre && b->postDomPost <= a->postDomPost;
    }
    static bool strictlyPostDominates(const CFGBlock* a, const CFGBlock* b) {
        return a != b && postDominates(a, b);
    }
};

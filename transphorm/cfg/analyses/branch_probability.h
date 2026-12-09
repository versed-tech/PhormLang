#pragma once

// ============================================================================
// Branch Probability Analysis (BFI Layer 1)
// ============================================================================
//
// Assigns each CFG out-edge a static probability in [0,1] (a block's out-edges
// sum to 1.0), with NO profile data -- the Ball & Larus "Branch Prediction for
// Free" (PLDI 1993) static heuristics that LLVM's BranchProbabilityInfo uses as
// its no-profile fallback. Stored on `CFGBlock::succProb` (parallel to
// `successors`). This is Layer 1 of the 3-layer code-placement stack:
// probabilities -> BlockFrequency -> consumers (spill placement, block layout,
// tail-dup gating).
//
// Depends only on CFG edges + loop structure (via LoopAnalysis/DominanceAnalysis)
// -> kAffectedBy = Cfg (survives instruction-only mutations, like LoopAnalysis).
//
// The heuristics are individually gated (PHORM_BP_*) so each can be tested for
// whether it actually moves Phorm's code -- the plain loop-heuristic argmax is
// INERT for a greedy trace, so "a heuristic exists" is not "a heuristic helps". The load-bearing one for the grounded consumers (spill
// placement + scan-loop layout) is bp-scan-exit (see the .cpp).

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

class BranchProbabilityAnalysis : public Analysis<void> {
public:
    // Edges + loop structure only; an instruction-only edit doesn't change
    // control-flow probabilities.
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg;
    const char* name() const override { return "BranchProbability"; }

    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    // Probability of the edge from->to, in [0,1]. O(out-degree). Returns a
    // uniform 1/out-degree if the analysis hasn't populated `from` (defensive).
    static double edgeProb(const CFGBlock* from, const CFGBlock* to);
};

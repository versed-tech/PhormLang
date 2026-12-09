#pragma once

// ============================================================================
// SSA copy coalescing.
// ============================================================================
//
// Identifies COPY / MOV_RR pairs that can be safely merged: the source
// and destination register can share the same physreg, eliminating the
// move instruction. Biased coloring already gives copy-related
// pairs the same color where it can; this pass catches the residual
// cases the bias missed.
//
// Tests applied per copy candidate (u, v):
//   - INTERFERENCE: if u and v interfere, coalescing is impossible.
//   - BRIGGS (conservative): u and v can be merged if the merged node
//     has fewer than k neighbors of degree ≥ k. This guarantees the
//     merge never increases register pressure beyond what greedy
//     coloring can handle. Briggs §3.2.
//   - GEORGE (more aggressive, used when one operand is precolored):
//     merge is safe if every neighbor of the non-precolored operand
//     either (a) interferes with the precolored operand, or (b) has
//     degree < k. George-Appel Fig 7.
//
// Produces DECISIONS, not IR rewrites. RegRewrite deliberately does
// **not** apply `coalescedPairs()` (forcing a merge after coloring can
// break the assignment). Production relies on biased coloring +
// RegRewrite's post-rewrite self-move sweep instead.
//
// The Coalescer is **OFF by default** (`run-coalescer` / `PHORM_RUN_COALESCER`).
// Opt-in only, for experiments: since its decisions are not applied,
// building its two O(n^2) IFGs is pure compile cost with zero codegen effect.
//
//
// ----- Per class -----
//
// Coalescing is per register class (GPR / XMM): a COPY between vregs
// of different classes is never coalesceable (they live in different
// register files). The pass builds two interference graphs (or accepts
// the existing ones from coloring) and processes each class separately.
//
// ----- Iterated coalescing -----
//
// True iterated coalescing applies Briggs/George until a fixed point,
// re-evaluating after each merge because merging changes the graph's
// degree counts. This pass is single-pass -- it applies the tests
// to the ORIGINAL graph for each candidate without rebuilding.

#include <transphorm/cfg/analyses/interference_graph.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <utility>
#include <vector>


// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class Coalescer {
public:
    Coalescer(uint32_t k_gpr, uint32_t k_xmm)
        : k_gpr_(k_gpr), k_xmm_(k_xmm) {}

    bool run(CFG& cfg, AnalysisManager& am);

    // (canonical, merged_away) pairs. After coalescing decisions are
    // applied, every use/def of `merged_away` becomes a use/def of
    // `canonical`. Canonical is always the smaller vreg by convention.
    const std::vector<std::pair<VReg, VReg>>& coalescedPairs() const {
        return coalesced_;
    }

    uint32_t numCandidates() const { return numCandidates_; }
    uint32_t numCoalesced()  const { return numCoalesced_; }
    uint32_t numInterfering() const { return numInterfering_; }
    uint32_t numBriggsRejected() const { return numBriggsRejected_; }

private:
    uint32_t k_gpr_;
    uint32_t k_xmm_;
    uint32_t numCandidates_ = 0;
    uint32_t numCoalesced_ = 0;
    uint32_t numInterfering_ = 0;
    uint32_t numBriggsRejected_ = 0;
    std::vector<std::pair<VReg, VReg>> coalesced_;

    bool briggsSafe(const InterferenceGraph& g, VReg u, VReg v,
                    uint32_t k) const;
};


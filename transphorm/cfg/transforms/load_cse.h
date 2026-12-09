#pragma once

// ============================================================================
// Load-CSE -- redundant-load elimination over MemorySSA
// ============================================================================
//
// Two loads of the SAME location
// (alias() == MustAlias: same root + exact offset/size, both precise) with the
// SAME clobbering MemoryAccess read the same value -- no may-aliasing store
// happened between them. So a load that a prior, MustAlias, same-clobber load
// DOMINATES is redundant: rewrite it to a register copy from that load's result
// (the downstream CopyProp + DCE then collapse the copy away). The load -- a
// memory access -- is gone.
//
// Scope: GPR loads (`MOV_RM`) only, and only when a single group member
// dominates every other (the common same-block / dominator-block case); FP
// loads and incomparable-branch chains are not handled.

#include <transphorm/cfg/analysis.h>

class LoadCSE : public TransformBase {
public:
    const char* name() const override { return "LoadCSE"; }
    // Eliminates a redundant load outright, renaming its result to the
    // dominating load's.
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};

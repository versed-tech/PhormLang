#pragma once

// ============================================================================
// Common Subexpression Elimination (CSE) for IRGen2 Register-Based IR
// ============================================================================
//
// Reuses previously computed expressions instead of recomputing them.
//
// When an expression is available at a point and the same expression
// is computed again, replace the computation with a copy from the
// previous result.
//
// Example:
//   v3 = v1 + v2
//   ...             // v1 and v2 not redefined
//   v5 = v1 + v2   // Redundant — replace with: COPY v5, v3
//
// Dependencies: ReachabilityAnalysis (via AvailableExprsAnalysis)

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


class CommonSubexprElimination : public TransformBase {
public:
    const char* name() const override { return "CSE"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

    // SSA form: a redundant computation is deleted and its uses renamed to the survivor
    // (applyUseRenames). Before SSA a vreg may be redefined -- and a
    // parameter has a def no instruction shows -- so there it becomes `copy def, survivor`.
    bool renameInSsa_ = false;
};

// The same pass for the SSA pipeline, where every vreg has exactly one def.
class SsaCommonSubexprElimination : public CommonSubexprElimination {
public:
    SsaCommonSubexprElimination() { renameInSsa_ = true; }
};


#pragma once

// ============================================================================
// Reachability Analysis for IRGen CFG
// ============================================================================
//
// Marks blocks as reachable from the entry point.
// This is a foundation analysis used by other passes.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


class ReachabilityAnalysis : public Analysis<void> {
public:
    // Depends only on CFG edges → survives instruction-only mutations.
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg;
    const char* name() const override { return "Reachability"; }

    void run(CFG& cfg, AnalysisManager& am) override;

    // No dependencies
    static std::vector<DependencyRunner> dependencies() {
        return {};
    }
};


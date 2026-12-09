#pragma once

#include <transphorm/cfg/analysis_id.h>

#include <any>
#include <cstdint>

struct CFG;
class AnalysisManager;

// ============================================================================
// Analysis descriptor table -- the data-keyed side of the AnalysisManager.
// One row per AnalysisId: what the analysis is
// affected by, and a `compute` that runs it (its dependencies first, then the
// analysis) and returns the result type-erased as std::any (empty for void
// analyses).
//
// This lets the manager run an analysis given only its AnalysisId -- no template
// parameter -- which is what a non-template `ensure(AnalysisId)` needs. The table lives in analysis_registry.cpp, the one TU
// that can include every analysis header (analysis.h cannot: the analysis headers
// include IT).
// ============================================================================

struct AnalysisDesc {
    AnalysisId id;
    uint32_t   affectedBy;                       // ChangeKind mask (mirrors kAffectedBy)
    std::any (*compute)(CFG&, AnalysisManager&);  // stateless -> plain fn pointer
};

// O(1) lookup, indexed by AnalysisId ordinal (table built in enum order).
const AnalysisDesc& analysisDesc(AnalysisId id);

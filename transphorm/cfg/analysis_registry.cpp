#include <transphorm/cfg/analysis_registry.h>

#include <transphorm/cfg/analyses/available_exprs.h>
#include <transphorm/cfg/analyses/block_frequency.h>
#include <transphorm/cfg/analyses/branch_probability.h>
#include <transphorm/cfg/analyses/definite_assignment.h>
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/escape.h>
#include <transphorm/cfg/analyses/induction_vars.h>
#include <transphorm/cfg/analyses/interference_graph.h>
#include <transphorm/cfg/analyses/live_ranges.h>
#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analyses/next_use_distance.h>
#include <transphorm/cfg/analyses/null_check.h>
#include <transphorm/cfg/analyses/post_dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/analyses/region_map.h>
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analyses/unreachable.h>
#include <transphorm/cfg/analysis.h>                       // AnalysisManager, AnalysisAffectedBy

#include <type_traits>

// The data-keyed compute for one analysis: run its declared dependencies, then
// the analysis itself, returning the result type-erased (empty std::any for a
// void analysis). Stateless -> each instantiation is a plain function pointer,
// so the manager can drive an analysis from an AnalysisId alone.
template <class T>
static std::any computeAnalysis(CFG& cfg, AnalysisManager& am) {
    for (auto depFactory : T::dependencies())
        depFactory(am, cfg);
    T analysis;
    if constexpr (std::is_void_v<typename T::ResultType>) {
        analysis.run(cfg, am);
        return std::any{};                       // computed marker
    } else {
        return std::any{ analysis.runAnalysis(cfg, am) };
    }
}

#define ANALYSIS_ROW(Cls, Id) \
    { AnalysisId::Id, AnalysisAffectedBy<Cls>::value, &computeAnalysis<Cls> },

const AnalysisDesc& analysisDesc(AnalysisId id) {
    // Rows in AnalysisId enum order -- indexed by ordinal.
    static const AnalysisDesc kTable[] = {
        ANALYSIS_ROW(ReachabilityAnalysis,        Reachability)
        ANALYSIS_ROW(DominanceAnalysis,           Dominance)
        ANALYSIS_ROW(PostDominanceAnalysis,       PostDominance)
        ANALYSIS_ROW(LoopAnalysis,                Loops)
        ANALYSIS_ROW(SsaLivenessAnalysis,         SsaLiveness)
        ANALYSIS_ROW(LivenessAnalysis,            Liveness)
        ANALYSIS_ROW(GprInterferenceAnalysis,     GprInterference)
        ANALYSIS_ROW(XmmInterferenceAnalysis,     XmmInterference)
        ANALYSIS_ROW(MaskInterferenceAnalysis,    MaskInterference)
        ANALYSIS_ROW(RegionMapAnalysis,           RegionMap)
        ANALYSIS_ROW(ScalarEvolutionAnalysis,     ScalarEvolution)
        ANALYSIS_ROW(ReachingDefsAnalysis,        ReachingDefs)
        ANALYSIS_ROW(AvailableExprsAnalysis,      AvailableExprs)
        ANALYSIS_ROW(EscapeAnalysis,              Escape)
        ANALYSIS_ROW(MemorySSAAnalysis,           MemorySSA)
        ANALYSIS_ROW(UnreachableCodeAnalysis,     Unreachable)
        ANALYSIS_ROW(DefiniteAssignmentAnalysis,  DefiniteAssignment)
        ANALYSIS_ROW(NullPointerAnalysis,         NullPointer)
        ANALYSIS_ROW(InductionVarAnalysis,        InductionVar)
        ANALYSIS_ROW(LiveRangesAnalysis,          LiveRanges)
        ANALYSIS_ROW(NextUseDistanceAnalysis,     NextUseDistance)
        ANALYSIS_ROW(BranchProbabilityAnalysis,   BranchProbability)
        ANALYSIS_ROW(BlockFrequencyAnalysis,      BlockFrequency)
    };
    static_assert(sizeof(kTable) / sizeof(kTable[0]) == static_cast<size_t>(AnalysisId::Count),
                  "analysisDesc table must have one row per AnalysisId, in enum order");
    return kTable[static_cast<size_t>(id)];
}

#undef ANALYSIS_ROW

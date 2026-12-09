#pragma once

#include <cstdint>

// ============================================================================
// AnalysisId -- stable identity for each CFG analysis, and the central
// T -> AnalysisId map.
// ============================================================================
//
// Naming each analysis with an enum value lets the AnalysisManager key its cache
// and invalidation off DATA instead of C++ template/RTTI machinery
// (`std::type_index(typeid(T))`) -- introspectable and printable.
//
// The map is CENTRAL (trait specializations here, over forward-declared analysis
// classes) rather than a `kAnalysisId` member scattered across ~20 analysis
// headers: one auditable identity table, the analysis-side mirror of the pass
// registry's PASS_LIST. The primary template is intentionally left undefined, so
// a `getResult<T>` for an unregistered analysis is a compile error, not a silent
// mis-key.

enum class AnalysisId : uint16_t {
    Reachability,
    Dominance,
    PostDominance,
    Loops,
    SsaLiveness,
    Liveness,            // legacy linear-scan allocator liveness
    GprInterference,
    XmmInterference,
    MaskInterference,
    RegionMap,
    ScalarEvolution,
    ReachingDefs,
    AvailableExprs,
    Escape,
    MemorySSA,
    Unreachable,
    DefiniteAssignment,
    NullPointer,
    InductionVar,
    LiveRanges,
    NextUseDistance,
    BranchProbability,
    BlockFrequency,
    Count
};

// Forward declarations of every AnalysisManager-registered analysis (all global
// per the codebase's no-namespace convention). Incomplete types suffice: the
// trait below maps a type to an enum value without touching any member.
class ReachabilityAnalysis;
class DominanceAnalysis;
class PostDominanceAnalysis;
class LoopAnalysis;
class SsaLivenessAnalysis;
class LivenessAnalysis;
class GprInterferenceAnalysis;
class XmmInterferenceAnalysis;
class MaskInterferenceAnalysis;
class RegionMapAnalysis;
class ScalarEvolutionAnalysis;
class ReachingDefsAnalysis;
class AvailableExprsAnalysis;
class EscapeAnalysis;
class MemorySSAAnalysis;
class UnreachableCodeAnalysis;
class DefiniteAssignmentAnalysis;
class NullPointerAnalysis;
class InductionVarAnalysis;
class LiveRangesAnalysis;
class NextUseDistanceAnalysis;
class BranchProbabilityAnalysis;
class BlockFrequencyAnalysis;

// The identity table: T -> AnalysisId. Primary left undefined on purpose.
template <class T> struct AnalysisIdOf;

#define ANALYSIS_ID(Cls, Id) \
    template <> struct AnalysisIdOf<Cls> { static constexpr AnalysisId value = AnalysisId::Id; };

ANALYSIS_ID(ReachabilityAnalysis,        Reachability)
ANALYSIS_ID(DominanceAnalysis,           Dominance)
ANALYSIS_ID(PostDominanceAnalysis,       PostDominance)
ANALYSIS_ID(LoopAnalysis,                Loops)
ANALYSIS_ID(SsaLivenessAnalysis,         SsaLiveness)
ANALYSIS_ID(LivenessAnalysis,            Liveness)
ANALYSIS_ID(GprInterferenceAnalysis,     GprInterference)
ANALYSIS_ID(XmmInterferenceAnalysis,     XmmInterference)
ANALYSIS_ID(MaskInterferenceAnalysis,    MaskInterference)
ANALYSIS_ID(RegionMapAnalysis,           RegionMap)
ANALYSIS_ID(ScalarEvolutionAnalysis,     ScalarEvolution)
ANALYSIS_ID(ReachingDefsAnalysis,        ReachingDefs)
ANALYSIS_ID(AvailableExprsAnalysis,      AvailableExprs)
ANALYSIS_ID(EscapeAnalysis,              Escape)
ANALYSIS_ID(MemorySSAAnalysis,           MemorySSA)
ANALYSIS_ID(UnreachableCodeAnalysis,     Unreachable)
ANALYSIS_ID(DefiniteAssignmentAnalysis,  DefiniteAssignment)
ANALYSIS_ID(NullPointerAnalysis,         NullPointer)
ANALYSIS_ID(InductionVarAnalysis,        InductionVar)
ANALYSIS_ID(LiveRangesAnalysis,          LiveRanges)
ANALYSIS_ID(NextUseDistanceAnalysis,     NextUseDistance)
ANALYSIS_ID(BranchProbabilityAnalysis,   BranchProbability)
ANALYSIS_ID(BlockFrequencyAnalysis,      BlockFrequency)

#undef ANALYSIS_ID

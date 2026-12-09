#pragma once

// ============================================================================
// Copy Propagation for IRGen2 Register-Based IR
// ============================================================================
//
// Replaces uses of variables with their source when the variable was assigned
// from another variable via a COPY instruction.
//
// Example:
//   COPY v2, v1       // v2 = v1
//   ADD_RR v2, v3     // v2 = v2 + v3
//   -->
//   COPY v2, v1
//   ADD_RR v1, v3     // v2's use replaced with v1 (if v2 not used elsewhere)
//
// This enables further optimizations:
// - Dead code elimination can remove the COPY if v2 is no longer used
// - Better register allocation by reducing variable lifetimes
//
// Dependencies: ReachabilityAnalysis, ReachingDefsAnalysis

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <optional>

struct CopyPropCallIndex;
struct CopyPropCopyInfo;
struct CopyPropLiveIndex;
struct CopyPropRun;

class CopyPropagation : public TransformBase {
public:
    const char* name() const override { return "CopyProp"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

private:
    // Phase of run(): walk one block, rewriting uses and tracking its local copies
    void propagateBlock(CopyPropRun& r, CFGBlock* block);
    // Phase of run(): the VReg a use should be rewritten to (NO_REG for none)
    VReg findReplacement(CopyPropRun& r, CFGBlock* block, size_t instrIdx, Instruction& instr,
                         VReg use, VRegToVReg& localCopies, CopyPropCopyInfo& info);
    // Phase of run(): apply one rewrite, subject to the bisect handles
    void rewriteUse(CopyPropRun& r, CFGBlock* block, size_t instrIdx, Instruction& instr,
                    VReg use, VReg replacement, const CopyPropCopyInfo& info);

    // Check if a variable is redefined between a definition point and a use point
    bool isRedefinedBetween(const struct ReachingDefsResult& rda,
                           CopyPropCallIndex& calls,
                           CopyPropLiveIndex& live,
                           const struct Definition* def,
                           CFGBlock* useBlock,
                           size_t useInstrIdx,
                           VReg varId);
};


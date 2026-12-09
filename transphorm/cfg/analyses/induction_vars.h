#pragma once

// ============================================================================
// Induction Variable Analysis for IRGen2 Register-Based IR
// ============================================================================
//
// Identifies induction variables in loops.
//
// Basic Induction Variable (BIV):
//   A register modified by adding/subtracting a constant each iteration.
//   Example: ADD_RI rd, 1 (i = i + 1)
//
// Derived Induction Variable (DIV):
//   A register that is a linear function of a basic IV.
//   Example: IMUL_RI rd, 4 (j = i * 4), SHL_RI rd, 2 (j = i << 2)
//
// Dependencies: ReachabilityAnalysis, LoopAnalysis

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <vector>
#include <unordered_map>


struct InductionVar {
    VReg varId;             // The register
    bool isBasic;           // True if basic IV, false if derived

    // For basic IVs:
    int64_t stepValue;      // Amount added each iteration (can be negative)
    CFGBlock* defBlock;     // Block where the increment happens
    size_t defInstrIdx;     // Instruction index of increment

    // For derived IVs:
    VReg basicVarId;        // The basic IV this derives from
    int64_t multiplier;     // j = basicIV * multiplier + offset
    int64_t offset;

    InductionVar()
        : varId(NO_REG), isBasic(true), stepValue(0),
          defBlock(nullptr), defInstrIdx(0),
          basicVarId(NO_REG), multiplier(1), offset(0) {}
};

class InductionVarAnalysis : public Analysis<void> {
public:
    const char* name() const override { return "InductionVars"; }

    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    const std::vector<InductionVar>& getLoopIVs(LoopInfo* loop) const;
    const InductionVar* getBasicIV(LoopInfo* loop, VReg varId) const;
    const InductionVar* getIV(LoopInfo* loop, VReg varId) const;
    std::vector<const InductionVar*> getAllBasicIVs(LoopInfo* loop) const;

private:
    std::unordered_map<LoopInfo*, std::vector<InductionVar>> loopIVs_;

    void analyzeLoop(LoopInfo* loop);
    void findBasicIVs(LoopInfo* loop, std::vector<InductionVar>& ivs);
    void findDerivedIVs(LoopInfo* loop, std::vector<InductionVar>& ivs);
    bool isIncrementPattern(const Instruction& instr, VReg varId, int64_t& step);
};


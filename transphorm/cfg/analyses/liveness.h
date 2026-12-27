#pragma once

// ============================================================================
// Liveness Analysis for IRGen2 CFG
// ============================================================================
//
// Determines which virtual registers are live (will be used before redefined)
// at each program point. Uses backward dataflow analysis with gen/kill sets.
//
// Equations:
//   liveOut[B] = Union(liveIn[S]) for all successors S of B
//   liveIn[B] = gen[B] | (liveOut[B] - kill[B])
//
// Where:
//   gen[B] = registers used in B before being defined in B
//   kill[B] = registers defined in B

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <functional>
#include <vector>

// The register events gen and kill are read from, in block order from instruction `from`: for
// each instruction its explicit uses, implicit uses, def and implicit defs, as (reg,
// isDef), registers below `numVars` only. Gen is a use before any def of that register in
// the block; kill, a def.
void forEachLivenessEvent(const BasicBlock& bb, size_t from, size_t numVars,
                          const std::function<void(VReg, bool)>& fn);

// The same events for ONE instruction, in the same order: what forEachLivenessEvent emits
// for each instruction it walks, for a caller indexing them by position.
void forEachLivenessEventAt(const Instruction& instr, size_t numVars,
                            const std::function<void(VReg, bool)>& fn);

// LivenessAnalysis's answer to the one question DCE asks of it: which virtual registers
// a block DEFINES are live out of that block. Computing whole live-out sets is
// quadratic whenever values stay live across a large function (the sets themselves
// grow with it), dense or sparse; this question is not. See computeLiveOwnDefs for
// how each register is decided. `byBlock` is indexed by block id, each register once.
struct LiveOwnDefs {
    size_t numVars = 0;                   // computeMaxVReg, as the dense analysis sizes it
    std::vector<VRegList> byBlock;
};
LiveOwnDefs computeLiveOwnDefs(CFG& cfg, AnalysisManager& am);

// PHORM_VERIFY: throws unless `s` agrees with LivenessAnalysis's live-out set for every
// virtual register a reachable block defines. Runs the dense analysis.
void checkLiveOwnDefs(CFG& cfg, AnalysisManager& am, const LiveOwnDefs& s);


class LivenessAnalysis : public Analysis<void> {
public:
    const char* name() const override { return "Liveness"; }

    // Depends on reachability
    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    // Query interface
    static bool isLiveAtEntry(const CFGBlock* block, size_t vreg) {
        return block->liveIn.test(vreg);
    }

    static bool isLiveAtExit(const CFGBlock* block, size_t vreg) {
        return block->liveOut.test(vreg);
    }

    static const CompactVRegSet& liveIn(const CFGBlock* block) { return block->liveIn; }
    static const CompactVRegSet& liveOut(const CFGBlock* block) { return block->liveOut; }

    // Is `v` live just before instruction `idx` of `block`? The first event for `v` from
    // there decides -- a use is live, a def dead -- and none defers to the live-out.
    static bool isLiveBefore(const CFGBlock* block, size_t idx, VReg v);
};


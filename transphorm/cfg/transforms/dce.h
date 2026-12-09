#pragma once

// ============================================================================
// Dead Code Elimination (DCE) for IRGen2 Register-Based IR
// ============================================================================
//
// Removes instructions whose results are never used.
//
// An instruction can be eliminated if:
// 1. It defines a register (has a def)
// 2. The defined register is not live after the instruction
// 3. The instruction has no side effects
//
// Liveness: LivenessAnalysis's answer for each block's own defs (computeLiveOwnDefs),
// rather than its blocks x variables bitvectors, which would make DCE quadratic in the
// function. Dependencies: ReachabilityAnalysis.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <vector>

// The live set of DCE's backward walk over one block: a vreg is live iff its stamp is
// the current epoch, so starting a block is one increment instead of clearing (or
// copying) a numVars-wide row. Registers at or above `numVars` are never live, as in a
// BitVector of that size.
struct DceLiveSet {
    std::vector<uint32_t> stamp;
    uint32_t epoch = 0;
    explicit DceLiveSet(size_t numVars) : stamp(numVars, 0) {}
    void startBlock() { ++epoch; }
    bool test(VReg v) const;
    void set(VReg v);
    void clear(VReg v);
};

class DeadCodeElimination : public TransformBase {
public:
    const char* name() const override { return "DCE"; }
    // Removes dead instructions only (leaves empty blocks; no edge change).
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

private:
    // Remove what no kept instruction reads, directly or through other removable ones:
    // the loop-carried cycles liveness keeps alive.
    bool removeDeadWebs(CFG& cfg) const;

    // Check if an instruction can be safely eliminated
    bool canEliminate(const Instruction& instr, const DceLiveSet& live, size_t numVars) const;
    // Whether it may go once its result is dead: it defines a virtual register and has no
    // other effect (a pure, terminating call included).
    bool removableWhenDead(const Instruction& instr) const;

    // Update liveness for an instruction (backward pass)
    void updateLiveness(const Instruction& instr, DceLiveSet& live, size_t numVars) const;
};


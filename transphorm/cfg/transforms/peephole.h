#pragma once
#include <transphorm/ir_instruction.h>   // Instruction, InstrVec

// ============================================================================
// Peephole Optimizations for IRGen
// ============================================================================
//
// This pass performs local, pattern-based optimizations on the instruction
// stream. These are "peephole" optimizations because they look at small
// windows of instructions.
//
// Current optimizations:
//
// 1. CMP reg, 0 → TEST reg, reg
//    - TEST is smaller (no immediate encoding)
//    - TEST macro-fuses with Jcc on modern Intel CPUs
//
// 2. Redundant compare elimination
//    - If prior arithmetic instruction sets needed flags, eliminate CMP
//
// 3. Prologue fusion: PUSH RBP + MOV RBP,RSP + ALLOC_LOCALS → ENTER_FRAME
//
// 4. Epilogue fusion: MOV RSP,RBP + POP RBP + X86_RET → LEAVE_FRAME
//
// 5. Fused compare+branch: CMP_RI + JCC → CMP_RI_Jxx
//
// 6. Fused test+branch: TEST_RR + JE/JNE → TEST_RR_JE/JNE
//
// 7. Callee-saved absorption: PUSH_R/POP_R GPRs → ENTER_FRAME/LEAVE_FRAME bitmask
//
// 8. Shadow space absorption: SUB_RI RSP + CALL + ADD_RI RSP → CALL with flag
//
// 10. Redundant 32-bit zero-extend elimination: MOVX_RR rd, rd
//     (size=4, !FLAG_SIGNED) when rd is already known to have its
//     upper 32 bits zero. x86-64 auto-zero-extends every 32-bit-
//     destination op, so the explicit narrow is a no-op when the
//     producer already established the property. Catches the
//     duplicate `mov eax, eax` emitted by emitCallReturnExtension
//     after every u32 return.
//
// 9. Memory-operand fold (fold-at-load): MOV_RM tmp, [base+disp] (i)
//    + ARITH_RR rd, tmp (j) → ARITH_RM rd, [base+disp] placed at i;
//    the arith at j is NOPed. Skips the temporary load when (a) the
//    loaded value is dead after the arith, (b) loadDest is not used
//    or redefined in (i, j), and (c) arith.rd is not used or
//    redefined in (i, j). Tolerates loadBase clobbering between i
//    and j — the load has already executed at i, so the fused op
//    recomputes load+arith atomically there where loadBase is still
//    valid.
//
// This pass should run after Register Allocation and Copy Elimination.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

struct PhysRegSet;


class PeepholeOptimizer : public TransformBase {
public:
    const char* name() const override { return "Peephole"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    // Liveness is needed to confirm the load's destination vreg is dead
    // after the fused arith-mem op (so eliding the standalone load is
    // safe). Liveness is already computed for DCE / RegAlloc, so the
    // dependency is essentially free here.
    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};

// Post-RA GPR liveness over the physical GPRs. `gprUseKill` adds `in`'s reads to `gen`
// (those not already killed) and its writes, implicit clobbers included, to `kill`; reads
// over-approximate, kills never do. `usesScratch` is caller-owned scratch. `gprLiveOuts` is
// the fixpoint of that step over the reachable blocks: the live-out set by block id.
void gprUseKill(const Instruction& in, VRegList& usesScratch, PhysRegSet& gen, PhysRegSet& kill);
std::vector<PhysRegSet> gprLiveOuts(CFG& cfg);


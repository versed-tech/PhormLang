#pragma once
#include <transphorm/ir_instruction.h>   // Instruction, InstrVec

// ============================================================================
// Copy Coalescing and Elimination
// ============================================================================
//
// Runs for both register allocators. It removes no-op COPYs and resolves every
// parallel-copy group as a parallel move: CC-lowering's call-arg / param-home
// shuffles and the #asm marshals (FLAG_PM_MEMBER), and on the SSA path the
// CSSA isolation and SSA destruction edge copies (FLAG_PARALLEL_COPY). After
// the vreg->physreg rewrite, two independent isolation copies `c1 = s1` and
// `c2 = s2` can collapse onto `R12 = R14` and `R14 = R12` -- a register swap,
// which executed sequentially destroys a value.
//
// Classifying group members by destination register is unsound; see
// isParallelCopy.
//
// Based on the parallel move algorithm from Hack et al.

#include <inphorm/vreg.h>   // kFileSpan

#include <transphorm/execution_context.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>


struct ParallelMove;
struct PmScratchPicker;
using InstrSpan = std::span<const Instruction>;
// One flag per hardware index of a register file, every number the file owns (kFileSpan: the
// vector file's 32 at AVX-512 included).
using PhysRegFlags = std::array<bool, kFileSpan>;

class CopyEliminationSsa : public TransformBase {
public:
    const char* name() const override { return "CopyElimSsa"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies() { return {}; }

    bool run(CFG& cfg, AnalysisManager& am) override;

    // Optional per-block live-out physreg sets (indexed by block id), one
    // PhysRegFlags per register class. When set -- the in-pipeline run (in
    // ssa_pipeline, before SpillLower) -- the cycle-break scratch picker
    // treats a caller-saved register as free only if it is NOT live out of
    // the block. That is the sound replacement for "not used by this move
    // group": at a high-pressure back-edge an accumulator that stays in its
    // register across the edge has no copy here (RegRewrite already deleted
    // its self-move), so it's invisible to the move group yet very much live
    // -- grabbing it as scratch would lose a value.
    // Unset — the shared post-pipeline run (pipeline.cpp, after post-SSA
    // CCLowering) has no live-out sets and must not emit SPILL/RELOAD
    // (SpillLower already ran). That run sequentialises the CC arg-marshal
    // cycles CCLowering just created; it is not a no-op over already-resolved
    // copies. Scratch exclusion for live-across-call physregs is computed
    // inside the pass from the physical IR (see resolveParallelMoves).
    void setLiveOutPhysregs(const std::vector<PhysRegFlags>* gpr,
                            const std::vector<PhysRegFlags>* xmm) {
        liveOutGpr_ = gpr;
        liveOutXmm_ = xmm;
    }

private:
    const std::vector<PhysRegFlags>* liveOutGpr_ = nullptr;
    const std::vector<PhysRegFlags>* liveOutXmm_ = nullptr;
    // The live-out sets `run` computes from the physical IR when none were supplied (the
    // post-pipeline run): only the live-across-call scan reads them -- they do not enable a
    // memory cycle break, which that run must not emit.
    std::vector<PhysRegFlags> postLiveOutGpr_;
    std::vector<PhysRegFlags> postLiveOutXmm_;
    // Under PHORM_VERIFY, the live-out sets computed from the physical IR whatever the caller
    // supplied: the scratch-clobber check reads these, so it does not share the picker's
    // vreg-derived sets (a verifier fed the picker's own data would excuse the picker's mistakes).
    std::vector<PhysRegFlags> verifyLiveOutGpr_;
    std::vector<PhysRegFlags> verifyLiveOutXmm_;
    // True if this COPY is a member of a *parallel copy* (a set of moves
    // that execute "simultaneously" and must be sequentialized as a set,
    // with cycle-breaking): it carries FLAG_PARALLEL_COPY (SSA destruction /
    // CSSA isolation) or FLAG_PM_MEMBER (CC-lowering's call-arg / param-home
    // shuffles and the #asm marshals). Plain sequential IRGen COPYs return
    // false -- including ones the allocator happened to colour into a
    // parameter register, which is not evidence of provenance (see the
    // definition).
    static bool isParallelCopy(const Instruction& c);

    // Resolve a group of consecutive COPY instructions: parallel-copy
    // members (see isParallelCopy) are batched into runs and resolved as
    // parallel moves (safe ordering + cycle-breaking); plain sequential
    // COPYs are emitted in order. A run ends at a *sequence point* (a
    // destination written twice). Returns the number of eliminated
    // (self-copy) instructions.
    size_t resolveAndEmit(InstrVec& copies,
                          InstrVec& output,
                          const Instruction* nextInstr,
                          const CFGBlock* block);

    // The above, wrapped by the PHORM_VERIFY transfer check (no-op when the
    // verifier is off). Callers use THIS one; resolveAndEmitImpl does the work.
    size_t resolveAndEmitImpl(InstrVec& copies,
                              InstrVec& output,
                              const Instruction* nextInstr,
                              const CFGBlock* block);

    // Resolve a set of copies that form a parallel move: find a safe
    // emission order; break register cycles with a scratch reg not used
    // by the move set. `nextInstr`, if non-null, is the instruction that
    // immediately follows the move group (typically the CALL the args are
    // being marshalled for); its register operands are also excluded from
    // scratch candidates so a cycle-break doesn't clobber e.g. a
    // CALL_INDIRECT target sitting in R10/R11. `reserved` lists
    // (reg, isXmm) pairs that are LIVE but absent from the move set — most
    // importantly the destinations of self-copies eliminated from this same
    // marshal group (a `xmmN = xmmN` arg copy means xmmN already holds a live
    // call argument): scratch selection must avoid them too, else the cycle-
    // break clobbers that still-live value. Returns 0 (no eliminations here).
    // `later` is what runs after this run and before the group's successor `groupNext`
    // (the group's remaining copies, still unresolved): with the block from `groupNext` on,
    // what a scratch must not overwrite.
    size_t resolveParallelMoves(InstrVec& copies,
                                InstrVec& output,
                                const Instruction* nextInstr,
                                const InstrSpan later,
                                const Instruction* groupNext,
                                const CFGBlock* block,
                                const std::vector<std::pair<VReg, bool>>& reserved);
    // resolveParallelMoves' phases: what a cycle-break scratch must avoid at this group,
    // and breaking one cycle (through a free register, else a spill slot).
    PmScratchPicker makeScratchPicker(const Instruction* nextInstr, const InstrSpan later,
                                      const Instruction* groupNext, const CFGBlock* block,
                                      const std::vector<std::pair<VReg, bool>>& reserved);
    // `runStart`: where this run's output begins in `output`, which a constant's definition
    // re-emitted at its readers must precede.
    void breakMoveCycle(std::vector<ParallelMove>& moves, PmScratchPicker& picker,
                        InstrVec& output, size_t runStart, size_t& emittedCount);

    // Per resolveAndEmit group: the constants a cycle break re-emitted in place of a move
    // ((index in output, the register each stands for), which the transfer check reads as that
    // register's value at the group's start), and the definitions that left dead, erased by
    // dropDeadRematDefs once the group is checked.
    std::vector<std::pair<size_t, VReg>> rematMoves_;
    std::vector<size_t> deadRematDefs_;
    void dropDeadRematDefs(InstrVec& output);

    // Emit a single COPY as the appropriate instruction
    void emitCopy(Instruction& copy, InstrVec& output);

    // The block currently being rewritten, for tracing only. A surviving
    // register-to-register move in a hot loop is the thing anyone reading this pass's
    // output is looking for, so the trace names its block and its reason. Set once per
    // block in `run`; never read for a decision.
    const CFGBlock* traceBlock_ = nullptr;

    // Emit a move instruction (MOV_RR for GPR, COPY for XMM)
    void emitMoveInstr(VReg src, VReg dst, bool isXmm,
                       InstrVec& output);

    // Next free spill-slot id, for cycle-breaks that must spill to memory
    // (a high-pressure back-edge where no register is free). Seeded from
    // the max existing SPILL/RELOAD slot. CopyEliminationSsa runs BEFORE
    // SpillLower (see ssa_pipeline) so these slot-based SPILL/RELOAD ops
    // are lowered to concrete RBP offsets and counted into the frame size
    // uniformly with every other spill — no manual frame reservation.
    int32_t nextSpillSlot_ = 0;

    // When pickScratch borrows a callee-saved GPR as cycle-break
    // scratch (caller-saved all live), it records to
    // `fn_->frameBuilder.gprCsrBorrowedByCopyElim` and
    // `emitCalleeSavedSaveRestore` unions that into its usedCalleeGpr
    // set so the prologue/epilogue PUSH_R / POP_R is emitted uniformly.
    // No in-place splice ; copy_elim runs INSIDE ssa_pipeline
    // BEFORE the CSR enumeration, so a single source of order +
    // alignment + JIT-unwind metadata is the right factoring.
    Function* fn_ = nullptr;
};


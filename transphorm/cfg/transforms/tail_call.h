#pragma once
#include <transphorm/ir_instruction.h>   // Instruction, InstrVec

// ============================================================================
// Tail Call Optimization (TCO) for IRGen2 Register-Based IR
// ============================================================================
//
// Detects tail calls and marks them via FLAG_TAIL_CALL so the interpreter
// can reuse the current stack frame instead of pushing a new one.
//
// A tail call is a CALL immediately followed by RETURN where the RETURN
// uses the CALL's callResult (or both are void).
//
// Pattern detected:
//   CALL @func(args...)  ; callResult = vN
//   RETURN               ; retValue = vN  (same vreg)
// or:
//   CALL @func(args...)  ; callResult = NO_REG (void)
//   RETURN               ; retValue = NO_REG  (void)
//
// Safety: Does NOT mark a call as tail call if any argument register was
// loaded from a stack address (LEA_R from RBP), since TCO would destroy
// the caller's stack frame before the callee reads the data.
//
// Dependencies: ReachabilityAnalysis

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


class TailCallOptimization : public TransformBase {
public:
    const char* name() const override { return "TCO"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

    // Safety check shared with the late tail-call lowering pass
    // (tail_call_lower.cpp): true if any of the call's argument registers is
    // last-defined by a stack-address materialization (LEA from a frame slot /
    // STACK_ALLOC), which TCO must not reuse-frame across. Static + free of
    // instance state so the late pass can call it on the final IR.
    //
    // Takes the whole CFG, not just the call's block: the per-argument scan
    // below sees only the call's own block, and a `T*` argument is not caught
    // by the by-value type check either, so a frame address formed in an
    // EARLIER block would slip past both and sibcall a `walk(n - 1, &local)`
    // whose callee then reads `local` out of the frame this one has already
    // torn down. The CFG is what lets
    // functionMaterializesFrameAddress answer that soundly.
    static bool hasStackArgs(const CFG& cfg, const InstrVec& instrs, size_t callIdx);

    // Does this function materialize the address of its OWN frame anywhere? If
    // so no call in it may become a frame-tearing sibcall: a pointer into the
    // frame may reach the callee, which then reads it after the teardown.
    //
    // Function-wide and deliberately blunt, because per-call register chasing
    // is NOT sound at the late lowering pass. That pass runs POST-REGALLOC on
    // physical registers, where a register holds many unrelated values and the
    // "closest def before the CALL" need not be the def that supplied the copy
    // -- in `walk(n - 1, &buf[1])` BOTH argument registers trace back to one RAX
    // whose nearest def is an unrelated `sub eax, 1`, so the frame address is
    // never seen. Shared with tail_recursion.
    // `ignoreFrameSetup` discounts the framed prologue's own `lea rbp,[rsp+N]`,
    // whose base is RSP and which therefore matches in every framed function.
    // The sibcall lowering passes true (else it rejects all of framed mode),
    // and so does TRE -- see the definition.
    static bool functionMaterializesFrameAddress(const CFG& cfg, bool ignoreFrameSetup);
};


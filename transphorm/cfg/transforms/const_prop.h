#pragma once

// ============================================================================
// Constant Propagation for IRGen2 Register-Based IR
// ============================================================================
//
// Tracks which VRegs hold known constant values (from MOV_RI instructions)
// and folds computations where all operands are constants.
//
// Example:
//   MOV_RI v1, 5        // v1 = 5
//   MOV_RI v2, 10       // v2 = 10
//   ADD_RR v1, v2       // v1 = v1 + v2 = 15
// -->
//   MOV_RI v1, 5
//   MOV_RI v2, 10
//   MOV_RI v1, 15       // Folded to constant
//
// Dependencies: ReachabilityAnalysis, ReachingDefsAnalysis

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <functional>
#include <optional>


class ConstantPropagation : public TransformBase {
public:
    const char* name() const override { return "ConstProp"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

private:
    // run's walk state and per-instruction phases (const_prop.cpp) use the fold helpers below.
    friend struct ConstPropRun;

    // Try to fold a constant binary operation (RR form: rd = rd OP rs1)
    std::optional<int64_t> foldBinary(Op op, int64_t a, int64_t b, uint8_t size) const;

    // Try to fold a constant binary operation (RI form: rd = rd OP imm)
    std::optional<int64_t> foldBinaryRI(Op op, int64_t a, int64_t imm, uint8_t size) const;

    // Try to fold a constant unary operation (NEG, NOT, INC, DEC, bit counts)
    std::optional<int64_t> foldUnary(Op op, int64_t a) const;

    // An `#asm` block whose declared inputs are all constants and whose body is
    // pure arithmetic on registers computes a CONSTANT, and to the rest of const-prop
    // an ASM_BLOCK is opaque, so the value would stay runtime and everything
    // downstream of it too. `bits.phorm` lowers `ilog2` / `ctz` / `popcount` through
    // `#asm`, so `stable_array`'s shelf-0 capacity -- a function of `sizeof<T>()`
    // alone, i.e. a compile-time constant by construction -- would reach the hot path
    // as a runtime value and leave a real 64-bit UDIV in every element access (4.40x
    // on that arithmetic).
    //
    // Abstract interpretation over the payload's pre-decoded instruction list with a
    // physreg -> constant lattice, mirroring the walk the interpreter's ASM_BLOCK arm
    // already does concretely. The ARITHMETIC comes from foldUnary / foldBinary /
    // foldBinaryRI, the same three the rest of this pass uses, so a fold here cannot
    // disagree with a fold there or with the runtime.
    //
    // NOTE neither gcc nor LLVM folds inline asm -- both treat it as opaque, and win
    // this shape because their bit primitives are constexpr BUILTINS rather than asm.
    // Phorm lowers bit-hacks to `#asm` in modules instead, and this fold is what lets
    // them reach the same performance ceiling as a compiler-side builtin.
    //
    // Returns nullopt unless EVERY condition holds; the guards are in the definition.
    // On success `outVreg` is the VREG the block's marshal-out copy defines, and the
    // return value is what that vreg will hold.
    //
    // THE CALLER PUBLISHES, IT DOES NOT REWRITE. Materializing the constant into the
    // output PHYSREG and tracking that physreg as constant would be wrong: a physreg
    // constant does not survive a second `#asm` block sharing the register, and
    // const-prop's own kill step cannot see an ASM_BLOCK's writes (`getDef` answers
    // NO_REG for one). Publishing the OUTPUT VREG has neither problem: the vreg's only definition is the marshal-out copy that
    // immediately follows the block, so the value is correct wherever the vreg is
    // live, and no physical register is ever claimed to be constant. The block stays
    // in the IR -- it has side effects, so DCE may not take it -- and costs its two
    // instructions; the win is that everything computed FROM it now folds.
    std::optional<int64_t> foldAsmBlock(
        const Instruction& instr, const Function& fn,
        const std::function<std::optional<int64_t>(VReg)>& resolve,
        VReg& outVreg, uint8_t& outWidth) const;
};


#pragma once

// ============================================================================
// inphorm/operand_constraints.h -- class-aware implicit operands + per-operand
// constraints, queryable per Op or per EncoderInstruction instance
// ============================================================================
//
// Single inphorm-side query surface for "what does this opcode read or write
// beyond its operand slots, and what hint/forbid constraints attach to each
// operand position." The data is inphorm's kInstrTable, so the query lives
// on this side of the layering boundary.
//
// Three kinds of fact, each in its own field:
//
//   defs / uses   -> the physical REGISTERS written beyond rd / read beyond the
//                    operand slots, of any file (IDIV / IMUL-1op write RAX+RDX,
//                    calls the caller-saved set of both files, shift-by-register
//                    RCX ; X86_RET / LEAVE_FRAME read RAX ...)
//   flags         -> whether RFLAGS is written / read (the table's per-flag
//                    masks collapsed: the allocator only asks whether)
//   xmmUseSlots   -> which OPERAND SLOTS are XMM reads: bit 0 rs1, bit 1 rs2,
//                    bit 2 rs3 (VBLENDVPS/PD, the FMA_/FMS_ *_RRR pseudos). Slots,
//                    not registers: x86-64 has no instruction that reads an XMM
//                    it does not name.

#include <inphorm/encoder_instruction.h>
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <cstdint>

namespace inphorm {

struct ImplicitOperands {
    PhysRegSet defs{};
    PhysRegSet uses{};
    bool       flagDefs = false;
    bool       flagUses = false;
    uint8_t    xmmUseSlots = 0;

    bool writesFlags() const { return flagDefs; }
    bool readsFlags()  const { return flagUses; }

    bool isEmpty() const;
    void mergeFrom(const ImplicitOperands& other);
};

// Static (Op-only) query : returns the table's metadata verbatim.
// Use this when you don't have an EncoderInstruction yet (the #asm
// parser walking inner instructions before the regalloc binds them ;
// a disassembler-validator ; a scheduler that wants opcode-abstract
// effects).
ImplicitOperands implicitOperands(Op op);

// Instance-aware query : applies runtime adjustments that depend on
// operand values :
//   SHL_RR / SHR_RR / SAR_RR / ROL_RR / ROR_RR with rs1 != RCX
//     -> RCX added to defs   (the emitter materializes the shift count into
//        CL, clobbering RCX, unless rs1 is already RCX)
//   a gather -> its mask register (rs1) added to defs (the gather zeroes it)
ImplicitOperands implicitOperands(const InstrCore& instr);

// The registers alone.
inline PhysRegSet implicitDefs(Op op) { return implicitOperands(op).defs; }
inline PhysRegSet implicitUses(Op op) { return implicitOperands(op).uses; }
inline PhysRegSet implicitDefs(const InstrCore& instr) { return implicitOperands(instr).defs; }
inline PhysRegSet implicitUses(const InstrCore& instr) { return implicitOperands(instr).uses; }

// Every physical register an encoded instruction writes: `rd` when the op defines it (not a
// use-only rd, not a no-def op) and it is physical, plus the implicit defs. A CALL's are its
// table clobbers, the ABI's worst case, not what its target actually writes.
PhysRegSet registerWrites(const InstrCore& instr);

// ----------------------------------------------------------------------------
// Per-operand constraints (hint + forbidden registers)
// ----------------------------------------------------------------------------

struct OperandConstraint {
    int8_t     hintPhysreg = -1;   // soft preferred hardware index (GPR), -1 = none
    PhysRegSet forbidden{};        // registers the operand may not hold
};

// Class-aware per-operand constraints. rs3 is included so
// consumers can iterate operand slots uniformly.
struct OperandConstraints {
    OperandConstraint rd, rs1, rs2, rs3;
    ImplicitOperands  implicit;
};

OperandConstraints operandConstraints(Op op);
OperandConstraints operandConstraints(const InstrCore& instr);

// The vector registers only an EVEX encoding names (16..31): forbidden to an operand whose
// instruction, or whose pseudo's lowering, has a VEX or legacy form only.
const PhysRegSet& evexOnlyVecRegs();

}  // namespace inphorm

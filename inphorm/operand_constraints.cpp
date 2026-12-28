#include <inphorm/operand_constraints.h>

#include <inphorm/encode_dispatch.h>   // reachesHighVecRegs: D7's registers 0..15
#include <inphorm/mem_access.h>   // isVecGather

#include <cstddef>

namespace inphorm {

bool ImplicitOperands::isEmpty() const {
    return defs.empty() && uses.empty() && !flagDefs && !flagUses && xmmUseSlots == 0;
}

void ImplicitOperands::mergeFrom(const ImplicitOperands& other) {
    defs |= other.defs;
    uses |= other.uses;
    flagDefs = flagDefs || other.flagDefs;
    flagUses = flagUses || other.flagUses;
    xmmUseSlots = static_cast<uint8_t>(xmmUseSlots | other.xmmUseSlots);
}

ImplicitOperands implicitOperands(Op op) {
    const InstrDesc& d = desc(op);
    ImplicitOperands r;
    r.defs = d.clobbers;
    r.uses = d.implicit_uses;
    // The opcode_flag_defs/_uses columns are PER-FLAG masks (CF/ZF/SF/OF/PF);
    // the allocator only cares that flags are def'd/used, not which flag.
    r.flagDefs = d.opcode_flag_defs != 0;
    r.flagUses = d.opcode_flag_uses != 0;
    r.xmmUseSlots = d.xmm_use_slots;
    return r;
}

ImplicitOperands implicitOperands(const InstrCore& instr) {
    ImplicitOperands r = implicitOperands(instr.op);
    if (!desc(instr.op).clobbers_by_operand) return r;
    // Runtime adjustment : shift/rotate by-register adds RCX to GPR
    // defs only when rs1 isn't already RCX (the emitter materializes
    // the count into CL only in that case).
    if (instr.op == Op::SHL_RR || instr.op == Op::SHR_RR ||
        instr.op == Op::SAR_RR || instr.op == Op::ROL_RR ||
        instr.op == Op::ROR_RR) {
        if (instr.rs1 != physGpr(x64::RCX)) {
            r.defs.add(physGpr(x64::RCX));
        }
    }
    // A gather zeroes its mask (rs1, or an EVEX form's k): once allocated, that register is written.
    if (isVecGather(instr.op) && x64::isPhysicalXmm(instr.rs1)) {
        r.defs.add(instr.rs1);
    }
    if (isVecGatherK(instr.op) && instr.mask != NO_REG && !x64::isVirtualReg(instr.mask)) {
        r.defs.add(instr.mask);
    }
    return r;
}

// The register walks ask these of every instruction, and most instructions have neither: the
// packed facts answer that without the op's row.
PhysRegSet implicitDefs(Op op) {
    return (opFacts(op) & kOpImplicitDefs) != 0 ? desc(op).clobbers : PhysRegSet{};
}

PhysRegSet implicitUses(Op op) {
    return (opFacts(op) & kOpImplicitUses) != 0 ? desc(op).implicit_uses : PhysRegSet{};
}

PhysRegSet implicitDefs(const InstrCore& instr) {
    return (opFacts(instr.op) & kOpImplicitDefs) != 0 ? implicitOperands(instr).defs : PhysRegSet{};
}

// No operand changes what an op reads beyond its slots.
PhysRegSet implicitUses(const InstrCore& instr) { return implicitUses(instr.op); }

PhysRegSet registerWrites(const InstrCore& instr) {
    PhysRegSet s = implicitDefs(instr);
    if ((opFacts(instr.op) & (kOpRdUse | kOpNoDef)) == 0 && (x64::isPhysicalReg(instr.rd) || x64::isPhysicalXmm(instr.rd)))
        s.add(instr.rd);
    return s;
}

OperandConstraints operandConstraints(Op op) {
    const InstrDesc& d = desc(op);
    OperandConstraints r;
    r.rd.hintPhysreg  = d.rd_hint_physreg;
    r.rs1.hintPhysreg = d.rs1_hint_physreg;
    r.rs2.hintPhysreg = d.rs2_hint_physreg;
    r.rs3.hintPhysreg = d.rs3_hint_physreg;
    r.rd.forbidden  = d.rd_forbidden;
    r.rs1.forbidden = d.rs1_forbidden;
    r.rs2.forbidden = d.rs2_forbidden;
    r.rs3.forbidden = d.rs3_forbidden;
    r.implicit = implicitOperands(op);
    return r;
}

OperandConstraints operandConstraints(const InstrCore& instr) {
    OperandConstraints r = operandConstraints(instr.op);
    r.implicit = implicitOperands(instr);
    // An instruction with no EVEX encoding at its width, as it is or as the VEX twin transphorm's
    // YmmFinalize gives it (reachesHighVecRegs), names only vector registers 0..15. A fact of the
    // instruction on every target; the allocator counts a forbid only among the registers the
    // target has.
    if (!reachesHighVecRegs(instr)) {
        for (OperandConstraint* c : {&r.rd, &r.rs1, &r.rs2, &r.rs3}) c->forbidden |= evexOnlyVecRegs();
    }
    return r;
}

const PhysRegSet& evexOnlyVecRegs() {
    static const PhysRegSet kEvexOnly = [] {
        PhysRegSet s;
        for (size_t hw = x64::NUM_XMM_REGS; hw < x64::NUM_VEC_REGS; ++hw) s.add(physVec(static_cast<int>(hw)));
        return s;
    }();
    return kEvexOnly;
}

}  // namespace inphorm

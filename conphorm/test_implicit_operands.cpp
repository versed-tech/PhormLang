// ============================================================================
// test_implicit_operands.cpp -- inphorm/operand_constraints.h queries, and the
// register-set type they answer in (inphorm/phys_reg_set.h)
// ============================================================================

#include <inphorm/color_set.h>
#include <inphorm/encoder_instruction.h>
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>
#include <inphorm/mem_access.h>
#include <inphorm/operand_constraints.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <transphorm/op_registry.h>

#include <conphorm/catch.hpp>

#include <stdexcept>
#include <vector>

using inphorm::ImplicitOperands;
using inphorm::OperandConstraints;
using inphorm::implicitOperands;
using inphorm::operandConstraints;
using inphorm::implicitDefs;
using inphorm::implicitUses;

TEST_CASE("PhysRegSet: one bit per register number, every file distinct", "[inphorm][implicit]") {
    PhysRegSet s = {physGpr(x64::RAX), physVec(x64::XMM0)};
    REQUIRE(s.contains(physGpr(x64::RAX)));
    REQUIRE(s.contains(physVec(x64::XMM0)));
    REQUIRE_FALSE(s.contains(physGpr(x64::RCX)));
    REQUIRE_FALSE(s.contains(physVec(x64::XMM1)));
    REQUIRE(s.count() == 2);
    REQUIRE(s.fileMask(RegCls::Gpr) == 1u);
    REQUIRE(s.fileMask(RegCls::Vec) == 1u);
    s.remove(physGpr(x64::RAX));
    REQUIRE_FALSE(s.contains(physGpr(x64::RAX)));
    REQUIRE(s.contains(physVec(x64::XMM0)));
    // Past sixteen, which a 16-bit mask could not hold.
    const PhysRegSet hi = {physVec(31), physGpr(31)};
    REQUIRE(hi.fileMask(RegCls::Vec) == 0x80000000u);
    REQUIRE(hi.fileMask(RegCls::Gpr) == 0x80000000u);
    REQUIRE(PhysRegSet::ofFile(RegCls::Vec, 0x80000001u) == PhysRegSet({physVec(0), physVec(31)}));
}

TEST_CASE("PhysRegSet: forEach walks number order, onlyFile selects one file", "[inphorm][implicit]") {
    const PhysRegSet s = {physVec(3), physGpr(x64::RDX), physGpr(x64::RAX)};
    std::vector<uint32_t> seen;
    s.forEach([&](VReg r) { seen.push_back(r.num()); });
    REQUIRE(seen == std::vector<uint32_t>{physGpr(x64::RAX).num(), physGpr(x64::RDX).num(), physVec(3).num()});
    REQUIRE(s.onlyFile(RegCls::Gpr) == PhysRegSet({physGpr(x64::RAX), physGpr(x64::RDX)}));
    REQUIRE((s - s.onlyFile(RegCls::Gpr)) == PhysRegSet({physVec(3)}));
}

TEST_CASE("PhysRegSet: a virtual register and a too-wide mask throw", "[inphorm][implicit]") {
    PhysRegSet s;
    REQUIRE_THROWS_AS(s.add(VReg::virt(kFirstVirtualNum, RegCls::Gpr, 8, false)), std::logic_error);
    REQUIRE_THROWS_AS(PhysRegSet::ofFile(RegCls::Mask, 0x100u), std::logic_error);
}

TEST_CASE("ColorSet: 32 colours, every one range-checked", "[inphorm][implicit]") {
    ColorSet s;
    REQUIRE_THROWS_AS(s.add(32), std::logic_error);
    REQUIRE_THROWS_AS(s.contains(-1), std::logic_error);
    REQUIRE_THROWS_AS(ColorSet::below(33), std::logic_error);
    REQUIRE(ColorSet::below(32).count() == 32);
    REQUIRE(ColorSet::below(0).empty());
    s.add(31).add(3);
    REQUIRE(s.lowest() == 3);
    REQUIRE(ColorSet{}.lowest() == -1);
    std::vector<int> seen;
    s.forEach([&](int c) { seen.push_back(c); });
    REQUIRE(seen == std::vector<int>{3, 31});
    REQUIRE((ColorSet::below(5) - s) == ColorSet::fromBits(0x17u));   // 0, 1, 2, 4
}

// The allocator's boundary between registers and colours: a GPR's colour is its place in the
// colour order (caller-saved first), not its hardware index, and a register with no colour has
// none. Checked against the order's own table, both frame settings.
TEST_CASE("x64 colour boundary agrees with the colour order", "[inphorm][implicit]") {
    for (const bool useRsp : {false, true}) {
        const int n = x64::gprColorCount(useRsp);
        for (int c = 0; c < n; ++c) {
            const int8_t p = x64::gprColorToPhys(c, useRsp);
            REQUIRE(x64::gprColorsOf(PhysRegSet{physGpr(p)}, useRsp) == ColorSet{}.add(c));
            REQUIRE(x64::gprCallerSavedColors(useRsp).contains(c) == x64::isCallerSaved(p));
        }
        REQUIRE(x64::gprColorsOf(PhysRegSet{physGpr(x64::RSP)}, useRsp).empty());
        REQUIRE(x64::gprColorsOf(PhysRegSet{physVec(3)}, useRsp).empty());   // another file
    }
    REQUIRE(x64::vecColorsOf(PhysRegSet{physVec(5), physGpr(5)}) == ColorSet{}.add(5));
    // The whole vector file has colours, AVX-512's 16..31 included: a colour is its register.
    for (int c = 0; c < static_cast<int>(x64::NUM_VEC_REGS); ++c) {
        REQUIRE(x64::vecColorsOf(PhysRegSet{physVec(c)}) == ColorSet{}.add(c));
        REQUIRE(x64::vecCallerSavedColors().contains(c) == x64::isXmmCallerSaved(static_cast<int8_t>(c)));
    }
}

TEST_CASE("inphorm::implicitOperands -- ADD_RR writes RFLAGS only",
          "[inphorm][implicit]") {
    ImplicitOperands op = implicitOperands(Op::ADD_RR);
    REQUIRE(op.writesFlags());
    REQUIRE(!op.readsFlags());
    REQUIRE(op.defs.empty());
    REQUIRE(op.uses.empty());
    REQUIRE(op.xmmUseSlots == 0);
}

TEST_CASE("inphorm::implicitOperands -- IDIV_RR clobbers + uses RAX/RDX, writes flags",
          "[inphorm][implicit]") {
    ImplicitOperands op = implicitOperands(Op::IDIV_RR);
    REQUIRE(op.defs == PhysRegSet({physGpr(x64::RAX), physGpr(x64::RDX)}));
    // IDIV uses RAX (dividend) ; the implicit_uses column doesn't record this --
    // only X86_RET / LEAVE_FRAME do. We assert defs here ; the dividend is the
    // operand-reported rs1 (hint RAX).
    REQUIRE(op.writesFlags());
}

TEST_CASE("inphorm::implicitOperands -- MULSD_RR pure SIMD, no RFLAGS",
          "[inphorm][implicit]") {
    ImplicitOperands op = implicitOperands(Op::MULSD_RR);
    REQUIRE(!op.writesFlags());
    REQUIRE(!op.readsFlags());
    REQUIRE(op.defs.empty());
    REQUIRE(op.uses.empty());
    // xmmUseSlots is the OPERAND-SLOT mask : bit 0 = rs1, bit 1 = rs2 is an XMM use.
    // MULSD_RR reads both rs1 and rs2 as XMM, so the mask is 0b11.
    REQUIRE(op.xmmUseSlots == 0b11);
}

TEST_CASE("inphorm::implicitOperands -- UCOMISD_RR reads two XMMs AND writes flags",
          "[inphorm][implicit]") {
    ImplicitOperands op = implicitOperands(Op::UCOMISD_RR);
    REQUIRE(op.writesFlags());
    REQUIRE(op.xmmUseSlots == 0b11);
}

TEST_CASE("inphorm::implicitOperands -- MOVSD_RR reads only rs1 (XMM operand-slot)",
          "[inphorm][implicit]") {
    ImplicitOperands op = implicitOperands(Op::MOVSD_RR);
    // Single XMM source in rs1 only.
    REQUIRE(op.xmmUseSlots == 0b01);
    REQUIRE(!op.writesFlags());
}

TEST_CASE("inphorm::implicitOperands -- Jcc family reads RFLAGS, doesn't write",
          "[inphorm][implicit]") {
    REQUIRE(implicitOperands(Op::X86_JE).readsFlags());
    REQUIRE(implicitOperands(Op::X86_JNE).readsFlags());
    REQUIRE(implicitOperands(Op::X86_JL).readsFlags());
    REQUIRE(implicitOperands(Op::X86_JG).readsFlags());
    REQUIRE(implicitOperands(Op::X86_JB).readsFlags());
    REQUIRE(implicitOperands(Op::X86_JA).readsFlags());
    REQUIRE(implicitOperands(Op::X86_JS).readsFlags());
    REQUIRE(!implicitOperands(Op::X86_JE).writesFlags());
}

TEST_CASE("inphorm::implicitOperands -- SETcc reads RFLAGS",
          "[inphorm][implicit]") {
    REQUIRE(implicitOperands(Op::SETE_R).readsFlags());
    REQUIRE(implicitOperands(Op::SETNE_R).readsFlags());
    REQUIRE(implicitOperands(Op::SETG_R).readsFlags());
}

TEST_CASE("inphorm::implicitOperands -- CALL clobbers caller-saved + flags",
          "[inphorm][implicit]") {
    ImplicitOperands op = implicitOperands(OpRegistry::CALL);
    REQUIRE(op.writesFlags());
    REQUIRE(op.defs == x64::kCallerSavedRegs);
    REQUIRE(op.defs.fileMask(RegCls::Gpr) != 0);
    REQUIRE(op.defs.fileMask(RegCls::Vec) != 0);
}

TEST_CASE("inphorm::implicitOperands -- NOP / pseudo ops are empty",
          "[inphorm][implicit]") {
    REQUIRE(implicitOperands(OpRegistry::NOP).isEmpty());
    REQUIRE(implicitOperands(Op::MOV_RR).isEmpty());
    REQUIRE(implicitOperands(Op::LEA_R).isEmpty());
}

TEST_CASE("inphorm::implicitOperands -- SHL_RR instance-aware : rs1 != RCX adds RCX",
          "[inphorm][implicit]") {
    EncoderInstruction instr;
    instr.op  = Op::SHL_RR;
    instr.rs1 = physGpr(x64::RAX);
    instr.rs2 = physGpr(x64::RDX);

    ImplicitOperands stat = implicitOperands(instr.op);
    ImplicitOperands ins  = implicitOperands(instr);

    // Static answer : just the table value (no RCX clobber).
    REQUIRE_FALSE(stat.defs.contains(physGpr(x64::RCX)));
    // Instance answer : RCX added because rs1 isn't already RCX.
    REQUIRE(ins.defs.contains(physGpr(x64::RCX)));
    // Flags still written either way.
    REQUIRE(stat.writesFlags());
    REQUIRE(ins.writesFlags());
}

TEST_CASE("inphorm::implicitOperands -- SHL_RR with rs1 == RCX does NOT clobber RCX",
          "[inphorm][implicit]") {
    EncoderInstruction instr;
    instr.op  = Op::SHL_RR;
    instr.rs1 = physGpr(x64::RCX);  // already in RCX
    instr.rs2 = physGpr(x64::RDX);
    ImplicitOperands ins = implicitOperands(instr);
    REQUIRE_FALSE(ins.defs.contains(physGpr(x64::RCX)));
}

// Every op, builtin and runtime-registered: the packed facts are its row's columns, and the
// register queries that read the facts first answer as implicitOperands does.
TEST_CASE("inphorm::opFacts -- agrees with every op's row", "[inphorm][implicit]") {
    const size_t end = static_cast<size_t>(RUNTIME_OPS_BEGIN) + numRuntimeInstrs();
    for (size_t i = 0; i < end; ++i) {
        const Op op = static_cast<Op>(i);
        const InstrDesc& d = desc(op);
        const uint32_t f = opFacts(op);
        INFO(d.mnemonic);
        REQUIRE(((f & kOpRdUse) != 0) == d.is_rd_use);
        REQUIRE(((f & kOpNoDef) != 0) == d.is_no_def);
        REQUIRE(((f & kOpPure) != 0) == d.is_pure);
        REQUIRE(((f & kOpSideEffects) != 0) == (d.has_side_effects || d.may_trap));
        REQUIRE(((f & kOpFullClobber) != 0) == d.is_full_clobber_call);
        REQUIRE(memBasePos(op) == d.mem_base_pos);
        REQUIRE(d.clobbers_by_operand == (isClCountShift(op) || isVecGather(op)));

        REQUIRE(implicitDefs(op) == d.clobbers);
        REQUIRE(implicitUses(op) == d.implicit_uses);
        for (VReg rs1 : {physGpr(x64::RAX), physGpr(x64::RCX), physVec(3)}) {
            EncoderInstruction instr;
            instr.op   = op;
            instr.rs1  = rs1;
            instr.mask = physMask(1);
            REQUIRE(implicitDefs(instr) == implicitOperands(instr).defs);
            REQUIRE(implicitUses(instr) == implicitOperands(instr).uses);
        }
    }
    REQUIRE_THROWS_AS(opFacts(static_cast<Op>(end)), std::runtime_error);
    REQUIRE_THROWS_AS(opFacts(static_cast<Op>(MAX_OPS)), std::runtime_error);
}

TEST_CASE("inphorm::implicitOperands -- a gather writes its mask", "[inphorm][implicit]") {
    EncoderInstruction vex;
    vex.op  = Op::VGATHERDPS_RM;
    vex.rs1 = physVec(3);
    REQUIRE(implicitDefs(vex) == PhysRegSet({physVec(3)}));

    EncoderInstruction evex;
    evex.op   = Op::VGATHERDPS_K;
    evex.mask = physMask(1);
    REQUIRE(implicitDefs(evex) == PhysRegSet({physMask(1)}));
}

TEST_CASE("inphorm::implicitOperands -- runtime adjustment applies to all 5 shift ops",
          "[inphorm][implicit]") {
    for (Op op : { Op::SHL_RR, Op::SHR_RR, Op::SAR_RR, Op::ROL_RR, Op::ROR_RR }) {
        EncoderInstruction instr;
        instr.op  = op;
        instr.rs1 = physGpr(x64::RAX);
        instr.rs2 = physGpr(x64::RDX);
        ImplicitOperands ins = implicitOperands(instr);
        REQUIRE(ins.defs.contains(physGpr(x64::RCX)));
    }
}

TEST_CASE("inphorm::ImplicitOperands::mergeFrom unions every field",
          "[inphorm][implicit]") {
    ImplicitOperands a;
    a.defs = PhysRegSet::ofFile(RegCls::Gpr, 0x000F);
    a.xmmUseSlots = 0b01;

    ImplicitOperands b;
    b.defs = PhysRegSet::ofFile(RegCls::Gpr, 0x00F0);
    b.flagUses = true;
    b.flagDefs = true;

    a.mergeFrom(b);
    REQUIRE(a.defs == PhysRegSet::ofFile(RegCls::Gpr, 0x00FF));
    REQUIRE(a.xmmUseSlots == 0b01);
    REQUIRE(a.readsFlags());
    REQUIRE(a.writesFlags());
}

TEST_CASE("inphorm::ImplicitOperands::isEmpty",
          "[inphorm][implicit]") {
    ImplicitOperands empty;
    REQUIRE(empty.isEmpty());

    ImplicitOperands flags;
    flags.flagDefs = true;
    REQUIRE(!flags.isEmpty());

    ImplicitOperands reg;
    reg.uses = {physGpr(x64::RAX)};
    REQUIRE(!reg.isEmpty());
}

TEST_CASE("inphorm::implicitDefs / implicitUses return the registers",
          "[inphorm][implicit]") {
    REQUIRE(implicitDefs(Op::ADD_RR).empty());
    REQUIRE(implicitDefs(Op::IDIV_RR) == PhysRegSet({physGpr(x64::RAX), physGpr(x64::RDX)}));
    REQUIRE(implicitUses(Op::X86_RET).contains(physGpr(x64::RAX)));
    REQUIRE(implicitUses(Op::MULSD_RR).empty());
}

TEST_CASE("inphorm::operandConstraints -- IDIV_RR has RAX hint and RAX/RDX clobber",
          "[inphorm][implicit]") {
    OperandConstraints oc = operandConstraints(Op::IDIV_RR);
    REQUIRE(oc.rd.hintPhysreg  == x64::RAX);
    REQUIRE(oc.rs1.hintPhysreg == x64::RAX);
    REQUIRE(oc.rs2.forbidden == PhysRegSet({physGpr(x64::RAX), physGpr(x64::RDX)}));
    REQUIRE(oc.implicit.writesFlags());
}

TEST_CASE("inphorm::operandConstraints -- CALL_INDIRECT forbids param regs on rs1",
          "[inphorm][implicit]") {
    OperandConstraints oc = operandConstraints(OpRegistry::CALL_INDIRECT);
    for (size_t i = 0; i < x64::NUM_PARAM_REGS; ++i)
        REQUIRE(oc.rs1.forbidden.contains(physGpr(x64::PARAM_REG[i])));
    REQUIRE(oc.rs1.forbidden.contains(physGpr(x64::R11)));
    REQUIRE(oc.implicit.writesFlags());
    REQUIRE(oc.implicit.defs == x64::kCallerSavedRegs);
}

TEST_CASE("x64::isXmmCallerSaved reads the ABI table", "[inphorm][implicit]") {
    for (int8_t r = 0; r < static_cast<int8_t>(x64::NUM_XMM_REGS); ++r) {
        bool listed = false;
        for (size_t i = 0; i < x64::NUM_XMM_CALLER_SAVED; ++i)
            if (x64::XMM_CALLER_SAVED[i] == r) listed = true;
        REQUIRE(x64::isXmmCallerSaved(r) == listed);
        REQUIRE(x64::kCallerSavedRegs.contains(physVec(r)) == listed);
    }
    // AVX-512's 16..31 are volatile in both ABIs, and no ABI table lists them.
    for (int8_t r = static_cast<int8_t>(x64::NUM_XMM_REGS); r < static_cast<int8_t>(x64::NUM_VEC_REGS); ++r) {
        REQUIRE(x64::isXmmCallerSaved(r));
        REQUIRE(!x64::isXmmCalleeSaved(r));
        REQUIRE(x64::kCallerSavedRegs.contains(physVec(r)));
    }
}

// An instruction with no EVEX form at its width forbids its operands
// vector registers 16..31; one with an EVEX form there forbids none of them. The allocator's
// colour forbids and the spiller's budget both start from this.
TEST_CASE("operandConstraints: no EVEX form at the width holds operands below 16", "[inphorm][implicit][evex]") {
    auto core = [](Op op, uint8_t size) {
        InstrCore c;
        c.op = op;
        c.size = size;
        return c;
    };
    auto heldLow = [](const InstrCore& c) {
        const inphorm::OperandConstraints oc = inphorm::operandConstraints(c);
        for (int r = static_cast<int>(x64::NUM_XMM_REGS); r < static_cast<int>(x64::NUM_VEC_REGS); ++r)
            if (!oc.rd.forbidden.contains(physVec(r)) || !oc.rs1.forbidden.contains(physVec(r))) return false;
        return true;
    };
    CHECK(!heldLow(core(Op::VADDPD_RR, 32)));
    CHECK(!heldLow(core(Op::VADDPD_RR, 64)));
    CHECK(heldLow(core(Op::VBLENDVPS_RR, 32)));        // VEX only (the mask in Is4)
    CHECK(!heldLow(core(Op::ADDSD_RR, 8)));            // legacy SSE: its VEX twin's EVEX form reaches 16..31
    CHECK(heldLow(core(Op::ROUNDSD_RRI, 8)));          // legacy SSE whose VEX twin has no EVEX form
    CHECK(heldLow(core(Op::VBROADCASTSD_RR, 16)));     // no 128-bit form at all
    CHECK(!heldLow(core(Op::VBROADCASTSD_RR, 32)));
    CHECK(heldLow(core(Op::VPERMD_RR, 16)));           // EVEX vpermd has no 128-bit form either
    CHECK(!heldLow(core(Op::COPY, 16)));               // a pseudo: what it lowers to decides
    CHECK(!heldLow(core(Op::FMA_SD_RRR, 8)));          // lowers to the scalar vfmadd, EVEX-capable
    CHECK(!heldLow(core(Op::FMA_PD_RRR, 32)));         // lowers to a packed vfmadd, EVEX-capable
}

// MEM_COPY / MEM_ZERO's scratch (rd) becomes the vmovsd / vmovss pieces and vxorps of their
// Vec128 tier, which have no EVEX form: a 24-byte copy's scratch coloured xmm16 was refused by
// the encoder (the robots engine's boxBox, with FP contraction raising the pressure).
TEST_CASE("operandConstraints: MEM_COPY and MEM_ZERO hold their scratch below 16", "[inphorm][implicit][evex]") {
    for (Op op : {OpRegistry::MEM_COPY, OpRegistry::MEM_ZERO}) {
        const inphorm::OperandConstraints oc = inphorm::operandConstraints(op);
        for (int r = static_cast<int>(x64::NUM_XMM_REGS); r < static_cast<int>(x64::NUM_VEC_REGS); ++r)
            CHECK(oc.rd.forbidden.contains(physVec(r)));
        for (int r = 0; r < static_cast<int>(x64::NUM_XMM_REGS); ++r)
            CHECK(!oc.rd.forbidden.contains(physVec(r)));
    }
}

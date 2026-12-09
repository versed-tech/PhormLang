// MemOperand: the address an instruction names, one alternative per meaning of `disp`.
//
// Two contracts. The DECODE contract: memOperand / setMemOperand round-trip every
// memory-operand shape exactly -- base in rs1 / rd / rs2, index in rs2 / rs3, a slot
// with its offset, the three segment ops with their modules -- and refuse what no
// alternative can express rather than dropping a meaning. The OVERLAP contract:
// mayOverlap is the primitive and sameAddress sits on it, so the answers cannot
// disagree; the cases below are the ones a simpler model gets wrong (a Local id is a
// byte, not an object; a partial overlap is not the same address).

#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>
#include <transphorm/op_registry.h>
#include <transphorm/symbols.h>        // sym::NO_MODULE

#include <conphorm/catch.hpp>

#include <stdexcept>

namespace {

constexpr VReg V1 = physGpr(1), V2 = physGpr(2), V3 = physGpr(3), V4 = physGpr(6);

// Every field memOperand / setMemOperand may touch, plus the union members they own.
void requireSameLayout(const Instruction& a, const Instruction& b) {
    CHECK(a.op == b.op);
    CHECK(a.rd == b.rd);
    CHECK(a.rs1 == b.rs1);
    CHECK(a.rs2 == b.rs2);
    CHECK(a.rs3 == b.rs3);
    CHECK(a.flags == b.flags);
    CHECK(a.size == b.size);
    CHECK(a.operand == b.operand);
    CHECK(a.imm == b.imm);
}

void requireRoundTrip(const Instruction& in) {
    INFO(renderInstr(in));
    Instruction out = in;
    // Scribble over the fields the operand lives in, so a round trip that skips one
    // cannot pass by leaving the original in place.
    if (!std::holds_alternative<GlobalAddr>(memOperand(in)) &&
        !std::holds_alternative<TlsAddr>(memOperand(in)) &&
        !std::holds_alternative<RodataAddr>(memOperand(in))) {
        setMemOperand(out, RegAddr{V4, V4, 8, 12345, 0x65});
    }
    setMemOperand(out, memOperand(in));
    requireSameLayout(in, out);
}

Instruction arithRm(VReg base, VReg index, int8_t scale, int32_t disp) {
    Instruction a{Op::ADD_RM};
    a.rd = V1; a.rs1 = V1; a.rs2 = base; a.rs3 = index; a.operand = OpndAddr{disp, scale};
    return a;
}

FrameSlotId local(uint32_t byteMagnitude) { return makeFrameSlot(FrameSlotKind::Local, byteMagnitude - 1); }
FrameSlotId spill(uint32_t index) { return makeFrameSlot(FrameSlotKind::Spill, index); }

} // namespace

TEST_CASE("mem operand: every register-address shape round-trips", "[mem_operand][ir_access]") {
    requireRoundTrip(Instr::mov_rm(V1, V2, 24));                        // base in rs1
    requireRoundTrip(Instr::mov_rm(V1, V2, V3, 4, -8));                 // + index in rs2
    requireRoundTrip(Instr::mov_mr(V2, 16, V1));                        // base in rd
    requireRoundTrip(Instr::lea_r_indexed(V1, V2, V3, 8, 32));
    requireRoundTrip(arithRm(V2, V3, 2, 40));                           // base rs2, index rs3
    requireRoundTrip(arithRm(NO_REG, V3, 8, 0x1480));                   // absolute + index

    const RegAddr r = std::get<RegAddr>(memOperand(arithRm(V2, V3, 2, 40)));
    CHECK(r.base == V2);
    CHECK(r.index == V3);
    CHECK(r.scale == 2);
    CHECK(r.disp == 40);
}

TEST_CASE("mem operand: a slot keeps its id and its offset apart", "[mem_operand][ir_access]") {
    const Instruction ld = Instr::load_rm_slot_at(V1, spill(3), 8, false, 336);
    requireRoundTrip(ld);
    requireRoundTrip(Instr::mov_mr_slot_at(spill(3), V1, 4, 8));
    requireRoundTrip(Instr::lea_r_slot(V1, local(16)));

    const SlotAddr s = std::get<SlotAddr>(memOperand(ld));
    CHECK(s.slot == spill(3));
    CHECK(s.offset == 336);
    CHECK(ld.imm == 0);   // the offset is the operand's, not the immediate's

    // So a memory-immediate op can be slot-form: its immediate and the slot offset are
    // two fields, and a round trip keeps both.
    Instruction mi{Op::MOV_MI};
    mi.rd = V2; mi.imm = 7; mi.size = 4;
    setMemOperand(mi, SlotAddr{spill(1), 8});
    CHECK(mi.imm == 7);
    CHECK(std::get<SlotAddr>(memOperand(mi)).offset == 8);
    requireRoundTrip(mi);

    // Leaving slot form is what FrameFinalize does: the base goes in and the offset folds
    // into the displacement.
    Instruction placed = ld;
    setMemOperand(placed, RegAddr{physGpr(x64::RBP), NO_REG, 0, -64 + 336, 0});
    CHECK(std::holds_alternative<OpndAddr>(placed.operand));
    CHECK(placed.imm == 0);
    CHECK(placed.rs1 == physGpr(x64::RBP));
    CHECK(std::get<OpndAddr>(placed.operand).disp == 272);
}

TEST_CASE("mem operand: the stored alternative is the meaning", "[mem_operand][ir_access]") {
    // A slot has no encoder form until FrameFinalize; a register address has exactly one.
    CHECK_THROWS_AS(toEncoder(Instr::lea_r_slot(V1, local(16))), std::runtime_error);
    const EncoderInstruction e = toEncoder(Instr::mov_rm(V1, V2, V3, 4, -8));
    CHECK(e.disp == -8);
    CHECK(e.scale == 4);

    // The alternative alone says "frame slot": no flag rides beside it. FLAG_FRAME_SLOT
    // is the #asm payload's marker, and one that was never rebased cannot cross into a
    // compiler instruction.
    CHECK_FALSE(Instr::load_rm_slot(V1, spill(1), 8, false).hasFlag(FLAG_FRAME_SLOT));
    EncoderInstruction asmLocal;
    asmLocal.op = Op::MOV_RM;
    asmLocal.rd = V1;
    asmLocal.disp = 16;
    asmLocal.setFlag(FLAG_FRAME_SLOT);
    CHECK_THROWS_AS(fromEncoder(asmLocal), std::runtime_error);

    // A non-address meaning is read only from its own alternative: a DROP whose type
    // was never set holds the zero address, and reading it as a type id throws instead
    // of answering 0.
    Instruction drop{OpRegistry::DROP};
    CHECK_THROWS_AS(drop.dropTypeId(), std::runtime_error);
    drop.setDropTypeId(7);
    CHECK(drop.dropTypeId() == 7);
    CHECK_THROWS_AS(Instr::global_addr(V1, 0, sym::NO_MODULE).spillSlot(), std::runtime_error);

    // Dump text never throws, whatever the alternative.
    CHECK(operandText(drop) == "droptype=7");
    CHECK(operandText(Instr::lea_r_slot(V1, spill(2))) == "slot=Spill#2");
}

TEST_CASE("mem operand: each segment is its own alternative", "[mem_operand][ir_access]") {
    const ISymbol m = ISymbol::intern("mem_operand_test_module");
    requireRoundTrip(Instr::global_addr(V1, 24, m));
    requireRoundTrip(Instr::tls_addr(V1, 8, m));
    requireRoundTrip(Instr::rodata_addr(V1, 128));

    CHECK(std::holds_alternative<GlobalAddr>(memOperand(Instr::global_addr(V1, 0, m))));
    CHECK(std::holds_alternative<TlsAddr>(memOperand(Instr::tls_addr(V1, 0, m))));
    CHECK(std::holds_alternative<RodataAddr>(memOperand(Instr::rodata_addr(V1, 0))));

    Instruction g = Instr::global_addr(V1, 0, m);
    CHECK_THROWS_AS(setMemOperand(g, RodataAddr{8}), std::runtime_error);
    CHECK_THROWS_AS(setMemOperand(g, RegAddr{V2, NO_REG, 0, 8, 0}), std::runtime_error);
}

TEST_CASE("mem operand: what no alternative expresses is refused", "[mem_operand][ir_access]") {
    CHECK_THROWS_AS(memOperand(Instr::add_ri(V1, V1, 4)), std::runtime_error);

    // A slot on an op with no memory operand has nothing to resolve it.
    Instruction add = Instr::add_ri(V1, V1, 4);
    add.operand = OpndSlot{spill(1), 0};
    CHECK_THROWS_AS(slotAddress(add), std::runtime_error);

    // A slot-form access with an index is the shape SlotAddr leaves out on purpose.
    Instruction indexed = Instr::load_rm_slot(V1, spill(1), 8, false);
    indexed.rs2 = V3;
    CHECK_THROWS_AS(memOperand(indexed), std::runtime_error);
}

TEST_CASE("mem operand: overlap is decided per base kind", "[mem_operand][ir_access]") {
    // Two Local ids two apart are two bytes of one object: a 3-byte struct at rbp-3
    // written as slot(3)+0..1 and slot(1)+0 is read back through slot(3)+2.
    CHECK(mayOverlap(SlotAddr{local(3), 2}, 1, SlotAddr{local(1), 0}, 1) == Overlap::Must);
    CHECK(sameAddress(SlotAddr{local(3), 2}, 1, SlotAddr{local(1), 0}, 1));
    CHECK(mayOverlap(SlotAddr{local(16), 0}, 8, SlotAddr{local(8), 0}, 8) == Overlap::No);

    // Any other kind is an object number: distinct ids never overlap.
    CHECK(mayOverlap(SlotAddr{spill(1), 0}, 8, SlotAddr{spill(2), 0}, 8) == Overlap::No);
    CHECK(mayOverlap(SlotAddr{spill(1), 0}, 8, SlotAddr{local(8), 0}, 8) == Overlap::No);

    // One slot, two fields: the offset is part of the address.
    CHECK(mayOverlap(SlotAddr{spill(1), 0}, 8, SlotAddr{spill(1), 8}, 8) == Overlap::No);
    CHECK_FALSE(sameAddress(SlotAddr{spill(1), 0}, 8, SlotAddr{spill(1), 8}, 8));

    // A partial overlap is a proven overlap and NOT the same address.
    CHECK(mayOverlap(SlotAddr{spill(1), 0}, 8, SlotAddr{spill(1), 4}, 4) == Overlap::Must);
    CHECK_FALSE(sameAddress(SlotAddr{spill(1), 0}, 8, SlotAddr{spill(1), 4}, 4));
    CHECK_FALSE(sameAddress(SlotAddr{spill(1), 0}, 8, SlotAddr{spill(1), 0}, 4));

    // Register addresses compare only with the same base, index, scale and segment.
    const RegAddr p0{V2, V3, 4, 0, 0}, p8{V2, V3, 4, 8, 0};
    CHECK(mayOverlap(p0, 8, p8, 8) == Overlap::No);
    CHECK(sameAddress(p0, 8, RegAddr{V2, V3, 4, 0, 0}, 8));
    CHECK(mayOverlap(p0, 8, RegAddr{V2, V3, 8, 0, 0}, 8) == Overlap::May);
    CHECK(mayOverlap(p0, 8, RegAddr{V4, V3, 4, 0, 0}, 8) == Overlap::May);
    CHECK(mayOverlap(p0, 8, RegAddr{V2, V3, 4, 0, 0x65}, 8) == Overlap::May);
    // Without an index the scale means nothing.
    CHECK(sameAddress(RegAddr{V2, NO_REG, 0, 8, 0}, 8, RegAddr{V2, NO_REG, 4, 8, 0}, 8));

    // A register can point into the frame; a segment cannot.
    CHECK(mayOverlap(p0, 8, SlotAddr{spill(1), 0}, 8) == Overlap::May);
    const ISymbol m1 = ISymbol::intern("mem_operand_m1"), m2 = ISymbol::intern("mem_operand_m2");
    CHECK(mayOverlap(GlobalAddr{m1, 0}, 8, GlobalAddr{m2, 0}, 8) == Overlap::No);
    CHECK(mayOverlap(GlobalAddr{m1, 0}, 8, GlobalAddr{m1, 4}, 8) == Overlap::Must);
    CHECK(mayOverlap(GlobalAddr{m1, 0}, 8, TlsAddr{m1, 0}, 8) == Overlap::No);
    CHECK(mayOverlap(RodataAddr{0}, 8, SlotAddr{spill(1), 0}, 8) == Overlap::No);

    // A width of 0 is a question for the caller, never a default.
    CHECK_THROWS_AS(mayOverlap(p0, 0, p8, 8), std::runtime_error);
}

// The post-coloring slot peepholes on hand-built blocks.
//
// Each pass pairs two slot accesses and acts only if they are the SAME bytes. That
// cannot be decided from the packed slot id alone: a slot address is not just its id,
// an offset within the slot rides beside it (mov_mr_slot_at / load_rm_slot_at, which
// LICM's store promotion and the SysV aggregate homes emit), and the width is part of
// it too. Deciding by id, a store to `[slot + 0]` followed by a reload of `[slot + 8]`
// would read as a redundant reload of what was just stored, and a load of `[slot + 8]`
// folded into an ALU op would come out as `[slot + 0]`. Each case below has a
// positive control -- the same shape at the same bytes, which the pass must still take
// -- so a pass that stops firing altogether cannot pass.

#include <inphorm/x64_regs.h>

#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>            // renderInstr

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>

#include <conphorm/catch.hpp>

#include <memory>

namespace {

// One reachable block holding `ins`, as the post-coloring passes see it.
struct OneBlock {
    Function fn{ISymbol::intern("slot_peephole_test"), nullptr};
    std::unique_ptr<CFG> cfg;
    explicit OneBlock(InstrVec ins) {
        fn.blocks.push_back(std::make_unique<BasicBlock>(ISymbol::intern("entry")));
        fn.blocks[0]->instructions = std::move(ins);
        fn.entryBlock = fn.blocks[0].get();
        cfg = CFG::build(fn);
        for (auto& b : cfg->blocks) b->reachable = true;
    }
    const InstrVec& ins() const { return fn.blocks[0]->instructions; }
};

const FrameSlotId kSlot = makeFrameSlot(FrameSlotKind::Spill, 2);

Instruction storeAt(VReg src, int32_t off, uint8_t w) { return Instr::mov_mr_slot_at(kSlot, src, w, off); }
Instruction loadAt(VReg dst, int32_t off, uint8_t w)  { return Instr::load_rm_slot_at(dst, kSlot, w, false, off); }

} // namespace

TEST_CASE("slot peephole: a reload of other bytes is not redundant", "[slot_peephole]") {
    {   // control: the bytes just stored
        OneBlock b({ storeAt(physGpr(x64::RAX), 8, 8), loadAt(physGpr(x64::RAX), 8, 8) });
        CHECK(dropRedundantSlotReloads(*b.cfg) == 1);
        CHECK(b.ins().size() == 1);
    }
    {   // another offset within the slot
        OneBlock b({ storeAt(physGpr(x64::RAX), 0, 8), loadAt(physGpr(x64::RAX), 8, 8) });
        CHECK(dropRedundantSlotReloads(*b.cfg) == 0);
        CHECK(b.ins().size() == 2);
    }
    {   // another width: an 8-byte reload after a 4-byte store reads 4 bytes the store never wrote
        OneBlock b({ storeAt(physGpr(x64::RAX), 0, 4), loadAt(physGpr(x64::RAX), 0, 8) });
        CHECK(dropRedundantSlotReloads(*b.cfg) == 0);
    }
}

TEST_CASE("slot peephole: a store of other bytes is not a write-back", "[slot_peephole]") {
    {   // control: storing back exactly what was loaded
        OneBlock b({ loadAt(physGpr(x64::RAX), 8, 8), storeAt(physGpr(x64::RAX), 8, 8) });
        CHECK(dropRedundantSlotReloads(*b.cfg) == 1);
    }
    {   // loaded from +8, stored to +0: the store changes memory
        OneBlock b({ loadAt(physGpr(x64::RAX), 8, 8), storeAt(physGpr(x64::RAX), 0, 8) });
        CHECK(dropRedundantSlotReloads(*b.cfg) == 0);
        CHECK(b.ins().size() == 2);
    }
}

TEST_CASE("slot peephole: a store of the register the slot holds is dropped", "[slot_peephole]") {
    const FrameSlotId other = makeFrameSlot(FrameSlotKind::Spill, 3);
    {   // the doubled store
        OneBlock b({ storeAt(physGpr(x64::RCX), 0, 8), storeAt(physGpr(x64::RCX), 0, 8) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 1);
        CHECK(b.ins().size() == 1);
    }
    {   // the write-back of a reload, with unrelated code between
        OneBlock b({ loadAt(physGpr(x64::RCX), 0, 8), Instr::mov_rr(physGpr(x64::R10), physGpr(x64::R11)),
                     Instr::mov_mr_slot_at(other, physGpr(x64::R13), 8, 0), storeAt(physGpr(x64::RCX), 0, 8) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 1);
        CHECK(b.ins().size() == 3);
    }
    {   // the register changed in between: the store writes a new value
        OneBlock b({ loadAt(physGpr(x64::RCX), 0, 8), Instr::add_rr(physGpr(x64::RCX), physGpr(x64::RCX), physGpr(x64::RDX)),
                     storeAt(physGpr(x64::RCX), 0, 8) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 0);
    }
    {   // another store to the slot in between: the slot no longer holds rcx
        OneBlock b({ storeAt(physGpr(x64::RCX), 0, 8), storeAt(physGpr(x64::RDX), 0, 8), storeAt(physGpr(x64::RCX), 0, 8) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 0);
    }
    {   // a Local can be written through a pointer: not tracked
        const FrameSlotId local = makeFrameSlot(FrameSlotKind::Local, 4);
        OneBlock b({ Instr::mov_mr_slot_at(local, physGpr(x64::RCX), 8, 0),
                     Instr::mov_mr_slot_at(local, physGpr(x64::RCX), 8, 0) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 0);
    }
}

TEST_CASE("slot peephole: a reload of a held slot is a register copy", "[slot_peephole]") {
    {   // second reload into another register
        OneBlock b({ loadAt(physGpr(x64::R12), 0, 8), Instr::add_rr(physGpr(x64::RDX), physGpr(x64::RDX), physGpr(x64::RAX)),
                     loadAt(physGpr(x64::R14), 0, 8) });
        REQUIRE(forwardSpillSlotValues(*b.cfg) == 1);
        INFO(renderInstr(b.ins()[2]));
        CHECK(b.ins()[2].op == Op::MOV_RR);
        CHECK(b.ins()[2].rd == physGpr(x64::R14));
        CHECK(b.ins()[2].rs1 == physGpr(x64::R12));
    }
    {   // a reload into the register that holds it is nothing
        OneBlock b({ storeAt(physGpr(x64::R12), 0, 8), Instr::mov_rr(physGpr(x64::R10), physGpr(x64::R11)),
                     loadAt(physGpr(x64::R12), 0, 8) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 1);
        CHECK(b.ins().size() == 2);
    }
    {   // after a 4-byte store the register's upper half is unknown: the reload stays
        OneBlock b({ storeAt(physGpr(x64::R12), 0, 4), loadAt(physGpr(x64::R12), 0, 4) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 0);
    }
    {   // the holder was overwritten: a real reload
        OneBlock b({ loadAt(physGpr(x64::R12), 0, 8), Instr::mov_ri(physGpr(x64::R12), 0), loadAt(physGpr(x64::R14), 0, 8) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 0);
    }
    {   // other bytes of the slot
        OneBlock b({ loadAt(physGpr(x64::R12), 0, 8), loadAt(physGpr(x64::R14), 8, 8) });
        CHECK(forwardSpillSlotValues(*b.cfg) == 0);
    }
}

TEST_CASE("slot peephole: a folded slot load keeps its offset", "[slot_peephole]") {
    // `rcx += [slot + 8]`, then rax (the loaded value) is overwritten, so the load folds.
    OneBlock b({ loadAt(physGpr(x64::RAX), 8, 8), Instr::add_rr(physGpr(x64::RCX), physGpr(x64::RCX), physGpr(x64::RAX)),
                 Instr::mov_ri(physGpr(x64::RAX), 0) });
    REQUIRE(foldSlotLoadIntoAlu(*b.cfg) == 1);
    const Instruction& fused = b.ins()[0];
    INFO(renderInstr(fused));
    CHECK(fused.op == Op::ADD_RM);
    const MemOperand addr = memOperand(fused);
    REQUIRE(std::holds_alternative<SlotAddr>(addr));
    CHECK(std::get<SlotAddr>(addr).slot == kSlot);
    CHECK(std::get<SlotAddr>(addr).offset == 8);
}

TEST_CASE("slot peephole: read-modify-write needs one address", "[slot_peephole]") {
    auto triple = [](int32_t loadOff, int32_t storeOff) {
        return InstrVec{ loadAt(physGpr(x64::RAX), loadOff, 8),
                         Instr::add_rr(physGpr(x64::RAX), physGpr(x64::RAX), physGpr(x64::RDX)),
                         storeAt(physGpr(x64::RAX), storeOff, 8),
                         Instr::mov_ri(physGpr(x64::RAX), 0) };
    };
    {   // control: `[slot + 8] += rdx`
        OneBlock b(triple(8, 8));
        CHECK(fuseSlotRmw(*b.cfg) == 1);
    }
    {   // load +0, store +8: fusing would add into the wrong word
        OneBlock b(triple(0, 8));
        CHECK(fuseSlotRmw(*b.cfg) == 0);
        CHECK(b.ins().size() == 4);
    }
}

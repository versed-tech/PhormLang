// analyzeLoweringClobbers (lowering_clobber_check.h): the code a runtime op's lowering produces
// may use a register as scratch only if every exit gives it back, since clobber masks count the
// op by what it declares. Each case here is a hand-written lowering of an op that declares no
// register written (MFENCE stands in), analyzed as emitLowerRuntimeOps checks a real one. The
// verdict is read directly: a finding recorded through phorm_verify would mark the whole test
// process as having one, which stops it publishing pmods.

#include <inphorm/ir_ops.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>
#include <transphorm/jit_emit_context.h>

#include <transphorm/cfg/transforms/emit_passes.h>
#include <transphorm/cfg/transforms/lowering_clobber_check.h>

#include <conphorm/catch.hpp>

#include <memory>

// The verdict on `seq` lowered in place of an op declaring no register written.
static LoweringClobbers analyzeLowering(InstrVec seq) {
    const Instruction op{Op::MFENCE};
    Function fn{ISymbol::intern("lowered"), nullptr};
    fn.blocks.push_back(std::make_unique<BasicBlock>(ISymbol::intern("entry")));
    BasicBlock& b = *fn.blocks[0];
    b.instructions.push_back(op);
    const JitEmitContext emitCtx;
    LowerCtx ctx{fn, b, 0, b.instructions[0], emitCtx};
    ctx.replaceInstrWith(std::move(seq));
    return analyzeLoweringClobbers(ctx, op);
}

TEST_CASE("Lowering clobber check: scratch saved and restored is clean", "[emit][lowering-clobber]") {
    const VReg r10 = physGpr(x64::R10), r11 = physGpr(x64::R11);
    const LoweringClobbers v = analyzeLowering({Instr::push_r(r10), Instr::push_r(r11), Instr::mov_ri(r10, -1),
                                                Instr::xor_rr(r11, r11, r11), Instr::pop_r(r11), Instr::pop_r(r10)});
    INFO(v.stackLost);
    CHECK(v.clean());
}

TEST_CASE("Lowering clobber check: a scratch register not restored is named", "[emit][lowering-clobber]") {
    const VReg r10 = physGpr(x64::R10);
    const LoweringClobbers v = analyzeLowering({Instr::push_r(r10), Instr::mov_ri(r10, -1)});
    CHECK(v.changed == PhysRegSet{r10});
    CHECK(v.stackLost == "leaves 1 slot(s) pushed");
}

// lower_tls_addr's library form keeps RAX in its destination across a call and swaps them back
// by three XORs: RAX comes back, the destination holds what RAX was set to.
TEST_CASE("Lowering clobber check: an XOR swap restores a register", "[emit][lowering-clobber]") {
    const VReg rax = physGpr(x64::RAX), rcx = physGpr(x64::RCX);
    const LoweringClobbers v = analyzeLowering({Instr::mov_rr(rcx, rax), Instr::mov_ri(rax, 7),
                                                Instr::xor_rr(rax, rax, rcx), Instr::xor_rr(rcx, rcx, rax),
                                                Instr::xor_rr(rax, rax, rcx)});
    CHECK(v.changed == PhysRegSet{rcx});   // RCX holds 7; RAX is its own again
    CHECK(v.stackLost.empty());
}

// A value staged on the stack and read back through [rsp + disp], as the aligned ymm copy does.
TEST_CASE("Lowering clobber check: a value read back from its stack slot", "[emit][lowering-clobber]") {
    const VReg rax = physGpr(x64::RAX), rsp = physGpr(x64::RSP);
    const LoweringClobbers v = analyzeLowering({Instr::push_r(rax), Instr::mov_ri(rax, 5), Instr::mov_rm(rax, rsp, 0),
                                                Instr::add_ri(rsp, rsp, 8)});
    INFO(v.stackLost);
    CHECK(v.clean());
}

TEST_CASE("Lowering clobber check: a VZEROUPPER the op does not declare", "[emit][lowering-clobber]") {
    const LoweringClobbers v = analyzeLowering({Instruction{Op::VZEROUPPER}});
    CHECK(v.ymmUppersLost);
    CHECK(v.changed.empty());
}

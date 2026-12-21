// foldLeaBaseIntoMem (lea_base_fold.h) after lowering: a lea the pipeline marked for the emitter
// (FLAG_FOLD_AFTER_LOWERING) folds into the moves its MEM_ZERO lowered to. A lowered call keeps no
// clobber mask and no return register, so whether it wrote the lea's register is unknown: a read
// of that register after it is the call's value as far as the fold can tell, never the lea's
// address. Each case is hand-written code as the emitter sees it after emitLowerRuntimeOps.

#include <inphorm/ir_ops.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>     // OpRegistry::NOP

#include <transphorm/cfg/transforms/lea_base_fold.h>

#include <conphorm/catch.hpp>

#include <memory>
#include <variant>

// `body` as one block, the lea first, run through the emitter's fold.
static std::unique_ptr<Function> foldedAfterLowering(InstrVec body) {
    auto fn = std::make_unique<Function>(ISymbol::intern("lea_fold"), nullptr);
    fn->useRspAddressing = true;
    fn->blocks.push_back(std::make_unique<BasicBlock>(ISymbol::intern("entry")));
    for (Instruction& in : body) fn->blocks[0]->instructions.push_back(std::move(in));
    foldLeaBaseIntoMem(*fn, LeaFoldStage::AfterLowering, true);
    return fn;
}

// The base and displacement instruction `k` addresses.
static RegAddr addressOf(const Function& fn, size_t k) {
    const MemOperand m = memOperand(fn.blocks[0]->instructions[k]);
    const RegAddr* a = std::get_if<RegAddr>(&m);
    REQUIRE(a != nullptr);
    return *a;
}

// The zeroed temporary's lea, marked by the pipeline run; a 16-byte MEM_ZERO lowered to two stores.
static InstrVec zeroedThroughRax() {
    const VReg rax = physGpr(x64::RAX), rcx = physGpr(x64::RCX), rsp = physGpr(x64::RSP);
    Instruction lea = Instr::lea_r(rax, rsp, 64);
    lea.setFlag(FLAG_FOLD_AFTER_LOWERING);
    return {lea, Instr::mov_ri(rcx, 0), Instr::mov_mr(rax, 0, rcx), Instr::mov_mr(rax, 8, rcx)};
}

// A direct call as lower_call_direct emits it.
static Instruction directCall() {
    Instruction call = Instr::call_r(physGpr(x64::R11));
    call.imm = 943;
    call.setFlag(FLAG_CALL_DIRECT_REL32);
    return call;
}

// The call returns a pointer in RAX and the next load reads through it. Folded as the lea's
// address, the load read the zeroed temporary at [rsp + 64] instead (poker_tourney_test's tied
// prizes printed 0 at -O1 under ARRAY_CHECKED).
TEST_CASE("LeaBaseFold: a read of the register after a lowered call is not the lea's address", "[emit][lea-fold]") {
    InstrVec body = zeroedThroughRax();
    body.push_back(directCall());
    body.push_back(Instr::mov_rm(physGpr(x64::RDX), physGpr(x64::RAX), 0));
    body.push_back(Instr::mov_ri(physGpr(x64::RAX), 0));   // RAX set again: the walk sees it die
    const auto fn = foldedAfterLowering(std::move(body));
    const RegAddr load = addressOf(*fn, 5);
    CHECK(load.base == physGpr(x64::RAX));
    CHECK(load.disp == 0);
    CHECK(fn->blocks[0]->instructions[0].op == Op::LEA_R);   // the lea stays for the stores
}

// Nothing reads the register after the call before it is set again: the stores still fold and
// the lea goes (an argument copied into the outgoing area by a lea'd base, the call taking it).
TEST_CASE("LeaBaseFold: the lea still folds where the register is set again after a lowered call", "[emit][lea-fold]") {
    InstrVec body = zeroedThroughRax();
    body.push_back(directCall());
    body.push_back(Instr::mov_ri(physGpr(x64::RAX), 0));
    const auto fn = foldedAfterLowering(std::move(body));
    CHECK(fn->blocks[0]->instructions[0].op == OpRegistry::NOP);
    const RegAddr first = addressOf(*fn, 2), second = addressOf(*fn, 3);
    CHECK(first.base == physGpr(x64::RSP));
    CHECK(first.disp == 64);
    CHECK(second.base == physGpr(x64::RSP));
    CHECK(second.disp == 72);
}

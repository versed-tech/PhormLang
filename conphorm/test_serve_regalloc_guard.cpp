// Spec-store post-regalloc invariant.
//
// publishSpecKeyed (module_loader.cpp) serializes a built Function into the canonical spec
// store; a consumer imports it pipelined=true, so the HOST skips its backend. The published
// body must therefore already be POST-REGALLOC. If a publish-before-pipeline race hands over a
// still-un-pipelined body, virtual registers (>= NUM_GPRS) reach the consumer and null-base-
// deref at run time far from the origin (the [BADADDR] class). The publish guards against
// this with InstrAccess::firstVirtualReg -- the ground-truth "is this body post-regalloc?"
// check (no surviving virtual register), independent of the `pipelined` flag.
//
// The RACE is timing-dependent and can't be forced to fire 100%. The
// INVARIANT CHECK the guard relies on is deterministic -- these tests pin it: a vreg is
// detected every time, a fully-physical body every time reports clean.
#include <inphorm/encoder_instruction.h> // VReg, NO_REG
#include <inphorm/x64_regs.h>            // x64::RAX, NUM_GPRS

#include <transphorm/ir_access.h>    // InstrAccess::firstVirtualReg
#include <transphorm/ir_core.h>          // Function, BasicBlock
#include <transphorm/ir_instruction.h>   // Instr::mov_ri / mov_rr

#include <conphorm/catch.hpp>

#include <memory>

TEST_CASE("firstVirtualReg: a fully physical body is post-regalloc", "[ir_access][serve][regalloc]") {
    Function fn(ISymbol::intern("t.phys"), nullptr);
    auto b = std::make_unique<BasicBlock>(ISymbol::intern("entry"));
    b->instructions.push_back(Instr::mov_ri(physGpr(x64::RAX), 0));            // rax = 0
    b->instructions.push_back(Instr::mov_rr(physGpr(x64::RCX), physGpr(x64::RAX)));     // rcx = rax  (a physical use)
    fn.blocks.push_back(std::move(b));

    const Instruction* bad = nullptr;
    REQUIRE(InstrAccess::firstVirtualReg(fn, bad) == NO_REG);
    REQUIRE(bad == nullptr);
}

TEST_CASE("firstVirtualReg: a surviving virtual DEF is detected", "[ir_access][serve][regalloc]") {
    Function fn(ISymbol::intern("t.virtdef"), nullptr);
    auto b = std::make_unique<BasicBlock>(ISymbol::intern("entry"));
    const VReg kV = fn.mintGpr(8, false);                             // a pre-regalloc vreg
    b->instructions.push_back(Instr::mov_ri(physGpr(x64::RAX), 0));   // physical, ignored
    b->instructions.push_back(Instr::mov_ri(kV, 0));                  // the un-lowered vreg def
    fn.blocks.push_back(std::move(b));

    const Instruction* bad = nullptr;
    REQUIRE(InstrAccess::firstVirtualReg(fn, bad) == kV);
    REQUIRE(bad != nullptr);
}

TEST_CASE("firstVirtualReg: a surviving virtual USE is detected", "[ir_access][serve][regalloc]") {
    Function fn(ISymbol::intern("t.virtuse"), nullptr);
    auto b = std::make_unique<BasicBlock>(ISymbol::intern("entry"));
    const VReg kV = fn.mintGpr(8, false);                             // a pre-regalloc vreg
    b->instructions.push_back(Instr::mov_rr(physGpr(x64::RAX), kV));  // rax = kV  (vreg as a use)
    fn.blocks.push_back(std::move(b));

    const Instruction* bad = nullptr;
    REQUIRE(InstrAccess::firstVirtualReg(fn, bad) == kV);
    REQUIRE(bad != nullptr);
}

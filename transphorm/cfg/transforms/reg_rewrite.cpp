#include <transphorm/cfg/transforms/reg_rewrite.h>

#include <inphorm/ir_ops.h>      // Op: the zero idiom's operands
#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>   // renderInstr (DUMP_REGREWRITE_FAIL trace), isCallOp
#include <transphorm/phorm_flags.h>  // kDumpRegrewriteFail

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <stdexcept>
#include <string>



VReg RegRewrite::physOf(VReg v) const {
    if (!x64::isVirtualReg(v)) return NO_REG;
    size_t vi = v.num();
    if (vi < gprColors_.size()) {
        int c = gprColors_[vi];
        if (c >= 0) return physGpr(x64::gprColorToPhys(c, useRsp_));
    }
    if (vi < xmmColors_.size()) {
        int c = xmmColors_[vi];
        // XMM colour space is the identity: colour c IS XMM c.
        if (c >= 0) return (c < static_cast<int>(x64::NUM_VEC_REGS)) ? physVec(c) : NO_REG;
    }
    if (vi < maskColors_.size()) {
        int c = maskColors_[vi];
        // Mask colour c is k(c+1): k0 encodes "unmasked" and is never allocated.
        if (c >= 0) return (c < static_cast<int>(x64::kNumMaskColors)) ? physMask(c + 1) : NO_REG;
    }
    return NO_REG;
}

bool RegRewrite::run(CFG& cfg, AnalysisManager& am) {
    am.getResult<ReachabilityAnalysis>(cfg);
    numOperandsRewritten_ = 0;
    numRedundantMovsRemoved_ = 0;

    auto rewriteOperand = [&](VReg& slot) {
        const VReg p = physOf(slot);
        if (p == NO_REG) return;
        slot = p;
        ++numOperandsRewritten_;
    };

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        for (auto& instr : instrs) {
            // Primary operand slots.
            rewriteOperand(instr.rd);
            rewriteOperand(instr.rs1);
            rewriteOperand(instr.rs2);
            rewriteOperand(instr.rs3);
            rewriteOperand(instr.mask);
            // CALL result / RETURN value slots.
            if (VReg* result = instr.callResultSlot()) rewriteOperand(*result);
            if (VReg* value = instr.retValueSlot()) rewriteOperand(*value);
            // CALL argument vector. A call's XMM arguments are marked in xmmArgMask here, while
            // the class is still known: once physical, xmm10 and r10 are both 10, and CC lowering
            // (which sets the mask, after the SSA pipeline) has not run yet, so every reader in
            // between (getXmmUses, copy elimination's liveness) took an XMM argument for a GPR one
            // CC lowering recomputes it.
            const bool call = isCallOp(instr.op);
            for (size_t k = 0; k < instr.callArgs.size(); ++k) {
                VReg& a = instr.callArgs[k];
                const size_t vi = a.num();
                if (call && k < 16 && x64::isVirtualReg(a) && vi < xmmColors_.size() && xmmColors_[vi] >= 0)
                    instr.xmmArgMask |= static_cast<uint16_t>(1u << k);
                rewriteOperand(a);
            }
            // The zero idiom (fpZeroIdioms) names no input until its register is known: it
            // encodes `xorps rd, rd`.
            if (InstrAccess::isUnboundFpZero(instr)) {
                instr.rs1 = instr.rd;
                if (instr.op == Op::VXORPS_ZERO_RR) instr.rs2 = instr.rd;
            }
        }
    }

    // Function-level vreg metadata. CCLowering runs AFTER the SSA
    // pipeline, so it reads
    // these fields post-allocation. Without rewriting them here it
    // would emit `MOV vN, RCX` style ops referencing virtuals that no
    // longer exist anywhere else in the IR — and those vregs survive to
    // the JIT/interpreter as garbage operands.
    if (cfg.function) {
        Function* func = cfg.function;
        // A param vreg that the colourer never assigned a colour means the
        // body never references it (CC-lowering runs AFTER the SSA pipeline,
        // so a param's virtreg only ever enters the IR if the body uses it).
        // Leaving it here makes CC-lowering emit a dead `COPY vN, RCX` whose
        // virtual destination survives into the JIT (`gprName64: vN not
        // lowered` -> `mov BAD_REG, rcx` -> FASM rejects it) / interpreter
        // (out-of-bounds gpr[]). Drop it to NO_REG so CC-lowering's existing
        // `if (virtReg == NO_REG) continue;` skips the dead copy entirely.
        auto fixupMeta = [&](VReg& slot) {
            // A SPILLED param keeps its VIRTUAL name here: cc_lowering homes it
            // by looking up fn->spilledParamSlots[paramVirtRegs[i]] (keyed by
            // the virtual), then emits the entry slot-store. Rewriting it to a
            // physreg would break that lookup, so cc_lowering would emit a
            // normal load instead and every RELOAD of the param would read an
            // unwritten slot. The body's own uses are RELOADs already rewritten
            // above, so the surviving virtual is only the slot-map key.
            if (slot != NO_REG && func->spilledParamSlots.count(slot)) {
                return;
            }
            rewriteOperand(slot);
            if (x64::isVirtualReg(slot)) {
                slot = NO_REG;
            }
        };
        for (VReg& slot : func->paramVirtRegs) {
            fixupMeta(slot);
        }
        if (func->hiddenRetPtrVReg != NO_REG) {
            fixupMeta(func->hiddenRetPtrVReg);
        }
    }

    // Sweep: drop `mov rX, rX` and `copy rX, rX` (same physreg). These
    // arise when the colorer happens to pick the same color for COPY
    // source and destination — exactly the cases the biased coloring
    // hook is designed to capture. With basic greedy coloring some
    // matches happen by luck; this sweep claims those wins.
    //
    // FLAG_PM_LAST migration : a self-COPY that terminates a parallel-
    // marshal group (CC-lowering arg-marshal or genAsmBlock input/output
    // marshal) carries PM_LAST. If we erase the carrier silently, copy_
    // elim_ssa's lookahead loses its parallel-group terminator and falls
    // through to plain sequential emission, mangling any cycle in the
    // surviving members (e.g. asm inputs `in(rax, c), in(rcx, a),
    // in(rdx, b)` with b coloured to RDX: the trailing COPY RDX, RDX dies
    // here with PM_LAST, leaving a RAX<->RCX swap pair that gets
    // serialized into a clobbering sequence). Migrate PM_LAST to the most
    // recent surviving COPY in the same block BEFORE erasing.
    // Single-pass compaction, NOT erase-in-a-loop. `instrs` is a std::vector, so
    // erasing one element shifts the whole tail: dropping k self-moves from an
    // n-instruction block costs O(n*k). At -O0 nearly every instruction in a
    // straight-line expression is a COPY that colours to a self-move, so k ~ n
    // and erasing in a loop is O(n^2) in the expression size.
    //
    // `w` is the write cursor, so `instrs[w-1]` is the most recent SURVIVING
    // instruction.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        size_t w = 0;
        for (size_t r = 0; r < instrs.size(); ++r) {
            Instruction& in = instrs[r];
            // A NARROW self-move is dropped too, although `mov r32, r32` zero-extends:
            // here a narrow MOV_RR only copies a narrow value, read in its low bytes, and
            // a deliberate extension is a MOVX_RR, which is no copySource. EmitPrepare
            // keeps narrow ones because the lowerings after this point may mean them.
            const bool selfMove = in.rd != NO_REG && InstrAccess::copySource(in) == in.rd;
            if (selfMove) {
                if (in.hasFlag(FLAG_PM_LAST) && w > 0) {
                    // Only migrate onto another Op::COPY -- MOV_RR is
                    // already lowered (an earlier RegRewrite pass turned a
                    // COPY into MOV_RR), so attaching PM_LAST there could
                    // falsely engage copy_elim_ssa's parallel-resolve on
                    // an unrelated downstream MOV.
                    Instruction& prev = instrs[w - 1];
                    if (prev.op == Op::COPY) {
                        prev.setFlag(FLAG_PM_LAST);
                    }
                }
                ++numRedundantMovsRemoved_;
                continue;   // dropped
            }
            if (w != r) instrs[w] = std::move(instrs[r]);
            ++w;
        }
        instrs.resize(w);
    }

    // Diagnostic: any BODY operand still a virtual reg after rewrite is an
    // uncolored vreg the colourer/spiller missed -- `rewriteOperand` leaves
    // the slots physOf has no register for untouched, so it would surface at codegen as a garbage
    // register. Flag op + slot so the gap is
    // visible instead of silent. (Param-meta virtuals are handled above and are
    // not body operands, so they don't reach here.)
    {
        auto chk = [&](VReg v, const char* slot, const Instruction& in) {
            if (x64::isVirtualReg(v)) {
                // A surviving virtual is never benign: rewriteOperand leaves only
                // the slots physOf has no register for untouched, i.e. a vreg the colourer/spiller
                // never assigned -- almost always a use of a value with no def
                // (e.g. emitLoad of a zero-size aggregate that emitted nothing).
                // It reaches codegen as `gpr[vN]` (out-of-bounds on the 16-entry
                // file) in the interpreter, or `mov BAD_REG, ...` in the JIT --
                // a silent miscompile that only faults at runtime, and only when
                // layout happens to make the OOB read touch an unmapped page.
                // PHORM_DUMP_REGREWRITE_FAIL: dump the post-coloring IR + whether v
                // is ever DEFINED, so an undefined-value origin is traceable.
                static const bool dumpRegrewriteFail = kDumpRegrewriteFail.asBool();
                if (dumpRegrewriteFail) {
                    bool defined = false;
                    for (auto& b2 : cfg.blocks) {
                        if (!b2->reachable) continue;
                        for (auto& i2 : b2->irBlock->instructions)
                            if (i2.rd == v || i2.callResult() == v) { defined = true; break; }
                    }
                    fprintf(stderr, "[REGREWRITE-DUMP] uncolored v%d (%s) defined-anywhere=%d "
                            "function=%s\n", static_cast<int>(v.num()), slot, defined ? 1 : 0,
                            cfg.function->name.c_str());
                    for (auto& b2 : cfg.blocks) {
                        if (!b2->reachable) continue;
                        fprintf(stderr, "  %s:\n", blockId(b2.get()).c_str());
                        size_t k = 0;
                        for (auto& i2 : b2->irBlock->instructions) {
                            fprintf(stderr, "    [%zu] %s%s\n", k++, renderInstr(i2).c_str(),
                                    (i2.rd == v || i2.rs1 == v || i2.rs2 == v || i2.rs3 == v)
                                        ? "   <-- v" : "");
                        }
                    }
                    fflush(stderr);
                }
                // Throw here so the whole class fails loudly at compile time.
                // renderInstr, not the opcode NUMBER. `op 2` names nothing a reader can
                // act on -- it does not even say which instruction of the several sharing
                // that opcode is at fault -- and this message is the only thing a user
                // sees when the compile fails. The rendered form shows the operands, which
                // is how the undefined name's ROLE (a load's base, a phi arg) is read off
                // the failure instead of reconstructed from a dump.
                throw std::runtime_error(
                    std::string("RegRewrite: uncolored virtual register v") +
                    std::to_string(static_cast<int>(v.num())) + " in operand '" + slot +
                    "' of `" + renderInstr(in) + "`" +
                    " (function " + cfg.function->name.c_str() +
                    ") -- use of an undefined value survived register allocation."
                    " Re-run with PHORM_VERIFY=1 to name the SSA pass that first"
                    " produced the def-less use (strict-ssa-undef).");
            }
        };
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions) {
                chk(in.rd, "rd", in);   chk(in.rs1, "rs1", in);
                chk(in.rs2, "rs2", in); chk(in.rs3, "rs3", in); chk(in.mask, "mask", in);
                chk(in.callResult(), "callResult", in); chk(in.retValue(), "retValue", in);
                for (auto a : in.callArgs) chk(a, "callArg", in);
            }
        }
    }

    CFG_DEBUG_PRINT("RegRewrite",
                    "%s: rewrote %u operands, removed %u redundant moves\n",
                    cfg.function->name.c_str(),
                    numOperandsRewritten_, numRedundantMovsRemoved_);

    return numOperandsRewritten_ > 0 || numRedundantMovsRemoved_ > 0;
}


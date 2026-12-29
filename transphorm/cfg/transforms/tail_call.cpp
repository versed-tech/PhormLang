#include <transphorm/cfg/transforms/tail_call.h>

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kOmitFp (frameless mode)
#include <transphorm/type_info.h>  // TypeInfo::isBuffer/size/isPointer (by-address arg check)

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <unordered_set>
#include <cstdlib>



std::vector<DependencyRunner> TailCallOptimization::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

bool TailCallOptimization::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_PRINT("TCO", "%s: starting\n", cfg.function->name.c_str());

    am.getResult<ReachabilityAnalysis>(cfg);

    bool modified = false;

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        auto& instrs = block->irBlock->instructions;
        if (instrs.size() < 2) continue;

        // Find CALL instruction followed by return sequence.
        // IRGen2 emits: CALL -> RAX, [MOVSXD_RR RAX,RAX], MOV_RR RSP,RBP, POP_R RBP, X86_RET
        // Or for high-level IR: CALL, RETURN
        //
        // We scan backwards from the end looking for this pattern.
        size_t retIdx = instrs.size() - 1;

        // Find the return instruction (X86_RET, LEAVE_FRAME, or RETURN)
        if (instrs[retIdx].op != Op::X86_RET &&
            instrs[retIdx].op != OpRegistry::LEAVE_FRAME &&
            instrs[retIdx].op != OpRegistry::RETURN)
            continue;

        bool isHighLevelReturn = (instrs[retIdx].op == OpRegistry::RETURN);

        // For high-level RETURN: just need CALL right before it
        if (isHighLevelReturn) {
            if (retIdx < 1) continue;
            Instruction& callInstr = instrs[retIdx - 1];
            if (callInstr.op != OpRegistry::CALL) continue;

            // Only apply TCO when the return value comes from the call.
            // Void functions (no return value) are excluded — there's nothing
            // to pass through, and frame reuse can corrupt stack-addressed
            // parameters the callee still references (e.g., move constructors
            // calling memset on a parameter address).
            if (instrs[retIdx].retValue() != NO_REG &&
                callInstr.callResult() != NO_REG &&
                instrs[retIdx].retValue() == callInstr.callResult()) {
                if (!hasStackArgs(cfg, instrs, retIdx - 1)) {
                    callInstr.setFlag(FLAG_TAIL_CALL);
                    modified = true;
                    CFG_DEBUG_PRINT("TCO", "  marked tail call in block %s\n",
                                    block->label().c_str());
                }
            }
            continue;
        }

        // For X86_RET or LEAVE_FRAME: scan backwards past epilogue.
        // The frame-teardown shape depends on the frame-pointer policy, both
        // already concrete here (genFrameExit emits them at IRGen time):
        //   RBP model: [CALL], [ADD_RI RSP,N], [MOVSXD RAX,RAX], MOV_RR RSP,RBP, POP_R RBP, X86_RET
        //   frameless: [CALL], [MOVSXD RAX,RAX], ADD_RI RSP,N_f, [POP_R csr]*, X86_RET (6b)
        //   fused:     [CALL], [ADD_RI RSP,N], [MOVSXD RAX,RAX], LEAVE_FRAME
        // Under frame-pointer omission there is no `MOV RSP,RBP` / `POP RBP`;
        // the `ADD RSP,N_f` IS the teardown and sits where MOV RSP,RBP did.
        // Matching only the RBP shape would stop marking tail calls
        // frameless (the mark is currently inert at runtime, but keep it
        // correct for when a backend honours it).
        bool isLeaveFrame = (instrs[retIdx].op == OpRegistry::LEAVE_FRAME);
        size_t idx = retIdx;

        if (!isLeaveFrame) {
            if (cfg.function->useRspAddressing) {  // per-function frame mode
                // Skip any callee-saved POP_R run (frameless never pushes RBP),
                // then the ADD_RI RSP,N_f frame teardown.
                while (idx >= 1 && instrs[idx - 1].op == Op::POP_R) --idx;
                if (idx < 1 || instrs[idx - 1].op != Op::ADD_RI ||
                    instrs[idx - 1].rd != physGpr(x64::RSP)) continue;
                --idx;
            } else {
                // Skip POP_R RBP
                if (idx < 1 || instrs[idx - 1].op != Op::POP_R) continue;
                --idx;

                // Skip MOV_RR RSP, RBP (frame teardown)
                if (idx < 1 || instrs[idx - 1].op != Op::MOV_RR) continue;
                --idx;
            }
        }

        // Skip any sign/zero extension(s) of the return value. There can be
        // more than one in a row: emitCallReturnExtension adds one after the
        // CALL, and genFrameExit adds another at the return boundary. Both
        // act on RAX so the second is a no-op, but they both appear in the
        // IR — accept any prefix of extensions.
        while (idx >= 1 && instrs[idx - 1].op == Op::MOVX_RR) {
            --idx;
        }

        // Optionally skip ADD_RI RSP, N (shadow space cleanup)
        if (idx >= 1 && instrs[idx - 1].op == Op::ADD_RI &&
            instrs[idx - 1].rd == physGpr(x64::RSP)) {
            --idx;
        }

        // Now idx-1 should be the CALL
        if (idx < 1) continue;
        Instruction& callInstr = instrs[idx - 1];
        if (callInstr.op != OpRegistry::CALL) continue;

        // The CALL must produce a return value. Void calls are excluded
        // (see high-level path comment above).
        if (callInstr.callResult() == NO_REG) continue;

        // Check no stack args feed into the call
        if (hasStackArgs(cfg, instrs, idx - 1)) continue;

        callInstr.setFlag(FLAG_TAIL_CALL);
        modified = true;
        CFG_DEBUG_PRINT("TCO", "  marked x86 tail call in block %s\n",
                        block->label().c_str());
    }

    return modified;
}

bool TailCallOptimization::functionMaterializesFrameAddress(const CFG& cfg,
                                                            bool ignoreFrameSetup) {
    for (const auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        for (const Instruction& in : blkPtr->irBlock->instructions) {
            if (in.op == OpRegistry::STACK_ALLOC) return true;
            // Slot-form frame LEAs (an OpndSlot operand)
            // name a frame slot WITHOUT naming RBP/RSP in rs1, and before
            // FrameFinalize resolves the slot that is the ONLY form an
            // `&local` takes. Testing the concrete bases alone had teeth only
            // because a STACK_ALLOC marker happened to accompany the locals
            // that mattered -- a type needing no cleanup gets no marker.
            if (in.op != Op::LEA_R) continue;
            // Frame SETUP is not an address-of-a-local: the framed prologue
            // establishes the frame pointer with `lea rbp, [rsp + N]`, whose
            // BASE is RSP, so a base-only test matches it in EVERY framed
            // function. The sibcall lowering must discount it or it rejects
            // every sibcall in framed mode (measured: 0 lowered vs 10).
            //
            // TRE discounts it too, which is what lets it run on a framed
            // function at all (every function is framed at -O0). The parameter
            // stays because the two passes ask at different stages and a caller
            // that must NOT discount setup should be able to say so.
            if (ignoreFrameSetup && (in.rd == physGpr(x64::RBP) || in.rd == physGpr(x64::RSP))) continue;
            const MemOperand addr = memOperand(in);
            if (std::holds_alternative<SlotAddr>(addr)) return true;
            const RegAddr* r = std::get_if<RegAddr>(&addr);
            if (r && (r->base == physGpr(x64::RBP) || r->base == physGpr(x64::RSP))) return true;
        }
    }
    return false;
}

bool TailCallOptimization::hasStackArgs(const CFG& cfg, const InstrVec& instrs, size_t callIdx) {
    const Instruction& call = instrs[callIdx];

    static const bool trace = kTcoTrace.asBool();

    // Type-based check (stage-independent, cross-block-immune): a by-value
    // buffer (`T<N>`) or a by-value aggregate > 8 bytes is passed BY ADDRESS
    // per the Win64 ABI -- the pointer targets a temp in THIS frame. TCO would
    // tear the frame down before the callee reads through it. The register scan
    // below only sees the CALL's own block, so a buffer whose materialization
    // sits in an earlier block (e.g. a `<...>`/`{...}` container literal whose
    // per-element ctors were inlined into separate blocks) slips past it; this
    // catches it regardless of where the address was formed. Genuine pointer
    // args (`int*`) are size 8 / isPointer and are NOT flagged here.
    bool anyAddressArg = false;
    for (const TypeInfo* t : call.callArgTypes()) {
        if (!t) continue;
        // A `T&&` argument is a pointer, not a by-value T: it is an
        // address-carrying argument, handled below.
        if (t->isAddressCarriedAsDeclared()) {
            if (trace) fprintf(stderr, "[TCO]       reject: by-address arg type %s\n", t->name.c_str());
            return true;
        }
        // An address can only reach the callee through an argument that CARRIES
        // one. A by-value aggregate built in our frame (`Point pt = ...;
        // return readPoint(pt);`) materializes a frame address to construct the
        // local, but hands over a REGISTER copy -- nothing of ours outlives the
        // teardown, and rejecting it costs a real tail call for no hazard.
        if (t->isPointer() || t->isRvalueRef()) anyAddressArg = true;
    }

    // The sound gate, and the one that matters: an address-carrying argument
    // plus a frame address ANYWHERE in the function. Both halves are necessary
    // -- the type half because a frame address that cannot reach the callee is
    // harmless, the function-wide half because per-argument register chasing
    // CANNOT establish this at the late lowering pass, which runs post-regalloc
    // on physical registers where a register holds many unrelated values (see
    // functionMaterializesFrameAddress). Type information does not have that
    // problem: it is stage-independent and immune to register reuse.
    if (anyAddressArg && functionMaterializesFrameAddress(cfg, /*ignoreFrameSetup*/ true)) {
        if (trace) {
            fprintf(stderr, "[TCO]       reject: address-carrying arg + frame address in function\n");
        }
        return true;
    }

    VRegSet argRegs(call.callArgs.begin(), call.callArgs.end());

    // A by-address (stack-passed) aggregate arg arrives as `LEA argReg,[slot]`
    // that DIRECTLY feeds the call — i.e. the argument register's LAST
    // definition before the call is the LEA/STACK_ALLOC. Only that closest def
    // supplies the value; an EARLIER LEA into the same physical register that
    // is later overwritten is unrelated (e.g. a struct-literal base pointer the
    // register allocator happened to place in a param reg, then reloads the
    // real arg over it). Checking every def -- not just the last -- false-
    // positives and silently suppresses TCO depending on register assignment.
    // The closest def of `reg` at or before the call in this block.
    auto findDef = [&](VReg reg) -> const Instruction* {
        for (size_t i = callIdx; i-- > 0; )
            if (InstrAccess::getDef(instrs[i]) == reg) return &instrs[i];
        return nullptr;
    };

    for (VReg areg : argRegs) {
        // Chase the arg to its origin through marshalling copies, so a stack
        // address that reaches the call THROUGH a copy is still detected:
        //     lea vBuf, [slot] ; mov vArg, vBuf ; call(..., vArg)
        // Checking only vArg's direct def sees a plain MOV and misses the stack
        // address, so TCO would tear down the frame while the callee still
        // reads through the pointer (the callee's prologue pushes over the
        // reclaimed slot). Following the single-source copy chain is precise:
        // it never scans for other defs of a reg, so it cannot hit the
        // physical-reuse false positive above.
        VReg origin = InstrAccess::traceCopyOrigin(areg, findDef);
        const Instruction* def = findDef(origin);
        // Per-argument trace: which register was inspected, what it traced back
        // to, and whether the block held its def. A bare accept/reject cannot
        // distinguish "no stack address here" from "never looked" -- and the
        // difference between those two IS the miscompile. It also makes the
        // post-regalloc unsoundness legible: two argument registers tracing to
        // ONE origin whose nearest def is unrelated arithmetic is the shape
        // of `walk(n - 1, &buf[1])`.
        if (trace) {
            fprintf(stderr, "[TCO]       arg r%d -> origin r%d, local def: %s\n",
                    static_cast<int>(areg.num()), static_cast<int>(origin.num()),
                    def ? renderInstr(*def).c_str() : "(none in this block)");
        }
        if (def) {
            if (def->op == Op::LEA_R || def->op == OpRegistry::STACK_ALLOC) {
                if (trace) fprintf(stderr, "[TCO]       reject: arg-local stack address\n");
                return true;                 // origin is a stack-address materialization
            }
        }
        // A value with no def in this block was computed in an earlier one.
        // Nothing more to check: any frame address it could carry would have
        // been caught by the function-wide gate above, which is why widening
        // this scan across blocks -- tried, and measured firing zero times --
        // is not merely unnecessary but unreachable.
    }
    return false;
}


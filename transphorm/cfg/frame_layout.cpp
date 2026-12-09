#include <transphorm/cfg/frame_layout.h>

#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>          // MemOperand -- the prologue lea's displacement
#include <transphorm/ir_core.h>
#include <transphorm/macro_debug.h>
#include <transphorm/op_registry.h>

#include <string>
#include <stdexcept>
#include <cstdlib>
#include <cstdio>


void FrameLayout::patchPrologue(Function& fn, int64_t subAmount, int32_t rbpDisp,
                                bool patchRbpLea) {
    if (!fn.entryBlock) return;
    for (auto& instr : fn.entryBlock->instructions) {
        if (instr.op == Op::SUB_RI && instr.rd == physGpr(x64::RSP)) {
            instr.imm = subAmount;
        } else if (patchRbpLea && instr.op == Op::LEA_R && instr.rd == physGpr(x64::RBP) &&
                   std::get<RegAddr>(memOperand(instr)).base == physGpr(x64::RSP)) {
            // The prologue's `lea rbp, [rsp + size]`.
            RegAddr setup = std::get<RegAddr>(memOperand(instr));
            setup.disp = rbpDisp;
            setMemOperand(instr, setup);
        } else if (instr.op == OpRegistry::ALLOC_LOCALS) {
            instr.imm = subAmount;
            return;   // ALLOC_LOCALS is the last patched op in the prologue
        }
    }
}

size_t FrameLayout::finalize(CFG& cfg, size_t localsAndSpillsBytes) {
    Function* fn = cfg.function;
    if (!fn) return localsAndSpillsBytes;

    size_t newSize = localsAndSpillsBytes;

    // Detect non-leaf: any CALL / CALL_INDIRECT in any reachable block.
    // `outgoingArgsCount > 0` short-circuits to true — IRGen bumps that
    // count when it emits an overflow-arg marshal, so positive means
    // there's definitely a call somewhere. The IR walk catches the
    // <=4-arg-call case where outgoingArgsCount stays zero.
    bool hasOutgoingCalls = (fn->outgoingArgsCount > 0);
    if (!hasOutgoingCalls) {
        for (auto& blk : cfg.blocks) {
            if (!blk || !blk->reachable || !blk->irBlock) continue;
            for (auto& instr : blk->irBlock->instructions) {
                if (isCallOp(instr.op)) {
                    hasOutgoingCalls = true;
                    break;
                }
                // An `#asm` block containing `CALL name` makes this function a
                // caller too, and the block CANNOT reserve its own shadow
                // space: writing RSP inside a block is forbidden (the A4 unwind
                // invariant), so the host must reserve it on the block's
                // behalf. The call lives in the block's payload as a CALL_R, so
                // neither the test above nor `outgoingArgsCount` sees it -- and
                // a LEAF host with an asm call would then let the callee's
                // 32-byte shadow write land on its own locals.
                if (const AsmBlockPayload* pl = fn->asmPayloadOf(instr)) {
                    for (const auto& inner : pl->instructions) {
                        if (inner.op == Op::CALL_R || inner.op == Op::JMP_R) {
                            hasOutgoingCalls = true;
                            break;
                        }
                    }
                    if (hasOutgoingCalls) break;
                }
            }
            if (hasOutgoingCalls) break;
        }
    }
    // Every call's stack arguments fit the area the frame reserves (numStackArgs counts SLOTS, a
    // by-value object's every one). One that does not writes its last arguments over this
    // function's own locals -- silently, and only visibly where the allocator happened to keep a
    // live value there (uge's engine at -O2 on Linux: the area was one slot short of a call
    // passing a 16-byte struct by value on the stack). Refused here, in every configuration,
    // rather than left to that luck.
    for (auto& blk : cfg.blocks) {
        if (!blk || !blk->reachable || !blk->irBlock) continue;
        for (const auto& instr : blk->irBlock->instructions) {
            if (isCallOp(instr.op) && instr.numStackArgs > fn->outgoingArgsCount)
                throw std::logic_error(std::string("FrameLayout: '") + fn->name.c_str() + "' calls " +
                                       instr.funcName.c_str() + " with " + std::to_string(instr.numStackArgs) +
                                       " stack argument slot(s), but reserves " +
                                       std::to_string(fn->outgoingArgsCount) + " for outgoing arguments");
        }
    }
    if (hasOutgoingCalls) {
        if constexpr (x64::SHADOW_SPACE_SIZE > 0) {
            newSize += x64::SHADOW_SPACE_SIZE;
        }
        newSize += fn->outgoingArgsCount * 8;
    }

    // 16-byte alignment: post-`push rbp` RSP must be 0 mod 16 ahead of
    // any outgoing call. caller_RSP %16 = 8 (call pushed return addr) →
    // push rbp → 0 → sub newSize → -newSize, which must be ≡ 0 (mod 16).
    if (newSize % 16 != 0) newSize = (newSize + 15) & ~size_t(15);
    // K GPR callee-saves are PUSHed between `push rbp` and `sub`,
    // dropping RSP by 8*K. Post-prologue RSP is then `-(8*K + newSize)`, which
    // must be ≡ 0 (mod 16). With newSize 16-aligned above, K odd leaves it
    // ≡ 8 — add 8 to flip the alignment back. K even is already aligned.
    // K counts only the CSRs BETWEEN the frame-pointer push and the SUB
    // (interCsrPushCount): when RBP is itself a pushed GP CSR (frameless GP
    // allocation) it plays the frame-pointer push, so it is excluded here.
    if (fn->frameBuilder.interCsrPushCount() % 2 != 0) newSize += 8;
    fn->stackSize = newSize;

    // Frame-pointer omission: the SUB reserves N_f = newSize + 8.
    // Omitting `push rbp` flips the 16-alignment parity — the RBP-aligned
    // newSize is ≡ -8K, and frameless needs ≡ 8-8K, an exact +8. There is no
    // `lea rbp` to patch, and the epilogue `add rsp, N_f` (in the return
    // blocks) must match the SUB.
    // BUT when RBP is instead pushed as a GP CSR (frameless GP allocation),
    // the `push rbp` is NOT omitted — it is present, as a CSR. So the +8 must
    // be suppressed (its 8 bytes already sit in the CSR pushes); otherwise
    // every RSP-relative slot / stack-param resolves 8 bytes too low. This
    // case uses the framed geometry.
    const bool frameless = fn->useRspAddressing;
    const bool framelessOmitsRbp = frameless && !fn->frameBuilder.rbpIsGprCsr();
    if (kMacroDebug)
        MACRO_LOG("USERSP-read fn='%s' fnPtr=%p useRsp=%d newSize=%d",
                  fn->name.c_str(), (void*)fn, (int)frameless, (int)newSize);
    // LEAF FRAME ELISION lives in `emitElideLeafFrame` (emit pass 1b,
    // transforms/emit_lower_runtime_ops.cpp), NOT here: the elision needs to know
    // whether the function makes a call, and at THIS point in the pipeline that
    // question cannot be answered. `emitLowerRuntimeOps` runs at emit time --
    // long after FrameLayout -- and it is what turns DROP, the memcpy/memset
    // class and SWITCH_BR INTO calls, so a DROP-heavy function would read as
    // "call-free" here, lose the alignment pad, and then get a real call emitted
    // into a misaligned frame with no shadow space.
    const int32_t subAmount =
        static_cast<int32_t>(newSize) + (framelessOmitsRbp ? 8 : 0);
    // Regression guard: a frameless function that pushes RBP as a CSR uses the
    // framed geometry — subAmount must equal newSize (no frameless +8). A
    // silent violation is an off-by-8 on every frame slot.
    if (frameless && fn->frameBuilder.rbpIsGprCsr() &&
        subAmount != static_cast<int32_t>(newSize)) {
        throw std::runtime_error(
            "FrameLayout: frameless function with RBP as a GP CSR must not add "
            "the frameless +8 pad (off-by-8 frame slots)");
    }

    // Re-patch the prologue placeholders. IRGen / patchAllocLocals
    // initially set them to the locals-only size; this is the
    // post-allocation re-stamp with the final frame size including
    // spills, saves, shadow, and outgoing-args overflow.
    patchPrologue(*fn, subAmount, static_cast<int32_t>(newSize), !frameless);

    // Frameless: patch the epilogue `ADD RSP, N_f` in every return block to
    // match the prologue SUB (the RBP model uses `mov rsp,rbp` and needs no
    // patch). The only ADD_RI RSP in the IR is the epilogue (Phorm
    // pre-reserves outgoing args — no per-call sub/add).
    if (frameless) {
        for (auto& blk : cfg.blocks) {
            if (!blk || !blk->reachable || !blk->irBlock) continue;
            for (auto& instr : blk->irBlock->instructions) {
                if (instr.op == Op::ADD_RI && instr.rd == physGpr(x64::RSP)) {
                    instr.imm = static_cast<int64_t>(subAmount);
                }
            }
        }
    }

    return newSize;
}


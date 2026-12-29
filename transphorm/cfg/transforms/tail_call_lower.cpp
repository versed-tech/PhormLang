#include <transphorm/cfg/transforms/tail_call_lower.h>

#include <inphorm/x64_regs.h>     // x64::RSP / RAX

#include <transphorm/callable_registry.h> // CallableInfo::ImplKind
#include <transphorm/ir_access.h>            // endsWithSoleTerminator
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kTco (opt-aware TCO gate)
#include <transphorm/type_registry.h>  // TypeRegistry::withoutConst

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/transforms/tail_call.h>               // TailCallOptimization::hasStackArgs

#include <cstdlib>
#include <cstdio>

// The call-result extension is MOVX RAX, RAX -- it extends the result register IN
// PLACE. A `MOVX RAX, <other>` instead moves a DIFFERENT value into RAX (e.g.
// `return savedValue` loading RBX over a dead trailing call's RAX), so it is NOT
// this call's extension and must STOP the scan -- otherwise we'd misidentify the
// dead trailing CALL as the tail call and return its result instead of savedValue.
static bool isResultExtension(const Instruction& in) {
    return in.op == Op::MOVX_RR && in.rd == physGpr(x64::RAX) && in.rs1 == physGpr(x64::RAX);
}

// A block that is NOTHING BUT a return: the epilogue, the result extension, deleted
// (NOP) slots, and the X86_RET. Reaching one by an unconditional jump is reaching a
// return, which is what makes the fold below behaviour-preserving.
static bool isReturnOnlyBlock(const BasicBlock* bb) {
    const auto& in = bb->instructions;
    if (in.empty() || in.back().op != Op::X86_RET) return false;
    for (size_t i = 0; i + 1 < in.size(); ++i) {
        if (!InstrAccess::isEpilogueOp(in[i]) && !isResultExtension(in[i]) &&
            in[i].op != OpRegistry::NOP) return false;
    }
    return true;
}

// Detects the tail position directly on the final (post-regalloc, post-
// FrameFinalize) IR rather than consuming FLAG_TAIL_CALL. The early
// TailCallOptimization marking runs on pre-regalloc IR cluttered with COPY/MOV
// artifacts its rigid scan can't see through, so the flag is unreliable here.
// The final IR, by contrast, is clean -- the tail block is exactly
//   [arg-setup] CALL -> RAX ; [MOVX RAX,RAX] ; <epilogue> ; X86_RET
// which a short backward scan recognises unambiguously, with the same safety
// guards the early pass used (stack-arg / frame-address-arg). A void result is
// not a guard: `f(x);` as the last statement is a tail call like any other.
bool lowerTailCalls(CFG& cfg) {
    // Opt-aware gate (off @O0, on @O1/O2), overridable via PHORM_TCO / --flag
    // tco, folded into the pmod cache key. Read the PER-COMPILE value off the CFG
    // (cfg.codegen.tco, stamped from PipelineConfig at run() entry) rather than the
    // process-global kTco, so a concurrent compile at a different opt level
    // can't flip it mid-pipeline.
    if (!cfg.codegen.tco) return false;
    static const bool tcoTrace = kTcoTrace.asBool();

    bool changed = false;
    int dbgLowered = 0;
    int dbgRejected = 0;
    // Per-candidate decision trace. A bare lowered=N count cannot answer the
    // only question worth asking of this pass -- "why is THIS call still a
    // CALL" -- so each guard below names itself.
    auto note = [&](ISymbol callee, const char* verdict) {
        if (!tcoTrace) return;
        fprintf(stderr, "[TCO]     %-30s %s\n", callee.c_str(), verdict);
    };
    bool foldedExit = false;
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->irBlock) continue;
        auto& instrs = blkPtr->irBlock->instructions;
        if (instrs.empty()) continue;

        // A tail call whose return sequence sits in a SHARED exit block is still a
        // tail call, and the scan below needs the two adjacent. The inliner's
        // `inline.exit.N` is exactly that shape: inlining a body at a `return f(...)`
        // site leaves `CALL ; jmp inline.exit.N` behind, with the epilogue and the
        // X86_RET in a join block the body's other returns also reach -- so mutual
        // tail recursion that the called-once shrink turns into self recursion would
        // lose its frame reuse and overflow the stack at 1e6 deep.
        //
        // Folding the join in is the same instructions on the same path, minus a jump.
        // This is LLVM's own two-stage shape: isInTailCallPosition requires the call and
        // the return in ONE block, so CodeGenPrepare's dupRetToEnableTailCallOpts folds
        // the return into the predecessor first (FoldReturnIntoUncondBranch). Its gates
        // are the three below -- a return-only block, an UNCONDITIONAL edge into it, and
        // the CALL immediately before that terminator (`Pred->rbegin()->getPrevNode()`).
        //
        // The one gate LLVM does NOT have is ours: it folds a sole predecessor too and
        // lets dead-block cleanup collect the orphan. We run post-RA, where a block with
        // no predecessor breaks BlockLayout, and the sole-predecessor case is already
        // merged upstream by mergeBlockIntoPredecessor -- so requiring a second
        // predecessor costs no tail call.
        if (instrs.back().op == Op::X86_JMP && instrs.size() >= 2 &&
            instrs[instrs.size() - 2].op == OpRegistry::CALL &&
            blkPtr->successors.size() == 1 &&
            endsWithSoleTerminator(blkPtr->irBlock)) {
            CFGBlock* join = blkPtr->successors[0];
            if (join != blkPtr.get() && join->irBlock &&
                join->irBlock == instrs.back().targetBlock() &&
                join->predecessors.size() >= 2 && isReturnOnlyBlock(join->irBlock)) {
                instrs.pop_back();                      // drop `jmp join`
                instrs.insert(instrs.end(), join->irBlock->instructions.begin(),
                              join->irBlock->instructions.end());
                foldedExit = true;
            }
        }

        if (instrs.back().op != Op::X86_RET) continue;

        // Scan backward from X86_RET over the epilogue (frame teardown) and the
        // return-value extension. ONLY those ops may sit between the call and
        // the return for it to be a tail position -- a cleanup CALL, a reload,
        // or any real compute disqualifies it (and is skipped here as not a
        // tail call).
        int callIdx = -1;
        bool sawTeardown = false;
        for (int idx = static_cast<int>(instrs.size()) - 2; idx >= 0; --idx) {
            const Instruction& in = instrs[static_cast<size_t>(idx)];
            if (in.op == OpRegistry::CALL) { callIdx = idx; break; }
            // A NOP is a DELETED instruction -- widenAffineIVs and friends
            // nopify in place rather than erasing. It computes nothing, so it
            // cannot disqualify a tail position; a scan that STOPS at one
            // silently loses a real tail call, and IV widening nopifies near
            // returns.
            if (in.op == OpRegistry::NOP) continue;
            if (InstrAccess::isEpilogueOp(in)) { sawTeardown = true; continue; }
            if (isResultExtension(in)) continue;
            break;   // anything else -> not a clean tail position
        }
        if (callIdx < 0) {
            // A returning block with no CALL at all is simply not a candidate;
            // one whose CALL is buried behind real compute IS interesting, so
            // report that call rather than staying silent.
            for (size_t i = instrs.size(); i-- > 0; ) {
                if (instrs[i].op == OpRegistry::CALL) {
                    ++dbgRejected;
                    note(instrs[i].funcName(), "not-in-tail-position (compute follows the call)");
                    break;
                }
            }
            continue;
        }

        // THE FRAME MUST ACTUALLY BE TORN DOWN ON THIS PATH, and finding the CALL by
        // scanning BACK OVER the teardown does not establish that one was there: the
        // scan tolerates epilogue ops, it never required one.
        //
        // `array._bounds_check` is the shape that breaks. Its normal path is
        // `add rsp,0x28 ; ret`, while the failing path jumps to `_bounds_fail` from a
        // block carrying no teardown at all -- so lowering that jump would leave the
        // callee running 40 bytes low and, because 40 is 8 mod 16, with RSP
        // MISALIGNED, faulting later in a place that looks unrelated (the CRT's
        // aligned SSE stores).
        //
        // Declining is the right answer rather than synthesizing a teardown here: this
        // pass runs post-FrameFinalize precisely so the epilogue ops are already final,
        // and a pass that starts MINTING them would be re-deriving frame geometry that
        // another pass owns. A missed tail call costs a call and a return.
        // "Has a frame" is stackSize OR callee-saved pushes: a function can have no
        // locals and still owe POP_R restores, and jumping away without them leaves
        // the callee on a stack that is both the wrong depth and the wrong parity.
        const bool hasFrame = cfg.function &&
                              (cfg.function->stackSize > 0 ||
                               !cfg.function->frameBuilder.gprCsr.empty());
        if (!sawTeardown && hasFrame) {
            ++dbgRejected;
            note(instrs[static_cast<size_t>(callIdx)].funcName(),
                 "no frame teardown on this path (would jump with the frame still down)");
            continue;
        }

        const Instruction call = instrs[static_cast<size_t>(callIdx)];
        // An extension of the result is dead under TCO only when it is the result's own
        // canonicalization, which our caller redoes at its use: the callee returns exactly the type
        // we return. Returned as another type (`return i64(f())` of an int f, `return size_t(g())`)
        // the extension IS the conversion, and jumping to the callee would return its int unextended.
        bool converts = false;
        for (size_t i = static_cast<size_t>(callIdx) + 1; i + 1 < instrs.size(); ++i) {
            if (isResultExtension(instrs[i]) && cfg.function &&
                TypeRegistry::withoutConst(call.callReturnType()) != TypeRegistry::withoutConst(cfg.function->returnType)) {
                converts = true;
            }
        }
        if (converts) {
            ++dbgRejected;
            note(call.funcName(), "result-converted-after-the-call (returned as another type)");
            continue;
        }
        // Need a direct Phorm callee (the transfer resolves callTarget->function).
        // Intrinsics / native externs / synthetic builtins (e.g. __syn_instantiate)
        // are NOT interpretable as a frame-reusing transfer -- skip them so they
        // stay ordinary CALLs.
        if (!call.callTarget() ||
            call.callTarget()->kind != CallableInfo::ImplKind::FUNCTION) {
            ++dbgRejected;
            note(call.funcName(), "not-a-direct-phorm-callee (intrinsic/extern/synthetic)");
            continue;
        }
        // A void result is NOT a disqualifier: frame reuse corrupting
        // stack-addressed params the callee still references is exactly what the
        // overflow-arg and hasStackArgs guards below test for, and they apply to
        // void and non-void calls alike (`_qsort(a, i+2, hi);` as the last
        // statement is a jump in clang).
        // Stack-passed (overflow) args live in OUR frame, which the tail jump
        // tears down before the callee reads them -- unsafe. By the time this
        // late pass runs, cc_lowering has TRIMMED the CALL's callArgs to the
        // register args and set FLAG_CALL_OVERFLOW_LOWERED, so the arg COUNT no
        // longer reveals overflow (a 5-arg call shows callArgs.size()==4). Check
        // the flag; keep the >4 count as a pre-trim backstop. (Without this, a
        // `return f(a,b,c,d,e)` tail call would zero the 5th arg.)
        if (call.hasFlag(FLAG_CALL_OVERFLOW_LOWERED) || call.callArgs.size() > 4) {
            ++dbgRejected;
            note(call.funcName(), "stack-passed-overflow-args (>4)");
            continue;
        }
        // By-address (frame-slot) args the callee dereferences after teardown.
        if (TailCallOptimization::hasStackArgs(cfg, instrs, static_cast<size_t>(callIdx))) {
            ++dbgRejected;
            note(call.funcName(), "frame-slot-address-arg");
            continue;
        }

        // Erase the CALL and every return-value extension the scan above stepped
        // over: dead under TCO, since the callee produces the final value and returns
        // to OUR caller. The scan admits NOPs, epilogue ops and extensions in ANY
        // order, so this erases by the same predicate over the same span. Walking
        // forward from the call and stopping at the first non-def of the result would
        // leave `movzx rax, ax` behind a NOP (a deleted copy), reading RAX in front of
        // the TAIL_JMP before anything here has written it. The trailing X86_RET is
        // preserved and rewritten to TAIL_JMP below.
        instrs.erase(instrs.begin() + callIdx);
        for (size_t i = static_cast<size_t>(callIdx); i + 1 < instrs.size(); ) {
            if (isResultExtension(instrs[i])) instrs.erase(instrs.begin() + static_cast<std::ptrdiff_t>(i));
            else ++i;
        }

        Instruction tj{OpRegistry::TAIL_JMP};
        tj.setCallTarget(call.callTarget());
        tj.setFuncName(call.funcName());
        tj.callArgs     = call.callArgs;
        tj.setCallArgTypes(call.callArgTypes());
        tj.setCallReturnType(call.callReturnType());   // a clone's relink would fill it from the callee
        tj.xmmArgMask   = call.xmmArgMask;
        tj.setCallResult(NO_REG);          // defines nothing
        instrs.back() = tj;
        changed = true;
        ++dbgLowered;
        note(call.funcName(), "LOWERED -> TAIL_JMP");
    }
    // The fold above removed a jump, so the folding block's successor edge is gone.
    // No block is orphaned (the join keeps another predecessor) and PHIs are long
    // destructed here, so the canonical surgery sequence reduces to this rebuild
    // plus the caller's ChangeKind::Cfg invalidation.
    if (foldedExit) { cfg.rebuildEdges(); changed = true; }

    // Summary last, so it reads as the total under the per-call lines above.
    // Suppressed when the function had no candidate at all: a whole-corpus run
    // is otherwise thousands of "lowered=0 rejected=0" lines with no content.
    if (tcoTrace && (dbgLowered || dbgRejected)) {
        fprintf(stderr, "[TCO] fn=%-28s lowered=%d rejected=%d\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                dbgLowered, dbgRejected);
    }
    return changed;
}

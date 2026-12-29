// ============================================================================
// emit_lower_runtime_ops.cpp -- Pass 1 of the JIT byte-emit prelude.
// ============================================================================
//
// Lowers every registered runtime op (DROP / CORO_YIELD / GLOBAL_ADDR /
// RODATA_ADDR / FUNC_ADDR / CALL / CALL_INDIRECT / SWITCH_BR) into primitive
// IR. Also drops self-MOVs (`mov rN, rN`) as the earliest possible cleanup.
//
// After this pass runs, the byte emitter sees no runtime ops with registered
// lowerings -- only primitive ops it handles via encode_dispatch or
// SelfEmitKind. The runtime-op consumer-side byte handlers in
// jit_emitter_self.cpp are gone ; the lowerings live alongside the renderers
// at the bottom of this file (each lower_X is the IR-layer equivalent of the
// emit_X it replaced).
//
// LowerCtx method implementations live here too (alongside the pass that
// uses them).

#include <inphorm/instr_table.h>
#include <inphorm/x64_regs.h>

#include <platphorm/tls_runtime.h>   // PhormPreemptSlot: the slots PREEMPT_CHECK charges and tests

#include <transphorm/callable_registry.h>
#include <transphorm/ir_access.h>   // InstrAccess::readsFlag / writesFlag, the PREEMPT_CHECK payload
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>
#include <transphorm/jit_compiler.h>      // JitFunctionTable
#include <transphorm/jit_emit_context.h>
#include <transphorm/mem_operand.h>   // RegAddr, setMemOperand
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kLowerTrace
#include <transphorm/target_isa.h>    // targetIsa: the preserving thunk of the target's level
#include <transphorm/type_registry.h>

#include <transphorm/cfg/cfg_debug.h>   // CFG_DEBUG_PRINT: the leaf-frame rebase trace
#include <transphorm/cfg/transforms/emit_passes.h>
#include <transphorm/cfg/transforms/lowering_clobber_check.h>
#include <transphorm/cfg/transforms/zero_stores.h>
#include <transphorm/cfg/verify.h>   // phorm_verify::enabled: the per-op clobber check

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// LowerCtx method implementations.
// ============================================================================

// ============================================================================
// PHORM_LOWER_TRACE -- env gate for the per-mutation diagnostics. Off by
// default ; zero cost when disabled. The infrastructure here paid for
// itself catching the missed-DROP iteration bug in #218 step 7b ; future
// bugs in block-list / instruction-list mutation will likely need the
// same visibility. Don't re-derive it from scratch.
// ============================================================================
inline bool lowerTraceEnabled() {
    static const bool on = kLowerTrace.asBool();
    return on;
}

BasicBlock* LowerCtx::insertBlockAfter(BasicBlock* anchor, ISymbol name) {
    auto newBlk = std::make_unique<BasicBlock>(name);
    BasicBlock* newPtr = newBlk.get();
    auto it = std::find_if(func.blocks.begin(), func.blocks.end(),
        [anchor](const std::unique_ptr<BasicBlock>& p) { return p.get() == anchor; });
    if (it == func.blocks.end()) {
        throw std::runtime_error(
            "LowerCtx::insertBlockAfter : anchor block not present in func.blocks");
    }
    size_t anchorPos = static_cast<size_t>(it - func.blocks.begin());
    size_t sizeBefore = func.blocks.size();
    size_t capBefore  = func.blocks.capacity();
    func.blocks.insert(it + 1, std::move(newBlk));
    insertedBlocks.push_back(newPtr);
    if (lowerTraceEnabled()) {
        std::fprintf(stderr,
            "      insertBlockAfter anchor=%p (%s) pos=%zu newPtr=%p (%s)"
            " size:%zu->%zu cap:%zu->%zu\n",
            (void*)anchor, anchor ? anchor->label.c_str() : "?",
            anchorPos, (void*)newPtr, name.c_str(),
            sizeBefore, func.blocks.size(),
            capBefore, func.blocks.capacity());
    }
    return newPtr;
}

void LowerCtx::replaceInstrWith(InstrVec&& newInstrs) {
    auto& ins = currentBlock.instructions;
    if (instrIndex >= ins.size()) {
        throw std::runtime_error(
            "LowerCtx::replaceInstrWith : instrIndex out of range");
    }
    size_t sizeBefore = ins.size();
    ins.erase(ins.begin() + instrIndex);
    replaced = true;
    replacedCount = newInstrs.size();
    if (!newInstrs.empty()) {
        ins.insert(ins.begin() + instrIndex,
                   std::make_move_iterator(newInstrs.begin()),
                   std::make_move_iterator(newInstrs.end()));
    }
    if (lowerTraceEnabled()) {
        std::fprintf(stderr,
            "      replaceInstrWith blk=%p (%s) instrIndex=%zu newCount=%zu"
            " size:%zu->%zu\n",
            (void*)&currentBlock, currentBlock.label.c_str(),
            instrIndex, newInstrs.size(), sizeBefore, ins.size());
    }
}

BasicBlock* LowerCtx::splitTail(ISymbol tailName) {
    auto tailBlk = std::make_unique<BasicBlock>(tailName);
    auto& ins = currentBlock.instructions;
    if (instrIndex >= ins.size()) {
        throw std::runtime_error(
            "LowerCtx::splitTail : instrIndex out of range");
    }
    size_t curSizeBefore = ins.size();
    // Move everything AFTER the runtime op into tailBlk
    if (instrIndex + 1 < ins.size()) {
        tailBlk->instructions.assign(
            std::make_move_iterator(ins.begin() + instrIndex + 1),
            std::make_move_iterator(ins.end()));
    }
    // Drop the runtime op + the moved instructions from currentBlock
    ins.erase(ins.begin() + instrIndex, ins.end());

    BasicBlock* tailPtr = tailBlk.get();
    auto it = std::find_if(func.blocks.begin(), func.blocks.end(),
        [this](const std::unique_ptr<BasicBlock>& p) {
            return p.get() == &currentBlock;
        });
    if (it == func.blocks.end()) {
        throw std::runtime_error(
            "LowerCtx::splitTail : currentBlock not present in func.blocks");
    }
    size_t anchorPos = static_cast<size_t>(it - func.blocks.begin());
    size_t sizeBefore = func.blocks.size();
    size_t capBefore  = func.blocks.capacity();
    func.blocks.insert(it + 1, std::move(tailBlk));
    tail = tailPtr;
    tailOwnSize = tailPtr->instructions.size();
    if (lowerTraceEnabled()) {
        std::fprintf(stderr,
            "      splitTail blk=%p (%s) instrIndex=%zu curIns:%zu->%zu"
            " tailPtr=%p (%s) tailIns=%zu pos=%zu vec.size:%zu->%zu cap:%zu->%zu\n",
            (void*)&currentBlock, currentBlock.label.c_str(),
            instrIndex, curSizeBefore, ins.size(),
            (void*)tailPtr, tailName.c_str(), tailPtr->instructions.size(),
            anchorPos, sizeBefore, func.blocks.size(),
            capBefore, func.blocks.capacity());
    }
    return tailPtr;
}

// ============================================================================
// Lowerings -- one per registered runtime op. Direct 1:1 translation of the
// retired emit_X byte handlers (jit_emitter_self.cpp pre-#218 step 7b),
// rewritten to append IR primitives instead of bytes.
// ============================================================================

// Helper : `rd = <address of target>`. The field is a zero placeholder and the operand says
// what it addresses; the byte emitter records the fixup (fixup.h), so no lowering bakes an
// address. JIT code and the data it addresses can be any distance apart, so a JIT run loads
// the full address (`movabs rd, imm64`). An image is one linked unit, so it takes the address
// relative to the instruction (`lea rd, [rip + disp32]`): no absolute address in its code is
// what lets a Linux image be position-independent (PIE).
Instruction makeAddr(const JitEmitContext& emitCtx, VReg rd, const InstrOperand& target) {
    if (emitCtx.imageCode) {
        Instruction lea{Op::LEA_R};   // no base, no index: the RIP form (toEncoder)
        lea.rd = rd;
        lea.size = 8;
        lea.setOperand(target);
        return lea;
    }
    Instruction mov = Instr::mov_ri(rd, 0);
    mov.size = 8;
    mov.setOperand(target);
    return mov;
}

bool isSelfRegMove(const Instruction& in) {
    if (in.op != Op::MOV_RR && in.op != Op::COPY) return false;
    return in.rd != NO_REG && in.rd == in.rs1;
}

// GLOBAL_ADDR / RODATA_ADDR : the address (makeAddr), the instruction's own OpndGlobal /
// OpndRodata kept as the fixup's target (where the segment and module bases are applied:
// jitFixupValue, or a relocation's symbol + addend).
void lower_addr_sentinel(LowerCtx& ctx) {
    ctx.replaceInstrWith({
        makeAddr(ctx.emitCtx, ctx.instr.rd, ctx.instr.operand()),
    });
}

// TLS_ADDR : the per-thread block pointer out of the TCB slot, plus this
// threadlocal's module-local offset.
//
//   mov rd, gs:[slotDisp]        (Win64 ; fs: on SysV)  -- absolute, no base
//   add rd, tlsBase[mod] + disp   (elided when the total is 0)
//
// The segment-relative load is the WHOLE point of the design: the TEB slot
// needs no loader participation, which is why it beat initial-exec for
// JIT-emitted code. No sentinel
// patch and no template concern -- the displacement is a process constant, and
// the block address it yields is per-thread by construction rather than baked.
//
// Emitted at EVERY access, never hoisted: an actor fiber can resume on a
// different worker, so a cached block pointer is a pointer into the previous
// worker's block. TLS_ADDR's impure descriptor is what keeps the optimizer
// off it; see tlsAddrDesc in op_registry.cpp.
// A shared library's TLS entry `fn` called for rd: the entry answers in RAX and preserves every
// other register, so RAX is kept in rd across the call and swapped back:
//   mov rd, rax ; lea rax, [rip + entry] ; call rax ; swap rax, rd
static void appendTlsEntryCall(InstrVec& seq, const JitEmitContext& emitCtx, VReg rd, OpndTlsBlockFn fn) {
    const VReg rax = physGpr(x64::RAX);
    auto put = [&](Instruction in) {
        in.size = 8;
        seq.push_back(in);
    };
    if (rd != rax) put(Instr::mov_rr(rd, rax));
    seq.push_back(makeAddr(emitCtx, rax, fn));
    seq.push_back(Instr::call_r(rax));
    if (rd != rax) {
        put(Instr::xor_rr(rax, rax, rd));
        put(Instr::xor_rr(rd, rd, rax));
        put(Instr::xor_rr(rax, rax, rd));
    }
}

void lower_tls_addr(LowerCtx& ctx) {
    // The slot's displacement is the load's fixup (OpndTlsSlot). The JIT applies it at
    // placement through phorm_tls_slot_disp, which reserves the slot on demand: placement
    // runs BEFORE the interpreter arms the runtime on SysV, and the displacement is a
    // process constant independent of the block size, so there is nothing to wait for.
    const TlsAddr tls = std::get<TlsAddr>(memOperand(ctx.instr));
    size_t modBase = ctx.emitCtx.ownTlsBase;
    if (ctx.emitCtx.tlsBlockBase) {
        auto it = ctx.emitCtx.tlsBlockBase->find(tls.module);
        if (it != ctx.emitCtx.tlsBlockBase->end()) modBase = it->second;
    }

#ifdef _WIN32
    constexpr uint8_t kTcbSeg = 0x65;  // GS -- the TEB
#else
    constexpr uint8_t kTcbSeg = 0x64;  // FS -- the SysV thread pointer
#endif
    const VReg rd = ctx.instr.rd;
    InstrVec seq;
    if (ctx.emitCtx.tlsThroughEntry) {
        // A shared library: the slot is the library's own thread-local, so ask the library's
        // entry (the flags are not live across a TLS_ADDR: the add below clobbers them in every
        // other lowering).
        appendTlsEntryCall(seq, ctx.emitCtx, rd, OpndTlsBlockFn{});
    } else if (ctx.emitCtx.imageCode) {
        // An AOT image is linked before the process reserves the slot, so the displacement
        // is a variable the runtime sets at startup, read through rd:
        //   lea rd, [rip + &phorm_tls_slot_disp_value] ; mov rd, [rd] ; mov rd, gs:[rd]
        seq.push_back(makeAddr(ctx.emitCtx, rd, OpndTlsDisp{}));
        seq.push_back(Instr::load_rm(rd, rd, 0, 8, false));
        Instruction load = Instr::load_rm(rd, rd, 0, 8, false);
        load.operandIf<OpndAddr>()->seg = kTcbSeg;
        seq.push_back(load);
    } else {
        Instruction load{Op::MOV_RM};
        load.rd  = rd;
        load.size = 8;
        // Absolute (no base): SIB.base=101 + mandatory disp32, the displacement a fixup.
        load.setOperand(OpndTlsSlot{kTcbSeg});
        seq.push_back(load);
    }

    if (ctx.emitCtx.libraryCode) {
        // A static library's module bases in the block are the final image's, an absolute
        // symbol per module: COFF adds it as an imm32 relocated against
        // it, the offset its addend; ELF loads it through the GOT -- bfd relaxes only a GOT
        // `mov` in a PIE, not an `add`, so it stays a load -- then adds the offset.
#ifdef _WIN32
        Instruction add = Instr::add_ri(rd, rd, 0);
        add.size = 8;
        add.setOperand(OpndTls{tls.module, tls.offset});
        seq.push_back(add);
#else
        Instruction add{Op::ADD_RM};   // rd = rs1 + [rip + disp32]: no base, no index
        add.rd = rd;
        add.rs1 = rd;
        add.size = 8;
        add.setOperand(OpndTls{tls.module, 0});
        seq.push_back(add);
        if (tls.offset != 0) {
            Instruction off = Instr::add_ri(rd, rd, tls.offset);
            off.size = 8;
            seq.push_back(off);
        }
#endif
        ctx.replaceInstrWith(std::move(seq));
        return;
    }
    const int64_t total = static_cast<int64_t>(modBase) + tls.offset;
    if (total != 0) {
        Instruction add = Instr::add_ri(rd, rd, total);
        add.size = 8;
        seq.push_back(add);
    }
    ctx.replaceInstrWith(std::move(seq));
}

// The dispatch-table funcId of a CALL / FUNC_ADDR target (UINT32_MAX if unresolved), by the
// same rule the interpreter uses: callTargetOf.
static uint32_t targetFuncId(const LowerCtx& ctx) {
    if (!ctx.emitCtx.callables)
        throw std::runtime_error("targetFuncId : no callables in emitCtx");
    const CallableInfo* target = callTargetOf(ctx.instr, *ctx.emitCtx.callables);
    return target ? target->funcId : UINT32_MAX;
}

// FUNC_ADDR : `mov r32, funcId32`. x86 zero-extends to r64. The id is a fixup (OpndFuncId):
// the JIT writes it at placement, an image or library object relocates it.
//
// The one exception is library code on ELF, where the id is an absolute symbol the final image
// defines and GNU ld refuses an R_X86_64_32 in a PIE whatever its symbol: there the id is
// `mov r32, [rip + id@GOTPCREL]`, which the linker relaxes to this same `mov r32, imm32`
void lower_func_id_imm32(LowerCtx& ctx) {
    uint32_t targetId = targetFuncId(ctx);
    if (targetId == UINT32_MAX) {
        throw std::runtime_error(
            std::string("lower_func_id_imm32 : target '")
            + ctx.instr.funcName().c_str()
            + "' not in dispatch table");
    }
#ifndef _WIN32
    if (ctx.emitCtx.libraryCode) {
        Instruction load{Op::MOV_RM};
        load.rd = ctx.instr.rd;
        load.size = 4;
        load.setOperand(OpndFuncId{targetId});
        ctx.replaceInstrWith({std::move(load)});
        return;
    }
#endif
    Instruction mov = Instr::mov_ri(ctx.instr.rd, 0);
    mov.size = 4;
    mov.setOperand(OpndFuncId{targetId});
    ctx.replaceInstrWith({std::move(mov)});
}

// SWITCH_BR : for each case k emit `cmp rs1, k.caseValue ; je k.target` ;
// then a final `jmp default`. Pure primitive splat -- no sentinel, no block
// split, no shadow space.
void lower_switch_br(LowerCtx& ctx) {
    VReg tagReg = ctx.instr.rs1;
    if (!ctx.instr.targetBlock()) {
        throw std::runtime_error("lower_switch_br : null default target");
    }
    InstrVec seq;
    seq.reserve(ctx.instr.switchCases().size() * 2 + 1);
    for (const auto& c : ctx.instr.switchCases()) {
        if (!c.target) {
            throw std::runtime_error("lower_switch_br : case has null target");
        }
        // Compare at the scrutinee width (SWITCH_BR.size) so a negative case
        // const matches -- a 64-bit `cmp` sign-extends the imm while the int
        // scrutinee is zero-extended. The CMP_RI encoder honors instr.size.
        Instruction cmp = Instr::cmp_ri(tagReg, c.caseValue);
        cmp.size = ctx.instr.size;
        seq.push_back(cmp);
        seq.push_back(Instr::je(c.target));
    }
    seq.push_back(Instr::jmp(ctx.instr.targetBlock()));
    ctx.replaceInstrWith(std::move(seq));
}

// DROP never reaches emit: expandDropsToCalls replaces every one with a null check and a
// CALL of the destructor before the backend. Registered so reaching it is a named error.
void lower_drop(LowerCtx& ctx) {
    throw std::runtime_error(std::string("DROP reached emit in '") + ctx.func.name.c_str() +
                             "': expandDropsToCalls replaces every DROP: " + renderInstr(ctx.instr));
}

// CORO_YIELD : pushes the yield value to RCX, shadow-space, sentinel-patched
// dispatch, restores rsp. No null guard, no block split.
void lower_coro_yield(LowerCtx& ctx) {
    const JitEmitContext& emitCtx = ctx.emitCtx;
    if (emitCtx.trace) {
        throw std::runtime_error("lower_coro_yield : trace path not implemented");
    }
    if (!emitCtx.callables) {
        throw std::runtime_error("lower_coro_yield : no callables in emitCtx");
    }
    CallableInfo* yieldCallable = emitCtx.callables->builtins().coro_yield;
    if (!yieldCallable || yieldCallable->funcId == UINT32_MAX) {
        throw std::runtime_error(
            "lower_coro_yield : coro_yield builtin missing or unresolved");
    }
    uint32_t funcId = yieldCallable->funcId;

    VReg argReg = physGpr(x64::PARAM_REG[0]);   // yield value : Win64 RCX / SysV RDI
    VReg rsp = physGpr(x64::RSP);
    VReg r10 = physGpr(x64::R10);
    // Shadow space only exists on Win64 (SHADOW_SPACE_SIZE 32 vs 0). Both values
    // are 16-aligned, so reserving it preserves the pre-CALL rsp alignment; on
    // SysV there is nothing to reserve (the single reg arg needs no stack).
    const int shadow = static_cast<int>(x64::SHADOW_SPACE_SIZE);

    InstrVec seq;
    seq.reserve(8);
    if (ctx.instr.rs1 != argReg) {
        seq.push_back(Instr::mov_rr(argReg, ctx.instr.rs1));
    }
    if (shadow) seq.push_back(Instr::sub_ri(rsp, rsp, shadow));
    seq.push_back(makeAddr(emitCtx, r10, OpndTableEntry{funcId, false}));
    seq.push_back(Instr::mov_rm(r10, r10, 0));
    seq.push_back(Instr::call_r(r10));
    if (shadow) seq.push_back(Instr::add_ri(rsp, rsp, shadow));
    ctx.replaceInstrWith(std::move(seq));
}

// CALL (direct, by-name). Variadic-ABI muxer : when FLAG_CALL_VARIADIC is set
// and xmmArgMask has bits, mirror the FP arg from xmmN to its paired GPR
// param register (Win64 requires variadic FP args in BOTH XMM and GPR).
// Then sentinel-patched dispatch.
void lower_call_direct(LowerCtx& ctx) {
    const JitEmitContext& emitCtx = ctx.emitCtx;
    uint32_t funcId = targetFuncId(ctx);
    if (funcId == UINT32_MAX) {
        throw std::runtime_error(
            std::string("lower_call_direct : callTarget missing or unresolved for '")
            + ctx.instr.funcName().c_str() + "' ("
            + (ctx.instr.callTarget() ? "callTarget set, funcId=UINT32_MAX" : "callTarget=null")
            + ") in '" + ctx.func.name.c_str() + "'");
    }
    if (ctx.instr.callTarget() && ctx.instr.callTarget()->kind == CallableInfo::ImplKind::INTRINSIC &&
        emitCtx.funcTable &&
        emitCtx.funcTable->getEntry(ctx.instr.callTarget()->funcId) == nullptr) {
        // NAMED, because the bare message sent two readers in a row to the wrong
        // intrinsic. "An interpreter-only intrinsic" describes a class; which one it was
        // is the only part that tells you whether it needs a dispatch entry, and the
        // caller's own name is what locates the source line.
        throw std::runtime_error(
            std::string("lower_call_direct : '") + ctx.instr.funcName().c_str()
            + "' is an interpreter-only intrinsic (no dispatch-table entry for funcId "
            + std::to_string(ctx.instr.callTarget()->funcId) + ")");
    }
    const VReg r10 = InstrAccess::kCallDispatchScratch;   // every clobber mask counts it
    VReg r11 = physGpr(x64::R11);

    InstrVec seq;
    seq.reserve(8);

    if (ctx.instr.hasFlag(FLAG_CALL_VARIADIC) && ctx.instr.xmmArgMask) {
#ifdef _WIN32
        // Win64 varargs: each FP arg must ALSO appear in the paired GPR param
        // register (RCX/RDX/R8/R9), so mirror xmmN -> paramGpr[N].
        static const int8_t paramGpr[] = {
            x64::RCX, x64::RDX, x64::R8, x64::R9 };
        for (int ai = 0; ai < 4; ++ai) {
            if (!(ctx.instr.xmmArgMask & (1u << ai))) continue;
            seq.push_back(Instr::movq_rx(
                physGpr(paramGpr[ai]),
                physVec(ai)));
        }
#else
        // SysV varargs: FP args stay in the XMM param registers (CC lowering
        // already placed them there). AL must carry the count of vector
        // registers used so the callee's register-save area / va_start is
        // correct. xmmArgMask has a bit per FP register arg of the lowered
        // callArgs, so its popcount is the exact SSE-register count.
        int fpCount = 0;
        for (size_t ai = 0; ai < ctx.instr.callArgs.size(); ++ai)
            if (ctx.instr.xmmArgMask & (1u << ai)) ++fpCount;
        seq.push_back(Instr::mov_ri(physGpr(x64::RAX), fpCount));
#endif
    }

    // B-direct eligibility. The target is B-eligible iff jitDirectCallFuncIds is
    // present (real-address, non-template, PHORM_NO_DIRECT_CALL-off compile)
    // AND this funcId is in it -- i.e. an in-module Phorm function that
    // receives a final JIT setEntry in THIS compileAll, so its code-cache
    // address is final-and-in-rel32-range by Pass 4. That set is exactly the
    // JIT-eligible subset Pass 4 already direct-binds; we never broaden it.
    // Everything else (intrinsics / externs / imported-template / trampoline-
    // only) stays on the 16-byte indirect path, recorded so Pass 4 can still
    // overwrite it where the entry lands in range (legacy #78 behaviour).
    const bool bEligible =
        emitCtx.jitDirectCallFuncIds != nullptr &&
        emitCtx.jitDirectCallFuncIds->count(funcId) != 0;

    if (bEligible) {
        // 5-byte `E8 <rel32>` direct call. The byte emitter intercepts this
        // CALL_R (FLAG_CALL_DIRECT_REL32) and emits E8 + a 4-byte rel32
        // placeholder, recording a Direct reloc with `imm` = funcId. rd is a
        // dead caller-saved scratch (never read -- the emitter replaces the
        // whole instruction); no table load, no indirection, no padding.
        Instruction call = Instr::call_r(r11);
        call.imm = static_cast<int64_t>(funcId);
        call.setFlag(FLAG_CALL_DIRECT_REL32);
        seq.push_back(std::move(call));
        ctx.replaceInstrWith(std::move(seq));
        return;
    }

    // 16-byte indirect dispatch. The leading movabs's operand is a CALL-SITE table entry,
    // which Pass 4 may rewrite to `call rel32` + NOP padding once the callee is placed.
    seq.push_back(makeAddr(emitCtx, r10, OpndTableEntry{funcId, true}));
    seq.push_back(Instr::mov_rm(r10, r10, 0));
    Instruction call = Instr::call_r(r10);
    call.setCallTarget(ctx.instr.callTarget());   // for the listing, which names the callee
    seq.push_back(std::move(call));
    ctx.replaceInstrWith(std::move(seq));
}

// CALL_INDIRECT : load the table base, index by funcId in rs1, call.
//   mov r11, &table               (fixup)
//   mov r10, [r11 + rs1*8]
//   call r10
// Actor code (FLAG_ACTOR_DISPATCH) first maps the funcId to its charging version's:
//   mov r11, &actorIds            (fixup)
//   mov r10, [r11 + rs1*8]
//   mov r11, &table               (fixup)
//   mov r10, [r11 + r10*8]
//   call r10
// rs1 is read before r10 is written, and the dispatch already writes r11 before reading rs1.
void lower_call_indirect(LowerCtx& ctx) {
    VReg r10 = physGpr(x64::R10);
    VReg r11 = physGpr(x64::R11);

    InstrVec seq;
    seq.reserve(5);
    VReg index = ctx.instr.rs1;
    if (ctx.instr.hasFlag(FLAG_ACTOR_DISPATCH)) {
        seq.push_back(makeAddr(ctx.emitCtx, r11, OpndActorIds{}));
        seq.push_back(Instr::mov_rm(r10, /*base=*/r11, /*index=*/index, /*scale=*/8, /*disp=*/0));
        index = r10;
    }
    seq.push_back(makeAddr(ctx.emitCtx, r11, OpndTableBase{}));
    // mov r10, [r11 + index*8]
    seq.push_back(Instr::mov_rm(r10, /*base=*/r11, /*index=*/index, /*scale=*/8, /*disp=*/0));
    seq.push_back(Instr::call_r(r10));
    ctx.replaceInstrWith(std::move(seq));
}

// TAIL_JMP (TCO frame-reuse transfer). The function epilogue has already run in
// this block, so RSP points at the return address our caller supplied; we now
// transfer to the callee WITHOUT a call (no return-address push) so the callee
// reuses this frame and returns to OUR caller. Indirect via the dispatch table:
//   mov r10, &table[funcId]   (fixup)
//   mov r10, [r10]
//   jmp r10                   (FF /4)
// The table entry is NOT a call site: the Pass-4 indirect->direct upgrade emits an `E8`
// CALL, which would be wrong for a tail jmp.
void lower_tail_jmp(LowerCtx& ctx) {
    const JitEmitContext& emitCtx = ctx.emitCtx;
    if (!ctx.instr.callTarget() || ctx.instr.callTarget()->funcId == UINT32_MAX) {
        throw std::runtime_error(
            "lower_tail_jmp : callTarget missing or unresolved");
    }
    uint32_t funcId = ctx.instr.callTarget()->funcId;
    const VReg r10 = InstrAccess::kCallDispatchScratch;   // every clobber mask counts it
    VReg r11 = physGpr(x64::R11);

    InstrVec seq;

    // B-direct : a 5-byte `E9 <rel32>` direct jmp (mirrors lower_call_direct's
    // E8 path). Eligible iff the callee is an in-module Phorm function that
    // receives a final JIT setEntry in THIS compileAll -- the hot self / in-
    // module tail-recursion case -- so its code address is final and in rel32
    // range by Pass 4. The byte emitter rewrites JMP_R+FLAG_CALL_DIRECT_REL32 to
    // `E9 rel32` and records a Direct reloc Pass 4 stamps (rel32 = target -
    // (site+5), identical math to the E8 call). rd (r11) is a dead scratch --
    // the emitter replaces the whole instruction. No table load, no indirection,
    // and (unlike `push;ret`) no return-stack-buffer misprediction.
    const bool bEligible =
        emitCtx.jitDirectCallFuncIds != nullptr &&
        emitCtx.jitDirectCallFuncIds->count(funcId) != 0;
    if (bEligible) {
        Instruction j = Instr::jmp_r(r11);
        j.imm = static_cast<int64_t>(funcId);
        j.setFlag(FLAG_CALL_DIRECT_REL32);
        seq.push_back(std::move(j));
        ctx.replaceInstrWith(std::move(seq));
        return;
    }

    // Indirect through the dispatch table; not a call site (see above).
    seq.reserve(3);
    seq.push_back(makeAddr(emitCtx, r10, OpndTableEntry{funcId, false}));
    seq.push_back(Instr::mov_rm(r10, r10, 0));
    Instruction jmp = Instr::jmp_r(r10);
    jmp.setCallTarget(ctx.instr.callTarget());   // for the listing, which names the callee
    seq.push_back(std::move(jmp));
    ctx.replaceInstrWith(std::move(seq));
}

// Vector load/store builders. VMOVDQU/VMOVDQA load : xmm/ymm rd <- [base+off]
// (MemBasePos::Rs1). Store : [base+off] <- xmm/ymm rs1 (MemBasePos::Rd). Width
// rides on instr.size (16 -> VEX.128, 32 -> VEX.256) ; rs2/rs3 stay NO_REG for
// the simple [base+disp] form used here.
Instruction vec_load(Op op, VReg xd, VReg base, int32_t off, uint8_t w) {
    Instruction i{op}; i.rd = xd; i.size = w;
    setMemOperand(i, RegAddr{base, NO_REG, 0, off, 0});
    return i;
}
Instruction vec_store(Op op, VReg base, int32_t off, VReg xs, uint8_t w) {
    Instruction i{op}; i.rs1 = xs; i.size = w;
    setMemOperand(i, RegAddr{base, NO_REG, 0, off, 0});
    return i;
}

// Aligned large-copy -- the "be your own memcpy" reference path, matching the
// structure of the platform's own memcpy AVX loop (unaligned head + tail,
// destination aligned to 32, unaligned loads + ALIGNED stores, YMM). Unlike the
// straight-line tiers the aligned-chunk count depends on the RUNTIME alignment
// of dst (only the SIZE is a compile-time constant), so it's a genuine runtime
// loop with a back-edge, built as CFG blocks (mirrors lower_drop's surgery) :
//   [head]     copy the first 32 bytes UNALIGNED -> covers everything before
//              dst's first 32-byte boundary.
//   [setup]    rax = (dst + 31) & ~31   (first 32-aligned dst address)
//              rcx = src + (rax - dst)  (matching src pointer)
//              rdx = dst + n - 32       (last 32-chunk store address)
//              r11 = rdx - 96           (last 128-block store address)
//   [main]     while rax <= r11 : copy FOUR aligned 32-byte chunks (128 B/iter)
//              -> one branch per 128 bytes instead of per 32 (the loop-overhead
//              win ; real memcpy unrolls 8x/256B with 4 distinct ymm regs, we
//              reuse the one allocator-given ymm and lean on OoO renaming).
//   [cleanup]  while rax <= rdx : copy ONE 32-byte chunk (the 0..3 chunk tail
//              the 128-block loop left).
//   [tail]     copy the last 32 bytes UNALIGNED at dst+n-32 (overlaps the last
//              chunk -- harmless) ; one VZEROUPPER retires the AVX-dirty state
//              (amortized over the whole copy).
// rax/rcx/rdx/r8/r9/r11 are stack-saved+restored ; dst/src VALUES are staged on
// the stack and loaded into r8/r9, so the allocator's placement of dst/src into
// any of those regs is handled (same robustness trick as the rep tier). n > 256
// (classifyCopyTier's Ymm floor), so head/tail never underflow and disp32s fit.
void emitAlignedYmmCopy(LowerCtx& ctx, VReg dst, VReg src, VReg ymm, size_t n) {
    VReg rax = physGpr(x64::RAX), rcx = physGpr(x64::RCX);
    VReg rdx = physGpr(x64::RDX), r8 = physGpr(x64::R8);
    VReg r9  = physGpr(x64::R9),  r11 = physGpr(x64::R11);
    VReg rsp = physGpr(x64::RSP);
    int32_t tailOff = static_cast<int32_t>(n - 32);
    const uint8_t W = 32;

    // Block surgery : currentBlock -> mainHdr -> mainBody -> clnHdr -> clnBody
    //                 -> done. splitTail moves the post-MEM_COPY continuation
    // into `done`. insertBlockAfter keeps them in that linear order so every
    // fall-through (currentBlock->mainHdr, mainHdr->mainBody after its `ja`,
    // clnHdr->clnBody after its `ja`) is adjacent ; only the two back-edges and
    // the two `ja`-to-later targets are real jumps.
    std::vector<BasicBlock*> origSucc = ctx.currentBlock.successors;
    BasicBlock* done    = ctx.splitTail(ISymbol::intern("memcpy.done"));
    BasicBlock* mainHdr = ctx.insertBlockAfter(&ctx.currentBlock, ISymbol::intern("memcpy.main.hdr"));
    BasicBlock* mainBody= ctx.insertBlockAfter(mainHdr, ISymbol::intern("memcpy.main.body"));
    BasicBlock* clnHdr  = ctx.insertBlockAfter(mainBody, ISymbol::intern("memcpy.cln.hdr"));
    BasicBlock* clnBody = ctx.insertBlockAfter(clnHdr, ISymbol::intern("memcpy.cln.body"));

    done->successors = origSucc;
    for (BasicBlock* s : origSucc)
        for (BasicBlock*& p : s->predecessors)
            if (p == &ctx.currentBlock) { p = done; break; }
    ctx.currentBlock.successors = { mainHdr };
    mainHdr->successors  = { mainBody, clnHdr };
    mainBody->successors = { mainHdr };           // back-edge
    clnHdr->successors   = { clnBody, done };
    clnBody->successors  = { clnHdr };            // back-edge
    mainHdr->predecessors  = { &ctx.currentBlock, mainBody };
    mainBody->predecessors = { mainHdr };
    clnHdr->predecessors   = { mainHdr, clnBody };
    clnBody->predecessors  = { clnHdr };
    done->predecessors     = { clnHdr };

    // --- currentBlock : stage dst/src, save scratch, head copy, alignment setup.
    auto& pre = ctx.currentBlock.instructions;
    pre.push_back(Instr::push_r(dst));            // [.. dst]      (stage value)
    pre.push_back(Instr::push_r(src));            // [.. dst src]  (stage value)
    pre.push_back(Instr::push_r(rax));            // save scratch
    pre.push_back(Instr::push_r(rcx));
    pre.push_back(Instr::push_r(rdx));
    pre.push_back(Instr::push_r(r8));
    pre.push_back(Instr::push_r(r9));
    pre.push_back(Instr::push_r(r11));            // 8 pushes = 64 bytes
    pre.push_back(Instr::mov_rm(r8, rsp, 56));    // r8 = dst (staged, 7 slots up)
    pre.push_back(Instr::mov_rm(r9, rsp, 48));    // r9 = src
    pre.push_back(vec_load (Op::VMOVDQU_RM, ymm, r9, 0, W));   // head: unaligned [0,32)
    pre.push_back(vec_store(Op::VMOVDQU_MR, r8, 0, ymm, W));
    pre.push_back(Instr::lea_r(rax, r8, 31));     // rax = (dst + 31) & ~31
    pre.push_back(Instr::and_ri(rax, rax, -32));
    pre.push_back(Instr::mov_rr(rcx, rax));       // rcx = src + (rax - dst)
    pre.push_back(Instr::sub_rr(rcx, rcx, r8));
    pre.push_back(Instr::add_rr(rcx, rcx, r9));
    pre.push_back(Instr::lea_r(rdx, r8, tailOff)); // rdx = dst + n - 32
    pre.push_back(Instr::lea_r(r11, rdx, -96));    // r11 = dst + n - 128 (last 128-block)
    pre.push_back(Instr::jmp(mainHdr));

    // one aligned 32-byte chunk at byte offset `off` from rax/rcx.
    auto chunk = [&](InstrVec& v, int32_t off) {
        v.push_back(vec_load (Op::VMOVDQU_RM, ymm, rcx, off, W));  // unaligned load
        v.push_back(vec_store(Op::VMOVDQA_MR, rax, off, ymm, W));  // ALIGNED store
    };

    // --- main : 128 bytes / iteration.
    mainHdr->instructions.push_back(Instr::cmp_rr(rax, r11));
    mainHdr->instructions.push_back(Instr::ja(clnHdr));        // < 128 left -> cleanup
    chunk(mainBody->instructions, 0);
    chunk(mainBody->instructions, 32);
    chunk(mainBody->instructions, 64);
    chunk(mainBody->instructions, 96);
    mainBody->instructions.push_back(Instr::add_ri(rax, rax, 128));
    mainBody->instructions.push_back(Instr::add_ri(rcx, rcx, 128));
    mainBody->instructions.push_back(Instr::jmp(mainHdr));

    // --- cleanup : 32 bytes / iteration for the 0..3 remaining chunks.
    clnHdr->instructions.push_back(Instr::cmp_rr(rax, rdx));
    clnHdr->instructions.push_back(Instr::ja(done));           // rax > last-start -> done
    chunk(clnBody->instructions, 0);
    clnBody->instructions.push_back(Instr::add_ri(rax, rax, 32));
    clnBody->instructions.push_back(Instr::add_ri(rcx, rcx, 32));
    clnBody->instructions.push_back(Instr::jmp(clnHdr));

    // --- done : overlapping tail + vzeroupper + restore, PREPENDED before the
    //     original continuation splitTail moved here.
    InstrVec epi;
    epi.push_back(vec_load (Op::VMOVDQU_RM, ymm, r9, tailOff, W));  // tail: unaligned last 32
    epi.push_back(vec_store(Op::VMOVDQU_MR, r8, tailOff, ymm, W));
    epi.push_back(Instruction{Op::VZEROUPPER});
    epi.push_back(Instr::pop_r(r11));             // restore scratch
    epi.push_back(Instr::pop_r(r9));
    epi.push_back(Instr::pop_r(r8));
    epi.push_back(Instr::pop_r(rdx));
    epi.push_back(Instr::pop_r(rcx));
    epi.push_back(Instr::pop_r(rax));
    epi.push_back(Instr::add_ri(rsp, rsp, 16));   // discard staged dst/src
    auto& dn = done->instructions;
    dn.insert(dn.begin(),
              std::make_move_iterator(epi.begin()),
              std::make_move_iterator(epi.end()));
}

// The VEX.128 tier's pieces of an n-byte copy or fill, in order: `widest`-byte chunks where
// widenBlockMoves gave the op a wider scratch (else 16), halving down to 16-byte ones, then
// an 8 and a 4 as needed (classifyCopyTier / classifyZeroTier give this tier only
// n % 4 == 0). No byte is written twice. An overlapping final 16-byte chunk (n - 16)
// did: a 24-byte struct went out as [0,16) and [8,24), and a 16-byte load of [0,16)
// then overlapped the younger store only in part, so it could not be forwarded and
// waited for both stores to reach the cache. Every by-value struct argument read by its
// callee paid that (bench/kernels/vec3_args.phorm vec3_forward ~1100 us against ~505
// with 8-byte chunks, 2026-12-19). gcc copies 24 bytes as 16 + 8 for the same reason.
struct Vec128Piece { int32_t off; uint8_t width; Op load; Op store; };
static std::vector<Vec128Piece> vec128Pieces(size_t n, uint8_t widest) {
    std::vector<Vec128Piece> pieces;
    size_t off = 0;
    for (uint8_t w = std::max<uint8_t>(widest, 16); w >= 16; w /= 2)
        while (n - off >= w) {
            pieces.push_back({static_cast<int32_t>(off), w, Op::VMOVDQU_RM, Op::VMOVDQU_MR});
            off += w;
        }
    static const bool noOverlap = kVec128NoOverlap.asBool();
    if (!noOverlap && off < n) {   // the overlapping final chunk, for the A/B (vec128-no-overlap=0)
        pieces.push_back({static_cast<int32_t>(n - 16), 16, Op::VMOVDQU_RM, Op::VMOVDQU_MR});
        return pieces;
    }
    if (n - off >= 8) {
        pieces.push_back({static_cast<int32_t>(off), 8, Op::VMOVSD_RM, Op::VMOVSD_MR});
        off += 8;
    }
    if (n - off >= 4) {
        pieces.push_back({static_cast<int32_t>(off), 4, Op::VMOVSS_RM, Op::VMOVSS_MR});
        off += 4;
    }
    if (off != n)
        throw std::runtime_error("vec128Pieces: " + std::to_string(n) +
                                 " bytes leave a remainder no XMM move writes; the tier classifier admits only n % 4 == 0");
    CFG_DEBUG_PRINT("CopyTier", "VEX.128 %zu bytes: %zu piece(s), last %u bytes at %d\n", n,
                    pieces.size(), static_cast<unsigned>(pieces.back().width), pieces.back().off);
    return pieces;
}

// MEM_COPY : expand the freeze-transparent aggregate copy (dst=rs1, src=rs2,
// size=imm) inline. classifyCopyTier (the SAME classifier emitInlineCopy used
// to choose the scratch class in rd) picks the expansion by size, mirroring
// what a tuned memcpy does internally :
//
//   Scalar : GPR temp (rd), largest-chunk-first 8/4/2/1 load/store pairs.
//   Vec128 : XMM temp (rd), vec128Pieces: 16-byte VEX.128 chunks, then 8 and 4.
//            VEX.128 zeroes bits 255:128 -> no AVX-dirty state, no vzeroupper.
//   Ymm    : YMM temp (rd), the aligned runtime loop (emitAlignedYmmCopy).
//   Rep    : `rep movsb`, constant code size for the largest copies.
//
// Scalar/Vec128/Rep are straight-line (built in `out`, one replaceInstrWith).
// Ymm builds its own CFG blocks, so it returns before the shared tail.
void lower_mem_copy(LowerCtx& ctx) {
    VReg dst = ctx.instr.rs1;
    VReg src = ctx.instr.rs2;
    size_t n = static_cast<size_t>(ctx.instr.imm);
    CopyTier tier = classifyCopyTier(n);

    if (tier == CopyTier::Ymm) {
        emitAlignedYmmCopy(ctx, dst, src, ctx.instr.rd, n);
        return;
    }

    InstrVec out;
    switch (tier) {
    case CopyTier::Scalar: {
        VReg tmp = ctx.instr.rd;   // GPR temp
        size_t off = 0;
        while (off < n) {
            size_t remain = n - off;
            uint8_t chunk = remain >= 8 ? 8 : remain >= 4 ? 4 : remain >= 2 ? 2 : 1;
            // load_rm is the sized VALUE-load constructor (movzx for 1/2 via
            // MOVX_RM, 32-bit / qword MOV_RM for 4/8), unlike the 3-arg form +
            // manual .size override. (NOT `mov_rm` -- that 5-arg spelling binds
            // to the INDEXED qword overload, silently reading `off` as an index
            // register.)
            out.push_back(Instr::load_rm(tmp, src, static_cast<int32_t>(off),
                                         chunk, /*isSigned=*/false));
            out.push_back(Instr::mov_mr(dst, static_cast<int32_t>(off), tmp, chunk));
            off += chunk;
        }
        break;
    }
    case CopyTier::Vec128: {
        VReg vtmp = ctx.instr.rd;                 // XMM temp
        for (const Vec128Piece& p : vec128Pieces(n, ctx.instr.size)) {
            out.push_back(vec_load (p.load, vtmp, src, p.off, p.width));
            out.push_back(vec_store(p.store, dst, p.off, vtmp, p.width));
        }
        break;
    }
    case CopyTier::Rep: {
        VReg rsi = physGpr(x64::RSI);
        VReg rdi = physGpr(x64::RDI);
        VReg rcx = physGpr(x64::RCX);
        out.push_back(Instr::push_r(rsi));                        // save
        out.push_back(Instr::push_r(rdi));
        out.push_back(Instr::push_r(rcx));
        out.push_back(Instr::push_r(dst));                        // [.. dst]
        out.push_back(Instr::push_r(src));                        // [.. dst src]
        out.push_back(Instr::mov_ri(rcx, static_cast<int64_t>(n)));
        out.push_back(Instr::pop_r(rsi));                         // rsi = src
        out.push_back(Instr::pop_r(rdi));                         // rdi = dst
        out.push_back(Instruction{Op::REP_MOVSB});
        out.push_back(Instr::pop_r(rcx));                         // restore
        out.push_back(Instr::pop_r(rdi));
        out.push_back(Instr::pop_r(rsi));
        break;
    }
    case CopyTier::Ymm: break;                    // handled above (early return)
    case CopyTier::Memcpy:
        // A copy of this tier is a MEM_COPY through the optimizations and a memcpy
        // CALL after them (largeCopiesToCalls: Ssa::LargeCopyCalls, or before the
        // legacy path's CC lowering). One reaching here skipped that lowering, or
        // the tier boundaries drifted since it ran (e.g. a flag re-read).
        throw std::runtime_error(
            "lower_mem_copy : MEM_COPY reached the Memcpy tier (size="
            + std::to_string(n) + ") -- largeCopiesToCalls should have made it a call");
    }
    ctx.replaceInstrWith(std::move(out));
}

void appendScalarZeroStores(InstrVec& out, VReg dst, int32_t disp, size_t n, VReg tmp) {
    out.push_back(Instr::mov_ri(tmp, 0));         // encoder -> `xor tmp,tmp`
    size_t off = 0;
    while (off < n) {
        size_t remain = n - off;
        uint8_t chunk = remain >= 8 ? 8 : remain >= 4 ? 4 : remain >= 2 ? 2 : 1;
        out.push_back(Instr::mov_mr(dst, disp + static_cast<int32_t>(off), tmp, chunk));
        off += chunk;
    }
}

// MEM_ZERO : the zero-fill analog of lower_mem_copy (dst=rs1, size=imm, no src).
// classifyZeroTier picks the expansion by size ; the scratch rd (GPR / XMM /
// YMM per tier) is zeroed ONCE with a dependency-breaking idiom, then stored :
//
//   Scalar : GPR temp (rd), zeroed with `mov rd,0` (encoder -> `xor`), then
//            largest-chunk-first 8/4/2/1 stores.
//   Vec128 : XMM temp (rd), `vxorps xd,xd,xd` once, then vec128Pieces' stores
//            (16-byte chunks, then 8 and 4). VEX.128 leaves no AVX-dirty
//            state -> no vzeroupper.
//   Ymm    : YMM temp (rd), `vpxor yd,yd,yd` once, straight-line 32-byte VEX.256
//            VMOVDQU stores + overlapping tail + one vzeroupper (unlike copy's
//            aligned runtime loop -- zero has no load latency to hide, so the
//            straight-line band is enough for the reference tier ; empty by
//            default). Opt-in via inline-zero-ymm-max.
void lower_mem_zero(LowerCtx& ctx) {
    VReg dst = ctx.instr.rs1;
    size_t n = static_cast<size_t>(ctx.instr.imm);
    ZeroTier tier = classifyZeroTier(n);

    InstrVec out;
    switch (tier) {
    case ZeroTier::Scalar:
        appendScalarZeroStores(out, dst, 0, n, ctx.instr.rd);   // rd: the GPR temp
        break;
    case ZeroTier::Vec128: {
        VReg vtmp = ctx.instr.rd;                 // XMM temp
        out.push_back(Instr::vxorps_zero(vtmp));   // zero once; VEX, as the stores are
        for (const Vec128Piece& p : vec128Pieces(n, ctx.instr.size))
            out.push_back(vec_store(p.store, dst, p.off, vtmp, p.width));
        break;
    }
    case ZeroTier::Ymm: {
        VReg ytmp = ctx.instr.rd;                 // YMM temp
        const uint8_t W = 32;                     // VEX.256 ; n >= 32 guaranteed
        Instruction zero{Op::VPXOR_RR};           // vpxor yd,yd,yd -> all zero
        zero.rd = ytmp; zero.rs1 = ytmp; zero.rs2 = ytmp; zero.size = W;
        out.push_back(zero);
        size_t off = 0;
        while (n - off >= W) {
            out.push_back(vec_store(Op::VMOVDQU_MR, dst, static_cast<int32_t>(off), ytmp, W));
            off += W;
        }
        if (off < n) {                            // overlapping final chunk
            int32_t tail = static_cast<int32_t>(n - W);
            out.push_back(vec_store(Op::VMOVDQU_MR, dst, tail, ytmp, W));
        }
        out.push_back(Instruction{Op::VZEROUPPER});   // retire AVX-dirty state
        break;
    }
    case ZeroTier::Memzero:
        // largeCopiesToCalls makes this tier's MEM_ZERO a memset CALL after the
        // optimizations, so one reaching here means the tier boundaries drifted
        // between then and now (mirrors lower_mem_copy's Memcpy guard).
        throw std::runtime_error(
            "lower_mem_zero : MEM_ZERO reached the Memzero tier (size="
            + std::to_string(n) + ") -- largeCopiesToCalls should have made it a call");
    }
    ctx.replaceInstrWith(std::move(out));
}

// MEM_COPY_N is a memcpy CALL after the optimizations (largeCopiesToCalls), on both
// allocator paths, so one reaching emission skipped that lowering.
void lower_mem_copy_n(LowerCtx& ctx) {
    throw std::runtime_error("lower_mem_copy_n : MEM_COPY_N reached emission in " +
                             std::string(ctx.func.name.c_str()) +
                             " -- largeCopiesToCalls should have made it a call");
}

// MEM_FILL : `rep stos{b,w,d,q}` -- [RDI] <- AL/AX/EAX/RAX, RCX times, forward. The
// operands arrive in whatever registers the allocator chose, so they are parked in
// RDI / RCX / RAX through the stack (pushes all read before any pop writes, so any
// overlap between the operands and those three is harmless), and the three are saved
// and restored around it: the allocator never models them, as for REP_MOVSB.
void lower_mem_fill(LowerCtx& ctx) {
    const VReg dst = ctx.instr.rs1, count = ctx.instr.rs2, value = ctx.instr.rs3;
    Op stos = OpRegistry::NOP;
    switch (ctx.instr.size) {
        case 1: stos = Op::REP_STOSB; break;
        case 2: stos = Op::REP_STOSW; break;
        case 4: stos = Op::REP_STOSD; break;
        case 8: stos = Op::REP_STOSQ; break;
        default:
            throw std::runtime_error("lower_mem_fill : element size " +
                                     std::to_string(ctx.instr.size) + " is not 1, 2, 4 or 8");
    }
    const VReg rdi = physGpr(x64::RDI);
    const VReg rcx = physGpr(x64::RCX);
    const VReg rax = physGpr(x64::RAX);
    InstrVec out;
    out.push_back(Instr::push_r(rdi));                        // save
    out.push_back(Instr::push_r(rcx));
    out.push_back(Instr::push_r(rax));
    out.push_back(Instr::push_r(dst));                        // [.. dst]
    out.push_back(Instr::push_r(count));                      // [.. dst count]
    out.push_back(Instr::push_r(value));                      // [.. dst count value]
    out.push_back(Instr::pop_r(rax));                         // rax = value
    out.push_back(Instr::pop_r(rcx));                         // rcx = count
    out.push_back(Instr::pop_r(rdi));                         // rdi = dst
    out.push_back(Instruction{stos});
    out.push_back(Instr::pop_r(rax));                         // restore
    out.push_back(Instr::pop_r(rcx));
    out.push_back(Instr::pop_r(rdi));
    ctx.replaceInstrWith(std::move(out));
}

// PREEMPT_CHECK cost: charge the worker's budget slot in
// place, and test the stack against the actor's limit, all four instructions on the hot path and
// no register touched:
//     sub qword seg:[budget], cost ; jle .cold     -- the quantum is spent
//     cmp rsp, seg:[stack limit]    ; jb  .cold     -- an overflow is imminent
//   .cont:
// The cold block, placed at the function's end, reaches phorm_actor_preempt_cold through the
// frozen register-preserving thunk, saving the four registers it loads to get there:
//   .cold: push rax ; push r10 ; push r11 ; push rcx
//          mov rax, [&__preempt_slow] ; mov r10, suspendId ; r11 = frame base
//          mov rcx, [&__preserve_thunk] ; call rcx
//          pop rcx ; pop r11 ; pop r10 ; pop rax ; jmp .cont
// The suspend id is the set-suspend bracket Ssa::InlineCharge folded into the op (-1 without
// one): recorded around the slow path, it costs the hot path nothing. The slow path has nothing
// left to charge: it reports the overflow, or
// preempts, or re-arms a thread running no actor. Under preemption it switches fibers inside
// the call; the frame the thunk built is on the actor's own stack and comes back with it,
// possibly on another worker, whose slots its switch-in loaded.
//
// An AOT image or static library is linked before the process reserves the slots, so it reads
// each displacement from the variable the runtime sets at startup (phorm_preempt_slot_disp_value,
// as TLS_ADDR's image form reads phorm_tls_slot_disp_value). That takes a register, and the op
// may touch none, so RAX is pushed around it; a pop leaves the flags, so each branch still sees
// its own compare (the stack test runs 8 bytes deeper, well inside the danger margin):
//     push rax
//     lea rax, [rip + &disp[budget]] ; mov rax, [rax] ; sub qword seg:[rax], cost ; jle .coldpop
//     lea rax, [rip + &disp[limit]]  ; mov rax, [rax] ; cmp rsp, seg:[rax]
//     pop rax ; jb .cold
//   .coldpop: pop rax            (falls into .cold)
// A shared library's slots are its own thread-locals (on SysV possibly in dynamic TLS, at a
// per-thread offset no variable holds), so it asks the library's entry for their address, as its
// TLS_ADDR asks for its block:
//     push rax ; lea rax, [rip + phorm_library_preempt_slots] ; call rax
//     sub qword [rax], cost ; jle .coldpop ; cmp rsp, [rax + 8] ; pop rax ; jb .cold
void lower_preempt_check(LowerCtx& ctx) {
    const JitEmitContext& emitCtx = ctx.emitCtx;
    const bool viaEntry = emitCtx.tlsThroughEntry;
    const bool viaVariable = !viaEntry && (emitCtx.imageCode || emitCtx.libraryCode);
    if (!emitCtx.callables)
        throw std::runtime_error("lower_preempt_check : no callables in emitCtx");
    const CallableInfo* slow = emitCtx.callables->builtins().preempt_slow;
    // The target's thunk: a v4 function may hold values in zmm16..31 and in zmm upper halves,
    // which the 16-ymm one would lose to the runtime call. The name
    // in the code picks it, so an image links the one it calls.
    const CallableInfo* thunk = targetIsa().level >= 4 ? emitCtx.callables->builtins().preserve_thunk_v4
                                                       : emitCtx.callables->builtins().preserve_thunk;
    if (!slow || slow->funcId == UINT32_MAX || !thunk || thunk->funcId == UINT32_MAX)
        throw std::runtime_error("lower_preempt_check : __preempt_slow / the preserving thunk unresolved");
#ifdef _WIN32
    constexpr uint8_t kTcbSeg = 0x65;  // GS -- the TEB
#else
    constexpr uint8_t kTcbSeg = 0x64;  // FS -- the SysV thread pointer
#endif
    const VReg rax = physGpr(x64::RAX);
    const VReg r10 = physGpr(x64::R10);
    const VReg r11 = physGpr(x64::R11);
    const VReg rsp = physGpr(x64::RSP);
    const int64_t cost = InstrAccess::preemptCheckCost(ctx.instr);
    const int32_t suspendId = InstrAccess::preemptCheckSuspendId(ctx.instr);

    // currentBlock -> .cont (the rest of the block, by fall-through) and -> .cold (at the end),
    // through .coldpop for the budget branch of the variable form.
    std::vector<BasicBlock*> origSucc = ctx.currentBlock.successors;
    BasicBlock* cont = ctx.splitTail(ISymbol::intern("preempt.cont"));
    // The check's kill edge (actor-kill-unwind): a JNE right after it reads the flags the
    // check leaves -- NE only when the actor was killed, which only the cold path can learn. So the
    // JNE leaves the hot path and its unwind block becomes a successor of the cold block alone.
    // Block layout may have inverted it: `JE continue` with the unwind block laid out next. Then the
    // JE becomes the hot path's JMP to `continue` and the unwind block is the check's other successor.
    BasicBlock* unwind = nullptr;
    {
        auto& ci = cont->instructions;
        size_t j = 0;
        while (j < ci.size() && ci[j].op == OpRegistry::NOP) ++j;
        if (j < ci.size() && ci[j].op == Op::X86_JNE) {
            unwind = ci[j].targetBlock();
            ci[j] = Instr::nop();   // in place: the tail keeps its own instructions' count
        } else if (j < ci.size() && ci[j].op == Op::X86_JE) {
            BasicBlock* onward = ci[j].targetBlock();
            for (BasicBlock* s : origSucc)
                if (s != onward) unwind = s;
            if (!unwind)
                throw std::logic_error("lower_preempt_check: an inverted kill branch with one successor");
            ci[j] = Instr::jmp(onward);
        } else {
            // A reader further down would test the stack compare instead: NE on every hot path,
            // which takes the kill edge of an actor nobody killed.
            for (; j < ci.size() && !InstrAccess::writesFlag(ci[j], ctx.func, rflag::ALL); ++j)
                if (InstrAccess::readsFlag(ci[j], ctx.func, rflag::ALL))
                    throw std::logic_error("lower_preempt_check: the check's kill branch is not right behind it in '" +
                                           std::string(ctx.func.name.c_str()) + "'");
        }
        if (unwind) origSucc.erase(std::remove(origSucc.begin(), origSucc.end(), unwind), origSucc.end());
    }
    BasicBlock* coldPop = (viaVariable || viaEntry)
        ? ctx.insertBlockAfter(ctx.func.blocks.back().get(), ISymbol::intern("preempt.coldpop"))
        : nullptr;
    BasicBlock* cold = ctx.insertBlockAfter(ctx.func.blocks.back().get(), ISymbol::intern("preempt.cold"));
    cont->successors = origSucc;
    for (BasicBlock* s : origSucc)
        for (BasicBlock*& p : s->predecessors)
            if (p == &ctx.currentBlock) { p = cont; break; }
    cold->successors = { cont };
    cont->predecessors = { &ctx.currentBlock, cold };
    if (unwind) {
        cold->successors.push_back(unwind);
        for (BasicBlock*& p : unwind->predecessors)
            if (p == &ctx.currentBlock) p = cold;
    }
    if (coldPop) {
        ctx.currentBlock.successors = { cont, coldPop, cold };
        coldPop->successors = { cold };
        coldPop->predecessors = { &ctx.currentBlock };
        cold->predecessors = { &ctx.currentBlock, coldPop };
    } else {
        ctx.currentBlock.successors = { cont, cold };
        cold->predecessors = { &ctx.currentBlock };
    }

    auto& hot = ctx.currentBlock.instructions;
    auto charge = [&](const RegAddr& at) {
        Instruction in{Op::SUB_MI};
        in.size = 8;
        in.imm = cost;
        setMemOperand(in, at);
        hot.push_back(in);
    };
    auto guard = [&](const RegAddr& at) {
        Instruction in{Op::CMP_RM};   // rs1 the register: emit_prepare moves it to rd
        in.rs1 = rsp;
        in.size = 8;
        setMemOperand(in, at);
        hot.push_back(in);
    };
    if (viaVariable) {
        auto loadDisp = [&](int slot) {
            hot.push_back(makeAddr(emitCtx, rax, OpndTlsDisp{static_cast<int8_t>(slot)}));
            hot.push_back(Instr::mov_rm(rax, rax, 0));
        };
        const RegAddr throughRax{rax, NO_REG, 0, 0, kTcbSeg};
        hot.push_back(Instr::push_r(rax));
        loadDisp(PHORM_PREEMPT_BUDGET);
        charge(throughRax);
        hot.push_back(Instr::jle(coldPop));
        loadDisp(PHORM_PREEMPT_STACK_LIMIT);
        guard(throughRax);
        hot.push_back(Instr::pop_r(rax));
        hot.push_back(Instr::jb(cold));
        coldPop->instructions.push_back(Instr::pop_r(rax));
    } else if (viaEntry) {
        hot.push_back(Instr::push_r(rax));
        hot.push_back(makeAddr(emitCtx, rax, OpndTlsBlockFn{true}));
        hot.push_back(Instr::call_r(rax));   // rax = &this thread's slots, all else kept
        charge(RegAddr{rax, NO_REG, 0, 8 * PHORM_PREEMPT_BUDGET, 0});
        hot.push_back(Instr::jle(coldPop));
        guard(RegAddr{rax, NO_REG, 0, 8 * PHORM_PREEMPT_STACK_LIMIT, 0});
        hot.push_back(Instr::pop_r(rax));
        hot.push_back(Instr::jb(cold));
        coldPop->instructions.push_back(Instr::pop_r(rax));
    } else {
        // In JIT code the displacements are process constants (reserved here on first ask), baked
        // as plain absolute seg:[disp32] operands, not fixups: a fixup's field must trail its
        // instruction, which a `sub [mem], imm`'s displacement does not.
        auto slotAt = [&](int slot) {
            return RegAddr{NO_REG, NO_REG, 0, phorm_preempt_slot_disp(slot), kTcbSeg};
        };
        charge(slotAt(PHORM_PREEMPT_BUDGET));
        hot.push_back(Instr::jle(cold));
        guard(slotAt(PHORM_PREEMPT_STACK_LIMIT));
        hot.push_back(Instr::jb(cold));
    }

    // r10 = the check's suspend id (-1 for none), r11 = the frame base the set-suspend bracket it
    // replaced passed: RBP in a framed body, else the post-prologue RSP + stackSize (Local(0), as
    // FrameFinalize binds it), RSP being where it was at the check plus the four pushes here.
    constexpr int kColdPushes = 4;
    const VReg rcx = physGpr(x64::RCX);
    auto& c = cold->instructions;
    c.push_back(Instr::push_r(rax));
    c.push_back(Instr::push_r(r10));
    c.push_back(Instr::push_r(r11));
    c.push_back(Instr::push_r(rcx));
    c.push_back(makeAddr(emitCtx, rax, OpndTableEntry{slow->funcId, false}));
    c.push_back(Instr::mov_rm(rax, rax, 0));
    c.push_back(Instr::mov_ri(r10, suspendId));
    if (suspendId < 0) {
        c.push_back(Instr::mov_ri(r11, 0));
    } else if (ctx.func.useRspAddressing) {
        c.push_back(Instr::lea_r(r11, rsp, static_cast<int32_t>(8 * kColdPushes + ctx.func.stackSize)));
    } else {
        Instruction base = Instr::mov_rr(r11, physGpr(x64::RBP));
        base.size = 8;
        c.push_back(base);
    }
    c.push_back(makeAddr(emitCtx, rcx, OpndTableEntry{thunk->funcId, false}));
    c.push_back(Instr::mov_rm(rcx, rcx, 0));
    c.push_back(Instr::call_r(rcx));
    if (unwind) {
        // Killed: the slow path left the frame slot nonzero. Compared with the registers still
        // pushed (the image form loads the slot's displacement through RAX); the pops keep flags.
        Instruction killed{Op::CMP_MI};
        killed.size = 8;
        killed.imm = 0;
        if (viaVariable) {
            c.push_back(makeAddr(emitCtx, rax, OpndTlsDisp{static_cast<int8_t>(PHORM_PREEMPT_FRAMES)}));
            c.push_back(Instr::mov_rm(rax, rax, 0));
            setMemOperand(killed, RegAddr{rax, NO_REG, 0, 0, kTcbSeg});
        } else if (viaEntry) {
            c.push_back(makeAddr(emitCtx, rax, OpndTlsBlockFn{true}));
            c.push_back(Instr::call_r(rax));
            setMemOperand(killed, RegAddr{rax, NO_REG, 0, 8 * PHORM_PREEMPT_FRAMES, 0});
        } else {
            setMemOperand(killed, RegAddr{NO_REG, NO_REG, 0, phorm_preempt_slot_disp(PHORM_PREEMPT_FRAMES), kTcbSeg});
        }
        c.push_back(killed);
    }
    c.push_back(Instr::pop_r(rcx));
    c.push_back(Instr::pop_r(r11));
    c.push_back(Instr::pop_r(r10));
    c.push_back(Instr::pop_r(rax));
    if (unwind) c.push_back(Instr::jne(unwind));
    c.push_back(Instr::jmp(cont));
}

// ACTOR_SLOT_LOAD: one preemption slot of this thread, read into rd. JIT code addresses it
// absolutely, as PREEMPT_CHECK does:   mov rd, seg:[disp]
// An AOT image loads the displacement first, through rd:
//     lea rd, [rip + &disp[slot]] ; mov rd, [rd] ; mov rd, seg:[rd]
// A static library reads the displacement the same way; a shared library, whose slots are its own
// thread-locals, asks its entry for this thread's slots as PREEMPT_CHECK does -- the entry answers
// in RAX and keeps every other register, so RAX is kept in rd across it and swapped back:
//     mov rd, rax ; lea rax, [rip + entry] ; call rax ; xchg rax, rd ; mov rd, [rd + 8*slot]
void lower_actor_slot(LowerCtx& ctx) {
    const JitEmitContext& emitCtx = ctx.emitCtx;
#ifdef _WIN32
    constexpr uint8_t kTcbSeg = 0x65;
#else
    constexpr uint8_t kTcbSeg = 0x64;
#endif
    const int slot = static_cast<int>(ctx.instr.imm);
    const VReg rd = ctx.instr.rd;
    InstrVec seq;
    RegAddr at;
    if (emitCtx.tlsThroughEntry) {
        appendTlsEntryCall(seq, emitCtx, rd, OpndTlsBlockFn{true});   // rd = &this thread's slots
        at = RegAddr{rd, NO_REG, 0, 8 * slot, 0};
    } else if (emitCtx.imageCode || emitCtx.libraryCode) {
        seq.push_back(makeAddr(emitCtx, rd, OpndTlsDisp{static_cast<int8_t>(slot)}));
        seq.push_back(Instr::mov_rm(rd, rd, 0));
        at = RegAddr{rd, NO_REG, 0, 0, kTcbSeg};
    } else {
        at = RegAddr{NO_REG, NO_REG, 0, phorm_preempt_slot_disp(slot), kTcbSeg};
    }
    Instruction load = Instr::mov_rm(rd, rd, 0);
    load.size = 8;
    setMemOperand(load, at);
    seq.push_back(load);
    ctx.replaceInstrWith(std::move(seq));
}

// ============================================================================
// Public entry point : registration accessors. These live here (not in
// jit_emitter_self.cpp) because the lowerings themselves do too, and the
// renderers in jit_emitter_self.cpp can stay independent of the lowering
// table.
// ============================================================================
//
// Registration uses the same combined-pair API as the old byte-emit
// registration -- a lowering and a renderer must arrive together so the
// pre-lowering dump path (renderer) and the lowering path can't drift.

// Forward decls : renderer functions still live in jit_emitter_self.cpp.
void render_addr_sentinel(const Instruction& in, std::string& out);
void render_tls_addr(const Instruction& in, std::string& out);
void render_func_id_imm32(const Instruction& in, std::string& out);
void render_drop_listing(const Instruction& in, std::string& out);
void render_coro_yield_listing(const Instruction& in, std::string& out);
void render_call_direct_listing(const Instruction& in, std::string& out);
void render_call_indirect_listing(const Instruction& in, std::string& out);
void render_switch_br_listing(const Instruction& in, std::string& out);
void render_tail_jmp_listing(const Instruction& in, std::string& out);
void render_mem_copy_listing(const Instruction& in, std::string& out);
void render_mem_zero_listing(const Instruction& in, std::string& out);
void render_mem_fill_listing(const Instruction& in, std::string& out);
void render_mem_copy_n_listing(const Instruction& in, std::string& out);
void render_preempt_check_listing(const Instruction& in, std::string& out);
void render_actor_slot_listing(const Instruction& in, std::string& out);

void registerJitSelfEmitters() {
    // Address sentinels + func-id immediate.
    registerRuntimeOp(OpRegistry::GLOBAL_ADDR, lower_addr_sentinel, render_addr_sentinel);
    registerRuntimeOp(OpRegistry::RODATA_ADDR, lower_addr_sentinel, render_addr_sentinel);
    registerRuntimeOp(OpRegistry::TLS_ADDR,    lower_tls_addr,      render_tls_addr);
    registerRuntimeOp(OpRegistry::FUNC_ADDR,   lower_func_id_imm32, render_func_id_imm32);
    // RAII drop.
    registerRuntimeOp(OpRegistry::DROP,         lower_drop,          render_drop_listing);
    // Coroutine yield.
    registerRuntimeOp(OpRegistry::CORO_YIELD,   lower_coro_yield,    render_coro_yield_listing);
    // Function calls.
    registerRuntimeOp(OpRegistry::CALL,          lower_call_direct,   render_call_direct_listing);
    registerRuntimeOp(OpRegistry::CALL_INDIRECT, lower_call_indirect, render_call_indirect_listing);
    // Multi-target dispatch.
    registerRuntimeOp(OpRegistry::SWITCH_BR,     lower_switch_br,     render_switch_br_listing);
    // TCO tail-call transfer (frame reuse).
    registerRuntimeOp(OpRegistry::TAIL_JMP,      lower_tail_jmp,      render_tail_jmp_listing);
    // Freeze-transparent aggregate copy.
    registerRuntimeOp(OpRegistry::MEM_COPY,      lower_mem_copy,      render_mem_copy_listing);
    // Freeze-transparent aggregate zero-fill.
    registerRuntimeOp(OpRegistry::MEM_ZERO,      lower_mem_zero,      render_mem_zero_listing);
    // Strided fill of one value (the loop-idiom pass's memset-pattern).
    registerRuntimeOp(OpRegistry::MEM_FILL,      lower_mem_fill,      render_mem_fill_listing);
    // Runtime-length copy (the loop-idiom pass's memcpy): a call before emission.
    registerRuntimeOp(OpRegistry::MEM_COPY_N,    lower_mem_copy_n,    render_mem_copy_n_listing);
    // An actor's preemption check.
    registerRuntimeOp(OpRegistry::PREEMPT_CHECK, lower_preempt_check, render_preempt_check_listing);
    // A preemption slot read (a kill's unwind edges).
    registerRuntimeOp(OpRegistry::ACTOR_SLOT_LOAD, lower_actor_slot, render_actor_slot_listing);
}

// ============================================================================
// emitLowerRuntimeOps : the Pass 1 driver. Walks every block, dispatches
// each runtime op with a registered lowering. Also drops self-MOVs in a
// single pre-step (earliest possible point ; the rest of the pipeline
// shouldn't have to account for `mov rN, rN`).
// ============================================================================

void emitLowerRuntimeOps(Function& func,
                         const JitEmitContext& emitCtx) {
    // Step A : drop self-MOVs unconditionally. Cheap, no flag dependence.
    for (auto& blk : func.blocks) {
        if (!blk) continue;
        auto& ins = blk->instructions;
        ins.erase(
            std::remove_if(ins.begin(), ins.end(), isSelfRegMove),
            ins.end());
    }

    // Step B : dispatch each runtime op to its registered lowering.
    // `func.blocks` is indexed because lowerings may APPEND new blocks
    // beyond the current end ; the outer loop continues into those (their
    // contents are primitives produced by a lowering, never themselves
    // runtime ops, so the inner loop is a fast no-op for them).
    bool trace = lowerTraceEnabled();
    if (trace) {
        std::fprintf(stderr,
            "== emitLowerRuntimeOps func=%s blocks=%zu cap=%zu ==\n",
            func.name.c_str(), func.blocks.size(), func.blocks.capacity());
    }
    for (size_t bi = 0; bi < func.blocks.size(); ++bi) {
        BasicBlock* blk = func.blocks[bi].get();
        if (!blk) continue;
        if (trace) {
            std::fprintf(stderr,
                "  outer bi=%zu blk=%p (%s) ins.size=%zu vec.size=%zu\n",
                bi, (void*)blk, blk->label.c_str(),
                blk->instructions.size(), func.blocks.size());
        }
        for (size_t ii = 0; ii < blk->instructions.size(); ) {
            Op op = blk->instructions[ii].op;
            RuntimeOpLowering lower = getRuntimeOpLowering(op);
            if (lower) {
                if (trace) {
                    std::fprintf(stderr,
                        "    inner ii=%zu op=%s -- lowering\n",
                        ii, opToString(op));
                }
                LowerCtx ctx{
                    func, *blk, ii, blk->instructions[ii],
                    emitCtx
                };
                // The op itself is gone once lowered; the check needs what it declared.
                const std::optional<Instruction> loweredOp =
                    phorm_verify::enabled() ? std::optional<Instruction>(ctx.instr) : std::nullopt;
                lower(ctx);
                markLowered(ctx);
                if (loweredOp) checkLoweringClobbers(ctx, *loweredOp);
                // DO NOT ++ii. Lowering may have :
                //   - splitTail : currentBlock truncated, ii+next inserted
                //     (TEST/JE primitives) -- re-reading [ii] picks them up
                //   - replaceInstrWith(empty) : runtime op removed (e.g.,
                //     no-destructor DROP), next ORIGINAL instr now at [ii]
                //     -- could be ANOTHER runtime op that ++ii would skip
                //   - replaceInstrWith(N) : new primitives at [ii..ii+N-1]
                //     then original next at [ii+N] -- re-reading [ii] sees
                //     the new primitives, naturally advances via the else
                //     branch one-at-a-time
                // Re-reading is cheap ; explicit ++ii was wrong for the
                // empty-replace case (cost an afternoon of debugging).
            } else {
                ++ii;
            }
        }
    }

    // Step C : sanity-check. Scan once more and throw on any remaining
    // runtime op with a registered lowering -- means our iteration missed
    // it (a bug in the dispatch loop or a freshly-added pass that emits
    // a runtime op). Throwing here surfaces the bug with full function/
    // block context, before the byte emitter would otherwise hit it.
    for (size_t bi = 0; bi < func.blocks.size(); ++bi) {
        BasicBlock* blk = func.blocks[bi].get();
        if (!blk) continue;
        for (size_t ii = 0; ii < blk->instructions.size(); ++ii) {
            Op op = blk->instructions[ii].op;
            if (getRuntimeOpLowering(op)) {
                throw std::runtime_error(
                    std::string("emitLowerRuntimeOps : missed runtime op ; func=")
                    + func.name.c_str()
                    + " block#" + std::to_string(bi)
                    + " (" + blk->label.c_str() + ")"
                    + " instr#" + std::to_string(ii));
            }
        }
    }
}

// ============================================================================
// emitElideLeafFrame : Pass 2b. Delete the prologue `sub rsp` / epilogue
// `add rsp` of a call-free leaf whose frame is empty.
// ============================================================================
//
// WHY IT LIVES IN THIS FILE, next to the pass above. FrameLayout aligns the
// frame to 16 bytes, in its own comment's words, "ahead of any outgoing call".
// A function that makes NO call never reaches an alignment-sensitive point, so
// for a leaf with no frame at all (stackSize == 0: no locals, no spills, no
// saves, no outgoing args) the frameless +8 parity pad reserves 8 bytes nothing
// can use, and the two instructions carrying it are pure overhead.
//
// The elision therefore hinges on one question -- does this function make a
// call? -- and FrameLayout, where this logic used to live, CANNOT ANSWER IT.
// `emitLowerRuntimeOps` is what turns DROP, the memcpy/memset class and
// SWITCH_BR into calls, and it runs here, at emit time, long after FrameLayout.
// Asked too early the answer was wrong in the dangerous direction: DROP-heavy
// functions read as call-free, lost the pad, and had a real call emitted into a
// misaligned frame with no Win64 shadow space. That hung the bench harness in
// warm-up, on exactly the shapes you would predict -- every `__dtor_*`,
// `cstr_len`, `_rn_case_*`.
//
// Running AFTER lowering makes the question exact rather than a proxy. Every
// call, from every source, is now a primitive `CALL_R` (lower_call_direct emits
// one tagged FLAG_CALL_DIRECT_REL32 ; the indirect path emits movabs + load +
// CALL_R ; DROP / MEM_COPY / MEM_ZERO / SWITCH_BR emit theirs through the same
// primitive). Nothing downstream re-introduces one: passes 2-4 are rewrites,
// 2-address conversion and operand-slot normalization, and the only other
// call-shaped thing in the byte emitter is the large-frame stack probe, which
// is inline (`or qword [rax],0`) and cannot fire on a zero-size frame anyway.
//
// Being exact also makes it STRICTLY BETTER than the classification it
// replaces: a DROP of a type with no destructor lowers to nothing at all, and a
// small MEM_COPY lowers to inline moves. Those functions really are call-free
// and really do get the elision, where a test that merely looked for
// "contains a runtime op that might lower to a call" would have given up on
// them.
//
// WHAT IT IS WORTH, MEASURED -- and the answer is "no wall clock at all".
// The lead was that gcc emits no prologue for callpress's `cp_step` (9
// instructions, straight into the arithmetic) where Phorm wrapped the same work
// in `sub rsp,8` / `add rsp,8`, on a callee invoked iters*n times and sitting on
// that kernel's loop-carried recurrence.
//
// It fires broadly and really is in the binary: on the bench harness plus its
// imported kernels, 33 of 40 zero-frame prologues disappear -- 66 instructions
// across 210 functions, `cp_step` among them at 13 -> 11 instructions, verified
// warm on the MODULE build (not just a source dump) and reproducible.
//
// And it is worth ZERO on the clock. Three A/Bs -- one at 6 rounds and two at 10
// on a quiet, clock-pinned machine -- put `callpress` itself at -0.02%, -0.67%
// and -0.10%, every one inside its own CoV. At 6 rounds four kernels carried
// WIN/REGRESS labels; at 10 rounds every one of them collapsed to noise and
// `shuffle` changed sign, which is what a null looks like when the instrument is
// finer than the effect.
//
// So this is default-ON for CODE SIZE, not speed: 66 instructions removed with
// no measurable regression, on the reasoning that these microbenchmarks are hot
// loops over small working sets and structurally cannot see I-cache pressure.
// Do not re-open it as a speed lead -- `bench/README.md` says it in bold, and
// this is a clean instance: "Instruction / jmp / spill COUNT does not predict
// runtime -- it is anti-correlated." A dependency-free stack-pointer adjustment
// on an unsaturated port costs nothing, however many of them you delete.
//
// WHY IT RUNS AFTER PASS 2 rather than immediately after pass 1. Both the SUB
// and the ADD write EFLAGS, so deleting them deletes flag writers, and pass 2's
// `flagsDeadAfterInBlock` uses exactly such a writer as its witness that flags
// are dead (it scans forward for a clobberer and gives up at the block end).
// Running before it, the deleted `add rsp,8` took that witness with it and
// `mov eax,0` no longer became `xor eax,eax` -- 5 bytes instead of 3, and the
// non-zeroing-idiom form at that. Deleting last leaves pass 2 its evidence, and
// the deletion stays sound because `flagsDead` below independently establishes
// that nothing reads those flags. (Pass 2 cannot rewrite the SUB/ADD themselves
// into DEC/INC: it only does that for an immediate of 1, and FrameLayout stamps
// these with a 16-aligned size or the +8 pad, never 1.) Passes 3 and 4 are left
// after it deliberately -- pass 3 can LEA-fold a SUB_RI, so scanning for the
// prologue SUB downstream of it would be scanning for an op that may no longer
// be there.
static bool flagsDeadAfterElidedRsp(const InstrVec& ins, size_t at, const Function& fn) {
    for (size_t j = at + 1; j < ins.size(); ++j) {
        // A reader consumes the flags this instruction set -- deleting the
        // writer would silently hand it an older, unrelated result.
        if (InstrAccess::readsFlag(ins[j], fn, rflag::ALL)) return false;
        // Redefined before any read : the deleted write was never observable.
        if (InstrAccess::writesFlag(ins[j], fn, rflag::ALL)) return true;
        // Falls through to the block end, which is handled by the caller.
    }
    // Ran off the end of the block. Safe only when the block ENDS the function:
    // EFLAGS is caller-clobbered in every ABI we target, so nothing downstream
    // of a RET can observe it. Any other block end means flags may be live
    // across the edge, and the conservative answer is the correct one.
    return !ins.empty() && ins.back().op == Op::X86_RET;
}

void emitElideLeafFrame(Function& func) {
    static const bool leafNoFrame = kLeafNoFrame.asBool();
    if (!leafNoFrame) return;
    // A non-empty frame is real storage -- slots are addressed off the very RSP
    // this SUB establishes, so there is nothing to elide.
    if (func.stackSize != 0) return;
    if (!func.entryBlock) return;

    // Disqualify on any call. CALL_R covers all of them post-lowering (see the
    // header). A JMP_R carrying FLAG_CALL_DIRECT_REL32 is lower_tail_jmp's tail
    // transfer -- RSP at that point must be exactly what it was at entry, which
    // the elision does preserve, but the tail callee also expects to inherit
    // usable shadow space, so it is excluded rather than reasoned about.
    for (const auto& blk : func.blocks) {
        if (!blk) continue;
        for (const auto& in : blk->instructions) {
            if (in.op == Op::CALL_R) return;
            if (in.op == Op::JMP_R && in.hasFlag(FLAG_CALL_DIRECT_REL32)) return;
        }
    }

    // Locate the prologue SUB and every epilogue ADD, and clear BOTH halves
    // before touching either -- a half-elided frame (SUB gone, ADD kept) would
    // `add rsp,8` its way onto a stack it never allocated and return to garbage.
    //
    // NOTHING ELSE MAY DEPEND ON WHERE RSP POINTS, and `stackSize == 0` is NOT
    // that condition. FrameFinalize resolves every frame access in a frameless
    // function as `[RSP + stackSize + disp]`, an identity that holds only
    // because the prologue SUB ran. stackSize == 0 rules out the NEGATIVE-disp
    // regions (locals, spills) but says nothing about the POSITIVE-disp ones,
    // which live above RSP in the caller's frame: incoming stack params and
    // param homes. Deleting the SUB leaves RSP 8 bytes higher and every one of
    // those reads 8 bytes off. That is what the self-tests caught -- the
    // `alias_parity` stack-param battery returned garbage and 5-argument
    // `_drop_axis@Rect@i32@i32@u8*@bool*` took an access violation.
    //
    // So every memory operand addressed off RSP is found directly and rebased
    // by the SUB's size (below). That catches EVERY frame access by construction
    // rather than by enumerating the shapes that can reach the frame --
    // FrameFinalize binds every frame slot, of every kind, through
    // `setMemBaseReg`, so a frame access is exactly an operand whose base is RSP.
    // Enumerating instead (stack params, param homes, ...) makes each shape
    // omitted from the list silent stack corruption, which is how this pass got
    // here. With stackSize == 0 each such access is a POSITIVE displacement past
    // the SUB's allocation, into the caller's area; one that is not (an operand
    // inside the pad itself) refuses the elision.
    //
    // `memBaseReg` / `memIndexReg` are also the class-SAFE way to ask. Post-RA
    // the GPR and XMM files share the register index space, so a blanket
    // `rs1 == x64::RSP` compare reads `xmm4` as RSP and would quietly disable
    // the elision across float code. These two accessors return address
    // operands, which are always GPRs.
    //
    // ASM_BLOCK is opaque -- its inner payload can name `[rsp+N]` through
    // operands this pass cannot decode -- so it disqualifies outright.
    //
    // Not checked, because the language cannot currently express it: RSP
    // REDEFINED in the body (a dynamic stack allocation). Phorm has no alloca
    // and its fixed-size buffers are frame locals, which would make stackSize
    // non-zero and fail the check above. Adding dynamic stack allocation means
    // revisiting this.
    //
    // FrameLayout stamped the SUB with newSize + the frameless +8 parity pad, so
    // with stackSize == 0 it is `sub rsp,8` (frameless) or `sub rsp,0` (RBP
    // model, where deleting it is inert -- the epilogue restores RSP from RBP
    // regardless). Only the frameless model tears down with an `add rsp, N`;
    // that mirrors FrameLayout's own patch loop, including its reasoning that
    // the only ADD_RI RSP in the IR is that epilogue (Phorm pre-reserves
    // outgoing args, so there is no per-call sub/add pair).
    auto& entry = func.entryBlock->instructions;
    size_t subIdx = entry.size();
    for (size_t i = 0; i < entry.size(); ++i) {
        if (entry[i].op == Op::SUB_RI && entry[i].rd == physGpr(x64::RSP)) { subIdx = i; break; }
    }
    if (subIdx == entry.size()) return;
    // Entry flags are undefined on arrival, so no correct code can read the
    // prologue SUB's flags without writing them first -- but check rather than
    // assert it, at the same cost as the epilogue's check.
    if (!flagsDeadAfterElidedRsp(entry, subIdx, func)) return;

    // The accesses off RSP, rebased by the deleted SUB's size at the commit. That
    // class is every call-free leaf taking a stack argument, on SysV any struct of
    // more than 16 bytes by value (vec3_args' det3_n: `sub rsp,8` / `add rsp,8`
    // around 13 instructions).
    const int64_t pad = entry[subIdx].imm;
    std::vector<Instruction*> rspAccesses;
    for (const auto& blk : func.blocks) {
        if (!blk) continue;
        for (auto& in : blk->instructions) {
            if (in.op == Op::ASM_BLOCK) return;
            if (memIndexReg(in) == physGpr(x64::RSP)) return;
            if (memBaseReg(in) != physGpr(x64::RSP)) continue;
            const MemOperand addr = memOperand(in);
            const RegAddr* r = std::get_if<RegAddr>(&addr);
            if (!r || r->disp < pad) return;
            rspAccesses.push_back(&in);
        }
    }

    std::vector<std::pair<BasicBlock*, size_t>> addSites;
    if (func.useRspAddressing) {
        for (auto& blk : func.blocks) {
            if (!blk) continue;
            const auto& ins = blk->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                if (ins[i].op == Op::ADD_RI && ins[i].rd == physGpr(x64::RSP)) {
                    if (!flagsDeadAfterElidedRsp(ins, i, func)) return;
                    addSites.push_back({blk.get(), i});
                }
            }
        }
    }

    // Commit. The rebase first: the erasures below move the instructions the
    // collected pointers name. Then erase back-to-front within each block so
    // earlier indices stay valid (one block can hold more than one return site).
    for (Instruction* in : rspAccesses) {
        RegAddr r = std::get<RegAddr>(memOperand(*in));
        r.disp -= static_cast<int32_t>(pad);
        setMemOperand(*in, r);
    }
    for (auto it = addSites.rbegin(); it != addSites.rend(); ++it) {
        auto& ins = it->first->instructions;
        ins.erase(ins.begin() + static_cast<ptrdiff_t>(it->second));
    }
    entry.erase(entry.begin() + static_cast<ptrdiff_t>(subIdx));
    if (cfgDebugActive() && !rspAccesses.empty())
        CFG_DEBUG_PRINT("LeafFrame", "%s: frame elided, %zu stack access(es) rebased by -%lld\n",
                        func.name.c_str(), rspAccesses.size(), static_cast<long long>(pad));

    // Tell the unwind registration. It cannot re-derive this by reading the
    // prologue: the emit snapshot is restored before registerJitFunc runs, so
    // by then the SUB is back. See Function::emitElidedFrameAlloc.
    func.emitElidedFrameAlloc = true;
}

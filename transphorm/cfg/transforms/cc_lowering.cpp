#include <transphorm/cfg/transforms/cc_lowering.h>

#include <transphorm/ir_access.h>   // callDefinesResult: is callResult a def or a use
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/sysv_abi.h>   // SysV aggregate classification (no-op on Windows)

#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgAfterAllocLocals
#include <transphorm/cfg/transforms/stack_staged_args.h>

#include <algorithm>
#include <utility>

bool CCLowering::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_FUNC("CCLowering", cfg.function->name.c_str());

    modified_ = false;
    func_ = cfg.function;

    // Lower function entry (parameter copies)
    lowerFunctionEntry(cfg, am.getTypeRegistry());

    // Lower calls and returns in each block
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        lowerBlock(block.get(), am.getTypeRegistry());
    }

    // CC lowering mints no register (its operands are the parameters' and the call's own, and
    // the physical argument registers), so it has no high-water mark to publish.
    CFG_DEBUG_PRINT("CCLowering", "Modified: %s\n", modified_ ? "yes" : "no");

    return modified_;
}

// One predicate for every party to the narrow-integral convention (cc_lowering.h):
// two copies drifting apart would mean a caller passing 32 bits to a callee that
// canonicalizes 16.
// The integer type a narrow value is canonical as: an integral type itself, or a payload-free
// enum's tag -- which is how such an enum crosses a C boundary, so a C
// caller may leave garbage above it as above any narrow integer. nullptr for anything else.
static TypeInfo::ConstPointer narrowCanonType(TypeRegistry& types, TypeInfo::ConstPointer pt) {
    if (!pt) return nullptr;
    const TypeInfo* u = pt->unwrap();
    if (u->kind == TypeInfo::Kind::ENUM && u->base && !u->hasPayload()) return u->base;
    return types.isIntegral(pt) ? pt : nullptr;
}

uint8_t narrowIntCanonWidth(TypeRegistry& types, TypeInfo::ConstPointer pt) {
    const TypeInfo::ConstPointer t = narrowCanonType(types, pt);
    if (!t) return 0;
    if (t->size != 1 && t->size != 2 && t->size != 4) return 0;
    return static_cast<uint8_t>(t->size);
}

bool narrowIntCanonSigned(TypeRegistry& types, TypeInfo::ConstPointer pt) {
    const TypeInfo::ConstPointer t = narrowCanonType(types, pt);
    return t && types.isSigned(t);
}

std::vector<NarrowParam> narrowParamExtensions(const Function& fn, TypeRegistry& types) {
    // The list lowerFunctionEntry walks, paired with paramVirtRegs by index as it does.
    const auto& params = fn.abiParams.empty() ? fn.params : fn.abiParams;
    std::vector<NarrowParam> out;
    for (size_t i = 0; i < params.size() && i < fn.paramVirtRegs.size(); ++i) {
        const uint8_t w = narrowIntCanonWidth(types, params[i].second);
        const VReg v = fn.paramVirtRegs[i];
        if (!w || !x64::isVirtualReg(v)) continue;
        out.push_back({v, w, narrowIntCanonSigned(types, params[i].second)});
    }
    return out;
}

// The entry marshal under construction.
struct ParamMarshal {
    // Insert instructions at the beginning of entry block
    InstrVec paramLoads{};

    // Stack-passed SPILLED params home via an R11 scratch bounce
    // (load StackParam -> R11 -> store Spill). At high arity the colorer
    // can assign R11 to a stack param's vreg, so a bounce emitted after
    // that param's MOV_RM into R11 would clobber it. Collect the bounces separately and
    // emit them BEFORE the register/vreg param loads: the transient R11 is
    // then reclaimed by the later param load, and the homed Spill slots are
    // already written. Bounces are mutually independent (distinct StackParam
    // sources, distinct Spill dests), so their relative order is irrelevant.
    InstrVec stackSpillBounces{};

    // SysV MEMORY-class parameters: `LEA vreg, slot(StackParam, n)`, emitted
    // after all the arrival copies (see the push site for why).
    InstrVec memParamLeas{};
};

// Returns the spill slot if this vreg was
// chosen by Belady for spilling (entry-live-in case: no SPILL was
// emitted by belady_spill; cc_lowering owns the slot store).
FrameSlotId spilledParamSlotOf(const Function* func, VReg v) {
    if (v == NO_REG) return FrameSlotId{};
    auto it = func->spilledParamSlots.find(v);
    if (it == func->spilledParamSlots.end()) return FrameSlotId{};
    return it->second;
}

// Handle hidden return pointer for large (>8 byte) return values.
// The hidden ret ptr arrives in the first param register (RCX on
// Windows). If Belady spilled it, store directly to its slot
// instead of issuing a COPY into a register-resident vreg.
void CCLowering::homeHiddenRetPtr(Function* func, ParamMarshal& pm) {
    FrameSlotId spillSlot = spilledParamSlotOf(func, func->hiddenRetPtrVReg);
    if (spillSlot.valid()) {
        Instruction hrStore = Instr::mov_mr_slot(
            spillSlot, physGpr(x64::PARAM_REG[0]), /*size=*/8);
        hrStore.setFlag(FLAG_PM_STORE);  // sink member of the entry marshal
        pm.paramLoads.push_back(hrStore);
        CFG_DEBUG_PRINT("CCLowering",
            "  hidden ret ptr (spilled): MOV_MR slot(Spill,%u), %s\n",
            frameSlotIndex(spillSlot),
            x64::gprName(x64::PARAM_REG[0]));
    } else {
        // RCX on Windows, RDI on System V
        pm.paramLoads.push_back(Instr::copy(func->hiddenRetPtrVReg, physGpr(x64::PARAM_REG[0])));
        CFG_DEBUG_PRINT("CCLowering", "  hidden ret ptr: v%d = COPY %s\n",
                       static_cast<int>(func->hiddenRetPtrVReg.num()), x64::gprName(x64::PARAM_REG[0]));
    }

    modified_ = true;
}

// Mark the LAST register-marshal COPY in this batch as the end of
// the param-marshal parallel-copy group (FLAG_PM_LAST). Stack-param
// loads (MOV_RM/MOVSD_RM) aren't part of the parallel-move and don't
// need the marker. copy_elim uses this to break its run between
// param-marshal at entry and the IMMEDIATELY-following arg-marshal
// before the next CALL -- without the marker, a `function f(x,y) ->
// int { return g(y,x); }` body produces an adjacent {param-marshal,
// arg-marshal} pair whose run-resolver invents a fake cycle that
// mangles register values via R10 scratch.
// Every COPY here is a MEMBER of that one parallel copy, so record it:
// FLAG_PM_LAST marks only where the group ENDS, and a consumer guessing the
// start ("destination is a parameter register") sweeps in ordinary copies
// the allocator coloured there and resolves them with read-the-old-value
// semantics, inverting a def-use chain.
void markParamMarshal(InstrVec& paramLoads) {
    for (auto& pl : paramLoads)
        if (pl.op == Op::COPY) pl.setFlag(FLAG_PM_MEMBER);
    // The terminator goes on the last register COPY, NOT on a home store that
    // trails it. What ends the run is the last COPY: the resolver breaks its
    // run on copies, and a terminator parked on a store is never acted on --
    // the entry marshal then merges with the immediately-following arg marshal
    // and the run-resolver invents the fake cycle described above. A spilled parameter's home
    // store is a SINK member of this set even when it sits past the
    // terminator -- it reads a pre-copy value either way -- so consumers
    // absorb trailing FLAG_PM_STORE members into the set the terminator just
    // closed rather than expecting the marker to move.
    for (size_t k = paramLoads.size(); k-- > 0; ) {
        if (paramLoads[k].op == Op::COPY) {
            paramLoads[k].setFlag(FLAG_PM_LAST);
            break;
        }
    }
}

void CCLowering::lowerFunctionEntry(CFG& cfg, TypeRegistry& types) {
    if (!cfg.entry || !cfg.function) return;

    Function* func = cfg.function;
    // The ABI view when IRGen produced one (a SysV aggregate parameter occupies
    // two ABI slots but one language slot); otherwise they coincide.
    const auto& params = func->abiParams.empty() ? func->params : func->abiParams;

    // Check if there's anything to lower (params or hidden ret ptr)
    if (params.empty() && func->hiddenRetPtrVReg == NO_REG) return;

    CFG_DEBUG_PRINT("CCLowering", "Lowering %zu parameters (hiddenRetPtr=%d)\n",
                   params.size(), static_cast<int>(func->hiddenRetPtrVReg.num()));

    // IRGen already populated paramVirtRegs with the virtual registers for each param.
    // We insert COPY (for register params) or MOV_RM (for stack params) to those virtual regs.

    // Windows x64 stack layout (callee's view with frame pointer):
    //   [RBP + 0]      = saved RBP (8 bytes, from PUSH RBP)
    //   [RBP + 8]      = return point (8 bytes, pushed by CALL handler)
    //   [RBP + 16..47] = shadow/home space (32 bytes for 4 register params)
    //   [RBP + 48]     = 5th parameter (first overflow arg)
    //   [RBP + 56]     = 6th parameter, etc.
    //
    // From the caller's RSP at CALL time (before return point + RBP are pushed):
    //   [RSP + 0..31]  = shadow space
    //   [RSP + 32]     = 5th parameter (first overflow arg)
    ParamMarshal pm;
    InstrVec& paramLoads = pm.paramLoads;

    if (func->hiddenRetPtrVReg != NO_REG) homeHiddenRetPtr(func, pm);

    // Classify every parameter to its ABI register (or the stack) up front via
    // the one canonical classifier, so the per-param loop just reads the result.
    // On SysV int and FP params fill INDEPENDENT register sequences; on Win64
    // the placement is positional (hasSret shifts the integer slot). The
    // hidden sret pointer consumes PARAM_REG[0] on both ABIs (RCX / RDI).
    const size_t nParams = params.size();
    if (nParams > 64)
        throw std::runtime_error("CCLowering::lowerParameters: >64 parameters unsupported");
    x64::AbiArgClass paramCls[64];
    for (size_t i = 0; i < nParams; ++i) {
        // The same per-argument descriptor every call site builds, so the two sides of a call
        // classify one list one way (a function's own parameters take the SysV convention:
        // calleeUsesSysvArgs's null case). A register-pair parameter that got its registers
        // is already its eightbytes here: IRGen::setupParams rewrote it into scalar ABI params
        // and reassembles them into a home. What remains as an aggregate arrives BY VALUE on
        // the stack -- MEMORY class, or a pair whose registers ran out -- and the ABI parameter
        // carries its address, so all this pass has to do is LEA the incoming slot. Its
        // footprint also keeps the ordinals of every later stack parameter right -- the one
        // after a 48-byte Font starts six slots along, not one.
        sysv::fillArgClass(types, params[i].second, nullptr, paramCls[i]);
    }
    x64::AbiArgPlacement paramLoc[64];
    x64::abiClassifyArgs(paramCls, nParams,
                         /*hasSret=*/func->hiddenRetPtrVReg != NO_REG, paramLoc);
    func->paramArrivals.assign(paramLoc, paramLoc + nParams);

    // Does a register-passed parameter of this type arrive with garbage above
    // its declared width? The x86-64 ABI defines only the low `size` bytes of
    // the arrival register for a narrow integral argument, exactly as it defines
    // only the low bytes of a narrow return. IRGen already handles the return
    // direction (stampCallReturnCanon / emitCallReturnExtension); this is the
    // mirror for the parameter direction.
    //
    // It matters because the value does NOT stay narrow: an int parameter used
    // as a 64-bit loop bound is compared with a full-width `cmp r12, rbx`, and a
    // spilled one is homed with a size-8 store. Both read bits the caller never
    // promised, so the trip count would depend on the caller's leftover
    // register contents.
    // Canonicalize IN PLACE in the arrival register, emitted ahead of the whole
    // param marshal. Doing it here rather than inside either arm below means the
    // register-passed COPY and the spilled size-8 home store both pick up the
    // canonical value with no further change, and -- because it only rewrites
    // bits the ABI left undefined -- it cannot perturb the parallel-copy group's
    // source/sink ordering the way an instruction inserted into the group would.
    InstrVec paramCanon;
    for (size_t i = 0; i < nParams; ++i) {
        if (paramLoc[i].isFP || paramLoc[i].reg < 0) continue;   // FP / stack-passed
        const uint8_t w = narrowIntCanonWidth(types, params[i].second);
        if (!w) continue;
        Instruction ext;
        ext.op = Op::MOVX_RR;
        ext.rd = physGpr(paramLoc[i].reg);
        ext.rs1 = physGpr(paramLoc[i].reg);
        ext.size = w;
        const bool isSigned = narrowIntCanonSigned(types, params[i].second);
        if (isSigned) ext.setFlag(FLAG_SIGNED);
        paramCanon.push_back(ext);
        CFG_DEBUG_PRINT("CCLowering", "  param %zu: canonicalize %s from %d bytes (%s)\n",
                        i, x64::gprName(paramLoc[i].reg), w, isSigned ? "signed" : "unsigned");
    }
    // FRONT, not back: appended, these would follow the hidden-return-pointer
    // COPY pushed earlier -- INSIDE the parallel-copy group, as a non-COPY
    // without FLAG_PM_MEMBER. The group's resolver is then free to order the
    // copies around a fixed in-place write to an ARRIVAL register, and when the
    // sret vreg is coloured to a later parameter's arrival register,
    // `mov r8, rcx` (sret) can land before `movsxd r8, r8d` (canonicalise
    // param 1) and truncate the return pointer to 32 bits.
    //
    // At the front they run before ANY write to an arrival register, so every
    // copy in the group reads a canonical value and the group stays contiguous
    // for the resolver.
    paramLoads.insert(paramLoads.begin(), paramCanon.begin(), paramCanon.end());

    for (size_t i = 0; i < params.size(); ++i) {
        // Get the virtual register IRGen allocated for this parameter
        VReg virtReg = (i < func->paramVirtRegs.size()) ? func->paramVirtRegs[i] : NO_REG;
        if (virtReg == NO_REG) {
            CFG_DEBUG_PRINT("CCLowering", "  param %zu: no virtual reg assigned\n", i);
            continue;
        }

        // Check if parameter is float/double (needs XMM register)
        TypeInfo::ConstPointer paramType = params[i].second;
        bool isXmm = paramLoc[i].isFP;

        // Physical register for this parameter (-1 if stack-passed), from the
        // ABI classification computed above (positional Win64 / classified SysV).
        int8_t physReg = paramLoc[i].reg;

        // NOTE: nothing aggregate-specific here. IRGen::setupParams rewrites a
        // SysV aggregate parameter into its eightbytes as ordinary scalar
        // parameters and reassembles them into a home itself, so by the time a
        // function reaches this pass every parameter is a scalar.

        FrameSlotId spillSlot = spilledParamSlotOf(func, virtReg);

        if (physReg >= 0) lowerRegisterParam(i, virtReg, physReg, isXmm, spillSlot, pm);
        else lowerStackParam(types, func, i, virtReg, paramType, isXmm, paramLoc[i], spillSlot, pm);
    }

    // Emit the stack-spill bounces BEFORE the register/vreg param loads so
    // their transient R11 use can't clobber a param the colorer placed in
    // R11 (see ParamMarshal::stackSpillBounces). They sit after the hidden-ret
    // homing already at paramLoads.front(), which is independent (RCX vs R11).
    if (!pm.stackSpillBounces.empty()) {
        paramLoads.insert(paramLoads.begin(),
                          pm.stackSpillBounces.begin(), pm.stackSpillBounces.end());
    }

    // MEMORY-class address LEAs go LAST: every arrival register has been read
    // into its own vreg by now, so an LEA that happens to be coloured onto one
    // of them can no longer destroy a parameter that had not been copied yet.
    if (!pm.memParamLeas.empty()) {
        paramLoads.insert(paramLoads.end(),
                          pm.memParamLeas.begin(), pm.memParamLeas.end());
    }

    // Insert AFTER ALLOC_LOCALS *and* after any callee-saved register
    // saves the SSA pipeline already emitted right behind ALLOC_LOCALS.
    // The save-then-load order matters: param-load may write a callee-
    // saved physreg (e.g. RBX) that the prologue must capture in its
    // original caller-supplied form first. Skipping past the saves
    // keeps the prologue invariant: ALLOC_LOCALS -> SAVES -> param loads.
    //
    // We MUST restrict the skip to callee-saved physregs only. The
    // legacy allocator path emits other MOV_MR-with-physreg-source
    // sequences directly after ALLOC_LOCALS (e.g., the hidden-return-
    // pointer copy from RCX to its stack home). Treating those as
    // "saves" reorders the prologue and breaks the body's expectation
    // that the param has been homed before any param-load runs.
    //
    // A true callee-save store is told from any other post-ALLOC_LOCALS
    // MOV by the FLAG_PROLOGUE_SAVE tag set in emitCalleeSavedSaveRestore;
    // "rs1 is a callee-saved physreg" would also match a spilled-param
    // store whose color happens to fall on RBX/RSI/R12-15/XMM6+.
    // Any non-prologue-save instruction (including the SSA pipeline's
    // spilled-param stores emitted later in SpillLower) ends the skip.
    auto& instrs = cfg.entry->irBlock->instructions;
    size_t insertPos = cfgAfterPrologueSaves(*cfg.entry->irBlock);
    markParamMarshal(paramLoads);
    instrs.insert(instrs.begin() + insertPos, paramLoads.begin(), paramLoads.end());
}

void CCLowering::lowerRegisterParam(size_t i, VReg virtReg, int8_t physReg, bool isXmm,
                                    const FrameSlotId& spillSlot, ParamMarshal& pm) {
    // Register-passed parameter. If spilled, store the incoming
    // physreg directly into the spill slot -- no COPY,
    // no vreg materialization at entry. The slot then serves
    // every RELOAD at use sites and the post-rename vreg has
    // no live range at all here.
    const VReg physOperand = isXmm ? physVec(physReg) : physGpr(physReg);
    if (spillSlot.valid()) {
        Instruction store = isXmm
            ? Instr::movsd_mr_slot(spillSlot, physOperand)
            : Instr::mov_mr_slot(spillSlot, physOperand, /*size=*/8);
        // This home store READS the param's arrival register and is a
        // SINK member of the entry param-marshal parallel copy: copy_elim
        // must emit it before any in-group register COPY whose colour
        // overwrites that arrival register, or the copy is lost.
        // FLAG_PM_STORE routes it into the parallel-copy
        // group instead of being flushed and left in param-emission order.
        store.setFlag(FLAG_PM_STORE);
        pm.paramLoads.push_back(store);
        CFG_DEBUG_PRINT("CCLowering",
            "  param %zu (spilled): %s slot(Spill,%u), %s\n",
            i, isXmm ? "MOVSD_MR" : "MOV_MR",
            frameSlotIndex(spillSlot),
            isXmm ? "XMM" : x64::gprName(physReg));
    } else {
        // Register-passed parameter: virtReg = COPY physReg
        pm.paramLoads.push_back(Instr::copy(virtReg, physOperand));

        if (isXmm) {
            CFG_DEBUG_PRINT("CCLowering", "  param %zu: v%d = COPY XMM%d (float/double)\n",
                           i, static_cast<int>(virtReg.num()), physReg);
        } else {
            CFG_DEBUG_PRINT("CCLowering", "  param %zu: v%d = COPY %s\n",
                           i, static_cast<int>(virtReg.num()), x64::gprName(physReg));
        }
    }
    modified_ = true;
}

void CCLowering::lowerStackParam(TypeRegistry& types, Function* func, size_t i, VReg virtReg,
                                 const TypeInfo* paramType, bool isXmm,
                                 const x64::AbiArgPlacement& loc, const FrameSlotId& spillSlot,
                                 ParamMarshal& pm) {
    // Stack-passed parameter: emit a slot-form load. The
    // concrete `[RBP+disp]` substitution happens
    // in FrameFinalize once the callee-save count is known. The
    // stack ordinal comes from the ABI classification (source order
    // among stack-passed params); FrameFinalize doesn't re-apply the
    // hidden-retptr shift (already folded into the classification).
    const uint32_t stackIdx = loc.stackOrd;
    FrameSlotId stackSlot = func->frameBuilder.stackParamSlot(stackIdx);

    // An object on the stack (MEMORY class, or a register-pair aggregate
    // whose registers ran out): the OBJECT, not a pointer to it.
    // Phorm's body already treats an aggregate parameter as a pointer,
    // so the whole of receiving one by value is taking the ADDRESS of
    // where the caller put it -- an LEA, never a load. Loading here
    // would hand the body the first eight bytes of the object as if
    // they were its address.
    //
    // The caller's copy is the callee's to scribble on: by-value means
    // the callee got its own, and that copy dies with the call.
    if (loc.stackSlots > 0) {
        if (spillSlot.valid()) {
            // Same entry-time R11 bounce the spilled load path uses,
            // and safe for the same reason documented there.
            pm.stackSpillBounces.push_back(Instr::lea_r_slot(physGpr(x64::R11), stackSlot));
            pm.stackSpillBounces.push_back(Instr::mov_mr_slot(spillSlot, physGpr(x64::R11),
                                                              /*size=*/8));
        } else {
            // Deferred to AFTER every register parameter's arrival
            // COPY. This LEA defines its vreg out of thin air (a frame
            // slot address, reading no arrival register), and the
            // colourer may well give it one of the ABI argument
            // registers -- with the aggregate on the stack, `[](Vec3
            // v, int i)` has `i` arriving in RDI, and an LEA into RDI
            // emitted first would destroy `i` before its own copy read
            // it. Nothing here depends
            // on ordering the other way, so last is always safe.
            pm.memParamLeas.push_back(Instr::lea_r_slot(virtReg, stackSlot));
        }
        CFG_DEBUG_PRINT("CCLowering",
            "  param %zu: v%d = LEA slot(StackParam, %u) (MEMORY-class "
            "aggregate, %u slots)\n",
            i, static_cast<int>(virtReg.num()), stackIdx, (unsigned)loc.stackSlots);
        modified_ = true;
        return;
    }

    if (spillSlot.valid()) {
        // Stack-passed parameter, spilled. Bounce
        // through a transient physreg: load from the caller-
        // frame StackParam slot, store to our Spill slot. No
        // vreg materialized.
        //
        // Safety (R10/R11 are allocatable to body
        // vregs): the bounce is at function ENTRY, inserted at the
        // head of `paramLoads` (see lowerFunctionEntry), so it runs after
        // ALLOC_LOCALS and FLAG_PROLOGUE_SAVE callee-saved stores
        // but BEFORE any body code or the register-passed
        // `virtReg = COPY physReg` paramLoads.
        //   * R11 (caller-saved on Win64; no ABI live-in): at entry
        //     it holds the caller's discardable value, so the
        //     transient use clobbers nothing of ours. If the
        //     colorer mapped a body vreg V to R11, V's first DEF
        //     comes via a subsequent paramLoad COPY or a later
        //     body instruction -- both run after the bounce, so the
        //     bounce's R11 write is shadowed by the first body DEF
        //     (SSA guarantees the first USE of V comes after its
        //     first DEF).
        //   * XMM_ENTRY_SCRATCH, for the same reasons: volatile and no
        //     argument (xmm5 on Win64, xmm15 on SysV). NOT a
        //     callee-saved register: XMM15 on Win64 is saved only
        //     when the colourer happens to use it, so a bounce
        //     through it could destroy the caller's xmm15.
        const int8_t scratch = isXmm ? x64::XMM_ENTRY_SCRATCH : x64::R11;
        const VReg scratchOperand = isXmm ? physVec(scratch) : physGpr(scratch);
        // Narrow integral: load at the DECLARED width, extending. The
        // caller only wrote that many bytes of this stack slot, so a
        // size-8 load picks up whatever was above it (same ABI hole as
        // the register-passed arrival registers canonicalized above).
        const uint8_t bounceW = narrowIntCanonWidth(types, paramType);
        Instruction load = isXmm
            ? Instr::movsd_rm_slot(scratchOperand, stackSlot)
            : Instr::load_rm_slot(scratchOperand, stackSlot,
                                  bounceW ? bounceW : uint8_t{8},
                                  bounceW && narrowIntCanonSigned(types, paramType));
        Instruction store = isXmm
            ? Instr::movsd_mr_slot(spillSlot, scratchOperand)
            : Instr::mov_mr_slot(spillSlot, scratchOperand, /*size=*/8);
        pm.stackSpillBounces.push_back(load);
        pm.stackSpillBounces.push_back(store);
        CFG_DEBUG_PRINT("CCLowering",
            "  param %zu (stack, spilled): scratch=%s slot(StackParam,%u) -> slot(Spill,%u)\n",
            i, isXmm ? x64::xmmName(scratch) : "R11",
            stackIdx, frameSlotIndex(spillSlot));
    } else if (isXmm) {
        // Structural, not by NAME. `f64` is a distinct TypeInfo from
        // `double` with the same trait and size, so a name test would
        // load an f64 stack parameter with MOVSS -- 4 of its 8 bytes.
        //
        // We are inside the isXmm branch, so size 8 means double/f64
        // and size 4 means float/f32; that covers every alias.
        bool isDouble = paramType && paramType->size == 8;
        Instruction load = isDouble
            ? Instr::movsd_rm_slot(virtReg, stackSlot)
            : Instr::movss_rm_slot(virtReg, stackSlot);
        pm.paramLoads.push_back(load);

        CFG_DEBUG_PRINT("CCLowering", "  param %zu: v%d = %s slot(StackParam, %u) (float/double stack param)\n",
                       i, static_cast<int>(virtReg.num()), isDouble ? "MOVSD_RM" : "MOVSS_RM", stackIdx);
    } else {
        // Narrow integral: load at the DECLARED width, extending -- see
        // the bounce path above for why a size-8 load is wrong here.
        const uint8_t stackW = narrowIntCanonWidth(types, paramType);
        Instruction load = Instr::load_rm_slot(virtReg, stackSlot,
                                              stackW ? stackW : uint8_t{8},
                                              stackW && narrowIntCanonSigned(types, paramType));
        pm.paramLoads.push_back(load);

        CFG_DEBUG_PRINT("CCLowering", "  param %zu: v%d = MOV_RM slot(StackParam, %u)\n",
                       i, static_cast<int>(virtReg.num()), stackIdx);
    }
    modified_ = true;
}

void CCLowering::lowerBlock(CFGBlock* block, TypeRegistry& types) {
    auto& instrs = block->irBlock->instructions;
    if (std::none_of(instrs.begin(), instrs.end(), [](const Instruction& in) {
            return in.op == OpRegistry::RETURN || isCallOp(in.op);
        }))
        return;
    InstrVec newInstrs;
    newInstrs.reserve(instrs.size() * 2);  // May grow with copies

    for (size_t i = 0; i < instrs.size(); ++i) {
        Instruction& instr = instrs[i];

        // RETURN (runtime-registered SKIP) -- CCLowering must still
        // lower it to COPY + X86_RET ; the SKIP byte-emit semantics only
        // come into play if a stray RETURN survives this pass.
        if (instr.op == OpRegistry::RETURN) {
            lowerReturn(instr, newInstrs);
            continue;
        }
        // CALL / CALL_INDIRECT.
        if (isCallOp(instr.op)) {
            lowerCall(instr, newInstrs, types);
            continue;
        }

        // Keep instruction as-is
        newInstrs.push_back(std::move(instr));
    }

    instrs = std::move(newInstrs);
    modified_ = true;
}

size_t classifyCallArgs(const Instruction& call, TypeRegistry& types,
                        x64::AbiArgClass* argCls, x64::AbiArgPlacement* argLoc) {
    const size_t numRegArgs =
        std::min(call.callArgs.size(), static_cast<size_t>(x64::NUM_PARAM_REGS));
    // Classify every argument to its ABI register once (positional Win64 /
    // classified SysV). callArgTypes retains ALL args (never trimmed -- see the
    // resize note below), so it is the source of truth for per-arg FP-ness even
    // after callArgs is trimmed to the register args. hasSret=false: a caller's
    // hidden sret pointer, when present, is already an explicit leading arg.
    //
    // A trailing `void` arg-type is the zero-parameter marker, NOT an argument:
    // the signature convention is [ret, void] == 0 params (callable_registry.h),
    // carried onto the call's arg-type list (after an sret pointer is prepended
    // it becomes [sretPtr, void]). `void` is zero-sized and never occupies a
    // parameter register, so it must be excluded from classification -- otherwise
    // abiClassifyArgs hands it a phantom param reg, which the SysV compaction
    // below pushes into callArgs (the Win64 path rebuilds callArgs from the
    // void-free vreg list, so it already accounts for the marker). PHORM_VERIFY
    // then reads that phantom reg as a live use and false-positives when an
    // earlier call has clobbered it. There is only ever one void marker, in the
    // last arg slot.
    size_t nArgTypes = call.callArgTypes().size();
    while (nArgTypes > 0 &&
           call.callArgTypes()[nArgTypes - 1] == types.builtins().t_void)
        --nArgTypes;
    const size_t nClassify = std::max(nArgTypes, numRegArgs);
    if (nClassify > 64)
        throw std::runtime_error("CCLowering::lowerCall: >64 arguments unsupported");
    for (size_t i = 0; i < nClassify; ++i) {
        TypeInfo::ConstPointer at =
            i < call.callArgTypes().size() ? call.callArgTypes()[i] : nullptr;
        // An aggregate ARGUMENT diverges on SysV: 16 bytes or less rides in one
        // or two registers classified per eightbyte, where Phorm has a pointer
        // to it. Above 16 it goes on the stack BY VALUE (MEMORY class); IRGen
        // has already copied those bytes into the outgoing area, so lowerCall's
        // store loop skips them and only their slot footprint matters here.
        // Every callee, not just foreign ones: lowerParameters reassembles an
        // aggregate parameter out of its arrival registers into a home, so a
        // Phorm callee reads the same registers a C callee does. One
        // convention, so a Phorm function is callable from C and vice versa,
        // and there is no per-callee rule to get wrong.
        sysv::fillArgClass(types, at, call.callTarget(), argCls[i]);
    }
    x64::abiClassifyArgs(argCls, nClassify, /*hasSret=*/false, argLoc);
    return nClassify;
}

bool callHasStackArg(const Instruction& call, TypeRegistry& types) {
    if (!isCallOp(call.op) || call.callArgs.size() > 64 || call.callArgTypes().size() > 64) return false;
    x64::AbiArgClass cls[64]{};
    x64::AbiArgPlacement loc[64]{};
    const size_t n = classifyCallArgs(call, types, cls, loc);
    for (size_t i = 0; i < n; ++i)
        if (loc[i].reg < 0) return true;
    return false;
}

uint64_t stackStagedArgMask(const Instruction& call, TypeRegistry& types) {
#ifdef _WIN32
    (void)call; (void)types;
    return 0;   // Win64 passes an aggregate by address: the callee reads through the pointer
#else
    if (!isCallOp(call.op) || call.hasFlag(FLAG_CALL_OVERFLOW_LOWERED)) return 0;
    if (call.callArgs.empty() || call.callArgs.size() > 64 || call.callArgTypes().size() > 64) return 0;
    x64::AbiArgClass cls[64]{};
    x64::AbiArgPlacement loc[64]{};
    if (classifyCallArgs(call, types, cls, loc) != call.callArgs.size()) return 0;
    uint64_t mask = 0;
    for (size_t i = 0; i < call.callArgs.size(); ++i)
        if (loc[i].stackSlots > 0 && x64::isVirtualReg(call.callArgs[i])) mask |= uint64_t(1) << i;
    return mask;
#endif
}

// Flags the COPYs emitted since `first` as one parallel-copy group (every member, and the
// last as its end); a no-op when none were emitted.
void markParallelCopyGroup(InstrVec& output, size_t first) {
    if (output.size() > first) {
        // Mark every MEMBER, not just the terminator -- the group's start has to
        // be recorded too, or a consumer must infer its extent (lowerParameters).
        for (size_t k = first; k < output.size(); ++k)
            if (output[k].op == Op::COPY) output[k].setFlag(FLAG_PM_MEMBER);
        output.back().setFlag(FLAG_PM_LAST);
    }
}

// Copies the call's result out of its return register (XMM0 / RAX) into callResult.
void emitCallResultCopy(Instruction& call, InstrVec& output) {
    if (call.callResult() != NO_REG) {
        // Copy result from appropriate physical register based on type
        // A float/double return value is in XMM0, an integer/pointer one in RAX.
        const bool fp = call.isResultFP();
        Instruction copy = Instr::copy(call.callResult(), fp ? physVec(x64::XMM_RET_REG) : physGpr(x64::RAX));
        CFG_DEBUG_PRINT("CCLowering", "  result: v%d = COPY %s\n", static_cast<int>(call.callResult().num()), fp ? "XMM0" : "RAX");
        // This result COPY is its own one-element parallel group: `dst =
        // callResult`, complete in itself, and it must not merge with a
        // following arg-marshal.
        copy.setFlag(FLAG_PM_MEMBER);
        copy.setFlag(FLAG_PM_LAST);
        output.push_back(copy);
    }
}

void CCLowering::lowerCall(Instruction& call, InstrVec& output, TypeRegistry& types) {
    CFG_DEBUG_PRINT("CCLowering", "Lowering CALL to %s, args=%zu, argTypes=%zu\n",
                   call.funcName().c_str(), call.callArgs.size(), call.callArgTypes().size());

    // IRGen uses callArgs vector for arguments (virtual register numbers)
    // callArgTypes contains type info for each argument (if available)
    x64::AbiArgClass argCls[64];
    x64::AbiArgPlacement argLoc[64];
    [[maybe_unused]] const size_t nClassify = classifyCallArgs(call, types, argCls, argLoc);   // SysV only

    // NOTE: no aggregate handling for ARGUMENTS here. IRGen::splitAggregateArgs
    // has already replaced each register-passed aggregate with its eightbytes,
    // retyped as scalars, so by the time a call reaches this pass its arguments
    // are all scalars and the classification above places them. Doing the split
    // here instead required creating virtual registers, which cc_lowering runs
    // too late to do -- see the note in splitAggregateArgs.

#ifdef _WIN32
    lowerCallArgsWin64(call, output, types, argLoc);
#else
    // SysV: classified per-position marshaling. Handles all-integer overflow AND
    // mixed int/FP interleave (an int overflows to the stack while a later FP
    // still takes a register, or vice versa) uniformly via the classifier's
    // per-arg (reg / stackOrd) placement.
    if (call.hasFlag(FLAG_CALL_OVERFLOW_LOWERED))
        lowerCallArgsSysVPretrimmed(call, output, argLoc, nClassify);
    else
        lowerCallArgsSysVClassified(call, output, argLoc, nClassify);
#endif

    // Emit the call itself. No post-call ADD RSP: the outgoing area
    // is part of the function's frame, freed by the epilogue's single
    // `add rsp, stackSize` (or equivalent `mov rsp, rbp`).
    output.push_back(call);

    // NOTE: a SysV register-returned aggregate is NOT handled here. IRGen emits
    // the moves out of RAX:RDX / XMM0:XMM1 itself, immediately after the CALL,
    // and clears callResult -- so such a call arrives with no result to copy and
    // falls through this block untouched. See IRGen::stampCallReturnCanon.

    // IRGen uses callResult for the return value register
    emitCallResultCopy(call, output);

    modified_ = true;
}

#ifdef _WIN32
// xmmArgMask from callArgTypes, by source position (covers all args including overflow --
// the interpreter uses it for FFI stack arg marshaling). Win64's register args are the
// first four by position, so this is also their position in the lowered callArgs.
void setXmmArgMaskFromTypes(Instruction& call, TypeRegistry& types) {
    call.xmmArgMask = 0;
    for (size_t i = 0; i < call.callArgTypes().size() && i < 16; ++i) {
        if (call.callArgTypes()[i] && types.isFloatingPoint(call.callArgTypes()[i])) {
            call.xmmArgMask |= static_cast<uint16_t>(1u << i);
        }
    }
}

void CCLowering::lowerCallArgsWin64(Instruction& call, InstrVec& output, TypeRegistry& types,
                                    const x64::AbiArgPlacement* argLoc) {
    // Positional: the first NUM_PARAM_REGS arguments go in registers. (SysV places by
    // class instead, from argLoc.)
    size_t numRegArgs = std::min(call.callArgs.size(), static_cast<size_t>(x64::NUM_PARAM_REGS));
    // Overflow args (5th+): MOV directly into the pre-reserved outgoing
    // arg area at fixed RSP-relative offsets. The function's prologue
    // already reserved 32 bytes of shadow + N*8 bytes of overflow space
    // via patchAllocLocals (irgen.cpp), so RSP doesn't move in the body
    // around calls -- the area lives at [RSP+SHADOW..+SHADOW+N*8-1] and
    // is overwritten in place per call.
    //
    // This mirrors what every production x64 compiler does (MSVC, Clang,
    // GCC) and is required for clean Windows x64 SEH unwinding through
    // a JIT frame: the unwinder assumes RSP is stable across the body.
    size_t numOverflow = call.callArgs.size() > numRegArgs ?
                         call.callArgs.size() - numRegArgs : 0;
    if (numOverflow > 0) {
        storeCallOverflowArgsWin64(call, output, types, numRegArgs);
    }

    // Emit param register COPYs (args 0-3 into RCX/RDX/R8/R9).
    // At this point, callArgs are virtual register numbers. After register
    // allocation maps them to physical registers, the COPY sequence may have
    // write-before-read conflicts (parallel move problem). The CopyEliminationSsa
    // pass resolves these conflicts using topological ordering and scratch regs.
    size_t firstArgCopyIdx = output.size();
    for (size_t i = 0; i < numRegArgs; ++i) {
        if (call.callArgs[i] == NO_REG) continue;

        bool isXmm = false;
        if (i < call.callArgTypes().size() && call.callArgTypes()[i]) {
            isXmm = types.isFloatingPoint(call.callArgTypes()[i]);
            CFG_DEBUG_PRINT("CCLowering", "  arg %zu type: %s, isFloatingPoint=%d\n",
                           i, call.callArgTypes()[i]->name.c_str(), isXmm);
        } else {
            CFG_DEBUG_PRINT("CCLowering", "  arg %zu: no type info (argTypes.size=%zu)\n",
                           i, call.callArgTypes().size());
        }

        // Destination ABI register from the classification (positional Win64 /
        // classified SysV). isXmm derived from callArgTypes above picks the file;
        // argLoc[i].reg gives the physical reg.
        Instruction copy = Instr::copy(isXmm ? physVec(argLoc[i].reg) : physGpr(argLoc[i].reg), call.callArgs[i]);

        // An `int` argument moves at 32 bits, not 64: `mov ecx, eax` (89 C1)
        // rather than a REX.W `mov rcx, rax` (48 89 C1), one prefix byte less
        // per argument per call site.
        //
        // ONLY width 4. A 32-bit move writes the WHOLE 64-bit register (the
        // upper half is zeroed), so it is a clean full-register def. A 1- or
        // 2-byte move is a PARTIAL register write that leaves the upper bits
        // standing -- a different value, and a false dependency besides -- so
        // those stay at 8.
        //
        // That zeroing is also why this is safe and not merely smaller: it drops
        // a negative int's canonical sign-extension, and the callee owns the
        // narrow-parameter contract either way. A Phorm callee re-establishes it
        // from the low 32 bits in the paramCanon emitted above, and where the
        // peephole deleted that canon it did so only after proving every read of
        // the parameter is narrow. An extern/C callee is entitled by the ABI to
        // the low 32 bits alone, which is exactly what this passes.
        if (!isXmm) {
            static const bool narrowArgCopy = kNarrowArgCopy.asBool();
            if (narrowArgCopy && i < call.callArgTypes().size() &&
                narrowIntCanonWidth(types, call.callArgTypes()[i]) == 4)
                copy.size = 4;
        }

        if (isXmm) {
            CFG_DEBUG_PRINT("CCLowering", "  arg %zu: %s = COPY v%d (float/double)\n",
                           i, x64::xmmName(argLoc[i].reg), static_cast<int>(call.callArgs[i].num()));
        } else {
            CFG_DEBUG_PRINT("CCLowering", "  arg %zu: %s = COPY %s\n",
                           i, x64::gprName(static_cast<int8_t>(hwIndex(copy.rd))), x64::gprName(static_cast<int8_t>(call.callArgs[i].num())));
        }
        output.push_back(copy);
    }
    // Mark the LAST arg-marshal COPY (if any were emitted) as the end of
    // this call's parallel-copy group. See lowerParameters for the
    // rationale -- without FLAG_PM_LAST, copy_elim merges this group with
    // an immediately-preceding one (param-marshal, or a prior call's
    // arg-marshal in `g(...); h(...)` back-to-back patterns) and the
    // resolver invents fake cycles.
    markParallelCopyGroup(output, firstArgCopyIdx);

    // No per-call SUB RSP: the function's prologue already reserved the
    // shadow + overflow area (see irgen.cpp::patchAllocLocals). RSP is
    // stable across the body -- required for Windows x64 SEH unwinding.

    // Trim callArgs to register args only -- overflow args are on the stack now.
    // Store overflow count so interpreter can read them from the stack.
    // NOTE: callArgTypes is intentionally NOT trimmed. It retains type info for
    // ALL arguments (register + stack). The interpreter uses callArgTypes[i] for
    // i >= callArgs.size() to get type info for stack-based overflow args (e.g.
    // to detect string args that need c_str() conversion for FFI). This mirrors
    // how real compilers (LLVM, GCC) keep full type signatures on call nodes even
    // after lowering splits operands into register vs stack locations.
    call.callArgs.resize(numRegArgs);
    // If the SSA pre-coloring pass already lowered the overflow args to stack
    // stores (FLAG_CALL_OVERFLOW_LOWERED), callArgs is already trimmed to the
    // register args and numStackArgs is already set -- don't clobber it to the
    // now-zero local numOverflow (the overflow store loop above is also a
    // no-op since numOverflow==0). See lowerCallOverflowArgsSsa.
    if (!call.hasFlag(FLAG_CALL_OVERFLOW_LOWERED))
        call.setNumStackArgs(static_cast<uint32_t>(numOverflow));

    // Build xmmArgMask from callArgTypes (compile-time, covers all args
    // including overflow -- interpreter uses it for FFI stack arg marshaling).
    setXmmArgMaskFromTypes(call, types);

    // Update callArgs to reflect physical registers after COPY (from the ABI
    // classification: positional Win64 / classified SysV).
    for (size_t i = 0; i < numRegArgs; ++i) {
        call.callArgs[i] = argLoc[i].isFP ? physVec(argLoc[i].reg) : physGpr(argLoc[i].reg);
    }
}

// Win64 overflow args (5th+): one store each into the outgoing-arg area.
void CCLowering::storeCallOverflowArgsWin64(Instruction& call, InstrVec& output,
                                            TypeRegistry& types, size_t numRegArgs) {
    for (size_t idx = numRegArgs; idx < call.callArgs.size(); ++idx) {
        VReg argReg = call.callArgs[idx];
        if (argReg == NO_REG) continue;

        bool isXmm = false;
        if (idx < call.callArgTypes().size() && call.callArgTypes()[idx]) {
            isXmm = types.isFloatingPoint(call.callArgTypes()[idx]);
        }

        // The overflow arg goes into the outgoing-arg area via slot
        // form, so the frame layer owns the offset: FrameFinalize
        // resolves OutgoingArg slots RSP-relative to
        // `SHADOW_SPACE_SIZE + 8*index` (stable across the body; the
        // SUB-RSP allocation reserves the region).
        const uint32_t argOrdinal = static_cast<uint32_t>(idx - numRegArgs);
        FrameSlotId outSlot = func_->frameBuilder.outgoingArgSlot(argOrdinal);

        if (isXmm) {
            // movsd qword [rsp + SHADOW + 8*ordinal], xmm
            output.push_back(Instr::movsd_mr_slot(outSlot, argReg));
            CFG_DEBUG_PRINT("CCLowering", "  arg %zu (stack): MOVSD [outSlot %u], v%d\n",
                            idx, argOrdinal, static_cast<int>(argReg.num()));
        } else {
            // mov qword [rsp + SHADOW + 8*ordinal], reg
            output.push_back(Instr::mov_mr_slot(outSlot, argReg, /*size=*/8));
            CFG_DEBUG_PRINT("CCLowering", "  arg %zu (stack): MOV [outSlot %u], v%d\n",
                            idx, argOrdinal, static_cast<int>(argReg.num()));
        }
    }
}
#else
// The SSA overflow pass already trimmed callArgs to the register args: re-place them by
// the up-front classification.
void CCLowering::lowerCallArgsSysVPretrimmed(Instruction& call, InstrVec& output,
                                             const x64::AbiArgPlacement* argLoc,
                                             size_t nClassify) {
    // The SSA overflow pass trimmed callArgs to the register args in source
    // order. By THIS point (post-colouring) callArgs holds PHYSICAL register
    // numbers, so xmmVirtuals.count(callArgs[i]) is meaningless here -- its
    // keys are virtual regs, so it returns 0 for every arg, misclassifying
    // the FP args as integer and shifting the whole int/FP register
    // assignment. Use the classification computed up front instead (argLoc,
    // derived from callArgTypes): compact its register args (reg>=0) in the
    // SAME source order the SSA pass kept, giving each kept arg's target reg
    // + FP-ness directly.
    int8_t tgt[64];
    bool   tgtFP[64];
    {
        size_t k = 0;
        for (size_t i = 0; i < nClassify && k < 64; ++i) {
            if (argLoc[i].reg < 0) continue;     // stack arg -- already spilled
            tgt[k]   = argLoc[i].reg;
            tgtFP[k] = argLoc[i].isFP;
            ++k;
        }
    }
    size_t firstCopy = output.size();
    for (size_t i = 0; i < call.callArgs.size() && i < 64; ++i) {
        if (call.callArgs[i] == NO_REG) continue;
        output.push_back(Instr::copy(tgtFP[i] ? physVec(tgt[i]) : physGpr(tgt[i]), call.callArgs[i]));
    }
    markParallelCopyGroup(output, firstCopy);
    // numStackArgs already set by the SSA pass. xmmArgMask bit i is callArgs[i]'s class:
    // every consumer of a lowered call reads it by position in the compacted list.
    call.xmmArgMask = 0;
    for (size_t i = 0; i < call.callArgs.size() && i < 64; ++i) {
        call.callArgs[i] = tgtFP[i] ? physVec(tgt[i]) : physGpr(tgt[i]);
        if (tgtFP[i]) call.xmmArgMask |= static_cast<uint16_t>(1u << i);
    }
}

// Full callArgs (no SSA pre-trim): stores the stack args, COPYs the register args, then
// sets numStackArgs / xmmArgMask and compacts callArgs from argLoc.
void CCLowering::lowerCallArgsSysVClassified(Instruction& call, InstrVec& output,
                                             const x64::AbiArgPlacement* argLoc,
                                             size_t nClassify) {
    // No SSA pre-trim (<=limit calls, or the legacy allocator which spills
    // freely and never hits the clique): full callArgs, per-position argLoc
    // drives stores (stack args) then COPYs (register args).
    for (size_t i = 0; i < nClassify; ++i) {
        if (argLoc[i].reg >= 0) continue;                    // register arg -> below
        VReg argReg = (i < call.callArgs.size()) ? call.callArgs[i] : NO_REG;
        if (argReg == NO_REG) continue;
        // An object on the stack (MEMORY class, or a register-pair aggregate
        // whose registers ran out -- sysv::classifyArgList): it is already in
        // the outgoing area, copied there by IRGen::stageMemoryArgs (a
        // MEM_COPY needs a virtual scratch register, which this pass runs too
        // late to create). `argReg` here is the pointer to the source; storing
        // it would overwrite the first eightbyte of the copy with its own
        // address. Reserve the footprint so the frame is sized, then leave it.
        if (argLoc[i].stackSlots > 0) {
            func_->frameBuilder.outgoingArgSlot(
                argLoc[i].stackOrd + argLoc[i].stackSlots - 1u);
            continue;
        }
        FrameSlotId outSlot = func_->frameBuilder.outgoingArgSlot(argLoc[i].stackOrd);
        if (argLoc[i].isFP) output.push_back(Instr::movsd_mr_slot(outSlot, argReg));
        else                output.push_back(Instr::mov_mr_slot(outSlot, argReg, /*size=*/8));
    }
    size_t firstCopy = output.size();
    for (size_t i = 0; i < nClassify; ++i) {
        if (argLoc[i].reg < 0) continue;                     // stack arg -> stored above
        VReg argReg = (i < call.callArgs.size()) ? call.callArgs[i] : NO_REG;
        if (argReg == NO_REG) continue;
        output.push_back(Instr::copy(argLoc[i].isFP ? physVec(argLoc[i].reg) : physGpr(argLoc[i].reg), argReg));
    }
    markParallelCopyGroup(output, firstCopy);

    // Count SLOTS, not arguments. The interpreter's FFI marshalling copies
    // numStackArgs eightbytes from the outgoing area to the real stack, and
    // a SysV MEMORY-class aggregate occupies stackSlots of them -- counting
    // it as one would forward 8 bytes of a 24-byte struct and leave the rest
    // garbage.
    size_t ns = 0;
    for (size_t i = 0; i < nClassify; ++i) {
        if (argLoc[i].reg >= 0) continue;
        ns += argLoc[i].stackSlots > 1 ? argLoc[i].stackSlots : 1u;
    }
    call.setNumStackArgs(static_cast<uint32_t>(ns));

    // Compact callArgs to the register-arg physregs (source order), xmmArgMask bit k
    // the class of the k-th: every consumer of a lowered call (the verifier, the
    // interpreter's marshal, the scratch pickers) reads the mask by position in this
    // list, not by source position -- they differ once a stack arg precedes a register
    // arg. At most 6 + 8 register args, so the mask always holds them.
    // Build into a FRESH vector: nClassify can EXCEED call.callArgs.size() --
    // a closure/lambda indirect call inserts a hidden env-pointer arg that is
    // classified but not present in callArgs -- so compacting in place would
    // write past the end of callArgs.
    VRegArgs compacted;
    compacted.reserve(nClassify);
    call.xmmArgMask = 0;
    for (size_t i = 0; i < nClassify; ++i) {
        if (argLoc[i].reg < 0) continue;
        if (i < call.callArgs.size() && call.callArgs[i] == NO_REG) continue;
        if (argLoc[i].isFP) call.xmmArgMask |= static_cast<uint16_t>(1u << compacted.size());
        compacted.push_back(argLoc[i].isFP ? physVec(argLoc[i].reg) : physGpr(argLoc[i].reg));
    }
    call.callArgs = std::move(compacted);
}
#endif

void CCLowering::lowerReturn(Instruction& ret, InstrVec& output) {
    CFG_DEBUG_PRINT("CCLowering", "Lowering RETURN\n");

    // NOTE: the SysV register-aggregate return is NOT handled here. IRGen emits
    // its own COPY-to-RAX and epilogue for a function's return (see
    // irgen_stmts.cpp), so this path does not run for one.
    //
    // IRGen uses retValue field for the return value register
    if (ret.retValue() != NO_REG) {
        // A float/double return value goes in XMM0, an integer/pointer one in RAX.
        const bool fp = ret.isResultFP();
        Instruction copy = Instr::copy(fp ? physVec(x64::XMM_RET_REG) : physGpr(x64::RAX), ret.retValue());
        if (fp) { CFG_DEBUG_PRINT("CCLowering", "  XMM0 = COPY v%d (float/double)\n", static_cast<int>(ret.retValue().num())); }
        // One-element parallel group ending here; marking it keeps an
        // unrelated following copy out of a fake cycle.
        copy.setFlag(FLAG_PM_MEMBER);
        copy.setFlag(FLAG_PM_LAST);
        output.push_back(copy);
        CFG_DEBUG_PRINT("CCLowering", "  %s = COPY v%d\n",
                       ret.isResultFP() ? "XMM0" : "RAX", static_cast<int>(ret.retValue().num()));
        modified_ = true;
    }

    // Emit the return (convert to X86_RET)
    Instruction x86ret;
    x86ret.op = Op::X86_RET;
    output.push_back(x86ret);
}


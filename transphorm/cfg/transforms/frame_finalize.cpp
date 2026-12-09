#include <transphorm/cfg/transforms/frame_finalize.h>

#include <inphorm/x64_regs.h>

#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <stdexcept>
#include <cstdlib>
#include <cstdio>
#include <cstring>


// Frame-slot verifier (PHORM_FRAMESLOT_VERIFY=1).
//
// Every GPR frame access is slot-form (an OpndSlot operand). The ONLY
// legitimate concrete RBP-based memory ops are the XMM callee-save
// save/restore (FP movsd/movss [rbp-off], emitted by the SSA pipeline;
// handled separately for frameless mode). Any concrete GPR memory op
// based on RBP is a site that would silently use the wrong base under
// frame-pointer omission. Log them loudly so they surface in the test
// suite.
void verifyNoConcreteRbpGprAccess(CFG& cfg) {
    for (auto& block : cfg.blocks) {
        if (!block || !block->reachable || !block->irBlock) continue;
        for (auto& instr : block->irBlock->instructions) {
            if (memBasePos(instr.op) == MemBasePos::None) continue;
            const MemOperand addr = memOperand(instr);
            const RegAddr* r = std::get_if<RegAddr>(&addr);
            if (!r || r->base != physGpr(x64::RBP)) continue;
            // By the value operand's class, not a list of opcodes: a list
            // misses a change of the XMM callee-save's opcode (MOVSD /
            // MOVAPS) and then reports the legitimate saves.
            const bool isFp = (memBasePos(instr.op) == MemBasePos::Rd)
                                  ? instr.isRsFP() : instr.isRdFP();
            if (isFp) continue;  // XMM CSR machinery -- legitimate.
            fprintf(stderr,
                    "[FRAMESLOT-VERIFY] %s: concrete RBP-based GPR frame access "
                    "[%s] -- would break frameless addressing\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    renderInstr(instr).c_str());
        }
    }
}

// The SYMMETRIC leak, and the one that is silently wrong rather than
// merely mis-based: a packed slot ID that has escaped onto an
// instruction WITHOUT the flag. Nothing downstream will resolve it --
// the slot-rewrite loop only rewrites flagged instructions -- so the ID
// survives into the emitted code as an absolute displacement and the
// access runs against a garbage address.
//
// How one escapes: a pass reads `disp` as a number on a slot-form
// instruction and re-materializes it somewhere else -- e.g. SCEV
// reading a slot-form LEA as `getConstant(slotID)` and LSR folding the
// constant into an address: `mov byte [rbx + r12 + 536871053], al`,
// 536871053 being 0x2000008D, Local slot 140, not a displacement.
//
// A real frame displacement is small: positive ones sit near 0 and
// negative ones sign-extend to 0xF???????. A valid non-Invalid kind
// in the high nibble means disp lands in 256MB..1.8GB, which no frame
// access produces, so this does not false-positive on honest code.
void verifyNoLeakedSlotIds(CFG& cfg) {
    for (auto& block : cfg.blocks) {
        if (!block || !block->reachable || !block->irBlock) continue;
        for (auto& instr : block->irBlock->instructions) {
            // Only a register address's displacement executes as one.
            const OpndAddr* a = std::get_if<OpndAddr>(&instr.operand);
            if (!a || a->disp == 0) continue;
            const FrameSlotId leaked{static_cast<uint32_t>(a->disp)};
            const FrameSlotKind k = frameSlotKind(leaked);
            if (k == FrameSlotKind::Invalid || k > kLastFrameSlotKind) continue;
            fprintf(stderr,
                    "[FRAMESLOT-VERIFY] %s: LEAKED slot ID in disp of an "
                    "unflagged instruction [%s] -- decodes as %s slot %u; "
                    "nothing will resolve it and it will execute as an "
                    "absolute address\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    renderInstr(instr).c_str(),
                    frameSlotKindName(k), frameSlotIndex(leaked));
        }
    }
}

void verifyFrameAccesses(CFG& cfg) {
    // Only verify functions that carry slot-form accesses to resolve in
    // THIS run. A function with no slot-form instruction is either
    // frame-access-free or ALREADY resolved by a prior FrameFinalize pass
    // (pmod-loaded / re-finalized functions re-enter the pipeline). Its
    // concrete RBP accesses are correctly-bound prior-run output --
    // verifying them would be a false positive.
    bool hasSlotForm = false;
    for (auto& block : cfg.blocks) {
        if (!block || !block->reachable || !block->irBlock) continue;
        for (auto& instr : block->irBlock->instructions) {
            if (slotAddress(instr)) { hasSlotForm = true; break; }
        }
        if (hasSlotForm) break;
    }
    if (hasSlotForm) {
        verifyNoConcreteRbpGprAccess(cfg);
        verifyNoLeakedSlotIds(cfg);
    }
}

// The RBP-relative displacement of a slot of one of the RBP-relative kinds
// (StackParam, Local, Spill, VecSpill, ParamHome). Returns false for any other
// kind, leaving `disp` untouched.
bool rbpRelativeSlotDisp(CFG& cfg, FrameSlotKind kind, uint32_t index, int32_t& disp) {
    if (kind == FrameSlotKind::StackParam) {
        // Stack-passed param at `index` of the overflow list.
        // Resolved RBP-relative position is the canonical
        //   STACK_PARAM_BASE + 8 * index
        // (saved RBP + return addr + shadow space, then 8 bytes
        // per overflow arg). The PUSH-based callee-save prologue
        // inserts K pushed GPR CSRs between PUSH RBP and SUB RSP,
        // lowering RBP by `8*K` relative to the caller -- so every
        // positive-disp RBP access in this region shifts up by `8*K`.
        // K is the single source `frameBuilder.interCsrPushCount()`.
        const int32_t k = cfg.function
            ? static_cast<int32_t>(cfg.function->frameBuilder.interCsrPushCount())
            : 0;
        disp = x64::STACK_PARAM_BASE + static_cast<int32_t>(index) * 8 + 8 * k;
        return true;
    }

    if (kind == FrameSlotKind::Local) {
        // IRGen-allocated stack local. The slot index encodes the
        // MAGNITUDE of the (negative) RBP-relative offset IRGen
        // assigned: a local at `[RBP - mag]` is
        // `makeFrameSlot(Local, mag)`. Default (frame-pointer)
        // model resolves straight back to `[RBP - mag]`.
        // Negative-disp, so unaffected by the CSR-push geometry.
        // (The frameless `useRspAddressing` branch resolves the same
        // slot RSP-relative instead.)
        const int32_t mag = static_cast<int32_t>(index);
        disp = -mag;
        return true;
    }

    if (kind == FrameSlotKind::Spill) {
        // Spill slots stack downward immediately below the
        // locals area. localsEndBytes is the absolute size of
        // the locals region (set by the SSA pipeline before
        // SpillLower runs); each spill slot is 8 bytes; slot
        // `index` lives at `[RBP - localsEndBytes - (index+1)*8]`.
        // Negative-disp accesses don't shift under the
        // PUSH-based CSR prologue (RBP-relative addressing
        // below RBP is unaffected by CSR pushes since LEA RBP
        // lands at the same canonical position relative to the
        // SUB-allocated locals area).
        const int32_t localsEnd = static_cast<int32_t>(
            cfg.function ? cfg.function->frameBuilder.localsEndBytes : 0);
        disp = -(localsEnd + (static_cast<int32_t>(index) + 1) * 8);
        return true;
    }

    if (kind == FrameSlotKind::VecSpill) {
        // A vector value's spill slot: vecSpillSlotBytes each (a narrower value
        // uses the low bytes), directly below the scalar spill area, so scalar
        // spill layout does not move when a function gains a vector.
        // Only 8-aligned (RBP is 16-aligned, the areas above are 8-byte
        // granular), so SpillLower uses the unaligned moves.
        const int32_t localsEnd = static_cast<int32_t>(
            cfg.function ? cfg.function->frameBuilder.localsEndBytes : 0);
        const int32_t spillArea = static_cast<int32_t>(
            cfg.function ? cfg.function->frameBuilder.spillAreaBytes : 0);
        const int32_t stride = vecSpillSlotBytes(cfg.function ? cfg.function->vectorBytes : uint8_t(0));
        disp = -(localsEnd + spillArea + (static_cast<int32_t>(index) + 1) * stride);
        return true;
    }

    if (kind == FrameSlotKind::ParamHome) {
        // A register-passed param's home. NEGATIVE, in this function's
        // own frame -- below the locals and the spill area, at the
        // displacement the frame builder recorded for it
        // (`frameBuilder.paramHome[idx].rbpDisp`). Not Win64's CALLER-reserved
        // home region at [RBP+16..40]: SysV has no such region, so a
        // store through it would land in the caller's frame above the
        // return address.
        //
        // Entries are laid out by cumulative SIZE, not a fixed 8-byte
        // stride: a 16-byte aggregate home needs 16 contiguous bytes,
        // and a stride would overlap the next entry.
        disp = 0;
        if (cfg.function) {
            const auto& homes = cfg.function->frameBuilder.paramHome;
            if (index < homes.size()) disp = homes[index].rbpDisp;
        }
        return true;
    }

    return false;
}

// Rewrite one slot-form instruction's slot address to its concrete register
// address, by slot kind; a kind with no resolution throws.
void resolveSlotAddress(CFG& cfg, Instruction& instr, const SlotAddr& slotAddr) {
    FrameSlotId slot = slotAddr.slot;
    FrameSlotKind kind = frameSlotKind(slot);
    uint32_t index = frameSlotIndex(slot);

    // Common rewrite step shared by every slot kind: the slot address
    // becomes a register one -- the resolved base (RBP for
    // frame-pointer-relative kinds, RSP for the outgoing-arg / shadow
    // regions) plus the slot's resolved byte offset plus the offset
    // WITHIN the slot (nonzero for an emitter addressing part of a
    // multi-eightbyte home, see mov_mr_slot_at). The kind-specific
    // code just picks the base + computes the offset.
    auto rewriteSlot = [&](VReg base, int32_t disp) {
        setMemOperand(instr, RegAddr{base, NO_REG, 0,
                                                  disp + slotAddr.offset, 0});
    };
    // Bind an RBP-relative slot disp to a concrete base. Default
    // model: [RBP + disp]. Frame-pointer omission: rebind to
    // RSP, UNIFORMLY as [RSP + stackSize + disp] for every disp
    // (locals/spills negative, stack-params/homespace positive).
    //
    // Why uniform: the frameless SUB is N_f = stackSize + 8 (the +8
    // flips the 16-alignment parity that omitting `push rbp`
    // removes). That +8 makes the frameless post-prologue RSP land
    // at EXACTLY the RBP-model RSP (the omitted push-rbp would have
    // dropped RSP by 8; the extra SUB byte-for-byte compensates). So
    // RBP = RSP + stackSize in BOTH models, and [RBP + disp] is
    // [RSP + stackSize + disp] regardless of sign. (An N_f-based form
    // would be +8 too high for negative disp -- invisible for simple
    // locals since store+load shift together, but wrong for NRVO
    // through a hidden ret ptr.)
    auto rewriteRbpRelative = [&](int32_t disp) {
        if (cfg.function && cfg.function->useRspAddressing) {
            rewriteSlot(physGpr(x64::RSP),
                        static_cast<int32_t>(cfg.function->stackSize) + disp);
        } else {
            rewriteSlot(physGpr(x64::RBP), disp);
        }
    };

    int32_t rbpDisp = 0;
    if (rbpRelativeSlotDisp(cfg, kind, index, rbpDisp)) {
        rewriteRbpRelative(rbpDisp);
        return;
    }

    if (kind == FrameSlotKind::OutgoingArg) {
        // nth overflow argument at a call site (5th+ on Win64).
        // Resolved RSP-relative to the bottom of the frame:
        //   [RSP + SHADOW_SPACE_SIZE + 8*index]
        // RSP is stable across the body -- the function's SUB-RSP
        // allocation reserves SHADOW + 8*maxOutgoingArgs at the
        // lowest addresses, overwritten in place per call. Because
        // this is RSP-relative (not RBP), the K pushed CSRs don't
        // shift it: RSP after the prologue is the fixed reference,
        // independent of K.
        rewriteSlot(physGpr(x64::RSP),
                    x64::SHADOW_SPACE_SIZE + static_cast<int32_t>(index) * 8);
        return;
    }

    // Any other slot kind has no resolution case, and no instruction
    // should reach here with one; throw loudly rather than passing a
    // corrupt offset downstream. (XMM callee-saves are NOT slot-form --
    // they carry concrete offsets on frameBuilder.xmmCsr -- so there is
    // no XmmCsrSave case.)
    throw std::runtime_error(
        std::string("FrameFinalize: slot kind '") +
        frameSlotKindName(kind) +
        "' has no resolution case. "
        "The emission site for this kind must bake concrete "
        "byte offsets until a resolution case is added."
    );
}

bool FrameFinalize::run(CFG& cfg) {
    // Walk reachable blocks. Every slot address (a SlotAddr) is rewritten to
    // its concrete `[base + disp]` register address, by slot kind; a kind with
    // no resolution throws.

    bool modified = false;

    static const bool verifyFrameSlots = kFrameslotVerify.asBool();
    if (verifyFrameSlots) {
        verifyFrameAccesses(cfg);
    }

    for (auto& block : cfg.blocks) {
        if (!block || !block->reachable || !block->irBlock) continue;
        for (auto& instr : block->irBlock->instructions) {
            const std::optional<SlotAddr> slotAddr = slotAddress(instr);
            if (!slotAddr) continue;

            resolveSlotAddress(cfg, instr, *slotAddr);
            modified = true;
        }
    }

    // The frame size patch is not done here: the allocator paths
    // (`RegisterAllocator::finalizeStackSize` and the SSA pipeline)
    // call `FrameLayout::finalize` and own it.

    return modified;
}


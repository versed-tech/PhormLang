#include <transphorm/cfg/transforms/spill_lower.h>

#include <inphorm/x64_regs.h>

#include <transphorm/frame_slot.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>


constexpr int32_t kSlotBytes = 8;      // a scalar slot: any GPR, a scalar XMM

std::unordered_map<int32_t, SpillSlotClass> spillSlotClasses(const CFG& cfg) {
    // UNIFY THE ACCESS CLASS PER SLOT. The stamp records a class per VALUE,
    // but a slot's store and its load are two different instructions stamped
    // from two different vregs (a SPILL's rs1, a RELOAD's rd -- reconstruction
    // renames the reload), and slot COLORING deliberately parks several
    // disjoint values on one slot. So per-access widths can disagree on a
    // single slot, and a 4-byte store answered by an 8-byte load returns the
    // previous occupant's bytes in the upper half (a spilled address comes
    // back corrupt).
    //
    // The width is therefore a property of the SLOT, not of the access. Narrow
    // only when EVERY access to the slot agrees on width and signedness (the
    // common case: one value, one class); otherwise the slot keeps the full 8,
    // where there is nothing above the value to disagree about. An access with
    // no recorded class counts as 8 and so forces the whole slot wide, which
    // is what makes a missed class-carry merely a lost optimization instead of
    // wrong code.
    //
    // A VECTOR slot is the same rule pointed the other way. In a function
    // holding vector values (`vectorBytes`) the
    // full XMM register is a vector, so an XMM access with no recorded width
    // counts as `vectorBytes` -- copy elimination's memory cycle-break spills a
    // PHYSICAL register, whose width no class can give -- and a slot any access
    // of which is wider than 8 moves to the vector area (`VecSpill`,
    // vecSpillSlotBytes a slot), every XMM access to it at the slot's width. A function with no
    // vector value has vectorBytes 0 and no vector slot.
    const uint8_t vecBytes = cfg.function ? cfg.function->vectorBytes : uint8_t(0);
    std::unordered_map<int32_t, SpillSlotClass> slotClass;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::SPILL && in.op != OpRegistry::RELOAD) continue;
            const bool xmm = (in.op == OpRegistry::SPILL) ? in.isRsFP() : in.isRdFP();
            if (in.size > 8 && (!xmm || in.size > vecBytes))
                throw std::runtime_error(
                    "SpillLower: " + std::string(cfg.function ? cfg.function->name.c_str() : "?")
                    + " moves a " + std::to_string(in.size) + "-byte "
                    + (xmm ? "XMM" : "GPR") + " value through a spill slot, but holds"
                    " vectors of at most " + std::to_string(vecBytes) + " bytes: ["
                    + renderInstr(in) + "]");
            const uint8_t vw = (xmm && vecBytes && (in.size == 0 || in.size > 8))
                ? (in.size == 0 ? vecBytes : in.size) : uint8_t(0);
            const uint8_t w = (in.size == 0 || in.size > 8) ? uint8_t(8) : in.size;
            const bool sg = (w < 8) && in.hasFlag(FLAG_SIGNED);
            auto [it, fresh] = slotClass.try_emplace(in.spillSlot(), SpillSlotClass{w, sg, true, vw});
            if (!fresh && (it->second.bytes != w || it->second.isSigned != sg))
                it->second.uniform = false;
            if (vw > it->second.vec) it->second.vec = vw;
        }
    }
    return slotClass;
}

// SpillLower produces SLOT-FORM mov/movsd loads and stores rather than
// resolving abstract spill-slot IDs to concrete `[RBP - off]` byte
// offsets itself. The slot stays abstract, a `FrameSlotId(Spill,
// slot_index)` in the instruction's OpndSlot operand; FrameFinalize (last
// CFG pass) resolves it, using `function->frameBuilder.localsEndBytes` as
// the anchor. The split keeps spill-area-layout knowledge in FrameFinalize
// with every other stack access. `slotBaseOffset_` is not used by the
// lowering itself; the SSA pipeline passes it in as the locals-end value,
// which we mirror to the function's frameBuilder so FrameFinalize can
// read it back.
bool SpillLower::run(CFG& cfg, AnalysisManager& am) {
    am.getResult<ReachabilityAnalysis>(cfg);
    numLowered_ = 0;
    slotsBytesUsed_ = 0;

    int32_t maxSlot = -1;

    // Publish the locals-end offset on the function so FrameFinalize can
    // resolve Spill slots. The constructor takes the value as a negative
    // offset (e.g. -24 for a 24-byte locals area); the builder stores the
    // absolute byte count.
    if (cfg.function) {
        cfg.function->frameBuilder.localsEndBytes =
            (slotBaseOffset_ <= 0)
                ? static_cast<uint32_t>(-slotBaseOffset_)
                : 0;
    }

    // The access class per slot (spillSlotClasses, above).
    std::unordered_map<int32_t, SpillSlotClass> slotClass = spillSlotClasses(cfg);
    // Vector slots are numbered compactly in their own area.
    std::vector<int32_t> vecSlots;
    for (const auto& [slot, sc] : slotClass)
        if (sc.vec) vecSlots.push_back(slot);
    std::sort(vecSlots.begin(), vecSlots.end());
    std::unordered_map<int32_t, uint32_t> vecSlotIndex;
    for (int32_t s : vecSlots)
        vecSlotIndex.emplace(s, static_cast<uint32_t>(vecSlotIndex.size()));

    // A deferred spilled-param home (fn->spilledParamSlots) is the one write to a
    // slot that is not a SPILL here: cc_lowering emits it later from the map. When
    // colouring parked that slot on a vector one, the param's RELOADs move to the
    // vector area below, so the home must move with them -- left as a scalar Spill
    // slot it is stored where nothing reads, and every RELOAD reads bytes no one
    // wrote (SysV only in practice: Win64 keeps XMM6-15 across a call, so there it
    // is rare for anything to spill a vector around one). The store is an 8-byte
    // GPR move, the width every GPR access to a vector slot gets.
    if (cfg.function) {
        for (auto& [v, fs] : cfg.function->spilledParamSlots) {
            if (frameSlotKind(fs) != FrameSlotKind::Spill) continue;
            auto it = vecSlotIndex.find(static_cast<int32_t>(frameSlotIndex(fs)));
            if (it == vecSlotIndex.end()) continue;
            fs = makeFrameSlot(FrameSlotKind::VecSpill, it->second);
        }
    }

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        for (auto& instr : instrs) {
            if (instr.op != OpRegistry::SPILL && instr.op != OpRegistry::RELOAD) continue;
            const int32_t slot = instr.spillSlot();  // abstract slot ID
            const auto& sc = slotClass[slot];

            if (sc.vec) {
                // MOVDQU / VMOVDQU at the slot's vector width. A GPR access to a
                // slot coloured onto a vector one (disjoint lifetimes) is a plain
                // 8-byte move at its address: store and load agree, so the
                // register comes back whole.
                const FrameSlotId vsId = makeFrameSlot(FrameSlotKind::VecSpill,
                                                       vecSlotIndex.at(slot));
                // A mask (KMOVQ) coloured onto a vector slot moves its 8 bytes, as a GPR does.
                if (instr.op == OpRegistry::SPILL) {
                    const VReg src = instr.rs1;
                    instr = src.cls == RegCls::Mask ? Instr::kmovq_mr_slot(vsId, src)
                          : instr.isRsFP()          ? Instr::vec_mr_slot(vsId, src, sc.vec)
                                                    : Instr::mov_mr_slot(vsId, src, 8);
                } else {
                    const VReg dst = instr.rd;
                    instr = dst.cls == RegCls::Mask ? Instr::kmovq_rm_slot(dst, vsId)
                          : instr.isRdFP()          ? Instr::vec_rm_slot(dst, vsId, sc.vec)
                                                    : Instr::load_rm_slot(dst, vsId, 8, false);
                }
                ++numLowered_;
                continue;
            }

            if (slot > maxSlot) maxSlot = slot;
            const FrameSlotId fsId = makeFrameSlot(FrameSlotKind::Spill,
                                                    static_cast<uint32_t>(slot));

            // The unified per-slot class computed above: every access to this
            // slot gets the same width, so a store and its load can never
            // disagree. A narrow SIGNED value lives sign-extended through the
            // whole register (that is how a local int's home slot is reloaded
            // too), so the reload must extend the same way or -128 comes back
            // as 4294967168.
            const uint8_t w = sc.uniform ? sc.bytes : uint8_t(8);
            const bool signedReload = sc.uniform && sc.isSigned;
            if (instr.op == OpRegistry::SPILL) {
                // SPILL rs1, slot=N → slot-form MOV_MR / MOVSD_MR ; the FP-ness
                // flag set by the spiller for XMM-class values picks the MOVSD
                // form (a bare physreg index can't tell RAX from XMM0).
                // A mask value (its operand's file) spills with KMOVQ, all 64 bits.
                const VReg src = instr.rs1;
                instr = src.cls == RegCls::Mask ? Instr::kmovq_mr_slot(fsId, src)
                      : instr.isRsFP()          ? Instr::movsd_mr_slot(fsId, src)
                                                : Instr::mov_mr_slot(fsId, src, w);
            } else {
                // RELOAD rd, slot=N → slot-form MOV_RM / MOVSD_RM (KMOVQ for a mask).
                const VReg dst = instr.rd;
                instr = dst.cls == RegCls::Mask ? Instr::kmovq_rm_slot(dst, fsId)
                      : instr.isRdFP()          ? Instr::movsd_rm_slot(dst, fsId)
                                                : Instr::load_rm_slot(dst, fsId, w, signedReload);
            }
            ++numLowered_;
        }
    }

    const int32_t scalarBytes = (maxSlot < 0) ? 0 : (maxSlot + 1) * kSlotBytes;
    slotsBytesUsed_ = scalarBytes + static_cast<int32_t>(vecSlots.size()) *
                      vecSpillSlotBytes(cfg.function ? cfg.function->vectorBytes : uint8_t(0));
    if (cfg.function)
        cfg.function->frameBuilder.spillAreaBytes = static_cast<uint32_t>(scalarBytes);

    CFG_DEBUG_PRINT("SpillLower",
                    "%s: lowered %u spill/reload to slot-form, slots_bytes=%d vec_slots=%zu vectorBytes=%u\n",
                    cfg.function->name.c_str(),
                    numLowered_, slotsBytesUsed_, vecSlots.size(),
                    unsigned(cfg.function ? cfg.function->vectorBytes : 0));

    return numLowered_ > 0;
}


#include <transphorm/cfg/transforms/align_locals.h>

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/frame_slot.h>
#include <transphorm/ir_core.h>        // Function::slotLayout
#include <transphorm/ir_instruction.h>
#include <transphorm/line_align.h>
#include <transphorm/mem_operand.h>    // slotAddress / setMemOperand
#include <transphorm/op_registry.h>    // isCallOp
#include <transphorm/type_info.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>  // CFG_DEBUG_PRINT
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgAfterPrologueSaves
#include <transphorm/cfg/vreg_minter.h>

#include <cstdint>
#include <iterator>
#include <map>
#include <optional>

Flag kAlignLocals{"align-locals", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                  "start a local array worth a vector loop on a cache line; =0 leaves it where the 16-byte frame puts it"};

// A local to move: its frame offset (negative, a multiple of 64) and size.
struct LineLocal {
    int32_t offset;
    int64_t size;
    bool wide = false;     // accessed 32 bytes at a time or more
    bool address = false;  // its address goes into a register
};

using LineLocals = std::map<int32_t, LineLocal>;   // by offset

// The local holding frame byte `byte`, or locals.end().
static LineLocals::iterator localHolding(LineLocals& locals, int64_t byte) {
    auto it = locals.upper_bound(static_cast<int32_t>(byte));
    if (it == locals.begin()) return locals.end();
    --it;
    return byte < it->second.offset + it->second.size ? it : locals.end();
}

// The local a slot address names, or null: by its slot, not the byte it reaches, so the address
// one past an array's end moves with the array.
static LineLocal* localAt(LineLocals& locals, const SlotAddr& at) {
    if (frameSlotKind(at.slot) != FrameSlotKind::Local) return nullptr;
    const auto it = localHolding(locals, -static_cast<int64_t>(frameSlotIndex(at.slot)));
    return it == locals.end() ? nullptr : &it->second;
}

// Drops the locals something other than an instruction's address names by frame offset: a
// suspended actor's frame destructor, and #asm text.
static void keepLocalsNamedByOffset(const CFG& cfg, LineLocals& locals) {
    auto keep = [&](int64_t byte) {
        const auto it = localHolding(locals, byte);
        if (it != locals.end()) locals.erase(it);
    };
    const Function& fn = *cfg.function;
    for (const auto& point : fn.suspendPoints)
        for (const auto& slot : point.liveSlots) keep(slot.stackOffset);
    for (const auto& block : cfg.blocks) {
        if (!block || !block->irBlock) continue;
        for (const Instruction& in : block->irBlock->instructions)
            if (const AsmBlockPayload* text = fn.asmPayloadOf(in))
                for (const auto& line : text->instructions)
                    if (line.hasFlag(FLAG_FRAME_SLOT)) keep(line.disp);
    }
}

size_t alignLocals(CFG& cfg) {
    static const bool on = kAlignLocals.asBool();
    Function* fn = cfg.function;
    if (!on || !fn || !cfg.entry || fn->slotLayout.empty()) return 0;

    LineLocals locals;
    for (const auto& [offset, type] : fn->slotLayout)
        if (startsOnCacheLine(type) && offset % static_cast<int32_t>(kCacheLineBytes) == 0)
            locals[offset] = {offset, static_cast<int64_t>(type->size)};
    keepLocalsNamedByOffset(cfg, locals);
    if (locals.empty()) return 0;

    bool vectors = false, calls = false;
    for (auto& block : cfg.blocks) {
        if (!block || !block->irBlock) continue;
        for (const Instruction& in : block->irBlock->instructions) {
            if (isCallOp(in.op)) calls = true;
            if (!hasMemOperand(in.op)) continue;
            const bool wide = in.op != Op::LEA_R && in.operandBytes() >= 32;
            if (wide) vectors = true;
            const std::optional<SlotAddr> at = slotAddress(in);
            if (!at) continue;
            if (LineLocal* l = localAt(locals, *at)) {
                if (wide) l->wide = true;
                if (in.op == Op::LEA_R) l->address = true;
            }
        }
    }
    for (auto it = locals.begin(); it != locals.end();) {
        const LineLocal& l = it->second;
        if (l.wide || (l.address && (vectors || calls))) ++it;
        else it = locals.erase(it);
    }
    if (locals.empty()) return 0;

    VRegMinter mint(cfg);
    const int32_t anchor = locals.begin()->first;
    const VReg raw = mint.mint(8, false);
    const VReg base = mint.mint(8, false);
    for (auto& block : cfg.blocks) {
        if (!block || !block->irBlock) continue;
        for (Instruction& in : block->irBlock->instructions) {
            const std::optional<SlotAddr> at = slotAddress(in);
            if (!at || !localAt(locals, *at)) continue;
            const int32_t byte = -static_cast<int32_t>(frameSlotIndex(at->slot)) + at->offset;
            setMemOperand(in, RegAddr{base, NO_REG, 0, byte - anchor, 0});
        }
    }
    fn->alignedLocalsReach = -anchor + kLineSlack;
    BasicBlock& entry = *cfg.entry->irBlock;
    const Instruction round[] = {
        Instr::lea_r_slot(raw, makeFrameSlot(FrameSlotKind::Local, static_cast<uint32_t>(-anchor))),
        Instr::and_ri(base, raw, -static_cast<int64_t>(kCacheLineBytes)),
    };
    entry.instructions.insert(entry.instructions.begin() + static_cast<long>(cfgAfterPrologueSaves(entry)),
                              std::begin(round), std::end(round));
    CFG_DEBUG_PRINT("AlignLocals", "%s: %zu local(s) moved onto cache lines, off v%u\n", fn->name.c_str(),
                    locals.size(), base.num());
    return locals.size();
}

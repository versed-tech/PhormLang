#include <transphorm/cfg/transforms/loop_invariance.h>

#include <inphorm/ir_ops.h>             // defThroughCopies: the copy and extend ops
#include <inphorm/x64_regs.h>           // defInstrOf: x64::isVirtualReg

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>   // CFG_PASS_TIME
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>         // Function::name (DefInstrIndex::check's diagnostic)
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>     // renderInstr (the same diagnostic)
#include <transphorm/phorm_flags.h>     // kConstLowLift

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// Loop invariance -- see loop_invariance.h for the contract.
// ============================================================================

DefBlockMap buildDefBlockMap(CFG& cfg) {
    CFG_PASS_TIME("Build::DefBlockMap");
    DefBlockMap defBlk;
    if (cfg.function) defBlk.reserve(cfg.function->vregWatermark());
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defBlk.set(d, blk.get());
        }
    }
    return defBlk;
}

DefInstrMap buildDefInstrMap(CFG& cfg) {
    CFG_PASS_TIME("Build::DefInstrMap");
    DefInstrMap defIns;
    if (cfg.function) defIns.reserve(cfg.function->vregWatermark());
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defIns.set(d, &in);
        }
    }
    return defIns;
}

DefInstrIndex::DefInstrIndex(CFG& cfg) {
    for (auto& blk : cfg.blocks) refresh(blk.get());
}

void DefInstrIndex::refresh(CFGBlock* b) {
    std::vector<VReg>& mine = definedIn[b];
    for (VReg v : mine) {
        auto it = defsOf.find(v);
        if (it == defsOf.end()) continue;
        auto& ds = it->second;
        std::erase_if(ds, [&](const auto& p) { return p.first == b->id; });
        if (ds.empty()) { defsOf.erase(it); map.erase(v); }
        else map.set(v, ds.back().second);
    }
    mine.clear();
    if (!b->reachable || !b->irBlock) return;
    for (const Instruction& in : b->irBlock->instructions) {
        const VReg d = InstrAccess::getDef(in);
        if (d == NO_REG) continue;
        auto& ds = defsOf[d];
        auto at = std::lower_bound(ds.begin(), ds.end(), b->id,
                                   [](const auto& p, size_t id) { return p.first < id; });
        if (at != ds.end() && at->first == b->id) {
            at->second = &in;   // a later def in the block wins, as the walk's last write does
        } else {
            ds.insert(at, {b->id, &in});
            mine.push_back(d);
        }
        map.set(d, ds.back().second);
    }
}

void DefInstrIndex::check(CFG& cfg, const char* who) const {
    const DefInstrMap fresh = buildDefInstrMap(cfg);
    if (fresh == map) return;
    const std::string where = std::string(who) + " in " + (cfg.function ? cfg.function->name.c_str() : "?");
    // The block holding the instruction at `in`, and its position there.
    auto place = [&](const Instruction* in) {
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock) continue;
            const auto& ins = blk->irBlock->instructions;
            if (!ins.empty() && in >= ins.data() && in < ins.data() + ins.size())
                return blockId(blk.get()) + "[" + std::to_string(in - ins.data()) + "]";
        }
        return std::string("no block's instruction");
    };
    for (const Instruction* in : fresh.entries) {
        if (!in) continue;
        const VReg v = InstrAccess::getDef(*in);
        auto it = map.find(v);
        if (it == map.end())
            throw std::logic_error(where + ": the def index has no def of v" + std::to_string(v.num()) +
                                   ", defined at " + place(in) + ": " + renderInstr(*in));
        if (it->second != in)
            throw std::logic_error(where + ": the def index is stale for v" + std::to_string(v.num()) +
                                   ", defined at " + place(in) + " (" + renderInstr(*in) +
                                   ") where the index points at " + place(it->second));
    }
    throw std::logic_error(where + ": the def index holds a def that no longer exists");
}

const Instruction* defInstrOf(const DefInstrMap& defIns, VReg r) {
    // A physical register is no SSA value: its entry is whichever of its defs the scan saw
    // last, so `mov v, rax` after an `#asm` block read as a `mov rax, 1` another block made.
    if (!x64::isVirtualReg(r)) return nullptr;
    auto it = defIns.find(r);
    return it == defIns.end() ? nullptr : it->second;
}

bool constantBits(VReg v, const DefInstrMap& defIns, bool wide, int64_t& bits) {
    const Instruction* d = defInstrOf(defIns, v);
    for (int hops = 0; d && hops < 8 &&
                       (isFpRegMove(d->op) || d->op == Op::COPY || (d->op == Op::MOV_RR && d->size == 8)); ++hops)
        d = defInstrOf(defIns, d->rs1);
    if (d && InstrAccess::isUnboundFpZero(*d)) {
        bits = 0;
        return true;
    }
    if (d && (d->op == Op::VMOVSD_RC || d->op == Op::VMOVSS_RC)) {   // a pool load: the bits in imm
        if ((d->op == Op::VMOVSD_RC) != wide) return false;
        bits = wide ? d->imm : static_cast<int64_t>(static_cast<uint32_t>(d->imm));
        return true;
    }
    // A narrow reader of an 8-byte lift reads its low 32 bits, exactly as it would a 4-byte one's:
    // the vectorizer lifts a float constant with `movq` too, and refused, its splat stayed a
    // `mov ; vmovq ; vbroadcastss` chain the spiller rebuilt on a vector loop's back edge.
    static const bool lowLift = kConstLowLift.asBool();
    bool low32 = false;
    if (const uint8_t lift = d ? gprToXmmLiftBytes(d->op) : 0) {
        if (wide ? lift != 8 : lift == 8 && !lowLift) return false;
        low32 = !wide && lift == 8;
        d = defInstrOf(defIns, d->rs1);
    }
    if (!d || d->op != Op::MOV_RI || (d->size != 8 && d->size != 4)) return false;
    bits = d->size == 4 || low32 ? static_cast<int64_t>(static_cast<uint32_t>(d->imm)) : d->imm;
    return true;
}

VReg ssaCopyOrigin(const Function& fn, VReg v, const DefInstrMap& defIns) {
    return v == NO_REG ? NO_REG : InstrAccess::traceSsaCopyOrigin(fn, v, [&](VReg r) {
        return defInstrOf(defIns, r);
    });
}

const Instruction* defThroughCopies(VReg v, const DefInstrMap& defIns, bool throughZext) {
    for (int hops = 0; hops < 8; ++hops) {
        const Instruction* d = defInstrOf(defIns, v);
        if (!d) return nullptr;
        if (d->op == Op::MOV_RR || d->op == Op::COPY ||
            (throughZext && d->op == Op::MOVX_RR && !(d->flags & FLAG_SIGNED))) {
            v = d->rs1;
            continue;
        }
        return d;
    }
    return nullptr;
}

bool blockInLoop(const CFGBlock* b, const LoopInfo* L) {
    for (const LoopInfo* x = b ? b->loop : nullptr; x; x = x->parent)
        if (x == L) return true;
    return false;
}

bool vregInvariantInLoop(VReg v, const LoopInfo* L, const DefBlockMap& defBlk) {
    if (v == NO_REG) return true;
    auto it = defBlk.find(v);
    return it == defBlk.end() || !blockInLoop(it->second, L);
}

bool instrInvariantInLoop(const Instruction& in, const LoopInfo* L,
                          const DefBlockMap& defBlk, const Function& fn) {
    if (InstrAccess::flagUses(in, fn) != 0) return false;
    VRegList uses;
    InstrAccess::getUses(const_cast<Instruction&>(in), uses);
    for (VReg u : uses)
        if (!vregInvariantInLoop(u, L, defBlk)) return false;
    return true;
}

CFGBlock* loopEntryPred(const LoopInfo* L) {
    if (!L || !L->header) return nullptr;
    CFGBlock* ph = nullptr;
    for (CFGBlock* pred : L->header->predecessors) {
        if (blockInLoop(pred, L)) continue;   // a back edge
        if (ph) return nullptr;               // two entries
        ph = pred;
    }
    return ph;
}

CFGBlock* loopDedicatedPreheader(const LoopInfo* L) {
    CFGBlock* ph = loopEntryPred(L);
    return (ph && ph->successors.size() == 1) ? ph : nullptr;
}

const char* singleLatchAndPreheader(const LoopInfo* L, CFGBlock*& latch, CFGBlock*& pre) {
    if (L->backEdgeSources.size() != 1) return "not one latch";
    CFGBlock* H = L->header;
    CFGBlock* Lt = L->backEdgeSources[0];
    if (!Lt || !Lt->irBlock || Lt == H) return "the latch is the header";
    if (H->predecessors.size() != 2) return "the header has more than a preheader and the latch";
    CFGBlock* P = H->predecessors[0] == Lt ? H->predecessors[1] : H->predecessors[0];
    if (!P || !P->irBlock || L->contains(P)) return "no preheader outside the loop";
    latch = Lt;
    pre = P;
    return nullptr;
}

bool innermostSingleLatchSelected(const LoopInfo* L,
                                  const FlatSet<const BasicBlock*>* onlyHeaders,
                                  const FlatSet<const BasicBlock*>* skipHeaders) {
    if (!L->children.empty() || L->backEdgeSources.size() != 1) return false;
    const BasicBlock* hb = L->header ? L->header->irBlock : nullptr;
    if (onlyHeaders && !onlyHeaders->count(hb)) return false;
    if (skipHeaders && skipHeaders->count(hb)) return false;
    return true;
}

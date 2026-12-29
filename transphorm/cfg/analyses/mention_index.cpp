#include <transphorm/cfg/analyses/mention_index.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/op_registry.h>   // OpRegistry::PHI, renderInstr

#include <algorithm>
#include <stdexcept>
#include <string>

MentionIndex::MentionIndex(CFG& cfg) {
    for (auto& b : cfg.blocks) noteBlock(b.get());
}

void MentionIndex::add(CFGBlock* b, VReg v) {
    if (v == NO_REG) return;
    CFGBlock* const* last = blocks.last(v);
    if (!last || *last != b) blocks.push(v, b);
}

void MentionIndex::note(CFGBlock* b, const Instruction& in) {
    add(b, in.rd); add(b, in.rs1); add(b, in.rs2); add(b, in.rs3); add(b, in.mask);
    add(b, in.callResult()); add(b, in.retValue());
    for (VReg a : in.callArgs) add(b, a);
}

void MentionIndex::noteBlock(CFGBlock* b) {
    if (!b->irBlock) return;
    for (const Instruction& in : b->irBlock->instructions) note(b, in);
}

void MentionIndex::alias(VReg fresh, VReg orig) {
    if (fresh == NO_REG || orig == NO_REG || fresh == orig) return;
    for (CFGBlock* b : blocks.of(orig)) blocks.push(fresh, b);
}

MentionIndex::BlockList MentionIndex::blocksOf(VReg v) const {
    BlockList out;
    for (CFGBlock* b : blocks.of(v)) out.push_back(b);
    std::sort(out.begin(), out.end(), [](const CFGBlock* a, const CFGBlock* b) { return a->id < b->id; });
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<CFGBlock*> MentionIndex::blocksNaming(std::span<const VReg> vregs) const {
    std::vector<CFGBlock*> out;
    FlatSet<CFGBlock*> seen;
    for (VReg v : vregs)
        for (CFGBlock* b : blocks.of(v))
            if (seen.insert(b).second) out.push_back(b);
    return out;
}

// f(def) for each of v's definitions, in the order `defs` promises.
template <typename F>
static void forEachDef(const MentionIndex& mentions, VReg v, F&& f) {
    if (v == NO_REG) return;
    for (CFGBlock* b : mentions.blocksOf(v)) {
        if (!b->reachable || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (InstrAccess::getDef(in) == v) f(MentionIndex::Def{&in, b});
    }
}

std::vector<MentionIndex::Def> MentionIndex::defs(VReg v) const {
    std::vector<Def> found;
    forEachDef(*this, v, [&](const Def& d) { found.push_back(d); });
    return found;
}

MentionIndex::Def MentionIndex::lastDef(VReg v) const {
    Def last;
    forEachDef(*this, v, [&](const Def& d) { last = d; });
    return last;
}

void MentionIndex::checkCovers(CFG& cfg, const char* who) const {
    CFG_PASS_TIME("Verify::MentionCovers");
    VRegList names;
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            names.clear();
            InstrAccess::getAllUses(in, names);
            names.push_back(InstrAccess::getDef(in));
            if (in.op == OpRegistry::PHI) names.insert(names.end(), in.callArgs.begin(), in.callArgs.end());
            for (VReg v : names) {
                if (v == NO_REG) continue;
                bool indexed = false;
                for (const CFGBlock* m : blocks.of(v)) indexed = indexed || m == b;
                if (!indexed)
                    throw std::logic_error(std::string(who) + ": MentionIndex misses v" +
                                           std::to_string(v.num()) + " in " + blockId(b) + " (" +
                                           renderInstr(in) + ")");
            }
        }
    }
}

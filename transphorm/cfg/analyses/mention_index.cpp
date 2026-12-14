#include <transphorm/cfg/analyses/mention_index.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/op_registry.h>   // OpRegistry::PHI, renderInstr

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>

MentionIndex::MentionIndex(CFG& cfg) {
    for (auto& b : cfg.blocks) noteBlock(b.get());
}

void MentionIndex::add(CFGBlock* b, VReg v) {
    if (v == NO_REG) return;
    auto& list = blocks[v];
    if (list.empty() || list.back() != b) list.push_back(b);
}

void MentionIndex::note(CFGBlock* b, const Instruction& in) {
    add(b, in.rd); add(b, in.rs1); add(b, in.rs2); add(b, in.rs3); add(b, in.mask);
    add(b, in.callResult); add(b, in.retValue);
    for (VReg a : in.callArgs) add(b, a);
}

void MentionIndex::noteBlock(CFGBlock* b) {
    if (!b->irBlock) return;
    for (const Instruction& in : b->irBlock->instructions) note(b, in);
}

void MentionIndex::alias(VReg fresh, VReg orig) {
    if (fresh == NO_REG || orig == NO_REG || fresh == orig) return;
    auto it = blocks.find(orig);
    if (it == blocks.end()) return;
    const std::vector<CFGBlock*> from = it->second;   // `blocks[fresh]` may rehash
    auto& to = blocks[fresh];
    to.insert(to.end(), from.begin(), from.end());
}

std::vector<CFGBlock*> MentionIndex::blocksOf(VReg v) const {
    std::vector<CFGBlock*> out;
    auto it = blocks.find(v);
    if (it == blocks.end()) return out;
    out = it->second;
    std::sort(out.begin(), out.end(), [](const CFGBlock* a, const CFGBlock* b) { return a->id < b->id; });
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<CFGBlock*> MentionIndex::blocksNaming(std::span<const VReg> vregs) const {
    std::vector<CFGBlock*> out;
    std::unordered_set<CFGBlock*> seen;
    for (VReg v : vregs) {
        auto it = blocks.find(v);
        if (it == blocks.end()) continue;
        for (CFGBlock* b : it->second)
            if (seen.insert(b).second) out.push_back(b);
    }
    return out;
}

std::vector<MentionIndex::Def> MentionIndex::defs(VReg v) const {
    std::vector<Def> found;
    if (v == NO_REG) return found;
    for (CFGBlock* b : blocksOf(v)) {
        if (!b->reachable || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (InstrAccess::getDef(in) == v) found.push_back({&in, b});
    }
    return found;
}

MentionIndex::Def MentionIndex::lastDef(VReg v) const {
    const std::vector<Def> all = defs(v);
    return all.empty() ? Def{} : all.back();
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
                auto it = blocks.find(v);
                if (it == blocks.end() ||
                    std::find(it->second.begin(), it->second.end(), b) == it->second.end())
                    throw std::logic_error(std::string(who) + ": MentionIndex misses v" +
                                           std::to_string(v.num()) + " in " + blockId(b) + " (" +
                                           renderInstr(in) + ")");
            }
        }
    }
}

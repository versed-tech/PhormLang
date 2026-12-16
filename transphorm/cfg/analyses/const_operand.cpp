#include <transphorm/cfg/analyses/const_operand.h>

#include <transphorm/cfg_pass_timer.h>   // CFG_PASS_TIME

#include <transphorm/cfg/analyses/dominance.h>   // the dom-tree interval test

#include <unordered_set>

void ConstOperandResolver::build(const CFG& cfg) {
    CFG_PASS_TIME("Build::ConstOperandResolver");
    fnDef.clear();
    std::unordered_set<VReg> multi;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& in = instrs[i];
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            if (multi.count(d)) continue;
            if (!fnDef.emplace(d, DefSite{&in, blk.get(), i}).second) {
                multi.insert(d);
                fnDef.erase(d);
            }
        }
    }
}

// The dom tree's interval containment, which DominanceAnalysis built beside the idom
// chain, in O(1): walking the chain costs the depth of b per question, and a function that
// is one long run of blocks is one long chain. The two differ only where b has no idom --
// the entry, and a reachable block the interval numbering gives the vacuous "dominated
// by everything" sentinel -- and there the chain's answer, b alone, is kept.
bool ConstOperandResolver::dominates(const CFGBlock* a, const CFGBlock* b) {
    if (!a || !b) return false;
    if (a == b) return true;
    if (!b->idom) return false;
    return DominanceAnalysis::dominates(a, b);
}

bool ConstOperandResolver::resolve(const CFGBlock& block, size_t instrIdx, VReg src,
                                  int64_t& outVal, int hops) const {
    VReg v = src;
    size_t upto = instrIdx;
    for (int guard = 0; guard < 64; ++guard) {
        if (v == NO_REG || v.num() < x64::kFirstVirtualReg) return false;
        if (!block.irBlock) return false;
        bool advanced = false;
        for (int i = static_cast<int>(upto) - 1; i >= 0; --i) {
            const Instruction& prev = block.irBlock->instructions[i];
            if (InstrAccess::getDef(prev) != v) continue;
            if (prev.op == Op::MOV_RI) { outVal = prev.imm; return true; }
            const VReg s = InstrAccess::copySource(prev);
            if (s == NO_REG) return false;      // defined, and not by a constant
            v = s;
            upto = static_cast<size_t>(i);
            advanced = true;
            break;
        }
        if (advanced) continue;
        // Nothing above it HERE. Cross blocks, but only to a DOMINATING single def --
        // which is what earns the same guarantee the in-block scan gets for free. A
        // whole-function "exactly one def" test without the dominance clause is NOT
        // enough: it holds of a value defined in a loop BODY and used in the loop
        // HEADER, where the value is not that constant on the first iteration.
        //
        // Needed because the constant genuinely lives one block up: an inlined callee
        // whose guards have been folded leaves `mov vN, 256` in a PREDECESSOR and the
        // divide in the merge block (deque's `at`, whose `/ B` and `% B` otherwise stay
        // a real UDIV and UMOD per element).
        auto it = fnDef.find(v);
        if (it == fnDef.end()) return false;             // absent = multi-def or no def
        // A unique def in THIS block lies after the use: the scan above saw every
        // instruction before it. It reaches the use only around a loop, not on its first
        // execution -- the loop-body/header hole the dominance clause closes, inside one
        // block, where dominates() is vacuously true.
        if (it->second.block == &block) return false;
        if (!dominates(it->second.block, &block)) return false;
        const Instruction* d = it->second.instr;
        if (d->op == Op::MOV_RI) { outVal = d->imm; return true; }
        const VReg s = InstrAccess::copySource(*d);
        if (s == NO_REG) return false;
        // Keep walking in the def's own block, from the COPY, as the in-block arm does
        // (`upto = i`): the copy read its source there. From the block's end, `m = k;
        // k = 0;` answered m = 0. `hops` bounds the walk: the in-block loop's own guard
        // resets on each hop, and a pre-SSA copy CYCLE (`v = w` in one block, `w = v` in
        // another) would otherwise recurse forever.
        if (hops >= 8) return false;
        if (!it->second.block->irBlock) return false;
        return resolve(*it->second.block,
                       it->second.index,
                       s, outVal, hops + 1);
    }
    return false;
}

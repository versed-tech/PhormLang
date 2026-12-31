#include <transphorm/cfg/transforms/live_range_split.h>

#include <platphorm/flat_map.h>

#include <transphorm/ir_access.h>                // InstrAccess::isXmmVirtual
#include <transphorm/op_registry.h>

#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                    // cfgAfterPhis / phi snapshot / insertPosBeforeTerminators
#include <transphorm/cfg/vreg_minter.h>              // the one way to mint a fresh vreg

#include <cassert>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


VReg splitAtUse(CFG& cfg, CFGBlock* blk, size_t& idx,
                VReg vreg, UseSlot slot) {
    assert(blk && blk->irBlock && "splitAtUse: null block");
    assert(idx < blk->irBlock->instructions.size() && "splitAtUse: idx OOB");
    assert(cfg.function && "splitAtUse: null function");
    assert(vreg != NO_REG && "splitAtUse: NO_REG vreg");

    auto& instrs = blk->irBlock->instructions;

    // Sanity: the operand slot at idx must actually be `vreg`. The caller
    // is responsible for picking a real use site; we assert because a
    // mismatch silently produces wrong code (insert a COPY whose source
    // isn't live at this point).
    {
        const Instruction& I = instrs[idx];
        VReg operand = NO_REG;
        switch (slot) {
            case UseSlot::Rs1: operand = I.rs1; break;
            case UseSlot::Rs2: operand = I.rs2; break;
            case UseSlot::Rd:  operand = I.rd;  break;
        }
        assert(operand == vreg && "splitAtUse: operand at slot does not match vreg");
        (void)operand;
    }

    // The COPY carries `vreg`'s value verbatim, so the fresh name is a pure rename:
    // `mintLike` inherits the whole class (GPR/XMM + natural width), the way an LLVM
    // rename keeps the register class. Without the width half a split value spills as
    // a full qword even though the value is narrower. The minter also seeds above the
    // physreg boundary and publishes the high-water mark (see vreg_minter.h).
    VRegMinter minter(cfg);
    const VReg fresh = minter.mintLike(vreg);

    // Build the COPY; its registers' file picks movsd-vs-mov downstream.
    Instruction cp = Instr::copy(fresh, vreg);

    // Insert just before idx. `instrs.insert` invalidates references but
    // we re-resolve via index — the instruction we wanted to rewrite is
    // now at idx+1. Update the caller's `idx` so they can keep operating
    // on the same logical instruction.
    instrs.insert(instrs.begin() + static_cast<ptrdiff_t>(idx), cp);
    ++idx;

    // Rewrite the original instruction's operand to use the fresh vreg.
    Instruction& I = instrs[idx];
    switch (slot) {
        case UseSlot::Rs1: I.rs1 = fresh; break;
        case UseSlot::Rs2: I.rs2 = fresh; break;
        case UseSlot::Rd:  I.rd  = fresh; break;
    }

    CFG_DEBUG_PRINT("LiveRangeSplit",
        "  split: v%d -> COPY v%d, v%d at block %s idx %zu slot %s\n",
        static_cast<int>(vreg.num()), static_cast<int>(fresh.num()), static_cast<int>(vreg.num()),
        blockId(blk).c_str(), idx,
        slot == UseSlot::Rs1 ? "rs1" : slot == UseSlot::Rs2 ? "rs2" : "rd");

    return fresh;
}

static bool edgeUsable(const CFG& cfg, const CFGBlock* pred, const CFGBlock* succ,
                       const std::vector<Instruction>& instrs) {
    return pred && succ && pred->irBlock && succ->irBlock && !instrs.empty() && cfg.function;
}

static bool edgeCritical(const CFGBlock* pred, const CFGBlock* succ) {
    return pred->successors.size() > 1 && succ->predecessors.size() > 1;
}

// A non-critical edge: the code goes in pred or succ itself.
static CFGBlock* insertNonCritical(CFGBlock* pred, CFGBlock* succ,
                                   const std::vector<Instruction>& instrs) {
    if (pred->successors.size() == 1) {
        // Unconditional pred: before its terminator group (cfg_edit.h's helper, not the
        // `size() - 1` idiom it names as a hazard; one successor is not what makes it safe).
        auto& p = pred->irBlock->instructions;
        size_t at = insertPosBeforeTerminators(p);
        size_t lo = cfgAfterPhis(*pred->irBlock);
        if (at < lo) at = lo;
        p.insert(p.begin() + static_cast<long>(at), instrs.begin(), instrs.end());
        return pred;
    }
    // Non-critical with a BRANCHING pred => succ has only this predecessor,
    // so succ's head IS the edge. Appending to pred would land the code
    // after its conditional branch -- on the FALL-THROUGH edge -- which is
    // the wrong edge whenever succ is the taken (Jcc) target.
    auto& s = succ->irBlock->instructions;
    size_t at = cfgAfterPhis(*succ->irBlock);
    s.insert(s.begin() + static_cast<long>(at), instrs.begin(), instrs.end());
    return succ;
}

// A critical edge: a block holding `instrs` + `JMP succ`, with pred's branches to succ
// retargeted to it. The edges are not rebuilt here.
static CFGBlock* mintEdgeBlock(CFG& cfg, CFGBlock* pred, CFGBlock* succ,
                               const std::vector<Instruction>& instrs, const char* splitLabel) {
    const NewCfgBlock made = cfgMakeBlock(cfg, splitLabel);
    BasicBlock* newIr = made.ir;
    newIr->instructions.assign(instrs.begin(), instrs.end());
    newIr->instructions.push_back(Instr::jmp(succ->irBlock));

    // Retarget only THIS pred's branches. SWITCH_BR keeps its case targets in
    // switchCases[].target (targetBlock is only the default), so a case edge
    // bypasses the new block unless rerouted too.
    for (auto& in : pred->irBlock->instructions) {
        if (in.targetBlock() == succ->irBlock) in.setTargetBlock(newIr);
        if (in.op == OpRegistry::SWITCH_BR)
            for (auto& sc : in.switchCases())
                if (sc.target == succ->irBlock) sc.target = newIr;
    }
    return made.cfgb;
}

using EdgeSet = std::set<std::pair<CFGBlock*, CFGBlock*>>;

void requireNewEdge(EdgeSet& seen, const EdgeInsertion& e) {
    if (!seen.insert({ e.pred, e.succ }).second)
        throw std::logic_error("insertOnEdges: edge " + blockId(e.pred) + " -> " +
                               blockId(e.succ) + " given twice");
}

// A block on each of `edges`' entries listed in `critical`, reported in `out`; the CFG's
// edges and every phi are right again on return.
void splitCriticalEdges(CFG& cfg, const std::vector<EdgeInsertion>& edges,
                        const std::vector<size_t>& critical, const char* splitLabel,
                        std::vector<EdgeInsertResult>& out) {
    if (critical.empty()) return;

    // Snapshot phi inputs BY PREDECESSOR before any edge edit: after rebuildEdges
    // the positional callArgs<->predecessors parallelism is gone and which value
    // came from which edge is unrecoverable. EVERY block's phis, not only the
    // successors': rebuildEdges re-derives every predecessor list in block order, so
    // a phi elsewhere whose list was in another order is misaligned too (a
    // fixPhiReloadSlots split can leave loop-header phis two blocks away reading the
    // preheader's operand off the back edge).
    FlatMap<CFGBlock*, std::vector<PhiArgsByPred>> capsOf;
    for (auto& blk : cfg.blocks) cfgSnapshotBlockPhis(blk.get(), capsOf[blk.get()]);

    for (size_t i : critical) {
        const EdgeInsertion& e = edges[i];
        out[i] = { mintEdgeBlock(cfg, e.pred, e.succ, e.instrs, splitLabel), true };
    }
    cfg.rebuildEdges();

    // Re-key each successor's phis: the value that used to arrive from `pred` now
    // arrives from the edge's block. Only succ's -- pred's other successors still
    // receive from pred. Every snapshotted phi is rebuilt in its CURRENT
    // predecessor order.
    for (size_t i : critical) {
        const EdgeInsertion& e = edges[i];
        cfgRekeyPhiPred(capsOf[e.succ], e.pred, out[i].at);
        CFG_DEBUG_PRINT("EdgeInsert",
            "  insertOnEdge: %s -> %s SPLIT via %s, %zu instr(s), %zu phi(s) re-keyed\n",
            blockId(e.pred).c_str(), blockId(e.succ).c_str(), blockId(out[i].at).c_str(),
            e.instrs.size(), capsOf[e.succ].size());
    }
    for (auto& [blk, caps] : capsOf) cfgRealignPhis(caps, [](CFGBlock*) { return true; });
}

std::vector<EdgeInsertResult> insertOnEdges(CFG& cfg, const std::vector<EdgeInsertion>& edges,
                                            const char* splitLabel) {
    std::vector<EdgeInsertResult> out(edges.size(), EdgeInsertResult{ nullptr, false });
    // Every edge classified before any is edited.
    std::vector<size_t> critical;
    EdgeSet seen;
    for (size_t i = 0; i < edges.size(); ++i) {
        const EdgeInsertion& e = edges[i];
        if (!edgeUsable(cfg, e.pred, e.succ, e.instrs)) continue;
        requireNewEdge(seen, e);
        if (edgeCritical(e.pred, e.succ)) critical.push_back(i);
    }
    for (size_t i = 0; i < edges.size(); ++i) {
        const EdgeInsertion& e = edges[i];
        if (!edgeUsable(cfg, e.pred, e.succ, e.instrs) || edgeCritical(e.pred, e.succ)) continue;
        out[i].at = insertNonCritical(e.pred, e.succ, e.instrs);
    }
    // After the insertions above, which add only after a block's phis.
    splitCriticalEdges(cfg, edges, critical, splitLabel, out);
    return out;
}

std::vector<CFGBlock*> insertOnSplitEdges(CFG& cfg, const std::vector<EdgeInsertion>& edges,
                                          const char* splitLabel, const char* who) {
    std::vector<size_t> critical;
    EdgeSet seen;
    for (size_t i = 0; i < edges.size(); ++i) {
        const EdgeInsertion& e = edges[i];
        if (!e.pred || !e.succ || !edgeCritical(e.pred, e.succ))
            throw std::runtime_error(std::string(who) + ": the edge " + blockId(e.pred) + " -> " +
                                     blockId(e.succ) + " is not critical");
        requireNewEdge(seen, e);
        critical.push_back(i);
    }
    std::vector<EdgeInsertResult> placed(edges.size(), EdgeInsertResult{ nullptr, false });
    splitCriticalEdges(cfg, edges, critical, splitLabel, placed);
    std::vector<CFGBlock*> blocks;
    for (const EdgeInsertResult& p : placed) blocks.push_back(p.at);
    return blocks;
}

CFGBlock* insertOnEdge(CFG& cfg, CFGBlock* pred, CFGBlock* succ,
                       const std::vector<Instruction>& instrs,
                       const char* splitLabel, bool* splitOut,
                       bool deferRebuild) {
    if (splitOut) *splitOut = false;
    if (!edgeUsable(cfg, pred, succ, instrs)) return nullptr;
    if (!edgeCritical(pred, succ)) return insertNonCritical(pred, succ, instrs);
    if (!deferRebuild) {
        const std::vector<EdgeInsertResult> r =
            insertOnEdges(cfg, { EdgeInsertion{ pred, succ, instrs } }, splitLabel);
        if (splitOut) *splitOut = r[0].split;
        return r[0].at;
    }

    // Deferred: the caller batches and rebuilds once (GCC's commit_edge_insertions),
    // which is legal only with no phis anywhere -- the realign needs the post-rebuild
    // predecessor ORDER, so it cannot be deferred, and a batched caller with phis
    // would leave them keyed to predecessors in the wrong order. The batch
    // has established that with cfgRequirePhiFree. A caller with phis batches through
    // insertOnEdges instead.
    CFGBlock* fresh = mintEdgeBlock(cfg, pred, succ, instrs, splitLabel);
    if (splitOut) *splitOut = true;
    return fresh;
}

void cfgRequirePhiFree(const CFG& cfg, const char* who) {
    for (const auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions)
            if (in.op == OpRegistry::PHI)
                throw std::runtime_error(std::string(who) + ": " + blockId(blk.get()) +
                    " still has a PHI. Deferred edge insertion is only legal after phi "
                    "destruction; use insertOnEdges, which rebuilds and realigns once for "
                    "many edges.");
    }
}


#include <transphorm/cfg/transforms/cfg_edit.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>    // Instruction / SwitchCaseEntry: cfgRetargetEdges
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/cfg_debug.h>      // CFG_DEBUG_PRINT / blockId
#include <transphorm/cfg/transforms/loop_invariance.h>   // buildDefBlockMap / blockInLoop (the ONE def-map builder)

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

NewCfgBlock cfgAdoptBlock(CFG& cfg, std::unique_ptr<BasicBlock> irb) {
    BasicBlock* irp = irb.get();
    cfg.function->blocks.push_back(std::move(irb));
    auto cb = std::make_unique<CFGBlock>(irp, cfg.blocks.size());
    cb->reachable = true;
    CFGBlock* cbp = cb.get();
    cfg.blocks.push_back(std::move(cb));
    return {irp, cbp};
}

// ============================================================================
// Single-value use rewriting and trivial-phi collapse -- see cfg_edit.h.
// ============================================================================

// Through forEachUseSlot, the one list of use slots: a slot the op's shape marks valueless holds
// no register, so it is not rewritten even when its number happens to equal `from` (the hand list
// this was, and the two copies the spill passes kept, rewrote it).
size_t cfgRetargetEdges(BasicBlock& blk, const BasicBlock* from, BasicBlock* to) {
    size_t n = 0;
    for (Instruction& in : blk.instructions) {
        if (!isJumpOp(in.op) && in.op != OpRegistry::SWITCH_BR) continue;
        if (in.targetBlock == from) { in.targetBlock = to; ++n; }
        for (SwitchCaseEntry& sc : in.switchCases)
            if (sc.target == from) { sc.target = to; ++n; }
    }
    return n;
}

BasicBlock* cfgSplitLoopEntry(CFG& cfg, const LoopInfo* L, const char* label, std::vector<PhiFixup>& fixups) {
    CFGBlock* P = loopEntryPred(L);
    if (!P || P->successors.size() == 1) return nullptr;
    BasicBlock* H = L->header->irBlock;
    std::vector<PhiFixup> header;
    recordPhiFixups({L->header}, label, header);
    BasicBlock* E = cfgMakeBlock(cfg, label).ir;
    E->instructions.push_back(Instr::jmp(H));
    if (cfgRetargetEdges(*P->irBlock, H, E) == 0)
        throw std::logic_error(std::string("cfgSplitLoopEntry: ") + blockId(P) + " reaches " + blockId(L->header) +
                               " through no branch");
    for (PhiFixup& f : header) {
        for (auto& [pred, v] : f.edges)
            if (pred == P->irBlock) pred = E;
        fixups.push_back(std::move(f));
    }
    return E;
}

size_t replaceVRegUse(Instruction& in, VReg from, VReg to) {
    size_t n = 0;
    InstrAccess::forEachUseSlot(in, [&](VReg& v) {
        if (v == from) { v = to; ++n; }
    });
    return n;
}

// A block reaches each successor through an explicit JMP / Jcc, so the edge always has its branch.
// One without is a malformed CFG, and code placed "before the last instruction" instead would run
// on the wrong edge -- the copies this replaced did exactly that, silently.
size_t cfgEdgeInsertPoint(const BasicBlock& pred, const BasicBlock* succ) {
    const auto& instrs = pred.instructions;
    for (size_t i = instrs.size(); i-- > 0; ) {
        const Instruction& in = instrs[i];
        if (isJumpOp(in.op) && in.targetBlock == succ) return i;
    }
    throw std::runtime_error(std::string("cfgEdgeInsertPoint: block '") + pred.label.c_str()
        + "' has no branch to its successor '" + (succ ? succ->label.c_str() : "(null)") + "'");
}

VRegSubstitutions collapseTrivialPhis(CFG& cfg, const std::vector<CFGBlock*>& blocks,
                                      MentionIndex& mentions) {
    // Which block (the LCSSA question below) and which instruction (through copies)
    // defines a value, read from the blocks naming it. Under PHORM_VERIFY
    // whole-function maps are the oracle.
    static const bool verify = kVerify.asBool();
    DefBlockMap oracleBlk;
    DefInstrMap oracleIns;
    if (verify) { CFG_PASS_TIME("Verify::CfgEditDefMaps"); oracleBlk = buildDefBlockMap(cfg); oracleIns = buildDefInstrMap(cfg); }
    auto defOf = [&](VReg r) -> MentionIndex::Def {
        const MentionIndex::Def d = mentions.lastDef(r);
        if (verify) {
            auto bi = oracleBlk.find(r);
            if ((bi == oracleBlk.end() ? nullptr : bi->second) != d.block ||
                defInstrOf(oracleIns, r) != d.in)
                throw std::logic_error("collapseTrivialPhis: the indexed def of v" + std::to_string(r.num()) +
                                       " disagrees with a whole-function scan");
        }
        return d;
    };
    // THROUGH COPIES. A folded arm's value is often a copy made IN that arm -- `mov v531,
    // v490` of a value from before the loop -- and naming the copy leaves it running every
    // iteration once the phi is gone (a per-iteration `mov rsi, r8` in the unswitched
    // small_array checked walk). The copy's source dominates the copy, so it dominates every
    // use the phi had: this is copy propagation, which SSA makes sound by construction.
    static const bool throughCopies = kCollapsePhiThroughCopies.asBool();
    auto findDef = [&](VReg r) -> const Instruction* { return defOf(r).in; };
    VRegSubstitutions collapses;   // phi result -> its single value
    for (CFGBlock* b : blocks) {
        // Deliberately NO reachability filter: which blocks are in scope is the
        // caller's decision, and a caller holding its own freshly-computed
        // reachability set (loop_deletion does) would silently disagree with the
        // `reachable` flag left by the last analysis run. A cleared unreachable
        // block has no phis anyway, so scanning one is a no-op.
        if (!b || !b->irBlock) continue;
        for (Instruction& in : b->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            VReg only = NO_REG;
            bool trivial = true;
            for (VReg a : in.callArgs) {
                if (a == NO_REG || a == in.rd) continue;   // ignore undef + self-ref
                if (only == NO_REG) only = a;
                else if (only != a) { trivial = false; break; }
            }
            if (!trivial || only == NO_REG) continue;
            if (throughCopies) {
                // VALUE copies only: the walk must stop before a physical source, which
                // has many defs -- through an #asm block's `mov v, rax` the index's last
                // def of rax is some unrelated later write -- and before a narrowing move.
                const VReg origin = InstrAccess::traceSsaCopyOrigin(*cfg.function, only, findDef);
                // A physical register is not a value to propagate: its contents change.
                if (origin != NO_REG && x64::isVirtualReg(origin)) only = origin;
            }
            // KEEP AN LCSSA EXIT PHI. A one-input phi is not automatically noise:
            // when its value is defined inside a loop that THIS BLOCK IS OUTSIDE
            // OF, the phi is what names that loop's live-out at the boundary, and
            // erasing it lets blocks further out name the in-loop value directly.
            // The next pass to delete or reshape that loop then takes the
            // definition with it and leaves those uses dangling -- measured as
            // `PHI arg v81 from reachable pred for.latch.us has no definition`,
            // which surfaces much later as `RegRewrite: uncolored virtual
            // register ... survived register allocation`. It is the same
            // invariant LLVM keeps by re-running formLCSSA after unswitching
            // (SimpleLoopUnswitch.cpp) rather than a property of this one caller.
            //
            // A value defined in an ENCLOSING loop (or in no loop) is not
            // escaping anything and stays collapsible, which is the shape
            // loop_deletion's exit phis have -- they are fed from outside the
            // loop being deleted.
            CFGBlock* onlyBlk = defOf(only).block;
            if (onlyBlk && onlyBlk->loop && !blockInLoop(b, onlyBlk->loop)) {
                CFG_DEBUG_PRINT("CfgEdit",
                                "keep LCSSA phi v%d in %s (v%d defined in %s, inner loop)\n",
                                (int)in.rd.num(), blockId(b).c_str(), (int)only.num(),
                                blockId(onlyBlk).c_str());
                continue;
            }
            CFG_DEBUG_PRINT("CfgEdit", "collapse phi v%d -> v%d in %s (def %s)\n",
                            (int)in.rd.num(), (int)only.num(), blockId(b).c_str(),
                            onlyBlk ? blockId(onlyBlk).c_str() : "<none>");
            collapses.push_back({in.rd, only});
        }
    }
    if (collapses.empty()) return collapses;

    // Only a block naming the phi result can hold a use of it, and the index says
    // which; each substitution is recorded as it is made, so a later pair that
    // names this one's value still finds every block.
    for (auto& pr : collapses) {
        for (CFGBlock* blk : mentions.blocksOf(pr.first)) {
            if (!blk->irBlock) continue;
            for (auto& in : blk->irBlock->instructions)
                replaceVRegUse(in, pr.first, pr.second);
        }
        mentions.alias(pr.second, pr.first);
    }
    std::unordered_set<VReg> dead;
    for (auto& pr : collapses) dead.insert(pr.first);
    VRegList deadList(dead.begin(), dead.end());
    for (CFGBlock* blk : mentions.blocksNaming(deadList)) {
        if (!blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const Instruction& in) {
            return in.op == OpRegistry::PHI && dead.count(in.rd);
        }), ins.end());
    }
    if (verify) mentions.checkCovers(cfg, "collapseTrivialPhis");
    return collapses;
}

// ============================================================================
// Pruning what an edit left unreachable -- see cfg_edit.h.
// ============================================================================

static std::unordered_set<CFGBlock*> reachableFromEntry(CFG& cfg) {
    std::unordered_set<CFGBlock*> reach;
    if (!cfg.entry) return reach;
    std::vector<CFGBlock*> stk{cfg.entry};
    reach.insert(cfg.entry);
    while (!stk.empty()) {
        CFGBlock* b = stk.back(); stk.pop_back();
        for (CFGBlock* s : b->successors)
            if (reach.insert(s).second) stk.push_back(s);
    }
    return reach;
}

// Clear every block outside `reach` and unlink the ones that still had edges, which
// are the only edges the clearing changes. Returns the phis of the surviving blocks
// that lose such a predecessor, snapshotted before the unlink.
static std::vector<PhiArgsByPred> clearUnreached(CFG& cfg, const std::unordered_set<CFGBlock*>& reach) {
    std::vector<PhiArgsByPred> survivors;
    std::unordered_set<CFGBlock*> snapped;
    std::vector<CFGBlock*> linked;
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock || reach.count(blk.get())) continue;
        for (CFGBlock* s : blk->successors)
            if (reach.count(s) && snapped.insert(s).second) cfgSnapshotBlockPhis(s, survivors);
        if (!blk->successors.empty()) linked.push_back(blk.get());
        blk->irBlock->instructions.clear();
    }
    if (!linked.empty()) cfg.rebuildEdgesOf(linked, {});
    return survivors;
}

void cfgEraseBlocks(CFG& cfg, const std::unordered_set<BasicBlock*>& dead) {
    Function* fn = cfg.function;
    fn->blocks.erase(std::remove_if(fn->blocks.begin(), fn->blocks.end(),
        [&](const std::unique_ptr<BasicBlock>& p){ return dead.count(p.get()) > 0; }),
        fn->blocks.end());
    cfg.blocks.erase(std::remove_if(cfg.blocks.begin(), cfg.blocks.end(),
        [&](const std::unique_ptr<CFGBlock>& p){ return dead.count(p->irBlock) > 0; }),
        cfg.blocks.end());
    for (size_t i = 0; i < cfg.blocks.size(); ++i) cfg.blocks[i]->id = i;
    // A later pass (e.g. BlockLayout's loop alignment) would otherwise deref a freed block
    // through these. The next analysis run
    // repopulates them.
    cfg.loops.clear();
    cfg.loopOfHeader.clear();
    for (auto& b : cfg.blocks) {
        b->loop = nullptr;
        b->isLoopHeader = false;
        b->idom = nullptr;
        b->domChildren.clear();
    }
    cfg.rebuildEdges();
}

void cfgRekeyPhiPreds(std::vector<PhiArgsByPred>& caps,
                      const std::unordered_map<CFGBlock*, CFGBlock*>& remap) {
    if (remap.empty()) return;
    // A `to` that is itself a `from`, followed to the end; a cycle has no end to take.
    auto finalOf = [&](CFGBlock* b) {
        for (size_t hops = 0;; ++hops) {
            auto it = remap.find(b);
            if (it == remap.end()) return b;
            if (hops > remap.size())
                throw std::logic_error("cfgRekeyPhiPreds: the remap has a cycle through " + blockId(b));
            b = it->second;
        }
    };
    std::vector<std::pair<CFGBlock*, VReg>> moved;
    for (auto& c : caps) {
        moved.clear();
        for (auto it = c.in.begin(); it != c.in.end();) {
            if (!remap.count(it->first)) { ++it; continue; }
            moved.push_back({finalOf(it->first), it->second});
            it = c.in.erase(it);
        }
        for (const auto& [to, v] : moved) c.in[to] = v;
    }
}

std::unordered_set<CFGBlock*> cfgPruneUnreachable(CFG& cfg) {
    cfg.rebuildEdges();
    const std::unordered_set<CFGBlock*> reach = reachableFromEntry(cfg);
    clearUnreached(cfg, reach);
    return reach;
}

std::unordered_set<CFGBlock*> cfgPruneUnreachableAfterEdit(CFG& cfg, const std::vector<CFGBlock*>& changed,
                                                           const std::vector<CFGBlock*>& newTargets,
                                                           const std::vector<PhiArgsByPred>& caps) {
    cfg.rebuildEdgesOf(changed, newTargets);
    cfgRealignPhis(caps, [](CFGBlock*) { return true; });
    const std::unordered_set<CFGBlock*> reach = reachableFromEntry(cfg);
    const std::vector<PhiArgsByPred> survivors = clearUnreached(cfg, reach);
    cfgRealignPhis(survivors, [&](CFGBlock* b) { return reach.count(b) != 0; });
    return reach;
}

void cfgClearDeadAfterEdit(CFG& cfg, const std::vector<CFGBlock*>& changed,
                           const std::vector<CFGBlock*>& newTargets,
                           const std::vector<PhiArgsByPred>& caps,
                           const std::vector<CFGBlock*>& dead) {
    cfg.rebuildEdgesOf(changed, newTargets);
    cfgRealignPhis(caps, [](CFGBlock*) { return true; });
    const std::unordered_set<CFGBlock*> deadSet(dead.begin(), dead.end());
    std::vector<PhiArgsByPred> survivors;
    std::unordered_set<CFGBlock*> snapped;
    std::vector<CFGBlock*> linked;
    for (CFGBlock* d : dead) {
        if (!d->irBlock) continue;
        for (CFGBlock* p : d->predecessors)
            if (!deadSet.count(p))
                throw std::logic_error("cfgClearDeadAfterEdit: " + blockId(d) + " still has predecessor " + blockId(p));
        for (CFGBlock* s : d->successors)
            if (!deadSet.count(s) && snapped.insert(s).second) cfgSnapshotBlockPhis(s, survivors);
        if (!d->successors.empty()) linked.push_back(d);
        d->irBlock->instructions.clear();
    }
    if (!linked.empty()) cfg.rebuildEdgesOf(linked, {});
    cfgRealignPhis(survivors, [&](CFGBlock* b) { return deadSet.count(b) == 0; });
    for (CFGBlock* d : dead)
        if (d->irBlock && d->irBlock->instructions.empty()) d->irBlock->instructions.push_back(Instr::ret());
}

void cfgMintDef(const Instruction& in, std::unordered_map<VReg, VReg>& M, VRegMinter& minter) {
    const VReg d = InstrAccess::getDef(in);
    // Whole class, both halves: the clone computes the same value one iteration on -- same
    // width as well as same pool. That IS `mintLike`, which also seeds above the physreg
    // boundary and publishes the high-water mark (vreg_minter.h).
    if (x64::isVirtualReg(d)) M[d] = minter.mintLike(d);
}

// ============================================================================
// Region duplication -- see cfg_edit.h for the contract.
// ============================================================================
//
// Shared by loop unrolling and loop unswitching, which need the same three things
// (duplicate these blocks, freshen every def, point intra-region branches at the
// duplicates).

bool cloneBodyRegionCopy(CFG& cfg,
                         const std::vector<CFGBlock*>& bodyBlocks,
                         CFGBlock* headerCfg,
                         const InstrVec& headerPrologue,
                         const char* labelSuffix,
                         std::unordered_map<VReg, VReg>& M,
                         VRegMinter& minter,
                         std::vector<PhiFixup>& fixups,
                         std::unordered_map<CFGBlock*, BasicBlock*>& blockMap,
                         std::unordered_map<BasicBlock*, BasicBlock*>& irClone) {
    for (CFGBlock* B : bodyBlocks) {
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "%s%s", B->irBlock->label.c_str(), labelSuffix);
        NewCfgBlock nb = cfgMakeBlock(cfg, lbl);
        blockMap[B] = nb.ir;
        irClone[B->irBlock] = nb.ir;
    }
    // Pre-seed fresh names for every non-header-phi def in the region.
    for (CFGBlock* B : bodyBlocks)
        for (auto& instr : B->irBlock->instructions)
            if (!(B == headerCfg && instr.op == OpRegistry::PHI)) cfgMintDef(instr, M, minter);
    // Clone instructions; remap intra-body branch targets; fix internal phis.
    for (CFGBlock* B : bodyBlocks) {
        BasicBlock* cb = blockMap[B];
        if (B == headerCfg)
            for (const Instruction& p : headerPrologue) cb->instructions.push_back(p);
        for (auto& instr : B->irBlock->instructions) {
            if (B == headerCfg && instr.op == OpRegistry::PHI) continue;
            Instruction cl = cfgCloneRemap(instr, M);
            if (cl.targetBlock) {
                auto it = irClone.find(cl.targetBlock);
                if (it != irClone.end()) cl.targetBlock = it->second;  // body edge -> clone
                // else (leaves the region): left for the caller to rewire.
            }
            // SWITCH_BR carries its case targets in switchCases[].target, not
            // just targetBlock -- remap those to the clones too, else a switch
            // in the loop body keeps its arms pointing at the original blocks.
            for (auto& sc : cl.switchCases) {
                if (!sc.target) continue;
                auto it2 = irClone.find(sc.target);
                if (it2 != irClone.end()) sc.target = it2->second;
            }
            cb->instructions.push_back(cl);
            if (instr.op == OpRegistry::PHI) {
                PhiFixup f; f.origin = "region-clone";
                f.block = cb; f.idx = static_cast<int>(cb->instructions.size()) - 1;
                for (size_t p = 0; p < B->predecessors.size(); ++p) {
                    auto pit = blockMap.find(B->predecessors[p]);
                    if (pit == blockMap.end()) return false;  // internal phi pred outside body
                    VReg val = (p < instr.callArgs.size())
                               ? cfgRemapReg(instr.callArgs[p], M) : NO_REG;
                    f.edges.push_back({pit->second, val});
                }
                fixups.push_back(std::move(f));
            }
        }
    }
    return true;
}

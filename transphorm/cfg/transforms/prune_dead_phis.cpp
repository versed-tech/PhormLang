#include <transphorm/cfg/transforms/prune_dead_phis.h>

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <unordered_map>
#include <unordered_set>
#include <vector>


bool PruneDeadPhis::run(CFG& cfg, AnalysisManager& am) {
    am.getResult<ReachabilityAnalysis>(cfg);
    numRemoved_ = 0;

    // Mark-and-sweep liveness for phi rds.
    //
    // Plain reference counting (decrement on remove, iterate to fixed
    // point) can't break phi-only cycles: v44 → v82's phi → v93's phi →
    // v44's phi forms a closed ring where each rd's useCount stays at 1
    // even though the entire ring has no non-phi consumer. This shows up
    // in IRGen output when auto-inline introduces loop-internal
    // temporaries whose IDF-placed phis chain through and.true/and.false/
    // and.end merge blocks back to the loop header.
    //
    // Approach:
    //   1. Seed `live` with every vreg that any non-phi instruction uses
    //      (its rd is consumed by real code, not just by another phi).
    //   2. Worklist-propagate: when a phi's rd is live, mark its callArgs
    //      live too (the phi forwards values from its inputs).
    //   3. Any phi whose rd never gets marked live is dead — remove.
    //
    // This is the standard pruned-SSA approach: keep a phi iff its result
    // is observable by some real use, transitively through other phis.
    VRegSet live;
    VRegList worklist;

    auto markLive = [&](VReg v) {
        if (!x64::isVirtualReg(v)) return;
        if (live.insert(v).second) {
            worklist.push_back(v);
        }
    };

    // Step 1: seed from non-phi uses (and from the PHI rds that those
    // non-phi uses reference).
    VRegList uses;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const auto& instr : blk->irBlock->instructions) {
            if (instr.op == OpRegistry::PHI) continue;
            uses.clear();
            InstrAccess::getUses(instr, uses);
            for (VReg u : uses) markLive(u);
        }
    }

    // Step 2: propagate through phi inputs. A live phi rd makes every
    // input live.
    //
    // We need rd → containing-phi lookup. Phi rds are unique (strict
    // SSA), so a simple map suffices.
    std::unordered_map<VReg, const Instruction*> phiByRd;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const auto& instr : blk->irBlock->instructions) {
            if (instr.op != OpRegistry::PHI) break;  // phis sit at the head
            if (x64::isVirtualReg(instr.rd)) phiByRd[instr.rd] = &instr;
        }
    }

    while (!worklist.empty()) {
        VReg v = worklist.back();
        worklist.pop_back();
        auto pit = phiByRd.find(v);
        if (pit == phiByRd.end()) continue;
        for (VReg in : pit->second->callArgs) markLive(in);
    }

    // Step 3: sweep — remove phis whose rd isn't live.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        // Compact the phi prefix, then close the gap with ONE range erase.
        // Erasing per dead phi shifts the whole block TAIL each time -- O(n*k)
        // for k dead phis in an n-instruction block, which makes the pass
        // quadratic in function size. Survivor order is preserved, and the scan
        // still stops at the first non-PHI: phis are a prefix.
        size_t w = 0, r = 0;
        for (; r < instrs.size(); ++r) {
            if (instrs[r].op != OpRegistry::PHI) break;
            const VReg def = instrs[r].rd;
            if (x64::isVirtualReg(def) && live.count(def) == 0) {
                CFG_DEBUG_PRINT("PruneDeadPhis",
                                "  remove dead phi v%d in block %s\n",
                                static_cast<int>(def.num()), blockId(blk.get()).c_str());
                ++numRemoved_;
                continue;   // dropped
            }
            if (w != r) instrs[w] = std::move(instrs[r]);
            ++w;
        }
        if (w != r) {
            instrs.erase(instrs.begin() + static_cast<ptrdiff_t>(w),
                         instrs.begin() + static_cast<ptrdiff_t>(r));
        }
    }

    CFG_DEBUG_PRINT("PruneDeadPhis", "%s: removed %u dead phis\n",
                    cfg.function->name.c_str(), numRemoved_);

    return numRemoved_ > 0;
}


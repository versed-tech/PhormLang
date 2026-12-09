#include <transphorm/cfg/transforms/phi_destruct.h>

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kPhiCollapseCheck

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/live_range_split.h>            // insertOnEdge -- shared edge placement

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>


// Reloading a memory-resident phi operand on the edge is handled by
// SpilledPhiLower + IntegratedSpillColor's POST-color fixPhiReloadSlots,
// not here.

// One copy operation: dst = src.
struct Copy {
    VReg dst;
    VReg src;
};

// Build a phi-destruction / parallel-copy COPY. It carries
// FLAG_PARALLEL_COPY so the post-rewrite copy_elim_ssa pass re-orders
// the run (and breaks any register cycle the vreg→physreg rewrite
// introduced) — we don't try to do that here because at this point the
// operands are still virtual and the cycles are physical.
Instruction makeParallelCopy(VReg dst, VReg src) {
    Instruction i = Instr::copy(dst, src);
    i.setFlag(FLAG_PARALLEL_COPY);
    return i;
}

// isCriticalEdge / terminatorIdx moved into insertOnEdge (live_range_split.cpp)
// along with the three-case placement they served; this pass now calls that
// helper rather than carrying its own copy.

// Edge keyed by (predBlockId, succBlockId) -> list<Copy>.
using PhiEdgeKey = std::pair<size_t, size_t>;
struct PhiEdgeKeyHash {
    size_t operator()(const PhiEdgeKey& k) const {
        return std::hash<size_t>{}(k.first) * 31 +
               std::hash<size_t>{}(k.second);
    }
};
using PhiEdgeCopies = std::unordered_map<PhiEdgeKey, std::vector<Copy>, PhiEdgeKeyHash>;

// ----- Step 1: collect per-edge parallel copies.
//
// For each block B containing phis at its head, walk B's phis and
// record (predIdx, dst, src) tuples. After this pass, B's phis
// can be removed.
//
// Fills `edgeCopies` and `cssaCopiesToRemove`; counts each phi into `numPhisLowered`.
void collectPhiEdgeCopies(CFG& cfg, PhiEdgeCopies& edgeCopies,
                          std::unordered_map<size_t, VRegSet>& cssaCopiesToRemove,
                          uint32_t& numPhisLowered) {
    // The mem-resident phi-arg case is handled by SpilledPhiLower +
    // IntegratedSpillColor's POST-color fixPhiReloadSlots -- so by the time
    // phi_destruct runs those edges are already materialised, and the
    // isVirtual guard in the per-edge copies-collection loop below skips any
    // non-virtual operand.

    auto isCssaCopy = [](const Instruction& in) { return in.op == Op::COPY && in.hasFlag(FLAG_PARALLEL_COPY); };
    // Whether `bb`'s isolation copies may collapse into its edge copies, all of them or none:
    // the collapse moves each source's read from its copy to the block's tail, which colouring
    // (done with the copies in place) only allows if nothing between them defines a register --
    // the other isolation copies aside, which go too. A source the spiller rematerialized right
    // before its copy dies there, and the next one may take its colour (vec.arm.join's zeros).
    static const bool checkCollapse = kPhiCollapseCheck.asBool();
    auto canCollapse = [&](BasicBlock* bb) {
        if (!checkCollapse) return true;
        bool seen = false;
        for (const Instruction& in : bb->instructions) {
            if (isCssaCopy(in)) { seen = true; continue; }
            if (seen && InstrAccess::getDef(in) != NO_REG) return false;
        }
        return true;
    };
    // Find the CSSA isolation copy `c = ?` in block `bb` (a COPY with
    // FLAG_PARALLEL_COPY whose dst is `c`); return its source, or NO_REG.
    auto findCssaSource = [&](BasicBlock* bb, VReg c) -> VReg {
        for (const Instruction& in : bb->instructions) {
            if (isCssaCopy(in) && in.rd == c) {
                return in.rs1;
            }
        }
        return NO_REG;
    };
    std::unordered_map<const BasicBlock*, bool> collapsible;

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        for (auto& instr : instrs) {
            if (instr.op != OpRegistry::PHI) break;  // phis at head only
            VReg dst = instr.rd;
            if (!x64::isVirtualReg(dst)) continue;
            for (size_t pi = 0; pi < blk->predecessors.size() &&
                                 pi < instr.callArgs.size(); ++pi) {
                VReg src = instr.callArgs[pi];
                CFGBlock* pred = blk->predecessors[pi];
                if (!pred->reachable) continue;
                // Skip a non-virtual operand (a physreg param, or NO_REG).
                if (!x64::isVirtualReg(src)) continue;
                VReg origSrc = src;
                auto cc = collapsible.find(pred->irBlock);
                if (cc == collapsible.end()) cc = collapsible.emplace(pred->irBlock, canCollapse(pred->irBlock)).first;
                VReg s = cc->second ? findCssaSource(pred->irBlock, src) : NO_REG;
                if (s != NO_REG) {
                    cssaCopiesToRemove[pred->id].insert(src);
                    src = s;
                }
                PhiEdgeKey k{pred->id, blk->id};
                edgeCopies[k].push_back({dst, src});
                // CFG_DEBUG: dump each phi's per-edge copy with pred->succ labels
                // (back-edge = latch->header). A loop-carried phi whose back-edge
                // copy reads a stale source is the wrong-epoch hazard.
                if (cfgDebugActive()) {
                    std::string note = (s != NO_REG)
                        ? ("  (cssa from v" + std::to_string(static_cast<int>(origSrc.num())) + ")") : "";
                    CFG_DEBUG_PRINT("PhiDestruct",
                        "edge-copy %s -> %s  phi v%d <- v%d%s\n",
                        blockId(pred).c_str(), blockId(blk.get()).c_str(),
                        static_cast<int>(dst.num()), static_cast<int>(src.num()), note.c_str());
                }
            }
            ++numPhisLowered;
        }
    }
}

// Remove the collapsed CSSA isolation copies.
void removeCollapsedCssaCopies(CFG& cfg,
                               std::unordered_map<size_t, VRegSet>& cssaCopiesToRemove) {
    for (auto& [predId, cset] : cssaCopiesToRemove) {
        auto& pInstrs = cfg.blocks[predId]->irBlock->instructions;
        pInstrs.erase(
            std::remove_if(pInstrs.begin(), pInstrs.end(),
                [&](const Instruction& i) {
                    return i.op == Op::COPY && i.hasFlag(FLAG_PARALLEL_COPY) &&
                           cset.count(i.rd) > 0;
                }),
            pInstrs.end());
    }
}

// ----- Step 2: remove all PHI instructions.
//
// Done BEFORE inserting per-edge copies so that critical-edge
// "copies at start of succ" doesn't push MOVs in front of phis we
// haven't erased yet (block heads would look like [MOV, PHI, ...],
// and a leading-only erase stops at the first MOV, leaking PHIs into
// the serializer).
//
// Erase every PHI anywhere in any block -- including unreachable
// ones. Construction skips unreachable blocks, but the IR
// serializer doesn't, so a stray phi in dead code still trips
// the "PHI reached serializer" assertion. Belt-and-suspenders.
void erasePhiInstructions(CFG& cfg) {
    for (auto& blk : cfg.blocks) {
        auto& instrs = blk->irBlock->instructions;
        instrs.erase(
            std::remove_if(instrs.begin(), instrs.end(),
                           [](const Instruction& i) {
                               return i.op == OpRegistry::PHI;
                           }),
            instrs.end());
    }
}

// ----- Step 3: critical-edge splitting + per-edge copy emission.
//
// We emit the per-edge parallel copy `{a_k <- s_k}` as a flat run of
// FLAG_PARALLEL_COPY copies, in collection order, dropping self-
// copies. We do NOT sequentialize here: at this point the operands
// are still virtual, and the dangerous cycles are *physical* -- they
// appear only after the vreg->physreg rewrite collapses two distinct
// vregs onto one register. The post-rewrite copy_elim_ssa pass
// re-orders each run and breaks register cycles with a scratch reg.
//
// Placement (by the ACTUAL pred/succ edge structure -- do NOT assume
// succ has >=2 preds; jump-threading can leave a single-pred block that
// still carries a degenerate 1-arg phi):
//   - pred has exactly one successor (`JMP succ`): copies at pred's
//     tail, before that JMP.
//   - non-critical but pred has >1 successor (=> succ has exactly this
//     one pred): copies at succ's HEAD. Appending to pred would land
//     them after pred's conditional branch, on the WRONG (fall-through)
//     edge when succ is the taken target.
//   - critical edge (pred >1 succ AND succ >1 pred): insert a new block
//     on the edge -- `pred -> phi.split -> succ` -- holding the copies +
//     `JMP succ`, and redirect pred's branch(es) to `succ` so they
//     target `phi.split`. The split block has one pred (`pred`) and
//     one succ (`succ`), so the copies run on this edge only.
//
// Returns whether any edge was split. Counts into `numCopiesEmitted` / `numEdgesSplit`.
bool emitPhiEdgeCopies(CFG& cfg, PhiEdgeCopies& edgeCopies,
                       uint32_t& numCopiesEmitted, uint32_t& numEdgesSplit) {

    bool didSplit = false;

    for (auto& [key, copies] : edgeCopies) {
        size_t predId = key.first;
        size_t succId = key.second;
        CFGBlock* pred = cfg.blocks[predId].get();
        CFGBlock* succ = cfg.blocks[succId].get();
        if (!pred->reachable || !succ->reachable) continue;

        InstrVec out;
        out.reserve(copies.size());
        for (const Copy& c : copies) {
            if (c.dst == c.src) continue;  // self-copy: no-op
            // A mem-resident phi-arg is handled by SpilledPhiLower + the
            // POST-color fixPhiReloadSlots; such operands are materialised
            // at the pred tail and the isVirtual guard upstream excludes any
            // non-virtual operand from `copies`. Every Copy that reaches this
            // loop is a register-resident parallel copy.
            out.push_back(makeParallelCopy(c.dst, c.src));
        }
        // Mark the LAST emitted copy of this per-edge group with
        // FLAG_PM_LAST. copy_elim breaks its run after seeing this so the
        // group can't accidentally merge with an adjacent independent
        // group (e.g., cssa/phi-destruct copies at the tail of a tiny
        // pred IMMEDIATELY followed by CC-lowering's arg-marshal before
        // the next CALL -- without the marker, the resolver invents a
        // fake cycle that mangles the register values).
        if (!out.empty()) out.back().setFlag(FLAG_PM_LAST);
        numCopiesEmitted += static_cast<uint32_t>(out.size());

        // Placement is `insertOnEdge` (live_range_split.h) -- GCC's
        // insert_insn_on_edge, whose three cases (critical -> mint a block;
        // single-successor pred -> pred's tail; otherwise -> succ's HEAD, since
        // appending to a branching pred lands the copies on the FALL-THROUGH
        // edge, wrong when succ is the taken target) are shared with the
        // spiller's region-border moves.
        //
        // deferRebuild=true: we batch every edge in the function and rebuild
        // ONCE below (GCC's commit_edge_insertions). That is legal here only
        // because Step 2 already erased all PHIs -- checked once after it
        // (cfgRequirePhiFree), since a phi re-key needs the post-rebuild
        // predecessor order and cannot be batched.
        //
        // Split blocks are numbered: a function routinely has several, and a
        // shared "phi.split" label makes every downstream dump ambiguous -- an
        // edge list reads `phi.split phi.split` and an IR terminator reads
        // `jne -> phi.split`, neither of which says WHICH block. The counter is
        // per-function and deterministic, so pmod
        // output stays stable.
        char splitName[32];
        std::snprintf(splitName, sizeof(splitName), "phi.split.%u",
                      static_cast<unsigned>(numEdgesSplit + 1));
        bool didSplitEdge = false;
        insertOnEdge(cfg, pred, succ, out, splitName, &didSplitEdge,
                     /*deferRebuild=*/true);
        if (didSplitEdge) {
            ++numEdgesSplit;
            didSplit = true;
        }
    }
    return didSplit;
}

bool PhiDestruction::run(CFG& cfg, AnalysisManager& am) {
    am.getResult<ReachabilityAnalysis>(cfg);
    numPhisLowered_ = 0;
    numEdgesSplit_ = 0;
    numScratchUses_ = 0;
    numCopiesEmitted_ = 0;

    PhiEdgeCopies edgeCopies;

    // CSSA isolation (cssa_isolate) inserted, in each phi predecessor, a
    // `COPY c_k = s_k` (carrying FLAG_PARALLEL_COPY) and rewrote the phi
    // to `a = phi(c1..cn)`. We collapse that chain here: `c_k = s_k;
    // a_k = c_k` == `a_k = s_k` and `c_k` is dead after, so we record the
    // edge copy as `a_k <- s_k` and queue the CSSA copy for removal. Then
    // each edge carries exactly one parallel copy `{a_k <- s_k}`, emitted
    // (Step 3) either at the predecessor's tail (non-critical edge: pred
    // has the one successor) or in a new split block on the edge
    // (critical edge: pred has >1 successor). copy_elim_ssa sequences
    // each run and breaks register cycles. (On a critical edge `s_k` is
    // still live in the split block -- the split's only predecessor is
    // `pred` -- so the collapse is valid there too.)
    std::unordered_map<size_t, VRegSet> cssaCopiesToRemove; // predBlockId -> {c_k}

    collectPhiEdgeCopies(cfg, edgeCopies, cssaCopiesToRemove, numPhisLowered_);
    removeCollapsedCssaCopies(cfg, cssaCopiesToRemove);
    erasePhiInstructions(cfg);
    cfgRequirePhiFree(cfg, "phi destruction");   // Step 3 defers its edge rebuild
    bool didSplit = emitPhiEdgeCopies(cfg, edgeCopies, numCopiesEmitted_, numEdgesSplit_);

    if (didSplit) {
        // The split blocks rewired control flow; rebuild all CFG/IR
        // edges from the (now-correct) jump targets so downstream
        // analyses see them.
        cfg.rebuildEdges();
        // CFG structure changed (new blocks + edges) -- invalidate
        // dom / reach / loops / liveness / interference. Without this
        // RegionMap's dom-tree walk misses the new blocks and leaves
        // them unassigned (blockRegion = SIZE_MAX), causing a universe
        // gap in regional liveness -> wrong scratch picker decision
        // in copy_elim_ssa (R11 picked as "free" when it actually holds
        // a live vreg's value across phi.split).
        am.invalidate(ChangeKind::Cfg);
    } else if (numCopiesEmitted_ > 0) {
        // Copies dropped into existing predecessors -- edges intact,
        // only the instruction stream changed.
        am.invalidate(ChangeKind::Instrs);
    }

    CFG_DEBUG_PRINT("PhiDestruct",
                    "%s: lowered %u phis, %u edges split, %u cycle breaks, "
                    "%u copies emitted\n",
                    cfg.function->name.c_str(),
                    numPhisLowered_, numEdgesSplit_,
                    numScratchUses_, numCopiesEmitted_);

    return numPhisLowered_ > 0 || numCopiesEmitted_ > 0;
}


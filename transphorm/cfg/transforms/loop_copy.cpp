#include <transphorm/cfg/transforms/loop_copy.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>                   // loopVRegDefs
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // blockInLoop / loopEntryPred
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Every value defined in `L` and read by a NON-PHI instruction in one of its exit blocks,
// grouped by that exit block. After cloning, each such value has two definitions and the
// reader must select between them, so each entry becomes one merge phi.
//
// QUERY ONLY, and it runs before any edit: a value that cannot be merged has to decline the
// whole transform, and once the clone exists declining is no longer available. Returns why
// for exactly that case -- a loop value read outside the loop somewhere OTHER than an exit
// block, where there is no single place to put the merge. `unrollOneRegionClone` declines the
// same shape for the same reason ("region value used outside the loop and outside the exit
// target"); LLVM never meets it because its loop passes run under LCSSA, where every such
// read already goes through an exit phi (formLCSSA, SimpleLoopUnswitch.cpp:2657). Phorm
// maintains no LCSSA, so the shape is declined rather than half-handled.
//
// A PHI in an exit block is deliberately not a use here: it reads per-EDGE, so `exitFix`
// hands it the clone's edge directly. Merging it as well would give one value two answers,
// and applyPhiFixups rebuilds a phi's whole arg list from the LAST fixup naming it -- so two
// fixups for one phi is not a merge, it is the second one silently winning.
//
// `candidates` gives, for the loop's defs, the blocks to examine in block order: every block,
// or only those naming a def (a block naming none can neither decline nor need a merge).
using OutsideBlocksOf = std::function<std::vector<CFGBlock*>(const std::unordered_set<VReg>&)>;
static const char* planLiveOutMerges(const LoopInfo* L, const OutsideBlocksOf& candidates,
                                     std::vector<ExitMerges>& out) {
    const std::unordered_set<VReg> loopDefs = loopVRegDefs(L);
    if (loopDefs.empty()) return nullptr;

    std::unordered_set<const CFGBlock*> exitSet(L->exitBlocks.begin(), L->exitBlocks.end());
    for (CFGBlock* O : candidates(loopDefs)) {
        if (!O->irBlock || !O->reachable || blockInLoop(O, L)) continue;
        if (!exitSet.count(O)) {
            // Not an exit block: ANY read of a loop value here is the undeclinable shape.
            for (auto& use : O->irBlock->instructions) {
                VRegList uses;
                // getAllUses, never getUses: the GPR-only walk sees an FP instruction as
                // having no operands at all rather than failing, so a float live-out would
                // pass this scan and then be merged nowhere.
                InstrAccess::getAllUses(use, uses);
                for (VReg u : uses)
                    if (loopDefs.count(u)) return "a loop value is read outside the loop and outside an exit block";
            }
            continue;
        }
        // An exit block's phi reads per edge, and `exitFix` owns only the edges from INSIDE the
        // loop. A loop value arriving on an edge from OUTSIDE it left the loop with no exit phi,
        // through blocks the clone's exits will also reach, so it stops dominating that edge --
        // the successor-phi shape below, at any distance from the exit (e.g. through the blocks
        // drop-explicit expands each DROP into).
        for (auto& phi : O->irBlock->instructions) {
            if (phi.op != OpRegistry::PHI) break;           // phis lead the block
            for (size_t p = 0; p < O->predecessors.size() && p < phi.callArgs.size(); ++p)
                if (!blockInLoop(O->predecessors[p], L) && loopDefs.count(phi.callArgs[p]))
                    return "an exit phi reads a loop value on an edge from outside the loop";
        }
        ExitMerges em;
        em.exit = O;
        for (auto& use : O->irBlock->instructions) {
            if (use.op == OpRegistry::PHI) continue;        // per-edge; exitFix owns it
            VRegList uses;
            InstrAccess::getAllUses(use, uses);
            for (VReg u : uses)
                if (loopDefs.count(u) &&
                    std::find(em.values.begin(), em.values.end(), u) == em.values.end())
                    em.values.push_back(u);
        }
        // The merge phi built for these reads names the ORIGINAL value on every edge from the
        // original loop's side -- including an edge from OUTSIDE the loop, which can only come
        // from another exit reached after the loop (the value's def dominates this block). That
        // block gains the clone's exits too, so the value stops dominating it: the phi-edge case
        // above, reached through a non-phi read.
        if (!em.values.empty())
            for (CFGBlock* p : O->predecessors)
                if (!blockInLoop(p, L))
                    return "an exit block reads a loop value and is also entered from outside the loop";
        if (!em.values.empty()) out.push_back(std::move(em));
    }

    // AND THE SAME SHAPE ONE BLOCK FURTHER OUT: a region value consumed by a SUCCESSOR's phi on
    // the edge leaving an exit block. That read is not inside any exit block, so neither the
    // non-exit scan above (which would have declined it) nor the merge plan sees it, and `exitFix`
    // keeps such an arg exactly as it was -- it fixes arg ORDER against the rebuilt predecessor
    // list, never dominance.
    //
    // Dominance is what breaks. An exit block gains the clone's twin as a second predecessor, so a
    // value defined in the region stops dominating it, and a successor's phi reading that value
    // on the exit block's edge is then invalid SSA (PHORM_VERIFY: strict-ssa-nonstrict).
    //
    // Declined rather than half-handled, matching the non-exit case above and unrollOneRegionClone's
    // "region value used outside the loop and outside the exit target". Merging it properly means
    // a phi in the exit block plus a rewrite of the successor's arg for that one edge, which is
    // LCSSA -- LLVM gets this for free because its loop passes run under it and it re-runs
    // formLCSSA after unswitching (SimpleLoopUnswitch.cpp:2657); Phorm maintains none, so the
    // transform is given up rather than emitting invalid SSA.
    for (CFGBlock* O : L->exitBlocks) {
        if (!O || !O->irBlock) continue;
        for (CFGBlock* S : O->successors) {
            if (!S || !S->irBlock) continue;
            for (auto& in : S->irBlock->instructions) {
                if (in.op != OpRegistry::PHI) break;      // phis lead the block
                if (loopDefs.count(cfgPhiArgFrom(in, S, O)))
                    return "an exit block's successor phi reads a loop value";
            }
        }
    }
    return nullptr;
}

static const char* planLoopCopyOver(const LoopInfo* L, LoopCopy& lc, const OutsideBlocksOf& candidates);

const char* planLoopCopy(CFG& cfg, const LoopInfo* L, LoopCopy& lc) {
    return planLoopCopyOver(L, lc, [&](const std::unordered_set<VReg>&) {
        std::vector<CFGBlock*> all;
        all.reserve(cfg.blocks.size());
        for (auto& b : cfg.blocks) all.push_back(b.get());
        return all;
    });
}

const char* planLoopCopyIndexed(CFG& cfg, const LoopInfo* L, LoopCopy& lc, const MentionIndex& mentions) {
    const char* why = planLoopCopyOver(L, lc, [&](const std::unordered_set<VReg>& loopDefs) {
        std::unordered_set<CFGBlock*> seen;
        std::vector<CFGBlock*> naming;
        for (VReg d : loopDefs)
            for (CFGBlock* b : mentions.blocksOf(d))
                if (seen.insert(b).second) naming.push_back(b);
        std::sort(naming.begin(), naming.end(), [](const CFGBlock* a, const CFGBlock* b) { return a->id < b->id; });
        return naming;
    });
    static const bool verify = kVerify.asBool();
    if (verify) {
        LoopCopy scanned;
        const char* scanWhy = planLoopCopy(cfg, L, scanned);
        bool same = scanWhy == why && scanned.liveOuts.size() == lc.liveOuts.size();
        for (size_t i = 0; same && i < lc.liveOuts.size(); ++i)
            same = scanned.liveOuts[i].exit == lc.liveOuts[i].exit &&
                   scanned.liveOuts[i].values == lc.liveOuts[i].values;
        if (!same)
            throw std::logic_error("planLoopCopyIndexed: the mention index plans loop@" +
                                   blockId(L->header) + " differently from the scan");
    }
    return why;
}

static const char* planLoopCopyOver(const LoopInfo* L, LoopCopy& lc, const OutsideBlocksOf& candidates) {
    lc.loop = L;
    lc.preheader = loopEntryPred(L);
    if (!lc.preheader) return "no unique preheader to branch from";
    // ONE latch keeps a copy's header phis two-input. A multi-latch loop would need an
    // incoming per back edge, which is a different (and rarer) shape; decline rather than
    // guess.
    if (L->backEdgeSources.size() != 1) return "multiple latches";
    lc.latch = L->backEdgeSources[0];
    // MULTI-EXIT IS THE NORMAL CASE here, not an exotic one: a bounds-checked loop always
    // has two exits, the normal one and the edge to the panic call. A single-exit
    // precondition would decline most candidates, which is why the plan is computed rather
    // than the shape refused.
    if (const char* why = planLiveOutMerges(L, candidates, lc.liveOuts)) return why;
    // The header phis' incomings, read by POSITION against predecessors while that
    // parallelism is still valid.
    for (size_t p = 0; p < L->header->predecessors.size(); ++p) {
        if (L->header->predecessors[p] == lc.preheader) lc.preheaderIdx = p;
        if (L->header->predecessors[p] == lc.latch)     lc.latchIdx = p;
    }
    if (lc.preheaderIdx == SIZE_MAX || lc.latchIdx == SIZE_MAX)
        return "preheader or latch is not a header predecessor";

    // Snapshot before any edge moves. TWO sets, for two different reasons.
    //
    // The EXIT blocks GAIN a predecessor: both copies leave to the same places.
    recordPhiFixups(L->exitBlocks, "exit-snapshot", lc.exitFix);
    // The ORIGINAL HEADER has a predecessor REPLACED by the caller's wiring, so every header
    // phi's incoming for the preheader has to be re-keyed to whatever enters it now: a rewired
    // edge that REPLACES another must inherit the replaced edge's phi value -- skipping it leaves the phi reading NO_REG on that edge, which
    // surfaces as `uncolored virtual register ... use of an undefined value survived register
    // allocation` rather than as anything pointing at the pass.
    // EVERY block of the original loop, not just the header. Folding a guard removes a
    // predecessor from an arm-merge block INSIDE the loop, which leaves that phi's positional
    // callArgs stale exactly as the header's are -- `PHI arg v61 from reachable pred
    // if.end#13 has no definition`. The clone's internal phis need no such care: the cloner
    // records them, and applyPhiFixups drops an edge whose predecessor is gone.
    recordPhiFixups(L->blocks, "loopblocks-snapshot", lc.loopFix);
    return nullptr;
}

bool cloneLoopRegion(CFG& cfg, LoopCopy& lc, CloneHeader mode, const char* suffix,
                     VRegMinter& minter, const char* tag) {
    const LoopInfo* L = lc.loop;
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";
    // Pre-seed the header's phis: the cloner SKIPS them, so without this the clone's body
    // would keep reading the ORIGINAL header's values.
    for (auto& in : L->header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;                // phis lead the block
        lc.headerPhis.push_back(in.rd);
        if (mode == CloneHeader::FreshPhis) {
            const VReg fresh = minter.mintLike(in.rd);
            lc.map[in.rd] = fresh;
            CFG_DEBUG_PRINT(tag, "%s: MINT v%d <- header phi v%d (clone rename)\n",
                            fname, (int)fresh.num(), (int)in.rd.num());
        } else {
            // The copy IS the first iteration (or the next one), so every header phi is its
            // entry (latch) value.
            const size_t from = mode == CloneHeader::EntryValues ? lc.preheaderIdx : lc.latchIdx;
            lc.map[in.rd] = in.callArgs[from];
            CFG_DEBUG_PRINT(tag, "%s: header phi v%d -> %s value v%d in the copy\n",
                            fname, (int)in.rd.num(), mode == CloneHeader::EntryValues ? "entry" : "latch",
                            (int)in.callArgs[from].num());
        }
    }
    InstrVec noPrologue;
    if (!cloneBodyRegionCopy(cfg, L->blocks, L->header, noPrologue, suffix,
                             lc.map, minter, lc.fixups, lc.blockMap, lc.irClone))
        return false;
    CFG_DEBUG_PRINT(tag, "%s: CLONE region=%zu blocks, nextVReg now %d\n",
                    fname, L->blocks.size(), (int)minter.peek());
    lc.cloneHeader = lc.blockMap[L->header];
    lc.cloneLatch  = lc.blockMap[lc.latch];
    return lc.cloneHeader && lc.cloneLatch;
}

// The clone header's phis after cloneLoopRegion(FreshPhis) -- the half cloneBodyRegionCopy
// deliberately omits: each original header phi's twin at the head of `at` (the clone's
// header, or a block put in front of it), entered from `entry` with the value the preheader
// carried and closed from `back` with the clone's own latch value.
static void buildCloneHeaderPhis(CFG& cfg, LoopCopy& lc, BasicBlock* at, BasicBlock* entry, BasicBlock* back,
                                 const char* tag) {
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";
    const LoopInfo* L = lc.loop;
    for (size_t k = 0; k < lc.headerPhis.size(); ++k) {
        const Instruction& orig = L->header->irBlock->instructions[k];
        Instruction p2 = orig;                 // same op/width/class
        p2.rd = lc.map[lc.headerPhis[k]];
        p2.callArgs.clear();
        at->instructions.insert(at->instructions.begin() + static_cast<long>(k), p2);
        PhiFixup f;
        f.origin = "clone-header-phi";
        f.block = at;
        f.idx = static_cast<int>(k);
        f.edges.push_back({entry, orig.callArgs[lc.preheaderIdx]});
        f.edges.push_back({back, cfgRemapReg(orig.callArgs[lc.latchIdx], lc.map)});
        CFG_DEBUG_PRINT(tag, "%s: CLONEPHI v%d [ph.copy <- v%d] [latch.copy <- v%d] (orig v%d)\n",
                        fname, (int)p2.rd.num(), (int)orig.callArgs[lc.preheaderIdx].num(),
                        (int)cfgRemapReg(orig.callArgs[lc.latchIdx], lc.map).num(), (int)orig.rd.num());
        lc.fixups.push_back(std::move(f));
    }
}

LoopDispatch makeLoopDispatch(CFG& cfg, LoopCopy& lc, const char* dispatchLabel,
                              const char* origPhLabel, const char* clonePhLabel,
                              const char* tag) {
    const LoopInfo* L = lc.loop;
    // A new block rather than appending to the preheader, so a rotated preheader's own
    // guard is left exactly as it is.
    NewCfgBlock U = cfgMakeBlock(cfg, dispatchLabel);
    // ... and A DEDICATED PREHEADER PER COPY, which the dispatch branches to instead of
    // branching at the headers directly. Not cosmetic, and not optional: LICM's
    // loopDedicatedPreheader requires the header's entry block to have the header as its ONLY
    // successor (loop_invariance.h), because a two-way block is an ambiguous hoist target. A
    // dispatch wired straight at both headers is exactly that, so NEITHER loop gets hoisting,
    // leaving the now-unconditional length load inside the body and making unswitching inert
    // on its own target. LLVM splits the
    // preheader for this reason and clones it per copy (SimpleLoopUnswitch.cpp:2364-2370, and
    // buildClonedLoopBlocks' first CloneBlock).
    NewCfgBlock phOrig  = cfgMakeBlock(cfg, origPhLabel);
    NewCfgBlock phClone = cfgMakeBlock(cfg, clonePhLabel);
    phOrig.ir->instructions.push_back(Instr::jmp(L->header->irBlock));
    phClone.ir->instructions.push_back(Instr::jmp(lc.cloneHeader));

    buildCloneHeaderPhis(cfg, lc, lc.cloneHeader, phClone.ir, lc.cloneLatch, tag);

    // The preheader now enters the dispatch.
    for (Instruction& in : lc.preheader->irBlock->instructions)
        if (in.targetBlock == L->header->irBlock) in.targetBlock = U.ir;

    // The header's preheader edge became the original copy's own preheader edge: hand it the
    // value the preheader carried, or the phi reads NO_REG on the edge every entry now takes.
    // Only the HEADER's phis see that edge change; the other in-loop phis just need their
    // recorded edges re-ordered against the new preds, which finishLoopCopy applies.
    for (auto& f : lc.loopFix) {
        if (f.block != L->header->irBlock) continue;
        for (auto& e : f.edges)
            if (e.first == lc.preheader->irBlock) {
                f.edges.push_back({phOrig.ir, e.second});
                break;
            }
    }
    return LoopDispatch{U.ir, phOrig.ir, phClone.ir};
}

void mergeLoopCopyExits(CFG& cfg, LoopCopy& lc, VRegMinter& minter, const char* tag) {
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";
    // The exit blocks now have the clone's exiting blocks as extra predecessors, carrying
    // the clone's values. Derived from the planning snapshot so the ORIGINAL edges keep the
    // values they had.
    for (auto& f : lc.exitFix) {
        std::vector<std::pair<BasicBlock*, VReg>> add;
        for (auto& e : f.edges) {
            auto it = lc.irClone.find(e.first);
            if (it != lc.irClone.end()) add.push_back({it->second, cfgRemapReg(e.second, lc.map)});
        }
        for (auto& a : add) f.edges.push_back(a);
        lc.fixups.push_back(std::move(f));
    }

    // LIVE-OUTS. Duplicating the loop gives every value defined inside it TWO definitions,
    // so a reader outside must select between them. LLVM gets this from LCSSA, where such a
    // value already reaches its readers through an exit phi and unswitching only adds an
    // incoming; it keeps that true afterwards by re-running formLCSSA
    // (SimpleLoopUnswitch.cpp:2657). Phorm maintains no LCSSA, so the phi is built and the
    // readers rewritten here -- over the plan computed BEFORE any edit, which is what makes
    // the undeclinable shape a decline rather than a guess.
    //
    // Skipping this is not a missed optimization but invalid SSA, and the verifier says so
    // precisely: `single-def v79 defined in while.body#9 does not dominate this use`.
    for (auto& em : lc.liveOuts) {
        CFGBlock* E = em.exit;
        std::unordered_map<VReg, VReg> useRewrite;
        std::vector<std::pair<int, VReg>> placed;    // phi index -> the value it merges
        for (VReg d : em.values) {
            VReg merged = minter.mintLike(d);
            // AFTER the existing phis, never at `begin()`: `exitFix` above already recorded
            // E's own phis by INDEX, and a front insert renumbers every one of them. See
            // cfgAfterPhis -- that is the exact miscompile its comment names.
            const size_t at = cfgAfterPhis(*E->irBlock);
            E->irBlock->instructions.insert(
                E->irBlock->instructions.begin() + static_cast<long>(at),
                Instr::phi(merged, {}));
            placed.push_back({static_cast<int>(at), d});
            useRewrite[d] = merged;
        }
        // Rewrite the readers BEFORE recording the fixups, and never the phis: a phi in E
        // reads per-edge and `exitFix` owns it. cfgCloneRemap is the rewriter rather than a
        // hand-rolled operand walk because it is where the full register-field list lives --
        // rs3 and retValue included, which a rs1/rs2/callArgs loop silently misses. It
        // rewrites `rd` too, which is correct here: no instruction outside the loop DEFINES
        // a loop value, so the only `rd` it can touch is one that is really a use, like a
        // store's base pointer.
        for (auto& oi : E->irBlock->instructions) {
            if (oi.op == OpRegistry::PHI) continue;
            oi = cfgCloneRemap(oi, useRewrite);
        }
        for (auto& p : placed) {
            PhiFixup f;
            f.origin = "liveout-merge";
            f.block = E->irBlock;
            f.idx = p.first;
            // EVERY pre-existing edge carries the ORIGINAL value. It was read in this block
            // before the rewrite, so its def dominated the block and therefore dominates
            // each predecessor -- naming only the in-loop edges is what leaves the others
            // NO_REG. (unrollOneRegionClone records the same rule at its own merge.)
            for (CFGBlock* P : E->predecessors) {
                if (!P->irBlock) continue;
                f.edges.push_back({P->irBlock, p.second});
                auto ic = lc.irClone.find(P->irBlock);
                if (ic != lc.irClone.end())
                    f.edges.push_back({ic->second, cfgRemapReg(p.second, lc.map)});
            }
            if (cfgDebugActive()) {
                std::string es;
                for (auto& e : f.edges) {
                    es += " ";
                    es += blockId(cfg, e.first);
                    es += "<-v";
                    es += std::to_string((int)e.second.num());
                }
                CFG_DEBUG_PRINT(tag, "%s: LIVEOUT merge of v%d in %s ->%s\n",
                                fname, (int)p.second.num(), blockId(E).c_str(), es.c_str());
            }
            lc.fixups.push_back(std::move(f));
        }
    }
}

void finishLoopCopy(CFG& cfg, AnalysisManager& am, LoopCopy& lc, const VRegMinter& minter,
                    const char* tag) {
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";
    const Function* fn = cfg.function;
    for (auto& f : lc.loopFix) lc.fixups.push_back(std::move(f));
    lc.loopFix.clear();

    cfg.rebuildEdges();          // step 4

    // Folding a copy's guard makes the OTHER arm unreachable in that copy,
    // and an unreachable block is not merely untidy: it keeps its instructions, so the
    // verifier reads a use there whose def no longer dominates it (`v79 ... does not dominate
    // this use`). Clear them, rebuild once more because the clear removed their terminators,
    // and give each an explicit RETURN.
    //
    // RETURN, not a self-JMP, and NOT erasing the block: a terminator-less block makes BlockLayout bail on the whole
    // function, a self-JMP is a phantom loop LoopAnalysis counts as nesting, and erasing
    // leaves a surviving block's rebuilt predecessor list dangling.
    std::unordered_set<CFGBlock*> live;
    std::vector<CFGBlock*> work{cfg.entry};
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        if (!b || !live.insert(b).second) continue;
        for (CFGBlock* s : b->successors) work.push_back(s);
    }
    // A PHI IN A LIVE BLOCK WHOSE PREDECESSOR IS ABOUT TO DIE NEEDS A FIXUP TOO.
    //
    // `loopFix` records one fixup per phi across the REGION's blocks, which is the right set
    // for the clone. It is not the right set for this: folding a copy's guard kills blocks
    // that are predecessors of EXIT blocks outside the region, and those phis were never
    // snapshotted. Their `callArgs` keep the dead predecessor's value while rebuildEdges
    // drops the predecessor -- and because callArgs are POSITIONAL against `predecessors`,
    // every surviving arg then shifts by one and reads the wrong edge.
    //
    // Rebuilt IN PLACE, not via snapshotPhis/applyPhiFixups. That route reconstructs the arg
    // list from recorded (pred -> value) pairs and fills any predecessor it has no pair for
    // with NO_REG, and a phi whose callArgs are already shorter than its predecessor list
    // snapshots those slots as NO_REG too: an undefined value on a REACHABLE edge.
    //
    // Dropping the dead edges positionally cannot invent one: it keeps each surviving
    // predecessor's existing argument, in order, and removes exactly the slots whose
    // predecessor is about to be cleared.
    static const bool deadPredFixOn = kUnswitchDeadPredFix.asBool();
    if (deadPredFixOn) {
        size_t fixedBlocks = 0;
        for (auto& blk : cfg.blocks) {
            CFGBlock* b = blk.get();
            if (!b || !b->irBlock || !live.count(b)) continue;
            bool hasDeadPred = false;
            for (CFGBlock* p : b->predecessors)
                if (p && !live.count(p)) { hasDeadPred = true; break; }
            if (!hasDeadPred) continue;
            bool touched = false;
            for (auto& in : b->irBlock->instructions) {
                if (in.op != OpRegistry::PHI) continue;
                std::vector<VReg> kept;
                kept.reserve(b->predecessors.size());
                for (size_t p = 0; p < b->predecessors.size(); ++p) {
                    CFGBlock* pr = b->predecessors[p];
                    if (pr && !live.count(pr)) continue;        // this edge is going away
                    kept.push_back(p < in.callArgs.size() ? in.callArgs[p] : NO_REG);
                }
                in.callArgs = std::move(kept);
                touched = true;
            }
            if (touched) ++fixedBlocks;
        }
        if (fixedBlocks && cfgDebugActive())
            CFG_DEBUG_PRINT(tag, "%s: DEADPRED dropped edges in %zu live block(s)\n",
                            fname, fixedBlocks);
    }

    // What the CLEAR destroys, and whether anything still live reads it. The verifier
    // reports the symptom far downstream ("PHI arg vN from reachable pred ... has no
    // definition"), by which point the block that defined vN is an empty husk and nothing
    // says who emptied it. Recording the killed defs here, then scanning the live blocks
    // for uses of them, names the exact value and the exact reader.
    std::unordered_set<VReg> killedDefs;
    for (auto& blk : cfg.blocks) {
        if (live.count(blk.get()) || !blk->irBlock) continue;
        if (cfgDebugActive() && !blk->irBlock->instructions.empty()) {
            std::string defs;
            for (const auto& in : blk->irBlock->instructions) {
                VReg d = InstrAccess::getDef(in);
                if (d == NO_REG) continue;
                killedDefs.insert(d);
                if (!defs.empty()) defs += ",";
                defs += "v" + std::to_string((int)d.num());
            }
            CFG_DEBUG_PRINT(tag, "%s: CLEAR dead %s (%zu instrs) kills [%s]\n",
                            fname, blockId(blk.get()).c_str(),
                            blk->irBlock->instructions.size(),
                            defs.empty() ? "-" : defs.c_str());
        }
        blk->irBlock->instructions.clear();
    }
    if (cfgDebugActive() && !killedDefs.empty()) {
        for (CFGBlock* b : live) {
            if (!b || !b->irBlock) continue;
            for (const auto& in : b->irBlock->instructions) {
                VRegList uses;
                InstrAccess::getUses(in, uses);
                for (VReg u : uses) {
                    if (u == NO_REG || !killedDefs.count(u)) continue;
                    CFG_DEBUG_PRINT(tag,
                        "%s: DANGLING v%d used by LIVE %s : %s\n",
                        fname, (int)u.num(), blockId(b).c_str(), renderInstr(in).c_str());
                }
            }
        }
    }
    cfg.rebuildEdges();          // step 7
    for (auto& blk : cfg.blocks) {
        if (live.count(blk.get()) || !blk->irBlock) continue;
        if (blk->irBlock->instructions.empty())
            blk->irBlock->instructions.push_back(Instr::ret());
    }

    // DROP THE FIXUPS FOR BLOCKS THAT JUST DIED, before applying any of them.
    //
    // `loopFix` records one fixup per phi across EVERY loop block, and folding a copy's
    // guard is precisely what makes some of those blocks unreachable -- so the clear above
    // empties them and their fixups are stale BY CONSTRUCTION, not by accident. A phi in an
    // unreachable block has no argument list worth rebuilding.
    //
    // Kept, applyPhiFixups would index a block it had just emptied and assign `callArgs`
    // onto whatever sits at that index -- silently onto a non-phi when it is still in
    // bounds, past the end (a heap corruption) when it is not.
    std::unordered_set<BasicBlock*> liveIr;
    for (CFGBlock* b : live)
        if (b->irBlock) liveIr.insert(b->irBlock);
    lc.fixups.erase(std::remove_if(lc.fixups.begin(), lc.fixups.end(),
                                   [&](const PhiFixup& f) {
                                       return f.block && !liveIr.count(f.block);
                                   }),
                    lc.fixups.end());

    applyPhiFixups(lc.fixups);   // step 8

    // FOLDING A GUARD KILLS AN ARM, so every phi that merged the two arms now names one
    // value; left alone such a phi survives to codegen as a `mov` executed EVERY ITERATION
    // of the loop the transform exists to speed up -- so the collapse is part of the transform, not tidying after it. Strictly after
    // applyPhiFixups: fixups address a phi by index and erasing one renumbers every phi
    // below it.
    //
    // Both copies and every exit block, because a fold removes an arm on each side and the
    // exits gained the clone's edges. Gathered BEFORE the analysis re-run below: `lc.loop`
    // points into cfg.loops, which LoopAnalysis clears and rebuilds, so every LoopInfo* here
    // dangles the moment it runs.
    std::vector<CFGBlock*> settled;
    const CfgOfMap cfgOf = buildCfgOf(cfg);   // a clone's node by its IR block, once
    for (CFGBlock* B : lc.loop->blocks) {
        settled.push_back(B);
        auto it = lc.blockMap.find(B);
        if (it == lc.blockMap.end()) continue;
        if (CFGBlock* c = cfgNode(it->second, cfgOf)) settled.push_back(c);
    }
    for (CFGBlock* E : lc.loop->exitBlocks) settled.push_back(E);
    lc.loop = nullptr;           // dangles past this point; see above

    // RE-MATERIALIZE THE LOOP FOREST. The collapse keeps
    // LCSSA exit phis, and it reads `block->loop` to tell one from an ordinary arm merge --
    // but every block minted above is a FRESH CFGBlock whose `loop` is still null, and the
    // surviving ones are stale since rebuildEdges. Without this the guard silently never
    // fires, which is not a missed optimization: it collapses the clone's inner-loop exit
    // phi, and the next pass to delete that loop carries the definition away with it.
    am.invalidate(ChangeKind::Cfg);
    am.getResult<LoopAnalysis>(cfg);

    MentionIndex mentions(cfg);
    collapseTrivialPhis(cfg, settled, mentions);

    // No high-water publish here: `VRegMinter::take` does it on every mint, which is the
    // whole reason the minter exists. `frameMaxValueId` is the VREG UNIVERSE SIZE, not a
    // cosmetic counter -- `vreg_audit` and `region_map` size their per-vreg arrays as
    // `frameMaxValueId + 1`, so a vreg minted above it is INVISIBLE to whatever they build.
    // A copy mints many (renamed header phis, rematerialized constants, the live-out
    // merges), and without the publish the interference graph would never see them.

    // POST-CONDITION AUDIT, run where the producer is still on the stack. Every check here
    // is one PHORM_VERIFY makes far downstream, by which point the report names a stage
    // rather than the pass that caused it.
    if (cfgDebugActive()) {
        std::unordered_map<VReg, int> defCount;
        std::unordered_map<VReg, std::string> defWhere;
        VReg maxAll{};
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock) continue;
            for (auto& in : blk->irBlock->instructions) {
                const VReg d = InstrAccess::getDef(in);
                if (x64::isVirtualReg(d)) {
                    ++defCount[d];
                    if (!defWhere[d].empty()) defWhere[d] += " + ";
                    defWhere[d] += blockId(blk.get());
                }
                if (d != NO_REG && d.num() > maxAll.num()) maxAll = d;
                VRegList us;
                InstrAccess::getAllUses(in, us);
                for (VReg u : us) if (u != NO_REG && u.num() > maxAll.num()) maxAll = u;
            }
        }
        // A vreg defined twice is not SSA, and an interference graph built over it is
        // meaningless -- exactly the "colorer's InterferenceGraph MISSED an overlap" shape,
        // with no SSA check firing when the defs sit in different reachability classes.
        for (auto& kv : defCount)
            if (kv.second > 1)
                CFG_DEBUG_PRINT(tag, "%s: AUDIT MULTI-DEF v%d defined %d times in %s\n",
                                fname, (int)kv.first.num(), kv.second, defWhere[kv.first].c_str());
        // A phi reading NO_REG on a REACHABLE predecessor is an undefined read.
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock || !blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions) {
                if (in.op != OpRegistry::PHI) continue;
                for (size_t p = 0; p < blk->predecessors.size(); ++p) {
                    const VReg a = (p < in.callArgs.size()) ? in.callArgs[p] : NO_REG;
                    if (a == NO_REG && blk->predecessors[p] &&
                        blk->predecessors[p]->reachable)
                        CFG_DEBUG_PRINT(tag,
                                        "%s: AUDIT phi v%d in %s reads NO_REG on reachable "
                                        "pred %s\n", fname, (int)in.rd.num(),
                                        blockId(blk.get()).c_str(),
                                        blockId(blk->predecessors[p]).c_str());
                }
            }
        }
        CFG_DEBUG_PRINT(tag,
                        "%s: AUDIT done minted=%zu lastMinted=%d maxInIR=%d "
                        "frameMax=%zu blocks=%zu\n",
                        fname, minter.minted(), (int)minter.peek() - 1, (int)maxAll.num(),
                        fn ? fn->vregWatermark() : 0u, cfg.blocks.size());
    }
}

int64_t loopInstrCount(const LoopInfo* L) {
    int64_t n = 0;
    for (CFGBlock* B : L->blocks)
        if (B->irBlock)
            for (const Instruction& in : B->irBlock->instructions)
                if (in.op != OpRegistry::PHI && in.op != OpRegistry::NOP) ++n;
    return n;
}

// Leaves everything before the compare untouched -- the header's phis and any other
// computation stay.
void foldGuardToJump(const CFG& cfg, BasicBlock* blk, BasicBlock* target) {
    auto& ins = blk->instructions;
    std::string before;
    if (cfgDebugActive())
        for (const auto& in : ins) {
            if (!before.empty()) before += ",";
            before += std::to_string(static_cast<int>(in.op));
        }
    const size_t had = ins.size();
    while (!ins.empty()) {
        const Op o = ins.back().op;
        if (o == Op::X86_JMP || isCondJumpOp(o) || isFlagSettingCompare(o) ||
            o == OpRegistry::NOP) {
            ins.pop_back();
            continue;
        }
        break;
    }
    ins.push_back(Instr::jmp(target));
    // The POP COUNT is the thing to watch. This walks back over a RUN from the end, which
    // this directory's own notes call out as a hazard (cfgAfterPhis: "the group is located by
    // firstTerminatorPos, NOT by walking back over the trailing RUN"), so a block whose BODY
    // ends in a NOP or a compare loses more than its terminator group.
    CFG_DEBUG_PRINT("LoopCopy", "    foldGuard %s: %zu instrs [%s] -> %zu (popped %zu)\n",
                    blockId(cfg, blk).c_str(), had, before.c_str(), ins.size(),
                    had + 1 - ins.size());
}

LoopInfo* loopWithHeader(CFG& cfg, BasicBlock* h) {
    auto it = cfg.loopOfHeader.find(h);
    return it == cfg.loopOfHeader.end() ? nullptr : it->second;
}

const char* cloneOnBackEdge(CFG& cfg, LoopInfo* L, LoopCopy& lc, VRegMinter& minter,
                            const char* suffix, const char* tag) {
    if (const char* why = planLoopCopy(cfg, L, lc)) return why;
    // The copy is the NEXT iteration, entered on the back edge: its header's phis are the
    // latch's values.
    if (!cloneLoopRegion(cfg, lc, CloneHeader::LatchValues, suffix, minter, tag))
        return "the cloner refused the region";
    BasicBlock* hdr = L->header->irBlock;
    BasicBlock* latch = lc.latch->irBlock;
    for (Instruction& in : latch->instructions)
        if (in.targetBlock == hdr) in.targetBlock = lc.cloneHeader;
    for (Instruction& in : lc.cloneLatch->instructions)
        if (in.targetBlock == lc.cloneHeader) in.targetBlock = hdr;
    // The header's back edge comes from the copy's latch now, with the copy's values.
    for (PhiFixup& f : lc.loopFix) {
        if (f.block != hdr) continue;
        for (auto& e : f.edges)
            if (e.first == latch) {
                e.first = lc.cloneLatch;
                e.second = cfgRemapReg(e.second, lc.map);
            }
    }
    return nullptr;
}

const char* cloneAsBoundedPrefix(CFG& cfg, LoopInfo* L, LoopCopy& lc, VRegMinter& minter, int64_t trips,
                                 const char* suffix, const char* tag) {
    if (const char* why = planLoopCopy(cfg, L, lc)) return why;
    if (!cloneLoopRegion(cfg, lc, CloneHeader::FreshPhis, suffix, minter, tag))
        return "the cloner refused the region";
    BasicBlock* hdr = L->header->irBlock;
    BasicBlock* ph = lc.preheader->irBlock;
    const std::string base = std::string(hdr->label.c_str()) + suffix;
    // TEST heads the copy: it holds the copy's header phis and the count of trips left, and
    // leaves for the loop when none is. So what the loop starts on is the copy's header phis
    // themselves, one value each -- handing it the latch's values instead keeps a phi and
    // its successor both live round the copy, a register and a move an iteration.
    // DONE is the loop's own entry block, so a hoist out of the loop still has a target.
    const NewCfgBlock test = cfgMakeBlock(cfg, (base + ".test").c_str());
    const NewCfgBlock done = cfgMakeBlock(cfg, (base + ".done").c_str());
    buildCloneHeaderPhis(cfg, lc, test.ir, ph, lc.cloneLatch, tag);

    const VReg left0 = minter.mint(8, false), left = minter.mint(8, false), leftNext = minter.mint(8, false);
    ph->instructions.insert(ph->instructions.begin() +
                                static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(ph->instructions)),
                            Instr::mov_ri(left0, trips));
    test.ir->instructions.push_back(Instr::phi(left, {}));
    PhiFixup f;
    f.origin = "bounded-prefix-count";
    f.block = test.ir;
    f.idx = static_cast<int>(lc.headerPhis.size());
    f.edges.push_back({ph, left0});
    f.edges.push_back({lc.cloneLatch, leftNext});
    lc.fixups.push_back(std::move(f));
    test.ir->instructions.push_back(Instr::cmp_ri(left, 0));
    test.ir->instructions.push_back(Instr::je(done.ir));
    test.ir->instructions.push_back(Instr::jmp(lc.cloneHeader));
    done.ir->instructions.push_back(Instr::jmp(hdr));

    for (Instruction& in : ph->instructions)
        if (in.targetBlock == hdr) in.targetBlock = test.ir;
    for (Instruction& in : lc.cloneLatch->instructions)
        if (in.targetBlock == lc.cloneHeader) in.targetBlock = test.ir;
    lc.cloneHeader->instructions.insert(lc.cloneHeader->instructions.begin(), Instr::add_ri(leftNext, left, -1));
    // The loop is entered from DONE with the copy's header phis.
    for (PhiFixup& fix : lc.loopFix) {
        if (fix.block != hdr) continue;
        if (fix.idx < 0 || static_cast<size_t>(fix.idx) >= lc.headerPhis.size())
            throw std::logic_error("cloneAsBoundedPrefix: a header phi fixup past the header's phis");
        for (auto& e : fix.edges)
            if (e.first == ph) {
                e.first = done.ir;
                e.second = lc.map[lc.headerPhis[static_cast<size_t>(fix.idx)]];
            }
    }
    return nullptr;
}

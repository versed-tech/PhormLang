#include <transphorm/cfg/transforms/loop_deletion.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/affine_iv.h>            // evalConstCmpJcc
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/analyses/scev.h>
#include <transphorm/cfg/analyses/scev_expander.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>                  // cfgPredSlot
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>          // replaceVRegUse / collapseTrivialPhis / phi snapshot
#include <transphorm/cfg/transforms/loop_invariance.h>   // loopEntryPred

#include <algorithm>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// Exit-value replacement + dead-loop deletion.
// See loop_deletion.h for the contract. Both passes are PHORM_SCEV &&
// PHORM_LOOP_DELETE gated and run at the post-foldAddressModes SSA-pipeline slot.
// ============================================================================

namespace {

// The scalar evolution an entry point works from, with the loops analysed: null
// when PHORM_SCEV or the entry point's own `gate` is off, or for no function.
std::shared_ptr<ScalarEvolution> loopScev(CFG& cfg, AnalysisManager& am, bool gate) {
    static const bool scevOn = kScev.asBool();
    if (!scevOn || !gate || !cfg.function) return nullptr;
    am.getResult<LoopAnalysis>(cfg);
    return am.getResult<ScalarEvolutionAnalysis>(cfg);
}

// The single loop-exit target: the one distinct out-of-loop successor of any
// loop block. nullptr if the loop has zero or multiple distinct exits.
CFGBlock* singleExitBlockOf(LoopInfo* L) {
    CFGBlock* exit = nullptr;
    for (CFGBlock* b : L->blocks) {
        if (!b) continue;
        for (CFGBlock* s : b->successors) {
            if (L->contains(s)) continue;
            if (!exit) exit = s;
            else if (exit != s) return nullptr;   // > 1 distinct exit
        }
    }
    return exit;
}

// Control flow the loop OWNS -- a branch/jump or a bare compare. Its "side
// effect" flag is about rflags / control, both of which vanish when the loop is
// deleted; it carries no memory or data effect. (At this pipeline slot compares
// and branches are still separate ops -- CMP fusion is later -- so an unknown
// fused form would fall through to the hasSideEffects reject below, i.e. it stays
// conservative.)
bool isLoopControlOp(const Instruction& in) {
    return isJumpOp(in.op) || in.op == Op::CMP_RR || in.op == Op::CMP_RI;
}

// The loop performs NO observable effect: every instruction is a PHI, pure
// control flow, or a side-effect-free value def. ANY store / call / DROP /
// mem-intrinsic / trapping op (all hasSideEffects, none of them control ops)
// blocks deletion. Sound by construction: an unrecognized op is not exempted, so
// it either isPure (safe) or trips hasSideEffects (rejected).
bool loopBodyHasNoSideEffects(LoopInfo* L) {
    for (CFGBlock* b : L->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) continue;
            if (isLoopControlOp(in)) continue;
            if (InstrAccess::hasSideEffects(in.op)) return false;
        }
    }
    return true;
}

} // namespace

void collectLoopDefs(LoopInfo* L, std::unordered_set<VReg>& defs) {
    for (CFGBlock* b : L->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defs.insert(d);
            VReg xd = InstrAccess::getXmmDef(in);
            if (xd != NO_REG) defs.insert(xd);
        }
    }
}

// True if any vreg in `defs` (defined inside L) is USED outside L -- a live-out
// value the loop must keep computing. A phi outside L counts on EVERY incoming
// edge, not only the edges leaving L: the IR is not in LCSSA form, so a loop value
// can travel through a block outside the loop into a later phi. The region-clone
// unroller makes exactly that -- its remainder entry `rj.rem` passes the unrolled
// loop's final value to the exit phi -- and checking loop edges only would let
// dead-loop deletion strip that loop and leave the phi reading an undefined value.
// An input that is not a loop def cannot
// match `defs`, so reading every input over-counts nothing.
bool anyDefUsedOutsideLoop(const MentionIndex& mentions, LoopInfo* L, const std::unordered_set<VReg>& defs) {
    const VRegList named(defs.begin(), defs.end());
    const std::unordered_set<const CFGBlock*> inL(L->blocks.begin(), L->blocks.end());
    VRegList uses;
    for (CFGBlock* b : mentions.blocksNaming(named)) {
        if (!b || !b->irBlock || inL.count(b)) continue;   // only OUTSIDE the loop
        for (auto& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                for (VReg v : in.callArgs)
                    if (v != NO_REG && defs.count(v)) return true;
                continue;
            }
            uses.clear();
            InstrAccess::getUses(in, uses);
            for (VReg u : uses) if (defs.count(u)) return true;
            uses.clear();
            InstrAccess::getXmmUses(in, uses);
            for (VReg u : uses) if (defs.count(u)) return true;
        }
    }
    return false;
}

// The register that holds, on the edge leaving L from `E`, the value SCEV's closed form for
// header phi `hin` describes (getAccumulatorExitValue's `ofLatchValue`): the phi's latch-side
// input, which that edge carries only when it leaves from the latch; or the phi itself, live
// on the exit edge wherever the test sits. NO_REG where the edge does not carry it.
static VReg accumulatorOnExit(LoopInfo* L, const CFGBlock* E, const Instruction& hin, bool ofLatchValue) {
    if (!ofLatchValue) return hin.rd;
    if (L->backEdgeSources.size() != 1) return NO_REG;
    const CFGBlock* latch = L->backEdgeSources[0];
    if (E != latch) return NO_REG;
    for (size_t p = 0; p < L->header->predecessors.size() && p < hin.callArgs.size(); ++p)
        if (L->header->predecessors[p] == latch) return hin.callArgs[p];
    return NO_REG;
}

// Whether header phi `hin` feeds nothing in L but its own update: every in-loop reader of the
// phi, and of what is computed from it, is register arithmetic with a result, down to the
// phi's latch value. Then a closed form for its exit value leaves the whole chain dead (and
// the loop with it when nothing else is live). An accumulator the loop also reads -- an
// address, an index, a compare -- stays computed whatever its exit value is replaced by, so
// a closed form there only adds its multiply ahead of the loop.
static bool accumulatorFeedsOnlyItself(LoopInfo* L, const Instruction& hin) {
    std::unordered_set<VReg> chain{ hin.rd };
    VRegList uses;
    for (bool more = true; more;) {
        more = false;
        for (CFGBlock* b : L->blocks) {
            if (!b || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                if (&in == &hin) continue;
                bool reads = false;
                if (in.op == OpRegistry::PHI) {
                    for (VReg v : in.callArgs) reads = reads || chain.count(v);
                } else {
                    uses.clear();
                    InstrAccess::getUses(in, uses);
                    InstrAccess::getXmmUses(in, uses);
                    for (VReg u : uses) reads = reads || chain.count(u);
                }
                if (!reads) continue;
                const VReg d = InstrAccess::getDef(in);
                if (d != NO_REG && chain.count(d)) continue;
                if (in.op == OpRegistry::PHI || d == NO_REG || InstrAccess::hasSideEffects(in.op)) return false;
                chain.insert(d);
                more = true;
            }
        }
    }
    return true;
}

const Scev* closedAccumulatorOnExit(ScalarEvolution& sev, LoopInfo* L, const Instruction& hin,
                                    const CFGBlock* E, bool enteredOnly, VReg& carried,
                                    const char*& why) {
    carried = NO_REG;
    why = nullptr;
    bool ofLatchValue = false;
    const Scev* val = sev.getAccumulatorExitValue(L, hin.rd, enteredOnly, ofLatchValue);
    if (!val) return nullptr;
    carried = accumulatorOnExit(L, E, hin, ofLatchValue);
    if (carried == NO_REG) {
        why = "the closed form is of the latch value, which this exit edge does not carry";
        return nullptr;
    }
    if (!accumulatorFeedsOnlyItself(L, hin)) {
        why = "the loop reads the accumulator itself";
        return nullptr;
    }
    return val;
}

size_t rewriteLoopExitValues(CFG& cfg, AnalysisManager& am) {
    static const bool loopDeleteOn = kLoopDelete.asBool();
    auto sev = loopScev(cfg, am, loopDeleteOn);
    if (!sev) return 0;
    // Who names an IV after its loop, for every loop's query and rewrite, built at the first
    // query (most functions reach none) and kept current after: each expansion's blocks are
    // noted, each rename added.
    std::optional<MentionIndex> mentionsBuilt;
    auto mentions = [&]() -> MentionIndex& {
        if (!mentionsBuilt) mentionsBuilt.emplace(cfg);
        return *mentionsBuilt;
    };

    // Collect plans query-only (do NOT mutate the IR while querying SCEV).
    struct Plan { LoopInfo* L; VReg iv; const Scev* value; CFGBlock* preheader; };
    std::vector<Plan> plans;
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->header) continue;
        ScalarEvolution::ScevExitValue ev = sev->getExitValue(L);
        if (!ev.value || ev.iv == NO_REG) continue;
        // A CONSTANT exit value is sound regardless of entry (trip clamps to 0);
        // a SYMBOLIC one is the entered value only, so require an entry proof.
        const bool isConst = ScalarEvolution::isConstant(ev.value);
        if (!isConst && !sev->isProvablyEntered(L)) continue;
        CFGBlock* pre = loopEntryPred(L);
        if (!pre || !pre->irBlock) continue;
        CFGBlock* exit = singleExitBlockOf(L);
        if (!exit) continue;
        // The materialized value must be UNIFORM at every post-loop use and
        // dominate it. Require the exit to be reached only from inside the loop
        // (single loop predecessor) -- a guard->exit merge would make the IV's
        // post-loop value path-dependent (init on the skip edge vs the exit value
        // on the taken edge). Conservative skip otherwise.
        if (exit->predecessors.size() != 1 || !L->contains(exit->predecessors[0])) continue;
        // Something to rewrite?
        std::unordered_set<VReg> one{ ev.iv };
        if (!anyDefUsedOutsideLoop(mentions(), L, one)) continue;
        plans.push_back({ L, ev.iv, ev.value, pre });
    }

    // Accumulators (`sum += i`): a second closed form per loop, whose exit value
    // is triangular rather than linear. Collected separately because getExitValue
    // answers for the counted IV only, but fed through the SAME plan list so
    // every guard above -- entry proof, single-predecessor exit, used-outside-loop
    // -- applies unchanged.
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        auto skip = [&](const char* why) {
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("ExitVal", "%s acc loop@%s: %s\n",
                    cfg.function->name.c_str(), blockId(L->header).c_str(), why);
        };
        if (!L->header || !L->header->irBlock) continue;
        CFGBlock* pre = loopEntryPred(L);
        if (!pre || !pre->irBlock) { skip("no unique non-loop pred"); continue; }
        CFGBlock* exit = singleExitBlockOf(L);
        if (!exit) { skip("no single exit block"); continue; }
        if (exit->predecessors.size() != 1 || !L->contains(exit->predecessors[0])) {
            // Report what the closed form WOULD have been before bailing. The
            // skip alone says only "wrong CFG shape" and hides whether the
            // accumulator is even reducible -- which is the fact that decides
            // whether a per-edge rewrite would be worth building.
            if (cfgDebugActive())
                for (const Instruction& hin : L->header->irBlock->instructions) {
                    if (hin.op != OpRegistry::PHI || hin.rd == NO_REG) continue;
                    bool ofLatchValue = false;
                    const Scev* v = sev->getAccumulatorExitValue(L, hin.rd, /*enteredOnly=*/false, ofLatchValue);
                    CFG_DEBUG_PRINT("ExitVal", "%s   header phi v%d: acc exit value %s%s\n",
                        cfg.function->name.c_str(), (int)hin.rd.num(),
                        v ? sev->str(v).c_str() : "<none>",
                        !v ? "" : ofLatchValue ? " (of its latch value)" : " (of the phi)");
                }
            skip("exit block is a merge"); continue;
        }
        // No entry check here: getAccumulatorExitValue applies the one that fits
        // the count it actually used (an equality-exit count is entry-independent,
        // the ordered symbolic count is not).
        for (const Instruction& in : L->header->irBlock->instructions) {
            if (in.op != OpRegistry::PHI || in.rd == NO_REG) continue;
            VReg carried = NO_REG;
            const char* why = nullptr;
            const Scev* val = closedAccumulatorOnExit(*sev, L, in, exit->predecessors[0],
                                                      /*enteredOnly=*/false, carried, why);
            if (!val) { if (why) skip(why); continue; }
            std::unordered_set<VReg> one{ carried };
            if (!anyDefUsedOutsideLoop(mentions(), L, one)) { skip("accumulator not live-out"); continue; }
            plans.push_back({ L, carried, val, pre });
        }
    }
    if (plans.empty()) return 0;

    // Apply: materialize each closed form in the preheader (dominates the whole
    // loop and its single-pred exit -> every post-loop use), then rewrite the
    // post-loop uses of the IV to it. ScevExpander is the SCEV-analysis window's
    // materializer (construct / expand / apply, discard before further IR change).
    ScevExpander exp(cfg, *sev, am);
    size_t changed = 0;
    size_t noted = 0;   // exp.writtenBlocks() already noted
    for (Plan& p : plans) {
        VReg newv = exp.expand(p.value, p.preheader);
        // Every block the expansion wrote (a recurrence's header and latch too): it may name
        // an earlier plan's IV. An entry a write, so each block is noted once.
        {
            std::unordered_set<const CFGBlock*> inRange;
            for (const auto& w = exp.writtenBlocks(); noted < w.size(); ++noted)
                if (inRange.insert(w[noted]).second) mentions().noteBlock(w[noted]);
        }
        if (newv == NO_REG || newv == p.iv) continue;
        size_t n = 0;
        const std::unordered_set<const CFGBlock*> inL(p.L->blocks.begin(), p.L->blocks.end());
        for (CFGBlock* b : mentions().blocksOf(p.iv)) {
            if (!b || !b->irBlock || inL.count(b)) continue;   // outside the loop only
            size_t inB = 0;
            for (auto& in : b->irBlock->instructions)
                inB += replaceVRegUse(in, p.iv, newv);
            if (inB) mentions().add(b, newv);
            n += inB;
        }
        if (n) {
            ++changed;
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("ExitVal",
                    "%s loop@%s: replaced %zu post-loop use(s) of v%d with v%d (%s)\n",
                    cfg.function->name.c_str(), blockId(p.L->header).c_str(),
                    n, (int)p.iv.num(), (int)newv.num(), sev->str(p.value).c_str());
        }
    }
    return changed;
}

// On a MULTI-exit counted loop's COUNTED exit
// edge, rewrite the merge phi's incoming value from the loop-carried IV to the
// closed-form exit value. On strfind's inner `while (j < nlen && h[i+j]==n[j])`,
// leaving via `j < nlen` failing means `j == nlen` (getCountedExitValue), so the
// `while.exit` phi's arg on that completion edge -- the loop-carried `j+1` -- is
// rewritten to `nlen`. VALUE-PRESERVING (iv == bound on that edge), so correctness
// holds with the flag on or off; the point is to make the completion edge carry a
// KNOWN value so the downstream `cmp merge, nlen` can fold per edge.
// Distinct from rewriteLoopExitValues (single-exit, GLOBAL post-loop use
// replacement): this is a PER-EDGE phi-arg rewrite. Gated PHORM_MULTIEXIT_EXITVALS.
size_t rewriteCountedExitValues(CFG& cfg, AnalysisManager& am) {
    static const bool multiexitOn = kMultiexitExitvals.asBool();
    auto sev = loopScev(cfg, am, multiexitOn);
    if (!sev) return 0;
    const bool DBG = cfgDebugActive();

    // Collect query-only (do NOT mutate the IR while querying SCEV).
    struct Plan { LoopInfo* L; VReg iv; const Scev* value; CFGBlock* pre;
                  CFGBlock* E; CFGBlock* M; size_t argIdx; size_t phiIdx; };
    std::vector<Plan> plans;
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->header) continue;
        ScalarEvolution::ScevExitValue ev = sev->getCountedExitValue(L);
        if (!ev.value || ev.iv == NO_REG || !ev.exitingBlock) continue;
        CFGBlock* E = ev.exitingBlock;   // the counted exit's block
        // M = E's UNIQUE out-of-loop successor (the counted Jcc's exit target).
        CFGBlock* M = nullptr; bool ambiguous = false;
        for (CFGBlock* s : E->successors)
            if (!L->contains(s)) { if (M) { ambiguous = true; break; } M = s; }
        if (ambiguous || !M || !M->irBlock) continue;
        CFGBlock* pre = loopEntryPred(L);   // materialization site (dominates E->M)
        if (!pre || !pre->irBlock) continue;
        // The arg index of the E->M edge among M's predecessors (PHI args are
        // positional against M->predecessors).
        const int slot = cfgPredSlot(M, E);
        if (slot < 0) continue;
        const size_t argIdx = static_cast<size_t>(slot);
        // A phi in M whose arg on the E edge IS the loop-carried IV (== the exit
        // value on this edge). That is the arg we make a known value.
        for (size_t i = 0; i < M->irBlock->instructions.size(); ++i) {
            Instruction& in = M->irBlock->instructions[i];
            if (in.op != OpRegistry::PHI) continue;
            if (argIdx >= in.callArgs.size() || in.callArgs[argIdx] != ev.iv) continue;
            plans.push_back({ L, ev.iv, ev.value, pre, E, M, argIdx, i });
            break;   // the IV merge phi
        }
    }
    if (plans.empty()) return 0;

    // Materialize each closed form at the preheader (dominates the E->M edge), then
    // rewrite the phi arg. ScevExpander is the analysis-window materializer.
    ScevExpander exp(cfg, *sev, am);
    size_t changed = 0;
    for (Plan& p : plans) {
        VReg newv = exp.expand(p.value, p.pre);
        if (newv == NO_REG || newv == p.iv) continue;
        Instruction& phi = p.M->irBlock->instructions[p.phiIdx];   // pre unchanged by expand
        if (phi.op != OpRegistry::PHI || p.argIdx >= phi.callArgs.size() ||
            phi.callArgs[p.argIdx] != p.iv) continue;               // defensive: shape moved
        phi.callArgs[p.argIdx] = newv;
        ++changed;
        if (DBG) CFG_DEBUG_PRINT("CountedExitRewrite",
            "%s loop@%s: %s phi arg[%zu] (edge from %s) v%d -> v%d (%s)\n",
            cfg.function->name.c_str(), blockId(p.L->header).c_str(),
            blockId(p.M).c_str(), p.argIdx, blockId(p.E).c_str(),
            (int)p.iv.num(), (int)newv.num(), sev->str(p.value).c_str());
    }
    return changed;
}

// The ACCUMULATOR closed form on a MERGE exit.
//
// rewriteLoopExitValues replaces post-loop uses GLOBALLY, which needs one value
// reaching them all, so it skips a guarded loop whose exit merges the
// never-entered path (accumulator == init) with the exited one (== closed form).
// That path-dependence is exactly what the merge PHI already expresses, so take
// the per-edge route instead -- the same shape rewriteCountedExitValues uses --
// and rewrite only the phi argument on the loop-EXIT edge.
//
// This is also why the query runs with enteredOnly: the ordered symbolic count
// is an assuming-entered count, and on the loop-exit edge the loop provably ran.
// On the skip edge the rewritten argument is never selected, so no entry proof
// is needed -- so `nested_ct`, whose bound is a runtime parameter that could be
// <= 0, qualifies.
//
// Materialization goes in the PREHEADER: not executed on the skip path, and it
// dominates the loop-exit edge.
size_t rewriteAccumulatorExitValuesOnEdge(CFG& cfg, AnalysisManager& am) {
    static const bool loopDeleteOn = kLoopDelete.asBool();
    auto sev = loopScev(cfg, am, loopDeleteOn);
    if (!sev) return 0;
    const bool DBG = cfgDebugActive();

    struct Plan { LoopInfo* L; VReg acc; const Scev* value; CFGBlock* pre;
                  CFGBlock* E; CFGBlock* M; size_t argIdx; size_t phiIdx; };
    std::vector<Plan> plans;

    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        auto skip = [&](const char* why) {
            if (DBG) CFG_DEBUG_PRINT("ExitVal", "%s accEdge loop@%s: %s\n",
                cfg.function->name.c_str(), blockId(L->header).c_str(), why);
        };
        if (!L->header || !L->header->irBlock) continue;
        CFGBlock* pre = loopEntryPred(L);
        if (!pre || !pre->irBlock) { skip("no unique non-loop pred"); continue; }
        CFGBlock* M = singleExitBlockOf(L);
        if (!M || !M->irBlock) { skip("no single exit block"); continue; }
        if (M->predecessors.size() < 2) { skip("exit not a merge (global path owns it)"); continue; }

        CFGBlock* E = nullptr; bool ambiguous = false; size_t argIdx = 0;
        for (size_t p = 0; p < M->predecessors.size(); ++p) {
            if (!L->contains(M->predecessors[p])) continue;
            if (E) { ambiguous = true; break; }
            E = M->predecessors[p];
            argIdx = p;
        }
        if (ambiguous || !E) { skip("ambiguous/absent in-loop exit pred"); continue; }

        for (const Instruction& hin : L->header->irBlock->instructions) {
            if (hin.op != OpRegistry::PHI || hin.rd == NO_REG) continue;
            // The exit phi's argument on the loop edge is the value live at that point;
            // which register the closed form describes is SCEV's to say (accumulatorOnExit).
            VReg carried = NO_REG;
            const char* why = nullptr;
            const Scev* val = closedAccumulatorOnExit(*sev, L, hin, E, /*enteredOnly=*/true, carried, why);
            if (!val) { if (why) skip(why); continue; }

            bool matched = false;
            for (size_t i = 0; i < M->irBlock->instructions.size(); ++i) {
                Instruction& mp = M->irBlock->instructions[i];
                if (mp.op != OpRegistry::PHI) continue;
                if (argIdx >= mp.callArgs.size() || mp.callArgs[argIdx] != carried) continue;
                plans.push_back({ L, mp.callArgs[argIdx], val, pre, E, M, argIdx, i });
                matched = true;
                break;
            }
            if (!matched) skip("no exit phi carrying the accumulator on the loop edge");
        }
    }
    if (plans.empty()) return 0;

    ScevExpander exp(cfg, *sev, am);
    size_t changed = 0;
    for (Plan& p : plans) {
        VReg newv = exp.expand(p.value, p.pre);
        if (newv == NO_REG || newv == p.acc) continue;
        Instruction& phi = p.M->irBlock->instructions[p.phiIdx];
        if (phi.op != OpRegistry::PHI || p.argIdx >= phi.callArgs.size() ||
            phi.callArgs[p.argIdx] != p.acc) continue;      // defensive: shape moved
        phi.callArgs[p.argIdx] = newv;
        ++changed;
        if (DBG) CFG_DEBUG_PRINT("ExitVal",
            "%s loop@%s: MERGE-exit acc phi arg[%zu] (edge from %s) v%d -> v%d (%s)\n",
            cfg.function->name.c_str(), blockId(p.L->header).c_str(),
            p.argIdx, blockId(p.E).c_str(), (int)p.acc.num(), (int)newv.num(),
            sev->str(p.value).c_str());
    }
    return changed;
}

// The end of a loop edit whose jumps are already rewritten. `caps` holds every phi's inputs
// from before the edges change, `collapse` the blocks whose phis the edit may have left trivial.
static void settleLoopEdit(CFG& cfg, const std::vector<PhiArgsByPred>& caps,
                           const std::vector<CFGBlock*>& collapse) {
    // 3. Rebuild edges, recompute reachability, clear orphaned (loop) blocks.
    const std::unordered_set<CFGBlock*> reach = cfgPruneUnreachable(cfg);

    // 4. Rebuild each surviving phi's callArgs to the (possibly reordered / fewer)
    //    predecessor list from the snapshot.
    cfgRealignPhis(caps, [&](CFGBlock* b) { return reach.count(b) != 0; });

    // 4.5 Collapse trivial phis the rewire produced -- an exit LCSSA phi now fed
    //     only by `pre` reduces to that single value. cfg_edit.h carries why this
    //     is required rather than tidy (it is VERIFY noise at coloring time).
    {
        std::vector<CFGBlock*> live;
        for (CFGBlock* b : collapse)
            if (reach.count(b)) live.push_back(b);
        MentionIndex mentions(cfg);
        collapseTrivialPhis(cfg, live, mentions);
    }

    // 5. Keep every cleared block well-formed for BlockLayout.
    cfgTerminateCleared(cfg, reach);
}

size_t deleteDeadLoops(CFG& cfg, AnalysisManager& am) {
    static const bool loopDeleteOn = kLoopDelete.asBool();
    auto sev = loopScev(cfg, am, loopDeleteOn);
    if (!sev) return 0;

    // The live-out queries below, built at the first (nothing edits until after them): most
    // functions reach no query, and an index built for none costs a scan of the function.
    std::optional<MentionIndex> liveOutIndex;

    // Collect deletable loops query-only, then rewire all + one CFG rebuild.
    // `exitPredInLoop` is the exit block's predecessor INSIDE the loop (the block
    // whose loop-exit edge `pre->exit` replaces); the exit's phis inherit their
    // value on the new `pre` edge from it (else the rewired edge would carry a
    // NO_REG -- a degenerate phi that survives to post-coloring as VERIFY noise).
    // `stripHeader` picks which of the two rewires below makes the loop not run.
    struct Del { LoopInfo* L; CFGBlock* pre; CFGBlock* exit; CFGBlock* exitPredInLoop;
                 bool stripHeader; };
    std::vector<Del> dels;
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->header || !L->header->irBlock) continue;
        if (!L->children.empty()) continue;                 // innermost only (v1)
        if (!sev->isCountedLoop(L)) continue;               // provably TERMINATES
        if (!loopBodyHasNoSideEffects(L)) continue;         // no observable effect
        std::unordered_set<VReg> defs;
        collectLoopDefs(L, defs);
        if (!liveOutIndex) liveOutIndex.emplace(cfg);
        if (anyDefUsedOutsideLoop(*liveOutIndex, L, defs)) continue;  // a live-out -> keep
        CFGBlock* pre = loopEntryPred(L);
        if (!pre || !pre->irBlock || pre->irBlock->instructions.empty()) continue;
        CFGBlock* exit = singleExitBlockOf(L);
        if (!exit || !exit->irBlock) continue;
        // Two ways to make the loop not execute, chosen by how the preheader
        // reaches the header:
        //   * an unconditional jmp -> retarget it straight to the exit, and the
        //     loop's blocks fall out as unreachable.
        //   * a CONDITIONAL branch -- a rotated loop's guard, which has to SURVIVE,
        //     because the value reaching the exit differs between the skipped and
        //     the ran path -- -> leave the branch alone and strip the HEADER to a
        //     jmp to the exit, so the guarded edge reaches the exit through an
        //     empty block. Retargeting the guard instead would give the preheader
        //     TWO edges to the exit, which a phi has no way to express.
        // Asked of the preheader's SUCCESSORS, not its last jump: a rotated loop's guard
        // (`jge exit ; jmp header`) ENDS in a jmp to the header too, and retargeting that jmp
        // would leave `jge exit ; jmp exit` -- two edges into the exit (the strict-SSA verifier's
        // parallel-edge).
        bool stripHeader = false;
        Instruction& term = pre->irBlock->instructions.back();
        if (pre->successors.size() != 1 || term.op != Op::X86_JMP || term.targetBlock != L->header->irBlock) {
            bool entersHeader = false;
            for (CFGBlock* s : pre->successors) if (s == L->header) entersHeader = true;
            if (!entersHeader) continue;          // not a shape we can rewire
            stripHeader = true;
        }
        // The loop-side predecessor of the exit (edges still intact here): exactly
        // one for a single-exit loop -- the block whose exit edge pre->exit takes over.
        CFGBlock* exitPredInLoop = nullptr;
        for (CFGBlock* p : exit->predecessors) {
            if (!L->contains(p)) continue;
            if (exitPredInLoop) { exitPredInLoop = nullptr; break; }   // >1 -> bail
            exitPredInLoop = p;
        }
        if (!exitPredInLoop) continue;
        dels.push_back({ L, pre, exit, exitPredInLoop, stripHeader });
    }
    if (dels.empty()) return 0;

    // ---- CFG surgery (the eliminateLoopGuards pattern; see docs) ----
    // 1. Make the loop not execute. Either the preheader's jmp goes header ->
    //    exit (the loop blocks are then reachable only via their own back edge --
    //    a detached cycle -- and the reachability sweep below drops them), or the
    //    header itself is stripped to a jmp to the exit, which keeps the guard's
    //    two edges distinct and leaves the REST of the loop detached the same way.
    for (Del& d : dels) {
        if (d.stripHeader) {
            auto& hins = d.L->header->irBlock->instructions;
            hins.clear();
            hins.push_back(Instr::jmp(d.exit->irBlock));
        } else {
            Instruction& term = d.pre->irBlock->instructions.back();
            term.targetBlock = d.exit->irBlock;
        }
    }

    // 2. Snapshot every phi's (predecessor -> incoming value) BEFORE edges change,
    //    while callArgs are still parallel to predecessors.
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);

    // 2b. The rewired edge into the exit inherits its phi values from the loop-exit
    //     predecessor it replaces, so the exit phis stay well-defined once the
    //     loop's blocks are dropped (otherwise the new edge carries NO_REG). Which
    //     block that edge now comes FROM is the one thing the two rewires differ
    //     in: the preheader when it was retargeted, the header when it was
    //     stripped (a no-op when the header IS the loop-exit predecessor, as it is
    //     for a single-block rotated loop).
    for (Del& d : dels)
        for (PhiArgsByPred& c : caps)
            if (c.blk == d.exit) {
                auto it = c.in.find(d.exitPredInLoop);
                c.in[d.stripHeader ? d.L->header : d.pre] =
                    (it != c.in.end()) ? it->second : NO_REG;
            }

    // 3-5. The edges, the blocks the edit orphaned and the exits' phis.
    std::vector<CFGBlock*> exits;
    for (const Del& d : dels) exits.push_back(d.exit);
    settleLoopEdit(cfg, caps, exits);

    if (cfgDebugActive()) {
        size_t stripped = 0;
        for (const Del& d : dels) if (d.stripHeader) ++stripped;
        // Split by rewire: a `strip` is a loop reached through a GUARD, which the
        // preheader-retarget form cannot express -- so this counter is what says
        // whether the guarded path is doing anything on a given program.
        CFG_DEBUG_PRINT("DeadLoop", "%s: deleted %zu dead loop(s) (%zu retarget, %zu strip)\n",
                        cfg.function->name.c_str(), dels.size(),
                        dels.size() - stripped, stripped);
    }
    return dels.size();
}

static Flag kBreakBackEdge{"break-back-edge", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "drop the back edge of a loop whose latch test leaves on the first iteration, whatever the loop holds. Default ON"};

// Whether `latch`, ending `cmp ; jcc ; jmp` with one of the two going to L's header, leaves L
// the first time it runs. `exit` is then where it goes. Iteration 0 is the only one to ask
// about: the latch runs at most once an iteration, and a second needs the edge in question.
static bool latchLeavesFirstTime(ScalarEvolution& sev, LoopInfo* L, const CFGBlock* latch, BasicBlock*& exit) {
    if (!latch || !latch->irBlock) return false;
    const auto& in = latch->irBlock->instructions;
    const size_t n = in.size();
    if (n < 3) return false;
    const Instruction& cmp = in[n - 3];
    const Instruction& jcc = in[n - 2];
    const Instruction& jmp = in[n - 1];
    if (jmp.op != Op::X86_JMP || !isCondJumpOp(jcc.op) || !jmp.targetBlock || !jcc.targetBlock) return false;
    if (cmp.op != Op::CMP_RI && cmp.op != Op::CMP_RR) return false;
    const BasicBlock* header = L->header->irBlock;
    if ((jcc.targetBlock == header) == (jmp.targetBlock == header)) return false;
    auto firstValue = [&](VReg v, int64_t& out) {
        const Scev* s = sev.atIteration(sev.getSCEV(v), L, sev.constantExpr(0));
        if (!ScalarEvolution::isConstant(s)) return false;
        out = s->constVal;
        return true;
    };
    int64_t a = 0, b = cmp.imm;
    if (!firstValue(cmp.rs1, a)) return false;
    if (cmp.op == Op::CMP_RR && !firstValue(cmp.rs2, b)) return false;
    bool taken = false;
    if (!evalConstCmpJcc(jcc.op, a, b, cmp.size, taken)) return false;
    exit = taken ? jcc.targetBlock : jmp.targetBlock;
    return exit != header;
}

size_t breakUntakenBackEdges(CFG& cfg, AnalysisManager& am) {
    static const bool on = kBreakBackEdge.asBool();
    auto sev = loopScev(cfg, am, on);
    if (!sev) return 0;

    // Every loop is decided before any is edited: the answers describe the CFG as it stands.
    struct Break { CFGBlock* header; CFGBlock* latch; BasicBlock* exit; };
    std::vector<Break> breaks;
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->header || !L->header->irBlock || L->backEdgeSources.size() != 1) continue;
        BasicBlock* exit = nullptr;
        if (latchLeavesFirstTime(*sev, L, L->backEdgeSources[0], exit))
            breaks.push_back({ L->header, L->backEdgeSources[0], exit });
    }
    if (breaks.empty()) return 0;

    const std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);
    std::vector<CFGBlock*> headers;
    for (const Break& b : breaks) {
        auto& in = b.latch->irBlock->instructions;
        in.resize(in.size() - 2);   // the compare is left for DCE
        in.push_back(Instr::jmp(b.exit));
        headers.push_back(b.header);
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("BreakBackEdge", "%s: loop@%s runs once, back edge from %s dropped\n",
                            cfg.function->name.c_str(), blockId(b.header).c_str(), blockId(b.latch).c_str());
    }
    settleLoopEdit(cfg, caps, headers);
    return breaks.size();
}

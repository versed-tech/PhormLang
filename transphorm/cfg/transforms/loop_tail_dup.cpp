#include <transphorm/cfg/transforms/loop_tail_dup.h>

#include <inphorm/ir_ops.h>   // Op

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgMakeBlock / cfgRetargetEdges

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// ----------------------------------------------------------------------------
// Trace plumbing (PHORM_LOOP_TAIL_DUP_TRACE) -- mirrors the per-rejection
// loop_reverse / unroll-recognize trace pattern. Each bail string names the
// precondition that failed.
// ----------------------------------------------------------------------------
static bool ltdTrace() {
    static const bool v = kLoopTailDupTrace.asBool();
    return v;
}

static bool ltdDisabled() {
    static const bool v = kNoLoopTailDup.asBool();
    return v;
}

// Walk a single-successor chain starting at `head` until reaching a branching
// block (multi-successor terminator -- the latch) or a length cap. The
// resulting vector ends at the branching block (inclusive) so the back-edge
// terminator is included for cloning. Returns empty if `head` itself isn't
// suitable.
static std::vector<CFGBlock*> walkChainFrom(CFGBlock* head, size_t maxLen) {
    std::vector<CFGBlock*> chain;
    CFGBlock* cur = head;
    std::unordered_set<CFGBlock*> seen;
    while (cur && chain.size() < maxLen) {
        if (seen.count(cur)) break;
        seen.insert(cur);
        if (!cur->irBlock) break;
        chain.push_back(cur);
        if (cur->successors.size() > 1) break;  // latch reached
        if (cur->successors.size() != 1) break;
        cur = cur->successors[0];
    }
    return chain;
}

// Sum instruction count across a chain (defensive cap on dup cost).
static size_t chainInstrCount(const std::vector<CFGBlock*>& chain) {
    size_t total = 0;
    for (CFGBlock* B : chain) {
        if (!B->irBlock) return SIZE_MAX;
        total += B->irBlock->instructions.size();
    }
    return total;
}

// (dominance queries route through DominanceAnalysis::dominates -- the single
// source of the dominance data; BitVector::test is OOB-safe so no size guard.)

// Per-loop candidate : the chain + the arm that will receive the clone (the
// OTHER arm keeps the original chain).
struct DupCandidate {
    CFGBlock* armToClone = nullptr;          // P1 -- this arm's jmp gets rewired to the clone
    CFGBlock* armKept = nullptr;             // P2 -- this arm continues to fall through the original
    std::vector<CFGBlock*> chain;            // [mergeHead, ..., latch]
};

// Recognize a candidate dup for loop `L`. Returns true if a viable candidate
// exists ; populates `out`. On reject, emits an `[LTD-REJ]` trace line when
// PHORM_LOOP_TAIL_DUP_TRACE is set.
static bool recognize(LoopInfo* L, DupCandidate& out) {
    auto bail = [&](const char* why) -> bool {
        if (ltdTrace()) std::fprintf(stderr,
            "[LTD-REJ] loop@%s : %s\n",
            blockId(L ? L->header : nullptr).c_str(), why);
        return false;
    };

    if (!L || !L->header) return false;
    if (!L->children.empty()) return bail("not-innermost");
    if (L->backEdgeSources.size() != 1) return bail("multi-latch");

    CFGBlock* latch = L->backEdgeSources[0];

    // Walk up from the latch through single-pred blocks to find the merge
    // head. Stop at the loop header (the loop's own header should never be
    // part of the chain -- that produces clones reaching from outside the
    // loop, breaking dominance).
    CFGBlock* mergeHead = latch;
    for (int hop = 0; hop < 8; ++hop) {
        if (mergeHead->predecessors.size() != 1) break;
        CFGBlock* up = mergeHead->predecessors[0];
        if (!up || up == L->header) break;
        mergeHead = up;
    }

    if (mergeHead->predecessors.size() != 2) return bail("merge-preds!=2");

    // Build the chain from mergeHead down to latch (inclusive).
    std::vector<CFGBlock*> chain = walkChainFrom(mergeHead, /*maxLen=*/4);
    if (chain.empty() || chain.back() != latch) return bail("chain-end-not-latch");

    // Both arms must end in unconditional / conditional jump to mergeHead and
    // have mergeHead as their sole successor. (A pred with multiple successors
    // would have a fan-out into mergeHead AND somewhere else -- duplicating
    // the merge would require also handling the fan-out, which is not done.)
    CFGBlock* P1 = mergeHead->predecessors[0];
    CFGBlock* P2 = mergeHead->predecessors[1];
    auto checkArm = [&](CFGBlock* P) -> bool {
        if (!P || !P->irBlock) return false;
        if (P->successors.size() != 1) return false;
        if (P->successors[0] != mergeHead) return false;
        auto& ins = P->irBlock->instructions;
        if (ins.empty()) return false;
        // The arm's terminator must target mergeHead. We accept any branch
        // shape (conditional + uncond pair, or pure jmp) ; what matters is
        // that EVERY edge out of P goes to mergeHead.
        return ins.back().op == Op::X86_JMP &&
               ins.back().targetBlock == mergeHead->irBlock;
    };
    if (!checkArm(P1)) return bail("arm0-not-jmp-only");
    if (!checkArm(P2)) return bail("arm1-not-jmp-only");

    // Both arms must be dominated by the loop header. An arm that bypasses
    // the header (inlined dead branch, exception edge) puts the resulting
    // clone outside the loop's dominator subtree -- breaks loop-internal
    // assumptions downstream (loop alignment, ext-TSP weighting).
    if (!DominanceAnalysis::dominates(L->header, P1)) return bail("arm0-not-dominated-by-header");
    if (!DominanceAnalysis::dominates(L->header, P2)) return bail("arm1-not-dominated-by-header");

    // Chain blocks must contain no DROP / non-pure-CALL / multi-target
    // dispatch.
    for (CFGBlock* B : chain) {
        for (auto& in : B->irBlock->instructions) {
            if (isNonClonableOp(in.op)) return bail("non-clonable-op-in-chain");
        }
    }

    // Size cap : LLVM's `TailDupPlacementThreshold` is 2 at -O2, 4 at -O3
    // counted against MachineInstrs. At Phorm's stage the chain often
    // includes phi-destruct copy MOVs left in the if.end / advance blocks
    // (post-SSA-destruction, post-copy-elim) plus the latch's CMP + Jcc +
    // JMP -- a canonical (if.end, advance, latch) chain runs 5..8 instr.
    // The dup grows code size by one chain's worth ; for inner loops this
    // pays back in 1-2 iterations.
    size_t total = chainInstrCount(chain);
    if (total == 0) return bail("empty-chain");
    if (total > 8) return bail("chain-too-big");

    // The chain's exit-edge successors (other than the loop header) must
    // have the latch as their sole in-loop pred. Multi-in-loop-pred exits
    // would carry extra preds whose pred-callArgs (in surviving phis) would
    // need rebalancing -- at this stage there are no phis, but we still
    // refuse defensively : multi-in-loop-pred exits are a sign of a more
    // complex CFG shape the v1 cost model isn't tuned for.
    for (CFGBlock* S : latch->successors) {
        if (S == L->header) continue;  // back-edge target
        for (CFGBlock* sp : S->predecessors) {
            if (sp == latch) continue;
            if (DominanceAnalysis::dominates(L->header, sp))
                return bail("latch-exit-has-other-in-loop-pred");
        }
    }

    // Choice of which arm to clone for : arm0, arbitrarily. BlockLayout's
    // strategy is not probed for the arm greedy/ext-TSP wouldn't have made
    // fall-through.
    out.armToClone = P1;
    out.armKept = P2;
    out.chain = std::move(chain);
    return true;
}

// Apply a recognized dup : clone the chain, retarget armToClone's jmp. Returns the
// clones' CFG blocks, in chain order.
static std::vector<CFGBlock*> applyDup(CFG& cfg, const DupCandidate& cand) {
    const auto& chain = cand.chain;

    // Clone every block in the chain. For a chain [A, B, C], we get
    // clones [A', B', C'] in the same order. Edges come from the IR branches at the next
    // rebuildEdges.
    std::vector<NewCfgBlock> clones;
    clones.reserve(chain.size());
    for (size_t i = 0; i < chain.size(); ++i) {
        std::string lbl = std::string(chain[i]->irBlock->label.c_str()) + ".dup";
        NewCfgBlock c = cfgMakeBlock(cfg, lbl.c_str());
        // Verbatim copy of the source's instructions. At this stage every reg is a physreg,
        // so both copies reference the same physregs -- values flow naturally on each arm.
        c.ir->instructions = chain[i]->irBlock->instructions;
        clones.push_back(c);
    }

    // Inter-clone retargeting : within the cloned chain, each clone i's
    // terminator that targets chain[i+1] must be rewired to target clone[i+1]
    // instead. The LAST clone's terminator(s) (back-edge to header, exit to
    // outside) stay pointing at the original successors.
    for (size_t i = 0; i + 1 < chain.size(); ++i)
        cfgRetargetEdges(*clones[i].ir, chain[i + 1]->irBlock, clones[i + 1].ir);

    // Rewire the donor arm's jmp from chain[0] (the merge head) to clone[0].
    // The OTHER arm keeps the original ; mergeHead now has a single
    // predecessor (the kept arm) and remains fully functional.
    cfgRetargetEdges(*cand.armToClone->irBlock, chain.front()->irBlock, clones.front().ir);
    std::vector<CFGBlock*> out;
    for (const NewCfgBlock& c : clones) out.push_back(c.cfgb);
    return out;
}

size_t duplicateLoopTails(CFG& cfg, AnalysisManager& am) {
    if (ltdDisabled()) return 0;
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2) return 0;

    // Need fresh CFG edges + dominance + loops.
    cfg.rebuildEdges();
    am.invalidate(ChangeKind::Cfg);
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    am.getResult<LoopAnalysis>(cfg);

    // Snapshot loop headers BEFORE any mutation -- LoopAnalysis is rebuilt
    // each time we invalidate. Match the original loops by header pointer
    // post-rebuild (stable identity).
    std::vector<CFGBlock*> originalHeaders;
    originalHeaders.reserve(cfg.loops.size());
    for (auto& Lp : cfg.loops)
        if (Lp && Lp->header) originalHeaders.push_back(Lp->header);

    // ROUNDS, one analysis rebuild each. A round recognizes every
    // header on its fresh analyses, then applies in header order. A recognition reads its
    // innermost loop's blocks, its header's dominance over the arms, and the predecessors
    // of its latch's successors (its FOOTPRINT); a dup writes its clones, its arm's jump
    // and the predecessors of its chain and of the chain's successors. Dominance between
    // untouched blocks survives a dup (a clone's paths are its chain's, renamed), so a
    // recognition whose footprint no earlier dup of the round touched is the one the
    // one-dup-at-a-time loop made; a header whose footprint was touched is recognized
    // again next round, as that loop would have seen it. The first header of a round
    // always runs, so every round makes progress.
    size_t applied = 0;
    std::vector<CFGBlock*> pending = originalHeaders;
    while (!pending.empty()) {
        // The FIRST loop in cfg.loops with each header, as the one-dup-at-a-time loop's
        // search found: one header can head several loops.
        std::unordered_map<CFGBlock*, LoopInfo*> loopOf;
        for (auto& Lp : cfg.loops)
            if (Lp && Lp->header) loopOf.emplace(Lp->header, Lp.get());
        struct Recognized { CFGBlock* hdr; LoopInfo* L; bool ok; DupCandidate cand; };
        std::vector<Recognized> round;
        for (CFGBlock* hdr : pending) {
            auto it = loopOf.find(hdr);
            if (it == loopOf.end()) continue;
            Recognized r{hdr, it->second, false, {}};
            r.ok = recognize(r.L, r.cand);
            round.push_back(std::move(r));
        }
        pending.clear();
        std::unordered_set<const CFGBlock*> touched;
        auto footprintTouched = [&](const LoopInfo* L) {
            for (CFGBlock* B : L->blocks)
                if (touched.count(B)) return true;
            for (CFGBlock* B : L->blocks)
                for (CFGBlock* S : B->successors)
                    if (touched.count(S)) return true;
            return false;
        };
        bool appliedThisRound = false;
        for (Recognized& r : round) {
            if (!touched.empty() && footprintTouched(r.L)) { pending.push_back(r.hdr); continue; }
            if (!r.ok) continue;
            const DupCandidate& cand = r.cand;

            const std::vector<CFGBlock*> clones = applyDup(cfg, cand);
            ++applied;
            appliedThisRound = true;
            // The chain's successors are still the old ones: applyDup edits only IR.
            for (CFGBlock* B : clones) touched.insert(B);
            touched.insert(cand.armToClone);
            for (CFGBlock* B : cand.chain) {
                touched.insert(B);
                for (CFGBlock* S : B->successors) touched.insert(S);
            }

            if (ltdTrace()) {
                std::fprintf(stderr,
                    "[LTD] fn=%s loop@%s : duped %zu-block chain "
                    "(arm=%s kept=%s)\n",
                    fn->name.c_str(), blockId(r.hdr).c_str(), cand.chain.size(),
                    blockId(cand.armToClone).c_str(),
                    blockId(cand.armKept).c_str());
            }

            // Only the clones and the retargeted arm have new jumps. A clone jumps to the
            // next clone or to a chain block's successor; the arm, to the first clone.
            {
                CFG_PASS_TIME("LoopTailDup::Edges");
                std::vector<CFGBlock*> changed = clones;
                changed.push_back(cand.armToClone);
                std::vector<CFGBlock*> targets = clones;
                for (CFGBlock* B : cand.chain)
                    targets.insert(targets.end(), B->successors.begin(), B->successors.end());
                cfg.rebuildEdgesOf(changed, targets);
            }
        }
        if (!appliedThisRound) {
            if (!pending.empty())
                throw std::logic_error("LoopTailDup: a round deferred headers but applied nothing");
            break;
        }
        // The dups added blocks and edges: the next round, and the caller, see them.
        am.invalidate(ChangeKind::Cfg);
        { CFG_PASS_TIME("LoopTailDup::Reach"); am.getResult<ReachabilityAnalysis>(cfg); }
        { CFG_PASS_TIME("LoopTailDup::Dom"); am.getResult<DominanceAnalysis>(cfg); }
        { CFG_PASS_TIME("LoopTailDup::Loops"); am.getResult<LoopAnalysis>(cfg); }
    }

    return applied;
}

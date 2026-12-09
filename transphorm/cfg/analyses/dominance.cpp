#include <transphorm/cfg/analyses/dominance.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/verify.h>

#include <algorithm>
#include <sstream>
#include <utility>


void DominanceAnalysis::run(CFG& cfg, AnalysisManager& /*am*/) {
    // TIMED: the most widely consumed analysis in the compiler (18 transforms read it),
    // run for every function, and the same algorithm as post-dominance, which is
    // superlinear in BLOCK COUNT.
    CFG_PASS_TIME("Dominance");
    CFG_DEBUG_FUNC("Dominance", cfg.function->name.c_str());
    if (!cfg.entry) return;

    size_t n = cfg.numBlocks();

    {
    CFG_PASS_TIME("Dominance::Init");
    for (auto& block : cfg.blocks) {
        block->idom = nullptr;
        block->domChildren.clear();
        // The not-in-the-tree sentinel (dominates nothing, dominated by nothing); the DFS
        // below overwrites it for every block it reaches. See cfg.h for the derivation --
        // (0, UINT32_MAX) would be the widest interval and mean the opposite.
        block->domPre  = 0;
        block->domPost = 0;
    }
    }

    // Immediate dominators via Cooper–Harvey–Kennedy ("A Simple, Fast Dominance
    // Algorithm", 2001): iterate idom directly over reverse-postorder, meeting
    // predecessors with the tree-walking `intersect`. Near-linear in practice, where a
    // dominator-set dataflow is O(passes*n^2/64) plus an O(n^3) immediate-dominator
    // extraction. Consumers then query `dominates()`, which reads the
    // dom-tree INTERVAL numbering assigned in one DFS below -- no dominator sets are
    // materialized at all.
    std::vector<CFGBlock*> rpo;
    { CFG_PASS_TIME("Dominance::Rpo"); rpo = cfg.reversePostOrder(); }   // entry first
    std::vector<int> rpoNum(n, -1);
    for (size_t i = 0; i < rpo.size(); ++i)
        rpoNum[rpo[i]->id] = static_cast<int>(i);

    // CHK idom table; entry is its own idom (sentinel), nullptr = undefined.
    std::vector<CFGBlock*> idomOf(n, nullptr);
    idomOf[cfg.entry->id] = cfg.entry;

    // meetSteps counts every pointer hop `intersect` takes. The fixpoint is ~85% of this
    // pass's cost and superlinear in BLOCK COUNT, and the two candidate factors --
    // sweeps, and the depth each meet walks -- want different fixes, so both are
    // counted rather than one being assumed. Reported once per function under
    // `cap-audit`; the counters are two increments on a path that already walks
    // pointers, and the report is outside the loops.
    long long meetSteps = 0;
    auto intersect = [&](CFGBlock* a, CFGBlock* b) -> CFGBlock* {
        while (a != b) {
            while (rpoNum[a->id] > rpoNum[b->id]) { a = idomOf[a->id]; ++meetSteps; }
            while (rpoNum[b->id] > rpoNum[a->id]) { b = idomOf[b->id]; ++meetSteps; }
        }
        return a;
    };

    int sweeps = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        ++sweeps;
        for (CFGBlock* b : rpo) {
            if (b == cfg.entry || !b->reachable) continue;
            CFGBlock* newIdom = nullptr;
            for (CFGBlock* p : b->predecessors) {
                if (!p->reachable || idomOf[p->id] == nullptr) continue;  // unprocessed
                newIdom = newIdom ? intersect(p, newIdom) : p;
            }
            if (newIdom && idomOf[b->id] != newIdom) {
                idomOf[b->id] = newIdom;
                changed = true;
            }
        }
    }
    cfgReportFixpoint("Dominance", cfg.function ? cfg.function->name.c_str() : nullptr,
                      sweeps, meetSteps, rpo.size());

    // Materialize idom + dom-tree children (entry keeps idom == nullptr).
    for (CFGBlock* b : rpo) {
        if (b == cfg.entry || !b->reachable) continue;
        b->idom = idomOf[b->id];
        if (b->idom) b->idom->domChildren.push_back(b);
    }

    // ONE ITERATIVE DFS over the dom tree, assigning each block the interval
    // [domPre, domPost] that spans its subtree. Explicit stack rather than recursion: a
    // dom tree is as deep as the CFG is long, and 6,001 blocks of straight-line code
    // nests 6,001 frames deep. Numbering is 1-based so 0 stays available as the
    // not-in-the-tree sentinel.
    {
    CFG_PASS_TIME("Dominance::DomIntervals");
    uint32_t clock = 0;
    // (block, next child to visit); the entry roots the tree.
    std::vector<std::pair<CFGBlock*, size_t>> stack;
    cfg.entry->domPre = ++clock;
    stack.push_back({cfg.entry, 0});
    while (!stack.empty()) {
        auto& top = stack.back();
        if (top.second < top.first->domChildren.size()) {
            CFGBlock* child = top.first->domChildren[top.second++];
            child->domPre = ++clock;
            stack.push_back({child, 0});
        } else {
            top.first->domPost = ++clock;
            stack.pop_back();
        }
    }
    }

    // A reachable block the DFS never reached has no idom, so it is not in the tree.
    // It gets an interval every other interval contains: every block dominates it. Drop
    // elaboration depends on this -- see the note below and in cfg.h.
    {
    CFG_PASS_TIME("Dominance::NoIdomVacuous");
    for (auto& blk : cfg.blocks) {
        if (blk->reachable && blk->domPre == 0) {
            blk->domPre  = UINT32_MAX;
            blk->domPost = 0;
        }
    }
    }

    // WHY THE VACUOUS CASE EXISTS AT ALL: a block can be flagged `reachable` yet have no
    // reachable predecessor and thus no idom -- e.g. an `if.end` after both arms
    // `return`, unreachable in practice but still carrying a dead-fallthrough cleanup
    // DROP. Every block vacuously "dominates" such a block, and drop elaboration relies
    // on that to emit the dead DROP.

    // PHORM_VERIFY: cross-check the CHK dominator sets against a from-scratch
    // iterative-dataflow recompute (dom(b) = {b} ∪ ∩ dom(pred)). CHK is subtle
    // — a tie-break / convergence / degenerate-block slip would silently
    // mis-place phis or drops — so guard it under the soundness harness. O(n²),
    // opt-in (the point of PHORM_VERIFY). Sound: any mismatch is a real bug.
    if (phorm_verify::enabled()) {
        CFG_PASS_TIME("Verify::Dominance");
        std::vector<BitVector> ref(n);
        for (size_t i = 0; i < n; ++i) ref[i].resize(n);
        for (auto& blk : cfg.blocks) {
            if (blk.get() == cfg.entry) ref[blk->id].set(blk->id);
            else if (blk->reachable) ref[blk->id].setAll();
        }
        bool ch = true;
        BitVector nd(n);   // scratch; a change swaps it with the block's set
        while (ch) { ch = false;
            for (CFGBlock* b : rpo) {
                if (b == cfg.entry || !b->reachable) continue;
                nd.setAll();
                for (CFGBlock* p : b->predecessors) if (p->reachable) nd &= ref[p->id];
                nd.set(b->id);
                if (nd != ref[b->id]) { std::swap(nd, ref[b->id]); ch = true; }
            }
        }
        // Compare the dataflow reference against what `dominates()` NOW ANSWERS, cell by
        // cell, rather than against a stored set. That keeps this the oracle for the
        // interval numbering as well as for CHK: a bad interval, a bad sentinel, or a
        // DFS that missed a subtree all show up here as a disagreement with the
        // from-scratch fixpoint.
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            for (auto& other : cfg.blocks) {
                const bool refSays = ref[blk->id].test(other->id);
                const bool weSay   = dominates(other.get(), blk.get());
                if (refSays == weSay) continue;
                CFGBlock* ci = idomOf[blk->id];
                std::ostringstream d;
                d << "dominates(" << other->label() << ", " << blk->label()
                  << ")=" << (weSay ? 1 : 0) << " but dataflow says "
                  << (refSays ? 1 : 0) << " (idom="
                  << (ci ? ci->label().c_str() : "(none)")
                  << ", pre/post " << other->domPre << "/" << other->domPost
                  << " vs " << blk->domPre << "/" << blk->domPost << ")";
                phorm_verify::record("dominance",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    blk->label().c_str(), "chk-domset-mismatch", d.str());
            }
        }
    }

    // Compute dominance frontier
    computeDominanceFrontier(cfg);

    // Debug output
    CFG_DEBUG_PRINT("Dominance", "Computed dominance for %zu blocks\n", n);
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        // The interval IS the dominated subtree: span/2 is how many blocks this one
        // dominates.
        CFG_DEBUG_PRINT("Dominance", "  %s: idom=%s, dom=[%u,%u]\n",
                       block->label().c_str(),
                       block->idom ? block->idom->label().c_str() : "(none)",
                       block->domPre, block->domPost);
    }
}

void DominanceAnalysis::computeDominanceFrontier(CFG& cfg) {
    // Dominance frontier of A = blocks where A's dominance ends
    // DF(A) = { B | A dominates a predecessor of B but doesn't strictly dominate B }

    for (auto& block : cfg.blocks) block->dominanceFrontier.clear();

    // Blocks in id order, so each frontier list grows ascending, and a repeat (two
    // predecessors reaching one runner) can only be the block just appended.
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        if (block->predecessors.size() < 2) continue;  // Only join points

        for (CFGBlock* pred : block->predecessors) {
            CFGBlock* runner = pred;
            while (runner && runner != block->idom) {
                auto& df = runner->dominanceFrontier;
                if (df.empty() || df.back() != block->id) df.push_back(block->id);
                runner = runner->idom;
            }
        }
    }
}

BitVector DominanceAnalysis::iteratedDominanceFrontier(
    const CFG& cfg, const BitVector& defBlocks)
{
    // Cytron et al. §5.1: standard worklist closure.
    //
    //   IDF(S):
    //     workList = S
    //     inIDF = ∅
    //     while workList not empty:
    //       pop x
    //       for each b in DF(x):
    //         if b not yet in IDF:
    //           add b to IDF
    //           if b not yet processed:
    //             push b onto workList
    //
    // We track "in worklist OR already popped" via a separate BitVector to
    // avoid double-processing under cycles.
    const size_t n = cfg.numBlocks();
    BitVector idf(n);
    BitVector enqueued(n);    // blocks ever pushed onto the worklist
    std::vector<size_t> worklist;

    // Seed the worklist with the def-blocks themselves.
    defBlocks.forEachSetBit([&](size_t i) {
        worklist.push_back(i);
        enqueued.set(i);
    });

    while (!worklist.empty()) {
        size_t x = worklist.back();
        worklist.pop_back();

        // CFGBlock lookup. Block id == position in cfg.blocks, by
        // construction — see CFG::numBlocks() / CFG::blocks layout.
        if (x >= cfg.blocks.size()) continue;  // defensive
        const CFGBlock* blk = cfg.blocks[x].get();
        if (!blk) continue;

        // For every block b in DF(x): if not already in IDF, add and
        // enqueue (so its DF is processed too).
        for (size_t b : blk->dominanceFrontier) {
            if (idf.test(b)) continue;
            idf.set(b);
            if (!enqueued.test(b)) {
                worklist.push_back(b);
                enqueued.set(b);
            }
        }
    }

    return idf;
}


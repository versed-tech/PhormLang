#include <transphorm/cfg/transforms/slot_color.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/frame_slot.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/verify.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>


bool slotColoringEnabled() {
    static const bool on = kSlotColor.asBool();   // default ON (=0 disables)
    return on;
}

// PHORM_VERIFY: after coloring, may a RELOAD read bytes a DIFFERENT value stored?
//
// Independent of the interference graph it audits. The ground truth is each
// instruction's ABSTRACT slot from before coloring -- the spiller's statement of
// which value lives where -- and the check is a forward dataflow over the PHYSICAL
// slots tracking which abstract slot's SPILL can be the current content. A RELOAD
// reached by another abstract slot's SPILL means two values were overlaid while one
// was still needed. The colorer's identical-content twins are the one claim taken
// on trust (`group`), since that merge exists to share a slot between two names of
// the same bits. Deferred spilled params have no SPILL (cc_lowering homes them at
// entry), so they seed the entry state of their slot.
//
// `absGroup` is per block, per instruction index: the abstract group of each
// SPILL/RELOAD, or -1.
//
// Each block is summarized ONCE -- the last SPILL's group per physical slot, since a SPILL replaces
// the slot's contents -- and the fixpoint runs over the summaries on a worklist, as
// computeOccupancy does below: re-running every instruction of every block on every sweep took
// 39 s of a 72 s compile on bench/harness.phorm's harness_main, long enough for the pool's stall
// watchdog to end the process (regalloc_review_2026_11.md, Q1). The report walks the
// instructions once, from the fixpoint's in-states.
static void verifySpillSlotOverlay(CFG& cfg, const std::vector<std::vector<int>>& absGroup,
                            const std::unordered_map<int32_t, std::unordered_set<int>>& paramGroupAt) {
    using SlotState = std::unordered_map<int32_t, std::unordered_set<int>>;
    const size_t nb = cfg.numBlocks();
    std::vector<SlotState> in(nb), out(nb);
    CFGBlock* entry = cfg.entry;
    auto groupAt = [&](const CFGBlock* b, size_t k) {
        return (b->id < absGroup.size() && k < absGroup[b->id].size()) ? absGroup[b->id][k] : -1;
    };
    std::vector<std::unordered_map<int32_t, int>> lastSpill(nb);   // per block: slot -> group
    for (auto& bp : cfg.blocks) {
        const CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock || b->id >= nb) continue;
        const auto& ins = b->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k) {
            if (ins[k].op != OpRegistry::SPILL) continue;
            const int g = groupAt(b, k);
            if (g >= 0) lastSpill[b->id][ins[k].spillSlot()] = g;
        }
    }
    std::vector<CFGBlock*> work;
    std::vector<char> queued(nb, 0);
    for (auto it = cfg.blocks.rbegin(); it != cfg.blocks.rend(); ++it) {   // popped from the back
        CFGBlock* b = it->get();
        if (!b->reachable || !b->irBlock || b->id >= nb) continue;
        work.push_back(b);
        queued[b->id] = 1;
    }
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        queued[b->id] = 0;
        SlotState st;
        if (b == entry)
            for (const auto& kv : paramGroupAt) st[kv.first].insert(kv.second.begin(), kv.second.end());
        for (CFGBlock* p : b->predecessors) {
            if (!p || !p->reachable || p->id >= nb) continue;
            for (const auto& kv : out[p->id]) st[kv.first].insert(kv.second.begin(), kv.second.end());
        }
        SlotState o = st;
        for (const auto& [slot, g] : lastSpill[b->id]) o[slot] = {g};
        in[b->id] = std::move(st);
        if (o == out[b->id]) continue;
        out[b->id] = std::move(o);
        for (CFGBlock* s : b->successors)
            if (s && s->reachable && s->irBlock && s->id < nb && !queued[s->id]) {
                work.push_back(s);
                queued[s->id] = 1;
            }
    }
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock || b->id >= nb) continue;
        SlotState st = in[b->id];
        const auto& ins = b->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k) {
            const Instruction& x = ins[k];
            if (x.op != OpRegistry::SPILL && x.op != OpRegistry::RELOAD) continue;
            const int g = groupAt(b, k);
            if (g < 0) continue;
            if (x.op == OpRegistry::SPILL) { st[x.spillSlot()] = {g}; continue; }
            auto it = st.find(x.spillSlot());
            if (it == st.end()) continue;           // uninitialised: another check's job
            for (int h : it->second) {
                if (h == g) continue;
                phorm_verify::record("post-slot-color",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    blockId(b) + "[" + std::to_string(k) + "]", "spill-slot-overlap",
                    "RELOAD of abstract slot group " + std::to_string(g) +
                    " from physical slot " + std::to_string(x.spillSlot()) +
                    " can read what abstract slot group " + std::to_string(h) +
                    " stored there");
            }
        }
    }
}

// One SPILL: where it is and which register it stores.
struct SpillSite { CFGBlock* blk; size_t idx; VReg reg; bool isFP; };

// A store the identical-content merge made redundant.
struct DeadStore { CFGBlock* blk; size_t idx; };

// The state colorSpillSlots' phases share; each phase is one method, run in order.
struct SlotColorRun {
    CFG& cfg;
    std::unordered_map<int32_t, int> dense;     // abstract slot id -> dense index
    std::vector<int32_t> slotIds;               // dense index -> abstract slot id
    size_t S = 0;
    std::vector<std::unordered_set<int>> liveIn;
    std::vector<std::unordered_set<int>> liveOut;
    std::vector<BitVector> adj;                 // interference graph, a row a slot
    std::vector<std::vector<SpillSite>> spillsOf;
    std::vector<DeadStore> redundantSpills;
    std::vector<int> sameAs;                    // slot -> the slot it duplicates
    std::vector<int> colour;
    int maxColour = -1;
    bool verify = false;
    std::vector<std::vector<int>> absGroup;

    explicit SlotColorRun(CFG& c) : cfg(c) {}

    int slotOf(const Instruction& in) { return dense[in.spillSlot()]; }

    void collectSlots();
    void computeOccupancy();
    void buildInterference();
    void findIdenticalSlots();
    void inheritInterference();
    void colourSlots();
    void captureAbsGroup();
    void rewriteDisps();
    void verifyOverlay();
    void dropRedundantSpills();
    void remapParamSlots();
    uint32_t report();
};

void SlotColorRun::collectSlots() {
    // 1. Collect distinct abstract slot ids -> dense indices [0, S).
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::SPILL && in.op != OpRegistry::RELOAD) continue;
            if (dense.emplace(in.spillSlot(), static_cast<int>(slotIds.size())).second)
                slotIds.push_back(in.spillSlot());
        }
    }
    S = slotIds.size();
}

void SlotColorRun::computeOccupancy() {
    // 2. Slot occupancy liveness (backward dataflow): SPILL = def, RELOAD =
    //    use. Each block summarized once -- a slot's FIRST event in it decides: a reload
    //    makes it live on entry (ue), a spill ends it (kill) -- then a fixpoint over the
    //    summaries, in = ue | (out - kill), swept in post-order (CFG::backwardSweepOrder).
    //    Re-walking every instruction each sweep, forward, cost a sweep per block of a chain.
    const size_t nb = cfg.numBlocks();
    liveIn.resize(nb);
    liveOut.resize(nb);
    std::vector<std::unordered_set<int>> ue(nb), kill(nb);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        std::unordered_set<int> seen;
        for (const Instruction& in : blk->irBlock->instructions) {
            const bool spill = in.op == OpRegistry::SPILL;
            if (!spill && in.op != OpRegistry::RELOAD) continue;
            const int s = slotOf(in);
            if (!seen.insert(s).second) continue;
            (spill ? kill : ue)[blk->id].insert(s);
        }
    }
    const std::vector<CFGBlock*> sweep = cfg.backwardSweepOrder();
    bool changed = true;
    while (changed) {
        changed = false;
        for (CFGBlock* blk : sweep) {
            if (!blk->reachable) continue;
            const size_t id = blk->id;
            std::unordered_set<int> out;
            for (CFGBlock* s : blk->successors)
                if (s && s->reachable)
                    out.insert(liveIn[s->id].begin(), liveIn[s->id].end());
            std::unordered_set<int> live = ue[id];
            for (int s : out)
                if (!kill[id].count(s)) live.insert(s);
            if (live != liveIn[id] || out != liveOut[id]) {
                liveIn[id] = std::move(live);
                liveOut[id] = std::move(out);
                changed = true;
            }
        }
    }
}

void SlotColorRun::buildInterference() {
    // 3. Interference graph. Record ALL pairs co-live at EVERY program point
    //    (block exit + before each instruction). Conservative: it can only
    //    over-count interference (fewer shares), never miss a genuine overlap
    //    -- so two simultaneously-occupied slots are NEVER overlaid.
    //
    //    The occupied set grows only at a RELOAD (the walk is backward), so the pairs
    //    new at a point are that slot's with the rest. Every pair at every point was
    //    slots squared x instructions: 16 s for a 1,000-row table of values calls return.
    CFG_PASS_TIME("SlotColor::Interference");
    adj.assign(S, BitVector(S));
    auto pairWith = [&](int s, const BitVector& live) {
        live.forEachSetBit([&](size_t t) {
            if (static_cast<int>(t) == s) return;
            adj[static_cast<size_t>(s)].set(t);
            adj[t].set(static_cast<size_t>(s));
        });
    };
    // A SPILL is a STORE, so it interferes with every slot live after it even
    // when its own slot is dead there -- the def-interference rule of register
    // allocation. Co-liveness alone misses it: a slot written but never reloaded
    // is never live, got no edges, shared a colour with a live slot, and its
    // store overwrote that slot (profile_reset's spilled producer pointer).
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        BitVector live(S);
        for (int s : liveOut[blk->id]) live.set(static_cast<size_t>(s));
        for (int s : liveOut[blk->id]) adj[static_cast<size_t>(s)] |= live;
        auto& ins = blk->irBlock->instructions;
        for (size_t k = ins.size(); k-- > 0; ) {
            const Instruction& in = ins[k];
            if (in.op == OpRegistry::SPILL) {
                const int s = slotOf(in);
                pairWith(s, live);
                live.clear(static_cast<size_t>(s));
            } else if (in.op == OpRegistry::RELOAD) {
                const int s = slotOf(in);
                if (live.test(static_cast<size_t>(s))) continue;
                pairWith(s, live);
                live.set(static_cast<size_t>(s));
            }
        }
    }
    for (size_t s = 0; s < S; ++s) adj[s].clear(s);   // the block-exit rows hold their own slot
}

void SlotColorRun::findIdenticalSlots() {
    // 3b. IDENTICAL-CONTENT slots. Occupancy interference says two slots both
    //     hold something at the same point; it says nothing about WHAT. When
    //     two slots are each written exactly once, by a SPILL of the SAME
    //     register, with no write to that register in between, they hold the
    //     same bits from then on and every reload of either yields the same
    //     value -- so they can share one slot however far their occupancies
    //     overlap.
    //
    //     Not a corner case: it is what a duplicate expression looks like
    //     after CSE. LSR materializes an address term once per loop in a nest
    //     (per-loop preheader placement -- an unrolled loop's main and
    //     remainder preheaders do not dominate each other), CSE collapses the
    //     duplicate COMPUTATION into a COPY, and the two NAMES survive to
    //     here. Biased colouring already gives them one register; without this
    //     they still take a slot each, so the same value is stored twice and
    //     the frame carries a slot that never holds anything else.
    //
    //     Vreg identity is gone by this point (operands are physical after
    //     RegRewrite), which is why the test is written on the registers and
    //     positions actually present rather than on value numbers.
    spillsOf.resize(S);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& ins = blk->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k)
            if (ins[k].op == OpRegistry::SPILL)
                spillsOf[slotOf(ins[k])].push_back(
                    {blk.get(), k, ins[k].rs1, ins[k].isRsFP()});
    }
    // ADJACENCY, not a scan for writes to the register. Two SPILLs with
    // nothing between them cannot disagree about what the register holds --
    // there is no instruction that could have changed it. Any weaker test has
    // to enumerate every way a register can be written, and `rd` is not that
    // list: a CALL clobbers the caller-saved registers while naming none of
    // them in `rd`, so `no intervening rd == reg` reports "unchanged" across a
    // call that changed it, and would merge two slots holding DIFFERENT
    // values (a deadline captured before a call and compared after one, so
    // the timeout never fires).
    auto spillsAdjacent = [&](const CFGBlock* b, size_t from, size_t to) {
        if (to != from + 1) return false;
        return b->irBlock && to < b->irBlock->instructions.size();
    };
    // The slot whose only SPILL is at a position, so a slot asks its two neighbours.
    std::map<std::pair<const CFGBlock*, size_t>, size_t> onlySpillAt;
    for (size_t s = 0; s < S; ++s)
        if (spillsOf[s].size() == 1) onlySpillAt[{spillsOf[s][0].blk, spillsOf[s][0].idx}] = s;
    sameAs.assign(S, -1);
    for (size_t a = 0; a < S; ++a) {
        if (spillsOf[a].size() != 1 || sameAs[a] >= 0) continue;
        const SpillSite& at = spillsOf[a][0];
        std::vector<size_t> beside;
        for (size_t idx : {at.idx - 1, at.idx + 1})   // no block holds the index 0 - 1 wraps to
            if (auto it = onlySpillAt.find({at.blk, idx}); it != onlySpillAt.end() && it->second > a)
                beside.push_back(it->second);
        std::sort(beside.begin(), beside.end());
        for (size_t b : beside) {
            if (sameAs[b] >= 0) continue;
            const SpillSite& sa = spillsOf[a][0];
            const SpillSite& sb = spillsOf[b][0];
            if (sa.blk != sb.blk || sa.reg != sb.reg || sa.isFP != sb.isFP) continue;
            const size_t lo = sa.idx < sb.idx ? sa.idx : sb.idx;
            const size_t hi = sa.idx < sb.idx ? sb.idx : sa.idx;
            if (!spillsAdjacent(sa.blk, lo, hi)) continue;
            sameAs[b] = static_cast<int>(a);
            // Once they share a slot, the LATER of the two stores writes the
            // same bytes the earlier one just wrote, from the same register,
            // which the check above proved unchanged in between. It is dead by
            // construction -- and only provably so here, which is why it is
            // dropped at the merge rather than left for a peephole to
            // rediscover without the equality argument.
            redundantSpills.push_back({sa.blk, hi});
            CFG_DEBUG_PRINT("SlotColor",
                "  slot %d duplicates slot %d: both written once from %s%d in "
                "%s (adjacent, idx %zu then %zu) -> share,"
                " dropping the store at idx %zu\n",
                (int)slotIds[b], (int)slotIds[a], sa.isFP ? "xmm" : "r",
                static_cast<int>(sa.reg.num()), blockId(sa.blk).c_str(), lo, hi, hi);
        }
    }
}

void SlotColorRun::inheritInterference() {
    // 3c. A merged pair is ONE slot from here on, so the survivor must inherit
    //     the duplicate's interferences.
    //
    //     The merge is entitled to ignore the interference between the TWINS --
    //     that is its whole point, they provably hold the same bits. It is NOT
    //     entitled to ignore the duplicate's interference with everything else,
    //     and dropping the duplicate out of the colouring below would do exactly
    //     that: a slot co-live with the duplicate could take the survivor's
    //     colour, two simultaneously-live values on one stack slot (a `cmp` then
    //     compares a value with itself). See
    //     scripts/selftests/textdiff_selftest.phorm.
    for (size_t b = 0; b < S; ++b) {
        const int a = sameAs[b];
        if (a < 0) continue;
        const BitVector mine = adj[b];
        mine.forEachSetBit([&](size_t t) {
            if (static_cast<int>(t) == a) return;       // the twin itself
            const int rep = sameAs[t] >= 0 ? sameAs[t] : static_cast<int>(t);
            if (rep == a) return;                       // same merged group
            adj[static_cast<size_t>(a)].set(static_cast<size_t>(rep));
            adj[static_cast<size_t>(rep)].set(static_cast<size_t>(a));
        });
    }
}

void SlotColorRun::colourSlots() {
    // 4. Greedy colour, most-constrained-first (descending degree).
    std::vector<int> order(S);
    for (size_t i = 0; i < S; ++i) order[i] = static_cast<int>(i);
    std::vector<size_t> degree(S);
    for (size_t i = 0; i < S; ++i) degree[i] = adj[i].count();
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return degree[static_cast<size_t>(a)] > degree[static_cast<size_t>(b)];
    });
    colour.assign(S, -1);
    for (int s : order) {
        if (sameAs[s] >= 0) continue;          // takes its twin's colour below
        BitVector used(S);
        adj[static_cast<size_t>(s)].forEachSetBit([&](size_t t) {
            // Through the representative: a duplicate never gets a colour of
            // its own (it takes its twin's, below), so reading colour[t]
            // directly sees -1 and treats a genuine conflict as free.
            const int rep = sameAs[t] >= 0 ? sameAs[t] : static_cast<int>(t);
            if (colour[rep] >= 0) used.set(static_cast<size_t>(colour[rep]));
        });
        int c = 0;
        while (used.test(static_cast<size_t>(c))) ++c;   // fewer neighbours than S
        colour[s] = c;
        if (c > maxColour) maxColour = c;
    }
    // A duplicate takes the colour of the slot it duplicates. Done after the
    // main assignment so the twin's colour exists, and excluded from the
    // interference scan above so it cannot push its own twin to a fresh
    // colour -- the two ARE co-live, which is exactly the interference this
    // merge is entitled to ignore.
    for (size_t s = 0; s < S; ++s)
        if (sameAs[s] >= 0) colour[s] = colour[sameAs[s]];
}

void SlotColorRun::captureAbsGroup() {
    // The abstract slot (twins as one) of every SPILL/RELOAD, captured before the
    // rewrite below erases it -- the ground truth verifySpillSlotOverlay checks
    // the colouring against.
    verify = phorm_verify::enabled();
    if (verify) {
        CFG_PASS_TIME("Verify::SlotOverlay");
        absGroup.resize(cfg.numBlocks());
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || blk->id >= absGroup.size()) continue;
            const auto& ins = blk->irBlock->instructions;
            absGroup[blk->id].assign(ins.size(), -1);
            for (size_t k = 0; k < ins.size(); ++k) {
                if (ins[k].op != OpRegistry::SPILL && ins[k].op != OpRegistry::RELOAD) continue;
                const int s = dense[ins[k].spillSlot()];
                absGroup[blk->id][k] = sameAs[s] >= 0 ? sameAs[s] : s;
            }
        }
    }
}

void SlotColorRun::rewriteDisps() {
    // 5. Rewrite every SPILL/RELOAD disp to its colour.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::SPILL && in.op != OpRegistry::RELOAD) continue;
            in.setSpillSlot(colour[dense[in.spillSlot()]]);
        }
    }
}

void SlotColorRun::verifyOverlay() {
    // Checked BEFORE 5a erases the redundant twin stores, so the captured
    // indices still line up.
    if (verify) {
        CFG_PASS_TIME("Verify::SlotOverlay");
        // Physical slot -> the groups homed there at entry. A set: two deferred
        // params coloured onto one slot are both homed there, and that is itself
        // an overlap the check must see.
        std::unordered_map<int32_t, std::unordered_set<int>> paramGroupAt;
        if (cfg.function) {
            for (const auto& kv : cfg.function->spilledParamSlots) {
                if (frameSlotKind(kv.second) != FrameSlotKind::Spill) continue;
                auto it = dense.find(static_cast<int32_t>(frameSlotIndex(kv.second)));
                if (it == dense.end()) continue;
                const int g = sameAs[it->second] >= 0 ? sameAs[it->second] : it->second;
                paramGroupAt[colour[it->second]].insert(g);
            }
        }
        verifySpillSlotOverlay(cfg, absGroup, paramGroupAt);
    }
}

void SlotColorRun::dropRedundantSpills() {
    // 5a. Drop the stores the merge made redundant. Descending index within a
    //     block so earlier positions stay valid as we erase.
    if (!redundantSpills.empty()) {
        std::sort(redundantSpills.begin(), redundantSpills.end(),
                  [](const DeadStore& x, const DeadStore& y) {
                      return x.blk != y.blk ? x.blk->id < y.blk->id : x.idx > y.idx;
                  });
        for (const DeadStore& d : redundantSpills) {
            if (!d.blk->irBlock) continue;
            auto& ins = d.blk->irBlock->instructions;
            if (d.idx < ins.size() && ins[d.idx].op == OpRegistry::SPILL)
                ins.erase(ins.begin() + d.idx);
        }
    }
}

void SlotColorRun::remapParamSlots() {
    // 5b. Deferred spilled-PARAM slots (fn->spilledParamSlots) live in the
    //     SAME abstract-slot space as the SPILL/RELOAD disps just remapped, but
    //     a deferred param has no in-IR SPILL: cc_lowering emits its home store
    //     later, keyed off this map. Its only appearance here is the param's
    //     RELOADs (remapped above). Remap the map in lockstep -- otherwise
    //     cc_lowering homes the param to its PRE-colour slot while every RELOAD
    //     reads the POST-colour slot, reading an uninitialised frame slot
    //     (verifyNoUninitSlotRead catches that).
    if (cfg.function) {
        for (auto& kv : cfg.function->spilledParamSlots) {
            if (frameSlotKind(kv.second) != FrameSlotKind::Spill) continue;
            auto it = dense.find(static_cast<int32_t>(frameSlotIndex(kv.second)));
            if (it == dense.end()) continue;  // dead promise (no SPILL/RELOAD)
            kv.second = makeFrameSlot(FrameSlotKind::Spill,
                                      static_cast<uint32_t>(colour[it->second]));
        }
    }
}

uint32_t SlotColorRun::report() {
    const uint32_t physical = static_cast<uint32_t>(maxColour + 1);
    size_t dupes = 0;
    for (size_t s = 0; s < S; ++s) if (sameAs[s] >= 0) ++dupes;
    CFG_DEBUG_PRINT("SlotColor",
                    "%s: %zu abstract slots -> %u physical (%.0f%% reuse,"
                    " %zu identical-content merge(s))\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    S, physical,
                    S ? 100.0 * (1.0 - double(physical) / double(S)) : 0.0,
                    dupes);
    // Per-slot attribution. The summary alone cannot explain WHY a slot
    // survived: that turns on which value it carries and which other slots it
    // is co-live with, neither of which the counts show.
    if (cfgDebugActive()) {
        for (size_t s = 0; s < S; ++s) {
            std::string wr;
            for (const SpillSite& ss : spillsOf[s]) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "%s%s%d@%s[%zu]",
                              wr.empty() ? "" : ",",
                              ss.isFP ? "xmm" : "r", static_cast<int>(ss.reg.num()),
                              blockId(ss.blk).c_str(), ss.idx);
                wr += buf;
            }
            if (wr.empty()) wr = "<no SPILL: deferred param home>";
            CFG_DEBUG_PRINT("SlotColor",
                "    slot %d -> colour %d  written-by %s  co-live-with %zu"
                " slot(s)%s\n",
                (int)slotIds[s], colour[s], wr.c_str(), adj[s].count(),
                sameAs[s] >= 0 ? "  [merged: identical content]" : "");
        }
    }
    return physical;
}

uint32_t colorSpillSlots(CFG& cfg, AnalysisManager& am) {
    CFG_PASS_TIME("SlotColor");
    am.getResult<ReachabilityAnalysis>(cfg);

    SlotColorRun run(cfg);
    run.collectSlots();
    if (!slotColoringEnabled() || run.S <= 1) return static_cast<uint32_t>(run.S);
    run.computeOccupancy();
    run.buildInterference();
    run.findIdenticalSlots();
    run.inheritInterference();
    run.colourSlots();
    run.captureAbsGroup();
    run.rewriteDisps();
    run.verifyOverlay();
    run.dropRedundantSpills();
    run.remapParamSlots();
    return run.report();
}


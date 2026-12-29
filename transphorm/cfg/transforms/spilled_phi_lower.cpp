#include <transphorm/cfg/transforms/spilled_phi_lower.h>

#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>   // LoopAnalysis, LoopInfo
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgEdgeInsertPoint, replaceVRegUse
#include <transphorm/cfg/transforms/live_range_split.h>   // insertOnSplitEdges
#include <transphorm/cfg/transforms/prune_dead_phis.h>
#include <transphorm/cfg/transforms/remat.h>   // isRematRootInstr
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


// Kill switch. PHORM_NO_SPILLED_PHI_LOWER=1 disables this pass (spilled phis then
// fall through to the maximal CssaIsolate). Used for A/B regression
// attribution.
bool spilledPhiLowerDisabled() {
    static const bool off = kNoSpilledPhiLower.asBool();
    return off;
}

// Edge sequences go immediately BEFORE the branch that takes the edge (cfgEdgeInsertPoint), as
// CssaIsolate's isolation copies do. A CRITICAL edge gets a block of its own instead
// (insertOnSplitEdges, applyEdgeActions says why), and that helper re-keys every phi to the new
// predecessor, so the register phis still live here keep their alignment.

// One pending edge mutation: a sequence of instructions to place on
// the (pred -> succ) edge, plus an optional phi-input patch
// (succ's phi.callArgs[argIdx] = patchVReg, applied after the seq
// defines patchVReg on the edge).
struct EdgeAction {
    CFGBlock* pred;
    CFGBlock* succ;
    InstrVec seq;
    // A kept phi in succ to patch, by its rd (NO_REG: none). Not a pointer: 4a/4b's inserts
    // reallocate a block's instructions (a succ that is also some edge's pred), so the patch
    // (4c) re-resolves the phi by (succ, rd).
    VReg patchPhiRd = NO_REG;
    VReg patchVReg = NO_REG;
};

// Backward worklist over the reachable blocks: every block is seeded, and a
// block's predecessors are requeued whenever `transfer(b)` reports that b's
// fact changed.
template <typename Transfer>
void solveBackward(CFG& cfg, Transfer&& transfer) {
    std::vector<CFGBlock*> work;
    std::vector<char> queued(cfg.numBlocks(), 0);
    for (auto& bp : cfg.blocks)
        if (bp->reachable && bp->irBlock) { work.push_back(bp.get()); queued[bp->id] = 1; }
    while (!work.empty()) {
        CFGBlock* b = work.back();
        work.pop_back();
        queued[b->id] = 0;
        if (!transfer(b)) continue;
        for (CFGBlock* p : b->predecessors)
            if (p && p->reachable && p->irBlock && !queued[p->id]) { queued[p->id] = 1; work.push_back(p); }
    }
}

// One SpilledPhiLower::run: the spilled phis, the edge actions they need, and the slot
// facts that decide where each store may go. The pass's counters are references under
// their own names.
struct PhiLowerRun {
    CFG& cfg;
    AnalysisManager& am;
    Function* fn;
    uint32_t& numPhisLowered_;
    uint32_t& numEdgeStores_;
    uint32_t& numUseReloads_;
    uint32_t& numEdgeStoresElided_;
    VRegToVReg& freshToOrig_;

    VRegMap<int32_t> slotOf{};
    VRegSet reloaded{};    // the vregs a RELOAD defines
    VRegMap<RegCls> slotCls{};
    struct PhiInfo { int32_t slot; RegCls cls; };
    VRegMap<PhiInfo> spilledPhi{};
    VRegMap<const Instruction*> storedAfterDef{};
    // A value stored right after its (non-phi) def, or in the entry block: a store-at-drop that
    // landed at the def, or a spilled parameter's, in its slot wherever it is live as surely as
    // a FLAG_STORE_AFTER_DEF one. Kept apart from storedAfterDef, which also says which phis are
    // spilled.
    VRegSet storedAtDef{};
    VRegMap<const Instruction*> phiOf{};
    // An edge store elided because its source is a register phi whose inputs are all in the
    // slot: that phi may now have no use left.
    bool elidedThroughPhi = false;
    // ONE minter for the pass, made once a phi is known to need it. It clamps to
    // `kFirstVirtualReg` and publishes the high-water mark on every mint (vreg_minter.h).
    std::optional<VRegMinter> minter{};
    std::vector<EdgeAction> actions{};
    FlatMap<int32_t, size_t> slotIndex{};
    std::vector<BitVector> slotLiveIn{};
    using SlotNeeds = FlatMap<int32_t, std::vector<VReg>>;
    std::vector<SlotNeeds> needIn{};
    VRegMap<std::pair<CFGBlock*, long>> defAt{};
    FlatMap<BasicBlock*, std::vector<std::pair<size_t, Instruction>>> sinks{};
    std::vector<EdgeAction*> edgeActions{};
    // The block each (pred, succ) edge now arrives from: pred, or the block a split put on it.
    std::map<std::pair<CFGBlock*, CFGBlock*>, CFGBlock*> arrivesFrom{};
    std::vector<std::pair<CFGBlock*, std::vector<std::pair<CFGBlock*,
        std::vector<EdgeAction*>>>>> byEdge{};
    bool didSplit = false;

    void collectSpilledPhis();
    bool inSlot(VReg v, int32_t S, VRegSet& open);
    int32_t slotHolding(VReg v);
    VReg freshLike(RegCls cls, VReg like);
    // The register file of `v`, a SPILL's source or a RELOAD's result: the vector file where
    // the instruction moves an FP value (`fp`), the mask file where `v` was minted there.
    RegCls clsOf(VReg v, bool fp) const {
        return fn->isMask(v) ? RegCls::Mask : fp ? RegCls::Vec : RegCls::Gpr;
    }
    void collectActions();
    static long lastDefIndexInPred(BasicBlock* p, VReg v);
    static size_t predIndex(CFGBlock* s, CFGBlock* from);
    void slotsRead(const Instruction& in, std::vector<int32_t>& out);
    int32_t slotWritten(const Instruction& in);
    std::vector<int32_t> edgeSlotsRead(CFGBlock* from, CFGBlock* s);
    void buildSlotLiveness();
    bool slotLiveInto(const CFGBlock* b, int32_t slot);
    static bool addNeed(SlotNeeds& n, int32_t slot, VReg v);
    std::vector<std::pair<int32_t, VReg>> edgeNeeds(CFGBlock* from, CFGBlock* s);
    void buildSlotNeeds();
    void buildDefAt();
    bool definedBefore(VReg w, CFGBlock* site, size_t at);
    bool needsOtherThan(CFGBlock* x, CFGBlock* s, int32_t S, VReg v, CFGBlock* site, size_t at);
    bool sinkIsSafe(const std::vector<CFGBlock*>& chain, size_t sinkIdx, CFGBlock* succ,
                    int32_t S, VReg src);
    std::pair<BasicBlock*, size_t> findSinkSite(CFGBlock* pred, CFGBlock* succ, VReg src,
                                                int32_t S);
    void planSinks();
    void groupEdgeActions();
    size_t storesAheadOfConnectCode(const InstrVec& block, size_t at, const InstrVec& seq);
    void applyEdgeActions();
    void applySinks();
    void patchKeptPhis();
    void rewriteUses();
};

bool SpilledPhiLower::run(CFG& cfg, AnalysisManager& am) {
    numPhisLowered_ = 0;
    numEdgeStores_ = 0;
    numUseReloads_ = 0;
    freshToOrig_.clear();

    if (spilledPhiLowerDisabled()) return false;

    PhiLowerRun r{cfg, am, cfg.function, numPhisLowered_, numEdgeStores_, numUseReloads_,
                  numEdgeStoresElided_, freshToOrig_};
    r.collectSpilledPhis();
    if (r.spilledPhi.empty()) return false;
    r.minter.emplace(cfg);

    am.getResult<LoopAnalysis>(cfg);   // CFGBlock::loop, for findSinkSite
    { CFG_PASS_TIME("PhiLower::Collect"); r.collectActions(); }
    r.buildSlotLiveness();
    r.buildSlotNeeds();
    r.buildDefAt();
    { CFG_PASS_TIME("PhiLower::Sink"); r.planSinks(); }
    { CFG_PASS_TIME("PhiLower::Group"); r.groupEdgeActions(); }
    {
        CFG_PASS_TIME("PhiLower::Apply");
        r.applySinks();
        r.applyEdgeActions();
        r.patchKeptPhis();
    }
    { CFG_PASS_TIME("PhiLower::Rewrite"); r.rewriteUses(); }

    // Critical-edge splits above ARE CFG mutations (new blocks + rewired
    // edges, maintained in place to preserve phi alignment -- no
    // rebuildEdges). Signal a CFG change so dom / reach / loops / liveness
    // recompute over the new blocks; downstream CssaIsolate / colouring would
    // otherwise miss them. PhiDestruct does its own split/rebuild later.
    if (r.didSplit) am.invalidate(ChangeKind::Cfg);

    // A register phi whose only use was an elided edge store is dead now, and its inputs
    // would otherwise stay live in registers all the way to it.
    if (r.elidedThroughPhi) {
        PruneDeadPhis prune;
        prune.run(cfg, am);
        CFG_DEBUG_PRINT("SpilledPhiLower", "  pruned %u phi(s) left dead by elided edge stores\n",
                        prune.numRemoved());
    }

    // No high-water publish here: the minter does it on every mint.

    if (cfgDebugActive()) {
        CFG_DEBUG_PRINT("SpilledPhiLower",
            "%s: lowered %u spilled phis, %u edge stores, %u use "
            "reloads\n",
            cfg.function ? cfg.function->name.c_str() : "?",
            numPhisLowered_, numEdgeStores_, numUseReloads_);
    }

    // DIAG: post-sink IR -- the FINAL store placement, to verify the rotated
    // sink doesn't clobber a first-iteration value.
    static const std::string dumpPostPhilower = kDumpPostPhilower.asStr();
    dumpRawIrIfNamed(cfg, "POST_PHILOWER", dumpPostPhilower);
    return numPhisLowered_ > 0;
}

// 1-2: the slot and class of every spilled vreg, and which phis are spilled.
void PhiLowerRun::collectSpilledPhis() {
    // 1. vreg -> spill slot / class, from Belady's SPILL/RELOAD markers.
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const Instruction* prev = nullptr;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::SPILL && in.rs1 != NO_REG) {
                slotOf.emplace(in.rs1, in.spillSlot());
                slotCls.emplace(in.rs1, clsOf(in.rs1, in.isRsFP()));
                // A store in the entry block runs ahead of every edge: a spilled parameter's
                // (its value has no def in the IR) holds the slot wherever it reaches one.
                if ((prev && prev->op != OpRegistry::PHI && InstrAccess::getDef(*prev) == in.rs1) ||
                    blk.get() == cfg.entry)
                    storedAtDef.insert(in.rs1);
            } else if (in.op == OpRegistry::RELOAD && in.rd != NO_REG) {
                slotOf.emplace(in.rd, in.spillSlot());
                reloaded.insert(in.rd);
                slotCls.emplace(in.rd, clsOf(in.rd, in.isRdFP()));
            }
            prev = &in;
        }
    }

    // 2. Spilled phis: a PHI whose result has a store-after-def SPILL, the one
    // Belady marks FLAG_STORE_AFTER_DEF. Not any SPILL of it: Belady also stores
    // a phi result where it leaves its register (an eviction on a cold path), and
    // such a phi stays in a register everywhere else. Map a -> (slot, isXmm).
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (const Instruction& in : blk->irBlock->instructions)
            if (in.op == OpRegistry::SPILL && (in.flags & FLAG_STORE_AFTER_DEF))
                storedAfterDef.emplace(in.rs1, &in);
    }
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) break;  // phis at head only
            if (in.rd == NO_REG) continue;
            phiOf.emplace(in.rd, &in);
            auto it = storedAfterDef.find(in.rd);
            if (it == storedAfterDef.end()) continue;  // register phi — leave it
            spilledPhi.emplace(in.rd, PhiInfo{it->second->spillSlot(),
                                              clsOf(in.rd, it->second->isRsFP())});
        }
    }

    if (cfgDebugActive()) {
        for (auto& [rd, pi] : spilledPhi)
            CFG_DEBUG_PRINT("SpilledPhiLower",
                "  [spilledPhi] phi v%d -> slot %d xmm=%d mask=%d\n",
                static_cast<int>(rd.num()), pi.slot, pi.cls == RegCls::Vec ? 1 : 0,
                pi.cls == RegCls::Mask ? 1 : 0);
    }

    // OBSERVE-ONLY phi-block transfer-width census. For each block with
    // phis: total phis, slot-routed (in spilledPhi -> no register edge
    // transfer), and REGISTER (= the per-edge transfer width that
    // re-forms the N-clique; CssaIsolate isolates exactly these). NO IR
    // mutation here. Runs even when spilledPhi is empty (the
    // all-register, max-width case) -- hence before the early return
    // below. CFG_DEBUG-gated so it does not print on every compile (it
    // would spam stderr for every multi-phi block). Diagnostic only.
    if (cfgDebugActive()) {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            uint32_t total = 0, slotRouted = 0;
            for (auto& in : blk->irBlock->instructions) {
                if (in.op != OpRegistry::PHI) break;
                if (in.rd == NO_REG) continue;
                ++total;
                if (spilledPhi.count(in.rd)) ++slotRouted;
            }
            if (total == 0) continue;
            CFG_DEBUG_PRINT("SpilledPhiLower",
                "%s: block %s preds=%zu phis=%u "
                "slotRouted=%u registerWidth=%u\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                blockId(blk.get()).c_str(),
                blk->predecessors.size(), total, slotRouted,
                total - slotRouted);
        }
    }
}

// Whether `v` is already in slot S wherever it reaches an edge. A value reloaded from S is,
// and so is one stored to S right after its def (FLAG_STORE_AFTER_DEF); so is a register
// phi whose every input is: Belady's reconstruction merges the names one spilled value has
// on different paths into such a phi. A value whose only store is where it leaves its
// register (store-at-drop) is in S below that store alone: an outer loop's phi stored at
// the loop's exit, read as "in S" here, would elide the store into the inner loop's memory
// phi, and the inner loop would read S unwritten on its first trip. `open` holds the phis
// being decided, so a loop of phis rests on its inputs from outside.
bool PhiLowerRun::inSlot(VReg v, int32_t S, VRegSet& open) {
    auto sit = slotOf.find(v);
    if (sit != slotOf.end()) {
        if (sit->second != S) return false;
        if (reloaded.count(v) || storedAfterDef.count(v) || storedAtDef.count(v)) return true;
    }
    auto pit = phiOf.find(v);
    if (pit == phiOf.end()) return false;
    if (!open.insert(v).second) return true;
    for (VReg a : pit->second->callArgs)
        if (a != v && (a == NO_REG || !inSlot(a, S, open))) return false;
    return true;
}

// The slot a phi of spilled values is in wherever it reaches an edge (inSlot), taken from the
// first spilled value its inputs lead to through phis; -1 when v is no phi or not all there.
// Belady's reconstruction merges the names one spilled value has on different paths into such
// a phi, and a memory phi fed by it on an edge where that value is in memory reads it here.
int32_t PhiLowerRun::slotHolding(VReg v) {
    if (!phiOf.count(v)) return -1;
    std::vector<VReg> work{v};
    VRegSet seen{v};
    int32_t T = -1;
    while (!work.empty() && T < 0) {
        const VReg x = work.back();
        work.pop_back();
        if (auto sit = slotOf.find(x); sit != slotOf.end()) {
            T = sit->second;
            break;
        }
        auto pit = phiOf.find(x);
        if (pit == phiOf.end()) return -1;   // a value in no slot
        for (VReg a : pit->second->callArgs)
            if (a != NO_REG && seen.insert(a).second) work.push_back(a);
    }
    if (T < 0) return -1;
    VRegSet open;
    return inSlot(v, T, open) ? T : -1;
}

// `like` is the vreg whose VALUE the fresh temp carries: it supplies the
// natural width, so the RELOAD emitted into the temp reads back the same
// width the value was spilled at. (`xmm` still decides the register class;
// the callers take that from the phi rather than from the value.) That split
// is exactly `mintWidthOf`.
VReg PhiLowerRun::freshLike(RegCls cls, VReg like) {
        const VReg v = minter->mintWidthOf(like, cls);
        freshToOrig_[v] = like;
        return v;
}

void PhiLowerRun::collectActions() {
    // 3. Collect edge actions:
    //    (a) feed each spilled phi's slot on every incoming edge;
    //    (b) for any KEPT (register) phi that takes a spilled phi as an
    //        input, reload it on that edge so CssaIsolate sees a normal
    //        register value (not the deleted memory-resident `a`).
    // Pointers (CFGBlock*/BasicBlock*) are stable across cfg.blocks /
    // cfg.function->blocks growth (heap objects); only indices are not.
    // So we gather pointer-based actions first, then mutate.
    for (auto& blkUp : cfg.blocks) {
        CFGBlock* B = blkUp.get();
        if (!B->reachable) continue;
        auto& instrs = B->irBlock->instructions;
        for (auto& phi : instrs) {
            if (phi.op != OpRegistry::PHI) break;
            if (phi.rd == NO_REG) continue;

            auto spIt = spilledPhi.find(phi.rd);
            const size_t nPred = std::min(B->predecessors.size(),
                                          phi.callArgs.size());

            if (spIt != spilledPhi.end()) {
                // (a) spilled phi `a`: store the incoming value to S on
                // each edge.
                const int32_t S = spIt->second.slot;
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("SpilledPhiLower",
                        "  [edges] phi v%d slot %d in %s: preds=%zu callArgs=%zu nPred=%zu\n",
                        static_cast<int>(phi.rd.num()), S, blockId(B).c_str(),
                        B->predecessors.size(), phi.callArgs.size(), nPred);
                for (size_t pi = 0; pi < nPred; ++pi) {
                    VReg src = phi.callArgs[pi];
                    CFGBlock* pred = B->predecessors[pi];
                    if (src == NO_REG || !pred->reachable) {
                        if (cfgDebugActive())
                            CFG_DEBUG_PRINT("SpilledPhiLower",
                                "    [skip-edge] pi=%zu src=v%d pred=%s reachable=%d\n",
                                pi, static_cast<int>(src.num()),
                                blockId(pred).c_str(),
                                pred ? (int)pred->reachable : 0);
                        continue;
                    }
                    EdgeAction act;
                    act.pred = pred;
                    act.succ = B;
                    auto sit = slotOf.find(src);
                    VRegSet open;
                    if (inSlot(src, S, open)) {
                        if (sit == slotOf.end()) {
                            elidedThroughPhi = true;
                            CFG_DEBUG_PRINT("SpilledPhiLower",
                                "    [elide] phi v%d from %s: v%d is a phi of values already in slot %d\n",
                                static_cast<int>(phi.rd.num()), blockId(pred).c_str(), static_cast<int>(src.num()), S);
                        }
                        // Already THERE. BeladySpiller's phi-congruence slot
                        // classes gave this source the phi's own slot, so the
                        // value is in the right place on this edge and the
                        // copy would be `reload S ; spill S` -- a self-copy.
                        ++numEdgeStoresElided_;
                        continue;
                    }
                    if (sit != slotOf.end()) {
                        // src itself spilled — materialise via its slot.
                        const RegCls sc = slotCls.count(src) ? slotCls[src]
                                        : clsOf(src, InstrAccess::isXmmVirtual(src, fn));
                        VReg t = freshLike(sc, src);
                        act.seq.push_back(Instr::reload(t, sit->second));
                        act.seq.push_back(Instr::spill(t, S));
                    } else if (const int32_t T = slotHolding(src); T >= 0) {
                        // A phi of values all in ANOTHER slot T: copy T to S, as for a
                        // spilled src. Storing the phi's register instead keeps it, and the
                        // ring of reconstruction phis behind it, live from the value's def to
                        // here, a range Belady never budgeted (it holds the value in memory),
                        // and the colourer ran out of registers (gpt.phorm's attend_back).
                        // The phi has no use left then; the prune below removes it.
                        elidedThroughPhi = true;
                        VReg t = freshLike(clsOf(src, InstrAccess::isXmmVirtual(src, fn)), src);
                        act.seq.push_back(Instr::reload(t, T));
                        act.seq.push_back(Instr::spill(t, S));
                        CFG_DEBUG_PRINT("SpilledPhiLower",
                            "    [slot-copy] phi v%d from %s: v%d is a phi of values in slot %d\n",
                            static_cast<int>(phi.rd.num()), blockId(pred).c_str(), static_cast<int>(src.num()), T);
                    } else {
                        act.seq.push_back(Instr::spill(src, S));
                    }
                    ++numEdgeStores_;
                    actions.push_back(std::move(act));
                }
                ++numPhisLowered_;
            } else {
                // (b) register phi: any input that is a spilled phi
                // must be reloaded on its edge.
                for (size_t pi = 0; pi < nPred; ++pi) {
                    VReg src = phi.callArgs[pi];
                    if (src == NO_REG) continue;
                    auto pit = spilledPhi.find(src);
                    if (pit == spilledPhi.end()) continue;
                    CFGBlock* pred = B->predecessors[pi];
                    if (!pred->reachable) continue;
                    VReg u = freshLike(pit->second.cls, src);
                    EdgeAction act;
                    act.pred = pred;
                    act.succ = B;
                    act.seq.push_back(
                        Instr::reload(u, pit->second.slot));
                    act.patchPhiRd = phi.rd;
                    act.patchVReg = u;
                    ++numUseReloads_;
                    actions.push_back(std::move(act));
                }
            }
        }
    }
}

    // 4. Apply edge actions, with loop-aware spilled-phi store
    // placement. A pure spilled-phi store `spill(src,S)` whose
    // `src` is DEFINED in the predecessor is SUNK to immediately after
    // that def instead of batched at the predecessor tail. Otherwise
    // every loop-carried `a_i_next = a_i + x` stays live from its
    // mid-body def to a batched N-store at the latch -- an unavoidable
    // N-wide clique that no amount of spilling/iterating can remove.
    // Sinking makes
    // each `a_i_next` live ~1 instruction, never co-live with the
    // others, so the N loop-carried reductions colour trivially. `src`
    // is strict-SSA over the spilled subset (one def, not modified
    // after), so the stored value is identical to the edge-tail store.
    // Non-sinkable actions — reload+spill of an already-spilled src,
    // and register-phi input reloads (patchPhi set) — keep the
    // edge-tail placement (no register def in `pred` to anchor to).
long PhiLowerRun::lastDefIndexInPred(BasicBlock* p, VReg v) {
        long last = -1;
        for (size_t i = 0; i < p->instructions.size(); ++i) {
            const Instruction& in = p->instructions[i];
            if (in.op == OpRegistry::PHI) continue;  // phi defs sink to head
            if (InstrAccess::getDef(in) == v) last = static_cast<long>(i);
        }
        return last;  // -1 => not defined here -> keep at edge
}

// The index of the edge `from -> s` among s's predecessors (the phis' input position).
size_t PhiLowerRun::predIndex(CFGBlock* s, CFGBlock* from) {
    size_t pi = 0;
    while (pi < s->predecessors.size() && s->predecessors[pi] != from) ++pi;
    return pi;
}

    // Sink-site finder. The sink above only fires when `src` is
    // defined in the edge's immediate predecessor. But a for-loop has a
    // separate increment/advance block between the body and the header:
    // `body -> advance -> header`. The loop-carried reductions `a_i_next`
    // are defined in the BODY, while the phi's back-edge predecessor is
    // the ADVANCE block, so lastDefIndexInPred(advance, a_i_next) == -1
    // and every store batched at the advance tail — leaving all N
    // `a_i_next` co-live from their body def to the latch (the residual
    // N-clique that defeats colouring at N>=16, e.g. pressure(16)). Walk
    // up the unique single-successor chain ending at `pred` to find the
    // block that actually defines `src`; the chain condition (each
    // ancestor's only successor is the next chain block) guarantees the
    // sunk store stays unconditionally on the path to this edge, and
    // `src` is strict-SSA over the spilled subset (one def), so the
    // stored value is identical to the edge-tail store.
    // A SUNK STORE REACHES EVERY PATH OUT OF ITS SITE, not only the edge it serves. Moved
    // to `src`'s def, `spill(src, S)` also runs on the way to any other successor of the
    // blocks between there and the edge -- and S still holds its previous occupant, the
    // spilled phi's value, which may be read on exactly those paths. The edge placement
    // (4a) splits a critical edge for the same reason, and the sink needs a guard too.
    //
    // E.g. `rep = src[p]` after `++p`: an address fold reindexes the load as `p` + 1,
    // keeping the loop phi `p` live into `if.then` past `p+1`'s def; with the back-edge
    // store of `p+1` sunk to that def, before the branch, `if.then` would reload `p` from
    // the slot and read `p+1`.
    //
    // So: slot liveness over the pre-mutation IR. A slot is READ by a RELOAD of it or by any
    // use of a spilled phi homed there (those uses become reloads below), including as a phi
    // input on an edge; it is WRITTEN by a SPILL of it or by a spilled phi's definition.
void PhiLowerRun::slotsRead(const Instruction& in, std::vector<int32_t>& out) {
        out.clear();
        if (in.op == OpRegistry::RELOAD) { out.push_back(in.spillSlot()); return; }
        if (in.op == OpRegistry::PHI) return;   // phi inputs are read on their EDGE
        VRegList us;
        InstrAccess::getUses(in, us);
        for (VReg u : us) {
            auto it = spilledPhi.find(u);
            if (it != spilledPhi.end()) out.push_back(it->second.slot);
        }
}

int32_t PhiLowerRun::slotWritten(const Instruction& in) {
        if (in.op == OpRegistry::SPILL && !spilledPhi.count(in.rs1)) return in.spillSlot();
        if (in.op == OpRegistry::PHI) {
            auto it = spilledPhi.find(in.rd);
            if (it != spilledPhi.end()) return it->second.slot;
        }
        return -1;
}

// Slots a phi of `s` reads on the edge `from -> s`.
std::vector<int32_t> PhiLowerRun::edgeSlotsRead(CFGBlock* from, CFGBlock* s) {
        std::vector<int32_t> out;
        const size_t pi = predIndex(s, from);
        for (const auto& phi : s->irBlock->instructions) {
            if (phi.op != OpRegistry::PHI) break;
            if (pi >= phi.callArgs.size()) continue;
            auto it = spilledPhi.find(phi.callArgs[pi]);
            if (it != spilledPhi.end()) out.push_back(it->second.slot);
            // An input that lives in a SPILL SLOT is read through it on this edge: reloaded into
            // the phi (a register phi, or a spilled one's slot-to-slot copy), or, already in the
            // phi's own slot (the elided "already THERE" store), received in place. Both count.
            // Missing the first, one edge feeding two phis loses a value (`pa = row ? a : b;
            // pb = row ? b : a`, b class-shared with pa's slot: pa's store of a lands in that
            // slot ahead of pb's reload of b from it). Missing the second, the in-place case
            // reads dead along the input's whole path, so a sibling edge's store sunk ahead of
            // a shared branch can overwrite it in transit.
            auto sit = slotOf.find(phi.callArgs[pi]);
            if (sit != slotOf.end()) out.push_back(sit->second);
        }
        return out;
}

    // The slots live into each block: the least fixpoint of
    //   in(b) = gen(b) | (out(b) - kill(b)),  out(b) = U over reachable succs s of
    //   (in(s) | the slots b -> s's phis read on that edge),
    // where gen / kill compose the backward walk `live -= written; live |= read` over the
    // block: kill is every slot written, gen every slot read at an instruction no earlier
    // instruction of the block writes (an instruction's own write does not hide its read).
    // A worklist over dense slot indices reaches it without re-walking every block's
    // instructions every round, which a round-robin would (quadratic in the function).
void PhiLowerRun::buildSlotLiveness() {
    {
        CFG_PASS_TIME("PhiLower::SlotLiveness");
        const size_t nb = cfg.numBlocks();
        auto indexOf = [&](int32_t slot) {
            auto it = slotIndex.find(slot);
            if (it != slotIndex.end()) return it->second;
            const size_t i = slotIndex.size();
            slotIndex.emplace(slot, i);
            return i;
        };
        std::vector<std::vector<size_t>> genOf(nb), killOf(nb);
        // Per block, (successor, slots its phis read on that edge).
        std::vector<std::vector<std::pair<CFGBlock*, std::vector<size_t>>>> edgeReads(nb);
        std::vector<int32_t> rd;
        for (auto& bp : cfg.blocks) {
            CFGBlock* b = bp.get();
            if (!b->reachable || !b->irBlock) continue;
            FlatSet<int32_t> written;
            for (const Instruction& in : b->irBlock->instructions) {
                slotsRead(in, rd);
                for (int32_t slot : rd)
                    if (!written.count(slot)) genOf[b->id].push_back(indexOf(slot));
                const int32_t w = slotWritten(in);
                if (w >= 0 && written.insert(w).second) killOf[b->id].push_back(indexOf(w));
            }
            for (CFGBlock* s : b->successors) {
                if (!s || !s->reachable) continue;
                std::vector<size_t> e;
                for (int32_t slot : edgeSlotsRead(b, s)) e.push_back(indexOf(slot));
                edgeReads[b->id].push_back({s, std::move(e)});
            }
        }
        const size_t numSlots = slotIndex.size();
        slotLiveIn.assign(nb, BitVector(numSlots));
        std::vector<BitVector> gen(nb, BitVector(numSlots)), kill(nb, BitVector(numSlots));
        for (size_t b = 0; b < nb; ++b) {
            for (size_t i : genOf[b]) gen[b].set(i);
            for (size_t i : killOf[b]) kill[b].set(i);
        }
        solveBackward(cfg, [&](CFGBlock* b) {
            BitVector live(numSlots);
            for (const auto& [s, e] : edgeReads[b->id]) {
                live |= slotLiveIn[s->id];
                for (size_t i : e) live.set(i);
            }
            live -= kill[b->id];
            live |= gen[b->id];
            if (live == slotLiveIn[b->id]) return false;
            slotLiveIn[b->id] = std::move(live);
            return true;
        });
    }
}

bool PhiLowerRun::slotLiveInto(const CFGBlock* b, int32_t slot) {
        auto it = slotIndex.find(slot);
        return it != slotIndex.end() && slotLiveIn[b->id].test(it->second);
}

    // WHAT A SLOT MUST HOLD, not only whether it is read. Every edge into a spilled phi homed
    // in S needs S to hold that edge's input when the edge is taken -- a requirement on the
    // VALUE, which the liveness above cannot carry: until this pass places the edge's store,
    // nothing in the IR reads S there, so S reads dead along the whole path to that edge.
    //
    // E.g. one block feeding two phis that share a slot along two exits, both stores sunk
    // to their defs in that block: the path through the first exit arrives holding the
    // second store's value. Judged alone, neither sink sees the requirement the other's
    // edges place on the slot.
    //
    // needIn(b)[S] = the values some edge reachable from b's entry needs S to hold, before
    // anything writes S. Backward: out(b) = U over succs s of (needIn(s) | the values the
    // edge b -> s needs); in(b) = out(b) minus every slot b writes.
bool PhiLowerRun::addNeed(SlotNeeds& n, int32_t slot, VReg v) {
        std::vector<VReg>& vs = n[slot];
        if (std::find(vs.begin(), vs.end(), v) != vs.end()) return false;
        vs.push_back(v);
        return true;
}

// (slot, value) pairs the phis of `s` need on the edge `from -> s`.
std::vector<std::pair<int32_t, VReg>> PhiLowerRun::edgeNeeds(CFGBlock* from, CFGBlock* s) {
        std::vector<std::pair<int32_t, VReg>> out;
        const size_t pi = predIndex(s, from);
        for (const auto& phi : s->irBlock->instructions) {
            if (phi.op != OpRegistry::PHI) break;
            if (pi >= phi.callArgs.size() || phi.callArgs[pi] == NO_REG) continue;
            auto own = spilledPhi.find(phi.rd);
            if (own != spilledPhi.end()) out.push_back({own->second.slot, phi.callArgs[pi]});
        }
        return out;
}

void PhiLowerRun::buildSlotNeeds() {
    needIn.assign(cfg.numBlocks(), SlotNeeds{});
    {
        CFG_PASS_TIME("PhiLower::SlotNeeds");
        const size_t nb = cfg.numBlocks();
        std::vector<FlatSet<int32_t>> writes(nb);
        for (auto& bp : cfg.blocks) {
            CFGBlock* b = bp.get();
            if (!b->reachable || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                const int32_t w = slotWritten(in);
                if (w >= 0) writes[b->id].insert(w);
            }
        }
        solveBackward(cfg, [&](CFGBlock* b) {
            SlotNeeds in;
            for (CFGBlock* s : b->successors) {
                if (!s || !s->reachable || !s->irBlock) continue;
                for (const auto& [slot, vs] : needIn[s->id])
                    if (!writes[b->id].count(slot))
                        for (VReg v : vs) addNeed(in, slot, v);
                for (const auto& [slot, v] : edgeNeeds(b, s))
                    if (!writes[b->id].count(slot)) addNeed(in, slot, v);
            }
            bool grew = false;
            for (const auto& [slot, vs] : in)
                for (VReg v : vs) grew |= addNeed(needIn[b->id], slot, v);
            return grew;
        });
    }
}

// WHERE EACH VALUE IS DEFINED, in the pre-mutation IR: a phi or a parameter at index -1.
void PhiLowerRun::buildDefAt() {
    am.getResult<DominanceAnalysis>(cfg);   // void result; queried statically below
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock) continue;
        const auto& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const VReg d = InstrAccess::getDef(ins[i]);
            if (d != NO_REG)
                defAt.emplace(d, std::make_pair(b, ins[i].op == OpRegistry::PHI ? -1L : long(i)));
        }
    }
}

// Is `w` defined BEFORE the point `at` of block `site` on every path to it?
bool PhiLowerRun::definedBefore(VReg w, CFGBlock* site, size_t at) {
        auto it = defAt.find(w);
        if (it == defAt.end()) return true;   // a parameter: defined at entry
        CFGBlock* db = it->second.first;
        if (db == site) return it->second.second < long(at);
        return DominanceAnalysis::dominates(db, site);
}

// Does a path that the store of `v`, sunk to `at` in `site`, leaks onto through the edge
    // `x -> s` need S to hold some other value `w` -- and get it from a store that runs
    // BEFORE this one? Only then is the leak a clobber.
    //
    // ORDER IS THE WHOLE QUESTION. The store that gives that path its `w` is either on its
    // edge, which runs after any leak, or sunk to `w`'s own def, and a sunk store's chain
    // has single predecessors below its def, so its def DOMINATES every block of that chain
    // -- the only blocks a leak could share with it. So it runs first exactly when `w` is
    // defined before the sink point. Refusing every other `w` as well would keep a store at
    // its edge, and split the edge for it, where sinking was sound.
bool PhiLowerRun::needsOtherThan(CFGBlock* x, CFGBlock* s, int32_t S, VReg v,
                                 CFGBlock* site, size_t at) {
        for (const auto& [slot, w] : edgeNeeds(x, s))
            if (slot == S && w != v && definedBefore(w, site, at)) return true;
        auto it = needIn[s->id].find(S);
        if (it == needIn[s->id].end()) return false;
        for (VReg w : it->second)
            if (w != v && definedBefore(w, site, at)) return true;
        return false;
}

// `chain` runs from the sink block to `pred`; the store lands at `sinkIdx` of its first
// block. Safe iff nothing reads or rewrites S between there and the edge, and S is not
// live into any successor the store reaches that is off the chain.
bool PhiLowerRun::sinkIsSafe(const std::vector<CFGBlock*>& chain, size_t sinkIdx,
                             CFGBlock* succ, int32_t S, VReg src) {
        std::vector<int32_t> rd;
        for (size_t c = 0; c < chain.size(); ++c) {
            CFGBlock* x = chain[c];
            const auto& ins = x->irBlock->instructions;
            for (size_t i = (c == 0 ? sinkIdx : 0); i < ins.size(); ++i) {
                if (ins[i].op == OpRegistry::PHI) continue;
                slotsRead(ins[i], rd);
                if (std::find(rd.begin(), rd.end(), S) != rd.end()) return false;
                if (slotWritten(ins[i]) == S) return false;
            }
            CFGBlock* next = c + 1 < chain.size() ? chain[c + 1] : succ;
            // The edge itself: another phi reading S on it reads it AFTER a sunk store.
            if (next == succ) {
                const std::vector<int32_t> e = edgeSlotsRead(x, succ);
                if (std::find(e.begin(), e.end(), S) != e.end()) return false;
            }
            for (CFGBlock* s : x->successors) {
                if (!s || !s->reachable || s == next) continue;
                if (slotLiveInto(s, S)) return false;
                const std::vector<int32_t> e = edgeSlotsRead(x, s);
                if (std::find(e.begin(), e.end(), S) != e.end()) return false;
                if (needsOtherThan(x, s, S, src, chain[0], sinkIdx)) return false;
            }
        }
        return true;
}

// Whether `outer` is `inner` or one of its enclosing loops (no loop encloses every loop).
static bool loopEnclosesOrIs(const LoopInfo* outer, const LoopInfo* inner) {
        for (const LoopInfo* l = inner; l; l = l->parent)
            if (l == outer) return true;
        return outer == nullptr;
}

std::pair<BasicBlock*, size_t> PhiLowerRun::findSinkSite(CFGBlock* pred, CFGBlock* succ,
                                                         VReg src, int32_t S) {
        std::vector<CFGBlock*> chain;   // collected from `pred` upward
        CFGBlock* b = pred;
        for (int guard = 0; b && guard < 8; ++guard) {
            // Never into a loop the edge leaves: the edge runs once an exit, a block in that loop
            // every iteration (a loop's live-out accumulator, stored for an exit phi, was stored
            // on every pass of its loop). BeladySpiller's store placement refuses the same move.
            if (!loopEnclosesOrIs(b->loop, succ->loop)) {
                CFG_DEBUG_PRINT("SpilledPhiLower",
                    "    [walk] v%d: %s is in a loop the edge to %s leaves -> keep at edge\n",
                    static_cast<int>(src.num()), blockId(b).c_str(), blockId(succ).c_str());
                return {nullptr, 0};
            }
            chain.push_back(b);
            long d = lastDefIndexInPred(b->irBlock, src);
            CFG_DEBUG_PRINT("SpilledPhiLower",
                "    [walk] src v%d @%s: lastDef=%ld preds=%zu succs=%zu\n",
                static_cast<int>(src.num()), blockId(b).c_str(), d,
                b->predecessors.size(), b->successors.size());
            if (d >= 0) {
                std::reverse(chain.begin(), chain.end());
                const size_t at = static_cast<size_t>(d) + 1;
                if (!sinkIsSafe(chain, at, succ, S, src)) {
                    CFG_DEBUG_PRINT("SpilledPhiLower",
                        "    [walk] v%d: slot %d still read off the edge's path -> keep at edge\n",
                        static_cast<int>(src.num()), (int)S);
                    return {nullptr, 0};
                }
                return {b->irBlock, at};
            }
            if (b->predecessors.size() != 1) break;
            CFGBlock* p = b->predecessors[0];
            if (!p || !p->reachable) break;
            // A multi-successor block may be crossed (the loop ROTATION guard sits between a
            // body and its latch); sinkIsSafe decides whether the store may reach its
            // other successors.
            b = p;
        }
        return {nullptr, 0};
}

// Per-pred sunk stores: (afterIdx, instr). Computed on the
// pre-mutation IR; applied (4b) high->low so earlier indices stay
// valid, and BEFORE 4a: the edge sequences go ahead of the spiller's
// connect code, which defines registers, so after them a def index
// could have moved. 4a finds its own place on the IR it inserts into,
// and splitting an edge moves no instruction of a block. The rest stay
// edge actions.
void PhiLowerRun::planSinks() {
    for (auto& a : actions) {
        const bool pureStore =
            a.patchPhiRd == NO_REG && a.seq.size() == 1 &&
            a.seq[0].op == OpRegistry::SPILL && a.seq[0].rs1 != NO_REG;
        if (pureStore) {
            auto [sinkBB, sinkIdx] = findSinkSite(a.pred, a.succ, a.seq[0].rs1, a.seq[0].spillSlot());
            if (cfgDebugActive()) {
                std::string loc = sinkBB
                    ? (std::string(sinkBB->label) + " @" + std::to_string(sinkIdx))
                    : std::string("EDGE-TAIL");
                CFG_DEBUG_PRINT("SpilledPhiLower",
                    "  [sink] store v%d -> slot %d (edge pred %s, succ %s) -> %s\n",
                    static_cast<int>(a.seq[0].rs1.num()), a.seq[0].spillSlot(),
                    blockId(a.pred).c_str(),
                    blockId(a.succ).c_str(), loc.c_str());
            }
            if (sinkBB) {
                sinks[sinkBB].push_back({sinkIdx, a.seq[0]});
                continue;
            }
        }
        edgeActions.push_back(&a);
    }
}

    // 4a. Non-sinkable: existing edge-grouped placement. NO
    // critical-edge splitting (see cfgEdgeInsertPoint): the sequence
    // goes before the branch that takes the pred->succ edge; no CFG
    // mutation, so surviving register phis keep their
    // callArgs↔predecessors alignment.
    // Grouped in first-seen order, which `actions` fixes. A map keyed by the block
    // pointers would iterate in heap-address order, and this order numbers the split
    // blocks and orders the sequences inserted into one pred, so the pmod bytes
    // would depend on allocation.
void PhiLowerRun::groupEdgeActions() {
    for (EdgeAction* a : edgeActions) {
        auto p = std::find_if(byEdge.begin(), byEdge.end(),
                              [&](const auto& e) { return e.first == a->pred; });
        if (p == byEdge.end()) p = byEdge.insert(byEdge.end(), {a->pred, {}});
        auto s = std::find_if(p->second.begin(), p->second.end(),
                              [&](const auto& e) { return e.first == a->succ; });
        if (s == p->second.end()) s = p->second.insert(p->second.end(), {a->succ, {}});
        s->second.push_back(a);
    }
}

// Where a STORE-ONLY edge sequence goes in `block`, given the edge's insertion point `at`:
// ahead of the run of the spiller's connect code for the same edge that ends there. A store
// ends its source's register range and the connect code starts others, so placing the
// stores after it holds both sets live at once -- a loop preheader reloading five live-ins
// under three slot-routed phi arguments peaked at 18 GPRs where the spiller had budgeted 15,
// and colouring failed SATURATED. The spiller budgets the edge as if every phi took its
// input first. Its connect code is reloads, rematerialized constants and addresses
// (isRematRootInstr: no register or changeable memory read) and register copies: a back
// edge reloading five values and rematerializing a frame address copied into a register
// phi, under eight slot-routed phi arguments, held 16 GPRs. An instruction is stepped over
// only when it reads no slot the sequence writes and defines no register the sequence
// stores.
size_t PhiLowerRun::storesAheadOfConnectCode(const InstrVec& block, size_t at, const InstrVec& seq) {
    for (const auto& in : seq)
        if (in.op != OpRegistry::SPILL) return at;
    std::vector<int32_t> rd;
    size_t p = at;
    while (p > 0) {
        const Instruction& r = block[p - 1];
        const bool connect = r.op == OpRegistry::RELOAD || isRematRootInstr(r) ||
                             InstrAccess::moveSource(r) != NO_REG;
        if (!connect) break;
        slotsRead(r, rd);
        bool independent = true;
        for (const auto& s : seq)
            if (std::find(rd.begin(), rd.end(), s.spillSlot()) != rd.end() || s.rs1 == r.rd)
                independent = false;
        if (!independent) break;
        --p;
    }
    return p;
}

void PhiLowerRun::applyEdgeActions() {
    std::vector<EdgeInsertion> splits;
    for (auto& [pred, succMap] : byEdge) {
        for (auto& [succ, group] : succMap) {
            // The edge's copies are ONE parallel copy (every phi takes its input at once), so
            // every read precedes every write: all the RELOADs (each into a fresh temp), then
            // the stores. In action order, a phi's store into a slot could run ahead of a
            // sibling phi's reload of the value that slot held.
            InstrVec seq;
            for (EdgeAction* a : group)
                for (auto& in : a->seq)
                    if (in.op == OpRegistry::RELOAD) seq.push_back(in);
            for (EdgeAction* a : group)
                for (auto& in : a->seq)
                    if (in.op != OpRegistry::RELOAD) seq.push_back(in);
            // A spilled-phi slot store placed before pred's branch LEAKS onto
            // pred's sibling successors when pred->succ is a CRITICAL edge
            // (pred has >1 successor AND succ has >1 predecessor). The
            // cfgEdgeInsertPoint argument ("dead on the sibling path,
            // overwritten before succ reads it") is FALSE when the slot is
            // also read by another phi reached off the sibling path: a store
            // leaked onto the sibling edge can reach an OUTER phi's reload.
            // So a critical edge gets a block of its own, by the shared edge
            // helper, which also re-keys every phi to it.
            const bool critical = pred->successors.size() > 1 &&
                                  succ->predecessors.size() > 1;
            if (critical) {
                splits.push_back(EdgeInsertion{ pred, succ, std::move(seq) });
            } else {
                auto& pInstrs = pred->irBlock->instructions;
                size_t at = storesAheadOfConnectCode(
                    pInstrs, cfgEdgeInsertPoint(*pred->irBlock, succ->irBlock), seq);
                pInstrs.insert(pInstrs.begin() + at,
                               seq.begin(), seq.end());
                arrivesFrom[{ pred, succ }] = pred;
            }
        }
    }
    if (splits.empty()) return;
    const std::vector<CFGBlock*> made = insertOnSplitEdges(cfg, splits, "spillphi.split", "SpilledPhiLower");
    for (size_t i = 0; i < made.size(); ++i) {
        arrivesFrom[{ splits[i].pred, splits[i].succ }] = made[i];
        CFG_DEBUG_PRINT("SpilledPhiLower", "  [SPLIT] %s -> %s through %s, %zu instruction(s)\n",
                        blockId(splits[i].pred).c_str(), blockId(splits[i].succ).c_str(),
                        blockId(made[i]).c_str(), splits[i].instrs.size());
    }
    didSplit = true;
}

// 4b. Sunk stores: insert each immediately after its def. Per
// block, highest index first so lower indices stay valid.
void PhiLowerRun::applySinks() {
    for (auto& [bb, lst] : sinks) {
        std::sort(lst.begin(), lst.end(),
                  [](const std::pair<size_t, Instruction>& x,
                     const std::pair<size_t, Instruction>& y) {
                      return x.first > y.first;
                  });
        for (auto& [pos, instr] : lst) {
            size_t p = std::min(pos, bb->instructions.size());
            bb->instructions.insert(bb->instructions.begin() + p, instr);
        }
    }
}

    // 4c. Patch kept-phi inputs to the freshly reloaded vregs, after every 4a/4b insert
    // (they reallocate blocks' instructions), finding each phi by (succ, rd) and its input
    // by the block the edge now arrives from: a split re-keys the phis, and rebuilding the
    // edges may reorder succ's predecessors.
void PhiLowerRun::patchKeptPhis() {
    for (EdgeAction* a : edgeActions) {
        if (a->patchPhiRd == NO_REG) continue;
        CFGBlock* from = arrivesFrom.at({ a->pred, a->succ });
        const auto& preds = a->succ->predecessors;
        const size_t at = static_cast<size_t>(std::find(preds.begin(), preds.end(), from) - preds.begin());
        if (at == preds.size())
            throw std::logic_error("SpilledPhiLower: " + blockId(from) + " is not a predecessor of " +
                                   blockId(a->succ));
        for (auto& in : a->succ->irBlock->instructions) {
            if (in.op == OpRegistry::PHI && in.rd == a->patchPhiRd) {
                in.callArgs.at(at) = a->patchVReg;
                break;
            }
        }
    }
}

// 5. Delete the spilled PHIs + their store-after-def SPILLs, and
// rematerialise every remaining direct use of a spilled-phi result
// via a fresh per-use reload. Split blocks added above contain only
// RELOAD/SPILL/JMP over fresh temporaries (never a spilled-phi
// vreg), so scanning them is harmless.
void PhiLowerRun::rewriteUses() {
    VRegList usesBuf;
    for (auto& blkUp : cfg.blocks) {
        CFGBlock* B = blkUp.get();
        if (!B->reachable) continue;
        auto& instrs = B->irBlock->instructions;
        InstrVec rebuilt;
        rebuilt.reserve(instrs.size());
        for (auto& in : instrs) {
            if (in.op == OpRegistry::PHI && in.rd != NO_REG &&
                spilledPhi.count(in.rd)) {
                continue;  // the phi is gone — value lives in its slot
            }
            if (in.op == OpRegistry::SPILL && in.rs1 != NO_REG &&
                spilledPhi.count(in.rs1)) {
                continue;  // its store-after-def — no def remains
            }
            if (in.op != OpRegistry::PHI) {
                usesBuf.clear();
                InstrAccess::getUses(in, usesBuf);
                VRegSet need;
                for (VReg u : usesBuf) {
                    if (spilledPhi.count(u)) need.insert(u);
                }
                for (VReg a : need) {
                    const PhiInfo& pi = spilledPhi[a];
                    VReg u = freshLike(pi.cls, a);
                    rebuilt.push_back(Instr::reload(u, pi.slot));
                    replaceVRegUse(in, a, u);
                    ++numUseReloads_;
                }
            }
            rebuilt.push_back(in);
        }
        instrs = std::move(rebuilt);
    }
}


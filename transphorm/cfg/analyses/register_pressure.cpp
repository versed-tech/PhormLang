#include <transphorm/cfg/analyses/register_pressure.h>

#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>       // widerThanXmm
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>   // x64::NUM_GPRS

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>     // CFG_PASS_TIME
#include <transphorm/ir_access.h>          // InstrAccess::getDef
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>           // cold-by-freq, spare-encl-hot-*

#include <transphorm/cfg/analyses/block_frequency.h>       // BlockFrequencyAnalysis::freq (LoopHotness)
#include <transphorm/cfg/analyses/dominance.h>             // DominanceAnalysis::dominates (LoopHotness)
#include <transphorm/cfg/analyses/interference_rules.h>    // ifrules::CopyValues (ValueSeats)
#include <transphorm/cfg/analyses/kept_liveness.h>         // KeptLiveness (computePressureKept)
#include <transphorm/cfg/analyses/regional_liveness.h>     // RegionalLivenessResult
#include <transphorm/cfg/analysis.h>           // AnalysisManager
#include <transphorm/cfg/cfg_debug.h>          // blockId

#include <cstdio>
#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

Flag kColdCallsUnbound{"cold-calls-unbound", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "a call run on fewer than cold-freq-pct of its loop's iterations does not hold the values crossing it to callee-saved registers over their whole range. Default ON"};

void collectRegionDefsUses(const std::vector<CFGBlock*>& region,
                           VRegSet& defs,
                           VRegSet& uses) {
    for (CFGBlock* B : region) {
        if (!B->reachable || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defs.insert(d);
            VRegList us;
            InstrAccess::getUses(in, us);
            for (VReg u : us) if (u != NO_REG) uses.insert(u);
            if (in.op == OpRegistry::PHI)
                for (VReg a : in.callArgs) if (a != NO_REG) uses.insert(a);
        }
    }
}

// The copy roots in `slot`, built from the CFG the first time a walk asks: one build per
// liveness the walk reads (SsaLivenessResult / KeptLiveness::seatValues), not one per walk.
static const ifrules::CopyValues* cachedSeatValues(std::shared_ptr<const ifrules::CopyValues>& slot,
                                                   const CFG& cfg) {
    if (!slot) {
        CFG_PASS_TIME("Pressure::CopyValuesBuild");
        slot = std::make_shared<const ifrules::CopyValues>(ifrules::buildCopyValues(cfg));
    }
    return slot.get();
}

// The live set at each point of a block, from the analysis: the regional rows when they
// were built, else the flat ones.
struct AnalysisRows {
    const SsaLivenessResult* live;
    const RegionalLivenessResult* regional;
    const CFGBlock* block = nullptr;
    bool has() const { return live != nullptr; }   // `regional` is never set without it
    const ifrules::CopyValues* seatValues(const CFG& cfg) const {
        return live ? cachedSeatValues(live->seatValues, cfg) : nullptr;
    }
    void enterBlock(const CFGBlock* B) { block = B; }
    template <typename F> void forEachLive(size_t i, F&& f) const {
        forEachLiveVReg(*live, regional, block, i, f);
    }
    bool isLive(size_t i, VReg v) const { return isLiveVReg(*live, regional, block, i, v); }
};

// The same sets over kept rows (KeptLiveness). A block no edit has written reads the
// analysis's own rows, which are exact for it and compressed; one an edit re-solved has
// its points walked back from its kept live-out once, then served FORWARD, since the walk
// below records the first point that reaches each peak.
struct KeptRows {
    const CFG& cfg;
    const KeptLiveness& kept;
    AnalysisRows analysis;
    bool fromAnalysis = false;
    std::vector<BitVector> rows;
    bool has() const { return true; }
    const ifrules::CopyValues* seatValues(const CFG& c) const { return cachedSeatValues(kept.seatValues, c); }
    void enterBlock(const CFGBlock* B) {
        fromAnalysis = kept.analysisRowsHold(*B);
        if (fromAnalysis) { analysis.enterBlock(B); return; }
        rows.assign(B->irBlock->instructions.size() + 1, BitVector());
        kept.forEachPoint(cfg, *B, [&](size_t idx, const BitVector& cur) { rows[idx] = cur; });
    }
    template <typename F> void forEachLive(size_t i, F&& f) const {
        if (fromAnalysis) { analysis.forEachLive(i, f); return; }
        rows[i].forEachSetBit([&](size_t v) { f(cfg.function->regOf(VRegId{static_cast<uint32_t>(v)})); });
    }
    bool isLive(size_t i, VReg v) const {
        if (fromAnalysis) return analysis.isLive(i, v);
        return v.num() < rows[i].size() && rows[i].test(v.num());
    }
};

template <typename Rows>
static PressureResult pressureWalk(CFG& cfg, const Function* fn, Rows& rows,
                                   const PressureBudget& budget, const PressurePolicy& policy) {
    PressureResult R;
    const bool split = policy.defsInRegion != nullptr;
    bool over = false;
    ifrules::CopyValues built;
    ValueSeats seats;
    if (pressureSeatsCopyValues()) {
        // The roots are a whole-function build. Built here per walk, every gate asking once
        // per loop (remat hoist, LICM, unroll, fp-const-fold, ...) was loops x function
        // (growth exponent 2.02 on a generated program of container calls), so they are
        // cached on the liveness they are read with.
        seats.values = policy.values ? policy.values : rows.seatValues(cfg);
        if (!seats.values) {
            built = ifrules::buildCopyValues(cfg);
            seats.values = &built;
        }
    }

    // Blocks to walk, IN ORDER: the region's block list, or all of cfg.blocks.
    std::vector<CFGBlock*> blocks;
    if (policy.region) {
        blocks = *policy.region;
    } else {
        blocks.reserve(cfg.blocks.size());
        for (auto& blk : cfg.blocks) blocks.push_back(blk.get());
    }

    auto settled = [&]() {
        if (over && policy.earlyExitOverBudget) return true;
        const PressureBudget* e = policy.enough;
        return e && R.peakGpr >= e->gpr && R.peakXmm >= e->xmm && R.peakMask >= e->mask;
    };
    for (CFGBlock* B : blocks) {
        if (settled()) break;
        if (!B || !B->reachable || !B->irBlock) continue;
        const auto& instrs = B->irBlock->instructions;
        const size_t n = instrs.size();
        if (rows.has()) rows.enterBlock(B);

        std::vector<VReg> gprLive, xmmLive;   // collected only when policy.onPoint is set
        for (size_t i = 0; i <= n; ++i) {
            if (settled()) break;
            uint32_t g = 0, x = 0, m = 0, gCallee = 0, xCallee = 0, mCallee = 0;
            uint32_t gI = 0, gL = 0, xI = 0, xL = 0;
            if (policy.onPoint) { gprLive.clear(); xmmLive.clear(); }
            seats.nextPoint();
            auto count = [&](VReg vr) {
                if (!x64::isVirtualReg(vr) && !policy.countPhysical) return;
                if (policy.include && !policy.include(vr)) return;
                if (InstrAccess::isMaskVirtual(vr, fn)) {
                    if (seats.firstOfValue(vr)) {
                        ++m;
                        if (policy.calleeMask && policy.calleeMask->count(vr)) ++mCallee;
                    }
                    return;
                }
                const bool isX = InstrAccess::isXmmVirtual(vr, fn);
                // The lists name every live vreg; a copy of a value already seated takes no seat.
                if (policy.onPoint) (isX ? xmmLive : gprLive).push_back(vr);
                if (x64::isVirtualReg(vr) && !seats.firstOfValue(vr)) return;
                if (isX) {
                    ++x;
                    if (policy.calleeXmm && policy.calleeXmm->count(vr)) ++xCallee;
                    if (split) { if (policy.defsInRegion->count(vr)) ++xL; else ++xI; }
                } else {
                    ++g;
                    if (policy.calleeGpr && policy.calleeGpr->count(vr)) ++gCallee;
                    if (split) { if (policy.defsInRegion->count(vr)) ++gL; else ++gI; }
                }
            };

            // Live-BEFORE point i (belady's per-point live set).
            VReg d = (i < n) ? InstrAccess::getDef(instrs[i]) : NO_REG;
            bool defAlreadyLive = true;
            if (rows.has()) {
                rows.forEachLive(i, count);
                if (x64::isVirtualReg(d)) defAlreadyLive = rows.isLive(i, d);
            }

            if (policy.colourerClique) {
                // The colourer's second clique at a def: what is live where its partners are
                // read off, the def, and every source it is forced to interfere with even
                // though that source dies here. The point keeps the larger of the two per
                // class; the callee and split counts stay the live-before set's.
                if (i < n && x64::isVirtualReg(d) && rows.has()) {
                    const uint32_t gBefore = g, xBefore = x, mBefore = m;
                    const std::vector<VReg> gprBefore = gprLive, xmmBefore = xmmLive;
                    const uint32_t gc = gCallee, xc = xCallee, mc = mCallee;
                    const uint32_t gi = gI, gl = gL, xi = xI, xl = xL;
                    g = x = m = 0;
                    if (policy.onPoint) { gprLive.clear(); xmmLive.clear(); }
                    seats.nextPoint();
                    const size_t p = ifrules::defInterferePoint(instrs, i);
                    rows.forEachLive(p, count);
                    if (!rows.isLive(p, d)) count(d);
                    ifrules::forEachEarlyClobberSource(instrs[i], [&](VReg s) {
                        if (x64::isVirtualReg(s) && s != d && !rows.isLive(p, s)) count(s);
                    });
                    if (gBefore > g) { g = gBefore; if (policy.onPoint) gprLive = gprBefore; }
                    if (xBefore > x) { x = xBefore; if (policy.onPoint) xmmLive = xmmBefore; }
                    if (mBefore > m) m = mBefore;
                    gCallee = gc; xCallee = xc; mCallee = mc;
                    gI = gi; gL = gl; xI = xi; xL = xl;
                }
            // Pressure just AFTER defining at i: a def that is not already live
            // adds one register of its class (belady's refinement; the unroll walk
            // opts out with addDefAtPoint=false).
            } else if (policy.addDefAtPoint && i < n && x64::isVirtualReg(d) && !defAlreadyLive &&
                (!policy.include || policy.include(d)) && seats.firstOfValue(d)) {
                if (InstrAccess::isMaskVirtual(d, fn)) {
                    ++m;
                    if (policy.calleeMask && policy.calleeMask->count(d)) ++mCallee;
                } else if (InstrAccess::isXmmVirtual(d, fn)) {
                    ++x;
                    if (policy.calleeXmm && policy.calleeXmm->count(d)) ++xCallee;
                    if (split) { if (policy.defsInRegion->count(d)) ++xL; else ++xI; }
                } else {
                    ++g;
                    if (policy.calleeGpr && policy.calleeGpr->count(d)) ++gCallee;
                    if (split) { if (policy.defsInRegion->count(d)) ++gL; else ++gI; }
                }
            }

            if (g > R.peakGpr) { R.peakGpr = g; R.invGprAtPeak = gI; R.locGprAtPeak = gL; }
            if (x > R.peakXmm) { R.peakXmm = x; R.invXmmAtPeak = xI; R.locXmmAtPeak = xL; }
            if (m > R.peakMask) R.peakMask = m;
            if (gCallee > R.peakGprCallee) R.peakGprCallee = gCallee;
            if (xCallee > R.peakXmmCallee) R.peakXmmCallee = xCallee;
            if (mCallee > R.peakMaskCallee) R.peakMaskCallee = mCallee;

            if (policy.onPoint) policy.onPoint(PressurePoint{B, i, g, x, gCallee, gL, xL, gprLive, xmmLive});

            if (g > budget.gpr || x > budget.xmm || m > budget.mask || gCallee > budget.calleeGpr ||
                xCallee > budget.calleeXmm || mCallee > budget.calleeMask)
                over = true;
        }
    }
    R.overBudget = over;
    return R;
}

bool pressureSeatsCopyValues() {
    static const bool on = kPressureCopyValues.asBool() && kValueInterference.asBool();
    return on;
}

bool ValueSeats::firstOfValue(VReg v) {
    if (!values) return true;
    const size_t r = values->rootOf(v).num();
    if (r >= stamp.size()) stamp.resize(r + 1, 0);
    if (stamp[r] == point) return false;
    stamp[r] = point;
    return true;
}

PressureResult computePressure(CFG& cfg, const Function* fn,
                               const SsaLivenessResult* live,
                               const RegionalLivenessResult* regional,
                               const PressureBudget& budget,
                               const PressurePolicy& policy) {
    // Liveness-source contract, enforced HERE so a violation is a diagnosis
    // rather than a segfault inside the walk.
    //
    // Under the regional gate (regionalAllocEnabled(), DEFAULT ON)
    // SsaLivenessResult deliberately does not build its flat per-point buffer,
    // and deliberately does NOT substitute a zero-filled stub (ssa_liveness.cpp):
    // a stray flat accessor under the gate is a bug to fix at the call site.
    // liveBefore() would then build a BitVectorView over liveWords_.data() (null)
    // + an offset, and forEachSetBit would walk it. The production callers --
    // belady, licm, loop_unroll -- pass `live->regionalIfEnabled(cfg, am)`.
    if (!regional && (!live || live->liveWordsEmpty())) {
        throw std::runtime_error(
            "computePressure: no usable liveness source -- `regional` is null and "
            "the flat per-point buffer is empty (the regional gate is on, so it "
            "was never built). Pass "
            "`live->regionalIfEnabled(cfg, am)` "
            "as the `regional` argument, as belady/licm/loop_unroll do.");
    }
    AnalysisRows rows{live, regional};
    return pressureWalk(cfg, fn, rows, budget, policy);
}

PressureResult computePressureKept(CFG& cfg, const Function* fn, const KeptLiveness& kept,
                                   const PressureBudget& budget, const PressurePolicy& policy) {
    // Kept rows carry physical registers, which the regional rows leave out: counting
    // them would answer differently from computePressure on the same liveness.
    if (policy.countPhysical)
        throw std::logic_error("computePressureKept: countPhysical is not answered from kept rows");
    KeptRows rows{cfg, kept, AnalysisRows{kept.live.get(), kept.regional}, false, {}};
    return pressureWalk(cfg, fn, rows, budget, policy);
}

bool fitsWithDelta(const PressureResult& base, const PressureBudget& budget,
                   bool xmm, int dInv, int dLoc) {
    const uint32_t peak = xmm ? base.peakXmm : base.peakGpr;
    const uint32_t bud  = xmm ? budget.xmm : budget.gpr;
    if (bud == kNoPressureBudget) return true;   // no budget declared for this class
    const int64_t after = static_cast<int64_t>(peak) + dInv + dLoc;
    return after <= static_cast<int64_t>(bud);
}

PressureResult loopPeakPressure(CFG& cfg, const std::vector<CFGBlock*>& region,
                                const SsaLivenessResult* live,
                                const RegionalLivenessResult* regional,
                                bool discountTransit, bool countPhysical) {
    PressurePolicy pol;
    pol.region = &region;
    pol.addDefAtPoint = false;
    pol.countPhysical = countPhysical;
    VRegSet defs, uses;
    const Function* fn = cfg.function;
    if (discountTransit) pol.include = transitDiscountInclude(region, fn, defs, uses);
    return computePressure(cfg, fn, live, regional, PressureBudget{}, pol);
}

std::function<bool(VReg)> transitDiscountInclude(const std::vector<CFGBlock*>& region,
                                                 const Function* fn,
                                                 VRegSet& defs,
                                                 VRegSet& uses) {
    collectRegionDefsUses(region, defs, uses);
    return [&defs, &uses, fn](VReg vr) -> bool {
        // The discount is GPR's.
        if (InstrAccess::isXmmVirtual(vr, fn) || InstrAccess::isMaskVirtual(vr, fn)) return true;
        return defs.count(vr) != 0 || uses.count(vr) != 0;
    };
}

size_t maxColourMatching(const std::vector<ColorSet>& allowedOf, uint32_t k) {
    std::vector<int> holder(k, -1);   // colour -> index of the value seated there
    std::vector<char> visited(k, 0);
    std::function<bool(size_t)> seat = [&](size_t v) -> bool {
        for (uint32_t c = 0; c < k; ++c) {
            if (!allowedOf[v].contains(static_cast<int>(c)) || visited[c]) continue;
            visited[c] = 1;
            if (holder[c] < 0 || seat(static_cast<size_t>(holder[c]))) {
                holder[c] = static_cast<int>(v);
                return true;
            }
        }
        return false;
    };
    size_t seated = 0;
    for (size_t v = 0; v < allowedOf.size(); ++v) {
        std::fill(visited.begin(), visited.end(), static_cast<char>(0));
        if (seat(v)) ++seated;
    }
    return seated;
}

// Does this `#asm` block pin (in | out | clobber) every allocatable caller-saved register of
// `file`? Only then is a value live across it confined to callee-saved seats the way a call's
// is. With any volatile register left free it may take that one, and BeladySpill's per-site
// rule (the values resident across the block fit in k - |pins|) is the exact constraint.
static bool asmPinsAllCallerSaved(const Function* fn, const Instruction& I, RegCls file, uint32_t k) {
    const AsmBlockPayload* plp = fn ? fn->asmPayloadOf(I) : nullptr;
    if (!plp) return true;   // no payload to read: keep the conservative (call-like) treatment
    const PhysRegSet pinned = plp->pinned();
    switch (file) {
        case RegCls::Gpr:
            for (int r = 0; r < 16; ++r) {
                if (r == x64::RSP || x64::isCalleeSaved(static_cast<int8_t>(r))) continue;
                if (!pinned.contains(physGpr(r))) return false;
            }
            return true;
        case RegCls::Vec:
            return ((x64::vecCallerSavedColors() & ColorSet::below(k)) - x64::vecColorsOf(pinned)).empty();
        case RegCls::Mask:
            return (x64::kCallerSavedRegs.onlyFile(RegCls::Mask) - pinned).empty();
        case RegCls::Invalid:
            break;
    }
    throw std::logic_error("asmPinsAllCallerSaved: a register file out of range");
}

bool isCalleeConfiningSite(const Function* fn, const Instruction& I, RegCls file, uint32_t k) {
    static const bool partialPinsFree = kAsmPartialPinsNotCallee.asBool();
    // An ASM_BLOCK constrains a value spanning it exactly the way a call does -- the pins
    // are registers it may not use -- but only one that leaves NO volatile register free
    // confines a crosser to callee-saved seats; see asmPinsAllCallerSaved. Counting every
    // asm crosser over-fills the sub-budget: stable_array's `lzcnt` (in rcx, out rax) puts 13
    // values against 8 callee seats, and the spiller evicts a shelf-table base while rdx and
    // r8-r11 sit idle. (asm-partial-pins-not-callee off restores that for the GPRs.)
    if (I.op == Op::ASM_BLOCK)
        return (file == RegCls::Gpr && !partialPinsFree) || asmPinsAllCallerSaved(fn, I, file, k);
    switch (file) {
        case RegCls::Gpr:  return InstrAccess::isFullClobberCall(I.op);
        case RegCls::Vec:  return InstrAccess::clobbersCallerSavedVectors(I);
        case RegCls::Mask: return InstrAccess::clobbersMaskFile(I.op);
        case RegCls::Invalid: break;
    }
    throw std::logic_error("isCalleeConfiningSite: a register file out of range");
}

// Whether virtual register `vr` is a value of register file `file`.
static bool vregInFile(VReg vr, const Function* fn, RegCls file) {
    switch (file) {
        case RegCls::Gpr:  return InstrAccess::isGprVirtual(vr, fn);
        case RegCls::Vec:  return InstrAccess::isXmmVirtual(vr, fn);
        case RegCls::Mask: return InstrAccess::isMaskVirtual(vr, fn);
        case RegCls::Invalid: break;
    }
    throw std::logic_error("vregInFile: a register file out of range");
}

uint64_t loopIterations(const LoopInfo* L) {
    uint64_t iterations = 0;
    for (const CFGBlock* src : L->backEdgeSources) iterations += BlockFrequencyAnalysis::edgeFreq(src, L->header);
    return iterations;
}

bool bindsItsCrossers(const Function* fn, const CFGBlock* B, const Instruction& I) {
    static const bool coldCallsFree = kColdCallsUnbound.asBool();
    static const uint64_t coldPct = static_cast<uint64_t>(kColdFreqPct.asInt());
    if (!coldCallsFree || (fn && fn->asmPayloadOf(I))) return true;
    const LoopInfo* L = B ? B->loop : nullptr;
    if (!L || !L->header) return true;
    const uint64_t iterations = loopIterations(L);
    const bool binds = BlockFrequencyAnalysis::freq(B) * 100ull >= iterations * coldPct;
    CFG_DEBUG_PRINT("CalleeConfined", "  %s: call in %s at %llu, loop %s iterates %llu: %s\n",
                    fn ? fn->name.c_str() : "?", blockId(B).c_str(),
                    static_cast<unsigned long long>(BlockFrequencyAnalysis::freq(B)), blockId(L->header).c_str(),
                    static_cast<unsigned long long>(iterations),
                    binds ? "binds its crossers' whole ranges" : "cold, its crossers are saved around it");
    return binds;
}

void collectCalleeConfined(CFG& cfg, const Function* fn, const SsaLivenessResult* live,
                           const RegionalLivenessResult* regional, RegCls file, uint32_t k,
                           const std::function<uint32_t(const Instruction&)>& seatsAt, VRegSet& out,
                           VRegSet& bound) {
    for (auto& blk0 : cfg.blocks) {
        if (!blk0->reachable) continue;
        const auto& in0 = blk0->irBlock->instructions;
        for (size_t j = 0; j < in0.size(); ++j) {
            // Not keyed on calls ALONE: a value forbidden the volatile set by an asm block's
            // pins rather than by a call would never enter the set, so nothing would cap how
            // many of them stay resident, and the colourer would find every seat it is
            // allowed already taken (nine such values live, nine seats, a tenth with nowhere
            // to go).
            if (!isCalleeConfiningSite(fn, in0[j], file, k) || seatsAt(in0[j]) == 0) continue;
            const bool abiCall = file == RegCls::Vec && InstrAccess::clobbersCallerSavedVectors(in0[j]);
            const bool binds = bindsItsCrossers(fn, blk0.get(), in0[j]);
            auto record = [&](VReg vr) {
                if (!x64::isVirtualReg(vr) || !vregInFile(vr, fn, file)) return;
                if (abiCall && fn && widerThanXmm(fn->typeOf(vr).bytes)) return;
                // Membership is UNCONDITIONAL even under per-callee clobber masks: the
                // refinement widens the budget, it does not exempt values. See the
                // comment at BeladySpill's ipaClobber for why exempting them regressed
                // pressure.
                out.insert(vr);
                if (binds) bound.insert(vr);
            };
            forEachLiveVReg(*live, regional, blk0.get(), j, [&](VReg vr) {
                if (isLiveVReg(*live, regional, blk0.get(), j + 1, vr)) record(vr);
            });
        }
    }
}

LoopHotness::LoopHotness(CFG& c, AnalysisManager& am)
    : cfg(c),
      // Why frequency rather than dominance: dominance-of-every-back-edge-source is
      // BINARY -- a block on a 90%-taken arm and one on a 1%-taken arm are both "cold",
      // and a block inside a hot inner loop is "hot" however rarely its guard passes.
      // BFI answers how often, which is what the spill rank wants.
      byFreq(kColdByFreq.asBool() && kBfiLoopScale.asBool()),
      // Percent, kept as an integer: freq() is fixed-point, so
      // `freq(B) * 100 >= freq(header) * pct` compares exactly.
      coldPct(static_cast<uint64_t>(kColdFreqPct.asInt())),
      trace(kColdFreqTrace.asBool()) {
    if (byFreq || trace) am.getResult<BlockFrequencyAnalysis>(cfg);
}

const FlatSet<size_t>& LoopHotness::hotBlocksOf(LoopInfo* L) {
    auto it = blocksCache.find(L);
    if (it != blocksCache.end()) return it->second;
    FlatSet<size_t> hot;
    // Diagnostic: score the loop BOTH ways and report where they disagree -- "would the
    // frequency form change any decision here", answerable even when no consumer fires.
    if (trace && L->header) {
        const uint64_t hf = BlockFrequencyAnalysis::freq(L->header);
        size_t domHot = 0, freqHot = 0, disagree = 0;
        for (CFGBlock* LB : L->blocks) {
            bool dom = true;
            for (CFGBlock* be : L->backEdgeSources)
                if (!DominanceAnalysis::dominates(LB, be)) { dom = false; break; }
            const bool fh = hf == 0 ||
                            BlockFrequencyAnalysis::freq(LB) * 100ull >= hf * coldPct;
            if (dom) ++domHot;
            if (fh) ++freqHot;
            if (dom != fh) ++disagree;
        }
        fprintf(stderr,
            "[COLD-FREQ] %s loop@%s depth=%zu blocks=%zu domHot=%zu "
            "freqHot=%zu disagree=%zu hdrFreqFx=%llu\n",
            cfg.function ? cfg.function->name.c_str() : "?",
            blockId(L->header).c_str(),
            L->depth(), L->blocks.size(), domHot, freqHot, disagree,
            (unsigned long long)hf);
    }
    if (byFreq) {
        const uint64_t hf = L->header ? BlockFrequencyAnalysis::freq(L->header) : 0;
        for (CFGBlock* LB : L->blocks) {
            // Header frequency unavailable/zero (unreachable or unmodelled): count the
            // block hot, which is what the dominance form yields for the header itself.
            if (hf == 0 || BlockFrequencyAnalysis::freq(LB) * 100ull >= hf * coldPct)
                hot.insert(LB->id);
        }
    } else {
        for (CFGBlock* LB : L->blocks) {
            bool dom = true;
            for (CFGBlock* be : L->backEdgeSources)
                if (!DominanceAnalysis::dominates(LB, be)) { dom = false; break; }
            if (dom) hot.insert(LB->id);
        }
    }
    return blocksCache.emplace(L, std::move(hot)).first->second;
}

bool LoopHotness::hotInEnclosingLoop(VReg v, LoopInfo* L) {
    if (!L) return false;
    const uint64_t key =
        (static_cast<uint64_t>(L->header ? L->header->id : 0u) << 32) |
        v.num();
    auto it = enclMemo.find(key);
    if (it != enclMemo.end()) return it->second;
    // Not a frequency test: gating on freq(outer use) >= N% of freq(L->header) measures
    // callpress -0.5% / norec -0.15% (noise) against matmul_tiled +9.97%.
    bool hot = false;
    VRegList uses;
    for (LoopInfo* P = L->parent; P && !hot; P = P->parent) {
        if (P->backEdgeSources.empty()) continue;
        const FlatSet<size_t>& hotB = hotBlocksOf(P);
        for (CFGBlock* LB : P->blocks) {
            if (!hotB.count(LB->id)) continue;
            for (const Instruction& ins : LB->irBlock->instructions) {
                uses.clear();
                InstrAccess::getUses(ins, uses);
                for (VReg u : uses) if (u == v) { hot = true; break; }
                if (hot) break;
            }
            if (hot) break;
        }
    }
    enclMemo.emplace(key, hot);
    return hot;
}

bool beladySparesTransit(VReg v, LoopInfo* L, const VRegSet& acrossConstraint, LoopHotness& hot) {
    static const bool spare = kSpareEnclHotTransit.asBool();
    static const bool anyValue = kSpareEnclHotAny.asBool();
    return spare && (acrossConstraint.count(v) != 0 || anyValue) && hot.hotInEnclosingLoop(v, L);
}

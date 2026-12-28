#include <transphorm/cfg/transforms/load_cse.h>

#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>   // x64::kFirstVirtualReg

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>                     // kLoadCsePressureGate

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>               // LoopInfo::contains / parent
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>   // RegionalLivenessResult
#include <transphorm/cfg/analyses/register_pressure.h>   // computePressure (the shared model)
#include <transphorm/cfg/analyses/ssa_liveness.h>        // SsaLivenessAnalysis, regionalIfEnabled
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/loop_invariance.h>                 // buildDefInstrMap
#include <transphorm/cfg/transforms/reg_budget.h>                    // allocatableGprCount
#include <transphorm/cfg/verify.h>                       // checkSameLocationClaim (group cross-check)

#include <algorithm>
#include <map>
#include <tuple>
#include <vector>

// Flag read into a static, per the standing rule; never read at the use site.
static bool loadCsePressureGate() {
    static const bool on = kLoadCsePressureGate.asBool();
    return on;
}

// The allocator's usable count of the loaded value's class, less one. The GPR side is
// IDENTICAL to cse.cpp's cseGprBudget: the two gates answer the same question about the
// same allocator, so they must not drift on the budget. (Kept as a small local rather
// than exported because it is two lines over allocatable{Gpr,Xmm}Count, which ARE the
// shared source of truth.)
static int loadCseBudget(const CFG& cfg, bool xmm) {
    const Function* fn = cfg.function;
    if (xmm) return static_cast<int>(xmmPressureBudget()) - 1;
    return static_cast<int>(allocatableGprCount(fn && fn->useRspAddressing)) - 1;
}

// Pressure a cross-block reuse would reach, in the CLASS of the reused value (a merged
// double extends an XMM range, and pricing it in GPRs answered a question about a
// register file it never touches): eliminating the second load keeps
// the first value `v` live from its load in `a` to the second load in `b`, so the
// price is that range's own points -- after a[aIdx], every block on a path from a
// to b that does not pass back through a, and b up to bIdx -- counting only the
// points where `v` is not already live, plus one for it. The peak of the enclosing loop is the
// wrong question: it is usually reached at points the extension never touches.
// On binary_search the loop's peak alone leaves no room (14 of 14, plus one),
// while the span between its `a[mid] == key` and `a[mid] < key` loads reaches 14
// WITH the value held, which fits.
//
// Uses the shared model (computePressure) with LICM's and CSE's walk settings:
// `addDefAtPoint = false`, liveBefore-only. A different walk here would make the
// gates' numbers incomparable.
static int spanPeak(CFG& cfg, AnalysisManager& am,
                    CFGBlock* a, int aIdx, CFGBlock* b, int bIdx, VReg v, bool xmm) {
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return INT32_MAX;    // no liveness: refuse rather than guess
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);
    // Every block a path a -> b crosses: reachable backward from b without passing
    // through a, then forward from a WITHIN that set. A block on a path from a to such
    // a block reaches b itself without passing through a, so the restricted forward
    // walk is the whole intersection, at the span's cost rather than the function's
    // (the unrestricted forward walk from a reached everything after it).
    auto walk = [&](CFGBlock* start, bool forward, const FlatSet<CFGBlock*>* within) {
        FlatSet<CFGBlock*> seen{start};
        std::vector<CFGBlock*> work{start};
        while (!work.empty()) {
            CFGBlock* x = work.back(); work.pop_back();
            for (CFGBlock* y : forward ? x->successors : x->predecessors) {
                if (!y || !y->reachable || y == a) continue;
                if (within && !within->count(y)) continue;
                if (seen.insert(y).second) work.push_back(y);
            }
        }
        return seen;
    };
    const auto bwd = walk(b, false, nullptr);
    const auto both = walk(a, true, &bwd);
    std::vector<CFGBlock*> span(both.begin(), both.end());
    if (!both.count(b)) span.push_back(b);
    // The peak is a max over points, so the order is free; by id, so it is deterministic.
    std::sort(span.begin(), span.end(),
              [](const CFGBlock* x, const CFGBlock* y) { return x->id < y->id; });
    int peak = 0;
    PressurePolicy pol;
    pol.region = &span;
    pol.addDefAtPoint = false;
    pol.onPoint = [&](const PressurePoint& pt) {
        if (pt.block == a && static_cast<int>(pt.idx) <= aIdx) return;
        if (pt.block == b && static_cast<int>(pt.idx) > bIdx) return;
        // Only where the merge EXTENDS v does it cost a register. Where v is live
        // already the pressure is the baseline's, so an over-budget baseline there
        // is not this merge's to refuse: binary_search's hoisted `keys[k]` is live
        // through the whole loop, and its in-loop reload was declined at 15/14.
        const std::vector<VReg>& liveSame = xmm ? pt.xmmLive : pt.gprLive;
        if (std::find(liveSame.begin(), liveSame.end(), v) != liveSame.end()) return;
        const int p = static_cast<int>(xmm ? pt.xmm : pt.gpr) + 1;
        if (p > peak) peak = p;
    };
    computePressure(cfg, cfg.function, live.get(), regional, PressureBudget{}, pol);
    return peak;
}

std::vector<DependencyRunner> LoadCSE::dependencies() {
    // Dominance gives the dom-tree (for the dominates() check); MemorySSA +
    // ReachingDefs + Escape are fetched lazily in run() via getResult.
    return { CFG2_ANALYSIS_DEP(DominanceAnalysis) };
}

struct LoadCseCand { CFGBlock* block = nullptr; int idx = 0; VReg result = {}; bool imprecise = false; };

// A load a dominating one makes redundant, if the code between can spare the register.
struct PricedPair { LoadCseCand keep; LoadCseCand redundant; };
using PricedPairs = std::vector<PricedPair>;

// Key = (clobbering access id, base VALUE, disp, size, index VALUE, scale,
// extend) -- the load's SYNTACTIC address plus the access that last wrote
// memory. "VALUE" is (vreg, extension signature); see originOf above.
//
// The two halves do separate jobs, and together they need no alias proof at
// all. Identical address operands mean the same ADDRESS, because in strict
// SSA one vreg is one value. The shared clobber means NOTHING WROTE between
// the two loads. Same address + no intervening write == same bytes.
//
// A key built from the resolved MemoryLocation would have to refuse anything
// `imprecise` -- and a variable index makes every array access imprecise.
// `index`/`scale` admit indexed forms, and `extend` admits MOVX_RM: an
// extending load's value depends on (size, signedness), so those go IN the key
// rather than the load being skipped.
//
// The address half is ONE `AddrOrigin`, not five loose fields. It carries the
// base and index as VALUES (vreg plus the signature of any widenings crossed),
// and it normalizes a constant addend out of the index into a BYTE offset and
// a scaling shift into the scale -- so `[p + (i-1)*4]` and `[p + i*4 - 4]`,
// which foldAddressModes turns into each other, key the same. Comparing the
// halves separately would let one address look like two.
//
// `extend` stays separate and is a DIFFERENT thing: it describes THIS LOAD's
// own extension (MOVX_RM, size + signedness of the loaded value), where the
// signatures inside AddrOrigin describe extensions on the ADDRESS operands.
using LoadCseKey = std::tuple<uint32_t, InstrAccess::AddrOrigin, uint8_t>;
using LoadCseGroups = std::map<LoadCseKey, std::vector<LoadCseCand>>;

// Groups every candidate load by (clobber, address, extension).
LoadCseGroups groupLoads(const MemorySSAResult& mssa, const DefInstrMap& defOf) {
    // The def-lookup half of the address walk: whole-function, since two loads
    // worth pairing are usually in different blocks. The walk itself is
    // InstrAccess::traceAddrOrigin.
    //
    // COPIES AND WIDENS are both followed. The key's premise is "two loads naming
    // the same vregs name the same address", and a WIDEN defeats it exactly as a
    // copy does: an address operand that reaches one load directly and another
    // through a `movx` is one value wearing two names. Following it is sound only
    // because the extension SIGNATURE rides along in the key, so a movsx and a
    // movzx of the same bytes still land in different groups.
    auto findDefFn = [&](VReg r) { return defInstrOf(defOf, r); };

    LoadCseGroups groups;

    CFG_PASS_TIME("LoadCSE::Group");
    for (const auto& accPtr : mssa.accesses) {
        const MemoryAccess* U = accPtr.get();
        if (U->kind != MemoryAccessKind::Use) continue;
        // Only a clobber-all needs rejecting here. The GROUP KEY below is the
        // load's SYNTACTIC address (base, index, scale, disp, size), not the
        // resolved MemoryLocation, so imprecision does not matter: in strict SSA
        // two loads naming the same vregs name the same address, whatever
        // resolveAddr could or could not prove about it.
        //
        // That is what makes this reach `bins[data[i] & 255] = bins[data[i] &
        // 255] + 1`. At this point in the pipeline the address is still a
        // COMPUTED BASE (`rs2 == NO_REG`, FoldAddrModes has not run), so the
        // location is imprecise and carries no index -- a MemoryLocation gate or
        // the indexed-MustAlias rule would reject it, and load data[i] twice.
        if (U->loc.wildcard) continue;
        if (!U->block || !U->block->irBlock || U->instrIndex < 0) continue;
        const Instruction& in = U->block->irBlock->instructions[U->instrIndex];
        // GPR loads, plain or extending, and scalar FP loads. The discriminator below
        // keeps a movsx and a movzx of the same bytes in separate groups, and a GPR and
        // an XMM load of the same bytes too: their values live in different register
        // files. FP loads are included so `if (x[i] > m) m = x[i]` does not reload x[i]
        // in the arm, where the reload -- a load, not hoistable -- would keep
        // if-conversion from turning the max into a maxsd.
        const bool fpLoad = in.op == Op::MOVSD_RM || in.op == Op::MOVSS_RM;
        if (in.op != Op::MOV_RM && in.op != Op::MOVX_RM && !fpLoad) continue;
        const VReg result = in.rd;
        if (result == NO_REG || result.num() < x64::kFirstVirtualReg) continue;  // need a virtual result
        const MemoryAccess* clob = [&]{ CFG_PASS_TIME("LoadCSE::ClobberWalk");
                                        return mssa.clobberFor(U); }();
        if (!clob) continue;
        CFG_PASS_TIME("LoadCSE::Key");
        // Extend discriminator: a movsx and a movzx of the SAME bytes produce
        // different values, so they must not share a group.
        const uint8_t extend = static_cast<uint8_t>(
            (in.op == Op::MOVX_RM ? 2 : 0) | (in.hasFlag(FLAG_SIGNED) ? 1 : 0) |
            (fpLoad ? 4 : 0));
        // KEY ON THE COPY ORIGIN, not the vreg as written. The key's whole
        // premise is the comment above -- "two loads naming the same vregs name
        // the same address" -- and a COPY defeats it by giving one value two
        // names. ElimRedundantExt rewrites a re-widen of an already-widened
        // value to a plain COPY (see its own note, `movx(movx(h))` from one
        // widen per array access), so a second `a[mid]` can arrive here indexed
        // by `v96` where the first uses `v87` and `mov v96, v87` sits between
        // them. Nothing propagates that copy: the SSA pipeline has no copy-prop
        // after ElimRedundantExt, and Coalesce runs after spill/color, long past
        // this pass. Keyed on the vreg, the two loads would hash into different
        // groups and never be compared.
        //
        // Resolution is InstrAccess::traceCopyOrigin, the shared copy-follow
        // TCO / regalloc / affine_iv already use, so "what does this vreg really
        // name" has one answer across the compiler.
        groups[{clob->id, InstrAccess::traceAddrOrigin(in, findDefFn), extend}]
            .push_back({U->block, static_cast<int>(U->instrIndex), result,
                        U->loc.imprecise});
    }
    return groups;
}

// a "dominates" b: a's loaded value is available at b. Same block -> earlier
// index; otherwise a's block strictly dominates b's.
bool dominatesLoad(const LoadCseCand& a, const LoadCseCand& b) {
    if (a.block == b.block) return a.idx < b.idx;
    return DominanceAnalysis::dominates(a.block, b.block);
}

// CENSUS FIRST. Every early `continue` in the group loop was silent, so a pass that
// collected NOTHING and a pass that paired everything produced the same
// (empty) output. That is exactly how binary_search's duplicated `a[mid]`
// load sat here unexplained -- LoadCSE printed not one line about it, which
// reads as "nothing to do" and is indistinguishable from "never saw it".
void printLoadCseCensus(const CFG& cfg, const LoadCseGroups& groups) {
    if (cfgDebugActive()) {
        size_t loads = 0, repeats = 0;
        for (const auto& kv : groups) {
            loads += kv.second.size();
            if (kv.second.size() > 1) ++repeats;
        }
        CFG_DEBUG_PRINT("LoadCSE",
            "%s: %zu load(s) in %zu group(s); %zu group(s) hold a repeat\n",
            cfg.function ? cfg.function->name.c_str() : "?", loads,
            groups.size(), repeats);
        for (const auto& kv : groups) {
            if (kv.second.size() < 2) continue;
            std::string where;
            for (const LoadCseCand& c : kv.second) {
                where += blockId(c.block) + "[" + std::to_string(c.idx) + "]";
                where += c.imprecise ? "(imprecise) " : "(precise) ";
            }
            // The extension signatures print alongside their vregs (`^xN`),
            // because two groups that differ ONLY by one look identical without
            // them and the split would read as inexplicable -- the same reason
            // describeMemoryLocation prints its own. The offset is the NORMALIZED
            // byte offset, not the instruction's `disp`, so it will not always
            // match what the asm shows.
            const InstrAccess::AddrOrigin ka = std::get<1>(kv.first);
            CFG_DEBUG_PRINT("LoadCSE",
                "  group clob=%u [v%d^x%u + v%d^x%u*%u %+lld] size=%u ext=%u : %s\n",
                (unsigned)std::get<0>(kv.first),
                (int)ka.base.origin.num(), (unsigned)ka.base.extSig,
                (int)ka.index.origin.num(), (unsigned)ka.index.extSig,
                (unsigned)ka.scale, (long long)ka.byteOffset,
                (unsigned)ka.size, (unsigned)std::get<2>(kv.first), where.c_str());
        }
    }
}

// CROSS-CHECK THE GROUP BEFORE COLLAPSING ANYTHING. Membership in one group
// IS the claim "these loads read the same bytes", and both collapse paths
// act on it, so checking here covers both with one test instead of two.
// Every pair, not just consecutive ones: the key is transitive by
// construction but the location model is not obliged to agree pairwise, and a
// group of three can hide a disagreement between its ends. Groups hold two or
// three members in practice, so the quadratic pass costs nothing, and it is
// gated on the verifier being on.
void crossCheckLoadGroup(CFG& cfg, const MemorySSAResult& mssa,
                         const std::vector<LoadCseCand>& cands) {
    if (phorm_verify::enabled()) {
        for (size_t i = 0; i < cands.size(); ++i) {
            const MemoryAccess* ai = mssa.accessFor(cands[i].block, cands[i].idx);
            if (!ai) continue;
            for (size_t j = i + 1; j < cands.size(); ++j) {
                const MemoryAccess* aj = mssa.accessFor(cands[j].block, cands[j].idx);
                if (!aj) continue;
                phorm_verify::checkSameLocationClaim(
                    "Ssa::LoadCSE", cfg,
                    cands[i].block, cands[i].idx,
                    cands[j].block, cands[j].idx,
                    ai->loc, aj->loc, &mssa.escInfo);
            }
        }
    }
}

// SAME-BLOCK COLLAPSE FIRST, before asking for a single dominator.
//
// Two loads of one address in ONE block that share a clobber are redundant by
// construction: the earlier index dominates the later, and a shared clobber
// (it is part of the group key) means nothing wrote memory between them. There
// is no dominance question to answer and no pressure question either -- the
// surviving value's live range does not leave the block.
//
// DOING IT FIRST MATTERS. The cross-block rule wants one member to dominate ALL
// others and declines the entire group otherwise, so a single awkwardly-placed
// member would throw away pairs that are free: the oset walk loads
// `indices[depth-1]` TWICE in `while.body` and once more in the rotated
// condition, and no member dominates the other 2.
std::vector<LoadCseCand> collapseSameBlockLoads(const std::vector<LoadCseCand>& cands,
                                                VRegMap<VReg>& rename,
                                                bool& changed) {
    std::vector<LoadCseCand> survivors;
    FlatMap<CFGBlock*, size_t> firstInBlock;
    for (const LoadCseCand& c : cands) {
        auto it = firstInBlock.find(c.block);
        if (it == firstInBlock.end()) {
            firstInBlock.emplace(c.block, survivors.size());
            survivors.push_back(c);
            continue;
        }
        const LoadCseCand keep = survivors[it->second];
        const LoadCseCand lo = (c.idx < keep.idx) ? c : keep;
        const LoadCseCand hi = (c.idx < keep.idx) ? keep : c;
        hi.block->irBlock->instructions[hi.idx] = Instr::nop();
        rename[hi.result] = lo.result;
        CFG_DEBUG_PRINT("LoadCSE",
            "  CSE same-block redundant load: v%d <- v%d (%s[%d] after [%d])\n",
            static_cast<int>(hi.result.num()), static_cast<int>(lo.result.num()),
            blockId(hi.block).c_str(), hi.idx, lo.idx);
        survivors[it->second] = lo;
        changed = true;
    }
    return survivors;
}

// The CROSS-BLOCK half: only act when a single member dominates ALL
// others (no chains). Applied to the same-block survivors. Null when none does.
const LoadCseCand* findDominatingLoad(const std::vector<LoadCseCand>& survivors) {
    const LoadCseCand* u0 = nullptr;
    for (const LoadCseCand& c : survivors) {
        bool dominatesAll = true;
        for (const LoadCseCand& d : survivors)
            if (&c != &d && !dominatesLoad(c, d)) { dominatesAll = false; break; }
        if (dominatesAll) { u0 = &c; break; }
    }
    if (!u0) {
        // WHICH shape blocked it -- a chain or a diamond, no single dominator.
        // Reports the SURVIVORS, since the same-block pairs above are already
        // gone and naming them here would read as a refusal of work that landed.
        if (cfgDebugActive()) {
            std::string where;
            for (const LoadCseCand& c : survivors)
                where += blockId(c.block) + "[" + std::to_string(c.idx) + "] ";
            CFG_DEBUG_PRINT("LoadCSE",
                "  DECLINE group: no member dominates the other %zu (%s)\n",
                survivors.size() - 1, where.c_str());
        }
    }
    return u0;
}

// The redundant load goes away outright and its result is renamed to the dominating
// load's. `keep` dominates it, so that value is available there.
void removeRedundantLoad(const LoadCseCand& keep, const LoadCseCand& redundant, VRegMap<VReg>& rename) {
    redundant.block->irBlock->instructions[redundant.idx] = Instr::nop();
    rename[redundant.result] = keep.result;
    CFG_DEBUG_PRINT("LoadCSE", "  CSE redundant load: v%d <- v%d\n",
                    static_cast<int>(redundant.result.num()), static_cast<int>(keep.result.num()));
}

// Eliminates every survivor that u0 dominates, except the pairs the cross-block imprecise
// pressure rule has to price: those go to `priced`. Returns whether any load was removed.
bool eliminateDominatedLoads(const std::vector<LoadCseCand>& survivors,
                             const LoadCseCand* u0,
                             VRegMap<VReg>& rename, PricedPairs& priced) {
    bool changed = false;
    for (const LoadCseCand& c : survivors) {
        if (&c == u0) continue;
        // AN IMPRECISE LOCATION ONLY PAIRS WITHIN ONE BLOCK. Those are the
        // loads this pass newly admits (a computed base, a variable index),
        // and eliminating one keeps the surviving value live from u0 all the
        // way to c -- across an entire inner loop when the two sit in
        // different blocks. That is a pressure trade, not a free win
        // (`test_shallow_fold_pressure`'s memmem-verify shape loses its
        // spill-free property under framed -O2). Same-block pairs bound the
        // extension to one block, which is where the duplicate-load shape this
        // targets actually lives -- histogram_u8's two `data[i]` loads are
        // adjacent.
        //
        // A PRECISE location pairs across blocks.
        //
        // PRESSURE-AWARE VARIANT (load-cse-pressure-gate). The rule above
        // consults NO pressure model -- it refuses EVERY cross-block
        // imprecise pair, whether or not the region has a register to spare.
        // With the flag on, using the ONE shared model
        // (analyses/register_pressure.h), the pair is allowed when the region's peak plus
        // the one extra live value still fits the allocator's budget -- the
        // same `peak + 1 > budget` test and the same budget helper CSE's
        // cross-loop gate uses, so the two cannot disagree about what "no
        // headroom" means.
        if ((c.imprecise || u0->imprecise) && c.block != u0->block) {
            if (!loadCsePressureGate()) {
                // The categorical refusal, named. Without this the pair is
                // dropped in silence and the surviving duplicate load looks
                // like a pass that never saw it.
                CFG_DEBUG_PRINT("LoadCSE",
                    "  DECLINE cross-block imprecise pair v%d <- v%d (%s -> %s)"
                    " -- load-cse-pressure-gate is off, so every such pair is"
                    " refused regardless of headroom\n",
                    static_cast<int>(c.result.num()), static_cast<int>(u0->result.num()),
                    blockId(u0->block).c_str(), blockId(c.block).c_str());
                continue;
            }
            priced.push_back({*u0, c});
            continue;
        }
        removeRedundantLoad(*u0, c, rename);
        changed = true;
    }
    return changed;
}

// Eliminates the priced pairs that fit. Asked with every other rename of the round applied:
// a use left naming a removed load has no def, and liveness carries it back to the entry, one
// register too many at every point above it. The pairs do not count against each other, since
// the price already overstates what a span needs: its temporaries fold away, and so does the
// removed load's address. Returns whether any load was removed.
bool eliminatePricedPairs(CFG& cfg, AnalysisManager& am, const PricedPairs& priced,
                          VRegMap<VReg>& rename) {
    bool changed = false;
    for (const PricedPair& pair : priced) {
        const LoadCseCand& u0 = pair.keep;
        const LoadCseCand& c = pair.redundant;
        const bool xmm = InstrAccess::isXmmVirtual(u0.result, cfg.function);
        const int p = [&]{ CFG_PASS_TIME("LoadCSE::SpanPressure");
                           return spanPeak(cfg, am, u0.block, u0.idx, c.block, c.idx,
                                           u0.result, xmm); }();
        const int budget = loadCseBudget(cfg, xmm);
        const bool fits = (p <= budget);
        CFG_DEBUG_PRINT("LoadCSE",
            "  cross-block imprecise pair v%d <- v%d (%s -> %s): "
            "peak where holding it extends its range %d/%d %s -> %s\n",
            static_cast<int>(c.result.num()), static_cast<int>(u0.result.num()),
            blockId(u0.block).c_str(), blockId(c.block).c_str(),
            p, budget, xmm ? "xmm" : "gpr",
            fits ? "ALLOW (headroom)" : "DECLINE (no headroom)");
        if (!fits) continue;
        removeRedundantLoad(u0, c, rename);
        changed = true;
    }
    return changed;
}

// Renames the uses of every removed load. Chased transitively: a survivor may itself have
// been renamed by another group (two loads of one address, a third of an address CSE'd onto it).
void applyLoadRenames(CFG& cfg, AnalysisManager& am, const VRegMap<VReg>& rename) {
    applyUseRenames(cfg, rename);
    am.invalidate(ChangeKind::Instrs);
}

bool loadCseRound(CFG& cfg, AnalysisManager& am) {
    auto mssaPtr = [&]{ CFG_PASS_TIME("LoadCSE::MSSA");
                        return am.getResult<MemorySSAAnalysis>(cfg); }();
    const MemorySSAResult& mssa = *mssaPtr;
    am.getResult<DominanceAnalysis>(cfg);                 // dom tree for dominates()

    // Runs on strict-SSA IR (placed after SSA construction in the SSA pipeline),
    // so every load result is single-def: reusing u0->result anywhere u0
    // dominates is sound by construction -- no "is the value still live?" guard.

    // Whole-function def map, for resolving an address vreg to its copy origin.
    // Built once: the key loop asks per load operand.
    const DefInstrMap defOf = buildDefInstrMap(cfg);
    LoadCseGroups groups = groupLoads(mssa, defOf);

    // result-to-survivor renames, applied in ONE scan after every group is
    // decided (below), and in one more for the priced pairs.
    // Rewriting USES rather than emitting `MOV_RR c, u0` is
    // what makes the elimination complete: the copy form leaves the redundant
    // value named by a different vreg, so an expression built on it is no longer
    // syntactically equal to the same expression built on the survivor, and the
    // CSE that would collapse the pair does not recognise them.
    //
    // (histogram_u8 would keep two copies of `& 255`.) CopyProp/DCE collapse
    // such a copy after the early pipeline slot, but nothing follows the late one.
    VRegMap<VReg> rename;

    printLoadCseCensus(cfg, groups);

    bool changed = false;
    PricedPairs priced;
    for (auto& kv : groups) {
        std::vector<LoadCseCand>& cands = kv.second;
        if (cands.size() < 2) continue;
        crossCheckLoadGroup(cfg, mssa, cands);
        const std::vector<LoadCseCand> survivors = collapseSameBlockLoads(cands, rename, changed);
        if (survivors.size() < 2) continue;
        const LoadCseCand* u0 = findDominatingLoad(survivors);
        if (!u0) continue;
        if (eliminateDominatedLoads(survivors, u0, rename, priced)) changed = true;
    }
    if (changed) applyLoadRenames(cfg, am, rename);

    // The candidates still name their loads: removing one leaves a NOP, so no index moved.
    VRegMap<VReg> pricedRename;
    if (eliminatePricedPairs(cfg, am, priced, pricedRename)) {
        applyLoadRenames(cfg, am, pricedRename);
        changed = true;
    }
    return changed;
}

// Rounds until nothing merges. A round's renames can make two addresses identical that were
// not when it grouped them: uset's `[ptr - 8]` capacity loads name two different loads of
// `ptr` until those merge, and only a further round sees them as one address. Each round
// invalidated what it changed, so the next reads a fresh MemorySSA.
bool LoadCSE::run(CFG& cfg, AnalysisManager& am) {
    static const bool fixpoint = kLoadCseFixpoint.asBool();
    const int kMaxRounds = 8;   // runaway guard; each round must remove a load to continue
    bool any = false;
    for (int round = 0; round < (fixpoint ? kMaxRounds : 1); ++round) {
        if (!loadCseRound(cfg, am)) break;
        any = true;
    }
    return any;
}

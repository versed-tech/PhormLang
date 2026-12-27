#include <transphorm/cfg/transforms/call_split.h>

#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>          // kSplitAtCall

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/ssa_rename.h>

#include <functional>
#include <vector>


namespace {

// One `v = COPY v` to place, recorded before any insertion so the whole block
// can be edited back-to-front and no index shifts under us.
struct PendingCopy {
    size_t at;      // index of the CALL the copy goes in front of
    VReg vreg;
};

}  // namespace


CallSplitStats applyCallSplits(CFG& cfg, AnalysisManager& am) {
    CallSplitStats stats;
    static const bool splitAtCall = kSplitAtCall.asBool();
    if (!splitAtCall) return stats;

    Function* fn = cfg.function;
    if (!fn) return stats;
    const size_t numBlocks = cfg.numBlocks();
    if (numBlocks == 0) return stats;

    auto liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!liveness || liveness->numVars == 0) return stats;
    const RegionalLivenessResult* regional = liveness->regionalIfEnabled(cfg, am);

    // ---- step 1: find every value live ACROSS a call --------------------
    //
    // "Across" is live-before(call) AND live-before(call+1) -- the same test
    // computeLiveAcrossCall uses, per SITE rather than unioned over the
    // function, because the split has to be placed at each specific call.
    //
    // XMM is excluded deliberately. The whole motivation is the callee-saved
    // GPR sub-budget; on Win64 XMM6-15 are callee-saved and the across-call
    // XMM set is handled by its own path, so splitting there would add copies
    // against a budget that is not the one under pressure.
    VRegSet participating;
    FlatMap<CFGBlock*, std::vector<PendingCopy>> pending;

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            if (!InstrAccess::isFullClobberCall(instrs[i].op)) continue;

            auto consider = [&](VReg vr) {
                if (!InstrAccess::isGprVirtual(vr, fn)) return;
                // A value the call itself defines cannot be live across it,
                // and one used AS the call (an argument) is already pinned by
                // CC-lowering; splitting either adds a copy for nothing.
                if (vr == InstrAccess::getDef(instrs[i])) return;
                pending[blk.get()].push_back({i, vr});
                participating.insert(vr);
            };

            forEachLiveAcross(*liveness, regional, blk.get(), i, consider);
        }
    }

    if (participating.empty()) return stats;

    // ---- step 2: insert `v = COPY v` in front of each call ---------------
    //
    // Back-to-front per block so an earlier insertion never shifts the index
    // of a later one. Reusing the destination name is the point: it gives `v`
    // a second non-phi def, which is precisely the shape SSA reconstruction
    // already exists to repair (a RELOAD does the same thing).
    for (auto& [blk, copies] : pending) {
        auto& instrs = blk->irBlock->instructions;
        for (size_t k = copies.size(); k-- > 0;) {
            const PendingCopy& pc = copies[k];
            if (pc.at > instrs.size()) continue;
            instrs.insert(instrs.begin() + static_cast<ptrdiff_t>(pc.at),
                          Instr::copy(pc.vreg, pc.vreg));
            ++stats.copiesInserted;
        }
    }
    stats.vregsSplit = participating.size();

    // COPYs go into existing blocks; no block or edge changed.
    am.invalidate(ChangeKind::Instrs);
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);

    // ---- step 3: def-blocks for the now multiply-defined values ----------
    std::vector<BitVector> defBlocks(computeMaxVReg(cfg) + 1);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& instr : blk->irBlock->instructions) {
            const VReg def = InstrAccess::getDef(instr);
            if (!x64::isVirtualReg(def) || !participating.count(def)) continue;
            markDefBlock(defBlocks, def, blk->id, numBlocks);
        }
    }

    // A split value that arrives via the ABI has no IR-level def (CC-lowering
    // runs after this pipeline), so without an entry seed the rename would
    // leave its pre-call segment referring to an unrenamed name. Seed entry and
    // keep `paramVirtRegs` / `hiddenRetPtrVReg` in step, exactly as the
    // spiller's reconstruction does -- minus the spill-slot bookkeeping, which
    // has no meaning here: a split produces a register copy, never a slot.
    VRegMap<std::function<void(VReg)>> paramUpdaters;
    for (size_t i = 0; i < fn->paramVirtRegs.size(); ++i) {
        VReg orig = fn->paramVirtRegs[i];
        if (!x64::isVirtualReg(orig)) continue;
        paramUpdaters[orig] = [fn, i](VReg fresh) { fn->paramVirtRegs[i] = fresh; };
    }
    if (x64::isVirtualReg(fn->hiddenRetPtrVReg)) {
        paramUpdaters[fn->hiddenRetPtrVReg] =
            [fn](VReg fresh) { fn->hiddenRetPtrVReg = fresh; };
    }

    auto entryAliveAt = [&](VReg v) -> bool {
        if (static_cast<size_t>(v.num()) >= liveness->numVars) return false;
        return isLiveVReg(*liveness, regional, cfg.entry, 0, v);
    };
    std::vector<ImplicitDefSeed> implicitDefs;
    for (VReg v : participating) {
        if (!entryAliveAt(v)) continue;
        markDefBlock(defBlocks, v, cfg.entry->id, numBlocks);
        auto pu = paramUpdaters.find(v);
        implicitDefs.push_back({v, pu != paramUpdaters.end()
                                       ? pu->second
                                       : std::function<void(VReg)>()});
    }

    // ---- step 4: phis at the IDF, pruned to live-in ----------------------
    //
    // The live-in gate is not optional. Unpruned, a value split inside a loop
    // has its IDF reach the header via the back edge and gets a phi that is
    // dead on entry -- which then survives into colouring and inflates exactly
    // the pressure this pass exists to relieve. `liveness` was taken before the
    // COPY insertions, which is what we want: liveness of the ORIGINAL ranges
    // is the right question for "should a phi for this value exist here".
    auto liveInGate = phiLiveInGate(liveness.get(), regional);
    PhiPlacement phiPlacement = placePhisAtIDF(cfg, defBlocks, liveInGate);
    stats.phisInserted = phiPlacement.numPhisPlaced;

    // ---- step 5: Cytron rename, gated on the split subset ----------------
    // The minter carries each fresh name's class from the value it renames and
    // publishes the high-water mark, so this pass needs neither its own
    // `inheritVRegClass` callback nor a `frameMaxValueId` write (vreg_minter.h).
    VRegMinter minter(cfg);
    auto isParticipating = [&participating](VReg v) {
        return participating.count(v) > 0;
    };
    RenameResult rr = renameDominatorTree(cfg, phiPlacement, minter,
                                          isParticipating, {},
                                          implicitDefs);
    stats.freshNames = rr.numFreshNames;

    CFG_DEBUG_PRINT("CallSplit",
        "%s: split %zu vregs at %zu call sites, phis=%u fresh=%u\n",
        fn->name.c_str(), stats.vregsSplit, stats.copiesInserted,
        stats.phisInserted, stats.freshNames);

    return stats;
}

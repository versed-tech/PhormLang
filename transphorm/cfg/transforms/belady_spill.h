#pragma once

// ============================================================================
// Belady's MIN spilling on SSA.
// ============================================================================
//
// The register allocator's spill phase, structured per Braun & Hack
// ("Register Spilling and Live-Range Splitting for SSA-Form Programs",
// CC 2009 §4) and Hack's thesis ch.4. Full algorithm + rationale lives
// in the implementation (belady_spill.cpp); the short version:
//
//   1. Loop pre-scan — usedInLoop(L) per loop drives the *conservative*
//      entry set for loop headers (step 2).
//   2. Forward RPO sweep. Wentry(B): entry → live-in; loop header →
//      usedInLoop ∩ liveIn, trimmed to k (transit-through values are
//      marked spilled — they stay in memory across the loop, so the
//      back-edge needs no reconciliation); ordinary join → ⋂ preds'
//      Wexit, trimmed to k. Then the local MIN sweep: reload uses not
//      in W, evict the farthest-next-use value when pressure hits k
//      (eviction emits no store — see step 3).
//   3. STORE-after-def — every spilled value gets ONE store, right
//      after its (single, SSA) def. The def dominates every use, hence
//      every reload, so the slot is always defined when read.
//   4. connect — for every CFG edge p→s, any value the successor
//      expects resident on that edge (Wentry(s) minus s's phi results,
//      plus the phi inputs flowing in from p) that p didn't leave
//      resident gets a reload on the edge. One uniform reconciliation
//      step; subsumes back-edges, phi inputs, the stale-header case.
//
// Post-spill IR is NOT strict SSA after steps 1-4: a value may have
// one def + N reloads. Step 5 reconstructs SSA over the spilled set
// so the chordal colorer's interference graph has max-clique == peak
// register pressure.
//
//   5. ssaReconstruct — identify the spilled subset (any vreg named by
//      SPILL/RELOAD plus any multi-def vreg from rematerialization),
//      collect def-blocks, seed entry-block implicit defs for live-in
//      params / hidden-ret-ptr, place phis at the IDF of those def-block
//      sets, and Cytron-rename the dominator tree gated on the spilled
//      subset. Non-spilled vregs pass through unchanged. After this
//      step, each pre-spill range ENDS at the SPILL (the spilled-name
//      has no use after that point) and a fresh post-reload range
//      BEGINS at each RELOAD with a new SSA name. (This is the
//      `BeladyRename` step; its primitives are `ssa_rename.{h,cpp}`'s.)
//
// ----- Per-class budgets -----
//   k_gpr and k_xmm tracked independently; `Function::xmmVirtuals`
//   classifies each virtual.
//
// `run()` modifies the CFG (inserting SPILL/RELOAD); returns true iff
// any spill/reload was emitted. `numSpills()/numReloads()` are exposed
// for tests.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>


// SSA-pipeline-internal helper. Not a TransformBase: this is invoked
// directly by SsaPipeline::run with constructor args (k_gpr / k_xmm),
// not routed through AnalysisManager::runTransform. SsaPipeline itself
// is the public TransformBase that the outer pipeline consumes.
// Memory-pin candidate classes, with their membership, so a class can be
// promoted as a UNIT. Promoting one member alone would leave the phi web with
// mixed residency. Declared here because BeladySpiller takes a pointer to it.
struct MemPinCandidates {
    VRegSet members;                                    // every candidate value
    std::unordered_map<VReg, VReg> repOf;               // member -> class rep
    std::unordered_map<VReg, std::vector<VReg>> byRep;  // rep -> its members
};

struct BeladyRun;   // one run()'s working state (belady_spill.cpp)
struct InvariantArgSlots;   // cfg/transforms/invariant_arg_slots.h

class BeladySpiller {
public:
    // Per-class register budgets. GPR, XMM and MASK are spilled
    // independently — pressure on one class doesn't trigger eviction
    // of another.
    BeladySpiller(uint32_t k_gpr, uint32_t k_xmm, uint32_t k_mask)
        : k_gpr_(k_gpr), k_xmm_(k_xmm), k_mask_(k_mask) {}

    // Convenience: one budget for every class (used by tests where
    // we don't care about class separation).
    explicit BeladySpiller(uint32_t k) : k_gpr_(k), k_xmm_(k), k_mask_(k) {}

    bool run(CFG& cfg, AnalysisManager& am);

    // Total number of SPILL / RELOAD instructions emitted across all
    // classes in the most recent run.
    uint32_t numSpills() const { return numSpillsGpr_ + numSpillsXmm_ + numSpillsMask_; }
    uint32_t numReloads() const { return numReloadsGpr_ + numReloadsXmm_ + numReloadsMask_; }

    uint32_t numSpillsGpr() const { return numSpillsGpr_; }
    uint32_t numReloadsGpr() const { return numReloadsGpr_; }
    uint32_t numSpillsXmm() const { return numSpillsXmm_; }
    uint32_t numReloadsXmm() const { return numReloadsXmm_; }

    // Number of rematerializations emitted in the most recent run — an
    // evicted value whose def is a constant chain is RECOMPUTED at each
    // use/edge (no store, no slot) instead of spilled+reloaded. See remat.h.
    uint32_t numRemats() const { return numRemats_; }

    // Highest slot ID assigned (or -1 if none). Slot IDs are shared
    // across classes — the spiller numbers GPR and XMM slots in one
    // monotonically-increasing sequence. SpillLower decides
    // 8-byte vs 16-byte sizing based on the vreg's class.
    int32_t maxSlotUsed() const { return maxSlot_; }

    // Maximum register-resident set size observed during the spiller's
    // walk, per class. These are <= k_gpr / k_xmm respectively -- the
    // spiller's own invariant. We
    // expose them rather than re-running SsaLivenessAnalysis on the
    // post-spill IR because post-spill IR isn't strict SSA (the same
    // name is reused at each RELOAD), so SSA liveness over-counts.
    uint32_t maxPressureGpr() const { return maxPressureGpr_; }
    uint32_t maxPressureXmm() const { return maxPressureXmm_; }

    // Iterate-to-colourable net. Vregs in this set are forced
    // to memory: never kept resident in W (reload-at-use, dead right
    // after the use), STORE-after-def emitted. `unspillable` (params)
    // always wins — a param in the set is ignored. nullptr ⇒
    // bit-identical to the single-pass behaviour. Owned by SsaPipeline;
    // it grows the set with the failing clique and re-runs the spiller.
    void setForcedSpill(const VRegSet* s) {
        forcedSpill_ = s;
    }

    // The bytes of the stack-passed aggregate parameters nothing writes (Ssa::ArgSlotForm),
    // which make a load of them a remat root. Owned by SsaPipeline; nullptr = constant
    // roots only.
    void setInvariantArgSlots(const InvariantArgSlots* s);

    // PROMOTE-ON-EVICTION (PHORM_MEM_PIN_ON_EVICT). Instead of forcing every
    // structural candidate memory-only up front, hand them in as CANDIDATES: a
    // class becomes memory-only only when this spiller actually evicts one of
    // its members. A value the allocator was going to keep in a register is
    // therefore never pinned, and pinning costs nothing where it would not have
    // paid.
    //
    // This is what separates the two callpress kernels, which is the whole
    // reason it exists. On callpress_norec the per-callee masks place every
    // call-crosser in a register (`relaxed+spilled` is 0), so forcing the
    // accumulators to memory adds ~9 port-loads per iteration for nothing and
    // costs 3.6 points against ipa alone. On callpress the masks are worth
    // -0.06%, the accumulators are evicted anyway, and pinning them is worth
    // -9.2%. "Pin what gets evicted" gives both answers without a policy knob,
    // and without the snapshot/restore a true two-pass would need.
    void setMemPinCandidates(const MemPinCandidates* c) {
        memPinCandidates_ = c;
    }

    // SSA-reconstruction counters. Populated by `run()`'s step 5. Zero when
    // no spills/reloads were emitted (step 5 short-circuits).
    uint32_t numPhisInsertedRename() const { return numPhisInsertedRename_; }
    uint32_t numFreshNames() const { return numFreshNames_; }
    uint32_t numSpilledVregs() const { return numSpilledVregs_; }

    // Count of spilled entry-live-in vregs whose entry-block
    // SPILL was DEFERRED to cc_lowering (the param vreg has no IR def,
    // so the slot is written by `MOV_MR slot, paramReg` emitted by
    // CCLowering instead of by belady_spill itself). These are counted
    // in `numSpills()` (Belady still decided to spill them — that's
    // what the metric measures) but do NOT appear as SPILL instructions
    // in the IR. Tests that walk the IR for SPILL ops use this getter
    // to reconcile their count against `numSpills()`.
    uint32_t numEntryLiveInDeferred() const {
        return static_cast<uint32_t>(entryLiveInSpillSlots_.size());
    }

    // Reconstruction-equivalence provenance (PHORM_VERIFY only). Maps every
    // fresh name minted by run()'s spill+reconstruction (rename's inheritClass
    // and remat's clone provenance) back to the pre-spill original vreg it
    // reconstructs. Empty unless phorm_verify::enabled(). IntegratedSpillColor
    // reads this to re-run the recon-equivalence check post-coloring (it owns
    // the same pre-spill snapshot, since it calls run() at the snapshot point).
    // `origOf` in recon_equiv.cpp chases it transitively.
    const VRegToVReg& freshToOrig() const {
        return freshToOrig_;
    }
    // Pre-rename name -> slot of each entry-live-in value whose store cc_lowering emits,
    // so a slot check can seed the entry state the IR does not show.
    const std::unordered_map<VReg, int32_t>& entryLiveInSpillSlots() const {
        return entryLiveInSpillSlots_;
    }

    uint32_t k_gpr_;
    uint32_t k_xmm_;
    uint32_t k_mask_;
    uint32_t numSpillsGpr_ = 0;
    uint32_t numReloadsGpr_ = 0;
    uint32_t numSpillsXmm_ = 0;
    uint32_t numReloadsXmm_ = 0;
    uint32_t numSpillsMask_ = 0;
    uint32_t numReloadsMask_ = 0;
    int32_t maxSlot_ = -1;
    uint32_t maxPressureGpr_ = 0;
    uint32_t maxPressureXmm_ = 0;
    uint32_t numRemats_ = 0;
    const VRegSet* forcedSpill_ = nullptr;
    const InvariantArgSlots* argSlots_ = nullptr;
    const MemPinCandidates* memPinCandidates_ = nullptr;
    // Classes promoted to memory-only during the walk, by eviction. Grows only.
    VRegSet dynamicPinned_;
    uint32_t numPhisInsertedRename_ = 0;
    uint32_t numFreshNames_ = 0;
    uint32_t numSpilledVregs_ = 0;
    VRegToVReg freshToOrig_;   // PHORM_VERIFY provenance (see getter)

    // Invoked from `run()` after step 4 (connect) and before the
    // SPILL/RELOAD slot consistency check. Mutates `cfg` (inserts phis,
    // rewrites uses/defs to fresh SSA names) and `Function::paramVirtRegs`
    // / `Function::hiddenRetPtrVReg` for live-in spilled params. No-op
    // when the spilled subset is empty (no SPILL/RELOAD emitted).
    void ssaReconstruct(CFG& cfg, AnalysisManager& am,
                        VRegToVReg* freshToOrig);

    // Pre-rename slot index for every spilled entry-live-in
    // vreg (param / hidden-ret-ptr / closure-env). Populated by step 3
    // when it decides to skip the entry-block SPILL for that vreg
    // (cc_lowering will emit the store directly from the incoming
    // paramReg/stack-slot to this slot instead). ssaReconstruct's
    // paramUpdaters callback reads this and writes
    // `Function::spilledParamSlots[post-rename name] = FrameSlotId{Spill,k}`
    // so cc_lowering can look up the slot keyed by the same name it
    // sees in `Function::paramVirtRegs[i]`.
    std::unordered_map<VReg, int32_t> entryLiveInSpillSlots_;
};

// ============================================================================
// Move eviction-site spill stores back to the DEF site (PHORM_SINK_SPILL_TO_DEF)
// ============================================================================
//
// A value evicted from the working set gets its SPILL where the eviction
// happened, which is often not where it was defined. On callpress's inner loop
// eight values are defined in `rangefor.body` and stored in `if.end`, the merge:
// the load and the ALU sit in one block and the store in another, so the
// load/ALU/store triple `fuseSlotRmw` needs is never adjacent and the value
// costs 3 instructions plus 2 memory touches where gcc spends 1 and 1.
//
// gcc pays the SAME 3 instructions for a memory-resident accumulator as for a
// register-resident one, because it never brings the accumulator into a
// register: `movl %eax,%edx ; sarl $5,%edx ; xorl %edx,40(%rsp)`. Phorm's split
// form is `mov edx,eax ; and edx,31 ; movsxd r11,[slot] ; add edx,r11d ; ... ;
// mov [slot],edx` -- five instructions AND a register held for the accumulator.
//
// WHY MOVING IT IS SOUND. In SSA the value is written once, so the slot's
// contents are the same from the def onward; storing earlier cannot change what
// any reload observes. A reload scheduled between the new and old store position
// would have been reading an unwritten slot before this change, i.e. already
// broken. The one real hazard is slot SHARING -- `colorSpillSlots` overlays
// unrelated values onto one slot -- and it does not apply here because that pass
// runs later; at this point each slot has exactly one writer, which the
// transform re-checks rather than assumes.
//
// Default OFF. Fusing seven ALREADY-ADJACENT triples made callpress 0.54%
// SLOWER, because merging a 3-instruction sequence into one 4-uop instruction
// removes no uops. This case differs in that it also frees the register the
// loaded accumulator occupied -- but that needs a wall-clock A/B, not an
// instruction count.
//
// Returns the number of stores moved.
size_t sinkSpillsToDef(CFG& cfg, AnalysisManager& am);

// ============================================================================
// Memory-pinned variables (PHORM_MEM_PIN_VARS) -- gcc's memory-resident accumulator
// ============================================================================
//
// THE SHAPE WE ARE AFTER. gcc pays the SAME three instructions for an
// accumulator whether it lives in a register or in memory:
//
//     movl %eax,%edx ; andl $63,%edx ; addl %edx,%r15d      (register)
//     movl %eax,%edx ; sarl $5,%edx  ; xorl %edx,40(%rsp)   (memory)
//
// The memory one occupies ZERO registers and costs one touch. Phorm's costs
// five instructions and a register, because the value is spilled AND kept
// resident, so `fuseSlotRmw` cannot fold (it materialises neither operand, so
// both must be dead afterwards -- and a loop-carried value is not).
//
// THE TEST IS STRUCTURAL, NOT A TUNABLE. A phi congruence class can live
// memory-only exactly when, for every member:
//   1. every non-phi def is a self-update `V_new = V_old OP x` with V_old in the
//      same class (so the class is one variable accumulating), and
//   2. OP has a memory-destination form (`memDestAluFor`, shared with the
//      folder so the two cannot disagree), and
//   3. no member is read by anything except a phi of the class or one of those
//      self-updates -- a value someone else consumes needs a register.
// On callpress that admits 13 of the 16 accumulators: a0 and a1 feed cp_step's
// arguments and a8 is read by a9's expression, so those three fail (3).
//
// WHY THE WIN, IF ANY, IS NOT THE FUSION. `add [slot],reg` is ~4 uops, the same
// as `mov/add/mov`, and fusing already-adjacent triples measured 0.54%
// SLOWER. The payoff here is that 13 values stop competing for
// registers at all: peak pressure should fall from 34 toward ~21, which is what
// would remove the in-body reloads. Measure the pressure, not the fold count.
//
// Implemented by handing the set to BeladySpiller::setForcedSpill, whose
// contract is already "never kept resident in W (reload-at-use, dead right
// after the use), STORE-after-def emitted" -- exactly memory-only residency.
// Default ON (`mem-pin-vars`), pinning a class only when the spiller evicts one of
// its members (`mem-pin-on-evict`, also on).
void computeMemPinCandidates(CFG& cfg, VRegSet& out, MemPinCandidates* classesOut);

// ============================================================================
// Post-spill k-feasibility verification.
// ============================================================================
//
// The spiller's own `maxPressureGpr()` / `maxPressureXmm()` are the
// authoritative post-spill k-feasibility check: they record the
// maximum register-resident set size seen during the spiller's walk,
// which is the invariant chordal coloring needs. Tests
// assert these are ≤ the corresponding budget.
//
// (Re-running SsaLivenessAnalysis on step 1-4's output over-counts:
// it is NOT strict SSA -- the spiller reuses the original SSA name at
// each RELOAD -- so a value that's been spilled and is "in memory
// only" still appears LIVE because later uses claim it. After step 5
// the IR IS strict SSA, but the spiller's own counts stay the
// authoritative check: they are computed during step 2 directly from
// W, with no liveness recomputation.)


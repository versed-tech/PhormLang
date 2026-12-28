#pragma once
#include <inphorm/color_set.h>
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>   // NUM_XMM_REGS: the vector class's first colour

#include <platphorm/grouped_lists.h>

#include <transphorm/ir_instruction.h>   // Instruction, InstrVec

#include <functional>               // std::function (forbid recompute callback)

// ============================================================================
// IntegratedSpillColor -- production register allocator.
// ============================================================================
//
// Single pass that owns k-feasibility + color: Belady spill ->
// SpilledPhiLower -> chordal color (the dom-walk colourer when `domwalk-color`
// is ON), then a POST-color `fixPhiReloadSlots` repairs any spilled-phi edge
// whose homed slot the colouring made stale (run again by the pipeline on the
// adopted colours after a recolour). CssaIsolate runs only under
// `cssa-isolate` (default OFF): phis are coloured with their inputs, and every
// edge's moves are left to PhiDestruction, sequenced by CopyEliminationSsa
// (whose cycle-break scratch is the open hazard).
//
// On color failure, `spillRoundLiveVictim` emits SPILL/RELOAD with
// fresh SSA names and retries. Unrecovered failure sets `failed()` --
// the pipeline throws; there is no legacy-allocator degrade.
//
// STATE LAYOUT:
//
// GPR vs XMM are independent coloring problems. `ClassState` bundles
// per-class containers (`k`, colors, must-be-callee-saved, caller-saved
// mask, forbidden/preferred colors, spill-around-call set, color count).
// Public setters keep a `setXxxGpr` / `setXxxXmm` pair so
// `SsaPipeline`'s color-attempt lambda stays class-agnostic.
//

#include <transphorm/cfg/analyses/interference_graph.h>
#include <transphorm/cfg/analyses/interference_rules.h>   // ifrules::CopyValues
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/belady_spill.h>  // BeladySpiller: run() invokes it as the internal spill phase
#include <transphorm/cfg/transforms/recon_equiv.h>   // PreSpillSnapshot (PHORM_VERIFY post-coloring re-check)

#include <cstdint>
#include <span>
#include <string>
#include <vector>

struct InvariantArgSlots;   // cfg/transforms/invariant_arg_slots.h


// One copy/phi affinity edge: the partner vreg, and the block frequency of the
// copy that relates the two. The frequency is gcc's `ira_allocno_copy::freq`
// (its `.ira` dump prints these as `cp74:a79(r209)<->a88(r295)@13:move`), and
// it is what makes "eliding THIS copy" comparable against eliding another.
// The weight is kept on the edge because a first-match scan down a sorted list
// cannot express what gcc's cost vector does -- see pickBiasColor in the .cpp.
struct BiasEdge {
    uint64_t freq = 0;
    VReg     partner = NO_REG;
};
using BiasAdj = GroupedLists<BiasEdge>;             // by vreg
using BiasPartners = std::span<const BiasEdge>;     // one vreg's edges; empty when it has none

// Per-register-class state. One instance for GPR, one for XMM. Owned
// by IntegratedSpillColor; passed around by reference to keep
// colorClassIntegrated's signature compact.
//
// All vreg-keyed containers are dense (indexed by VReg). Bucketing per VReg
// trades a small amount of memory (numVars uses ~4-128 bytes per container)
// for O(1) array-index lookups instead of hash queries -- particularly hot
// for `colors`, which the colorer reads once per neighbour iteration
// (30k-60k times per coloring on ast.phorm's _read_node).
//
// Sizing is deferred until colorClassIntegrated entry (numVars comes from
// SsaLivenessAnalysis). Setters take the sparse forms (VRegSet /
// VRegToInt / VRegToU32) and stage them in the `pending*` fields ; entry
// then expands the staged data into the dense containers, so the dense
// conversion lives in one place.
struct ClassState {
    RegFile  file = RegFile::GPR;   // the register class this state colours
    uint32_t k = 0;
    uint32_t numColors = 0;
    size_t   numVars = 0;
    // The caller-saved colours. Empty = no caller-saved info (never populated, or every colour
    // callee-saved), which takes the same no-op paths.
    ColorSet callerSaved{};
    // Where the smallest-free search starts, wrapping round: 0, except the vector class of a
    // 32-register target, which starts at 16 (the colour order). A value
    // that may use 16..31 takes one, leaving 0..15 to those held there (a VEX-only op's
    // operands, scalars), which find 16..31 in their forbid and so land low.
    uint32_t firstColor = 0;
    // Whether a colour is picked to suit the value's same-value partners (value-partner-color,
    // narrowed by value-partner-color-fn); set per colouring attempt.
    bool partnerColor = false;
    // tightValue[v]: v is live at a point where this class's pressure reaches k, where the
    // spiller seated a copy and its source as one register, so a copy there takes its source's
    // colour (same-value-colour). Size numVars, or empty when the rule is off; set per attempt.
    std::vector<bool> tightValue;
    // lowNeighbour[v]: on a 32-register vector file, v is live at a point where a value held below
    // 16 is live too (low-neighbour-bank). Only such a value needs 16..31 first: one with no such
    // neighbour can take no seat a held value needs, and 0..15 serve it (VEX for its ops). Size
    // numVars, or empty when the rule is off or the file has no 16..31; set per attempt.
    std::vector<bool> lowNeighbour;
    // Whether any value is a low neighbour: only then does one without take 0..15 first.
    bool anyLowNeighbour = false;
    // Whether v searches 16..31 first: with the rule off, every value that may hold them.
    bool prefersHighBank(VReg v) const {
        return lowNeighbour.empty() || (v.num() < lowNeighbour.size() && lowNeighbour[v.num()]);
    }
    // 16..31 on a 32-register vector file; empty on any other file.
    ColorSet upperBank() const {
        return file == RegFile::XMM && k > x64::NUM_XMM_REGS
                   ? ColorSet::below(k) - ColorSet::below(x64::NUM_XMM_REGS) : ColorSet{};
    }
    // Whether v is held below 16 (InstrAccess::vecValuesBelow16, staged as its forbid of 16..31).
    bool heldBelow16(VReg v) const {
        const ColorSet upper = upperBank();
        return !upper.empty() && (forbidOf(v) & upper) == upper;
    }

    // Dense, built at colorClassIntegrated entry from the pending* fields.
    VRegToInt colors;             // size numVars; -1 = uncolored
    BitVector mustBeCalleeSaved;  // size numVars; bit set = constrained
    VRegToColors forbiddenColors; // size numVars; empty = no forbid
    VRegToU32 forbidReason;       // parallel ForbidReason bits; empty = unrecorded
    // The colours the across-call refinement alone forbids each value (refineAcrossCallConstraints):
    // those of its crossed calls' writes no other rule refuses it. A value that finds no other
    // seat may take one of them, saved around the calls that write it, as a must-callee value
    // takes a caller-saved one (relaxedCrosserFallback). Empty = none.
    VRegToColors relaxedLost;
    VRegToInt preferredColors;    // size numVars; -1 = no preferred
    BitVector spillAroundCall;    // size numVars; bit set = needs SPILL/RELOAD around CALLs
    // The values that cross a call under no callee-saved requirement (yieldSeatsToBound): they
    // colour as any other value, and are saved around a call that writes the colour they took.
    BitVector savedAroundCalls;   // size numVars

    // Staging area : populated by the setters before colorClassIntegrated
    // runs (numVars unknown at that point). Entry expands these into the
    // dense forms above and clears them.
    VRegSet   pendingMustBeCalleeSaved;
    VRegSet   pendingSavedAroundCalls;
    VRegToColors pendingForbiddenColors;
    VRegToU32 pendingForbidReason;   // parallel provenance for the above
    VRegToColors pendingRelaxedLost;
    VRegToInt pendingPreferredColors;

    // Dense accessors. Out-of-range v returns the "absent" sentinel for
    // each field (-1 / 0). Lets the hot path replace `c.find(v) /
    // end()` chains with one array-index call.
    int      colorOf(VReg v) const {
        size_t vi = v.num();
        return vi < colors.size() ? colors[vi] : -1;
    }
    ColorSet forbidOf(VReg v) const { return colorsOf(forbiddenColors, v); }
    ColorSet relaxedLostOf(VReg v) const { return colorsOf(relaxedLost, v); }
    int      preferredColorOf(VReg v) const {
        size_t vi = v.num();
        return vi < preferredColors.size() ? preferredColors[vi] : -1;
    }
    // Whether some colour of this class survives a call. SysV's vector class has none: every
    // XMM register is caller-saved.
    bool     hasCalleeSaved() const { return !(ColorSet::below(k) - callerSaved).empty(); }
    // Whether v must take a callee-saved colour: it crosses a call and the class has one. In a
    // class without, the requirement cannot be met by any colour; such a value is saved around
    // its calls whatever it takes (resetSpillAroundCall), and colours as any other value. Read as
    // a requirement there, it switched off the rules that seat a copy with its source and spent
    // registers the spiller had counted once (remez.err_peak, math_selftest's main, 2026-12-14).
    bool     mustBeCallee(VReg v) const {
        return hasCalleeSaved() && v.num() < mustBeCalleeSaved.size() && mustBeCalleeSaved.test(v.num());
    }
    // savedAroundCalls from the set staged or recomputed for the current numVars.
    void     setSavedAroundCalls(const VRegSet& s) {
        savedAroundCalls = BitVector(numVars);
        for (VReg v : s)
            if (v.num() < numVars) savedAroundCalls.set(v.num());
    }
    // spillAroundCall cleared for a colouring attempt: savedAroundCalls, and in a class with no
    // callee-saved colour every value crossing a call, since no colour it can take survives one.
    void     resetSpillAroundCall() {
        spillAroundCall = BitVector(numVars);   // a spill round may have grown numVars
        spillAroundCall |= savedAroundCalls;
        if (!callerSaved.empty() && !hasCalleeSaved()) spillAroundCall |= mustBeCalleeSaved;
    }
};

// The complete across-call constraint state for ONE register class, rebuilt from the
// current IR. The two halves are inseparable: `mustCalleeSaved` is the blanket rule
// ("live across any call => callee-saved register"), and `forbid` carries the precise
// per-value replacement when a refinement relaxes that rule. Relaxing one without
// installing the other leaves a call-live value unconstrained.
struct AcrossCallConstraints {
    VRegToColors forbid;         // per-value forbidden colours
    VRegToU32 forbidReason;      // parallel ForbidReason bits; empty = unrecorded
    VRegSet   mustCalleeSaved;   // values still under the blanket rule
    VRegToColors relaxedLost;    // per-value colours only the across-call refinement forbids
    VRegSet   savedAroundCalls;  // values taken off the blanket rule with no forbid in its place
};

// Remove every RELOAD whose result nothing reads (phi arguments count as reads),
// restricted to `scope` when it is non-null. Returns how many were removed.
size_t removeDeadReloads(CFG& cfg, const VRegSet* scope);

class IntegratedSpillColor {
public:
    IntegratedSpillColor(uint32_t k_gpr, uint32_t k_xmm) {
        gpr_.file = RegFile::GPR;
        gpr_.k = k_gpr;
        xmm_.file = RegFile::XMM;
        xmm_.k = k_xmm;
        xmm_.firstColor = k_xmm > x64::NUM_XMM_REGS ? static_cast<uint32_t>(x64::NUM_XMM_REGS) : 0u;
        // The mask class: colour c is k(c+1), every one caller-saved,
        // so a mask live across a call takes the spill-around-call path.
        mask_.file = RegFile::MASK;
        mask_.k = x64::kNumMaskColors;
        mask_.callerSaved = ColorSet::below(x64::kNumMaskColors);
    }

    bool run(CFG& cfg, AnalysisManager& am);
    // Phases of run(), in order: the internal spill phase and its three steps.
    void runProactiveSpillPhase(CFG& cfg, AnalysisManager& am);
    void runBeladySpillStep(CFG& cfg, AnalysisManager& am);
    // The points over k after one stage of the spill phase, by the shared pressure model.
    void reportStagePressure(CFG& cfg, AnalysisManager& am, const char* stage);
    void runPhiLowerAndCssa(CFG& cfg, AnalysisManager& am);

    // The post-colouring PHORM_VERIFY checks, as one unit the caller can time.
    //
    // The pipeline runs up to THREE colourer instances (main, phi-alignment
    // recolour, in-place-spill recolour), each copying its colours over the
    // pipeline's. Verifying at the end of every run() therefore judges
    // allocations that a later instance replaces, and reports miscompiles in
    // code that is never emitted. So the pipeline defers these and calls them
    // once, on whichever instance last wrote the colours.
    //
    // Default is UNDEFERRED so a direct user of this class (the unit tests)
    // keeps checking without having to know about the sequencing.
    void setDeferVerify(bool b) { deferVerify_ = b; }
    void verifyAllocation(CFG& cfg, AnalysisManager& am);

    // Adopt the allocation the pipeline ended up with, so verifyAllocation
    // judges THAT rather than this instance's own map. Needed because the
    // instance holding the pre-spill snapshot (the main colourer, the only one
    // that ran BeladySpill) is not the instance that produced the final
    // colours, and the recolours are scoped away by the time all colouring is
    // done. Verification-only: nothing downstream reads these back.
    void adoptFinalColors(const VRegToInt& gpr, const VRegToInt& xmm, const VRegToInt& mask,
                          const BitVector& sacGpr, const BitVector& sacXmm, const BitVector& sacMask) {
        gpr_.colors = gpr;  xmm_.colors = xmm;  mask_.colors = mask;
        gpr_.spillAroundCall = sacGpr;  xmm_.spillAroundCall = sacXmm;  mask_.spillAroundCall = sacMask;
    }

    // Struct accessors.
    ClassState& gpr() { return gpr_; }
    ClassState& xmm() { return xmm_; }
    ClassState& mask() { return mask_; }
    const ClassState& gpr() const { return gpr_; }
    const ClassState& xmm() const { return xmm_; }
    const ClassState& mask() const { return mask_; }
    // The state of class `f`.
    ClassState& classState(RegFile f) { return f == RegFile::XMM ? xmm_ : f == RegFile::MASK ? mask_ : gpr_; }

    // Suffixed setters — stage the inputs into ClassState::pending*
    // fields ; colorClassIntegrated's entry expands them into the dense
    // containers once numVars is known.
    void setMustBeCalleeSavedGpr(VRegSet s) { gpr_.pendingMustBeCalleeSaved = std::move(s); }
    void setMustBeCalleeSavedXmm(VRegSet s) { xmm_.pendingMustBeCalleeSaved = std::move(s); }
    void setMustBeCalleeSavedMask(VRegSet s) { mask_.pendingMustBeCalleeSaved = std::move(s); }
    void setCallerSavedColorsGpr(ColorSet s) { gpr_.callerSaved = s; }
    void setCallerSavedColorsXmm(ColorSet s) { xmm_.callerSaved = s; }
    void setForbiddenColorsGpr(VRegToColors m) { gpr_.pendingForbiddenColors = std::move(m); }
    // Provenance for the GPR forbid mask, so a colour failure can name the RULE
    // and not only the registers. Separate setter because the initial staging
    // path and the recompute path both install a mask and each must carry its
    // own reasons; wiring only one leaves the report saying "not recorded".
    void setForbidReasonGpr(VRegToU32 m) { gpr_.pendingForbidReason = std::move(m); }
    void setForbidReasonXmm(VRegToU32 m) { xmm_.pendingForbidReason = std::move(m); }
    void setForbiddenColorsXmm(VRegToColors m) { xmm_.pendingForbiddenColors = std::move(m); }
    void setSavedAroundCallsGpr(VRegSet s) { gpr_.pendingSavedAroundCalls = std::move(s); }
    void setSavedAroundCallsXmm(VRegSet s) { xmm_.pendingSavedAroundCalls = std::move(s); }
    void setRelaxedLostGpr(VRegToColors m) { gpr_.pendingRelaxedLost = std::move(m); }
    void setRelaxedLostXmm(VRegToColors m) { xmm_.pendingRelaxedLost = std::move(m); }
    void setPreferredColorsGpr(VRegToInt m) { gpr_.pendingPreferredColors = std::move(m); }
    void setPreferredColorsXmm(VRegToInt m) { xmm_.pendingPreferredColors = std::move(m); }

    // Recompute the per-class across-call constraint state for the CURRENT IR
    // (the class's RegFile). Set by the pipeline, which captures the colour->physreg maps the
    // forbid computation needs (kept out of this TU so it doesn't include the whole
    // pipeline). Two uses:
    // (1) a spill round mints fresh vregs whose forbids default to 0; reseed the whole
    // class from the mutated IR before the next colour attempt, so a fresh RELOAD dest
    // live across an `#asm` clobber carries the forbid. (2) checkForbiddenColors: verify
    // no colour landed on a forbidden register. Empty => skipped (both are no-ops without it).
    //
    // Returns BOTH halves deliberately: rebuilt separately, a refinement such as the
    // per-callee clobber refinement (PHORM_IPA_CLOBBER) could relax a value off its
    // blanket callee-saved requirement in one and miss the precise forbid meant to
    // replace it in the other, leaving it wholly unconstrained (e.g. in RAX across a call
    // that clobbers RAX). One return value makes that drop impossible.
    void setConstraintRecompute(
            std::function<AcrossCallConstraints(CFG&, AnalysisManager&, RegFile)> f) {
        constraintRecompute_ = std::move(f);
    }

    // The invariant parameter bytes (Ssa::ArgSlotForm), for the spiller's and the victim
    // picker's remat roots: one fact, computed before either runs. Owned by SsaPipeline.
    void setInvariantArgSlots(const InvariantArgSlots* s);

    // Result accessors. gprColors()/xmmColors() return dense
    // std::vector<int> (indexed by VReg ; -1 = uncolored).
    int colorOf(VReg v) const;
    uint32_t numColorsGpr() const { return gpr_.numColors; }
    uint32_t numColorsXmm() const { return xmm_.numColors; }
    uint32_t numColorsMask() const { return mask_.numColors; }
    bool failed() const { return failed_; }
    const VRegList& failingClique() const { return failingClique_; }
    bool failingCliqueXmm() const { return failingCliqueXmm_; }
    // Why the colouring failed, in one line, ready to put in the thrown error.
    // A colour failure is rare and always surprising, so the message has to
    // carry its own diagnosis: WHICH value, WHERE, how many colours existed,
    // how many were taken by live neighbours, which were forbidden and BY NAME,
    // and whether that adds up to genuine pressure or a colourer gap.
    const std::string& failureSummary() const { return failureSummary_; }
    const VRegToInt& gprColors() const { return gpr_.colors; }
    const VRegToInt& xmmColors() const { return xmm_.colors; }
    const VRegToInt& maskColors() const { return mask_.colors; }
    const BitVector& spillAroundCallGpr() const { return gpr_.spillAroundCall; }
    const BitVector& spillAroundCallXmm() const { return xmm_.spillAroundCall; }
    const BitVector& spillAroundCallMask() const { return mask_.spillAroundCall; }

    // Post-coloring soundness verifier (CFG_DEBUG / PHORM_VERIFY): SSA use-sees-def,
    // SPILL-dominates-RELOAD, and phi-input-materialized checks. The forbid-vs-
    // colour compliance check is a sibling, `checkForbiddenColors`, called from run().
    bool verify(CFG& cfg, AnalysisManager& am) const;
    // verify's two colour-dependent checks: a coloured phi operand with no def anywhere,
    // and a slot-homed phi input its edge cannot materialize (returns the count).
    void checkUndefPhiOperands(CFG& cfg, const std::string& fname) const;
    int checkPhiInputMaterialization(CFG& cfg, AnalysisManager& am,
                                     const std::string& fname) const;
    // CFG_DEBUG-only per-block value simulation over an independent liveness: prints
    // maybe-stale-register uses, records no PHORM_VERIFY finding.
    void debugValueSim(CFG& cfg) const;

    // Spill-slot count + remat count from the internal BeladySpiller
    // invocation, for allocator-quality measurement.
    uint32_t proactiveSlotsUsed() const { return proactiveSlotsUsed_; }
    uint32_t proactiveNumRemats() const { return proactiveNumRemats_; }

    // IntegratedSpillColor invokes BeladySpiller + SpilledPhiLower +
    // CssaIsolate internally before its coloring step (the "proactive"
    // spill phase). These accessors expose those passes' stats; all four
    // are zero when the phase is skipped.
    uint32_t proactiveNumSpills() const { return proactiveNumSpills_; }
    uint32_t proactiveNumReloads() const { return proactiveNumReloads_; }
    uint32_t proactiveMaxPressureGpr() const { return proactiveMaxPressureGpr_; }
    uint32_t proactiveMaxPressureXmm() const { return proactiveMaxPressureXmm_; }

    // Skip the internal BeladySpiller + SpilledPhiLower + CssaIsolate calls.
    // Use when invoking IntegratedSpillColor as a pure colorer on
    // already-processed IR (e.g. ssa_pipeline.cpp's phi-alignment
    // recolor pass after the main colour succeeds, or the in-place-
    // spill-net's recolor between spill rounds). Default false.
    void setSkipInternalSpillPhase(bool b) {
        skipInternalSpillPhase_ = b;
    }

    // PHORM_PHI_COLOR_RESERVE. Align-ONLY phi hints,
    // indexed by VReg (-1 = none), keyed on `computePhiAlignmentHints`'s own
    // pre-merge map -- NOT the merged preferredColors (which folds param/ABI +
    // constraint-split hints). Consulted by tryColorOnce's `pick`: a non-member
    // vreg is forbidden a colour a co-live phi affiliate still needs, when an
    // alternate colour is free. Empty (the default, and pass 1) => the reserve
    // mask is always 0 => byte-identical to the unreserved colouring. Only the
    // ssa_pipeline PhiAlignColor recolour pass sets these.
    void setPhiAlignReserveHints(VRegToInt gpr, VRegToInt xmm) {
        alignReserveGpr_ = std::move(gpr);
        alignReserveXmm_ = std::move(xmm);
    }

    // Per-value log of what BOTH pressure-relief passes decided
    // (PHORM_ALLOC_DECISIONS, a function-name substring): whether the per-callee
    // refinement relaxed the value off the blanket callee-saved rule, whether
    // the spiller spilled it anyway, and whether it ended up in a volatile.
    // Their JOIN is what is logged -- see the definition for why "was it
    // relaxed" is not on its own the residual the pin policy needs.
    void logAllocDecisions(CFG& cfg);

    // Color one register class. The integrated spill-emission loop
    // lives here: try a chordal greedy color pass; on color failure
    // run a spill-emission round and retry. Takes CFG &
    // AnalysisManager because the spill round mutates the IR and
    // invalidates analyses.
    bool colorClassIntegrated(
        CFG& cfg, AnalysisManager& am,
        ClassState& cs);

    // tryColorOnce's colour-failure path: records the failing clique and the diagnosis.
    void recordColorFailure(
        const InterferenceGraph& g, ClassState& cs, VReg v, uint32_t k,
        ColorSet forbid, bool isXmm);

    // tryColorOnce's COLOR_TRACE line for a GPR choice (`holder`: colour -> neighbour).
    void traceGprColorChoice(
        const ClassState& cs, VReg v, uint32_t k, int picked, ColorSet used,
        ColorSet forbid, ColorSet reserve, int preferred, bool haveMask,
        ColorSet callerSaved, size_t peoPos, size_t peoTotal, const char* viaName,
        const VReg* holder);

    // One pass of chordal greedy coloring. The spill-emission loop
    // calls this repeatedly with renaming in between.
    bool tryColorOnce(
        const InterferenceGraph& g,
        ClassState& cs,
        const BiasAdj& biasAdj,
        const ifrules::CopyValues& values,
        bool isXmm);

    // Same contract as
    // tryColorOnce but does NOT consult an explicit interference graph.
    // Walks the dom-tree in pre-order (a valid PEO for strict-SSA's
    // chordal IG -- Hack/Goos IPL 2006) and colors each def against the
    // live set at its program point. Gated by PHORM_TIER2_COLOR=1.
    // Same cs/failingClique_ mutation surface as tryColorOnce so the
    // outer spill-retry loop and spillRoundLiveVictim are unchanged.
    bool tryColorOnceDomWalk(
        CFG& cfg,
        AnalysisManager& am,
        ClassState& cs,
        const BiasAdj& biasAdj,
        const ifrules::CopyValues& values,
        bool isXmm);

    // Post-color move-coalescing repair (gated PHORM_BIAS_REPAIR). After a
    // legal coloring, re-seat each surviving non-interfering move-related pair
    // onto a shared color when that color is free among the moved vreg's
    // neighbours and tier-compatible. Recovers copies that the biased pick()
    // only removes via INCIDENTAL same-coloring, which is fragile under a
    // change of k. Returns the number of vregs re-seated. Correctness-safe by construction: only
    // re-seats within an already-valid coloring, never grows the colour set.
    size_t biasRepairColors(
        const CFG& cfg,
        const InterferenceGraph& g,
        ClassState& cs,
        const BiasAdj& biasAdj);

    // Sparse-IFG variant -- consumes the Boissinot point-query adapter
    // instead of the V*V graph. Gated by `PHORM_SPARSE_IFG=1` at the
    // colorClassIntegrated call site ; same return semantics. The two
    // paths share the canTake / sameTier / fixpoint scaffolding via a
    // template body (biasRepairColorsCore) ; the only thing that differs is
    // "is color c taken by any v-neighbour?", which IG answers by
    // enumerating neighbours and IQ answers by scanning cs.colors
    // for vregs of color c and point-querying interference.
    //
    // `occ` (may be null) is the per-colour live-point occupancy map that turns
    // that question into a per-point test instead of a scan over the colour's
    // holders -- the holder scan is what dominated this pass on a large function
    // (5.0M interference queries for 9,369 answers). Null restores the scan. The
    // CALLER owns the map because it also owns the liveness it is built from. The
    // IG overload needs none: walking v's own adjacency is already O(degree).
    size_t biasRepairColors(
        const CFG& cfg,
        const class InterferenceQuery& q,
        ClassState& cs,
        const BiasAdj& biasAdj,
        struct ColourOccupancy* occ);

    // Build copy/phi adjacency for the biased greedy pick. Each edge carries
    // the frequency of the copy that made it (see BiasEdge), which is why it takes
    // the analysis manager: it requests block frequency itself.
    static BiasAdj buildBiasAdjacency(CFG& cfg, AnalysisManager& am);

    // The weight of the copies each of two colourings of the same IR leaves broken (ends on
    // different colours), over the copies whose ends both colourings coloured. A colouring is a
    // GPR and an XMM map. The phi-alignment recolour is kept unless it leaves more.
    static void brokenCopyWeights(CFG& cfg, AnalysisManager& am,
                                  const VRegToInt& gprA, const VRegToInt& xmmA,
                                  const VRegToInt& gprB, const VRegToInt& xmmB,
                                  uint64_t& weightA, uint64_t& weightB);

    // Spill round: surgical dead-RELOAD removal scoped to
    // members of the just-reported failingClique_. Returns the number
    // of RELOADs removed (0 = no progress, caller falls through to
    // spillRoundLiveVictim). Failure-gated so functions the colorer
    // handles first try (e.g. SHA-1) are never touched.
    size_t spillRoundDeadReloads(CFG& cfg);

    // Spill round: live-victim per-use SPILL/RELOAD emission. Picks a
    // victim from failingClique_ (criteria: non-PHI/RELOAD/SPILL def, not
    // a parameter physreg vreg), emits SPILL after the victim's def, and
    // for each regular use emits a fresh-named RELOAD just before the use
    // with the use rewritten to the fresh name. Returns 1 if a victim was
    // spilled, 0 if no suitable victim was available (caller bails to
    // upstream recovery).
    size_t spillRoundLiveVictim(CFG& cfg, AnalysisManager& am, ClassState& cs);

    ClassState gpr_;
    ClassState xmm_;
    ClassState mask_;

    // Pipeline-supplied per-class constraint recompute (see setConstraintRecompute).
    std::function<AcrossCallConstraints(CFG&, AnalysisManager&, RegFile)> constraintRecompute_;
    const InvariantArgSlots* argSlots_ = nullptr;   // see setInvariantArgSlots
    // Assert no colour landed on a forbidden register (recomputed from the final IR
    // via constraintRecompute_). Throws on violation; no-op if the callback is empty.
    void checkForbiddenColors(CFG& cfg, AnalysisManager& am) const;

    bool failed_ = false;
    bool colorTrace_ = false;  // gated per-vreg colorer decision trace (COLOR_TRACE)
    const CFG* traceCfg_ = nullptr;  // current CFG, for def-opcode lookup in the trace

    // PHORM_PHI_COLOR_RESERVE. Align-only phi hints
    // consumed by tryColorOnce's reservation (see setPhiAlignReserveHints).
    // Empty unless the PhiAlignColor recolour pass supplies them.
    VRegToInt alignReserveGpr_;
    VRegToInt alignReserveXmm_;
    VRegToInt alignReserveNone_;   // the mask class has no phi-align hints
    // The align-only hints of class `f` (empty for a mask).
    const VRegToInt& alignReserveFor(RegFile f) const {
        return f == RegFile::XMM ? alignReserveXmm_ : f == RegFile::GPR ? alignReserveGpr_ : alignReserveNone_;
    }
    bool failingCliqueXmm_ = false;
    VRegList failingClique_;
    std::string failureSummary_;   // first failure only; see failureSummary()

    // Set after a colour attempt fails, to re-run the SAME IR with the
    // scarcity preference forced on (see the neighbour-forbid block in
    // tryColorOnceDomWalk). That preference costs a coalesce, and its
    // cheap local pressure test cannot see a clique that forms later in
    // the function, so it is paid only once a failure has proved the
    // ordinary order insufficient. Reset per class at the round loop.
    bool scarcityForce_ = false;

    // Internal spill-phase state.
    uint32_t proactiveNumSpills_ = 0;
    uint32_t proactiveNumReloads_ = 0;
    uint32_t proactiveMaxPressureGpr_ = 0;
    uint32_t proactiveMaxPressureXmm_ = 0;
    bool skipInternalSpillPhase_ = false;

    // Post-coloring repair: re-materialise any spilled phi input
    // homed at a slot which does NOT hold its value on the edge (only
    // knowable post-coloring, once the value's copy/reload web has
    // formed) -- reload it from the slot that does. Repairs both
    // SpilledPhiLower's reloads and the slot-resident-phi spills
    // emitted by BeladySpiller.
    // Returns true iff it inserted materialization instrs (in which case it has
    // already invalidated -- ChangeKind::Cfg when a repair got its own block on a
    // critical edge, else Instrs).
    bool fixPhiReloadSlots(CFG& cfg, AnalysisManager& am);

    uint32_t proactiveSlotsUsed_ = 0;
    uint32_t proactiveNumRemats_ = 0;

    // PHORM_VERIFY: post-coloring reconstruction-equivalence re-check.
    // reconPreSpillIr_ is the strict-SSA IR snapshotted just before the
    // internal BeladySpiller runs (== BeladySpiller's own pre-spill ground
    // truth, since we call it at the snapshot point); reconFreshToOrig_ is
    // the spill+reconstruction provenance copied out of that spiller. After
    // coloring, verifyReconstructionEquivalence re-checks value flow against
    // them to bisect a downstream miscompile. All empty unless verify enabled.
    bool reconVerify_ = false;
    bool reconStages_ = false;   // PHORM_RECON_STAGES: finer post-splow/post-cssa checkpoints
    bool deferVerify_ = false;   // pipeline verifies once on the FINAL allocation instead
    PreSpillSnapshot reconPreSpillIr_;
    VRegToVReg reconFreshToOrig_;
    VRegMap<int32_t> reconEntrySlots_;   // spiller's deferred entry stores
};


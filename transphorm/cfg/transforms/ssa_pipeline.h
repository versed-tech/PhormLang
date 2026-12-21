#pragma once

// ============================================================================
// SSA pipeline orchestrator.
// ============================================================================
//
// Composes SSA construction through physreg rewrite into a single
// transform. Pre-pipeline IR in → allocated, φ-free, physreg IR out.
//
// Production sequence (`SsaPipeline::run`):
//   1. SsaConstructor + PruneDeadPhis
//   2. Address-mode / load-op / (O2) FP-load folds, call-arg overflow,
//      remat hoist, constraint splits, …
//   3. IntegratedSpillColor -- Belady spill -> SpilledPhiLower ->
//      chordal color (the dom-tree walk when `domwalk-color` is ON), then
//      post-color fixPhiReloadSlots; the phi-alignment recolour; and
//      fixPhiReloadSlots again on the adopted colours if a recolour won.
//      CssaIsolate only under `cssa-isolate` (default OFF): the phis'
//      edge moves are all PhiDestruction's (step 5).
//   4. Coalescer — OFF by default (`run-coalescer`); biased coloring
//      already captures the wins. Opt-in only (does not mutate IR /
//      RegRewrite does not apply its decisions).
//   5. PhiDestruction -- PHIs -> parallel copies, which CopyEliminationSsa
//      sequences after RegRewrite, breaking a cycle through a scratch register
//      (or a spill slot); see copy_elim_ssa.h
//   6. Save-around-call for caller-saved live-across-call survivors
//   7. RegRewrite + SPILL/RELOAD lowering
//
// Failure modes:
//   - Coloring failure sets `coloringFailed_`. The pipeline driver
//     throws (or breaks with `break-on-regalloc-fail`). There is **no**
//     graceful fallback to legacy linear-scan — that path is an
//     opt-level / `PHORM_SSA_REGALLOC=0` *selection*, not a recovery.
//
//   - Coalescing decisions (when the pass runs) are recorded but not
//     applied to IR; see `coalesce.h` / `reg_rewrite.h`.

#include <inphorm/color_set.h>
#include <inphorm/phys_reg_set.h>

#include <transphorm/ir_instruction.h>   // VRegToU32, VRegToColors, VRegSet

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/belady_spill.h>
#include <transphorm/cfg/transforms/coalesce.h>
#include <transphorm/cfg/transforms/invariant_arg_slots.h>
#include <transphorm/cfg/transforms/phi_destruct.h>
#include <transphorm/cfg/transforms/prune_dead_phis.h>
#include <transphorm/cfg/transforms/reg_rewrite.h>
#include <transphorm/cfg/transforms/spill_lower.h>
#include <transphorm/cfg/transforms/ssa_construct.h>
#include <transphorm/cfg/transforms/ssa_validate.h>

#include <cstdint>
#include <functional>
#include <unordered_set>

struct RegionalLivenessResult;
struct SsaLivenessResult;

// The set of vregs that are live ACROSS a register-clobbering instruction
// (full-clobber CALL/DROP/CORO_YIELD, or a partial GPR clobber like IDIV /
// shift-by-reg) in the CURRENT IR, split by register class. These must be
// pinned callee-saved (or spilled around the clobber) by the colorer. The
// colorer (IntegratedSpillColor::colorClassIntegrated) re-runs this after
// every spill/rematerialization round because spilling mints renamed/
// rematerialized pieces that newly cross a call and must inherit the
// constraint. Masks (outMask) cross only full clobbers. Defined in ssa_pipeline.cpp.
void computeLiveAcrossCall(CFG& cfg, AnalysisManager& am,
                           VRegSet& outGpr,
                           VRegSet& outXmm,
                           VRegSet& outMask);

// Per-vreg union of the registers actually clobbered across the sites each value is live
// across, using each direct callee's own clobber mask instead of the ABI worst case
// (PHORM_IPA_CLOBBER). Leaves `clobberOf` empty when the
// flag is off. BeladySpill and the colourer must BOTH consult this: the spill stage sizes
// the callee-saved sub-budget before colouring, so refining only the colourer evicts the
// same values and emits byte-identical code.
//
// `hardSitesOnly` leaves out the sites that clobber the whole caller-saved set. A value
// crossing one is only steered to callee-saved (the colourer may still seat it in a volatile
// and spill around the call), so what remains is the union of the HARD forbids: a bound on the
// forbid of every piece a spill splits the value into, whichever sites that piece crosses.
//
// `crossesCall`, when given, takes the values live across a CALL among those sites: the rest
// cross only an instruction's own implicit writes (a shift's RCX, a divide's RAX and RDX).
//
// Per register file: the values of `file` and that file's sites (siteClobbers). A vector wider
// than an xmm is left out: no register keeps its upper half across an ABI call, so
// emitSpillAroundCall brackets it whatever the callee writes.
void computeAcrossCallClobberMasks(CFG& cfg, AnalysisManager& am, RegCls file,
                                   std::unordered_map<VReg, PhysRegSet>& clobberOf,
                                   bool hardSitesOnly, VRegSet* crossesCall);

// Does forbidding a call crosser the colours its crossed sites write (`lost`) leave it one it
// may hold, among `all`, beside those it is already forbidden (`forbidden`)? A value it leaves
// none is no better off relaxed than under the ABI set: it keeps the ABI treatment (steered to
// callee-saved, saved around the calls), in the colourer (refineAcrossCallConstraints) and in
// BeladySpill's crossing fit alike. capsuleBox at v4: values held below 16 (D7) crossing a call
// writing XMM0-15 were relaxed into a forbid of all 32, reloaded at every use (2026-12-20).
bool refinementLeavesSeat(ColorSet lost, ColorSet forbidden, ColorSet all);

struct Function;
// The registers of `file` one instruction clobbers, as computeAcrossCallClobberMasks reads each
// site; empty for none. GPRs: a partial clobber's implicit defs. Vectors: none but a site
// clobbering every caller-saved vector (clobbersCallerSavedVectors). Either file at a call: its
// refined callee mask plus the argument marshal's registers of that file under
// PHORM_IPA_CLOBBER, else the caller-saved set. Masks: the caller-saved set at a site
// clobbering the mask file, never refined (the colourer has no mask forbid to hold a narrower
// answer, and BeladySpill must count what the colourer enforces).
PhysRegSet siteClobbers(const Function* fn, const Instruction& in, AnalysisManager& am, RegCls file);

// Each #asm block's input marshal group made contiguous before the block: any other instruction
// inside it (a reload or a remat put before a member copy) moved, in order, above its first copy.
// The group is one parallel move, so its sources need no sibling pin forbidden -- but only with
// nothing born among the copies. Throws if such an instruction reads a pin a member wrote.
// Returns whether anything moved.
bool keepAsmInputGroupsContiguous(CFG& cfg);

// Every value alive in an #asm block's GPR pin window -- an input pin from its marshal to the
// block (none for a contiguous input group, a parallel move), an output pin from the block to
// its read-out -- with the pin's colours, `f(value,
// colours)`; class filtering is the caller's. The one walk behind the colourer's forbid
// (computeForbiddenGprColors) and BeladySpill's crossing fit, so the spiller budgets the seats
// the colourer gives.
void forEachAsmPinWindowValue(CFG& cfg, const SsaLivenessResult& live, const RegionalLivenessResult* regional,
                              bool useRsp, const std::function<void(VReg, ColorSet)>& f);

// Per-vreg GPR colours the colourer may not use: registers an instruction writes while
// the value is live (call clobbers, param marshals, operand constraints) and the windows
// in which an #asm block's pins occupy their registers. `reasonsOut`, when given, records
// which rule forbade each. Exposed for the conphorm fixtures; defined in ssa_pipeline.cpp.
VRegToColors computeForbiddenGprColors(CFG& cfg, AnalysisManager& am, bool useRsp,
                                       bool hardForbidShiftRcx, VRegToU32* reasonsOut);

// The vector analogue: per value, the XMM colours the colourer may not use (operand rules,
// D7's 16..31 for a value held below 16, #asm pins, a SysV pair return's XMM0:XMM1), with
// the rule behind each in `reasonsOut` (ForbidReason bits). BeladySpill's set-fit reads
// the same map, so the spiller budgets exactly the seats the colourer gives.
VRegToColors computeForbiddenXmmColors(CFG& cfg, AnalysisManager& am, VRegToU32& reasonsOut);

// Eliminate a rotated loop's entry guard when SCEV proves the
// loop always runs >= 1 iteration (its skip edge is provably dead). Returns the
// number of guards eliminated. PHORM_SCEV-gated (default-off). Runs in the SSA
// pipeline; exposed for the [scev] conphorm fixtures. Defined in ssa_pipeline.cpp.
size_t eliminateLoopGuards(CFG& cfg, AnalysisManager& am);

class IntegratedSpillColor;
struct ConstraintSplits;
struct PreferredColors;
struct SsaUnrollRecord;
struct SsaColorRun;

class SsaPipeline : public TransformBase {
public:
    const char* name() const override { return "SsaPipeline"; }

    SsaPipeline(uint32_t k_gpr, uint32_t k_xmm)
        : k_gpr_(k_gpr), k_xmm_(k_xmm) {}

    // Opt-in: hard-forbid RCX for vregs live across SHL/SHR/SAR/ROL/ROR_RR.
    // OFF by default → those vregs go through the soft path
    // (computeLiveAcrossCall → spillAroundCall → emit SPILL/RELOAD around
    // the shift if they end up in RCX). ON tightens the colorer's choice
    // so the spill bracket is avoided entirely when at least one other
    // colour is free. Gated on O2 by the pipeline driver: the failure
    // mode of an over-tight forbid is "function fails to compile" (the
    // SSA pipeline has no graceful-degrade fallback to legacy linear-
    // scan, see pipeline.cpp), so we don't impose it on -O0/-O1
    // baseline runs. See `computeForbiddenGprColors`.
    void setHardForbidShiftRcx(bool on) { hardForbidShiftRcx_ = on; }
    bool hardForbidShiftRcx() const { return hardForbidShiftRcx_; }
    // Enable SSA loop unrolling (O2). Set from PipelineConfig::runLoopUnroll
    // by the OptimizationPipeline; the per-loop factor is the cost model's call.
    void setRunLoopUnroll(bool on) { runLoopUnroll_ = on; }
    // The loop and SLP vectorizers (O2). Set from PipelineConfig::runVectorize.
    void setRunVectorize(bool on) { runVectorize_ = on; }
    // Loop idiom (fill). Set from PipelineConfig::runLoopIdiom.
    void setRunLoopIdiom(bool on) { runLoopIdiom_ = on; }
    // SSA loop rotation. Set from PipelineConfig::runLoopRotate.
    void setRunLoopRotate(bool on) { runLoopRotate_ = on; }
    // Enable MemorySSA load-CSE (O2). Set from PipelineConfig::runLoadCSE.
    // Runs post-SSA-construct where load results are single-def -> value reuse is
    // sound by construction.
    void setRunLoadCSE(bool on) { runLoadCSE_ = on; }
    // Enable MemorySSA store-to-load forwarding (O2). Same strict-SSA placement,
    // beside load-CSE.
    void setRunStoreToLoad(bool on) { runStoreToLoad_ = on; }
    // Narrow-IV recurrence repair (O2). Runs pre-unroll; see the pass header for
    // why this is a pass rather than the PHORM_IDX_WIDEN_VALUE IRGen flag.
    void setRunNarrowIv(bool on) { runNarrowIv_ = on; }
    // Enable MemorySSA dead-store elimination (O2). Same-block only; same
    // strict-SSA placement as load-CSE. Set from PipelineConfig::runDSE.
    void setRunDSE(bool on) { runDSE_ = on; }
    // Enable FP load-op fusion (O2). Set from PipelineConfig::runFpLoadFold.
    void setRunFpLoadFold(bool on) { runFpLoadFold_ = on; }
    // Add-chain reassociation (O2). Set from PipelineConfig::runReassoc.
    void setRunReassoc(bool on) { runReassoc_ = on; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;

    // Stats from each sub-pass.
    uint32_t numPhisInserted() const { return numPhisInserted_; }
    uint32_t numDeadPhisRemoved() const { return numDeadPhisRemoved_; }
    uint32_t numSpills() const { return numSpills_; }
    uint32_t numReloads() const { return numReloads_; }
    uint32_t maxPressureGpr() const { return maxPressureGpr_; }
    uint32_t maxPressureXmm() const { return maxPressureXmm_; }
    uint32_t numColorsGpr() const { return numColorsGpr_; }
    uint32_t numColorsXmm() const { return numColorsXmm_; }
    uint32_t numCoalesced() const { return numCoalesced_; }
    uint32_t numPhisLowered() const { return numPhisLowered_; }
    uint32_t numCopiesEmitted() const { return numCopiesEmitted_; }

    bool coloringFailed() const { return coloringFailed_; }
    // One-line diagnosis of the colour failure, for the thrown error. Empty
    // when the colouring succeeded.
    const std::string& coloringFailureSummary() const { return coloringFailureSummary_; }

    // Stats from the in-pipeline register rewrite.
    uint32_t numOperandsRewritten() const { return numOperandsRewritten_; }
    uint32_t numRedundantMovsRemoved() const {
        return numRedundantMovsRemoved_;
    }

    // Stats from spill/reload lowering.
    uint32_t numSpillsLowered() const { return numSpillsLowered_; }
    int32_t  spillSlotsBytesUsed() const { return spillSlotsBytesUsed_; }

    // Count of (instr, vreg) pairs wrapped in SPILL/RELOAD
    // around a PARTIAL clobberer (IDIV/IMOD/UDIV/UMOD, shifts/rotates) —
    // as opposed to a full caller-saved CALL/CALL_INDIRECT/DROP/CORO_YIELD
    // which is handled separately. Surfaced for a
    // regression test: a function with live-across-IDIV vregs whose
    // callee-saved budget is exhausted must end up with this > 0; a
    // low-pressure function must end up with this == 0.
    uint32_t numPartialClobberSpills() const { return numPartialClobberSpills_; }

    // After the pipeline finishes, this is the color map (vreg →
    // physreg index) RegRewrite consumes.
    const VRegToInt& gprColors() const { return gprColors_; }
    const VRegToInt& xmmColors() const { return xmmColors_; }
    const VRegToInt& maskColors() const { return maskColors_; }   // colour c is k(c+1)

    // Coalescing decisions from the opt-in Coalescer (`run-coalescer`).
    // Empty on the production path; RegRewrite does not apply them.
    const std::vector<std::pair<VReg, VReg>>& coalescedPairs() const {
        return coalescedPairs_;
    }

    // run's phases, in order (ssa_pipeline.cpp). What two phases share travels in the
    // structs declared above, defined beside run.
    void resetRunStats(CFG& cfg);
    void constructSsa(CFG& cfg, AnalysisManager& am);
    void earlyScalarPasses(CFG& cfg, AnalysisManager& am);
    void midlevelPasses(CFG& cfg, AnalysisManager& am);
    void closeLoopsEarly(CFG& cfg, AnalysisManager& am);
    void shapeLoopsForUnroll(CFG& cfg, AnalysisManager& am);
    void unrollAndVectorize(CFG& cfg, AnalysisManager& am, SsaUnrollRecord& u);
    void foldAddressesAndLoads(CFG& cfg, AnalysisManager& am, bool didFullUnroll);
    bool postUnrollSimplify(CFG& cfg, AnalysisManager& am);
    void lateUnrollPasses(CFG& cfg, AnalysisManager& am, SsaUnrollRecord& u);
    void lsrAndFpFolds(CFG& cfg, AnalysisManager& am, const SsaUnrollRecord& u);
    void lateSimplify(CFG& cfg, AnalysisManager& am);
    void lateMemoryPasses(CFG& cfg, AnalysisManager& am);
    void finalSsaPasses(CFG& cfg, AnalysisManager& am);
    void stageColorer(CFG& cfg, AnalysisManager& am, const ConstraintSplits& constraintSplits,
                      const PreferredColors* extraHints, IntegratedSpillColor& c);
    void adoptColoring(const IntegratedSpillColor& c, SsaColorRun& r);
    void colorRegisters(CFG& cfg, AnalysisManager& am, const ConstraintSplits& constraintSplits,
                        SsaColorRun& r);
    void alignPhiColors(CFG& cfg, AnalysisManager& am, const ConstraintSplits& constraintSplits,
                        SsaColorRun& r);
    void inPlaceSpillNet(CFG& cfg, AnalysisManager& am, const ConstraintSplits& constraintSplits,
                         SsaColorRun& r);
    void finishColoring(CFG& cfg, AnalysisManager& am, IntegratedSpillColor& color,
                        SsaColorRun& r);
    void destructPhis(CFG& cfg, AnalysisManager& am);
    void spillAroundCalls(CFG& cfg, AnalysisManager& am, const SsaColorRun& r);
    void rewriteRegisters(CFG& cfg, AnalysisManager& am, const SsaColorRun& r);
    void lowerSpillsAndFrame(CFG& cfg, AnalysisManager& am);

    uint32_t k_gpr_;
    uint32_t k_xmm_;
    bool hardForbidShiftRcx_ = false;
    bool runLoopUnroll_ = false;   // O2 SSA loop unrolling enable
    bool runVectorize_ = false;    // O2 loop + SLP vectorizer enable
    bool runLoopIdiom_ = false;    // O2 loop-idiom fill enable
    bool runLoopRotate_ = false;   // O2 SSA loop rotation enable
    bool runReassoc_    = false;   // O2 add-chain reassociation enable
    bool runLoadCSE_ = false;      // O2 MemorySSA load-CSE enable
    bool runStoreToLoad_ = false;  // O2 MemorySSA store-to-load forwarding
    bool runNarrowIv_ = false;     // O2 narrow-IV recurrence repair (pre-unroll)
    bool runDSE_ = false;          // O2 MemorySSA dead-store elimination
    bool runFpLoadFold_ = false;   // O2 FP load-op fusion enable
    uint32_t numPhisInserted_ = 0;
    uint32_t numDeadPhisRemoved_ = 0;
    uint32_t numSpills_ = 0;
    uint32_t numReloads_ = 0;
    uint32_t maxPressureGpr_ = 0;
    uint32_t maxPressureXmm_ = 0;
    uint32_t numColorsGpr_ = 0;
    uint32_t numColorsXmm_ = 0;
    uint32_t numCoalesced_ = 0;
    uint32_t numPhisLowered_ = 0;
    uint32_t numCopiesEmitted_ = 0;
    uint32_t numOperandsRewritten_ = 0;
    uint32_t numRedundantMovsRemoved_ = 0;
    uint32_t numSpillsLowered_ = 0;
    int32_t  spillSlotsBytesUsed_ = 0;
    uint32_t numPartialClobberSpills_ = 0;
    uint32_t slotsUsed_ = 0;       // # distinct spill slots
    uint32_t numRemats_ = 0;       // # remat'd values
    uint32_t residualMovs_ = 0;    // MOV_RR / MOVSD_RR survivors post copy-elim
    bool coloringFailed_ = false;
    std::string coloringFailureSummary_;
    VRegToInt gprColors_;
    VRegToInt xmmColors_;
    VRegToInt maskColors_;
    std::vector<std::pair<VReg, VReg>> coalescedPairs_;
    // Ssa::ArgSlotForm's fact for this function, staged on every colourer (stageColorer).
    InvariantArgSlots argSlots_;
};

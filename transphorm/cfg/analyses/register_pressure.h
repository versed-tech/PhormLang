#pragma once

// ============================================================================
// Unified register-pressure model.
// ============================================================================
//
// ONE peak-pressure walk shared by every consumer:
// `belady_spill` (the AUTHORITY -- it decides real spills), the unroll cost
// model (`computeUnrollFactor`), LICM's hoist gate, and the IV passes
// (INDVARS width / index-unify / LSR base-hoist). A transform's PRE-regalloc
// pressure estimate then matches what the allocator will actually do, because it
// is literally belady's computation.
//
// This is belady_spill's per-point peak-pressure walk lifted to run standalone on
// the current IR. It is fully STATIC (belady runs it at entry, before any spill
// decision -- even the callee-saved sub-budget is a pure liveness+call scan), so
// the pre-regalloc clients get exactly belady's numbers. The `PressurePolicy`
// knobs are the union of what belady / unroll / LICM each baked in; each client
// sets the subset it needs and leaves the rest at their (belady-shaped) defaults.

#include <inphorm/color_set.h>
#include <inphorm/vreg.h>   // RegCls
#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

struct KeptLiveness;
struct RegionalLivenessResult;
namespace ifrules { struct CopyValues; }

// The seats a point's live values take, as the colourer takes them: copies of one value
// (ifrules::CopyValues, value-based interference) share their source's register, so they
// hold ONE seat between them. firstOfValue(v) answers whether v takes a seat at the current
// point -- false for a second copy of a value already seated there. `values` null: every vreg
// a seat (flag pressure-copy-values=0, or value-interference=0, the colourer's own switch).
struct ValueSeats {
    const ifrules::CopyValues* values = nullptr;
    std::vector<uint32_t> stamp;   // stamp[root] == point: that value is seated at this point
    uint32_t point = 1;
    void nextPoint() { ++point; }
    bool firstOfValue(VReg v);
};

// Whether the pressure model seats copies of a value once: both pressure-copy-values and
// value-interference on.
bool pressureSeatsCopyValues();

// A budget that is not checked. Zero is a real budget -- an `#asm` block reserving every
// allocatable register leaves the values crossing it none -- so it cannot also mean "none".
constexpr uint32_t kNoPressureBudget = UINT32_MAX;

// Budget for one pressure query. `calleeGpr`, `calleeXmm` and `calleeMask` are each class's
// callee-saved sub-budget: k less the registers its confining sites take (calleeSeatsOf).
struct PressureBudget {
    uint32_t gpr = kNoPressureBudget;
    uint32_t xmm = kNoPressureBudget;
    uint32_t calleeGpr = kNoPressureBudget;
    uint32_t mask = kNoPressureBudget;   // the AVX-512 opmasks, counted apart from both
    uint32_t calleeXmm = kNoPressureBudget;
    uint32_t calleeMask = kNoPressureBudget;
};

// One counted point, for PressurePolicy::onPoint: the counts after counting it, and the
// live virtual registers of each class (collected only when an observer is set).
struct PressurePoint {
    CFGBlock* block;
    size_t idx;
    uint32_t gpr, xmm, gprCallee;
    uint32_t gprLocal, xmmLocal;   // of gpr / xmm, the ones defsInRegion holds (0 without it)
    const std::vector<VReg>& gprLive;
    const std::vector<VReg>& xmmLive;
};

struct PressurePolicy {
    // Region to walk, IN ORDER: null = every reachable block in cfg.blocks order
    // (belady, whole function); else exactly this block list (a loop's blocks, for
    // unroll / LICM / IV gates). Ordered because the invariant/local split is
    // captured at the FIRST point achieving each class peak -- a set's iteration
    // order would pick a different tie among equal-peak points.
    const std::vector<CFGBlock*>* region = nullptr;
    // Discount predicate: return false to NOT count `vr` (unroll's foldable
    // pass-throughs + transit-dropped GPR invariants -- they fold away / spill
    // pre-emit, so they don't gate). null = count every live vreg (belady).
    std::function<bool(VReg)> include = nullptr;
    // Split each counted vreg into INVARIANT (not in this set) vs LOCAL (in it) at
    // the peak point, for the per-class headroom math. null = no split.
    const VRegSet* defsInRegion = nullptr;
    // Each class's values confined to callee-saved seats (collectCalleeConfined). null = no
    // callee-saved sub-budget tracking for that class (belady passes all three).
    const VRegSet* calleeGpr = nullptr;
    const VRegSet* calleeXmm = nullptr;
    const VRegSet* calleeMask = nullptr;
    // Count the instruction's def at each point as pressure (belady: true, its
    // "pressure just after defining at i"; the unroll walk uses liveBefore only).
    bool addDefAtPoint = true;
    // Count each point as the colourer's cliques (interference_rules.h) instead: the larger
    // of what is live before the instruction and, at a def, what is live where the def's
    // partners are read off plus the def and the sources it may not share a register with.
    // A source dying at a def it may share (the tied operand of a two-address op) is then
    // not counted twice, as addDefAtPoint counts it. For a check of what the colourer faces.
    bool colourerClique = false;
    // Count live PHYSICAL registers too (an `#asm` in()/out() pin, a call-argument COPY):
    // they hold a register at that point as surely as a virtual does. Belady and LICM leave
    // them out (false); the remat-chain hoist's gate always counted them.
    bool countPhysical = false;
    // Stop the walk the instant either class exceeds budget (belady's provably-no-
    // spill fast path). false = walk fully and report the true peak.
    bool earlyExitOverBudget = false;
    // Stop the walk once EVERY class's peak has reached its number here, for a gate that asks
    // only whether each peak is below it (0 = a class the gate does not ask about). A peak
    // returned at or above its number is then a lower bound, one below it exact. null = the
    // whole region.
    const PressureBudget* enough = nullptr;
    // Optional per-point observer, called after counting each point. The live lists
    // are collected ONLY when this is set. Lets belady keep its exact pressure dump
    // (PHORM_PRESSURE_TRACE) and LoadCSE price a range extension in the value's own
    // class without a private walk.
    std::function<void(const PressurePoint&)> onPoint = nullptr;
    // The copy roots to seat values by (ValueSeats). null: the walk builds them from the CFG
    // when pressureSeatsCopyValues(); a pass asking many questions between edits that leave
    // copies alone (if-conversion's sweep) builds them once and passes them.
    const ifrules::CopyValues* values = nullptr;
};

struct PressureResult {
    uint32_t peakGpr = 0, peakXmm = 0, peakMask = 0;
    uint32_t peakGprCallee = 0;                 // callee-saved-required GPR peak
    uint32_t peakXmmCallee = 0, peakMaskCallee = 0;
    // Invariant/local split captured AT the class peak (0 unless defsInRegion set).
    uint32_t invGprAtPeak = 0, locGprAtPeak = 0;
    uint32_t invXmmAtPeak = 0, locXmmAtPeak = 0;
    bool overBudget = false;                    // exceeded any class's budget or callee sub-budget
};

// The values a region DEFINES and USES; a phi's inputs count as uses. What the
// TRANSIT discount keys on: a GPR value live across a loop but neither defined nor
// used in it is spilled around the loop by BeladySpill and reloaded only at its
// use outside, so it holds no register in the loop body and must not gate a
// transform that needs one there. Shared by unroll's and LICM's gates.
void collectRegionDefsUses(const std::vector<CFGBlock*>& region,
                           VRegSet& defs,
                           VRegSet& uses);

// The transit discount as a PressurePolicy::include filter over `region`: an XMM value
// always counts, a GPR value only when the region defines or reads it. Fills `defs` and
// `uses`, which the filter reads, so they must outlive it.
std::function<bool(VReg)> transitDiscountInclude(const std::vector<CFGBlock*>& region,
                                                 const Function* fn,
                                                 VRegSet& defs,
                                                 VRegSet& uses);

// Compute peak register pressure over the policy's region.
//
// LIVENESS SOURCE -- read this before writing a call. `regional` selects the
// regional liveness path; when it is null the flat `live` bitvectors are walked
// instead. The two are NOT interchangeable: under the regional gate
// (`regionalAllocEnabled()`, DEFAULT ON) the flat per-point
// buffer is deliberately never built, so `regional = nullptr` leaves NO usable
// source. Pass it exactly as belady / licm / loop_unroll do:
//
//     regionalAllocEnabled() ? live->ensureRegional(cfg, am) : nullptr
//
// Getting this wrong throws, naming this fix.
PressureResult computePressure(CFG& cfg, const Function* fn,
                               const SsaLivenessResult* live,
                               const RegionalLivenessResult* regional,
                               const PressureBudget& budget,
                               const PressurePolicy& policy);

// Convenience: does adding `dInv` invariant + `dLoc` local registers of `cls` at
// the region's peak stay within budget? The query the IV passes use --
// "is widening/unifying/hoisting affordable here?". `base` is a prior
// computePressure result for the region; the deltas model the transform's effect
// (an invariant hoisted base, a wider IV, etc.) without re-running the walk.
bool fitsWithDelta(const PressureResult& base, const PressureBudget& budget,
                   bool xmm, int dInv, int dLoc);

class AnalysisManager;

// Whether a value of register file `file` live across `I` can only sit in a callee-saved
// register: `I` destroys every caller-saved register of the file (a full-clobber call for the
// GPRs, an ABI call for the vectors, any clobber of the opmask file for the masks), or it is an
// `#asm` block pinning every one of them among the file's `k` allocatable registers.
bool isCalleeConfiningSite(const Function* fn, const Instruction& I, RegCls file, uint32_t k);

// The values of `file` live across a confining site that leaves the file a seat (`seatsAt(I)`
// nonzero): the ones that must take a callee-saved register. BeladySpill's callee-saved
// sub-budget set, and for the GPRs the candidate set its cold/transit rules consider. A site
// leaving no seat confines nothing: BeladySpill sends what crosses it to memory there. Nor does
// an ABI call confine a vector wider than an xmm, which keeps no register across it.
// `bound` takes the part of `out` that crosses a site bindsItsCrossers holds to: what a budget
// counts. The rest crosses cold calls alone, and may sit in any register, saved around them.
void collectCalleeConfined(CFG& cfg, const Function* fn, const SsaLivenessResult* live,
                           const RegionalLivenessResult* regional, RegCls file, uint32_t k,
                           const std::function<uint32_t(const Instruction&)>& seatsAt, VRegSet& out,
                           VRegSet& bound);

// How often loop `L` iterates: its back edges' frequency. Not its header's, which also counts
// the entries: in a loop not rotated (-O0) the body runs one exit less often than the header.
// Reads BlockFrequencyAnalysis, run by the caller.
uint64_t loopIterations(const LoopInfo* L);

// Whether the values crossing site `I` in `B` must hold a callee-saved register wherever they
// are live. A call that runs on fewer than cold-freq-pct of its innermost loop's iterations does
// not bind them: saving each around it costs a store and a load there, less than the reload an
// iteration that evicting it costs. An #asm block has no such bracket and always binds.
// Reads BlockFrequencyAnalysis, run by the caller.
bool bindsItsCrossers(const Function* fn, const CFGBlock* B, const Instruction& I);

// The ONE definition of a "hot" block of a loop, and of a value "hot in an enclosing loop".
// `cold-by-freq` (default): a block whose frequency is at least `cold-freq-pct` of its loop
// header's; otherwise, a block dominating every back-edge source. Memoized per loop and per
// (loop, value); construct one per function.
struct LoopHotness {
    CFG& cfg;
    bool byFreq;
    uint64_t coldPct;
    bool trace;
    FlatMap<LoopInfo*, FlatSet<size_t>> blocksCache;
    FlatMap<uint64_t, bool> enclMemo;
    LoopHotness(CFG& cfg, AnalysisManager& am);
    const FlatSet<size_t>& hotBlocksOf(LoopInfo* L);
    // `v` is read in a hot block of some loop enclosing L.
    bool hotInEnclosingLoop(VReg v, LoopInfo* L);
};

// BeladySpill KEEPS `v` -- live across loop L but unused in it -- in a register at L's header
// instead of transit-dropping it: `spare-encl-hot-transit`, a value read every iteration of an
// enclosing loop and live across a constraint site (any value, under `spare-encl-hot-any`).
// A pre-regalloc gate discounting transit values must not discount these: they hold a register.
bool beladySparesTransit(VReg v, LoopInfo* L, const VRegSet& acrossConstraint, LoopHotness& hot);

// computePressure over kept block rows (KeptLiveness) instead of the analysis's: the same
// walk, so the same answer for the same liveness, for a pass that edits between questions.
// Physical registers are not counted (countPhysical throws).
PressureResult computePressureKept(CFG& cfg, const Function* fn, const KeptLiveness& kept,
                                   const PressureBudget& budget, const PressurePolicy& policy);

// Peak pressure over a loop's blocks, liveBefore-only -- the question a pre-regalloc gate asks
// before making one more value loop-live. `discountTransit` leaves out GPR values live across
// the loop but neither defined nor used in it (collectRegionDefsUses): the allocator keeps them
// in memory around the loop, so they hold no register inside it. Without it, the state of an
// enclosing loop counts against every loop nested in it. `countPhysical` as in PressurePolicy.
PressureResult loopPeakPressure(CFG& cfg, const std::vector<CFGBlock*>& region,
                                const SsaLivenessResult* live,
                                const RegionalLivenessResult* regional,
                                bool discountTransit, bool countPhysical);

// How many of the values, each allowed the colours in its set, can hold distinct
// colours at once: a maximum bipartite matching by augmenting paths (Kuhn). All of
// them seated is exactly Hall's condition over every subset. The colourer's failure
// diagnostic and BeladySpill's residency test ask the same question through this.
size_t maxColourMatching(const std::vector<ColorSet>& allowedOf, uint32_t k);

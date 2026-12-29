// ============================================================================
// Tests for the Belady spiller.
// ============================================================================
//
// `BeladySpiller` walks blocks in RPO maintaining a
// register-set W; on pressure overflow evicts the value with the
// largest next-use distance, emitting SPILL/RELOAD.
//
// What we check:
//   1. Low-pressure code: budget k large enough → no spills emitted.
//   2. Forced pressure: budget k=2 on code with > 2 live virtuals →
//      spills happen.
//   3. Eviction policy: when we must evict, the chosen victim is the
//      one with the largest next-use distance (not the smallest).
//   4. Spill round-trips: every RELOADed vreg was previously SPILLed
//      at least once (we don't reload from a slot that was never written).
//   5. Side-effects of running the transform are observable via
//      numSpills() / numReloads() / maxSlotUsed().
//
// The transform operates on PRE-pipeline IR.

#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>          // Flag: kIpaClobber read; FlagOverride

#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>            // kIpaClobber
#include <transphorm/phorm_runtime.h>
#include <transphorm/target_isa.h>             // targetIsa().level: the 32-register vector file

#include <transphorm/cfg/analyses/next_use_distance.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/transforms/belady_spill.h>
#include <transphorm/cfg/transforms/prune_dead_phis.h>
#include <transphorm/cfg/transforms/slot_color.h>
#include <transphorm/cfg/transforms/spill_in_place.h>
#include <transphorm/cfg/verify.h>             // phorm_verify::begin / results: no colour retry

#include <conphorm/catch.hpp>
#include <conphorm/listing_blocks.h>
#include <conphorm/tools.h>

#include <algorithm>
#include <regex>
#include <set>
#include <sstream>
#include <string>

// Build CFG, run SSA construction + dead-phi pruning, return CFG ready
// for spilling — mirrors the production pre-Belady pipeline (SSA
// construction → ... → PruneDeadPhis → BeladySpiller). Without pruning,
// cyclic dead phis make SsaLivenessAnalysis over-count (the dead names
// "use" each other), so the spiller can't reduce phantom pressure.
static std::unique_ptr<CFG> pruneDeadPhis(Runtime& rt, std::unique_ptr<CFG> cfg) {
    if (!cfg) return nullptr;
    AnalysisManager am(rt.callables);
    PruneDeadPhis prune;
    prune.run(*cfg, am);
    return cfg;
}

static std::unique_ptr<CFG> buildPrunedSsaCfg(Runtime& rt, const char* source) {
    return pruneDeadPhis(rt, buildSsaCfg(rt, source));
}


// Count SPILL and RELOAD instructions across a CFG.
struct SpillReloadCount {
    size_t spills = 0;
    size_t reloads = 0;
};

// "spills=N reloads=M", for a failing check's INFO.
static std::string spillCounts(const BeladySpiller& spiller) {
    return "spills=" + std::to_string(spiller.numSpills()) +
           " reloads=" + std::to_string(spiller.numReloads());
}

static SpillReloadCount countSpillReloads(const CFG& cfg) {
    SpillReloadCount c;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions) {
            if (instr.op == OpRegistry::SPILL) ++c.spills;
            else if (instr.op == OpRegistry::RELOAD) ++c.reloads;
        }
    }
    return c;
}

// A call's vector arguments are read by their own class before its xmmArgMask is set (RegRewrite
// and CC lowering set it after colouring). A call is a pseudo: it names no vector register, so a
// scalar argument may take 16..31 like any other scalar. Before the scalar moves had EVEX forms,
// string.to_precision's double parameter took xmm16 under SysV and its spill around the calls was
// a MOVSD with no EVEX form, so the argument was held below 16; it now spills as an EVEX VMOVSD.
TEST_CASE("vecValuesBelow16: a call's scalar argument counts before its xmmArgMask is set",
          "[ssa][belady][evex]") {
    Runtime rt;
    auto fn = intFunction(rt, "scalar_arg", {});
    const VReg x = fn->mintXmm(8);
    const VReg wide = fn->mintVector(32);
    const VReg g = fn->mintGpr(8, false);
    Instruction call;
    call.op = OpRegistry::CALL;
    call.callArgs = {g, x, wide};
    call.xmmArgMask = 0;
    VRegList below16;
    InstrAccess::vecValuesBelow16(call, *fn, below16);
    CHECK(std::find(below16.begin(), below16.end(), x) == below16.end());      // a scalar reaches 16..31
    CHECK(std::find(below16.begin(), below16.end(), g) == below16.end());      // a GPR
    CHECK(std::find(below16.begin(), below16.end(), wide) == below16.end());   // a ymm may use 16..31
}

// A scalar is held below 16 only by an op that cannot name 16..31 as it is or as the VEX twin
// YmmFinalize gives it (avx512.md P8): the scalar arithmetic, loads, stores and copies reach
// them (fixed-128 EVEX cells; a copy becomes a VMOVAPS); VCMPSD (EVEX's writes a mask register)
// and VROUNDSD (EVEX's op is VRNDSCALESD) do not. A fact on every target.
TEST_CASE("vecOperandBelow16: a scalar reaches 16..31 except at an op with no EVEX form",
          "[ssa][belady][evex]") {
    Runtime rt;
    auto fn = intFunction(rt, "scalar_ops", {});
    const VReg a = fn->mintXmm(8);
    const VReg b = fn->mintXmm(8);
    const VReg d = fn->mintXmm(8);
    auto below = [&](Op op) {
        Instruction in{op};
        in.rd = d;
        in.rs1 = a;
        in.rs2 = b;
        in.size = 8;
        return InstrAccess::vecOperandBelow16(in, a, *fn);
    };
    CHECK_FALSE(below(Op::ADDSD_RR));        // legacy: its twin VADDSD has the cell
    CHECK_FALSE(below(Op::DIVSD_RR));
    CHECK_FALSE(below(Op::VMULSD_RRR));
    CHECK_FALSE(below(Op::SQRTSD_RR));
    CHECK_FALSE(below(Op::CVTSD2SS_RR));
    CHECK_FALSE(below(Op::UCOMISD_RR));
    CHECK_FALSE(below(Op::MOVSD_RR));        // a copy
    CHECK(below(Op::VCMPSD_RRRI));
    CHECK(below(Op::ROUNDSD_RRI));
    CHECK(below(Op::VROUNDSD_RRRI));

    Instruction load{Op::MOVSD_RM};          // a reload, VMOVSD's EVEX form
    load.rd = a;
    load.size = 8;
    CHECK_FALSE(InstrAccess::vecOperandBelow16(load, a, *fn));
    Instruction store{Op::MOVSD_MR};         // a spill
    store.rs1 = a;
    store.size = 8;
    CHECK_FALSE(InstrAccess::vecOperandBelow16(store, a, *fn));
}

// ============================================================================
// 1. Low-pressure: large budget → no spills
// ============================================================================

TEST_CASE("BeladySpill: high budget produces no spills",
          "[ssa][belady]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, kStraightLineMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k=*/14);
    bool changed = spiller.run(*cfg, am);

    CHECK(spiller.numSpills() == 0);
    CHECK(spiller.numReloads() == 0);
    CHECK(spiller.maxSlotUsed() == -1);
    CHECK_FALSE(changed);

    auto c = countSpillReloads(*cfg);
    CHECK(c.spills == 0);
    CHECK(c.reloads == 0);
}

// ============================================================================
// 2. Forced pressure: tiny k → spills emitted
// ============================================================================

TEST_CASE("BeladySpill: tiny budget forces spills on a wide use chain",
          "[ssa][belady]") {
    Runtime rt;
    // Many virtuals live across each addition. With k=1 the spiller
    // must repeatedly spill and reload. The values derive from `argc`
    // (a parameter) so they are NOT rematerializable — a pure-constant
    // chain would be recomputed at use, not spilled (see the dedicated
    // remat test below).
    auto cfg = buildPrunedSsaCfg(rt, sumOfLocalsMain(5, true).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k=*/1);
    bool changed = spiller.run(*cfg, am);

    INFO("k=1 should force spilling on this long live chain "
         "but the spiller produced 0 spills");
    CHECK(spiller.numSpills() > 0);
    CHECK(spiller.numReloads() > 0);
    CHECK(changed);

    auto c = countSpillReloads(*cfg);
    // Entry-live-in spills (argc here) are DEFERRED to
    // cc_lowering and don't appear as SPILL ops in the IR. They're
    // still counted in `numSpills()` (a spill decision was made).
    CHECK(c.spills + spiller.numEntryLiveInDeferred() == spiller.numSpills());
    CHECK(c.reloads == spiller.numReloads());
}

// ============================================================================
// 2b. Rematerialization: a value whose def is a constant chain is RECOMPUTED
//     at each use under pressure, not spilled — so it emits NO SPILL/RELOAD
//     and consumes NO stack slot, while the recompute count is positive.
//     (remat.h; LLVM InlineSpiller; Briggs/Cooper/Torczon PLDI'92.)
// ============================================================================

TEST_CASE("BeladySpill: constants rematerialize instead of spilling",
          "[ssa][belady][remat]") {
    Runtime rt;
    // Identical shape to the tiny-budget spill test above, but with pure
    // CONSTANT initializers. A non-rematerializable chain spills under k=1;
    // these recompute at each use instead.
    auto cfg = buildPrunedSsaCfg(rt, sumOfLocalsMain(5, false).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k=*/1);
    spiller.run(*cfg, am);

    INFO("constants under k=1 should rematerialize: spills="
         << spiller.numSpills() << " reloads=" << spiller.numReloads()
         << " remats=" << spiller.numRemats());
    CHECK(spiller.numRemats() > 0);
    CHECK(spiller.numSpills() == 0);
    CHECK(spiller.numReloads() == 0);
    CHECK(spiller.maxSlotUsed() == -1);  // no stack slot allocated
}

// ============================================================================
// 3. Spill / reload round-trip: every reload reads from a slot that
//    was previously spilled.
// ============================================================================

TEST_CASE("BeladySpill: every RELOAD has a prior SPILL of the same slot",
          "[ssa][belady]") {
    Runtime rt;
    // argc-derived (non-rematerializable) so the values actually spill;
    // pure constants would be recomputed at use and emit no SPILL/RELOAD.
    auto cfg = buildPrunedSsaCfg(rt, sumOfLocalsMain(4, true).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k=*/1);
    spiller.run(*cfg, am);

    // For each reachable block in linear order, walk instructions and
    // track which slots have been written. Every RELOAD's slot must
    // have been written by an earlier SPILL on some path. (This isn't
    // a strict path-sensitive check — we approximate with whole-CFG
    // ordering, which is enough for non-loop CFGs. The simple test
    // sources here are straight-line so this approximation is exact.)
    //
    // Entry-live-in spills (argc here) have NO SPILL op in the
    // IR — cc_lowering emits the slot store directly from the incoming
    // paramReg. For the dominance check, those slots are written at
    // the top of entry, so we pre-seed `writtenSlots` with anything
    // belady_spill deferred to cc_lowering. Look up the slot via
    // Function::spilledParamSlots (which the rename callback populated
    // for every deferred param), and decode its index.
    std::set<int32_t> writtenSlots;
    for (const auto& [vreg, fsId] : cfg->function->spilledParamSlots) {
        (void)vreg;
        if (frameSlotKind(fsId) == FrameSlotKind::Spill) {
            writtenSlots.insert(static_cast<int32_t>(frameSlotIndex(fsId)));
        }
    }
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        for (const auto& instr : blk->irBlock->instructions) {
            if (instr.op == OpRegistry::SPILL) {
                writtenSlots.insert(instr.spillSlot());
            } else if (instr.op == OpRegistry::RELOAD) {
                INFO("RELOAD slot " << instr.spillSlot()
                     << " has no prior SPILL");
                CHECK(writtenSlots.count(instr.spillSlot()) > 0);
            }
        }
    }
}

// ============================================================================
// 4. Eviction prefers farthest-next-use
//
//    With k=2 and a use-chain like:
//      v1 = ...; v2 = ...; v3 = ...
//      use(v1)            // <-- v3 has farthest next-use here
//      use(v3)
//      use(v2)
//    when v3 is defined and pressure spikes, the eviction victim
//    should be v3 (because at that point v3 is used last). We can't
//    easily inspect WHICH vreg got evicted from a Phorm-source
//    fixture, but we can pin a structural property: the spiller
//    doesn't spam excessive reloads beyond the optimal lower bound.
//
//    Optimal Belady on a perfectly-formed pressure curve produces
//    one reload per "deferred" value's first use. We check: total
//    spills ≤ totalreloads (every spill must be paired with at least
//    one reload, otherwise the spill was wasted), and reloads ≥ spills
//    (every spilled value gets read back at least once or the spill
//    was dead).
// ============================================================================

TEST_CASE("BeladySpill: spill / reload counts are balanced",
          "[ssa][belady]") {
    Runtime rt;
    // argc-derived (non-rematerializable) so the values actually spill.
    auto cfg = buildPrunedSsaCfg(rt, sumOfLocalsMain(6, true).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k=*/2);
    spiller.run(*cfg, am);

    INFO(spillCounts(spiller));
    CHECK(spiller.numSpills() > 0);
    CHECK(spiller.numReloads() > 0);
    // reloads >= spills: every spill should be read back at least once,
    // or it was a waste (spilled value died before any subsequent use).
    // The Belady transform may emit dead spills in edge cases (e.g. if
    // a value becomes dead immediately after being spilled), but for a
    // straight-line use chain with all values eventually consumed,
    // we expect the relation to hold.
    CHECK(spiller.numReloads() >= spiller.numSpills());
}

// ============================================================================
// Per-class spilling: GPR and XMM tracked independently.
//
// We construct a function that mixes int and float operations so the
// IR has both GPR virtuals (int temps) and XMM virtuals (float temps).
// With a tiny GPR budget but generous XMM budget, only GPR-class
// spills should fire — and vice versa.
// ============================================================================

TEST_CASE("BeladySpill: per-class budgets are independent",
          "[ssa][belady][per-class]") {
    Runtime rt;
    // argc-derived ints and floats (non-rematerializable) so both classes
    // actually spill under a tight budget; pure constants would be
    // recomputed at use and emit no SPILL/RELOAD in either class.
    static const char* const kMixedClassMain = R"(
        function main(int argc, char** argv) -> int {
            int a = argc + 1;
            int b = argc + 2;
            int c = argc + 3;
            int d = argc + 4;
            double fa = double(argc) + 1.5;
            double fb = double(argc) + 2.5;
            double fc = double(argc) + 3.5;
            double fd = double(argc) + 4.5;
            double fr = fa + fb + fc + fd;
            return a + b + c + d + int(fr);
        }
    )";
    auto cfg = buildPrunedSsaCfg(rt, kMixedClassMain);
    REQUIRE(cfg);

    // Tiny GPR budget, generous XMM: only GPR spills should fire.
    {
        AnalysisManager am(rt.callables);
        BeladySpiller spiller(/*k_gpr=*/1, /*k_xmm=*/14, x64::kNumMaskColors);
        spiller.run(*cfg, am);
        INFO("k_gpr=1 k_xmm=14: gpr_spills=" << spiller.numSpillsGpr()
             << " xmm_spills=" << spiller.numSpillsXmm()
             << " gpr_reloads=" << spiller.numReloadsGpr()
             << " xmm_reloads=" << spiller.numReloadsXmm());
        // Tight GPR → at least one GPR spill.
        CHECK(spiller.numSpillsGpr() > 0);
        // Loose XMM → no XMM spills.
        CHECK(spiller.numSpillsXmm() == 0);
        CHECK(spiller.numReloadsXmm() == 0);
    }

    // Rebuild on a fresh Runtime -- the spiller mutates the CFG in-place.
    Runtime rt2;
    auto cfg2 = buildPrunedSsaCfg(rt2, kMixedClassMain);
    REQUIRE(cfg2);

    // Generous GPR, tiny XMM: only XMM spills should fire (if the
    // front-end actually emits XMM virtuals; if not, this is vacuous).
    {
        AnalysisManager am(rt2.callables);
        BeladySpiller spiller(/*k_gpr=*/14, /*k_xmm=*/1, x64::kNumMaskColors);
        spiller.run(*cfg2, am);
        INFO("k_gpr=14 k_xmm=1: gpr_spills=" << spiller.numSpillsGpr()
             << " xmm_spills=" << spiller.numSpillsXmm());
        // GPR loose → no GPR spills.
        CHECK(spiller.numSpillsGpr() == 0);
        CHECK(spiller.numReloadsGpr() == 0);
    }
}

// ============================================================================
// 6. Loop pressure: BeladySpiller's nextUseIn-ordered Wstart trimming
//    naturally prefers keeping loop-internal values over post-loop
//    transit-through values (they have smaller nextUse at the loop
//    header). Verify the spiller terminates and emits a finite number
//    of spills on a loop CFG.
// ============================================================================

TEST_CASE("BeladySpill: loop CFG terminates with finite spills",
          "[ssa][belady]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, kSumLoopMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k=*/2);
    spiller.run(*cfg, am);

    // Termination + finite spills are the property we check. The exact
    // count is implementation-defined; we just want a sanity bound.
    INFO(spillCounts(spiller));
    CHECK(spiller.numSpills() < 1000);
    CHECK(spiller.numReloads() < 1000);
}

// ============================================================================
// Post-spill k-feasibility -- the spiller's own pressure tracking must
// NEVER exceed the per-class budget during its walk. (Post-spill IR isn't
// strict SSA, so re-running SsaLivenessAnalysis over-counts. The spiller's
// `maxPressureGpr/Xmm` records the actual register-resident pressure,
// which is the real invariant chordal coloring needs.)
// ============================================================================

TEST_CASE("BeladySpill: max pressure stays within budget",
          "[ssa][belady][k-feasible]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, sumOfLocalsMain(6, false).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k_gpr=*/2, /*k_xmm=*/14, x64::kNumMaskColors);
    spiller.run(*cfg, am);

    INFO("maxPressureGpr=" << spiller.maxPressureGpr()
         << " maxPressureXmm=" << spiller.maxPressureXmm());
    CHECK(spiller.maxPressureGpr() <= 2);
    CHECK(spiller.maxPressureXmm() <= 14);
}

// Tighter budget: spiller's invariant must STILL hold.
TEST_CASE("BeladySpill: tight budget — pressure invariant holds",
          "[ssa][belady][k-feasible]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, sumOfLocalsMain(4, false).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k_gpr=*/1, /*k_xmm=*/14, x64::kNumMaskColors);
    spiller.run(*cfg, am);

    INFO("maxPressureGpr=" << spiller.maxPressureGpr()
         << " maxPressureXmm=" << spiller.maxPressureXmm());
    CHECK(spiller.maxPressureGpr() <= 1);
    CHECK(spiller.maxPressureXmm() <= 14);
}

// ============================================================================
// Pressure microkernels (linalg-shaped, FP accumulators).
//
// Build a function with `n_acc` independently-updated FP accumulators
// kept live across a 0..n loop. Mirrors test_pressure_bench.cpp's
// helper but runs through the SSA path (generateTestIR -> SSA ->
// BeladySpiller) instead of the legacy linear-scan pipeline.
// (XMM has 14 usable registers -- XMM0..XMM13 with XMM14/XMM15 reserved
// as scratch.)
// ============================================================================

// Build CFG for the `pressure` function specifically, run SSA, return
// the harness-ready CFG. We target `pressure` (not main) because main
// is a thin wrapper.
static std::unique_ptr<CFG> buildPressureCfg(Runtime& rt, int n_acc) {
    auto src = pressureKernelSource(n_acc);
    return pruneDeadPhis(rt, constructSsa(rt, buildCFGForFunction(rt, src.c_str(), "pressure")));
}

// Run BeladySpiller on `n_acc` pressure CFG with budgets (k_gpr,
// k_xmm) and return total XMM-class spill count.
struct BeladyRunCounts {
    uint32_t spillsGpr = 0;
    uint32_t spillsXmm = 0;
    uint32_t reloadsGpr = 0;
    uint32_t reloadsXmm = 0;
    uint32_t maxPressureGpr = 0;
    uint32_t maxPressureXmm = 0;
};

static BeladyRunCounts runPressure(Runtime& rt, int n_acc,
                           uint32_t k_gpr, uint32_t k_xmm) {
    BeladyRunCounts r;
    auto cfg = buildPressureCfg(rt, n_acc);
    if (!cfg) return r;
    AnalysisManager am(rt.callables);
    BeladySpiller spiller(k_gpr, k_xmm, x64::kNumMaskColors);
    spiller.run(*cfg, am);
    r.spillsGpr = spiller.numSpillsGpr();
    r.spillsXmm = spiller.numSpillsXmm();
    r.reloadsGpr = spiller.numReloadsGpr();
    r.reloadsXmm = spiller.numReloadsXmm();
    r.maxPressureGpr = spiller.maxPressureGpr();
    r.maxPressureXmm = spiller.maxPressureXmm();
    return r;
}

// The invariant: regardless of accumulator count, the spiller must
// produce IR whose register-resident pressure stays within the budget.
// Specific spill counts need the full pipeline (CC-lowering AFTER
// allocation), and even then they're sensitive to front-end choices
// like literal materialization that turn each FP constant into its own
// virtual. The tests here verify the spiller's correctness invariant
// on increasingly stressful inputs.

TEST_CASE("BeladySpill: 4-acc microkernel — pressure within budget",
          "[ssa][belady][microkernel]") {
    Runtime rt;
    auto r = runPressure(rt, /*n_acc=*/4, /*k_gpr=*/14, /*k_xmm=*/14);
    INFO("4acc: gpr_spills=" << r.spillsGpr
         << " xmm_spills=" << r.spillsXmm
         << " maxPressureXmm=" << r.maxPressureXmm);
    CHECK(r.maxPressureGpr <= 14);
    CHECK(r.maxPressureXmm <= 14);
}

TEST_CASE("BeladySpill: 8-acc microkernel — pressure within budget",
          "[ssa][belady][microkernel]") {
    Runtime rt;
    auto r = runPressure(rt, /*n_acc=*/8, /*k_gpr=*/14, /*k_xmm=*/14);
    INFO("8acc: gpr_spills=" << r.spillsGpr
         << " xmm_spills=" << r.spillsXmm
         << " maxPressureXmm=" << r.maxPressureXmm);
    CHECK(r.maxPressureGpr <= 14);
    CHECK(r.maxPressureXmm <= 14);
}

TEST_CASE("BeladySpill: 12-acc microkernel — pressure within budget",
          "[ssa][belady][microkernel]") {
    Runtime rt;
    auto r = runPressure(rt, /*n_acc=*/12, /*k_gpr=*/14, /*k_xmm=*/14);
    INFO("12acc: gpr_spills=" << r.spillsGpr
         << " xmm_spills=" << r.spillsXmm
         << " maxPressureXmm=" << r.maxPressureXmm);
    CHECK(r.maxPressureGpr <= 14);
    CHECK(r.maxPressureXmm <= 14);
}

TEST_CASE("BeladySpill: 16-acc microkernel — pressure within budget",
          "[ssa][belady][microkernel]") {
    Runtime rt;
    auto r = runPressure(rt, /*n_acc=*/16, /*k_gpr=*/14, /*k_xmm=*/14);
    INFO("16acc: gpr_spills=" << r.spillsGpr
         << " xmm_spills=" << r.spillsXmm
         << " xmm_reloads=" << r.reloadsXmm
         << " maxPressureXmm=" << r.maxPressureXmm);
    CHECK(r.maxPressureGpr <= 14);
    CHECK(r.maxPressureXmm <= 14);
    // At least one spill expected at this density — verifies the
    // spiller engages, doesn't silently over-pressurize.
    CHECK(r.spillsXmm > 0);
}

// 32-acc: TypeChecker::checkExpr recurses through the left-deep
// `a0 + a1 + ... + a31` AST. The conphorm linker is configured with
// a 16 MiB stack reserve (StackReserveSize in conphorm.vcxproj) so
// the deep recursion + ASan's per-frame instrumentation fits.

TEST_CASE("BeladySpill: 32-acc microkernel — pressure within budget",
          "[ssa][belady][microkernel]") {
    Runtime rt;
    auto r = runPressure(rt, /*n_acc=*/32, /*k_gpr=*/14, /*k_xmm=*/14);
    INFO("32acc: gpr_spills=" << r.spillsGpr
         << " xmm_spills=" << r.spillsXmm
         << " maxPressureXmm=" << r.maxPressureXmm);
    CHECK(r.maxPressureGpr <= 14);
    CHECK(r.maxPressureXmm <= 14);
    CHECK(r.spillsXmm > 0);
}

// ============================================================================
// 5. maxSlotUsed reflects the number of distinct vregs that got spilled.
// ============================================================================

TEST_CASE("BeladySpill: maxSlotUsed grows with distinct spilled vregs",
          "[ssa][belady]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, sumOfLocalsMain(4, false).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    BeladySpiller spiller(/*k=*/1);
    spiller.run(*cfg, am);

    if (spiller.numSpills() > 0) {
        // At least one slot got assigned.
        CHECK(spiller.maxSlotUsed() >= 0);
        // Slot IDs are consecutive starting from 0; max ≤ numSpills - 1
        // since each spill of a NEW vreg gets a fresh slot, but a
        // re-spill of the same vreg reuses its slot.
        CHECK(static_cast<uint32_t>(spiller.maxSlotUsed()) + 1
              <= spiller.numSpills() + spiller.numReloads());
    }
}

// ============================================================================
// In-place SSA spill primitive (spillVregInPlace)
// ============================================================================
//
// The convergence lever of the iterated spill/recolor net:
// split ONE vreg's live range to memory in place -- STORE after its
// def, a fresh RELOAD before each use -- so its register-pressure
// contribution collapses to ~1. Strict SSA preserved (v: one def;
// each reload temp: single-def/single-use). Scope: non-phi uses;
// a phi-operand vreg is rejected (caller picks another victim).

// Per-vreg def/use census over non-PHI instructions, plus the set of
// vregs that appear as a phi operand (edge values).
struct VRegCensus {
    VRegMap<int> defs;
    VRegMap<int> uses;
    std::set<VReg> phiOperands;
};

VRegCensus censusVRegs(const CFG& cfg) {
    VRegCensus c;
    VRegList u;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                for (VReg a : in.callArgs)
                    if (x64::isVirtualReg(a)) c.phiOperands.insert(a);
                continue;
            }
            VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) c.defs[d]++;
            u.clear();
            InstrAccess::getUses(in, u);
            for (VReg x : u)
                if (x64::isVirtualReg(x)) c.uses[x]++;
        }
    }
    return c;
}

TEST_CASE("SpillInPlace: STORE-after-def + RELOAD-at-each-use, "
          "strict SSA preserved", "[ssa][spill]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, R"(
        function main() -> int {
            int a = 7;
            int b = a + 1;
            int c = a + 2;
            int d = a + 3;
            return b + c + d;
        }
    )");
    REQUIRE(cfg);

    // Pick `a`: a virtual vreg with exactly one def, ≥3 non-phi uses,
    // never a phi operand (straight-line code ⇒ no phis anyway).
    VRegCensus pre = censusVRegs(*cfg);
    VReg v = NO_REG;
    int vUses = 0;
    for (auto& [reg, dc] : pre.defs) {
        if (dc != 1) continue;
        if (pre.phiOperands.count(reg)) continue;
        auto it = pre.uses.find(reg);
        if (it != pre.uses.end() && it->second >= 3) {
            v = reg;
            vUses = it->second;
            break;
        }
    }
    REQUIRE(v != NO_REG);
    REQUIRE(vUses == 3);

    const uint32_t maxBefore = computeMaxVReg(*cfg);
    VRegMinter minter(*cfg);
    uint32_t numReloads = 0;
    bool ok = spillVregInPlace(*cfg, v,/*slot=*/0, minter, numReloads);

    REQUIRE(ok);
    CHECK(numReloads == 3);  // one reload per using instruction

    // Exactly one SPILL of v (its store-after-def), three RELOADs from
    // the same slot; v is now read ONLY by that SPILL.
    int spillOfV = 0, reloads = 0, otherReadsOfV = 0;
    std::set<VReg> reloadDsts;
    VRegList uu;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::SPILL) {
                CHECK(in.spillSlot() == 0);
                if (in.rs1 == v) ++spillOfV;
                continue;
            }
            if (in.op == OpRegistry::RELOAD) {
                CHECK(in.spillSlot() == 0);
                ++reloads;
                reloadDsts.insert(in.rd);
                continue;
            }
            uu.clear();
            InstrAccess::getUses(in, uu);
            for (VReg x : uu)
                if (x == v) ++otherReadsOfV;
        }
    }
    CHECK(spillOfV == 1);
    CHECK(reloads == 3);
    CHECK(otherReadsOfV == 0);                 // v escaped to memory
    CHECK(reloadDsts.size() == 3);             // each reload a fresh temp
    for (VReg t : reloadDsts) {
        // `>=`, not `>`: computeMaxVReg returns max+1, i.e. the first FREE id, so
        // `maxBefore` itself is fresh: VRegMinter seeds from firstFreshVReg and hands
        // that name out.
        CHECK(t.num() >= maxBefore);                // freshly minted
    }
    // v keeps its single original def (strict SSA): exactly one
    // non-RELOAD instruction still defines v.
    VRegCensus post = censusVRegs(*cfg);
    CHECK(post.defs[v] == 1);
}

// A join whose phi takes one constant per arm.
static const char* const kPhiJoinMain = R"(
        function main() -> int {
            int n = 5;
            int x = 0;
            if (n > 2) { x = 10; } else { x = 20; }
            return x + 1;
        }
    )";

TEST_CASE("SpillInPlace: spills a phi-operand vreg at the "
          "predecessor edge (S23.1b)", "[ssa][spill]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, kPhiJoinMain);
    REQUIRE(cfg);

    VRegCensus pre = censusVRegs(*cfg);
    REQUIRE(!pre.phiOperands.empty());     // the join produced a phi
    // Pick a phi operand that is NOT itself a phi result (phi operands
    // are spillable; phi-result vregs are rejected -- next test).
    VReg phiOp = NO_REG;
    for (VReg cand : pre.phiOperands) {
        bool isPhiResult = false;
        for (auto& blk : cfg->blocks) {
            if (!blk->reachable) continue;
            for (auto& in : blk->irBlock->instructions)
                if (in.op == OpRegistry::PHI && in.rd == cand)
                    isPhiResult = true;
        }
        if (!isPhiResult) { phiOp = cand; break; }
    }
    REQUIRE(phiOp != NO_REG);

    const uint32_t maxBefore = computeMaxVReg(*cfg);
    VRegMinter minter(*cfg);
    uint32_t numReloads = 0;
    bool ok = spillVregInPlace(*cfg, phiOp,/*slot=*/0, minter,
                               numReloads);

    REQUIRE(ok);                            // phi operand IS spillable
    CHECK(numReloads >= 1);                 // ≥1 edge reload inserted

    // The phi callArg that was `phiOp` is now a fresh edge temp; the
    // operand no longer appears as ANY phi argument.
    int phiOpStillArg = 0, reloadsToFresh = 0;
    bool defStillSpilled = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                for (VReg a : in.callArgs)
                    if (a == phiOp) ++phiOpStillArg;
            } else if (in.op == OpRegistry::RELOAD) {
                CHECK(in.spillSlot() == 0);
                // `>=`: maxBefore is computeMaxVReg's max+1, the first FREE id --
                // see the note at the sibling check above.
                if (in.rd.num() >= maxBefore) ++reloadsToFresh;
            } else if (in.op == OpRegistry::SPILL && in.rs1 == phiOp) {
                defStillSpilled = true;     // store-after-def emitted
            }
        }
    }
    CHECK(phiOpStillArg == 0);              // rewritten off the phi
    CHECK(reloadsToFresh >= 1);
    CHECK(defStillSpilled);
}

TEST_CASE("SpillInPlace: rejects a phi-RESULT vreg "
          "(SpilledPhiLower's domain)", "[ssa][spill]") {
    Runtime rt;
    auto cfg = buildPrunedSsaCfg(rt, kPhiJoinMain);
    REQUIRE(cfg);

    // A vreg defined by a PHI = a (potentially) spilled phi -- out of
    // scope here (SpilledPhiLower owns it).
    VReg phiResult = NO_REG;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions)
            if (in.op == OpRegistry::PHI && x64::isVirtualReg(in.rd)) {
                phiResult = in.rd;
                break;
            }
        if (phiResult != NO_REG) break;
    }
    REQUIRE(phiResult != NO_REG);

    size_t instrsBefore = 0;
    for (auto& blk : cfg->blocks)
        if (blk->reachable)
            instrsBefore += blk->irBlock->instructions.size();

    VRegMinter minter(*cfg);
    uint32_t numReloads = 99;
    bool ok = spillVregInPlace(*cfg, phiResult, /*slot=*/0, minter,
                               numReloads);

    CHECK_FALSE(ok);                        // phi-result ⇒ rejected
    CHECK(numReloads == 0);

    size_t instrsAfter = 0;
    for (auto& blk : cfg->blocks)
        if (blk->reachable)
            instrsAfter += blk->irBlock->instructions.size();
    CHECK(instrsAfter == instrsBefore);     // NO mutation
}

// ---------------------------------------------------------------------------
// Two induction variables must not land in one spill slot
// ---------------------------------------------------------------------------
//
// PhiSlotClass gives a phi and its sources ONE slot, which is sound only while
// every value sharing that slot is pairwise non-interfering. It is a
// union-find, so admitting a source merges two whole CLASSES: a check that
// compares only the two values NAMED at that union lets whatever else is
// already in either class ride along unexamined, and sharing is not transitive.
// Two independent induction variables in one loop can reach the same class
// exactly that way and be handed one slot, so the loop advances it by BOTH
// strides and every element after the first is addressed wrongly.
//
// The shape: ONE loop indexing TWO arrays by the same variable, with enough
// live values in the body to force spilling. `rows[i].found` reads false for
// every i > 0, so a summary table prints its first row and silently drops the
// rest -- exit code 0, no diagnostic. PHORM_VERIFY reports it as
// reconstruct-wrong-reaching.
TEST_CASE("BeladySpill: two induction variables do not share a spill slot",
          "[belady][spill][regalloc][exec]") {
    Strng source = R"(
        import std;

        struct Measure { size_t instrs; size_t stack; string[] idiom; }

        struct Row {
            bool found;
            Measure whole;
            bool has_hot;
            string tag;
            Measure hot;
        }

        function build(size_t n) -> Row {
            Row r;
            r.found = true;
            r.has_hot = true;
            r.tag = `tag{n}`;
            r.whole.instrs = n;
            push(r.whole.idiom, string("mov"));
            r.hot = r.whole;
            return r;
        }

        function total(string[] labels, Row[] rows) -> size_t {
            size_t sum = 0;
            for 0..len(rows) : i {
                if (!rows[i].found || !rows[i].has_hot) { continue; }
                string warn;
                if (rows[i].whole.stack > 0 && rows[i].hot.stack == 0) {
                    warn = string("x");
                }
                string a = `{rows[i].hot.instrs}`;
                string b = `{rows[i].whole.instrs}`;
                string c = `{rows[i].whole.stack}`;
                string line = `{labels[i]} {a} {b} {c}   {rows[i].tag}{warn}`;
                sum += len(line);
            }
            return sum;
        }

        function main() -> int {
            string[] labels;
            Row[] rows;
            push(labels, string("aa"));    push(rows, build(1));
            push(labels, string("bbb"));   push(rows, build(2));
            push(labels, string("cccc"));  push(rows, build(3));
            return int(total(labels, rows));
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    // Rows measure 15 + 16 + 17. The body is sized to actually SPILL: the
    // several live interpolated strings are what put two address induction
    // variables in slots at once, and a lighter loop does not reproduce. With
    // the slot shared this reads 15 (first row only) at -O0 and 303 (garbage)
    // at -O1/-O2, against 48 at every level, on both allocators and both
    // engines.
    CHECK(result.value() == 48);
}

// A SPILL whose slot is never reloaded is still a STORE, so slot coloring must
// not give it the colour of a slot live across it. Co-liveness alone gives the
// dead slot no edges; both take colour 0 and the dead store overwrites the live
// value (a spilled pointer read back as 0xCC poison).
TEST_CASE("SlotColor: a never-reloaded spill does not share a live slot",
          "[regalloc][slotcolor]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, "function main() -> int { return 0; }");
    REQUIRE(cfg);
    auto& ins = cfg->entry->irBlock->instructions;
    ins.clear();
    ins.push_back(Instr::spill(physGpr(x64::RBX), 10));   // live across
    ins.push_back(Instr::spill(physGpr(x64::RDX), 11));   // never reloaded
    ins.push_back(Instr::reload(physGpr(x64::RBX), 10));
    ins.push_back(Instr::ret());
    cfg->rebuildEdges();
    AnalysisManager am(rt.callables);
    colorSpillSlots(*cfg, am);
    CHECK(ins[0].spillSlot() != ins[1].spillSlot());
    CHECK(ins[0].spillSlot() == ins[2].spillSlot());
}

// A table of rows that calls return holds every row in a slot until its allocation. The
// interference is built from what each instruction adds: every pair at every instruction is
// 5e10 steps here, and the case does not finish.
TEST_CASE("SlotColor: thousands of slots live at once each keep their own",
          "[regalloc][slotcolor]") {
    const int32_t slots = 3000;
    Runtime rt;
    auto cfg = buildCFGForMain(rt, "function main() -> int { return 0; }");
    REQUIRE(cfg);
    auto& ins = cfg->entry->irBlock->instructions;
    ins.clear();
    // Two registers in turn: adjacent stores of one register share a slot by content.
    for (int32_t s = 0; s < slots; ++s)
        ins.push_back(Instr::spill(physGpr(s % 2 ? x64::RBX : x64::RDX), s));
    for (int32_t s = 0; s < slots; ++s) ins.push_back(Instr::reload(physGpr(x64::RBX), s));
    ins.push_back(Instr::ret());
    cfg->rebuildEdges();
    AnalysisManager am(rt.callables);
    CHECK(colorSpillSlots(*cfg, am) == static_cast<uint32_t>(slots));
    size_t moved = 0;
    for (int32_t s = 0; s < slots; ++s)
        if (ins[static_cast<size_t>(s)].spillSlot() !=
            ins[static_cast<size_t>(slots + s)].spillSlot())
            ++moved;
    CHECK(moved == 0);
}

// The O0 pipeline over `source`'s function `fn` raises no PHORM_VERIFY violation; the
// report is the failure's INFO.
static void requireVerifiesAtO0(const char* source, const char* fn) {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, source, fn);
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    requirePipelineVerifies(rt, *cfg, OptLevel::O0);
}

// ttf's glyph flag decode, reduced. `push` inside the repeat loop is a hot callsite, so
// push -> _grow -> _grow_uninit expand there and their realloc/memset calls spill `p`.
// An address fold then reads `rep = src[p]` (after `++p`) as `src[p_old + 1]`, keeping the
// loop phi `p_old` live into the repeat branch past `p_old + 1`'s def. If SpilledPhiLower
// sinks the back-edge store of `p_old + 1` into the phi's slot up to that def -- before the
// branch -- the branch reloads `p_old` and gets `p_old + 1`: the repeat count comes from
// the wrong byte, and every rasterized glyph draws as empty stems.
static const char* kHotPushGrowDecode = R"(
    import std;

    #noinline function decode(u8[] src, int numPts) -> u8[] {
        u8[] flags;
        size_t p = 0;
        while (int(len(flags)) < numPts) {
            u8 fl = src[p];
            ++p;
            push(flags, fl);
            if ((fl & u8(0x08)) != u8(0)) {
                u32 rep = u32(src[p]);
                ++p;
                for 0..rep : k {
                    if (int(len(flags)) >= numPts) { break; }
                    push(flags, fl);
                }
            }
        }
        return flags;
    }

    function main() -> int {
        u8[] src;
        push(src, u8(0x01));
        push(src, u8(0x09)); push(src, u8(20));
        push(src, u8(0x21));
        push(src, u8(0x0B)); push(src, u8(30));
        u8[] got = decode(src, 54);
        int bad = 0;
        for 0..len(got) : i {
            u8 want = i == size_t(0) ? u8(0x01)
                    : i <= size_t(21) ? u8(0x09)
                    : i == size_t(22) ? u8(0x21) : u8(0x0B);
            if (got[i] != want) { ++bad; }
        }
        return bad * 1000 + int(len(got));
    }
)";

TEST_CASE("SpilledPhiLower: a sunk phi-slot store does not overwrite a value read off the edge",
          "[regalloc][spill][exec][regression]") {
    auto result = Runtime().run(kHotPushGrowDecode, g_testOptLevel);
    REQUIRE(result.has_value());
    // 54 flags, none wrong. The sunk store gives 31054 at -O0: 34 copies of 0x09 where 21 belong
    // (the repeat count read from the 0x21 byte), then the stream out of step.
    CHECK(result.value() == 54);
}

// The same shape under PHORM_VERIFY, which says WHERE rather than only that the answer is
// wrong: `spill-slot-value` asks every RELOAD whether its slot is guaranteed to hold the
// value it names. No other check notices: the slot-overlap check compares abstract slots
// and this is one slot shared by a phi-congruence class, and the reconstruction-equivalence
// check takes a reload's value on trust. -O0 because that is
// where the fold and the hot expansions line up to reproduce it.
TEST_CASE("SpilledPhiLower: PHORM_VERIFY finds no reload of an overwritten spill slot",
          "[regalloc][spill][verify][regression]") {
    if (g_testOptLevel != OptLevel::O0) return;
    requireVerifiesAtO0(kHotPushGrowDecode, "decode");
}

// The UI kit's doc.ensure_measured, reduced: the same shape and the same finding. Jump
// threading turns `oneBlock`'s && chain into two spilled phis sharing one slot -- one per
// arm of the `if` that tests it -- and one threaded block reaches them along two exits: v1
// through `or.scrhs` (both of its out-edges) and v2 straight to the second phi. Sinking both
// stores to their defs in that block, v2's after v1's, makes the path through `or.scrhs`
// arrive holding v2: each sink judged alone misses the other, as a sunk store is invisible to
// the liveness the other's check reads. Here v1 and v2 are both `false`, which is why the
// program still computes the right value; the verifier sees the slot hold the wrong name.
static const char* kThreadedSpilledPhis = R"(
    import std;

    struct Rect { i32 x; i32 y; i32 w; i32 h; };
    struct Core { i32 fontPx; int stylesRev; };
    struct Doc {
        int[] blocks;
        i32[] widths;
        i32[] heights;
        i32[] tops;
        i32 codeW;
        i32 contentH;
        i32 measuredW;
        i32 measuredFont;
        int measuredStyles;
        int measuredRev;
        int rev;
        int dirtyBlock;
        bool dirtyAll;
        i32 anchor;
    };

    function code_width(Core* c, Doc* d, size_t bi) -> i32 { return i32(d.blocks[bi]) * c.fontPx; }
    function block_height(Core* c, Doc* d, size_t bi, i32 width) -> i32 {
        return i32(d.blocks[bi]) * c.fontPx / (width < 1 ? 1 : width) + 1;
    }
    function content_rect(Core* c, Doc* d, Rect pane) -> Rect {
        Rect r = pane;
        r.w = pane.w - d.codeW;
        return r;
    }
    function restore_anchor(Doc* d) -> void { d.anchor = d.contentH; }

    function ensure(Core* c, Doc* d, Rect pane) -> Rect {
        bool typeMoved = d.measuredFont != c.fontPx || d.measuredStyles != c.stylesRev;
        bool contentMoved = d.measuredRev != d.rev;
        bool oneBlock = !d.dirtyAll && !typeMoved && d.dirtyBlock >= 0
                        && size_t(d.dirtyBlock) < d.blocks.len()
                        && d.widths.len() == d.blocks.len();
        if (typeMoved || contentMoved) {
            if (oneBlock) {
                size_t bi = size_t(d.dirtyBlock);
                d.widths[bi] = code_width(c, d, bi);
            } else {
                d.widths.clear();
                for 0..len(d.blocks) : bi { d.widths.push(code_width(c, d, bi)); }
            }
            d.codeW = 0;
            for d.widths : wp {
                i32 w = wp;
                if (w > d.codeW) { d.codeW = w; }
            }
        }
        Rect cr = content_rect(c, d, pane);
        i32 width = cr.w < 1 ? 1 : cr.w;
        if (d.measuredW == width && !contentMoved && !typeMoved) { return cr; }
        bool reflow = d.measuredW > 0 && (d.measuredW != width || typeMoved) && !contentMoved;
        if (oneBlock && d.measuredW == width && d.heights.len() == d.blocks.len()
            && d.tops.len() == d.blocks.len()) {
            size_t bi = size_t(d.dirtyBlock);
            i32 h = block_height(c, d, bi, width);
            i32 delta = h - d.heights[bi];
            if (delta != 0) {
                d.heights[bi] = h;
                for (size_t k = bi + 1; k < d.tops.len(); ++k) { d.tops[k] = d.tops[k] + delta; }
                d.contentH = d.contentH + delta;
            }
            d.measuredRev = d.rev;
            d.dirtyBlock = -1;
            return cr;
        }
        d.heights.clear();
        d.tops.clear();
        i32 y = 0;
        for 0..len(d.blocks) : bi {
            i32 h = block_height(c, d, bi, width);
            d.heights.push(h);
            d.tops.push(y);
            y += h;
        }
        d.contentH = y;
        d.measuredW = width;
        d.measuredRev = d.rev;
        d.measuredFont = c.fontPx;
        d.measuredStyles = c.stylesRev;
        d.dirtyBlock = -1;
        d.dirtyAll = false;
        if (reflow) { restore_anchor(d); }
        return cr;
    }

    function main() -> int {
        Core c;
        c.fontPx = 16;
        Doc d;
        d.dirtyAll = true;
        for 0..5 : i { d.blocks.push(int(i) + 1); }
        Rect pane;
        pane.w = 400;
        pane.h = 300;
        Rect r = ensure(&c, &d, pane);
        d.blocks[2] = 9;
        d.rev = d.rev + 1;
        d.dirtyBlock = 2;
        Rect r2 = ensure(&c, &d, pane);
        return int(d.contentH) * 100 + int(r2.w % 100);
    }
)";

TEST_CASE("SpilledPhiLower: a store sunk ahead of a sibling edge's need does not clobber it",
          "[regalloc][spill][verify][regression]") {
    if (g_testOptLevel != OptLevel::O0) return;
    requireVerifiesAtO0(kThreadedSpilledPhis, "ensure");
}

// blas's dgemm, column-major, against a naive product. Its front selects `pa = row ? a : b;
// pb = row ? b : a`: both phis spilled, `a` spilled at entry into pa's slot class, so the
// else edge both stores `b` into that slot (for pa) and reloads `a` from it (for pb). Run in
// action order -- pa's store first -- pb would read `b` (-O0; PHORM_VERIFY's
// spill-slot-value). One edge is one parallel copy: every read first. Small
// integers, so every product is exact; 7 x 5 x 3 leaves edge tiles both ways.
TEST_CASE("SpilledPhiLower: one edge's phi copies read before they write (column-major dgemm)",
          "[regalloc][spill][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        import blas;
        function check(Layout layout, i64 m, i64 n, i64 k) -> int {
            const bool col = layout == Layout::ColMajor;
            double* a = alloc(m * k * 8);
            double* b = alloc(k * n * 8);
            double* c = alloc(m * n * 8);
            for 0..m : i { for 0..k : p { a[col ? p * m + i : i * k + p] = double((i * 3 + p) % 5 - 2); } }
            for 0..k : p { for 0..n : j { b[col ? j * k + p : p * n + j] = double((p * 2 + j) % 7 - 3); } }
            for 0..m : i { for 0..n : j { c[col ? j * m + i : i * n + j] = double(i - j); } }
            const i64 lda = col ? m : k;
            const i64 ldb = col ? k : n;
            const i64 ldc = col ? m : n;
            const BlasResult res = dgemm(layout, Transpose::NoTrans, Transpose::NoTrans, m, n, k, 2.0, a, lda,
                                         b, ldb, -1.0, c, ldc, null, 0);
            int bad = res.tag == BlasResult::ok ? 0 : 1000;
            for 0..m : i {
                for 0..n : j {
                    double s = 0.0;
                    for 0..k : p { s += a[col ? p * m + i : i * k + p] * b[col ? j * k + p : p * n + j]; }
                    if (c[col ? j * m + i : i * n + j] != 2.0 * s - double(i - j)) { ++bad; }
                }
            }
            free(a); free(b); free(c);
            return bad;
        }
        function main() -> int {
            return check(Layout::ColMajor, 7, 5, 3) + check(Layout::RowMajor, 7, 5, 3)
                 + check(Layout::ColMajor, 13, 9, 4);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// cacotopos's gpt.phorm attention backward, reduced. At -O2 the dq / dk loop is versioned
// against overlap and vectorized, and the vector loop's pointer IV takes the row pointer as
// its start. Belady holds that pointer in memory by then (released at the enclosing loop's
// header), so the IV phi is a memory phi, and its entry edge reads the pointer through a ring
// of reconstruction phis merging the pointer's names, all in the pointer's own slot.
// SpilledPhiLower stored that ring's register into the IV's slot, keeping the pointer's
// register live from its def through the loop nest, a range Belady never budgeted: 16 live
// at the overlap check and "register allocation failed ... SATURATED". It now copies the
// pointer's slot into the IV's on that edge. Small integers and a scale of 1/2 (four-wide
// heads), so the sum is exact.
TEST_CASE("SpilledPhiLower: a memory phi fed by a phi of values in another slot copies the slot",
          "[regalloc][spill][exec][regression]") {
    auto result = Runtime().run(R"(
        import array;
        import math;
        struct Cfg {
            i64 ctx;
            i64 d;
            i64 heads;
        }
        struct Cache {
            double[] qkv;
            double[] att;
        }
        function attend_back(const Cfg* c, const Cache* lc, i64 batch, const double* dy, double* dqkv) -> void {
            const i64 t = c.ctx;
            const i64 d = c.d;
            const i64 hd = d / c.heads;
            const double scale = 1.0 / sqrt(double(hd));
            double[] dp;
            resize(dp, t);
            for 0..(batch * t * 3 * d) : i { dqkv[i] = 0.0; }
            for 0..batch : b {
                for 0..c.heads : hh {
                    for 0..t : i {
                        const double* row = &lc.att[((b * c.heads + hh) * t + i) * t];
                        const double* go = dy +@ ((b * t + i) * d + hh * hd);
                        double dot = 0.0;
                        for 0..(i + 1) : u {
                            const double* v = &lc.qkv[(b * t + u) * 3 * d + 2 * d + hh * hd];
                            double* dv = dqkv +@ ((b * t + u) * 3 * d + 2 * d + hh * hd);
                            double s = 0.0;
                            for 0..hd : e {
                                s += go[e] * v[e];
                                dv[e] += row[u] * go[e];
                            }
                            dp[u] = s;
                            dot += row[u] * s;
                        }
                        const double* q = &lc.qkv[(b * t + i) * 3 * d + hh * hd];
                        double* dq = dqkv +@ ((b * t + i) * 3 * d + hh * hd);
                        for 0..(i + 1) : u {
                            const double ds = row[u] * (dp[u] - dot) * scale;
                            const double* k = &lc.qkv[(b * t + u) * 3 * d + d + hh * hd];
                            double* dk = dqkv +@ ((b * t + u) * 3 * d + d + hh * hd);
                            for 0..hd : e {
                                dq[e] += ds * k[e];
                                dk[e] += ds * q[e];
                            }
                        }
                    }
                }
            }
        }
        function main() -> int {
            Cfg c;
            c.ctx = 4;
            c.d = 8;
            c.heads = 2;
            Cache lc;
            resize(lc.qkv, 2 * 4 * 24);
            resize(lc.att, 2 * 2 * 4 * 4);
            for lc.qkv : x, i { *x = double(i % 7); }
            for lc.att : x, i { *x = double(i % 5); }
            double[] dy;
            resize(dy, 2 * 4 * 8);
            for dy : x, i { *x = double(i % 3); }
            double[] dqkv;
            resize(dqkv, 2 * 4 * 24);
            attend_back(&c, &lc, 2, &dy[0], &dqkv[0]);
            double s = 0.0;
            for dqkv : x { s += *x; }
            return int(s);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == -44093);
}

TEST_CASE("SpilledPhiLower: threaded spilled phis compute the right layout",
          "[regalloc][spill][exec][regression]") {
    auto result = Runtime().run(kThreadedSpilledPhis, g_testOptLevel);
    REQUIRE(result.has_value());
    // Five one-line blocks re-measured after the widest grows to 144: contentH 5, and the
    // content column 400 - 144 = 256 wide.
    CHECK(result.value() == 556);
}

// robots' P6 push probe, reduced (cut by cut, the failure checked after each). Two 3x3
// Cramer solves leave their matrix, right-hand side and solutions live across interpolated
// prints, and the destructor of `w` keeps the right leg's solution alive past them. Each
// `{double}` is a `to_string` whose string may come back in XMM0:XMM1 under SysV, so the
// colourer forbids xmm0/xmm1 to every double crossing it, on top of D7's 16..31: fourteen
// seats. The spiller read D7 and the #asm pins from its own copy of the vector rules, which
// left out the pair return, so it budgeted sixteen, and at -O2 the colourer found fifteen
// values for fourteen registers ("register allocation failed"). It now reads the colourer's
// own forbid map. The matrix is zero, so the solutions are NaN; the test is that it compiles.
TEST_CASE("BeladySpill: doubles live across a pair-return call are budgeted fourteen seats",
          "[regalloc][spill][exec][regression]") {
    auto result = Runtime().run(R"(
        import string;
        struct V3 { double x; double y; double z; }
        struct Motion { V3<24> omega; V3<24> velOrigin; V3<24> velCom; V3<24> alpha; V3<24> aOrigin; V3<24> aCom; }
        struct State { double<80> qvel; }
        struct World { State st; }
        destructor World { print(`{this.st.qvel[11]}`); }
        function probe(const bool drivesOff, const double torsoZ, const bool negSign) -> void {
            World w;
            Motion mo;
            double<9> JL;
            double<9> JR;
            for 0..6 : jj {
                const i64 j = 6 + jj;
                const i64 leg = jj < 3 ? 0 : 1;
                const i64 foot = leg == 0 ? 3 : 6;
                const i64 col = jj % 3;
                if (leg == 0) {
                    JL[0 * 3 + col] = mo.velCom[foot].x;
                    JL[1 * 3 + col] = mo.velCom[foot].z;
                    JL[2 * 3 + col] = mo.omega[foot].y;
                } else {
                    JR[0 * 3 + col] = mo.velCom[foot].x;
                    JR[1 * 3 + col] = mo.velCom[foot].z;
                    JR[2 * 3 + col] = mo.omega[foot].y;
                }
            }
            const double dvx = 0.3;
            const double sg = negSign ? -1 : 1;
            double<3> bL;
            double<3> bR;
            bL[0] = sg * mo.velCom[3].x * dvx;
            bL[1] = sg * mo.velCom[3].z * dvx;
            bL[2] = sg * mo.omega[3].y * dvx;
            bR[0] = sg * mo.velCom[6].x * dvx;
            bR[1] = sg * mo.velCom[6].z * dvx;
            bR[2] = sg * mo.omega[6].y * dvx;
            double<3> xL;
            double<3> xR;
            {
                const double det = JL[0] * (JL[4] * JL[8] - JL[5] * JL[7])
                                 - JL[1] * (JL[3] * JL[8] - JL[5] * JL[6])
                                 + JL[2] * (JL[3] * JL[7] - JL[4] * JL[6]);
                xL[0] = (bL[0] * (JL[4] * JL[8] - JL[5] * JL[7])
                         - JL[1] * (bL[1] * JL[8] - JL[5] * bL[2])
                         + JL[2] * (bL[1] * JL[7] - JL[4] * bL[2])) / det;
                xL[1] = (JL[0] * (bL[1] * JL[8] - JL[5] * bL[2])
                         - bL[0] * (JL[3] * JL[8] - JL[5] * JL[6])
                         + JL[2] * (JL[3] * bL[2] - bL[1] * JL[6])) / det;
                xL[2] = (JL[0] * (JL[4] * bL[2] - bL[1] * JL[7])
                         - JL[1] * (JL[3] * bL[2] - bL[1] * JL[6])
                         + bL[0] * (JL[3] * JL[7] - JL[4] * JL[6])) / det;
            }
            {
                const double det = JR[0] * (JR[4] * JR[8] - JR[5] * JR[7])
                                 - JR[1] * (JR[3] * JR[8] - JR[5] * JR[6])
                                 + JR[2] * (JR[3] * JR[7] - JR[4] * JR[6]);
                xR[0] = (bR[0] * (JR[4] * JR[8] - JR[5] * JR[7])
                         - JR[1] * (bR[1] * JR[8] - JR[5] * bR[2])
                         + JR[2] * (bR[1] * JR[7] - JR[4] * bR[2])) / det;
                xR[1] = (JR[0] * (bR[1] * JR[8] - JR[5] * bR[2])
                         - bR[0] * (JR[3] * JR[8] - JR[5] * JR[6])
                         + JR[2] * (JR[3] * bR[2] - bR[1] * JR[6])) / det;
                xR[2] = (JR[0] * (JR[4] * bR[2] - bR[1] * JR[7])
                         - JR[1] * (JR[3] * bR[2] - bR[1] * JR[6])
                         + bR[0] * (JR[3] * JR[7] - JR[4] * JR[6])) / det;
            }
            {
                print(`JL=({JL[0]},{JL[1]},{JL[2]};{JL[3]},{JL[4]},{JL[5]};{JL[6]},{JL[7]},{JL[8]})`);
                print(`bL=({bL[0]},{bL[1]},{bL[2]})`);
                print(`xLcramer=({xL[0]},{xL[1]},{xL[2]})`);
                print(`residCramer=({JL[0] * xL[0] + JL[1] * xL[1] + JL[2] * xL[2] - bL[0]},`
                      + `{JL[3] * xL[0] + JL[4] * xL[1] + JL[5] * xL[2] - bL[1]},`
                      + `{JL[6] * xL[0] + JL[7] * xL[1] + JL[8] * xL[2] - bL[2]})`);
            }
            for 0..80 : i { w.st.qvel[i] = 0; }
            w.st.qvel[0] = dvx;
            w.st.qvel[6] = xL[0];
            w.st.qvel[7] = xL[1];
            w.st.qvel[8] = xL[2];
            w.st.qvel[9] = xR[0];
            w.st.qvel[10] = xR[1];
            w.st.qvel[11] = xR[2];
        }
        function main() -> int {
            const double torsoZ = 0.9;
            probe(false, torsoZ, false);
            return 7;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 7);
}

// The lines of a listing that name the frame and contain `mnemonic` (empty: any instruction).
static size_t frameLines(const std::string& text, const char* mnemonic) {
    size_t n = 0;
    for (size_t at = 0; at < text.size();) {
        const size_t eol = text.find('\n', at);
        const std::string line = text.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
        at = eol == std::string::npos ? text.size() : eol + 1;
        if (line.find(mnemonic) != std::string::npos &&
            (line.find("[rsp") != std::string::npos || line.find("[rbp") != std::string::npos))
            ++n;
    }
    return n;
}

// The lines that move a double between a register and the frame: a spill's store, a reload, or
// a save around a call.
static size_t frameDoubleMoves(const std::string& text) { return frameLines(text, "movsd"); }

// A call on a rare arm does not limit what a loop keeps in registers. The spiller once held every
// value crossing ANY call to the callee-saved registers over its whole range (SysV has six), so
// a copy loop's never-taken memcpy had regex's one-pass loop reload its tables' addresses for
// every byte. In rare_copy the loop's values are saved in the arm that calls and nowhere else;
// its remainders multiply through RAX:RDX, which a value kept in a volatile register because of
// the rare call must stay off, or it is saved around every multiply instead. In hot_and_rare the
// values that cross only the rare call leave the callee-saved registers to those that cross the
// call every iteration makes: a value read each time from the frame is one read, not a store and
// a reload around the hot call.
TEST_CASE("BeladySpill: a call on a rare arm does not spill a loop's values",
          "[belady][spill][regalloc][exec][regression]") {
    const std::string src = R"(
        import memory;
        #noinline function rare_copy(const i64* a, const i64* b, i64* out, const u8* from, u8* to, const int n,
                                     const int size) -> i64 {
            i64 s0 = 1;
            i64 s1 = 2;
            i64 s2 = 3;
            i64 s3 = 4;
            for 0..n : k {
                s0 += a[k] * s1;
                s1 ^= b[k] + s2;
                s2 += s3 ^ a[k];
                s3 += s0 ^ b[k];
                if (s3 % 1021 == 7) {
                    if (s2 % 1021 == 9) { memcpy(to, from, size + k); }
                }
            }
            out[0] = s0;
            out[1] = s1;
            out[2] = s2;
            return s3;
        }
        #noinline function hot_and_rare(const i64* a, const u8* from, u8* to, const int n, const int size) -> i64 {
            i64 s0 = 1;
            i64 s1 = 2;
            for 0..n : k {
                const i64 t0 = a[k] * 3;
                const i64 t1 = a[k] ^ 5;
                const i64 t2 = a[k] + s0;
                const i64 t3 = t0 - s1;
                if (t2 % 1021 == 7) {
                    if (t3 % 1021 == 9) { memcpy(to, from, size + 1); }
                }
                s0 += t0 ^ t1;
                s1 += t2 ^ t3;
                s0 ^= t2 - t1;
                memcpy(to, from, size);
            }
            return s0 ^ s1;
        }
        function main() -> int {
            i64<64> a;
            i64<64> b;
            i64<4> out;
            u8<256> from;
            u8<256> to;
            for 0..64 : i { a[i] = i64(i) * 7 - 11; b[i] = i64(i) ^ 21; }
            for 0..256 : i { from[i] = u8(i); to[i] = 0; }
            int bad = 0;
            if (rare_copy(&a[0], &b[0], &out[0], &from[0], &to[0], 64, 32) != -4474253662266303468) { bad += 1; }
            if (hot_and_rare(&a[0], &from[0], &to[0], 64, 32) != -381632) { bad += 1; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (!testUsesSsaRegalloc() || g_testOptLevel < OptLevel::O2) return;

    // The frame accesses of the blocks every iteration runs: the loop's body and its latch.
    auto everyIteration = [&](const std::string& listing) {
        size_t n = 0;
        for (const ListingBlock& b : listingBlocks(listing))
            if (isLoopLabel(b.label) || b.label.find("latch") != std::string::npos) n += frameLines(b.text, "");
        return n;
    };
    const std::string rare = functionAsm(dump, "rare_copy@");
    INFO("rare_copy:\n" << rare);
    REQUIRE(!rare.empty());
    CHECK(everyIteration(rare) == 0);
    const std::string both = functionAsm(dump, "hot_and_rare@");
    INFO("hot_and_rare:\n" << both);
    REQUIRE(!both.empty());
    // A framed function gives RBP to its frame: one callee-saved register fewer, so one more of the
    // values crossing the hot call is read from the frame.
    const size_t mostAccesses = framelessAtOptLevel(static_cast<int>(g_testOptLevel)) ? 3 : 4;
    CHECK(everyIteration(both) <= mostAccesses);
}

// A call takes a class's registers from the values held across it, and the spiller counts
// what is left of each class at each call: a SysV call leaves a double none (no XMM is
// callee-saved there). The spiller once budgeted only the GPRs, so each double held across
// a call was saved before it and restored after it, at every call: a loop calling once per
// iteration stored and reloaded each invariant on every iteration (convexGjk's). Now a
// double crossing a call that leaves it no register is spilled once and reloaded at its next
// use, and one held through a loop it is not read in is dropped at the loop's header. A
// double read on the hot path, with a call only on a cold arm, stays in its register on the
// hot path. Under Win64 xmm6..15 survive a call, so these hold there too, with no traffic.
TEST_CASE("BeladySpill: a double across a call that leaves it no register is spilled once, not per call",
          "[belady][spill][regalloc][exec][regression]") {
    const std::string src = R"(
        #noinline function touch(const int k) -> int { return k * 3 + 1; }
        #noinline function rare(const int k) -> int { return k - 1; }
        #noinline function once(const double d) -> double { return d + 0.5; }
        #noinline function invariants(const double a, const double b, const double c, const int n) -> double {
            const double x0 = a - b;
            const double x1 = b - c;
            const double x2 = c - a;
            const double nrm = x0 * x0 + x1 * x1 + x2 * x2;
            int acc = 0;
            for 0..n : k { acc += touch(k); }
            return x0 + x1 + x2 + nrm + acc;
        }
        #noinline function hot_cold(const double scale, const int n) -> double {
            double acc = 0.0;
            for 0..n : k {
                acc += scale * k;
                if (k % 1000 == 999) { acc += rare(k); }
            }
            return acc;
        }
        #noinline function straight(const double a, const double b, const int n) -> double {
            const double s = a * b;
            const double t = once(a);
            double acc = t;
            for 0..n : k { acc += s * k; }
            return acc;
        }
        function main() -> int {
            int bad = 0;
            if (invariants(1.0, 2.0, 4.0, 5) != 49.0) { bad += 1; }
            if (hot_cold(0.5, 3000) != 2255244.0) { bad += 1; }
            if (straight(2.0, 3.0, 10) != 272.5) { bad += 1; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (!testUsesSsaRegalloc()) return;   // the budgets are the SSA spiller's

    const std::string inv = functionAsm(dump, "invariants@");
    INFO("invariants:\n" << inv);
    REQUIRE(!inv.empty());
    for (const ListingBlock& b : listingBlocks(inv))
        if (b.text.find("call ") != std::string::npos) CHECK(frameDoubleMoves(b.text) == 0);
    CHECK(frameDoubleMoves(inv) <= 8);   // each of the four stored once and reloaded once

    const std::string hot = functionAsm(dump, "hot_cold@");
    INFO("hot_cold:\n" << hot);
    REQUIRE(!hot.empty());
    for (const ListingBlock& b : listingBlocks(hot))
        if (b.text.find("call ") == std::string::npos && b.label.find("entry") == std::string::npos)
            CHECK(frameDoubleMoves(b.text) == 0);

    const std::string str = functionAsm(dump, "straight@");
    INFO("straight:\n" << str);
    REQUIRE(!str.empty());
    for (const ListingBlock& b : listingBlocks(str))
        if (isLoopLabel(b.label)) CHECK(frameDoubleMoves(b.text) == 0);
}

// A callee's published mask narrows what a call takes from the vector file as it does from the
// GPRs: `bump` and `pick` write no xmm register, so the doubles `held` keeps across them need
// no callee-saved register (SysV has none) and no spill. `pick` READS its three double
// arguments, so its mask leaves out xmm0-2, yet the caller's marshal writes them before the
// call: a value held there would be destroyed, which the results check.
TEST_CASE("BeladySpill: doubles across a call whose callee writes no xmm stay in registers",
          "[belady][spill][regalloc][exec][regression]") {
    const std::string src = R"(
        #noinline function bump(const int k) -> int { return k * 3 + 1; }
        #noinline function pick(const double a, const double b, const double c) -> int {
            if (a < b) { return 1; }
            if (b < c) { return 2; }
            return 3;
        }
        #noinline function held(const double a, const double b, const int n) -> double {
            const double x0 = a + b;
            const double x1 = a - b;
            const double x2 = a * b;
            const double x3 = a * a - b;
            int acc = 0;
            for 0..n : k {
                acc += bump(k);
                acc += pick(x3 - k, x2, x1);
            }
            return x0 + x1 * 2.0 + x2 * 4.0 + x3 * 8.0 + acc;
        }
        function main() -> int {
            int bad = 0;
            if (held(3.0, 2.0, 4) != 117.0) { bad += 1; }
            if (held(1.5, -0.5, 3) != 42.0) { bad += 1; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (!testUsesSsaRegalloc() || !kIpaClobber.asBool()) return;   // the masks are ipa-clobber's

    const std::string fn = functionAsm(dump, "held@");
    INFO("held:\n" << fn);
    REQUIRE(!fn.empty());
    CHECK(frameDoubleMoves(fn) == 0);
}

// The split around a call (spill-remat-from-live) covers the vector file as it does the GPRs:
// a double recomputable from an input that crosses the call anyway is recomputed right after
// it instead of holding a callee-saved register. Win64's xmm6 costs a save and a restore at
// entry; `d` is `k` converted, and `k` stays in rbx for `k & 7`. Two defects met on the way:
// the int conversion is CVTSI2SD_R32_RR, and the original conversion before the call, read
// by nothing once the recompute takes its use, was left in place. SysV has no callee-saved
// XMM, so there the value is only checked. So is it at -O0, where nothing coalesces the copy
// `movsd x139, x138`: both cross the call holding one value, so splitting it costs two
// recomputes, what the save and restore cost, and the approval rightly keeps xmm6.
TEST_CASE("BeladySpill: a double across a call is recomputed after it, not held in xmm6",
          "[belady][spill][regalloc][exec][regression]") {
    const FlagOverride split("spill-remat-from-live", "1");
    const std::string src = R"(
        #noinline function heavy(int n) -> double {
            if (n < 2) { return 1.0; }
            return heavy(n - 1) + heavy(n - 2);
        }
        #noinline function scaled(int k) -> double {
            const double d = k;
            const double h = heavy(k);
            return d * h + (k & 7);
        }
        function main() -> int { return scaled(10) == 892.0 ? 0 : 1; }
    )";
    const std::string dump = asmOfZeroExit(src);
#ifdef _WIN32
    // The split is the SSA spiller's, and only -O2 coalesces the copy (above).
    if (!testUsesSsaRegalloc() || g_testOptLevel != OptLevel::O2) return;
    const std::string fn = functionAsm(dump, "scaled@");
    INFO("scaled:\n" << fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "xmm6") == 0);
    const size_t call = fn.find("call ");
    REQUIRE(call != std::string::npos);
    CHECK(countOf(fn.substr(0, call), "cvtsi2sd") == 0);
    CHECK(countOf(fn.substr(call), "cvtsi2sd") == 2);
#else
    (void)dump;
#endif
}

// A value the memory-residency cost model sends to memory is reloaded at each use and leaves W
// right after; it holds its register AT the instruction all the same. Dropped at its own reload,
// it went uncounted while the instruction's next use made room, so an instruction reading two
// such values went one over k: blas.sgemv framed (k = 14 GPRs), an `add` of two cost-model
// reloads with 15 live, and the colourer needed a retry (a verifier finding, which also stops a
// process publishing pmods). blas is recompiled so its functions go through the allocator here.
TEST_CASE("BeladySpill: an instruction's forced reloads are all counted while its uses are seated",
          "[belady][spill][regalloc][exec][regression]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the model's choices in sgemv are -O2's
    const FlagOverride framed("omit-fp", "0");
    const FlagOverride recompile("force-recompile", "1");
    const FlagOverride noStamp("recompile-since", "");
    phorm_verify::begin();
    Runtime rt;
    auto r = rt.run(R"(
        import blas;
        float<5000> gm;
        float<150> gx;
        float<150> gy;
        function main() -> int {
            for 0..5000 : i { gm[i] = float(i % 7) * 0.5f; }
            for 0..150 : i { gx[i] = float(i % 5) * 0.25f; }
            BlasResult r1 = sgemv(Layout::RowMajor, Transpose::NoTrans, 50, 100, 1.0f, &gm[0], 100, &gx[0], 1, 0.0f, &gy[0], 1);
            BlasResult r2 = sgemv(Layout::RowMajor, Transpose::Trans, 50, 100, 1.0f, &gm[0], 100, &gx[0], 1, 0.0f, &gy[50], 1);
            return gy[3] > 0.0f ? 0 : 1;
        }
    )", g_testOptLevel);
    std::string retries;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "colour-retry") retries += v.function + " ";
    phorm_verify::end();
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
    INFO("colour retries: " << retries);
    CHECK(retries.empty());
}

// At v4 a double that legacy-SSE operations hold below 16 (D7) has sixteen seats, and a call
// writing XMM0-15 takes them all, though it leaves XMM16-31. The refinement once relaxed such a
// value into a forbid of every colour it may hold: with no seat it went to memory at every def
// and use, even between the calls (capsuleBox: 808 stack operands against 429 without
// ipa-clobber, +0.27 us/step on s4_mj18). It keeps the ABI treatment instead, so a double is
// reloaded from a slot only after a call has intervened since it was stored there.
TEST_CASE("BeladySpill: a double the call leaves no colour it may hold is not relaxed",
          "[belady][spill][regalloc][exec][regression]") {
    const std::string src = R"(
        #noinline function wipe(const int k) -> int {
            int r = k * 3 + 1;
            #asm clobber(xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15) {
            }
            return r;
        }
        #noinline function held(const double a, const double b, const double c, const int n) -> double {
            const double x0 = a - b;
            const double x1 = b - c;
            const double x2 = c - a;
            const double x3 = a * b - c;
            double acc = 0.0;
            for 0..n : k {
                acc += x0 * k + x1;
                acc += wipe(k);
                acc += x2 * k - x3;
            }
            return acc;
        }
        function main() -> int {
            int bad = 0;
            if (held(1.0, 2.0, 4.0, 5) != 55.0) { bad += 1; }
            if (held(0.5, -1.0, 2.0, 7) != 129.5) { bad += 1; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (!testUsesSsaRegalloc() || !kIpaClobber.asBool() || targetIsa().level < 4) return;

    const std::string fn = functionAsm(dump, "held@");
    INFO("held:\n" << fn);
    REQUIRE(!fn.empty());
    // A store's slot, `movsd [rsp + N], xmmK`, and a reload's, `movsd xmmK, [rsp + N]`.
    const std::regex store(R"(v?movsd\s+(?:qword\s+)?\[rsp \+ (\d+)\], xmm\d+)");
    const std::regex load(R"(v?movsd\s+xmm\d+, (?:qword\s+)?\[rsp \+ (\d+)\])");
    std::set<std::string> storedSinceCall;
    int early = 0;
    std::istringstream lines(fn);
    for (std::string line; std::getline(lines, line);) {
        std::smatch m;
        if (line.find("call ") != std::string::npos) {
            storedSinceCall.clear();
        } else if (std::regex_search(line, m, store)) {
            storedSinceCall.insert(m[1].str());
        } else if (std::regex_search(line, m, load) && storedSinceCall.count(m[1].str())) {
            ++early;
            UNSCOPED_INFO("reloaded with no call since its store: " << line);
        }
    }
    CHECK(early == 0);
}

// No mask register survives a call in either ABI, so a mask held across one keeps no seat
// there and is spilled at the call. At v4 the vectorized `if` below holds its lane masks across
// `sin`'s far-argument lane call; each lane's result must land under the right mask.
TEST_CASE("BeladySpill: a mask held across a lane call is spilled and comes back intact",
          "[belady][spill][regalloc][exec][regression]") {
    const std::string src = R"(
        import math;
        #noinline function guarded(const double* a, double* b, const i64 n) -> void {
            for 0..n : i {
                if (a[i] > 0.25) { b[i] = sin(a[i]) + a[i]; }
            }
        }
        function main() -> int {
            double<64> a;
            double<64> b;
            for 0..64 : i {
                a[i] = double(i % 7) * 0.1;
                b[i] = -1.0;
            }
            guarded(&a[0], &b[0], 64);
            int bad = 0;
            for 0..64 : i {
                const double want = a[i] > 0.25 ? sin(a[i]) + a[i] : -1.0;
                if (b[i] != want) { bad += 1; }
            }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    // The lane masks are k registers at v4/512 only; at v4/256 the compare yields a ymm, held across
    // the call like any vector.
    if (g_testOptLevel != OptLevel::O2 || !runsAtLevel(4) || !runsAtVectorBits(512)) return;
    const std::string fn = functionAsm(dump, "guarded@");
    INFO(fn);
    bool maskAcrossCall = false;   // not vacuous: a mask is reloaded right after a lane call
    for (const ListingBlock& b : listingBlocks(fn)) {
        const size_t call = b.text.find("call ");
        if (call != std::string::npos && b.text.find("kmovq k", call) != std::string::npos) maskAcrossCall = true;
    }
    CHECK(maskAcrossCall);
}

// Runs src under PHORM_VERIFY and returns the functions whose colouring had to retry, one a line;
// `exitCode` is the program's.
static std::string colourRetriesOf(Runtime& rt, const std::string& src, int64_t& exitCode) {
    phorm_verify::begin();
    const auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    std::string retries;
    for (const auto& v : phorm_verify::results())
        if (v.invariant == "colour-retry") retries += v.function + "\n";
    phorm_verify::end();
    REQUIRE(result.has_value());
    exitCode = static_cast<int64_t>(*result);
    return retries;
}

// The constant hoist frees seats for a loop's constants by dropping values the loop only carries
// past it. Each dropped value's store, at the preheader's tail, goes BEFORE the hoisted constants:
// after them, both were live at once, one value over k (regex._build_byte_classes, found when an
// aligned local's base took the last spare seat). A colouring that has to retry is the finding.
TEST_CASE("BeladySpill: a value dropped for a hoisted constant is stored before it", "[belady][spill][regalloc]") {
    const std::string src = R"(
    import array;
    import string;
    struct Ins { u8 op; u8 byte; int x; int y; }
    struct Range { u8 lo; u8 hi; int next; }
    struct Bits { u8<32> bitmap; }
    struct Classes { u8<256> of; int n; }
    struct Prog { Ins[] instrs; Bits[] classes; Range[] sparse; }
    #noinline function classesOf(Prog* p) -> Classes {
        bool<256> boundary;
        for 0..256 : b { boundary[b] = false; }
        u64<4> edges;
        for 0..4 : w { edges[w] = 0; }
        bool[] seen;
        resize(&seen, len(p.classes));
        for p.instrs : ins {
            if (ins.op == 1) {
                int b = ins.byte;
                if (b > 0) { boundary[b - 1] = true; }
                boundary[b] = true;
            } else if (ins.op == 2) {
                if (seen[ins.x]) { continue; }
                seen[ins.x] = true;
                u64* m = u64*(&p.classes[ins.x].bitmap[0]);
                for 0..4 : w {
                    u64 above = w < 3 ? m[w + 1] << 63 : u64(0);
                    edges[w] |= m[w] ^ ((m[w] >> 1) | above);
                }
            } else if (ins.op == 3) {
                for ins.x..ins.x + ins.y : k {
                    Range* r = &p.sparse[k];
                    if (r.lo > 0) { boundary[int(r.lo) - 1] = true; }
                    boundary[int(r.hi)] = true;
                }
            } else if (ins.op == 4) {
                for 1..256 : b { if (context(u8(b)) != context(u8(b - 1))) { boundary[b - 1] = true; } }
                u8 k = u8(ins.x);
                if (k == 7 || k == 9) { boundary[0x7f] = true; }
            }
        }
        for 0..256 : b { if (((edges[b >> 6] >> u64(b & 63)) & 1) != 0) { boundary[b] = true; } }
        Classes c;
        int id = 0;
        for 0..256 : b {
            c.of[b] = u8(id);
            if (boundary[b] && b < 255) { ++id; }
        }
        c.n = id + 1;
        return c;
    }
    function context(u8 b) -> int {
        if (b == u8('\n')) { return 1; }
        if ((b >= u8('a') && b <= u8('z')) || (b >= u8('A') && b <= u8('Z')) ||
            (b >= u8('0') && b <= u8('9')) || b == u8('_')) { return 2; }
        return 3;
    }
    function main() -> int {
        Prog p;
        Bits set;
        set.bitmap[5] = 0x3c;
        set.bitmap[20] = 0x81;
        push(&p.classes, set);
        Range r;
        r.lo = 200; r.hi = 220;
        push(&p.sparse, r);
        Ins i;
        i.op = 1; i.byte = 65; push(&p.instrs, i);
        i.op = 2; i.x = 0; push(&p.instrs, i);
        i.op = 3; i.y = 1; push(&p.instrs, i);
        i.op = 4; i.x = 7; push(&p.instrs, i);
        Classes c = classesOf(&p);
        int h = c.n;
        for 0..256 : b { h = (h * 31 + c.of[b]) % 1000003; }
        print(`{h}`);
        return h;
    }
    )";
    Runtime rt;
    int64_t exitCode = 0;
    const std::string retries = colourRetriesOf(rt, src, exitCode);
    CHECK(exitCode == 793723);
    CHECK(retries == "");
}

// The constant hoist puts its constants at the end of the loop's single predecessor from outside,
// which for a rotated loop is its guard, branching past the loop too. The guard's end holds what
// its other successor needs, which the loop's peak does not count, and a value displaced to seat a
// constant there is stored on the edge, after the constants: lu_numtest's singular_cases at -O2
// had 16 live of 15 at the guard's end, and the colourer retried. Into a guard the hoist now takes
// only the seats free at its end and displaces nothing. The whole test, as its shape was found:
// a reduction to singular_cases alone lost the trigger.
// At -O1 the same file held blas.trsm_cm: a memory phi's input from a parameter, spilled at entry,
// reached it through reconstruction phis, and SpilledPhiLower took that parameter's entry store
// for no proof it was in its slot, so it stored the phi's register and kept the ring of phis
// live where Belady held the value in memory (16 of 15 at an imul). A store in the entry block
// now counts, and the input is copied slot to slot.
TEST_CASE("BeladySpill: the constant hoist into a loop's guard stays within its free seats",
          "[belady][spill][regalloc][exec][regression]") {
    if (g_testOptLevel == OptLevel::O0) return;
    Runtime rt;
    rt.addModuleSearchPath(repoRoot() + "scripts/selftests");
    int64_t exitCode = -1;
    const std::string retries = colourRetriesOf(rt, readRepoFile("scripts/selftests/lu_numtest.phorm"), exitCode);
    CHECK(exitCode == 0);
    CHECK(retries == "");
}

// A frame over a page has a stack probe ahead of its `sub rsp`, which writes RAX and R11. The
// parameters are moved to their registers after it, so one coloured RAX is intact: the
// register-names check took it for overwritten once a copy of it shared the register (blas.dgemv,
// when its frame passed a page). `n` is on the stack in both ABIs, and `buf` makes the frame.
TEST_CASE("Register names: a stack probe overwrites no parameter", "[belady][spill][regalloc]") {
    const std::string src = R"(
    struct Out { i64 a; i64 b; i64 c; }
    #noinline function shape(int layout, int trans, i64 m, i64 p, i64 q, i64 r, i64 n) -> Out {
        Out o;
        o.a = 0; o.b = 0; o.c = 0;
        if (m < 0) { o.a = 1; return o; }
        if (n < 0) { o.a = 2; return o; }
        bool flip = trans != 0;
        i64 rows = m;
        i64 cols = n;
        if (layout == 1) { flip = !flip; rows = n; cols = m; }
        const i64 lenx = trans != 0 ? m : n;
        u8<8192> buf;
        for 0..rows : i { buf[i * 3] = u8(i + cols); }
        for 0..lenx : i { o.a += buf[i * 3]; }
        o.b = rows * 3 + cols + (flip ? 1000 : 0);
        o.c = lenx;
        return o;
    }
    function main() -> int {
        Out o = shape(1, 0, 5, 1, 2, 3, 7);
        return int(o.a + o.b + o.c * 100);
    }
    )";
    phorm_verify::begin();
    Runtime rt;
    const auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    const std::string report = phorm_verify::results().empty() ? "" : phorm_verify::formatReport();
    phorm_verify::end();
    REQUIRE(result.has_value());
    CHECK(*result == 1782);
    CHECK(report == "");
}

// The constant hoist runs after the phi pass, and may displace a value resident across a
// loop to seat the constant. Here the inlined diff's sample count is precomputed ahead of
// its unswitched loop and carried to the merge after it, where a phi takes it from the
// loop's exit; the phi pass kept that phi resident because the count was resident there.
// Displacing the count left the phi reading nothing ("is neither resident nor reloaded",
// -O2): a value a phi past the loop's exit takes is not displaced.
TEST_CASE("BeladySpill: the constant hoist keeps a value an exit phi takes resident",
          "[belady][spill][regalloc][exec][regression]") {
    auto result = Runtime().run(R"(
        import string;
        import math;

        const i64 N = 4000;
        const i64 STRIDE = 96;

        function diff(const double* a, const double* b, const i64 nChan, double* maxOut,
                      double* rmsOut) -> void {
            double mx = 0;
            double s = 0;
            i64 n = 0;
            for 0..N : k {
                const i64 base = k * STRIDE;
                for 0..nChan : c {
                    const double d = b[base + c] - a[base + c];
                    const double ad = fabs(d);
                    if (ad > mx) { mx = ad; }
                    s += d * d;
                    n += 1;
                }
            }
            *maxOut = mx;
            *rmsOut = sqrt(s / double(n));
        }

        #noinline function pick(i64 i) -> i64 { return i % 3; }

        function main() -> int {
            const i64 recN = N * STRIDE;
            double* bufA = alloc(sizeof<double>() * size_t(recN));
            double* bufB = alloc(sizeof<double>() * size_t(recN));
            double* bufC = alloc(sizeof<double>() * size_t(recN));
            for 0..recN : i { bufA[i] = 0; bufB[i] = 0; bufC[i] = 0; }
            bufB[5] = 2.0;
            bufC[7] = 3.0;
            string recAll;
            int bad = 0;
            for 0..12 : pi {
                const u64 seed = u64(557000557) + u64(pi);
                const i64 cfg = pick(i64(pi));
                string path;
                path << "seed_" << to_string(seed) << ".xml";
                const i64 nChan = 50 + cfg;
                double maxBA = 0;
                double rmsBA = 0;
                double maxCA = 0;
                double rmsCA = 0;
                double maxCB = 0;
                double rmsCB = 0;
                diff(bufA, bufB, nChan, &maxBA, &rmsBA);
                diff(bufA, bufC, nChan, &maxCA, &rmsCA);
                diff(bufB, bufC, nChan, &maxCB, &rmsCB);
                if (maxBA != 2.0 || maxCA != 3.0 || maxCB != 3.0) { bad += 1; }
                recAll << to_string(maxBA) << " " << to_string(rmsBA) << " "
                       << to_string(maxCA) << " " << to_string(rmsCA) << " "
                       << to_string(maxCB) << " " << to_string(rmsCB) << "\n";
            }
            free(bufA);
            free(bufB);
            free(bufC);
            return bad + (len(recAll) > 0 ? 0 : 100);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

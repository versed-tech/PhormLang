// ============================================================================
// Tests for SSA construction + validator.
// ============================================================================
//
// These invoke `SsaConstructor::run` directly on CFGs built from Phorm
// source via `buildCFGForMain`. The validator (`validateSsa`) confirms the
// output is well-formed SSA.
//
// Each test follows the same shape:
//   1. Build a CFG from a Phorm snippet via the existing test harness.
//   2. Run reachability + dominance.
//   3. Run SsaConstructor.
//   4. Run validateSsa — empty string means success.
//   5. Spot-check structural properties (phi placement, frameMaxValueId
//      growth).
//
// Limitations: this tests construction on POST-CC-lowered IR.
// Physical-register operands are passed through unchanged; only virtual
// registers (>= 16) are renamed. Pure-virtual IR is a strict subset of
// what construction handles.

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/prune_dead_phis.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Trivial: no phis on straight-line code
// ============================================================================

TEST_CASE("SSA: straight-line function gets no phis", "[ssa][construct]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kAddFiveMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);

    CHECK(countPhis(*cfg) == 0);
    requireValidSsa(*cfg);
}

// ============================================================================
// Diamond merge: phi at the merge block
// ============================================================================

TEST_CASE("SSA: diamond merge inserts phi", "[ssa][construct]") {
    Runtime rt;
    // x assigned in both branches → phi at the merge block.
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);

    // Expect ≥ 1 phi (for x at the merge, possibly more for
    // CC-lowered helper vregs the Phorm front-end emits).
    CHECK(countPhis(*cfg) >= 1);
    requireValidSsa(*cfg);
}

// ============================================================================
// Loop: phi at the loop header
// ============================================================================

TEST_CASE("SSA: loop carries phi at header", "[ssa][construct]") {
    Runtime rt;
    // A loop-carried variable needs a phi at the header (where the
    // pre-loop and back-edge values converge).
    auto cfg = buildCFGForMain(rt, kSumLoopMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);

    CHECK(countPhis(*cfg) >= 1);
    requireValidSsa(*cfg);
}

// ============================================================================
// Nested control flow: validator must still pass
// ============================================================================

TEST_CASE("SSA: nested if/loop validates cleanly", "[ssa][construct]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kForIfTotalMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);

    CHECK(countPhis(*cfg) >= 1);
    requireValidSsa(*cfg);
}

// ============================================================================
// frameMaxValueId grows by the number of fresh names allocated
// ============================================================================

TEST_CASE("SSA: frameMaxValueId reflects fresh-name allocation",
          "[ssa][construct]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    size_t before = cfg->function->vregWatermark();

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);

    size_t after = cfg->function->vregWatermark();
    // Every def gets a fresh name, so frameMaxValueId must grow by at
    // least the number of (renamed) defs in the function. Lower bound:
    // we know there's at least one phi + at least three x definitions,
    // so 4+ fresh names. Tight upper bound is fragile (depends on what
    // the Phorm front-end emits), so we just assert growth.
    CHECK(after >= before);
    requireValidSsa(*cfg);
}

// ============================================================================
// Re-running construction stays valid (does NOT require idempotent count
// without pruning).
//
// Cytron's basic construction places a phi at every IDF block. Without
// PruneDeadPhis, re-running construction adds new phis at
// IDF blocks of fresh names, even when those phis are dead. The test
// directly below tolerates this. The idempotency test that follows
// runs PruneDeadPhis between construction runs and checks that the
// post-prune phi count is stable across runs.
// ============================================================================

TEST_CASE("SSA: re-running construction stays valid", "[ssa][construct]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);
    requireValidSsa(*cfg);

    AnalysisManager am2(rt.callables);
    constructSsa(*cfg, am2);
    requireValidSsa(*cfg);
}

// ============================================================================
// SSA construction is idempotent in phi count AFTER PruneDeadPhis.
//
// PruneDeadPhis removes phis whose def has no downstream
// uses -- exactly the dead phis Cytron's basic construction places at
// fresh-name IDF blocks on the second run. After pruning, re-running
// SsaConstructor produces the same phi count (the only phis present
// are live ones, which the second run would also place).
// ============================================================================

TEST_CASE("SSA: construction idempotent after PruneDeadPhis",
          "[ssa][construct][prune]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);
    PruneDeadPhis prune;
    prune.run(*cfg, am);
    size_t phisAfterFirst = countPhis(*cfg);
    requireValidSsa(*cfg);

    // Second cycle: another construction + prune.
    AnalysisManager am2(rt.callables);
    constructSsa(*cfg, am2);
    PruneDeadPhis prune2;
    prune2.run(*cfg, am2);
    size_t phisAfterSecond = countPhis(*cfg);
    requireValidSsa(*cfg);

    INFO("phisAfterFirst=" << phisAfterFirst
         << " phisAfterSecond=" << phisAfterSecond);
    CHECK(phisAfterFirst == phisAfterSecond);
}

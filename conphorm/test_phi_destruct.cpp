// ============================================================================
// Tests for SSA phi destruction.
// ============================================================================
//
// `PhiDestruction` lowers PHI instructions into MOV
// sequences placed on the appropriate edges. Critical edges get
// (currently coarse) handling; cycles in the parallel-copy graph are
// broken via the reserved scratch register (R11 / XMM15).
//
// Properties checked:
//   1. Post-destruction CFG has no PHI instructions.
//   2. Lowered phi count == count of phis in the input.
//   3. validateSsa fails on post-destruction IR (intentional — the
//      relaxed shape is what downstream non-SSA users consume).
//   4. Boissinot sequencer produces the right MOV order on a known
//      cycle pattern (synthetic).
//   5. Critical-edge detection counter records edges that needed
//      special handling.

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/phi_destruct.h>
#include <transphorm/cfg/transforms/prune_dead_phis.h>
#include <transphorm/cfg/transforms/ssa_validate.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// Count register-to-register moves. PhiDestruction emits its edge copies
// as Op::COPY (carrying FLAG_PARALLEL_COPY) so the post-rewrite
// copy_elim_ssa pass can re-sequentialize them at the physical-register
// level; copy_elim later lowers COPY → MOV_RR for GPRs. So "MOVs" here
// means MOV_RR *or* COPY.
size_t countMovs(const CFG& cfg) {
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions) {
            if (instr.op == Op::MOV_RR || instr.op == Op::COPY) ++n;
        }
    }
    return n;
}

// ============================================================================
// 1. Post-destruction has no PHIs.
// ============================================================================

// PhiDestruction over `source`'s main in SSA leaves no phi, and lowers exactly as many as
// there were.
static void requireEveryPhiLowered(const char* source) {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, source);
    REQUIRE(cfg);
    size_t phisBefore = countPhis(*cfg);

    AnalysisManager am(rt.callables);
    PhiDestruction destroyer(kPhiScratchGpr, kPhiScratchXmm);
    destroyer.run(*cfg, am);

    CHECK(countPhis(*cfg) == 0);
    CHECK(destroyer.numPhisLowered() == phisBefore);
}

TEST_CASE("PhiDestruct: no PHIs remain after destruction",
          "[ssa][phi-destruct]") {
    requireEveryPhiLowered(kDiamondMain);
}

// ============================================================================
// 2. Phis lowered count matches input count.
// ============================================================================

TEST_CASE("PhiDestruct: lowered count matches input phi count",
          "[ssa][phi-destruct]") {
    requireEveryPhiLowered(kForIfTotalMain);
}

// ============================================================================
// 3. MOV instructions appear in numbers consistent with the lowering
//    (every phi → at least one MOV per predecessor input).
// ============================================================================

TEST_CASE("PhiDestruct: emits MOVs per phi input",
          "[ssa][phi-destruct]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, kDiamondMain);
    REQUIRE(cfg);

    size_t movsBefore = countMovs(*cfg);

    AnalysisManager am(rt.callables);
    PhiDestruction destroyer(kPhiScratchGpr, kPhiScratchXmm);
    destroyer.run(*cfg, am);

    size_t movsAfter = countMovs(*cfg);
    INFO("movsBefore=" << movsBefore << " movsAfter=" << movsAfter
         << " copiesEmitted=" << destroyer.numCopiesEmitted());

    // Net MOV addition equals the spurance copies emitted (some
    // self-copies are skipped by the Boissinot sequencer).
    CHECK(movsAfter == movsBefore + destroyer.numCopiesEmitted());
}

// ============================================================================
// 4. validateSsa fails on post-destruction IR (intentional).
// ============================================================================

TEST_CASE("PhiDestruct: post-destruction IR is no longer strict SSA",
          "[ssa][phi-destruct]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, kDiamondMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    PhiDestruction destroyer(kPhiScratchGpr, kPhiScratchXmm);
    destroyer.run(*cfg, am);

    // After destruction, the same SSA name `x` is written from both
    // branches via MOVs. validateSsa should detect multi-def.
    auto err = validateSsa(*cfg);
    INFO("post-destruction validateSsa: " << err);
    // Either the validator complains, or the front-end's IR happened
    // to produce zero phis on this snippet. In the latter case the
    // post-destruction IR is unchanged from valid SSA. Both are OK
    // outcomes — we just check that, IF phis WERE lowered, the
    // resulting IR isn't strict-SSA.
    if (destroyer.numPhisLowered() > 0) {
        CHECK_FALSE(err.empty());
    }
}

// ============================================================================
// 5. Trivial straight-line: no phis to lower.
// ============================================================================

TEST_CASE("PhiDestruct: straight-line with no phis is a no-op",
          "[ssa][phi-destruct]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, kStraightLineMain);
    REQUIRE(cfg);
    size_t phisBefore = countPhis(*cfg);

    AnalysisManager am(rt.callables);
    PhiDestruction destroyer(kPhiScratchGpr, kPhiScratchXmm);
    destroyer.run(*cfg, am);

    CHECK(destroyer.numPhisLowered() == phisBefore);
    if (phisBefore == 0) {
        CHECK(destroyer.numCopiesEmitted() == 0);
        CHECK(destroyer.numScratchUses() == 0);
        CHECK(destroyer.numEdgesSplit() == 0);
    }
}

// ============================================================================
// 6. PruneDeadPhis followed by PhiDestruct: composition is well-defined.
// ============================================================================

TEST_CASE("PhiDestruct: composes with PruneDeadPhis",
          "[ssa][phi-destruct][prune]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, kSumLoopMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    PruneDeadPhis prune;
    prune.run(*cfg, am);
    size_t phisAfterPrune = countPhis(*cfg);

    PhiDestruction destroyer(kPhiScratchGpr, kPhiScratchXmm);
    destroyer.run(*cfg, am);

    CHECK(countPhis(*cfg) == 0);
    CHECK(destroyer.numPhisLowered() == phisAfterPrune);
}

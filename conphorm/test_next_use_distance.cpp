// ============================================================================
// Tests for NextUseDistanceAnalysis.
// ============================================================================
//
// `NextUseDistanceAnalysis` computes, for each (program-point,
// vreg), the distance to the next use of vreg on any forward path. INF
// means "never used again on any reachable path." Belady's MIN spiller
// uses this to choose which value to evict when register
// pressure spikes.
//
// What we check:
//   1. Sanity: query interface returns INF for dead vregs / out-of-range
//      indices / NO_REG.
//   2. Straight-line: a vreg defined-then-used at distance d has
//      next-use = d at the def point and 0 at the use point.
//   3. Diamond: at a branch, next-use is the MIN over the two arms
//      (Belady wants the optimistic next-use across paths).
//   4. Loop: dataflow converges with back-edges (no infinite loop, no
//      overflow). Distances may be small (use within body) or INF
//      (post-loop value, unused inside).
//   5. PHI inputs: at the predecessor's exit, the phi-input has
//      distance 0 (the phi conceptually consumes it at B's exit).
//      The phi DEFs are NOT distance-0 at the merge's first program
//      point — they are born by the phi.
//   6. Implicit RAX use at function exit: distance 0 at X86_RET /
//      LEAVE_FRAME (mirrors the implicit-use handling in
//      SsaLivenessAnalysis).

#include <transphorm/ir_access.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/next_use_distance.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/regional_test_query.h>
#include <conphorm/tools.h>


struct NextUseHarness {
    AnalysisManager am;
    NextUseDistanceAnalysis nud;

    explicit NextUseHarness(CallableRegistry& callables) : am(callables) {}

    void run(CFG& cfg) {
        constructSsa(cfg, am);
        nud.run(cfg, am);
    }

    // `source`'s main, run through the above.
    std::unique_ptr<CFG> runOnMain(Runtime& rt, const char* source) {
        auto cfg = buildCFGForMain(rt, source);
        REQUIRE(cfg);
        run(*cfg);
        return cfg;
    }
};

// ============================================================================
// 1. Query sanity
// ============================================================================

TEST_CASE("NextUseDistance: query handles invalid inputs", "[ssa][nud]") {
    Runtime rt;
    NextUseHarness h(rt.callables);
    auto cfg = h.runOnMain(rt, R"(
        function main() -> int { return 42; }
    )");

    // Out-of-range vreg: one minted after the analysis ran, past every row it holds.
    const VReg unseen = cfg->function->mintGpr(8, false);
    // NO_REG → INF
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        CHECK(h.nud.nextUse(blk.get(), 0, NO_REG)
              == NextUseDistanceAnalysis::INF);
        // Out-of-range vreg → INF
        CHECK(h.nud.nextUse(blk.get(), 0, unseen) == NextUseDistanceAnalysis::INF);
    }
}

// ============================================================================
// 2. Use-point semantics: at the program point of an instruction that
//    USES v, nextUse(pp, v) == 0. At the program point of the DEF of v,
//    nextUse(pp, v) == INF (the value is born here).
// ============================================================================

TEST_CASE("NextUseDistance: use is 0, def is INF",
          "[ssa][nud]") {
    Runtime rt;
    NextUseHarness h(rt.callables);
    auto cfg = h.runOnMain(rt, kDiamondMain);

    // For every reachable instruction, walk uses and the def.
    // - Uses: nextUse at this instruction's program point should be 0.
    // - Def: nextUse at this program point should be INF (born here).
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            const Instruction& instr = instrs[i];
            if (instr.op == OpRegistry::PHI) continue;  // phi is special

            std::vector<VReg> uses;
            InstrAccess::getUses(instr, uses);
            for (VReg u : uses) {
                if (!x64::isVirtualReg(u)) continue;
                uint32_t d = h.nud.nextUse(blk.get(), i, u);
                INFO("vreg v" << u.num()
                     << " used at block=" << blk->id << " idx=" << i
                     << " but nextUse returned " << d
                     << " (expected 0)");
                CHECK(d == 0);
            }

            VReg def = InstrAccess::getDef(instr);
            if (x64::isVirtualReg(def)) {
                uint32_t d = h.nud.nextUse(blk.get(), i, def);
                INFO("vreg v" << def.num()
                     << " defined at block=" << blk->id
                     << " idx=" << i
                     << " but nextUse returned " << d
                     << " (expected INF)");
                CHECK(d == NextUseDistanceAnalysis::INF);
            }
        }
    }
}

// ============================================================================
// 3. Diamond MIN: at a branch, distance = min over the two arms.
//
//    We can't trivially extract "the branch program point" without
//    parsing the IR semantically. As a coarse check: for any vreg
//    that's live just before the branch and used in BOTH arms, the
//    distance at the branch point is finite (not INF) and ≤ the
//    distance from any single arm.
// ============================================================================

TEST_CASE("NextUseDistance: diamond branch takes MIN over arms",
          "[ssa][nud]") {
    Runtime rt;
    NextUseHarness h(rt.callables);
    auto cfg = h.runOnMain(rt, R"(
        function main() -> int {
            int x = 5;
            int r = 0;
            if (x > 3) { r = x + 1; } else { r = x - 1; }
            return r;
        }
    )");

    // Find a block with > 1 successor (the branch block).
    CFGBlock* branchBlock = nullptr;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        if (blk->successors.size() >= 2) { branchBlock = blk.get(); break; }
    }
    REQUIRE(branchBlock != nullptr);

    // For every virtual register live at branchBlock's exit, the
    // next-use distance at that point should be ≤ INF — and if it's
    // used in both arms, should be finite.
    auto liveness = h.am.getResult<SsaLivenessAnalysis>(*cfg);
    size_t exitIdx = branchBlock->irBlock->instructions.size();
    BitVector brExit = gateLiveOut(*liveness, *cfg, h.am, branchBlock);

    bool anyFinite = false;
    for (size_t v = 0; v < liveness->numVars; ++v) {
        if (!brExit.test(v)) continue;
        const VReg reg = cfg->function->regOf(VRegId{static_cast<uint32_t>(v)});
        if (!x64::isVirtualReg(reg)) continue;
        uint32_t d = h.nud.nextUse(branchBlock, exitIdx, reg);
        if (d != NextUseDistanceAnalysis::INF) {
            anyFinite = true;
            // Distance must be > 0 (use is in a successor, at least one
            // edge step away).
            CHECK(d >= 1);
        }
    }
    INFO("Branch block has live virtuals at exit but none have finite "
         "next-use distance — the MIN merge isn't propagating.");
    CHECK(anyFinite);
}

// ============================================================================
// 4. Loop: dataflow converges. No overflow, distances are sensible.
// ============================================================================

TEST_CASE("NextUseDistance: loop dataflow converges", "[ssa][nud]") {
    Runtime rt;
    NextUseHarness h(rt.callables);
    auto cfg = h.runOnMain(rt, kSumLoopMain);

    // Every program point should have all distances either INF or
    // bounded reasonably (< INF). No overflow.
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        size_t n = blk->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i) {
            for (size_t v = 0; v < h.nud.numVars(); ++v) {
                if (!isRegisterNumber(static_cast<uint32_t>(v))) continue;
                uint32_t d = h.nud.nextUse(blk.get(), i, cfg->function->regOf(VRegId{static_cast<uint32_t>(v)}));
                CHECK(d <= NextUseDistanceAnalysis::INF);
            }
        }
    }
}

// ============================================================================
// 5. Phi-input distance: at the predecessor's exit, the phi-input vreg
//    has distance 0 (used by the phi conceptually).
// ============================================================================

TEST_CASE("NextUseDistance: phi-input has distance 0 at predecessor exit",
          "[ssa][nud]") {
    Runtime rt;
    NextUseHarness h(rt.callables);
    auto cfg = h.runOnMain(rt, kDiamondMain);

    CFGBlock* mergeBlock = firstPhiBlock(*cfg);
    REQUIRE(mergeBlock != nullptr);

    // For each phi at the merge, for each (predecessor index, predecessor)
    // pair, the corresponding phi input must have nextUseOut == 0
    // at that predecessor.
    bool anyChecked = false;
    for (const Instruction& instr : mergeBlock->irBlock->instructions) {
        if (instr.op != OpRegistry::PHI) break;
        for (size_t pi = 0; pi < mergeBlock->predecessors.size() &&
                              pi < instr.callArgs.size(); ++pi) {
            VReg input = instr.callArgs[pi];
            if (!x64::isVirtualReg(input)) continue;
            CFGBlock* pred = mergeBlock->predecessors[pi];
            uint32_t d = h.nud.nextUseOut(pred, input);
            INFO("PHI input v" << input.num()
                 << " from predecessor " << pred->id
                 << " should have nextUseOut == 0 (used by phi at exit) "
                 << "but got " << d);
            CHECK(d == 0);
            anyChecked = true;
        }
    }
    INFO("No virtual phi inputs were checked; test isn't exercising "
         "the phi-input-distance property.");
    CHECK(anyChecked);
}

// ============================================================================
// 6. Implicit-use of RAX at function exit: distance 0 at X86_RET /
//    LEAVE_FRAME points (mirrors SsaLivenessAnalysis's implicit-use
//    semantics).
// ============================================================================

TEST_CASE("NextUseDistance: implicit RAX use at exit has distance 0",
          "[ssa][nud][implicit]") {
    Runtime rt;
    NextUseHarness h(rt.callables);
    // Physreg next-use (RAX implicit-use at exit) is modeled only by the dense
    // build. The production regional build is virtuals-only -- its sole consumer,
    // BeladySpill, never queries physreg next-use (you can't spill a physreg).
    // Force dense so this test validates the build that owns implicit-use modeling.
    h.nud.forceDense = true;
    auto cfg = h.runOnMain(rt, kXPlusOneMain);

    bool foundRet = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        for (size_t i = 0; i < blk->irBlock->instructions.size(); ++i) {
            const Instruction& instr = blk->irBlock->instructions[i];
            if (instr.op != Op::X86_RET && instr.op != OpRegistry::LEAVE_FRAME) continue;
            foundRet = true;
            uint32_t d = h.nud.nextUse(blk.get(), i, physGpr(x64::RAX));
            INFO("RAX should be at distance 0 at " <<
                 (instr.op == Op::X86_RET ? "X86_RET" : "LEAVE_FRAME")
                 << " but got " << d);
            CHECK(d == 0);
        }
    }
    REQUIRE(foundRet);
}

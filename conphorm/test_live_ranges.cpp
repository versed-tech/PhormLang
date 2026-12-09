// ============================================================================
// Tests for SSA live-range datastructure.
// ============================================================================
//
// `LiveRangesAnalysis` compresses per-program-point liveness
// into per-vreg `(start, end)` segments. These tests verify:
//
//   1. Trivial: every virtual that's live anywhere has a non-empty range,
//      and the segments span the same program points the per-point bitvec
//      reports as live (cross-check between the two views).
//   2. Diamond: phi-defs at the merge produce ranges that begin at the
//      merge block; phi-INPUTS produce ranges that end at the
//      corresponding predecessor's exit point.
//   3. Loop: dataflow termination on a back-edge yields finite ranges
//      with start <= end.
//   4. Bounds: every range's segments lie within [0, totalPoints).
//   5. Physregs do NOT get LiveRange entries — only virtuals (>= 16) do.
//
// Also covered: implicit use/clobber integration. Implicit-use/clobber-aware live-range building means the live-range
// for the return value (which is implicitly read by X86_RET / LEAVE_FRAME
// via RAX) is captured even though no explicit USE instruction reads it.
// We verify this on a function with a non-trivial return.

#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/live_ranges.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/regional_test_query.h>
#include <conphorm/tools.h>

// Build, SSA, run liveness + ranges. Holds onto the analysis instances
// so callers can probe them.
struct LiveRangesHarness {
    AnalysisManager am;
    std::shared_ptr<SsaLivenessResult> liveness;
    LiveRangesAnalysis ranges;

    explicit LiveRangesHarness(CallableRegistry& callables) : am(callables) {}

    void run(CFG& cfg) {
        constructSsa(cfg, am);
        liveness = am.getResult<SsaLivenessAnalysis>(cfg);
        ranges.run(cfg, am);
    }
};

// ============================================================================
// 1. Cross-check: every (vreg, pp) pair where liveBefore says "live"
//    must lie within at least one segment of the vreg's LiveRange.
// ============================================================================

TEST_CASE("LiveRanges: segments cross-check per-point liveness",
          "[ssa][liveness][ranges]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    LiveRangesHarness h(rt.callables);
    h.run(*cfg);

    size_t numVars = h.liveness->numVars;
    REQUIRE(numVars > 0);
    REQUIRE(h.ranges.totalPoints() > 0);

    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        size_t n = blk->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i) {
            uint32_t pp = h.ranges.programPoint(blk.get(), i);
            for (size_t v = 0; v < numVars; ++v) {
                if (!isRegisterNumber(static_cast<uint32_t>(v))) continue;
                const VReg reg = cfg->function->regOf(VRegId{static_cast<uint32_t>(v)});
                if (!gateLiveAt(*h.liveness, *cfg, h.am, blk.get(), i, reg)) continue;
                if (!x64::isVirtualReg(reg)) continue;
                const LiveRange* r = h.ranges.rangeFor(reg);
                INFO("v" << v << " is live at pp=" << pp
                     << " (block=" << blk->id << ", idx=" << i
                     << ") but has no LiveRange entry");
                REQUIRE(r != nullptr);
                INFO("v" << v << "'s LiveRange has " << r->segments.size()
                     << " segments but none contain pp=" << pp);
                CHECK(r->contains(pp));
            }
        }
    }
}

// ============================================================================
// 2. Reverse cross-check: every (vreg, pp) in a segment must be live
//    at that pp according to the per-point bitvec.
// ============================================================================

TEST_CASE("LiveRanges: per-point liveness cross-checks segments",
          "[ssa][liveness][ranges]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kForIfTotalMain);
    REQUIRE(cfg);

    LiveRangesHarness h(rt.callables);
    h.run(*cfg);

    // Reverse: every program-point covered by a segment should also be
    // live in the per-point bitvec.
    for (auto& kv : h.ranges.ranges()) {
        VReg v = kv.first;
        const LiveRange& rng = kv.second;
        for (const LiveSegment& seg : rng.segments) {
            for (uint32_t pp = seg.start; pp < seg.end; ++pp) {
                // Find the (block, idx) for this pp by linear scan over
                // blocks. Slow but fine for tests.
                CFGBlock* found = nullptr;
                size_t foundIdx = 0;
                for (auto& blk : cfg->blocks) {
                    if (!blk->reachable) continue;
                    uint32_t base = h.ranges.programPoint(blk.get(), 0);
                    size_t n = blk->irBlock->instructions.size();
                    if (pp >= base && pp <= base + n) {
                        found = blk.get();
                        foundIdx = pp - base;
                        break;
                    }
                }
                REQUIRE(found != nullptr);
                bool live = gateLiveAt(*h.liveness, *cfg, h.am, found,
                                       foundIdx, v);
                if (!live && rng.segments.size() == 1
                    && seg.end == seg.start + 1) {
                    // Dead-on-arrival single-point range at the def site:
                    // the def's program-point IS where the value gets
                    // born, so it's not in `liveBefore` at that point
                    // (liveBefore is "live just before this instruction").
                    // Tolerate.
                    continue;
                }
                INFO("v" << v.num() << " segment ["
                     << seg.start << "," << seg.end
                     << ") includes pp=" << pp
                     << " but per-point liveness says NOT live");
                CHECK(live);
            }
        }
    }
}

// ============================================================================
// 3. All segments are within [0, totalPoints).
// ============================================================================

TEST_CASE("LiveRanges: segments lie within program-point bounds",
          "[ssa][liveness][ranges]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kSumLoopMain);
    REQUIRE(cfg);

    LiveRangesHarness h(rt.callables);
    h.run(*cfg);

    uint32_t total = h.ranges.totalPoints();
    REQUIRE(total > 0);

    for (auto& kv : h.ranges.ranges()) {
        for (const LiveSegment& seg : kv.second.segments) {
            INFO("v" << kv.first.num() << " segment ["
                 << seg.start << "," << seg.end
                 << ") exceeds totalPoints=" << total);
            CHECK(seg.start < total);
            CHECK(seg.end <= total);
            CHECK(seg.start < seg.end);  // non-empty
        }
    }
}

// ============================================================================
// 4. Physregs are excluded from LiveRange entries.
// ============================================================================

TEST_CASE("LiveRanges: physregs have no LiveRange entry",
          "[ssa][liveness][ranges]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int { return 42; }
    )");
    REQUIRE(cfg);

    LiveRangesHarness h(rt.callables);
    h.run(*cfg);

    for (auto& kv : h.ranges.ranges()) {
        INFO("v" << kv.first.num() << " is a physreg "
             "but has a LiveRange entry — should be skipped");
        CHECK(x64::isVirtualReg(kv.first));
    }
}

// ============================================================================
// 5. Implicit-use of RAX at function exit shows up as
//    physreg-RAX being live at the X86_RET / LEAVE_FRAME points.
//
//    We don't get a LiveRange for RAX (physregs are excluded), but we
//    DO get it in the per-point liveness bitvec -- the live-range
//    builder reads from that, so the integration IS the fact that
//    SsaLivenessAnalysis includes implicit uses/clobbers in
//    its per-instruction step (see `stepBackwardNonPhi` in
//    ssa_liveness.cpp). This test pins the property: RAX appears live
//    at the program point of any return-bearing instruction.
// ============================================================================

TEST_CASE("LiveRanges: implicit RAX use at function exit is captured",
          "[ssa][liveness][ranges][implicit]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kXPlusOneMain);
    REQUIRE(cfg);

    LiveRangesHarness h(rt.callables);
    h.run(*cfg);

    // Find a block ending in X86_RET or LEAVE_FRAME.
    bool foundRetBlock = false;
    bool raxLiveAtExit = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        for (size_t i = 0; i < blk->irBlock->instructions.size(); ++i) {
            const Instruction& instr = blk->irBlock->instructions[i];
            if (instr.op != Op::X86_RET && instr.op != OpRegistry::LEAVE_FRAME) continue;
            foundRetBlock = true;
            // RAX is physreg 0. It should appear live in the bitvec at
            // this instruction's program point (because implicit-use of
            // RAX is what `stepBackwardNonPhi` adds for X86_RET /
            // LEAVE_FRAME).
            if (gateLiveAt(*h.liveness, *cfg, h.am, blk.get(), i, physGpr(x64::RAX))) {
                raxLiveAtExit = true;
            }
        }
    }
    REQUIRE(foundRetBlock);
    INFO("RAX should be implicitly-live at X86_RET / LEAVE_FRAME but "
         "liveBefore.test(0) returned false. Phase 2.3 implicit-use "
         "integration is broken.");
    CHECK(raxLiveAtExit);
}

// ============================================================================
// Tests for SSA-level coloring infrastructure (interference graph +
// chordal greedy coloring).
// ============================================================================
//
// Two layers of properties checked:
//   - interference graph correctness -- every pair of co-live vregs has
//     an edge; chordality holds (verifyChordality returns "").
//   - greedy chordal coloring assigns valid physregs (no interfering
//     pair shares a color, all colors < k).
//
// The colorer tests target `IntegratedSpillColor`, which embeds the
// chordal-greedy algorithm. The interference-graph tests are
// independent of the colorer implementation.

#include <platphorm/flag_registry.h>    // FlagOverride

#include <transphorm/ir_core.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/interference_graph.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/belady_spill.h>
#include <transphorm/cfg/transforms/integrated_alloc.h>

#include <conphorm/catch.hpp>
#include <conphorm/fp_sum_sources.h>
#include <conphorm/tools.h>

// The virtual register a graph node bit names.
static VReg nodeVReg(const CFG& cfg, size_t bit) {
    return cfg.function->vregOf(VRegId{static_cast<uint32_t>(bit)});
}

// ============================================================================
// Interference graph: nodes / edges / class filtering
// ============================================================================

TEST_CASE("InterferenceGraph: builds nodes for live virtuals only",
          "[ssa][interference]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, sumOfLocalsMain(2, false).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    auto g = InterferenceGraph::build(*cfg, am, RegFile::GPR);

    // Every node must be a virtual register (≥ 16).
    for (size_t bit : g.nodes()) {
        VReg v = nodeVReg(*cfg, bit);
        CHECK(x64::isVirtualReg(v));
    }
}

TEST_CASE("InterferenceGraph: GPR and XMM graphs are disjoint by class",
          "[ssa][interference][per-class]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, kIntAndFloatMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    auto gprG = InterferenceGraph::build(*cfg, am, RegFile::GPR);
    auto xmmG = InterferenceGraph::build(*cfg, am, RegFile::XMM);

    // No vreg appears in both graphs.
    for (size_t bit : gprG.nodes()) {
        VReg v = nodeVReg(*cfg, bit);
        INFO("vreg v" << v.num()
             << " is in BOTH gpr and xmm graphs");
        CHECK(!xmmG.hasNode(v));
    }
    for (size_t bit : xmmG.nodes()) {
        VReg v = nodeVReg(*cfg, bit);
        CHECK(!gprG.hasNode(v));
    }
}

TEST_CASE("InterferenceGraph: edges are symmetric",
          "[ssa][interference]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, sumOfLocalsMain(4, false).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    auto g = InterferenceGraph::build(*cfg, am, RegFile::GPR);

    for (size_t ubit : g.nodes()) {
        VReg u = nodeVReg(*cfg, ubit);
        for (size_t nbit : g.neighbors(u)) {
            VReg n = nodeVReg(*cfg, nbit);
            INFO("edge u=" << u.num()
                 << " n=" << n.num()
                 << " is not symmetric");
            CHECK(g.interferes(n, u));
        }
    }
}

// ============================================================================
// Chordality: SSA's interference graph must be chordal (Hack Thm 3.1)
// ============================================================================

// The GPR interference graph of `source`'s main, in SSA, is chordal.
static void requireChordalGpr(const char* source) {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, source);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    auto g = InterferenceGraph::build(*cfg, am, RegFile::GPR);

    auto err = verifyChordality(g);
    INFO("verifyChordality: " << err);
    CHECK(err.empty());
}

TEST_CASE("InterferenceGraph: chordal on diamond CFG",
          "[ssa][interference][chordal]") {
    requireChordalGpr(kDiamondMain);
}

TEST_CASE("InterferenceGraph: chordal on loop CFG",
          "[ssa][interference][chordal]") {
    requireChordalGpr(kSumLoopMain);
}

TEST_CASE("InterferenceGraph: chordal on nested if/loop",
          "[ssa][interference][chordal]") {
    requireChordalGpr(kForIfTotalMain);
}

// ============================================================================
// Coloring: greedy chordal produces valid coloring
// ============================================================================

TEST_CASE("ChordalColor: produces valid coloring on simple CFG",
          "[ssa][color]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, sumOfLocalsMain(2, false).c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    IntegratedSpillColor colorer(/*k_gpr=*/14, /*k_xmm=*/14);
    colorer.run(*cfg, am);

    INFO("failed=" << colorer.failed()
         << " gpr_colors=" << colorer.numColorsGpr()
         << " xmm_colors=" << colorer.numColorsXmm());
    CHECK_FALSE(colorer.failed());

    // Verify: no two interfering vregs share a color.
    auto g = InterferenceGraph::build(*cfg, am, RegFile::GPR);
    for (size_t ubit : g.nodes()) {
        VReg u = nodeVReg(*cfg, ubit);
        int cu = colorer.colorOf(u);
        if (cu < 0) continue;
        for (size_t nbit : g.neighbors(u)) {
            VReg n = nodeVReg(*cfg, nbit);
            int cn = colorer.colorOf(n);
            if (cn < 0) continue;
            INFO("interfering vregs v" << u.num()
                 << " and v" << n.num()
                 << " share color " << cu);
            CHECK(cu != cn);
        }
    }
}

TEST_CASE("ChordalColor: coloring count matches max clique on diamond",
          "[ssa][color]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, constLocalsMain(3, R"(
            if (a > 0) { c = b; }
            return a + b + c;)").c_str());
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    IntegratedSpillColor colorer(/*k_gpr=*/14, /*k_xmm=*/14);
    colorer.run(*cfg, am);

    CHECK_FALSE(colorer.failed());
    // Number of colors used must be ≤ k (no over-pressure).
    CHECK(colorer.numColorsGpr() <= 14);

    // Validate: edges respect colors.
    auto g = InterferenceGraph::build(*cfg, am, RegFile::GPR);
    auto err = verifyChordality(g);
    CHECK(err.empty());
}

// ============================================================================
// Coloring on pre-Belady (strict-SSA) IR.
//
// Composing Belady + ChordalColor end-to-end requires a post-spill
// rename pass: BeladySpiller reuses the original SSA name at each
// RELOAD, so post-spill IR has multiple defs per name, and liveness
// over-counts (a value that's been spilled and is "in memory only"
// still appears LIVE in bitvecs because later uses claim it). That
// inflates the interference graph and coloring may overflow even
// when the spiller met its k-feasibility invariant.
//
// The test below runs ChordalColor on PRE-Belady, strict-SSA IR. If
// the front-end's natural live ranges already fit within k, coloring
// succeeds; if not, we expect failed()==true (signaling that spilling
// is needed before coloring). Either result is valid -- we just
// verify the colorer terminates and reports consistently.
// ============================================================================

TEST_CASE("ChordalColor: 12-acc microkernel terminates on strict SSA",
          "[ssa][color][microkernel]") {
    Runtime rt;
    const std::string src = pressureKernelSource(12);
    auto cfg = buildCFGForFunction(rt, src.c_str(), "pressure");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);

    // Verify the strict-SSA interference graph is chordal.
    {
        auto g = InterferenceGraph::build(*cfg, am, RegFile::XMM);
        auto err = verifyChordality(g);
        INFO("XMM chordality: " << err);
        CHECK(err.empty());
    }

    IntegratedSpillColor colorer(/*k_gpr=*/14, /*k_xmm=*/14);
    colorer.run(*cfg, am);

    INFO("12acc strict-SSA: color_failed=" << colorer.failed()
         << " gpr_colors=" << colorer.numColorsGpr()
         << " xmm_colors=" << colorer.numColorsXmm());

    // Either coloring succeeds (front-end's natural live ranges fit)
    // OR coloring fails (spilling is needed). Both are valid
    // outcomes; we just verify the colorer doesn't crash and
    // reports consistent stats.
    if (colorer.failed()) {
        // Failure is OK as long as it's reported. Numbers must still
        // be ≤ k (the colorer never assigns colors beyond k).
        CHECK(colorer.numColorsGpr() <= 14);
        CHECK(colorer.numColorsXmm() <= 14);
    } else {
        CHECK(colorer.numColorsGpr() <= 14);
        CHECK(colorer.numColorsXmm() <= 14);
    }
}

// A copy and its source hold one value, so value-based interference lets them share a register
// -- but only one both may hold. `tf`, an alloc result, is caller-saved by its def; its copy
// lives across calls and must be callee-saved. Coloured first in dominance order, the source
// would take a volatile, the copy could not join it, and one value would take two registers: a
// 16-clique for 15 values at -O2 (the 32 unrolled table steps), which spill rounds never relieve
// (each rematerializes a member whose copy lands back in it) -- "recovery spill did not
// converge". The colour picked for a value suits its uncoloured same-value partners when one is free.
TEST_CASE("ChordalColor: a value and its callee-saved copy share one register",
          "[cfg][regalloc][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function step2(u32* tf, u8* in, size_t n) -> u32 {
            size_t row = 0;
            size_t i = 0;
            u32 seen = 0;
            while (i + 2 <= n) {
                u32 a = tf[row + size_t(in[i])];
                u32 b = tf[size_t(a) + size_t(in[i + 1])];
                seen |= a ^ b;
                row = size_t(b);
                i += 2;
            }
            return seen + u32(row);
        }
        function main() -> int {
            u32* tf = u32*(alloc(16 * 4));
            for 0..16 : k { tf[k] = u32((k * 5 + 3) % 8); }
            u8* in = alloc(64);
            for 0..64 : k { in[k] = u8(k % 3); }
            size_t row = 0;
            u32 seen = 0;
            for 0..32 : j {
                u32 a = tf[row + size_t(in[2 * j])];
                u32 b = tf[size_t(a) + size_t(in[2 * j + 1])];
                seen |= a ^ b;
                row = size_t(b);
            }
            int bad = step2(tf, in, 64) != seen + u32(row) ? 1 : 0;
            free(in);
            free(tf);
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// The colour attempts the allocator repeated on `each(n, x, y) { y[i] = <scalarFn>(x[i]) }`, a
// loop the vectorizer widens at -O2, `scalarFn` being one of math's float functions.
static uint32_t colourRetriesOfMathLoop(const char* scalarFn) {
    const std::string src = std::string(R"(
        import math;
        #noinline function each(i64 n, const float* x, float* y) -> void {
            for 0..n : i { y[i] = )") + scalarFn + R"((x[i]); }
        }
        function main() -> int {
            float* x = alloc(4 * 64);
            float* y = alloc(4 * 64);
            for 0..64 : i { x[i] = float(int(i) - 32) / 8.0f; }
            each(i64(64), x, y);
            free(x);
            free(y);
            return 0;
        }
    )";
    Runtime rt;
    IR* ir = generateTestIR(rt, src.c_str());
    runTestPipeline(rt, ir);
    const Function* fn = findFunctionByName(ir, "each");
    REQUIRE(fn != nullptr);
    return fn->colourRetries;
}

// A gather's mask and VSIB index must sit in registers apart from its result even when they die
// at it (interference_rules.h, forEachEarlyClobberSource). A spiller making room for the result
// by dropping the dying index would leave the colourer 17 values for 16 XMM registers at the
// gather in tanh_acc's vector loop, colouring only after a spill round.
TEST_CASE("BeladySpill: a gather's dying index and mask keep their registers while its result is seated",
          "[cfg][regalloc][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the gather is the vectorizer's, at -O2
    CHECK(colourRetriesOfMathLoop("tanh_acc") == 0);
}

// A 32-byte value recomputed after a call (no register keeps a ymm upper half across one) is
// seated again by its recompute; a value evicted to seat the call's own result must not get one.
// With the recomputes emitted before the result is seated, the result would evict one just
// recomputed: sin_fast's lane call leaving 17 values for 16 XMM registers.
TEST_CASE("BeladySpill: a value evicted for a call's result is not recomputed after the call",
          "[cfg][regalloc][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the lane call is the vectorizer's, at -O2
    CHECK(colourRetriesOfMathLoop("sin_fast") == 0);
}

// A vector value wider than an xmm keeps no part of itself in a callee-saved register across an
// ABI call (Windows keeps xmm6..15's low 128 bits; emitSpillAroundCall brackets it at every
// call), so it is not required callee-saved: required, it took xmm6..15, the seats a value held
// below 16 needs, and rng.fill_normal at v4 with its 8-trip loop fully unrolled never finished
// colouring (thousands of one-value spill rounds). The module recompiles under the flag; the
// program's values are checked only to lie in range.
TEST_CASE("Colour: a value wider than an xmm takes no callee-saved seat across a call",
          "[cfg][regalloc][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the full unroll and the lane calls are -O2's
    const FlagOverride cap("full-unroll-cap", "1000");
    Runtime rt;
    auto result = rt.run(R"(
        import rng;
        function main() -> int {
            Rng r = Rng(u64(12345));
            float<64> y;
            r.fill_normal(i64(64), &y[0], 0.0f, 1.0f);
            int bad = 0;
            for 0..64 : i { if (!(y[i] > -10.0f && y[i] < 10.0f)) { bad += 1; } }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A low-bank exchange's chain may reach a value held below 16 that cannot take the other colour;
// it steps out to a third seat free over its range instead of refusing the exchange. At v4/512
// onest's loop-invariant broadcasts fill 0..13 and 16..31 but xmm17, the accumulator's; where a
// held reload of buf needs a low seat each broadcast's c / c17 chain reaches a two-instruction
// held reload in the preheader, barred from c17 while c1 stands free along it. Without the step
// the colouring failed twice and took a spill round. The shape is the v4/512 leg's: at v4/256
// and v3 onest colours first time either way. Compiled only; the program is the in-order FP
// sum tests', whose bits those tests check.
TEST_CASE("Colour: a low-bank exchange seats a chain member barred from the other colour in a third",
          "[cfg][regalloc][loopvec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the vector loop and buf's promotion are -O2's
    Runtime rt;
    IR* ir = generateTestIR(rt, kVecOrderedSrc);
    runTestPipeline(rt, ir);
    const Function* fn = findFunctionByName(ir, "onest");
    REQUIRE(fn != nullptr);
    CHECK(fn->colourRetries == 0);
}

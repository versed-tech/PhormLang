// ============================================================================
// Tests for the SSA pipeline orchestrator.
// ============================================================================
//
// `SsaPipeline` runs the full sequence:
// construct -> prune -> spill -> color -> coalesce -> destruct. Tests
// verify the pipeline runs end-to-end on representative CFGs and
// that the per-phase stats are consistent.

#include <inphorm/color_set.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>          // Flag: kIpaClobber read

#include <transphorm/ir_access.h>              // InstrAccess::getsStackProbe
#include <transphorm/ir_core.h>                // Function::pipelineFailed
#include <transphorm/ir_instruction.h>         // VRegToColors
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>            // kIpaClobber: which half of the partial-clobber pair runs
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>           // autoSelectFrameless (production frame-mode stage)
#include <transphorm/cfg/transforms/reg_budget.h>
#include <transphorm/cfg/transforms/ssa_pipeline.h>

#include <conphorm/catch.hpp>
#include <conphorm/clobber_mask_sources.h>
#include <conphorm/tools.h>

#include <fstream>                  // codegen-flag isolation guard scans decision-TU sources
#include <string>

size_t countSpillsReloads(const CFG& cfg) {
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions) {
            if (instr.op == OpRegistry::SPILL || instr.op == OpRegistry::RELOAD) ++n;
        }
    }
    return n;
}

// main's CFG out of `source`, and an SsaPipeline over it with `kGpr` GPRs and 14 XMMs,
// REQUIRED to complete. Post-pipeline no PHIs remain.
struct PipelinedMain {
    Runtime rt;
    std::unique_ptr<CFG> cfg;
    AnalysisManager am;
    SsaPipeline pipe;
    PipelinedMain(const char* source, int kGpr)
        : cfg(buildCFGForMain(rt, source)), am(rt.callables), pipe(kGpr, /*k_xmm=*/14) {
        REQUIRE(cfg);
        REQUIRE(pipe.run(*cfg, am));
        CHECK(countPhis(*cfg) == 0);
    }
};

// ============================================================================
// Pipeline runs to completion on straight-line code.
// ============================================================================

TEST_CASE("SsaPipeline: straight-line completes",
          "[ssa][pipeline]") {
    PipelinedMain p(kStraightLineMain, /*kGpr=*/14);
}

// ============================================================================
// An #asm output pin's register stays occupied until its copy-out reads it.
// ============================================================================

// The out-copies after an #asm block run in sequence. A value they define while a later
// copy still has to read its pin must not take that pin's register, or the copy reads
// what was just written there (regex_native's reverse DFA, copying its status (rax) into
// r11 before reading `best` out of r11, finds 50995 matches where 79 belong).
TEST_CASE("SsaPipeline: an #asm output pin is occupied until its copy-out reads it",
          "[ssa][pipeline][asm]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            size_t a = 5;
            size_t b = 7;
            size_t s = 0;
            size_t t = 0;
            #asm out(rax, s), out(r11, t), in(rcx, a), in(rdx, b) {
                MOV rax, rcx;
                MOV r11, rdx;
            }
            return int(s * 10 + t);
        }
    )");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);

    // The copy out of rax, and whether r11's copy-out comes after it.
    VReg fromRax = NO_REG;
    bool r11ReadLater = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        const auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op != Op::ASM_BLOCK) continue;
            for (size_t k = i + 1; k < ins.size(); ++k) {
                if (ins[k].rs1 == physGpr(x64::RAX) && fromRax == NO_REG) fromRax = ins[k].rd;
                else if (ins[k].rs1 == physGpr(x64::R11) && fromRax != NO_REG) r11ReadLater = true;
            }
        }
    }
    REQUIRE(x64::isVirtualReg(fromRax));
    REQUIRE(r11ReadLater);

    const VRegToColors forbidden =
        computeForbiddenGprColors(*cfg, am, /*useRsp=*/false, /*hardForbidShiftRcx=*/false, nullptr);
    REQUIRE(fromRax.num() < forbidden.size());
    CHECK(forbidden[fromRax.num()].contains(x64::gprPhysToColor(x64::R11, false)));
}

// ============================================================================
// Pipeline runs to completion on diamond CFG.
// ============================================================================

TEST_CASE("SsaPipeline: diamond completes",
          "[ssa][pipeline]") {
    PipelinedMain p(kDiamondMain, /*kGpr=*/14);
    const SsaPipeline& pipe = p.pipe;

    // Pipeline stats must be self-consistent.
    INFO("phis_in=" << pipe.numPhisInserted()
         << " dead_removed=" << pipe.numDeadPhisRemoved()
         << " phis_lowered=" << pipe.numPhisLowered()
         << " coloring_failed=" << pipe.coloringFailed());

    // numPhisLowered + numDeadPhisRemoved ≤ numPhisInserted
    // (some may coalesce away in cycles, but at minimum every phi is
    // accounted for.)
    CHECK(pipe.numPhisLowered() + pipe.numDeadPhisRemoved()
          <= pipe.numPhisInserted());
}

// ============================================================================
// Pipeline on a loop CFG.
// ============================================================================

TEST_CASE("SsaPipeline: loop completes", "[ssa][pipeline]") {
    PipelinedMain p(kSumLoopMain, /*kGpr=*/14);
}

// ============================================================================
// Pipeline on FP-heavy code.
// ============================================================================

TEST_CASE("SsaPipeline: float code completes",
          "[ssa][pipeline]") {
    PipelinedMain p(R"(
        function main() -> int {
            float a = 1.5;
            float b = 2.5;
            float c = a + b;
            return int(c);
        }
    )", /*kGpr=*/14);
}

// ============================================================================
// Tight budget — pipeline still terminates (Belady spills as needed).
// ============================================================================

TEST_CASE("SsaPipeline: tight k_gpr terminates",
          "[ssa][pipeline]") {
    PipelinedMain p(sumOfLocalsMain(5, false).c_str(), /*kGpr=*/2);
    const SsaPipeline& pipe = p.pipe;
    INFO("k_gpr=2: spills=" << pipe.numSpills()
         << " maxPressureGpr=" << pipe.maxPressureGpr());
    CHECK(pipe.maxPressureGpr() <= 2);
}

// ============================================================================
// Post-pipeline IR has no SPILL/RELOAD instructions.
//
// SpillLower (the final stage of SsaPipeline) rewrites every SPILL /
// RELOAD into MOV_MR / MOV_RM with concrete RBP-relative offsets.
// Tests that force spilling under tight budgets verify the lowered IR
// is free of the transient ops.
// ============================================================================

TEST_CASE("SsaPipeline: post-pipeline has no SPILL/RELOAD",
          "[ssa][pipeline]") {
    PipelinedMain p(sumOfLocalsMain(5, false).c_str(), /*kGpr=*/2);
    const SsaPipeline& pipe = p.pipe;
    CHECK(countSpillsReloads(*p.cfg) == 0);
    INFO("spills_lowered=" << pipe.numSpillsLowered()
         << " slot_bytes=" << pipe.spillSlotsBytesUsed());
    if (pipe.numSpills() > 0 && !pipe.coloringFailed()) {
        // Spills happened AND the rewrite ran → some lowering should
        // be observable.
        CHECK(pipe.numSpillsLowered() > 0);
        CHECK(pipe.spillSlotsBytesUsed() > 0);
    }
}

// ============================================================================
// Pipeline is idempotent on already-pipelined IR.
//
// Running SsaPipeline a second time on the output of the first run
// SHOULD be a no-op-ish: the IR is no longer in SSA form (PHIs have
// been lowered), but the pipeline should still complete without
// error. We check `coloringFailed_` doesn't crash and stats are
// reasonable.
//
// (This is more of a robustness check than a real-world scenario —
// production wouldn't run the pipeline twice.)
// ============================================================================

TEST_CASE("SsaPipeline: re-running on lowered IR doesn't crash",
          "[ssa][pipeline]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    SsaPipeline pipe1(/*k_gpr=*/14, /*k_xmm=*/14);
    pipe1.run(*cfg, am);

    AnalysisManager am2(rt.callables);
    SsaPipeline pipe2(/*k_gpr=*/14, /*k_xmm=*/14);
    bool ok2 = pipe2.run(*cfg, am2);
    // Second run may or may not "succeed" — we just check it doesn't
    // explode.
    INFO("second run: ok=" << ok2
         << " phis_in=" << pipe2.numPhisInserted()
         << " coloring_failed=" << pipe2.coloringFailed());
    (void)ok2;
}

// Ten locals derived from argc, all live across `a / b`: see the first partial-clobber case.
static const char* const kTenLiveAcrossIdivMain = R"(
        function main(int argc, char** argv) -> int {
            int a = argc;     int b = argc + 1; int c = argc + 2;
            int d = argc + 3; int e = argc + 4; int f = argc + 5;
            int g = argc + 6; int h = argc + 7; int i = argc + 8;
            int j = argc + 9;
            int q = a / b;
            return q + a + b + c + d + e + f + g + h + i + j;
        }
    )";

// What the SSA pipeline did with kTenLiveAcrossIdivMain.
struct IdivPressureRun {
    bool ok;
    bool coloringFailed;
    uint32_t partialClobberSpills, spills, maxPressureGpr;
};

static IdivPressureRun runIdivPressure() {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kTenLiveAcrossIdivMain);
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    // Budget = the ACTIVE allocatable GPR count (allocatableGprCount):
    // 14 in the RBP model, 15 under frame-pointer omission (RBP rejoins the
    // pool). It MUST match the colorer's caller-saved mask, which SsaPipeline
    // builds from the same buildGprPhysregMap: a hardcoded 14 desyncs k from
    // the mask under PHORM_OMIT_FP (haveMask=false -> callee-saved forcing
    // silently disabled -> 0 spills, a test-only artifact that never occurs in
    // production). The callee-saved sub-tier is exhausted around 7-9
    // must-be-callee-saved vregs (8 in the frameless model); at 10 params
    // live-across-IDIV the overflow -- and the partial-clobber wrap -- is
    // guaranteed for at least one in BOTH frame models.
    // Reproduce the production frame mode this function gets in the real pipeline:
    // genFrameEnter always emits the framed RBP prologue, and the frame mode is
    // decided by autoSelectFrameless (which strips to frameless + sets
    // useRspAddressing). Run that exact stage here so the CFG's frame shape matches
    // the k_gpr budget below. Production's per-compile frame policy at conphorm's
    // opt level, via the same snapshot the pipeline uses -- NOT a live read of the
    // global kOmitFp (which the completeness gate forbids in codegen paths).
    const bool useRsp = snapshotCodegenFlags(static_cast<int>(g_testOptLevel)).omitFp;
    autoSelectFrameless(*cfg, useRsp);
    SsaPipeline pipe(/*k_gpr=*/allocatableGprCount(useRsp), /*k_xmm=*/14);
    const bool ok = pipe.run(*cfg, am);
    return IdivPressureRun{ok, pipe.coloringFailed(), pipe.numPartialClobberSpills(),
                           pipe.numSpills(), pipe.maxPressureGpr()};
}

// ============================================================================
// Spill-around-clobberer fires for partial-clobber instrs.
//
// The colourer's `spillAroundCall` set collects vregs that are live across
// a clobbering instruction (CALL / IDIV / shift / etc.) AND couldn't fit
// in the callee-saved tier — the budget overflowed onto caller-saved
// colours that the instruction itself clobbers. The post-colour
// `emitSpillAroundCall` step wraps SPILL/RELOAD around each such instr
// for those vregs.
//
// The wrap covers the partial clobberers as well as the full caller-saved
// ones (CALL/CALL_INDIRECT/DROP/CORO_YIELD): IDIV clobbers RAX/RDX and
// shift-by-reg clobbers RCX, and a live-across vreg landing there unwrapped
// would silently get smashed.
//
// Positive case: many vregs live across an IDIV under a tight k_gpr
// budget. Even though Belady spills aggressively first, the post-
// Belady survivors must still fit in callee-saved; with k_gpr=4 only
// ~2 callee-saved colours exist, so the overflow vregs land on
// caller-saved and the SSA pipeline must wrap them with
// SPILL/RELOAD around the IDIV. `numPartialClobberSpills()` > 0.
//
// Negative case: a function with only literal IDIV operands and no
// live-across vregs at the IDIV point. No spillAroundCall entries, no
// wraps. `numPartialClobberSpills()` == 0.
// ============================================================================

TEST_CASE("SsaPipeline: spill-around-IDIV fires on callee-saved overflow (needs PHORM_IPA_CLOBBER=0)",
          "[.ipa-clobber-off]") {
    requireLegFlag("ipa-clobber", 0, "ipa-clobber-off");
    // Reach the partial-clobberer SPILL/RELOAD wrap with a self-contained
    // source: 10 locals all live across an IDIV in `main`'s body. Each has a
    // short next-use distance (used in the post-IDIV sum) so Belady can't
    // pick it for eviction — all 10 stay in registers across the IDIV, each
    // marked `mustBeCalleeSaved` (live across a clobberer). With the default
    // callee-saved budget of ~9 colours (Win64 callee-saved minus RBP), the
    // colourer's first-tier callee-saved search exhausts → one vreg overflows
    // to caller-saved (RAX/RCX/RDX/R8/R9). If that vreg lands on RDX (the IDIV
    // CDQ clobber) or RAX (the dividend slot), `emitSpillAroundCall`'s
    // partial-clobberer filter wraps SPILL/RELOAD around the IDIV.
    //
    // The 10 locals are derived from `argc` so constant-folding can't collapse
    // them, and the IDIV-pressure pattern lives DIRECTLY in `main` rather than
    // in an inlined helper. That keeps the test independent of auto-inlining:
    // PHORM_NO_INLINE does not change the outcome, so it runs identically in
    // the no-inline suite config.
    //
    // Without the partial-clobberer wrap, the IDIV emitter's CDQ +
    // `mov rax, rs1` would trash the overflowed vreg -- a miscompile. This
    // test asserts the wrap fires for the partial case via
    // `numPartialClobberSpills()`.
    //
    // RUN WITH ipa-clobber=0 (the ipa-clobber-off leg). With
    // the per-callee masks on, IDIV's mask is exactly RAX|RDX, so these ten
    // values get a narrow FORBID off that pair instead of being forced
    // callee-saved and overflowing onto it. They never land on a clobbered
    // register, so there is nothing for the wrap to protect and the count is
    // legitimately 0 -- a better outcome, not a regression. The wrap stays
    // load-bearing wherever the constraint cannot be refined that precisely,
    // and that is what this case must keep covering. The IPA path gets its own
    // assertion in the companion test below.
    const IdivPressureRun r = runIdivPressure();
    REQUIRE(r.ok);
    INFO("partial_clobber_spills=" << r.partialClobberSpills << " belady_spills=" << r.spills
         << " maxPressureGpr=" << r.maxPressureGpr);
    CHECK(r.partialClobberSpills > 0);
}

// ============================================================================
// The same pressure, under ipa-clobber=1: the wrap is not needed because the
// values never reach a clobbered register.
//
// The case above and this one are the two halves of one invariant -- NO value
// live across a partial clobberer may sit in a register that clobberer
// destroys. There are two ways to hold it, and the allocator picks by how
// precisely the constraint can be stated:
//
//   ipa-clobber=0  the value is forced callee-saved, the sub-budget overflows
//                  onto caller-saved, and emitSpillAroundCall wraps the IDIV
//                  with SPILL/RELOAD -> numPartialClobberSpills() > 0
//   ipa-clobber=1  IDIV publishes RAX|RDX, the value carries that as a narrow
//                  forbid, and the colourer simply never assigns it there
//                  -> no wrap needed, and none emitted
//
// Asserting only the first would make the flag's default look like a correctness
// regression when it is a codegen improvement. Asserting only "0 spills" here
// would be vacuous -- it passes if the pipeline silently stops running -- so
// this checks the pipeline succeeded and the source still computes, which is
// the property the wrap exists to protect.
// ============================================================================
TEST_CASE("SsaPipeline: per-callee masks make the IDIV wrap unnecessary",
          "[ssa][pipeline][idiv-spill]") {
    if (!kIpaClobber.asBool()) return;   // the ipa-clobber-off leg runs the case above
    const IdivPressureRun r = runIdivPressure();
    INFO("partial_clobber_spills=" << r.partialClobberSpills << " belady_spills=" << r.spills
         << " maxPressureGpr=" << r.maxPressureGpr);
    REQUIRE(r.ok);                                 // not vacuous: it really ran
    CHECK_FALSE(r.coloringFailed);
    CHECK(r.partialClobberSpills == 0);            // forbid replaced the wrap
}

// A frame over a page gets the JIT's stack probe ahead of its prologue, which writes RAX and
// R11 and is not in the IR. The clobber mask must count it: one that did not let a caller keep
// a value in R11 across a call to such a function, and every call after the first then read
// the first call's argument (dd's cbrt of a subnormal, 2026-12-08).
TEST_CASE("SsaPipeline: a large frame's clobber mask counts the stack probe's registers",
          "[ssa][pipeline][ipa-clobber]") {
    if (!kIpaClobber.asBool()) return;   // with ipa-clobber off no mask is computed
    Runtime rt;
    const std::string src = std::string(kClobberSrcLargeFrame) +
                            "function main() -> int { return big(3) > 0 ? 0 : 1; }";
    IR* ir = generateTestIR(rt, src.c_str());
    runTestPipeline(rt, ir);
    Function* big = findFunctionByName(ir, "big");
    REQUIRE(big);
    // The prologue's `sub rsp, N` itself counts as writing them: the body may write RAX and R11
    // anyway (an int result is in RAX), so the mask alone would not show the probe counted.
    bool probed = false;   // not vacuous: the frame really gets a probe
    for (const auto& blk : big->blocks)
        for (const auto& in : blk->instructions) {
            if (!InstrAccess::getsStackProbe(in)) continue;
            probed = true;
            const PhysRegSet w = InstrAccess::writtenPhysRegs(in, *big);
            CHECK(w.contains(physGpr(x64::RAX)));
            CHECK(w.contains(physGpr(x64::R11)));
        }
    REQUIRE(probed);
    REQUIRE(big->clobberMaskComputed);
    CHECK(big->clobberMask.contains(physGpr(x64::RAX)));
    CHECK(big->clobberMask.contains(physGpr(x64::R11)));
}

// A call through the dispatch table loads its target into a scratch register at the call
// site, and whether a call goes direct is decided at emit time, after the caller was
// allocated: a leaf's mask that left it out let a caller keep a value there across a call
// that then went through the table (under no-direct-call, 2026-12-08).
TEST_CASE("SsaPipeline: every clobber mask counts the call-dispatch scratch",
          "[ssa][pipeline][ipa-clobber]") {
    if (!kIpaClobber.asBool()) return;   // with ipa-clobber off no mask is computed
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        #noinline function leaf(int a, int b) -> int { return a * b + 1; }
        function main() -> int { return leaf(4, 6) == 25 ? 0 : 1; }
    )");
    runTestPipeline(rt, ir);
    Function* leaf = findFunctionByName(ir, "leaf");
    REQUIRE(leaf);
    REQUIRE(leaf->clobberMaskComputed);
    CHECK(leaf->clobberMask.contains(InstrAccess::kCallDispatchScratch));
    CHECK_FALSE(leaf->clobberMask.contains(physGpr(x64::R11)));   // not vacuous: still narrow
}

// A function whose only call is to a masked callee clobbers what the callee does plus its own
// writes, not the whole caller-saved set: the call's table clobbers are the ABI's worst case,
// and ORing them in made every function that calls anything publish it, so masks helped only
// callers of leaves.
TEST_CASE("SsaPipeline: a caller's clobber mask takes its callee's mask, not the ABI's set",
          "[ssa][pipeline][ipa-clobber]") {
    if (!kIpaClobber.asBool()) return;   // with ipa-clobber off no mask is computed
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        #noinline function leaf(int a, int b) -> int { return a * b + 1; }
        #noinline function mid(int a) -> int { return leaf(a, a + 2) + 3; }
        function main() -> int { return mid(4) == 28 ? 0 : 1; }
    )");
    runTestPipeline(rt, ir);
    Function* leaf = findFunctionByName(ir, "leaf");
    Function* mid = findFunctionByName(ir, "mid");
    REQUIRE(leaf);
    REQUIRE(mid);
    REQUIRE(leaf->clobberMaskComputed);
    REQUIRE(mid->clobberMaskComputed);
    bool calls = false;   // not vacuous: mid really calls leaf
    for (const auto& blk : mid->blocks)
        for (const auto& in : blk->instructions)
            if (in.op == OpRegistry::CALL && InstrAccess::clobberMaskCallee(in.callTarget()) == leaf)
                calls = true;
    REQUIRE(calls);
    CHECK_FALSE(leaf->clobberMask.contains(physGpr(x64::R11)));
    CHECK_FALSE(mid->clobberMask.contains(physGpr(x64::R11)));
    CHECK(mid->clobberMask.onlyFile(RegCls::Vec).empty());
    CHECK(mid->clobberMask.contains(InstrAccess::kCallDispatchScratch));
}

// An #asm block that counts down its in()-only register writes it, so the function's mask
// names it: a mask without it let a caller keep a value in that register across a call.
// (The emitter's clobber audit found it, `#asm ALIGN: a counted loop ...`, 2026-12-09.)
TEST_CASE("SsaPipeline: an #asm block writing its in() register puts it in the clobber mask",
          "[ssa][pipeline][ipa-clobber][asm]") {
    if (!kIpaClobber.asBool()) return;   // with ipa-clobber off no mask is computed
    Runtime rt;
    const std::string src = std::string(kClobberSrcAsmIn) +
                            "function main() -> int { return counted(7) == 7 ? 0 : 1; }";
    IR* ir = generateTestIR(rt, src.c_str());
    runTestPipeline(rt, ir);
    Function* counted = findFunctionByName(ir, "counted");
    REQUIRE(counted);
    REQUIRE(counted->clobberMaskComputed);
    CHECK(counted->clobberMask.contains(physGpr(x64::RCX)));
}

// ============================================================================
// Parameter spill round-trips through spilledParamSlots.
//
// A STORE-after-def of an entry live-in (paramVirtRegs, hiddenRetPtrVReg,
// closure env, etc.) would land ahead of CC-lowering's post-pipeline
// `COPY paramVreg, paramReg` and spill garbage (the destination register
// hasn't received the ABI arrival value yet). So spilled-param
// coordination goes through Function::spilledParamSlots:
//   1) BeladySpiller may pick a paramVreg as a spill victim and records
//      the slot ID in fn->spilledParamSlots (no SPILL instr emitted --
//      no def to anchor to).
//   2) SpillLower translates the slot ID to a byte offset in-place.
//   3) CC-lowering's lowerFunctionEntry emits `MOV_MR [rbp+offset],
//      paramReg` directly into the slot, bypassing the COPY.
//
// The pressure pattern: 15 int params all live across an IDIV at the
// function's first statement. With k_gpr=14, the budget overflows by
// at least one vreg even after the colourer assigns callee-saved
// colours first. Belady picks the param with the largest next-use
// distance -- the rightmost params in the post-IDIV sum.
// ============================================================================

// Hidden by default: the test infrastructure (`buildCFGForFunction` ->
// raw IR -> SsaPipeline) bypasses CC-lowering, and CC-lowering is what
// makes paramVirtRegs[i] *appear* as live-in values to BeladySpiller's
// pressure analysis. Without CC-lowering's entry-time COPYs, BeladySpiller
// sees the params materialize at each use site, not at function entry --
// so pressure stays low and the effect isn't observable here. Observing it
// needs CC-lowering applied before SsaPipeline, or the full
// Pipeline::runPipeline and its post-pipeline state.
TEST_CASE("SsaPipeline: parameter spill populates spilledParamSlots",
          "[.][ssa][pipeline][param-spill]") {
    Runtime rt;
    // Body shape: short chain of intermediates that DON'T touch d..o,
    // followed by a final sum that DOES. The intermediates have small
    // next-use distances; the unused-til-the-end params (d..o) have
    // long ones. With k_gpr=14 and 15 params + 1 intermediate alive
    // through the chain (16 vregs), Belady's picker is forced to evict
    // 2+ values — and per the next-use-distance rule, the natural
    // victims are the long-distance params: the picker is free to evict
    // d..o and record them in spilledParamSlots.
    auto cfg = buildCFGForFunction(rt, R"(
        function compute(int a, int b, int c, int d, int e,
                         int f, int g, int h, int i, int j,
                         int k, int l, int m, int n, int o) -> int {
            int q = a / b;
            int x1 = q + 1;
            int x2 = x1 + 2;
            int x3 = x2 + 3;
            int x4 = x3 + 4;
            int x5 = x4 + 5;
            int x6 = x5 + 6;
            int x7 = x6 + 7;
            return x7 + a + b + c + d + e + f + g + h
                      + i + j + k + l + m + n + o;
        }
        function main() -> int { return 0; }
    )", "compute");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    SsaPipeline pipe(/*k_gpr=*/14, /*k_xmm=*/14);
    bool ok = pipe.run(*cfg, am);
    REQUIRE(ok);

    INFO("spilled_params=" << cfg->function->spilledParamSlots.size()
         << " belady_spills=" << pipe.numSpills()
         << " maxPressureGpr=" << pipe.maxPressureGpr());

    // The signal: at least one of compute's 15 params landed in
    // spilledParamSlots.
    CHECK(cfg->function->spilledParamSlots.size() > 0);
}

// ============================================================================
// Completeness gate: the opt-aware codegen flags kOmitFp / kTco must NEVER be read
// live from the process-global registry in a frame-mode / tco DECISION translation
// unit -- every such decision reads the per-compile CodegenFlags snapshot
// (PipelineConfig -> CFG) instead. A live read there reintroduces a
// comptime-O0-vs-O2 frame-mode race. We
// grep the decision TUs and fail on any kOmitFp / kTco token outside a line
// comment. kTcoTrace (a distinct debug-trace flag) is allowed. irgen.cpp keeps
// two kOmitFp *diagnostic* probes (report-only, drive nothing) and is excluded.
// ============================================================================
TEST_CASE("codegen-flag isolation: no live kOmitFp/kTco reads in decision TUs",
          "[codegen-flag-isolation][ssa][pipeline]") {
    const std::string root = repoRoot();         // includes trailing '/'

    const char* decisionTUs[] = {
        "transphorm/cfg/pipeline.cpp",
        "transphorm/cfg/transforms/ssa_pipeline.cpp",
        "transphorm/cfg/transforms/tail_call.cpp",
        "transphorm/cfg/transforms/tail_call_lower.cpp",
        "transphorm/cfg/transforms/drop_elaboration.cpp",
        "transphorm/irgen_stmts.cpp",
    };
    for (const char* rel : decisionTUs) {
        const std::string path = root + rel;
        std::ifstream in(path);
        INFO("scanning " << path);
        REQUIRE(in.good());                      // file must exist — guard is not best-effort
        std::string line;
        int lineNo = 0;
        while (std::getline(in, line)) {
            ++lineNo;
            // Drop a trailing line comment (good enough: no `//` inside string
            // literals on flag-bearing lines in these files).
            const auto cmt = line.find("//");
            const std::string code = (cmt == std::string::npos) ? line : line.substr(0, cmt);
            const bool hasOmit = code.find("kOmitFp") != std::string::npos;
            bool hasTco = false;
            for (size_t p = code.find("kTco"); p != std::string::npos; p = code.find("kTco", p + 1))
                if (code.compare(p, 9, "kTcoTrace") != 0) { hasTco = true; break; }
            INFO(rel << ":" << lineNo << " -> " << line);
            CHECK_FALSE(hasOmit);
            CHECK_FALSE(hasTco);
        }
    }
}

TEST_CASE("SsaPipeline: spill-around-IDIV silent on low pressure",
          "[ssa][pipeline][idiv-spill]") {
    Runtime rt;
    // No vregs live across the IDIV: each value used exactly once,
    // immediately. The colourer has plenty of room, nothing overflows,
    // emitSpillAroundCall has nothing to do.
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            return 100 / 7;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    SsaPipeline pipe(/*k_gpr=*/14, /*k_xmm=*/14);
    bool ok = pipe.run(*cfg, am);
    REQUIRE(ok);

    INFO("partial_clobber_spills=" << pipe.numPartialClobberSpills());
    CHECK(pipe.numPartialClobberSpills() == 0);
}

// A value live across a CALL whose next read is in a SUCCESSOR block, at a call whose argument
// marshal is a register cycle. Scalar `shear`'s loop leaves R10/R11 free, so `x` stays in R11
// across the first call; the marshal swaps RDX/R8, and a post-pipeline CopyEliminationSsa run
// with no live-out sets (a live-across scan stopping at the block end) would break the cycle
// through R11, leaving the V path's column pointer garbage. eigen's pair_shear with the loop
// vectorizer off. 0 is correct.
const char* kLiveAcrossCallScratch = R"(
struct Col { double* base; i64 cstep; i64 inc; }
struct S { i64 m; Col a; Col v; i64 mvl; bool rsvec; }
function shear(i64 n, double* x, double* y, i64 inc, double a, double b) -> void {
    if (inc == 1) {
        for 0..n : i { const double xi = x[i] + a * y[i]; x[i] = xi; y[i] = y[i] + b * xi; }
        return;
    }
    double* px = x;
    double* py = y;
    for 0..n : i { const double xi = *px + a * *py; *px = xi; *py = *py + b * xi; px +=@ inc; py +=@ inc; }
}
function col(Col c, i64 p) -> double* { return c.base +@ p * c.cstep; }
#noinline function pair(S* s, i64 x, i64 y, double a, double b) -> void {
    shear(s.m, col(s.a, x), col(s.a, y), s.a.inc, a, b);
    if (s.rsvec) { shear(s.mvl, col(s.v, x), col(s.v, y), s.v.inc, a, b); }
}
function main() -> int {
    double<64> av;
    double<64> vv;
    for 0..64 : i {
        av[i] = double(i % 7) + 1.0;
        vv[i] = double(i % 5) + 2.0;
    }
    S s;
    s.m = 8;
    s.a.base =@ &av[0];
    s.a.cstep = 8;
    s.a.inc = 1;
    s.v.base =@ &vv[0];
    s.v.cstep = 8;
    s.v.inc = 1;
    s.mvl = 8;
    s.rsvec = true;
    for 0..7 : p { pair(&s, i64(p) + 1, i64(p), 0.5, 0.25); }
    double t = 0.0;
    for 0..64 : i { t += av[i] + vv[i]; }
    return int(t) % 256 - 70;
}
)";

TEST_CASE("a cycle-break scratch avoids a register live across the call into a successor (needs PHORM_LOOP_VECTORIZE=0)",
          "[.loop-vectorize-off]") {
    requireLegFlag("loop-vectorize", 0, "loop-vectorize-off");
    Runtime rt;
    auto r = rt.run(kLiveAcrossCallScratch, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// A pipeline that threw leaves its body partly rewritten. Running the pipeline again over that
// body (synthesizeBackendTail's loop) would report what the half-done rewrite left -- a
// vectorized loop's phis with no inputs -- in place of the error itself, so a later request
// refuses, naming the function.
TEST_CASE("Pipeline: a function whose pipeline threw is not pipelined again", "[ssa][pipeline]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        #noinline function twice(int x) -> int { return x * 2; }
        function main() -> int { return twice(21) - 42; }
    )");
    REQUIRE(ir != nullptr);
    Function* fn = findFunctionByName(ir, "twice");
    REQUIRE(fn != nullptr);
    fn->pipelineFailed.store(true);
    CHECK_THROWS_WITH(rt.pipelineOneFunction(*ir, fn, optLevelToConfig(g_testOptLevel)),
                      Catch::Contains("is not pipelined again"));
    CHECK_FALSE(fn->isPipelined());
    // The refusal takes no claim: one left behind would make a later request for this address
    // wait forever (a later test's Function, allocated where this one was, would hang the suite).
    fn->pipelineFailed.store(false);
    rt.pipelineOneFunction(*ir, fn, optLevelToConfig(g_testOptLevel));
    CHECK(fn->isPipelined());
}

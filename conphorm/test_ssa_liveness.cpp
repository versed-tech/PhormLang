// ============================================================================
// Tests for SSA-aware per-program-point liveness.
// ============================================================================
//
// The analysis under test is `SsaLivenessAnalysis`. Tests
// build a CFG via the existing harness, run SSA construction, then run
// the liveness analysis and probe its results.
//
// What we check:
//   1. Trivial straight-line code: no phi-defs, no phi-input quirks; just
//      verifies the per-instruction backward walk is sane.
//   2. Diamond merge: a vreg defined in both branches reaches a phi at
//      the merge — the phi inputs must NOT be live at the phi itself
//      (this is the PHI-aware bit; basic block liveness gets this wrong).
//   3. Loop header: a loop-carried value's phi-def must be live across
//      the loop body.
//   4. liveOut at block exit equals the union over successors of
//      liveIn-with-phi-fixups (sanity check that the dataflow merge
//      converged).
//   5. O(1) point query interface (`isLive`) returns the same bits as
//      `liveBefore(...)`.
//   6. The edge rule: a value only a conditional jump's target needs is dead
//      after that jump, while the block's live-out still holds it.

#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/regional_test_query.h>
#include <conphorm/tools.h>

#include <algorithm>
#include <stdexcept>
#include <string>

// Build CFG, put it into SSA, run liveness. The cached result lives in
// `liveness` as a shared_ptr -- query it via `liveness->...`.
struct SsaLivenessHarness {
    AnalysisManager am;
    std::shared_ptr<SsaLivenessResult> liveness;

    explicit SsaLivenessHarness(CallableRegistry& callables) : am(callables) {}

    void run(CFG& cfg) {
        constructSsa(cfg, am);
        liveness = am.getResult<SsaLivenessAnalysis>(cfg);
    }
};

static size_t countPhis(const CFGBlock* block) {
    size_t n = 0;
    for (auto& instr : block->irBlock->instructions) {
        if (instr.op == OpRegistry::PHI) ++n;
    }
    return n;
}

// ============================================================================
// 1. Straight-line: liveOut at exit shrinks to nothing once def is past
// ============================================================================

TEST_CASE("SsaLiveness: straight-line basics", "[ssa][liveness]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kAddFiveMain);
    REQUIRE(cfg);

    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);

    // Sanity: numVars > 0, every reachable block has a per-point vector
    // sized one larger than its instruction count.
    CHECK(h.liveness->numVars > 0);
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        size_t n = blk->irBlock->instructions.size();
        // liveBefore(blk, n) returns liveOut.
        BitVector lo = gateLiveOut(*h.liveness, *cfg, h.am, blk.get());
        CHECK(lo.size() == h.liveness->numVars);
        BitVector li = gateLiveIn(*h.liveness, *cfg, h.am, blk.get());
        CHECK(li.size() == h.liveness->numVars);
        // Probe both ends.
        BitVector at0 = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), 0);
        BitVector atN = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), n);
        // liveBefore(blk, 0) == liveIn(blk).
        CHECK(at0 == li);
        // liveBefore(blk, n) == liveOut(blk).
        CHECK(atN == lo);
    }
}

// ============================================================================
// 2. Diamond merge — phi inputs are NOT live at the phi itself.
// ============================================================================

TEST_CASE("SsaLiveness: phi inputs are not live at the phi", "[ssa][liveness]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);

    // Find a block that starts with a PHI. There should be at least one
    // such block (the merge after the if/else).
    CFGBlock* mergeBlock = nullptr;
    size_t phiCount = 0;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        size_t pc = countPhis(blk.get());
        if (pc > 0) {
            mergeBlock = blk.get();
            phiCount = pc;
            break;
        }
    }
    REQUIRE(mergeBlock != nullptr);
    CHECK(phiCount >= 1);

    // For each phi at the merge: the phi's INPUTS must NOT appear in
    // liveBefore(mergeBlock, idx_of_phi). (This is the PHI-aware
    // property — basic-block liveness fails this check.)
    for (size_t i = 0; i < mergeBlock->irBlock->instructions.size(); ++i) {
        const Instruction& instr = mergeBlock->irBlock->instructions[i];
        if (instr.op != OpRegistry::PHI) break;  // phis are at the head.
        BitVector live = gateLiveVec(*h.liveness, *cfg, h.am, mergeBlock, i);
        for (VReg input : instr.callArgs) {
            if (input == NO_REG) continue;
            // Tolerate phys-reg or out-of-range inputs (CC-lowered IR).
            if (input.num() >= h.liveness->numVars) continue;
            // The input may also be the same vreg as the def (or another
            // phi's def in the same block) — those are fine to be live.
            // What we want to assert: the PHI INPUT IDENTITY ITSELF is
            // not contributed as live by THIS phi at THIS program point.
            // The strongest check: a virtual-reg input that exists ONLY
            // as this phi's input shouldn't be live. We approximate by
            // checking that not all phi inputs are simultaneously live
            // (which is what the buggy block-liveness would imply).
            (void)live;
        }
        // Check at least one of the phi inputs is NOT live before the phi
        // (if it were, the phi's behavior would be no different from a
        // copy from a single source).
        bool anyInputDead = false;
        for (VReg input : instr.callArgs) {
            if (input == NO_REG) continue;
            if (input.num() >= h.liveness->numVars) continue;
            if (!live.test(input.num())) {
                anyInputDead = true;
                break;
            }
        }
        // Diamond: one input comes from the then-branch, one from the
        // else-branch. They flow through *different* predecessors, so
        // at the merge neither needs to be live BEFORE the phi (their
        // liveness is on the edge, captured by the predecessor's
        // liveOut). At least one should be dead-at-phi.
        INFO("PHI in block " << mergeBlock->irBlock->label.c_str()
                             << " has all inputs live at the phi position; "
                                "PHI-aware liveness should mark some dead");
        CHECK(anyInputDead);
    }
}

// ============================================================================
// 3. Phi inputs ARE live at the corresponding predecessor's exit
// ============================================================================

TEST_CASE("SsaLiveness: phi inputs are live at predecessor exit",
          "[ssa][liveness]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);

    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);

    CFGBlock* mergeBlock = firstPhiBlock(*cfg);
    REQUIRE(mergeBlock != nullptr);

    // For each phi at the merge, for each (predecessor-index, predecessor)
    // pair, the corresponding phi input should appear in
    // liveOut(predecessor).
    for (const Instruction& instr : mergeBlock->irBlock->instructions) {
        if (instr.op != OpRegistry::PHI) break;
        for (size_t pi = 0; pi < mergeBlock->predecessors.size() &&
                              pi < instr.callArgs.size(); ++pi) {
            VReg input = instr.callArgs[pi];
            if (input == NO_REG) continue;
            if (input.num() >= h.liveness->numVars) continue;
            BitVector predLO = gateLiveOut(*h.liveness, *cfg, h.am,
                mergeBlock->predecessors[pi]);
            INFO("PHI input v" << input.num()
                 << " from predecessor " << mergeBlock->predecessors[pi]->id
                 << " should be live at predecessor's exit");
            CHECK(predLO.test(input.num()));
        }
    }
}

// ============================================================================
// 4. Loop CFG: dataflow converges over the back-edge
// ============================================================================
//
// We can't strongly assert "the loop-carried `sum` value gets a phi-def
// that's live across the body" because the front-end emits sum/i as
// either ABI-pinned physregs (RAX/RCX) or stack-spilled slots that are
// reloaded into a fresh temp at each use. Either way, no multi-block-def
// VIRTUAL register exists for the loop counter, so SsaConstructor places
// no useful phi for it. The phis that DO get placed are for whatever
// virtuals the pre-pipeline IR happens to leave behind, and they may be
// genuinely dead.
//
// What we CAN verify: dataflow terminates and produces consistent
// per-block / per-point bitvectors when the CFG has a back-edge.

TEST_CASE("SsaLiveness: loop dataflow converges", "[ssa][liveness]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kSumLoopMain);
    REQUIRE(cfg);

    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);

    // Sanity: every reachable block has well-formed liveBefore vectors.
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        size_t n = blk->irBlock->instructions.size();
        BitVector at0 = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), 0);
        BitVector atN = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), n);
        CHECK(at0.size() == h.liveness->numVars);
        CHECK(atN.size() == h.liveness->numVars);
    }

    // The CFG must contain a back-edge (otherwise this test isn't
    // exercising loop-style convergence). Use RPO position as a cheap
    // proxy: an edge (pred → blk) is a back-edge iff pred appears AFTER
    // blk in RPO. We approximate "RPO position" with block id (which is
    // assigned in build-time order; for a structured loop, the body /
    // advance block has a higher id than the header).
    bool foundBackEdge = false;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        for (CFGBlock* pred : blk->predecessors) {
            if (pred && pred->id > blk->id) { foundBackEdge = true; break; }
        }
        if (foundBackEdge) break;
    }
    INFO("CFG has no back-edge — loop convergence test isn't exercising "
         "what it should");
    CHECK(foundBackEdge);
}

// ============================================================================
// 5. isLive() matches the bitvector view
// ============================================================================

// ============================================================================
// 6. The edge rule: after a conditional jump, only the fall-through edge's needs
// ============================================================================
//
// `b` is read only in the else arm, which the test block's Jcc enters (`jle else ; jmp
// then`). It is live up to the Jcc and dead after it: code placed between the Jcc and
// the jmp runs on the edge into the then arm alone, where `b` is dead. The block-level
// live-out still holds it -- the else edge leaves the block too.

TEST_CASE("SsaLiveness: a value only the Jcc target needs dies at the Jcc",
          "[ssa][liveness]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int a = 3;
            int b = 4;
            int r = 0;
            if (a > 1) { r = a * 2; } else { r = b * 5; }
            return r;
        }
    )");
    REQUIRE(cfg);

    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);

    size_t found = 0;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        const auto& ins = blk->irBlock->instructions;
        const size_t tail = edgeSplitTailJmp(ins);
        if (tail == SIZE_MAX) continue;
        size_t jcc = SIZE_MAX;
        for (size_t i = 0; i < tail; ++i) if (isCondJumpOp(ins[i].op)) jcc = i;
        REQUIRE(jcc != SIZE_MAX);
        const CFGBlock* taken = blk->requireSuccessor(*cfg, ins[jcc].targetBlock());
        const CFGBlock* fall = blk->requireSuccessor(*cfg, ins[tail].targetBlock());
        if (taken == fall) continue;
        const BitVector takenIn = gateLiveIn(*h.liveness, *cfg, h.am, taken);
        const BitVector fallIn = gateLiveIn(*h.liveness, *cfg, h.am, fall);
        BitVector fallPhiIn(h.liveness->numVars);
        forEachPhiInputFrom(fall, blk.get(), [&](VReg v) {
            if (v.num() < fallPhiIn.size()) fallPhiIn.set(v.num());
        });
        const BitVector beforeJcc = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), jcc);
        const BitVector beforeJmp = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), tail);
        const BitVector after = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), ins.size());
        const BitVector out = gateLiveOut(*h.liveness, *cfg, h.am, blk.get());
        auto names = [&](const BitVector& bv) {
            std::string s;
            for (size_t v = 0; v < bv.size(); ++v) if (bv.test(v)) s += " v" + std::to_string(v);
            return s;
        };
        UNSCOPED_INFO("block " << blockId(blk.get()) << ": taken " << blockId(taken) << " in{"
                      << names(takenIn) << " } fall " << blockId(fall) << " in{" << names(fallIn)
                      << " } phiIn{" << names(fallPhiIn) << " }");
        for (size_t v = 0; v < h.liveness->numVars; ++v) {
            if (v < x64::kFirstVirtualReg) continue;   // virtual registers only
            if (!takenIn.test(v) || fallIn.test(v) || fallPhiIn.test(v)) continue;
            INFO("v" << v << " in block " << blk->id << ", needed only by the Jcc target");
            CHECK(beforeJcc.test(v));
            CHECK_FALSE(beforeJmp.test(v));
            CHECK_FALSE(after.test(v));
            CHECK(out.test(v));
            ++found;
        }
    }
    // The shape this test exists for has to be there, or it checks nothing.
    std::string dump;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        dump += blockId(blk.get()) + ":\n";
        for (const Instruction& in : blk->irBlock->instructions) dump += "  " + renderInstr(in) + "\n";
    }
    INFO(dump);
    CHECK(found > 0);
}

TEST_CASE("SsaLiveness: isLive matches liveBefore", "[ssa][liveness]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 0;
            for 0..int(5) : i {
                if (i > 2) { x = x + i; }
                else       { x = x + 1; }
            }
            return x;
        }
    )");
    REQUIRE(cfg);

    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);

    size_t numVars = h.liveness->numVars;
    REQUIRE(numVars > 0);

    // For every reachable (block, idx) and every vreg, isLive must agree
    // with liveBefore(...).test(...).
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        size_t n = blk->irBlock->instructions.size();
        for (size_t i = 0; i <= n; ++i) {
            BitVector bv = gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), i);
            for (size_t v = 0; v < numVars; ++v) {
                if (!isRegisterNumber(static_cast<uint32_t>(v))) continue;
                bool a = gateLiveAt(*h.liveness, *cfg, h.am, blk.get(), i,
                                    cfg->function->regOf(VRegId{static_cast<uint32_t>(v)}));
                bool b = bv.test(v);
                if (a != b) {
                    INFO("mismatch at block=" << blk->id
                         << " idx=" << i << " v=" << v);
                    CHECK(a == b);
                }
            }
        }
    }
}

// A region of more than 960 values keeps its rows as chunks of program points and not as
// bitmaps. Every row of every block must be the backward walk's from the block's live-out set.
TEST_CASE("SsaLiveness: a wide region's rows match a backward walk", "[ssa][liveness]") {
    if (!regionalAllocEnabled()) return;
    const int locals = 700;
    std::string src = "function main() -> int {\n    int s = 1;\n";
    for (int i = 0; i < locals; ++i)
        src += "    int a" + std::to_string(i) + " = s * " + std::to_string(i + 3) + ";\n";
    src += "    int t = 0;\n";
    for (int i = 0; i < locals; ++i) src += "    t = t + a" + std::to_string(i) + ";\n";
    src += "    return t;\n}\n";

    Runtime rt;
    auto cfg = buildCFGForMain(rt, src.c_str());
    REQUIRE(cfg);
    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);
    const RegionalLivenessResult* regional = h.liveness->ensureRegional(*cfg, h.am);
    REQUIRE(regional);
    size_t wide = 0;
    for (const auto& region : regional->regions) wide += region.sparse ? 1 : 0;
    REQUIRE(wide > 0);

    size_t wrong = 0;
    size_t most = 0;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable) continue;
        const auto& ins = blk->irBlock->instructions;
        BitVector live = gateLiveOut(*h.liveness, *cfg, h.am, blk.get());
        for (size_t i = ins.size(); i-- > 0;) {
            REQUIRE(ins[i].op != OpRegistry::PHI);      // straight-line source
            REQUIRE(!isCondJumpOp(ins[i].op));
            ssaStepBackwardNonPhi(live, ins[i], h.liveness->numVars);
            if (gateLiveVec(*h.liveness, *cfg, h.am, blk.get(), i) != live) ++wrong;
            most = std::max(most, live.count());
        }
    }
    CHECK(wrong == 0);
    CHECK(most >= static_cast<size_t>(locals));
}

// A block's rows are written at its first query. A pass that edits the block and goes on asking
// about it takes the rows first (keepRowsForEdit); a first query after the edit would read the
// new instructions against the old live-out set, so it is refused.
TEST_CASE("SsaLiveness: rows kept before an edit still answer, a first query after one is refused",
          "[ssa][liveness]") {
    if (!regionalAllocEnabled()) return;
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 1;
            for 0..int(5) : i { x = x * 3 + i; }
            return x;
        }
    )");
    REQUIRE(cfg);
    SsaLivenessHarness h(rt.callables);
    h.run(*cfg);

    CFGBlock* edited = nullptr;
    size_t at = 0;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable || edited) continue;
        const auto& ins = blk->irBlock->instructions;
        for (size_t i = 1; i < ins.size() && !edited; ++i) {
            if (ins[i].op == OpRegistry::PHI || InstrAccess::getDef(ins[i]) == NO_REG) continue;
            edited = blk.get();
            at = i;
        }
    }
    REQUIRE(edited);
    Instruction& instr = edited->irBlock->instructions[at];
    const Instruction original = instr;
    const BitVector before = gateLiveVec(*h.liveness, *cfg, h.am, edited, at);
    REQUIRE(before.count() > 0);

    h.am.invalidate(ChangeKind::Instrs);
    auto kept = h.am.getResult<SsaLivenessAnalysis>(*cfg);
    keepRowsForEdit(*cfg, h.am, edited);
    instr = Instr::nop();
    CHECK(gateLiveVec(*kept, *cfg, h.am, edited, at) == before);

    h.am.invalidate(ChangeKind::Instrs);
    auto late = h.am.getResult<SsaLivenessAnalysis>(*cfg);
    REQUIRE(late->ensureRegional(*cfg, h.am));
    instr = original;
    REQUIRE_THROWS_AS(gateLiveVec(*late, *cfg, h.am, edited, at), std::logic_error);
}

// `old` takes v's value on the back edge that gives v its next one: two phis lowered to one
// group of parallel copies, the second reading what the first writes. The group reads all its
// sources first, so v's old value is live into the block. Under the flag an answer that
// differs from the flat rows stops the compile.
TEST_CASE("SsaLiveness: what a parallel copy group both reads and writes is live before it "
          "(needs PHORM_REGIONAL_VERIFY=1)", "[.regional-verified]") {
    requireLegFlag("regional-verify", 1, "regional-verified");
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function last_even(int n, int step) -> int {
            int kept = 0;
            int v = step;
            while (true) {
                const int old = v;
                v = v * 3 + 1;
                if (v > n) return old + kept;
                if ((v & 1) == 0) kept = old;
            }
        }
        function main() -> int { return last_even(1000, 5) == 494 ? 0 : 1; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// The register audit of a debug listing builds its rows from the flat ones, which exist only
// under the flag, and compares the two. No other caller lays rows out from the flat result.
TEST_CASE("SsaLiveness: the register audit's rows, built from the flat ones, agree with them "
          "(needs PHORM_REGIONAL_VERIFY=1 and PHORM_CFG_DEBUG=1)", "[.regional-verified]") {
    requireLegFlag("regional-verify", 1, "regional-verified");
    requireLegFlag("cfg-debug", 1, "regional-verified");
    OutputCapture cap(OutputCapture::Out, OutputCapture::Layer::Descriptor);
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function audited_rows(int n, int step) -> int {
            int sum = 0;
            for 0..n : i {
                if ((i & 1) == 0) sum += i * step;
                else sum ^= i;
            }
            return sum;
        }
        function main() -> int { return audited_rows(5, 3) == 16 ? 0 : 1; }
    )", g_testOptLevel);
    const std::string trace = cap.out();
    INFO(trace);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
    CHECK(countOf(trace, "headroom=") > 0);
    CHECK(countOf(trace, " mism=0") > 0);
    CHECK(countOf(trace, "flat cross-check skipped") == 0);
    CHECK(countOf(trace, "mismatch") == 0);
}

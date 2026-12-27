// simplifyCfgSSA's known-phi-input threader must not bypass a block whose
// definitions are used at or below the threading target.
//
// THE HAZARD. `foldBranchOnKnownPhiInput` finds a merge block B ending in
// [PHI; CMP_RR; Jcc; JMP] where some predecessor edge supplies a phi argument equal
// to the compare's right-hand side -- on that edge the branch outcome is known, so
// the edge is rerouted straight to the taken successor, bypassing B. Besides the case
// where the TARGET carries phis ("threading into a phi-carrying target needs
// incoming-value maintenance for the new edge"), it must check the converse: that B
// itself defines values the target, or anything below it, still uses. Those uses
// would be reached on the threaded path WITHOUT their definition ever executing.
//
// The shape is process::build_env_block's; threaded unguarded, the verifier reports:
//
//   [CfgSimplifySSA] fold-on-known-phi while.body#5->while.exit#57 edge threaded
//                    to if.end#9 (arg v253 == cmp rhs)
//   [VERIFY] Ssa::SimplifyCfg ... if.end#9[0]: strict-ssa-nonstrict -- single-def
//            v259 defined in while.exit#49 does not dominate this use -- invalid SSA
//   [VERIFY] post-cc_lowering ... invalid-reg-use -- RBX read while invalid
//
// `while.exit` holds the phi; threading `while.body -> if.end` reaches the use in
// if.end without it. The third finding is the consequence in real registers.
//
// WHY THE ORACLE IS THE VERIFIER AND NOT THE RETURN VALUE. With the bug present this
// program still computes the RIGHT answer -- the garbage register happens not to reach
// the output -- so a value-only test passes either way and would be inert. The
// exec case below is kept as the companion claim (a future change that turns this into
// a wrong value must fail something), but the claim that catches THIS bug is that the
// IR handed to the next stage is valid SSA.
//
// WHY THIS SOURCE IS THIS LONG. It is whittled and it does not get shorter: removing
// the serialize section OR the overrides loop makes the finding disappear, because the
// threader only fires once the function is large enough to present the [PHI; CMP; Jcc;
// JMP] merge with a provable incoming argument. A flat if/else around find+substr shows
// nothing. So the size is load-bearing -- shortening this file silently retires the
// coverage rather than tightening it.

#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>    // optLevelToConfig

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>     // runPipeline, PipelineConfig
#include <transphorm/cfg/transforms/cfg_simplify.h>   // simplifyCfgSSA

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <memory>
#include <string>

// The environment is SYNTHETIC rather than GetEnvironmentStrings, so the checksum is
// stable: the original reads the real environment and cannot be asserted on.
// `=SKIPME` is present because the walk's `*start != '='` test is part of the shape.
static const char* const kEnvBlock = R"(
import std;

function synth_env(u8<64>* buf) -> char* {
    char* b = char*(begin(*buf));
    size_t at = 0;
    string[] entries;
    push(entries, string("AA=11"));
    push(entries, string("=SKIPME"));
    push(entries, string("BBB=222"));
    for entries : e {
        for 0..len(e) : i { *(b +@ at) = charAt(e, i); at += 1; }
        *(b +@ at) = char(0); at += 1;
    }
    *(b +@ at) = char(0);
    return b;
}

#noinline function build_env_block(string[] okeys, string[] ovals) -> u8[] {
    u8[] block;
    umap<string, string> map;
    u8<64> envbuf = noinit;

    char* env = synth_env(&envbuf);
    if (env !=@ null) {
        char* p = env;
        while (*p != char(0)) {
            char* start = p;
            while (*p != char(0)) { ++@p; }
            if (p !=@ start && *start != '=') {
                string entry = string(start);
                size_t eq = find(entry, "=", 0);
                if (eq != NPOS) {
                    string k = substr(entry, 0, eq);
                    string v = substr(entry, eq + 1,
                                      len(entry) - eq - 1);
                    set(map, k, v);
                }
            }
            ++@p;
        }
    }

    size_t nover = len(okeys);
    for 0..nover : i {
        set(map, okeys[i], ovals[i]);
    }

    string[] ks = keys(map);
    for ks : k {
        for 0..len(k) : i { push(&block, u8(charAt(k, i))); }
        push(&block, '=');
        string v = get(map, k);
        for 0..len(v) : i { push(&block, u8(charAt(v, i))); }
        push(&block, 0);
    }
    push(&block, 0);
    return block;
}

function main() -> int {
    string[] ks;
    string[] vs;
    push(ks, string("CC"));
    push(vs, string("3"));
    u8[] b = build_env_block(ks, vs);
    // A BYTE SUM, not a compare against a literal block: umap iteration order is not
    // part of the contract, so the order the three entries are serialized in is not
    // either -- but their bytes and their count are.
    size_t sum = 0;
    for 0..len(b) : i { sum += size_t(b[i]); }
    return int(sum) * 1000 + int(len(b));
}
)";

// simplifyCfgSSA over `cfg` with reachability computed, as the pipeline always has it (the
// fold skips unreachable blocks). Whether it changed anything.
static bool simplifyReachable(Runtime& rt, CFG& cfg) {
    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(cfg);
    return simplifyCfgSSA(cfg, am);
}

// The instruction that defines `v` after the passes, skipping NOPs; REQUIREs one.
static const Instruction& liveDefOf(const CFG& cfg, VReg v) {
    const Instruction* def = nullptr;
    for (auto& b : cfg.blocks)
        for (const Instruction& in : b->irBlock->instructions)
            if (in.rd == v && in.op != OpRegistry::NOP) def = &in;
    REQUIRE(def);
    return *def;
}

// REQUIREs that block `label` has two predecessors, the first labelled `first`: the order
// the hand-written phi inputs assume.
static void requireFirstPred(const CFG& cfg, const char* label, const char* first) {
    for (auto& b : cfg.blocks)
        if (b->irBlock->label == ISymbol::intern(label)) {
            REQUIRE(b->predecessors.size() == 2);
            REQUIRE(b->predecessors[0]->irBlock->label == ISymbol::intern(first));
        }
}

// Entries AA=11, BBB=222 (the `=SKIPME` pseudo-var is skipped) plus the CC=3 override,
// serialized K=V\0 each with a final NUL: 6 + 8 + 5 + 1 = 20 bytes, whose byte sum is
// 944. Hand-derived rather than recorded from a run, so it is an independent oracle.
TEST_CASE("cfg-simplify SSA: the env-block shape computes its checksum",
          "[cfg][simplify][ssa][exec]") {
    Runtime rt;
    auto r = rt.run(kEnvBlock, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 944 * 1000 + 20);
}

// THE CLAIM THAT CATCHES THE BUG. Every IR-mutating pass is followed by the strict-SSA
// check, so a pass that hands on a non-dominating use names itself as the stage.
// requirePipelineVerifies activates the collector programmatically, which is what lets
// this be an assertion rather than a log line the gate greps for afterwards.
TEST_CASE("cfg-simplify SSA: threading a known-phi edge leaves valid SSA",
          "[cfg][simplify][ssa]") {
    // O2-only: the threader lives in the SSA pipeline's SimplifyCfg slot. Guarded
    // rather than skipped by opt level inside runPipeline, so the check is not run
    // three times over for one claim.
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kEnvBlock, "build_env_block");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    // The report is in the message because the stage and the vreg are the whole diagnosis.
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);
}

// foldTrivialPhis must answer a later block's origin question from the IR as it was
// scanned. It maps each value to a POINTER to its def and rewrites a trivial phi into a
// copy. Moving that copy below the block's remaining phis right away would aim a real
// phi sitting after a trivial one at the moved copy, so a later block's phi reading the
// real phi would look trivial with the COPY's source as its only value, and become a
// copy of the wrong value.
//
// Jump threading's block copies leave exactly this: a join with a placed trivial phi (a
// frame address, the same on both edges) ahead of the `fails` accumulator's phi, and a
// return merge reading the accumulator through a one-input phi -- ttf_selftest's main
// returning the frame address instead of its failure count.
//
// Hand-built, because the shape is whatever the passes ahead of SimplifyCfg happen to
// leave, and no source keeps it stable:
//
//   entry: v33 = 7 ; if (p == 0) X else Y
//   X:     v31 = 10 -> J          Y: v32 = 20 -> J
//   J:     v40 = phi(v33, v33)    trivial
//          v41 = phi(v31, v32)    real
//          if (p == 5) M else K
//   M:     v42 = phi(v41) -> K
//   K:     v43 = phi(v41, v42)    one value, v41 -- never v33
//          return v43 + v40
TEST_CASE("cfg-simplify SSA: a trivial phi ahead of a real one keeps the real one's value",
          "[cfg][simplify][ssa]") {
    Runtime rt;
    auto fn = intFunction(rt, "trivial_phi_order", {"p"});
    const VReg v20 = fn->paramVirtRegs[0];
    VReg v31, v32, v33, v40, v41, v42, v43, v44;
    mintGprs(*fn, {&v31, &v32, &v33, &v40, &v41, &v42, &v43, &v44});
    const VReg rax = physGpr(x64::RAX);

    auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
    auto bX = std::make_unique<BasicBlock>(ISYM("X"));
    auto bY = std::make_unique<BasicBlock>(ISYM("Y"));
    auto bJ = std::make_unique<BasicBlock>(ISYM("J"));
    auto bM = std::make_unique<BasicBlock>(ISYM("M"));
    auto bK = std::make_unique<BasicBlock>(ISYM("K"));

    entry->instructions.push_back(Instr::mov_ri(v33, 7));
    entry->instructions.push_back(Instr::cmp_ri(v20, 0));
    entry->instructions.push_back(Instr::je(bX.get()));
    entry->instructions.push_back(Instr::jmp(bY.get()));
    bX->instructions.push_back(Instr::mov_ri(v31, 10));
    bX->instructions.push_back(Instr::jmp(bJ.get()));
    bY->instructions.push_back(Instr::mov_ri(v32, 20));
    bY->instructions.push_back(Instr::jmp(bJ.get()));
    bJ->instructions.push_back(Instr::phi(v40, {v33, v33}));
    bJ->instructions.push_back(Instr::phi(v41, {v31, v32}));
    bJ->instructions.push_back(Instr::cmp_ri(v20, 5));
    bJ->instructions.push_back(Instr::je(bM.get()));
    bJ->instructions.push_back(Instr::jmp(bK.get()));
    bM->instructions.push_back(Instr::phi(v42, {v41}));
    bM->instructions.push_back(Instr::jmp(bK.get()));
    bK->instructions.push_back(Instr::phi(v43, {v41, v42}));
    bK->instructions.push_back(Instr::add_rr(v44, v43, v40));
    bK->instructions.push_back(Instr::mov_rr(rax, v44));
    bK->instructions.push_back(Instr::ret());

    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&entry, &bX, &bY, &bJ, &bM, &bK});
    // The phi inputs above are written in the predecessor order this build produces.
    requireFirstPred(*cfg, "J", "X");
    requireFirstPred(*cfg, "K", "J");
    simplifyReachable(rt, *cfg);

    // v43 is now a copy; its source must be v41 (or a phi still merging v31 / v32).
    const Instruction& def43 = liveDefOf(*cfg, v43);
    INFO("v43 is " << renderInstr(def43));
    if (def43.op == OpRegistry::PHI) {
        CHECK(def43.callArgs.size() == 2);
    } else {
        CHECK(def43.rs1 == v41);
    }
}

// Common-code hoisting (hoistCommonCodeFromSuccessors):
//
//   E: cmp v20, 0 ; je A ; jmp B
//   A: v30 = 7 ; v31 = v20 + 1 ; v33 = v20 / v21 ; v32 = v31 + v30 ; ret v32 + v33
//   B: v40 = 9 ; v41 = v20 + 1 ; v43 = v20 / v21 ; v42 = v41 + v40 ; ret v42 + v43
//
// `v20 + 1` is hoisted above E's compare and B reads it as v31. The division matches too,
// but it sits past the skipped constants, so hoisting it would run it where the source did
// not, and a division faults: it stays in both arms. `v31 + v30` reads a skipped def.
TEST_CASE("cfg-simplify SSA: a value both arms start with is computed once above the branch",
          "[cfg][simplify][ssa]") {
    Runtime rt;
    auto fn = intFunction(rt, "hoist_common", {"p", "q"});
    const VReg v20 = fn->paramVirtRegs[0];
    const VReg v21 = fn->paramVirtRegs[1];
    VReg v30, v31, v32, v33, v34, v40, v41, v42, v43, v44;
    mintGprs(*fn, {&v30, &v31, &v32, &v33, &v34, &v40, &v41, &v42, &v43, &v44});
    const VReg rax = physGpr(x64::RAX);

    auto bE = std::make_unique<BasicBlock>(ISYM("E"));
    auto bA = std::make_unique<BasicBlock>(ISYM("A"));
    auto bB = std::make_unique<BasicBlock>(ISYM("B"));
    bE->instructions = { Instr::cmp_ri(v20, 0), Instr::je(bA.get()), Instr::jmp(bB.get()) };
    bA->instructions = { Instr::mov_ri(v30, 7), Instr::add_ri(v31, v20, 1), Instr::udiv_rr(v33, v20, v21),
                         Instr::add_rr(v32, v31, v30), Instr::add_rr(v34, v32, v33), Instr::mov_rr(rax, v34),
                         Instr::ret() };
    bB->instructions = { Instr::mov_ri(v40, 9), Instr::add_ri(v41, v20, 1), Instr::udiv_rr(v43, v20, v21),
                         Instr::add_rr(v42, v41, v40), Instr::add_rr(v44, v42, v43), Instr::mov_rr(rax, v44),
                         Instr::ret() };
    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&bE, &bA, &bB});
    REQUIRE(simplifyReachable(rt, *cfg));

    auto block = [&](const char* label) -> const std::vector<Instruction>& {
        for (auto& b : cfg->blocks)
            if (b->irBlock->label == ISymbol::intern(label)) return b->irBlock->instructions;
        FAIL("no block " << label);
        return cfg->blocks[0]->irBlock->instructions;
    };
    auto count = [](const std::vector<Instruction>& ins, Op op) {
        int n = 0;
        for (const Instruction& in : ins) if (in.op == op) ++n;
        return n;
    };
    const auto& E = block("E");
    REQUIRE(E.size() == 4);
    CHECK(E[0].op == Op::ADD_RI);
    CHECK(E[0].rd == v31);
    CHECK(E[1].op == Op::CMP_RI);
    CHECK(count(E, Op::UDIV_RR) == 0);
    CHECK(count(block("A"), Op::ADD_RI) == 0);
    CHECK(count(block("B"), Op::ADD_RI) == 0);
    CHECK(count(block("A"), Op::UDIV_RR) == 1);
    CHECK(count(block("B"), Op::UDIV_RR) == 1);
    for (const Instruction& in : block("B"))
        if (in.rd == v42) CHECK(in.rs1 == v31);
}

// Two ternaries on one condition, the second negating a tree the first arm also computes (a
// table atan2's sign: `b ? u : -u` beside `b ? s : -(s)`): jump threading copies the second
// test into both arms of the first, and the else arm's negation ops ahead of the shared tree
// shift its positions, so a lockstep hoist matches nothing and both arms compute the tree (or
// if-conversion speculates it twice). Out of lockstep it is hoisted: 7 multiplies and fmas, not 8.
namespace {
const char* kHoistShifted = R"(
import memory;
import math;
#noinline function g(float a, float b, float x) -> float {
    const bool below = a < b;
    const float u0 = a * 0.25f;
    const float w = u0 * u0;
    const float q = fma(w, 0.2f, -0.33f);
    const float ul = fma(-u0, b, a);
    const float su = below ? u0 : -u0;
    const float sl = below ? ul + u0 * w * q : -(ul + u0 * w * q);
    return su + sl * x;
}
)";
}

TEST_CASE("cfg-simplify SSA: a value both arms compute at different positions is hoisted",
          "[cfg][simplify][ssa]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    const std::string src = std::string(kHoistShifted) + R"(
        function main() -> int { return g(1.0f, 2.0f, 3.0f) > 0.0f && g(5.0f, 2.0f, 3.0f) < 0.0f ? 0 : 1; }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "g@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "  vmul") + countOf(fn, "  vfm") + countOf(fn, "  vfnm") == 7);
}

TEST_CASE("cfg-simplify SSA Exec: a value hoisted out of lockstep keeps both arms' results", "[cfg][simplify][exec]") {
    Runtime rt;
    const std::string src = std::string(kHoistShifted) + R"(
        function main() -> int {
            int bad = 0;
            for 0..9 : kk {
                const float a = float(int(kk)) * 0.5f - 2.0f;
                const float b = 0.75f;
                const float u0 = a * 0.25f;
                const float w = u0 * u0;
                const float q = fma(w, 0.2f, -0.33f);
                const float ul = fma(-u0, b, a);
                const float s = ul + u0 * w * q;
                const float want = a < b ? u0 + s * 1.5f : -u0 + -s * 1.5f;
                if (bit_cast<u32>(g(a, b, 1.5f)) != bit_cast<u32>(want)) { ++bad; }
            }
            return bad;
        }
    )";
    auto r = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// `c >= 48 && c <= 57` lowers to two blocks testing one value; the range fold turns them
// into `t = c - 48 ; cmp t, 9 ; jbe` in the first and drops the second (atoi_loop's digit
// test). Shape, pinned on IR: A tests the low bound and falls into B, which holds only the
// high-bound test, both sending the failure to D.
TEST_CASE("cfg-simplify SSA: two bound tests on one value fold to one unsigned compare",
          "[cfg][simplify][ssa]") {
    Runtime rt;
    auto fn = intFunction(rt, "is_digit", {"c"});
    const VReg v20 = fn->paramVirtRegs[0];
    const VReg rax = physGpr(x64::RAX);

    auto bA = std::make_unique<BasicBlock>(ISYM("A"));
    auto bB = std::make_unique<BasicBlock>(ISYM("B"));
    auto bS = std::make_unique<BasicBlock>(ISYM("S"));
    auto bD = std::make_unique<BasicBlock>(ISYM("D"));
    Instruction lowCmp = Instr::cmp_ri(v20, 48);
    lowCmp.size = 4;
    Instruction highCmp = Instr::cmp_ri(v20, 57);
    highCmp.size = 4;
    bA->instructions = { lowCmp, Instr::jl(bD.get()), Instr::jmp(bB.get()) };
    bB->instructions = { highCmp, Instr::jle(bS.get()), Instr::jmp(bD.get()) };
    bS->instructions = { Instr::mov_ri(rax, 1), Instr::ret() };
    bD->instructions = { Instr::mov_ri(rax, 0), Instr::ret() };
    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&bA, &bB, &bS, &bD});
    REQUIRE(simplifyReachable(rt, *cfg));

    const std::vector<Instruction>* A = nullptr;
    bool sawB = false;
    for (auto& b : cfg->blocks) {
        if (b->irBlock->label == ISymbol::intern("A")) A = &b->irBlock->instructions;
        if (b->irBlock->label == ISymbol::intern("B")) sawB = true;
    }
    REQUIRE(A);
    CHECK_FALSE(sawB);                              // the second test is gone
    REQUIRE(A->size() == 4);
    CHECK((*A)[0].op == Op::SUB_RI);
    CHECK((*A)[0].rs1 == v20);
    CHECK((*A)[0].imm == 48);
    CHECK((*A)[1].op == Op::CMP_RI);
    CHECK((*A)[1].rs1 == (*A)[0].rd);
    CHECK((*A)[1].imm == 9);
    CHECK((*A)[2].op == Op::X86_JBE);
}

// Every boundary, both signednesses, at every opt level: a fold that got an endpoint or the
// sign bias wrong answers one of these differently from the two-branch form.
TEST_CASE("cfg-simplify SSA Exec: a folded range test keeps every boundary",
          "[cfg][simplify][ssa][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function digit(int c) -> int { if (c >= 48 && c <= 57) { return 1; } return 0; }
        function neg(int c) -> int { if (c > -5 && c < 3) { return 1; } return 0; }
        function wide(u32 c) -> int { if (c >= 4000000000 && c <= 4100000000) { return 1; } return 0; }
        function main() -> int {
            if (digit(47) != 0 || digit(48) != 1 || digit(57) != 1 || digit(58) != 0) { return 1; }
            if (digit(-2147483648) != 0 || digit(2147483647) != 0) { return 2; }
            if (neg(-5) != 0 || neg(-4) != 1 || neg(2) != 1 || neg(3) != 0) { return 3; }
            if (neg(-2147483648) != 0 || neg(2147483647) != 0) { return 4; }
            if (wide(u32(3999999999)) != 0 || wide(u32(4000000000)) != 1) { return 5; }
            if (wide(u32(4100000000)) != 1 || wide(u32(4100000001)) != 0 || wide(u32(5)) != 0) { return 6; }
            return 0;
        }
    )", g_testOptLevel);
    // 0 is correct; otherwise the number of the first group that disagreed.
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// `c == 32 || c == 9 || c == 10 || c == 13` lowers to a chain of four blocks testing one
// value; the chain fold turns it into a range check in the first and a bit test in the second
// (ws_skip's whitespace test). Pinned on IR: four `cmp ; je T ; jmp next` blocks, the last
// falling to F.
TEST_CASE("cfg-simplify SSA: a chain of equality tests on one value becomes a bit test",
          "[cfg][simplify][ssa]") {
    Runtime rt;
    auto fn = intFunction(rt, "is_space", {"c"});
    const VReg v20 = fn->paramVirtRegs[0];
    const VReg rax = physGpr(x64::RAX);

    auto b0 = std::make_unique<BasicBlock>(ISYM("G0"));
    auto b1 = std::make_unique<BasicBlock>(ISYM("G1"));
    auto b2 = std::make_unique<BasicBlock>(ISYM("G2"));
    auto b3 = std::make_unique<BasicBlock>(ISYM("G3"));
    auto bT = std::make_unique<BasicBlock>(ISYM("T"));
    auto bF = std::make_unique<BasicBlock>(ISYM("F"));
    auto cmpTo = [v20](int64_t c) { Instruction i = Instr::cmp_ri(v20, c); i.size = 4; return i; };
    b0->instructions = { cmpTo(32), Instr::je(bT.get()), Instr::jmp(b1.get()) };
    b1->instructions = { cmpTo(9),  Instr::je(bT.get()), Instr::jmp(b2.get()) };
    b2->instructions = { cmpTo(10), Instr::je(bT.get()), Instr::jmp(b3.get()) };
    b3->instructions = { cmpTo(13), Instr::jne(bF.get()), Instr::jmp(bT.get()) };
    bT->instructions = { Instr::mov_ri(rax, 1), Instr::ret() };
    bF->instructions = { Instr::mov_ri(rax, 0), Instr::ret() };
    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&b0, &b1, &b2, &b3, &bT, &bF});
    REQUIRE(simplifyReachable(rt, *cfg));

    int compares = 0, bitTests = 0;
    int64_t mask = 0;
    for (auto& b : cfg->blocks)
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == Op::CMP_RI) ++compares;
            if (in.op == Op::BT_RR) ++bitTests;
            if (in.op == Op::MOV_RI && in.imm > 1) mask = in.imm;
        }
    CHECK(compares == 1);                          // the range check alone
    CHECK(bitTests == 1);
    CHECK(mask == 0x100002600);                    // bits 9, 10, 13, 32: all below 64, so not rebased
}

// Every member, the values either side of the range and the gaps inside it, for the register
// form and the folded-load memory form, at every opt level.
TEST_CASE("cfg-simplify SSA Exec: a compare chain lowered to a bit test keeps membership",
          "[cfg][simplify][ssa][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function sp(int c) -> int { if (c == 32 || c == 9 || c == 10 || c == 13) { return 1; } return 0; }
        function sp_mem(u8* s, int i) -> int {
            if (s[i] == 32 || s[i] == 9 || s[i] == 10 || s[i] == 13) { return 1; }
            return 0;
        }
        function far(i64 c) -> int { if (c == 100 || c == 163 || c == 140) { return 1; } return 0; }
        function main() -> int {
            int in_set = 0;
            for -5..300 : c {
                int want = (int(c) == 32 || int(c) == 9 || int(c) == 10 || int(c) == 13) ? 1 : 0;
                if (sp(int(c)) != want) { return 1; }
                in_set += sp(int(c));
            }
            if (in_set != 4) { return 2; }
            u8<256> buf;
            for 0..256 : k { buf[k] = u8(k); }
            for 0..256 : k {
                int want = (k == 32 || k == 9 || k == 10 || k == 13) ? 1 : 0;
                if (sp_mem(&buf[0], int(k)) != want) { return 3; }
            }
            if (far(i64(100)) != 1 || far(i64(163)) != 1 || far(i64(140)) != 1) { return 4; }
            if (far(i64(99)) != 0 || far(i64(164)) != 0 || far(i64(101)) != 0 || far(i64(-100)) != 0) { return 5; }
            return 0;
        }
    )", g_testOptLevel);
    // 0 is correct; otherwise the number of the first group that disagreed.
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// Several chains into ONE join: jump threading copies the second `||` chain once for each way
// the loop body reaches it (each knowing a different `k`), and every copy folds to a bit test
// into the same T. The fold applies its edits after the scan, so a second chain recording T's
// phi against the first's links would put the first's removed copy back as an input -- an
// undefined value, then a register allocation failure (bindgen_pp's try_match_compound).
TEST_CASE("cfg-simplify SSA Exec: compare chains threaded apart into one join each fold",
          "[cfg][simplify][ssa][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        enum Tok : u8 { Ident, LParen, RParen, LBrace, RBrace, LBracket, RBracket, Comma, Dot, Eq, Num }
        #noinline function scan(const Tok* ks, i64 n) -> int {
            i64 i = 0;
            int depth = 0;
            int acc = 0;
            int elems = 0;
            bool start = true;
            bool closed = false;
            while (i < n) {
                const Tok k = ks[i];
                if (depth == 0 && k == Tok::RBrace) { closed = true; i += 1; break; }
                if (depth == 0 && k == Tok::Comma) { elems += 1; start = true; i += 1; continue; }
                if (start && depth == 0 && k == Tok::Dot && i + 2 < n && ks[i + 1] == Tok::Ident &&
                    ks[i + 2] == Tok::Eq) {
                    i += 3;
                    start = false;
                    continue;
                }
                start = false;
                if (k == Tok::LBrace || k == Tok::LParen || k == Tok::LBracket) { depth += 1; }
                if (k == Tok::RBrace || k == Tok::RParen || k == Tok::RBracket) {
                    depth -= 1;
                    if (depth < 0) { return -1; }
                }
                if (k != Tok::Comma) { acc += depth + 1; }
                i += 1;
            }
            if (!closed) { return -2; }
            return acc * 100 + elems;
        }
        function main() -> int {
            Tok<14> ks = [Tok::Num, Tok::LParen, Tok::Num, Tok::Comma, Tok::Num, Tok::RParen, Tok::Comma,
                          Tok::Dot, Tok::Ident, Tok::Eq, Tok::LBrace, Tok::Num, Tok::RBrace, Tok::RBrace];
            if (scan(&ks[0], 14) != 1301) { return 1; }
            Tok<4> open = [Tok::LBracket, Tok::Num, Tok::RBracket, Tok::Num];
            if (scan(&open[0], 4) != -2) { return 2; }
            Tok<2> inner = [Tok::LParen, Tok::RBrace];   // the brace closes the paren's depth, not the list
            if (scan(&inner[0], 2) != -2) { return 3; }
            Tok<1> under = [Tok::RParen];
            if (scan(&under[0], 1) != -1) { return 4; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

TEST_CASE("cfg-simplify SSA Exec: a hoisted common value keeps both arms' results",
          "[cfg][simplify][ssa][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function f(size_t n, size_t d, bool c) -> size_t {
            if (c) { return (n + 1) * 3 + n / d; }
            return (n + 1) * 5 + n / d;
        }
        function main() -> int {
            if (f(4294967301, 3, true) != 12884901906 + 1431655767) { return 1; }
            if (f(9, 2, false) != 54) { return 2; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// A value whose only use is a register argument is coloured into that argument's register.
// CC lowering writes the `mov rcx, v` only after colouring, so the colourer never sees the
// copy it could remove. string's destructor is this shape: `free(p - 16)` as
// `sub rax, 16 ; mov rcx, rax`, where `lea rcx, [rax - 16]` is the whole job. The claim
// is on the instruction that last writes the argument register before the call.
TEST_CASE("SSA colouring: a call argument's value is computed into its argument register",
          "[cfg][regalloc][ssa]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        function f(u8** h) -> void {
            u8* p = *h;
            if (p !=@ null) { free(p -@ 16); }
        }
        function main() -> int { return 0; }
    )", "f");
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));

    const VReg arg0 = physGpr(x64::PARAM_REG[0]);
    int calls = 0;
    for (auto& b : cfg->blocks) {
        const auto& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            if (ins[i].op != OpRegistry::CALL) continue;
            ++calls;
            const Instruction* writer = nullptr;
            for (size_t j = i; j > 0; --j)
                if (InstrAccess::getDef(ins[j - 1]) == arg0) { writer = &ins[j - 1]; break; }
            REQUIRE(writer);
            INFO("argument written by " << renderInstr(*writer));
            CHECK(InstrAccess::copySource(*writer) == NO_REG);
        }
    }
    CHECK(calls == 1);
}

// Tail-call lowering must erase the call's result extension wherever its scan stepped over
// it. The scan accepts NOPs, epilogue ops and the extension between the CALL and the RET in
// any order; an erase walking forward from the call and stopping at the first instruction
// not defining the result would, after a NOP (a deleted copy) right after the call, leave
// `movzx rax, ax` behind, reading RAX in front of the TAIL_JMP before anything here wrote
// it. PHORM_VERIFY sees it once call arguments are coloured into their argument registers
// (nothing writes RAX ahead of the call).
TEST_CASE("TCO lowering: no result extension survives in front of the tail jump",
          "[cfg][tco][ssa]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        struct Cell { u8 ch; u8 style; }
        #noinline function Cell(u8 c, u8 s) -> Cell { Cell r; r.ch = c; r.style = s; return r; }
        struct Buf { i32 cols; Cell* cells; }
        function cell_at(Buf* b, i32 col) -> Cell {
            if (col < 0 || col >= b.cols) { return Cell(u8(0), u8(0)); }
            return *(b.cells +@ col);
        }
        function main() -> int { return 0; }
    )", "cell_at");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);

    int tailJumps = 0;
    for (auto& b : cfg->blocks) {
        const auto& ins = b->irBlock->instructions;
        if (ins.empty() || ins.back().op != OpRegistry::TAIL_JMP) continue;
        ++tailJumps;
        for (const Instruction& in : ins) {
            INFO("in the tail-jump block: " << renderInstr(in));
            CHECK_FALSE((in.op == Op::MOVX_RR && in.rd == physGpr(x64::RAX) && in.rs1 == physGpr(x64::RAX)));
        }
    }
    CHECK(tailJumps == 1);
}

// "Same value" walks step only through VALUE copies (InstrAccess::valueCopySource: full width,
// same register class). A 32-bit `mov` zero-extends, so `v31 = mov32 v20` is NOT v20 above
// bit 31. Comparing phi inputs by an origin walk that follows any MOV_RR, foldTrivialPhis
// would read `phi(v31, v20)` as trivial and replace it with a copy of v20 -- the upper half
// the narrow arm cleared coming back on that path.
//
//   E: cmp v20, 0 ; je A ; jmp B
//   A: v31 = mov32 v20 ; jmp J
//   B: jmp J
//   J: v40 = phi(A: v31, B: v20) ; ret v40
TEST_CASE("cfg-simplify SSA: a phi of a value and its 32-bit move is not trivial",
          "[cfg][simplify][ssa]") {
    Runtime rt;
    auto fn = intFunction(rt, "narrow_phi", {"p"});
    const VReg v20 = fn->paramVirtRegs[0];
    VReg v31, v40;
    mintGprs(*fn, {&v31, &v40});
    const VReg rax = physGpr(x64::RAX);
    auto bE = std::make_unique<BasicBlock>(ISYM("E"));
    auto bA = std::make_unique<BasicBlock>(ISYM("A"));
    auto bB = std::make_unique<BasicBlock>(ISYM("B"));
    auto bJ = std::make_unique<BasicBlock>(ISYM("J"));
    Instruction narrow = Instr::mov_rr(v31, v20);
    narrow.size = 4;
    bE->instructions = { Instr::cmp_ri(v20, 0), Instr::je(bA.get()), Instr::jmp(bB.get()) };
    bA->instructions = { narrow, Instr::jmp(bJ.get()) };
    bB->instructions = { Instr::jmp(bJ.get()) };
    bJ->instructions = { Instr::phi(v40, {v31, v20}), Instr::mov_rr(rax, v40), Instr::ret() };
    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&bE, &bA, &bB, &bJ});
    requireFirstPred(*cfg, "J", "A");
    simplifyReachable(rt, *cfg);

    const Instruction& def40 = liveDefOf(*cfg, v40);
    INFO("v40 is " << renderInstr(def40));
    CHECK_FALSE((InstrAccess::copySource(def40) == v20));
}

// LLVM's EliminateDuplicatePHINodes, on string.ensure_capacity's `inline.exit.14` shape: two
// phis that receive one value on every edge -- here two separate `mov v, 0` on one edge and
// the same v21 on the other -- are one value, so the second becomes a copy of the first.
//
//   E: cmp v20, 0 ; je A ; jmp B
//   A: v31 = 0 ; v32 = 0 ; jmp J
//   B: jmp J
//   J: v40 = phi(A: v31, B: v21) ; v41 = phi(A: v32, B: v21) ; ret v40 + v41
TEST_CASE("cfg-simplify SSA: a phi with another's inputs on every edge is a copy of it",
          "[cfg][simplify][ssa]") {
    Runtime rt;
    auto fn = intFunction(rt, "dup_phi", {"p", "q"});
    const VReg v20 = fn->paramVirtRegs[0];
    const VReg v21 = fn->paramVirtRegs[1];
    VReg v31, v32, v40, v41, v42;
    mintGprs(*fn, {&v31, &v32, &v40, &v41, &v42});
    const VReg rax = physGpr(x64::RAX);
    auto bE = std::make_unique<BasicBlock>(ISYM("E"));
    auto bA = std::make_unique<BasicBlock>(ISYM("A"));
    auto bB = std::make_unique<BasicBlock>(ISYM("B"));
    auto bJ = std::make_unique<BasicBlock>(ISYM("J"));
    bE->instructions = { Instr::cmp_ri(v20, 0), Instr::je(bA.get()), Instr::jmp(bB.get()) };
    bA->instructions = { Instr::mov_ri(v31, 0), Instr::mov_ri(v32, 0), Instr::jmp(bJ.get()) };
    bB->instructions = { Instr::jmp(bJ.get()) };
    bJ->instructions = { Instr::phi(v40, {v31, v21}), Instr::phi(v41, {v32, v21}),
                         Instr::add_rr(v42, v40, v41), Instr::mov_rr(rax, v42), Instr::ret() };
    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&bE, &bA, &bB, &bJ});
    requireFirstPred(*cfg, "J", "A");
    simplifyReachable(rt, *cfg);

    const Instruction& def41 = liveDefOf(*cfg, v41);
    INFO("v41 is " << renderInstr(def41));
    CHECK(InstrAccess::copySource(def41) == v40);
}

// A switch lowered to a compare chain whose LAST case goes where the default does (an empty
// case: both are the switch's merge) would make that chain block `cmp ; je merge ; jmp merge`
// -- two edges from one block into one, which the CFG's successor set records as one. Out of
// SSA, the merge phi's copy for that edge would go in front of the `jmp`, so the `je` path
// enters the merge with the copy's register unwritten (an overlap the colorer cannot see).
// The chain block is one `jmp`. Pinned by the verifier's `parallel-edge` after every pass: in
// this function a later pass folds the edge away, in others it survives.
const char* kSwitchLastCaseIsDefault = R"(
enum Role { Alone, Call, Answer, Excluded }
#noinline function role_of(int k) -> Role {
    if (k == 0) { return Role::Alone; }
    if (k == 1) { return Role::Call; }
    if (k == 2) { return Role::Answer; }
    return Role::Excluded;
}
#noinline function roles(int* kinds, int n) -> i64 {
    i64 acc = i64(0);
    i64 last = i64(5);
    for 0..n : i {
        switch (role_of(kinds[i])) {
            case Role::Alone: { last = i64(i); }
            case Role::Call: { last += i64(3); }
            case Role::Answer: { acc += last; }
            case Role::Excluded: { }
        }
        acc += last;
    }
    return acc;
}
#noinline function roles_ref(int* kinds, int n) -> i64 {
    i64 acc = i64(0);
    i64 last = i64(5);
    for 0..n : i {
        const int k = kinds[i];
        if (k == 0) { last = i64(i); }
        else if (k == 1) { last += i64(3); }
        else if (k == 2) { acc += last; }
        acc += last;
    }
    return acc;
}
function main() -> int {
    int<64> kinds;
    for 0..64 : i { kinds[i] = int((i * 7 + i / 5) % 5); }
    return int(roles(&kinds[0], 64) - roles_ref(&kinds[0], 64));
}
)";

TEST_CASE("cfg-simplify SSA: a switch's last case going to the default is one jump",
          "[cfg][simplify][ssa]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kSwitchLastCaseIsDefault, "roles");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);   // `parallel-edge` after each pass
}

TEST_CASE("cfg-simplify SSA Exec: a switch whose last case is the default keeps its values",
          "[cfg][simplify][ssa][exec]") {
    Runtime rt;
    auto r = rt.run(kSwitchLastCaseIsDefault, g_testOptLevel);   // 0 is correct
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// A bool both branched on and returned, from a compare of an `#asm` result. The asm's output
// arrives as `mov v, rax` and the return leaves as `mov rax, live`: RAX is defined twice, so
// a copy map keyed by destination would read the asm result as a copy of the bool. The setcc
// fold would then rewrite the `!live` test to the compare that produced the bool, and every
// later sweep rewrite it to the same compare again and report a change -- the pass never
// finishing (net.io_cancel_attach, whose atomic load is an `#asm`).
static const char* const kSetccOfAsmResult = R"(
import atomic;
struct Box { atomic<int> requested; int hits; }
#noinline function poke(Box* b) -> void { b.hits += 1; }
#noinline function attach(Box* b) -> bool {
    bool live = load(&b.requested) == 0;
    if (!live) { poke(b); }
    return live;
}
function main() -> int {
    Box b;
    if (!attach(&b)) { return 1; }
    store(&b.requested, 1);
    if (attach(&b)) { return 2; }
    return b.hits - 1;
}
)";

TEST_CASE("cfg-simplify SSA: a bool read through a physical register is not its copy",
          "[cfg][simplify][ssa][atomic]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kSetccOfAsmResult, "attach");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);
}

TEST_CASE("cfg-simplify SSA Exec: a bool of an asm result branches on its own value",
          "[cfg][simplify][ssa][atomic][exec]") {
    Runtime rt;
    auto r = rt.run(kSetccOfAsmResult, g_testOptLevel);   // 0 is correct
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// An iterator's end test, `it != end` with end = (0, 0): inlined, it is two blocks testing two
// values against zero toward the loop body, and the first of them -- `node != 0` -- stays in
// the loop either way, so every step pays a branch that neither does work nor decides the exit.
// The zero-test fold makes it one test of `node | pos`, so the loop header is one block and
// the rotator moves the test to the bottom (oset's walk_cond, whose iterator compares the
// same way).
const char* kTwoValueEndTest = R"(
    struct It { i64 node; i64 pos; }
    operator ==(const It* a, const It* b) -> bool { return a.node == b.node && a.pos == b.pos; }
    operator !=(const It* a, const It* b) -> bool { return !(*a == *b); }
    function end_it() -> It { It e; return e; }
    #noinline function walk(const i64* next, i64 start) -> i64 {
        It it;
        it.node = start;
        it.pos = 2;
        i64 s = 0;
        while (it != end_it()) {
            s += it.node * 3 + it.pos;
            if (it.pos > 0) { it.pos -= 1; } else { it.node = next[it.node]; it.pos = it.node & 3; }
        }
        return s;
    }
    function main() -> int {
        i64<8> next;
        for 0..8 : i { next[i] = (i64(i) * 5 + 3) & 7; }
        next[2] = 0;
        i64 s = 0;
        i64 node = 6;
        i64 pos = 2;
        while (node != 0 || pos != 0) {
            s += node * 3 + pos;
            if (pos > 0) { pos -= 1; } else { node = next[node]; pos = node & 3; }
        }
        return walk(&next[0], i64(6)) == s ? 0 : 1;
    }
)";

TEST_CASE("cfg-simplify SSA Exec: a two-value end test is one decision per step",
          "[cfg][simplify][ssa][exec]") {
    {
        Runtime rt;
        auto r = rt.run(kTwoValueEndTest, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 0);
    }
    if (g_testOptLevel != OptLevel::O2) return;
    Runtime rt;
    auto cfg = cfgAfterO2(rt, kTwoValueEndTest, "walk");
    REQUIRE_FALSE(cfg->loops.empty());
    // No block in a loop is only a compare and a branch that stays in the loop.
    for (auto& b : cfg->blocks) {
        if (!b->reachable || !b->irBlock || !b->loop) continue;
        bool onlyTest = true;
        for (const Instruction& in : b->irBlock->instructions) {
            const Op op = in.op;
            if (op == OpRegistry::NOP || op == OpRegistry::PHI) continue;
            if (op != Op::CMP_RI && op != Op::CMP_RR && op != Op::TEST_RR && op != Op::X86_JMP &&
                !isCondJumpOp(op))
                onlyTest = false;
        }
        bool staysIn = true;
        for (const CFGBlock* s : b->successors)
            if (!b->loop->contains(s)) staysIn = false;
        INFO(blockId(b.get()));
        CHECK_FALSE((onlyTest && staysIn));
    }
}

// The blocks that only continue the one before them: a single predecessor that has no other
// successor. Inlining leaves one per expanded body.
static size_t straightLineLinks(const CFG& cfg) {
    size_t links = 0;
    for (auto& b : cfg.blocks)
        if (b->reachable && b->predecessors.size() == 1 && b->predecessors[0] != b.get() &&
            b->predecessors[0]->successors.size() == 1)
            ++links;
    return links;
}

// Each call expands to a body ending in a block of its own, so main is a row of them, with a
// loop whose body is another row.
static const char* const kInlinedCallsMain = R"(
    #inline function a(int x) -> int { return x * 3 + 1; }
    #inline function b(int x) -> int { return a(x) + a(x + 2); }
    #inline function c(int x) -> int { return b(x) - a(x) + b(x + 1); }
    function main() -> int {
        int s = c(1);
        for (int i = 0; i < 4; ++i) { s += c(i); }
        return s + b(s);
    }
)";

// A row of any length merges whole in one call. Merging one link of it per call would have the
// driver run every other rule again for each.
TEST_CASE("cfg-simplify: one call merges a straight line of any length", "[cfg][simplify]") {
    {
        Runtime rt;
        auto cfg = buildCFGForMain(rt, kInlinedCallsMain);
        REQUIRE(cfg);
        AnalysisManager am(rt.callables);
        am.getResult<ReachabilityAnalysis>(*cfg);
        REQUIRE(straightLineLinks(*cfg) > 4);
        CHECK(mergeBlockIntoPredecessor(*cfg));
        CHECK(straightLineLinks(*cfg) == 0);
        CHECK_FALSE(mergeBlockIntoPredecessor(*cfg));
    }
    // The SSA form, the loop's phis following the blocks they read from.
    Runtime rt;
    auto cfg = buildSsaCfg(rt, kInlinedCallsMain);
    REQUIRE(cfg);
    REQUIRE(straightLineLinks(*cfg) > 4);
    CHECK(mergeBlockIntoPredecessorSSA(*cfg));
    CHECK(straightLineLinks(*cfg) == 0);
    requireValidSsa(*cfg);
    CHECK_FALSE(mergeBlockIntoPredecessorSSA(*cfg));
}

TEST_CASE("cfg-simplify Exec: merged rows of inlined calls keep the program's result", "[cfg][simplify][exec]") {
    // a(x) = 3x + 1, b(x) = 6x + 8, c(x) = 9x + 21: s = 30 + (21 + 30 + 39 + 48) = 168.
    Runtime rt;
    auto r = rt.run(kInlinedCallsMain, g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(r.value() == 168 + 6 * 168 + 8);
}

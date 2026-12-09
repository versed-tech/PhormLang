// insertOnEdge must keep EVERY phi in the function aligned with its predecessors,
// not only the split edge's successor's.
//
// THE HAZARD. Splitting a critical edge calls rebuildEdges, which re-derives every
// block's predecessor list in block order. Snapshotting and realigning only `succ`'s
// phis, insertOnEdge would leave a phi elsewhere whose predecessor list had been in
// another order with positional callArgs against a reordered list: a loop header
// reading the preheader's operand off the back edge (as when fixPhiReloadSlots splits
// a critical edge in bindgen_pp.preprocess_tokens: ssa-def-not-dominating on loop
// headers two blocks from the split).
//
//   entry: je A / jmp B
//   A:     v31 = 1;           jmp S
//   B:     v32 = 2; je S / jmp L        B -> S is critical
//   S:     v40 = phi(A: v31, B: v32);   ret v40
//   L:     v50 = phi(L: v51, B: v32)    predecessors deliberately [L, B]
//          v51 = v50 + 1; jl L / jmp X
//   X:     ret v51

#include <inphorm/x64_regs.h>   // x64::RAX

#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/live_range_split.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <algorithm>
#include <memory>

// The value a block's single phi receives from `pred`.
static VReg phiArgFrom(CFGBlock* blk, CFGBlock* pred) {
    const Instruction& phi = blk->irBlock->instructions[0];
    REQUIRE(phi.op == OpRegistry::PHI);
    REQUIRE(phi.callArgs.size() == blk->predecessors.size());
    for (size_t i = 0; i < blk->predecessors.size(); ++i)
        if (blk->predecessors[i] == pred) return phi.callArgs[i];
    return NO_REG;
}

TEST_CASE("insertOnEdge: a split keeps phis in OTHER blocks aligned with their predecessors",
          "[cfg][insert_on_edge]") {
    Runtime rt;
    auto fn = intFunction(rt, "split_keeps_phis", {"p"});
    const VReg v20 = fn->paramVirtRegs[0];
    VReg v31, v32, v40, v50, v51, v60;
    mintGprs(*fn, {&v31, &v32, &v40, &v50, &v51, &v60});

    auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
    auto bA = std::make_unique<BasicBlock>(ISYM("A"));
    auto bB = std::make_unique<BasicBlock>(ISYM("B"));
    auto bS = std::make_unique<BasicBlock>(ISYM("S"));
    auto bL = std::make_unique<BasicBlock>(ISYM("L"));
    auto bX = std::make_unique<BasicBlock>(ISYM("X"));

    entry->instructions.push_back(Instr::cmp_ri(v20, 0));
    entry->instructions.push_back(Instr::je(bA.get()));
    entry->instructions.push_back(Instr::jmp(bB.get()));
    bA->instructions.push_back(Instr::mov_ri(v31, 1));
    bA->instructions.push_back(Instr::jmp(bS.get()));
    bB->instructions.push_back(Instr::mov_ri(v32, 2));
    bB->instructions.push_back(Instr::cmp_ri(v20, 1));
    bB->instructions.push_back(Instr::je(bS.get()));
    bB->instructions.push_back(Instr::jmp(bL.get()));
    bS->instructions.push_back(Instr::phi(v40, {v31, v32}));
    bS->instructions.push_back(Instr::mov_rr(physGpr(x64::RAX), v40));
    bS->instructions.push_back(Instr::ret());
    bL->instructions.push_back(Instr::phi(v50, {v51, v32}));
    bL->instructions.push_back(Instr::add_ri(v51, v50, 1));
    bL->instructions.push_back(Instr::cmp_ri(v51, 10));
    bL->instructions.push_back(Instr::jl(bL.get()));
    bL->instructions.push_back(Instr::jmp(bX.get()));
    bX->instructions.push_back(Instr::mov_rr(physGpr(x64::RAX), v51));
    bX->instructions.push_back(Instr::ret());

    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&entry, &bA, &bB, &bS, &bL, &bX});

    CFGBlock* A = blockNamed(*cfg, "A");
    CFGBlock* B = blockNamed(*cfg, "B");
    CFGBlock* S = blockNamed(*cfg, "S");
    CFGBlock* L = blockNamed(*cfg, "L");
    REQUIRE((A && B && S && L));

    // The rebuild orders L's predecessors [B, L]; put them in the other order, as an
    // earlier edit can leave them, with the phi written against that order.
    REQUIRE(L->predecessors.size() == 2);
    REQUIRE(L->predecessors[0] == B);
    std::swap(L->predecessors[0], L->predecessors[1]);
    std::swap(L->irBlock->predecessors[0], L->irBlock->predecessors[1]);
    REQUIRE(phiArgFrom(L, B) == v32);
    REQUIRE(phiArgFrom(L, L) == v51);

    bool split = false;
    std::vector<Instruction> ins = {Instr::mov_ri(v60, 5)};
    CFGBlock* landed = insertOnEdge(*cfg, B, S, ins, "edge.split", &split,
                                    /*deferRebuild=*/false);
    REQUIRE(split);
    REQUIRE(landed);

    // The edge's own successor: the value that came from B now comes from the split block.
    CHECK(phiArgFrom(S, landed) == v32);
    CHECK(phiArgFrom(S, A) == v31);
    // A block the split never touched: still the preheader's value from B, the
    // loop-carried one from the back edge.
    CHECK(phiArgFrom(L, B) == v32);
    CHECK(phiArgFrom(L, L) == v51);
}

// insertOnEdges splits several critical edges with ONE snapshot, rebuild and realign.
// Three of the four edges below are given, two into one successor and two out of one
// predecessor, so each re-key must touch only its own edge's successor and leave the
// predecessor's other edges where they were:
//
//   entry: je A / jmp B
//   A:     v31 = 1; je S / jmp T       A -> S and A -> T critical
//   B:     v32 = 2; je S / jmp T       B -> S and B -> T critical
//   S:     v40 = phi(A: v31, B: v32);  ret v40
//   T:     v41 = phi(A: v31, B: v32);  ret v41
//
// Given: A -> S, B -> S, B -> T. Left alone: A -> T.
TEST_CASE("insertOnEdges: one batch splits edges sharing a successor and a predecessor",
          "[cfg][insert_on_edge]") {
    Runtime rt;
    auto fn = intFunction(rt, "split_many", {"p"});
    const VReg v20 = fn->paramVirtRegs[0];
    VReg v31, v32, v40, v41, v60, v61, v62;
    mintGprs(*fn, {&v31, &v32, &v40, &v41, &v60, &v61, &v62});

    auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
    auto bA = std::make_unique<BasicBlock>(ISYM("A"));
    auto bB = std::make_unique<BasicBlock>(ISYM("B"));
    auto bS = std::make_unique<BasicBlock>(ISYM("S"));
    auto bT = std::make_unique<BasicBlock>(ISYM("T"));

    entry->instructions.push_back(Instr::cmp_ri(v20, 0));
    entry->instructions.push_back(Instr::je(bA.get()));
    entry->instructions.push_back(Instr::jmp(bB.get()));
    bA->instructions.push_back(Instr::mov_ri(v31, 1));
    bA->instructions.push_back(Instr::cmp_ri(v20, 2));
    bA->instructions.push_back(Instr::je(bS.get()));
    bA->instructions.push_back(Instr::jmp(bT.get()));
    bB->instructions.push_back(Instr::mov_ri(v32, 2));
    bB->instructions.push_back(Instr::cmp_ri(v20, 1));
    bB->instructions.push_back(Instr::je(bS.get()));
    bB->instructions.push_back(Instr::jmp(bT.get()));
    bS->instructions.push_back(Instr::phi(v40, {v31, v32}));
    bS->instructions.push_back(Instr::mov_rr(physGpr(x64::RAX), v40));
    bS->instructions.push_back(Instr::ret());
    bT->instructions.push_back(Instr::phi(v41, {v31, v32}));
    bT->instructions.push_back(Instr::mov_rr(physGpr(x64::RAX), v41));
    bT->instructions.push_back(Instr::ret());

    std::unique_ptr<CFG> cfg = attachAndBuild(*fn, {&entry, &bA, &bB, &bS, &bT});

    CFGBlock* A = blockNamed(*cfg, "A");
    CFGBlock* B = blockNamed(*cfg, "B");
    CFGBlock* S = blockNamed(*cfg, "S");
    CFGBlock* T = blockNamed(*cfg, "T");
    REQUIRE((A && B && S && T));
    REQUIRE(phiArgFrom(S, A) == v31);
    REQUIRE(phiArgFrom(S, B) == v32);

    const std::vector<EdgeInsertResult> r = insertOnEdges(
        *cfg,
        { EdgeInsertion{ A, S, { Instr::mov_ri(v60, 5) } },
          EdgeInsertion{ B, S, { Instr::mov_ri(v61, 6) } },
          EdgeInsertion{ B, T, { Instr::mov_ri(v62, 7) } } },
        "edge.split");
    REQUIRE(r.size() == 3);
    for (const EdgeInsertResult& e : r) {
        REQUIRE(e.split);
        REQUIRE(e.at);
    }
    CHECK(r[0].at != r[1].at);
    CHECK(r[1].at != r[2].at);
    // Each edge block holds its own code and jumps to its own successor.
    CHECK(r[0].at->irBlock->instructions[0].rd == v60);
    CHECK(r[1].at->irBlock->instructions[0].rd == v61);
    CHECK(r[2].at->irBlock->instructions[0].rd == v62);
    CHECK(r[0].at->successors == std::vector<CFGBlock*>{ S });
    CHECK(r[2].at->successors == std::vector<CFGBlock*>{ T });

    // S: both of its incoming edges replaced, each value from its own edge block.
    REQUIRE(S->predecessors.size() == 2);
    CHECK(phiArgFrom(S, r[0].at) == v31);
    CHECK(phiArgFrom(S, r[1].at) == v32);
    // T: B's edge replaced; A's untouched edge still delivers A's value.
    REQUIRE(T->predecessors.size() == 2);
    CHECK(phiArgFrom(T, A) == v31);
    CHECK(phiArgFrom(T, r[2].at) == v32);
}

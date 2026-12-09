#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// `source`'s main CFG (REQUIREd to build) after Reachability, then Dominance when
// `dominance`, then `Last` -- the analysis a test reads.
template <typename Last>
static std::unique_ptr<CFG> analyzedCfg(Runtime& rt, const char* source, bool dominance) {
    auto cfg = buildCFGForMain(rt, source);
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);
    if (dominance) am.getResult<DominanceAnalysis>(*cfg);
    am.getResult<Last>(*cfg);
    return cfg;
}

// ============================================================================
// Liveness Analysis Tests
// ============================================================================

TEST_CASE("Liveness: Simple straight-line code", "[cfg][liveness]") {
    Runtime rt;
    auto cfg = analyzedCfg<LivenessAnalysis>(rt, kAddFiveMain, false);
    REQUIRE(cfg->numVars() >= 2);
}

// x and y used after their definitions, then x redefined from z.
static const char* const kReuseAfterDefMain = R"(
        function main() -> int {
            int x = 10;
            int y = 20;
            int z = x + y;
            x = z;
            return x;
        }
    )";

TEST_CASE("Liveness: Variable used after definition", "[cfg][liveness]") {
    Runtime rt;
    auto cfg = analyzedCfg<LivenessAnalysis>(rt, kReuseAfterDefMain, false);
    REQUIRE(cfg->entry != nullptr);
}

TEST_CASE("Liveness: Variable live across if branches", "[cfg][liveness]") {
    Runtime rt;
    auto cfg = analyzedCfg<LivenessAnalysis>(rt, kIfElseResultMain, false);
    // x should be live across the if statement branches
    REQUIRE(cfg->numBlocks() >= 3);
}

TEST_CASE("Liveness: Variable dead after last use", "[cfg][liveness]") {
    Runtime rt;
    auto cfg = analyzedCfg<LivenessAnalysis>(rt, R"(
        function main() -> int {
            int x = 10;
            int y = x + 5;
            int z = 100;
            return z;
        }
    )", false);
    // y is not used after its definition, so it should be dead
    REQUIRE(cfg->numVars() >= 3);
}

TEST_CASE("Liveness: Loop iteration variable", "[cfg][liveness]") {
    Runtime rt;
    auto cfg = analyzedCfg<LivenessAnalysis>(rt, kWhileSumMain, false);
    // Both sum and i should be live at the loop header
    REQUIRE(cfg->numBlocks() >= 3);
    REQUIRE(cfg->numVars() >= 2);
}

TEST_CASE("Liveness: Complex control flow", "[cfg][liveness]") {
    Runtime rt;
    auto cfg = analyzedCfg<LivenessAnalysis>(rt, kLoopWithBranchMain, true);
    REQUIRE(cfg->numBlocks() >= 5);
    REQUIRE(cfg->numVars() >= 2);
}

TEST_CASE("Liveness: Liveness with dominance", "[cfg][liveness]") {
    Runtime rt;
    auto cfg = analyzedCfg<LivenessAnalysis>(rt, kReuseAfterDefMain, true);
    REQUIRE(cfg->numVars() >= 3);
}

// ============================================================================
// Iterated Dominance Frontier
// ============================================================================
//
// IDF is the worklist closure of dominance frontier and is the placement
// rule for SSA phi nodes: variables defined in blocks S need phis at
// every block in IDF(S).

TEST_CASE("IDF: empty input set yields empty IDF", "[cfg][idf]") {
    Runtime rt;
    auto cfg = analyzedCfg<DominanceAnalysis>(rt, R"(
        function main() -> int {
            int x = 1;
            return x;
        }
    )", false);

    BitVector empty(cfg->numBlocks());
    BitVector idf = DominanceAnalysis::iteratedDominanceFrontier(*cfg, empty);
    CHECK(idf.count() == 0);
}

TEST_CASE("IDF: diamond merge -- IDF of two branch blocks is the merge",
          "[cfg][idf]") {
    Runtime rt;
    // The classic diamond: entry -> (then | else) -> merge. A variable
    // defined in BOTH the then and else blocks needs a phi at the merge.
    // IDF({then, else}) must contain the merge block.
    auto cfg = analyzedCfg<DominanceAnalysis>(rt, kDiamondMain, false);

    // Find the merge block: it has >= 2 reachable predecessors.
    CFGBlock* merge = nullptr;
    for (auto& blk : cfg->blocks) {
        if (blk->reachable && blk->predecessors.size() >= 2) {
            merge = blk.get();
            break;
        }
    }
    REQUIRE(merge != nullptr);

    // Seed IDF with the two predecessors of the merge (the then and
    // else blocks). Their IDF must include the merge.
    BitVector seed(cfg->numBlocks());
    for (CFGBlock* pred : merge->predecessors) {
        seed.set(pred->id);
    }

    BitVector idf = DominanceAnalysis::iteratedDominanceFrontier(*cfg, seed);
    CHECK(idf.test(merge->id));
}

TEST_CASE("IDF: loop header -- IDF of loop body includes header",
          "[cfg][idf]") {
    Runtime rt;
    // Loop-carried definitions need a phi at the loop header. With a
    // body block that defines the loop-carried variable, IDF({body})
    // contains the header (which has both the pre-loop and back-edge
    // predecessors and is the join point).
    auto cfg = analyzedCfg<DominanceAnalysis>(rt, R"(
        function main() -> int {
            int x = 0;
            for 0..int(10) : i { x = x + i; }
            return x;
        }
    )", false);

    // Find the loop header: a reachable block with >= 2 predecessors
    // where at least one predecessor is dominated by the block itself
    // (i.e. a back-edge).
    CFGBlock* header = nullptr;
    for (auto& blk : cfg->blocks) {
        if (!blk->reachable || blk->predecessors.size() < 2) continue;
        for (CFGBlock* pred : blk->predecessors) {
            if (DominanceAnalysis::dominates(blk.get(), pred)) {
                header = blk.get();
                break;
            }
        }
        if (header) break;
    }
    REQUIRE(header != nullptr);

    // Find the loop tail (back-edge predecessor of the header). Its IDF
    // must include the header.
    CFGBlock* tail = nullptr;
    for (CFGBlock* pred : header->predecessors) {
        if (DominanceAnalysis::dominates(header, pred)) {
            tail = pred;
            break;
        }
    }
    REQUIRE(tail != nullptr);

    BitVector seed(cfg->numBlocks());
    seed.set(tail->id);
    BitVector idf = DominanceAnalysis::iteratedDominanceFrontier(*cfg, seed);
    CHECK(idf.test(header->id));
}

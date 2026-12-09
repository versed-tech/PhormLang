#pragma once

// ============================================================================
// Loop Analysis for IRGen2 Register-Based IR
// ============================================================================
//
// Identifies natural loops in the CFG via back edges.
// A back edge is an edge where the target dominates the source.
//
// Populates: cfg.loops, block->isLoopHeader, block->loop
//
// Dependencies: DominanceAnalysis

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


class LoopAnalysis : public Analysis<void> {
public:
    // Depends only on CFG edges (via dominance) → survives instruction-only
    // mutations.
    static constexpr uint32_t kAffectedBy = ChangeKind::Cfg;
    const char* name() const override { return "Loops"; }

    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    // Query: is the block in any loop?
    static bool isInLoop(const CFGBlock* block) {
        return block->loop != nullptr;
    }

    // Query: get loop depth (0 = not in loop)
    static size_t loopDepth(const CFGBlock* block) {
        if (!block->loop) return 0;
        return block->loop->depth();
    }

    // Query: get all loops containing a block (innermost first)
    static std::vector<LoopInfo*> getContainingLoops(const CFGBlock* block) {
        std::vector<LoopInfo*> result;
        LoopInfo* loop = block->loop;
        while (loop) {
            result.push_back(loop);
            loop = loop->parent;
        }
        return result;
    }

    // Every loop, innermost first: each loop's children (recursively) before it. Seeded from
    // the top-level loops only -- cfg.loops is FLAT (every natural loop), so seeding from
    // every entry would visit a nested loop once per enclosing level (LLVM iterates *MLI,
    // which yields top-level loops, and recurses).
    static std::vector<LoopInfo*> loopsInnermostFirst(const CFG& cfg);

private:
    void collectLoopBody(LoopInfo* loop, CFGBlock* source, CFGBlock* header);
    void findExitBlocks(LoopInfo* loop);
    void buildLoopNesting(CFG& cfg);
    void assignLoopsToBlocks(CFG& cfg);
};


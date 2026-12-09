#include <transphorm/cfg/analyses/loops.h>

#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>                 // kLoopMergeLatches

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/cfg_debug.h>

#include <stack>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>


std::vector<DependencyRunner> LoopAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(DominanceAnalysis) };
}

void LoopAnalysis::run(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_PRINT("Loops", "%s: starting\n", cfg.function->name.c_str());

    // Clear existing loop info
    cfg.loops.clear();
    cfg.loopOfHeader.clear();
    for (auto& block : cfg.blocks) {
        block->isLoopHeader = false;
        block->loop = nullptr;
    }

    // Find back edges: edge where succ dominates source
    std::vector<std::pair<CFGBlock*, CFGBlock*>> backEdges;

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        for (CFGBlock* succ : block->successors) {
            if (DominanceAnalysis::dominates(succ, block.get())) {
                backEdges.push_back({block.get(), succ});
            }
        }
    }

    // Build the natural loop for each HEADER, over every back edge into it.
    //
    // One LoopInfo per HEADER, not per BACK EDGE, as the references build it:
    // LLVM builds one Loop per header holding all its latches -- `getLoopLatch()` (singular) walks the
    // header's in-loop predecessors and returns nullptr as soon as it finds a
    // second, which is only meaningful because one Loop owns them all. Muchnick's
    // natural-loop algorithm says the same: the loop of a header is the UNION,
    // over its back edges, of the nodes reaching each source without passing the
    // header.
    //
    // Splitting per back edge yields two LoopInfos over one header for any
    // tail-duplicated diamond, and that is not cosmetic:
    //
    //   * each reports a single latch, so a multi-latch loop is invisible to
    //     anything asking `backEdgeSources.size()`;
    //   * each holds only ITS OWN arm, so the other arm fails `contains()` -- and
    //     block_layout's Ball-Larus in/out test then scores one side of a 50/50
    //     in-loop diamond as a LOOP EXIT (p=0.900 / p=0.100 on binary_search).
    //
    // collectLoopBody accumulates and skips blocks already present, so calling it
    // once per source into a shared LoopInfo builds exactly that union.
    //
    // Flag-gated: every consumer of the loop forest sees the difference.
    static const bool mergeLatches = kLoopMergeLatches.asBool();
    if (mergeLatches) {
        std::vector<CFGBlock*> headerOrder;      // keep construction deterministic
        std::unordered_map<CFGBlock*, LoopInfo*> byHeader;
        for (auto& [source, header] : backEdges) {
            LoopInfo* loop = nullptr;
            auto it = byHeader.find(header);
            if (it == byHeader.end()) {
                auto owned = std::make_unique<LoopInfo>();
                owned->header = header;
                header->isLoopHeader = true;
                loop = owned.get();
                byHeader[header] = loop;
                headerOrder.push_back(header);
                cfg.loops.push_back(std::move(owned));
            } else {
                loop = it->second;
            }
            if (std::find(loop->backEdgeSources.begin(), loop->backEdgeSources.end(),
                          source) == loop->backEdgeSources.end())
                loop->backEdgeSources.push_back(source);
            collectLoopBody(loop, source, header);
        }
        // Exits are computed AFTER the body union: per back edge, the other arm
        // is not yet a member and would be recorded as an exit.
        for (CFGBlock* h : headerOrder) {
            LoopInfo* loop = byHeader[h];
            if (!loop->contains(h)) loop->addBlock(h);
            findExitBlocks(loop);
        }
    } else {
    for (auto& [source, header] : backEdges) {
        auto loop = std::make_unique<LoopInfo>();
        loop->header = header;
        loop->backEdgeSources.push_back(source);
        header->isLoopHeader = true;

        // Collect loop body via reverse DFS from source to header
        collectLoopBody(loop.get(), source, header);

        // Add header to loop blocks
        if (!loop->contains(header)) loop->addBlock(header);

        // Find exit blocks
        findExitBlocks(loop.get());

        cfg.loops.push_back(std::move(loop));
    }
    }

    // Build loop nesting (find parent loops)
    buildLoopNesting(cfg);

    // Assign innermost loop to each block
    assignLoopsToBlocks(cfg);

    for (auto& loop : cfg.loops)
        if (loop->header) cfg.loopOfHeader.emplace(loop->header->irBlock, loop.get());   // first wins

    // PHORM_VERIFY: the indexed answers against a plain search.
    static const bool verify = kVerify.asBool();
    if (verify) {
        const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
        for (auto& L : cfg.loops) {
            for (auto& b : cfg.blocks)
                if (L->contains(b.get()) != (std::find(L->blocks.begin(), L->blocks.end(), b.get()) != L->blocks.end()))
                    throw std::logic_error(std::string("LoopAnalysis: membership of ") + blockId(b.get()) +
                                           " in loop@" + blockId(L->header) + " is wrong in " + fn);
            LoopInfo* parent = nullptr;
            for (auto& L2 : cfg.loops) {
                if (L2.get() == L.get() || L2->header == L->header) continue;
                if (std::find(L2->blocks.begin(), L2->blocks.end(), L->header) == L2->blocks.end()) continue;
                if (!parent || parent->blocks.size() > L2->blocks.size()) parent = L2.get();
            }
            if (parent != L->parent)
                throw std::logic_error(std::string("LoopAnalysis: loop@") + blockId(L->header) +
                                       " has the wrong parent in " + fn);
            LoopInfo* first = nullptr;
            for (auto& L2 : cfg.loops)
                if (L2->header && L2->header->irBlock == L->header->irBlock) { first = L2.get(); break; }
            auto it = cfg.loopOfHeader.find(L->header->irBlock);
            if (it == cfg.loopOfHeader.end() || it->second != first)
                throw std::logic_error(std::string("LoopAnalysis: loopOfHeader is wrong for ") +
                                       blockId(L->header) + " in " + fn);
        }
    }

    CFG_DEBUG_PRINT("Loops", "  found %zu loops\n", cfg.loops.size());
    for (const auto& loop : cfg.loops) {
        CFG_DEBUG_PRINT("Loops", "    header=%s blocks=%zu depth=%zu exits=%zu\n",
            blockId(loop->header).c_str(),
            loop->blocks.size(),
            loop->depth(),
            loop->exitBlocks.size());
    }
}

std::vector<LoopInfo*> LoopAnalysis::loopsInnermostFirst(const CFG& cfg) {
    std::vector<LoopInfo*> ordered;
    std::vector<std::pair<LoopInfo*, size_t>> stack;   // loop, next child to visit
    for (auto& top : cfg.loops) {
        if (top->parent) continue;
        stack.push_back({top.get(), 0});
        while (!stack.empty()) {
            auto& [L, next] = stack.back();
            if (next < L->children.size()) {
                LoopInfo* child = L->children[next++];
                stack.push_back({child, 0});
            } else {
                ordered.push_back(L);
                stack.pop_back();
            }
        }
    }
    return ordered;
}

void LoopAnalysis::collectLoopBody(LoopInfo* loop, CFGBlock* source, CFGBlock* header) {
    // Collect all blocks that can reach source without going through header
    std::stack<CFGBlock*> worklist;

    auto addToLoop = [&](CFGBlock* block) {
        if (block == header) return;
        if (loop->contains(block)) return;
        loop->addBlock(block);
        worklist.push(block);
    };

    addToLoop(source);

    while (!worklist.empty()) {
        CFGBlock* block = worklist.top();
        worklist.pop();

        for (CFGBlock* pred : block->predecessors) {
            addToLoop(pred);
        }
    }
}

void LoopAnalysis::findExitBlocks(LoopInfo* loop) {
    // The header's own exits are found with every other member's: both callers
    // add it to the body first.
    if (!loop->contains(loop->header))
        throw std::logic_error("LoopAnalysis::findExitBlocks: the header is not in the loop body");
    loop->exitBlocks.clear();

    for (CFGBlock* block : loop->blocks) {
        for (CFGBlock* succ : block->successors) {
            if (!loop->contains(succ) &&
                std::find(loop->exitBlocks.begin(), loop->exitBlocks.end(), succ) == loop->exitBlocks.end())
                loop->exitBlocks.push_back(succ);
        }
    }
}

void LoopAnalysis::buildLoopNesting(CFG& cfg) {
    // A loop L1 is nested in L2 if L1's header is in L2's blocks; its parent is the smallest
    // such L2, the first in `loops` order on a tie. Found from each L2's member headers rather
    // than by testing every pair of loops, which would be loops x loops.
    std::unordered_map<const CFGBlock*, std::vector<LoopInfo*>> loopsHeadedBy;
    for (auto& loop : cfg.loops) loopsHeadedBy[loop->header].push_back(loop.get());
    for (auto& loop2 : cfg.loops) {
        for (CFGBlock* b : loop2->blocks) {
            if (b == loop2->header) continue;
            auto it = loopsHeadedBy.find(b);
            if (it == loopsHeadedBy.end()) continue;
            for (LoopInfo* loop1 : it->second)
                if (!loop1->parent || loop1->parent->blocks.size() > loop2->blocks.size())
                    loop1->parent = loop2.get();
        }
    }

    // Build children lists
    for (auto& loop : cfg.loops) {
        if (loop->parent) {
            loop->parent->children.push_back(loop.get());
        }
    }
}

void LoopAnalysis::assignLoopsToBlocks(CFG& cfg) {
    // Assign innermost loop to each block
    for (auto& loop : cfg.loops) {
        for (CFGBlock* block : loop->blocks) {
            if (!block->loop || block->loop->blocks.size() > loop->blocks.size()) {
                block->loop = loop.get();
            }
        }
        if (!loop->header->loop || loop->header->loop->blocks.size() > loop->blocks.size()) {
            loop->header->loop = loop.get();
        }
    }
}


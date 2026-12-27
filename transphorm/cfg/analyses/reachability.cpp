#include <transphorm/cfg/analyses/reachability.h>

#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/block_queue.h>
#include <transphorm/cfg/cfg_debug.h>

#include <string>


void ReachabilityAnalysis::run(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_FUNC("Reachability", cfg.function->name.c_str());

    // Reset all blocks to unreachable
    for (auto& block : cfg.blocks) {
        block->reachable = false;
    }

    if (!cfg.entry) {
        CFG_DEBUG_PRINT("Reachability", "No entry block!\n");
        return;
    }

    // BFS from entry
    BlockQueue worklist(cfg.numBlocks());
    worklist.push(cfg.entry);
    cfg.entry->reachable = true;

    while (!worklist.empty()) {
        CFGBlock* block = worklist.pop();

        for (CFGBlock* succ : block->successors) {
            if (!succ->reachable) {
                succ->reachable = true;
                worklist.push(succ);
            }
        }
    }

    // Count reachable blocks, and NAME the unreachable ones.
    //
    // Not a line per visited block: "reachable" is the overwhelmingly common
    // answer, and at scale such lines bury everything else. What a reader
    // wants from this pass is which blocks did NOT survive, which is usually
    // none and never many, so it is listed in full.
    // The name list is built only when tracing is on: this runs on every
    // compile, and an unreachable block is rare enough that the string would
    // almost always be constructed to hold nothing.
    const bool trace = cfgDebugActive();
    size_t reachableCount = 0;
    std::string dead;
    for (const auto& block : cfg.blocks) {
        if (block->reachable) {
            ++reachableCount;
        } else if (trace) {
            if (!dead.empty()) dead += " ";
            dead += block->label();
        }
    }

    if (dead.empty()) {
        CFG_DEBUG_PRINT("Reachability", "%zu/%zu blocks reachable\n",
                       reachableCount, cfg.blocks.size());
    } else {
        CFG_DEBUG_PRINT("Reachability", "%zu/%zu blocks reachable; unreachable: %s\n",
                       reachableCount, cfg.blocks.size(), dead.c_str());
    }
}


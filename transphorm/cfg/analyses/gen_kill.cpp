#include <transphorm/cfg/analyses/gen_kill.h>

#include <transphorm/ir_core.h>   // Function (the throw names it)

#include <transphorm/cfg/cfg.h>

#include <queue>
#include <stdexcept>
#include <string>

namespace {

// The meet of `b`'s reachable predecessors' out-sets; empty at the entry and for a block with
// no reachable predecessor.
BitVector meetOfPreds(CFG& cfg, CFGBlock* b, size_t width, GenKillMeet meet,
                      const std::vector<BitVector>& out) {
    BitVector r(width);
    if (b == cfg.entry) return r;
    bool any = false;
    for (CFGBlock* p : b->predecessors) {
        if (!p->reachable) continue;
        if (!any) {
            r = out[p->id];
            any = true;
        } else if (meet == GenKillMeet::Intersect) {
            r &= out[p->id];
        } else {
            r |= out[p->id];
        }
    }
    return r;
}

}  // namespace

void solveForwardGenKill(CFG& cfg, size_t width, GenKillMeet meet, const char* who,
                         const std::vector<BitVector>& gen, const std::vector<BitVector>& kill,
                         std::vector<BitVector>& in, std::vector<BitVector>& out) {
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
    std::vector<bool> inWorklist(cfg.numBlocks(), false);
    std::queue<CFGBlock*> worklist;
    for (CFGBlock* b : rpo) {
        if (!b->reachable) continue;
        worklist.push(b);
        inWorklist[b->id] = true;
    }

    while (!worklist.empty()) {
        CFGBlock* b = worklist.front();
        worklist.pop();
        inWorklist[b->id] = false;

        BitVector newIn = meetOfPreds(cfg, b, width, meet, out);
        BitVector newOut = newIn;
        newOut -= kill[b->id];
        newOut |= gen[b->id];
        in[b->id] = std::move(newIn);   // every visit: see the header

        if (newOut != out[b->id]) {
            out[b->id] = std::move(newOut);
            for (CFGBlock* s : b->successors) {
                if (s->reachable && !inWorklist[s->id]) {
                    worklist.push(s);
                    inWorklist[s->id] = true;
                }
            }
        }
    }

    // The invariant a commit gated on `out` would break, enforced in every build: O(blocks * width).
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable) continue;
        BitVector expect = meetOfPreds(cfg, b, width, meet, out);
        if (in[b->id] == expect) continue;
        std::string detail = std::string(who) + ": in-set != " +
            (meet == GenKillMeet::Intersect ? "intersect" : "union") +
            "(preds' out) at b" + std::to_string(b->id) + " in " +
            (cfg.function ? cfg.function->name.c_str() : "?") + "\n  diff bits: ";
        int diffs = 0;
        for (size_t i = 0; i < width; ++i) {
            bool have = in[b->id].test(i);
            bool want = expect.test(i);
            if (have == want) continue;
            detail += "b" + std::to_string(i) + "(have=" + std::to_string(have) + "/want=" +
                      std::to_string(want) + ") ";
            if (++diffs >= 8) { detail += "..."; break; }
        }
        throw std::runtime_error(detail);
    }
}

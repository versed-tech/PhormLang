#include <transphorm/cfg/analyses/gen_kill.h>

#include <transphorm/ir_core.h>   // Function (the throw names it)

#include <transphorm/cfg/bit_matrix.h>
#include <transphorm/cfg/block_queue.h>
#include <transphorm/cfg/cfg.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// Writes the meet of `b`'s reachable predecessors' out-sets to `r`; empty at the entry and for
// a block with no reachable predecessor.
static void meetOfPreds(const CFG& cfg, const CFGBlock* b, GenKillMeet meet, const BitMatrix& out,
                        uint64_t* r) {
    const size_t numWords = out.rowWords;
    bool any = false;
    if (b != cfg.entry)
        for (const CFGBlock* p : b->predecessors) {
            if (!p->reachable) continue;
            const uint64_t* from = out.row(p->id);
            if (!any) {
                std::copy(from, from + numWords, r);
                any = true;
            } else if (meet == GenKillMeet::Intersect) {
                for (size_t w = 0; w < numWords; ++w) r[w] &= from[w];
            } else {
                for (size_t w = 0; w < numWords; ++w) r[w] |= from[w];
            }
        }
    if (!any) std::fill(r, r + numWords, uint64_t{0});
}

void solveForwardGenKill(CFG& cfg, GenKillMeet meet, const char* who, const BitMatrix& gen,
                         const BitMatrix& kill, BitMatrix& in, BitMatrix& out) {
    const size_t width = gen.rowBits;
    for (const BitMatrix* m : { &gen, &kill, static_cast<const BitMatrix*>(&in), static_cast<const BitMatrix*>(&out) })
        if (m->rowBits != width || m->numRows != cfg.numBlocks())
            throw std::logic_error(std::string(who) + ": a gen/kill matrix does not have a row per block, all of one width");
    const size_t numWords = gen.rowWords;
    BlockQueue worklist(cfg.numBlocks());
    for (CFGBlock* b : cfg.reversePostOrder())
        if (b->reachable) worklist.push(b);

    while (!worklist.empty()) {
        CFGBlock* b = worklist.pop();

        uint64_t* inRow = in.row(b->id);
        meetOfPreds(cfg, b, meet, out, inRow);   // committed every visit: see the header

        const uint64_t* genRow = gen.row(b->id);
        const uint64_t* killRow = kill.row(b->id);
        uint64_t* outRow = out.row(b->id);
        bool outChanged = false;
        for (size_t w = 0; w < numWords; ++w) {
            const uint64_t word = genRow[w] | (inRow[w] & ~killRow[w]);
            outChanged = outChanged || word != outRow[w];
            outRow[w] = word;
        }
        if (outChanged)
            for (CFGBlock* s : b->successors)
                if (s->reachable) worklist.push(s);
    }

    // The invariant a commit gated on `out` would break, enforced in every build: O(blocks * width).
    std::vector<uint64_t> expected(numWords);
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable) continue;
        meetOfPreds(cfg, b, meet, out, expected.data());
        const BitVectorView expect(expected.data(), width);
        if (in.view(b->id) == expect) continue;
        std::string detail = std::string(who) + ": in-set != " +
            (meet == GenKillMeet::Intersect ? "intersect" : "union") +
            "(preds' out) at b" + std::to_string(b->id) + " in " +
            (cfg.function ? cfg.function->name.c_str() : "?") + "\n  diff bits: ";
        int diffs = 0;
        for (size_t i = 0; i < width; ++i) {
            bool have = in.test(b->id, i);
            bool want = expect.test(i);
            if (have == want) continue;
            detail += "b" + std::to_string(i) + "(have=" + std::to_string(have) + "/want=" +
                      std::to_string(want) + ") ";
            if (++diffs >= 8) { detail += "..."; break; }
        }
        throw std::runtime_error(detail);
    }
}

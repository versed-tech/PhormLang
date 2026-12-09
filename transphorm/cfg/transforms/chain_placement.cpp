// Derived from LLVM's llvm/lib/CodeGen/MachineBlockPlacement.cpp (the chain builder, the loop
// top choice, loop rotation and the trellis rule), rewritten for this IR. LLVM is licensed under
// the Apache License v2.0 with LLVM Exceptions (https://llvm.org/LICENSE.txt); see
// THIRD_PARTY_NOTICES.
#include <transphorm/cfg/transforms/chain_placement.h>

#include <transphorm/cfg_pass_timer.h>      // CFG_PASS_TIME
#include <transphorm/ir_core.h>             // Function
#include <transphorm/op_registry.h>         // OpRegistry::SWITCH_BR
#include <transphorm/phorm_flags.h>         // the layout-* flags

#include <transphorm/cfg/analyses/block_frequency.h>
#include <transphorm/cfg/analyses/branch_probability.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/block_layout.h>   // copyBbRefusal
#include <transphorm/cfg/transforms/cfg_edit.h>       // cfgMakeBlock, cfgRetargetEdges

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// A run of blocks laid out back to back. `pending` counts the in-scope edges into it from
// other chains whose source is not placed yet; at 0 the chain may be placed.
struct LayoutChain {
    std::vector<CFGBlock*> blocks;
    int pending = 0;
};

// What a chain grows within: a loop's blocks (null: the whole function; a block copy joins
// it), and the block it was started from, an edge back to which never counts as an entry.
struct GrowScope {
    std::unordered_set<CFGBlock*>* loop = nullptr;
    CFGBlock* start = nullptr;
    bool has(CFGBlock* b) const { return !loop || loop->count(b) != 0; }
};

class ChainPlacer {
public:
    explicit ChainPlacer(CFG& cfg);
    std::vector<BasicBlock*> place();

private:
    // A successor edge weighed by its frequency, for the trellis choice.
    struct Edge {
        uint64_t weight;
        CFGBlock* from;
        CFGBlock* to;
    };

    static constexpr double kHot = 0.80;        // a successor this likely is taken outright
    static constexpr size_t kPredLimit = 16;    // more predecessors than this: no waiting

    CFG& cfg_;
    Function* fn_;
    std::vector<std::unique_ptr<LayoutChain>> chains_;
    std::unordered_map<CFGBlock*, LayoutChain*> owner_;
    std::vector<CFGBlock*> ready_;                          // chain heads that may be placed
    std::unordered_map<CFGBlock*, CFGBlock*> decided_;      // a block's successor, decided ahead
    std::unordered_map<CFGBlock*, size_t> cfgIndex_;        // cfg.blocks positions (first loop grow)
    std::vector<CFGBlock*> scopedList_;                     // a loop grow's blocks, cfg.blocks order
    size_t unplacedCursor_ = 0;
    bool trace_ = false;

    static double prob(const CFGBlock* a, const CFGBlock* b) { return BranchProbabilityAnalysis::edgeProb(a, b); }
    static uint64_t edge(const CFGBlock* a, const CFGBlock* b) { return BlockFrequencyAnalysis::edgeFreq(a, b); }
    static bool isSuccessor(const CFGBlock* a, const CFGBlock* b) {
        return std::find(a->successors.begin(), a->successors.end(), b) != a->successors.end();
    }
    LayoutChain* chainOf(CFGBlock* b) const { return owner_.at(b); }
    static CFGBlock* headOf(const LayoutChain* c) { return c->blocks.front(); }
    static CFGBlock* tailOf(const LayoutChain* c) { return c->blocks.back(); }
    bool isHead(CFGBlock* b) const { return headOf(chainOf(b)) == b; }
    bool isTail(CFGBlock* b) const { return tailOf(chainOf(b)) == b; }
    const char* fnName() const { return fn_->name.c_str(); }
    std::string render(const LayoutChain* c) const;

    void traceFrequencies() const;
    void append(LayoutChain* c, LayoutChain* s);
    void countPending(CFGBlock* b, std::unordered_set<LayoutChain*>& counted, const GrowScope& scope);
    void releaseSuccessors(LayoutChain* x, const GrowScope& scope);
    void grow(LayoutChain* c, const GrowScope& scope);
    void placeLoop(LoopInfo* lp, CFGBlock* entry);

    double viableSuccessors(CFGBlock* b, LayoutChain* c, const GrowScope& scope, std::vector<CFGBlock*>& out) const;
    CFGBlock* bestSuccessor(CFGBlock* b, LayoutChain* c, const GrowScope& scope, CFGBlock*& late);
    const char* betterPredFor(CFGBlock* b, CFGBlock* s, double adj, double real, LayoutChain* c,
                              const GrowScope& scope) const;
    static bool sameSuccessorSet(CFGBlock* p, const std::unordered_set<CFGBlock*>& set);
    bool formsTrellis(CFGBlock* b, const std::vector<CFGBlock*>& viable, LayoutChain* c, const GrowScope& scope) const;
    CFGBlock* trellisPick(CFGBlock* b, const std::vector<CFGBlock*>& viable, LayoutChain* c, const GrowScope& scope);
    CFGBlock* bestReady(LayoutChain* c);
    CFGBlock* firstUnplacedHead(LayoutChain* c, const GrowScope& scope);
    CFGBlock* connectingCopy(CFGBlock* b, LayoutChain* c, const GrowScope& scope, CFGBlock*& follow);

    CFGBlock* hottestExit(LoopInfo* lp, const std::unordered_set<CFGBlock*>& blocks, uint64_t& freq) const;
    CFGBlock* loopTop(LoopInfo* lp, const std::unordered_set<CFGBlock*>& blocks);
    CFGBlock* betterTop(CFGBlock* old, LoopInfo* lp, const std::unordered_set<CFGBlock*>& blocks) const;
    static bool wouldStealFallthrough(CFGBlock* bottom, CFGBlock* oldTop);
    uint64_t topGain(CFGBlock* newTop, CFGBlock* oldTop, CFGBlock* exitP,
                     const std::unordered_set<CFGBlock*>& blocks) const;
    bool sitsRightBefore(CFGBlock* a, CFGBlock* b) const;
    bool fallsIntoTop(CFGBlock* p, CFGBlock* top, const std::unordered_set<CFGBlock*>& blocks,
                      bool outsideRivalsOnly) const;
    uint64_t entryFallthroughFreq(CFGBlock* top, const std::unordered_set<CFGBlock*>& blocks) const;
    bool entersByFallthrough(CFGBlock* top, const std::unordered_set<CFGBlock*>& blocks) const;
    void rotateForExit(LayoutChain* lc, CFGBlock* exit, uint64_t exitFreq,
                       const std::unordered_set<CFGBlock*>& blocks, CFGBlock* entry);
};

ChainPlacer::ChainPlacer(CFG& cfg) : cfg_(cfg), fn_(cfg.function) {
    chains_.reserve(cfg_.blocks.size());
    owner_.reserve(cfg_.blocks.size());
    for (auto& cb : cfg_.blocks) {
        chains_.push_back(std::make_unique<LayoutChain>());
        chains_.back()->blocks.push_back(cb.get());
        owner_[cb.get()] = chains_.back().get();
    }
    trace_ = cfgDebugActive();
}

std::string ChainPlacer::render(const LayoutChain* c) const {
    std::string s = "[";
    for (size_t i = 0; i < c->blocks.size(); ++i) {
        if (i) s += ",";
        s += blockId(c->blocks[i]);
    }
    return s + "]";
}

// Every decision reads these; when the order surprises, they are the first thing to check.
void ChainPlacer::traceFrequencies() const {
    if (!trace_) return;
    for (auto& cb : cfg_.blocks) {
        std::string out;
        for (CFGBlock* s : cb->successors) {
            char buf[64];
            snprintf(buf, sizeof(buf), " %s(p=%.3f)", blockId(s).c_str(), prob(cb.get(), s));
            out += buf;
        }
        CFG_DEBUG_PRINT("BlockLayout", "[place-freq] %s: %-16s freq=%llu succ:%s\n", fnName(),
                        blockId(cb.get()).c_str(), static_cast<unsigned long long>(cb->frequency), out.c_str());
    }
}

void ChainPlacer::append(LayoutChain* c, LayoutChain* s) {
    for (CFGBlock* b : s->blocks) owner_[b] = c;
    c->blocks.insert(c->blocks.end(), s->blocks.begin(), s->blocks.end());
    s->blocks.clear();
}

// Adds b's chain's in-scope entries from other chains to its pending count (not reset first:
// an inner loop's leftover count carries), once per chain; a chain with none is ready.
void ChainPlacer::countPending(CFGBlock* b, std::unordered_set<LayoutChain*>& counted, const GrowScope& scope) {
    LayoutChain* c = chainOf(b);
    if (!counted.insert(c).second) return;
    for (CFGBlock* m : c->blocks)
        for (CFGBlock* p : m->predecessors)
            if (scope.has(p) && chainOf(p) != c) ++c->pending;
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-pending] %s: %s pending=%d%s\n", fnName(), blockId(headOf(c)).c_str(),
                        c->pending, c->pending == 0 ? ", ready" : "");
    if (c->pending == 0) ready_.push_back(headOf(c));
}

// x is placed: each chain it enters has one entry fewer to wait for.
void ChainPlacer::releaseSuccessors(LayoutChain* x, const GrowScope& scope) {
    for (CFGBlock* b : x->blocks)
        for (CFGBlock* s : b->successors) {
            if (!scope.has(s)) continue;
            LayoutChain* sc = chainOf(s);
            if (sc == x || s == scope.start || sc->pending == 0) continue;
            if (--sc->pending == 0) {
                ready_.push_back(headOf(sc));
                if (trace_)
                    CFG_DEBUG_PRINT("BlockLayout", "[place-pending] %s: %s ready after %s\n", fnName(),
                                    blockId(headOf(sc)).c_str(), blockId(b).c_str());
            }
        }
}

void ChainPlacer::grow(LayoutChain* c, const GrowScope& scope) {
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-grow] %s: from %s%s\n", fnName(), blockId(scope.start).c_str(),
                        scope.loop ? " (one loop)" : " (whole function)");
    releaseSuccessors(c, scope);
    unplacedCursor_ = 0;
    scopedList_.clear();
    if (scope.loop) {
        if (cfgIndex_.empty())
            for (size_t i = 0; i < cfg_.blocks.size(); ++i) cfgIndex_[cfg_.blocks[i].get()] = i;
        scopedList_.assign(scope.loop->begin(), scope.loop->end());
        std::sort(scopedList_.begin(), scopedList_.end(),
                  [&](CFGBlock* a, CFGBlock* b) { return cfgIndex_.at(a) < cfgIndex_.at(b); });
    }
    static const bool takeLate = kLayoutTakeDeferred.asBool();
    CFGBlock* b = tailOf(c);
    while (true) {
        const char* how = "successor";
        CFGBlock* late = nullptr;
        CFGBlock* next = bestSuccessor(b, c, scope, late);
        if (!next) {
            CFGBlock* follow = nullptr;
            if (CFGBlock* copy = connectingCopy(b, c, scope, follow)) {
                b = copy;
                if (!follow) continue;
                next = follow;
                how = "after a copy";
            }
        }
        if (!next) { next = bestReady(c); how = "ready"; }
        // With nothing chosen and nothing ready, waiting only places a block b does not branch
        // to, so both of b's edges would be taken jumps: take the waiting successor instead.
        if (!next && takeLate && late) { next = late; how = "waiting successor"; }
        if (!next) { next = firstUnplacedHead(c, scope); how = "first unplaced"; }
        if (!next) break;
        LayoutChain* s = chainOf(next);
        s->pending = 0;
        releaseSuccessors(s, scope);
        if (trace_)
            CFG_DEBUG_PRINT("BlockLayout", "[place-append] %s: %s then %s (%s)\n", fnName(), blockId(b).c_str(),
                            blockId(next).c_str(), how);
        append(c, s);
        b = tailOf(c);
    }
    if (trace_) CFG_DEBUG_PRINT("BlockLayout", "[place-grow] %s: done %s\n", fnName(), render(c).c_str());
}

void ChainPlacer::placeLoop(LoopInfo* lp, CFGBlock* entry) {
    for (LoopInfo* inner : lp->children) placeLoop(inner, entry);
    if (!lp->header) return;
    std::unordered_set<CFGBlock*> blocks(lp->blocks.begin(), lp->blocks.end());
    static const bool chooseTop = kBbLoopTop.asBool();
    CFGBlock* top = chooseTop ? loopTop(lp, blocks) : lp->header;
    LayoutChain* lc = chainOf(top);
    // The exit is chosen before growing, while each block's own chain shows it as a tail,
    // and only when the top is the header: a moved top already does what rotation would.
    uint64_t exitFreq = 0;
    CFGBlock* exit = top == lp->header ? hottestExit(lp, blocks, exitFreq) : nullptr;
    GrowScope scope{&blocks, top};
    std::unordered_set<LayoutChain*> counted{lc};
    for (CFGBlock* b : lp->blocks) countPending(b, counted, scope);
    grow(lc, scope);
    rotateForExit(lc, exit, exitFreq, blocks, entry);
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-loop] %s: header %s placed as %s\n", fnName(),
                        blockId(lp->header).c_str(), render(lc).c_str());
    ready_.clear();
}

// b's successors that head another in-scope chain; returns the probability left after
// dropping the ones that are out of scope or already in c.
double ChainPlacer::viableSuccessors(CFGBlock* b, LayoutChain* c, const GrowScope& scope,
                                     std::vector<CFGBlock*>& out) const {
    double sum = 1.0;
    for (CFGBlock* s : b->successors) {
        if (!scope.has(s) || chainOf(s) == c) {
            sum -= prob(b, s);
            continue;
        }
        if (isHead(s)) out.push_back(s);
    }
    return sum;
}

CFGBlock* ChainPlacer::bestSuccessor(CFGBlock* b, LayoutChain* c, const GrowScope& scope, CFGBlock*& late) {
    late = nullptr;
    double lateAdj = -1.0;
    std::vector<CFGBlock*> viable;
    const double sum = viableSuccessors(b, c, scope, viable);
    static const bool faithful = kLayoutFaithfulHblp.asBool();
    static const bool honorDecided = kLayoutMbpComputedEdges.asBool();
    if (faithful && honorDecided) {
        auto it = decided_.find(b);
        if (it != decided_.end()) {
            CFGBlock* d = it->second;
            decided_.erase(it);
            const bool holds = isSuccessor(b, d) && scope.has(d) && chainOf(d) != c && isHead(d);
            if (trace_)
                CFG_DEBUG_PRINT("BlockLayout", "[place-decided] %s: %s then %s %s\n", fnName(), blockId(b).c_str(),
                                blockId(d).c_str(), holds ? "taken" : "no longer applies");
            if (holds) return d;
        }
        if (formsTrellis(b, viable, c, scope)) return trellisPick(b, viable, c, scope);
    }
    CFGBlock* best = nullptr;
    double bestAdj = -1.0;
    for (CFGBlock* s : viable) {
        const double real = prob(b, s);
        const double adj = sum > 1e-9 ? real / sum : real;
        if (const char* why = betterPredFor(b, s, adj, real, c, scope)) {
            if (trace_)
                CFG_DEBUG_PRINT("BlockLayout", "[place-succ] %s: %s -> %s p=%.3f waits (%s)\n", fnName(),
                                blockId(b).c_str(), blockId(s).c_str(), adj, why);
            if (adj > lateAdj) { late = s; lateAdj = adj; }
            continue;
        }
        if (best && adj <= bestAdj) continue;
        best = s;
        bestAdj = adj;
    }
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-succ] %s: %s -> %s (%zu viable, left %.3f)\n", fnName(),
                        blockId(b).c_str(), best ? blockId(best).c_str() : "none", viable.size(), sum);
    return best;
}

// Why s should wait for a better predecessor than b, or null when it should not wait.
const char* ChainPlacer::betterPredFor(CFGBlock* b, CFGBlock* s, double adj, double real, LayoutChain* c,
                                       const GrowScope& scope) const {
    LayoutChain* sc = chainOf(s);
    if (sc->pending == 0 || s->predecessors.size() > kPredLimit) return nullptr;
    static const bool faithful = kLayoutFaithfulHblp.asBool();
    if (faithful) {
        // Wait when another predecessor that can still fall into s (its chain's tail) brings
        // enough of s's frequency, hot edge or not.
        const double ours = static_cast<double>(b->frequency) * real;
        for (CFGBlock* p : s->predecessors) {
            if (p == b || p == s || !scope.has(p)) continue;
            LayoutChain* pc = chainOf(p);
            if (pc == sc || pc == c || tailOf(pc) != p) continue;
            if (static_cast<double>(edge(p, s)) * kHot >= ours * (1.0 - kHot))
                return "another predecessor brings enough of its frequency";
        }
        return nullptr;
    }
    if (adj >= kHot) return nullptr;
    for (CFGBlock* p : s->predecessors) {
        if (p == b || !scope.has(p)) continue;
        LayoutChain* pc = chainOf(p);
        if (pc != sc && pc != c) return "not hot, and another predecessor is unplaced";
    }
    return nullptr;
}

bool ChainPlacer::sameSuccessorSet(CFGBlock* p, const std::unordered_set<CFGBlock*>& set) {
    if (set.count(p)) return false;
    const std::unordered_set<CFGBlock*> own(p->successors.begin(), p->successors.end());
    if (own.size() != set.size()) return false;
    for (CFGBlock* s : own)
        if (!set.count(s)) return false;
    return true;
}

// b's two successors, both viable, where every other unplaced way into either comes from a
// block with exactly the same two successors (a successor branching only between the two
// counts as neither), and each has at least one such way in.
bool ChainPlacer::formsTrellis(CFGBlock* b, const std::vector<CFGBlock*>& viable, LayoutChain* c,
                               const GrowScope& scope) const {
    const std::unordered_set<CFGBlock*> pair(b->successors.begin(), b->successors.end());
    if (pair.size() != 2 || viable.size() != 2) return false;
    std::unordered_set<CFGBlock*> checked;
    for (CFGBlock* x : viable) {
        if (x->predecessors.size() > kPredLimit) return false;
        int others = 0;
        const std::unordered_set<CFGBlock*> preds(x->predecessors.begin(), x->predecessors.end());
        for (CFGBlock* p : preds) {
            if (pair.count(p)) {
                for (CFGBlock* ps : p->successors)
                    if (!pair.count(ps)) return false;
                continue;
            }
            LayoutChain* pc = chainOf(p);
            if (p == b || !scope.has(p) || pc == c || pc == chainOf(x)) continue;
            ++others;
            if (checked.insert(p).second && !sameSuccessorSet(p, pair)) return false;
        }
        if (others < 1) return false;
    }
    return true;
}

// The two heaviest edges into the pair that do not share a source; b takes its own and the
// other is decided for its source. None when neither edge leaves b.
CFGBlock* ChainPlacer::trellisPick(CFGBlock* b, const std::vector<CFGBlock*>& viable, LayoutChain* c,
                                   const GrowScope& scope) {
    std::vector<Edge> into[2];
    for (size_t k = 0; k < 2; ++k) {
        CFGBlock* x = viable[k];
        std::unordered_set<CFGBlock*> seen;
        for (CFGBlock* p : x->predecessors) {
            if (!seen.insert(p).second) continue;
            if (p != b) {
                if (!scope.has(p)) continue;
                LayoutChain* pc = chainOf(p);
                if (pc == c || pc == chainOf(x)) continue;
            }
            into[k].push_back({edge(p, x), p, x});
        }
        std::stable_sort(into[k].begin(), into[k].end(), [](const Edge& l, const Edge& r) { return l.weight > r.weight; });
    }
    Edge mine = into[0][0];
    Edge other = into[1][0];
    if (mine.from == other.from) {
        if (into[0].size() < 2 || into[1].size() < 2)
            throw std::runtime_error("chain placement: trellis at " + blockId(b) + " without a second way into each side");
        if (mine.weight + into[1][1].weight < other.weight + into[0][1].weight) mine = into[0][1];
        else other = into[1][1];
    }
    if (other.from == b) std::swap(mine, other);
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-trellis] %s: %s: %s->%s and %s->%s\n", fnName(), blockId(b).c_str(),
                        blockId(mine.from).c_str(), blockId(mine.to).c_str(), blockId(other.from).c_str(),
                        blockId(other.to).c_str());
    if (mine.from != b) return nullptr;
    decided_[other.from] = other.to;
    return mine.to;
}

// The most frequent ready head of another chain (the first of equals).
CFGBlock* ChainPlacer::bestReady(LayoutChain* c) {
    CFG_PASS_TIME("Mbp::SelectCandidate");
    ready_.erase(std::remove_if(ready_.begin(), ready_.end(), [&](CFGBlock* x) { return chainOf(x) == c; }),
                 ready_.end());
    CFGBlock* best = nullptr;
    for (CFGBlock* x : ready_)
        if (!best || x->frequency > best->frequency) best = x;
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-ready] %s: %zu ready, %s\n", fnName(), ready_.size(),
                        best ? blockId(best).c_str() : "none");
    return best;
}

// The first block, in order, that heads an unplaced in-scope chain. The cursor only moves
// forward within one grow: a block passed over stays unusable (it is in c, which only gains
// blocks, or is not a head, which it never becomes again).
CFGBlock* ChainPlacer::firstUnplacedHead(LayoutChain* c, const GrowScope& scope) {
    CFG_PASS_TIME("Mbp::FirstUnplaced");
    const size_t n = scope.loop ? scopedList_.size() : cfg_.blocks.size();
    for (; unplacedCursor_ < n; ++unplacedCursor_) {
        CFGBlock* b = scope.loop ? scopedList_[unplacedCursor_] : cfg_.blocks[unplacedCursor_].get();
        LayoutChain* bc = chainOf(b);
        if (bc == c || !scope.has(b) || headOf(bc) != b) continue;
        if (trace_) CFG_DEBUG_PRINT("BlockLayout", "[place-first] %s: %s\n", fnName(), blockId(b).c_str());
        return b;
    }
    return nullptr;
}

// layout-copy-on-connect: when b ends the chain with nothing to place, copy its likeliest
// small successor y after it if y leaves the function or goes on, hot, to another chain's
// head z; z (if any) is placed next.
CFGBlock* ChainPlacer::connectingCopy(CFGBlock* b, LayoutChain* c, const GrowScope& scope, CFGBlock*& follow) {
    follow = nullptr;
    static const bool on = kLayoutCopyOnConnect.asBool();
    if (!on || b->irBlock->instructions.empty()) return nullptr;
    if (b->irBlock->instructions.back().op == OpRegistry::SWITCH_BR) return nullptr;
    const double hotEdge = 0.1 * static_cast<double>(BlockFrequencyAnalysis::kEntryFreq);
    CFGBlock* y = nullptr;
    CFGBlock* z = nullptr;
    double yProb = -1.0;
    for (CFGBlock* cand : b->successors) {
        if (!scope.has(cand)) continue;
        const double p = prob(b, cand);
        if (y && p <= yProb) continue;
        CFGBlock* onward = nullptr;
        double onwardProb = -1.0;
        for (CFGBlock* s : cand->successors) {
            LayoutChain* sc = chainOf(s);
            if (sc == c || headOf(sc) != s || !scope.has(s) || static_cast<double>(edge(cand, s)) < hotEdge) continue;
            const double sp = prob(cand, s);
            if (onward && sp <= onwardProb) continue;
            onward = s;
            onwardProb = sp;
        }
        if (!onward && !cand->successors.empty()) {
            if (trace_)
                CFG_DEBUG_PRINT("BlockLayout", "[place-copy] %s: %s -> %s: no hot successor heads a chain\n",
                                fnName(), blockId(b).c_str(), blockId(cand).c_str());
            continue;
        }
        y = cand;
        z = onward;
        yProb = p;
    }
    if (!y) return nullptr;
    size_t bytes = 0;
    const double weight = static_cast<double>(edge(b, y));
    if (const char* why = copyBbRefusal(*fn_, y, y->predecessors.size(), weight, bytes)) {
        if (trace_)
            CFG_DEBUG_PRINT("BlockLayout", "[place-copy] %s: %s -> %s: not copied (%s)\n", fnName(), blockId(b).c_str(),
                            blockId(y).c_str(), why);
        return nullptr;
    }
    // The copy takes y's instructions, successors and probabilities; b's edge to y becomes its
    // edge to the copy in the same successor slot, so the probability carries over.
    BasicBlock* yir = y->irBlock;
    const std::string label = std::string(yir->label.c_str()) + ".cc";
    NewCfgBlock made = cfgMakeBlock(cfg_, label.c_str());
    made.ir->instructions = yir->instructions;
    CFGBlock* copy = made.cfgb;
    copy->successors = y->successors;
    copy->succProb = y->succProb;
    copy->frequency = edge(b, y);
    copy->loop = y->loop;
    copy->predecessors = {b};
    for (CFGBlock* s : copy->successors) s->predecessors.push_back(copy);
    y->predecessors.erase(std::remove(y->predecessors.begin(), y->predecessors.end(), b), y->predecessors.end());
    std::replace(b->successors.begin(), b->successors.end(), y, copy);
    cfgRetargetEdges(*b->irBlock, yir, made.ir);
    if (scope.loop) scope.loop->insert(copy);
    // Counted and placed in one step, so no pending count changes.
    chains_.push_back(std::make_unique<LayoutChain>());
    chains_.back()->blocks.push_back(copy);
    owner_[copy] = chains_.back().get();
    append(c, chains_.back().get());
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-copy] %s: %s -> %s copied (%zu bytes) as %s, then %s\n", fnName(),
                        blockId(b).c_str(), blockId(y).c_str(), bytes, blockId(copy).c_str(),
                        z ? blockId(z).c_str() : "none");
    follow = z;
    return copy;
}

// The loop block at its chain's end with the most frequent exit edge, among blocks that also
// stay in the loop. None when the header's chain was started outside the loop.
CFGBlock* ChainPlacer::hottestExit(LoopInfo* lp, const std::unordered_set<CFGBlock*>& blocks, uint64_t& freq) const {
    freq = 0;
    if (!blocks.count(headOf(chainOf(lp->header)))) {
        if (trace_)
            CFG_DEBUG_PRINT("BlockLayout", "[place-exit] %s: header %s's chain starts outside the loop\n", fnName(),
                            blockId(lp->header).c_str());
        return nullptr;
    }
    CFGBlock* best = nullptr;
    uint64_t bestFreq = 0;
    for (CFGBlock* b : lp->blocks) {
        if (!b->irBlock || !isTail(b)) continue;
        CFGBlock* keptBest = best;
        const uint64_t keptFreq = bestFreq;
        bool loops = false;
        for (CFGBlock* s : b->successors) {
            if (chainOf(s) == chainOf(b)) continue;
            if (blocks.count(s)) {
                loops = true;
                continue;
            }
            const uint64_t e = edge(b, s);
            if (trace_)
                CFG_DEBUG_PRINT("BlockLayout", "[place-exit] %s: candidate %s -> %s (%llu)\n", fnName(),
                                blockId(b).c_str(), blockId(s).c_str(), static_cast<unsigned long long>(e));
            if (!best || e > bestFreq) {
                best = b;
                bestFreq = e;
            }
        }
        if (!loops) {
            best = keptBest;
            bestFreq = keptFreq;
        }
    }
    freq = bestFreq;
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-exit] %s: %s (%llu)\n", fnName(), best ? blockId(best).c_str() : "none",
                        static_cast<unsigned long long>(bestFreq));
    return best;
}

CFGBlock* ChainPlacer::loopTop(LoopInfo* lp, const std::unordered_set<CFGBlock*>& blocks) {
    CFGBlock* top = lp->header;
    for (CFGBlock* prev = nullptr; top != prev;) {
        prev = top;
        top = betterTop(prev, lp, blocks);
        if (top != prev) decided_[top] = prev;
    }
    if (trace_ && top != lp->header)
        CFG_DEBUG_PRINT("BlockLayout", "[place-top] %s: loop %s starts at %s\n", fnName(),
                        blockId(lp->header).c_str(), blockId(top).c_str());
    return top;
}

// A loop predecessor of `old` worth placing before it: the one whose move gains the most
// fall-through (ties: the one already right before `old`), then back through blocks that can
// only fall into it.
CFGBlock* ChainPlacer::betterTop(CFGBlock* old, LoopInfo* lp, const std::unordered_set<CFGBlock*>& blocks) const {
    LayoutChain* oc = chainOf(old);
    if (!blocks.count(headOf(oc)) || old != headOf(oc)) return old;
    CFGBlock* best = nullptr;
    uint64_t bestGain = 0;
    for (CFGBlock* p : old->predecessors) {
        const char* skip = !blocks.count(p) ? "outside the loop"
                         : p == lp->header ? "the header"
                         : p->successors.size() > 2 ? "more than two successors"
                         : nullptr;
        if (skip) {
            if (trace_)
                CFG_DEBUG_PRINT("BlockLayout", "[place-top] %s: %s before %s: no (%s)\n", fnName(),
                                blockId(p).c_str(), blockId(old).c_str(), skip);
            continue;
        }
        CFGBlock* exitP = nullptr;
        if (p->successors.size() == 2) exitP = p->successors[0] == old ? p->successors[1] : p->successors[0];
        if (wouldStealFallthrough(p, old)) {
            if (trace_)
                CFG_DEBUG_PRINT("BlockLayout", "[place-top] %s: %s before %s: no (takes its predecessor's fall-through)\n",
                                fnName(), blockId(p).c_str(), blockId(old).c_str());
            continue;
        }
        const uint64_t gain = topGain(p, old, exitP, blocks);
        if (trace_)
            CFG_DEBUG_PRINT("BlockLayout", "[place-top] %s: %s before %s gains %llu\n", fnName(), blockId(p).c_str(),
                            blockId(old).c_str(), static_cast<unsigned long long>(gain));
        if (gain > 0 && (gain > bestGain || (gain == bestGain && sitsRightBefore(p, old)))) {
            best = p;
            bestGain = gain;
        }
    }
    if (!best) return old;
    while (best->predecessors.size() == 1 && best->predecessors[0]->successors.size() == 1 &&
           best->predecessors[0] != lp->header)
        best = best->predecessors[0];
    return best;
}

// Placing `bottom` before `oldTop` takes away its only predecessor's other fall-through when
// that predecessor branches between `bottom` and `oldTop`.
bool ChainPlacer::wouldStealFallthrough(CFGBlock* bottom, CFGBlock* oldTop) {
    if (bottom->predecessors.size() != 1) return false;
    CFGBlock* q = bottom->predecessors[0];
    if (q->successors.size() != 2) return false;
    CFGBlock* sibling = q->successors[0] == bottom ? q->successors[1] : q->successors[0];
    return sibling == oldTop;
}

// Fall-through frequency won by placing newTop before oldTop, net of what it loses.
uint64_t ChainPlacer::topGain(CFGBlock* newTop, CFGBlock* oldTop, CFGBlock* exitP,
                              const std::unordered_set<CFGBlock*>& blocks) const {
    const uint64_t intoOld = entryFallthroughFreq(oldTop, blocks);
    const uint64_t toExit = exitP ? edge(newTop, exitP) : 0;
    const uint64_t backEdge = edge(newTop, oldTop);
    // newTop's best in-loop predecessor that can still fall into it.
    CFGBlock* feeder = nullptr;
    uint64_t fromFeeder = 0;
    for (CFGBlock* p : newTop->predecessors) {
        if (!blocks.count(p) || !isTail(p)) continue;
        const uint64_t e = edge(p, newTop);
        if (e > fromFeeder) {
            feeder = p;
            fromFeeder = e;
        }
    }
    // What that feeder could fall into instead, if newTop moves away from it.
    uint64_t instead = 0;
    if (feeder) {
        for (CFGBlock* s : feeder->successors) {
            if (s == newTop || s == feeder || !blocks.count(s) || decided_.count(s)) continue;
            LayoutChain* sc = chainOf(s);
            if (headOf(sc) != s || sc == chainOf(feeder)) continue;
            instead = std::max(instead, edge(feeder, s));
        }
        if (instead > edge(feeder, newTop)) {
            instead = 0;
            fromFeeder = 0;
        }
    }
    const uint64_t won = backEdge + instead;
    const uint64_t lost = intoOld + toExit + fromFeeder;
    return won > lost ? won - lost : 0;
}

bool ChainPlacer::sitsRightBefore(CFGBlock* a, CFGBlock* b) const {
    for (size_t i = 0; i + 1 < fn_->blocks.size(); ++i)
        if (fn_->blocks[i].get() == a->irBlock) return fn_->blocks[i + 1].get() == b->irBlock;
    return false;
}

// Does p, outside the loop and its chain's tail, fall into `top`: no likelier successor of p
// heads a chain? `outsideRivalsOnly` counts only rivals outside the loop.
bool ChainPlacer::fallsIntoTop(CFGBlock* p, CFGBlock* top, const std::unordered_set<CFGBlock*>& blocks,
                               bool outsideRivalsOnly) const {
    if (blocks.count(p) || !isTail(p)) return false;
    const double toTop = prob(p, top);
    for (CFGBlock* s : p->successors) {
        if (outsideRivalsOnly && blocks.count(s)) continue;
        if (isHead(s) && prob(p, s) > toTop) return false;
    }
    return true;
}

// The most frequent edge into `top` from outside the loop that falls into it, counting only
// rivals outside the loop.
uint64_t ChainPlacer::entryFallthroughFreq(CFGBlock* top, const std::unordered_set<CFGBlock*>& blocks) const {
    uint64_t most = 0;
    for (CFGBlock* p : top->predecessors)
        if (fallsIntoTop(p, top, blocks, true)) most = std::max(most, edge(p, top));
    return most;
}

// Is `top` entered by falling through from outside the loop, against every rival?
bool ChainPlacer::entersByFallthrough(CFGBlock* top, const std::unordered_set<CFGBlock*>& blocks) const {
    for (CFGBlock* p : top->predecessors)
        if (fallsIntoTop(p, top, blocks, false)) return true;
    return false;
}

// Rotate the loop's chain so `exit` comes last and falls out of the loop, unless the loop's
// entry fall-through is worth as much or the rotation would only add a branch.
void ChainPlacer::rotateForExit(LayoutChain* lc, CFGBlock* exit, uint64_t exitFreq,
                                const std::unordered_set<CFGBlock*>& blocks, CFGBlock* entry) {
    if (!exit) return;
    CFGBlock* top = headOf(lc);
    CFGBlock* bottom = tailOf(lc);
    const char* no = bottom == exit ? "the exit is already last"
                   : top->irBlock == entry->irBlock ? "the top is the function's entry"
                   : nullptr;
    const bool fallsIn = !no && entersByFallthrough(top, blocks);
    if (!no && fallsIn) {
        for (CFGBlock* s : bottom->successors)
            if (!blocks.count(s) && isHead(s)) no = "the bottom already leaves the loop";
        // Integer frequencies: an equal exit does not rotate.
        if (!no && entryFallthroughFreq(top, blocks) >= exitFreq) no = "the entry fall-through is worth as much";
    }
    auto at = std::find(lc->blocks.begin(), lc->blocks.end(), exit);
    if (!no && (at == lc->blocks.end() || std::next(at) == lc->blocks.end())) no = "the exit is not inside the chain";
    if (!no && fallsIn && isSuccessor(exit, *std::next(at)) && !isSuccessor(bottom, top))
        no = "the exit falls into its next block and the bottom does not branch to the top";
    if (no) {
        if (trace_)
            CFG_DEBUG_PRINT("BlockLayout", "[place-rotate] %s: exit %s not rotated (%s)\n", fnName(),
                            blockId(exit).c_str(), no);
        return;
    }
    std::rotate(lc->blocks.begin(), std::next(at), lc->blocks.end());
    if (trace_)
        CFG_DEBUG_PRINT("BlockLayout", "[place-rotate] %s: exit %s last: %s\n", fnName(), blockId(exit).c_str(),
                        render(lc).c_str());
}

std::vector<BasicBlock*> ChainPlacer::place() {
    BasicBlock* entryIR = fn_->entryOrFirst();
    CFGBlock* entry = nullptr;
    for (auto& cb : cfg_.blocks)
        if (cb->irBlock == entryIR) {
            entry = cb.get();
            break;
        }
    if (!entry) return {};
    traceFrequencies();
    // Top-level loops only: each places its children first. Placing an inner loop again from
    // its parent's turn would choose its top against chains already merged.
    for (auto& L : cfg_.loops)
        if (!L->parent) placeLoop(L.get(), entry);
    ready_.clear();
    std::unordered_set<LayoutChain*> counted;
    const GrowScope whole{nullptr, entry};
    for (auto& cb : cfg_.blocks) countPending(cb.get(), counted, whole);
    grow(chainOf(entry), whole);

    std::vector<BasicBlock*> order;
    order.reserve(fn_->blocks.size());
    std::unordered_set<BasicBlock*> placed;
    for (CFGBlock* b : chainOf(entry)->blocks) {
        order.push_back(b->irBlock);
        placed.insert(b->irBlock);
    }
    for (auto& bb : fn_->blocks)
        if (!placed.count(bb.get())) order.push_back(bb.get());
    return order;
}

std::vector<BasicBlock*> chainPlacementOrder(CFG& cfg, AnalysisManager& am) {
    { CFG_PASS_TIME("Mbp::Frequency"); am.getResult<BlockFrequencyAnalysis>(cfg); }
    am.getResult<LoopAnalysis>(cfg);
    CFG_PASS_TIME("Mbp::Place");
    ChainPlacer placer(cfg);
    return placer.place();
}

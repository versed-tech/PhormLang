#include <transphorm/cfg/transforms/block_layout.h>

#include <inphorm/enc_table.h>         // enc : copySizeBytes's pseudo-op test
#include <inphorm/encode_dispatch.h>   // predict_instr_size
#include <inphorm/ir_ops.h>

#include <transphorm/cfg_pass_timer.h>                // CFG_PASS_TIME : the layout's stages
#include <transphorm/ir_core.h>                       // asmBlockEmitSize : ASM_BLOCK size routing
#include <transphorm/op_registry.h>                    // renderInstr : name the block in the terminator bail
#include <transphorm/phorm_flags.h>                        // kDumpLoopAlign

#include <transphorm/cfg/analyses/block_frequency.h>
#include <transphorm/cfg/analyses/branch_probability.h>
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/block_copy.h>                          // copyCost : copyJmpTails
#include <transphorm/cfg/transforms/cfg_edit.h>                            // cfgMakeBlock, isNonClonableOp : copyJmpTails
#include <transphorm/cfg/transforms/chain_placement.h>                     // chainPlacementOrder : the default strategy

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>


enum class Strategy { Off, Identity, Reverse, Greedy, Exttsp, LoopChain, MbpChain };

Strategy strategyFromEnv() {
    // PHORM_BB_LAYOUT / --flag bb-layout (string): the named strategy;
    // "0"/"off" disables. The DEFAULT lives on the flag itself (phorm_flags.cpp)
    // so `--list-flags` shows it; empty only happens if it is explicitly cleared.
    static const std::string e = kBbLayout.asStr();
    if (e.empty())              return Strategy::MbpChain;
    if (e == "0" || e == "off") return Strategy::Off;
    if (e == "reverse")         return Strategy::Reverse;
    if (e == "greedy")          return Strategy::Greedy;
    if (e == "exttsp")          return Strategy::Exttsp;
    if (e == "loopchain")       return Strategy::LoopChain;
    if (e == "mbpchain")        return Strategy::MbpChain;
    return Strategy::Identity;   // "1"/"identity"/any other non-zero value
}

// A block is safe to reorder iff it ends in an explicit unconditional
// terminator — i.e. it does NOT rely on implicit fall-through to reach a
// successor. CFG::rebuildEdges already enforces that every block ends at the
// first op `endsBlockUnconditionally` accepts (X86_JMP / X86_RET / RETURN /
// SWITCH_BR / TAIL_JMP), and a conditional block's last instruction is
// the trailing X86_JMP (the Jcc covers the other edge), so this holds for all
// IRGen output. We re-check defensively: if any block ends otherwise (a bare
// Jcc, a straight-line block with no terminator), it could have an implicit
// fall-through edge and reordering would miscompile — so we bail entirely.
bool endsInUncondTerminator(const BasicBlock* bb) {
    if (bb->instructions.empty()) return false;
    // DELEGATE, do not restate `endsBlockUnconditionally` (op_registry.cpp):
    // `CFG::rebuildEdges` gates on that canonical predicate, and nothing would
    // compare a copy here against it. A copy missing one entry (SWITCH_BR, whose
    // block carries every successor explicitly: `targetBlock` = default,
    // `switchCases[].target` = the arms) calls a properly terminated block
    // malformed and BAILS ON THE WHOLE FUNCTION -- no reordering, no Jcc
    // inversion, no fall-through selection.
    return endsBlockUnconditionally(bb->instructions.back().op);
}

// ----------------------------------------------------------------------------
// BranchProbability (Ball-Larus Loop Branch Heuristic).
// ----------------------------------------------------------------------------
// `PHORM_BP_LOOP` gates the loop heuristic for the GREEDY strategy. The ext-TSP
// strategy always uses it (it weights every edge by probability, so the actual
// values matter, not just the argmax — unlike greedy, where the fall-through
// tie-break already keeps loop bodies contiguous and the heuristic is inert).
bool loopHeuristicEnabled() {
    static const bool e = kBpLoop.asBool();
    return e;
}

// Align loop-header blocks (back-edge targets) to 16 bytes in the JIT.
// Independent of the layout strategy — stabilises tight loops against the
// alignment lottery that reordering (or even -O changes) otherwise induces.
// Default ON: unset => enabled; explicit "0" disables.
bool loopAlignEnabled() {
    static const bool on = kLoopAlign.asBool();   // default ON (=0 disables)
    return on;
}

// Call-exclusion gate (RyuJIT). Lives in this pass
// because it's a semantic check (no byte estimate). The byte-offset-native
// gates (loop-size, padding budget, 32 B align, JCC-erratum) live downstream
// in jit_emitter_self.cpp -- this pass supplies only loop MEMBERSHIP
// (`alignLoopId`), never a size: a predict_instr_size sum over-states bodies
// badly enough to refuse real pads, so the emitter measures instead.

// LLVM's ColdProb (1/5): the alignment rules' one threshold.
constexpr double kAlignColdProb = 0.2;

// LLVM's alignBlocks fall-through test, on the FINAL order: does the layout
// predecessor fall into `b` on an edge carrying more than ColdProb of b's own
// frequency? A pad in front of `b` is executed by that predecessor once per entry,
// so only a block whose entries arrive mostly by jumps is worth padding. Out-params
// carry the numbers for the dump.
bool hotFallIn(CFGBlock* pb, CFGBlock* b, double* edgeOut, double* limitOut) {
    const bool fallsIn = std::find(pb->successors.begin(), pb->successors.end(), b)
                         != pb->successors.end();
    if (!fallsIn) return false;
    *edgeOut = static_cast<double>(pb->frequency) * BranchProbabilityAnalysis::edgeProb(pb, b);
    *limitOut = static_cast<double>(b->frequency) * kAlignColdProb;
    return *edgeOut > *limitOut;
}

// align-jump-target-only: a `+`-separated list of `function-prefix:block` (block as blockId
// prints it, `if.then#6`). Empty keeps every mark; otherwise only the listed ones, so
// one pad at a time can be timed.
bool jumpTargetListed(const Function* fn, const CFGBlock* cb) {
    static const std::string only = kAlignJumpTargetOnly.asStr();
    if (only.empty()) return true;
    const std::string blk = blockId(cb);
    size_t start = 0;
    while (start <= only.size()) {
        size_t end = only.find('+', start);
        if (end == std::string::npos) end = only.size();
        const std::string entry = only.substr(start, end - start);
        const size_t colon = entry.rfind(':');
        if (colon == std::string::npos)
            throw std::runtime_error("align-jump-target-only: entry '" + entry +
                                     "' is not function-prefix:block");
        if (entry.compare(colon + 1, std::string::npos, blk) == 0 &&
            std::strncmp(fn->name.c_str(), entry.c_str(), colon) == 0)
            return true;
        start = end + 1;
    }
    return false;
}

// The alignment marks' last step, on the FINAL order.
//
// Loop headers: unmark one a layout predecessor falls into hot (loop-align-
// fallthrough). Without it a search loop entered once per outer iteration by
// fall-through is padded on that entry path (16% on strfind's per-position loop).
//
// Jump targets (align-jump-targets): LLVM aligns EVERY loop block that is hot --
// at least ColdProb of the function entry and of its loop's header -- and entered
// mainly by jumps, not just the header; gcc aligns frequent blocks with no fall-in
// "to avoid fetch stalls when branch destination is near cache boundary". A
// mispredicted branch restarts fetch at its target: csv_split_count's identical
// bytes ran 690 vs 760 us on bit 5 of the address of the arms its loop branches to.
void finalizeAlignMarks(Function* fn, CFG& cfg, AnalysisManager& am,
                        const CfgOfMap& cfgOf) {
    static const bool gateHeaders = kLoopAlignFallThrough.asBool();
    // A non-innermost loop's header is a loop block like any other to LLVM and gcc.
    static const bool allDepths = kAlignAllDepths.asBool();
    static const bool jumpTargets = kAlignJumpTargets.asBool() || allDepths;
    if (!gateHeaders && !jumpTargets) return;
    if (!jumpTargets) {   // the header gate alone has nothing to do without a marked header
        bool any = false;
        for (size_t i = 1; i < fn->blocks.size(); ++i)
            if (fn->blocks[i]->alignLoopHeader) { any = true; break; }
        if (!any) return;
    }
    static const bool dump = kDumpLoopAlign.asBool();
    am.getResult<BlockFrequencyAnalysis>(cfg);
    const double entryMin =
        static_cast<double>(BlockFrequencyAnalysis::kEntryFreq) * kAlignColdProb;
    for (size_t i = 1; i < fn->blocks.size(); ++i) {
        BasicBlock* b = fn->blocks[i].get();
        CFGBlock* cb = cfgNode(b, cfgOf);
        CFGBlock* pb = cfgNode(fn->blocks[i - 1].get(), cfgOf);
        if (!cb || !pb) continue;
        double edge = 0.0, limit = 0.0;
        if (gateHeaders && b->alignLoopHeader && hotFallIn(pb, cb, &edge, &limit)) {
            b->alignLoopHeader = false;
            if (dump)
                std::fprintf(stderr,
                    "[LOOPALIGN-FT] %s blk=%s unmarked: layout pred %s falls in at %.4g > %.4g "
                    "(header freq %.4g x 1/5)\n",
                    fn->name.c_str(), blockId(cb).c_str(), blockId(pb).c_str(),
                    edge, limit, static_cast<double>(cb->frequency));
        }
        if (!jumpTargets) continue;
        const double freq = static_cast<double>(cb->frequency);
        const bool outerHeader =
            allDepths && cb->isLoopHeader && cb->loop && !cb->loop->children.empty();
        const bool mark = cb->loop && (!cb->isLoopHeader || outerHeader) && !b->alignLoopHeader &&
                          freq >= entryMin &&
                          freq >= static_cast<double>(cb->loop->header->frequency) * kAlignColdProb &&
                          !hotFallIn(pb, cb, &edge, &limit);
        b->alignJumpTarget = mark && jumpTargetListed(fn, cb);
        if (dump && mark)
            std::fprintf(stderr, "[LOOPALIGN-JT] %s blk=%s marked (freq %.4g)\n",
                         fn->name.c_str(), blockId(cb).c_str(), freq);
    }
}


// Probability of the edge from -> to, in [0,1], with a block's out-edges
// summing to 1.
//
// useLoop=false: a uniform split across successors — no static signal.
//
// useLoop=true: the Ball-Larus Loop Branch Heuristic. For a branch out of a
// block inside a loop, an edge that STAYS in the innermost loop is hot (0.90,
// split across the in-loop successors) and an edge that LEAVES it is cold (0.10,
// split across the exit successors). `from->loop` is the innermost containing
// loop (populated by LoopAnalysis, refreshed in run() after rebuildEdges).
double edgeProbability(const CFGBlock* from, const CFGBlock* to, bool useLoop) {
    size_t n = from->successors.size();
    if (n == 0) return 0.0;
    if (n == 1) return 1.0;

    if (useLoop && from->loop) {
        LoopInfo* L = from->loop;
        size_t inN = 0, exitN = 0;
        for (CFGBlock* s : from->successors) {
            if (L->contains(s)) ++inN; else ++exitN;
        }
        // Only a meaningful signal when the branch actually chooses between
        // staying and leaving; otherwise fall through to the even split.
        //
        // This asks `contains`: an arm of an in-loop diamond scores as an exit
        // only if LoopAnalysis splits the loop per back edge and the arms land in
        // different LoopInfos, which loop-merge-latches prevents at the source.
        if (inN > 0 && exitN > 0) {
            const double IN = 0.90, OUT = 0.10;
            bool toIn = L->contains(const_cast<CFGBlock*>(to));
            return toIn ? IN / static_cast<double>(inN)
                        : OUT / static_cast<double>(exitN);
        }
    }
    return 1.0 / static_cast<double>(n);
}

// One chain strategy's placement decision for `cur`, as a trace line. One builder, so the
// greedy and loop-aware strategies' decisions diff line-for-line.
static std::string chainPlaceTrace(const char* strategy, const Function* fn, CFGBlock* cur,
                                   CFGBlock* best, double bestP,
                                   const std::vector<std::pair<double, CFGBlock*>>& others) {
    std::string msg = "[" + std::string(strategy) + "] " + std::string(fn->name.c_str()) + ": place " +
        blockId(cur) +
        " (loopDepth=" + std::to_string(cur->loop ? cur->loop->depth() : 0) + ")";
    msg += "  next=" + (best ? blockId(best) : std::string("<none>")) +
           "(p=" + std::to_string(bestP) + ")";
    if (!others.empty()) {
        msg += "  later=[";
        for (auto& [p, s] : others)
            msg += blockId(s) + "(" + std::to_string(p) + ") ";
        msg += "]";
    }
    return msg;
}

// Greedy fall-through trace (the LLVM-base / Pettis-Hansen core). From the
// entry, extend a chain by repeatedly following the highest-probability
// unplaced successor; the other unplaced successors become later chain-starts
// (hotter edges first). Produces entry's hottest trace, then progressively
// colder chains. Unreachable blocks are appended in original order. Returns a
// BasicBlock* order (entry first, every block included exactly once).
std::vector<BasicBlock*> greedyChainOrder(CFG& cfg) {
    Function* fn = cfg.function;
    const CfgOfMap cfgOf = buildCfgOf(cfg);
    CFGBlock* entry = cfgNode(fn->entryOrFirst(), cfgOf);
    if (!entry) return {};  // entry has no CFG node — caller bails

    std::unordered_set<BasicBlock*> placed;
    placed.reserve(fn->blocks.size());
    std::vector<BasicBlock*> order;
    order.reserve(fn->blocks.size());

    std::deque<CFGBlock*> work;
    work.push_back(entry);

    const bool trace = cfgDebugActive();
    while (!work.empty()) {
        CFGBlock* cur = work.front();
        work.pop_front();
        while (cur && !placed.count(cur->irBlock)) {
            placed.insert(cur->irBlock);
            order.push_back(cur->irBlock);

            // Best unplaced successor: highest probability, ties broken toward
            // the LATER successor (successors[1] = the trailing-JMP / current
            // fall-through target for a conditional `[Jcc A, JMP B]`). The `>=`
            // makes the later one win on a tie, so the existing fall-through
            // stays contiguous.
            CFGBlock* best = nullptr;
            double bestP = -1.0;
            for (CFGBlock* s : cur->successors) {
                if (placed.count(s->irBlock)) continue;
                double p = edgeProbability(cur, s, loopHeuristicEnabled());
                if (p >= bestP) { bestP = p; best = s; }
            }

            // The non-best unplaced successors start later chains, hotter edges
            // first.
            std::vector<std::pair<double, CFGBlock*>> others;
            for (CFGBlock* s : cur->successors) {
                if (s == best || placed.count(s->irBlock)) continue;
                others.push_back({edgeProbability(cur, s, loopHeuristicEnabled()), s});
            }
            std::sort(others.begin(), others.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            if (trace) {
                CFG_DEBUG_PRINT("BlockLayout", "%s\n",
                                chainPlaceTrace("Greedy", fn, cur, best, bestP, others).c_str());
            }
            for (auto& [p, s] : others) work.push_back(s);

            cur = best;
        }
    }

    // Unreachable / unvisited blocks: keep them (the emitter skips them, but
    // they must stay in Function::blocks). Append in original order.
    for (auto& bb : fn->blocks)
        if (!placed.count(bb.get())) order.push_back(bb.get());

    return order;
}

// ----------------------------------------------------------------------------
// Loop-aware chain (PHORM_BB_LAYOUT=loopchain) — MachineBlockPlacement-style.
// ----------------------------------------------------------------------------
// Like the greedy trace, but keeps each loop contiguous AND places a loop's EXIT
// CONTINUATION immediately after the loop body: when the chain would follow an
// edge that LEAVES an enclosing loop still holding unplaced blocks, that exit is
// DEFERRED and re-seeded the moment the loop is fully placed — so the hot exit
// spine (the 6/7 mismatch path in strfind) lands on the fall-through spine rather
// than being stranded as taken jumps to phi.split landing pads (the greedy
// pathology: Ball-Larus scores the stay-in-loop edge 0.90, committing the spine to
// the inner loop). Only reorders blocks; the
// permutation + order-independent soundness checks in run() guard correctness.
// Requires LoopAnalysis (cb->loop) to be current — the caller refreshes it.
std::vector<BasicBlock*> loopAwareChainOrder(CFG& cfg) {
    Function* fn = cfg.function;
    const CfgOfMap cfgOf = buildCfgOf(cfg);
    CFGBlock* entry = cfgNode(fn->entryOrFirst(), cfgOf);
    if (!entry) return {};

    std::unordered_set<BasicBlock*> placed;
    placed.reserve(fn->blocks.size());
    std::vector<BasicBlock*> order;
    order.reserve(fn->blocks.size());

    // Unplaced-block count per loop (incl. ancestors) → detects "loop fully laid out".
    std::unordered_map<LoopInfo*, int> unplaced;
    for (auto& cb : cfg.blocks)
        for (LoopInfo* L = cb->loop; L; L = L->parent) ++unplaced[L];

    // Exit seeds deferred until the loop they leave is fully placed.
    std::unordered_map<LoopInfo*, std::vector<CFGBlock*>> deferred;

    std::deque<CFGBlock*> seeds;
    seeds.push_back(entry);

    auto place = [&](CFGBlock* b) {
        placed.insert(b->irBlock);
        order.push_back(b->irBlock);
        for (LoopInfo* L = b->loop; L; L = L->parent) {
            if (--unplaced[L] == 0) {
                auto it = deferred.find(L);
                if (it != deferred.end()) {
                    // Release to the FRONT (reverse, so first-deferred extends first)
                    // → the exit continuation lays out right after the loop body.
                    for (auto r = it->second.rbegin(); r != it->second.rend(); ++r)
                        seeds.push_front(*r);
                    deferred.erase(it);
                }
            }
        }
    };

    const bool trace = cfgDebugActive();
    while (!seeds.empty()) {
        CFGBlock* cur = seeds.front();
        seeds.pop_front();
        while (cur && !placed.count(cur->irBlock)) {
            place(cur);

            CFGBlock* best = nullptr;
            double bestP = -1.0;
            std::vector<std::pair<double, CFGBlock*>> others;
            std::vector<std::pair<CFGBlock*, LoopInfo*>> deferredHere;
            for (CFGBlock* s : cur->successors) {
                if (placed.count(s->irBlock)) continue;
                // Defer any successor that leaves an enclosing loop that still has
                // unplaced blocks — finish the loop body first.
                bool deferIt = false;
                for (LoopInfo* L = cur->loop; L; L = L->parent) {
                    if (!L->contains(s) && unplaced[L] > 0) {
                        deferred[L].push_back(s);
                        deferredHere.push_back({s, L});
                        deferIt = true;
                        break;
                    }
                }
                if (deferIt) continue;
                double p = edgeProbability(cur, s, loopHeuristicEnabled());
                if (p >= bestP) { if (best) others.push_back({bestP, best}); bestP = p; best = s; }
                else others.push_back({p, s});
            }
            std::sort(others.begin(), others.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            if (trace) {
                std::string msg = chainPlaceTrace("LoopChain", fn, cur, best, bestP, others);
                for (auto& [s, L] : deferredHere)
                    msg += "  DEFER " + blockId(s) +
                           " (exits " + (L->header ? blockId(L->header) : std::string("?")) +
                           ", " + std::to_string(unplaced[L]) + " unplaced)";
                CFG_DEBUG_PRINT("BlockLayout", "%s\n", msg.c_str());
            }
            for (auto& [p, s] : others) seeds.push_back(s);
            cur = best;
        }
    }

    for (auto& bb : fn->blocks)
        if (!placed.count(bb.get())) order.push_back(bb.get());
    return order;
}

// CFG_DEBUG fall-through audit. For a proposed block `order`, classify each
// block's terminator edges against the ADJACENT block: a trailing unconditional
// JMP to next elides (free fall-through); a JMP elsewhere is a taken jump; a Jcc
// to next is a POLARITY-INVERSION opportunity (the adjacent block is reached by a
// taken conditional — should be the not-taken fall-through); a Jcc elsewhere is a
// normal taken conditional. Prints per-block detail + a taken-branch total so a
// layout/polarity change's effect is directly visible (not eyeballed from asm).
bool isJccOp(Op op) {
    switch (op) {
        case Op::X86_JE: case Op::X86_JNE: case Op::X86_JL: case Op::X86_JGE:
        case Op::X86_JLE: case Op::X86_JG: case Op::X86_JB: case Op::X86_JAE:
        case Op::X86_JBE: case Op::X86_JA: case Op::X86_JS: case Op::X86_JNS:
            return true;
        default: return false;
    }
}

// Post-layout branch-polarity inversion. A terminator [Jcc T1; JMP T2] with T1 ==
// the ADJACENT next block always costs a taken branch (the Jcc jumps to the
// adjacent hot target while the JMP jumps away). Inverting to [Jcc' T2; JMP T1]
// makes JMP T1 elide (free fall-through to the hot adjacent block) and moves the
// taken cost to the cold T2 path. Correct by construction (same 2-way branch,
// swapped). Returns the number of inversions. `blocks` = the final applied order.
// The inversion itself is invertJccInPlace (op_registry.h).

// `b` ends [Jcc T1; JMP T2] with both targets known: the pair the inversions rewrite.
static bool endsInJccJmp(BasicBlock* b, Instruction*& jcc, Instruction*& jmp) {
    auto& ins = b->instructions;
    if (ins.size() < 2) return false;
    jmp = &ins[ins.size() - 1];
    jcc = &ins[ins.size() - 2];
    return jmp->op == Op::X86_JMP && jmp->targetBlock && isJccOp(jcc->op) && jcc->targetBlock;
}

int invertBranchesForFallthrough(Function* fn) {
    int inverted = 0;
    auto& bl = fn->blocks;
    for (size_t i = 0; i + 1 < bl.size(); ++i) {
        BasicBlock* b = bl[i].get();
        BasicBlock* next = bl[i + 1].get();
        Instruction* jccP;
        Instruction* jmpP;
        if (!endsInJccJmp(b, jccP, jmpP)) continue;
        Instruction& jcc = *jccP;
        Instruction& jmp = *jmpP;
        if (jcc.targetBlock != next) continue;    // Jcc doesn't target the adjacent block
        if (jmp.targetBlock == next) continue;     // degenerate: both -> next; leave it
        // Jcc' -> the old JMP target (cold); JMP -> next, which elides to fall-through.
        if (!invertJccInPlace(jcc, jmp)) continue;
        ++inverted;
    }
    return inverted;
}

// [Jcc T1; JMP T2] where NEITHER target is the next block. One of the two jumps is
// taken either way, but the Jcc always executes and the JMP only when the Jcc falls
// through, so the likelier target belongs on the Jcc. A loop latch whose exit is the
// Jcc's target -- `jl exit; jmp header`, every iteration running both -- becomes
// clang's `jge header; jmp exit`.
int invertBranchesForLikelyJcc(Function* fn, const CfgOfMap& cfgOf) {
    static const bool on = kBbLikelyJcc.asBool();
    if (!on) return 0;
    int inverted = 0;
    auto& bl = fn->blocks;
    for (size_t i = 0; i < bl.size(); ++i) {
        BasicBlock* b = bl[i].get();
        BasicBlock* next = i + 1 < bl.size() ? bl[i + 1].get() : nullptr;
        Instruction* jccP;
        Instruction* jmpP;
        if (!endsInJccJmp(b, jccP, jmpP)) continue;
        Instruction& jcc = *jccP;
        Instruction& jmp = *jmpP;
        if (jcc.targetBlock == next || jmp.targetBlock == next) continue;
        if (jcc.targetBlock == jmp.targetBlock) continue;
        CFGBlock* cb = cfgNode(b, cfgOf);
        CFGBlock* toJcc = cfgNode(jcc.targetBlock, cfgOf);
        CFGBlock* toJmp = cfgNode(jmp.targetBlock, cfgOf);
        if (!cb || !toJcc || !toJmp) continue;
        if (BranchProbabilityAnalysis::edgeProb(cb, toJcc) >=
            BranchProbabilityAnalysis::edgeProb(cb, toJmp)) continue;
        if (!invertJccInPlace(jcc, jmp)) continue;
        ++inverted;
    }
    return inverted;
}

void layoutAudit(Function* fn, const CfgOfMap& cfgOf,
                 const std::vector<BasicBlock*>& order, const char* tag) {
    if (!cfgDebugActive()) return;
    int elide = 0, takenJmp = 0, jccToNext = 0, jccFar = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        BasicBlock* b = order[i];
        BasicBlock* next = (i + 1 < order.size()) ? order[i + 1] : nullptr;
        if (b->instructions.empty()) continue;
        const Instruction& last = b->instructions.back();
        std::string cls;
        if (last.op == Op::X86_JMP && last.targetBlock) {
            bool ft = (last.targetBlock == next);
            if (ft) { ++elide; cls = "JMP->next(ELIDE)"; }
            else    { ++takenJmp; cls = "JMP->" + blockId(cfgNode(last.targetBlock, cfgOf)) + "(TAKEN)"; }
            // A Jcc immediately before the trailing JMP: the conditional path.
            if (b->instructions.size() >= 2) {
                const Instruction& j = b->instructions[b->instructions.size() - 2];
                if (isJccOp(j.op) && j.targetBlock) {
                    bool jn = (j.targetBlock == next);
                    if (jn) { ++jccToNext; cls += " | Jcc->next(INVERT?)"; }
                    else    { ++jccFar; cls += " | Jcc->" + blockId(cfgNode(j.targetBlock, cfgOf)) + "(taken)"; }
                }
            }
        } else if (isJccOp(last.op) && last.targetBlock) {
            bool jn = (last.targetBlock == next);
            if (jn) { ++jccToNext; cls = "Jcc->next(INVERT?)"; }
            else    { ++jccFar; cls = "Jcc->" + blockId(cfgNode(last.targetBlock, cfgOf)) + "(taken)"; }
        } else {
            continue;
        }
        CFG_DEBUG_PRINT("BlockLayout", "[LayoutAudit]   %s -> %s : %s\n",
            blockId(cfgNode(b, cfgOf)).c_str(),
            next ? blockId(cfgNode(next, cfgOf)).c_str() : "<end>", cls.c_str());
    }
    CFG_DEBUG_PRINT("BlockLayout",
        "[LayoutAudit] %s %s: elide=%d takenJmp=%d jccToNext(INVERT)=%d jccFar=%d\n",
        fn->name.c_str(), tag, elide, takenJmp, jccToNext, jccFar);
}

// HOT-WEIGHTED taken-branch cost of a layout order.
//
// Every out-edge that is NOT the fall-through costs a taken branch, charged at
// how often it is actually executed: `freq(b) * P(b->s)`. The fall-through edge
// is free. This is the standard MBP objective, and it is the RIGHT one here
// because the alternative -- countTakenJmps, an unweighted static count of
// unconditional JMPs -- cannot tell a cold pad from the hot back-edge: it scores
// a layout with one HOT taken jump worse than one with two whenever rotation
// adds cold blocks whose terminators are taken-but-never-run.
//
// Requires BlockFrequencyAnalysis (frequency) + BranchProbabilityAnalysis
// (succProb); with succProb absent it falls back to a uniform split, which still
// weights by block frequency and so still beats an unweighted count.
double takenBranchCost(const std::vector<BasicBlock*>& order, const CfgOfMap& cfgOf) {
    double cost = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
        auto it = cfgOf.find(order[i]);
        if (it == cfgOf.end() || !it->second) continue;
        CFGBlock* b = it->second;
        BasicBlock* next = (i + 1 < order.size()) ? order[i + 1] : nullptr;
        const size_t n = b->successors.size();
        if (n == 0) continue;
        for (size_t s = 0; s < n; ++s) {
            CFGBlock* succ = b->successors[s];
            if (!succ || succ->irBlock == next) continue;   // fall-through is free
            double p = (s < b->succProb.size()) ? b->succProb[s] : (1.0 / double(n));
            cost += BlockFrequencyAnalysis::scaleByProb(b->frequency, p);
        }
    }
    return cost;
}

// Trailing unconditional JMPs in `order` that do NOT fall through -- the same
// quantity layoutAudit reports as `takenJmp`, and what the back-edge relocation
// below exists to reduce. That relocation accepts ONLY A STRICT IMPROVEMENT in
// it rather than assuming one: moving the back-edge tail to sit before its
// header VACATES the tail's old slot, and the block that slides into it is free
// only if it is still a successor of whatever now precedes it. When it is not
// (jump threading can retarget that edge), the predecessor loses a fall-through
// it already had and the relocation cancels its own gain.
int countTakenJmps(const std::vector<BasicBlock*>& order) {
    int taken = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        BasicBlock* b = order[i];
        BasicBlock* next = (i + 1 < order.size()) ? order[i + 1] : nullptr;
        if (!b || b->instructions.empty()) continue;
        const Instruction& last = b->instructions.back();
        if (last.op == Op::X86_JMP && last.targetBlock && last.targetBlock != next)
            ++taken;
    }
    return taken;
}

// ----------------------------------------------------------------------------
// ext-TSP (Newell & Pupyrev 2020, "Improved Basic Block Reordering"; the model
// used by LLVM MachineBlockPlacement / BOLT CodeLayout).
// ----------------------------------------------------------------------------
// Unlike the greedy trace — which extends one chain from the entry and strands
// loop back-edges as bottom-of-function trampolines -- ext-TSP scores a layout GLOBALLY over all edges and merges
// chains to maximise that score, so a hot back-edge is kept short instead of
// being deferred. The score rewards fall-through, then short forward/backward
// jumps, each weighted by the edge's execution count.
//
// Static profile (no PGO): block frequency = FREQ_BASE^loopDepth (each loop is
// assumed to iterate FREQ_BASE times); edge weight = freq(src) * P(src->dst)
// with the loop-aware branch probability above. Block size is approximated from
// the IR instruction count (a proxy for encoded bytes — exact bytes aren't
// known until emission, and only relative distances matter for the score).

constexpr double EXTTSP_FALLTHROUGH_W = 1.0;
constexpr double EXTTSP_FORWARD_W     = 0.1;
constexpr double EXTTSP_BACKWARD_W    = 0.1;
constexpr double EXTTSP_FORWARD_DIST  = 1024.0;
constexpr double EXTTSP_BACKWARD_DIST = 640.0;
constexpr double EXTTSP_FREQ_BASE     = 10.0;   // assumed loop trip count
constexpr uint64_t EXTTSP_INSTR_BYTES = 4;      // size proxy: bytes / IR instr
constexpr size_t EXTTSP_MAX_BLOCKS    = 600;    // bail to greedy above this
constexpr size_t EXTTSP_SPLIT_LIMIT   = 30;     // cap split-merge chain length

// The ext-TSP per-edge contribution: a jump from the end of src (at SrcAddr,
// size SrcSize) to DstAddr, carrying execution count W.
double extTspEdgeScore(uint64_t srcAddr, uint64_t srcSize, uint64_t dstAddr, double w) {
    uint64_t jumpAddr = srcAddr + srcSize;   // address right after src
    if (dstAddr == jumpAddr) return w * EXTTSP_FALLTHROUGH_W;   // fall-through
    if (dstAddr > jumpAddr) {                                   // forward jump
        double d = static_cast<double>(dstAddr - jumpAddr);
        if (d <= EXTTSP_FORWARD_DIST)
            return w * EXTTSP_FORWARD_W * (1.0 - d / EXTTSP_FORWARD_DIST);
        return 0.0;
    }
    double d = static_cast<double>(jumpAddr - dstAddr);          // backward jump
    if (d <= EXTTSP_BACKWARD_DIST)
        return w * EXTTSP_BACKWARD_W * (1.0 - d / EXTTSP_BACKWARD_DIST);
    return 0.0;
}

std::vector<BasicBlock*> extTspOrder(CFG& cfg) {
    Function* fn = cfg.function;
    const CfgOfMap cfgOf = buildCfgOf(cfg);
    CFGBlock* entry = cfgNode(fn->entryOrFirst(), cfgOf);
    if (!entry) return {};   // entry has no CFG node — caller bails

    // Collect entry-reachable blocks (DFS over successors) and index them.
    std::vector<CFGBlock*> bs;
    std::unordered_map<CFGBlock*, int> idx;
    {
        std::vector<CFGBlock*> stk{entry};
        idx[entry] = 0; bs.push_back(entry);
        while (!stk.empty()) {
            CFGBlock* c = stk.back(); stk.pop_back();
            for (CFGBlock* s : c->successors)
                if (!idx.count(s)) { idx[s] = (int)bs.size(); bs.push_back(s); stk.push_back(s); }
        }
    }
    const int n = (int)bs.size();
    if (n > (int)EXTTSP_MAX_BLOCKS) return greedyChainOrder(cfg);  // too big

    // Per-block size (bytes proxy) and static frequency (FREQ_BASE^loopDepth).
    std::vector<uint64_t> sz(n);
    std::vector<double> freq(n);
    for (int i = 0; i < n; ++i) {
        size_t ic = bs[i]->irBlock->instructions.size();
        sz[i] = std::max<uint64_t>(1, ic * EXTTSP_INSTR_BYTES);
        size_t depth = bs[i]->loop ? bs[i]->loop->depth() : 0;
        double f = 1.0;
        for (size_t d = 0; d < depth; ++d) f *= EXTTSP_FREQ_BASE;
        freq[i] = f;
    }

    // Weighted out-edge adjacency (only edges into reachable blocks).
    struct E { int to; double w; };
    std::vector<std::vector<E>> out(n);
    for (int i = 0; i < n; ++i)
        for (CFGBlock* s : bs[i]->successors) {
            auto it = idx.find(s);
            if (it == idx.end()) continue;
            out[i].push_back({it->second, freq[i] * edgeProbability(bs[i], s, true)});
        }

    // Score of a concrete block sequence: sum of edge contributions for every
    // edge whose BOTH endpoints lie in the sequence, using cumulative offsets.
    auto seqScore = [&](const std::vector<int>& seq) -> double {
        std::unordered_map<int, uint64_t> addr;
        addr.reserve(seq.size() * 2);
        uint64_t a = 0;
        for (int b : seq) { addr[b] = a; a += sz[b]; }
        double s = 0.0;
        for (int b : seq)
            for (const E& e : out[b]) {
                auto it = addr.find(e.to);
                if (it != addr.end())
                    s += extTspEdgeScore(addr[b], sz[b], it->second, e.w);
            }
        return s;
    };

    // Chains: start with one block each. The entry chain keeps entry at index 0
    // (so the final order is entry-first) — enforced by forbidding any merge
    // that would place another block ahead of it.
    std::vector<std::vector<int>> chain(n);
    std::vector<double> selfScore(n, 0.0);
    std::vector<bool> active(n, true);
    std::vector<int> chainOf(n);
    std::vector<bool> hasEntry(n, false);
    for (int i = 0; i < n; ++i) { chain[i] = {i}; chainOf[i] = i; }
    hasEntry[0] = true;   // bs[0] == entry

    auto concat = [](const std::vector<int>& a, const std::vector<int>& b) {
        std::vector<int> r = a; r.insert(r.end(), b.begin(), b.end()); return r;
    };

    // Generate candidate merged sequences for chains X, Y honouring the
    // entry-first constraint, and return the best (sequence, gain).
    auto bestMerge = [&](int X, int Y, std::vector<int>& outSeq) -> double {
        const std::vector<int>& Xb = chain[X];
        const std::vector<int>& Yb = chain[Y];
        bool eX = hasEntry[X], eY = hasEntry[Y];
        double base = selfScore[X] + selfScore[Y];
        double best = 0.0;
        bool found = false;
        auto consider = [&](std::vector<int>&& cand) {
            double g = seqScore(cand) - base;
            if (g > best + 1e-9) { best = g; outSeq = std::move(cand); found = true; }
        };
        // X ++ Y  (starts with Xb[0]); forbidden if Y holds entry.
        if (!eY) consider(concat(Xb, Yb));
        // Y ++ X  (starts with Yb[0]); forbidden if X holds entry.
        if (!eX) consider(concat(Yb, Xb));
        // X1 ++ Y ++ X2 (starts with Xb[0]); forbidden if Y holds entry.
        if (!eY && Xb.size() <= EXTTSP_SPLIT_LIMIT) {
            for (size_t k = 1; k < Xb.size(); ++k) {
                std::vector<int> c(Xb.begin(), Xb.begin() + k);
                c.insert(c.end(), Yb.begin(), Yb.end());
                c.insert(c.end(), Xb.begin() + k, Xb.end());
                consider(std::move(c));
            }
        }
        // Y1 ++ X ++ Y2 (starts with Yb[0]); forbidden if X holds entry.
        if (!eX && Yb.size() <= EXTTSP_SPLIT_LIMIT) {
            for (size_t k = 1; k < Yb.size(); ++k) {
                std::vector<int> c(Yb.begin(), Yb.begin() + k);
                c.insert(c.end(), Xb.begin(), Xb.end());
                c.insert(c.end(), Yb.begin() + k, Yb.end());
                consider(std::move(c));
            }
        }
        return found ? best : -1.0;
    };

    // Greedy chain merging: repeatedly apply the highest-gain merge between two
    // edge-connected chains until no positive-gain merge remains.
    while (true) {
        // Distinct chain pairs that share at least one edge.
        std::unordered_set<uint64_t> seen;
        int bX = -1, bY = -1; double bGain = 1e-9; std::vector<int> bSeq;
        // Build candidate chain pairs by scanning weighted edges.
        for (int u = 0; u < n; ++u) {
            int cu = chainOf[u];
            for (const E& e : out[u]) {
                int cv = chainOf[e.to];
                if (cu == cv) continue;
                int a = std::min(cu, cv), b = std::max(cu, cv);
                uint64_t key = (uint64_t)a << 32 | (uint32_t)b;
                if (!seen.insert(key).second) continue;
                std::vector<int> seq;
                double g = bestMerge(a, b, seq);
                if (g > bGain) { bGain = g; bX = a; bY = b; bSeq = std::move(seq); }
            }
        }
        if (bX < 0) break;   // no positive-gain merge
        // Commit: bX absorbs the merged sequence; bY retired.
        chain[bX] = std::move(bSeq);
        selfScore[bX] = seqScore(chain[bX]);
        hasEntry[bX] = hasEntry[bX] || hasEntry[bY];
        active[bY] = false;
        for (int b : chain[bX]) chainOf[b] = bX;
    }

    // Assemble: entry chain first, then the rest by descending total frequency
    // (cluster hot code early). Within a chain the merge order is preserved.
    std::vector<int> ids;
    for (int i = 0; i < n; ++i) if (active[i] && chainOf[i] == i) ids.push_back(i);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) -> bool {
        if (hasEntry[a] != hasEntry[b]) return hasEntry[a];  // entry chain first
        double fa = 0, fb = 0;
        for (int x : chain[a]) fa += freq[x];
        for (int x : chain[b]) fb += freq[x];
        return fa > fb;
    });

    std::vector<BasicBlock*> order;
    order.reserve(fn->blocks.size());
    std::unordered_set<BasicBlock*> placed;
    for (int id : ids)
        for (int b : chain[id]) { order.push_back(bs[b]->irBlock); placed.insert(bs[b]->irBlock); }
    // Unreachable / unvisited blocks: keep them in original order.
    for (auto& bb : fn->blocks)
        if (!placed.count(bb.get())) order.push_back(bb.get());

    return order;
}

// A block's size for gcc's copy_bb_p test: encoded bytes, with a jump at its 2-byte
// minimum as gcc counts it (get_attr_min_length). SIZE_MAX with `why` set when an
// op cannot be sized this early: a runtime op the emitter has not lowered yet, or a
// pseudo-op (FMA_PD_RCA) lowered to its real form only before emission, which has no
// encoding row until then.
static size_t copySizeBytes(const Function& fn, const BasicBlock& b, const char*& why) {
    size_t bytes = 0;
    for (const Instruction& in : b.instructions) {
        if (in.op == Op::X86_JMP || isJccOp(in.op)) { bytes += 2; continue; }
        const SelfEmitKind kind = desc(in.op).self_emit_kind;
        if (kind == SelfEmitKind::INVARIANT_VIOLATION) {
            why = "unlowered runtime op, no size at layout";
            return SIZE_MAX;
        }
        if (kind == SelfEmitKind::DISPATCH && enc(in.op).kind == EncDesc::EncKind::NONE) {
            why = "pseudo-op not lowered yet, no size at layout";
            return SIZE_MAX;
        }
        bytes += irEmitSize(fn, in);
    }
    return bytes;
}

// gcc's copy_bb_p (bb-reorder.cc 1357-1397) for block `y`, reached over an edge of
// frequency `edge`: null when y may be copied, else why not. `predsLeft` is y's
// predecessor count as the CFG stands after earlier copies. The size limit is 2 bytes,
// or 16 when the edge carries >= 10% of the entry frequency (DUPLICATION_THRESHOLD).
// Refusals beyond gcc: a loop header (gcc copies one only when rotating) and
// isNonClonableOp (gcc copies calls).
const char* copyBbRefusal(const Function& fn, const CFGBlock* y, size_t predsLeft, double edge,
                          size_t& bytes) {
    bytes = 0;
    const BasicBlock* entry = fn.entryOrFirst();
    if (y->irBlock == entry) return "entry";
    if (predsLeft < 2) return "one predecessor left";
    if (y->successors.size() > 8) return "more than 8 successors";
    if (y->isLoopHeader) return "loop header";
    for (const Instruction& in : y->irBlock->instructions)
        if (isNonClonableOp(in.op)) return "call / switch / asm";
    const char* why = nullptr;
    bytes = copySizeBytes(fn, *y->irBlock, why);
    if (why) return why;
    const bool hot = edge >= 0.1 * static_cast<double>(BlockFrequencyAnalysis::kEntryFreq);
    if (bytes > (hot ? 16u : 2u)) return hot ? "over 16 bytes" : "over 2 bytes on a cold edge";
    return nullptr;
}

// MBP-style frequency-driven loop rotation (LLVM findBestLoopExit + rotateLoop).
// For each loop, find the exiting block b*
// maximizing freq(b*) * P(b* -> exit) -- the most-frequently-TAKEN exit -- and
// rotate the loop's contiguous block range in fn->blocks so b* is LAST, so the
// hot exit falls through to the post-loop code. This is the mechanism clang/gcc
// use to lay out a search loop (strfind's mismatch exit) as a fall-through, and
// the piece our DEFER-based loopAwareChainOrder lacks. Consumes BFI.
//
// The current layout order as a plain vector -- what every candidate is built
// from and what takenBranchCost scores.
static std::vector<BasicBlock*> currentOrder(Function* fn) {
    std::vector<BasicBlock*> o;
    o.reserve(fn->blocks.size());
    for (auto& b : fn->blocks) o.push_back(b.get());
    return o;
}

// Where each block currently sits in the layout.
static std::unordered_map<BasicBlock*, size_t> layoutIndex(Function* fn) {
    std::unordered_map<BasicBlock*, size_t> idx;
    idx.reserve(fn->blocks.size());
    for (size_t i = 0; i < fn->blocks.size(); ++i) idx[fn->blocks[i].get()] = i;
    return idx;
}

// A loop's span in the current layout order.
//
// The three rotations here all need this and all judge it DIFFERENTLY -- one
// requires the span to be contiguous (it rotates the range in place), the others
// only require every block to be present (they permute across it). So this
// reports the facts and each caller keeps its own test; folding the test in here
// would have to pick one and silently change the other two.
struct LoopWindow {
    size_t lo = SIZE_MAX;    // lowest layout index occupied by a block of L
    size_t hi = 0;           // highest
    size_t members = 0;      // blocks of L that have an IR block at all
    bool   complete = false; // every one of those was found in the layout
    // No block outside L sits between lo and hi.
    bool contiguous() const { return complete && (hi - lo + 1) == members; }
};

// Takes the block LIST rather than the LoopInfo: a header can own several
// LoopInfo entries (LoopAnalysis builds one natural loop per BACK EDGE and does
// not merge loops sharing a header), so a caller reasoning about a header works
// with the union of their blocks, which belongs to no single LoopInfo.
static LoopWindow loopWindow(const std::vector<CFGBlock*>& blocks,
                             const std::unordered_map<BasicBlock*, size_t>& idx) {
    LoopWindow w;
    std::unordered_set<BasicBlock*> seen;
    for (CFGBlock* b : blocks) {
        if (!b || !b->irBlock || !seen.insert(b->irBlock).second) continue;
        ++w.members;
        auto it = idx.find(b->irBlock);
        if (it == idx.end()) return w;               // incomplete; complete stays false
        w.lo = std::min(w.lo, it->second);
        w.hi = std::max(w.hi, it->second);
    }
    w.complete = (w.members > 0);
    return w;
}

// Put fn->blocks into `order`, moving the unique_ptrs rather than copying.
// `order` must be a permutation of fn->blocks (every rotation candidate here is
// built by permuting the current order, so it is one by construction).
static void reseatBlocks(Function* fn, const std::vector<BasicBlock*>& order) {
    std::unordered_map<BasicBlock*, size_t> slot;
    for (size_t i = 0; i < order.size(); ++i) slot[order[i]] = i;
    std::vector<std::unique_ptr<BasicBlock>> reseated(fn->blocks.size());
    for (auto& up : fn->blocks) {
        auto sit = slot.find(up.get());
        reseated[sit->second] = std::move(up);
    }
    fn->blocks = std::move(reseated);
}

// Correctness: a pure reorder of fn->blocks -- every block keeps its explicit
// terminator, the emitter re-derives fall-through, so any permutation is legal
// Gated on kBbHotExitRotate.
static bool rotateLoopsForHotExit(CFG& cfg, AnalysisManager& am, Function* fn) {
    static const bool bbHotExitRotate = kBbHotExitRotate.asBool();
    if (!bbHotExitRotate) return false;
    am.getResult<BlockFrequencyAnalysis>(cfg);   // freq + succProb on CFGBlocks
    am.getResult<LoopAnalysis>(cfg);

    const CfgOfMap cfgOf = buildCfgOf(cfg);

    const std::vector<LoopInfo*> ordered = LoopAnalysis::loopsInnermostFirst(cfg);

    bool changed = false;
    for (LoopInfo* L : ordered) {
        if (!L->header || !L->header->irBlock) continue;

        // findBestLoopExit: max freq(b) * P(b -> exit) over all exiting edges.
        CFGBlock* bestExit = nullptr;
        uint64_t bestFreq = 0;
        for (CFGBlock* b : L->blocks) {
            if (!b->irBlock) continue;
            for (CFGBlock* s : b->successors) {
                if (L->contains(s)) continue;                 // in-loop: not an exit
                uint64_t ef = BlockFrequencyAnalysis::edgeFreq(b, s);
                if (ef > bestFreq) { bestFreq = ef; bestExit = b; }
            }
        }
        if (!bestExit || !bestExit->irBlock) continue;
        // Only rotate for a NON-header hot exit (a data-dependent mid-loop early
        // exit -- strfind's mismatch). A counted loop's sole exit IS the header
        // trip test; leaving it at top is the normal do-while the back-edge pass
        // already handles, and rotating it would just move the header into the
        // middle for no gain. (findBestLoopExit's full guard is exit-vs-top-
        // fallthrough; this is the conservative subset that targets the spine.)
        if (bestExit == L->header) continue;

        // Loop's current contiguous index window in fn->blocks.
        const auto idx = layoutIndex(fn);
        const LoopWindow w = loopWindow(L->blocks, idx);
        if (!w.contiguous()) continue;             // rotates the range in place
        const size_t lo = w.lo, hi = w.hi;
        if (lo == 0) continue;                     // loop contains entry: can't rotate top away

        auto bkIt = idx.find(bestExit->irBlock);
        if (bkIt == idx.end()) continue;
        const size_t bkIdx = bkIt->second;
        if (bkIdx == hi) continue;                 // best exit already last: nothing to do

        // LLVM rotateLoop guard: rotation trades the loop-top fall-through for the
        // exit fall-through. The top (fn->blocks[lo]) is reached by an in-loop
        // fall-through (the back-edge tail); rotating moves the top into the middle
        // and breaks that. Only rotate when the exit is hotter than what we lose --
        // i.e. exitEdgeFreq > (in-loop frequency entering the top). Without this, we
        // rotate a HOT counted/byte-compare loop (back-edge >> exit) and pessimize
        // (measured strfind +35% wall-clock). This is why loop rotation only helps
        // when the loop usually LEAVES rather than iterates.
        CFGBlock* topCfg = cfgNode(fn->blocks[lo].get(), cfgOf);
        if (topCfg) {
            uint64_t topFallThrough = 0;
            for (CFGBlock* p : topCfg->predecessors)
                if (L->contains(p))
                    topFallThrough += BlockFrequencyAnalysis::edgeFreq(p, topCfg);
            if (bestFreq <= topFallThrough) continue;   // exit not hotter than the top fall-through
        }

        // rotateLoop: [lo .. bk .. hi] -> [(bk+1 .. hi)(lo .. bk)], so bestExit
        // lands at `hi` (last) and its exit falls through to fn->blocks[hi+1].
        std::rotate(fn->blocks.begin() + lo,
                    fn->blocks.begin() + bkIdx + 1,
                    fn->blocks.begin() + hi + 1);
        changed = true;
        uint64_t topFreq = cfgOf.count(bestExit->irBlock) ? bestExit->frequency : 0;
        CFG_DEBUG_PRINT("BlockLayout",
            "%s: hot-exit rotate loop@%s -> exit block %s to last (exitFreq=%llu, blockFreq=%llu)\n",
            fn->name.c_str(), blockId(L->header).c_str(),
            blockId(bestExit).c_str(), (unsigned long long)bestFreq,
            (unsigned long long)topFreq);
    }
    return changed;
}

// Continuation-hoisting loop rotation. For a loop L that
// CONTAINS an inner loop, rotate L's contiguous block range so the inner loop's
// CONTINUATION -- the block in L that the inner loop exits to -- becomes the
// layout-TOP of L's range. The inner loop moves to the tail; its exit jumps
// BACKWARD to the spine top, and continuation -> ... -> inner-reentry falls
// through, so one taken branch does double duty (inner-exit + outer-iterate).
// This is clang's strfind spine, produced STRUCTURALLY (static BFI mispredicts
// the inner trip and clang mispredicts too, yet wins by this structure). Pure
// reorder; gated kBbSpineRotate.
static bool rotateNestedLoopSpine(CFG& cfg, AnalysisManager& am, Function* fn) {
    static const bool bbSpineRotate = kBbSpineRotate.asBool();
    if (!bbSpineRotate) return false;
    am.getResult<BlockFrequencyAnalysis>(cfg);
    am.getResult<LoopAnalysis>(cfg);

    const CfgOfMap cfgOf = buildCfgOf(cfg);

    const std::vector<LoopInfo*> ordered = LoopAnalysis::loopsInnermostFirst(cfg);

    const bool dbg = cfgDebugActive();
    bool changed = false;
    for (LoopInfo* L : ordered) {
        if (!L->header || !L->header->irBlock) continue;
        if (dbg) CFG_DEBUG_PRINT("BlockLayout",
            "%s: [spine] consider loop@%s children=%zu blocks=%zu\n",
            fn->name.c_str(), blockId(L->header).c_str(),
            L->children.size(), L->blocks.size());
        if (L->children.empty()) continue;                 // only loops CONTAINING an inner loop

        // Continuation = the hottest MERGE block in L (>=2 in-L predecessors, not
        // the header) -- where the loop's hot exit paths reconverge (strfind's
        // `while.end`: both the peeled first-char mismatch and the inner loop's
        // exit land there). NOT the inner loop's own exit target: the inner loop
        // is COLD for an absent-needle scan (6/7 positions mismatch at j=0 before
        // it iterates), so its continuation (freq ~0.3) is the wrong spine top;
        // the merge (freq ~2.7) is the real hot continuation.
        CFGBlock* cont = nullptr;
        uint64_t bestF = 0;
        for (CFGBlock* b : L->blocks) {
            if (!b->irBlock || b == L->header) continue;
            if (b->loop != L) continue;                    // directly in L, NOT a nested child block
            size_t inLpreds = 0;
            for (CFGBlock* p : b->predecessors) if (L->contains(p)) ++inLpreds;
            if (inLpreds < 2) continue;                    // not a merge
            if (b->frequency > bestF) { bestF = b->frequency; cont = b; }
        }
        if (dbg) CFG_DEBUG_PRINT("BlockLayout", "%s: [spine]   cont=%s freq=%llu\n",
            fn->name.c_str(), cont && cont->irBlock ? blockId(cont).c_str() : "<none>",
            (unsigned long long)bestF);
        if (!cont || !cont->irBlock) continue;

        const auto idx = layoutIndex(fn);
        const LoopWindow w = loopWindow(L->blocks, idx);
        if (!w.complete) continue;
        const size_t lo = w.lo, hi = w.hi;
        if (lo == 0) continue;                              // loop contains entry
        // NB: the window [lo,hi] may contain non-L blocks (phi.split critical-edge
        // splits LoopAnalysis didn't assign to L). Rotating them along is still a
        // valid permutation, and they belong to this loop's diamonds anyway.

        const std::vector<BasicBlock*> cur = currentOrder(fn);
        const double curCost = takenBranchCost(cur, cfgOf);

        // SCORE every rotation of [lo,hi] and take the best, instead of rotating
        // blind to `cont`: the hottest-merge-to-top rotation can be the WORST
        // choice (on s_find every pivot scores worse than leaving the range
        // alone, and `cont` to top worst of all).
        //
        // Rotation preserves cyclic order, so it cannot EXTRACT a block: clang's
        // `[advance][guard][inner-top]` needs cold pads OUT of the hot run, and
        // rotating the advance to the top instead drags them in behind it. So also
        // try partitioning -- cold blocks sunk to the range end, hot run rotated
        // within the space that frees up. Sinking is a pure reorder like the
        // rotation itself (terminators are explicit; nothing depends on adjacency).
        const double coldCut = bestF * 0.01;   // vs the hottest merge in this loop
        std::vector<BasicBlock*> hot, cold;
        for (size_t i = lo; i <= hi; ++i) {
            auto cit = cfgOf.find(cur[i]);
            const double f = (cit != cfgOf.end() && cit->second) ? cit->second->frequency : 0.0;
            (f < coldCut ? cold : hot).push_back(cur[i]);
        }

        double bestCost = curCost;
        std::vector<BasicBlock*> bestOrder;
        const char* bestWhy = nullptr;
        auto consider = [&](std::vector<BasicBlock*>&& cand, const char* why, size_t pivot) {
            const double c = takenBranchCost(cand, cfgOf);
            if (dbg) CFG_DEBUG_PRINT("BlockLayout",
                "%s: [spine]     cand %s pivot=%zu top=%s cost=%.4f%s\n",
                fn->name.c_str(), why, pivot,
                blockId(cfgNode(cand[lo], cfgOf)).c_str(), c,
                (c < curCost - 1e-9) ? "  BETTER" : "");
            if (c < bestCost - 1e-9) { bestCost = c; bestOrder = std::move(cand); bestWhy = why; }
        };

        // (a) plain rotations of the whole range.
        for (size_t pivot = lo + 1; pivot <= hi; ++pivot) {
            std::vector<BasicBlock*> cand = cur;
            std::rotate(cand.begin() + lo, cand.begin() + pivot, cand.begin() + hi + 1);
            consider(std::move(cand), "rot", pivot);
        }
        // (b) cold sunk to the range end, then every rotation of the hot run.
        if (!cold.empty() && hot.size() > 1) {
            for (size_t pivot = 0; pivot < hot.size(); ++pivot) {
                std::vector<BasicBlock*> cand = cur;
                std::vector<BasicBlock*> run = hot;
                std::rotate(run.begin(), run.begin() + pivot, run.end());
                size_t pos = lo;
                for (BasicBlock* b : run)  cand[pos++] = b;
                for (BasicBlock* b : cold) cand[pos++] = b;
                consider(std::move(cand), "sink+rot", pivot);
            }
        }

        if (bestOrder.empty()) {
            if (dbg) CFG_DEBUG_PRINT("BlockLayout",
                "%s: [spine]   DECLINE loop@%s -- nothing beats cost %.4f over "
                "[%zu,%zu] (%zu hot / %zu cold; cont %s is the hottest-merge pick)\n",
                fn->name.c_str(), blockId(L->header).c_str(), curCost, lo, hi,
                hot.size(), cold.size(), blockId(cont).c_str());
            continue;
        }

        reseatBlocks(fn, bestOrder);
        changed = true;
        CFG_DEBUG_PRINT("BlockLayout",
            "%s: spine-rotate loop@%s via %s -> %s to top (cost %.4f -> %.4f)\n",
            fn->name.c_str(), blockId(L->header).c_str(), bestWhy,
            blockId(cfgNode(fn->blocks[lo].get(), cfgOf)).c_str(),
            curCost, bestCost);
    }
    return changed;
}

// Give the loop header's FALL-THROUGH SLOT to a latch instead of the preheader.
//
// A header is entered once per loop ENTRY from the preheader and once per
// ITERATION from each latch, yet the block laid out immediately before it is
// normally the preheader -- so the free fall-through edge is spent on the rare
// path and every latch pays a taken backward branch. clang spends it the other
// way round: it places one arm's latch before the header and lets the entry pay
// an explicit `jmp`.
//
// binary_search's inner loop is a tail-duplicated diamond with TWO latches, and
// the two paths cost different amounts:
//
//     while.body#3 -> if.end#5 -> if.else#7 -> if.end#8   -Jcc-> while.body#3
//     while.body#3 -> if.end#5 -Jcc-> if.then#6 -> if.end.dup#15 -Jcc-> while.body#3
//
// The hi path takes one branch; the lo path takes two (the forward Jcc into
// if.then#6, then the backward Jcc home). Moving [if.else#7, if.end#8] to sit
// before the header makes the hi path re-enter by fall-through and inverts
// if.end#5, so BOTH paths cost one -- clang's shape.
//
// WHY MULTIPLE LATCHES IS THE GATE. With a SINGLE latch, moving a conditional
// back-edge before the header de-rotates the loop into a top-test shape that
// needs an EXTRA unconditional back-jump every iteration (see
// rotateBackedgeTails). With two or more latches, the header still keeps
// a conditional back-edge from the latch that was NOT moved, so no extra jump is
// manufactured. The moved latch's edge becomes free; the others are unchanged.
//
// A RUN, not a block. The latch alone is not enough: `if.end#8` only makes sense
// after `if.else#7`, which computes the value it tests. So the candidate moves
// the contiguous run ending at the latch, and every start point for that run is
// enumerated and scored rather than guessed.
//
// Scored with takenBranchCost (frequency x probability over every
// non-fall-through edge), and applied ONLY on a strict improvement -- the same
// discipline as the sibling rotations, and the reason this can be enabled
// without knowing in advance which loops it helps.
//
// Correctness: a pure reorder of fn->blocks. Every block keeps its explicit
// terminator and the emitter re-derives fall-through, so any permutation is
// legal; run() has already refused the function outright if
// any block lacks one.
static bool rotateLatchBeforeHeader(CFG& cfg, AnalysisManager& am, Function* fn) {
    static const bool on = kBbLatchBeforeHeader.asBool();
    if (!on) return false;

    // getResult only, NO invalidate: everything this pass runs after is a
    // REORDER of fn->blocks, which changes layout and not the CFG, so a cached
    // loop forest is still describing the right graph. The sibling rotations
    // acquire their analyses the same way; an invalidate would cost a full
    // recompute per function.
    am.getResult<BlockFrequencyAnalysis>(cfg);   // freq + succProb for the cost
    if (cfg.loops.empty()) return false;

    const CfgOfMap cfgOf = buildCfgOf(cfg);
    const bool dbg = cfgDebugActive();
    bool changed = false;

    // NEEDS `loop-merge-latches`. A multi-latch loop is only visible as one when
    // LoopAnalysis builds a loop per HEADER; per back edge, this shape arrives as
    // two LoopInfos each reporting a single latch and the gate below rejects
    // every case this pass exists for. LoopAnalysis does the merge, so there is
    // no second notion here of what a loop's latches are.
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->header || !L->header->irBlock) continue;
        struct { CFGBlock* header; std::vector<BasicBlock*> latches; size_t exits; }
            g{ L->header, {}, L->exitBlocks.size() };
        for (CFGBlock* src : L->backEdgeSources)
            if (src && src->irBlock) g.latches.push_back(src->irBlock);
        // NAME the latches and the members, not just count them: a bare
        // `latches=1` that disagrees with the layout audit (which shows every
        // Jcc back to the header) just looks like a loop this pass does not
        // apply to.
        if (dbg) {
            std::string ls, bs;
            for (BasicBlock* b : g.latches) { ls += blockId(cfgNode(b, cfgOf)); ls += " "; }
            for (CFGBlock* b : L->blocks)   { bs += blockId(b); bs += " "; }
            CFG_DEBUG_PRINT("BlockLayout",
                "%s: [latch-ft] consider header@%s latches=%zu [%s] exits=%zu "
                "blocks=%zu [%s]\n",
                fn->name.c_str(), blockId(g.header).c_str(), g.latches.size(),
                ls.c_str(), g.exits, L->blocks.size(), bs.c_str());
        }
        if (g.latches.size() < 2) {
            if (dbg) CFG_DEBUG_PRINT("BlockLayout",
                "%s: [latch-ft]   SKIP header@%s -- %zu latch(es); moving the only "
                "back-edge de-rotates into a top test\n",
                fn->name.c_str(), blockId(g.header).c_str(), g.latches.size());
            continue;
        }

        const auto idx = layoutIndex(fn);

        auto hIt = idx.find(g.header->irBlock);
        if (hIt == idx.end()) continue;
        const size_t h = hIt->second;
        if (h == 0) continue;                    // header IS entry: nothing can precede it

        // The loop's window in layout order. A run must stay inside it, so the
        // move cannot drag an unrelated block across the header. Contiguity is
        // NOT required: this permutes rather than rotating in place.
        const LoopWindow w = loopWindow(L->blocks, idx);
        if (!w.complete) continue;
        const size_t lo = w.lo, hi = w.hi;

        const std::vector<BasicBlock*> cur = currentOrder(fn);
        const double curCost = takenBranchCost(cur, cfgOf);

        double bestCost = curCost;
        std::vector<BasicBlock*> bestOrder;
        BasicBlock* bestLatch = nullptr;
        size_t bestStart = 0;

        for (BasicBlock* BT : g.latches) {
            auto bIt = idx.find(BT);
            if (bIt == idx.end()) continue;
            const size_t bi = bIt->second;
            if (bi <= h || bi > hi) continue;    // only a run laid out AFTER the header
            for (size_t s = h + 1; s <= bi; ++s) {
                if (s < lo) continue;
                std::vector<BasicBlock*> cand;
                cand.reserve(cur.size());
                for (size_t i = 0; i < cur.size(); ++i) {
                    if (i == h)
                        for (size_t r = s; r <= bi; ++r) cand.push_back(cur[r]);
                    if (i >= s && i <= bi) continue;   // the run, already placed
                    cand.push_back(cur[i]);
                }
                if (cand.size() != cur.size()) continue;   // defensive: not a permutation
                const double c = takenBranchCost(cand, cfgOf);
                if (dbg) CFG_DEBUG_PRINT("BlockLayout",
                    "%s: [latch-ft]     cand latch=%s run=[%s..%s] cost=%.4f%s\n",
                    fn->name.c_str(), blockId(cfgNode(BT, cfgOf)).c_str(),
                    blockId(cfgNode(cur[s], cfgOf)).c_str(),
                    blockId(cfgNode(cur[bi], cfgOf)).c_str(), c,
                    (c < curCost - 1e-9) ? "  BETTER" : "");
                if (c < bestCost - 1e-9) {
                    bestCost = c; bestOrder = std::move(cand);
                    bestLatch = BT; bestStart = s;
                }
            }
        }

        if (bestOrder.empty()) {
            if (dbg) CFG_DEBUG_PRINT("BlockLayout",
                "%s: [latch-ft]   DECLINE header@%s -- no run beats cost %.4f\n",
                fn->name.c_str(), blockId(g.header).c_str(), curCost);
            continue;
        }

        CFG_DEBUG_PRINT("BlockLayout",
            "%s: [latch-ft] header@%s: moved run [%s..%s] before the header "
            "(cost %.4f -> %.4f)\n",
            fn->name.c_str(), blockId(g.header).c_str(),
            blockId(cfgNode(cur[bestStart], cfgOf)).c_str(),
            blockId(cfgNode(bestLatch, cfgOf)).c_str(), curCost, bestCost);
        reseatBlocks(fn, bestOrder);
        changed = true;
    }
    return changed;
}

// gcc connect_traces' block copy (bb-reorder.cc 1243-1336), on
// the final order. A block P whose trailing jmp to Y is TAKEN gets a copy of Y right
// after it when Y is cheap to copy (copy_bb_p: >= 2 predecessors, <= 8 successors,
// <= 2 bytes, or <= 16 when the edge carries >= 10% of the entry frequency) and the copy
// needs no jump of its own: Y leaves the function, or one of Y's successors is P's next
// block. Departures, both refusals: a loop header (gcc copies one only when rotating)
// and isNonClonableOp (gcc copies calls). Returns the number of copies made.
// Block i of the emission order (P), the block after it (N), and P's trailing jmp when
// that jmp is TAKEN (it does not target N); `jmp` is null otherwise.
struct LayoutTakenJmp { BasicBlock* P = nullptr; BasicBlock* N = nullptr; Instruction* jmp = nullptr; };
static LayoutTakenJmp takenJmpAt(Function* fn, size_t i) {
    LayoutTakenJmp t;
    t.P = fn->blocks[i].get();
    t.N = (i + 1 < fn->blocks.size()) ? fn->blocks[i + 1].get() : nullptr;
    if (t.P->instructions.empty()) return t;
    Instruction& jmp = t.P->instructions.back();
    if (jmp.op == Op::X86_JMP && jmp.targetBlock && jmp.targetBlock != t.N) t.jmp = &jmp;
    return t;
}

// A copy of `src`'s instructions as a new block labelled `<src><suffix>`, placed at
// position `at` of the emission order. Returns it; `cfgb` receives its CFG node.
static BasicBlock* insertBlockCopy(Function* fn, CFG& cfg, const BasicBlock* src, const char* suffix,
                                   size_t at, uint32_t alignLoopId, CFGBlock*& cfgb) {
    const std::string lbl = std::string(src->label.c_str()) + suffix;
    NewCfgBlock c = cfgMakeBlock(cfg, lbl.c_str());
    c.ir->instructions = src->instructions;
    c.ir->alignLoopId = alignLoopId;
    std::unique_ptr<BasicBlock> owned = std::move(fn->blocks.back());   // cfgMakeBlock appended it
    fn->blocks.pop_back();
    fn->blocks.insert(fn->blocks.begin() + static_cast<std::ptrdiff_t>(at), std::move(owned));
    cfgb = c.cfgb;
    return c.ir;
}

static int copyOnConnect(Function* fn, CFG& cfg, AnalysisManager& am, const CfgOfMap& cfgOf) {
    static const bool on = kLayoutCopyOnConnect.asBool();
    if (!on) return 0;
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<BlockFrequencyAnalysis>(cfg);
    // Predecessors still reaching the original: the last one keeps it, as in gcc,
    // where copy_bb_p is asked of the CFG as it stands after earlier copies.
    std::unordered_map<CFGBlock*, size_t> predsLeft;
    int copies = 0;
    for (size_t i = 0; i < fn->blocks.size(); ++i) {
        const LayoutTakenJmp t = takenJmpAt(fn, i);
        if (!t.jmp) continue;
        Instruction& jmp = *t.jmp;
        BasicBlock* P = t.P;
        BasicBlock* N = t.N;
        BasicBlock* Y = jmp.targetBlock;
        CFGBlock* pc = cfgNode(P, cfgOf);
        CFGBlock* yc = cfgNode(Y, cfgOf);
        if (!pc || !yc) continue;   // P unreachable: nothing runs this jump
        CFGBlock* nc = N ? cfgNode(N, cfgOf) : nullptr;
        auto pl = predsLeft.try_emplace(yc, yc->predecessors.size()).first;
        const double edge = static_cast<double>(BlockFrequencyAnalysis::edgeFreq(pc, yc));
        const char* why = nullptr;
        size_t bytes = 0;
        if (Y == P) why = "self";
        else if (!yc->successors.empty() &&
                 std::find(yc->successors.begin(), yc->successors.end(), nc) == yc->successors.end())
            why = "copy would need a jump of its own";
        else why = copyBbRefusal(*fn, yc, pl->second, edge, bytes);
        if (why) {
            CFG_DEBUG_PRINT("BlockLayout", "[BB-copy] %s: %s -jmp-> %s (next %s, edge %.0f): DECLINE (%s)\n",
                fn->name.c_str(), blockId(pc).c_str(), blockId(yc).c_str(), blockId(nc).c_str(), edge, why);
            continue;
        }
        // A copy between two blocks of one alignment loop is inside that loop's span.
        CFGBlock* copyNode = nullptr;
        jmp.targetBlock = insertBlockCopy(fn, cfg, Y, ".cc", i + 1,
            (N && N->alignLoopId == P->alignLoopId) ? P->alignLoopId : 0u, copyNode);
        --pl->second;
        CFG_DEBUG_PRINT("BlockLayout", "[BB-copy] %s: %s -jmp-> %s (next %s, edge %.0f): COPY %zu bytes as %s\n",
            fn->name.c_str(), blockId(pc).c_str(), blockId(yc).c_str(), blockId(nc).c_str(), edge, bytes,
            blockId(copyNode).c_str());
        ++copies;
        ++i;   // the copy ends in Y's terminator; the inversion after this settles its fall-through
    }
    return copies;
}

// On the final order: a taken `jmp Y` inside an innermost loop, where the straight-line
// run from Y to the loop's next in-loop conditional branch D is at most 4 instructions
// (LLVM's -O3 tail-dup-size), gets its own copy of that run right after it, and the copy
// jumps to D. A shared tail is entered in its middle by every predecessor but one; with a
// copy each predecessor lands on D (a threaded state machine whose transitions share
// advance + bound check + load tails, say). Returns the runs copied.
static int copyJmpTails(Function* fn, CFG& cfg, const CfgOfMap& cfgOf) {
    static const bool on = kLayoutCopyJmpTail.asBool();
    if (!on) return 0;
    const size_t kMaxInstrs = 4;
    int copies = 0;
    for (size_t i = 0; i < fn->blocks.size(); ++i) {
        const LayoutTakenJmp tj = takenJmpAt(fn, i);
        CFGBlock* pc = tj.jmp ? cfgNode(tj.P, cfgOf) : nullptr;
        if (!pc || !pc->loop || !pc->loop->children.empty()) continue;
        const LoopInfo* L = pc->loop;
        std::vector<BasicBlock*> run;
        BasicBlock* D = nullptr;
        const char* why = nullptr;
        size_t instrs = 0;
        for (BasicBlock* y = tj.jmp->targetBlock; ; ) {
            CFGBlock* yc = cfgNode(y, cfgOf);
            if (!yc || yc->loop != L) { why = "leaves the loop"; break; }
            bool inLoopBranch = false;
            for (const Instruction& in : y->instructions) {
                if (isNonClonableOp(in.op)) why = "call / switch / asm";
                if (isJccOp(in.op)) {
                    CFGBlock* tgt = in.targetBlock ? cfgNode(in.targetBlock, cfgOf) : nullptr;
                    if (tgt && tgt->loop == L) inLoopBranch = true;
                }
            }
            const size_t n = static_cast<size_t>(copyCost(*y));   // NOPs and jumps are free
            if (why) break;
            if (inLoopBranch) {
                // A run ending at the header is the loop's latch: copying it gives the loop
                // a second back edge, measured +4.57% on qsort_int's partition loop.
                if (yc->isLoopHeader) why = "ends at the loop header";
                else D = y;
                break;
            }
            if (yc->isLoopHeader) { why = "loop header"; break; }
            if (y == tj.P || std::find(run.begin(), run.end(), y) != run.end()) { why = "cycle"; break; }
            const Instruction& last = y->instructions.back();
            if (last.op != Op::X86_JMP || !last.targetBlock) { why = "run does not end in a jump"; break; }
            instrs += n;
            if (instrs > kMaxInstrs) { why = "over 4 instructions"; break; }
            run.push_back(y);
            y = last.targetBlock;
        }
        if (!D || run.empty()) {
            CFG_DEBUG_PRINT("BlockLayout", "[BB-tailcopy] %s: %s -jmp-> %s: DECLINE (%s)\n",
                fn->name.c_str(), blockId(pc).c_str(), blockId(cfgNode(tj.jmp->targetBlock, cfgOf)).c_str(),
                why ? why : "the target is the branch itself");
            continue;
        }
        size_t at = i + 1;
        std::vector<BasicBlock*> made;
        for (BasicBlock* y : run) {
            CFGBlock* copyNode = nullptr;   // inside P's loop, so inside its alignment span
            made.push_back(insertBlockCopy(fn, cfg, y, ".tc", at, tj.P->alignLoopId, copyNode));
            ++at;
        }
        tj.jmp->targetBlock = made.front();
        for (size_t k = 0; k + 1 < made.size(); ++k) made[k]->instructions.back().targetBlock = made[k + 1];
        // The last copy's trailing jmp is the run's, so it already reaches D.
        CFG_DEBUG_PRINT("BlockLayout", "[BB-tailcopy] %s: %s -jmp-> %s: COPY %zu block(s), %zu instr(s), then -> %s\n",
            fn->name.c_str(), blockId(pc).c_str(), blockId(cfgNode(run.front(), cfgOf)).c_str(),
            run.size(), instrs, blockId(cfgNode(D, cfgOf)).c_str());
        ++copies;
        i = at - 1;   // past the copies
    }
    return copies;
}

// After a step that COPIED blocks: the edges rebuilt from the retargeted branches, and
// the analyses and naming map every later step reads.
static void rebuildAfterBlockCopy(CFG& cfg, AnalysisManager& am, CfgOfMap& cfgOf) {
    cfg.rebuildEdges();
    am.invalidate();
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<BlockFrequencyAnalysis>(cfg);
    cfgOf = buildCfgOf(cfg);
}

static bool markLoopAlignment(CFG& cfg, AnalysisManager& am, Function* fn);
static bool layoutBlocks(CFG& cfg, AnalysisManager& am, Function* fn, Strategy strat,
                         CfgOfMap& cfgOf, bool changed);
static void rotateBackedgeTails(CFG& cfg, AnalysisManager& am, Function* fn, CfgOfMap& cfgOf);
static bool finishLayout(CFG& cfg, AnalysisManager& am, Function* fn, Strategy strat,
                         CfgOfMap& cfgOf);

bool BlockLayout::run(CFG& cfg, AnalysisManager& am) {
    // BFI validation trigger: PHORM_BP_DUMP computes + dumps the Layer-1/2
    // analyses here, where the loop forest is available. Placed before the
    // early-out so it fires even when layout is off.
    static const bool bpDump = kBpDump.asBool();
    if (bpDump) am.getResult<BlockFrequencyAnalysis>(cfg);   // pulls Layer 1 too

    const Strategy strat = strategyFromEnv();
    const bool doAlign = loopAlignEnabled();
    if (strat == Strategy::Off && !doAlign) return false;

    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2) return false;

    // Naming map for every trace in this function. Reordering permutes fn->blocks
    // and rebuildEdges reuses the CFGBlock objects, so neither changes which CFG
    // node an IR block belongs to; only copyOnConnect adds blocks, and rebuilds it.
    CfgOfMap cfgOf = buildCfgOf(cfg);

    bool changed = false;
    if (doAlign) { CFG_PASS_TIME("BlockLayout::MarkAlign"); changed = markLoopAlignment(cfg, am, fn); }
    return layoutBlocks(cfg, am, fn, strat, cfgOf, changed);
}

// ------------------------------------------------------------------------
// Mark loop-header blocks for 16-byte alignment in the JIT. Runs
// independent of the layout strategy (alignment doesn't reorder, so it
// needs no terminator guard) and on the FINAL CFG -- loop headers are a
// CFG property, unaffected by a later reorder, so marking here is stable.
// ------------------------------------------------------------------------
static bool markLoopAlignment(CFG& cfg, AnalysisManager& am, Function* fn) {
    bool changed = false;
    {
        // Loop-header marking needs the loop forest (cb->loop / isLoopHeader).
        // Don't force a rebuild+invalidate+recompute: BranchFold (the pass right
        // before us) already left edges fresh AND either invalidated LoopAnalysis
        // (when it folded — clearing cfg.loops / block->loop in lockstep) or left
        // a valid cached result (when it didn't). FrameFinalize between is
        // validation-only. So getResult reuses the cache when valid and recomputes
        // only when BranchFold genuinely changed the CFG — saving the recompute on
        // ast's two giant functions in the common no-fold path.
        am.getResult<ReachabilityAnalysis>(cfg);
        am.getResult<DominanceAnalysis>(cfg);
        am.getResult<LoopAnalysis>(cfg);
        // Hotness gate (opt-in). Both production compilers refuse to spend
        // padding on a cold loop -- LLVM's alignBlocks() bails when the block is
        // cold relative to the function entry (ColdProb 1/5) or to its own loop
        // header, GCC's compute_alignments() gates on a profile-count threshold.
        //
        // Free under the default strategy: chainPlacementOrder already computes BFI
        // and AnalysisManager caches, so asking here only moves the call earlier.
        // It IS an added analysis when layout is off but alignment is on.
        // Read ONCE, like the kBpDump gate above: BlockLayout::run is called per
        // function, and a Flag read goes through the registry each time. Nothing
        // overrides these mid-process (no FlagOverride targets them), so caching
        // is safe -- same treatment kIndvars gets in widenAffineIVs.
        static const bool hotGate = kLoopAlignHot.asBool();
        // Entry-vs-backedge ratio gate (opt-in, separate from the coldness gate
        // above so the two can be A/B'd independently). A pad only pays for
        // itself if the loop ITERATES enough per ENTRY: the NOPs sit on the
        // fall-through entry path and are executed once per entry, while the
        // alignment they buy helps once per back edge. GCC states this directly
        // -- `branch_count > fallthru_count * param_align_loop_iterations`
        // (default 4) -- and LLVM's structural equivalent aligns unconditionally
        // only when NO layout predecessor falls through, else when that
        // fall-through edge is cold relative to the block.
        //
        // BlockFrequencyAnalysis makes this cheap: a header's frequency is
        // already "roughly the loop trip count" times the frequency reaching it,
        // so trips = header.frequency / (frequency arriving from OUTSIDE the
        // loop).
        static const bool ratioGate = kLoopAlignRatio.asBool();
        static const bool dumpAlign  = kDumpLoopAlign.asBool();
        // The dump needs the frequency model too: the trip count is the input the
        // align decision turns on, and a candidate line that omits it cannot say
        // WHY a loop was or was not judged worth padding.
        if (hotGate || ratioGate || dumpAlign)
            am.getResult<BlockFrequencyAnalysis>(cfg);
        // CFGBlock::frequency is fixed point: the function entry is kEntryFreq.
        static const double hotMin  = static_cast<double>(kLoopAlignHotFrac.asInt()) / 100.0;
        static const double tripMin = static_cast<double>(kLoopAlignRatioMin.asInt());
        // Per-function id source for alignLoopId. Ids need only be unique
        // WITHIN a function -- the emitter compares them inside one Function.
        uint32_t alignLoopSeq = 0;
        for (auto& cb : cfg.blocks) {
            // Align ONLY innermost-loop headers (loop with no nested children).
            // Aligning every header in a deep nest fragments the hot region
            // with padding and blows it out of the µop cache — measured +22..42%
            // on a 6-deep matmul. The innermost loop is the hot one; one pad
            // there is the win (e.g. SHA-1) without bloating the nest.
            bool want = cb->isLoopHeader && cb->loop &&
                        cb->loop->children.empty();
            // Why a loop header did NOT become an alignment candidate. The
            // emitter can only report decisions for blocks it was handed, so
            // "never marked" is invisible downstream -- and it is the failure
            // that reads most like "nothing changed" in a byte dump.
            const char* candWhy = nullptr;
            if (cb->isLoopHeader && !want) {
                candWhy = (cb->loop && !cb->loop->children.empty())
                            ? "not-innermost(has nested loops)"
                            : "no-loop-info";
            }
            if (want && hotGate &&
                static_cast<double>(cb->frequency) <
                    hotMin * static_cast<double>(BlockFrequencyAnalysis::kEntryFreq)) {
                want = false;
                candWhy = "cold(below loop-align-hot-frac of entry)";
            }
            if (want && ratioGate) {
                // Shared with IV widening's profitability gate; -1.0 means no
                // modelled entry, i.e. no basis to judge, so don't reject.
                const double trip =
                    BlockFrequencyAnalysis::averageTripCount(cb.get());
                if (trip >= 0.0 && trip < tripMin) {
                    want = false;
                    candWhy = "low-trip(below loop-align-ratio-min)";
                }
            }
            static const bool skipCallLoops = kLoopAlignSkipCalls.asBool();
            if (want && skipCallLoops) {
                // Call-exclusion gate (RyuJIT): a loop that
                // contains a call isn't a tight kernel and the call flushes the
                // pipeline anyway — skip it. Semantic check only.
                //
                // NO byte estimate is computed here, and not because this pass
                // runs pre-lowering: the predictors price branches unrelaxed (a
                // Jcc counts 6 and emits 2; an elided fall-through jmp still
                // charges 5), so no predictor can size a loop body -- a 23-byte
                // loop predicts as 41, enough to fail the emitter's size and
                // padding-budget tests. We publish MEMBERSHIP; the emitter
                // measures real emitted lengths.
                for (CFGBlock* b : cb->loop->blocks) {
                    for (const auto& ins : b->irBlock->instructions) {
                        if (isCallOp(ins.op)) { want = false; candWhy = "contains-call"; break; }
                    }
                    if (!want) break;
                }
            }
            // Per-function loop ids, assigned in block order. Only meaningful
            // against alignLoopHeader on the header block; equality groups a
            // loop's members for the emitter's size sum.
            const uint32_t loopId = want ? ++alignLoopSeq : 0u;
            if (dumpAlign && cb->isLoopHeader) {
                std::fprintf(stderr,
                    "[LOOPALIGN-CAND] %s blk=%s marked=%d id=%u blocks=%zu exits=%zu "
                    "trip=%.2f freq=%llu%s%s\n",
                    fn->name.c_str(), cb->label().c_str(), (int)want, loopId,
                    cb->loop ? cb->loop->blocks.size() : (size_t)0,
                    cb->loop ? cb->loop->exitBlocks.size() : (size_t)0,
                    BlockFrequencyAnalysis::averageTripCount(cb.get()),
                    // uint64_t is `unsigned long` on LP64, so a %llu format is
                    // a -Werror=format break on Linux. Cast, matching the other
                    // frequency prints in this file.
                    (unsigned long long)cb->frequency,
                    candWhy ? "  reason=" : "", candWhy ? candWhy : "");
            }
            if (cb->irBlock->alignLoopHeader != want) {
                cb->irBlock->alignLoopHeader = want;
                changed = true;
            }
            // Publish the loop's SHAPE for the emitter's pad cost model; see
            // BasicBlock::alignLoopMultiExit. Not a decision here -- the emitter
            // weighs it against the pad size, which is the half this pass cannot
            // know (block_layout has no usable byte count; see alignLoopId).
            const bool multiExit = want && cb->loop && cb->loop->exitBlocks.size() > 1;
            if (cb->irBlock->alignLoopMultiExit != multiExit) {
                cb->irBlock->alignLoopMultiExit = multiExit;
                changed = true;
            }
            if (want) {
                // Tag every member (the header included) so the emitter can sum
                // the loop's real encoded size without needing loop structure.
                for (CFGBlock* b : cb->loop->blocks) {
                    if (b->irBlock->alignLoopId != loopId) {
                        b->irBlock->alignLoopId = loopId;
                        changed = true;
                    }
                }
            } else if (cb->irBlock->alignLoopId != 0 && cb->isLoopHeader) {
                cb->irBlock->alignLoopId = 0;
                changed = true;
            }
        }
    }
    return changed;
}

// The reorder, the loop rotations and the alignment-mark fixups, after markLoopAlignment.
static bool layoutBlocks(CFG& cfg, AnalysisManager& am, Function* fn, Strategy strat,
                         CfgOfMap& cfgOf, bool changed) {
    if (strat == Strategy::Off) {   // alignment-only run
        finalizeAlignMarks(fn, cfg, am, cfgOf);
        return changed;
    }

    // Safety guard (see endsInUncondTerminator): every block must carry its
    // control flow explicitly, or reordering is unsound. Conservative bail.
    for (auto& bb : fn->blocks) {
        if (!endsInUncondTerminator(bb.get())) {
            // NAME THE BLOCK AND ITS LAST OP. This bail costs the function its
            // ENTIRE layout -- no reordering, no Jcc inversion, no fall-through
            // selection -- so it is a silent whole-function pessimization, not a
            // missing micro-optimization, and the function's name alone says a
            // block is malformed but not WHICH.
            const std::string lastText = bb->instructions.empty()
                ? std::string("<empty block>")
                : renderInstr(bb->instructions.back());
            CFG_DEBUG_PRINT("BlockLayout",
                "%s: bail -- block '%s' ends without explicit terminator "
                "(%zu instrs, last=%s)\n",
                fn->name.c_str(), blockId(cfgNode(bb.get(), cfgOf)).c_str(),
                bb->instructions.size(), lastText.c_str());
            finalizeAlignMarks(fn, cfg, am, cfgOf);
            return false;
        }
    }

    BasicBlock* entry = fn->entryOrFirst();

    // Build the target order per strategy.
    std::vector<BasicBlock*> target;
    if (strat == Strategy::Greedy || strat == Strategy::Exttsp ||
        strat == Strategy::LoopChain || strat == Strategy::MbpChain) {
        // Fresh CFG edges for the trace (the last pipeline rebuild predates
        // FrameFinalize; control flow is unchanged but rebuild defensively so
        // successors are exact). Mutating the CFG is fine — this is the last
        // pass, and only the order-independent soundness check reads it after.
        cfg.rebuildEdges();
        // rebuildEdges clears successors/predecessors but reuses the CFGBlock
        // objects, leaving each block->loop pointer stale. Recompute the loop
        // forest so the loop-aware branch probability sees correct
        // innermost-loop membership and depth. ext-TSP always needs it (it
        // weights every edge); greedy only when its heuristic is enabled.
        // Reachability + Dominance are LoopAnalysis dependencies.
        if (strat == Strategy::Exttsp || strat == Strategy::LoopChain ||
            strat == Strategy::MbpChain || loopHeuristicEnabled()) {
            CFG_PASS_TIME("BlockLayout::Analyses");
            am.invalidate();
            am.getResult<ReachabilityAnalysis>(cfg);
            am.getResult<DominanceAnalysis>(cfg);
            am.getResult<LoopAnalysis>(cfg);
        }
        const size_t blocksBefore = fn->blocks.size();
        {
            CFG_PASS_TIME("BlockLayout::Order");
            target = strat == Strategy::Exttsp   ? extTspOrder(cfg)
                   : strat == Strategy::LoopChain ? loopAwareChainOrder(cfg)
                   : strat == Strategy::MbpChain  ? chainPlacementOrder(cfg, am)
                   :                                greedyChainOrder(cfg);
        }
        CFG_PASS_TIME("BlockLayout::CopyRebuild");
        if (fn->blocks.size() != blocksBefore) {
            // The placer copied blocks while connecting chains (chain_placement.cpp, connectingCopy).
            rebuildAfterBlockCopy(cfg, am, cfgOf);
            CFG_DEBUG_PRINT("BlockLayout", "%s: placement copied %zu block(s)\n",
                fn->name.c_str(), fn->blocks.size() - blocksBefore);
        }
    } else {
        target.reserve(fn->blocks.size());
        target.push_back(entry);
        for (auto& bb : fn->blocks)
            if (bb.get() != entry) target.push_back(bb.get());
        if (strat == Strategy::Reverse)
            std::reverse(target.begin() + 1, target.end());
    }

    // Sanity: a complete permutation with entry first. Bail rather than apply a
    // malformed order (would drop or duplicate blocks).
    if (target.size() != fn->blocks.size() || target.empty() || target[0] != entry) {
        CFG_DEBUG_PRINT("BlockLayout",
            "%s: bail — layout produced %zu of %zu blocks (entry-first=%d)\n",
            fn->name.c_str(), target.size(), fn->blocks.size(),
            (!target.empty() && target[0] == entry) ? 1 : 0);
        finalizeAlignMarks(fn, cfg, am, cfgOf);
        return changed;   // a malformed reorder still keeps any alignment marks
    }

    layoutAudit(fn, cfgOf, target, "final");

    // No-op if the order is unchanged (Identity, or a trace that coincided).
    bool reordered = false;
    for (size_t i = 0; i < target.size(); ++i) {
        if (fn->blocks[i].get() != target[i]) { reordered = true; break; }
    }
    if (!reordered) {   // order unchanged; alignment marks may still have changed
        finalizeAlignMarks(fn, cfg, am, cfgOf);
        return changed;
    }

    // Apply: move the owning unique_ptrs into the new order. (cfg.blocks holds
    // separate CFGBlock nodes pointing at the same BasicBlocks; it isn't read
    // again for emission, so only Function::blocks needs reordering.)
    std::unordered_map<BasicBlock*, std::unique_ptr<BasicBlock>> owned;
    owned.reserve(fn->blocks.size());
    for (auto& bb : fn->blocks) {
        BasicBlock* p = bb.get();
        owned[p] = std::move(bb);
    }
    fn->blocks.clear();
    fn->blocks.reserve(target.size());
    for (BasicBlock* p : target)
        fn->blocks.push_back(std::move(owned[p]));

    CFG_DEBUG_PRINT("BlockLayout", "%s: reordered %zu blocks (%s)\n",
        fn->name.c_str(), fn->blocks.size(),
        strat == Strategy::Greedy ? "greedy" :
        strat == Strategy::Reverse ? "reverse" : "identity");

    // Loop-aware chain rotation. After the greedy/extTSP global trace,
    // walk every innermost loop and ensure its back-edge tail (the in-loop
    // block whose terminator is an unconditional JMP to the header) sits
    // immediately before the header in linear order. The JMP then elides as
    // a fall-through (jit_emitter_self.cpp's "next reachable block" check),
    // converting `back-edge tail -> JMP header` into a free fall-through.
    // Cost : whatever block W was previously at hIdx-1 (often the entry's
    // first chain) now needs its JMP-to-header emitted (was elided). Hot
    // win = N-iter -1 jmp ; cold cost = +1 jmp per function call. Net
    // positive whenever the loop runs more than once.
    //
    // Production-compiler equivalent : LLVM MachineBlockPlacement's
    // `rotateLoop` pass + GCC bb-reorder's loop-aware trace formation.
    // Both rotate the loop chain so the back-edge fall-throughs land,
    // integrated into placement rather than as a post-step ; this is the
    // post-step variant, simpler to bolt on and identical in result for
    // the patterns Phorm's SSA destruction produces.
    //
    // PHORM_BB_BACKEDGE_FALLTHROUGH=0 disables (default on). This is the
    // block-PLACEMENT fall-through, distinct from the structural top->bottom
    // rotation (`loop-rotate` / loop_rotation.cpp).
    static const bool bbBackedgeFallthroughEnabled = kBbBackedgeFallthrough.asBool();
    if (bbBackedgeFallthroughEnabled) {
        CFG_PASS_TIME("BlockLayout::BackedgeTails");
        rotateBackedgeTails(cfg, am, fn, cfgOf);
    }
    return finishLayout(cfg, am, fn, strat, cfgOf);
}

static void rotateBackedgeTails(CFG& cfg, AnalysisManager& am, Function* fn, CfgOfMap& cfgOf) {
    {
        am.invalidate();
        am.getResult<ReachabilityAnalysis>(cfg);
        am.getResult<DominanceAnalysis>(cfg);
        am.getResult<LoopAnalysis>(cfg);

        // Process innermost loops first (post-order). A nested rotation must
        // not be shadowed by the outer loop's chain placement.
        const std::vector<LoopInfo*> orderedLoops = LoopAnalysis::loopsInnermostFirst(cfg);

        bool relocated = false;
        for (LoopInfo* L : orderedLoops) {
            if (!L->header || !L->header->irBlock) continue;

            // SINGLE-EXIT LOOPS ONLY, and the cost note above is exactly why.
            //
            // "Net positive whenever the loop runs more than once" assumes the
            // block this displaces is COLD -- "+1 jmp per function call". True
            // for a counted loop, whose single exit leaves for good. FALSE for a
            // SEARCH loop: a hash probe can displace a block that runs once per
            // OUTER iteration, not once per call, while the probe itself
            // averages ~1.5 iterations -- so the exit is taken once per key and
            // the back edge only ~0.5 times. The back edge is the RARER edge
            // there, and handing it the fall-through costs more than it saves,
            // while a counted `for 0..n` gains ~9% from it: a per-loop decision.
            //
            // A FREQUENCY gate cannot make that decision: the static model
            // believes a 5.3-iteration trip count for a probe that runs 1.5 and
            // would relocate anyway. COUNTED-vs-SEARCH is structural,
            // available here without SCEV (invalid post-SSA anyway), and does not
            // depend on the trip count being right: a loop with several exits has
            // data-dependent exits, and its back edge cannot be assumed dominant.
            if (L->exitBlocks.size() > 1) {
                CFG_DEBUG_PRINT("BlockLayout",
                    "%s: [backedge-ft] SKIP loop@%s -- %zu exits (search-shaped; "
                    "the back edge is not the dominant edge)\n",
                    fn->name.c_str(), blockId(L->header).c_str(),
                    L->exitBlocks.size());
                continue;
            }
            BasicBlock* H = L->header->irBlock;

            // The back-edge tail : an in-loop block whose terminator is an
            // unconditional JMP to H. (A latch with a Jcc-to-H back-edge is
            // already handled : after this pass, its JMP-to-fall-through
            // either elides naturally or wasn't elidable before. We rotate
            // ONLY the unconditional-JMP form because that's the JMP we can
            // make disappear by a layout adjustment.)
            //
            // Bail when multiple candidates exist (multi-back-edge loops :
            // can only place one adjacent to H ; without PGO we don't know
            // which is hotter, so leave it to greedy/extTSP).
            BasicBlock* BT = nullptr;
            bool multiple = false;
            for (CFGBlock* src : L->backEdgeSources) {
                if (!src || !src->irBlock) continue;
                auto& ins = src->irBlock->instructions;
                if (ins.empty()) continue;
                const Instruction& last = ins.back();
                // ONLY an unconditional JMP-to-header tail is a relocation
                // candidate. A CONDITIONAL back-edge (a latch ending `Jcc->H`) is
                // the loop's natural bottom test — the ideal do-while form, one
                // taken conditional per iteration. Relocating it before the header
                // de-rotates the loop into a top-test shape that needs an EXTRA
                // unconditional back-jump every iteration (+67..119% measured on
                // such loops). This relocation exists solely
                // to rescue an unconditional JMP tail stranded far from its header
                // (the greedy pathology); a conditional back-edge is never
                // stranded, so it must be left in place under every strategy.
                bool isBackTail = (last.op == Op::X86_JMP && last.targetBlock == H);
                if (!isBackTail) continue;
                if (BT) { multiple = true; break; }
                BT = src->irBlock;
            }
            if (multiple || !BT) continue;
            if (BT == H) continue;   // self-loop : the JMP back-edge is already inside H

            size_t btIdx = SIZE_MAX, hIdx = SIZE_MAX;
            for (size_t i = 0; i < fn->blocks.size(); ++i) {
                if (fn->blocks[i].get() == BT) btIdx = i;
                if (fn->blocks[i].get() == H)  hIdx = i;
            }
            if (btIdx == SIZE_MAX || hIdx == SIZE_MAX) continue;
            if (hIdx == 0) continue;                       // entry-as-header : can't insert before
            if (btIdx + 1 == hIdx) continue;               // already adjacent

            // Profitability: the move is only worth making if it actually lowers
            // the taken-JMP count. It is NOT a guaranteed win -- see
            // countTakenJmps -- because vacating BT's slot can cost the block
            // before it the fall-through it already had. Score the candidate
            // order and require a strict improvement.
            {
                const std::vector<BasicBlock*> cur = currentOrder(fn);
                std::vector<BasicBlock*> cand = cur;
                BasicBlock* moved = cand[btIdx];
                cand.erase(cand.begin() + btIdx);
                cand.insert(cand.begin() + (btIdx < hIdx ? hIdx - 1 : hIdx), moved);
                if (countTakenJmps(cand) >= countTakenJmps(cur)) {
                    CFG_DEBUG_PRINT("BlockLayout",
                        "%s: DECLINE back-edge relocation of %s before %s "
                        "(takenJmp %d -> %d, not an improvement)\n",
                        fn->name.c_str(), blockId(cfgNode(BT, cfgOf)).c_str(),
                        blockId(cfgNode(H, cfgOf)).c_str(),
                        countTakenJmps(cur), countTakenJmps(cand));
                    continue;
                }
            }

            // Move BT to immediately precede H.
            auto bt_owned = std::move(fn->blocks[btIdx]);
            fn->blocks.erase(fn->blocks.begin() + btIdx);
            if (btIdx < hIdx) --hIdx;
            fn->blocks.insert(fn->blocks.begin() + hIdx, std::move(bt_owned));

            // Migrate loop-header alignment from H to BT. Rationale : the
            // back-edge JNE in the latch targets BT (the back-edge tail),
            // not H -- alignment NOPs at BT are reached by the back-edge
            // each iter and align the actual re-entry point. Leaving the
            // mark on H means NOPs sit BETWEEN BT and H on BT's fall-
            // through, so they'd run every iter (defeating I-cache
            // alignment's purpose). With the mark on BT, NOPs sit before
            // BT (between entry and BT in layout), entry's existing
            // `jmp H` jumps past them, and back-edge JNE lands on the
            // aligned BT. The loop id travels with the mark so the emitter
            // measures the same loop from BT; H keeps its id because it is
            // still a MEMBER of that loop (only the header mark moves).
            if (H->alignLoopHeader) {
                BT->alignLoopHeader   = true;
                BT->alignLoopId       = H->alignLoopId;
                // The shape travels with the header mark: it describes the LOOP,
                // and the emitter reads it off whichever block carries the mark.
                BT->alignLoopMultiExit = H->alignLoopMultiExit;
                H->alignLoopHeader     = false;
            }

            CFG_DEBUG_PRINT("BlockLayout",
                "%s: loop-rotate placed %s before header %s (back-edge fall-through)\n",
                fn->name.c_str(), blockId(cfgNode(BT, cfgOf)).c_str(),
                blockId(cfgNode(H, cfgOf)).c_str());
            relocated = true;
        }
        if (relocated) {
            CFG_DEBUG_PRINT("BlockLayout",
                "%s: relocated >=1 back-edge tail(s) for fall-through\n",
                fn->name.c_str());
        }
    }
}

// The rotations, the branch-polarity inversion and the alignment re-homing, on the
// final block order.
static bool finishLayout(CFG& cfg, AnalysisManager& am, Function* fn, Strategy strat,
                         CfgOfMap& cfgOf) {
    // MBP frequency-driven loop rotation (findBestLoopExit + rotateLoop) on the
    // now-final block order, before the polarity invert cleans up the resulting
    // Jcc. Gated on kBbHotExitRotate; consumes BFI. Runs after the back-edge pass
    // so it has the last word on loop layout.
    { CFG_PASS_TIME("BlockLayout::HotExit");      rotateLoopsForHotExit(cfg, am, fn); }
    { CFG_PASS_TIME("BlockLayout::Spine");        rotateNestedLoopSpine(cfg, am, fn); }
    { CFG_PASS_TIME("BlockLayout::LatchFirst");   rotateLatchBeforeHeader(cfg, am, fn); }

    // Branch-polarity inversion: after the final order, turn a [Jcc T1; JMP T2]
    // whose Jcc targets the ADJACENT block into a fall-through (see
    // invertBranchesForFallthrough). LoopChain's exit-continuation placement
    // deliberately puts the hot exit adjacent as the Jcc target; inversion makes
    // it the free fall-through. Only fires on jccToNext blocks (greedy/extTSP
    // place the hot target as the JMP successor and produce none).
    if (strat == Strategy::LoopChain || strat == Strategy::MbpChain) {
        CFG_PASS_TIME("BlockLayout::Finish");
        int inv = invertBranchesForFallthrough(fn);
        if (inv) CFG_DEBUG_PRINT("BlockLayout",
            "%s: inverted %d branch(es) for fall-through\n", fn->name.c_str(), inv);
        if (inv) layoutAudit(fn, cfgOf, currentOrder(fn), "post-invert");
        const int copied = copyOnConnect(fn, cfg, am, cfgOf);
        if (copied) {
            rebuildAfterBlockCopy(cfg, am, cfgOf);
            const int inv2 = invertBranchesForFallthrough(fn);
            CFG_DEBUG_PRINT("BlockLayout", "%s: copied %d block(s) on connect, inverted %d\n",
                fn->name.c_str(), copied, inv2);
            layoutAudit(fn, cfgOf, currentOrder(fn), "post-copy");
        }
        const int tails = copyJmpTails(fn, cfg, cfgOf);
        if (tails) {
            rebuildAfterBlockCopy(cfg, am, cfgOf);
            const int inv3 = invertBranchesForFallthrough(fn);
            CFG_DEBUG_PRINT("BlockLayout", "%s: copied %d jmp tail run(s), inverted %d\n",
                fn->name.c_str(), tails, inv3);
            layoutAudit(fn, cfgOf, currentOrder(fn), "post-tailcopy");
        }
        // Last: on the final order, after every block a copy may have added.
        const int likely = invertBranchesForLikelyJcc(fn, cfgOf);
        if (likely) CFG_DEBUG_PRINT("BlockLayout",
            "%s: put the likelier target on %d Jcc(s)\n", fn->name.c_str(), likely);
    }

    // Re-home each loop's alignment mark onto the block the BACK EDGE actually
    // targets, now that fn->blocks is the final emitted order.
    CFG_PASS_TIME("BlockLayout::Align");
    //
    // The pad is emitted BEFORE the marked block. That only works if the marked
    // block is the one a backward branch lands on: then entry jumps past the
    // NOPs and the back edge lands on the aligned address. If the mark sits on
    // any LATER block of the loop, the NOPs end up INSIDE the cycle and run on
    // every iteration -- costing what they were meant to save, and aligning a
    // block nothing branches to.
    //
    // In the emitted order the back-edge target is simply the loop's EARLIEST
    // block: a back edge is by definition the branch that jumps backwards, so
    // it must land at or before every other block of the loop.
    //
    // The "Migrate loop-header alignment from H to BT" step above covers ONE
    // way of reaching a misplaced mark; doing it here makes it independent of
    // WHICH pass did the reordering.
    {
        std::unordered_map<uint32_t, size_t> firstOfLoop;   // id -> earliest index
        for (size_t i = 0; i < fn->blocks.size(); ++i) {
            uint32_t id = fn->blocks[i]->alignLoopId;
            if (id == 0) continue;
            auto it = firstOfLoop.find(id);
            if (it == firstOfLoop.end()) firstOfLoop.emplace(id, i);
        }
        for (size_t i = 0; i < fn->blocks.size(); ++i) {
            BasicBlock* b = fn->blocks[i].get();
            if (b->alignLoopId == 0) continue;
            bool shouldMark = (firstOfLoop[b->alignLoopId] == i);
            if (b->alignLoopHeader == shouldMark) continue;
            CFG_DEBUG_PRINT("BlockLayout",
                "%s: align-mark %s on %s (loop id=%u) -- pad belongs before the "
                "back-edge target\n", fn->name.c_str(),
                shouldMark ? "MOVED to" : "cleared from",
                blockId(cfgNode(b, cfgOf)).c_str(), b->alignLoopId);
            b->alignLoopHeader = shouldMark;
        }
    }
    finalizeAlignMarks(fn, cfg, am, cfgOf);

    // Ground-truth audit of the FINAL emitted order -- after the back-edge
    // relocation and (LoopChain) inversion have mutated fn->blocks. The "final"
    // audit above is on the pre-relocation `target`, so it does NOT reflect what
    // the emitter sees; this one does. Same instrument for every strategy, so the
    // elide/takenJmp/jccToNext totals are directly A/B-comparable. Gated up-front
    // (not just inside layoutAudit) so the order vector is never built off the
    // hot compile path — loopchain is the default, so this runs on every compile.
    if (cfgDebugActive()) {
        const std::vector<BasicBlock*> o = currentOrder(fn);
        layoutAudit(fn, cfgOf, o, "emitted");
        // HOT-WEIGHTED cost of what actually gets emitted. `takenJmp` above is an
        // unweighted count, which can score rotation backwards (it cannot tell a
        // cold pad from the hot back-edge). This is the objective the spine pass
        // optimises -- frequency x probability summed over every
        // non-fall-through edge -- so two strategies' layouts are comparable on it.
        CFG_DEBUG_PRINT("BlockLayout", "[LayoutAudit] %s emitted: hotCost=%.4f\n",
            fn->name.c_str(), takenBranchCost(o, cfgOf));
    }

    return true;
}

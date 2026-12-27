#include <transphorm/cfg/analyses/liveness.h>

#include <inphorm/operand_constraints.h>
#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/bit_matrix.h>
#include <transphorm/cfg/block_queue.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>


// One vreg generated or killed in one block.
struct BlockVReg { uint32_t block, vreg; };

// Every reachable block's gen (used before any def in it) and kill (defined in it) vregs, each
// once per block, the blocks in cfg.blocks order. One list for the function rather than one
// per block or per vreg: nearly all of those would be a few entries long.
struct GenKillLists {
    std::vector<BlockVReg> gen, kill;
    GenKillLists(const CFG& cfg, size_t numVars);
};

std::vector<DependencyRunner> LivenessAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

void LivenessAnalysis::run(CFG& cfg, AnalysisManager& /*am*/) {
    // Its own row: computed as a pass's dependency, it otherwise bills that pass.
    CFG_PASS_TIME("Liveness");
    size_t numVars = computeMaxVReg(cfg);
    CFG_DEBUG_PRINT("Liveness", "%s: numVars=%zu\n", cfg.function->name.c_str(), numVars);
    if (numVars == 0) return;

    // A COMPACT UNIVERSE, not a bit per vreg. Only a vreg upward-exposed in some block can
    // be live in or out of any block (liveOut is a union of live-ins, live-in is gen plus
    // what passes through), so the sets are indexed by those alone. A bit per vreg makes
    // every run blocks x vregs before any dataflow (7,544 blocks x 21,244 vregs, of which
    // ~3,600 exposed, in one large function). The solve is still word-parallel over bits,
    // which lists cannot match where the sets are large (~1,500 live per block at the
    // SSA stage).
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("Liveness::GenKill");
    const size_t nb = cfg.numBlocks();
    const GenKillLists lists(cfg, numVars);
    auto sets = std::make_shared<LiveSetRows>();
    std::vector<int32_t>& index = sets->index;
    index.assign(numVars, -1);
    for (const BlockVReg& g : lists.gen) index[g.vreg] = 0;
    size_t width = 0;
    for (int32_t& c : index)
        if (c == 0) c = static_cast<int32_t>(width++);
    BitMatrix gen, kill;
    for (BitMatrix* m : { &gen, &kill, &sets->in, &sets->out }) m->reset(nb, width);
    for (const BlockVReg& g : lists.gen) gen.set(g.block, static_cast<size_t>(index[g.vreg]));
    for (const BlockVReg& k : lists.kill)
        if (index[k.vreg] >= 0) kill.set(k.block, static_cast<size_t>(index[k.vreg]));
    for (auto& block : cfg.blocks) {
        block->liveIn = CompactVRegSet{ sets->in.view(block->id), sets, numVars };
        block->liveOut = CompactVRegSet{ sets->out.view(block->id), sets, numVars };
    }
    phase.emplace("Liveness::Solve");

    // Worklist algorithm (backward dataflow)
    // Process in reverse post-order for faster convergence
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();

    // Start with all blocks in worklist
    BlockQueue worklist(nb);

    // Add blocks in reverse order (process exit first in backward analysis)
    for (auto it = rpo.rbegin(); it != rpo.rend(); ++it)
        if ((*it)->reachable) worklist.push(*it);

    // Iterate until fixed point
    const size_t numWords = gen.rowWords;
    while (!worklist.empty()) {
        CFGBlock* block = worklist.pop();

        // Compute new liveOut = union of liveIn of all successors
        // Always update liveOut (DCE needs this even if liveIn didn't change)
        uint64_t* liveOut = sets->out.row(block->id);
        std::fill(liveOut, liveOut + numWords, uint64_t{0});
        for (const CFGBlock* succ : block->successors) {
            const uint64_t* succIn = sets->in.row(succ->id);
            for (size_t w = 0; w < numWords; ++w) liveOut[w] |= succIn[w];
        }

        // Compute new liveIn = gen | (liveOut - kill)
        const uint64_t* genRow = gen.row(block->id);
        const uint64_t* killRow = kill.row(block->id);
        uint64_t* liveIn = sets->in.row(block->id);
        bool liveInChanged = false;
        for (size_t w = 0; w < numWords; ++w) {
            const uint64_t word = genRow[w] | (liveOut[w] & ~killRow[w]);
            liveInChanged = liveInChanged || word != liveIn[w];
            liveIn[w] = word;
        }

        // But only propagate to predecessors if liveIn changed
        if (liveInChanged) {
            // Add predecessors to worklist (backward analysis)
            for (CFGBlock* pred : block->predecessors)
                if (pred->reachable) worklist.push(pred);
        }
    }

    phase.reset();
    if (!cfgDebugTagActive("Liveness")) return;
    // Debug: print final liveness results
    // One block's entries of `list`, ascending: they are together, and the blocks below come in
    // the list's order, so `at` only moves forward.
    auto takeBlock = [](const std::vector<BlockVReg>& list, size_t& at, size_t id) {
        std::vector<uint32_t> vregs;
        for (; at < list.size() && list[at].block == id; ++at) vregs.push_back(list[at].vreg);
        std::sort(vregs.begin(), vregs.end());
        return vregs;
    };
    size_t genAt = 0, killAt = 0;
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        // One print, for the reason cfg.cpp's edge dump documents: every
        // CFG_DEBUG_PRINT prepends "[Liveness] ", so a piecewise form stamps
        // the prefix mid-line.
        std::string hdr = "Block " + blockId(block.get()) + " (succs:";
        for (auto* s : block->successors) {
            hdr += " ";
            hdr += blockId(s);
        }
        hdr += "):";
        CFG_DEBUG_PRINT("Liveness", "%s\n", hdr.c_str());
        // gen and kill by VREG, the sets' own bits being compact ids. Same format as
        // CFG_DEBUG_BITVEC, which the live sets below go through.
        const std::vector<uint32_t> genHere = takeBlock(lists.gen, genAt, block->id);
        const std::vector<uint32_t> killHere = takeBlock(lists.kill, killAt, block->id);
        for (const auto& [label, list] : { std::pair<const char*, const std::vector<uint32_t>*>{"  gen", &genHere},
                                           std::pair<const char*, const std::vector<uint32_t>*>{"  kill", &killHere} }) {
            if (list->empty()) continue;
            std::string line = std::string("[Liveness] ") + label + "={";
            for (size_t i = 0; i < list->size(); ++i) line += (i ? "," : "") + std::to_string((*list)[i]);
            line += "}\n";
            fputs(line.c_str(), stderr);
        }
        CFG_DEBUG_BITVEC("Liveness", "  liveIn", block->liveIn, numVars);
        CFG_DEBUG_BITVEC("Liveness", "  liveOut", block->liveOut, numVars);
    }
}

GenKillLists::GenKillLists(const CFG& cfg, size_t numVars) {
    // Walk each block's instructions in order.
    // For each instruction:
    //   - If it uses a register not yet killed, add to gen
    //   - If it defines a register, add to kill
    //
    // Implicit uses (LEAVE_FRAME / X86_RET reading RAX as the return-
    // value bearer; LEAVE_FRAME also reading RBP) and implicit clobbers
    // (CALL / DROP / CORO_YIELD wiping caller-saved regs; SHL/SHR/SAR/
    // ROL/ROR clobbering RCX when the count isn't already in RCX; IDIV
    // / UDIV clobbering RDX) participate in liveness too. Without them,
    // a `mov rax, return_value` in a predecessor block of LEAVE_FRAME's
    // block looks dead to a forward-walking liveness check — RAX never
    // makes it into the LEAVE_FRAME block's gen, so it never makes it
    // into the predecessor's liveOut, and a liveOut.test(rd) scan bails
    // before ever encountering LEAVE_FRAME: garbage RAX on return.
    //
    // `killedIn` / `genIn` hold, per vreg, the stamp of the last block that killed or
    // generated it, so membership is one array read and each vreg is listed once.
    std::vector<uint32_t> killedIn(numVars, 0), genIn(numVars, 0);
    gen.reserve(numVars);
    kill.reserve(numVars);
    for (const auto& bp : cfg.blocks) {
        const CFGBlock* block = bp.get();
        if (!block->reachable || !block->irBlock) continue;
        const uint32_t id = static_cast<uint32_t>(block->id);
        const uint32_t stamp = id + 1;
        forEachLivenessEvent(*block->irBlock, 0, numVars, [&](VReg reg, bool isDef) {
            const uint32_t r = static_cast<uint32_t>(reg.num());
            if (isDef) {
                if (killedIn[r] != stamp) { killedIn[r] = stamp; kill.push_back({id, r}); }
            } else if (killedIn[r] != stamp && genIn[r] != stamp) {
                genIn[r] = stamp;
                gen.push_back({id, r});
            }
        });
    }
}

// The same entries by vreg: the blocks of each, in the list's order.
struct BlocksByVReg {
    std::vector<uint32_t> begin;    // where each vreg's blocks start in `blocks`, and the end
    std::vector<uint32_t> blocks;
    BlocksByVReg(const std::vector<BlockVReg>& list, size_t numVars);
    std::span<const uint32_t> of(size_t vreg) const {
        return { blocks.data() + begin[vreg], blocks.data() + begin[vreg + 1] };
    }
};

// Counted, given their place, then written in order: `begin[v + 1]` runs from v's start to its
// end as its blocks are written.
BlocksByVReg::BlocksByVReg(const std::vector<BlockVReg>& list, size_t numVars)
    : begin(numVars + 2, 0), blocks(list.size()) {
    for (const BlockVReg& e : list) ++begin[e.vreg + 2];
    for (size_t v = 2; v < begin.size(); ++v) begin[v] += begin[v - 1];
    for (const BlockVReg& e : list) blocks[begin[e.vreg + 1]++] = e.block;
}

bool LivenessAnalysis::isLiveBefore(const CFGBlock* block, size_t idx, VReg v) {
    const size_t numVars = block->liveOut.size();
    if (v == NO_REG || v.num() >= numVars) return false;
    enum { None, Use, Def } first = None;
    forEachLivenessEvent(*block->irBlock, idx, numVars, [&](VReg reg, bool isDef) {
        if (reg == v && first == None) first = isDef ? Def : Use;
    });
    if (first != None) return first == Use;
    return block->liveOut.test(v.num());
}

void forEachLivenessEvent(const BasicBlock& bb, size_t from, size_t numVars,
                          const std::function<void(VReg, bool)>& fn) {
    for (size_t i = from; i < bb.instructions.size(); ++i) forEachLivenessEventAt(bb.instructions[i], numVars, fn);
}

void forEachLivenessEventAt(const Instruction& instr, size_t numVars,
                            const std::function<void(VReg, bool)>& fn) {
    auto emit = [&](VReg reg, bool isDef) {
        if (reg != NO_REG && reg.num() < numVars) fn(reg, isDef);
    };
    // Explicit uses -- gen if not already killed.
    VRegList uses;
    InstrAccess::getUses(instr, uses);
    for (VReg use : uses) emit(use, false);

    // Implicit uses (e.g. RAX at X86_RET / LEAVE_FRAME)
    inphorm::implicitUses(instr.core()).onlyFile(RegCls::Gpr).forEach([&](VReg r) { emit(r, false); });

    // Explicit definition -- kill.
    emit(InstrAccess::getDef(instr), true);

    // Implicit clobbers (CALL caller-saved, SHIFT clobbering
    // RCX, IDIV clobbering RDX). These are kills — the value pre-clobber
    // doesn't survive the instruction.
    inphorm::implicitDefs(instr.core()).onlyFile(RegCls::Gpr).forEach([&](VReg r) { emit(r, true); });
}

// The blocks of the CFG that lie on a cycle (a non-trivial strongly connected
// component, or a self-loop), by block id. Iterative Tarjan over successors.
static std::vector<char> blocksOnCycles(const CFG& cfg) {
    const size_t nb = cfg.numBlocks();
    std::vector<char> onCycle(nb, 0);
    std::vector<int> index(nb, -1), low(nb, 0);
    std::vector<char> onStack(nb, 0);
    std::vector<size_t> stack;
    struct Frame { size_t b; size_t next; };
    std::vector<Frame> call;
    int counter = 0;
    for (size_t root = 0; root < nb; ++root) {
        if (index[root] != -1) continue;
        call.push_back({root, 0});
        index[root] = low[root] = counter++;
        stack.push_back(root);
        onStack[root] = 1;
        while (!call.empty()) {
            Frame& f = call.back();
            const CFGBlock* b = cfg.blocks[f.b].get();
            if (f.next < b->successors.size()) {
                const size_t s = b->successors[f.next++]->id;
                if (s == f.b) onCycle[s] = 1;   // self-loop
                if (index[s] == -1) {
                    index[s] = low[s] = counter++;
                    stack.push_back(s);
                    onStack[s] = 1;
                    call.push_back({s, 0});
                } else if (onStack[s]) {
                    low[f.b] = std::min(low[f.b], index[s]);
                }
                continue;
            }
            const size_t done = f.b;
            call.pop_back();
            if (!call.empty()) low[call.back().b] = std::min(low[call.back().b], low[done]);
            if (low[done] == index[done]) {
                // The component is the stack from `done` up.
                const bool several = stack.back() != done;
                size_t w;
                do {
                    w = stack.back();
                    stack.pop_back();
                    onStack[w] = 0;
                    if (several) onCycle[w] = 1;
                } while (w != done);
            }
        }
    }
    return onCycle;
}

LiveOwnDefs computeLiveOwnDefs(CFG& cfg, AnalysisManager& am) {
    LiveOwnDefs r;
    r.numVars = computeMaxVReg(cfg);
    const size_t nb = cfg.numBlocks();
    r.byBlock.assign(nb, {});
    const size_t numVars = r.numVars;

    // Per variable, the reachable blocks where it is upward-exposed (gen) and those
    // that define it (kill).
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("LiveOwnDefs::GenKill");
    const GenKillLists lists(cfg, numVars);
    const BlocksByVReg genBlocks(lists.gen, numVars), killBlocks(lists.kill, numVars);

    // The dense solver processes the blocks on the entry's walk, plus a block flagged
    // reachable once a successor's live-in grows (it is pushed as a predecessor). Fresh
    // reachability makes the two sets equal; when they are not, every variable takes the
    // exact flood below, which models that activation.
    std::vector<char> active(nb, 0);
    for (CFGBlock* b : cfg.reversePostOrder())
        if (b->reachable) active[b->id] = 1;
    bool offWalk = false;
    for (const auto& bp : cfg.blocks)
        if (bp->reachable && !active[bp->id]) offWalk = true;

    // A virtual register with ONE defining block B is live out of B iff an upward-exposed
    // use G != B can be reached from B's exit without re-entering B -- certain when B
    // dominates G, or a predecessor of G (a phi operand counts as a use in the phi's
    // block) -- or B uses it before the def (a back-edge phi) and lies on a cycle. Only
    // a variable none of that decides is flooded; so is every multiply-defined one.
    // Physical registers are never asked: DCE does not eliminate their defs.
    phase.reset();
    phase.emplace("LiveOwnDefs::Decide");
    std::vector<char> onCycle;
    if (!offWalk) {
        am.getResult<DominanceAnalysis>(cfg);
        onCycle = blocksOnCycles(cfg);
    }
    std::vector<size_t> needFlood;
    for (size_t vi = 0; vi < numVars; ++vi) {
        if (offWalk) { if (!genBlocks.of(vi).empty()) needFlood.push_back(vi); continue; }
        const std::span<const uint32_t> kills = killBlocks.of(vi);
        if (vi < static_cast<size_t>(x64::kFirstVirtualReg) || kills.empty()) continue;
        if (kills.size() != 1) { needFlood.push_back(vi); continue; }
        const CFGBlock* B = cfg.blocks[kills[0]].get();
        bool live = false, undecided = false, genAtB = false;
        for (uint32_t gid : genBlocks.of(vi)) {
            const CFGBlock* G = cfg.blocks[gid].get();
            if (G == B) { genAtB = true; continue; }
            bool reached = DominanceAnalysis::dominates(B, G);
            for (size_t k = 0; !reached && k < G->predecessors.size(); ++k) {
                const CFGBlock* P = G->predecessors[k];
                reached = P->reachable && DominanceAnalysis::dominates(B, P);
            }
            if (reached) { live = true; break; }
            undecided = true;
        }
        if (!live && genAtB && onCycle[B->id]) live = true;
        if (live) r.byBlock[B->id].push_back(cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)}));
        else if (undecided) needFlood.push_back(vi);
    }

    // The exact per-variable flood, for what is left: backward from the upward-exposed
    // uses through reachable predecessors, stopping at kills. A block activated by it
    // (see above) contributes its own gen too, so it reruns until nothing new activates.
    phase.reset();
    phase.emplace("LiveOwnDefs::Flood");
    std::vector<uint32_t> inStamp(nb, 0), outStamp(nb, 0), killMark(nb, 0);
    uint32_t ep = 0;
    std::vector<uint32_t> work;
    std::vector<std::pair<uint32_t, VReg>> flooded;   // (def block, var) live out of it
    bool activated = true;
    while (activated) {
        activated = false;
        flooded.clear();
        for (size_t vi : needFlood) {
            const VReg v = cfg.function->regOf(VRegId{static_cast<uint32_t>(vi)});
            ++ep;
            for (uint32_t kb : killBlocks.of(vi)) killMark[kb] = ep;
            work.clear();
            for (uint32_t gb : genBlocks.of(vi))
                if (active[gb] && inStamp[gb] != ep) { inStamp[gb] = ep; work.push_back(gb); }
            while (!work.empty()) {
                const CFGBlock* s = cfg.blocks[work.back()].get();
                work.pop_back();
                for (const CFGBlock* p : s->predecessors) {
                    if (!p->reachable) continue;
                    const size_t pid = p->id;
                    if (!active[pid]) { active[pid] = 1; activated = true; }
                    outStamp[pid] = ep;
                    if (inStamp[pid] != ep && killMark[pid] != ep) { inStamp[pid] = ep; work.push_back(static_cast<uint32_t>(pid)); }
                }
            }
            if (vi < static_cast<size_t>(x64::kFirstVirtualReg)) continue;
            for (uint32_t kb : killBlocks.of(vi))
                if (outStamp[kb] == ep) flooded.push_back({kb, v});
        }
    }
    for (const auto& [kb, v] : flooded) r.byBlock[kb].push_back(v);
    return r;
}

void checkLiveOwnDefs(CFG& cfg, AnalysisManager& am, const LiveOwnDefs& s) {
    am.getResult<LivenessAnalysis>(cfg);
    const size_t numVars = computeMaxVReg(cfg);
    if (numVars != s.numVars)
        throw std::logic_error("checkLiveOwnDefs: numVars differs from the dense analysis's");
    std::vector<char> listed(numVars, 0);
    for (auto& bp : cfg.blocks) {
        const CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock) continue;
        const VRegList& row = s.byBlock[b->id];
        for (VReg v : row) listed[v.num()] = 1;
        forEachLivenessEvent(*b->irBlock, 0, numVars, [&](VReg v, bool isDef) {
            if (!isDef || x64::isPhysicalIndex(v)) return;
            const bool dense = b->liveOut.test(v.num());
            if (dense != (listed[v.num()] != 0))
                throw std::logic_error("checkLiveOwnDefs: v" + std::to_string(v.num()) + " is " +
                                       (dense ? "" : "not ") + "live out of its def block " + blockId(b) +
                                       " densely, but " + (listed[v.num()] ? "" : "not ") + "by the index in " +
                                       std::string(cfg.function->name.c_str()));
        });
        for (VReg v : row) listed[v.num()] = 0;
    }
}


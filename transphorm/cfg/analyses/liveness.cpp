#include <transphorm/cfg/analyses/liveness.h>

#include <inphorm/operand_constraints.h>
#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <queue>
#include <utility>
#include <stdexcept>
#include <string>


// A block's gen (used before any def in it) and kill (defined in it) vregs, ascending.
static void computeGenKill(CFGBlock& block, size_t numVars, std::vector<uint32_t>& gen,
                           std::vector<uint32_t>& kill, std::vector<uint32_t>& killedIn,
                           std::vector<uint32_t>& genIn, uint32_t stamp);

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
    std::vector<std::vector<uint32_t>> genOf(nb), killOf(nb);
    {
        std::vector<uint32_t> killedIn(numVars, 0), genIn(numVars, 0);   // block stamps
        uint32_t stamp = 0;
        for (auto& block : cfg.blocks)
            if (block->reachable)
                computeGenKill(*block, numVars, genOf[block->id], killOf[block->id], killedIn,
                               genIn, ++stamp);
    }
    auto index = std::make_shared<std::vector<int32_t>>(numVars, -1);
    for (const auto& g : genOf)
        for (uint32_t v : g) (*index)[v] = 0;
    size_t width = 0;
    for (int32_t& c : *index)
        if (c == 0) c = static_cast<int32_t>(width++);
    const std::shared_ptr<const std::vector<int32_t>> sharedIndex = index;
    std::vector<BitVector> gen(nb, BitVector(width)), kill(nb, BitVector(width));
    for (auto& block : cfg.blocks) {
        const size_t id = block->id;
        for (uint32_t v : genOf[id]) gen[id].set(static_cast<size_t>((*index)[v]));
        for (uint32_t v : killOf[id])
            if ((*index)[v] >= 0) kill[id].set(static_cast<size_t>((*index)[v]));
        block->liveIn.bits = BitVector(width);
        block->liveOut.bits = BitVector(width);
        block->liveIn.index = sharedIndex;
        block->liveOut.index = sharedIndex;
        block->liveIn.universe = numVars;
        block->liveOut.universe = numVars;
    }
    phase.emplace("Liveness::Solve");

    // Worklist algorithm (backward dataflow)
    // Process in reverse post-order for faster convergence
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();

    // Start with all blocks in worklist
    std::vector<bool> inWorklist(cfg.numBlocks(), false);
    std::queue<CFGBlock*> worklist;

    // Add blocks in reverse order (process exit first in backward analysis)
    for (auto it = rpo.rbegin(); it != rpo.rend(); ++it) {
        if ((*it)->reachable) {
            worklist.push(*it);
            inWorklist[(*it)->id] = true;
        }
    }

    // Iterate until fixed point
    while (!worklist.empty()) {
        CFGBlock* block = worklist.front();
        worklist.pop();
        inWorklist[block->id] = false;

        // Compute new liveOut = union of liveIn of all successors
        BitVector newLiveOut(width);
        for (CFGBlock* succ : block->successors) {
            newLiveOut |= succ->liveIn.bits;
        }

        // Compute new liveIn = gen | (liveOut - kill)
        BitVector newLiveIn = newLiveOut;
        newLiveIn -= kill[block->id];
        newLiveIn |= gen[block->id];

        // Always update liveOut (DCE needs this even if liveIn didn't change)
        // But only propagate to predecessors if liveIn changed
        bool liveInChanged = (newLiveIn != block->liveIn.bits);
        block->liveIn.bits = std::move(newLiveIn);
        block->liveOut.bits = std::move(newLiveOut);

        if (liveInChanged) {
            // Add predecessors to worklist (backward analysis)
            for (CFGBlock* pred : block->predecessors) {
                if (pred->reachable && !inWorklist[pred->id]) {
                    worklist.push(pred);
                    inWorklist[pred->id] = true;
                }
            }
        }
    }

    phase.reset();
    // Debug: print final liveness results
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
        for (const auto& [label, list] : { std::pair<const char*, const std::vector<uint32_t>*>{"  gen", &genOf[block->id]},
                                           std::pair<const char*, const std::vector<uint32_t>*>{"  kill", &killOf[block->id]} }) {
            if (!cfgDebugActive() || list->empty()) continue;
            std::string line = std::string("[Liveness] ") + label + "={";
            for (size_t i = 0; i < list->size(); ++i) line += (i ? "," : "") + std::to_string((*list)[i]);
            line += "}\n";
            fputs(line.c_str(), stderr);
        }
        CFG_DEBUG_BITVEC("Liveness", "  liveIn", block->liveIn, numVars);
        CFG_DEBUG_BITVEC("Liveness", "  liveOut", block->liveOut, numVars);
    }
}

static void computeGenKill(CFGBlock& block, size_t numVars, std::vector<uint32_t>& gen,
                           std::vector<uint32_t>& kill, std::vector<uint32_t>& killedIn,
                           std::vector<uint32_t>& genIn, uint32_t stamp) {
    // Walk instructions in order.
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
    forEachLivenessEvent(*block.irBlock, 0, numVars, [&](VReg reg, bool isDef) {
        const size_t r = reg.num();
        if (isDef) {
            if (killedIn[r] != stamp) { killedIn[r] = stamp; kill.push_back(static_cast<uint32_t>(r)); }
        } else if (killedIn[r] != stamp && genIn[r] != stamp) {
            genIn[r] = stamp;
            gen.push_back(static_cast<uint32_t>(r));
        }
    });
    std::sort(gen.begin(), gen.end());
    std::sort(kill.begin(), kill.end());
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
                std::vector<size_t> comp;
                size_t w;
                do { w = stack.back(); stack.pop_back(); onStack[w] = 0; comp.push_back(w); } while (w != done);
                if (comp.size() > 1) for (size_t c : comp) onCycle[c] = 1;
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
    // that define it (kill), from the same event walk computeGenKill reads.
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("LiveOwnDefs::GenKill");
    std::vector<std::vector<uint32_t>> genBlocks(numVars), killBlocks(numVars);
    std::vector<uint32_t> killStamp(numVars, 0), genStamp(numVars, 0);
    for (const auto& bp : cfg.blocks) {
        const CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock) continue;
        const uint32_t epoch = static_cast<uint32_t>(b->id) + 1;
        forEachLivenessEvent(*b->irBlock, 0, numVars, [&](VReg v, bool isDef) {
            if (isDef) {
                if (killStamp[v.num()] != epoch) { killStamp[v.num()] = epoch; killBlocks[v.num()].push_back(static_cast<uint32_t>(b->id)); }
            } else if (killStamp[v.num()] != epoch && genStamp[v.num()] != epoch) {
                genStamp[v.num()] = epoch;
                genBlocks[v.num()].push_back(static_cast<uint32_t>(b->id));
            }
        });
    }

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
        if (offWalk) { if (!genBlocks[vi].empty()) needFlood.push_back(vi); continue; }
        if (vi < static_cast<size_t>(x64::kFirstVirtualReg) || killBlocks[vi].empty()) continue;
        if (killBlocks[vi].size() != 1) { needFlood.push_back(vi); continue; }
        const CFGBlock* B = cfg.blocks[killBlocks[vi][0]].get();
        bool live = false, undecided = false, genAtB = false;
        for (uint32_t gid : genBlocks[vi]) {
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
            for (uint32_t kb : killBlocks[vi]) killMark[kb] = ep;
            work.clear();
            for (uint32_t gb : genBlocks[vi])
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
            for (uint32_t kb : killBlocks[vi])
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


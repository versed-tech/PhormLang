#include <transphorm/cfg/transforms/jump_thread.h>

#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>    // sub-phase timing (PHORM_COMPILE_TIMINGS)
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>             // mayClobberMemory
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>             // kScev + kJumpThread

#include <transphorm/cfg/analyses/affine_iv.h>   // evalConstJcc -- the shared condition table
#include <transphorm/cfg/analyses/const_operand.h>   // a block's own constants
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>   // who names a value, kept across the run's edits
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/scev.h>        // ScalarEvolution / ScevPred / ScevRange
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/block_copy.h>              // a merge copied for its deciding predecessor
#include <transphorm/cfg/transforms/cfg_edit.h>                // phi snapshot / prune-unreachable
#include <transphorm/cfg/transforms/cfg_simplify.h>            // decideConstantBranch
#include <transphorm/cfg/verify.h>                             // checkStrictSsa after each edit (PHORM_VERIFY)
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

bool bypassable(const Instruction& in);   // defined with the path threader below

// One decided thread: `pred` stops entering `merge` and jumps to `to`. `toPhiIn`
// holds the incoming value of each phi in `to` (by instruction index) for the NEW
// pred->to edge; empty when `to` has no phis.
struct EdgeThread {
    CFGBlock* pred;
    CFGBlock* merge;
    CFGBlock* to;
    std::vector<std::pair<size_t, VReg>> toPhiIn;
};

// The phis of `blocks` (each once), before an edit that changes their predecessors.
std::vector<PhiArgsByPred> snapshotPhisOf(const std::vector<CFGBlock*>& blocks) {
    CFG_PASS_TIME("JT::Settle.Snapshot");
    return cfgSnapshotPhisOf(blocks);
}

// After `changed` blocks' jumps were retargeted (to old successors or `newTargets`):
// update the edges, clear what became unreachable, and rebuild the phis in `caps` --
// every block whose predecessors the edit changed, snapshotted before it -- in the new
// predecessor order.
void settleEdgeEdit(CFG& cfg, const std::vector<CFGBlock*>& changed, const std::vector<CFGBlock*>& newTargets,
                    const std::vector<PhiArgsByPred>& caps) {
    const FlatSet<CFGBlock*> reach = [&]{ CFG_PASS_TIME("JT::Settle.Prune");
                                                     return cfgPruneUnreachableAfterEdit(cfg, changed, newTargets, caps); }();
    cfgTerminateCleared(cfg, reach);
}

// Apply decided threads: retarget, rebuild edges, clear what became unreachable,
// and rebuild every phi's arguments in the new predecessor order. ONE definition
// for both threaders, so the phi bookkeeping cannot differ between them. A thread
// whose pred already reaches `to` is skipped: one phi cannot take two incoming
// values from one predecessor.
size_t applyEdgeThreads(CFG& cfg, const std::vector<EdgeThread>& threads) {
    if (threads.empty()) return 0;
    // A thread moves its pred's edge from the merge to the target: only those two
    // blocks' predecessors change (before any pruning).
    std::vector<CFGBlock*> touched;
    for (const EdgeThread& t : threads) { touched.push_back(t.merge); touched.push_back(t.to); }
    std::vector<PhiArgsByPred> caps = snapshotPhisOf(touched);
    std::map<std::pair<CFGBlock*, size_t>, size_t> capAt;
    for (size_t k = 0; k < caps.size(); ++k) capAt[{caps[k].blk, caps[k].idx}] = k;

    std::set<std::pair<CFGBlock*, CFGBlock*>> added;
    std::vector<CFGBlock*> changed, newTargets;
    size_t applied = 0;
    for (const EdgeThread& t : threads) {
        if (!t.pred->irBlock) continue;
        bool reaches = added.count({t.pred, t.to}) != 0;
        for (CFGBlock* s : t.pred->successors) if (s == t.to) reaches = true;
        if (reaches) continue;
        cfgRetargetEdges(*t.pred->irBlock, t.merge->irBlock, t.to->irBlock);
        for (const auto& pi : t.toPhiIn) {
            auto it = capAt.find({t.to, pi.first});
            if (it == capAt.end())
                throw std::runtime_error("applyEdgeThreads: phi entry for a non-phi of the target");
            caps[it->second].in[t.pred] = pi.second;
        }
        added.insert({t.pred, t.to});
        changed.push_back(t.pred);
        newTargets.push_back(t.to);
        ++applied;
    }
    if (!applied) return 0;
    settleEdgeEdit(cfg, changed, newTargets, caps);
    return applied;
}

bool jtTakenPred(Op j, ScevPred& out) {
    switch (j) {
        case Op::X86_JL:  out = ScevPred::SLT; return true;
        case Op::X86_JLE: out = ScevPred::SLE; return true;
        case Op::X86_JG:  out = ScevPred::SGT; return true;
        case Op::X86_JGE: out = ScevPred::SGE; return true;
        case Op::X86_JB:  out = ScevPred::ULT; return true;
        case Op::X86_JBE: out = ScevPred::ULE; return true;
        case Op::X86_JA:  out = ScevPred::UGT; return true;
        case Op::X86_JAE: out = ScevPred::UGE; return true;
        case Op::X86_JE:  out = ScevPred::EQ;  return true;
        case Op::X86_JNE: out = ScevPred::NE;  return true;
        default:          return false;
    }
}

ScevPred jtNegatePred(ScevPred p) {
    switch (p) {
        case ScevPred::EQ:  return ScevPred::NE;
        case ScevPred::NE:  return ScevPred::EQ;
        case ScevPred::SLT: return ScevPred::SGE;
        case ScevPred::SGE: return ScevPred::SLT;
        case ScevPred::SLE: return ScevPred::SGT;
        case ScevPred::SGT: return ScevPred::SLE;
        case ScevPred::ULT: return ScevPred::UGE;
        case ScevPred::UGE: return ScevPred::ULT;
        case ScevPred::ULE: return ScevPred::UGT;
        case ScevPred::UGT: return ScevPred::ULE;
    }
    throw std::logic_error("negatePred: unknown ScevPred");
}

// Transpose a predicate for swapped operands: P(a,b) <-> swapPred(P)(b,a).
// Needed because a comparison's operand ORDER is not canonical -- the same
// fact reaches us as `cmp nlen,0` in a guard and as `EQ(0,nlen)` at the merge
// (the merge's lhs is a phi that folded to the constant on this edge). Without
// the transpose the two never match and a provable guard is silently dropped.
ScevPred jtSwapPred(ScevPred p) {
    switch (p) {
        case ScevPred::SLT: return ScevPred::SGT;
        case ScevPred::SGT: return ScevPred::SLT;
        case ScevPred::SLE: return ScevPred::SGE;
        case ScevPred::SGE: return ScevPred::SLE;
        case ScevPred::ULT: return ScevPred::UGT;
        case ScevPred::UGT: return ScevPred::ULT;
        case ScevPred::ULE: return ScevPred::UGE;
        case ScevPred::UGE: return ScevPred::ULE;
        case ScevPred::EQ:  return ScevPred::EQ;   // symmetric
        case ScevPred::NE:  return ScevPred::NE;
    }
    throw std::logic_error("swapPred: unknown ScevPred");
}

bool jtBlockHasPhi(CFGBlock* b) {
    if (!b->irBlock) return true;   // conservative: treat unknown as "has phi"
    for (auto& in : b->irBlock->instructions)
        if (in.op == OpRegistry::PHI) return true;
    return false;
}

// Does predicate `from(x,C)` logically imply `to(x,C)`? Within one signedness
// only: x <s C says nothing about x <u C.
bool jtPredImplies(ScevPred from, ScevPred to) {
    if (from == to) return true;
    switch (from) {
        case ScevPred::EQ:  return to == ScevPred::SLE || to == ScevPred::SGE ||
                                   to == ScevPred::ULE || to == ScevPred::UGE;
        case ScevPred::SLT: return to == ScevPred::SLE || to == ScevPred::NE;
        case ScevPred::SGT: return to == ScevPred::SGE || to == ScevPred::NE;
        case ScevPred::ULT: return to == ScevPred::ULE || to == ScevPred::NE;
        case ScevPred::UGT: return to == ScevPred::UGE || to == ScevPred::NE;
        case ScevPred::SLE: case ScevPred::SGE: case ScevPred::ULE: case ScevPred::UGE:
        case ScevPred::NE:
            return false;   // imply only themselves here
    }
    throw std::logic_error("predImplies: unknown ScevPred");
}

// Does the edge G -> T dominate P: is every path to P through THAT edge? T dominating P is
// not enough when T has other ways in -- a loop's exit test `jae -> while.end` would
// attribute `i >= n` to a block reached through while.end from a second exit, where
// i < n, and thread the outer loop out early. LLVM's
// DominatorTree::dominates(BasicBlockEdge, BB): T dominates P, and every other predecessor
// of T is dominated by T (a back edge, which cannot be reached without the edge first).
// An edge whose other branch also lands on T is indistinguishable from that one.
bool jtEdgeDominates(CFGBlock* G, CFGBlock* T, CFGBlock* other, CFGBlock* P) {
    if (!T || T == other || !DominanceAnalysis::dominates(T, P)) return false;
    for (CFGBlock* q : T->predecessors)
        if (q != G && !DominanceAnalysis::dominates(T, q)) return false;
    return true;
}

// The state one threadCorrelatedMerges scan shares across its merges: the function's
// scalar evolution, the lazily built mention index and guard index, and the threads decided.
struct CorrelatedMergeScan {
    // Every guard `CMP a,b ; Jcc ; JMP` by the SCEVs it compares (unordered).
    struct GuardOf { CFGBlock* G = nullptr; const Scev* a = nullptr; const Scev* b = nullptr; };

    CFG& cfg;
    AnalysisManager& am;
    std::shared_ptr<ScalarEvolution> sev{};   // requested at the first merge a thread could skip
    std::optional<MentionIndex> mentions{};
    std::map<std::pair<const Scev*, const Scev*>, std::vector<GuardOf>> guardsByPair{};
    bool guardsIndexed = false;
    size_t walkSteps = 0;
    std::vector<EdgeThread> threads{};
    bool JTDBG = false;

    // Would bypassing merge `B` toward `to` leave a value B defines read past `to`?
    bool bypassLosesDef(CFGBlock* B, CFGBlock* to, const VRegSet& defsInB);
    // The guard block G ends in; no G in it when there is none.
    GuardOf guardEnding(CFGBlock* G);
    // Build guardsByPair from every block ending in a guard.
    void indexGuards();
    // The target successor of Bmerge that guard `g`, which compares sci and scC, proves for the
    // P->Bmerge edge, or nullptr.
    CFGBlock* resolveByGuard(const GuardOf& g, CFGBlock* P, CFGBlock* Bmerge, const Scev* sci,
                             const Scev* scC, ScevPred takenP, CFGBlock* Ttaken, CFGBlock* Tfall);
    // The target successor of Bmerge proven for the P->Bmerge edge by a dominating guard, or nullptr.
    CFGBlock* resolveViaDominators(CFGBlock* P, CFGBlock* Bmerge, const Scev* sci, const Scev* scC,
                                   ScevPred takenP, CFGBlock* Ttaken, CFGBlock* Tfall);
    // Decide a thread for each predecessor edge of `B`, when B is a threadable merge.
    void scanMerge(CFGBlock* B);
};

// Soundness for threading `pred -> to`: the new edge bypasses the merge `B`,
// so any value B *defines* (not just the tested phi) that is live into the
// region reachable from `to` would be undefined on that edge. Walk the region
// from `to`, using B as a barrier (a value B defines and B alone can reach it
// through the barrier); if any B-def is read there, the bypass breaks SSA.
// (A fused loop-exit merge that also holds a straight-line def used downstream
// -- gzip_decompress's v210 -- is exactly this case; strfind's while.exit
// defines only the dead post-loop phi + cmp flags, so it stays threadable.)
// Usually nothing outside B names a B-def at all (strfind's), and then the walk, the
// region after `to` and so up to the rest of the function per thread, cannot find a read:
// the function's mention index, built at the first question, says so first. The scan
// edits nothing until it applies its threads.
bool CorrelatedMergeScan::bypassLosesDef(CFGBlock* B, CFGBlock* to, const VRegSet& defsInB) {
    if (defsInB.empty()) return false;
    if (!mentions) mentions.emplace(cfg);
    bool namedOutside = false;
    for (VReg d : defsInB) {
        for (CFGBlock* b : mentions->blocksOf(d))
            if (b != B) { namedOutside = true; break; }
        if (namedOutside) break;
    }
    auto regionReads = [&]() -> bool {
        FlatSet<CFGBlock*> seen{B};   // barrier: never traverse into B
        std::vector<CFGBlock*> stk{to};
        seen.insert(to);
        while (!stk.empty()) {
            CFGBlock* c = stk.back(); stk.pop_back();
            if (c->irBlock)
                for (auto& in : c->irBlock->instructions) {
                    if (defsInB.count(in.rs1) || defsInB.count(in.rs2) ||
                        defsInB.count(in.rs3)) return true;
                    for (VReg a : in.callArgs) if (defsInB.count(a)) return true;
                }
            for (CFGBlock* s : c->successors)
                if (seen.insert(s).second) stk.push_back(s);
        }
        return false;
    };
    if (namedOutside) return regionReads();
    static const bool verify = kVerify.asBool();
    if (verify && regionReads())
        throw std::logic_error("JumpThread: " + blockId(B) + "'s defs are read past " + blockId(to) +
                               " though the mention index names them nowhere else");
    return false;
}

CorrelatedMergeScan::GuardOf CorrelatedMergeScan::guardEnding(CFGBlock* G) {
    const GuardOf none;
    if (!G->reachable || !G->irBlock) return none;
    auto& gins = G->irBlock->instructions;
    if (gins.size() < 3) return none;
    Instruction& gjmp = gins[gins.size() - 1];
    Instruction& gjcc = gins[gins.size() - 2];
    Instruction& gcmp = gins[gins.size() - 3];
    if (gjmp.op != Op::X86_JMP) return none;
    ScevPred gTaken;
    if (!jtTakenPred(gjcc.op, gTaken)) return none;
    // A guard against ZERO is emitted as `test r,r`, not `cmp r,0` -- that
    // is the canonical x86 lowering of `if (x == 0)`, so restricting this
    // scan to CMP_* discards the single most common guard shape there is.
    // (null_check.h treats CMP_RR / TEST_RR / TEST_RI as one family for the
    // same reason.) Only the self-compare form `test r,r` is a compare
    // against 0; `test r,imm` is a bit-test and says nothing about equality.
    const Scev* ga = nullptr;
    const Scev* gb = nullptr;
    if (gcmp.op == Op::CMP_RR) {
        ga = sev->getSCEV(gcmp.rs1);
        gb = sev->getSCEV(gcmp.rs2);
    } else if (gcmp.op == Op::CMP_RI) {
        ga = sev->getSCEV(gcmp.rs1);
        gb = sev->constantExpr(gcmp.imm);
    } else if (gcmp.op == Op::TEST_RR && gcmp.rs1 == gcmp.rs2) {
        ga = sev->getSCEV(gcmp.rs1);
        gb = sev->constantExpr(0);
    }
    if (!ga || !gb) return none;
    return GuardOf{G, ga, gb};
}

// Every guard `CMP a,b ; Jcc ; JMP` by the SCEVs it compares (unordered). A question asks
// for the nearest of P's dominators comparing a given pair, and only that pair's guards can
// be it: they are tried nearest first (a deeper dominator has a later preorder number),
// which is the order the idom-chain walk meets them in. The scan edits nothing until it
// applies its threads.
void CorrelatedMergeScan::indexGuards() {
    guardsIndexed = true;
    for (auto& bp : cfg.blocks) {
        const GuardOf g = guardEnding(bp.get());
        if (g.G) guardsByPair[{std::min(g.a, g.b), std::max(g.a, g.b)}].push_back(g);
    }
}

// SCEV can't bound a multi-exit loop's IV by its symbolic limit (strfind: the
// `&&` early-break -> exact trip count Unknown -> range [0,INT_MAX]), so the
// per-edge fact `j<nlen` (mismatch) / `j>=nlen` (normal exit) is CONTROL FLOW,
// not a value range. Recover it: walk P's dominators for a guard `CMP g,C ; Jcc`
// on the SAME value+constant as B's test (SCEV identity), see which side of that
// guard dominates P, and combine its predicate with B's. Returns the proven
// target successor of B for the P->B edge, or nullptr.
//
// Two ways to the nearest such guard, as KnownPathScan has: the walk up P's idom chain, until
// this scan has spent as many steps as the function has blocks, then the index. The walk alone
// is blocks x dominator depth on a long straight-line function; the index asks for the scalar
// evolution of every guard's operands, most of them no dominator of any merge asked about.
CFGBlock* CorrelatedMergeScan::resolveViaDominators(CFGBlock* P, CFGBlock* Bmerge,
                                                    const Scev* sci, const Scev* scC,
                                                    ScevPred takenP, CFGBlock* Ttaken, CFGBlock* Tfall) {
    if (!sci || !scC || !P->reachable) return nullptr;   // dominance numbers only exist for reached blocks
    if (P->idom && !guardsIndexed && walkSteps < cfg.blocks.size()) {
        for (CFGBlock* G = P; G; G = G->idom) {
            ++walkSteps;
            const GuardOf g = guardEnding(G);
            if (!g.G || std::minmax(g.a, g.b) != std::minmax(sci, scC)) continue;
            if (CFGBlock* to = resolveByGuard(g, P, Bmerge, sci, scC, takenP, Ttaken, Tfall)) return to;
        }
        return nullptr;
    }
    if (!guardsIndexed) indexGuards();
    auto found = guardsByPair.find({std::min(sci, scC), std::max(sci, scC)});
    if (found == guardsByPair.end()) return nullptr;
    std::vector<GuardOf> onChain;
    for (const GuardOf& g : found->second)
        if (DominanceAnalysis::dominates(g.G, P)) onChain.push_back(g);
    std::sort(onChain.begin(), onChain.end(),
              [](const GuardOf& x, const GuardOf& y) { return x.G->domPre > y.G->domPre; });
    for (const GuardOf& g : onChain)
        if (CFGBlock* to = resolveByGuard(g, P, Bmerge, sci, scC, takenP, Ttaken, Tfall)) return to;
    return nullptr;
}

CFGBlock* CorrelatedMergeScan::resolveByGuard(const GuardOf& g, CFGBlock* P, CFGBlock* Bmerge,
                                              const Scev* sci, const Scev* scC, ScevPred takenP,
                                              CFGBlock* Ttaken, CFGBlock* Tfall) {
    CFGBlock* G = g.G;
    auto& gins = G->irBlock->instructions;
    Instruction& gjmp = gins[gins.size() - 1];
    Instruction& gjcc = gins[gins.size() - 2];
    Instruction& gcmp = gins[gins.size() - 3];
    ScevPred gTaken;
    if (!jtTakenPred(gjcc.op, gTaken))
        throw std::logic_error("jump_thread: a guard ends in a jump that compares nothing");
    const Scev* ga = g.a;
    const Scev* gb = g.b;
    // Match either operand order (interned SCEV -> pointer identity == same
    // value), transposing the predicate for the swapped form.
    ScevPred gTakenO;
    if (ga == sci && gb == scC)      gTakenO = gTaken;
    else if (ga == scC && gb == sci) gTakenO = jtSwapPred(gTaken);
    else return nullptr;
    gTaken = gTakenO;
    CFGBlock* gTakenTgt = G->successorFor(gjcc.targetBlock());
    CFGBlock* gFallTgt  = G->successorFor(gjmp.targetBlock());
    ScevPred edgePred;
    if (G == P) {
        // P's OWN terminator. The fact that holds on the edge we are
        // threading is decided by WHICH SUCCESSOR OF P THE MERGE IS, not by
        // dominance -- a block's terminator says where control is going, not
        // how it arrived. Using dominance here is actively WRONG inside a
        // loop: P is the latch, the guard's fall-through target is the loop
        // HEADER, and the header dominates the latch for purely structural
        // reasons, so the walk adopts the negated predicate (the condition
        // that held on the PREVIOUS iteration). On strfind that would invert
        // the completion edge `j+1 >= nlen` into `j+1 < nlen`, refute the
        // merge's `== nlen` test, and thread the MATCH edge to the
        // continue-path, deleting `return i` as unreachable.
        if (gTakenTgt == Bmerge)     edgePred = gTaken;
        else if (gFallTgt == Bmerge) edgePred = jtNegatePred(gTaken);
        else return nullptr;
    }
    else if (jtEdgeDominates(G, gTakenTgt, gFallTgt, P)) edgePred = gTaken;
    else if (jtEdgeDominates(G, gFallTgt, gTakenTgt, P)) edgePred = jtNegatePred(gTaken);
    else return nullptr;   // neither EDGE dominates P -> can't attribute a fact to this edge
    const bool toTaken = jtPredImplies(edgePred, takenP);
    if (!toTaken && !jtPredImplies(edgePred, jtNegatePred(takenP))) return nullptr;
    if (cfgDebugActive())
        CFG_DEBUG_PRINT("JumpThread", "      domcond guard %s: %s ; %s (edge pred %d, merge pred %d) taken-target preds=%zu fall-target preds=%zu\n",
                        blockId(G).c_str(), renderInstr(gcmp).c_str(),
                        renderInstr(gjcc).c_str(), static_cast<int>(edgePred),
                        static_cast<int>(takenP),
                        gTakenTgt ? gTakenTgt->predecessors.size() : 0,
                        gFallTgt ? gFallTgt->predecessors.size() : 0);
    return toTaken ? Ttaken : Tfall;
}

void CorrelatedMergeScan::scanMerge(CFGBlock* B) {
    if (!B->reachable || !B->irBlock) return;
    auto& ins = B->irBlock->instructions;
    if (ins.size() < 3 || B->predecessors.size() < 2) return;
    Instruction& jmp = ins[ins.size() - 1];
    Instruction& jcc = ins[ins.size() - 2];
    Instruction& cmp = ins[ins.size() - 3];
    if (jmp.op != Op::X86_JMP) return;
    ScevPred takenP;
    if (!jtTakenPred(jcc.op, takenP)) return;
    if (cmp.op != Op::CMP_RR && cmp.op != Op::CMP_RI) return;
    const VReg v = cmp.rs1;
    // v must be a PHI defined in B.
    int phiIdx = -1;
    for (size_t i = 0; i < ins.size(); ++i)
        if (ins[i].op == OpRegistry::PHI && ins[i].rd == v) { phiIdx = (int)i; break; }
    if (JTDBG) CFG_DEBUG_PRINT("JumpThread",
        "  cand %s preds=%zu cmp.rs1=v%d phiIdx=%d jcc=%s\n",
        blockId(B).c_str(), B->predecessors.size(), static_cast<int>(v.num()), phiIdx,
        renderInstr(jcc).c_str());
    if (phiIdx < 0) return;
    // NEVER AROUND A LOOP HEADER, as the path threader below stops at one and LLVM's
    // JumpThreading refuses one (findLoopHeaders: threading must not turn a proper
    // loop into an irreducible one). An entry edge threaded past its header becomes
    // a second way into the loop (wide-scan's candidate walk, whose header tests a
    // window index that is a constant on the entry edge, would come out
    // irreducible), and the spiller -- meeting a join whose other predecessors it
    // has not visited -- can take one predecessor's operands for all.
    if (B->loop && B->loop->header == B) {
        if (JTDBG) CFG_DEBUG_PRINT("JumpThread", "    SKIP %s: loop header\n", blockId(B).c_str());
        return;
    }
    // A thread SKIPS B, so B may hold nothing a thread must not skip -- the path
    // threader's test. Only SSA was checked before, and an inlined body's preamble
    // (a slot zero-init, a global increment) ahead of its test was bypassed.
    const Instruction* effect = nullptr;
    for (size_t i = 0; i + 3 < ins.size(); ++i)
        if (!bypassable(ins[i])) { effect = &ins[i]; break; }
    if (effect) {
        if (JTDBG) CFG_DEBUG_PRINT("JumpThread", "    SKIP %s: holds %s\n",
                                   blockId(B).c_str(), renderInstr(*effect).c_str());
        return;
    }
    // All values B defines (tested phi, other phis, straight-line results).
    // bypassLosesDef checks these per-thread against the actual thread target.
    VRegSet defsInB;
    for (auto& in : ins)
        if (in.rd != NO_REG) defsInB.insert(in.rd);

    CFGBlock* Ttaken = B->successorFor(jcc.targetBlock());
    CFGBlock* Tfall  = B->successorFor(jmp.targetBlock());
    if (!Ttaken || !Tfall) return;
    if (!sev) sev = am.getResult<ScalarEvolutionAnalysis>(cfg);

    for (size_t p = 0; p < B->predecessors.size(); ++p) {
        VReg vi = (p < ins[phiIdx].callArgs.size()) ? ins[phiIdx].callArgs[p] : NO_REG;
        if (vi == NO_REG) continue;
        const Scev* a = sev->getSCEV(vi);
        const Scev* b = (cmp.op == Op::CMP_RI) ? sev->constantExpr(cmp.imm)
                                               : sev->getSCEV(cmp.rs2);
        if (!a || !b) continue;
        CFGBlock* to = nullptr;
        const char* via = "none";
        bool known1 = sev->isKnownPredicate(takenP, a, b);
        bool known0 = !known1 && sev->isKnownPredicate(jtNegatePred(takenP), a, b);
        if (known1)      { to = Ttaken; via = "scev"; }
        else if (known0) { to = Tfall;  via = "scev"; }
        else {
            CFG_PASS_TIME("JT::Correlated.Domcond");
            to = resolveViaDominators(B->predecessors[p], B, a, b, takenP, Ttaken, Tfall);
            if (to) via = "domcond";
        }
        if (JTDBG) {
            ScevRange ra = sev->getRange(a);
            CFG_DEBUG_PRINT("JumpThread",
                "    edge pred=%s vi=v%d SCEV(vi)=%s SCEV(C)=%s range(vi)=%s[%lld,%lld] to=%s via=%s hasPhi(to)=%d\n",
                blockId(B->predecessors[p]).c_str(), static_cast<int>(vi.num()), sev->str(a).c_str(), sev->str(b).c_str(),
                ra.full ? "FULL" : "", (long long)ra.lo, (long long)ra.hi,
                to ? blockId(to).c_str() : "-", via, to ? (int)jtBlockHasPhi(to) : -1);
        }
        if (!to || to == B || jtBlockHasPhi(to)) continue;
        const bool losesDef = [&]{ CFG_PASS_TIME("JT::Correlated.Bypass");
                                   return bypassLosesDef(B, to, defsInB); }();
        if (losesDef) {
            if (JTDBG) CFG_DEBUG_PRINT("JumpThread",
                "    SKIP pred=%s -> %s: bypass would lose a def of merge %s\n",
                blockId(B->predecessors[p]).c_str(), blockId(to).c_str(),
                blockId(B).c_str());
            continue;
        }
        threads.push_back({B->predecessors[p], B, to, {}});
    }
}

size_t threadCorrelatedMerges(CFG& cfg, AnalysisManager& am) {
    static const bool scevOn = kScev.asBool();
    static const bool jumpThreadOn = kJumpThread.asBool();
    if (!scevOn || !jumpThreadOn) return 0;
    Function* fn = cfg.function;
    if (!fn) return 0;
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);   // populates idom/dominators for the walk below
    CorrelatedMergeScan run{cfg, am};

    run.JTDBG = cfgDebugActive();
    if (run.JTDBG) CFG_DEBUG_PRINT("JumpThread", "%s: scanning %zu blocks\n",
                                   fn->name.c_str(), cfg.blocks.size());
    for (auto& blk : cfg.blocks) run.scanMerge(blk.get());
    return applyEdgeThreads(cfg, run.threads);
}

// What one path knows about a value.
struct Known {
    enum Kind { None, Const, NonZero } kind = None;
    int64_t k = 0;
};

// A value along a threaded path: `sub` is the SSA value standing for it on the
// path's entry edge (NO_REG when none does), `fact` what is known of it. A value from
// outside the path has `ask` set instead: its fact is looked up when something compares it
// (KnownPathEdge::factOf), since most of the values a path carries are never compared.
struct PathVal {
    VReg sub = NO_REG;
    Known fact;
    VReg ask = NO_REG;
};

// Does a `size`-byte compare read `v` unchanged? Only then may a 64-bit constant
// stand in for the narrow operand the flags were set from.
bool fitsCompareWidth(int64_t v, uint8_t size) {
    if (size == 0 || size >= 8) return true;
    const int64_t lim = int64_t(1) << (8 * size - 1);
    return v >= 0 && v < lim;
}

// The outcome of condition `cc` (a Jcc or a SETcc) on flags from comparing `a`
// with `b` at `size` bytes; false when it cannot be decided.
bool decideCond(Op cc, const Known& a, const Known& b, uint8_t size, bool& taken) {
    if (a.kind == Known::Const && b.kind == Known::Const)
        return evalConstCmpJcc(cc, a.k, b.k, size, taken);
    // Non-zero against zero decides equality only, and only at full width: a
    // narrower compare reads low bits a non-null pointer may have clear.
    const bool nzVsZero =
        (a.kind == Known::NonZero && b.kind == Known::Const && b.k == 0) ||
        (b.kind == Known::NonZero && a.kind == Known::Const && a.k == 0);
    if (!nzVsZero || (size != 0 && size != 8)) return false;
    switch (cc) {
        case Op::X86_JE:  case Op::SETE_R:  taken = false; return true;
        case Op::X86_JNE: case Op::SETNE_R: taken = true;  return true;
        default: return false;
    }
}

bool isSetccOp(Op op) {
    return jccForSetccOp(op) != OpRegistry::NOP;
}

// Rescan cost counters for one threadKnownPaths call (instrumentation, CFG_DEBUG summary).
struct ScanStats {
    size_t scans = 0;
    size_t sweeps = 0;
    size_t walks = 0;
    size_t outsideVals = 0;    // values from outside the path that a walk met
    size_t factLookups = 0;    // the ones whose fact had to be worked out
    size_t guardSteps = 0;     // dominators visited by walkFact
    size_t compareAsks = 0;    // sameCompareFact's questions, and the dominators they visited
    size_t compareSteps = 0;
    size_t bypassCalls = 0;
    size_t dfsVisits = 0;
    uint64_t factNs = 0;
    uint64_t bypassNs = 0;
};
thread_local ScanStats g_scanStats;

// The clock behind the two times above, read only when something collects them: they are taken
// per question, and a question can cost less than the reading.
uint64_t scanClock() { return cfg_pass_timer::g_accum ? cfg_pass_timer::now_ns() : 0; }

// An edit for when no thread exists: the bypass keeps SSA only when nothing past
// the target reads a value the path defined, and a merge that defines one blocks
// every thread through it. LLVM's threadEdge / threadThroughTwoBasicBlocks COPY the
// blocks instead of routing around them, and so does this, one block per scan:
//  * Copy `block` for its predecessor `pred`. The copy has one predecessor, so the
//    next scan can fold its branch or walk on through it.
//  * Fold: `block` has the single predecessor `pred`, whose values decide its own
//    branch; that branch becomes a jump to `to`. Nothing is bypassed, so no def is
//    lost -- the copied block's defs stay where they are.
struct BlockEdit {
    enum Kind { None, Copy, Fold } kind = None;
    CFGBlock* pred = nullptr;
    CFGBlock* block = nullptr;
    CFGBlock* to = nullptr;
};

// Where `bb`'s jumps begin, or its size when a fold may not replace them: no jump,
// or anything but jumps after the first -- drop elaboration places a drop between
// a Jcc and its JMP to run on one edge only.
size_t foldableJumpsBegin(const BasicBlock& bb) {
    const auto& ins = bb.instructions;
    size_t first = ins.size();
    for (size_t i = 0; i < ins.size(); ++i)
        if (isJumpOp(ins[i].op)) { first = i; break; }
    for (size_t i = first; i < ins.size(); ++i)
        if (!isJumpOp(ins[i].op)) return ins.size();
    return first;
}

// Replace `B`'s jumps with one jump to `to`.
void foldDecidedBranch(CFG& cfg, CFGBlock* B, CFGBlock* to) {
    auto& ins = B->irBlock->instructions;
    const size_t first = foldableJumpsBegin(*B->irBlock);
    if (first == ins.size())
        throw std::runtime_error("foldDecidedBranch: " + blockId(B) + " has no foldable jumps");
    // B keeps only the edge to `to`: its other successors lose it as a predecessor.
    std::vector<PhiArgsByPred> caps = snapshotPhisOf(B->successors);
    ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(first), ins.end());
    ins.push_back(Instr::jmp(to->irBlock));
    settleEdgeEdit(cfg, {B}, {to}, caps);
}

// May `M` be copied for its predecessor `P` as a merge? It is one (two or more
// predecessors) and not a loop header, the copy stays in P's loop (P->M leaving a
// loop would turn M's LCSSA phis into copies outside it), and the block copier
// takes it (blockCopyDecline). Returns nullptr when it may, else why not.
const char* mergeCopyDecline(CFGBlock* P, CFGBlock* M, int maxInstrs) {
    if (M->predecessors.size() < 2) return "one predecessor";
    if (M->loop && M->loop->header == M) return "loop header";
    if (P->loop != M->loop) return "the edge leaves a loop";
    return blockCopyDecline(P, M, maxInstrs);
}

// May a copy of `B` keep an edge to B's loop header? Not: that copy is a second latch, and a
// loop keeps one (LLVM's jump threading refuses a loop header as the threaded successor for the
// same reason). The loop idioms, the unroller and the vectorizer read a counted loop through its
// one latch: a copied latch turned simd_scan's 16-byte mask loop into a loop with two back edges
// and the mask-build idiom declined it ("no counted affine IV"). `to` is the copy's decided
// target, or nullptr when the copy keeps B's own branch. Returns nullptr when it may.
static const char* latchCopyDecline(CFGBlock* B, CFGBlock* to) {
    if (!B->loop) return nullptr;
    CFGBlock* header = B->loop->header;
    if (to) return to == header ? "a copy would branch to its loop's header: a second latch" : nullptr;
    for (CFGBlock* s : B->successors)
        if (s == header) return "a loop latch: the copy would keep its back edge, a second latch";
    return nullptr;
}

// May a thread route an edge PAST this instruction? Only effects on registers and
// flags may be skipped; a store, a call, an #asm block or an aggregate memory op
// is refused. Compares and SETcc are named first because the table's
// `has_side_effects` counts a flag write, and a compare's memory form reads as a
// store to `isMemStore`.
bool bypassable(const Instruction& in) {
    if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP) return true;
    if (isJumpOp(in.op)) return true;
    if (InstrAccess::isCompareOnly(in.op) || InstrAccess::isFpCompareOnly(in.op) || isSetccOp(in.op)) return true;
    if (mayClobberMemory(in.op)) return false;
    return !InstrAccess::hasSideEffects(in.op);
}

// A DEREFERENCE PROVES NON-NULL: an access with that base, no index, and a
// displacement inside the first page faults on a null base, so wherever it has
// run the base is non-null (gcc's infer_nonnull_range_by_dereference). The page
// bound is the soundness condition -- [null + large] or [null + index*s] could
// land on mapped memory and complete. So is an unsegmented address: `gs:[null + 8]`
// reads the thread block and completes. An LEA is not an access.
bool provesNonNull(const Instruction& in, VReg& base) {
    const int64_t kGuardBytes = 4096;
    if (!accessesMemory(in.op)) return false;
    const MemOperand addr = memOperand(in);
    const RegAddr* r = std::get_if<RegAddr>(&addr);
    if (!r || r->base == NO_REG || !x64::isVirtualReg(r->base)) return false;
    if (r->index != NO_REG || r->seg != 0) return false;
    if (r->disp < 0 || r->disp >= kGuardBytes) return false;
    base = r->base;
    return true;
}

// Through full-width register copies to the value's origin, so a copy and its
// source share one set of facts.
VReg copyRootVia(VReg v, const std::function<const Instruction*(VReg)>& defOf) {
    for (int i = 0; i < 16; ++i) {
        const Instruction* d = defOf(v);
        if (!d || !isRegToRegMove(d->op)) return v;
        if (d->size != 0 && d->size != 8) return v;
        const VReg s = d->rs1;
        if (s == NO_REG || !x64::isVirtualReg(s)) return v;
        v = s;
    }
    return v;
}

// Each value `in` (in block `b`) uses, with where it is used: the using block, or for
// a phi operand the predecessor its edge leaves -- the point the def has to dominate.
void forEachUsePoint(CFGBlock* b, const Instruction& in, const std::function<void(VReg, CFGBlock*)>& fn) {
    if (in.op == OpRegistry::PHI) {
        for (size_t i = 0; i < in.callArgs.size() && i < b->predecessors.size(); ++i)
            if (in.callArgs[i] != NO_REG) fn(in.callArgs[i], b->predecessors[i]);
        return;
    }
    VRegList uses;
    InstrAccess::getUses(in, uses);
    for (VReg u : uses) if (u != NO_REG) fn(u, b);
}

// The function facts a scan reads, built whole: every value's def, the blocks
// dereferencing each copy root, and every value's use points: the PHORM_VERIFY
// oracle for ScanFacts.
// Indexed by vreg, grown on demand; NO_REG, a dereference's root when it has none,
// has its own list.
struct EagerScanFacts {
    std::vector<const Instruction*> defOf;
    std::vector<CFGBlock*> defBlock;
    std::vector<std::vector<CFGBlock*>> derefBlocks;
    std::vector<CFGBlock*> derefNoReg;
    std::vector<std::vector<CFGBlock*>> usePoints;
    explicit EagerScanFacts(CFG& cfg);
    const Instruction* defIn(VReg v) const { return v.num() < defOf.size() ? defOf[v.num()] : nullptr; }
    CFGBlock* defBlk(VReg v) const { return v.num() < defBlock.size() ? defBlock[v.num()] : nullptr; }
    const std::vector<CFGBlock*>& derefsOf(VReg v) const;
    const std::vector<CFGBlock*>& usesOf(VReg v) const;
};

static const std::vector<CFGBlock*> kNoBlocks;

const std::vector<CFGBlock*>& EagerScanFacts::derefsOf(VReg v) const {
    if (v == NO_REG) return derefNoReg;
    return v.num() < derefBlocks.size() ? derefBlocks[v.num()] : kNoBlocks;
}

const std::vector<CFGBlock*>& EagerScanFacts::usesOf(VReg v) const {
    return v.num() < usePoints.size() ? usePoints[v.num()] : kNoBlocks;
}

EagerScanFacts::EagerScanFacts(CFG& cfg) {
    CFG_PASS_TIME("Verify::JTEagerScan");
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG || !x64::isVirtualReg(d)) continue;
            if (d.num() >= defOf.size()) { defOf.resize(d.num() + 1, nullptr); defBlock.resize(d.num() + 1, nullptr); }
            defOf[d.num()] = &in;
            defBlock[d.num()] = b;
        }
    }
    auto def = [&](VReg v) -> const Instruction* { return defIn(v); };
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            VReg base = NO_REG;
            if (!provesNonNull(in, base)) continue;
            const VReg root = copyRootVia(base, def);
            if (root == NO_REG) { derefNoReg.push_back(b); continue; }
            if (root.num() >= derefBlocks.size()) derefBlocks.resize(root.num() + 1);
            derefBlocks[root.num()].push_back(b);
        }
    }
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            forEachUsePoint(b, in, [&](VReg u, CFGBlock* at) {
                if (u.num() >= usePoints.size()) usePoints.resize(u.num() + 1);
                usePoints[u.num()].push_back(at);
            });
    }
}

// The same facts, each computed on first use from the blocks `mentions` names and
// kept for the rest of the scan. A scan never edits, so an answer cannot go stale
// within one; across edits the index is kept a superset by the editors. Every answer
// is in the eager build's order (blocks by id, then instructions), and under
// PHORM_VERIFY each is compared with the eager build's.
struct ScanFacts {
    struct Def { const Instruction* in = nullptr; CFGBlock* block = nullptr; };
    const MentionIndex& mentions;
    const EagerScanFacts* oracle;
    VRegMap<Def> defs;
    VRegMap<std::vector<CFGBlock*>> derefs;
    VRegMap<std::vector<CFGBlock*>> uses;

    ScanFacts(const MentionIndex& m, const EagerScanFacts* o) : mentions(m), oracle(o) {}
    Def def(VReg v);
    VReg copyRoot(VReg v);
    const std::vector<CFGBlock*>& derefBlocks(VReg root);
    const std::vector<CFGBlock*>& usePoints(VReg d);
};

ScanFacts::Def ScanFacts::def(VReg v) {
    auto it = defs.find(v);
    if (it != defs.end()) return it->second;
    Def found;
    if (v != NO_REG && x64::isVirtualReg(v)) {
        const MentionIndex::Def d = mentions.lastDef(v);
        found = {d.in, d.block};
    }
    if (oracle) {
        if (oracle->defIn(v) != found.in || oracle->defBlk(v) != found.block)
            throw std::logic_error("JumpThread: the indexed def of v" + std::to_string(v.num()) +
                                   " disagrees with a whole-function scan");
    }
    return defs.emplace(v, found).first->second;
}

VReg ScanFacts::copyRoot(VReg v) {
    return copyRootVia(v, [&](VReg x) { return def(x).in; });
}

const std::vector<CFGBlock*>& ScanFacts::derefBlocks(VReg root) {
    auto it = derefs.find(root);
    if (it != derefs.end()) return it->second;
    std::vector<CFGBlock*> out;
    if (root != NO_REG) {
        // Every value whose copy root is `root` descends from it through register
        // copies, so they are found forward from it: a superset, then filtered by the
        // exact test.
        VRegList family{root};
        VRegSet seen{root};
        for (size_t i = 0; i < family.size(); ++i)
            for (CFGBlock* b : mentions.blocksOf(family[i])) {
                if (!b->reachable || !b->irBlock) continue;
                for (const Instruction& in : b->irBlock->instructions)
                    if (isRegToRegMove(in.op) && in.rs1 == family[i] && x64::isVirtualReg(in.rd) &&
                        seen.insert(in.rd).second)
                        family.push_back(in.rd);
            }
        VRegSet rooted;
        for (VReg x : family) if (copyRoot(x) == root) rooted.insert(x);
        // (block id, instruction index) of each dereference, sorted into walk order.
        std::vector<std::pair<std::pair<size_t, size_t>, CFGBlock*>> hits;
        FlatSet<CFGBlock*> scanned;
        for (VReg x : rooted)
            for (CFGBlock* b : mentions.blocksOf(x)) {
                if (!b->reachable || !b->irBlock || !scanned.insert(b).second) continue;
                const auto& ins = b->irBlock->instructions;
                for (size_t k = 0; k < ins.size(); ++k) {
                    VReg base = NO_REG;
                    if (provesNonNull(ins[k], base) && rooted.count(base)) hits.push_back({{b->id, k}, b});
                }
            }
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& h : hits) out.push_back(h.second);
    }
    if (oracle) {
        if (oracle->derefsOf(root) != out)
            throw std::logic_error("JumpThread: the indexed dereferences of v" + std::to_string(root.num()) +
                                   " disagree with a whole-function scan");
    }
    return derefs.emplace(root, std::move(out)).first->second;
}

const std::vector<CFGBlock*>& ScanFacts::usePoints(VReg d) {
    auto it = uses.find(d);
    if (it != uses.end()) return it->second;
    std::vector<CFGBlock*> out;
    if (d != NO_REG)
        for (CFGBlock* b : mentions.blocksOf(d)) {
            if (!b->reachable || !b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions)
                forEachUsePoint(b, in, [&](VReg u, CFGBlock* at) { if (u == d) out.push_back(at); });
        }
    if (oracle) {
        if (oracle->usesOf(d) != out)
            throw std::logic_error("JumpThread: the indexed uses of v" + std::to_string(d.num()) +
                                   " disagree with a whole-function scan");
    }
    return uses.emplace(d, std::move(out)).first->second;
}

// Find ONE thread on the current CFG, or return false. The search starts at the
// predecessor `cfg.blocks[cursor]` and leaves `cursor` at the one whose edge it found.
//
// From an edge P->B, evaluate forward through B and its successors, carrying per
// value an SSA substitute valid at P and a fact, and stop at the first block T
// that cannot be decided or bypassed. At least one conditional must have been
// decided on the way.
//
// SOUNDNESS OF THE BYPASS: `bypassKeepsDefs` checks that no use of a value the
// path defines is reachable from T around its def, so every existing use stays
// dominated. Only T's phis need values for the new edge, and those are the path's
// translations (a phi resolves to its incoming on the entry edge). Where that check
// fails, the block is copied instead (below).
//
// Failing a thread, and only with jump-thread-dup-max set, it may name a BlockEdit:
// fold B's branch when B has P as its only predecessor and P's values decide it,
// or copy B for P when B has others and either decides its branch without a sound
// bypass, or stops the walk at its own undecided branch while one of its arms,
// walked with P's values, decides a later one. Returns true when anything is found.
// A guard block's P-independent half: what it compares (by copy root) against which
// constant, and its two sides. Null root when the block is no such guard.
struct GuardShape { CFGBlock* G; VReg root; int64_t k; CFGBlock* taken; CFGBlock* fall; bool je; };

// findKnownPathThread's per-scan state: the facts index, and the guard index it builds on
// demand.
struct KnownPathScan {
    CFG& cfg;
    const bool dbg;
    const int dupMax;
    const int splitMax;   // the copy bound for a merge every predecessor decides; 0: this slot splits none
    ScanFacts& facts;
    // TWO WAYS TO FIND the nearest of P's dominators guarding v, and a sweep pays for the
    // cheaper. Walking P's idom chain costs its depth per question: blocks x depth for one
    // sweep on a chain of branches. An index of the guards by compared value costs the
    // function's blocks, once per sweep -- and a sweep runs once per edit round, so on a
    // function with many rounds and few questions each, the index would be the cost. So the
    // walk runs until this sweep has spent as many steps as building the index would
    // cost, and the index from then on. In the index, v's nearest guard is the first of
    // its guards that dominates P by descending preorder number, the order the walk meets
    // them in. The scan edits nothing, so one index serves the sweep.
    VRegMap<std::vector<GuardShape>> guardsOf{};
    bool guardsIndexed{};
    size_t walkSteps{};
    // Per block id, what blockerOf found: 1 past the index of the instruction, 0 for none.
    std::vector<std::optional<size_t>> blockers{};

    // The first instruction of `b` a path must not skip, or nullptr.
    const Instruction* blockerOf(const CFGBlock* b);
    VReg copyRoot(VReg v) { return facts.copyRoot(v); }
    bool constOf(VReg v, int64_t& k);
    bool nonZeroAt(VReg v, CFGBlock* P);
    GuardShape shapeOf(CFGBlock* G);
    bool factFrom(const GuardShape& g, CFGBlock* P, CFGBlock* B, Known& out);
    bool walkFact(VReg root, CFGBlock* P, CFGBlock* B, Known& out);
    bool guardFactAt(VReg v, CFGBlock* P, CFGBlock* B, Known& out);
    bool sameCompareFact(const Instruction& cmp, CFGBlock* P, CFGBlock* B, Op& jcc, bool& taken);
    bool bypassKeepsDefsForward(const std::vector<CFGBlock*>& chain, CFGBlock* target,
                                std::string& why);
    bool bypassKeepsDefs(const std::vector<CFGBlock*>& chain, CFGBlock* target, std::string& why);
};

const Instruction* KnownPathScan::blockerOf(const CFGBlock* b) {
    if (blockers.empty()) blockers.resize(cfg.blocks.size());
    const auto& ins = b->irBlock->instructions;
    std::optional<size_t>& found = blockers[b->id];
    if (!found) {
        const auto at = std::find_if_not(ins.begin(), ins.end(), bypassable);
        found = at == ins.end() ? 0 : static_cast<size_t>(at - ins.begin()) + 1;
    }
    return *found ? &ins[*found - 1] : nullptr;
}

bool KnownPathScan::constOf(VReg v, int64_t& k) {
    const Instruction* d = facts.def(copyRoot(v)).in;
    if (!d || d->op != Op::MOV_RI) return false;
    k = d->imm;
    return true;
}

// Non-null ON THE EDGE LEAVING P: dereferenced in P or in a block dominating it.
// With the def dominating the dereference (SSA), every path from the def to P
// passes the dereference, so P sees a dereferenced instance of the value.
bool KnownPathScan::nonZeroAt(VReg v, CFGBlock* P) {
    for (CFGBlock* D : facts.derefBlocks(copyRoot(v)))
        if (D == P || DominanceAnalysis::dominates(D, P)) return true;
    return false;
}

GuardShape KnownPathScan::shapeOf(CFGBlock* G) {
    GuardShape s{G, NO_REG, 0, nullptr, nullptr, false};
    if (!G->irBlock) return s;
    const auto& gins = G->irBlock->instructions;
    if (gins.size() < 3) return s;
    const Instruction& gjmp = gins[gins.size() - 1];
    const Instruction& gjcc = gins[gins.size() - 2];
    const Instruction& gcmp = gins[gins.size() - 3];
    if (gjmp.op != Op::X86_JMP) return s;
    if (gjcc.op != Op::X86_JE && gjcc.op != Op::X86_JNE) return s;
    if (gcmp.size != 0 && gcmp.size != 8) return s;
    int64_t k = 0;
    VReg x = NO_REG;
    if (gcmp.op == Op::CMP_RI) { x = gcmp.rs1; k = gcmp.imm; }
    else if (gcmp.op == Op::TEST_RR && gcmp.rs1 == gcmp.rs2) { x = gcmp.rs1; k = 0; }
    else if (gcmp.op == Op::CMP_RR) {
        if (constOf(gcmp.rs2, k)) x = gcmp.rs1;
        else if (constOf(gcmp.rs1, k)) x = gcmp.rs2;
    }
    if (x == NO_REG) return s;
    CFGBlock* taken = G->successorFor(gjcc.targetBlock());
    CFGBlock* fall = G->successorFor(gjmp.targetBlock());
    if (!taken || !fall || taken == fall) return s;
    return GuardShape{G, copyRoot(x), k, taken, fall, gjcc.op == Op::X86_JE};
}

// The fact guard `g` gives on the edge P->B, or false.
bool KnownPathScan::factFrom(const GuardShape& g, CFGBlock* P, CFGBlock* B, Known& out) {
    CFGBlock* side = nullptr;
    if (g.G == P) side = (B == g.taken || B == g.fall) ? B : nullptr;
    else if (g.taken->predecessors.size() == 1 && DominanceAnalysis::dominates(g.taken, P)) side = g.taken;
    else if (g.fall->predecessors.size() == 1 && DominanceAnalysis::dominates(g.fall, P)) side = g.fall;
    if (!side) return false;
    const bool equal = (side == g.taken) == g.je;
    if (equal) { out.kind = Known::Const; out.k = g.k; return true; }
    if (g.k == 0) { out.kind = Known::NonZero; return true; }
    return false;
}

bool KnownPathScan::walkFact(VReg root, CFGBlock* P, CFGBlock* B, Known& out) {
    for (CFGBlock* G = P; G; G = G->idom) {
        ++walkSteps;
        ++g_scanStats.guardSteps;
        const GuardShape g = shapeOf(G);
        if (g.root == root && g.root != NO_REG && factFrom(g, P, B, out)) return true;
    }
    return false;
}

// A GUARD PINS ITS VALUE ON ITS EDGES: `cmp v, C ; je/jne` makes v == C on the
// equal side and, for C == 0, v non-zero on the other (GVN's propagateEquality).
// The fact reaches the edge P->B when that edge IS the guard's side, or when the
// side's successor has the guard as its only predecessor and dominates P: v's def
// dominates the guard, so no path re-runs it between that edge and P. Full-width
// compares only, as for `decideCond`.
bool KnownPathScan::guardFactAt(VReg v, CFGBlock* P, CFGBlock* B, Known& out) {
    static const bool guardFacts = kJumpThreadGuardFacts.asBool();
    if (!guardFacts) return false;
    const VReg root = copyRoot(v);
    // The walk wherever the interval test would not give P's dominators: P unreachable,
    // or reachable without an idom, whose sentinel interval every block's contains.
    if (!P->reachable || !P->idom || (!guardsIndexed && walkSteps < cfg.blocks.size()))
        return walkFact(root, P, B, out);
    if (!guardsIndexed) {
        guardsIndexed = true;
        for (auto& bp : cfg.blocks) {
            if (!bp->reachable) continue;
            const GuardShape g = shapeOf(bp.get());
            if (g.root != NO_REG) guardsOf[g.root].push_back(g);
        }
        for (auto& [r, gs] : guardsOf)
            std::sort(gs.begin(), gs.end(),
                      [](const GuardShape& a, const GuardShape& b) { return a.G->domPre > b.G->domPre; });
    }
    auto it = guardsOf.find(root);
    if (it == guardsOf.end()) return false;
    for (const GuardShape& g : it->second)
        if (DominanceAnalysis::dominates(g.G, P) && factFrom(g, P, B, out)) return true;
    return false;
}

// A COMPARE REPEATED BELOW ITS OWN BRANCH: `cmp` names the same registers as the compare a
// guard G (P, or a dominator of P reached through one of its sides) ended in, so on the edge
// P->B it sets the flags G's branch read, and that branch's condition is known: `jcc` was
// `taken` or not. SSA makes the same register the same value at both. What a float compare
// needs, whose operands no constant fact decides: asin's `big` is tested once to pick the
// argument and again to pick the result, and the second test is this one.
bool KnownPathScan::sameCompareFact(const Instruction& cmp, CFGBlock* P, CFGBlock* B, Op& jcc, bool& taken) {
    static const bool on = kJumpThreadSameCompare.asBool();
    if (!on || accessesMemory(cmp.op)) return false;
    ++g_scanStats.compareAsks;
    for (CFGBlock* G = P; G; G = G->idom) {
        ++walkSteps;
        ++g_scanStats.compareSteps;
        if (!G->irBlock) continue;
        const auto& gins = G->irBlock->instructions;
        if (gins.size() < 3) continue;
        const Instruction& gjmp = gins[gins.size() - 1];
        const Instruction& gjcc = gins[gins.size() - 2];
        const Instruction& gcmp = gins[gins.size() - 3];
        if (gjmp.op != Op::X86_JMP || !isCondJumpOp(gjcc.op)) continue;
        if (gcmp.op != cmp.op || gcmp.rs1 != cmp.rs1 || gcmp.rs2 != cmp.rs2 || gcmp.imm != cmp.imm ||
            gcmp.size != cmp.size)
            continue;
        CFGBlock* tk = G->successorFor(gjcc.targetBlock());
        CFGBlock* fall = G->successorFor(gjmp.targetBlock());
        if (!tk || !fall || tk == fall) return false;
        CFGBlock* side = nullptr;
        if (G == P) side = (B == tk || B == fall) ? B : nullptr;
        else if (tk->predecessors.size() == 1 && DominanceAnalysis::dominates(tk, P)) side = tk;
        else if (fall->predecessors.size() == 1 && DominanceAnalysis::dominates(fall, P)) side = fall;
        if (!side) return false;
        jcc = gjcc.op;
        taken = side == tk;
        return true;
    }
    return false;
}

// THE EXACT BYPASS CONDITION. The new edge P->T can strand a use of a value the
// path defines in block X only by opening a route to that use which avoids X,
// and any such route ends with P->T followed by an existing path from T. So the
// bypass keeps SSA iff no use of a path value is reachable from T without
// passing its defining block. T's inputs for the new edge are translated, so
// they are not uses of path values.
//
// Asked as: is a use point Y reachable BACKWARD to T without passing X? A use is
// dominated by its def (a phi's use point is its incoming predecessor, which the def
// dominates), so every block on a T->Y path that avoids X is dominated by X: a block
// X does not dominate reaches Y only through X. The backward search therefore stays
// in the region between X and its uses, where the forward walk from T covered every
// block below it -- function size per query, quadratic over a scan.
bool KnownPathScan::bypassKeepsDefsForward(const std::vector<CFGBlock*>& chain, CFGBlock* target,
                                           std::string& why) {
    for (CFGBlock* X : chain) {
        FlatSet<CFGBlock*> reach;
        bool walked = false;
        for (const Instruction& in : X->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            const std::vector<CFGBlock*>& usedAt = facts.usePoints(d);
            if (usedAt.empty()) continue;
            if (!walked) {
                walked = true;
                if (target != X) {
                    std::vector<CFGBlock*> stk{target};
                    reach.insert(target);
                    while (!stk.empty()) {
                        CFGBlock* c = stk.back();
                        stk.pop_back();
                        ++g_scanStats.dfsVisits;
                        for (CFGBlock* s : c->successors)
                            if (s != X && reach.insert(s).second) stk.push_back(s);
                    }
                }
            }
            for (CFGBlock* Y : usedAt)
                if (reach.count(Y)) {
                    why = "v" + std::to_string(d.num()) + " defined in " + blockId(X) +
                          " is used at " + blockId(Y) + ", reachable from the target around it";
                    return false;
                }
        }
    }
    return true;
}

bool KnownPathScan::bypassKeepsDefs(const std::vector<CFGBlock*>& chain, CFGBlock* target,
                                    std::string& why) {
    ++g_scanStats.bypassCalls;
    bool keeps = true;
    for (CFGBlock* X : chain) {
        if (target == X) continue;   // nothing reaches T's uses around X: T is X
        // Is Y reachable from the target without passing X? Asked once per Y.
        FlatMap<CFGBlock*, bool> reachesTarget;
        auto aroundX = [&](CFGBlock* Y) -> bool {
            auto memo = reachesTarget.find(Y);
            if (memo != reachesTarget.end()) return memo->second;
            bool hit = Y == target;
            std::vector<CFGBlock*> stk{Y};
            FlatSet<CFGBlock*> seen{Y};
            while (!hit && !stk.empty()) {
                CFGBlock* c = stk.back();
                stk.pop_back();
                ++g_scanStats.dfsVisits;
                for (CFGBlock* p : c->predecessors) {
                    if (p == X || !p->reachable || !DominanceAnalysis::dominates(X, p)) continue;
                    if (p == target) { hit = true; break; }
                    if (seen.insert(p).second) stk.push_back(p);
                }
            }
            reachesTarget.emplace(Y, hit);
            return hit;
        };
        for (const Instruction& in : X->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            for (CFGBlock* Y : facts.usePoints(d)) {
                if (Y == X || !Y->reachable) continue;
                if (!DominanceAnalysis::dominates(X, Y))
                    throw std::logic_error("JumpThread bypass: v" + std::to_string(d.num()) +
                                           " defined in " + blockId(X) + " is used at " +
                                           blockId(Y) + ", which its def does not dominate");
                if (aroundX(Y)) {
                    why = "v" + std::to_string(d.num()) + " defined in " + blockId(X) +
                          " is used at " + blockId(Y) + ", reachable from the target around it";
                    keeps = false;
                    break;
                }
            }
            if (!keeps) break;
        }
        if (!keeps) break;
    }
    static const bool verifyBypass = kVerify.asBool();
    if (verifyBypass) {
        CFG_PASS_TIME("Verify::JTBypassForward");
        std::string forwardWhy;
        if (bypassKeepsDefsForward(chain, target, forwardWhy) != keeps)
            throw std::logic_error("JumpThread bypass: the backward check says " +
                                   std::string(keeps ? "keeps" : "loses (" + why + ")") +
                                   ", the forward walk says the opposite" +
                                   (forwardWhy.empty() ? "" : " (" + forwardWhy + ")"));
    }
    return keeps;
}

// The forward walk from one edge P->B: the values the path defines and where it stops.
// One of these serves a whole scan, an edge at a time (`start`), so its tables keep their memory.
struct KnownPathEdge {
    KnownPathScan& s;
    CFGBlock* P{};
    CFGBlock* B{};
    static constexpr size_t kMaxPathBlocks = 12;
    VRegMap<PathVal> env{};           // values the path defines
    VRegMap<PathVal> local{};         // the ones the block being walked defines
    std::vector<CFGBlock*> path{};
    std::vector<char> decidedIn{};                     // per path block: decided a branch
    CFGBlock* from{};
    CFGBlock* cur{};
    CFGBlock* T{};
    int decided{};
    bool stalledAtB{};                         // B's own branch was undecided
    CFGBlock* forced{};
    VRegMap<Known> edgeFacts{};                // facts of outside values on P->B, for every walk of the edge

    void start(CFGBlock* pred, CFGBlock* block);
    PathVal valOf(VReg v);
    Known factOf(const PathVal& pv);
    void ended(const char* why, const Instruction* at);
    void walk(CFGBlock* arm);
    bool tryThread(size_t n, CFGBlock* tgt, EdgeThread& out);
    bool decide(EdgeThread& out, BlockEdit& edit);
    bool everyPredDecides();
};

void KnownPathEdge::start(CFGBlock* pred, CFGBlock* block) {
    P = pred;
    B = block;
    edgeFacts.clear();
}

// Whether each of B's predecessors' values decide B's own branch (each walk's first block).
bool KnownPathEdge::everyPredDecides() {
    KnownPathEdge q{s};
    for (CFGBlock* Q : B->predecessors) {
        if (Q == P) { if (decidedIn.empty() || !decidedIn[0]) return false; continue; }
        if (!Q->reachable || !Q->irBlock) return false;
        q.start(Q, B);
        q.walk(nullptr);
        if (q.decidedIn.empty() || !q.decidedIn[0]) return false;
    }
    return true;
}

PathVal KnownPathEdge::valOf(VReg v) {
    auto it = env.find(v);
    if (it != env.end()) return it->second;
    ++g_scanStats.outsideVals;
    PathVal pv;
    pv.sub = v;
    pv.ask = v;
    return pv;
}

// What is known of `pv`: for a value from outside the path, on the edge P->B.
Known KnownPathEdge::factOf(const PathVal& pv) {
    if (pv.ask == NO_REG) return pv.fact;
    auto memo = edgeFacts.find(pv.ask);
    if (memo != edgeFacts.end()) return memo->second;
    ++g_scanStats.factLookups;
    const uint64_t t0 = scanClock();
    Known fact;
    int64_t k = 0;
    if (s.constOf(pv.ask, k)) { fact.kind = Known::Const; fact.k = k; }
    else if (!s.guardFactAt(pv.ask, P, B, fact) && s.nonZeroAt(pv.ask, P)) fact.kind = Known::NonZero;
    g_scanStats.factNs += scanClock() - t0;
    edgeFacts.emplace(pv.ask, fact);
    return fact;
}

// Every way the walk ends is traced, so an edge that yields nothing
// says why instead of looking like one the pass never saw. `at`: the instruction it
// ended on, or nullptr.
void KnownPathEdge::ended(const char* why, const Instruction* at) {
    if (s.dbg) CFG_DEBUG_PRINT("JumpThread", "  paths: %s -> %s%s%s: walk ends at %s after %zu block(s), %d decided: %s%s\n",
                               blockId(P).c_str(), blockId(B).c_str(),
                               forced ? " forced to " : "", forced ? blockId(forced).c_str() : "",
                               blockId(cur).c_str(), path.size(), decided, why, at ? renderInstr(*at).c_str() : "");
}

// `forced`, when set, is the arm of B to follow past B's undecided branch:
// the walk a copy of B made for P alone would take.
void KnownPathEdge::walk(CFGBlock* arm) {
    ++g_scanStats.walks;
    env.clear(); path.clear(); decidedIn.clear();
    from = P; cur = B; T = nullptr; decided = 0; stalledAtB = false; forced = arm;
    while (true) {
        if (std::find(path.begin(), path.end(), cur) != path.end()) {
            ended("cycle back onto the path", nullptr);
            break;
        }
        if (path.size() >= kMaxPathBlocks) { ended("path length limit", nullptr); T = cur; break; }
        const auto& ins = cur->irBlock->instructions;
        if (cur->loop && cur->loop->header == cur) { ended("loop header", nullptr); T = cur; break; }
        const Instruction* blocker = s.blockerOf(cur);
        if (blocker) { ended("not bypassable: ", blocker); T = cur; break; }
        size_t fromIdx = cur->predecessors.size();
        for (size_t i = 0; i < cur->predecessors.size(); ++i)
            if (cur->predecessors[i] == from) { fromIdx = i; break; }
        if (fromIdx == cur->predecessors.size()) { ended("entry edge missing from preds", nullptr); break; }

        // Evaluate into `local` and commit only if the block is crossed, so a
        // block that becomes T leaves no trace in `env`.
        local.clear();
        for (const Instruction& in : ins) {
            if (in.op != OpRegistry::PHI) continue;
            const VReg inc = (fromIdx < in.callArgs.size()) ? in.callArgs[fromIdx] : NO_REG;
            local[in.rd] = (inc != NO_REG) ? valOf(inc) : PathVal{};
            if (s.dbg) {
                const Known fact = factOf(local[in.rd]);
                const VReg root = (inc != NO_REG) ? s.copyRoot(inc) : NO_REG;
                std::string ds;
                for (CFGBlock* D : s.facts.derefBlocks(root)) { ds += blockId(D); ds += " "; }
                CFG_DEBUG_PRINT("JumpThread",
                    "  paths: %s -> %s: at %s phi v%d <- v%d (%s, root v%d, derefs [ %s], %s)\n",
                    blockId(P).c_str(), blockId(B).c_str(), blockId(cur).c_str(),
                    static_cast<int>(in.rd.num()), static_cast<int>(inc.num()),
                    fact.kind == Known::Const ? "const"
                        : fact.kind == Known::NonZero ? "nonzero" : "unknown",
                    static_cast<int>(root.num()), ds.c_str(), env.count(inc) ? "path value" : "outside value");
            }
        }
        auto get = [&](VReg v) -> PathVal {
            auto it = local.find(v);
            return (it != local.end()) ? it->second : valOf(v);
        };
        Known fa, fb;
        uint8_t fsize = 0;
        bool flags = false, stop = false, decidedHere = false;
        // The flags as a guard above P left them (sameCompareFact): its condition and outcome.
        Op sameJcc = OpRegistry::NOP;
        bool sameTaken = false;
        auto bySame = [&](Op cc, bool& tk) -> bool {
            if (sameJcc == OpRegistry::NOP) return false;
            if (cc == sameJcc) { tk = sameTaken; return true; }
            if (cc == invertJccOp(sameJcc)) { tk = !sameTaken; return true; }
            return false;
        };
        CFGBlock* next = nullptr;
        for (const Instruction& in : ins) {
            if (in.op == OpRegistry::PHI || in.op == OpRegistry::NOP) continue;
            if (in.op == Op::X86_JMP) { next = cur->successorFor(in.targetBlock()); break; }
            if (InstrAccess::isCompareOnly(in.op) || InstrAccess::isFpCompareOnly(in.op)) {
                // Only operands from above P: a path value is not the guard's.
                sameJcc = OpRegistry::NOP;
                const bool fromAbove = !local.count(in.rs1) && !env.count(in.rs1) &&
                                       (in.rs2 == NO_REG || (!local.count(in.rs2) && !env.count(in.rs2)));
                if (fromAbove && s.sameCompareFact(in, P, B, sameJcc, sameTaken) && s.dbg)
                    CFG_DEBUG_PRINT("JumpThread", "  paths: %s -> %s: at %s %s repeats a guard's compare (%s %s)\n",
                                    blockId(P).c_str(), blockId(B).c_str(), blockId(cur).c_str(),
                                    renderInstr(in).c_str(), opToString(sameJcc), sameTaken ? "taken" : "not taken");
            }
            if (isCondJumpOp(in.op)) {
                bool tk = false;
                if ((!flags || !decideCond(in.op, fa, fb, fsize, tk)) && !bySame(in.op, tk)) {
                    if (forced && cur == B) { next = forced; break; }
                    if (s.dbg) {
                        auto fs = [](const Known& k) -> std::string {
                            if (k.kind == Known::Const) return "const " + std::to_string(k.k);
                            return k.kind == Known::NonZero ? "nonzero" : "unknown";
                        };
                        CFG_DEBUG_PRINT("JumpThread",
                            "  paths: %s -> %s: undecided at %s %s (flags %s: %s vs %s, size %u)\n",
                            blockId(P).c_str(), blockId(B).c_str(), blockId(cur).c_str(),
                            opToString(in.op), flags ? "set" : "unknown",
                            fs(fa).c_str(), fs(fb).c_str(), static_cast<unsigned>(fsize));
                    }
                    stop = true;
                    break;
                }
                decidedHere = true;
                if (tk) { next = cur->successorFor(in.targetBlock()); break; }
                continue;                              // not taken: on to the JMP
            }
            if (in.op == Op::MOV_RI) {
                PathVal pv;
                pv.fact.kind = Known::Const;
                pv.fact.k = in.imm;
                local[in.rd] = pv;
                continue;
            }
            if (isRegToRegMove(in.op)) {
                PathVal pv = get(in.rs1);
                if (in.size != 0 && in.size != 8) {    // a narrowing copy
                    const Known wide = factOf(pv);
                    pv = PathVal{};
                    if (wide.kind == Known::Const && fitsCompareWidth(wide.k, in.size)) pv.fact = wide;
                }
                local[in.rd] = pv;
                continue;
            }
            if (in.op == Op::CMP_RR) {
                fa = factOf(get(in.rs1)); fb = factOf(get(in.rs2));
                fsize = in.size; flags = true;
                continue;
            }
            if (in.op == Op::CMP_RI) {
                fa = factOf(get(in.rs1));
                fb = Known{};
                fb.kind = Known::Const; fb.k = in.imm;
                fsize = in.size; flags = true;
                continue;
            }
            if (in.op == Op::TEST_RR && in.rs1 == in.rs2) {
                fa = factOf(get(in.rs1));
                fb = Known{};
                fb.kind = Known::Const; fb.k = 0;
                fsize = in.size; flags = true;
                continue;
            }
            if (isSetccOp(in.op)) {
                PathVal pv;
                bool tk = false;
                if ((flags && decideCond(in.op, fa, fb, fsize, tk)) || bySame(jccForSetccOp(in.op), tk)) {
                    pv.fact.kind = Known::Const;
                    pv.fact.k = tk ? 1 : 0;
                }
                local[in.rd] = pv;
                continue;
            }
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) local[d] = PathVal{};
            flags = false;                             // anything else may set flags
            if (!InstrAccess::isFpCompareOnly(in.op)) sameJcc = OpRegistry::NOP;
        }
        if (stop || !next) {
            stalledAtB = stop && path.empty();
            ended(stop ? "undecided branch" : "no successor", nullptr);
            T = cur;
            break;
        }
        for (auto& kv : local) env[kv.first] = kv.second;
        path.push_back(cur);
        decidedIn.push_back(decidedHere ? 1 : 0);
        if (decidedHere) ++decided;
        from = cur;
        cur = next;
    }
}

// Thread P over the first `n` path blocks to `tgt`. The env is the whole walk's,
// which is exact for any prefix: SSA gives each vreg one def, so a value a prefix
// target's phi reads is one the prefix itself (or something above P) defined.
bool KnownPathEdge::tryThread(size_t n, CFGBlock* tgt, EdgeThread& out) {
    const std::vector<CFGBlock*> chain(path.begin(), path.begin() + static_cast<std::ptrdiff_t>(n));
    int dec = 0;
    for (size_t k = 0; k < n; ++k) dec += decidedIn[k];
    auto decline = [&](const char* why) {
        if (s.dbg) CFG_DEBUG_PRINT("JumpThread", "  paths: %s -> %s .. %s (%d decided, %zu blocks): %s\n",
                                   blockId(P).c_str(), blockId(B).c_str(),
                                   blockId(tgt).c_str(), dec, n, why);
        return false;
    };
    if (dec == 0) return false;
    for (CFGBlock* X : chain) if (X == tgt) return decline("target is on the path");
    if (tgt->loop && tgt->loop->header != tgt && !tgt->loop->contains(P))
        return decline("would enter a loop below its header");
    for (CFGBlock* sc : P->successors)
        if (sc == tgt) return decline("pred already reaches the target");
    std::string lost;
    const uint64_t t0 = scanClock();
    const bool keeps = s.bypassKeepsDefs(chain, tgt, lost);
    g_scanStats.bypassNs += scanClock() - t0;
    if (!keeps) return decline(lost.c_str());

    CFGBlock* L = chain.back();
    size_t lIdx = tgt->predecessors.size();
    for (size_t i = 0; i < tgt->predecessors.size(); ++i)
        if (tgt->predecessors[i] == L) { lIdx = i; break; }
    if (lIdx == tgt->predecessors.size()) return false;
    EdgeThread et{P, B, tgt, {}};
    const auto& tins = tgt->irBlock->instructions;
    for (size_t i = 0; i < tins.size(); ++i) {
        if (tins[i].op != OpRegistry::PHI) continue;
        const VReg inc = (lIdx < tins[i].callArgs.size()) ? tins[i].callArgs[lIdx] : NO_REG;
        VReg sub = NO_REG;
        auto it = env.find(inc);
        if (it != env.end()) {
            sub = it->second.sub;
        } else if (inc != NO_REG) {
            sub = inc;
            CFGBlock* db = s.facts.def(inc).block;
            if (db && db != P && !DominanceAnalysis::dominates(db, P))
                sub = NO_REG;                      // not available on P's edge
        }
        if (sub == NO_REG) return decline("no value for a phi of the target on the new edge");
        et.toPhiIn.push_back({i, sub});
    }
    if (s.dbg) {
        std::string cs;
        for (CFGBlock* X : chain) { cs += blockId(X); cs += " "; }
        CFG_DEBUG_PRINT("JumpThread",
            "  paths: thread %s -> [ %s] -> %s (%d branch(es) decided, %zu phi(s))\n",
            blockId(P).c_str(), cs.c_str(), blockId(tgt).c_str(), dec,
            et.toPhiIn.size());
    }
    out = et;
    return true;
}

// Walk P->B and name what it finds: a thread into `out`, or a BlockEdit; false for neither.
bool KnownPathEdge::decide(EdgeThread& out, BlockEdit& edit) {
    const bool dbg = s.dbg;
    const int dupMax = s.dupMax;
    walk(nullptr);

    // Nothing to thread, and B's own branch is what stopped the walk: if an arm
    // of B leads to a decided branch under P's values, copy B for P.
    const char* stallDecline = (T && (decided == 0 || path.empty()) && stalledAtB && dupMax > 0)
        ? mergeCopyDecline(P, B, dupMax) : "";
    // The copy keeps B's branch: B's back edge, if it has one.
    if (!stallDecline) stallDecline = latchCopyDecline(B, nullptr);
    if (dbg && stallDecline && *stallDecline) {
        CFG_DEBUG_PRINT("JumpThread", "  paths: no copy of %s for %s: %s\n",
                        blockId(B).c_str(), blockId(P).c_str(), stallDecline);
        if (stallDecline == kCopyOverSizeBound) traceCopyCost(B, "JumpThread");
    }
    if (!stallDecline) {
        const std::vector<CFGBlock*> arms = B->successors;
        for (CFGBlock* arm : arms) {
            walk(arm);
            if (!T || decided == 0) continue;
            // Priced with the arm's blocks through its first decided branch, as
            // LLVM prices PredBB + BB: the thread from the copy may need those
            // copied too, and a copy nothing follows is pure cost.
            int cost = copyCost(*B->irBlock);
            for (size_t k = 1; k < path.size(); ++k) {
                cost += copyCost(*path[k]->irBlock);
                if (decidedIn[k]) break;
            }
            if (cost > dupMax) {
                if (dbg) {
                    CFG_DEBUG_PRINT("JumpThread", "  paths: no copy of %s for %s: with arm %s it costs %d (bound %d)\n",
                                    blockId(B).c_str(), blockId(P).c_str(), blockId(arm).c_str(), cost, dupMax);
                    traceCopyCost(B, "JumpThread");
                    for (size_t k = 1; k < path.size(); ++k) {
                        traceCopyCost(path[k], "JumpThread");
                        if (decidedIn[k]) break;
                    }
                }
                continue;
            }
            if (dbg) CFG_DEBUG_PRINT("JumpThread", "  paths: copy %s for %s: arm %s decides %d branch(es)\n",
                                     blockId(B).c_str(), blockId(P).c_str(), blockId(arm).c_str(), decided);
            edit.kind = BlockEdit::Copy;
            edit.pred = P;
            edit.block = B;
            return true;
        }
        return false;
    }

    if (!T) {
        if (dbg && decided > 0)
            CFG_DEBUG_PRINT("JumpThread", "  paths: %s -> %s (%d decided): walk ended in "
                            "a cycle or a missing edge\n",
                            blockId(P).c_str(), blockId(B).c_str(), decided);
        return false;
    }
    if (decided == 0 || path.empty()) return false;

    // The whole walk first; failing that, the longest prefix that still decides a
    // branch. A walk that decides early and then crosses a merge whose defs are used
    // past the undecided end would otherwise throw away the part that was sound --
    // uset's inlined `len` returns 0 on the null path, which decides `cap == 0`
    // right away, and the walk only stops two blocks later at the loop latch.
    if (tryThread(path.size(), T, out)) return true;
    static const bool prefix = kJumpThreadPrefix.asBool();
    if (prefix)
        for (size_t n = path.size() - 1; n >= 1; --n)
            if (tryThread(n, path[n], out)) return true;

    // No sound bypass, but P's values decide B's own branch: fold it where P is
    // B's only way in, else copy B for P so the next scan can.
    if (dupMax > 0 && decidedIn[0]) {
        CFGBlock* to = (path.size() > 1) ? path[1] : T;
        if (B->predecessors.size() == 1 &&
            foldableJumpsBegin(*B->irBlock) != B->irBlock->instructions.size()) {
            if (dbg) CFG_DEBUG_PRINT("JumpThread", "  paths: fold %s's branch to %s (decided by %s)\n",
                                     blockId(B).c_str(), blockId(to).c_str(), blockId(P).c_str());
            edit.kind = BlockEdit::Fold;
            edit.pred = P;
            edit.block = B;
            edit.to = to;
            return true;
        }
        const char* why = latchCopyDecline(B, to);
        if (!why) why = mergeCopyDecline(P, B, dupMax);
        // EVERY predecessor deciding B's branch makes the copy a split: each path through B
        // then runs straight to its own side, the copies' instructions replacing B's on each
        // path one for one, so it costs size and no dynamic work -- a larger bound
        // (jump-thread-dup-max-split). asin's `big` is tested around the sqrt and again behind
        // the polynomial for the tail; with the test gone the scalar loop ran 12% faster.
        const int splitMax = s.splitMax;
        if (why == kCopyOverSizeBound && splitMax > dupMax && everyPredDecides()) {
            why = mergeCopyDecline(P, B, splitMax);
            if (dbg) CFG_DEBUG_PRINT("JumpThread", "  paths: every way into %s decides its branch: bound %d -- %s\n",
                                     blockId(B).c_str(), splitMax, why ? why : "copied");
        }
        if (dbg && why) {
            CFG_DEBUG_PRINT("JumpThread", "  paths: no copy of %s for %s: %s\n",
                            blockId(B).c_str(), blockId(P).c_str(), why);
            if (why == kCopyOverSizeBound) traceCopyCost(B, "JumpThread");
        }
        if (!why) {
            if (dbg) CFG_DEBUG_PRINT("JumpThread", "  paths: copy %s for %s: it decides its branch to %s\n",
                                     blockId(B).c_str(), blockId(P).c_str(), blockId(to).c_str());
            edit.kind = BlockEdit::Copy;
            edit.pred = P;
            edit.block = B;
            return true;
        }
    }
    return false;
}

bool findKnownPathThread(CFG& cfg, AnalysisManager& am, const MentionIndex& mentions, size_t& cursor,
                         EdgeThread& out, BlockEdit& edit, bool dbg, bool splitMerges) {
    static const int dupMax = kJumpThreadDupMax.asInt();
    static const int splitBound = kJumpThreadDupMaxSplit.asInt();
    std::optional<cfg_pass_timer::Scope> setupTimer;
    setupTimer.emplace("JT::Scan.Setup");
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);

    static const bool verify = kVerify.asBool();
    std::unique_ptr<EagerScanFacts> oracle;
    if (verify) oracle = std::make_unique<EagerScanFacts>(cfg);
    ScanFacts facts(mentions, oracle.get());
    KnownPathScan scan{cfg, dbg, dupMax, splitMerges ? splitBound : 0, facts};

    setupTimer.reset();
    const ConstOperandResolver blockOnly;   // unbuilt: a block's own constants
    KnownPathEdge e{scan};
    for (size_t bi = cursor; bi < cfg.blocks.size(); ++bi) {
        cursor = bi;   // where a found edit was, so the sweep resumes there
        CFGBlock* P = cfg.blocks[bi].get();
        if (!P->reachable || !P->irBlock) continue;
        // An edge P's own constants decide against is no path. The guard of a `for 0..64` is
        // one, kept for the unroller (foldConstantCondBranch): copying the block after the
        // loop for it would leave the branch there a merge that no pass can make a select.
        bool taken = false;
        const BasicBlock* only = nullptr;
        if (P->successors.size() > 1 && decideConstantBranch(*P, blockOnly, taken)) {
            const auto& in = P->irBlock->instructions;
            only = in[in.size() - (taken ? 2 : 1)].targetBlock();
        }
        for (CFGBlock* B : P->successors) {
            if (!B->reachable || !B->irBlock) continue;
            if (only && B->irBlock != only) continue;
            if (B->loop && B->loop->header == B) continue;   // never around a header
            e.start(P, B);
            if (e.decide(out, edit)) return true;
        }
    }
    return false;
}

size_t threadKnownPaths(CFG& cfg, AnalysisManager& am, bool splitMerges) {
    static const bool on = kJumpThreadPaths.asBool();
    const bool dbg = cfgDebugActive();
    if (dbg) CFG_DEBUG_PRINT("JumpThread", "%s: paths %s, %zu blocks\n",
                             cfg.function ? cfg.function->name.c_str() : "?",
                             on ? "on" : "OFF", cfg.blocks.size());
    if (!on || !cfg.function) return 0;
    // One edit per scan: a thread removes the blocks it bypasses from that edge's
    // paths, which can retract a dominance another thread's fact rested on, so every
    // scan rebuilds its analyses. What it does NOT redo is the edges already found
    // empty: after an edit the scan resumes at the same predecessor and sweeps on, as
    // LLVM's JumpThreading does (`while (processBlock(BB))`, then the next block), and
    // the function is swept again from the top only while a sweep changed something.
    // Restarting from the first edge after every edit would make each edit cost a walk
    // of every edge. The cap bounds the edits; each thread removes a decided branch, so it
    // terminates. Copies and folds count against the same cap. A copy removes P's edge
    // into the block and a fold removes a branch, so neither repeats for one edge.
    const size_t kMaxThreadsPerFunction = 32;
    size_t total = 0;
    size_t copies = 0;
    size_t folds = 0;
    size_t cursor = 0;
    bool sweepChanged = false;
    g_scanStats = ScanStats{};
    // Who names each value, for every scan of this run: built once, and each edit below
    // notes what it wrote. PHORM_VERIFY checks it still covers the function after each.
    std::optional<MentionIndex> mentionsBuilt;
    { CFG_PASS_TIME("JT::Index"); mentionsBuilt.emplace(cfg); }
    MentionIndex& mentions = *mentionsBuilt;
    // The run's ONE minter (vreg_minter.h: one per pass), made at the first copy: a
    // minter per copy rescanned the whole IR for its seed each time.
    std::optional<VRegMinter> minterBuilt;
    static const bool verifyMentions = kVerify.asBool();
    // And strict SSA after each edit, so a broken one is named, not the pass that ran it.
    auto checkMentions = [&]() {
        if (!verifyMentions) return;
        mentions.checkCovers(cfg, "JumpThread");
        phorm_verify::checkStrictSsa(cfg, am, "JumpThread edit");
    };
    while (total < kMaxThreadsPerFunction) {
        EdgeThread t{nullptr, nullptr, nullptr, {}};
        BlockEdit edit;
        bool found = false;
        ++g_scanStats.scans;
        { cfg_pass_timer::Scope _s("JT::Scan"); found = findKnownPathThread(cfg, am, mentions, cursor, t, edit, dbg, splitMerges); }
        if (!found) {
            if (!sweepChanged) break;   // a whole sweep found nothing
            ++g_scanStats.sweeps;
            cursor = 0;
            sweepChanged = false;
            continue;
        }
        sweepChanged = true;
        if (edit.kind != BlockEdit::None) {
            // Bisect handles: a function filter, then a count within the function. Per
            // function because module compiles run concurrently, so no process-wide
            // order exists.
            static const int limit = kJumpThreadDupLimit.asInt();
            static const std::string onlyFn = kJumpThreadDupFn.asStr();
            if (!onlyFn.empty() && std::string(cfg.function->name.c_str()).find(onlyFn) == std::string::npos) break;
            if (limit >= 0 && static_cast<int>(copies + folds) >= limit) break;
            if (dbg) CFG_DEBUG_PRINT("JumpThread", "%s: edit #%zu: %s %s\n", cfg.function->name.c_str(),
                                     copies + folds + 1, edit.kind == BlockEdit::Copy ? "copy" : "fold",
                                     blockId(edit.block).c_str());
        }
        if (edit.kind == BlockEdit::Copy) {
            { cfg_pass_timer::Scope _s("JT::Copy"); if (!minterBuilt) minterBuilt.emplace(cfg);
              copyBlockForPred(cfg, am, mentions, *minterBuilt, edit.pred, edit.block, ".jtdup", "JumpThread"); }
            checkMentions();
            ++copies;
            ++total;
            continue;
        }
        if (edit.kind == BlockEdit::Fold) {
            // Only removes: jumps, and the phi inputs of edges that are gone.
            { cfg_pass_timer::Scope _s("JT::Fold"); foldDecidedBranch(cfg, edit.block, edit.to); }
            am.invalidate(ChangeKind::Cfg);
            checkMentions();
            ++folds;
            ++total;
            continue;
        }
        const size_t applied = [&]{ CFG_PASS_TIME("JT::Apply"); return applyEdgeThreads(cfg, {t}); }();
        if (applied == 0) break;
        mentions.noteBlock(t.to);   // its phis take the path's values on the new edge
        am.invalidate(ChangeKind::Cfg);
        checkMentions();
        ++total;
    }
    if (cfg_pass_timer::g_accum) {
        (*cfg_pass_timer::g_accum)["JT::Scan.Bypass"] += g_scanStats.bypassNs;
        (*cfg_pass_timer::g_accum)["JT::Scan.Facts"] += g_scanStats.factNs;
    }
    // Not in the trace below: tracing a walk looks up the fact of every value it meets.
    CFG_PASS_COUNT("JT::Scan.Walks(1ms=1)", g_scanStats.walks);
    CFG_PASS_COUNT("JT::Scan.OutsideVals(1ms=1)", g_scanStats.outsideVals);
    CFG_PASS_COUNT("JT::Scan.FactLookups(1ms=1)", g_scanStats.factLookups);
    CFG_PASS_COUNT("JT::Scan.GuardSteps(1ms=1)", g_scanStats.guardSteps);
    CFG_PASS_COUNT("JT::Scan.CompareAsks(1ms=1)", g_scanStats.compareAsks);
    CFG_PASS_COUNT("JT::Scan.CompareSteps(1ms=1)", g_scanStats.compareSteps);
    if (dbg)
        CFG_DEBUG_PRINT("JumpThread", "%s: %zu block copies, %zu folds, %zu threads, %zu blocks%s; "
                        "%zu scans, %zu re-sweeps, %zu bypass checks, %zu DFS visits\n",
                        cfg.function->name.c_str(), copies, folds, total - copies - folds,
                        cfg.blocks.size(), total >= kMaxThreadsPerFunction ? ", AT THE CAP" : "",
                        g_scanStats.scans, g_scanStats.sweeps, g_scanStats.bypassCalls, g_scanStats.dfsVisits);
    return total;
}

size_t threadJumps(CFG& cfg, AnalysisManager& am, bool splitMerges) {
    size_t n = 0;
    am.runStep(splitMerges ? "JumpThread, splitting merges" : "JumpThread", cfg, [&] {
        { CFG_PASS_TIME("JT::Correlated"); n = threadCorrelatedMerges(cfg, am); }
        if (n) am.invalidate(ChangeKind::Cfg);
        n += threadKnownPaths(cfg, am, splitMerges);
        return n != 0;
    });
    return n;
}

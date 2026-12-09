#include <transphorm/cfg/analyses/kept_liveness.h>

#include <transphorm/ir_access.h>      // InstrAccess::getDef / getAllUses (the diagnostics)
#include <transphorm/ir_core.h>        // Function::name (the diagnostics)
#include <transphorm/op_registry.h>    // OpRegistry::PHI

#include <transphorm/cfg/analyses/regional_liveness.h>   // forEachLiveOutVReg
#include <transphorm/cfg/analysis.h>                     // AnalysisManager
#include <transphorm/cfg/cfg_debug.h>                    // blockId

#include <stdexcept>
#include <string>
#include <unordered_set>

bool KeptLiveness::build(CFG& cfg, AnalysisManager& am) {
    seatValues.reset();
    live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return false;
    regional = live->regionalIfEnabled(cfg, am);
    numVars = live->numVars;
    liveOut.assign(cfg.numBlocks(), BitVector());
    rowReady.assign(cfg.numBlocks(), 0);
    solved.assign(cfg.numBlocks(), 0);
    return true;
}

const BitVector& KeptLiveness::liveOutOf(const CFGBlock& B) const {
    if (B.id >= liveOut.size())
        throw std::logic_error("KeptLiveness: block " + blockId(&B) + " is past the kept blocks");
    if (!rowReady[B.id]) {
        BitVector& out = liveOut[B.id];
        out = BitVector(numVars);
        if (B.reachable && B.irBlock)
            forEachLiveOutVReg(*live, regional, &B, [&](VReg v) { out.set(v.num()); });
        rowReady[B.id] = 1;
    }
    return liveOut[B.id];
}

void KeptLiveness::setLiveOut(const CFGBlock& B, const BitVector& row) {
    seatValues.reset();   // an edit's write: the IR it describes moved
    if (B.id >= liveOut.size())
        throw std::logic_error("KeptLiveness: block " + blockId(&B) + " is past the kept blocks");
    liveOut[B.id] = row;
    rowReady[B.id] = 1;
    solved[B.id] = 1;
}

BitVector KeptLiveness::liveInOf(const CFGBlock& B) const {
    BitVector in;
    // Only row 0 is read, and the edge rule never changes a row at or before the first
    // conditional jump: no edge needs, so none of the successors is walked.
    walkBlockLiveBefore(B.irBlock->instructions, liveOutOf(B), numVars,
                        [](const BasicBlock*, BitVector&) { return false; },
                        [&](size_t idx, const BitVector& cur) { if (idx == 0) in = cur; });
    return in;
}

bool KeptLiveness::edgeNeeds(const CFG& cfg, const CFGBlock* B, const BasicBlock* target,
                             BitVector& into) const {
    const CFGBlock* S = B->requireSuccessor(cfg, target);
    into |= liveInOf(*S);
    forEachPhiInputFrom(S, B, [&](VReg v) { if (v.num() < numVars) into.set(v.num()); });
    return true;
}

void KeptLiveness::widen(size_t vars) {
    seatValues.reset();   // asked after an edit, minted values or not
    if (vars <= numVars) return;
    numVars = vars;
    for (size_t b = 0; b < liveOut.size(); ++b)
        if (rowReady[b]) liveOut[b].resize(vars);
}

void KeptLiveness::extendLiveInto(const CFGBlock& entry, VReg v) {
    seatValues.reset();
    const size_t bit = v.num();
    if (bit >= numVars)
        throw std::logic_error("KeptLiveness: v" + std::to_string(v.num()) + " is past the kept values (widen first)");
    // v's bit in a row is the visited mark: a block that already has v live out has it live
    // above too, by the build or by this walk.
    std::vector<const CFGBlock*> work{ &entry };
    while (!work.empty()) {
        const CFGBlock* B = work.back();
        work.pop_back();
        for (const CFGBlock* P : B->predecessors) {
            if (!P || !P->reachable || !P->irBlock) continue;
            if (liveOutOf(*P).test(bit)) continue;
            liveOut[P->id].set(bit);
            solved[P->id] = 1;
            // Live into P too unless P defines it: the block walk's own answer.
            const bool liveIn = liveInOf(*P).test(bit);
            CFG_DEBUG_PRINT("KeptLive", "  v%d into %s: now live out of %s (from %s), %s\n", (int)v.num(),
                            blockId(&entry).c_str(), blockId(P).c_str(), blockId(B).c_str(),
                            liveIn ? "live into it too" : "defined in it");
            if (liveIn) work.push_back(P);
        }
    }
}

bool KeptLiveness::liveAbove(const CFGBlock& entry, VReg v, size_t cap,
                             std::vector<CFGBlock*>& into) const {
    const size_t bit = v.num();
    if (bit >= numVars) return true;   // minted after the rows: live nowhere in them
    std::vector<CFGBlock*> found;
    std::unordered_set<const CFGBlock*> seen;
    std::vector<const CFGBlock*> work{ &entry };
    while (!work.empty()) {
        const CFGBlock* B = work.back();
        work.pop_back();
        for (CFGBlock* P : B->predecessors) {
            if (!P || !P->reachable || !P->irBlock) continue;
            if (!liveOutOf(*P).test(bit) || !seen.insert(P).second) continue;
            if (found.size() == cap) return false;
            found.push_back(P);
            work.push_back(P);
        }
    }
    into.insert(into.end(), found.begin(), found.end());
    return true;
}

// What B's live-out takes from successor S's phis, by the merge of the build the rows
// came from: the input at EVERY position whose predecessor is B, and for a memory-
// resident (NO_REG) input the phi's own result. The flat build (ssa_liveness.cpp) takes
// that result only when B leaves by that edge alone; the regional build
// (regional_liveness_build.cpp, the default) takes it from every predecessor. The two
// disagree, so this follows whichever produced `regional`.
static void phiNeedsFrom(const CFGBlock& S, const CFGBlock& B, size_t numVars,
                         bool regionalRule, BitVector& out) {
    if (!S.irBlock) return;
    for (const Instruction& instr : S.irBlock->instructions) {
        if (instr.op != OpRegistry::PHI) break;   // phis lead the block
        for (size_t pi = 0; pi < instr.callArgs.size() && pi < S.predecessors.size(); ++pi) {
            if (S.predecessors[pi] != &B) continue;
            const VReg v = instr.callArgs[pi];
            const VReg liveAtPred = (v == NO_REG) ? instr.rd : v;
            if (liveAtPred == NO_REG || liveAtPred.num() >= numVars) continue;
            if (v == NO_REG && B.successors.size() > 1 && !regionalRule) continue;
            out.set(liveAtPred.num());
        }
    }
}

void KeptLiveness::recomputeRegion(const CFG& cfg, const std::vector<CFGBlock*>& region) {
    seatValues.reset();
    std::vector<char> inRegion(liveOut.size(), 0);
    for (CFGBlock* B : region)
        if (B && B->reachable && B->irBlock) inRegion[B->id] = 1;

    // Live-ins of the blocks around the region, read once: their rows do not change.
    std::vector<BitVector> outsideIn(liveOut.size());
    std::vector<char> outsideInReady(liveOut.size(), 0);
    auto liveInAt = [&](const CFGBlock& S) -> BitVector {
        if (inRegion[S.id]) return liveInOf(S);
        if (!outsideInReady[S.id]) { outsideIn[S.id] = liveInOf(S); outsideInReady[S.id] = 1; }
        return outsideIn[S.id];
    };
    auto mergeOut = [&](const CFGBlock& B) {
        BitVector out(numVars);
        for (const CFGBlock* S : B.successors) {
            if (!S || !S->reachable || !S->irBlock) continue;
            out |= liveInAt(*S);
            phiNeedsFrom(*S, B, numVars, regional != nullptr, out);
        }
        return out;
    };

    // The least solution, as the analysis's is: start empty and iterate, latest blocks
    // first since liveness flows backward.
    for (CFGBlock* B : region)
        if (B && inRegion[B->id]) setLiveOut(*B, BitVector(numVars));
    for (bool changed = true; changed; ) {
        changed = false;
        for (auto it = region.rbegin(); it != region.rend(); ++it) {
            CFGBlock* B = *it;
            if (!B || !inRegion[B->id]) continue;
            BitVector out = mergeOut(*B);
            if (out != liveOut[B->id]) { liveOut[B->id] = std::move(out); changed = true; }
        }
    }

    // THE PREMISE, checked: every block feeding the region keeps the live-out it had.
    for (CFGBlock* B : region) {
        if (!B || !inRegion[B->id]) continue;
        for (const CFGBlock* P : B->predecessors) {
            if (!P || !P->reachable || !P->irBlock || inRegion[P->id]) continue;
            const BitVector want = mergeOut(*P);
            const BitVector& have = liveOutOf(*P);
            if (want == have) continue;
            // Name every value that moved, and where the region and P now mention it: the
            // edit that broke the premise is one of those instructions.
            std::string diff, where;
            size_t named = 0;
            for (size_t v = 0; v < numVars; ++v) {
                const bool a = v < want.size() && want.test(v);
                const bool b = v < have.size() && have.test(v);
                if (a == b) continue;
                const VReg vr = cfg.function->regOf(VRegId{static_cast<uint32_t>(v)});
                diff += (a ? " +v" : " -v") + std::to_string(v);
                if (++named > 4) continue;
                auto mentions = [&](const CFGBlock* M) {
                    const auto& ins = M->irBlock->instructions;
                    VRegList us;
                    for (size_t k = 0; k < ins.size(); ++k) {
                        us.clear();
                        InstrAccess::getAllUses(ins[k], us);
                        const bool def = InstrAccess::getDef(ins[k]) == vr;
                        bool use = false;
                        for (VReg u : us) use = use || u == vr;
                        if (ins[k].op == OpRegistry::PHI)
                            for (VReg u : ins[k].callArgs) use = use || u == vr;
                        if (def || use)
                            where += "\n    v" + std::to_string(v) + " " + (def ? "def" : "use") +
                                     " at " + blockId(M) + "[" + std::to_string(k) + "] " +
                                     renderInstr(ins[k]);
                        if (def && ins[k].op == OpRegistry::PHI) {
                            where += "\n      its predecessors:";
                            for (const CFGBlock* Pp : M->predecessors)
                                where += " " + (Pp ? blockId(Pp) + "/" +
                                                std::to_string(Pp->successors.size()) + "succ" +
                                                (Pp->reachable ? "" : "/unreachable")
                                                   : std::string("null"));
                        }
                    }
                };
                mentions(P);
                for (CFGBlock* R : region)
                    if (R && inRegion[R->id]) mentions(R);
                // Where the re-solve and the analysis part ways for v: each region
                // block's live-out and live-in, kept (re-solved) against the analysis's.
                for (CFGBlock* R : region) {
                    if (!R || !inRegion[R->id]) continue;
                    bool anaOut = false, anaIn = false;
                    forEachLiveOutVReg(*live, regional, R,
                                       [&](VReg u) { anaOut = anaOut || u == vr; });
                    forEachLiveVReg(*live, regional, R, 0,
                                    [&](VReg u) { anaIn = anaIn || u == vr; });
                    const bool keptOut = liveOut[R->id].test(v);
                    const bool keptIn = liveInOf(*R).test(v);
                    if (keptOut == anaOut && keptIn == anaIn) continue;
                    std::string succs;
                    for (const CFGBlock* S : R->successors) succs += " " + blockId(S);
                    where += "\n    v" + std::to_string(v) + " at " + blockId(R) + ": out kept " +
                             std::to_string(keptOut) + " analysis " + std::to_string(anaOut) +
                             ", in kept " + std::to_string(keptIn) + " analysis " +
                             std::to_string(anaIn) + " (succs" + succs + ")";
                }
            }
            std::string named_;
            for (CFGBlock* R : region)
                if (R && inRegion[R->id]) named_ += " " + blockId(R);
            throw std::logic_error(
                "KeptLiveness: an edit in " +
                std::string(cfg.function ? cfg.function->name.c_str() : "?") +
                " changed the live-out of " + blockId(P) + ", outside the blocks it named"
                " (entering " + blockId(B) + "):" + diff + "\n  the blocks it named:" + named_ +
                where);
        }
    }
}

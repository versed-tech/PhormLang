#include <transphorm/cfg/analyses/branch_probability.h>

#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/cfg.h>                  // blockId
#include <transphorm/cfg/cfg_debug.h>            // CFG_DEBUG_PRINT
#include <transphorm/cfg/transforms/dominating_condition.h>   // findGuardTail

#include <cstdio>
#include <cmath>

// ============================================================================
// BFI Layer 1 -- Ball-Larus static branch probabilities. See the header.
// ============================================================================

// Probability mass a "hot" vs "cold" side of a 2-way (or grouped n-way) branch
// gets. Loop heuristic is the most confident (a loop usually iterates OR, for a
// scan loop, usually early-exits); return/call are softer biases.
namespace {
constexpr double kLoopHot = 0.90, kLoopCold = 0.10;
constexpr double kSoftHot = 0.75, kSoftCold = 0.25;

// A guard tail `cmp x, K ; jcc` with K within kTypeEdge of the signed type's maximum or
// minimum at the compare width: true, with `takenIsEdge` set when the jump is taken on the
// side where x lies at that edge.
constexpr int64_t kTypeEdge = 64;
bool typeEdgeGuard(const Instruction* jcc, const Instruction* cmp, bool& takenIsEdge) {
    if (!jcc || !cmp || !jcc->targetBlock() || cmp->op != Op::CMP_RI) return false;
    const int w = (cmp->size >= 1 && cmp->size <= 4) ? cmp->size : 8;
    const int64_t hi = w >= 8 ? INT64_MAX : (int64_t(1) << (8 * w - 1)) - 1;
    const int64_t lo = -hi - 1;
    const bool nearHi = cmp->imm >= hi - kTypeEdge;
    const bool nearLo = cmp->imm <= lo + kTypeEdge;
    const bool takenAbove = jcc->op == Op::X86_JG || jcc->op == Op::X86_JGE;
    const bool takenBelow = jcc->op == Op::X86_JL || jcc->op == Op::X86_JLE;
    if (nearHi == nearLo || (!takenAbove && !takenBelow)) return false;
    takenIsEdge = nearHi ? takenAbove : takenBelow;
    return true;
}

// A block "returns" if it is a function exit (no successors, or its terminator
// is RETURN/RET). Used by the Ball-Larus Return Heuristic.
bool blockReturns(const CFGBlock* b) {
    if (b->successors.empty()) return true;
    const Instruction* t = b->terminator();
    return t && (t->op == OpRegistry::RETURN || t->op == Op::X86_RET);
}

bool blockHasCall(const CFGBlock* b) {
    if (!b->irBlock) return false;
    for (const auto& in : b->irBlock->instructions)
        if (isCallOp(in.op)) return true;
    return false;
}

// Scan loop = a loop with a data-dependent EARLY exit: some block OTHER than the
// header has an edge leaving the loop (e.g. strfind's inner
// `while (j<nlen && h[i+j]==n[j])`, whose mismatch exits from `and.rhs`, not the
// header). Such a loop usually leaves via that early exit on an early iteration,
// so its back-edge is COLD and its early-exit edge HOT -- the OPPOSITE of the
// textbook Loop Branch Heuristic (which assumes ~31 iterations and mispredicts
// the scan as "stays ~97%"). Recognising this is
// the load-bearing rule for both grounded BFI consumers (spill placement + block
// layout); without it a vanilla Ball-Larus BFI reproduces the misprediction.
bool loopHasNonHeaderEarlyExit(const LoopInfo* L) {
    for (const CFGBlock* b : L->blocks) {
        if (b == L->header) continue;
        for (const CFGBlock* s : b->successors)
            if (!L->contains(const_cast<CFGBlock*>(s))) return true;
    }
    return false;
}
}  // namespace

std::vector<DependencyRunner> BranchProbabilityAnalysis::dependencies() {
    return {
        CFG2_ANALYSIS_DEP(DominanceAnalysis),
        CFG2_ANALYSIS_DEP(LoopAnalysis),
    };
}

double BranchProbabilityAnalysis::edgeProb(const CFGBlock* from, const CFGBlock* to) {
    size_t n = from->successors.size();
    if (n == 0) return 0.0;
    if (from->succProb.size() != n) return 1.0 / static_cast<double>(n);  // not populated
    for (size_t i = 0; i < n; ++i)
        if (from->successors[i] == to) return from->succProb[i];
    return 0.0;
}

// Distribute HOT mass across the `hot` successors and COLD across the rest,
// splitting each group's mass evenly so the out-edges sum to 1.0.
void assignTwoGroupProb(CFGBlock* B, const std::vector<bool>& hot,
                        double hotMass, double coldMass) {
    size_t nHot = 0;
    for (bool h : hot) if (h) ++nHot;
    size_t nCold = hot.size() - nHot;
    double perHot  = nHot  ? hotMass  / static_cast<double>(nHot)  : 0.0;
    double perCold = nCold ? coldMass / static_cast<double>(nCold) : 0.0;
    for (size_t i = 0; i < hot.size(); ++i)
        B->succProb[i] = hot[i] ? perHot : perCold;
}

// One run of the analysis: the per-run caches plus one method per heuristic. Each heuristic
// returns true when it assigned the block's probabilities (first match wins).
struct BranchProbRun {
    CFG& cfg;
    // Memoize the scan-loop classification per loop (O(loop-size) each).
    FlatMap<const LoopInfo*, bool> scanMemo = {};
    // Each register's single instruction writing it as `rd` (null: more than one), built on
    // the first compare that asks; an analysis edits nothing, so the pointers hold.
    VRegMap<const Instruction*> byRd = {};
    bool rdIndexed = false;

    bool isScanLoop(const LoopInfo* L);
    bool isUniqueConstDef(VReg v);
    bool applyBranchHint(CFGBlock* B, size_t n);
    bool applyLoopHeuristic(CFGBlock* B, size_t n);
    bool applyTypeExtreme(CFGBlock* B, size_t n);
    bool applyLoopEntry(CFGBlock* B, size_t n);
    bool applyReturn(CFGBlock* B, size_t n);
    bool applyCall(CFGBlock* B, size_t n);
    bool applyOpcode(CFGBlock* B, size_t n);
};

bool BranchProbRun::isScanLoop(const LoopInfo* L) {
    auto it = scanMemo.find(L);
    if (it != scanMemo.end()) return it->second;
    bool v = loopHasNonHeaderEarlyExit(L);
    scanMemo.emplace(L, v);
    return v;
}

bool BranchProbRun::applyBranchHint(CFGBlock* B, size_t n) {
    // 0. A jump its transform marked rarely or usually taken (FLAG_BRANCH_UNLIKELY /
    //    _LIKELY): known, not guessed, so it outranks every heuristic below -- gcc's
    //    PRED_BUILTIN_EXPECT.
    if (n == 2 && B->irBlock) {
        const Instruction* jcc = nullptr;
        for (const Instruction& in : B->irBlock->instructions)
            if (isCondJumpOp(in.op)) jcc = &in;
        const bool rare = jcc && jcc->hasFlag(FLAG_BRANCH_UNLIKELY);
        if (jcc && (rare || jcc->hasFlag(FLAG_BRANCH_LIKELY))) {
            std::vector<bool> hot(2);
            for (size_t s = 0; s < 2; ++s)
                hot[s] = (B->successors[s]->irBlock == jcc->targetBlock()) != rare;
            if (hot[0] != hot[1]) {
                assignTwoGroupProb(B, hot, kLoopHot, kLoopCold);
                return true;
            }
        }
    }
    return false;
}

bool BranchProbRun::applyLoopHeuristic(CFGBlock* B, size_t n) {
    // The loop branch heuristic (stay-in-loop hot) is UNCONDITIONAL -- it is the
    // foundational Ball-Larus rule and a frequency model is useless without loop
    // amplification. (kBpLoop remains the separate gate for the legacy ext-TSP
    // edgeProbability path in block_layout.cpp; it does NOT gate this analysis.)
    static const bool bpScanExit = kBpScanExit.asBool();   // default OFF -- see below

    // 1. Loop heuristic (+ optional scan-loop inversion). Only meaningful
    //    when the branch actually chooses between staying in and leaving the
    //    loop.
    if (B->loop) {
        LoopInfo* L = B->loop;
        std::vector<bool> in(n);
        size_t inN = 0, exitN = 0;
        for (size_t i = 0; i < n; ++i) {
            in[i] = L->contains(B->successors[i]);
            if (in[i]) ++inN; else ++exitN;
        }
        if (inN > 0 && exitN > 0) {
            // Normal LBH: stay-in-loop is hot. Scan-loop inversion at a
            // NON-header early-exit block: the exit is hot instead. (The
            // header keeps normal LBH so the loop-entry/continue stays hot.)
            bool invert = bpScanExit && B != L->header && isScanLoop(L);
            std::vector<bool> hot(n);
            for (size_t i = 0; i < n; ++i)
                hot[i] = invert ? !in[i] : in[i];
            assignTwoGroupProb(B, hot, kLoopHot, kLoopCold);
            return true;
        }
    }
    return false;
}

bool BranchProbRun::applyTypeExtreme(CFGBlock* B, size_t n) {
    static const bool bpTypeExtreme = kBpTypeExtreme.asBool();

    // 1a. Type-extreme heuristic: a value is rarely at the edge of its type, so a
    //     compare against a constant there predicts the edge side cold. Ahead of
    //     the loop-entry rule because an overflow guard's rare side often enters a
    //     loop: the partial unroller's headroom test sends `n > INT_MAX - 1` to the
    //     remainder loop, and the loop-entry rule would make that the hot edge.
    if (bpTypeExtreme && n == 2 && B->irBlock) {
        const Instruction* jcc = nullptr;
        const Instruction* cmp = nullptr;
        findGuardTail(B->irBlock, jcc, cmp);
        bool takenIsEdge = false;
        if (typeEdgeGuard(jcc, cmp, takenIsEdge)) {
            std::vector<bool> hot(2);
            for (size_t s = 0; s < 2; ++s) {
                const bool isTaken = B->successors[s]->irBlock == jcc->targetBlock();
                hot[s] = isTaken != takenIsEdge;
            }
            assignTwoGroupProb(B, hot, kLoopHot, kLoopCold);
            return true;
        }
    }
    return false;
}

bool BranchProbRun::applyLoopEntry(CFGBlock* B, size_t n) {
    static const bool bpLoopEntry = kBpLoopEntry.asBool(); // default ON
    static const bool bpLoopGuardCold = kBpLoopGuardCold.asBool();

    // 1b. Loop-entry heuristic: a branch (in B's loop, or top-level) where
    //     exactly ONE successor ENTERS a loop strictly deeper than B's --
    //     the successor is a nested-loop HEADER, or a PREHEADER whose sole
    //     successor is one -- biases toward entering it. Loops execute, so
    //     the loop-entering edge is hot; the bypass is cold. Without this a
    //     loop GUARD (strfind's `while.guard`, both edges inside the outer
    //     loop so the LBH above can't distinguish them) stays 50/50, and
    //     block layout can't tell the inner-loop entry from the cold bypass.
    if (bpLoopEntry && n == 2) {
        size_t bDepth = B->loop ? B->loop->depth() : 0;
        auto enterDepth = [](const CFGBlock* S) -> size_t {
            if (S->isLoopHeader && S->loop) return S->loop->depth();
            if (S->successors.size() == 1) {
                const CFGBlock* h = S->successors[0];
                if (h->isLoopHeader && h->loop) return h->loop->depth();
            }
            return S->loop ? S->loop->depth() : 0;
        };
        bool e0 = enterDepth(B->successors[0]) > bDepth;
        bool e1 = enterDepth(B->successors[1]) > bDepth;
        if (e0 != e1) {  // exactly one edge enters a deeper loop
            // gcc's PRED_LOOP_GUARD (predict.cc predict_loops, hit rate 73%):
            //   for (loop1) { if (cond) for (loop2) body; }   -> cond is UNLIKELY
            // when loop2 does not run on every loop1 iteration (loop1's latch is
            // not dominated by loop2's header). The plain loop-entry rule predicts
            // the opposite, which is right for a guard the outer loop always passes
            // through on the way to its latch but wrong for a FILTER: regex's
            // memmem window loop guards its candidate walk with `mask != 0`, true
            // in 3% of windows on prose, which that rule rates 90% -- frequencies
            // that put the copy-cost colourer's merges on the candidate side.
            if (bpLoopGuardCold && B->loop) {
                CFGBlock* entering = e0 ? B->successors[0] : B->successors[1];
                CFGBlock* innerHeader = entering->isLoopHeader ? entering
                    : (entering->successors.size() == 1 ? entering->successors[0] : nullptr);
                bool conditional = false;
                if (innerHeader && innerHeader->isLoopHeader && B->loop->contains(innerHeader)) {
                    for (const CFGBlock* latch : B->loop->backEdgeSources)
                        if (!DominanceAnalysis::dominates(innerHeader, latch)) conditional = true;
                }
                if (conditional) {
                    CFG_DEBUG_PRINT("BranchProb", "  %s: loop-guard-cold %s: inner loop %s predicted not entered\n",
                                    cfg.function->name.c_str(), blockId(B).c_str(),
                                    blockId(innerHeader).c_str());
                    std::vector<bool> hot{ !e0, !e1 };
                    assignTwoGroupProb(B, hot, kSoftHot, kSoftCold);
                    return true;
                }
            }
            std::vector<bool> hot{ e0, e1 };
            assignTwoGroupProb(B, hot, kLoopHot, kLoopCold);
            return true;
        }
    }
    return false;
}

bool BranchProbRun::applyReturn(CFGBlock* B, size_t n) {
    static const bool bpReturn   = kBpReturn.asBool();

    // 2. Return heuristic: a successor that returns is not-taken.
    if (bpReturn && n == 2) {
        bool r0 = blockReturns(B->successors[0]);
        bool r1 = blockReturns(B->successors[1]);
        if (r0 != r1) {  // exactly one returns -> the other is hot
            std::vector<bool> hot{ !r0, !r1 };
            assignTwoGroupProb(B, hot, kSoftHot, kSoftCold);
            return true;
        }
    }
    return false;
}

bool BranchProbRun::applyCall(CFGBlock* B, size_t n) {
    static const bool bpCall     = kBpCall.asBool();

    // 3. Call heuristic: a successor containing a CALL is not-taken (the
    //    call is the "expensive/rare" arm; guard the non-call path hot).
    if (bpCall && n == 2) {
        bool c0 = blockHasCall(B->successors[0]);
        bool c1 = blockHasCall(B->successors[1]);
        if (c0 != c1) {
            std::vector<bool> hot{ !c0, !c1 };
            assignTwoGroupProb(B, hot, kSoftHot, kSoftCold);
            return true;
        }
    }
    return false;
}

// Whether `v` has exactly one definition in the function and it is an immediate move.
bool BranchProbRun::isUniqueConstDef(VReg v) {
    if (v == NO_REG) return false;
    if (!rdIndexed) {   // every instruction by its rd, once for the whole analysis
        for (auto& blk2 : cfg.blocks) {
            if (!blk2->irBlock) continue;
            for (const Instruction& in : blk2->irBlock->instructions) {
                if (in.rd == NO_REG) continue;
                auto [it, fresh] = byRd.emplace(in.rd, &in);
                if (!fresh) it->second = nullptr;   // more than one def -> not a fact
            }
        }
        rdIndexed = true;
    }
    auto it = byRd.find(v);
    return it != byRd.end() && it->second && it->second->op == Op::MOV_RI;
}

bool BranchProbRun::applyOpcode(CFGBlock* B, size_t n) {
    static const bool bpOpcode   = kBpOpcode.asBool();    // default OFF pending measurement

    // 4. Opcode heuristic (Ball-Larus): an integer equality test against a
    //    constant is predicted to FAIL. `if (x == K)` and `if ((x & M) == 0)`
    //    read as guards -- the equal side is the exceptional one.
    //
    //    Placed LAST on purpose. It fires only where every other heuristic
    //    declined and the edges are still uniform, so it can never override
    //    the loop, return or call biases; its whole blast radius is branches
    //    that currently score 50/50.
    //
    //    Why it is worth having: at 50/50 the two successors come out at
    //    EQUAL frequency, and block placement then has no reason to sink a
    //    cold guard body out of a hot loop. Measured on callpress, where
    //    `test eax,1023; je` guards a 1-in-1024 block: mbpchain leaves that
    //    block inside the loop's footprint while ext-TSP sinks it.
    if (bpOpcode && n == 2 && B->irBlock && !B->irBlock->instructions.empty()
        && B->successors[0] != B->successors[1]) {
        // The block ends [ ... cmp ][ jcc -> A ][ jmp -> B ]: the conditional
        // is the SECOND-to-last instruction, with the fall-through edge
        // materialised as its own unconditional jump. Indexing back() finds
        // that JMP and never matches, which is why affine_iv scans for the
        // Jcc rather than taking the terminator.
        //
        // Only the compare immediately before the Jcc counts: anything else
        // in between could set the flags itself, and there is no per-op
        // flag-clobber table to consult here.
        const auto& ins = B->irBlock->instructions;
        const Instruction* jcc = nullptr;
        const Instruction* cmp = nullptr;
        for (size_t k = ins.size(); k-- > 0; ) {
            const Op o = ins[k].op;
            if (o == OpRegistry::NOP || o == Op::X86_JMP) continue;
            if (!jcc) {
                if (o != Op::X86_JE && o != Op::X86_JNE) break;
                jcc = &ins[k];
                continue;
            }
            cmp = &ins[k];
            break;
        }
        // A COMPARE AGAINST A CONSTANT IS NOT ALWAYS A `_RI` OPCODE. `p ==@ null` -- the
        // most common guard in the language -- lowers to a compare against a VREG holding
        // 0, not to CMP_RI, and that zero is usually hoisted out of the loop, so its def is
        // not even in this block. Read as `_RI` only, `len()`'s null test
        // (`cmp rbx, r11`) gets a 50/50 coin flip, leaving the guard's two sides equally
        // hot and letting block layout put the never-taken side on the fall-through path.
        //
        // So look THROUGH a register operand to its definition, and accept it when that
        // definition is unique and an immediate. Unique is the load-bearing half: this
        // analysis runs after regalloc, where a physreg is written many times, and "some
        // def was a constant" would be a guess. Exactly one def, and it is a constant, is
        // a fact.
        const bool cmpAgainstConst =
            cmp && (cmp->op == Op::CMP_RI || cmp->op == Op::TEST_RI ||
                    ((cmp->op == Op::CMP_RR || cmp->op == Op::TEST_RR) &&
                     (isUniqueConstDef(cmp->rs2) || isUniqueConstDef(cmp->rs1))));
        if (jcc && jcc->targetBlock() && cmpAgainstConst) {
            // JE branches when EQUAL, so its target is the cold side; JNE is
            // the mirror.
            const bool takenIsEqual = (jcc->op == Op::X86_JE);
            std::vector<bool> hot(2);
            for (size_t s = 0; s < 2; ++s) {
                // successors are CFGBlock*, the branch target is the IR
                // BasicBlock* -- match through the CFG node's irBlock.
                const bool isTaken =
                    (B->successors[s]->irBlock == jcc->targetBlock());
                hot[s] = isTaken ? !takenIsEqual : takenIsEqual;
            }
            assignTwoGroupProb(B, hot, kSoftHot, kSoftCold);
            return true;
        }
    }
    return false;
}

// Self-check + dump (validation trigger for the otherwise-inert Layer 1).
// Every block's out-edges must sum to 1.0 (within fp tolerance).
void dumpBranchProbs(CFG& cfg) {
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    for (auto& blk : cfg.blocks) {
        CFGBlock* B = blk.get();
        size_t n = B->successors.size();
        if (n == 0) continue;
        double sum = 0.0;
        std::string edges;
        for (size_t i = 0; i < n; ++i) {
            sum += B->succProb[i];
            edges += blockId(B->successors[i]) +
                     "(p=" + std::to_string(B->succProb[i]) + ") ";
        }
        const char* bad = (std::fabs(sum - 1.0) > 1e-6) ? "  <<< SUM != 1" : "";
        fprintf(stderr, "[BFI] %s %s -> [ %s] sum=%.4f%s\n",
                fn, blockId(B).c_str(), edges.c_str(), sum, bad);
    }
}

void BranchProbabilityAnalysis::run(CFG& cfg, AnalysisManager& am) {
    am.getResult<DominanceAnalysis>(cfg);
    am.getResult<LoopAnalysis>(cfg);

    BranchProbRun r{cfg};
    for (auto& blk : cfg.blocks) {
        CFGBlock* B = blk.get();
        size_t n = B->successors.size();
        B->succProb.assign(n, n ? 1.0 / static_cast<double>(n) : 0.0);
        if (n < 2) continue;  // 0/1 successor: trivial, already exact

        // ---- Priority order, first match wins. ----
        if (r.applyBranchHint(B, n)) continue;
        if (r.applyLoopHeuristic(B, n)) continue;
        if (r.applyTypeExtreme(B, n)) continue;
        if (r.applyLoopEntry(B, n)) continue;
        if (r.applyReturn(B, n)) continue;
        if (r.applyCall(B, n)) continue;
        if (r.applyOpcode(B, n)) continue;

        // No heuristic fired -> uniform (already assigned).
    }

    static const bool bpDump = kBpDump.asBool();
    if (bpDump) dumpBranchProbs(cfg);
}

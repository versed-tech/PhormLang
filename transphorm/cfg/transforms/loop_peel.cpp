#include <transphorm/cfg/transforms/loop_peel.h>

#include <transphorm/interp_flags.h>     // setCmpFlags / evalCond: the ONE compare semantics
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/affine_iv.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>               // cfgRemapReg
#include <transphorm/cfg/transforms/dominating_condition.h>   // findGuardTail
#include <transphorm/cfg/transforms/loop_copy.h>
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

// A compare in the loop of its IV against a constant, branched on.
struct PeelGuard {
    CFGBlock* block = nullptr;
    BasicBlock* taken = nullptr;   // the Jcc's target
    BasicBlock* fall = nullptr;    // the jmp's
    Op jcc = Op::X86_JMP;
    uint8_t size = 0;
    bool ivIsLhs = true;
    int64_t constant = 0;
    int count = 0;                 // iterations after which its outcome is fixed
};

// Does the guard take its Jcc where the IV holds `v`? Through the interpreter's own flag
// model, so the answer is the one the program computes, width and signedness included.
static bool guardTakenAt(const PeelGuard& g, int64_t v) {
    CPUState cpu{};
    setCmpFlags(cpu, g.ivIsLhs ? v : g.constant, g.ivIsLhs ? g.constant : v, g.size);
    return evalCond(cpu.flags, g.jcc);
}

// The guards of `L` that peeling settles, each with its count; empty when none.
static std::vector<PeelGuard> findPeelGuards(CFG& cfg, LoopInfo* L, const AffineIV& iv,
                                             const ConstDefIndex& constDefs, int maxPeel) {
    std::vector<PeelGuard> out;
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";
    auto constOf = [&](VReg v, int64_t& imm) {
        auto it = constDefs.byVreg.find(v);
        if (it == constDefs.byVreg.end() || it->second.defs != 1 || !it->second.isConst)
            return false;
        imm = it->second.imm;
        return true;
    };
    for (CFGBlock* B : L->blocks) {
        if (!B->irBlock || B == iv.latch) continue;   // the latch's test is the loop's own
        const Instruction* jcc = nullptr;
        const Instruction* cmp = nullptr;
        findGuardTail(B->irBlock, jcc, cmp);
        if (!jcc || !cmp || !jcc->targetBlock) continue;
        const Instruction& last = B->irBlock->instructions.back();
        if (last.op != Op::X86_JMP || !last.targetBlock) continue;
        PeelGuard g;
        g.block = B;
        g.taken = jcc->targetBlock;
        g.fall = last.targetBlock;
        g.jcc = jcc->op;
        g.size = cmp->size;
        if (cmp->op == Op::CMP_RI && cmp->rs1 == iv.ivPhiResult) {
            g.ivIsLhs = true;
            g.constant = cmp->imm;
        } else if (cmp->op == Op::CMP_RR && cmp->rs1 == iv.ivPhiResult && constOf(cmp->rs2, g.constant)) {
            g.ivIsLhs = true;
        } else if (cmp->op == Op::CMP_RR && cmp->rs2 == iv.ivPhiResult && constOf(cmp->rs1, g.constant)) {
            g.ivIsLhs = false;
        } else {
            continue;
        }
        // The IV is a 32-bit signed int stepping by one (the caller checked); a guard read
        // at another width sees a different value, so it is not this shape.
        if (g.size != 4) continue;
        // Unsigned compares are monotonic in the IV only over non-negative values.
        const bool unsignedJcc = g.jcc == Op::X86_JB || g.jcc == Op::X86_JBE ||
                                 g.jcc == Op::X86_JA || g.jcc == Op::X86_JAE;
        if (unsignedJcc && (iv.step < 0 || iv.initConst < 0)) continue;
        // Past the constant the outcome is fixed: the IV moves away from it monotonically.
        // `past` is the first iteration whose value lies beyond it; the count is the first
        // iteration from which every outcome equals the one there.
        const int64_t init = iv.initConst;
        const int64_t past = iv.step > 0 ? std::max<int64_t>(0, g.constant - init + 1)
                                         : std::max<int64_t>(0, init - g.constant + 1);
        if (past > maxPeel + 1) continue;          // fixed too late to peel
        const bool fixedOutcome = guardTakenAt(g, init + past * iv.step);
        int64_t k = past;
        while (k > 0 && guardTakenAt(g, init + (k - 1) * iv.step) == fixedOutcome) --k;
        if (k == 0 || k > maxPeel) continue;       // invariant already, or too many
        g.count = static_cast<int>(k);
        CFG_DEBUG_PRINT("LoopPeel", "%s: loop %s guard %s (iv %s %lld) fixed after %d iteration(s)\n",
                        fname, blockId(L->header).c_str(), blockId(B).c_str(),
                        g.ivIsLhs ? "lhs vs" : "rhs vs", (long long)g.constant, g.count);
        out.push_back(g);
    }
    return out;
}

// Peel iteration `k` of `L` (its IV holds `value`) off the front. On the last peel the
// original loop's guards fold to the outcome they keep from then on.
static bool peelOnce(CFG& cfg, AnalysisManager& am, const LoopInfo* L,
                     const std::vector<PeelGuard>& guards, int64_t value,
                     bool lastPeel, int64_t valueAfter, VRegMinter& minter) {
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";
    LoopCopy lc;
    if (const char* why = planLoopCopy(cfg, L, lc)) {
        CFG_DEBUG_PRINT("LoopPeel", "%s: loop %s NOT peeled -- %s\n",
                        fname, blockId(L->header).c_str(), why);
        return false;
    }
    if (!cloneLoopRegion(cfg, lc, CloneHeader::EntryValues, ".peel", minter, "LoopPeel")) {
        CFG_DEBUG_PRINT("LoopPeel", "%s: loop %s NOT peeled -- the cloner refused the region\n",
                        fname, blockId(L->header).c_str());
        return false;
    }
    BasicBlock* hdr = L->header->irBlock;
    // The preheader enters the copy, and the copy's back edge enters the loop: the copy is
    // the loop's first iteration.
    for (Instruction& in : lc.preheader->irBlock->instructions)
        if (in.targetBlock == hdr) in.targetBlock = lc.cloneHeader;
    for (Instruction& in : lc.cloneLatch->instructions)
        if (in.targetBlock == lc.cloneHeader) in.targetBlock = hdr;
    // So the header's ENTRY edge is now the copy's latch, carrying the copy's next values
    // where the preheader carried the initial ones.
    for (PhiFixup& f : lc.loopFix) {
        if (f.block != hdr) continue;
        VReg next = NO_REG;
        for (auto& e : f.edges)
            if (e.first == lc.latch->irBlock) next = e.second;
        for (auto& e : f.edges)
            if (e.first == lc.preheader->irBlock) {
                e.first = lc.cloneLatch;
                e.second = cfgRemapReg(next, lc.map);
            }
    }
    // Every guard's outcome is known in the copy, and -- after the last peel -- in the loop.
    for (const PeelGuard& g : guards) {
        auto inClone = [&](BasicBlock* b) {
            auto it = lc.irClone.find(b);
            return it == lc.irClone.end() ? b : it->second;
        };
        auto cg = lc.blockMap.find(g.block);
        if (cg != lc.blockMap.end() && cg->second)
            foldGuardToJump(cfg, cg->second, inClone(guardTakenAt(g, value) ? g.taken : g.fall));
        if (lastPeel)
            foldGuardToJump(cfg, g.block->irBlock, guardTakenAt(g, valueAfter) ? g.taken : g.fall);
    }
    mergeLoopCopyExits(cfg, lc, minter, "LoopPeel");
    finishLoopCopy(cfg, am, lc, minter, "LoopPeel");
    CFG_DEBUG_PRINT("LoopPeel", "%s: peeled the iteration with iv=%lld%s\n",
                    fname, (long long)value, lastPeel ? " (last; guards folded in the loop)" : "");
    return true;
}

size_t peelLoopsToEliminateCompares(CFG& cfg, AnalysisManager& am) {
    static const bool on = kLoopPeel.asBool();
    if (!on) return 0;
    static const int maxCount = kLoopPeelMaxCount.asInt();
    static const int threshold = kLoopPeelThreshold.asInt();
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";

    am.getResult<LoopAnalysis>(cfg);
    // Decide every loop first, against one consistent CFG; peel after.
    struct Plan { BasicBlock* header; std::vector<PeelGuard> guards; int count; int64_t init, step; };
    std::vector<Plan> plans;
    {
        const ConstDefIndex constDefs(cfg);
        for (auto& Lp : cfg.loops) {
            LoopInfo* L = Lp.get();
            if (!L->children.empty()) continue;              // innermost only, as LLVM
            const int64_t size = loopInstrCount(L);
            if (size <= 0 || 2 * size > threshold) continue;
            const int maxPeel = static_cast<int>(std::min<int64_t>(maxCount, threshold / size - 1));
            if (maxPeel < 1) continue;
            AffineIV iv;
            if (!analyzeAffineIV(cfg, L, iv, constDefs) || !iv.initIsConst) continue;
            // A unit step continuing only below (above) its bound cannot wrap: monotonic.
            const bool up   = iv.step == 1  && (iv.cmpKind == 0 || iv.cmpKind == 1);
            const bool down = iv.step == -1 && (iv.cmpKind == 2 || iv.cmpKind == 3);
            if (!(up || down) || !iv.boundSignedInt) continue;
            std::vector<PeelGuard> guards = findPeelGuards(cfg, L, iv, constDefs, maxPeel);
            if (guards.empty()) continue;
            int count = 0;
            for (const PeelGuard& g : guards) count = std::max(count, g.count);
            plans.push_back({L->header->irBlock, std::move(guards), count, iv.initConst, iv.step});
        }
    }
    if (plans.empty()) return 0;

    VRegMinter minter(cfg);
    size_t peeled = 0;
    for (const Plan& p : plans) {
        for (int k = 0; k < p.count; ++k) {
            LoopInfo* L = nullptr;
            for (auto& Lp : cfg.loops)
                if (Lp->header && Lp->header->irBlock == p.header) L = Lp.get();
            if (!L) {
                CFG_DEBUG_PRINT("LoopPeel", "%s: loop gone after %d peel(s)\n", fname, k);
                break;
            }
            const bool last = k + 1 == p.count;
            if (!peelOnce(cfg, am, L, p.guards, p.init + k * p.step, last,
                          p.init + p.count * p.step, minter))
                break;
            ++peeled;
        }
    }
    return peeled;
}

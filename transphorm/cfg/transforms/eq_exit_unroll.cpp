#include <transphorm/cfg/transforms/eq_exit_unroll.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>   // VRegSet
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/affine_iv.h>
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/loop_copy.h>
#include <transphorm/cfg/transforms/loop_unroll.h>            // computeUnrollFactor, UnrollInfo
#include <transphorm/cfg/transforms/ssa_pipeline.h>           // computeLiveAcrossCall
#include <transphorm/cfg/vreg_minter.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static const char* const kTag = "EqExitUnroll";

struct EqExitPlan {
    BasicBlock* header = nullptr;
    BasicBlock* exitTest = nullptr;   // the block whose `iv == c` leaves: the counted exit
    bool onPhi = false;   // it tests the phi (top-tested) rather than the stepped value
    VReg init = NO_REG;   // the IV's value on entry
    int64_t c = 0;        // the counted exit leaves on `iv == c`
    int shift = 0;        // log2 |step|
    bool down = false;    // step < 0
    uint8_t width = 0;    // the compare's width, which the step shares
    int U = 0;
};

// The block a `[cmp][jcc][jmp]` tail continues to on `!=`: the Jcc's target for JNE, the
// jump's for JE.
static BasicBlock* notEqualTargetOf(const BasicBlock* b) {
    const InstrVec& ins = b->instructions;
    if (ins.size() < 3) return nullptr;
    const Instruction& jcc = ins[ins.size() - 2];
    const Instruction& jmp = ins.back();
    if (jmp.op != Op::X86_JMP) return nullptr;
    if (jcc.op == Op::X86_JNE) return jcc.targetBlock;
    if (jcc.op == Op::X86_JE) return jmp.targetBlock;
    return nullptr;
}

// nullptr when `L` has the shape, else why not. Query only: every decline is here.
// `defOf`: every virtual register's def, built once for the planning sweep, which edits nothing;
// `lacGpr`: the cost model's live-across-call set, likewise, computed at its first question;
// `mentions`: who names each value, for the copy probe, likewise.
static const char* planEqExit(CFG& cfg, AnalysisManager& am, LoopInfo* L, int kGpr, int kXmm,
                              const std::unordered_map<VReg, const Instruction*>& defOf,
                              std::optional<VRegSet>& lacGpr, std::optional<MentionIndex>& mentions,
                              EqExitPlan& p) {
    if (!L->children.empty()) return "not innermost";
    if (L->backEdgeSources.size() != 1) return "not one latch";
    CFGBlock* H = L->header;
    CFGBlock* latch = L->backEdgeSources[0];
    if (!latch || !latch->irBlock) return "no latch block";
    auto defIn = [&](VReg r) -> const Instruction* {
        auto it = defOf.find(r);
        return it == defOf.end() ? nullptr : it->second;
    };
    auto origin = [&](VReg v) { return InstrAccess::traceSsaCopyOrigin(*cfg.function, v, defIn); };
    std::vector<LoopIV> ivs;
    if (!collectAffineIVs(cfg, L, ivs)) return "no affine IV";
    // The counted exit: a block on every iteration's path (it dominates the latch, so each
    // completed iteration ran it exactly once) leaving on `iv == c`, c a constant, tested
    // on the phi or on the stepped value, with the `[cmp][jcc][jmp]` tail a fold can drop.
    const LoopIV* iv = nullptr;
    EqualityBranch eb;
    CFGBlock* exitTest = nullptr;
    bool onPhi = false;
    for (CFGBlock* B : L->blocks) {
        if (!B->irBlock || !DominanceAnalysis::dominates(B, latch)) continue;
        EqualityBranch cand;
        if (!findEqualityBranch(B, cand) || cand.rhsReg != NO_REG) continue;
        if (L->contains(cand.equalTarget) || !L->contains(cand.notEqualTarget)) continue;
        const InstrVec& ins = B->irBlock->instructions;
        if (ins.size() < 3 || ins[ins.size() - 3].op != Op::CMP_RI || !notEqualTargetOf(B->irBlock))
            continue;
        for (const LoopIV& c : ivs) {
            const bool st = origin(c.stepped) == origin(cand.lhs);
            const bool ph = origin(c.phiResult) == origin(cand.lhs);
            if (!st && !ph) continue;
            iv = &c;
            onPhi = ph;
            break;
        }
        if (iv) { eb = cand; exitTest = B; break; }
    }
    if (!iv) return "no block every iteration runs leaves on iv == constant";
    const uint64_t a = iv->step < 0 ? uint64_t(0) - static_cast<uint64_t>(iv->step)
                                    : static_cast<uint64_t>(iv->step);
    if (a == 0 || (a & (a - 1)) != 0) return "the step is not a power of two";
    if (eb.cmpSize != 4 && eb.cmpSize != 8) return "the compare is not 4 or 8 bytes";
    // The IV must wrap where the test reads it: one add of the phi at the compare's width.
    const Instruction* sd = defIn(origin(iv->stepped));
    if (!sd || (sd->op != Op::ADD_RI && sd->op != Op::SUB_RI) || sd->size != eb.cmpSize ||
        origin(sd->rs1) != origin(iv->phiResult))
        return "the step is not one add of the phi at the compare's width";
    int shift = 0;
    while ((uint64_t(1) << shift) != a) ++shift;
    if (shift >= 8 * eb.cmpSize) return "the step is wider than the IV";
    static const int maxU = kEqExitUnrollFactor.asInt();
    static const int budget = kUnrollCostBudget.asInt();
    const int64_t size = loopInstrCount(L);
    // The unroller's cost model decides whether copies pay at all: a body bound by a
    // recurrence (tre_horner's `x * 5` chain) gains nothing from them and pays the prologue.
    UnrollInfo asked;
    asked.loop = L;
    if (!lacGpr) {
        VRegSet xmm, mask;
        lacGpr.emplace();
        computeLiveAcrossCall(cfg, am, *lacGpr, xmm, mask);
    }
    const int modelU = computeUnrollFactor(cfg, asked, am, kGpr, kXmm, *lacGpr);
    int U = 1;
    while (U * 2 <= maxU && U * 2 <= modelU) U *= 2;
    while (U >= 2 && size * (U + 1) > budget) U /= 2;
    if (modelU < 2) return "the unroll cost model declines it";
    if (U < 2) return "the copies exceed unroll-cost-budget";
    LoopCopy probe;
    if (!mentions) mentions.emplace(cfg);
    if (const char* why = planLoopCopyIndexed(cfg, L, probe, *mentions)) return why;
    p.header = H->irBlock;
    p.exitTest = exitTest->irBlock;
    p.onPhi = onPhi;
    p.init = iv->init;
    p.c = eb.rhsConst;
    p.shift = shift;
    p.down = iv->step < 0;
    p.width = eb.cmpSize;
    p.U = U;
    return nullptr;
}

// The prologue P (a copy of the loop counting its iterations) ahead of the loop, and the
// guard computing how many it runs.
static bool buildPrologue(CFG& cfg, AnalysisManager& am, LoopInfo* L, const EqExitPlan& p,
                          VRegMinter& minter) {
    const char* fname = cfg.function->name.c_str();
    LoopCopy lc;
    if (const char* why = planLoopCopy(cfg, L, lc)) {
        CFG_DEBUG_PRINT(kTag, "%s: loop %s NOT unrolled -- %s\n", fname, blockId(L->header).c_str(), why);
        return false;
    }
    BasicBlock* hdr = L->header->irBlock;
    BasicBlock* pre = lc.preheader->irBlock;
    // The original header's phis, read before anything moves.
    struct HeaderPhi { VReg rd, entry, back; };
    std::vector<HeaderPhi> hphis;
    for (const Instruction& in : hdr->instructions) {
        if (in.op != OpRegistry::PHI) break;
        hphis.push_back({ in.rd, in.callArgs[lc.preheaderIdx], in.callArgs[lc.latchIdx] });
    }
    if (!cloneLoopRegion(cfg, lc, CloneHeader::FreshPhis, ".eqpro", minter, kTag)) {
        CFG_DEBUG_PRINT(kTag, "%s: loop %s NOT unrolled -- the cloner refused the region\n",
                        fname, blockId(L->header).c_str());
        return false;
    }
    BasicBlock* pHdr = lc.cloneHeader;
    BasicBlock* pLatch = lc.cloneLatch;
    const uint8_t w = p.width;
    NewCfgBlock G = cfgMakeBlock(cfg, "eqexit.guard");
    NewCfgBlock PC = cfgMakeBlock(cfg, "eqexit.count");
    NewCfgBlock RP = cfgMakeBlock(cfg, "eqexit.ring.pre");
    for (Instruction& in : pre->instructions)
        if (in.targetBlock == hdr) in.targetBlock = G.ir;

    // guard: r = ((init - c) >>u shift) & (U-1), or (c - init) for an upward step.
    InstrVec& g = G.ir->instructions;
    auto at = [w](Instruction in) { in.size = w; return in; };
    VReg t = minter.mint(w, false);
    g.push_back(at(Instr::sub_ri(t, p.init, p.c)));
    if (!p.down) {
        const VReg neg = minter.mint(w, false);
        g.push_back(at(Instr::neg_r(neg, t)));
        t = neg;
    }
    if (p.shift) {
        const VReg sh = minter.mint(w, false);
        g.push_back(at(Instr::shr_ri(sh, t, static_cast<uint8_t>(p.shift))));
        t = sh;
    }
    // A test of the phi fires one iteration after a test of the stepped value would.
    if (p.onPhi) {
        const VReg inc = minter.mint(w, false);
        g.push_back(at(Instr::add_ri(inc, t, 1)));
        t = inc;
    }
    const VReg r = minter.mint(w, false);
    g.push_back(at(Instr::and_ri(r, t, p.U - 1)));
    const VReg k0 = minter.mint(w, false);
    g.push_back(at(Instr::mov_ri(k0, 0)));
    g.push_back(at(Instr::cmp_ri(r, 0)));
    Instruction toRing{ Op::X86_JE };
    toRing.targetBlock = RP.ir;
    g.push_back(toRing);
    g.push_back(Instr::jmp(pHdr));

    // P's header: fresh phis for the original's, and the counter k.
    InstrVec pPhis;
    for (const HeaderPhi& h : hphis) pPhis.push_back(Instr::phi(lc.map.at(h.rd), {}));
    const VReg k = minter.mint(w, false);
    pPhis.push_back(Instr::phi(k, {}));
    pHdr->instructions.insert(pHdr->instructions.begin(), pPhis.begin(), pPhis.end());
    const VReg k1 = minter.mint(w, false);
    for (size_t i = 0; i < hphis.size(); ++i)
        addPhiFixup(lc.fixups, pHdr, static_cast<int>(i), "eqexit-prologue-header",
                    { { G.ir, hphis[i].entry }, { PC.ir, cfgRemapReg(hphis[i].back, lc.map) } });
    addPhiFixup(lc.fixups, pHdr, static_cast<int>(hphis.size()), "eqexit-prologue-counter",
                { { G.ir, k0 }, { PC.ir, k1 } });

    // P continues through the counter, which leaves for the ring after r iterations.
    for (Instruction& in : pLatch->instructions)
        if (in.targetBlock == pHdr) in.targetBlock = PC.ir;
    InstrVec& pc = PC.ir->instructions;
    pc.push_back(at(Instr::add_ri(k1, k, 1)));
    pc.push_back(at(Instr::cmp_rr(k1, r)));
    Instruction leave{ Op::X86_JE };
    leave.targetBlock = RP.ir;
    pc.push_back(leave);
    pc.push_back(Instr::jmp(pHdr));

    // ring.pre: the header's values from the guard (none run) or from P (r run).
    std::unordered_map<VReg, VReg> ringEntry;
    for (const HeaderPhi& h : hphis) {
        const VReg v = minter.mintLike(h.rd);
        ringEntry[h.rd] = v;
        RP.ir->instructions.push_back(Instr::phi(v, {}));
    }
    for (size_t i = 0; i < hphis.size(); ++i)
        addPhiFixup(lc.fixups, RP.ir, static_cast<int>(i), "eqexit-ring-entry",
                    { { G.ir, hphis[i].entry }, { PC.ir, cfgRemapReg(hphis[i].back, lc.map) } });
    RP.ir->instructions.push_back(Instr::jmp(hdr));
    // So the loop is entered from ring.pre, with ring.pre's values.
    for (PhiFixup& f : lc.loopFix) {
        if (f.block != hdr) continue;
        const VReg rd = hdr->instructions[static_cast<size_t>(f.idx)].rd;
        for (auto& e : f.edges)
            if (e.first == pre) {
                e.first = RP.ir;
                e.second = ringEntry.at(rd);
            }
    }
    mergeLoopCopyExits(cfg, lc, minter, kTag);
    finishLoopCopy(cfg, am, lc, minter, kTag);
    CFG_DEBUG_PRINT(kTag, "%s: loop %s: prologue of ((%s) >>u %d) & %d iterations\n", fname,
                    hdr->label.c_str(), p.down ? "init - c" : "c - init", p.shift, p.U - 1);
    return true;
}

// Double the loop on its back edge: a copy of the whole body runs after the latch, and the
// counted exit's test that was live (`liveExit`, the one copy still testing it) falls
// through; the copy's version of it is the live one from now on.
static bool doubleRing(CFG& cfg, AnalysisManager& am, LoopInfo* L, BasicBlock*& liveExit,
                       VRegMinter& minter) {
    const char* fname = cfg.function->name.c_str();
    LoopCopy lc;
    if (const char* why = cloneOnBackEdge(cfg, L, lc, minter, ".eqring", kTag)) {
        CFG_DEBUG_PRINT(kTag, "%s: loop %s ring NOT doubled -- %s\n", fname, blockId(L->header).c_str(), why);
        return false;
    }
    // Read after the retarget: a latch's continue edge now enters the copy.
    BasicBlock* cont = notEqualTargetOf(liveExit);
    auto cl = lc.irClone.find(liveExit);
    if (!cont || cl == lc.irClone.end())
        throw std::logic_error(std::string("eq-exit-unroll: ") + fname +
                               ": the counted exit's test lost its shape or its copy");
    BasicBlock* nextLive = cl->second;
    foldGuardToJump(cfg, liveExit, cont);
    liveExit = nextLive;
    mergeLoopCopyExits(cfg, lc, minter, kTag);
    finishLoopCopy(cfg, am, lc, minter, kTag);
    return true;
}

size_t unrollEqualityExitLoops(CFG& cfg, AnalysisManager& am, int kGpr, int kXmm) {
    static const bool on = kEqExitUnroll.asBool();
    if (!on || !cfg.function) return 0;
    const char* fname = cfg.function->name.c_str();
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    std::vector<EqExitPlan> plans;
    std::unordered_map<VReg, const Instruction*> defOf;
    if (!cfg.loops.empty()) {
        for (auto& bp : cfg.blocks) {
            if (!bp->reachable || !bp->irBlock) continue;
            for (const Instruction& in : bp->irBlock->instructions) {
                const VReg d = InstrAccess::getDef(in);
                if (x64::isVirtualReg(d)) defOf[d] = &in;
            }
        }
    }
    std::optional<VRegSet> lacGpr;
    std::optional<MentionIndex> mentions;
    for (auto& Lp : cfg.loops) {
        EqExitPlan p;
        if (const char* why = planEqExit(cfg, am, Lp.get(), kGpr, kXmm, defOf, lacGpr, mentions, p)) {
            CFG_DEBUG_PRINT(kTag, "%s: loop %s declined -- %s\n", fname, blockId(Lp->header).c_str(), why);
            continue;
        }
        CFG_DEBUG_PRINT(kTag, "%s: loop %s: latch leaves on iv' == %lld, step %s2^%d, width %d, U=%d\n",
                        fname, blockId(Lp->header).c_str(), (long long)p.c, p.down ? "-" : "+",
                        p.shift, (int)p.width, p.U);
        plans.push_back(p);
    }
    if (plans.empty()) return 0;
    VRegMinter minter(cfg);
    size_t done = 0;
    for (const EqExitPlan& p : plans) {
        LoopInfo* L = loopWithHeader(cfg, p.header);
        if (!L || !buildPrologue(cfg, am, L, p, minter)) continue;
        // A ring short of U copies is still exact: U' | U, so r = N mod U still puts the
        // counted exit in the last copy.
        int copies = 1;
        BasicBlock* liveExit = p.exitTest;
        while (copies < p.U) {
            L = loopWithHeader(cfg, p.header);
            if (!L) throw std::logic_error(std::string("eq-exit-unroll: ") + fname +
                                           ": the loop is gone after its prologue");
            if (!doubleRing(cfg, am, L, liveExit, minter)) break;
            copies *= 2;
        }
        CFG_DEBUG_PRINT(kTag, "%s: loop %s unrolled: %d copies\n", fname, p.header->label.c_str(), copies);
        ++done;
    }
    return done;
}

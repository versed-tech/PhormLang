#include <transphorm/cfg/transforms/induction_rebase.h>

#include <inphorm/ir_ops.h>     // opToString
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/phorm_flags.h>   // kInductionRebase

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/register_pressure.h>   // loopPeakPressure
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_access.h>                   // flagsDeadAfter
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // buildDefInstrMap / buildDefBlockMap
#include <transphorm/cfg/transforms/ssa_pipeline.h>      // xmmPressureBudget
#include <transphorm/cfg/vreg_minter.h>

#include <climits>
#include <memory>
#include <vector>

std::vector<DependencyRunner> InductionRebase::dependencies() {
    return { CFG2_ANALYSIS_DEP(LoopAnalysis), CFG2_ANALYSIS_DEP(DominanceAnalysis) };
}

// One copy of the induction: where it is, and which operand reads the copy before it.
struct InductionLink { CFGBlock* block; size_t idx; bool chainInRs1; };

// An induction to rebase: its header phi and its copies in order from the phi, all the
// same add of the same step -- an invariant XMM register, or an immediate.
struct InductionChain {
    VReg phi = NO_REG;
    Op op = Op::NUM_OPS;
    uint8_t size = 0;
    bool vector = false;
    VReg step = NO_REG;        // vector: the step register
    int64_t imm = 0;           // scalar: the step immediate
    std::vector<InductionLink> links;
};

// The exact integer add a copy may be: a packed one of an invariant register, or a
// scalar one of an immediate.
static bool isVectorIntAdd(Op op) { return op == Op::VPADDD_RR || op == Op::VPADDQ_RR; }

static bool findInduction(const CFG& cfg, LoopInfo* L, const DefInstrMap& defIns,
                          const DefBlockMap& defBlk, VReg phi, VReg latchIn,
                          InductionChain& out, const char*& why) {
    const Function& fn = *cfg.function;
    CFGBlock* latch = L->backEdgeSources.front();
    auto invariant = [&](VReg r) {
        auto it = defBlk.find(r);
        return it == defBlk.end() || !L->contains(it->second);
    };
    out.phi = phi;
    std::vector<InductionLink> rev;   // from the latch back toward the phi
    VReg v = latchIn;
    for (int guard = 0; guard < 4096 && v != phi; ++guard) {
        const Instruction* d = defInstrOf(defIns, v);
        auto db = defBlk.find(v);
        if (!d || db == defBlk.end() || !L->contains(db->second)) { why = "a copy defined outside the loop"; return false; }
        if (const VReg src = InstrAccess::valueCopySource(fn, *d); src != NO_REG) { v = src; continue; }
        CFGBlock* B = db->second;
        const auto& ins = B->irBlock->instructions;
        const size_t idx = static_cast<size_t>(d - ins.data());
        if (idx >= ins.size()) { why = "a def outside its block's instructions"; return false; }
        InductionLink link{B, idx, true};
        VReg prev = NO_REG;
        if (isVectorIntAdd(d->op)) {
            // A masked add steps only the lanes its mask selects (a predicated count's
            // `c += x < y ? 3 : 0`, `vpaddd acc{k}, acc, 3`): no induction, and rebasing copy
            // k to `phi + k*step` under copy k's mask alone drops every earlier copy's lanes.
            if (d->mask != NO_REG) { why = "a masked add (it steps only its mask's lanes)"; return false; }
            const bool inv1 = invariant(d->rs1), inv2 = invariant(d->rs2);
            if (inv1 == inv2) { why = "a vector add without exactly one invariant operand"; return false; }
            link.chainInRs1 = !inv1;
            prev = inv1 ? d->rs2 : d->rs1;
            const VReg s = ssaCopyOrigin(fn, inv1 ? d->rs1 : d->rs2, defIns);
            if (rev.empty()) { out.op = d->op; out.size = d->size; out.vector = true; out.step = s; }
            else if (!out.vector || d->op != out.op || d->size != out.size || s != out.step) {
                why = "copies of different steps"; return false;
            }
        } else if (d->op == Op::ADD_RI && !d->isRdFP() && x64::isVirtualReg(d->rs1)) {
            prev = d->rs1;
            if (rev.empty()) { out.op = d->op; out.size = d->size; out.vector = false; out.imm = d->imm; }
            else if (out.vector || d->size != out.size || d->imm != out.imm) {
                why = "copies of different steps"; return false;
            }
            // The rebased add computes the same value from a different operand: its flags differ.
            if (!flagsDeadAfter(*B, idx, fn)) { why = "a copy's flags are read"; return false; }
        } else {
            why = "a copy is not an integer add of an invariant step"; return false;
        }
        if (!DominanceAnalysis::dominates(B, latch)) { why = "a copy does not run on every iteration"; return false; }
        rev.push_back(link);
        v = prev;
    }
    if (v != phi) { why = "the chain does not reach the phi"; return false; }
    if (rev.size() < 2) { why = "a single copy (nothing to rebase)"; return false; }
    out.links.assign(rev.rbegin(), rev.rend());
    // A scalar copy's multiple must still be an immediate: k*step within imm32.
    if (!out.vector) {
        const int64_t far = out.imm * static_cast<int64_t>(out.links.size());   // imm is imm32
        if (far > INT32_MAX || far < INT32_MIN) {
            why = "a multiple of the step leaves imm32"; return false;
        }
    }
    return true;
}

bool InductionRebase::run(CFG& cfg, AnalysisManager& am) {
    static const bool on = kInductionRebase.asBool();
    if (!on || !cfg.function) return false;
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    const char* fnName = cfg.function->name.c_str();
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    const DefBlockMap defBlk = buildDefBlockMap(cfg);

    struct LoopPlan { LoopInfo* L; CFGBlock* pre; std::vector<InductionChain> chains; };
    std::vector<LoopPlan> plans;
    std::shared_ptr<SsaLivenessResult> live;
    const RegionalLivenessResult* regional = nullptr;
    const int budgetX = static_cast<int>(xmmPressureBudget());
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!innermostSingleLatchSelected(L, onlyHeaders, skipHeaders)) continue;
        CFGBlock* H = L->header;
        CFGBlock* pre = nullptr;
        int preds = 0;
        for (CFGBlock* p : H->predecessors)
            if (!L->contains(p)) { pre = p; ++preds; }
        if (preds != 1 || !pre->irBlock) continue;
        const int latchSlot = cfgPredSlot(H, L->backEdgeSources.front());
        if (latchSlot < 0) continue;
        LoopPlan plan{L, pre, {}};
        const size_t nPhis = cfgAfterPhis(*H->irBlock);
        for (size_t p = 0; p < nPhis; ++p) {
            const Instruction& phi = H->irBlock->instructions[p];
            if (phi.callArgs.size() != H->predecessors.size() || !x64::isVirtualReg(phi.rd)) continue;
            InductionChain c;
            const char* why = "";
            if (findInduction(cfg, L, defIns, defBlk, phi.rd, phi.callArgs[latchSlot], c, why))
                plan.chains.push_back(std::move(c));
            else if (why[0])
                CFG_DEBUG_PRINT("InductionRebase", "%s %s phi v%d: kept -- %s\n",
                                fnName, blockId(H).c_str(), static_cast<int>(phi.rd.num()), why);
        }
        if (plan.chains.empty()) continue;
        // A vector step's multiples 2s..Us are new XMM values live across the loop.
        bool anyVector = false;
        for (const InductionChain& c : plan.chains) anyVector = anyVector || c.vector;
        if (anyVector) {
            if (!live) {
                live = am.getResult<SsaLivenessAnalysis>(cfg);
                if (!live) return false;
                regional = live->regionalIfEnabled(cfg, am);
            }
            int peakX = static_cast<int>(loopPeakPressure(cfg, L->blocks, live.get(), regional, true, false).peakXmm);
            for (auto it = plan.chains.begin(); it != plan.chains.end(); ) {
                const int extra = it->vector ? static_cast<int>(it->links.size()) - 1 : 0;
                if (peakX + extra > budgetX) {
                    CFG_DEBUG_PRINT("InductionRebase", "%s %s phi v%d: kept -- %d more XMM values over "
                                    "the peak %d/%d\n", fnName, blockId(H).c_str(), static_cast<int>(it->phi.num()),
                                    extra, peakX, budgetX);
                    it = plan.chains.erase(it);
                    continue;
                }
                peakX += extra;
                ++it;
            }
        }
        if (!plan.chains.empty()) plans.push_back(std::move(plan));
    }
    if (plans.empty()) return false;

    VRegMinter minter(cfg);
    for (LoopPlan& lp : plans) {
        auto& preIns = lp.pre->irBlock->instructions;
        for (InductionChain& c : lp.chains) {
            const size_t U = c.links.size();
            // Copy k (1-based) adds k steps to the phi: K1 is the step itself, Kk = K(k-1) + step.
            std::vector<VReg> mult(U + 1, NO_REG);
            if (c.vector) {
                mult[1] = c.step;
                InstrVec seed;
                for (size_t k = 2; k <= U; ++k) {
                    Instruction a{c.op};
                    a.rd = minter.mintLike(c.step);
                    a.rs1 = mult[k - 1];
                    a.rs2 = c.step;
                    a.size = c.size;
                    mult[k] = a.rd;
                    seed.push_back(a);
                }
                preIns.insert(preIns.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(preIns)),
                              seed.begin(), seed.end());
            }
            for (size_t k = 1; k <= U; ++k) {
                const InductionLink& l = c.links[k - 1];
                Instruction& in = l.block->irBlock->instructions[l.idx];
                if (c.vector) {
                    (l.chainInRs1 ? in.rs1 : in.rs2) = c.phi;
                    (l.chainInRs1 ? in.rs2 : in.rs1) = mult[k];
                } else {
                    in.rs1 = c.phi;
                    in.imm = c.imm * static_cast<int64_t>(k);
                }
            }
            CFG_DEBUG_PRINT("InductionRebase", "%s %s phi v%d: %zu copies of %s rebased onto the phi\n",
                            fnName, blockId(lp.L->header).c_str(), static_cast<int>(c.phi.num()), U,
                            opToString(c.op));
        }
    }
    return true;
}

#include <transphorm/cfg/transforms/parallel_accumulators.h>

#include <inphorm/ir_ops.h>     // opToString
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kParallelAccumulators

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>       // the blocks reading a latch value
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/register_pressure.h>   // loopPeakPressure
#include <transphorm/cfg/analyses/scev.h>                // a recurrence keeps its closed form
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg_access.h>                   // flagsDeadAfter
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/loop_deletion.h>     // closedAccumulatorOnExit: what the exit-value rewrite takes
#include <transphorm/cfg/transforms/loop_invariance.h>   // innermostSingleLatchSelected
#include <transphorm/cfg/transforms/ssa_pipeline.h>      // allocatableGprCount
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

std::vector<DependencyRunner> ParallelAccumulators::dependencies() {
    return { CFG2_ANALYSIS_DEP(LoopAnalysis), CFG2_ANALYSIS_DEP(DominanceAnalysis) };
}

// The identity of an integer operation that reassociates EXACTLY under wrap (and
// commutes), or false: `+ ^ | & *`.
static bool reassociableIdentity(Op op, int64_t& identity) {
    switch (op) {
        case Op::ADD_RR: case Op::OR_RR: case Op::XOR_RR: identity = 0;  return true;
        case Op::AND_RR:  identity = -1; return true;
        case Op::IMUL_RR: identity = 1;  return true;
        default: return false;
    }
}

// An FP add or subtract an accumulator may be split over under `fp-reassociate`: its
// element, whether it is packed, and the add the partial sums are combined with (each
// subtracting partial is `-0.0 - its share`, so they ADD). False for anything else.
// The vector loop's INTEGER sums (VPADDD / VPADDQ, VPSUBD / VPSUBQ) live in XMM
// registers too, and reassociate EXACTLY (wrapping adds associate): identity 0, no
// fp-reassociate needed -- `exact`. So do its products (VPMULLD, the VPMULQ_RR pseudo),
// whose identity is 1 in every lane (`one`), dword lanes unless `f64`.
struct FpReduceOp { bool sub, f64, packed; Op combine; bool exact; bool one; };
static bool fpReassociable(Op op, FpReduceOp& r) {
    switch (op) {
        case Op::ADDSD_RR:  r = {false, true,  false, Op::ADDSD_RR,  false, false}; return true;
        case Op::ADDSS_RR:  r = {false, false, false, Op::ADDSS_RR,  false, false}; return true;
        case Op::SUBSD_RR:  r = {true,  true,  false, Op::ADDSD_RR,  false, false}; return true;
        case Op::SUBSS_RR:  r = {true,  false, false, Op::ADDSS_RR,  false, false}; return true;
        case Op::VADDPD_RR: r = {false, true,  true,  Op::VADDPD_RR, false, false}; return true;
        case Op::VADDPS_RR: r = {false, false, true,  Op::VADDPS_RR, false, false}; return true;
        case Op::VSUBPD_RR: r = {true,  true,  true,  Op::VADDPD_RR, false, false}; return true;
        case Op::VSUBPS_RR: r = {true,  false, true,  Op::VADDPS_RR, false, false}; return true;
        case Op::VPADDD_RR: r = {false, true,  true,  Op::VPADDD_RR, true,  false}; return true;
        case Op::VPADDQ_RR: r = {false, true,  true,  Op::VPADDQ_RR, true,  false}; return true;
        case Op::VPSUBD_RR: r = {true,  true,  true,  Op::VPADDD_RR, true,  false}; return true;
        case Op::VPSUBQ_RR: r = {true,  true,  true,  Op::VPADDQ_RR, true,  false}; return true;
        case Op::VPMULLD_RR: r = {false, false, true, Op::VPMULLD_RR, true, true}; return true;
        case Op::VPMULQ_RR:  r = {false, true,  true, Op::VPMULQ_RR,  true, true}; return true;
        default: return false;
    }
}

struct UseSite { CFGBlock* block; size_t idx; };

// One accumulator to split: its header phi, the op, and the chain of updates from the
// phi to the value the latch feeds back -- links[0] reads the phi, the last defines it.
struct AccChain {
    VReg phi = NO_REG;
    VReg latchIn = NO_REG;
    Op op = Op::NUM_OPS;
    uint8_t size = 0;
    int64_t identity = 0;
    bool fp = false;          // an FP sum (fp-reassociate): identity -0.0, combined by fpOp.combine
    FpReduceOp fpOp{};
    int parallel = 1;
    std::vector<UseSite> links;
    std::vector<VReg> reads;   // per link: the chain value it reads (maybe a copy of the last)
};

// Every use of every value, by site. A phi's use is its block (the edge does not matter
// here: a chain value read by any phi other than the accumulator's own is refused).
using UseMap = std::unordered_map<VReg, std::vector<UseSite>>;

static UseMap buildUses(CFG& cfg) {
    UseMap uses;
    VRegList us;
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        const auto& ins = bp->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            us.clear();
            InstrAccess::getAllUses(ins[i], us);
            // One site per value: getAllUses reports an XMM operand through both of its
            // readers (getUses and getXmmUses), which counted an FP update as two readers.
            std::sort(us.begin(), us.end());
            us.erase(std::unique(us.begin(), us.end()), us.end());
            for (VReg u : us)
                if (x64::isVirtualReg(u)) uses[u].push_back({bp.get(), i});
        }
    }
    return uses;
}

// The update chain of header phi `phiIdx`, or false (with the reason in `why`). Each link
// must be the ONLY reader of the value before it -- gcc's "referenced in exactly one insn"
// -- so the copies can be re-pointed at another accumulator without anything else seeing
// a different value, and its flags must be dead, since the re-pointed op computes a
// different partial value.
static bool findChain(const CFG& cfg, LoopInfo* L, CFGBlock* exiting, const UseMap& uses,
                      size_t phiIdx, int latchSlot, AccChain& out, const char*& why) {
    CFGBlock* H = L->header;
    const Instruction& phi = H->irBlock->instructions[phiIdx];
    if (phi.callArgs.size() != H->predecessors.size()) { why = "phi arity"; return false; }
    out.phi = phi.rd;
    out.latchIn = phi.callArgs[latchSlot];
    if (!x64::isVirtualReg(out.phi) || !x64::isVirtualReg(out.latchIn)) { why = "not virtual"; return false; }
    out.fp = InstrAccess::isXmmVirtual(out.phi, cfg.function);   // an XMM sum: FP, or a packed integer
    auto usesOf = [&](VReg v) -> const std::vector<UseSite>& {
        static const std::vector<UseSite> none;
        auto it = uses.find(v);
        return it == uses.end() ? none : it->second;
    };
    VReg v = out.phi;
    for (int guard = 0; guard < 4096; ++guard) {
        const auto& us = usesOf(v);
        if (us.size() != 1) {
            if (cfgDebugActive())
                for (const UseSite& s : us)
                    CFG_DEBUG_PRINT("ParallelAcc", "  chain value v%d of phi v%d read in %s: %s\n",
                                    static_cast<int>(v.num()), static_cast<int>(out.phi.num()), blockId(s.block).c_str(),
                                    renderInstr(s.block->irBlock->instructions[s.idx]).c_str());
            why = "a chain value has other readers";
            return false;
        }
        const UseSite site = us.front();
        if (!L->contains(site.block)) { why = "a chain value is read outside the loop"; return false; }
        const Instruction& in = site.block->irBlock->instructions[site.idx];
        // A value copy between two updates (`mov v48, v44` ahead of the add) is the same
        // value under another name: follow it. The update after it reads the copy, and is
        // re-pointed at its accumulator directly, which leaves the copy dead.
        if (InstrAccess::valueCopySource(*cfg.function, in) == v) {
            v = in.rd;
            if (v == out.latchIn) break;
            continue;
        }
        int64_t identity = 0;
        FpReduceOp fo{};
        if (out.fp) {
            if (!fpReassociable(in.op, fo)) { why = "an XMM update is not an add, subtract or integer multiply"; return false; }
            if (!fo.exact && !kFpReassociate.asBool()) { why = "FP accumulator (fp-reassociate off)"; return false; }
            if (fo.sub && (in.rs1 != v || in.rs2 == v)) { why = "a subtract whose minuend is not the sum"; return false; }
        } else if (!reassociableIdentity(in.op, identity)) {
            why = "an update is not + ^ | & *"; return false;
        }
        if (out.links.empty()) {
            out.op = in.op; out.size = in.size; out.identity = identity; out.fpOp = fo;
        } else if (in.op != out.op || in.size != out.size) {
            why = "mixed ops or widths"; return false;
        }
        if ((in.rs1 == v) == (in.rs2 == v)) { why = "the value is not exactly one operand"; return false; }
        if (!DominanceAnalysis::dominates(site.block, exiting) ||
            !DominanceAnalysis::dominates(site.block, L->backEdgeSources.front())) {
            why = "an update does not run on every iteration"; return false;
        }
        if (!flagsDeadAfter(*site.block, site.idx, *cfg.function)) { why = "an update's flags are read"; return false; }
        out.links.push_back(site);
        out.reads.push_back(v);
        v = in.rd;
        if (v == out.latchIn) break;
    }
    if (v != out.latchIn) { why = "the chain does not reach the latch input"; return false; }
    // The value the loop hands back: read by the accumulator phi (its latch edge) and
    // otherwise only OUTSIDE the loop, where the combined value replaces it.
    for (const UseSite& s : usesOf(out.latchIn)) {
        if (!L->contains(s.block)) continue;
        if (s.block == H && s.idx == phiIdx) continue;
        why = "the latch value is read inside the loop"; return false;
    }
    if (out.links.size() < 2) { why = "a single update (nothing to split)"; return false; }
    return true;
}

// One loop to split: its shape, the accumulators chosen, and what the rewrite fills in.
struct AccLoopPlan {
    LoopInfo* L = nullptr;
    CFGBlock* pre = nullptr;
    CFGBlock* exiting = nullptr;
    CFGBlock* exitTo = nullptr;
    std::vector<AccChain> chains;
    CFGBlock* combine = nullptr;                  // set by the rewrite
    std::unordered_map<VReg, VReg> rename;        // latch value -> combined value
};

// A header phi the rewrite adds for an extra accumulator.
struct AccNewPhi { CFGBlock* H = nullptr; VReg rd = NO_REG; CFGBlock* pre = nullptr; VReg init = NO_REG; CFGBlock* latch = nullptr; VReg back = NO_REG; };

// The loops worth splitting and, per loop, the accumulators that fit the register budget.
// False when SSA liveness is unavailable (the whole pass then changes nothing).
bool planAccumulatorLoops(CFG& cfg, AnalysisManager& am,
                          const std::unordered_set<const BasicBlock*>* onlyHeaders,
                          const std::unordered_set<const BasicBlock*>* skipHeaders,
                          int want, int wantFp, const char* fnName,
                          std::vector<AccLoopPlan>& plans) {
    Function* fn = cfg.function;
    const int budget = static_cast<int>(allocatableGprCount(fn && fn->useRspAddressing));
    const UseMap uses = buildUses(cfg);
    std::shared_ptr<SsaLivenessResult> live;
    std::shared_ptr<ScalarEvolution> sev;
    const RegionalLivenessResult* regional = nullptr;
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!innermostSingleLatchSelected(L, onlyHeaders, skipHeaders)) continue;
        CFGBlock* H = L->header;
        CFGBlock* latch = L->backEdgeSources.front();
        CFGBlock* pre = nullptr;
        int preds = 0;
        for (CFGBlock* p : H->predecessors)
            if (!L->contains(p)) { pre = p; ++preds; }
        if (preds != 1 || !pre->irBlock) continue;
        CFGBlock* exiting = nullptr;
        CFGBlock* exitTo = nullptr;
        int exits = 0;
        for (CFGBlock* B : L->blocks)
            for (CFGBlock* S : B->successors)
                if (!L->contains(S)) { exiting = B; exitTo = S; ++exits; }
        if (exits != 1) continue;
        const int latchSlot = cfgPredSlot(H, latch);
        if (latchSlot < 0) continue;
        AccLoopPlan plan{L, pre, exiting, exitTo, {}, nullptr, {}};
        const size_t nPhis = cfgAfterPhis(*H->irBlock);
        for (size_t p = 0; p < nPhis; ++p) {
            AccChain c;
            const char* why = "";
            if (findChain(cfg, L, exiting, uses, p, latchSlot, c, why)) {
                // An accumulator with a closed-form exit value (`acc += s + k`, s
                // constant, k the IV: nested_ct's outer loop once its inner nest is
                // unrolled) is replaced by that formula and its loop deleted
                // (closeComputableLoops, which runs after this pass). Split, it is
                // two half-accumulators and an exit-edge combine, and the exit-value
                // rewrite no longer recognises it. The question asked is the
                // rewrite's own (closedAccumulatorOnExit), under the rewrite's gate.
                // A reduction over loaded data has no closed form and still splits.
                static const bool loopDeleteOn = kLoopDelete.asBool();
                if (!sev) sev = am.getResult<ScalarEvolutionAnalysis>(cfg);
                VReg carried = NO_REG;
                const char* notClosed = nullptr;
                const Scev* closed = loopDeleteOn
                    ? closedAccumulatorOnExit(*sev, L, H->irBlock->instructions[p], exiting,
                                              /*enteredOnly=*/true, carried, notClosed)
                    : nullptr;
                if (closed) {
                    CFG_DEBUG_PRINT("ParallelAcc", "%s %s phi[%zu]: serial -- its exit value "
                                    "has a closed form, %s\n", fnName, blockId(H).c_str(), p,
                                    sev->str(closed).c_str());
                    continue;
                }
                plan.chains.push_back(std::move(c));
            } else if (why[0] && cfgDebugActive()) {
                CFG_DEBUG_PRINT("ParallelAcc", "%s %s phi[%zu]: serial -- %s\n",
                                fnName, blockId(H).c_str(), p, why);
            }
        }
        if (plan.chains.empty()) continue;
        // P-1 more GPRs live across the loop per split accumulator, against the
        // allocator's budget at the loop's peak (transit values discounted, as the
        // other pre-allocation gates do).
        if (!live) {
            live = am.getResult<SsaLivenessAnalysis>(cfg);
            if (!live) return false;
            regional = live->regionalIfEnabled(cfg, am);
        }
        // An FP sum's accumulators are XMM registers: its own file and budget.
        const PressureResult pr = loopPeakPressure(cfg, L->blocks, live.get(), regional, true, false);
        int peakG = static_cast<int>(pr.peakGpr), peakX = static_cast<int>(pr.peakXmm);
        const int budgetX = static_cast<int>(xmmPressureBudget());
        for (AccChain& c : plan.chains) {
            int& peak = c.fp ? peakX : peakG;
            const int cap = c.fp ? budgetX : budget;
            // An FP add's latency wants more chains than an integer add's (packed integer sums too);
            // so does a vector product's (tre_fact: 4 -> 8 chains, -7.8%).
            const int count = c.fp && (!c.fpOp.exact || c.fpOp.one) ? wantFp : want;
            int P = std::min<int>(count, static_cast<int>(c.links.size()));
            while (P > 1 && peak + (P - 1) > cap) --P;
            c.parallel = P;
            peak += P - 1;
            CFG_DEBUG_PRINT("ParallelAcc", "%s %s v%d: %zu updates, op %s, %s peak %d/%d -> "
                            "%d accumulator(s); scev %s\n", fnName, blockId(H).c_str(),
                            static_cast<int>(c.phi.num()), c.links.size(), opToString(c.op),
                            c.fp ? "XMM" : "GPR", peak, cap, P, sev->str(sev->getSCEV(c.phi)).c_str());
        }
        plan.chains.erase(std::remove_if(plan.chains.begin(), plan.chains.end(),
                                         [](const AccChain& c) { return c.parallel < 2; }),
                          plan.chains.end());
        if (!plan.chains.empty()) plans.push_back(std::move(plan));
    }
    return true;
}

// The preheader code that gives extra accumulator `init` its starting value.
InstrVec accumulatorSeed(VRegMinter& minter, const AccChain& c, VReg init) {
    InstrVec seed;
    if (!c.fp) {
        seed.push_back(Instr::mov_ri(init, c.identity));
    } else {
        // -0.0, the FP add identity (x + -0.0 is x, +0.0 included), by its bits;
        // 0 for a packed integer sum, 1 for a product.
        const bool f64 = c.fpOp.f64;
        const VReg bits = minter.mint(8, false);
        seed.push_back(Instr::mov_ri(bits, c.fpOp.one     ? 1
                                           : c.fpOp.exact ? 0
                                           : f64          ? INT64_MIN
                                                          : int64_t(0x80000000)));
        const VReg lane = c.fpOp.packed ? minter.mintVector(16) : init;
        Instruction mv{c.fpOp.packed ? (f64 ? Op::VMOVQ_XR : Op::VMOVD_XR)
                                     : (f64 ? Op::MOVQ_XR : Op::MOVD_XR)};
        mv.rd = lane;
        mv.rs1 = bits;
        mv.size = f64 ? 8 : 4;
        seed.push_back(mv);
        if (c.fpOp.packed) {
            Instruction b{f64 ? Op::VBROADCASTSD_RR : Op::VBROADCASTSS_RR};
            b.rd = init;
            b.rs1 = lane;
            b.size = c.size;
            seed.push_back(b);
        }
    }
    return seed;
}

// Split one accumulator chain over c.parallel registers: the extra phis and their seeds,
// the re-pointed updates, and the combine on the loop's exit edge (appended to `comb`).
void splitAccumulatorChain(VRegMinter& minter, AccLoopPlan& lp, AccChain& c, NewCfgBlock& comb,
                           std::vector<AccNewPhi>& newPhis, const char* fnName) {
    CFGBlock* H = lp.L->header;
    CFGBlock* latch = lp.L->backEdgeSources.front();
    const int P = c.parallel;
    // Accumulator j's running value: the original phi for j = 0, a new phi
    // starting at the identity (materialized in the preheader) for the rest.
    std::vector<VReg> cur(P);
    cur[0] = c.phi;
    auto& preIns = lp.pre->irBlock->instructions;
    for (int j = 1; j < P; ++j) {
        const VReg init = minter.mintLike(c.phi);
        InstrVec seed = accumulatorSeed(minter, c, init);
        preIns.insert(preIns.begin() + static_cast<std::ptrdiff_t>(
                          insertPosBeforeTerminators(preIns)),
                      seed.begin(), seed.end());
        cur[j] = minter.mintLike(c.phi);
        newPhis.push_back({H, cur[j], lp.pre, init, latch, NO_REG});
    }
    const size_t firstNew = newPhis.size() - static_cast<size_t>(P - 1);
    // Copy k updates accumulator k mod P: re-point the operand that read the
    // previous link at that accumulator's running value.
    for (size_t k = 0; k < c.links.size(); ++k) {
        Instruction& in = c.links[k].block->irBlock->instructions[c.links[k].idx];
        const int j = static_cast<int>(k % static_cast<size_t>(P));
        if (in.rs1 == c.reads[k]) in.rs1 = cur[j]; else in.rs2 = cur[j];
        cur[j] = in.rd;
    }
    // The original phi's back edge now carries accumulator 0's last value
    // (the chain's latch input was the last link, which belongs to (n-1) mod P).
    for (int j = 1; j < P; ++j) newPhis[firstNew + static_cast<size_t>(j - 1)].back = cur[j];
    const int latchSlot = cfgPredSlot(H, latch);
    H->irBlock->instructions[static_cast<size_t>(
        std::find_if(H->irBlock->instructions.begin(), H->irBlock->instructions.end(),
                     [&](const Instruction& i) { return i.op == OpRegistry::PHI && i.rd == c.phi; }) -
        H->irBlock->instructions.begin())].callArgs[latchSlot] = cur[0];
    // Combined once, on the loop's exit edge.
    VReg total = cur[0];
    for (int j = 1; j < P; ++j) {
        const VReg t = minter.mintLike(c.latchIn);
        Instruction op{c.fp ? c.fpOp.combine : c.op};
        op.rd = t;
        op.rs1 = total;
        op.rs2 = cur[j];
        op.size = c.size;
        comb.ir->instructions.push_back(op);
        total = t;
    }
    lp.rename[c.latchIn] = total;
    CFG_DEBUG_PRINT("ParallelAcc", "%s %s v%d: %d accumulators, combined as v%d in %s\n",
                    fnName, blockId(H).c_str(), static_cast<int>(c.phi.num()), P,
                    static_cast<int>(total.num()), comb.ir->label.c_str());
}

// Split every planned loop's accumulators and route its exit edge through a combine block.
void splitPlannedLoops(CFG& cfg, VRegMinter& minter, std::vector<AccLoopPlan>& plans,
                       std::vector<AccNewPhi>& newPhis,
                       std::vector<std::pair<CFGBlock*, CFGBlock*>>& splits, const char* fnName) {
    for (AccLoopPlan& lp : plans) {
        NewCfgBlock comb = cfgMakeBlock(cfg, "parallel.acc.combine");
        for (AccChain& c : lp.chains)
            splitAccumulatorChain(minter, lp, c, comb, newPhis, fnName);
        comb.ir->instructions.push_back(Instr::jmp(lp.exitTo->irBlock));
        for (Instruction& in : lp.exiting->irBlock->instructions)
            if (in.targetBlock == lp.exitTo->irBlock) in.targetBlock = comb.ir;
        splits.push_back({lp.exiting, comb.cfgb});
        lp.combine = comb.cfgb;
    }
}

// Every read of a latch value outside ITS loop now reads the combined value. The
// combine block is the only way out of that loop, so it dominates each of them. Each
// plan reads only the blocks naming its values (each plan's are its own loop's, so
// one index built here serves them all).
void renameLatchReadsOutside(CFG& cfg, const std::vector<AccLoopPlan>& plans) {
    MentionIndex mentions(cfg);
    for (const AccLoopPlan& lp : plans) {
        VRegList keys;
        for (const auto& [from, to] : lp.rename) keys.push_back(from);
        const std::unordered_set<const CFGBlock*> inL(lp.L->blocks.begin(), lp.L->blocks.end());
        for (CFGBlock* b : mentions.blocksNaming(keys)) {
            if (!b->irBlock || b == lp.combine || inL.count(b)) continue;
            for (Instruction& in : b->irBlock->instructions) {
                if (in.op == OpRegistry::PHI) {
                    for (VReg& a : in.callArgs) {
                        auto it = lp.rename.find(a);
                        if (it != lp.rename.end()) a = it->second;
                    }
                    continue;
                }
                for (const auto& [from, to] : lp.rename) replaceVRegUse(in, from, to);
            }
        }
    }
}

// Re-key the exit blocks' phis onto the combine blocks, add the new header phis, rebuild
// the edges and realign every touched phi; throws if one lost an incoming value.
void restitchAccumulatorPhis(CFG& cfg, const std::vector<CFGBlock*>& headers,
                             const std::vector<CFGBlock*>& exitTargets,
                             const std::vector<std::pair<CFGBlock*, CFGBlock*>>& splits,
                             const std::vector<AccNewPhi>& newPhis, const char* fnName) {
    // Only the EXIT blocks' phis are re-keyed onto the combine block: the exiting block is
    // often the latch as well, and re-keying the header's phis too took their back edges
    // away (the loop then never advanced).
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhisOf(exitTargets);
    for (auto& s : splits) cfgRekeyPhiPred(caps, s.first, s.second);
    for (PhiArgsByPred& c : cfgSnapshotPhisOf(headers)) caps.push_back(std::move(c));
    // The new header phis go after the existing ones (indices recorded above are not
    // disturbed: they sit at the end of the phi run).
    for (const AccNewPhi& np : newPhis) {
        auto& hi = np.H->irBlock->instructions;
        const size_t at = cfgAfterPhis(*np.H->irBlock);
        hi.insert(hi.begin() + static_cast<std::ptrdiff_t>(at), Instr::phi(np.rd, {np.init, np.back}));
        PhiArgsByPred c;
        c.blk = np.H;
        c.idx = at;
        c.in[np.pre] = np.init;
        c.in[np.latch] = np.back;
        caps.push_back(std::move(c));
    }
    cfg.rebuildEdges();
    cfgRealignPhis(caps, [](CFGBlock*) { return true; });
    for (const PhiArgsByPred& c : caps)
        for (VReg a : c.blk->irBlock->instructions[c.idx].callArgs)
            if (a == NO_REG)
                throw std::logic_error(std::string("ParallelAccumulators: a phi in '") +
                                       c.blk->irBlock->label.c_str() + "' of " + fnName +
                                       " lost an incoming value in the edge rebuild");
}

bool ParallelAccumulators::run(CFG& cfg, AnalysisManager& am) {
    static const int want = static_cast<int>(kParallelAccumulators.asInt());
    static const int wantFp = static_cast<int>(kFpParallelAccumulators.asInt());
    if (want < 2 && wantFp < 2) return false;
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    Function* fn = cfg.function;
    const char* fnName = fn ? fn->name.c_str() : "?";

    std::vector<AccLoopPlan> plans;
    if (!planAccumulatorLoops(cfg, am, onlyHeaders, skipHeaders, want, wantFp, fnName, plans))
        return false;
    if (plans.empty()) return false;

    VRegMinter minter(cfg);
    // The new header phis and the split exit edge are both resolved against predecessor
    // order AFTER rebuildEdges: snapshot every phi the edit touches, keyed by predecessor.
    std::vector<CFGBlock*> headers, exitTargets;
    for (const AccLoopPlan& lp : plans) { headers.push_back(lp.L->header); exitTargets.push_back(lp.exitTo); }
    std::vector<AccNewPhi> newPhis;
    std::vector<std::pair<CFGBlock*, CFGBlock*>> splits;   // (exiting, combine block)

    splitPlannedLoops(cfg, minter, plans, newPhis, splits, fnName);
    renameLatchReadsOutside(cfg, plans);
    restitchAccumulatorPhis(cfg, headers, exitTargets, splits, newPhis, fnName);
    return true;
}

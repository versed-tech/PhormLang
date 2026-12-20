#include <transphorm/cfg/transforms/fp_const_fold.h>

#include <inphorm/ir_ops.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>   // OpRegistry::PHI / NOP
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/register_pressure.h>   // loopPeakPressure
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // constantBits, DefInstrMap
#include <transphorm/cfg/transforms/remat.h>             // isRematerializable
#include <transphorm/cfg/transforms/reg_budget.h>      // xmmPressureBudget

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Below: `use` read the broadcast `c` (its register image `bits`, float lanes `f32`), rewritten
// to its pool-operand form; and whether `in` is a 32-byte pool broadcast, with that image.
bool foldPoolOperand(Instruction& use, VReg c, int64_t bits, bool f32);
bool vectorPoolBroadcast(const Instruction& in, int64_t& image, bool& f32);


bool fpConstFoldEnabled() {
    static const bool on = kFpConstFold.asBool();   // default ON (=0 disables)
    return on;
}

uint32_t foldFpConstOperands(CFG& cfg, AnalysisManager& am) {
    if (!fpConstFoldEnabled() || !cfg.function) return 0;

    // Single def per vreg (SSA) + use counts + def block, over the whole
    // function. Pointers into the instruction vectors stay valid: this pass
    // only overwrites elements in place (never inserts/erases).
    std::unordered_map<VReg, CFGBlock*> defBlock;
    const SsaDefUse du = buildSsaDefUse(cfg, [&](Instruction& in, CFGBlock& blk) {
        const VReg d = InstrAccess::getDef(in);
        if (d != NO_REG) defBlock[d] = &blk;
    });
    // The same defs, for constantBits (a broadcast's constant, whoever else reads it).
    const DefInstrMap defIns(du.defOf.begin(), du.defOf.end());

    // Is block `b` inside loop `L` (or a loop nested within L)? Walks the
    // loop-nesting parent chain. Requires LoopAnalysis to have run (the SSA
    // pipeline runs it just before this pass) so blk->loop is populated.
    auto blockInLoop = [](CFGBlock* b, LoopInfo* L) -> bool {
        if (!b || !L) return false;
        for (LoopInfo* x = b->loop; x; x = x->parent)
            if (x == L) return true;
        return false;
    };

    // A foldable constant source: `c` is single-use and defined by
    // `<lift> c, gpr` where `gpr` is defined by `MOV_RI gpr, bits` -- possibly through
    // a chain of single-use FP copies, which an inlined `bit_cast<double>(K)` leaves
    // between the lift and its use (the callee's local, its return, the argument).
    // The lift is the op's precision: MOVQ_XR for a double, MOVD_XR for a float (whose
    // bits are the low 32, zero-extended into the pool entry). `liftDef` receives the
    // lift and `copies` the copy chain, both dead once the constant folds.
    const Function& fn = *cfg.function;
    auto foldableConst = [&](VReg c, Op lift, int64_t& bits, Instruction*& liftDef,
                             std::vector<Instruction*>& copies) -> bool {
        Instruction* d = singleUseDefThroughFpCopies(du, fn, c, copies);
        if (!d || d->op != lift) return false;
        auto dg = du.defOf.find(d->rs1);
        if (dg == du.defOf.end() || dg->second->op != Op::MOV_RI) return false;
        bits = lift == Op::MOVD_XR ? static_cast<int64_t>(static_cast<uint32_t>(dg->second->imm))
                                   : dg->second->imm;
        liftDef = d;
        return true;
    };

    uint32_t folded = 0;
    std::vector<Instruction*> deadDefs;   // the lift + MOV_RI now dead

    // Accept a found constant for an op in `useBlk`: refuse when that sinks a
    // loop-invariant constant into a loop, else mark its lift, copies and MOV_RI dead.
    //
    // If the using op is inside a loop but the constant's
    // materialization sits OUTSIDE that loop, folding would turn one
    // out-of-loop materialization into a per-iteration RIP-relative
    // load. Leave it unfolded: the allocator keeps the XMM constant
    // resident across the loop (and remat recreates it under pressure).
    // In-loop materializations (nothing to keep outside) still fold:
    // LICM's hoist is what lifts those out.
    // The materialization is the LIFT, not the last copy of it.
    // ...unless the loop has no register to keep it in: past the allocatable XMM count the
    // allocator rematerializes it (`mov r, imm ; movq x, r` on the back edge, every iteration),
    // where the fold is one load folded into the op -- LLVM's spill-time constant-pool fold.
    // Asked once per loop, with the shared pressure model.
    static const bool underPressure = kFpConstFoldPressure.asBool();
    std::shared_ptr<SsaLivenessResult> live;
    const RegionalLivenessResult* regional = nullptr;
    std::unordered_map<LoopInfo*, bool> overBudget;
    uint32_t byPressure = 0;   // folds of an outside constant, made only for the pressure
    auto loopOverBudget = [&](LoopInfo* L) -> bool {
        if (!underPressure) return false;
        if (auto it = overBudget.find(L); it != overBudget.end()) return it->second;
        if (!live) {
            live = am.getResult<SsaLivenessAnalysis>(cfg);
            if (!live) return overBudget[L] = false;
            regional = live->regionalIfEnabled(cfg, am);
        }
        const PressureResult pr = loopPeakPressure(cfg, L->blocks, live.get(), regional, true, false);
        const bool over = pr.peakXmm > xmmPressureBudget();
        CFG_DEBUG_PRINT("FpConstFold", "%s: loop at %s peaks at %u XMM of %u%s\n", cfg.function->name.c_str(),
                        L->header ? blockId(L->header).c_str() : "?", pr.peakXmm, xmmPressureBudget(),
                        over ? ": folds its outside constants" : "");
        return overBudget[L] = over;
    };
    // fp-const-fold-at-use: what a folded constant frees is a register where it is READ -- the
    // allocator evicts an invariant around the blocks that do not read it and rebuilds it after
    // them. So a block's own excess is the budget its readers' folds draw on: exp f32's lane arm
    // peaked at 31 of 16, and the loop's excess folded two more constants into the main path,
    // which had a register for each, one more load an iteration.
    static const bool atUse = kFpConstFoldAtUse.asBool();
    std::unordered_map<CFGBlock*, uint32_t> blockLeft;   // registers still to free there
    // A block's demand leaves out a CONSTANT it neither defines nor reads (one only the lane arm
    // beside it reads): the allocator evicts that around it and rebuilds it after. A computed
    // value passing through still needs its register or a store and a reload -- counted.
    const DefLookup defLookup = [&](VReg v) { return defInstrOf(defIns, v); };
    auto leftAt = [&](CFGBlock* b) -> uint32_t& {
        auto it = blockLeft.find(b);
        if (it != blockLeft.end()) return it->second;
        const std::vector<CFGBlock*> region{b};
        std::unordered_set<VReg> defs, uses;
        collectRegionDefsUses(region, defs, uses);
        PressurePolicy pol;
        pol.region = &region;
        pol.addDefAtPoint = false;
        pol.countPhysical = false;
        pol.include = [&](VReg v) {
            return defs.count(v) != 0 || uses.count(v) != 0 || !isRematerializable(v, defLookup, /*argSlots=*/nullptr, 0);
        };
        const PressureResult pr = computePressure(cfg, cfg.function, live.get(), regional, PressureBudget{}, pol);
        const uint32_t k = xmmPressureBudget();
        CFG_DEBUG_PRINT("FpConstFold", "%s: %s peaks at %u XMM of %u\n", cfg.function->name.c_str(),
                        blockId(b).c_str(), pr.peakXmm, k);
        return blockLeft[b] = pr.peakXmm > k ? pr.peakXmm - k : 0;
    };
    auto take = [&](CFGBlock* useBlk, Instruction* liftDef,
                    const std::vector<Instruction*>& copies) -> bool {
        LoopInfo* useLoop = useBlk->loop;
        auto db = defBlock.find(liftDef->rd);
        if (useLoop && db != defBlock.end() && !blockInLoop(db->second, useLoop)) {
            if (!loopOverBudget(useLoop)) return false;
            if (atUse) {
                uint32_t& left = leftAt(useBlk);
                if (left == 0) return false;
                --left;
            }
            ++byPressure;
        }
        const VReg gpr = liftDef->rs1;
        deadDefs.push_back(liftDef);
        for (Instruction* cp : copies) deadDefs.push_back(cp);
        auto dg = du.defOf.find(gpr);             // MOV_RI feeding it
        if (dg != du.defOf.end() && du.uses(gpr) == 1)
            deadDefs.push_back(dg->second);
        return true;
    };

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            // A vector of one constant (`mov ; vmovq ; vbroadcastsd`, a vectorizer's splat):
            // one broadcast from the pool. In place -- the broadcast is where it was -- and with
            // no register input it rematerializes as itself where pressure takes it from a
            // register, where the three-instruction chain went back into the loop every time.
            // The constant need not be single-use (the scalar remainder loop reads it too): the
            // broadcast reads its bits, and a lift nothing else reads is DCE's.
            if (in.op == Op::VBROADCASTSD_RR || in.op == Op::VBROADCASTSS_RR) {
                const bool sd = in.op == Op::VBROADCASTSD_RR;
                int64_t bits = 0;
                // A zero is the zero idiom's (fpZeroIdioms), no load at all.
                if (!constantBits(in.rs1, defIns, sd, bits) || bits == 0) continue;
                if (!sd) bits = static_cast<int64_t>(static_cast<uint32_t>(bits));
                in = Instr::vbroadcast_rc(sd, in.rd, bits, in.size);
                ++folded;
                continue;
            }
            // The fused multiply-add pseudos: a constant ADDEND makes FMA_*_RCA (for
            // FMS, the addend is the constant negated -- its sign bit flipped, exact); a
            // constant MULTIPLICAND makes FMA_*_RCM, its addend still rs1. FMS with a
            // constant multiplicand stays as it is (no subtracting constant form). FNMA's constant
            // multiplicand is FMA_*_RCM's of the constant negated (-(a C) + x = a (-C) + x, the
            // sign bit flipped: exact); its constant addend has no form and stays a register.
            const bool fmaD = in.op == Op::FMA_SD_RRR || in.op == Op::FMS_SD_RRR || in.op == Op::FNMA_SD_RRR;
            const bool fmaS = in.op == Op::FMA_SS_RRR || in.op == Op::FMS_SS_RRR || in.op == Op::FNMA_SS_RRR;
            if (fmaD || fmaS) {
                const bool sub = in.op == Op::FMS_SD_RRR || in.op == Op::FMS_SS_RRR;
                const bool neg = in.op == Op::FNMA_SD_RRR || in.op == Op::FNMA_SS_RRR;
                const Op lift = fmaS ? Op::MOVD_XR : Op::MOVQ_XR;
                int64_t bits = 0;
                Instruction* liftDef = nullptr;
                std::vector<Instruction*> copies;
                if (!neg && foldableConst(in.rs1, lift, bits, liftDef, copies) &&
                    take(blk.get(), liftDef, copies)) {
                    if (sub) bits ^= fmaS ? int64_t(0x80000000) : INT64_MIN;
                    in.op = fmaS ? Op::FMA_SS_RCA : Op::FMA_SD_RCA;
                    in.rs1 = NO_REG;
                    in.imm = bits;
                    ++folded;
                    continue;
                }
                if (sub) continue;
                for (VReg* mul : {&in.rs2, &in.rs3}) {
                    if (!foldableConst(*mul, lift, bits, liftDef, copies) ||
                        !take(blk.get(), liftDef, copies))
                        continue;
                    const VReg other = mul == &in.rs2 ? in.rs3 : in.rs2;
                    in.op = fmaS ? Op::FMA_SS_RCM : Op::FMA_SD_RCM;
                    in.rs2 = other;
                    in.rs3 = NO_REG;
                    in.imm = neg ? bits ^ (fmaS ? int64_t(0x80000000) : INT64_MIN) : bits;
                    ++folded;
                    break;
                }
                continue;
            }
            Op rm;
            bool commutative;
            switch (in.op) {
                case Op::ADDSD_RR: rm = Op::ADDSD_RM; commutative = true;  break;
                case Op::MULSD_RR: rm = Op::MULSD_RM; commutative = true;  break;
                case Op::SUBSD_RR: rm = Op::SUBSD_RM; commutative = false; break;
                case Op::DIVSD_RR: rm = Op::DIVSD_RM; commutative = false; break;
                case Op::ADDSS_RR: rm = Op::ADDSS_RM; commutative = true;  break;
                case Op::MULSS_RR: rm = Op::MULSS_RM; commutative = true;  break;
                case Op::SUBSS_RR: rm = Op::SUBSS_RM; commutative = false; break;
                case Op::DIVSS_RR: rm = Op::DIVSS_RM; commutative = false; break;
                default: continue;
            }
            const bool single = rm == Op::ADDSS_RM || rm == Op::MULSS_RM ||
                                rm == Op::SUBSS_RM || rm == Op::DIVSS_RM;
            const Op lift = single ? Op::MOVD_XR : Op::MOVQ_XR;
            int64_t bits = 0;
            VReg cst = NO_REG, keep = NO_REG;
            Instruction* liftDef = nullptr;
            std::vector<Instruction*> copies;
            // Non-commutative: the constant must be rs2 (the [mem] operand =
            // subtrahend/divisor). Commutative: rs2 first, then rs1.
            if (foldableConst(in.rs2, lift, bits, liftDef, copies)) {
                cst = in.rs2; keep = in.rs1;
            } else if (commutative && foldableConst(in.rs1, lift, bits, liftDef, copies)) {
                cst = in.rs1; keep = in.rs2;
            }
            if (cst == NO_REG) continue;
            if (!take(blk.get(), liftDef, copies)) continue;

            in = Instr::sse_fp_const_rm(rm, in.rd, keep, bits);  // rd = keep OP const
            ++folded;
        }
    }
    // A vector constant from outside a loop whose XMM pressure exceeds the registers: its
    // readers in the loop take it as their pool operand (foldPoolOperand), so it holds no
    // register there, where the allocator would rebuild it on the back edge every iteration (the
    // spill-time fold reaches only a rebuild right before its one reader). As many constants
    // as the loop is over by, the fewest readers first, and only one all of whose readers in
    // the loop have the form -- the hand-written loops' shape: the rare constants memory
    // operands, the rest in registers.
    if (underPressure) {
        struct Reader { Instruction* in; CFGBlock* blk; };
        std::unordered_map<VReg, std::vector<Reader>> readers;   // each 32-byte pool broadcast's
        std::unordered_map<VReg, int64_t> bcastBits;
        std::unordered_map<VReg, bool> bcastF32;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (Instruction& in : blk->irBlock->instructions) {
                int64_t image = 0;
                bool f32 = false;
                if (!vectorPoolBroadcast(in, image, f32)) continue;
                bcastBits[in.rd] = image;
                bcastF32[in.rd] = f32;
            }
        }
        VRegList uses;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (Instruction& in : blk->irBlock->instructions) {
                uses.clear();
                if (in.op == OpRegistry::PHI) uses.assign(in.callArgs.begin(), in.callArgs.end());
                else InstrAccess::getUses(in, uses);
                for (VReg u : uses)
                    if (bcastBits.count(u)) readers[u].push_back({&in, blk.get()});
            }
        }
        // Per loop over budget: the constants every reader of which in that loop folds. A constant
        // read in several loops (a vector loop and its unrolled remainder) is decided per loop:
        // the loops it folds in read the pool, the others keep it in a register.
        std::unordered_map<LoopInfo*, std::vector<std::pair<size_t, VReg>>> cands;
        for (auto& [c, rs] : readers) {
            auto db = defBlock.find(c);
            if (db == defBlock.end()) continue;
            struct InLoop { size_t readers = 0; bool fold = true; };
            std::unordered_map<LoopInfo*, InLoop> byLoop;
            for (const Reader& r : rs) {
                if (!r.blk->loop) continue;
                InLoop& e = byLoop[r.blk->loop];
                ++e.readers;
                Instruction probe = *r.in;
                if (e.fold && (r.in->size != 32 || !foldPoolOperand(probe, c, bcastBits[c], bcastF32[c]))) {
                    e.fold = false;
                    CFG_DEBUG_PRINT("FpConstFold", "%s: vector constant v%d stays a register at %s: %s takes no pool "
                                    "operand\n", cfg.function->name.c_str(), static_cast<int>(c.num()),
                                    blockId(r.blk).c_str(), renderInstr(*r.in).c_str());
                }
            }
            for (const auto& [L, e] : byLoop)
                if (e.fold && !blockInLoop(db->second, L) && loopOverBudget(L)) cands[L].push_back({e.readers, c});
        }
        for (auto& [L, cs] : cands) {
            const PressureResult pr = loopPeakPressure(cfg, L->blocks, live.get(), regional, true, false);
            const size_t excess = pr.peakXmm > xmmPressureBudget() ? pr.peakXmm - xmmPressureBudget() : 0;
            std::sort(cs.begin(), cs.end());
            size_t taken = 0;
            for (size_t k = 0; k < cs.size() && taken < excess; ++k) {
                const VReg c = cs[k].second;
                // At use: only the readers in a block still over fold; the rest keep the register,
                // which the allocator then holds only where they are.
                std::vector<CFGBlock*> over;
                if (atUse) {
                    for (const Reader& r : readers[c])
                        if (r.blk->loop == L && leftAt(r.blk) > 0 &&
                            std::find(over.begin(), over.end(), r.blk) == over.end())
                            over.push_back(r.blk);
                    if (over.empty()) {
                        CFG_DEBUG_PRINT("FpConstFold", "%s: vector constant v%d stays a register: no block reading "
                                        "it is over the registers\n", cfg.function->name.c_str(), static_cast<int>(c.num()));
                        continue;
                    }
                    for (CFGBlock* b : over) --leftAt(b);
                }
                ++taken;
                for (const Reader& r : readers[c])
                    if (r.blk->loop == L && (!atUse || std::find(over.begin(), over.end(), r.blk) != over.end()))
                        foldPoolOperand(*r.in, c, bcastBits[c], bcastF32[c]);
                ++folded;
                ++byPressure;
                CFG_DEBUG_PRINT("FpConstFold", "%s: vector constant v%d (bits 0x%llx, %zu reader(s)) folded into the "
                                "loop at %s, %zu over\n", cfg.function->name.c_str(), static_cast<int>(c.num()),
                                static_cast<unsigned long long>(bcastBits[c]), cs[k].first,
                                L->header ? blockId(L->header).c_str() : "?", excess);
            }
        }
    }
    for (Instruction* d : deadDefs) *d = Instr::nop();

    if (folded) {
        CFG_DEBUG_PRINT("FpConstFold", "%s: folded %u FP-const SSE operand(s), %u of them for a loop's pressure\n",
                        cfg.function ? cfg.function->name.c_str() : "?", folded, byPressure);
    }
    return folded;
}

// An input every reader of which a rewrite took (`lost` counts them; du's counts are from
// before) is dead: the MOV_RI under a lift, a zero under a broadcast. Inner ones first, so
// their MOV_RI inputs are seen dead after them.
void dropRewrittenInputs(SsaDefUse& du, std::unordered_map<VReg, int>& lost) {
    for (bool again = true; again; ) {
        again = false;
        for (auto& [v, n] : lost) {
            auto d = du.defOf.find(v);
            if (n < 0 || du.uses(v) != n || d == du.defOf.end()) continue;
            if (d->second->op != Op::MOV_RI && !InstrAccess::isUnboundFpZero(*d->second)) continue;
            *d->second = Instr::nop();
            n = -1;   // removed
            again = true;
        }
    }
}

uint32_t fpZeroIdioms(CFG& cfg) {
    // Read live, once a function, so a test's FlagOverride reaches it (as slp-carried).
    if (!kFpZeroIdiom.asBool() || !cfg.function) return 0;
    const bool ymm = cfg.function->holdsWideVectors();
    SsaDefUse du = buildSsaDefUse(cfg, nullptr);
    // The same defs, read by constantBits; a rewrite below overwrites an instruction in place,
    // so both see it.
    const DefInstrMap defIns(du.defOf.begin(), du.defOf.end());
    std::unordered_map<VReg, int> lost;   // uses each register gave up to a rewrite
    auto zero = [&](VReg v, bool wide) {
        int64_t bits = 0;
        return constantBits(v, defIns, wide, bits) && bits == 0;
    };
    uint32_t made = 0;
    // To a fixpoint: a broadcast is rewritten once its source is a zero, wherever the blocks
    // put the two.
    for (bool again = true; again; ) {
        again = false;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (Instruction& in : blk->irBlock->instructions) {
                std::vector<VReg> from;   // the inputs a rewrite drops
                if (const uint8_t lift = gprToXmmLiftBytes(in.op)) {
                    if (zero(in.rd, lift == 8)) from = {in.rs1};
                } else {
                    switch (in.op) {
                        case Op::VBROADCASTSD_RR: case Op::VBROADCASTSS_RR:
                        case Op::VPBROADCASTB_RR: case Op::VPBROADCASTD_RR:
                            if (zero(in.rs1, in.op == Op::VBROADCASTSD_RR)) from = {in.rs1};
                            break;
                        case Op::VUNPCKLPD_RR: case Op::VUNPCKLPS_RR: case Op::VINSERTF128_RRRI:
                            if (zero(in.rs1, in.op != Op::VUNPCKLPS_RR) && zero(in.rs2, in.op != Op::VUNPCKLPS_RR))
                                from = {in.rs1, in.rs2};
                            break;
                        default:
                            break;
                    }
                }
                if (from.empty()) continue;
                in = Instr::fp_zero(in.rd, ymm);
                for (VReg f : from) ++lost[f];
                ++made;
                again = true;
            }
        }
    }
    dropRewrittenInputs(du, lost);
    if (made)
        CFG_DEBUG_PRINT("FpZeroIdiom", "%s: %u FP zero(s) made the zero idiom\n", cfg.function->name.c_str(), made);
    return made;
}

uint32_t fpPoolLoads(CFG& cfg) {
    if (!kFpPoolLoads.asBool() || !cfg.function) return 0;
    SsaDefUse du = buildSsaDefUse(cfg, nullptr);
    const DefInstrMap defIns(du.defOf.begin(), du.defOf.end());
    std::unordered_set<VReg> broadcastRead;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions)
            if (in.op == Op::VBROADCASTSD_RR || in.op == Op::VBROADCASTSS_RR ||
                in.op == Op::VPBROADCASTB_RR || in.op == Op::VPBROADCASTD_RR)
                broadcastRead.insert(in.rs1);
    }
    std::unordered_map<VReg, int> lost;
    uint32_t made = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions) {
            const uint8_t lift = gprToXmmLiftBytes(in.op);
            if (!lift || broadcastRead.count(in.rd)) continue;
            int64_t bits = 0;
            if (!constantBits(in.rd, defIns, lift == 8, bits) || bits == 0) continue;
            const VReg from = in.rs1;
            in = Instr::fp_const_load(lift == 8, in.rd, bits);
            ++lost[from];
            ++made;
        }
    }
    dropRewrittenInputs(du, lost);
    if (made)
        CFG_DEBUG_PRINT("FpPoolLoads", "%s: %u FP constant(s) made pool loads\n", cfg.function->name.c_str(), made);
    return made;
}

// `use` reads the broadcast constant `c` (bits `bits`) once: rewrite it to its pool-operand
// form, or leave it and say no. The constant is the second operand of rd = rs1 OP const, so a
// commutative op takes it from either side and a subtraction only as its subtrahend; the
// multiply-add takes it as the addend (FMS's negated, its sign bit flipped: exact) or as a
// multiplicand (FMA only: no subtracting constant form).
bool vectorPoolBroadcast(const Instruction& in, int64_t& image, bool& f32) {
    if (in.size != 32) return false;
    if (in.op == Op::VBROADCASTSD_RC) {
        image = in.imm;
        f32 = false;
        return true;
    }
    if (in.op == Op::VBROADCASTSS_RC) {   // the float's 32 bits in both halves of every qword
        const uint64_t b = static_cast<uint32_t>(in.imm);
        image = static_cast<int64_t>((b << 32) | b);
        f32 = true;
        return true;
    }
    return false;
}

bool foldPoolOperand(Instruction& use, VReg c, int64_t bits, bool f32) {
    Op rc = OpRegistry::NOP;
    bool commutative = true;
    switch (use.op) {
        // Bitwise: the pool entry is the broadcast register's image, whatever its lanes.
        case Op::VPAND_RR: case Op::VANDPD_RR: case Op::VANDPS_RR: rc = Op::VPAND_RC; break;
        case Op::VPOR_RR:  case Op::VORPD_RR:  case Op::VORPS_RR:  rc = Op::VPOR_RC;  break;
        case Op::VPXOR_RR: case Op::VXORPD_RR: case Op::VXORPS_RR: rc = Op::VPXOR_RC; break;
        // Lane arithmetic: the constant's lanes the op's.
        case Op::VADDPD_RR:   rc = f32 ? OpRegistry::NOP : Op::VADDPD_RC; break;
        case Op::VMULPD_RR:   rc = f32 ? OpRegistry::NOP : Op::VMULPD_RC; break;
        case Op::VPADDQ_RR:   rc = f32 ? OpRegistry::NOP : Op::VPADDQ_RC; break;
        case Op::VSUBPD_RR:   rc = f32 ? OpRegistry::NOP : Op::VSUBPD_RC; commutative = false; break;
        case Op::VPSUBQ_RR:   rc = f32 ? OpRegistry::NOP : Op::VPSUBQ_RC; commutative = false; break;
        case Op::VADDPS_RR:   rc = f32 ? Op::VADDPS_RC : OpRegistry::NOP; break;
        case Op::VMULPS_RR:   rc = f32 ? Op::VMULPS_RC : OpRegistry::NOP; break;
        case Op::VPADDD_RR:   rc = f32 ? Op::VPADDD_RC : OpRegistry::NOP; break;
        case Op::VSUBPS_RR:   rc = f32 ? Op::VSUBPS_RC : OpRegistry::NOP; commutative = false; break;
        case Op::VPSUBD_RR:   rc = f32 ? Op::VPSUBD_RC : OpRegistry::NOP; commutative = false; break;
        case Op::VPCMPGTD_RR: rc = f32 ? Op::VPCMPGTD_RC : OpRegistry::NOP; commutative = false; break;
        case Op::FMA_PD_RRR: case Op::FMS_PD_RRR: case Op::FMA_PS_RRR: case Op::FMS_PS_RRR:
        case Op::FNMA_PD_RRR: case Op::FNMA_PS_RRR: {
            const bool ps = use.op == Op::FMA_PS_RRR || use.op == Op::FMS_PS_RRR || use.op == Op::FNMA_PS_RRR;
            if (ps != f32 || use.hasFlag(FLAG_FMA_LOAD_ADDEND) || use.hasFlag(FLAG_FMA_LOAD_MUL)) return false;
            const bool sub = use.op == Op::FMS_PD_RRR || use.op == Op::FMS_PS_RRR;
            // FNMA: no constant-addend form; a constant multiplicand is FMA's of it negated.
            const bool neg = use.op == Op::FNMA_PD_RRR || use.op == Op::FNMA_PS_RRR;
            // FMS's negated addend: every lane's sign bit flipped.
            const int64_t signs = ps ? static_cast<int64_t>(0x8000000080000000ULL) : INT64_MIN;
            if (!neg && use.rs1 == c && use.rs2 != c && use.rs3 != c) {          // the addend
                use.op = ps ? Op::FMA_PS_RCA : Op::FMA_PD_RCA;
                use.rs1 = NO_REG;
                use.imm = sub ? bits ^ signs : bits;
                return true;
            }
            if (sub || use.rs1 == c || (use.rs2 == c) == (use.rs3 == c)) return false;
            if (use.rs2 == c) use.rs2 = use.rs3;                          // one multiplicand
            use.op = ps ? Op::FMA_PS_RCM : Op::FMA_PD_RCM;
            use.rs3 = NO_REG;
            use.imm = neg ? bits ^ signs : bits;
            return true;
        }
        default: return false;
    }
    if (rc == OpRegistry::NOP) return false;
    if (use.rs1 == use.rs2) return false;   // both operands the constant
    if (use.rs1 == c) {
        if (!commutative) return false;
        use.rs1 = use.rs2;
    } else if (use.rs2 != c) {
        return false;
    }
    use.op = rc;
    use.rs2 = NO_REG;
    use.imm = bits;
    return true;
}

uint32_t foldPoolBroadcasts(CFG& cfg) {
    static const bool on = kFpPoolOperands.asBool();
    if (!on || !cfg.function) return 0;
    // Bisect handle: at most `limit` folds in the cfg-debug-fn function.
    static const int limitFlag = kFpPoolOperandsLimit.asInt();
    const int limit = limitFlag >= 0 && cfgDebugFnMatches(cfg.function->name.c_str()) ? limitFlag : -1;
    // Every read of every vreg, a phi's inputs included: the broadcast folds only into its one.
    std::unordered_map<VReg, uint32_t> reads;
    VRegList uses;
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                for (VReg v : in.callArgs) ++reads[v];
                continue;
            }
            uses.clear();
            InstrAccess::getUses(in, uses);
            for (VReg v : uses) ++reads[v];
        }
    }
    uint32_t folded = 0;
    for (const auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        InstrVec& ins = blk->irBlock->instructions;
        // This block's single-read 32-byte broadcasts, by the vreg they define.
        std::unordered_map<VReg, size_t> bcast;
        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& in = ins[i];
            if (in.op == Op::VBROADCASTSD_RC || in.op == Op::VBROADCASTSS_RC) {
                if (in.size == 32 && reads[in.rd] == 1) bcast[in.rd] = i;
                continue;
            }
            if (bcast.empty() || in.size != 32) continue;
            for (VReg src : {in.rs1, in.rs2, in.rs3}) {
                auto b = bcast.find(src);
                if (src == NO_REG || b == bcast.end()) continue;
                if (limit >= 0 && folded >= static_cast<uint32_t>(limit)) break;
                const Instruction before = in;
                int64_t image = 0;
                bool f32 = false;
                vectorPoolBroadcast(ins[b->second], image, f32);
                if (!foldPoolOperand(in, src, image, f32)) continue;
                CFG_DEBUG_PRINT("FpPoolOperands", "  fold %u in %s: %s -> %s, bits 0x%llx\n", folded,
                                blockId(blk.get()).c_str(), renderInstr(before).c_str(), renderInstr(in).c_str(),
                                static_cast<unsigned long long>(in.imm));
                ins[b->second] = Instr::nop();
                bcast.erase(b);
                ++folded;
                break;
            }
        }
    }
    if (folded)
        CFG_DEBUG_PRINT("FpPoolOperands", "%s: %u rematerialized broadcast(s) folded into their reader\n",
                        cfg.function->name.c_str(), folded);
    return folded;
}


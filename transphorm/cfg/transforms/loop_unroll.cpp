#include <transphorm/cfg/transforms/loop_unroll.h>

#include <inphorm/instr_table.h>   // rflag::ALL
#include <inphorm/mem_access.h>    // isMemLoad / isMemStore / accessesMemory: the local-buffer credit
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>   // x64::NUM_GPRS for isVirtual

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/frame_slot.h>     // isLocalFrameSlot: the local-buffer credit
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>    // mayClobberMemory; memOperand / SlotAddr / RegAddr
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/affine_iv.h>          // AffineIV, analyzeAffineIV, isCondJump
#include <transphorm/cfg/analyses/dominance.h>          // dominates -- live-out phi seed must reach the header
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>      // MentionIndex: who names a vreg, without a whole-function scan
#include <transphorm/cfg/analyses/regional_liveness.h>
#include <transphorm/cfg/analyses/register_pressure.h>  // computePressure (shared pressure model)
#include <transphorm/cfg/analyses/scev.h>               // ScalarEvolution::getTripCount
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                       // remap / cloneRemap / makeBlock / PhiFixup
#include <transphorm/cfg/transforms/if_convert_arms.h>                // ssaArmIsHoistable -- leave would-be selects alone
#include <transphorm/cfg/transforms/loop_copy.h>                      // cloneOnBackEdge: the keep-every-exit unroll
#include <transphorm/cfg/transforms/loop_invariance.h>                // loopEntryPred
#include <transphorm/cfg/transforms/ssa_pipeline.h>                   // computeLiveAcrossCall (callee-saved sub-budget)

#include <algorithm>
#include <bit>                              // has_single_bit / countr_zero / bit_floor
#include <climits>                          // INT_MAX: no cap on a loop vectorLoopUnrollCap leaves alone
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>                       // std::function (recursive affine walk)
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

extern Flag kUnrollTempsSkipAffine;   // phorm_flags.cpp; read only here
extern Flag kUnrollRemainderPeeled;   // phorm_flags.cpp; read only here
extern Flag kUnrollVectorCap;         // phorm_flags.cpp; read only here

// An early-exit (or rejoining-body) unroll leaves the original loop as the rolled remainder,
// entered from the guard (the trip too short for the unrolled loop) and from the unrolled
// loop's end. With both edges landing on its header the remainder is no loop the later
// passes recognize (a header with a latch and one other predecessor), so its counter is
// never widened and its addresses never reduced: `movsxd idx, i` on every trip of a search
// over a short input, which is the only loop such an input runs. On: the two entries merge
// in one preheader block.
Flag kUnrollRemPreheader{"unroll-rem-preheader", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "an early-exit unroll's rolled remainder loop is entered through one preheader"};

// Transitive-dead test for an exit block's loop-closed phis. Computes the
// closure of phis reachable from `exit`'s phis via phi->phi use edges and
// checks none of them is consumed by a NON-phi instruction. If so, the whole
// set is dead (a rotated counted-while's IV merge: phi(IV_final, IV_init) feeding
// only the next level's dead IV phi, ... ; the IVs are reset each outer
// iteration so nothing real reads them). On success fills `deadSet` with the
// phi result vregs to erase and returns true. Runs ONLY on the recognizer's
// would-reject path (an exit with phis), so the per-loop function scan to build
// the use map is paid rarely.
static bool exitPhisTransitivelyDead(CFG& cfg, CFGBlock* exit, std::vector<VReg>& deadSet,
                              const std::unordered_set<VReg>& carriedExclude) {
    // Seed: the phi results defined in the exit block, EXCLUDING those already
    // claimed as carried loop-closed merges (they are live but
    // handled by rewiring, not erased). A dead-candidate that feeds a carried
    // phi is still chased (the carried phi has a non-phi use -> reject), so a
    // genuinely-live value never slips through as "dead".
    std::unordered_set<VReg> chain;       // candidate-dead phi results
    std::vector<VReg> work;
    for (auto& in : exit->irBlock->instructions)
        if (in.op == OpRegistry::PHI && x64::isVirtualReg(in.rd) &&
            !carriedExclude.count(in.rd)) {
            chain.insert(in.rd); work.push_back(in.rd);
        }
    if (chain.empty()) return true;       // no (non-carried) exit phi -> "dead"

    // A use of a candidate by a NON-phi instruction => genuinely live => abort.
    // A use by a phi extends the chain (that phi is now a candidate too). One
    // function scan per worklist drain; the chain is tiny (a few IV merges).
    while (!work.empty()) {
        VReg v = work.back(); work.pop_back();
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (auto& in : blk->irBlock->instructions) {
                bool usesV = false;
                if (in.op == OpRegistry::PHI) {
                    for (VReg a : in.callArgs) if (a == v) { usesV = true; break; }
                    if (usesV && x64::isVirtualReg(in.rd) && !chain.count(in.rd)) {
                        chain.insert(in.rd); work.push_back(in.rd);
                    }
                } else {
                    VRegList us; InstrAccess::getUses(in, us);
                    for (VReg u : us) if (u == v) {
                        // Function-stamped: without the name this detail line
                        // cannot be attributed or filtered in a multi-function
                        // compile, while the [UNROLL-REJ] summary it explains
                        // carries one.
                        const char* dfn = cfg.function ? cfg.function->name.c_str()
                                                       : "?";
                        if (kUnrollRecognize && cfgDebugFnMatches(dfn))
                            std::printf("[UNROLL-REJ] %s  live exit-phi v%d used by "
                                        "%s @%s (rd=v%d)\n", dfn, (int)v.num(),
                                        opToString(in.op),
                                        blockId(blk.get()).c_str(), (int)in.rd.num());
                        return false;  // real use -> live
                    }
                }
            }
        }
    }
    deadSet.clear();
    for (VReg c : chain) deadSet.push_back(c);
    return true;
}

// Erase every phi in the function whose result is in `deadSet` (the transitively-
// dead loop-closed set the recognizer proved harmless). Safe: no non-phi reads
// any of them; the only readers are each other (also erased).
static void eraseDeadPhiSet(CFG& cfg, const std::vector<VReg>& deadSet) {
    if (deadSet.empty()) return;
    std::unordered_set<VReg> dead(deadSet.begin(), deadSet.end());
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const Instruction& in) {
            return in.op == OpRegistry::PHI && dead.count(in.rd);
        }), ins.end());
    }
}

// Give a body-defined live-out value the header phi it never needed, so the
// existing carried-value machinery can thread it.
//
// A loop-closed exit phi can merge a value DEFINED IN THE BODY that the loop
// itself never reads back:
//
//     for (...) { last = f(i); }   use(last);
//
// `last` is overwritten every iteration and nothing reads the previous value, so
// it gets NO header phi -- only the loop-closed merge at the exit. Every
// store-only LICM store promotion (`loads=0 stores=1`) sinks its writeback to
// exactly this shape. recognizeUnrollableLoop classifies each exit phi as either
// matched to a carried value or transitively dead, and this is neither, so the
// whole loop is rejected ("exit has LIVE loop-closed phi not matched to a
// carried value") and never unrolled -- with or without store promotion.
//
// Rather than teach a third category to the four rewire sites, canonicalize the
// shape away: insert the header phi the value WOULD have had if the loop read it
// back, phi(preheader: the exit phi's pre-loop input, latch: the body value).
// Nothing in the loop reads it, so it changes no computation, and carriedPhis /
// carriedExitPhis / the partial remainder threading / full unroll then handle it
// with no new code.
//
// LLVM's unroller relies on the same property instead of classifying: it
// requires LCSSA and maps EVERY exit phi's incoming value through that copy's
// value map (LoopUnroll.cpp, "Add phi entries for newly created values to all
// exit blocks").
//
// A latch testing the stepped IV PLUS A CONSTANT -- `while (i + 4 <= n) { ...; i += 4; }`, the
// hand-unrolled loop, rotates into `t = i_next + 4 ; cmp t, n` -- is given that compared value's
// own recurrence: a header phi q = {init + c, +, step}, the latch comparing q_next. q equals t
// modulo 2^w at every iteration (w the shared width of the add, the step and the compare), so the
// test is the same one with no no-wrap proof, where rewriting it to `i_next <= n - c` needs one;
// and every IV consumer then sees the canonical `iv_next <cmp> bound` it recognizes (the half of
// LLVM's LinearFunctionTestReplace that materializes the compared IV). Without it the affine-IV
// analysis, SCEV's compare match, loop versioning and the unroller all declined such a loop.
// The preheader's add is a LEA: it may sit between a rotated guard's cmp and its jcc.
static bool canonicalizeOffsetLatchCompare(CFG& cfg, LoopInfo* L, VRegMinter& minter) {
    if (!L || !L->header || !L->header->irBlock || L->backEdgeSources.size() != 1) return false;
    CFGBlock* header = L->header;
    CFGBlock* latch = L->backEdgeSources[0];
    CFGBlock* pre = loopEntryPred(L);
    if (!latch || !latch->irBlock || !pre || !pre->irBlock || header->predecessors.size() != 2) return false;
    auto& lat = latch->irBlock->instructions;
    size_t jcc = lat.size();
    for (size_t i = lat.size(); i-- > 0;)
        if (isCondJumpOp(lat[i].op)) { jcc = i; break; }
    if (jcc == lat.size() || jcc == 0) return false;
    Instruction& cmp = lat[jcc - 1];
    if (cmp.op != Op::CMP_RR && cmp.op != Op::CMP_RI) return false;
    // The loop's defs, and a value through its register copies (passes leave `mov` chains
    // between the phi, its step and the compare).
    std::unordered_map<VReg, const Instruction*> defIn;
    for (CFGBlock* b : L->blocks)
        for (const Instruction& in : b->irBlock->instructions)
            if (const VReg d = InstrAccess::getDef(in); x64::isVirtualReg(d) && in.op != OpRegistry::PHI) defIn[d] = &in;
    auto root = [&](VReg v) {
        for (int hops = 0; hops < 8; ++hops) {
            auto it = defIn.find(v);
            const VReg src = it == defIn.end() ? NO_REG : InstrAccess::moveSource(*it->second);
            if (src == NO_REG) break;
            v = src;
        }
        return v;
    };
    // `base + k` at the compare's width: an ADD_RI or a based LEA.
    auto offsetOf = [&](VReg v, VReg& base, int64_t& k) {
        auto it = defIn.find(v);
        if (it == defIn.end() || it->second->size != cmp.size) return false;
        const Instruction& d = *it->second;
        if (d.op == Op::ADD_RI) { base = root(d.rs1); k = d.imm; return true; }
        if (d.op != Op::LEA_R || d.rs2 != NO_REG) return false;
        const std::optional<int32_t> disp = InstrAccess::leaDisplacement(d);
        if (!disp) return false;
        base = root(d.rs1);
        k = *disp;
        return true;
    };
    VReg tBase = NO_REG;
    int64_t tOff = 0;
    if (!offsetOf(root(cmp.rs1), tBase, tOff)) return false;
    auto& hins = header->irBlock->instructions;
    for (size_t pi = 0; pi < hins.size() && hins[pi].op == OpRegistry::PHI; ++pi) {
        const Instruction& p = hins[pi];
        if (p.callArgs.size() != 2) continue;
        const VReg fromLatch = cfgPhiArgFrom(p, header, latch);
        const VReg fromPre = cfgPhiArgFrom(p, header, pre);
        if (fromLatch == NO_REG || fromPre == NO_REG) continue;
        // p's latch input is `p + step`.
        VReg stepBase = NO_REG;
        int64_t step = 0;
        if (!offsetOf(root(fromLatch), stepBase, step) || stepBase != p.rd || step == 0) continue;
        // The compared value is `p_next + c` or `p + c'`; q0 makes q_next equal it: init + c, or
        // init + c' - step.
        int64_t c = 0;
        if (tBase == root(fromLatch)) c = tOff;
        else if (tBase == p.rd) c = tOff - step;
        else continue;
        if (c == 0) return false;   // already the stepped IV: canonical
        if (c < INT32_MIN || c > INT32_MAX || step < INT32_MIN || step > INT32_MAX) return false;
        auto lea = [](VReg rd, VReg base, int64_t disp, uint8_t size) {
            Instruction l{Op::LEA_R};
            l.rd = rd;
            l.size = size;
            setMemOperand(l, RegAddr{base, NO_REG, 1, static_cast<int32_t>(disp), 0});
            return l;
        };
        // Everything read off `cmp` and `p` first: the inserts below move both.
        const uint8_t width = cmp.size;
        const VReg q0 = minter.mintLike(cmp.rs1);
        const VReg q = minter.mintLike(cmp.rs1);
        const VReg qn = minter.mintLike(cmp.rs1);
        // Latch first (its indices are the ones held), then the header phi, then the preheader.
        // The step an ADD_RI, the canonical IV step (right before the cmp, which sets the flags
        // the jcc reads); the preheader's LEA leaves its flags alone.
        Instruction qstep = Instr::add_ri(qn, q, step);
        qstep.size = width;
        lat.insert(lat.begin() + static_cast<std::ptrdiff_t>(jcc - 1), qstep);
        lat[jcc].rs1 = qn;                                    // the cmp, one slot later
        std::vector<VReg> args;
        for (CFGBlock* hp : header->predecessors) args.push_back(hp == latch ? qn : q0);
        Instruction ph = Instr::phi(q, args);
        ph.size = width;
        hins.insert(hins.begin(), ph);   // first: the partial unroller takes the IV phi there
        auto& pins = pre->irBlock->instructions;
        pins.insert(pins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(pins)),
                    lea(q0, fromPre, c, width));
        CFG_DEBUG_PRINT("Unroll", "%s: loop@%s compares v%d + %lld: its own IV v%d = {v%d + %lld, +, %lld}\n",
                        cfg.function ? cfg.function->name.c_str() : "?", blockId(header).c_str(),
                        (int)tBase.num(), (long long)tOff, (int)q.num(), (int)fromPre.num(), (long long)c, (long long)step);
        return true;
    }
    return false;
}

// Structure comes from the SHARED recognizer (analyzeAffineIV) rather than being
// re-derived here, so there is one notion of header/preheader/latch/exit.
static size_t canonicalizeLiveOutExitPhis(CFG& cfg, LoopInfo* L, VRegMinter& minter,
                                   const ConstDefIndex& constDefs) {
    AffineIV iv;
    if (!analyzeAffineIV(cfg, L, iv, constDefs)) return 0;
    CFGBlock* header = iv.header;
    CFGBlock* latch  = iv.latch;
    CFGBlock* pre    = iv.preheader;
    CFGBlock* exit   = iv.exit;
    if (!header || !latch || !pre || !exit) return 0;
    if (!header->irBlock || !exit->irBlock) return 0;
    // carriedPhis requires one phi arg per header predecessor, and the exit
    // rewiring assumes the canonical two-entry header.
    if (header->predecessors.size() != 2) return 0;

    const int preIdx = cfgPredSlot(header, pre), latchIdx = cfgPredSlot(header, latch);
    if (preIdx < 0 || latchIdx < 0) return 0;

    // The exit edge carrying the body value.
    const int exitLatchIdx = cfgPredSlot(exit, latch);
    if (exitLatchIdx < 0) return 0;

    const std::unordered_set<VReg> definedInLoop = loopVRegDefs(L);

    // Latch inputs already covered by a header phi need nothing, and the phi run
    // ends where the new phis get spliced in (after the existing ones, so no
    // existing phi index shifts).
    auto& hins = header->irBlock->instructions;
    std::unordered_set<VReg> headerLatchInputs;
    size_t phiEnd = 0;
    for (size_t i = 0; i < hins.size(); ++i) {
        if (hins[i].op != OpRegistry::PHI) break;
        phiEnd = i + 1;
        if (latchIdx < static_cast<int>(hins[i].callArgs.size()))
            headerLatchInputs.insert(hins[i].callArgs[latchIdx]);
    }

    // Every skip below is REPORTED. A canonicalization that silently declines is
    // indistinguishable from one that never ran, and the [UNROLL-REJ] the caller
    // then prints names the exit phi without saying why nothing seeded it.
    static const bool loTrace = kUnrollRecognize.asBool();
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    const bool loReport = loTrace && cfgDebugFnMatches(fnName);
    auto skip = [&](VReg phiRd, VReg body, const char* why) {
        if (loReport)
            std::printf("[UNROLL-LIVEOUT-SKIP] %s loop@%s exitphi v%d body=v%d : %s\n",
                        fnName, blockId(header).c_str(), (int)phiRd.num(), (int)body.num(), why);
    };

    std::vector<Instruction> inserted;
    for (const auto& in : exit->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        if (exitLatchIdx >= static_cast<int>(in.callArgs.size())) continue;
        VReg body = in.callArgs[exitLatchIdx];
        if (!definedInLoop.count(body)) continue;      // not a body live-out
        if (headerLatchInputs.count(body)) continue;   // already a carried value

        // The pre-loop seed: this exit phi's incoming on every NON-latch edge.
        // They must agree, or there is no single value to seed the header phi.
        // Two loops sharing one exit block (a loop and its unswitched `.us`
        // twin) land here: the phi then carries a different value per loop and
        // no single seed is correct for both.
        VReg init = NO_REG;
        bool agree = true;
        for (size_t p = 0; p < in.callArgs.size() && p < exit->predecessors.size(); ++p) {
            if (static_cast<int>(p) == exitLatchIdx) continue;
            VReg a = in.callArgs[p];
            if (init == NO_REG) init = a;
            else if (init != a) { agree = false; break; }
        }
        if (!agree) { skip(in.rd, body, "non-latch exit edges disagree (shared exit block)"); continue; }
        if (init == NO_REG || !x64::isVirtualReg(init)) {
            skip(in.rd, body, "no virtual pre-loop seed on the non-latch edge"); continue;
        }
        // A seed defined inside the loop is a second live-out, not an init.
        if (definedInLoop.count(init)) { skip(in.rd, body, "seed is itself defined in the loop"); continue; }
        // And it has to be available on the preheader edge. For the canonical
        // rotated shape the non-latch exit predecessor IS the guard, which
        // dominates the header -- but prove it rather than assume the shape.
        const CFGBlock* initBlk = nullptr;
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (const Instruction& d : blk->irBlock->instructions)
                if (InstrAccess::getDef(d) == init) { initBlk = blk.get(); break; }
            if (initBlk) break;
        }
        if (!initBlk) { skip(in.rd, body, "seed has no def block in the function"); continue; }
        if (!DominanceAnalysis::dominates(initBlk, header)) {
            skip(in.rd, body, "seed does not dominate the header"); continue;
        }

        std::vector<VReg> args(header->predecessors.size(), NO_REG);
        args[preIdx]   = init;
        args[latchIdx] = body;
        inserted.push_back(Instr::phi(minter.mintLike(body), args));
        headerLatchInputs.insert(body);
    }
    if (inserted.empty()) return 0;
    hins.insert(hins.begin() + phiEnd, inserted.begin(), inserted.end());
    return inserted.size();
}

// Where the latch's LOOP CONTROL begins. Every unroll path REBUILDS the latch rather
// than cloning it, so anything between its phis and this index is loop work those
// paths would drop. Control is the suffix of terminators, compares, the IV step when
// the latch is also the advance block, and register-only defs read only by that
// suffix (a bound's remat or widening). A CFG simplifier that merges a body block into the latch
// produces the other shape: a body store as the latch's first instruction, which the unrolled
// loop must not lose.
// Asked of the latch, and of the IV step's own block when that is the header: every
// partial path ends the cloned work AT the step (it is rewritten to step by U, never
// cloned), so whatever follows the step there must be control too.
// `mentions` must be current: a value's uses are counted in the blocks naming it, the same
// whole-function count a scan per value gives (PHORM_VERIFY takes that too), at that value's cost.
static size_t controlSuffixBegin(const CFG& cfg, const AffineIV& iv, const CFGBlock* blk,
                                 const MentionIndex& mentions) {
    const auto& ins = blk->irBlock->instructions;
    const size_t phis = cfgAfterPhis(*blk->irBlock);
    std::unordered_map<VReg, int> tailUses;
    auto usesIn = [&](VReg d, const CFGBlock* bp) -> int {
        int n = 0;
        if (!bp->irBlock) return n;
        for (const Instruction& in : bp->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                // The IV phi's back edge takes the stepped IV itself: a copy of the step
                // result feeding it is the IV, which every path steps by U, not work.
                if (d == iv.ivStepped && in.rd == iv.ivPhiResult) continue;
                for (VReg a : in.callArgs) if (a == d) ++n;
                continue;
            }
            VRegList u;
            InstrAccess::getUses(in, u);
            for (VReg x : u) if (x == d) ++n;
        }
        return n;
    };
    static const bool verify = kVerify.asBool();
    auto usesOutsideTail = [&](VReg d) -> bool {
        int total = 0;
        for (const CFGBlock* bp : mentions.blocksOf(d)) total += usesIn(d, bp);
        if (verify) {
            int scanned = 0;
            for (const auto& bp : cfg.blocks) scanned += usesIn(d, bp.get());
            if (scanned != total)
                throw std::logic_error("controlSuffixBegin: the mention index misses uses of v" +
                                       std::to_string(d.num()) + " in " + blockId(blk));
        }
        auto it = tailUses.find(d);
        return total != (it == tailUses.end() ? 0 : it->second);
    };
    size_t i = ins.size();
    while (i > phis) {
        const Instruction& in = ins[i - 1];
        // A NOP is a deleted instruction's placeholder: nothing to drop.
        bool control = in.op == OpRegistry::NOP ||
                       isBlockTerminator(in.op) || InstrAccess::isCompareOnly(in.op) ||
                       (iv.advance == blk && static_cast<int>(i - 1) == iv.advanceIdx);
        if (!control && !accessesMemory(in.op) && !InstrAccess::hasSideEffects(in.op)) {
            const VReg d = InstrAccess::getDef(in);
            control = d != NO_REG && x64::isVirtualReg(d) && !usesOutsideTail(d);
        }
        if (!control) break;
        VRegList u;
        InstrAccess::getUses(in, u);
        for (VReg x : u) if (x != NO_REG) ++tailUses[x];
        --i;
    }
    return i;
}

// Every block of L that runs only on some iterations (does not dominate the latch) is an
// arm SSA if-conversion can hoist into a merge it can select at: the loop's rejoins are
// would-be selects, which the rejoin unroller leaves to if-conversion
// (UnrollInfo::rejoinOnlySelects). Asked by the recognizer and by hoistLatchWork, which
// must not reshape a loop the unroller will decline. The merge test matters: arms can be
// hoistable but meet at two phis, so if-conversion keeps the branch, and leaving the loop
// to it would unroll nothing.
static bool conditionalBlocksAreSelectArms(const CFG& cfg, LoopInfo* L, CFGBlock* latch) {
    for (CFGBlock* B : L->blocks) {
        if (B == latch || DominanceAnalysis::dominates(B, latch)) continue;
        size_t ops = 0;
        if (!ssaArmIsHoistable(cfg, *B, ops)) return false;
        static const bool mergeTest = kUnrollArmsMergeTest.asBool();
        if (!mergeTest) continue;
        const char* why = B->successors.size() != 1 ? "arm has several successors"
                                                    : ssaMergeSelectRefusal(*B->successors[0]);
        if (why) {
            static const bool recTrace = kUnrollRecognize.asBool();
            const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
            if (recTrace && cfgDebugFnMatches(fnName))
                std::printf("[UNROLL-ARMS] %s loop@%s: %s is hoistable but not a select arm (%s)\n",
                            fnName, blockId(L->header).c_str(), blockId(B).c_str(), why);
            return false;
        }
    }
    return true;
}

// Where a recognizer reject reports itself under PHORM_UNROLL_RECOGNIZE: the function and
// loop header every [UNROLL-*] line names. The shared IV recognizer emits its own
// [AFFINE-IV-REJ] for the structure/phi/step/bound gates it owns.
struct UnrollRecognizeLog {
    bool trace = false;
    const char* fnName = "?";
    const char* hlabel = "";

    // Narrowed by PHORM_CFG_DEBUG_FN + stamped with the function name (see
    // the matching [AFFINE-IV-REJ] site in analyses/affine_iv.cpp).
    bool active() const { return trace && cfgDebugFnMatches(fnName); }
    bool reject(const char* why) const {
        if (active())
            std::printf("[UNROLL-REJ] %s loop@%s : %s\n",
                        fnName, hlabel, why);
        return false;
    }
};

// The latch (and, when the IV step lives there, the header) must hold nothing but loop
// control, since the unroll paths rebuild them. Returns the reject reason, or nullptr.
const char* unrollLatchRejection(const CFG& cfg, const AffineIV& iv, const MentionIndex& mentions,
                                 const UnrollRecognizeLog& log) {
    CFGBlock* header    = iv.header;
    CFGBlock* latch     = iv.latch;
    CFGBlock* advBlk    = iv.advance;
    const auto& hins    = header->irBlock->instructions;

    // ---- Unroll-only transform preconditions layered on the IV shape ----

    // The latch is rebuilt, never cloned (see controlSuffixBegin). Work that the
    // pre-recognition hoist could not move out would be dropped, so decline. A latch
    // phi is a def the rebuild drops just the same; hoistLatchWork collapses the
    // trivial ones, and any that survive leave their readers with no definition.
    if (latch != header && cfgAfterPhis(*latch->irBlock) != 0)
        return "latch carries a phi (the rebuilt latch would drop its def)";
    if (latch != header && controlSuffixBegin(cfg, iv, latch, mentions) != 0)
        return "latch carries loop work (not hoistable into a straight-line predecessor)";

    // The same rule for the header when the IV step is there: the cloned work slice ends
    // AT the step, so work after it would run once per U iterations -- and when that work
    // reads the step's result, the in-place rewrite to `+ U` changes its value too
    // (`j = i + 1 ; a[i] = j ; i = j` would unroll 8x into ONE store of `i + 8`;
    // unroll_step_first_selftest).
    if (advBlk == header && iv.advanceIdx >= 0) {
        const size_t ctl = controlSuffixBegin(cfg, iv, header, mentions);
        if (ctl > static_cast<size_t>(iv.advanceIdx)) {
            if (log.active())
                std::fprintf(stderr, "[UNROLL-REJ-STEP] %s loop@%s : step [%d] %s, ivStepped=v%d, "
                             "control begins at [%zu] %s\n", log.fnName, log.hlabel, iv.advanceIdx,
                             renderInstr(hins[static_cast<size_t>(iv.advanceIdx)]).c_str(),
                             (int)iv.ivStepped.num(), ctl,
                             ctl < hins.size() ? renderInstr(hins[ctl]).c_str() : "<end>");
            if (log.active())
                for (size_t w = static_cast<size_t>(iv.advanceIdx) + 1; w < ctl; ++w)
                    std::fprintf(stderr, "[UNROLL-REJ-STEP]   work [%zu] %s\n", w,
                                 renderInstr(hins[w]).c_str());
            return "loop work after the IV step in the header";
        }
    }
    return nullptr;
}

// Classify each body block by WHY it has more than one successor, and record the early
// exits. Returns the reject reason, or nullptr.
const char* classifyUnrollBodyExits(const CFG& cfg, LoopInfo* L, CFGBlock* latch, UnrollInfo& out,
                                    const UnrollRecognizeLog& log) {

    // Single exit (clone safety): every loop block except the latch must keep
    // control INSIDE the loop -- no early loop exit. Internal control flow (an
    // if/else for a round-dependent branch) is allowed: a block with >1 successor
    // marks the body as multi-block. The single-block flat transform and
    // partial unroll both bail when multiBlockBody is set; the full-unroll
    // multi-block path clones the whole region (a narrowing-cast overflow
    // branch included).
    // Classify each body block by WHY it has more than one successor, because
    // the two reasons need different machinery (see UnrollInfo::multiBlockBody):
    // a REJOINING branch needs the full region clone, an early EXIT needs only an
    // extra out-edge per copy.
    out.multiBlockBody = false;
    out.rejoinBody = false;
    out.earlyExitBody = false;
    out.earlyExits.clear();
    for (CFGBlock* B : L->blocks) {
        if (B == latch) continue;
        size_t inLoop = 0, outLoop = 0;
        CFGBlock* target = nullptr;
        for (CFGBlock* s : B->successors) {
            if (L->contains(s)) { ++inLoop; continue; }
            ++outLoop;
            target = s;
        }
        if (outLoop > 0) {
            // Only the simple shape: the block still continues into the loop on
            // exactly one edge and leaves on exactly one. Anything else (two
            // out-edges, or a block that ONLY leaves) is a CFG this transform
            // has no reason to guess at.
            if (outLoop != 1 || inLoop != 1)
                return "body block exits loop in an unsupported shape";
            if (!target || !target->irBlock)
                return "early-exit target has no block";
            out.earlyExitBody = true;
            out.earlyExits.push_back({ B, target });
            if (log.active()) {
                std::string blocks;
                for (CFGBlock* X : L->blocks) {
                    if (!blocks.empty()) blocks += " ";
                    blocks += blockId(X);
                    if (X == L->header) blocks += "(hdr)";
                    if (X == latch)     blocks += "(latch)";
                }
                std::fprintf(stderr,
                    "[UNROLL-EE] %s loop@%s : early exit %s -> %s ; blocks = %s\n",
                    log.fnName, log.hlabel,
                    blockId(B).c_str(), blockId(target).c_str(),
                    blocks.c_str());
            }
            continue;   // NOT a rejoin: do not set multiBlockBody for this block
        }
        // Reached only when every successor stays in the loop, so >1 of them is a
        // genuine in-loop branch whose arms rejoin -- the one shape that needs
        // join reconstruction. Both flags are set: `rejoinBody` for the callers
        // asking about the JOIN, `multiBlockBody` because the flat header-only
        // path cannot express this either.
        if (B->successors.size() != 1) {
            out.rejoinBody = true;
            out.multiBlockBody = true;
        }
    }
    if (out.rejoinBody) out.rejoinOnlySelects = conditionalBlocksAreSelectArms(cfg, L, latch);
    return nullptr;
}

// The body-contains-a-call gate. Returns the reject reason, or nullptr.
const char* unrollCallRejection(LoopInfo* L) {
    // Refuse a loop whose body contains a call -- but only when `unroll-calls`
    // is OFF. It is ON by default, so this is an escape hatch, not the normal
    // path. The preemption check is exempt (`!isPreemptCheck` below), which is
    // what lets actor loops strip-mine.
    //
    // Exempting the preemption check is safe for PARTIAL unroll but NOT for
    // FULL unroll, which clones the check into straight-line code belonging to
    // no loop, where Ssa::ReductionCost cannot see it and every clone keeps
    // IRGen's flat placeholder. fullUnrollGateAccepts refuses a loop carrying a
    // preemption check for exactly this reason -- see the comment there.
    //
    // With `unroll-calls` ON, what a blanket refusal would stand in for is
    // handled on its own terms:
    //
    //   PRESSURE -- computeUnrollFactor gates on the callee-saved sub-budget
    //     (`acrossCall=n/k` in its trace): a value live across a full-clobber
    //     call has ~8 seats, not 15. Without it, a body that is one call to a
    //     large #asm block would unroll and more than double its stack traffic.
    //   CLONE-SAFETY (a) -- a cloned instruction's def joins `dep`, so a
    //     call whose args do not involve the IV has its RESULT renamed per copy.
    //   CLONE-SAFETY (b) -- a load re-executes per copy when the body writes
    //     memory, because unrolling concatenates copies and turns a
    //     load-then-store body into a store->load round trip.
    //
    // NOTE the cost model charges a call its EMITTED SIZE here, not its
    // callee's work (see loopBodyCostFolded). That is right for a
    // code-size budget and is why a tiny callee unrolls; a loop whose body is
    // one call to a huge callee is held back by the pressure gate instead.
    static const bool allowCalls = kUnrollCalls.asBool();
    if (!allowCalls) {
        for (CFGBlock* B : L->blocks) {
            if (!B->irBlock) continue;
            for (auto& in : B->irBlock->instructions)
                if (InstrAccess::isFullClobberCall(in.op) && !InstrAccess::isPreemptCheck(in) &&
                    !InstrAccess::isSuspendBookkeeping(in))
                    return "call in loop";
        }
    }
    return nullptr;
}

// Multi-block also when the body spans more than the header even WITHOUT a
// branch: a single-successor chain `header -> work -> advance` (e.g. an
// inlined `_rotl` splices its body as a separate block) still splits the work
// across blocks, and the flat path clones ONLY the header -> it would drop the
// work block. Route any body with >1 block to the region clone.
// (classifyUnrollBodyExits sets multiBlockBody on a >1-successor branch; this
// catches the chain.)
void markUnrollMultiBlockBody(const CFG& cfg, LoopInfo* L, const AffineIV& iv, UnrollInfo& out) {
    CFGBlock* header = iv.header;
    CFGBlock* latch  = iv.latch;
    CFGBlock* exit   = iv.exit;
    CFGBlock* advBlk = iv.advance;
    // `advance` may be excluded from the body-block count ONLY when it is a
    // PURE IV-advance: nothing but the `i_next = i + step` at advanceIdx plus
    // the block terminator. The flat (header-only) unroll clones only the
    // header's work and re-threads the IV through `advance`; it drops any OTHER
    // instruction that lives in the advance block. When the recognizer picks a
    // block that ALSO carries real work as the advance -- e.g. an inlined
    // `arr[i]` whose load + accumulate lands in the same block the IV increment
    // does -- that work must be replicated per copy, so route to the region
    // clone (the flat path would drop the accumulate).
    bool advancePure = advBlk && advBlk != header && advBlk->irBlock;
    if (advancePure) {
        const auto& ai = advBlk->irBlock->instructions;
        for (size_t i = 0; i < ai.size(); ++i) {
            if (static_cast<int>(i) == iv.advanceIdx) continue;   // the IV step itself
            if (isBlockTerminator(ai[i].op)) continue;             // block terminator
            advancePure = false;                                  // real work in advance
            break;
        }
    }
    int bodyBlockCount = 0;
    for (CFGBlock* B : L->blocks) {
        if (B == latch) continue;
        if (B == advBlk && advancePure) continue;   // exclude ONLY a pure IV-advance
        ++bodyBlockCount;
    }
    if (bodyBlockCount > 1) out.multiBlockBody = true;
    if (cfgDebugActive()) {
        std::string bl;
        for (CFGBlock* B : L->blocks) { bl += blockId(B); bl += ' '; }
        CFG_DEBUG_PRINT("UNROLL-DBG",
            "%s: header=%s latch=%s advBlk=%s(pure=%d) exit=%s | L->blocks=[%s] bodyBlockCount=%d multiBlockBody=%d\n",
            cfg.function->name.c_str(),
            blockId(header).c_str(), blockId(latch).c_str(),
            blockId(advBlk).c_str(), (int)advancePure,
            blockId(exit).c_str(), bl.c_str(), bodyBlockCount,
            (int)out.multiBlockBody);
    }
}

// Loop-carried phis. Returns the reject reason, or nullptr.
const char* collectUnrollCarriedPhis(const AffineIV& iv, UnrollInfo& out) {
    CFGBlock* header    = iv.header;
    CFGBlock* preheader = iv.preheader;
    CFGBlock* latch     = iv.latch;
    const int phiIdx    = iv.ivPhiIdx;
    const auto& hins    = header->irBlock->instructions;

    // --- Loop-carried phis ---
    // Every non-IV header phi is a loop-carried value: phiResult, its preheader
    // input (initInput) and its back-edge input (latchInput = the body value
    // carried). BOTH paths thread them -- full unroll copy->copy, partial unroll
    // serially through the main loop and again through the runtime remainder;
    // partial declines only the do-while shape (a direct out-of-loop use with no
    // matching exit phi).
    out.carriedPhis.clear();
    for (size_t i = 0; i < hins.size(); ++i) {
        if (hins[i].op != OpRegistry::PHI || static_cast<int>(i) == phiIdx)
            continue;
        const auto& phi = hins[i];
        if (phi.callArgs.size() != header->predecessors.size())
            return "carried phi arg/pred count mismatch";
        const VReg fromPre = cfgPhiArgFrom(phi, header, preheader);
        const VReg fromLatch = cfgPhiArgFrom(phi, header, latch);
        if (fromPre == NO_REG || fromLatch == NO_REG)
            return "carried phi missing preheader/latch edge";
        UnrollInfo::CarriedPhi c;
        c.phiResult = phi.rd;
        c.initInput = fromPre;
        c.latchInput = fromLatch;
        out.carriedPhis.push_back(c);
    }
    return nullptr;
}

// Match each live exit phi to a carried value (by shared latch input), filling
// out.carriedExitPhis and `carriedExitSet`.
void classifyUnrollExitPhis(LoopInfo* L, const AffineIV& iv, UnrollInfo& out,
                            std::unordered_set<VReg>& carriedExitSet, const UnrollRecognizeLog& log) {
    CFGBlock* exit  = iv.exit;
    CFGBlock* latch = iv.latch;
    // --- Exit-phi classification ---
    // A live exit phi whose latch-edge input matches a carried value's latch
    // input is that value's loop-closed merge -> full unroll rewires it to the
    // last copy's output (carriedExitPhis). Every OTHER exit phi must be
    // transitively dead (the rotated-while IV merge chain) -> erased.
    out.carriedExitPhis.clear();
    out.deadExitPhiVRegs.clear();
    for (auto& in : exit->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        const VReg latchIn = cfgPhiArgFrom(in, exit, latch);   // the back-edge arg
        int ci = -1;
        for (size_t c = 0; c < out.carriedPhis.size(); ++c)
            if (out.carriedPhis[c].latchInput == latchIn) { ci = static_cast<int>(c); break; }
        // This is THE decisive line for a "live loop-closed phi not matched
        // to a carried value" reject: it names the exit phi, its latch-edge
        // input, and every carried latch input it was compared against.
        // CFG_DEBUG_PRINT self-gates on cfgDebugActive(), so it would be
        // unreachable under PHORM_UNROLL_RECOGNIZE, the flag that explains
        // rejects. Emit it under either gate, matching the [UNROLL-REJ]
        // narrowing.
        //
        // The match above is RAW equality on latchInput while this prints
        // resolveCopy() of both sides, so a reject whose resolved columns
        // AGREE while the raw columns differ names a copy the matcher did
        // not see through.
        const bool exitPhiTrace = cfgDebugActive() || log.active();
        if (exitPhiTrace) {
            std::string carried;
            for (size_t c = 0; c < out.carriedPhis.size(); ++c)
                carried += " v" + std::to_string(static_cast<int>(out.carriedPhis[c].latchInput.num())) +
                           "(resolved v" + std::to_string(resolveCopy(L, out.carriedPhis[c].latchInput).num()) + ")";
            std::printf("[UNROLL-EXITPHI] %s loop@%s exitphi v%d latchIn=v%d "
                        "(resolved v%d) match=%d carried:%s\n",
                        log.fnName, log.hlabel, (int)in.rd.num(), (int)latchIn.num(),
                        (int)resolveCopy(L, latchIn).num(), ci, carried.c_str());
        }
        if (ci >= 0) {
            UnrollInfo::CarriedExitPhi ce;
            ce.exitPhiResult = in.rd;
            ce.carriedIdx = ci;
            out.carriedExitPhis.push_back(ce);
            carriedExitSet.insert(in.rd);
        }
    }
}

// The remaining (non-carried) exit phis must be transitively dead. Returns the reject
// reason, or nullptr.
const char* unrollExitPhiRejection(CFG& cfg, CFGBlock* exit, UnrollInfo& out,
                                   const std::unordered_set<VReg>& carriedExitSet) {
    static const bool deadExitTolerance =
        !kUnrollNoDeadexit;
    if (!deadExitTolerance) {
        for (auto& in : exit->irBlock->instructions)
            if (in.op == OpRegistry::PHI && !carriedExitSet.count(in.rd))
                return "exit has non-carried loop-closed phi (tolerance off)";
    } else if (!exitPhisTransitivelyDead(cfg, exit, out.deadExitPhiVRegs, carriedExitSet)) {
        // An EARLY-EXIT body is exempt: a live loop-closed phi here is not an
        // unhandled value, it is precisely what the early-exit path merges. It
        // extends every existing exit phi with one edge per copy, carrying the
        // value that copy would have exited with (e.g. a search loop's `j`,
        // live out for `if (j == nlen)`).
        //
        // Only exempt when the exit block IS the early-exit target, since that
        // is the block whose phis the transform rewrites. A live phi anywhere
        // else is still unhandled.
        bool eeCoversExit = out.earlyExitBody;
        if (eeCoversExit) {
            for (const auto& ee : out.earlyExits)
                if (ee.target != exit) { eeCoversExit = false; break; }
        }
        if (!eeCoversExit)
            return "exit has LIVE loop-closed phi not matched to a carried value";
    }
    return nullptr;
}

// Carry the recognized affine IV into the UnrollInfo result. The bound reg
// is stored with UnrollInfo's -1 sentinel (AffineIV uses NO_REG for "no reg,
// constant bound").
void fillUnrollInfoFromIV(LoopInfo* L, AffineIV& iv, UnrollInfo& out) {
    static_cast<LoopShape&>(out) = LoopShape{L, iv.header, iv.preheader, iv.advance, iv.latch, iv.exit};
    out.ivPhiIdx = iv.ivPhiIdx;
    out.ivPhiResult = iv.ivPhiResult;
    out.ivInit = iv.ivInit;
    out.ivStepped = iv.ivStepped;
    out.advanceIdx = iv.advanceIdx;
    out.step = iv.step;
    out.unrollCmp = iv.cmpKind;
    out.boundIsConst = iv.boundIsConst;
    out.boundReg = iv.boundReg;
    out.boundConst = iv.boundConst;
    out.boundRematChain = std::move(iv.boundRematChain);
    out.initConst = iv.initConst;
    out.initIsConst = iv.initIsConst;
    out.boundResolvedConst = iv.boundResolvedConst;
    out.boundResolvesToConst = iv.boundResolvesToConst;
}

bool recognizeUnrollableLoop(CFG& cfg, LoopInfo* L, UnrollInfo& out, const ConstDefIndex& constDefs,
                             const MentionIndex& mentions) {
    if (!L || !L->header || !L->header->irBlock) return false;

    // Diagnostic: under PHORM_UNROLL_RECOGNIZE, report WHY a loop is rejected on
    // an unroll-only gate.
    static const bool recTrace = kUnrollRecognize.asBool();
    // `blockId` returns BY VALUE, so it must be bound before `.c_str()` is taken
    // -- `const char* x = blockId(b).c_str()` compiles and dangles.
    const std::string hlabelS = blockId(L->header);
    UnrollRecognizeLog log;
    log.trace = recTrace;
    log.hlabel = hlabelS.c_str();
    log.fnName = cfg.function ? cfg.function->name.c_str() : "?";

    // Innermost only. Nested loops are unroll-and-jam territory.
    if (!L->children.empty()) return log.reject("not innermost (has child loops)");

    // Shared affine-IV recognition: structure (single back-edge / preheader /
    // latch-exit), IV phi, constant step, and the exit bound (remat chain + const
    // resolution). ONE recognizer, shared with IndVarSimplify -- see
    // analyses/affine_iv.{h,cpp}.
    AffineIV iv;
    if (!analyzeAffineIV(cfg, L, iv, constDefs)) return log.reject("not a canonical affine IV loop");

    if (const char* why = unrollLatchRejection(cfg, iv, mentions, log)) return log.reject(why);
    if (const char* why = classifyUnrollBodyExits(cfg, L, iv.latch, out, log)) return log.reject(why);
    if (const char* why = unrollCallRejection(L)) return log.reject(why);
    markUnrollMultiBlockBody(cfg, L, iv, out);
    if (const char* why = collectUnrollCarriedPhis(iv, out)) return log.reject(why);

    std::unordered_set<VReg> carriedExitSet;
    classifyUnrollExitPhis(L, iv, out, carriedExitSet, log);
    if (const char* why = unrollExitPhiRejection(cfg, iv.exit, out, carriedExitSet)) return log.reject(why);

    fillUnrollInfoFromIV(L, iv, out);
    return true;
}

// cfgRemapReg / cfgCloneRemap / cfgMakeBlock / NewCfgBlock / PhiFixup /
// applyPhiFixups live in cfg_edit.h, shared with tail_recursion.cpp.

// The physregs anything in `body` writes: ASM_BLOCK outputs AND every opcode's
// implicit defs -- a CALL's caller-saved set, its return registers among them. Via
// the shared `InstrAccess::writtenPhysRegs`, not an asm-only set: the asm-only
// one is what let a SysV register-pair return capture (`COPY v, rax` / `COPY v,
// rdx` after a CALL) look loop-invariant.
static PhysRegSet unrollBodyWrittenPhys(const InstrVec& body, const Function* fn) {
    PhysRegSet written;
    if (!fn) return written;
    for (const auto& in : body) written |= InstrAccess::writtenPhysRegs(in, *fn);
    return written;
}

// Is `in` a `COPY <vreg>, <phys>` reading a physreg the body writes? Such a copy
// captures a value some instruction of THIS iteration produced -- an ASM_BLOCK's
// output marshal, or a CALL's result delivered in its return registers -- so every
// unrolled copy needs its own read. Its only use is a physreg, which is never in
// the unroller's vreg `dep` set, so without this it classifies as loop-invariant,
// is emitted once, and every copy reads copy 0's registers (or whatever a later
// call left there).
static bool capturesBodyWrittenPhys(const Instruction& in, const Function* fn, PhysRegSet written) {
    const VReg d = InstrAccess::getDef(in);
    if (in.op != Op::COPY || !x64::isVirtualReg(d) || !x64::isPhysicalIndex(in.rs1))
        return false;
    const int p = hwIndex(in.rs1);
    return p < static_cast<int>(kFileSpan) && written.contains(InstrAccess::isXmmVirtual(d, fn) ? physVec(p) : physGpr(p));
}

// The flags are a dependency the vreg classifier cannot see: a flag reader (CMOVcc,
// SETcc, ADC) reads the last flag writer before it in `body`. A reader of a per-copy
// writer is per-copy -- if-conversion's `cmp x, 0 ; cmove v, c1, c2` with constant arms
// has only invariant register operands, and emitted once it read whatever flags the
// copies left. A per-copy reader needs its writer re-run in its own copy too. True when
// it marked anything.
static bool cloneAlongFlags(const InstrVec& body, const Function* fn, std::vector<char>& needClone) {
    if (!fn) throw std::logic_error("cloneAlongFlags: a body with no function");
    bool changed = false;
    size_t writer = body.size();
    for (size_t i = 0; i < body.size(); ++i) {
        if (writer < body.size() && InstrAccess::flagUses(body[i], *fn) != 0) {
            if (needClone[writer] && !needClone[i]) { needClone[i] = 1; changed = true; }
            if (needClone[i] && !needClone[writer]) { needClone[writer] = 1; changed = true; }
        }
        if (InstrAccess::flagDefs(body[i], *fn) != 0) writer = i;
    }
    return changed;
}

// May read memory and is not already per-copy for a side effect: neither pure nor
// side-effecting. Broader than mem_access.h's isMemLoad, which leaves out the ARITH_RM
// `op reg, [mem]` family -- a read all the same.
static bool unrollIsMemLoad(Op op) {
    return !InstrAccess::isPure(op) && !InstrAccess::hasSideEffects(op);
}

// Which instructions of a flat body every unrolled copy must re-execute (1 in the result),
// for the flat unrollers (unrollOne, fullUnrollConstTrip): whatever (transitively) depends on
// the IV or a carried value, or has a side effect (a store). The rest are loop-INVARIANT and
// computed once, shared from copy 0 -- a hoisted FP-constant materialization chain
// MOV_RI->MOVQ_XR->MOVSD_RR, a scalar `a`. Replicating an invariant CONSTANT miscompiles:
// full cloning makes U rematerializable const chains, which hoistRematChains (step 2.35)
// then lifts and the per-copy uses bind to the wrong one. Sharing is also the hand-written
// unroll's shape: one constant, reused. A shared invariant
// becomes live across the copies; the colourer keeps it (it simply does not coalesce a value
// that is still used downstream). Uses are gathered from the canonical class-agnostic
// classifier (InstrAccess::getAllUses -- the GPR uses plus the FP value operands, in one call).
//
// The dep seed MUST include every carried phi result, else the accumulator update reads the
// carried phi (not the IV) and would be misclassified as a shared invariant.
static std::vector<char> unrollPerCopyWork(const InstrVec& work, const Function* fn,
                                           const UnrollInfo& info) {
    std::unordered_set<VReg> dep;
    dep.insert(info.ivPhiResult);
    for (auto& c : info.carriedPhis) dep.insert(c.phiResult);
    std::vector<char> needClone(work.size(), 0);
    // The physregs this body WRITES; a `COPY <vreg>, <phys>` reading one is a
    // per-iteration capture (`capturesBodyWrittenPhys`).
    const PhysRegSet bodyWritten = unrollBodyWrittenPhys(work, fn);
    // Does this body WRITE memory? Unrolling CONCATENATES copies, so copy 0's store is
    // followed by copy 1's load whatever the order inside one copy: a body of
    // `load *p; add; store *p` is a read-modify-write round trip once the copies are laid
    // end to end. A struct-field read `s += ps[i].x` is the in-iteration form: it lowers to
    // load-element -> STORE-to-temp -> LOAD-field-from-temp, and the temp load reads a FIXED
    // address, so it LOOKS invariant.
    //
    // A memory-writing CALL counts: `lock(mp); *pcell = *pcell + 1; unlock(mp);` must not
    // unroll to one load and one add followed by U bare re-stores of the same value.
    //
    // The writers are mayClobberMemory's, not a list of this pass's own. A store-or-call list
    // misses the struct copy: MEM_COPY writes memory but carries no base position, so
    // isMemStore answers false (isAggregateMemOp), and `P p = ps[i]; s += p.x` would share
    // copy 0's field loads from the copy's one stack slot. The preemption
    // check and its set-suspend bracket (the runtime's record of where the actor is) are the
    // calls known to write nothing the body reads.
    bool bodyWritesMemory = false;
    for (size_t i = 0; i < work.size() && !bodyWritesMemory; ++i)
        if (mayClobberMemory(work[i].op) && !InstrAccess::isPreemptCheck(work[i]) &&
            !InstrAccess::isSuspendBookkeeping(work[i]))
            bodyWritesMemory = true;

    // A forward pass settles the vreg channel (a flat body is straight-line SSA); the
    // flags channel (cloneAlongFlags) can mark an earlier writer, so repeat until stable.
    for (bool changed = true; changed; ) {
        changed = false;
        VRegList uses;
        for (size_t i = 0; i < work.size(); ++i) {
            uses.clear();
            InstrAccess::getAllUses(work[i], uses);
            bool usesDep = false;
            for (VReg u : uses) if (dep.count(u)) { usesDep = true; break; }
            VReg d = InstrAccess::getDef(work[i]);
            if (usesDep && d != NO_REG) dep.insert(d);
            // A `COPY <phys>, <vreg>` is an ASM_BLOCK input marshal --
            // it PINS the phys before the block reads it. Even when the src
            // is loop-invariant, EACH cloned iteration's ASM_BLOCK needs its
            // own marshal or the pin isn't re-established (scratch uses
            // between iters clobber the phys). Force-clone marshal COPYs.
            const bool isMarshalCopy = (work[i].op == Op::COPY &&
                                        x64::isPhysicalIndex(d));
            // The output side, and the SysV register-pair return: a `COPY
            // <vreg>, <phys>` reading a physreg this body WRITES captures that
            // iteration's value -- an ASM_BLOCK's output marshal, or a CALL's
            // result in RAX:RDX (e.g. a 12-byte struct; Win64 returns the same
            // aggregate through a hidden pointer). Its only use is a physreg, so it
            // matches neither `usesDep` (physregs are never in `dep`) nor
            // `isMarshalCopy` (which tests the DEF); unflagged it would be treated
            // as loop-invariant, emitted once, and every copy would read copy 0's
            // registers.
            const bool isPhysCapture =
                capturesBodyWrittenPhys(work[i], fn, bodyWritten);
            // Consumers of the captured value must be renamed onto each copy's
            // own def, so the def joins `dep` exactly as a usesDep def would.
            if (isPhysCapture && d != NO_REG) dep.insert(d);
            // A LOAD must re-execute per copy once anything in the body writes
            // memory: its address being loop-invariant makes it look invariant
            // to a vreg-only dep tracker, but its VALUE is not -- the previous
            // copy just stored to it. An IV-dependent load is already cloned via
            // usesDep, so this only adds the invariant-address ones, and
            // re-loading the same address per copy is exactly what the rolled
            // loop did. Without a write, the same address holds the same value
            // in every copy, and one shared load is the cheaper right answer.
            const bool reloadPerCopy =
                bodyWritesMemory && unrollIsMemLoad(work[i].op);

            if (!needClone[i] && (usesDep || isMarshalCopy || isPhysCapture || reloadPerCopy ||
                                  InstrAccess::hasSideEffects(work[i].op))) {
                needClone[i] = 1;
                changed = true;
            }

            // ANYTHING CLONED DEFINES A PER-COPY VALUE, so its def has to join
            // `dep` -- not just the IV-dependent defs handled above. Every copy
            // re-executes the instruction and produces a DIFFERENT result, so a
            // consumer that is not itself cloned and renamed would keep reading
            // copy 0's.
            //
            // Only the side-effect arm needs this, because the other three arms
            // all feed `dep` already. A CALL whose arguments do not involve the
            // IV is that case: cloned for its side effects, never marked
            // IV-dependent, so without this the `mov vN, <callResult>` capturing
            // its return would be judged loop-invariant, dropped from copies
            // 1..U-1, and every copy would store through copy 0's pointer
            // (`for i { int* s = push_empty(&sa); *s = i*3; }`).
            //
            // Physregs stay out of `dep`, which the marshal arms above rely on
            // (they classify by physreg-ness, and a physreg in `dep` would make
            // every later reader look IV-dependent).
            if (needClone[i] && d != NO_REG && x64::isVirtualReg(d) && dep.insert(d).second)
                changed = true;
        }
        if (cloneAlongFlags(work, fn, needClone)) changed = true;
    }
    return needClone;
}

// Build a Jcc to a block. Both unrollers synthesize the same guard/latch
// branches, so this is shared rather than re-derived.
//
// Condition INVERSION deliberately does NOT live here -- it is `invertJccOp`
// (op_registry.h), so the table exists in one place.
static Instruction unrollJccTo(Op op, BasicBlock* t) {
    Instruction i{op};
    i.targetBlock = t;
    return i;
}

// ---- What both partial unrollers (unrollOne, unrollOneRegionClone) build the same way.
// Each takes the IV's step, +1 or -1: a count-down loop is the same transform with the
// signs flipped, and keeping the arithmetic here is what keeps the two from disagreeing.

// The width the loop steps its IV at (its advance's), which every value derived from the
// IV must match: a 32-bit `int` IV wraps where a full-word copy would not. Strict SSA gives
// the stepped IV one def, the loop's advance, so the loop's blocks hold it -- searched there,
// not across the function once per unrolled loop (growth exponent 1.93 on a generated program
// of byte scans).
static uint8_t unrollIvWidth(const UnrollInfo& info) {
    const VReg ivStepped = info.ivStepped;
    for (const CFGBlock* b : info.loop->blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (InstrAccess::getDef(in) == ivStepped) return in.size;
    }
    return 0;
}

static Instruction unrollCmp(VReg a, VReg b, uint8_t width) {
    Instruction c = Instr::cmp_rr(a, b);
    c.size = width;
    return c;
}

// `rd = iv + k*step` at the IV's width: copy k's induction value, and with k == U the
// unrolled loop's own step.
static Instruction unrollIvOffset(VReg rd, VReg iv, int64_t k, int64_t step, uint8_t width) {
    Instruction a = Instr::add_ri(rd, iv, k * step);
    a.size = width;
    return a;
}

// The loop bound as a register defined in the block `out` ends: the bound register
// itself, its invariant def chain re-materialized there when that def lives inside the
// loop (so it dominates the split), or a constant bound materialized there.
static VReg unrollBoundReg(const UnrollInfo& info, VReg like, VRegMinter& minter, InstrVec& out) {
    if (info.boundIsConst) {
        const VReg n = minter.mintLike(like);
        out.push_back(Instr::mov_ri(n, info.boundConst));
        return n;
    }
    VReg n = info.boundReg;
    if (info.boundRematChain.empty()) return n;
    std::unordered_map<VReg, VReg> RM;
    for (const Instruction& src : info.boundRematChain) {
        Instruction c = cfgCloneRemap(src, RM);   // earlier-chain defs remapped, leaves kept
        const VReg oldDef = InstrAccess::getDef(src);
        c.rd = minter.mintLike(oldDef);
        RM[oldDef] = c.rd;
        out.push_back(c);
    }
    return cfgRemapReg(n, RM);
}

// The bound as a constant: an immediate in the latch test, or a register its
// recognizer resolved to one (a MOV_RI-defined CMP_RR bound).
static bool unrollBoundIsConst(const UnrollInfo& info) {
    return info.boundIsConst || info.boundResolvesToConst;
}
static int64_t unrollBoundConst(const UnrollInfo& info) {
    return info.boundIsConst ? info.boundConst : info.boundResolvedConst;
}

// The header's WORK slice [firstWork, workEnd), shared by the partial and full unrollers:
// past every phi (the IV and the carried values are threaded, never cloned) and up to the
// FIRST TERMINATOR, not the first JMP. Scanning for the JMP is right only while the header
// ends in a lone `jmp advance`; a SINGLE-BLOCK loop ends `[work][cmp][jcc header][jmp exit]`,
// and scanning for the JMP would put its compare and back edge into every copy. On such a loop the IV
// advance lives here too and is loop CONTROL, rewritten or dropped rather than cloned, so
// the slice ends before it (which also drops the compare after it). False when no work
// precedes the terminator.
static bool unrollWorkSlice(const UnrollInfo& info, size_t& firstWork, size_t& workEnd) {
    const BasicBlock& header = *info.header->irBlock;
    firstWork = cfgAfterPhis(header);
    workEnd = InstrAccess::firstTerminatorPos(header.instructions);
    if (info.advance == info.header && info.advanceIdx >= 0)
        workEnd = std::min(workEnd, static_cast<size_t>(info.advanceIdx));
    return workEnd >= firstWork;
}

// The U-way loop's bound, a 64-bit value (see emitUnrollGuard).
static VReg unrollMintMainBound(VRegMinter& minter, Op contOp) {
    return minter.mint(8, isSignedOrderedJump(contOp));
}

// An ascending SIGNED inclusive test (`i <= n`) admits n == TYPE_MAX, and there the main
// loop's last advance wraps -- so its narrow IV cannot be proven wrap-free and is never
// widened (a movsxd per index). The remainder is the rolled loop and wraps
// exactly as the source does, so n > TYPE_MAX - step is sent there by a guard on n itself,
// which SCEV's guarded-bound path finds dominating the main loop. Not for a constant bound
// (SCEV reads its nmain's range directly) nor a 64-bit test (nothing to widen).
//
// An UNSIGNED latch needs a headroom guard whatever its bound: the U-way loop's bound
// `n - (U-1)*step` is compared unsigned, so for an n under (U-1)*step it wraps to a huge
// value and the guard would admit the U-way loop to run off the end. The guard sends such an
// n to the rolled loop.
static bool unrollNeedsHeadroomGuard(const UnrollInfo& info, Op contOp, uint8_t cmpWidth) {
    if (contOp == Op::X86_JB || contOp == Op::X86_JBE || contOp == Op::X86_JA || contOp == Op::X86_JAE)
        return true;
    return contOp == Op::X86_JLE && info.step > 0 && cmpWidth >= 1 && cmpWidth <= 4 &&
           !unrollBoundIsConst(info);
}

// The counted exit's continue test is INCLUSIVE in the IV's direction: `i <= n` stepping
// up, `j >= b` stepping down, signed or unsigned. Under wrap semantics such a loop never
// leaves by that test when the bound is the type's extreme, so its trip count is not
// computable without assuming the IV does not wrap. LLVM's runtime unroller needs exactly
// that count (`SE->getExitCount(L, Latch)`, LoopUnrollRuntime.cpp), so under -fwrapv it
// unrolls such an early-exit loop with no guard and no remainder, every copy keeping its
// exits -- clang's insertion_sort, which pays +2.5% for that shape where the remainder
// form costs +31%.
static bool countedExitInclusive(const UnrollInfo& info) {
    if (!info.latch || !info.header) return false;
    const Op cont = latchContinueJcc(info.latch->irBlock, info.header->irBlock);
    if (info.step > 0) return cont == Op::X86_JLE || cont == Op::X86_JBE;
    if (info.step < 0) return cont == Op::X86_JGE || cont == Op::X86_JAE;
    return false;
}

// An exit phi's inputs on every edge but the latch's: the loop-skip (0-trip guard) edges,
// which keep their values when a transform rewires the latch edge. Positional to `exit`'s
// predecessors, read BEFORE any surgery. A phi with fewer inputs than `exit` has predecessors
// is malformed SSA, not a shape to guess about.
static std::vector<std::pair<BasicBlock*, VReg>> exitPhiGuardEdges(const Instruction& phi,
                                                                   const CFGBlock* exit,
                                                                   const CFGBlock* latch) {
    if (phi.callArgs.size() < exit->predecessors.size()) {
        throw std::logic_error("loop unroll: exit phi `" + renderInstr(phi) + "` has "
            + std::to_string(phi.callArgs.size()) + " inputs for "
            + std::to_string(exit->predecessors.size()) + " predecessors of " + blockId(exit));
    }
    std::vector<std::pair<BasicBlock*, VReg>> edges;
    for (size_t p = 0; p < exit->predecessors.size(); ++p) {
        const CFGBlock* pred = exit->predecessors[p];
        if (pred == latch) continue;
        edges.push_back({pred->irBlock, phi.callArgs[p]});
    }
    return edges;
}

// The index of the phi defining `result` in `blk`, or -1.
static int phiIndexIn(const BasicBlock* blk, VReg result) {
    for (size_t i = 0; i < blk->instructions.size(); ++i)
        if (blk->instructions[i].op == OpRegistry::PHI && blk->instructions[i].rd == result)
            return static_cast<int>(i);
    return -1;
}

// Each carried value's input entering the loop.
static std::vector<VReg> unrollCarriedInits(const UnrollInfo& info) {
    std::vector<VReg> inits(info.carriedPhis.size());
    for (size_t c = 0; c < info.carriedPhis.size(); ++c)
        inits[c] = info.carriedPhis[c].initInput;
    return inits;
}

// A fresh vreg per carried value, of its phi's CLASS: the XMM half, or liveness /
// interference / coloring treat it as a GPR; and the width half, or an int accumulator
// spills as a full qword.
static std::vector<VReg> unrollMintCarried(const UnrollInfo& info, VRegMinter& minter) {
    std::vector<VReg> minted(info.carriedPhis.size());
    for (size_t c = 0; c < info.carriedPhis.size(); ++c)
        minted[c] = minter.mintLike(info.carriedPhis[c].phiResult);
    return minted;
}

// A copy's clone map before its body is cloned: the IV reads `ivk`, each carried phi
// `carriedIn[c]` (the previous copy's output, or what enters the loop).
static std::unordered_map<VReg, VReg> unrollCopySeed(const UnrollInfo& info, VReg ivk,
                                                     const std::vector<VReg>& carriedIn) {
    std::unordered_map<VReg, VReg> M;
    M[info.ivPhiResult] = ivk;
    for (size_t c = 0; c < info.carriedPhis.size(); ++c)
        M[info.carriedPhis[c].phiResult] = carriedIn[c];
    return M;
}

// What each carried value leaves a copy cloned through `M` with: its latch input, renamed.
static void unrollCarriedOut(const UnrollInfo& info, const std::unordered_map<VReg, VReg>& M,
                             std::vector<VReg>& carriedOut) {
    for (size_t c = 0; c < info.carriedPhis.size(); ++c)
        carriedOut[c] = cfgRemapReg(info.carriedPhis[c].latchInput, M);
}

// One copy of a flat body onto `out`: the instructions of `work` that `needClone` marks
// (all of them when it is null), their defs freshly named, cloned through `M`.
static void unrollCloneFlat(const InstrVec& work, const std::vector<char>* needClone,
                            std::unordered_map<VReg, VReg>& M, VRegMinter& minter, InstrVec& out) {
    for (size_t i = 0; i < work.size(); ++i)
        if (!needClone || (*needClone)[i]) cfgMintDef(work[i], M, minter);
    for (size_t i = 0; i < work.size(); ++i)
        if (!needClone || (*needClone)[i]) out.push_back(cfgCloneRemap(work[i], M));
}

// One whole copy of a flat body onto `out`: the IV reads `ivk` and each carried phi
// `carriedIn[c]` (unrollCopySeed), the marked work cloned (unrollCloneFlat), and `carriedOut`
// set to what the copy leaves -- it may be `carriedIn` itself. Returns the copy's clone map.
static std::unordered_map<VReg, VReg> unrollCloneCopy(const UnrollInfo& info, const InstrVec& work,
                                                      const std::vector<char>* needClone, VReg ivk,
                                                      const std::vector<VReg>& carriedIn, VRegMinter& minter,
                                                      InstrVec& out, std::vector<VReg>& carriedOut) {
    std::unordered_map<VReg, VReg> M = unrollCopySeed(info, ivk, carriedIn);
    unrollCloneFlat(work, needClone, M, minter, out);
    carriedOut.resize(info.carriedPhis.size());
    unrollCarriedOut(info, M, carriedOut);
    return M;
}

// One phi at the entry of a loop the unroller builds: `result = phi(entry | back)`.
struct UnrollEntryPhi { VReg result, entry, back; };

// A built loop's entry phis -- the IV's, then each carried value's (`carried[c] =
// phi(carriedEntry[c] | carriedBack[c])`) -- inserted at the top of `blk`, each with a fixup
// naming its entry value on every edge from `entryPreds` and its back value on `backPred`'s.
static void insertUnrollEntryPhis(BasicBlock* blk, UnrollEntryPhi iv,
                                  const std::vector<VReg>& carried,
                                  const std::vector<VReg>& carriedEntry,
                                  const std::vector<VReg>& carriedBack,
                                  const std::vector<BasicBlock*>& entryPreds, BasicBlock* backPred,
                                  std::vector<PhiFixup>& fixups) {
    std::vector<UnrollEntryPhi> phis{iv};
    for (size_t c = 0; c < carried.size(); ++c)
        phis.push_back({carried[c], carriedEntry[c], carriedBack[c]});
    auto& ins = blk->instructions;
    for (size_t p = 0; p < phis.size(); ++p) {
        ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(p),
                   Instr::phi(phis[p].result, {phis[p].entry, phis[p].back}));
        PhiFixup f; f.block = blk; f.idx = static_cast<int>(p);
        for (BasicBlock* e : entryPreds) f.edges.push_back({e, phis[p].entry});
        f.edges.push_back({backPred, phis[p].back});
        fixups.push_back(std::move(f));
    }
}

// What an unroll may write, captured before it runs (markUnrollEdit) and noted into the
// sweep's index after it, success or decline (noteUnrollEdit): every block it appended (the
// copies, a fresh body, the guards, a remainder), the loop's own blocks, preheader and exit
// (retargeted jumps, rewired exit phis), and the block of every phi fixup it recorded (an
// early exit's copies each reach the exit target, whose phis gain an input per copy). A post-
// loop remap notes the outside blocks it rewrites itself. `cfgOf` is the caller's, kept
// current with the appended blocks.
struct UnrollEditMark {
    size_t blocksBefore = 0;
    size_t fixupsBefore = 0;
    std::vector<CFGBlock*> touched;
};

static UnrollEditMark markUnrollEdit(const CFG& cfg, const UnrollInfo& info,
                                     const std::vector<PhiFixup>& fixups) {
    UnrollEditMark m;
    m.blocksBefore = cfg.blocks.size();
    m.fixupsBefore = fixups.size();
    m.touched.assign(info.loop->blocks.begin(), info.loop->blocks.end());
    m.touched.push_back(info.preheader);
    m.touched.push_back(info.exit);
    return m;
}

static void noteUnrollEdit(CFG& cfg, const UnrollEditMark& m, const std::vector<PhiFixup>& fixups,
                           MentionIndex& mentions, CfgOfMap& cfgOf) {
    for (size_t p = m.blocksBefore; p < cfg.blocks.size(); ++p) {
        CFGBlock* b = cfg.blocks[p].get();
        if (b->irBlock) cfgOf[b->irBlock] = b;
        mentions.noteBlock(b);
    }
    for (CFGBlock* b : m.touched)
        if (b) mentions.noteBlock(b);
    for (size_t f = m.fixupsBefore; f < fixups.size(); ++f) {
        CFGBlock* b = cfgNode(fixups[f].block, cfgOf);
        if (!b)
            throw std::logic_error("noteUnrollEdit: a phi fixup names a block the CFG does not have: " +
                                   std::string(fixups[f].block->label.c_str()));
        mentions.noteBlock(b);
    }
}

// Does any instruction past the loop read one of `vals`? Blocks in `loop`, unreachable ones and
// `skip` are not read. A phi's uses are per edge: one on an edge from inside the loop is an
// exit phi's, the loop-closed merge. One on an edge from OUTSIDE it is a read at the end of
// that block, past the exit: counted when `phiEdges` (a block past the exit merging the exit
// and a guard's skip, `phi(exit: v, skip: zero)`, as SRA's pruned SSA places it; a runtime
// unroll's remainder path then reaches it with v never defined). The region clone handles
// those edges itself. Only the blocks the index says name one of `vals` can read one, so only
// those are read: the walk of every block it was ran per unrolled loop, loops x function
// (UnrollOne::Preflight, 61 ms and growth exponent 1.90 on a generated program of byte scans).
static bool readOutsideLoop(const MentionIndex& mentions, const LoopInfo* loop,
                            const std::unordered_set<VReg>& vals, const BasicBlock* skip, bool phiEdges) {
    VRegList us;
    for (CFGBlock* b : mentions.blocksNaming(VRegList(vals.begin(), vals.end()))) {
        if (!b->reachable || !b->irBlock || b->irBlock == skip || loop->contains(b)) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                if (!phiEdges) continue;
                for (size_t p = 0; p < in.callArgs.size() && p < b->predecessors.size(); ++p)
                    if (vals.count(in.callArgs[p]) && !loop->contains(b->predecessors[p])) return true;
                continue;
            }
            us.clear();
            InstrAccess::getAllUses(in, us);
            for (VReg u : us)
                if (vals.count(u)) return true;
        }
    }
    return false;
}

// A carried value's exit phi (carriedExitPhis) with its guard edges, captured for a full
// unroll to rebuild after the body is straight-lined.
struct ExitMerge { VReg phiResult; int carriedIdx; std::vector<std::pair<BasicBlock*, VReg>> guardEdges; };
static std::vector<ExitMerge> captureExitMerges(const UnrollInfo& info, BasicBlock* exit,
                                                const CFGBlock* latch) {
    std::vector<ExitMerge> merges;
    for (auto& ce : info.carriedExitPhis) {
        for (auto& in : exit->instructions) {
            if (in.op != OpRegistry::PHI || in.rd != ce.exitPhiResult) continue;
            merges.push_back({in.rd, ce.carriedIdx, exitPhiGuardEdges(in, info.exit, latch)});
            break;
        }
    }
    return merges;
}

// Rewire each captured exit merge after a full unroll: keep its guard-edge values, and take
// the last copy's carried output from `lastPred`, the exit's new loop-side predecessor.
static void rewireExitMerges(BasicBlock* exit, const std::vector<ExitMerge>& merges, BasicBlock* lastPred,
                             const std::vector<VReg>& carriedCur, std::vector<PhiFixup>& fixups) {
    for (const auto& em : merges) {
        const int pidx = phiIndexIn(exit, em.phiResult);
        if (pidx < 0) continue;
        PhiFixup f; f.block = exit; f.idx = pidx;
        f.keepEdges = em.guardEdges;
        f.edges.push_back({lastPred, carriedCur[em.carriedIdx]});
        fixups.push_back(std::move(f));
    }
}

// The headroom guard, ending `out` (the block that materialized n): an n the U-way loop
// cannot take goes to `otherwise`, the rest on to `next`, which holds emitUnrollGuard.
//   signed `i <= n` stepping up: n above TYPE_MAX - step;
//   unsigned stepping up:        n below (U-1)*step, where n - (U-1)*step would wrap;
//   unsigned stepping down:      n above UTYPE_MAX - (U-1)*|step|, where n + that would.
static void emitUnrollHeadroomGuard(InstrVec& out, VReg n, int64_t step, int U, uint8_t cmpWidth,
                                    Op contOp, BasicBlock* next, BasicBlock* otherwise) {
    Instruction cmp;
    Op leave;
    if (isSignedOrderedJump(contOp)) {
        const int64_t typeHi = (int64_t(1) << (8 * cmpWidth - 1)) - 1;
        cmp = Instr::cmp_ri(n, typeHi - step);
        leave = Op::X86_JG;
    } else if (step > 0) {
        cmp = Instr::cmp_ri(n, (U - 1) * step);
        leave = Op::X86_JB;
    } else {
        // UTYPE_MAX - k as an imm32: the CMP sign-extends it at 8 bytes, so -1 - k is
        // 2^64 - 1 - k there and 2^32 - 1 - k at 4.
        cmp = Instr::cmp_ri(n, -1 - (U - 1) * -step);
        leave = Op::X86_JA;
    }
    cmp.size = cmpWidth;
    out.push_back(cmp);
    out.push_back(unrollJccTo(leave, otherwise));
    out.push_back(Instr::jmp(next));
}

// `v`, a `cmpWidth`-byte operand of the latch's compare, as a 64-bit value appended to `out`:
// sign-extended for a signed jump, zero-extended for an unsigned one -- the way the latch's
// jump reads it. A narrow op leaves its value zero-extended in the register whatever the
// type's signedness, so the extension is explicit.
static VReg unrollWidenToLatch(InstrVec& out, VRegMinter& minter, VReg v, uint8_t cmpWidth, bool sgn) {
    if (cmpWidth >= 8) return v;
    Instruction e;
    e.op = Op::MOVX_RR;
    e.rd = minter.mint(8, sgn);
    e.rs1 = v;
    e.size = cmpWidth;
    if (sgn) e.setFlag(FLAG_SIGNED);
    out.push_back(e);
    return e.rd;
}

// The split ahead of the unrolled loop: enter it only when U iterations remain, i.e.
// `init <cont> n - (U-1)*step`, else go to `otherwise`. `nmain` is that bound, which the
// unrolled loop's own latch tests too.
//
// The guard is computed at 64 bits on operands EXTENDED the way the latch's jump reads
// them (sign for JL and kin, zero for JB and kin): at the IV's own narrow width,
// `n - (U-1)*step` wraps for an n within (U-1) of the type's minimum and the guard
// admits the U-way loop to run off the end. Admitted at 64 bits, nmain fits the type,
// so the main latch's narrow test of it is exact. The 64-bit bound is also what lets
// IndVars prove the main loop's IV does not wrap and widen it; a narrow guard loses that
// (unrolled stores stop folding their addresses). The operands need
// the explicit extension because a narrow op leaves its value zero-extended in the
// register, whatever the type's signedness (unrollWidenToLatch). `nmain` must be a 64-bit
// value (unrollMintMainBound).
//
// A CONSTANT start is compared as an immediate, operands swapped (`nmain >swapped< c`),
// not widened into a register: a widened `0` gets hoisted out of the enclosing loop and
// held across it, and in pressure-tight bodies that pushes a live value out (an outer
// counter spills).
static void emitUnrollGuard(InstrVec& out, VRegMinter& minter, VReg nmain, VReg n,
                            bool boundIsConst, int64_t boundConst, VReg init,
                            bool initIsConst, int64_t initConst, int U, int64_t step,
                            uint8_t cmpWidth, Op contOp, BasicBlock* mainEntry,
                            BasicBlock* otherwise) {
    const bool sgn = isSignedOrderedJump(contOp);
    auto widen = [&](VReg v) { return unrollWidenToLatch(out, minter, v, cmpWidth, sgn); };
    if (boundIsConst) {
        // A constant bound makes nmain a constant: IndVarWiden runs before anything
        // folds a SUB of a constant register, and only a constant bound lets it prove
        // the main loop's IV cannot wrap -- without that the IV stays 32-bit and every
        // index re-extends (countdown_iv / poly_eval_iter / matmul_tiled +21..37%).
        const int64_t b = cmpWidth < 8 ? narrowToWidth(boundConst, cmpWidth, sgn) : boundConst;
        out.push_back(Instr::mov_ri(nmain, b - (U - 1) * step));
    } else {
        out.push_back(Instr::sub_ri(nmain, widen(n), (U - 1) * step));
    }
    out.back().size = 8;
    const int64_t c = cmpWidth < 8 ? narrowToWidth(initConst, cmpWidth, sgn) : initConst;
    if (initIsConst && fitsSigned(c, 4)) {
        Instruction cmp = Instr::cmp_ri(nmain, c);
        cmp.size = 8;
        out.push_back(cmp);
        out.push_back(unrollJccTo(swapJccOperands(contOp), mainEntry));
    } else {
        out.push_back(unrollCmp(widen(init), nmain, 8));
        out.push_back(unrollJccTo(contOp, mainEntry));
    }
    out.push_back(Instr::jmp(otherwise));
}

// ---- unrollOne's phases ---------------------------------------------------------------

// What unrollOne's pre-flight reads off the loop: every question the transform asks of the
// ORIGINAL IR, answered before the first edit.
struct FlatUnrollPlan {
    int U;                          // the unroll count, lowered to a divisor of an exact trip
    bool exactTrip;                 // both ends constant: U divides the trip, no guard, no remainder
    uint8_t cmpWidth;               // the latch compare's width; 0 when there is none (exact trip)
    VReg cmpLhs;                    // the register it compares: ivStepped or a copy of it
    Op contOp;                     // the latch's continue Jcc
    size_t firstWork, workEnd;      // the header's work slice, [firstWork, workEnd)
    std::vector<int> carriedHdrIdx; // each carried phi's index in the header
    // The remainder is PEELED (buildPeeledRemainder):
    // straight-line copies entered by a compare chain instead of a rolled loop.
    // peeledRemainderShape decides it.
    bool remainderPeeled = false;
};

// Whether the loop takes the peeled remainder (P1): an ascending loop with a positive
// power-of-two step and an exclusive `<` latch (JL / JB), so what is left is a shift of the
// distance to the bound; and, first (Marc's D2), only a loop doing vector work.
static bool peeledRemainderShape(const UnrollInfo& info, const FlatUnrollPlan& plan) {
    if (plan.exactTrip || info.step <= 0 || !std::has_single_bit(static_cast<uint64_t>(info.step))) return false;
    if (plan.contOp != Op::X86_JL && plan.contOp != Op::X86_JB) return false;
    return isVectorLoop(info.loop);
}

// unrollOne's pre-flight: nullptr when the loop can be partially unrolled by `plan.U` (filled
// in), else why not. Every decline happens HERE, before the first edit -- a decline part-way
// would leave a half-rewritten loop live (unrollOneRegionClone's rule).
static const char* flatUnrollPreflight(CFG& cfg, const UnrollInfo& info, FlatUnrollPlan& plan,
                                       const MentionIndex& mentions) {
    // A CONSTANT trip too large to unroll fully is unrolled by a U that DIVIDES it, so no
    // guard and no remainder are needed -- LLVM's shouldPartialUnroll ("reduce unroll count
    // to be modulo of TripCount"). The router already sends these loops here; refusing them
    // left a 256-trip fill loop (string.find's skip table) rolled where clang unrolls it 8x.
    // A constant trip needs BOTH ends constant: a count-down loop has its constant at the
    // bound (`while (k > 0)`) and its runtime value at the init. A bound in a register is one
    // too where scalar evolution proves the trip exact (a vector loop's `init + vtrip`): the
    // U-way loop then meets it exactly as it meets a constant, the latch test unchanged.
    plan.exactTrip = info.initIsConst &&
                     (info.boundIsConst || (info.scevTrip >= 2 && !info.tripIsUpperBound));
    if (plan.exactTrip) {
        if (info.tripIsUpperBound || info.scevTrip < 2)
            return "constant bound without an exact trip count";
        const int asked = plan.U;
        while (plan.U > 1 && info.scevTrip % plan.U != 0) --plan.U;
        if (plan.U != asked)
            CFG_DEBUG_PRINT("LoopUnroll", "  %s loop@%s: U %d -> %d, the largest dividing the exact trip %lld\n",
                            cfg.function ? cfg.function->name.c_str() : "?", blockId(info.header).c_str(), asked,
                            plan.U, static_cast<long long>(info.scevTrip));
        if (plan.U < 2) return "no unroll count divides the constant trip";
    }
    // Any constant step whose sign matches the latch direction (the recognizer accepts
    // them, and unrollOneRegionClone gates the same way): copy k's IV is `iv + k*step`,
    // the main loop steps U*step, its bound is `n - (U-1)*step` (copy k runs exactly when
    // `iv + k*step` would pass the original test), and the remainder steps by `step` -- so
    // a count-down loop's remainder runs DOWN (for_loops_selftest's `for int(5)..0`). A
    // step of VF is the vectorizer's loop, whose unroll is its interleave.
    // The latch test the main loop retargets to its own bound: `cmp ivStepped, n` (a
    // runtime bound) or `cmp ivStepped, K` (a constant one). Found before anything is
    // edited -- a test left comparing against the original bound runs the U-way loop
    // past the end.
    const Instruction* latchCmp =
        latchIvCompare(info.loop, info.latch->irBlock, info.ivStepped);
    if (!plan.exactTrip && !latchCmp)
        return "latch does not compare the stepped IV exactly once";
    // Kept as a width, not the pointer: on a single-block loop the latch IS the header,
    // whose vector the copies are spliced into.
    plan.cmpWidth = latchCmp ? latchCmp->size : 0;
    plan.cmpLhs = latchCmp ? latchCmp->rs1 : NO_REG;
    // The main loop reuses the latch's continue Jcc untouched (only its bound is retargeted
    // to nmain); the guard and remainder use the SAME predicate. An inclusive `for lo..=hi`
    // continues on JLE, and hardcoding the exclusive JL dropped the final iteration in the
    // remainder (the buffers/closures/for_loops selftest miscompile).
    plan.contOp = latchContinueJcc(info.latch->irBlock, info.header->irBlock);
    if (plan.contOp == OpRegistry::NOP) return "latch has no invertible conditional branch";
    // Loop-carried phis (a reduction accumulator, etc.) are THREADED copy->copy
    // through the main U-way loop AND the runtime remainder, mirroring the proven
    // fullUnrollConstTrip threading. Each carried value's loop-closed merge at `exit` is
    // rewired to phi(mainOut, remainderOut). A carried value with a DIRECT out-of-loop use
    // and no matching exit phi (the do-while shape) is declined further down -- for/while
    // reductions route the loop-closed value through an exit phi, which the recognizer
    // already matched into carriedExitPhis. Multi-block bodies stay full-unroll-only.
    if (info.multiBlockBody) return "multi-block body -- region clone is full-unroll-only";
    // The recognizer ACCEPTS an early-exit body, but this path is an
    // instruction splice into the header's own instruction vector -- it creates no blocks
    // and no edges, so it cannot give a copy its own exit. unrollOneRegionClone takes it.
    if (info.earlyExitBody) return "early-exit body -- CFG duplication path not built yet";
    // The main loop runs only when U iterations remain, so a short trip reaches the
    // exit through the remainder alone and nothing the ORIGINAL loop defines
    // dominates a read after it. Exit phis are the merge (matched by the recognizer,
    // carried below); a direct read has no merge. The early fold chain's CSE makes
    // this shape: one frame-slot `lea` shared by three sibling loops, defined in the
    // first loop's header.
    if (readOutsideLoop(mentions, info.loop, loopVRegDefs(info.loop), nullptr, /*phiEdges=*/true))
        return "a loop value is read directly outside the loop";
    // The IV phi must be the first header instruction and the header must end
    // in a single JMP (to advance). Work = the instructions in between.
    if (info.ivPhiIdx != 0) return "IV phi is not the first header instruction";
    BasicBlock* header = info.header->irBlock;
    if (!unrollWorkSlice(info, plan.firstWork, plan.workEnd))
        return "header lacks a work-then-terminator structure";

    // A value that reaches a later use through memory -- stored, then LOADED later in the
    // same iteration -- has no vreg edge for the per-copy classifier to follow (the
    // struct-field RMW miscompile: only the store index advanced, so every element received
    // copy 0's value). unrollPerCopyWork re-executes every load in each copy once the body
    // writes memory (`reloadPerCopy`), so such a body unrolls; eigen's one-pass shear
    // (`x[i] = ..; y[i] = y[i] + b * x[i]`) is the shape.
    static const bool recTrace = kUnrollRecognize.asBool();
    const bool recHere = recTrace && cfgDebugFnMatches(cfg.function ? cfg.function->name.c_str() : "?");
    for (size_t i = plan.firstWork; i < plan.workEnd && recHere; ++i) {
        const Instruction& w = header->instructions[i];
        std::fprintf(stderr, "[UNROLL-WORK] @%s [%zu] %s  store=%d load=%d\n",
                     header->label.c_str(), i - plan.firstWork, renderInstr(w).c_str(),
                     isMemStore(w.op) ? 1 : 0, unrollIsMemLoad(w.op) ? 1 : 0);
    }

    // Each carried phi's index in the header (stable: the extra copies are spliced after
    // the phis). Its loop-closed value at `exit` is a matched carriedExitPhi or dead -- the
    // recognizer guarantees a live exit phi is matched. A DIRECT (non-phi) out-of-loop use
    // of one is the do-while shape: the full-unroll path redirects it, the runtime remainder
    // does not.
    plan.carriedHdrIdx.assign(info.carriedPhis.size(), -1);
    for (size_t c = 0; c < info.carriedPhis.size(); ++c) {
        plan.carriedHdrIdx[c] = phiIndexIn(header, info.carriedPhis[c].phiResult);
        if (plan.carriedHdrIdx[c] < 0) return "carried phi result not found in header (shape mismatch)";
    }
    if (!info.carriedPhis.empty()) {
        std::unordered_set<VReg> carriedVals;      // phiResult + latchInput of each carried
        for (auto& c : info.carriedPhis) {
            carriedVals.insert(c.phiResult);
            carriedVals.insert(c.latchInput);
        }
        // Exit-phi uses are the merge, handled; readOutsideLoop reads past them.
        if (readOutsideLoop(mentions, info.loop, carriedVals, nullptr, /*phiEdges=*/true))
            return "carried value has a direct out-of-loop use (do-while shape) -- not threaded "
                   "in the remainder yet";
    }
    static const bool remPeeled = kUnrollRemainderPeeled.asBool();
    plan.remainderPeeled = remPeeled && peeledRemainderShape(info, plan);
    return nullptr;
}

// Copies 1..U-1 of the per-copy work (copy 0 is the header's own), spliced into the header
// at the end of the work. Copy k reads `iv + k*step` and copy k-1's carried outputs;
// `carriedCur` holds copy U-1's on return -- what the latch feeds back. Returns how many
// instructions were spliced.
static size_t spliceFlatMainCopies(const UnrollInfo& info, int U, const InstrVec& work,
                                   const std::vector<char>& needClone, size_t workEnd,
                                   uint8_t ivWidth, VRegMinter& minter,
                                   std::vector<VReg>& carriedCur) {
    const VReg iv = info.ivPhiResult;
    // carriedCur[c] = the accumulator value flowing OUT of the most recent copy; copy 0
    // produces each carried's latchInput.
    carriedCur.resize(info.carriedPhis.size());
    for (size_t c = 0; c < info.carriedPhis.size(); ++c)
        carriedCur[c] = info.carriedPhis[c].latchInput;
    InstrVec extra;
    for (int k = 1; k < U; ++k) {
        VReg ivk = minter.mintLike(iv);               // stands in for iv in this copy
        extra.push_back(unrollIvOffset(ivk, iv, k, info.step, ivWidth));
        unrollCloneCopy(info, work, &needClone, ivk, carriedCur, minter, extra, carriedCur);
    }
    // At the END OF THE WORK, not at the terminator: on a single-block loop those differ by
    // the IV advance + compare, and inserting past them would put the extra copies after
    // the step that is supposed to cover them.
    auto& hins = info.header->irBlock->instructions;
    hins.insert(hins.begin() + static_cast<std::ptrdiff_t>(workEnd), extra.begin(), extra.end());
    return extra.size();
}

// The guard chain choosing the U-way loop or the remainder: the bound `n` materialized,
// nmain = n - (U-1)*step, and -- when n can lack the headroom -- a test ahead of the nmain
// test. `guard` holds the nmain test, `headroomGuard` the block ahead of it or null; each
// enters the remainder when the main loop cannot run.
struct FlatUnrollGuard { BasicBlock* guard; BasicBlock* headroomGuard; VReg n; VReg nmain; };

// Builds it in the (repurposed) preheader, entering `mainPre` (which gets its `jmp header`)
// or `remEntry`.
static FlatUnrollGuard buildFlatUnrollGuard(CFG& cfg, const UnrollInfo& info,
                                            const FlatUnrollPlan& plan, VRegMinter& minter,
                                            BasicBlock* mainPre, BasicBlock* remEntry) {
    static const bool recTrace = kUnrollRecognize.asBool();
    BasicBlock* header = info.header->irBlock;
    BasicBlock* preheader = info.preheader->irBlock;
    // CRITICAL: both loops keep a CLEAN single-successor preheader (mainPre / remEntry) as
    // the hoist target, and the main-vs-remainder decision lives in this separate 2-way
    // block. If the split lived in the preheader, hoistRematChains (step 2.35) would hoist a
    // loop-invariant materialization into it BEFORE its terminator -- which, on a conditional
    // `JL header`, lands AFTER the branch that enters the main loop, so the materialization
    // is skipped on the loop-entry path (garbage value).
    //
    // REPURPOSING THE PREHEADER NEEDS A CLEAN ONE. Stripping trailing JMP/RET and
    // appending the guard chain is correct only when the preheader's sole
    // terminator is the unconditional `JMP header`. A preheader ending `[cmp][jcc
    // header][jmp exit]` -- the shape a TRE'd loop hands over, its guard living in
    // the entry block -- would break BOTH ways: the pop strips `jmp exit` and
    // destroys that edge, and the appended chain lands AFTER the `jcc header`, so
    // the path that ENTERS the loop skips `nmain = n-(U-1)` entirely. So SPLIT the
    // edge and guard a clean block rather than assume one.
    //
    // The split costs no phi bookkeeping. `mainPre` becomes the header's
    // non-latch predecessor either way, so the header's predecessor list is
    // `[mainPre, latch]` in both shapes and no phi argument moves. The original
    // preheader keeps its own instructions (LICM hoists) and its other
    // successors, and still dominates everything downstream.
    FlatUnrollGuard g{preheader, nullptr, NO_REG, NO_REG};
    bool cleanPre = true;
    for (const Instruction& in : preheader->instructions)
        if (isCondJumpOp(in.op)) { cleanPre = false; break; }
    if (!cleanPre) {
        NewCfgBlock preSplit = cfgMakeBlock(cfg, "rangefor.pre.split");
        cfgRetargetEdges(*preheader, header, preSplit.ir);
        g.guard = preSplit.ir;   // empty, so the pop below is a no-op on it
        if (recTrace)
            std::printf("[UNROLL-SPLIT] @%s: preheader ends in a conditional;"
                        " guarding a fresh clean block\n", header->label.c_str());
    }
    // Keep the preheader's existing instructions (LICM may have hoisted loop invariants
    // here that the body uses) -- they run before the split, so they are available on BOTH
    // the main and remainder paths. Only replace the trailing terminator.
    auto& gi = g.guard->instructions;
    while (!gi.empty() && (gi.back().op == Op::X86_JMP || gi.back().op == Op::X86_RET))
        gi.pop_back();
    // A bound whose def lives INSIDE the loop (materialized
    // in the rotated latch) does not dominate this guard, so its invariant chain
    // is rematerialized here; a constant bound is materialized here. Either way
    // `n` is available before the split, which dominates every block downstream.
    const VReg ivInit = info.ivInit;
    g.n = unrollBoundReg(info, ivInit, minter, gi);
    if (recTrace && (info.boundIsConst || !info.boundRematChain.empty()))
        std::printf("[UNROLL-BOUND] @%s: bound %s -> v%d in the guard\n", header->label.c_str(),
                    info.boundIsConst ? "constant" : "rematerialized", static_cast<int>(g.n.num()));
    g.nmain = unrollMintMainBound(minter, plan.contOp);
    InstrVec* nmainGi = &gi;
    if (unrollNeedsHeadroomGuard(info, plan.contOp, plan.cmpWidth)) {
        g.headroomGuard = g.guard;
        g.guard = cfgMakeBlock(cfg, "rangefor.guard.nmain").ir;
        emitUnrollHeadroomGuard(gi, g.n, info.step, plan.U, plan.cmpWidth, plan.contOp, g.guard,
                                remEntry);
        nmainGi = &g.guard->instructions;
    }
    emitUnrollGuard(*nmainGi, minter, g.nmain, g.n, unrollBoundIsConst(info),
                    unrollBoundConst(info), ivInit, info.initIsConst, info.initConst, plan.U,
                    info.step, plan.cmpWidth, plan.contOp, mainPre, remEntry);
    mainPre->instructions.push_back(Instr::jmp(header));
    return g;
}

// The main loop's latch, surgically rather than rebuilt: its compare against the stepped IV
// (`cmpLhs`, the register preflight's latchIvCompare found it reading) reads nmain instead,
// and its exit edge goes to `remGuard`, whichever branch takes it -- the JMP of
// `CMP ; Jcc header ; JMP exit`, or the Jcc of a rotated `CMP ; Jcc exit ; JMP header`.
static void retargetFlatLatch(BasicBlock* latch, VReg cmpLhs, VReg nmain, BasicBlock* exit,
                              BasicBlock* remGuard) {
    int retargeted = 0;
    for (auto& in : latch->instructions) {
        if ((in.op == Op::CMP_RR || in.op == Op::CMP_RI) && in.rs1 == cmpLhs) {
            in.op = Op::CMP_RR;
            in.rs2 = nmain;
            in.imm = 0;
            ++retargeted;
        }
    }
    if (retargeted != 1)
        throw std::logic_error("unrollOne: the latch's compare of the stepped IV was not found exactly once");
    if (cfgRetargetEdges(*latch, exit, remGuard) != 1)
        throw std::logic_error("unrollOne: the latch has no single exit edge to send to the remainder");
}

// The remainder's blocks, which unrollOne creates in this order.
struct FlatRemainder { BasicBlock* guard; BasicBlock* entry; BasicBlock* header;
                       BasicBlock* advance; BasicBlock* latch; };

// The remainder's guard and entry, whichever form follows (the rolled loop, or the peeled copies
// of buildPeeledRemainder): the guard on the main loop's exit edge, and the entry's phis --
// rstart and `accStart[c]` = phi(init [main skipped], mainOut [main ran]).
// The guard sits on the MAIN LOOP'S exit edge only. The main-loop guard's skip edge enters
// `entry` directly, because the rolled loop ran its body at least once from the preheader
// whatever init and n are: a do-while `do { .. } while (i < n)` entered with n <= i runs
// once, and testing `init <cont> n` there would skip that iteration (the region-clone unroller
// enters its rolled loop the same way). Returns rstart; the entry is left for its form to end.
static VReg buildRemainderEntry(const UnrollInfo& info, const FlatUnrollPlan& plan, BasicBlock* remGuard,
                                BasicBlock* remEntry, const FlatUnrollGuard& g,
                                const std::vector<VReg>& carriedCur, BasicBlock* exit, VRegMinter& minter,
                                std::vector<PhiFixup>& fixups, std::vector<VReg>& accStart) {
    const VReg ivStepped = info.ivStepped;
    accStart = unrollMintCarried(info, minter);
    const VReg rstart = minter.mintLike(info.ivPhiResult);   // the IV's value entering the remainder
    auto& ti = remGuard->instructions;
    ti.push_back(unrollCmp(ivStepped, g.n, plan.cmpWidth));
    ti.push_back(unrollJccTo(invertJccOp(plan.contOp), exit));   // nothing left -> exit
    ti.push_back(Instr::jmp(remEntry));

    std::vector<BasicBlock*> skipped{g.guard};
    if (g.headroomGuard) skipped.push_back(g.headroomGuard);
    insertUnrollEntryPhis(remEntry, {rstart, info.ivInit, ivStepped}, accStart, unrollCarriedInits(info),
                          carriedCur, skipped, remGuard, fixups);
    return rstart;
}

// The 1-way remainder loop:
//   guard:  (the main loop ran) if (!(i_next <cont> n)) goto exit else entry
//   entry:  rstart = phi(init [g.guard / g.headroomGuard] | i_next [guard]); goto header
//   header/advance/latch: r = phi(rstart | r_next); one work copy; r+step; test, exiting to exit
// `accRnext[c]` is what an iteration leaves.
static void buildFlatRemainder(const UnrollInfo& info, const FlatUnrollPlan& plan,
                               const FlatRemainder& rem, const FlatUnrollGuard& g,
                               const InstrVec& work, uint8_t ivWidth,
                               const std::vector<VReg>& carriedCur, BasicBlock* exit,
                               VRegMinter& minter, std::vector<PhiFixup>& fixups,
                               std::vector<VReg>& accStart, std::vector<VReg>& accRnext) {
    const VReg iv = info.ivPhiResult;
    accRnext.assign(info.carriedPhis.size(), NO_REG);
    const VReg rstart = buildRemainderEntry(info, plan, rem.guard, rem.entry, g, carriedCur, exit, minter,
                                            fixups, accStart);
    rem.entry->instructions.push_back(Instr::jmp(rem.header));

    VReg r = minter.mintLike(iv);       // remainder IV: stands in for iv (M[iv]=r)
    VReg rNext = minter.mintLike(iv);   // and its stepped value
    const std::vector<VReg> accR = unrollMintCarried(info, minter);
    {
        auto& ri = rem.header->instructions;
        unrollCloneCopy(info, work, nullptr, r, accR, minter, ri, accRnext);
        ri.push_back(Instr::jmp(rem.advance));
        insertUnrollEntryPhis(rem.header, {r, rstart, rNext}, accR, accStart, accRnext,
                              {rem.entry}, rem.latch, fixups);
    }
    {
        auto& ai = rem.advance->instructions;
        ai.push_back(unrollIvOffset(rNext, r, 1, info.step, ivWidth));
        ai.push_back(Instr::jmp(rem.latch));
    }
    {
        auto& li = rem.latch->instructions;
        li.push_back(unrollCmp(rNext, g.n, plan.cmpWidth));
        li.push_back(unrollJccTo(plan.contOp, rem.header));
        li.push_back(Instr::jmp(exit));
    }
}

// The remainder PEELED (LLVM's unrolled epilogue, `unroll-remainder`), for a loop peeledRemainderShape accepted, in place of the rolled loop
// buildFlatRemainder builds. Fewer than U iterations are left wherever the remainder is entered
// (the U-way loop exits, or is skipped, once a full group no longer remains), so it is U-1
// straight-line copies entered at the one that runs exactly that many:
//
//   guard:  (the main loop ran) if (!(i_next <cont> n)) goto exit else entry   (buildRemainderEntry)
//   entry:  rstart = phi(init [skipped] | i_next [guard]), carried likewise
//           if (!(rstart <cont> n)) goto peel_1     ; the skip path's do-while iteration
//           else goto count
//   count:  r = (n - rstart + step - 1) >> log2 step  ; 64-bit, extended as the latch; 1 .. U-1
//           if (r == 1) goto peel_1, ... (dispatch blocks), the last case peel_U-1
//   peel_U-1 .. peel_1: one work copy each, IV + step, falling into the next; peel_1 -> exit
// (U == 2: exactly one is left either way, and entry jumps to peel_1 with no test.)
//
// A short trip thus runs no loop at all (four zmm of a 32-element matmul tile under U = 8: the
// U-way loop skipped, four copies), and the U-way loop is unchanged -- its start, its nmain guard
// and the 64-bit bound IndVars proves its IV from. (P1 was written as the remainder FIRST, gcc's
// shape; built that way the U-way loop started from a phi of init and the peeled copies' IV,
// SCEV lost its no-wrap proof, and every part of the unrolled body re-extended its index.)
//
// Each copy is the body as it stands: with IVOPTS run ahead of the unroller (D5, gcc's order) a
// vector loop's addresses are already its pointer IVs, threaded through the copies as carried
// values, so the copies address as the main loop does.
// Returns peel_1, the remainder's exit predecessor; `carriedOut[c]` is what it leaves.
static BasicBlock* buildPeeledRemainder(CFG& cfg, const UnrollInfo& info, const FlatUnrollPlan& plan,
                                        BasicBlock* entry, VReg rstart,
                                        const std::vector<VReg>& accStart, VReg n, const InstrVec& work,
                                        uint8_t ivWidth, BasicBlock* exit, VRegMinter& minter,
                                        std::vector<PhiFixup>& fixups, std::vector<VReg>& carriedOut) {
    const int U = plan.U;
    const bool sgn = isSignedOrderedJump(plan.contOp);
    std::vector<BasicBlock*> peel(static_cast<size_t>(U), nullptr);       // [1, U-1]
    for (int k = U - 1; k >= 1; --k) peel[k] = cfgMakeBlock(cfg, "rangefor.rem.peel").ir;
    // The blocks entering each copy with rstart (every edge into it but the previous copy's),
    // recorded as the jumps are emitted.
    std::vector<std::vector<BasicBlock*>> startPreds(static_cast<size_t>(U));
    auto jumpToPeel = [&](InstrVec& out, BasicBlock* from, Op jcc, int k) {
        out.push_back(jcc == Op::X86_JMP ? Instr::jmp(peel[k]) : unrollJccTo(jcc, peel[k]));
        startPreds[k].push_back(from);
    };

    auto& ei = entry->instructions;
    if (U == 2) {
        jumpToPeel(ei, entry, Op::X86_JMP, 1);   // fewer than 2 left and at least one: exactly one
    } else {
        BasicBlock* count = cfgMakeBlock(cfg, "rangefor.rem.count").ir;
        const VReg n64 = unrollWidenToLatch(ei, minter, n, plan.cmpWidth, sgn);
        const VReg r64 = unrollWidenToLatch(ei, minter, rstart, plan.cmpWidth, sgn);
        ei.push_back(unrollCmp(r64, n64, 8));
        jumpToPeel(ei, entry, invertJccOp(plan.contOp), 1);
        ei.push_back(Instr::jmp(count));

        // count: how many are left (1 .. U-1 wherever it is entered: the main loop exited or
        // was skipped short of a full group), then the dispatch -- a SWITCH_BR on r, `r == k` to
        // peel_k and the last case (r == U-1) as the default: LLVM's unrolled remainder is the
        // same switch (LoopUnrollRuntime.cpp). It lowers to a compare a case: r is the same on
        // every entry of a loop nest, so the chain predicts, and both a balanced binary search
        // and a jump table measured slower.
        auto& ci = count->instructions;
        VReg r = minter.mint(8, false);
        ci.push_back(Instr::sub_rr(r, n64, r64));
        if (info.step > 1) {
            const VReg up = minter.mint(8, false);
            ci.push_back(Instr::add_ri(up, r, info.step - 1));
            r = minter.mint(8, false);
            const int log2Step = std::countr_zero(static_cast<uint64_t>(info.step));
            ci.push_back(Instr::shr_ri(r, up, static_cast<uint8_t>(log2Step)));
        }
        for (auto& in : ci) in.size = 8;
        Instruction sw{};
        sw.op = OpRegistry::SWITCH_BR;
        sw.rs1 = r;
        sw.size = 8;
        for (int k = 1; k <= U - 2; ++k) {
            sw.switchCases.push_back({k, peel[static_cast<size_t>(k)]});
            startPreds[static_cast<size_t>(k)].push_back(count);
        }
        sw.targetBlock = peel[static_cast<size_t>(U - 1)];
        startPreds[static_cast<size_t>(U - 1)].push_back(count);
        ci.push_back(sw);
    }

    // Each copy's entry: rstart and accStart on the edges recorded above, the previous copy's
    // stepped IV and outputs on its edge; peel_U-1 has no previous copy and takes rstart itself.
    BasicBlock* prev = nullptr;
    VReg prevIv = NO_REG;
    std::vector<VReg> prevCarried;
    for (int k = U - 1; k >= 1; --k) {
        VReg ivK = rstart;
        std::vector<VReg> carriedK = accStart;
        if (prev) {
            ivK = minter.mintLike(info.ivPhiResult);
            carriedK = unrollMintCarried(info, minter);
            insertUnrollEntryPhis(peel[k], {ivK, rstart, prevIv}, carriedK, accStart, prevCarried,
                                  startPreds[static_cast<size_t>(k)], prev, fixups);
        }
        auto& pi = peel[k]->instructions;
        std::vector<VReg> out;
        unrollCloneCopy(info, work, nullptr, ivK, carriedK, minter, pi, out);
        const VReg ivNext = minter.mintLike(info.ivPhiResult);
        pi.push_back(unrollIvOffset(ivNext, ivK, 1, info.step, ivWidth));
        pi.push_back(Instr::jmp(k == 1 ? exit : peel[k - 1]));
        prev = peel[k];
        prevIv = ivNext;
        prevCarried = std::move(out);
    }
    carriedOut = std::move(prevCarried);
    return peel[1];
}

// Transform one recognized loop into a U-way main loop + scalar remainder.
// Returns true on success; appends any phi-order fixups. Runtime-bound only.
static bool unrollOne(CFG& cfg, const UnrollInfo& info, int requestedU,
               VRegMinter& minter, std::vector<PhiFixup>& fixups, const MentionIndex& mentions) {
    // Decline diagnostics: under PHORM_UNROLL_RECOGNIZE (narrowed by
    // PHORM_CFG_DEBUG_FN) report WHY the partial (runtime-bound) transform bails
    // on a loop the recognizer already ACCEPTED, so the trace shows the decision
    // without anyone reading the source. Mirrors recognizeUnrollableLoop's reject.
    static const bool recTrace = kUnrollRecognize.asBool();
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    const std::string hlblS = blockId(info.header);   // bind: blockId returns by value
    const char* hlbl = hlblS.c_str();
    FlatUnrollPlan plan{requestedU, false, 0, NO_REG, OpRegistry::NOP, 0, 0, {}};
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("UnrollOne::Preflight");
    if (const char* why = flatUnrollPreflight(cfg, info, plan, mentions)) {
        // stderr (unbuffered) so the reason interleaves in order with the driver's
        // [UNROLL-ROUTE]/[UNROLL-DECLINE] and survives a crash mid-compile.
        if (recTrace && cfgDebugFnMatches(fnName)) {
            std::fprintf(stderr, "[UNROLL-DECLINE] %s partial@%s U=%d : %s\n",
                         fnName, hlbl, plan.U, why);
            std::fflush(stderr);
        }
        return false;
    }
    const int U = plan.U;
    const bool exactTrip = plan.exactTrip;
    Function* fn = cfg.function;
    BasicBlock* header = info.header->irBlock;
    BasicBlock* preheader = info.preheader->irBlock;
    BasicBlock* advance = info.advance->irBlock;
    BasicBlock* latch = info.latch->irBlock;
    BasicBlock* exit = info.exit->irBlock;

    // Capture each carried exit phi's ORIGINAL non-latch predecessor edges before
    // anything below rewires the CFG. A top-tested loop (`for 0..len`, whose entry
    // guard skips the whole loop when len<=init) reaches the exit merge from TWO
    // directions: the latch (loop ran) and that 0-trip guard (loop skipped, the
    // carried value is still its init). The exit-phi fixup below rebuilds the phi
    // from the synthesized remainder edges (remPre / remLat) only; without these
    // preserved guard edges the 0-trip path lands on the merge with the reduction
    // accumulator NEVER assigned -> an uninitialised result.
    phase.emplace("UnrollOne::ExitEdges");
    std::unordered_map<VReg, std::vector<std::pair<BasicBlock*, VReg>>> exitGuardEdges;
    for (const Instruction& in : exit->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        auto edges = exitPhiGuardEdges(in, info.exit, info.latch);
        if (!edges.empty()) exitGuardEdges[in.rd] = std::move(edges);
    }

    // Drop the transitively-dead loop-closed phi set the recognizer proved
    // harmless (a rotated counted-while's IV merge at the exit, + its dead
    // chain). This leaves a phi-free exit the latch->exit rewiring can extend.
    phase.emplace("UnrollOne::DeadPhis");
    eraseDeadPhiSet(cfg, info.deadExitPhiVRegs);
    phase.emplace("UnrollOne::Copies");
    const VReg ivInit = info.ivInit;
    const VReg ivStepped = info.ivStepped;
    auto& hins = header->instructions;
    const bool selfLatch = (advance == header);
    InstrVec work(hins.begin() + plan.firstWork, hins.begin() + plan.workEnd);

    // The pre-flight's store->load guard scans the body in its written order; the
    // classifier's reload rule covers what that misses once copies are concatenated.
    const std::vector<char> needClone = unrollPerCopyWork(work, fn, info);

    // ------------------------------------------------------------------
    // 1. Build the U-1 extra copies of the IV-dependent work into the header,
    //    each using iv+k as its induction value and fresh vregs for its defs.
    //    Invariant defs keep their original vreg (shared from copy 0).
    // ------------------------------------------------------------------
    // The per-copy index must be computed at the IV's OWN width, taken from the
    // loop's advance instruction. `Instr::add_ri` leaves size 0, which reads as
    // the full word, so a 32-bit `int` IV would get a 64-bit `add ivk, iv, k`
    // sitting between 32-bit uses. Consumers then disagree about the width,
    // which blocks any pass that must prove two index expressions are the same
    // value (e.g. `(i+k)-1` folding to `i`, so a reload can be forwarded from
    // the store that just wrote it). Matching the IV also matches the SOURCE --
    // `int i` wraps at 32 bits and a 64-bit index does not.
    phase.emplace("UnrollOne::IvWidth");
    const uint8_t ivWidth = unrollIvWidth(info);
    phase.emplace("UnrollOne::Splice");
    std::vector<VReg> carriedCur;
    const size_t spliced = spliceFlatMainCopies(info, U, work, needClone, plan.workEnd, ivWidth,
                                                minter, carriedCur);

    // The splice shifted everything at or after `workEnd`, and on a single-block
    // loop that includes the IV advance the code below rewrites to step by U.
    // `info` is const, so carry the corrected index rather than mutating it.
    const size_t advanceIdxAdj =
        (selfLatch && info.advanceIdx >= 0 &&
         static_cast<size_t>(info.advanceIdx) >= plan.workEnd)
            ? static_cast<size_t>(info.advanceIdx) + spliced
            : static_cast<size_t>(info.advanceIdx);

    // Each carried header phi: the entry edge (from `pre`) -> its initInput, the latch edge ->
    // the U-way loop's final carried output (carriedCur[c]).
    auto fixCarriedHeaderPhis = [&](BasicBlock* pre) {
        for (size_t c = 0; c < info.carriedPhis.size(); ++c) {
            PhiFixup f; f.block = header; f.idx = plan.carriedHdrIdx[c];
            f.edges = {{pre, info.carriedPhis[c].initInput},
                       {latch, carriedCur[c]}};
            fixups.push_back(std::move(f));
        }
    };
    // Each live exit phi the recognizer matched to a carried value (carriedExitPhis): its
    // edges are `edgesOf(c)`, plus the loop's 0-trip guard edge(s) captured before the
    // rewrite -- on the skip-the-whole-loop path the carried value keeps its pre-loop init.
    auto fixCarriedExitPhis = [&](auto edgesOf) {
        for (auto& ce : info.carriedExitPhis) {
            const int c = ce.carriedIdx;
            if (c < 0 || c >= static_cast<int>(info.carriedPhis.size())) continue;
            const int pidx = phiIndexIn(exit, ce.exitPhiResult);
            if (pidx < 0) continue;
            PhiFixup f; f.block = exit; f.idx = pidx;
            f.edges = edgesOf(c);
            auto ge = exitGuardEdges.find(ce.exitPhiResult);
            if (ge != exitGuardEdges.end())
                for (const auto& pv : ge->second) f.keepEdges.push_back(pv);
            fixups.push_back(std::move(f));
        }
    };
    using PhiEdges = std::vector<std::pair<BasicBlock*, VReg>>;

    // EXACT TRIP: U divides it, so the U-way loop alone runs every iteration -- the IV
    // steps by U and still meets the constant bound exactly, so the latch test is left as
    // it is. Only the loop-carried values move: copy U-1's output is what reaches the
    // header again and what leaves through the latch.
    if (exactTrip) {
        // `add iv, step` or `sub iv, -step`: either way the immediate scales by U.
        advance->instructions[advanceIdxAdj].imm *= U;
        fixCarriedHeaderPhis(preheader);
        fixCarriedExitPhis([&](int c) { return PhiEdges{{latch, carriedCur[c]}}; });
        if (recTrace && cfgDebugFnMatches(fnName))
            std::fprintf(stderr, "[UNROLL-EXACT] %s partial@%s U=%d trip=%lld (%s): no guard, no remainder\n",
                         fnName, hlbl, U, (long long)info.scevTrip,
                         info.boundIsConst ? "constant bound" : "bound in a register, trip proved by SCEV");
        return true;
    }

    // ------------------------------------------------------------------
    // 2. Block layout:
    //
    //    guard:  nmain = n-(U-1)*step; if (init <cont> nmain) goto mainPre else remMain
    //    mainPre: goto header                 ; clean main hoist target
    //    header/advance/latch: the U-way main loop, exiting to remPre
    //    remPre: if (!(i_next <cont> n)) goto exit else remMain
    //    remMain: rstart = phi(init | i_next); goto remHdr ; remainder hoist target
    //    remHdr/remAdv/remLat: the 1-way remainder loop, exiting to exit
    //
    //    The guard (buildFlatUnrollGuard) is the repurposed preheader, the remainder
    //    (buildFlatRemainder) entered from it and from the main loop's exit.
    // ------------------------------------------------------------------
    phase.emplace("UnrollOne::Blocks");
    NewCfgBlock mainPre  = cfgMakeBlock(cfg, "rangefor.main.preheader");
    NewCfgBlock remPre   = cfgMakeBlock(cfg, "rangefor.rem.guard");
    NewCfgBlock remMain  = cfgMakeBlock(cfg, "rangefor.rem.preheader");
    // The rolled remainder's loop blocks, made here (before the guard's) so a loop without the
    // peeled remainder lays its blocks out exactly as before it existed.
    BasicBlock* remHdr = nullptr;
    BasicBlock* remAdv = nullptr;
    BasicBlock* remLat = nullptr;
    if (!plan.remainderPeeled) {
        remHdr = cfgMakeBlock(cfg, "rangefor.rem.header").ir;
        remHdr->unrollRemainder = true;
        remAdv = cfgMakeBlock(cfg, "rangefor.rem.advance").ir;
        remLat = cfgMakeBlock(cfg, "rangefor.rem.latch").ir;
    }
    phase.emplace("UnrollOne::Guard");
    const FlatUnrollGuard g = buildFlatUnrollGuard(cfg, info, plan, minter, mainPre.ir, remMain.ir);
    phase.emplace("UnrollOne::Remainder");

    // ------------------------------------------------------------------
    // 3. Advance / latch become the main loop's U*step advance and the
    //    `i_next <cont> nmain` test, exiting to the remainder.
    // ------------------------------------------------------------------
    advance->instructions[advanceIdxAdj].imm *= U;   // `add iv, step` or `sub iv, -step`
    retargetFlatLatch(latch, plan.cmpLhs, g.nmain, exit, remPre.ir);

    // ------------------------------------------------------------------
    // 4-5. The remainder: its entry, then the 1-way rolled loop -- or, peeled, straight-line
    //      copies entered by how many are left (buildPeeledRemainder). `remLast` is the block
    //      the remainder reaches the exit from, leaving `accRnext`.
    // ------------------------------------------------------------------
    std::vector<VReg> accStart, accRnext;
    BasicBlock* remLast = nullptr;
    if (plan.remainderPeeled) {
        const VReg rstart = buildRemainderEntry(info, plan, remPre.ir, remMain.ir, g, carriedCur, exit, minter,
                                                fixups, accStart);
        remLast = buildPeeledRemainder(cfg, info, plan, remMain.ir, rstart, accStart, g.n, work, ivWidth,
                                       exit, minter, fixups, accRnext);
        if (recTrace && cfgDebugFnMatches(fnName))
            std::fprintf(stderr, "[UNROLL-PEELED] %s partial@%s U=%d step=%lld: remainder as %d peeled copies "
                         "on a compare chain, %zu carried value(s)\n", fnName, hlbl, U, (long long)info.step,
                         U - 1, info.carriedPhis.size());
    } else {
        buildFlatRemainder(info, plan, {remPre.ir, remMain.ir, remHdr, remAdv, remLat}, g,
                           work, ivWidth, carriedCur, exit, minter, fixups, accStart, accRnext);
        remLast = remLat;
    }

    // The main header phi's preheader-edge predecessor is now mainPre (the
    // clean preheader), not the original block (now the guard). Pin the order.
    {
        PhiFixup f; f.block = header; f.idx = info.ivPhiIdx;
        f.edges = {{mainPre.ir, ivInit}, {latch, ivStepped}};
        fixups.push_back(std::move(f));
    }
    // The header's entry edge now comes through mainPre.
    fixCarriedHeaderPhis(mainPre.ir);
    // Exit merge for each carried loop-closed value: phi(mainOut [remPre, the main
    // loop ran and nothing is left], accRnext [remLast, remainder ran]). Dead exit phis
    // were erased above.
    fixCarriedExitPhis([&](int c) {
        return PhiEdges{{remPre.ir, carriedCur[c]}, {remLast, accRnext[c]}};
    });
    if (recTrace && cfgDebugFnMatches(fnName)) {
        for (size_t c = 0; c < info.carriedPhis.size(); ++c)
            std::fprintf(stderr, "[UNROLL-THREAD] %s carried v%d init=v%d latch=v%d mode=serial "
                         "mainOut=v%d remStart=v%d remOut=v%d\n",
                         fnName, static_cast<int>(info.carriedPhis[c].phiResult.num()),
                         static_cast<int>(info.carriedPhis[c].initInput.num()),
                         static_cast<int>(info.carriedPhis[c].latchInput.num()),
                         (int)carriedCur[c].num(), (int)accStart[c].num(), (int)accRnext[c].num());
        std::fflush(stderr);
    }

    // No frameMaxValueId bump here: VRegMinter publishes on every mint, so it cannot
    // fall out of step with the mints above.
    return true;
}

// A full unroll orphans the loop's defs, and what read one after the loop must read the
// last copy's value instead: rewrite those instructions through `lastM`. Only blocks naming
// a remapped value can change (cfgCloneRemap of any other instruction is the identity), so
// the index finds them without a read of the whole function per unrolled loop; each
// rewrite is noted. `outside(b)` says which blocks are past the loop, `remapsHere(b, in)`
// which of their instructions take the remap. Under PHORM_VERIFY every outside block is
// re-read, and an instruction the remap would still change throws as `who`.
template <class Outside, class RemapsHere>
static void remapUsesPastUnrolledLoop(CFG& cfg, MentionIndex& mentions,
                                      const std::unordered_map<VReg, VReg>& lastM,
                                      Outside outside, RemapsHere remapsHere, const char* who) {
    std::vector<VReg> remapped;
    remapped.reserve(lastM.size());
    for (const auto& kv : lastM) remapped.push_back(kv.first);
    for (CFGBlock* b : mentions.blocksNaming(remapped)) {
        if (!outside(b)) continue;
        for (auto& in : b->irBlock->instructions) {
            if (!remapsHere(b, in)) continue;
            in = cfgCloneRemap(in, lastM);
            mentions.note(b, in);
        }
    }
    static const bool verify = kVerify.asBool();
    if (!verify) return;
    CFG_PASS_TIME("Verify::UnrollRemap");
    for (auto& b : cfg.blocks) {
        if (!outside(b.get())) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (!remapsHere(b.get(), in)) continue;
            const Instruction again = cfgCloneRemap(in, lastM);
            if (again.rd != in.rd || again.rs1 != in.rs1 || again.rs2 != in.rs2 ||
                again.rs3 != in.rs3 || again.mask != in.mask || again.callResult != in.callResult ||
                again.retValue != in.retValue || again.callArgs != in.callArgs)
                throw std::logic_error(std::string(who) + ": the mention index missed a "
                                       "post-loop use in block " + blockId(b.get()));
        }
    }
}

// ============================================================================
// Full unroll of a compile-time-constant-trip loop.
// ============================================================================
// When init AND bound are compile-time constants and step is +1, the trip count
// `bound - init` is known, so the loop can be replaced by `trip` straight-line
// copies of its body with NO loop, NO remainder, NO runtime guard. Each copy k
// gets `iv := the constant (init+k)` (materialized as MOV_RI); downstream
// const-prop / strength-reduction fold that constant into the address math (and,
// in multi-block bodies, into index-dependent branches). The IV becomes per-copy
// constants so there is no header phi to reconstruct.
//
// Scope: single straight-line body block; one IV plus zero or more loop-carried
// values (carriedPhis). Multi-block bodies take fullUnrollMultiBlock. Carried
// values are THREADED copy->copy
// (copy 0 reads the carried's initInput; copy k reads copy k-1's clone of the
// carried's latchInput), and each live loop-closed exit phi is rewired to the
// last copy's carried output.
static bool fullUnrollConstTrip(CFG& cfg, const UnrollInfo& info, int64_t trip,
                         VRegMinter& minter, std::vector<PhiFixup>& fixups,
                         MentionIndex& mentions) {
    if (trip <= 0) return false;
    // An early-exit body means the trip count is an UPPER bound, so "no loop
    // control survives" (this path's whole premise) is false -- each copy still
    // needs its exit test.
    if (info.earlyExitBody) return false;
    Function* fn = cfg.function;
    BasicBlock* header    = info.header->irBlock;
    BasicBlock* preheader = info.preheader->irBlock;
    BasicBlock* latch     = info.latch->irBlock;
    BasicBlock* exit      = info.exit->irBlock;

    auto& hins = header->instructions;
    size_t firstWork = 0, workEnd = 0;
    if (!unrollWorkSlice(info, firstWork, workEnd)) return false;
    InstrVec work(hins.begin() + firstWork, hins.begin() + workEnd);

    const VReg iv = info.ivPhiResult;

    // Per-copy vs shared: invariants are emitted ONCE rather than re-materialized `trip`
    // times.
    const std::vector<char> needClone = unrollPerCopyWork(work, fn, info);

    if (cfgDebugActive()) {
        CFG_DEBUG_PRINT("FullUnrollThread",
            "fullUnrollConstTrip: trip=%lld iv=v%d carriedPhis=%zu work=%zu\n",
            (long long)trip, (int)iv.num(), info.carriedPhis.size(), work.size());
        for (size_t c = 0; c < info.carriedPhis.size(); ++c)
            CFG_DEBUG_PRINT("FullUnrollThread",
                "  carried[%zu] phi=v%d init=v%d latch=v%d\n", c,
                static_cast<int>(info.carriedPhis[c].phiResult.num()),
                static_cast<int>(info.carriedPhis[c].initInput.num()),
                static_cast<int>(info.carriedPhis[c].latchInput.num()));
        for (size_t i = 0; i < work.size(); ++i) {
            VReg d = InstrAccess::getDef(work[i]);
            VRegList u; InstrAccess::getAllUses(work[i], u);
            std::string us; for (VReg x : u) { us += "v"; us += std::to_string((int)x.num()); us += " "; }
            CFG_DEBUG_PRINT("FullUnrollThread",
                "  work[%zu] %s def=v%d uses=[%s] needClone=%d\n",
                i, opToString(work[i].op), (int)d.num(), us.c_str(), (int)needClone[i]);
        }
    }

    // Capture each carried exit phi's NON-latch-edge (loop-skip guard) inputs
    // BEFORE any surgery -- they are kept; only the latch-edge value is replaced
    // by the last copy's carried output. (Read positional to exit's preds.)
    const std::vector<ExitMerge> exitMerges = captureExitMerges(info, exit, info.latch);

    // The transitively-dead loop-closed exit phis (the rotated counted-while IV
    // merge chain) must go -- after full unroll the IV no longer exists. The
    // carried exit phis are NOT in this set; they are rewired below.
    eraseDeadPhiSet(cfg, info.deadExitPhiVRegs);

    // Build the fully-unrolled straight-line body: shared invariants once, then
    // `trip` copies with iv := const and carried values threaded copy->copy.
    NewCfgBlock body = cfgMakeBlock(cfg, "fullunroll.body");
    auto& out = body.ir->instructions;
    for (size_t i = 0; i < work.size(); ++i)
        if (!needClone[i]) out.push_back(work[i]);
    std::vector<VReg> carriedCur = unrollCarriedInits(info);   // copy 0 reads init
    // Final copy's (orig in-loop def -> last clone) map, for redirecting DIRECT
    // out-of-loop uses of loop-closed values (the do-while case below).
    std::unordered_map<VReg, VReg> lastM;
    for (int64_t k = 0; k < trip; ++k) {
        VReg ivk = minter.mintLike(iv);   // stands in for iv in this copy
        out.push_back(Instr::mov_ri(ivk, info.initConst + k * info.step));
        const std::unordered_map<VReg, VReg> M =
            unrollCloneCopy(info, work, &needClone, ivk, carriedCur, minter, out, carriedCur);
        if (cfgDebugActive())
            for (size_t c = 0; c < info.carriedPhis.size(); ++c) {
                const VReg L = info.carriedPhis[c].latchInput;
                CFG_DEBUG_PRINT("FullUnrollThread",
                    "  copy %lld carried[%zu] latch=v%d -> v%d %s\n",
                    (long long)k, c, (int)L.num(), (int)carriedCur[c].num(),
                    M.count(L) ? "(remapped)" : "(NOT remapped -- threading gap!)");
            }
        lastM = M;   // last iteration wins -> final copy's value map
    }
    out.push_back(Instr::jmp(exit));

    // Rewire preheader -> body. The original header/advance/latch lose their only
    // predecessor and become unreachable (dropped by the post-unroll reachability
    // pass in the pipeline).
    auto& pi = preheader->instructions;
    while (!pi.empty() && (pi.back().op == Op::X86_JMP || pi.back().op == Op::X86_RET))
        pi.pop_back();
    pi.push_back(Instr::jmp(body.ir));

    // Neutralize the orphaned latch's edge to exit (retarget to the header, which
    // is also unreachable) so the dead latch is not a predecessor of exit -- the
    // carried exit phi then merges {guard, fullunroll.body} only.
    cfgRetargetEdges(*latch, exit, header);

    // Rewire each carried exit phi: keep the guard-edge value(s), replace the
    // latch-edge value with the last copy's carried output (predecessor now the
    // fullunroll body). For a const trip>=1 the guard-skip path is dead but
    // structurally valid (its value is the carried init).
    rewireExitMerges(exit, exitMerges, body.ir, carriedCur, fixups);

    // Redirect DIRECT (non-phi) out-of-loop uses of orphaned in-loop defs to the
    // final copy's clones. A do-while's body always runs, so its loop-closed value
    // is a direct use of the in-loop def at the exit (no merge phi -- only while/
    // for need one, for the 0-trip path). The exit-phi rewiring above doesn't cover
    // such direct uses, so without this the exit reads the now-unreachable original
    // def (garbage) and the unrolled chain is DCE'd. The IV's post-loop value is
    // the trip-end constant. (while/for route loop-closed values through exit phis,
    // handled above and skipped here, so this is a no-op for them.)
    {
        // It stands in for `ivStepped` (the map entry below says so), so it takes that
        // value's class.
        VReg ivFinal = minter.mintLike(info.ivStepped);
        out.insert(out.end() - 1, Instr::mov_ri(ivFinal, info.initConst + trip * info.step));
        lastM[info.ivStepped] = ivFinal;
        CFG_PASS_TIME("Unroll::Full.RemapOutside");
        std::unordered_set<CFGBlock*> loopSet(info.loop->blocks.begin(),
                                              info.loop->blocks.end());
        auto outside = [&](CFGBlock* b) {
            return b->irBlock && b->irBlock != body.ir && !loopSet.count(b);
        };
        // A phi past the exit reads the def as directly (a partial unroll's remainder
        // guard hands a vector loop's sum on to its middle block that way); only the
        // exit's own phis are the fixups' above.
        auto remapsHere = [&](const CFGBlock* b, const Instruction& in) {
            return in.op != OpRegistry::PHI || b->irBlock != exit;
        };
        remapUsesPastUnrolledLoop(cfg, mentions, lastM, outside, remapsHere, "fullUnrollConstTrip");
        // The loop's blocks now hold the unrolled copies, naming fresh values.
        for (CFGBlock* b : info.loop->blocks)
            if (b && b->irBlock)
                for (const Instruction& in : b->irBlock->instructions) mentions.note(b, in);
    }

    return true;
}

// ============================================================================
// Partial unroll of an EARLY-EXIT loop.
// ============================================================================
// The counted latch exit gives an UPPER bound on iterations while a
// data-dependent exit (a `break`) can fire in any copy. gcc's model, read from
// `find_simple_exit` (loop-iv.cc): pick ONE analyzable exit, unroll against its
// count, and let the others ride along inside each duplicated copy. Sound
// because every copy keeps its own early-exit test, so firing early just leaves.
//
// SHAPE BUILT -- the original loop is left ENTIRELY UNTOUCHED and becomes the
// rolled remainder, so nothing here can perturb the already-working rolled path
// and no second remainder body is constructed:
//
//   eeGuard : nmain = n-(U-1) ; if (init CONT nmain) -> ee0 else -> origHeader
//   ee0..ee{U-1} : U clones of the body region, chained; EACH keeps its own
//                  early-exit edge to the original target
//   eeLatch : ivNext = ivPhi + U ; if (ivNext CONT nmain) -> ee0 else -> eeRem
//   eeRem   : if (ivNext CONT n) -> origHeader else -> origExit
//   origHeader ... : the untouched rolled loop, now also entered from eeRem
//
// eeRem is NOT redundant with the guard. The rolled loop is BOTTOM-tested: its
// induction test lives in the LATCH, and the header holds only the work (for a
// short-circuit condition, only the secondary test -- `while (i < n && a[i] ==
// b[i])` puts `i < n` in while.rotcond and the byte compare in the header). So
// entering at origHeader asserts "at least one iteration remains", which the
// preheader edge did guarantee (a rotated loop is entered under a guard) and
// the eeLatch fall-out does NOT: it fires with n-ivNext in [0, U-1], and at 0
// the header runs one iteration too many. A rotated loop may only be re-entered
// through its induction test, so eeRem carries a copy of it.
//
// (Hand-unrolling this shape x8 measured 3.30x on a memchr-style scalar loop.)
// `complete`: U is the counted exit's whole trip (tripIsUpperBound), so the copies
// ARE the loop. No guard test, no back edge, no remainder: copy 0 starts from the
// constant IV init, the last copy leaves by the counted exit, and the original loop
// is orphaned for postUnrollSimplify to delete (LLVM's upper-bound full unroll).
// LCSSA for the counted exit. The latch is rebuilt, never cloned, so a latch value
// read OUTSIDE the loop has no counterpart on the unrolled path, and the only way the
// surgery can hand one over is as an exit phi's latch-edge input. Give each such value
// that phi. Sound only while the latch is the exit's sole predecessor: then the exit
// dominates every outside read (a latch def cannot reach one through the early exit,
// which leaves before the latch has run), and a one-input phi restates the value
// (e.g. an exit, its sole pred the latch, reading `j + 1` with no phi once the early
// exit is threaded straight past the counted test). Returns how many phis it added.
static size_t lcssaCountedExit(CFG& cfg, const UnrollInfo& info, VRegMinter& minter) {
    CFGBlock* exitCfg = info.exit;
    CFGBlock* latchCfg = info.latch;
    if (exitCfg->predecessors.size() != 1 || exitCfg->predecessors[0] != latchCfg) return 0;
    std::vector<VReg> latchDefs;
    for (const Instruction& in : latchCfg->irBlock->instructions) {
        const VReg d = InstrAccess::getDef(in);
        if (x64::isVirtualReg(d)) latchDefs.push_back(d);
    }
    size_t added = 0;
    auto& exitIns = exitCfg->irBlock->instructions;
    for (VReg v : latchDefs) {
        VReg lc = NO_REG;
        auto closed = [&]() -> VReg {
            if (lc == NO_REG) lc = minter.mintLike(v);
            return lc;
        };
        for (auto& bp : cfg.blocks) {
            CFGBlock* B = bp.get();
            if (!B->irBlock || info.loop->contains(B)) continue;
            for (Instruction& in : B->irBlock->instructions) {
                if (in.op != OpRegistry::PHI) {
                    VRegList uses;
                    InstrAccess::getAllUses(in, uses);
                    if (std::find(uses.begin(), uses.end(), v) != uses.end())
                        replaceVRegUse(in, v, closed());
                    continue;
                }
                if (B == exitCfg) continue;             // its latch edge is where v arrives
                for (size_t p = 0; p < in.callArgs.size() && p < B->predecessors.size(); ++p)
                    if (in.callArgs[p] == v && !info.loop->contains(B->predecessors[p]))
                        in.callArgs[p] = closed();
            }
        }
        if (lc == NO_REG) continue;
        exitIns.insert(exitIns.begin(), Instr::phi(lc, { v }));
        ++added;
    }
    return added;
}

// ---- unrollOneRegionClone's phases ----------------------------------------------------

// What unrollOneRegionClone's pre-flight reads off the loop and its body region.
struct RegionUnroll {
    const UnrollInfo* info;
    int U;
    bool complete;                  // a complete unroll: no loop survives, no guard, no remainder
    bool hasEe;                     // one early exit (else a body that branches and rejoins)
    bool exitIsEeTarget;            // the counted exit and the early exit land in one block
    CFGBlock* headerCfg;
    CFGBlock* latchCfg;
    CFGBlock* exitCfg;              // the latch's out-of-loop successor
    CFGBlock* eeFromCfg;            // the early exit's exiting block, or null
    CFGBlock* eeTargetCfg;          // the early exit's target, or null
    BasicBlock* header;
    BasicBlock* latch;
    BasicBlock* preheader;
    BasicBlock* loopExit;
    BasicBlock* eeTarget;
    Op contOp;                      // the latch's continue Jcc
    uint8_t cmpWidth;               // the latch compare's width; 0 when there is none (complete)
    std::vector<CFGBlock*> bodyBlocks;  // every loop block but the latch, which is rebuilt
    std::unordered_set<VReg> regionDefs;
    std::unordered_map<VReg, const Instruction*> regionDefInstr;
    // The physregs the region WRITES: a remat chain ending in one of those is a capture of a
    // value the region produced (a CALL's result in RAX:RDX, an asm output), not a leaf that
    // can be re-read on an exit edge.
    PhysRegSet regionWritten{};
    std::unordered_set<CFGBlock*> loopSet;
};

// A value defined in the loop but OUTSIDE the cloned region -- i.e. in the latch, which is
// rebuilt rather than cloned -- has no counterpart on the unrolled path, so no edge leaving
// that path can produce it. Every caller declines on it rather than naming a vreg that is
// undefined there.
static bool regionDefinedOutside(const RegionUnroll& r, VReg v) {
    if (r.regionDefs.count(v)) return false;
    for (CFGBlock* B : r.info->loop->blocks) {
        if (!B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions)
            if (InstrAccess::getDef(in) == v) return true;
    }
    return false;
}

// What the remainder entry hands an exit phi for its latch-edge value `v`
// (regionValueAtRemEntry).
static bool regionProducibleAtRemEntry(const RegionUnroll& r, VReg v) {
    return v != NO_REG && (r.regionDefs.count(v) || v == r.info->ivStepped ||
                           !regionDefinedOutside(r, v));
}

// What each copy's exit edge hands an exit phi for `v` (regionValueForCopy).
static bool regionProducibleOnCopyEdge(const RegionUnroll& r, VReg v) {
    return v != NO_REG && (r.regionDefInstr.count(v) ||
                           (!r.regionDefs.count(v) && !regionDefinedOutside(r, v)));
}

// unrollOneRegionClone's pre-flight: nullptr when the loop can be unrolled by `r.U` (`r`
// filled in), else why not. Every decline happens HERE: the surgery mints blocks, clones the
// region and retargets the preheader, so a decline part-way leaves a half-built loop live
// (e.g. an exit phi keeping a predecessor with no value). Each question the surgery
// asks of the ORIGINAL IR is asked first; past this a failed one is a broken invariant.
static const char* regionUnrollPreflight(CFG& cfg, const UnrollInfo& info, VRegMinter& minter,
                                         RegionUnroll& r, const MentionIndex& mentions) {
    if (r.U < 2) return "U < 2";
    // Copy k's IV is `ivPhi + k*step`, the new latch steps by U*step and the guard's
    // bound is `n - (U-1)*step`: right for a unit step either way. The recognizer
    // accepts any constant step whose sign matches the latch direction, so this must
    // be a gate here and not an assumption.
    if (info.step != 1 && info.step != -1)
        return "step is not +1 or -1 (per-copy IV math is unit-step)";
    // ZERO OR ONE early exit. With none this is LLVM's ordinary runtime unroll: the
    // region is cloned whole (cloneBodyRegionCopy remaps internal branches and gives
    // each copy's internal merge phis a fixup), so a body that branches and REJOINS is
    // no obstacle -- filter_compact's conditional store. Everything below that names
    // the exit target is guarded on `hasEe`.
    if (info.earlyExits.size() > 1) return "more than one early exit";
    r.hasEe = !info.earlyExits.empty();
    // An early exit AND a rejoin together stay declined: the combination is not handled
    // correctly (an `&&` chain plus a bounds-checked `at` miscompiles,
    // inline_binding_selftest) and has no measured win to justify it.
    if (r.hasEe && info.rejoinBody) return "rejoining control flow as well";
    // The guard and the remainder test are the only readers of the bound, and a
    // complete unroll emits neither.
    if (!r.complete && !info.boundIsConst && info.boundReg == NO_REG)
        return "bound is neither a constant nor a register";
    if (r.complete && !info.initIsConst) return "complete unroll needs a constant IV start";
    if (!info.header || !info.latch || !info.preheader || !info.exit) return "missing loop parts";

    r.headerCfg   = info.header;
    r.latchCfg    = info.latch;
    r.exitCfg     = info.exit;
    r.header      = r.headerCfg->irBlock;
    r.latch       = r.latchCfg->irBlock;
    r.preheader   = info.preheader->irBlock;
    r.loopExit    = r.exitCfg->irBlock;
    r.eeFromCfg   = r.hasEe ? info.earlyExits[0].from : nullptr;
    r.eeTargetCfg = r.hasEe ? info.earlyExits[0].target : nullptr;
    r.eeTarget    = r.hasEe ? r.eeTargetCfg->irBlock : nullptr;
    if (!r.header || !r.latch || !r.preheader || !r.loopExit || (r.hasEe && !r.eeTarget))
        return "missing blocks";
    // Value-preserving, so it may run before a later decline.
    lcssaCountedExit(cfg, info, minter);
    // A short-circuit loop condition leaves BOTH tests landing in the same
    // block, so the counted exit and the early-exit target are usually the same
    // one (`while (i < n && a[i] == b[i])` -> both go to while.exit). Its phis
    // then belong to the early-exit merge, which owns their fixup; the
    // remainder entry's edge is added there rather than in a second fixup,
    // because applyPhiFixups rebuilds the whole arg list from the last fixup it
    // sees for a phi and a second one would drop the first's edges.
    r.exitIsEeTarget = r.hasEe && (r.exitCfg == r.eeTargetCfg);
    // THE EXIT MAY LEAVE FROM ANY BODY BLOCK, not just the header (a bounds-checked
    // container read puts the check mid-body, several blocks past the header).
    // Nothing needs to walk a chain to find which copy an exit edge belongs to: the
    // retarget loop scans ALL of copy k's blocks for a branch at `eeTarget`, so it
    // finds the exiting block wherever it sits. The one place the exiting block's
    // identity is actually needed is reading the value an existing exit phi carries
    // on that edge, and that reads `eeFromCfg` directly.

    // The loop-continue condition, read off the real latch (never assumed), and the
    // width of the test the guard and the remainder entry repeat.
    const VReg ivStepped = info.ivStepped;
    r.contOp = latchContinueJcc(r.latch, r.header);
    if (r.contOp == OpRegistry::NOP) return "latch has no invertible conditional branch";
    const Instruction* latchCmp = latchIvCompare(info.loop, r.latch, ivStepped);
    if (!r.complete && !latchCmp) return "latch does not compare the stepped IV exactly once";
    r.cmpWidth = latchCmp ? latchCmp->size : 0;

    // Region = every loop block except the latch; the latch is rebuilt per loop.
    for (CFGBlock* B : info.loop->blocks)
        if (B != r.latchCfg) r.bodyBlocks.push_back(B);
    if (r.bodyBlocks.empty()) return "empty body region";

    // Region defs -- needed both to seed the clone maps and to decide which
    // values the early-exit target has to merge.
    Function* fn = cfg.function;
    for (CFGBlock* B : r.bodyBlocks)
        for (const Instruction& in : B->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) { r.regionDefs.insert(d); r.regionDefInstr[d] = &in; }
            if (fn) r.regionWritten |= InstrAccess::writtenPhysRegs(in, *fn);
        }

    // A region value used OUTSIDE the loop anywhere but the early-exit target
    // would be undefined on the unrolled path, and there is no single place to
    // merge it. Decline rather than guess. PHI uses are per-edge and therefore
    // MOSTLY fine (the rolled loop still feeds them on its own edge) -- with one
    // exception, below.
    r.loopSet.insert(info.loop->blocks.begin(), info.loop->blocks.end());
    if (readOutsideLoop(mentions, info.loop, r.regionDefs, r.eeTarget, /*phiEdges=*/false))
        return "region value used outside the loop and outside the exit target";
    // THE EXCEPTION: an incoming on the edge FROM the early-exit target. "The rolled
    // loop still feeds it" is what makes a phi use safe, and that stops being true for
    // this one edge -- every copy's exit edge is retargeted through a landing block into
    // eeTarget, so eeTarget gains U predecessors and whatever used to dominate it (the
    // loop body, for a single-predecessor target) no longer does. A value defined in
    // the region and named on that edge is then read where its def does not dominate
    // (a strict-ssa-nonstrict PHI arg), which surfaces far downstream as
    // interfering-same-color and phantom RELOADs.
    // Terminal targets (a `_bounds_fail` panic) have no such phi and are unaffected.
    if (r.hasEe) for (auto& b : cfg.blocks) {
        CFGBlock* B = b.get();
        if (!B->reachable || !B->irBlock || r.loopSet.count(B) || B->irBlock == r.eeTarget) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            for (size_t p = 0; p < in.callArgs.size() && p < B->predecessors.size(); ++p)
                if (B->predecessors[p] == r.eeTargetCfg && r.regionDefs.count(in.callArgs[p]))
                    return "a phi past the exit target reads a region value on that target's edge";
        }
    }

    std::unordered_set<CFGBlock*> region(r.bodyBlocks.begin(), r.bodyBlocks.end());
    bool toLatch = false, toEeTarget = false;
    for (CFGBlock* B : r.bodyBlocks)
        for (const Instruction& in : B->irBlock->instructions) {
            if (in.targetBlock == r.latch) toLatch = true;
            if (r.hasEe && in.targetBlock == r.eeTarget) toEeTarget = true;
            if (B == r.headerCfg || in.op != OpRegistry::PHI) continue;
            for (CFGBlock* pred : B->predecessors)
                if (!region.count(pred)) return "internal phi predecessor outside the body region";
        }
    if (!toLatch) return "copy has no edge to the latch to retarget";
    if (r.hasEe && !toEeTarget) return "copy has no early-exit edge to retarget";
    if (!r.complete)
        for (const Instruction& in : r.header->instructions) {
            if (in.op != OpRegistry::PHI) break;
            bool carried = in.rd == info.ivPhiResult;
            for (const auto& c : info.carriedPhis)
                if (in.rd == c.phiResult) carried = true;
            if (!carried) return "header phi is neither the IV nor a carried value";
        }
    if (!r.exitIsEeTarget) {
        if (cfgPredSlot(r.exitCfg, r.latchCfg) < 0) return "loop exit has no edge from the latch";
        for (const Instruction& in : r.loopExit->instructions) {
            if (in.op != OpRegistry::PHI) break;
            if (!regionProducibleAtRemEntry(r, cfgPhiArgFrom(in, r.exitCfg, r.latchCfg)))
                return "cannot produce an exit phi's value at the remainder entry";
        }
    }
    if (r.hasEe) for (const Instruction& in : r.eeTarget->instructions) {
        if (in.op != OpRegistry::PHI) break;
        if (cfgPredSlot(r.eeTargetCfg, r.eeFromCfg) < 0)
            return "existing exit phi has no edge from the exiting block";
        if (!regionProducibleOnCopyEdge(r, cfgPhiArgFrom(in, r.eeTargetCfg, r.eeFromCfg)))
            return "cannot produce an existing exit phi's value on a copy's edge";
        if (!r.exitIsEeTarget) continue;
        if (cfgPredSlot(r.eeTargetCfg, r.latchCfg) < 0)
            return "existing exit phi has no edge from the latch";
        if (!regionProducibleAtRemEntry(r, cfgPhiArgFrom(in, r.eeTargetCfg, r.latchCfg)))
            return "cannot produce an existing exit phi's value at the remainder entry";
    }
    return nullptr;
}

// A question the pre-flight answered failing during the surgery: a broken invariant.
[[noreturn]] static void regionUnrollBroken(const CFG& cfg, const char* why) {
    throw std::runtime_error(std::string("unrollOneRegionClone (") +
                             (cfg.function ? cfg.function->name.c_str() : "?") + "): " + why +
                             ", after the pre-flight checks passed");
}

// The unrolled loop unrollOneRegionClone builds ahead of the original, which stays as the
// rolled remainder: its blocks, its own IV, and each copy of the region.
struct RegionCopies {
    BasicBlock* guard;              // between the preheader and the original header
    BasicBlock* nmainGuard;         // holds the nmain test: `guard` itself, or after a headroom test
    BasicBlock* latch;              // the new latch, after copy U-1
    BasicBlock* rem;                // the remainder entry: the rolled loop's induction test
    BasicBlock* remPreheader;       // the rolled loop's one way in (unroll-rem-preheader), or null
    VReg boundReg;                  // the bound, materialized in the guard; NO_REG when complete
    VReg ivPhiNew;                  // the new loop's IV; the constant init when complete
    VReg ivNext;                    // its stepped value; NO_REG when complete
    VReg nmain;                     // the new loop's bound; NO_REG when complete
    VReg ivAtRem;                   // the rolled latch's `iv + step` at the remainder entry
    std::vector<VReg> accNew;       // the new loop's carried phis; NO_REG when complete
    std::vector<VReg> carriedCur;   // each carried value leaving copy U-1
    std::vector<BasicBlock*> entry;                                  // copy k's entry
    std::vector<std::unordered_map<VReg, VReg>> map;                 // copy k's clone map
    std::vector<std::unordered_map<CFGBlock*, BasicBlock*>> blocks;  // copy k's blocks
};

// The unrolled loop's blocks, its IV and bound, and U copies of the region chained one into
// the next and the last into the new latch.
static RegionCopies buildRegionCopies(CFG& cfg, const RegionUnroll& r, uint8_t ivWidth,
                                      VRegMinter& minter, std::vector<PhiFixup>& fixups) {
    const UnrollInfo& info = *r.info;
    const VReg iv = info.ivPhiResult;
    const int U = r.U;
    RegionCopies c{};
    // `ee.*` for an early-exit loop, `rj.*` for a rejoining body, so a dump names the path.
    const char* tag = r.hasEe ? "ee" : "rj";
    const std::string gLbl = std::string(tag) + ".guard", lLbl = std::string(tag) + ".latch",
                      rLbl = std::string(tag) + ".rem";
    c.guard = cfgMakeBlock(cfg, gLbl.c_str()).ir;
    // With a headroom guard (unrollNeedsHeadroomGuard) `guard` tests n's headroom and
    // this block, after it, holds the nmain test that enters copy 0; else they coincide.
    c.nmainGuard = (!r.complete && unrollNeedsHeadroomGuard(info, r.contOp, r.cmpWidth))
        ? cfgMakeBlock(cfg, (std::string(tag) + ".guard.nmain").c_str()).ir
        : c.guard;
    c.latch = cfgMakeBlock(cfg, lLbl.c_str()).ir;
    c.rem   = cfgMakeBlock(cfg, rLbl.c_str()).ir;
    static const bool remPreheaderOn = kUnrollRemPreheader.asBool();
    c.remPreheader = (remPreheaderOn && !r.complete)
        ? cfgMakeBlock(cfg, (std::string(tag) + ".rem.preheader").c_str()).ir
        : nullptr;

    // The bound, materialized in the guard (which dominates the remainder entry's
    // test as well as its own): the register, its rematerialized invariant chain, or
    // the constant. A complete unroll reads no bound.
    c.boundReg = r.complete ? NO_REG
                            : unrollBoundReg(info, info.ivInit, minter,
                                             c.guard->instructions);

    // The new loop's own IV and carried phis live at the top of copy 0. A
    // complete unroll has no loop: ivPhiNew is the constant init, set in the
    // guard, and carried values start from their inits.
    c.ivPhiNew = minter.mintLike(iv);
    c.ivNext = r.complete ? NO_REG : minter.mintLike(iv);
    c.nmain = r.complete ? NO_REG : unrollMintMainBound(minter, r.contOp);
    c.ivAtRem = c.ivNext;
    c.accNew = r.complete ? std::vector<VReg>(info.carriedPhis.size(), NO_REG)
                          : unrollMintCarried(info, minter);
    c.carriedCur = r.complete ? unrollCarriedInits(info) : c.accNew;

    // ---- Clone the region U times ----
    c.entry.assign(static_cast<size_t>(U), nullptr);
    c.map.resize(static_cast<size_t>(U));
    c.blocks.resize(static_cast<size_t>(U));
    for (int k = 0; k < U; ++k) {
        std::unordered_map<VReg, VReg>& M = c.map[static_cast<size_t>(k)];
        InstrVec prologue;
        VReg ivk = c.ivPhiNew;
        if (k > 0) {
            ivk = minter.mintLike(iv);
            prologue.push_back(unrollIvOffset(ivk, c.ivPhiNew, k, info.step, ivWidth));
        }
        M = unrollCopySeed(info, ivk, c.carriedCur);

        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), ".%s%d", tag, k);
        std::unordered_map<BasicBlock*, BasicBlock*> irClone;
        if (!cloneBodyRegionCopy(cfg, r.bodyBlocks, r.headerCfg, prologue, suffix,
                                 M, minter, fixups, c.blocks[static_cast<size_t>(k)], irClone))
            regionUnrollBroken(cfg, "internal phi predecessor outside the body region");
        c.entry[static_cast<size_t>(k)] = c.blocks[static_cast<size_t>(k)][r.headerCfg];

        unrollCarriedOut(info, M, c.carriedCur);   // this copy's carried outputs feed the next
    }

    // ---- Chain the copies ----
    // Each clone's edge to the ORIGINAL latch was left alone by the cloner (it
    // leaves the region); retarget it to the next copy, or to the new latch for
    // the last. The early-exit edge already points at the original target and is
    // deliberately untouched -- that is the whole point of the transform.
    for (int k = 0; k < U; ++k) {
        BasicBlock* nextEntry = (k + 1 < U) ? c.entry[static_cast<size_t>(k + 1)] : c.latch;
        size_t retargeted = 0;
        for (auto& kv : c.blocks[static_cast<size_t>(k)])
            retargeted += cfgRetargetEdges(*kv.second, r.latch, nextEntry);
        if (retargeted == 0) regionUnrollBroken(cfg, "copy has no edge to the latch to retarget");
    }
    return c;
}

// The value an original `latch -> exit` edge carried, as produced by the unrolled loop, or
// NO_REG. The remainder entry leaves to the exit only when ZERO iterations remain, so the
// last iteration that ran was copy U-1 and its clone is the value the rolled latch would
// have handed over. The IV step is the one latch value it CAN produce: after copy U-1 the
// rolled latch's `iv + 1` is ivPhiNew + U, which the new latch already names as ivNext. A
// complete unroll has no new latch, so the add goes at the top of the remainder entry.
static VReg regionValueAtRemEntry(const RegionUnroll& r, RegionCopies& c, uint8_t ivWidth,
                                  VRegMinter& minter, VReg orig) {
    if (orig == NO_REG) return NO_REG;
    if (r.regionDefs.count(orig)) return cfgRemapReg(orig, c.map[static_cast<size_t>(r.U - 1)]);
    const VReg ivStepped = r.info->ivStepped;
    if (orig == ivStepped) {
        if (c.ivAtRem == NO_REG) {
            c.ivAtRem = minter.mintLike(ivStepped);
            auto& ri = c.rem->instructions;
            ri.insert(ri.begin(), unrollIvOffset(c.ivAtRem, c.ivPhiNew, r.U, r.info->step, ivWidth));
        }
        return c.ivAtRem;
    }
    return regionDefinedOutside(r, orig) ? NO_REG : orig;
}

// The new loop's control: copy 0's phis, the new latch, the remainder entry, the guard
// spliced in after the preheader, and the original header's phis given the remainder
// entry's edge.
static void wireRegionLoop(CFG& cfg, const RegionUnroll& r, RegionCopies& c, uint8_t ivWidth,
                           VRegMinter& minter, std::vector<PhiFixup>& fixups) {
    const UnrollInfo& info = *r.info;
    const VReg iv = info.ivPhiResult;
    const VReg ivInit = info.ivInit;
    const VReg ivStepped = info.ivStepped;
    const int U = r.U;
    // Where the guard and the remainder entry send the rolled loop: its header, or the one
    // block in front of it.
    BasicBlock* const rolledEntry = c.remPreheader ? c.remPreheader : r.header;
    // ---- Copy 0's phis ----
    if (!r.complete)
        insertUnrollEntryPhis(c.entry[0], {c.ivPhiNew, ivInit, c.ivNext}, c.accNew,
                              unrollCarriedInits(info), c.carriedCur, {c.nmainGuard}, c.latch,
                              fixups);

    // ---- The new latch ----
    // Complete: the last copy ran the final iteration, so it only passes on.
    {
        auto& li = c.latch->instructions;
        if (!r.complete) {
            li.push_back(unrollIvOffset(c.ivNext, c.ivPhiNew, U, info.step, ivWidth));
            li.push_back(unrollCmp(c.ivNext, c.nmain, r.cmpWidth));
            li.push_back(unrollJccTo(r.contOp, c.entry[0]));
        }
        li.push_back(Instr::jmp(c.rem));
    }

    // ---- The remainder entry: the rolled loop's own induction test ----
    // Falling out of the unrolled loop leaves n-ivNext in [0, U-1] iterations,
    // and the rolled loop tests the IV in its LATCH, not its header -- so
    // jumping straight to the header runs one iteration too many whenever the
    // trip count was an exact multiple of U. Re-enter through a copy of the
    // latch's test: continue -> header (whose IV phi takes ivNext on this edge,
    // exactly as it takes ivStepped on the rolled latch's), else -> the loop's
    // own exit (otherwise, e.g., a match loop reads one byte past its window).
    // Complete: zero iterations remain by construction, so it is the counted exit.
    {
        auto& ri = c.rem->instructions;
        if (!r.complete) {
            ri.push_back(unrollCmp(c.ivNext, c.boundReg, r.cmpWidth));
            ri.push_back(unrollJccTo(r.contOp, rolledEntry));
        }
        ri.push_back(Instr::jmp(r.loopExit));
    }

    // ---- The guard, spliced between the preheader and the original header ----
    // Complete: the preheader entering the loop IS the first iteration running
    // (the loop is rotated), so the guard only seeds the IV.
    {
        auto& gi = c.guard->instructions;
        if (r.complete) {
            gi.push_back(Instr::mov_ri(c.ivPhiNew, info.initConst));
            gi.push_back(Instr::jmp(c.entry[0]));
        } else {
            if (c.nmainGuard != c.guard)
                emitUnrollHeadroomGuard(gi, c.boundReg, info.step, U, r.cmpWidth, r.contOp,
                                        c.nmainGuard, rolledEntry);
            emitUnrollGuard(c.nmainGuard->instructions, minter, c.nmain, c.boundReg,
                            unrollBoundIsConst(info), unrollBoundConst(info), ivInit,
                            info.initIsConst, info.initConst, U, info.step, r.cmpWidth, r.contOp,
                            c.entry[0], rolledEntry);
        }
        cfgRetargetEdges(*r.preheader, r.header, c.guard);
    }

    // ---- The original header's phis gain the remainder entry's edge ----
    // Its predecessors become [guard, latch, rem] (plus nmainGuard after a headroom
    // guard): entered from the guard when the main loop is skipped, from its own latch,
    // and from rem when the unrolled loop runs out AND the induction test says
    // iterations remain. Complete: nothing enters it any more; it is orphaned at the end.
    if (r.complete) return;
    int idx = 0;
    for (Instruction& in : r.header->instructions) {
        if (in.op != OpRegistry::PHI) { ++idx; continue; }
        PhiFixup f; f.block = r.header; f.idx = idx;
        VReg fromPre = NO_REG, fromLat = NO_REG, fromEe = NO_REG;
        if (in.rd == iv) { fromPre = ivInit; fromLat = ivStepped; fromEe = c.ivNext; }
        else {
            for (size_t k = 0; k < info.carriedPhis.size(); ++k)
                if (in.rd == info.carriedPhis[k].phiResult) {
                    fromPre = info.carriedPhis[k].initInput;
                    fromLat = info.carriedPhis[k].latchInput;
                    fromEe  = c.carriedCur[k];
                    break;
                }
        }
        if (fromPre == NO_REG) regionUnrollBroken(cfg, "header phi is neither the IV nor a carried value");
        // The values arriving from outside the rolled loop, by the edge that brings each.
        std::vector<std::pair<BasicBlock*, VReg>> entering{{ c.guard, fromPre }};
        if (c.nmainGuard != c.guard) entering.push_back({ c.nmainGuard, fromPre });
        entering.push_back({ c.rem, fromEe });
        if (c.remPreheader) {
            // They merge in the preheader, and the header sees one value from one block: the
            // shape every loop pass after this one asks for (collectAffineIVs wants a header
            // with a latch and ONE other predecessor).
            const VReg merged = minter.mintLike(in.rd);
            auto& pi = c.remPreheader->instructions;
            const int at = static_cast<int>(pi.size());
            pi.push_back(Instr::phi(merged, {fromPre, fromEe}));
            addPhiFixup(fixups, c.remPreheader, at, "unroll.rem.preheader", std::move(entering));
            f.edges.push_back({ c.remPreheader, merged });
            f.edges.push_back({ r.latch, fromLat });
        } else {
            const std::pair<BasicBlock*, VReg> fromRem = entering.back();
            entering.pop_back();
            f.edges = std::move(entering);
            f.edges.push_back({ r.latch, fromLat });
            f.edges.push_back(fromRem);
        }
        fixups.push_back(std::move(f));
        ++idx;
    }
    if (c.remPreheader) c.remPreheader->instructions.push_back(Instr::jmp(r.header));
}

// The edges an existing phi of `blk` keeps: each predecessor with its current value, but
// none from the original loop on a complete unroll, which orphans it.
static void regionKeepPhiEdges(const RegionUnroll& r, PhiFixup& f, const Instruction& phi,
                               const CFGBlock* blk) {
    for (size_t p = 0; p < blk->predecessors.size(); ++p) {
        CFGBlock* pred = blk->predecessors[p];
        if (!pred || !pred->irBlock || (r.complete && r.loopSet.count(pred))) continue;
        f.keepEdges.push_back({ pred->irBlock, (p < phi.callArgs.size()) ? phi.callArgs[p] : NO_REG });
    }
}

// The counted exit's phis gain the remainder entry's edge: it leaves to the loop's own exit
// when no iterations remain, so each phi there needs the value the rolled `latch -> exit`
// edge would have carried, produced by the unrolled loop. Not when the exit IS the
// early-exit target: the early-exit merge owns those phis and adds the edge itself.
static void regionCountedExitPhis(CFG& cfg, const RegionUnroll& r, RegionCopies& c,
                                  uint8_t ivWidth, VRegMinter& minter,
                                  std::vector<PhiFixup>& fixups) {
    if (r.exitIsEeTarget) return;
    if (cfgPredSlot(r.exitCfg, r.latchCfg) < 0)
        regionUnrollBroken(cfg, "loop exit has no edge from the latch");
    for (size_t i = 0; i < r.loopExit->instructions.size(); ++i) {
        Instruction& in = r.loopExit->instructions[i];
        if (in.op != OpRegistry::PHI) break;
        PhiFixup f; f.block = r.loopExit; f.idx = static_cast<int>(i);
        regionKeepPhiEdges(r, f, in, r.exitCfg);
        const VReg v = regionValueAtRemEntry(r, c, ivWidth, minter,
                                             cfgPhiArgFrom(in, r.exitCfg, r.latchCfg));
        if (v == NO_REG)
            regionUnrollBroken(cfg, "cannot produce an exit phi's value at the remainder entry");
        f.edges.push_back({ c.rem, v });
        fixups.push_back(std::move(f));
    }
}

// Rematerialize a merged value's def chain into an exit edge's landing block, rooted at the
// IV. Pattern-matching the IV vreg itself is not enough: the exit target uses the WIDENED
// form (`iv=v59` but the merge wants v60 = movx v59), so a one-vreg special case sinks
// nothing. Walk the chain instead, accept only cheap pure ops whose leaves are the IV or
// loop-invariant, and fall back to the body's value if anything else turns up -- a value
// that cannot be recomputed on the edge is simply one that stays where it is. `out` gets
// the chain, deps first.
static bool regionRematChain(const RegionUnroll& r, VReg v, std::vector<const Instruction*>& out,
                             std::unordered_set<VReg>& seen, int depth) {
    if (depth > 6) return false;
    if (v == r.info->ivPhiResult) return true;   // the root
    // A physreg is a re-readable leaf only if nothing in the region writes it.
    if (x64::isPhysicalIndex(v)) return hwIndex(v) < 16 && !r.regionWritten.contains(v);
    if (!r.regionDefs.count(v)) return true;          // loop-invariant leaf
    if (!seen.insert(v).second) return true;          // already collected
    auto it = r.regionDefInstr.find(v);
    if (it == r.regionDefInstr.end()) return false;
    const Instruction& in = *it->second;
    const Op op = in.op;
    if (!(op == Op::MOVX_RR || op == Op::MOV_RR || op == Op::COPY ||
          op == Op::ADD_RI  || op == Op::SUB_RI || op == Op::LEA_R)) return false;
    VRegList us; InstrAccess::getUses(in, us);
    for (VReg u : us)
        if (u != NO_REG && !regionRematChain(r, u, out, seen, depth + 1)) return false;
    out.push_back(&in);
    return true;
}

// The value `orig` arrives with on copy k's exit edge (landing block `land`):
// rematerialized there when its chain allows, else the copy's own clone. Shared by the
// merged-value phis and by the EXISTING exit phis, which need exactly the same per-copy
// value on their new edges. NO_REG means "could not produce it on this edge" and the caller
// must decline. Every case is spelled out because letting `RM[orig]` default-insert for a
// value the chain never defined would hand the exit phi a vreg with no definition at all.
static VReg regionValueForCopy(const RegionUnroll& r, const RegionCopies& c, BasicBlock* land,
                               uint8_t ivWidth, VRegMinter& minter, VReg orig, int k) {
    if (orig == NO_REG) return NO_REG;
    // Defined outside the loop: same value on every edge, and it dominates the landing block.
    auto dit = r.regionDefInstr.find(orig);
    if (dit == r.regionDefInstr.end()) {
        if (r.regionDefs.count(orig)) return NO_REG;   // in-region, no def found
        // Defined in the loop but OUTSIDE the cloned region (the latch)
        // is not available here; anything else is loop-invariant.
        return regionDefinedOutside(r, orig) ? NO_REG : orig;
    }
    const VReg iv = r.info->ivPhiResult;
    std::vector<const Instruction*> chain;
    std::unordered_set<VReg> seen;
    if (!regionRematChain(r, orig, chain, seen, 0))
        return cfgRemapReg(orig, c.map[static_cast<size_t>(k)]);
    std::unordered_map<VReg, VReg> RM;
    VReg ivx = minter.mintLike(iv);
    land->instructions.push_back(unrollIvOffset(ivx, c.ivPhiNew, k, r.info->step, ivWidth));
    RM[iv] = ivx;
    for (const Instruction* src : chain) {
        Instruction cl = cfgCloneRemap(*src, RM);
        VReg oldDef = InstrAccess::getDef(*src);
        VReg newDef = minter.mintLike(oldDef);
        cl.rd = newDef;
        RM[oldDef] = newDef;
        land->instructions.push_back(cl);
    }
    if (orig == iv) return ivx;
    auto rit = RM.find(orig);
    if (rit != RM.end()) return rit->second;
    // The chain accepted it but produced no def for it -- fall back to
    // the copy's own clone rather than invent a name.
    return cfgRemapReg(orig, c.map[static_cast<size_t>(k)]);
}

// Merge each copy's values at the early-exit target. It had ONE predecessor and used the
// loop's values directly; it now has U+1, and each copy reaches it with its own. Insert a
// phi per such value and rewrite the uses. This is the fragile part, so a value that cannot
// be merged is a decline, never a guess.
static void mergeRegionEarlyExit(CFG& cfg, const RegionUnroll& r, RegionCopies& c,
                                 uint8_t ivWidth, VRegMinter& minter,
                                 std::vector<PhiFixup>& fixups) {
    static const bool recTrace = kUnrollRecognize.asBool();
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    const int U = r.U;
    BasicBlock* eeTarget = r.eeTarget;
    std::vector<VReg> needMerge;
    for (const Instruction& in : eeTarget->instructions) {
        if (in.op == OpRegistry::PHI) continue;
        VRegList us; InstrAccess::getAllUses(in, us);
        for (VReg u : us)
            if (r.regionDefs.count(u) &&
                std::find(needMerge.begin(), needMerge.end(), u) == needMerge.end())
                needMerge.push_back(u);
    }
    // SINK the per-copy IV onto the exit EDGE. The body's `iv+k` is folded
    // into the load's displacement (`[base + iv*4 + 4k]`), so after
    // address-mode folding it feeds NOTHING but this phi -- a value wanted
    // on a path taken at most once, computed eagerly in every copy (a
    // `lea`+`movx` per element against gcc's single `add`). Giving each copy a one-instruction landing block on its exit edge
    // moves the add to the cold path and leaves the body's copy dead for
    // DCE, so the hot element cost becomes `cmp`+`jg` alone.
    if (recTrace && cfgDebugFnMatches(fnName)) {
        std::string vs;
        for (VReg v : needMerge) { vs += " v"; vs += std::to_string((int)v.num()); }
        std::fprintf(stderr, "[UNROLL-EE-MERGE] %s : iv=v%d merging%s\n",
                     fnName, static_cast<int>(r.info->ivPhiResult.num()), vs.empty() ? " <none>" : vs.c_str());
    }
    std::vector<BasicBlock*> exitEdge(static_cast<size_t>(U), nullptr);
    for (int k = 0; k < U; ++k) {
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "ee.x%d", k);
        NewCfgBlock xb = cfgMakeBlock(cfg, lbl);
        exitEdge[static_cast<size_t>(k)] = xb.ir;
        size_t retargeted = 0;
        for (auto& kv : c.blocks[static_cast<size_t>(k)])
            retargeted += cfgRetargetEdges(*kv.second, eeTarget, xb.ir);
        if (retargeted == 0) regionUnrollBroken(cfg, "copy has no early-exit edge to retarget");
        if (recTrace && cfgDebugFnMatches(fnName)) {
            std::string bl;
            for (auto& kv : c.blocks[static_cast<size_t>(k)]) {
                bl += " ";
                bl += kv.second->label.c_str();
            }
            std::fprintf(stderr, "[UNROLL-EE-EDGE] %s copy %d -> %s ; copy blocks:%s\n",
                         fnName, k, xb.ir->label.c_str(), bl.c_str());
        }
    }

    std::vector<Instruction> newPhis;
    std::unordered_map<VReg, VReg> useRewrite;
    // Per copy, the value each merged vreg arrives with. Defaults to the
    // copy's own clone; the IV is recomputed in the landing block instead.
    std::vector<std::vector<VReg>> argOf(needMerge.size(),
                                         std::vector<VReg>(static_cast<size_t>(U), NO_REG));
    for (size_t m = 0; m < needMerge.size(); ++m)
        for (int k = 0; k < U; ++k) {
            const VReg v = regionValueForCopy(r, c, exitEdge[static_cast<size_t>(k)], ivWidth,
                                              minter, needMerge[m], k);
            if (v == NO_REG) regionUnrollBroken(cfg, "cannot produce a merged value on a copy's exit edge");
            argOf[m][static_cast<size_t>(k)] = v;
        }
    // NOTE: the landing blocks are terminated at the very END of this
    // function, not here. regionValueForCopy appends its rematerialization to them
    // and is called AGAIN below for the existing exit phis; terminating
    // early put that second round after the `jmp`, where it never runs --
    // the def-less PHI args VERIFY reported as `strict-ssa-undef`.
    for (VReg v : needMerge) {
        VReg merged = minter.mintLike(v);
        std::vector<VReg> args(static_cast<size_t>(U) + 1, v);
        newPhis.push_back(Instr::phi(merged, args));
        useRewrite[v] = merged;
    }
    if (!newPhis.empty()) {
        auto& ti = eeTarget->instructions;
        // Rewrite uses BEFORE inserting, so the new phis' own args are not
        // rewritten to themselves.
        for (Instruction& in : ti) {
            if (in.op == OpRegistry::PHI) continue;
            in = cfgCloneRemap(in, useRewrite);
        }
        ti.insert(ti.begin(), newPhis.begin(), newPhis.end());
        for (size_t p = 0; p < newPhis.size(); ++p) {
            PhiFixup f; f.block = eeTarget; f.idx = static_cast<int>(p);
            const VReg orig = needMerge[p];
            // EVERY pre-existing edge carries `orig` -- the value the block
            // used before the rewrite, whose def dominated the block and so
            // dominates each of them. Naming only the header's edge left the
            // others (the counted `latch -> exit` edge, when the two exits
            // are the same block) filled with NO_REG.
            for (CFGBlock* pred : r.eeTargetCfg->predecessors)
                if (pred && pred->irBlock && !(r.complete && r.loopSet.count(pred)))
                    f.keepEdges.push_back({ pred->irBlock, orig });
            for (int k = 0; k < U; ++k)              // each copy's landing block
                f.edges.push_back({ exitEdge[static_cast<size_t>(k)],
                                    argOf[p][static_cast<size_t>(k)] });
            if (r.exitIsEeTarget) {                  // ... and the remainder entry
                const VReg vr = regionValueAtRemEntry(r, c, ivWidth, minter, orig);
                if (vr == NO_REG)
                    regionUnrollBroken(cfg, "cannot produce a merged value at the remainder entry");
                f.edges.push_back({ c.rem, vr });
            }
            fixups.push_back(std::move(f));
        }
    }
    // Phis ALREADY in eeTarget need their arg lists extended to the new
    // predecessors too, or applyPhiFixups fills those slots with NO_REG.
    // E.g. a search loop's `j` live out of the loop for an `if (j == nlen)`
    // test: the exit block carries a loop-closed phi for it, and each copy
    // must contribute the value IT would have exited with.
    // The value on the EXITING BLOCK's edge is the one to reproduce per copy
    // -- same regionValueForCopy the merged phis use. Keyed on `eeFromCfg` rather
    // than the header because the exit may leave from any body block; for a
    // header exit the two are the same block and this reads identically.
    for (size_t i = newPhis.size(); i < eeTarget->instructions.size(); ++i) {
        Instruction& in = eeTarget->instructions[i];
        if (in.op != OpRegistry::PHI) break;
        PhiFixup f; f.block = eeTarget; f.idx = static_cast<int>(i);
        regionKeepPhiEdges(r, f, in, r.eeTargetCfg);
        if (cfgPredSlot(r.eeTargetCfg, r.eeFromCfg) < 0)
            regionUnrollBroken(cfg, "existing exit phi has no edge from the exiting block");
        const VReg fromExiting = cfgPhiArgFrom(in, r.eeTargetCfg, r.eeFromCfg);
        for (int k = 0; k < U; ++k) {
            const VReg v = regionValueForCopy(r, c, exitEdge[static_cast<size_t>(k)], ivWidth,
                                              minter, fromExiting, k);
            if (v == NO_REG)
                regionUnrollBroken(cfg, "cannot produce an existing exit phi's value on a copy's edge");
            f.edges.push_back({ exitEdge[static_cast<size_t>(k)], v });
        }
        // The remainder entry reaches here on the COUNTED exit, so it needs
        // the latch edge's value, not the header's.
        if (r.exitIsEeTarget) {
            if (cfgPredSlot(r.eeTargetCfg, r.latchCfg) < 0)
                regionUnrollBroken(cfg, "existing exit phi has no edge from the latch");
            const VReg vr = regionValueAtRemEntry(r, c, ivWidth, minter,
                                                  cfgPhiArgFrom(in, r.eeTargetCfg, r.latchCfg));
            if (vr == NO_REG)
                regionUnrollBroken(cfg, "cannot produce an existing exit phi's value at the remainder entry");
            f.edges.push_back({ c.rem, vr });
        }
        fixups.push_back(std::move(f));
    }

    // Terminate the landing blocks LAST -- every regionValueForCopy call above
    // appends to them, so a `jmp` emitted any earlier strands whatever the
    // later calls add.
    for (int k = 0; k < U; ++k)
        exitEdge[static_cast<size_t>(k)]->instructions.push_back(Instr::jmp(eeTarget));
}

// A complete unroll orphans the original loop. Nothing enters it now, but its exit edges
// would still make it a predecessor of the exit blocks whose phis were just rebuilt without
// it. Point them back into the loop, as fullUnrollMultiBlock does with its latch.
static void orphanRegionLoop(const RegionUnroll& r) {
    std::unordered_set<BasicBlock*> loopIr;
    for (CFGBlock* B : r.info->loop->blocks) loopIr.insert(B->irBlock);
    for (CFGBlock* B : r.info->loop->blocks)
        for (Instruction& in : B->irBlock->instructions) {
            if (in.targetBlock && !loopIr.count(in.targetBlock)) in.targetBlock = r.header;
            for (auto& sc : in.switchCases)
                if (sc.target && !loopIr.count(sc.target)) sc.target = r.header;
        }
}

// Partial (or, with `complete`, full) unroll by CFG duplication: U clones of the body
// region chained ahead of the untouched original loop, which stays as the rolled remainder.
// For a body with one early exit or one that branches and rejoins. A partial one's new loop
// (the copies, entered at copy 0) in `*mainHeader`, null for a complete one.
static bool unrollOneRegionClone(CFG& cfg, const UnrollInfo& info, int U, bool complete,
                                 VRegMinter& minter, std::vector<PhiFixup>& fixups,
                                 const MentionIndex& mentions, BasicBlock** mainHeader) {
    *mainHeader = nullptr;
    static const bool recTrace = kUnrollRecognize.asBool();
    const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
    RegionUnroll r{};
    r.info = &info;
    r.U = U;
    r.complete = complete;
    if (const char* why = regionUnrollPreflight(cfg, info, minter, r, mentions)) {
        if (recTrace && cfgDebugFnMatches(fnName))
            std::fprintf(stderr, "[UNROLL-EE-DECLINE] %s U=%d%s : %s\n", fnName, U,
                         complete ? " complete" : "", why);
        return false;
    }
    const uint8_t ivWidth = unrollIvWidth(info);
    RegionCopies c = buildRegionCopies(cfg, r, ivWidth, minter, fixups);
    wireRegionLoop(cfg, r, c, ivWidth, minter, fixups);
    regionCountedExitPhis(cfg, r, c, ivWidth, minter, fixups);
    if (r.hasEe) mergeRegionEarlyExit(cfg, r, c, ivWidth, minter, fixups);
    if (complete) orphanRegionLoop(r);
    else *mainHeader = c.entry[0];
    return true;
}

// ============================================================================
// Full unroll of a multi-block-body const-trip loop.
// ============================================================================
// The body is a single-entry (header) single-exit (one block -> advance) region
// with internal control flow (an if/else for a round-dependent branch -- e.g.
// SHA-1's f/k chain) and possibly internal merge phis. For each of `trip` copies
// the WHOLE region is cloned: IV := const, carried values threaded copy->copy,
// intra-body branch targets remapped to the clones, internal phis cloned with a
// PhiFixup, and the body-exit edge (-> advance) rewired to the next copy's entry
// (or `exit` for the last). No loop control survives. Each copy k has a known
// constant IV, so the cloned round-dependent branch const-folds downstream (the
// f/k collapse). Unlike the single-block flat path this clones invariants per
// copy (no sharing) -- CSE/DCE dedups; the full-unroll const-trip targets carry
// no rematerializable FP-const chains (the hazard unrollPerCopyWork guards on
// the flat paths).
static bool fullUnrollMultiBlock(CFG& cfg, const UnrollInfo& info, int64_t trip,
                          VRegMinter& minter, std::vector<PhiFixup>& fixups,
                          MentionIndex& mentions) {
    if (trip <= 0) return false;
    // Same reason as the flat const-trip path: an early exit makes `trip` an
    // upper bound, and this path deletes the loop control entirely.
    if (info.earlyExitBody) return false;
    LoopInfo* L = info.loop;
    CFGBlock* headerCfg = info.header;
    CFGBlock* latchCfg = info.latch;
    BasicBlock* header    = headerCfg->irBlock;
    BasicBlock* preheader = info.preheader->irBlock;
    BasicBlock* latch     = latchCfg->irBlock;
    BasicBlock* exit      = info.exit->irBlock;

    // Body region = loop blocks except the LATCH. The advance (IV increment) is
    // INCLUDED in the cloned region: a do-while puts the increment in the if/else
    // merge block, so excluding "advance" splits the two arms into two blocks that
    // both exit to it (>1 body-exit -> bail). Including it, the single body-exit is
    // the block whose successor is the LATCH -- the advance for a for/while, the
    // merge(=advance) for a do-while. The cloned `i' = ivk + step` is dead (each
    // copy gets its own constant IV) and DCE'd, so this is correctness-neutral for
    // the for/while shape and enables the do-while shape.
    std::vector<CFGBlock*> bodyBlocks;
    CFGBlock* bodyExit = nullptr;
    for (CFGBlock* B : L->blocks) {
        if (B == latchCfg) continue;
        bodyBlocks.push_back(B);
        for (CFGBlock* s : B->successors)
            if (s == latchCfg) {
                if (bodyExit && bodyExit != B) return false;  // >1 body-exit
                bodyExit = B;
            }
    }
    if (!bodyExit) return false;

    const VReg iv = info.ivPhiResult;

    // Capture each carried exit phi's non-latch (guard) inputs BEFORE surgery.
    const std::vector<ExitMerge> exitMerges = captureExitMerges(info, exit, latchCfg);
    eraseDeadPhiSet(cfg, info.deadExitPhiVRegs);

    // Clone the region `trip` times, threading carried values copy->copy.
    std::vector<VReg> carriedCur = unrollCarriedInits(info);
    std::vector<BasicBlock*> entryOf(static_cast<size_t>(trip));
    std::vector<BasicBlock*> exitCloneOf(static_cast<size_t>(trip));
    std::unordered_map<VReg, VReg> lastM;   // final copy's value map (do-while direct-use)
    for (int64_t k = 0; k < trip; ++k) {
        VReg ivk = minter.mintLike(iv);   // stands in for iv in this copy
        std::unordered_map<VReg, VReg> M = unrollCopySeed(info, ivk, carriedCur);

        // Clone each body block; map old->clone (by CFGBlock and by BasicBlock).
        // The IV is a known constant in this copy, so it is seeded as the header
        // clone's prologue rather than threaded.
        std::unordered_map<CFGBlock*, BasicBlock*> blockMap;
        std::unordered_map<BasicBlock*, BasicBlock*> irClone;
        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), ".u%lld", static_cast<long long>(k));
        InstrVec prologue{ Instr::mov_ri(ivk, info.initConst + k * info.step) };
        if (!cloneBodyRegionCopy(cfg, bodyBlocks, headerCfg, prologue, suffix,
                                 M, minter, fixups, blockMap, irClone))
            return false;   // internal phi pred outside the body
        entryOf[static_cast<size_t>(k)] = blockMap[headerCfg];
        exitCloneOf[static_cast<size_t>(k)] = blockMap[bodyExit];
        unrollCarriedOut(info, M, carriedCur);
        lastM = M;   // last iteration wins -> final copy's value map
    }

    // Wire each copy's body-exit (its JMP to the LATCH) to the next copy's entry,
    // or to `exit` for the last copy. (The advance block is now inside the cloned
    // region; the edge that leaves it is the one to the latch.)
    for (int64_t k = 0; k < trip; ++k) {
        BasicBlock* target = (k + 1 < trip) ? entryOf[static_cast<size_t>(k + 1)] : exit;
        cfgRetargetEdges(*exitCloneOf[static_cast<size_t>(k)], latch, target);
    }

    // preheader -> copy 0's entry.
    auto& pi = preheader->instructions;
    while (!pi.empty() && (pi.back().op == Op::X86_JMP || pi.back().op == Op::X86_RET))
        pi.pop_back();
    pi.push_back(Instr::jmp(entryOf[0]));

    // Neutralize the orphaned latch's exit edge (retarget to header).
    cfgRetargetEdges(*latch, exit, header);

    // Rewire each carried exit phi to the last copy's carried output (its new
    // loop-side predecessor is the last copy's body-exit clone).
    rewireExitMerges(exit, exitMerges, exitCloneOf[static_cast<size_t>(trip - 1)], carriedCur, fixups);

    // Redirect DIRECT (non-phi) out-of-loop uses of orphaned in-loop defs to the
    // final copy's clones -- the do-while case (always-run body => loop-closed
    // value is a direct use of the in-loop def, no exit merge phi). Mirrors the
    // flat path; a no-op for while/for (those route through the exit phis above).
    {
        // It stands in for `ivStepped` (the map entry below says so), so it takes
        // that value's class.
        VReg ivFinal = minter.mintLike(info.ivStepped);
        BasicBlock* lastExit = exitCloneOf[static_cast<size_t>(trip - 1)];
        auto& lei = lastExit->instructions;
        size_t pos = lei.empty() ? 0 : lei.size() - 1;   // before the terminator
        lei.insert(lei.begin() + pos, Instr::mov_ri(ivFinal, info.initConst + trip * info.step));
        lastM[info.ivStepped] = ivFinal;
        std::unordered_set<CFGBlock*> loopSet(L->blocks.begin(), L->blocks.end());
        std::unordered_set<BasicBlock*> cloneSet;
        for (int64_t k = 0; k < trip; ++k) {
            cloneSet.insert(entryOf[static_cast<size_t>(k)]);
            cloneSet.insert(exitCloneOf[static_cast<size_t>(k)]);
        }
        auto outside = [&](CFGBlock* b) {
            return b->irBlock && !loopSet.count(b) && !cloneSet.count(b->irBlock);
        };
        auto remapsHere = [](const CFGBlock*, const Instruction& in) {
            return in.op != OpRegistry::PHI;   // exit phis: fixups above
        };
        remapUsesPastUnrolledLoop(cfg, mentions, lastM, outside, remapsHere, "fullUnrollMultiBlock");
    }

    return true;
}

// Pressure cost model: pick U for one recognized loop. Returns 1 to mean
// "do not unroll". Calibrated against the bench data (interchange/naive U4,
// tiled/sha1 U1):
//   - The GENUINE per-copy replication of the matmul FP inner loop is the XMM
//     values (the loaded operands + the accumulator). The GPR address arithmetic
//     is SHARED across copies -- LSR hoists the row base, the point-C displacement
//     fold shares the IV index -- so it does NOT replicate. Hence U is driven by
//     XMM headroom, not the (pre-fold) GPR `loc`, which is spurious here.
//   - But a loop already at/over the GPR budget pre-unroll (tiled: peak 24 > k)
//     cannot be helped -- unrolling only deepens the spill. Guard: peak GPR >= k
//     -> U1.
//   - Non-FP loops (no replicated XMM value) have no validated unroll win yet
//     (integer-ILP unrolling is a separate concern) -> U1.
//   - Body-cost cap (sha1's 84-instr loop) -> U1.

// Will the unrolled copies of this loop's carried reduction COLLAPSE INTO ONE?
//
// Reassociation folds a straight-line integer add chain into
// `base + sum(consts) + sum(count_r * r)` (reassociate.cpp). Unrolling a
// reduction `s = s + f(IV)` whose addend is AFFINE in the IV by U produces U
// copies over the SAME register plus U different constants -- exactly that
// form, so they become ONE instruction (`iter_sum_n`'s eight copies collapse to
// `lea r9d, [r9 + r11*8 + 28]`). When the addend is NOT affine -- a load, a
// product of loads, or an accumulator that is itself multiplied -- the copies
// stay U separate instructions and the per-element cost is FLAT in U.
//
// That distinction is what decides whether raising U past 4 is worth the
// REMAINDER. For an unknown trip count the expected remainder grows with U
// while control-flow amortization halves each doubling (3/U per element: 1->2
// saves 1.5, 2->4 saves 0.75, 4->8 only 0.375), so a flat body stops paying at
// 4 and a collapsing one keeps paying because its BODY also shrinks.
//
// MEASURED on a Horner loop (non-collapsing): at trip 15, U=8 leaves 7
// iterations in the un-unrolled remainder against U=4's 3 and costs 5.3%; at
// trip 16, where neither leaves a remainder, the SAME body is 4.4% FASTER at
// U=8. The remainder is the cost, not the body -- so this asks whether the
// main loop wins enough to outrun it, not whether the body is "expensive".
// Trip counts are runtime values, so the trip itself cannot be the
// discriminator.
//
// A SUM THAT SHORTENS is the third case, and the per-element cost is not flat
// there either. When the addends are not affine but do not read the sum (a sum
// of loads), the copies stay U instructions, yet reassociation builds them into
// a tree (a sum of the addends, added to the accumulator once): each doubling
// halves the carried add chain per element. Horner is not this -- its sum
// arrives through a multiply. Measured on a scalar byte sum: U=8 1.5x faster
// than U=4. Gated by `unroll-sum-past-cap`.
enum class UnrolledSum { None, Shortens, Collapses };

// Each value L defines, to its def. A vreg with no entry is invariant in L.
std::unordered_map<VReg, const Instruction*> loopDefMap(LoopInfo* L) {
    std::unordered_map<VReg, const Instruction*> defs;
    for (CFGBlock* B : L->blocks) {
        if (!B->reachable || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defs[d] = &in;
        }
    }
    return defs;
}

// What one iteration computes INTO L's carried values: the in-loop backward slice of the
// header phis' incoming values, the phis themselves left out. An unrolled body reassociates
// exactly these across its copies (a sum's addends become one tree), so they are the values
// whose copies are live together; a value outside it -- an address, a store's operand -- dies
// within its own copy.
std::unordered_set<VReg> carriedSlice(LoopInfo* L, const std::unordered_map<VReg, const Instruction*>& defs) {
    std::unordered_set<VReg> headerPhis, slice;
    VRegList stack;
    for (const Instruction& in : L->header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) continue;
        headerPhis.insert(in.rd);
        for (VReg a : in.callArgs) stack.push_back(a);
    }
    while (!stack.empty()) {
        const VReg v = stack.back();
        stack.pop_back();
        if (v == NO_REG || headerPhis.count(v) || slice.count(v)) continue;
        auto d = defs.find(v);
        if (d == defs.end()) continue;                   // invariant
        slice.insert(v);
        VRegList uses;
        InstrAccess::getAllUses(*d->second, uses);
        for (VReg u : uses) stack.push_back(u);
    }
    return slice;
}

UnrolledSum unrolledSumKind(const UnrollInfo& info, LoopInfo* L) {
    // Every refusal names itself under the unroll trace.
    auto none = [&](const char* why, VReg v) {
        CFG_DEBUG_PRINT("UnrollU", "  sum kind of loop@%s: none -- %s (v%u)\n",
                        L && L->header ? blockId(L->header).c_str() : "?", why, v.num());
        return UnrolledSum::None;
    };
    if (!L || !L->header || !L->header->irBlock) return none("no header", NO_REG);
    if (info.ivPhiResult == NO_REG) return none("no IV phi", NO_REG);
    const VReg ivPhi = info.ivPhiResult;

    // Defs INSIDE the loop. A vreg with no def here is loop-invariant, which is
    // an affine leaf (it contributes the same value to every copy).
    const std::unordered_map<VReg, const Instruction*> defInLoop = loopDefMap(L);

    // Affine in the IV: the IV itself, anything loop-invariant, or those
    // combined by add/sub/shift/multiply-by-constant. This is the class
    // reassociation can express as `count * r + const`.
    std::unordered_map<VReg, bool> memo;
    std::function<bool(VReg, int)> affine = [&](VReg v, int depth) -> bool {
        if (v == NO_REG || depth > 16) return false;
        if (v == ivPhi) return true;
        auto d = defInLoop.find(v);
        if (d == defInLoop.end()) return true;          // invariant leaf
        auto m = memo.find(v);
        if (m != memo.end()) return m->second;
        memo[v] = false;                                 // cycle guard
        const Instruction& in = *d->second;
        bool ok = false;
        switch (in.op) {
            case Op::ADD_RR: case Op::SUB_RR:
                ok = affine(in.rs1, depth + 1) && affine(in.rs2, depth + 1);
                break;
            case Op::ADD_RI: case Op::SUB_RI:
            case Op::SHL_RI: case Op::IMUL_RI:
            case Op::LEA_R:
                ok = affine(in.rs1, depth + 1);
                break;
            default:
                ok = isRegToRegMove(in.op) ? affine(in.rs1, depth + 1) : false;
                break;
        }
        memo[v] = ok;
        return ok;
    };

    // Does `v`, defined in the loop, read `target` within one iteration? Through its operands'
    // in-loop defs, stopping at the header's other phis: what they carry is another value's
    // chain (the IV's, for an address), not this accumulator's.
    std::unordered_set<VReg> seen;
    std::function<bool(VReg, VReg, int)> reads = [&](VReg v, VReg target, int depth) -> bool {
        if (v == target) return true;
        if (depth > 16) return true;                     // too deep to tell: assume it does
        if (!seen.insert(v).second) return false;
        auto d = defInLoop.find(v);
        if (d == defInLoop.end()) return false;          // invariant leaf
        if (d->second->op == OpRegistry::PHI) return false;
        VRegList uses;
        InstrAccess::getAllUses(*d->second, uses);
        for (VReg u : uses)
            if (u != NO_REG && reads(u, target, depth + 1)) return true;
        return false;
    };

    // Every header phi other than the IV is a carried accumulator. Flatten its
    // latch value as an add-tree: it must reach the accumulator phi EXACTLY once
    // (that is what makes it a running sum rather than a fresh computation). It
    // collapses when every other leaf is affine, and shortens when none of them
    // reads the accumulator.
    bool sawAccumulator = false;
    bool allAffine = true;
    for (const Instruction& phi : L->header->irBlock->instructions) {
        if (phi.op != OpRegistry::PHI || phi.rd == NO_REG) continue;
        if (phi.rd == ivPhi) continue;
        if (InstrAccess::isXmmVirtual(phi.rd, nullptr)) return none("an FP accumulator", phi.rd);

        // The latch input is whichever phi argument is defined inside the loop.
        VReg latchVal = NO_REG;
        for (VReg a : phi.callArgs)
            if (a != NO_REG && defInLoop.count(a)) latchVal = a;
        if (latchVal == NO_REG) return none("an accumulator not updated in the loop", phi.rd);

        int phiSeen = 0, guard = 0;
        std::vector<VReg> work{ latchVal };
        while (!work.empty()) {
            if (++guard > 128) return none("an add spine past 128 links", phi.rd);
            const VReg v = work.back();
            work.pop_back();
            if (v == NO_REG) return none("an add link with no operand", phi.rd);
            if (v == phi.rd) { ++phiSeen; continue; }
            auto d = defInLoop.find(v);
            if (d == defInLoop.end()) continue;          // invariant leaf
            const Instruction& in = *d->second;
            if (in.op == Op::ADD_RR) {
                work.push_back(in.rs1);
                work.push_back(in.rs2);
                continue;
            }
            if (in.op == Op::ADD_RI || in.op == Op::SUB_RI ||
                isRegToRegMove(in.op)) {
                work.push_back(in.rs1);
                continue;
            }
            // Not an add link, so it stands as an addend. Horner fails here: the
            // accumulator arrives through an IMUL, so the phi is never reached
            // down an add spine at all, and the IMUL addend reads it.
            if (affine(v, 0)) continue;
            seen.clear();
            if (reads(v, phi.rd, 0)) return none("an addend that reads its accumulator", v);
            allAffine = false;
        }
        if (phiSeen != 1) return none("an accumulator its add spine does not reach exactly once", phi.rd);
        sawAccumulator = true;
    }
    if (!sawAccumulator) return none("no accumulator", NO_REG);
    return allAffine ? UnrolledSum::Collapses : UnrolledSum::Shortens;
}

bool isSseArithConsumer(Op op) {
    return op == Op::MULSD_RR || op == Op::ADDSD_RR ||
           op == Op::SUBSD_RR || op == Op::DIVSD_RR ||
           op == Op::MULSS_RR || op == Op::ADDSS_RR ||
           op == Op::SUBSS_RR || op == Op::DIVSS_RR;
}
bool isXmmFoldableDef(Op op) {
    return op == Op::MOVSD_RM || op == Op::MOVSS_RM ||
           op == Op::MOVSD_RR || op == Op::MOVSS_RR;
}
bool isGprArithConsumer(Op op) {
    return op == Op::ADD_RR || op == Op::SUB_RR ||
           op == Op::AND_RR || op == Op::OR_RR  || op == Op::XOR_RR ||
           op == Op::IMUL_RR ||
           op == Op::SHL_RR || op == Op::SHR_RR || op == Op::SAR_RR ||
           op == Op::CMP_RR || op == Op::TEST_RR;
}
bool isGprFoldableDef(Op op) {
    return op == Op::MOV_RM || op == Op::MOVX_RM || op == Op::MOV_RR;
}

// The loop's pass-through values of one register class (`xmm`) that the post-unroll
// folds collapse away, so they hold no register at any point: a def of `isFoldableDef`
// shape, single-use in the loop, whose use is an `isConsumer` op -- directly, or down a
// chain of up to four such single-use copies.
//
// Also tracked: for each single-use foldable-def-shaped vreg, which vreg
// consumes it. Lets us propagate foldability through pass-through chains
// like `v103=MOVSD_RM; v111=MOVSD_RR v103; v112=ADDSD_RR v111,v110` --
// v111 is foldable (single-use into ADDSD), which after biased-coalesce
// makes v103 fold too (its single use v111 collapses onto v103's phys).
std::unordered_set<VReg> foldablePassThroughs(LoopInfo* L, Function* fn,
                                              const std::unordered_set<VReg>& defsInLoop, bool xmm,
                                              bool (*isConsumer)(Op), bool (*isFoldableDef)(Op)) {
    std::unordered_map<VReg, int> useCountInLoop;
    std::unordered_map<VReg, Op> defOpInLoop;
    std::unordered_map<VReg, Op> singleUseOpInLoop;
    std::unordered_map<VReg, VReg> singleUseDstInLoop;
    for (CFGBlock* B : L->blocks) {
        if (!B->reachable || !B->irBlock) continue;
        for (auto& in : B->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d != NO_REG && InstrAccess::isXmmVirtual(d, fn) == xmm && defsInLoop.count(d))
                defOpInLoop[d] = in.op;
            VRegList us;
            InstrAccess::getUses(in, us);
            for (VReg u : us) {
                if (InstrAccess::isXmmVirtual(u, fn) != xmm || !defsInLoop.count(u)) continue;
                ++useCountInLoop[u];
                singleUseOpInLoop[u] = in.op;
                if (d != NO_REG) singleUseDstInLoop[u] = d;
            }
        }
    }
    std::unordered_set<VReg> foldable;
    for (const auto& [v, defOp] : defOpInLoop) {
        if (!isFoldableDef(defOp)) continue;
        auto it = useCountInLoop.find(v);
        if (it == useCountInLoop.end() || it->second != 1) continue;
        auto us = singleUseOpInLoop.find(v);
        if (us == singleUseOpInLoop.end()) continue;
        if (isConsumer(us->second)) { foldable.insert(v); continue; }
        // Transitive: single-use into another foldable copy whose consumer
        // is (eventually) a consumer op. Walk the copy chain up to a small
        // depth to catch `MOVSD_RM -> MOVSD_RR -> ADDSD_RR` shapes.
        if (isFoldableDef(us->second)) {
            VReg cur = v;
            for (int steps = 0; steps < 4; ++steps) {
                auto nxt = singleUseDstInLoop.find(cur);
                if (nxt == singleUseDstInLoop.end()) break;
                VReg d2 = nxt->second;
                auto op2 = singleUseOpInLoop.find(d2);
                if (op2 == singleUseOpInLoop.end()) break;
                if (isConsumer(op2->second)) {
                    foldable.insert(v);
                    break;
                }
                if (!isFoldableDef(op2->second)) break;
                auto uc = useCountInLoop.find(d2);
                if (uc == useCountInLoop.end() || uc->second != 1) break;
                cur = d2;
            }
        }
    }
    return foldable;
}

// Count "accumulator chains" = the SSE stores of the body's widest STREAM. Each
// MOVSD_MR / MOVSS_MR terminates an FMA chain (load-mul-add-store), and a body
// unrolled at the source stores one stream at consecutive offsets: the matmul
// family's `C[c]`, `C[c + 1]` .. `C[c + 3]` (tiled = 1 chain, tiled_unroll4 /
// inter_unroll4 = 4). Auto-unrolling multiplies chains by U -- a body with 4 chains
// at U=8 becomes 32 chains, which exceeds decode/scheduling capacity and regresses
// even when the SSA-static pxLoc estimate stays at 1 (each chain dies before the
// next starts, so live-range peak is 1 no matter the chain count).
//
// Stores to DIFFERENT streams are not a source unroll: a fused update of two arrays,
// `x[i] = ..; y[i] = ..`, stores each once, and counting it as two chains would
// decline it (measured: 1.13 ns / element at U=1 against the two separate loops'
// 0.76, both unrolled by 8). So a store joins the stream of the stores whose
// address has its step and differs from it by a constant (`rangeBaseOf` of the
// start). An address SCEV does not model as affine has no stream to name; those
// share one, which is the plain count when nothing is known.
int storeStreamWidth(LoopInfo* L, ScalarEvolution& sev) {
    struct Stream { const Scev* base; int64_t step; int n; };
    std::vector<Stream> streams;
    int unknown = 0;
    int widest = 0;
    for (CFGBlock* B : L->blocks) {
        if (!B->reachable || !B->irBlock) continue;
        for (auto& in : B->irBlock->instructions) {
            if (in.op != Op::MOVSD_MR && in.op != Op::MOVSS_MR) continue;
            const Scev* addr = sev.getAccessAddr(in);
            int64_t step = 0;
            const Scev* start = nullptr;
            const bool affine = addr && sev.affineInLoop(addr, L, step, start) && start;
            if (kUnrollRecognize)
                std::fprintf(stderr, "[UNROLL-STREAM] loop@%s store addr=%s affine=%d step=%lld base=%s\n",
                             blockId(L->header).c_str(), addr ? sev.str(addr).c_str() : "-", affine ? 1 : 0,
                             static_cast<long long>(step),
                             affine ? sev.str(sev.rangeBaseOf(start)).c_str() : "-");
            if (!affine) {
                widest = std::max(widest, ++unknown);
                continue;
            }
            const Scev* base = sev.rangeBaseOf(start);
            Stream* s = nullptr;
            for (Stream& t : streams)
                if (t.base == base && t.step == step) { s = &t; break; }
            if (!s) {
                streams.push_back({base, step, 0});
                s = &streams.back();
            }
            widest = std::max(widest, ++s->n);
        }
    }
    return widest;
}

// The register-pressure and size facts computeUnrollFactor decides from.
struct UnrollPressure {
    int cost, rawCost;
    int peakGpr, peakXmm, peakGprCallee;
    int phiLocGpr, phiLocXmm, phiLocCallee;
    int locGpr, locXmm;   // values the loop defines live at each class's peak, its header phis among them
    // The largest U in {1, 2, 4, 8} at which every point's single-chain pressure fits
    // (`unroll-temps-skip-affine`); -1 when not measured.
    int chainUGpr, chainUXmm;
    int kGpr, kXmm, kCalleeGpr;
    int xmmStores;     // the SSE stores of the widest address stream (storeStreamWidth)
    int renameEdges;   // carried phis fed directly by another carried phi
};

// The carried header phis whose incoming value IS another carried phi: a pure rename,
// the rotation shape (see chooseUnrollFactor's SERIAL-CARRY note).
int carriedRenameEdges(LoopInfo* L) {
    int edges = 0;
    std::unordered_set<VReg> headerPhiDefs;
    for (auto& in : L->header->irBlock->instructions)
        if (in.op == OpRegistry::PHI && in.rd != NO_REG)
            headerPhiDefs.insert(in.rd);
    // A phi's incoming value is rarely the other phi DIRECTLY: `a0 = a1`
    // is copy-interposed, and CopyElim only runs at the END of the SSA
    // pipeline (after the unroller), so the copies are still there.
    // resolveCopy is the shared loop-scoped copy-follow (over
    // InstrAccess::traceCopyOrigin, the same primitive TCO / regalloc /
    // the affine-IV recognizer use) -- do not hand-roll another walk.
    for (auto& in : L->header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI || in.rd == NO_REG) continue;
        for (VReg a : in.callArgs) {
            if (a == NO_REG || a == in.rd) continue;
            const VReg src = resolveCopy(L, a);
            if (src != NO_REG && src != in.rd && headerPhiDefs.count(src)) {
                ++edges;
                break;
            }
        }
    }
    return edges;
}

int chooseUnrollFactor(const UnrollInfo& info, UnrollPressure& up, const char*& why);

int computeUnrollFactor(CFG& cfg, const UnrollInfo& info, AnalysisManager& am,
                        int kGpr, int kXmm, const VRegSet& lacGpr) {
    LoopInfo* L = info.loop;
    Function* fn = cfg.function;
    if (!L || !fn) return 1;
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    const RegionalLivenessResult* regional = live ? live->regionalIfEnabled(cfg, am) : nullptr;
    if (!live) return 1;

    // Body cost + the set of values defined INSIDE the loop (per-copy locals)
    // + the set USED inside the loop. A GPR vreg live ACROSS the loop but
    // neither used nor defined in it is a TRANSIT value: BeladySpill drops it to
    // a stack slot (it reloads only at its deeper use, OUTSIDE this loop), so it
    // does NOT occupy a GPR in the loop body. Counting such values in peakGpr
    // would decline a loop (peak >= k -> U=1) whose pressure the spill makes
    // fictional, with idle callee-saved regs as the headroom an unroll needs. Phi inputs
    // ARE counted as uses (loop-carried values occupy registers; BeladySpill
    // does not transit-drop them). `PHORM_UNROLL_NO_TRANSIT_DISCOUNT=1` reverts.
    static const bool discountTransit =
        !kUnrollNoTransitDiscount;
    std::unordered_set<VReg> defsInLoop;
    std::unordered_set<VReg> usesInLoop;
    // Body size comes from the shared helper so the unroller and the actor
    // reduction charge cannot drift apart on what a loop body costs. The
    // def/use collection below stays here -- it feeds this pass's register
    // pressure model, which is nobody else's business.
    //
    // The ONE axis they differ on is the preemption check, and deliberately:
    // this budget is about code size, where the check is free. Charging it
    // here would shrink the effective budget for every actor loop and could
    // stop it unrolling (unrolling an actor loop measured 2.26x). The
    // reduction pass passes its own non-zero cost.
    // FOLD-AWARE, because this budget is about the code that will EXIST and the
    // unroller runs before the passes that shrink it (see loopBodyCostFolded).
    // The raw count is kept alongside for the trace, so a decision can still be
    // read against the IR actually in front of you.
    const int rawCost = loopBodyCost(L, /*checkCost=*/0);
    const int cost = loopBodyCostFolded(L);
    collectRegionDefsUses(L->blocks, defsInLoop, usesInLoop);

    // Post-fold-aware XMM pressure: exclude pass-through XMM vregs that
    // emit_prepare / coalesce collapses away before emission. Two shapes:
    //   1. MOVSD_RM / MOVSS_RM  V, [mem]     ; folds INTO the single-use
    //      MULSD_RR / ADDSD_RR / SUBSD_RR / DIVSD_RR consumer as *_RM_MEM.
    //   2. MOVSD_RR / MOVSS_RR  V, src       ; coalesced away by biased
    //      colouring when src is dying (the commutative-mul `a`-copy).
    // Both cases have V single-use inside the loop with the use being an
    // SSE arith op reading V. Counting V at each program point in pxLoc
    // over-estimates the peak (e.g. 3), when the emitted body has only 1
    // xmm live at any instant (the accumulator in the mulsd/addsd/store
    // chain). Excluding foldable pass-throughs lets U=8 fit for FMA-shape
    // bodies while still declining for kernels whose accumulators genuinely
    // interfere (e.g. manually-unrolled ones, which do saturate xmm pressure).
    const std::unordered_set<VReg> foldableXmm =
        foldablePassThroughs(L, fn, defsInLoop, true, isSseArithConsumer, isXmmFoldableDef);

    // Post-fold-aware GPR pressure -- mirrors the XMM logic above. Consumer
    // set is the r/r integer arith / cmp / test / shift family; foldable def
    // set is MOV_RM (memory load) and MOV_RR (reg copy). Lets integer
    // kernels be evaluated for auto-unroll, not only FP ones.
    const std::unordered_set<VReg> foldableGpr =
        foldablePassThroughs(L, fn, defsInLoop, false, isGprArithConsumer, isGprFoldableDef);

    // Loop-carried PHI outputs -- only the ones at the loop HEADER are truly
    // rotating across iterations. Within-iteration merge phis (e.g. from
    // if/else chains inside the body) aren't loop-carried; their live ranges
    // don't cross unroll copies. Counting them would over-estimate SHA-1's
    // 80-round loop as phi=12 (5 header phis + 6 body merge phis + IV)
    // instead of the true 6 (5 accumulators + IV).
    int phiLocGpr = 0, phiLocXmm = 0;
    if (L->header && L->header->irBlock) {
        for (auto& in : L->header->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            VReg d = in.rd;
            if (d == NO_REG) continue;
            if (InstrAccess::isXmmVirtual(d, fn)) ++phiLocXmm;
            else           ++phiLocGpr;
        }
    }

    // Peak GPR/XMM pressure, split into invariant vs local at the peak point
    // for each class. Post-fold discount from the foldable{Xmm,Gpr} sets is
    // applied inline. peakGpr/peakXmm capture the single-iter peak; the
    // per-class pow2Delta below models post-unroll pressure as
    //   inv + (peak - phiLoc) + phiLoc*U <= k
    // which collapses to pow2Delta(peak-phiLoc, phiLoc, k) once inv is folded
    // into peak.
    // Peak GPR/XMM pressure via the shared register-pressure model. Walk the
    // loop's blocks in order; discount foldable pass-throughs (both classes) +
    // transit-dropped GPR invariants; split invariant vs local by defsInLoop; no
    // def-at-point (this is a liveBefore-only walk) and no callee sub-budget /
    // early exit.
    // THE CALLEE-SAVED SUB-BUDGET. A value live ACROSS a full-clobber call
    // cannot sit in a caller-saved register, so its seat comes from the
    // callee-saved set -- 7 on Win64 (k_gpr 14 minus 7 volatile), not 15. Unroll
    // replicates such a value per copy like any other local, but against that
    // much smaller budget. Without this, a loop whose body is one call to a
    // large #asm block would unroll and more than double its stack traffic,
    // while a loop with 2 values across the call against 7 seats is unaffected.
    //
    // Same set and same budget arithmetic belady_spill uses, via the same shared
    // helper (computeLiveAcrossCall, run by the caller), so the unroller cannot form a
    // different opinion from the allocator that will have to honour it.
    const int kCalleeGpr =
        (kGpr > static_cast<int>(x64::NUM_CALLER_SAVED))
            ? (kGpr - static_cast<int>(x64::NUM_CALLER_SAVED)) : 0;

    // A single chain's copies overlap everywhere but on the chain, so what one copy adds at
    // a point is the per-copy values live THERE: the carried slice (what the iteration
    // computes into the chain, which the unrolled body reassociates across copies), less
    // what is affine in L with a constant step (copy k's instance is the same value plus
    // k*step, reached as a displacement off one register). U fits when every point fits,
    // pressure + (U-1) * per-copy. (Counting every loop value at the one-copy peak would
    // hold a body of six address values, like `b[i] -= e[i-1] * b[i-1]`, to U=2, measured
    // 14% slower than the U=8 it fits.)
    static const bool skipAffine = kUnrollTempsSkipAffine.asBool();
    std::unordered_set<VReg> perCopyDefs;
    int needGpr[4] = {0, 0, 0, 0}, needXmm[4] = {0, 0, 0, 0};   // the worst point at U = 1, 2, 4, 8
    if (skipAffine) {
        ScalarEvolution& se = *am.getResult<ScalarEvolutionAnalysis>(cfg);
        for (VReg v : carriedSlice(L, loopDefMap(L))) {
            int64_t step = 0;
            const Scev* start = nullptr;
            // A nonzero step: affineInLoop also takes an opaque value (a load, a product of
            // loads) as `start + 0*i`, and those are exactly the per-copy temporaries.
            if (!InstrAccess::isXmmVirtual(v, fn) && se.affineInLoop(se.getSCEV(v), L, step, start) &&
                step != 0)
                continue;
            perCopyDefs.insert(v);
        }
    }

    PressurePolicy pol;
    pol.region = &L->blocks;
    pol.defsInRegion = skipAffine ? &perCopyDefs : &defsInLoop;
    if (skipAffine)
        pol.onPoint = [&](const PressurePoint& p) {
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("UnrollPt", "  %s:%zu gpr=%u(per-copy %u) xmm=%u(per-copy %u)\n",
                                blockId(p.block).c_str(), p.idx, p.gpr, p.gprLocal, p.xmm, p.xmmLocal);
            for (int s = 0; s < 4; ++s) {
                const int more = (1 << s) - 1;
                needGpr[s] = std::max(needGpr[s], static_cast<int>(p.gpr + more * p.gprLocal));
                needXmm[s] = std::max(needXmm[s], static_cast<int>(p.xmm + more * p.xmmLocal));
            }
        };
    pol.addDefAtPoint = false;
    pol.calleeGpr = &lacGpr;
    pol.include = [&](VReg vr) -> bool {
        if (InstrAccess::isXmmVirtual(vr, fn)) return foldableXmm.count(vr) == 0;
        if (discountTransit && !defsInLoop.count(vr) && !usesInLoop.count(vr))
            return false;                   // transit-dropped GPR invariant
        return foldableGpr.count(vr) == 0;
    };
    PressureResult pr = computePressure(cfg, cfg.function, live.get(), regional,
                                        PressureBudget{}, pol);
    const int peakGpr = static_cast<int>(pr.peakGpr);
    const int peakXmm = static_cast<int>(pr.peakXmm);
    const int peakGprCallee = static_cast<int>(pr.peakGprCallee);

    // The carried values that are ALSO callee-saved-required -- the ones that
    // replicate per copy against kCalleeGpr rather than kGpr. Counted the same
    // way phiLocGpr is, over the header phis, so the two headroom sums are
    // commensurable.
    int phiLocCallee = 0;
    if (L->header && L->header->irBlock) {
        for (auto& in : L->header->irBlock->instructions) {
            if (in.op != OpRegistry::PHI) continue;
            VReg d = in.rd;
            if (d == NO_REG || InstrAccess::isXmmVirtual(d, fn)) continue;
            if (lacGpr.count(d)) ++phiLocCallee;
        }
    }

    auto fitU = [&](const int* need, int k) {
        if (!skipAffine) return -1;
        int u = 1;
        for (int s = 1; s < 4; ++s)
            if (need[s] <= k) u = 1 << s;
        return u;
    };
    UnrollPressure up{cost, rawCost, peakGpr, peakXmm, peakGprCallee, phiLocGpr, phiLocXmm,
                      phiLocCallee, static_cast<int>(pr.locGprAtPeak), static_cast<int>(pr.locXmmAtPeak),
                      fitU(needGpr, kGpr), fitU(needXmm, kXmm),
                      kGpr, kXmm, kCalleeGpr,
                      storeStreamWidth(L, *am.getResult<ScalarEvolutionAnalysis>(cfg)), 0};
    const char* why = "ok";
    const int u = chooseUnrollFactor(info, up, why);
    // PHORM_UNROLL_METRICS reports from HERE, inside the model that actually
    // decides, so the numbers cannot disagree with the decision.
    if (kUnrollMetrics)
        std::fprintf(stderr,
            "[UNROLL] %s loop@%s cost=%d(raw %d) GPR=%d/%d(phi=%d loc=%d) XMM=%d/%d(phi=%d loc=%d) "
            "acrossCall=%d/%d(phi=%d) stores=%d renameEdges=%d -> U=%d (%s)\n",
            fn->name.c_str(), blockId(L->header).c_str(), cost, rawCost,
            peakGpr, kGpr, phiLocGpr, up.locGpr,
            peakXmm, kXmm, phiLocXmm, up.locXmm,
            peakGprCallee, kCalleeGpr, phiLocCallee,
            up.xmmStores, up.renameEdges, u, why);
    // What `cost` is made of, one line per instruction: its charge (instrCost, 1 for all
    // but a call) and whether loopBodyCostFolded discounts it as address arithmetic a SIB
    // operand absorbs: what a vector body counts that its emitted code does not have.
    static const bool costLines = kUnrollMetrics.asBool();
    if (costLines) {
        std::unordered_set<VReg> addrFolded;
        collectAddressFoldedDefs(L, addrFolded);
        // "dead": a def nothing in the whole function reads (not the loop, not past it).
        std::unordered_set<VReg> read;
        for (const auto& blk : cfg.blocks) {
            if (!blk || !blk->reachable || !blk->irBlock) continue;
            for (const Instruction& in : blk->irBlock->instructions) {
                VRegList uses;
                InstrAccess::getUses(in, uses);
                for (VReg r : uses) read.insert(r);
            }
        }
        for (const CFGBlock* B : L->blocks) {
            if (!B || !B->reachable || !B->irBlock) continue;
            for (const Instruction& in : B->irBlock->instructions) {
                const int c = InstrAccess::instrCost(in, 0);
                const VReg d = InstrAccess::getDef(in);
                const bool dead = d != NO_REG && !read.count(d) && !InstrAccess::hasSideEffects(in.op);
                std::fprintf(stderr, "[UNROLL-COST] loop@%s %s c=%d%s%s  %s\n", blockId(L->header).c_str(),
                             blockId(B).c_str(), c, d != NO_REG && addrFolded.count(d) ? " addr-fold" : "",
                             dead ? " dead" : "", renderInstr(in).c_str());
            }
        }
    }
    if (cfgDebugActive())
        CFG_DEBUG_PRINT("UnrollU",
            "%s loop@%s cost=%d(raw %d) GPR=%d/%d(phi=%d loc=%d) XMM=%d/%d(phi=%d loc=%d) "
            "acrossCall=%d/%d(phi=%d) stores=%d "
            "renameEdges=%d chainU=%d/%d -> U=%d (%s)\n",
            fn->name.c_str(), blockId(L->header).c_str(), cost, rawCost,
            peakGpr, kGpr, phiLocGpr, up.locGpr,
            peakXmm, kXmm, phiLocXmm, up.locXmm,
            peakGprCallee, kCalleeGpr, phiLocCallee,
            up.xmmStores, up.renameEdges, up.chainUGpr, up.chainUXmm, u, why);
    return u;
}

// The unroll factor from `up`'s pressure and size, its reason in `why`; sets
// `up.renameEdges` when the serial-carry rule looked for them.
int chooseUnrollFactor(const UnrollInfo& info, UnrollPressure& up, const char*& why) {
    LoopInfo* L = info.loop;
    const int cost = up.cost;
    const int peakGpr = up.peakGpr, peakXmm = up.peakXmm, peakGprCallee = up.peakGprCallee;
    const int phiLocGpr = up.phiLocGpr, phiLocXmm = up.phiLocXmm, phiLocCallee = up.phiLocCallee;
    const int kGpr = up.kGpr, kXmm = up.kXmm, kCalleeGpr = up.kCalleeGpr;
    int u = 1;
    if (peakGpr == 0 && peakXmm == 0) {
        u = 1;
        why = "empty loop body (no register pressure)";
    } else {
        // Per-class headroom: inv shared once, loc replicated per copy. Cap
        // widened to 8 (the FMA-shape ceiling once foldable pass-throughs
        // are excluded from pxLoc/pxLocGpr). The body-size cap is LLVM's
        // runtime/partial count, against kUnrollCostBudget.
        // Manually-unrolled kernels with multiple independent XMM accumulators
        // keep declining (they don't match the foldable-passthrough pattern);
        // the GPR foldable-passthrough discount can drop pxLocGpr below the
        // 15-reg budget headroom.
        auto pow2Delta = [](int inv, int loc, int budget) {
            for (int t : {8, 4, 2}) if (inv + loc * t <= budget) return t;
            return 1;
        };
        // LLVM LoopUnrollPass's runtime/partial count: from DefaultUnrollRuntimeCount
        // (8), halve while the unrolled size, (size - BEInsns) * U + BEInsns, exceeds
        // PartialThreshold -- the target's LoopMicroOpBufferSize, 28 on clang's
        // default x86-64. BEInsns (2) is the compare+branch each copy no longer pays.
        // The default budget is measured, not LLVM's: 40 reproduces clang's factors
        // best over the bench kernels (30 of 50 loops), but a corpus A/B had 200
        // faster on ~30 kernels (up to 56%) and slower on five (up to 21%).
        auto llvmPartialCount = [](int c, int budget) {
            const int beInsns = 2;
            int t = 8;
            while (t > 1 && (c - beInsns) * t + beInsns > budget) t /= 2;
            return t;
        };
        static const int costBudget = kUnrollCostBudget.asInt();
        if (costBudget <= 2)
            throw std::runtime_error("unroll-cost-budget must exceed the 2 back-edge instructions");
        // Only phi-carried values replicate per unroll copy. Model:
        //   post-unroll peak = peakGpr - phiLocGpr + phiLocGpr*U
        // rearranged as pow2Delta(peak - phi, phi, k). Non-phi locals stay
        // at their single-iter peak because their live ranges from
        // successive copies don't overlap (each copy dies before the next
        // starts). This is the same shape as classical LLVM `LoopUnroll`
        // cost when it treats "recurrence" values distinctly from "in-loop"
        // temps. Skip either class if it has zero replicated pressure
        // (no phi outputs of that class) -- U bound comes from the other
        // class + cost budget in that case.
        // SERIAL-CARRY correction (PHORM_UNROLL_SERIAL_CARRY). The `phiLoc*U`
        // model above assumes each carried value gets its OWN register per
        // copy, which is the PARALLEL-ACCUMULATOR shape -- and that transform
        // is not implemented.
        // `unrollOne` threads carried values SERIALLY: one accumulator register
        // reused across the copies (`add rdx,r9` x4), one rotation window
        // renamed across the copies. Neither replicates, so the single-iteration
        // peak IS the post-unroll peak and pressure imposes no bound at all.
        //
        // Measured instance: a rotation carrying 9 (8 rotating values + IV) at
        // peak 10 of 15. The model predicts 1 + 9*2 = 19 > 15 and vetoes even
        // U=2, while U=8 allocates cleanly with ZERO spills and drops 9
        // movs/iteration to 0 (-27% across the harness, no regression). Default
        // ON; accumulator kernels carry no rename edges, so it never reaches them.
        //
        // Gated on a RENAME CYCLE, not on carried-ness. A blanket relaxation is
        // wrong: N independent accumulators (the `RegAlloc SIMD: 8 live xmm
        // accumulators` test) unroll into copies with NO dependence between
        // them, so the scheduler overlaps them and their temps ARE
        // simultaneously live -- pressure genuinely grows and the replicating
        // model is right. A rotation's copies are serially dependent (each xor
        // feeds the next), cannot overlap, and reuse one window of registers.
        //
        // The discriminator: in a rotation some carried phi's incoming value IS
        // another carried phi (a pure rename, a0 <- a1 <- a2 ...). An
        // accumulator's incoming value is a COMPUTATION over itself
        // (acc <- acc + x), never another carried phi. Requiring >= 2 rename
        // edges identifies a real permutation and excludes the accumulator
        // shape exactly.
        static const bool serialCarry = kUnrollSerialCarry.asBool();
        bool renameCycle = false;
        up.renameEdges = 0;
        if (serialCarry && L->header && L->header->irBlock) {
            up.renameEdges = carriedRenameEdges(L);
            renameCycle = (up.renameEdges >= 2);
        }
        // A SINGLE carried chain has nothing to overlap against, so the
        // replicating model does not apply to it either.
        //
        // `phiLoc*U` says each carried value takes its OWN register per copy.
        // That describes the PARALLEL-ACCUMULATOR transform, which is
        // unimplemented; `unrollOne` threads carried values SERIALLY, so copy
        // k+1's accumulator overwrites copy k's and the carried set occupies the
        // same registers at every U. The rename-cycle arm draws exactly this
        // conclusion for rotations.
        //
        // For ACCUMULATORS the limit is narrower: a body with N INDEPENDENT
        // accumulators unrolls into copies the scheduler can overlap, and their
        // per-copy TEMPS then are simultaneously live. Overlapping needs at least
        // TWO independent chains. One accumulator plus the IV is a single
        // dependence chain -- strictly serial, nothing to overlap against.
        //
        // Note `<= 2` counts the IV among the carried phis; the shape this
        // admits is "IV + at most one accumulator", not "up to two accumulators".
        //
        // MEASURED: the model predicts 1 + 2*8 = 17 GPRs and caps U at 4 for
        // such a sum, where the U=8 body uses THREE and is 49% faster (gcc's
        // `leal 28(%rdx,%rax,8), %edx` loop).
        //
        // When peak already exceeds the budget both arms return 1 (the
        // pow2Delta loop finds no t, since inv alone is over), so this changes
        // nothing for loops that spill at U=1.
        //
        // BUT ONLY THE CARRIED SET IS SERIAL. Each copy's own temporaries -- what it computes
        // before its one add to the chain -- do not read the chain, so the copies overlap and
        // those temporaries ARE simultaneously live: they replicate per copy even though the
        // carried values do not (e.g. three products and their partial sum at 12 of 15 GPRs
        // for one copy spill at U=4 and U=8, where U=2 fits, as clang chooses).
        // So a single chain replicates its temporaries -- the loop-defined values at the peak
        // that are not header phis, at least one -- in the same inv + loc*U fit
        // (`unroll-single-chain-temps`; off restores the flat 8).
        static const bool singleChain = kUnrollSingleChain.asBool();
        static const bool chainTemps = kUnrollSingleChainTemps.asBool();
        const bool singleChainGpr = singleChain && (phiLocGpr <= 2);
        const bool singleChainXmm = singleChain && (phiLocXmm <= 2);
        const int tempGpr = std::max(1, up.locGpr - phiLocGpr);
        const int tempXmm = std::max(1, up.locXmm - phiLocXmm);
        auto chainFit = [&](int peak, int temps, int k, int fitted) {
            if (!chainTemps) return peak <= k ? 8 : 1;
            if (fitted > 0) return fitted;
            return pow2Delta(peak - temps, temps, k);
        };
        // Without the false pressure veto U can rise to what the cost model
        // wants; going PAST 4 additionally needs the body itself to get
        // cheaper per element: a collapsing reduction, or a sum whose carried
        // chain reassociation shortens (see unrolledSumKind). Without that, the
        // extra doubling buys 0.375 control instructions per element and pays an
        // expected remainder that grows with U.
        static const bool sumPastCap = kUnrollSumPastCap.asBool();
        const UnrolledSum sumKind = unrolledSumKind(info, L);
        const bool collapses = sumKind == UnrolledSum::Collapses ||
                               (sumPastCap && sumKind == UnrolledSum::Shortens);
        // A class with nothing carried gets 8 whatever its peak, though one already over budget
        // repeats its spills per copy. Capping that at 1 (as the phi arms do) measured no win
        // past 0.11% and one kernel 1.14% slower -- the spilled values are invariants reloaded
        // from L1, and the second copy still overlaps.
        int u_xmm = (peakXmm > 0 && phiLocXmm > 0)
                        ? (renameCycle ? (peakXmm <= kXmm ? 8 : 1)
                           : singleChainXmm ? chainFit(peakXmm, tempXmm, kXmm, up.chainUXmm)
                                            : pow2Delta(peakXmm - phiLocXmm, phiLocXmm, kXmm))
                        : 8;
        int u_gpr = (peakGpr > 0 && phiLocGpr > 0)
                        ? (renameCycle ? (peakGpr <= kGpr ? 8 : 1)
                           : singleChainGpr ? chainFit(peakGpr, tempGpr, kGpr, up.chainUGpr)
                                            : pow2Delta(peakGpr - phiLocGpr, phiLocGpr, kGpr))
                        : 8;
        int u_cost = llvmPartialCount(cost, costBudget);
        // Same inv + loc*U <= budget shape as the two classes above, against the
        // callee-saved seats instead of the whole allocatable file. Loops with
        // nothing live across a call (peakGprCallee == 0, which is every
        // call-free loop) are unaffected: the class does not gate.
        int u_callee = (peakGprCallee > 0 && phiLocCallee > 0)
                           ? pow2Delta(peakGprCallee - phiLocCallee, phiLocCallee,
                                       kCalleeGpr)
                           : (peakGprCallee > kCalleeGpr ? 1 : 8);
        u = std::min({u_xmm, u_gpr, u_cost, u_callee});

        // Bound the EXTRA reach of the relaxation, and only that. Past 4 the
        // doubling needs a collapsing or shortening sum to pay (see
        // unrolledSumKind), but the cap must never take away a factor the
        // REPLICATING model permits (e.g. peak 8 with ONE carried phi: 7 + 1*8 == 15
        // fits the budget exactly; a flat cap at 4 would cost it 7.4%).
        //
        // A rename cycle is exempt outright: its U=8 win was measured directly
        // and its copies carry no reduction to collapse.
        const int u_gpr_old = (peakGpr > 0 && phiLocGpr > 0)
                                  ? pow2Delta(peakGpr - phiLocGpr, phiLocGpr, kGpr)
                                  : 8;
        const int u_xmm_old = (peakXmm > 0 && phiLocXmm > 0)
                                  ? pow2Delta(peakXmm - phiLocXmm, phiLocXmm, kXmm)
                                  : 8;
        const int u_old = std::min({u_xmm_old, u_gpr_old, u_cost});
        if (!renameCycle && !collapses) {
            const int cap = std::max(4, u_old);
            if (u > cap) { u = cap; why = "flat body (no collapsing reduction)"; }
        } else if (sumKind == UnrolledSum::Shortens && u > 4) {
            why = "a sum reassociation shortens";
        }
        // Source-level width cap: a body storing one stream N times already has N
        // concurrent accumulator chains from the user's own unroll; forcing
        // auto-U > 1 on top blows up scheduling (measured: hand-unrolled 4-store
        // kernels +348% at any auto-U>1, +6.9% at U=8). Cap at U=1 whenever one stream
        // takes more than one SSE store (storeStreamWidth). NOT applied to GPR
        // stores -- integer kernels with multiple state-var stores (sha1 writes
        // 5 hash regs per block) legitimately want unrolling, and there's no
        // equivalent "N concurrent chains" pathology for OOO integer scheduling.
        if (up.xmmStores > 1 && u > 1) { u = 1; why = "wide body (>1 SSE store in one stream)"; }
    }
    return u;
}

// --- Fold-discount full-unroll cost ------------------------------------------
// A flat trip*body cap over-REJECTS loops that simplify after unrolling: once the
// IV is a per-copy constant, the loop test, IV arithmetic, constant array indices,
// and IV-dependent branches all fold away (Phorm's post-unroll ConstProp +
// foldConstantBranches + DCE), and an if/else over the IV keeps only ONE arm per
// copy. This mirrors LLVM's analyzeLoopUnrollCost / GCC's eliminated_by_peeling:
// estimate the FOLDED copy size as the longest path of SURVIVING (non-foldable)
// instructions through the loop-body DAG. SHA-1's 80-round body is ~81 raw instrs
// but ~3x smaller folded (the 4-way f/k chain collapses to one arm + the test/
// index/IV math vanish), so trip*folded lands well under budget instead of
// tripping a raw-size cap by a hair.

// Longest surviving-instruction path from `b` to the latch over intra-loop edges,
// dropping the back edge (s == header) and loop exits. The body is a DAG once the
// single back edge is removed, so the memo terminates.
static int64_t loopLongestSurviving(
        CFGBlock* b, CFGBlock* header,
        const std::unordered_set<CFGBlock*>& inLoop,
        const std::unordered_map<CFGBlock*, int64_t>& surv,
        std::unordered_map<CFGBlock*, int64_t>& memo) {
    auto m = memo.find(b);
    if (m != memo.end()) return m->second;
    auto si = surv.find(b);
    int64_t self = (si != surv.end()) ? si->second : 0;
    memo[b] = self;                              // cycle guard (DAG once back edge dropped)
    int64_t add = 0;
    for (CFGBlock* s : b->successors) {
        if (s == header || !inLoop.count(s)) continue;
        add = std::max(add, loopLongestSurviving(s, header, inLoop, surv, memo));
    }
    return memo[b] = self + add;
}

// Does `v` hold one Local slot's address: a definition of it is a lea of a Local frame slot,
// or a register copy of a register that holds one, through any chain of copies (sdot's `s`
// reached the loop through a copy made in the preheader)? A backward walk over v's copy
// chain, read from the blocks naming each register. It was a forward closure from every lea
// in the function, re-scanned to a fixpoint for every loop the gate priced: loops x function,
// 271 ms of a 23k-instruction function on a generated program of container calls (growth
// exponent 2.10). Every block naming a register is read, reachable or not, as that
// whole-function scan read them, so the answer is the closure's own.
static bool holdsLocalSlotAddr(VReg v, const MentionIndex& mentions, std::unordered_map<VReg, bool>& memo) {
    if (v == NO_REG) return false;
    if (auto m = memo.find(v); m != memo.end()) return m->second;
    std::unordered_set<VReg> seen{v};
    std::vector<VReg> work{v};
    bool found = false;
    while (!work.empty() && !found) {
        const VReg x = work.back();
        work.pop_back();
        for (CFGBlock* b : mentions.blocksOf(x)) {
            if (!b->irBlock) continue;
            for (const Instruction& in : b->irBlock->instructions) {
                if (InstrAccess::getDef(in) != x) continue;
                if (in.op == Op::LEA_R)
                    if (const OpndSlot* s = std::get_if<OpndSlot>(&in.operand))
                        if (isLocalFrameSlot(s->slot)) { found = true; break; }
                const VReg src = InstrAccess::copySource(in);
                if (src != NO_REG && seen.insert(src).second) work.push_back(src);
            }
            if (found) break;
        }
    }
    memo[v] = found;
    return found;
}

// `outSurvivors`, when given, collects the instructions charged, for the gate's trace: a
// refusal that printed only the total named no instruction to discount.
static int64_t estimateFoldedCopySize(const UnrollInfo& info, int64_t trip, const MentionIndex& mentions,
                                      int64_t* outSurvBranches, std::vector<const Instruction*>* outSurvivors) {
    std::unordered_set<CFGBlock*> inLoop(info.loop->blocks.begin(),
                                         info.loop->blocks.end());

    // foldable-const closure: vregs that become a compile-time constant per copy.
    // Seed with the IV (a constant per copy) + every in-loop MOV_RI, then extend to
    // any PURE op whose every use is already foldable. isPure() excludes loads /
    // stores / calls -- a load from a constant address still executes, so its
    // result must NOT be treated as foldable (it survives).
    std::unordered_set<VReg> foldable;
    if (info.ivPhiResult != NO_REG) foldable.insert(info.ivPhiResult);
    if (info.ivStepped   != NO_REG) foldable.insert(info.ivStepped);
    for (CFGBlock* B : info.loop->blocks)
        if (B->irBlock)
            for (auto& in : B->irBlock->instructions)
                if (in.op == Op::MOV_RI) {
                    VReg d = InstrAccess::getDef(in);
                    if (d != NO_REG) foldable.insert(d);
                }
    bool grew = true;
    VRegList uses;
    while (grew) {
        grew = false;
        for (CFGBlock* B : info.loop->blocks) {
            if (!B->irBlock) continue;
            for (auto& in : B->irBlock->instructions) {
                if (in.op == OpRegistry::PHI) continue;       // only the IV phi folds (seeded)
                if (!InstrAccess::isPure(in.op)) continue;    // loads/stores/calls survive
                VReg d = InstrAccess::getDef(in);
                if (d == NO_REG || foldable.count(d)) continue;
                uses.clear(); InstrAccess::getUses(in, uses);
                bool all = true;
                for (VReg u : uses) if (!foldable.count(u)) { all = false; break; }
                if (all) { foldable.insert(d); grew = true; }
            }
        }
    }

    // A LOCAL BUFFER AT A PER-COPY-CONSTANT ADDRESS is registers once the loop is flat: the
    // late SRA (`sra-late`) promotes it, as the IV arithmetic above folds, so its loads and
    // stores are not charged either (gcc's eliminated_by_peeling, extended to the accesses
    // this pipeline also removes; neither gcc nor LLVM credits a stack buffer). A cost
    // estimate, not a promise: a buffer whose address escapes keeps them, costing size only,
    // and the credit is bounded to what registers could hold -- trip x width within the
    // sixteen ymm (512 bytes) -- so a long fill of an escaping array is still charged.
    // `localAddr`: a pure function of ONE Local slot's lea and per-copy constants. The lea or
    // a copy of it is asked of the register's chain (holdsLocalSlotAddr); the pure functions
    // of one such address are grown here, over the loop alone.
    std::unordered_map<VReg, bool> slotAddrMemo;
    std::unordered_set<VReg> localAddr;
    auto isLocalAddr = [&](VReg r) {
        return localAddr.count(r) != 0 || holdsLocalSlotAddr(r, mentions, slotAddrMemo);
    };
    for (bool grewAddr = true; grewAddr;) {
        grewAddr = false;
        for (CFGBlock* B : info.loop->blocks) {
            if (!B->irBlock) continue;
            for (const Instruction& in : B->irBlock->instructions) {
                if (in.op == OpRegistry::PHI || !InstrAccess::isPure(in.op)) continue;
                const VReg d = InstrAccess::getDef(in);
                if (d == NO_REG || foldable.count(d) || isLocalAddr(d)) continue;
                uses.clear(); InstrAccess::getUses(in, uses);
                int bases = 0;
                bool rest = true;
                for (VReg u : uses) {
                    if (isLocalAddr(u)) ++bases;
                    else if (!foldable.count(u)) rest = false;
                }
                if (rest && bases == 1) { localAddr.insert(d); grewAddr = true; }
            }
        }
    }
    auto localBufferAccess = [&](const Instruction& in) -> bool {
        const bool load = isMemLoad(in.op);
        const bool store = isMemStore(in.op) && !InstrAccess::isCompareOnly(in.op);
        if ((!load && !store) || isVecGather(in.op)) return false;
        const int64_t width = in.size ? in.size : 8;
        if (trip * width > 512) return false;
        const MemOperand m = memOperand(in);
        if (const SlotAddr* s = std::get_if<SlotAddr>(&m)) return isLocalFrameSlot(s->slot);
        if (const RegAddr* r = std::get_if<RegAddr>(&m))
            return r->base != NO_REG && isLocalAddr(r->base) && (r->index == NO_REG || foldable.count(r->index));
        return false;
    };

    // per-block surviving (emitted-after-fold) instruction count, plus a body-wide
    // count of surviving CONDITIONAL branches (an IV-dependent test folds to a
    // constant per copy and vanishes; a data-dependent one stays). The branch tally
    // gates a branch-explosion guard (GCC's max-peel-branches analog) at the caller.
    // Address terms FoldAddrModes will absorb into a SIB operand cost no
    // emitted instruction either (loopBodyCostFolded's point, on the full-unroll
    // side): charged, a 16-trip load loop would exceed the 256 cap where GCC
    // fully unrolls it under a TIGHTER budget, because its RTL unroller runs
    // after address selection and never sees the terms. Shared with the
    // partial-unroll model so the two budgets stay commensurable.
    static const bool foldCost = kUnrollFoldCost.asBool();
    std::unordered_set<VReg> addrFolded;
    if (foldCost) collectAddressFoldedDefs(info.loop, addrFolded);

    int64_t branchesTotal = 0;
    std::unordered_map<CFGBlock*, int64_t> surv;
    for (CFGBlock* B : info.loop->blocks) {
        int64_t n = 0;
        if (B->irBlock)
            for (auto& in : B->irBlock->instructions) {
                if (in.op == OpRegistry::NOP || in.op == OpRegistry::PHI) continue;
                VReg d = InstrAccess::getDef(in);
                if (d != NO_REG && foldable.count(d)) continue;     // const result -> folded
                if (d != NO_REG && addrFolded.count(d)) continue;   // absorbed into a SIB
                if (localBufferAccess(in)) continue;                 // the late SRA's
                // A copy between virtual registers is free: copy propagation and coalescing
                // remove it (gcc's estimate_num_insns charges an SSA copy nothing). sdot's
                // `A(x[i])` conversions are four of them a lane.
                if (isRegToRegMove(in.op) && x64::isVirtualReg(in.rd) && x64::isVirtualReg(in.rs1)) continue;
                // A register compare of per-copy constants (the latch's `cmp iv, trip`)
                // folds with the branch it feeds: it defines only flags, so the
                // constant-result test above never matched it.
                if (InstrAccess::isCompareOnly(in.op) && !accessesMemory(in.op)) {
                    uses.clear(); InstrAccess::getUses(in, uses);
                    bool allConst = true;
                    for (VReg u : uses) if (!foldable.count(u)) { allConst = false; break; }
                    if (allConst) continue;
                }
                if (isJumpOp(in.op)) {                               // folds iff cond is const
                    uses.clear(); InstrAccess::getUses(in, uses);
                    bool allConst = true;
                    for (VReg u : uses) if (!foldable.count(u)) { allConst = false; break; }
                    if (allConst) continue;
                    if (!uses.empty()) ++branchesTotal;              // conditional, survives
                }
                ++n;
                if (outSurvivors) outSurvivors->push_back(&in);
            }
        surv[B] = n;
    }
    if (outSurvBranches) *outSurvBranches = branchesTotal;

    std::unordered_map<CFGBlock*, int64_t> memo;
    return loopLongestSurviving(info.header, info.header, inLoop, surv, memo);
}

// Full-unroll COST GATE for one recognized constant-trip loop. All thresholds are
// Flags: a fold-discounted body-size budget SCALED UP by loop-nest depth (a deeper
// loop is hotter, earns more budget), a hard trip ceiling (block-count explosion),
// and a surviving-branch x trip ceiling (predictor pollution). Shared by the
// initial pass and the nested fixed-point rounds so the gate is identical, and
// separated from the application so the ROUTER can ask "would full unroll accept
// this?" without performing it -- one definition, two callers, so the predicate
// cannot drift.
//
// A DECLINE always traces, from either caller: only an ACCEPT is asked twice (and
// prints nothing), while a decline at the router sends the loop to PARTIAL and
// this function is never called again, so the reason would otherwise vanish.
static bool fullUnrollGateAccepts(CFG& cfg, const UnrollInfo& info, const MentionIndex& mentions) {
    // Never FULL-unroll a loop carrying an actor preemption check. The
    // recognizer tolerates that check so actor loops can be PARTIALLY unrolled
    // (strip-mining: the clones dedup to one, and the survivor charges the whole
    // unrolled body). Full unroll is different in kind -- it deletes the loop,
    // so the cloned checks land in straight-line code belonging to NO loop.
    // Ssa::ReductionCost keys on `blk->loop`, skips them, and every clone keeps
    // IRGen's flat placeholder (a 60-iteration loop that should charge 600 once
    // and never preempt would charge 60 x 100 and preempt 3 times).
    // Gated on actor-reachability, not merely on a check being present. IRGen
    // emits checks in every function and they are stripped from non-reachable
    // ones before the flood -- but a caller that drives the pipeline directly
    // (conphorm's loop harnesses) skips that strip, and an unconditional guard
    // there would block ordinary full unroll for code that will never run a
    // check ("a 2-deep constant-trip nest is fully flattened").
    if (cfg.function && cfg.function->isActorCode()) {
        for (CFGBlock* B : info.loop->blocks) {
            if (!B->irBlock) continue;
            for (auto& in : B->irBlock->instructions)
                if (InstrAccess::isPreemptCheck(in)) return false;
        }
    }
    // Read once, into statics, on the first call; a later change to these flags in
    // the same process is not seen.
    static const int64_t capFlag        = kFullUnrollCap.asInt();
    static const int64_t maxTripFlag    = kFullUnrollMaxtrip.asInt();
    static const int64_t depthBonusFlag = kFullUnrollDepthBonus.asInt();
    static const int64_t maxBranchFlag  = kFullUnrollMaxBranches.asInt();
    const int64_t fullUnrollCap      = capFlag > 0 ? capFlag : 256;
    const int64_t fullUnrollMaxTrip  = maxTripFlag > 0 ? maxTripFlag : 1024;
    const int64_t depthBonusPct      = depthBonusFlag >= 0 ? depthBonusFlag : 100;
    const int64_t maxUnrollBranches  = maxBranchFlag > 0 ? maxBranchFlag : 4096;

    const int64_t trip = info.scevTrip;
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    const std::string hlS = blockId(info.header);   // bind: blockId returns by value
    const char* hl = hlS.c_str();
    // A trip of one is the trivial full unroll: one copy, no back edge (both transforms take any
    // trip >= 1). Refused, it went to the partial unroller and stayed a loop plus a remainder.
    if (trip < 1) {
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("FullUnroll", "%s loop@%s: skip (trip %lld)\n", fn, hl, (long long)trip);
        return false;
    }
    // An upper bound is priced like an exact trip, but only small ones qualify:
    // every copy keeps its exit, so a long bounded unroll buys branches, not
    // straight-line code (LLVM's unroll-max-upperbound, default 8).
    if (info.tripIsUpperBound) {
        static const int64_t ubFlag = kFullUnrollMaxUpperbound.asInt();
        const int64_t maxUpperBound = ubFlag >= 0 ? ubFlag : 8;
        if (trip > maxUpperBound) {
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("FullUnroll", "%s loop@%s: skip (upper-bound trip %lld > max-upperbound %lld)\n",
                    fn, hl, (long long)trip, (long long)maxUpperBound);
            return false;
        }
    }
    if (trip > fullUnrollMaxTrip) {
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("FullUnroll", "%s loop@%s: skip (trip %lld > max-trip %lld)\n",
                fn, hl, (long long)trip, (long long)fullUnrollMaxTrip);
        return false;
    }
    int64_t survBranches = 0;
    std::vector<const Instruction*> survivors;
    const int64_t copySize = estimateFoldedCopySize(info, trip, mentions, &survBranches,
                                                    cfgDebugActive() ? &survivors : nullptr);
    const int64_t cost = trip * copySize;
    // budget = base * (1 + depthBonus%/100 * (depth - 1)); depth() >= 1 for a loop.
    const int64_t depth  = static_cast<int64_t>(info.loop->depth());
    const int64_t levels = depth > 1 ? depth - 1 : 0;
    const int64_t budget = fullUnrollCap * (100 + depthBonusPct * levels) / 100;
    if (cost > budget) {
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("FullUnroll",
                "%s loop@%s: skip (trip %lld x folded-copy %lld = %lld > budget %lld "
                "[base %lld, depth %lld])\n",
                fn, hl, (long long)trip, (long long)copySize, (long long)cost,
                (long long)budget, (long long)fullUnrollCap, (long long)depth);
        if (cfgDebugActive()) {
            // A charged access names its address base's def: a local buffer the credit missed
            // says why (a base this walk does not reach) without a dump of the function.
            std::unordered_map<VReg, const Instruction*> defOf;
            for (const auto& b : cfg.blocks)
                if (b->irBlock)
                    for (const Instruction& in : b->irBlock->instructions)
                        if (const VReg d = InstrAccess::getDef(in); d != NO_REG) defOf[d] = &in;
            for (const Instruction* in : survivors) {
                std::string base;
                if (isMemLoad(in->op) || isMemStore(in->op)) {
                    const VReg r = memBaseReg(*in);
                    auto it = r != NO_REG ? defOf.find(r) : defOf.end();
                    base = it != defOf.end() ? "  [base: " + renderInstr(*it->second) + "]" : "  [base: no def]";
                }
                CFG_DEBUG_PRINT("FullUnroll", "    charged: %s%s\n", renderInstr(*in).c_str(), base.c_str());
            }
        }
        return false;
    }
    if (survBranches * trip > maxUnrollBranches) {
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("FullUnroll",
                "%s loop@%s: skip (surviving-branches %lld x trip %lld = %lld > max-branches %lld)\n",
                fn, hl, (long long)survBranches, (long long)trip,
                (long long)(survBranches * trip), (long long)maxUnrollBranches);
        return false;
    }
    return true;
}

bool fullUnrollTakes(CFG& cfg, LoopInfo* L, ScalarEvolution& sev, const ConstDefIndex& constDefs,
                     const MentionIndex& mentions) {
    static const bool fullUnroll = kFullUnroll.asBool();
    UnrollInfo info;
    if (!fullUnroll || !recognizeUnrollableLoop(cfg, L, info, constDefs, mentions)) return false;
    const ScevTripCount tc = sev.getTripCount(L);
    if (tc.kind != ScevTripCount::Exact) return false;
    info.scevTrip = tc.trip;
    return info.initIsConst && info.boundResolvesToConst && fullUnrollGateAccepts(cfg, info, mentions);
}

bool fullUnrollNeverTakes(CFG& cfg, LoopInfo* L, ScalarEvolution& sev, const ConstDefIndex& constDefs,
                          const MentionIndex& mentions) {
    static const bool fullUnroll = kFullUnroll.asBool();
    if (!fullUnroll) return true;
    const ScevTripCount tc = sev.getTripCount(L);
    if (tc.kind != ScevTripCount::Exact) return true;
    UnrollInfo info;
    if (!recognizeUnrollableLoop(cfg, L, info, constDefs, mentions)) return false;   // its shape, for now
    info.scevTrip = tc.trip;
    return !(info.initIsConst && info.boundResolvesToConst) || !fullUnrollGateAccepts(cfg, info, mentions);
}

static bool applyFullUnrollWithGate(CFG& cfg, const UnrollInfo& info,
                                    VRegMinter& minter, std::vector<PhiFixup>& fixups,
                                    MentionIndex& mentions, CfgOfMap& cfgOf) {
    const bool accepted = [&]{ CFG_PASS_TIME("Unroll::Full.Gate");
                               return fullUnrollGateAccepts(cfg, info, mentions); }();
    if (!accepted) return false;
    const int64_t trip = info.scevTrip;
    const UnrollEditMark mark = markUnrollEdit(cfg, info, fixups);
    bool done = false;
    if (info.tripIsUpperBound) {
        BasicBlock* noLoopLeft = nullptr;   // complete: the loop is gone
        done = unrollOneRegionClone(cfg, info, static_cast<int>(trip), true, minter, fixups, mentions,
                                    &noLoopLeft);
    } else if (info.multiBlockBody) {
        CFG_PASS_TIME("Unroll::Full.MultiBlock");
        done = fullUnrollMultiBlock(cfg, info, trip, minter, fixups, mentions);
    } else {
        CFG_PASS_TIME("Unroll::Full.ConstTrip");
        done = fullUnrollConstTrip(cfg, info, trip, minter, fixups, mentions);
    }
    noteUnrollEdit(cfg, mark, fixups, mentions, cfgOf);
    return done;
}

// Fold block B's instructions into its predecessor A: drop A's trailing
// terminator (the `jmp B`), append B's body (a 1-input phi in B becomes a copy of
// its sole input, of the phi's register file), leaving A ending in B's own terminator;
// then clear B. Shared merge atom for mergeStraightLineBlocks and
// collapseLoopBodyChains. The CALLER guarantees A's sole exit is the jmp to B and
// B is single-predecessor(A), and owns the edge/phi/reachability bookkeeping.
static void foldBlockBodyInto(BasicBlock* A, BasicBlock* B) {
    auto& insA = A->instructions;
    insA.pop_back();                                   // drop A's `jmp B`
    for (auto& bi : B->instructions) {
        if (bi.op == OpRegistry::PHI) {
            // Single predecessor => 1-input phi => a copy of that input.
            VReg v = bi.callArgs.empty() ? NO_REG : bi.callArgs[0];
            if (bi.rd != NO_REG && v != NO_REG && bi.rd != v)
                insA.push_back(Instr::copy(bi.rd, v));
        } else {
            insA.push_back(bi);                        // B's body + its terminator
        }
    }
    B->instructions.clear();                           // B is now folded into A
}

// Collapse a loop's straight-line
// pass-through body-block CHAIN into the header, so a single-work reduction whose
// body was split across blocks by inlined leaves (`inline.exit.0/1/2`) becomes a
// single-block body the flat partial/full unroll path accepts. Merges only
// single-predecessor, single-successor, no-phi, JMP-terminated body blocks, and
// STOPS at the latch and the `advance` block (the IV increment) -- folding those
// into the header would pull the IV increment into the cloned work slice
// (miscompile) or destroy the latch test. Returns true if it merged >=1 block
// (the caller must rebuild edges + loop analysis before recognition). The CFG
// edge lists go stale as we merge, so the walk drives off the header's IR
// terminator and inspects each still-untouched successor's ORIGINAL edge lists.
static bool collapseLoopBodyChains(CFG& cfg) {
    static const bool trace = kUnrollRecognize.asBool();
    Function* fn = cfg.function;
    const CfgOfMap irToCfg = buildCfgOf(cfg);

    bool anyMerged = false;
    const ConstDefIndex constDefs(cfg);
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L || !L->header || !L->header->irBlock) continue;
        if (!L->children.empty()) continue;                 // innermost only
        if (L->backEdgeSources.size() != 1) continue;
        CFGBlock* header = L->header;
        CFGBlock* latch  = L->backEdgeSources[0];
        if (!latch || !latch->irBlock) continue;
        // `advance` = the block holding the IV increment, which the flat path re-threads
        // rather than clones, so it must not be merged into the header (nor the latch).
        // Taken from the affine-IV recognizer the unroller itself uses, NOT guessed as "the
        // latch's in-loop predecessor": once a CFG simplifier has merged the increment into
        // the latch, that predecessor is an empty `jmp` block, and protecting it would stop
        // the merge one block short (a body left two blocks, which the flat unroll declines).
        // A loop with no affine IV is not unrolled at
        // all, so there is nothing to collapse for.
        AffineIV aiv;
        if (!analyzeAffineIV(cfg, L, aiv, constDefs) || aiv.latch != latch) continue;
        CFGBlock* advance = aiv.advance;

        int mergedHere = 0;
        while (true) {
            auto& hins = header->irBlock->instructions;
            if (hins.empty() || hins.back().op != Op::X86_JMP) break;
            // The trailing `jmp B` must be the header's SOLE exit. A header that
            // ends `Jcc X ; ... ; jmp B` still passes the checks below -- B's
            // predecessor list is DEDUPED, so even `jne B ; ... ; jmp B` (both
            // edges from this one header) reports predecessors.size()==1 -- but
            // foldBlockBodyInto pops only the TRAILING jmp, so the earlier Jcc
            // survives and now targets the CLEARED B: a reachable terminatorless
            // block. The JIT then falls through it into whatever block layout put
            // next (an infinite loop when that is the back-edge trampoline) and
            // the interpreter halts on it, returning a garbage value. Mirror
            // mergeStraightLineBlocks' cleanA guard.
            if (!endsWithSoleTerminator(header->irBlock)) {
                if (trace) {
                    CFG_DEBUG_PRINT("UnrollChain",
                        "%s: DECLINE fold into %s -- header has an earlier "
                        "control-flow instr (its trailing jmp is not the sole exit)\n",
                        fn ? fn->name.c_str() : "?",
                        blockId(header).c_str());
                }
                break;
            }
            BasicBlock* tgtIr = hins.back().targetBlock;
            if (!tgtIr) break;
            CFGBlock* B = cfgNode(tgtIr, irToCfg);
            if (!B) break;
            // Reached the IV-increment / test region, or left the loop -> stop.
            if (B == header || B == advance || B == latch) break;
            if (!B->reachable || !B->irBlock || !L->contains(B)) break;
            // B untouched so its ORIGINAL edge lists are valid: a single-pred,
            // single-succ, no-phi, JMP-terminated pass-through is safe to absorb.
            // NOTE: predecessors is DEDUPED -- a header reaching B by two edges
            // (`jne B ; ... ; jmp B`) still reports 1. That case is rejected by
            // the cleanHeader guard above, NOT here.
            if (B->predecessors.size() != 1) {
                if (trace) {
                    CFG_DEBUG_PRINT("UnrollChain",
                        "%s: DECLINE fold of %s -- %zu distinct predecessors\n",
                        fn ? fn->name.c_str() : "?", blockId(B).c_str(),
                        B->predecessors.size());
                }
                break;
            }
            if (B->successors.size() != 1) break;
            auto& bins = B->irBlock->instructions;
            if (bins.empty() || bins.back().op != Op::X86_JMP) break;
            bool hasPhi = false;
            for (auto& in : bins) if (in.op == OpRegistry::PHI) { hasPhi = true; break; }
            if (hasPhi) break;
            // If B's SUCCESSOR carries a phi, folding B into the header changes that
            // phi's predecessor identity (B -> header) while its callArgs stay
            // positional to the OLD predecessor order -- the caller's edge-only
            // rebuildEdges does NOT reorder them, so the phi goes stale (a wrong-
            // value miscompile: a container-for's if-merge / carried phi). Skip.
            // (The straight-line inlined chain we target lands on `advance`,
            // which has no phi.)
            CFGBlock* succ = B->successors.empty() ? nullptr : B->successors[0];
            if (succ && succ->irBlock) {
                bool succHasPhi = false;
                for (auto& in : succ->irBlock->instructions)
                    if (in.op == OpRegistry::PHI) { succHasPhi = true; break; }
                if (succHasPhi) break;
            }
            // Absorb B into the header (shared merge atom); B's own JMP becomes the
            // header's new terminator to the next chain block.
            foldBlockBodyInto(header->irBlock, B->irBlock);
            B->reachable = false;
            ++mergedHere;
            anyMerged = true;
        }
        if (trace && mergedHere > 0)
            std::fprintf(stderr, "[UNROLL-CHAINMERGE] %s loop@%s collapsed %d body block(s)\n",
                         cfg.function ? cfg.function->name.c_str() : "?",
                         blockId(header).c_str(), mergedHere);
    }
    return anyMerged;
}

// Take a latch's loop work (controlSuffixBegin) out of the latch, leaving it holding control
// alone -- the shape every unroll path assumes. Two ways, both exact because every path into
// the latch still runs the work first and the latch keeps its identity (so the header's and the
// exit's phis are untouched):
//   HOIST into the latch's straight-line predecessor (its only successor is the latch, the
//   latch's only predecessor is it). Preferred: a header -> latch loop becomes the single-block
//   body the flat path accepts.
//   SPLIT otherwise: the work moves into a new block that every latch predecessor enters
//   instead. The region-clone paths then treat it as an ordinary body block. The case is a
//   bounds-checked loop, whose latch's predecessor is the check (two successors) once a CFG
//   simplifier has merged the access into the latch.
// A latch's trivial phis are collapsed first: a fully unrolled child loop leaves its exit
// value in the parent's latch as a one-input phi. A latch with a phi that is NOT trivial is
// where a body branch rejoins (filter_compact's `if (v > thr) { dst[k] = v; ++k; }` merges
// `k` in the latch): under `unroll-rejoin` the phis move into the split block with the work,
// so the join becomes an ordinary body block the region clone copies, as LLVM's unroller
// clones the latch with the rest of the body. Otherwise it is left alone and declined.
// The index of `blk`'s first jump, past its phis; its size when it has none.
static size_t firstJumpIndex(const BasicBlock& blk) {
    const auto& ins = blk.instructions;
    size_t i = cfgAfterPhis(blk);
    while (i < ins.size() && !isJumpOp(ins[i].op)) ++i;
    return i;
}

// Whether `blk` holds code after its first jump: code on one out-edge (cfgEdgeInsertPoint's
// placement, which the SLP vectorizer uses for an exit phi's lane extracts), run only when
// that edge is taken. No unroll path can keep it: they rebuild or retarget the latch, so
// dedicateLatchExitEdges moves it onto its own block first.
static bool hasEdgeCode(const BasicBlock& blk) {
    const auto& ins = blk.instructions;
    for (size_t i = firstJumpIndex(blk); i < ins.size(); ++i)
        if (!isJumpOp(ins[i].op) && ins[i].op != OpRegistry::NOP) return true;
    return false;
}

static bool hoistLatchWork(CFG& cfg) {
    static const bool moveJoinPhis = kUnrollRejoin.asBool();
    bool any = false, split = false;
    std::vector<PhiFixup> fixups;   // the moved phis, re-ordered against the new preds
    {
        const ConstDefIndex preDefs(cfg);
        std::vector<CFGBlock*> latches;
        for (auto& Lp : cfg.loops) {
            AffineIV iv;
            if (!Lp->children.empty() || !analyzeAffineIV(cfg, Lp.get(), iv, preDefs)) continue;
            if (iv.latch != iv.header && cfgAfterPhis(*iv.latch->irBlock) != 0)
                latches.push_back(iv.latch);
        }
        if (!latches.empty()) {
            MentionIndex mentions(cfg);
            if (!collapseTrivialPhis(cfg, latches, mentions).empty()) any = true;
        }
    }
    // After the collapse: it removed defs and renamed uses the indexes would describe. Each
    // move below notes the blocks it wrote.
    const ConstDefIndex constDefs(cfg);
    MentionIndex mentions(cfg);
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->children.empty()) continue;
        AffineIV iv;
        const bool affine = [&]{ CFG_PASS_TIME("Unroll::HoistLatchWork.AffineIV");
                                 return analyzeAffineIV(cfg, L, iv, constDefs); }();
        if (!affine) continue;
        CFGBlock* latch = iv.latch;
        if (latch == iv.header || latch->predecessors.empty()) continue;
        BasicBlock* lb = latch->irBlock;
        // Edge code dedicateLatchExitEdges could not move: the control suffix's scan stops at
        // it and would count the branches before it as work, moving them out of the latch.
        // Left for the recognizer to decline.
        if (hasEdgeCode(*lb)) continue;
        const bool joinPhis = cfgAfterPhis(*lb) != 0;
        if (joinPhis && (!moveJoinPhis || conditionalBlocksAreSelectArms(cfg, L, latch))) continue;
        const size_t begin = [&]{ CFG_PASS_TIME("Unroll::HoistLatchWork.Suffix");
                                  return controlSuffixBegin(cfg, iv, latch, mentions); }();
        if (begin == 0) continue;
        const auto first = lb->instructions.begin();
        const auto last = first + static_cast<std::ptrdiff_t>(begin);
        CFGBlock* P = latch->predecessors.size() == 1 ? latch->predecessors[0] : nullptr;
        if (!joinPhis && P && P->irBlock && L->contains(P) && P->successors.size() == 1 &&
            !P->irBlock->instructions.empty() && P->irBlock->instructions.back().op == Op::X86_JMP) {
            auto& pins = P->irBlock->instructions;
            pins.insert(pins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(pins)), first, last);
            lb->instructions.erase(first, last);
            mentions.noteBlock(P);
            any = true;
            continue;
        }
        NewCfgBlock work = cfgMakeBlock(cfg, joinPhis ? "latch.join" : "latch.work");
        // The phis stay first, so each keeps its index; only the block changes. Recorded
        // before any branch is retargeted: their args are positional against the latch's preds.
        if (joinPhis) {
            const size_t before = fixups.size();
            recordPhiFixups({ latch }, "hoistLatchWork join", fixups);
            for (size_t f = before; f < fixups.size(); ++f) fixups[f].block = work.ir;
        }
        work.ir->instructions.assign(first, last);
        work.ir->instructions.push_back(Instr::jmp(lb));
        lb->instructions.erase(first, last);
        mentions.noteBlock(work.cfgb);
        for (CFGBlock* Q : latch->predecessors)
            if (Q->irBlock) cfgRetargetEdges(*Q->irBlock, lb, work.ir);
        any = split = true;
    }
    if (split) {
        cfg.rebuildEdges();
        applyPhiFixups(fixups);
    }
    return any;
}

// The flat unroll clones the header's work up to the IV step and rewrites the step in place
// to `+ U*step`, so the step has to come after the work (the recognizer declines otherwise).
// CSE puts it first when the work reads the same value: countdown_iv's `a[k - 1]` and `--k`
// are one `k - 1`. Here the readers get their own copy of the step at its place and the step
// moves to the end of the work -- LLVM's unroller clones the increment with the body. Work
// after the step that does NOT read it is the other source: LSR's advance of a pointer IV,
// placed after the counter's step (IVOPTS ahead of the unroller). The step then simply moves
// past it.
static bool sinkHeaderIvStep(CFG& cfg, VRegMinter& minter) {
    bool any = false;
    const ConstDefIndex constDefs(cfg);
    MentionIndex mentions(cfg);   // each sink rewrites only its header, noted after
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->children.empty()) continue;
        AffineIV iv;
        if (!analyzeAffineIV(cfg, L, iv, constDefs)) continue;
        if (iv.advance != iv.header || iv.advanceIdx < 0) continue;
        InstrVec& ins = iv.header->irBlock->instructions;
        const size_t step = static_cast<size_t>(iv.advanceIdx);
        const size_t ctl = controlSuffixBegin(cfg, iv, iv.header, mentions);
        if (ctl <= step) continue;
        // The step writes flags, and the control suffix may branch on a flag the work set.
        if (!flagsDeadAfter(*iv.header, ctl - 1, *cfg.function)) {
            CFG_DEBUG_PRINT("Unroll", "%s: IV step %s not sunk in %s -- flags live at the work's end\n",
                            cfg.function->name.c_str(), renderInstr(ins[step]).c_str(),
                            blockId(iv.header).c_str());
            continue;
        }
        // A value copy of the step IS the stepped IV (the back edge's `mov v23, v22`): it
        // moves with the step. Only a real reader takes the early copy, and with none the
        // loop is left as it is.
        const Instruction S = ins[step];
        std::unordered_set<VReg> stepped{ S.rd };
        std::vector<size_t> copies;
        bool realReader = false;
        for (size_t w = step + 1; w < ctl; ++w) {
            const VReg src = InstrAccess::valueCopySource(*cfg.function, ins[w]);
            if (src != NO_REG && stepped.count(src)) {
                copies.push_back(w);
                stepped.insert(ins[w].rd);
                continue;
            }
            VRegList u;
            InstrAccess::getUses(ins[w], u);
            for (VReg x : u) if (stepped.count(x)) realReader = true;
        }
        // Nothing to sink past: the work after the step is only its copies.
        if (copies.size() == ctl - step - 1) continue;
        InstrVec moved{ S };
        for (size_t c : copies) moved.push_back(ins[c]);
        VReg earlyRd = NO_REG;
        if (realReader) {
            Instruction early = S;
            early.rd = earlyRd = minter.mintLike(S.rd);
            for (size_t w = step + 1; w < ctl; ++w)
                InstrAccess::forEachUseSlot(ins[w], [&](VReg& u) { if (stepped.count(u)) u = early.rd; });
            ins[step] = early;
        }
        for (size_t k = copies.size(); k-- > 0; )
            ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(copies[k]));
        size_t at = ctl - copies.size();
        if (!realReader) {
            ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(step));
            --at;
        }
        ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(at), moved.begin(), moved.end());
        mentions.noteBlock(iv.header);
        CFG_DEBUG_PRINT("Unroll", "%s: IV step %s sunk past the work in %s (with %zu copies); %s v%u\n",
                        cfg.function->name.c_str(), renderInstr(S).c_str(), blockId(iv.header).c_str(),
                        copies.size(), realReader ? "its readers there read" : "no reader there,",
                        realReader ? earlyRd.num() : S.rd.num());
        any = true;
    }
    return any;
}

// What the recognizer needs of a loop's tail before it looks: latch work hoisted into the
// body (hoistLatchWork), then the header's IV step after the work (sinkHeaderIvStep). Leaves
// LoopAnalysis current.
static bool prepareLoopTails(CFG& cfg, AnalysisManager& am, VRegMinter& minter) {
    const bool hoisted = [&]{ CFG_PASS_TIME("Unroll::HoistLatchWork");
                              return hoistLatchWork(cfg); }();
    if (hoisted) {
        am.invalidate();
        am.getResult<LoopAnalysis>(cfg);
    }
    const bool sunk = sinkHeaderIvStep(cfg, minter);
    if (sunk) am.invalidate(ChangeKind::Instrs);
    return hoisted || sunk;
}

// Move a trivially invariant def that is read OUTSIDE its loop into the preheader:
// register-only, no side effects, no operand the loop defines, no physreg read. The
// partial unroll declines any loop value read directly after the loop (its main
// loop can be skipped), and the case that makes this common is a CSE'd frame-slot
// `lea` shared by sibling loops and defined in the first one's header. The
// preheader dominates the header, so every read the def dominated it still does.
// `visit(L, iv, mentions)` for each innermost loop with an affine IV; true if any visit did.
// `mentions` is shared across the visits, and a visit that adds an instruction notes it. The
// IV questions are answered from it too, since a visit may rewrite a phi a later loop's IV reads.
template <typename Visit>
static bool forEachInnermostAffineLoop(CFG& cfg, Visit&& visit) {
    bool any = false;
    MentionIndex mentions(cfg);
    const ConstDefIndex constDefs(mentions);
    for (auto& Lp : cfg.loops) {
        LoopInfo* L = Lp.get();
        if (!L->children.empty()) continue;
        AffineIV iv;
        if (!analyzeAffineIV(cfg, L, iv, constDefs)) continue;
        any = visit(L, iv, mentions) || any;
    }
    return any;
}

// LLVM's LoopSimplify, the dedicated-exit half, for the edge code a latch can hold
// (hasEdgeCode): each run of instructions after the latch's first jump moves onto a new block
// `latch.exit` on the edge it belongs to (the next jump's), which then jumps on to the old
// target. The latch is left holding control alone, and the new block is a dedicated exit, so
// closeLoopLiveOuts gives the loop values the moved code reads their exit phis. A run whose
// edge's target the latch reaches by a second jump stays (the new block could not take one
// edge alone); hoistLatchWork leaves such a latch and the recognizer declines it.
static bool dedicateLatchExitEdges(CFG& cfg) {
    std::vector<CFGBlock*> latches;
    forEachInnermostAffineLoop(cfg, [&](LoopInfo*, const AffineIV& iv, MentionIndex&) {
        if (iv.latch && iv.latch->irBlock && hasEdgeCode(*iv.latch->irBlock)) latches.push_back(iv.latch);
        return false;
    });
    if (latches.empty()) return false;
    std::vector<PhiFixup> fixups;
    std::unordered_map<const BasicBlock*, std::pair<size_t, size_t>> fixupsOf;   // target -> range
    bool any = false;
    for (CFGBlock* latch : latches) {
        InstrVec& ins = latch->irBlock->instructions;
        const size_t first = firstJumpIndex(*latch->irBlock);
        auto jumpsTo = [&](const BasicBlock* t) {
            size_t n = 0;
            for (size_t i = first; i < ins.size(); ++i) n += isJumpOp(ins[i].op) && ins[i].targetBlock == t;
            return n;
        };
        InstrVec kept(ins.begin(), ins.begin() + static_cast<std::ptrdiff_t>(first));
        InstrVec run;
        for (size_t i = first; i < ins.size(); ++i) {
            const Instruction& in = ins[i];
            if (!isJumpOp(in.op)) {
                if (in.op != OpRegistry::NOP) run.push_back(in);
                continue;
            }
            BasicBlock* T = in.targetBlock;
            if (run.empty() || jumpsTo(T) != 1) {
                kept.insert(kept.end(), run.begin(), run.end());
                run.clear();
                kept.push_back(in);
                continue;
            }
            CFGBlock* Tc = nullptr;
            for (CFGBlock* s : latch->successors)
                if (s->irBlock == T) Tc = s;
            if (!Tc)
                throw std::logic_error("dedicateLatchExitEdges: " + blockId(latch) + " jumps to '" +
                                       T->label.c_str() + "', not one of its successors");
            if (!fixupsOf.count(T)) {
                const size_t from = fixups.size();
                recordPhiFixups({ Tc }, "dedicateLatchExitEdges", fixups);
                fixupsOf[T] = { from, fixups.size() };
            }
            NewCfgBlock E = cfgMakeBlock(cfg, "latch.exit");
            E.ir->instructions = std::move(run);
            run.clear();
            E.ir->instructions.push_back(Instr::jmp(T));
            const auto [from, to] = fixupsOf[T];
            for (size_t f = from; f < to; ++f)
                for (auto& [pred, v] : fixups[f].edges)
                    if (pred == latch->irBlock) pred = E.ir;
            Instruction j = in;
            j.targetBlock = E.ir;
            kept.push_back(j);
            any = true;
        }
        kept.insert(kept.end(), run.begin(), run.end());
        ins = std::move(kept);
    }
    if (any) {
        cfg.rebuildEdges();
        applyPhiFixups(fixups);
    }
    return any;
}

// The values L defines that an instruction past L reads, each once, in the order found.
// `exempt`'s phis (an exit's, reading along the latch edge) are not reads past it.
static std::vector<VReg> loopValuesReadPast(const MentionIndex& mentions, const LoopInfo* L,
                                            const std::unordered_set<VReg>& loopDefs,
                                            const CFGBlock* exempt) {
    std::vector<VReg> live;
    std::unordered_set<VReg> seen;
    for (CFGBlock* b : mentions.blocksNaming(VRegList(loopDefs.begin(), loopDefs.end()))) {
        // A block nothing reaches reads nothing: counted, a value defined on one path of the
        // body got an exit phi its definition does not dominate, for a reader that never runs.
        if (!b->irBlock || !b->reachable || L->contains(b)) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (b == exempt && in.op == OpRegistry::PHI) continue;
            VRegList us;
            InstrAccess::getAllUses(in, us);
            for (VReg u : us)
                if (loopDefs.count(u) && seen.insert(u).second) live.push_back(u);
        }
    }
    return live;
}

static bool hoistInvariantLiveOuts(CFG& cfg) {
    return forEachInnermostAffineLoop(cfg, [&](LoopInfo* L, const AffineIV& iv, MentionIndex& mentions) {
        if (!iv.preheader || !iv.preheader->irBlock) return false;
        bool any = false;
        std::unordered_set<VReg> loopDefs = loopVRegDefs(L);
        const std::vector<VReg> past = loopValuesReadPast(mentions, L, loopDefs, nullptr);
        const std::unordered_set<VReg> readOutside(past.begin(), past.end());
        if (readOutside.empty()) return false;
        auto& pins = iv.preheader->irBlock->instructions;
        for (CFGBlock* B : L->blocks) {
            auto& ins = B->irBlock->instructions;
            for (size_t i = 0; i < ins.size();) {
                const Instruction& in = ins[i];
                const VReg d = InstrAccess::getDef(in);
                bool hoist = in.op != OpRegistry::PHI && readOutside.count(d) &&
                             !accessesMemory(in.op) && !InstrAccess::hasSideEffects(in.op);
                if (hoist) {
                    VRegList us;
                    InstrAccess::getAllUses(in, us);
                    for (VReg u : us)
                        if (u != NO_REG && (loopDefs.count(u) || !x64::isVirtualReg(u))) hoist = false;
                }
                if (!hoist) { ++i; continue; }
                const Instruction moved = in;
                ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(i));
                pins.insert(pins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(pins)), moved);
                mentions.note(iv.preheader, moved);
                loopDefs.erase(d);
                any = true;
            }
        }
        return any;
    });
}

// Give each value a loop computes and reads PAST the loop the exit phi LLVM's unroller
// requires of every loop (LCSSA): `x' = phi(latch: x)` at the exit, the reads past it
// renamed to `x'`. The partial unroll declines a direct read ("a loop value is read directly
// outside the loop": the copies rename the value, and a short trip skips them); through the
// exit phi the value is a carried value's loop-closed merge (classifyUnrollExitPhis) or a
// body live-out (canonicalizeLiveOutExitPhis), both threaded. The shape is a running sum
// carried by an enclosing loop, `for (..) { for 0..n : i { sum += a[i].x; } }`, whose inner
// exit has one predecessor and so no phi. Only a DEDICATED exit -- the loop's one exit
// block, its sole predecessor the latch -- so the exit dominates every read past the loop.
static bool closeLoopLiveOuts(CFG& cfg, VRegMinter& minter) {
    return forEachInnermostAffineLoop(cfg, [&](LoopInfo* L, const AffineIV& iv, MentionIndex& mentions) {
        CFGBlock* exit = iv.exit;
        if (!exit || !exit->irBlock || !iv.latch) return false;
        if (exit->predecessors.size() != 1 || exit->predecessors[0] != iv.latch) return false;
        for (CFGBlock* b : L->blocks)
            for (CFGBlock* s : b->successors)
                if (!L->contains(s) && s != exit) return false;
        const std::unordered_set<VReg> loopDefs = loopVRegDefs(L);
        const std::vector<VReg> live = loopValuesReadPast(mentions, L, loopDefs, exit);
        if (live.empty()) return false;
        // The reads past the loop: every use outside it but the exit's own phis, which
        // already read along the latch edge (loopValuesReadPast's exemption).
        auto readsPast = [&](const CFGBlock* b, const Instruction& in) {
            return b->reachable && !L->contains(b) && !(b == exit && in.op == OpRegistry::PHI);
        };
        std::unordered_map<VReg, VReg> closed;
        std::vector<Instruction> phis;
        static const bool trace = kUnrollRecognize.asBool();
        const char* fnName = cfg.function ? cfg.function->name.c_str() : "?";
        const bool report = trace && cfgDebugFnMatches(fnName);
        for (VReg x : live) {
            const VReg c = minter.mintLike(x);
            closed[x] = c;
            phis.push_back(Instr::phi(c, std::vector<VReg>{x}));
            if (report)
                std::printf("[UNROLL-CLOSE] %s loop@%s v%d read past the loop -> exit phi v%d at %s\n",
                            fnName, blockId(L->header).c_str(), (int)x.num(), (int)c.num(), blockId(exit).c_str());
        }
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock) continue;
            for (Instruction& in : blk->irBlock->instructions) {
                if (!readsPast(blk.get(), in)) continue;
                if (report) {
                    VRegList us;
                    InstrAccess::getAllUses(in, us);
                    for (VReg u : us)
                        if (closed.count(u))
                            std::printf("[UNROLL-CLOSE]   v%d read at %s: %s\n", (int)u.num(),
                                        blockId(blk.get()).c_str(), renderInstr(in).c_str());
                }
                if (in.op == OpRegistry::PHI) {
                    for (VReg& a : in.callArgs)
                        if (auto it = closed.find(a); it != closed.end()) a = it->second;
                    continue;
                }
                for (const auto& [x, c] : closed) replaceVRegUse(in, x, c);
            }
        }
        auto& eins = exit->irBlock->instructions;
        size_t phiEnd = 0;
        while (phiEnd < eins.size() && eins[phiEnd].op == OpRegistry::PHI) ++phiEnd;
        eins.insert(eins.begin() + static_cast<std::ptrdiff_t>(phiEnd), phis.begin(), phis.end());
        for (const Instruction& p : phis) mentions.note(exit, p);
        return true;
    });
}

// Does this loop's trip count take a new value on every entry from its parent? Then
// it is a per-entry value with nothing to say it is large, and an unrolled copy pays
// its guard and remainder on every entry -- gcc's "doesn't roll" case, which gcc
// decides from an estimated iteration count we do not have.
//
//   BoundVaries  the bound itself (a CSR row length, a partition's `hi`): not
//                unrolled. Pinned: sparse_spmv -22.5%, qsort_int -3.7%.
//   StartVaries  only the start, against a fixed bound: a scan that continues where
//                the parent left off, its length the data's. Capped, not declined --
//                insertion_sort's ~8-element shifts gain 9.8% at U=4 (12.9% at 2),
//                line_hash's ~33-char lines lose 3.5% at 2 and nothing at 4, and no
//                static fact tells them apart. A loop with no parent is neither:
//                memchr / early_exit_scan lose 10% at U=4.
//
// "New value" = the definition chain inside the parent reaches one of the parent's
// carried values (a phi) or a call result. Merely being computed in the parent is
// not enough: `st.n`, reloaded every rep of a bench loop from an address that never
// changes, has the same value every time.
PerEntryTrip perEntryTrip(LoopInfo* loop, VReg bound, VReg init) {
    LoopInfo* parent = loop ? loop->parent : nullptr;
    if (!parent) return PerEntryTrip::Fixed;
    std::unordered_map<VReg, const Instruction*> defInParent;
    for (CFGBlock* b : parent->blocks) {
        if (loop->contains(b)) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defInParent[d] = &in;
            const VReg xd = InstrAccess::getXmmDef(in);
            if (xd != NO_REG) defInParent[xd] = &in;
        }
    }
    std::unordered_map<VReg, bool> memo;
    std::function<bool(VReg)> varies = [&](VReg v) -> bool {
        auto it = defInParent.find(v);
        if (it == defInParent.end()) return false;        // defined outside the parent
        auto m = memo.find(v);
        if (m != memo.end()) return m->second;
        memo[v] = false;                                  // cycle guard (phis end the walk)
        const Instruction& in = *it->second;
        bool r = in.op == OpRegistry::PHI || InstrAccess::entersOtherCode(in.op);
        if (!r) {
            VRegList uses;
            InstrAccess::getAllUses(in, uses);
            for (VReg u : uses)
                if (varies(u)) { r = true; break; }
        }
        memo[v] = r;
        return r;
    };
    if (bound != NO_REG && varies(bound)) return PerEntryTrip::BoundVaries;
    if (init != NO_REG && varies(init)) return PerEntryTrip::StartVaries;
    return PerEntryTrip::Fixed;
}

static PerEntryTrip perEntryTrip(const UnrollInfo& info) {
    const VReg bound = !info.boundIsConst && !info.boundResolvesToConst && info.boundReg != NO_REG
                           ? info.boundReg : NO_REG;
    const VReg init = !info.initIsConst && info.ivInit != NO_REG ? info.ivInit : NO_REG;
    return perEntryTrip(info.loop, bound, init);
}

// The state one unrollLoops call shares across its phases; the phases run in the order
// unrollLoops calls them.
struct UnrollRun {
    CFG& cfg;
    AnalysisManager& am;
    int forcedU;
    int kGpr;
    int kXmm;
    const std::unordered_set<const BasicBlock*>* onlyHeaders;
    std::unordered_set<const BasicBlock*>& madeInnermost;
    bool& didFullUnroll;
    bool& didEarlyExit;
    bool dump;
    bool fullUnroll;
    bool eeUnroll;
    bool rejoinUnroll;
    // PHORM_UNROLL_REPORT: emit a concise stderr marker per ACTUALLY-APPLIED
    // unroll so the differential harness can assert a shape really unrolled --
    // not merely that OFF==ON (which a shape that never unrolls passes trivially).
    // kUnrollReport is the phorm_flags.h Flag (--flag unroll-report).
    const char* fnName;
    std::shared_ptr<ScalarEvolution> sev;
    std::vector<UnrollInfo> targets;       // partial unroll (runtime bound)
    std::vector<UnrollInfo> fullTargets;   // full unroll (compile-time-const trip)
    std::vector<PhiFixup> fixups;
    size_t done = 0;
    // Early-exit loops unrolled by copies on the back edge, each keeping its exits
    // (countedExitInclusive): header and factor, done after this sweep has settled,
    // because each copy settles the CFG and re-runs loop analysis itself.
    std::vector<std::pair<BasicBlock*, int>> keepExits;
    // The headers of the loops this run unrolled partially (the copies' loop, which a runtime
    // bound made), never offered to the nested full-unroll rounds: a loop given a partial unroll
    // because a full one was over budget would be fully unrolled there after all, with a
    // constant bound, and the full unroll does not take a loop entered through the partial
    // unroll's guard and left through its latch into the remainder (json_derive_selftest -O2:
    // the latch kept no exit, an invalid free in __phorm_init).
    std::unordered_set<const BasicBlock*> partialLoops;

    UnrollRun(CFG& cfg_, AnalysisManager& am_, int forcedU_, int kGpr_, int kXmm_,
              const std::unordered_set<const BasicBlock*>* onlyHeaders_,
              std::unordered_set<const BasicBlock*>& madeInnermost_,
              bool& didFullUnroll_, bool& didEarlyExit_, bool dump_, bool fullUnroll_,
              bool eeUnroll_, bool rejoinUnroll_)
        : cfg(cfg_), am(am_), forcedU(forcedU_), kGpr(kGpr_), kXmm(kXmm_),
          onlyHeaders(onlyHeaders_), madeInnermost(madeInnermost_),
          didFullUnroll(didFullUnroll_), didEarlyExit(didEarlyExit_), dump(dump_),
          fullUnroll(fullUnroll_), eeUnroll(eeUnroll_), rejoinUnroll(rejoinUnroll_),
          fnName(cfg_.function ? cfg_.function->name.c_str() : "?") {}

    // Read-only recognition; routes each loop to targets (partial) or fullTargets.
    void recognizeTargets();
    // The unroll factor of every partial target, decided before any loop is edited.
    std::vector<int> decideFactors();
    // Partial unroll of targets; early-exit loops that keep every exit go to keepExits.
    void partialSweep(const std::vector<int>& factorOf, VRegMinter& minter);
    // Full unroll of the constant-trip loops in fullTargets.
    void fullSweep(VRegMinter& minter);
    // Rebuild CFG edges and apply the phi fixups, if any loop was edited.
    void rebuildEdgesAndFixups();
    // Doubling of the keepExits loops on their back edges.
    void keepExitsSweep(VRegMinter& minter);
    // Nested full-unroll fixed point.
    void nestedRounds(VRegMinter& minter);
};

// Read BEFORE the flatten: it deletes the loop, and LoopAnalysis is rebuilt after.
const BasicBlock* enclosingHeader(const UnrollInfo& info) {
    const LoopInfo* L = info.header ? info.header->loop : nullptr;
    return (L && L->parent && L->parent->header) ? L->parent->header->irBlock : nullptr;
}

// Everything that rewrites the CFG so recognition can see the loops. True when it changed
// anything, each change having invalidated the analyses itself.
bool unrollPrepare(CFG& cfg, AnalysisManager& am, bool dump) {
    bool changed = false;
    // A.1.5: collapse straight-line pass-through body-block chains (inlined-leaf
    // inline.exit.N) into their loop header BEFORE recognition, so a single-work
    // reduction split across blocks becomes a single-block body the flat unroll
    // path accepts. Rebuild loops on the merged CFG. Gated (PHORM_UNROLL_CHAIN_MERGE).
    static const bool unrollChainMerge = kUnrollChainMerge.asBool();
    if (unrollChainMerge) {
        am.getResult<LoopAnalysis>(cfg);            // ensure cfg.loops is valid
        const bool collapsed = [&]{ CFG_PASS_TIME("Unroll::ChainMerge");
                                    return collapseLoopBodyChains(cfg); }();
        if (collapsed) {
            changed = true;
            cfg.rebuildEdges();
            am.invalidate();
            am.getResult<LoopAnalysis>(cfg);        // repopulate on the merged CFG
        }
    }
    // A latch's exit-edge code onto its own block, first: the exit phis below are given at
    // that block, and every later step assumes a latch holding control alone.
    am.getResult<LoopAnalysis>(cfg);
    const bool dedicated = [&]{ CFG_PASS_TIME("Unroll::DedicateLatchExits");
                                return dedicateLatchExitEdges(cfg); }();
    if (dedicated) {
        changed = true;
        am.invalidate();
        am.getResult<LoopAnalysis>(cfg);
    }
    // Before recognition, which declines a latch still carrying work; and before
    // the partial unroll, which declines a loop value read after the loop.
    const bool hoistedLiveOuts = [&]{ CFG_PASS_TIME("Unroll::HoistLiveOuts");
                                      return hoistInvariantLiveOuts(cfg); }();
    if (hoistedLiveOuts) {
        changed = true;
        am.invalidate();
        am.getResult<LoopAnalysis>(cfg);
    }
    // What the hoist could not move -- a value that changes each iteration -- gets its
    // exit phi instead, for the same decline.
    static const bool closeLiveOuts = kUnrollCloseLiveOuts.asBool();
    if (closeLiveOuts) {
        VRegMinter clMinter(cfg);
        const bool closed = [&]{ CFG_PASS_TIME("Unroll::CloseLiveOuts");
                                 return closeLoopLiveOuts(cfg, clMinter); }();
        if (closed) {
            changed = true;
            am.invalidate();
            am.getResult<LoopAnalysis>(cfg);
        }
    }
    {
        VRegMinter tailMinter(cfg);
        if (prepareLoopTails(cfg, am, tailMinter)) {
            changed = true;
            am.getResult<LoopAnalysis>(cfg);
        }
    }
    static const bool offsetLatch = kUnrollOffsetLatch.asBool();
    if (offsetLatch) {
        am.getResult<LoopAnalysis>(cfg);
        VRegMinter olMinter(cfg);
        size_t canon = 0;
        { CFG_PASS_TIME("Unroll::OffsetLatch");
          for (auto& Lp : cfg.loops)
              if (Lp->children.empty()) canon += canonicalizeOffsetLatchCompare(cfg, Lp.get(), olMinter); }
        if (canon) {
            changed = true;
            am.invalidate();
            am.getResult<LoopAnalysis>(cfg);
        }
    }
    // Canonicalize a body-defined live-out (`for (...) { last = f(i); }` and
    // every store-only LICM promotion) into an ordinary carried value, so the
    // recognizer stops rejecting the loop on an exit phi it has no category for.
    // Before recognition, same as the chain merge above.
    static const bool liveOutPhi = kUnrollLiveOutPhi.asBool();
    if (liveOutPhi) {
        am.getResult<LoopAnalysis>(cfg);
        VRegMinter lominter(cfg);
        size_t added = 0;
        { CFG_PASS_TIME("Unroll::CanonLiveOut");
          const ConstDefIndex constDefs(cfg);
          for (auto& Lp : cfg.loops)
              added += canonicalizeLiveOutExitPhis(cfg, Lp.get(), lominter, constDefs); }
        if (added) {
            if (dump && cfgDebugFnMatches(cfg.function ? cfg.function->name.c_str() : "?"))
                std::printf("[UNROLL-LIVEOUT] %s canonicalized %zu live-out exit phi(s)\n",
                            cfg.function ? cfg.function->name.c_str() : "?", added);
            changed = true;
            am.invalidate();
            am.getResult<LoopAnalysis>(cfg);
        }
    }
    return changed;
}

void UnrollRun::recognizeTargets() {
    // SCEV: the single reusable trip-count engine. Built only for the
    // full-unroll gate (SCEV has a nonzero cost and the partial path never needs
    // an exact count -- its loops have runtime bounds getTripCount can't resolve).
    if (fullUnroll) sev = am.getResult<ScalarEvolutionAnalysis>(cfg);

    // Recognition pass (read-only) -- also the diagnostic dump.
    const ConstDefIndex constDefs(cfg);
    const MentionIndex recognizeMentions(cfg);
    for (auto& Lp : cfg.loops) {
        if (onlyHeaders && !onlyHeaders->count(Lp->header->irBlock)) continue;
        if (Lp->header->irBlock->unrollRemainder) {
            if (dump && cfgDebugFnMatches(fnName))
                std::fprintf(stderr, "[UNROLL-DECLINE] %s loop@%s : a remainder, under U iterations\n",
                             fnName, blockId(Lp->header).c_str());
            continue;
        }
        UnrollInfo info;
        const bool recognized = [&]{ CFG_PASS_TIME("Unroll::Recognize");
                                     return recognizeUnrollableLoop(cfg, Lp.get(), info, constDefs,
                                                                    recognizeMentions); }();
        if (!recognized) continue;
        if (sev) {
            ScevTripCount tc = sev->getTripCount(Lp.get());
            if (tc.kind == ScevTripCount::Exact) info.scevTrip = tc.trip;
            else if (info.earlyExitBody && eeUnroll) {
                ScevTripCount mt = sev->getMaxTripCount(Lp.get());
                if (mt.kind == ScevTripCount::UpperBound) {
                    info.scevTrip = mt.trip;
                    info.tripIsUpperBound = true;
                }
            }
        }
        if (dump) {
            std::fprintf(stderr,
                "[UNROLL-REC] %s loop@%s iv=v%d init=v%d(%s%lld) step=%lld "
                "bound=%s%lld latch=%s exit=%s scevTrip=%lld%s\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                blockId(info.header).c_str(),
                static_cast<int>(info.ivPhiResult.num()), static_cast<int>(info.ivInit.num()),
                info.initIsConst ? "const=" : "v",
                info.initIsConst ? (long long)info.initConst : (long long)static_cast<int>(info.ivInit.num()),
                (long long)info.step,
                info.boundIsConst ? "const=" : "v",
                info.boundIsConst ? (long long)info.boundConst : (long long)static_cast<int>(info.boundReg.num()),
                blockId(info.latch).c_str(),
                blockId(info.exit).c_str(),
                (long long)info.scevTrip, info.tripIsUpperBound ? " (upper bound)" : "");
        }
        const char* rfn = cfg.function ? cfg.function->name.c_str() : "?";
        const std::string rlblS = blockId(info.header);   // bind: returns by value
        const char* rlbl = rlblS.c_str();
        if (fullUnroll && info.initIsConst && info.boundResolvesToConst) {
            // A const-trip loop that FULL unroll will refuse must still be
            // offered to the PARTIAL unroller: the two lists are exclusive, so
            // otherwise a loop too big to flatten gets no unrolling at all, even
            // though partial unroll costs `U * body` and does not care about the
            // trip count (e.g. trip 16, body 23: 368 > the 256 budget, while the
            // cost model picks U=4; measured 105.5 -> 68.6 us).
            //
            // The gate is ASKED, not restated -- see fullUnrollGateAccepts.
            if (fullUnrollGateAccepts(cfg, info, recognizeMentions)) {
                fullTargets.push_back(info);        // compile-time-const trip
                if (dump) std::fprintf(stderr, "[UNROLL-ROUTE] %s loop@%s -> full (%s)\n", rfn, rlbl,
                                       info.tripIsUpperBound ? "upper-bound trip, early exit" : "compile-time-const trip");
            } else {
                targets.push_back(info);            // too big to flatten -> partial
                if (dump) std::fprintf(stderr, "[UNROLL-ROUTE] %s loop@%s -> partial (const trip, full-unroll gate declined)\n", rfn, rlbl);
            }
        } else if (!info.boundIsConst || !info.initIsConst) {
            // A runtime TRIP -> partial: a runtime bound, or a constant bound with a
            // runtime start (a count-down `while (k > 0)`, whose constant is the bound).
            static const bool unrollVaryingTrip = kUnrollVaryingTrip.asBool();
            if (!unrollVaryingTrip && forcedU == 0 &&
                perEntryTrip(info) == PerEntryTrip::BoundVaries) {
                if (dump) std::fprintf(stderr, "[UNROLL-ROUTE] %s loop@%s -> SKIP (bound recomputed by the parent loop on every entry)\n",
                                       rfn, rlbl);
            } else {
                targets.push_back(info);
                if (dump) std::fprintf(stderr, "[UNROLL-ROUTE] %s loop@%s -> partial (runtime %s)\n",
                                       rfn, rlbl, info.boundIsConst ? "init" : "bound");
            }
        } else if (dump) {
            // Const trip but not routed: full-unroll gated off.
            std::fprintf(stderr, "[UNROLL-ROUTE] %s loop@%s -> SKIP (const trip, %s; boundResolvesToConst=%d)\n",
                         rfn, rlbl,
                         fullUnroll ? "but the bound does not resolve to a constant"
                                    : "full-unroll gated OFF (PHORM_FULL_UNROLL)",
                         (int)info.boundResolvesToConst);
        }
    }
}

// The largest U a VECTOR loop takes, LLVM's rule for
// a vector loop's interleave count: at most 4 with AVX (X86TTIImpl::getMaxInterleaveFactor; every
// target Phorm builds for, v3 and v4, has it), and when SCEV gives the trip exactly or a constant
// maximum, at most trip/2, so the main loop runs at least twice (selectInterleaveCount's
// TC / (2*VF), the trip here counted in vector iterations). Any U for another loop.
static int vectorLoopUnrollCap(const UnrollInfo& info, ScalarEvolution& sev) {
    static const bool capOn = kUnrollVectorCap.asBool();
    if (!capOn || !isVectorLoop(info.loop)) return INT_MAX;
    constexpr int kMaxInterleaveAvx = 4;
    ScevTripCount tc = sev.getTripCount(info.loop);
    if (tc.kind != ScevTripCount::Exact) tc = sev.getMaxTripCount(info.loop);
    if (tc.kind != ScevTripCount::Exact && tc.kind != ScevTripCount::UpperBound) return kMaxInterleaveAvx;
    const uint64_t half = static_cast<uint64_t>(std::max<int64_t>(1, tc.trip / 2));
    return static_cast<int>(std::min<uint64_t>(kMaxInterleaveAvx, std::bit_floor(half)));
}

std::vector<int> UnrollRun::decideFactors() {
    // EVERY FACTOR IS DECIDED BEFORE ANY LOOP IS UNROLLED. The cost model reads
    // liveness, and a partial unroll mints the remainder path's blocks while edges are
    // rebuilt (and phi fixups applied) only after the whole sweep -- so a factor decided
    // after an earlier loop's unroll would read liveness of a half-edited CFG: blocks with
    // no edges, no dominator, and no region, which regional liveness reports as holding
    // nothing live. Deciding first keeps every query on a consistent CFG; one loop's
    // unroll adds values only inside that loop, so no factor depends on another's.
    // forcedU>0: explicit override (PHORM_UNROLL=N / testing). forcedU==0: AUTO -- the
    // cost model picks U per loop (1 = decline).
    std::vector<int> factorOf(targets.size(), forcedU);
    if (forcedU <= 0) {
        CFG_PASS_TIME("Unroll::CostModel");
        static const bool unrollVaryingTrip = kUnrollVaryingTrip.asBool();
        static const int varyingStartCap = kUnrollVaryingStartCap.asInt();
        VRegSet lacGpr, lacXmm, lacMask;
        if (!targets.empty()) computeLiveAcrossCall(cfg, am, lacGpr, lacXmm, lacMask);
        for (size_t i = 0; i < targets.size(); ++i) {
            factorOf[i] = computeUnrollFactor(cfg, targets[i], am, kGpr, kXmm, lacGpr);
            if (!unrollVaryingTrip && factorOf[i] > varyingStartCap &&
                perEntryTrip(targets[i]) == PerEntryTrip::StartVaries) {
                if (dump)
                    std::fprintf(stderr, "[UNROLL-CAP] %s partial@%s : U=%d -> %d (start recomputed by the parent loop on every entry)\n",
                                 fnName, blockId(targets[i].header).c_str(), factorOf[i], varyingStartCap);
                factorOf[i] = varyingStartCap;
            }
            const int cap = vectorLoopUnrollCap(targets[i], *am.getResult<ScalarEvolutionAnalysis>(cfg));
            if (factorOf[i] > cap) {
                if (dump)
                    std::fprintf(stderr, "[UNROLL-CAP] %s partial@%s : U=%d -> %d (vector loop: LLVM's "
                                 "interleave cap)\n", fnName, blockId(targets[i].header).c_str(), factorOf[i], cap);
                factorOf[i] = cap;
            }
        }
    }
    return factorOf;
}

void UnrollRun::partialSweep(const std::vector<int>& factorOf, VRegMinter& minter) {
    static const bool keepExitsOn = kUnrollEeKeepExits.asBool();
    // Who names each value, for the pre-flights' reads-past-the-loop question: built once and
    // kept a superset across the sweep's edits (noteUnrollEdit), where the question walked the
    // whole function per loop.
    MentionIndex mentions(cfg);
    CfgOfMap cfgOf = buildCfgOf(cfg);
    for (size_t ti = 0; ti < targets.size(); ++ti) {
        const UnrollInfo& info = targets[ti];
        const int U = factorOf[ti];
        if (U < 2) {
            if (dump)
                std::fprintf(stderr, "[UNROLL-DECLINE] %s partial@%s : cost model chose U=%d (<2)\n",
                             fnName, blockId(info.header).c_str(), U);
            continue;
        }
        if (info.earlyExitBody && eeUnroll && keepExitsOn && countedExitInclusive(info)) {
            if (dump)
                std::fprintf(stderr, "[UNROLL-ROUTE] %s partial@%s : U=%d keeping every copy's exits "
                             "(the counted exit is inclusive)\n",
                             fnName, blockId(info.header).c_str(), U);
            keepExits.push_back({ info.header->irBlock, U });
            continue;
        }
        // An early-exit body, or one that branches and rejoins, needs the CFG-duplication
        // path: `unrollOne` is an instruction splice into the header's own vector and can
        // give a copy neither its own exit edge nor its own join.
        if (info.earlyExitBody || info.rejoinBody) {
            const bool enabled = info.earlyExitBody ? eeUnroll
                                                    : rejoinUnroll && !info.rejoinOnlySelects;
            if (!info.earlyExitBody && info.rejoinOnlySelects && dump)
                std::fprintf(stderr, "[UNROLL-DECLINE] %s partial@%s : rejoins are all "
                             "if-convertible arms (left to if-conversion)\n",
                             fnName, blockId(info.header).c_str());
            bool cloned = false;
            BasicBlock* mainHeader = nullptr;
            if (enabled) {
                const UnrollEditMark mark = markUnrollEdit(cfg, info, fixups);
                cloned = unrollOneRegionClone(cfg, info, U, false, minter, fixups, mentions, &mainHeader);
                noteUnrollEdit(cfg, mark, fixups, mentions, cfgOf);
            }
            if (cloned) {
                ++done;
                info.header->irBlock->unrollRemainder = true;   // the original stays as the rolled loop
                partialLoops.insert(mainHeader);
                // Same staleness as the partial path below, and more of it: this
                // one DUPLICATES CFG blocks, so it grows the instruction stream and
                // changes the block set. Liveness is dropped here for the next
                // loop's profitability query; `didEarlyExit` already drives a
                // broader rebuild after the sweep for the structural part.
                am.invalidate<SsaLivenessAnalysis>();
                didEarlyExit = true;
                if (kUnrollReport)
                    std::fprintf(stderr, "[unroll] fn=%s kind=%s factor=%d\n", fnName,
                                 info.earlyExitBody ? "early-exit" : "rejoin", U);
            }
            continue;
        }
        const bool unrolled = [&]{ CFG_PASS_TIME("Unroll::Apply");
                                   const UnrollEditMark mark = markUnrollEdit(cfg, info, fixups);
                                   const bool u = unrollOne(cfg, info, U, minter, fixups, mentions);
                                   noteUnrollEdit(cfg, mark, fixups, mentions, cfgOf);
                                   return u; }();
        if (unrolled) {
            ++done;
            partialLoops.insert(info.header->irBlock);   // the same header, now stepping by U
            // DROP LIVENESS. unrollOne splices copies into the header's OWN
            // instruction vector, so the blocks it touched are now longer than when
            // any cached liveness was built. The next loop in this same sweep runs
            // the profitability model, which calls computeLiveAcrossCall, and that
            // reads the REGIONAL structure -- rows sized per block at build time and
            // indexed by instruction position with no bounds check. A grown block
            // would read into the NEXT block's rows, and off the arena entirely for
            // the last block in a region -- invisible to functional tests, because
            // a stale liveness set is still a plausible one and only affects a
            // spill heuristic (ASan sees it).
            //
            // TARGETED rather than am.invalidate(): this loop walks infos derived
            // from LoopAnalysis, and a blanket clear would drop the structures being
            // iterated. A partial unroll DOES mint blocks (the remainder path), whose
            // edges and regions do not exist until the sweep's rebuild -- which is why
            // every factor is decided before this loop runs; nothing in it reads
            // liveness again. Since SsaLivenessResult OWNS the lazily-built regional
            // cache, dropping it drops both.
            am.invalidate<SsaLivenessAnalysis>();
            if (kUnrollReport)
                std::fprintf(stderr, "[unroll] fn=%s kind=partial factor=%d\n", fnName, U);
        }
    }
}

void UnrollRun::fullSweep(VRegMinter& minter) {
    // Full unroll of constant-trip loops. Gated OFF by default
    // (PHORM_FULL_UNROLL, resolved at the top); the cost gate deciding when full
    // unroll pays its code size is applyFullUnrollWithGate's.
    if (fullUnroll) {
        // Cost model: FOLD-DISCOUNT estimate. The emitted size is
        // trip * estimateFoldedCopySize(info) -- the surviving-instruction longest
        // path after the IV folds to a per-copy constant (loop test, IV math,
        // constant indices, IV-dependent branches vanish; an if/else over the IV
        // keeps one arm). Decline above a budget so a hot kernel fits (SHA-1 folds
        // to ~2.8k and wins ~31%) while a genuinely huge unroll does not. The budget
        // is scaled UP by loop-nest depth (a deeper loop is hotter, so
        // a small hot inner nest clears the bar a shallow cold loop of equal size
        // would not). Three further guards, each an independent cap: a hard TRIP
        // ceiling (block-count explosion -- a tiny-body high-trip loop can pass the
        // size budget yet emit thousands of blocks), and a surviving-BRANCH x trip
        // ceiling (predictor pollution). All tunable Flags:
        // PHORM_FULL_UNROLL_CAP (default 256, clang-aligned; raise
        // for aggressive full-unroll like SHA-1's ~2.8k), _MAXTRIP (1024),
        // _DEPTH_BONUS (100%/level), _MAX_BRANCHES (4096).
        MentionIndex mentions(cfg);
        CfgOfMap cfgOf = buildCfgOf(cfg);   // kept current by each unroll
        for (const UnrollInfo& info : fullTargets) {
            // scevTrip populated at recognition (getTripCount). The whole cost
            // gate lives in applyFullUnrollWithGate (shared with the fixed-point).
            const BasicBlock* outer = enclosingHeader(info);
            const bool flattened = [&]{ CFG_PASS_TIME("Unroll::Full");
                                        return applyFullUnrollWithGate(cfg, info, minter, fixups,
                                                                       mentions, cfgOf); }();
            // The next target's post-loop remap reads this index: it must cover this one's edits.
            static const bool verifyMentions = kVerify.asBool();
            if (verifyMentions) mentions.checkCovers(cfg, "Unroll::Full");
            if (flattened) {
                ++done; didFullUnroll = true;
                madeInnermost.erase(info.header->irBlock);   // flattened: no loop left here
                if (outer) madeInnermost.insert(outer);
                if (kUnrollReport)
                    std::fprintf(stderr, "[unroll] fn=%s kind=%s trip=%lld\n", fnName,
                                 info.tripIsUpperBound ? "full-early-exit" : "full",
                                 (long long)info.scevTrip);
            }
        }
    }
}

void UnrollRun::rebuildEdgesAndFixups() {
    // Rebuild CFG edges from the new terminators, then order each new/affected
    // phi's callArgs to match the freshly-built predecessor order.
    if (done) {
        CFG_PASS_TIME("Unroll::RebuildEdges");
        cfg.rebuildEdges();
        applyPhiFixups(fixups);
    }
}

void UnrollRun::keepExitsSweep(VRegMinter& minter) {
    // KEEP-EVERY-EXIT unroll: double the loop on its back edge until it holds U copies.
    // No guard, no remainder, no IV offsets -- each copy is a whole iteration with both
    // its tests, so a short trip leaves from whichever copy it reaches. A ring short of
    // U copies is still correct (every copy tests its own exits), so a decline mid-way
    // keeps what was built.
    if (!keepExits.empty()) {
        CFG_PASS_TIME("Unroll::KeepExits");
        am.invalidate();
        am.getResult<LoopAnalysis>(cfg);
        am.getResult<DominanceAnalysis>(cfg);
        static const char* const kTag = "UnrollKeepExits";
        for (const auto& ke : keepExits) {
            int copies = 1;
            while (copies * 2 <= ke.second) {
                LoopInfo* L = loopWithHeader(cfg, ke.first);
                if (!L) throw std::logic_error(std::string("unroll keep-exits: ") + fnName +
                                               ": a recorded loop has no header in the re-analyzed CFG");
                LoopCopy lc;
                if (const char* why = cloneOnBackEdge(cfg, L, lc, minter, ".ke", kTag)) {
                    if (dump)
                        std::fprintf(stderr, "[UNROLL-DECLINE] %s keep-exits@%s : %d copies -- %s\n",
                                     fnName, ke.first->label.c_str(), copies, why);
                    break;
                }
                mergeLoopCopyExits(cfg, lc, minter, kTag);
                finishLoopCopy(cfg, am, lc, minter, kTag);
                copies *= 2;
            }
            if (copies < 2) continue;
            ++done;
            didEarlyExit = true;
            if (kUnrollReport)
                std::fprintf(stderr, "[unroll] fn=%s kind=keep-exits factor=%d\n", fnName, copies);
        }
    }
}

void UnrollRun::nestedRounds(VRegMinter& minter) {
    // NESTED full-unroll FIXED POINT (GCC tree_unroll_loops_completely):
    // recognizeUnrollableLoop rejects a loop that still has child loops, so only the
    // INNERMOST loop of a nest is a candidate in the pass above. Fully unrolling that
    // inner loop DELETES it, which makes its parent innermost -- so re-analyze
    // (LoopAnalysis repopulates cfg.loops on the mutated CFG; SCEV re-derives trips),
    // re-recognize the now-const-trip outers, and full-unroll them. Iterate to a fixed
    // point, bounded by PHORM_FULL_UNROLL_ROUNDS. Only const-trip loops re-qualify, so
    // partial-unrolled (runtime-bound) loops are never revisited; a fully-unrolled loop
    // is gone, so progress is monotone and the loop terminates.
    if (fullUnroll && didFullUnroll) {
        CFG_PASS_TIME("Unroll::NestedRounds");
        static const int roundsFlag = kFullUnrollRounds.asInt();
        const int maxRounds = roundsFlag > 0 ? roundsFlag : 8;
        int round = 1;
        for (; round < maxRounds; ++round) {
            am.invalidate();
            am.getResult<LoopAnalysis>(cfg);          // repopulate cfg.loops (mutated CFG)
            // The unrolled child left its exit value in the parent's latch; with the
            // child gone the latch's predecessor is straight-line, so it can move now.
            if (prepareLoopTails(cfg, am, minter)) am.getResult<LoopAnalysis>(cfg);
            auto rsev = am.getResult<ScalarEvolutionAnalysis>(cfg);
            // Deliberately the SAME `minter` as the first pass, not a fresh one
            // per round: it only ever moves forward, so it can never re-issue a
            // name this round's re-analysis would rescan, and re-seeding would
            // cost an IR walk to learn what the minter already knows.
            std::vector<PhiFixup> rfix;
            MentionIndex roundMentions(cfg);   // this round starts from a re-analyzed CFG
            CfgOfMap roundCfgOf = buildCfgOf(cfg);
            const ConstDefIndex roundConstDefs(cfg);
            size_t roundDone = 0;
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("FullUnroll", "%s: nested round %d, %zu loop(s)\n",
                    fnName, round, cfg.loops.size());
            // Every candidate is recognized and its trip read BEFORE any of them is unrolled,
            // as the main sweep does: roundConstDefs and rsev (whose own def index and per-loop
            // answers are built on first use) describe the CFG as the round found it, and a
            // full unroll rewrites existing phis in place (an exit phi's input), so a candidate
            // recognized after another's unroll would read the old phi. The candidates are all
            // innermost, hence disjoint, so one's unroll does not change another's recognition.
            std::vector<UnrollInfo> candidates;
            for (auto& Lp : cfg.loops) {
                // A slot given its loops (onlyHeaders) keeps to them and to the parents its
                // own full unrolls made innermost: the rounds exist for those parents, not for
                // every loop of the function (the post-SLP slot ran them over the whole function).
                const BasicBlock* hdr = Lp->header ? Lp->header->irBlock : nullptr;
                if (onlyHeaders && !onlyHeaders->count(hdr) && !madeInnermost.count(hdr)) continue;
                if (hdr && (partialLoops.count(hdr) || hdr->unrollRemainder)) {
                    if (cfgDebugActive())
                        CFG_DEBUG_PRINT("FullUnroll", "%s: round %d skips loop@%s: unrolled partially this run\n",
                            fnName, round, hdr->label.c_str());
                    continue;
                }
                UnrollInfo info;
                if (!recognizeUnrollableLoop(cfg, Lp.get(), info, roundConstDefs, roundMentions)) continue;
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("FullUnroll", "%s: round %d cand loop@%s initConst=%d boundConst=%d\n",
                        fnName, round, blockId(info.header).c_str(),
                        (int)info.initIsConst, (int)info.boundResolvesToConst);
                if (!(info.initIsConst && info.boundResolvesToConst)) continue;
                ScevTripCount tc = rsev->getTripCount(Lp.get());
                if (tc.kind != ScevTripCount::Exact) continue;
                info.scevTrip = tc.trip;
                candidates.push_back(info);
            }
            for (const UnrollInfo& info : candidates) {
                const BasicBlock* outer = enclosingHeader(info);
                const bool flat = applyFullUnrollWithGate(cfg, info, minter, rfix, roundMentions, roundCfgOf);
                static const bool verifyRoundMentions = kVerify.asBool();
                if (verifyRoundMentions) roundMentions.checkCovers(cfg, "Unroll::Full (nested round)");
                if (flat) {
                    ++roundDone;
                    madeInnermost.erase(info.header->irBlock);
                    if (outer) madeInnermost.insert(outer);
                    if (kUnrollReport)
                        std::fprintf(stderr, "[unroll] fn=%s kind=full-nested trip=%lld\n",
                                     fnName, (long long)info.scevTrip);
                }
            }
            if (roundDone == 0) break;                // fixed point reached
            done += roundDone;
            cfg.rebuildEdges();
            applyPhiFixups(rfix);
        }
        if (round == maxRounds)
            cfgReportCapExhausted("Ssa::FullUnroll::Nested", fnName, round, maxRounds);
    }
}

size_t unrollLoops(CFG& cfg, AnalysisManager& am, int forcedU, int kGpr, int kXmm,
                   const std::unordered_set<const BasicBlock*>* onlyHeaders,
                   std::unordered_set<const BasicBlock*>& madeInnermost,
                   bool& didFullUnroll, bool& didEarlyExit, bool& didPrepare) {
    didFullUnroll = false;
    didEarlyExit = false;
    didPrepare = false;
    if (forcedU < 0) return 0;   // disabled
    static const std::string only = kUnrollOnly.asStr();
    if (!only.empty() && cfg.function &&
        std::string(cfg.function->name.c_str()).find(only) == std::string::npos)
        return 0;
    static const bool dump = kUnrollRecognize.asBool();
    didPrepare = unrollPrepare(cfg, am, dump);
    // Full unroll of constant-trip loops is gated OFF by default. While off, a
    // const-trip loop stays eligible for the PARTIAL path -- only steal it into
    // the full-unroll list when the gate is on.
    // Cached like every other flag read: a test that needs a different value
    // sets it before running its code.
    static const bool fullUnroll = kFullUnroll.asBool();
    // Read here because two paths reuse its transform: the partial early-exit
    // unroll, and the complete one an upper-bound trip routes to.
    static const bool eeUnroll = kUnrollEarlyExit.asBool();
    static const bool rejoinUnroll = kUnrollRejoin.asBool();

    UnrollRun run(cfg, am, forcedU, kGpr, kXmm, onlyHeaders, madeInnermost, didFullUnroll,
                  didEarlyExit, dump, fullUnroll, eeUnroll, rejoinUnroll);
    run.recognizeTargets();
    if (run.targets.empty() && run.fullTargets.empty()) return 0;

    // ONE minter for the whole pass, seeded once. It owns the clamp to
    // `kFirstVirtualReg` (a mint below it silently becomes a machine register)
    // and publishes the high-water mark on every
    // mint, so no helper below needs to remember either. Constructing a second
    // minter mid-pass would rescan the IR while already-minted names sit in
    // pending vectors and hand out colliding ids; see vreg_minter.h.
    VRegMinter minter(cfg);
    const std::vector<int> factorOf = run.decideFactors();
    run.partialSweep(factorOf, minter);
    run.fullSweep(minter);
    if (!run.done && run.keepExits.empty()) return 0;
    run.rebuildEdgesAndFixups();
    run.keepExitsSweep(minter);
    run.nestedRounds(minter);
    return run.done;
}

size_t foldConstantBranches(CFG& cfg) {
    // vreg -> constant. Strict SSA: a vreg defined by MOV_RI is that constant
    // everywhere (single def). The per-copy unrolled IV is exactly this shape
    // (`MOV_RI ivk, init+k`), so its round-dependent branch becomes foldable.
    std::unordered_map<VReg, int64_t> constOf;
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions)
            if (in.op == Op::MOV_RI && in.rd != NO_REG) constOf[in.rd] = in.imm;
    }

    // Chase MOV_RR copies: a vreg `mov rd, rs1` carries rs1's constant value
    // (if any) to rd. Iterate to a fixpoint -- strict SSA means each vreg has
    // at most one def, so a forward sweep usually settles in one pass, but a
    // copy chain that spans blocks in non-CFG order may need a second. Sound
    // here ONLY because foldConstantBranches is called post-SSA-construct
    // (the post-full-unroll simplify) -- placing this in a pre-SSA pipeline
    // would be unsound (vregs can be multiply-defined there).
    bool changedCp = true;
    while (changedCp) {
        changedCp = false;
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock) continue;
            for (auto& in : blk->irBlock->instructions) {
                if (in.op != Op::MOV_RR) continue;
                if (in.rd == NO_REG || in.rs1 == NO_REG) continue;
                if (constOf.count(in.rd)) continue;
                auto it = constOf.find(in.rs1);
                if (it == constOf.end()) continue;
                constOf[in.rd] = it->second;
                changedCp = true;
            }
        }
    }

    // Snapshot every phi's (predecessor -> incoming value) BEFORE editing edges,
    // while callArgs are still parallel to predecessors. After dead predecessors
    // are removed we rebuild each surviving phi's args from this map. (Folding and
    // dead-block removal only DELETE edges, so current preds stay a subset of the
    // captured ones -- every surviving pred has a captured value.)
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);

    // Fold each block ending in `CMP_RI const,imm ; Jcc ; JMP` to a single JMP.
    size_t folded = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        if (ins.size() < 3) continue;
        Instruction& jmp = ins[ins.size() - 1];
        Instruction& jcc = ins[ins.size() - 2];
        Instruction& cmp = ins[ins.size() - 3];
        if (jmp.op != Op::X86_JMP) continue;
        // Resolve both compare operands to constants. CMP_RI: lhs reg (const) vs
        // imm. CMP_RR: BOTH regs const -- the common unrolled shape, since a
        // literal bound like `i < 20` is materialized into a register
        // (MOV_RI rN,20 ; CMP_RR ivk,rN). Handling only CMP_RI would fold nothing.
        int64_t lhs = 0, rhs = 0;
        if (cmp.op == Op::CMP_RI) {
            auto l = constOf.find(cmp.rs1);
            if (l == constOf.end()) continue;
            lhs = l->second; rhs = cmp.imm;
        } else if (cmp.op == Op::CMP_RR) {
            auto l = constOf.find(cmp.rs1);
            auto r = constOf.find(cmp.rs2);
            if (l == constOf.end() || r == constOf.end()) continue;
            lhs = l->second; rhs = r->second;
        } else if (cmp.op == Op::TEST_RR) {
            // TEST sets ZF/SF from (a & b); a following JE/JNE then tests
            // whether (a & b) == 0. Model it as comparing (a & b) against 0 --
            // evalConstJcc's JE/JNE (and sign-based JL/JGE) read correctly off
            // that. The narrowing-cast sign check `TEST v,0x80000000 ; JE` is
            // exactly this shape and is constant once the IV folds, so without
            // it the cast branch never collapses and the post-merge store is
            // left stranded on the dead arm.
            auto l = constOf.find(cmp.rs1);
            auto r = constOf.find(cmp.rs2);
            if (l == constOf.end() || r == constOf.end()) continue;
            lhs = l->second & r->second; rhs = 0;
        } else {
            continue;
        }
        bool taken = false;
        if (!evalConstCmpJcc(jcc.op, lhs, rhs, cmp.size, taken)) continue;
        if (!jcc.targetBlock || !jmp.targetBlock) continue;
        BasicBlock* tgt = taken ? jcc.targetBlock : jmp.targetBlock;
        ins.resize(ins.size() - 3);
        ins.push_back(Instr::jmp(tgt));
        ++folded;
    }
    if (folded == 0) return 0;

    // Remove the now-unreachable arms.
    const std::unordered_set<CFGBlock*> reach = cfgPruneUnreachable(cfg);
    if (cfgDebugActive())
        for (auto& blk : cfg.blocks)
            if (blk->irBlock && !reach.count(blk.get()) && blk->irBlock->instructions.empty())
                CFG_DEBUG_PRINT("FoldConstBranch", "%s: cleared '%s', left without terminator\n",
                                cfg.function->name.c_str(), blockId(blk.get()).c_str());

    // Rebuild each surviving phi's args to match its (now-reduced) predecessors.
    // A merge that loses an arm collapses to a single-input phi (a copy).
    cfgRealignPhis(caps, [&](CFGBlock* b) { return reach.count(b) != 0; });
    return folded;
}

size_t mergeStraightLineBlocks(CFG& cfg) {

    // Snapshot every phi's (predecessor -> incoming value) before merging, while
    // callArgs are still parallel to predecessors. When B folds into A, B's
    // SUCCESSORS' phis still list B as a predecessor; after all merges we rebuild
    // each surviving phi from this snapshot, mapping a merged-away predecessor to
    // the block it folded into (mergedInto). Without this the successor phis go
    // stale -> CssaIsolate corruption (the matmul crash).
    std::vector<PhiArgsByPred> caps = cfgSnapshotPhis(cfg);
    std::unordered_map<CFGBlock*, CFGBlock*> mergedInto;  // B -> A

    size_t merged = 0;
    const CfgOfMap irToCfg = buildCfgOf(cfg);
    // ONE SWEEP, each block absorbing its whole straight-line chain (merging one pair,
    // rebuilding every edge and rescanning from the top would be merges x function, an
    // n^2 on fully unrolled code). The tests below read only A's successors and B's predecessors, so those are kept
    // current locally (A takes over B's out-edges) and the edges are rebuilt once at
    // the end. The result does not depend on merge order: every maximal chain
    // collapses into its head either way.
    for (auto& blkA : cfg.blocks) {
        for (;;) {
            if (!blkA->reachable || !blkA->irBlock) break;
            auto& insA = blkA->irBlock->instructions;
            if (insA.empty() || insA.back().op != Op::X86_JMP) break;
            // A's LAST instruction being `jmp B` is NOT enough: A may end in a
            // conditional pair `Jcc X ; jmp B` (two successors -- e.g. an int()
            // narrowing cast's `JE cast.done ; jmp cast.sext`). Merging B into such
            // an A absorbs B past the still-live Jcc, corrupting the conditional
            // control flow (the cast read then returns garbage). Only fold when A's
            // SOLE exit is the jmp to B.
            if (blkA->successors.size() != 1) break;
            // A's SOLE distinct successor being B is NOT enough: a block already
            // folded to `... ; jne B ; jmp B` (an if-body whose merge is B, both
            // edges landing on B) has ONE distinct successor B, so successors.size()
            // == 1 passes -- but foldBlockBodyInto pops only A's TRAILING jmp, so the
            // earlier `jne B` survives and now points at the EMPTIED B. That leaves a
            // reachable terminatorless block: the JIT falls through past it to the
            // layout-next block, the interpreter halts on the empty block. Require A's
            // trailing `jmp B` to be its ONLY control-flow
            // instruction -- mirror of mergeBlockIntoPredecessor's cleanPred guard.
            if (!endsWithSoleTerminator(blkA->irBlock)) break;
            BasicBlock* tgt = insA.back().targetBlock;
            if (!tgt) break;
            CFGBlock* B = cfgNode(tgt, irToCfg);
            if (!B) break;
            // Merge B into A only when A is B's SOLE predecessor (so B's values
            // are reached exactly once, from A) and B is neither A nor the entry.
            if (B == blkA.get() || B == cfg.entry) break;
            if (B->predecessors.size() != 1 || B->predecessors[0] != blkA.get()) break;
            // B must carry its OWN terminator -- a single explicit `jmp` that A
            // inherits as its new exit. An EMPTY block (a folded dead arm) or one
            // ending in implicit fallthrough has no terminator; merging it would
            // drop A's `jmp B` and leave A with no exit -> A falls through to its
            // layout-next instead of B's successor -> miscompile.
            {
                auto& insB = B->irBlock->instructions;
                if (insB.empty() || insB.back().op != Op::X86_JMP) break;
            }

            foldBlockBodyInto(blkA->irBlock, B->irBlock);  // shared merge atom
            mergedInto[B] = blkA.get();                        // A absorbs B's edges
            ++merged;
            // The edges rebuildEdges would now derive: A exits where B did, and B's
            // successors are entered from A. Then try A's new successor.
            blkA->successors = B->successors;
            for (CFGBlock* S : B->successors)
                for (CFGBlock*& p : S->predecessors)
                    if (p == B) p = blkA.get();
            B->successors.clear();
            B->predecessors.clear();
        }
    }
    if (merged == 0) return 0;
    cfg.rebuildEdges();

    // Rebuild each surviving phi's args. A current predecessor P provides the
    // value of whichever ORIGINAL predecessor folded into P (resolve via
    // mergedInto). Merge is a single-successor chain, so at most one original
    // predecessor resolves to each P (no ambiguity). A merged-away block's own
    // phis became copies in its absorber (foldBlockBodyInto), so its snapshot
    // entries name nothing any more.
    auto resolve = [&](CFGBlock* b) {
        int guard = 0;
        while (b && mergedInto.count(b) && guard++ < 1 << 20) b = mergedInto[b];
        return b;
    };
    for (const auto& m : mergedInto) cfgRekeyPhiPred(caps, m.first, resolve(m.first));
    cfgRealignPhis(caps, [&](CFGBlock* b) { return !mergedInto.count(b) && b->reachable; });
    return merged;
}

// ============================================================================
// Loop reversal
// ============================================================================
//
// Rewrite a canonical `for 0..N : i { ... }` whose IV is dead in the body
// from the count-UP shape :
//   preheader:  iv_init = 0
//   header:     iv = phi(iv_init from pre, iv_step from latch) ; <body...>
//   advance:    iv_step = ADD_RI iv, 1
//   latch:      CMP_RR iv_step, bound ; X86_JL header
// to the count-DOWN shape :
//   preheader:  iv_init = bound       ; (MOV_RR from bound vreg, or MOV_RI if const)
//   header:     iv = phi(iv_init from pre, iv_step from latch) ; <body...>
//   advance:    iv_step = SUB_RI iv, 1   ; sets ZF when result is 0
//   latch:      (CMP removed) ; X86_JNE header   (X86_JE exit in the inverted form)
// Saves one CMP per iteration. The SUB's flags drive the JNE directly --
// sound iff no instruction between the SUB and the JNE clobbers flags.
//
// Constraints (all conservative) :
//   - step == +1, latch test is < (X86_JL / X86_JB)
//   - IV initial value is the literal 0
//   - IV (phi result + stepped value) is read by nothing but the latch CMP and the
//     advance ADD, in the loop or after it
//   - advance has exactly ONE successor = latch, and the path from the ADD
//     to the Jcc has no flag-clobbering instruction between them.

// Does anything read `ivPhi` or `ivStep`, in the loop or after it, except :
//   - the IV phi itself (its phi-edge reads aren't real uses for our purpose)
//   - the advance ADD that consumes `ivPhi` and defines `ivStep`
//   - the latch CMP (at latchCmpIdx) that consumes `ivStep`
//   - an exit phi the recognizer proved dead
// After the loop counts: a counted-down IV holds the turns LEFT. The recognizer lets an
// early exit carry the IV out (`while (n < limit && f()) ++n; return n;`), as the unroller
// gives each copy its own value there.
static bool ivReadElsewhere(const UnrollInfo& info, int latchCmpIdx, const MentionIndex& mentions) {
    const VReg iv[] = {info.ivPhiResult, info.ivStepped};
    const auto& deadPhis = info.deadExitPhiVRegs;
    VRegList uses;
    for (CFGBlock* B : mentions.blocksNaming(iv)) {
        if (!B->reachable || !B->irBlock) continue;
        const auto& ins = B->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const int at = static_cast<int>(i);
            if (B == info.header && at == info.ivPhiIdx) continue;
            if (B == info.advance && at == info.advanceIdx) continue;
            if (B == info.latch && at == latchCmpIdx) continue;
            if (ins[i].op == OpRegistry::PHI &&
                std::find(deadPhis.begin(), deadPhis.end(), ins[i].rd) != deadPhis.end()) continue;
            uses.clear();
            InstrAccess::getAllUses(ins[i], uses);
            for (VReg u : uses)
                if (u == iv[0] || u == iv[1]) return true;
        }
    }
    return false;
}

// True iff every instruction in `advance` after the step ADD, plus every
// instruction in `latch` BEFORE the cmp, is flag-transparent. Required so
// the SUB's flag set survives to feed the JNE that replaces the JL.
static bool flagsPreservedFromAdvanceToLatchCmp(const UnrollInfo& info,
                                                int latchCmpIdx, const Function& fn) {
    // Any op that CLOBBERS a flag destroys the step-SUB's flag set before
    // the JNE reads it (a reader is fine -- it doesn't overwrite).
    const auto& advIns = info.advance->irBlock->instructions;
    for (size_t i = static_cast<size_t>(info.advanceIdx) + 1; i < advIns.size(); ++i) {
        if (InstrAccess::writesFlag(advIns[i], fn, rflag::ALL)) return false;
    }
    if (info.advance->successors.size() != 1) return false;
    if (info.advance->successors[0] != info.latch) return false;
    const auto& latIns = info.latch->irBlock->instructions;
    for (int i = 0; i < latchCmpIdx; ++i) {
        if (InstrAccess::writesFlag(latIns[i], fn, rflag::ALL)) return false;
    }
    return true;
}

static bool reverseLoop(CFG& cfg, const UnrollInfo& info, const MentionIndex& mentions) {
    // Per-rejection diagnostics under PHORM_LOOP_REVERSE_TRACE -- mirrors
    // the unroller's PHORM_UNROLL_RECOGNIZE pattern. Each bail string names
    // the precondition that failed, so investigating "why didn't my loop
    // reverse" is one env-var away.
    static const bool trace = kLoopReverseTrace.asBool();
    auto bail = [&](const char* why) -> bool {
        if (trace) std::fprintf(stderr, "[LR-REJ] %s loop@%s : %s\n",
            cfg.function ? cfg.function->name.c_str() : "?",
            blockId(info.header).c_str(), why);
        return false;
    };

    // Conservative scope : step +1, ascending less-than, init 0.
    if (info.step != 1) return bail("step!=1");
    if (info.unrollCmp != 0) return bail("cmp!=<");
    if (!info.initIsConst || info.initConst != 0) return bail("init!=const0");


    // Locate the latch's CMP + Jcc. The recognizer guarantees a CMP_RR/RI
    // immediately followed by a conditional jump targeting the header.
    auto& latIns = info.latch->irBlock->instructions;
    int jccIdx = -1, cmpIdx = -1;
    for (size_t i = 0; i < latIns.size(); ++i) {
        if (isCondJumpOp(latIns[i].op)) { jccIdx = static_cast<int>(i); break; }
    }
    if (jccIdx <= 0) return bail("no-jcc-in-latch");
    cmpIdx = jccIdx - 1;
    Op cmpOp = latIns[cmpIdx].op;
    if (cmpOp != Op::CMP_RR && cmpOp != Op::CMP_RI) return bail("instr-before-jcc-not-cmp");
    // Sanity : the CMP must read the stepped IV value (recognizer-guaranteed).
    if (latIns[cmpIdx].rs1 != info.ivStepped) return bail("cmp.rs1!=ivStepped");
    // The continue predicate, whichever way the latch branches: `jl header ; jmp exit` or
    // the inverted `jge exit ; jmp header` (a loop rotated in SSA keeps its header's
    // orientation). Decided here, before the first mutation below.
    const Op contOp = latchContinueJcc(info.latch->irBlock, info.header->irBlock);
    if (contOp != Op::X86_JL && contOp != Op::X86_JB) return bail("continue-not-<");
    const bool jccToHeader = latIns[jccIdx].targetBlock == info.header->irBlock;
    size_t preIdx = info.header->predecessors.size();
    for (size_t p = 0; p < info.header->predecessors.size(); ++p)
        if (info.header->predecessors[p] == info.preheader) { preIdx = p; break; }
    if (preIdx == info.header->predecessors.size()) return bail("preheader-not-in-header-preds");
    if (!info.boundIsConst && info.boundReg == NO_REG) return bail("bound-neither-const-nor-reg");

    // The advance ADD must be ADD_RI ivStep, ivPhi, 1 (recognizer-guaranteed
    // for step==1 ; double-check).
    auto& advIns = info.advance->irBlock->instructions[info.advanceIdx];
    if (advIns.op != Op::ADD_RI || advIns.imm != 1 ||
        advIns.rd != info.ivStepped ||
        advIns.rs1 != info.ivPhiResult) {
        return bail("advance-not-canonical");
    }

    if (ivReadElsewhere(info, cmpIdx, mentions)) return bail("iv-read-in-body-or-after-the-loop");

    // Flag-preservation from advance ADD to latch JCC.
    if (!flagsPreservedFromAdvanceToLatchCmp(info, cmpIdx, *cfg.function)) return bail("flags-clobbered-advance-to-latch");

    // === Mutations ===
    // (a) New preheader-init vreg. Cannot reuse `ivInit` -- the entry block's
    //     `MOV_RI ivInit, 0` is typically ALSO read by the loop-guard pre-test
    //     (`cmp ivInit, bound ; jge exit`), so changing its imm to `bound`
    //     would make the guard always-equal and skip the loop. Allocate a
    //     fresh vreg, materialise `bound` into it inside the preheader, and
    //     rewire ONLY the IV phi's preheader edge.
    // It becomes the IV phi's preheader input (step (b)), so it takes the phi's
    // class. The minter also owns the clamp to `kFirstVirtualReg` and publishes
    // the high-water mark; vreg_minter.h has the full rationale.
    VRegMinter minter(cfg);
    const VReg newInit = minter.mintLike(info.ivPhiResult);
    Instruction newInitInstr = info.boundIsConst
        ? Instr::mov_ri(newInit, info.boundConst)
        : Instr::mov_rr(newInit, info.boundReg);
    // Pin the reset MOV in the inner preheader : hoistRematChains would
    // otherwise lift a MOV_RI constant out to the outer preheader, making
    // the IV reset run once per outer-loop INVOCATION instead of once per
    // outer ITERATION -- the second outer iter then enters the inner with
    // the previous countdown's residue and JNE loops forever. (Only the
    // constant-bound path is at risk -- the MOV_RR-from-vreg path roots
    // at a non-remat def and is already untouched by remat.)
    newInitInstr.setFlag(FLAG_NO_HOIST);
    // Insert ahead of the preheader's terminator group, and of the compare a guard's
    // Jcc reads (cfg_edit.h: the one rule for "runs on every path out of this block").
    auto& preIns = info.preheader->irBlock->instructions;
    preIns.insert(preIns.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(preIns)),
                  newInitInstr);

    // (b) Rewire the IV phi's preheader input.
    info.header->irBlock->instructions[info.ivPhiIdx].callArgs[preIdx] = newInit;

    // (c) Advance step : ADD_RI +1 -> SUB_RI 1 (sets ZF when result hits 0).
    advIns.op = Op::SUB_RI;
    // imm stays as 1.

    // (d) Latch CMP : NOP (the SUB above now drives the flags). Assigning a fresh
    // `Instr::nop()` clears all operands -- a NOP that retains rs1/rs2 keeps those
    // vregs visibly live to liveness/BeladySpill, which extends the loop limit's
    // live range through the whole loop body and inflates pressure (one more
    // callee-saved push/pop).
    latIns[cmpIdx] = Instr::nop();

    // (e) Latch Jcc: the loop continues while iv_step != 0 -- JNE to the header, or JE
    // to the exit in the inverted form.
    latIns[jccIdx].op = jccToHeader ? Op::X86_JNE : Op::X86_JE;
    return true;
}

size_t reverseLoops(CFG& cfg) {
    if (kNoLoopReverse) return 0;
    size_t reversed = 0;
    const ConstDefIndex constDefs(cfg);
    MentionIndex mentions(cfg);   // a reversal writes its latch, step, preheader and header
    for (auto& Lp : cfg.loops) {
        UnrollInfo info;
        if (!recognizeUnrollableLoop(cfg, Lp.get(), info, constDefs, mentions)) continue;
        if (reverseLoop(cfg, info, mentions)) {
            for (CFGBlock* b : {info.latch, info.advance, info.preheader, info.header})
                if (b) mentions.noteBlock(b);
            ++reversed;
            CFG_DEBUG_PRINT("LoopReverse",
                "%s: reversed loop@%s (iv=v%d step+1 -> dec/jne)\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                blockId(info.header).c_str(),
                static_cast<int>(info.ivPhiResult.num()));
        }
    }
    return reversed;
}

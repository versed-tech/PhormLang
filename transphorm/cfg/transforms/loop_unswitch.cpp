#include <transphorm/cfg/transforms/loop_unswitch.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/affine_iv.h>   // analyzeAffineIV -- the counted IV + the loop's bound
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>          // cloneBodyRegionCopy / PhiFixup / applyPhiFixups / makeBlock
#include <transphorm/cfg/transforms/dominating_condition.h>   // findGuardTail / sameCondition / decidedByDominatingGuard
#include <transphorm/cfg/transforms/loop_copy.h>         // the whole-loop copy unswitching shares with peeling
#include <transphorm/cfg/transforms/loop_invariance.h>   // the ONE invariance / def-map / preheader definition

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// ============================================================================
// Loop unswitching. See loop_unswitch.h for the contract and why it exists.
// ============================================================================

// The in-loop MOV_RI defining `v`, or null when `v` is already usable before the loop.
//
// Invariance itself comes from loop_invariance.h, with ONE addition this pass needs: a
// CONSTANT cannot vary per iteration wherever it is materialized. Asking only WHERE the
// def sits declines the shape this pass exists for -- `p ==@ null` compares against a
// `mov v, 0` that is often still inside the loop at this slot, since Ssa::CseNullaryImmDefs
// hoists those later -- so a literal zero would read as "varying". That is a property of
// the DEF's opcode rather than of loops, which is why it lives here and not in the shared
// predicate.
//
// VALUE-INVARIANCE IS NOT AVAILABILITY, and conflating them is a miscompile rather than a
// missed optimization: a constant materialized inside the loop never changes, but its VREG
// is not defined at the dispatch block, so referencing it there is a use that its def does
// not dominate (the verifier's `single-def ... does not dominate this use`). Such an operand has to be REMATERIALIZED in the dispatch.
static const Instruction* inLoopConstDef(VReg v, const LoopInfo* L, const DefBlockMap& defBlk,
                                  const DefInstrMap& defIns) {
    auto bit = defBlk.find(v);
    if (bit == defBlk.end() || !blockInLoop(bit->second, L)) return nullptr;
    const Instruction* d = defInstrOf(defIns, v);
    return d && d->op == Op::MOV_RI ? d : nullptr;
}

// Can this operand be USED in a dispatch block placed before the loop?
//
// Stricter than `vregInvariantInLoop`, deliberately. That predicate treats "absent from the
// def map" as invariant, which is right for a parameter but ALSO true for a def in a block
// the map skipped (it skips unreachable ones). For a HOIST that is harmless; for a USE in a
// new block it is a dangling reference (`used but defined nowhere`). So
// require the def to be FOUND and outside the loop, or to be an in-loop constant we can
// rematerialize. A PARAMETER is the one def-less vreg that is known to exist: it is in
// `paramVirtRegs`, live into the entry, so it is usable anywhere and varies in no loop.
// Declining it refuses every guard on a stack-passed argument -- _batch_region's `mode`.
// Behind `unswitch-param-guards` (default OFF) because admitting it is a measured
// regression there: the inner verify loop it then clones costs the hot window loop its
// registers (`cur` to a stack slot, +23%). The fault is spill priority, not this test.
static bool guardOperandInvariant(VReg v, const LoopInfo* L, const DefBlockMap& defBlk,
                           const DefInstrMap& defIns, const Function* fn) {
    if (v == NO_REG) return true;
    auto bit = defBlk.find(v);
    if (bit != defBlk.end() && !blockInLoop(bit->second, L)) return true;
    // Read live, not into a static: its conphorm test turns it on with a FlagOverride,
    // which a value cached by an earlier test in the same process would ignore.
    const bool paramGuards = kUnswitchParamGuards.asBool();
    if (paramGuards && bit == defBlk.end() && fn &&
        std::find(fn->paramVirtRegs.begin(), fn->paramVirtRegs.end(), v) != fn->paramVirtRegs.end())
        return true;
    return inLoopConstDef(v, L, defBlk, defIns) != nullptr;
}


// Another guard in the chosen loop testing the SAME condition as the chosen one: the dispatch
// settles it too. `taken` is its Jcc target, `fall` the other arm; `sameSense` says whether
// its Jcc fires where the chosen one's does (else it is the inverse test).
struct SiblingGuard {
    CFGBlock* block = nullptr;
    BasicBlock* taken = nullptr;
    BasicBlock* fall = nullptr;
    bool sameSense = true;
};

// The one guard this invocation will act on. Recorded during the query walk and consumed
// afterwards, never both at once.
struct UnswitchCandidate {
    const LoopInfo* loop = nullptr;
    CFGBlock* guard = nullptr;
    BasicBlock* takenArm = nullptr;   // where the Jcc goes when the condition holds
    Instruction cmp;                  // the invariant compare, re-emitted in the dispatch
    Op jccOp = Op::X86_JMP;
    // For an operand whose def is an in-loop constant: the MOV_RI to rematerialize in the
    // dispatch block, because that vreg's def does not dominate it. Null when the operand is
    // already available before the loop.
    const Instruction* rs1Const = nullptr;
    const Instruction* rs2Const = nullptr;
    // FALSE for a bounds-check candidate, and that is the one structural difference
    // between the two kinds.
    //
    // Plain unswitching hoists THE SAME predicate the loop tests, so each copy knows the
    // answer and BOTH guards fold. A bounds-check candidate hoists a STRONGER, SYNTHESIZED
    // one -- `n <= len` implies `i < len` for every i the loop reaches, but the converse
    // says nothing -- so only the copy on the proven side may fold. The other copy has to
    // keep its check: it is the path where the check can still fail, and keeping it is what
    // preserves the exact failing index in the diagnostic rather than reporting whichever
    // index the hoisted test happened to name. That is the same division of labour as
    // LLVM's IRCE, whose post-loop segment keeps the checks it could not prove redundant.
    bool foldClone = true;
    // Plain unswitch only (see collectSiblingGuards).
    std::vector<SiblingGuard> siblings;
};

// while (c) { if (INV) A else B }  ->  if (INV) while (c) A else while (c) B
//
// Snapshot phis before touching an edge, retarget terminators, rebuildEdges, rebuild
// callArgs from the snapshot.
// Every other guard in C's loop that tests C's condition. EQUAL BY COPY ORIGIN, not by vreg
// (sameCondition): CSE merges a repeated `and v, 128` by turning the second def into a copy
// of the first, so two inlined accessors' tests of one field arrive under two names.
static void collectSiblingGuards(const Function& fn, UnswitchCandidate& C,
                                 const DefInstrMap& defIns) {
    static const bool foldSame = kUnswitchFoldSameGuards.asBool();
    if (!foldSame || !C.foldClone) return;
    for (CFGBlock* B : C.loop->blocks) {
        if (B == C.guard || !B->irBlock || B->successors.size() != 2) continue;
        const Instruction* jcc = nullptr;
        const Instruction* cmp = nullptr;
        findGuardTail(B->irBlock, jcc, cmp);
        if (!jcc || !cmp || !sameCondition(fn, *cmp, C.cmp, defIns)) continue;
        const bool sameSense = jcc->op == C.jccOp;
        if (!sameSense && jcc->op != invertJccOp(C.jccOp)) continue;
        SiblingGuard s;
        s.block = B;
        s.taken = jcc->targetBlock;
        for (CFGBlock* succ : B->successors)
            if (succ->irBlock != s.taken) s.fall = succ->irBlock;
        if (!s.fall) continue;
        s.sameSense = sameSense;
        C.siblings.push_back(s);
    }
}

// gcc's guard-hoist condition (tree-ssa-loop-unswitch.cc find_loop_guard /
// empty_bb_without_guard_p), restated for a CLONE, for a candidate in a loop L that contains
// other loops. Exactly one arm must guard a nested loop (dominate its header); the blocks of
// L that arm does not dominate -- the iteration when the guard skips -- may hold no side
// effect and no def that reaches a header phi of L or a use outside L, except a counter step
// (`add/sub/inc/dec/lea` by a constant on a header phi) or a pass-through (a phi, a copy of a
// header phi). Then the skip copy is an empty loop. gcc hoists such a guard without cloning and
// requires the stricter "no def used outside"; a clone only needs the carried values unchanged.
// Null when the candidate qualifies; `what` names the offending instruction otherwise.
static const char* skipPathRefusal(const LoopInfo* L, CFGBlock* guard, CFG& cfg,
                                   std::optional<MentionIndex>& mentions, std::string& what) {
    auto guardsNested = [&](CFGBlock* arm) {
        for (LoopInfo* c : L->children)
            if (c && c->header && DominanceAnalysis::dominates(arm, c->header)) return true;
        return false;
    };
    const bool g0 = guardsNested(guard->successors[0]);
    const bool g1 = guardsNested(guard->successors[1]);
    if (g0 && g1) return "both arms enter a nested loop";
    if (!g0 && !g1) return "no arm guards a nested loop";
    CFGBlock* guarded = g0 ? guard->successors[0] : guard->successors[1];

    std::unordered_set<VReg> headerPhis;
    for (const Instruction& in : L->header->irBlock->instructions)
        if (in.op == OpRegistry::PHI) headerPhis.insert(in.rd);
    // Whether `d` is read outside L, or by one of L's header phis (carried around it): the
    // blocks the mention index has naming `d`, re-read (the index is the caller's, built at
    // its first question and shared by every candidate: the search edits nothing).
    if (!mentions) mentions.emplace(cfg);
    const std::unordered_set<const CFGBlock*> inLoop(L->blocks.begin(), L->blocks.end());
    auto escapes = [&](VReg d) {
        VRegList uses;
        for (CFGBlock* b : mentions->blocksOf(d)) {
            if (!b->reachable || !b->irBlock) continue;
            const bool inL = inLoop.count(b) != 0;
            for (const Instruction& use : b->irBlock->instructions) {
                uses.clear();
                InstrAccess::getAllUses(use, uses);
                if (std::find(uses.begin(), uses.end(), d) == uses.end()) continue;
                if (!inL || (use.op == OpRegistry::PHI && headerPhis.count(use.rd))) return true;
            }
        }
        return false;
    };
    auto counterStep = [&](const Instruction& in) {
        const bool stepOp = in.op == Op::ADD_RI || in.op == Op::SUB_RI || in.op == Op::INC_R ||
                            in.op == Op::DEC_R || (in.op == Op::LEA_R && in.rs2 == NO_REG);
        return stepOp && headerPhis.count(in.rs1);
    };
    for (CFGBlock* b : L->blocks) {
        if (!b->irBlock || DominanceAnalysis::dominates(guarded, b)) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (isJumpOp(in.op) || isFlagSettingCompare(in.op) || isScopeMarker(in.op) ||
                in.op == OpRegistry::NOP || in.op == OpRegistry::PHI || counterStep(in))
                continue;
            const bool passThrough = (in.op == Op::MOV_RR || in.op == Op::COPY) &&
                                     headerPhis.count(in.rs1);
            if (passThrough) continue;
            const bool sideEffect = !InstrAccess::isPure(in.op) && !InstrAccess::isGprMemLoad(in.op);
            const VReg d = InstrAccess::getDef(in);
            if (!sideEffect && (d == NO_REG || !escapes(d))) continue;
            what = renderInstr(in) + " @" + blockId(b);
            return sideEffect ? "the skipped iteration has a side effect"
                              : "the skipped iteration changes a carried or live-out value";
        }
    }
    return nullptr;
}

static bool unswitchOne(CFG& cfg, AnalysisManager& am, UnswitchCandidate& C) {
    Function* fn = cfg.function;
    const LoopInfo* L = C.loop;
    // EVERY decline is traced. The recognizer already prints why it passes over a guard, but
    // the SURGERY's own preconditions were silent, so a candidate that got as far as
    // "unswitching <block>" and then bailed looked externally identical to one that fired:
    // same log, unchanged code. That is how the target loop read as "fires but is inert"
    // when it was in fact declining on its exit count.
    const char* fname = cfg.function ? cfg.function->name.c_str() : "?";
    auto decline = [&](const char* why) -> bool {
        CFG_DEBUG_PRINT("Unswitch", "%s: %s (loop %s) NOT unswitched -- %s\n",
                        fname, blockId(C.guard).c_str(), blockId(L->header).c_str(), why);
        return false;
    };

    // Preconditions and the snapshots, before any edit (loop_copy.h).
    LoopCopy lc;
    if (const char* why = planLoopCopy(cfg, L, lc)) return decline(why);
    BasicBlock* fallArm = nullptr;
    for (CFGBlock* s : C.guard->successors)
        if (s->irBlock != C.takenArm) fallArm = s->irBlock;
    if (!C.takenArm || !fallArm) return decline("guard has no distinct two arms");

    // ONE minter for the whole pass. It owns the clamp to `kFirstVirtualReg` (a
    // mint below the boundary silently becomes a machine register) and the
    // high-water publish, and it carries
    // the class on every mint. Its seed counts unreachable blocks too
    // (vreg_minter.h, 6), so a name living only there cannot collide with a mint.
    VRegMinter minter(cfg);
    // SEED AUDIT: the seed against the highest name anywhere in the IR, unreachable
    // blocks included, where a collision would hand an already-owned name to a new
    // def that no SSA check catches (the two defs in different reachability classes).
    if (cfgDebugActive()) {
        VReg maxAnywhere{};
        size_t unreachWithInstrs = 0;
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock) continue;
            if (!blk->reachable && !blk->irBlock->instructions.empty()) ++unreachWithInstrs;
            for (auto& in : blk->irBlock->instructions) {
                VReg d = InstrAccess::getDef(in);
                if (d != NO_REG && d.num() > maxAnywhere.num()) maxAnywhere = d;
                VRegList us;
                InstrAccess::getAllUses(in, us);
                for (VReg u : us) if (u != NO_REG && u.num() > maxAnywhere.num()) maxAnywhere = u;
            }
        }
        CFG_DEBUG_PRINT("Unswitch",
                        "%s: SEED nextVReg=%d frameMaxValueId=%zu maxAnywhere=%d "
                        "unreachableBlocksWithInstrs=%zu %s\n",
                        fname, (int)minter.peek(), fn ? fn->vregWatermark() : 0u,
                        (int)maxAnywhere.num(), unreachWithInstrs,
                        // Only a vreg STILL IN THE IR at or above the seed is a
                        // collision. `frameMaxValueId` is deliberately one PAST the
                        // last id minted, so comparing against it flags every
                        // healthy run.
                        maxAnywhere.num() >= minter.peek() ? "<<< SEED COLLIDES" : "");
    }
    // The copy stays a loop, so its header phis get fresh names, defined below.
    if (!cloneLoopRegion(cfg, lc, CloneHeader::FreshPhis, ".us", minter, "Unswitch"))
        return decline("cloneBodyRegionCopy refused the region");
    auto& blockMap   = lc.blockMap;
    auto& irClone    = lc.irClone;
    BasicBlock* cloneHdr   = lc.cloneHeader;
    BasicBlock* cloneLatch = lc.cloneLatch;
    BasicBlock* cloneGuard = blockMap[C.guard];
    if (!cloneHdr || !cloneLatch || !cloneGuard)
        return decline("clone is missing its header, latch or guard");

    // The dispatch block: evaluate the invariant guard ONCE and pick a loop (loop_copy.h).
    const LoopDispatch D = makeLoopDispatch(cfg, lc, "unswitch.dispatch", "unswitch.ph",
                                            "unswitch.ph.us", "Unswitch");
    // Rematerialize any operand that is only VALUE-invariant: a constant defined inside the
    // loop cannot be referenced here, because its def does not dominate the dispatch.
    auto materialize = [&](VReg v, const Instruction* cdef) -> VReg {
        if (!cdef) return v;
        VReg fresh = minter.mintLike(cdef->rd);
        Instruction m = *cdef;
        m.rd = fresh;
        D.dispatch->instructions.push_back(m);
        CFG_DEBUG_PRINT("Unswitch", "%s: MINT v%d <- remat of v%d (%s) into dispatch\n",
                        fname, (int)fresh.num(), (int)cdef->rd.num(), renderInstr(*cdef).c_str());
        return fresh;
    };
    Instruction dispatchCmp = C.cmp;
    dispatchCmp.rs1 = materialize(C.cmp.rs1, C.rs1Const);
    dispatchCmp.rs2 = materialize(C.cmp.rs2, C.rs2Const);
    D.dispatch->instructions.push_back(dispatchCmp);
    Instruction jcc{C.jccOp};
    jcc.targetBlock = D.origPh;                // condition holds -> the ORIGINAL loop
    D.dispatch->instructions.push_back(jcc);
    D.dispatch->instructions.push_back(Instr::jmp(D.clonePh));

    // Each copy's guard folds to the arm its side of the test always takes.
    //
    // The ORIGINAL always folds: the dispatch reaches it only when the hoisted predicate
    // holds, and for both candidate kinds that settles this guard. The CLONE folds only for
    // a plain unswitch -- see UnswitchCandidate::foldClone for why a bounds-check clone keeps its
    // check instead.
    foldGuardToJump(cfg, C.guard->irBlock, C.takenArm);
    if (C.foldClone) {
        auto fa = irClone.find(fallArm);
        foldGuardToJump(cfg, cloneGuard, fa == irClone.end() ? fallArm : fa->second);
    }
    // EVERY OTHER TEST OF THE SAME CONDITION folds too. The dispatch settles the predicate for
    // the whole copy, not for one block: two inlined accessors that each test one
    // `is_inline(sa)` leave two guards on one value, and folding only the chosen one spends a
    // second unswitch (and a second clone) on a question already answered. LLVM's
    // SimpleLoopUnswitch replaces every use of the invariant condition in each copy for the
    // same reason. Plain unswitch only: a bounds check hoists a synthesized predicate, which
    // settles nothing else in the loop.
    // The sibling guards were collected before any surgery (UnswitchCandidate::siblings).
    for (const SiblingGuard& s : C.siblings) {
        auto mapped = [&](BasicBlock* b) {
            auto it = irClone.find(b);
            return it == irClone.end() ? b : it->second;
        };
        // The original loop runs where the condition HOLDS: a same-sense test takes its Jcc,
        // an inverted one falls through. The clone is the opposite.
        BasicBlock* cloneB = blockMap[s.block];
        foldGuardToJump(cfg, s.block->irBlock, s.sameSense ? s.taken : s.fall);
        if (cloneB) foldGuardToJump(cfg, cloneB, mapped(s.sameSense ? s.fall : s.taken));
    }
    if (!C.siblings.empty())
        CFG_DEBUG_PRINT("Unswitch", "%s: folded %zu more guard(s) on the same condition\n",
                        fname, C.siblings.size());

    mergeLoopCopyExits(cfg, lc, minter, "Unswitch");
    finishLoopCopy(cfg, am, lc, minter, "Unswitch");
    return true;
}

// A BOUNDS CHECK that the loop's OWN bound already proves safe.
//
// `for 0..n : i { if (i >= len) fail; ... }` -- the guard's varying operand is this loop's
// counted IV and its other operand is loop-invariant, so the loop is check-free for its
// whole run exactly when `n <= len`. THAT predicate is invariant, which is what brings the
// shape within reach of an unswitch: hoist `n <= len` and the copy underneath it needs no
// check at all, while the other copy keeps the check it could not prove.
//
// This is LLVM's InductiveRangeCheckElimination expressed as a GUARD rather than as its
// `limit = smin(n, len)` plus three loop segments -- one dispatch and two copies instead,
// because the cloner and the exit-merge machinery for exactly that already exist here.
//
// ORDERING, and it is not incidental: `len` is typically `[ptr-8]`, loaded INSIDE the loop
// because the null guard pins it there. Until LICM hoists it, it does not dominate the
// dispatch and this declines. So the BCE slot must sit AFTER SsaMid::LICM, which is also
// after the null-pointer unswitch that unguards the load in the first place.
//
// DELIBERATELY NARROW. Every requirement below is soundness, not caution:
//   * the IV must be THIS loop's counted IV with init 0, step +1 and a `<` continue test,
//     so the values it takes are exactly [0, n) and the largest index is n-1.
//   * the guard must compare the IV PHI ITSELF, not a derived `i + k`. A derived index needs
//     `n + k <= len`, and `n + k` can wrap where `n` alone cannot.
//   * the polarity must be `CMP(iv, bound)` + `JB`, i.e. the Jcc goes to the IN-BOUNDS arm.
//     The original copy folds to `takenArm`, so a reversed guard would fold the fast copy
//     straight into the failure block. Other polarities decline rather than being negated.
//   * UNSIGNED throughout: the index is a size_t and the check is unsigned, and `n <= len`
//     only transfers to `i < len` under the same signedness.
//   * both synthesized operands must ALREADY dominate the loop. A non-empty
//     `boundRematChain` is exactly "the loop's bound does not", and UnswitchCandidate carries one
//     remat instruction per operand, so a chain declines instead of being half-emitted.
static bool rangeCheckGuard(CFG& cfg, LoopInfo* L, const Instruction& cmp, const Op jccOp,
                            const DefBlockMap& defBlk, const ConstDefIndex& constDefs,
                            Instruction& synthOut, Op& synthJccOut, const char*& whyOut) {
    if (jccOp != Op::X86_JB) { whyOut = "guard is not an unsigned-below in-bounds test"; return false; }
    if (cmp.op != Op::CMP_RR) { whyOut = "range check bound is not a register"; return false; }

    AffineIV iv;
    if (!analyzeAffineIV(cfg, L, iv, constDefs)) { whyOut = "loop has no canonical affine IV"; return false; }
    if (iv.step != 1) { whyOut = "IV step is not +1"; return false; }
    if (!iv.initIsConst || iv.initConst != 0) { whyOut = "IV does not start at 0"; return false; }
    if (iv.cmpKind != static_cast<int>(OrderedCmp::Lt)) { whyOut = "continue test is not `<`"; return false; }
    // rs1 being the IV phi is what makes rs1 the varying side and rs2 the bound, so no
    // separate invariance verdict on rs1 is needed -- this IS that verdict, and a stronger
    // one (a merely-invariant lhs would not give the [0,n) value set the proof rests on).
    if (cmp.rs1 != iv.ivPhiResult) { whyOut = "checked index is not the IV phi itself"; return false; }
    if (!iv.boundRematChain.empty()) { whyOut = "loop bound does not dominate the loop"; return false; }

    // THROUGH COPIES, not by def-location. LICM hoists the length to the preheader and the
    // loop then reads it through an in-loop `mov vN, vHoisted`, so the VALUE is invariant
    // while its NAME is defined inside the loop -- and a def-location test calls that variant.
    // The same mismatch analyzeAffineIV had for the latch compare. `resolveCopy` is the
    // exported helper for exactly this ("any pass reasoning about carried values before
    // CopyElim must see through the copies or it sees nothing"); it follows plain MOV/COPY
    // only, which is what interposes here, and a bound reached through anything else simply
    // fails the dominance test below rather than being assumed equal.
    const VReg bound = resolveCopy(L, cmp.rs2);
    auto bit = defBlk.find(bound);
    if (bit != defBlk.end() && blockInLoop(bit->second, L)) {
        whyOut = "the check's bound is computed inside the loop (not just copied there)";
        return false;
    }

    // `n <= len`, spelled so the Jcc is TAKEN on the safe side, because the dispatch routes
    // the taken edge to the copy whose guard folds to in-bounds.
    if (iv.boundIsConst) {
        synthOut = Instr::cmp_ri(bound, iv.boundConst);
    } else if (iv.boundReg != NO_REG) {
        synthOut = Instr::cmp_rr(bound, iv.boundReg);
    } else {
        whyOut = "loop bound is neither a register nor an immediate";
        return false;
    }
    synthJccOut = Op::X86_JAE;   // len >= n, unsigned
    whyOut = nullptr;
    return true;
}

size_t unswitchInvariantGuards(CFG& cfg, AnalysisManager& am) {
    static const bool on = kLoopUnswitch.asBool();
    if (!on) return 0;

    // LoopAnalysis is an Analysis<void>: it POPULATES `cfg.loops` rather than returning a
    // result, so the call is for its side effect and the loops are read off the CFG.
    am.getResult<LoopAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);     // idom chains, for decidedByDominator
    const char* fn = cfg.function ? cfg.function->name.c_str() : "?";
    size_t candidates = 0;

    // Built ONCE per function, not per query: the first version of this pass rescanned
    // every instruction of every loop block for each operand it tested.
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    const DefInstrMap defIns = buildDefInstrMap(cfg);
    const ConstDefIndex constDefs(cfg);
    std::optional<MentionIndex> skipMentions;   // skipPathRefusal's, built at its first question
    UnswitchCandidate chosen;

    for (const auto& Lp : cfg.loops) {
        const LoopInfo* L = Lp.get();
        // `blockId` (cfg.h) renders `label#id`, which is what makes this trace readable:
        // labels repeat -- a nested range-for has several `rangefor.body` blocks, and a block
        // is visited once per loop CONTAINING it, so one name legitimately appears as both a
        // candidate and a decline. The loop is named by its header for the same reason.
        //
        // Bound once because blockId returns by value and every line below wants it.
        const std::string hdr = blockId(L->header);
        for (CFGBlock* B : L->blocks) {
            if (!B->irBlock || B->successors.size() != 2) continue;
            // ONLY guards whose INNERMOST loop is this one. `L->blocks` includes every block
            // of every nested loop, so without this an inner loop's guard is offered as a
            // candidate for the outer loop as well -- cloning the outer loop to hoist a test
            // that belongs to the inner one. LLVM's collectUnswitchCandidates opens with the
            // same line (`if (LI.getLoopFor(BB) != &L) continue;`), and it is structural
            // rather than a tie-break: the innermost-wins preference below chooses among
            // LOOPS, which does not stop a guard being attributed to the wrong one.
            if (B->loop != L) continue;
            // A guard whose two arms leave the loop is the loop's own exit test, not an
            // internal branch to unswitch. Both arms must stay inside.
            // BOTH arms leaving makes this the loop's own exit test, never a guard.
            // ONE arm leaving is still a candidate, but only for a bounds check: the arm that
            // leaves is the failure path, which aborts rather than continuing, and the copy
            // that keeps the check is the only one that reaches it. A plain unswitch still
            // requires both arms inside -- it folds BOTH guards, so a folded exit edge would
            // rewrite where the loop leaves. The kind-specific half of this test is below,
            // once findGuardTail says which successor the Jcc actually takes.
            const bool in0 = L->contains(B->successors[0]);
            const bool in1 = L->contains(B->successors[1]);
            if (!in0 && !in1) {
                CFG_DEBUG_PRINT("Unswitch",
                                "%s: %s (loop %s) declined -- both arms leave the loop\n",
                                fn, blockId(B).c_str(), hdr.c_str());
                continue;
            }
            const Instruction* jcc = nullptr;
            const Instruction* cmp = nullptr;
            findGuardTail(B->irBlock, jcc, cmp);
            if (!jcc || !cmp) {
                CFG_DEBUG_PRINT("Unswitch",
                                "%s: %s (loop %s) declined -- no cmp+jcc tail\n",
                                fn, blockId(B).c_str(), hdr.c_str());
                continue;
            }
            if (!isFlagSettingCompare(cmp->op)) {
                CFG_DEBUG_PRINT("Unswitch",
                                "%s: %s (loop %s) declined -- not a compare\n",
                                fn, blockId(B).c_str(), hdr.c_str());
                continue;
            }
            const bool inv1 = guardOperandInvariant(cmp->rs1, L, defBlk, defIns, cfg.function);
            const bool inv2 = guardOperandInvariant(cmp->rs2, L, defBlk, defIns, cfg.function);
            // A varying operand is not automatically the end of it: the guard may still be a
            // BOUNDS CHECK whose safety follows from an invariant relation between the loop's
            // own bound and the check's (see rangeCheckGuard). That path hoists a SYNTHESIZED
            // predicate rather than this compare, so it is recorded differently below.
            Instruction synthCmp;
            Op synthJcc = Op::X86_JMP;
            bool isRangeCheck = false;
            if (!inv1 || !inv2) {
                static const bool bceOn = kBoundsCheckElim.asBool();
                const char* why = nullptr;
                if (bceOn && rangeCheckGuard(cfg, const_cast<LoopInfo*>(L), *cmp, jcc->op,
                                             defBlk, constDefs, synthCmp, synthJcc, why)) {
                    isRangeCheck = true;
                } else {
                    const Instruction* d = defInstrOf(defIns, inv1 ? cmp->rs2 : cmp->rs1);
                    CFG_DEBUG_PRINT("Unswitch",
                                    "%s: %s (loop %s) declined -- operand varies "
                                    "(rs1=%s rs2=%s) def=%s%s%s\n",
                                    fn, blockId(B).c_str(), hdr.c_str(),
                                    inv1 ? "inv" : "var", inv2 ? "inv" : "var",
                                    d ? renderInstr(*d).c_str() : "<none>",
                                    (bceOn && why) ? "; not a range check: " : "",
                                    (bceOn && why) ? why : "");
                    continue;
                }
            }
            // The arm rule, now that the kind is known. A plain unswitch folds both guards, so
            // both arms must stay in the loop; a bounds check folds only the proven copy, so it
            // needs the IN-BOUNDS arm (the Jcc target, which the original folds to) inside and
            // tolerates the failure arm leaving.
            {
                CFGBlock* takenBlk = B->successorFor(jcc->targetBlock);
                const bool takenInside = takenBlk && L->contains(takenBlk);
                const bool bothInside = in0 && in1;
                if (isRangeCheck ? !takenInside : !bothInside) {
                    CFG_DEBUG_PRINT("Unswitch",
                                    "%s: %s (loop %s) declined -- %s\n",
                                    fn, blockId(B).c_str(), hdr.c_str(),
                                    isRangeCheck ? "the in-bounds arm leaves the loop"
                                                 : "arm leaves the loop");
                    continue;
                }
            }
            // A loop that CONTAINS loops is unswitched only where gcc would hoist the guard: see
            // skipPathRefusal. Innermost loops -- where this pass's targets live (a null test
            // before a load, a bounds check) -- are unchanged. Measured shapes:
            // binary_search's key loop unswitched on the search loop's zero-trip
            // guard costs ~3% (the skipped iteration still does `acc += found`), and this pass's
            // own dispatch, found again in the outer loop, cloned all 19 blocks of it (both
            // arms enter a loop); omap's key loop unswitched on `root != null` pays (the skipped
            // iteration only advances the key).
            static const bool skipLoopSelect = kUnswitchSkipLoopSelect.asBool();
            if (skipLoopSelect && !L->children.empty()) {
                std::string what;
                if (const char* why = skipPathRefusal(L, B, cfg, skipMentions, what)) {
                    CFG_DEBUG_PRINT("Unswitch", "%s: %s (loop %s) declined -- %s%s%s\n",
                                    fn, blockId(B).c_str(), hdr.c_str(), why,
                                    what.empty() ? "" : ": ", what.c_str());
                    continue;
                }
            }
            // Bounds checks only: the copy that reaches here past a dominating dispatch on
            // the same synthesized predicate is the FALLBACK, where it is known false and so
            // can never be proven. A plain guard decided the same way is foldable instead,
            // which declining would forgo -- left to unswitch as before.
            // Measured: BCE offered the SAME predicate again on each fallback copy, five deep.
            static const bool skipDecided = kUnswitchSkipDecided.asBool();
            bool decidedTaken = false;
            if (skipDecided && isRangeCheck &&
                decidedByDominatingGuard(*cfg.function, L->header, synthCmp, synthJcc, defIns,
                                         decidedTaken)) {
                CFG_DEBUG_PRINT("Unswitch",
                                "%s: %s (loop %s) declined -- predicate decided by a "
                                "dominating branch\n",
                                fn, blockId(B).c_str(), hdr.c_str());
                continue;
            }
            ++candidates;
            CFG_DEBUG_PRINT("Unswitch",
                            "%s: CANDIDATE%s %s (loop %s) depth=%zu loopBlocks=%zu guard=%s%s%s\n",
                            fn, isRangeCheck ? "[bce]" : "", blockId(B).c_str(), hdr.c_str(),
                            L->depth(), L->blocks.size(), renderInstr(*cmp).c_str(),
                            isRangeCheck ? " hoisting " : "",
                            isRangeCheck ? renderInstr(synthCmp).c_str() : "");

            // RECORD ONLY -- the scan is still reading the CFG and the analyses it
            // borrowed, so the surgery runs after every loop is walked. One per
            // invocation, innermost wins; loop_unswitch.h carries why for both.
            if (!chosen.guard || L->depth() > chosen.loop->depth()) {
                chosen.loop = L;
                chosen.guard = B;
                chosen.takenArm = jcc->targetBlock;
                chosen.cmp = isRangeCheck ? synthCmp : *cmp;
                chosen.jccOp = isRangeCheck ? synthJcc : jcc->op;
                // A range check's synthesized operands are required to dominate the loop
                // already (rangeCheckGuard), so there is nothing to rematerialize -- and
                // rematerializing the ORIGINAL compare's operands would be wrong here,
                // since that compare is not the one being hoisted.
                chosen.rs1Const = isRangeCheck ? nullptr
                                               : inLoopConstDef(cmp->rs1, L, defBlk, defIns);
                chosen.rs2Const = isRangeCheck ? nullptr
                                               : inLoopConstDef(cmp->rs2, L, defBlk, defIns);
                chosen.foldClone = !isRangeCheck;
            }
        }
    }

    if (!chosen.guard) return 0;
    CFG_DEBUG_PRINT("Unswitch", "%s: %zu candidate(s); unswitching %s\n",
                    fn, candidates, blockId(chosen.guard).c_str());
    collectSiblingGuards(*cfg.function, chosen, defIns);
    return unswitchOne(cfg, am, chosen) ? 1 : 0;
}

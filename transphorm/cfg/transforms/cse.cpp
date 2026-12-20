#include <transphorm/cfg/transforms/cse.h>

#include <inphorm/instr_table.h>   // desc(op).mnemonic (decision trace)
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>   // CFG_PASS_TIME -- split CSE's own row three ways
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>   // renderInstr (decision-trace rendering)
#include <transphorm/phorm_flags.h>  // kSkipCseDom, kCseKillGlobal

#include <transphorm/cfg/analyses/available_exprs.h>
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>      // loopDepth (cross-loop-level reuse gate)
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>   // RegionalLivenessResult
#include <transphorm/cfg/analyses/register_pressure.h>   // computePressure (M9 shared model)
#include <transphorm/cfg/analyses/ssa_liveness.h>        // SsaLivenessAnalysis, regionalIfEnabled
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/reg_budget.h>                    // allocatableGprCount -- the allocator's k

#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <cstdint>


std::vector<DependencyRunner> CommonSubexprElimination::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
             CFG2_ANALYSIS_DEP(DominanceAnalysis),
             // loopDepth reads block->loop, which LoopAnalysis populates. Without
             // this every depth reads 0 and the cross-loop-level gate below is
             // silently inert rather than wrong -- the worst kind of no-op.
             CFG2_ANALYSIS_DEP(LoopAnalysis) };
}

// Peak GPR pressure across one loop's blocks, from the shared M9 model -- the
// SAME query LICM's store-promotion gate and hoist gate use, so CSE's answer to
// "does this loop have a register to spare" is the one the allocator will see.
//
// Why the REGION and not the candidate: three predicates that looked only at the
// candidate (op cheapness, loop depth, operand liveness) all failed to separate
// matmul's `tiled` from `tiled_unroll4`, which decline an IMUL_RR at the same
// depths with the same operands live and get -4.94% vs +16.92% for it. What
// differs is what ELSE the inner loop is holding: tiled_unroll4's 4x-unrolled
// body carries 4 C values, 4 B values and `a` at once. That is a property of the
// region receiving the value, which is what this measures.
// Allocatable GPRs a loop may hold before one more pinned value costs a spill:
// the allocator's own k, less one for margin.
//
// This was a literal 14, explained as "16 - RSP - 1 margin". That arithmetic
// holds only under frame-pointer OMISSION -- in a framed compile RBP is reserved
// too, k is 14, and the constant silently became k exactly with no margin left.
// Two different quantities coinciding at one number, which is why nothing looked
// wrong. allocatableGprCount is the ABI tables' own answer and the same call the
// colorer is constructed with, so the margin now survives both frame policies.
// LICM's promotion gate reads it the same way; the two are asking the same
// question about the same machine.
static int cseGprBudget(const CFG& cfg) {
    const Function* fn = cfg.function;
    return static_cast<int>(allocatableGprCount(fn && fn->useRspAddressing)) - 1;
}

static int cseLoopPressureGpr(CFG& cfg, LoopInfo* loop, AnalysisManager& am) {
    if (!loop) return 0;
    auto live = am.getResult<SsaLivenessAnalysis>(cfg);
    if (!live) return 0;
    const RegionalLivenessResult* regional = live->regionalIfEnabled(cfg, am);
    PressurePolicy pol;
    pol.region = &loop->blocks;
    pol.addDefAtPoint = false;   // liveBefore-only, matching LICM's walk
    PressureResult pr = computePressure(cfg, cfg.function, live.get(), regional,
                                        PressureBudget{}, pol);
    return static_cast<int>(pr.peakGpr);
}

// LLVM MachineCSE's copy look-through (PerformTrivialCopyPropagation), and GCC's
// invariant classes (loop-invariant.cc invariant_expr_equal_p): two computations over
// COPIES of one value are one value. MachineCSE propagates a candidate's copies only
// when its lookup misses; our availability is precomputed, so this does it as a step
// before it: group candidates by their key with operands resolved through full-width
// copies, and rewrite operands only inside a group whose members' own keys differ. A
// blanket copy-prop is not the answer -- it lengthens sources' live ranges where nothing
// merges (measured on trunk: a parameter spill on the memmem-verify shape). SSA only.
//
// A CHEAP merge must also be local (LLVM MachineCSE::isProfitableToCSE heuristic #1: not
// when the def is outside the block or an immediate predecessor), and here, unlike there,
// must not span a call: LLVM's allocator splits a cheap value around a call and recomputes
// it, ours keeps it, so push_back's `n + 1` merged across `_grow` cost a callee-saved
// push/pop where the recompute was one lea.
static bool isCheapAsAMove(const Instruction& in) {
    switch (in.op) {
        case Op::ADD_RR: case Op::SUB_RR: case Op::AND_RR: case Op::OR_RR: case Op::XOR_RR:
        case Op::ADD_RI: case Op::SUB_RI: case Op::AND_RI: case Op::OR_RI: case Op::XOR_RI:
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI:
        case Op::LEA_R: case Op::MOVX_RR:
            return !in.isRdFP() && !in.isRsFP();
        default:
            return false;
    }
}

static bool callInRange(const CFGBlock* b, size_t from, size_t to) {
    const InstrVec& ins = b->irBlock->instructions;
    for (size_t i = from; i < to && i < ins.size(); ++i)
        if (InstrAccess::isFullClobberCall(ins[i].op)) return true;
    return false;
}

// Is a cheap merge of the member at (mBlk, mIdx) into the representative at (rBlk, rIdx)
// local and call-free? Every path between them is the straight line this scans.
static bool cheapMergeIsLocal(const CFGBlock* rBlk, size_t rIdx, const CFGBlock* mBlk,
                              size_t mIdx, const char*& why) {
    if (rBlk == mBlk) {
        why = "a call between them";
        return !callInRange(rBlk, rIdx + 1, mIdx);
    }
    if (mBlk->predecessors.size() != 1 || mBlk->predecessors[0] != rBlk) {
        why = "not in its block or its sole predecessor";
        return false;
    }
    why = "a call between them";
    return !callInRange(rBlk, rIdx + 1, rBlk->irBlock->instructions.size()) &&
           !callInRange(mBlk, 0, mIdx);
}

static size_t propagateCopiesThatEnableCse(CFG& cfg) {
    std::unordered_map<VReg, const Instruction*> defOf;
    for (auto& b : cfg.blocks) {
        if (!b->reachable || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (x64::isVirtualReg(d)) defOf[d] = &in;
        }
    }
    // The walk steps only through moves that ARE the same value (valueCopySource, the gate
    // copy-prop uses): a narrow, unset-width or class-changing move ends it.
    auto findDef = [&](VReg v) -> const Instruction* {
        auto it = defOf.find(v);
        return it == defOf.end() ? nullptr : it->second;
    };
    // Equal constants are one value too: an immediate load is not value-numbered itself
    // (exprKey: no compute to save), so `mov vA, 1 ; sub vB, vA, vN` and the same pair over
    // vC never keyed alike, and nothing computed from them merged either -- if-conversion
    // speculating two inlined copies of one arm into a block leaves exactly that. Each
    // (immediate, width) maps to the first vreg loading it, a token only: a member is
    // rewritten to its representative's own operands below, never to the token.
    std::map<std::pair<int64_t, uint8_t>, VReg> constToken;
    for (auto& [v, in] : defOf)
        if (in->op == Op::MOV_RI && !in->isRdFP()) {
            auto [it, fresh] = constToken.emplace(std::make_pair(in->imm, in->size), v);
            if (!fresh && v < it->second) it->second = v;   // the same token whatever the map order
        }
    auto origin = [&](VReg v) {
        if (!x64::isVirtualReg(v)) return v;
        const VReg o = InstrAccess::traceSsaCopyOrigin(*cfg.function, v, findDef);
        const Instruction* d = findDef(o);
        if (d && d->op == Op::MOV_RI && !d->isRdFP())
            return constToken.at(std::make_pair(d->imm, d->size));
        return o;
    };
    using Key = std::tuple<int, VReg, VReg, int64_t, int64_t, int, int, uint32_t>;
    struct Member { Instruction* in; CFGBlock* blk; size_t idx; Key raw; };
    std::map<Key, std::vector<Member>> groups;   // members in block, then index, order
    for (auto& b : cfg.blocks) {
        if (!b->reachable || !b->irBlock) continue;
        InstrVec& ins = b->irBlock->instructions;
        for (size_t idx = 0; idx < ins.size(); ++idx) {
            Instruction& in = ins[idx];
            Op op; VReg l, r; int64_t imm, disp; int8_t scale; uint8_t size; uint32_t flags;
            if (!AvailableExprsAnalysis::exprKey(in, *cfg.function, op, l, r, imm, disp, scale,
                                                 size, flags))
                continue;
            const Key raw{static_cast<int>(op), l, r, imm, disp, scale, size, flags};
            const Key res{static_cast<int>(op), origin(l), origin(r), imm, disp, scale, size, flags};
            groups[res].push_back({&in, b.get(), idx, raw});
        }
    }
    // A member is pointed at the REPRESENTATIVE's own operands, not at the copies' origin
    // (GCC's `eqto` representative). The walk below then merges it into the representative
    // and deletes it, so the borrowed operand use disappears again; pointing at the origin
    // instead kept the origin live beside the copies it was meant to replace -- uset's
    // `cap` spilled and was reloaded every probe iteration. Only members the representative
    // dominates are touched, so the merge is guaranteed rather than hoped for.
    size_t rewritten = 0;
    for (auto& [res, members] : groups) {
        if (members.size() < 2) continue;
        const Member& rep = members.front();
        VRegList repOps;
        InstrAccess::getUses(*rep.in, repOps);
        for (size_t k = 1; k < members.size(); ++k) {
            const Member& m = members[k];
            if (m.raw == rep.raw) continue;   // already the same expression
            if (m.blk != rep.blk && !DominanceAnalysis::dominates(rep.blk, m.blk)) continue;
            const char* why = "";
            if (isCheapAsAMove(*m.in) && !cheapMergeIsLocal(rep.blk, rep.idx, m.blk, m.idx, why)) {
                CFG_DEBUG_PRINT("CSE", "  copy look-through declined (cheap, %s): %s\n", why,
                                renderInstr(*m.in).c_str());
                continue;
            }
            VRegList mOps;
            InstrAccess::getUses(*m.in, mOps);
            if (mOps.size() != repOps.size())
                throw std::runtime_error("cse copy look-through: one key, " +
                                         std::to_string(mOps.size()) + " vs " +
                                         std::to_string(repOps.size()) + " operands at " +
                                         renderInstr(*m.in));
            CFG_DEBUG_PRINT("CSE", "  copy look-through: %s", renderInstr(*m.in).c_str());
            size_t slot = 0;
            InstrAccess::forEachUseSlot(*m.in, [&](VReg& u) { u = repOps[slot++]; });
            CFG_DEBUG_PRINT("CSE", " -> %s\n", renderInstr(*m.in).c_str());
            ++rewritten;
        }
    }
    return rewritten;
}

// One CSE run over a function: the def index and the staleness walk over the whole
// function, then each block's seeding and rewrite.
struct CseRun {
    CFG& cfg;
    AnalysisManager& am;
    AvailableExprsAnalysis& aea;
    const bool renameUses;
    const bool loopDepthGate;
    bool modified;
    std::unordered_map<VReg, VReg> renames{};   // eliminated def -> survivor (SSA only)
    // Per-loop peak GPR pressure, computed on demand and reused: the seeding
    // loop below runs once per block, and computePressure walks every point in
    // the region.
    std::unordered_map<LoopInfo*, int> loopPressure{};
    // exprId -> the one decline decision that applies to ALL of its reuse sites.
    std::unordered_map<size_t, bool> exprDecline{};
    size_t eliminated = 0;

    // Track which register holds each expression's value
    // Map: exprId -> register that holds the value
    std::unordered_map<size_t, VReg> exprToReg{};

    // Def-site of every vreg, so a cross-block reuse candidate can be
    // dominance-checked.
    //
    // THE PARENTHETICAL THAT USED TO SIT HERE -- "one def per vreg under SSA;
    // the IR CSE runs on is still in SSA form" -- IS FALSE FOR THE PRE-SSA RUN,
    // and `lastDefInBlock` below already says so in as many words. This pass runs
    // twice: `Pre::CSE`, before SSA construction, where a vreg is a variable and
    // is written from as many blocks as the program likes; and again in SSA form,
    // where the claim holds. `emplace` keeps the FIRST block in `cfg.blocks`
    // order, so for a multiply-defined vreg the recorded site is an arbitrary one
    // of them -- and a dominance test against an arbitrary def proves nothing.
    //
    // It silently passed in the worst way. `Pre::LoopRotation` duplicates a
    // multi-block loop condition into a guard REUSING THE SAME VREGS, so each arm
    // of an inlined diamond defines its temp in two places: once in the guard arm,
    // once in the loop arm. Reuse in the loop block then dominance-checked against
    // the LOOP's own def (block index lower, so recorded first), which trivially
    // dominates itself -- so CSE deleted the loop's computation and left the use
    // reading a register the GUARD only set on one arm. `string`'s `data()` is
    // exactly that shape (SSO arm vs heap arm), which made every `while` loop
    // calling `data()` on a by-value string read a null pointer at -O2 whenever
    // the string was short enough to be inline.
    std::unordered_map<VReg, CFGBlock*> defBlock{};
    // Vregs with defs in MORE THAN ONE block, which is possible only on the
    // pre-SSA run. `defBlock` cannot describe them, so they are refused rather
    // than checked against a def that may not be the reaching one. Conservative
    // by construction: under SSA this set stays empty and nothing changes.
    std::unordered_set<VReg> multiDefVreg{};
    // The defining OP of each vreg, so the decline trace can NAME the expression
    // it refused -- without it the trace prints a vreg number and the reader
    // cannot tell an imul from a lea, which is exactly the distinction the
    // decision turns on. Debug-only, so it is not built on an ordinary compile.
    // Stored by value rather than as an Instruction*, so nothing depends on the
    // instruction vectors staying put.
    const bool traceDecls = cfgDebugActive();
    std::unordered_map<VReg, Op> defOp{};
    // A cross-block reuse hands the using block ONE register for the expression,
    // which is sound only while that register still holds the expression's CURRENT
    // value there.
    //
    // Neither existing gate answers that. availIn is a property of the EXPRESSION
    // ("computed and not killed on every path"), and it stays true precisely
    // BECAUSE a second site recomputes the value after a kill -- it is doing its
    // job, it simply never promised a register. Dominance only asks whether the
    // recorded def dominates the use, and a def before a loop dominates everything
    // inside it.
    //
    // Loop rotation produces exactly that combination: the guard is a copy of the
    // loop test, so `items[i]`'s address is computed in the guard (runs ONCE,
    // dominates the body) and again in the rotated latch (runs per iteration).
    // Reusing the guard's register in the body made every iteration read iteration
    // 0's address -- a collect loop returned its first element N times. See
    // scripts/selftests/textdiff_selftest.phorm.
    //
    // WHAT MAKES THAT UNSOUND IS THE KILL, NOT THE SECOND COMPUTATION. An
    // expression recomputed somewhere else with no kill in between yields the SAME
    // value, so the recorded def's register is still correct and the reuse is fine.
    // The first version of this guard refused on the second computation alone and
    // so declined a large set of perfectly good reuses: matmul_tiled_unroll4 lost
    // 17.7% (81.3k -> 96.3us), which is the cost `cse-loop-depth-gate` already
    // records for declining a reuse in that kernel. The question is therefore
    // "could the expression have been killed between the def and here", and it is
    // asked below as a forward dataflow rather than approximated.
    const size_t numExprs = aea.expressions().size();
    std::vector<BitVector> blockKill = std::vector<BitVector>(cfg.numBlocks(), BitVector(numExprs));
    // Every expression some block kills (the OR of blockKill): one no block kills is stale
    // nowhere but where its def block kills it after the def, so it needs no walk (staleAt).
    BitVector killedAnywhere = BitVector(numExprs);
    // The recorded def's POSITION, not just its block. `blockKill` is the
    // classic TRANSP ("an operand is modified somewhere in this block"), and
    // seeding the walk below from it asks the wrong question about the def's own
    // block: a kill that sits BEFORE the def cannot make the def stale. gcse.cc
    // keeps these as two separate properties for exactly this reason --
    //
    //   TRANSP: operands are not modified in the block
    //   COMP:   computed at least once AND would hold the same value if the
    //           computation were moved to the END of the block
    //
    // -- and it is COMP that answers "does this value survive to the block
    // exit". COMP is a property of an OCCURRENCE (gcc tracks `avail_occr` per
    // insn), which is why the index is recorded here rather than reusing the
    // block-level `gen` bitmap: an expression computed twice in one block with a
    // kill between them has COMP set by the second computation while the FIRST
    // one -- the register actually recorded in `defBlock` -- is stale.
    std::unordered_map<VReg, int> defIdx{};
    // Per block: vreg -> the LAST index in that block defining it. `defIdx` above
    // cannot serve: it is `emplace`, so it keeps the FIRST def and is global, while
    // the question below is "is there a def LATER THAN a given index, in THIS
    // block". Assignment (not emplace) keeps the last, and nothing here assumes one
    // def per vreg -- CSE also runs before SSA construction.
    std::vector<std::unordered_map<VReg, int>> lastDefInBlock =
        std::vector<std::unordered_map<VReg, int>>(cfg.numBlocks());
    // Per block: the index of its last call (-1 for none), the only instruction there that can
    // kill an expression in exprsKilledByCall.
    std::vector<int> lastCallInBlock = std::vector<int>(cfg.numBlocks(), -1);

    void indexDefs() {
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable) continue;
            BitVector gen(numExprs);
            aea.computeGenKill(*blk, gen, blockKill[blk->id], numExprs);
            killedAnywhere |= blockKill[blk->id];
            int idx = 0;
            for (const Instruction& in : blk->irBlock->instructions) {
                if (isCallOp(in.op)) lastCallInBlock[blk->id] = idx;
                VReg d = InstrAccess::getDef(in);
                if (d != NO_REG) {
                    lastDefInBlock[blk->id][d] = idx;
                    {
                        auto ins = defBlock.emplace(d, blk.get());
                        if (!ins.second && ins.first->second != blk.get())
                            multiDefVreg.insert(d);
                    }
                    defIdx.emplace(d, idx);
                    if (traceDecls) defOp.emplace(d, in.op);
                }
                // An ASM_BLOCK writes a SET of physregs (out() plus clobber()) and has no getDef, so
                // without this it never enters the index and `killedAfter` below never even ASKS
                // killsExpr about it -- an expression over one of those physregs then survives the
                // block and gets reused. lastDefInBlock ONLY (not defBlock/defIdx): this is the
                // "who could kill it" index, whereas those record where a reusable value is defined,
                // and an asm-written physreg is not a CSE-able definition of anything.
                //
                // E.g. `#asm out(dl, r)` marshalled as `movx rd, dl`, CSE'd across a second copy of
                // the same block, would make two calls to the same class-membership predicate
                // share one answer. See killsExpr in available_exprs.cpp, which renders the verdict.
                if (in.op == Op::ASM_BLOCK) {
                    InstrAccess::asmWrittenRegs(in, *cfg.function).forEach([&](VReg r) {
                        lastDefInBlock[blk->id][r] = idx;
                    });
                }
                ++idx;
            }
        }
    }

    // Does anything AFTER `fromIdx` in `blk` kill `exprId`? That is COMP for the
    // occurrence at `fromIdx` -- computed directly rather than approximated by
    // the block's kill bit. The kill RULE is `aea.killsExpr`, never a local copy:
    // the header on computeGenKill spells out why a second answer here would
    // drift from the block sets.
    // ANSWERED, NOT SEARCHED. Scanning the block from the def to its end was
    // O(available-expressions x block length): killsExpr says yes only when the
    // instruction defines one of the expression's two operands, so all but at most
    // two instructions in that scan could only ever say no. On a 4,310-line
    // straight-line function -- one block of ~4,300 instructions, thousands of
    // available expressions each with a recorded def -- that is millions of calls,
    // and it was 657 ms of the 1,231 ms the two CSE runs cost there (measured by
    // splitting CSE's row into Avail/Seed/rewrite: the DATAFLOW is 32 ms, 2.6%,
    // so this seeding was the pass).
    //
    // The last index defining either operand is the only instruction in the block
    // that can kill the expression, so compare THAT to fromIdx. killsExpr still
    // renders the verdict on the candidate -- the note on computeGenKill is about
    // never growing a second kill rule, and this narrows who is asked rather than
    // deciding anything itself.
    bool killedAfter(CFGBlock* blk, int fromIdx, size_t exprId) {
        if (exprId >= aea.expressions().size()) return true;   // as killsExpr does
        const Expression& e = aea.expressions()[exprId];
        const auto& lastDef = lastDefInBlock[blk->id];
        int cand = -1;
        for (VReg v : { e.leftOperand, e.rightOperand }) {
            if (v == NO_REG) continue;
            auto it = lastDef.find(v);
            if (it != lastDef.end() && it->second > cand) cand = it->second;
        }
        // A call kills the exprsKilledByCall set; the block's last call is the only one that can.
        if (lastCallInBlock[blk->id] > cand && aea.killsExpr(
                blk->irBlock->instructions[static_cast<size_t>(lastCallInBlock[blk->id])], exprId))
            cand = lastCallInBlock[blk->id];
        if (cand <= fromIdx) return false;
        return aea.killsExpr(blk->irBlock->instructions[cand], exprId);
    }

    // Blocks reachable from the recorded def along SOME path that kills the
    // expression before arriving -- i.e. where that def's register may hold a
    // stale value. Forward, and a plain OR-lattice: a block is stale if any one
    // path into it is, because CSE has to be right on every path.
    //
    //     staleOut[b] = staleIn[b] || kill[b]        staleIn[s] = OR over preds
    //
    // seeded at the def block, whose own kill counts: block granularity cannot
    // tell whether that kill sits before or after the def, and guessing the
    // favourable order would be unsound. Erring the other way only refuses a
    // reuse, which costs an instruction.
    //
    // The loop-rotation case falls out of the back edge exactly as it should: the
    // guard's def reaches the body clean on the first iteration, the latch then
    // kills the expression, and the back edge carries stale into the body -- so
    // the body is refused, while a straight-line second computation with nothing
    // killed in between keeps its reuse.
    //
    // Memoized per OCCURRENCE -- (expression, block, index within it), because
    // defOut below is a question about where the def sits, not just which block
    // it is in. Bounded by the number of distinct expressions, so the walk runs
    // a handful of times, not once per candidate.
    //
    // WITHIN THE DEF'S DOMINATOR SUBTREE for a block the def block strictly dominates:
    // the def block is a barrier, so what reaches B is the path since D was last left,
    // and each block on such a path is dominated by D (else a path from the entry
    // reaches it avoiding D and goes on to B). Asked of D itself the path can leave
    // the subtree (out of a loop body to its header and back), so that walk is the
    // whole function's. The walk's cost is what it visits (a stamp per block, not
    // arrays the function's size): open_with's 874 walks were 174 ms, 2026-11-19.
    struct StaleKey {
        size_t exprId;
        size_t blockId;
        int    defAt;
        bool   within;
        bool operator<(const StaleKey& o) const {
            if (exprId != o.exprId)   return exprId < o.exprId;
            if (blockId != o.blockId) return blockId < o.blockId;
            if (defAt != o.defAt)     return defAt < o.defAt;
            return within < o.within;
        }
    };
    std::map<StaleKey, std::unordered_set<size_t>> staleReach{};
    std::vector<uint32_t> walkStamp{};   // a block's last walk; its staleIn in walkStale
    std::vector<char> walkStale{};
    uint32_t walkEpoch = 0;
    // Whether some path from the def at (defBlk, defAt) to `block` kills the expression.
    bool staleAt(size_t exprId, CFGBlock* defBlk, int defAt, CFGBlock* block) {
        // No block kills it (the def block's kill after the def is a block kill too), so no
        // path carries a kill
        if (!killedAnywhere.test(exprId)) return false;
        const bool within = block != defBlk && DominanceAnalysis::dominates(defBlk, block);
        const StaleKey key{ exprId, defBlk->id, defAt, within };
        auto memo = staleReach.find(key);
        if (memo != staleReach.end()) return memo->second.count(block->id) != 0;
        CFG_PASS_TIME("CSE::Seed.StaleWalk");
        CFG_PASS_COUNT("CSE::Seed.StaleWalks(1ms=1)", 1);
        if (walkStamp.size() < cfg.numBlocks()) {
            walkStamp.assign(cfg.numBlocks(), 0);
            walkStale.assign(cfg.numBlocks(), 0);
        }
        const uint32_t epoch = ++walkEpoch;
        std::vector<CFGBlock*> work;
        std::vector<size_t> touched;
        auto visit = [&](CFGBlock* b, char v) {
            if (within && !DominanceAnalysis::dominates(defBlk, b)) return;
            // Monotone: re-enqueue only on the false -> true transition, so each
            // block is processed at most twice.
            if (walkStamp[b->id] != epoch) {
                walkStamp[b->id] = epoch;
                walkStale[b->id] = v;
                touched.push_back(b->id);
                work.push_back(b);
            } else if (v && !walkStale[b->id]) {
                walkStale[b->id] = 1;
                work.push_back(b);
            }
        };
        CFG_PASS_COUNT("CSE::Seed.StaleWalksWithin(1ms=1)", within ? 1 : 0);
        // COMP for THIS occurrence, not the block's TRANSP bit. A kill sitting
        // BEFORE the def cannot make the def stale, and `binary_search` is
        // entirely that case: its inner loop computes the index (`mid`, and the
        // surviving self-widen of `k`) and only then loads through it, so the
        // block kills the address expressions while the loaded value is
        // perfectly fresh at the block exit. Seeding from the block bit refused
        // the reuse and cost the loop a second load AND a second address chain
        // -- four memory touches an iteration where clang has one.
        //
        // `defAt < 0` means the caller had no recorded index; fall back to the
        // old block-granularity answer, which is the conservative one.
        const char defOut = (defAt >= 0)
            ? (killedAfter(defBlk, defAt, exprId) ? 1 : 0)
            : (blockKill[defBlk->id].test(exprId) ? 1 : 0);
        for (CFGBlock* s : defBlk->successors) visit(s, defOut);
        while (!work.empty()) {
            CFGBlock* b = work.back();
            work.pop_back();
            // THE DEF BLOCK IS A BARRIER, and this is the whole discrimination.
            // Control passing through it RE-EXECUTES the def, so everything
            // downstream holds the fresh value again no matter how stale the path
            // into it was -- its outgoing state is its own kill bit, never its
            // staleIn.
            //
            // A def INSIDE the loop that dominates the use therefore stays
            // reusable: the back edge kills the expression, but every path that
            // carries the kill back to the use runs through the def again on the
            // way. A rotated guard's def sits OUTSIDE the loop and the back edge
            // does not re-enter it, so its staleness survives and the reuse is
            // refused. Without the barrier both look identical and matmul pays
            // 17.7% for a reuse that was always sound.
            const char out = (b == defBlk)
                ? defOut
                : ((walkStale[b->id] || blockKill[b->id].test(exprId)) ? 1 : 0);
            for (CFGBlock* s : b->successors) visit(s, out);
        }
        CFG_PASS_COUNT("CSE::Seed.StaleVisits(1ms=1)", touched.size());
        std::unordered_set<size_t> stale;
        for (size_t id : touched)
            if (walkStale[id]) stale.insert(id);
        return staleReach.emplace(key, std::move(stale)).first->second.count(block->id) != 0;
    }

    // Track locally available expressions
    std::unordered_map<size_t, VReg> localExprToReg{};

    void seedBlock(CFGBlock* block) {
        localExprToReg.clear();
        // Initialize from what's available at entry. availIn (a MUST/intersection
        // analysis) proves the expression's VALUE is available here — computed on
        // every path — but the cross-block register holding it (exprToReg, last-
        // writer-wins in RPO) is only reusable if its def DOMINATES this block.
        // An expression available at a merge can have several distinct, mutually-
        // non-dominating defs (one per incoming path) with no phi to join them;
        // reusing any single one is unsound on the paths the others took. Concrete
        // miscompile (scripts/repro/cse_diamond.phorm, exercised by the
        // "CSE Exec: diamond ..." test): both arms of an `if` freshly compute
        // `a+b` into distinct temps and a merge block recomputes it — without this
        // gate CSE replaces the merge's `a+b` with a COPY of one arm's temp, which
        // is undefined on the other arm's path (returns 59 instead of 63).
        // `SKIP_CSE_DOM` removes the gate to demonstrate it (debug only). Refuse
        // the non-dominating reuse: the recompute stays (correct, at worst
        // redundant; the dominating-phi optimisation is out of scope).
        // SEED ONLY WHAT THIS BLOCK COMPUTES, not the whole available set.
        //
        // Seeding every expression in the function at every block is O(blocks x
        // expressions), and seeding the AVAILABLE set grows with program length
        // just as `expressions` does (measured on generated programs of growing length). The
        // set that matters is neither: it is the expressions THIS BLOCK'S OWN
        // INSTRUCTIONS COMPUTE, because `localExprToReg` is only ever read by
        // exprId at a candidate instruction below. Anything seeded that the block
        // never computes cannot be observed (the kill sweep does not ITERATE the
        // map). So this is O(instructions) and exactly semantics-preserving.
        //
        // NOT resolved lazily at the use site, which would be the obvious
        // alternative: these gates read `exprToReg` AS IT STANDS AT BLOCK ENTRY, and
        // that map mutates during the block (in-block computations add to it, the
        // kill sweep removes from it). Deferring the gate to the use site would
        // quietly evaluate it against different state.
        std::vector<size_t> seedIds;
        {
            CFG_PASS_TIME("CSE::SeedScan");
            const auto& instrs = block->irBlock->instructions;
            seedIds.reserve(instrs.size());
            for (const Instruction& in : instrs) {
                Op kOp; VReg kL, kR; int64_t kImm, kDisp; int8_t kScale;
                uint8_t kSize; uint32_t kFlags;
                if (!AvailableExprsAnalysis::exprKey(in, *cfg.function, kOp, kL, kR, kImm, kDisp,
                                                    kScale, kSize, kFlags))
                    continue;
                const Expression* e = aea.findExpression(kOp, kL, kR, kImm, kDisp,
                                                         kScale, kSize, kFlags);
                if (e && block->availIn.test(e->exprId)) seedIds.push_back(e->exprId);
            }
            std::sort(seedIds.begin(), seedIds.end());
            seedIds.erase(std::unique(seedIds.begin(), seedIds.end()), seedIds.end());
        }
        { CFG_PASS_TIME("CSE::Seed");
        CFG_PASS_COUNT("CSE::Seed.Ids(1ms=1)", seedIds.size());
        for (size_t i : seedIds) {
            {
                auto it = exprToReg.find(i);
                if (it != exprToReg.end()) {
                    // SKIP_CSE_DOM bypasses the dominance gate to demonstrate
                    // the latent miscompile it guards (debug only).
                    static const bool skipDom = kSkipCseDom.asBool();
                    auto db = defBlock.find(it->second);
                    // CROSS-LOOP-LEVEL reuse (kCseLoopDepthGate). Seeding an
                    // expression whose def is in a SHALLOWER loop means every
                    // reuse in this block keeps that value live across this
                    // (deeper, hotter) loop. The recompute saved is one
                    // instruction; the register held is one the inner loop may
                    // not have. Decline and let the recompute stand.
                    const bool crossLoopDeeper =
                        loopDepthGate && db != defBlock.end() &&
                        LoopAnalysis::loopDepth(block) >
                            LoopAnalysis::loopDepth(db->second);
                    // ...and only when declining would ACTUALLY FIX the loop.
                    //
                    // Recompute frees exactly ONE register -- the one the reuse
                    // would have pinned across the loop. So it helps only when
                    // one register is precisely what the loop is missing. Over
                    // budget by more than that, you pay the recompute AND still
                    // spill, which is strictly worse than keeping the CSE.
                    //
                    // Measured, and it is why "no headroom" was the wrong rule:
                    // matmul's two kernels decline the SAME IMUL_RR at the SAME
                    // depths with the SAME operands live, and differ only here --
                    //   tiled          loop pressure 15/14   declining -4.94%
                    //   tiled_unroll4  loop pressure 18/14   declining +16.92%
                    // The LESS pressured loop is the one recompute rescues. A
                    // plain over-budget test declines both and takes the 16.92%.
                    //
                    // Memoized per loop: computePressure walks every point in the
                    // region, and the seeding loop runs once per block.
                    // ONE DECISION PER EXPRESSION, not per seed site. An
                    // expression is typically reused in several blocks at
                    // different pressures, and declining SOME of them is the
                    // worst outcome available: the register stays pinned for the
                    // sites that still reuse it, and the declined site pays a
                    // recompute for nothing. Measured -- tiled_unroll4 seeds
                    // expr8 into b22 (18), b24 (18) and b25 (15); allowing the
                    // first two and declining the third cost +17.9%. Decide on
                    // first encounter (RPO order, so deterministic) and hold.
                    bool noHeadroom = false;
                    if (crossLoopDeeper) {
                        auto ed = exprDecline.find(i);
                        if (ed != exprDecline.end()) {
                            noHeadroom = ed->second;
                        } else {
                        LoopInfo* L = block->loop;
                        auto pit = loopPressure.find(L);
                        if (pit == loopPressure.end()) {
                            CFG_PASS_TIME("CSE::Seed.LoopPressure");
                            pit = loopPressure.emplace(
                                      L, cseLoopPressureGpr(cfg, L, am)).first;
                        }
                        // Over budget (the reuse's +1 does not fit) AND freeing
                        // that one register is enough to get back inside it.
                        const int p = pit->second;
                        const int budget = cseGprBudget(cfg);
                        noHeadroom = (p + 1 > budget) &&
                                     (p - 1 <= budget);
                        CFG_DEBUG_PRINT("CSE",
                            "  cross-loop seed expr%zu into %s: loop pressure "
                            "%d/%d -> %s\n", i, blockId(block).c_str(), p, budget,
                            noHeadroom ? "DECLINE (one register short)"
                                       : (p + 1 > budget
                                              ? "allow (over by more than one)"
                                              : "allow (headroom)"));
                        exprDecline.emplace(i, noHeadroom);
                        }
                    }
                    if (crossLoopDeeper && noHeadroom) {
                        auto dop = defOp.find(it->second);
                        CFG_DEBUG_PRINT("CSE",
                            "  decline cross-loop-level reuse: expr%zu reg v%d "
                            "op=%s (def %s depth %zu) into %s depth %zu\n",
                            i, static_cast<int>(it->second.num()),
                            dop != defOp.end() ? desc(dop->second).mnemonic : "?",
                            blockId(db->second).c_str(),
                            LoopAnalysis::loopDepth(db->second),
                            blockId(block).c_str(), LoopAnalysis::loopDepth(block));
                    } else if (multiDefVreg.count(it->second)) {
                        // Defined in several blocks, so `db` is an arbitrary one of
                        // them and dominating it says nothing about the def that
                        // actually reaches here. Refuse; see multiDefVreg.
                        CFG_DEBUG_PRINT("CSE",
                            "  refuse multi-def reuse: expr%zu reg v%d is defined "
                            "in more than one block, so no single def site can be "
                            "dominance-checked for the use in %s\n",
                            i, static_cast<int>(it->second.num()), blockId(block).c_str());
                    } else if (!skipDom &&
                               !(db != defBlock.end() &&
                                 DominanceAnalysis::dominates(db->second, block))) {
                        // Refused whatever the stale walk would say, so asked before it:
                        // the walk is a pass over the CFG a (expression, def), the
                        // function's size a seed (open_with: 1,070 walks of 3,484
                        // blocks, 173 ms, 2026-11-19).
                        CFG_DEBUG_PRINT("CSE",
                            "  refuse non-dominating reuse: expr%zu reg v%d "
                            "(def %s) does not dominate %s\n",
                            i, static_cast<int>(it->second.num()),
                            db != defBlock.end() ? blockId(db->second).c_str() : "<no def block>",
                            blockId(block).c_str());
                    } else if (const int defAt = (db != defBlock.end() &&
                                                  defIdx.count(it->second))
                                                     ? defIdx[it->second] : -1;
                               db != defBlock.end() && staleAt(i, db->second, defAt, block)) {
                        // Some path from the recorded def to here kills the
                        // expression, so that def's register may hold a value from
                        // an earlier iteration or an earlier path. Availability
                        // stays true across such a kill because another site
                        // recomputes it -- into a different register. See above.
                        // SAY WHERE THE DEF SAT AND WHICH RULE ANSWERED. The
                        // verdict now depends on the def's INDEX, not just its
                        // block, so "kills it" alone cannot be checked against
                        // the IR: a reader needs to know whether the kill was
                        // found after the def (`comp`), or whether no index was
                        // recorded and this fell back to the block bit
                        // (`transp`, the conservative answer).
                        CFG_DEBUG_PRINT("CSE",
                            "  refuse stale-since-def reuse: expr%zu reg v%d "
                            "(def %s[%d], rule=%s) -- a path from there to %s "
                            "kills it, so that register may be an earlier value\n",
                            i, static_cast<int>(it->second.num()), blockId(db->second).c_str(),
                            defAt, defAt >= 0 ? "comp" : "transp/no-index",
                            blockId(block).c_str());
                    } else {
                        // RESCUED reuses are the point of the occurrence-level
                        // rule, and they are invisible otherwise: the refusal
                        // above simply stops printing. Name the ones the block
                        // bit would have refused so the change has a positive
                        // signal, not just an absent negative.
                        if (db != defBlock.end() && defAt >= 0 &&
                            blockKill[db->second->id].test(i))
                            CFG_DEBUG_PRINT("CSE",
                                "  rescued reuse: expr%zu reg v%d (def %s[%d]) "
                                "into %s -- block kills it, but not after the "
                                "def\n",
                                i, static_cast<int>(it->second.num()), blockId(db->second).c_str(),
                                defAt, blockId(block).c_str());
                        localExprToReg[i] = it->second;
                    }
                }
            }
        }
        }   // CSE::Seed
    }

    void rewriteBlock(CFGBlock* block) {
        // Process each instruction
        auto& instructions = block->irBlock->instructions;
        for (size_t i = 0; i < instructions.size(); ++i) {
            Instruction& instr = instructions[i];

            {
                // Value-number any PURE op of arity 0/1/2 (binary ADD_RR, unary
                // CVTSI2SD, nullary-reg LEA `[disp]`) via the shared key. The
                // extra guard here (CSE only INTO a virtual reg, never a physical
                // GPR slot) is CSE-specific and stays out of exprKey.
                Op keyOp; VReg keyL, keyR; int64_t keyImm, keyDisp; int8_t keyScale;
                uint8_t keySize; uint32_t keyFlags;
                VReg def = InstrAccess::getDef(instr);
                if (AvailableExprsAnalysis::exprKey(instr, *cfg.function, keyOp, keyL, keyR, keyImm,
                                                    keyDisp, keyScale, keySize, keyFlags) &&
                    (def == NO_REG || x64::isVirtualReg(def))) {
                    {
                        const Expression* expr =
                            aea.findExpression(keyOp, keyL, keyR, keyImm, keyDisp,
                                               keyScale, keySize, keyFlags);

                        if (expr) {
                            auto dbgIt = localExprToReg.find(expr->exprId);
                            const bool dbgReuse =
                                dbgIt != localExprToReg.end() && dbgIt->second != def;
                            // NAME THE SOURCE AND ITS DEF BLOCK, not just "REUSE".
                            // "REUSE (redundant)" alone says an expression was
                            // eliminated but not WHAT it now reads or WHERE that
                            // came from -- and those are the two facts that decide
                            // whether the reuse is sound. Reconstructing them cost a
                            // day: a loop body's `i*3` was rewritten to a copy
                            // computed in a rotation GUARD (runs once), so the body
                            // re-read iteration 0's address forever. On the line
                            // below that reads `src=v215 (def while.guard1#37)`
                            // against a use in `while.body`, which is the bug on
                            // sight.
                            std::string dbgSrc;
                            if (dbgReuse) {
                                auto sb = defBlock.find(dbgIt->second);
                                dbgSrc = "  src=v" + std::to_string(static_cast<int>(dbgIt->second.num())) +
                                         " (def " +
                                         (sb != defBlock.end() ? blockId(sb->second)
                                                               : std::string("?")) +
                                         ")";
                            }
                            CFG_DEBUG_PRINT("CSE",
                                "  cand %s def=v%d expr%zu size=%u flags=0x%x -> %s%s  [in %s]\n",
                                renderInstr(instr).c_str(), static_cast<int>(def.num()), expr->exprId,
                                (unsigned)expr->size, (unsigned)expr->flags,
                                dbgReuse ? "REUSE (redundant)" : "first-here (record)",
                                dbgSrc.c_str(), blockId(block).c_str());
                            auto it = localExprToReg.find(expr->exprId);
                            // Both rewrites below drop the instruction's flags, so one whose
                            // flags are read stays, and the earlier register stays the holder.
                            if (it != localExprToReg.end() && it->second != def &&
                                flagsReadAfter(*block, i, *cfg.function)) {
                                CFG_DEBUG_PRINT("CSE", "  keep %s: its flags are read after it\n",
                                                renderInstr(instr).c_str());
                            } else if (it != localExprToReg.end() && it->second != def && renameUses) {
                                // SSA: the computation goes, its uses read the survivor.
                                renames[def] = it->second;
                                instr = Instr::nop();
                                modified = true;
                                ++eliminated;
                            } else if (it != localExprToReg.end() && it->second != def) {
                                // Expression available in a different register -- replace with COPY
                                VReg srcReg = it->second;
                                // The COPY's source is now the PREVIOUS result of
                                // this expression -- the SAME register file as the
                                // def, which both registers carry (for a cross-class
                                // op, CVTSI2SD reads a GPR and writes an XMM, the
                                // rewritten rs1 is the earlier XMM result).
                                const bool defFP = instr.isRdFP();
                                // A CSE'd frame-slot LEA becomes a plain COPY of the
                                // already-resolved base register: it must NOT carry
                                // its slot address, or FrameFinalize sees the flag on
                                // a non-memory op and aborts (slot kind 'Invalid').
                                dropMemOperand(instr);
                                instr.op = Op::COPY;
                                instr.rd = def;
                                instr.rs1 = srcReg;
                                instr.rs2 = NO_REG;
                                instr.imm = 0;   // clear the folded-away imm (SHL_RI count, ...)
                                // A GPR copy moves the whole register: the replaced op's width
                                // was ITS operand's (a `movzx v23, v16` is size 1), and kept on
                                // the COPY it moved one byte, leaving the rest of the register
                                // whatever it held (`mov cl, bl` for an int argument). An XMM
                                // copy keeps its size, which picks the move.
                                if (!defFP) {
                                    instr.size = 8;
                                    instr.clearFlag(FLAG_SIGNED);
                                }
                                modified = true;
                                ++eliminated;

                                // The new def is local to this block, so
                                // record it in localExprToReg so further
                                // CSE within the block can reuse it. Do
                                // NOT promote it to the cross-block
                                // exprToReg map: that map is the canonical
                                // "what reg holds expr X at block entry,"
                                // and it must reflect a reg whose def
                                // dominates every successor block where
                                // availIn[X] is set. The previous reg
                                // (`srcReg`) already satisfies that —
                                // we're copying its value here, not
                                // producing a new globally-available one.
                                // Overwriting with the local `def` causes
                                // the next block to look up the
                                // expression and get a vreg defined only
                                // along the branch this CSE happened in,
                                // emitting a COPY from an unavailable
                                // source (manifested as compute() in the
                                // CSE-Exec branch test returning 29
                                // instead of 33 — the if.end path's
                                // dup2=a+b got COPY'd from the if.then's
                                // dup vreg, which has no def on the
                                // entry→if.end edge).
                                localExprToReg[expr->exprId] = def;
                            } else {
                                // First computation in this block — record
                                // it both locally and globally. This def
                                // dominates by virtue of being the first
                                // hit in availIn-driven dataflow order.
                                localExprToReg[expr->exprId] = def;
                                exprToReg[expr->exprId] = def;
                            }
                        }
                    }
                }
            }

            // Kill expressions whose operands are redefined.
            //
            // ASK ONLY WHERE THE ANSWER CAN BE YES. Walking the ENTIRE
            // localExprToReg map at every defining instruction, testing
            // `left == def || right == def`, would cost O(instructions x live
            // expressions) on a long function, and all but a handful of those tests
            // could only ever say no -- the same shape as an O(instructions x
            // expressions) sweep in computeGenKill, and enough on its own to keep
            // CSE superlinear in program LENGTH.
            //
            // exprsUsingOperand IS that index, so THE ERASED SET IS IDENTICAL: an
            // expression that does not name `def` as an operand could never have
            // matched the old predicate. Cost becomes the number of expressions
            // mentioning `def` -- a property of the program, not of its length.
            // exprToReg is erased UNCONDITIONALLY, not only for ids this block had
            // seeded. The original loop found its candidates BY ITERATING
            // localExprToReg, so membership there was incidental to how the scan
            // worked rather than part of the rule -- and once seeding is narrowed to
            // the expressions this block computes (above), that incidental
            // dependence becomes a bug: an available expression naming `def` that
            // this block does not compute would keep its cross-block register in
            // exprToReg after `def` was redefined, leaving a later block free to
            // reuse a register holding the OLD value.
            //
            // Unreachable under SSA -- a fresh `def` means no expression naming it
            // has been computed yet, so there is nothing recorded to go stale -- but
            // CSE also runs BEFORE SSA construction, where a vreg genuinely is
            // redefined. The staleness machinery (staleReach / killedAfter) is a
            // second line of defence there, and "probably caught downstream" is not
            // the standard for this pass.
            //
            // The rule is the honest one: a def of `v` invalidates every recorded
            // register for an expression reading `v`, wherever that record lives.
            // Versus the original this can only erase MORE, i.e. refuse a reuse the
            // original allowed -- the safe direction, and the reason this needs a
            // codegen check rather than just a passing suite.
            static const bool killGlobal = kCseKillGlobal.asBool();
            auto killRecordsFor = [&](VReg v) {
                for (uint32_t exprId : aea.exprsUsingOperand(v)) {
                    const bool wasLocal = localExprToReg.erase(exprId) != 0;
                    if (killGlobal || wasLocal) exprToReg.erase(exprId);
                }
            };
            VReg def = InstrAccess::getDef(instr);
            if (def != NO_REG) killRecordsFor(def);
            // THE SAME RULE FOR AN ASM_BLOCK'S DEFS, which `getDef` structurally cannot report: it
            // writes a SET of physregs (out() plus clobber()), and asmWrittenRegs's contract
            // says any pass tracking per-physreg forward state must invalidate them here or it
            // carries a pre-asm fact across the block. localExprToReg AND exprToReg both, for the
            // reason the note above gives: a record's staleness does not depend on which map holds
            // it.
            //
            // The same-block reuse this closes is measured (scripts/repro/classinline_min.phorm --
            // `#asm out(dl, r)` marshals over RDX merged into one answer). The cross-block shape is
            // additionally guarded upstream, because computeGenKill now sets the block kill bit for
            // any block containing an ASM_BLOCK, so the staleness dataflow refuses a def from such a
            // block; scripts/repro/classinline_xblock.phorm covers that and passes either way. This
            // is the remaining case the dataflow cannot express -- a kill inside the USE block,
            // before the use -- so it is defence in depth, not a second authority.
            if (instr.op == Op::ASM_BLOCK)
                InstrAccess::asmWrittenRegs(instr, *cfg.function).forEach([&](VReg r) { killRecordsFor(r); });
            // A call ends the frame-slot addresses' reuse (exprsKilledByCall): recomputing one
            // after the call is one `lea`, holding it across costs a callee-saved register.
            if (isCallOp(instr.op)) {
                for (uint32_t exprId : aea.exprsKilledByCall()) {
                    const bool wasLocal = localExprToReg.erase(exprId) != 0;
                    if (killGlobal || wasLocal) exprToReg.erase(exprId);
                }
            }
        }
    }
};

bool CommonSubexprElimination::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_PRINT("CSE", "%s: starting\n", cfg.function->name.c_str());
    static const bool loopDepthGate = kCseLoopDepthGate.asBool();
    static const bool renameSsa = kCseRenameSsa.asBool();
    const bool renameUses = renameInSsa_ && renameSsa;

    // Run available expressions analysis.
    //
    // Scoped so CSE's single row splits into the three things it does -- the
    // dataflow, the per-block seeding, and the instruction rewrite -- because a
    // lone "CSE 321 ms" cannot say which to attack, and the two quadratics already
    // removed lived one in each of the first two. Rewrite is the remainder
    // (CSE - Avail - Seed), so it needs no scope of its own.
    static const bool copyLookThrough = kCseCopyLookThrough.asBool();
    const size_t lookedThrough =
        (renameUses && copyLookThrough) ? propagateCopiesThatEnableCse(cfg) : 0;
    // Operands moved to copy sources: liveness (the pressure gate's input) is stale.
    if (lookedThrough) am.invalidate(ChangeKind::Instrs);

    AvailableExprsAnalysis aea;
    {
        CFG_PASS_TIME("CSE::Avail");
        aea.run(cfg, am);
    }

    CseRun r{cfg, am, aea, renameUses, loopDepthGate, lookedThrough > 0};
    r.indexDefs();
    // Process blocks in reverse post-order (defs before uses)
    std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
    for (CFGBlock* block : rpo) {
        if (!block->reachable) continue;
        r.seedBlock(block);
        r.rewriteBlock(block);
    }

    applyUseRenames(cfg, r.renames);
    CFG_DEBUG_PRINT("CSE", "  %zu subexpressions eliminated\n", r.eliminated);
    return r.modified;
}


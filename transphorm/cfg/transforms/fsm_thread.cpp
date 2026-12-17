#include <transphorm/cfg/transforms/fsm_thread.h>

#include <inphorm/operand_constraints.h>   // implicitDefs (post-RA clobbers)
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>             // kFsmThread

#include <transphorm/cfg/analyses/affine_iv.h>   // evalConstJcc -- the shared Jcc-on-constants table
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>       // the per-loop duplication budget
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_access.h>                         // flagsDeadAfter, flagsDeadAtEntry
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                // cfgMakeBlock
#include <transphorm/cfg/transforms/erase_nops.h>
#include <transphorm/cfg/transforms/peephole.h>                // gprLiveOuts, gprUseKill

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

// How far the walk chases a state through the dispatch, and how much code it is
// willing to see on the way. Both exist because the payoff is duplication:
// GCC bounds the same search with max-fsm-thread-length /
// max-fsm-thread-path-insns rather than letting a long chain explode the body.
// Recognition-only for now, so these only shape what gets LOGGED -- but they are
// the numbers the clone step will inherit, so they belong here from the start.
const int kMaxPathBlocks = 6;
const int kMaxPathInstrs = 40;

// Total instructions this pass will duplicate into one loop. Duplication is the
// whole cost of the transform, and an FSM with S states over a latch of L
// instructions grows by about S*L, so the budget is per dispatch loop rather than
// per site. 160 admits state_machine's chains (111 instructions with the rejoin
// unroll's two copies, clones shared per state) with room, and refuses a large
// dispatch outright. NOT per function: a function holding the machine twice (the
// @kernel adapter inlines it into a warm-up loop and a timed loop) would spend the
// whole budget on the first copy and leave the timed one dispatching per byte.
const size_t kMaxDupPerLoop = 160;

// Post-RA, a state assignment is either `mov Rphys, imm` or the zero idiom
// `xor Rphys, Rphys` -- which is how `st = 0` actually lands, so a recognizer
// that only looks for MOV_RI silently misses one state out of four.
// Returns false if `in` does not set a physreg to a compile-time constant.
bool setsPhysRegToConstant(const Instruction& in, VReg& outReg, int64_t& outVal) {
    if (in.op == Op::MOV_RI && in.rd != NO_REG && !x64::isVirtualReg(in.rd)) {
        outReg = in.rd; outVal = in.imm; return true;
    }
    if (in.op == Op::XOR_RR && in.rd != NO_REG && in.rd == in.rs1 &&
        in.rd == in.rs2 && !x64::isVirtualReg(in.rd)) {
        outReg = in.rd; outVal = 0; return true;
    }
    return false;
}

bool killsReg(const Instruction& in, const Function& fn, VReg r);

// Does register `x` hold R's value at the compare (index `cmpAt`) of `ins`? Either it IS
// R, or a register copy `mov x, R` at least as wide as the compare sits earlier in the
// block and neither register is written between. gcc's backward threader evaluates the
// condition through any definition on the path (find_paths_to_names + path_range_query)
// and LLVM's JumpThreading looks through casts (computeValueKnownInPredecessors); a
// copy of the state ahead of the compare, left by an earlier pass (a LICM promotion
// reload), would otherwise turn threading off for every test that reads it.
bool holdsRegAt(const std::vector<Instruction>& ins, size_t cmpAt, VReg x, VReg R,
                uint8_t cmpSize, const Function& fn) {
    if (x == R) return true;
    for (size_t i = cmpAt; i-- > 0; ) {
        const Instruction& in = ins[i];
        if (InstrAccess::getDef(in) == x) {
            const uint8_t width = in.size ? in.size : 8;
            // A GPR copy only: post-RA an XMM move's register numbers overlap the GPRs'.
            return InstrAccess::moveSource(in) == R && !in.isRdFP() &&
                   width >= (cmpSize ? cmpSize : 8);
        }
        if (killsReg(in, fn, x) || killsReg(in, fn, R)) return false;
    }
    return false;
}

// The constant `cmp R, k` / `test R, R` at the end of `b`, if that is what the
// block's terminator group tests -- R itself, or a copy of R made in the block
// (holdsRegAt). `outIsTest` distinguishes `test R,R` (a compare against zero) from
// `cmp R, k`. `outSize` is the compare's width.
bool blockTestsReg(const CFGBlock* b, VReg R, const Function& fn, int64_t& outK,
                   uint8_t& outSize, Op& outJcc,
                   const Instruction*& outJcc_i, const Instruction*& outJmp_i) {
    if (!b->irBlock) return false;
    const auto& ins = b->irBlock->instructions;
    if (ins.size() < 3) return false;
    const Instruction& jmp = ins[ins.size() - 1];
    const Instruction& jcc = ins[ins.size() - 2];
    const Instruction& cmp = ins[ins.size() - 3];
    if (jmp.op != Op::X86_JMP) return false;
    if (!isCondJumpOp(jcc.op)) return false;
    const size_t cmpAt = ins.size() - 3;
    if (cmp.op == Op::CMP_RI && holdsRegAt(ins, cmpAt, cmp.rs1, R, cmp.size, fn))
        outK = cmp.imm;
    else if (cmp.op == Op::TEST_RR && cmp.rs1 == cmp.rs2 &&
             holdsRegAt(ins, cmpAt, cmp.rs1, R, cmp.size, fn))
        outK = 0;
    else return false;
    outSize = cmp.size;
    outJcc = jcc.op;
    outJcc_i = &jcc;
    outJmp_i = &jmp;
    return true;
}

// Evaluate a Jcc given a known `lhs <=> rhs` comparison of CONSTANTS at the compare's
// `size`. Returns true if the branch is taken. Only the forms `blockTestsReg` admits reach here.
// The signed/unsigned table itself is `evalConstJcc` in analyses/affine_iv.h, which
// two other passes fold branches with; a local copy could disagree with them about
// one condition code, and that is a mis-folded branch. This wrapper keeps the
// caller's plain "taken?" shape, for which an UNDECIDABLE form is correctly
// not-taken: `blockTestsReg` has already admitted only forms the table models.
bool jccTakenForConstants(Op jcc, int64_t lhs, int64_t rhs, uint8_t size) {
    bool taken = false;
    return evalConstCmpJcc(jcc, lhs, rhs, size, taken) && taken;
}

// Does `in` destroy the value in physreg `r`?
//
// POST-RA THIS IS NOT JUST `getDef`, and assuming it was is a miscompile. An
// instruction can clobber a register IMPLICITLY and invisibly to the operand
// fields: IDIV/IMOD write RAX and RDX, a variable shift materializes its count
// into CL and so clobbers RCX, and a call takes the whole caller-saved set.
// op_registry.h says as much where it notes that `inphorm::implicitDefs` flags
// shift/div ops clobbering a SPECIFIC register rather than the caller-saved set.
//
// The state values this pass threads live in exactly those registers (RAX, RCX,
// RDX and R8 among them), so a getDef-only check reads "the constant still holds"
// straight through an intervening division.
// An ASM_BLOCK's out()/clobber() registers are a FOURTH way, and asking only the
// first three is silently wrong: those masks live in the host Function's payload,
// so neither getDef nor the opcode table surfaces them (a scratch `mov rdx, 0`
// ahead of `bit_test`'s `out(dl, r)` would read as still holding across `setc dl`).
// `writtenPhysRegs` is the extracted union of all four and is why this asks one
// question rather than three.
bool killsReg(const Instruction& in, const Function& fn, VReg r) {
    if (InstrAccess::isFullClobberCall(in.op)) return true;
    if (InstrAccess::getDef(in) == r) return true;
    return InstrAccess::writtenPhysRegs(in, fn).holds(r);
}

// ---- which GPRs hold a known constant -----------------------------------------
// A state can be SET by copying a register that holds the constant, not only by an
// immediate: the spiller's free-seat constant hoist (BeladySpill step 3.7) puts `0`, `1`,
// `2` in registers ahead of a loop with seats to spare, and the machine's `st = 1` lands
// as `mov r13, r8`. Read as an immediate only, the entry's `st = 0` (`mov r13, r10`) went
// unthreaded and its dispatch stayed (two inlined machines, one of them threaded one
// state short). A forward must-analysis over the post-RA CFG: which physical GPRs hold
// which constant, the meet an intersection, every write killsReg sees (implicit clobbers
// and calls included) a kill.
struct KnownConst { VReg reg; int64_t val; };
using ConstState = std::vector<KnownConst>;   // at most one entry per hardware register

static const KnownConst* knownIn(const ConstState& st, VReg r) {
    for (const KnownConst& e : st)
        if (hwIndex(e.reg) == hwIndex(r)) return &e;
    return nullptr;
}

// Does `in` set a physical GPR to a known constant, given `before`? An immediate set
// (setsPhysRegToConstant), or a GPR copy of a register holding one: 8 bytes wide, or 4
// with a constant in [0, 2^31), so the register's upper half is zero either way and every
// compare width reads the same value. `via` is the copy's source, NO_REG for an immediate.
static bool setsKnownConstant(const Instruction& in, const ConstState& before, VReg& R,
                              int64_t& K, VReg& via) {
    via = NO_REG;
    if (setsPhysRegToConstant(in, R, K)) return true;
    const VReg src = InstrAccess::moveSource(in);
    if (src == NO_REG || in.rd == NO_REG || x64::isVirtualReg(in.rd) || x64::isVirtualReg(src) ||
        in.isRdFP())
        return false;
    const KnownConst* e = knownIn(before, src);
    if (!e) return false;
    const uint8_t width = in.size ? in.size : 8;
    if (width != 8 && !(width == 4 && e->val >= 0 && e->val < (int64_t(1) << 31))) return false;
    R = in.rd;
    K = e->val;
    via = src;
    return true;
}

static void stepKnownConsts(const Instruction& in, const Function& fn, ConstState& st) {
    VReg R = NO_REG, via = NO_REG;
    int64_t K = 0;
    const bool sets = setsKnownConstant(in, st, R, K, via);
    ConstState next;
    for (const KnownConst& e : st)
        if (!killsReg(in, fn, e.reg)) next.push_back(e);
    if (sets) {
        for (size_t i = 0; i < next.size(); ++i)
            if (hwIndex(next[i].reg) == hwIndex(R)) { next.erase(next.begin() + i); break; }
        next.push_back({R, K});
    }
    st = std::move(next);
}

static ConstState meetKnownConsts(const ConstState& a, const ConstState& b) {
    ConstState out;
    for (const KnownConst& e : a)
        if (const KnownConst* o = knownIn(b, e.reg); o && o->val == e.val) out.push_back(e);
    return out;
}

// The known constants at each reachable block's ENTRY, by block id. Optimistic, as
// available expressions are solved: a predecessor not yet solved does not constrain its
// successor. In reverse postorder every block but the entry has a solved predecessor on
// its first visit (its DFS parent), so from then on each state only shrinks and the walk
// converges on the largest sound answer.
static std::vector<ConstState> knownConstsAtEntry(CFG& cfg, const Function& fn) {
    size_t n = 0;
    for (auto& bp : cfg.blocks) n = std::max(n, bp->id + 1);
    std::vector<ConstState> entry(n), exit(n);
    std::vector<char> solved(n, 0);
    const std::vector<CFGBlock*> rpo = cfg.reversePostOrder();
    bool changed = true;
    while (changed) {
        changed = false;
        for (CFGBlock* B : rpo) {
            if (!B->reachable || !B->irBlock) continue;
            ConstState in;
            bool first = true;
            for (CFGBlock* P : B->predecessors) {
                if (!P || !P->reachable || !solved[P->id]) continue;
                in = first ? exit[P->id] : meetKnownConsts(in, exit[P->id]);
                first = false;
            }
            ConstState out = in;
            for (const Instruction& ins : B->irBlock->instructions) stepKnownConsts(ins, fn, out);
            auto same = [](const ConstState& x, const ConstState& y) {
                if (x.size() != y.size()) return false;
                for (const KnownConst& e : x)
                    if (const KnownConst* o = knownIn(y, e.reg); !o || o->val != e.val) return false;
                return true;
            };
            if (!solved[B->id] || !same(out, exit[B->id])) {
                exit[B->id] = std::move(out);
                solved[B->id] = 1;
                changed = true;
            }
            entry[B->id] = std::move(in);
        }
    }
    return entry;
}

// One block on a threaded path. `resolvedTest` separates the two kinds, and the
// clone treats them differently: a block whose R-test we decided loses its whole
// terminator group (we know the answer, so the compare is dead), while a block
// that branched on something ELSE -- the loop bound in the latch -- keeps its
// branch, with only the edge that continues the path retargeted at the clone.
struct PathStep { CFGBlock* blk; bool resolvedTest; };

// A decided thread, collected before anything is mutated.
struct Cand {
    CFGBlock* a;                 // the block that sets the state
    VReg r;
    int64_t k;
    std::vector<PathStep> path;  // blocks to clone, in execution order
    CFGBlock* target;            // where the dispatch lands for this state
    int instrs;
    const LoopInfo* loop;        // innermost loop of the path's head (budget key); null if none
};

// The DFS that follows the fact R == K from one successor of the assignment block.
struct FsmPathWalker {
    VReg R = NO_REG; int64_t K = 0;
    const Function* fn = nullptr;
    std::vector<PathStep>& path;
    std::unordered_set<const CFGBlock*>& onPath;
    int& instrs; int& tests; CFGBlock*& target; bool dbg = false;
    bool go(CFGBlock* cur) {
        if (!cur || !cur->irBlock) return false;
        if (static_cast<int>(path.size()) >= kMaxPathBlocks) return false;
        if (!onPath.insert(cur).second) return false;      // no cycles
        const auto& ins = cur->irBlock->instructions;
        const int addedInstrs = static_cast<int>(ins.size());
        if (instrs + addedInstrs > kMaxPathInstrs) { onPath.erase(cur); return false; }

        // Anything that destroys R -- an explicit def, a call, or an
        // IMPLICIT clobber (div writes RAX/RDX, a variable shift writes
        // RCX) -- ends the walk: the constant does not hold past it.
        for (const Instruction& in : ins)
            if (killsReg(in, *fn, R)) { onPath.erase(cur); return false; }

        int64_t k = 0; uint8_t cmpSize = 0; Op jcc = OpRegistry::NOP;
        const Instruction* jccI = nullptr; const Instruction* jmpI = nullptr;
        if (blockTestsReg(cur, R, *fn, k, cmpSize, jcc, jccI, jmpI)) {
            const bool taken = jccTakenForConstants(jcc, K, k, cmpSize);
            CFGBlock* next = cur->successorFor(
                taken ? jccI->targetBlock : jmpI->targetBlock);
            if (dbg) CFG_DEBUG_PRINT("FsmThread",
                "      %s: %s vs %lld -> %s, go %s\n", cur->label().c_str(),
                opToString(jcc), (long long)k, taken ? "TAKEN" : "fall",
                next ? next->label().c_str() : "<none>");
            path.push_back({cur, true}); instrs += addedInstrs; ++tests;
            if (next && go(next)) return true;
            // The resolved successor IS the answer when it tests nothing
            // further: stop there and jump straight to it.
            if (next) { target = next; return true; }
            --tests; instrs -= addedInstrs; path.pop_back();
            onPath.erase(cur);
            return false;
        }

        // Not a test of R. Once at least one test has been resolved this
        // block is where the thread lands; before that, keep looking.
        if (tests > 0) { onPath.erase(cur); target = cur; return true; }
        if (dbg) CFG_DEBUG_PRINT("FsmThread",
            "      %s: passthrough (%zu succs)\n",
            cur->label().c_str(), cur->successors.size());
        path.push_back({cur, false}); instrs += addedInstrs;
        for (CFGBlock* s : cur->successors) if (go(s)) return true;
        instrs -= addedInstrs; path.pop_back();
        onPath.erase(cur);
        return false;
    }
};

// Walk forward from A carrying R == K through `first`; on a resolved thread record the
// candidate and return true. False means this successor resolves nothing.
bool findFsmThreadFrom(CFGBlock* A, VReg R, int64_t K, CFGBlock* first,
                       const Function* fn, bool DBG, size_t& found,
                       std::vector<Cand>& cands) {
    std::vector<PathStep> path;
    int pathInstrs = 0, testsResolved = 0;
    CFGBlock* target = nullptr;

    // A DFS rather than a straight line, because a block on the path may end
    // in a conditional that has NOTHING to do with R -- the LATCH is exactly
    // that: it does the loop bound check and only then falls into the
    // dispatch. That block is not the end of the path, it is a block to
    // CLONE, with its unrelated branch preserved in the copy. (gcc's output
    // shows this directly: the bound check appears once per state.)
    std::unordered_set<const CFGBlock*> onPath;
    FsmPathWalker w{R, K, fn, path, onPath, pathInstrs, testsResolved, target, DBG};

    if (!w.go(first) || !target || testsResolved == 0) return false;
    const int pathBlocks = static_cast<int>(path.size());

    ++found;
    if (DBG) CFG_DEBUG_PRINT("FsmThread",
        "  %s: %s sets %s=%lld -> resolves %d test(s) to %s "
        "(%d blocks, %d instrs to duplicate)\n",
        fn->name.c_str(), A->label().c_str(),
        x64::gprName(static_cast<int8_t>(hwIndex(R))), (long long)K, testsResolved,
        target->label().c_str(), pathBlocks, pathInstrs);
    if (DBG) {
        std::string chain;
        for (const PathStep& st : path) {
            chain += st.blk->label().c_str();
            chain += st.resolvedTest ? "[test] " : "[thru] ";
        }
        CFG_DEBUG_PRINT("FsmThread", "      path: %s=> %s\n",
                        chain.c_str(), target->label().c_str());
    }
    const LoopInfo* loop = path.front().blk->loop;
    cands.push_back({A, R, K, std::move(path), target, pathInstrs, loop});
    return true;
}

// Collect every threadable (register, constant) assignment of block A. Query-only.
void scanFsmBlock(CFGBlock* A, const Function* fn, const ConstState& entryConsts, bool DBG,
                  size_t& found, std::vector<Cand>& cands) {
    if (!A->reachable || !A->irBlock) return;
    const auto& ains = A->irBlock->instructions;
    if (ains.empty()) return;
    // What each instruction sets, if a known constant: an immediate, or a copy of a register
    // holding one (setsKnownConstant), walked from the block's entry state.
    struct ConstSet { bool sets = false; VReg r = NO_REG; int64_t k = 0; VReg via = NO_REG; };
    std::vector<ConstSet> setOf(ains.size());
    {
        ConstState st = entryConsts;
        for (size_t i = 0; i < ains.size(); ++i) {
            ConstSet& c = setOf[i];
            c.sets = setsKnownConstant(ains[i], st, c.r, c.k, c.via);
            stepKnownConsts(ains[i], *fn, st);
        }
    }

    // EVERY register A leaves holding a constant is a candidate, not only the
    // last one A writes. A loop's entry block initializes several at once --
    // state_machine's outer body is `xor eax,eax ; xor r9d,r9d ; xor r10d,r10d`
    // -- and taking only the last (the index) would leave the entry state
    // unthreaded: the dispatch stays live for the first iteration, the state
    // cycle keeps an entry per state, and no inner loop is left for anything
    // downstream to see.
    //
    // Each constant set must still be the LAST write to its register in A: a
    // block holding `mov r8d, 2 ; ... ; add r8d, x` read as "r8 is 2 on exit"
    // would be a miscompile.
    //
    // `fsm-thread-entry=0` scans the last constant set only, and
    // single-successor blocks only (for A/B).
    static const bool entryOn = kFsmThreadEntry.asBool();
    size_t lastConstAt = ains.size();
    for (size_t i = ains.size(); i-- > 0; )
        if (setOf[i].sets) { lastConstAt = i; break; }
    for (size_t setAt = 0; setAt < ains.size(); ++setAt) {
        if (!entryOn && setAt != lastConstAt) continue;
        if (!setOf[setAt].sets) continue;
        const VReg R = setOf[setAt].r;
        const int64_t K = setOf[setAt].k;
        bool reWritten = false;
        for (size_t i = setAt + 1; i < ains.size(); ++i)
            if (killsReg(ains[i], *fn, R)) { reWritten = true; break; }
        if (reWritten) continue;
        if (DBG) CFG_DEBUG_PRINT("FsmThread",
            "  cand %s sets %s=%lld%s%s succs=%zu\n", A->label().c_str(),
            x64::gprName(static_cast<int8_t>(hwIndex(R))), (long long)K,
            setOf[setAt].via != NO_REG ? " (copy of " : "",
            setOf[setAt].via != NO_REG
                ? (std::string(x64::gprName(static_cast<int8_t>(hwIndex(setOf[setAt].via)))) + ")").c_str()
                : "",
            A->successors.size());
        if (!entryOn && A->successors.size() != 1) continue;

        // Walk forward from A carrying the fact R == K, from EACH successor. A's own
        // branch (a loop guard, say) tests something else, exactly like the latch the
        // walker already clones through, and the fact holds on every edge out of A.
        // Only the edge that starts the threaded path is retargeted.
        for (CFGBlock* first : A->successors) {
            // one thread per (A, register): the first successor that resolves
            if (findFsmThreadFrom(A, R, K, first, fn, DBG, found, cands)) break;
        }
    }
}

// ---- apply ----------------------------------------------------------
// Clone the chain back-to-front so each clone's continuation already
// exists when its terminator is written.
// Returns the chain's head.
CFGBlock* cloneFsmChain(CFG& cfg, const Cand& c, size_t& dupInstrs) {
    CFGBlock* next = c.target;
    for (size_t i = c.path.size(); i-- > 0; ) {
        const PathStep& st = c.path[i];
        NewCfgBlock nb = cfgMakeBlock(cfg, "fsm.thread");
        // Verbatim copy: post-RA every operand is a physreg, so there is
        // nothing to remap and no SSA to repair. That is the whole reason
        // this pass lives here rather than in the SSA pipeline.
        nb.ir->instructions = st.blk->irBlock->instructions;
        auto& ins = nb.ir->instructions;

        // The original block the path continues to: the clone that stands for it
        // reads what it reads before its own compare.
        const CFGBlock* cont = (i + 1 < c.path.size()) ? c.path[i + 1].blk : c.target;
        if (st.resolvedTest) {
            // We decided this compare, so its branch is dead: drop the [jcc][jmp]
            // and go straight on. The compare goes too unless its flags are read
            // past it: post-RA a later identical compare is removed as redundant
            // (Peephole), so the block it continues to can branch on these flags.
            const bool flagsRead = !flagsDeadAtEntry(*cont, *cfg.function);
            ins.resize(ins.size() - (flagsRead ? 2 : 3));
            ins.push_back(Instr::jmp(next->irBlock));
        } else {
            // Branch on something else (the loop bound). Keep it, and
            // retarget ONLY the edge that continued the path; the other
            // still belongs to the original block (the loop exit).
            BasicBlock* wanted = cont->irBlock;
            for (Instruction& in : ins)
                if (isJumpOp(in.op) && in.targetBlock == wanted)
                    in.targetBlock = next->irBlock;
        }
        next = nb.cfgb;
        dupInstrs += ins.size();
    }
    return next;
}

// Mutate the CFG for the collected candidates; returns the number of threads applied.
size_t applyFsmCandidates(CFG& cfg, const std::vector<Cand>& cands, bool DBG) {
    Function* fn = cfg.function;
    // Everything above is query-only: nothing is
    // mutated while the walk is still reading the CFG.
    //
    // SHARED PER (path head, REGISTER, state value). state_machine's eight
    // assignment sites carry only four distinct states, so cloning per site
    // emits each chain twice -- 104 duplicated instructions where 55 will do.
    //
    // THE REGISTER IS PART OF THE KEY. The chain a candidate needs is a function
    // of all three: where it enters, WHICH register holds the constant, and what
    // the constant is. Two candidates can enter at the same block with the same
    // value on different registers -- one on R12 resolving to `and.rhs`, one on
    // RAX resolving to `if.then` -- and a (head, value) key would make the second
    // silently reuse the first's chain and jump to the wrong block.
    struct ChainKey {
        const CFGBlock* head; VReg reg; int64_t val;
        bool operator<(const ChainKey& o) const {
            if (head != o.head) return head < o.head;
            if (reg != o.reg) return reg < o.reg;
            return val < o.val;
        }
    };
    std::map<ChainKey, CFGBlock*> chainFor;
    std::map<const LoopInfo*, size_t> dupInLoop;
    size_t threaded = 0, dupInstrs = 0;

    static const int maxThreads = kFsmThreadMax.asInt();
    for (const Cand& c : cands) {
        if (maxThreads >= 0 && static_cast<int>(threaded) >= maxThreads) break;
        size_t& loopDup = dupInLoop[c.loop];
        if (loopDup + static_cast<size_t>(c.instrs) > kMaxDupPerLoop) {
            if (DBG) CFG_DEBUG_PRINT("FsmThread",
                "  budget: %s skipped (%zu + %d > %zu duplicated instrs in its loop)\n",
                c.a->label().c_str(), loopDup, c.instrs, kMaxDupPerLoop);
            continue;
        }
        // A block now yields a candidate per constant register, so an earlier thread
        // from the same A may already have taken the edge this one starts on. Cloning
        // a chain nothing jumps to would count a thread that never happened.
        bool edgeStillThere = false;
        for (const Instruction& in : c.a->irBlock->instructions)
            if (isJumpOp(in.op) && in.targetBlock == c.path.front().blk->irBlock) edgeStillThere = true;
        if (!edgeStillThere) {
            if (DBG) CFG_DEBUG_PRINT("FsmThread",
                "  %s: %s=%lld skipped (its edge to %s was threaded by another register)\n",
                c.a->label().c_str(), x64::gprName(static_cast<int8_t>(hwIndex(c.r))), (long long)c.k,
                c.path.front().blk->label().c_str());
            continue;
        }
        const ChainKey key{c.path.front().blk, c.r, c.k};
        auto it = chainFor.find(key);
        CFGBlock* head = (it != chainFor.end()) ? it->second : nullptr;

        if (!head) {
            const size_t before = dupInstrs;
            head = cloneFsmChain(cfg, c, dupInstrs);
            loopDup += dupInstrs - before;
            chainFor[key] = head;
        }

        // Point the assignment block at the clone chain.
        cfgRetargetEdges(*c.a->irBlock, c.path.front().blk->irBlock, head->irBlock);
        ++threaded;
    }

    if (threaded) {
        // Threading the loop ENTRY as well as every transition leaves the dispatch
        // with no predecessor at all. Its blocks must go: LoopAnalysis walks
        // predecessors without asking reachability, so a dead dispatch still wired
        // into the state blocks is collected into the inner loop, and the loop
        // reports as top-level instead of nested.
        static const bool entryOn = kFsmThreadEntry.asBool();
        if (entryOn) {
            const auto reach = cfgPruneUnreachable(cfg);
            cfgTerminateCleared(cfg, reach);
        } else {
            cfg.rebuildEdges();
        }
        if (DBG) CFG_DEBUG_PRINT("FsmThread",
            "%s: threaded %zu dispatch(es), %zu chain(s), %zu duplicated instrs\n",
            fn->name.c_str(), threaded, chainFor.size(), dupInstrs);
    }
    return threaded;
}

// Threaded, a state register is often never read again: each state is its own code, and
// the loop exit reads something else. Its constant writes stay, one per transition, since
// this pass runs post-RA after every DCE, so it removes them itself: a constant write of a
// register in `stateRegs` that no read reaches before the register is redefined. A
// `xor r, r` also writes the flags, so it goes only where they are dead after it. Reads
// are Peephole's GPR liveness (over-approximated, so a doubtful write stays).
size_t eraseDeadStateWrites(CFG& cfg, PhysRegSet stateRegs) {
    const Function& fn = *cfg.function;
    const std::vector<PhysRegSet> liveOut = gprLiveOuts(cfg);
    VRegList scratch;
    size_t erased = 0;
    for (auto& blkPtr : cfg.blocks) {
        CFGBlock* b = blkPtr.get();
        if (!b->reachable || !b->irBlock) continue;
        auto& ins = b->irBlock->instructions;
        bool any = false;
        for (size_t i = 0; i < ins.size(); ++i) {
            VReg R = NO_REG; int64_t K = 0;
            if (!setsPhysRegToConstant(ins[i], R, K)) continue;
            if (!x64::isPhysicalIndex(R)) continue;
            if (!stateRegs.contains(R)) continue;
            bool live = liveOut[b->id].contains(R);
            for (size_t j = i + 1; j < ins.size(); ++j) {
                if (ins[j].op == OpRegistry::NOP) continue;
                PhysRegSet gen, kill;
                gprUseKill(ins[j], scratch, gen, kill);
                if (gen.contains(R)) { live = true; break; }
                if (kill.contains(R)) { live = false; break; }
            }
            if (live) continue;
            if (ins[i].op == Op::XOR_RR && !flagsDeadAfter(*b, i, fn)) continue;
            ins[i] = Instr::nop();
            any = true;
            ++erased;
        }
        if (any) eraseNops(ins);
    }
    return erased;
}

size_t threadFsmDispatch(CFG& cfg, AnalysisManager& am) {
    static const bool enabled = kFsmThread.asBool();
    if (!enabled) return 0;
    Function* fn = cfg.function;
    if (!fn) return 0;

    // Bisecting affordance: restrict threading to one function while hunting a
    // miscompile. Kept because that is exactly how the first one was localized.
    static const std::string onlyFn = kFsmThreadFn.asStr();
    if (!onlyFn.empty() &&
        std::string(fn->name.c_str()).find(onlyFn) == std::string::npos) return 0;

    // Block -> innermost loop, for the per-loop budget. Read only by the scan, before
    // anything is mutated; the caller invalidates the analyses after a change.
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    am.getResult<LoopAnalysis>(cfg);

    const bool DBG = cfgDebugActive();
    size_t found = 0;
    std::vector<Cand> cands;
    if (DBG) CFG_DEBUG_PRINT("FsmThread", "%s: scanning %zu blocks\n",
                             fn->name.c_str(), cfg.blocks.size());

    const std::vector<ConstState> entryConsts = knownConstsAtEntry(cfg, *fn);
    for (auto& blkPtr : cfg.blocks) {
        CFGBlock* B = blkPtr.get();
        scanFsmBlock(B, fn, B->id < entryConsts.size() ? entryConsts[B->id] : ConstState{}, DBG,
                     found, cands);
    }

    if (DBG) CFG_DEBUG_PRINT("FsmThread", "%s: %zu candidate(s) found\n",
                             fn->name.c_str(), found);
    if (cands.empty()) return 0;

    const size_t threaded = applyFsmCandidates(cfg, cands, DBG);
    static const bool deadWrites = kFsmThreadDeadWrites.asBool();
    if (threaded && deadWrites) {
        PhysRegSet stateRegs;
        for (const Cand& c : cands)
            if (x64::isPhysicalIndex(c.r)) stateRegs.add(c.r);
        // The clones are new blocks: refresh reachability, which the liveness reads.
        am.invalidate(ChangeKind::Cfg);
        am.getResult<ReachabilityAnalysis>(cfg);
        const size_t erased = eraseDeadStateWrites(cfg, stateRegs);
        if (DBG) CFG_DEBUG_PRINT("FsmThread", "%s: erased %zu dead state write(s)\n",
                                 fn->name.c_str(), erased);
    }
    return threaded;
}

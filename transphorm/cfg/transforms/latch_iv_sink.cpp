#include <transphorm/cfg/transforms/latch_iv_sink.h>

#include <inphorm/instr_table.h>   // rflag::ALL
#include <inphorm/x64_regs.h>      // x64::isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // insertPosBeforeTerminators

#include <algorithm>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Flags on entry to `b`: true when every flag is written before any is read.
// Running off the end of the block is UNKNOWN and answers false, the same
// conservative direction InstrAccess::flagsDeadAfterInBlock takes for the same
// reason -- the scan cannot see across the edge.
//
// Needed because sinking makes the moved instruction the block's LAST flag
// writer, so its flags escape where previously another writer's did.
static bool flagsDeadOnEntry(const CFGBlock* b, const Function& fn) {
    if (!b || !b->irBlock) return false;
    return InstrAccess::flagFateFrom(b->irBlock->instructions, 0, fn) ==
           InstrAccess::FlagFate::Overwritten;
}

std::vector<DependencyRunner> LatchIvSink::dependencies() {
    return { CFG2_ANALYSIS_DEP(LoopAnalysis) };
}

// Strict SSA: one def per vreg, so a vreg identifies its defining site.
struct IvSinkDefSite { CFGBlock* block; size_t index; };

// A loop-carried value considered for sinking: loop `L`'s header phi `pi`, on the edge from
// its predecessor `k`.
struct IvSinkCand { LoopInfo* L; size_t pi; size_t k; };

// One candidate. True when it sank, in `sank`. `read` is the block whose instructions the
// verdict read (its def block), null when it was decided without one; the verdict also
// reads that block's successors' flags.
//
// `sunk` carries the vregs already moved, and is what makes the pass converge. TWO
// updates in one block both want the last slot, and sinking either one hands the other the
// position that qualifies it again: `[add a ; add b ; jmp]` sinks a to get
// `[add b ; add a ; jmp]`, which puts b where a was, and they ping-pong (a two-IV range-for
// advance block, ui_widget_dispatch's). One sink per vreg is enough -- the last slot is as
// far as a candidate can ever go -- and it leaves the group at the end of the block in its
// original relative order.
static bool trySinkCand(Function* fn, const IvSinkCand& c,
                        const std::unordered_map<VReg, IvSinkDefSite>& defOf,
                        std::unordered_set<VReg>& sunk, CFGBlock*& read, CFGBlock*& sank) {
    read = nullptr;
    sank = nullptr;
    LoopInfo* Lp = c.L;
    const Instruction& P = Lp->header->irBlock->instructions[c.pi];
    const VReg phiRes = P.rd;
    VReg arg = P.callArgs[c.k];
    if (arg == NO_REG || arg == phiRes) return false;

    auto di = defOf.find(arg);
    if (di == defOf.end()) return false;
    CFGBlock* B = di->second.block;
    size_t at = di->second.index;
    if (!Lp->contains(B) || !B->irBlock) return false;
    read = B;
    InstrVec& ins = B->irBlock->instructions;
    if (at >= ins.size()) return false;
    // Through ONE pure copy: the back edge often carries `mov v50, v49`
    // of the update rather than the update itself (memchr's window loop,
    // where v50 is also the exit's value). The update is then the def to
    // sink, and the copy goes with it (the group below).
    static const bool throughCopy = kLatchIvSinkThroughCopy.asBool();
    if (const VReg src = InstrAccess::moveSource(ins[at]);
        throughCopy && src != NO_REG && InstrAccess::isPure(ins[at].op)) {
        auto si = defOf.find(src);
        if (si != defOf.end() && si->second.block == B && si->second.index < at) {
            arg = src;
            at = si->second.index;
        }
    }
    if (sunk.count(arg)) return false;

    Instruction& D = ins[at];
    // THE shape: `arg = phi +/- c`. Nothing but an induction update
    // looks like this, which is what keeps the pass from firing on
    // unrelated code.
    if (D.op != Op::ADD_RI && D.op != Op::SUB_RI) return false;
    if (D.rs1 != phiRes) return false;
    if (!InstrAccess::isPure(D.op)) return false;
    CFG_DEBUG_PRINT("LatchIvSink", "  %s: candidate v%u = v%u %c %lld in %s@%zu\n",
                    fn->name.c_str(), arg.num(), phiRes.num(),
                    D.op == Op::ADD_RI ? '+' : '-', (long long)D.imm,
                    B->label().c_str(), at);

    // Sink target: as late as the block allows -- past the last real
    // instruction, before the terminator run -- but never past a
    // reader of the value being moved, or a redefinition of the phi
    // the update reads.
    //
    // Stopping AT the first in-block reader rather than declining on
    // one is what makes this fire on the common bottom-tested shape:
    // histogram's `cmp` sits in the body block and reads the update,
    // so "no reader in the span" would reject the whole loop, where
    // sinking to just above that `cmp` is both legal and exactly the
    // placement wanted.
    // `firstTerminatorPos`, not a backward run-scan. Identical on a
    // well-formed latch, and this pass edits the LATCH -- the very
    // block drop elaboration interleaves (`Jcc header ; drop ; jmp
    // exit`) to target one edge, where a run-scan stops at the drop
    // and reports a sink point after the Jcc. It bounds the legality
    // scan below as well as the sink, so a too-high value would also
    // let that scan walk over the branch.
    //
    // ABOVE THE BRANCH'S COMPARE, not merely above the jump: the update
    // writes flags, and sunk between `cmp` and `jcc` it would clobber the
    // ones the branch reads -- which the flags check below then rejects, so
    // a latch whose compare reads something OTHER than the update
    // (`while (i + 32 <= n)` tests `i + 64` off the phi) would never sink.
    // insertPosBeforeTerminators starts from firstTerminatorPos and backs
    // over exactly that compare.
    //
    // A pure COPY of the update moves WITH it rather than stopping it: the
    // exit's value is often `mov v50, v49` right after the add, and as a
    // reader it would pin the add in place -- phi and update live together, a
    // copy on the back edge (memchr's window loop).
    size_t sinkAt = throughCopy ? insertPosBeforeTerminators(ins)
                                : InstrAccess::firstTerminatorPos(ins);
    // AND OVER THE COMPARE'S OWN OPERAND, when a pure def feeds only it:
    // `and v, x, 0x40000000 ; test v, v` is one `test x, imm` once the
    // peephole fuses the ADJACENT pair, and an update sunk between them
    // splits it -- an extra instruction per byte in the lazy DFA's scan
    // loop, measured +4% on the log-corpus capture patterns. NOT when that
    // operand reads the phi (`v52 = phi + 64` in memchr's latch): sinking
    // past the phi's last read is this pass's whole point.
    if (throughCopy && sinkAt > at + 1 && sinkAt < ins.size() &&
        isFlagSettingCompare(ins[sinkAt].op)) {
        const Instruction& prev = ins[sinkAt - 1];
        const VReg pd = InstrAccess::getDef(prev);
        VRegList cu, pu;
        InstrAccess::getUses(ins[sinkAt], cu);
        InstrAccess::getUses(prev, pu);
        const bool feedsCompare =
            pd != NO_REG && x64::isVirtualReg(pd) && InstrAccess::isPure(prev.op) &&
            std::find(cu.begin(), cu.end(), pd) != cu.end() &&
            std::find(pu.begin(), pu.end(), phiRes) == pu.end();
        bool onlyThere = feedsCompare;
        for (size_t j = sinkAt + 1; onlyThere && j < ins.size(); ++j) {
            VRegList u;
            InstrAccess::getUses(ins[j], u);
            if (std::find(u.begin(), u.end(), pd) != u.end()) onlyThere = false;
        }
        if (onlyThere && !InstrAccess::readsFlag(prev, *fn, rflag::ALL)) --sinkAt;
    }
    std::vector<size_t> group{at};
    std::unordered_set<VReg> moving{arg};
    for (size_t j = at + 1; j < sinkAt; ++j) {
        const Instruction& mid = ins[j];
        bool stop = InstrAccess::getDef(mid) == phiRes;
        if (!stop) {
            VRegList uses;
            InstrAccess::getUses(mid, uses);
            bool reads = false;
            for (VReg u : uses)
                if (moving.count(u)) { reads = true; break; }
            if (reads) {
                const VReg src = InstrAccess::moveSource(mid);
                const VReg cd = InstrAccess::getDef(mid);
                if (throughCopy && src != NO_REG && moving.count(src) && x64::isVirtualReg(cd) &&
                    InstrAccess::isPure(mid.op) && uses.size() == 1) {
                    group.push_back(j);
                    moving.insert(cd);
                    continue;
                }
                stop = true;
            }
        }
        if (stop) { sinkAt = j; break; }
    }
    if (sinkAt == 0 || group.back() + 1 >= sinkAt) return false;   // nowhere to go

    // FLAGS, two separate questions.
    //
    // Backward: every instruction the update moves PAST loses the
    // flags it used to set, so none of them may read flags.
    //
    // Forward: at its new place the update sets flags that whatever
    // follows did not previously see. Harmless as long as a writer
    // comes before a reader -- and on the shape this targets the very
    // next instruction is the loop's `cmp`. Running off the end of
    // the block means the flags escape, and then every successor has
    // to clobber them before reading.
    if (InstrAccess::writesFlag(D, *fn, rflag::ALL)) {
        for (size_t j = at + 1; j < sinkAt; ++j)
            if (InstrAccess::readsFlag(ins[j], *fn, rflag::ALL)) return false;
        bool settled = false;
        for (size_t j = sinkAt; j < ins.size() && !settled; ++j) {
            if (InstrAccess::readsFlag(ins[j], *fn, rflag::ALL)) return false;
            if (InstrAccess::writesFlag(ins[j], *fn, rflag::ALL)) settled = true;
        }
        if (!settled)
            for (CFGBlock* s : B->successors)
                if (!flagsDeadOnEntry(s, *fn)) return false;
    }

    CFG_DEBUG_PRINT("LatchIvSink",
        "  %s: sink %s v%u = v%u, %lld (+%zu copies) from %s@%zu to @%zu\n",
        fn->name.c_str(), opToString(D.op), arg.num(),
        phiRes.num(), (long long)D.imm, group.size() - 1,
        B->label().c_str(), at, sinkAt - group.size());

    // The group to just above `sinkAt`, in its order. Erased from the
    // back so the earlier indices stay valid.
    InstrVec moved;
    for (size_t g : group) moved.push_back(ins[g]);
    for (size_t g = group.size(); g-- > 0; )
        ins.erase(ins.begin() + static_cast<long>(group[g]));
    const size_t dst = sinkAt - group.size();
    ins.insert(ins.begin() + static_cast<long>(dst), moved.begin(), moved.end());
    sunk.insert(arg);
    sank = B;
    return true;
}

// The candidates in a fixed order, the first that can sink sinking first. A sink moves
// instructions inside its block only, so it can change the verdict only of a candidate that
// read that block (its def block, or a successor whose flags it asked about): the next sink
// is the first of those, or a later candidate, which is what rescanning every candidate from
// the top after each sink found. That rescan, and a whole-function def map rebuilt per sink,
// made the pass sinks x function.
bool LatchIvSink::run(CFG& cfg, AnalysisManager& am) {
    Function* fn = cfg.function;
    if (!fn) return false;
    am.getResult<LoopAnalysis>(cfg);

    std::unordered_map<VReg, IvSinkDefSite> defOf;
    for (auto& bp : cfg.blocks) {
        CFGBlock* b = bp.get();
        if (!b->reachable || !b->irBlock) continue;
        InstrVec& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            VReg d = InstrAccess::getDef(ins[i]);
            if (d != NO_REG) defOf[d] = IvSinkDefSite{ b, i };
        }
    }

    std::vector<IvSinkCand> cands;
    for (auto& Lp : cfg.loops) {
        CFGBlock* H = Lp->header;
        if (!H || !H->irBlock) continue;
        const InstrVec& hins = H->irBlock->instructions;
        for (size_t pi = 0; pi < hins.size() && hins[pi].op == OpRegistry::PHI; ++pi) {
            const Instruction& P = hins[pi];
            if (P.rd == NO_REG) continue;
            if (P.callArgs.size() != H->predecessors.size()) continue;
            for (size_t k = 0; k < P.callArgs.size(); ++k)
                if (Lp->contains(H->predecessors[k]))    // the recurrence, not the entry edge
                    cands.push_back(IvSinkCand{ Lp.get(), pi, k });
        }
    }

    bool changed = false;
    // Bounded by the number of loop-carried updates in the function, structurally:
    // `sunk` gains one vreg on every successful sink and a vreg is never moved
    // twice, so no round guard is needed to stop this.
    std::unordered_set<VReg> sunk;
    std::unordered_map<const CFGBlock*, std::set<size_t>> readers;
    for (size_t i = 0; i < cands.size();) {
        CFGBlock* read = nullptr;
        CFGBlock* sank = nullptr;
        const bool did = trySinkCand(fn, cands[i], defOf, sunk, read, sank);
        if (read) {
            readers[read].insert(i);
            for (CFGBlock* s : read->successors) readers[s].insert(i);
        }
        if (!did) { ++i; continue; }
        changed = true;
        // Its block's positions moved; where its defs are the ones the map holds, re-point them.
        const InstrVec& ins = sank->irBlock->instructions;
        for (size_t j = 0; j < ins.size(); ++j) {
            const VReg d = InstrAccess::getDef(ins[j]);
            if (d == NO_REG) continue;
            auto it = defOf.find(d);
            if (it != defOf.end() && it->second.block == sank) it->second.index = j;
        }
        i = *readers[sank].begin();   // non-empty: this candidate read the block it sank in
    }
    return changed;
}

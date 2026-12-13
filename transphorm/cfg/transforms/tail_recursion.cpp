#include <transphorm/cfg/transforms/tail_recursion.h>

#include <inphorm/x64_regs.h>

#include <transphorm/callable_registry.h>   // CallableInfo::ImplKind
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/loops.h>          // LoopInfo: header / backEdgeSources / exitBlocks
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/transforms/block_copy.h>                // copyBlockForPred (return folding)
#include <transphorm/cfg/transforms/cfg_edit.h>                  // cfgMakeBlock / PhiFixup / applyPhiFixups
#include <transphorm/cfg/transforms/cfg_simplify.h>              // mergeBlockIntoPredecessorSSA
#include <transphorm/cfg/transforms/strength_reduce.h>           // reduceConstMultiply (accumulator updates)
#include <transphorm/cfg/transforms/tail_call.h>                 // TailCallOptimization::hasStackArgs
#include <transphorm/cfg/vreg_minter.h>

#include <cstdarg>
#include <cstdio>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// One line of the TRE trace, always naming its function: functions compile in
// parallel, so a line without one lands among other functions' output and reads as
// theirs.
static void treTrace(const Function* fn, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[TRE] %s: %s\n", fn ? fn->name.c_str() : "?", buf);
}

// A self tail call, located. `block` ends `... CALL self ; <return seq> ; RET`.
// One operand of the accumulator form, either a register or an immediate.
struct AccTerm {
    bool present = false;
    bool isImm = false;
    VReg reg = NO_REG;
    int64_t imm = 0;
};

struct SelfTailCall {
    CFGBlock* block = nullptr;
    int callIdx = -1;          // index of the CALL within block->irBlock

    // The accumulator form: the returned value is `a + m * <call result>`, GCC's
    // two-accumulator form (tree-tailcall.cc). Absent `a` means 0, absent `m` means 1,
    // so a plain tail call is just the degenerate case a=0, m=1 and needs no
    // accumulator at all. Both operands are computed BEFORE the call, so they
    // are available on the back edge.
    AccTerm a;
    AccTerm m;
    bool isAccumulator() const { return a.present || m.present; }
};

// f(ins) for each base-case return, until f returns true: a reachable block ending in
// X86_RET that is not one of the `calls`' back edges.
template <typename F>
static void forEachBaseCaseReturn(CFG& cfg, const std::vector<SelfTailCall>& calls, F&& f) {
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock) continue;
        bool isBackEdge = false;
        for (const SelfTailCall& c : calls)
            isBackEdge = isBackEdge || (c.block == blkPtr.get());
        if (isBackEdge) continue;
        auto& ins = blkPtr->irBlock->instructions;
        if (ins.empty() || ins.back().op != Op::X86_RET) continue;
        if (f(ins)) return;
    }
}

// Rotate the loop TRE just built.
//
// TRE leaves a TOP-tested loop -- `entry: jmp header` / `header: phis; guard;
// jcc body` -- so every CALL pays an unconditional jump into the header plus a
// separate test, where clang folds the guard into its entry block and runs a
// bottom-tested self-loop. `rotateLoops` cannot fix this: it runs pre-SSA
// (pipeline.cpp) and `loop_rotation.cpp` has no phi handling at all, while TRE
// is an SSA pass that creates phis. The two can never be ordered to satisfy
// each other, so the rotation has to happen here.
//
// This does NOT need dominance-frontier SSA repair, which is what makes it
// tractable: every phi TRE built already carries BOTH of its incoming values, so
// the exit phi is constructible directly as `phi(entry: entryVal, body: P)`.
//
// Bails on anything outside the shape it can prove: one back edge, a guard that
// is a small pure test (it gets DUPLICATED into the entry), and no use of a
// header phi outside {header, body, exit} -- past that the entry bypass
// un-dominates the phi and real repair would be needed.
static bool rotateTreLoop(CFG& cfg, AnalysisManager& am, CFGBlock* header,
                          CFGBlock* entry, bool trace) {
    auto bail = [&](const char* why) {
        if (trace) treTrace(cfg.function, "rotate: NO -- %s", why);
        return false;
    };
    (void)entry;
    // LoopAnalysis already models header / body / exits / back edges, and every
    // other loop pass reads it. Deriving them here by walking successors would
    // be a second, private notion of the same structure.
    //
    // Invalidate first: TRE has just MINTED this loop, and `cfg.rebuildEdges()`
    // rewires edges without touching the analysis cache -- so a plain getResult
    // hands back the pre-TRE result, in which the loop does not exist. The
    // decision trace said exactly that ("LoopAnalysis found no loop at the TRE
    // header") on every function before this line was added.
    am.invalidate(ChangeKind::Cfg);
    am.getResult<LoopAnalysis>(cfg);
    LoopInfo* L = nullptr;
    for (auto& lp : cfg.loops) if (lp->header == header) { L = lp.get(); break; }
    if (!L) return bail("LoopAnalysis found no loop at the TRE header");
    if (L->backEdgeSources.size() != 1) return bail("more than one back edge");
    if (L->exitBlocks.size() != 1) return bail("not a single-exit loop");
    if (!L->children.empty()) return bail("loop has a nested child");

    CFGBlock* body = L->backEdgeSources[0];
    CFGBlock* exit = L->exitBlocks[0];
    if (!header->irBlock || !body->irBlock || !exit->irBlock) return bail("no ir");
    // The phis move to the header's in-loop successor, which becomes the loop
    // header (LLVM rotateLoop); the latch only gets the guard copy. They are the
    // same block when the loop is {header, body}, but a body with a branch in it
    // runs blocks between the two that read the phis. The new header must be
    // entered from the old one alone so that it dominates the rest of the loop.
    CFGBlock* newHeader = nullptr;
    for (CFGBlock* s : header->successors) {
        if (!L->contains(s)) continue;
        if (newHeader) return bail("header has two in-loop successors");
        newHeader = s;
    }
    if (!newHeader || !newHeader->irBlock) return bail("header has no in-loop successor");
    if (newHeader->predecessors.size() != 1)
        return bail("header's in-loop successor has another predecessor");

    auto& hins = header->irBlock->instructions;
    const size_t nphi = cfgAfterPhis(*header->irBlock);
    if (nphi == 0) return bail("header has no phis");

    // The guard is everything after the phis. It is duplicated into the entry,
    // so keep it small and side-effect free -- LLVM bounds its rotation the same
    // way, by a size threshold on the header it clones.
    for (size_t i = nphi; i < hins.size(); ++i) {
        const Instruction& in = hins[i];
        if (InstrAccess::isFullClobberCall(in.op)) return bail("guard is not pure");
    }
    if (hins.size() - nphi > 6) return bail("guard too large to duplicate");

    // Every header phi must be used only inside the loop or in the exit block.
    // A use further out stops being dominated once entry can bypass the header.
    for (size_t i = 0; i < nphi; ++i) {
        const VReg p = hins[i].rd;
        for (auto& blkPtr : cfg.blocks) {
            CFGBlock* b = blkPtr.get();
            if (!b->reachable || !b->irBlock) continue;
            if (L->contains(b) || b == exit) continue;   // LoopInfo owns "in the loop"
            for (const Instruction& in : b->irBlock->instructions) {
                VRegList uses;
                InstrAccess::getUses(in, uses);
                for (VReg u : uses) if (u == p) return bail("phi used outside the loop");
            }
        }
    }
    // A value the guard defines is used only inside the guard: each of its two copies below gets
    // its own names for them, and a use outside would need a merge of the two (a phi at the new
    // header and at the exit) that this does not build.
    {
        VRegSet guardDefs;
        for (size_t i = nphi; i < hins.size(); ++i) {
            const VReg d = InstrAccess::getDef(hins[i]);
            if (x64::isVirtualReg(d)) guardDefs.insert(d);
        }
        VRegList uses;
        for (auto& blkPtr : cfg.blocks) {
            CFGBlock* b = blkPtr.get();
            if (b == header || !b->reachable || !b->irBlock) continue;   // the header is the guard
            for (const Instruction& in : b->irBlock->instructions) {
                uses.clear();
                InstrAccess::getUses(in, uses);
                for (VReg u : uses) if (guardDefs.count(u)) return bail("a guard value is used outside the guard");
            }
        }
    }
    if (trace) treTrace(cfg.function, "rotate: shape OK (%zu phis, guard %zu)", nphi, hins.size() - nphi);
    long entryPredIdx = -1, bodyPredIdx = -1;
    for (size_t i = 0; i < header->predecessors.size(); ++i) {
        if (header->predecessors[i] == entry) entryPredIdx = static_cast<long>(i);
        if (header->predecessors[i] == body)  bodyPredIdx  = static_cast<long>(i);
    }
    if (entryPredIdx < 0 || bodyPredIdx < 0) return bail("header preds are not {entry, body}");

    struct PhiVals { VReg def; VReg fromEntry; VReg fromBody; };
    std::vector<PhiVals> pv(nphi);
    for (size_t i = 0; i < nphi; ++i) {
        const auto& args = hins[i].callArgs;
        if (args.size() != header->predecessors.size()) return bail("phi arity mismatch");
        pv[i] = { hins[i].rd, args[static_cast<size_t>(entryPredIdx)],
                              args[static_cast<size_t>(bodyPredIdx)] };
    }

    auto& eins = entry->irBlock->instructions;
    auto& bins = body->irBlock->instructions;
    auto& xins = exit->irBlock->instructions;

    std::unordered_map<VReg, VReg> toEntryVal, toBodyVal, toExitPhi;
    for (const PhiVals& p : pv) {
        toEntryVal[p.def] = p.fromEntry;
        toBodyVal[p.def]  = p.fromBody;
    }

    // Only a header phi the exit ACTUALLY READS needs an exit phi. Minting one
    // per header phi regardless manufactures a live-out: the loop counter, which
    // no post-loop code reads, gains a use outside the loop and so pins the loop
    // alive even after its real result has been replaced by a closed form. Read
    // the uses first -- `xins` is still the exit's original body here, with no
    // rotation phis inserted.
    std::vector<bool> readByExit(nphi, false);
    {
        VRegList uses;
        for (const Instruction& in : xins) {
            uses.clear();
            InstrAccess::getUses(in, uses);
            for (VReg u : uses)
                for (size_t i = 0; i < nphi; ++i)
                    if (u == pv[i].def) readByExit[i] = true;
        }
    }

    // Exit phis: the same merge as the header phi, relocated. Leaving via the
    // entry bypass yields the entry value; leaving via the bottom test yields
    // the back-edge value.
    std::vector<PhiFixup> rot;
    size_t nExitPhi = 0;
    // The minter owns the physreg-boundary clamp and the high-water publish -- it
    // cannot mint a name below `kFirstVirtualReg`, which would silently become that
    // machine register (vreg_minter.h).
    VRegMinter minter(cfg);
    for (size_t i = 0; i < nphi; ++i) {
        if (!readByExit[i]) continue;
        VReg e = minter.mintLike(pv[i].def);
        toExitPhi[pv[i].def] = e;
        xins.insert(xins.begin() + static_cast<long>(nExitPhi),
                    Instr::phi(e, std::vector<VReg>{}));
        PhiFixup f; f.block = exit->irBlock; f.idx = static_cast<int>(nExitPhi);
        f.edges.push_back({entry->irBlock, pv[i].fromEntry});
        f.edges.push_back({body->irBlock,  pv[i].fromBody});
        rot.push_back(std::move(f));
        ++nExitPhi;
    }
    for (size_t k = nExitPhi; k < xins.size(); ++k)
        xins[k] = cfgCloneRemap(xins[k], toExitPhi);

    // Move the phis into the new header, entered from the entry and the latch.
    auto& nins = newHeader->irBlock->instructions;
    for (size_t i = 0; i < nphi; ++i) {
        nins.insert(nins.begin() + static_cast<long>(i), hins[i]);
        PhiFixup f; f.block = newHeader->irBlock; f.idx = static_cast<int>(i);
        f.edges.push_back({entry->irBlock, pv[i].fromEntry});
        f.edges.push_back({body->irBlock,  pv[i].fromBody});
        rot.push_back(std::move(f));
    }

    // Both terminators become a copy of the guard: the entry copy tests the
    // pre-loop values, the body copy tests what the next iteration would carry.
    // Each copy names the values it defines afresh (cfgMintDef): with the header's
    // names kept, every guard def was defined twice, which is not SSA, and the
    // allocator, whose dead-def rule takes one def per value, gave a dead `r = 0`
    // copied into the latch the register of a value live across it (fact_wrap at
    // -O0, once the remat hoist stopped moving the constant out of the loop).
    const std::vector<Instruction> guard(hins.begin() + static_cast<long>(nphi), hins.end());
    auto appendGuardCopy = [&](std::vector<Instruction>& to, std::unordered_map<VReg, VReg> M) {
        for (const Instruction& g : guard) {
            cfgMintDef(g, M, minter);
            to.push_back(cfgCloneRemap(g, M));
        }
    };
    if (!eins.empty()) eins.pop_back();
    appendGuardCopy(eins, toEntryVal);
    if (!bins.empty()) bins.pop_back();
    appendGuardCopy(bins, toBodyVal);

    // RETURN, not a jump to the exit: a jump keeps this block a PREDECESSOR and
    // the exit phis gain a third incoming edge with no value for it.
    hins.clear();
    Instruction deadRet; deadRet.op = Op::X86_RET;
    hins.push_back(deadRet);

    cfg.rebuildEdges();
    applyPhiFixups(rot);
    if (trace) treTrace(cfg.function, "rotate: DONE (%zu phis moved)", nphi);
    return true;
}

// Is `in` part of the return sequence that may sit between a tail CALL and the
// RET? Only value movement of the call's own result and frame teardown qualify:
// anything that COMPUTES disqualifies the call, because a loop back-edge would
// skip it.
//
// NOT shared with tail_call_lower's backward scan, deliberately. That pass asks
// the same question at a LATER stage, where the result already sits in RAX and
// the only value movement left is the in-place `movx rax, eax`. Here, pre-
// regalloc, the result is a vreg and the moves toward RAX are still explicit, so
// this predicate is strictly looser. Merging them would need a stage parameter
// that makes both harder to read for no shared behaviour -- the overlap is the
// epilogue-op list, which is three lines.
// Op-only shape test, for the BACKWARD scan that is still looking for the CALL.
// It cannot use the strict test below because the call's result register is not
// known until the CALL is found -- and the very first instruction above a RET is
// usually the extension OF that result, so a strict test would reject every tail
// call before finding one. Registers are validated by the forward pass once the
// result is in hand.
static bool mayBeReturnSeqShape(const Instruction& in) {
    switch (in.op) {
        case Op::MOVX_RR: case Op::MOV_RR: case Op::COPY:
        case Op::ADD_RI:  case Op::POP_R:
        // T2: an accumulator step also sits between the call and the return.
        // The backward scan is op-only (the call's result is not known yet), so
        // it must let these through; walkAccumulatorChain below is what decides
        // whether they really are `a + m * <call result>`.
        case Op::ADD_RR:  case Op::IMUL_RR: case Op::IMUL_RI:
        // SUB/NEG for the same reason: `f(n-1) - f(n-2)` reaches here as
        // `sub ; neg`, which is the `a + (-1)*call` form once the sign is
        // tracked. Letting them past an OP-ONLY scan decides nothing -- the
        // chain walk still has to prove the operands are right.
        case Op::SUB_RR:  case Op::SUB_RI:  case Op::NEG_R:
        // StrengthReduction has already turned `x*3|5|9` into a scaled LEA by
        // the time this runs, so LEA_R is a normal link in an accumulator chain.
        case Op::LEA_R:
            return true;
        default:
            return in.op == OpRegistry::NOP;
    }
}

static bool isReturnSeq(const Instruction& in, VReg callResult);

// Walk the value chain from the call's result to the value that is returned,
// recognizing GCC's `a + m * f(...)` accumulator form. `cur` tracks the vreg
// holding `a + m * callResult` as the chain is consumed.
//
// Accepts at most one multiply and one add, which is exactly the canonical form
// -- `n * f(n-1)` (a absent), `n + f(n-1)` (m absent), `a + m * f(n-1)` (both).
// A longer chain would need `a` and `m` MATERIALIZED with real instructions
// rather than read off an operand, and neither reference compiler goes further.
//
// Every non-call operand must be defined BEFORE the call: the back edge re-reads
// it, so a value produced after the call (from the call's own result) would be
// circular. Enforced by `definedBeforeCall`.
// `stopIdx` names the instruction the walk was on when it returned false, or ins.size()
// when the chain read through but its signs cannot be represented -- for the trace.
static bool walkAccumulatorChain(const std::vector<Instruction>& ins,
                                 size_t callIdx, VReg callResult,
                                 SelfTailCall& out, VReg& cur, size_t& stopIdx) {
    // A vreg is usable as `a`/`m` only if its def precedes the CALL.
    auto definedBeforeCall = [&](VReg v) {
        if (v == NO_REG) return false;
        if (x64::isPhysicalIndex(v)) return false;   // physregs: not a plain SSA value
        for (size_t i = 0; i < callIdx; ++i)
            if (InstrAccess::getDef(ins[i]) == v) return true;
        // A parameter (or any value defined in a dominating block) has no def
        // here; that is fine -- what must not happen is a def AFTER the call.
        for (size_t i = callIdx; i < ins.size(); ++i)
            if (InstrAccess::getDef(ins[i]) == v) return false;
        return true;
    };

    // SUBTRACTION AND NEGATION, carried as signs rather than as extra terms.
    //
    // `f(n-1) - f(n-2)` IS the canonical form -- it is `a + m*call` with
    // a = f(n-1) and m = -1 -- but it does not ARRIVE that way. The chain handed
    // to us is `sub eax, edi ; neg eax`, so the shape is only visible if the
    // walk tracks which side of the subtraction the running value sits on. The
    // recorded classification of tre_sub as un-transformable ("not associative /
    // commutative, no identity") is about naive REASSOCIATION; with the sign
    // tracked, the two-accumulator update rule below handles it unchanged, and
    // gcc emits precisely that -- `imul eax, r13d ; neg r13d`, an alternating
    // m_acc -- rather than eliminating the recursion.
    //
    // Signs are applied to the STORED terms at the end, not as they are seen: a
    // later NEG flips both, and a sign already folded into a.imm could not then
    // be un-flipped. A sign that cannot be represented on the term it lands on
    // (a negated REGISTER needs a materialized `neg` that the back edge does not
    // have) is refused rather than approximated.
    bool aNeg = false, mNeg = false;

    cur = callResult;
    for (size_t i = callIdx + 1; i + 1 < ins.size(); ++i) {
        stopIdx = i;
        const Instruction& in = ins[i];
        if (isReturnSeq(in, cur)) {
            // A plain copy forwards the running value: a second copy reads the first
            // one's result, not the call's (a folded return block hands it on twice).
            if (InstrAccess::copySource(in) == cur && x64::isVirtualReg(in.rd)) cur = in.rd;
            continue;
        }

        // -(a + m*call): negate both. An absent m means 1, so this is what MINTS
        // m = -1 for the `x - f(...)` shape.
        if (in.op == Op::NEG_R && in.rs1 == cur) {
            aNeg = !aNeg;
            mNeg = !mNeg;
            cur = in.rd;
            continue;
        }

        // `cur - X` negates the addend; `X - cur` negates everything already
        // accumulated and takes X as the addend.
        if (in.op == Op::SUB_RR || in.op == Op::SUB_RI) {
            // One add term only. An m already present is FINE and is the
            // canonical order -- `m*call - X` is `-X + m*call`, the same form
            // an ADD after a MUL produces.
            if (out.a.present) return false;
            if (in.op == Op::SUB_RI) {
                if (in.rs1 != cur) return false;
                out.a.present = true; out.a.isImm = true; out.a.imm = in.imm;
                aNeg = !aNeg;
            } else if (in.rs1 == cur) {
                if (!definedBeforeCall(in.rs2)) return false;
                out.a.present = true; out.a.reg = in.rs2;
                aNeg = !aNeg;
            } else if (in.rs2 == cur) {
                if (!definedBeforeCall(in.rs1)) return false;
                out.a.present = true; out.a.reg = in.rs1;
                mNeg = !mNeg;
            } else {
                return false;
            }
            cur = in.rd;
            continue;
        }

        // StrengthReduction runs BEFORE this pass and rewrites the small
        // constant multiplies into LEAs (`x*5` -> `lea rd,[x + x*4]`), so the
        // chain arrives in LEA form and must be read here too -- otherwise
        // improving the multiply silently disables the transform that consumes
        // it, which is exactly what happened to tre_horner.
        //
        //   lea rd, [c + c*s]  (rs1 == rs2 == cur, disp 0) : cur * (1 + s)
        //   lea rd, [c + k]    (no index)                  : cur + k
        //   lea rd, [c + x]    (index is another reg)      : cur + x
        if (in.op == Op::LEA_R && in.rd != physGpr(x64::RSP)) {
            const MemOperand addr = memOperand(in);
            const RegAddr* r = std::get_if<RegAddr>(&addr);
            if (!r) return false;                         // a stack object's address
            const int s = r->scale;
            if (r->base == cur && r->index == cur && r->disp == 0 &&
                (s == 2 || s == 4 || s == 8)) {
                if (out.a.present) return false;          // mul must precede add
                if (out.m.present) return false;
                out.m.present = true; out.m.isImm = true; out.m.imm = 1 + s;
                cur = in.rd;
                continue;
            }
            if (r->base == cur && r->index == NO_REG) {
                if (out.a.present) return false;
                out.a.present = true; out.a.isImm = true; out.a.imm = r->disp;
                cur = in.rd;
                continue;
            }
            VReg other = NO_REG;
            if (r->base == cur && r->index != NO_REG && s <= 1) other = r->index;
            else if (r->index == cur && s <= 1)                 other = r->base;
            if (other != NO_REG && r->disp == 0 && definedBeforeCall(other)) {
                if (out.a.present) return false;
                out.a.present = true; out.a.reg = other;
                cur = in.rd;
                continue;
            }
            return false;
        }

        const bool mulR = (in.op == Op::IMUL_RR);
        const bool addR = (in.op == Op::ADD_RR);
        const bool mulI = (in.op == Op::IMUL_RI);
        // ADD_RI on the frame pointer is teardown and was already claimed by
        // isReturnSeq above, so reaching here means a genuine `+ imm` term.
        const bool addI = (in.op == Op::ADD_RI && in.rd != physGpr(x64::RSP));
        if (!mulR && !addR && !mulI && !addI) return false;

        AccTerm term;
        if (mulI || addI) {
            if (in.rs1 != cur) return false;
            term.present = true; term.isImm = true; term.imm = in.imm;
        } else {
            // One operand must be the running value, the other the coefficient.
            VReg other = NO_REG;
            if (in.rs1 == cur)      other = in.rs2;
            else if (in.rs2 == cur) other = in.rs1;
            else return false;
            if (!definedBeforeCall(other)) return false;
            term.present = true; term.reg = other;
        }

        const bool isMul = (mulR || mulI);
        // ORDER MATTERS. `a + m*call` requires the multiply to consume the call
        // result FIRST. A multiply seen after an add would be `(call + a) * m`,
        // which is `m*a + m*call` -- a different `a`, and silently accepting it
        // would miscompile. Reject rather than try to fold it.
        if (isMul && out.a.present) return false;
        AccTerm& slot = isMul ? out.m : out.a;
        if (slot.present) return false;      // only one of each -- see above
        slot = term;
        cur = in.rd;
    }

    stopIdx = ins.size();
    // Resolve the signs onto the terms. An immediate absorbs one; a register
    // cannot, since negating it needs an instruction on a path that has none.
    // A negated m with no m present becomes the literal -1, which is the whole
    // point -- that is the multiplier `a - f(...)` carries.
    if (aNeg && out.a.present) {
        if (!out.a.isImm) return false;
        out.a.imm = -out.a.imm;
    }
    if (mNeg) {
        if (!out.m.present) {
            out.m.present = true; out.m.isImm = true; out.m.imm = -1;
        } else if (out.m.isImm) {
            out.m.imm = -out.m.imm;
        } else {
            return false;
        }
    }
    return true;
}

// The last CALL before `end`, with only return-sequence shapes between it and `end`:
// its index, -1 when there is no call, -2 when other work sits after the last call.
static int trailingCallIdx(const std::vector<Instruction>& ins, size_t end) {
    for (size_t i = end; i-- > 0;) {
        if (ins[i].op == OpRegistry::CALL) return static_cast<int>(i);
        if (!mayBeReturnSeqShape(ins[i])) return -2;
    }
    return -1;
}

// A direct call of a Phorm function that is `fn` itself.
static bool isDirectSelfCall(const Instruction& call, const Function* fn) {
    return call.callTarget && call.callTarget->kind == CallableInfo::ImplKind::FUNCTION &&
           linkedFunction(call.callTarget) == fn;
}

static bool isReturnSeq(const Instruction& in, VReg callResult) {
    if (in.op == OpRegistry::NOP) return true;
    // Frame teardown: `add rsp, N` / `mov rsp, rbp`.
    if (in.op == Op::ADD_RI && in.rd == physGpr(x64::RSP)) return true;
    if (in.op == Op::MOV_RR && in.rd == physGpr(x64::RSP)) return true;
    if (in.op == Op::POP_R) return true;
    // Moving the call's result toward RAX, possibly through an extension.
    if (in.op == Op::MOVX_RR || InstrAccess::copySource(in) != NO_REG) {
        // Either it reads the result (or something already derived from it), or
        // it is the in-place RAX canonicalization `movx rax, eax`.
        if (in.rs1 == callResult) return true;
        if (in.rd == physGpr(x64::RAX) && in.rs1 == physGpr(x64::RAX)) return true;
        if (in.rd == physGpr(x64::RAX)) return true;   // `mov rax, <derived>`
    }
    return false;
}

// Find every self tail call. Query-only: reads the CFG, mutates nothing.
//
// Reports a verdict PER CANDIDATE, not one aggregate reason per function. An
// aggregate cannot say which guard fired on which block, and the paths that
// `continue` without setting one silently report whatever the previous block
// left behind -- which is how `tre_escape` first read as "no self tail call"
// when it in fact has one that a post-call load disqualifies.
static void findSelfTailCalls(CFG& cfg, std::vector<SelfTailCall>& out,
                              bool trace) {
    Function* fn = cfg.function;
    auto note = [&](const CFGBlock* b, const char* verdict) {
        if (!trace) return;
        treTrace(fn, "%-24s %s", blockId(b).c_str(), verdict);
    };

    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->irBlock) continue;
        auto& instrs = blkPtr->irBlock->instructions;
        if (instrs.empty() || instrs.back().op != Op::X86_RET) continue;
        if (!blkPtr->reachable) {
            note(blkPtr.get(), "returning block marked unreachable (skipped)");
            continue;
        }

        // Walk back from the RET over the return sequence to the CALL.
        const int callIdx = trailingCallIdx(instrs, instrs.size() - 1);
        if (callIdx == -2) {
            // Something real sits between the last call and the return. Only
            // interesting if this block HAS a call; a plain returning block is
            // not a candidate and would be noise.
            for (size_t i = instrs.size(); i-- > 0; )
                if (instrs[i].op == OpRegistry::CALL) {
                    note(blkPtr.get(), "compute-after-call (work follows the call)");
                    break;
                }
            continue;
        }
        if (callIdx < 0) continue;   // returning block with no call at all

        const Instruction& call = instrs[static_cast<size_t>(callIdx)];
        const VReg result = call.callResult;
        if (!call.callTarget ||
            call.callTarget->kind != CallableInfo::ImplKind::FUNCTION) {
            note(blkPtr.get(), "not-a-direct-phorm-callee (intrinsic/extern/synthetic)");
            continue;
        }
        if (!isDirectSelfCall(call, fn)) {
            // An ordinary or mutual tail call. tail_call_lower still gets it.
            note(blkPtr.get(), "not-self (tail call to another function)");
            continue;
        }

        // Everything between CALL and RET must be either pure return movement
        // (the plain form) or the `a + m * <call result>` accumulator chain. A DROP
        // (RAII cleanup) is neither, and lands in the reject below: it is real
        // work and a back edge would skip it.
        SelfTailCall cand{blkPtr.get(), callIdx, {}, {}};
        VReg chainEnd = NO_REG;
        size_t stopIdx = 0;
        if (!walkAccumulatorChain(instrs, static_cast<size_t>(callIdx), result,
                                  cand, chainEnd, stopIdx)) {
            const std::string at = stopIdx < instrs.size() ? renderInstr(instrs[stopIdx])
                                                           : std::string("sign not representable");
            note(blkPtr.get(), ("compute-after-call (not an `a + m*f()` chain), stopped at: " + at).c_str());
            continue;
        }
        if (cand.isAccumulator()) {
            // Integer only. FP `+`/`*` are not associative, so reassociating
            // across the recursion changes the RESULT -- both references refuse
            // it absent a fast-math flag, and bench/kernels/recur.phorm's
            // `tre_fp` exists to catch exactly this.
            const Instruction& mulAdd = instrs[static_cast<size_t>(callIdx) + 1];
            if (call.isResultFP() || mulAdd.isRdFP() || mulAdd.isRsFP()) {
                note(blkPtr.get(), "accumulator is floating point (not associative)");
                continue;
            }
        }

        // A call whose overflow args are already stored has written its outgoing
        // slots. An unlowered one has not, and never will: the call becomes a jump
        // and its args reach the header phis as vregs, so the argument COUNT is no
        // bar -- gcc applies its arg-location tests to sibcalls only, not to tail
        // recursion, and LLVM's TRE has none.
        if (call.hasFlag(FLAG_CALL_OVERFLOW_LOWERED)) {
            note(blkPtr.get(), "stack-passed-args (already lowered)");
            continue;
        }
        // The address of a local reaching the call means the callee may still be
        // reading our frame; reusing it is exactly what must not happen. Cheap
        // last-def check first -- the function-wide gate in the caller is what
        // makes this sound, see `functionMaterializesFrameAddress`.
        if (TailCallOptimization::hasStackArgs(cfg, instrs, static_cast<size_t>(callIdx))) {
            note(blkPtr.get(), "frame-address-arg");
            continue;
        }
        note(blkPtr.get(), cand.isAccumulator() ? "SELF TAIL CALL (accumulator)"
                                                : "SELF TAIL CALL");
        out.push_back(cand);
    }
}

// The blunt function-wide frame-address gate lives with the tail-call pass
// (TailCallOptimization::functionMaterializesFrameAddress) -- TRE and the
// sibcall lowering need the identical property for the identical reason, and
// two copies is how they drifted apart in the first place.

// LLVM TailRecursionEliminator::processBlock: a self call whose block ends `jmp R`, R
// holding only phis and the return sequence, is a tail call once R is folded into the
// call's block (FoldReturnIntoUncondBranch). That is the shape inlining leaves: inlined
// `return f(x)` reaches the return through the inlined `if`'s merge phi, and
// findSelfTailCalls, which needs the call and the RET in one block, saw no candidate
// (call_shapes' is_even after is_odd inlined: one jmp-to-entry per level). R is copied
// for that predecessor (copyBlockForPred) and the copy spliced onto it.
static bool foldReturnsIntoSelfCallPreds(CFG& cfg, AnalysisManager& am, bool trace) {
    Function* fn = cfg.function;
    auto isReturnBlock = [](const CFGBlock* R) {
        const auto& ins = R->irBlock->instructions;
        if (ins.empty() || ins.back().op != Op::X86_RET) return false;
        for (size_t i = 0; i + 1 < ins.size(); ++i)
            if (ins[i].op != OpRegistry::PHI && !mayBeReturnSeqShape(ins[i])) return false;
        return true;
    };
    auto endsInSelfCall = [&](const CFGBlock* P) {
        const auto& ins = P->irBlock->instructions;
        if (ins.empty() || ins.back().op != Op::X86_JMP) return false;
        const int c = trailingCallIdx(ins, ins.size() - 1);
        return c >= 0 && isDirectSelfCall(ins[static_cast<size_t>(c)], fn);
    };
    // A merge holding only phis, entered from a self call's block: the return is folded
    // into it first, so a nested `else if` (two merges deep) unwinds one level per fold,
    // as LLVM's SimplifyCFG folds such a block into its successor ahead of TRE.
    auto isSelfCallForwarder = [&](const CFGBlock* F) {
        const auto& ins = F->irBlock->instructions;
        if (ins.empty() || ins.back().op != Op::X86_JMP) return false;
        for (size_t i = 0; i + 1 < ins.size(); ++i)
            if (ins[i].op != OpRegistry::PHI && ins[i].op != OpRegistry::NOP) return false;
        for (const CFGBlock* p : F->predecessors)
            if (p->irBlock && endsInSelfCall(p)) return true;
        return false;
    };
    // One round folds every candidate a single scan finds whose blocks no earlier pick of
    // the round shares (so each blockCopyDecline verdict still holds when its copy is made:
    // a copy edits only its own P and R), then merges once. Rounds so follow the nesting
    // depth (a forwarder unwinds one level per round), not the number of folds. Two self calls sharing a
    // return block fold in successive rounds.
    bool folded = false;
    for (;;) {
        std::vector<std::pair<CFGBlock*, CFGBlock*>> picks;
        std::unordered_set<const CFGBlock*> used;
        std::vector<std::pair<CFGBlock*, CFGBlock*>> unreached;   // for the trace
        for (auto& bp : cfg.blocks) {
            CFGBlock* b = bp.get();
            if (!b->reachable || !b->irBlock || b->successors.size() != 1) continue;
            CFGBlock* s = b->successors[0];
            if (s == b || !s->irBlock) continue;
            const bool selfCall = endsInSelfCall(b);
            if (!selfCall && !isSelfCallForwarder(b)) continue;
            if (!isReturnBlock(s)) {
                if (selfCall) unreached.push_back({b, s});
                continue;
            }
            if (used.count(b) || used.count(s)) continue;   // the next round's
            if (const char* why = blockCopyDecline(b, s, 16)) {
                if (trace) treTrace(fn, "%-24s return block not folded: %s", blockId(b).c_str(), why);
                continue;
            }
            picks.push_back({b, s});
            used.insert(b);
            used.insert(s);
        }
        if (picks.empty()) {
            if (trace)
                for (const auto& [b, s] : unreached)
                    treTrace(fn, "%-24s self call reaches its return through %s, not a return block",
                             blockId(b).c_str(), blockId(s).c_str());
            break;
        }
        std::optional<MentionIndex> mentions;   // built at the round's first copy
        std::optional<VRegMinter> minter;
        std::vector<BasicBlock*> foldedIr;
        for (const auto& [P, R] : picks) {
            if (trace) treTrace(fn, "%-24s return block %s folded into it", blockId(P).c_str(),
                                blockId(R).c_str());
            foldedIr.push_back(P->irBlock);
            // A return block P alone enters needs no copy, only the merge.
            if (R->predecessors.size() <= 1) continue;
            if (!mentions) {
                am.getResult<LoopAnalysis>(cfg);   // kept current by each copy
                mentions.emplace(cfg);
                minter.emplace(cfg);
            }
            copyBlockForPred(cfg, am, *mentions, *minter, P, R, ".tret", "TRE");
        }
        // Fused before the next search: left as `jmp copy`, P matches again.
        mergeBlockIntoPredecessorSSA(cfg);
        am.invalidate(ChangeKind::Cfg);
        for (BasicBlock* pIr : foldedIr)
            if (pIr->instructions.empty() || pIr->instructions.back().op != Op::X86_RET)
                throw std::logic_error("TRE return folding: " + std::string(pIr->label.c_str()) +
                                       " does not end in the folded return");
        folded = true;
    }
    return folded;
}

// One TRE rewrite of a function already found eligible: the former locals of
// tailRecursionToLoop, with each phase of the transform a method.
struct TreTransform {
    CFG& cfg;
    Function* fn = nullptr;
    std::vector<SelfTailCall>& calls;
    bool trace = false;
    CFGBlock* entry = nullptr;
    InstrVec& entryIns;
    NewCfgBlock header = {nullptr, nullptr};
    size_t nparams = 0;
    std::vector<bool> varies = {};
    std::vector<VReg> phiOf = {};
    std::vector<int> phiIdxOf = {};
    std::vector<PhiFixup> fixups = {};
    size_t numPhis = 0;
    // ONE minter for this whole transform -- see the note at the exit-phi mint
    // earlier in this file.
    VRegMinter minter;
    std::unordered_map<VReg, VReg> paramToPhi = {};
    std::vector<std::vector<VReg>> backEdgeArg = {};
    bool anyAcc = false;
    bool anyMul = false;
    VReg aAccPhi = NO_REG;
    VReg mAccPhi = NO_REG;
    VReg aInit = NO_REG;
    VReg mInit = NO_REG;
    uint8_t accSz = 8;
    VReg accSrc = NO_REG;

    TreTransform(CFG& cfg_, std::vector<SelfTailCall>& calls_, bool trace_)
        : cfg(cfg_), fn(cfg_.function), calls(calls_), trace(trace_), entry(cfg_.entry),
          entryIns(cfg_.entry->irBlock->instructions),
          nparams(cfg_.function->paramVirtRegs.size()), minter(cfg_) {}

    // The frame setup stays in the entry block; the rest moves into a new header.
    void splitEntryIntoHeader();
    // Which parameters differ between iterations (those alone get a phi).
    void findVaryingParams();
    // One header phi per varying parameter.
    void mintParamPhis();
    // Rewrite uses of each parameter to its phi outside the entry and the phis.
    void rewriteParamUsesToPhis();
    // The header replaces the entry as predecessor of the entry's successors.
    void recordEntrySuccessorFixups();
    // Copy every back-edge argument into its own fresh temp in the latch.
    void materializeBackEdgeArgs();
    // The phi fixups of the parameter phis: entry value plus one value per back edge.
    void recordParamPhiFixups();
    // Fresh vreg of the accumulators' class (the return value's width and class).
    VReg mintAcc();
    // T2: the accumulator phis, their identity seeds, and the width/class scan.
    void mintAccumulatorPhis();
    // T2: the per-back-edge accumulator updates and their phi fixups.
    void emitAccumulatorUpdates();
    // T2: every base-case return yields `a_acc + x * m_acc`.
    void foldAccumulatorsIntoReturns();
    // Replace each self call (and the return sequence after it) with a jump to the header.
    void replaceCallsWithBackEdges();
};

bool tailRecursionToLoop(CFG& cfg, AnalysisManager& am) {
    static const bool enabled = kTre.asBool();
    if (!enabled) return false;
    Function* fn = cfg.function;
    if (!fn || !cfg.entry || fn->paramVirtRegs.empty()) return false;

    static const bool trace = kTreTrace.asBool();

    std::vector<SelfTailCall> calls;
    // Header first, so the per-candidate lines below it are attributable. A
    // function with no returning-block-with-a-call prints only this line.
    if (trace) treTrace(fn, "considered");
    static const bool foldReturns = kTreFoldReturn.asBool();
    const bool foldedReturns = foldReturns && foldReturnsIntoSelfCallPreds(cfg, am, trace);
    findSelfTailCalls(cfg, calls, trace);

    // A folded return changed the CFG whatever is decided below, so every exit says so.
    if (calls.empty()) return foldedReturns;

    if (TailCallOptimization::functionMaterializesFrameAddress(cfg, /*ignoreFrameSetup*/ true)) {
        if (trace)
            treTrace(fn, "=> REJECT (function materializes a frame address)");
        return foldedReturns;
    }

    // A parameter with no virtual register (NO_REG) cannot be carried by a phi,
    // so the whole function is out: the back edge could not supply its value.
    for (VReg p : fn->paramVirtRegs) {
        if (p == NO_REG) {
            if (trace)
                treTrace(fn, "=> REJECT (a parameter has no vreg to carry)");
            return foldedReturns;
        }
    }
    // Every self tail call must pass the same argument count as the function has
    // parameters, or a phi would be left without an incoming value.
    for (const SelfTailCall& c : calls) {
        const Instruction& call = c.block->irBlock->instructions[static_cast<size_t>(c.callIdx)];
        if (call.callArgs.size() != fn->paramVirtRegs.size()) {
            if (trace)
                treTrace(fn, "=> REJECT (arg count %zu != %zu params)", call.callArgs.size(),
                         fn->paramVirtRegs.size());
            return foldedReturns;
        }
    }

    if (trace)
        treTrace(fn, "=> ELIGIBLE: %zu self tail call(s), %zu param(s)", calls.size(),
                 fn->paramVirtRegs.size());

    // ---- Transform (all queries above, all edits below) ----------------------
    TreTransform t(cfg, calls, trace);
    t.splitEntryIntoHeader();
    t.findVaryingParams();
    t.mintParamPhis();
    t.rewriteParamUsesToPhis();
    t.recordEntrySuccessorFixups();
    t.materializeBackEdgeArgs();
    t.recordParamPhiFixups();

    for (const SelfTailCall& c : calls) {
        t.anyAcc = t.anyAcc || c.isAccumulator();
        t.anyMul = t.anyMul || c.m.present;
    }
    if (t.anyAcc) {
        t.mintAccumulatorPhis();
        t.emitAccumulatorUpdates();
        t.foldAccumulatorsIntoReturns();
    }
    t.replaceCallsWithBackEdges();

    cfg.rebuildEdges();
    applyPhiFixups(t.fixups);

    if (trace)
        std::fprintf(stderr,
                     "[TRE]   => REWROTE: header=%s, %zu phi(s) of %zu param(s), "
                     "%zu back edge(s)\n",
                     blockId(t.header.cfgb).c_str(), t.numPhis, t.nparams, calls.size());

    static const bool treRotate = kTreRotate.asBool();
    if (treRotate) rotateTreLoop(cfg, am, t.header.cfgb, t.entry, trace);
    return true;
}

void TreTransform::splitEntryIntoHeader() {
    // Split point: the frame setup stays in the entry block so it runs ONCE.
    // LLVM's rule -- it moves fixed-size allocas to the new entry for exactly
    // this reason; leaving them inside the loop would re-allocate every
    // iteration and grow the frame without bound.
    size_t split = 0;
    while (split < entryIns.size()) {
        const Instruction& in = entryIns[split];
        // InstrAccess::isFrameManagement owns this set now -- the purity
        // inference asks the identical question ("is this only the frame"), and
        // two copies of a register-dependent predicate is how they drift. It
        // also covers the epilogue ops, which cannot appear in a FORWARD scan
        // from the entry, so the split point is unchanged.
        if (!InstrAccess::isFrameManagement(in)) break;
        ++split;
    }

    header = cfgMakeBlock(cfg, "tailrecurse");

    // Move everything after the frame setup into the header, then point the
    // entry at it. The header inherits the entry's original terminators.
    header.ir->instructions.assign(entryIns.begin() + static_cast<long>(split),
                                   entryIns.end());
    entryIns.erase(entryIns.begin() + static_cast<long>(split), entryIns.end());
    entryIns.push_back(Instr::jmp(header.ir));
}

void TreTransform::findVaryingParams() {
    // A PHI ONLY FOR A PARAMETER THAT ACTUALLY VARIES.
    //
    // A parameter every self-call passes through unchanged holds the same value
    // on every iteration, so a phi for it is trivially redundant: `phi(p, p)`.
    // It is not free. Until the copies are cleaned up it is a phi-shaped def
    // INSIDE the loop, and passes that ask "is this loop-invariant" answer
    // structurally -- `collectBoundChain` rejects any phi outright, so
    // `tre_walk`'s bound `hi` read as loop-variant, the affine-IV recognizer
    // declined the loop, and Ssa::Unroll skipped it entirely. That is the whole
    // reason tre_walk shipped one element per iteration where both references
    // unroll it.
    //
    // BOTH REFERENCES DO IT THIS WAY, checked in their own dumps rather than
    // assumed. gcc's tailr1 for tre_walk emits `lo_11 = PHI <lo_5(D), _9>` and
    // NOTHING for `p`/`hi`, which stay `p_13(D)` / `hi_12(D)` -- the incoming
    // parameter. LLVM likewise leaves `%0` and `%2` as the raw arguments and
    // phis only the induction variables. Neither cleans up trivial phis after
    // TRE, because neither creates them. The control is tre_gcd, where both
    // parameters genuinely permute and gcc emits a phi for BOTH.
    // "Unchanged" is asked through InstrAccess::traceCopyOrigin -- the shared
    // copy-follow TCO, the affine-IV recognizer and the regalloc marshal hint
    // all use -- rather than a raw operand comparison, so a parameter that
    // reaches the call THROUGH a marshalling copy still reads as unchanged.
    // The def-lookup is the part that legitimately differs per caller (the
    // header says so), and here it is the call's own block, matching
    // tail_call.cpp's stack-arg detection.
    varies.assign(nparams, false);
    for (const SelfTailCall& c : calls) {
        const auto& ins = c.block->irBlock->instructions;
        const size_t callAt = static_cast<size_t>(c.callIdx);
        auto findDef = [&](VReg reg) -> const Instruction* {
            for (size_t k = callAt; k-- > 0; )
                if (InstrAccess::getDef(ins[k]) == reg) return &ins[k];
            return nullptr;
        };
        const auto& cargs = ins[callAt].callArgs;
        for (size_t i = 0; i < nparams; ++i) {
            if (varies[i]) continue;
            if (i >= cargs.size()) { varies[i] = true; continue; }
            if (InstrAccess::traceCopyOrigin(cargs[i], findDef) != fn->paramVirtRegs[i])
                varies[i] = true;
        }
    }
}

void TreTransform::mintParamPhis() {
    // One phi per parameter, at the top of the header, carrying that parameter
    // across iterations. Minted off the function's high-water mark -- the shared
    // counter every other minter uses; a private computeMaxVReg cursor leaves the
    // vreg outside the universe vreg_audit and region_map size from it.
    phiOf.assign(nparams, NO_REG);
    phiIdxOf.assign(nparams, -1);
    for (size_t i = 0; i < nparams; ++i) {
        if (!varies[i]) continue;
        // The phi merges parameter i's entry value with its back-edge value,
        // so it holds a value of that parameter's type -- and its class.
        VReg phiReg = minter.mintLike(fn->paramVirtRegs[i]);
        phiOf[i] = phiReg;
        // The phis occupy the first `numPhis` slots of the header, so a SKIPPED
        // parameter renumbers the ones after it -- PhiFixup::idx is a header
        // instruction index, not a parameter index.
        phiIdxOf[i] = static_cast<int>(numPhis);
        // Placeholder inputs; applyPhiFixups orders them against the rebuilt
        // predecessor list below.
        header.ir->instructions.insert(
            header.ir->instructions.begin() + static_cast<long>(numPhis),
            Instr::phi(phiReg, std::vector<VReg>{}));
        ++numPhis;
    }
}

void TreTransform::rewriteParamUsesToPhis() {
    // Rewrite uses of each parameter to its phi, everywhere EXCEPT the entry
    // block (whose only remaining content is the frame setup and the new jmp)
    // and except the phis themselves, whose entry-edge input must stay the
    // original parameter register.
    for (size_t i = 0; i < nparams; ++i)
        if (phiOf[i] != NO_REG) paramToPhi[fn->paramVirtRegs[i]] = phiOf[i];
    for (auto& blkPtr : cfg.blocks) {
        if (!blkPtr->reachable || !blkPtr->irBlock || blkPtr.get() == entry) continue;
        auto& ins = blkPtr->irBlock->instructions;
        for (size_t k = 0; k < ins.size(); ++k) {
            if (blkPtr->irBlock == header.ir && k < numPhis) continue;   // the phis
            ins[k] = cfgCloneRemap(ins[k], paramToPhi);
        }
    }
}

void TreTransform::recordEntrySuccessorFixups() {
    // The entry's terminator moved into the header, so every successor that had the entry
    // as a predecessor now has the header instead, and its phis must take the entry edge's
    // value on the header edge (a rewired edge that replaces another inherits its phi
    // value). A function whose first statement is (or inlines) a loop puts
    // a loop header there. Recorded AFTER the parameter rewrite, so a parameter flowing in on
    // that edge is already its phi -- recorded before, applyPhiFixups would restore the
    // incoming parameter and every iteration would restart from it -- and BEFORE
    // rebuildEdges, while callArgs still line up with the old predecessor lists.
    const size_t firstEntrySuccFixup = fixups.size();
    recordPhiFixups(entry->successors, "tre-entry-successor", fixups);
    for (size_t fi = firstEntrySuccFixup; fi < fixups.size(); ++fi) {
        for (auto& e : fixups[fi].edges)
            if (e.first == entry->irBlock) e.first = header.ir;
        if (trace)
            treTrace(fn, "entry-edge phi v%u in %s now arrives from %s",
                         fixups[fi].block->instructions[static_cast<size_t>(fixups[fi].idx)].rd.num(),
                         blockId(cfg, fixups[fi].block).c_str(), blockId(header.cfgb).c_str());
    }
}

void TreTransform::materializeBackEdgeArgs() {
    // Materialize every back-edge argument into its OWN fresh temp in the latch
    // first, and feed the phis those temps rather than the argument registers.
    //
    // Without this a permuting tail call aliases one phi's input to a SIBLING
    // phi -- `gcd(b, a % b)` gives `a = phi(a0, b)`, `b = phi(b0, a % b)`, so
    // phi `a`'s back-edge source IS phi `b`. Phi semantics keep that source live
    // to the END of the predecessor (that is where the destruction copy reads
    // it), but in plain SSA its last use is the `a % b` that also DEFINES the
    // sibling source -- so the interference test that CSSA isolation consults
    // sees no overlap, isolates nothing, and the colourer puts both in one
    // register. The IMOD then destroys `b` before the edge copy reads it:
    //
    //   IMOD v21 = v27 % v26     <- v21 and v26 share a colour
    //   mov  v25, v26            <- reads a register v21 just overwrote
    //
    // PHORM_VERIFY reports it as `wrong-value-use` on gcd. The copies below end
    // each argument's live range at its own def, so the phi sources are distinct
    // fresh names and the interference the colourer sees is the real one.
    // They are ordinary copies; CopyElim removes the ones that turn out
    // redundant, so a non-permuting call (the common case) pays nothing.
    backEdgeArg.assign(calls.size(), std::vector<VReg>{});
    for (size_t ci = 0; ci < calls.size(); ++ci) {
        SelfTailCall& c = calls[ci];
        auto& ins = c.block->irBlock->instructions;
        // Snapshot the arguments BEFORE inserting: the inserts below reallocate
        // `ins`, which would dangle a reference to the CALL.
        const std::vector<VReg> args =
            ins[static_cast<size_t>(c.callIdx)].callArgs;
        backEdgeArg[ci].resize(nparams, NO_REG);
        // Only a parameter that got a phi needs a back-edge temp; an unchanged
        // one has no phi to feed, and its copy would be `tmp = p` feeding
        // nothing.
        size_t inserted = 0;
        for (size_t i = 0; i < nparams; ++i) {
            if (!varies[i]) continue;
            VReg tmp = minter.mintLike(args[i]);   // COPY: tmp holds args[i]
            backEdgeArg[ci][i] = tmp;
            ins.insert(ins.begin() + c.callIdx + static_cast<long>(inserted),
                       Instr::copy(tmp, args[i]));
            ++inserted;
        }
        // The inserts above shifted the CALL down by one per copy actually made.
        c.callIdx += static_cast<int>(inserted);
    }
}

void TreTransform::recordParamPhiFixups() {
    // Record each phi's incoming values: the original parameter on the entry
    // edge, and the corresponding call argument on each back edge. Captured
    // BEFORE rebuildEdges, per the surgery sequence.
    for (size_t i = 0; i < nparams; ++i) {
        if (phiIdxOf[i] < 0) continue;
        PhiFixup f;
        f.block = header.ir;
        f.idx = phiIdxOf[i];
        f.edges.push_back({entry->irBlock, fn->paramVirtRegs[i]});
        for (size_t ci = 0; ci < calls.size(); ++ci)
            f.edges.push_back({calls[ci].block->irBlock, backEdgeArg[ci][i]});
        fixups.push_back(std::move(f));
    }
}

// ---- The two accumulators ---------------------------------------------------
VReg TreTransform::mintAcc() {
    return accSrc == NO_REG ? minter.mint(accSz, false) : minter.mintLike(accSrc);
}

void TreTransform::mintAccumulatorPhis() {
    //
    // GCC's form (tree-tailcall.cc): carry `a_acc` and `m_acc` across the loop
    // and return `a_acc + x * m_acc`, where x is whatever the BASE case returns.
    // Per level the returned value is `a + m * inner`, so unrolling one level
    //
    //     a + m*(a' + m'*inner') = (a + m*a') + (m*m')*inner'
    //
    // gives the update rule, which is all this needs:
    //
    //     a_acc += m_acc * a        m_acc *= m
    //
    // Sound on integers WITHOUT the overflow reasoning C compilers need, because
    // Phorm's `int` is defined 2's-complement wrap: modulo-2^N + and * really are
    // associative and commutative. FP is refused at recognition time.
    // ADDITIVE-ONLY SPECIALIZATION. `m_acc` only earns its keep when some call
    // actually carries an `m`. Absent `m` means 1, and carrying a constant 1
    // through the loop costs a register plus its push/pop, an `imul` by one on
    // the loop-carried edge, and another on every base-case return.
    //
    // `fib_rec` is exactly that shape -- `f(n-1) + f(n-2)` is `a + 1*f(...)` --
    // and it is why we trailed clang there while emitting the same 7-instruction
    // loop: clang uses LLVM's single-accumulator form, we emitted `mov edi,1` in
    // the entry and `imul rax,rdi` against it every iteration.

    // Carry the accumulators at the RETURN's OWN width, not a hardcoded 8.
    // The accumulated values are of the function's return type, so a 64-bit
    // chain in an `int` function makes the compiler widen the parameter on
    // entry (`movx rcx, ecx`), run a 64-bit `add` in the loop, and narrow
    // again on the way out -- all of which clang does not do, because it
    // stays 32-bit end to end.
    //
    // Correctness is unaffected: mod 2^32 is a homomorphic image of mod 2^64
    // for both `+` and `*`, so the low half is identical either way, and the
    // low half is exactly what an `int` return keeps. Phorm's defined wrap
    // makes that an equality, not an approximation.
    // accSz starts at 8; accSrc is the same instruction's SOURCE, so the
    // accumulators can take the full class of the value the function returns
    // rather than just its width.
    forEachBaseCaseReturn(cfg, calls, [&](const InstrVec& ins) {
        for (long i = static_cast<long>(ins.size()) - 1; i >= 0; --i) {
            const Instruction& in = ins[static_cast<size_t>(i)];
            if (in.rd != physGpr(x64::RAX)) continue;
            if (in.op != Op::COPY && in.op != Op::MOV_RR && in.op != Op::MOVX_RR) continue;
            if (in.size) accSz = in.size;
            accSrc = in.rs1;
            break;
        }
        return true;   // the first base case decides
    });

    // The accumulators carry values of the function's RETURN type, so they take
    // the class of the returned value -- width AND signedness -- off the one
    // instruction the width scan above already read. The `mint(accSz, false)`
    // fallback (mintAcc) is for a return the scan could not identify, and it is not a
    // guess: `accSz` is then 8, and `setVRegClass` normalizes isSigned away at
    // the full register width, so the fallback states exactly what an unclassed
    // vreg already meant to SpillLower.

    // Identity seeds in the entry block: a_acc = 0, and m_acc = 1 only when
    // a multiplicative term exists to carry.
    aInit = mintAcc();
    mInit = NO_REG;
    Instruction z = Instr::mov_ri(aInit, 0); z.size = accSz;
    entryIns.insert(entryIns.begin() + static_cast<long>(entryIns.size() - 1), z);
    if (anyMul) {
        mInit = mintAcc();
        Instruction o = Instr::mov_ri(mInit, 1); o.size = accSz;
        entryIns.insert(entryIns.begin() + static_cast<long>(entryIns.size() - 1), o);
    }

    aAccPhi = mintAcc();
    if (anyMul) {
        mAccPhi = mintAcc();
        header.ir->instructions.insert(header.ir->instructions.begin(),
                                       Instr::phi(mAccPhi, std::vector<VReg>{}));
    }
    header.ir->instructions.insert(header.ir->instructions.begin(),
                                   Instr::phi(aAccPhi, std::vector<VReg>{}));
}

void TreTransform::emitAccumulatorUpdates() {
    // Per back edge: emit the update just before the CALL (which the erase
    // below removes), so it reads THIS iteration's `a`/`m` and the incoming
    // accumulator phis.
    // `a`/`m` were captured during RECOGNITION, before params were rewritten
    // to their phis. Emitting them raw would read the entry-block parameter
    // -- right on the first iteration and stale on every one after it, which
    // is what `t2_fact(20)` returning a wrong-but-plausible product looked
    // like. Route them through the same map the body rewrite used.
    auto liveVal = [&](const AccTerm& t) {
        auto it = paramToPhi.find(t.reg);
        return it == paramToPhi.end() ? t.reg : it->second;
    };
    std::vector<VReg> newA(calls.size(), aAccPhi), newM(calls.size(), mAccPhi);
    for (size_t ci = 0; ci < calls.size(); ++ci) {
        SelfTailCall& c = calls[ci];
        auto& ins = c.block->irBlock->instructions;
        long at = c.callIdx;
        // StrengthReduction has already run, so a constant multiply emitted
        // here would never be reduced -- and these sit on the LOOP-CARRIED
        // edge, where IMUL's ~3-cycle latency against a scaled LEA's 1 is
        // the whole cost of the loop. Reduce as we emit, through the same
        // rule the pass uses.
        auto emit = [&](Instruction in) {
            if (in.op == Op::IMUL_RI) reduceConstMultiply(in);
            ins.insert(ins.begin() + at, in); ++at;
        };

        if (c.a.present) {
            VReg s = mintAcc();
            if (anyMul) {
                VReg t = mintAcc();
                Instruction mul = c.a.isImm ? Instr::imul_ri(t, mAccPhi, c.a.imm)
                                            : Instr::imul_rr(t, mAccPhi, liveVal(c.a));
                mul.size = accSz;
                emit(mul);
                Instruction add = Instr::add_rr(s, aAccPhi, t); add.size = accSz;
                emit(add);
            } else {
                // No m_acc to scale by, so `a_acc += m_acc*a` is just
                // `a_acc += a` -- one instruction instead of two.
                Instruction add = c.a.isImm ? Instr::add_ri(s, aAccPhi, c.a.imm)
                                            : Instr::add_rr(s, aAccPhi, liveVal(c.a));
                add.size = accSz;
                emit(add);
            }
            newA[ci] = s;
        }
        if (c.m.present) {
            VReg t = mintAcc();
            Instruction mul; mul.op = c.m.isImm ? Op::IMUL_RI : Op::IMUL_RR;
            mul.rd = t; mul.rs1 = mAccPhi; mul.size = accSz;
            if (c.m.isImm) mul.imm = c.m.imm; else mul.rs2 = liveVal(c.m);
            emit(mul);
            newM[ci] = t;
        }
        c.callIdx = static_cast<int>(at);
    }

    PhiFixup fa; fa.block = header.ir; fa.idx = 0;
    fa.edges.push_back({entry->irBlock, aInit});
    for (size_t ci = 0; ci < calls.size(); ++ci)
        fa.edges.push_back({calls[ci].block->irBlock, newA[ci]});
    // The param phis shifted down by the accumulator phis inserted at the
    // head of the block -- two of them, or one in the additive-only form.
    for (PhiFixup& f : fixups) f.idx += anyMul ? 2 : 1;
    fixups.push_back(std::move(fa));
    if (anyMul) {
        PhiFixup fm; fm.block = header.ir; fm.idx = 1;
        fm.edges.push_back({entry->irBlock, mInit});
        for (size_t ci = 0; ci < calls.size(); ++ci)
            fm.edges.push_back({calls[ci].block->irBlock, newM[ci]});
        fixups.push_back(std::move(fm));
    }
}

void TreTransform::foldAccumulatorsIntoReturns() {
    // Every BASE-CASE return now yields `a_acc + x * m_acc` instead of x.
    // The base case is any returning block that is not one of the back edges.
    forEachBaseCaseReturn(cfg, calls, [&](InstrVec& ins) {
        // The return value is whatever last moves into RAX before the RET.
        long movIdx = -1;
        for (long i = static_cast<long>(ins.size()) - 1; i >= 0; --i)
            if (ins[static_cast<size_t>(i)].rd == physGpr(x64::RAX) &&
                (ins[static_cast<size_t>(i)].op == Op::MOVX_RR ||
                 InstrAccess::copySource(ins[static_cast<size_t>(i)]) != NO_REG)) { movIdx = i; break; }
        if (movIdx < 0) return false;      // nothing identifiable to fold into
        const VReg x = ins[static_cast<size_t>(movIdx)].rs1;
        const uint8_t sz = ins[static_cast<size_t>(movIdx)].size ? ins[static_cast<size_t>(movIdx)].size : 8;
        // `x` -- THIS block's returned value -- is in scope here, so both temps
        // take its class directly rather than the whole-function `mintAcc`
        // approximation: they hold `x` scaled and accumulated, at `sz`, which is
        // read off the same instruction.
        VReg s = minter.mintLike(x);
        if (anyMul) {
            VReg t = minter.mintLike(x);
            Instruction mul = Instr::imul_rr(t, x, mAccPhi); mul.size = sz;
            Instruction add = Instr::add_rr(s, aAccPhi, t); add.size = sz;
            ins.insert(ins.begin() + movIdx, add);
            ins.insert(ins.begin() + movIdx, mul);
            ins[static_cast<size_t>(movIdx) + 2].rs1 = s;
        } else {
            // `a_acc + x * 1` is `a_acc + x`.
            Instruction add = Instr::add_rr(s, aAccPhi, x); add.size = sz;
            ins.insert(ins.begin() + movIdx, add);
            ins[static_cast<size_t>(movIdx) + 1].rs1 = s;
        }
        return false;
    });
}

void TreTransform::replaceCallsWithBackEdges() {
    // Turn each self tail call into the back edge. Everything from the CALL to
    // the RET goes: the call itself, the return-value movement (the value now
    // comes from a later iteration) and the frame teardown (the frame lives on).
    for (const SelfTailCall& c : calls) {
        auto& ins = c.block->irBlock->instructions;
        ins.erase(ins.begin() + c.callIdx, ins.end());
        ins.push_back(Instr::jmp(header.ir));
    }
}

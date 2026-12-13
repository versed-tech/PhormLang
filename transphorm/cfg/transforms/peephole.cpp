// ===========================================================================
// Peephole optimizer (O1+)
// ===========================================================================
//
// Post-regalloc, per-block pattern rewrites on physical-register IR. Runs at
// -O1+. Composed of numbered passes over each block, run in order. Each pass
// is documented inline at its first instruction; this header gives the
// top-down map and the bug class they share.
//
// IR PRECONDITION: post-CC-lowering, post-regalloc IR. ABI register reads
// (param regs through caller-saved across CALL; CALL_INDIRECT target reg;
// implicit RAX at X86_RET / RBP at LEAVE_FRAME) are NOT enumerated by
// InstrAccess::getUses. Every liveness/dead-elim pass below must reason about
// them explicitly via isCallSite + inphorm::implicitUses (GPR) +
// inphorm::operandConstraints.
//
// Cross-class index aliasing: GPR (RAX..R15 = phys 0..15) and XMM
// (xmm0..15 = phys 0..15) share the same numeric index space. A pass that
// tracks per-physreg state (Pass 5 upper-zero, Pass 6 chain-equiv) must NOT
// let an XMM def's state leak into the same-indexed GPR slot. See `isRdFP` /
// `isRsFP` guards.
//
// -----------------------------------------------------------------------------
// PASS CATALOG
// -----------------------------------------------------------------------------
//   Pass 1  Flag-result rewrites
//     1a   CMP r,0 -> TEST r,r                                  (low risk)
//     1b   Redundant CMP elim after a flag-setting ALU op       (low risk)
//
//   Pass 2  Super-instruction fusion (interpreter only: super_instr_fuse.cpp)
//     2a   PUSH RBP + MOV RBP,RSP + ALLOC_LOCALS -> ENTER_FRAME (low risk)
//     2b   MOV RSP,RBP + POP RBP + RET           -> LEAVE_FRAME (low risk)
//     2c   CMP_RI + JCC                          -> CMP_RI_JCC  (low risk)
//     2d   TEST_RR + JE/JNE                      -> TEST_RR_Jx  (low risk)
//
//   Pass 3  Prologue/epilogue + ABI absorption
//     3a   Absorb callee-saved PUSHes into ENTER_FRAME mask     (low-med)
//     3b   Absorb callee-saved POPs   into LEAVE_FRAME mask     (low-med)
//     3c   SUB RSP,32 + CALL + ADD RSP,32 -> CALL with shadow
//          flag                                                  (low risk)
//
//   There is no memory-operand fold (MOV_RM + ARITH_RR -> ARITH_RM) here:
//   post-regalloc it sits on the wrong side of every ABI-implicit read (see
//   BUG CLASS below). The SSA pipeline's foldAddressModes + foldLoadIntoAlu
//   do it pre-spill on strict-SSA IR with exact def-use; extend those instead.
//
//   Pass 5  Drop redundant zero-extend MOVX_RR rd,rd  (med-high risk)
//          Per-block forward flow tracking upper-32-zero per physreg.
//          Cross-class XMM/GPR index aliasing hazard, handled.
//          Drops the `mov eRd, eRd` idiom emitInstrCallReturnExtension
//          emits after every u32 return when the producer already
//          zero-extended.
//
//   Pass 6  Fused copy-prop: chain-MOV substitute + dead-MOV-RR drop   (low risk)
//          Single forward walk. Per-physreg state: equiv[r] (canonical
//          source) plus defState[r] = (candidate-MOV-ptr, hasGenuineUse).
//          Substitution: `MOV r1, r2` -> `MOV r1, equiv[r2]` when non-self.
//          Drop: when the candidate MOV's dest is overwritten (or block
//          ends and dest not live-out) with hasGenuineUse still false.
//          Sized MOV_RR (size 1/2/4) is intentionally NOT substituted
//          (truncation semantics) and is handled in the generic non-MOV
//          path so its rs1 reads count as genuine uses.
//
//          There is no separate forward liveness scan: the walk accumulates
//          "has been genuinely used so far", and every implicit-read case
//          (CORO_YIELD.rs1, CALL_INDIRECT.rs1, implicit RAX-at-exit, XMM/GPR
//          index aliasing) flows through the same getUses / implicitGprUses /
//          isCallSite checks equiv invalidation needs -- so a forgotten case
//          becomes "MOV stays alive" (conservative; correct), never "MOV
//          dropped but actually needed". It also catches dead MOVs killed by
//          implicit clobbers (e.g. IDIV's RDX remainder write).
//
// -----------------------------------------------------------------------------
// BUG CLASS
// -----------------------------------------------------------------------------
// The one shape a peephole bug here takes: an analysis that fails to account
// for ABI-implicit reads of post-CC-lowering IR. If you introduce a new pass:
// enumerate every implicit-use case BEFORE writing the matcher.
// ===========================================================================

#include <transphorm/cfg/transforms/peephole.h>

#include <inphorm/ir_ops.h>        // isGprIntAluOp
#include <inphorm/operand_constraints.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <platphorm/jit_debug.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/execution_context.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_operand_shape.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/cfg.h>                // blockId
#include <transphorm/cfg/cfg_debug.h>          // CFG_DEBUG_PRINT
#include <transphorm/cfg/transforms/erase_nops.h>
#include <transphorm/cfg/verify.h>           // phorm_verify::enabled / record (false-dead check)

#include <array>
#include <cstdint>
#include <optional>
#include <sstream>
#include <unordered_set>
#include <vector>


std::vector<DependencyRunner> PeepholeOptimizer::dependencies() {
    return { CFG2_ANALYSIS_DEP(LivenessAnalysis) };
}

// A "callsite" reads register operands that post-CC-lowering getUses()
// does NOT enumerate (caller-saved param regs through the ABI; a
// CALL_INDIRECT's target register). Every peephole liveness/dead scan
// must reason about these -- shared here so the passes can't drift.
static bool isCallSite(Op op) {
    return isCallOp(op) || op == OpRegistry::CORO_YIELD;
}

// The XMM return registers (x64::XMM_RET_MASK: XMM0, and on SysV XMM1 for a
// struct of two SSE eightbytes) are implicitly read at function exit -- they are
// the value the `ret` hands back. Like the GPR arm's implicitGprUses (RAX, and
// RDX on SysV, at X86_RET), this read is NOT in getXmmUses, so the XMM copy-prop
// arm of Pass 6 must add it explicitly or it will drop the return-value move as
// dead (a double-returning reduction would return its last-loaded element
// instead of the sum, a SysV `{double, double}` lose its XMM1 half).
// Conservative -- reported for X86_RET / LEAVE_FRAME regardless of return
// type; a void/int return merely keeps a dead move alive.
static bool readsXmmRetReg(Op op) {
    return op == Op::X86_RET || op == OpRegistry::LEAVE_FRAME;
}

// Pass 1c: a compare that repeats its single predecessor's last flag-setting
// instruction, with nothing on the way that could change the flags or the
// compare's inputs, reads flags that are already set. LLVM gets the same result
// from MachineCSE, which CSEs an EFLAGS def into a dominating identical one when
// the only path between them leaves EFLAGS intact. The source shape is an if-chain
// over one pair of operands -- binary_search's `a[mid] == key` then `a[mid] < key`
// -- which clang emits as one `cmp` feeding `je` and `jge`.
static bool sameCompare(const Instruction& a, const Instruction& b) {
    // A flag writer that is also a JUMP (a fused compare-and-branch), an IR pseudo-op or
    // an asm block is never "the same compare": the caller turns the second one into a
    // NOP, which would delete the branch or the block.
    for (const Instruction* in : {&a, &b})
        if (in->op >= Op::NUM_OPS || isJumpOp(in->op) || in->op == Op::ASM_BLOCK)
            return false;
    return a.rd == b.rd && InstrAccess::payloadEqual(InstrAccess::payloadOf(a),
                                                     InstrAccess::payloadOf(b));
}

// Does `in` leave a flag-only compare `cmp` computing the same thing? It must not
// write the flags (the caller checks that separately), any register `cmp` reads,
// or -- when `cmp` reads memory -- memory. The physregs come from writtenPhysRegs,
// so an asm block's outputs count: a TEST of the RDX an asm block just rewrote is
// not the TEST before it.
static bool preservesCompareInputs(const Instruction& in, const Function& fn,
                                   const VRegList& cmpUses, bool cmpReadsMem) {
    if (in.op == OpRegistry::NOP) return true;
    if (isCallSite(in.op)) return false;
    if (cmpReadsMem && (writesMemory(in.op) ||
                        isAggregateMemOp(in.op))) return false;
    const VReg d = InstrAccess::getDef(in);
    const PhysRegSet written = InstrAccess::writtenPhysRegs(in, fn);
    for (VReg u : cmpUses) {
        if (u == NO_REG) continue;
        if (d == u) return false;
        if (written.hasIndexGpr(u))
            return false;
    }
    return true;
}

// The displacement of an add/sub/inc/dec by a constant that a LEA can compute
// without touching the flags, or nullopt. Byte and word widths have no LEA form.
static std::optional<int32_t> leaDisplacement(const Instruction& in) {
    if (in.size != 4 && in.size != 8) return std::nullopt;
    return InstrAccess::leaDisplacement(in);
}

static size_t eliminateCrossBlockCompares(CFG& cfg) {
    static const bool on = kPeepholeCrossBlockCmp.asBool();
    if (!on) return 0;
    const Function& fn = *cfg.function;
    size_t removed = 0;
    std::vector<size_t> toLea;
    for (auto& bp : cfg.blocks) {
        CFGBlock* s = bp.get();
        if (!s->reachable || !s->irBlock || s->predecessors.size() != 1) continue;
        CFGBlock* p = s->predecessors[0];
        if (!p || p == s || !p->reachable || !p->irBlock) continue;
        auto& sIns = s->irBlock->instructions;
        // The first flag writer in S that is not an add/sub/inc/dec by a constant.
        // Those set flags nobody reads (the compare overwrites them), so they become
        // a LEA -- msvc's `lea eax, [r8-1]` between binary_search's two compares.
        size_t ci = sIns.size();
        bool readBeforeCmp = false;
        toLea.clear();
        for (size_t k = 0; k < sIns.size(); ++k) {
            if (InstrAccess::readsFlag(sIns[k], fn, rflag::ALL)) { readBeforeCmp = true; break; }
            if (!InstrAccess::writesFlag(sIns[k], fn, rflag::ALL)) continue;
            if (leaDisplacement(sIns[k]) && !sIns[k].isRdFP()) { toLea.push_back(k); continue; }
            ci = k;
            break;
        }
        if (readBeforeCmp || ci == sIns.size()) continue;
        const Instruction& cmp = sIns[ci];
        auto decline = [&](const char* why) {
            CFG_DEBUG_PRINT("Peephole", "cross-block compare in %s (pred %s) kept: %s -- %s\n",
                            blockId(s).c_str(), blockId(p).c_str(), why,
                            renderInstr(cmp).c_str());
        };
        // Flag-only: defines no register, touches no memory beyond a read.
        if (InstrAccess::getDef(cmp) != NO_REG || isCallSite(cmp.op) ||
            writesMemory(cmp.op) || isAggregateMemOp(cmp.op)) {
            decline(InstrAccess::getDef(cmp) != NO_REG ? "defines a register"
                    : writesMemory(cmp.op) ? "writes memory"
                                                        : "call or aggregate op");
            continue;
        }
        VRegList uses;
        InstrAccess::getUses(cmp, uses);
        const bool readsMem = accessesMemory(cmp.op);
        bool clear = true;
        for (size_t k = 0; k < ci && clear; ++k)
            clear = preservesCompareInputs(sIns[k], fn, uses, readsMem);
        if (!clear) { decline("an earlier instruction in the block changes its inputs"); continue; }
        // P's last flag writer, with everything after it transparent.
        const auto& pIns = p->irBlock->instructions;
        size_t fi = pIns.size();
        for (size_t k = pIns.size(); k-- > 0;) {
            if (InstrAccess::writesFlag(pIns[k], fn, rflag::ALL)) { fi = k; break; }
            if (!preservesCompareInputs(pIns[k], fn, uses, readsMem)) break;
        }
        if (fi == pIns.size()) { decline("the predecessor sets no flags it can reuse"); continue; }
        if (!sameCompare(pIns[fi], cmp)) {
            if (cfgDebugActive())
                decline(("differs from the predecessor's " + renderInstr(pIns[fi])).c_str());
            continue;
        }
        CFG_DEBUG_PRINT("Peephole", "cross-block redundant compare in %s: same as %s's"
                        " (%zu flag writer(s) to LEA)\n",
                        blockId(s).c_str(), blockId(p).c_str(), toLea.size());
        for (size_t k : toLea) {
            Instruction& in = sIns[k];
            const int32_t disp = *leaDisplacement(in);
            const VReg base = in.rs1 != NO_REG ? in.rs1 : in.rd;
            in.op  = Op::LEA_R;
            in.imm = 0;
            in.rs1 = base;
            in.rs2 = NO_REG;
            setMemOperand(in, RegAddr{base, NO_REG, 1, disp, 0});
        }
        sIns[ci] = Instr::nop();
        ++removed;
    }
    return removed;
}

// Backward liveness over physical registers, indexed by block id: liveIn = gen | (liveOut -
// kill), liveOut = the union of the successors' liveIn, to a fixpoint over the reachable
// blocks. Swept in POST-ORDER (backwardSweepOrder), the
// direction a backward problem converges in: against the edges, liveness moves back one
// block a sweep, so a chain of N blocks takes N sweeps of N blocks. Reverse block order is
// not post-order once edits have appended blocks.
// Same least fixpoint from the empty start. A block's gen and kill come from
// `step(instr, gen, kill)` over its non-NOP instructions in order; returns liveOut.
template <typename Step>
static std::vector<PhysRegSet> regSetLiveOut(const CFG& cfg, Step&& step) {
    const size_t nb = cfg.blocks.size();
    std::vector<PhysRegSet> gen(nb), kill(nb), liveIn(nb), liveOut(nb);
    for (auto& b : cfg.blocks) {
        if (!b->reachable) continue;
        PhysRegSet g, k;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == OpRegistry::NOP) continue;
            step(in, g, k);
        }
        gen[b->id] = g;
        kill[b->id] = k;
    }
    const std::vector<CFGBlock*> order = cfg.backwardSweepOrder();
    bool changed = true;
    while (changed) {
        changed = false;
        for (const CFGBlock* b : order) {
            if (!b->reachable) continue;
            PhysRegSet out;
            for (CFGBlock* s : b->successors) out |= liveIn[s->id];
            const PhysRegSet in = gen[b->id] | (out - kill[b->id]);
            if (out != liveOut[b->id] || in != liveIn[b->id]) {
                liveOut[b->id] = out;
                liveIn[b->id] = in;
                changed = true;
            }
        }
    }
    return liveOut;
}

// One run of the pass: what the per-block passes report, and the precise per-class physreg
// liveness the end-of-block sweeps and the folds read. A pass opens with a structured
// binding of these fields.
struct PeepholeRun {
    CFG& cfg;
    bool modified;
    size_t cmpToTest;
    size_t redundantCmp;
    size_t andTestFolded;
    size_t calleeSavedAbsorbed;
    size_t shadowAbsorbed;
    bool anyNops;
    std::vector<PhysRegSet> xmmLiveOut;
    std::vector<PhysRegSet> gprLiveOut;
};

static std::vector<PhysRegSet> xmmLiveOuts(CFG& cfg);
static void cmpTestPass(PeepholeRun& pr, CFGBlock* block);
static void copyIntoAluPass(PeepholeRun& pr, CFGBlock* block);
static void blsrPass(PeepholeRun& pr, CFGBlock* block);
static void frameAbsorbPass(PeepholeRun& pr, CFGBlock* block);
static void selfExtendPass(PeepholeRun& pr, CFGBlock* block);
static void gprCopyPropPass(PeepholeRun& pr, CFGBlock* block);
static void xmmCopyPropPass(PeepholeRun& pr, CFGBlock* block);
static void argCoalescePass(PeepholeRun& pr);
static bool repeatsEarlierCompare(const InstrVec& instrs, size_t at, const Function& fn);
static int gprBitIndex(int8_t reg);

bool PeepholeOptimizer::run(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_FUNC("Peephole", cfg.function->name.c_str());
    PeepholeRun r{cfg, false, 0, 0, 0, 0, 0, false, {}, {}};

    if (const size_t n = eliminateCrossBlockCompares(cfg)) {
        r.redundantCmp += n;
        r.anyNops = true;
        r.modified = true;
    }
    r.xmmLiveOut = xmmLiveOuts(cfg);
    r.gprLiveOut = gprLiveOuts(cfg);

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        cmpTestPass(r, block.get());
        copyIntoAluPass(r, block.get());
        blsrPass(r, block.get());
        frameAbsorbPass(r, block.get());
        selfExtendPass(r, block.get());
        gprCopyPropPass(r, block.get());
        xmmCopyPropPass(r, block.get());
        // Remove NOPs created by any optimization
        if (r.anyNops) {
            eraseNops(block->irBlock->instructions);
            r.anyNops = false;
        }
    }

    if (!kNoArgCoalesce) argCoalescePass(r);

    CFG_DEBUG_PRINT("Peephole", "CMP->TEST: %zu, Redundant CMP: %zu, "
                   "AND+TEST->TEST_RI: %zu, "
                   "CalleeSaved: %zu, Shadow: %zu\n",
                   r.cmpToTest, r.redundantCmp, r.andTestFolded,
                   r.calleeSavedAbsorbed, r.shadowAbsorbed);

    return r.modified;
}

    // Per-block XMM-precise live-out, for the XMM copy-prop arm of Pass 6.
    // The shared `block->liveOut` BitVector conflates GPR and XMM at physreg
    // indices 0..15 (post-regalloc both classes occupy 0..15), so it cannot
    // answer "is xmmK live out of this block?" — a live GPR at the same index
    // sets the bit and wrongly blocks dropping a dead `movsd`. Compute an
    // XMM-only liveness here via a small backward dataflow (gen = upward-
    // exposed XMM use, kill = XMM def). The GPR arm
    // keeps using the conflated set: its end-of-block path rarely fires (most
    // dead GPR MOVs are caught by the within-block overwrite path), and a
    // conflated false-positive there is conservatively safe.
static std::vector<PhysRegSet> xmmLiveOuts(CFG& cfg) {
    VRegList usesScratch;
    return regSetLiveOut(cfg, [&](const Instruction& in, PhysRegSet& g, PhysRegSet& k) {
        usesScratch.clear();
        InstrAccess::getXmmUses(in, usesScratch);
        for (VReg u : usesScratch)
            if (x64::isPhysicalXmm(u) && !k.contains(u)) g.add(u);   // upward-exposed
        if (readsXmmRetReg(in.op))
            g |= x64::kXmmRetRegs - k;   // implicit FP-return reads
        VReg d = InstrAccess::getXmmDef(in);
        if (x64::isPhysicalXmm(d)) k.add(d);
    });
}

    // Per-block GPR-precise live-out, for the GPR dead-MOV end-of-block sweep
    // (Pass 6 GPR arm). The shared `block->liveOut` conflates GPR and XMM at
    // physreg indices 0..15 (post-regalloc both classes occupy 0..15), so an
    // XMM def — e.g. a preheader's `COPY xmm7, xmm6` — registers as a GPR
    // *kill* of the same-indexed GPR (RDI). That spurious kill severs the real
    // GPR's live range (a live-across-call param homed in a callee-saved reg),
    // and the end-of-block sweep would then drop the entry home-MOV as dead.
    // The within-block
    // GPR walk already excludes FP operands via isRsFP/isRdFP; this gives the
    // cross-block half the same class discipline. Bit r (0..15) = GPR r.
    //
    // Kill is class-correct (FP defs excluded) -- that is what this exists for
    // (an XMM def must never kill a GPR). Gen is a safe over-approximation:
    // any getUses operand <16 is added (a misclassified XMM use only ever
    // ADDS GPR liveness → keeps a MOV alive → conservative), plus the implicit
    // GPR uses / callsite caller-saved reads the sweep relies on.
    // Effective GPR clobber set of a call site.
    //
    // `inphorm::implicitDefs` answers the ABI caller-saved set, which is correct only while
    // every call is assumed to destroy every volatile. Under PHORM_IPA_CLOBBER a direct call
    // to a function with a computed mask destroys only what that callee actually writes, so
    // a value may legitimately live in a volatile ACROSS the call.
    //
    // Two consumers below depend on this:
    //   * the KILL side of the physreg liveness -- over-killing makes a still-live register
    //     look dead-out, and the comment above says kill is the side that must never
    //     over-fire. Intersecting can only SHRINK kill, which is the conservative direction.
    //   * the arg-coalesce deadness scan, which treats "this call clobbers vs" as proof that
    //     vs is dead and then SKIPS the gprLiveOut boundary check entirely.
static PhysRegSet callGprClobber(const Instruction& in) {
        const PhysRegSet abi = inphorm::implicitDefs(in.core()).onlyFile(RegCls::Gpr);
        if (!kIpaClobber || in.op != OpRegistry::CALL) return abi;
        const Function* callee = InstrAccess::clobberMaskCallee(in.callTarget);
        return callee ? abi & callee->clobberMask : abi;
}

void gprUseKill(const Instruction& in, VRegList& usesScratch, PhysRegSet& g, PhysRegSet& k) {
    // A GPR read: a gen unless killed earlier in the block. Any physical register counts, at its
    // index's GPR (sameIndexGpr): the over-approximation the comment below describes.
    auto gen = [&](VReg r) {
        if (!x64::isPhysicalIndex(r)) return;
        const VReg gr = sameIndexGpr(r);
        if (!k.contains(gr)) g.add(gr);
    };
            // GPR uses -- every getUses operand that lands in the GPR index
            // range, plus implicit (RAX at X86_RET / LEAVE_FRAME) and
            // callsite caller-saved reads. getUses is processed
            // UNCONDITIONALLY (not gated on !isRsFP): an FP store
            // `MOVSD [RBX], xmm0` has isRsFP set yet RBX (its GPR base) is a
            // genuine GPR use -- gating on isRsFP would drop it from gen and
            // could then wrongly kill the MOV that loaded the base. Adding a
            // misclassified XMM value operand here only ever ADDS a GPR gen
            // bit -> a safe over-approximation (keeps a MOV alive), never a
            // false-negative. Kill stays class-correct (below) -- that is
            // what must never over-fire.
            usesScratch.clear();
            InstrAccess::getUses(in, usesScratch);
            for (VReg u : usesScratch) gen(u);
            inphorm::implicitUses(in.core()).onlyFile(RegCls::Gpr).forEach(gen);
            // A call reads its integer argument registers, and RAX -- SysV's vector
            // count for a variadic callee (`al`); nothing else on entry. The marshal
            // stub and the interpreter-bridge trampoline read only those, and an
            // indirect call's target register is an explicit use above. Taking every
            // caller-saved register here would make R10/R11 live out of any block a
            // path to a call leaves untouched, refusing folds such as AND+TEST.
            if (isCallSite(in.op)) {
                for (size_t pr = 0; pr < x64::NUM_PARAM_REGS; ++pr) gen(physGpr(x64::PARAM_REG[pr]));
                gen(physGpr(x64::RAX));
            }
            // GPR kill -- explicit GPR def (FP defs EXCLUDED) plus
            // implicit GPR clobbers (CALL caller-saved, IDIV RAX/RDX, ...).
            //
            // getGprDef, NOT getDef: this is the KILL side, the one the
            // comment above says must never over-fire. For
            // `call fp_fn -> XMM6` a raw getDef answers 6, which as a GPR
            // is RSI -- killing a register the callee actually preserved.
            // gprLiveOut would then report it dead-out and the arg-coalesce
            // pass below would trust that, retargeting a producer and
            // dropping a copy whose value is still read later.
            if (const VReg d = InstrAccess::getGprDef(in); x64::isPhysicalIndex(d)) k.add(sameIndexGpr(d));
            k |= callGprClobber(in);
}

std::vector<PhysRegSet> gprLiveOuts(CFG& cfg) {
    VRegList usesScratch;
    return regSetLiveOut(cfg, [&](const Instruction& in, PhysRegSet& g, PhysRegSet& k) {
        gprUseKill(in, usesScratch, g, k);
    });
}

// Pass 1: CMP->TEST conversion and redundant CMP elimination, and the AND+TEST fold.
static void cmpTestPass(PeepholeRun& pr, CFGBlock* block) {
        auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
               shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
        auto& instrs = block->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            auto& instr = instrs[i];

            // CMP reg, 0 → TEST reg, reg. Falls through (no `continue`) so
            // the AND_RI + TEST_RR fold below can see the just-converted
            // TEST_RR in the SAME iteration.
            if (instr.op == Op::CMP_RI && instr.imm == 0) {
                CFG_DEBUG_PRINT("Peephole", "CMP %s, 0 → TEST %s, %s\n",
                               x64::gprName(static_cast<int8_t>(hwIndex(instr.rs1))),
                               x64::gprName(static_cast<int8_t>(hwIndex(instr.rs1))),
                               x64::gprName(static_cast<int8_t>(hwIndex(instr.rs1))));
                instr.op = Op::TEST_RR;
                instr.rs2 = instr.rs1;
                instr.imm = 0;
                cmpToTest++;
                modified = true;
            }

            // A compare whose flags an identical earlier one already left.
            if (repeatsEarlierCompare(instrs, i, *cfg.function)) {
                CFG_DEBUG_PRINT("Peephole", "Eliminating repeated %s at %s\n", renderInstr(instr).c_str(),
                                blockId(block).c_str());
                instr = Instr::nop();
                redundantCmp++;
                anyNops = true;
                modified = true;
                continue;
            }

            // AND_RI + TEST_RR + Jcc -> TEST_RI + Jcc
            //
            // Phorm lowers `if ((x & K) == 0)` as :
            //   and tmp, x, K        ; AND_RI rd=tmp, rs1=x (3-address)
            //   test tmp, tmp        ; just rewritten from CMP_RI 0 above
            //   jcc target
            // The AND's masked result is only consumed by the TEST -- which
            // makes flags the only live use. x86's `test r, imm` already sets
            // flags from `r AND imm` without producing a register destination,
            // so both the AND and tmp's def are redundant.
            //
            // Fold conditions :
            //   - this is a TEST_RR tmp, tmp (the post-CMP shape produced above)
            //   - the previous non-NOP instr is AND_RI tmp, x, imm
            //     (rd == tmp, rs1 = some source vreg `x`)
            //   - tmp is dead after the TEST : not read by any subsequent
            //     instruction in the block AND not live-out of the block
            // Result : TEST_RI x, imm  (test the original source against
            // the mask), NOP the AND. Saves one AND per loop iter.
            if (instr.op == Op::TEST_RR && instr.rs1 == instr.rs2 && instr.rs1 != NO_REG) {
                VReg tmp = instr.rs1;
                // Look back for AND_RI tmp, x, imm (skip NOPs).
                size_t prev = i;
                bool prevFound = false;
                while (prev > 0) {
                    --prev;
                    if (instrs[prev].op != OpRegistry::NOP) { prevFound = true; break; }
                }
                bool haveAnd = prevFound
                    && instrs[prev].op == Op::AND_RI
                    && instrs[prev].rd == tmp
                    && instrs[prev].rs1 != NO_REG;
                if (!haveAnd && prevFound && cfgDebugActive())
                    CFG_DEBUG_PRINT("Peephole", "  no AND+TEST fold at %s: the test's predecessor is %s\n",
                                    blockId(block).c_str(), renderInstr(instrs[prev]).c_str());
                if (haveAnd) {
                    const VReg srcVreg = instrs[prev].rs1;
                    // tmp must be dead after the TEST : no subsequent read
                    // in this block before being re-defined, AND not live-out.
                    bool deadAfter = true;
                    bool redefined = false;
                    VRegList useScratch;
                    for (size_t k = i + 1; k < instrs.size(); ++k) {
                        if (instrs[k].op == OpRegistry::NOP) continue;
                        useScratch.clear();
                        InstrAccess::getUses(instrs[k], useScratch);
                        for (VReg u : useScratch) {
                            if (u == tmp) { deadAfter = false; break; }
                        }
                        if (!deadAfter) break;
                        // getGprDef, not getDef: tmp is a GPR (TEST_RR/AND_RI),
                        // and a raw getDef makes `call fp_fn -> XMM<tmp>` look
                        // like a redefinition, ending the scan early and hiding
                        // a later real read.
                        if (InstrAccess::getGprDef(instrs[k]) == tmp) { redefined = true; break; }
                    }
                    const bool deadInBlock = deadAfter;
                    // Live-out matters only for the AND's value reaching the block end: a
                    // redefinition in the block means what leaves is another value (the
                    // reverse DFA step re-uses the register for the stripped row).
                    if (deadAfter && !redefined) {
                        if (gprLiveOut[block->id].hasIndexGpr(tmp)) {
                            deadAfter = false;
                        }
                    }
                    if (!deadAfter && cfgDebugActive())
                        CFG_DEBUG_PRINT("Peephole", "  no AND+TEST fold at %s: %s is %s\n",
                                        blockId(block).c_str(),
                                        x64::gprName(static_cast<int8_t>(hwIndex(tmp))),
                                        deadInBlock ? "live out of the block" : "read later in the block");
                    if (deadAfter) {
                        const int64_t imm = instrs[prev].imm;
                        const uint8_t sz  = instrs[prev].size;
                        instr.op = Op::TEST_RI;
                        instr.rs1 = srcVreg;        // test the AND's source
                        instr.rs2 = NO_REG;
                        instr.imm = imm;
                        if (sz) instr.size = sz;
                        instrs[prev] = Instr::nop();
                        andTestFolded++;
                        anyNops = true;
                        modified = true;
                        CFG_DEBUG_PRINT("Peephole",
                            "AND %s,%s,%lld + TEST %s,%s -> TEST %s,%lld\n",
                            x64::gprName(static_cast<int8_t>(hwIndex(tmp))),
                            x64::gprName(static_cast<int8_t>(hwIndex(srcVreg))), (long long)imm,
                            x64::gprName(static_cast<int8_t>(hwIndex(tmp))),
                            x64::gprName(static_cast<int8_t>(hwIndex(tmp))),
                            x64::gprName(static_cast<int8_t>(hwIndex(srcVreg))), (long long)imm);
                        continue;
                    }
                }
            }
        }
}

        // Pass 1c: fold a copy into a following immediate add/sub so the
        // emitter lowers it to ONE lea instead of mov+op.
        //   mov rd, rs ; sub rd, rd, imm   →   sub rd, rs, imm   (rd != rs)
        // The emitter already emits `lea rd, [rs - imm]` for a three-address
        // ADD_RI/SUB_RI (rd != rs1); the MOV then becomes dead and is NOP'd.
        // Guard: the ALU op's flags must be dead — `lea` does not set flags,
        // so a downstream Jcc/SETcc consumer would observe stale flags.
        // Flag readers are exactly the Jcc + SETcc family; MOV/LEA/load/
        // store/push/pop are flag-transparent; every other op (ALU/CMP/TEST/
        // CALL/...) clobbers the flags (making them dead); block-end is
        // treated conservatively as live. Hot path: SHA-1 w-expansion index
        // `w[i-k]` lowers to `mov idx,i; sub idx,k` per access.
static void copyIntoAluPass(PeepholeRun& pr, CFGBlock* block) {
        auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
               shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
        auto& instrs = block->irBlock->instructions;
        {
            auto flagsDeadAfter = [&](size_t at) -> bool {
                return InstrAccess::flagsDeadAfterInBlock(instrs, at, *cfg.function);
            };
            bool foldedAny = false;
            for (size_t i = 0; i + 1 < instrs.size(); ++i) {
                Instruction& mov = instrs[i];
                if (!InstrAccess::isFullWidthMovRR(mov)) continue;
                if (mov.rd == NO_REG || mov.rs1 == NO_REG || mov.rd == mov.rs1) continue;
                if (!x64::isPhysicalIndex(mov.rd) || !x64::isPhysicalIndex(mov.rs1)) continue;
                Instruction& alu = instrs[i + 1];
                if (alu.op != Op::ADD_RI && alu.op != Op::SUB_RI) continue;
                if (alu.rd != mov.rd || alu.rs1 != mov.rd) continue;  // in-place on rd
                if (!flagsDeadAfter(i + 1)) continue;
                CFG_DEBUG_PRINT("Peephole",
                    "copy-into-ALU: mov %s,%s + %s in-place → %s %s,%s (lea)\n",
                    x64::gprName((int8_t)hwIndex(mov.rd)), x64::gprName((int8_t)hwIndex(mov.rs1)),
                    opToString(alu.op), opToString(alu.op),
                    x64::gprName((int8_t)hwIndex(alu.rd)), x64::gprName((int8_t)hwIndex(mov.rs1)));
                alu.rs1 = mov.rs1;       // three-address: read the source directly
                mov = Instr::nop();        // copy is now dead
                foldedAny = true;
                modified = true;
            }
            if (foldedAny) eraseNops(instrs);
        }
}

        // Pass 1d: x & (x-1) -> BLSR (clear the lowest set bit in one op).
        // Runs AFTER the copy-into-ALU fold (Pass 1c) so the "x - 1" producer
        // is the 3-address `sub t, x, 1` (rs1 = the real x) rather than the
        // pre-fold `mov t,x ; sub t,t,1` where the sub's rs1 aliases t.
        // BLSR d, x sets ZF/SF exactly like the AND but CF = (x == 0) where
        // AND cleared it -- so the fold is sound only if no CF consumer reads
        // the flags before a CF writer overwrites them (InstrDesc per-flag
        // masks via InstrAccess::reads/writesFlag ; INC/DEC correctly report
        // NOT writing CF, so the scan walks past them).
static void blsrPass(PeepholeRun& pr, CFGBlock* block) {
        auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
               shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
        auto& instrs = block->irBlock->instructions;
        {
            bool blsrAny = false;
            for (size_t i = 0; i < instrs.size(); ++i) {
                Instruction& instr = instrs[i];
                if (instr.op != Op::AND_RR || instr.rd == NO_REG
                    || instr.rs1 == NO_REG || instr.rs2 == NO_REG
                    || !x64::isPhysicalIndex(instr.rd)) continue;
                size_t p = i; bool haveP = false;
                while (p > 0) { --p; if (instrs[p].op != OpRegistry::NOP) { haveP = true; break; } }
                if (!haveP) continue;
                // "x - 1" producer : `lea t, [x-1]` or `sub t, x, 1` (3-addr).
                const Instruction& m1 = instrs[p];
                bool leaMinus1 = false;
                if (m1.op == Op::LEA_R) {
                    const MemOperand a = memOperand(m1);
                    const RegAddr* r = std::get_if<RegAddr>(&a);
                    leaMinus1 = r && r->index == NO_REG && r->disp == -1;
                }
                const bool subMinus1 = m1.op == Op::SUB_RI && m1.imm == 1;
                if (!(leaMinus1 || subMinus1) || m1.rs1 == NO_REG
                    || !x64::isPhysicalIndex(m1.rs1)) continue;
                const VReg t = m1.rd, x = m1.rs1;
                if (x == t) continue;   // in-place (rd==rs1) : not this idiom
                const bool andMatches = (instr.rs1 == x && instr.rs2 == t)
                                     || (instr.rs1 == t && instr.rs2 == x);
                if (!andMatches) continue;
                // t (the x-1 temp) must be dead after the AND.
                bool tDead = true;
                VRegList uses;
                for (size_t k = i + 1; k < instrs.size(); ++k) {
                    if (instrs[k].op == OpRegistry::NOP) continue;
                    uses.clear();
                    InstrAccess::getUses(instrs[k], uses);
                    for (VReg u : uses) if (u == t) { tDead = false; break; }
                    if (!tDead) break;
                    // getGprDef: same reason as the TEST_RR/AND_RI scan above --
                    // t is a GPR, and an FP call result must not read as a
                    // redefinition of the same index.
                    if (InstrAccess::getGprDef(instrs[k]) == t) break;
                }
                if (tDead && gprLiveOut[block->id].hasIndexGpr(t))
                    tDead = false;
                if (!tDead) continue;
                // CF-liveness scan : a CF read before a CF write is the only
                // unsound shape. Block-end with no CF write -> conservatively
                // unsafe (CF may be live-out).
                bool cfSafe = false;
                for (size_t k = i + 1; k < instrs.size(); ++k) {
                    if (instrs[k].op == OpRegistry::NOP) continue;
                    if (InstrAccess::readsFlag(instrs[k], *cfg.function, rflag::CF)) { cfSafe = false; break; }
                    if (InstrAccess::writesFlag(instrs[k], *cfg.function, rflag::CF)) { cfSafe = true; break; }
                }
                if (!cfSafe) continue;
                CFG_DEBUG_PRINT("Peephole", "x&(x-1) -> BLSR %s, %s\n",
                    x64::gprName(static_cast<int8_t>(hwIndex(instr.rd))),
                    x64::gprName(static_cast<int8_t>(hwIndex(x))));
                instr.op  = Op::BLSR_RR;
                instr.rs1 = x;
                instr.rs2 = NO_REG;   // rd, size unchanged
                instrs[p] = Instr::nop();
                blsrAny = true;
                modified = true;
            }
            if (blsrAny) eraseNops(instrs);
        }
}

        // Pass 2 (super-instruction fusion) is the interpreter-side pass
        // `fuseSuperInstructions` in cfg/transforms/super_instr_fuse.cpp.
        // The fusion is purely an interpreter dispatch-speed optimisation ;
        // the CFG pipeline produces only primitive IR, so pmods are
        // JIT-invariant and the byte emitter sees only ops it has handlers
        // for. The interpreter runs the fuse pass at startup, JIT skips it.
        // Pass 3's ENTER_FRAME / LEAVE_FRAME absorption branches are
        // therefore no-ops here (their precondition does not materialise in
        // the peephole pipeline) ; the SUB RSP + CALL + ADD RSP shadow
        // absorption part of Pass 3 is active.

        // Pass 3: Callee-saved GPR absorption + shadow space absorption
static void frameAbsorbPass(PeepholeRun& pr, CFGBlock* block) {
        auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
               shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
        auto& instrs = block->irBlock->instructions;
        for (size_t i = 0; i < instrs.size(); ++i) {
            // Absorb PUSH_R callee-saved GPRs after ENTER_FRAME
            if (instrs[i].op == OpRegistry::ENTER_FRAME) {
                int64_t mask = 0;
                size_t j = i + 1;
                // Skip NOPs left by Pass 2 (PUSH RBP + MOV + ALLOC_LOCALS → ENTER_FRAME)
                while (j < instrs.size() && instrs[j].op == OpRegistry::NOP) j++;
                while (j < instrs.size() && instrs[j].op == Op::PUSH_R) {
                    int bit = gprBitIndex(static_cast<int8_t>(hwIndex(instrs[j].rs1)));
                    if (bit < 0) break;  // Not a callee-saved GPR
                    mask |= (1LL << bit);
                    instrs[j] = Instr::nop();
                    anyNops = true;
                    calleeSavedAbsorbed++;
                    j++;
                }
                if (mask != 0) {
                    instrs[i].imm = mask;
                    modified = true;
                    CFG_DEBUG_PRINT("Peephole", "Absorbed %d callee-saved PUSH into ENTER_FRAME (mask=0x%llx)\n",
                                   (int)calleeSavedAbsorbed, (unsigned long long)mask);
                }
            }

            // Absorb POP_R callee-saved GPRs before LEAVE_FRAME
            if (instrs[i].op == OpRegistry::LEAVE_FRAME) {
                int64_t mask = 0;
                size_t j = i;
                // Skip NOPs left by earlier passes
                while (j > 0 && instrs[j-1].op == OpRegistry::NOP) j--;
                while (j > 0 && instrs[j-1].op == Op::POP_R) {
                    int bit = gprBitIndex(static_cast<int8_t>(hwIndex(instrs[j-1].rd)));
                    if (bit < 0) break;  // Not a callee-saved GPR
                    mask |= (1LL << bit);
                    instrs[j-1] = Instr::nop();
                    anyNops = true;
                    calleeSavedAbsorbed++;
                    j--;
                }
                if (mask != 0) {
                    instrs[i].imm = mask;
                    modified = true;
                    CFG_DEBUG_PRINT("Peephole", "Absorbed callee-saved POP into LEAVE_FRAME (mask=0x%llx)\n",
                                   (unsigned long long)mask);
                }
            }

            // Absorb SUB_RI RSP + CALL/CALL_INDIRECT + ADD_RI RSP → CALL with shadow flag
            if (instrs[i].op == Op::SUB_RI
                && instrs[i].rd == physGpr(x64::RSP)
                && instrs[i].imm == x64::SHADOW_SPACE_SIZE
                && i + 1 < instrs.size()
                && isCallOp(instrs[i+1].op)) {
                // Set shadow management flag on the CALL
                instrs[i+1].flags |= FLAG_CALL_MANAGES_SHADOW;
                instrs[i] = Instr::nop();
                anyNops = true;
                shadowAbsorbed++;
                modified = true;
                CFG_DEBUG_PRINT("Peephole", "Absorbed SUB RSP into CALL\n");

                // Also absorb the ADD_RI RSP cleanup after the CALL
                if (i + 2 < instrs.size()
                    && instrs[i+2].op == Op::ADD_RI
                    && instrs[i+2].rd == physGpr(x64::RSP)) {
                    instrs[i+2] = Instr::nop();
                    shadowAbsorbed++;
                    CFG_DEBUG_PRINT("Peephole", "Absorbed ADD RSP after CALL\n");
                }
                i += 1;  // Skip past the CALL
                continue;
            }
        }
}

        // Pass 5: Drop redundant 32-bit zero-extend self-ops via a per-
        // block upper-32-zero flow analysis.
        //
        // x86-64 guarantees that any instruction with a 32-bit register
        // destination zero-extends the result into the full 64-bit reg.
        // IRGen emits `MOVX_RR rd, rd` size=4 !FLAG_SIGNED (which lowers
        // to `mov eRd, eRd`)
        // to enforce u32-narrowing, but in practice the producer often
        // already zero-extended rd, making the explicit narrow a no-op.
        //
        // We track a `upperZero[reg]` bit per physical GPR (0..15),
        // forward through the block:
        //   - 32-bit-destination ALU/MOV op writing rd    → upperZero[rd] = true
        //   - MOV_RM size ∈ {1,2,4} + !FLAG_SIGNED         → upperZero[rd] = true
        //     (zero-extending sized load: movzx / 32-bit mov)
        //   - MOVZX_RR_B/W/D                                → upperZero[rd] = true
        //   - 64-bit MOV_RR/COPY rd, rs1                    → upperZero[rd] = upperZero[rs1]
        //   - CALL / CALL_INDIRECT                          → clear all caller-saved
        //   - sign-extending ops (MOV_RM signed, MOVSXD…)   → upperZero[rd] = false
        //   - any other op writing rd                       → upperZero[rd] = false
        //
        // At each `MOVX_RR rd, rd` (size=4, !FLAG_SIGNED), drop if `upperZero[rd]` is already
        // true. Beyond the immediately preceding op, the flow form catches
        // the `rol r8d, cl; mov rcx, r8; mov ecx, ecx` pattern in SHA-1's
        // round body where the upper-zero status flows through a 64-bit
        // MOV_RR.
        // Pass 5b: parallel tracker for sign-extension canonicality. A
        // `MOVX_RR rd, rd` size=4 +FLAG_SIGNED (movsxd eRd→rd) makes rd the
        // sign-extension of its own low 32 bits; a SECOND identical self
        // sign-extend is then a no-op (the low 32 are unchanged). At a signed-
        // narrow return emitCallReturnExtension fires from BOTH the value-
        // producing path AND genFrameExit, emitting the pair back-to-back
        // (`movsxd rax,eax; movsxd rax,eax`); the second is droppable. Mirrors
        // upperZero: set on a kept self sign-extend, inherited through 64-bit
        // MOV_RR/COPY, cleared on any other write / clobber.

        // Per-register state propagation (Pass 5 upper-zero, Pass 6 equiv
        // and dead-MOV) all need to invalidate registers the JIT emitter
        // silently overwrites: caller-saved across CALL/DROP/CORO_YIELD,
        // RCX across shifts whose count operand isn't already RCX, RDX
        // across IDIV/UDIV. inphorm::operandConstraints(instr).gprClobbers
        // is the single source of truth — keep it in sync with reg_alloc's
        // callSites_/divSites_/shiftSites_.

        // A register-form ALU/MOV whose width is <= 32 reads (and writes)
        // its GPR operands as 32-/16-/8-bit registers — never as 64-bit
        // address registers. Used by the dead-self-extension scan below to
        // recognise a NARROW read of a register (one that ignores the upper
        // 32 bits an extension would have set). Memory-form ops (MOV_RM/_MR,
        // *_RM) are excluded: they read base/index at full 64-bit width.
        //
        // LEA_R IS NOT ONE OF THEM, and what separates it is what `size` means.
        // On a memory form `size` is the DATA width while the base is always a
        // full 64-bit address, so `mov eax, [rcx]` reads all of rcx. A LEA
        // performs no memory access: the address expression IS the value, and
        // `size` is the DESTINATION width. `lea eax, [rcx + 1]` truncates the
        // computation to 32 bits, and because carries propagate only low->high,
        // the upper 32 bits of the base (or of an index) cannot affect the low
        // 32 bits of the result. A size=8 LEA does read wide, and the size gate
        // above already excludes it.
static bool deadExtLeaRet() {
    static const bool on = kDeadExtLeaRet.asBool();
    return on;
}

static bool narrowRegForm(const Instruction& J) {
            if (J.size != 1 && J.size != 2 && J.size != 4) return false;
            if (J.op == Op::LEA_R) return deadExtLeaRet();
            if (isGprIntAluOp(J.op)) return true;
            switch (J.op) {
                case Op::MOV_RR:  case Op::MOV_RI:
                case Op::CMP_RR:  case Op::CMP_RI:
                case Op::TEST_RR: case Op::MOVX_RR:
                    return true;
                // An `#asm` block reads its inputs at the width SsaPipeline
                // stamped onto it from `Function::vregClass` -- the same
                // authority, and the same stamp, that SPILL/RELOAD carry. The
                // `J.size` guard at the top of this lambda is what makes it
                // safe: a stamp of 0 ("not recorded") or 8 falls straight
                // through to the conservative answer.
                case Op::ASM_BLOCK:
                    return true;
                default:
                    return false;
            }
}

        // Is the self-extension `MOVX_RR rd, rd` at index `i` DEAD --
        // i.e. are rd's upper bits (the only thing the extension sets, since
        // the low bits equal the source) overwritten before any wide read?
        // Scan forward in the block: a NARROW register read of rd is fine
        // (it ignores the upper bits); a write of rd (def == rd) before any
        // wide read kills the extension's value → dead; anything else (a wide
        // read, a memory/address use, a CALL, an FP-class instruction whose
        // index may alias rd's GPR index, or block end where rd may be
        // live-out) is treated conservatively as a wide observation → keep.
static bool deadSelfExtend(const InstrVec& instrs, size_t i) {
            const VReg rd = instrs[i].rd;
            VRegList uses;
            for (size_t j = i + 1; j < instrs.size(); ++j) {
                const Instruction& J = instrs[j];
                if (J.op == OpRegistry::NOP) continue;
                if (J.isRdFP() || J.isRsFP()) return false;  // class index aliasing
                if (isCallSite(J.op)) return false;          // wide arg reads
                uses.clear();
                InstrAccess::getUses(J, uses);
                bool reads = false;
                for (VReg u : uses) if (u == rd) { reads = true; break; }
                if (reads && !narrowRegForm(J)) return false;  // wide/address read
                if (InstrAccess::getDef(J) == rd) return true;  // overwritten → dead

                // A RETURN ends every register's life except the ones the ABI
                // says the caller may still read: the RETURN REGISTER and the
                // callee-saved set, whose values the caller expects to find
                // intact (post-RA the epilogue's POPs are already emitted, so a
                // callee-saved register here holds what the epilogue restored
                // and must not be reasoned about). Anything else is volatile
                // scratch the caller cannot observe, so an extension of it is
                // dead. Without this the scan gives up at block end and keeps
                // the extension in the commonest shape: a leaf whose whole
                // body is `widen the narrow parameter, compute, return`.
                //
                // The return register comes from inphorm::implicitUses, NOT from
                // getUses: getUses has no X86_RET case at all, so asking it
                // whether the return value is live answers no and deletes the
                // callee's own return canonicalization. That is the same
                // implicit-use set the defState walk below consults, so the two
                // cannot disagree about what a RET reads.
                if (J.op == Op::X86_RET && deadExtLeaRet()) {
                    if (x64::isCalleeSaved(static_cast<int8_t>(hwIndex(rd)))) return false;
                    if (inphorm::implicitUses(J.core()).hasIndexGpr(rd))
                        return false;                       // the returned value
                    return true;                            // volatile scratch
                }
            }
            return false;  // reached block end : rd may be live-out (wide)
}

// Passes 5 and 5b (above): the redundant self zero- and sign-extensions dropped.
static void selfExtendPass(PeepholeRun& pr, CFGBlock* block) {
        auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
               shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
        auto& instrs = block->irBlock->instructions;
        std::array<bool, x64::NUM_GPRS> upperZero;
        upperZero.fill(false);
        std::array<bool, x64::NUM_GPRS> canonicalSign;
        canonicalSign.fill(false);
        for (size_t i = 0; i < instrs.size(); ++i) {
            Instruction& self = instrs[i];
            if (self.op == OpRegistry::NOP) continue;

            // Drop point: MOVX_RR rd, rd (zero-extending self-op) where
            // rd is already known zero-extended. Specifically the size=4
            // !FLAG_SIGNED variant — that's the `mov eRd, eRd` idiom
            // emitted by emitCallReturnExtension after every u32 return.
            // Sign-extending self-ops are NOT droppable here even if the
            // upper bits are clean — they re-establish the sign of the
            // narrow value, which the convention requires.
            if (self.op == Op::MOVX_RR && self.rd == self.rs1 &&
                x64::isPhysicalIndex(self.rd) &&
                !self.hasFlag(FLAG_SIGNED) &&
                self.size == 4 &&
                upperZero[hwIndex(self.rd)]) {
                CFG_DEBUG_PRINT("Peephole",
                    "Drop redundant MOVX_RR (zx) r%u (upper 32 known zero)\n",
                    (unsigned)hwIndex(self.rd));
                self = Instr::nop();
                anyNops = true;
                modified = true;
                continue;  // upperZero[rd] stays true (no-op preserves state)
            }

            // Drop a redundant SELF sign-extend (`MOVX_RR rd, rd` size=4
            // +FLAG_SIGNED) when rd already holds its own sign-extension — the
            // second of a back-to-back `movsxd rax,eax; movsxd rax,eax` pair at
            // a signed-narrow return.
            if (self.op == Op::MOVX_RR && self.rd == self.rs1 &&
                x64::isPhysicalIndex(self.rd) &&
                self.hasFlag(FLAG_SIGNED) &&
                self.size == 4 &&
                canonicalSign[hwIndex(self.rd)]) {
                CFG_DEBUG_PRINT("Peephole",
                    "Drop redundant MOVX_RR (sx) r%u (already sign-canonical)\n",
                    (unsigned)hwIndex(self.rd));
                self = Instr::nop();
                anyNops = true;
                modified = true;
                continue;  // canonicalSign[rd] stays true (no-op preserves state)
            }

            // Drop a DEAD self-extension (`MOVX_RR rd, rd`, any sign) whose
            // upper bits are overwritten before any wide read — e.g. the
            // call-return `movsxd rax, eax` that immediately feeds a 32-bit
            // `add eax, ebx` (which zero-extends, killing the upper bits the
            // movsxd set). Restricted to size=4 : the "low bits equal the
            // source" claim only holds for size=4 (`movsxd r64, r32` reads
            // low 32 and rewrites bits 32..63, leaving low 32 unchanged).
            // A size=1 / size=2 MOVX_RR ACTUALLY MODIFIES bits above the
            // narrow-source width : `movsx r64, r16` reads low 16 and sets
            // bits 16..63 to the sign of bit 15, so bits 16..31 differ from
            // the source. A subsequent size=4 narrowRegForm consumer would
            // read those bits and see a different value than if we dropped
            // the extension -- `int(i16(x))` is exactly this shape.
            if (self.op == Op::MOVX_RR && self.rd == self.rs1 &&
                x64::isPhysicalIndex(self.rd) &&
                !self.isRdFP() &&
                self.size == 4 &&
                deadSelfExtend(instrs, i)) {
                CFG_DEBUG_PRINT("Peephole",
                    "Drop dead self-extension MOVX_RR r%u (upper bits die before wide read)\n",
                    (unsigned)hwIndex(self.rd));
                self = Instr::nop();
                anyNops = true;
                modified = true;
                continue;  // rd value unchanged (low bits); leave tracker state
            }

            // Apply implicit clobbers — caller-saved on CALL/DROP/CORO_YIELD,
            // RCX on shifts whose count isn't already in RCX, RDX on
            // IDIV/UDIV. Without this, upperZero[r] would falsely persist
            // across instructions that the JIT silently overwrites r with.
            //
            // And an ASM_BLOCK writes its out()/clobber() GPRs with arbitrary bits
            // that implicitDefs / getDef never surface (asmWrittenRegs's
            // rationale). Its output may have non-zero upper 32 / a non-
            // canonical sign, so clear both trackers for every written GPR --
            // otherwise a stale upperZero[r]/canonicalSign[r] would let the
            // MOVX_RR self-narrow that cleans the asm's result be dropped.
            (inphorm::implicitDefs(self.core()) | InstrAccess::asmWrittenRegs(self, *cfg.function))
                .onlyFile(RegCls::Gpr).forEach([&](VReg r) {
                    upperZero.at(static_cast<size_t>(hwIndex(r))) = false;
                    canonicalSign.at(static_cast<size_t>(hwIndex(r))) = false;
                });
            // CALL/CALL_INDIRECT/DROP/CORO_YIELD: nothing useful to track on
            // the def either (callResult's contents are unknown). Skip the
            // def-based zx update entirely.
            if (isCallSite(self.op)) continue;

            // upperZero tracks GPR upper-bit-zero only. GPR (RAX..R15), XMM and k registers share
            // the low physreg indices, so an FP def (e.g. `COPY xmm5, xmm3` or `MOVSD_RR`) or a
            // mask def (`kmovq k5, rcx`) must NOT touch the GPR entry at the same index --
            // otherwise its inherited `true` (line below) would let a later GPR `MOVX_RR R13`
            // wrongly drop a needed zero-extension (R13 and xmm5 are both index 5). getGprDef
            // answers NO_REG for both, leaving the GPR entry untouched: the write didn't alter
            // that GPR's upper bits. (copy_elim_ssa's parallel-move resolver guards the same
            // hazard.)
            VReg def = InstrAccess::getGprDef(self);
            if (def == NO_REG) continue;
            if (!x64::isPhysicalIndex(def)) continue;  // virtual reg slips through?

            bool nowZero = false;

            // Inherent-zx ops:
            //   MOV_RM with size ∈ {1,2,4} and !FLAG_SIGNED → emits
            //     movzx (or `mov r32, dword[..]` for size=4), all of
            //     which fully zero-extend rd's upper bits.
            //   MOVX_RR with !FLAG_SIGNED → register zero-extend (movzx
            //     for sub-dword sizes, `mov r32, r32` for size=4).
            // Sign-extending forms set rd to a sign-extended value;
            // upper bits are NOT zero unless the source's MSB is 0,
            // which we don't track. So MOVX_RR + FLAG_SIGNED clears
            // upperZero (handled by the default-false at the top).
            if (self.op == Op::MOVX_RR && !self.hasFlag(FLAG_SIGNED)) {
                nowZero = true;
            }
            // MOVX_RM without FLAG_SIGNED is movzx -> fully zero-extends rd.
            if (!nowZero && self.op == Op::MOVX_RM && !self.hasFlag(FLAG_SIGNED)) {
                nowZero = true;
            }
            // Plain MOV_RM size=4 is `mov r32` -> zero-extends the upper half.
            // (Sub-quad plain MOV_RM is an #asm partial-register write, does
            // NOT zero-extend ; size=8 is a full load whose upper bits are the
            // loaded value's, not zero.)
            if (!nowZero && self.op == Op::MOV_RM && self.operandBytes() == 4) {
                nowZero = true;
            }

            // 32-bit-destination ALU/MOV ops auto-zero-extend. MOV_RM is
            // intentionally NOT in this list — its zx-ness depends on
            // FLAG_SIGNED (size=4 + FLAG_SIGNED is movsxd, which
            // sign-extends, not zero-extends), so it's handled by the
            // explicit inherent-zx switch above.
            if (!nowZero && self.size == 4 &&
                (isGprIntAluOp(self.op) || self.op == Op::MOV_RR ||
                 self.op == Op::MOV_RI || self.op == Op::LEA_R)) {
                nowZero = true;
            }

            // Inheritance through 64-bit MOV_RR / COPY: rd inherits rs1's
            // upper-zero status. (Sized MOV_RR with size==4 is already
            // handled by the 32-bit auto-zx case above.)
            if (!nowZero && self.size != 4) {
                if (VReg s = InstrAccess::copySource(self); x64::isPhysicalIndex(s)) {
                    nowZero = upperZero[hwIndex(s)];
                }
            }

            // Sign-extending ops explicitly destroy upper-zero status.
            // (Default false from `nowZero` already covers this; listed
            // for documentation.)
            //   MOVX_RR with FLAG_SIGNED (any size)

            // Sign-canonical (parallel to nowZero): a kept self sign-extend
            // makes def sign-canonical; a 64-bit MOV_RR/COPY inherits it (the
            // full register is copied, so def == sign-extension of its own low
            // 32 iff the source was); every other write clears it.
            bool nowSign = false;
            if (self.op == Op::MOVX_RR && self.hasFlag(FLAG_SIGNED) &&
                self.extendSourceBytes() == 4) {
                nowSign = true;   // any movsxd r32→r64 leaves def sign-canonical
            } else if (self.op == Op::MOVX_RM && self.hasFlag(FLAG_SIGNED) &&
                       self.operandBytes() == 4) {
                nowSign = true;   // movsxd r64, dword[mem]
            } else if (self.size != 4 &&
                       x64::isPhysicalIndex(InstrAccess::copySource(self))) {
                nowSign = canonicalSign[hwIndex(self.rs1)];  // 64-bit copy inherits
            }

            upperZero[hwIndex(def)] = nowZero;
            canonicalSign[hwIndex(def)] = nowSign;
        }
}

// One register class's state for Pass 6's fused copy-propagation (the GPR arm's comment
// below describes it): each register's canonical source, and the move that last wrote it
// while that move is still a dead-elim candidate. Both arms keep one, over the same 0..15
// physreg index space.
template <size_t N>
struct CopyPropRegs {
    struct DefState { Instruction* movPtr = nullptr; bool hasGenuineUse = false; };
    std::array<int8_t, N> equiv{};
    std::array<DefState, N> defState{};
    bool& anyNops;
    bool& modified;

    CopyPropRegs(bool& nops, bool& mod) : anyNops(nops), modified(mod) {
        for (size_t k = 0; k < N; ++k) equiv[k] = static_cast<int8_t>(k);
    }
    void invalidateUsesOf(int8_t reg) {
        for (size_t k = 0; k < N; ++k)
            if (equiv[k] == reg && static_cast<int8_t>(k) != reg) equiv[k] = static_cast<int8_t>(k);
    }
    void dropCandidateIfDead(int8_t r) {
        if (defState[r].movPtr && !defState[r].hasGenuineUse) {
            *defState[r].movPtr = Instr::nop();
            anyNops = true;
            modified = true;
        }
    }
    // `r` is overwritten: its pending candidate is dead (NOP it) or moot, uses that read
    // through it are void, and it is its own equivalent again.
    void clobber(int8_t r) {
        dropCandidateIfDead(r);
        invalidateUsesOf(r);
        equiv[r] = r;
        defState[r].movPtr = nullptr;
        defState[r].hasGenuineUse = false;
    }
    // Every register of `regs`, all of this tracker's file, is overwritten.
    void clobberAll(PhysRegSet regs) {
        regs.forEach([&](VReg r) {
            const int hw = hwIndex(r);
            if (static_cast<size_t>(hw) >= N)
                throw std::logic_error("CopyPropRegs: register " + std::to_string(r.num())
                                       + " is past the tracked file");
            clobber(static_cast<int8_t>(hw));
        });
    }
};

        // =================================================================
        // Pass 6: FUSED copy-propagation ("chain-MOV substitute" +
        // "dead-MOV-RR drop").
        //
        // Single forward walk. Per-physreg state:
        //   equiv[r]               = canonical-source physreg for whatever
        //                             value r currently holds.
        //   defState[r].movPtr     = the MOV_RR instruction that wrote r,
        //                             if any; this MOV is a dead-elim
        //                             CANDIDATE until either (a) a genuine
        //                             read of r is seen, in which case the
        //                             candidate is invalidated, or (b) r is
        //                             overwritten with no genuine read
        //                             seen, in which case the MOV is NOPed.
        //   defState[r].hasGenuineUse = read flag for the candidate.
        //
        // The KEY property is that EVERY effective read of a physreg
        // gets routed through markGenuineRead at the instruction that
        // performs the read, with no separate forward "is this dead later"
        // scan. So a forgotten implicit-use case becomes "MOV stays alive"
        // (conservative; correct), never "MOV dropped but actually needed"
        // (incorrect).
        //
        // The one trick: a MOV_RR rd,rs1 whose source is being substituted
        // (rs1 -> equiv[rs1]) does NOT count as a genuine use of whatever
        // last wrote rs1 -- substitution is what removes that use. So
        // markGenuineRead is called on the POST-substitute source operand
        // only. The original rs1 stays untouched in defState, leaving its
        // upstream MOV in the dead-elim candidate state.
        //
        // When the MOV did NOT substitute (srcEquiv == origRs1 or would
        // self-copy), the read IS genuine — mark origRs1.
        //
        // Implicit ABI reads at callsites: caller-saved physregs are
        // conservatively marked genuine-read at every CALL / DROP /
        // CORO_YIELD. Callee-saved at a callsite only get marked when
        // they appear in getUses (e.g. CORO_YIELD.rs1, DROP.rs1,
        // CALL_INDIRECT.rs1) — the same getUses Phase B uses for non-
        // callsites. No special-case branching needed.
        // =================================================================
static void gprCopyPropPass(PeepholeRun& pr, CFGBlock* block) {
        auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
               shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
        auto& instrs = block->irBlock->instructions;
        // A file's every number: Phase B's getUses marks a vector operand's read here by its
        // index too (the same-index union the findings queue has), and a vector register
        // reaches 31 at x86-64-v4.
        CopyPropRegs<kFileSpan> g(anyNops, modified);
        auto& fEquiv = g.equiv;
        auto& defState = g.defState;
        auto markGenuineRead = [&](VReg v) {
            if (x64::isPhysicalIndex(v)) defState[hwIndex(v)].hasGenuineUse = true;
        };

        VRegList fUsesScratch;
        for (size_t i = 0; i < instrs.size(); ++i) {
            Instruction& self = instrs[i];
            if (self.op == OpRegistry::NOP) continue;

            // ---- Phase A: full-width MOV_RR (substitute + candidate set).
            if (InstrAccess::isFullWidthMovRR(self) &&
                self.rd != NO_REG && self.rs1 != NO_REG &&
                x64::isPhysicalIndex(self.rd) && x64::isPhysicalIndex(self.rs1)) {
                const int8_t origRs1  = static_cast<int8_t>(hwIndex(self.rs1));
                const int8_t srcEquiv = fEquiv[origRs1];
                const bool substituted =
                    (srcEquiv != origRs1 && srcEquiv != static_cast<int8_t>(hwIndex(self.rd)));

                if (substituted) {
                    CFG_DEBUG_PRINT("Peephole",
                        "Chain-MOV substitute: mov %s, %s -> mov %s, %s\n",
                        x64::gprName((int8_t)hwIndex(self.rd)), x64::gprName(origRs1),
                        x64::gprName((int8_t)hwIndex(self.rd)), x64::gprName(srcEquiv));
                    self.rs1 = physGpr(static_cast<uint8_t>(srcEquiv));
                    modified = true;
                    // Post-substitute source read IS genuine for whatever
                    // defined srcEquiv (upstream chain link still alive).
                    markGenuineRead(physGpr(srcEquiv));
                } else {
                    // No substitution — origRs1 is read directly; that's a
                    // genuine use of whatever defined origRs1, so its
                    // candidate MOV (if any) must survive.
                    markGenuineRead(physGpr(origRs1));
                }

                // Order matters: markGenuineRead must precede
                // dropCandidateIfDead for the rd-aliases-rs1 self-copy
                // case (mov rax, rax with equiv[rax] != rax) — otherwise
                // we'd drop the upstream candidate before recording its
                // read.
                const int8_t rdPhys = static_cast<int8_t>(hwIndex(self.rd));
                g.dropCandidateIfDead(rdPhys);
                g.invalidateUsesOf(rdPhys);
                fEquiv[rdPhys] = fEquiv[hwIndex(self.rs1)];   // post-substitute canonical
                // RSP/RBP are the frame registers: their value is consumed by
                // POP_R / X86_RET / CALL / every memory access, NONE of which
                // this pass enumerates as a use. So a MOV writing them must
                // never be a dead-elim candidate — dropping `mov rsp, rbp` in
                // an epilogue whose callee-saved POPs sit between it and the
                // `pop rbp` (so the LEAVE_FRAME fusion doesn't absorb it)
                // corrupts RSP and crashes at the RET.
                if (rdPhys == x64::RSP || rdPhys == x64::RBP) {
                    defState[rdPhys].movPtr = nullptr;
                    defState[rdPhys].hasGenuineUse = false;
                } else {
                    defState[rdPhys].movPtr = &self;
                    defState[rdPhys].hasGenuineUse = false;
                }
                continue;
            }

            // ---- Phase B: any non-Phase-A instruction.
            // Explicit reads via getUses (rs1/rs2/rs3/callArgs).
            // CALL_INDIRECT-target / CORO_YIELD-value / DROP-value reads
            // all come through here uniformly -- getUses enumerates them
            // per InstrAccess.
            if (!self.isRsFP()) {
                fUsesScratch.clear();
                InstrAccess::getUses(self, fUsesScratch);
                for (VReg u : fUsesScratch) markGenuineRead(u);
            } else {
                // An FP-source instruction is NOT wholly FP: it can still read
                // GPRs as memory address operands. A fused SSE memory op
                // (MULSD_RM_MEM..: XMM accumulator in rs1, GPR base in rs2, GPR
                // index in rs3) and an FP store (MOVSD_MR..: GPR base in rd) both
                // have isRsFP()==true yet genuinely read GPR address registers.
                // The GPR arm must mark those reads -- otherwise the MOV defining
                // the base looks dead and gets NOPed at end-of-block, leaving
                // `mulsd [stale_base]`.
                //
                // Consult the operand shape so ONLY GPR-class source slots are
                // marked : rs1 is the XMM accumulator (cls Xmm) and must NOT
                // pollute the GPR-indexed defState (GPR and XMM share the 0..15
                // physreg index space post-regalloc). rd-as-base for FP stores
                // is a GPR use (isRdUse && !isRdFP), mirroring getUses's own rd
                // handling.
                const opshape::OperandShape sh = opshape::operandShape(self.op);
                auto markGprUse = [&](const opshape::Slot& sl, VReg r) {
                    if (r != NO_REG && sl.isUse() && sl.cls == opshape::Cls::Gpr)
                        markGenuineRead(r);
                };
                markGprUse(sh.rs1, self.rs1);
                markGprUse(sh.rs2, self.rs2);
                markGprUse(sh.rs3, self.rs3);
                if (InstrAccess::isRdUse(self.op) && self.rd != NO_REG &&
                    !self.isRdFP()) {
                    markGenuineRead(self.rd);
                }
            }

            // Implicit GPR uses (RAX at X86_RET, RAX/RBP at LEAVE_FRAME).
            inphorm::implicitUses(self.core()).onlyFile(RegCls::Gpr).forEach([&](VReg r) {
                defState.at(static_cast<size_t>(hwIndex(r))).hasGenuineUse = true;
            });

            // Implicit ABI param-reg reads at callsites — caller-saved
            // physregs hold args through the ABI but aren't in getUses
            // post-CC-lowering. Conservative: mark every caller-saved as
            // genuinely read at any callsite.
            if (isCallSite(self.op)) {
                for (size_t cs = 0; cs < x64::NUM_CALLER_SAVED; ++cs) {
                    int8_t r = x64::CALLER_SAVED[cs];
                    if (r >= 0 && r < static_cast<int8_t>(x64::NUM_GPRS))
                        defState[r].hasGenuineUse = true;
                }
            }

            // Implicit clobbers (IDIV RAX/RDX, shifts RCX, callsite
            // caller-saved set). A clobbered reg's prior candidate becomes
            // either dead (NOP it) or moot (overwritten); equiv is reset.
            // callGprClobber, not raw implicitDefs: this arm DELETES the prior candidate
            // (dropCandidateIfDead NOPs it). Treating a call as clobbering a register it
            // actually preserves makes a still-live def look dead and removes it.
            g.clobberAll(callGprClobber(self));
            // ASM_BLOCK writes its out()/clobber() GPR physregs -- not in
            // implicitDefs nor getDef (see the XMM arm's twin for the full
            // rationale). Reset equiv/state so a pre-asm marshal equivalence
            // isn't propagated across the block onto the asm's output reload.
            g.clobberAll(InstrAccess::asmWrittenRegs(self, *cfg.function).onlyFile(RegCls::Gpr));

            // Callsites: the CALL/DROP/CORO_YIELD's def (e.g. CALL.rd =
            // RAX return) is already handled by the caller-saved clobber
            // sweep above; no further def processing needed.
            if (isCallSite(self.op)) continue;

            // Explicit GPR def — same rules as a clobber on that reg. getGprDef: an XMM's or a
            // k register's def is no GPR's (`kmovq k3, rcx` read as index 3 killed RBX's pending
            // move, the copy a later block read).
            VReg def = InstrAccess::getGprDef(self);
            if (x64::isPhysicalIndex(def)) {
                const int8_t r = static_cast<int8_t>(hwIndex(def));
                g.clobber(r);
                // MOV_RI candidacy : a `mov rd, imm` becomes a dead-elim
                // candidate identical to MOV_RR. If a later write to rd
                // arrives before any read, this MOV_RI is dead. Cheap
                // way to kill the `mov ecx, 1 ; mov ecx, 1` back-to-back
                // idiom Phorm's regalloc / phi-lowering leaves behind
                // when a constant is materialized redundantly. Skip
                // RSP/RBP for the same reason Phase A does (no getUses
                // shape enumerates their reads).
                if (self.op == Op::MOV_RI && r != x64::RSP && r != x64::RBP) {
                    defState[r].movPtr = &self;
                }
            }
        }

        // End-of-block: pending candidates without a genuine read AND not
        // live-out are dead. Uses the GPR-precise live-out (above), NOT the
        // class-conflated block->liveOut — an XMM def at a shared physreg
        // index must not be read as a GPR kill.
        const PhysRegSet blkGprLiveOut = gprLiveOut[block->id];
        auto gprLiveOutTest = [&](size_t r) { return blkGprLiveOut.contains(physGpr(static_cast<int>(r))); };
        for (size_t r = 0; r < x64::NUM_GPRS; ++r) {
            if (defState[r].movPtr && !defState[r].hasGenuineUse &&
                !gprLiveOutTest(r)) {
                const Instruction* m = defState[r].movPtr;
                CFG_DEBUG_PRINT("Peephole",
                    "Pass6 NOP dead-candidate MOV %s <- %s (never marked read) in %s\n",
                    x64::gprName((int8_t)hwIndex(m->rd)),
                    m->rs1 != NO_REG ? x64::gprName((int8_t)hwIndex(m->rs1)) : "imm",
                    blockId(block).c_str());
                *defState[r].movPtr = Instr::nop();
                anyNops = true;
                modified = true;
            }
        }
}

        // =================================================================
        // Pass 6 (XMM arm): the same fused copy-propagation, generalized to
        // the XMM register class. GPR (RAX..R15) and XMM (xmm0..15) share
        // hardware indices 0..15, which these arrays are keyed by, so the two
        // classes need SEPARATE equiv/defState arrays (a `mov rax,..` and a
        // `movsd xmm0,..` both touch index 0 but are unrelated registers). The GPR arm above
        // deliberately skips FP operands (`isRsFP()`/`isRdFP()`/getXmmDef
        // ops); this arm handles exactly those.
        //
        // ONE capability beyond the GPR arm: it substitutes a propagated copy
        // into a NON-MOV consumer's operand (e.g. `mulsd xmm2, xmm3` ->
        // `mulsd xmm2, xmm1` when xmm3 is a dead copy of the loop-invariant
        // xmm1), then drops the now-dead `movsd xmm3, xmm1`. That is always
        // sound for XMM because no XMM register is ever a memory base/index —
        // there is no address-register aliasing hazard that makes the GPR arm
        // restrict substitution to MOV->MOV chains (e.g. the redundant
        // invariant-FP-operand move of a matmul inner loop).
static void xmmCopyPropPass(PeepholeRun& pr, CFGBlock* block) {
        auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
               shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
        auto& instrs = block->irBlock->instructions;
        CopyPropRegs<x64::NUM_VEC_REGS> x(anyNops, modified);
        auto& xEquiv = x.equiv;
        auto& xDefState = x.defState;
        auto xMarkRead = [&](VReg v) {
            if (x64::isPhysicalXmm(v)) xDefState[hwIndex(v)].hasGenuineUse = true;
        };

        // Pointers to the XMM-class use operand slots copy-prop may SUBSTITUTE in a
        // NON-Phase-A instr, as mutable slots. A WHITELIST, deliberately narrower
        // than InstrAccess::getXmmUses: an op not listed keeps its operands, and
        // the genuine-read marking below still covers it through getXmmUses. The
        // caller skips any slot that equals rd (the two-address dest-alias
        // accumulator — substituting it would drop the rd<-itself half the
        // emitter relies on); the rest are independent sources. Load-fused
        // immediates (ADDSD_RM..) have rs1==rd, so listing rs1 here is harmless
        // (the ==rd skip drops it).
        auto xmmUseSlots = [](Instruction& in, std::array<VReg*, 2>& out) -> int {
            switch (in.op) {
                case Op::MOVSD_MR:  case Op::MOVSS_MR:       // store: value = rs1
                case Op::MOVAPD_MR: case Op::MOVAPS_MR:
                case Op::VMOVAPD_MR: case Op::VMOVAPS_MR:
                case Op::MOVD_RX:   case Op::MOVQ_RX:
                case Op::VMOVD_RX:  case Op::VMOVQ_RX:
                case Op::CVTTSD2SI_RR: case Op::CVTTSS2SI_RR:
                case Op::CVTSD2SI_RR:  case Op::CVTSS2SI_RR:
                case Op::CVTSD2SS_RR:  case Op::CVTSS2SD_RR:
                case Op::ROUNDSS_RRI:  case Op::ROUNDSD_RRI:
                case Op::SQRTSD_RR: case Op::SQRTSS_RR:
                case Op::ADDSD_RM:  case Op::SUBSD_RM:
                case Op::MULSD_RM:  case Op::DIVSD_RM:
                case Op::ADDSS_RM:  case Op::SUBSS_RM:
                case Op::MULSS_RM:  case Op::DIVSS_RM:
                    out[0] = &in.rs1; return 1;
                case Op::ADDSD_RR:  case Op::SUBSD_RR:
                case Op::MULSD_RR:  case Op::DIVSD_RR:
                case Op::ADDSS_RR:  case Op::SUBSS_RR:
                case Op::MULSS_RR:  case Op::DIVSS_RR:
                case Op::UCOMISD_RR: case Op::UCOMISS_RR:
                case Op::ADDPD_RR:  case Op::SUBPD_RR:
                case Op::MULPD_RR:  case Op::DIVPD_RR:
                case Op::ADDPS_RR:  case Op::SUBPS_RR:
                case Op::MULPS_RR:  case Op::DIVPS_RR:
                case Op::VADDPD_RR: case Op::VSUBPD_RR:
                case Op::VMULPD_RR: case Op::VDIVPD_RR:
                case Op::VADDPS_RR: case Op::VSUBPS_RR:
                case Op::VMULPS_RR: case Op::VDIVPS_RR:
                    out[0] = &in.rs1; out[1] = &in.rs2; return 2;
                default: return 0;
            }
        };
        // Substitute one INDEPENDENT XMM source slot through xEquiv (rewrite
        // only — the genuine-read marking is done afterward over the precise
        // getXmmUses set, so the post-substitute source is marked read while
        // the bypassed original stays in the dead-elim state).
        // A copy may bridge a value down from 16..31 (`COPY xmm2, xmm16`), and an op with no
        // EVEX form at its width (the scalar SSE/VEX moves and arithmetic) cannot name the
        // upper register: the rename is kept only when `in` still encodes, else the slot keeps
        // the low register and the bridging copy stays live through its read.
        auto renameXmmSlot = [&](Instruction& in, VReg* slot, int8_t to) -> bool {
            const VReg was = *slot;
            *slot = physVec(static_cast<uint8_t>(to));
            if (InstrAccess::encodableWithItsRegisters(in)) {
                modified = true;
                return true;
            }
            CFG_DEBUG_PRINT("Peephole", "xmm copy-prop: %s keeps xmm%u, cannot name xmm%u\n",
                            opToString(in.op), (unsigned)hwIndex(was), (unsigned)to);
            *slot = was;
            return false;
        };
        auto substituteXmmSlotNoMark = [&](Instruction& in, VReg* slot) {
            if (!x64::isPhysicalXmm(*slot)) return;
            const int8_t orig = static_cast<int8_t>(hwIndex(*slot));
            const int8_t eq   = xEquiv[orig];
            if (eq != orig) renameXmmSlot(in, slot, eq);
        };

        std::array<VReg*, 2> xSlots{};
        VRegList xUsesScratch;
        for (size_t i = 0; i < instrs.size(); ++i) {
            Instruction& self = instrs[i];
            if (self.op == OpRegistry::NOP) continue;

            // ---- Phase A: XMM reg-reg move (MOVSD/SS_RR, COPY-FP).
            // Substitute the source through xEquiv and set the dead-elim
            // candidate on rd. XMM has no frame/address registers, so (unlike
            // the GPR arm) there is no RSP/RBP guard.
            const bool isXmmMove =
                (self.op == Op::MOVSD_RR || self.op == Op::MOVSS_RR ||
                 (self.op == Op::COPY && self.isRdFP()));
            if (isXmmMove && self.rd != NO_REG && self.rs1 != NO_REG &&
                x64::isPhysicalXmm(self.rd) && x64::isPhysicalXmm(self.rs1)) {
                const int8_t origRs1  = static_cast<int8_t>(hwIndex(self.rs1));
                const int8_t srcEquiv = xEquiv[origRs1];
                const bool substituted =
                    (srcEquiv != origRs1 && srcEquiv != static_cast<int8_t>(hwIndex(self.rd))) &&
                    renameXmmSlot(self, &self.rs1, srcEquiv);
                if (substituted) {
                    xMarkRead(physVec(srcEquiv));
                } else {
                    xMarkRead(physVec(origRs1));
                }
                const int8_t rdPhys = static_cast<int8_t>(hwIndex(self.rd));
                x.dropCandidateIfDead(rdPhys);
                x.invalidateUsesOf(rdPhys);
                xEquiv[rdPhys] = xEquiv[hwIndex(self.rs1)];
                xDefState[rdPhys].movPtr = &self;
                xDefState[rdPhys].hasGenuineUse = false;
                continue;
            }

            // ---- Phase B: any other instruction.
            // (1) Copy-prop substitute the INDEPENDENT XMM source operands
            // through xEquiv. A two-address op names one source operand in rd
            // (the accumulator: `op rd, src` reads and writes rd); that operand
            // (== rd) must NOT be substituted — rewriting it would drop the
            // rd<-itself half. So substitute only slots whose register != rd.
            // Comparing to rd (rather than assuming rs1 or rs2) is robust to
            // operand ordering and to the load-fused rs1==rd immediates.
            {
                const VReg rd = self.rd;
                const int n = xmmUseSlots(self, xSlots);
                for (int s = 0; s < n; ++s) {
                    if (*xSlots[s] != rd) substituteXmmSlotNoMark(self, xSlots[s]);
                }
            }

            // (2) Mark every XMM use (post-substitution, via the precise
            // getXmmUses set) as a genuine read so its defining copy survives.
            // This covers the two-address accumulator (== rd), the post-
            // substitute independent sources, and the rs1 of any op not in
            // xmmUseSlots (e.g. the load-fused ADDSD_RM/MULSD_RM) — guaranteeing
            // no live copy is dropped. Reading the operands AFTER substitution
            // means the bypassed original is absent here and stays droppable.
            xUsesScratch.clear();
            InstrAccess::getXmmUses(self, xUsesScratch);
            for (VReg u : xUsesScratch) xMarkRead(u);

            // Implicit XMM return-register reads at function exit (the FP
            // return value); keeps the return-value moves alive.
            if (readsXmmRetReg(self.op)) x64::kXmmRetRegs.forEach(xMarkRead);

            // (2) Callsite ABI reads + XMM clobbers. FP arguments travel in
            // the ABI's XMM parameter registers, and a CALL clobbers the
            // caller-saved ones -- conservatively mark that union genuinely
            // read at any callsite (CALL / DROP / CORO_YIELD), then clear
            // their state via the xmmClobbers sweep below.
            //
            // The bound MUST come from the ABI tables: Win64's XMM0..XMM5
            // excludes XMM6 and XMM7, plain FP parameter registers on SysV,
            // and a move marshalling an argument into either would have no
            // recorded use and be deleted as dead.
            if (isCallSite(self.op)) {
                for (size_t k = 0; k < x64::NUM_XMM_CALLER_SAVED; ++k)
                    xDefState[x64::XMM_CALLER_SAVED[k]].hasGenuineUse = true;
                for (size_t k = 0; k < x64::NUM_XMM_PARAM_REGS; ++k)
                    xDefState[x64::XMM_PARAM_REG[k]].hasGenuineUse = true;
            }
            x.clobberAll(inphorm::implicitDefs(self.core()).onlyFile(RegCls::Vec));
            // An ASM_BLOCK writes its out()/clobber() physregs. Those are NOT in
            // implicitDefs (table-driven, no per-instance asm payload) nor in
            // getXmmDef (a single vreg), so without this the equiv from a pre-asm
            // marshal (`COPY xmm0, xmm15` making xmm0==xmm15) survives ACROSS the
            // block and gets used to rewrite the post-asm output reload
            // (`movapd xmm15, xmm0`) into a self-move that then dies -- so the
            // asm's OUTPUT (in xmm0) is never read and a stale value (xmm15) is
            // consumed instead. Reset equiv/state for the asm's written XMM regs.
            x.clobberAll(InstrAccess::asmWrittenRegs(self, *cfg.function).onlyFile(RegCls::Vec));
            if (isCallSite(self.op)) continue;

            // (3) XMM def — same rules as a clobber on that reg.
            VReg xdef = InstrAccess::getXmmDef(self);
            if (x64::isPhysicalXmm(xdef)) {
                const int8_t r = static_cast<int8_t>(hwIndex(xdef));
                x.clobber(r);
            }
        }

        // End-of-block: pending XMM candidates without a genuine read AND not
        // live-out are dead. (block->liveOut conflates GPR/XMM at shared
        // indices 0..15, but a false-positive there only ever PREVENTS a drop,
        // never forces one — conservatively safe.)
        for (size_t r = 0; r < x64::NUM_VEC_REGS; ++r) {
            if (xDefState[r].movPtr && !xDefState[r].hasGenuineUse &&
                !xmmLiveOut[block->id].contains(physVec(static_cast<int>(r)))) {
                *xDefState[r].movPtr = Instr::nop();
                anyNops = true;
                modified = true;
            }
        }
}

    // ------------------------------------------------------------------
    // Post-RA producer->copy coalescing (arg-into-param-reg).
    //
    // Both clang and msvc compute a call argument straight into its param
    // register (`lea ecx, [rdi-1]`); phorm routes it through a scratch then a
    // marshal copy (`lea rax, [rdi-1]; mov rcx, rax`). When a producer's
    // physical destination dies into a later physical-reg copy and the copy's
    // destination is untouched across the gap, retarget the producer to write
    // the copy's destination directly and drop the copy. (For ADD/SUB-imm
    // producers emit_prepare then folds the retargeted op to a 3-address LEA,
    // matching the reference compilers exactly; for other producers it still
    // removes the marshal MOV.)
    //
    // Runs AFTER the main loop on purpose: the main loop's copy-propagation
    // first folds `mov rax, rdi; sub rax, rax, 1` into the clean 3-address
    // `sub rax, rdi, 1` whose producer no longer reads its own dest.
    //
    // Guards (straight-line, single block):
    //   - copy is MOV_RR/COPY pd<-vs, both physical GPRs, pd != vs, not FP;
    //   - producer p (nearest earlier def of vs) is a pure-def retargetable op
    //     (no implicit RCX/RDX coupling -- shifts/div excluded), not FP, and
    //     does NOT read pd or vs-as-source;
    //   - the gap (p, copy) touches neither pd nor vs and contains no call;
    //   - vs is dead after the copy (the copy is its last use), checked in
    //     block then against gprLiveOut at the boundary.
// PHORM_VERIFY: independently confirm the deadness CLAIM before
// acting on it. A GPR/XMM index-aliasing error
// ends the same way -- a transform concludes "this register is
// dead" and it is not -- and the claim rests on
// `gprLiveOut`, which is exactly what a mis-classified def
// corrupts. So re-derive it a different way: walk the CFG from
// the copy at `ins[j]` and look for a real read of `vs` before a
// class-correct GPR redefinition. This does NOT consult
// gprLiveOut, so a spurious kill cannot hide from it.
//
// Whole-CFG and allocation-heavy, hence verify-only; the pass
// itself keeps using the cheap local test.
template <class UsesReg>
static void verifyCoalesceDeadness(CFG& cfg, CFGBlock* block, InstrVec& ins, size_t j, VReg vs,
                                   VReg pd, UsesReg usesReg) {
                    CFG_PASS_TIME("Verify::PeepholeReadsLater");
                    std::vector<CFGBlock*> work;
                    std::unordered_set<CFGBlock*> seen;
                    bool readsLater = false, settled = false;
                    // Rest of THIS block first, then successors.
                    // A redefinition is not only an explicit GPR def: a call
                    // CLOBBERS every caller-saved register (so a later read of
                    // one is reading the call's result, not `vs`), and some ops
                    // define registers implicitly. Missing these makes the check
                    // report every post-call read of RAX.
                    // callGprClobber covers BOTH the call case and the implicit-def case,
                    // and honours the per-callee mask. With the blanket caller-saved set
                    // here a value kept in a volatile across a call that does not clobber
                    // it would look "redefined by the call", and the later read would never
                    // count. And an `#asm` block writes its OUTPUTS through its payload,
                    // which `getGprDef` never shows: an inlined `out(rax, ...)` in a loop
                    // would make every later read of RAX look like a read of the coalesced
                    // value.
                    auto redefines = [&](Instruction& q) {
                        if (InstrAccess::getGprDef(q) == vs) return true;
                        if (callGprClobber(q).hasIndexGpr(vs)) return true;
                        if (q.op != Op::ASM_BLOCK || !cfg.function) return false;
                        return InstrAccess::writtenPhysRegs(q, *cfg.function).hasIndexGpr(vs);
                    };
                    for (size_t k = j + 1; k < ins.size(); ++k) {
                        if (ins[k].op == OpRegistry::NOP) continue;
                        if (usesReg(ins[k], vs)) { readsLater = true; break; }
                        if (redefines(ins[k])) { settled = true; break; }
                    }
                    if (!settled && !readsLater)
                        for (CFGBlock* s : block->successors) work.push_back(s);
                    while (!work.empty() && !readsLater) {
                        CFGBlock* b = work.back(); work.pop_back();
                        if (!b || !b->reachable || !b->irBlock || !seen.insert(b).second) continue;
                        bool redefined = false;
                        for (auto& q : b->irBlock->instructions) {
                            if (q.op == OpRegistry::NOP) continue;
                            if (usesReg(q, vs)) { readsLater = true; break; }
                            if (redefines(q)) { redefined = true; break; }
                        }
                        if (!redefined)
                            for (CFGBlock* s : b->successors) work.push_back(s);
                    }
                    if (readsLater) {
                        std::ostringstream loc;
                        loc << blockId(block) << "[" << j << "]";
                        std::ostringstream det;
                        det << "arg-coalesce is about to retarget the producer of gpr "
                            << static_cast<unsigned>(hwIndex(vs)) << " to gpr " << static_cast<unsigned>(hwIndex(pd))
                            << " and drop the copy, on the claim that gpr " << static_cast<unsigned>(hwIndex(vs))
                            << " is dead here -- but a CFG walk finds a later READ of it"
                               " before any redefinition. The dropped copy's value is"
                               " still needed (stale liveness, e.g. a def bucketed into"
                               " the wrong register class)";
                        phorm_verify::record("post-coloring",
                                             cfg.function ? cfg.function->name.c_str() : "?",
                                             loc.str(), "false-dead-coalesce", det.str());
                    }
}

static void argCoalescePass(PeepholeRun& pr) {
    auto& [cfg, modified, cmpToTest, redundantCmp, andTestFolded, calleeSavedAbsorbed,
           shadowAbsorbed, anyNops, xmmLiveOut, gprLiveOut] = pr;
    {
        auto isRetargetableProducer = [](Op op) -> bool {
            switch (op) {
                case Op::LEA_R:
                case Op::MOV_RI: case Op::MOV_RR: case Op::MOV_RM:
                case Op::MOVX_RM:
                case Op::MOVX_RR:
                PHORM_CASES_ADD_SUB_LOGIC:
                case Op::IMUL_RR: case Op::IMUL_RI:
                case Op::INC_R:   case Op::DEC_R:
                case Op::NEG_R:   case Op::NOT_R:
                    return true;
                default:
                    return false;
            }
        };
        VRegList uscratch;
        auto touchesReg = [&](Instruction& in, VReg r) -> bool {
            return InstrAccess::touchesGprReg(in, r, uscratch);
        };
        // Does `in` define GPR `r`? getDef is register-CLASS-AGNOSTIC and post-
        // RegRewrite GPR and XMM both occupy indices 0..15, so a raw
        // `getDef(in) == r` says yes for `call fp_fn -> XMM6` when r is GPR 6
        // (RSI). That is the same aliasing the interpreter guards at the CALL
        // arm of op_registry (`!instr.isResultFP() && callResult < NUM_GPRS`).
        //
        // Only the deadness scan below needs this: there a wrong "yes" concludes
        // vs was redefined and is therefore DEAD, which retargets its producer
        // and drops the copy while later instructions still read vs. Everywhere
        // else in this pass a wrong "yes" only forces a conservative bail.
        auto definesGpr = [&](Instruction& in, VReg r) -> bool {
            return InstrAccess::getGprDef(in) == r && r != NO_REG;
        };
        auto usesReg = [&](Instruction& in, VReg r) -> bool {
            uscratch.clear();
            InstrAccess::getUses(in, uscratch);
            for (VReg u : uscratch) if (u == r) return true;
            return inphorm::implicitUses(in.core()).hasIndexGpr(r);
        };

        for (auto& block : cfg.blocks) {
            if (!block->reachable) continue;
            auto& ins = block->irBlock->instructions;
            bool blkNops = false;
            for (size_t j = 0; j < ins.size(); ++j) {
                Instruction& mov = ins[j];
                if ((mov.op != Op::MOV_RR && mov.op != Op::COPY) ||
                    mov.isRdFP() || mov.isRsFP())
                    continue;
                const VReg pd = mov.rd, vs = mov.rs1;
                if (!x64::isPhysicalIndex(pd) || !x64::isPhysicalIndex(vs) || pd == vs) continue;

                // Walk back to the producer of vs, validating the gap.
                size_t pi = 0; bool found = false, bail = false;
                for (size_t s = j; s-- > 0; ) {
                    Instruction& p = ins[s];
                    if (p.op == OpRegistry::NOP) continue;
                    if (isCallSite(p.op)) { bail = true; break; }
                    const VReg pdef = p.isRdFP() ? NO_REG : InstrAccess::getDef(p);
                    if (pdef == vs) { pi = s; found = true; break; }
                    if (touchesReg(p, pd) || usesReg(p, vs)) { bail = true; break; }
                }
                if (bail || !found) continue;

                Instruction& prod = ins[pi];
                if (!isRetargetableProducer(prod.op)) continue;
                if (prod.isRdFP()) continue;
                // A producer that READS pd is normally not retargetable: the
                // emitter may lower a three-address `op rd, rs1, rs2` as
                // `mov rd, rs1 ; op rd, rs2`, clobbering pd before the read.
                //
                // Two producers are exempt because they reach the CPU in a
                // genuinely three-address form, so `x = f(x)` is well-defined:
                // LEA_R already is one, and an ADD_RI/SUB_RI with rd != rs1 is
                // lowered to a `lea` by emit_prepare (the note at the top of
                // this pass says so). The ADD/SUB case costs one extra
                // condition -- that lowering DROPS the flags those ops set, so
                // it is only legal where the flags are already dead, the same
                // check Pass 1c makes for the same reason.
                //
                // This is what unlocks the LOOP-CARRIED PHI COPY. PhiDestruct
                // mints its per-edge copies after coloring is finished and no
                // pass revisits them -- the Coalescer runs BEFORE phi
                // destruction, so when it looks there is still a phi and no
                // copy to coalesce. A latch stepping its IV would otherwise pay
                // `sub rTmp, rIV, k ; mov rIV, rTmp` every iteration instead of
                // stepping in place.
                // NEVER for RSP/RBP. `mov rbp, rsp` and `mov rsp, rbp` in the
                // FRAMED prologue and epilogue are both "the producer reads pd",
                // so the exemption would retarget the RBP producer to write RSP
                // and delete `mov rsp, rbp`, destroying the frame wherever RBP
                // is live as the frame pointer (PHORM_OMIT_FP=0). These two
                // registers are machine state, not values, so exempt them
                // explicitly.
                const bool frameReg =
                    pd == physGpr(x64::RSP) || pd == physGpr(x64::RBP) ||
                    vs == physGpr(x64::RSP) || vs == physGpr(x64::RBP);
                const bool threeAddrSafe =
                    !frameReg &&
                    (prod.op == Op::LEA_R ||
                     ((prod.op == Op::ADD_RI || prod.op == Op::SUB_RI) &&
                      prod.rd != prod.rs1 &&
                      InstrAccess::flagsDeadAfterInBlock(ins, pi, *cfg.function)));
                if (usesReg(prod, pd) && !threeAddrSafe) {
                    CFG_DEBUG_PRINT("Peephole", "coal-rej: prod reads pd r%u (%s)\n",
                                    (unsigned)hwIndex(pd), opToString(prod.op));
                    continue;
                }
                if (usesReg(prod, vs)) {               // read-modify of vs (not a pure def)
                    CFG_DEBUG_PRINT("Peephole", "coal-rej: prod reads vs r%u\n", (unsigned)hwIndex(vs));
                    continue;
                }

                // vs must be dead after the copy.
                bool vsDead = true, resolved = false;
                for (size_t k = j + 1; k < ins.size(); ++k) {
                    Instruction& q = ins[k];
                    if (q.op == OpRegistry::NOP) continue;
                    if (usesReg(q, vs)) { vsDead = false; resolved = true; break; }
                    // A call kills vs ONLY if that call actually clobbers it. Callee-saved
                    // survives by the ABI, and under PHORM_IPA_CLOBBER a caller-saved
                    // register survives too when the callee's mask says it is untouched --
                    // so keep scanning in both cases rather than concluding vs is dead.
                    //
                    // Testing the blanket caller-saved set here is wrong under that flag:
                    // `resolved = true` with `vsDead` still true SKIPS the gprLiveOut check
                    // below, so a value read in a SUCCESSOR block would be declared dead,
                    // its producer retargeted, and its marshal copy dropped.
                    if (isCallSite(q.op) && callGprClobber(q).hasIndexGpr(vs)) {
                        resolved = true; break;
                    }
                    if (definesGpr(q, vs)) {
                        CFG_DEBUG_PRINT("Peephole",
                            "Coalesce deadness: vs=r%u redefined by %s (rd=%d rdFP=%d) -> dead\n",
                            (unsigned)hwIndex(vs), renderInstr(q).c_str(), (int)q.rd.num(),
                            q.isRdFP() ? 1 : 0);
                        resolved = true; break;
                    }
                }
                const bool vsLiveOut = gprLiveOut[block->id].hasIndexGpr(vs);
                if (!resolved && vsLiveOut) vsDead = false;
                if (!vsDead) {
                    CFG_DEBUG_PRINT("Peephole",
                        "coal-rej: vs r%u not dead after copy (resolved=%d liveOut=%d)\n",
                        (unsigned)hwIndex(vs), resolved ? 1 : 0, vsLiveOut ? 1 : 0);
                    continue;
                }

                if (phorm_verify::enabled())
                    verifyCoalesceDeadness(cfg, block.get(), ins, j, vs, pd, usesReg);

                CFG_DEBUG_PRINT("Peephole",
                    "Coalesce producer->copy : r%u retargeted to r%u, drop MOV\n",
                    (unsigned)hwIndex(vs), (unsigned)hwIndex(pd));
                prod.rd = pd;
                mov = Instr::nop();
                blkNops = true;
                modified = true;
            }
            if (blkNops) eraseNops(ins);
        }
    }
}

// Does the compare at `at` repeat an earlier one in its block -- the same op, operands,
// immediate and width -- with nothing between that writes the flags or either compared
// register? Then its flags are already the ones the earlier compare left. Two selects on
// one value each bring a compare of their own (`x > 0 ? .. : (x < 0 ? .. : ..)`), and a CMOV
// between them writes no flag.
//
// What may stand between is a closed list of register writers that set no flag, each
// checked against the flag table as well: anything else ends the search.
static bool repeatsEarlierCompare(const InstrVec& instrs, size_t at, const Function& fn) {
    const Instruction& cmp = instrs[at];
    const bool registerCompare = cmp.op == Op::TEST_RR || cmp.op == Op::CMP_RR ||
                                 cmp.op == Op::CMP_RI || cmp.op == Op::TEST_RI;
    if (!registerCompare) return false;
    for (size_t k = at; k-- > 0; ) {
        const Instruction& in = instrs[k];
        if (in.op == OpRegistry::NOP) continue;
        if (in.op == cmp.op && in.rs1 == cmp.rs1 && in.rs2 == cmp.rs2 && in.imm == cmp.imm &&
            in.operandBytes() == cmp.operandBytes())
            return true;
        const bool plainWriter = in.op == Op::MOV_RR || in.op == Op::MOV_RI || in.op == Op::COPY ||
                                 in.op == Op::MOVX_RR || in.op == Op::LEA_R || isCmovccRR(in.op) ||
                                 jccForSetccOp(in.op) != OpRegistry::NOP;
        if (!plainWriter || in.isRdFP() || InstrAccess::flagDefs(in, fn) != 0) return false;
        const VReg written = InstrAccess::getGprDef(in);
        if (written == NO_REG || written == cmp.rs1 || written == cmp.rs2) return false;
    }
    return false;
}

static int gprBitIndex(int8_t reg) {
    switch (reg) {
        case x64::RBX: return 0;
        case x64::RSI: return 1;
        case x64::RDI: return 2;
        case x64::R12: return 3;
        case x64::R13: return 4;
        case x64::R14: return 5;
        case x64::R15: return 6;
        default: return -1;
    }
}


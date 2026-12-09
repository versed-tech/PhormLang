#pragma once

// ============================================================================
// Shared register-interference rules
// ============================================================================
//
// Consumed by:
//   - cfg/analyses/interference_graph.cpp -- builds the explicit V*V graph
//     for biasRepairColors + the legacy MCS-PEO greedy colorer.
//   - cfg/transforms/integrated_alloc.cpp -- the chordal dom-walk
//     colorer (tryColorOnceDomWalk), which does NOT materialise a graph.
//
// Both consumers MUST agree on which (def, other) pairs interfere.
// Centralising the rules here keeps two parallel switch statements from
// drifting apart: a rule (parallel-copy dst<->dst, ARITH_RM early-clobber)
// that one consumer has and the other lacks is a miscompile, caught by
// PHORM_VERIFY's post-coloring interfering-same-color check.
//
// Future interference rules go HERE. Any new rule will be picked up by both
// the graph builder and the dom-walk colorer with no further changes.

#include <inphorm/ir_ops.h>   // isScalarFpMinMax

#include <transphorm/ir_access.h>   // InstrAccess::isMergeMasked
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <cstddef>
#include <vector>

struct CFG;
struct Function;


namespace ifrules {

// The program point at which the def of instrs[i] has its interference
// partners "read off" liveBefore. For ordinary instructions this is i+1
// (immediately after the def -- the values still alive there share its
// program point). For members of a contiguous FLAG_PARALLEL_COPY run,
// SsaLiveness keeps liveBefore[i+1] as the PRE-run set (sources only,
// not-yet-emitted siblings), so we jump to the first non-PC position
// after the run -- that's where ALL dsts are simultaneously live.
// Returns a value in [i+1, instrs.size()] (inclusive of size() for liveOut).
//
// Used by the dom-walk colorer as the single point to read liveBefore for
// def's interference partners. The graph builder iterates ALL program points
// and so naturally captures the post-PC-run point via its all-pairs loop;
// it doesn't need to consult this helper. Documented here for symmetry.
inline size_t defInterferePoint(const InstrVec& instrs,
                                size_t i) {
    const size_t N = instrs.size();
    if (!instrs[i].hasFlag(FLAG_PARALLEL_COPY)) return i + 1;
    size_t j = i;
    while (j < N && instrs[j].hasFlag(FLAG_PARALLEL_COPY)) ++j;
    return j;
}

// No separate rule forces all destinations of a FLAG_PARALLEL_COPY run to
// interfere: `defInterferePoint` plus the all-pairs at the post-run point already
// covers that invariant. Such a rule measures inert (zero edges added, zero colours
// forbidden, across 108 programs), and not because the runs are unreachable --
// CssaIsolate stamps its block-end isolation copies with FLAG_PARALLEL_COPY before
// SpillColor.
//
// ARITH_RM (indexed mem-source ALU op)
// `rd = rs1 OP [rs2 + rs3*scale + disp]`
// lowers, when rd != rs1, to `mov rd, rs1; OP rd, [rs2 + rs3*scale + disp]`.
// The mov would clobber rs2 or rs3 if rd shares their color, even when
// rs2/rs3 die at this very instruction (so liveBefore[i+1] wouldn't include
// them -- normal liveness drops them). Both consumers force rd to interfere
// with rs2 and rs3 so the mov is always safe.
//
// Visits each forced-interfering source vreg by calling cb(VReg). Caller
// filters by register class and "is this colored yet?" as appropriate.
template <class F>
inline void forEachEarlyClobberSource(const Instruction& instr, F&& cb) {
    // A merge-masked op keeps rs1 in the lanes its mask skips: it lowers to `mov rd, rs1 ;
    // op{k} rd, rs2` (emit2AddrConvert), an FMA to its 231 form, whose destination holds the
    // addend rs1. Either way rd on another source would be overwritten before it is read.
    if (InstrAccess::isMergeMasked(instr)) {
        if (instr.rs2 != NO_REG) cb(instr.rs2);
        if (instr.rs3 != NO_REG) cb(instr.rs3);
        return;
    }
    // MEM_COPY (rd = scratch temp ; rs1 = dest addr ; rs2 = src addr) lowers to
    // a run of `mov rd, [rs2+off] ; mov [rs1+off], rd` chunks. The temp rd MUST
    // stay off BOTH address regs: if rd shared rs2(src), the second chunk's
    // `mov rd, [rd+off]` would read a clobbered src address (and likewise for
    // rd==rs1). Force rd to interfere with rs1 and rs2 even though the address
    // operands die at this instruction (same rationale as ARITH_RM below). A
    // runtime op, so it can't be a switch case label.
    if (instr.op == OpRegistry::MEM_COPY) {
        if (instr.rs1 != NO_REG) cb(instr.rs1);
        if (instr.rs2 != NO_REG) cb(instr.rs2);
        return;
    }
    // MEM_ZERO (rd = zeroed scratch ; rs1 = dest addr ; no src) lowers to a
    // run of `mov [rs1+off], rd` stores from the once-zeroed rd. The temp rd
    // MUST stay off the dest addr rs1: if rd shared rs1, zeroing rd would clear
    // the dest pointer and every store would target address 0. Force rd to
    // interfere with rs1 even though rs1 may die at this instruction.
    if (instr.op == OpRegistry::MEM_ZERO) {
        if (instr.rs1 != NO_REG) cb(instr.rs1);
        return;
    }
    // SSE scalar MAX / MIN: `rd = op(rs1, rs2)` lowers to `movapd rd, rs1; op rd, rs2`
    // (normalize_noncomm_sse_rr), which clobbers rs2 when rd shares its colour. Unlike
    // SUB / DIV there is no memory-source form for the emitter's [rsp] spill fallback,
    // and the operands cannot be swapped (the second one wins on NaN and on equal
    // signed zeros), so rd must stay off rs2. Without this, `if (x > m) m = x` in a
    // leaf returning m in xmm0 colours rd == rs2 == xmm0 and emits `maxsd xmm0, xmm1`
    // -- max(m, x) where max(x, m) was asked: x on a NaN or a -0/+0 tie.
    if (isScalarFpMinMax(instr.op)) {
        if (instr.rs2 != NO_REG) cb(instr.rs2);
        return;
    }
    switch (instr.op) {
        case Op::ADD_RM: case Op::SUB_RM: case Op::IMUL_RM:
        case Op::AND_RM: case Op::OR_RM:  case Op::XOR_RM:
            if (instr.rs2 != NO_REG) cb(instr.rs2);
            if (instr.rs3 != NO_REG) cb(instr.rs3);
            break;
        // `rd = rs2 * const + rs1` lowers to `movapd rd, rs1; vfmadd231 rd, rs2, [c]`.
        // With rd on rs2 the move would clobber the multiplicand, and the form that
        // keeps rd as the multiplicand (132) has no constant-operand encoding here.
        case Op::FMA_SD_RCM: case Op::FMA_SS_RCM: case Op::FMA_PD_RCM: case Op::FMA_PS_RCM:
            if (instr.rs2 != NO_REG) cb(instr.rs2);
            break;
        // A two-table permute pseudo lowers to VPERMT2 (rd holding the first table, rs2) or
        // VPERMI2 (rd holding the index, rs1), else `vmovapd rd, rs2 ; vpermt2 rd, rs1, rs3`:
        // with rd on the second table (rs3) every form would overwrite it before reading it.
        case Op::PERMT2_PD_RRR: case Op::PERMT2_PS_RRR:
            if (instr.rs3 != NO_REG) cb(instr.rs3);
            break;
        // A gather faults (#UD) when its destination, mask and VSIB index are not three
        // different registers, even with the mask and index dying here.
        case Op::VGATHERDPS_RM: case Op::VGATHERDPD_RM: case Op::VGATHERQPD_RM: case Op::VPGATHERDD_RM:
        case Op::VGATHERDPS_K: case Op::VGATHERDPD_K: case Op::VGATHERQPD_K: case Op::VPGATHERDD_K:
            if (instr.rs1 != NO_REG) cb(instr.rs1);
            if (instr.rs3 != NO_REG) cb(instr.rs3);
            break;
        default: break;
    }
}

// The COMPANION of forEachEarlyClobberSource, over the same instructions.
//
// That rule names the sources the two-address lowering's `mov rd, rs1` would
// CLOBBER (rs2/rs3, the address). This one names the source it would COPY FROM
// -- rs1 -- because colocating rd with it makes the mov a self-move that the
// RegRewrite sweep then deletes. One is a hard interference, the other a
// preference, but both read the same lowering, so they live together: an op
// added to one list and not the other is a silently missed copy or, worse, a
// missed clobber.
//
// Visits each source whose colour rd would BENEFIT from sharing. Commutative
// ops yield both operands (either may be reused); non-commutative ops and the
// mem-source forms yield rs1 only -- for the latter rs2/rs3 are the ADDRESS,
// and biasing rd onto a base pointer is precisely what the clobber rule above
// forbids.
template <class F>
inline void forEachTwoAddrReuseSource(const Instruction& instr, F&& cb) {
    // Merge-masked: rd on rs1 makes the lowering's `mov rd, rs1` a self-move.
    if (InstrAccess::isMergeMasked(instr)) {
        if (instr.rs1 != NO_REG) cb(instr.rs1);
        return;
    }
    // MAX / MIN: non-commutative (see forEachEarlyClobberSource), so rs1 only.
    if (isScalarFpMinMax(instr.op)) {
        if (instr.rs1 != NO_REG) cb(instr.rs1);
        return;
    }
    switch (instr.op) {
        // Commutative: the lowering may reuse either operand.
        case Op::ADD_RR: case Op::AND_RR: case Op::OR_RR:
        case Op::XOR_RR: case Op::IMUL_RR:
        case Op::ADDSD_RR: case Op::ADDSS_RR:
        case Op::MULSD_RR: case Op::MULSS_RR:
        // A two-table permute pseudo: rd on the first table (VPERMT2) or the index (VPERMI2).
        case Op::PERMT2_PD_RRR: case Op::PERMT2_PS_RRR:
            if (instr.rs1 != NO_REG) cb(instr.rs1);
            if (instr.rs2 != NO_REG) cb(instr.rs2);
            break;
        // The fused multiply-add pseudos lower to the 231 form when rd holds the
        // addend (rs1) and to the 213 form when it holds either multiplicand. A load
        // folded into one (FmaLoadOperand, before colouring) leaves fewer: its register
        // becomes the memory operand. ADDEND folded -> 213, rd on a multiplicand only;
        // MULTIPLICAND folded (into rs2) -> 231, rd on the addend only (rd on rs3 is 132,
        // which has no memory form here). Biased onto the folded load's register, which
        // dies at the FMA and so is free, rd would take exactly the colour that forces the
        // lowering's `vmovapd rd, ...`: two copies per element in sgemv T's row loop.
        case Op::FMA_SD_RRR: case Op::FMA_SS_RRR:
        case Op::FMS_SD_RRR: case Op::FMS_SS_RRR:
        case Op::FMA_PD_RRR: case Op::FMA_PS_RRR:
        case Op::FMS_PD_RRR: case Op::FMS_PS_RRR:
        case Op::FNMA_SD_RRR: case Op::FNMA_SS_RRR: case Op::FNMA_PD_RRR: case Op::FNMA_PS_RRR:
            if (instr.rs1 != NO_REG && !instr.hasFlag(FLAG_FMA_LOAD_ADDEND)) cb(instr.rs1);
            if (instr.rs2 != NO_REG && !instr.hasFlag(FLAG_FMA_LOAD_MUL)) cb(instr.rs2);
            if (instr.rs3 != NO_REG && !instr.hasFlag(FLAG_FMA_LOAD_MUL)) cb(instr.rs3);
            break;
        // Constant addend: 213 with rd on either multiplicand. Constant multiplicand:
        // 231 with rd on the addend (rs2 is early-clobbered above).
        case Op::FMA_SD_RCA: case Op::FMA_SS_RCA: case Op::FMA_PD_RCA: case Op::FMA_PS_RCA:
            if (instr.rs2 != NO_REG) cb(instr.rs2);
            if (instr.rs3 != NO_REG) cb(instr.rs3);
            break;
        case Op::FMA_SD_RCM: case Op::FMA_SS_RCM: case Op::FMA_PD_RCM: case Op::FMA_PS_RCM:
            if (instr.rs1 != NO_REG) cb(instr.rs1);
            break;
        // Non-commutative: the lowering reuses rs1. For the shifts rs2 is the
        // COUNT (CL-constrained), never a value rd could stand in for.
        case Op::SUB_RR:
        case Op::SHL_RR: case Op::SHR_RR: case Op::SAR_RR:
        case Op::SUBSD_RR: case Op::SUBSS_RR:
        case Op::DIVSD_RR: case Op::DIVSS_RR:
            if (instr.rs1 != NO_REG) cb(instr.rs1);
            break;
        // Indexed mem-source ALU (`rd = rs1 OP [rs2 + rs3*scale + disp]`).
        // Same six opcodes forEachEarlyClobberSource covers.
        case Op::ADD_RM: case Op::SUB_RM: case Op::IMUL_RM:
        case Op::AND_RM: case Op::OR_RM:  case Op::XOR_RM:
            if (instr.rs1 != NO_REG) cb(instr.rs1);
            break;
        default: break;
    }
}

// Does this instruction's def participate in the explicit "dead-def edges
// to liveBefore[i+1]" rule (used by the graph builder)? Skipped for
// parallel-copy members -- their interference comes naturally from the
// all-pairs at the end of the run (which the graph build's per-pp loop
// captures, and which the dom-walk reads via defInterferePoint).
//
// The dom-walk doesn't have a separate "dead-def edges" step -- its single
// liveBefore[defInterferePoint] check covers both live and dead defs in
// the same code path.
inline bool participatesInDeadDefEdges(const Instruction& instr) {
    return !instr.hasFlag(FLAG_PARALLEL_COPY);
}

// VALUE-BASED interference (Boissinot et al., CGO 2009, the value refinement; LLVM's
// RegisterCoalescer reaches the same through live-interval value numbers). Two vregs whose
// ranges overlap may still share a register when they hold the SAME value: `b = a` with `a`
// live past the copy. Overlap alone counts them as interfering, so the copy survives as a
// `mov` -- clamp_loop's `mov r13, r12 ; cmp r13d, eax` before each compare.
//
// A value is named by its copy root: the chain of VALUE copies (InstrAccess::valueCopySource:
// full width, same class, virtual on both ends) back to the first def. An edge counts only
// when BOTH ends have exactly one def (a parameter's entry value counts as one), which holds
// for strict SSA and keeps the relation true on IR it no longer is: a reload or a phi copy
// that redefines a name gives it a second def, and the pair falls back to overlap. A
// FLAG_PARALLEL_COPY member is no edge: an isolation copy is there to part the phi from
// its source.
//
// The graph and InterferenceQuery stay OVERLAP relations (chordal; CssaIsolate and Belady
// read them as such). This is consulted only where a colour is chosen or audited.
struct CopyValues {
    const Function* fn = nullptr;   // the function the relation was built over
    // root[number] = the vreg naming that register's value when it is another register's;
    // NO_REG when the register names its own value, or the number is no register at all.
    std::vector<VReg> root;

    VReg rootOf(VReg v) const {
        const size_t i = v.num();
        return (i < root.size() && root[i] != NO_REG) ? root[i] : v;
    }
    bool sameValue(VReg a, VReg b) const { return rootOf(a) == rootOf(b); }
};

CopyValues buildCopyValues(const CFG& cfg);

}  // namespace ifrules

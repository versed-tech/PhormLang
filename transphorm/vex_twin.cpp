#include <transphorm/vex_twin.h>

#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>   // requireXmmRdRs1: the merge twin's operand classes

#include <stdexcept>
#include <string>

// A legacy op that writes lane 0 and keeps the destination's other lanes, as its
// 3-operand VEX twin, which takes those lanes from VEX.vvvv (rs1) and its source in rs2. The
// legacy form merges from the destination IMPLICITLY; the twin's rs1 is a real read, so it must
// name a register that holds a value. Phorm's scalar model leaves the upper lanes don't-care:
//  - an XMM-sourced op (sqrt, round, sd<->ss) merges from its own source, `vsqrtsd x1, x2, x2`:
//    defined, and no dependency on the destination's previous value;
//  - an int->fp convert's source is a GPR, so it merges from the destination, which
//    zeroMergeDestinations then defines with the zero idiom just before it (also the dependency
//    break). Left reading the destination, the twin read a register nothing had written
//    (PHORM_VERIFY: invalid-reg-use in fmt_min.to_string_d at O0, where BreakConvertDeps, which
//    used to supply the zero, does not run).
static bool vexMerge(Instruction& in, Op twin) {
    in.rs2 = in.rs1;
    if (!isIntToFpConvert(twin)) in.rs1 = in.rs2;
    else in.rs1 = in.rd;
    opshape::requireXmmRdRs1(twin, "vexMerge");
    in.op = twin;
    return true;
}

uint8_t scalarMoveWidth(Op op) {
    switch (op) {
        case Op::MOVQ_XR: case Op::MOVQ_RX: case Op::MOVSD_RM: case Op::MOVSD_MR: return 8;
        case Op::MOVD_XR: case Op::MOVD_RX: case Op::MOVSS_RM: case Op::MOVSS_MR: return 4;
        default: return 0;
    }
}

bool toVexTwin(Instruction& in) {
    const Op twin = vexTwinOf(in.op);
    if (twin == in.op) return false;
    if (const uint8_t w = scalarMoveWidth(in.op)) {
        in.op = twin;
        in.size = w;
        return true;
    }
    switch (in.op) {
        case Op::XORPS_RR:   // the zero idiom, xorps xd, xd
            in.op = twin;
            in.rs1 = in.rs2 = in.rd;
            in.size = 16;
            return true;
        case Op::CVTSI2SD_RR: case Op::CVTSI2SS_RR: case Op::CVTSI2SD_R32_RR: case Op::CVTSI2SS_R32_RR:
        case Op::CVTSD2SS_RR: case Op::CVTSS2SD_RR: case Op::SQRTSD_RR: case Op::SQRTSS_RR:
        case Op::ROUNDSD_RRI: case Op::ROUNDSS_RRI:   // the imm8 stays
            return vexMerge(in, twin);
        // The sign-mask ops (negation, fabs, copysign) as their packed VEX twins at VEX.128:
        // 3-address already, the scalar in the low lane whatever the rest holds.
        case Op::ANDPD_RR: case Op::ORPD_RR: case Op::XORPD_RR:
        case Op::ANDPS_RR: case Op::ORPS_RR:
            in.op = twin;
            if (in.rs2 == NO_REG) in.rs2 = in.rs1;   // no rs2 reads rs1 twice (the interpreter's rule)
            in.size = 16;
            return true;
        // Scalar arithmetic and its pool-constant and memory forms are still 3-address here
        // (emit_prepare ties rd to rs1 later), which is the VEX form's own shape: the upper lanes
        // come from rs1 either way. Max / min are not commutative (rs2 wins a NaN or a tie), and
        // the VEX form keeps the operand order: vmaxsd xd, xs1, xs2 is max(xs1, xs2) with xs2 the
        // tie-winner. The converts to an integer and the compares change only their encoding.
        case Op::ADDSD_RR: case Op::SUBSD_RR: case Op::MULSD_RR: case Op::DIVSD_RR:
        case Op::ADDSS_RR: case Op::SUBSS_RR: case Op::MULSS_RR: case Op::DIVSS_RR:
        case Op::MAXSD_RR: case Op::MINSD_RR: case Op::MAXSS_RR: case Op::MINSS_RR:
        case Op::ADDSD_RM: case Op::SUBSD_RM: case Op::MULSD_RM: case Op::DIVSD_RM:
        case Op::ADDSS_RM: case Op::SUBSS_RM: case Op::MULSS_RM: case Op::DIVSS_RM:
        case Op::ADDSD_RM_MEM: case Op::SUBSD_RM_MEM: case Op::MULSD_RM_MEM: case Op::DIVSD_RM_MEM:
        case Op::ADDSS_RM_MEM: case Op::SUBSS_RM_MEM: case Op::MULSS_RM_MEM: case Op::DIVSS_RM_MEM:
        case Op::CVTTSD2SI_RR: case Op::CVTSD2SI_RR: case Op::CVTTSS2SI_RR: case Op::CVTSS2SI_RR:
        case Op::CVTTSD2SI_R32_RR: case Op::CVTSD2SI_R32_RR:
        case Op::CVTTSS2SI_R32_RR: case Op::CVTSS2SI_R32_RR:
        case Op::UCOMISD_RR: case Op::UCOMISS_RR:
            in.op = twin;
            return true;
        default:
            throw std::logic_error(std::string("toVexTwin: no operand shape for ") + opToString(in.op));
    }
}

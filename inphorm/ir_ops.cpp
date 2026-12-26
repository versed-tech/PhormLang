#include <inphorm/ir_ops.h>

#include <inphorm/instr_table.h>

// ============================================================================
// Op to String Conversion
// ============================================================================
//
// One-line lookup into the instruction table: `kInstrTable[op].mnemonic`
// is the single source of truth.

const char* opToString(Op op) {
    return desc(op).mnemonic;
}

bool isScalarFpMinMax(Op op) {
    return op == Op::MAXSD_RR || op == Op::MINSD_RR || op == Op::MAXSS_RR || op == Op::MINSS_RR;
}

bool isCmovccRR(Op op) {
    switch (op) {
        PHORM_CASES_CMOVCC_RR:
            return true;
        default:
            return false;
    }
}

bool isGprIntAluOp(Op op) {
    switch (op) {
        PHORM_CASES_ADD_SUB_LOGIC:
        case Op::IMUL_RR: case Op::IMUL_RI:
        case Op::SHL_RR: case Op::SHL_RI:
        case Op::SHR_RR: case Op::SHR_RI:
        case Op::SAR_RR: case Op::SAR_RI:
        case Op::ROL_RR: case Op::ROL_RI:
        case Op::ROR_RR: case Op::ROR_RI:
        case Op::NEG_R:  case Op::NOT_R:
        case Op::INC_R:  case Op::DEC_R:
            return true;
        default: return false;
    }
}

bool isRaxRdxPairOp(Op op) {
    switch (op) {
        case Op::IDIV_RR: case Op::IMOD_RR:
        case Op::UDIV_RR: case Op::UMOD_RR:
        case Op::SMULH_RR: case Op::UMULH_RR:
            return true;
        default: return false;
    }
}

bool isReadModifyWrite(Op op) {
    if (isGprIntAluOp(op)) return true;
    switch (op) {
        case Op::ADC_RI:  // same RMW contract as ADD (rd is read + written)
        case Op::IDIV_RR: case Op::IMOD_RR:
        case Op::UDIV_RR: case Op::UMOD_RR:
        case Op::ADD_RM: case Op::SUB_RM: case Op::IMUL_RM:
        case Op::AND_RM: case Op::OR_RM:  case Op::XOR_RM:
        // SSE scalar read-modify-write
        case Op::ADDSD_RR: case Op::SUBSD_RR: case Op::MULSD_RR: case Op::DIVSD_RR:
        case Op::ADDSS_RR: case Op::SUBSS_RR: case Op::MULSS_RR: case Op::DIVSS_RR:
        // SSE packed read-modify-write
        case Op::ADDPD_RR: case Op::SUBPD_RR: case Op::MULPD_RR: case Op::DIVPD_RR:
        case Op::ADDPS_RR: case Op::SUBPS_RR: case Op::MULPS_RR: case Op::DIVPS_RR:
        // SSE scalar + packed min/max and bitwise ops (FP and integer), all RMW
        // (`xd = xd OP xs1`).
        PHORM_CASES_SSE_MINMAX_BITWISE_RR:
        // BSWAP_R is unary RMW : `bswap rd` (rd is both read and written),
        // matching NEG_R / NOT_R / INC_R / DEC_R.
        case Op::BSWAP_R:
        // CMOVcc family : RMW because the false-condition case keeps rd
        // unchanged (so rd is both read and written).
        PHORM_CASES_CMOVCC_RR:
        // SSE2 packed integer compare : RMW (rd = (rd OP rs1) ? -1 : 0
        // per lane). PMOVMSKB_RR is NOT here -- it's pure-write GPR.
        case Op::PCMPEQB_RR: case Op::PCMPEQW_RR:
        case Op::PCMPEQD_RR: case Op::PCMPEQQ_RR:
        case Op::PCMPGTB_RR: case Op::PCMPGTW_RR:
        case Op::PCMPGTD_RR: case Op::PCMPGTQ_RR:
        case Op::PSHUFB_RR:
        // PALIGNR : RMW (rd = high half of the concatenation, rs2 = low
        // half, result rotated by imm8 bytes and written to rd).
        case Op::PALIGNR_RI:
        // SSE2 imm8 shift family : RMW with imm8 shift count, no rs2.
        // All 10 share the SSE_SHIFT_IMM_RI FasmKind.
        case Op::PSLLDQ_RI: case Op::PSRLDQ_RI:
        case Op::PSLLW_RI:  case Op::PSRLW_RI:  case Op::PSRAW_RI:
        case Op::PSLLD_RI:  case Op::PSRLD_RI:  case Op::PSRAD_RI:
        case Op::PSLLQ_RI:  case Op::PSRLQ_RI:
        // FMA3 : rd is BOTH the multiplicand-or-addend
        // (depending on which digit permutation) AND the destination.
        // Regalloc must treat rd as a use, not just a def.
        case Op::VFMADD213PS_RR: case Op::VFMADD213PD_RR:
        case Op::VFMADD231PS_RR: case Op::VFMADD231PD_RR:
        // The two-table permutes: rd is the first table (T2) or the index (I2), and the result.
        case Op::VPERMT2PD_RR: case Op::VPERMT2PS_RR:
        case Op::VPERMI2PD_RR: case Op::VPERMI2PS_RR:
        // The byte dot product: rd is the accumulator.
        case Op::VPDPBUSD_RR: case Op::VPDPBUSD_RM_MEM:
        // Scalar FMA + scalar FMSUB :
        // same RMW contract as the packed FMA -- rd is the destination
        // AND one of the FMA/FMSUB sources depending on the digit
        // permutation.
        case Op::VFMADD213SS_RR: case Op::VFMADD213SD_RR:
        case Op::VFMADD231SS_RR: case Op::VFMADD231SD_RR:
        case Op::VFMSUB213SS_RR: case Op::VFMSUB213SD_RR:
        case Op::VFMSUB231SS_RR: case Op::VFMSUB231SD_RR:
        // Memory-operand scalar FMA. Same RMW
        // contract as the _RR forms above -- rd is dst AND one of the
        // FMA sources ; only src2 changed from XMM to memory.
        case Op::VFMADD213SS_RM_MEM: case Op::VFMADD213SD_RM_MEM:
        case Op::VFMADD231SS_RM_MEM: case Op::VFMADD231SD_RM_MEM:
        case Op::VFMADD132SD_RM_MEM:
        case Op::VFMSUB213SS_RM_MEM: case Op::VFMSUB213SD_RM_MEM:
        case Op::VFMSUB231SS_RM_MEM: case Op::VFMSUB231SD_RM_MEM:
        case Op::VFMSUB213PS_RR: case Op::VFMSUB213PD_RR:
        case Op::VFMSUB231PS_RR: case Op::VFMSUB231PD_RR:
        case Op::VFNMADD231PS_RR: case Op::VFNMADD231PD_RR:
        case Op::FMA_PD_RRR: case Op::FMA_PS_RRR:
        case Op::FMS_PD_RRR: case Op::FMS_PS_RRR:
        case Op::VFMADD213PD_RM_MEM: case Op::VFMADD213PS_RM_MEM:
        case Op::VFMADD231PD_RM_MEM: case Op::VFMADD231PS_RM_MEM:
        case Op::VFMADD132PD_RM_MEM:
        case Op::VFMSUB213PD_RM_MEM: case Op::VFMSUB213PS_RM_MEM:
        case Op::VFMSUB231PD_RM_MEM: case Op::VFMSUB231PS_RM_MEM:
        case Op::VFNMADD231PD_RM_MEM: case Op::VFNMADD231PS_RM_MEM:
        case Op::VFNMADD213SS_RR: case Op::VFNMADD213SD_RR:
        case Op::VFNMADD231SS_RR: case Op::VFNMADD231SD_RR:
        case Op::VFNMADD213PS_RR: case Op::VFNMADD213PD_RR:
        case Op::VFNMADD213SS_RM_MEM: case Op::VFNMADD213SD_RM_MEM:
        case Op::VFNMADD231SS_RM_MEM: case Op::VFNMADD231SD_RM_MEM:
        case Op::VFNMADD213PD_RM_MEM: case Op::VFNMADD213PS_RM_MEM:
        case Op::FNMA_PD_RRR: case Op::FNMA_PS_RRR:
        // The fused multiply-add pseudos: three-address in SSA with the addend in
        // rs1, tied to rd as ADDSD_RR's rs1 is.
        case Op::FMA_SD_RRR: case Op::FMA_SS_RRR:
        case Op::FMS_SD_RRR: case Op::FMS_SS_RRR:
        case Op::FNMA_SD_RRR: case Op::FNMA_SS_RRR:
        // ... and the constant-multiplicand pseudo, whose addend is still rs1.
        // (FMA_*_RCA has no register addend, so no tied source: not RMW.)
        case Op::FMA_SD_RCM: case Op::FMA_SS_RCM: case Op::FMA_PD_RCM: case Op::FMA_PS_RCM:
        // The constant-operand VFMADD forms read rd like their _RR siblings.
        case Op::VFMADD213SD_RC: case Op::VFMADD213SS_RC:
        case Op::VFMADD231SD_RC: case Op::VFMADD231SS_RC:
        case Op::VFMADD213PD_RC: case Op::VFMADD231PD_RC:
        case Op::VFMADD213PS_RC: case Op::VFMADD231PS_RC:
            // POPCNT_RR / LZCNT_RR are NOT RMW : `rd = popcnt/lzcnt(rs1)`
            // (rd is pure-write, like TZCNT_RR -- which isn't in
            // isReadModifyWrite either).
            return true;
        default:
            return false;
    }
}

bool hasUndefUpperMerge(Op op) {
    switch (op) {
        // int -> fp converts (GPR source, fresh XMM dest)
        case Op::CVTSI2SD_RR: case Op::CVTSI2SD_R32_RR:
        case Op::CVTSI2SS_RR: case Op::CVTSI2SS_R32_RR:
        // fp -> fp converts, scalar sqrt, scalar round (XMM source)
        case Op::CVTSD2SS_RR: case Op::CVTSS2SD_RR:
        case Op::SQRTSD_RR: case Op::SQRTSS_RR:
        case Op::ROUNDSD_RRI: case Op::ROUNDSS_RRI:
            return true;
        default:
            return isVexUpperMerge(op);
    }
}

bool isIntToFpConvert(Op op) {
    switch (op) {
        case Op::CVTSI2SD_RR: case Op::CVTSI2SD_R32_RR:
        case Op::CVTSI2SS_RR: case Op::CVTSI2SS_R32_RR:
        case Op::VCVTSI2SD_RR: case Op::VCVTSI2SD_R32_RR:
        case Op::VCVTSI2SS_RR: case Op::VCVTSI2SS_R32_RR:
            return true;
        default:
            return false;
    }
}

bool isVexUpperMerge(Op op) {
    switch (op) {
        case Op::VCVTSI2SD_RR: case Op::VCVTSI2SD_R32_RR:
        case Op::VCVTSI2SS_RR: case Op::VCVTSI2SS_R32_RR:
        case Op::VCVTSD2SS_RR: case Op::VCVTSS2SD_RR:
        case Op::VSQRTSD_RR:   case Op::VSQRTSS_RR:
        case Op::VROUNDSD_RRRI: case Op::VROUNDSS_RRRI:
            return true;
        default:
            return false;
    }
}

bool isFpRegMove(Op op) {
    switch (op) {
        // 128-bit scalar/packed SSE reg-reg copies
        case Op::MOVSS_RR:  case Op::MOVSD_RR:
        case Op::MOVAPS_RR: case Op::MOVAPD_RR:
        // 256-bit VEX reg-reg copies
        case Op::VMOVAPS_RR: case Op::VMOVAPD_RR:
        case Op::VMOVUPS_RR: case Op::VMOVUPD_RR:
            return true;
        default:
            return false;
    }
}

bool isVexFpRegMove(Op op) {
    switch (op) {
        case Op::VMOVAPS_RR: case Op::VMOVAPD_RR:
        case Op::VMOVUPS_RR: case Op::VMOVUPD_RR:
            return true;
        default:
            return false;
    }
}

uint8_t gprToXmmLiftBytes(Op op) {
    switch (op) {
        case Op::MOVQ_XR: case Op::VMOVQ_XR: return 8;
        case Op::MOVD_XR: case Op::VMOVD_XR: return 4;
        default: return 0;
    }
}

bool isRegisterBroadcast(Op op) {
    switch (op) {
        case Op::VBROADCASTSS_RR: case Op::VBROADCASTSD_RR:
        case Op::VPBROADCASTB_RR: case Op::VPBROADCASTW_RR: case Op::VPBROADCASTD_RR:
            return true;
        default:
            return false;
    }
}

bool readsVectorPoolConst(Op op) {
    switch (op) {
        PHORM_CASES_VECTOR_POOL_CONST:
            return true;
        default:
            return false;
    }
}

bool fmaLoadForms(Op fma, FmaLoadForms& out) {
    switch (fma) {
        case Op::FMA_SD_RRR:  out = {Op::MOVSD_RM,   Op::VFMADD213SD_RM_MEM,  Op::VFMADD231SD_RM_MEM,  false}; return true;
        case Op::FMA_SS_RRR:  out = {Op::MOVSS_RM,   Op::VFMADD213SS_RM_MEM,  Op::VFMADD231SS_RM_MEM,  false}; return true;
        case Op::FMS_SD_RRR:  out = {Op::MOVSD_RM,   Op::VFMSUB213SD_RM_MEM,  Op::VFMSUB231SD_RM_MEM,  false}; return true;
        case Op::FMS_SS_RRR:  out = {Op::MOVSS_RM,   Op::VFMSUB213SS_RM_MEM,  Op::VFMSUB231SS_RM_MEM,  false}; return true;
        case Op::FMA_PD_RRR:  out = {Op::VMOVUPD_RM, Op::VFMADD213PD_RM_MEM,  Op::VFMADD231PD_RM_MEM,  true};  return true;
        case Op::FMA_PS_RRR:  out = {Op::VMOVUPS_RM, Op::VFMADD213PS_RM_MEM,  Op::VFMADD231PS_RM_MEM,  true};  return true;
        case Op::FMS_PD_RRR:  out = {Op::VMOVUPD_RM, Op::VFMSUB213PD_RM_MEM,  Op::VFMSUB231PD_RM_MEM,  true};  return true;
        case Op::FMS_PS_RRR:  out = {Op::VMOVUPS_RM, Op::VFMSUB213PS_RM_MEM,  Op::VFMSUB231PS_RM_MEM,  true};  return true;
        case Op::FNMA_SD_RRR: out = {Op::MOVSD_RM,   Op::VFNMADD213SD_RM_MEM, Op::VFNMADD231SD_RM_MEM, false}; return true;
        case Op::FNMA_SS_RRR: out = {Op::MOVSS_RM,   Op::VFNMADD213SS_RM_MEM, Op::VFNMADD231SS_RM_MEM, false}; return true;
        case Op::FNMA_PD_RRR: out = {Op::VMOVUPD_RM, Op::VFNMADD213PD_RM_MEM, Op::VFNMADD231PD_RM_MEM, true};  return true;
        case Op::FNMA_PS_RRR: out = {Op::VMOVUPS_RM, Op::VFNMADD213PS_RM_MEM, Op::VFNMADD231PS_RM_MEM, true};  return true;
        default: return false;
    }
}

bool pseudoLowersToVexOnly(Op op) {
    switch (op) {
        case Op::VPMULQ_RR:
            return true;
        default:
            return false;
    }
}

Op vexTwinOf(Op op) {
    switch (op) {
        case Op::XORPS_RR:         return Op::VXORPS_ZERO_RR;
        case Op::CVTSI2SD_RR:      return Op::VCVTSI2SD_RR;
        case Op::CVTSI2SS_RR:      return Op::VCVTSI2SS_RR;
        case Op::CVTSI2SD_R32_RR:  return Op::VCVTSI2SD_R32_RR;
        case Op::CVTSI2SS_R32_RR:  return Op::VCVTSI2SS_R32_RR;
        case Op::CVTSD2SS_RR:      return Op::VCVTSD2SS_RR;
        case Op::CVTSS2SD_RR:      return Op::VCVTSS2SD_RR;
        case Op::SQRTSD_RR:        return Op::VSQRTSD_RR;
        case Op::SQRTSS_RR:        return Op::VSQRTSS_RR;
        case Op::ROUNDSD_RRI:      return Op::VROUNDSD_RRRI;
        case Op::ROUNDSS_RRI:      return Op::VROUNDSS_RRRI;
        case Op::ANDPD_RR:         return Op::VANDPD_RR;
        case Op::ORPD_RR:          return Op::VORPD_RR;
        case Op::XORPD_RR:         return Op::VXORPD_RR;
        case Op::ANDPS_RR:         return Op::VANDPS_RR;
        case Op::ORPS_RR:          return Op::VORPS_RR;
        case Op::ADDSD_RR:         return Op::VADDSD_RRR;
        case Op::SUBSD_RR:         return Op::VSUBSD_RRR;
        case Op::MULSD_RR:         return Op::VMULSD_RRR;
        case Op::DIVSD_RR:         return Op::VDIVSD_RRR;
        case Op::ADDSS_RR:         return Op::VADDSS_RRR;
        case Op::SUBSS_RR:         return Op::VSUBSS_RRR;
        case Op::MULSS_RR:         return Op::VMULSS_RRR;
        case Op::DIVSS_RR:         return Op::VDIVSS_RRR;
        case Op::MAXSD_RR:         return Op::VMAXSD_RRR;
        case Op::MINSD_RR:         return Op::VMINSD_RRR;
        case Op::MAXSS_RR:         return Op::VMAXSS_RRR;
        case Op::MINSS_RR:         return Op::VMINSS_RRR;
        case Op::ADDSD_RM_MEM:     return Op::VADDSD_RM_MEM;
        case Op::SUBSD_RM_MEM:     return Op::VSUBSD_RM_MEM;
        case Op::MULSD_RM_MEM:     return Op::VMULSD_RM_MEM;
        case Op::DIVSD_RM_MEM:     return Op::VDIVSD_RM_MEM;
        case Op::ADDSS_RM_MEM:     return Op::VADDSS_RM_MEM;
        case Op::SUBSS_RM_MEM:     return Op::VSUBSS_RM_MEM;
        case Op::MULSS_RM_MEM:     return Op::VMULSS_RM_MEM;
        case Op::DIVSS_RM_MEM:     return Op::VDIVSS_RM_MEM;
        case Op::ADDSD_RM:         return Op::VADDSD_RC;
        case Op::SUBSD_RM:         return Op::VSUBSD_RC;
        case Op::MULSD_RM:         return Op::VMULSD_RC;
        case Op::DIVSD_RM:         return Op::VDIVSD_RC;
        case Op::ADDSS_RM:         return Op::VADDSS_RC;
        case Op::SUBSS_RM:         return Op::VSUBSS_RC;
        case Op::MULSS_RM:         return Op::VMULSS_RC;
        case Op::DIVSS_RM:         return Op::VDIVSS_RC;
        case Op::CVTTSD2SI_RR:     return Op::VCVTTSD2SI_RR;
        case Op::CVTSD2SI_RR:      return Op::VCVTSD2SI_RR;
        case Op::CVTTSS2SI_RR:     return Op::VCVTTSS2SI_RR;
        case Op::CVTSS2SI_RR:      return Op::VCVTSS2SI_RR;
        case Op::CVTTSD2SI_R32_RR: return Op::VCVTTSD2SI_R32_RR;
        case Op::CVTSD2SI_R32_RR:  return Op::VCVTSD2SI_R32_RR;
        case Op::CVTTSS2SI_R32_RR: return Op::VCVTTSS2SI_R32_RR;
        case Op::CVTSS2SI_R32_RR:  return Op::VCVTSS2SI_R32_RR;
        case Op::UCOMISD_RR:       return Op::VUCOMISD_RR;
        case Op::UCOMISS_RR:       return Op::VUCOMISS_RR;
        case Op::MOVQ_XR:          return Op::VMOVQ_XR;
        case Op::MOVD_XR:          return Op::VMOVD_XR;
        case Op::MOVQ_RX:          return Op::VMOVQ_RX;
        case Op::MOVD_RX:          return Op::VMOVD_RX;
        case Op::MOVSD_RM:         return Op::VMOVSD_RM;
        case Op::MOVSD_MR:         return Op::VMOVSD_MR;
        case Op::MOVSS_RM:         return Op::VMOVSS_RM;
        case Op::MOVSS_MR:         return Op::VMOVSS_MR;
        default:                   return op;
    }
}



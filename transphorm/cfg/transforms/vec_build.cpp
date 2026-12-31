#include <transphorm/cfg/transforms/vec_build.h>

#include <inphorm/encode_dispatch.h> // evexEncodable: hasZmmForm
#include <inphorm/ir_ops.h>          // opToString
#include <inphorm/vreg.h>            // kXmmBytes, kYmmBytes, kZmmBytes, vecWidth

#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>   // requireXmmRdRs1: vop's op fixes its classes
#include <transphorm/op_registry.h>   // OpRegistry::NOP
#include <transphorm/target_isa.h>    // targetIsa().level: packedMinMaxOf's qword forms

#include <transphorm/cfg/vreg_minter.h>

#include <stdexcept>
#include <string>

Instruction vop(Op op, VReg rd, VReg rs1, VReg rs2, uint8_t size) {
    opshape::requireXmmRdRs1(op, "vop");
    Instruction v{op};
    v.rd = rd;
    v.rs1 = rs1;
    v.rs2 = rs2;
    v.size = size;
    return v;
}

Instruction vcmpk(Op op, VReg kd, VReg a, VReg b, uint8_t size, int64_t pred) {
    if (opshape::fixedRdClass(op) != opshape::Cls::Mask || opshape::fixedRs1Class(op) != opshape::Cls::Xmm)
        throw std::logic_error(std::string("vcmpk: ") + opToString(op) + " is no compare of vectors into a mask");
    Instruction v{op};
    v.rd = kd;
    v.rs1 = a;
    v.rs2 = b;
    v.size = size;
    v.imm = pred;
    return v;
}

// `op` of a and b at `size` bytes with an imm8 selector.
static Instruction vopImm(Op op, VReg rd, VReg a, VReg b, uint8_t size, int64_t imm) {
    Instruction v = vop(op, rd, a, b, size);
    v.imm = imm;
    return v;
}

// The lanes of a vector of `width` bytes, the transposes' and the lane helpers' one check of it.
static size_t lanesAt(uint8_t width, bool f64, const char* who) {
    if (width != kYmmBytes && width != kZmmBytes)
        throw std::logic_error(std::string(who) + ": a vector of " + std::to_string(width) + " bytes (32 or 64)");
    return width / (f64 ? 8 : 4);
}

std::vector<VReg> emitTranspose(const std::vector<VReg>& rows, bool f64, uint8_t width, VRegMinter& minter,
                                std::vector<Instruction>& out) {
    const size_t vf = lanesAt(width, f64, "emitTranspose");
    if (rows.size() != vf)
        throw std::logic_error("emitTranspose: " + std::to_string(rows.size()) + " rows for a " +
                               std::to_string(vf) + "-lane block");
    auto push = [&](Instruction v) {
        out.push_back(v);
        return v.rd;
    };
    auto mint = [&] { return minter.mintVector(width); };
    // The pairs: each 128-bit lane of t holds two rows' elements interleaved.
    const Op lo = f64 ? Op::VUNPCKLPD_RR : Op::VUNPCKLPS_RR;
    const Op hi = f64 ? Op::VUNPCKHPD_RR : Op::VUNPCKHPS_RR;
    std::vector<VReg> t;
    for (size_t i = 0; i < vf; i += 2) {
        t.push_back(push(vop(lo, mint(), rows[i], rows[i + 1], width)));
        t.push_back(push(vop(hi, mint(), rows[i], rows[i + 1], width)));
    }
    // The blocks: R rows each (f64 2, f32 4), whose vector c holds, in 128-bit lane k, the
    // block's rows' element R*k + c -- s[b*R + c]. f32: four rows' elements a lane, by vshufps.
    const size_t R = f64 ? 2 : 4;
    std::vector<VReg> s = t;
    if (!f64) {
        s.clear();
        for (size_t g = 0; g < vf / 4; ++g) {
            const VReg* q = &t[g * 4];
            s.push_back(push(vopImm(Op::VSHUFPS_RRRI, mint(), q[0], q[2], width, 0x44)));
            s.push_back(push(vopImm(Op::VSHUFPS_RRRI, mint(), q[0], q[2], width, 0xEE)));
            s.push_back(push(vopImm(Op::VSHUFPS_RRRI, mint(), q[1], q[3], width, 0x44)));
            s.push_back(push(vopImm(Op::VSHUFPS_RRRI, mint(), q[1], q[3], width, 0xEE)));
        }
    }
    // Column R*k + c is lane k of every block's vector c, in block order.
    std::vector<VReg> cols(vf, NO_REG);
    for (size_t c = 0; c < R; ++c) {
        if (width == kYmmBytes) {   // two blocks, two lanes
            const VReg a = s[c], b = s[R + c];
            cols[c] = push(vopImm(Op::VPERM2F128_RRRI, mint(), a, b, width, 0x20));
            cols[R + c] = push(vopImm(Op::VPERM2F128_RRRI, mint(), a, b, width, 0x31));
            continue;
        }
        // Four blocks, four lanes: blocks 0,1 then 2,3 paired by lane halves (P = b0.L0 b0.L1
        // b1.L0 b1.L1, P' the lanes 2 and 3), then each column the even or odd lanes of P and Q.
        const VReg p0 = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), s[c], s[R + c], width, 0x44));
        const VReg p1 = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), s[c], s[R + c], width, 0xEE));
        const VReg q0 = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), s[2 * R + c], s[3 * R + c], width, 0x44));
        const VReg q1 = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), s[2 * R + c], s[3 * R + c], width, 0xEE));
        cols[c] = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), p0, q0, width, 0x88));
        cols[R + c] = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), p0, q0, width, 0xDD));
        cols[2 * R + c] = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), p1, q1, width, 0x88));
        cols[3 * R + c] = push(vopImm(Op::VSHUFF64X2_RRRI, mint(), p1, q1, width, 0xDD));
    }
    return cols;
}

VReg emitAssembleLanes(const std::vector<VReg>& lanes, bool f64, uint8_t width, VRegMinter& minter,
                       std::vector<Instruction>& out) {
    const size_t vf = lanesAt(width, f64, "emitAssembleLanes");
    if (lanes.size() != vf)
        throw std::logic_error("emitAssembleLanes: " + std::to_string(lanes.size()) + " lanes for " +
                               std::to_string(vf));
    auto push = [&](Instruction v) {
        out.push_back(v);
        return v.rd;
    };
    std::vector<VReg> pairs;
    for (size_t i = 0; i < vf; i += 2)
        pairs.push_back(push(vop(f64 ? Op::VUNPCKLPD_RR : Op::VUNPCKLPS_RR, minter.mintVector(kXmmBytes), lanes[i],
                                 lanes[i + 1], kXmmBytes)));
    std::vector<VReg> parts = pairs;   // the 128-bit parts; f64: one pair a part
    if (!f64) {
        parts.clear();
        for (size_t i = 0; i < pairs.size(); i += 2)
            parts.push_back(push(vopImm(Op::VSHUFPS_RRRI, minter.mintVector(kXmmBytes), pairs[i], pairs[i + 1], kXmmBytes, 0x44)));
    }
    if (width == kYmmBytes)
        return push(vopImm(Op::VINSERTF128_RRRI, minter.mintVector(kYmmBytes), parts[0], parts[1], kYmmBytes, 1));
    VReg z = parts[0];   // its upper lanes each replaced below
    for (size_t i = 1; i < parts.size(); ++i)
        z = push(vopImm(Op::VINSERTF32X4_RRRI, minter.mintVector(kZmmBytes), z, parts[i], kZmmBytes,
                        static_cast<int64_t>(i)));
    return z;
}

VReg emitExtractLane(VReg v, int lane, bool f64, uint8_t width, VRegMinter& minter, std::vector<Instruction>& out) {
    const int perHalf = f64 ? 2 : 4;   // a 128-bit part's lanes
    // An xmm too (SRA's 16-byte partitions, SLP's 128-bit trees): its one part needs no extract.
    if (width != kXmmBytes && width != kYmmBytes && width != kZmmBytes)
        throw std::logic_error("emitExtractLane: a vector of " + std::to_string(width) + " bytes (16, 32 or 64)");
    if (lane < 0 || lane >= width / (f64 ? 8 : 4))
        throw std::logic_error("emitExtractLane: lane " + std::to_string(lane));
    VReg half = v;
    if (const int part = lane / perHalf; part > 0) {
        Instruction top = width == kYmmBytes ? vop(Op::VEXTRACTF128_RRI, minter.mintVector(kXmmBytes), v, NO_REG, width)
                                             : vop(Op::VEXTRACTF32X4_RRI, minter.mintVector(kXmmBytes), v, NO_REG, width);
        top.imm = part;
        out.push_back(top);
        half = top.rd;
    }
    const int k = lane % perHalf;
    if (k == 0) return half;
    const Instruction e = f64 ? vop(Op::VUNPCKHPD_RR, minter.mintVector(kXmmBytes), half, half, kXmmBytes)
                              : vopImm(Op::VSHUFPS_RRRI, minter.mintVector(kXmmBytes), half, half, kXmmBytes, k);
    out.push_back(e);
    return e.rd;
}

int extractLaneOps(int lane, bool f64, uint8_t width) {
    const int perHalf = f64 ? 2 : 4;
    if (width != kXmmBytes && width != kYmmBytes && width != kZmmBytes)
        throw std::logic_error("extractLaneOps: a vector of " + std::to_string(width) + " bytes (16, 32 or 64)");
    return (lane / perHalf > 0 ? 1 : 0) + (lane % perHalf != 0 ? 1 : 0);
}

LaneFold emitLaneFold(VReg v, uint8_t width, bool isInt, bool fourByteLanes, VRegMinter& minter,
                      std::vector<Instruction>& out, const std::function<void(VReg, VReg, VReg, uint8_t)>& combine) {
    if (width != kXmmBytes && width != kYmmBytes && width != kZmmBytes)
        throw std::logic_error("emitLaneFold: a vector of " + std::to_string(width) + " bytes (16, 32 or 64)");
    VReg last = v;
    if (width == kZmmBytes) {
        Instruction h4 = vop(isInt ? Op::VEXTRACTI64X4_RRI : Op::VEXTRACTF64X4_RRI, minter.mintVector(kYmmBytes), v,
                             NO_REG, kZmmBytes);
        h4.imm = 1;
        out.push_back(h4);
        last = minter.mintVector(kYmmBytes);
        combine(last, v, h4.rd, kYmmBytes);
    }
    if (width != kXmmBytes) {
        Instruction hi = vop(Op::VEXTRACTF128_RRI, minter.mintVector(kXmmBytes), last, NO_REG, kYmmBytes);
        hi.imm = 1;
        out.push_back(hi);
        const VReg s = minter.mintVector(kXmmBytes);
        combine(s, last, hi.rd, kXmmBytes);
        last = s;
    }
    const VReg t1 = minter.mintVector(kXmmBytes);
    out.push_back(vop(Op::VUNPCKHPD_RR, t1, last, last, kXmmBytes));   // the high 64 bits down
    if (!fourByteLanes) return {last, t1};
    const VReg s2 = minter.mintVector(kXmmBytes), t2 = minter.mintVector(kXmmBytes);
    combine(s2, last, t1, kXmmBytes);                                    // 4 -> 2 lanes
    out.push_back(vopImm(Op::VSHUFPS_RRRI, t2, s2, s2, kXmmBytes, 1));   // lane 1 to lane 0
    return {s2, t2};
}

bool hasZmmForm(Op packed) {
    Instruction z{packed};
    z.size = kZmmBytes;
    return evexEncodable(z.core());
}

Instruction broadcastInto(VReg rd, VReg scalar, bool f64) {
    Instruction b{f64 ? Op::VBROADCASTSD_RR : Op::VBROADCASTSS_RR};
    b.rd = rd;
    b.rs1 = scalar;
    b.size = static_cast<uint8_t>(vecWidth(rd.bytes()));
    return b;
}

// Lanes of 1, 2, 4 or 8 bytes as 0 .. 3, the row of the tables below.
int laneRow(int laneBytes) {
    switch (laneBytes) {
        case 1: return 0;
        case 2: return 1;
        case 4: return 2;
        case 8: return 3;
        default: throw std::logic_error("vec_build: an integer lane of " + std::to_string(laneBytes) + " bytes");
    }
}

Op packedIntOf(Op rr, int laneBytes) {
    static const Op add[4] = {Op::VPADDB_RR, Op::VPADDW_RR, Op::VPADDD_RR, Op::VPADDQ_RR};
    static const Op sub[4] = {Op::VPSUBB_RR, Op::VPSUBW_RR, Op::VPSUBD_RR, Op::VPSUBQ_RR};
    static const Op mul[4] = {OpRegistry::NOP, Op::VPMULLW_RR, Op::VPMULLD_RR, OpRegistry::NOP};
    const int row = laneRow(laneBytes);
    switch (rr) {
        case Op::ADD_RR: return add[row];
        case Op::SUB_RR: return sub[row];
        case Op::AND_RR: return Op::VPAND_RR;
        case Op::OR_RR:  return Op::VPOR_RR;
        case Op::XOR_RR: return Op::VPXOR_RR;
        case Op::IMUL_RR: return mul[row];
        default: return OpRegistry::NOP;
    }
}

Op packedCmpEqOf(int laneBytes) {
    static const Op eq[4] = {Op::VPCMPEQB_RR, Op::VPCMPEQW_RR, Op::VPCMPEQD_RR, Op::VPCMPEQQ_RR};
    return eq[laneRow(laneBytes)];
}

Op packedCmpGtOf(int laneBytes) {
    static const Op gt[4] = {Op::VPCMPGTB_RR, Op::VPCMPGTW_RR, Op::VPCMPGTD_RR, Op::VPCMPGTQ_RR};
    return gt[laneRow(laneBytes)];
}

Op packedShiftImmOf(Op scalarShift, int laneBytes) {
    const int lane = laneBytes == 2 ? 0 : laneBytes == 4 ? 1 : laneBytes == 8 ? 2 : -1;
    if (lane < 0) return OpRegistry::NOP;
    static const Op sll[3] = {Op::VPSLLW_RRI, Op::VPSLLD_RRI, Op::VPSLLQ_RRI};
    static const Op srl[3] = {Op::VPSRLW_RRI, Op::VPSRLD_RRI, Op::VPSRLQ_RRI};
    static const Op sra[3] = {Op::VPSRAW_RRI, Op::VPSRAD_RRI, OpRegistry::NOP};
    switch (scalarShift) {
        case Op::SHL_RI: return sll[lane];
        case Op::SHR_RI: return srl[lane];
        case Op::SAR_RI: return sra[lane];
        default: return OpRegistry::NOP;
    }
}

bool isPackedShiftImm(Op op) {
    switch (op) {
        case Op::VPSLLW_RRI: case Op::VPSLLD_RRI: case Op::VPSLLQ_RRI:
        case Op::VPSRLW_RRI: case Op::VPSRLD_RRI: case Op::VPSRLQ_RRI:
        case Op::VPSRAW_RRI: case Op::VPSRAD_RRI: case Op::VPSRAQ_RRI:
            return true;
        default:
            return false;
    }
}

Op packedMinMaxOf(int laneBytes, bool max, bool isUnsigned) {
    if (laneBytes == 4)
        return max ? (isUnsigned ? Op::VPMAXUD_RR : Op::VPMAXSD_RR) : (isUnsigned ? Op::VPMINUD_RR : Op::VPMINSD_RR);
    if (laneBytes == 8 && targetIsa().level >= 4)
        return max ? (isUnsigned ? Op::VPMAXUQ_RR : Op::VPMAXSQ_RR) : (isUnsigned ? Op::VPMINUQ_RR : Op::VPMINSQ_RR);
    return OpRegistry::NOP;
}

bool isPlainFpMove(Op op) {
    return op == Op::MOVSD_RM || op == Op::MOVSD_MR || op == Op::MOVSS_RM || op == Op::MOVSS_MR;
}

Op broadcastLoadOf(Op op) {
    switch (op) {
        case Op::MOVSD_RM: return Op::VBROADCASTSD_RM;
        case Op::MOVSS_RM: return Op::VBROADCASTSS_RM;
        default: throw std::logic_error(std::string("broadcastLoadOf: not a plain FP load: ") + opToString(op));
    }
}

Op packedMoveOf(Op op) {
    switch (op) {
        case Op::MOVSD_RM: return Op::VMOVUPD_RM;
        case Op::MOVSS_RM: return Op::VMOVUPS_RM;
        case Op::MOVSD_MR: return Op::VMOVUPD_MR;
        case Op::MOVSS_MR: return Op::VMOVUPS_MR;
        default: throw std::logic_error(std::string("packedMoveOf: not a plain FP access: ") + opToString(op));
    }
}

Op packedOf(Op op) {
    switch (op) {
        case Op::ADDSD_RR: return Op::VADDPD_RR;
        case Op::SUBSD_RR: return Op::VSUBPD_RR;
        case Op::MULSD_RR: return Op::VMULPD_RR;
        case Op::DIVSD_RR: return Op::VDIVPD_RR;
        case Op::SQRTSD_RR: return Op::VSQRTPD_RR;
        case Op::ROUNDSD_RRI: return Op::VROUNDPD_RI;   // the mode rides in imm
        case Op::FMA_SD_RRR: return Op::FMA_PD_RRR;
        case Op::ADDSS_RR: return Op::VADDPS_RR;
        case Op::SUBSS_RR: return Op::VSUBPS_RR;
        case Op::MULSS_RR: return Op::VMULPS_RR;
        case Op::DIVSS_RR: return Op::VDIVPS_RR;
        case Op::SQRTSS_RR: return Op::VSQRTPS_RR;
        case Op::ROUNDSS_RRI: return Op::VROUNDPS_RI;
        case Op::FMA_SS_RRR: return Op::FMA_PS_RRR;
        case Op::ANDPD_RR: return Op::VANDPD_RR;    // lane-neutral: both widths' sign masks
        case Op::ORPD_RR: return Op::VORPD_RR;
        case Op::XORPD_RR: return Op::VXORPD_RR;
        case Op::VCMPSD_RRRI: return Op::VCMPPD_RRRI;
        case Op::VCMPSS_RRRI: return Op::VCMPPS_RRRI;
        case Op::VBLENDVPD_RR: return Op::VBLENDVPD_RR;
        case Op::VBLENDVPS_RR: return Op::VBLENDVPS_RR;
        case Op::MAXSD_RR: return Op::VMAXPD_RR;    // if-conversion's max / min: the packed
        case Op::MINSD_RR: return Op::VMINPD_RR;    // forms answer a NaN or a signed zero
        case Op::MAXSS_RR: return Op::VMAXPS_RR;    // the same way, lane for lane
        case Op::MINSS_RR: return Op::VMINPS_RR;
        default: return OpRegistry::NOP;
    }
}

bool packedIsF64(Op packed) {
    switch (packed) {
        case Op::VADDPD_RR: case Op::VSUBPD_RR: case Op::VMULPD_RR: case Op::VDIVPD_RR:
        case Op::VSQRTPD_RR: case Op::VROUNDPD_RI: case Op::FMA_PD_RRR:
        case Op::VCMPPD_RRRI: case Op::VBLENDVPD_RR: case Op::VMAXPD_RR: case Op::VMINPD_RR:
            return true;
        case Op::VADDPS_RR: case Op::VSUBPS_RR: case Op::VMULPS_RR: case Op::VDIVPS_RR:
        case Op::VSQRTPS_RR: case Op::VROUNDPS_RI: case Op::FMA_PS_RRR:
        case Op::VCMPPS_RRRI: case Op::VBLENDVPS_RR: case Op::VMAXPS_RR: case Op::VMINPS_RR:
            return false;
        default: throw std::logic_error(std::string("packedIsF64: not a packed FP op: ") + opToString(packed));
    }
}

bool packedRunsAtHalfWidth(Op op) {
    switch (op) {
        case Op::VADDPD_RR: case Op::VSUBPD_RR: case Op::VMULPD_RR: case Op::VDIVPD_RR:
        case Op::VADDPS_RR: case Op::VSUBPS_RR: case Op::VMULPS_RR: case Op::VDIVPS_RR:
        case Op::VMAXPD_RR: case Op::VMINPD_RR: case Op::VMAXPS_RR: case Op::VMINPS_RR:
        case Op::VSQRTPD_RR: case Op::VSQRTPS_RR:
        case Op::VANDPD_RR: case Op::VORPD_RR: case Op::VXORPD_RR:
        case Op::VANDPS_RR: case Op::VORPS_RR: case Op::VXORPS_RR:
        case Op::VCMPPD_RRRI: case Op::VCMPPS_RRRI:
        case Op::VBLENDVPD_RR: case Op::VBLENDVPS_RR: case Op::VPBLENDVB_RR:
        case Op::FMA_PD_RRR: case Op::FMS_PD_RRR: case Op::FNMA_PD_RRR:
        case Op::FMA_PS_RRR: case Op::FMS_PS_RRR: case Op::FNMA_PS_RRR:
        case Op::VPADDB_RR: case Op::VPADDW_RR: case Op::VPADDD_RR: case Op::VPADDQ_RR:
        case Op::VPSUBB_RR: case Op::VPSUBW_RR: case Op::VPSUBD_RR: case Op::VPSUBQ_RR:
        case Op::VPMULLW_RR: case Op::VPMULLD_RR: case Op::VPABSD_RR:
        case Op::VPAND_RR: case Op::VPANDN_RR: case Op::VPOR_RR: case Op::VPXOR_RR:
        case Op::VPCMPEQB_RR: case Op::VPCMPEQW_RR: case Op::VPCMPEQD_RR: case Op::VPCMPEQQ_RR:
        case Op::VPCMPGTB_RR: case Op::VPCMPGTW_RR: case Op::VPCMPGTD_RR: case Op::VPCMPGTQ_RR:
        case Op::VPMINUB_RR: case Op::VPMAXUB_RR: case Op::VPSUBUSB_RR:
        case Op::VPMAXSD_RR: case Op::VPMINSD_RR: case Op::VPMAXUD_RR: case Op::VPMINUD_RR:
        case Op::VPSLLW_RRI: case Op::VPSLLD_RRI: case Op::VPSLLQ_RRI:
        case Op::VPSRLW_RRI: case Op::VPSRLD_RRI: case Op::VPSRLQ_RRI:
        case Op::VPSRAW_RRI: case Op::VPSRAD_RRI:
            return true;
        default:
            return false;
    }
}

bool packedIsLaneNeutral(Op packed) {
    return packed == Op::VANDPD_RR || packed == Op::VORPD_RR || packed == Op::VXORPD_RR;
}

// ============================================================================
// emit_prepare.cpp -- Passes 3 (emit2AddrConvert) and 4 (emitSlotNormalize)
// of the JIT byte-emit prelude.
// ============================================================================
//
// Two free functions backed by a shared pool of normalize_* helpers :
//
//   emit2AddrConvert  -- 3-addr (rd = rs1 OP rs2) -> 2-addr (rd = rd OP src)
//                        for x86's destructive arithmetic. Inserts the MOV
//                        that materializes rd <- rs1 when regalloc didn't
//                        coalesce. Commutative ops commute when convenient ;
//                        ADD_RR / ADD_RI / SUB_RI use a LEA-fold instead of
//                        MOV+op when rd != rs1.
//
//   emitSlotNormalize -- PUSH_R / CMP_RR / TEST_RR / CMP_RI / TEST_RI /
//                        CMP_RM / TEST_RM operand-slot conventions the byte
//                        encoder expects.
//
// File name kept as emit_prepare.cpp for git-blame continuity ; conceptually
// it's the "encoder normalization" file. emit_prepare.h is gone --
// declarations now live in emit_passes.h alongside the other 3 passes.
//
// Helpers (make_mov_*, normalize_*) stay shared between the two public
// functions ; each public function's switch covers ONLY its own concern.

#include <inphorm/ir_ops.h>          // opToString, isScalarFpMinMax
#include <inphorm/mem_access.h>      // isVecGather
#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>          // setMemOperand -- an add becoming an lea
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>   // operandShape: a merge-masked op's tie
#include <transphorm/mem_operand.h>     // adoptLoadOperand, slotAddress
#include <transphorm/op_registry.h>     // renderInstr

#include <transphorm/cfg/transforms/emit_passes.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------
// Helpers : build the per-instruction synth MOVs / NEGs that the
// 3-addr -> 2-addr conversion inserts.
// ----------------------------------------------------------------------------

// A GPR copy is FULL width whatever the op it serves: `rd` must become all of `rs1`, as it is
// when the op runs in place (rd == rs1), and a narrow op then changes only its low bits. A copy
// at the op's width MERGED instead -- `mov r13b, al ; and r13b, 15` left r13's upper bits from
// whatever it held, and the u8's later `cmp r13d, 10` / `bt rcx, r13` read them
// (websocket.ws_try_parse_frame). It also avoids the partial-register write.
Instruction make_mov_rr(VReg rd, VReg rs1) {
    Instruction m = Instr::mov_rr(rd, rs1);
    m.size = 8;
    return m;
}

// Pick the right register-to-register move to initialise an FP accumulator
// `rd <- rs1` for a 2-address SSE op, or MOV_RR for GPR. For FP we use the
// FULL-register MOVAPD_RR rather than a scalar MOVSS/MOVSD: a scalar reg-reg
// move MERGES (writes only the low 32/64 and preserves rd's upper bits), a
// partial-register write that carries a false dependency on rd's prior value
// -- which serialises an unrolled loop that reuses one accumulator register.
// movapd writes the whole 128 bits (no merge, move-elimination-eligible), the
// clang/gcc FP-copy idiom, and is also more faithful to the "full-register
// move" copy contract. Bit-identical to movaps for a reg-reg copy.
//
// The class is the INSTRUCTION's (isRdFP: the op's, else its rd's file),
// not a list of ops: a list of the SSE arithmetic ops sent XORPD / ANDPD / MAXSD /
// PXOR to the GPR move, so an FP negation with rd != rs1 emitted `mov rsi, rcx` on
// the register numbers of xmm6 and xmm1 and clobbered a live GPR.
Instruction make_mov_for_op(const Instruction& op) {
    if (op.isRdFP()) {
        Instruction m{Op::MOVAPD_RR};
        m.rd = op.rd; m.rs1 = op.rs1;
        return m;
    }
    return make_mov_rr(op.rd, op.rs1);
}

// The same full-register copy before a fused multiply-add, VEX-encoded as the FMA is: a
// legacy movapd here, after the ymm finalize, would pay the AVX/SSE transition in a dirty
// region. `size` is 16 for a scalar, the vector width for a packed value.
static Instruction make_vex_mov_for_fma(VReg rd, VReg rs, uint8_t size) {
    Instruction m{Op::VMOVAPD_RR};
    m.rd = rd; m.rs1 = rs; m.size = size;
    return m;
}

Instruction make_neg_r(VReg rd, uint8_t size) {
    // The Phorm NEG_R factory takes rs1 ; we pass rd to both because the
    // 2-address form is `neg rd` (rd = -rd).
    Instruction n = Instr::neg_r(rd, rd);
    n.size = size ? size : 8;
    return n;
}

// A register-to-register move whose dest == source is a pure no-op.
// These survive to the final IR when biased coalescing collapses a copy's
// dest onto its source colour, or when the two-address affinity bias lands
// rd on a source register.
//
// MOVSD/MOVSS reg-reg with rd==rs1 move the low lane onto itself (upper lanes
// untouched) — always semantically nothing, drop unconditionally.
//
// A GPR MOV/COPY is only a no-op at FULL width: `mov eax, eax` (size 4) is NOT
// a no-op — it zero-extends bits 63:32 of the destination, a deliberate
// truncation the compiler may emit. Restrict GPR self-moves to size 8 (0 ==
// default 8) so a sub-register zero-extending self-move is preserved.
bool is_self_reg_move(const Instruction& in) {
    if (in.rd == NO_REG || in.rd != in.rs1) return false;
    switch (in.op) {
        case Op::MOVSD_RR:
        case Op::MOVSS_RR:
            return true;
        case Op::MOV_RR:
        case Op::COPY:
            return in.size == 0 || in.size == 8;
        default:
            return false;
    }
}

// ----------------------------------------------------------------------------
// Per-Op transforms. Each one either mutates `instr` in place AND
// optionally writes prefix instructions to `prefix_out`, OR a suffix to
// `suffix_out`. The driver loop inserts them around the rewritten instr.
//
// Returns false to mark `instr` as "drop" (will be eliminated via NOP).
// ----------------------------------------------------------------------------

void normalize_push_r(Instruction& instr) {
    // Phorm IR : reg in rs1. Dispatcher : reg in rd (POP_R-style).
    if (instr.rd == NO_REG && instr.rs1 != NO_REG) {
        instr.rd = instr.rs1;
        instr.rs1 = NO_REG;
    }
}

// ----------------------------------------------------------------------------
// `cmp/test rs1, rs2` (Phorm IR ; rd unused) -> dispatcher RR form
// (reg=rs1, rm=rd) by shifting rs1 -> rd, rs2 -> rs1. Reached through
// normalize_reg_slots, which the ASM_BLOCK byte-emit in jit_emitter_self.cpp
// shares, otherwise an asm `CMP rcx, rdx` JIT-emits as `cmp rax, rcx`
// (rd=NO_REG falls back to 0=RAX in the encoder's rm field) -- the M7
// part 3 CMOVcc bug.
// ----------------------------------------------------------------------------
void normalize_cmp_test_rr(Instruction& instr) {
    instr.rd  = instr.rs1;
    instr.rs1 = instr.rs2;
    instr.rs2 = NO_REG;
}

void normalize_cmp_test_ri(Instruction& instr) {
    // Phorm IR : compare rs1 with imm (rd unused).
    // Dispatcher RI : reads rd + imm.
    instr.rd  = instr.rs1;
    instr.rs1 = NO_REG;
}

// ----------------------------------------------------------------------------
// PUBLIC (declared in emit_passes.h) : convert `rd = rs1 OP rs2` (3-addr
// commutative) to 2-addr form. May emit a prefix MOV. Public so the ASM_BLOCK
// byte-emit case in jit_emitter_self.cpp can normalize its payload's RMW inner
// instructions through THE SAME function the regular pipeline uses --
// single source of truth for the 3-addr -> 2-addr rule.
// ----------------------------------------------------------------------------
void normalize_commutative_rr(Instruction& instr,
                              InstrVec& prefix_out,
                              bool gpr_lea_fold) {
    if (instr.rd == instr.rs1) {
        // rd = rd OP rs2  ->  2-addr op rd, rs2.
        // Dispatcher reads rd + rs1 ; route rs2 into rs1 slot.
        instr.rs1 = instr.rs2;
        instr.rs2 = NO_REG;
    } else if (instr.rd == instr.rs2) {
        // commute : rd = rs1 OP rd  ->  op rd, rs1.
        instr.rs2 = NO_REG;
    } else {
        // rd, rs1, rs2 all distinct.
        // NOT AT BYTE WIDTH. x86-64 has no `lea r8, [...]` -- LEA's destination is
        // 16/32/64-bit only -- so folding a 1-byte add into a LEA builds an
        // instruction that cannot be encoded. The enc table holds an EMPTY row for
        // `LEA_R size=1` (opcode_len=0, has_modrm=false) because FASM correctly
        // produced no encoding for it, so the fold emitted NOTHING and the add
        // silently vanished: `for 0..9 : i { push(a, u8('1') + u8(i)); }` left the
        // array holding one stale byte repeated, at -O0 under the JIT only, and only
        // when the three operands were distinct enough to reach this arm.
        //
        // 2/4/8 are all sound. LEA computes the full-width sum and writes the low
        // `size` bytes, leaving the upper bits exactly as the same-width ADD would
        // (16-bit preserves the upper 48, 32-bit zero-extends), and the low `size`
        // bytes of a wide sum ARE the narrow sum.
        if (gpr_lea_fold && instr.op == Op::ADD_RR && instr.size != 1) {
            // 3-addr LEA fold : `lea rd, [rs1 + rs2]`. The instr becomes
            // a LEA_R ; the dispatcher's LEA EncRow handles rs1/rs2
            // directly as base/index.
            instr.op    = Op::LEA_R;
            instr.imm   = 0;
            setMemOperand(instr, RegAddr{instr.rs1, instr.rs2, 1, 0, 0});
        } else {
            // Synth MOV rd, rs1 ; then 2-addr op rd, rs2. Use the
            // FP-flavour move when the surrounding op is SSE -- a plain
            // MOV_RR with XMM operands would route through the dispatcher
            // as a GPR mov (REX.W + 0x89) and produce nonsense bytes
            // (e.g. `mov rax, rcx` on XMM register numbers).
            prefix_out.push_back(make_mov_for_op(instr));
            instr.rs1 = instr.rs2;
            instr.rs2 = NO_REG;
        }
    }
}

// The fused multiply-add pseudos, `rd = B * C +/- A` with A = rs1 (the addend),
// B = rs2, C = rs3, to the real VEX form whose destination slot holds what rd holds:
//   rd == A          231: rd = B * C +/- rd
//   rd == B (or C)   213: rd = rd * C +/- A  (or rd * B)
//   otherwise        vmovapd rd, A ; 231
// LLVM's FMA3 commuting. No case needs a scratch register, so the allocator may put
// rd on any of the three (interference_rules' two-address reuse sources).
// The packed pseudos (FMA_/FMS_ PD/PS) lower the same way to the packed forms, keeping
// their width (size, VEX.L) and moving with a full-width VMOVAPD.
static void normalize_fma_pseudo(Instruction& instr, InstrVec& prefix_out) {
    Op op231, op213;
    bool packed = true;
    switch (instr.op) {
        case Op::FMA_SD_RRR: op231 = Op::VFMADD231SD_RR; op213 = Op::VFMADD213SD_RR; packed = false; break;
        case Op::FMA_SS_RRR: op231 = Op::VFMADD231SS_RR; op213 = Op::VFMADD213SS_RR; packed = false; break;
        case Op::FMS_SD_RRR: op231 = Op::VFMSUB231SD_RR; op213 = Op::VFMSUB213SD_RR; packed = false; break;
        case Op::FMS_SS_RRR: op231 = Op::VFMSUB231SS_RR; op213 = Op::VFMSUB213SS_RR; packed = false; break;
        case Op::FMA_PD_RRR: op231 = Op::VFMADD231PD_RR; op213 = Op::VFMADD213PD_RR; break;
        case Op::FMA_PS_RRR: op231 = Op::VFMADD231PS_RR; op213 = Op::VFMADD213PS_RR; break;
        case Op::FMS_PD_RRR: op231 = Op::VFMSUB231PD_RR; op213 = Op::VFMSUB213PD_RR; break;
        case Op::FMS_PS_RRR: op231 = Op::VFMSUB231PS_RR; op213 = Op::VFMSUB213PS_RR; break;
        case Op::FNMA_SD_RRR: op231 = Op::VFNMADD231SD_RR; op213 = Op::VFNMADD213SD_RR; packed = false; break;
        case Op::FNMA_SS_RRR: op231 = Op::VFNMADD231SS_RR; op213 = Op::VFNMADD213SS_RR; packed = false; break;
        case Op::FNMA_PD_RRR: op231 = Op::VFNMADD231PD_RR; op213 = Op::VFNMADD213PD_RR; break;
        case Op::FNMA_PS_RRR: op231 = Op::VFNMADD231PS_RR; op213 = Op::VFNMADD213PS_RR; break;
        default: throw std::logic_error("normalize_fma_pseudo: " + renderInstr(instr));
    }
    const VReg a = instr.rs1, b = instr.rs2, c = instr.rs3;
    // A merge-masked FMA keeps the addend A in the lanes it skips: the 231 form, whose
    // destination holds A (the allocator keeps rd off B and C).
    if (InstrAccess::isMergeMasked(instr) && instr.rd != a && (instr.rd == b || instr.rd == c))
        throw std::logic_error("normalize_fma_pseudo: a merge-masked FMA with rd on a multiplicand: " +
                               renderInstr(instr));
    if (instr.rd == a) {
        instr.op = op231; instr.rs1 = b; instr.rs2 = c;
    } else if (instr.rd == b) {
        instr.op = op213; instr.rs1 = c; instr.rs2 = a;
    } else if (instr.rd == c) {
        instr.op = op213; instr.rs1 = b; instr.rs2 = a;
    } else {
        prefix_out.push_back(make_vex_mov_for_fma(instr.rd, a, packed ? instr.size : 16));   // A
        instr.op = op231; instr.rs1 = b; instr.rs2 = c;
    }
    instr.rs3 = NO_REG;
    if (!packed) instr.size = 8;
}

// The two-table permute pseudos, `rd = tables (T0 = rs2, T1 = rs3) by index I = rs1`, to the
// EVEX form whose destination holds what rd holds:
//   rd == T0     vpermt2 rd, I, T1
//   rd == I      vpermi2 rd, T0, T1
//   otherwise    vmovapd rd, T0 ; vpermt2 rd, I, T1
// rd on T1 is no form (interference_rules keeps it off).
static void normalize_permt2_pseudo(Instruction& instr, InstrVec& prefix_out) {
    const bool pd = instr.op == Op::PERMT2_PD_RRR;
    const VReg idx = instr.rs1, t0 = instr.rs2, t1 = instr.rs3;
    if (instr.rd == t1)
        throw std::logic_error("normalize_permt2_pseudo: rd shares the second table of " + renderInstr(instr) +
                               " (the early-clobber rule should forbid it)");
    if (instr.rd == idx && instr.rd != t0) {
        instr.op = pd ? Op::VPERMI2PD_RR : Op::VPERMI2PS_RR;
        instr.rs1 = t0;
        instr.rs2 = t1;
    } else {
        if (instr.rd != t0) prefix_out.push_back(make_vex_mov_for_fma(instr.rd, t0, instr.size));
        instr.op = pd ? Op::VPERMT2PD_RR : Op::VPERMT2PS_RR;
        instr.rs1 = idx;
        instr.rs2 = t1;
    }
    instr.rs3 = NO_REG;
}

// The pool-constant pseudos, to the VFMADD form whose destination holds what rd holds:
//   RCA  rd = B * C + const   rd == B -> 213 rd, C, [const] ; rd == C -> 213 rd, B, [const]
//                             else vmovapd rd, B ; 213 rd, C, [const]
//   RCM  rd = B * const + A   rd == A -> 231 rd, B, [const]
//                             else vmovapd rd, A ; 231 rd, B, [const]  (rd != B: the
//                             interference rules keep it off the multiplicand)
// The packed pseudos (FMA_PD_RCA / RCM and FMA_PS_*, a vector pool entry) lower the same way to
// the packed forms, keeping their width and moving at it.
void normalize_fma_const_pseudo(Instruction& instr, InstrVec& prefix_out) {
    const bool packedPs = instr.op == Op::FMA_PS_RCA || instr.op == Op::FMA_PS_RCM;
    const bool single = instr.op == Op::FMA_SS_RCA || instr.op == Op::FMA_SS_RCM;
    const bool packed = packedPs || instr.op == Op::FMA_PD_RCA || instr.op == Op::FMA_PD_RCM;
    const uint8_t moveWidth = packed ? instr.size : 16;
    if (instr.op == Op::FMA_SD_RCA || instr.op == Op::FMA_SS_RCA || instr.op == Op::FMA_PD_RCA ||
        instr.op == Op::FMA_PS_RCA) {
        const VReg b = instr.rs2, c = instr.rs3;
        VReg other = c;
        if (instr.rd == c) {
            other = b;
        } else if (instr.rd != b) {
            prefix_out.push_back(make_vex_mov_for_fma(instr.rd, b, moveWidth));   // vmovapd rd, B
        }
        instr.op = packedPs ? Op::VFMADD213PS_RC : packed ? Op::VFMADD213PD_RC
                 : single ? Op::VFMADD213SS_RC : Op::VFMADD213SD_RC;
        instr.rs1 = other;
    } else {
        const VReg a = instr.rs1, b = instr.rs2;
        if (instr.rd == b)
            throw std::logic_error("normalize_fma_const_pseudo: rd shares the multiplicand of " +
                                   renderInstr(instr) + " (the early-clobber rule should forbid it)");
        if (instr.rd != a) prefix_out.push_back(make_vex_mov_for_fma(instr.rd, a, moveWidth));   // vmovapd rd, A
        instr.op = packedPs ? Op::VFMADD231PS_RC : packed ? Op::VFMADD231PD_RC
                 : single ? Op::VFMADD231SS_RC : Op::VFMADD231SD_RC;
        instr.rs1 = b;
    }
    instr.rs2 = NO_REG;
    instr.rs3 = NO_REG;
    if (!packed) instr.size = 8;
}

// A load folded into a fused multiply-add after allocation (FLAG_FMA_LOAD_*): the load
// the SSA pass placed right before the pseudo, into the register the flag names, is
// dead past it and becomes the VEX memory operand.
//   addend  rd = B * C +/- [m]   rd == B -> 213 rd, C, [m] ; rd == C -> 213 rd, B, [m]
//                                else vmovapd rd, B ; 213 rd, C, [m]
//   mul     rd = [m] * C +/- A   rd == A -> 231 rd, C, [m]
//                                else vmovapd rd, A ; 231 rd, C, [m]
// The one shape with no form is the mul case with rd == C (that is 132): the load stays
// and normalize_fma_pseudo lowers the register form. Returns whether it folded.
static bool fold_fma_load(Instruction& instr, InstrVec& out, InstrVec& prefix_out) {
    const bool addend = instr.hasFlag(FLAG_FMA_LOAD_ADDEND);
    if (!addend && !instr.hasFlag(FLAG_FMA_LOAD_MUL)) return false;
    // The load the SSA pass sank here, and the two memory forms it can become.
    FmaLoadForms forms;
    if (!fmaLoadForms(instr.op, forms)) throw std::logic_error("fold_fma_load: " + renderInstr(instr));
    const Op loadOp = forms.load, op213 = forms.op213, op231 = forms.op231;
    const bool packed = forms.packed;
    // A scalar load in a ymm region is its VEX twin by now (the ymm finalize's).
    const Op vexLoadOp = loadOp == Op::MOVSD_RM ? Op::VMOVSD_RM
                       : loadOp == Op::MOVSS_RM ? Op::VMOVSS_RM : loadOp;
    if (out.empty()) return false;
    const Instruction load = out.back();
    // A masked load or FMA keeps its own form: the memory operand would read every lane.
    if ((load.op != loadOp && load.op != vexLoadOp) || slotAddress(load) ||
        load.rd != (addend ? instr.rs1 : instr.rs2) || load.mask != NO_REG || instr.mask != NO_REG)
        return false;
    auto moveFrom = [&](VReg src) {
        prefix_out.push_back(make_vex_mov_for_fma(instr.rd, src, packed ? instr.size : 16));
    };
    const VReg a = instr.rs1, b = instr.rs2, c = instr.rs3;
    if (addend) {
        VReg other = c;
        if (instr.rd == c) other = b;
        else if (instr.rd != b) moveFrom(b);            // vmovapd rd, B
        instr.op = op213;
        instr.rs1 = other;
    } else {
        if (instr.rd == c) return false;
        if (instr.rd != a) moveFrom(a);                  // vmovapd rd, A
        instr.op = op231;
        instr.rs1 = c;
    }
    out.pop_back();
    instr.rs2 = NO_REG;
    instr.rs3 = NO_REG;
    adoptLoadOperand(instr, load);
    instr.clearFlag(FLAG_FMA_LOAD_ADDEND);
    instr.clearFlag(FLAG_FMA_LOAD_MUL);
    if (!packed) instr.size = 8;
    return true;
}

// SUB_RR (non-commutative). Handles the neg-trick for rd==rs2 != rs1.
void normalize_sub_rr(Instruction& instr,
                      InstrVec& prefix_out,
                      InstrVec& suffix_out) {
    if (instr.rd == instr.rs1) {
        // rd = rd - rs2  ->  sub rd, rs2.
        instr.rs1 = instr.rs2;
        instr.rs2 = NO_REG;
    } else if (instr.rd == instr.rs2 && instr.rd != instr.rs1) {
        // rd = rs1 - rd : compute (rd - rs1) then negate.
        //   sub rd, rs1
        //   neg rd
        // rs1 stays in rs1 slot ; suffix the NEG_R.
        instr.rs2 = NO_REG;
        suffix_out.push_back(make_neg_r(instr.rd, instr.size));
    } else {
        // Distinct : synth MOV rd, rs1 ; then sub rd, rs2.
        prefix_out.push_back(make_mov_rr(instr.rd, instr.rs1));
        instr.rs1 = instr.rs2;
        instr.rs2 = NO_REG;
    }
}

// AND/OR/XOR/SHL/SHR/SAR/ROL/ROR _RI : MOV+op fold (no LEA option).
void normalize_movfold_ri(Instruction& instr,
                          InstrVec& prefix_out) {
    if (instr.rd != instr.rs1) {
        prefix_out.push_back(make_mov_rr(instr.rd, instr.rs1));
    }
    instr.rs1 = NO_REG;
}

// ADD_RI / SUB_RI with LEA fold; MOV+op when the displacement has no disp32 (`sub r, -2^31`).
void normalize_add_sub_ri(Instruction& instr, InstrVec& prefix_out) {
    if (instr.rd == instr.rs1) {
        if (instr.imm == 0) {
            // Elide : op rd, rd, 0 is a no-op (for ADD/SUB).
            instr = Instr::nop();
            return;
        }
        // 2-addr : `add rd, imm` or `sub rd, imm`. Drop rs1.
        instr.rs1 = NO_REG;
    } else {
        // LEA fold : `lea rd, [rs1 ± imm]`. LEA has r32/r64 dest forms
        // (no byte form -- LEA r8 doesn't exist). Preserve size=4 so
        // int-typed adds emit `lea eax, [rcx + imm]` (3 bytes, no
        // REX.W) instead of `lea rax, [rcx + imm]` (4 bytes with
        // REX.W). The 32-bit LEA auto-zero-extends into the full r64
        // so downstream 64-bit reads are correct. For size=1 or 2
        // (byte/word ADD_RI ; no LEA r8/r16 in the encoder tables)
        // force size=8 as before -- the downstream MOVX_RR/1u masks
        // if the byte-size semantics are load-bearing.
        const std::optional<int32_t> disp = InstrAccess::leaDisplacement(instr);
        if (!disp) {
            normalize_movfold_ri(instr, prefix_out);
            return;
        }
        instr.op    = Op::LEA_R;
        instr.imm   = 0;
        // rs1 stays as base, no index.
        setMemOperand(instr, RegAddr{instr.rs1, NO_REG, 1, *disp, 0});
        if (instr.size != 4) instr.size = 8;    // keep 4 ; escalate 1/2 to 8
    }
}

// Variable shift `rd = rs1 OP rs2` where rs2 must reach CL.
// Mirrors emitVarShift's intent : when rd != rs1, MOV rd <- rs1 ; when
// rs2 != RCX, MOV rcx <- rs2. Then `shl rd, cl` (the dispatcher's
// SHIFT_BY_SIZE form expects rs1=RCX and rd=value).
//
// We follow the FASM emitter's exact ordering for safety :
//  - if rd == rs2 != rs1 : the count register is also rd ; pick a
//    scratch GPR for the count copy first to avoid clobbering. For the
//    common case we just emit `mov rcx, rs2 ; mov rd, rs1`.
//
// For now : assume the common case (rd != rs2 OR rs2 == RCX). Bail by
// keeping the IR shape unchanged when the tricky case is detected ; the
// downstream emitter will continue to bail on such instances.
// Pick a scratch GPR for the rd==RCX var-shift case (FASM's
// emitVarShift uses the same candidate list). The chosen register must
// not collide with rd/rs1/rs2 ; we LIST R10/R11 first because they're
// neither return-value nor param registers, so they tend to be cold at
// most emit-prepare insertion points — but post-Phase 8.4 the allocator
// CAN colour them to body vregs, so the candidate's freedom isn't
// guaranteed. The fall-through to RAX/RDX/R8/R9 covers the edge case
// where R10/R11 are claimed by this instr's own operands. Cross-instr
// liveness past this site isn't checked here ; the tricky rd==RCX path
// is rare enough that it hasn't surfaced (var-shift result rarely lands
// on the count register), but a future pressured kernel may need a real
// liveness-vetted picker like copy_elim_ssa's pickScratch.
static VReg pick_shift_scratch(VReg rd, VReg rs1, VReg rs2) {
    static const int8_t cands[] = {
        x64::R10, x64::R11, x64::RAX, x64::RDX, x64::R8, x64::R9,
    };
    for (int8_t c : cands) {
        if (c == static_cast<int8_t>(x64::RCX)) continue;
        VReg v = physGpr(c);
        if (v == rd || v == rs1 || v == rs2) continue;
        return v;
    }
    // Unreachable in practice : 5 candidates, 3 conflicts max.
    return physGpr(x64::R10);
}

void normalize_var_shift(Instruction& instr,
                         InstrVec& prefix_out,
                         InstrVec& suffix_out) {
    VReg rcx = physGpr(x64::RCX);
    VReg rd  = instr.rd;
    VReg rs1 = instr.rs1;   // value
    VReg rs2 = instr.rs2;   // count

    // Defensive guard : the InstrDesc forbids for shifts (see
    // ROW_SHIFT_RR_FW_FASM in inphorm/instr_table.cpp) prevent the
    // colourer from assigning RCX to either rd or rs1. With both
    // statically forbidden, every reachable case of this function falls
    // through to a no-scratch branch -- the two scratch paths below
    // (line 365 case-B/C/D, line 387 swap case-E) become unreachable
    // from regalloc. Both scratch paths rely on `pick_shift_scratch`,
    // which is liveness-blind ; if some future caller (a hand-built
    // stub, an AOT thunk, a regalloc change that drops the forbid)
    // reaches them, the picker can stomp a live vreg and silently
    // miscompile (`bj << bj` for `u8(1) << bj` -- see
    // scripts/repro/shl_rcx_clobber_repro.phorm). Failing loudly here
    // is far better than that.
    if (rd == rcx || rs1 == rcx) {
        throw std::runtime_error(
            "emit_prepare::normalize_var_shift : variable shift reached "
            "with rd=RCX or rs1=RCX. ROW_SHIFT_RR_FW_FASM's rd/rs1 RCX "
            "forbid should have prevented this colouring. Op=" +
            std::to_string(static_cast<int>(instr.op)));
    }

    // Variable shift `rd = rs1 OP rs2` lowers to `mov RCX, rs2 ; mov rd,
    // rs1 ; op rd, cl`. Move order MATTERS, and the rd==RCX case needs a
    // scratch register because RCX is both count and dest. Mirror the
    // case analysis from jit_emitter.cpp::emitVarShift().
    //
    // Condition catches every rd-collides-with-RCX shape EXCEPT the
    // degenerate self-shift (all three == RCX). Cases handled here :
    //   - rd == rs1 == RCX, rs2 elsewhere  : count-mov `mov rcx, rs2`
    //     would overwrite the value (= rd) before the shift reads it.
    //     (THIS shape — `SHL_RR RCX, RCX, R9` — hits when SSA destruction
    //     coalesces rd<-rs1 and the colourer assigns RCX. The previous
    //     condition `rs1 != rcx` MISSED this case ; the `rd == rs1`
    //     branch below would fire and emit the value-clobbering
    //     `mov rcx, rs2`. See trace/licm_bug.phorm for the repro.)
    //   - rd == rs2 == RCX, rs1 elsewhere  : the `mov rd, rs1`
    //     materialization would clobber the count.
    //   - rd == RCX, rs1/rs2 elsewhere     : both hazards together.
    // The degenerate rd==rs1==rs2==RCX self-shift falls through to the
    // `rd == rs1` branch which correctly emits a bare `shl rcx, cl`.
    if (rd == rcx && !(rs1 == rcx && rs2 == rcx)) {
        // rd is RCX. Stage value in a scratch, set CL (if needed),
        // shift the scratch, then mov RCX <- scratch.
        VReg scratch = pick_shift_scratch(rd, rs1, rs2);
        prefix_out.push_back(make_mov_rr(scratch, rs1));
        if (rs2 != rcx) {
            prefix_out.push_back(make_mov_rr(rcx, rs2));
        }
        // After the shift on `scratch`, restore back into RCX.
        suffix_out.push_back(make_mov_rr(rcx, scratch));
        instr.rd  = scratch;       // shift operates on scratch
        instr.rs1 = NO_REG;
        instr.rs2 = NO_REG;
        return;
    }

    if (rd == rs1) {
        // Value already in rd ; just set CL.
        if (rs2 != rcx) {
            prefix_out.push_back(make_mov_rr(rcx, rs2));
        }
    } else if (rs1 == rcx && rd == rs2) {
        // Swap case: value in RCX, count in rd. UNREACHABLE today -- the
        // guard above throws for rs1 == RCX -- and kept only for the
        // callers that guard names. Naively emitting
        // `mov rd, rcx ; mov rcx, rs2` clobbers the count (rd held it,
        // and the first MOV overwrites rd before we read the count out
        // of rs2 == rd), so it 3-MOVs through a scratch :
        //   mov scratch, rd   ; save the count
        //   mov rd, rcx       ; bring the value (x) into rd
        //   mov rcx, scratch  ; install the count in CL/RCX
        // pick_shift_scratch is liveness-blind, which is why the guard
        // stops a real colouring before this point. `xchg rcx, rd`
        // (XCHG_RR) would need no scratch at all, at 3 uops where these
        // movs are usually eliminated at rename.
        VReg scratch = pick_shift_scratch(rd, rs1, rs2);
        prefix_out.push_back(make_mov_rr(scratch, rd));
        prefix_out.push_back(make_mov_rr(rd, rs1));
        prefix_out.push_back(make_mov_rr(rcx, scratch));
    } else if (rs1 == rcx) {
        // Value in RCX. Move it OUT to rd FIRST so RCX is free for the
        // count. (Guarded above: rd != rs2 in this branch, so the
        // first MOV doesn't clobber the count.) This is the
        // `_rotl(x, n)` shape (x in rcx, n in rdx).
        prefix_out.push_back(make_mov_rr(rd, rs1));
        if (rs2 != rcx) {
            prefix_out.push_back(make_mov_rr(rcx, rs2));
        }
    } else if (rd == rs2) {
        // Count is in rd's register. Set CL first (preserves the count),
        // then overwrite rd with the value.
        if (rs2 != rcx) {
            prefix_out.push_back(make_mov_rr(rcx, rs2));
        }
        prefix_out.push_back(make_mov_rr(rd, rs1));
    } else {
        // Generic : rd / rs1 / rs2 all distinct, neither rd nor rs1 is
        // RCX. (rs2 may or may not be RCX -- if it is, no count-mov.)
        if (rs2 != rcx) {
            prefix_out.push_back(make_mov_rr(rcx, rs2));
        }
        prefix_out.push_back(make_mov_rr(rd, rs1));
    }

    instr.rs1 = NO_REG;
    instr.rs2 = NO_REG;
}

void normalize_unary_r(Instruction& instr,
                      InstrVec& prefix_out) {
    // NEG/NOT/INC/DEC/BSWAP : `op rd` -- 2-addr in place.
    if (instr.rd != instr.rs1) {
        prefix_out.push_back(make_mov_rr(instr.rd, instr.rs1));
    }
    instr.rs1 = NO_REG;
}

// CMOVcc : Phorm 3-addr shape (rd, rs1=OLD rd / false-path, rs2=source /
// true-path) -> dispatcher 2-addr shape `cmov rd, src`.
//
// Two cases :
//   (a) rd != rs2 : the straight path. Prefix `MOV rd, rs1` if rd != rs1,
//       then rs1 = rs2 so encoder emits `cmov rd, source`.
//   (b) rd == rs2 : the conflict. Regalloc landed both the dest and the
//       true-path source on the same physreg. If we just did (a), the
//       prefix `MOV rd, rs1` would CLOBBER rs2 before CMOVcc reads it,
//       and the CMOVcc would degenerate to `cmov rd, rd` (self-move).
//       Fix : swap roles and flip the condition to its complement.
//       Instead of `if cond then rd = rs2 else rd = rs1`, emit
//       `if !cond then rd(=rs2 already) = rs1 else keep rd`. Now the
//       false-path value (rs2) is already in rd, and the true-path
//       value (rs1) is the CMOV source. No prefix MOV needed.
//       First surfacing : abs(int) NEG + CMOVS where the coalescer
//       merged the CMOVS result vreg with the srcReg vreg.
static Op cmovcc_complement(Op op) {
    switch (op) {
        case Op::CMOVE_RR:  return Op::CMOVNE_RR;
        case Op::CMOVNE_RR: return Op::CMOVE_RR;
        case Op::CMOVL_RR:  return Op::CMOVGE_RR;
        case Op::CMOVGE_RR: return Op::CMOVL_RR;
        case Op::CMOVLE_RR: return Op::CMOVG_RR;
        case Op::CMOVG_RR:  return Op::CMOVLE_RR;
        case Op::CMOVB_RR:  return Op::CMOVAE_RR;
        case Op::CMOVAE_RR: return Op::CMOVB_RR;
        case Op::CMOVBE_RR: return Op::CMOVA_RR;
        case Op::CMOVA_RR:  return Op::CMOVBE_RR;
        case Op::CMOVS_RR:  return Op::CMOVNS_RR;
        case Op::CMOVNS_RR: return Op::CMOVS_RR;
        case Op::CMOVO_RR:  return Op::CMOVNO_RR;
        case Op::CMOVNO_RR: return Op::CMOVO_RR;
        case Op::CMOVP_RR:  return Op::CMOVNP_RR;
        case Op::CMOVNP_RR: return Op::CMOVP_RR;
        default:
            throw std::runtime_error(
                "cmovcc_complement : called on non-CMOVcc op");
    }
}

void normalize_cmovcc_rr(Instruction& instr,
                         std::vector<Instruction>& prefix_out) {
    if (instr.rd == instr.rs2 && instr.rd != instr.rs1) {
        // Conflict case : swap roles + flip condition. rd already holds
        // the false-path value (was rs2) ; CMOV source becomes the old
        // rs1 (the true-path value). No prefix MOV.
        instr.op  = cmovcc_complement(instr.op);
        instr.rs2 = NO_REG;
        // instr.rs1 is now the true-path source (previously false-path
        // OLD-rd, but we flipped the condition so its role flips too).
        return;
    }
    if (instr.rd != instr.rs1) {
        prefix_out.push_back(make_mov_rr(instr.rd, instr.rs1));
    }
    instr.rs1 = instr.rs2;
    instr.rs2 = NO_REG;
}

// GPR ARITH_RM : Phorm shape (rd, rs1=first src, rs2=mem base, rs3=mem idx)
// -> dispatcher shape (rd, rs1=mem base, rs2=mem idx). Insert MOV rd,
// rs1 first when rd != rs1.
void normalize_arith_rm(Instruction& instr,
                        InstrVec& prefix_out) {
    // No semantic slot shift (rs1<-rs2, rs2<-rs3, rs3=NO_REG): the
    // encoder honors each row's declared MemBasePos and
    // canonicalises slots internally, so callers pass semantic layout
    // (rs1=accumulator, rs2=base, rs3=index) all the way through.
    // The prefix MOV stays -- it emits a real instruction when the
    // accumulator source (rs1) isn't already colocated with rd.
    if (instr.rs1 == NO_REG)
        throw std::runtime_error("normalize_arith_rm: a memory-source ALU op with no accumulator "
                                 "(rs1): " + renderInstr(instr));
    if (instr.rd != instr.rs1) {
        prefix_out.push_back(make_mov_rr(instr.rd, instr.rs1));
    }
}

// CMP_RM / TEST_RM : Phorm shape (rs1=reg, rs2=mem base, rs3=mem idx ;
// no rd). No base/index shift -- the encoder honors the
// row's MemBasePos::Rs2 and canonicalises rs2/rs3 internally. Still need
// to move the compared reg from rs1 to rd because the encoder's FASM
// r/m,reg form reads it there ; this is a NON-mem-form concern (the
// encoder's slot shift only handles base/index).
void normalize_cmp_test_rm(Instruction& instr) {
    instr.rd  = instr.rs1;
    instr.rs1 = NO_REG;
}

// SSE arith RM : prefix MOVSD rd, rs1 when rd != rs1.
// These ops fold a memory operand pointed at by a RIP-relative FP
// constant (instr.imm holds the constant bits). No SIB shuffle needed
// since there is no base/index ; just normalize the dst <- first-src
// MOV. Leaving the RIP-relative addressing handling to the dispatcher
// for now.
void normalize_sse_arith_rm(Instruction& instr,
                            InstrVec& prefix_out) {
    if (instr.rd != instr.rs1) {
        // Full-register copy (movapd), NOT scalar movsd. The fused load-op form
        // initialises the accumulator rd from rs1 with a REG-REG move, and a
        // reg-reg `movsd` MERGES the low 64 into rd while preserving its upper
        // 64 -- a partial-register write that carries a false dependency on the
        // PREVIOUS value of rd. In an unrolled loop where every copy reuses one
        // accumulator register that serialises the copies through rd (the
        // fused+unroll 6.6x). `movapd` writes the whole 128 bits, so the HW
        // renamer breaks the dependency (and the move is elimination-eligible) --
        // the clang/gcc idiom for FP reg-reg copies. (A memory-source `movsd`
        // load zeroes the upper bits and has no such dep; only reg-reg merges.)
        Instruction m{Op::MOVAPD_RR};
        m.rd  = instr.rd;
        m.rs1 = instr.rs1;
        prefix_out.push_back(m);
    }
    instr.rs1 = NO_REG;
}

// SSE non-commutative RR (SUB/DIV SD/SS) with the rd==rs2!=rs1 stack
// trick : sub rsp,16 ; movsd [rsp],rs2 ; movsd rd,rs1 ; op rd,[rsp] ;
// add rsp,16. The op-with-memory form changes the IR Op (SUBSD_RR ->
// SUBSD_RM with [RSP] addressing).
//
// For initial scope : when rd == rs2 != rs1 we LEAVE the IR shape and
// rely on the downstream emitter to bail on this specific case. The
// commutative-style path handles the common rd == rs1 / rd == rs2 ==
// rs1 / rd, rs1, rs2 distinct cases. Future iteration : materialize
// the 5-instruction sequence in IR.
void normalize_noncomm_sse_rr(Instruction& instr,
                              InstrVec& prefix_out) {
    if (instr.rd == instr.rs1) {
        instr.rs1 = instr.rs2;
        instr.rs2 = NO_REG;
        return;
    }
    if (instr.rd == instr.rs2 && instr.rd != instr.rs1) {
        // SUB / DIV: keep the 3-op IR shape; the emitter's SSE_NONCOMM_RR case spills rs2
        // to [rsp] and reads it back through the op's memory form. MAX / MIN have no
        // memory form and the allocator keeps rd off rs2 (forEachEarlyClobberSource), so
        // reaching here with one is an allocation bug -- encoding it would compute
        // op(rs2, rs1), a different answer on a NaN or a signed-zero tie.
        if (isScalarFpMinMax(instr.op))
            throw std::logic_error(std::string("emit2AddrConvert: ") + opToString(instr.op) +
                                   " with rd == rs2 != rs1 (the allocator must keep rd off rs2)");
        return;
    }
    // Distinct : prefix the accumulator init rd <- rs1 ; then 2-addr op rd, rs2.
    // Full-register movapd (not scalar movss/movsd) to avoid the partial-register
    // merge false-dependency -- see make_mov_for_op / normalize_sse_arith_rm.
    Instruction m{Op::MOVAPD_RR};
    m.rd  = instr.rd;
    m.rs1 = instr.rs1;
    prefix_out.push_back(m);
    instr.rs1 = instr.rs2;
    instr.rs2 = NO_REG;
}

// ============================================================================
// Public entry points : emit2AddrConvert + emitSlotNormalize.
// ============================================================================
//
// Two passes share the per-instruction switch shape but each only handles
// its own concern. The cost of walking the IR twice is small (each visit
// is cache-warm from the previous one) and the separation makes "what
// transform am I looking at" obvious.

void emit2AddrConvert(Function& func) {
    InstrVec prefix_buf;
    InstrVec suffix_buf;

    for (auto& block : func.blocks) {
        if (!block) continue;
        auto& instrs = block->instructions;

        // We may insert prefix/suffix instructions around each existing
        // instr ; build the new vector in a single pass.
        InstrVec out;
        out.reserve(instrs.size());

        for (auto& instr : instrs) {
            prefix_buf.clear();
            suffix_buf.clear();
            Op op = instr.op;

            // Drop pre-existing reg-reg self-moves (rd==rs1). These arrive from
            // biased coalescing / two-address affinity; the synth MOVs this pass
            // inserts below are by construction rd!=rs1, so this never touches
            // them.
            if (is_self_reg_move(instr)) continue;

            // A gather merges into rd where its mask is clear, VEX and EVEX forms alike: zero
            // rd first. Under an all-ones mask that keeps it from waiting on the value rd held
            // (two gathers into one register a loop iteration otherwise chain through it, each
            // waiting for the last); under an arm's lanes (whose other lanes the arm's merge
            // discards) it makes the lanes it does not read 0 rather than whatever the register
            // held.
            if (isVecGather(op)) {
                Instruction z{Op::VPXOR_RR};
                z.rd = z.rs1 = z.rs2 = instr.rd;
                z.size = 16;
                prefix_buf.push_back(z);
            }

            switch (op) {
                // ------------------------------------------------------------
                // 3-addr -> 2-addr conversion
                // ------------------------------------------------------------
                case Op::ADD_RR:
                case Op::AND_RR:
                case Op::OR_RR:
                case Op::XOR_RR:
                case Op::IMUL_RR:
                    normalize_commutative_rr(instr, prefix_buf,
                                             /*gpr_lea_fold=*/true);
                    break;

                case Op::SUB_RR:
                    normalize_sub_rr(instr, prefix_buf, suffix_buf);
                    break;

                case Op::ADD_RI:
                case Op::SUB_RI:
                    normalize_add_sub_ri(instr, prefix_buf);
                    break;

                case Op::AND_RI:
                case Op::OR_RI:
                case Op::XOR_RI:
                case Op::ADC_RI:   // never a LEA: it reads CF; the prefix MOV leaves flags alone
                case Op::SHL_RI:
                case Op::SHR_RI:
                case Op::SAR_RI:
                case Op::ROL_RI:
                case Op::ROR_RI:
                    normalize_movfold_ri(instr, prefix_buf);
                    break;

                case Op::NEG_R:
                case Op::NOT_R:
                case Op::INC_R:
                case Op::DEC_R:
                case Op::BSWAP_R:
                    normalize_unary_r(instr, prefix_buf);
                    break;

                // CMOVcc family : 3-addr `rd = cond ? rs2 : rs1` (rs1 = OLD rd,
                // rs2 = true-path source) -> 2-addr `cmov rd, rs1'` where rs1'
                // is the new source. See normalize_cmovcc_rr for the details.
                PHORM_CASES_CMOVCC_RR:
                    normalize_cmovcc_rr(instr, prefix_buf);
                    break;

                case Op::SHL_RR:
                case Op::SHR_RR:
                case Op::SAR_RR:
                case Op::ROL_RR:
                case Op::ROR_RR:
                    normalize_var_shift(instr, prefix_buf, suffix_buf);
                    break;

                // ------------------------------------------------------------
                // Memory ops
                // ------------------------------------------------------------
                case Op::ADD_RM:
                case Op::SUB_RM:
                case Op::IMUL_RM:
                case Op::AND_RM:
                case Op::OR_RM:
                case Op::XOR_RM:
                    normalize_arith_rm(instr, prefix_buf);
                    break;

                // ------------------------------------------------------------
                // SSE arithmetic
                // ------------------------------------------------------------
                case Op::ADDSD_RR:
                case Op::ADDSS_RR:
                case Op::MULSD_RR:
                case Op::MULSS_RR:
                // SSE bitwise-mask family (M7 part 3) : same 3-addr commutative
                // shape ; consumed by abs / negate / copysign intrinsic
                // lowerings in genIntrinsic. Without normalization the
                // encoder sees rs2=NO_REG on my rd==rs1 emissions and the
                // regalloc side coalesced rd with the mask XMM -> `xorpd
                // xmm0, xmm0` (self-XOR = 0), which was the negate miscompile.
                case Op::ANDPD_RR:
                case Op::ORPD_RR:
                case Op::XORPD_RR:
                case Op::ANDPS_RR:
                case Op::ORPS_RR:
                case Op::PXOR_RR:
                case Op::PAND_RR:
                case Op::POR_RR:
                    normalize_commutative_rr(instr, prefix_buf,
                                             /*gpr_lea_fold=*/false);
                    break;

                case Op::FMA_SD_RRR:
                case Op::FMA_SS_RRR:
                case Op::FMS_SD_RRR:
                case Op::FMS_SS_RRR:
                case Op::FMA_PD_RRR:
                case Op::FMA_PS_RRR:
                case Op::FMS_PD_RRR:
                case Op::FMS_PS_RRR:
                case Op::FNMA_SD_RRR:
                case Op::FNMA_SS_RRR:
                case Op::FNMA_PD_RRR:
                case Op::FNMA_PS_RRR:
                    if (!fold_fma_load(instr, out, prefix_buf)) normalize_fma_pseudo(instr, prefix_buf);
                    break;
                case Op::PERMT2_PD_RRR:
                case Op::PERMT2_PS_RRR:
                    normalize_permt2_pseudo(instr, prefix_buf);
                    break;
                case Op::FMA_SD_RCA:
                case Op::FMA_SS_RCA:
                case Op::FMA_PD_RCA:
                case Op::FMA_PS_RCA:
                case Op::FMA_SD_RCM:
                case Op::FMA_SS_RCM:
                case Op::FMA_PD_RCM:
                case Op::FMA_PS_RCM:
                    normalize_fma_const_pseudo(instr, prefix_buf);
                    break;

                case Op::SUBSD_RR:
                case Op::SUBSS_RR:
                case Op::DIVSD_RR:
                case Op::DIVSS_RR:
                // MAX/MIN : NaN-order-sensitive (returns SECOND operand on
                // NaN input to EITHER slot), so use the non-commutative
                // normalizer -- commuting would flip the NaN semantics.
                // Consumed by clamp() lowering in genIntrinsic.
                case Op::MAXSD_RR:
                case Op::MINSD_RR:
                case Op::MAXSS_RR:
                case Op::MINSS_RR:
                    normalize_noncomm_sse_rr(instr, prefix_buf);
                    break;

                case Op::ADDSD_RM:
                case Op::SUBSD_RM:
                case Op::MULSD_RM:
                case Op::DIVSD_RM:
                case Op::ADDSS_RM:
                case Op::SUBSS_RM:
                case Op::MULSS_RM:
                case Op::DIVSS_RM:
                // Load-fused general-memory form : same dst<-first-src MOVSD
                // prefix; the base/index (rs2/rs3) operands are left intact for
                // the SSE_RM_MEM encoder.
                case Op::ADDSD_RM_MEM:
                case Op::SUBSD_RM_MEM:
                case Op::MULSD_RM_MEM:
                case Op::DIVSD_RM_MEM:
                // Single-precision siblings, identical 3-addr shape.
                case Op::ADDSS_RM_MEM:
                case Op::SUBSS_RM_MEM:
                case Op::MULSS_RM_MEM:
                case Op::DIVSS_RM_MEM:
                    normalize_sse_arith_rm(instr, prefix_buf);
                    break;

                // ------------------------------------------------------------
                // Everything else : passed through unchanged. This includes
                //   pseudo-ops (NOP / PHI / SPILL / RELOAD / ... ),
                //   MOV_RR / MOV_RI / MOV_RM / MOV_MR,
                //   LEA_R, POP_R, X86_RET, X86_J{cc} / X86_JMP,
                //   GLOBAL_ADDR / RODATA_ADDR,
                //   SSE memory MR (MOVSD_MR / MOVSS_MR),
                //   AVX 2-op and 3-op forms,
                //   CVT* / MOVQ / MOVX_RR,
                //   CALL / CALL_INDIRECT / DROP / CORO_YIELD / FUNC_ADDR,
                //   IDIV/IMOD/UDIV/UMOD (super-instructions),
                //   ENTER_FRAME / LEAVE_FRAME (only present when JIT was
                //     disabled at peephole time -- shouldn't occur for the
                //     JIT compile path but harmless if they do).
                // The downstream byte emitter handles these directly.
                default:
                    // A merge-masked op keeps rs1 in the lanes it skips, the hardware rd's: rd takes
                    // rs1 first (the allocator keeps rd off rs2). Zeroing (every masked load is), a
                    // store (rd its base: it writes only the mask's lanes of memory, no register), and
                    // an op reading rd (its own pass-through) need nothing.
                    if (InstrAccess::isMergeMasked(instr) && instr.rd != instr.rs1 &&
                        opshape::operandShape(op).rd.role == opshape::Role::Def &&
                        opshape::fixedRs1Class(op) == opshape::Cls::Xmm) {
                        if (instr.rd == instr.rs2)
                            throw std::logic_error("emit2AddrConvert: a merge-masked op with rd == rs2 != rs1: " +
                                                   renderInstr(instr));
                        prefix_buf.push_back(make_vex_mov_for_fma(instr.rd, instr.rs1, instr.size));
                    }
                    break;
            }

            for (auto& p : prefix_buf) out.push_back(p);
            out.push_back(instr);
            for (auto& s : suffix_buf) out.push_back(s);
        }

        instrs = std::move(out);
    }
}

void normalize_reg_slots(Instruction& instr) {
    switch (instr.op) {
        case Op::PUSH_R:
            normalize_push_r(instr);
            break;
        case Op::CMP_RR:
        case Op::TEST_RR:
        case Op::BT_RR:
        case Op::UCOMISD_RR:
        case Op::UCOMISS_RR:
        case Op::VUCOMISD_RR:
        case Op::VUCOMISS_RR:
        case Op::VPTEST_RR:
        case Op::KORTESTB_KK:
        case Op::KORTESTW_KK:
            // Compare-style ops : Phorm IR uses rs1 + rs2 (rd unused).
            // Dispatcher's RR path reads rd + rs1. Shift the operands :
            // rd <- rs1, rs1 <- rs2.
            normalize_cmp_test_rr(instr);
            break;
        case Op::CMP_RI:
        case Op::TEST_RI:
            normalize_cmp_test_ri(instr);
            break;
        default:
            break;
    }
}

void emitSlotNormalize(Function& func) {
    // Slot-only ops mutate `instr` in place without prefix/suffix inserts,
    // so this pass is a simple per-instruction visit -- no temp `out`
    // vector needed.
    for (auto& block : func.blocks) {
        if (!block) continue;
        for (auto& instr : block->instructions) {
            normalize_reg_slots(instr);
            switch (instr.op) {
                case Op::CMP_RM:
                case Op::TEST_RM:
                    normalize_cmp_test_rm(instr);
                    break;
                // BT_MR needs no normalize : it's store-shaped
                // (MemBasePos::Rd), so IRGen already places base=rd,
                // bit-index=rs1 in dispatcher form.
                default:
                    break;
            }
        }
    }
}

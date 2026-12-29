#include <inphorm/instr_format.h>

#include <inphorm/encode_dispatch.h>    // row_for(), vecLengthBytes()
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

namespace inphorm {

// Sized, lowercase x86 GPR names (asm-listing convention). Physregs 0-15;
// virtuals (>=16) render as vN so a pre-regalloc dump is still readable.
const char* g64(unsigned r) { static const char* n[] = {
    "rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"};
    return r < 16 ? n[r] : "r?"; }
const char* g32(unsigned r) { static const char* n[] = {
    "eax","ecx","edx","ebx","esp","ebp","esi","edi","r8d","r9d","r10d","r11d","r12d","r13d","r14d","r15d"};
    return r < 16 ? n[r] : "r?d"; }
const char* g16(unsigned r) { static const char* n[] = {
    "ax","cx","dx","bx","sp","bp","si","di","r8w","r9w","r10w","r11w","r12w","r13w","r14w","r15w"};
    return r < 16 ? n[r] : "r?w"; }
const char* g8(unsigned r) { static const char* n[] = {
    "al","cl","dl","bl","spl","bpl","sil","dil","r8b","r9b","r10b","r11b","r12b","r13b","r14b","r15b"};
    return r < 16 ? n[r] : "r?b"; }

// Vector register name at `bytes` of width: zmm (64), ymm (32), xmm (16).
// Virtuals stay width-agnostic (`xN`) -- a pre-regalloc dump can't know the
// physical width yet.
std::string xname(VReg r, uint32_t bytes) {
    if (r == NO_REG) return "<none>";
    char b[16];
    if (x64::isVirtualReg(r)) std::snprintf(b, sizeof b, "x%u", r.num());
    else std::snprintf(b, sizeof b, "%s%u", bytes == 64 ? "zmm" : bytes == 32 ? "ymm" : "xmm",
                       static_cast<unsigned>(hwIndex(r)));
    return b;
}
// Opmask register name: k0..k7, a virtual one `kvN`.
std::string kname(VReg r) {
    if (r == NO_REG) return "<none>";
    char b[16];
    if (x64::isVirtualReg(r)) std::snprintf(b, sizeof b, "kv%u", r.num());
    else std::snprintf(b, sizeof b, "k%u", static_cast<unsigned>(hwIndex(r)));
    return b;
}
const char* memSize(uint8_t s) {
    switch (s) { case 1: return "byte"; case 2: return "word"; case 4: return "dword"; default: return "qword"; }
}
// `[base + index*scale + disp]`, degrading to `[base + disp]` when no index.
// base/index are always GP regs regardless of the value operand's class.
// Address-register name. `g64` returns "r?" for anything not in [0,15] ; that
// hides a virtual register (pre- or mid-regalloc dump), so it gets `vN`.
std::string memRegName(VReg r) {
    if (r == NO_REG || x64::isVirtualReg(r)) { char b[16]; std::snprintf(b, sizeof b, "v%u", r.num()); return b; }
    return g64(hwIndex(r));
}
// `in`'s memory operand, with `base` / `index` already picked per the op's MemBasePos.
// Three forms have no base register and must not be confused: RIP-relative
// (`in.ripRelative`), absolute (`[disp]`), and absolute behind a segment override
// (`gs:[0x1480 + rcx*8]`, the TCB read). `indexName` names `index`: a GPR's name, or a
// vector register's for a VSIB gather.
std::string fmtMemIndexed(const EncoderInstruction& in, VReg base, VReg index, const std::string& indexName) {
    const int     scale = in.scale;
    const int64_t disp  = in.disp;
    char b[112];
    if (in.ripRelative) {
        std::snprintf(b, sizeof b, "[rip + %lld]", (long long)disp);
        return b;
    }
    const char* seg = "";
    if (in.segOverride != 0) {
        seg = (in.segOverride == 0x65) ? "gs:" : (in.segOverride == 0x64) ? "fs:" : nullptr;
        if (!seg) {
            throw std::runtime_error("formatInstr: segment override byte " +
                                     std::to_string(static_cast<unsigned>(in.segOverride)) +
                                     " is neither gs (0x65) nor fs (0x64)");
        }
    }
    if (base == NO_REG) {
        if (index != NO_REG)
            std::snprintf(b, sizeof b, "%s[%lld + %s*%d]", seg, (long long)disp,
                          indexName.c_str(), scale > 1 ? scale : 1);
        else
            std::snprintf(b, sizeof b, "%s[%lld]", seg, (long long)disp);
        return b;
    }
    const std::string baseN = memRegName(base);
    if (index != NO_REG) {
        if (scale > 1)
            std::snprintf(b, sizeof b, "%s[%s + %s*%d + %lld]", seg, baseN.c_str(), indexName.c_str(), scale,
                          (long long)disp);
        else
            std::snprintf(b, sizeof b, "%s[%s + %s + %lld]", seg, baseN.c_str(), indexName.c_str(), (long long)disp);
    } else {
        std::snprintf(b, sizeof b, "%s[%s + %lld]", seg, baseN.c_str(), (long long)disp);
    }
    return b;
}

std::string fmtMem(const EncoderInstruction& in, VReg base, VReg index) {
    return fmtMemIndexed(in, base, index, index == NO_REG ? std::string() : memRegName(index));
}

std::string immStr(int64_t v) { char b[24]; std::snprintf(b, sizeof b, "%lld", (long long)v); return b; }

// The machine form of an integer extension from a `srcSize`-byte source (MOVX_RR /
// MOVX_RM): its mnemonic and the width its destination is written at. A zero extension
// from 4 bytes is a plain 32-bit `mov` -- x86 zero-extends 32->64 on every 32-bit write --
// so it is NOT a movzx. Rendering the one shared tag `movx` for all of them would drop
// the sign.
struct ExtendForm { const char* mnemonic; uint8_t destSize; };
ExtendForm extendForm(uint8_t srcSize, bool isSigned) {
    if (!isSigned && srcSize == 4) return {"mov", 4};
    if (isSigned) return {srcSize == 4 ? "movsxd" : "movsx", 8};
    return {"movzx", 8};
}

// formatInstr's operands, derived once from the instruction, and the per-family
// renderers that read them. Each renderer returns the listing text, or nullopt when
// the op's FasmKind is not one of its own.
struct FormatInstrRun {
    const EncoderInstruction& in;
    InstrView                 view;
    const InstrDesc&          d;
    std::string               m;
    uint8_t                   sz{};
    VReg                      mbase{};
    VReg                      midx{};
    uint32_t                  vecBytes{};

    FormatInstrRun(const EncoderInstruction& in_, InstrView view_);

    std::string two(const std::string& a, const std::string& b) const;
    std::string one(const std::string& a) const;

    std::optional<std::string> gprOps();
    std::optional<std::string> vecAlu();
    std::optional<std::string> vecConv();
    std::optional<std::string> memOps();
    std::optional<std::string> gprMisc();
    std::optional<std::string> vecMisc();
    // `s` with a masked op's `{kN}` / `{kN}{z}` after its first operand (the destination
    // register, or a store's memory operand), as Intel syntax writes it.
    std::string withMask(const std::string& s) const;
};

// Sized, lowercase x86 GPR name (rax..r15 / eax.. / ax.. / al..), the asm-
// listing convention formatInstr renders with. Exported (not anon-namespace)
// so runtime-op listing renderers in transphorm render registers identically
// to the machine-op lines they sit beside. A virtual (>=16) shows as vN, so a
// regalloc gap is visible instead of masquerading as a low physical reg.
std::string gname(VReg r, uint8_t sz) {
    if (r == NO_REG) return "<none>";
    if (x64::isVirtualReg(r)) { char b[16]; std::snprintf(b, sizeof b, "v%u", r.num()); return b; }
    const uint32_t n = hwIndex(r);
    switch (sz ? sz : 8) { case 1: return g8(n); case 2: return g16(n); case 4: return g32(n); default: return g64(n); }
}

std::string FormatInstrRun::two(const std::string& a, const std::string& b) const { return m + " " + a + ", " + b; }
std::string FormatInstrRun::one(const std::string& a) const { return m + " " + a; }

FormatInstrRun::FormatInstrRun(const EncoderInstruction& in_, InstrView view_)
    : in(in_), view(view_), d(desc(in_.op)) {
    // An EVEX encoding of an op whose EVEX form has its own name (`vpandq`) lists under it, so
    // the line assembles back to the bytes written.
    const char*      raw = d.evex_mnemonic && needsEvex(in) ? d.evex_mnemonic
                         : d.fasm_mnemonic                  ? d.fasm_mnemonic
                                                            : opToString(in.op);
    m  = raw ? raw : "?";
    sz = in.size ? in.size : 8;

    // Memory base/index, metadata-driven (mem_base_pos): Rs1 for loads/LEA,
    // Rd for stores, Rs2 for the load-fused ARITH_RM / _RM_MEM forms. The index
    // is the next operand slot after the base. One uniform rule for every
    // memory op -- no per-kind base guessing. The rule is mem_access.h's, the
    // one the encoder and every pass read.
    mbase = memBaseReg(d.mem_base_pos, in);
    midx  = memIndexReg(d.mem_base_pos, in);

    // Vector operand width: the encoder's length, so the listing never disagrees with the bytes.
    vecBytes = vecLengthBytes(row_for(in), in);
}

std::optional<std::string> FormatInstrRun::gprOps() {
    using FK = InstrDesc::FasmKind;
    switch (d.fasm_kind) {
        case FK::RR_SINGLE:
        case FK::RR_BY_SIZE:
        case FK::IMUL_RR_2OP:
            // CMP/TEST are is_no_def (no rd in the 3-address IR). The compared
            // operands sit in DIFFERENT slots depending on the layer:
            //   pre-emit_prepare  : rs1, rs2 (the SSA IR shape; rd unused).
            //   post-emit_prepare : rd, rs1 (normalize_cmp_test_rr moved
            //                       rs1->rd, rs2->rs1, cleared rs2 -- the
            //                       dispatcher's `cmp rd, rs1` convention).
            // The asm dump renders the post form; the unit tests the pre form.
            // rd presence disambiguates (pre leaves rd == NO_REG).
            if (d.is_no_def)
                return (in.rd != NO_REG) ? two(gname(in.rd, sz), gname(in.rs1, sz))
                                         : two(gname(in.rs1, sz), gname(in.rs2, sz));
            // Def-producing 2-address machine form `OP rd, src`: rd is the dest AND
            // one source; src (the ModR/M r/m) is the OTHER source. Render whichever
            // source is NOT rd. The colorer coalesces rd onto one source:
            //   rd==rs1 (the usual case -- e.g. imul rd=rs1=i, rs2=n): src is rs2.
            //            Rendering rs1 here would collapse to `imul ecx, ecx` and
            //            drop the real multiplier n.
            //   rd==rs2 (a commutative op coalesced onto rs2 -- e.g. `add rax, rcx`
            //            with rd=rs2=rax): src is rs1.
            //   rs2==NO_REG (a pure register copy / genuine 2-address): src is rs1.
            {
                VReg src = (in.rs2 == NO_REG || in.rd == in.rs2) ? in.rs1 : in.rs2;
                return two(gname(in.rd, sz), gname(src, sz));
            }

        case FK::RI_BY_SIZE:
        case FK::RI_BY_SIZE_GROUP1:
        case FK::MOV_RI_REG_IMM:
        case FK::MOV_RI_REG_IMM_WITH_IMM32SX:
        case FK::SHIFT_BY_SIZE_IMM:
            // CMP_RI/TEST_RI are is_no_def. Like the RR case, the operand slot
            // differs by layer: pre-emit_prepare it's rs1+imm; post (normalize_
            // cmp_test_ri moved rs1->rd) it's rd+imm. Disambiguate by rd.
            if (d.is_no_def)
                return (in.rd != NO_REG) ? two(gname(in.rd, sz), immStr(in.imm))
                                         : two(gname(in.rs1, sz), immStr(in.imm));
            // A DEFINING RI op is 3-address before emit_prepare folds it
            // (`rd = rs1 OP imm`), and rendering only `rd, imm` HIDES rs1 --
            // so a dump of the SSA form reads as two-address and looks like
            // rd is both source and destination: `add v96, 1` would be
            // indistinguishable from `add v96, v95, 1`, which is the difference
            // between correct code and reading an uninitialised register. Show
            // the third operand whenever it is present and distinct.
            if (in.rs1 != NO_REG && in.rs1 != in.rd)
                return m + " " + gname(in.rd, sz) + ", " + gname(in.rs1, sz)
                         + ", " + immStr(in.imm);
            return two(gname(in.rd, sz), immStr(in.imm));

        case FK::IMUL_RI_3OP:
            return m + " " + gname(in.rd, sz) + ", " + gname(in.rs1, sz) + ", " + immStr(in.imm);

        case FK::BMI_RR_F3_64:
        case FK::XCHG_RR_64:
            // `<mn> rd, rs1` 64-bit GPR/GPR. Distinct from RR_SINGLE :
            // BMI ops are NOT 2-address (rd is a pure destination, not RMW),
            // so we render rs1 directly without the rd-coalesce dance that
            // RR_SINGLE does to find the "real" non-rd source.
            return two(gname(in.rd, 8), gname(in.rs1, 8));

        case FK::SHIFT_BY_SIZE:
            return two(gname(in.rd, sz), "cl");

        case FK::UNARY_BY_SIZE:
        case FK::PUSH_POP_R:
        case FK::INDIRECT_BR_R: {
            // One register operand, but its slot varies: POP/NEG/NOT/INC/DEC
            // write rd; PUSH/CALL_R read rs1 (no def). Render whichever is set.
            VReg r = (in.rd != NO_REG) ? in.rd : in.rs1;
            return one(gname(r, sz));
        }

        case FK::SETCC: {
            // SETcc encodes a BYTE register: always the byte name the encoding
            // sees -- never gname(rd, in.size) (`sete rdi`), which would hide
            // the Force-REX dependency (a listing saying `sete dil` over bytes
            // that say `sete bh`). The zero-extend SETCC_ZEXT appends is its
            // own record and its own listing line.
            if (d.self_emit_kind != SelfEmitKind::SETCC_ZEXT && in.size != 1) {
                throw std::runtime_error(
                    std::string("formatInstr: SETCC op ") +
                    (opToString(in.op) ? opToString(in.op) : "?") +
                    " size=" + std::to_string(static_cast<unsigned>(in.size)) +
                    " is not SETCC_ZEXT -- refusing non-byte listing");
            }
            return one(gname(in.rd, 1));
        }

        case FK::RET_TRIVIAL:    // also the fences -- mnemonic only, no operands
        case FK::JCC_REL32:      // target appended by the caller
        case FK::JMP_REL32:
        case FK::CALL_REL32:
            return m;

        default:
            break;
    }
    return std::nullopt;
}

std::optional<std::string> FormatInstrRun::vecAlu() {
    using FK = InstrDesc::FasmKind;
    switch (d.fasm_kind) {
        case FK::SSE_SD_RR:
        case FK::SSE_SS_RR:
        case FK::SSE_PD_RR:
        case FK::SSE_NP_RR:
        case FK::CVT_FP_FP:
        case FK::AVX_2OP_RR:
        case FK::AVX_2OP_RR_XMM:
            // NO_DEF flag-only comparisons (UCOMISD / UCOMISS / VUCOMISD ...)
            // define no register, so their two compared regs sit in rs1/rs2
            // pre-emit_prepare and shift to rd/rs1 after the normalize pass
            // moves rs1->rd. Rendering the plain (rd, rs1) pair would
            // print `ucomisd <none>, xmm0` -- a missing first operand AND a
            // silently dropped rs2. Same convention as the CMP_RM / TEST_RM
            // case below: take whichever slots are populated.
            if (d.is_no_def) {
                VReg lhs = (in.rd != NO_REG) ? in.rd : in.rs1;
                VReg rhs = (in.rd != NO_REG) ? in.rs1 : in.rs2;
                return two(xname(lhs, vecBytes), xname(rhs, vecBytes));
            }
            // A pure copy (MOVSS / MOVSD / MOVAPD reg-reg) has no rs2, and
            // its source really is rs1.
            if (in.rs2 == NO_REG)
                return two(xname(in.rd, vecBytes), xname(in.rs1, vecBytes));
            // Arithmetic is 3-address in the IR (rd = rs1 <op> rs2) against a
            // 2-address machine form that requires rd == rs1, so the operand
            // the listing must show is rs2. Printing rs1 would render
            // `xmm5 = xmm5 - xmm4` as `subss xmm5, xmm5` once emit_prepare
            // has normalized rs1 into rd, dropping the only real source. Before that pass
            // rs1 is still distinct from rd; show all three rather than
            // pretending the instruction is already in machine shape.
            if (in.rs1 != NO_REG && in.rs1 != in.rd)
                return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes)
                         + ", " + xname(in.rs2, vecBytes);
            return two(xname(in.rd, vecBytes), xname(in.rs2, vecBytes));

        case FK::AVX_3OP_RR:
        case FK::EVEX_3OP_RR:
            return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes) + ", " + xname(in.rs2, vecBytes);

        // VEX-encoded 3-operand scalar SSE / FMA with a memory source :
        // `v<op>sd xd, xs1, [rs2+rs3*sc+disp]`. Used by VFMADD213/231
        // SS/SD_RM_MEM and by the VEX 3-op scalar arith family
        // VMULSD_RM_MEM etc. (VEX peephole).
        case FK::AVX_SCALAR_3OP_RM_MEM:
            return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes) + ", " +
                   fmtMem(in, mbase, midx);

        // AVX2 packed 256-bit compare/logic with a memory source :
        // `vpcmpeqb ymm, ymm, [rs2+rs3*sc+disp]`. Same listing shape as the
        // scalar RM_MEM form (both already print ymm names) -- the width
        // difference lives only in the encoded VEX.L, not the listing.
        case FK::AVX_PACKED_3OP_RM_MEM: case FK::AVX_PACKED_3OP_RM_MEM_YMM:
            return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes) + ", " +
                   fmtMem(in, mbase, midx);
        // A compare into k with a memory source: the k, the register operand, the memory, imm8.
        case FK::EVEX_CMP_K_RMI:
            return m + " " + kname(in.rd) + ", " + xname(in.rs1, vecBytes) + ", " + fmtMem(in, mbase, midx) + ", " +
                   immStr(in.imm);

        // movd / movq move a GPR of the OP's width -- 4 and 8 -- whatever the IR size
        // says; the encoded register must be the one printed.
        case FK::XMM_FROM_GPR:
            return two(xname(in.rd, vecBytes),
                       gname(in.rs1, in.op == Op::MOVD_XR ? 4 : 8));
        case FK::GPR_FROM_XMM:
            return two(gname(in.rd, in.op == Op::MOVD_RX ? 4 : 8), xname(in.rs1, vecBytes));
        // VEX GPR->XMM (VMOVD / VMOVQ): always an xmm destination.
        case FK::AVX_XMM_FROM_GPR:
            return two(xname(in.rd, 16), gname(in.rs1, in.op == Op::VMOVD_XR ? 4 : 8));
        // VEX XMM->GPR (VMOVD / VMOVQ): always an xmm source.
        case FK::AVX_GPR_FROM_XMM:
            return two(gname(in.rd, in.op == Op::VMOVD_RX ? 4 : 8), xname(in.rs1, 16));
        // The opmask moves (KMOVQ): a k register and a 64-bit GPR, or two k registers.
        case FK::KMASK_FROM_GPR:
            return two(kname(in.rd), gname(in.rs1, 8));
        case FK::GPR_FROM_KMASK:
            return two(gname(in.rd, 8), kname(in.rs1));
        case FK::KMASK_RR:
            return two(kname(in.rd), kname(in.rs1));
        case FK::KMASK_TEST_RR:   // no destination: the pair in rs1 / rs2, or rd / rs1 once normalized
            return in.rd != NO_REG ? two(kname(in.rd), kname(in.rs1)) : two(kname(in.rs1), kname(in.rs2));
        case FK::KMASK_3OP:
            return m + " " + kname(in.rd) + ", " + kname(in.rs1) + ", " + kname(in.rs2);
        case FK::KMASK_RRI:
            return m + " " + kname(in.rd) + ", " + kname(in.rs1) + ", " + immStr(in.imm);
        case FK::EVEX_CMP_K_RRI:
            return m + " " + kname(in.rd) + ", " + xname(in.rs1, vecBytes) + ", " + xname(in.rs2, vecBytes) + ", " +
                   immStr(in.imm);
        case FK::EVEX_VEC_FROM_K:
            return two(xname(in.rd, vecBytes), kname(in.rs1));
        case FK::EVEX_COMPRESS_RR:
            return two(xname(in.rd, vecBytes), xname(in.rs1, vecBytes));
        case FK::KMASK_MEM_LOAD:
            return two(kname(in.rd), fmtMem(in, mbase, midx));
        case FK::KMASK_MEM_STORE:
            return two(fmtMem(in, mbase, midx), kname(in.rs1));
        // VEX scalar converts: always xmm, the GPR at the row's width.
        case FK::AVX_CVT_TO_FP:
        case FK::AVX_CVT_TO_FP_R32:
            return m + " " + xname(in.rd, 16) + ", " + xname(in.rs1, 16) + ", " +
                   gname(in.rs2, d.fasm_kind == FK::AVX_CVT_TO_FP ? 8 : 4);
        case FK::AVX_CVT_FROM_FP:
            return two(gname(in.rd, 8), xname(in.rs1, 16));
        case FK::AVX_CVT_FROM_FP_R32:
            return two(gname(in.rd, 4), xname(in.rs1, 16));
        case FK::AVX_CVT_FROM_FP_MEM:
            return two(gname(in.rd, 8), std::string(memSize(8)) + " " + fmtMem(in, mbase, midx));
        // VSHUFPS: 3-op plus imm8.
        case FK::AVX_3OP_RRI:
        case FK::EVEX_3OP_RRI:
            return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes) + ", " +
                   xname(in.rs2, vecBytes) + ", " + immStr(in.imm);
        // VINSERTF128: ymm destination and source, the xmm half inserted, imm8.
        case FK::AVX_INSERT_RRI:
            return m + " " + xname(in.rd, 32) + ", " + xname(in.rs1, 32) + ", " +
                   xname(in.rs2, 16) + ", " + immStr(in.imm);
        // VCMPSD / VCMPSS: the scalar twin, always xmm.
        case FK::AVX_SCALAR_3OP_RRI:
            return m + " " + xname(in.rd, 16) + ", " + xname(in.rs1, 16) + ", " +
                   xname(in.rs2, 16) + ", " + immStr(in.imm);
        // VEXTRACTF128: xmm destination, ymm source, imm8.
        case FK::AVX_EXTRACT_RRI:
            return m + " " + xname(in.rd, 16) + ", " + xname(in.rs1, 32) + ", " + immStr(in.imm);
        // VEXTRACTI64X4 / F64X4: ymm destination, zmm source, imm8.
        case FK::EVEX_EXTRACT_256_RRI:
            return m + " " + xname(in.rd, 32) + ", " + xname(in.rs1, 64) + ", " + immStr(in.imm);
        // VINSERTF64X4: zmm destination and source, the ymm half inserted, imm8.
        case FK::EVEX_INSERT_256_RRI:
            return m + " " + xname(in.rd, 64) + ", " + xname(in.rs1, 64) + ", " + xname(in.rs2, 32) + ", " +
                   immStr(in.imm);
        // VEXTRACTF32X4: xmm destination, zmm source, imm8.
        case FK::EVEX_EXTRACT_128_RRI:
            return m + " " + xname(in.rd, 16) + ", " + xname(in.rs1, 64) + ", " + immStr(in.imm);
        // VINSERTF32X4: zmm destination and source, the xmm lane inserted, imm8.
        case FK::EVEX_INSERT_128_RRI:
            return m + " " + xname(in.rd, 64) + ", " + xname(in.rs1, 64) + ", " + xname(in.rs2, 16) + ", " +
                   immStr(in.imm);
        // VPEXTRQ: a GPR destination, the xmm source, imm8.
        case FK::AVX_GPR_FROM_XMM_RI:
            return m + " " + gname(in.rd, 8) + ", " + xname(in.rs1, 16) + ", " + immStr(in.imm);
        // VINSERTF128 from memory: ymm destination and source, the 16 bytes inserted, imm8.
        case FK::AVX_INSERT_RM_MEM_I:
            return m + " " + xname(in.rd, 32) + ", " + xname(in.rs1, 32) + ", " +
                   fmtMem(in, mbase, midx) + ", " + immStr(in.imm);
        // VCVTPS2PH: the dest, or the memory written, is half the source, whose width the
        // encoder's length is; imm8.
        case FK::AVX_NARROW_RRI:
            return m + " " + xname(in.rd, vecBytes / 2) + ", " + xname(in.rs1, vecBytes) + ", " + immStr(in.imm);
        case FK::AVX_NARROW_STORE_I:
            return m + " " + fmtMem(in, mbase, midx) + ", " + xname(in.rs1, vecBytes) + ", " + immStr(in.imm);
        default:
            break;
    }
    return std::nullopt;
}

std::optional<std::string> FormatInstrRun::vecConv() {
    using FK = InstrDesc::FasmKind;
    switch (d.fasm_kind) {
        case FK::CVT_TO_FP:
            return two(xname(in.rd, vecBytes), gname(in.rs1, sz));

        // cvt*2si r64: always REX.W (the r32 forms are CVT_FROM_FP_R32).
        case FK::CVT_FROM_FP:
            return two(gname(in.rd, 8), xname(in.rs1, vecBytes));

        case FK::PMOVMSKB_R:
        case FK::AVX_PMOVMSKB_YMM_R:
            // SSE PMOVMSKB / AVX2 VPMOVMSKB : mixed GPR<-XMM/YMM. Render
            // rd as a 32-bit GPR (mask fits in eax et al.) and rs1 as
            // xmm/ymm. Force size=4 since the mask is architecturally
            // 32-bit (upper bits zero-extended).
            return two(gname(in.rd, 4), xname(in.rs1, vecBytes));

        // AVX2 register-source broadcast : `<mn> ymm, xmm` -- ymm dest,
        // xmm src. VBROADCASTSS/SD, VPBROADCASTB share this shape. The
        // source is always the 128-bit form regardless of dest width.
        case FK::AVX_BROADCAST_RR:
            return two(xname(in.rd, vecBytes), xname(in.rs1, 16));

        // Widening (VCVTPS2PD, VPMOVZXDQ, ...): the source is half the dest.
        case FK::AVX_WIDEN_RR:
            return two(xname(in.rd, vecBytes), xname(in.rs1, vecBytes / 2));

        // Narrowing (VCVTPD2PS, VCVTTPD2DQ): the dest is half the source, whose width
        // the encoder's length is.
        case FK::AVX_2OP_ASYM_XMM_YMM:
            return two(xname(in.rd, vecBytes / 2), xname(in.rs1, vecBytes));

        // r32 CVT variants (`cvtsi2ss xd, r32`, `cvttss2si r32, xd`).
        // Distinct FasmKind from the r64 CVTs so the encoder emits without
        // REX.W ; the listing forces size=4 to render `eax` / `ecx` etc.
        case FK::CVT_TO_FP_R32:
            return two(xname(in.rd, vecBytes), gname(in.rs1, 4));
        case FK::CVT_FROM_FP_R32:
            return two(gname(in.rd, 4), xname(in.rs1, vecBytes));

        default:
            break;
    }
    return std::nullopt;
}

std::optional<std::string> FormatInstrRun::memOps() {
    using FK = InstrDesc::FasmKind;
    switch (d.fasm_kind) {
        case FK::MEM_LOAD_BY_SIZE:
        case FK::MEM_LOAD_BY_SIZE_NO_BYTE: {
            std::string mem = fmtMem(in, mbase, midx);
            // Load-fused ARITH_RM (base in Rs2) is 3-operand: rd = rs1 OP [mem].
            if (d.mem_base_pos == MemBasePos::Rs2) {
                // NO_DEF flag-only writers (CMP_RM / TEST_RM) carry the
                // surviving reg in rs1 (pre-emit_prepare) or in rd (post,
                // where the normalize pass moved rs1->rd and cleared rs2
                // -- same convention as the RR_SINGLE case above). Choose
                // whichever slot is populated so the listing doesn't
                // leak `<none>` for the post-normalize form.
                if (d.is_no_def) {
                    VReg src = (in.rd != NO_REG) ? in.rd : in.rs1;
                    return two(gname(src, sz), std::string(memSize(sz)) + " " + mem);
                }
                // The encoder writes the 2-address `op rd, [mem]` (emit_prepare put rs1
                // into rd first); rs1 is IR meaning, not an operand of these bytes.
                if (view == InstrView::Machine)
                    return two(gname(in.rd, sz), std::string(memSize(sz)) + " " + mem);
                return m + " " + gname(in.rd, sz) + ", " + gname(in.rs1, sz) + ", " + mem;
            }
            if (in.op == Op::LEA_R) return two(gname(in.rd, sz), mem);  // LEA : dest reg name follows in.size (32-bit LEA drops REX.W)
            return two(gname(in.rd, sz), std::string(memSize(sz)) + " " + mem);
        }

        case FK::MEM_LOAD_EXTEND: {
            // MOVX_RM : the extending memory load. Unlike plain MOV_RM (which
            // partial-writes the sized dest), this movzx/movsx/movsxd's the
            // sized memory operand into the FULL 64-bit dest. Render the honest
            // machine mnemonic (from size + FLAG_SIGNED) with a width-8 dest and
            // the sized memory source -- so a dump reads `movzx rax, byte [mem]`,
            // never conflated with plain MOV_RM's `mov al, [mem]`. The row's
            // "movx" is a tag ; the listing mnemonic is computed here, mirroring
            // how MOVX_RR_SIGNED renders a full-width dest.
            const ExtendForm f = extendForm(sz, (in.flags & FLAG_SIGNED) != 0);
            return std::string(f.mnemonic) + " " + gname(in.rd, f.destSize) + ", "
                 + std::string(memSize(sz)) + " " + fmtMem(in, mbase, midx);
        }

        case FK::MEM_STORE_BY_SIZE: {
            // An atomic RMW's 0xF0 prefix comes from FLAG_LOCK: it is part of the instruction.
            const std::string text =
                two(std::string(memSize(sz)) + " " + fmtMem(in, mbase, midx),
                    gname(in.rs1, sz));
            return in.hasFlag(FLAG_LOCK) ? "lock " + text : text;
        }

        case FK::MI_BY_SIZE:
        case FK::MI_BY_SIZE_GROUP1:
            // MOV_MI / CMP_MI : `<mn> <size> [base + idx*scale + disp], imm`.
            // Store-shaped (MemBasePos::Rd), and there is NO register source at
            // all -- rs1 stays NO_REG, which is exactly what distinguishes this
            // shape from the _MR family.
            return two(std::string(memSize(sz)) + " " + fmtMem(in, mbase, midx),
                       immStr(in.imm));

        case FK::MEM_STORE_BY_SIZE_NO_BYTE:
            // BT_MR : `bt <size> [base], reg`. Store-shaped (MemBasePos::Rd) :
            // mbase = rd (the bit-string base), rs1 = the bit-index reg --
            // same operand layout as MEM_STORE_BY_SIZE above, minus the byte
            // form.
            return two(std::string(memSize(sz)) + " " + fmtMem(in, mbase, midx),
                       gname(in.rs1, sz));

        case FK::SSE_SD_MEM_LOAD:
        case FK::SSE_SS_MEM_LOAD:
        case FK::SSE_PD_MEM_LOAD:
        case FK::SSE_NP_MEM_LOAD:
        case FK::AVX_MEM_LOAD:
        case FK::AVX_SCALAR_MEM_LOAD:
            // Covers both plain SSE loads (base Rs1) and the load-fused _RM_MEM
            // accumulator form (base Rs2) -- mem_base_pos handles the difference.
            return two(xname(in.rd, vecBytes), fmtMem(in, mbase, midx));

        case FK::SSE_SD_MEM_STORE:
        case FK::SSE_SS_MEM_STORE:
        case FK::SSE_PD_MEM_STORE:
        case FK::SSE_NP_MEM_STORE:
        case FK::AVX_MEM_STORE:
        case FK::AVX_SCALAR_MEM_STORE:
            return two(fmtMem(in, mbase, midx), xname(in.rs1, vecBytes));

        case FK::AVX_MASK_MEM_STORE:
            return two(fmtMem(in, mbase, midx), xname(in.rs3, vecBytes)) + ", " + xname(in.rs1, vecBytes);

        case FK::MEM_ONLY_FIXED_DIGIT:
            return one(fmtMem(in, mbase, midx));

        default:
            break;
    }
    return std::nullopt;
}

std::optional<std::string> FormatInstrRun::gprMisc() {
    using FK = InstrDesc::FasmKind;
    switch (d.fasm_kind) {
        case FK::MOVX_RR_SIGNED: {
            // mov/movzx/movsx/movsxd rd, rs1<src-size> (extend rs1 into rd).
            const ExtendForm f = extendForm(sz, (in.flags & FLAG_SIGNED) != 0);
            return std::string(f.mnemonic) + " " + gname(in.rd, f.destSize) + ", " + gname(in.rs1, sz);
        }

        case FK::CMOVCC_RR:
            // `cmovcc rd, rs1` -- 2-address post-emit_prepare (normalize_cmovcc_rr
            // collapses the 3-address IR shape by either MOV-prefixing when
            // rd != rs1 or condition-flipping in the rd == rs2 conflict). Always
            // render as the 2-op form ; the size defaults to 8 for the standard
            // 64-bit CMOVcc encoding.
            return two(gname(in.rd, sz ? sz : 8), gname(in.rs1, sz ? sz : 8));

        case FK::BSWAP_R64:
            // `bswap rd` -- 2-address RMW; rd is read and written. The 3-address
            // SSA shape `BSWAP_R rd, rs1` collapses to `bswap rd` at emit
            // (emit_prepare prefixes a `mov rd, rs1` when rd != rs1). Render
            // the mnemonic + destination reg only.
            return one(gname(in.rd, sz ? sz : 4));

        // BMI1/2 VEX 3-op GPR `<mn> rd, rs1, rs2` : ANDN / PEXT / PDEP /
        // SHLX / SHRX / SARX. Pure destination (not RMW). Width follows in.size,
        // as the encoded VEX.W does (Vex::kWFromSize).
        case FK::BMI_VEX_3OP_RR: {
            const uint8_t w = (sz == 4) ? 4 : 8;
            return m + " " + gname(in.rd, w) + ", " + gname(in.rs1, w) + ", " + gname(in.rs2, w);
        }

        // BMI1 VEX 2-op GPR `<mn> rd, rs1` : BLSR. Pure dest (rd = vvvv),
        // src in rs1 (r/m). Width follows in.size, as the encoded VEX.W does.
        case FK::BMI_VEX_2OP_DIGIT_RR: {
            const uint8_t w = (sz == 4) ? 4 : 8;
            return m + " " + gname(in.rd, w) + ", " + gname(in.rs1, w);
        }

        default:
            break;
    }
    return std::nullopt;
}

std::optional<std::string> FormatInstrRun::vecMisc() {
    using FK = InstrDesc::FasmKind;
    switch (d.fasm_kind) {
        // SSE2 imm8 shift, 2-operand RMW `<mn> xd, imm8` : PSLLDQ / PSRLDQ /
        // PSLLW/D/Q / PSRLW/D/Q / PSRAW/D.
        case FK::SSE_SHIFT_IMM_RI:
            return two(xname(in.rd, vecBytes), immStr(in.imm));

        // 3-operand reg/reg/imm8 : PALIGNR, PSHUFD (PSHUFLW/HW share PSHUFD_RI),
        // VROUNDPS/PD (AVX_2OP_RRI) and the per-lane shifts by imm8. xname renders the width.
        case FK::PALIGNR_RI:
        case FK::PSHUFD_RI:
        case FK::AVX_2OP_RRI:
        case FK::AVX_SHIFT_IMM_RRI: case FK::EVEX_SHIFT_IMM_RRI:
            return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes) + ", " + immStr(in.imm);

        // AVX scalar 3-op RR `<mn> xmm, xmm, xmm` : VSQRTSS/SD (vvvv=rs1, rm=rs2).
        case FK::AVX_SCALAR_3OP_RR:
            return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes) + ", " + xname(in.rs2, vecBytes);

        // AVX 4-op blend `<mn> ymm, ymm, ymm, ymm` : VBLENDVPS/PD. rs3 = mask
        // (encoded in the Is4 imm nibble, but rendered as the 4th register).
        case FK::AVX_BLENDV_RR:
            return m + " " + xname(in.rd, vecBytes) + ", " + xname(in.rs1, vecBytes) + ", " +
                   xname(in.rs2, vecBytes) + ", " + xname(in.rs3, vecBytes);

        // VSIB gather `<mn> dst, [base + idx*scale + disp], mask` :
        // VPGATHERDPS/DPD. rd = dst, rs1 = mask (vvvv), base/index via mem_base_pos.
        case FK::AVX_GATHER_RM_MEM:
            // The index is as wide as the destination, but VGATHERDPD's four dword
            // offsets for four doubles fit an xmm.
            return m + " " + xname(in.rd, vecBytes) + ", " +
                   fmtMemIndexed(in, mbase, midx, xname(midx, in.op == Op::VGATHERDPD_RM ? 16 : vecBytes)) + ", " +
                   xname(in.rs1, vecBytes);
        // The EVEX gathers: the k mask follows rd (the listing's `{kN}`); VGATHERDPD's index is
        // half the width.
        case FK::EVEX_GATHER: case FK::EVEX_GATHER_HALF_INDEX:
            return m + " " + xname(in.rd, vecBytes) + ", " +
                   fmtMemIndexed(in, mbase, midx,
                                 xname(midx, d.fasm_kind == FK::EVEX_GATHER_HALF_INDEX && vecBytes > 16 ? vecBytes / 2
                                                                                                        : vecBytes));

        case FK::UNSUPPORTED:
        default:
            break;
    }
    return std::nullopt;
}

std::string FormatInstrRun::withMask(const std::string& s) const {
    if (in.mask == NO_REG && in.evexBits == 0) return s;
    if (in.mask == NO_REG)
        throw std::runtime_error("inphorm::formatInstr: EVEX operand bits without a mask: " + s);
    const std::string deco = "{" + kname(in.mask) + "}" + ((in.evexBits & kEvexZeroing) ? "{z}" : "");
    const size_t comma = s.find(',');
    return comma == std::string::npos ? s + deco : s.substr(0, comma) + deco + s.substr(comma);
}

std::string formatInstr(const EncoderInstruction& in, InstrView view) {
    FormatInstrRun run(in, view);
    const InstrDesc& d = run.d;
    if (std::optional<std::string> s = run.gprOps())   return run.withMask(*s);
    if (std::optional<std::string> s = run.vecAlu())   return run.withMask(*s);
    if (std::optional<std::string> s = run.vecConv())  return run.withMask(*s);
    if (std::optional<std::string> s = run.memOps())   return run.withMask(*s);
    if (std::optional<std::string> s = run.gprMisc())  return run.withMask(*s);
    if (std::optional<std::string> s = run.vecMisc())  return run.withMask(*s);

    // No silent best-effort: throw loudly so adding an op without a formatInstr shape fails a dump/test
    // immediately, keeping the table the single source of truth. (The listing
    // handles control-flow / calls / pseudo-markers before reaching here, so a
    // real machine op landing in this path is a genuine gap to fill.)
    throw std::runtime_error(
        std::string("inphorm::formatInstr: no listing shape for op ") +
        std::to_string(static_cast<int>(in.op)) + " (" +
        (opToString(in.op) ? opToString(in.op) : "?") + "), fasm_kind=" +
        std::to_string(static_cast<int>(d.fasm_kind)));
}

} // namespace inphorm

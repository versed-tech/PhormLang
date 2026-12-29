// ============================================================================
// prephorm — build-time encoding generator
// ============================================================================
//
// Drives FASM on representative instruction variants, infers REX /
// ModR-M rule bits by diffing the byte sequences, self-checks the
// inferred row against FASM via the dispatcher, and writes
// `inphorm/enc_table.gen.cpp`.
//
// Single source of truth for which Ops to process: kInstrTable[].
// Each row's fasm_kind field selects the inference path
// (UNSUPPORTED = skip). No separate spec table.

#include <inphorm/enc_table.h>
#include <inphorm/encode_dispatch.h>
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>
#include <inphorm/mach_buffer.h>
#include <inphorm/vreg.h>          // isVecWidth, physMask: the self-check's probe width and mask

#include <transphorm/ir_instruction.h>

#include <prephorm/emit.h>
#include <prephorm/fasm_driver.h>
#include <prephorm/infer.h>
#include <prephorm/matrix_goldens.h>
#include <prephorm/stress_check.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

const char* fasm_kind_name(InstrDesc::FasmKind k) {
    switch (k) {
        case InstrDesc::FasmKind::UNSUPPORTED:   return "UNSUPPORTED";
        case InstrDesc::FasmKind::RR_SINGLE:     return "RR_SINGLE";
        case InstrDesc::FasmKind::RR_BY_SIZE:    return "RR_BY_SIZE";
        case InstrDesc::FasmKind::RI_BY_SIZE:        return "RI_BY_SIZE";
        case InstrDesc::FasmKind::RI_BY_SIZE_GROUP1: return "RI_BY_SIZE_GROUP1";
        case InstrDesc::FasmKind::SHIFT_BY_SIZE: return "SHIFT_BY_SIZE";
        case InstrDesc::FasmKind::UNARY_BY_SIZE: return "UNARY_BY_SIZE";
        case InstrDesc::FasmKind::JCC_REL32:     return "JCC_REL32";
        case InstrDesc::FasmKind::SETCC:         return "SETCC";
        case InstrDesc::FasmKind::JMP_REL32:     return "JMP_REL32";
        case InstrDesc::FasmKind::CALL_REL32:    return "CALL_REL32";
        case InstrDesc::FasmKind::RET_TRIVIAL:   return "RET_TRIVIAL";
        case InstrDesc::FasmKind::PUSH_POP_R:    return "PUSH_POP_R";
        case InstrDesc::FasmKind::BSWAP_R64:     return "BSWAP_R64";
        case InstrDesc::FasmKind::CMOVCC_RR:     return "CMOVCC_RR";
        case InstrDesc::FasmKind::PMOVMSKB_R:    return "PMOVMSKB_R";
        case InstrDesc::FasmKind::PSHUFD_RI:     return "PSHUFD_RI";
        case InstrDesc::FasmKind::PALIGNR_RI:    return "PALIGNR_RI";
        case InstrDesc::FasmKind::SSE_SHIFT_IMM_RI: return "SSE_SHIFT_IMM_RI";
        case InstrDesc::FasmKind::BMI_VEX_3OP_RR: return "BMI_VEX_3OP_RR";
        case InstrDesc::FasmKind::BMI_VEX_2OP_DIGIT_RR: return "BMI_VEX_2OP_DIGIT_RR";
        case InstrDesc::FasmKind::INDIRECT_BR_R: return "INDIRECT_BR_R";
        case InstrDesc::FasmKind::SSE_SD_RR:     return "SSE_SD_RR";
        case InstrDesc::FasmKind::SSE_SS_RR:     return "SSE_SS_RR";
        case InstrDesc::FasmKind::BMI_RR_F3_64:  return "BMI_RR_F3_64";
        case InstrDesc::FasmKind::XCHG_RR_64:    return "XCHG_RR_64";
        case InstrDesc::FasmKind::SSE_PD_RR:     return "SSE_PD_RR";
        case InstrDesc::FasmKind::SSE_NP_RR:     return "SSE_NP_RR";
        case InstrDesc::FasmKind::XMM_FROM_GPR:  return "XMM_FROM_GPR";
        case InstrDesc::FasmKind::GPR_FROM_XMM:  return "GPR_FROM_XMM";
        case InstrDesc::FasmKind::CVT_TO_FP:     return "CVT_TO_FP";
        case InstrDesc::FasmKind::CVT_FROM_FP:   return "CVT_FROM_FP";
        case InstrDesc::FasmKind::CVT_TO_FP_R32: return "CVT_TO_FP_R32";
        case InstrDesc::FasmKind::CVT_FROM_FP_R32: return "CVT_FROM_FP_R32";
        case InstrDesc::FasmKind::CVT_FP_FP:     return "CVT_FP_FP";
        case InstrDesc::FasmKind::MEM_LOAD_BY_SIZE:  return "MEM_LOAD_BY_SIZE";
        case InstrDesc::FasmKind::MEM_STORE_BY_SIZE: return "MEM_STORE_BY_SIZE";
        case InstrDesc::FasmKind::MEM_LOAD_BY_SIZE_NO_BYTE: return "MEM_LOAD_BY_SIZE_NO_BYTE";
        case InstrDesc::FasmKind::MEM_STORE_BY_SIZE_NO_BYTE: return "MEM_STORE_BY_SIZE_NO_BYTE";
        case InstrDesc::FasmKind::MEM_ONLY_FIXED_DIGIT: return "MEM_ONLY_FIXED_DIGIT";
        case InstrDesc::FasmKind::MI_BY_SIZE:        return "MI_BY_SIZE";
        case InstrDesc::FasmKind::MI_BY_SIZE_GROUP1: return "MI_BY_SIZE_GROUP1";
        case InstrDesc::FasmKind::SSE_SD_MEM_LOAD:   return "SSE_SD_MEM_LOAD";
        case InstrDesc::FasmKind::SSE_SD_MEM_STORE:  return "SSE_SD_MEM_STORE";
        case InstrDesc::FasmKind::SSE_SS_MEM_LOAD:   return "SSE_SS_MEM_LOAD";
        case InstrDesc::FasmKind::SSE_SS_MEM_STORE:  return "SSE_SS_MEM_STORE";
        case InstrDesc::FasmKind::MOV_RI_REG_IMM:                return "MOV_RI_REG_IMM";
        case InstrDesc::FasmKind::MOV_RI_REG_IMM_WITH_IMM32SX:   return "MOV_RI_REG_IMM_WITH_IMM32SX";
        case InstrDesc::FasmKind::IMUL_RR_2OP:       return "IMUL_RR_2OP";
        case InstrDesc::FasmKind::IMUL_RI_3OP:       return "IMUL_RI_3OP";
        case InstrDesc::FasmKind::SHIFT_BY_SIZE_IMM: return "SHIFT_BY_SIZE_IMM";
        case InstrDesc::FasmKind::SSE_PD_MEM_LOAD:   return "SSE_PD_MEM_LOAD";
        case InstrDesc::FasmKind::SSE_PD_MEM_STORE:  return "SSE_PD_MEM_STORE";
        case InstrDesc::FasmKind::SSE_NP_MEM_LOAD:   return "SSE_NP_MEM_LOAD";
        case InstrDesc::FasmKind::SSE_NP_MEM_STORE:  return "SSE_NP_MEM_STORE";
        case InstrDesc::FasmKind::MOVX_RR_SIGNED:    return "MOVX_RR_SIGNED";
        case InstrDesc::FasmKind::AVX_2OP_RR:        return "AVX_2OP_RR";
        case InstrDesc::FasmKind::AVX_2OP_RR_XMM:    return "AVX_2OP_RR_XMM";
        case InstrDesc::FasmKind::AVX_3OP_RR:        return "AVX_3OP_RR";
        case InstrDesc::FasmKind::AVX_SHIFT_IMM_RRI: return "AVX_SHIFT_IMM_RRI";
        case InstrDesc::FasmKind::AVX_MEM_LOAD:      return "AVX_MEM_LOAD";
        case InstrDesc::FasmKind::AVX_MEM_STORE:     return "AVX_MEM_STORE";
        case InstrDesc::FasmKind::AVX_SCALAR_MEM_LOAD:  return "AVX_SCALAR_MEM_LOAD";
        case InstrDesc::FasmKind::AVX_SCALAR_MEM_STORE: return "AVX_SCALAR_MEM_STORE";
        case InstrDesc::FasmKind::AVX_MASK_MEM_STORE: return "AVX_MASK_MEM_STORE";
        case InstrDesc::FasmKind::AVX_BROADCAST_RR:  return "AVX_BROADCAST_RR";
        case InstrDesc::FasmKind::AVX_WIDEN_RR:      return "AVX_WIDEN_RR";
        case InstrDesc::FasmKind::AVX_2OP_ASYM_XMM_YMM: return "AVX_2OP_ASYM_XMM_YMM";
        case InstrDesc::FasmKind::AVX_GATHER_RM_MEM: return "AVX_GATHER_RM_MEM";
        case InstrDesc::FasmKind::AVX_SCALAR_3OP_RR: return "AVX_SCALAR_3OP_RR";
        case InstrDesc::FasmKind::AVX_SCALAR_3OP_RM_MEM: return "AVX_SCALAR_3OP_RM_MEM";
        case InstrDesc::FasmKind::AVX_PACKED_3OP_RM_MEM: return "AVX_PACKED_3OP_RM_MEM";
        case InstrDesc::FasmKind::AVX_PACKED_3OP_RM_MEM_YMM: return "AVX_PACKED_3OP_RM_MEM_YMM";
        case InstrDesc::FasmKind::AVX_2OP_RRI:       return "AVX_2OP_RRI";
        case InstrDesc::FasmKind::AVX_BLENDV_RR:     return "AVX_BLENDV_RR";
        case InstrDesc::FasmKind::AVX_PMOVMSKB_YMM_R: return "AVX_PMOVMSKB_YMM_R";
        case InstrDesc::FasmKind::AVX_XMM_FROM_GPR:  return "AVX_XMM_FROM_GPR";
        case InstrDesc::FasmKind::AVX_GPR_FROM_XMM:  return "AVX_GPR_FROM_XMM";
        case InstrDesc::FasmKind::AVX_CVT_TO_FP:     return "AVX_CVT_TO_FP";
        case InstrDesc::FasmKind::AVX_CVT_TO_FP_R32: return "AVX_CVT_TO_FP_R32";
        case InstrDesc::FasmKind::AVX_CVT_FROM_FP:   return "AVX_CVT_FROM_FP";
        case InstrDesc::FasmKind::AVX_CVT_FROM_FP_R32: return "AVX_CVT_FROM_FP_R32";
        case InstrDesc::FasmKind::AVX_CVT_FROM_FP_MEM: return "AVX_CVT_FROM_FP_MEM";
        case InstrDesc::FasmKind::AVX_3OP_RRI:       return "AVX_3OP_RRI";
        case InstrDesc::FasmKind::EVEX_EXTRACT_256_RRI: return "EVEX_EXTRACT_256_RRI";
        case InstrDesc::FasmKind::EVEX_INSERT_256_RRI: return "EVEX_INSERT_256_RRI";
        case InstrDesc::FasmKind::EVEX_EXTRACT_128_RRI: return "EVEX_EXTRACT_128_RRI";
        case InstrDesc::FasmKind::EVEX_INSERT_128_RRI: return "EVEX_INSERT_128_RRI";
        case InstrDesc::FasmKind::EVEX_3OP_RRI: return "EVEX_3OP_RRI";
        case InstrDesc::FasmKind::EVEX_SHIFT_IMM_RRI: return "EVEX_SHIFT_IMM_RRI";
        case InstrDesc::FasmKind::EVEX_3OP_RR:       return "EVEX_3OP_RR";
        case InstrDesc::FasmKind::KMASK_FROM_GPR:    return "KMASK_FROM_GPR";
        case InstrDesc::FasmKind::GPR_FROM_KMASK:    return "GPR_FROM_KMASK";
        case InstrDesc::FasmKind::KMASK_RR:          return "KMASK_RR";
        case InstrDesc::FasmKind::KMASK_MEM_LOAD:    return "KMASK_MEM_LOAD";
        case InstrDesc::FasmKind::KMASK_MEM_STORE:   return "KMASK_MEM_STORE";
        case InstrDesc::FasmKind::KMASK_3OP:         return "KMASK_3OP";
        case InstrDesc::FasmKind::KMASK_RRI:         return "KMASK_RRI";
        case InstrDesc::FasmKind::KMASK_TEST_RR:     return "KMASK_TEST_RR";
        case InstrDesc::FasmKind::EVEX_CMP_K_RRI:    return "EVEX_CMP_K_RRI";
        case InstrDesc::FasmKind::EVEX_CMP_K_RMI:    return "EVEX_CMP_K_RMI";
        case InstrDesc::FasmKind::EVEX_GATHER:       return "EVEX_GATHER";
        case InstrDesc::FasmKind::EVEX_GATHER_HALF_INDEX: return "EVEX_GATHER_HALF_INDEX";
        case InstrDesc::FasmKind::EVEX_VEC_FROM_K:   return "EVEX_VEC_FROM_K";
        case InstrDesc::FasmKind::EVEX_COMPRESS_RR:  return "EVEX_COMPRESS_RR";
        case InstrDesc::FasmKind::AVX_SCALAR_3OP_RRI: return "AVX_SCALAR_3OP_RRI";
        case InstrDesc::FasmKind::AVX_EXTRACT_RRI:   return "AVX_EXTRACT_RRI";
        case InstrDesc::FasmKind::AVX_INSERT_RRI:    return "AVX_INSERT_RRI";
        case InstrDesc::FasmKind::AVX_GPR_FROM_XMM_RI: return "AVX_GPR_FROM_XMM_RI";
        case InstrDesc::FasmKind::AVX_INSERT_RM_MEM_I: return "AVX_INSERT_RM_MEM_I";
        case InstrDesc::FasmKind::AVX_NARROW_RRI:    return "AVX_NARROW_RRI";
        case InstrDesc::FasmKind::AVX_NARROW_STORE_I: return "AVX_NARROW_STORE_I";
        case InstrDesc::FasmKind::MEM_LOAD_EXTEND:   return "MEM_LOAD_EXTEND";
    }
    return "?";
}

// ---- Self-check: re-encode each probe via the dispatcher and
//      byte-diff against FASM. ----
//
// This is the load-bearing property: a clean prephorm run
// guarantees the dispatcher produces FASM-canonical bytes for every
// covered Op. If any probe disagrees, the inferred EncRow is wrong --
// either the inference algorithm has a bug, or the rule-bit format
// doesn't actually express what FASM encodes. Either way, hard fail.
bool selfcheck_subs(const std::vector<SubInfer>& subs, std::string& error);

bool selfcheck(const InferResult& ir, std::string& error) {
    // Every cell, VEX (or legacy) and EVEX alike.
    return selfcheck_subs(ir.subs, error) && selfcheck_subs(ir.evexSubs, error);
}

bool selfcheck_subs(const std::vector<SubInfer>& subs, std::string& error) {
    // For each sub-row, re-encode all its probes and byte-diff.
    for (size_t s = 0; s < subs.size(); ++s) {
        const SubInfer& sub = subs[s];
        for (size_t p = 0; p < sub.probes.size(); ++p) {
            const ProbeRecord& pr = sub.probes[p];

            EncoderInstruction instr;   // an encoder probe, built at the encoder's level
            // UNINIT on purpose: encode_row takes the row EXPLICITLY, so it
            // never consults the table for this probe. Which also makes
            // `instr.op` useless as a table KEY -- see the mem_base_pos
            // argument below.
            instr.op  = Op::UNINIT;
            // A probe's registers are hardware indices of whichever file the row encodes; the
            // encoder reads only the index (encIndex), which physGpr carries unchanged.
            instr.rd  = physGpr(pr.rd_idx);
            instr.rs1 = (pr.rs1_idx >= 0) ? physGpr(pr.rs1_idx) : NO_REG;
            instr.rs2 = (pr.rs2_idx >= 0) ? physGpr(pr.rs2_idx) : NO_REG;
            instr.rs3 = (pr.rs3_idx >= 0) ? physGpr(pr.rs3_idx) : NO_REG;
            instr.mask = (pr.mask_idx >= 0) ? physMask(pr.mask_idx) : NO_REG;
            instr.size = sub.size;
            instr.imm  = pr.imm;     // 0 for RR ops; probed imm for RI
            instr.disp = static_cast<int32_t>(pr.disp);  // 0 for non-mem; probed disp for memory
            instr.scale = pr.scale;  // 0 = default 1 ; explicit 1/2/4/8 for VSIB probes

            MachBuffer mb;
            if (pr.variant_idx >= sub.variants.size()) {
                throw std::runtime_error(
                    "prephorm self-check : probe variant_idx="
                    + std::to_string(pr.variant_idx)
                    + " out of range (sub has "
                    + std::to_string(sub.variants.size())
                    + " variants)");
            }
            // A packed row's length is the instruction's size: the probe's own, by its VEX.L.
            if (const EncRow& vr = sub.variants[pr.variant_idx]; (vr.vex_info & Vex::kSizedLength) &&
                                                                 !isVecWidth(instr.size))
                instr.size = (vr.vex_info & Vex::kL) ? 32 : 16;
            // Straight from the probe, which recorded where it put the base.
            // No inference here on purpose: encode_row's own policy (which
            // slots it canonicalises, which it reads semantically) is not
            // something this harness should be re-deriving. In particular
            // `kInstrTable[instr.op].mem_base_pos` is the UNINIT sentinel row's
            // MemBasePos::None for every probe, and a NO_REG base selects the
            // base-less absolute form, so an AVX mem row would be checked as
            // `[disp32]` instead of `[rcx + disp32]`.
            encode_row(sub.variants[pr.variant_idx], instr, mb, pr.base_pos);

            std::vector<uint8_t> dispatcher_bytes(mb.data(), mb.data() + mb.size());
            if (dispatcher_bytes != pr.fasm_bytes) {
                std::string fasm_hex, disp_hex;
                char buf[8];
                for (uint8_t b : pr.fasm_bytes) {
                    std::snprintf(buf, sizeof(buf), "%02X ", b);
                    fasm_hex += buf;
                }
                for (uint8_t b : dispatcher_bytes) {
                    std::snprintf(buf, sizeof(buf), "%02X ", b);
                    disp_hex += buf;
                }
                char msg[512];
                std::snprintf(msg, sizeof(msg),
                    "size=%u probe %zu (rd=%d, rs1=%d): FASM=[%s] dispatcher=[%s]",
                    sub.size, p, pr.rd_idx, pr.rs1_idx,
                    fasm_hex.c_str(), disp_hex.c_str());
                error = msg;
                return false;
            }
        }
    }
    return true;
}

// The op's VEX (or legacy) cells, by its FasmKind.
InferResult run_vex_inference(const InstrDesc& d) {
    InferResult r;
    r.ok = false;

    switch (d.fasm_kind) {
        case InstrDesc::FasmKind::RR_SINGLE:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_rr_single(d.fasm_mnemonic);

        case InstrDesc::FasmKind::RR_BY_SIZE:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_rr_by_size(d.fasm_mnemonic);

        case InstrDesc::FasmKind::RI_BY_SIZE:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_ri_by_size(d.fasm_mnemonic);

        case InstrDesc::FasmKind::RI_BY_SIZE_GROUP1:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_ri_by_size_group1(d.fasm_mnemonic);

        case InstrDesc::FasmKind::SHIFT_BY_SIZE:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_shift_by_size(d.fasm_mnemonic);

        case InstrDesc::FasmKind::UNARY_BY_SIZE:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_unary_by_size(d.fasm_mnemonic);

        case InstrDesc::FasmKind::JCC_REL32:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_branch(d.fasm_mnemonic);

        case InstrDesc::FasmKind::SETCC:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_setcc(d.fasm_mnemonic);

        case InstrDesc::FasmKind::JMP_REL32:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_branch(d.fasm_mnemonic);

        case InstrDesc::FasmKind::CALL_REL32:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_call_rel32(d.fasm_mnemonic);

        case InstrDesc::FasmKind::RET_TRIVIAL:
            if (!d.fasm_mnemonic) {
                r.error = "fasm_kind set but fasm_mnemonic is nullptr";
                return r;
            }
            return infer_trivial(d.fasm_mnemonic);

        case InstrDesc::FasmKind::PUSH_POP_R:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_push_pop_r(d.fasm_mnemonic);

        case InstrDesc::FasmKind::BSWAP_R64:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_bswap_r(d.fasm_mnemonic);

        case InstrDesc::FasmKind::CMOVCC_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_cmovcc_rr(d.fasm_mnemonic);

        case InstrDesc::FasmKind::PMOVMSKB_R:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_pmovmskb_r(d.fasm_mnemonic);

        case InstrDesc::FasmKind::PSHUFD_RI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_pshufd_ri(d.fasm_mnemonic);

        case InstrDesc::FasmKind::PALIGNR_RI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_palignr_ri(d.fasm_mnemonic);

        case InstrDesc::FasmKind::SSE_SHIFT_IMM_RI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_shift_imm_ri(d.fasm_mnemonic);

        case InstrDesc::FasmKind::BMI_VEX_3OP_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_bmi_vex_3op_rr(d.fasm_mnemonic);

        case InstrDesc::FasmKind::BMI_VEX_2OP_DIGIT_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_bmi_vex_2op_digit_rr(d.fasm_mnemonic);

        case InstrDesc::FasmKind::INDIRECT_BR_R:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_indirect_br_r(d.fasm_mnemonic);

        case InstrDesc::FasmKind::SSE_SD_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_sd_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_SS_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_ss_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::BMI_RR_F3_64:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_bmi_rr_f3_64(d.fasm_mnemonic);
        case InstrDesc::FasmKind::XCHG_RR_64:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_xchg_rr_64(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_PD_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_pd_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_NP_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_np_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::XMM_FROM_GPR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_xmm_from_gpr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::GPR_FROM_XMM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_gpr_from_xmm(d.fasm_mnemonic);
        case InstrDesc::FasmKind::CVT_TO_FP:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_cvt_to_fp(d.fasm_mnemonic);
        case InstrDesc::FasmKind::CVT_FROM_FP:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_cvt_from_fp(d.fasm_mnemonic);
        case InstrDesc::FasmKind::CVT_TO_FP_R32:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_cvt_to_fp_r32(d.fasm_mnemonic);
        case InstrDesc::FasmKind::CVT_FROM_FP_R32:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_cvt_from_fp_r32(d.fasm_mnemonic);
        case InstrDesc::FasmKind::CVT_FP_FP:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_cvt_fp_fp(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MEM_LOAD_BY_SIZE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mem_load_by_size(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MEM_STORE_BY_SIZE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mem_store_by_size(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MEM_LOAD_BY_SIZE_NO_BYTE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mem_load_no_byte_by_size(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MEM_STORE_BY_SIZE_NO_BYTE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mem_store_no_byte_by_size(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MEM_ONLY_FIXED_DIGIT:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mem_only_fixed_digit(d.fasm_mnemonic, d.mem_base_pos);
        case InstrDesc::FasmKind::MI_BY_SIZE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mi_by_size(d.fasm_mnemonic, /*group1=*/false);
        case InstrDesc::FasmKind::MI_BY_SIZE_GROUP1:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mi_by_size(d.fasm_mnemonic, /*group1=*/true);
        case InstrDesc::FasmKind::SSE_SD_MEM_LOAD:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_sd_mem_load(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_SD_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_sd_mem_store(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_SS_MEM_LOAD:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_ss_mem_load(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_SS_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_ss_mem_store(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MOV_RI_REG_IMM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mov_ri_reg_imm(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MOV_RI_REG_IMM_WITH_IMM32SX:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mov_ri_reg_imm_with_imm32sx(d.fasm_mnemonic);
        case InstrDesc::FasmKind::IMUL_RR_2OP:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_imul_rr_2op(d.fasm_mnemonic);
        case InstrDesc::FasmKind::IMUL_RI_3OP:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_imul_ri_3op(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SHIFT_BY_SIZE_IMM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_shift_by_size_imm(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_PD_MEM_LOAD:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_pd_mem_load(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_PD_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_pd_mem_store(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_NP_MEM_LOAD:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_np_mem_load(d.fasm_mnemonic);
        case InstrDesc::FasmKind::SSE_NP_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_sse_np_mem_store(d.fasm_mnemonic);
        case InstrDesc::FasmKind::MOVX_RR_SIGNED:
            return infer_movx_rr_signed(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_2OP_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_2op_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_2OP_RR_XMM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_2op_rr_xmm(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_3OP_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_3op_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_SHIFT_IMM_RRI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_shift_imm_rri(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_MEM_LOAD:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_mem(d.fasm_mnemonic, /*is_store=*/false);
        case InstrDesc::FasmKind::AVX_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_mem(d.fasm_mnemonic, /*is_store=*/true);
        case InstrDesc::FasmKind::AVX_SCALAR_MEM_LOAD:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_scalar_mem(d.fasm_mnemonic, /*is_store=*/false);
        case InstrDesc::FasmKind::AVX_SCALAR_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_scalar_mem(d.fasm_mnemonic, /*is_store=*/true);
        case InstrDesc::FasmKind::AVX_MASK_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_mask_store(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_NARROW_STORE_I:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_store_imm(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_BROADCAST_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_broadcast_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_WIDEN_RR:
            // The broadcast's VEX probe (ymm from xmm); their EVEX forms differ (evexFormOf).
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_broadcast_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_PMOVMSKB_YMM_R:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_pmovmskb_ymm_r(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_2OP_ASYM_XMM_YMM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_2op_asym_xmm_ymm(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_GATHER_RM_MEM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_gather_rm_mem(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_SCALAR_3OP_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_scalar_3op_rr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_SCALAR_3OP_RM_MEM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_3op_rm_mem(d.fasm_mnemonic, "xmm", "scalar", false);
        case InstrDesc::FasmKind::AVX_PACKED_3OP_RM_MEM:
        case InstrDesc::FasmKind::AVX_PACKED_3OP_RM_MEM_YMM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_3op_rm_mem(d.fasm_mnemonic, "ymm", "packed", false);
        case InstrDesc::FasmKind::AVX_INSERT_RM_MEM_I:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_3op_rm_mem(d.fasm_mnemonic, "ymm", "insert", true);
        case InstrDesc::FasmKind::AVX_2OP_RRI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_2op_rri(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_XMM_FROM_GPR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_xmm_from_gpr(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_GPR_FROM_XMM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_gpr_from_xmm(d.fasm_mnemonic);
        case InstrDesc::FasmKind::KMASK_FROM_GPR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmov_rr(d.fasm_mnemonic, "k1, rax", 1, 0, true);
        case InstrDesc::FasmKind::GPR_FROM_KMASK:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmov_rr(d.fasm_mnemonic, "rax, k1", 0, 1, true);
        case InstrDesc::FasmKind::KMASK_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmov_rr(d.fasm_mnemonic, "k1, k2", 1, 2, true);
        case InstrDesc::FasmKind::KMASK_TEST_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmov_rr(d.fasm_mnemonic, "k1, k2", 1, 2, false);
        case InstrDesc::FasmKind::KMASK_3OP:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmask_3op(d.fasm_mnemonic);
        case InstrDesc::FasmKind::KMASK_RRI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmask_rri(d.fasm_mnemonic);
        case InstrDesc::FasmKind::KMASK_MEM_LOAD:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmov_mem(d.fasm_mnemonic, /*is_store=*/false);
        case InstrDesc::FasmKind::KMASK_MEM_STORE:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_kmov_mem(d.fasm_mnemonic, /*is_store=*/true);
        case InstrDesc::FasmKind::AVX_CVT_TO_FP:
        case InstrDesc::FasmKind::AVX_CVT_TO_FP_R32:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_cvt_to_fp(d.fasm_mnemonic,
                                       d.fasm_kind == InstrDesc::FasmKind::AVX_CVT_TO_FP);
        case InstrDesc::FasmKind::AVX_CVT_FROM_FP:
        case InstrDesc::FasmKind::AVX_CVT_FROM_FP_R32:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_cvt_from_fp(d.fasm_mnemonic,
                                         d.fasm_kind == InstrDesc::FasmKind::AVX_CVT_FROM_FP);
        case InstrDesc::FasmKind::AVX_CVT_FROM_FP_MEM:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_cvt_from_fp_mem(d.fasm_mnemonic);
        case InstrDesc::FasmKind::AVX_3OP_RRI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_3op_rri(d.fasm_mnemonic, "ymm", "ymm");
        case InstrDesc::FasmKind::AVX_SCALAR_3OP_RRI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_3op_rri(d.fasm_mnemonic, "xmm", "xmm");
        case InstrDesc::FasmKind::AVX_INSERT_RRI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_3op_rri(d.fasm_mnemonic, "ymm", "xmm");
        case InstrDesc::FasmKind::AVX_EXTRACT_RRI:
        case InstrDesc::FasmKind::AVX_NARROW_RRI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_extract_rri(d.fasm_mnemonic, "xmm0, ymm1, 0");
        PHORM_CASES_EVEX_ONLY_FASM_KINDS:   // EVEX only: no VEX cell (evexFormOf)
            r.ok = true;
            return r;
        case InstrDesc::FasmKind::AVX_GPR_FROM_XMM_RI:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_extract_rri(d.fasm_mnemonic, "rax, xmm1, 0");
        case InstrDesc::FasmKind::AVX_BLENDV_RR:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_avx_blendv_rr(d.fasm_mnemonic);

        case InstrDesc::FasmKind::MEM_LOAD_EXTEND:
            if (!d.fasm_mnemonic) { r.error = "no mnemonic"; return r; }
            return infer_mem_load_extend(d.fasm_mnemonic);

        case InstrDesc::FasmKind::UNSUPPORTED:
            r.error = "process_op called on UNSUPPORTED Op";
            return r;
    }
    return r;
}

// An op's inference: its VEX (or legacy) cells, then its EVEX cell as its kind's EvexForm says,
// under the EVEX name where the table gives one (InstrDesc::evex_mnemonic, which FASM must then
// accept), else the VEX one, whose zmm form FASM may refuse (the op is then VEX-only, D7).
InferResult run_inference(const InstrDesc& d) {
    InferResult r = run_vex_inference(d);
    const EvexForm f = evexFormOf(d.fasm_kind);
    if (r.ok && f.kind != EvexForm::Kind::None) {
        const char* mnemonic = d.evex_mnemonic ? d.evex_mnemonic : d.fasm_mnemonic;
        const bool required = d.evex_mnemonic != nullptr;
        if (f.kind == EvexForm::Kind::Reg) infer_evex_reg(mnemonic, required, f.templates,
                                                          f.evexOnly ? &f.routing : nullptr, f.fixed128, r);
        else                               infer_evex_mem(mnemonic, required, f.memShape, f.fixed128, r);
    }
    // A fixed-128 kind (a scalar, a 128-bit-only form) has the one length: its VEX rows refuse a
    // 256-bit width as the GPR <-> xmm moves' do (VEX.L=1 is #UD for VMOVHPD, ignored by a scalar).
    if (r.ok && f.kind != EvexForm::Kind::None && f.fixed128)
        for (SubInfer& sub : r.subs)
            for (EncRow& row : sub.variants)
                if (row.vex_info & Vex::kIsVex) row.vex_info = static_cast<uint16_t>(row.vex_info | Vex::kNo256);
    mark_missing_lengths(d, r);   // the lengths FASM refuses (a failure fails `r`)
    return r;
}

void print_row(const EncRow& row) {
    std::printf("opcode={");
    for (uint8_t i = 0; i < row.opcode_len; ++i) {
        std::printf("%s%02X", i ? " " : "", row.opcode[i]);
    }
    std::printf("} len=%u prefix=0x%02X rex=0x%02X modrm=%d/0x%02X "
                "imm=%u disp=%u rio=%u",
        row.opcode_len, row.prefix, row.rex_rule,
        row.has_modrm ? 1 : 0, row.modrm_rule,
        row.imm_size, row.disp_size, row.reg_in_opcode);
}

bool parse_args(int argc, char** argv,
                bool& do_write, std::string& out_path,
                bool& do_goldens, std::string& goldens_path,
                std::string& assemble_line) {
    do_write = false;
    do_goldens = false;
    out_path = "inphorm/enc_table.gen.cpp";
    goldens_path = "inphorm/encoder_matrix.goldens";
    assemble_line.clear();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--write") == 0) {
            do_write = true;
        } else if (std::strcmp(argv[i], "--assemble") == 0 && i + 1 < argc) {
            assemble_line = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--write-matrix-goldens") == 0) {
            do_goldens = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                goldens_path = argv[++i];
            }
        } else if (std::strcmp(argv[i], "--help") == 0 ||
                   std::strcmp(argv[i], "-h") == 0) {
            std::printf(
                "Usage: prephorm.exe [--write] [--out <path>]\n"
                "                    [--write-matrix-goldens [path]]\n"
                "       prephorm.exe --assemble \"<instruction>\"\n"
                "\n"
                "  --assemble       : print FASM's bytes for one instruction\n"
                "                     (`vaddpd zmm1, zmm3, zmm0`) and exit.\n"
                "  default (no args): dry run -- print summary,\n"
                "                     do NOT modify enc_table.gen.cpp.\n"
                "  --write          : write enc_table.gen.cpp on success.\n"
                "  --out <path>     : override the output path\n"
                "                     (default: inphorm/enc_table.gen.cpp\n"
                "                      relative to CWD).\n"
                "  --write-matrix-goldens [path]\n"
                "                   : write FASM-oracle encoder matrix\n"
                "                     goldens for conphorm [encoder_matrix]\n"
                "                     (default path:\n"
                "                      inphorm/encoder_matrix.goldens).\n");
            return false;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    bool        do_write;
    bool        do_goldens;
    std::string out_path;
    std::string goldens_path;
    std::string assemble_line;
    if (!parse_args(argc, argv, do_write, out_path, do_goldens, goldens_path, assemble_line))
        return 2;

    if (!assemble_line.empty()) {
        if (!fasm_init()) {
            std::fprintf(stderr, "FATAL: fasm_init failed\n");
            return 2;
        }
        std::vector<uint8_t> bytes;
        std::string err;
        if (!fasm_assemble(assemble_line, bytes, err)) {
            std::fprintf(stderr, "%s: %s\n", assemble_line.c_str(), err.c_str());
            return 1;
        }
        for (uint8_t b : bytes) std::printf("%02X ", b);
        std::printf("\n");
        return 0;
    }

    std::printf("prephorm: inference + self-check%s\n",
                do_write ? "  [will write on success]" : "  [dry run]");

    size_t opt_in = 0;
    for (size_t i = 0; i < kInstrTableSize; ++i) {
        if (kInstrTable[i].fasm_kind != InstrDesc::FasmKind::UNSUPPORTED) {
            ++opt_in;
        }
    }
    std::printf("Ops opted in: %zu (of %zu total)\n\n",
                opt_in, kInstrTableSize);

    if (!fasm_init()) {
        std::fprintf(stderr,
            "FATAL: fasm_init failed "
            "(FASMX64.DLL missing or low-2GB buffer alloc failed)\n");
        return 2;
    }

    // ---- Per-Op: infer + self-check. Collect all results before
    //      emitting; process every Op and report a summary even on
    //      failure.
    std::vector<EmitEntry> entries;
    entries.reserve(opt_in);

    // Validate kInstrTable is in strict Op-enum order : row i MUST describe Op
    // value i. The dispatcher and enc-table index by Op VALUE, while the
    // generated comments/names index by row POSITION -- so a row inserted at
    // the wrong position (op value != array index) silently corrupts the table.
    // Catch it here with a precise message instead of emitting garbage. Returns a real error (exit 1), distinct from the exit-3
    // "table content changed" success path.
    for (size_t i = 0; i < kInstrTableSize; ++i) {
        if (static_cast<size_t>(kInstrTable[i].op) != i) {
            std::fprintf(stderr,
                "prephorm FATAL : kInstrTable[%zu].op = %d (%s), expected %zu. "
                "kInstrTable MUST be in Op-enum order (kInstrTable[i].op == i) -- "
                "a new op's row has to sit at the SAME position as its enum value "
                "in ir_ops.h.\n",
                i, static_cast<int>(kInstrTable[i].op),
                kInstrTable[i].mnemonic ? kInstrTable[i].mnemonic : "?", i);
            return 1;
        }
    }

    size_t ok_count = 0;
    size_t fail_count = 0;

    for (size_t i = 0; i < kInstrTableSize; ++i) {
        const InstrDesc& d = kInstrTable[i];
        if (d.fasm_kind == InstrDesc::FasmKind::UNSUPPORTED) continue;

        InferResult ir = run_inference(d);

        std::string sc_err;
        bool sc_ok = false;
        if (ir.ok) {
            sc_ok = selfcheck(ir, sc_err);
            if (!sc_ok) {
                ir.ok = false;
                ir.error = "self-check: " + sc_err;
            }
        }
        // spl/bpl/sil/dil byte-REX stress (stress_check.h).
        // Runs after the tiny inference self-check; does not change EncRows.
        if (ir.ok) {
            std::string stress_err;
            if (!stresscheck_byte_rex(d, ir, stress_err)) {
                ir.ok = false;
                ir.error = "byte-REX stress: " + stress_err;
            }
        }

        const char* status = ir.ok ? "ok  " : "FAIL";
        std::printf("  [%s] %-16s fasm=%-6s",
            status, d.mnemonic, d.fasm_mnemonic);
        if (ir.ok) {
            // Print each sub-row on its own line; for SINGLE that's just
            // one row, for BY_SIZE that's 4 (size 1/2/4/8).
            if (ir.subs.size() == 1 && ir.subs[0].variants.size() == 1) {
                std::printf("  ");
                print_row(ir.subs[0].variants[0]);
                std::printf("\n");
            } else {
                std::printf("\n");
                for (const auto& sub : ir.subs) {
                    for (size_t v = 0; v < sub.variants.size(); ++v) {
                        std::printf("        size=%u v=%zu  ", sub.size, v);
                        print_row(sub.variants[v]);
                        std::printf("\n");
                    }
                }
            }
            ++ok_count;
        } else {
            std::printf("  %s\n", ir.error.c_str());
            ++fail_count;
        }
        entries.push_back({ d.op, std::move(ir) });
    }

    std::printf("\n=== Summary ===\n");
    std::printf("  ok:   %zu\n", ok_count);
    std::printf("  fail: %zu\n", fail_count);

    if (fail_count > 0) {
        std::printf("\nFailures:\n");
        for (const auto& e : entries) {
            if (e.result.ok) continue;
            std::printf("  %s (%s): %s\n",
                desc(e.op).mnemonic, fasm_kind_name(desc(e.op).fasm_kind),
                e.result.error.c_str());
        }
        std::fprintf(stderr,
            "\nprephorm: %zu/%zu entries failed -- not writing output\n",
            fail_count, opt_in);
        fasm_cleanup();
        return 1;
    }

    std::printf("\nprephorm: all %zu entries OK\n", ok_count);

    // Matrix goldens need FASM still live (before fasm_cleanup).
    if (do_goldens) {
        std::string gerr;
        if (!write_matrix_goldens(goldens_path.c_str(), entries, gerr)) {
            std::fprintf(stderr, "prephorm: matrix goldens failed: %s\n",
                         gerr.c_str());
            fasm_cleanup();
            return 1;
        }
    }

    fasm_cleanup();

    // ---- Emit the table ----
    if (do_write) {
        // Snapshot existing file content (if any) so we can detect
        // "did the output actually change" (exit 3 below).
        std::vector<uint8_t> oldBytes;
        if (std::FILE* prev = std::fopen(out_path.c_str(), "rb")) {
            std::fseek(prev, 0, SEEK_END);
            long sz = std::ftell(prev);
            if (sz > 0) {
                oldBytes.resize(static_cast<size_t>(sz));
                std::fseek(prev, 0, SEEK_SET);
                std::fread(oldBytes.data(), 1, oldBytes.size(), prev);
            }
            std::fclose(prev);
        }

        std::FILE* out = std::fopen(out_path.c_str(), "wb");
        if (!out) {
            std::fprintf(stderr, "FATAL: cannot open %s for writing\n",
                         out_path.c_str());
            return 2;
        }
        size_t bytes = emit_enc_table(out, entries);
        std::fclose(out);

        // Compare against the snapshot.
        std::vector<uint8_t> newBytes;
        if (std::FILE* now = std::fopen(out_path.c_str(), "rb")) {
            std::fseek(now, 0, SEEK_END);
            long sz = std::ftell(now);
            if (sz > 0) {
                newBytes.resize(static_cast<size_t>(sz));
                std::fseek(now, 0, SEEK_SET);
                std::fread(newBytes.data(), 1, newBytes.size(), now);
            }
            std::fclose(now);
        }

        const bool changed = (newBytes != oldBytes);
        std::printf("\nWrote %s (%zu bytes)%s\n", out_path.c_str(), bytes,
                    changed ? " -- CHANGED" : "");
        if (changed) {
            // Exit 3 = "regenerated" ; MSBuild's RegenEncTable target
            // treats it as success (see prephorm.vcxproj's Exec
            // IgnoreExitCode + explicit "3 OR 0" gate). inphorm then
            // compiles the freshly-rewritten table in the SAME build
            // via the inphorm -> prephorm build-order ProjectReference.
            // No fail-and-rerun ; no second build. Message is a heads-up
            // to whoever is watching the log, nothing more.
            std::fprintf(stderr,
                "prephorm : enc_table.gen.cpp regenerated -- inphorm will "
                "compile the fresh table this build.\n");
            return 3;
        }
    } else {
        std::printf("\n(dry run -- pass --write to update %s)\n",
                    out_path.c_str());
    }
    return 0;
}

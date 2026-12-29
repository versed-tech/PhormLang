// ============================================================================
// Encoder matrix goldens writer (full-kind)
// ============================================================================
//
// File format (text, git-friendly), version 3:
//
//   PHORM_ENCODER_MATRIX 3
//   <id> <op> <size> <rd> <rs1> <rs2> <rs3> <scale> <imm> <disp> <flags> EMIT <n> <HH...>
//
// One collector per FasmKind (or explicit skip). New kinds MUST be added to
// the switch — the default fails so coverage cannot silently regress.
// Bytes are FASM-canonical; conphorm checks emit_instr without FASM.DLL.

#include <prephorm/matrix_goldens.h>

#include <inphorm/encoder_instruction.h>  // FLAG_SIGNED
#include <inphorm/instr_table.h>
#include <inphorm/x64_regs.h>

#include <prephorm/fasm_driver.h>
#include <prephorm/infer.h>   // evexFormOf / evex_reg_operands / evex_mem_operands: the EVEX goldens

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct SizedReg {
    int8_t      idx;
    const char* n1;
    const char* n2;
    const char* n4;
    const char* n8;
};

// Full GPR bank for sized GPR ops (byte-REX + SIB trap regs).
constexpr SizedReg kGprBank[] = {
    { x64::RAX, "al",   "ax",   "eax",  "rax"  },
    { x64::RBX, "bl",   "bx",   "ebx",  "rbx"  },
    { x64::RSP, "spl",  "sp",   "esp",  "rsp"  },
    { x64::RBP, "bpl",  "bp",   "ebp",  "rbp"  },
    { x64::RSI, "sil",  "si",   "esi",  "rsi"  },
    { x64::RDI, "dil",  "di",   "edi",  "rdi"  },
    { x64::R8,  "r8b",  "r8w",  "r8d",  "r8"   },
    { x64::R12, "r12b", "r12w", "r12d", "r12"  },
};

// Smaller sample for SSE/AVX / one-shot kinds (keeps goldens tractable).
constexpr SizedReg kGprSample[] = {
    { x64::RAX, "al",  "ax",  "eax", "rax" },
    { x64::RDI, "dil", "di",  "edi", "rdi" },
    { x64::R12, "r12b","r12w","r12d","r12" },
};

constexpr int kXmmSample[] = { 0, 8 };
constexpr int kYmmSample[] = { 0, 8 };

const char* reg_name(const SizedReg& r, uint8_t size) {
    switch (size) {
        case 1: return r.n1;
        case 2: return r.n2;
        case 4: return r.n4;
        case 8: return r.n8;
        default: return r.n8;
    }
}

const char* rcx_name(uint8_t size) {
    switch (size) {
        case 1: return "cl";
        case 2: return "cx";
        case 4: return "ecx";
        case 8: return "rcx";
        default: return "rcx";
    }
}

std::string xmm_name(int idx) {
    return "xmm" + std::to_string(idx);
}
std::string ymm_name(int idx) {
    return "ymm" + std::to_string(idx);
}

struct MemBase {
    int8_t      idx;
    const char* name;
};

constexpr MemBase kMemBases[] = {
    { x64::RCX, "rcx" },
    { x64::RSP, "rsp" },
    { x64::R12, "r12" },
    { x64::R13, "r13" },
};

const char* mem_size_kw(uint8_t size) {
    switch (size) {
        case 1: return "byte";
        case 2: return "word";
        case 4: return "dword";
        case 8: return "qword";
        default: return "qword";
    }
}

struct GoldenRow {
    std::string          id;
    std::string          op_mnemonic;
    uint8_t              size;
    int                  rd;
    int                  rs1;
    int                  rs2;
    int                  rs3;
    uint8_t              scale;
    int64_t              imm;
    int32_t              disp;
    uint32_t             flags;
    std::vector<uint8_t> bytes;
    int                  mask = -1;   // the write mask's k register, -1 for none
};

bool append_case(std::vector<GoldenRow>& out, const std::string& id,
                 const InstrDesc& d, uint8_t size, int rd, int rs1, int rs2,
                 int rs3, uint8_t scale, int64_t imm, int32_t disp,
                 uint32_t flags, const std::string& snippet,
                 std::string& error) {
    std::vector<uint8_t> bytes;
    if (!fasm_assemble(snippet, bytes, error)) return false;
    GoldenRow g;
    g.id = id;
    g.op_mnemonic = d.mnemonic;
    g.size = size;
    g.rd = rd;
    g.rs1 = rs1;
    g.rs2 = rs2;
    g.rs3 = rs3;
    g.scale = scale;
    g.imm = imm;
    g.disp = disp;
    g.flags = flags;
    g.bytes = std::move(bytes);
    out.push_back(std::move(g));
    return true;
}

std::string case_id(const char* prefix, const InstrDesc& d, uint8_t size,
                    int a, int b = -1) {
    std::string s = std::string(prefix) + "_" + d.mnemonic + "_s" +
                    std::to_string(size) + "_a" + std::to_string(a);
    if (b >= 0) s += "_b" + std::to_string(b);
    return s;
}

// ---- Collectors -----------------------------------------------------------

bool collect_setcc(const InstrDesc& d, std::vector<GoldenRow>& out,
                   std::string& error) {
    for (const SizedReg& br : kGprBank) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " + br.n1;
        if (!append_case(out, case_id("setcc", d, 8, br.idx), d,
                         /*size=*/8, br.idx, -1, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_unary_sizes(const InstrDesc& d, std::vector<GoldenRow>& out,
                         std::string& error) {
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        for (const SizedReg& br : kGprBank) {
            std::string snippet =
                std::string(d.fasm_mnemonic) + " " + reg_name(br, size);
            if (!append_case(out, case_id("unary", d, size, br.idx), d,
                             size, br.idx, -1, -1, -1, 0, 0, 0, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_rr_sizes(const InstrDesc& d, std::vector<GoldenRow>& out,
                      std::string& error, bool size1_ok) {
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        if (size == 1 && !size1_ok) continue;
        for (const SizedReg& br : kGprBank) {
            // MOV_COALESCE: skip identity move.
            if (d.self_emit_kind == SelfEmitKind::MOV_COALESCE &&
                br.idx == x64::RCX) {
                continue;
            }
            std::string snippet = std::string(d.fasm_mnemonic) + " " +
                                  reg_name(br, size) + ", " + rcx_name(size);
            if (!append_case(out, case_id("rr", d, size, br.idx, x64::RCX), d,
                             size, br.idx, x64::RCX, -1, -1, 0, 0, 0, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_rr_single(const InstrDesc& d, std::vector<GoldenRow>& out,
                       std::string& error) {
    for (const SizedReg& br : kGprSample) {
        if (br.idx == x64::RCX) continue;
        std::string snippet = std::string(d.fasm_mnemonic) + " " + br.n8 +
                              ", rcx";
        if (!append_case(out, case_id("rr1", d, 8, br.idx, x64::RCX), d,
                         8, br.idx, x64::RCX, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

// `with_acc`: the table has the op's AL/AX/EAX/RAX short form (group 1 does; TEST's
// A8/A9 is not modelled), so the accumulator is compared too.
bool collect_ri_sizes(const InstrDesc& d, std::vector<GoldenRow>& out,
                      std::string& error, bool with_acc) {
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        int64_t imm = (size == 1) ? 0x42 : 0x100;
        for (const SizedReg& br : kGprBank) {
            if (br.idx == x64::RAX && !with_acc) continue;
            char imm_buf[32];
            std::snprintf(imm_buf, sizeof(imm_buf), "0x%llx",
                          static_cast<unsigned long long>(imm));
            std::string snippet = std::string(d.fasm_mnemonic) + " " +
                                  reg_name(br, size) + ", " + imm_buf;
            if (!append_case(out, case_id("ri", d, size, br.idx), d,
                             size, br.idx, -1, -1, -1, 0, imm, 0, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_shift_cl_sizes(const InstrDesc& d, std::vector<GoldenRow>& out,
                            std::string& error) {
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        for (const SizedReg& br : kGprBank) {
            std::string snippet = std::string(d.fasm_mnemonic) + " " +
                                  reg_name(br, size) + ", cl";
            if (!append_case(out, case_id("shiftcl", d, size, br.idx), d,
                             size, br.idx, -1, -1, -1, 0, 0, 0, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_shift_imm_sizes(const InstrDesc& d, std::vector<GoldenRow>& out,
                             std::string& error) {
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        for (const SizedReg& br : kGprBank) {
            std::string snippet = std::string(d.fasm_mnemonic) + " " +
                                  reg_name(br, size) + ", 5";
            if (!append_case(out, case_id("shiftimm", d, size, br.idx), d,
                             size, br.idx, -1, -1, -1, 0, 5, 0, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_mem_load(const InstrDesc& d, bool allow_byte,
                      std::vector<GoldenRow>& out, std::string& error) {
    constexpr int32_t kDisp = 0x10;
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        if (size == 1 && !allow_byte) continue;
        const SizedReg& dest = kGprBank[0];
        for (const MemBase& base : kMemBases) {
            // LEA_COALESCE: skip lea rax, [rax+…] identity-ish? Still OK with
            // dest=rax base=rcx. Fine.
            char snippet[128];
            std::snprintf(snippet, sizeof(snippet),
                          "%s %s, %s [%s+%d]",
                          d.fasm_mnemonic, reg_name(dest, size),
                          mem_size_kw(size), base.name, kDisp);
            int rd = dest.idx;
            int rs1 = -1, rs2 = -1;
            switch (d.mem_base_pos) {
                case MemBasePos::Rs1: rs1 = base.idx; break;
                case MemBasePos::Rs2: rs2 = base.idx; break;
                case MemBasePos::Rd:
                    rd = base.idx;
                    rs1 = dest.idx;
                    break;
                case MemBasePos::None: rs1 = base.idx; break;
            }
            if (!append_case(out, case_id("mem", d, size, dest.idx, base.idx),
                             d, size, rd, rs1, rs2, -1, 0, 0, kDisp, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_mem_store(const InstrDesc& d, bool allow_byte,
                       std::vector<GoldenRow>& out, std::string& error) {
    constexpr int32_t kDisp = 0x10;
    const SizedReg& val = kGprBank[0];  // al/ax/eax/rax
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        if (size == 1 && !allow_byte) continue;
        for (const MemBase& base : kMemBases) {
            char snippet[128];
            std::snprintf(snippet, sizeof(snippet),
                          "%s %s [%s+%d], %s",
                          d.fasm_mnemonic, mem_size_kw(size), base.name, kDisp,
                          reg_name(val, size));
            // MemBasePos::Rd: rd=base, rs1=val
            if (!append_case(out, case_id("mstore", d, size, base.idx, val.idx),
                             d, size, base.idx, val.idx, -1, -1, 0, 0, kDisp, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_trivial(const InstrDesc& d, std::vector<GoldenRow>& out,
                     std::string& error) {
    return append_case(out, case_id("ret", d, 0, -1), d,
                       0, -1, -1, -1, -1, 0, 0, 0, 0,
                       d.fasm_mnemonic, error);
}

bool collect_push_pop(const InstrDesc& d, std::vector<GoldenRow>& out,
                      std::string& error) {
    for (const SizedReg& br : kGprSample) {
        std::string snippet =
            std::string(d.fasm_mnemonic) + " " + br.n8;
        // Encoding packs rd (B_rd / reg_in_opcode).
        if (!append_case(out, case_id("pushpop", d, 8, br.idx), d,
                         8, br.idx, -1, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_bswap(const InstrDesc& d, std::vector<GoldenRow>& out,
                   std::string& error) {
    for (uint8_t size : {uint8_t(4), uint8_t(8)}) {
        for (const SizedReg& br : kGprSample) {
            std::string snippet =
                std::string(d.fasm_mnemonic) + " " + reg_name(br, size);
            if (!append_case(out, case_id("bswap", d, size, br.idx), d,
                             size, br.idx, -1, -1, -1, 0, 0, 0, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_indirect_br(const InstrDesc& d, std::vector<GoldenRow>& out,
                         std::string& error) {
    for (const SizedReg& br : kGprSample) {
        std::string snippet =
            std::string(d.fasm_mnemonic) + " " + br.n8;
        if (!append_case(out, case_id("ibr", d, 8, br.idx), d,
                         8, br.idx, -1, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_cmovcc(const InstrDesc& d, std::vector<GoldenRow>& out,
                    std::string& error) {
    for (const SizedReg& br : kGprSample) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " + br.n8 +
                              ", rdx";
        if (!append_case(out, case_id("cmov", d, 8, br.idx, x64::RDX), d,
                         8, br.idx, x64::RDX, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_bmi_rr_f3(const InstrDesc& d, std::vector<GoldenRow>& out,
                       std::string& error) {
    for (const SizedReg& br : kGprSample) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " + br.n8 +
                              ", rdx";
        if (!append_case(out, case_id("bmi", d, 8, br.idx, x64::RDX), d,
                         8, br.idx, x64::RDX, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

// `xchg r64, rdx` over the GPR sample, RAX excepted: with RAX FASM emits the
// `REX.W 90+r` short form, a different encoding of the same swap than the
// REX.W 87 /r row the encoder carries.
bool collect_xchg_rr(const InstrDesc& d, std::vector<GoldenRow>& out,
                     std::string& error) {
    for (const SizedReg& br : kGprSample) {
        if (br.idx == x64::RAX) continue;
        std::string snippet = std::string(d.fasm_mnemonic) + " " + br.n8 + ", rdx";
        if (!append_case(out, case_id("xchg", d, 8, br.idx, x64::RDX), d,
                         8, br.idx, x64::RDX, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_bmi_vex_3op(const InstrDesc& d, std::vector<GoldenRow>& out,
                         std::string& error) {
    // `mn rax, rcx, rdx` — text order = rd, rs1, rs2 (encoder maps vvvv).
    std::string snippet =
        std::string(d.fasm_mnemonic) + " rax, rcx, rdx";
    return append_case(out, case_id("bmiv3", d, 8, 0, 1), d,
                       8, x64::RAX, x64::RCX, x64::RDX, -1, 0, 0, 0, 0,
                       snippet, error);
}

bool collect_bmi_vex_2op(const InstrDesc& d, std::vector<GoldenRow>& out,
                         std::string& error) {
    // EncRow is SINGLE inferred from `blsr rax, rcx` (VEX.W=1 baked in).
    // size=4 (`blsr eax, ecx`, W=0) is not a separate table row today —
    // only the 64-bit form is emit_instr-faithful.
    std::string snippet = std::string(d.fasm_mnemonic) + " rax, rcx";
    return append_case(out, case_id("bmiv2", d, 8, 0, 1), d,
                       8, x64::RAX, x64::RCX, -1, -1, 0, 0, 0, 0,
                       snippet, error);
}

bool collect_sse_rr(const InstrDesc& d, std::vector<GoldenRow>& out,
                    std::string& error) {
    for (int a : kXmmSample) {
        for (int b : kXmmSample) {
            if (a == b) continue;
            std::string snippet = std::string(d.fasm_mnemonic) + " " +
                                  xmm_name(a) + ", " + xmm_name(b);
            if (!append_case(out, case_id("sserr", d, 8, a, b), d,
                             8, a, b, -1, -1, 0, 0, 0, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_sse_shift_imm(const InstrDesc& d, std::vector<GoldenRow>& out,
                           std::string& error) {
    for (int a : kXmmSample) {
        std::string snippet =
            std::string(d.fasm_mnemonic) + " " + xmm_name(a) + ", 0x12";
        if (!append_case(out, case_id("ssei", d, 8, a), d,
                         8, a, -1, -1, -1, 0, 0x12, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_pshuf_ri(const InstrDesc& d, std::vector<GoldenRow>& out,
                      std::string& error) {
    for (int a : kXmmSample) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " +
                              xmm_name(a) + ", xmm1, 0x12";
        if (!append_case(out, case_id("pshuf", d, 8, a, 1), d,
                         8, a, 1, -1, -1, 0, 0x12, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_pmovmskb(const InstrDesc& d, std::vector<GoldenRow>& out,
                      std::string& error) {
    // `mn eax/ecx/r9d, xmm*`
    std::string snippet =
        std::string(d.fasm_mnemonic) + " ecx, xmm0";
    return append_case(out, case_id("pmov", d, 4, x64::RCX, 0), d,
                       4, x64::RCX, 0, -1, -1, 0, 0, 0, 0,
                       snippet, error);
}

bool collect_xmm_from_gpr(const InstrDesc& d, std::vector<GoldenRow>& out,
                          std::string& error) {
    // movd xmm, eax  / movq xmm, rax
    bool is_movq = std::strcmp(d.fasm_mnemonic, "movq") == 0;
    uint8_t size = is_movq ? 8 : 4;
    for (int x : kXmmSample) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " +
                              xmm_name(x) + ", " + (is_movq ? "rax" : "eax");
        if (!append_case(out, case_id("xfg", d, size, x, 0), d,
                         size, x, x64::RAX, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_gpr_from_xmm(const InstrDesc& d, std::vector<GoldenRow>& out,
                          std::string& error) {
    bool is_movq = std::strcmp(d.fasm_mnemonic, "movq") == 0;
    uint8_t size = is_movq ? 8 : 4;
    for (int x : kXmmSample) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " +
                              (is_movq ? "rax" : "eax") + ", " + xmm_name(x);
        if (!append_case(out, case_id("gfx", d, size, 0, x), d,
                         size, x64::RAX, x, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_cvt_to_fp(const InstrDesc& d, std::vector<GoldenRow>& out,
                       std::string& error, bool r32) {
    for (int x : kXmmSample) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " +
                              xmm_name(x) + ", " + (r32 ? "eax" : "rax");
        uint8_t size = r32 ? 4 : 8;
        if (!append_case(out, case_id("cvt2f", d, size, x, 0), d,
                         size, x, x64::RAX, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_cvt_from_fp(const InstrDesc& d, std::vector<GoldenRow>& out,
                         std::string& error, bool r32) {
    for (int x : kXmmSample) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " +
                              (r32 ? "eax" : "rax") + ", " + xmm_name(x);
        uint8_t size = r32 ? 4 : 8;
        if (!append_case(out, case_id("cvtf2", d, size, 0, x), d,
                         size, x64::RAX, x, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_cvt_fp_fp(const InstrDesc& d, std::vector<GoldenRow>& out,
                       std::string& error) {
    return collect_sse_rr(d, out, error);
}

bool collect_sse_mem_load(const InstrDesc& d, std::vector<GoldenRow>& out,
                          std::string& error) {
    constexpr int32_t kDisp = 0x10000;  // match infer (disp32 row)
    for (int x : kXmmSample) {
        for (const MemBase& base : kMemBases) {
            char snippet[128];
            std::snprintf(snippet, sizeof(snippet),
                          "%s %s, [%s+%d]",
                          d.fasm_mnemonic, xmm_name(x).c_str(),
                          base.name, kDisp);
            int rs1 = -1, rs2 = -1;
            if (d.mem_base_pos == MemBasePos::Rs2) rs2 = base.idx;
            else rs1 = base.idx;
            if (!append_case(out, case_id("ssel", d, 8, x, base.idx), d,
                             8, x, rs1, rs2, -1, 0, 0, kDisp, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_sse_mem_store(const InstrDesc& d, std::vector<GoldenRow>& out,
                           std::string& error) {
    constexpr int32_t kDisp = 0x10000;
    for (int x : kXmmSample) {
        for (const MemBase& base : kMemBases) {
            char snippet[128];
            std::snprintf(snippet, sizeof(snippet),
                          "%s [%s+%d], %s",
                          d.fasm_mnemonic, base.name, kDisp,
                          xmm_name(x).c_str());
            // Store: rd=base, rs1=xmm
            if (!append_case(out, case_id("sses", d, 8, base.idx, x), d,
                             8, base.idx, x, -1, -1, 0, 0, kDisp, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

bool collect_mov_ri(const InstrDesc& d, std::vector<GoldenRow>& out,
                    std::string& error, bool with_imm32sx) {
    // Full-width forms (avoid AL short). size=8 large imm; size=1/2/4 mid.
    struct Case { uint8_t size; int64_t imm; const char* reg; int idx; };
    Case cases[] = {
        { 1, 0x42, "dil", x64::RDI },
        { 2, 0x100, "di", x64::RDI },
        { 4, 0x100, "edi", x64::RDI },
        { 8, 0x100000000LL, "rdi", x64::RDI },  // force B8+r64
    };
    for (const Case& c : cases) {
        char imm_buf[32];
        std::snprintf(imm_buf, sizeof(imm_buf), "0x%llx",
                      static_cast<unsigned long long>(c.imm));
        std::string snippet =
            std::string(d.fasm_mnemonic) + " " + c.reg + ", " + imm_buf;
        if (!append_case(out, case_id("movri", d, c.size, c.idx), d,
                         c.size, c.idx, -1, -1, -1, 0, c.imm, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    if (with_imm32sx) {
        // C7/0 form: mov r64, sign-extended imm32
        std::string snippet = std::string(d.fasm_mnemonic) + " rdi, 5";
        if (!append_case(out, case_id("movrisx", d, 8, x64::RDI), d,
                         8, x64::RDI, -1, -1, -1, 0, 5, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_imul_rr(const InstrDesc& d, std::vector<GoldenRow>& out,
                     std::string& error) {
    return collect_rr_sizes(d, out, error, /*size1_ok=*/false);
}

bool collect_imul_ri3(const InstrDesc& d, std::vector<GoldenRow>& out,
                      std::string& error) {
    for (uint8_t size : {uint8_t(2), uint8_t(4), uint8_t(8)}) {
        std::string snippet = std::string(d.fasm_mnemonic) + " " +
                              reg_name(kGprBank[0], size) + ", " +
                              rcx_name(size) + ", 0x100";
        if (!append_case(out, case_id("imul3", d, size, 0, 1), d,
                         size, x64::RAX, x64::RCX, -1, -1, 0, 0x100, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_mem_only_fixed(const InstrDesc& d, std::vector<GoldenRow>& out,
                            std::string& error) {
    constexpr int32_t kDisp = 0x10;
    const bool baseInRs1 = d.mem_base_pos == MemBasePos::Rs1;
    for (const MemBase& base : kMemBases) {
        char snippet[128];
        // Mnemonic may already include size keyword ("push qword").
        std::snprintf(snippet, sizeof(snippet), "%s [%s+%d]",
                      d.fasm_mnemonic, base.name, kDisp);
        if (!append_case(out, case_id("mfix", d, 8, base.idx), d,
                         8, baseInRs1 ? -1 : base.idx, baseInRs1 ? base.idx : -1, -1, -1, 0, 0, kDisp, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

// Memory-destination immediate (`mov qword [rcx+disp], imm`). The
// inference probes only rcx/rdx/r9, so the goldens are where the
// awkward bases get covered: rsp and r12 (low3 = 100, which forces a
// SIB byte the row itself doesn't carry), and r13 (low3 = 101, which
// has no mod=00 form at all and must fall through to the disp8 row
// even when the displacement is zero).
//
// The imm axis is covered at both a byte-sized and a word-sized value
// so the Group-1 ops exercise BOTH the 0x83 short form and the 0x81
// full-width form, and so MOV -- which has no short form -- is pinned
// to full width even at a small immediate.
bool collect_mi(const InstrDesc& d, std::vector<GoldenRow>& out,
                bool group1, std::string& error) {
    const int32_t kDisps[] = { 0, 0x10, 0x10000 };
    const int64_t kImms[]  = { 0x05, 0x100 };
    const uint8_t kSizes[] = { 1, 2, 4, 8 };
    for (uint8_t size : kSizes) {
        for (const MemBase& base : kMemBases) {
            for (int32_t disp : kDisps) {
                for (int64_t imm : kImms) {
                    // A byte destination cannot hold 0x100.
                    if (size == 1 && imm > 0x7F) continue;
                    char snippet[160];
                    std::snprintf(snippet, sizeof(snippet),
                                  "%s %s [%s+%d], %lld",
                                  d.fasm_mnemonic, mem_size_kw(size),
                                  base.name, disp,
                                  static_cast<long long>(imm));
                    // case_id carries only two disambiguators; this
                    // family varies over base, disp AND imm, so the id
                    // is spelled out here.
                    std::string id =
                        std::string(group1 ? "mig1" : "mi") + "_" +
                        d.mnemonic + "_s" + std::to_string(size) +
                        "_b" + std::to_string(base.idx) +
                        "_d" + std::to_string(disp) +
                        "_i" + std::to_string(imm);
                    if (!append_case(out, id, d, size, base.idx, -1, -1, -1,
                                     0, imm, disp, 0, snippet, error)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool collect_movx_rr(const InstrDesc& d, std::vector<GoldenRow>& out,
                     std::string& error) {
    struct Case {
        uint8_t size; bool sign; const char* mn; const char* dst; const char* src;
        int rd; int rs1;
    };
    Case cases[] = {
        { 1, false, "movzx", "rax", "dil", 0, 7 },
        { 1, true,  "movsx", "rax", "dil", 0, 7 },
        { 2, false, "movzx", "rax", "di",  0, 7 },
        { 2, true,  "movsx", "rax", "di",  0, 7 },
        { 4, false, "mov",   "eax", "ecx", 0, 1 },
        { 4, true,  "movsxd","rax", "ecx", 0, 1 },
    };
    for (const Case& c : cases) {
        std::string snippet =
            std::string(c.mn) + " " + c.dst + ", " + c.src;
        uint32_t flags = c.sign ? FLAG_SIGNED : 0;
        if (!append_case(out, case_id(c.sign ? "movxs" : "movxz", d, c.size,
                                      c.rd, c.rs1),
                         d, c.size, c.rd, c.rs1, -1, -1, 0, 0, 0, flags,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

// MOVX_RM, the extending load: each (size, signed) cell over the bases that
// need a SIB (rsp, r12) or cannot take mod=00 (r13), in all three
// displacement forms.
bool collect_movx_rm(const InstrDesc& d, std::vector<GoldenRow>& out,
                     std::string& error) {
    struct Case {
        uint8_t size; bool sign; const char* mn; const char* dst;
    };
    const Case cases[] = {
        { 1, false, "movzx",  "rax" },
        { 1, true,  "movsx",  "rax" },
        { 2, false, "movzx",  "rax" },
        { 2, true,  "movsx",  "rax" },
        { 4, false, "mov",    "eax" },
        { 4, true,  "movsxd", "rax" },
    };
    for (const Case& c : cases) {
        for (const MemBase& base : kMemBases) {
            for (int32_t disp : {0, 0x10, 0x1000}) {
                char snippet[128];
                std::snprintf(snippet, sizeof(snippet), "%s %s, %s [%s+%d]",
                              c.mn, c.dst, mem_size_kw(c.size), base.name, disp);
                // case_id carries only two disambiguators; this family varies
                // over signedness, base AND disp, so the id is spelled out here.
                std::string id =
                    std::string(c.sign ? "movxsm" : "movxzm") + "_" + d.mnemonic +
                    "_s" + std::to_string(c.size) + "_b" + std::to_string(base.idx) +
                    "_d" + std::to_string(disp);
                uint32_t flags = c.sign ? FLAG_SIGNED : 0;
                if (!append_case(out, id, d, c.size, x64::RAX, base.idx, -1, -1,
                                 0, 0, disp, flags, snippet, error)) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool collect_avx_2op_rr(const InstrDesc& d, std::vector<GoldenRow>& out,
                        std::string& error, bool ymm) {
    for (int a : (ymm ? kYmmSample : kXmmSample)) {
        int b = (a == 0) ? 1 : 0;
        auto an = ymm ? ymm_name(a) : xmm_name(a);
        auto bn = ymm ? ymm_name(b) : xmm_name(b);
        std::string snippet =
            std::string(d.fasm_mnemonic) + " " + an + ", " + bn;
        uint8_t size = ymm ? 32 : 16;
        if (!append_case(out, case_id("avx2", d, size, a, b), d,
                         size, a, b, -1, -1, 0, 0, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

bool collect_avx_3op_rr(const InstrDesc& d, std::vector<GoldenRow>& out,
                        std::string& error) {
    // mn ymm1, ymm3, ymm0 → rd=1, rs1=3 (vvvv), rs2=0 (rm)
    std::string snippet =
        std::string(d.fasm_mnemonic) + " ymm1, ymm3, ymm0";
    return append_case(out, case_id("avx3", d, 32, 1, 3), d,
                       32, 1, 3, 0, -1, 0, 0, 0, 0,
                       snippet, error);
}

bool collect_avx_scalar_3op_rr(const InstrDesc& d, std::vector<GoldenRow>& out,
                               std::string& error) {
    std::string snippet =
        std::string(d.fasm_mnemonic) + " xmm1, xmm3, xmm0";
    return append_case(out, case_id("avx3s", d, 16, 1, 3), d,
                       16, 1, 3, 0, -1, 0, 0, 0, 0,
                       snippet, error);
}

bool collect_avx_shift_imm(const InstrDesc& d, std::vector<GoldenRow>& out,
                           std::string& error) {
    // One op per lane; `size` is the vector width: the ymm and the xmm form.
    for (uint8_t size : {uint8_t(32), uint8_t(16)}) {
        char snippet[96];
        std::snprintf(snippet, sizeof(snippet), "%s %s1, %s3, 0x12", d.fasm_mnemonic,
                      size == 32 ? "ymm" : "xmm", size == 32 ? "ymm" : "xmm");
        if (!append_case(out, case_id("avxshi", d, size, 1, 3), d,
                         size, 1, 3, -1, -1, 0, 0x12, 0, 0,
                         snippet, error)) {
            return false;
        }
    }
    return true;
}

// The sizes a VEX memory move is emitted at: 16 selects VEX.128 (the 16-byte vector
// spill and the mask-build idiom's xmm loads), 32 VEX.256. VBROADCASTSD and
// VBROADCASTI128 have no 128-bit form; the scalar VMOVSD / VMOVSS only theirs, at the
// element size the compiler gives them.
static std::vector<uint8_t> avxMemSizes(const InstrDesc& d) {
    if (d.fasm_kind == InstrDesc::FasmKind::AVX_SCALAR_MEM_LOAD ||
        d.fasm_kind == InstrDesc::FasmKind::AVX_SCALAR_MEM_STORE)
        return {uint8_t(d.op == Op::VMOVSS_RM || d.op == Op::VMOVSS_MR || d.op == Op::VMOVSS_RC ? 4 : 8)};
    if (d.op == Op::VBROADCASTSD_RM || d.op == Op::VBROADCASTSD_RC || d.op == Op::VBROADCASTI128_RM)
        return {uint8_t(32)};
    return {uint8_t(32), uint8_t(16)};
}

bool collect_avx_mem_load(const InstrDesc& d, std::vector<GoldenRow>& out,
                          std::string& error) {
    constexpr int32_t kDisp = 0x10000;
    for (uint8_t size : avxMemSizes(d)) {
        for (int y : kYmmSample) {
            const std::string reg = (size == 32) ? ymm_name(y) : xmm_name(y);
            char snippet[128];
            std::snprintf(snippet, sizeof(snippet), "%s %s, [rcx+%d]",
                          d.fasm_mnemonic, reg.c_str(), kDisp);
            if (!append_case(out, case_id("avxl", d, size, y, x64::RCX), d,
                             size, y, x64::RCX, -1, -1, 0, 0, kDisp, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

// A masked store also names its mask (rs3, in VEX.vvvv): a low and a high register, so the
// vvvv inversion of both halves is checked. A narrowing store takes an imm8, 1.
bool collect_avx_mem_store(const InstrDesc& d, std::vector<GoldenRow>& out,
                           std::string& error) {
    constexpr int32_t kDisp = 0x10000;
    const bool masked = d.fasm_kind == InstrDesc::FasmKind::AVX_MASK_MEM_STORE;
    const bool imm8 = d.fasm_kind == InstrDesc::FasmKind::AVX_NARROW_STORE_I;
    for (uint8_t size : avxMemSizes(d)) {
        for (int y : kYmmSample) {
            const std::string reg = (size == 32) ? ymm_name(y) : xmm_name(y);
            const int m = masked ? (y == 0 ? 11 : 2) : -1;
            const std::string maskArg =
                masked ? ((size == 32) ? ymm_name(m) : xmm_name(m)) + ", " : std::string();
            char snippet[128];
            std::snprintf(snippet, sizeof(snippet), "%s [rcx+%d], %s%s%s",
                          d.fasm_mnemonic, kDisp, maskArg.c_str(), reg.c_str(), imm8 ? ", 1" : "");
            if (!append_case(out, case_id("avxs", d, size, x64::RCX, y), d,
                             size, x64::RCX, y, -1, m, 0, imm8 ? 1 : 0, kDisp, 0,
                             snippet, error)) {
                return false;
            }
        }
    }
    return true;
}

// KMOVQ's memory forms, a mask's reload and spill: k1 and k7 against [rcx + 0x10000] and
// [r9 + 0x10000] (a base above 7: VEX.B).
bool collect_kmov_mem(const InstrDesc& d, std::vector<GoldenRow>& out, std::string& error, bool isStore) {
    constexpr int32_t kDisp = 0x10000;
    const int pairs[2][2] = {{1, x64::RCX}, {7, x64::R9}};
    for (const auto& kb : pairs) {
        const int k = kb[0], base = kb[1];
        const std::string mem = std::string("[") + (base == x64::RCX ? "rcx" : "r9") + "+" + std::to_string(kDisp) + "]";
        const std::string kreg = "k" + std::to_string(k);
        const std::string snippet = std::string(d.fasm_mnemonic) + " " + (isStore ? mem + ", " + kreg : kreg + ", " + mem);
        const bool ok = isStore
            ? append_case(out, case_id("kmovs", d, 8, base, k), d, 8, base, k, -1, -1, 0, 0, kDisp, 0, snippet, error)
            : append_case(out, case_id("kmovl", d, 8, k, base), d, 8, k, base, -1, -1, 0, 0, kDisp, 0, snippet, error);
        if (!ok) return false;
    }
    return true;
}

bool collect_avx_broadcast(const InstrDesc& d, std::vector<GoldenRow>& out,
                           std::string& error) {
    // ymm dest, xmm src
    std::string snippet =
        std::string(d.fasm_mnemonic) + " ymm1, xmm0";
    return append_case(out, case_id("avxbc", d, 32, 1, 0), d,
                       32, 1, 0, -1, -1, 0, 0, 0, 0,
                       snippet, error);
}

bool collect_avx_pmovmskb(const InstrDesc& d, std::vector<GoldenRow>& out,
                          std::string& error) {
    // Size 4 is the row's own L (ymm); size 16 overrides it to VEX.128, the
    // mask-build idiom's 16-byte movemask.
    std::string snippet =
        std::string(d.fasm_mnemonic) + " ecx, ymm0";
    if (!append_case(out, case_id("avxpm", d, 4, 1, 0), d,
                     4, x64::RCX, 0, -1, -1, 0, 0, 0, 0,
                     snippet, error))
        return false;
    return append_case(out, case_id("avxpm", d, 16, 1, 0), d,
                       16, x64::RCX, 0, -1, -1, 0, 0, 0, 0,
                       std::string(d.fasm_mnemonic) + " ecx, xmm0", error);
}

bool collect_avx_asym(const InstrDesc& d, std::vector<GoldenRow>& out,
                      std::string& error) {
    std::string snippet =
        std::string(d.fasm_mnemonic) + " xmm1, ymm0";
    return append_case(out, case_id("avxas", d, 32, 1, 0), d,
                       32, 1, 0, -1, -1, 0, 0, 0, 0,
                       snippet, error);
}

bool collect_avx_gather(const InstrDesc& d, std::vector<GoldenRow>& out,
                        std::string& error) {
    // mn xmm1, [rcx + xmm2*4 + disp], xmm3
    constexpr int32_t kDisp = 0x10000;
    char snippet[160];
    std::snprintf(snippet, sizeof(snippet),
                  "%s xmm1, [rcx + xmm2*4 + %d], xmm3",
                  d.fasm_mnemonic, kDisp);
    // rd=dst, rs1=mask, rs2=base, rs3=idx, scale=4
    return append_case(out, case_id("avxg", d, 16, 1, 3), d,
                       16, 1, 3, x64::RCX, 2, 4, 0, kDisp, 0,
                       snippet, error);
}

bool collect_avx_scalar_3op_mem(const InstrDesc& d, std::vector<GoldenRow>& out,
                                std::string& error) {
    constexpr int32_t kDisp = 0x10000;
    char snippet[128];
    std::snprintf(snippet, sizeof(snippet),
                  "%s xmm1, xmm3, [rcx+%d]", d.fasm_mnemonic, kDisp);
    return append_case(out, case_id("avx3sm", d, 16, 1, 3), d,
                       16, 1, 3, x64::RCX, -1, 0, 0, kDisp, 0,
                       snippet, error);
}

bool collect_avx_packed_3op_mem(const InstrDesc& d, std::vector<GoldenRow>& out,
                                std::string& error, bool xmmToo) {
    // Both widths: the vector load fold emits the 16-byte (VEX.128) form too -- except for an
    // op with no xmm form.
    constexpr int32_t kDisp = 0x10000;
    for (uint8_t size : {uint8_t(32), uint8_t(16)}) {
        if (size == 16 && !xmmToo) continue;
        const char* r = (size == 32) ? "ymm" : "xmm";
        char snippet[128];
        std::snprintf(snippet, sizeof(snippet),
                      "%s %s1, %s3, [rcx+%d]", d.fasm_mnemonic, r, r, kDisp);
        if (!append_case(out, case_id("avx3pm", d, size, 1, 3), d,
                         size, 1, 3, x64::RCX, -1, 0, 0, kDisp, 0,
                         snippet, error))
            return false;
    }
    return true;
}

bool collect_avx_2op_rri(const InstrDesc& d, std::vector<GoldenRow>& out,
                         std::string& error) {
    std::string snippet =
        std::string(d.fasm_mnemonic) + " ymm1, ymm0, 0";
    return append_case(out, case_id("avxri", d, 32, 1, 0), d,
                       32, 1, 0, -1, -1, 0, 0, 0, 0,
                       snippet, error);
}

// VMOVD / VMOVQ: low registers (2-byte VEX) and high ones (3-byte, R and B).
bool collect_avx_xmm_from_gpr(const InstrDesc& d, std::vector<GoldenRow>& out,
                              std::string& error) {
    const bool q = (d.fasm_mnemonic[4] == 'q' || d.fasm_mnemonic[4] == 'Q');
    const uint8_t size = q ? 8 : 4;
    std::string lo = std::string(d.fasm_mnemonic) + (q ? " xmm1, rcx" : " xmm1, ecx");
    std::string hi = std::string(d.fasm_mnemonic) + (q ? " xmm9, r10" : " xmm9, r10d");
    return append_case(out, case_id("avxxg", d, size, 1, x64::RCX), d,
                       size, 1, x64::RCX, -1, -1, 0, 0, 0, 0, lo, error)
        && append_case(out, case_id("avxxg", d, size, 9, x64::R10), d,
                       size, 9, x64::R10, -1, -1, 0, 0, 0, 0, hi, error);
}

// The reverse direction: the GPR destination (rd) in rm, the XMM source (rs1) in reg.
bool collect_avx_gpr_from_xmm(const InstrDesc& d, std::vector<GoldenRow>& out,
                              std::string& error) {
    const bool q = (d.fasm_mnemonic[4] == 'q' || d.fasm_mnemonic[4] == 'Q');
    const uint8_t size = q ? 8 : 4;
    std::string lo = std::string(d.fasm_mnemonic) + (q ? " rcx, xmm1" : " ecx, xmm1");
    std::string hi = std::string(d.fasm_mnemonic) + (q ? " r10, xmm9" : " r10d, xmm9");
    return append_case(out, case_id("avxgx", d, size, x64::RCX, 1), d,
                       size, x64::RCX, 1, -1, -1, 0, 0, 0, 0, lo, error)
        && append_case(out, case_id("avxgx", d, size, x64::R10, 9), d,
                       size, x64::R10, 9, -1, -1, 0, 0, 0, 0, hi, error);
}

// KMOVQ's register forms, rd in reg and rs1 in rm: `lo` with registers (rdLo, rs1Lo), `hi` with
// (rdHi, rs1Hi), a GPR operand above 7 in `hi` (REX-like VEX bits; a k register has three bits).
bool collect_kmov(const InstrDesc& d, std::vector<GoldenRow>& out, std::string& error,
                  const char* lo, int rdLo, int rs1Lo, const char* hi, int rdHi, int rs1Hi) {
    const std::string l = std::string(d.fasm_mnemonic) + " " + lo;
    const std::string h = std::string(d.fasm_mnemonic) + " " + hi;
    return append_case(out, case_id("kmov", d, 8, rdLo, rs1Lo), d, 8, rdLo, rs1Lo, -1, -1, 0, 0, 0, 0, l, error)
        && append_case(out, case_id("kmov", d, 8, rdHi, rs1Hi), d, 8, rdHi, rs1Hi, -1, -1, 0, 0, 0, 0, h, error);
}

// The mask logic's three k registers, rd in reg, rs1 in vvvv, rs2 in rm: two register sets.
bool collect_kmask_3op(const InstrDesc& d, std::vector<GoldenRow>& out, std::string& error) {
    constexpr int kSets[2][3] = {{1, 2, 3}, {7, 6, 5}};
    for (const auto& s : kSets) {
        const std::string snippet = std::string(d.fasm_mnemonic) + " k" + std::to_string(s[0]) + ", k" +
                                    std::to_string(s[1]) + ", k" + std::to_string(s[2]);
        if (!append_case(out, case_id("k3", d, 8, s[0], s[1]), d, 8, s[0], s[1], s[2], -1, 0, 0, 0, 0, snippet, error))
            return false;
    }
    return true;
}

// The mask shifts `<mn> kd, ks1, imm8`, low and high registers and two counts.
bool collect_kmask_rri(const InstrDesc& d, std::vector<GoldenRow>& out, std::string& error) {
    constexpr int kSets[2][3] = {{1, 2, 8}, {7, 3, 40}};
    for (const auto& s : kSets) {
        const std::string snippet = std::string(d.fasm_mnemonic) + " k" + std::to_string(s[0]) + ", k" +
                                    std::to_string(s[1]) + ", " + std::to_string(s[2]);
        if (!append_case(out, case_id("kri", d, 8, s[0], s[1]), d, 8, s[0], s[1], -1, -1, 0, s[2], 0, 0, snippet, error))
            return false;
    }
    return true;
}

// The VEX scalar converts at the GPR width `r64` names, low and high registers: int -> fp
// with the upper-lane source in vvvv and the GPR in rm; fp -> int with the GPR in reg.
bool collect_avx_cvt_to_fp(const InstrDesc& d, std::vector<GoldenRow>& out,
                           std::string& error, bool r64) {
    const uint8_t size = r64 ? 8 : 4;
    std::string lo = std::string(d.fasm_mnemonic) + (r64 ? " xmm1, xmm3, rcx" : " xmm1, xmm3, ecx");
    std::string hi = std::string(d.fasm_mnemonic) + (r64 ? " xmm9, xmm10, r10" : " xmm9, xmm10, r10d");
    return append_case(out, case_id("avxcvtf", d, size, 1, 3), d,
                       size, 1, 3, x64::RCX, -1, 0, 0, 0, 0, lo, error)
        && append_case(out, case_id("avxcvtf", d, size, 9, 10), d,
                       size, 9, 10, x64::R10, -1, 0, 0, 0, 0, hi, error);
}

bool collect_avx_cvt_from_fp(const InstrDesc& d, std::vector<GoldenRow>& out,
                             std::string& error, bool r64) {
    const uint8_t size = r64 ? 8 : 4;
    std::string lo = std::string(d.fasm_mnemonic) + (r64 ? " rcx, xmm1" : " ecx, xmm1");
    std::string hi = std::string(d.fasm_mnemonic) + (r64 ? " r10, xmm9" : " r10d, xmm9");
    return append_case(out, case_id("avxcvti", d, size, x64::RCX, 1), d,
                       size, x64::RCX, 1, -1, -1, 0, 0, 0, 0, lo, error)
        && append_case(out, case_id("avxcvti", d, size, x64::R10, 9), d,
                       size, x64::R10, 9, -1, -1, 0, 0, 0, 0, hi, error);
}

// The memory form: a low and a high destination GPR, and a low and a high base.
bool collect_avx_cvt_from_fp_mem(const InstrDesc& d, std::vector<GoldenRow>& out,
                                 std::string& error) {
    constexpr int32_t kDisp = 0x10000;
    char lo[96];
    char hi[96];
    std::snprintf(lo, sizeof(lo), "%s rax, [rcx+%d]", d.fasm_mnemonic, kDisp);
    std::snprintf(hi, sizeof(hi), "%s r10, [r9+%d]", d.fasm_mnemonic, kDisp);
    return append_case(out, case_id("avxcvtm", d, 8, x64::RAX, x64::RCX), d,
                       8, x64::RAX, x64::RCX, -1, -1, 0, 0, kDisp, 0, lo, error)
        && append_case(out, case_id("avxcvtm", d, 8, x64::R10, x64::R9), d,
                       8, x64::R10, x64::R9, -1, -1, 0, 0, kDisp, 0, hi, error);
}

// The 3-op map plus a non-zero imm8, low and high registers, at register width `width` with
// the rm operand at `rmWidth`: VSHUFPS at ymm (size 32, imm 0x4e); the scalar VCMPSD / VCMPSS
// at xmm (size 16, imm 0x1e = GT_OQ -- a compare's imm8 is a predicate, 0..31); VINSERTF128
// at ymm with an xmm in rm (imm 1, the upper half).
bool collect_avx_3op_rri(const InstrDesc& d, std::vector<GoldenRow>& out,
                         std::string& error, const char* width, const char* rmWidth, uint8_t size, int imm) {
    const std::string w(width), r(rmWidth);
    char immText[8];
    std::snprintf(immText, sizeof(immText), "0x%x", imm);
    std::string lo = std::string(d.fasm_mnemonic) + " " + w + "1, " + w + "3, " + r + "0, " + immText;
    std::string hi = std::string(d.fasm_mnemonic) + " " + w + "9, " + w + "11, " + r + "12, " + immText;
    return append_case(out, case_id("avx3i", d, size, 1, 3), d,
                       size, 1, 3, 0, -1, 0, imm, 0, 0, lo, error)
        && append_case(out, case_id("avx3i", d, size, 9, 11), d,
                       size, 9, 11, 12, -1, 0, imm, 0, 0, hi, error);
}

// The extract direction: destination (rd) in rm, source (rs1) in reg, imm8 = 1, low and high
// registers. VEXTRACTF128: an xmm out of a ymm (size 32); VPEXTRQ: a GPR out of an xmm (size 8,
// `dst` "rcx"/"r10" against the xmm names).
bool collect_avx_extract_rri(const InstrDesc& d, std::vector<GoldenRow>& out, std::string& error,
                             const char* dstLo, const char* srcLo, const char* dstHi, const char* srcHi,
                             int rdLo, int rdHi, uint8_t size) {
    std::string lo = std::string(d.fasm_mnemonic) + " " + dstLo + ", " + srcLo + ", 1";
    std::string hi = std::string(d.fasm_mnemonic) + " " + dstHi + ", " + srcHi + ", 1";
    return append_case(out, case_id("avxex", d, size, rdLo, 1), d,
                       size, rdLo, 1, -1, -1, 0, 1, 0, 0, lo, error)
        && append_case(out, case_id("avxex", d, size, rdHi, 9), d,
                       size, rdHi, 9, -1, -1, 0, 1, 0, 0, hi, error);
}

// VINSERTF128 from memory: the packed 3-op memory form plus imm8 = 1, ymm only.
bool collect_avx_insert_mem(const InstrDesc& d, std::vector<GoldenRow>& out, std::string& error) {
    constexpr int32_t kDisp = 0x10000;
    char snippet[128];
    std::snprintf(snippet, sizeof(snippet), "%s ymm1, ymm3, [rcx+%d], 1", d.fasm_mnemonic, kDisp);
    return append_case(out, case_id("avxinm", d, 32, 1, 3), d,
                       32, 1, 3, x64::RCX, -1, 0, 1, kDisp, 0, snippet, error);
}

bool collect_avx_blendv(const InstrDesc& d, std::vector<GoldenRow>& out,
                        std::string& error) {
    std::string snippet =
        std::string(d.fasm_mnemonic) + " ymm0, ymm1, ymm2, ymm3";
    // rd, rs1=vvvv, rs2=rm, rs3=Is4
    return append_case(out, case_id("avxbl", d, 32, 0, 1), d,
                       32, 0, 1, 2, 3, 0, 0, 0, 0,
                       snippet, error);
}

bool write_file(const char* path, const std::vector<GoldenRow>& rows,
                std::string& error) {
    std::FILE* f = std::fopen(path, "wb");
    if (!f) {
        error = std::string("cannot open ") + path + " for writing";
        return false;
    }
    std::fprintf(f,
        "PHORM_ENCODER_MATRIX 3\n"
        "# Generated by prephorm --write-matrix-goldens. Do not hand-edit.\n"
        "# Regen: prephorm.exe --write-matrix-goldens <path>\n"
        "# id op size rd rs1 rs2 rs3 scale imm disp flags EMIT nbytes HH...\n"
        "# (EMITK<n>: the same, the instruction under write mask k<n>)\n");
    for (const GoldenRow& g : rows) {
        const std::string mode = g.mask >= 0 ? "EMITK" + std::to_string(g.mask) : std::string("EMIT");
        std::fprintf(f, "%s %s %u %d %d %d %d %u %lld %d %u %s %zu",
                     g.id.c_str(), g.op_mnemonic.c_str(),
                     static_cast<unsigned>(g.size), g.rd, g.rs1, g.rs2, g.rs3,
                     static_cast<unsigned>(g.scale),
                     static_cast<long long>(g.imm),
                     static_cast<int>(g.disp), g.flags, mode.c_str(),
                     g.bytes.size());
        for (uint8_t b : g.bytes) {
            std::fprintf(f, " %02X", b);
        }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    return true;
}

const char* kind_name(InstrDesc::FasmKind k) {
    using FK = InstrDesc::FasmKind;
    switch (k) {
        case FK::UNSUPPORTED: return "UNSUPPORTED";
        case FK::RR_SINGLE: return "RR_SINGLE";
        case FK::RR_BY_SIZE: return "RR_BY_SIZE";
        case FK::RI_BY_SIZE: return "RI_BY_SIZE";
        case FK::RI_BY_SIZE_GROUP1: return "RI_BY_SIZE_GROUP1";
        case FK::SHIFT_BY_SIZE: return "SHIFT_BY_SIZE";
        case FK::UNARY_BY_SIZE: return "UNARY_BY_SIZE";
        case FK::JCC_REL32: return "JCC_REL32";
        case FK::SETCC: return "SETCC";
        case FK::JMP_REL32: return "JMP_REL32";
        case FK::CALL_REL32: return "CALL_REL32";
        case FK::RET_TRIVIAL: return "RET_TRIVIAL";
        case FK::PUSH_POP_R: return "PUSH_POP_R";
        case FK::BSWAP_R64: return "BSWAP_R64";
        case FK::BMI_VEX_3OP_RR: return "BMI_VEX_3OP_RR";
        case FK::BMI_VEX_2OP_DIGIT_RR: return "BMI_VEX_2OP_DIGIT_RR";
        case FK::SSE_SHIFT_IMM_RI: return "SSE_SHIFT_IMM_RI";
        case FK::AVX_SHIFT_IMM_RRI: return "AVX_SHIFT_IMM_RRI";
        case FK::PALIGNR_RI: return "PALIGNR_RI";
        case FK::PSHUFD_RI: return "PSHUFD_RI";
        case FK::PMOVMSKB_R: return "PMOVMSKB_R";
        case FK::CMOVCC_RR: return "CMOVCC_RR";
        case FK::INDIRECT_BR_R: return "INDIRECT_BR_R";
        case FK::SSE_SD_RR: return "SSE_SD_RR";
        case FK::SSE_SS_RR: return "SSE_SS_RR";
        case FK::BMI_RR_F3_64: return "BMI_RR_F3_64";
        case FK::XCHG_RR_64: return "XCHG_RR_64";
        case FK::SSE_PD_RR: return "SSE_PD_RR";
        case FK::SSE_NP_RR: return "SSE_NP_RR";
        case FK::XMM_FROM_GPR: return "XMM_FROM_GPR";
        case FK::GPR_FROM_XMM: return "GPR_FROM_XMM";
        case FK::CVT_TO_FP: return "CVT_TO_FP";
        case FK::CVT_FROM_FP: return "CVT_FROM_FP";
        case FK::CVT_TO_FP_R32: return "CVT_TO_FP_R32";
        case FK::CVT_FROM_FP_R32: return "CVT_FROM_FP_R32";
        case FK::CVT_FP_FP: return "CVT_FP_FP";
        case FK::MEM_LOAD_BY_SIZE: return "MEM_LOAD_BY_SIZE";
        case FK::MEM_STORE_BY_SIZE: return "MEM_STORE_BY_SIZE";
        case FK::MEM_LOAD_BY_SIZE_NO_BYTE: return "MEM_LOAD_BY_SIZE_NO_BYTE";
        case FK::MEM_STORE_BY_SIZE_NO_BYTE: return "MEM_STORE_BY_SIZE_NO_BYTE";
        case FK::SSE_SD_MEM_LOAD: return "SSE_SD_MEM_LOAD";
        case FK::SSE_SD_MEM_STORE: return "SSE_SD_MEM_STORE";
        case FK::SSE_SS_MEM_LOAD: return "SSE_SS_MEM_LOAD";
        case FK::SSE_SS_MEM_STORE: return "SSE_SS_MEM_STORE";
        case FK::MOV_RI_REG_IMM: return "MOV_RI_REG_IMM";
        case FK::MOV_RI_REG_IMM_WITH_IMM32SX: return "MOV_RI_REG_IMM_WITH_IMM32SX";
        case FK::IMUL_RR_2OP: return "IMUL_RR_2OP";
        case FK::IMUL_RI_3OP: return "IMUL_RI_3OP";
        case FK::SHIFT_BY_SIZE_IMM: return "SHIFT_BY_SIZE_IMM";
        case FK::SSE_PD_MEM_LOAD: return "SSE_PD_MEM_LOAD";
        case FK::SSE_PD_MEM_STORE: return "SSE_PD_MEM_STORE";
        case FK::SSE_NP_MEM_LOAD: return "SSE_NP_MEM_LOAD";
        case FK::SSE_NP_MEM_STORE: return "SSE_NP_MEM_STORE";
        case FK::MOVX_RR_SIGNED: return "MOVX_RR_SIGNED";
        case FK::AVX_2OP_RR: return "AVX_2OP_RR";
        case FK::AVX_2OP_RR_XMM: return "AVX_2OP_RR_XMM";
        case FK::AVX_3OP_RR: return "AVX_3OP_RR";
        case FK::AVX_MEM_LOAD: return "AVX_MEM_LOAD";
        case FK::AVX_MEM_STORE: return "AVX_MEM_STORE";
        case FK::AVX_SCALAR_MEM_LOAD: return "AVX_SCALAR_MEM_LOAD";
        case FK::AVX_SCALAR_MEM_STORE: return "AVX_SCALAR_MEM_STORE";
        case FK::AVX_MASK_MEM_STORE: return "AVX_MASK_MEM_STORE";
        case FK::AVX_BROADCAST_RR: return "AVX_BROADCAST_RR";
        case FK::AVX_WIDEN_RR: return "AVX_WIDEN_RR";
        case FK::AVX_GATHER_RM_MEM: return "AVX_GATHER_RM_MEM";
        case FK::AVX_2OP_ASYM_XMM_YMM: return "AVX_2OP_ASYM_XMM_YMM";
        case FK::AVX_SCALAR_3OP_RR: return "AVX_SCALAR_3OP_RR";
        case FK::AVX_SCALAR_3OP_RM_MEM: return "AVX_SCALAR_3OP_RM_MEM";
        case FK::AVX_PACKED_3OP_RM_MEM: return "AVX_PACKED_3OP_RM_MEM";
        case FK::AVX_PACKED_3OP_RM_MEM_YMM: return "AVX_PACKED_3OP_RM_MEM_YMM";
        case FK::AVX_2OP_RRI: return "AVX_2OP_RRI";
        case FK::AVX_BLENDV_RR: return "AVX_BLENDV_RR";
        case FK::MEM_ONLY_FIXED_DIGIT: return "MEM_ONLY_FIXED_DIGIT";
        case FK::MI_BY_SIZE: return "MI_BY_SIZE";
        case FK::MI_BY_SIZE_GROUP1: return "MI_BY_SIZE_GROUP1";
        case FK::AVX_PMOVMSKB_YMM_R: return "AVX_PMOVMSKB_YMM_R";
        case FK::AVX_XMM_FROM_GPR: return "AVX_XMM_FROM_GPR";
        case FK::AVX_GPR_FROM_XMM: return "AVX_GPR_FROM_XMM";
        case FK::AVX_CVT_TO_FP: return "AVX_CVT_TO_FP";
        case FK::AVX_CVT_TO_FP_R32: return "AVX_CVT_TO_FP_R32";
        case FK::AVX_CVT_FROM_FP: return "AVX_CVT_FROM_FP";
        case FK::AVX_CVT_FROM_FP_R32: return "AVX_CVT_FROM_FP_R32";
        case FK::AVX_CVT_FROM_FP_MEM: return "AVX_CVT_FROM_FP_MEM";
        case FK::AVX_3OP_RRI: return "AVX_3OP_RRI";
        case FK::AVX_SCALAR_3OP_RRI: return "AVX_SCALAR_3OP_RRI";
        case FK::AVX_EXTRACT_RRI: return "AVX_EXTRACT_RRI";
        case FK::EVEX_EXTRACT_256_RRI: return "EVEX_EXTRACT_256_RRI";
        case FK::EVEX_INSERT_256_RRI: return "EVEX_INSERT_256_RRI";
        case FK::EVEX_EXTRACT_128_RRI: return "EVEX_EXTRACT_128_RRI";
        case FK::EVEX_INSERT_128_RRI: return "EVEX_INSERT_128_RRI";
        case FK::EVEX_3OP_RRI: return "EVEX_3OP_RRI";
        case FK::EVEX_SHIFT_IMM_RRI: return "EVEX_SHIFT_IMM_RRI";
        case FK::EVEX_3OP_RR: return "EVEX_3OP_RR";
        case FK::KMASK_FROM_GPR: return "KMASK_FROM_GPR";
        case FK::GPR_FROM_KMASK: return "GPR_FROM_KMASK";
        case FK::KMASK_RR: return "KMASK_RR";
        case FK::KMASK_MEM_LOAD: return "KMASK_MEM_LOAD";
        case FK::KMASK_MEM_STORE: return "KMASK_MEM_STORE";
        case FK::KMASK_3OP: return "KMASK_3OP";
        case FK::KMASK_RRI: return "KMASK_RRI";
        case FK::KMASK_TEST_RR: return "KMASK_TEST_RR";
        case FK::EVEX_CMP_K_RRI: return "EVEX_CMP_K_RRI";
        case FK::EVEX_CMP_K_RMI: return "EVEX_CMP_K_RMI";
        case FK::EVEX_GATHER: return "EVEX_GATHER";
        case FK::EVEX_GATHER_HALF_INDEX: return "EVEX_GATHER_HALF_INDEX";
        case FK::EVEX_VEC_FROM_K: return "EVEX_VEC_FROM_K";
        case FK::EVEX_COMPRESS_RR: return "EVEX_COMPRESS_RR";
        case FK::AVX_INSERT_RRI: return "AVX_INSERT_RRI";
        case FK::AVX_GPR_FROM_XMM_RI: return "AVX_GPR_FROM_XMM_RI";
        case FK::AVX_INSERT_RM_MEM_I: return "AVX_INSERT_RM_MEM_I";
        case FK::AVX_NARROW_RRI: return "AVX_NARROW_RRI";
        case FK::AVX_NARROW_STORE_I: return "AVX_NARROW_STORE_I";
        case FK::MEM_LOAD_EXTEND: return "MEM_LOAD_EXTEND";
    }
    return "?";
}

// emit_instr-comparable kinds.
bool is_emit_instr_comparable(const InstrDesc& d) {
    using FK = InstrDesc::FasmKind;
    switch (d.self_emit_kind) {
        case SelfEmitKind::DISPATCH:
        case SelfEmitKind::SETCC_ZEXT:
        case SelfEmitKind::MOV_COALESCE:
        case SelfEmitKind::LEA_COALESCE:
            return true;
        default:
            // JCC/JMP/DIVMOD/SSE_RM_*/ASM_BLOCK/... -- not plain emit_instr
            // vs full FASM instruction. Skip at SelfEmitKind level when
            // fasm_kind is still listed below as explicit skip.
            if (d.fasm_kind == FK::JCC_REL32 ||
                d.fasm_kind == FK::JMP_REL32) {
                return true;  // fall into kind switch for documented skip
            }
            return false;
    }
}

// Collect the golden rows for one op by its FasmKind. Returns false (with
// error set) on a failed collector or an unhandled kind; true for success and
// for the explicit skips.
bool collect_by_fasm_kind(const InstrDesc& d,
                          std::vector<GoldenRow>& rows,
                          std::string& error) {
    using FK = InstrDesc::FasmKind;
    bool ok = true;
    switch (d.fasm_kind) {
        case FK::UNSUPPORTED:
            return true;

        // Explicit skips: opcode-only emit (the displacement attached by the JIT).
        case FK::JCC_REL32:
        case FK::JMP_REL32:
        case FK::CALL_REL32:
            return true;

        case FK::MEM_LOAD_EXTEND:
            ok = collect_movx_rm(d, rows, error);
            break;

        case FK::SETCC:
            ok = collect_setcc(d, rows, error);
            break;
        case FK::UNARY_BY_SIZE:
            ok = collect_unary_sizes(d, rows, error);
            break;
        case FK::RR_BY_SIZE:
            ok = collect_rr_sizes(d, rows, error, /*size1_ok=*/true);
            break;
        case FK::RR_SINGLE:
            ok = collect_rr_single(d, rows, error);
            break;
        case FK::RI_BY_SIZE:
        case FK::RI_BY_SIZE_GROUP1:
            ok = collect_ri_sizes(d, rows, error,
                                  d.fasm_kind == FK::RI_BY_SIZE_GROUP1);
            break;
        case FK::SHIFT_BY_SIZE:
            ok = collect_shift_cl_sizes(d, rows, error);
            break;
        case FK::SHIFT_BY_SIZE_IMM:
            ok = collect_shift_imm_sizes(d, rows, error);
            break;
        case FK::MEM_LOAD_BY_SIZE:
            ok = collect_mem_load(d, /*allow_byte=*/true, rows, error);
            break;
        case FK::MEM_LOAD_BY_SIZE_NO_BYTE:
            ok = collect_mem_load(d, /*allow_byte=*/false, rows, error);
            break;
        case FK::MEM_STORE_BY_SIZE:
            ok = collect_mem_store(d, /*allow_byte=*/true, rows, error);
            break;
        case FK::MEM_STORE_BY_SIZE_NO_BYTE:
            ok = collect_mem_store(d, /*allow_byte=*/false, rows, error);
            break;
        case FK::RET_TRIVIAL:
            ok = collect_trivial(d, rows, error);
            break;
        case FK::PUSH_POP_R:
            ok = collect_push_pop(d, rows, error);
            break;
        case FK::BSWAP_R64:
            ok = collect_bswap(d, rows, error);
            break;
        case FK::INDIRECT_BR_R:
            ok = collect_indirect_br(d, rows, error);
            break;
        case FK::CMOVCC_RR:
            ok = collect_cmovcc(d, rows, error);
            break;
        case FK::BMI_RR_F3_64:
            ok = collect_bmi_rr_f3(d, rows, error);
            break;
        case FK::XCHG_RR_64:
            ok = collect_xchg_rr(d, rows, error);
            break;
        case FK::BMI_VEX_3OP_RR:
            ok = collect_bmi_vex_3op(d, rows, error);
            break;
        case FK::BMI_VEX_2OP_DIGIT_RR:
            ok = collect_bmi_vex_2op(d, rows, error);
            break;
        case FK::SSE_SD_RR:
        case FK::SSE_SS_RR:
        case FK::SSE_PD_RR:
        case FK::SSE_NP_RR:
            ok = collect_sse_rr(d, rows, error);
            break;
        case FK::SSE_SHIFT_IMM_RI:
            ok = collect_sse_shift_imm(d, rows, error);
            break;
        case FK::PSHUFD_RI:
        case FK::PALIGNR_RI:
            ok = collect_pshuf_ri(d, rows, error);
            break;
        case FK::PMOVMSKB_R:
            ok = collect_pmovmskb(d, rows, error);
            break;
        case FK::XMM_FROM_GPR:
            ok = collect_xmm_from_gpr(d, rows, error);
            break;
        case FK::GPR_FROM_XMM:
            ok = collect_gpr_from_xmm(d, rows, error);
            break;
        case FK::CVT_TO_FP:
            ok = collect_cvt_to_fp(d, rows, error, /*r32=*/false);
            break;
        case FK::CVT_TO_FP_R32:
            ok = collect_cvt_to_fp(d, rows, error, /*r32=*/true);
            break;
        case FK::CVT_FROM_FP:
            ok = collect_cvt_from_fp(d, rows, error, /*r32=*/false);
            break;
        case FK::CVT_FROM_FP_R32:
            ok = collect_cvt_from_fp(d, rows, error, /*r32=*/true);
            break;
        case FK::CVT_FP_FP:
            ok = collect_cvt_fp_fp(d, rows, error);
            break;
        case FK::SSE_SD_MEM_LOAD:
        case FK::SSE_SS_MEM_LOAD:
        case FK::SSE_PD_MEM_LOAD:
        case FK::SSE_NP_MEM_LOAD:
            ok = collect_sse_mem_load(d, rows, error);
            break;
        case FK::SSE_SD_MEM_STORE:
        case FK::SSE_SS_MEM_STORE:
        case FK::SSE_PD_MEM_STORE:
        case FK::SSE_NP_MEM_STORE:
            ok = collect_sse_mem_store(d, rows, error);
            break;
        case FK::MOV_RI_REG_IMM:
            ok = collect_mov_ri(d, rows, error, /*with_imm32sx=*/false);
            break;
        case FK::MOV_RI_REG_IMM_WITH_IMM32SX:
            ok = collect_mov_ri(d, rows, error, /*with_imm32sx=*/true);
            break;
        case FK::IMUL_RR_2OP:
            ok = collect_imul_rr(d, rows, error);
            break;
        case FK::IMUL_RI_3OP:
            ok = collect_imul_ri3(d, rows, error);
            break;
        case FK::MEM_ONLY_FIXED_DIGIT:
            ok = collect_mem_only_fixed(d, rows, error);
            break;
        case FK::MI_BY_SIZE:
            ok = collect_mi(d, rows, /*group1=*/false, error);
            break;
        case FK::MI_BY_SIZE_GROUP1:
            ok = collect_mi(d, rows, /*group1=*/true, error);
            break;
        case FK::MOVX_RR_SIGNED:
            ok = collect_movx_rr(d, rows, error);
            break;
        case FK::AVX_2OP_RR:
            ok = collect_avx_2op_rr(d, rows, error, /*ymm=*/true);
            break;
        case FK::AVX_2OP_RR_XMM:
            ok = collect_avx_2op_rr(d, rows, error, /*ymm=*/false);
            break;
        case FK::AVX_3OP_RR:
            ok = collect_avx_3op_rr(d, rows, error);
            break;
        case FK::AVX_SCALAR_3OP_RR:
            ok = collect_avx_scalar_3op_rr(d, rows, error);
            break;
        case FK::AVX_SHIFT_IMM_RRI:
            ok = collect_avx_shift_imm(d, rows, error);
            break;
        case FK::AVX_MEM_LOAD:
        case FK::AVX_SCALAR_MEM_LOAD:
            ok = collect_avx_mem_load(d, rows, error);
            break;
        case FK::AVX_MEM_STORE:
        case FK::AVX_SCALAR_MEM_STORE:
        case FK::AVX_MASK_MEM_STORE:
        case FK::AVX_NARROW_STORE_I:
            ok = collect_avx_mem_store(d, rows, error);
            break;
        case FK::AVX_BROADCAST_RR:
        case FK::AVX_WIDEN_RR:   // the same ymm-from-xmm text at VEX
            ok = collect_avx_broadcast(d, rows, error);
            break;
        case FK::AVX_PMOVMSKB_YMM_R:
            ok = collect_avx_pmovmskb(d, rows, error);
            break;
        case FK::AVX_2OP_ASYM_XMM_YMM:
            ok = collect_avx_asym(d, rows, error);
            break;
        case FK::AVX_GATHER_RM_MEM:
            ok = collect_avx_gather(d, rows, error);
            break;
        case FK::AVX_SCALAR_3OP_RM_MEM:
            ok = collect_avx_scalar_3op_mem(d, rows, error);
            break;
        case FK::AVX_PACKED_3OP_RM_MEM:
            ok = collect_avx_packed_3op_mem(d, rows, error, /*xmmToo=*/true);
            break;
        case FK::AVX_PACKED_3OP_RM_MEM_YMM:
            ok = collect_avx_packed_3op_mem(d, rows, error, /*xmmToo=*/false);
            break;
        case FK::AVX_2OP_RRI:
            ok = collect_avx_2op_rri(d, rows, error);
            break;
        case FK::AVX_XMM_FROM_GPR:
            ok = collect_avx_xmm_from_gpr(d, rows, error);
            break;
        case FK::AVX_GPR_FROM_XMM:
            ok = collect_avx_gpr_from_xmm(d, rows, error);
            break;
        case FK::KMASK_FROM_GPR:
            ok = collect_kmov(d, rows, error, "k1, rcx", 1, x64::RCX, "k7, r10", 7, x64::R10);
            break;
        case FK::GPR_FROM_KMASK:
            ok = collect_kmov(d, rows, error, "rcx, k1", x64::RCX, 1, "r10, k7", x64::R10, 7);
            break;
        case FK::KMASK_RR:
        case FK::KMASK_TEST_RR:
            ok = collect_kmov(d, rows, error, "k1, k2", 1, 2, "k7, k3", 7, 3);
            break;
        case FK::KMASK_3OP:
            ok = collect_kmask_3op(d, rows, error);
            break;
        case FK::KMASK_RRI:
            ok = collect_kmask_rri(d, rows, error);
            break;
        case FK::KMASK_MEM_LOAD:
            ok = collect_kmov_mem(d, rows, error, /*isStore=*/false);
            break;
        case FK::KMASK_MEM_STORE:
            ok = collect_kmov_mem(d, rows, error, /*isStore=*/true);
            break;
        case FK::AVX_CVT_TO_FP:
            ok = collect_avx_cvt_to_fp(d, rows, error, /*r64=*/true);
            break;
        case FK::AVX_CVT_TO_FP_R32:
            ok = collect_avx_cvt_to_fp(d, rows, error, /*r64=*/false);
            break;
        case FK::AVX_CVT_FROM_FP:
            ok = collect_avx_cvt_from_fp(d, rows, error, /*r64=*/true);
            break;
        case FK::AVX_CVT_FROM_FP_R32:
            ok = collect_avx_cvt_from_fp(d, rows, error, /*r64=*/false);
            break;
        case FK::AVX_CVT_FROM_FP_MEM:
            ok = collect_avx_cvt_from_fp_mem(d, rows, error);
            break;
        case FK::AVX_3OP_RRI:
            ok = collect_avx_3op_rri(d, rows, error, "ymm", "ymm", 32, 0x4e);
            break;
        case FK::AVX_SCALAR_3OP_RRI:
            ok = collect_avx_3op_rri(d, rows, error, "xmm", "xmm", 16, 0x1e);
            break;
        case FK::AVX_INSERT_RRI:
            ok = collect_avx_3op_rri(d, rows, error, "ymm", "xmm", 32, 0x1);
            break;
        case FK::AVX_EXTRACT_RRI:
            ok = collect_avx_extract_rri(d, rows, error, "xmm0", "ymm1", "xmm10", "ymm9", 0, 10, 32);
            break;
        case FK::AVX_NARROW_RRI:   // the extract's cases, and an xmm source's
            ok = collect_avx_extract_rri(d, rows, error, "xmm0", "ymm1", "xmm10", "ymm9", 0, 10, 32)
              && collect_avx_extract_rri(d, rows, error, "xmm0", "xmm1", "xmm10", "xmm9", 0, 10, 16);
            break;
        PHORM_CASES_EVEX_ONLY_FASM_KINDS:   // EVEX only: its cases are collect_evex's
            ok = true;
            break;
        case FK::AVX_GPR_FROM_XMM_RI:
            ok = collect_avx_extract_rri(d, rows, error, "rcx", "xmm1", "r10", "xmm9",
                                         x64::RCX, x64::R10, 8);
            break;
        case FK::AVX_INSERT_RM_MEM_I:
            ok = collect_avx_insert_mem(d, rows, error);
            break;
        case FK::AVX_BLENDV_RR:
            ok = collect_avx_blendv(d, rows, error);
            break;
        default:
            error = std::string("matrix goldens: unhandled FasmKind ") +
                    kind_name(d.fasm_kind) + " on op " +
                    (d.mnemonic ? d.mnemonic : "?") +
                    " \xe2\x80\x94 add a collector or an explicit skip";
            return false;
    }
    return ok;
}

// The EVEX goldens of an op with an EVEX cell: its EVEX form
// (evexFormOf, the table the inference reads) at every length FASM has it -- zmm with low and
// high registers, xmm and ymm with high ones (registers above 15 are what make 128 and 256 EVEX)
// -- and, for a memory form, at displacements FASM compresses by N or does not. The replay runs
// them through the whole dispatcher, so the EVEX cell and variant choice are checked, not just
// the rows.
bool collect_evex(const InstrDesc& d, std::vector<GoldenRow>& out, std::string& error) {
    const EvexForm f = evexFormOf(d.fasm_kind);
    const char* mn = d.evex_mnemonic ? d.evex_mnemonic : d.fasm_mnemonic;
    constexpr int kLow[4] = {1, 3, 0, 2};
    constexpr int kHigh[4] = {17, 25, 8, 12};
    std::vector<uint8_t> bytes;
    std::string refused;
    if (f.kind == EvexForm::Kind::Reg) {
        // The template the inference took: the first FASM accepts at zmm, or for a fixed-128
        // form (a GPR <-> xmm move) at 128 bits with its vector registers above 15.
        const unsigned firstLen = f.fixed128 ? 16u : 64u;
        const char* tmpl = nullptr;
        for (const char* t : f.templates) {
            int high[4];
            evex_fixed128_regs(evex_template_slots(t), kLow, high);
            if (fasm_assemble(std::string(mn) + " " + evex_reg_operands(t, f.fixed128 ? high : kLow, 5, firstLen),
                              bytes, refused)) {
                tmpl = t;
                break;
            }
        }
        if (!tmpl) {
            error = std::string("matrix goldens: ") + d.mnemonic + " has an EVEX cell but no template assembles";
            return false;
        }
        const EvexTemplateSlots ts = evex_template_slots(tmpl);
        const int64_t imm = std::strchr(tmpl, '#') ? 5 : 0;
        for (unsigned len : {16u, 32u, 64u}) {
            if (f.fixed128 && len != 16) continue;          // it has no other length
            for (const int* regs : {kLow, kHigh}) {
                if (len < 64 && regs == kLow) continue;     // low registers at 128 / 256 are VEX's
                const std::string snippet = std::string(mn) + " " + evex_reg_operands(tmpl, regs, imm, len);
                if (!fasm_assemble(snippet, bytes, refused)) continue;   // no form at this length
                const std::string id = case_id("evex", d, static_cast<uint8_t>(len), ts.reg(regs, 0), ts.reg(regs, 1));
                auto at = [&](int s) { return ts.uses[s] ? ts.reg(regs, s) : -1; };
                if (!append_case(out, id, d, static_cast<uint8_t>(len), at(0), at(1), at(2), at(3), 0,
                                 imm, 0, 0, snippet, error))
                    return false;
            }
        }
        return true;
    }
    if (f.kind == EvexForm::Kind::Mem) {
        struct Base { int idx; const char* name; };
        constexpr Base kBases[2] = {{x64::RCX, "rcx"}, {x64::R9, "r9"}};
        for (unsigned len : {16u, 32u, 64u}) {
            if (f.fixed128 && len != 16) continue;          // it has no other length
            const char width = len == 64 ? 'z' : len == 32 ? 'y' : 'x';
            for (const int* regs : {kLow, kHigh}) {
                if (len < 64 && regs == kLow) continue;
                for (const Base& b : kBases) {
                    for (int32_t disp : {0, 8, 64, 1024, -64, 0x10000}) {
                        const std::string addr = std::string(b.name) + (disp < 0 ? " - " : " + ") +
                                                 std::to_string(disp < 0 ? -disp : disp);
                        const std::string snippet =
                            std::string(mn) + " " + evex_mem_operands(f.memShape, width, regs[0], regs[1], addr);
                        if (!fasm_assemble(snippet, bytes, refused)) continue;
                        int rd = regs[0], rs1 = b.idx, rs2 = -1;
                        if (isEvexStoreShape(f.memShape)) { rd = b.idx; rs1 = regs[0]; }
                        if (f.memShape == EvexMemShape::ThreeOp) { rs1 = regs[1]; rs2 = b.idx; }
                        if (f.memShape == EvexMemShape::CmpK) { rd = evex_k_reg(regs[0]); rs1 = regs[1]; rs2 = b.idx; }
                        const bool gather = isEvexGatherShape(f.memShape);   // index in rs3 at scale 8, under k1
                        if (gather) { rs1 = -1; rs2 = b.idx; }
                        const std::string id = case_id("evexm", d, static_cast<uint8_t>(len), regs[0], b.idx) +
                                               "_d" + std::to_string(disp);
                        const int64_t imm = evexMemImm(f.memShape);
                        if (!append_case(out, id, d, static_cast<uint8_t>(len), rd, rs1, rs2, gather ? regs[1] : -1,
                                         gather ? 8 : 0, imm, disp, 0, snippet, error))
                            return false;
                        if (gather) out.back().mask = 1;
                    }
                }
            }
        }
        return true;
    }
    error = std::string("matrix goldens: ") + d.mnemonic + " has an EVEX cell but its kind no EVEX form";
    return false;
}

bool write_matrix_goldens(const char* path,
                          const std::vector<EmitEntry>& entries,
                          std::string& error) {
    error.clear();
    std::vector<GoldenRow> rows;
    rows.reserve(16384);

    for (const EmitEntry& e : entries) {
        if (!e.result.ok) continue;
        const InstrDesc& d = desc(e.op);
        if (!d.fasm_mnemonic) continue;

        if (!is_emit_instr_comparable(d)) continue;

        if (!collect_by_fasm_kind(d, rows, error)) return false;
        if (!e.result.evexSubs.empty() && !collect_evex(d, rows, error)) return false;
    }

    if (!write_file(path, rows, error)) return false;
    std::printf("Wrote matrix goldens: %s (%zu cases)\n", path, rows.size());
    return true;
}
